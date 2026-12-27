package ca.pwalker.ultratone

import java.io.DataInputStream
import java.io.DataOutputStream
import java.io.File
import java.io.InputStream
import java.io.Reader
import java.nio.ByteBuffer
import java.util.zip.CRC32
import java.util.zip.GZIPInputStream
import kotlin.math.floor

/** Immutable, display-referred RGB .cube table. Red is the fastest-changing index. */
class CubeLut private constructor(
    val size: Int,
    val title: String?,
    private val domainMin: FloatArray,
    private val domainMax: FloatArray,
    private val values: FloatArray
) {
    val atlasColumns: Int = kotlin.math.ceil(kotlin.math.sqrt(size.toDouble())).toInt()
    val atlasWidth: Int get() = size * atlasColumns
    val atlasHeight: Int get() = size * ((size + atlasColumns - 1) / atlasColumns)

    internal fun domainMinimum(channel: Int) = domainMin[channel]
    internal fun domainMaximum(channel: Int) = domainMax[channel]
    internal fun valueAt(r: Int, g: Int, b: Int, channel: Int) =
        values[((b * size + g) * size + r) * 3 + channel]

    @Volatile private var cachedLivePreview: CubeLut? = null

    /** Only the viewfinder uses this table. The imported cube stays immutable and
     * is always used at its native resolution by the still-image renderer.
     * Already-small LUTs are returned unchanged; no unnecessary upsampling.
     */
    internal fun previewForLive(): CubeLut {
        if (size <= LIVE_PREVIEW_SIZE) return this
        return cachedLivePreview ?: synchronized(this) {
            cachedLivePreview ?: downsampleForPreview().also { cachedLivePreview = it }
        }
    }

    private fun downsampleForPreview(): CubeLut {
        val n = LIVE_PREVIEW_SIZE
        val table = FloatArray(n * n * n * 3)
        val exactStride = (size - 1) / (n - 1)
        val aligned = (size - 1) % (n - 1) == 0
        val sample = FloatArray(3)
        var destination = 0
        for (b in 0 until n) for (g in 0 until n) for (r in 0 until n) {
            if (aligned) {
                // 65 -> 33: every second source vertex is an exact common node.
                val source = (((b * exactStride) * size + g * exactStride) * size + r * exactStride) * 3
                values.copyInto(table, destination, source, source + 3)
            } else {
                // For other high-resolution sizes sample in lattice coordinates,
                // independent of the input domain and without clamping RGB output.
                val scale = (size - 1).toFloat() / (n - 1)
                sampleGrid(r * scale, g * scale, b * scale, sample)
                sample.copyInto(table, destination)
            }
            destination += 3
        }
        return CubeLut(n, title, domainMin.copyOf(), domainMax.copyOf(), table)
    }

    /** Called by the LUT worker during import/load, never by per-frame rendering.
     * The source file is immutable in private storage. A compact, versioned cache
     * survives app restarts; bad or missing cache data can always be regenerated.
     */
    internal fun prepareLivePreview(sourceFile: File, cacheFile: File) {
        if (!sourceFile.isFile) {
            previewForLive()
            return
        }
        prepareLivePreview(cacheFile, sourceFile.length(), sourceFile.lastModified())
    }

    /** Built-ins use the packed asset size and content fingerprint instead of
     * file metadata. A changed built-in invalidates its previous cached preview.
     */
    internal fun prepareLivePreview(cacheFile: File, sourceLength: Long, sourceModified: Long) {
        if (size <= LIVE_PREVIEW_SIZE || cachedLivePreview != null) return
        synchronized(this) {
            if (cachedLivePreview != null) return
            val restored = readLivePreviewCache(cacheFile, sourceLength, sourceModified)
            val preview = restored ?: downsampleForPreview()
            cachedLivePreview = preview
            if (restored == null) {
                writeLivePreviewCache(cacheFile, preview, sourceLength, sourceModified)
            }
        }
    }

    private fun readLivePreviewCache(cacheFile: File, sourceLength: Long, sourceModified: Long): CubeLut? {
        try {
            if (cacheFile.length() != PREVIEW_CACHE_BYTES + 32L) return null
            return DataInputStream(cacheFile.inputStream().buffered()).use { input ->
                if (input.readInt() != PREVIEW_CACHE_MAGIC || input.readInt() != size ||
                    input.readLong() != sourceLength || input.readLong() != sourceModified) return null
                val bytes = ByteArray(PREVIEW_CACHE_BYTES)
                input.readFully(bytes)
                val checksum = CRC32().apply { update(bytes) }.value
                if (input.readLong() != checksum || input.read() != -1) return null
                val table = FloatArray(PREVIEW_CACHE_BYTES / 4)
                ByteBuffer.wrap(bytes).asFloatBuffer().get(table)
                if (!table.all { it.isFinite() && kotlin.math.abs(it) <= 65504f }) return null
                CubeLut(LIVE_PREVIEW_SIZE, title, domainMin.copyOf(), domainMax.copyOf(), table)
            }
        } catch (_: Exception) {
            return null
        }
    }

    private fun writeLivePreviewCache(cacheFile: File, preview: CubeLut, sourceLength: Long, sourceModified: Long) {
        val temporary = File(cacheFile.parentFile, cacheFile.name + ".tmp")
        try {
            val bytes = ByteBuffer.allocate(PREVIEW_CACHE_BYTES).apply {
                asFloatBuffer().put(preview.values)
            }.array()
            DataOutputStream(temporary.outputStream().buffered()).use { output ->
                output.writeInt(PREVIEW_CACHE_MAGIC)
                output.writeInt(size)
                output.writeLong(sourceLength)
                output.writeLong(sourceModified)
                output.write(bytes)
                output.writeLong(CRC32().apply { update(bytes) }.value)
            }
            // Atomic rename keeps partially written caches out of the load path.
            temporary.renameTo(cacheFile)
        } catch (_: Exception) {
            // Cache storage is optional. The in-memory preview is already ready.
        } finally {
            temporary.delete()
        }
    }

    /** Tetrahedral interpolation, with the same vertex ordering as the live AGSL shader.
     * Out-of-domain inputs are clamped; output values remain floating point until blending.
     */
    fun sample(r: Float, g: Float, b: Float, output: FloatArray) {
        val x = ((r - domainMin[0]) / (domainMax[0] - domainMin[0])).coerceIn(0f, 1f) * (size - 1)
        val y = ((g - domainMin[1]) / (domainMax[1] - domainMin[1])).coerceIn(0f, 1f) * (size - 1)
        val z = ((b - domainMin[2]) / (domainMax[2] - domainMin[2])).coerceIn(0f, 1f) * (size - 1)
        sampleGrid(x, y, z, output)
    }

    private fun sampleGrid(x: Float, y: Float, z: Float, output: FloatArray) {
        val ix = floor(x).toInt().coerceAtMost(size - 2)
        val iy = floor(y).toInt().coerceAtMost(size - 2)
        val iz = floor(z).toInt().coerceAtMost(size - 2)
        val fx = x - ix
        val fy = y - iy
        val fz = z - iz
        val rStep = 3
        val gStep = size * 3
        val bStep = size * size * 3
        val i0 = ((iz * size + iy) * size + ix) * 3
        val i3 = i0 + rStep + gStep + bStep
        val i1: Int
        val i2: Int
        val f1: Float
        val f2: Float
        val f3: Float
        if (fx >= fy) {
            if (fy >= fz) {
                i1 = i0 + rStep; i2 = i1 + gStep; f1 = fx; f2 = fy; f3 = fz
            } else if (fx >= fz) {
                i1 = i0 + rStep; i2 = i1 + bStep; f1 = fx; f2 = fz; f3 = fy
            } else {
                i1 = i0 + bStep; i2 = i1 + rStep; f1 = fz; f2 = fx; f3 = fy
            }
        } else {
            if (fx >= fz) {
                i1 = i0 + gStep; i2 = i1 + rStep; f1 = fy; f2 = fx; f3 = fz
            } else if (fy >= fz) {
                i1 = i0 + gStep; i2 = i1 + bStep; f1 = fy; f2 = fz; f3 = fx
            } else {
                i1 = i0 + bStep; i2 = i1 + gStep; f1 = fz; f2 = fy; f3 = fx
            }
        }
        for (c in 0..2) {
            val a = values[i0 + c]
            val d = values[i1 + c]
            val e = values[i2 + c]
            val f = values[i3 + c]
            output[c] = a + f1 * (d - a) + f2 * (e - d) + f3 * (f - e)
        }
    }

    companion object {
        const val MAX_SIZE = 65
        internal const val LIVE_PREVIEW_SIZE = 33
        private const val PREVIEW_CACHE_MAGIC = 0x55545031 // UTP1
        private const val PREVIEW_CACHE_BYTES = LIVE_PREVIEW_SIZE * LIVE_PREVIEW_SIZE * LIVE_PREVIEW_SIZE * 3 * 4
        const val MAX_FILE_BYTES = 32 * 1024 * 1024
        private val whitespace = Regex("\\s+")

        /** Decode the app's internal UTL1 format. This is a lossless packing of
         * seven-decimal, normalized 65-point .cube values, not a new LUT grade.
         * User-supplied files still use the standard .cube parser below.
         */
        internal fun readPackedBuiltIn(stream: InputStream, title: String): CubeLut {
            return DataInputStream(GZIPInputStream(stream).buffered()).use { input ->
                require(input.readInt() == 0x55544C31) { "Invalid built-in LUT format" } // UTL1
                val n = input.readInt()
                val scale = input.readInt()
                require(n == MAX_SIZE && scale == 10_000_000) { "Invalid built-in LUT dimensions" }
                val count = n * n * n * 3
                val bytes = ByteArray(count * 4)
                input.readFully(bytes)
                require(input.read() == -1) { "Unexpected built-in LUT data" }
                // Undo byte shuffling and signed zigzag encoding, then the
                // reversible finite differences along red, green, and blue.
                val decoded = IntArray(count)
                for (i in 0 until count) {
                    val u = (bytes[i].toInt() and 255) or
                        ((bytes[i + count].toInt() and 255) shl 8) or
                        ((bytes[i + 2 * count].toInt() and 255) shl 16) or
                        ((bytes[i + 3 * count].toInt() and 255) shl 24)
                    decoded[i] = (u ushr 1) xor -(u and 1)
                }
                val row = n * 3
                val slice = n * row
                for (start in 0 until count step row) {
                    for (i in start + 3 until start + row) decoded[i] += decoded[i - 3]
                }
                for (start in 0 until count step slice) {
                    for (i in start + row until start + slice) decoded[i] += decoded[i - row]
                }
                for (i in slice until count) decoded[i] += decoded[i - slice]
                val table = FloatArray(count) { i ->
                    require(decoded[i] in 0..scale) { "Invalid built-in LUT value" }
                    // Double division then Float conversion matches the source
                    // decimal .cube parser's Float32 values exactly.
                    (decoded[i].toDouble() / scale.toDouble()).toFloat()
                }
                CubeLut(n, title, floatArrayOf(0f, 0f, 0f), floatArrayOf(1f, 1f, 1f), table)
            }
        }

        /** Only pure 3D RGB cubes are accepted; never silently ignore a 1D shaper. */
        fun parse(reader: Reader): CubeLut {
            var size = 0
            var title: String? = null
            var min = floatArrayOf(0f, 0f, 0f)
            var max = floatArrayOf(1f, 1f, 1f)
            var data: FloatArray? = null
            var offset = 0
            var rangeSeen = false
            var minSeen = false
            var maxSeen = false
            fun numbers(tokens: List<String>, count: Int, line: Int): FloatArray {
                require(tokens.size == count) { "Invalid values on line $line" }
                return FloatArray(count) { i ->
                    val v = tokens[i].toFloatOrNull()
                    require(v != null && v.isFinite() && kotlin.math.abs(v) <= 65504f) { "Invalid number on line $line" }
                    v
                }
            }
            reader.buffered().lineSequence().forEachIndexed { index, raw ->
                val lineNumber = index + 1
                require(raw.length <= 4096) { "LUT line $lineNumber is too long" }
                var line = raw.trim().removePrefix("\uFEFF").trim()
                // Keep a literal # inside a quoted TITLE, but strip inline comments from data.
                if (!line.startsWith("TITLE ")) line = line.substringBefore('#').trim()
                if (line.isEmpty() || line.startsWith('#')) return@forEachIndexed
                val t = line.split(whitespace)
                when (t[0]) {
                    "TITLE" -> {
                        require(offset == 0)
                        title = line.substringAfter("TITLE").trim().trim('"').take(100).takeIf { it.isNotBlank() }
                    }
                    "LUT_1D_SIZE", "LUT_1D_INPUT_RANGE" -> error("1D or combined shaper LUTs are not supported; export a 3D-only cube")
                    "LUT_3D_SIZE" -> {
                        require(t.size == 2 && size == 0 && offset == 0) { "Invalid or duplicate LUT_3D_SIZE" }
                        size = t[1].toIntOrNull() ?: error("Invalid cube size")
                        require(size in 2..MAX_SIZE) { "Supported 3D LUT sizes are 2–$MAX_SIZE" }
                        data = FloatArray(size * size * size * 3)
                    }
                    "DOMAIN_MIN" -> {
                        require(offset == 0 && !rangeSeen && !minSeen) { "Duplicate or late input domain" }
                        min = numbers(t.drop(1), 3, lineNumber)
                        minSeen = true
                    }
                    "DOMAIN_MAX" -> {
                        require(offset == 0 && !rangeSeen && !maxSeen) { "Duplicate or late input domain" }
                        max = numbers(t.drop(1), 3, lineNumber)
                        maxSeen = true
                    }
                    "LUT_3D_INPUT_RANGE" -> {
                        require(offset == 0 && !rangeSeen && !minSeen && !maxSeen) { "Duplicate or late input range" }
                        val range = numbers(t.drop(1), 2, lineNumber)
                        min = FloatArray(3) { range[0] }
                        max = FloatArray(3) { range[1] }
                        rangeSeen = true
                    }
                    else -> {
                        val target = data ?: error("LUT_3D_SIZE must precede RGB values")
                        require(offset + 3 <= target.size) { "Too many RGB rows in LUT" }
                        val rgb = numbers(t, 3, lineNumber)
                        rgb.copyInto(target, offset)
                        offset += 3
                    }
                }
            }
            val table = data ?: error("No 3D LUT data found")
            require(offset == table.size) { "Expected ${table.size / 3} RGB rows, found ${offset / 3}" }
            require((0..2).all { max[it] > min[it] && (max[it] - min[it]).isFinite() }) { "Invalid LUT input domain" }
            return CubeLut(size, title, min, max, table)
        }
    }
}
