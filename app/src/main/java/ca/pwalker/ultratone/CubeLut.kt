package ca.pwalker.ultratone

import java.io.Reader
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

    /** Tetrahedral interpolation, with the same vertex ordering as the live AGSL shader.
     * Out-of-domain inputs are clamped; output values remain floating point until blending.
     */
    fun sample(r: Float, g: Float, b: Float, output: FloatArray) {
        val x = ((r - domainMin[0]) / (domainMax[0] - domainMin[0])).coerceIn(0f, 1f) * (size - 1)
        val y = ((g - domainMin[1]) / (domainMax[1] - domainMin[1])).coerceIn(0f, 1f) * (size - 1)
        val z = ((b - domainMin[2]) / (domainMax[2] - domainMin[2])).coerceIn(0f, 1f) * (size - 1)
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
        const val MAX_FILE_BYTES = 32 * 1024 * 1024
        private val whitespace = Regex("\\s+")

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
