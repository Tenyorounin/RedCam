package ca.pwalker.ultratone

import android.graphics.Bitmap
import java.util.concurrent.Executors
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/** CPU version of the live GPU grade, used to render full-resolution captures. */
object ReferenceRenderer {
    enum class Mode { DAY, NIGHT, CLOSE_UP, SUNSET, LONG_EXPOSURE, LANDSCAPE, SPHERE }
    enum class Finish { COLOUR, BLACK_AND_WHITE }

    data class Effects(
        val glow: Boolean = false,
        val vignette: Boolean = false,
        val sculpt: Boolean = false,
        val lut: CubeLut? = null,
        val lutStrength: Float = 1f,
        val shadowRecovery: Float = 0f
    )

    fun render(
        source: Bitmap,
        strength: Float,
        mode: Mode = Mode.DAY,
        zoomRatio: Float = 1f,
        finish: Finish = Finish.COLOUR,
        effects: Effects = Effects()
    ): Bitmap {
        val width = source.width
        val height = source.height
        val output = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
        try {
            renderFrame(width, height, strength, mode, zoomRatio, finish, effects,
                parallel = width.toLong() * height >= 2_000_000L && Runtime.getRuntime().availableProcessors() >= 4,
                read = { buffer, top, rows -> source.getPixels(buffer, 0, width, 0, top, width, rows) },
                write = { buffer, top, rows -> output.setPixels(buffer, 0, width, 0, top, width, rows) })
            return output
        } catch (e: Exception) {
            output.recycle()
            throw e
        }
    }

    /** JVM-testable entry point uses the identical pixel engine without Android bitmaps. */
    internal fun renderArgb(source: IntArray, width: Int, height: Int, strength: Float, mode: Mode,
                            zoomRatio: Float, finish: Finish, effects: Effects, parallel: Boolean = false): IntArray {
        require(width > 0 && height > 0 && source.size == width * height)
        val output = IntArray(source.size)
        renderFrame(width, height, strength, mode, zoomRatio, finish, effects, parallel,
            read = { buffer, top, rows -> source.copyInto(buffer, 0, top * width, (top + rows) * width) },
            write = { buffer, top, rows -> buffer.copyInto(output, top * width, 0, rows * width) })
        return output
    }

    // Exact values of the original 8-bit normalization and luminance products.
    // The floating-point addition order is unchanged.
    private val normalized = FloatArray(256) { it / 255f }
    private val redLuma = FloatArray(256) { 0.2126f * normalized[it] }
    private val greenLuma = FloatArray(256) { 0.7152f * normalized[it] }
    private val blueLuma = FloatArray(256) { 0.0722f * normalized[it] }
    // One extra worker for a large image. Bitmap IO remains serial, and workers
    // write disjoint rows of the same bounded tile buffers, not extra full images.
    private val gradeWorker by lazy {
        Executors.newSingleThreadExecutor { task ->
            Thread(task, "UltraToneGrade").apply { isDaemon = true }
        }
    }

    private fun renderFrame(
        width: Int, height: Int, strength: Float, mode: Mode, zoomRatio: Float,
        finish: Finish, effects: Effects, parallel: Boolean,
        read: (IntArray, Int, Int) -> Unit,
        write: (IntArray, Int, Int) -> Unit
    ) {
        val amount = strength.coerceIn(0f, 1f)
        val detailScale = 0.035f + ((zoomRatio - 1f) / 4f).coerceIn(0f, 1f) * 0.025f
        val night = if (mode == Mode.NIGHT) 1f else 0f
        val sunset = mode == Mode.SUNSET
        val haloX = max(1, width / 150)
        val haloY = max(1, height / 150)
        val rowsPerBatch = 128
        val recoverStrength = effects.shadowRecovery.coerceIn(0f, 1f)
        val recoveryX = max(1, width / 64)
        val recoveryY = max(1, height / 64)
        val lut = effects.lut?.takeIf { effects.lutStrength > 0f }
        val lutStrength = effects.lutStrength.coerceIn(0f, 1f)
        val sculptX = max(1, width / 32)
        val sculptY = max(1, height / 32)
        val readHalo = maxOf(
            if (effects.glow) haloY else 0,
            if (effects.sculpt) sculptY else 0,
            if (recoverStrength > 0f) recoveryY else 0
        )
        val inputBatch = IntArray(width * (rowsPerBatch + readHalo * 2))
        val outputBatch = IntArray(width * rowsPerBatch)
        // A neighbouring pixel may be read up to 12 times by spatial effects.
        // Cache the exact legacy lumaOf value once per tile, including its halo.
        val neighbourLuma = if (readHalo > 0) FloatArray(inputBatch.size) else null
        val vignetteX2 = if (effects.vignette) FloatArray(width) { x ->
            val u = if (width <= 1) 0f else (x.toFloat() / (width - 1) - 0.5f) * 2f
            u * u
        } else null

        fun renderRows(batchStart: Int, readTop: Int, fromY: Int, toY: Int) {
            val lutOutput = if (lut != null) FloatArray(3) else null
            for (y in fromY until toY) {
                val inputRow = (y - readTop) * width
                val upperRow = ((y - haloY).coerceIn(0, height - 1) - readTop) * width
                val lowerRow = ((y + haloY).coerceIn(0, height - 1) - readTop) * width
                val outputRow = (y - batchStart) * width
                val v = if (height <= 1) 0f else (y.toFloat() / (height - 1) - 0.5f) * 2f
                val v2 = v * v
                val recoveryUpper = ((y - recoveryY).coerceIn(0, height - 1) - readTop) * width
                val recoveryLower = ((y + recoveryY).coerceIn(0, height - 1) - readTop) * width
                for (x in 0 until width) {
                val pixel = inputBatch[inputRow + x]
                val alpha = pixel ushr 24 and 0xff
                val ri = pixel ushr 16 and 0xff
                val gi = pixel ushr 8 and 0xff
                val bi = pixel and 0xff
                var r = normalized[ri]
                var g = normalized[gi]
                var b = normalized[bi]
                val baseLuma = redLuma[ri] + greenLuma[gi] + blueLuma[bi]
                var luma = baseLuma
                if (recoverStrength > 0f && baseLuma > 0.012f && baseLuma < 0.62f) {
                    val map = neighbourLuma!!
                    val local = ShadowRecovery.localLuma(
                        baseLuma, map[inputRow + (x - recoveryX).coerceIn(0, width - 1)],
                        map[inputRow + (x + recoveryX).coerceIn(0, width - 1)],
                        map[recoveryUpper + x], map[recoveryLower + x]
                    )
                    val gain = ShadowRecovery.gain(baseLuma, local, max(r, max(g, b)), recoverStrength)
                    r *= gain; g *= gain; b *= gain
                    luma = 0.2126f * r + 0.7152f * g + 0.0722f * b
                }
                var nr: Float
                var ng: Float
                var nb: Float

                if (finish == Finish.BLACK_AND_WHITE) {
                    val mono = 0.28f * r + 0.62f * g + 0.10f * b
                    val bw = ((mono - 0.46f) * 1.16f + 0.46f).coerceIn(0f, 1f)
                    val value = luma + (bw - luma) * amount
                    nr = value
                    ng = value
                    nb = value
                } else {
                    var target = (luma - 0.46f) * 1.08f + 0.46f + ((0.46f - luma) * 0.08f).coerceIn(-0.025f, 0.025f)
                    target += 0.014f * (1f - smoothstep(0f, 0.30f, target))
                    val shoulder = smoothstep(0.72f, 1f, target)
                    target -= 0.16f * shoulder * max(target - 0.72f, 0f)
                    val detail = ((luma - 0.46f) * detailScale).coerceIn(-0.025f, 0.025f)
                    target = (luma + (target + detail - luma) * amount).coerceIn(0f, 1f)

                    val saturation = max(r, max(g, b)) - min(r, min(g, b))
                    val chromaScale = 1.04f + saturation.coerceIn(0f, 0.6f) * 0.10f
                    nr = target + (r - luma) * chromaScale
                    ng = target + (g - luma) * chromaScale
                    nb = target + (b - luma) * chromaScale

                    val warmTone = smoothstep(0.02f, 0.22f, min(r, g) - b)
                    val greenTone = smoothstep(0.015f, 0.18f, g - max(r, b))
                    val shadow = 1f - smoothstep(0.08f, 0.58f, luma)
                    val highlight = smoothstep(0.56f, 0.96f, luma)
                    nr += (0.012f * warmTone + 0.006f * highlight - 0.003f * shadow) * amount
                    ng += (-0.010f * greenTone + 0.001f * highlight) * amount
                    nb += (-0.008f * warmTone - 0.005f * highlight + (0.004f + 0.004f * night) * shadow) * amount
                    if (night > 0f) {
                        nr *= 1f - 0.025f * shadow
                        nb *= 1f + 0.025f * shadow
                    }
                    if (sunset) {
                        nr += 0.020f * highlight - 0.012f * shadow
                        ng += 0.004f * highlight + 0.003f * shadow
                        nb += -0.024f * highlight + 0.020f * shadow
                    }
                }

                if (lut != null && lutOutput != null) {
                    val cr = nr.coerceIn(0f, 1f)
                    val cg = ng.coerceIn(0f, 1f)
                    val cb = nb.coerceIn(0f, 1f)
                    lut.sample(cr, cg, cb, lutOutput)
                    if (finish == Finish.BLACK_AND_WHITE) {
                        // A colour LUT may change monochrome contrast, not tint B&W.
                        val grey = 0.2126f * lutOutput[0] + 0.7152f * lutOutput[1] + 0.0722f * lutOutput[2]
                        nr = (cr + (grey - cr) * lutStrength).coerceIn(0f, 1f)
                        ng = nr; nb = nr
                    } else {
                        nr = (cr + (lutOutput[0] - cr) * lutStrength).coerceIn(0f, 1f)
                        ng = (cg + (lutOutput[1] - cg) * lutStrength).coerceIn(0f, 1f)
                        nb = (cb + (lutOutput[2] - cb) * lutStrength).coerceIn(0f, 1f)
                    }
                }

                if (effects.sculpt) {
                    // Sculpt's original input-light geometry is independent of recovery/LUT.
                    val luma = baseLuma
                    // Broad, range-weighted light shaping, not edge sharpening.
                    // Ignore strong discontinuities to limit halos at silhouettes.
                    var total = luma * 2f
                    var weights = 2f
                    for (dy in -1..1) for (dx in -1..1) {
                        if (dx == 0 && dy == 0) continue
                        val sx = (x + dx * sculptX).coerceIn(0, width - 1)
                        val sy = (y + dy * sculptY).coerceIn(0, height - 1)
                        val sample = neighbourLuma!![(sy - readTop) * width + sx]
                        val weight = 1f - smoothstep(0.06f, 0.22f, kotlin.math.abs(sample - luma))
                        total += sample * weight
                        weights += weight
                    }
                    val local = ((luma - total / weights) * 0.35f).coerceIn(-0.035f, 0.035f)
                    val shadow = smoothstep(0.035f, 0.18f, luma) * (1f - smoothstep(0.30f, 0.52f, luma))
                    val light = smoothstep(0.40f, 0.65f, luma) * (1f - smoothstep(0.78f, 0.96f, luma))
                    val protect = smoothstep(0.02f, 0.12f, luma) * (1f - smoothstep(0.82f, 0.98f, luma))
                    val delta = local * protect - 0.035f * shadow + 0.025f * light
                    val gain = 1f + delta / max(luma, 0.08f)
                    // Shared channel gain preserves hue and neutral B&W.
                    val safeGain = min(gain, 1f / max(0.001f, max(nr, max(ng, nb))))
                    nr *= safeGain; ng *= safeGain; nb *= safeGain
                }

                if (effects.glow) {
                    val map = neighbourLuma!!
                    val left = map[inputRow + (x - haloX).coerceIn(0, width - 1)]
                    val right = map[inputRow + (x + haloX).coerceIn(0, width - 1)]
                    val glowSource = max(
                        map[upperRow + x],
                        max(map[lowerRow + x], max(left, right))
                    )
                    val bloom = smoothstep(0.68f, 0.97f, glowSource) * 0.075f
                    nr += bloom
                    ng += bloom * if (finish == Finish.BLACK_AND_WHITE) 1f else 0.98f
                    nb += bloom * if (finish == Finish.BLACK_AND_WHITE) 1f else 0.92f
                }

                if (effects.vignette) {
                    val radius = sqrt(vignetteX2!![x] + v2)
                    val falloff = smoothstep(0.48f, 1.32f, radius)
                    val scale = 1f - 0.20f * falloff
                    nr *= scale
                    ng *= scale
                    nb *= scale
                }

                outputBatch[outputRow + x] = (alpha shl 24) or (toByte(nr) shl 16) or (toByte(ng) shl 8) or toByte(nb)
                }
            }
        }
        for (batchStart in 0 until height step rowsPerBatch) {
            val batchRows = min(rowsPerBatch, height - batchStart)
            val readTop = (batchStart - readHalo).coerceAtLeast(0)
            val readBottom = (batchStart + batchRows - 1 + readHalo).coerceAtMost(height - 1)
            val readRows = readBottom - readTop + 1
            read(inputBatch, readTop, readRows)
            if (neighbourLuma != null) {
                for (i in 0 until width * readRows) neighbourLuma[i] = lumaOf(inputBatch[i])
            }
            val end = batchStart + batchRows
            if (parallel && batchRows >= 16) {
                val middle = batchStart + batchRows / 2
                val future = gradeWorker.submit { renderRows(batchStart, readTop, batchStart, middle) }
                try {
                    renderRows(batchStart, readTop, middle, end)
                } finally {
                    future.get() // Do not reuse or write shared tile buffers until both halves finish.
                }
            } else renderRows(batchStart, readTop, batchStart, end)
            write(outputBatch, batchStart, batchRows)
        }
    }

    private fun lumaOf(color: Int): Float =
        (0.2126f * (color ushr 16 and 0xff) +
            0.7152f * (color ushr 8 and 0xff) +
            0.0722f * (color and 0xff)) / 255f

    private fun smoothstep(edge0: Float, edge1: Float, value: Float): Float {
        val t = ((value - edge0) / (edge1 - edge0)).coerceIn(0f, 1f)
        return t * t * (3f - 2f * t)
    }

    private fun toByte(value: Float) = (value.coerceIn(0f, 1f) * 255f + 0.5f).toInt()
}
