package ca.pwalker.ultratone

import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

/** Optional shadow-only illumination gain: no denoising, sharpening or scene-wide regrade.
 * Range-weighting limits light bleeding across edges; a common RGB gain retains hue
 * and local texture without clipping the brightest channel.
 */
internal object ShadowRecovery {
    private fun smoothstep(a: Float, b: Float, value: Float): Float {
        val t = ((value - a) / (b - a)).coerceIn(0f, 1f)
        return t * t * (3f - 2f * t)
    }

    private fun weight(sample: Float, center: Float) = 1f - smoothstep(0.045f, 0.20f, abs(sample - center))

    fun localLuma(center: Float, left: Float, right: Float, up: Float, down: Float): Float {
        val wl = weight(left, center)
        val wr = weight(right, center)
        val wu = weight(up, center)
        val wd = weight(down, center)
        return (4f * center + wl * left + wr * right + wu * up + wd * down) /
            (4f + wl + wr + wu + wd)
    }

    fun gain(luma: Float, local: Float, maxChannel: Float, strength: Float): Float {
        if (strength <= 0f || luma <= 0.012f || luma >= 0.62f) return 1f
        // Protect the noise floor, true blacks and highlights. Gain is driven
        // primarily by local illumination instead of replacing local detail.
        val blackProtect = smoothstep(0.012f, 0.065f, luma)
        // A squared taper avoids the tone reversal caused by multiplying two
        // steep, overlapping highlight cutoffs. Flat grayscale ramps remain monotonic.
        val taper = (1f - luma / 0.62f).coerceIn(0f, 1f)
        val shadow = 1f - smoothstep(0.10f, 0.48f, local)
        val desired = 1f + 1.25f * strength.coerceIn(0f, 1f) * blackProtect * taper * taper * shadow
        return min(desired, 1f / max(0.001f, maxChannel)).coerceAtLeast(1f)
    }
}
