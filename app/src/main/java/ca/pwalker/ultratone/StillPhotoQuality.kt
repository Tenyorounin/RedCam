package ca.pwalker.ultratone

import androidx.camera.core.ImageCapture

/** Capture/encoding policy separated from the mathematical colour renderer. */
internal object StillPhotoQuality {
    // High enough to avoid unnecessary detail loss, without the file-size
    // overhead of quality 100 on every saved photo. Android JPEG is still lossy.
    const val OUTPUT_JPEG_QUALITY = 98
    private const val MAX_DECODE_PIXELS = 16_000_000L

    fun captureMode(mode: ReferenceRenderer.Mode, macro: Boolean, flashOff: Boolean): Int = when {
        macro || mode == ReferenceRenderer.Mode.LONG_EXPOSURE -> ImageCapture.CAPTURE_MODE_MINIMIZE_LATENCY
        mode != ReferenceRenderer.Mode.NIGHT -> ImageCapture.CAPTURE_MODE_MAXIMIZE_QUALITY
        flashOff -> ImageCapture.CAPTURE_MODE_ZERO_SHUTTER_LAG
        else -> ImageCapture.CAPTURE_MODE_MINIMIZE_LATENCY
    }

    // Day and Bokeh have always requested quality 100 at capture; retain that.
    // Other modes keep CameraX's existing mode-dependent JPEG defaults.
    fun sourceJpegQuality(mode: ReferenceRenderer.Mode): Int? = when (mode) {
        ReferenceRenderer.Mode.DAY, ReferenceRenderer.Mode.CLOSE_UP -> 100
        else -> null
    }

    /** Keep native pixels for 12.5 MP captures; retain the existing safety limit. */
    fun decodeSampleSize(width: Int, height: Int): Int {
        var sample = 1
        while ((width / sample.toLong()) * (height / sample.toLong()) > MAX_DECODE_PIXELS) sample *= 2
        return sample
    }
}
