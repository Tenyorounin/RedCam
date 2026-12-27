package ca.pwalker.ultratone

import androidx.camera.core.ImageCapture
import org.junit.Assert.assertEquals
import org.junit.Test

class StillPhotoQualityTest {
    @Test fun normalStillsUseMaximumQuality() {
        for (mode in listOf(ReferenceRenderer.Mode.DAY, ReferenceRenderer.Mode.CLOSE_UP,
            ReferenceRenderer.Mode.SUNSET)) {
            for (flashOff in listOf(true, false)) {
                assertEquals(ImageCapture.CAPTURE_MODE_MAXIMIZE_QUALITY,
                    StillPhotoQuality.captureMode(mode, macro = false, flashOff = flashOff))
            }
        }
        assertEquals(100, StillPhotoQuality.sourceJpegQuality(ReferenceRenderer.Mode.DAY))
        assertEquals(100, StillPhotoQuality.sourceJpegQuality(ReferenceRenderer.Mode.CLOSE_UP))
        assertEquals(98, StillPhotoQuality.OUTPUT_JPEG_QUALITY)
    }

    @Test fun specializedCaptureTimingIsPreserved() {
        assertEquals(ImageCapture.CAPTURE_MODE_MINIMIZE_LATENCY,
            StillPhotoQuality.captureMode(ReferenceRenderer.Mode.DAY, macro = true, flashOff = true))
        assertEquals(ImageCapture.CAPTURE_MODE_MINIMIZE_LATENCY,
            StillPhotoQuality.captureMode(ReferenceRenderer.Mode.LONG_EXPOSURE, macro = false, flashOff = true))
        assertEquals(ImageCapture.CAPTURE_MODE_ZERO_SHUTTER_LAG,
            StillPhotoQuality.captureMode(ReferenceRenderer.Mode.NIGHT, macro = false, flashOff = true))
        assertEquals(ImageCapture.CAPTURE_MODE_MINIMIZE_LATENCY,
            StillPhotoQuality.captureMode(ReferenceRenderer.Mode.NIGHT, macro = false, flashOff = false))
    }

    @Test fun ordinaryPixelCapturesKeepEveryPixelWithMemoryLimitUnchanged() {
        assertEquals(1, StillPhotoQuality.decodeSampleSize(3064, 4080))
        assertEquals(1, StillPhotoQuality.decodeSampleSize(4080, 3064))
        assertEquals(1, StillPhotoQuality.decodeSampleSize(4000, 4000))
        assertEquals(2, StillPhotoQuality.decodeSampleSize(8160, 6120))
    }
}
