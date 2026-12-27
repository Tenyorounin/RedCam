package ca.pwalker.ultratone

import org.junit.Assert.assertEquals
import org.junit.Test

class SphereOutputResolutionTest {
    @Test fun standardPhotoSphereUsesPixelDimensions() {
        assertEquals(8704,SphereStitcher.renderWidth(horizontalPanorama=false,fastPreview=false))
        assertEquals(4352,SphereStitcher.PHOTO_SPHERE_HEIGHT)
        assertEquals(37_879_808,SphereStitcher.PHOTO_SPHERE_WIDTH*SphereStitcher.PHOTO_SPHERE_HEIGHT)
    }

    @Test fun landscapeRetainsItsIndependentNativeScaleAndPreviewRemainsSmall() {
        assertEquals(4096,SphereStitcher.renderWidth(horizontalPanorama=true,fastPreview=false))
        assertEquals(2048,SphereStitcher.renderWidth(horizontalPanorama=false,fastPreview=true))
        assertEquals(2048,SphereStitcher.renderWidth(horizontalPanorama=true,fastPreview=true))
    }
}
