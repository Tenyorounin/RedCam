package ca.pwalker.ultratone

import org.junit.Assert.*
import org.junit.Test

class PanoramaGravityTest {
    @Test fun uprightImageAxesInAllDisplayRotations() {
        val rows=listOf(floatArrayOf(0f,1f,0f),floatArrayOf(1f,0f,0f),
            floatArrayOf(0f,-1f,0f),floatArrayOf(-1f,0f,0f))
        rows.forEachIndexed { i, row ->
            assertArrayEquals(floatArrayOf(0f,1f,0f),PanoramaGravity.imageDown(row,i)!!,1e-6f)
        }
        for(i in 0..3)assertArrayEquals(floatArrayOf(0f,0f,-1f),PanoramaGravity.imageDown(floatArrayOf(0f,0f,-1f),i)!!,1e-6f)
    }
    @Test fun rejectsInvalidAttitudes() {
        assertNull(PanoramaGravity.imageDown(floatArrayOf(0f,0f,0f),0))
        assertNull(PanoramaGravity.imageDown(floatArrayOf(0f,1f,0f),-1))
        assertNull(PanoramaGravity.imageDown(floatArrayOf(Float.NaN,1f,0f),0))
    }
}
