package ca.pwalker.ultratone

import org.junit.Assert.*
import org.junit.Test
import kotlin.math.sin
import kotlin.math.cos
import kotlin.math.roundToInt

class DetailStackFusionTest {
    private fun texture(x: Double,y: Double) =
        (126+38*sin(x*0.22+y*0.11)+35*cos(y*0.29-x*0.17)+
            27*sin(x*0.47+y*0.32)+18*cos(x*0.63-y*0.53)).roundToInt().coerceIn(0,255)

    private fun gray(dx: Double,dy: Double) = DetailStackFusion.Gray(80,80,
        IntArray(80*80) { i -> texture(i%80-dx,i/80-dy) })

    @Test fun fractionalShiftRecoveredWithoutUpscaling() {
        val shift=DetailStackFusion.match(gray(0.0,0.0),gray(2.35,-1.6),6,2,true)
        assertNotNull(shift)
        assertEquals(2.35f,shift!!.x,0.35f)
        assertEquals(-1.6f,shift.y,0.35f)
    }

    @Test fun flatRegionHasNoReliableRegistration() {
        val flat=DetailStackFusion.Gray(64,64,IntArray(64*64){100})
        assertNull(DetailStackFusion.match(flat,flat,6,2,true))
    }

    @Test fun independentPatchConsensusRejectsDisagreement() {
        val shifts=listOf(DetailStackFusion.Shift(0.2f,-0.3f,2.0),
            DetailStackFusion.Shift(0.3f,-0.2f,2.1),DetailStackFusion.Shift(0.1f,-0.4f,2.3),
            DetailStackFusion.Shift(4f,4f,1.0))
        val result=DetailStackFusion.consensus(shifts)
        assertNotNull(result)
        assertEquals(0.2f,result!!.x,0.001f)
        assertNull(DetailStackFusion.consensus(listOf(
            DetailStackFusion.Shift(-3f,0f,2.0),DetailStackFusion.Shift(0f,0f,2.0),DetailStackFusion.Shift(3f,0f,2.0))))
    }

    private fun rgb(v: Int) = (255 shl 24) or (v shl 16) or (v shl 8) or v

    @Test fun stableNoiseIsReducedButSoftOrMovingEdgesRemainReference() {
        assertEquals(rgb(102),DetailStackFusion.fuse(rgb(100),rgb(100),rgb(100),rgb(104),rgb(104),rgb(104)))
        assertEquals(rgb(100),DetailStackFusion.fuse(rgb(100),rgb(140),rgb(100),rgb(110),rgb(125),rgb(110)))
        assertEquals(rgb(100),DetailStackFusion.fuse(rgb(100),rgb(100),rgb(100),rgb(130),rgb(130),rgb(130)))
        assertEquals(rgb(100),DetailStackFusion.fuse(rgb(100),rgb(100),rgb(100),rgb(104),rgb(104),rgb(104),0))
    }

    @Test fun fractionalWarpSamplesOnlyCandidate() {
        val out=IntArray(4)
        DetailStackFusion.alignedRow(intArrayOf(rgb(0),rgb(100),rgb(200),rgb(255)),
            intArrayOf(rgb(0),rgb(100),rgb(200),rgb(255)),out,0.5f,0f)
        assertEquals(rgb(50),out[0])
        assertEquals(rgb(150),out[1])
        assertEquals(0,out[3])
    }

    @Test fun hdrEligibilityLeavesSpecializedModesUnchanged() {
        assertTrue(UltraHdrOutput.eligible(ReferenceRenderer.Mode.DAY,false,false))
        assertTrue(UltraHdrOutput.eligible(ReferenceRenderer.Mode.SUNSET,false,false))
        assertFalse(UltraHdrOutput.eligible(ReferenceRenderer.Mode.DAY,false,true))
        assertFalse(UltraHdrOutput.eligible(ReferenceRenderer.Mode.DAY,true,false))
        assertFalse(UltraHdrOutput.eligible(ReferenceRenderer.Mode.CLOSE_UP,false,false))
        assertFalse(UltraHdrOutput.eligible(ReferenceRenderer.Mode.NIGHT,false,false))
        assertFalse(UltraHdrOutput.eligible(ReferenceRenderer.Mode.LONG_EXPOSURE,false,false))
    }
}
