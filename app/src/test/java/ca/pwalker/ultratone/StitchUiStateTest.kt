package ca.pwalker.ultratone

import org.junit.Assert.*
import org.junit.Test

class StitchUiStateTest {
    private data class Snapshot(val id:Long,val stage:String,val result:String?=null)
    private fun mailbox()=StitchJobMailbox<Snapshot>({it.id},{it.result!=null})

    @Test fun repeatedRotationsDuringStitchDeferCameraLayoutUntilCompletion(){
        val gate=StitchLayoutGate()
        assertFalse(gate.onConfigurationChanged(stitching=true))
        assertFalse(gate.onConfigurationChanged(stitching=true))
        assertFalse(gate.onConfigurationChanged(stitching=true))
        assertTrue(gate.needsLayoutAfterStitch(currentLandscape=false,appliedLandscape=true))
        assertFalse(gate.needsLayoutAfterStitch(currentLandscape=false,appliedLandscape=false))
        assertTrue(gate.onConfigurationChanged(stitching=false))
    }

    @Test fun relayoutAfterRotatingBackToOriginalOrientation(){
        val gate=StitchLayoutGate()
        assertFalse(gate.onConfigurationChanged(true))
        assertFalse(gate.onConfigurationChanged(true))
        assertTrue(gate.needsLayoutAfterStitch(currentLandscape=true,appliedLandscape=true))
        assertFalse(gate.needsLayoutAfterStitch(currentLandscape=true,appliedLandscape=true))
    }

    @Test fun rotatingScreenReattachesToSameJobAndDoesNotLoseStage(){
        val box=mailbox()
        val received=mutableListOf<Snapshot>()
        val first:(Snapshot)->Unit={received.add(it)}
        val second:(Snapshot)->Unit={received.add(it)}
        val initial=Snapshot(1,"Matching")
        val stitching=initial.copy(stage="Stitching")
        val saved=stitching.copy(stage="Saving",result="saved")
        box.begin(initial)
        box.attach(first)
        box.detach(first)
        assertTrue(box.publish(stitching))
        box.attach(second)
        // Destruction of the previous Activity must not detach the new one.
        assertFalse(box.detach(first))
        assertTrue(box.publish(saved))
        assertEquals(listOf(initial,stitching,saved),received)
        assertFalse(box.acknowledge(1,first))
        assertEquals(saved,box.current)
        assertTrue(box.acknowledge(1,second))
        assertNull(box.current)
    }

    @Test fun completionWhilePausedIsRetainedAndAcknowledgedOnce(){
        val box=mailbox()
        val seen=mutableListOf<Snapshot>()
        val screen:(Snapshot)->Unit={seen.add(it)}
        val initial=Snapshot(8,"Matching")
        val result=initial.copy(stage="Saving",result="saved")
        box.begin(initial)
        box.attach(screen)
        assertFalse(box.acknowledge(8,screen))
        assertTrue(box.detach(screen))
        assertTrue(box.publish(result))
        assertEquals(listOf(initial),seen)
        // Ignore tardy native progress or duplicate completion.
        assertFalse(box.publish(initial.copy(stage="Stitching")))
        assertFalse(box.publish(result))
        box.attach(screen)
        assertEquals(listOf(initial,result),seen)
        assertTrue(box.acknowledge(8,screen))
        assertFalse(box.acknowledge(8,screen))
        box.begin(Snapshot(9,"Preparing"))
        assertFalse(box.publish(result))
        assertEquals(9L,box.current?.id)
    }

    @Test fun failedUiCallbackDoesNotDiscardCompletedJob(){
        val box=mailbox()
        val initial=Snapshot(1,"Matching")
        val result=initial.copy(result="saved")
        box.begin(initial)
        val old:(Snapshot)->Unit={if(it.result!=null)error("screen unavailable")}
        box.attach(old)
        try{
            box.publish(result)
            fail("Expected UI failure")
        }catch(_:IllegalStateException){}
        assertEquals(result,box.current)
        val replacement:(Snapshot)->Unit={}
        box.attach(replacement)
        assertTrue(box.acknowledge(1,replacement))
        assertNull(box.current)
    }
}
