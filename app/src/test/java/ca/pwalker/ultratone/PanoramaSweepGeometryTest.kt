package ca.pwalker.ultratone

import org.junit.Assert.*
import org.junit.Test
import kotlin.math.*

class PanoramaSweepGeometryTest {
    private fun world(plan:PanoramaSweepGeometry.Plan,i:Int)=FloatArray(3){j->
        val t=plan.targets[i]
        plan.basis[j*3]*t[0]+plan.basis[j*3+1]*t[1]+plan.basis[j*3+2]*t[2]
    }
    @Test fun portraitRingPreservesWrapAndOriginalTargetCount(){
        val plan=PanoramaSweepGeometry.plan(floatArrayOf(1f,0f,0f),false)!!
        assertEquals(15,plan.targets.size)
        assertEquals(0,plan.first)
        assertTrue(plan.eligible(14,setOf(0)))
        assertTrue(plan.eligible(1,setOf(0)))
        assertFalse(plan.eligible(7,setOf(0)))
        assertArrayEquals(floatArrayOf(1f,0f,0f),world(plan,0),1e-5f)
    }

    @Test fun verticalArcAnchorsAtShutterHeadingAndMovesUpOrDown(){
        val p=Math.toRadians(20.0)
        val direction=floatArrayOf(cos(p).toFloat(),0f,sin(p).toFloat())
        val plan=PanoramaSweepGeometry.plan(direction,true)!!
        val first=plan.first
        assertArrayEquals(direction,world(plan,first),1e-5f)
        assertTrue(plan.eligible(first,emptySet()))
        assertTrue(plan.eligible(first-1,setOf(first)))
        assertTrue(plan.eligible(first+1,setOf(first)))
        assertFalse(plan.eligible(plan.targets.lastIndex,setOf(0)))
        assertFalse(plan.eligible(0,setOf(plan.targets.lastIndex)))
        assertTrue(world(plan,first-1)[2]<direction[2])
        assertTrue(world(plan,first+1)[2]>direction[2])
        for(i in plan.targets.indices){
            val ray=world(plan,i)
            assertEquals(0f,ray[1],1e-5f)
            assertEquals(1f,sqrt(ray.sumOf{(it*it).toDouble()}).toFloat(),1e-5f)
        }
    }

    @Test fun rejectedPoleHasNoDefinedSweepAzimuth(){
        assertNull(PanoramaSweepGeometry.plan(floatArrayOf(0f,0f,1f),true))
    }
}
