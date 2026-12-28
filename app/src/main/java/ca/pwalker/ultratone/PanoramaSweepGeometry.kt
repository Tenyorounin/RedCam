package ca.pwalker.ultratone

import kotlin.math.*

/** Sweep plans in world coordinates. The first photo is always the shutter heading. */
internal object PanoramaSweepGeometry {
    const val STEP_DEGREES=24
    data class Plan(val basis:FloatArray,val targets:List<FloatArray>,val first:Int,val vertical:Boolean) {
        fun eligible(index:Int,done:Set<Int>):Boolean {
            if(index !in targets.indices || index in done)return false
            if(done.isEmpty())return index==first
            val n=targets.size
            return if(vertical) index-1 in done || index+1 in done
                else (index+n-1)%n in done || (index+1)%n in done
        }
    }

    fun plan(optical:FloatArray,vertical:Boolean):Plan? {
        val length=sqrt(optical.sumOf{(it*it).toDouble()}).toFloat()
        if(!length.isFinite()||length<.9f)return null
        val f=FloatArray(3){optical[it]/length}
        val n=hypot(f[0],f[1])
        // At a pole gravity alone cannot establish sweep azimuth.
        if(n<.2f)return null
        val fx=f[0]/n;val fy=f[1]/n
        if(!vertical) {
            val basis=floatArrayOf(fy,0f,fx,-fx,0f,fy,0f,1f,0f)
            val targets=(0 until 15).map{i->
                val a=2*PI*i/15;floatArrayOf(sin(a).toFloat(),0f,cos(a).toFloat())
            }
            return Plan(basis,targets,0,false)
        }
        // Tangent along increasing elevation, lateral horizontal axis and
        // the actual initial optical direction (not forced to the horizon).
        val up=floatArrayOf(-fx*f[2],-fy*f[2],n)
        val lateral=floatArrayOf(fy,-fx,0f)
        val basis=FloatArray(9){i->when(i%3){0->up[i/3];1->lateral[i/3];else->f[i/3]}}
        val pitch=Math.toDegrees(asin(f[2].coerceIn(-1f,1f).toDouble()))
        val downSteps=floor((90.0+pitch+1e-5)/STEP_DEGREES).toInt()
        val upSteps=floor((90.0-pitch+1e-5)/STEP_DEGREES).toInt()
        // A vertical sweep must not wrap past a pole or connect its extremes.
        val targets=(-downSteps..upSteps).map{i->
            val a=Math.toRadians(i*STEP_DEGREES.toDouble())
            floatArrayOf(sin(a).toFloat(),0f,cos(a).toFloat())
        }
        return Plan(basis,targets,downSteps,true)
    }
}
