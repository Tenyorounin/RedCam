package ca.pwalker.ultratone

import kotlin.math.*

/** Common-coordinate bearing observations. Depth is positive distance along a unit ray,
 * in a shared arbitrary scale. No metric position is inferred from monocular images. */
internal object SphereGeometry {
    data class V(val x:Double,val y:Double,val z:Double){
        operator fun plus(b:V)=V(x+b.x,y+b.y,z+b.z)
        operator fun minus(b:V)=V(x-b.x,y-b.y,z-b.z)
        operator fun times(s:Double)=V(x*s,y*s,z*s)
        fun dot(b:V)=x*b.x+y*b.y+z*b.z
        fun norm()=sqrt(dot(this))
        fun unit()=this*(1.0/max(norm(),1e-12))
    }
    data class Observation(val camera:Int,val ray:V,val depth:Double)
    data class Track(val observations:List<Observation>)
    data class Solution(val centers:List<V>,val landmarks:List<V>,val residual:Double,val scales:DoubleArray)
    private val zero=V(0.0,0.0,0.0)
    /** Alternating robust landmark/translation refinement with fixed sensor rotations.
     * A weak depth prior resolves otherwise unconstrained ray intersections. */
    fun solve(count:Int,tracks:List<Track>):Solution {
        require(count>1 && tracks.isNotEmpty())
        require(tracks.all{t->t.observations.size>=2 && t.observations.all{it.camera in 0 until count && it.depth>0 && it.depth.isFinite()}})
        val centers=MutableList(count){zero}
        val points=MutableList(tracks.size){zero}
        val scales=DoubleArray(count){1.0}
        repeat(80){
            for((i,t) in tracks.withIndex()){
                var sum=zero;var wsum=0.0
                for(o in t.observations){
                    val ray=o.ray.unit()
                    val predicted=centers[o.camera]+ray*(o.depth*scales[o.camera])
                    val residual=(predicted-points[i]).norm()
                    val w=1.0/max(1.0,residual/0.25)
                    sum+=predicted*w;wsum+=w
                }
                points[i]=sum*(1.0/wsum)
            }
            val sums=MutableList(count){zero};val weights=DoubleArray(count){0.1}
            val scaleNum=DoubleArray(count){0.2};val scaleDen=DoubleArray(count){0.2}
            for((i,t) in tracks.withIndex())for(o in t.observations){
                val ray=o.ray.unit()
                val target=points[i]-ray*(o.depth*scales[o.camera])
                val w=1.0/max(1.0,(target-centers[o.camera]).norm()/0.25)
                sums[o.camera]+=target*w;weights[o.camera]+=w
                scaleNum[o.camera]+=w*o.depth*(points[i]-centers[o.camera]).dot(ray)
                scaleDen[o.camera]+=w*o.depth*o.depth
            }
            for(c in 1 until count){
                centers[c]=centers[c]*0.5+sums[c]*(0.5/weights[c])
                scales[c]=(0.5*scales[c]+0.5*scaleNum[c]/scaleDen[c]).coerceIn(0.25,4.0)
            }
        }
        var error=0.0;var n=0
        for((i,t) in tracks.withIndex())for(o in t.observations){
            val d=(points[i]-centers[o.camera]).unit()-o.ray.unit()
            error+=d.dot(d);n++
        }
        return Solution(centers,points,sqrt(error/max(1,n)),scales)
    }
}
