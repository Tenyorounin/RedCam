package ca.pwalker.ultratone

import kotlin.math.*

/** Common-coordinate bearing observations. Depth is positive distance along a unit ray,
 * in a shared arbitrary scale. No metric position is inferred from monocular images. */
internal object SphereGeometry {
    data class V(val x:Double,val y:Double,val z:Double){
        operator fun plus(b:V)=V(x+b.x,y+b.y,z+b.z)
        operator fun minus(b:V)=V(x-b.x,y-b.y,z-b.z)
        operator fun times(s:Double)=V(x*s,y*s,z*s)
        fun cross(b:V)=V(y*b.z-z*b.y,z*b.x-x*b.z,x*b.y-y*b.x)
        fun rotate(w:V):V {val a=w.norm();if(a<1e-9)return this;val k=w*(1/a);return this*cos(a)+k.cross(this)*sin(a)+k*(k.dot(this)*(1-cos(a)))}
        fun dot(b:V)=x*b.x+y*b.y+z*b.z
        fun norm()=sqrt(dot(this))
        fun unit()=this*(1.0/max(norm(),1e-12))
    }
    data class Observation(val camera:Int,val ray:V,val depth:Double)
    data class Track(val observations:List<Observation>)
    data class Solution(val centers:List<V>,val landmarks:List<V>,val residual:Double,val scales:DoubleArray,val rotations:List<V>)
    private val zero=V(0.0,0.0,0.0)
    /** Alternating robust landmark/translation refinement with fixed sensor rotations.
     * A weak depth prior resolves otherwise unconstrained ray intersections. */
    fun solve(count:Int,tracks:List<Track>):Solution {
        require(count>1 && tracks.isNotEmpty())
        require(tracks.all{t->t.observations.size>=2 && t.observations.all{it.camera in 0 until count && it.depth>0 && it.depth.isFinite()}})
        val centers=MutableList(count){zero}
        val points=MutableList(tracks.size){zero}
        val scales=DoubleArray(count){1.0}
        val rotations=MutableList(count){zero}
        repeat(80){
            for((i,t) in tracks.withIndex()){
                var sum=zero;var wsum=0.0
                for(o in t.observations){
                    val ray=o.ray.unit().rotate(rotations[o.camera])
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
                val ray=o.ray.unit().rotate(rotations[o.camera])
                val target=points[i]-ray*(o.depth*scales[o.camera])
                val w=1.0/max(1.0,(target-centers[o.camera]).norm()/0.25)
                sums[o.camera]+=target*w;weights[o.camera]+=w
                scaleNum[o.camera]+=w*o.depth*(points[i]-centers[o.camera]).dot(ray)
                scaleDen[o.camera]+=w*o.depth*o.depth
            }
            val turns=MutableList(count){zero};val turnWeights=DoubleArray(count){12.0}
            for((i,t) in tracks.withIndex())for(o in t.observations){
                val ray=o.ray.unit().rotate(rotations[o.camera]);val target=(points[i]-centers[o.camera]).unit()
                val w=min(1.0,0.08/max(0.001,(target-ray).norm()))
                turns[o.camera]+=ray.cross(target)*w;turnWeights[o.camera]+=w
            }
            for(c in 1 until count){
                val turn=rotations[c]*0.995+turns[c]*(0.25/turnWeights[c]);rotations[c]=turn*min(1.0,0.0873/max(1e-9,turn.norm()))
                centers[c]=centers[c]*0.5+sums[c]*(0.5/weights[c])
                scales[c]=(0.5*scales[c]+0.5*scaleNum[c]/scaleDen[c]).coerceIn(0.25,4.0)
            }
        }
        var error=0.0;var n=0
        for((i,t) in tracks.withIndex())for(o in t.observations){
            val d=(points[i]-centers[o.camera]).unit()-o.ray.unit().rotate(rotations[o.camera])
            error+=d.dot(d);n++
        }
        return Solution(centers,points,sqrt(error/max(1,n)),scales,rotations)
    }
}
