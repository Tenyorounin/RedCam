package ca.pwalker.ultratone

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import androidx.exifinterface.media.ExifInterface
import java.io.File
import org.json.JSONObject
import kotlin.math.*

object SphereStitcher {
    data class Options(val calibration:Boolean=true,val matching:Boolean=true,val joint:Boolean=true,val mesh:Boolean=true,val exposure:Boolean=true,val feather:Boolean=true,val color:Boolean=true,val seam:Boolean=true,val depth:Boolean=true,val distortion:Boolean=true,val features:Boolean=true,val multiband:Boolean=false,val occlusion:Boolean=true,val parallax:Boolean=true,val geometry3d:Boolean=true,val fastPreview:Boolean=false,val regionSelection:Boolean=true,val preserveDepth:Boolean=true,val diagnostics:Boolean=true,val rowAware:Boolean=true,val sensorOnly:Boolean=false,val denseFlow:Boolean=true,val openCvOnly:Boolean=true,val targetMatchingMask:Boolean=false,val boundedOpenCvSolve:Boolean=true,val groupedOpenCv:Boolean=true,val jointSurfaceOpenCv:Boolean=true,val aiSurfaceOpenCv:Boolean=true,val aiGapCleanup:Boolean=true)
    private data class Frame(val pixels:IntArray,val w:Int,val h:Int,val r:FloatArray,val fx:Double,val fy:Double,val cx:Double,val cy:Double,val distortion:DoubleArray)
    private fun load(file:File, options:Options):Frame {
        val j=JSONObject(file.resolveSibling(file.nameWithoutExtension+".json").readText())
        val a=j.getJSONArray("rotationMatrix")
        val r=FloatArray(9){a.getDouble(it).toFloat()}
        val b=BitmapFactory.decodeFile(file.path,BitmapFactory.Options().apply{inSampleSize=2}) ?: error("Invalid JPEG")
        val w=b.width;val h=b.height
        val p=IntArray(w*h);b.getPixels(p,0,w,0,0,w,h);b.recycle()
        val ex=ExifInterface(file.path)
        val focal=ex.getAttributeDouble(ExifInterface.TAG_FOCAL_LENGTH,0.0)
        val sw=j.optDouble("sensorWidthMm",0.0);val sh=j.optDouble("sensorHeightMm",0.0)
        val fx=if(options.calibration && focal>0 && sw>0) focal*w/sw else w/1.35
        val fy=if(options.calibration && focal>0 && sh>0) focal*h/sh else fx
        val coefficients=j.optJSONArray("lensDistortion")
        return Frame(p,w,h,r,fx,fy,w/2.0,h/2.0,DoubleArray(5){if(options.distortion) coefficients?.optDouble(it,0.0) ?: 0.0 else 0.0})
    }
    private fun File.resolveSibling(name:String)=File(parentFile,name)
    private fun lum(c:Int)=((c shr 16 and 255)*77+(c shr 8 and 255)*150+(c and 255)*29)/256
    private fun sample(f:Frame,x:Double,y:Double,z:Double):Int {
        val r=f.r
        val d=-(r[2]*x+r[5]*y+r[8]*z)
        if(d<=0.0)return 0
        val nx=-(r[1]*x+r[4]*y+r[7]*z)/d
        val ny=-(r[0]*x+r[3]*y+r[6]*z)/d
        val rr=nx*nx+ny*ny;val k=f.distortion
        val radial=1+k[0]*rr+k[1]*rr*rr+k[2]*rr*rr*rr
        val u=f.cx+f.fx*(nx*radial+2*k[3]*nx*ny+k[4]*(rr+2*nx*nx))
        val v=f.cy+f.fy*(ny*radial+k[3]*(rr+2*ny*ny)+2*k[4]*nx*ny)
        val ix=u.toInt();val iy=v.toInt()
        if(u<0||v<0||ix>=f.w-1||iy>=f.h-1)return 0
        val edge=min(min(u,f.w-1-u)/f.w,min(v,f.h-1-v)/f.h)
        val weight=(edge*510).toInt().coerceIn(1,255)
        val a=f.pixels[iy*f.w+ix];val b=f.pixels[iy*f.w+ix+1];val c=f.pixels[(iy+1)*f.w+ix];val e=f.pixels[(iy+1)*f.w+ix+1]
        val tx=u-ix;val ty=v-iy
        var rgb=0
        for(sh in 16 downTo 0 step 8){
            val value=((a shr sh and 255)*(1-tx)+(b shr sh and 255)*tx)*(1-ty)+((c shr sh and 255)*(1-tx)+(e shr sh and 255)*tx)*ty
            rgb=rgb or (value.roundToInt().coerceIn(0,255) shl sh)
        }
        return rgb or (weight shl 24)
    }
    fun stitch(dir:File,out:File,options:Options=Options(),context:android.content.Context?=null,progress:(String)->Unit) {
        val files=dir.listFiles()?.filter{it.extension=="jpg"}?.sortedBy{it.nameWithoutExtension.substringAfterLast('-').toIntOrNull() ?: 0} ?: error("No frames")
        require(files.isNotEmpty())
        val width=if(options.fastPreview)2048 else 4096;val height=width/2
        if(options.openCvOnly){
            stitchOpenCv(files,dir,out,width,height,options,context,progress)
            return
        }
        val scale=width/512
        val lowW=512;val lowH=256
        val reference=IntArray(lowW*lowH)
        val weights=IntArray(lowW*lowH)
        
        val red=FloatArray(width*height);val green=FloatArray(width*height);val blue=FloatArray(width*height);val total=FloatArray(width*height)
        val coarseR=FloatArray(lowW*lowH);val coarseG=FloatArray(lowW*lowH);val coarseB=FloatArray(lowW*lowH);val coarseW=FloatArray(lowW*lowH)
        val fineR=red;val fineG=green;val fineB=blue;val fineW=total
        val started=android.os.SystemClock.elapsedRealtime()
        val depthEstimator=if(options.depth && context!=null) runCatching{RelativeDepthEstimator(context)}.getOrNull() else null
        val first=load(files[files.size/2],options)
        val heading=atan2(-first.r[2].toDouble(),-first.r[5].toDouble())
        fun ray(px:Double,py:Double,w:Int,h:Int):DoubleArray {
            val a=(px/w-0.5)*2*PI+heading
            val b=(0.5-py/h)*PI
            return doubleArrayOf(sin(a)*cos(b),cos(a)*cos(b),sin(b))
        }
        // Project each original independently; no accumulated mosaic participates in global matching.
        val projections=files.mapIndexed { index,file ->
            progress("Preparing overlap ${index+1}/${files.size}")
            val f=load(file,options)
            IntArray(lowW*lowH){i->
                val v=ray(i%lowW+0.5,i/lowW+0.5,lowW,lowH)
                sample(f,v[0],v[1],v[2])
            }
        }
        // Build native-image ORB tracks with sensor-constrained matching and relative depth.
        val depthCache=mutableMapOf<Int,RelativeDepthEstimator.DepthMap>()
        val pairSupport=Array(files.size){IntArray(files.size)}
        val pairShift=mutableMapOf<Pair<Int,Int>,Pair<Double,Double>>()
        fun network(pairs:List<Pair<Int,Int>>):List<List<Int>> {
            val parent=IntArray(files.size){it}
            fun root(i:Int):Int {var j=i;while(parent[j]!=j)j=parent[j];return j}
            for((a,b) in pairs)parent[root(a)]=root(b)
            return files.indices.groupBy{root(it)}.values.toList()
        }
        val reconstruction=if(options.geometry3d) runCatching {
            requireNotNull(depthEstimator){"Depth model unavailable"}
            check(org.opencv.android.OpenCVLoader.initLocal())
            val orb=org.opencv.features2d.ORB.create(1800)
            val matcher=org.opencv.features2d.DescriptorMatcher.create(org.opencv.features2d.DescriptorMatcher.BRUTEFORCE_HAMMING)
            data class Features(val points:Array<org.opencv.core.KeyPoint>,val descriptors:org.opencv.core.Mat,val rays:List<SphereGeometry.V>,val depths:DoubleArray)
            val features=mutableListOf<Features>()
            val recovery=mutableMapOf<Int,Features>()
            val sift=org.opencv.features2d.SIFT.create(1400)
            val l2=org.opencv.features2d.DescriptorMatcher.create(org.opencv.features2d.DescriptorMatcher.BRUTEFORCE)
            try {
                for((i,file) in files.withIndex()){
                    progress("3D features ${i+1}/${files.size}")
                    val f=load(file,options)
                    val bmp=BitmapFactory.decodeFile(file.path,BitmapFactory.Options().apply{inSampleSize=4}) ?: error("JPEG decode")
                    val mat=org.opencv.core.Mat();val gray=org.opencv.core.Mat();val kp=org.opencv.core.MatOfKeyPoint();val desc=org.opencv.core.Mat();val empty=org.opencv.core.Mat()
                    try{
                        org.opencv.android.Utils.bitmapToMat(bmp,mat)
                        org.opencv.imgproc.Imgproc.cvtColor(mat,gray,org.opencv.imgproc.Imgproc.COLOR_RGBA2GRAY)
                        orb.detectAndCompute(gray,empty,kp,desc)
                        val dm=depthEstimator.estimate(bmp);depthCache[i]=dm;val pts=kp.toArray()
                        val rays=pts.map{p->
                            val u=(p.pt.x*f.w/bmp.width-f.cx)/f.fx
                            val v=(p.pt.y*f.h/bmp.height-f.cy)/f.fy
                            val r=f.r
                            SphereGeometry.V(-r[1]*u-r[0]*v-r[2],-r[4]*u-r[3]*v-r[5],-r[7]*u-r[6]*v-r[8]).unit()
                        }
                        val depths=DoubleArray(pts.size){k->
                            val p=pts[k].pt;val x=(p.x*dm.width/bmp.width).toInt().coerceIn(0,dm.width-1);val y=(p.y*dm.height/bmp.height).toInt().coerceIn(0,dm.height-1)
                            1.0/(0.15+dm.values[y*dm.width+x])
                        }
                        features.add(Features(pts,desc,rays,depths))
                    }finally{bmp.recycle();mat.release();gray.release();kp.release();empty.release()}
                }
                val tracks=mutableListOf<SphereGeometry.Track>()
                for(a in features.indices)for(b in a+1 until features.size){
                    var overlap=0
                    for(k in projections[a].indices step 16)if(projections[a][k] ushr 24>20 && projections[b][k] ushr 24>20)overlap++
                    // All captured pairs remain eligible; sensor overlap is not a rejection criterion.
                    val fa=features[a];val fb=features[b]
                    if(fa.descriptors.empty()||fb.descriptors.empty())continue
                    val matches=mutableListOf<org.opencv.core.MatOfDMatch>()
                    matcher.knnMatch(fa.descriptors,fb.descriptors,matches,2)
                    val accepted=mutableListOf<SphereGeometry.Track>()
                    for(m in matches){
                        val p=m.toArray();m.release()
                        if(p.size<2||p[0].distance>=0.72f*p[1].distance)continue
                        val x=p[0].queryIdx;val y=p[0].trainIdx
                        if(fa.rays[x].dot(fb.rays[y])<0.94)continue
                        accepted.add(SphereGeometry.Track(listOf(SphereGeometry.Observation(a,fa.rays[x],fa.depths[x]),SphereGeometry.Observation(b,fb.rays[y],fb.depths[y]))))
                    }
                    if(accepted.size>=12){
                        tracks.addAll(accepted)
                        pairSupport[a][b]=accepted.size;pairSupport[b][a]=accepted.size
                        val shifts=accepted.map{track->
                            val u=track.observations[0].ray;val v=track.observations[1].ray
                            val dx=(atan2(v.x,v.y)-atan2(u.x,u.y))*lowW/(2*PI)
                            val dy=(asin(u.z.coerceIn(-1.0,1.0))-asin(v.z.coerceIn(-1.0,1.0)))*lowH/PI
                            ((dx+lowW*1.5)%lowW-lowW/2) to dy
                        }
                        val dx=shifts.map{it.first}.sorted()[shifts.size/2]
                        val dy=shifts.map{it.second}.sorted()[shifts.size/2]
                        val consistent=shifts.count{abs(it.first-dx)<3 && abs(it.second-dy)<3}
                        if(consistent>=10 && consistent*2>=shifts.size && abs(dx)<=10 && abs(dy)<=7)pairShift[a to b]=dx to dy
                    }
                }
                // Recover weakly connected cameras with scale-invariant features.
                fun recover(i:Int):Features = recovery.getOrPut(i){
                    val f=load(files[i],options)
                    val bmp=BitmapFactory.decodeFile(files[i].path,BitmapFactory.Options().apply{inSampleSize=4}) ?: error("JPEG decode")
                    val mat=org.opencv.core.Mat();val gray=org.opencv.core.Mat();val kp=org.opencv.core.MatOfKeyPoint();val desc=org.opencv.core.Mat();val empty=org.opencv.core.Mat()
                    try{
                        org.opencv.android.Utils.bitmapToMat(bmp,mat)
                        org.opencv.imgproc.Imgproc.cvtColor(mat,gray,org.opencv.imgproc.Imgproc.COLOR_RGBA2GRAY)
                        sift.detectAndCompute(gray,empty,kp,desc)
                        val pts=kp.toArray();val dm=depthCache.getValue(i)
                        val rays=pts.map{p->
                            val u=(p.pt.x*f.w/bmp.width-f.cx)/f.fx;val v=(p.pt.y*f.h/bmp.height-f.cy)/f.fy;val r=f.r
                            SphereGeometry.V(-r[1]*u-r[0]*v-r[2],-r[4]*u-r[3]*v-r[5],-r[7]*u-r[6]*v-r[8]).unit()
                        }
                        val depths=DoubleArray(pts.size){k->val p=pts[k].pt;1.0/(0.15+dm.values[(p.y*dm.height/bmp.height).toInt().coerceIn(0,dm.height-1)*dm.width+(p.x*dm.width/bmp.width).toInt().coerceIn(0,dm.width-1)])}
                        Features(pts,desc,rays,depths)
                    }finally{bmp.recycle();mat.release();gray.release();kp.release();empty.release()}
                }
                val weak=files.indices.filter{pairSupport[it].count{n->n>0}<3}.toSet()
                val groups=network(files.indices.flatMap{a->(a+1 until files.size).filter{b->pairSupport[a][b]>0}.map{b->a to b}})
                val groupId=IntArray(files.size);groups.forEachIndexed{g,ids->ids.forEach{groupId[it]=g}}
                for(a in files.indices)for(b in a+1 until files.size){
                    if(pairSupport[a][b]>0 || (a !in weak && b !in weak && groupId[a]==groupId[b]))continue
                    var overlap=0
                    for(k in projections[a].indices step 16)if(projections[a][k] ushr 24>0 && projections[b][k] ushr 24>0)overlap++
                    if(overlap<4)continue
                    progress("Recovering overlap ${a+1} / ${b+1}")
                    val fa=recover(a);val fb=recover(b)
                    if(fa.descriptors.empty()||fb.descriptors.empty())continue
                    val forward=mutableListOf<org.opencv.core.MatOfDMatch>();val reverse=mutableListOf<org.opencv.core.MatOfDMatch>()
                    l2.knnMatch(fa.descriptors,fb.descriptors,forward,2);l2.knnMatch(fb.descriptors,fa.descriptors,reverse,2)
                    val back=IntArray(fb.points.size){-1}
                    for(m in reverse){val p=m.toArray();m.release();if(p.size>=2&&p[0].distance<0.8f*p[1].distance)back[p[0].queryIdx]=p[0].trainIdx}
                    val candidates=mutableListOf<SphereGeometry.Track>()
                    for(m in forward){val p=m.toArray();m.release();if(p.size<2||p[0].distance>=0.8f*p[1].distance)continue
                        val x=p[0].queryIdx;val y=p[0].trainIdx
                        if(back[y]!=x||fa.rays[x].dot(fb.rays[y])<0.88)continue
                        candidates.add(SphereGeometry.Track(listOf(SphereGeometry.Observation(a,fa.rays[x],fa.depths[x]),SphereGeometry.Observation(b,fb.rays[y],fb.depths[y]))))
                    }
                    if(candidates.size<10)continue
                    val shifts=candidates.map{t->val u=t.observations[0].ray;val v=t.observations[1].ray;v-u}
                    val center=SphereGeometry.V(shifts.map{it.x}.sorted()[shifts.size/2],shifts.map{it.y}.sorted()[shifts.size/2],shifts.map{it.z}.sorted()[shifts.size/2])
                    val accepted=candidates.filterIndexed{i,_->(shifts[i]-center).norm()<0.12}
                    if(accepted.size>=10&&accepted.size*2>=candidates.size){tracks.addAll(accepted);pairSupport[a][b]=accepted.size;pairSupport[b][a]=accepted.size}
                }
                // Evaluate the independent rotation graph against the same feature tracks.
                // Diagnostic-only until held-out datasets confirm a reliable improvement.
                // Production geometry and frame metadata remain unchanged.
                runCatching {
                    val matches = tracks.mapNotNull { track ->
                        if (track.observations.size != 2) null else {
                            val a = track.observations[0]
                            val b = track.observations[1]
                            SphereRotationGraph.Match(
                                a.camera, b.camera,
                                SphereRotationGraph.Vec(a.ray.x, a.ray.y, a.ray.z),
                                SphereRotationGraph.Vec(b.ray.x, b.ray.y, b.ray.z)
                            )
                        }
                    }
                    val result = SphereRotationGraph.refine(files.size, matches)
                    android.util.Log.i("UltraToneSphere",
                        "RotationGraph diagnostic: matches=${result.matchCount} " +
                        "initialDeg=${result.initialRmsDegrees} " +
                        "finalDeg=${result.finalRmsDegrees} accepted=${result.accepted}")
                }.onFailure {
                    android.util.Log.w("UltraToneSphere", "RotationGraph diagnostic failed", it)
                }
                require(tracks.size>=60){"Insufficient 3D correspondences"}
                val solved=SphereGeometry.solve(files.size,tracks)
                val baseline=sqrt(tracks.map{val o=it.observations;(o[0].ray-o[1].ray).norm().pow(2)/4}.average())
                require(solved.residual<baseline && solved.centers.all{it.norm()<3.0}){"3D fit rejected"}
                android.util.Log.i("UltraToneSphere","3D tracks=${tracks.size} residual=${solved.residual} baseline=$baseline")
                solved
            }finally{features.forEach{it.descriptors.release()};recovery.values.forEach{it.descriptors.release()};orb.clear();matcher.clear();sift.clear();l2.clear()}
        }.getOrElse{depthEstimator?.close();throw IllegalStateException("3D reconstruction failed: "+it.message,it)} else null
        // Classify by recorded target elevation, not capture order.
        val layers=IntArray(files.size){i->
            val j=JSONObject(files[i].resolveSibling(files[i].nameWithoutExtension+".json").readText())
            val target=j.optJSONArray("targetDirection")
            val z=target?.optDouble(1,Double.NaN) ?: Double.NaN
            val elevation=if(z.isFinite())asin(z.coerceIn(-1.0,1.0))*180/PI else {
                val m=j.getJSONArray("rotationMatrix");asin((-m.getDouble(8)).coerceIn(-1.0,1.0))*180/PI
            }
            (elevation/45).roundToInt().coerceIn(-2,2)
        }
        val hierarchical=options.rowAware && options.geometry3d
        val layerCounts=(-2..2).map{layer->layers.count{it==layer}}
        if(files.size==28)require(layerCounts==listOf(1,8,10,8,1)){"Unexpected capture layers: $layerCounts"}
        progress("Capture layers: "+layerCounts.joinToString("/"))
        data class Edge(val a:Int,val b:Int,val dx:Double,val dy:Double,val weight:Double)
        val edges=mutableListOf<Edge>()
        val orderedPairs=projections.indices.flatMap{a->(a+1 until projections.size).map{b->a to b}}.sortedBy{(a,b)->abs(layers[a]-layers[b])}
        for((a,b) in orderedPairs){
            val p=projections[a];val q=projections[b]
            val candidates=ArrayList<Int>()
            for(y in 8 until lowH-8 step 4)for(x in 0 until lowW step 4){
                val i=y*lowW+x
                if(p[i] ushr 24>20 && q[i] ushr 24>20)candidates.add(i)
            }
            if(candidates.size<35)continue
            var best=Double.POSITIVE_INFINITY;var zero=Double.POSITIVE_INFINITY
            var bx=0;var by=0;var support=0
            for(dy in if(options.matching) -7..7 else 0..0)for(dx in if(options.matching) -10..10 else 0..0){
                var cost=0.0;var n=0
                for(i in candidates){
                    val x=i%lowW;val y=i/lowW
                    val j=(y+dy)*lowW+(x+dx+lowW)%lowW
                    val ir=y*lowW+(x+1)%lowW
                    val jr=(y+dy)*lowW+(x+dx+1+lowW)%lowW
                    if(q[j] ushr 24<15||q[j+lowW] ushr 24<15||p[i+lowW] ushr 24<15||p[ir] ushr 24<15||q[jr] ushr 24<15)continue
                    val ax=lum(p[ir])-lum(p[i]);val ay=lum(p[i+lowW])-lum(p[i])
                    val bxg=lum(q[jr])-lum(q[j]);val byg=lum(q[j+lowW])-lum(q[j])
                    if(abs(ax)+abs(ay)<12)continue
                    cost+=min(60,abs(ax-bxg)+abs(ay-byg));n++
                }
                if(n<30)continue
                val score=cost/n+0.18*(abs(dx)+abs(dy))+4.0*(1.0-n.toDouble()/candidates.size)
                if(dx==0&&dy==0)zero=score
                if(score<best){best=score;bx=dx;by=dy;support=n}
            }
            if(options.features && options.matching){
                // Sparse binary census descriptors on textured, sensor-projected overlap.
                fun descriptor(im:IntArray,x:Int,y:Int):Int {
                    val center=lum(im[y*lowW+x]);var bits=0
                    for(oy in -2..2)for(ox in -2..2){
                        if(ox==0&&oy==0)continue
                        bits=(bits shl 1) or if(lum(im[(y+oy)*lowW+(x+ox+lowW)%lowW])>center)1 else 0
                    }
                    return bits
                }
                val votes=mutableListOf<Pair<Int,Int>>()
                for(i in candidates){
                    val x=i%lowW;val y=i/lowW
                    if(y<12||y>=lowH-12)continue
                    val center=lum(p[i])
                    if(abs(center-lum(p[i+lowW]))+abs(center-lum(p[y*lowW+(x+1)%lowW]))<25)continue
                    val d=descriptor(p,x,y);var bestD=25;var second=25;var vx=0;var vy=0
                    for(sy in -7..7)for(sx in -10..10){
                        val xx=(x+sx+lowW)%lowW;val yy=y+sy
                        if(q[yy*lowW+xx] ushr 24<25)continue
                        val dist=Integer.bitCount(d xor descriptor(q,xx,yy))
                        if(dist<bestD){second=bestD;bestD=dist;vx=sx;vy=sy}else if(dist<second)second=dist
                    }
                    if(bestD<=5 && bestD+2<second)votes.add(vx to vy)
                }
                if(votes.size>=8){
                    val mode=votes.maxByOrNull{v->votes.count{abs(it.first-v.first)<=1&&abs(it.second-v.second)<=1}}!!
                    val inliers=votes.filter{abs(it.first-mode.first)<=1&&abs(it.second-mode.second)<=1}
                    if(inliers.size>=8 && inliers.size*2>=votes.size){
                        bx=inliers.map{it.first}.average().roundToInt();by=inliers.map{it.second}.average().roundToInt()
                        support=max(support,inliers.size*3)
                        if(zero.isFinite())best=min(best,zero*0.85)
                    }
                }
            }
            if(zero.isFinite() && best.isFinite() && (bx==0&&by==0 || best<zero*0.90 || (layers[a]==layers[b] && zero<12 && support>=60))){
                if(layers[a]==layers[b] && zero<12 && best>zero*0.90){bx=0;by=0}
                edges.add(Edge(a,b,bx.toDouble(),by.toDouble(),(support/60.0).coerceIn(0.5,5.0)))
            }
        }
        // Feature-supported shifts recover links rejected by the gradient-only matcher.
        for((pair,shift) in pairShift){
            val (a,b)=pair
            if(edges.none{it.a==a&&it.b==b})edges.add(Edge(a,b,shift.first,shift.second,0.5))
        }
        val featurePairs=files.indices.flatMap{a->(a+1 until files.size).filter{b->pairSupport[a][b]>0}.map{b->a to b}}
        val featureComponents=network(featurePairs)
        
        val connected=featureComponents.maxOf{it.size}
        progress("3D: ${featurePairs.size} pairs, ${connected}/${files.size} connected")
        // Structural line constraints in the common spherical projection. Local line
        // segments are compared only inside shared coverage, with orientation and length gates.
        val verticalSlope=DoubleArray(files.size)
        val verticalSupport=IntArray(files.size)
        if(options.geometry3d && options.matching){
            val detector=org.opencv.imgproc.Imgproc.createLineSegmentDetector()
            data class Segment(val x:Double,val y:Double,val angle:Double,val length:Double)
            val lines=projections.map{im->
                val gray=org.opencv.core.Mat(lowH,lowW,org.opencv.core.CvType.CV_8UC1)
                val output=org.opencv.core.Mat()
                try{
                    gray.put(0,0,ByteArray(im.size){i->if(im[i] ushr 24>30)lum(im[i]).toByte() else 0})
                    detector.detect(gray,output)
                    (0 until output.rows()).mapNotNull{k->
                        val p=output.get(k,0);if(p==null||p.size<4)null else {
                            val dx=p[2]-p[0];val dy=p[3]-p[1];val len=hypot(dx,dy)
                            val x=(p[0]+p[2])/2;val y=(p[1]+p[3])/2
                            val valid=(0..4).all{j->val xx=(p[0]+dx*j/4).roundToInt();val yy=(p[1]+dy*j/4).roundToInt();xx in 2 until lowW-2&&yy in 2 until lowH-2&&im[yy*lowW+xx] ushr 24>50}
                            if(len<12||!valid)null else Segment(x,y,atan2(dy,dx),len)
                        }
                    }.sortedByDescending{it.length}.take(100)
                }finally{gray.release();output.release()}
            }
            for(i in lines.indices){
                val candidates=lines[i].filter{it.length>=18 && abs(cos(it.angle))<0.17 && it.y in 35.0..220.0}
                val slopes=candidates.map{cos(it.angle)/sin(it.angle)}.sorted()
                if(slopes.size>=3){
                    val median=slopes[slopes.size/2]
                    val consistent=slopes.filter{abs(it-median)<0.035}
                    if(consistent.size>=3 && consistent.size*2>=slopes.size){verticalSlope[i]=median.coerceIn(-0.06,0.06);verticalSupport[i]=consistent.size}
                }
            }
            detector.clear()
            for(a in lines.indices)for(b in a+1 until lines.size){
                if(edges.any{it.a==a&&it.b==b})continue
                val votes=mutableListOf<Pair<Double,Double>>()
                for(u in lines[a]){
                    val candidates=lines[b].filter{v->abs(sin(u.angle-v.angle))<0.12 && abs(ln(u.length/v.length))<0.5 && abs(u.x-v.x)<12 && abs(u.y-v.y)<9}
                    if(candidates.size==1){val v=candidates[0];votes.add((v.x-u.x) to (v.y-u.y))}
                }
                if(votes.size<4)continue
                val dx=votes.map{it.first}.sorted()[votes.size/2];val dy=votes.map{it.second}.sorted()[votes.size/2]
                val n=votes.count{abs(it.first-dx)<2.5&&abs(it.second-dy)<2.5}
                if(n>=4&&n*2>=votes.size&&abs(dx)<=10&&abs(dy)<=7)edges.add(Edge(a,b,dx,dy,0.4))
            }
        }
        val localComponents=network(edges.map{it.a to it.b})
        // Robust joint graph relaxation with a sensor prior on every node.
        val gx=DoubleArray(files.size);val gy=DoubleArray(files.size)
        repeat(if(options.joint && options.matching) 60 else 0){
            val nx=DoubleArray(files.size);val ny=DoubleArray(files.size);val nw=DoubleArray(files.size){i->if(hierarchical && layers[i]==0)12.0 else 1.5}
            for(e in edges){
                val residual=hypot(gx[e.b]-gx[e.a]-e.dx,gy[e.b]-gy[e.a]-e.dy)
                val w=e.weight*min(1.0,3.0/max(0.001,residual))*(if(hierarchical && layers[e.a]==layers[e.b])2.0 else 1.0)
                nx[e.a]+=w*(gx[e.b]-e.dx);ny[e.a]+=w*(gy[e.b]-e.dy);nw[e.a]+=w
                nx[e.b]+=w*(gx[e.a]+e.dx);ny[e.b]+=w*(gy[e.a]+e.dy);nw[e.b]+=w
            }
            for(i in gx.indices){gx[i]=(0.5*gx[i]+0.5*nx[i]/nw[i]).coerceIn(-10.0,10.0);gy[i]=(0.5*gy[i]+0.5*ny[i]/nw[i]).coerceIn(-7.0,7.0)}
        }
        if(hierarchical){
            // Preserve relative alignment within each row: shrink individual shifts
            // toward the robust row shift, anchoring the middle to sensor geometry.
            for(layer in -2..2){
                val ids=files.indices.filter{layers[it]==layer};if(ids.isEmpty())continue
                val x=ids.map{gx[it]}.sorted()[ids.size/2];val y=ids.map{gy[it]}.sorted()[ids.size/2]
                for(i in ids){gx[i]=if(layer==0)0.0 else x+0.25*(gx[i]-x);gy[i]=if(layer==0)0.0 else y+0.25*(gy[i]-y)}
            }
        }
        data class RenderPlan(val file:File,val mx:FloatArray,val my:FloatArray,val cols:Int,val rows:Int,val step:Int,val gains:DoubleArray,val mask:FloatArray)
        val plans=mutableListOf<RenderPlan>()
        val accepted=BooleanArray(files.size)
        val errorBefore=DoubleArray(files.size){-1.0};val errorAfter=DoubleArray(files.size){-1.0}
        val geometryStarted=android.os.SystemClock.elapsedRealtime()
        try { for((index,file) in files.withIndex()){
            progress("Geometry ${index+1}/${files.size} • 3D ${featurePairs.size} / local ${edges.size} pairs")
            val f=load(file,options)
            val projected=projections[index]
            val depthMap=depthCache[index] ?: depthEstimator?.let { estimator ->
                val bitmap=BitmapFactory.decodeFile(file.path,BitmapFactory.Options().apply{inSampleSize=8})
                if(bitmap==null)null else try{estimator.estimate(bitmap)}finally{bitmap.recycle()}
            }
            fun depthAt(x:Int,y:Int):Float {
                val map=depthMap ?: return 0.5f
                val v=ray(x+0.5,y+0.5,lowW,lowH);val r=f.r
                val d=-(r[2]*v[0]+r[5]*v[1]+r[8]*v[2])
                if(d<=0)return 0.5f
                val u=(f.cx-f.fx*(r[1]*v[0]+r[4]*v[1]+r[7]*v[2])/d)/f.w
                val t=(f.cy-f.fy*(r[0]*v[0]+r[3]*v[1]+r[6]*v[2])/d)/f.h
                if(u !in 0.0..1.0 || t !in 0.0..1.0)return 0.5f
                return map.values[(t*map.height).toInt().coerceIn(0,map.height-1)*map.width+(u*map.width).toInt().coerceIn(0,map.width-1)]
            }
            val dx=gx[index].roundToInt();val dy=gy[index].roundToInt()
            val anchor=hierarchical && layers[index]==0
            // Build local reference exclusively from independently aligned neighboring originals.
            reference.fill(0);weights.fill(0)
            for(e in edges){
                val other=if(e.a==index)e.b else if(e.b==index)e.a else continue
                if(hierarchical && (layers[other]==layers[index] || abs(layers[other])>=abs(layers[index])))continue
                val p=projections[other]
                val ox=gx[other].roundToInt();val oy=gy[other].roundToInt()
                for(y in 0 until lowH){
                    val yy=y+oy;if(yy !in 0 until lowH)continue
                    for(x in 0 until lowW){
                        val i=y*lowW+x;val c=p[yy*lowW+(x+ox+lowW)%lowW];val w=c ushr 24
                        if(w>weights[i]){weights[i]=w;reference[i]=c}
                    }
                }
            }
            // Local overlap registration: bounded gradient patch search, regularized to global shift.
            val step=16;val cols=lowW/step;val rows=lowH/step
            val mx=FloatArray(cols*rows){dx.toFloat()};val my=FloatArray(cols*rows){dy.toFloat()}
            val confidence=FloatArray(cols*rows)
            if(options.mesh && !anchor && !options.sensorOnly) for(gy in 1 until rows-1)for(gx in 0 until cols){
                val cx=gx*step;val cy=gy*step;val k=gy*cols+gx
                var bestLocal=Double.POSITIVE_INFINITY;var baseline=Double.POSITIVE_INFINITY
                var bx=dx;var by=dy
                for(sy in dy-5..dy+5)for(sx in dx-6..dx+6){
                    var cost=0.0;var n=0
                    for(oy in -6..6 step 2)for(ox in -6..6 step 2){
                        val yy=cy+oy;val ty=yy+sy
                        if(yy<1||yy>=lowH-1||ty<1||ty>=lowH-1)continue
                        val i=yy*lowW+(cx+ox+lowW)%lowW
                        val j=ty*lowW+(cx+ox+sx+lowW)%lowW
                        if(weights[i]<20||projected[j] ushr 24 <20||weights[i+lowW]<20||projected[j+lowW] ushr 24 <20)continue
                        val a=lum(reference[i])-lum(reference[i+lowW]);val b=lum(projected[j])-lum(projected[j+lowW])
                        val ar=lum(reference[i])-lum(reference[yy*lowW+(cx+ox+1+lowW)%lowW]);val br=lum(projected[j])-lum(projected[ty*lowW+(cx+ox+sx+1+lowW)%lowW])
                        if(abs(a)+abs(b)+abs(ar)+abs(br)<16)continue
                        cost+=min(45,abs(a-b))+min(45,abs(ar-br));n++
                    }
                    if(n>=10){
                        val score=cost/n+0.35*(abs(sx-dx)+abs(sy-dy))
                        if(sx==dx&&sy==dy)baseline=score
                        if(score<bestLocal){bestLocal=score;bx=sx;by=sy}
                    }
                }
                if(baseline.isFinite() && bestLocal<baseline*0.8){mx[k]=bx.toFloat();my[k]=by.toFloat();confidence[k]=1f}
            }
            val depths=FloatArray(cols*rows){k->depthAt(k%cols*step,k/cols*step)}
            // Reproject a common virtual viewpoint using the fitted camera center and
            // per-image depth scale. Blend with the measured local field only where supported.
            if(reconstruction!=null && depthMap!=null && !anchor && !options.sensorOnly){
                val center=reconstruction.centers[index]
                val scale=reconstruction.scales[index]
                for(k in mx.indices){
                    val x=k%cols*step;val y=k/cols*step
                    if(projected[y*lowW+x] ushr 24<20)continue
                    val v=ray(x+0.5,y+0.5,lowW,lowH)
                    val world=SphereGeometry.V(v[0],v[1],v[2])
                    val distance=scale/(0.15+depths[k])
                    val source=(world*distance-center).unit().rotate(reconstruction.rotations[index]*(-1.0))
                    val az=atan2(source.x,source.y)-heading
                    val sx=((az/(2*PI)+0.5)*lowW-x-0.5+lowW*1.5)%lowW-lowW/2
                    val sy=(0.5-asin(source.z.coerceIn(-1.0,1.0))/PI)*lowH-y-0.5
                    if(abs(sx)<24 && abs(sy)<20){
                        val w=if(hierarchical) {if(confidence[k]>0)0.2 else 0.0} else if(confidence[k]>0)0.25 else 0.8
                        mx[k]=(mx[k]*(1-w)+sx*w).toFloat()
                        my[k]=(my[k]*(1-w)+sy*w).toFloat()
                    }
                }
            }
            // Fit a depth-dependent displacement field to reliable local correspondences.
            // Relative inverse depth is not metric; coefficients are angular pixel offsets.
            if(options.parallax && options.mesh && depthMap!=null){
                val valid=confidence.indices.filter{confidence[it]>0f}
                if(valid.size>=8){
                    val mean=valid.map{depths[it].toDouble()}.average()
                    val variance=valid.sumOf{(depths[it]-mean).pow(2)}
                    if(variance>0.04){
                        fun fit(grid:FloatArray,base:Int){
                            val offset=valid.map{grid[it].toDouble()-base}.average()
                            val slope=(valid.sumOf{(depths[it]-mean)*(grid[it]-base-offset)}/(variance+0.15)).coerceIn(-12.0,12.0)
                            val before=valid.sumOf{(grid[it]-base).toDouble().pow(2)}
                            val after=valid.sumOf{(grid[it]-base-offset-slope*(depths[it]-mean)).pow(2)}
                            if(after<before*0.75){
                                for(k in grid.indices)if(confidence[k]==0f && projected[(k/cols*step)*lowW+k%cols*step] ushr 24>20){
                                    grid[k]=(base+offset+slope*(depths[k]-mean)).coerceIn(base-6.0,base+6.0).toFloat()
                                }
                            }
                        }
                        fit(mx,dx);fit(my,dy)
                    }
                }
            }
            repeat(3){
                val nx=mx.copyOf();val ny=my.copyOf()
                for(y in 1 until rows-1)for(x in 0 until cols){
                    val k=y*cols+x
                    val neighbors=intArrayOf(y*cols+(x+cols-1)%cols,y*cols+(x+1)%cols,k-cols,k+cols)
                    val anchor=if(confidence[k]>0) 4f else 0.5f
                    var ax=mx[k]*anchor;var ay=my[k]*anchor;var aw=anchor
                    for(n in neighbors){val w=if(depthMap!=null) exp(-8f*abs(depths[k]-depths[n])) else 1f;ax+=mx[n]*w;ay+=my[n]*w;aw+=w}
                    nx[k]=ax/aw;ny[k]=ay/aw
                }
                nx.copyInto(mx);ny.copyInto(my)
            }
            fun shift(grid:FloatArray,x:Double,y:Double):Double{
                val xx=x/step;val yy=(y/step).coerceIn(0.0,rows-1.001)
                val ix=floor(xx).toInt();val iy=floor(yy).toInt()
                val a=xx-ix;val b=yy-iy
                val l=(ix+cols)%cols;val r=(l+1)%cols
                return (grid[iy*cols+l]*(1-a)+grid[iy*cols+r]*a)*(1-b)+(grid[(iy+1)*cols+l]*(1-a)+grid[(iy+1)*cols+r]*a)*b
            }
            // Compare candidate correction against unchanged sensor projection on
            // identical valid samples; reject unsupported or coverage-losing warps.
            if(hierarchical || options.sensorOnly){
                if(anchor || options.sensorOnly){mx.fill(0f);my.fill(0f)}
                else {
                    // Conservative longitude shear from consensus of near-vertical lines.
                    // The correction must also pass independent overlap validation.
                    if(verticalSupport[index]>=3){
                        val centerY=projected.indices.filter{projected[it] ushr 24>50}.map{it/lowW}.average()
                        if(centerY.isFinite())for(k in mx.indices)mx[k]+=(verticalSlope[index]*(k/cols*step-centerY)).coerceIn(-3.0,3.0).toFloat()
                    }
                    var before=0.0;var after=0.0;var n=0;var lost=0;var original=0
                    for(y in 2 until lowH-2 step 2)for(x in 0 until lowW step 2){
                        val i=y*lowW+x
                        if(projected[i] ushr 24>20)original++
                        val yy=y+shift(my,x.toDouble(),y.toDouble()).roundToInt()
                        val xx=(x+shift(mx,x.toDouble(),y.toDouble()).roundToInt()+lowW)%lowW
                        if(yy !in 0 until lowH-1 || projected[yy*lowW+xx] ushr 24<=20){if(projected[i] ushr 24>20)lost++;continue}
                        val j=yy*lowW+xx
                        if(weights[i]<30||weights[i+lowW]<30||projected[i] ushr 24<30||projected[i+lowW] ushr 24<30||projected[j+lowW] ushr 24<30)continue
                        val a=lum(reference[i])-lum(reference[i+lowW])
                        before+=abs(a-(lum(projected[i])-lum(projected[i+lowW])))
                        after+=abs(a-(lum(projected[j])-lum(projected[j+lowW])));n++
                    }
                    if(n>0){errorBefore[index]=before/n;errorAfter[index]=after/n}
                    if(n<40 || after>=before*0.95 || lost>original*0.08){mx.fill(0f);my.fill(0f)}else accepted[index]=true
                }
            }
            var sumA=0.0;var sumB=0.0;var count=0
            val ca=DoubleArray(3);val cbSum=DoubleArray(3)
            for(y in 12 until lowH-12)for(x in 0 until lowW){
                val i=y*lowW+x;val j=(y+dy)*lowW+(x+dx+lowW)%lowW
                if(weights[i]>40 && projected[j] ushr 24 >40){sumA+=lum(reference[i]);sumB+=lum(projected[j]);count++;for(k in 0..2){val sh=16-8*k;ca[k]+=(reference[i] shr sh and 255);cbSum[k]+=(projected[j] shr sh and 255)}}
            }
            val gain=if(options.exposure && count>100 && sumB>0) (sumA/sumB).coerceIn(0.8,1.25) else 1.0
            val gains=DoubleArray(3){k->if(options.color && count>100 && cbSum[k]>0 && sumA>0 && sumB>0) gain*(ca[k]/cbSum[k]/(sumA/sumB)).coerceIn(0.9,1.1) else gain}
            // Smooth overlap disagreement into a regional confidence mask, never hard pixel switches.
            var mask=FloatArray(lowW*lowH){1f}
            if(options.seam){
                for(y in 0 until lowH)for(x in 0 until lowW){
                    val i=y*lowW+x;val yy=y+shift(my,x.toDouble(),y.toDouble()).roundToInt()
                    if(yy !in 0 until lowH || weights[i]<30)continue
                    val c=projected[yy*lowW+(x+shift(mx,x.toDouble(),y.toDouble()).roundToInt()+lowW)%lowW]
                    val w=c ushr 24
                    if(w<20)continue
                    val delta=abs(lum(reference[i])-lum(c)*gain)
                    if(options.occlusion && w<weights[i])mask[i]=(1.0/(1.0+delta/20.0)).toFloat()
                }
                repeat(5){
                    val next=mask.copyOf()
                    for(y in 1 until lowH-1)for(x in 0 until lowW){
                        val i=y*lowW+x
                        next[i]=(mask[i]*4+mask[y*lowW+(x+lowW-1)%lowW]+mask[y*lowW+(x+1)%lowW]+mask[i-lowW]+mask[i+lowW])/8
                    }
                    mask=next
                }
            }
            for(y in 0 until lowH)for(x in 0 until lowW){
                val yy=y+shift(my,x.toDouble(),y.toDouble()).roundToInt();if(yy !in 0 until lowH)continue
                val i=y*lowW+x;val c=projected[yy*lowW+(x+shift(mx,x.toDouble(),y.toDouble()).roundToInt()+lowW)%lowW];val w=c ushr 24
                if(w>weights[i]){reference[i]=c;weights[i]=w}
            }
            // Two-band blend: low frequencies use broad support, detail uses narrow support.
            val lowColor=IntArray(lowW*lowH)
            if(options.multiband){
                for(y in 0 until lowH)for(x in 0 until lowW){
                    var r=0;var g=0;var b=0;var n=0
                    for(oy in -2..2)for(ox in -2..2){
                        val yy=(y+oy).coerceIn(0,lowH-1)
                        val ty=yy+shift(my,(x+ox+lowW).rem(lowW).toDouble(),yy.toDouble()).roundToInt()
                        if(ty !in 0 until lowH)continue
                        val xx=(x+ox+lowW)%lowW
                        val c=projected[ty*lowW+(xx+shift(mx,xx.toDouble(),yy.toDouble()).roundToInt()+lowW)%lowW]
                        if(c ushr 24<10)continue
                        r+=c shr 16 and 255;g+=c shr 8 and 255;b+=c and 255;n++
                    }
                    if(n>0)lowColor[y*lowW+x]=0xff000000.toInt() or ((r/n) shl 16) or ((g/n) shl 8) or (b/n)
                }
            }
            plans.add(RenderPlan(file,mx.copyOf(),my.copyOf(),cols,rows,step,gains.copyOf(),mask.copyOf()))
        }
        } finally { depthEstimator?.close() }
        // Dense registration uses the original sensor projections, independently
        // of the sparse match graph. Process from the middle outward.
        val flowPairs=IntArray(files.size);val flowSamples=IntArray(files.size)
        val flowNodes=IntArray(files.size)
        if(options.denseFlow && hierarchical && !options.sensorOnly){
            check(org.opencv.android.OpenCVLoader.initLocal())
            val dw=1024;val dh=512
            val dense=files.mapIndexed{index,file->
                progress("Dense projection ${index+1}/${files.size}")
                val f=load(file,options)
                IntArray(dw*dh){i->val v=ray(i%dw+0.5,i/dw+0.5,dw,dh);sample(f,v[0],v[1],v[2])}
            }
            fun warp(index:Int):IntArray{
                val p=plans[index]
                fun interp(grid:FloatArray,x:Double,y:Double):Double{
                    val xx=x/p.step;val yy=(y/p.step).coerceIn(0.0,p.rows-1.001)
                    val ix=floor(xx).toInt();val iy=floor(yy).toInt();val a=xx-ix;val b=yy-iy
                    val l=(ix+p.cols)%p.cols;val r=(l+1)%p.cols
                    return (grid[iy*p.cols+l]*(1-a)+grid[iy*p.cols+r]*a)*(1-b)+(grid[(iy+1)*p.cols+l]*(1-a)+grid[(iy+1)*p.cols+r]*a)*b
                }
                return IntArray(dw*dh){i->
                    val x=i%dw;val y=i/dw
                    val xx=(x+2*interp(p.mx,x/2.0,y/2.0)).roundToInt()
                    val yy=(y+2*interp(p.my,x/2.0,y/2.0)).roundToInt()
                    if(yy !in 0 until dh)0 else dense[index][yy*dw+(xx%dw+dw)%dw]
                }
            }
            val registered=mutableMapOf<Int,IntArray>()
            for(i in files.indices.filter{layers[it]==0}){plans[i].mx.fill(0f);plans[i].my.fill(0f);registered[i]=dense[i]}
            for(index in files.indices.sortedBy{abs(layers[it])}){
                if(layers[index]==0)continue
                progress("Dense cross-row alignment ${index+1}/${files.size}")
                val p=plans[index];p.mx.fill(0f);p.my.fill(0f)
                val src=dense[index]
                val sx=DoubleArray(p.mx.size);val sy=DoubleArray(p.mx.size);val sw=DoubleArray(p.mx.size)
                for((other,ref) in registered){
                    if(abs(layers[other]-layers[index])!=1 || abs(layers[other])>=abs(layers[index]))continue
                    val overlap=src.indices.count{src[it] ushr 24>35 && ref[it] ushr 24>35}
                    if(overlap<1500)continue
                    // Circular padding keeps the longitude seam continuous.
                    val pad=48;val stride=dw+2*pad
                    fun gray(im:IntArray):org.opencv.core.Mat{
                        val m=org.opencv.core.Mat(dh,stride,org.opencv.core.CvType.CV_8UC1)
                        m.put(0,0,ByteArray(dh*stride){i->lum(im[i/stride*dw+(i%stride-pad+dw)%dw]).toByte()})
                        return m
                    }
                    val a=gray(ref);val b=gray(src);val forward=org.opencv.core.Mat();val backward=org.opencv.core.Mat()
                    try{
                        org.opencv.video.Video.calcOpticalFlowFarneback(a,b,forward,0.5,4,25,4,7,1.5,0)
                        org.opencv.video.Video.calcOpticalFlowFarneback(b,a,backward,0.5,4,25,4,7,1.5,0)
                        val ff=FloatArray(dh*stride*2);val bb=FloatArray(ff.size);forward.get(0,0,ff);backward.get(0,0,bb)
                        var count=0
                        for(y in 8 until dh-8 step 4)for(x in 0 until dw step 4){
                            val i=y*dw+x;if(ref[i] ushr 24<40||src[i] ushr 24<25)continue
                            val j=(y*stride+x+pad)*2;val dx=ff[j];val dy=ff[j+1]
                            if(!dx.isFinite()||!dy.isFinite()||hypot(dx.toDouble(),dy.toDouble())>40)continue
                            val xx=(x+dx).roundToInt();val yy=(y+dy).roundToInt()
                            if(yy !in 2 until dh-2)continue
                            val k=yy*dw+(xx+dw)%dw;if(src[k] ushr 24<40)continue
                            val z=(yy*stride+xx+pad)*2
                            if(hypot((dx+bb[z]).toDouble(),(dy+bb[z+1]).toDouble())>1.5)continue
                            val ir=y*dw+(x+1)%dw;val kr=yy*dw+(xx+1+dw)%dw
                            if(ref[ir] ushr 24<30||src[kr] ushr 24<30||ref[i+dw] ushr 24<30||src[k+dw] ushr 24<30)continue
                            val gx=lum(ref[ir])-lum(ref[i]);val gy=lum(ref[i+dw])-lum(ref[i])
                            if(abs(gx)+abs(gy)<12)continue
                            val before=abs(gx-(lum(src[ir])-lum(src[i])))+abs(gy-(lum(src[i+dw])-lum(src[i])))
                            val after=abs(gx-(lum(src[kr])-lum(src[k])))+abs(gy-(lum(src[k+dw])-lum(src[k])))
                            if(after>before+3)continue
                            val cx=x/(2.0*p.step);val cy=y/(2.0*p.step)
                            val ix=floor(cx).toInt();val iy=floor(cy).toInt()
                            for(oy in 0..1)for(ox in 0..1){
                                val row=iy+oy;if(row>=p.rows)continue
                                val node=row*p.cols+(ix+ox)%p.cols
                                val w=(1-abs(cx-ix-ox))*(1-abs(cy-iy-oy))
                                sx[node]+=w*dx/2;sy[node]+=w*dy/2;sw[node]+=w
                            }
                            count++
                        }
                        if(count>=20){flowPairs[index]++;flowSamples[index]+=count}
                    }finally{a.release();b.release();forward.release();backward.release()}
                }
                for(k in p.mx.indices)if(sw[k]>=3){p.mx[k]=(sx[k]/sw[k]).toFloat();p.my[k]=(sy[k]/sw[k]).toFloat();flowNodes[index]++}
                // Bound local derivatives to avoid folded or excessively stretched meshes.
                repeat(8){
                    for(y in 0 until p.rows)for(x in 0 until p.cols){
                        val k=y*p.cols+x
                        val ns=intArrayOf(y*p.cols+(x+1)%p.cols, min(y+1,p.rows-1)*p.cols+x)
                        for(n in ns){
                            val dx=p.mx[n]-p.mx[k];val dy=p.my[n]-p.my[k];val d=hypot(dx.toDouble(),dy.toDouble())
                            if(d>p.step*0.4){val w=((d-p.step*0.4)/d/2).toFloat();p.mx[k]+=dx*w;p.mx[n]-=dx*w;p.my[k]+=dy*w;p.my[n]-=dy*w}
                        }
                    }
                }
                accepted[index]=flowNodes[index]>0
                registered[index]=warp(index)
            }
        }
        val geometryMs=android.os.SystemClock.elapsedRealtime()-geometryStarted
        fun displacement(p:RenderPlan,grid:FloatArray,x:Double,y:Double):Double {
            val xx=x/p.step;val yy=(y/p.step).coerceIn(0.0,p.rows-1.001)
            val ix=floor(xx).toInt();val iy=floor(yy).toInt();val a=xx-ix;val b=yy-iy
            val l=(ix+p.cols)%p.cols;val r=(l+1)%p.cols
            return (grid[iy*p.cols+l]*(1-a)+grid[iy*p.cols+r]*a)*(1-b)+(grid[(iy+1)*p.cols+l]*(1-a)+grid[(iy+1)*p.cols+r]*a)*b
        }
        fun corrected(p:RenderPlan,f:Frame,x:Double,y:Double):Int {
            val sx=displacement(p,p.mx,x,y);val sy=displacement(p,p.my,x,y)
            val v=ray(x+0.5+sx,y+0.5+sy,lowW,lowH)
            val c=sample(f,v[0],v[1],v[2]);if(c ushr 24==0)return 0
            var rgb=c and 0xff000000.toInt()
            for(k in 0..2){val sh=16-8*k;rgb=rgb or (((c shr sh and 255)*p.gains[k]).roundToInt().coerceIn(0,255) shl sh)}
            return rgb
        }
        // Independent corrected images are retained at seam resolution; no full-canvas PNGs.
        val correctedViews=plans.mapIndexed{index,p->
            progress("Correcting viewpoint ${index+1}/${plans.size}")
            if(options.exposure)p.gains.fill(1.0)
            val f=load(p.file,options)
            IntArray(lowW*lowH){i->corrected(p,f,(i%lowW).toDouble(),(i/lowW).toDouble())}
        }
        // Robust global exposure solve on independently corrected views.
        if(options.exposure){
            data class LightEdge(val a:Int,val b:Int,val delta:Double,val weight:Double)
            val light=mutableListOf<LightEdge>()
            for(a in correctedViews.indices)for(b in a+1 until correctedViews.size){
                val ratios=mutableListOf<Double>()
                for(i in correctedViews[a].indices step 8){
                    val p=correctedViews[a][i];val q=correctedViews[b][i]
                    if(p ushr 24<35||q ushr 24<35)continue
                    val x=lum(p);val y=lum(q)
                    if(x in 25..230&&y in 25..230&&abs(x-y)<65)ratios.add(ln(x.toDouble()/y))
                }
                if(ratios.size>=40){ratios.sort();light.add(LightEdge(a,b,ratios[ratios.size/2],min(4.0,ratios.size/100.0)))}
            }
            val g=DoubleArray(plans.size)
            repeat(60){
                val sums=DoubleArray(g.size);val weights=DoubleArray(g.size){0.4}
                for(e in light){val w=e.weight*min(1.0,0.12/max(0.001,abs(g[e.b]-g[e.a]-e.delta)))
                    sums[e.a]+=w*(g[e.b]-e.delta);weights[e.a]+=w
                    sums[e.b]+=w*(g[e.a]+e.delta);weights[e.b]+=w}
                for(i in g.indices)g[i]=(0.5*g[i]+0.5*sums[i]/weights[i]).coerceIn(-0.35,0.35)
            }
            for(i in plans.indices){
                val gain=exp(g[i]);plans[i].gains.fill(gain)
                val v=correctedViews[i]
                for(k in v.indices){val c=v[k];if(c ushr 24==0)continue;var rgb=c and 0xff000000.toInt()
                    for(ch in 0..2){val sh=16-8*ch;rgb=rgb or (((c shr sh and 255)*gain).roundToInt().coerceIn(0,255) shl sh)};v[k]=rgb}
            }
        }
        // Depth is relative within each image. Use it only to protect boundaries,
        // never as a cross-camera absolute visibility test.
        val boundary=FloatArray(lowW*lowH)
        if(options.preserveDepth){
            for((index,p) in plans.withIndex()){
                val dm=depthCache[index] ?: continue
                val f=load(p.file,options)
                val d=FloatArray(lowW*lowH){Float.NaN}
                for(i in d.indices){
                    if(correctedViews[index][i] ushr 24==0)continue
                    val x=(i%lowW).toDouble();val y=(i/lowW).toDouble()
                    val v=ray(x+0.5+displacement(p,p.mx,x,y),y+0.5+displacement(p,p.my,x,y),lowW,lowH)
                    val r=f.r;val z=-(r[2]*v[0]+r[5]*v[1]+r[8]*v[2]);if(z<=0)continue
                    val u=(f.cx-f.fx*(r[1]*v[0]+r[4]*v[1]+r[7]*v[2])/z)/f.w
                    val w=(f.cy-f.fy*(r[0]*v[0]+r[3]*v[1]+r[6]*v[2])/z)/f.h
                    if(u in 0.0..1.0&&w in 0.0..1.0)d[i]=dm.values[(w*dm.height).toInt().coerceIn(0,dm.height-1)*dm.width+(u*dm.width).toInt().coerceIn(0,dm.width-1)]
                }
                for(y in 1 until lowH-1)for(x in 0 until lowW){
                    val i=y*lowW+x;val a=d[i];val b=d[y*lowW+(x+1)%lowW];val c=d[i+lowW]
                    if(a.isFinite()&&b.isFinite()&&c.isFinite())boundary[i]=max(boundary[i],max(abs(a-b),abs(a-c)))
                }
            }
        }
        val seamStarted=android.os.SystemClock.elapsedRealtime()
        val owners=IntArray(lowW*lowH){i->
            var best=-1;var score=0
            for(k in correctedViews.indices){val q=correctedViews[k][i] ushr 24;if(q>score){score=q;best=k}}
            best
        }
        // Joint multi-label region refinement. Penalize cuts through disagreements and strong edges.
        if(options.regionSelection && options.geometry3d){
            repeat(8){pass->
                for(y in 0 until lowH)for(x in 0 until lowW){
                    if((x+y)%2!=pass%2)continue
                    val i=y*lowW+x;val current=owners[i];if(current<0)continue
                    val ns=intArrayOf(y*lowW+(x+lowW-1)%lowW,y*lowW+(x+1)%lowW,(y-1).coerceAtLeast(0)*lowW+x,(y+1).coerceAtMost(lowH-1)*lowW+x)
                    fun cost(k:Int):Double {
                        if(k<0)return Double.POSITIVE_INFINITY
                        val c=correctedViews[k][i];val q=c ushr 24;if(q==0)return Double.POSITIVE_INFINITY
                        var v=-q/255.0
                        for(n in ns){val j=owners[n];if(j<0||j==k)continue
                            val other=correctedViews[j][i];val next=correctedViews[k][n]
                            v+=0.12+min(2.0,boundary[i]*8.0)+(if(other ushr 24>0)abs(lum(c)-lum(other))/100.0 else 0.0)+(if(next ushr 24>0)abs(lum(c)-lum(next))/150.0 else 0.0)
                        }
                        return v
                    }
                    var best=current;var score=cost(current)
                    for(k in correctedViews.indices){if(correctedViews[k][i] ushr 24==0)continue;val v=cost(k);if(v<score){best=k;score=v}}
                    owners[i]=best
                }
            }
        }
        if(options.diagnostics){
            val diagnostic=File(dir,"sphere-diagnostics").apply{mkdirs()}
            fun save(name:String,pixels:IntArray,w:Int,h:Int){
                val bmp=Bitmap.createBitmap(pixels,w,h,Bitmap.Config.ARGB_8888)
                try{File(diagnostic,name).outputStream().use{bmp.compress(Bitmap.CompressFormat.PNG,100,it)}}finally{bmp.recycle()}
            }
            fun opaque(im:IntArray)=IntArray(im.size){i->if(im[i] ushr 24==0)0xff000000.toInt() else im[i] or 0xff000000.toInt()}
            for(i in plans.indices){save("frame-${i+1}-before.png",opaque(projections[i]),lowW,lowH);save("frame-${i+1}-after.png",opaque(correctedViews[i]),lowW,lowH)}
            save("source-ownership.png",IntArray(owners.size){i->val k=owners[i];if(k<0)0xff000000.toInt() else android.graphics.Color.HSVToColor(floatArrayOf((k*137.508f)%360f,0.85f,1f))},lowW,lowH)
            save("coverage-change.png",IntArray(owners.size){i->val before=projections.any{it[i] ushr 24>0};val after=correctedViews.any{it[i] ushr 24>0};when{before&&!after->0xffff0000.toInt();after&&!before->0xff00aaff.toInt();after->0xffeeeeee.toInt();else->0xff000000.toInt()}},lowW,lowH)
        }
        val seamMs=android.os.SystemClock.elapsedRealtime()-seamStarted
        val renderStarted=android.os.SystemClock.elapsedRealtime()
        for((index,p) in plans.withIndex()){
            progress("Rendering ${index+1}/${plans.size}")
            val f=load(p.file,options)
            val view=correctedViews[index]
            val useRegions=options.regionSelection && options.geometry3d
            val region=FloatArray(lowW*lowH){i->if(owners[i]==index)1f else 0f}
            if(useRegions)repeat(3){
                val next=region.copyOf()
                for(y in 0 until lowH)for(x in 0 until lowW){
                    val i=y*lowW+x
                    next[i]=(region[i]*4+region[y*lowW+(x+lowW-1)%lowW]+region[y*lowW+(x+1)%lowW]+region[(y-1).coerceAtLeast(0)*lowW+x]+region[(y+1).coerceAtMost(lowH-1)*lowW+x])/8
                }
                next.copyInto(region)
            }
            for(y in 0 until height)for(x in 0 until width){
                val k=(y/scale)*lowW+x/scale
                val c=corrected(p,f,(x+0.5)/scale-0.5,(y+0.5)/scale-0.5)
                val q=(c ushr 24)/255f;if(q<=0)continue
                // Small positive fallback preserves valid pixels even at subpixel coverage edges.
                val rx=(x+0.5)/scale-0.5;val ry=((y+0.5)/scale-0.5).coerceIn(0.0,lowH-1.0)
                val ix=floor(rx).toInt();val iy=floor(ry).toInt();val tx=(rx-ix).toFloat();val ty=(ry-iy).toFloat()
                val l=(ix+lowW)%lowW;val rr=(l+1)%lowW;val bottom=min(iy+1,lowH-1)
                val blend=(region[iy*lowW+l]*(1-tx)+region[iy*lowW+rr]*tx)*(1-ty)+(region[bottom*lowW+l]*(1-tx)+region[bottom*lowW+rr]*tx)*ty
                val w=if(useRegions)max(0.00001f,blend)*q else q.pow(8)
                val i=y*width+x
                red[i]+=(c shr 16 and 255)*w;green[i]+=(c shr 8 and 255)*w;blue[i]+=(c and 255)*w;total[i]+=w
            }
        }
        val renderMs=android.os.SystemClock.elapsedRealtime()-renderStarted
        if(false && options.multiband){
            for(i in total.indices){
                val k=(i/width/scale)*lowW+(i%width/scale)
                if(coarseW[k]>0 && fineW[i]>0){
                    red[i]=(coarseR[k]/coarseW[k]+fineR[i]/fineW[i])*total[i]
                    green[i]=(coarseG[k]/coarseW[k]+fineG[i]/fineW[i])*total[i]
                    blue[i]=(coarseB[k]/coarseW[k]+fineB[i]/fineW[i])*total[i]
                }
            }
        }
        val pixels=IntArray(width*height){i->val w=total[i];if(w==0f)0xff000000.toInt() else (0xff000000.toInt() or ((red[i]/w).toInt().coerceIn(0,255) shl 16) or ((green[i]/w).toInt().coerceIn(0,255) shl 8) or (blue[i]/w).toInt().coerceIn(0,255))}
        progress("Coverage: "+(100.0*total.count{it>0f}/total.size)+"%")
        val report=JSONObject().put("layerCounts",org.json.JSONArray(layerCounts)).put("withinRowPairs",edges.count{layers[it.a]==layers[it.b]}).put("crossRowPairs",edges.count{layers[it.a]!=layers[it.b]}).put("acceptedCorrections",accepted.count{it}).put("featurePairs",featurePairs.size).put("featureComponents",org.json.JSONArray(featureComponents.map{org.json.JSONArray(it)})).put("localComponents",org.json.JSONArray(localComponents.map{org.json.JSONArray(it)})).put("perFrame",org.json.JSONArray(files.indices.map{i->JSONObject().put("file",files[i].name).put("layer",layers[i]).put("densePairs",flowPairs[i]).put("denseSamples",flowSamples[i]).put("denseNodes",flowNodes[i]).put("verticalSlope",verticalSlope[i]).put("verticalSupport",verticalSupport[i]).put("acceptedCorrection",accepted[i]).put("alignmentErrorBefore",errorBefore[i]).put("alignmentErrorAfter",errorAfter[i]).put("meanCorrection",plans[i].mx.indices.map{k->hypot(plans[i].mx[k].toDouble(),plans[i].my[k].toDouble())}.average()).put("originalCoveragePixels",projections[i].count{it ushr 24>0}).put("correctedCoveragePixels",correctedViews[i].count{it ushr 24>0}).put("ownedPixels",owners.count{it==i}).put("featureMatches",pairSupport[i].sum()).put("featureNeighbors",pairSupport[i].count{it>0}).put("localNeighbors",edges.count{it.a==i||it.b==i}).put("translation",reconstruction?.centers?.get(i)?.norm() ?: 0.0)})).put("geometryMs",geometryMs).put("seamMs",seamMs).put("renderMs",renderMs).put("engine",if(options.geometry3d)"3D staged" else "legacy").put("frames",files.size).put("overlapEdges",edges.size).put("coverage",100.0*total.count{it>0f}/total.size).put("elapsedMs",android.os.SystemClock.elapsedRealtime()-started).put("options",options.toString()).put("depthModelAvailable",depthEstimator!=null)
        android.util.Log.i("UltraToneSphere",report.toString())
        if(options.diagnostics)File(File(dir,"sphere-diagnostics"),"report.json").writeText(report.toString(2))
        val bitmap=Bitmap.createBitmap(pixels,width,height,Bitmap.Config.ARGB_8888)
        out.outputStream().use{check(bitmap.compress(Bitmap.CompressFormat.JPEG,95,it))}
        bitmap.recycle()
        writeSphereMetadata(out,width,height,files.size)
    }
    // Fixed adjacency for the 28 existing capture target IDs. Each bit is a
    // candidate overlapping target. Generated once from the known capture layout
    // with a conservative 75-degree separation; no pose or geometry is used at runtime.
    private val targetOverlapMasks=intArrayOf(
        0x00001fe, // floor: 0
        0x004078d,0x0001f1b,0x0003c37,0x000786d,0x000e0d9,0x003c1b1,0x0078163,0x00702c7, // lower ring: 1–8
        0x41e0d06,0x03c1a0e,0x070361c,0x0706c1c,0x0e0d838,0x1c1b070,0x38360e0,0x706c1c0,0x70583c0,0x60b0782, // middle ring: 9–18
        0xe340600,0xc681e00,0x8d83c00,0x9b07800,0xb60e000,0xec3c000,0xd8f8000,0xb1f0200, // upper ring: 19–26
        0x7f80000 // ceiling: 27
    )
    private fun completeTargetIds(files:List<File>):IntArray {
        val ids=files.map{file->
            val name=file.nameWithoutExtension
            if(!name.startsWith("frame-"))return IntArray(0)
            name.removePrefix("frame-").toIntOrNull() ?: return IntArray(0)
        }
        // Do not assume older/incomplete datasets have this exact target layout.
        if(ids.size!=28 || ids.toSet()!=(0..27).toSet())return IntArray(0)
        return ids.toIntArray()
    }
    private fun targetMatchingMask(files:List<File>):ByteArray {
        val ids=completeTargetIds(files)
        if(ids.isEmpty())return ByteArray(0)
        return ByteArray(ids.size*ids.size){k->
            val a=ids[k/ids.size];val b=ids[k%ids.size]
            if((targetOverlapMasks[a] and (1 shl b))!=0) 1.toByte() else 0.toByte()
        }
    }
    // Only the recorded optical axis is used as a weak guide to local
    // post-solve geometry. Older ZIPs lacking pose data use verified matches.
    private fun recordedDirections(files:List<File>):FloatArray {
        val directions=FloatArray(files.size*3)
        for(i in files.indices){
            val pose=runCatching{
                JSONObject(File(files[i].parentFile,files[i].nameWithoutExtension+".json").readText()).getJSONArray("rotationMatrix")
            }.getOrNull() ?: return FloatArray(0)
            if(pose.length()!=9)return FloatArray(0)
            val x=-pose.optDouble(2,Double.NaN);val y=-pose.optDouble(5,Double.NaN);val z=-pose.optDouble(8,Double.NaN)
            val length=sqrt(x*x+y*y+z*z)
            if(!length.isFinite() || length !in 0.9..1.1)return FloatArray(0)
            directions[3*i]=(x/length).toFloat();directions[3*i+1]=(y/length).toFloat();directions[3*i+2]=(z/length).toFloat()
        }
        return directions
    }
    // The original sensor attitude and EXIF focal calibration are used only
    // for ground-plane matching. OpenCV keeps its own unrestricted intrinsics.
    private fun recordedGroundCalibration(files:List<File>):FloatArray {
        val data=FloatArray(files.size*10)
        for(i in files.indices){
            val pose=runCatching{JSONObject(File(files[i].parentFile,files[i].nameWithoutExtension+".json").readText())}.getOrNull() ?: return FloatArray(0)
            // The stored portrait camera axes are known for display rotation 0.
            // For an unrecognized coordinate convention, use full OpenCV only.
            if(pose.optInt("displayRotation",0)!=0)return FloatArray(0)
            val r=pose.optJSONArray("rotationMatrix") ?: return FloatArray(0)
            if(r.length()!=9)return FloatArray(0)
            for(j in 0..8){val v=r.optDouble(j,Double.NaN);if(!v.isFinite()||abs(v)>1.01)return FloatArray(0);data[i*10+j]=v.toFloat()}
            val sensor=max(pose.optDouble("sensorWidthMm",0.0),pose.optDouble("sensorHeightMm",0.0))
            val focal=runCatching{ExifInterface(files[i].path).getAttributeDouble(ExifInterface.TAG_FOCAL_LENGTH,0.0)}.getOrDefault(0.0)
            val ratio=focal/sensor
            if(!ratio.isFinite()||ratio !in 0.35..2.0)return FloatArray(0)
            data[i*10+9]=ratio.toFloat()
        }
        return data
    }
    // Uses the existing bundled on-device depth model. Depth values are relative
    // per source; no inferred distance is treated as a calibrated camera pose.
    private const val SPHERE_DEPTH_SIZE=128
    private fun sphereSurfaceDepth(files:List<File>,targetIds:IntArray,context:android.content.Context?,
                                  progress:(String)->Unit,report:JSONObject):FloatArray {
        if(context==null||targetIds.size!=files.size)return FloatArray(0)
        val side=SPHERE_DEPTH_SIZE
        val result=FloatArray(files.size*side*side){-1f}
        var inferred=0
        val start=android.os.SystemClock.elapsedRealtime()
        try {
            RelativeDepthEstimator(context).use { estimator ->
                val lower=files.indices.filter{targetIds[it] in 0..8}
                for((count,i) in lower.withIndex()){
                    progress("AI: analysing ground surface ${count+1}/${lower.size}")
                    var raw:Bitmap?=null
                    var upright:Bitmap?=null
                    try {
                        val exif=ExifInterface(files[i].path)
                        val orientation=exif.getAttributeInt(ExifInterface.TAG_ORIENTATION,ExifInterface.ORIENTATION_NORMAL)
                        val angle=when(orientation){
                            ExifInterface.ORIENTATION_UNDEFINED,ExifInterface.ORIENTATION_NORMAL->0f
                            ExifInterface.ORIENTATION_ROTATE_90->90f
                            ExifInterface.ORIENTATION_ROTATE_180->180f
                            ExifInterface.ORIENTATION_ROTATE_270->270f
                            else->continue // A mirrored/unrecognized JPEG must not misalign the depth map.
                        }
                        val bitmap=BitmapFactory.decodeFile(files[i].path,BitmapFactory.Options().apply{inSampleSize=8}) ?: continue
                        raw=bitmap
                        val oriented=if(angle==0f)bitmap else Bitmap.createBitmap(bitmap,0,0,bitmap.width,bitmap.height,
                            android.graphics.Matrix().apply{postRotate(angle)},true)
                        upright=oriented
                        val depth=estimator.estimate(oriented)
                        if(depth.width<2||depth.height<2||depth.values.any{!it.isFinite()})continue
                        for(y in 0 until side)for(x in 0 until side){
                            val sx=((x+.5f)*depth.width/side-.5f).coerceIn(0f,(depth.width-1).toFloat())
                            val sy=((y+.5f)*depth.height/side-.5f).coerceIn(0f,(depth.height-1).toFloat())
                            val x0=sx.toInt();val y0=sy.toInt();val x1=min(depth.width-1,x0+1);val y1=min(depth.height-1,y0+1)
                            val dx=sx-x0;val dy=sy-y0
                            val a=depth.values[y0*depth.width+x0]*(1f-dx)+depth.values[y0*depth.width+x1]*dx
                            val b=depth.values[y1*depth.width+x0]*(1f-dx)+depth.values[y1*depth.width+x1]*dx
                            result[i*side*side+y*side+x]=(a*(1f-dy)+b*dy).coerceIn(0f,1f)
                        }
                        inferred++
                    }catch(t:Exception){android.util.Log.w("UltraToneSphere","Optional depth inference failed for target ${targetIds[i]}",t)}
                    finally{if(upright!==raw)upright?.recycle();raw?.recycle()}
                }
            }
        }catch(t:Exception){android.util.Log.w("UltraToneSphere","Optional depth model unavailable",t)}
        report.put("surfaceAiInferredFrames",inferred).put("surfaceAiInferenceMs",android.os.SystemClock.elapsedRealtime()-start)
        return if(inferred>0)result else FloatArray(0)
    }
    private fun stitchOpenCv(files:List<File>,dir:File,out:File,width:Int,height:Int,options:Options,context:android.content.Context?,progress:(String)->Unit){
        val diagnostics=File(dir,"sphere-diagnostics").apply{deleteRecursively();mkdirs()}
        val nativeReport=File(diagnostics,"opencv-native.json")
        nativeReport.delete()
        val featureReport=File(diagnostics,"opencv-features.json")
        featureReport.delete()
        val firstAttemptReport=File(diagnostics,"opencv-features-attempt1.json")
        firstAttemptReport.delete()
        val report=JSONObject().put("engine","OpenCV-only").put("customCorrectionsEnabled",false)
            .put("frames",files.size).put("outputWidth",width).put("outputHeight",height).put("requireAllFrames",true)
        val started=android.os.SystemClock.elapsedRealtime()
        try{
            require(files.size>=2){"OpenCV needs at least two frames"}
            val expectedMask=targetMatchingMask(files)
            val mask=ByteArray(0) // All possible pairs are considered from the first pass.
            val targetLabels=completeTargetIds(files)
            val measuredDirections=if(targetLabels.isNotEmpty())recordedDirections(files) else FloatArray(0)
            val groundCalibration=if(targetLabels.isNotEmpty())recordedGroundCalibration(files) else FloatArray(0)
            report.put("postSolveLocalRefinementRequested",false).put("groundLineAlignmentRequested",true)
                .put("groundCalibrationAvailable",groundCalibration.isNotEmpty()).put("recordedDirectionsAvailable",measuredDirections.isNotEmpty())
            val groupTargets=if(options.groupedOpenCv)targetLabels else IntArray(0)
            report.put("groupedRequested",options.groupedOpenCv)
                .put("groupedEligible",groupTargets.isNotEmpty())
                .put("groupedReason",if(groupTargets.isNotEmpty())"complete 28-target layout" else if(!options.groupedOpenCv)"disabled in DEV" else "unrecognized or incomplete target layout")
            val allPairs=files.size*(files.size-1)/2
            val maskedPairs=if(mask.isEmpty())allPairs else mask.count{it.toInt()!=0}/2
            report.put("matchingMaskRequested",false)
                .put("matchingMaskApplied",mask.isNotEmpty())
                .put("candidatePairs",maskedPairs).put("unrestrictedPairs",allPairs)
                .put("matchingMaskReason","unrestricted full-set matching from first pass")
            progress("OpenCV: matching ${files.size} frames ($maskedPairs candidate pairs)")
            // Preserve the successful partial-set behavior; test a bounded OpenCV
            // optimizer on the full set. DEV can restore OpenCV's stock criteria.
            val maxIterations=if(options.boundedOpenCvSolve && files.size>=28)100 else 0
            report.put("bundleAdjustmentMaxIterations",if(maxIterations>0)maxIterations else 1000)
            report.put("bundleAdjustmentBounded",maxIterations>0)
            val subjectModel=runCatching {
                if(context==null) "" else {
                    val file=File(context.cacheDir,"sphere-nanodet-4b82da99.onnx")
                    if(file.length()!=3_800_954L){
                        val temp=File.createTempFile("sphere-subject-",".onnx",context.cacheDir)
                        try {
                            context.assets.open("sphere_nanodet.onnx").use { input -> temp.outputStream().use { output -> input.copyTo(output) } }
                            check(temp.length()==3_800_954L){"Incomplete bundled subject model"}
                            check(file.delete() || !file.exists()){"Could not replace cached subject model"}
                            check(temp.renameTo(file)){"Could not install cached subject model"}
                        } finally { temp.delete() }
                    }
                    file.absolutePath
                }
            }.getOrDefault("")
            report.put("subjectDetectorAvailable",subjectModel.isNotEmpty())
            report.put("jointSurfaceRequested",options.jointSurfaceOpenCv).put("surfaceAiRequested",options.jointSurfaceOpenCv&&options.aiSurfaceOpenCv)
            val depthMaps=if(options.jointSurfaceOpenCv&&options.aiSurfaceOpenCv)
                sphereSurfaceDepth(files,targetLabels,context,progress,report) else FloatArray(0)
            SphereNative.stitchPanorama(files.map{it.absolutePath}.toTypedArray(),width,out.absolutePath,nativeReport.absolutePath,mask,expectedMask,targetLabels,options.groupedOpenCv,measuredDirections,groundCalibration,maxIterations,subjectModel,options.jointSurfaceOpenCv,depthMaps,options.jointSurfaceOpenCv&&options.aiGapCleanup&&context!=null,SphereNative.StageReporter{message->progress(message)})
            val native=JSONObject(nativeReport.readText())
            val used=native.getJSONArray("included")
            check(used.length()==files.size){"OpenCV did not connect all captured images"}
            val visualRequested=options.jointSurfaceOpenCv&&options.aiGapCleanup
            report.put("aiVisualCleanupRequested",visualRequested)
            val baseline=File(diagnostics,"ai-baseline.png")
            val coverage=File(diagnostics,"ai-coverage-full.png")
            if(visualRequested&&context!=null){
                val aiReport=JSONObject().put("model","MI-GAN").put("status","not_run")
                report.put("aiVisualCleanup",aiReport)
                val candidate=File(diagnostics,"ai-candidate.jpg")
                try {
                    if(baseline.isFile&&coverage.isFile){
                        progress("Local AI: inspecting uncovered pole pixels")
                        if(SphereInpainting.repair(context,baseline,coverage,candidate,aiReport,progress)){
                            // Metadata on original and AI candidate is maintained independently.
                            if(options.diagnostics){
                                val before=File(diagnostics,"result-before-ai.jpg")
                                out.copyTo(before,overwrite=true)
                                writeSphereMetadata(before,width,height,used.length())
                            }
                            check(candidate.renameTo(out)){"Could not install AI repair"}
                            aiReport.put("status","applied")
                        }
                    }else aiReport.put("status","no_full_resolution_holes_or_input_unavailable")
                }catch(e:Exception){
                    aiReport.put("status","fallback_original").put("error",e.message?:e.javaClass.simpleName)
                }catch(e:OutOfMemoryError){
                    aiReport.put("status","fallback_original").put("error","Insufficient memory for local AI")
                }finally{baseline.delete();coverage.delete();candidate.delete()}
            }
            val rewOutput=File(out.absolutePath+".rew.jpg")
            if(rewOutput.isFile)writeSphereMetadata(rewOutput,width,height,used.length())
            writeSphereMetadata(out,width,height,used.length())
            if(options.diagnostics)out.copyTo(File(diagnostics,"result.jpg"),overwrite=true)
            report.put("status","success")
            progress("OpenCV used ${used.length()}/${files.size} frames")
        }catch(t:Throwable){
            report.put("status","failed").put("error",t.message ?: t.javaClass.simpleName)
            throw IllegalStateException("OpenCV stitch failed: "+(t.message ?: t.javaClass.simpleName),t)
        }finally{
            val native=runCatching{JSONObject(nativeReport.readText())}.getOrNull()
            val used=native?.optJSONArray("included")
            val selected=if(used==null)emptySet<Int>() else (0 until used.length()).map{used.getInt(it)}.toSet()
            if(native!=null)report.put("native",native)
            val projection=runCatching{JSONObject(File(diagnostics,"opencv-projection.json").readText())}.getOrNull()
            if(projection!=null)report.put("projection",projection)
            val featureData=runCatching{JSONObject(featureReport.readText())}.getOrNull()
            if(featureData!=null)report.put("featureMatching",featureData)
            val frameFeatures=featureData?.optJSONArray("frames")
            report.put("connectedFrames",selected.size)
            report.put("disconnectedFiles",org.json.JSONArray(files.indices.filter{it !in selected}.map{files[it].name}))
            report.put("perFrame",org.json.JSONArray(files.indices.map{i->
                val feature=frameFeatures?.optJSONObject(i)
                val insufficient=feature?.optBoolean("insufficientFeatures",false)==true
                JSONObject().put("file",files[i].name)
                    .put("status",if(insufficient)"insufficient features for OpenCV matching" else if(used==null)"not solved" else if(i in selected)"included in OpenCV component" else "excluded by OpenCV")
                    .apply{if(feature!=null){put("keypoints",feature.optInt("keypoints"));put("descriptors",feature.optInt("descriptors"))}}
            }))
            report.put("elapsedMs",android.os.SystemClock.elapsedRealtime()-started)
            android.util.Log.i("UltraToneSphere",report.toString())
            if(options.diagnostics)File(diagnostics,"report.json").writeText(report.toString(2))
            else diagnostics.deleteRecursively()
        }
    }
    // Use the composite's creation time, not the orientation or timestamp of
    // any one of the source frames. MediaStore derives DATE_TAKEN from EXIF.
    internal fun writeGalleryExif(out:File){
        val now=java.time.OffsetDateTime.now()
        val stamp=now.format(java.time.format.DateTimeFormatter.ofPattern("yyyy:MM:dd HH:mm:ss",java.util.Locale.ROOT))
        val offset=if(now.offset.id=="Z")"+00:00" else now.offset.id
        ExifInterface(out.absolutePath).apply {
            setAttribute(ExifInterface.TAG_SOFTWARE,"UltraTone")
            setAttribute(ExifInterface.TAG_ORIENTATION,ExifInterface.ORIENTATION_NORMAL.toString())
            setAttribute(ExifInterface.TAG_DATETIME,stamp)
            setAttribute(ExifInterface.TAG_DATETIME_ORIGINAL,stamp)
            setAttribute(ExifInterface.TAG_DATETIME_DIGITIZED,stamp)
            setAttribute(ExifInterface.TAG_OFFSET_TIME,offset)
            setAttribute(ExifInterface.TAG_OFFSET_TIME_ORIGINAL,offset)
            setAttribute(ExifInterface.TAG_OFFSET_TIME_DIGITIZED,offset)
            saveAttributes()
        }
    }
    private fun writeSphereMetadata(out:File,width:Int,height:Int,count:Int){
        writeGalleryExif(out)
        val xmp="""<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description rdf:about="" GPano:CaptureSoftware="UltraTone" GPano:StitchingSoftware="UltraTone" GPano:SourcePhotosCount="$count" GPano:InitialViewPitchDegrees="0" GPano:InitialViewRollDegrees="0" GPano:InitialHorizontalFOVDegrees="75" xmlns:GPano="http://ns.google.com/photos/1.0/panorama/" GPano:ProjectionType="equirectangular" GPano:UsePanoramaViewer="True" GPano:FullPanoWidthPixels="$width" GPano:FullPanoHeightPixels="$height" GPano:CroppedAreaImageWidthPixels="$width" GPano:CroppedAreaImageHeightPixels="$height" GPano:CroppedAreaLeftPixels="0" GPano:CroppedAreaTopPixels="0"/></rdf:RDF></x:xmpmeta>"""
        val header="http://ns.adobe.com/xap/1.0/\u0000".toByteArray(Charsets.US_ASCII)
        val payload=header+xmp.toByteArray(Charsets.UTF_8)
        require(payload.size+2<=65535)
        val temp=File(out.parentFile,out.name+".xmp")
        try {
            out.inputStream().buffered().use { input ->
                check(input.read()==255 && input.read()==216) {"Invalid JPEG"}
                java.io.DataOutputStream(temp.outputStream().buffered()).use { stream ->
                    stream.writeShort(0xffd8)
                    stream.writeShort(0xffe1)
                    stream.writeShort(payload.size+2)
                    stream.write(payload)
                    input.copyTo(stream)
                }
            }
            check(temp.renameTo(out)) {"Cannot install panorama metadata"}
            val verified=ExifInterface(out.path).getAttribute(ExifInterface.TAG_XMP)
            check(verified?.contains("GPano:ProjectionType") == true) {"Panorama metadata verification failed"}
            check(!ExifInterface(out.path).getAttribute(ExifInterface.TAG_DATETIME_ORIGINAL).isNullOrBlank()) {"Capture date metadata verification failed"}
        } finally { temp.delete() }
    }
}


