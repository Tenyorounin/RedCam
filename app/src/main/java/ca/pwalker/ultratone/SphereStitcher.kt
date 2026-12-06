package ca.pwalker.ultratone

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import androidx.exifinterface.media.ExifInterface
import java.io.File
import org.json.JSONObject
import kotlin.math.*

object SphereStitcher {
    data class Options(val calibration:Boolean=true,val matching:Boolean=true,val joint:Boolean=true,val mesh:Boolean=true,val exposure:Boolean=true,val feather:Boolean=true,val color:Boolean=true,val seam:Boolean=true,val depth:Boolean=true,val distortion:Boolean=true,val features:Boolean=true,val multiband:Boolean=false,val occlusion:Boolean=true,val parallax:Boolean=true,val geometry3d:Boolean=true,val globalExposure:Boolean=true,val coherentSeams:Boolean=true,val structural:Boolean=true,val nativeBlend:Boolean=true)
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
        val width=4096;val height=2048
        val lowW=512;val lowH=256
        val reference=IntArray(lowW*lowH)
        val weights=IntArray(lowW*lowH)
        
        val nativeBlend=options.geometry3d && options.nativeBlend
        val warpDir=if(nativeBlend) java.nio.file.Files.createTempDirectory(out.parentFile!!.toPath(),"sphere-warp-").toFile() else null
        val red=FloatArray(if(nativeBlend)0 else width*height);val green=FloatArray(red.size);val blue=FloatArray(red.size);val total=FloatArray(red.size)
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
        val reconstruction=if(options.geometry3d) runCatching {
            requireNotNull(depthEstimator){"3D depth model unavailable"}
            check(org.opencv.android.OpenCVLoader.initLocal())
            val orb=org.opencv.features2d.ORB.create(1800)
            val matcher=org.opencv.features2d.DescriptorMatcher.create(org.opencv.features2d.DescriptorMatcher.BRUTEFORCE_HAMMING)
            data class Features(val points:Array<org.opencv.core.KeyPoint>,val descriptors:org.opencv.core.Mat,val rays:List<SphereGeometry.V>,val depths:DoubleArray)
            val features=mutableListOf<Features>()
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
                        if(options.structural){
                            val lines=org.opencv.core.Mat();val detector=org.opencv.imgproc.Imgproc.createLineSegmentDetector()
                            try{
                                detector.detect(gray,lines)
                                val points=kp.toArray().toMutableList()
                                for(j in 0 until min(lines.rows(),200)){
                                    val l=lines.get(j,0);if(l.size<4||hypot(l[2]-l[0],l[3]-l[1])<40)continue
                                    for(q in listOf(0.15,0.5,0.85)){
                                        val x=l[0]+q*(l[2]-l[0]);val y=l[1]+q*(l[3]-l[1])
                                        if(x>32&&y>32&&x<gray.cols()-32&&y<gray.rows()-32)points.add(org.opencv.core.KeyPoint(x.toFloat(),y.toFloat(),31f))
                                    }
                                }
                                kp.fromList(points);orb.compute(gray,kp,desc)
                            }finally{lines.release();detector.clear()}
                        }
                        val dm=depthEstimator.estimate(bmp);val pts=kp.toArray()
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
                    if(accepted.size>=12)tracks.addAll(accepted)
                }
                require(tracks.size>=60){"Insufficient 3D correspondences"}
                val solved=SphereGeometry.solve(files.size,tracks)
                val baseline=sqrt(tracks.map{val o=it.observations;(o[0].ray-o[1].ray).norm().pow(2)/4}.average())
                require(solved.residual<baseline && solved.centers.all{it.norm()<3.0}){"3D fit rejected"}
                android.util.Log.i("UltraToneSphere","3D tracks=${tracks.size} residual=${solved.residual} baseline=$baseline")
                solved
            }finally{features.forEach{it.descriptors.release()};orb.clear();matcher.clear()}
        }.getOrElse{depthEstimator?.close();throw IllegalStateException("3D reconstruction failed: "+it.message,it)} else null
        data class Edge(val a:Int,val b:Int,val dx:Double,val dy:Double,val weight:Double)
        val edges=mutableListOf<Edge>()
        for(a in projections.indices)for(b in a+1 until projections.size){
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
            if(zero.isFinite() && best.isFinite() && (bx==0&&by==0 || best<zero*0.90)){
                edges.add(Edge(a,b,bx.toDouble(),by.toDouble(),(support/60.0).coerceIn(0.5,5.0)))
            }
        }
        // Robust joint graph relaxation with a sensor prior on every node.
        val gx=DoubleArray(files.size);val gy=DoubleArray(files.size)
        repeat(if(options.joint && options.matching) 60 else 0){
            val nx=DoubleArray(files.size);val ny=DoubleArray(files.size);val nw=DoubleArray(files.size){1.5}
            for(e in edges){
                val residual=hypot(gx[e.b]-gx[e.a]-e.dx,gy[e.b]-gy[e.a]-e.dy)
                val w=e.weight*min(1.0,3.0/max(0.001,residual))
                nx[e.a]+=w*(gx[e.b]-e.dx);ny[e.a]+=w*(gy[e.b]-e.dy);nw[e.a]+=w
                nx[e.b]+=w*(gx[e.a]+e.dx);ny[e.b]+=w*(gy[e.a]+e.dy);nw[e.b]+=w
            }
            for(i in gx.indices){gx[i]=(0.5*gx[i]+0.5*nx[i]/nw[i]).coerceIn(-10.0,10.0);gy[i]=(0.5*gy[i]+0.5*ny[i]/nw[i]).coerceIn(-7.0,7.0)}
        }
        // Joint log-gain solution over all aligned overlaps, anchored to mean exposure.
        val globalGains=Array(files.size){DoubleArray(3){1.0}}
        if(options.globalExposure && options.exposure){
            data class GainEdge(val a:Int,val b:Int,val ratios:DoubleArray,val weight:Double)
            val gainEdges=mutableListOf<GainEdge>()
            for(e in edges){
                val sums=DoubleArray(3);var n=0
                val dx=(gx[e.b]-gx[e.a]).roundToInt();val dy=(gy[e.b]-gy[e.a]).roundToInt()
                for(y in 8 until lowH-8 step 2)for(x in 0 until lowW step 2){
                    val yy=y+dy;if(yy !in 0 until lowH)continue
                    val a=projections[e.a][y*lowW+x];val b=projections[e.b][yy*lowW+(x+dx+lowW)%lowW]
                    if(a ushr 24<45||b ushr 24<45||lum(a) !in 30..220||lum(b) !in 30..220)continue
                    if((0..2).any{k->val sh=16-8*k;(a shr sh and 255) !in 20..235 || (b shr sh and 255) !in 20..235})continue
                    val l=ln((lum(a)+8.0)/(lum(b)+8.0));if(abs(l)>0.25)continue
                    for(k in 0..2){val sh=16-8*k;sums[k]+=l+(ln(((a shr sh and 255)+8.0)/((b shr sh and 255)+8.0))-l).coerceIn(-0.035,0.035)}
                    n++
                }
                if(n>=50)gainEdges.add(GainEdge(e.a,e.b,DoubleArray(3){sums[it]/n},min(5.0,n/100.0)))
            }
            val logs=Array(files.size){DoubleArray(3)}
            repeat(80){
                val next=Array(files.size){DoubleArray(3)};val weights=DoubleArray(files.size){0.25}
                for(e in gainEdges){
                    weights[e.a]+=e.weight;weights[e.b]+=e.weight
                    for(k in 0..2){next[e.a][k]+=e.weight*(logs[e.b][k]-e.ratios[k]);next[e.b][k]+=e.weight*(logs[e.a][k]+e.ratios[k])}
                }
                for(i in logs.indices)for(k in 0..2)logs[i][k]=(0.5*logs[i][k]+0.5*next[i][k]/weights[i]).coerceIn(-0.12,0.12)
            }
            for(i in logs.indices)for(k in 0..2)globalGains[i][k]=exp(if(options.color)logs[i][k] else logs[i].average())
        }
        val seamOwner=IntArray(lowW*lowH){-1}
        val seamQuality=FloatArray(lowW*lowH)
        val seamColors=IntArray(lowW*lowH)
        try { for((index,file) in files.withIndex()){
            progress("Stitching ${index+1}/${files.size} • ${edges.size} overlap matches")
            val f=load(file,options)
            val projected=projections[index]
            val depthMap=depthEstimator?.let { estimator ->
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
            // Build local reference exclusively from independently aligned neighboring originals.
            reference.fill(0);weights.fill(0)
            for(e in edges){
                val other=if(e.a==index)e.b else if(e.b==index)e.a else continue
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
            if(options.mesh) for(gy in 1 until rows-1)for(gx in 0 until cols){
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
            // Long coherent gradient runs supply additional normal-direction constraints.
            if(options.structural && options.mesh){
                for(k in mx.indices){
                    val x=k%cols*step;val y=k/cols*step
                    if(y<12||y>=lowH-12)continue
                    var best=Double.POSITIVE_INFINITY;var bx=0;var by=0;var baseline=Double.POSITIVE_INFINITY
                    for(oy in -3..3)for(ox in -3..3){
                        var cost=0.0;var n=0
                        for(j in -8..8 step 2)for(i in -8..8 step 2){
                            val yy=y+j;val xx=(x+i+lowW)%lowW
                            val sy=yy+my[k].roundToInt()+oy;if(sy !in 1 until lowH-1)continue
                            val sx=(xx+mx[k].roundToInt()+ox+lowW)%lowW
                            val p=yy*lowW+xx;val q=sy*lowW+sx
                            if(weights[p]<40||projected[q] ushr 24<40)continue
                            val ax=lum(reference[yy*lowW+(xx+1)%lowW])-lum(reference[yy*lowW+(xx+lowW-1)%lowW])
                            val ay=lum(reference[p+lowW])-lum(reference[p-lowW])
                            if(abs(ax)+abs(ay)<35)continue
                            val bxg=lum(projected[sy*lowW+(sx+1)%lowW])-lum(projected[sy*lowW+(sx+lowW-1)%lowW])
                            val byg=lum(projected[q+lowW])-lum(projected[q-lowW])
                            cost+=min(100,abs(ax-bxg)+abs(ay-byg));n++
                        }
                        if(n<12)continue
                        val score=cost/n+0.8*hypot(ox.toDouble(),oy.toDouble())
                        if(ox==0&&oy==0)baseline=score
                        if(score<best){best=score;bx=ox;by=oy}
                    }
                    if(baseline.isFinite()&&best<baseline*0.7){mx[k]+=bx*0.5f;my[k]+=by*0.5f}
                }
            }
            val depths=FloatArray(cols*rows){k->depthAt(k%cols*step,k/cols*step)}
            // Reproject a common virtual viewpoint using the fitted camera center and
            // per-image depth scale. Blend with the measured local field only where supported.
            if(reconstruction!=null && depthMap!=null){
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
                        val w=if(confidence[k]>0)0.25 else 0.8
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
            var sumA=0.0;var sumB=0.0;var count=0
            val ca=DoubleArray(3);val cbSum=DoubleArray(3)
            for(y in 8 until lowH-8)for(x in 0 until lowW){
                val i=y*lowW+x;val j=(y+dy)*lowW+(x+dx+lowW)%lowW
                if(weights[i]>40 && projected[j] ushr 24 >40){sumA+=lum(reference[i]);sumB+=lum(projected[j]);count++;for(k in 0..2){val sh=16-8*k;ca[k]+=(reference[i] shr sh and 255);cbSum[k]+=(projected[j] shr sh and 255)}}
            }
            val gain=if(options.exposure && count>100 && sumB>0) (sumA/sumB).coerceIn(0.8,1.25) else 1.0
            val gains=if(options.globalExposure) globalGains[index] else DoubleArray(3){k->if(options.color && count>100 && cbSum[k]>0 && sumA>0 && sumB>0) gain*(ca[k]/cbSum[k]/(sumA/sumB)).coerceIn(0.9,1.1) else gain}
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
            // Binary region optimization against the accumulated mosaic. The
            // neighborhood penalty routes cuts away from conflicting detail.
            val cut=FloatArray(lowW*lowH){1f}
            if(!nativeBlend && options.coherentSeams && !options.multiband){
                val candidate=IntArray(lowW*lowH)
                val quality=FloatArray(lowW*lowH)
                val label=BooleanArray(lowW*lowH)
                for(y in 0 until lowH)for(x in 0 until lowW){
                    val i=y*lowW+x;val yy=y+shift(my,x.toDouble(),y.toDouble()).roundToInt()
                    if(yy !in 0 until lowH)continue
                    val c=projected[yy*lowW+(x+shift(mx,x.toDouble(),y.toDouble()).roundToInt()+lowW)%lowW]
                    candidate[i]=c;quality[i]=(c ushr 24)/255f
                    label[i]=quality[i]>0 && (seamOwner[i]<0||quality[i]>seamQuality[i])
                }
                repeat(12){pass->
                    for(y in 0 until lowH)for(x in 0 until lowW){
                        val i=y*lowW+x;if((x+y)%2!=pass%2||quality[i]<=0||seamOwner[i]<0)continue
                        var oldCost=quality[i]*2.0;var newCost=seamQuality[i]*2.0
                        val neighbors=intArrayOf(y*lowW+(x+lowW-1)%lowW,y*lowW+(x+1)%lowW,((y-1).coerceAtLeast(0))*lowW+x,((y+1).coerceAtMost(lowH-1))*lowW+x)
                        for(n in neighbors){
                            val penalty=0.12+abs(lum(candidate[i])-lum(seamColors[i]))/100.0+abs(lum(candidate[n])-lum(seamColors[n]))/100.0
                            if(label[n])oldCost+=penalty else newCost+=penalty
                        }
                        label[i]=newCost<oldCost
                    }
                }
                for(i in label.indices)cut[i]=if(label[i])1f else 0f
                repeat(3){
                    val next=cut.copyOf()
                    for(y in 1 until lowH-1)for(x in 0 until lowW){
                        val i=y*lowW+x
                        if(quality[i]>0&&seamOwner[i]>=0)next[i]=(cut[i]*4+cut[y*lowW+(x+lowW-1)%lowW]+cut[y*lowW+(x+1)%lowW]+cut[i-lowW]+cut[i+lowW])/8
                    }
                    next.copyInto(cut)
                }
                for(i in label.indices)if(label[i]){seamOwner[i]=index;seamQuality[i]=quality[i];seamColors[i]=candidate[i]}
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
            val warped=if(nativeBlend) IntArray(width*height) else null
            for(y in 0 until height){
                for(x in 0 until width){
                    val sx=shift(mx,x/8.0,y/8.0);val sy=shift(my,x/8.0,y/8.0)
                    val b=(0.5-(y+0.5+sy*8)/height)*PI
                    val cb=cos(b);val z=sin(b)
                    val a=((x+0.5+sx*8)/width-0.5)*2*PI+heading
                    val c=sample(f,sin(a)*cb,cos(a)*cb,z)
                    val w=(c ushr 24)/255f;if(w<=0)continue
                    val i=y*width+x
                    if(warped!=null){warped[i]=c or 0xff000000.toInt();continue}
                    val seamMix=if(options.coherentSeams && !options.multiband && total[i]>0f) cut[(y/8)*lowW+x/8] else 1f
                    if(seamMix<=0f)continue
                    if(options.coherentSeams && !options.multiband && total[i]>0f){val keep=1f-seamMix;red[i]*=keep;green[i]*=keep;blue[i]*=keep;total[i]*=keep}
                    val weight=seamMix*(if(options.feather) w*w*w*w*w*w*w*w else w)*mask[(y/8)*lowW+x/8]
                    if(!options.multiband) red[i]+=((c shr 16 and 255)*gains[0]).coerceAtMost(255.0).toFloat()*weight
                    if(!options.multiband) green[i]+=((c shr 8 and 255)*gains[1]).coerceAtMost(255.0).toFloat()*weight
                    if(!options.multiband) blue[i]+=((c and 255)*gains[2]).coerceAtMost(255.0).toFloat()*weight
                    total[i]+=weight
                    if(options.multiband){
                        val k=(y/8)*lowW+x/8;val base=lowColor[k]
                        val br=if(base==0)0 else base shr 16 and 255
                        val bg=if(base==0)0 else base shr 8 and 255
                        val bb=if(base==0)0 else base and 255
                        fineR[i]+=((c shr 16 and 255)-br)*gains[0].toFloat()*weight
                        fineG[i]+=((c shr 8 and 255)-bg)*gains[1].toFloat()*weight
                        fineB[i]+=((c and 255)-bb)*gains[2].toFloat()*weight

                        if(x%8==4&&y%8==4){coarseR[k]+=br*gains[0].toFloat()*w;coarseG[k]+=bg*gains[1].toFloat()*w;coarseB[k]+=bb*gains[2].toFloat()*w;coarseW[k]+=w}
                    }
                }
            }
            if(warped!=null){
                val bitmap=Bitmap.createBitmap(warped,width,height,Bitmap.Config.ARGB_8888)
                try{File(warpDir,"warp-$index.png").outputStream().use{check(bitmap.compress(Bitmap.CompressFormat.PNG,100,it))}}finally{bitmap.recycle()}
            }
        }
        } catch(e:Throwable){warpDir?.deleteRecursively();throw e} finally { depthEstimator?.close() }
        if(nativeBlend){
            progress("Optimizing seams and multiband blending")
            try{SphereNative.blend(warpDir!!.absolutePath,files.size,width,height,out.absolutePath,options.globalExposure,options.coherentSeams)}finally{warpDir?.deleteRecursively()}
        } else {
        if(options.multiband){
            for(i in total.indices){
                val k=(i/width/8)*lowW+(i%width/8)
                if(coarseW[k]>0 && fineW[i]>0){
                    red[i]=(coarseR[k]/coarseW[k]+fineR[i]/fineW[i])*total[i]
                    green[i]=(coarseG[k]/coarseW[k]+fineG[i]/fineW[i])*total[i]
                    blue[i]=(coarseB[k]/coarseW[k]+fineB[i]/fineW[i])*total[i]
                }
            }
        }
        val pixels=IntArray(width*height){i->val w=total[i];if(w==0f)0xff000000.toInt() else (0xff000000.toInt() or ((red[i]/w).toInt().coerceIn(0,255) shl 16) or ((green[i]/w).toInt().coerceIn(0,255) shl 8) or (blue[i]/w).toInt().coerceIn(0,255))}
        progress("Coverage: "+(100.0*total.count{it>0f}/total.size)+"%")
        val report=JSONObject().put("frames",files.size).put("overlapEdges",edges.size).put("coverage",100.0*total.count{it>0f}/total.size).put("elapsedMs",android.os.SystemClock.elapsedRealtime()-started).put("options",options.toString()).put("depthModelAvailable",depthEstimator!=null).put("engine",if(reconstruction!=null)"3D" else "legacy").put("angularResidual",reconstruction?.residual ?: -1.0).put("cameraCenters",org.json.JSONArray(reconstruction?.centers?.map{listOf(it.x,it.y,it.z)} ?: emptyList<List<Double>>())).put("rotationCorrections",org.json.JSONArray(reconstruction?.rotations?.map{it.norm()*180/PI} ?: emptyList<Double>()))
        android.util.Log.i("UltraToneSphere",report.toString())
        val bitmap=Bitmap.createBitmap(pixels,width,height,Bitmap.Config.ARGB_8888)
        out.outputStream().use{check(bitmap.compress(Bitmap.CompressFormat.JPEG,95,it))}
        bitmap.recycle()
        }
        val xmp="""<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description rdf:about="" GPano:CaptureSoftware="UltraTone" GPano:StitchingSoftware="UltraTone" GPano:SourcePhotosCount="${files.size}" GPano:InitialViewPitchDegrees="0" GPano:InitialViewRollDegrees="0" GPano:InitialHorizontalFOVDegrees="75" xmlns:GPano="http://ns.google.com/photos/1.0/panorama/" GPano:ProjectionType="equirectangular" GPano:UsePanoramaViewer="True" GPano:FullPanoWidthPixels="$width" GPano:FullPanoHeightPixels="$height" GPano:CroppedAreaImageWidthPixels="$width" GPano:CroppedAreaImageHeightPixels="$height" GPano:CroppedAreaLeftPixels="0" GPano:CroppedAreaTopPixels="0"/></rdf:RDF></x:xmpmeta>"""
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
        } finally { temp.delete() }
    }
}
