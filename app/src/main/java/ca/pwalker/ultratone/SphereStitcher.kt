package ca.pwalker.ultratone

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import androidx.exifinterface.media.ExifInterface
import java.io.File
import org.json.JSONObject
import kotlin.math.*

object SphereStitcher {
    private data class Frame(val pixels:IntArray,val w:Int,val h:Int,val r:FloatArray,val fx:Double,val fy:Double,val cx:Double,val cy:Double)
    private fun load(file:File):Frame {
        val j=JSONObject(file.resolveSibling(file.nameWithoutExtension+".json").readText())
        val a=j.getJSONArray("rotationMatrix")
        val r=FloatArray(9){a.getDouble(it).toFloat()}
        val b=BitmapFactory.decodeFile(file.path,BitmapFactory.Options().apply{inSampleSize=2}) ?: error("Invalid JPEG")
        val w=b.width;val h=b.height
        val p=IntArray(w*h);b.getPixels(p,0,w,0,0,w,h);b.recycle()
        val ex=ExifInterface(file.path)
        val focal=ex.getAttributeDouble(ExifInterface.TAG_FOCAL_LENGTH,0.0)
        val sw=j.optDouble("sensorWidthMm",0.0);val sh=j.optDouble("sensorHeightMm",0.0)
        val fx=if(focal>0 && sw>0) focal*w/sw else w/1.35
        val fy=if(focal>0 && sh>0) focal*h/sh else fx
        return Frame(p,w,h,r,fx,fy,w/2.0,h/2.0)
    }
    private fun File.resolveSibling(name:String)=File(parentFile,name)
    private fun lum(c:Int)=((c shr 16 and 255)*77+(c shr 8 and 255)*150+(c and 255)*29)/256
    private fun sample(f:Frame,x:Double,y:Double,z:Double):Int {
        val r=f.r
        val d=-(r[2]*x+r[5]*y+r[8]*z)
        if(d<=0.0)return 0
        val u=f.cx-f.fx*(r[1]*x+r[4]*y+r[7]*z)/d
        val v=f.cy-f.fy*(r[0]*x+r[3]*y+r[6]*z)/d
        val ix=u.toInt();val iy=v.toInt()
        if(u<0||v<0||ix>=f.w-1||iy>=f.h-1)return 0
        val edge=min(min(u,f.w-1-u)/f.w,min(v,f.h-1-v)/f.h)
        val weight=(edge*510).toInt().coerceIn(1,255)
        return (f.pixels[iy*f.w+ix] and 0xffffff) or (weight shl 24)
    }
    fun stitch(dir:File,out:File,progress:(String)->Unit) {
        val files=dir.listFiles()?.filter{it.extension=="jpg"}?.sortedBy{it.nameWithoutExtension.substringAfterLast('-').toIntOrNull() ?: 0} ?: error("No frames")
        require(files.isNotEmpty())
        val width=4096;val height=2048
        val lowW=512;val lowH=256
        val reference=IntArray(lowW*lowH)
        val weights=IntArray(lowW*lowH)
        val winner=FloatArray(width*height)
        val red=FloatArray(width*height);val green=FloatArray(width*height);val blue=FloatArray(width*height);val total=FloatArray(width*height)
        val first=load(files[files.size/2])
        val heading=atan2(-first.r[2].toDouble(),-first.r[5].toDouble())
        fun ray(px:Double,py:Double,w:Int,h:Int):DoubleArray {
            val a=(px/w-0.5)*2*PI+heading
            val b=(0.5-py/h)*PI
            return doubleArrayOf(sin(a)*cos(b),cos(a)*cos(b),sin(b))
        }
        for((index,file) in files.withIndex()){
            progress("Aligning and stitching ${index+1}/${files.size}")
            val f=load(file)
            val projected=IntArray(lowW*lowH)
            for(y in 0 until lowH)for(x in 0 until lowW){
                val v=ray(x+0.5,y+0.5,lowW,lowH)
                projected[y*lowW+x]=sample(f,v[0],v[1],v[2])
            }
            // Match local gradient patterns in spherical overlap, with bounded sensor prior.
            var best=Double.POSITIVE_INFINITY;var dx=0;var dy=0
            for(sy in -3..3)for(sx in -4..4){
                var cost=0.0;var n=0
                for(y in 5 until lowH-5 step 3)for(x in 0 until lowW step 3){
                    val i=y*lowW+x;val j=(y+sy)*lowW+(x+sx+lowW)%lowW
                    if(weights[i]<25 || projected[j] ushr 24 <25)continue
                    val i2=i+lowW;val j2=j+lowW
                    if(weights[i2]<25 || projected[j2] ushr 24 <25)continue
                    val g=lum(reference[i])-lum(reference[i2]);val h=lum(projected[j])-lum(projected[j2])
                    if(abs(g)+abs(h)<12)continue
                    cost+=min(50,abs(g-h));n++
                }
                if(n>=35){val score=cost/n+0.25*(abs(sx)+abs(sy));if(score<best){best=score;dx=sx;dy=sy}}
            }
            // Local overlap registration: bounded gradient patch search, regularized to global shift.
            val step=16;val cols=lowW/step;val rows=lowH/step
            val mx=FloatArray(cols*rows){dx.toFloat()};val my=FloatArray(cols*rows){dy.toFloat()}
            val confidence=FloatArray(cols*rows)
            for(gy in 1 until rows-1)for(gx in 0 until cols){
                val cx=gx*step;val cy=gy*step;val k=gy*cols+gx
                var bestLocal=Double.POSITIVE_INFINITY;var baseline=Double.POSITIVE_INFINITY
                var bx=dx;var by=dy
                for(sy in dy-5..dy+5)for(sx in dx-6..dx+6){
                    var cost=0.0;var n=0
                    for(oy in -6..6 step 2)for(ox in -6..6 step 2){
                        val yy=cy+oy;val ty=yy+sy
                        if(ty<1||ty>=lowH-1)continue
                        val i=yy*lowW+(cx+ox+lowW)%lowW
                        val j=ty*lowW+(cx+ox+sx+lowW)%lowW
                        if(weights[i]<20||projected[j] ushr 24 <20||weights[i+lowW]<20||projected[j+lowW] ushr 24 <20)continue
                        val a=lum(reference[i])-lum(reference[i+lowW]);val b=lum(projected[j])-lum(projected[j+lowW])
                        if(abs(a)+abs(b)<10)continue
                        cost+=min(45,abs(a-b));n++
                    }
                    if(n>=10){
                        val score=cost/n+0.35*(abs(sx-dx)+abs(sy-dy))
                        if(sx==dx&&sy==dy)baseline=score
                        if(score<bestLocal){bestLocal=score;bx=sx;by=sy}
                    }
                }
                if(baseline.isFinite() && bestLocal<baseline*0.8){mx[k]=bx.toFloat();my[k]=by.toFloat();confidence[k]=1f}
            }
            repeat(3){
                val nx=mx.copyOf();val ny=my.copyOf()
                for(y in 1 until rows-1)for(x in 0 until cols){
                    val k=y*cols+x
                    val neighbors=intArrayOf(y*cols+(x+cols-1)%cols,y*cols+(x+1)%cols,k-cols,k+cols)
                    val anchor=if(confidence[k]>0) 4f else 0.5f
                    nx[k]=(mx[k]*anchor+neighbors.sumOf{mx[it].toDouble()}.toFloat())/(anchor+4)
                    ny[k]=(my[k]*anchor+neighbors.sumOf{my[it].toDouble()}.toFloat())/(anchor+4)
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
            for(y in 4 until lowH-4)for(x in 0 until lowW){
                val i=y*lowW+x;val j=(y+dy)*lowW+(x+dx+lowW)%lowW
                if(weights[i]>40 && projected[j] ushr 24 >40){sumA+=lum(reference[i]);sumB+=lum(projected[j]);count++}
            }
            val gain=if(count>100 && sumB>0) (sumA/sumB).coerceIn(0.8,1.25) else 1.0
            for(y in 0 until lowH)for(x in 0 until lowW){
                val yy=y+shift(my,x.toDouble(),y.toDouble()).roundToInt();if(yy !in 0 until lowH)continue
                val i=y*lowW+x;val c=projected[yy*lowW+(x+shift(mx,x.toDouble(),y.toDouble()).roundToInt()+lowW)%lowW];val w=c ushr 24
                if(w>weights[i]){reference[i]=c;weights[i]=w}
            }
            for(y in 0 until height){
                for(x in 0 until width){
                    val sx=shift(mx,x/8.0,y/8.0);val sy=shift(my,x/8.0,y/8.0)
                    val b=(0.5-(y+0.5+sy*8)/height)*PI
                    val cb=cos(b);val z=sin(b)
                    val a=((x+0.5+sx*8)/width-0.5)*2*PI+heading
                    val c=sample(f,sin(a)*cb,cos(a)*cb,z)
                    val w=(c ushr 24)/255f;if(w<=0)continue
                    val i=y*width+x;val weight=w*w*w*w
                    // Prefer a single source where overlap disagrees, feather only consistent pixels.
                    val old=total[i]
                    if(old>0f){
                        val previous=(red[i]*0.299f+green[i]*0.587f+blue[i]*0.114f)/old
                        val delta=abs(previous-lum(c)*gain)
                        if(delta>22){
                            if(weight<=winner[i])continue
                            red[i]=0f;green[i]=0f;blue[i]=0f;total[i]=0f
                        }
                    }
                    winner[i]=max(winner[i],weight)
                    red[i]+=((c shr 16 and 255)*gain).coerceAtMost(255.0).toFloat()*weight
                    green[i]+=((c shr 8 and 255)*gain).coerceAtMost(255.0).toFloat()*weight
                    blue[i]+=((c and 255)*gain).coerceAtMost(255.0).toFloat()*weight
                    total[i]+=weight
                }
            }
        }
        val pixels=IntArray(width*height){i->val w=total[i];if(w==0f)0xff000000.toInt() else (0xff000000.toInt() or ((red[i]/w).toInt().coerceIn(0,255) shl 16) or ((green[i]/w).toInt().coerceIn(0,255) shl 8) or (blue[i]/w).toInt().coerceIn(0,255))}
        val bitmap=Bitmap.createBitmap(pixels,width,height,Bitmap.Config.ARGB_8888)
        out.outputStream().use{check(bitmap.compress(Bitmap.CompressFormat.JPEG,95,it))}
        bitmap.recycle()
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
