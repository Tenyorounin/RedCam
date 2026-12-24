package ca.pwalker.ultratone

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import ai.onnxruntime.OnnxJavaType
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import org.json.JSONObject
import kotlin.math.*

/**
 * Experimental, offline MI-GAN visual repair. It operates in a perspective
 * chart looking directly at each pole, rather than the stretched spherical
 * image. Only native coverage holes can receive generated pixels. Existing
 * photographed pixels and all OpenCV camera/warp solutions remain untouched.
 */
internal object SphereInpainting {
    private const val MODEL = "sphere_migan_pipeline_v2.onnx"
    private const val SIDE = 768
    private const val RADIUS = 1.05
    private const val MAX_MISSING_FRACTION = 0.02

    fun repair(context:Context,baseline:File,coverage:File,candidate:File,
               report:JSONObject,progress:(String)->Unit):Boolean {
        val started=android.os.SystemClock.elapsedRealtime()
        val image=BitmapFactory.decodeFile(baseline.absolutePath,BitmapFactory.Options().apply{inMutable=true})
            ?:error("Invalid lossless sphere input")
        try {
            val w=image.width;val h=image.height
            check(w==2*h&&w in 2048..4096){"Unexpected sphere dimensions"}
            val mask=BitmapFactory.decodeFile(coverage.absolutePath)?:error("Missing full-resolution coverage")
            val holes=BooleanArray(w*h)
            var missing=0
            val poleCounts=intArrayOf(0,0)
            try {
                check(mask.width==w&&mask.height==h){"Coverage dimensions differ"}
                val row=IntArray(w)
                for(y in 0 until h){
                    mask.getPixels(row,0,w,0,y,w,1)
                    for(x in 0 until w)if((row[x] and 255)==0){
                        holes[y*w+x]=true;missing++
                        if(y<h/4)poleCounts[0]++ else if(y>=3*h/4)poleCounts[1]++
                    }
                }
            }finally{mask.recycle()}
            report.put("nativeMissingPixels",missing).put("northMissingPixels",poleCounts[0])
                .put("southMissingPixels",poleCounts[1]).put("chartSize",SIDE)
            if(missing==0||missing.toDouble()/(w*h)>MAX_MISSING_FRACTION){
                report.put("status","skipped_coverage_limit");return false
            }
            if(poleCounts.sum()==0){report.put("status","no_polar_holes");return false}
            val pixels=IntArray(w*h);image.getPixels(pixels,0,w,0,0,w,h)
            val environment=OrtEnvironment.getEnvironment()
            val model=context.assets.open(MODEL).use{it.readBytes()}
            var filled=0
            val options=OrtSession.SessionOptions().apply{setIntraOpNumThreads(3)}
            try {
                environment.createSession(model,options).use{session->
                    check(session.inputNames.containsAll(listOf("image","mask"))){"Unexpected MI-GAN inputs"}
                    for(pole in 0..1){
                        if(poleCounts[pole]==0)continue
                        val north=pole==0
                        progress(if(north)"Local AI: repairing upper pole gaps" else "Local AI: repairing ground pole gaps")
                        val repaired=repairPole(environment,session,pixels,holes,w,h,north)
                        report.put(if(north)"northSynthesized" else "southSynthesized",repaired)
                        filled+=repaired
                    }
                }
            }finally{options.close()}
            report.put("synthesizedPixels",filled).put("remainingNativeHoles",missing-filled)
                .put("elapsedMs",android.os.SystemClock.elapsedRealtime()-started)
            if(filled==0){report.put("status","no_safe_repair");return false}
            // No shift, resampling or repainting of any covered input pixel.
            // Encode once from the lossless baseline + synthetic hole pixels.
            image.setPixels(pixels,0,w,0,0,w,h)
            candidate.outputStream().use{check(image.compress(Bitmap.CompressFormat.JPEG,95,it)){"AI JPEG encode failed"}}
            return candidate.length()>0
        }finally{image.recycle()}
    }

    private fun repairPole(env:OrtEnvironment,session:OrtSession,pixels:IntArray,holes:BooleanArray,
                           w:Int,h:Int,north:Boolean):Int {
        val n=SIDE*SIDE
        val rgb=ByteBuffer.allocateDirect(3*n).order(ByteOrder.nativeOrder())
        val mask=ByteBuffer.allocateDirect(n).order(ByteOrder.nativeOrder())
        var chartHoles=0
        for(y in 0 until SIDE)for(x in 0 until SIDE){
            val u=(2.0*x/(SIDE-1)-1.0)*RADIUS
            val v=(2.0*y/(SIDE-1)-1.0)*RADIUS
            val r=hypot(u,v)
            val lon=atan2(u,v)
            val theta=if(north)atan(r) else PI-atan(r)
            val sx=(lon+PI)*w/(2*PI)-0.5
            val sy=(theta*h/PI-0.5).coerceIn(0.0,h-1.0)
            val x0=((floor(sx).toInt()%w)+w)%w
            val x1=(x0+1)%w
            val y0=floor(sy).toInt()
            val y1=min(y0+1,h-1)
            // Mark all missing samples, including non-polar corner context;
            // only the allowed central polar region is copied back later.
            val bad=holes[y0*w+x0]||holes[y0*w+x1]||holes[y1*w+x0]||holes[y1*w+x1]
            val i=y*SIDE+x
            if(bad)chartHoles++
            mask.put(i,if(bad)0.toByte() else 255.toByte())
            val color=if(bad)0 else interpolate(pixels[y0*w+x0],pixels[y0*w+x1],
                pixels[y1*w+x0],pixels[y1*w+x1],sx-floor(sx),sy-y0)
            rgb.put(i,(color shr 16).toByte())
            rgb.put(i+n,(color shr 8).toByte())
            rgb.put(i+2*n,color.toByte())
        }
        if(chartHoles<8||chartHoles>n*0.15)return 0
        val chart=IntArray(n)
        OnnxTensor.createTensor(env,rgb,longArrayOf(1,3,SIDE.toLong(),SIDE.toLong()),OnnxJavaType.UINT8).use{input->
            OnnxTensor.createTensor(env,mask,longArrayOf(1,1,SIDE.toLong(),SIDE.toLong()),OnnxJavaType.UINT8).use{missing->
                session.run(mapOf("image" to input,"mask" to missing)).use{result->
                    val output=result[0] as OnnxTensor
                    check(output.info.shape.contentEquals(longArrayOf(1,3,SIDE.toLong(),SIDE.toLong()))){"Unexpected MI-GAN output shape"}
                    val data=output.byteBuffer.duplicate().apply{rewind()}
                    check(data.remaining()>=3*n){"Incomplete MI-GAN output"}
                    var dark=0
                    for(i in 0 until n){
                        val c=0xff000000.toInt() or ((data.get(i).toInt() and 255) shl 16) or
                            ((data.get(i+n).toInt() and 255) shl 8) or (data.get(i+2*n).toInt() and 255)
                        chart[i]=c
                        if(mask.get(i).toInt()==0&&(c and 0xffffff)==0)dark++
                    }
                    if(dark>chartHoles/2)return 0
                }
            }
        }
        // Longitude is periodic, including at the equirectangular wrap.
        val begin=if(north)0 else 3*h/4
        val end=if(north)h/4 else h
        val sinLon=DoubleArray(w){sin((it+0.5)*2*PI/w-PI)}
        val cosLon=DoubleArray(w){cos((it+0.5)*2*PI/w-PI)}
        var filled=0
        for(y in begin until end){
            val theta=(y+0.5)*PI/h
            val r=tan(if(north)theta else PI-theta)
            for(x in 0 until w){
                val i=y*w+x
                if(!holes[i])continue
                val cx=((r*sinLon[x]/RADIUS+1)*0.5*(SIDE-1)).coerceIn(0.0,SIDE-1.0)
                val cy=((r*cosLon[x]/RADIUS+1)*0.5*(SIDE-1)).coerceIn(0.0,SIDE-1.0)
                val a=floor(cx).toInt();val b=floor(cy).toInt()
                val a1=min(a+1,SIDE-1);val b1=min(b+1,SIDE-1)
                // Do not invent a fill if the chart did not represent this hole.
                if(mask.get(b*SIDE+a).toInt()!=0&&mask.get(b*SIDE+a1).toInt()!=0&&
                   mask.get(b1*SIDE+a).toInt()!=0&&mask.get(b1*SIDE+a1).toInt()!=0)continue
                val c=interpolate(chart[b*SIDE+a],chart[b*SIDE+a1],chart[b1*SIDE+a],chart[b1*SIDE+a1],cx-a,cy-b)
                if((c and 0xffffff)==0)continue
                pixels[i]=c;filled++
            }
        }
        return filled
    }

    private fun interpolate(a:Int,b:Int,c:Int,d:Int,x:Double,y:Double):Int {
        fun channel(shift:Int):Int {
            fun v(p:Int)=(p shr shift) and 255
            val top=v(a)*(1-x)+v(b)*x
            val bottom=v(c)*(1-x)+v(d)*x
            return (top*(1-y)+bottom*y).roundToInt().coerceIn(0,255)
        }
        return 0xff000000.toInt() or (channel(16) shl 16) or (channel(8) shl 8) or channel(0)
    }
}
