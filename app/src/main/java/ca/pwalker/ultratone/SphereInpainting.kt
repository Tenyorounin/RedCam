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
import java.util.BitSet
import org.json.JSONObject
import kotlin.math.*

/**
 * Offline MI-GAN visual repair. Native pole coverage holes use perspective
 * charts; compact photographer-foot regions use the same ground chart.
 * Explicitly segmented cropped foreground elsewhere uses small local crops.
 * Only the respective masks can receive generated pixels.
 */
internal object SphereInpainting {
    private const val MODEL = "sphere_migan_pipeline_v2.onnx"
    private const val SIDE = 768
    private const val RADIUS = 1.05
    private const val MAX_MISSING_FRACTION = 0.02

    // A 37.9 MP ARGB IntArray would duplicate the 145 MiB bitmap.
    // Keep one mutable image and read/write only the pixels the small
    // inference charts need. Compact bitsets retain exact full-size masks.
    private class PixelAccess(private val image:Bitmap) {
        private val width=image.width
        operator fun get(i:Int)=image.getPixel(i%width,i/width)
        operator fun set(i:Int,value:Int){image.setPixel(i%width,i/width,value)}
    }
    private fun decodeMask(file:File)=BitmapFactory.decodeFile(file.absolutePath,
        BitmapFactory.Options().apply{inPreferredConfig=Bitmap.Config.RGB_565})

    fun repair(context:Context,baseline:File,coverage:File,sceneRepair:File?,nadirRepair:File?,candidate:File,
               report:JSONObject,progress:(String)->Unit,recoveryOnly:Boolean=false,jpegQuality:Int=95,boundedHoleMask:File?=null):Boolean {
        val started=android.os.SystemClock.elapsedRealtime()
        val image=BitmapFactory.decodeFile(baseline.absolutePath,BitmapFactory.Options().apply{inMutable=true})
            ?:error("Invalid lossless sphere input")
        try {
            val w=image.width;val h=image.height
            check(w==2*h&&w in 2048..SphereStitcher.PHOTO_SPHERE_WIDTH){"Unexpected sphere dimensions"}
            val mask=decodeMask(coverage)?:error("Missing full-resolution coverage")
            val holes=BitSet(w*h)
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
            // The source-specific photographer mask is distinct from true
            // missing rays. Admit only pixels in the nadir chart and cap size.
            var nadir: BitSet?=null
            var nadirCount=0
            if(!recoveryOnly&&nadirRepair?.isFile==true){
                val nm=decodeMask(nadirRepair)
                if(nm!=null)try{
                    check(nm.width==w&&nm.height==h){"Nadir mask dimensions differ"}
                    val marks=BitSet(w*h)
                    val row=IntArray(w)
                    for(y in 3*h/4 until h){
                        nm.getPixels(row,0,w,0,y,w,1)
                        for(x in 0 until w)if((row[x] and 255)>127&&!holes[y*w+x]){
                            marks[y*w+x]=true;nadirCount++
                        }
                    }
                    nadir=marks
                }finally{nm.recycle()}
            }
            val nadirAllowed=nadirCount>0&&nadirCount.toDouble()/(w*h)<=.009&&
                (missing+nadirCount).toDouble()/(w*h)<=MAX_MISSING_FRACTION
            if(!nadirAllowed)nadir=null
            report.put("nadirRepairRequestedPixels",nadirCount).put("nadirRepairAllowed",nadirAllowed)
            val scene=BitSet(w*h)
            var sceneCount=0
            if(sceneRepair?.isFile==true){
                val sm=decodeMask(sceneRepair)
                if(sm!=null)try{
                    check(sm.width==w&&sm.height==h){"Scene mask dimensions differ"}
                    val row=IntArray(w)
                    for(y in 0 until h){
                        sm.getPixels(row,0,w,0,y,w,1)
                        for(x in 0 until w)if((row[x] and 255)>127&&(if(recoveryOnly)holes[y*w+x] else !holes[y*w+x])){
                            scene[y*w+x]=true;sceneCount++
                        }
                    }
                }finally{sm.recycle()}
            }
            // Deliberately mask only small, explicitly detected fragments.
            // Never reinterpret structural pixels/black areas as scene holes.
            val sceneAllowed=sceneCount>0&&sceneCount.toDouble()/(w*h)<=.007
            // A best-effort primary render may contain large genuine gaps.
            // Only the native connected-component safe mask may be filled;
            // the separate foreground cleanup remains available.
            val safeGaps=BitSet(w*h)
            if(boundedHoleMask?.isFile==true){
                val sm=decodeMask(boundedHoleMask)
                if(sm!=null)try{
                    check(sm.width==w&&sm.height==h){"Recovery mask dimensions differ"}
                    val row=IntArray(w)
                    for(y in 0 until h){
                        sm.getPixels(row,0,w,0,y,w,1)
                        for(x in 0 until w)if((row[x] and 255)>127&&holes[y*w+x])safeGaps[y*w+x]=true
                    }
                }finally{sm.recycle()}
            }
            val safeAllowed=safeGaps.cardinality()>0&&safeGaps.cardinality().toDouble()/(w*h)<=.0065
            val poleAllowed=boundedHoleMask==null&&!recoveryOnly&&missing>0&&missing.toDouble()/(w*h)<=MAX_MISSING_FRACTION
            report.put("sceneRepairRequestedPixels",sceneCount).put("sceneRepairAllowed",sceneAllowed)
            if((!poleAllowed||poleCounts.sum()==0)&&!nadirAllowed&&!sceneAllowed&&!safeAllowed){report.put("status","no_safe_repair_mask");return false}
            val pixels=PixelAccess(image)
            val environment=OrtEnvironment.getEnvironment()
            val model=context.assets.open(MODEL).use{it.readBytes()}
            var filled=0
            var sceneFilled=0
            var nadirFilled=0
            var safeFilled=0
            val options=OrtSession.SessionOptions().apply{setIntraOpNumThreads(3)}
            try {
                environment.createSession(model,options).use{session->
                    check(session.inputNames.containsAll(listOf("image","mask"))){"Unexpected MI-GAN inputs"}
                    for(pole in 0..1){
                        val north=pole==0
                        val foreground=if(north||(boundedHoleMask!=null&&poleCounts[pole]>0))null else nadir
                        if((!poleAllowed||poleCounts[pole]==0)&&foreground==null)continue
                        progress(if(north)"Local AI: repairing upper pole gaps" else "Local AI: repairing ground pole")
                        val repaired=repairPole(environment,session,pixels,holes,foreground,w,h,north,report)
                        report.put(if(north)"northSynthesized" else "southSynthesized",repaired.native)
                        filled+=repaired.native
                        nadirFilled+=repaired.foreground
                    }
                    if(safeAllowed){
                        progress("Local AI: repairing isolated recovery holes")
                        try{safeFilled=repairScene(environment,session,pixels,holes,safeGaps,w,h,report)}
                        catch(e:Exception){report.put("boundedHoleRepairError",e.message?:e.javaClass.simpleName)}
                    }
                    if(sceneAllowed){
                        progress(if(recoveryOnly)"Local AI: repairing isolated recovery holes" else "Local AI: repairing masked cropped foreground")
                        try{
                            sceneFilled=repairScene(environment,session,pixels,holes,scene,w,h,report)
                        }catch(e:Exception){
                            report.put("sceneRepairError",e.message?:e.javaClass.simpleName)
                        }
                    }
                }
            }finally{options.close()}
            report.put("synthesizedPixels",filled+sceneFilled+nadirFilled+safeFilled).put("nativeSynthesizedPixels",filled+safeFilled+(if(recoveryOnly)sceneFilled else 0))
                .put("sceneSynthesizedPixels",sceneFilled).put("nadirSynthesizedPixels",nadirFilled)
                .put("remainingNativeHoles",missing-filled-safeFilled-(if(recoveryOnly)sceneFilled else 0)).put("remainingNadirForeground",nadirCount-nadirFilled)
                .put("elapsedMs",android.os.SystemClock.elapsedRealtime()-started)
            if(filled+sceneFilled+nadirFilled+safeFilled==0){report.put("status","no_safe_repair");return false}
            // Encode once. Outside the explicit repair masks, retain the
            // lossless native baseline exactly.
            candidate.outputStream().use{check(image.compress(Bitmap.CompressFormat.JPEG,jpegQuality.coerceIn(90,100),it)){"AI JPEG encode failed"}}
            return candidate.length()>0
        }finally{image.recycle()}
    }

    // A local equirectangular crop is appropriate in the scene band
    // (not at the poles). Keep native pixel resolution and a large context.
    // Group neighboring marked tiles, so each small person fragment
    // is generated coherently in one inference rather than tiled seams.
    private fun repairScene(env:OrtEnvironment,session:OrtSession,pixels:PixelAccess,
                            holes:BitSet,scene:BitSet,w:Int,h:Int,report:JSONObject):Int {
        // Preserve the angular footprint of the established 4096-pixel
        // scene charts at the larger output resolution. Only generated
        // foreground pixels are resampled back into the original raster.
        val scale=max(1.0,w/4096.0)
        val tile=(192*scale).roundToInt()
        val span=(SIDE*scale).roundToInt()
        val maxComponent=((SIDE-128)*scale).roundToInt()
        val tw=(w+tile-1)/tile;val th=(h+tile-1)/tile
        val active=BooleanArray(tw*th)
        var marked=scene.nextSetBit(0)
        while(marked>=0){
            active[(marked/w/tile)*tw+(marked%w/tile)]=true
            marked=scene.nextSetBit(marked+1)
        }
        val seen=BooleanArray(active.size)
        val n=SIDE*SIDE
        var filled=0;var charts=0
        for(seed in active.indices){
            if(!active[seed]||seen[seed])continue
            val list=ArrayList<Int>();list.add(seed);seen[seed]=true
            var pos=0
            var minX=seed%tw;var maxX=minX;var minY=seed/tw;var maxY=minY
            while(pos<list.size){
                val i=list[pos++];val x=i%tw;val y=i/tw
                minX=min(minX,x);maxX=max(maxX,x);minY=min(minY,y);maxY=max(maxY,y)
                for(dy in -1..1)for(dx in -1..1){
                    val a=x+dx;val b=y+dy
                    if(a !in 0 until tw||b !in 0 until th)continue
                    val j=b*tw+a
                    if(active[j]&&!seen[j]){seen[j]=true;list.add(j)}
                }
            }
            if(charts>=12)break
            // Do not inpaint large portions of the scene.
            if((maxX-minX+1)*tile>maxComponent||(maxY-minY+1)*tile>maxComponent)continue
            val left=(minX*tile+min(w,(maxX+1)*tile))/2-span/2
            val top=((minY*tile+min(h,(maxY+1)*tile))/2-span/2).coerceIn(0,h-span)
            val rgb=ByteBuffer.allocateDirect(3*n).order(ByteOrder.nativeOrder())
            val mask=ByteBuffer.allocateDirect(n).order(ByteOrder.nativeOrder())
            var chartHoles=0
            for(y in 0 until SIDE)for(x in 0 until SIDE){
                val sx=((left+((x+.5)*span/SIDE).toInt())%w+w)%w
                val sy=top+((y+.5)*span/SIDE).toInt()
                val at=sy*w+sx
                // A thin masked fragment must not disappear during chart
                // sampling: a model cell is masked if any contributing
                // original pixel is marked.
                var bad=scene[at]||holes[at]
                if(span>SIDE&&!bad){
                    val x0=x*span/SIDE;val x1=((x+1)*span+SIDE-1)/SIDE
                    val y0=y*span/SIDE;val y1=((y+1)*span+SIDE-1)/SIDE
                    search@ for(yy in y0 until y1)for(xx in x0 until x1){
                        val q=(top+yy)*w+((left+xx)%w+w)%w
                        if(scene[q]||holes[q]){bad=true;break@search}
                    }
                }
                val i=y*SIDE+x
                if(bad)chartHoles++
                mask.put(i,if(bad)0.toByte() else 255.toByte())
                val c=if(bad)0 else pixels[at]
                rgb.put(i,(c shr 16).toByte());rgb.put(i+n,(c shr 8).toByte());rgb.put(i+2*n,c.toByte())
            }
            if(chartHoles==0||chartHoles>n*.12)continue
            val chart=IntArray(n)
            var dark=0
            OnnxTensor.createTensor(env,rgb,longArrayOf(1,3,SIDE.toLong(),SIDE.toLong()),OnnxJavaType.UINT8).use{input->
                OnnxTensor.createTensor(env,mask,longArrayOf(1,1,SIDE.toLong(),SIDE.toLong()),OnnxJavaType.UINT8).use{missing->
                    session.run(mapOf("image" to input,"mask" to missing)).use{result->
                        val output=result[0] as OnnxTensor
                        check(output.info.shape.contentEquals(longArrayOf(1,3,SIDE.toLong(),SIDE.toLong()))){"Unexpected MI-GAN scene output"}
                        val data=output.byteBuffer.duplicate().apply{rewind()}
                        check(data.remaining()>=3*n){"Incomplete scene AI output"}
                        for(i in 0 until n){
                            val c=0xff000000.toInt() or ((data.get(i).toInt() and 255) shl 16) or
                                ((data.get(i+n).toInt() and 255) shl 8) or (data.get(i+2*n).toInt() and 255)
                            chart[i]=c
                            if(mask.get(i).toInt()==0&&(c and 0xffffff)==0)dark++
                        }
                    }
                }
            }
            if(dark>chartHoles/2)continue
            charts++
            // Copy exactly the marked cells of this component, not the
            // surrounding crop, and never a protected person or native hole.
            for(t in list){
                val tx=t%tw;val ty=t/tw
                for(y in ty*tile until min(h,(ty+1)*tile))for(x in tx*tile until min(w,(tx+1)*tile)){
                    val i=y*w+x
                    if(!scene[i])continue
                    val sx=((x-left)%w+w)%w;val sy=y-top
                    if(sx !in 0 until span||sy !in 0 until span)continue
                    val cx=((sx+.5)*SIDE/span-.5).coerceIn(0.0,SIDE-1.0)
                    val cy=((sy+.5)*SIDE/span-.5).coerceIn(0.0,SIDE-1.0)
                    val a=floor(cx).toInt();val b=floor(cy).toInt()
                    val a1=min(a+1,SIDE-1);val b1=min(b+1,SIDE-1)
                    val c=interpolate(chart[b*SIDE+a],chart[b*SIDE+a1],chart[b1*SIDE+a],chart[b1*SIDE+a1],cx-a,cy-b)
                    if((c and 0xffffff)==0)continue
                    pixels[i]=c;filled++
                }
            }
        }
        report.put("sceneRepairCharts",charts)
        return filled
    }

    private data class PoleFill(val native:Int=0,val foreground:Int=0)

    private fun repairPole(env:OrtEnvironment,session:OrtSession,pixels:PixelAccess,holes:BitSet,foreground:BitSet?,
                           w:Int,h:Int,north:Boolean,report:JSONObject):PoleFill {
        fun bad(i:Int)=holes[i]||foreground?.get(i)==true
        val n=SIDE*SIDE
        val rgb=ByteBuffer.allocateDirect(3*n).order(ByteOrder.nativeOrder())
        val mask=ByteBuffer.allocateDirect(n).order(ByteOrder.nativeOrder())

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
            val missing=bad(y0*w+x0)||bad(y0*w+x1)||bad(y1*w+x0)||bad(y1*w+x1)
            val i=y*SIDE+x
            mask.put(i,if(missing)0.toByte() else 255.toByte())
            val color=if(missing)0 else interpolate(pixels[y0*w+x0],pixels[y0*w+x1],
                pixels[y1*w+x0],pixels[y1*w+x1],sx-floor(sx),sy-y0)
            rgb.put(i,(color shr 16).toByte())
            rgb.put(i+n,(color shr 8).toByte())
            rgb.put(i+2*n,color.toByte())
        }
        // Longitude is periodic, including at the equirectangular wrap.
        val begin=if(north)0 else 3*h/4
        val end=if(north)h/4 else h
        val sinLon=DoubleArray(w){sin((it+0.5)*2*PI/w-PI)}
        val cosLon=DoubleArray(w){cos((it+0.5)*2*PI/w-PI)}
        // Project each missing output pixel into the mask as well. An inverse
        // chart lookup alone can skip thin gaps between adjacent chart samples.
        for(y in begin until end){
            val theta=(y+0.5)*PI/h
            val r=tan(if(north)theta else PI-theta)
            for(x in 0 until w)if(bad(y*w+x)){
                val u=((r*sinLon[x]/RADIUS+1)*0.5*(SIDE-1)).roundToInt()
                val v=((r*cosLon[x]/RADIUS+1)*0.5*(SIDE-1)).roundToInt()
                mask.put(v*SIDE+u,0.toByte())
            }
        }
        // Move MI-GAN's blending boundary into real context. Do not copy
        // this margin back to the sphere. Only holes and approved foreground are writable.
        val gap=BooleanArray(n){mask.get(it).toInt()==0}
        val pad=5
        val rows=BooleanArray(n)
        for(i in 0 until n)if(mask.get(i).toInt()==0){
            val x=i%SIDE
            for(j in max(-pad,-x)..min(pad,SIDE-1-x))rows[i+j]=true
        }
        for(i in 0 until n)if(rows[i]){
            val y=i/SIDE
            for(j in max(-pad,-y)..min(pad,SIDE-1-y))mask.put(i+j*SIDE,0.toByte())
        }
        val chartHoles=(0 until n).count{mask.get(it).toInt()==0}
        if(chartHoles>n*0.15)return PoleFill()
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
                    if(dark>chartHoles/2)return PoleFill()
                }
            }
        }
        if(!north)guideTexture(rgb,gap,chart,report)
        var nativeFilled=0
        var foregroundFilled=0
        for(y in begin until end){
            val theta=(y+0.5)*PI/h
            val r=tan(if(north)theta else PI-theta)
            for(x in 0 until w){
                val i=y*w+x
                if(!bad(i))continue
                val cx=((r*sinLon[x]/RADIUS+1)*0.5*(SIDE-1)).coerceIn(0.0,SIDE-1.0)
                val cy=((r*cosLon[x]/RADIUS+1)*0.5*(SIDE-1)).coerceIn(0.0,SIDE-1.0)
                val a=floor(cx).toInt();val b=floor(cy).toInt()
                val a1=min(a+1,SIDE-1);val b1=min(b+1,SIDE-1)
                // Do not invent a fill if the chart did not represent this hole.
                if(mask.get(b*SIDE+a).toInt()!=0&&mask.get(b*SIDE+a1).toInt()!=0&&
                   mask.get(b1*SIDE+a).toInt()!=0&&mask.get(b1*SIDE+a1).toInt()!=0)continue
                val c=interpolate(chart[b*SIDE+a],chart[b*SIDE+a1],chart[b1*SIDE+a],chart[b1*SIDE+a1],cx-a,cy-b)
                if((c and 0xffffff)==0)continue
                pixels[i]=c
                if(holes[i])nativeFilled++ else foregroundFilled++
            }
        }
        return PoleFill(nativeFilled,foregroundFilled)
    }

    // Some floors contain a repeated texture that a free-form fill can
    // rescale. Learn one translation from the measured rim. Require new
    // samples to corroborate both directions and a second repetition.
    private fun guideTexture(rgb:ByteBuffer,gap:BooleanArray,chart:IntArray,report:JSONObject){
        val n=SIDE*SIDE
        val near=BooleanArray(n)
        val rim=BooleanArray(n)
        for(i in 0 until n)if(gap[i]){
            val x=i%SIDE
            for(j in max(-20,-x)..min(20,SIDE-1-x))near[i+j]=true
        }
        for(i in 0 until n)if(near[i]){
            val y=i/SIDE
            for(j in max(-20,-y)..min(20,SIDE-1-y))rim[i+j*SIDE]=true
        }
        val points=IntArray(n)
        val luma=IntArray(n)
        var count=0
        fun sample(i:Int)=rgb.get(i).toInt() and 255
        for(i in 0 until n)if(!gap[i]){
            luma[i]=sample(i)+2*sample(i+n)+sample(i+2*n)
            if(rim[i]&&i%SIDE in 90 until SIDE-90&&i/SIDE in 90 until SIDE-90)points[count++]=i
        }
        if(count<2400)return
        val stride=max(12,count/1800).let{it+it%2}
        fun score(x:Int,y:Int,held:Boolean):Double{
            var a=0.0;var b=0.0;var aa=0.0;var bb=0.0;var ab=0.0;var k=0
            for(j in (if(held)stride/2 else 0) until count step stride){
                val i=points[j];val t=i+y*SIDE+x
                if(gap[t])continue
                val u=luma[i].toDouble();val v=luma[t].toDouble()
                a+=u;b+=v;aa+=u*u;bb+=v*v;ab+=u*v;k++
            }
            if(k*stride<count*.55)return -1.0
            val va=aa-a*a/k;val vb=bb-b*b/k
            if(min(va,vb)<k*1024.0)return -1.0
            return (ab-a*b/k)/sqrt(va*vb)
        }
        var dx=0;var dy=0;var best=.45
        for(x in 0..44)for(y in -44..44){
            if(x*x+y*y !in 196..1936)continue
            val c=score(x,y,false)
            if(c>best){best=c;dx=x;dy=y}
        }
        if(dx==0&&dy==0)return
        for(sign in intArrayOf(-1,1)){
            if(score(sign*dx,sign*dy,true)<.42||score(sign*2*dx,sign*2*dy,true)<.36)return
        }
        // Reject smooth gradients with no distinct repeat peak.
        if(max(score(dx/2,dy/2,true),score(-dx/2,-dy/2,true))>best-.025)return
        fun refine(x:Int,y:Int):Double{
            val left=score(dx-x,dy-y,false);val right=score(dx+x,dy+y,false)
            return ((right-left)*.5/max(.001,2*best-left-right)).coerceIn(-.5,.5)
        }
        val u=dx+refine(1,0);val v=dy+refine(0,1)
        var guided=0
        for(i in 0 until n)if(gap[i]){
            val x=i%SIDE;val y=i/SIDE
            for(j in 1..12){
                val k=if(j%2==1)-(j+1)/2 else j/2
                val a=x+(k*u).roundToInt();val b=y+(k*v).roundToInt()
                if(a !in 0 until SIDE||b !in 0 until SIDE)continue
                val t=b*SIDE+a
                if(gap[t])continue
                // Do not borrow unrelated objects or a different surface.
                val ai=chart[i]
                fun channel(band:Int,shift:Int)=(78*sample(t+band*n)+22*((ai ushr shift) and 255)+50)/100
                val brightness=((ai ushr 16) and 255)+2*((ai ushr 8) and 255)+(ai and 255)
                if(abs(luma[t]-brightness)>240)continue
                chart[i]=0xff000000.toInt() or (channel(0,16) shl 16) or (channel(1,8) shl 8) or channel(2,0)
                guided++;break
            }
        }
        report.put("textureStepX",u).put("textureStepY",v).put("textureGuidedChartSamples",guided)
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


