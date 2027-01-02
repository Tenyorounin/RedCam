package ca.pwalker.ultratone

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import androidx.exifinterface.media.ExifInterface
import java.io.File
import org.json.JSONObject
import kotlin.math.*

object SphereStitcher {
    // Google Pixel Photo Sphere exports a complete 8704 x 4352 chart.
    internal const val PHOTO_SPHERE_WIDTH=8704
    internal const val PHOTO_SPHERE_HEIGHT=PHOTO_SPHERE_WIDTH/2
    internal fun renderWidth(horizontalPanorama:Boolean,fastPreview:Boolean)=when{
        fastPreview -> 2048
        horizontalPanorama -> 4096 // registration crop only; native sets final angular scale
        else -> PHOTO_SPHERE_WIDTH
    }
    data class Options(val fastPreview:Boolean=false,val diagnostics:Boolean=true,
        val aiGapCleanup:Boolean=true,val boundedOpenCvSolve:Boolean=true,
        val groupedOpenCv:Boolean=true,val jointSurfaceOpenCv:Boolean=true,
        val aiSurfaceOpenCv:Boolean=true)
    private enum class Dataset(val metadata:String,val nativeAxis:Int){
        SPHERE("photo_sphere",0),HORIZONTAL("horizontal_panorama",0),
        VERTICAL("vertical_panorama",1),IMPORTED("imported_panorama",2);
        val isPanorama get()=this!=SPHERE
    }
    private fun dataset(dir:File):Dataset {
        val mode=runCatching{JSONObject(File(dir,"capture.json").readText()).optString("mode")}.getOrDefault("")
        return Dataset.values().firstOrNull{it.metadata==mode}?:Dataset.SPHERE
    }
    internal fun isPanoramaDataset(dir:File)=dataset(dir).isPanorama
    data class Outcome(val partial:Boolean=false,val used:Int=0,val total:Int=0)
    fun stitch(dir:File,out:File,options:Options=Options(),context:android.content.Context?=null,progress:(String)->Unit):Outcome {
        val files=dir.listFiles()?.filter{it.extension in setOf("jpg","png")&&it.name.startsWith("frame-")}
            ?.sortedBy{it.nameWithoutExtension.substringAfterLast('-').toIntOrNull() ?: 0} ?: error("No frames")
        require(files.isNotEmpty())
        val mode=dataset(dir)
        if(mode==Dataset.IMPORTED)require(files.size in 2..5){"Select 2 to 5 photos"}
        val width=renderWidth(mode.isPanorama,options.fastPreview)
        try {
            return stitchOpenCv(files,dir,out,width,width/2,options,context,mode,progress)
        } catch(e:Exception) {
            if(mode.isPanorama||e is java.util.concurrent.CancellationException)throw e
            return recoverSphere(files,dir,out,width,options,context,e,progress)
        } catch(e:OutOfMemoryError) {
            if(mode.isPanorama)throw e
            return recoverSphere(files,dir,out,width,options,context,e,progress)
        } finally {
            if(!options.diagnostics)File(dir,"sphere-diagnostics").deleteRecursively()
        }
    }

    // Every pose is independent: one damaged JSON or unknown focal length
    // does not invalidate the rest of a capture. Never invent a camera pose.
    private fun recoveryPoses(files:List<File>):FloatArray {
        val result=FloatArray(files.size*10)
        for(i in files.indices){
            val json=runCatching{JSONObject(File(files[i].parentFile,files[i].nameWithoutExtension+".json").readText())}.getOrNull() ?: continue
            if(json.optInt("displayRotation",-1)!=0||json.optLong("sensorTimestampNs",0L)<=0L)continue
            val r=json.optJSONArray("rotationMatrix") ?: continue
            if(r.length()!=9)continue
            val values=FloatArray(9){r.optDouble(it,Double.NaN).toFloat()}
            if(values.any{!it.isFinite()||abs(it)>1.01f})continue
            val sensor=max(json.optDouble("sensorWidthMm",0.0),json.optDouble("sensorHeightMm",0.0))
            val focal=runCatching{ExifInterface(files[i].path).getAttributeDouble(ExifInterface.TAG_FOCAL_LENGTH,0.0)}.getOrDefault(0.0)
            val ratio=focal/sensor
            if(!ratio.isFinite()||ratio !in .35..2.0)continue
            values.copyInto(result,i*10)
            result[i*10+9]=ratio.toFloat()
        }
        return result
    }

    private fun recoverSphere(files:List<File>,dir:File,out:File,width:Int,options:Options,
                              context:android.content.Context?,failure:Throwable,progress:(String)->Unit):Outcome {
        val diagnostics=File(dir,"sphere-diagnostics").apply{mkdirs()}
        val reportFile=File(diagnostics,"report.json")
        val report=runCatching{JSONObject(reportFile.readText())}.getOrDefault(JSONObject())
        report.put("fullStitchError",failure.message?:failure.javaClass.simpleName)
        val baseline=File(diagnostics,"ai-baseline.png")
        val coverage=File(diagnostics,"ai-coverage-full.png")
        val safeMask=File(diagnostics,"ai-recovery-mask.png")
        // Never reuse stale AI inputs from a failed full compositor.
        listOf(baseline,coverage,safeMask,File(diagnostics,"ai-scene-repair-full.png"),
            File(diagnostics,"nadir-repair-mask.png"),File(diagnostics,"recovery.json")).forEach{it.delete()}
        val temp=File.createTempFile("sphere-recovery-",".jpg",out.parentFile)
        var aiCandidate:File?=null
        try {
            progress("Photo Sphere: full stitch failed; recovering captured images")
            val ai=options.aiGapCleanup&&context!=null
            SphereNative.recoverSphere(files.map{it.absolutePath}.toTypedArray(),width,temp.absolutePath,
                diagnostics.absolutePath,recoveryPoses(files),ai,SphereNative.StageReporter{progress(it)})
            val recovery=JSONObject(File(diagnostics,"recovery.json").readText())
            val used=recovery.getJSONArray("included").length()
            check(used>0){"No recoverable photographs"}
            fun validate(file:File){
                val bounds=BitmapFactory.Options().apply{inJustDecodeBounds=true}
                BitmapFactory.decodeFile(file.absolutePath,bounds)
                check(file.length()>0&&bounds.outWidth==width&&bounds.outHeight==width/2){"Invalid recovery JPEG"}
            }
            validate(temp)
            writeSphereMetadata(temp,width,width/2,used)
            android.system.Os.rename(temp.absolutePath,out.absolutePath)
            report.put("status","partial_saved").put("recovery",recovery).put("requireAllFrames",false)
            val aiReport=JSONObject().put("status","not_run")
            report.put("recoveryAi",aiReport)
            if(ai&&context!=null&&baseline.isFile&&coverage.isFile&&safeMask.isFile){
                try {
                    progress("Local AI: repairing small isolated gaps")
                    val candidate=File.createTempFile("sphere-recovery-ai-",".jpg",out.parentFile)
                    aiCandidate=candidate
                    if(SphereInpainting.repair(context,baseline,coverage,safeMask,null,candidate,aiReport,progress,recoveryOnly=true)){
                        validate(candidate)
                        writeSphereMetadata(candidate,width,width/2,used)
                        android.system.Os.rename(candidate.absolutePath,out.absolutePath)
                        aiReport.put("status","applied")
                    }
                }catch(e:Exception){aiReport.put("status","fallback_original").put("error",e.message?:e.javaClass.simpleName)}
                 catch(e:OutOfMemoryError){aiReport.put("status","fallback_original").put("error","Insufficient memory for local AI")}
            }else aiReport.put("status","no_safe_repair_mask_or_disabled")
            // Diagnostics must never prevent publishing the verified recovery.
            if(options.diagnostics)runCatching{out.copyTo(File(diagnostics,"result.jpg"),overwrite=true)}
            progress("Recovered Photo Sphere: "+used+"/"+files.size+" source frames")
            return Outcome(true,used,files.size)
        } catch(e:Exception){
            report.put("status","recovery_failed").put("recoveryError",e.message?:e.javaClass.simpleName)
            throw IllegalStateException("Photo Sphere recovery failed: "+(e.message?:e.javaClass.simpleName),e)
        }finally{
            temp.delete();aiCandidate?.delete();baseline.delete();coverage.delete();safeMask.delete()
            if(options.diagnostics)runCatching{reportFile.writeText(report.toString(2))}
        }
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
    private fun recordedPanoramaGravity(files:List<File>):FloatArray {
        val data=FloatArray(files.size*3)
        for(i in files.indices){
            val pose=runCatching{JSONObject(File(files[i].parentFile,files[i].nameWithoutExtension+".json").readText())}.getOrNull() ?: continue
            if(pose.optLong("sensorTimestampNs",0L)<=0L)continue
            val matrix=pose.optJSONArray("rotationMatrix") ?: continue
            if(matrix.length()!=9)continue
            val gravity=PanoramaGravity.imageDown(FloatArray(3){matrix.optDouble(6+it,Double.NaN).toFloat()},pose.optInt("displayRotation",-1)) ?: continue
            gravity.copyInto(data,i*3)
        }
        return data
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
                val lower=files.indices.filter{targetIds[it] in 0..18}
                for((count,i) in lower.withIndex()){
                    progress("AI: analysing foreground and ground surfaces ${count+1}/${lower.size}")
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
    private fun stitchOpenCv(files:List<File>,dir:File,out:File,width:Int,height:Int,options:Options,context:android.content.Context?,mode:Dataset,progress:(String)->Unit):Outcome {
        val horizontalPanorama=mode.isPanorama
        val diagnostics=File(dir,"sphere-diagnostics").apply{deleteRecursively();mkdirs()}
        val nativeReport=File(diagnostics,"opencv-native.json")
        nativeReport.delete()
        val featureReport=File(diagnostics,"opencv-features.json")
        featureReport.delete()
        val firstAttemptReport=File(diagnostics,"opencv-features-attempt1.json")
        firstAttemptReport.delete()
        val report=JSONObject().put("engine","OpenCV-REW").put("customCorrectionsEnabled",true)
            .put("frames",files.size).put("outputWidth",width).put("outputHeight",height).put("requireAllFrames",true)
        report.put("captureMode",mode.metadata)
        val started=android.os.SystemClock.elapsedRealtime()
        try{
            require(files.size>=2){"OpenCV needs at least two frames"}
            val expectedMask=if(mode==Dataset.IMPORTED)ByteArray(0)
            else if(horizontalPanorama){
                val ids=files.map{it.nameWithoutExtension.substringAfterLast('-').toInt()}
                require(ids.all{it in 0..14}){"Invalid panorama target index"}
                ByteArray(ids.size*ids.size){k->val d=abs(ids[k/ids.size]-ids[k%ids.size]);if(d in 1..2||(mode==Dataset.HORIZONTAL&&d in 13..14))1.toByte() else 0.toByte()}
            }else targetMatchingMask(files)
            val mask=ByteArray(0) // All possible pairs are considered from the first pass.
            val targetLabels=if(horizontalPanorama)IntArray(0) else completeTargetIds(files)
            val measuredDirections=if(targetLabels.isNotEmpty())recordedDirections(files) else FloatArray(0)
            val panoramaGravity=if(horizontalPanorama&&mode!=Dataset.IMPORTED)recordedPanoramaGravity(files) else FloatArray(0)
            val groundCalibration=if(horizontalPanorama)FloatArray(0) else
                recordedGroundCalibration(files).takeIf{it.isNotEmpty()}?:recoveryPoses(files)
            report.put("postSolveLocalRefinementRequested",false).put("groundLineAlignmentRequested",true)
                .put("groundCalibrationAvailable",groundCalibration.isNotEmpty()).put("recordedDirectionsAvailable",measuredDirections.isNotEmpty())
            val grouped=options.groupedOpenCv&&!horizontalPanorama
            val jointSurface=options.jointSurfaceOpenCv&&!horizontalPanorama
            val visualRequested=options.aiGapCleanup&&!horizontalPanorama
            val groupTargets=if(grouped)targetLabels else IntArray(0)
            report.put("groupedRequested",grouped)
                .put("groupedEligible",groupTargets.isNotEmpty())
                .put("groupedReason",if(groupTargets.isNotEmpty())"complete 28-target layout" else if(horizontalPanorama)"panorama without sphere target priors" else if(!options.groupedOpenCv)"disabled in DEV" else "unrecognized or incomplete target layout")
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
            report.put("jointSurfaceRequested",jointSurface).put("surfaceAiRequested",jointSurface&&options.aiSurfaceOpenCv)
            val depthMaps=if(jointSurface&&options.aiSurfaceOpenCv)
                sphereSurfaceDepth(files,targetLabels,context,progress,report) else FloatArray(0)
            // Always attempt learned correction for Photo Sphere, including ZIP reprocessing.
            // No preference or developer toggle may disable an installed model.
            val udisRequested=!horizontalPanorama
            val udis=if(udisRequested&&context!=null){
                // Verify and unpack the APK asset on this background worker, never in the viewfinder.
                try{UdisModelStore.ensureBundled(context)}catch(e:Exception){report.put("udisBundleError",e.message?:e.javaClass.simpleName)}
                catch(e:OutOfMemoryError){report.put("udisBundleError","Insufficient memory")}
                if(UdisModelStore.ready(context)){
                    try{UdisModel(context)}catch(e:Exception){report.put("udisModelError",e.message?:e.javaClass.simpleName);null}
                    catch(e:OutOfMemoryError){report.put("udisModelError","Insufficient memory");null}
                }else null
            }else null
            if(udisRequested&&udis==null&&!report.has("udisModelError"))
                report.put("udisModelError","No verified UDIS++ model installed")
            report.put("udisRequested",udisRequested).put("udisModelReady",udis!=null).put("udisVariant",udis?.variant?.label?:"none")
            try {
            SphereNative.stitchPanorama(files.map{it.absolutePath}.toTypedArray(),width,out.absolutePath,nativeReport.absolutePath,mask,expectedMask,targetLabels,grouped,measuredDirections,groundCalibration,maxIterations,subjectModel,jointSurface,depthMaps,visualRequested&&context!=null,horizontalPanorama,mode.nativeAxis,panoramaGravity,udis?.let { model -> SphereNative.UdisPredictor { a,b -> try{ model.predict(a,b) }catch(e:Exception){FloatArray(0)}catch(e:OutOfMemoryError){FloatArray(0)} } },SphereNative.StageReporter{message->progress(message)})
            } finally { udis?.close() }
            val native=JSONObject(nativeReport.readText())
            val used=native.getJSONArray("included")
            check(used.length()>0&&(!horizontalPanorama||used.length()==files.size)){"OpenCV did not produce usable camera geometry"}
            val assembly=native.optJSONObject("assembly")
            val assembled=assembly?.optBoolean("active",false)==true
            var remainingHoles=assembly?.optInt("missingPixels",0)?:0
            val safeHoleMask=File(diagnostics,"ai-recovery-mask.png")
            report.put("aiVisualCleanupRequested",visualRequested)
            val baseline=File(diagnostics,"ai-baseline.png")
            val coverage=File(diagnostics,"ai-coverage-full.png")
            val sceneRepair=File(diagnostics,"ai-scene-repair-full.png")
            val nadirRepair=File(diagnostics,"nadir-repair-mask.png")
            if(visualRequested&&context!=null){
                val aiReport=JSONObject().put("model","MI-GAN").put("status","not_run")
                report.put("aiVisualCleanup",aiReport)
                var candidate:File?=null
                try {
                    if(baseline.isFile&&coverage.isFile){
                        progress("Local AI: inspecting gaps after REW")
                        if(options.diagnostics){
                            val before=File(diagnostics,"result-before-ai.jpg")
                            out.copyTo(before,overwrite=true)
                            writeSphereMetadata(before,width,height,used.length())
                        }
                        // Capture diagnostics are on app-external storage, but
                        // the output lives in internal cache. renameTo across
                        // these mounts failed after otherwise successful AI.
                        // Generate the candidate beside the real JPEG instead.
                        val temp=File.createTempFile("sphere-ai-",".jpg",out.parentFile)
                        candidate=temp
                        aiReport.put("installationMethod","verified_same_directory_atomic_rename")
                        if(SphereInpainting.repair(context,baseline,coverage,sceneRepair,nadirRepair,temp,aiReport,progress,
                            boundedHoleMask=if(assembled)safeHoleMask else null)){
                            val bounds=BitmapFactory.Options().apply{inJustDecodeBounds=true}
                            BitmapFactory.decodeFile(temp.absolutePath,bounds)
                            check(bounds.outWidth==width&&bounds.outHeight==height){"AI candidate has unexpected dimensions"}
                            val expectedBytes=temp.length()
                            check(expectedBytes>0){"AI candidate is empty"}
                            aiReport.put("candidateBytes",expectedBytes)
                            // POSIX replacement is atomic on the same mount.
                            // A failed generation/rename leaves the valid original.
                            android.system.Os.rename(temp.absolutePath,out.absolutePath)
                            remainingHoles=aiReport.optInt("remainingNativeHoles",remainingHoles).coerceAtLeast(0)
                            aiReport.put("installedBytes",out.length())
                                .put("installedSynthesizedPixels",aiReport.optInt("synthesizedPixels"))
                                .put("status","applied")
                        }
                    }else aiReport.put("status","no_full_resolution_holes_or_input_unavailable")
                }catch(e:Exception){
                    aiReport.put("status","fallback_original").put("installedSynthesizedPixels",0)
                        .put("error",e.message?:e.javaClass.simpleName)
                }catch(e:OutOfMemoryError){
                    aiReport.put("status","fallback_original").put("installedSynthesizedPixels",0)
                        .put("error","Insufficient memory for local AI")
                }finally{baseline.delete();coverage.delete();sceneRepair.delete();safeHoleMask.delete();candidate?.delete()}
            }
            if(horizontalPanorama){
                writeGalleryExif(out)
                val bounds=BitmapFactory.Options().apply{inJustDecodeBounds=true}
                BitmapFactory.decodeFile(out.absolutePath,bounds)
                check(bounds.outHeight>0&&bounds.outWidth>0&&when(mode){
                    Dataset.VERTICAL->bounds.outHeight>bounds.outWidth
                    Dataset.HORIZONTAL->bounds.outWidth>bounds.outHeight
                    else->true
                }){"Invalid panorama crop"}
                report.put("outputWidth",bounds.outWidth).put("outputHeight",bounds.outHeight)
            }else {
                val bounds=BitmapFactory.Options().apply{inJustDecodeBounds=true}
                BitmapFactory.decodeFile(out.absolutePath,bounds)
                check(bounds.outWidth==width&&bounds.outHeight==height){"Invalid Photo Sphere output dimensions"}
                writeSphereMetadata(out,width,height,used.length())
            }
            if(options.diagnostics)out.copyTo(File(diagnostics,"result.jpg"),overwrite=true)
            val partial=!horizontalPanorama&&(used.length()!=files.size||remainingHoles>0)
            report.put("status",if(partial)"partial_saved" else "success").put("renderer","primary")
                .put("remainingNativeHoles",remainingHoles)
            progress("REW used ${used.length()}/${files.size} frames")
            return Outcome(partial,used.length(),files.size)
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
            val resolution=runCatching{JSONObject(File(diagnostics,"sphere-resolution.json").readText())}.getOrNull()
            if(resolution!=null)report.put("resolution",resolution)
            val featureData=runCatching{JSONObject(featureReport.readText())}.getOrNull()
            if(featureData!=null)report.put("featureMatching",featureData)
            val frameFeatures=featureData?.optJSONArray("frames")
            val captureGraph=native?.optJSONObject("captureGraph")
            val graphAccepted=captureGraph?.optBoolean("accepted",false)==true
            val assembly=native?.optJSONObject("assembly")
            val assembled=assembly?.optBoolean("active",false)==true
            val priorities=assembly?.optJSONArray("priorities")
            val poseOnly=if(assembled&&priorities!=null)files.indices.filter{priorities.optInt(it)==1}.toSet() else emptySet<Int>()
            report.put("connectedFrames",if(assembled)files.indices.count{priorities?.optInt(it)==2} else if(graphAccepted)captureGraph!!.optInt("initialVisualComponent",selected.size) else selected.size)
            report.put("renderedFrames",selected.size)
            if(assembled)report.put("poseOnlyFiles",org.json.JSONArray(files.indices.filter{it in poseOnly}.map{files[it].name}))
            report.put("disconnectedFiles",org.json.JSONArray(files.indices.filter{it !in selected}.map{files[it].name}))
            report.put("perFrame",org.json.JSONArray(files.indices.map{i->
                val feature=frameFeatures?.optJSONObject(i)
                val insufficient=feature?.optBoolean("insufficientFeatures",false)==true
                JSONObject().put("file",files[i].name)
                    .put("status",if(assembled&&i in poseOnly)"included by recorded pose (unverified)"
                        else if(assembled&&i in selected)"included by verified visual constraints"
                        else if(insufficient)"insufficient features for OpenCV matching" else if(used==null)"not solved" else if(i in selected)"included in OpenCV component" else "excluded by OpenCV")
                    .apply{if(feature!=null){put("keypoints",feature.optInt("keypoints"));put("descriptors",feature.optInt("descriptors"))}}
            }))
            report.put("elapsedMs",android.os.SystemClock.elapsedRealtime()-started)
            android.util.Log.i("UltraToneSphere",report.toString())
            if(options.diagnostics)File(diagnostics,"report.json").writeText(report.toString(2))
            else if(horizontalPanorama)diagnostics.deleteRecursively()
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
    internal fun writeSphereMetadata(out:File,width:Int,height:Int,count:Int,view:Map<String,Double> = emptyMap()){
        writeGalleryExif(out)
        val pitch=view["InitialViewPitchDegrees"]?:0.0
        val roll=view["InitialViewRollDegrees"]?:0.0
        val fov=view["InitialHorizontalFOVDegrees"]?.takeIf{it in 1.0..179.0}?:75.0
        fun numeric(value:Double)=if(value==value.toInt().toDouble())value.toInt().toString() else value.toString()
        val extra=listOf("PoseHeadingDegrees","PosePitchDegrees","PoseRollDegrees","InitialViewHeadingDegrees")
            .mapNotNull{key->view[key]?.takeIf{it.isFinite()&&abs(it)<=360.0}?.let{" GPano:"+key+"=\""+numeric(it)+"\""}}.joinToString("")
        val xmp="""<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description rdf:about="" GPano:CaptureSoftware="UltraTone" GPano:StitchingSoftware="UltraTone" GPano:SourcePhotosCount="$count" GPano:InitialViewPitchDegrees="${numeric(pitch)}" GPano:InitialViewRollDegrees="${numeric(roll)}" GPano:InitialHorizontalFOVDegrees="${numeric(fov)}"$extra xmlns:GPano="http://ns.google.com/photos/1.0/panorama/" GPano:ProjectionType="equirectangular" GPano:UsePanoramaViewer="True" GPano:FullPanoWidthPixels="$width" GPano:FullPanoHeightPixels="$height" GPano:CroppedAreaImageWidthPixels="$width" GPano:CroppedAreaImageHeightPixels="$height" GPano:CroppedAreaLeftPixels="0" GPano:CroppedAreaTopPixels="0"/></rdf:RDF></x:xmpmeta>"""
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
