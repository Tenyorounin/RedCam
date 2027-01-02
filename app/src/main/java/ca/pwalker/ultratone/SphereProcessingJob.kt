package ca.pwalker.ultratone

import android.content.Context
import android.net.Uri
import android.os.Handler
import android.os.Looper
import java.io.File
import org.json.JSONObject

/**
 * One application-scoped stitch at a time. The existing photo processing service
 * owns the CPU lease and serial executor. Only the latest camera screen observes
 * progress; captured files, native processing and publication do not belong to it.
 * All snapshot and listener mutations are serialized on the main looper.
 */
internal object SphereProcessingJob {
    data class Result(val message:String,val uri:Uri?)
    data class Snapshot(
        val id:Long,val mode:ReferenceRenderer.Mode,val returnMode:ReferenceRenderer.Mode,
        val stage:String="Preparing photos",val result:Result?=null
    )
    private val main=Handler(Looper.getMainLooper())
    private var sequence=0L
    private val mailbox=StitchJobMailbox<Snapshot>({it.id},{it.result!=null})
    val current:Snapshot? get()=mailbox.current

    // The worker and its sticky snapshot outlive the screen. A rendering
    // exception in an Activity callback must not interrupt the native job or
    // erase an unacknowledged result.
    private fun deliverUi(action:()->Unit){
        try{action()}catch(e:RuntimeException){
            android.util.Log.e("UltraToneSphere","Stitch UI callback failed; retaining job snapshot",e)
        }
    }

    fun attach(observer:(Snapshot)->Unit){
        check(Looper.myLooper()==Looper.getMainLooper())
        current?.let{
            android.util.Log.i("UltraToneSphere","Attached to stitch ${it.id}, completed=${it.result!=null}")
        }
        deliverUi{mailbox.attach(observer)}
    }
    fun detach(observer:(Snapshot)->Unit){
        check(Looper.myLooper()==Looper.getMainLooper())
        if(mailbox.detach(observer)){
            current?.let{android.util.Log.i("UltraToneSphere","Detached from stitch ${it.id}; worker continues")}
        }
    }
    fun acknowledge(id:Long,observer:(Snapshot)->Unit){
        check(Looper.myLooper()==Looper.getMainLooper())
        mailbox.acknowledge(id,observer)
    }

    fun capture(context:Context,work:File,panorama:Boolean,returnMode:ReferenceRenderer.Mode){
        val mode=if(panorama)ReferenceRenderer.Mode.LANDSCAPE else ReferenceRenderer.Mode.SPHERE
        start(context,mode,returnMode,"Preparing capture dataset"){worker->worker.capture(work,panorama)}
    }
    fun importPanorama(context:Context,uris:List<Uri>,returnMode:ReferenceRenderer.Mode){
        val selected=uris.distinct()
        require(selected.size in 2..5)
        start(context,ReferenceRenderer.Mode.LANDSCAPE,returnMode,"Preparing photos"){worker->worker.importPanorama(selected)}
    }
    fun repairSphere(context:Context,request:SphereRepairImport.Request,returnMode:ReferenceRenderer.Mode){
        require(request.photos.isNotEmpty()&&request.photos.size<=12)
        start(context,ReferenceRenderer.Mode.SPHERE,returnMode,"Preparing Photo Sphere repair"){worker->worker.repairSphere(request)}
    }
    fun reprocess(context:Context,uri:Uri,returnMode:ReferenceRenderer.Mode){
        start(context,ReferenceRenderer.Mode.SPHERE,returnMode,"Reading dataset"){worker->worker.reprocess(uri)}
    }
    private fun start(context:Context,mode:ReferenceRenderer.Mode,returnMode:ReferenceRenderer.Mode,
                      initialStage:String,operation:(SphereProcessingWorker)->Result){
        check(Looper.myLooper()==Looper.getMainLooper())
        check(current==null){"A stitch is already active"}
        val id=++sequence
        mailbox.begin(Snapshot(id,mode,returnMode,initialStage))
        android.util.Log.i("UltraToneSphere","Started stitch $id in $mode")
        val app=context.applicationContext
        // Acquire before queuing, while the camera Activity is visible. If Android
        // declines the foreground service, still finish the requested work in app.
        val leased=PhotoProcessingService.begin(app)
        if(!leased)android.util.Log.w("UltraToneSphere","Background processing unavailable; continuing in app")
        fun finish(result:Result){
            main.post {
                current?.takeIf{it.id==id}?.let{
                    val completed=it.copy(result=result)
                    android.util.Log.i("UltraToneSphere","Finished stitch $id: ${result.message}")
                    deliverUi{mailbox.publish(completed)}
                }
            }
        }
        try {
            PhotoProcessingService.executor.execute {
                try{
                    val worker=SphereProcessingWorker(app){message->
                        main.post {
                            current?.takeIf{it.id==id && it.result==null}?.let{
                                val updated=it.copy(stage=message)
                                deliverUi{mailbox.publish(updated)}
                            }
                        }
                    }
                    finish(operation(worker))
                }catch(e:Exception){
                    android.util.Log.e("UltraToneSphere","Stitch processing failed",e)
                    finish(Result("Processing failed: "+(e.message?:e.javaClass.simpleName),null))
                }catch(e:OutOfMemoryError){
                    android.util.Log.e("UltraToneSphere","Insufficient memory for stitch",e)
                    finish(Result("Not enough memory to finish stitching; source photos retained",null))
                }finally{
                    if(leased)PhotoProcessingService.complete()
                }
            }
        }catch(e:RuntimeException){
            if(leased)PhotoProcessingService.complete()
            finish(Result("Could not start stitching: "+(e.message?:e.javaClass.simpleName),null))
        }
    }
}

private class SphereProcessingWorker(private val context:Context, private val stage:(String)->Unit){
    private val options=SphereStitcher.Options(udisExperimental=UdisModelStore.enabled(context))
    private val prefs=context.getSharedPreferences("SphereCaptureActivity",Context.MODE_PRIVATE)
    private val cacheDir get()=context.cacheDir
    private val filesDir get()=context.filesDir
    private val contentResolver get()=context.contentResolver
    private val documentTree=prefs.getString("sphereDocumentTree",null)?.let{Uri.parse(it)}
    private data class PublishedSphere(val uri:Uri,val location:String,val name:String,val isPublic:Boolean)

    fun reprocess(uri:Uri):SphereProcessingJob.Result {
        val work=File(cacheDir,"sphere-import-"+System.currentTimeMillis()).apply{mkdirs()}
        var retained=false
        var saved:PublishedSphere?=null
        var partial=false
        var failure:String?=null
        var panorama=false
        var message="Reprocess failed"
        try {
            var bytes=0L;var entries=0
            java.util.zip.ZipInputStream(contentResolver.openInputStream(uri) ?: error("Cannot open ZIP")).use { zip ->
                while(true){
                    val entry=zip.nextEntry ?: break
                    require(++entries<=100) {"Too many ZIP entries"}
                    if(!entry.isDirectory && (entry.name=="capture.json" || entry.name.matches(Regex("frame-[0-9]+\\.(jpg|png|json)")))){
                        File(work,entry.name).outputStream().use { out ->
                            val buffer=ByteArray(65536)
                            while(true){val n=zip.read(buffer);if(n<0)break;bytes+=n;require(bytes<=600_000_000L){"Dataset too large"};out.write(buffer,0,n)}
                        }
                    }
                    zip.closeEntry()
                }
            }
            require(work.listFiles()?.any{it.extension in setOf("jpg","png")}==true){"Missing source frames or poses"}
            panorama=SphereStitcher.isPanoramaDataset(work)
            val output=File(work,"result.tmp")
            partial=SphereStitcher.stitch(work,output,options,context){msg->stage(msg)}.partial
            saved=publishSphere(output,"UltraTone-"+(if(panorama)"panorama-" else "")+"REW-reprocessed-"+System.currentTimeMillis()+".jpg",work,panorama)
            retained=true
        }catch(e:Exception){failure=e.message?:e.javaClass.simpleName}
        finally{
            runCatching{exportSphereDiagnostics(work)}.onFailure{android.util.Log.e("UltraToneSphere","Diagnostics export failed",it)}
            if(retained||!File(work,"result.tmp").isFile)work.deleteRecursively()
            val result=saved
            message=when{
                failure!=null -> "Reprocess failed: $failure"
                result?.isPublic==true -> (if(panorama)"Panorama" else if(partial)"Partial Photo Sphere" else "Photo Sphere")+" saved"+(if(result.location.startsWith("Saved to Download"))" to Downloads" else "")
                else -> "Gallery save failed; recovery copy retained"
            }
        }
        return SphereProcessingJob.Result(message,saved?.uri)
    }

    /** Copy JPEGs intact (including EXIF orientation). Android decodes other
     * still formats to full-resolution lossless PNGs, with upright pixels.
     * The original gallery items are never modified or deleted. */
    private fun importFrame(uri:Uri,work:File,index:Int) {
        val source=File(work,"input-$index.source")
        var copied=0L
        val maxBytes=600_000_000L
        contentResolver.openInputStream(uri)?.use{input->
            source.outputStream().use{out->
                val buffer=ByteArray(65536)
                while(true){
                    val count=input.read(buffer)
                    if(count<0)break
                    copied+=count
                    require(copied<=maxBytes){"Photo is too large to import"}
                    out.write(buffer,0,count)
                }
            }
        }?:error("Cannot open selected photo ${index+1}")
        require(copied>0){"Selected photo ${index+1} is empty"}
        val jpeg=source.inputStream().use{it.read()==0xff&&it.read()==0xd8&&it.read()==0xff}
        if(jpeg){
            val bounds=android.graphics.BitmapFactory.Options().apply{inJustDecodeBounds=true}
            android.graphics.BitmapFactory.decodeFile(source.absolutePath,bounds)
            require(bounds.outWidth>0&&bounds.outHeight>0){"Cannot read selected JPEG ${index+1}"}
            check(source.renameTo(File(work,"frame-$index.jpg"))){"Cannot prepare selected JPEG"}
            return
        }
        val bitmap=if(android.os.Build.VERSION.SDK_INT>=28){
            android.graphics.ImageDecoder.decodeBitmap(android.graphics.ImageDecoder.createSource(source)){decoder,info,_->
                require(info.size.width.toLong()*info.size.height<=100_000_000L){"Photo is too large to decode"}
                decoder.allocator=android.graphics.ImageDecoder.ALLOCATOR_SOFTWARE
                decoder.setTargetColorSpace(android.graphics.ColorSpace.get(android.graphics.ColorSpace.Named.SRGB))
            }
        }else{
            // API 26/27: BitmapFactory does not apply EXIF rotation by itself.
            val bounds=android.graphics.BitmapFactory.Options().apply{inJustDecodeBounds=true}
            android.graphics.BitmapFactory.decodeFile(source.absolutePath,bounds)
            require(bounds.outWidth>0&&bounds.outHeight>0&&bounds.outWidth.toLong()*bounds.outHeight<=100_000_000L){"Cannot decode selected photo"}
            val raw=android.graphics.BitmapFactory.decodeFile(source.absolutePath)?:error("Cannot decode selected photo")
            val exif=runCatching{androidx.exifinterface.media.ExifInterface(source.absolutePath)}.getOrNull()
            val matrix=android.graphics.Matrix()
            if(exif?.isFlipped==true)matrix.postScale(-1f,1f)
            matrix.postRotate((exif?.rotationDegrees?:0).toFloat())
            android.graphics.Bitmap.createBitmap(raw,0,0,raw.width,raw.height,matrix,true).also{if(it!==raw)raw.recycle()}
        }
        try{
            val frame=File(work,"frame-$index.png")
            frame.outputStream().use{check(bitmap.compress(android.graphics.Bitmap.CompressFormat.PNG,100,it)){"Cannot prepare selected photo"}}
        }finally{bitmap.recycle();source.delete()}
    }

    fun importPanorama(uris:List<Uri>):SphereProcessingJob.Result {
        val work=File(cacheDir,"panorama-import-"+java.util.UUID.randomUUID()).apply{check(mkdirs())}
        val output=File(work,"result.jpg")
        try {
            require(uris.size in 2..5){"Select 2 to 5 overlapping photos"}
            for((i,uri) in uris.withIndex()){
                stage("Preparing photos ${i+1}/${uris.size}")
                importFrame(uri,work,i)
            }
            File(work,"capture.json").writeText(JSONObject().put("mode","imported_panorama").put("targetCount",uris.size).toString())
            SphereStitcher.stitch(work,output,options.copy(diagnostics=false),context,stage)
            stage("Saving image")
            val saved=publishSphere(output,"UltraTone-panorama-import-"+System.currentTimeMillis()+".jpg",work,true)
            return SphereProcessingJob.Result(if(saved.isPublic){
                if(saved.location.startsWith("Saved to Download"))"Panorama saved to Downloads" else "Panorama saved"
            }else "Gallery save failed; recovery copy retained",saved.uri)
        }catch(e:Exception){
            return SphereProcessingJob.Result("Panorama failed: "+(e.message?:"Could not stitch selected photos"),null)
        }finally{
            // The selected originals are already in the user's gallery. Do
            // not export duplicate source sets; only save the final result.
            work.deleteRecursively()
        }
    }

    fun repairSphere(request:SphereRepairImport.Request):SphereProcessingJob.Result {
        val work=File(cacheDir,"sphere-repair-"+java.util.UUID.randomUUID()).apply{check(mkdirs())}
        val output=File(work,"result.jpg")
        try{
            stage("Preparing existing Photo Sphere")
            val g=SphereRepairImport.readGeometry(context,request.sphere)
            importFrame(request.sphere,work,0)
            fun frame(index:Int)=File(work,"frame-$index.jpg").takeIf{it.isFile}?:File(work,"frame-$index.png")
            val photos=request.photos.distinct().filter{it!=request.sphere}
            require(photos.size in 1..12){"Select 1 to 12 repair photos"}
            val files=ArrayList<String>()
            for((i,uri) in photos.withIndex()){
                stage("Preparing repair photos "+(i+1)+"/"+photos.size)
                importFrame(uri,work,i+1);files.add(frame(i+1).absolutePath)
            }
            SphereNative.repairSphere(frame(0).absolutePath,files.toTypedArray(),g.native(),request.marks,
                output.absolutePath,work.absolutePath,options.aiGapCleanup,SphereNative.StageReporter{stage(it)})
            val result=JSONObject(File(work,"repair.json").readText())
            val used=result.getJSONArray("included").length()
            check(used>0){"No repair photographs were registered"}
            fun validate(file:File){
                val bounds=android.graphics.BitmapFactory.Options().apply{inJustDecodeBounds=true}
                android.graphics.BitmapFactory.decodeFile(file.absolutePath,bounds)
                check(file.length()>0&&bounds.outWidth==g.width&&bounds.outHeight==g.height){"Invalid Photo Sphere repair output"}
            }
            validate(output)
            SphereStitcher.writeSphereMetadata(output,g.width,g.height,(g.sourceCount+used).coerceAtLeast(used),g.view)
            val baseline=File(work,"ai-baseline.png");val coverage=File(work,"ai-coverage-full.png");val safe=File(work,"ai-recovery-mask.png")
            if(baseline.isFile&&coverage.isFile&&safe.isFile){
                var candidate:File?=null
                try{
                    stage("Local AI: repairing small remaining gaps")
                    val temp=File.createTempFile("sphere-repair-ai-",".jpg",work)
                    candidate=temp
                    if(SphereInpainting.repair(context,baseline,coverage,safe,null,temp,JSONObject(),stage,recoveryOnly=true,jpegQuality=100)){
                        validate(temp)
                        SphereStitcher.writeSphereMetadata(temp,g.width,g.height,(g.sourceCount+used).coerceAtLeast(used),g.view)
                        android.system.Os.rename(temp.absolutePath,output.absolutePath)
                    }
                }catch(e:Exception){android.util.Log.w("UltraToneSphere","Optional repair AI unavailable",e)}
                catch(e:OutOfMemoryError){android.util.Log.w("UltraToneSphere","Optional repair AI out of memory")}
                finally{candidate?.delete()}
            }
            stage("Saving repaired Photo Sphere")
            val saved=publishSphere(output,"UltraTone-sphere-repaired-"+System.currentTimeMillis()+".jpg",null,false)
            val label="Repaired Photo Sphere saved ("+used+"/"+photos.size+" photos used)"
            return SphereProcessingJob.Result(if(saved.isPublic)label else "Gallery save failed; repaired sphere retained",saved.uri)
        }catch(e:Exception){
            return SphereProcessingJob.Result("Photo Sphere repair failed: "+(e.message?:"Could not repair the selected sphere"),null)
        }finally{work.deleteRecursively()}
    }

    fun capture(work:File,panorama:Boolean):SphereProcessingJob.Result {
        val name=if(panorama)"Panorama" else "Photo Sphere"
        var saved:PublishedSphere?=null
        var partial=false
        var error:String?=null
        var datasetError:String?=null
        try {
            val zip=File(work.parentFile,work.name+".zip")
            java.util.zip.ZipOutputStream(zip.outputStream()).use { out ->
                work.listFiles()?.sortedBy{it.name}?.forEach{f->out.putNextEntry(java.util.zip.ZipEntry(f.name));f.inputStream().use{it.copyTo(out)};out.closeEntry()}
            }
            try{saveDataset(zip)}catch(e:Exception){datasetError=e.message?:"Dataset export failed"}
            val output=File(cacheDir,work.name+".jpg")
            try {
                partial=SphereStitcher.stitch(work,output,options,context){msg->stage(msg)}.partial
                saved=publishSphere(output,"UltraTone-"+work.name+"-REW.jpg",work,panorama)
            }catch(e:Exception){error=e.message?:"Stitching failed"}
            finally{if(saved!=null)output.delete()}
            runCatching{exportSphereDiagnostics(work)}.onFailure{android.util.Log.e("UltraToneSphere","Diagnostics export failed",it)}
            if(datasetError==null)work.deleteRecursively()
        }catch(e:Exception){error=e.message?:"Export failed"}
        val result=saved
        val message=when{
            error!=null -> "$name failed: $error"
            result?.isPublic==true && datasetError==null -> (if(partial)"Partial Photo Sphere" else name)+" saved"+(if(result.location.startsWith("Saved to Download"))" to Downloads" else "")
            result?.isPublic==true -> (if(partial)"Partial Photo Sphere" else name)+" saved; source dataset retained privately"
            else -> "Gallery save failed; recovery copy retained"
        }
        return SphereProcessingJob.Result(message,result?.uri)
    }
    // A completed native stitch is not proof that Android published the JPEG.
    // Keep a byte-verified private copy before attempting public storage and
    // distinguish rendering from publishing in the exported diagnostics.
    private fun digest(input:java.io.InputStream):ByteArray {
        val digest=java.security.MessageDigest.getInstance("SHA-256")
        input.use { stream ->
            val buffer=ByteArray(65536)
            while(true){val n=stream.read(buffer);if(n<0)break;if(n>0)digest.update(buffer,0,n)}
        }
        return digest.digest()
    }
    private fun verifySphere(file:File,horizontalPanorama:Boolean=false) {
        require(file.isFile&&file.length()>0){"No rendered JPEG to publish"}
        val bounds=android.graphics.BitmapFactory.Options().apply{inJustDecodeBounds=true}
        android.graphics.BitmapFactory.decodeFile(file.absolutePath,bounds)
        if(horizontalPanorama){
            check(bounds.outHeight>0&&bounds.outWidth>0&&bounds.outMimeType=="image/jpeg"){"Invalid panorama JPEG"}
            return
        }
        check(bounds.outWidth>0&&bounds.outWidth==2*bounds.outHeight&&bounds.outMimeType=="image/jpeg"){"Invalid 2:1 panorama JPEG"}
        val xmp=androidx.exifinterface.media.ExifInterface(file.absolutePath)
            .getAttribute(androidx.exifinterface.media.ExifInterface.TAG_XMP)?:error("Photo Sphere metadata is missing")
        check(xmp.contains("GPano:ProjectionType=\"equirectangular\"")&&
            xmp.contains("GPano:FullPanoWidthPixels=\"${bounds.outWidth}\"")&&
            xmp.contains("GPano:FullPanoHeightPixels=\"${bounds.outHeight}\"")){"Photo Sphere metadata is missing or inconsistent"}
    }
    private fun writePublicationReport(work:File?,report:JSONObject){
        if(work==null)return
        val folder=File(work,"sphere-diagnostics")
        if(!folder.isDirectory)return
        runCatching {
            File(folder,"publication.json").writeText(report.toString(2))
            val file=File(folder,"report.json")
            if(file.isFile) {
                val data=JSONObject(file.readText())
                data.put("publication",report)
                file.writeText(data.toString(2))
            }
        }.onFailure{android.util.Log.w("UltraToneSphere","Publication diagnostics unavailable",it)}
    }
    private fun publishSphere(output:File,name:String,work:File?,horizontalPanorama:Boolean=false):PublishedSphere {
        val attempts=org.json.JSONArray()
        val result=JSONObject().put("renderedBytes",output.length()).put("fileName",name).put("attempts",attempts)
        try {
            verifySphere(output,horizontalPanorama)
            // Older diagnostic ZIPs lack standard EXIF dates. Add them to a
            // temporary copy and verify GPano survives before replacing it.
            val originalExif=androidx.exifinterface.media.ExifInterface(output.absolutePath)
            if(originalExif.getAttribute(androidx.exifinterface.media.ExifInterface.TAG_DATETIME_ORIGINAL).isNullOrBlank()){
                val updated=File.createTempFile("sphere-gallery-exif-",".jpg",output.parentFile)
                try {
                    output.copyTo(updated,overwrite=true)
                    SphereStitcher.writeGalleryExif(updated)
                    verifySphere(updated,horizontalPanorama)
                    check(updated.renameTo(output)){"Cannot install gallery metadata"}
                    result.put("recoveryExifAdded",true)
                    work?.let{w->val diag=File(w,"sphere-diagnostics/result.jpg");if(diag.isFile)output.copyTo(diag,overwrite=true)}
                }catch(e:Exception){
                    result.put("recoveryExifAdded",false).put("exifWarning",e.message?:e.javaClass.simpleName)
                    // Keep the valid original on any metadata-only failure.
                }finally{updated.delete()}
            }
            val variant=when {
                name.contains("-REW",ignoreCase=true)->"REW"
                name.contains("-Baseline",ignoreCase=true)->"BASELINE"
                else->"STANDARD"
            }
            androidx.exifinterface.media.ExifInterface(output.absolutePath).apply {
                setAttribute(androidx.exifinterface.media.ExifInterface.TAG_IMAGE_DESCRIPTION,
                    (if(horizontalPanorama)"UltraTone Panorama" else "UltraTone Photo Sphere")+" | Variant: "+variant+" | "+name)
                setAttribute(androidx.exifinterface.media.ExifInterface.TAG_USER_COMMENT,
                    "UltraTone-Geometry="+variant)
                saveAttributes()
            }
            val exif=androidx.exifinterface.media.ExifInterface(output.absolutePath)
            result.put("renderedBytes",output.length())
                .put("exifDateTimeOriginal",exif.getAttribute(androidx.exifinterface.media.ExifInterface.TAG_DATETIME_ORIGINAL)?:JSONObject.NULL)
                .put("exifOffsetTimeOriginal",exif.getAttribute(androidx.exifinterface.media.ExifInterface.TAG_OFFSET_TIME_ORIGINAL)?:JSONObject.NULL)
            val originalHash=digest(output.inputStream())
            val resultFolder=File(filesDir,"sphere-results").apply{mkdirs()}
            val savedCopy=File(resultFolder,name)
            val temp=File.createTempFile("pending-",".jpg",resultFolder)
            try {
                output.copyTo(temp,overwrite=true)
                check(temp.length()==output.length()&&digest(temp.inputStream()).contentEquals(originalHash)){"Recovery copy verification failed"}
                check(temp.renameTo(savedCopy)){"Could not retain rendered sphere"}
            }finally{temp.delete()}
            val privateUri=androidx.core.content.FileProvider.getUriForFile(context,context.packageName+".spherefiles",savedCopy)
            val previousCopy=prefs.getString("lastSphereCopy",null)
            val previousPublic=prefs.getBoolean("lastSpherePublic",false)
            // Store recovery state before attempting MediaStore. A failed
            // publication or a closed activity must not discard the image.
            prefs.edit().putString("lastSphereCopy",savedCopy.absolutePath).putString("lastSphereUri",privateUri.toString())
                .putBoolean("lastSpherePublic",false).commit()
            result.put("privateCopyRetained",true).put("sha256",originalHash.joinToString(""){"%02x".format(it.toInt() and 255)})
            stage("Saving gallery image")
            val published=if(android.os.Build.VERSION.SDK_INT>=29) {
                val media=android.provider.MediaStore.Images.Media.getContentUri(android.provider.MediaStore.VOLUME_EXTERNAL_PRIMARY)
                val downloads=android.provider.MediaStore.Downloads.EXTERNAL_CONTENT_URI
                // Same filename format and Pictures path as ordinary photos.
                val galleryName=name
                publishToCollection(savedCopy,originalHash,galleryName,media,"Pictures/UltraTone",attempts)
                    ?:publishToCollection(savedCopy,originalHash,name,downloads,"Download/UltraTone/PhotoSphere/",attempts)
            }else null
            val saved=published?:PublishedSphere(privateUri,"Rendered successfully • gallery save failed; recovery copy retained",name,false)
            prefs.edit().putString("lastSphereUri",saved.uri.toString()).putBoolean("lastSpherePublic",saved.isPublic).commit()
            // Keep the latest verified result and every failed-publication
            // recovery. Only retire a previous private duplicate after it was
            // successfully published to shared storage.
            if(previousPublic&&previousCopy!=null&&previousCopy!=savedCopy.absolutePath){
                val prior=File(previousCopy)
                if(prior.parentFile==resultFolder)prior.delete()
            }
            result.put("status",if(saved.isPublic)"published_verified" else "private_recovery_only")
                .put("location",saved.location).put("uri",saved.uri.toString()).put("savedName",saved.name)
            return saved
        }catch(e:Exception){
            result.put("status","publication_failed").put("error",e.message?:e.javaClass.simpleName)
            throw e
        }finally{writePublicationReport(work,result)}
    }
    private fun publishToCollection(source:File,hash:ByteArray,name:String,collection:android.net.Uri,path:String,
                                    attempts:org.json.JSONArray):PublishedSphere? {
        val report=JSONObject().put("relativePath",path)
        attempts.put(report)
        var dest:android.net.Uri?=null
        try {
            val values=android.content.ContentValues().apply {
                put(android.provider.MediaStore.MediaColumns.DISPLAY_NAME,name)
                put(android.provider.MediaStore.MediaColumns.MIME_TYPE,"image/jpeg")
                put(android.provider.MediaStore.MediaColumns.RELATIVE_PATH,path)
                put(android.provider.MediaStore.MediaColumns.IS_PENDING,1)
                // DATE_TAKEN is indexed from the JPEG EXIF, not written directly.
            }
            val uri=contentResolver.insert(collection,values)?:error("Android did not allocate an image")
            dest=uri;report.put("uri",uri.toString())
            val copied=contentResolver.openOutputStream(uri,"w")?.use{out->source.inputStream().use{it.copyTo(out)}}
                ?:error("Android did not open the image for writing")
            report.put("writtenBytes",copied)
            check(copied==source.length()){"Saved byte count does not match rendered JPEG"}
            val changed=contentResolver.update(uri,android.content.ContentValues().apply {
                put(android.provider.MediaStore.MediaColumns.IS_PENDING,0)
            },null,null)
            report.put("publishUpdateRows",changed)
            check(changed>0){"Android did not finalize the image"}
            val columns=arrayOf(android.provider.MediaStore.MediaColumns.DISPLAY_NAME,android.provider.MediaStore.MediaColumns.IS_PENDING,
                android.provider.MediaStore.MediaColumns.SIZE,android.provider.MediaStore.MediaColumns.RELATIVE_PATH)
            var actualName=name
            requireNotNull(contentResolver.query(uri,columns,null,null,null)){"Cannot verify published image row"}.use{ row ->
                check(row.moveToFirst()){"Published image is not visible in MediaStore"}
                actualName=row.getString(0)?:name
                val pending=row.getInt(1)
                report.put("displayName",actualName).put("isPending",pending).put("mediaSize",row.getLong(2)).put("actualPath",row.getString(3))
                check(pending==0){"Image remains hidden as pending"}
            }
            val savedHash=digest(contentResolver.openInputStream(uri)?:error("Published image cannot be read"))
            check(savedHash.contentEquals(hash)){"Published image differs from the rendered JPEG"}
            report.put("status","verified").put("checksumMatches",true)
            // Index and file diagnostics must never cause a valid saved image
            // to be removed. Check the exact query used by UltraTone's album.
            runCatching {
                val media=android.provider.MediaStore.Images.Media.EXTERNAL_CONTENT_URI
                val id=android.content.ContentUris.parseId(uri)
                val cols=arrayOf("_id","_data","datetaken","date_added","width","height","bucket_display_name")
                var filePath:String?=null
                contentResolver.query(uri,cols,null,null,null)?.use{row->
                    if(row.moveToFirst()){
                        filePath=row.getString(1)
                        report.put("physicalPath",filePath?:JSONObject.NULL)
                            .put("indexedDateTaken",if(row.isNull(2))JSONObject.NULL else row.getLong(2))
                            .put("indexedDateAdded",row.getLong(3)).put("indexedWidth",row.getInt(4))
                            .put("indexedHeight",row.getInt(5)).put("bucket",row.getString(6)?:JSONObject.NULL)
                    }
                }
                if(path.startsWith("Pictures/")){
                    val physical=filePath?.let{File(it)}
                    report.put("physicalFileVisible",physical?.isFile==true)
                    report.put("physicalFileSize",if(physical?.isFile==true)physical.length() else JSONObject.NULL)
                    // Only rescan the exact verified physical file. No second
                    // copy or second insert; refresh galleries using Android's
                    // normal media scanner and record the callback.
                    if(physical?.isFile==true&&physical.length()==source.length()){
                        val latch=java.util.concurrent.CountDownLatch(1)
                        val scanUri=java.util.concurrent.atomic.AtomicReference<android.net.Uri?>()
                        android.media.MediaScannerConnection.scanFile(context,arrayOf(physical.absolutePath),arrayOf("image/jpeg")){_,scanned->
                            scanUri.set(scanned);latch.countDown()
                        }
                        val finished=latch.await(6,java.util.concurrent.TimeUnit.SECONDS)
                        report.put("scanCompleted",finished).put("scanUri",scanUri.get()?.toString()?:JSONObject.NULL)
                    }
                    val visible=contentResolver.query(media,arrayOf("_id"),
                        "_id = ? AND relative_path IN (?, ?) AND is_pending = 0",
                        arrayOf(id.toString(),"Pictures/UltraTone/","Pictures/UltraTone"),null)?.use{it.moveToFirst()}?:false
                    report.put("visibleInUltraToneAlbumQuery",visible)
                    contentResolver.notifyChange(media,null)
                    contentResolver.notifyChange(uri,null)
                }
            }.onFailure{report.put("indexWarning",it.message?:it.javaClass.simpleName)}
            return PublishedSphere(uri,"Saved to "+path.trimEnd('/')+"/"+actualName,actualName,true)
        }catch(e:Exception){
            report.put("status","failed").put("error",e.message?:e.javaClass.simpleName)
            android.util.Log.e("UltraToneSphere","Sphere publication failed in $path",e)
            // Remove only the incomplete row created by this exact attempt.
            dest?.let{u->runCatching{contentResolver.delete(u,null,null)}}
            return null
        }
    }
    private fun exportSphereDiagnostics(work:File):String?{
        val folder=File(work,"sphere-diagnostics");if(!folder.isDirectory)return null
        val zip=File(work,"sphere-diagnostics-"+System.currentTimeMillis()+".zip")
        java.util.zip.ZipOutputStream(zip.outputStream()).use{out->
            folder.listFiles()?.filter{it.isFile}?.sortedBy{it.name}?.forEach{f->out.putNextEntry(java.util.zip.ZipEntry(f.name));f.inputStream().use{it.copyTo(out)};out.closeEntry()}
        }
        saveDataset(zip)
        return zip.name
    }
    private fun saveDataset(zip:File):android.net.Uri {
        val tree=documentTree
        if(tree!=null) {
            val rootId=android.provider.DocumentsContract.getTreeDocumentId(tree)
            var parent=android.provider.DocumentsContract.buildDocumentUriUsingTree(tree,rootId)
            for(name in listOf("UltraTone","PhotoSphere")) {
                val children=android.provider.DocumentsContract.buildChildDocumentsUriUsingTree(tree,android.provider.DocumentsContract.getDocumentId(parent))
                var found:android.net.Uri?=null
                contentResolver.query(children,arrayOf(android.provider.DocumentsContract.Document.COLUMN_DOCUMENT_ID,android.provider.DocumentsContract.Document.COLUMN_DISPLAY_NAME,android.provider.DocumentsContract.Document.COLUMN_MIME_TYPE),null,null,null)?.use { c ->
                    while(c.moveToNext()) if(c.getString(1)==name && c.getString(2)==android.provider.DocumentsContract.Document.MIME_TYPE_DIR) { found=android.provider.DocumentsContract.buildDocumentUriUsingTree(tree,c.getString(0));break }
                }
                parent=found ?: android.provider.DocumentsContract.createDocument(contentResolver,parent,android.provider.DocumentsContract.Document.MIME_TYPE_DIR,name) ?: error("Cannot create "+name)
            }
            val uri=android.provider.DocumentsContract.createDocument(contentResolver,parent,"application/zip",zip.name) ?: error("Cannot create ZIP")
            try { contentResolver.openOutputStream(uri)?.use { out -> zip.inputStream().use { it.copyTo(out) } } ?: error("Cannot write ZIP") }
            catch(e:Exception){android.provider.DocumentsContract.deleteDocument(contentResolver,uri);throw e}
            return uri
        }
        if(android.os.Build.VERSION.SDK_INT<29) error("Android 10 or later required for automatic dataset export")
        val values=android.content.ContentValues().apply {
            put(android.provider.MediaStore.MediaColumns.DISPLAY_NAME,zip.name)
            put(android.provider.MediaStore.MediaColumns.MIME_TYPE,"application/zip")
            put(android.provider.MediaStore.MediaColumns.RELATIVE_PATH,"Download/UltraTone/PhotoSphere/")
            put(android.provider.MediaStore.MediaColumns.IS_PENDING,1)
        }
        val uri=contentResolver.insert(android.provider.MediaStore.Downloads.EXTERNAL_CONTENT_URI,values) ?: error("Cannot create download")
        try {
            contentResolver.openOutputStream(uri)?.use { out -> zip.inputStream().use { it.copyTo(out) } } ?: error("Cannot write ZIP")
            values.clear();values.put(android.provider.MediaStore.MediaColumns.IS_PENDING,0);contentResolver.update(uri,values,null,null)
        } catch(e:Exception){contentResolver.delete(uri,null,null);throw e}
        return uri
    }

}
