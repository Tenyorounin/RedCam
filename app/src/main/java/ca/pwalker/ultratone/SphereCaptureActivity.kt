package ca.pwalker.ultratone

import android.os.Bundle
import android.hardware.*
import android.view.*
import android.widget.*
import androidx.activity.ComponentActivity
import androidx.camera.core.*
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import java.io.File
import org.json.JSONObject
import kotlin.math.*

/** Capture-only engineering build. Source JPEGs and sensor poses are retained for stitching tests. */
@androidx.camera.camera2.interop.ExperimentalCamera2Interop
class SphereCaptureActivity : ComponentActivity(), SensorEventListener {
    private lateinit var sensors: SensorManager
    private lateinit var preview: PreviewView
    private lateinit var status: TextView
    private lateinit var assist: TextView
    private var options=SphereStitcher.Options()
    private fun devPanel(){
        if(options.openCvOnly){
            val labels=arrayOf("Use previous correction engine","Fast preview (2048 × 1024)","Export diagnostics","Limit OpenCV camera solve (full sets)","Grouped OpenCV alignment (full sets)","Joint surface correction (uncheck for Build 230)","AI surface depth guidance","Local AI gap fill (requires Joint surface correction)")
            val checked=booleanArrayOf(false,options.fastPreview,options.diagnostics,options.boundedOpenCvSolve,options.groupedOpenCv,options.jointSurfaceOpenCv,options.aiSurfaceOpenCv,options.aiGapCleanup)
            android.app.AlertDialog.Builder(this).setTitle("Photo Sphere DEV • OpenCV only").setMultiChoiceItems(labels,checked){_,i,v->checked[i]=v}
                .setPositiveButton("Apply"){_,_->options=options.copy(openCvOnly=!checked[0],fastPreview=checked[1],diagnostics=checked[2],targetMatchingMask=false,boundedOpenCvSolve=checked[3],groupedOpenCv=checked[4],jointSurfaceOpenCv=checked[5],aiSurfaceOpenCv=checked[6],aiGapCleanup=checked[7])}
                .setNegativeButton("Cancel",null).show()
            return
        }
        val labels=arrayOf("Use legacy stitching engine","Fast preview (2048 × 1024)","Local geometric refinement","Exposure compensation","Regional overlap weighting","Joint region selection","Protect depth boundaries","Export diagnostic views","Row-aware geometry","Sensor projection only","Dense cross-row optical flow","Switch back to OpenCV only")
        val checked=booleanArrayOf(!options.geometry3d,options.fastPreview,options.mesh,options.exposure,options.seam,options.regionSelection,options.preserveDepth,options.diagnostics,options.rowAware,options.sensorOnly,options.denseFlow,false)
        android.app.AlertDialog.Builder(this).setTitle("Photo Sphere DEV").setMultiChoiceItems(labels,checked){_,i,v->checked[i]=v}.setPositiveButton("Apply"){_,_->options=SphereStitcher.Options(geometry3d=!checked[0],fastPreview=checked[1],mesh=checked[2],exposure=checked[3],seam=checked[4],regionSelection=checked[5],preserveDepth=checked[6],diagnostics=checked[7],rowAware=checked[8],sensorOnly=checked[9],denseFlow=checked[10],openCvOnly=checked[11])}.setNegativeButton("Cancel",null).show()
    }
    private lateinit var guide: View
    private lateinit var directory: File
    private var capture: ImageCapture? = null
    private var provider: ProcessCameraProvider? = null
    private var active = false
    private var busy = false
    private var sensorRotation = FloatArray(9)
    private var origin: FloatArray? = null
    private var timestamp = 0L
    private var stableSince = 0L
    private var previous: FloatArray? = null
    private var current = floatArrayOf(0f,0f,1f)
    private val targets = mutableListOf<FloatArray>()
    private val done = mutableSetOf<Int>()
    private val tiles = mutableMapOf<Int, android.graphics.Bitmap>()
    private val poses = mutableMapOf<Int, FloatArray>()
    private val tileRotations = mutableMapOf<Int, Int>()
    private var processing = false
        set(value) {
            field=value
            // Hide both CameraX's live surface and the captured-tile guide
            // throughout capture export and ZIP reprocessing.
            if(::preview.isInitialized)preview.visibility=if(value)View.INVISIBLE else View.VISIBLE
            if(::guide.isInitialized)guide.visibility=if(value)View.INVISIBLE else View.VISIBLE
            if(value && ::assist.isInitialized)assist.visibility=View.GONE
        }
    private var sensorWidthMm=0.0
    private var sensorHeightMm=0.0
    private var lastZip: File? = null
    private var lastPublicUri: android.net.Uri? = null
    @Volatile private var lastSphereUri: android.net.Uri? = null
    @Volatile private var lastSphereCopy: File? = null
    private data class PublishedSphere(val uri:android.net.Uri,val location:String,val name:String,val isPublic:Boolean)
    private var documentTree: android.net.Uri? = null
    private val chooseDocuments = registerForActivityResult(androidx.activity.result.contract.ActivityResultContracts.OpenDocumentTree()) { uri ->
        if(uri!=null) {
            try {
                contentResolver.takePersistableUriPermission(uri,android.content.Intent.FLAG_GRANT_READ_URI_PERMISSION or android.content.Intent.FLAG_GRANT_WRITE_URI_PERMISSION)
                documentTree=uri
                getPreferences(MODE_PRIVATE).edit().putString("sphereDocumentTree",uri.toString()).apply()
                status.text="Dataset folder configured. Start a sphere."
                lastZip?.let { zip -> Thread { try { lastPublicUri=saveDataset(zip); runOnUiThread { status.text="Dataset copied to Documents" } } catch(e:Exception){runOnUiThread{status.text="Dataset copy failed: "+e.message}} }.start() }
            } catch(e:Exception){status.text="Folder permission failed: "+e.message}
        }
    }
    private val importZip=registerForActivityResult(androidx.activity.result.contract.ActivityResultContracts.OpenDocument()){ uri ->
        if(uri!=null && !active && !busy && !processing) reprocess(uri)
    }
    private val benchmarkZip=registerForActivityResult(androidx.activity.result.contract.ActivityResultContracts.OpenDocument()){ uri ->
        if(uri!=null && !active && !busy && !processing) benchmarkSphere(uri)
    }
    // Run each available, genuinely distinct native pipeline in its own
    // directory. This is a diagnostic benchmark, not a claim to execute
    // Hugin, APAP, SOFIMA, REW or UDIS++ libraries.
    private fun saveBenchmarkImage(file:File,name:String):android.net.Uri {
        require(file.isFile&&file.length()>0){"Benchmark image missing"}
        val values=android.content.ContentValues().apply{
            put(android.provider.MediaStore.Images.Media.DISPLAY_NAME,name)
            put(android.provider.MediaStore.Images.Media.MIME_TYPE,"image/jpeg")
            put(android.provider.MediaStore.Images.Media.RELATIVE_PATH,"Pictures/UltraTone/")
            put(android.provider.MediaStore.Images.Media.IS_PENDING,1)
        }
        val uri=contentResolver.insert(android.provider.MediaStore.Images.Media.EXTERNAL_CONTENT_URI,values)
            ?:error("Cannot create UltraTone gallery image")
        try{
            contentResolver.openOutputStream(uri)?.use{out->file.inputStream().use{it.copyTo(out)}}
                ?:error("Cannot write gallery image")
            values.clear();values.put(android.provider.MediaStore.Images.Media.IS_PENDING,0)
            contentResolver.update(uri,values,null,null)
            return uri
        }catch(e:Exception){contentResolver.delete(uri,null,null);throw e}
    }
    private fun benchmarkSphere(uri:android.net.Uri){
        processing=true
        Thread {
            val root=File(cacheDir,"sphere-benchmark-"+System.currentTimeMillis()).apply{mkdirs()}
            val manifest=org.json.JSONObject().put("schema",1).put("kind","ultratone-native-ablation")
            val results=org.json.JSONArray()
            try {
                val source=File(root,"source").apply{mkdirs()}
                var bytes=0L;var count=0
                java.util.zip.ZipInputStream(contentResolver.openInputStream(uri) ?: error("Cannot open dataset")).use { input ->
                    while(true){
                        val entry=input.nextEntry ?: break
                        require(++count<=100){"Too many entries"}
                        if(!entry.isDirectory && entry.name.matches(Regex("frame-[0-9]+\\.(jpg|json)"))){
                            File(source,entry.name).outputStream().use{out->
                                val buffer=ByteArray(65536)
                                while(true){
                                    val n=input.read(buffer)
                                    if(n<0)break
                                    bytes+=n
                                    require(bytes<=600_000_000L){"Dataset too large"}
                                    out.write(buffer,0,n)
                                }
                            }
                        }
                        input.closeEntry()
                    }
                }
                val frames=source.listFiles()?.filter{it.extension=="jpg"}?.sortedBy{it.nameWithoutExtension.substringAfter("frame-").toIntOrNull() ?: Int.MAX_VALUE} ?: emptyList()
                require(frames.size>=2){"No usable JPEG frames"}
                manifest.put("frames",frames.size)
                // Independent pairwise geometry experiments. Outputs are
                // overlays, not full spherical panoramas.
                val pairTests=listOf(
                    "04-apap-moving-dlt" to 1,
                    "05-regularized-elastic-baseline" to 2,
                    "06-klt-line-tracking" to 3
                )
                for((name,mode) in pairTests){
                    val entry=JSONObject().put("name",name).put("scope","pairwise diagnostic")
                    val dir=File(root,name).apply{mkdirs()}
                    val started=android.os.SystemClock.elapsedRealtime()
                    val comparisons=org.json.JSONArray()
                    runOnUiThread{status.text="Benchmark: $name"}
                    // Capture targets: bottom pole 0, lower 1..8,
                    // horizon 9..18, upper 19..26, top pole 27.
                    // Choose neighbors in each ring, including wraparound.
                    val rings=listOf(Triple("lower",1,8),Triple("middle",9,18),Triple("upper",19,26))
                    val selected=mutableListOf<Triple<String,Int,Int>>()
                    if(frames.size==28){
                        for((ring,first,last) in rings)
                            for(i in first..last)
                                selected.add(Triple(ring,i,if(i==last)first else i+1))
                        // At matching azimuths, compare adjacent elevation rings.
                        for(i in 0 until 8){
                            selected.add(Triple("lower-middle",1+i,9+((i*10+4)/8)%10))
                            selected.add(Triple("middle-upper",9+((i*10+4)/8)%10,19+i))
                        }
                    }else{
                        for(i in 0 until minOf(frames.size-1,8))
                            selected.add(Triple("sequential",i,i+1))
                    }
                    for((index,pair) in selected.withIndex()){
                        val (ring,first,second)=pair
                        runOnUiThread{status.text="$name: $ring ${index+1}/${selected.size}"}
                        val output=File(dir,"$ring-$first-$second.jpg")
                        val matched=SphereNative.benchmarkPair(frames[first].absolutePath,
                            frames[second].absolutePath,output.absolutePath,mode)
                        val comparison=JSONObject().put("ring",ring).put("first",first)
                            .put("second",second).put("matches",matched)
                            .put("status",if(matched>=12&&output.isFile)"executed" else "failed")
                        if(matched>=12&&output.isFile){
                            val prefix=output.nameWithoutExtension
                            val products=listOf(
                                "stitched" to output,
                                "overlay" to File(dir,"$prefix-overlay.jpg"),
                                "matches" to File(dir,"$prefix-matches.jpg")
                            )
                            val savedFiles=org.json.JSONArray()
                            for((kind,file) in products){
                                if(!file.isFile)continue
                                val galleryName="UltraTone-$name-$ring-$first-$second-$kind-${System.currentTimeMillis()}.jpg"
                                try{
                                    val saved=saveBenchmarkImage(file,galleryName)
                                    savedFiles.put(JSONObject().put("type",kind)
                                        .put("name",galleryName).put("uri",saved.toString()))
                                }catch(e:Exception){
                                    savedFiles.put(JSONObject().put("type",kind)
                                        .put("error",e.message?:e.javaClass.simpleName))
                                }
                            }
                            comparison.put("galleryFiles",savedFiles)
                        }
                        comparisons.put(comparison)
                    }
                    entry.put("status",if((0 until comparisons.length()).any{
                        comparisons.getJSONObject(it).optString("status")=="executed"
                    })"executed" else "failed")
                    entry.put("pairs",comparisons)
                    entry.put("elapsedMs",android.os.SystemClock.elapsedRealtime()-started)
                    results.put(entry)
                }
                manifest.put("results",results)
                manifest.put("notImplemented",org.json.JSONArray(listOf(
                    "Hugin","original Robust Elastic Warping solver","SOFIMA","UDIS++","global optical flow solver"
                )))
                File(root,"manifest.json").writeText(manifest.toString(2))
                val archive=File(cacheDir,"ultratone-benchmark-"+System.currentTimeMillis()+".zip")
                java.util.zip.ZipOutputStream(archive.outputStream()).use{zip->
                    root.walkTopDown().filter{it.isFile && !it.name.matches(Regex("frame-[0-9]+\\.(jpg|json)"))}
                        .forEach{file->
                            zip.putNextEntry(java.util.zip.ZipEntry(file.relativeTo(root).invariantSeparatorsPath))
                            file.inputStream().use{it.copyTo(zip)}
                            zip.closeEntry()
                        }
                }
                saveDataset(archive)
                runOnUiThread{status.text="Benchmark ZIP saved: ${archive.name}"}
            }catch(e:Exception){
                runOnUiThread{status.text="Benchmark failed: "+(e.message?:e.javaClass.simpleName)}
            }finally{
                root.deleteRecursively()
                runOnUiThread{processing=false}
            }
        }.start()
    }
    private val recoverZip=registerForActivityResult(androidx.activity.result.contract.ActivityResultContracts.OpenDocument()){ uri ->
        if(uri!=null && !active && !busy && !processing) recoverSphere(uri)
    }
    private fun reprocess(uri:android.net.Uri){
        processing=true;status.text="Reading dataset…"
        Thread {
            val work=File(cacheDir,"sphere-import-"+System.currentTimeMillis()).apply{mkdirs()}
            var retained=false
            try {
                var bytes=0L;var entries=0
                java.util.zip.ZipInputStream(contentResolver.openInputStream(uri) ?: error("Cannot open ZIP")).use { zip ->
                    while(true){
                        val entry=zip.nextEntry ?: break
                        require(++entries<=100) {"Too many ZIP entries"}
                        if(!entry.isDirectory && entry.name.matches(Regex("frame-[0-9]+\\.(jpg|json)"))){
                            File(work,entry.name).outputStream().use { out ->
                                val buffer=ByteArray(65536)
                                while(true){val n=zip.read(buffer);if(n<0)break;bytes+=n;require(bytes<=600_000_000L){"Dataset too large"};out.write(buffer,0,n)}
                            }
                        }
                        zip.closeEntry()
                    }
                }
                val frames=work.listFiles()?.filter{it.extension=="jpg"} ?: emptyList()
                require(frames.isNotEmpty() && (options.openCvOnly || frames.all{File(work,it.nameWithoutExtension+".json").isFile})){"Missing source frames or poses"}
                val output=File(work,"result.tmp")
                SphereStitcher.stitch(work,output,options,applicationContext){msg->runOnUiThread{status.text=msg}}
                val saved=publishSphere(output,"UltraTone-sphere-reprocessed-"+System.currentTimeMillis()+".jpg",work)
                val rew=File(output.absolutePath+".rew.jpg")
                if(rew.isFile){
                    val rewSaved=publishSphere(rew,"UltraTone-Sphere-REW-"+System.currentTimeMillis()+".jpg",work)
                    android.util.Log.i("UltraToneSphere","REW saved: "+rewSaved.location)
                }
                retained=true
                val summary=openCvFrameSummary(work) ?: "Reprocessed ${frames.size} images"
                runOnUiThread{status.text="$summary • ${saved.location} • More > Open last sphere"}
            }catch(e:Exception){runOnUiThread{status.text="Reprocess failed: "+e.message}}
            finally{
                val diagnostic=runCatching{exportSphereDiagnostics(work)}
                diagnostic.onFailure{android.util.Log.e("UltraToneSphere","Diagnostics export failed",it)}
                // If a valid rendered file could not be retained or published,
                // preserve the private work directory rather than erase it.
                if(retained||!File(work,"result.tmp").isFile)work.deleteRecursively()
                runOnUiThread{
                    processing=false
                    val name=diagnostic.getOrNull()
                    if(name!=null)status.append(" • Diagnostics ZIP saved: "+name)
                    else if(diagnostic.isFailure)status.append(" • Diagnostics export failed")
                }
            }
        }.start()
    }
    private var lastAnalysis=0L
    private var sharpness=0.0
    private var analysisTime=0L
    private var softSince=0L
    private fun analyzeQuality(image:ImageProxy){
        try{
            val now=android.os.SystemClock.elapsedRealtime()
            if(!active || busy || angle>8 || now-lastAnalysis<180)return
            lastAnalysis=now
            val p=image.planes[0];val buf=p.buffer
            var sum=0.0;var n=0
            val stride=p.rowStride;val pixel=p.pixelStride
            for(y in 4 until image.height-4 step 8)for(x in 4 until image.width-4 step 8){
                val i=y*stride+x*pixel
                if(i+stride*2>=buf.limit())continue
                val c=buf.get(i).toInt() and 255
                val a=buf.get(i+2*pixel).toInt() and 255
                val b=buf.get(i+2*stride).toInt() and 255
                sum+=abs(c-a)+abs(c-b);n++
            }
            sharpness=if(n>0)sum/n else 0.0;analysisTime=now
        }finally{image.close()}
    }
    private var nearest = -1
    private var angle = 180.0
    private fun dot(a: FloatArray,b: FloatArray) = (a[0]*b[0]+a[1]*b[1]+a[2]*b[2]).coerceIn(-1f,1f)
    private fun distance(a: FloatArray,b: FloatArray) = Math.toDegrees(acos(dot(a,b).toDouble()))
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        documentTree=getPreferences(MODE_PRIVATE).getString("sphereDocumentTree",null)?.let { android.net.Uri.parse(it) }
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        sensors = getSystemService(SENSOR_SERVICE) as SensorManager
        directory = File(getExternalFilesDir(null) ?: filesDir, "sphere-"+System.currentTimeMillis()).apply { mkdirs() }
        val root = FrameLayout(this).apply { setBackgroundColor(0xff000000.toInt()); setOnApplyWindowInsetsListener { v, insets -> v.setPadding(0,insets.systemWindowInsetTop,0,insets.systemWindowInsetBottom + (16*resources.displayMetrics.density).toInt()); insets } }
        preview = PreviewView(this).apply { scaleType = PreviewView.ScaleType.FIT_CENTER }
        root.addView(preview, FrameLayout.LayoutParams(-1,-1))
        guide = object : View(this) {
            private val paint = android.graphics.Paint(3)
            override fun onDraw(c: android.graphics.Canvas) {
                super.onDraw(c)
                val x = width/2f; val y = height/2f
                paint.color = 0xffffd54f.toInt(); paint.style = android.graphics.Paint.Style.STROKE; paint.strokeWidth = 4f
                c.drawCircle(x,y,30f,paint)
                val base = origin ?: return
                fun project(w: FloatArray): FloatArray? {
                    val dx=sensorRotation[0]*w[0]+sensorRotation[3]*w[1]+sensorRotation[6]*w[2]
                    val dy=sensorRotation[1]*w[0]+sensorRotation[4]*w[1]+sensorRotation[7]*w[2]
                    val dz=-(sensorRotation[2]*w[0]+sensorRotation[5]*w[1]+sensorRotation[8]*w[2])
                    if(dz<0.05f) return null
                    val scale=min(width,height)*0.85f
                    val dr=windowManager.defaultDisplay.rotation
                    val sx=when(dr){Surface.ROTATION_90 -> -dy; Surface.ROTATION_180 -> -dx; Surface.ROTATION_270 -> dy; else -> dx}
                    val sy=when(dr){Surface.ROTATION_90 -> dx; Surface.ROTATION_180 -> -dy; Surface.ROTATION_270 -> -dx; else -> dy}
                    return floatArrayOf(x+scale*sx/dz,y-scale*sy/dz)
                }
                for ((i,bmp) in tiles) {
                    val pose=poses[i] ?: continue
                    val corners=floatArrayOf(-1f,-1f,1f,-1f,1f,1f,-1f,1f)
                    val dst=FloatArray(8)
                    var visible=true
                    val aspect=bmp.width.toFloat()/bmp.height
                    for(k in 0..3) {
                        val u=corners[k*2]*0.55f*min(1f,aspect)
                        val v=-corners[k*2+1]*0.55f*min(1f,1f/aspect)
                        val dr=tileRotations[i] ?: Surface.ROTATION_0
                        val du=when(dr){Surface.ROTATION_90 -> v; Surface.ROTATION_180 -> -u; Surface.ROTATION_270 -> -v; else -> u}
                        val dv=when(dr){Surface.ROTATION_90 -> -u; Surface.ROTATION_180 -> -v; Surface.ROTATION_270 -> u; else -> v}
                        val w=FloatArray(3){j -> pose[j*3]*du+pose[j*3+1]*dv-pose[j*3+2]}
                        val p=project(w)
                        if(p==null){visible=false;break}
                        dst[k*2]=p[0];dst[k*2+1]=p[1]
                    }
                    if(visible) {
                        val matrix=android.graphics.Matrix()
                        val src=floatArrayOf(0f,0f,bmp.width.toFloat(),0f,bmp.width.toFloat(),bmp.height.toFloat(),0f,bmp.height.toFloat())
                        if(matrix.setPolyToPoly(src,0,dst,0,4)) c.drawBitmap(bmp,matrix,android.graphics.Paint(3))
                    }
                }
                paint.style=android.graphics.Paint.Style.STROKE
                c.drawCircle(x,y,30f,paint)
                for ((i,t) in targets.withIndex()) {
                    if (i in done) continue
                    val w = FloatArray(3) { j -> base[j*3]*t[0]+base[j*3+1]*t[1]+base[j*3+2]*t[2] }
                    val dx = sensorRotation[0]*w[0]+sensorRotation[3]*w[1]+sensorRotation[6]*w[2]
                    val dy = sensorRotation[1]*w[0]+sensorRotation[4]*w[1]+sensorRotation[7]*w[2]
                    val dz = -(sensorRotation[2]*w[0]+sensorRotation[5]*w[1]+sensorRotation[8]*w[2])
                    if (dz <= 0.1f) continue
                    val scale = min(width,height)*0.85f
                    val displayRotation = windowManager.defaultDisplay.rotation
                    val sx = when(displayRotation) { Surface.ROTATION_90 -> -dy; Surface.ROTATION_180 -> -dx; Surface.ROTATION_270 -> dy; else -> dx }
                    val sy = when(displayRotation) { Surface.ROTATION_90 -> dx; Surface.ROTATION_180 -> -dy; Surface.ROTATION_270 -> -dx; else -> dy }
                    paint.style = android.graphics.Paint.Style.FILL
                    c.drawCircle(x+scale*sx/dz,y-scale*sy/dz,9f,paint)
                }
            }
        }
        root.addView(guide,FrameLayout.LayoutParams(-1,-1))
        assist=TextView(this).apply { setTextColor(0xffffd54f.toInt());textSize=22f;gravity=Gravity.CENTER;setTypeface(android.graphics.Typeface.DEFAULT,android.graphics.Typeface.BOLD);setShadowLayer(5f,0f,1f,0xff000000.toInt());visibility=View.GONE }
        root.addView(assist,FrameLayout.LayoutParams(-1,-2,Gravity.CENTER).apply { topMargin=(110*resources.displayMetrics.density).toInt() })
        val controls = LinearLayout(this).apply { orientation=LinearLayout.VERTICAL; setBackgroundColor(0xcc000000.toInt()) }
        status = TextView(this).apply { setTextColor(-1); text="Stand still at head height. Start facing forward."; gravity=Gravity.CENTER; textSize=16f }
        controls.addView(status)
        val buttons = LinearLayout(this)
        fun button(label:String, action:()->Unit) { buttons.addView(Button(this).apply { text=label;setTextColor(0xffffd54f.toInt());setBackgroundColor(0xff151515.toInt());textSize=12f; setOnClickListener { action() } },LinearLayout.LayoutParams(0,-2,1f)) }
        button("Start") { if (!active && !busy && !processing && timestamp!=0L && capture!=null && done.isEmpty()) startSession() }
        button("Undo") { if (!busy && !processing && done.isNotEmpty()) { val i=done.last(); done.remove(i); tiles.remove(i)?.recycle(); poses.remove(i); tileRotations.remove(i); File(directory,"frame-$i.jpg").delete(); File(directory,"frame-$i.json").delete(); active=true } }
        button("Finish") { if (!busy && !processing) { active=false; assist.visibility=View.GONE; exportDataset() } }
        button("DEV") { if(!active && !busy && !processing) devPanel() }
        button("More") { if(!active && !busy && !processing) android.app.AlertDialog.Builder(this).setItems(arrayOf("Reprocess ZIP","Open last sphere","Recover sphere from diagnostics ZIP","Share dataset","Choose folder","Benchmark dataset ZIP")){_,i->when(i){
            0->importZip.launch(arrayOf("application/zip","application/octet-stream"))
            1->openLastSphere()
            2->recoverZip.launch(arrayOf("application/zip","application/octet-stream"))
            3->lastZip?.let{shareDataset(it)}
            4->chooseDocuments.launch(android.net.Uri.parse("content://com.android.externalstorage.documents/document/primary%3ADocuments"))
            5->benchmarkZip.launch(arrayOf("application/zip","application/octet-stream"))
        }}.show() }
        button("Back") { if (!busy && !processing) finish() }
        controls.addView(buttons)
        root.addView(controls,FrameLayout.LayoutParams(-1,-2,Gravity.BOTTOM))
        setContentView(root)
        val future=ProcessCameraProvider.getInstance(this)
        future.addListener({
            if (isFinishing || isDestroyed) return@addListener
            try {
                provider=future.get()
                val p=Preview.Builder().build().also { it.setSurfaceProvider(preview.surfaceProvider) }
                val ic=ImageCapture.Builder().setCaptureMode(ImageCapture.CAPTURE_MODE_MAXIMIZE_QUALITY).setFlashMode(ImageCapture.FLASH_MODE_OFF).build()
                val analysis=ImageAnalysis.Builder().setTargetResolution(android.util.Size(320,240)).setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST).build()
                analysis.setAnalyzer(ContextCompat.getMainExecutor(this)){image->analyzeQuality(image)}
                val camera=try{provider!!.bindToLifecycle(this,CameraSelector.DEFAULT_BACK_CAMERA,p,ic,analysis)}catch(_:IllegalArgumentException){provider!!.unbindAll();provider!!.bindToLifecycle(this,CameraSelector.DEFAULT_BACK_CAMERA,p,ic)}
                try {
                    val info=androidx.camera.camera2.interop.Camera2CameraInfo.from(camera.cameraInfo)
                    val size=info.getCameraCharacteristic(android.hardware.camera2.CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE)
                    sensorWidthMm=size?.width?.toDouble() ?: 0.0
                    sensorHeightMm=size?.height?.toDouble() ?: 0.0
                } catch(_:Exception) { }
                capture=ic
            } catch(e:Exception) { status.text="Camera unavailable: "+e.message }
        },ContextCompat.getMainExecutor(this))
    }
    private fun startSession() {
        // Establish a level reference frame using gravity and the initial optical heading.
        val forward=floatArrayOf(-sensorRotation[2],-sensorRotation[5],0f)
        val n=hypot(forward[0],forward[1]); if(n<0.2f) { status.text="Point toward the horizon first"; return }
        val fx=forward[0]/n; val fy=forward[1]/n
        origin=floatArrayOf(fy,0f,fx,-fx,0f,fy,0f,1f,0f)
        targets.clear()
        for (pitch in listOf(-90,-45,0,45,90)) {
            val p=Math.toRadians(pitch.toDouble())
            val count=if(abs(pitch)==90) 1 else if(pitch==0) 10 else 8
            for(i in 0 until count) {
                val a=2*PI*i/count
                targets.add(floatArrayOf((cos(p)*sin(a)).toFloat(),sin(p).toFloat(),(cos(p)*cos(a)).toFloat()))
            }
        }
        directory = File(getExternalFilesDir(null) ?: filesDir, "sphere-"+System.currentTimeMillis()).apply { mkdirs() }
        previous=null; stableSince=0L
        active=true
    }
    override fun onResume() {
        super.onResume()
        val sensor=sensors.getDefaultSensor(Sensor.TYPE_GAME_ROTATION_VECTOR) ?: sensors.getDefaultSensor(Sensor.TYPE_ROTATION_VECTOR)
        if(sensor==null) status.text="Orientation sensor unavailable" else sensors.registerListener(this,sensor,SensorManager.SENSOR_DELAY_GAME)
    }
    override fun onPause() { active=false; sensors.unregisterListener(this); super.onPause() }
    override fun onAccuracyChanged(sensor:Sensor?,accuracy:Int) {}
    override fun onSensorChanged(event:SensorEvent) {
        SensorManager.getRotationMatrixFromVector(sensorRotation,event.values)
        timestamp=event.timestamp
        val b=origin ?: return
        val world=floatArrayOf(-sensorRotation[2],-sensorRotation[5],-sensorRotation[8])
        current=FloatArray(3){ j -> b[j]*world[0]+b[3+j]*world[1]+b[6+j]*world[2] }
        val old=previous; previous=current.copyOf()
        nearest=targets.indices.filter { it !in done }.minByOrNull { distance(current,targets[it]) } ?: -1
        angle=if(nearest>=0) distance(current,targets[nearest]) else 180.0
        guide.invalidate()
        if(!active || busy) { assist.visibility=View.GONE;return }
        if(nearest<0) { active=false; exportDataset(); return }
        val target=targets[nearest]
        val w=FloatArray(3){j->b[j*3]*target[0]+b[j*3+1]*target[1]+b[j*3+2]*target[2]}
        val tx=sensorRotation[0]*w[0]+sensorRotation[3]*w[1]+sensorRotation[6]*w[2]
        val ty=sensorRotation[1]*w[0]+sensorRotation[4]*w[1]+sensorRotation[7]*w[2]
        val dr=windowManager.defaultDisplay.rotation
        val sx=when(dr){Surface.ROTATION_90 -> -ty;Surface.ROTATION_180 -> -tx;Surface.ROTATION_270 -> ty;else -> tx}
        val sy=when(dr){Surface.ROTATION_90 -> tx;Surface.ROTATION_180 -> -ty;Surface.ROTATION_270 -> -tx;else -> ty}
        val prompt=if(angle<3) "HOLD" else if(angle>90) "TURN ↻" else if(abs(sx)>abs(sy)) if(sx>0) "RIGHT →" else "← LEFT" else if(sy>0) "↑ UP" else "↓ DOWN"
        assist.visibility=View.VISIBLE;assist.text=prompt
        status.text="${done.size}/${targets.size}"
        if(angle<3 && old!=null && distance(old,current)<0.35) {
            if(stableSince==0L) stableSince=timestamp
            if(timestamp-stableSince>350_000_000L){
                val now=android.os.SystemClock.elapsedRealtime()
                val soft=now-analysisTime<500 && sharpness<3.0
                if(soft && softSince==0L)softSince=now
                if(soft && now-softSince<900){assist.text="HOLD";return}
                softSince=0L;takeFrame(nearest)
            }
        } else {stableSince=0L;softSince=0L}
    }
    private fun takeFrame(i:Int) {
        val ic=capture ?: return
        busy=true; stableSince=0
        val pose=sensorRotation.copyOf(); val time=timestamp
        val captureRotation=windowManager.defaultDisplay.rotation
        ic.targetRotation=captureRotation
        val file=File(directory,"frame-$i.jpg")
        ic.takePicture(ImageCapture.OutputFileOptions.Builder(file).build(),ContextCompat.getMainExecutor(this),object:ImageCapture.OnImageSavedCallback {
            override fun onImageSaved(result:ImageCapture.OutputFileResults) {
                try {
                    File(directory,"frame-$i.json").writeText(JSONObject().put("sensorWidthMm",sensorWidthMm).put("sensorHeightMm",sensorHeightMm).put("displayRotation",captureRotation).put("target",i).put("sensorTimestampNs",time).put("rotationMatrix",org.json.JSONArray(pose.toList())).put("targetDirection",org.json.JSONArray(targets[i].toList())).toString())
                    val opts=android.graphics.BitmapFactory.Options().apply { inSampleSize=8 }
                    android.graphics.BitmapFactory.decodeFile(file.absolutePath,opts)?.let { raw ->
                        val ex=androidx.exifinterface.media.ExifInterface(file.absolutePath)
                        val degrees=ex.rotationDegrees
                        val matrix=android.graphics.Matrix().apply { postRotate(degrees.toFloat()) }
                        val bmp=android.graphics.Bitmap.createBitmap(raw,0,0,raw.width,raw.height,matrix,true)
                        if(bmp!==raw) raw.recycle()
                        tiles[i]=bmp
                    }
                    poses[i]=pose
                    tileRotations[i]=captureRotation
                    done.add(i)
                } catch(e:Exception) { file.delete(); status.text="Metadata save failed" }
                busy=false; guide.invalidate()
                if(done.size==targets.size && active) { active=false; exportDataset() }
            }
            override fun onError(exception:ImageCaptureException) { busy=false; status.text="Capture failed; try again" }
        })
    }
    private fun exportDataset() {
        if(done.isEmpty()) { status.text="No photographs captured"; return }
        if(processing) return
        processing=true
        status.text="Processing capture dataset…"
        Thread {
            try {
                val zip=File(directory.parentFile,directory.name+".zip")
                java.util.zip.ZipOutputStream(zip.outputStream()).use { out ->
                    directory.listFiles()?.sortedBy { it.name }?.forEach { f -> out.putNextEntry(java.util.zip.ZipEntry(f.name)); f.inputStream().use { it.copyTo(out) }; out.closeEntry() }
                }
                var datasetError:String?=null
                try { lastPublicUri=saveDataset(zip) } catch(e:Exception){datasetError=e.message ?: "Dataset export failed"}
                val output=File(cacheDir,directory.name+".jpg")
                var stitchError:String?=null
                var saved:PublishedSphere?=null
                try {
                    SphereStitcher.stitch(directory,output,options,applicationContext){ msg -> runOnUiThread { status.text=msg } }
                    saved=publishSphere(output,"UltraTone-"+directory.name+"-Baseline.jpg",directory)
                    val rew=File(output.absolutePath+".rew.jpg")
                    if(rew.isFile){
                        val rewSaved=publishSphere(rew,"UltraTone-"+directory.name+"-REW.jpg",directory)
                        android.util.Log.i("UltraToneSphere","REW saved: "+rewSaved.location)
                    }
                } catch(e:Exception){stitchError=e.message ?: "Unknown stitching or saving error"}
                finally { if(saved!=null)output.delete() }
                val diagnostic=runCatching{exportSphereDiagnostics(directory)}.onFailure{android.util.Log.e("UltraToneSphere","Diagnostics export failed",it)}
                val summary=openCvFrameSummary(directory)
                if(lastPublicUri!=null && datasetError==null) directory.deleteRecursively()
                runOnUiThread {
                    if(isFinishing || isDestroyed) return@runOnUiThread
                    lastZip=zip
                    active=false
                    val count=done.size
                    tiles.values.forEach { it.recycle() }; tiles.clear(); poses.clear(); tileRotations.clear(); done.clear(); targets.clear()
                    origin=null; previous=null; stableSince=0L; processing=false
                    guide.invalidate()
                    status.text=listOfNotNull(if(stitchError==null) listOfNotNull(summary,saved?.location,"More > Open last sphere").joinToString(" • ") else "Sphere processing or saving failed: $stitchError",if(datasetError==null) (if(documentTree==null) "Dataset saved in Download/UltraTone/PhotoSphere" else "Dataset saved in selected folder") else "Dataset retained privately; tap Folder or Share: $datasetError",diagnostic.getOrNull()?.let{"Diagnostics ZIP saved: $it"} ?: if(diagnostic.isFailure)"Diagnostics export failed" else null).joinToString(" • ")
                }
            } catch(e:Exception) { runOnUiThread { processing=false; status.text="Export failed: "+e.message } }
        }.start()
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
    private fun verifySphere(file:File) {
        require(file.isFile&&file.length()>0){"No rendered JPEG to publish"}
        val bounds=android.graphics.BitmapFactory.Options().apply{inJustDecodeBounds=true}
        android.graphics.BitmapFactory.decodeFile(file.absolutePath,bounds)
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
    private fun publishSphere(output:File,name:String,work:File?):PublishedSphere {
        val attempts=org.json.JSONArray()
        val result=JSONObject().put("renderedBytes",output.length()).put("fileName",name).put("attempts",attempts)
        try {
            verifySphere(output)
            // Older diagnostic ZIPs lack standard EXIF dates. Add them to a
            // temporary copy and verify GPano survives before replacing it.
            val originalExif=androidx.exifinterface.media.ExifInterface(output.absolutePath)
            if(originalExif.getAttribute(androidx.exifinterface.media.ExifInterface.TAG_DATETIME_ORIGINAL).isNullOrBlank()){
                val updated=File.createTempFile("sphere-gallery-exif-",".jpg",output.parentFile)
                try {
                    output.copyTo(updated,overwrite=true)
                    SphereStitcher.writeGalleryExif(updated)
                    verifySphere(updated)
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
                    "UltraTone Photo Sphere | Variant: "+variant+" | "+name)
                setAttribute(androidx.exifinterface.media.ExifInterface.TAG_USER_COMMENT,
                    "UltraTone-Geometry="+variant)
                saveAttributes()
            }
            work?.let { folder ->
                val manifest=File(folder,"sphere-comparison-manifest.json")
                val record=if(manifest.isFile())runCatching{JSONObject(manifest.readText())}.getOrNull()
                    ?:JSONObject() else JSONObject()
                record.put("schema",1).put("comparison","full spherical compositor")
                    .put("globalCameraSolveShared",true)
                    .put("variantDefinition",JSONObject()
                        .put("BASELINE","existing global and local alignment")
                        .put("REW","full-overlap tracked TPS refinement after legacy line alignment"))
                val outputs=record.optJSONObject("outputs")?:JSONObject()
                outputs.put(variant,JSONObject().put("name",name)
                    .put("sha256",digest(output.inputStream()).joinToString(""){"%02x".format(it.toInt() and 255)})
                    .put("bytes",output.length()))
                record.put("outputs",outputs)
                manifest.writeText(record.toString(2))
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
            val privateUri=androidx.core.content.FileProvider.getUriForFile(this,packageName+".spherefiles",savedCopy)
            val prefs=getPreferences(MODE_PRIVATE)
            val previousCopy=prefs.getString("lastSphereCopy",null)
            val previousPublic=prefs.getBoolean("lastSpherePublic",false)
            // Store recovery state before attempting MediaStore. A failed
            // publication or a closed activity must not discard the image.
            lastSphereCopy=savedCopy;lastSphereUri=privateUri
            prefs.edit().putString("lastSphereCopy",savedCopy.absolutePath).putString("lastSphereUri",privateUri.toString())
                .putBoolean("lastSpherePublic",false).commit()
            result.put("privateCopyRetained",true).put("sha256",originalHash.joinToString(""){"%02x".format(it.toInt() and 255)})
            runOnUiThread{status.text="Sphere rendered • verifying Android gallery save…"}
            val published=if(android.os.Build.VERSION.SDK_INT>=29) {
                val media=android.provider.MediaStore.Images.Media.getContentUri(android.provider.MediaStore.VOLUME_EXTERNAL_PRIMARY)
                val downloads=android.provider.MediaStore.Downloads.EXTERNAL_CONTENT_URI
                // Same filename format and Pictures path as ordinary photos.
                val galleryName="UltraTone-"+System.currentTimeMillis()+".jpg"
                publishToCollection(savedCopy,originalHash,galleryName,media,"Pictures/UltraTone",attempts)
                    ?:publishToCollection(savedCopy,originalHash,name,downloads,"Download/UltraTone/PhotoSphere/",attempts)
            }else null
            val saved=published?:PublishedSphere(privateUri,"Rendered successfully • gallery save failed; recovery copy retained",name,false)
            lastSphereUri=saved.uri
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
                        android.media.MediaScannerConnection.scanFile(this,arrayOf(physical.absolutePath),arrayOf("image/jpeg")){_,scanned->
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
    private fun openLastSphere(){
        val prefs=getPreferences(MODE_PRIVATE)
        val preferred=lastSphereUri?:prefs.getString("lastSphereUri",null)?.let{android.net.Uri.parse(it)}
        val copy=lastSphereCopy?:prefs.getString("lastSphereCopy",null)?.let{File(it)}
        val uri=preferred?.takeIf{u->runCatching{contentResolver.openFileDescriptor(u,"r")?.use{true}?:false}.getOrDefault(false)}
            ?:copy?.takeIf{it.isFile}?.let{androidx.core.content.FileProvider.getUriForFile(this,packageName+".spherefiles",it)}
        if(uri==null){status.text="No retained sphere. Use More > Recover sphere from diagnostics ZIP.";return}
        val intent=android.content.Intent(android.content.Intent.ACTION_VIEW).apply {
            setDataAndType(uri,"image/jpeg")
            clipData=android.content.ClipData.newRawUri("Photo Sphere",uri)
            addFlags(android.content.Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }
        try{startActivity(android.content.Intent.createChooser(intent,"Open Photo Sphere"))}
        catch(e:Exception){status.text="Sphere exists but cannot open the viewer: "+(e.message?:"No viewer available")}
    }
    private fun recoverSphere(uri:android.net.Uri){
        processing=true;status.text="Recovering completed sphere from diagnostics ZIP…"
        Thread {
            var temporary:File?=null
            try {
                val temp=File.createTempFile("sphere-recover-",".jpg",cacheDir)
                temporary=temp
                var found=false;var entries=0
                java.util.zip.ZipInputStream(contentResolver.openInputStream(uri)?:error("Cannot open diagnostics ZIP")).use { zip ->
                    while(true){
                        val entry=zip.nextEntry?:break
                        require(++entries<=100){"Too many diagnostics entries"}
                        if(!entry.isDirectory&&entry.name=="result.jpg"){
                            require(!found){"Multiple result images in diagnostics"}
                            found=true
                            temp.outputStream().use { out ->
                                val buffer=ByteArray(65536);var bytes=0L
                                while(true){val n=zip.read(buffer);if(n<0)break;bytes+=n;require(bytes<=40_000_000L){"Result image too large"};out.write(buffer,0,n)}
                            }
                            break
                        }
                        zip.closeEntry()
                    }
                }
                require(found){"Diagnostics ZIP contains no completed result.jpg"}
                val saved=publishSphere(temp,"UltraTone-sphere-recovered-"+System.currentTimeMillis()+".jpg",null)
                runOnUiThread{status.text="${saved.location} • More > Open last sphere"}
            }catch(e:Exception){runOnUiThread{status.text="Recovery failed: "+(e.message?:"Unknown error")}}
            finally{temporary?.delete();runOnUiThread{processing=false}}
        }.start()
    }
    private fun openCvFrameSummary(work:File):String? = runCatching{
        val data=org.json.JSONObject(File(work,"sphere-diagnostics/report.json").readText())
        if(data.optString("engine")!="OpenCV-only")return@runCatching null
        val ai=data.optJSONObject("aiVisualCleanup")
        val fill=when {
            !data.optBoolean("aiVisualCleanupRequested") -> "AI fill off"
            ai==null -> "AI fill unavailable"
            ai.optString("status")=="applied" -> "AI filled ${ai.optInt("synthesizedPixels")} px, ${ai.optInt("remainingNativeHoles")} missing"
            ai.optInt("nativeMissingPixels",-1)==0 -> "No gaps"
            ai.optString("status")=="fallback_original" -> "AI fill failed, kept original"
            else -> "AI fill skipped"
        }
        "$fill • OpenCV connected ${data.getInt("connectedFrames")}/${data.getInt("frames")} frames"
    }.getOrNull()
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
        if(android.os.Build.VERSION.SDK_INT<29) error("Choose Documents using Folder")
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
    private fun shareDataset(zip: File) {
        val uri=androidx.core.content.FileProvider.getUriForFile(this,packageName+".spherefiles",zip)
        val intent=android.content.Intent(android.content.Intent.ACTION_SEND).apply { type="application/zip"; putExtra(android.content.Intent.EXTRA_STREAM,uri); addFlags(android.content.Intent.FLAG_GRANT_READ_URI_PERMISSION) }
        startActivity(android.content.Intent.createChooser(intent,"Share sphere dataset"))
    }
}
