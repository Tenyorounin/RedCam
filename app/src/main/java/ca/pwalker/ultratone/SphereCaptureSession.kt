package ca.pwalker.ultratone

import android.hardware.*
import android.view.*
import android.widget.*
import androidx.camera.core.*
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import java.io.File
import org.json.JSONObject
import kotlin.math.*

/** Photo Sphere capture/processing inside MainActivity's camera screen. */
@OptIn(androidx.camera.camera2.interop.ExperimentalCamera2Interop::class)
internal class SphereCaptureSession(
    private val host: MainActivity,
    private val container: FrameLayout,
    private val onControlsChanged: () -> Unit,
    private val onFinished: (String, android.net.Uri?) -> Unit
) : SensorEventListener {
    private val sensors=host.getSystemService(android.content.Context.SENSOR_SERVICE) as SensorManager
    private lateinit var preview: PreviewView
    private lateinit var status: TextView
    private lateinit var assist: TextView
    private lateinit var animation: SphereProcessingView
    private val filesDir get()=host.filesDir
    private val windowManager get()=host.windowManager
    private fun dp(value:Int)=(value*host.resources.displayMetrics.density).toInt()
    var entered=false
        private set
    private var resumed=false
    private var sensorsRegistered=false
    private var inputPaused=false
    private var binding=false
    private var undoTarget=-1
    // "horizontal" is the existing sweep-mode flag (as opposed to Photo Sphere).
    private var horizontal=false
    private var sweepPlan:PanoramaSweepGeometry.Plan?=null
    private var sweepDisplayRotation=Surface.ROTATION_0
    private fun landscapeDisplay()=windowManager.defaultDisplay.rotation in listOf(Surface.ROTATION_90,Surface.ROTATION_270)
    private fun panoramaHint()=if(landscapeDisplay())"Press shutter to start up/down panorama" else "Press shutter to start left/right panorama"
    val canImportPanorama get()=entered&&horizontal&&!processing&&!busy&&!active&&origin==null&&done.isEmpty()
    private val captureName get()=if(horizontal) "Panorama" else "Photo Sphere"
    val canStartPanorama get()=entered && horizontal && resumed && !inputPaused && !processing &&
        !busy && !active && origin==null && capture!=null && timestamp!=0L &&
        preview.previewStreamState.value==PreviewView.StreamState.STREAMING
    val canStop get()=entered && active && !busy && !processing && done.size >= (if(horizontal) 2 else 1)
    val canUndo get()=entered && active && !busy && !processing && done.isNotEmpty()
    val canLeave get()=entered && !busy && !processing
    val isProcessing get()=processing
    val isCapturing get()=busy
    private fun controlsChanged()=onControlsChanged()
    private fun stage(message:String){
        // Detailed native stage names remain in diagnostic ZIPs. Compress the
        // consumer display into a few stable, readable processing phases.
        val m=message.lowercase(java.util.Locale.ROOT)
        val phase=when {
            "gallery" in m || "publish" in m || "saving" in m -> "Saving image"
            "local ai" in m || "gap fill" in m || "inpaint" in m -> "Finishing image"
            "compos" in m || "blend" in m || "render" in m || "warp" in m -> "Stitching photos"
            "preparing photos" in m || "reading dataset" in m || "capture dataset" in m || "export" in m -> "Preparing photos"
            "align" in m || "rew" in m || "surface" in m || "plane" in m || "seam" in m -> "Aligning photos"
            else -> "Matching photos"
        }
        if(processing) animation.setPhase(phase)
    }
    private lateinit var guide: View
    private lateinit var directory: File
    private var ownsDirectory=false
    private var capture: ImageCapture? = null
    private var provider: ProcessCameraProvider? = null
    private var active = false
    private var busy = false
        set(value){field=value;controlsChanged()}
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
            if(::preview.isInitialized)preview.visibility=if(value)View.GONE else View.VISIBLE
            if(::guide.isInitialized)guide.visibility=if(value)View.GONE else View.VISIBLE
            if(::assist.isInitialized)assist.visibility=View.GONE
            if(::status.isInitialized)status.visibility=if(value)View.GONE else View.VISIBLE
            if(::animation.isInitialized)animation.visibility=if(value)View.VISIBLE else View.GONE
            if(value){
                active=false
                unregisterSensors()
                // Release camera resources while the offline stitch runs.
                provider?.unbindAll()
                capture=null
                // Captured thumbnails are only for guidance; free them before the native stitch.
                tiles.values.forEach{it.recycle()};tiles.clear()
                animation.setPhase("Preparing photos")
            }
            controlsChanged()
        }
    private var sensorWidthMm=0.0
    private var sensorHeightMm=0.0
    private var returnMode=ReferenceRenderer.Mode.DAY
    private val jobObserver: (SphereProcessingJob.Snapshot)->Unit = ::onJobUpdate
    private fun observeProcessing(){
        if(processing&&resumed&&!host.isDestroyed&&!host.isFinishing&&!host.isChangingConfigurations)
            SphereProcessingJob.attach(jobObserver)
    }

    /** The animation fills the new display bounds without touching the camera,
     * capture orientation, directory, or native processing job. */
    fun refreshProcessingPresentation(){
        if(!entered||!processing)return
        container.visibility=View.VISIBLE
        preview.visibility=View.GONE
        guide.visibility=View.GONE
        assist.visibility=View.GONE
        status.visibility=View.GONE
        animation.visibility=View.VISIBLE
        animation.invalidate()
        observeProcessing()
    }

    private fun onJobUpdate(snapshot:SphereProcessingJob.Snapshot){
        // Completion must be delivered to a resumed screen, not one that is
        // paused or being destroyed by rotation. The application mailbox
        // replays the latest snapshot when the screen reattaches.
        if(!resumed||host.isDestroyed||host.isFinishing||host.isChangingConfigurations||!entered||!processing)return
        stage(snapshot.stage)
        snapshot.result?.let{result->
            finishProcessing(result.message,result.uri)
            // Acknowledge only after successful UI delivery.
            SphereProcessingJob.acknowledge(snapshot.id,jobObserver)
        }
    }
    fun reprocess(uri:android.net.Uri,previousMode:ReferenceRenderer.Mode){
        check(!processing && !busy)
        returnMode=previousMode
        entered=true;horizontal=false
        container.visibility=View.VISIBLE
        processing=true
        SphereProcessingJob.reprocess(host.applicationContext,uri,returnMode)
        observeProcessing()
    }
    fun importPanorama(uris:List<android.net.Uri>,previousMode:ReferenceRenderer.Mode){
        check(!processing&&!busy&&(!entered||canImportPanorama))
        require(uris.size in 2..5)
        returnMode=previousMode
        entered=true;horizontal=true
        container.visibility=View.VISIBLE
        processing=true
        SphereProcessingJob.importPanorama(host.applicationContext,uris,returnMode)
        observeProcessing()
    }
    fun repairSphere(request:SphereRepairImport.Request,previousMode:ReferenceRenderer.Mode){
        check(!processing&&!busy&&!entered)
        returnMode=previousMode;entered=true;horizontal=false
        container.visibility=View.VISIBLE;processing=true
        SphereProcessingJob.repairSphere(host.applicationContext,request,returnMode)
        observeProcessing()
    }
    fun restoreProcessing(snapshot:SphereProcessingJob.Snapshot){
        check(!entered && !processing)
        entered=true
        horizontal=snapshot.mode==ReferenceRenderer.Mode.LANDSCAPE
        returnMode=snapshot.returnMode
        container.visibility=View.VISIBLE
        processing=true
        observeProcessing()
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
    init {
        preview = PreviewView(host).apply {
            scaleType=PreviewView.ScaleType.FIT_CENTER
            implementationMode=PreviewView.ImplementationMode.COMPATIBLE
            contentDescription="Photo Sphere camera viewfinder"
        }
        preview.previewStreamState.observe(host) { if(entered)controlsChanged() }
        container.addView(preview, FrameLayout.LayoutParams(-1,-1))
        guide = object : View(host) {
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
                    if (!isEligibleTarget(i)) continue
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
        container.addView(guide,FrameLayout.LayoutParams(-1,-1))
        assist=TextView(host).apply { setTextColor(0xffffd54f.toInt());textSize=22f;gravity=Gravity.CENTER;setTypeface(android.graphics.Typeface.DEFAULT,android.graphics.Typeface.BOLD);setShadowLayer(5f,0f,1f,0xff000000.toInt());visibility=View.GONE }
        container.addView(assist,FrameLayout.LayoutParams(-1,-2,Gravity.CENTER).apply { topMargin=dp(110) })
        status=TextView(host).apply {
            setTextColor(-1);textSize=14f;gravity=Gravity.CENTER
            setPadding(dp(12),dp(6),dp(12),dp(6))
            background=android.graphics.drawable.GradientDrawable().apply {setColor(0xcc111216.toInt());cornerRadius=dp(20).toFloat()}
            text="Point toward the horizon"
        }
        container.addView(status,FrameLayout.LayoutParams(-2,-2,Gravity.CENTER_HORIZONTAL or Gravity.BOTTOM).apply { bottomMargin=dp(158) })
        animation=SphereProcessingView(host).apply {visibility=View.GONE}
        container.addView(animation,FrameLayout.LayoutParams(-1,-1))
        container.visibility=View.GONE
    }
    fun layout(landscape:Boolean,previewOffset:Float){
        preview.translationY=previewOffset
        guide.translationY=previewOffset
        assist.translationY=previewOffset
        val lp=status.layoutParams as FrameLayout.LayoutParams
        lp.gravity=Gravity.CENTER_HORIZONTAL or Gravity.BOTTOM
        lp.bottomMargin=dp(if(landscape) 32 else 166)
        status.layoutParams=lp
        if(entered&&canImportPanorama)status.text=panoramaHint()
    }
    fun enter(cameraProvider:ProcessCameraProvider?,horizontalPanorama:Boolean,previousMode:ReferenceRenderer.Mode){
        if(entered)return
        horizontal=horizontalPanorama
        returnMode=previousMode
        entered=true
        active=false;inputPaused=false;undoTarget=-1;timestamp=0L
        lastAnalysis=0L;analysisTime=0L;sharpness=0.0;angle=180.0
        container.visibility=View.VISIBLE;preview.visibility=View.VISIBLE;guide.visibility=View.VISIBLE
        status.visibility=View.VISIBLE;status.text=if(horizontal)panoramaHint() else "Point toward the horizon"
        animation.visibility=View.GONE
        if(resumed)registerSensors()
        cameraProvider?.let{bind(it)}
        controlsChanged()
    }
    fun bind(cameraProvider:ProcessCameraProvider){
        if(!entered||processing||capture!=null||binding)return
        binding=true
        provider=cameraProvider
        try {
            val p=Preview.Builder().build().also { it.setSurfaceProvider(preview.surfaceProvider) }
            val stillBuilder=ImageCapture.Builder().setCaptureMode(ImageCapture.CAPTURE_MODE_MAXIMIZE_QUALITY).setFlashMode(ImageCapture.FLASH_MODE_OFF)
            // Both sweep modes retain original still-photo resolution.
            // Preview and quality-analysis resolutions are independent.
            stillBuilder.setResolutionSelector(androidx.camera.core.resolutionselector.ResolutionSelector.Builder()
                .setAspectRatioStrategy(androidx.camera.core.resolutionselector.AspectRatioStrategy.RATIO_4_3_FALLBACK_AUTO_STRATEGY)
                .setResolutionStrategy(androidx.camera.core.resolutionselector.ResolutionStrategy.HIGHEST_AVAILABLE_STRATEGY)
                .build())
            val ic=stillBuilder.build()
            val analysis=ImageAnalysis.Builder().setTargetResolution(android.util.Size(320,240)).setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST).build()
            analysis.setAnalyzer(ContextCompat.getMainExecutor(host)){image->analyzeQuality(image)}
            cameraProvider.unbindAll()
            val camera=try{cameraProvider.bindToLifecycle(host,CameraSelector.DEFAULT_BACK_CAMERA,p,ic,analysis)}
                catch(_:IllegalArgumentException){cameraProvider.unbindAll();cameraProvider.bindToLifecycle(host,CameraSelector.DEFAULT_BACK_CAMERA,p,ic)}
            try {
                val info=androidx.camera.camera2.interop.Camera2CameraInfo.from(camera.cameraInfo)
                val size=info.getCameraCharacteristic(android.hardware.camera2.CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE)
                sensorWidthMm=size?.width?.toDouble() ?: 0.0
                sensorHeightMm=size?.height?.toDouble() ?: 0.0
            } catch(_:Exception) { }
            capture=ic
        }catch(e:Exception){status.text="Camera unavailable"}
        finally{binding=false;controlsChanged()}
    }
    fun startPanorama(){
        if(!canStartPanorama)return
        // Anchor the sweep to the heading selected by the photographer.
        startSession()
        if(!active)return // tilted too far to establish the sweep plane
        status.text="Taking first photograph"
        takeFrame(sweepPlan!!.first)
        controlsChanged()
    }
    fun stop(){
        if(!canStop)return
        active=false;assist.visibility=View.GONE
        exportDataset()
    }
    fun undo(){
        if(!canUndo)return
        val i=done.last();done.remove(i);tiles.remove(i)?.recycle();poses.remove(i);tileRotations.remove(i)
        File(directory,"frame-$i.jpg").delete();File(directory,"frame-$i.json").delete()
        undoTarget=i;stableSince=0L;previous=null;active=true;guide.invalidate();controlsChanged()
    }
    fun setMenuOpen(open:Boolean){
        inputPaused=open
        stableSince=0L;previous=null
        if(open)assist.visibility=View.GONE
        // MainActivity refreshes controls after changing the menu.
    }
    fun requestLeave(onLeave:()->Unit){
        if(!canLeave)return
        if(done.isEmpty()){leave();onLeave();return}
        inputPaused=true;stableSince=0L
        android.app.AlertDialog.Builder(host).setTitle("Leave $captureName?")
            .setMessage("Stop to stitch the captured photos, or discard this unfinished capture.")
            .setPositiveButton("Discard"){_,_->leave();onLeave()}
            .setNegativeButton("Stay"){_,_->inputPaused=false}
            .setOnCancelListener{inputPaused=false}
            .show()
    }
    private fun clearCapture(){
        tiles.values.forEach{it.recycle()};tiles.clear();poses.clear();tileRotations.clear();done.clear();targets.clear()
        origin=null;sweepPlan=null;previous=null;stableSince=0L;softSince=0L;undoTarget=-1
        guide.invalidate()
    }
    private fun leave(){
        active=false;entered=false;unregisterSensors()
        provider?.unbindAll();capture=null;provider=null
        // Explicitly cancelled capture: only remove this unprocessed session.
        if(ownsDirectory&&::directory.isInitialized)directory.deleteRecursively()
        ownsDirectory=false
        clearCapture();container.visibility=View.GONE;controlsChanged()
    }
    private fun finishProcessing(message:String,uri:android.net.Uri?){
        active=false;entered=false;unregisterSensors();clearCapture();ownsDirectory=false;provider=null
        container.visibility=View.GONE;processing=false
        controlsChanged();onFinished(message,uri)
    }
    fun resume(){
        resumed=true
        if(entered&&processing)refreshProcessingPresentation()
        else if(entered)registerSensors()
        controlsChanged()
    }
    fun pause(){
        resumed=false
        if(processing)SphereProcessingJob.detach(jobObserver)
        unregisterSensors();stableSince=0L;previous=null
        if(horizontal&&!active)timestamp=0L
        controlsChanged()
    }
    fun destroy(){
        SphereProcessingJob.detach(jobObserver)
        resumed=false;unregisterSensors()
        if(!processing){active=false;entered=false;capture=null;clearCapture()}
    }
    private fun registerSensors(){
        if(sensorsRegistered)return
        val sensor=sensors.getDefaultSensor(Sensor.TYPE_GAME_ROTATION_VECTOR) ?: sensors.getDefaultSensor(Sensor.TYPE_ROTATION_VECTOR)
        if(sensor==null)status.text="Orientation sensor unavailable"
        else sensorsRegistered=sensors.registerListener(this,sensor,SensorManager.SENSOR_DELAY_GAME)
    }
    private fun unregisterSensors(){
        if(sensorsRegistered)sensors.unregisterListener(this)
        sensorsRegistered=false;stableSince=0L;previous=null
    }
    private fun startSession() {
        targets.clear()
        if(horizontal){
            sweepDisplayRotation=windowManager.defaultDisplay.rotation
            val vertical=sweepDisplayRotation==Surface.ROTATION_90||sweepDisplayRotation==Surface.ROTATION_270
            val plan=PanoramaSweepGeometry.plan(floatArrayOf(-sensorRotation[2],-sensorRotation[5],-sensorRotation[8]),vertical)
            if(plan==null){status.text="Point slightly away from straight up/down first";return}
            sweepPlan=plan
            origin=plan.basis
            targets.addAll(plan.targets)
        }else{
            // Preserve Photo Sphere's original fixed gravity-aligned target grid.
            val forward=floatArrayOf(-sensorRotation[2],-sensorRotation[5],0f)
            val n=hypot(forward[0],forward[1]); if(n<0.2f) { status.text="Point toward the horizon first"; return }
            val fx=forward[0]/n; val fy=forward[1]/n
            origin=floatArrayOf(fy,0f,fx,-fx,0f,fy,0f,1f,0f)
            for (pitch in listOf(-90,-45,0,45,90)) {
                val p=Math.toRadians(pitch.toDouble())
                val count=if(abs(pitch)==90) 1 else if(pitch==0) 10 else 8
                for(i in 0 until count) {
                    val a=2*PI*i/count
                    targets.add(floatArrayOf((cos(p)*sin(a)).toFloat(),sin(p).toFloat(),(cos(p)*cos(a)).toFloat()))
                }
            }
        }
        directory = File(host.getExternalFilesDir(null) ?: filesDir, (if(horizontal)"panorama-" else "sphere-")+System.currentTimeMillis()).apply { mkdirs() }
        ownsDirectory=true
        if(horizontal)File(directory,"capture.json").writeText(JSONObject()
            .put("mode",if(sweepPlan!!.vertical)"vertical_panorama" else "horizontal_panorama")
            .put("targetCount",targets.size).put("firstTarget",sweepPlan!!.first)
            .put("stepDegrees",PanoramaSweepGeometry.STEP_DEGREES).toString())
        previous=null; stableSince=0L
        active=true
    }
    private fun isEligibleTarget(i:Int):Boolean {
        if(i in done)return false
        if(!horizontal)return true
        return sweepPlan?.eligible(i,done)==true
    }
    override fun onAccuracyChanged(sensor:Sensor?,accuracy:Int) {}
    override fun onSensorChanged(event:SensorEvent) {
        val firstOrientation=timestamp==0L
        SensorManager.getRotationMatrixFromVector(sensorRotation,event.values)
        timestamp=event.timestamp
        if(firstOrientation && horizontal && entered)controlsChanged()
        if(!entered||!resumed||processing||inputPaused)return
        if(preview.previewStreamState.value!=PreviewView.StreamState.STREAMING){stableSince=0L;return}
        if(!horizontal&&origin==null&&capture!=null)startSession()
        val b=origin ?: return
        val world=floatArrayOf(-sensorRotation[2],-sensorRotation[5],-sensorRotation[8])
        current=FloatArray(3){ j -> b[j]*world[0]+b[3+j]*world[1]+b[6+j]*world[2] }
        val old=previous; previous=current.copyOf()
        nearest=targets.indices.filter { isEligibleTarget(it) }.minByOrNull { distance(current,targets[it]) } ?: -1
        angle=if(nearest>=0) distance(current,targets[nearest]) else 180.0
        guide.invalidate()
        if(!active || busy) { assist.visibility=View.GONE;return }
        if(undoTarget>=0){
            if(distance(current,targets[undoTarget])<6.0){assist.visibility=View.VISIBLE;assist.text="MOVE";status.text="${done.size}/${targets.size}";return}
            undoTarget=-1;stableSince=0L
        }
        if(nearest<0) { active=false; exportDataset(); return }
        val target=targets[nearest]
        val w=FloatArray(3){j->b[j*3]*target[0]+b[j*3+1]*target[1]+b[j*3+2]*target[2]}
        val tx=sensorRotation[0]*w[0]+sensorRotation[3]*w[1]+sensorRotation[6]*w[2]
        val ty=sensorRotation[1]*w[0]+sensorRotation[4]*w[1]+sensorRotation[7]*w[2]
        val dr=windowManager.defaultDisplay.rotation
        val sx=when(dr){Surface.ROTATION_90 -> -ty;Surface.ROTATION_180 -> -tx;Surface.ROTATION_270 -> ty;else -> tx}
        val sy=when(dr){Surface.ROTATION_90 -> tx;Surface.ROTATION_180 -> -ty;Surface.ROTATION_270 -> -tx;else -> ty}
        val prompt=if(angle<3) "HOLD" else if(horizontal && abs(current[1])>sin(Math.toRadians(3.0))) if(sweepPlan?.vertical==true) "KEEP IN LINE" else "LEVEL" else if(angle>90) "TURN ↻" else if(abs(sx)>abs(sy)) if(sx>0) "RIGHT →" else "← LEFT" else if(sy>0) "↑ UP" else "↓ DOWN"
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
        val captureRotation=if(horizontal)sweepDisplayRotation else windowManager.defaultDisplay.rotation
        ic.targetRotation=captureRotation
        val file=File(directory,"frame-$i.jpg")
        ic.takePicture(ImageCapture.OutputFileOptions.Builder(file).build(),ContextCompat.getMainExecutor(host),object:ImageCapture.OnImageSavedCallback {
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
                if(horizontal && i==sweepPlan?.first && done.isEmpty()){
                    active=false;clearCapture()
                    if(ownsDirectory)directory.deleteRecursively()
                    ownsDirectory=false
                    status.text="Press the shutter to retry panorama"
                }
                busy=false; guide.invalidate()
                if(done.size==targets.size && active && entered && !host.isDestroyed && !host.isFinishing) { active=false; exportDataset() }
            }
            override fun onError(exception:ImageCaptureException) {
                if(horizontal && i==sweepPlan?.first && done.isEmpty()){
                    active=false;clearCapture()
                    if(ownsDirectory)directory.deleteRecursively()
                    ownsDirectory=false
                    status.text="Press the shutter to retry panorama"
                }else status.text="Capture failed; try again"
                busy=false
            }
        })
    }
    private fun exportDataset() {
        if(done.isEmpty() || processing)return
        processing=true
        ownsDirectory=false // the app-scoped job now owns the captured files
        SphereProcessingJob.capture(host.applicationContext,directory,horizontal,returnMode)
        observeProcessing()
    }

}
