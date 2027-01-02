package ca.pwalker.ultratone

import android.Manifest
import android.content.ContentValues
import android.content.Intent
import android.content.pm.PackageManager
import android.content.res.ColorStateList
import android.graphics.Bitmap
import android.graphics.Canvas
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CaptureRequest
import android.graphics.BitmapFactory
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.RectF
import android.graphics.drawable.GradientDrawable
import android.net.Uri
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.provider.MediaStore
import android.util.Size
import android.view.Gravity
import android.view.GestureDetector
import android.view.MotionEvent
import android.view.ScaleGestureDetector
import android.view.View
import android.view.ViewGroup
import android.widget.FrameLayout
import android.widget.ImageButton
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.ProgressBar
import android.widget.PopupWindow
import android.widget.ScrollView
import android.widget.EditText
import android.widget.SeekBar
import android.widget.TextView
import androidx.activity.ComponentActivity
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.Camera
import androidx.camera.core.AspectRatio
import androidx.camera.core.CameraInfo
import androidx.camera.core.CameraSelector
import androidx.camera.core.ExperimentalZeroShutterLag
import androidx.camera.core.FocusMeteringAction
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageCapture
import androidx.camera.core.ImageCaptureException
import androidx.camera.core.ImageProxy
import androidx.camera.core.MeteringPointFactory
import androidx.camera.core.Preview
import androidx.camera.core.ZoomState
import androidx.camera.camera2.interop.Camera2CameraControl
import androidx.camera.camera2.interop.Camera2Interop
import androidx.camera.camera2.interop.Camera2CameraInfo
import androidx.camera.camera2.interop.CaptureRequestOptions
import androidx.camera.camera2.interop.ExperimentalCamera2Interop
import androidx.camera.extensions.ExtensionMode
import androidx.camera.extensions.ExtensionsManager
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import androidx.exifinterface.media.ExifInterface
import androidx.lifecycle.Observer
import java.nio.ByteBuffer
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import kotlin.math.sqrt

class MainActivity : ComponentActivity() {
    private companion object {
        const val MAX_LONG_EXPOSURE_MILLIS = 30_000L
        const val LONG_EXPOSURE_TICK_MILLIS = 100L
    }

    private lateinit var previewView: PreviewView
    private lateinit var processedPreviewView: ImageView
    private lateinit var imageView: ImageView
    private lateinit var status: TextView
    private lateinit var topBar: LinearLayout
    private lateinit var longExposureHint: TextView
    private lateinit var exposureRow: LinearLayout
    private lateinit var exposure: SeekBar
    private lateinit var exposureLabel: TextView
    private lateinit var detailMergeButton: TextView
    private lateinit var bokehButton: TextView
    private lateinit var nightEnhancementButton: TextView
    private lateinit var creativeEffectsRow: LinearLayout
    private val creativeEffectButtons = mutableMapOf<String, TextView>()
    private lateinit var focusIndicator: FocusReticleView
    private var exposureRange = 0..0
    @Volatile private var multiFrameDetailEnabled = false
    @Volatile private var ultraHdrEnabled = true
    private lateinit var ultraHdrButton: TextView
    private lateinit var photoQualityRow: LinearLayout
    private var ultraHdrAvailable = false
    private var ultraHdrBound = false
    private val rejectedUltraHdrCameras = mutableSetOf<String>()
    // Validate each new encoder/output shape with a real decode. Repeated
    // direct saves still validate every JPEG/R image boundary and its MPF index.
    private val verifiedUltraHdrShapes = java.util.concurrent.ConcurrentHashMap.newKeySet<String>()
    @Volatile private var directUltraHdrSupported = true
    @Volatile private var bokehLevel = 0
    @Volatile private var nightEnhancementEnabled = false
    @Volatile private var infinityFocusEnabled = false
    private var macroFocusEnabled = false
    @Volatile private var sculptEnabled = false
    @Volatile private var glowEnabled = false
    private var helpTour: HelpTour? = null
    private var helpPrompt: android.app.AlertDialog? = null
    private var guideDialog: android.app.AlertDialog? = null
    private var supportDialog: android.app.AlertDialog? = null
    private lateinit var helpButtons: LinearLayout
    private lateinit var moreMenuPanel: LinearLayout
    @Volatile private var vignetteEnabled = false
    private var infinityFocusSupported = false
    private var manualLensFocusSupported = false
    private var landscapeFocusDistance: Float? = null
    private var moreMenuExpanded = false
    private val focusIndicatorHandler = Handler(Looper.getMainLooper())
    private val hideFocusIndicator = Runnable {
        if (::focusIndicator.isInitialized) focusIndicator.clear()
    }
    private lateinit var cameraExecutor: ExecutorService
    private lateinit var analysisExecutor: ExecutorService
    private lateinit var photoProcessingExecutor: ExecutorService
    private val previewBitmapRetireHandler = Handler(Looper.getMainLooper())
    private val longExposureHandler = Handler(Looper.getMainLooper())
    private var imageCapture: ImageCapture? = null
    private var previewUseCase: Preview? = null
    private var imageAnalysis: ImageAnalysis? = null
    @Volatile private var sensorDepth: SensorDepth? = null
    private val rejectedDepthCameras = mutableSetOf<String>()
    private var cameraProvider: ProcessCameraProvider? = null
    private var extensionsManager: ExtensionsManager? = null
    private var boundCamera: Camera? = null
    private var zoomObserver: Observer<ZoomState>? = null
    private var sourceBitmap: Bitmap? = null
    private var importedExif = emptyMap<String, String>()
    private var renderedBitmap: Bitmap? = null
    private var lastPhotoUri: Uri? = null
    private var processedPreviewBitmap: Bitmap? = null
    private var liveCameraEffect: LiveCameraEffect? = null
    private var livePortraitProcessor: PortraitBlur.StreamProcessor? = null
    private var lastPreviewFrameNanos = 0L
    private var lastLiveDepthGuideNanos = 0L
    private var lastLiveDepthFocusX = Float.NaN
    private var lastLiveDepthFocusY = Float.NaN
    private val liveDepthRefreshIntervalNanos = 125_000_000L
    private var previewCooldownUntilNanos = 0L
    private var livePreviewAvailable = false
    @Volatile private var focusX = 0.5f
    @Volatile private var focusY = 0.5f
    private val styleStrength = 0.75f // Preserve the established rendering strength.
    private var currentZoomRatio = 1f
    // Keep the user's selection separate from CameraX's temporary 1x state on rebind.
    private var requestedZoomRatio = 1f
    @Volatile private var activeMode = ReferenceRenderer.Mode.DAY
    @Volatile private var activeFinish = ReferenceRenderer.Finish.COLOUR
    @Volatile private var lensFacing = CameraSelector.LENS_FACING_BACK
    private var flashMode = ImageCapture.FLASH_MODE_OFF
    private var nightExtensionActive = false
    private var isBusy = false
    private var cameraRebindPending = false
    // Limit queued JPEGs while one full-resolution image is being processed.
    private var pendingPhotoCount = 0
        set(value) {
            val completed = (field - value).coerceAtLeast(0)
            field = value
            repeat(completed) { PhotoProcessingService.complete() }
        }
    private val maxPendingPhotos: Int get() = PhotoQueueBudget.limit(this,
        if (multiFrameDetailEnabled || (activeMode == ReferenceRenderer.Mode.NIGHT &&
            !nightExtensionActive && flashMode == ImageCapture.FLASH_MODE_OFF)) 2 else 1,
        activeMode == ReferenceRenderer.Mode.LONG_EXPOSURE,
        activeMode == ReferenceRenderer.Mode.CLOSE_UP && !infinityFocusEnabled)
    private val queueRefresh = object : Runnable {
        override fun run() {
            if (!isDestroyed && ::shutterButton.isInitialized) refreshShutterAvailability()
            focusIndicatorHandler.postDelayed(this, 2_000L)
        }
    }
    private var statusMessageGeneration = 0
    private val finishButtons = mutableMapOf<ReferenceRenderer.Finish, TextView>()
    private lateinit var flashButton: TextView
    private lateinit var switchCameraButton: TextView
    private val thumbnailExecutor = Executors.newSingleThreadExecutor()
    private var thumbnailGeneration = 0
    private lateinit var infinityFocusButton: TextView
    private lateinit var lutButton: TextView
    private lateinit var coachButton: TextView
    private lateinit var coach: CoachController
    private var lutPopup: PopupWindow? = null
    private var lutList: LinearLayout? = null
    private var lutScroll: ScrollView? = null
    private var lutIntensityLabel: TextView? = null
    private var lutIntensityBar: SeekBar? = null
    private val lutStore by lazy { CubeLutStore(applicationContext) }
    private val lutExecutor = Executors.newSingleThreadExecutor()
    private var lutEntries: List<CubeLutStore.Entry> = emptyList()
    private var lutRequestGeneration = 0
    private var activeLutId: String? = null
    private var activeLutName: String? = null
    @Volatile private var activeLut: CubeLut? = null
    @Volatile private var lutIntensity = 1f
    private lateinit var shadowRecoveryRow: LinearLayout
    private lateinit var shadowRecoveryButton: TextView
    private lateinit var shadowRecoveryBar: SeekBar
    @Volatile private var shadowRecoveryEnabled = false
    @Volatile private var shadowRecoveryStrength = 0.5f
    @Volatile private var nightShadowRecoveryEnabled = true
    @Volatile private var nightShadowRecoveryStrength = 1f
    private lateinit var shutterButton: ImageButton
    private lateinit var thumbnailButton: ImageButton
    private lateinit var zoomRow: LensZoomControl
    private lateinit var sphereSession: SphereCaptureSession
    private lateinit var sphereControls: LinearLayout
    private lateinit var sphereStop: TextView
    private lateinit var sphereUndo: TextView
    private lateinit var panoramaImport: TextView
    private lateinit var sphereRepair: TextView
    private var repairBaseUri:Uri?=null
    private var repairMarks=FloatArray(0)
    private var previousSphereMode=ReferenceRenderer.Mode.DAY
    private val sphereBackCallback=object: androidx.activity.OnBackPressedCallback(false){
        override fun handleOnBackPressed(){ requestSphereBack() }
    }
    private val udisModelPicker=registerForActivityResult(ActivityResultContracts.OpenDocument()){uri ->
        if(uri!=null){
            val app=applicationContext
            Thread {
                val result=runCatching{UdisModelStore.install(app,uri)}
                runOnUiThread{if(!isDestroyed)message(if(result.isSuccess)"UDIS++ "+result.getOrNull()?.label+" installed; enable it in DEV" else "UDIS++ install failed: "+result.exceptionOrNull()?.message)}
            }.start()
        }
    }
    private val sphereZipPicker=registerForActivityResult(ActivityResultContracts.OpenDocument()){uri ->
        if(uri!=null&&!isBusy&&!longExposureHoldActive&&!isSweepMode())
            enterSphereMode(zip=uri)
    }
    private val panoramaPhotoPicker=registerForActivityResult(ActivityResultContracts.PickMultipleVisualMedia(5)){photos ->
        if(photos.isNotEmpty()){
            val selected=photos.distinct()
            if(selected.size !in 2..5){message("Select 2 to 5 overlapping photos")}
            else if(!isBusy&&!longExposureHoldActive){
                if(activeMode==ReferenceRenderer.Mode.LANDSCAPE&&sphereSession.canImportPanorama){
                    moreMenuExpanded=false;updateMoreMenu()
                    sphereSession.importPanorama(selected,previousSphereMode)
                }else if(!isSweepMode())enterSphereMode(ReferenceRenderer.Mode.LANDSCAPE,importPhotos=selected)
            }
        }
    }
    private val repairSpherePicker=registerForActivityResult(ActivityResultContracts.PickVisualMedia()){uri->
        if(uri!=null&&!isBusy&&!longExposureHoldActive&&!isSweepMode()){
            repairBaseUri=uri;repairMarks=FloatArray(0)
            showSphereRepairSelection(uri)
        }else{repairBaseUri=null;repairMarks=FloatArray(0)}
    }
    private val repairPhotosPicker=registerForActivityResult(ActivityResultContracts.PickMultipleVisualMedia(12)){photos->
        val base=repairBaseUri
        val marks=repairMarks
        repairBaseUri=null;repairMarks=FloatArray(0)
        if(base!=null&&photos.isNotEmpty()&&!isBusy&&!longExposureHoldActive&&!isSweepMode()){
            val selected=photos.distinct().filter{it!=base}
            if(selected.size !in 1..12)message("Select 1 to 12 overlapping repair photos, not the Photo Sphere itself")
            else enterSphereMode(repairRequest=SphereRepairImport.Request(base,selected,marks))
        }
    }
    private fun launchSphereRepair(){
        if(!isSweepMode()||activeMode!=ReferenceRenderer.Mode.SPHERE||!sphereSession.canLeave)return
        moreMenuExpanded=false;updateMoreMenu()
        // Use the existing discard confirmation when a capture has started;
        // entering repair never silently deletes captured frames.
        sphereSession.requestLeave{
            leaveSphereMode(previousSphereMode)
            repairSpherePicker.launch(androidx.activity.result.PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly))
        }
    }
    private fun showSphereRepairSelection(uri:Uri){
        setStatusMessage("Loading Photo Sphere",3000L)
        Thread{
            val loaded=runCatching{SphereRepairImport.preview(applicationContext,uri)}
            runOnUiThread{
                if(isDestroyed||isFinishing||repairBaseUri!=uri){loaded.getOrNull()?.bitmap?.recycle();return@runOnUiThread}
                val preview=loaded.getOrElse{
                    repairBaseUri=null
                    message(it.message?:"Cannot open Photo Sphere")
                    return@runOnUiThread
                }
                val marks=SphereRepairMarkView(this,preview)
                val content=LinearLayout(this).apply{
                    orientation=LinearLayout.VERTICAL
                    setPadding(dp(16),dp(12),dp(16),0)
                    addView(TextView(this@MainActivity).apply{
                        text="Black gaps are detected automatically. Tap any damaged area you also want to replace."
                        setTextColor(Color.WHITE);textSize=14f
                    })
                    addView(marks,LinearLayout.LayoutParams(-1,-2).apply{topMargin=dp(12)})
                }
                var next=false
                val dialog=android.app.AlertDialog.Builder(this).setTitle("Repair Photo Sphere")
                    .setView(content)
                    .setPositiveButton("Add photos"){_,_->
                        next=true;repairMarks=marks.selections()
                        repairPhotosPicker.launch(androidx.activity.result.PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly))
                    }.setNeutralButton("Clear",null).setNegativeButton("Cancel",null)
                    .setOnDismissListener{
                        marks.release()
                        if(!next){repairBaseUri=null;repairMarks=FloatArray(0)}
                    }.create()
                dialog.show()
                dialog.getButton(android.app.AlertDialog.BUTTON_NEUTRAL).setOnClickListener{marks.clearMarks()}
            }
        }.start()
    }
    private lateinit var nightCaptureIndicator: LinearLayout
    private lateinit var bottomPanel: LinearLayout
    private lateinit var modeSelector: ModeSelectorView
    private var landscapeModePanel: LinearLayout? = null
    private var landscapeControlSpacer: View? = null
    private lateinit var finishRow: LinearLayout
    private lateinit var captureControls: LinearLayout
    private lateinit var editControls: LinearLayout
    private lateinit var controlOverlay: FrameLayout
    private lateinit var photoFeedbackLayer: FrameLayout
    private lateinit var landscapeActions: LinearLayout
    private lateinit var moreButton: TextView
    private var landscapeControlsActive: Boolean? = null
    private val stitchLayoutGate=StitchLayoutGate()
    private data class LongExposureCaptureContext(
        val zoom: Float,
        val focusX: Float,
        val focusY: Float,
        val facing: Int,
        val strength: Float,
        val finish: ReferenceRenderer.Finish,
        val infinityFocus: Boolean,
        val effects: ReferenceRenderer.Effects,
        val previewSize: Size
    )
    private var longExposureHoldActive = false
    private var longExposureFrameCaptureInFlight = false
    private var longExposureFrameProcessing = false
    private var longExposureFinalizing = false
    private var longExposureStartedAtMs = 0L
    private var previousLongFrameTimestamp = 0L
    private var waitingLongFrame: LongExposureMerger.Frame? = null
    private var longExposureExif = emptyMap<String, String>()
    private var longExposureFrameCount = 0
    private var longExposureAccumulator: LongExposureMerger? = null
    private var longExposureContext: LongExposureCaptureContext? = null
    private val longExposureTicker = object : Runnable {
        override fun run() {
            if (!longExposureHoldActive) return
            val elapsed = SystemClock.elapsedRealtime() - longExposureStartedAtMs
            if (elapsed >= MAX_LONG_EXPOSURE_MILLIS) {
                finishLongExposureHold(limitReached = true)
                return
            }
            updateLongExposureHint()
            longExposureHandler.postDelayed(this, LONG_EXPOSURE_TICK_MILLIS)
        }
    }

    private val requestCamera = registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
        if (granted) startCamera() else if(isSweepMode())requestSphereBack() else message("Camera permission is needed to take photos.")
        if(!isSweepMode())offerTutorial()
    }
    private val choosePhoto = registerForActivityResult(ActivityResultContracts.GetContent()) { uri ->
        if (uri != null) loadUri(uri)
    }

    private val chooseLut = registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri != null) importLut(uri)
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        setTheme(android.R.style.Theme_Material_NoActionBar)
        super.onCreate(savedInstanceState)
        repairBaseUri=savedInstanceState?.getString("sphereRepairBase")?.let(Uri::parse)
        repairMarks=savedInstanceState?.getFloatArray("sphereRepairMarks")?:FloatArray(0)
        cameraExecutor = Executors.newSingleThreadExecutor()
        analysisExecutor = Executors.newSingleThreadExecutor()
        photoProcessingExecutor = PhotoProcessingService.executor
        multiFrameDetailEnabled = getPreferences(MODE_PRIVATE).getBoolean("multi_frame_detail_enabled", false)
        ultraHdrEnabled = getPreferences(MODE_PRIVATE).getBoolean("ultra_hdr_enabled", true)
        bokehLevel = getPreferences(MODE_PRIVATE).getInt("bokeh_level", 0).coerceIn(0, 3)
        nightEnhancementEnabled = getPreferences(MODE_PRIVATE).getBoolean("night_enhancement_enabled", false)
        infinityFocusEnabled = getPreferences(MODE_PRIVATE).getBoolean("infinity_focus_enabled", false)
        sculptEnabled = getPreferences(MODE_PRIVATE).getBoolean("effect_sculpt", false)
        glowEnabled = getPreferences(MODE_PRIVATE).getBoolean("effect_glow", false)
        vignetteEnabled = getPreferences(MODE_PRIVATE).getBoolean("effect_vignette", false)
        shadowRecoveryEnabled = getPreferences(MODE_PRIVATE).getBoolean("shadow_recovery_enabled", false)
        shadowRecoveryStrength = getPreferences(MODE_PRIVATE).getInt("shadow_recovery_strength", 50).coerceIn(0, 100) / 100f
        nightShadowRecoveryEnabled = getPreferences(MODE_PRIVATE).getBoolean("night_shadow_recovery_enabled", true)
        nightShadowRecoveryStrength = getPreferences(MODE_PRIVATE).getInt("night_shadow_recovery_strength", 100).coerceIn(0, 100) / 100f
        lutIntensity = getPreferences(MODE_PRIVATE).getInt("lut_intensity", 100).coerceIn(0, 100) / 100f
        buildScreen()
        restoreLutLibrary()
        onBackPressedDispatcher.addCallback(this,sphereBackCallback)
        val stitch=SphereProcessingJob.current
        if(stitch!=null){
            enterSphereMode(stitch.mode,restore=stitch)
        }else openOrdinaryCamera(offerHelp=true)
    }

    override fun onSaveInstanceState(outState:Bundle){
        super.onSaveInstanceState(outState)
        repairBaseUri?.let{outState.putString("sphereRepairBase",it.toString())}
        outState.putFloatArray("sphereRepairMarks",repairMarks)
    }

    private fun openOrdinaryCamera(offerHelp:Boolean=false){
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
            startCamera()
            if(offerHelp)offerTutorial()
        } else requestCamera.launch(Manifest.permission.CAMERA)
    }

    override fun onConfigurationChanged(newConfig: android.content.res.Configuration) {
        super.onConfigurationChanged(newConfig)
        restorePendingStitchIfNeeded()
        val stitching=::sphereSession.isInitialized&&sphereSession.isProcessing
        if(!stitchLayoutGate.onConfigurationChanged(stitching)){
            // Only the lightweight processing view needs to resize. Never
            // reparent the camera controls or disturb hidden camera surfaces
            // while native stitching is using the full-resolution buffers.
            android.util.Log.i("UltraToneSphere","Display rotated during stitch ${SphereProcessingJob.current?.id}; deferring camera layout")
            sphereSession.refreshProcessingPresentation()
            return
        }
        lutPopup?.dismiss()
        if (::controlOverlay.isInitialized) {
            clearFocusIndicator()
            applyCameraControlLayout(newConfig.orientation == android.content.res.Configuration.ORIENTATION_LANDSCAPE)
            controlOverlay.requestLayout()
            updateLiveLook()
        }
    }

    private fun buildScreen() {
        val root = FrameLayout(this).apply { setBackgroundColor(Color.BLACK) }
        previewView = PreviewView(this).apply {
            // Show the whole camera frame. FILL_CENTER cropped the tall-screen
            // preview, making 1x look close to 2x while saved JPEGs stayed wide.
            scaleType = PreviewView.ScaleType.FIT_CENTER
            implementationMode = PreviewView.ImplementationMode.COMPATIBLE
            translationY = -dp(42).toFloat()
            contentDescription = "Live camera viewfinder. Tap to focus; pinch to zoom."
        }
        liveCameraEffect = LiveCameraEffect.attach(previewView)
        focusIndicator = FocusReticleView(this).apply {
            elevation = dp(4).toFloat()
        }
        imageView = ImageView(this).apply {
            scaleType = ImageView.ScaleType.FIT_CENTER
            translationY = -dp(42).toFloat()
            visibility = View.GONE
            contentDescription = "Selected photo preview"
        }
        processedPreviewView = ImageView(this).apply {
            // Keep the processed fallback preview framed like the saved full frame.
            scaleType = ImageView.ScaleType.FIT_CENTER
            translationY = -dp(42).toFloat()
            visibility = View.GONE
            contentDescription = "Live viewfinder with selected photo processing"
        }
        root.addView(previewView, FrameLayout.LayoutParams(-1, -1))
        root.addView(processedPreviewView, FrameLayout.LayoutParams(-1, -1))
        root.addView(imageView, FrameLayout.LayoutParams(-1, -1))
        photoFeedbackLayer = FrameLayout(this).apply { isClickable = false; isFocusable = false }
        root.addView(photoFeedbackLayer, FrameLayout.LayoutParams(-1, -1))
        root.addView(focusIndicator, FrameLayout.LayoutParams(-1, -1))
        buildNightCaptureIndicator(root)
        val sphereViewfinder=FrameLayout(this).apply {visibility=View.GONE}
        root.addView(sphereViewfinder,FrameLayout.LayoutParams(-1,-1))
        sphereSession=SphereCaptureSession(this,sphereViewfinder,::updateSphereControls,::onSphereFinished)
        previewView.addOnLayoutChangeListener { _, _, _, _, _, _, _, _, _ -> updateLiveLook() }
        updateLiveLook()

        val overlay = FrameLayout(this)
        controlOverlay = overlay
        topBar = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        flashButton = pill("⚡ Off") { cycleFlash() }
        topBar.addView(flashButton, LinearLayout.LayoutParams(dp(76), dp(36)))
        infinityFocusButton = pill("AF") { toggleInfinityFocus() }.apply {
            contentDescription = "Switch to infinity focus with blur disabled"
            isEnabled = false
            alpha = 0.5f
        }
        topBar.addView(infinityFocusButton, LinearLayout.LayoutParams(dp(44), dp(36)).apply { marginStart = dp(6) })
        lutButton = pill("LUT") { if (lutPopup?.isShowing == true) lutPopup?.dismiss() else showLutPopup() }
        topBar.addView(lutButton, LinearLayout.LayoutParams(dp(50), dp(36)).apply { marginStart = dp(6) })
        updateLutButton()
        coachButton = pill("Coach") {
            if (::coach.isInitialized) {
                if (coach.isActive) coach.close() else {
                    moreMenuExpanded = false
                    updateMoreMenu()
                    lutPopup?.dismiss()
                    coach.open()
                }
            }
        }.apply { contentDescription = "Open Camera Coach" }
        topBar.addView(coachButton, LinearLayout.LayoutParams(dp(65), dp(36)).apply { marginStart = dp(6) })
        status = TextView(this).apply {
            textSize = 14f
            gravity = Gravity.CENTER
            setTextColor(Color.WHITE)
            setPadding(dp(12), dp(7), dp(12), dp(7))
            background = rounded(0xcc111216.toInt(), 24)
            visibility = View.GONE
            maxLines = 2
        }
        topBar.addView(status, LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f).apply {
            marginStart = dp(12); marginEnd = dp(12)
        })
        switchCameraButton = pill("↻") { switchCamera() }.apply {
            contentDescription = "Switch between front and rear camera"
        }
        overlay.addView(topBar, FrameLayout.LayoutParams(-1, ViewGroup.LayoutParams.WRAP_CONTENT, Gravity.TOP))
        zoomRow = LensZoomControl(this).apply {
            onZoomChanged = ::selectZoom
            contentDescription = "Camera zoom slider. Yellow marks show lens changes."
        }
        overlay.addView(zoomRow, FrameLayout.LayoutParams(-1, dp(38), Gravity.TOP))
        sphereControls=LinearLayout(this).apply {gravity=Gravity.CENTER;visibility=View.GONE}
        sphereStop=pill("Stop"){sphereSession.stop()}.apply {
            setTextColor(0xffffd28c.toInt())
            contentDescription="Stop capture and stitch photographs"
        }
        sphereUndo=pill("Undo"){sphereSession.undo()}.apply {contentDescription="Undo last photograph"}
        panoramaImport=pill("Import photos"){
            if(sphereSession.canImportPanorama)
                panoramaPhotoPicker.launch(androidx.activity.result.PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly))
        }.apply {contentDescription="Select 2 to 5 overlapping photos to stitch";textSize=12f;visibility=View.GONE}
        sphereRepair=pill("Repair sphere"){launchSphereRepair()}.apply{
            contentDescription="Load an existing Photo Sphere and add repair photos"
            textSize=12f;visibility=View.GONE
        }
        for(button in listOf(sphereStop,sphereUndo,panoramaImport,sphereRepair))sphereControls.addView(button)
        overlay.addView(sphereControls,FrameLayout.LayoutParams(-1,dp(38),Gravity.TOP))

        bottomPanel = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            gravity = Gravity.CENTER
            background = rounded(0xee111216.toInt(), 24)
            setPadding(dp(8), dp(7), dp(8), dp(6))
        }
        val bottom = bottomPanel
        modeSelector=ModeSelectorView(this,ReferenceRenderer.Mode.values().map(::modeName)){index->
            val selected=ReferenceRenderer.Mode.values()[index]
            if(selected!=activeMode)selectMode(selected)
            updateModeButtons()
        }
        bottom.addView(modeSelector,LinearLayout.LayoutParams(-1,dp(62)))

        finishRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER
            setPadding(0, 0, 0, dp(2))
        }
        ReferenceRenderer.Finish.values().forEach { finish ->
            val label = if (finish == ReferenceRenderer.Finish.COLOUR) "Colour" else "B&W"
            val item = pill(label) { selectFinish(finish) }
            finishButtons[finish] = item
            finishRow.addView(item, LinearLayout.LayoutParams(dp(88), dp(30)).apply {
                marginStart = dp(4); marginEnd = dp(4)
            })
        }
        bottom.addView(finishRow)

        exposureRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            visibility = View.GONE
        }
        exposureLabel = TextView(this).apply {
            text = "EV 0.0"
            textSize = 12f
            setTextColor(0xffd4d4d8.toInt())
        }
        exposureRow.addView(exposureLabel, LinearLayout.LayoutParams(dp(52), ViewGroup.LayoutParams.WRAP_CONTENT))
        exposure = SeekBar(this).apply {
            max = 20
            progress = 10
            setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
                override fun onProgressChanged(bar: SeekBar?, value: Int, fromUser: Boolean) {
                    if (!fromUser || exposureRange.first > exposureRange.last) return
                    val index = (exposureRange.first + value).coerceAtMost(exposureRange.last)
                    val step = boundCamera?.cameraInfo?.exposureState?.exposureCompensationStep?.toFloat() ?: 0f
                    exposureLabel.text = "EV ${"%.1f".format(index * step)}"
                    boundCamera?.cameraControl?.setExposureCompensationIndex(index)
                }
                override fun onStartTrackingTouch(bar: SeekBar?) = Unit
                override fun onStopTrackingTouch(bar: SeekBar?) = Unit
            })
        }
        exposureRow.addView(exposure, LinearLayout.LayoutParams(0, dp(36), 1f))

        detailMergeButton = pill("") { toggleMultiFrameDetail() }.apply {
            visibility = View.GONE
            textSize = 12f
            maxLines = 1
            contentDescription = "Photo stack, two-frame deblur. Off"
        }
        updateDetailMergeButton()

        ultraHdrButton = pill("Ultra HDR") { toggleUltraHdr() }.apply {
            visibility = View.GONE
            textSize = 11f
            maxLines = 1
        }
        updateUltraHdrButton()

        bokehButton = pill("") { cycleBokeh() }.apply {
            textSize = 12f
            maxLines = 1
            contentDescription = "Bokeh strength, Normal"
        }
        updateBokehButton()

        nightEnhancementButton = pill("") { toggleNightEnhancement() }.apply {
            visibility = View.GONE
            textSize = 12f
            maxLines = 1
            contentDescription = "Night-only low-light enhancement. Off"
        }
        updateNightEnhancementButton()

        creativeEffectsRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER
            visibility = View.GONE
        }
        listOf("glow", "vignette", "sculpt").forEach { effect ->
            val button = pill(effectLabel(effect)) { toggleCreativeEffect(effect) }.apply {
                textSize = 11f
                maxLines = 1
                contentDescription = "${effectLabel(effect)} effect, off"
            }
            creativeEffectButtons[effect] = button
            creativeEffectsRow.addView(button, LinearLayout.LayoutParams(0, dp(30), 1f).apply {
                marginStart = dp(2); marginEnd = dp(2)
            })
        }
        updateCreativeEffectButtons()

        shadowRecoveryRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            visibility = View.GONE
        }
        shadowRecoveryButton = pill("Shadow recovery") { toggleShadowRecovery() }.apply {
            textSize = 11f
            maxLines = 2
        }
        shadowRecoveryRow.addView(shadowRecoveryButton, LinearLayout.LayoutParams(dp(116), dp(32)))
        shadowRecoveryBar = SeekBar(this).apply {
            max = 100
            progress = (shadowRecoveryStrength * 100f).toInt()
            contentDescription = "Shadow recovery strength"
            setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
                override fun onProgressChanged(bar: SeekBar?, progress: Int, fromUser: Boolean) {
                    if (!fromUser) return
                    if (activeMode == ReferenceRenderer.Mode.NIGHT) nightShadowRecoveryStrength = progress / 100f
                    else shadowRecoveryStrength = progress / 100f
                    updateShadowRecoveryControls()
                    updateLiveLook()
                }
                override fun onStartTrackingTouch(bar: SeekBar?) = Unit
                override fun onStopTrackingTouch(bar: SeekBar?) {
                    getPreferences(MODE_PRIVATE).edit().putInt(
                        if (activeMode == ReferenceRenderer.Mode.NIGHT) "night_shadow_recovery_strength" else "shadow_recovery_strength",
                        (selectedShadowStrength() * 100f + 0.5f).toInt()).apply()
                    sourceBitmap?.let { renderImported(it) }
                }
            })
        }
        shadowRecoveryRow.addView(shadowRecoveryBar, LinearLayout.LayoutParams(0, dp(32), 1f))
        updateShadowRecoveryControls()

        captureControls = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(0, dp(2), 0, 0)
        }
        thumbnailButton = ImageButton(this).apply {
            contentDescription = "View UltraTone photos"
            background = rounded(0xff33353a.toInt(), 12)
            scaleType = ImageView.ScaleType.CENTER_CROP
            setImageResource(android.R.drawable.ic_menu_gallery)
            setOnClickListener {
                if(isSweepMode() && (sphereSession.isProcessing||sphereSession.isCapturing))return@setOnClickListener
                startActivity(Intent(this@MainActivity, AlbumActivity::class.java))
            }
        }
        captureControls.addView(thumbnailButton, LinearLayout.LayoutParams(dp(42), dp(42)))
        captureControls.addView(View(this), LinearLayout.LayoutParams(0, 1, 1f))
        shutterButton = ImageButton(this).apply {
            contentDescription = "Take photo with the selected ${if (activeFinish == ReferenceRenderer.Finish.COLOUR) "colour" else "black and white"} style"
            background = rounded(Color.WHITE, 50)
            setImageDrawable(null)
            setPadding(dp(6), dp(6), dp(6), dp(6))
            foreground = roundedStroke(0x00000000, Color.WHITE, 3, 50)
            setOnTouchListener { view, event ->
                if (activeMode == ReferenceRenderer.Mode.LONG_EXPOSURE || longExposureHoldActive) {
                    when (event.actionMasked) {
                        MotionEvent.ACTION_DOWN -> {
                            view.animate().scaleX(0.88f).scaleY(0.88f).setDuration(75L).start()
                            performHapticFeedback(android.view.HapticFeedbackConstants.CONTEXT_CLICK)
                            startLongExposureHold()
                        }
                        MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                            view.animate().scaleX(1f).scaleY(1f).setDuration(130L).start()
                            finishLongExposureHold()
                        }
                    }
                    true
                } else {
                    when (event.actionMasked) {
                        MotionEvent.ACTION_DOWN -> view.animate().scaleX(0.88f).scaleY(0.88f).setDuration(75L).start()
                        MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> view.animate().scaleX(1f).scaleY(1f).setDuration(130L).start()
                    }
                    false
                }
            }
            setOnClickListener {
                performHapticFeedback(android.view.HapticFeedbackConstants.CONTEXT_CLICK)
                capture()
            }
        }
        captureControls.addView(shutterButton, LinearLayout.LayoutParams(dp(64), dp(64)))
        captureControls.addView(View(this), LinearLayout.LayoutParams(0, 1, 1f))
        moreButton = pill("More") {
            moreMenuExpanded = !moreMenuExpanded
            updateMoreMenu()
        }
        captureControls.addView(moreButton, LinearLayout.LayoutParams(dp(54), dp(36)))
        bottom.addView(captureControls)

        editControls = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER
            visibility = View.GONE
        }
        editControls.addView(pill("Camera") { showCamera() }, LinearLayout.LayoutParams(0, dp(44), 1f))
        editControls.addView(pill("Save") { savePhoto() }, LinearLayout.LayoutParams(0, dp(44), 1f))
        editControls.addView(pill("Choose another") { choosePhoto.launch("image/*") }, LinearLayout.LayoutParams(0, dp(44), 1f))
        bottom.addView(editControls)
        moreMenuPanel = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            gravity = Gravity.CENTER
            background = rounded(0xee111216.toInt(), 20)
            setPadding(dp(10), dp(8), dp(10), dp(8))
            elevation = dp(8).toFloat()
            isClickable = true // Consume gaps and padding instead of focusing the preview behind the menu.
            visibility = View.GONE
        }
        moreMenuPanel.addView(exposureRow)
        moreMenuPanel.addView(shadowRecoveryRow, LinearLayout.LayoutParams(-1, dp(36)).apply {
            topMargin = dp(2); bottomMargin = dp(2)
        })
        photoQualityRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            addView(detailMergeButton, LinearLayout.LayoutParams(0,dp(32),1f))
            addView(ultraHdrButton, LinearLayout.LayoutParams(0,dp(32),1f).apply { marginStart=dp(4) })
        }
        moreMenuPanel.addView(photoQualityRow, LinearLayout.LayoutParams(-1,dp(32)).apply {
            topMargin=dp(2); bottomMargin=dp(2)
        })
        moreMenuPanel.addView(bokehButton, LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, dp(32)
        ).apply { topMargin = dp(2); bottomMargin = dp(2) })
        moreMenuPanel.addView(nightEnhancementButton, LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, dp(32)
        ).apply { topMargin = dp(2); bottomMargin = dp(2) })
        moreMenuPanel.addView(creativeEffectsRow, LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, dp(32)
        ).apply { topMargin = dp(2); bottomMargin = dp(2) })
        helpButtons = LinearLayout(this).apply {
            addView(pill("User guide") { showUserGuide() }.apply { textSize = 10f }, LinearLayout.LayoutParams(0, dp(26), 1f).apply { marginEnd = dp(6) })
            addView(pill("Quick tutorial") { startTutorial() }.apply { textSize = 10f }, LinearLayout.LayoutParams(0, dp(26), 1f))
        }

        moreMenuPanel.addView(helpButtons, LinearLayout.LayoutParams(-1, dp(26)).apply { topMargin = dp(6) })
        moreMenuPanel.addView(pill("Support UltraTone") { showSupportDialog() }.apply {
            textSize = 10f
            contentDescription = "Support UltraTone with an optional PayPal donation"
        }, LinearLayout.LayoutParams(-1, dp(26)).apply { topMargin = dp(4) })
        moreMenuPanel.addView(pill("DEV"){showSphereDev()}.apply {
            textSize=10f
            contentDescription="Developer tools"
        },LinearLayout.LayoutParams(-1,dp(26)).apply{topMargin=dp(4)})
        overlay.addView(bottom, FrameLayout.LayoutParams(-1, ViewGroup.LayoutParams.WRAP_CONTENT))
        bottomPanel.addOnLayoutChangeListener { _, _, top, _, bottom, _, _, _, _ ->
            if (resources.configuration.orientation != android.content.res.Configuration.ORIENTATION_LANDSCAPE) {
                val statusLp = status.layoutParams as? FrameLayout.LayoutParams
                val statusMargin = bottom - top + dp(18)
                if (statusLp != null && statusLp.bottomMargin != statusMargin) {
                    statusLp.bottomMargin = statusMargin
                    status.layoutParams = statusLp
                }
                val lp = moreMenuPanel.layoutParams as? FrameLayout.LayoutParams
                val margin = bottom - top + dp(24)
                if (lp != null && lp.bottomMargin != margin) {
                    lp.bottomMargin = margin
                    moreMenuPanel.layoutParams = lp
                }
            }
        }
        overlay.addView(moreMenuPanel)
        longExposureHint = TextView(this).apply {
            textSize = 24f
            gravity = Gravity.CENTER
            setTextColor(0xcfffffff.toInt())
            setShadowLayer(dp(3).toFloat(), 0f, dp(1).toFloat(), Color.BLACK)
            visibility = View.GONE
            isClickable = false
            isFocusable = false
            elevation = dp(7).toFloat()
        }
        overlay.addView(longExposureHint, FrameLayout.LayoutParams(
            ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT, Gravity.CENTER
        ))
        landscapeActions = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            gravity = Gravity.CENTER
            visibility = View.GONE
        }
        overlay.addView(landscapeActions, FrameLayout.LayoutParams(
            ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT, Gravity.START or Gravity.BOTTOM
        ).apply { marginStart = dp(66); bottomMargin = dp(12) })
        coach = CoachController(this, root, overlay, previewView,
            frameRect = { fitCenterContentRect(previewView.width, previewView.height, previewContentAspectRatio()) },
            mode = { activeMode.name },
            eligible = { !isSweepMode() && previewView.visibility == View.VISIBLE && !isBusy &&
                !longExposureHoldActive && PhotoProcessingService.pendingCount == 0 && !moreMenuExpanded },
            onActiveChanged = { active ->
                coachButton.setTextColor(if (active) 0xffffd28c.toInt() else 0xfff2f2f4.toInt())
                coachButton.contentDescription = if (active) "Close Camera Coach" else "Open Camera Coach"
            })
        applyCameraControlLayout(resources.configuration.orientation == android.content.res.Configuration.ORIENTATION_LANDSCAPE)
        root.addView(overlay, FrameLayout.LayoutParams(-1, -1))
        ViewCompat.setOnApplyWindowInsetsListener(root) { _, insets ->
            val bars = insets.getInsets(WindowInsetsCompat.Type.systemBars())
            overlay.setPadding(bars.left, bars.top + dp(8), bars.right, bars.bottom + dp(8))
            insets
        }
        updateModeButtons()
        updateFinishButtons()
        attachPreviewGestures()
        setContentView(root)
        ViewCompat.requestApplyInsets(root)
    }

    private fun applyCameraControlLayout(landscape: Boolean) {
        if (!::zoomRow.isInitialized || !::bottomPanel.isInitialized || !::landscapeActions.isInitialized) return
        // Lower portrait framing by 24dp to clear the zoom rail. Keep all
        // preview surfaces aligned; focus and Polaroid feedback use their coordinates.
        val previewOffset = -dp(if (landscape) 42 else 18).toFloat()
        previewView.translationY = previewOffset
        processedPreviewView.translationY = previewOffset
        imageView.translationY = previewOffset
        (topBar.layoutParams as FrameLayout.LayoutParams).apply {
            marginEnd = if (landscape) 0 else dp(54)
            topBar.layoutParams = this
        }
        zoomRow.setVertical(landscape)
        landscapeActions.visibility = if (landscape) View.VISIBLE else View.GONE
        zoomRow.layoutParams = if (landscape) {
            FrameLayout.LayoutParams(dp(48), dp(250), Gravity.START or Gravity.CENTER_VERTICAL).apply {
                marginStart = dp(12)
            }
        } else {
            FrameLayout.LayoutParams(-1, dp(38), Gravity.TOP).apply { topMargin = dp(52) }
        }
        if(::sphereControls.isInitialized){
            sphereControls.orientation=if(landscape)LinearLayout.VERTICAL else LinearLayout.HORIZONTAL
            sphereControls.layoutParams=if(landscape)
                FrameLayout.LayoutParams(dp(76),dp(if(activeMode==ReferenceRenderer.Mode.SPHERE)148 else 104),Gravity.START or Gravity.CENTER_VERTICAL).apply{marginStart=dp(12)}
            else FrameLayout.LayoutParams(-1,dp(38),Gravity.TOP).apply{topMargin=dp(52);marginStart=dp(12);marginEnd=dp(12)}
            for(button in listOf(sphereStop,sphereUndo,panoramaImport,sphereRepair))
                button.layoutParams=if(landscape&&(button===panoramaImport||button===sphereRepair))LinearLayout.LayoutParams(-1,dp(42))
                else if(landscape)LinearLayout.LayoutParams(-1,0,1f).apply{topMargin=dp(3);bottomMargin=dp(3)}
                else LinearLayout.LayoutParams(0,-1,1f).apply{marginStart=dp(3);marginEnd=dp(3)}
        }
        if(::sphereSession.isInitialized)sphereSession.layout(landscape,previewOffset)
        bottomPanel.layoutParams = if (landscape) {
            FrameLayout.LayoutParams(dp(148), ViewGroup.LayoutParams.MATCH_PARENT, Gravity.END or Gravity.CENTER_VERTICAL).apply {
                marginEnd = dp(12)
            }
        } else {
            FrameLayout.LayoutParams(-1, ViewGroup.LayoutParams.WRAP_CONTENT, Gravity.BOTTOM or Gravity.CENTER_HORIZONTAL).apply {
                bottomMargin = dp(12)
            }
        }
        if (::moreMenuPanel.isInitialized) {
            moreMenuPanel.layoutParams = if (landscape) {
                FrameLayout.LayoutParams(dp(250), ViewGroup.LayoutParams.WRAP_CONTENT, Gravity.START or Gravity.CENTER_VERTICAL).apply {
                    marginStart = dp(72)
                    bottomMargin = dp(20)
                }
            } else {
                FrameLayout.LayoutParams(-1, ViewGroup.LayoutParams.WRAP_CONTENT, Gravity.BOTTOM or Gravity.CENTER_HORIZONTAL).apply {
                    leftMargin = dp(12)
                    rightMargin = dp(12)
                    bottomMargin = bottomPanel.height.takeIf { landscapeControlsActive == false && it > 0 }?.plus(dp(24)) ?: dp(164)
                }
            }
        }
        if (::coach.isInitialized) coach.layout(landscape)
        applyStatusPlacement(landscape)
        updateLongExposureHint()
        applyControlSizing(landscape)
        updateSphereControls()
    }

    private fun applyStatusPlacement(landscape: Boolean) {
        if (!::status.isInitialized || !::topBar.isInitialized || !::controlOverlay.isInitialized) return
        (status.parent as? ViewGroup)?.removeView(status)
        if (landscape) {
            controlOverlay.addView(status, FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT,
                Gravity.BOTTOM or Gravity.CENTER_HORIZONTAL
            ).apply { bottomMargin = dp(12) })
        } else {
            // The extra Coach control must not compress capture/save messages.
            controlOverlay.addView(status, FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT,
                Gravity.BOTTOM or Gravity.CENTER_HORIZONTAL
            ).apply { bottomMargin = bottomPanel.height.takeIf { it > 0 }?.plus(dp(18)) ?: dp(160) })
        }
    }

    private fun buildNightCaptureIndicator(root: FrameLayout) {
        nightCaptureIndicator = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            gravity = Gravity.CENTER
            setPadding(dp(14), dp(14), dp(14), dp(14))
            background = rounded(0xdd111216.toInt(), 50)
            visibility = View.GONE
            elevation = dp(6).toFloat()
        }
        val spinner = ProgressBar(this).apply {
            isIndeterminate = true
            indeterminateTintList = ColorStateList.valueOf(0xffffc857.toInt())
        }
        nightCaptureIndicator.addView(spinner, LinearLayout.LayoutParams(dp(44), dp(44)))
        root.addView(nightCaptureIndicator, FrameLayout.LayoutParams(
            ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT, Gravity.CENTER
        ).apply { topMargin = -dp(34) })
    }

    private fun setNightCaptureActive(active: Boolean) {
        if (!::nightCaptureIndicator.isInitialized) return
        nightCaptureIndicator.visibility = if (active) View.VISIBLE else View.GONE
    }

    private fun setNightCaptureProgress(frame: Int, total: Int) {
        // The centered spinner communicates the multi-frame capture without covering the viewfinder.
    }

    private fun attachPreviewGestures() {
        val zoomDetector = ScaleGestureDetector(this, object : ScaleGestureDetector.SimpleOnScaleGestureListener() {
            override fun onScale(detector: ScaleGestureDetector): Boolean {
                val camera = boundCamera ?: return false
                val state = camera.cameraInfo.zoomState.value ?: return false
                selectZoom((currentZoomRatio * detector.scaleFactor).coerceIn(state.minZoomRatio, state.maxZoomRatio))
                return true
            }
        })

        fun attachTapFocus(view: View) {
            val tapDetector = GestureDetector(this, object : GestureDetector.SimpleOnGestureListener() {
                override fun onDown(event: MotionEvent): Boolean = true
                override fun onSingleTapUp(event: MotionEvent): Boolean {
                    focusOnPreview(view, event.rawX, event.rawY)
                    return true
                }
            })
            view.setOnTouchListener { _, event ->
                if(isSweepMode())return@setOnTouchListener true
                zoomDetector.onTouchEvent(event)
                tapDetector.onTouchEvent(event)
                true
            }
        }
        attachTapFocus(previewView)
        attachTapFocus(processedPreviewView)
    }

    private fun focusOnPreview(source: View, screenX: Float, screenY: Float) {
        if (infinityFocusEnabled) return
        if (activeMode == ReferenceRenderer.Mode.LANDSCAPE && landscapeFocusDistance != null) applyManualLensFocus(null)
        // Use a single physical touch location for the ring and camera metering,
        // even when the displayed preview is the processed overlay.
        val previewLocation = IntArray(2)
        previewView.getLocationOnScreen(previewLocation)
        val previewX = screenX - previewLocation[0]
        val previewY = screenY - previewLocation[1]
        if (previewX !in 0f..previewView.width.toFloat() || previewY !in 0f..previewView.height.toFloat()) return
        val sourceAspect = if (source === processedPreviewView) {
            processedPreviewBitmap?.let { it.width.toFloat() / it.height.coerceAtLeast(1) } ?: previewContentAspectRatio()
        } else previewContentAspectRatio()
        val contentRect = fitCenterContentRect(previewView.width, previewView.height, sourceAspect) ?: return
        if (!contentRect.contains(previewX, previewY)) return

        focusX = (previewX / previewView.width.coerceAtLeast(1)).coerceIn(0f, 1f)
        focusY = (previewY / previewView.height.coerceAtLeast(1)).coerceIn(0f, 1f)
        showFocusIndicator(screenX, screenY)
        // Metering, the Bokeh target and the indicator all refer to the same
        // tapped preview coordinate. Do not move any of them using gyro guesses.

        try {
            val point = previewView.meteringPointFactory.createPoint(previewX, previewY, 0.12f)
            val action = FocusMeteringAction.Builder(point)
                .setAutoCancelDuration(5, TimeUnit.SECONDS)
                .build()
            boundCamera?.cameraControl?.startFocusAndMetering(action)
        } catch (_: Exception) { }
        source.performClick()
    }

    private fun previewContentAspectRatio(): Float {
        val info = previewUseCase?.resolutionInfo
        val aspect = if (info != null) {
            val width = info.resolution.width.toFloat().coerceAtLeast(1f)
            val height = info.resolution.height.toFloat().coerceAtLeast(1f)
            if (info.rotationDegrees == 90 || info.rotationDegrees == 270) height / width else width / height
        } else if (resources.configuration.orientation == android.content.res.Configuration.ORIENTATION_LANDSCAPE) {
            4f / 3f
        } else 3f / 4f
        // CameraX can report the stream in sensor orientation even after the
        // display has rotated. Keep the fitted image shape consistent with the
        // visible preview orientation used by PreviewView.
        val landscape = resources.configuration.orientation == android.content.res.Configuration.ORIENTATION_LANDSCAPE
        return if (landscape && aspect < 1f) 1f / aspect
        else if (!landscape && aspect > 1f) 1f / aspect
        else aspect
    }

    private fun fitCenterContentRect(width: Int, height: Int, aspect: Float): RectF? {
        if (width <= 0 || height <= 0 || aspect <= 0f) return null
        val viewAspect = width.toFloat() / height
        return if (viewAspect > aspect) {
            val contentWidth = height * aspect
            val left = (width - contentWidth) / 2f
            RectF(left, 0f, left + contentWidth, height.toFloat())
        } else {
            val contentHeight = width / aspect
            val top = (height - contentHeight) / 2f
            RectF(0f, top, width.toFloat(), top + contentHeight)
        }
    }

    @OptIn(ExperimentalCamera2Interop::class)
    private fun macroCameraId(): String? {
        if (lensFacing != CameraSelector.LENS_FACING_BACK || android.os.Build.VERSION.SDK_INT < 28) return null
        return try {
            val provider = cameraProvider ?: return null
            val selector = CameraSelector.Builder().requireLensFacing(lensFacing).build()
            val logicalId = Camera2CameraInfo.from(provider.getCameraInfo(selector)).cameraId
            val manager = getSystemService(android.hardware.camera2.CameraManager::class.java)
            val logical = manager.getCameraCharacteristics(logicalId)
            // Diopters increase as the nearest focus distance gets closer. Require
            // autofocus and a reported near limit of 10cm or less, not just a wide lens.
            logical.physicalCameraIds.mapNotNull { id ->
                val info = manager.getCameraCharacteristics(id)
                val near = info.get(CameraCharacteristics.LENS_INFO_MINIMUM_FOCUS_DISTANCE) ?: 0f
                val af = info.get(CameraCharacteristics.CONTROL_AF_AVAILABLE_MODES)
                if (near >= 10f && af?.contains(CaptureRequest.CONTROL_AF_MODE_AUTO) == true) id to near else null
            }.maxByOrNull { it.second }?.first
        } catch (_: Exception) { null }
    }

    private fun toggleInfinityFocus() {
        if (isBusy || longExposureHoldActive) return
        val wasMacro = macroFocusEnabled
        when {
            macroFocusEnabled -> { macroFocusEnabled = false; infinityFocusEnabled = false }
            infinityFocusEnabled -> {
                infinityFocusEnabled = false
                macroFocusEnabled = macroCameraId() != null
                if (!macroFocusEnabled) message("No supported close-focusing camera is exposed; using AF.")
            }
            infinityFocusSupported -> infinityFocusEnabled = true
            else -> {
                macroFocusEnabled = macroCameraId() != null
                if (!macroFocusEnabled) message("Infinity and Macro are not supported by this camera.")
            }
        }
        getPreferences(MODE_PRIVATE).edit().putBoolean("infinity_focus_enabled", infinityFocusEnabled).apply()
        clearFocusIndicator()
        updateInfinityFocusButton()
        updateLiveLook()
        if (wasMacro != macroFocusEnabled || activeMode == ReferenceRenderer.Mode.CLOSE_UP) requestCameraRebind()
        else applyInfinityFocus(infinityFocusEnabled)
    }

    private fun updateInfinityFocusSupport(cameraInfo: CameraInfo?) {
        infinityFocusSupported = false
        manualLensFocusSupported = false
        landscapeFocusDistance = null
        try {
            val info = cameraInfo ?: throw IllegalStateException("No active camera")
            val camera2 = Camera2CameraInfo.from(info)
            val minimumDistance = camera2.getCameraCharacteristic(CameraCharacteristics.LENS_INFO_MINIMUM_FOCUS_DISTANCE)
            val capabilities = camera2.getCameraCharacteristic(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES)
            manualLensFocusSupported = minimumDistance != null && minimumDistance > 0f &&
                capabilities?.contains(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES_MANUAL_SENSOR) == true
            // A fixed-focus lens is already at its fixed focal plane and has no AF to override.
            infinityFocusSupported = minimumDistance == 0f || manualLensFocusSupported

            if (manualLensFocusSupported) {
                val focalLength = camera2.getCameraCharacteristic(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)
                    ?.minOrNull()
                val aperture = camera2.getCameraCharacteristic(CameraCharacteristics.LENS_INFO_AVAILABLE_APERTURES)
                    ?.minOrNull()
                val sensorSize = camera2.getCameraCharacteristic(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE)
                if (focalLength != null && aperture != null && sensorSize != null && minimumDistance != null) {
                    val sensorDiagonal = sqrt(sensorSize.width * sensorSize.width + sensorSize.height * sensorSize.height)
                    val circleOfConfusion = sensorDiagonal / 1500f
                    val hyperfocalMm = focalLength * focalLength / (aperture * circleOfConfusion) + focalLength
                    if (hyperfocalMm > 0f) {
                        landscapeFocusDistance = (1000f / hyperfocalMm).coerceIn(0f, minimumDistance)
                    }
                }
            }
        } catch (_: Exception) { }
        if (!infinityFocusSupported && infinityFocusEnabled) {
            infinityFocusEnabled = false
            getPreferences(MODE_PRIVATE).edit().putBoolean("infinity_focus_enabled", false).apply()
        }
        updateInfinityFocusButton()
    }

    private fun updateInfinityFocusButton() {
        if (!::infinityFocusButton.isInitialized) return
        infinityFocusButton.text = when { macroFocusEnabled -> "Macro"; infinityFocusEnabled -> "∞"; else -> "AF" }
        infinityFocusButton.textSize = if (macroFocusEnabled) 11f else 14f
        infinityFocusButton.isEnabled = true
        infinityFocusButton.alpha = 1f
        infinityFocusButton.setTextColor(if (infinityFocusEnabled || macroFocusEnabled) 0xffffd28c.toInt() else 0xfff2f2f4.toInt())
        infinityFocusButton.contentDescription = when {
            macroFocusEnabled -> "Macro camera with autofocus; tap to return to Auto focus"
            infinityFocusEnabled -> "Infinity focus; tap for Macro. Bokeh blur is disabled."
            else -> "Auto focus; tap for Infinity, then Macro"
        }
    }

    private fun applySelectedFocus() {
        when {
            macroFocusEnabled -> applyManualLensFocus(null)
            infinityFocusEnabled -> applyManualLensFocus(0f)
            activeMode == ReferenceRenderer.Mode.LANDSCAPE && landscapeFocusDistance != null ->
                applyManualLensFocus(landscapeFocusDistance)
            else -> applyManualLensFocus(null)
        }
    }

    private fun applyInfinityFocus(enabled: Boolean) {
        val distance = if (enabled) 0f else if (activeMode == ReferenceRenderer.Mode.LANDSCAPE) landscapeFocusDistance else null
        applyManualLensFocus(distance)
    }

    @OptIn(ExperimentalCamera2Interop::class)
    private fun applyManualLensFocus(distanceDiopters: Float?) {
        val camera = boundCamera ?: return
        if (!manualLensFocusSupported) return
        try {
            val control = Camera2CameraControl.from(camera.cameraControl)
            val future = if (distanceDiopters != null) {
                val options = CaptureRequestOptions.Builder()
                    .setCaptureRequestOption(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_OFF)
                    .setCaptureRequestOption(CaptureRequest.LENS_FOCUS_DISTANCE, distanceDiopters)
                    .build()
                control.setCaptureRequestOptions(options)
            } else control.clearCaptureRequestOptions()
            future.addListener({
                try { future.get() } catch (_: Exception) {
                    if (distanceDiopters == 0f && infinityFocusEnabled) runOnUiThread {
                        infinityFocusEnabled = false
                        getPreferences(MODE_PRIVATE).edit().putBoolean("infinity_focus_enabled", false).apply()
                        updateInfinityFocusButton()
                        updateLiveLook()
                        applySelectedFocus()
                        message("Infinity focus could not be applied by this camera.")
                    }
                }
            }, ContextCompat.getMainExecutor(this))
        } catch (_: Exception) {
            if (distanceDiopters == 0f && infinityFocusEnabled) {
                infinityFocusEnabled = false
                getPreferences(MODE_PRIVATE).edit().putBoolean("infinity_focus_enabled", false).apply()
                updateInfinityFocusButton()
                updateLiveLook()
                applySelectedFocus()
                message("Infinity focus could not be applied by this camera.")
            }
        }
    }

    private fun clearFocusIndicator() {
        focusIndicatorHandler.removeCallbacks(hideFocusIndicator)
        if (::focusIndicator.isInitialized) focusIndicator.clear()
    }

    private fun showFocusIndicator(screenX: Float, screenY: Float) {
        focusIndicatorHandler.removeCallbacks(hideFocusIndicator)
        focusIndicator.showAt(screenX, screenY)
        focusIndicatorHandler.postDelayed(hideFocusIndicator, 5_000L)
    }

    private fun startCamera() {
        if(isDestroyed||isFinishing||(::sphereSession.isInitialized&&sphereSession.isProcessing))return
        val future = ProcessCameraProvider.getInstance(this)
        future.addListener({
            if(isDestroyed||isFinishing)return@addListener
            try {
                val provider = future.get()
                cameraProvider = provider
                val ext = ExtensionsManager.getInstanceAsync(this, provider)
                ext.addListener(extensionReady@{
                    if(isDestroyed||isFinishing)return@extensionReady
                    try { extensionsManager = ext.get() } catch (_: Exception) { extensionsManager = null }
                    bindCamera()
                }, ContextCompat.getMainExecutor(this))
            } catch (e: Exception) { message("Could not start camera: ${e.localizedMessage ?: "unsupported camera"}") }
        }, ContextCompat.getMainExecutor(this))
    }

    @OptIn(ExperimentalZeroShutterLag::class, ExperimentalCamera2Interop::class)
    private fun bindCamera() {
        if(::sphereSession.isInitialized&&sphereSession.isProcessing)return
        clearFocusIndicator()
        val provider = cameraProvider ?: return
        if(isSweepMode()){
            if(::sphereSession.isInitialized)sphereSession.bind(provider)
            return
        }
        zoomObserver?.let { boundCamera?.cameraInfo?.zoomState?.removeObserver(it) }
        zoomObserver = null
        val baseSelector = CameraSelector.Builder().requireLensFacing(lensFacing).build()
        val macroId = if (macroFocusEnabled) macroCameraId() else null
        if (macroFocusEnabled && macroId == null) {
            macroFocusEnabled = false
            updateInfinityFocusButton()
            message("Macro camera unavailable; using AF.")
        }
        val extension = when (activeMode) {
            ReferenceRenderer.Mode.DAY -> null
            ReferenceRenderer.Mode.NIGHT -> ExtensionMode.NIGHT
            // Applying OEM bokeh before software depth estimation can erase depth cues
            // and leave a second blurred edge around the selected subject.
            ReferenceRenderer.Mode.CLOSE_UP -> null
            ReferenceRenderer.Mode.SUNSET, ReferenceRenderer.Mode.LONG_EXPOSURE, ReferenceRenderer.Mode.LANDSCAPE, ReferenceRenderer.Mode.SPHERE -> null
        }
        var selector = baseSelector
        var usingExtension = false
        if (macroId == null && extension != null && lensFacing == CameraSelector.LENS_FACING_BACK && flashMode == ImageCapture.FLASH_MODE_OFF) {
            try {
                val manager = extensionsManager
                if (manager != null && manager.isExtensionAvailable(baseSelector, extension)) {
                    selector = manager.getExtensionEnabledCameraSelector(baseSelector, extension)
                    usingExtension = true
                }
            } catch (_: Exception) { }
        }
        try {
            // CameraX extensions support Preview and ImageCapture, not ImageAnalysis.
            // Bind the vendor Night pipeline without analysis so it isn't silently
            // rejected and replaced by our software fallback.
            fun newPreview(): Preview {
                val builder = Preview.Builder().setTargetAspectRatio(AspectRatio.RATIO_4_3)
                macroId?.let { Camera2Interop.Extender(builder).setPhysicalCameraId(it) }
                if (macroId == null && activeMode == ReferenceRenderer.Mode.CLOSE_UP && !infinityFocusEnabled) {
                    val id = Camera2CameraInfo.from(provider.getCameraInfo(baseSelector)).cameraId
                    if (id !in rejectedDepthCameras) {
                        runCatching {
                            val info = getSystemService(android.hardware.camera2.CameraManager::class.java).getCameraCharacteristics(id)
                            SensorDepth.open(info)?.let { stream ->
                                sensorDepth = stream
                                stream.attach(this, builder) {
                                    runOnUiThread {
                                        if (!isDestroyed && sensorDepth === stream) {
                                            rejectedDepthCameras.add(id)
                                            requestCameraRebind()
                                        }
                                    }
                                }
                            }
                        }.onFailure { sensorDepth?.close(); sensorDepth = null }
                    }
                }
                return builder.build().also {
                    previewUseCase = it
                    it.setSurfaceProvider(previewView.surfaceProvider)
                }
            }
            fun newCapture(mode: Int, hdr: Boolean = false): ImageCapture {
                val builder = ImageCapture.Builder()
                    .setTargetAspectRatio(AspectRatio.RATIO_4_3)
                    .setCaptureMode(mode)
                    .setFlashMode(if (activeMode == ReferenceRenderer.Mode.LONG_EXPOSURE) ImageCapture.FLASH_MODE_OFF else flashMode)
                macroId?.let { Camera2Interop.Extender(builder).setPhysicalCameraId(it) }
                StillPhotoQuality.sourceJpegQuality(activeMode)?.let { builder.setJpegQuality(it) }
                if (hdr) builder.setOutputFormat(ImageCapture.OUTPUT_FORMAT_JPEG_ULTRA_HDR)
                return builder.build()
            }
            fun newAnalysis() = ImageAnalysis.Builder()
                .setTargetResolution(Size(320, 240))
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                .also { builder -> macroId?.let { Camera2Interop.Extender(builder).setPhysicalCameraId(it) } }
                .build()

            provider.unbindAll()
            sensorDepth?.close()
            sensorDepth = null
            previewUseCase = null
            var camera: Camera? = null
            var capture: ImageCapture? = null
            var analysis: ImageAnalysis? = null
            var live = false
            var extensionBound = false
            ultraHdrAvailable = false
            ultraHdrBound = false

            if (usingExtension) {
                try {
                    val extensionPreview = newPreview()
                    val extensionCapture = newCapture(ImageCapture.CAPTURE_MODE_MAXIMIZE_QUALITY)
                    camera = provider.bindToLifecycle(this, selector, extensionPreview, extensionCapture)
                    capture = extensionCapture
                    extensionBound = true
                } catch (_: Exception) {
                    provider.unbindAll()
                }
            }

            if (camera == null) {
                val basePreview = newPreview()
                // Request the device's maximum-quality still pipeline for normal photos.
                // Preserve the existing timing of Macro, Night bursts and Long Exposure.
                val baseCaptureMode = StillPhotoQuality.captureMode(
                    activeMode, macroId != null, flashMode == ImageCapture.FLASH_MODE_OFF)
                android.util.Log.d("UltraToneQuality", "capture mode=$activeMode cameraXMode=$baseCaptureMode")
                val hdrCameraId = if (android.os.Build.VERSION.SDK_INT >= 34 &&
                    UltraHdrOutput.eligible(activeMode, macroId != null, stack = false)) {
                    runCatching {
                        val info=provider.getCameraInfo(baseSelector)
                        val id=Camera2CameraInfo.from(info).cameraId
                        if (id !in rejectedUltraHdrCameras &&
                            ImageCapture.OUTPUT_FORMAT_JPEG_ULTRA_HDR in
                            ImageCapture.getImageCaptureCapabilities(info).supportedOutputFormats) id else null
                    }.getOrNull()
                } else null
                ultraHdrAvailable = hdrCameraId != null
                val wantsHdr = ultraHdrEnabled && ultraHdrAvailable && !multiFrameDetailEnabled
                var baseCapture = newCapture(baseCaptureMode, wantsHdr)
                // The GPU shader already grades the live preview on Android 13+.
                // Keep analysis only where it supplies the fallback look or depth map.
                val needsAnalysis = liveCameraEffect == null || (activeMode == ReferenceRenderer.Mode.CLOSE_UP && !infinityFocusEnabled)
                val baseAnalysis = if (needsAnalysis) newAnalysis().also {
                    it.setAnalyzer(analysisExecutor) { proxy -> processPreviewFrame(proxy) }
                } else null
                fun bindBase(candidate: ImageCapture): Camera = if (baseAnalysis != null)
                    provider.bindToLifecycle(this, baseSelector, basePreview, candidate, baseAnalysis)
                else provider.bindToLifecycle(this, baseSelector, basePreview, candidate)
                try {
                    camera = if (wantsHdr) {
                        try {
                            bindBase(baseCapture).also { ultraHdrBound = true }
                        } catch (e: Exception) {
                            // Advertised format may fail with the selected stream combination.
                            android.util.Log.w("UltraToneQuality","Ultra HDR binding failed; retrying standard JPEG",e)
                            hdrCameraId?.let { rejectedUltraHdrCameras.add(it) }
                            ultraHdrAvailable = false
                            provider.unbindAll()
                            baseCapture = newCapture(baseCaptureMode)
                            bindBase(baseCapture)
                        }
                    } else bindBase(baseCapture)
                    capture = baseCapture
                    analysis = baseAnalysis
                    live = baseAnalysis != null
                } catch (_: Exception) {
                    ultraHdrBound = false
                    baseCapture = newCapture(baseCaptureMode)
                    baseAnalysis?.clearAnalyzer()
                    provider.unbindAll()
                    val fallbackPreview = if (sensorDepth != null) {
                        rejectedDepthCameras.add(Camera2CameraInfo.from(provider.getCameraInfo(baseSelector)).cameraId)
                        sensorDepth?.close()
                        sensorDepth = null
                        newPreview()
                    } else basePreview
                    camera = provider.bindToLifecycle(this, baseSelector, fallbackPreview, baseCapture)
                    capture = baseCapture
                }
            }

            imageCapture = capture ?: error("Camera did not provide image capture")
            imageAnalysis = analysis
            boundCamera = camera
            updateInfinityFocusSupport(camera?.cameraInfo)
            applySelectedFocus()
            configureZoomStops(camera?.cameraInfo)
            camera?.cameraInfo?.zoomState?.value?.let { state ->
                // Extensions can have a narrower range. Keep the original selection for
                // returning to a mode that supports it, while applying a valid ratio here.
                camera?.cameraControl?.setZoomRatio(requestedZoomRatio.coerceIn(state.minZoomRatio, state.maxZoomRatio))
            }
            nightExtensionActive = activeMode == ReferenceRenderer.Mode.NIGHT && extensionBound
            updateUltraHdrButton()
            android.util.Log.d("UltraToneQuality", "Ultra HDR active=$ultraHdrBound supported=$ultraHdrAvailable")
            livePreviewAvailable = live
            val rearCameraHasFlash = try { provider.getCameraInfo(baseSelector).hasFlashUnit() } catch (_: Exception) { false }
            flashButton.visibility = if (lensFacing == CameraSelector.LENS_FACING_BACK && rearCameraHasFlash) View.VISIBLE else View.INVISIBLE
            updateFlashButtonAvailability()
            previewView.visibility = View.VISIBLE
            processedPreviewView.visibility = View.GONE
            imageView.visibility = View.GONE
            zoomRow.visibility = View.VISIBLE
            setCaptureControlsVisible(true)
            editControls.visibility = View.GONE
            processedPreviewView.setImageDrawable(null)
            retirePreviewBitmap(processedPreviewBitmap)
            processedPreviewBitmap = null
            observeZoom()
            updateStatus()
        } catch (e: Exception) {
            if (macroFocusEnabled) {
                macroFocusEnabled = false
                updateInfinityFocusButton()
                bindCamera()
                message("Macro camera could not be opened; restored AF.")
                return
            }
            message("Could not configure camera: ${e.localizedMessage ?: "unsupported configuration"}")
        }
    }

    private fun observeZoom() {
        val camera = boundCamera ?: return
        updateExposureControl(exposureRow.visibility == View.VISIBLE)
        val observer = Observer<ZoomState> { state ->
            if (state == null) return@Observer
            currentZoomRatio = state.zoomRatio
            zoomRow.setZoomRatio(state.zoomRatio)
            updateLiveLook()
        }
        zoomObserver = observer
        camera.cameraInfo.zoomState.observe(this, observer)
    }

    /** Map the actual logical-camera range and physical-lens ratios to the zoom slider. */
    private fun configureZoomStops(cameraInfo: androidx.camera.core.CameraInfo?) {
        if (cameraInfo == null) {
            zoomRow.setZoomRange(1f, 1f, emptyList())
            return
        }
        val physicalStops = try {
            cameraInfo.physicalCameraInfos.mapNotNull { info ->
                info.intrinsicZoomRatio.takeIf { it.isFinite() && it > 0f }
            }
        } catch (_: Exception) { emptyList() }
        val state = cameraInfo.zoomState.value
        val min = state?.minZoomRatio ?: 1f
        val max = state?.maxZoomRatio ?: min
        zoomRow.setZoomRange(min, max, physicalStops)
        currentZoomRatio = state?.zoomRatio ?: min
        zoomRow.setZoomRatio(currentZoomRatio)
    }

    private fun updateExposureControl(show: Boolean) {
        if (!show) { exposureRow.visibility = View.GONE; return }
        val state = boundCamera?.cameraInfo?.exposureState
        val range = state?.exposureCompensationRange
        if (range == null || range.lower >= range.upper) {
            exposureRow.visibility = View.GONE
            return
        }
        exposureRange = range.lower..range.upper
        exposure.max = range.upper - range.lower
        val current = state.exposureCompensationIndex.coerceIn(range.lower, range.upper)
        exposure.progress = current - range.lower
        val step = state.exposureCompensationStep.toFloat()
        exposureLabel.text = "EV ${"%.1f".format(current * step)}"
        exposureRow.visibility = View.VISIBLE
    }

    private fun processPreviewFrame(proxy: ImageProxy) {
        val mode = activeMode
        val now = System.nanoTime()
        val effect = liveCameraEffect
        if (effect != null && mode != ReferenceRenderer.Mode.CLOSE_UP) {
            proxy.close()
            return
        }
        val minimumInterval = if (effect != null) 50_000_000L else if (mode == ReferenceRenderer.Mode.CLOSE_UP) 450_000_000L else 150_000_000L
        if (now - lastPreviewFrameNanos < minimumInterval || now < previewCooldownUntilNanos) {
            proxy.close()
            return
        }
        lastPreviewFrameNanos = now
        var styled: Bitmap? = null
        var frameClosed = false
        val focusMoved = lastLiveDepthFocusX.isNaN() || lastLiveDepthFocusY.isNaN() ||
            kotlin.math.abs(focusX - lastLiveDepthFocusX) > 0.01f ||
            kotlin.math.abs(focusY - lastLiveDepthFocusY) > 0.01f
        val refreshLiveDepth = effect != null &&
            (now - lastLiveDepthGuideNanos >= liveDepthRefreshIntervalNanos || focusMoved)
        if (effect != null && !refreshLiveDepth) {
            // The live GPU shader consumes the camera's current frame directly.
            // Only the depth/focus guide needs periodic CPU inference.
            proxy.close()
            return
        }
        if (refreshLiveDepth) {
            // Schedule from inference start, not completion, so model latency does
            // not get added again to the next refresh interval.
            lastLiveDepthGuideNanos = now
            lastLiveDepthFocusX = focusX
            lastLiveDepthFocusY = focusY
        }
        try {
            val plane = proxy.planes.firstOrNull() ?: return
            val buffer: ByteBuffer = plane.buffer.duplicate()
            val width = proxy.width
            val height = proxy.height
            val sampleScale = if (effect != null) minOf(1f, 512f / maxOf(width, height)) else 1f
            val sampleWidth = maxOf(1, (width * sampleScale).toInt())
            val sampleHeight = maxOf(1, (height * sampleScale).toInt())
            val pixels = IntArray(sampleWidth * sampleHeight)
            val pixelStride = plane.pixelStride
            val rowStride = plane.rowStride
            val rowBytes = ByteArray((width - 1) * pixelStride + 4)
            val sampleOffsets = IntArray(sampleWidth) { x -> (x * width / sampleWidth) * pixelStride }
            for (y in 0 until sampleHeight) {
                val sourceY = y * height / sampleHeight
                buffer.position(sourceY * rowStride)
                buffer.get(rowBytes)
                for (x in 0 until sampleWidth) {
                    val offset = sampleOffsets[x]
                    val r = rowBytes[offset].toInt() and 0xff
                    val g = rowBytes[offset + 1].toInt() and 0xff
                    val b = rowBytes[offset + 2].toInt() and 0xff
                    val a = rowBytes[offset + 3].toInt() and 0xff
                    pixels[y * sampleWidth + x] = Color.argb(a, r, g, b)
                }
            }
            val rotation = proxy.imageInfo.rotationDegrees
            // Analysis owns a pixel copy now. Do not hold a camera buffer through
            // depth inference/segmentation waits and stall still-image delivery.
            proxy.close()
            frameClosed = true
            val raw = Bitmap.createBitmap(pixels, sampleWidth, sampleHeight, Bitmap.Config.ARGB_8888)
            val oriented = if (rotation != 0 || lensFacing == CameraSelector.LENS_FACING_FRONT) {
                val transform = Matrix().apply {
                    postRotate(rotation.toFloat())
                    if (lensFacing == CameraSelector.LENS_FACING_FRONT) postScale(-1f, 1f)
                }
                Bitmap.createBitmap(raw, 0, 0, raw.width, raw.height, transform, true).also { if (it !== raw) raw.recycle() }
            } else raw
            if (effect != null) {
                if (infinityFocusEnabled) {
                    oriented.recycle()
                    return
                }
                val processor = livePortraitProcessor ?: PortraitBlur.StreamProcessor(this).also { livePortraitProcessor = it }
                val focus = mapFocusToFrame(
                    focusX, focusY, previewView.width, previewView.height, oriented.width, oriented.height,
                    lensFacing == CameraSelector.LENS_FACING_FRONT
                )
                val guides = processor.createDepthGuide(oriented, focus.first, focus.second, bokehLevel)
                oriented.recycle()
                if (guides != null) {
                    runOnUiThread {
                        if (!isDestroyed && previewView.visibility == View.VISIBLE && activeMode == ReferenceRenderer.Mode.CLOSE_UP && !infinityFocusEnabled) {
                            android.util.Log.d("UltraToneTiming", "guide processing to display ${(System.nanoTime() - now) / 1_000_000} ms")
                            effect.updateDepthGuide(guides.depth, guides.circles, guides.focusDepth)
                        } else {
                            guides.depth.recycle()
                            guides.circles.recycle()
                        }
                    }
                } else {
                    runOnUiThread {
                        if (!isDestroyed && activeMode == ReferenceRenderer.Mode.CLOSE_UP) effect.clearDepthGuide()
                    }
                }
                return
            }
            val colorized = ReferenceRenderer.render(oriented, styleStrength, mode, currentZoomRatio, activeFinish, currentEffects(livePreview = true, mode = mode))
            styled = colorized
            oriented.recycle()
            var output: Bitmap = colorized
            if (mode == ReferenceRenderer.Mode.CLOSE_UP && !infinityFocusEnabled) {
                val segmenter = livePortraitProcessor ?: PortraitBlur.StreamProcessor(this).also { livePortraitProcessor = it }
                val focus = mapFocusToFrame(
                    focusX, focusY, previewView.width, previewView.height, colorized.width, colorized.height,
                    lensFacing == CameraSelector.LENS_FACING_FRONT
                )
                val portrait = segmenter.apply(colorized, focus.first, focus.second, bokehLevel)
                output = portrait.bitmap
                if (output !== colorized) colorized.recycle()
            } else {
                livePortraitProcessor?.close()
                livePortraitProcessor = null
            }
            if (mode != activeMode) {
                output.recycle()
                return
            }
            val display = output
            runOnUiThread {
                if (!isDestroyed && previewView.visibility == View.VISIBLE && mode == activeMode) {
                    val old = processedPreviewBitmap
                    processedPreviewBitmap = display
                    processedPreviewView.setImageBitmap(display)
                    processedPreviewView.visibility = View.VISIBLE
                    if (old !== display) retirePreviewBitmap(old)
                } else if (!display.isRecycled) display.recycle()
            }
            if (output === colorized) styled = null
        } catch (_: Exception) {
            styled?.takeIf { !it.isRecycled }?.recycle()
        } finally {
            if (!frameClosed) proxy.close()
            val processingNanos = System.nanoTime() - now
            // If CPU rendering is already missing its target interval, give the
            // camera and UI threads time between frames instead of running the
            // analysis executor continuously at full load.
            if (effect == null && processingNanos > minimumInterval * 3 / 5) {
                val restNanos = (processingNanos / 2).coerceIn(100_000_000L, 450_000_000L)
                previewCooldownUntilNanos = System.nanoTime() + restNanos
            }
        }
    }

    private fun selectZoom(requested: Float) {
        val state = boundCamera?.cameraInfo?.zoomState?.value ?: return
        requestedZoomRatio = requested.coerceIn(state.minZoomRatio, state.maxZoomRatio)
        boundCamera?.cameraControl?.setZoomRatio(requestedZoomRatio)
    }

    private fun switchCamera() {
        if (::coach.isInitialized) coach.rescan()
        requestedZoomRatio = 1f
        lensFacing = if (lensFacing == CameraSelector.LENS_FACING_BACK) CameraSelector.LENS_FACING_FRONT else CameraSelector.LENS_FACING_BACK
        if (lensFacing == CameraSelector.LENS_FACING_FRONT && activeMode == ReferenceRenderer.Mode.NIGHT) {
            activeMode = ReferenceRenderer.Mode.DAY
            updateModeButtons()
            updateMoreMenu()
        }
        requestCameraRebind()
    }

    private fun updateFlashButtonAvailability() {
        if (!::flashButton.isInitialized) return
        val available = activeMode != ReferenceRenderer.Mode.LONG_EXPOSURE
        flashButton.isEnabled = available
        flashButton.alpha = if (available) 1f else 0.45f
        flashButton.contentDescription = if (available) "Flash: ${flashButton.text}" else "Flash is disabled during manual long exposure"
    }

    private fun cycleFlash() {
        flashMode = when (flashMode) {
            ImageCapture.FLASH_MODE_OFF -> ImageCapture.FLASH_MODE_AUTO
            ImageCapture.FLASH_MODE_AUTO -> ImageCapture.FLASH_MODE_ON
            else -> ImageCapture.FLASH_MODE_OFF
        }
        flashButton.text = when (flashMode) {
            ImageCapture.FLASH_MODE_AUTO -> "⚡ Auto"
            ImageCapture.FLASH_MODE_ON -> "⚡ On"
            else -> "⚡ Off"
        }
        if (cameraProvider != null) requestCameraRebind()
    }

    private fun isSweepMode(mode:ReferenceRenderer.Mode=activeMode)=
        mode==ReferenceRenderer.Mode.SPHERE || mode==ReferenceRenderer.Mode.LANDSCAPE

    private fun selectMode(mode: ReferenceRenderer.Mode) {
        if (longExposureHoldActive) return
        if(isSweepMode()){
            if(mode==activeMode)return
            if(!sphereSession.canLeave){updateModeButtons();return}
            moreMenuExpanded=false;updateMoreMenu()
            sphereSession.requestLeave{if(isSweepMode(mode))enterSphereMode(mode) else leaveSphereMode(mode)}
            return
        }
        if(isSweepMode(mode)){
            if(isBusy){message("Wait for the current capture to finish");return}
            enterSphereMode(mode)
            return
        }
        applyOrdinaryMode(mode)
    }

    private fun applyOrdinaryMode(mode:ReferenceRenderer.Mode){
        if (::coach.isInitialized && mode != activeMode) coach.rescan()
        activeMode = mode
        updateFlashButtonAvailability()
        updateDetailMergeButton()
        updateLiveLook()
        if (mode != ReferenceRenderer.Mode.CLOSE_UP) {
            analysisExecutor.execute { livePortraitProcessor?.close(); livePortraitProcessor = null }
        }
        updateModeButtons()
        updateMoreMenu()
        sourceBitmap?.let { renderImported(it) }
        if (previewView.visibility == View.VISIBLE && cameraProvider != null) requestCameraRebind()
        updateLongExposureHint()
    }

    private fun enterSphereMode(mode:ReferenceRenderer.Mode=ReferenceRenderer.Mode.SPHERE,zip:Uri?=null,
                                restore:SphereProcessingJob.Snapshot?=null,importPhotos:List<Uri>?=null,repairRequest:SphereRepairImport.Request?=null){
        if((isSweepMode()&&sphereSession.entered)||isBusy||longExposureHoldActive)return
        if(restore!=null)previousSphereMode=restore.returnMode
        else if(!isSweepMode())previousSphereMode=activeMode
        activeMode=mode
        lutPopup?.dismiss()
        moreMenuExpanded=false
        sphereBackCallback.isEnabled=true
        clearFocusIndicator()
        zoomObserver?.let{boundCamera?.cameraInfo?.zoomState?.removeObserver(it)}
        zoomObserver=null
        imageAnalysis?.clearAnalyzer()
        cameraProvider?.unbindAll()
        sensorDepth?.close();sensorDepth=null
        imageCapture=null;imageAnalysis=null;previewUseCase=null;boundCamera=null
        livePreviewAvailable=false;nightExtensionActive=false
        cameraRebindPending=false
        analysisExecutor.execute {livePortraitProcessor?.close();livePortraitProcessor=null}
        sourceBitmap=null;renderedBitmap=null
        imageView.setImageDrawable(null);imageView.visibility=View.GONE
        processedPreviewView.setImageDrawable(null);processedPreviewView.visibility=View.GONE
        retirePreviewBitmap(processedPreviewBitmap);processedPreviewBitmap=null
        previewView.visibility=View.INVISIBLE
        status.visibility=View.GONE
        statusMessageGeneration++
        editControls.visibility=View.GONE
        window.addFlags(android.view.WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        setNightCaptureActive(false)
        if(restore!=null){
            sphereSession.restoreProcessing(restore)
        }else if(importPhotos!=null){
            sphereSession.importPanorama(importPhotos,previousSphereMode)
        }else if(repairRequest!=null){
            sphereSession.repairSphere(repairRequest,previousSphereMode)
        }else if(zip==null){
            sphereSession.enter(cameraProvider,mode==ReferenceRenderer.Mode.LANDSCAPE,previousSphereMode)
            if(cameraProvider==null){
                if(ContextCompat.checkSelfPermission(this,Manifest.permission.CAMERA)==PackageManager.PERMISSION_GRANTED)startCamera()
                else requestCamera.launch(Manifest.permission.CAMERA)
            }
        }else sphereSession.reprocess(zip,previousSphereMode)
        updateModeButtons();updateMoreMenu();updateSphereControls()
        updateLongExposureHint()
    }

    private fun requestSphereBack(){
        if(isSweepMode()&&sphereSession.canLeave){
            moreMenuExpanded=false;updateMoreMenu()
            sphereSession.requestLeave{leaveSphereMode(previousSphereMode)}
        }
    }

    private fun leaveSphereMode(mode:ReferenceRenderer.Mode){
        sphereBackCallback.isEnabled=false
        window.clearFlags(android.view.WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        moreMenuExpanded=false
        activeMode=mode
        val landscape=resources.configuration.orientation==android.content.res.Configuration.ORIENTATION_LANDSCAPE
        if(stitchLayoutGate.needsLayoutAfterStitch(landscape,landscapeControlsActive)){
            applyCameraControlLayout(landscape)
            controlOverlay.requestLayout()
        }
        previewView.visibility=View.VISIBLE
        zoomRow.visibility=View.VISIBLE
        infinityFocusButton.visibility=View.VISIBLE
        updateInfinityFocusButton()
        setCaptureControlsVisible(true)
        editControls.visibility=View.GONE
        updateSphereControls()
        applyOrdinaryMode(mode)
        refreshShutterAvailability()
    }

    private fun onSphereFinished(message:String,uri:Uri?){
        if(isDestroyed||isFinishing)return
        leaveSphereMode(previousSphereMode)
        // A recreated activity intentionally did not initialize CameraX
        // during the stitch. Open it only once processing has completed.
        if(cameraProvider==null)openOrdinaryCamera()
        focusIndicatorHandler.removeCallbacks(queueRefresh)
        focusIndicatorHandler.post(queueRefresh)
        if(uri!=null)refreshLatestThumbnail()
        setStatusMessage(message,5_000L)
        // The verified private recovery copy remains viewable if Android
        // could not publish it. No additional engineering menu is needed.
        if(uri?.authority==packageName+".spherefiles"){
            android.app.AlertDialog.Builder(this).setTitle("Image retained")
                .setMessage("Android could not save to the gallery. The completed image is available to view.")
                .setPositiveButton("View"){_,_->
                    val intent=Intent(Intent.ACTION_VIEW).setDataAndType(uri,"image/jpeg")
                        .addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
                    runCatching{startActivity(intent)}.onFailure{setStatusMessage("No image viewer available",4_000L)}
                }
                .setNegativeButton("Close",null).show()
        }
    }

    private fun showSphereDev(){
        val sphere=isSweepMode()
        if(sphere&&!sphereSession.canLeave)return
        moreMenuExpanded=false;updateMoreMenu()
        if(sphere)sphereSession.setMenuOpen(true)
        var chosen=false
        android.app.AlertDialog.Builder(this).setTitle("DEV · Build ${getString(R.string.ultratone_build_number)}")
            .setItems(arrayOf("Reprocess ZIP","Install UDIS++ model ZIP","UDIS++ correction: "+(if(UdisModelStore.enabled(this))"ON" else "OFF"),"UDIS++ model: "+(UdisModelStore.active(this)?.label?:"not installed"))){_,which->
                if(which==3){
                    val installed=UdisModelStore.Variant.values().filter{UdisModelStore.ready(this,it)}
                    if(installed.size<2)message(if(installed.isEmpty())"Install a verified model ZIP" else "Only "+installed[0].label+" is installed")
                    else {
                        val next=installed.first{it!=UdisModelStore.active(this)}
                        UdisModelStore.select(this,next);message("UDIS++ "+next.label+" selected")
                    }
                    return@setItems
                }
                if(which==2){
                    if(UdisModelStore.ready(this)){UdisModelStore.setEnabled(this,!UdisModelStore.enabled(this));message(if(UdisModelStore.enabled(this))"Experimental UDIS++ enabled" else "UDIS++ disabled")}
                    else message("Install the verified UDIS++ model ZIP first")
                    return@setItems
                }
                if(which==1){
                    udisModelPicker.launch(arrayOf("application/zip","application/octet-stream"))
                    return@setItems
                }
                chosen=true
                if(isSweepMode()){
                    sphereSession.requestLeave{leaveSphereMode(previousSphereMode);sphereZipPicker.launch(arrayOf("application/zip","application/octet-stream"))}
                }else if(!isBusy&&!longExposureHoldActive)sphereZipPicker.launch(arrayOf("application/zip","application/octet-stream"))
            }.setOnDismissListener{
                if(sphere&&!chosen&&isSweepMode())sphereSession.setMenuOpen(false)
            }.show()
    }

    private fun updateSphereControls(){
        if(!::sphereSession.isInitialized||!::sphereControls.isInitialized||!::shutterButton.isInitialized)return
        val sphere=isSweepMode()
        if (::coachButton.isInitialized) coachButton.visibility = if (sphere || sourceBitmap != null) View.INVISIBLE else View.VISIBLE
        if (sphere && ::coach.isInitialized) coach.close()
        if(sphereSession.isProcessing){
            // Do not measure/rebuild a hidden camera screen or keep a preview
            // surface alive during the memory-intensive offline stitch.
            controlOverlay.visibility=View.GONE
            previewView.visibility=View.GONE
            sphereControls.visibility=View.GONE
            moreMenuExpanded=false
            if(::moreMenuPanel.isInitialized)moreMenuPanel.visibility=View.GONE
            modeSelector.isEnabled=false
            thumbnailButton.isEnabled=false
            moreButton.isEnabled=false
            shutterButton.isEnabled=false
            focusIndicatorHandler.removeCallbacks(queueRefresh)
            return
        }
        controlOverlay.visibility=View.VISIBLE
        sphereControls.visibility=if(sphere)View.VISIBLE else View.GONE
        if(::lutButton.isInitialized)lutButton.visibility=if(sphere)View.INVISIBLE else View.VISIBLE
        if(sphere){
            zoomRow.visibility=View.GONE
            shutterButton.visibility=if(activeMode==ReferenceRenderer.Mode.LANDSCAPE && !sphereSession.isProcessing)View.VISIBLE else View.INVISIBLE
            refreshShutterAvailability()
            // INVISIBLE keeps the row's measured space. GONE can change the
            // height of the whole bottom panel when selecting a sweep mode.
            finishRow.visibility=View.INVISIBLE
            flashButton.visibility=View.INVISIBLE
            infinityFocusButton.visibility=View.INVISIBLE
            switchCameraButton.visibility=View.INVISIBLE
            val blocked=sphereSession.isProcessing||sphereSession.isCapturing
            if(sphereSession.isProcessing && moreMenuExpanded){moreMenuExpanded=false;updateMoreMenu()}
            modeSelector.isEnabled=!blocked
            thumbnailButton.isEnabled=!blocked
            moreButton.isEnabled=!blocked
            val importingAvailable=activeMode==ReferenceRenderer.Mode.LANDSCAPE&&sphereSession.canImportPanorama
            panoramaImport.visibility=if(importingAvailable)View.VISIBLE else View.GONE
            val repairAvailable=activeMode==ReferenceRenderer.Mode.SPHERE&&sphereSession.canLeave
            if(sphereControls.orientation==LinearLayout.VERTICAL){
                val wanted=dp(if(activeMode==ReferenceRenderer.Mode.SPHERE)148 else 104)
                if(sphereControls.layoutParams.height!=wanted)sphereControls.layoutParams=sphereControls.layoutParams.apply{height=wanted}
            }
            sphereRepair.visibility=if(activeMode==ReferenceRenderer.Mode.SPHERE)View.VISIBLE else View.GONE
            sphereRepair.isEnabled=repairAvailable;sphereRepair.alpha=if(repairAvailable)1f else .42f
            // In idle panorama mode, Import occupies the sweep controls; Stop/Undo
            // appear as soon as capture starts. The camera shutter still starts capture.
            sphereStop.visibility=if(importingAvailable)View.GONE else View.VISIBLE
            sphereUndo.visibility=if(importingAvailable)View.GONE else View.VISIBLE
            val buttons=listOf(sphereStop to sphereSession.canStop,sphereUndo to sphereSession.canUndo)
            for((button,enabled) in buttons){button.isEnabled=enabled;button.alpha=if(enabled)1f else .42f}
        }else{
            finishRow.visibility=View.VISIBLE
            if(::modeSelector.isInitialized)modeSelector.isEnabled=true
            thumbnailButton.isEnabled=true
            moreButton.isEnabled=true
        }
    }

    /**
     * Switching modes rebuilds CameraX use cases. Defer that unbind while a still
     * capture (including a multi-frame capture) is in flight, or CameraX can
     * cancel its callback before the captured bytes reach the processing queue.
     */
    private fun requestCameraRebind() {
        if (isBusy) {
            cameraRebindPending = true
        } else {
            bindCamera()
        }
    }

    /** Called on the UI thread after the active capture has delivered its data. */
    private fun releaseCaptureAndApplyPendingRebind() {
        isBusy = false
        if (!cameraRebindPending) return
        cameraRebindPending = false
        if (previewView.visibility == View.VISIBLE && cameraProvider != null) bindCamera()
    }

    private fun selectFinish(finish: ReferenceRenderer.Finish) {
        activeFinish = finish
        updateLiveLook()
        updateFinishButtons()
        sourceBitmap?.let { renderImported(it) }
        updateStatus()
    }

    private fun updateLiveLook() {
        if(isSweepMode())return
        try {
            liveCameraEffect?.setLook(activeMode, activeFinish, styleStrength, currentZoomRatio, nightEnhancementEnabled, infinityFocusEnabled, currentEffects(), activeMode == ReferenceRenderer.Mode.CLOSE_UP && bokehLevel == PortraitBlur.RINGS)
        } catch (e: Exception) {
            // A device that cannot bind the FP16 atlas uses the same reduced LUT
            // in the CPU viewfinder. Still captures retain the original cube.
            android.util.Log.w("UltraTone", "GPU preview unavailable; using CPU preview", e)
            liveCameraEffect?.close()
            liveCameraEffect = null
            if (::status.isInitialized) message("GPU preview unavailable; using CPU preview")
            if (cameraProvider != null) previewView.post {
                if (!isDestroyed && previewView.visibility == View.VISIBLE) requestCameraRebind()
            }
        }
    }

    private fun updateFinishButtons() {
        finishButtons.forEach { (finish, button) ->
            val selected = finish == activeFinish
            button.setTextColor(if (selected) 0xffffd28c.toInt() else 0xfff2f2f4.toInt())
            button.setTypeface(null, if (selected) android.graphics.Typeface.BOLD else android.graphics.Typeface.NORMAL)
            button.alpha = if (selected) 1f else 0.70f
        }
    }

    private fun applyControlSizing(landscape: Boolean =
        resources.configuration.orientation == android.content.res.Configuration.ORIENTATION_LANDSCAPE) {
        if (!::bottomPanel.isInitialized || !::modeSelector.isInitialized || !::finishRow.isInitialized || !::captureControls.isInitialized) return
        bottomPanel.setPadding(dp(8), dp(7), dp(8), dp(6))

        modeSelector.setVertical(landscape)
        finishRow.orientation = LinearLayout.VERTICAL
        finishRow.setPadding(0, 0, 0, 0)
        finishButtons.values.forEach { button ->
            button.textSize = 12f
            button.layoutParams = LinearLayout.LayoutParams(dp(60), dp(30)).apply {
                topMargin = dp(1); bottomMargin = dp(1)
            }
        }

        if (landscapeControlsActive != landscape) {
            for (row in listOf(finishRow, modeSelector, captureControls, switchCameraButton))
                (row.parent as? ViewGroup)?.removeView(row)
            landscapeModePanel?.let { bottomPanel.removeView(it) }
            landscapeControlSpacer?.let { bottomPanel.removeView(it) }
            landscapeModePanel = null
            landscapeControlSpacer = null
            if (landscape) {
                // Equal regions above and below keep the shutter centred vertically.
                val upper = LinearLayout(this).apply {
                    orientation = LinearLayout.HORIZONTAL
                    // Reserve a clear gap above the shutter within this region,
                    // so scrolling labels and the dial stop before the capture row.
                    setPadding(0, 0, 0, dp(16))
                    clipToPadding = true
                    addView(modeSelector,LinearLayout.LayoutParams(-1,-1))
                }
                landscapeModePanel = upper
                bottomPanel.addView(upper, 0, LinearLayout.LayoutParams(-1, 0, 1f))
                bottomPanel.addView(captureControls, 1, LinearLayout.LayoutParams(-1, dp(58)+dp(2)))
                val spacer = LinearLayout(this).apply {
                    orientation = LinearLayout.VERTICAL
                    gravity = Gravity.TOP or Gravity.CENTER_HORIZONTAL
                    addView(finishRow, LinearLayout.LayoutParams(dp(60), -2).apply { topMargin = dp(20) })
                    addView(switchCameraButton, LinearLayout.LayoutParams(dp(42), dp(36)).apply { topMargin = dp(8) })
                }
                landscapeControlSpacer = spacer
                bottomPanel.addView(spacer, 2, LinearLayout.LayoutParams(-1, 0, 1f))
            } else {
                controlOverlay.addView(switchCameraButton, FrameLayout.LayoutParams(dp(42), dp(36), Gravity.TOP or Gravity.END))
                bottomPanel.addView(modeSelector,0,LinearLayout.LayoutParams(-1,dp(62)))
                // The selector is above this row in a bottom-anchored panel.
                // Fix its height independent of which buttons happen to be visible.
                val finishHeight=finishButtons.size*(dp(30)+2*dp(1))
                val captureHeight=maxOf(dp(64),finishHeight)+dp(2)
                bottomPanel.addView(captureControls,1,LinearLayout.LayoutParams(-1,captureHeight))
            }
            for (view in listOf(thumbnailButton, moreButton, shutterButton))
                (view.parent as? ViewGroup)?.removeView(view)
            captureControls.removeAllViews()
            landscapeActions.removeAllViews()
            captureControls.orientation = LinearLayout.HORIZONTAL
            captureControls.gravity = Gravity.CENTER
            if (landscape) {
                landscapeActions.addView(thumbnailButton, LinearLayout.LayoutParams(dp(42), dp(42)).apply { bottomMargin = dp(8) })
                landscapeActions.addView(moreButton, LinearLayout.LayoutParams(dp(64), dp(36)))
                captureControls.addView(shutterButton, LinearLayout.LayoutParams(dp(58), dp(58)))
            } else {
                // Equal-width side regions keep the shutter on the screen midline.
                val left = LinearLayout(this).apply {
                    gravity = Gravity.START or Gravity.CENTER_VERTICAL
                    addView(thumbnailButton, LinearLayout.LayoutParams(dp(42), dp(42)))
                }
                val right = LinearLayout(this).apply {
                    gravity = Gravity.CENTER_VERTICAL
                    addView(View(this@MainActivity), LinearLayout.LayoutParams(0, 1, 1f))
                    addView(finishRow, LinearLayout.LayoutParams(dp(60), -2))
                    addView(View(this@MainActivity), LinearLayout.LayoutParams(0, 1, 1f))
                    addView(moreButton, LinearLayout.LayoutParams(dp(54), dp(36)))
                }
                captureControls.addView(left, LinearLayout.LayoutParams(0, -2, 1f))
                captureControls.addView(shutterButton, LinearLayout.LayoutParams(dp(64), dp(64)))
                captureControls.addView(right, LinearLayout.LayoutParams(0, -2, 1f))
            }
            landscapeControlsActive = landscape
        }
        captureControls.setPadding(0, dp(2), 0, 0)
        resizeControl(thumbnailButton, 42, 42)
        resizeControl(shutterButton, if (landscape) 58 else 64, if (landscape) 58 else 64)
        resizeControl(moreButton, if (landscape) 64 else 54, 36)
    }

    private fun setCaptureControlsVisible(cameraVisible: Boolean) {
        // Keep finish selection available when editing an imported photo.
        captureControls.visibility = View.VISIBLE
        val visibility = if (cameraVisible) View.VISIBLE else View.INVISIBLE
        shutterButton.visibility = visibility
        thumbnailButton.visibility = visibility
        moreButton.visibility = visibility
        switchCameraButton.visibility = visibility
        if (::coachButton.isInitialized) coachButton.visibility = visibility
        if (!cameraVisible && ::coach.isInitialized) coach.close()
    }

    private fun resizeControl(view: View?, widthDp: Int, heightDp: Int) {
        val lp = view?.layoutParams as? LinearLayout.LayoutParams ?: return
        lp.width = dp(widthDp)
        lp.height = dp(heightDp)
        view.layoutParams = lp
    }

    private fun toggleMultiFrameDetail() {
        multiFrameDetailEnabled = !multiFrameDetailEnabled
        getPreferences(MODE_PRIVATE).edit()
            .putBoolean("multi_frame_detail_enabled", multiFrameDetailEnabled)
            .apply()
        updateDetailMergeButton()
        updateUltraHdrButton()
        // The two source frames must stay ordinary SDR JPEGs. Rebind only when
        // changing stack would switch the negotiated HDR capture format.
        if (ultraHdrEnabled && ultraHdrAvailable && previewView.visibility == View.VISIBLE && cameraProvider != null)
            requestCameraRebind()
    }

    private fun toggleUltraHdr() {
        ultraHdrEnabled = !ultraHdrEnabled
        getPreferences(MODE_PRIVATE).edit().putBoolean("ultra_hdr_enabled",ultraHdrEnabled).apply()
        updateUltraHdrButton()
        if (ultraHdrAvailable && !multiFrameDetailEnabled && previewView.visibility == View.VISIBLE && cameraProvider != null)
            requestCameraRebind()
    }

    private fun updateUltraHdrButton() {
        if (!::ultraHdrButton.isInitialized) return
        val label=when {
            !ultraHdrEnabled -> "Off"
            !ultraHdrAvailable -> "Unavailable"
            multiFrameDetailEnabled -> "Stack paused"
            ultraHdrBound -> "On"
            else -> "Auto"
        }
        ultraHdrButton.text=when (label) {
            "Stack paused" -> "Ultra HDR: Stack"
            "Unavailable" -> "HDR unavailable"
            else -> "Ultra HDR: $label"
        }
        ultraHdrButton.contentDescription="Ultra HDR, $label"
        ultraHdrButton.setTextColor(if (ultraHdrEnabled && ultraHdrBound) 0xffffd28c.toInt() else 0xfff2f2f4.toInt())
    }

    private fun updateDetailMergeButton() {
        if (!::detailMergeButton.isInitialized) return
        val state = if (multiFrameDetailEnabled) "On" else "Off"
        val available = activeMode != ReferenceRenderer.Mode.LONG_EXPOSURE
        detailMergeButton.isEnabled = available
        detailMergeButton.isClickable = available
        if (!available) {
            detailMergeButton.text = "Photo stack: unavailable"
            detailMergeButton.setTextColor(0xff888888.toInt())
            detailMergeButton.setTypeface(null, android.graphics.Typeface.NORMAL)
            detailMergeButton.contentDescription = "Photo stack unavailable in Long Exposure"
            return
        }
        detailMergeButton.text = "Photo stack: $state"
        detailMergeButton.setTextColor(if (multiFrameDetailEnabled) 0xffffd28c.toInt() else 0xfff2f2f4.toInt())
        detailMergeButton.setTypeface(null, if (multiFrameDetailEnabled) android.graphics.Typeface.BOLD else android.graphics.Typeface.NORMAL)
        detailMergeButton.contentDescription = "Photo stack, two-frame deblur, $state"
    }

    private fun cycleBokeh() {
        if (activeMode != ReferenceRenderer.Mode.CLOSE_UP) return
        bokehLevel = (bokehLevel + 1) % 4
        getPreferences(MODE_PRIVATE).edit().putInt("bokeh_level", bokehLevel).apply()
        updateBokehButton()
        updateLiveLook()
        sourceBitmap?.let { renderImported(it) }
    }

    private fun updateBokehButton() {
        if (!::bokehButton.isInitialized) return
        val label = bokehLabel(bokehLevel)
        bokehButton.text = "Bokeh: $label"
        bokehButton.setTypeface(null, if (bokehLevel == 0) android.graphics.Typeface.NORMAL else android.graphics.Typeface.BOLD)
        bokehButton.setTextColor(if (bokehLevel == 0) 0xfff2f2f4.toInt() else 0xffffd28c.toInt())
        bokehButton.contentDescription = "Bokeh strength, $label. Tap to cycle."
    }

    private fun bokehLabel(level: Int) = when (level.coerceIn(0, 3)) {
        1 -> "Extra"
        2 -> "Max"
        3 -> "Rings"
        else -> "Normal"
    }

    private fun updateLongExposureHint() {
        if (!::longExposureHint.isInitialized) return
        val visible = previewView.visibility == View.VISIBLE && activeMode == ReferenceRenderer.Mode.LONG_EXPOSURE
        longExposureHint.visibility = if (visible) View.VISIBLE else View.GONE
        if (visible) {
            longExposureHint.text = if (longExposureHoldActive) {
                val elapsed = SystemClock.elapsedRealtime() - longExposureStartedAtMs
                "%.1f s".format(elapsed.coerceIn(0L, MAX_LONG_EXPOSURE_MILLIS) / 1000.0)
            } else "press and hold"
        }
    }

    private fun toggleNightEnhancement() {
        nightEnhancementEnabled = !nightEnhancementEnabled
        getPreferences(MODE_PRIVATE).edit().putBoolean("night_enhancement_enabled", nightEnhancementEnabled).apply()
        updateNightEnhancementButton()
        updateLiveLook()
    }

    private fun effectLabel(effect: String) = when (effect) {
        "sculpt" -> "Sculpt"
        "glow" -> "Glow"
        else -> "Vignette"
    }

    private fun currentEffects(livePreview: Boolean = false, mode: ReferenceRenderer.Mode = activeMode) = ReferenceRenderer.Effects(
        glow = glowEnabled, vignette = vignetteEnabled, sculpt = sculptEnabled,
        lut = if (livePreview) activeLut?.previewForLive() else activeLut, lutStrength = lutIntensity,
        shadowRecovery = if (selectedShadowEnabled(mode)) selectedShadowStrength(mode) else 0f
    )

    private fun selectedShadowEnabled(mode: ReferenceRenderer.Mode = activeMode) = if (mode == ReferenceRenderer.Mode.NIGHT)
        nightShadowRecoveryEnabled else shadowRecoveryEnabled

    private fun selectedShadowStrength(mode: ReferenceRenderer.Mode = activeMode) = if (mode == ReferenceRenderer.Mode.NIGHT)
        nightShadowRecoveryStrength else shadowRecoveryStrength

    private fun toggleShadowRecovery() {
        val enabled = !selectedShadowEnabled()
        val night = activeMode == ReferenceRenderer.Mode.NIGHT
        if (night) nightShadowRecoveryEnabled = enabled else shadowRecoveryEnabled = enabled
        getPreferences(MODE_PRIVATE).edit().putBoolean(
            if (night) "night_shadow_recovery_enabled" else "shadow_recovery_enabled", enabled).apply()
        updateShadowRecoveryControls()
        updateLiveLook()
        sourceBitmap?.let { renderImported(it) }
    }

    private fun updateShadowRecoveryControls() {
        if (!::shadowRecoveryButton.isInitialized || !::shadowRecoveryBar.isInitialized) return
        val enabled = selectedShadowEnabled()
        val percent = (selectedShadowStrength() * 100f + 0.5f).toInt()
        if (shadowRecoveryBar.progress != percent) shadowRecoveryBar.progress = percent
        shadowRecoveryButton.text = if (enabled) "Shadow recovery\n$percent%" else "Shadow recovery\nOff"
        shadowRecoveryButton.setTextColor(if (enabled) 0xffffd28c.toInt() else 0xfff2f2f4.toInt())
        shadowRecoveryButton.setTypeface(null, if (enabled) android.graphics.Typeface.BOLD else android.graphics.Typeface.NORMAL)
        shadowRecoveryButton.contentDescription = "Shadow recovery " + (if (enabled) "$percent percent" else "off")
        shadowRecoveryBar.isEnabled = enabled
        shadowRecoveryBar.alpha = if (enabled) 1f else 0.45f
    }

    private fun restoreLutLibrary() {
        val savedId = getPreferences(MODE_PRIVATE).getString("active_lut", null)
        val generation = ++lutRequestGeneration
        lutExecutor.execute {
            val entries = runCatching { lutStore.entries() }.getOrDefault(emptyList())
            val selected = entries.firstOrNull { it.id == savedId }
            val lut = selected?.let { runCatching { lutStore.load(it.id) }.getOrNull() }
            runOnUiThread {
                if (isDestroyed) return@runOnUiThread
                lutEntries = entries
                if (generation == lutRequestGeneration) {
                    if (selected != null && lut != null) setLutSelection(selected, lut)
                    else if (savedId != null) setLutSelection(null, null)
                }
                refreshLutPopup()
            }
        }
    }

    private fun setLutSelection(entry: CubeLutStore.Entry?, lut: CubeLut?) {
        activeLutId = entry?.id
        activeLutName = entry?.name
        activeLut = lut
        getPreferences(MODE_PRIVATE).edit().putString("active_lut", activeLutId).apply()
        updateLutButton()
        refreshLutPopup()
        updateLiveLook()
        sourceBitmap?.let { renderImported(it) }
    }

    private fun selectLut(entry: CubeLutStore.Entry?) {
        val generation = ++lutRequestGeneration
        if (entry == null) {
            setLutSelection(null, null)
            return
        }
        if (entry.id == activeLutId && activeLut != null) return
        lutExecutor.execute {
            val result = runCatching { lutStore.load(entry.id) }
            runOnUiThread {
                if (isDestroyed || generation != lutRequestGeneration) return@runOnUiThread
                result.onSuccess { lut ->
                    val currentEntry = lutEntries.firstOrNull { it.id == entry.id }
                    if (currentEntry != null) setLutSelection(currentEntry, lut)
                }.onFailure {
                    message("Could not load LUT: ${it.localizedMessage ?: "invalid file"}")
                }
            }
        }
    }

    private fun importLut(uri: Uri) {
        val generation = ++lutRequestGeneration
        message("Importing LUT…")
        lutExecutor.execute {
            val result = runCatching { lutStore.importLut(uri) }
            val entries = runCatching { lutStore.entries() }.getOrDefault(emptyList())
            runOnUiThread {
                if (isDestroyed) return@runOnUiThread
                lutEntries = entries
                if (generation == lutRequestGeneration) {
                    result.onSuccess { (entry, lut) ->
                        setLutSelection(entry, lut)
                        message("LUT imported")
                        if (!isFinishing && !isSweepMode() && lutButton.windowToken != null) showLutPopup()
                    }.onFailure { message("Could not import LUT: ${it.localizedMessage ?: "invalid cube"}") }
                }
                refreshLutPopup()
            }
        }
    }

    private fun updateLutButton() {
        if (!::lutButton.isInitialized) return
        val active = activeLut != null && lutIntensity > 0f
        lutButton.setTextColor(if (active) 0xffffd28c.toInt() else 0xfff2f2f4.toInt())
        lutButton.setTypeface(null, if (active) android.graphics.Typeface.BOLD else android.graphics.Typeface.NORMAL)
        lutButton.contentDescription = if (activeLutName == null) "Colour LUT, off" else
            "Colour LUT, ${activeLutName}, ${(lutIntensity * 100f + 0.5f).toInt()} percent"
    }

    private fun showLutPopup() {
        lutPopup?.dismiss()
        val panel = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(8), dp(8), dp(8), dp(8))
            background = rounded(0xf2111216.toInt(), 18)
            isClickable = true
        }
        val scroll = ScrollView(this).apply { isFillViewport = false; isVerticalScrollBarEnabled = true }
        val list = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        scroll.addView(list, FrameLayout.LayoutParams(-1, ViewGroup.LayoutParams.WRAP_CONTENT))
        panel.addView(scroll, LinearLayout.LayoutParams(-1, dp(76)))
        lutList = list
        lutScroll = scroll
        val lutActions = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
        lutActions.addView(pill("+ Import LUT") {
            lutPopup?.dismiss()
            chooseLut.launch(arrayOf("*/*"))
        }.apply { contentDescription = "Import a display referred 3D cube LUT"; textSize = 13f },
            LinearLayout.LayoutParams(0, dp(38), 1f))
        lutActions.addView(pill("Credits") { showLutCredits() }.apply {
            textSize = 12f
            contentDescription = "Built-in LUT credits and licence"
        }, LinearLayout.LayoutParams(dp(76), dp(38)).apply { leftMargin = dp(4) })
        panel.addView(lutActions, LinearLayout.LayoutParams(-1, dp(38)).apply { topMargin = dp(5) })
        val label = TextView(this).apply {
            textSize = 12f
            setTextColor(0xffd4d4d8.toInt())
            setPadding(dp(5), dp(5), dp(5), 0)
        }
        panel.addView(label, LinearLayout.LayoutParams(-1, ViewGroup.LayoutParams.WRAP_CONTENT))
        lutIntensityLabel = label
        val bar = SeekBar(this).apply {
            max = 100
            progress = (lutIntensity * 100f + 0.5f).toInt()
            contentDescription = "LUT intensity"
            setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
                override fun onProgressChanged(bar: SeekBar?, progress: Int, fromUser: Boolean) {
                    if (!fromUser) return
                    lutIntensity = progress / 100f
                    updateLutButton()
                    updateLutIntensityControls()
                    updateLiveLook()
                }
                override fun onStartTrackingTouch(bar: SeekBar?) = Unit
                override fun onStopTrackingTouch(bar: SeekBar?) {
                    getPreferences(MODE_PRIVATE).edit().putInt("lut_intensity", (lutIntensity * 100f + 0.5f).toInt()).apply()
                    sourceBitmap?.let { renderImported(it) }
                }
            })
        }
        lutIntensityBar = bar
        panel.addView(bar, LinearLayout.LayoutParams(-1, dp(32)))
        val popup = PopupWindow(panel, minOf(dp(266), resources.displayMetrics.widthPixels - dp(24)), ViewGroup.LayoutParams.WRAP_CONTENT, true).apply {
            isOutsideTouchable = true
            elevation = dp(8).toFloat()
            setBackgroundDrawable(rounded(0xf2111216.toInt(), 18))
            inputMethodMode = PopupWindow.INPUT_METHOD_NOT_NEEDED
        }
        lutPopup = popup
        popup.setOnDismissListener {
            if (lutPopup === popup) {
                lutPopup = null
                lutList = null; lutScroll = null; lutIntensityLabel = null; lutIntensityBar = null
            }
        }
        refreshLutPopup()
        popup.showAsDropDown(lutButton, -dp(60), dp(5), Gravity.START)
    }

    private fun updateLutIntensityControls() {
        lutIntensityLabel?.text = "LUT intensity  ${(lutIntensity * 100f + 0.5f).toInt()}%"
        lutIntensityBar?.isEnabled = activeLut != null
        lutIntensityBar?.alpha = if (activeLut != null) 1f else 0.45f
    }

    private fun refreshLutPopup() {
        val list = lutList ?: return
        list.removeAllViews()
        fun addRow(label: String, selected: Boolean, action: () -> Unit, longAction: (() -> Unit)? = null) {
            val item = pill(label, action).apply {
                gravity = Gravity.CENTER_VERTICAL or Gravity.START
                setPadding(dp(12), 0, dp(8), 0)
                maxLines = 1
                ellipsize = android.text.TextUtils.TruncateAt.END
                textSize = 13f
                setTextColor(if (selected) 0xffffd28c.toInt() else Color.WHITE)
                setTypeface(null, if (selected) android.graphics.Typeface.BOLD else android.graphics.Typeface.NORMAL)
                contentDescription = label + (if (selected) ", selected" else "")
                if (longAction != null) setOnLongClickListener { longAction(); true }
            }
            list.addView(item, LinearLayout.LayoutParams(-1, dp(36)).apply { bottomMargin = dp(2) })
        }
        addRow("Off", activeLut == null, { selectLut(null) })
        lutEntries.forEach { entry ->
            addRow(entry.name, activeLutId == entry.id, { selectLut(entry) }, { showLutActions(entry) })
        }
        if (lutEntries.isEmpty()) list.addView(TextView(this).apply {
            text = "No LUTs imported"
            textSize = 12f
            gravity = Gravity.CENTER
            setTextColor(0xffb1b3b8.toInt())
        }, LinearLayout.LayoutParams(-1, dp(34)))
        lutScroll?.let {
            it.layoutParams = LinearLayout.LayoutParams(-1, minOf(dp(190), dp(38) * (1 + lutEntries.size) + if (lutEntries.isEmpty()) dp(34) else 0))
        }
        updateLutIntensityControls()
        lutPopup?.let { if (it.isShowing) it.update() }
    }

    private fun showLutCredits() {
        lutPopup?.dismiss()
        val attribution = runCatching {
            assets.open("builtin_luts/SOURCE-ATTRIBUTION.txt").bufferedReader().use { it.readText() }
        }.getOrDefault("Five bundled LUTs adapted from slay (https://slaycamera.com), CC BY 4.0. " +
            "https://github.com/slaycamera/luts — https://creativecommons.org/licenses/by/4.0/")
        android.app.AlertDialog.Builder(this)
            .setTitle("LUT credits")
            .setMessage("15 original UltraTone looks.\n\n" + attribution)
            .setNeutralButton("Licence") { _, _ ->
                val license = runCatching {
                    assets.open("builtin_luts/SLAY-LICENSE.txt").bufferedReader().use { it.readText() }
                }.getOrDefault("Creative Commons Attribution 4.0 International — https://creativecommons.org/licenses/by/4.0/")
                android.app.AlertDialog.Builder(this).setTitle("CC BY 4.0").setMessage(license).setPositiveButton("OK", null).show()
            }
            .setPositiveButton("OK", null).show()
    }

    private fun showLutActions(entry: CubeLutStore.Entry) {
        lutPopup?.dismiss()
        if (entry.builtIn) {
            val info = if (entry.adaptedFromSlay) "\n\nAdapted from slay (slaycamera.com), CC BY 4.0."
                else "\n\nOriginal UltraTone look."
            android.app.AlertDialog.Builder(this).setTitle(entry.name)
                .setMessage("Built-in LUT: 33³ live preview, 65³ final processing." + info)
                .setNeutralButton("Credits") { _, _ -> showLutCredits() }
                .setPositiveButton("OK", null).show()
            return
        }
        android.app.AlertDialog.Builder(this).setTitle(entry.name).setItems(arrayOf("Rename", "Remove")) { _, which ->
            if (which == 0) {
                val input = EditText(this).apply { setText(entry.name); setSingleLine(true); selectAll() }
                android.app.AlertDialog.Builder(this).setTitle("Rename LUT").setView(input)
                    .setNegativeButton("Cancel", null).setPositiveButton("Save") { _, _ ->
                        val name = input.text.toString().trim().take(100)
                        if (name.isBlank()) { message("Enter a LUT name"); return@setPositiveButton }
                        try {
                            lutStore.rename(entry.id, name)
                            lutEntries = lutStore.entries()
                            if (activeLutId == entry.id) { activeLutName = name; updateLutButton() }
                        } catch (e: Exception) { message("Could not rename LUT") }
                    }.show()
            } else {
                android.app.AlertDialog.Builder(this).setTitle("Remove ${entry.name}?")
                    .setMessage("This removes the imported copy only. Your original file is unchanged.")
                    .setNegativeButton("Cancel", null).setPositiveButton("Remove") { _, _ ->
                        try {
                            ++lutRequestGeneration
                            lutStore.remove(entry.id)
                            lutEntries = lutStore.entries()
                            if (activeLutId == entry.id) selectLut(null)
                        } catch (e: Exception) { message("Could not remove LUT") }
                    }.show()
            }
        }.show()
    }

    private fun toggleCreativeEffect(effect: String) {
        when (effect) {
            "sculpt" -> {
                sculptEnabled = !sculptEnabled
                getPreferences(MODE_PRIVATE).edit().putBoolean("effect_sculpt", sculptEnabled).apply()
            }
            "glow" -> {
                glowEnabled = !glowEnabled
                getPreferences(MODE_PRIVATE).edit().putBoolean("effect_glow", glowEnabled).apply()
            }
            "vignette" -> {
                vignetteEnabled = !vignetteEnabled
                getPreferences(MODE_PRIVATE).edit().putBoolean("effect_vignette", vignetteEnabled).apply()
            }
        }
        updateCreativeEffectButtons()
        updateLiveLook()
        sourceBitmap?.let { renderImported(it) }
    }

    private fun updateCreativeEffectButtons() {
        if (creativeEffectButtons.isEmpty()) return
        creativeEffectButtons.forEach { (effect, button) ->
            val enabled = when (effect) {
                "sculpt" -> sculptEnabled
                "glow" -> glowEnabled
                else -> vignetteEnabled
            }
            button.text = "${effectLabel(effect)} ${if (enabled) "On" else "Off"}"
            button.setTextColor(if (enabled) 0xffffd28c.toInt() else 0xfff2f2f4.toInt())
            button.setTypeface(null, if (enabled) android.graphics.Typeface.BOLD else android.graphics.Typeface.NORMAL)
            button.contentDescription = "${effectLabel(effect)} effect, ${if (enabled) "on" else "off"}"
        }
    }

    private fun updateNightEnhancementButton() {
        if (!::nightEnhancementButton.isInitialized) return
        val state = if (nightEnhancementEnabled) "On" else "Off"
        nightEnhancementButton.text = "Night enhance: $state"
        nightEnhancementButton.setTextColor(if (nightEnhancementEnabled) 0xffffd28c.toInt() else 0xfff2f2f4.toInt())
        nightEnhancementButton.setTypeface(null, if (nightEnhancementEnabled) android.graphics.Typeface.BOLD else android.graphics.Typeface.NORMAL)
        nightEnhancementButton.contentDescription = "Night-only low-light enhancement, $state"
    }

    private fun offerTutorial() {
        if (getPreferences(MODE_PRIVATE).getBoolean("tutorial_offered_v1", false)) return
        controlOverlay.post {
            if (isDestroyed || isFinishing || helpPrompt?.isShowing == true ||
                getPreferences(MODE_PRIVATE).getBoolean("tutorial_offered_v1", false)) return@post
            fun remember() { getPreferences(MODE_PRIVATE).edit().putBoolean("tutorial_offered_v1", true).apply() }
            helpPrompt = android.app.AlertDialog.Builder(this)
                .setTitle("Welcome to UltraTone")
                .setMessage("Would you like a quick tour of the camera controls and effects? You can exit at any time.")
                .setPositiveButton("Yes") { _, _ -> remember(); startTutorial() }
                .setNegativeButton("No") { _, _ -> remember() }
                .setOnCancelListener { remember() }
                .show()
        }
    }

    private fun showSupportDialog() {
        if (supportDialog?.isShowing == true) return
        supportDialog = android.app.AlertDialog.Builder(this)
            .setTitle("Support UltraTone")
            .setMessage("If you enjoy UltraTone, you can support its development with an optional donation. Choose your own amount on PayPal. All features remain available whether you donate or not.")
            .setNegativeButton("Close", null)
            .setPositiveButton("Open PayPal") { _, _ ->
                val link = Uri.parse("https://paypal.me/JenPidgeon")
                try {
                    startActivity(Intent(Intent.ACTION_VIEW, link))
                } catch (_: android.content.ActivityNotFoundException) {
                    message("No app is available to open PayPal. Please install a web browser.")
                }
            }.show()
    }

    private fun showUserGuide() {
        val text = TextView(this).apply {
            text = assets.open("user-guide.txt").bufferedReader().use { it.readText() }
            textSize = 16f
            setPadding(dp(20), dp(12), dp(20), dp(12))
            setTextIsSelectable(true)
        }
        guideDialog = android.app.AlertDialog.Builder(this).setTitle("UltraTone user guide")
            .setView(android.widget.ScrollView(this).apply { addView(text) })
            .setNegativeButton("Close", null)
            .setPositiveButton("Quick tutorial") { _, _ -> startTutorial() }.show()
    }

    private fun startTutorial() {
        if(isSweepMode()){
            if(sphereSession.canLeave){
                moreMenuExpanded=false;updateMoreMenu()
                sphereSession.requestLeave{leaveSphereMode(previousSphereMode);startTutorial()}
            }
            return
        }
        if (isBusy || longExposureHoldActive) { message("Finish the current capture before starting the tutorial."); return }
        if (helpTour != null) return
        if (::coach.isInitialized) coach.close()
        val menuWasOpen = moreMenuExpanded
        val steps = listOf(
            HelpTour.Step("Take a photo", "Tap the white shutter. The Polaroid border confirms capture; wait for the saved message. In Long exp., hold the shutter and release to finish. Try it for flowing water or light trails.") { shutterButton },
            HelpTour.Step("Choose a mode", "Tap a name or drag the yellow arrow along the ribbed selector. Day is for everyday scenes; Night for dim light; Bokeh for separated subjects; Sunset for warm skies; Landscape for panoramas; Photo Sphere for a full 360° capture. Press the shutter to sweep left/right in portrait or up/down in landscape orientation, or use Import to stitch 2 to 5 overlapping photos; Photo Sphere starts automatically. Modes change when you release the selector.") { modeSelector },
            HelpTour.Step("Zoom and focus", "Drag this rail or pinch the image to zoom. Yellow marks show major positions. Tap your subject in the image to focus; black borders are not focus targets. Try a wider view for scenery and tighter framing for details.") { zoomRow },
            HelpTour.Step("AF, Infinity and Macro", "AF suits everyday photos. Infinity is for distant subjects and disables Bokeh blur. Macro requests a supported close-focusing camera with autofocus—try flowers or small objects. Availability depends on the phone.") { infinityFocusButton },
            HelpTour.Step("Flash and camera", "Flash can light nearby subjects but may reflect off glass. Use the camera-switch button for front or rear views; it moves beneath B&W in landscape.") { flashButton },
            HelpTour.Step("Colour or B&W", "Choose Colour for the scene's colours, or B&W for shapes, texture and strong shadows. Your choice affects the preview and saved photo.") { finishRow },
            HelpTour.Step("Your photos", "The thumbnail shows the latest UltraTone photo. Tap to browse, then long-press a photo for Edit, Delete or Move. Delete asks for confirmation; Move takes it out of this album.") { thumbnailButton },
            HelpTour.Step("Open More", "Tap More to reveal exposure, shadow recovery, Photo Stack and creative effects, plus the user guide. The next steps open this panel for you.") { moreButton },
            HelpTour.Step("Exposure and shadows", "EV changes camera brightness when supported. Shadow recovery below EV can reveal dark detail. Night starts with recovery enabled at 100%; its setting is separate from other modes.") { shadowRecoveryRow },
            HelpTour.Step("Photo Stack and Night", "Photo Stack combines two captures for detail and reduced noise. Try a stationary subject and hold steady; movement can cause artifacts. Night enhance appears in Night mode for an additional low-light treatment.") { detailMergeButton },
            HelpTour.Step("Bokeh strength", "In Bokeh mode, cycle Normal, Extra, Max and Rings. Use a distinct subject with lights behind it. Rings adds large highlight circles without extra background blur. Reflections and fine edges may confuse the depth estimate.") { if (activeMode == ReferenceRenderer.Mode.CLOSE_UP) bokehButton else modeSelector },
            HelpTour.Step("Glow, Vignette and Sculpt", "Glow spreads existing highlights—try lamps or backlighting. Vignette darkens edges to draw attention inward. Sculpt emphasises existing light and shadow—try side-lit faces, textures or architecture. All also work with B&W.") { creativeEffectsRow },
            HelpTour.Step("Help any time", "Open User guide for detailed instructions, examples and limitations. Quick tutorial replays this tour. Your selected mode and effects have not been changed.") { helpButtons }
        )
        helpTour = HelpTour(this, steps, { index ->
            moreMenuExpanded = index >= 8
            updateMoreMenu()
        }, {
            helpTour = null
            moreMenuExpanded = menuWasOpen
            updateMoreMenu()
        }).also { it.show() }
    }

    private fun updateMoreMenu() {
        if (!::detailMergeButton.isInitialized || !::bokehButton.isInitialized || !::nightEnhancementButton.isInitialized) return
        val sphere=isSweepMode()
        val show=moreMenuExpanded && (previewView.visibility==View.VISIBLE || (sphere&&!sphereSession.isProcessing))
        if (::moreMenuPanel.isInitialized) moreMenuPanel.visibility = if (show) View.VISIBLE else View.GONE
        val photoSettings=show&&!sphere
        updateShadowRecoveryControls()
        detailMergeButton.visibility = if (photoSettings) View.VISIBLE else View.GONE
        if (::photoQualityRow.isInitialized) photoQualityRow.visibility = if (photoSettings) View.VISIBLE else View.GONE
        if (::ultraHdrButton.isInitialized) {
            ultraHdrButton.visibility = if (photoSettings && android.os.Build.VERSION.SDK_INT >= 34 &&
                UltraHdrOutput.eligible(activeMode, macroFocusEnabled, stack = false)) View.VISIBLE else View.GONE
            updateUltraHdrButton()
        }
        bokehButton.visibility = if (photoSettings && activeMode == ReferenceRenderer.Mode.CLOSE_UP) View.VISIBLE else View.GONE
        nightEnhancementButton.visibility = if (photoSettings && activeMode == ReferenceRenderer.Mode.NIGHT) View.VISIBLE else View.GONE
        creativeEffectsRow.visibility = if (photoSettings) View.VISIBLE else View.GONE
        if (::shadowRecoveryRow.isInitialized) shadowRecoveryRow.visibility = if (photoSettings) View.VISIBLE else View.GONE
        if (::exposureRow.isInitialized){
            if(sphere)exposureRow.visibility=View.GONE
            else if(previewView.visibility==View.VISIBLE)updateExposureControl(show)
        }
        if(sphere&&::sphereSession.isInitialized){sphereSession.setMenuOpen(show);refreshShutterAvailability()}
    }

    private fun updateModeButtons() {
        // Geometry is set by applyCameraControlLayout on initial layout and
        // configuration changes, not every selection or camera rebind.
        if(::modeSelector.isInitialized)modeSelector.setSelected(activeMode.ordinal)
        updateSphereControls()
        if (::shutterButton.isInitialized) {
            shutterButton.contentDescription = if(activeMode==ReferenceRenderer.Mode.LANDSCAPE) {
                "Start panorama"
            } else if (activeMode == ReferenceRenderer.Mode.LONG_EXPOSURE) {
                "Hold shutter to capture a longer exposure; release to save"
            } else {
                "Take photo with the selected ${if (activeFinish == ReferenceRenderer.Finish.COLOUR) "colour" else "black and white"} style"
            }
        }
    }

    private fun startLongExposureHold() {
        if (longExposureHoldActive) return
        if (isBusy) return
        if (PhotoProcessingService.pendingCount >= maxPendingPhotos) {
            message("Photo buffer needs more free memory; wait for a save to finish.")
            return
        }
        if (imageCapture == null) {
            message("Camera is starting. Try again in a moment.")
            return
        }
        if (!beginPhotoProcessing()) return
        longExposureHoldActive = true
        longExposureFrameCaptureInFlight = false
        longExposureFrameProcessing = false
        longExposureFinalizing = false
        longExposureStartedAtMs = SystemClock.elapsedRealtime()
        longExposureFrameCount = 0
        previousLongFrameTimestamp = 0L
        waitingLongFrame = null
        longExposureExif = emptyMap()
        longExposureAccumulator = LongExposureMerger()
        longExposureContext = LongExposureCaptureContext(
            currentZoomRatio, focusX, focusY, lensFacing, styleStrength, activeFinish,
            infinityFocusEnabled, currentEffects(), Size(previewView.width, previewView.height)
        )
        isBusy = true
        pendingPhotoCount++
        updateLongExposureHint()
        longExposureHandler.removeCallbacks(longExposureTicker)
        longExposureHandler.postDelayed(longExposureTicker, LONG_EXPOSURE_TICK_MILLIS)
        captureLongExposureFrame()
    }

    private fun captureLongExposureFrame() {
        if (!longExposureHoldActive || longExposureFrameCaptureInFlight || waitingLongFrame != null) return
        val capture = imageCapture
        if (capture == null) {
            stopLongExposureAfterCaptureError("Camera stopped during long exposure.")
            return
        }
        longExposureFrameCaptureInFlight = true
        val captureRequestedAt = SystemClock.elapsedRealtime()
        capture.takePicture(cameraExecutor, object : ImageCapture.OnImageCapturedCallback() {
            override fun onCaptureSuccess(image: ImageProxy) {
                android.util.Log.d("UltraToneTiming", "capture delivery ${SystemClock.elapsedRealtime() - captureRequestedAt} ms")
                val timestamp = image.imageInfo.timestamp
                if (previousLongFrameTimestamp != 0L) android.util.Log.d("UltraToneTiming",
                    "long frame interval ${(timestamp - previousLongFrameTimestamp) / 1_000_000} ms")
                previousLongFrameTimestamp = timestamp
                val frame = try {
                    check(image.format == android.graphics.ImageFormat.JPEG) { "Camera returned an unsupported image format" }
                    val buffer = image.planes.firstOrNull()?.buffer?.duplicate() ?: error("Camera returned no image data")
                    PhotoQueueBudget.observe(buffer.remaining(), image.width, image.height)
                    ByteArray(buffer.remaining()).also { buffer.get(it) }
                        .let { LongExposureMerger.Frame(it, image.imageInfo.rotationDegrees) }
                } catch (_: Exception) { null }
                image.close()
                runOnUiThread { acceptLongExposureFrame(frame) }
            }

            override fun onError(error: ImageCaptureException) {
                runOnUiThread { acceptLongExposureFrame(null, error.message) }
            }
        })
    }

    private fun acceptLongExposureFrame(frame: LongExposureMerger.Frame?, errorMessage: String? = null) {
        longExposureFrameCaptureInFlight = false
        if (frame == null) {
            stopLongExposureAfterCaptureError(errorMessage ?: "Could not read a long exposure frame.")
            return
        }
        val accumulator = longExposureAccumulator ?: run {
            stopLongExposureAfterCaptureError("Long exposure was cancelled.")
            return
        }
        if (longExposureFrameProcessing) {
            waitingLongFrame = frame
            return
        }
        mergeLongFrame(accumulator, frame)
    }

    private fun mergeLongFrame(accumulator: LongExposureMerger, frame: LongExposureMerger.Frame) {
        longExposureFrameProcessing = true
        val first = longExposureFrameCount == 0
        captureLongExposureFrame()
        photoProcessingExecutor.execute {
            val error = try {
                if (first) longExposureExif = captureExif(frame.jpegBytes)
                timed("long frame merge") { accumulator.add(frame) }
                null
            } catch (e: Exception) {
                e.localizedMessage ?: "frame processing failed"
            }
            runOnUiThread {
                longExposureFrameProcessing = false
                if (error != null) {
                    waitingLongFrame = null
                    stopLongExposureAfterCaptureError("Long exposure failed: $error")
                    return@runOnUiThread
                }
                longExposureFrameCount = accumulator.frameCount()
                val waiting = waitingLongFrame
                waitingLongFrame = null
                if (waiting != null) mergeLongFrame(accumulator, waiting)
                else if (longExposureHoldActive) captureLongExposureFrame() else finalizeLongExposure()
            }
        }
    }

    private fun finishLongExposureHold(limitReached: Boolean = false) {
        if (!longExposureHoldActive) return
        longExposureHoldActive = false
        updateLongExposureHint()
        longExposureHandler.removeCallbacks(longExposureTicker)
        val elapsed = (SystemClock.elapsedRealtime() - longExposureStartedAtMs).coerceAtLeast(0L)
        setStatusMessage("Processing long exposure · ${"%.1f".format(elapsed / 1000f)} s · $longExposureFrameCount frames")
        if (limitReached) message("Long exposure reached the 30 second limit.")
        if (!longExposureFrameCaptureInFlight && !longExposureFrameProcessing) finalizeLongExposure()
    }

    private fun finalizeLongExposure() {
        if (longExposureHoldActive || longExposureFrameCaptureInFlight || longExposureFrameProcessing || longExposureFinalizing) return
        val accumulator = longExposureAccumulator
        val context = longExposureContext
        if (accumulator == null || context == null || longExposureFrameCount == 0) {
            stopLongExposureAfterCaptureError("No long exposure frames were captured.")
            return
        }
        longExposureFinalizing = true
        longExposureAccumulator = null
        longExposureContext = null
        val exif = longExposureExif
        val frames = longExposureFrameCount
        longExposureFrameCount = 0
        releaseCaptureAndApplyPendingRebind()
        refreshShutterAvailability()
        showPolaroidFeedback()
        setStatusMessage(if (frames == 1) "Saving one usable frame…" else "Merging $frames aligned frames…")
        photoProcessingExecutor.execute {
            try {
                val merged = accumulator.finish()
                processCapturedBitmap(
                    merged, context.zoom, context.focusX, context.focusY, context.facing,
                    ReferenceRenderer.Mode.LONG_EXPOSURE, context.strength, context.finish,
                    infinityFocusAtCapture = context.infinityFocus, effectsAtCapture = context.effects, previewSize = context.previewSize, exif = exif
                )
            } catch (e: Exception) {
                runOnUiThread {
                    pendingPhotoCount = (pendingPhotoCount - 1).coerceAtLeast(0)
                    refreshShutterAvailability()
                    message("Long exposure merge failed: ${e.localizedMessage ?: "unknown error"}")
                    updateStatus()
                }
            }
        }
    }

    private fun stopLongExposureAfterCaptureError(messageText: String) {
        longExposureHoldActive = false
        updateLongExposureHint()
        longExposureHandler.removeCallbacks(longExposureTicker)
        if (longExposureFrameProcessing || longExposureFrameCaptureInFlight) {
            message(messageText)
            return
        }
        if (longExposureFrameCount > 0 && longExposureAccumulator != null && longExposureContext != null) {
            finalizeLongExposure()
            message("$messageText Saving the frames already captured.")
            return
        }
        longExposureAccumulator = null
        longExposureContext = null
        longExposureFrameCount = 0
        longExposureFrameCaptureInFlight = false
        longExposureFrameProcessing = false
        releaseCaptureAndApplyPendingRebind()
        pendingPhotoCount = (pendingPhotoCount - 1).coerceAtLeast(0)
        refreshShutterAvailability()
        message(messageText)
        updateStatus()
    }

    private fun beginPhotoProcessing(): Boolean {
        if (PhotoProcessingService.begin(this)) return true
        message("Could not start background photo processing. Please reopen the camera and try again.")
        return false
    }

    private fun capture() {
        if(activeMode==ReferenceRenderer.Mode.LANDSCAPE){sphereSession.startPanorama();return}
        if(isSweepMode())return
        if (isBusy) return
        if (activeMode == ReferenceRenderer.Mode.LONG_EXPOSURE) {
            startLongExposureHold()
            longExposureHandler.postDelayed({ if (longExposureHoldActive) finishLongExposureHold() }, 1_000L)
            return
        }
        if (PhotoProcessingService.pendingCount >= maxPendingPhotos) {
            message("Photo buffer needs more free memory; wait for a save to finish.")
            return
        }
        val capture = imageCapture ?: run { message("Camera is starting. Try again in a moment."); return }
        if (!beginPhotoProcessing()) return
        isBusy = true
        pendingPhotoCount++
        shutterButton.isEnabled = false
        if (activeMode == ReferenceRenderer.Mode.NIGHT) {
            setNightCaptureActive(true)
            if (!nightExtensionActive && flashMode == ImageCapture.FLASH_MODE_OFF) setNightCaptureProgress(1, 2)
        } else if (activeMode == ReferenceRenderer.Mode.DAY) {
            showPolaroidFeedback()
        } else setStatusMessage("Taking photo…")
        val zoom = currentZoomRatio
        val focusXAtCapture = focusX
        val focusYAtCapture = focusY
        val facingAtCapture = lensFacing
        val modeAtCapture = activeMode
        val hdrAtCapture = ultraHdrBound
        val detailMergeAtCapture = multiFrameDetailEnabled
        val strengthAtCapture = styleStrength
        val finishAtCapture = activeFinish
        val nightEnhanceAtCapture = nightEnhancementEnabled && modeAtCapture == ReferenceRenderer.Mode.NIGHT
        val infinityFocusAtCapture = infinityFocusEnabled
        val effectsAtCapture = currentEffects()
        val previewSize = Size(previewView.width, previewView.height)
        val bokehLevelAtCapture = bokehLevel
        if (modeAtCapture == ReferenceRenderer.Mode.NIGHT && !nightExtensionActive && flashMode == ImageCapture.FLASH_MODE_OFF) {
            captureNightFrames(capture, mutableListOf(), 0) { frames ->
                if (frames == null) {
                    runOnUiThread {
                        releaseCaptureAndApplyPendingRebind()
                        setNightCaptureActive(false)
                        pendingPhotoCount = (pendingPhotoCount - 1).coerceAtLeast(0)
                        refreshShutterAvailability()
                        message("Night capture failed; try again with the phone steadier.")
                        updateStatus()
                    }
                } else {
                    runOnUiThread {
                        releaseCaptureAndApplyPendingRebind()
                        setNightCaptureActive(false)
                        refreshShutterAvailability()
                        showQueueStatus()
                    }
                    enqueuePhoto {
                        try {
                            val merged = timed("night merge") { if (detailMergeAtCapture) NightBurstMerger.mergeDetail(frames) else NightBurstMerger.merge(frames) }
                            processCapturedBitmap(merged, zoom, focusXAtCapture, focusYAtCapture, facingAtCapture, modeAtCapture, strengthAtCapture, finishAtCapture, nightEnhanceAtCapture, infinityFocusAtCapture, effectsAtCapture, bokehLevelAtCapture, previewSize, captureExif(frames.first().jpegBytes))
                        } catch (e: Exception) {
                            runOnUiThread {
                                pendingPhotoCount = (pendingPhotoCount - 1).coerceAtLeast(0)
                                refreshShutterAvailability()
                                message("Night photo processing failed: ${e.localizedMessage ?: "unknown error"}")
                                updateStatus()
                            }
                        }
                    }
                }
            }
            return
        }

        if (detailMergeAtCapture) {
            setStatusMessage("Capturing photo stack frames…")
            captureNightFrames(capture, mutableListOf(), 0, showFeedbackOnCompletion = modeAtCapture != ReferenceRenderer.Mode.DAY) { frames ->
                if (frames == null) {
                    runOnUiThread {
                        releaseCaptureAndApplyPendingRebind()
                        setNightCaptureActive(false)
                        pendingPhotoCount = (pendingPhotoCount - 1).coerceAtLeast(0)
                        refreshShutterAvailability()
                        message("Photo stack capture failed; try again with the phone steadier.")
                        updateStatus()
                    }
                } else {
                    runOnUiThread {
                        releaseCaptureAndApplyPendingRebind()
                        setNightCaptureActive(false)
                        refreshShutterAvailability()
                        setStatusMessage("Building photo stack…")
                        showQueueStatus()
                    }
                    enqueuePhoto {
                        try {
                            var guide: PortraitBlur.StackGuide? = null
                            val merged = timed("stack merge") {
                                if (modeAtCapture == ReferenceRenderer.Mode.CLOSE_UP && !infinityFocusAtCapture) {
                                    fun focusAt(w: Int, h: Int) = mapFocusToFrame(focusXAtCapture, focusYAtCapture,
                                        previewSize.width, previewSize.height, w, h, facingAtCapture == CameraSelector.LENS_FACING_FRONT)
                                    NightBurstMerger.mergeDetail(frames, ::focusAt) { base, frame ->
                                        PortraitBlur.prepareStack(this@MainActivity, base, focusAt(base.width, base.height), frame.depth)
                                            .also { guide = it }
                                    }
                                } else NightBurstMerger.mergeDetail(frames)
                            }
                            processCapturedBitmap(merged, zoom, focusXAtCapture, focusYAtCapture,
                                facingAtCapture, modeAtCapture, strengthAtCapture, finishAtCapture, nightEnhanceAtCapture, infinityFocusAtCapture, effectsAtCapture, bokehLevelAtCapture, previewSize, captureExif(frames.first().jpegBytes), guide)
                        } catch (e: Exception) {
                            runOnUiThread {
                                pendingPhotoCount = (pendingPhotoCount - 1).coerceAtLeast(0)
                                refreshShutterAvailability()
                                message("Photo stack failed: ${e.localizedMessage ?: "unknown error"}")
                                updateStatus()
                            }
                        }
                    }
                }
            }
            return
        }

        val captureRequestedAt = SystemClock.elapsedRealtime()
        capture.takePicture(cameraExecutor, object : ImageCapture.OnImageCapturedCallback() {
            override fun onCaptureStarted() {
                runOnUiThread {
                    if (modeAtCapture != ReferenceRenderer.Mode.DAY && modeAtCapture != ReferenceRenderer.Mode.NIGHT && modeAtCapture != ReferenceRenderer.Mode.LONG_EXPOSURE) setStatusMessage("Taking photo…")
                }
            }

            override fun onCaptureProcessProgressed(progress: Int) {
                runOnUiThread {
                    if (modeAtCapture != ReferenceRenderer.Mode.DAY && modeAtCapture != ReferenceRenderer.Mode.NIGHT && modeAtCapture != ReferenceRenderer.Mode.LONG_EXPOSURE) setStatusMessage("Taking photo · $progress%")
                }
            }

            override fun onCaptureSuccess(image: ImageProxy) {
                android.util.Log.d("UltraToneTiming", "capture delivery ${SystemClock.elapsedRealtime() - captureRequestedAt} ms")
                val jpeg = try {
                    check(image.format == android.graphics.ImageFormat.JPEG ||
                        (android.os.Build.VERSION.SDK_INT >= 34 && image.format == android.graphics.ImageFormat.JPEG_R)) {
                        "Camera returned an unsupported image format"
                    }
                    val buffer = image.planes.firstOrNull()?.buffer?.duplicate() ?: error("Camera returned no image data")
                    PhotoQueueBudget.observe(buffer.remaining(), image.width, image.height)
                    ByteArray(buffer.remaining()).also { buffer.get(it) }
                } catch (e: Exception) {
                    image.close()
                    runOnUiThread {
                        releaseCaptureAndApplyPendingRebind()
                        setNightCaptureActive(false)
                        pendingPhotoCount = (pendingPhotoCount - 1).coerceAtLeast(0)
                        refreshShutterAvailability()
                        message("Capture failed: ${e.localizedMessage ?: "camera error"}")
                        updateStatus()
                    }
                    return
                }
                val rotation = image.imageInfo.rotationDegrees
                val depthSample = sensorDepth?.takeIf { kotlin.math.abs(zoom - 1f) < 0.001f }?.match(image.imageInfo.timestamp, rotation)
                image.close()
                if (modeAtCapture != ReferenceRenderer.Mode.DAY) runOnUiThread { showPolaroidFeedback() }
                runOnUiThread {
                    releaseCaptureAndApplyPendingRebind()
                    setNightCaptureActive(false)
                    refreshShutterAvailability()
                    if (modeAtCapture != ReferenceRenderer.Mode.NIGHT) {
                        setStatusMessage("Processing photo…")
                        showQueueStatus()
                    }
                }
                enqueuePhoto {
                    try {
                        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
                        BitmapFactory.decodeByteArray(jpeg, 0, jpeg.size, bounds)
                        val options = decodeOptions(bounds.outWidth, bounds.outHeight)
                        val bitmap = timed("decode") { BitmapFactory.decodeByteArray(jpeg, 0, jpeg.size,
                            options) ?: error("Could not decode captured image") }
                        android.util.Log.d("UltraToneQuality",
                            "input mode=$modeAtCapture jpeg=${bounds.outWidth}x${bounds.outHeight} bytes=${jpeg.size} " +
                                "sample=${options.inSampleSize} decoded=${bitmap.width}x${bitmap.height}")
                        processCapturedBitmap(rotate(bitmap, rotation), zoom, focusXAtCapture, focusYAtCapture,
                            facingAtCapture, modeAtCapture, strengthAtCapture, finishAtCapture, nightEnhanceAtCapture, infinityFocusAtCapture, effectsAtCapture, bokehLevelAtCapture, previewSize, captureExif(jpeg), sensorSample = depthSample)
                    } catch (e: Exception) {
                        runOnUiThread {
                            pendingPhotoCount = (pendingPhotoCount - 1).coerceAtLeast(0)
                            refreshShutterAvailability()
                            message("Photo processing failed: ${e.localizedMessage ?: "unknown error"}")
                            updateStatus()
                        }
                    }
                }
            }

            override fun onError(error: ImageCaptureException) {
                runOnUiThread {
                    if (hdrAtCapture) {
                        // A device may advertise Ultra HDR yet fail to deliver a
                        // frame. Restore standard capture for the current session.
                        boundCamera?.cameraInfo?.let { info ->
                            runCatching { Camera2CameraInfo.from(info).cameraId }.getOrNull()
                                ?.let { rejectedUltraHdrCameras.add(it) }
                        }
                        cameraRebindPending = true
                    }
                    releaseCaptureAndApplyPendingRebind()
                    setNightCaptureActive(false)
                    pendingPhotoCount = (pendingPhotoCount - 1).coerceAtLeast(0)
                    refreshShutterAvailability()
                    message(if (hdrAtCapture) "Ultra HDR capture failed; switched to standard JPEG. Try again."
                        else "Capture failed: ${error.message ?: "camera error"}")
                    updateStatus()
                }
            }
        })
    }

    private fun showPolaroidFeedback() {
        if (!::photoFeedbackLayer.isInitialized || photoFeedbackLayer.width == 0) return
        val activePreview = when {
            processedPreviewView.visibility == View.VISIBLE -> processedPreviewView
            previewView.visibility == View.VISIBLE -> previewView
            else -> return
        }
        val frame = object : View(this) {
            private val paint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.WHITE }
            override fun onDraw(canvas: Canvas) {
                super.onDraw(canvas)
                val aspect = if (activePreview === processedPreviewView) {
                    processedPreviewBitmap?.let { it.width.toFloat() / it.height.coerceAtLeast(1) }
                        ?: previewContentAspectRatio()
                } else previewContentAspectRatio()
                val rect = fitCenterContentRect(width, height, aspect) ?: return
                val edge = dp(5).toFloat()
                val bottomEdge = dp(23).toFloat()
                canvas.drawRect(rect.left, rect.top, rect.right, rect.top + edge, paint)
                canvas.drawRect(rect.left, rect.top, rect.left + edge, rect.bottom, paint)
                canvas.drawRect(rect.right - edge, rect.top, rect.right, rect.bottom, paint)
                canvas.drawRect(rect.left, rect.bottom - bottomEdge, rect.right, rect.bottom, paint)
            }
        }.apply {
            setWillNotDraw(false)
            isClickable = false
            isFocusable = false
            translationX = activePreview.translationX
            translationY = activePreview.translationY
            pivotX = activePreview.width / 2f
            pivotY = activePreview.height / 2f
        }
        photoFeedbackLayer.removeAllViews()
        photoFeedbackLayer.addView(frame, FrameLayout.LayoutParams(
            activePreview.width, activePreview.height
        ).apply {
            leftMargin = activePreview.left
            topMargin = activePreview.top
        })
        activePreview.animate().cancel()
        frame.animate().cancel()
        activePreview.scaleX = 1f
        activePreview.scaleY = 1f
        frame.scaleX = 1f
        frame.scaleY = 1f
        activePreview.animate().scaleX(0.94f).scaleY(0.94f).setDuration(85L)
            .withEndAction { activePreview.animate().scaleX(1f).scaleY(1f).setDuration(190L).start() }
            .start()
        frame.animate().scaleX(0.94f).scaleY(0.94f).setDuration(85L)
            .withEndAction {
                frame.animate().alpha(0f).scaleX(1f).scaleY(1f).setDuration(190L)
                    .withEndAction { photoFeedbackLayer.removeView(frame) }.start()
            }
            .start()
    }

    private fun captureNightFrames(
        capture: ImageCapture,
        frames: MutableList<NightBurstMerger.Frame>,
        index: Int,
        totalFrames: Int = 2,
        showFeedbackOnCompletion: Boolean = true,
        onComplete: (List<NightBurstMerger.Frame>?) -> Unit
    ) {
        if (index >= totalFrames) {
            if (showFeedbackOnCompletion) runOnUiThread { showPolaroidFeedback() }
            onComplete(frames.toList())
            return
        }
        val captureRequestedAt = SystemClock.elapsedRealtime()
        capture.takePicture(cameraExecutor, object : ImageCapture.OnImageCapturedCallback() {
                override fun onCaptureSuccess(image: ImageProxy) {
                    android.util.Log.d("UltraToneTiming", "capture delivery ${SystemClock.elapsedRealtime() - captureRequestedAt} ms")
                    var nextFrame: NightBurstMerger.Frame? = null
                    try {
                        // Defensive against a format change requested while a shutter
                        // callback is in flight; stack always uses the SDR base.
                        check(image.format == android.graphics.ImageFormat.JPEG ||
                            (android.os.Build.VERSION.SDK_INT >= 34 && image.format == android.graphics.ImageFormat.JPEG_R)) {
                            "Night capture returned an unsupported image format"
                        }
                        val buffer = image.planes.firstOrNull()?.buffer?.duplicate()
                            ?: error("Night capture returned no image data")
                        PhotoQueueBudget.observe(buffer.remaining(), image.width, image.height)
                        val jpeg = ByteArray(buffer.remaining())
                        buffer.get(jpeg)
                        nextFrame = NightBurstMerger.Frame(jpeg, image.imageInfo.rotationDegrees, sensorDepth?.takeIf { kotlin.math.abs(currentZoomRatio - 1f) < 0.001f }?.match(image.imageInfo.timestamp, image.imageInfo.rotationDegrees))
                    } catch (_: Exception) { }
                    image.close()
                    if (nextFrame == null) {
                        onComplete(null)
                        return
                    }
                    frames += nextFrame
                    if (index + 1 < totalFrames) {
                        runOnUiThread { setNightCaptureProgress(index + 2, totalFrames) }
                    }
                    captureNightFrames(capture, frames, index + 1, totalFrames, showFeedbackOnCompletion, onComplete)
                }
                override fun onError(error: ImageCaptureException) { onComplete(null) }
            })
    }

    private inline fun <T> timed(stage: String, action: () -> T): T {
        val start = SystemClock.elapsedRealtime()
        return try { action() } finally {
            android.util.Log.d("UltraToneTiming", "$stage ${SystemClock.elapsedRealtime() - start} ms")
        }
    }

    private fun enqueuePhoto(action: () -> Unit) {
        val queued = SystemClock.elapsedRealtime()
        photoProcessingExecutor.execute {
            android.util.Log.d("UltraToneTiming", "queue wait ${SystemClock.elapsedRealtime() - queued} ms")
            timed("photo processing") { action() }
        }
    }

    private fun processCapturedBitmap(
        upright: Bitmap,
        zoom: Float,
        focusXAtCapture: Float,
        focusYAtCapture: Float,
        facingAtCapture: Int,
        modeAtCapture: ReferenceRenderer.Mode,
        strengthAtCapture: Float,
        finishAtCapture: ReferenceRenderer.Finish,
        nightEnhanceAtCapture: Boolean = false,
        infinityFocusAtCapture: Boolean = false,
        effectsAtCapture: ReferenceRenderer.Effects = ReferenceRenderer.Effects(),
        bokehLevelAtCapture: Int = 0,
        previewSize: Size,
        exif: Map<String, String>,
        stackGuide: PortraitBlur.StackGuide? = null,
        sensorSample: SensorDepth.Sample? = null
    ) {
        var style: Bitmap? = null
        var enhanced: Bitmap? = null
        var final: Bitmap? = null
        try {
            val focus = mapFocusToFrame(
                focusXAtCapture, focusYAtCapture, previewSize.width, previewSize.height,
                upright.width, upright.height, facingAtCapture == CameraSelector.LENS_FACING_FRONT
            )
            val needsBokeh = modeAtCapture == ReferenceRenderer.Mode.CLOSE_UP && !infinityFocusAtCapture
            // Analyse original lighting before allocating the full-resolution styled bitmap.
            // A photo stack already has a guide: reuse it without running inference again.
            val portraitGuide = if (needsBokeh) (try {
                stackGuide ?: timed("depth analysis") {
                    PortraitBlur.prepareStack(applicationContext, upright, focus, sensorSample, includeStackWeights = false)
                }
            } catch (_: Exception) { null }) else null
            val imageForStyle = if (nightEnhanceAtCapture && modeAtCapture == ReferenceRenderer.Mode.NIGHT) {
                NightEnhancement.apply(upright).also { enhanced = it }
            } else upright
            // Colour/B&W, Sculpt, Glow and Vignette share this single pixel pass.
            val renderEffects = if (nightEnhanceAtCapture && modeAtCapture == ReferenceRenderer.Mode.NIGHT &&
                effectsAtCapture.shadowRecovery > 0f) {
                effectsAtCapture.copy(shadowRecovery = effectsAtCapture.shadowRecovery * 0.65f)
            } else effectsAtCapture
            val styled = timed("grade") { ReferenceRenderer.render(imageForStyle, strengthAtCapture, modeAtCapture, zoom, finishAtCapture, renderEffects) }
            style = styled
            // Retain genuine camera luminance headroom only for a single ordinary
            // capture with matching geometry. Never attach a stale map after stacking,
            // long exposure or synthetic Bokeh. The grade itself remains unchanged.
            if (UltraHdrOutput.eligible(modeAtCapture, macro = false, stack = false) &&
                stackGuide == null && imageForStyle === upright &&
                UltraHdrOutput.hasGainmap(upright)) {
                timed("HDR gain map") { UltraHdrOutput.retainCameraHeadroom(upright,styled) }
            }
            // Neither Bokeh nor JPEG saving needs the original or enhanced bitmap now.
            enhanced?.takeIf { !it.isRecycled }?.recycle()
            upright.recycle()
            val portrait = if (portraitGuide != null) (try {
                timed("bokeh") { PortraitBlur.applyStack(styled, portraitGuide, focus, bokehLevelAtCapture) }
            } catch (_: Exception) { null }) else null
            val rendered = portrait?.bitmap ?: styled
            final = rendered
            runOnUiThread { setStatusMessage("Saving photo…") }
            val uri = timed("gallery save") { saveBitmap(rendered, exif) }
            lastPhotoUri = uri
            val savedPortrait = portrait
            if (rendered !== styled) styled.recycle()
            runOnUiThread {
                pendingPhotoCount = (pendingPhotoCount - 1).coerceAtLeast(0)
                refreshShutterAvailability()
                if (!isDestroyed) updateThumbnail(rendered)
                message(if (modeAtCapture == ReferenceRenderer.Mode.CLOSE_UP && !infinityFocusAtCapture && savedPortrait?.usedDepth != true && savedPortrait?.subjectDetected != true)
                    "Saved; Bokeh blur could not detect usable depth or a person" else if (pendingPhotoCount > 0)
                    "Photo saved; processing the next photo" else "Photo saved to Pictures/UltraTone")
                rendered.recycle()
                updateStatus()
            }
        } catch (e: Exception) {
            final?.takeIf { it !== style }?.recycle()
            style?.recycle()
            runOnUiThread {
                pendingPhotoCount = (pendingPhotoCount - 1).coerceAtLeast(0)
                refreshShutterAvailability()
                message("Photo processing failed: ${e.localizedMessage ?: "unknown error"}")
                updateStatus()
            }
        } finally {
            enhanced?.takeIf { !it.isRecycled }?.recycle()
            if (!upright.isRecycled) upright.recycle()
        }
    }

    private fun captureExif(jpeg: ByteArray): Map<String, String> =
        try { jpeg.inputStream().use { captureExif(ExifInterface(it)) } } catch (_: Exception) { emptyMap() }

    private fun captureExif(source: ExifInterface): Map<String, String> = listOf(
        ExifInterface.TAG_MAKE, ExifInterface.TAG_MODEL, ExifInterface.TAG_DATETIME_ORIGINAL,
        ExifInterface.TAG_EXPOSURE_TIME, ExifInterface.TAG_F_NUMBER, ExifInterface.TAG_FOCAL_LENGTH,
        ExifInterface.TAG_FOCAL_LENGTH_IN_35MM_FILM, ExifInterface.TAG_PHOTOGRAPHIC_SENSITIVITY
    ).mapNotNull { tag -> source.getAttribute(tag)?.let { tag to it } }.toMap()

    private fun saveBitmap(bitmap: Bitmap, exif: Map<String, String>): Uri {
        val values = ContentValues().apply {
            put(MediaStore.Images.Media.DISPLAY_NAME, "UltraTone-${System.currentTimeMillis()}.jpg")
            put(MediaStore.Images.Media.MIME_TYPE, "image/jpeg")
            if (android.os.Build.VERSION.SDK_INT >= 29) {
                put(MediaStore.Images.Media.RELATIVE_PATH, "Pictures/UltraTone")
                put(MediaStore.Images.Media.IS_PENDING, 1)
            }
        }
        val uri = contentResolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values)
            ?: error("Could not create photo in gallery")
        try {
            val hdrSaved=if (UltraHdrOutput.hasGainmap(bitmap)) {
                try {
                    timed("Ultra HDR encode and write") { saveUltraHdr(bitmap,exif,uri) }
                    true
                } catch (e: Exception) {
                    // If encoding/metadata/validation fails, retain a valid photo.
                    android.util.Log.w("UltraToneQuality","HDR save failed; writing SDR instead",e)
                    UltraHdrOutput.removeGainmap(bitmap)
                    false
                }
            } else false
            if (!hdrSaved) {
                timed("JPEG encode and write") {
                    contentResolver.openOutputStream(uri,"wt").use { stream ->
                        if (stream == null || !bitmap.compress(Bitmap.CompressFormat.JPEG,
                                StillPhotoQuality.OUTPUT_JPEG_QUALITY, stream)) error("Photo encoding failed")
                    }
                }
                if (exif.isNotEmpty()) {
                    contentResolver.openFileDescriptor(uri, "rw").use { descriptor ->
                        val output = ExifInterface(requireNotNull(descriptor).fileDescriptor)
                        for ((tag, value) in exif) output.setAttribute(tag, value)
                        output.setAttribute(ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_NORMAL.toString())
                        output.saveAttributes()
                    }
                }
            }
            if (android.os.Build.VERSION.SDK_INT >= 29) {
                val publish = ContentValues().apply { put(MediaStore.Images.Media.IS_PENDING, 0) }
                check(contentResolver.update(uri, publish, null, null) == 1) { "Could not publish photo" }
            }
        } catch (e: Exception) {
            contentResolver.delete(uri, null, null)
            throw e
        }
        android.util.Log.d("UltraToneQuality",
            "saved=${bitmap.width}x${bitmap.height} jpegQuality=${StillPhotoQuality.OUTPUT_JPEG_QUALITY}")
        return uri
    }

    /** Use a tiny EXIF carrier only. The full-resolution JPEG/R is never
     * rewritten by ExifInterface, which can invalidate its MPF offsets. */
    private fun hdrExifSegment(bitmap: Bitmap, exif: Map<String,String>): ByteArray? {
        if (exif.isEmpty()) return null
        val carrier=java.io.File.createTempFile("ultratone-exif-", ".jpg",cacheDir)
        try {
            val tiny=Bitmap.createBitmap(1,1,Bitmap.Config.ARGB_8888)
            try { carrier.outputStream().use { check(tiny.compress(Bitmap.CompressFormat.JPEG,80,it)) } }
            finally { tiny.recycle() }
            val metadata=ExifInterface(carrier.absolutePath)
            for ((tag,value) in exif) metadata.setAttribute(tag,value)
            metadata.setAttribute(ExifInterface.TAG_ORIENTATION,ExifInterface.ORIENTATION_NORMAL.toString())
            metadata.setAttribute(ExifInterface.TAG_IMAGE_WIDTH,bitmap.width.toString())
            metadata.setAttribute(ExifInterface.TAG_IMAGE_LENGTH,bitmap.height.toString())
            metadata.setAttribute(ExifInterface.TAG_PIXEL_X_DIMENSION,bitmap.width.toString())
            metadata.setAttribute(ExifInterface.TAG_PIXEL_Y_DIMENSION,bitmap.height.toString())
            metadata.saveAttributes()
            return HdrJpegMetadata.exifSegment(carrier)
        } finally { carrier.delete() }
    }

    private fun verifyUltraHdr(uri: Uri) {
        fun verifyGainmap(sample: Int): Boolean {
            val verify=contentResolver.openInputStream(uri).use {
                BitmapFactory.decodeStream(it,null,BitmapFactory.Options().apply { inSampleSize=sample })
            } ?: return false
            return try { UltraHdrOutput.hasGainmap(verify) } finally { verify.recycle() }
        }
        // Some Android decoders omit auxiliary data on downsampled decode.
        check(verifyGainmap(4) || verifyGainmap(1)) { "Saved JPEG has no readable HDR gainmap" }
    }

    /** Encode directly to the unpublished gallery item. Only the JPEG header
     * is buffered; EXIF is inserted and MPF offsets fixed as the encoder writes.
     * The primary JPEG and gain-map image are otherwise byte-for-byte unchanged. */
    private fun saveUltraHdr(bitmap: Bitmap, exif: Map<String,String>, uri: Uri) {
        val segment=timed("HDR EXIF") { hdrExifSegment(bitmap,exif) }
        val shape=UltraHdrOutput.encodingShape(bitmap)
        if (directUltraHdrSupported) {
            try {
                timed("HDR direct encode") {
                    contentResolver.openOutputStream(uri,"wt").use { stream ->
                        requireNotNull(stream)
                        val output=stream.buffered(64*1024)
                        val writer=HdrJpegMetadata.DirectWriter(output,segment)
                        check(bitmap.compress(Bitmap.CompressFormat.JPEG,StillPhotoQuality.OUTPUT_JPEG_QUALITY,writer))
                        writer.finish()
                        output.flush()
                    }
                }
                // The first file of each output geometry receives an actual
                // Android decoder check; subsequent files already had their
                // MPF index, declared lengths and SOI/EOI markers checked during
                // the write. Do not decode the entire just-encoded image again.
                if (shape !in verifiedUltraHdrShapes) {
                    timed("HDR first-shape decode verification") { verifyUltraHdr(uri) }
                    verifiedUltraHdrShapes.add(shape)
                }
                android.util.Log.d("UltraToneQuality","Verified HDR JPEG structure (direct)")
                return
            } catch (e: Exception) {
                // Nonstandard encoder layouts still have the previous path.
                // Do not repeatedly attempt a rejected fast path in this session.
                directUltraHdrSupported=false
                verifiedUltraHdrShapes.remove(shape)
                android.util.Log.w("UltraToneQuality","HDR direct writer unavailable; retrying established writer",e)
            }
        }
        val encoded=java.io.File.createTempFile("ultratone-hdr-", ".jpg",cacheDir)
        try {
            timed("HDR fallback encode") {
                encoded.outputStream().buffered(64*1024).use {
                    check(bitmap.compress(Bitmap.CompressFormat.JPEG,StillPhotoQuality.OUTPUT_JPEG_QUALITY,it))
                }
            }
            timed("HDR fallback copy") {
                contentResolver.openOutputStream(uri,"wt").use { stream ->
                    requireNotNull(stream)
                    if (segment==null) encoded.inputStream().use { it.copyTo(stream) }
                    else HdrJpegMetadata.copyWithExif(encoded,segment,stream)
                }
            }
            timed("HDR fallback decode verification") { verifyUltraHdr(uri) }
            android.util.Log.d("UltraToneQuality","Verified Ultra HDR JPEG (compatibility writer)")
        } finally { encoded.delete() }
    }

    private fun updateThumbnail(bitmap: Bitmap) {
        thumbnailGeneration++
        val thumb = android.media.ThumbnailUtils.extractThumbnail(bitmap, 80, 80)
        thumbnailButton.setImageBitmap(thumb)
    }

    private fun restorePendingStitchIfNeeded(){
        if(!::sphereSession.isInitialized)return
        val stitch=SphereProcessingJob.current?:return
        if(!sphereSession.isProcessing&&!sphereSession.entered&&!isBusy&&!longExposureHoldActive)
            enterSphereMode(stitch.mode,restore=stitch)
    }

    override fun onResume() {
        super.onResume()
        focusIndicatorHandler.removeCallbacks(queueRefresh)
        // Recover the application-scoped job if an Activity was replaced
        // (or an earlier UI callback failed before acknowledging it).
        restorePendingStitchIfNeeded()
        if(::sphereSession.isInitialized)sphereSession.resume()
        if(!::sphereSession.isInitialized||!sphereSession.isProcessing){
            focusIndicatorHandler.removeCallbacks(queueRefresh)
            focusIndicatorHandler.post(queueRefresh)
            refreshLatestThumbnail()
        }
    }

    private fun refreshLatestThumbnail(){
        if (!::thumbnailButton.isInitialized) return
        val generation = ++thumbnailGeneration
        thumbnailExecutor.execute {
            val result = runCatching {
                val modern = android.os.Build.VERSION.SDK_INT >= 29
                val filter = if (modern) "relative_path IN (?, ?) AND is_pending = 0" else "_display_name LIKE ?"
                val args = if (modern) arrayOf("Pictures/UltraTone/", "Pictures/UltraTone") else arrayOf("UltraTone-%.jpg")
                contentResolver.query(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, arrayOf("_id"),
                    filter, args, "date_added DESC, _id DESC")?.use { rows ->
                    if (!rows.moveToFirst()) null else {
                        val id = rows.getLong(0)
                        val uri = android.content.ContentUris.withAppendedId(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, id)
                        val bitmap = if (modern) contentResolver.loadThumbnail(uri, Size(80, 80), null)
                        else @Suppress("DEPRECATION") MediaStore.Images.Thumbnails.getThumbnail(
                            contentResolver, id, MediaStore.Images.Thumbnails.MINI_KIND, null)
                        uri to bitmap
                    }
                }
            }
            runOnUiThread {
                if (!isDestroyed && generation == thumbnailGeneration && result.isSuccess) {
                    lastPhotoUri = result.getOrNull()?.first
                    val bitmap = result.getOrNull()?.second
                    if (bitmap != null) thumbnailButton.setImageBitmap(bitmap)
                    else thumbnailButton.setImageResource(android.R.drawable.ic_menu_gallery)
                }
            }
        }
    }

    private fun loadUri(uri: Uri) {
        setStatusMessage("Opening photo…")
        cameraExecutor.execute {
            try {
                val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
                contentResolver.openInputStream(uri).use { BitmapFactory.decodeStream(it, null, bounds) }
                val decoded = contentResolver.openInputStream(uri).use { BitmapFactory.decodeStream(it, null, decodeOptions(bounds.outWidth, bounds.outHeight)) }
                    ?: error("Unsupported photo")
                val importedTags = try { contentResolver.openInputStream(uri)?.use { captureExif(ExifInterface(it)) }.orEmpty() } catch (_: Exception) { emptyMap() }
                val upright = orient(decoded, uri)
                runOnUiThread {
                    importedExif = importedTags
                    renderedBitmap = null
                    sourceBitmap = upright
                    previewView.visibility = View.GONE
                    imageView.visibility = View.VISIBLE
                    zoomRow.visibility = View.GONE
                    updateLongExposureHint()
                    modeSelector.visibility = View.VISIBLE
                    finishRow.visibility = View.VISIBLE
                    setCaptureControlsVisible(false)
                    editControls.visibility = View.VISIBLE
                    exposureRow.visibility = View.GONE
                    detailMergeButton.visibility = View.GONE
                    if (::photoQualityRow.isInitialized) photoQualityRow.visibility = View.GONE
                    nightEnhancementButton.visibility = View.GONE
                    creativeEffectsRow.visibility = View.GONE
                    infinityFocusButton.visibility = View.GONE
                    renderImported(upright)
                }
            } catch (e: Exception) { runOnUiThread { message("Could not open photo: ${e.localizedMessage ?: "unsupported file"}") } }
        }
    }

    private fun renderImported(source: Bitmap) {
        val mode = activeMode
        val bokehLevelForRender = bokehLevel
        val effects = currentEffects()
        val renderStrength = styleStrength
        val finish = activeFinish
        cameraExecutor.execute {
            try {
                val styled = ReferenceRenderer.render(source, renderStrength, mode, finish = finish, effects = effects)
                val focus = mapFocusToFrame(
                    focusX, focusY, processedPreviewView.width, processedPreviewView.height,
                    source.width, source.height, false
                )
                val portrait = if (mode == ReferenceRenderer.Mode.CLOSE_UP) (try {
                    PortraitBlur.apply(this@MainActivity, styled, focus.first, focus.second, bokehLevelForRender)
                } catch (_: Exception) { null }) else null
                val output = portrait?.bitmap ?: styled
                if (output !== styled) styled.recycle()
                runOnUiThread {
                    if (isDestroyed || sourceBitmap !== source) { output.recycle(); return@runOnUiThread }
                    renderedBitmap = output
                    imageView.setImageBitmap(output)
                    status.visibility = View.GONE
                }
            } catch (e: Exception) { runOnUiThread { message("Processing failed: ${e.localizedMessage ?: "not enough memory"}") } }
        }
    }

    private fun savePhoto() {
        val bitmap = renderedBitmap ?: run { message("Choose a photo first."); return }
        // The save task holds an immutable render until encoding completes.
        val tags = importedExif
        cameraExecutor.execute {
            try {
                val uri = saveBitmap(bitmap, tags)
                lastPhotoUri = uri
                runOnUiThread { updateThumbnail(bitmap); message("Saved to Pictures/UltraTone") }
            } catch (e: Exception) { runOnUiThread { message("Save failed: ${e.localizedMessage ?: "storage error"}") } }
        }
    }

    private fun showCamera() {
        sourceBitmap = null
        renderedBitmap = null
        imageView.setImageDrawable(null)
        imageView.visibility = View.GONE
        processedPreviewView.setImageDrawable(null)
        processedPreviewView.visibility = View.GONE
        retirePreviewBitmap(processedPreviewBitmap)
        processedPreviewBitmap = null
        previewView.visibility = View.VISIBLE
        infinityFocusButton.visibility = View.VISIBLE
        updateInfinityFocusButton()
        zoomRow.visibility = View.VISIBLE
        setCaptureControlsVisible(true)
        editControls.visibility = View.GONE
        if (cameraProvider != null) bindCamera()
        updateLongExposureHint()
    }

    /** Let the render thread finish any queued draw before releasing an old preview bitmap. */
    private fun retirePreviewBitmap(bitmap: Bitmap?) {
        if (bitmap == null || bitmap.isRecycled) return
        previewBitmapRetireHandler.postDelayed({
            if (bitmap !== processedPreviewBitmap && !bitmap.isRecycled) bitmap.recycle()
        }, 1_200L)
    }

    private fun decodeOptions(width: Int, height: Int): BitmapFactory.Options {
        return BitmapFactory.Options().apply {
            inSampleSize = StillPhotoQuality.decodeSampleSize(width, height)
            inPreferredConfig = Bitmap.Config.ARGB_8888
        }
    }

    /** Map a tap through PreviewView's FIT_CENTER letterboxing onto the full captured frame. */
    private fun mapFocusToFrame(
        x: Float, y: Float, viewWidth: Int, viewHeight: Int,
        frameWidth: Int, frameHeight: Int, mirrored: Boolean
    ): Pair<Float, Float> {
        val scale = minOf(viewWidth.coerceAtLeast(1) / frameWidth.coerceAtLeast(1).toFloat(),
            viewHeight.coerceAtLeast(1) / frameHeight.coerceAtLeast(1).toFloat())
        val renderedWidth = frameWidth * scale
        val renderedHeight = frameHeight * scale
        val offsetX = (viewWidth - renderedWidth) / 2f
        val offsetY = (viewHeight - renderedHeight) / 2f
        var mappedX = ((x * viewWidth - offsetX) / renderedWidth.coerceAtLeast(1f)).coerceIn(0f, 1f)
        var mappedY = ((y * viewHeight - offsetY) / renderedHeight.coerceAtLeast(1f)).coerceIn(0f, 1f)
        if (mirrored) mappedX = 1f - mappedX
        return mappedX to mappedY
    }

    private fun orient(bitmap: Bitmap, uri: Uri): Bitmap = try {
        contentResolver.openInputStream(uri).use { rotate(bitmap, ExifInterface(it!!).rotationDegrees) }
    } catch (_: Exception) { bitmap }

    private fun rotate(bitmap: Bitmap, degrees: Int): Bitmap {
        if (degrees == 0) return bitmap
        val matrix = Matrix().apply { postRotate(degrees.toFloat()) }
        // The sensor orientation is normally a right angle: copy pixels without
        // interpolation. Keep filtering for any non-orthogonal rotation.
        return Bitmap.createBitmap(bitmap, 0, 0, bitmap.width, bitmap.height, matrix,
            degrees % 90 != 0).also { if (it !== bitmap) bitmap.recycle() }
    }

    private fun setStatusMessage(text: String, hideAfterMs: Long? = null) {
        if(isSweepMode())return
        val generation = ++statusMessageGeneration
        status.text = text
        status.visibility = View.VISIBLE
        if (hideAfterMs != null) status.postDelayed({
            if (generation == statusMessageGeneration && !isBusy && pendingPhotoCount == 0) status.visibility = View.GONE
        }, hideAfterMs)
    }

    // The top pill is reserved for short-lived capture and save feedback.
    // Mode and finish selection are shown by their controls, so there is no idle status text.
    private fun updateStatus() = Unit

    private fun showQueueStatus() {
        if (pendingPhotoCount > 0) setStatusMessage("Processing photos · $pendingPhotoCount queued")
    }

    private fun refreshShutterAvailability() {
        if (!::shutterButton.isInitialized) return
        if(isSweepMode()){
            shutterButton.isEnabled=activeMode==ReferenceRenderer.Mode.LANDSCAPE && sphereSession.canStartPanorama
            shutterButton.alpha=if(shutterButton.isEnabled)1f else .42f
            shutterButton.contentDescription=if(activeMode==ReferenceRenderer.Mode.LANDSCAPE)"Start panorama" else "Automatic Photo Sphere capture"
            return
        }
        shutterButton.alpha=1f
        shutterButton.contentDescription="Take photo with the selected ${if(activeFinish==ReferenceRenderer.Finish.COLOUR) "colour" else "black and white"} style"
        shutterButton.isEnabled = longExposureHoldActive ||
            (imageCapture != null && !isBusy && PhotoProcessingService.pendingCount < maxPendingPhotos)
        updateLongExposureHint()
    }

    private fun pill(label: String, action: () -> Unit): TextView = TextView(this).apply {
        text = label
        textSize = 14f
        gravity = Gravity.CENTER
        setTextColor(Color.WHITE)
        background = rounded(0xff292b30.toInt(), 22)
        setOnClickListener { action() }
        isClickable = true
        contentDescription = label
    }

    private fun rounded(color: Int, radius: Int) = GradientDrawable().apply {
        setColor(color); cornerRadius = dp(radius).toFloat()
    }

    private fun roundedStroke(color: Int, strokeColor: Int, stroke: Int, radius: Int) = GradientDrawable().apply {
        setColor(color); setStroke(dp(stroke), strokeColor); cornerRadius = dp(radius).toFloat()
    }

    private fun dp(value: Int) = (value * resources.displayMetrics.density).toInt()
    private fun modeName(mode: ReferenceRenderer.Mode) = when (mode) {
        ReferenceRenderer.Mode.DAY -> "Day"
        ReferenceRenderer.Mode.NIGHT -> "Night"
        ReferenceRenderer.Mode.CLOSE_UP -> "Bokeh"
        ReferenceRenderer.Mode.SUNSET -> "Sunset"
        ReferenceRenderer.Mode.LONG_EXPOSURE -> "Long exp."
        ReferenceRenderer.Mode.LANDSCAPE -> "Landscape"
        ReferenceRenderer.Mode.SPHERE -> "Photo Sphere"
    }
    private fun message(text: String) = setStatusMessage(text, 2_800L)

    override fun onPause() {
        if (::coach.isInitialized) coach.close()
        if (longExposureHoldActive) finishLongExposureHold()
        if(::sphereSession.isInitialized)sphereSession.pause()
        lutPopup?.dismiss()
        focusIndicatorHandler.removeCallbacks(queueRefresh)
        super.onPause()
    }

    override fun onStop() {
        clearFocusIndicator()
        super.onStop()
    }

    override fun onDestroy() {
        if (::coach.isInitialized) coach.destroy()
        if(::sphereSession.isInitialized)sphereSession.destroy()
        focusIndicatorHandler.removeCallbacks(queueRefresh)
        lutPopup?.dismiss()
        lutExecutor.shutdownNow()
        helpTour?.dismiss()
        helpPrompt?.dismiss()
        guideDialog?.dismiss()
        supportDialog?.dismiss()
        clearFocusIndicator()
        longExposureHandler.removeCallbacks(longExposureTicker)
        super.onDestroy()
        sensorDepth?.close()
        sensorDepth = null
        zoomObserver?.let { boundCamera?.cameraInfo?.zoomState?.removeObserver(it) }
        liveCameraEffect?.close()
        liveCameraEffect = null
        thumbnailExecutor.shutdown()
        cameraExecutor.shutdown()
        analysisExecutor.execute { livePortraitProcessor?.close(); livePortraitProcessor = null }
        analysisExecutor.shutdown()
        sourceBitmap = null
        renderedBitmap = null
        processedPreviewView.setImageDrawable(null)
        retirePreviewBitmap(processedPreviewBitmap)
        processedPreviewBitmap = null
    }
}
