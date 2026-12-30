package ca.pwalker.ultratone

import android.app.Activity
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.graphics.drawable.GradientDrawable
import android.os.Handler
import android.os.Looper
import android.view.Gravity
import android.view.View
import android.widget.FrameLayout
import android.widget.LinearLayout
import android.widget.TextView
import androidx.camera.view.PreviewView
import java.io.File
import java.util.concurrent.Executors
import kotlin.math.max
import kotlin.math.roundToInt

internal object CoachNative {
    init { System.loadLibrary("sphere_native") }
    external fun analyze(pixels: IntArray, width: Int, height: Int, model: String): FloatArray?
    external fun release()
}

/** Explicitly opt-in coaching. No camera use case, camera settings or saved-photo changes. */
internal class CoachController(
    private val activity: Activity,
    private val root: FrameLayout,
    private val overlay: FrameLayout,
    private val preview: PreviewView,
    private val frameRect: () -> RectF?,
    private val mode: () -> String,
    private val eligible: () -> Boolean,
    private val onActiveChanged: (Boolean) -> Unit
) {
    private val handler = Handler(Looper.getMainLooper())
    private val worker = Executors.newSingleThreadExecutor()
    private var generation = 0
    private var inFlight = false
    private var destroyed = false
    private var scene: CoachLogic.Scene? = null
    private var selection: CoachLogic.Choice? = null
    private var targetKind: Int? = null
    private var targetX: Float? = null
    private var targetY: Float? = null
    private var modelPath: String? = null
    var isActive = false
        private set

    private fun dp(n: Int) = (n * activity.resources.displayMetrics.density).roundToInt()
    private fun background(color: Int) = GradientDrawable().apply {
        setColor(color)
        cornerRadius = dp(12).toFloat()
    }
    private fun text(size: Float, color: Int = Color.WHITE) = TextView(activity).apply {
        textSize = size
        setTextColor(color)
    }
    private val panel = LinearLayout(activity).apply {
        orientation = LinearLayout.VERTICAL
        background = this@CoachController.background(0xe91b1c20.toInt())
        setPadding(dp(10), dp(7), dp(10), dp(8))
        elevation = dp(6).toFloat()
        visibility = View.GONE
        isClickable = true
    }
    private val heading = text(13f, 0xffffd28c.toInt()).apply {
        setTypeface(null, android.graphics.Typeface.BOLD)
        text = "Camera Coach"
    }
    private val instruction = text(13f)
    private val lighting = text(11f, 0xffd1d1d7.toInt())
    private val choices = LinearLayout(activity).apply { orientation = LinearLayout.HORIZONTAL }
    private val guide = Guide(activity)
    private val scan = Runnable { scanFrame() }

    init {
        root.addView(guide, FrameLayout.LayoutParams(-1, -1))
        guide.visibility = View.GONE
        val header = LinearLayout(activity).apply {
            gravity = Gravity.CENTER_VERTICAL
            addView(heading, LinearLayout.LayoutParams(0, -2, 1f))
            addView(text(12f).apply {
                text = "Rescan"
                setPadding(dp(8), dp(7), dp(8), dp(7))
                setOnClickListener { rescan() }
            })
            addView(text(18f).apply {
                text = "×"
                gravity = Gravity.CENTER
                contentDescription = "Close Camera Coach"
                setPadding(dp(8), dp(4), dp(2), dp(4))
                setOnClickListener { close() }
            })
        }
        panel.addView(header)
        panel.addView(choices)
        panel.addView(instruction)
        panel.addView(lighting, LinearLayout.LayoutParams(-1, -2).apply { topMargin = dp(3) })
        overlay.addView(panel)
        layout(activity.resources.configuration.orientation == android.content.res.Configuration.ORIENTATION_LANDSCAPE)
    }

    fun layout(landscape: Boolean) {
        panel.layoutParams = if (landscape) FrameLayout.LayoutParams(dp(268), -2, Gravity.TOP or Gravity.START).apply {
            topMargin = dp(44); marginStart = dp(68)
        } else FrameLayout.LayoutParams(-1, -2, Gravity.TOP).apply {
            topMargin = dp(94); marginStart = dp(12); marginEnd = dp(12)
        }
        guide.invalidate()
    }

    fun open() {
        if (destroyed || isActive) return
        isActive = true
        panel.visibility = View.VISIBLE
        guide.visibility = View.VISIBLE
        onActiveChanged(true)
        rescan()
    }
    fun close() {
        if (!isActive) return
        isActive = false
        ++generation
        handler.removeCallbacks(scan)
        panel.visibility = View.GONE
        guide.visibility = View.GONE
        guide.advice = null
        scene = null
        selection = null
        onActiveChanged(false)
        worker.execute { runCatching { CoachNative.release() } }
    }
    fun destroy() {
        close()
        destroyed = true
        handler.removeCallbacks(scan)
        worker.shutdown()
    }
    fun rescan() {
        if (!isActive) return
        ++generation
        scene = null
        selection = null
        targetKind = null
        targetX = null
        targetY = null
        choices.removeAllViews()
        heading.text = "Camera Coach"
        instruction.text = "Checking the viewfinder…"
        lighting.text = ""
        lighting.visibility = View.GONE
        guide.advice = null
        guide.invalidate()
        handler.removeCallbacks(scan)
        handler.post(scan)
    }
    private fun schedule(delay: Long = 2000) {
        handler.removeCallbacks(scan)
        if (isActive && !destroyed) handler.postDelayed(scan, delay)
    }
    private fun scanFrame() {
        if (!isActive || destroyed) return
        if (inFlight || !eligible() || preview.previewStreamState.value != PreviewView.StreamState.STREAMING) {
            guide.visibility = View.GONE
            schedule(700)
            return
        }
        val rect = frameRect() ?: run { schedule(700); return }
        val token = generation
        val modeAtScan = mode()
        val bitmap = try { preview.bitmap } catch (_: Exception) { null }
        if (bitmap == null) { schedule(700); return }
        val pw = preview.width
        val ph = preview.height
        if (pw <= 0 || ph <= 0) { bitmap.recycle(); schedule(700); return }
        inFlight = true
        worker.execute {
            val result = try {
                // CameraX getBitmap() is a bitmap of the fitted view; exclude its black letterbox.
                val left = (rect.left * bitmap.width / pw).roundToInt().coerceIn(0, bitmap.width - 1)
                val top = (rect.top * bitmap.height / ph).roundToInt().coerceIn(0, bitmap.height - 1)
                val right = (rect.right * bitmap.width / pw).roundToInt().coerceIn(left + 1, bitmap.width)
                val bottom = (rect.bottom * bitmap.height / ph).roundToInt().coerceIn(top + 1, bitmap.height)
                val w = right - left
                val h = bottom - top
                val scale = minOf(1f, 416f / max(w, h))
                val sw = (w * scale).roundToInt()
                val sh = (h * scale).roundToInt()
                if (sw < 48 || sh < 48) null else {
                    val small = Bitmap.createBitmap(sw, sh, Bitmap.Config.ARGB_8888)
                    try {
                        Canvas(small).drawBitmap(bitmap, android.graphics.Rect(left, top, right, bottom),
                            RectF(0f, 0f, sw.toFloat(), sh.toFloat()), Paint(Paint.FILTER_BITMAP_FLAG))
                        val pixels = IntArray(sw*sh)
                        small.getPixels(pixels, 0, sw, 0, 0, sw, sh)
                        CoachNative.analyze(pixels, sw, sh, detectorFile())?.let(CoachLogic::parse)
                    } finally { small.recycle() }
                }
            } catch (_: Exception) { null }
            catch (_: LinkageError) { null }
            finally { bitmap.recycle() }
            handler.post {
                inFlight = false
                if (!isActive || destroyed) return@post
                if (token == generation && modeAtScan == mode() && eligible()) {
                    if (result == null) {
                        instruction.text = "Could not read the viewfinder. Try Rescan."
                        guide.advice = null
                        guide.invalidate()
                    } else showScene(result, modeAtScan)
                }
                schedule()
            }
        }
    }

    private fun detectorFile(): String {
        modelPath?.let { return it }
        return try {
            // Use the existing NanoDet asset. A distinct cache file avoids interfering with a sphere job.
            val file = File(activity.cacheDir, "coach-nanodet-4b82da99.onnx")
            if (!file.isFile || file.length() != 3_800_954L) {
                val tmp = File.createTempFile("coach-", ".onnx", activity.cacheDir)
                try {
                    activity.assets.open("sphere_nanodet.onnx").use { input ->
                        tmp.outputStream().use { input.copyTo(it) }
                    }
                    check(tmp.length() == 3_800_954L)
                    check(file.delete() || !file.exists())
                    check(tmp.renameTo(file))
                } finally { tmp.delete() }
            }
            file.absolutePath.also { modelPath = it }
        } catch (_: Exception) { "".also { modelPath = it } }
    }

    private fun showScene(newScene: CoachLogic.Scene, modeAtScan: String) {
        scene = newScene
        // Keep the chosen photographic interpretation stable while the user reframes.
        if (selection == null) {
            choose(CoachLogic.choices(newScene).first())
        } else render(modeAtScan)
    }
    private fun choose(choice: CoachLogic.Choice) {
        val current = scene ?: return
        selection = choice
        val subject = current.primary()
        targetKind = if (choice == CoachLogic.Choice.SUBJECT || choice == CoachLogic.Choice.DETAIL) subject?.kind else null
        targetX = null
        targetY = null
        val initial = CoachLogic.advice(current, choice, mode(), targetKind)
        targetX = initial.targetX
        targetY = initial.targetY
        choices.removeAllViews()
        val options = CoachLogic.choices(current).toMutableList()
        if (choice !in options) options.add(0, choice)
        for (item in options) {
            choices.addView(text(12f, if (item == choice) 0xffffd28c.toInt() else Color.WHITE).apply {
                text = item.label
                gravity = Gravity.CENTER
                background = this@CoachController.background(if (item == choice) 0xff44413d.toInt() else 0xff303137.toInt())
                isSelected = item == choice
                setOnClickListener { choose(item) }
            }, LinearLayout.LayoutParams(0, dp(32), 1f).apply {
                marginEnd = dp(4); bottomMargin = dp(5)
            })
        }
        render(mode())
    }
    private fun render(currentMode: String) {
        val snapshot = scene ?: return
        val selected = selection ?: return
        val advice = CoachLogic.advice(snapshot, selected, currentMode, targetKind, targetX, targetY)
        heading.text = advice.title
        instruction.text = advice.instruction
        lighting.text = if (advice.lighting.isNotEmpty()) advice.lighting
            else if (!snapshot.detected) "Subject detection unavailable; showing composition guidance." else ""
        lighting.visibility = if (lighting.text.isEmpty()) View.GONE else View.VISIBLE
        guide.advice = advice
        guide.visibility = View.VISIBLE
        guide.invalidate()
    }

    private inner class Guide(context: Activity) : View(context) {
        var advice: CoachLogic.Advice? = null
        private val paint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.STROKE }
        init { isClickable = false; isFocusable = false; importantForAccessibility = IMPORTANT_FOR_ACCESSIBILITY_NO }
        override fun onDraw(canvas: Canvas) {
            super.onDraw(canvas)
            val a = advice ?: return
            val r = frameRect()?.let { RectF(it) } ?: return
            val p = IntArray(2); val g = IntArray(2)
            preview.getLocationOnScreen(p); getLocationOnScreen(g)
            r.offset((p[0]-g[0]).toFloat(), (p[1]-g[1]).toFloat())
            canvas.save()
            canvas.clipRect(r)
            if (a.guideGrid) {
                paint.color = 0x70ffffff
                paint.strokeWidth = dp(1).toFloat()
                for (i in 1..2) {
                    val x = r.left + r.width()*i/3
                    val y = r.top + r.height()*i/3
                    canvas.drawLine(x,r.top,x,r.bottom,paint)
                    canvas.drawLine(r.left,y,r.right,y,paint)
                }
            }
            a.subject?.let { s ->
                paint.color = if(a.aligned) 0xff90e5a0.toInt() else 0xffffd28c.toInt()
                paint.strokeWidth = dp(2).toFloat()
                canvas.drawRoundRect(r.left+s.x*r.width(),r.top+s.y*r.height(),
                    r.left+(s.x+s.w)*r.width(),r.top+(s.y+s.h)*r.height(),
                    dp(8).toFloat(),dp(8).toFloat(),paint)
            }
            val x = a.targetX; val y = a.targetY
            if(x != null && y != null) {
                paint.color = 0xffffd28c.toInt()
                paint.strokeWidth = dp(2).toFloat()
                canvas.drawCircle(r.left+x*r.width(), r.top+y*r.height(), dp(12).toFloat(),paint)
            }
            canvas.restore()
        }
    }
}
