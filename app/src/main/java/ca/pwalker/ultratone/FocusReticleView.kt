package ca.pwalker.ultratone

import android.content.Context
import android.graphics.Canvas
import android.graphics.Paint
import android.view.View

/**
 * A passive overlay that draws a reticle at the exact screen-space tap.
 * It never translates, scales, tracks sensor motion, or participates in touch handling.
 */
internal class FocusReticleView(context: Context) : View(context) {
    private val density = resources.displayMetrics.density
    private val ring = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = 0xffffd052.toInt()
        style = Paint.Style.STROKE
        strokeWidth = 2f * density
    }
    private val screenLocation = IntArray(2)
    private var targetScreenX = 0f
    private var targetScreenY = 0f
    private var hasTarget = false

    init {
        isClickable = false
        isFocusable = false
        importantForAccessibility = IMPORTANT_FOR_ACCESSIBILITY_NO
    }

    fun showAt(screenX: Float, screenY: Float) {
        targetScreenX = screenX
        targetScreenY = screenY
        hasTarget = true
        invalidate()
    }

    fun clear() {
        hasTarget = false
        invalidate()
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        if (!hasTarget) return
        getLocationOnScreen(screenLocation)
        canvas.drawCircle(
            targetScreenX - screenLocation[0],
            targetScreenY - screenLocation[1],
            28f * density - ring.strokeWidth / 2f,
            ring
        )
    }
}
