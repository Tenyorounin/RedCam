package ca.pwalker.ultratone

import kotlin.math.abs
import kotlin.math.sqrt

/** Deterministic photography advice over local detections and preview measurements. */
internal object CoachLogic {
    data class Subject(val x: Float, val y: Float, val w: Float, val h: Float,
                       val kind: Int, val confidence: Float, val luminance: Float) {
        val cx get() = x + w / 2
        val cy get() = y + h / 2
        val area get() = w * h
        val clipped get() = x < .025f || y < .025f || x+w > .975f || y+h > .975f
        val label get() = labels.getOrElse(kind) { "subject" }
    }
    data class Scene(val mean: Float, val dark: Float, val bright: Float, val tilt: Float,
                     val tiltConfidence: Float, val clutter: Float, val detected: Boolean,
                     val subjects: List<Subject>) {
        fun primary() = subjects.filter { it.confidence >= .4f && it.area >= .007f }
            .maxByOrNull { it.confidence * sqrt(it.area) * (if (it.kind == 0) 1.3f else 1f) *
                (1f - .35f * abs(it.cx - .5f)) }
    }
    enum class Choice(val label: String) { SUBJECT("Subject"), DETAIL("Detail"), WIDE("Scene"), FRAME("Composition") }
    data class Advice(val title: String, val instruction: String, val lighting: String,
                      val subject: Subject? = null, val targetX: Float? = null, val targetY: Float? = null,
                      val guideGrid: Boolean = false, val aligned: Boolean = false)

    fun parse(values: FloatArray): Scene? {
        if (values.size < 7 || (values.size - 7) % 7 != 0 || values.any { !it.isFinite() }) return null
        val subjects = (7 until values.size step 7).mapNotNull { i ->
            val s = Subject(values[i], values[i+1], values[i+2], values[i+3], values[i+4].toInt(), values[i+5], values[i+6])
            s.takeIf { it.kind in labels.indices && it.x >= 0f && it.y >= 0f && it.w > 0 && it.h > 0 && it.x+it.w <= 1.001f && it.y+it.h <= 1.001f }
        }
        return Scene(values[0], values[1], values[2], values[3], values[4], values[5], values[6] > .5f, subjects)
    }

    fun choices(scene: Scene): List<Choice> = if (scene.primary() != null)
        listOf(Choice.SUBJECT, Choice.DETAIL, Choice.WIDE) else listOf(Choice.FRAME, Choice.WIDE)

    fun advice(scene: Scene, choice: Choice, mode: String, targetKind: Int? = null,
               fixedX: Float? = null, fixedY: Float? = null): Advice {
        val subject = if (targetKind == null) scene.primary() else
            scene.subjects.filter { it.kind == targetKind && it.confidence >= .4f }
                .maxByOrNull { it.confidence * sqrt(it.area) }
        val lighting = when {
            scene.bright > .065f && subject != null && subject.luminance < scene.mean - .13f ->
                "Strong backlight: try a different angle or expose for the subject."
            scene.bright > .065f -> "Very bright regions: try lowering EV and check highlight detail."
            scene.dark > .55f && scene.mean < .23f && mode != "NIGHT" -> "Try Night mode for this low light."
            scene.dark > .55f && scene.mean < .23f -> "Low light: hold the phone steady."
            else -> ""
        }
        if (choice == Choice.WIDE || choice == Choice.FRAME) {
            val tilt = abs(scene.tilt) > 2.5f && scene.tiltConfidence >= .72f
            val instruction = when {
                tilt -> "Some long edges slope. If they should be level, straighten the phone."
                choice == Choice.WIDE && subject?.clipped == true -> "Zoom out or step back to give the subject and surroundings room."
                choice == Choice.WIDE && scene.clutter > .14f -> "Try a wider viewpoint and check the frame edges for distractions."
                choice == Choice.WIDE -> "Keep the surroundings in the shot; use the grid to place the horizon or main shapes."
                else -> "Place the main shape near a grid intersection, or centre it for symmetry."
            }
            return Advice(if (choice == Choice.WIDE) "Show the surroundings" else "Arrange the scene", instruction, lighting, guideGrid = true)
        }
        if (subject == null) return Advice("Find the subject", "Bring the subject back into view, or choose Scene.", lighting)
        val close = choice == Choice.DETAIL
        val x = fixedX ?: if (close) .5f else if (subject.cx < .5f) 1f/3 else 2f/3
        val y = fixedY ?: if (close || subject.kind == 0 && subject.h > .48f) .5f else
            if (subject.cy < .5f) 1f/3 else 2f/3
        val dx = subject.cx - x
        val dy = subject.cy - y
        val sizeGood = if(close) subject.area in 0.20f..0.78f else subject.area in 0.035f..0.65f
        val aligned = abs(dx)<.08f && abs(dy)<.09f && sizeGood && !subject.clipped
        val instruction = when {
            subject.clipped -> "Give the ${subject.label} more room: step back or zoom out slightly."
            close && subject.area < .20f -> "Move closer or zoom in to isolate a detail."
            !close && subject.area < .035f -> "Move closer or zoom in so the subject is clear."
            subject.area > (if (close) .78f else .65f) -> "Step back slightly to leave breathing room."
            abs(dx) >= .08f && abs(dx) >= abs(dy) -> "Aim slightly ${if(dx<0) "left" else "right"} to align the subject with the marker."
            abs(dy) >= .09f -> "Aim slightly ${if(dy<0) "up" else "down"} to align the subject with the marker."
            aligned -> "Framing looks good. Tap the subject to focus, then take the photo when ready."
            else -> "Try separating the subject from the background."
        }
        val extra = if (lighting.isNotEmpty()) lighting else if (close && mode != "CLOSE_UP")
            "For background separation, try Bokeh mode if appropriate." else ""
        return Advice(if(close) "Isolate a detail" else "Frame the ${subject.label}", instruction, extra, subject, x, y, true, aligned)
    }
    private val labels = ("person,bicycle,car,motorcycle,airplane,bus,train,truck,boat,traffic light,fire hydrant," +
        "stop sign,parking meter,bench,bird,cat,dog,horse,sheep,cow,elephant,bear,zebra,giraffe,backpack,umbrella," +
        "handbag,tie,suitcase,frisbee,skis,snowboard,sports ball,kite,baseball bat,baseball glove,skateboard,surfboard," +
        "tennis racket,bottle,wine glass,cup,fork,knife,spoon,bowl,banana,apple,sandwich,orange,broccoli,carrot,hot dog," +
        "pizza,donut,cake,chair,couch,potted plant,bed,dining table,toilet,TV,laptop,mouse,remote,keyboard,phone," +
        "microwave,oven,toaster,sink,refrigerator,book,clock,vase,scissors,teddy bear,hair dryer,toothbrush").split(',')
}
