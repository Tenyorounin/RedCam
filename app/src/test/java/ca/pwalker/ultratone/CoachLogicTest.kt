package ca.pwalker.ultratone

import org.junit.Assert.*
import org.junit.Test

class CoachLogicTest {
    private val subject = CoachLogic.Subject(.08f, .24f, .28f, .37f, 0, .9f, .45f)
    private fun scene(subjects: List<CoachLogic.Subject> = listOf(subject),
                      mean: Float = .42f, dark: Float = .2f, bright: Float = 0f,
                      tilt: Float = 0f, confidence: Float = 0f) =
        CoachLogic.Scene(mean, dark, bright, tilt, confidence, .07f, true, subjects)

    @Test fun choicesDependOnDetectedContent() {
        assertEquals(listOf(CoachLogic.Choice.SUBJECT, CoachLogic.Choice.DETAIL, CoachLogic.Choice.WIDE), CoachLogic.choices(scene()))
        assertEquals(listOf(CoachLogic.Choice.FRAME, CoachLogic.Choice.WIDE), CoachLogic.choices(scene(emptyList())))
    }
    @Test fun panDirectionMovesSubjectTowardsFixedMarker() {
        val a = CoachLogic.advice(scene(), CoachLogic.Choice.SUBJECT, "DAY", 0, .67f, .43f)
        assertTrue(a.instruction.contains("left"))
        val b = CoachLogic.advice(scene(listOf(subject.copy(x=.6f))), CoachLogic.Choice.SUBJECT, "DAY", 0, .33f, .43f)
        assertTrue(b.instruction.contains("right"))
    }
    @Test fun darkScenesRecommendNightOnlyOutsideNight() {
        val dark = scene(mean=.12f, dark=.7f)
        assertTrue(CoachLogic.advice(dark, CoachLogic.Choice.WIDE, "DAY").lighting.contains("Night mode"))
        assertFalse(CoachLogic.advice(dark, CoachLogic.Choice.WIDE, "NIGHT").lighting.contains("Night mode"))
    }
    @Test fun unreliableVisualTiltDoesNotTriggerLevelAdvice() {
        assertFalse(CoachLogic.advice(scene(tilt=6f, confidence=.4f), CoachLogic.Choice.WIDE, "DAY").instruction.contains("straighten"))
        assertTrue(CoachLogic.advice(scene(tilt=6f, confidence=.9f), CoachLogic.Choice.WIDE, "DAY").instruction.contains("straighten"))
    }
    @Test fun lostSubjectDoesNotSilentlySubstituteAnUnrelatedObject() {
        val a = CoachLogic.advice(scene(listOf(subject.copy(kind=16))), CoachLogic.Choice.SUBJECT, "DAY", 0)
        assertNull(a.subject)
        assertFalse(a.aligned)
        assertTrue(a.instruction.contains("back into view"))
    }
    @Test fun malformedNativeResultFailsSafely() {
        assertNull(CoachLogic.parse(floatArrayOf(1f, 2f)))
        assertNull(CoachLogic.parse(floatArrayOf(Float.NaN, 0f, 0f, 0f, 0f, 0f, 1f)))
        assertNotNull(CoachLogic.parse(floatArrayOf(.4f, .2f, 0f, 0f, 0f, .05f, 0f)))
    }
}
