package ca.pwalker.ultratone

import ca.pwalker.ultratone.ReferenceRenderer.Mode
import ca.pwalker.ultratone.ReferenceRenderer.Finish
import ca.pwalker.ultratone.ReferenceRenderer.Effects
import org.junit.Assert.*
import org.junit.Test
import kotlin.math.abs
import kotlin.random.Random

class ColourEngineTest {
    @Test fun existingRendererIsBitExactWithNewFeaturesOff() {
        val random = Random(713)
        val width = 47
        val height = 263 // cross multiple tile boundaries, including a partial bottom tile
        val source = IntArray(width * height) { random.nextInt() }
        for (mode in Mode.values()) for (finish in Finish.values()) for (bits in 0..7) {
            val effects = Effects(glow = bits and 1 != 0, vignette = bits and 2 != 0, sculpt = bits and 4 != 0)
            for ((strength, zoom) in listOf(0f to 1f, 0.75f to 2.5f, 1f to 8f)) {
                val original = LegacyReferenceRenderer.render(source, width, height, strength, mode, zoom, finish, effects)
                val optimized = ReferenceRenderer.renderArgb(source, width, height, strength, mode, zoom, finish, effects)
                assertArrayEquals("$mode $finish $bits strength=$strength zoom=$zoom", original, optimized)
            }
        }
    }

    @Test fun parallelRenderingMatchesSerialAndTinyImagesAreSafe() {
        val random = Random(251)
        val effects = Effects(glow = true, vignette = true, sculpt = true)
        for ((width, height) in listOf(1 to 1, 1 to 141, 44 to 1, 83 to 335)) {
            val source = IntArray(width * height) { random.nextInt() }
            val original = LegacyReferenceRenderer.render(source, width, height, .83f, Mode.SUNSET, 3f, Finish.COLOUR, effects)
            val optimized = ReferenceRenderer.renderArgb(source, width, height, .83f, Mode.SUNSET, 3f, Finish.COLOUR, effects, parallel = true)
            assertArrayEquals(original, optimized)
        }
    }

    private fun cube(size: Int = 2, domain: String = "", transform: (Float, Float, Float) -> FloatArray): CubeLut {
        val text = buildString {
            appendLine("TITLE \"test # LUT\"")
            appendLine("LUT_3D_SIZE $size")
            if (domain.isNotEmpty()) appendLine(domain)
            for (b in 0 until size) for (g in 0 until size) for (r in 0 until size) {
                val result = transform(r.toFloat() / (size - 1), g.toFloat() / (size - 1), b.toFloat() / (size - 1))
                appendLine(result.joinToString(" "))
            }
        }
        return CubeLut.parse(text.reader())
    }

    @Test fun tetrahedralInterpolationPreservesIdentityAndChannelOrdering() {
        val identity = cube(3) { r, g, b -> floatArrayOf(r, g, b) }
        val rotated = cube(5) { r, g, b -> floatArrayOf(b, r, g) }
        assertEquals("test # LUT", identity.title)
        val output = FloatArray(3)
        val random = Random(7)
        repeat(10000) {
            val r = random.nextFloat(); val g = random.nextFloat(); val b = random.nextFloat()
            identity.sample(r, g, b, output)
            assertArrayEquals(floatArrayOf(r, g, b), output, 0.000001f)
            rotated.sample(r, g, b, output)
            assertArrayEquals(floatArrayOf(b, r, g), output, 0.000001f)
        }
        identity.sample(1f, 0f, 1f, output)
        assertArrayEquals(floatArrayOf(1f, 0f, 1f), output, 0f)
    }

    @Test fun acceptsRangeAndDomainAndRejectsInvalidOrIncompleteCube() {
        val domain = cube(domain = "DOMAIN_MIN -1 0 0\nDOMAIN_MAX 1 2 1") { r, g, b -> floatArrayOf(r,g,b) }
        val out = FloatArray(3)
        domain.sample(0f, 1f, 0.3f, out)
        assertArrayEquals(floatArrayOf(.5f, .5f, .3f), out, 0.000001f)
        domain.sample(-3f, 4f, 1.1f, out)
        assertArrayEquals(floatArrayOf(0f, 1f, 1f), out, 0f)
        val range = cube(domain = "LUT_3D_INPUT_RANGE -1 1") { r, g, b -> floatArrayOf(r,g,b) }
        range.sample(0f, 0f, 0f, out)
        assertArrayEquals(floatArrayOf(.5f,.5f,.5f), out, 0.000001f)
        for (invalid in listOf(
            "LUT_3D_SIZE 66", "LUT_3D_SIZE 2\n0 0 0", "LUT_1D_SIZE 2\nLUT_3D_SIZE 2",
            "LUT_3D_SIZE 2\nNaN 0 0", "LUT_3D_SIZE 2\nLUT_3D_SIZE 2"
        )) {
            assertTrue("Should reject $invalid", runCatching { CubeLut.parse(invalid.reader()) }.isFailure)
        }
    }

    @Test fun tetrahedralUsesExpectedDiagonalForNonlinearCube() {
        // Only vertex (1,1,1) is nonzero. Tetrahedral interpolation equals min(r,g,b)
        // and is distinguishable from trilinear interpolation's r*g*b.
        val table = cube { r, g, b -> floatArrayOf(r*g*b, r*g*b, r*g*b) }
        val output = FloatArray(3)
        for (rgb in listOf(floatArrayOf(.2f,.5f,.8f),floatArrayOf(.8f,.2f,.5f),floatArrayOf(.5f,.8f,.2f),
            floatArrayOf(.2f,.8f,.5f),floatArrayOf(.5f,.2f,.8f),floatArrayOf(.8f,.5f,.2f))) {
            table.sample(rgb[0],rgb[1],rgb[2], output)
            assertArrayEquals(floatArrayOf(.2f,.2f,.2f), output, .000001f)
        }
    }

    @Test fun lutZeroAndShadowZeroAreExactBypassesAndMonochromeStaysNeutral() {
        val input = IntArray(1024) { Random(it).nextInt() or (0xff shl 24) }
        val standard = Effects(glow = true, sculpt = true, vignette = true)
        val tint = cube { r, g, b -> floatArrayOf(b, r * .5f, g) }
        val original = ReferenceRenderer.renderArgb(input, 32, 32, .75f, Mode.DAY, 1f, Finish.COLOUR, standard)
        val bypass = ReferenceRenderer.renderArgb(input, 32, 32, .75f, Mode.DAY, 1f, Finish.COLOUR, standard.copy(lut = tint, lutStrength = 0f))
        assertArrayEquals(original, bypass)
        val enabled = ReferenceRenderer.renderArgb(input, 32, 32, .75f, Mode.DAY, 1f, Finish.COLOUR, standard.copy(lut = tint, lutStrength = 1f))
        assertFalse(original.contentEquals(enabled))
        val bw = ReferenceRenderer.renderArgb(input, 32, 32, .75f, Mode.DAY, 1f, Finish.BLACK_AND_WHITE, standard.copy(lut = tint, shadowRecovery = .75f))
        for (pixel in bw) {
            assertEquals(pixel ushr 16 and 255, pixel ushr 8 and 255)
            assertEquals(pixel ushr 8 and 255, pixel and 255)
        }
    }

    @Test fun shadowRecoveryProtectsBlackHighlightsAndMonotonicRamps() {
        for (strength in listOf(.25f, .5f, 1f)) {
            var last = 0f
            for (i in 0..10000) {
                val luma = i / 10000f
                val output = luma * ShadowRecovery.gain(luma, luma, luma, strength)
                assertTrue("Tone inversion at $luma", output >= last - .000001f)
                assertTrue(output in 0f..1.000001f)
                if (luma >= .62f || luma <= .012f) assertEquals(luma, output, 0f)
                last = output
            }
        }
        assertTrue(ShadowRecovery.gain(.1f,.1f,.2f,1f) > 1.3f)
        assertEquals(1f, ShadowRecovery.gain(.5f,.1f,1f,1f), 0f)
        assertEquals(.1f, ShadowRecovery.localLuma(.1f, .9f, .9f, .9f, .9f), .000001f)
    }
}
