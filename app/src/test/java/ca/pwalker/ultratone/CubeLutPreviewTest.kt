package ca.pwalker.ultratone

import org.junit.Assert.*
import org.junit.Test
import java.io.File
import java.io.RandomAccessFile
import java.nio.file.Files
import kotlin.random.Random

class CubeLutPreviewTest {
    private fun cubeText(size: Int, domain: String = "", transform: (Int, Int, Int) -> FloatArray) = buildString {
        appendLine("TITLE \"Preview test\"")
        appendLine("LUT_3D_SIZE $size")
        if (domain.isNotEmpty()) appendLine(domain)
        for (b in 0 until size) for (g in 0 until size) for (r in 0 until size) {
            appendLine(transform(r, g, b).joinToString(" "))
        }
    }

    @Test fun smallTablesAreNotUpsampled() {
        for (n in listOf(2, 17, 33)) {
            val source = CubeLut.parse(cubeText(n) { r, g, b ->
                floatArrayOf(r / (n - 1f), g / (n - 1f), b / (n - 1f))
            }.reader())
            assertSame(source, source.previewForLive())
        }
    }

    @Test fun sixtyFiveToThirtyThreeCopiesEverySharedVertexExactlyAndPreservesOriginal() {
        val original = CubeLut.parse(cubeText(65, "DOMAIN_MIN -1 0 -2\nDOMAIN_MAX 1 2 2") { r, g, b ->
            // Nonlinear and out-of-[0,1] values, including detail at odd vertices.
            floatArrayOf(r / 64f + if (r % 2 == 1) .25f else 0f, g * b / 4096f - .2f, b / 64f + .1f)
        }.reader())
        val preview = original.previewForLive()
        assertEquals(65, original.size)
        assertEquals(33, preview.size)
        assertSame(preview, original.previewForLive())
        assertEquals(original.title, preview.title)
        for (c in 0..2) {
            assertEquals(original.domainMinimum(c), preview.domainMinimum(c), 0f)
            assertEquals(original.domainMaximum(c), preview.domainMaximum(c), 0f)
        }
        for (b in 0..32) for (g in 0..32) for (r in 0..32) for (c in 0..2) {
            assertEquals(original.valueAt(r * 2, g * 2, b * 2, c).toRawBits(), preview.valueAt(r, g, b, c).toRawBits())
        }
        val captureOutput = FloatArray(3)
        val previewOutput = FloatArray(3)
        original.sample(-1f + 2f / 64f, 0f, -2f, captureOutput)
        preview.sample(-1f + 2f / 64f, 0f, -2f, previewOutput)
        assertEquals(1f / 64f + .25f, captureOutput[0], 0f)
        assertEquals(1f / 64f, previewOutput[0], 0f)
        assertEquals(-.2f, captureOutput[1], 0f)
    }

    @Test fun nonAlignedTableUsesTetrahedralSamplingAndPreservesInputDomain() {
        val size = 48
        val original = CubeLut.parse(cubeText(size, "DOMAIN_MIN -1 0 -2\nDOMAIN_MAX 1 2 2") { r, g, b ->
            val max = size - 1f
            floatArrayOf(r * g / (max * max), (g * b) / (max * max) - .15f, (r + b) / max)
        }.reader())
        val preview = original.previewForLive()
        assertEquals(33, preview.size)
        val random = Random(498)
        val expected = FloatArray(3)
        repeat(3000) {
            val r = random.nextInt(33); val g = random.nextInt(33); val b = random.nextInt(33)
            original.sample(-1f + 2f * r / 32f, 2f * g / 32f, -2f + 4f * b / 32f, expected)
            for (c in 0..2) assertEquals(expected[c], preview.valueAt(r, g, b, c), .000002f)
        }
    }

    @Test fun previewCacheSurvivesReloadAndRecoversFromCorruption() {
        val directory = Files.createTempDirectory("ut-preview-test").toFile()
        try {
            val source = File(directory, "source.cube")
            val cache = File(directory, "source.preview33")
            source.writeText(cubeText(35) { r, g, b -> floatArrayOf(r / 34f, g * b / 1156f, b / 34f) })
            fun load() = source.bufferedReader().use { CubeLut.parse(it) }.also { it.prepareLivePreview(source, cache) }
            val first = load()
            assertEquals(35, first.size)
            assertEquals(33, first.previewForLive().size)
            assertTrue(cache.isFile)
            val cacheBytes = cache.readBytes()
            val oldTime = 1_234_567_890_000L
            assertTrue(cache.setLastModified(oldTime))
            val savedTime = cache.lastModified()
            val restored = load()
            assertEquals(savedTime, cache.lastModified()) // valid cache not rewritten
            assertArrayEquals(cacheBytes, cache.readBytes())
            for (c in 0..2) assertEquals(first.previewForLive().valueAt(7, 15, 22, c), restored.previewForLive().valueAt(7, 15, 22, c), 0f)
            RandomAccessFile(cache, "rw").use { file ->
                file.seek(100); val before = file.readUnsignedByte(); file.seek(100); file.writeByte(before xor 0xff)
            }
            val regenerated = load()
            assertArrayEquals(cacheBytes, cache.readBytes()) // checksum catches tampering
            assertEquals(33, regenerated.previewForLive().size)
            source.appendText("# changed source metadata\n")
            val afterSourceChange = load()
            assertFalse(cacheBytes.contentEquals(cache.readBytes()))
            assertEquals(33, afterSourceChange.previewForLive().size)
        } finally {
            directory.deleteRecursively()
        }
    }
}
