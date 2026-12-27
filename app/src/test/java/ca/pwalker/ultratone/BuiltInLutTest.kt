package ca.pwalker.ultratone

import java.io.File
import java.nio.ByteBuffer
import java.security.MessageDigest
import org.junit.Assert.*
import org.junit.Test

class BuiltInLutTest {
    private fun assetDirectory(): File = listOf(
        File("src/main/assets/builtin_luts"),
        File("app/src/main/assets/builtin_luts")
    ).firstOrNull { it.isDirectory } ?: error("Missing built-in LUT assets")

    private fun tableHash(lut: CubeLut): String {
        val digest = MessageDigest.getInstance("SHA-256")
        val row = ByteBuffer.allocate(lut.size * 3 * 4)
        for (b in 0 until lut.size) for (g in 0 until lut.size) {
            row.clear()
            for (r in 0 until lut.size) for (c in 0..2) row.putInt(lut.valueAt(r, g, b, c).toRawBits())
            digest.update(row.array())
        }
        return digest.digest().joinToString("") { "%02x".format(it.toInt() and 255) }
    }

    @Test fun everyBundledCaptureAndPreviewMatchesTheOriginalCubeValues() {
        val dir = assetDirectory()
        val looks = BuiltInLutCatalog.looks
        assertEquals(20, looks.size)
        assertEquals(15, looks.count { !it.adaptedFromSlay })
        assertEquals(5, looks.count { it.adaptedFromSlay })
        assertEquals(20, looks.map { it.id }.toSet().size)
        assertEquals(20, dir.listFiles().orEmpty().count { it.extension == "utlut" })
        assertTrue(File(dir, "SLAY-LICENSE.txt").isFile)
        assertTrue(File(dir, "SOURCE-ATTRIBUTION.txt").isFile)
        for (look in looks) {
            assertTrue(look.id.startsWith("builtin-"))
            assertEquals(look, BuiltInLutCatalog.find(look.id))
            val file = File(dir, look.assetName)
            assertEquals(look.packedBytes, file.length())
            val capture = file.inputStream().use { CubeLut.readPackedBuiltIn(it, look.title) }
            assertEquals(look.title, capture.title)
            assertEquals(65, capture.size)
            assertEquals(look.title, look.captureFloatSha256, tableHash(capture))
            val preview = capture.previewForLive()
            assertEquals(33, preview.size)
            assertEquals(look.title, look.previewFloatSha256, tableHash(preview))
            assertSame(preview, capture.previewForLive())
            assertEquals(65, capture.size)
        }
    }

    @Test fun corruptPackedAssetDoesNotProduceAPartialLut() {
        val bytes = File(assetDirectory(), BuiltInLutCatalog.looks.first().assetName).readBytes()
        assertTrue(runCatching {
            CubeLut.readPackedBuiltIn(bytes.copyOf(bytes.size - 8).inputStream(), "truncated")
        }.isFailure)
    }
}
