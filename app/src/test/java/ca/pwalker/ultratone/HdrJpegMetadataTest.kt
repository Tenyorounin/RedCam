package ca.pwalker.ultratone

import java.io.ByteArrayOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.io.path.createTempFile
import org.junit.Test
import org.junit.Assert.*

class HdrJpegMetadataTest {
    private fun marker(id: Int,payload: ByteArray): ByteArray = byteArrayOf(0xff.toByte(),id.toByte(),
        ((payload.size+2) ushr 8).toByte(),(payload.size+2).toByte())+payload
    private val soi=byteArrayOf(0xff.toByte(),0xd8.toByte())
    private val scan=byteArrayOf(0xff.toByte(),0xda.toByte(),0,2,21,22,0xff.toByte(),0xd9.toByte())
    private val auxiliary=soi+scan
    private fun exif(extra: Int)=marker(0xe1,byteArrayOf(69,120,105,102,0,0)+ByteArray(extra){42})

    @Test fun replacingExifUpdatesMpfWithoutChangingImageScans() {
        for (order in listOf(ByteOrder.LITTLE_ENDIAN,ByteOrder.BIG_ENDIAN)) {
            val oldExif=exif(3); val replacement=exif(31)
            val buf=ByteBuffer.allocate(58).order(order)
            buf.put(if(order==ByteOrder.LITTLE_ENDIAN) 73.toByte() else 77.toByte())
            buf.put(if(order==ByteOrder.LITTLE_ENDIAN) 73.toByte() else 77.toByte())
            buf.putShort(42.toShort()); buf.putInt(8)
            buf.putShort(1.toShort()); buf.putShort(0xb002.toShort()); buf.putShort(7.toShort())
            buf.putInt(32); buf.putInt(26); buf.putInt(0)
            val oldMpf=marker(0xe2,byteArrayOf(77,80,70,0)+buf.array())
            val tiff=soi.size+8
            val primarySize=soi.size+oldMpf.size+oldExif.size+scan.size
            val secondOffset=primarySize-tiff
            buf.putInt(26+4,primarySize); buf.putInt(26+16+4,auxiliary.size); buf.putInt(26+16+8,secondOffset)
            val mpf=marker(0xe2,byteArrayOf(77,80,70,0)+buf.array())
            val input=soi+mpf+oldExif+scan+auxiliary
            val file=createTempFile("hdr-mpf",".jpg").toFile()
            try {
                file.writeBytes(input)
                val out=ByteArrayOutputStream()
                HdrJpegMetadata.copyWithExif(file,replacement,out)
                val actual=out.toByteArray()
                val newTiff=tiff+replacement.size
                val b=ByteBuffer.wrap(actual).order(order)
                val newPrimary=primarySize+replacement.size-oldExif.size
                assertEquals(newPrimary,b.getInt(newTiff+26+4))
                assertEquals(newPrimary-newTiff,b.getInt(newTiff+26+16+8))
                assertArrayEquals(scan+auxiliary,actual.copyOfRange(newPrimary-scan.size,actual.size))
                assertArrayEquals(replacement,actual.copyOfRange(2,2+replacement.size))

                // Same bytes as the old disk writer, even if the native encoder
                // delivers the JPEG header or MPF markers across tiny chunks.
                for (chunk in listOf(1,2,7,31,8192,input.size)) {
                    val streamed=ByteArrayOutputStream()
                    val writer=HdrJpegMetadata.DirectWriter(streamed,replacement)
                    var at=0
                    while (at<input.size) {
                        val n=minOf(chunk,input.size-at)
                        writer.write(input,at,n)
                        at+=n
                    }
                    writer.finish()
                    assertArrayEquals(actual,streamed.toByteArray())
                }

                val unchanged=ByteArrayOutputStream()
                val passthrough=HdrJpegMetadata.DirectWriter(unchanged,null)
                passthrough.write(input)
                passthrough.finish()
                assertArrayEquals(input,unchanged.toByteArray())

                // A truncated output or broken auxiliary header must never be
                // reported as successful, including if the header was valid.
                try {
                    val truncated=HdrJpegMetadata.DirectWriter(ByteArrayOutputStream(),replacement)
                    truncated.write(input,0,input.size-1)
                    truncated.finish()
                    fail("Truncated gainmap JPEG was accepted")
                } catch (_: IllegalStateException) { }
                val malformed=input.copyOf()
                malformed[primarySize]=0
                try {
                    val bad=HdrJpegMetadata.DirectWriter(ByteArrayOutputStream(),replacement)
                    bad.write(malformed)
                    bad.finish()
                    fail("Invalid auxiliary JPEG boundary was accepted")
                } catch (_: IllegalArgumentException) { }
            } finally { file.delete() }
        }
    }
}
