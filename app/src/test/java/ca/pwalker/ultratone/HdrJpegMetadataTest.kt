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
            } finally { file.delete() }
        }
    }
}
