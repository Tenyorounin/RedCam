package ca.pwalker.ultratone

import java.io.ByteArrayOutputStream
import java.io.File
import java.io.OutputStream
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder

/** Add capture EXIF without rewriting the Ultra HDR gain-map JPEG or its XMP.
 * MPF offsets are TIFF-relative; the primary image size is absolute. */
internal object HdrJpegMetadata {
    private data class Segment(val marker: Int,val start: Int,val end: Int,val payload: Int)
    private data class Header(val bytes: ByteArray,val segments: List<Segment>)
    private fun header(file: RandomAccessFile): Header {
        file.seek(0)
        require(file.readUnsignedShort()==0xffd8) { "Not a JPEG" }
        val segments=mutableListOf<Segment>()
        while (true) {
            val start=file.filePointer.toInt()
            require(start in 2..2_000_000 && file.readUnsignedByte()==255) { "Invalid JPEG header" }
            var marker=file.readUnsignedByte()
            while (marker==255) marker=file.readUnsignedByte()
            if (marker==0xda || marker==0xd9) {
                val prefix=ByteArray(start)
                file.seek(0); file.readFully(prefix)
                return Header(prefix,segments)
            }
            require(marker!=0 && marker!=0xd8 && marker !in 0xd0..0xd7) { "Unexpected JPEG marker" }
            val length=file.readUnsignedShort()
            require(length>=2 && file.filePointer+length-2<=file.length())
            val payload=file.filePointer.toInt()
            file.seek(file.filePointer+length-2)
            segments.add(Segment(marker,start,file.filePointer.toInt(),payload))
        }
    }

    private fun starts(b: ByteArray, s: Segment, tag: ByteArray) =
        s.end-s.payload>=tag.size && tag.indices.all { b[s.payload+it]==tag[it] }

    private val exifTag=byteArrayOf(69,120,105,102,0,0)
    private val mpfTag=byteArrayOf(77,80,70,0)

    fun exifSegment(file: File): ByteArray = RandomAccessFile(file,"r").use {
        val h=header(it)
        val s=h.segments.singleOrNull { it.marker==0xe1 && starts(h.bytes,it,exifTag) }
            ?: error("Missing EXIF segment")
        h.bytes.copyOfRange(s.start,s.end)
    }

    private data class Mpf(val tiff: Int,val entries: Int,val count: Int,val order: ByteOrder)
    private fun parseMpf(h: Header): Mpf {
        val s=h.segments.singleOrNull { it.marker==0xe2 && starts(h.bytes,it,mpfTag) }
            ?: error("Missing HDR MPF index")
        val t=s.payload+4
        require(t+8<=s.end)
        val order=when {
            h.bytes[t]==73.toByte() && h.bytes[t+1]==73.toByte() -> ByteOrder.LITTLE_ENDIAN
            h.bytes[t]==77.toByte() && h.bytes[t+1]==77.toByte() -> ByteOrder.BIG_ENDIAN
            else -> error("Invalid MPF byte order")
        }
        val bb=ByteBuffer.wrap(h.bytes).order(order)
        fun u16(p: Int)=bb.getShort(p).toInt() and 65535
        require(u16(t+2)==42)
        val dir=t+bb.getInt(t+4)
        require(dir>=t+8 && dir+2<=s.end)
        val n=u16(dir)
        require(dir+2L+12L*n<=s.end)
        var entries=-1; var count=0
        for (i in 0 until n) {
            val p=dir+2+i*12
            if(u16(p)==0xb002) {
                require(u16(p+2)==7)
                count=bb.getInt(p+4)/16
                entries=t+bb.getInt(p+8)
            }
        }
        require(count in 2..8 && entries>=t && entries+16L*count<=s.end)
        return Mpf(t,entries,count,order)
    }

    /** The output is streamed, never another full-sized compressed byte array. */
    fun copyWithExif(source: File, exif: ByteArray, output: OutputStream) {
        RandomAccessFile(source,"r").use { file ->
            val old=header(file); val mpf=parseMpf(old)
            val removed=old.segments.filter { it.marker==0xe1 && starts(old.bytes,it,exifTag) }
            val prefix=ByteArrayOutputStream(old.bytes.size+exif.size)
            prefix.write(old.bytes,0,2); prefix.write(exif)
            var cursor=2
            for (s in removed) {
                prefix.write(old.bytes,cursor,s.start-cursor); cursor=s.end
            }
            prefix.write(old.bytes,cursor,old.bytes.size-cursor)
            val bytes=prefix.toByteArray()
            val sizeDelta=bytes.size-old.bytes.size
            val tiffDelta=exif.size-removed.filter { it.end<=mpf.tiff }.sumOf { it.end-it.start }
            val newTiff=mpf.tiff+tiffDelta
            val newEntries=mpf.entries+tiffDelta
            val orig=ByteBuffer.wrap(old.bytes).order(mpf.order)
            val updated=ByteBuffer.wrap(bytes).order(mpf.order)
            fun u32(p: Int)=orig.getInt(p).toLong() and 0xffffffffL
            val primarySize=u32(mpf.entries+4)
            require(primarySize>old.bytes.size && primarySize<=file.length())
            val newSize=primarySize+sizeDelta
            require(newSize in 1..0xffffffffL)
            updated.putInt(newEntries+4,newSize.toInt())
            for (i in 1 until mpf.count) {
                val offset=u32(mpf.entries+i*16+8)
                val oldAbsolute=mpf.tiff+offset
                require(oldAbsolute>=primarySize && oldAbsolute+2<=file.length())
                file.seek(oldAbsolute)
                require(file.readUnsignedShort()==0xffd8) { "Invalid auxiliary JPEG offset" }
                val newOffset=oldAbsolute+sizeDelta-newTiff
                require(newOffset in 1..0xffffffffL)
                updated.putInt(newEntries+i*16+8,newOffset.toInt())
            }
            output.write(bytes)
            // The original primary scan and all following JPEGs are copied exactly.
            file.seek(old.bytes.size.toLong())
            val buffer=ByteArray(64*1024)
            while (true) {
                val n=file.read(buffer)
                if (n<0) break
                output.write(buffer,0,n)
            }
        }
    }
}
