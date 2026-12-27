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

    // Source offsets are counted before inserting EXIF; the payload bytes themselves
    // are never decoded, altered or held as a full JPEG in memory.
    private data class Probe(val offset: Long, val value: Int)
    private data class Rewrite(val bytes: ByteArray, val probes: List<Probe>, val minimumLength: Long)

    private fun rewrite(old: Header, exif: ByteArray?, strict: Boolean): Rewrite {
        val mpf=parseMpf(old)
        val removed=if (exif==null) emptyList() else old.segments.filter {
            it.marker==0xe1 && starts(old.bytes,it,exifTag)
        }
        val inserted=exif?.size ?: 0
        val prefix=ByteArrayOutputStream(old.bytes.size+inserted)
        prefix.write(old.bytes,0,2)
        if (exif!=null) prefix.write(exif)
        var cursor=2
        for (s in removed) {
            prefix.write(old.bytes,cursor,s.start-cursor); cursor=s.end
        }
        prefix.write(old.bytes,cursor,old.bytes.size-cursor)
        val bytes=prefix.toByteArray()
        val sizeDelta=bytes.size-old.bytes.size
        val tiffDelta=inserted-removed.filter { it.end<=mpf.tiff }.sumOf { it.end-it.start }
        val newTiff=mpf.tiff+tiffDelta
        val newEntries=mpf.entries+tiffDelta
        val orig=ByteBuffer.wrap(old.bytes).order(mpf.order)
        val updated=ByteBuffer.wrap(bytes).order(mpf.order)
        fun u32(p: Int)=orig.getInt(p).toLong() and 0xffffffffL
        val primarySize=u32(mpf.entries+4)
        require(primarySize>old.bytes.size)
        val newSize=primarySize+sizeDelta
        require(newSize in 1..0xffffffffL)
        updated.putInt(newEntries+4,newSize.toInt())
        val probes=mutableListOf<Probe>()
        var minimum=primarySize
        // MPF image sizes describe each complete JPEG. Validate the actual bytes
        // as the native encoder writes them, including the auxiliary image end.
        if (strict) {
            probes+=Probe(primarySize-2,255)
            probes+=Probe(primarySize-1,217)
        }
        for (i in 1 until mpf.count) {
            val offset=u32(mpf.entries+i*16+8)
            val oldAbsolute=mpf.tiff+offset
            require(oldAbsolute>=primarySize)
            probes+=Probe(oldAbsolute,255)
            probes+=Probe(oldAbsolute+1,216)
            minimum=maxOf(minimum,oldAbsolute+2)
            if (strict) {
                val size=u32(mpf.entries+i*16+4)
                require(size>=4)
                val end=oldAbsolute+size
                probes+=Probe(end-2,255)
                probes+=Probe(end-1,217)
                minimum=maxOf(minimum,end)
            }
            val newOffset=oldAbsolute+sizeDelta-newTiff
            require(newOffset in 1..0xffffffffL)
            updated.putInt(newEntries+i*16+8,newOffset.toInt())
        }
        return Rewrite(bytes,probes.sortedBy { it.offset },minimum)
    }

    /** The established disk-based path remains available for unusual encoders.
     * It never stores another full-size compressed array on the Java heap. */
    fun copyWithExif(source: File, exif: ByteArray?, output: OutputStream) {
        RandomAccessFile(source,"r").use { file ->
            val old=header(file)
            val plan=rewrite(old,exif,strict=false)
            require(file.length()>=plan.minimumLength)
            for (probe in plan.probes) {
                file.seek(probe.offset)
                require(file.readUnsignedByte()==probe.value) { "Invalid auxiliary JPEG offset" }
            }
            output.write(plan.bytes)
            file.seek(old.bytes.size.toLong())
            val buffer=ByteArray(64*1024)
            while (true) {
                val n=file.read(buffer)
                if (n<0) break
                output.write(buffer,0,n)
            }
        }
    }

    /** Parse only the bounded header. Return null until the SOS marker arrives.
     * The caller buffers small chunks, not the complete encoded image. */
    private fun tryHeader(bytes: ByteArray): Header? {
        if (bytes.size<2) return null
        fun u(i: Int)=bytes[i].toInt() and 255
        require(u(0)==255 && u(1)==216) { "Not a JPEG" }
        val segments=mutableListOf<Segment>()
        var p=2
        while (p<bytes.size) {
            val start=p
            require(u(p++)==255) { "Invalid JPEG header" }
            if (p>=bytes.size) return null
            var marker=u(p++)
            while(marker==255) {
                if (p>=bytes.size) return null
                marker=u(p++)
            }
            if (marker==0xda || marker==0xd9) return Header(bytes.copyOf(start),segments)
            require(marker!=0 && marker!=0xd8 && marker !in 0xd0..0xd7) { "Unexpected JPEG marker" }
            if (p+2>bytes.size) return null
            val length=(u(p) shl 8) or u(p+1)
            require(length>=2)
            val payload=p+2
            val end=p+length
            if (end>bytes.size) return null
            segments+=Segment(marker,start,end,payload)
            p=end
        }
        return null
    }

    /** Single-pass native JPEG/R -> MediaStore stream. Buffer only the APP
     * header, patch MPF, and validate both JPEG boundaries as they pass.
     * finish() must succeed before publishing the pending MediaStore item.
     * Neither finish nor flush closes the caller-owned stream. */
    internal class DirectWriter(private val output: OutputStream, private val exif: ByteArray?) : OutputStream() {
        private var pending: ByteArrayOutputStream?=ByteArrayOutputStream(8192)
        private var plan: Rewrite?=null
        private var sourceCount=0L
        private var nextProbe=0
        private var finished=false
        private val single=ByteArray(1)

        override fun write(b: Int) {
            single[0]=b.toByte()
            write(single,0,1)
        }

        override fun write(b: ByteArray,off: Int,len: Int) {
            check(!finished) { "HDR stream already finished" }
            require(off>=0 && len>=0 && off<=b.size-len)
            var pos=off
            val end=off+len
            while (pos<end && plan==null) {
                val headerBuffer=checkNotNull(pending)
                val count=minOf(8192,end-pos,2_000_000-headerBuffer.size())
                require(count>0) { "HDR JPEG header exceeds safety limit" }
                headerBuffer.write(b,pos,count)
                pos+=count
                val raw=headerBuffer.toByteArray()
                val header=tryHeader(raw) ?: continue
                val built=rewrite(header,exif,strict=true)
                plan=built
                validate(raw,0,raw.size)
                output.write(built.bytes)
                output.write(raw,header.bytes.size,raw.size-header.bytes.size)
                pending=null
            }
            if (pos<end) {
                validate(b,pos,end-pos)
                output.write(b,pos,end-pos)
            }
        }

        private fun validate(bytes: ByteArray,off: Int,len: Int) {
            val probes=checkNotNull(plan).probes
            val end=sourceCount+len
            while (nextProbe<probes.size && probes[nextProbe].offset<end) {
                val probe=probes[nextProbe]
                require(probe.offset>=sourceCount &&
                    (bytes[off+(probe.offset-sourceCount).toInt()].toInt() and 255)==probe.value) {
                    "Invalid JPEG/R image boundary"
                }
                nextProbe++
            }
            sourceCount=end
        }

        fun finish() {
            if (finished) return
            val built=checkNotNull(plan) { "Incomplete HDR JPEG header" }
            check(sourceCount>=built.minimumLength && nextProbe==built.probes.size) { "Incomplete HDR JPEG payload" }
            output.flush()
            finished=true
        }

        override fun flush()=output.flush()
        override fun close() { if (!finished) finish() }
    }
}
