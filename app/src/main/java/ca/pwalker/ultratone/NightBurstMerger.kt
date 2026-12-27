package ca.pwalker.ultratone

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.floor
import kotlin.math.roundToInt

/**
 * A conservative, two-frame fallback for phones without a CameraX Night extension.
 *
 * Work stays on the photo-processing executor. We only blend pixels that remain
 * close between frames, so moving details fall back to the first exposure.
 */
internal object NightBurstMerger {
    private const val ALIGNMENT_SCALE = 16
    private const val MAX_LUMA_DELTA = 24
    private const val MAX_RGB_DELTA = 72

    data class Frame(val jpegBytes: ByteArray, val rotationDegrees: Int, val depth: SensorDepth.Sample? = null)

    /**
     * Two-frame photo stack for the optional deblur mode. Start with whichever
     * capture has more fine detail, then blend only aligned, stable pixels from
     * its partner. This keeps moving edges from becoming double images.
     */
    internal fun mergeDetail(frames: List<Frame>, focusAt: ((Int, Int) -> Pair<Float, Float>)? = null,
                             prepare: ((Bitmap, Frame) -> PortraitBlur.StackGuide)? = null): Bitmap {
        require(frames.size == 2) { "Photo stack expects two captures" }
        val firstScore = sharpnessScore(frames[0], focusAt)
        val secondScore = sharpnessScore(frames[1], focusAt)
        val referenceFirst = secondScore <= firstScore * 1.02
        return mergeInternal(if (referenceFirst) frames else frames.reversed(), detailAlignment = true, prepare = prepare)
    }

    fun merge(frames: List<Frame>): Bitmap = mergeInternal(frames, detailAlignment = false)

    /**
     * Combines a short burst into a light-trail photograph. Frames are aligned to
     * the accumulated scene, then only significantly brighter moving pixels are
     * retained so stationary areas remain close to the first exposure.
     */
    private fun mergeInternal(frames: List<Frame>, detailAlignment: Boolean,
                              prepare: ((Bitmap, Frame) -> PortraitBlur.StackGuide)? = null): Bitmap {
        require(frames.size == 2) { "Burst merge expects two captures" }
        // Decode the reference mutable so we can reuse it directly. This avoids
        // a full-resolution bitmap copy on the capture-processing path.
        val base = decodeUpright(frames[0], mutable = true)
        var aligned: Bitmap? = null
        try {
            val width = base.width
            val height = base.height
            val guide = prepare?.invoke(base, frames[0])
            if (guide != null && guide.weights.isEmpty()) return base
            val map = guide?.depth
            val columns = map?.let { IntArray(width) { x -> x * it.width / width } }
            val reference = IntArray(width * height)
            base.getPixels(reference, 0, width, 0, 0, width, height)

            val second = decodeUpright(frames[1], mutable = false)
            if (detailAlignment && (second.width!=width || second.height!=height)) {
                second.recycle()
                return base
            }
            val alignedFrame = if (second.width != width || second.height != height) {
                Bitmap.createScaledBitmap(second, width, height, true).also {
                    if (it !== second) second.recycle()
                }
            } else second
            aligned = alignedFrame

            if (detailAlignment) {
                val shift = estimateDetailShift(base, alignedFrame) ?: return base
                android.util.Log.d("UltraToneQuality", "stack subpixel shift=${shift.x},${shift.y} cost=${shift.cost}")
                fuseDetail(reference, alignedFrame, width, height, shift, guide, columns)
                base.setPixels(reference, 0, width, 0, 0, width, height)
                return base
            }
            val (dx, dy) = estimateShift(reference, alignedFrame, width, height, ALIGNMENT_SCALE)
            val secondRow = IntArray(width)
            for (y in 0 until height) {
                val sourceY = y + dy
                if (sourceY !in 0 until height) continue
                alignedFrame.getPixels(secondRow, 0, width, 0, sourceY, width, 1)
                val rowOffset = y * width
                val maskRow = if (map == null) 0 else y * map.height / height * map.width
                for (x in 0 until width) {
                    val weight = if (guide != null && columns != null) guide.weights[maskRow + columns[x]].toInt() and 255 else 255
                    if (weight == 0) continue
                    val sourceX = x + dx
                    if (sourceX !in 0 until width) continue
                    val index = rowOffset + x
                    val original = reference[index]
                    val candidate = secondRow[sourceX]
                    if (isStable(original, candidate)) {
                        val blended = averageRgb(original, candidate)
                        reference[index] = if (weight == 255) blended else android.graphics.Color.rgb(
                            feather(original ushr 16, blended ushr 16, weight),
                            feather(original ushr 8, blended ushr 8, weight),
                            feather(original, blended, weight))
                    }
                }
            }
            // One full bitmap write replaces the previous per-row bitmap writes.
            base.setPixels(reference, 0, width, 0, 0, width, height)
            return base
        } catch (e: Exception) {
            base.recycle()
            throw e
        } finally {
            aligned?.recycle()
        }
    }

    private fun feather(a: Int, b: Int, w: Int) = ((a and 255) * (255 - w) + (b and 255) * w + 127) / 255

    private fun sharpnessScore(frame: Frame, focusAt: ((Int, Int) -> Pair<Float, Float>)?): Double {
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeByteArray(frame.jpegBytes, 0, frame.jpegBytes.size, bounds)
        var sample = 1
        while (max(bounds.outWidth, bounds.outHeight) / sample > 768) sample *= 2
        val decoded = BitmapFactory.decodeByteArray(
            frame.jpegBytes, 0, frame.jpegBytes.size,
            BitmapFactory.Options().apply {
                inSampleSize = sample
                inPreferredConfig = Bitmap.Config.ARGB_8888
            }
        ) ?: return 0.0
        val upright = if (frame.rotationDegrees % 360 != 0) {
            Bitmap.createBitmap(
                decoded, 0, 0, decoded.width, decoded.height,
                android.graphics.Matrix().apply { postRotate(frame.rotationDegrees.toFloat()) }, true
            ).also { if (it !== decoded) decoded.recycle() }
        } else decoded
        try {
            val pixels = IntArray(upright.width * upright.height)
            upright.getPixels(pixels, 0, upright.width, 0, 0, upright.width, upright.height)
            var score = 0L
            var count = 0
            val focus = focusAt?.invoke(upright.width, upright.height)
            val radius = max(4, minOf(upright.width, upright.height) / 8)
            val cx = ((focus?.first ?: 0.5f) * (upright.width - 1)).toInt()
            val cy = ((focus?.second ?: 0.5f) * (upright.height - 1)).toInt()
            val rows = if (focus == null) 1 until upright.height - 1 else max(1, cy-radius)..minOf(upright.height-2, cy+radius)
            val cols = if (focus == null) 1 until upright.width - 1 else max(1, cx-radius)..minOf(upright.width-2, cx+radius)
            for (y in rows) {
                val row = y * upright.width
                for (x in cols) {
                    val center = luma(pixels[row + x])
                    if (center !in 12..243) continue
                    val laplacian = 4 * center - luma(pixels[row + x - 1]) -
                        luma(pixels[row + x + 1]) - luma(pixels[row - upright.width + x]) -
                        luma(pixels[row + upright.width + x])
                    score += abs(laplacian)
                    count++
                }
            }
            return if (count == 0) 0.0 else score.toDouble() / count
        } finally {
            upright.recycle()
        }
    }

    private fun decodeUpright(frame: Frame, mutable: Boolean): Bitmap {
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeByteArray(frame.jpegBytes, 0, frame.jpegBytes.size, bounds)
        val sample = StillPhotoQuality.decodeSampleSize(bounds.outWidth, bounds.outHeight)
        val decoded = BitmapFactory.decodeByteArray(frame.jpegBytes, 0, frame.jpegBytes.size, BitmapFactory.Options().apply {
            inSampleSize = sample
            inPreferredConfig = Bitmap.Config.ARGB_8888
            inMutable = mutable
        }) ?: error("Could not decode night capture")
        // The reference is about to be merged with another exposure; its original
        // HDR gainmap would no longer correspond to the fused pixels.
        UltraHdrOutput.removeGainmap(decoded)
        val rotation = ((frame.rotationDegrees % 360) + 360) % 360
        if (rotation == 0) return decoded
        return Bitmap.createBitmap(
            decoded, 0, 0, decoded.width, decoded.height,
            android.graphics.Matrix().apply { postRotate(rotation.toFloat()) }, true
        ).also { if (it !== decoded) decoded.recycle() }
    }

    private fun grayRegion(b: Bitmap, x: Int, y: Int, w: Int, h: Int): DetailStackFusion.Gray {
        val pixels=IntArray(w*h)
        b.getPixels(pixels,0,w,x,y,w,h)
        for (i in pixels.indices) pixels[i]=DetailStackFusion.luma(pixels[i])
        return DetailStackFusion.Gray(w,h,pixels)
    }

    private fun estimateDetailShift(a: Bitmap,b: Bitmap): DetailStackFusion.Shift? {
        val w=a.width; val h=a.height
        val sw=(w/8).coerceAtLeast(1); val sh=(h/8).coerceAtLeast(1)
        val sa=Bitmap.createScaledBitmap(a,sw,sh,true)
        val sb=Bitmap.createScaledBitmap(b,sw,sh,true)
        val coarse=try {
            DetailStackFusion.match(grayRegion(sa,0,0,sw,sh),grayRegion(sb,0,0,sw,sh),6,2,false)
        } finally {
            if (sa!==a) sa.recycle()
            if (sb!==b) sb.recycle()
        } ?: return null
        val dx=(coarse.x*w/sw).roundToInt()
        val dy=(coarse.y*h/sh).roundToInt()
        val patch=64
        val corrections=mutableListOf<DetailStackFusion.Shift>()
        for (gy in 1..4) for (gx in 1..5) {
            val x=gx*w/6-patch/2
            val y=gy*h/5-patch/2
            if (x<0 || y<0 || x+patch>w || y+patch>h ||
                x+dx<0 || y+dy<0 || x+dx+patch>w || y+dy+patch>h) continue
            val match=DetailStackFusion.match(grayRegion(a,x,y,patch,patch),
                grayRegion(b,x+dx,y+dy,patch,patch),6,2,true)
            if (match!=null) corrections.add(match)
        }
        val agreed=DetailStackFusion.consensus(corrections) ?: return null
        return DetailStackFusion.Shift(dx+agreed.x,dy+agreed.y,agreed.cost)
    }

    private fun fuseDetail(reference: IntArray, second: Bitmap, width: Int, height: Int,
                           shift: DetailStackFusion.Shift, guide: PortraitBlur.StackGuide?,
                           columns: IntArray?) {
        val map=guide?.depth
        val dy=floor(shift.y).toInt()
        val fracY=shift.y-dy
        val rawTop=IntArray(width); val rawBottom=IntArray(width)
        var row=IntArray(width); var next=IntArray(width)
        fun sample(y: Int, output: IntArray) {
            val sy=y+dy
            if (sy<0 || sy+1>=height) { output.fill(0); return }
            second.getPixels(rawTop,0,width,0,sy,width,1)
            second.getPixels(rawBottom,0,width,0,sy+1,width,1)
            DetailStackFusion.alignedRow(rawTop,rawBottom,output,shift.x,fracY)
        }
        sample(0,row)
        for (y in 0 until height-1) {
            sample(y+1,next)
            val offset=y*width
            val maskRow=if (map==null) 0 else y*map.height/height
            for (x in 0 until width-1) {
                if (row[x]==0 || row[x+1]==0 || next[x]==0) continue
                val weight=if (guide!=null && columns!=null) guide.weights[maskRow*map!!.width+columns[x]].toInt() and 255 else 255
                if (weight==0) continue
                val index=offset+x
                reference[index]=DetailStackFusion.fuse(reference[index],reference[index+1],
                    reference[index+width],row[x],row[x+1],next[x],weight)
            }
            val previous=row; row=next; next=previous
        }
    }

    private fun estimateShift(reference: IntArray, frame: Bitmap, width: Int, height: Int, scale: Int): Pair<Int, Int> {
        val smallWidth = max(1, width / scale)
        val smallHeight = max(1, height / scale)
        val small = Bitmap.createScaledBitmap(frame, smallWidth, smallHeight, true)
        val pixels = IntArray(smallWidth * smallHeight)
        small.getPixels(pixels, 0, smallWidth, 0, 0, smallWidth, smallHeight)
        if (small !== frame) small.recycle()

        var bestDx = 0
        var bestDy = 0
        var bestCost = Double.POSITIVE_INFINITY
        val left = smallWidth / 8
        val right = smallWidth * 7 / 8
        val top = smallHeight / 8
        val bottom = smallHeight * 7 / 8
        val stride = 4
        val searchRadius = 3
        for (dy in -searchRadius..searchRadius) for (dx in -searchRadius..searchRadius) {
            var cost = 0.0
            var count = 0
            var y = top
            while (y < bottom) {
                val ry = y * scale
                if (ry in 0 until height) {
                    var x = left
                    while (x < right) {
                        val rx = x * scale
                        if (rx in 0 until width) {
                            val base = reference[ry * width + rx]
                            val baseLuma = luma(base)
                            if (baseLuma in 20..235) {
                                val fx = x + dx
                                val fy = y + dy
                                if (fx in 0 until smallWidth && fy in 0 until smallHeight) {
                                    cost += abs(baseLuma - luma(pixels[fy * smallWidth + fx]))
                                    count++
                                }
                            }
                        }
                        x += stride
                    }
                }
                y += stride
            }
            val normalized = if (count < 32) Double.POSITIVE_INFINITY else cost / count
            if (normalized < bestCost) {
                bestCost = normalized
                bestDx = dx * scale
                bestDy = dy * scale
            }
        }
        return bestDx to bestDy
    }

    private fun isStable(a: Int, b: Int): Boolean {
        val redA = a ushr 16 and 0xff
        val greenA = a ushr 8 and 0xff
        val blueA = a and 0xff
        val redB = b ushr 16 and 0xff
        val greenB = b ushr 8 and 0xff
        val blueB = b and 0xff
        val lumaDelta = abs(54 * (redA - redB) + 183 * (greenA - greenB) + 19 * (blueA - blueB)) shr 8
        return lumaDelta <= MAX_LUMA_DELTA &&
            abs(redA - redB) + abs(greenA - greenB) + abs(blueA - blueB) <= MAX_RGB_DELTA
    }

    private fun averageRgb(a: Int, b: Int): Int {
        val red = ((a ushr 16 and 0xff) + (b ushr 16 and 0xff)) ushr 1
        val green = ((a ushr 8 and 0xff) + (b ushr 8 and 0xff)) ushr 1
        val blue = ((a and 0xff) + (b and 0xff)) ushr 1
        return (0xff shl 24) or (red shl 16) or (green shl 8) or blue
    }

    private fun luma(color: Int): Int =
        (54 * (color ushr 16 and 0xff) + 183 * (color ushr 8 and 0xff) + 19 * (color and 0xff)) shr 8
}
