package ca.pwalker.ultratone

import kotlin.math.abs
import kotlin.math.floor
import kotlin.math.roundToInt

/** Translation registration and conservative detail fusion, independent of Android bitmap IO. */
internal object DetailStackFusion {
    data class Gray(val width: Int, val height: Int, val pixels: IntArray) {
        init { require(width > 0 && height > 0 && pixels.size == width * height) }
        operator fun get(x: Int, y: Int) = pixels[y * width + x]
    }

    data class Shift(val x: Float, val y: Float, val cost: Double)
    private data class Score(val cost: Double, val count: Int)
    private fun score(a: Gray, b: Gray, dx: Int, dy: Int, margin: Int, stride: Int): Score {
        var cost = 0L
        var count = 0
        for (y in margin until a.height - margin step stride) {
            for (x in margin until a.width - margin step stride) {
                val gx = a[x+1,y] - a[x-1,y]
                val gy = a[x,y+1] - a[x,y-1]
                // Register on structure, not brightness or flat noise.
                if (abs(gx) + abs(gy) < 16) continue
                val bx = x + dx
                val by = y + dy
                val hx = b[bx+1,by] - b[bx-1,by]
                val hy = b[bx,by+1] - b[bx,by-1]
                cost += minOf(64, abs(gx-hx) + abs(gy-hy))
                count++
            }
        }
        return Score(if (count >= 32) cost.toDouble() / count else Double.POSITIVE_INFINITY, count)
    }

    /** Reference (x,y) corresponds to candidate (x+dx,y+dy). Both images are sampled identically. */
    fun match(a: Gray, b: Gray, radius: Int, stride: Int, subpixel: Boolean): Shift? {
        require(a.width == b.width && a.height == b.height && radius >= 1 && stride >= 1)
        val margin = radius + 2
        if (a.width <= 2 * margin || a.height <= 2 * margin) return null
        val size = 2 * radius + 1
        val costs = DoubleArray(size * size)
        var bx = 0
        var by = 0
        var best = Double.POSITIVE_INFINITY
        for (dy in -radius..radius) for (dx in -radius..radius) {
            val c = score(a,b,dx,dy,margin,stride).cost
            costs[(dy+radius)*size+dx+radius] = c
            if (c < best) { best=c; bx=dx; by=dy }
        }
        if (!best.isFinite() || best > (if (subpixel) 24.0 else 28.0)) return null
        if (abs(bx) == radius || abs(by) == radius) return null
        // Reject repetitive/ambiguous matches, comparing a distinct peak, not
        // the adjacent sample of a valid fractional-pixel peak.
        var second = Double.POSITIVE_INFINITY
        for (dy in -radius..radius) for (dx in -radius..radius) {
            if (abs(dx-bx) <= 1 && abs(dy-by) <= 1) continue
            second = minOf(second,costs[(dy+radius)*size+dx+radius])
        }
        if (second < best + maxOf(0.65, best * 0.06)) return null
        if (!subpixel) return Shift(bx.toFloat(),by.toFloat(),best)
        fun cost(x: Int,y: Int) = costs[(y+radius)*size+x+radius]
        fun offset(left: Double,center: Double,right: Double): Float {
            val curve=left+right-2*center
            if (!curve.isFinite() || curve <= 1e-4) return 0f
            return (0.5*(left-right)/curve).coerceIn(-0.5,0.5).toFloat()
        }
        return Shift(bx+offset(cost(bx-1,by),best,cost(bx+1,by)),
            by+offset(cost(bx,by-1),best,cost(bx,by+1)),best)
    }

    /** Reject frames with insufficient agreement between independent regions. */
    fun consensus(shifts: List<Shift>): Shift? {
        if (shifts.size < 3) return null
        fun median(v: List<Float>) = v.sorted()[v.size/2]
        val mx=median(shifts.map { it.x })
        val my=median(shifts.map { it.y })
        val inliers=shifts.filter { abs(it.x-mx)<=0.85f && abs(it.y-my)<=0.85f }
        if (inliers.size < 3 || inliers.size * 2 < shifts.size) return null
        return Shift(median(inliers.map { it.x }),median(inliers.map { it.y }),inliers.map { it.cost }.average())
    }

    fun luma(c: Int) = (54*(c ushr 16 and 255)+183*(c ushr 8 and 255)+19*(c and 255)) ushr 8

    private fun sameColour(a: Int,b: Int): Boolean =
        abs((a ushr 16 and 255)-(b ushr 16 and 255))<=20 &&
        abs((a ushr 8 and 255)-(b ushr 8 and 255))<=20 &&
        abs((a and 255)-(b and 255))<=20

    /** Reference is never spatially resampled; aligned candidate may only reduce noise
     * or contribute consistent detail. Reject motion and loss of reference edge contrast. */
    fun fuse(a: Int, ar: Int, ad: Int, b: Int, br: Int, bd: Int, portraitWeight: Int=255): Int {
        if (portraitWeight <= 0 || !sameColour(a,b) || !sameColour(ar,br) || !sameColour(ad,bd)) return a
        val la=luma(a); val lb=luma(b)
        val residual=abs(la-lb)
        val rResidual=abs(luma(ar)-luma(br)); val dResidual=abs(luma(ad)-luma(bd))
        if (maxOf(residual,rResidual,dResidual)>13) return a
        val ax=luma(ar)-la; val ay=luma(ad)-la
        val bx=luma(br)-lb; val by=luma(bd)-lb
        val aEdge=abs(ax)+abs(ay)
        val bEdge=abs(bx)+abs(by)
        if (abs(ax-bx)+abs(ay-by)>10+aEdge/3) return a
        if (aEdge >= 12 && bEdge*5 < aEdge*4) return a // do not average away a sharp edge
        // Half weighting on smooth, stable regions, less around strong edges.
        val confidence=(13-maxOf(residual,rResidual,dResidual)).coerceIn(0,8)
        val edgeWeight=if (aEdge>28) 64 else 128
        val weight=edgeWeight*confidence*portraitWeight/(8*255)
        if (weight<=0) return a
        fun channel(shift: Int): Int {
            val u=a ushr shift and 255; val v=b ushr shift and 255
            return (u*(256-weight)+v*weight+128) ushr 8
        }
        return (255 shl 24) or (channel(16) shl 16) or (channel(8) shl 8) or channel(0)
    }

    /** One aligned row sampled by fixed-point bilinear interpolation from two raw rows. */
    fun alignedRow(top: IntArray, bottom: IntArray, output: IntArray, shiftX: Float, fracY: Float) {
        val dx=floor(shiftX).toInt()
        val fx=((shiftX-dx)*256).roundToInt().coerceIn(0,256)
        val fy=(fracY*256).roundToInt().coerceIn(0,256)
        val w00=(256-fx)*(256-fy); val w10=fx*(256-fy)
        val w01=(256-fx)*fy; val w11=fx*fy
        for (x in output.indices) {
            val sx=x+dx
            if (sx<0 || sx+1>=top.size) { output[x]=0; continue }
            val a=top[sx]; val b=top[sx+1]; val c=bottom[sx]; val d=bottom[sx+1]
            fun ch(s: Int) = ((a ushr s and 255)*w00+(b ushr s and 255)*w10+
                (c ushr s and 255)*w01+(d ushr s and 255)*w11+32768) ushr 16
            output[x]=(255 shl 24) or (ch(16) shl 16) or (ch(8) shl 8) or ch(0)
        }
    }
}
