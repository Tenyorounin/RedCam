package ca.pwalker.ultratone

import android.graphics.Bitmap
import android.graphics.Gainmap
import android.os.Build
import androidx.annotation.RequiresApi

/** Preserve real camera-recorded HDR headroom separately from UltraTone's SDR grade. */
internal object UltraHdrOutput {
    fun eligible(mode: ReferenceRenderer.Mode, macro: Boolean, stack: Boolean): Boolean =
        !macro && !stack && (mode == ReferenceRenderer.Mode.DAY || mode == ReferenceRenderer.Mode.SUNSET)

    fun hasGainmap(bitmap: Bitmap): Boolean = Build.VERSION.SDK_INT >= 34 && Api34.has(bitmap)
    fun encodingShape(bitmap: Bitmap): String = if (Build.VERSION.SDK_INT >= 34)
        Api34.shape(bitmap) else "${bitmap.width}x${bitmap.height}"

    fun removeGainmap(bitmap: Bitmap) {
        if (Build.VERSION.SDK_INT >= 34) Api34.clear(bitmap)
    }

    /** The source has already been rotated upright. The Android bitmap transform rotates
     * its gainmap as well. Do not attach a map to a geometrically different render. */
    fun retainCameraHeadroom(source: Bitmap, grade: Bitmap): Boolean {
        if (Build.VERSION.SDK_INT < 34 || source.width != grade.width || source.height != grade.height) return false
        return try { Api34.rebase(source,grade) } catch (e: Exception) {
            android.util.Log.w("UltraToneQuality","HDR map unavailable; keeping the standard grade",e)
            false
        }
    }

    @RequiresApi(34)
    private object Api34 {
        private var lastParameters: FloatArray?=null
        private var lastMath: HdrGainMath?=null

        @Synchronized private fun gainMath(low: FloatArray,high: FloatArray,gamma: FloatArray,
                                           epsSdr: FloatArray,epsHdr: FloatArray,min: Double,max: Double): HdrGainMath {
            val keys=low+high+gamma+epsSdr+epsHdr
            val cached=lastMath
            if (cached!=null && lastParameters?.contentEquals(keys)==true) return cached
            return HdrGainMath(low,high,gamma,epsSdr,epsHdr,min,max).also {
                lastParameters=keys
                lastMath=it
            }
        }

        fun has(bitmap: Bitmap)=bitmap.hasGainmap()
        fun clear(bitmap: Bitmap)=bitmap.setGainmap(null)
        fun shape(bitmap: Bitmap): String {
            val map=bitmap.gainmap?.gainmapContents
            return "${bitmap.width}x${bitmap.height}:${map?.width}x${map?.height}:${map?.config}"
        }

        fun rebase(source: Bitmap, grade: Bitmap): Boolean {
            if (!source.hasGainmap()) return false
            val camera=source.gainmap ?: return false
            val encoded=camera.gainmapContents
            if (encoded.width<=0 || encoded.height<=0) return false
            val low=camera.ratioMin
            val high=camera.ratioMax
            val gamma=camera.gamma
            val epsSdr=camera.epsilonSdr
            val epsHdr=camera.epsilonHdr
            if ((low+high+gamma+epsSdr+epsHdr).any { !it.isFinite() } ||
                low.any { it<=0f } || high.any { it<=0f } || gamma.any { it<=0f } ||
                (0..2).any { high[it]<low[it] }) return false
            val minGain=minOf(1f,low.minOrNull()!!).toDouble()
            val maxGain=maxOf(1f,high.maxOrNull()!!).toDouble()
            if (maxGain<=minGain || maxGain<=1.0001) return false
            val math=gainMath(low,high,gamma,epsSdr,epsHdr,minGain,maxGain)
            // Keep the map at most ~1 MP. No full-resolution HDR bitmap or float
            // frame is allocated. Sample source SDR colours in corresponding rows.
            val stride=maxOf(1,kotlin.math.ceil(kotlin.math.sqrt(encoded.width.toDouble()*encoded.height/1_000_000.0)).toInt())
            val w=(encoded.width+stride-1)/stride
            val h=(encoded.height+stride-1)/stride
            val pixels=if (encoded.config==Bitmap.Config.HARDWARE) encoded.copy(Bitmap.Config.ARGB_8888,false) ?: return false else encoded
            val neutral=Bitmap.createBitmap(w,h,Bitmap.Config.ARGB_8888)
            var attached=false
            try {
                val gainRow=IntArray(pixels.width); val sourceRow=IntArray(source.width); val out=IntArray(w)
                val alphaOnly=pixels.config==Bitmap.Config.ALPHA_8
                // Precompute the exact pixel-centre coordinate mapping once,
                // rather than dividing for both images at every gain-map pixel.
                val gainX=IntArray(w) { x -> ((x+0.5)*pixels.width/w).toInt().coerceIn(0,pixels.width-1) }
                val sourceX=IntArray(w) { x -> ((x+0.5)*source.width/w).toInt().coerceIn(0,source.width-1) }
                for (y in 0 until h) {
                    val gy=((y+0.5)*pixels.height/h).toInt().coerceIn(0,pixels.height-1)
                    val sy=((y+0.5)*source.height/h).toInt().coerceIn(0,source.height-1)
                    pixels.getPixels(gainRow,0,pixels.width,0,gy,pixels.width,1)
                    source.getPixels(sourceRow,0,source.width,0,sy,source.width,1)
                    for (x in 0 until w) {
                        val q=math.code(sourceRow[sourceX[x]],gainRow[gainX[x]],alphaOnly)
                        out[x]=(255 shl 24) or(q shl 16) or(q shl 8) or q
                    }
                    neutral.setPixels(out,0,w,0,y,w,1)
                }
                // Neutral log-gain deliberately keeps the graded hue and B&W
                // channels unchanged. The SDR pixels are exactly the usual grade.
                val result=Gainmap(neutral)
                result.setRatioMin(minGain.toFloat(),minGain.toFloat(),minGain.toFloat())
                result.setRatioMax(maxGain.toFloat(),maxGain.toFloat(),maxGain.toFloat())
                result.setGamma(1f,1f,1f)
                result.setEpsilonSdr(0f,0f,0f)
                result.setEpsilonHdr(0f,0f,0f)
                result.setMinDisplayRatioForHdrTransition(camera.minDisplayRatioForHdrTransition)
                result.setDisplayRatioForFullHdr(camera.displayRatioForFullHdr)
                grade.setGainmap(result)
                attached=grade.hasGainmap()
                return attached
            } finally {
                if (pixels!==encoded) pixels.recycle()
                if (!attached) neutral.recycle()
            }
        }
    }
}
