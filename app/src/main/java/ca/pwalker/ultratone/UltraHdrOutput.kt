package ca.pwalker.ultratone

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Gainmap
import android.os.Build
import androidx.annotation.RequiresApi
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.pow
import kotlin.math.roundToInt

/** Preserve real camera-recorded HDR headroom separately from UltraTone's SDR grade. */
internal object UltraHdrOutput {
    fun eligible(mode: ReferenceRenderer.Mode, macro: Boolean, stack: Boolean): Boolean =
        !macro && !stack && (mode == ReferenceRenderer.Mode.DAY || mode == ReferenceRenderer.Mode.SUNSET)

    fun hasGainmap(bitmap: Bitmap): Boolean = Build.VERSION.SDK_INT >= 34 && Api34.has(bitmap)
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
        fun has(bitmap: Bitmap)=bitmap.hasGainmap()
        fun clear(bitmap: Bitmap)=bitmap.setGainmap(null)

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
            val logMin=ln(minGain); val logSpan=ln(maxGain)-logMin
            val table=Array(3) { c ->
                val a=ln(low[c].toDouble()); val b=ln(high[c].toDouble())
                DoubleArray(256) { v -> exp(a+(b-a)*(v/255.0).pow(gamma[c].toDouble())) }
            }
            val linear=DoubleArray(256) { v ->
                val s=v/255.0
                if (s<=0.04045) s/12.92 else ((s+0.055)/1.055).pow(2.4)
            }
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
                for (y in 0 until h) {
                    val gy=((y+0.5)*pixels.height/h).toInt().coerceIn(0,pixels.height-1)
                    val sy=((y+0.5)*source.height/h).toInt().coerceIn(0,source.height-1)
                    pixels.getPixels(gainRow,0,pixels.width,0,gy,pixels.width,1)
                    source.getPixels(sourceRow,0,source.width,0,sy,source.width,1)
                    for (x in 0 until w) {
                        val gx=((x+0.5)*pixels.width/w).toInt().coerceIn(0,pixels.width-1)
                        val sx=((x+0.5)*source.width/w).toInt().coerceIn(0,source.width-1)
                        val g=gainRow[gx]; val s=sourceRow[sx]
                        val r=linear[s ushr 16 and 255]; val b=linear[s and 255]; val green=linear[s ushr 8 and 255]
                        val gr=if(alphaOnly) g ushr 24 else g ushr 16 and 255
                        val gg=if(alphaOnly) gr else g ushr 8 and 255
                        val gb=if(alphaOnly) gr else g and 255
                        val ySdr=0.2126*r+0.7152*green+0.0722*b
                        val yHdr=0.2126*((r+epsSdr[0])*table[0][gr]-epsHdr[0]).coerceAtLeast(0.0)+
                            0.7152*((green+epsSdr[1])*table[1][gg]-epsHdr[1]).coerceAtLeast(0.0)+
                            0.0722*((b+epsSdr[2])*table[2][gb]-epsHdr[2]).coerceAtLeast(0.0)
                        // Ratio represents camera-recorded luminance headroom, not
                        // synthetic contrast. Near black, avoid division instability.
                        val ratio=if (ySdr<0.0005) 1.0 else (yHdr/ySdr).coerceIn(minGain,maxGain)
                        val q=((ln(ratio)-logMin)/logSpan*255.0).roundToInt().coerceIn(0,255)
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
