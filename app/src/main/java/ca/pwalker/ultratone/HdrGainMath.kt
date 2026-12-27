package ca.pwalker.ultratone

import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.pow
import kotlin.math.roundToInt

/** Same double-precision camera-headroom formula as Build 308, with the
 * invariant weighted channel contributions tabulated by their exact 8-bit inputs.
 * No approximated transform, reduced gainmap precision or changed rounding. */
internal class HdrGainMath(
    low: FloatArray, high: FloatArray, gamma: FloatArray,
    epsSdr: FloatArray, epsHdr: FloatArray,
    private val minGain: Double, private val maxGain: Double
) {
    private val logMin=ln(minGain)
    private val logSpan=ln(maxGain)-logMin
    private val linear=DoubleArray(256) { v ->
        val s=v/255.0
        if (s<=0.04045) s/12.92 else ((s+0.055)/1.055).pow(2.4)
    }
    private val weights=doubleArrayOf(0.2126,0.7152,0.0722)
    private val sdr=Array(3) { c -> DoubleArray(256) { v -> weights[c]*linear[v] } }
    private val hdr=Array(3) { c ->
        val a=ln(low[c].toDouble()); val b=ln(high[c].toDouble())
        val gains=DoubleArray(256) { v -> exp(a+(b-a)*(v/255.0).pow(gamma[c].toDouble())) }
        DoubleArray(65536) { i ->
            weights[c]*((linear[i ushr 8]+epsSdr[c])*gains[i and 255]-epsHdr[c]).coerceAtLeast(0.0)
        }
    }

    fun code(source: Int,gain: Int,alphaOnly: Boolean): Int {
        val r=source ushr 16 and 255; val g=source ushr 8 and 255; val b=source and 255
        val gr=if(alphaOnly) gain ushr 24 else gain ushr 16 and 255
        val gg=if(alphaOnly) gr else gain ushr 8 and 255
        val gb=if(alphaOnly) gr else gain and 255
        // Preserve the addition order and all rounding in the original formula.
        val ySdr=sdr[0][r]+sdr[1][g]+sdr[2][b]
        val yHdr=hdr[0][(r shl 8) or gr]+hdr[1][(g shl 8) or gg]+hdr[2][(b shl 8) or gb]
        val ratio=if (ySdr<0.0005) 1.0 else (yHdr/ySdr).coerceIn(minGain,maxGain)
        return ((ln(ratio)-logMin)/logSpan*255.0).roundToInt().coerceIn(0,255)
    }
}
