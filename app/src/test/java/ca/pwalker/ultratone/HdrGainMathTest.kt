package ca.pwalker.ultratone

import org.junit.Assert.assertEquals
import org.junit.Test
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.pow
import kotlin.math.roundToInt
import kotlin.random.Random

class HdrGainMathTest {
    @Test fun exactBuild308GainCodesForRgbAndAlpha() {
        val random=Random(308)
        val settings=listOf(
            arrayOf(floatArrayOf(1f,1f,1f),floatArrayOf(4f,4f,4f),floatArrayOf(1f,1f,1f),
                floatArrayOf(0f,0f,0f),floatArrayOf(0f,0f,0f)),
            arrayOf(floatArrayOf(.7f,1f,.8f),floatArrayOf(5f,3.1f,4.2f),floatArrayOf(.8f,1.4f,.9f),
                floatArrayOf(.002f,.003f,.004f),floatArrayOf(.001f,.002f,.001f)),
            arrayOf(floatArrayOf(.9f,.95f,1.1f),floatArrayOf(12f,8f,11f),floatArrayOf(1.5f,1f,.6f),
                floatArrayOf(.015f,.013f,.01f),floatArrayOf(.01f,.01f,.012f))
        )
        for (p in settings) {
            val (low,high,gamma,epsSdr,epsHdr)=p
            val minGain=minOf(1f,low.minOrNull()!!).toDouble()
            val maxGain=maxOf(1f,high.maxOrNull()!!).toDouble()
            val logMin=ln(minGain); val logSpan=ln(maxGain)-logMin
            val math=HdrGainMath(low,high,gamma,epsSdr,epsHdr,minGain,maxGain)
            val table=Array(3) { c ->
                val a=ln(low[c].toDouble()); val b=ln(high[c].toDouble())
                DoubleArray(256) { v -> exp(a+(b-a)*(v/255.0).pow(gamma[c].toDouble())) }
            }
            val linear=DoubleArray(256) { v ->
                val s=v/255.0
                if(s<=0.04045) s/12.92 else ((s+0.055)/1.055).pow(2.4)
            }
            fun old(s: Int,g: Int,alphaOnly: Boolean): Int {
                val r=linear[s ushr 16 and 255]; val b=linear[s and 255]; val green=linear[s ushr 8 and 255]
                val gr=if(alphaOnly) g ushr 24 else g ushr 16 and 255
                val gg=if(alphaOnly) gr else g ushr 8 and 255
                val gb=if(alphaOnly) gr else g and 255
                val ySdr=0.2126*r+0.7152*green+0.0722*b
                val yHdr=0.2126*((r+epsSdr[0])*table[0][gr]-epsHdr[0]).coerceAtLeast(0.0)+
                    0.7152*((green+epsSdr[1])*table[1][gg]-epsHdr[1]).coerceAtLeast(0.0)+
                    0.0722*((b+epsSdr[2])*table[2][gb]-epsHdr[2]).coerceAtLeast(0.0)
                val ratio=if (ySdr<0.0005) 1.0 else (yHdr/ySdr).coerceIn(minGain,maxGain)
                return ((ln(ratio)-logMin)/logSpan*255.0).roundToInt().coerceIn(0,255)
            }
            for(alpha in listOf(false,true)) {
                repeat(50_000) {
                    val s=random.nextInt()
                    val g=random.nextInt()
                    assertEquals(old(s,g,alpha),math.code(s,g,alpha))
                }
                for(v in 0..255) for(g in listOf(0,1,127,128,254,255)) {
                    val s=(255 shl 24) or (v shl 16) or (v shl 8) or v
                    val gain=(g shl 24) or (g shl 16) or (g shl 8) or g
                    assertEquals(old(s,gain,alpha),math.code(s,gain,alpha))
                }
            }
        }
    }
}
