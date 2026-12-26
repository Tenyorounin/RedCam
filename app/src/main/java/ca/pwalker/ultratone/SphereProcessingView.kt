package ca.pwalker.ultratone

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Path
import android.os.SystemClock
import android.view.View
import kotlin.math.*

/** A light-weight rotating spherical grid, shown only during offline processing. */
internal class SphereProcessingView(context:Context):View(context) {
    private val paint=Paint(Paint.ANTI_ALIAS_FLAG)
    private val path=Path()
    private val density=resources.displayMetrics.density
    private var phaseText="Preparing photos"
    private var epoch=SystemClock.uptimeMillis()
    init {
        importantForAccessibility=IMPORTANT_FOR_ACCESSIBILITY_YES
        contentDescription=phaseText
        accessibilityLiveRegion=ACCESSIBILITY_LIVE_REGION_POLITE
        isClickable=false
    }
    fun setPhase(value:String){
        if(value==phaseText)return
        phaseText=value
        contentDescription=value
        invalidate()
    }
    override fun onVisibilityChanged(changedView:View,visibility:Int){
        super.onVisibilityChanged(changedView,visibility)
        if(visibility==VISIBLE){epoch=SystemClock.uptimeMillis();invalidate()}
    }
    override fun onDraw(canvas:Canvas){
        super.onDraw(canvas)
        if(width<=0||height<=0)return
        canvas.drawColor(Color.BLACK)
        val elapsed=(SystemClock.uptimeMillis()-epoch)/1000.0
        val r=min(64*density,min(width,height)*.17f).coerceAtLeast(1f)
        val cx=width*.5f
        val cy=height*.5f-16*density
        val tilt=.28
        val spin=elapsed*.83
        fun point(index:Int,x:Double,y:Double,z:Double){
            val py=y*cos(tilt)-z*sin(tilt)
            val xx=cx+(r*x).toFloat();val yy=cy-(r*py).toFloat()
            if(index==0)path.moveTo(xx,yy) else path.lineTo(xx,yy)
        }
        fun stroke(color:Int,stroke:Float){
            paint.color=color;paint.style=Paint.Style.STROKE;paint.strokeWidth=stroke
            canvas.drawPath(path,paint)
        }
        // Subtle rear grid; bright near-side meridian rotates across it.
        for(lat in -2..2){
            val a=lat*PI/6;path.reset()
            for(i in 0..48){
                val t=2*PI*i/48
                point(i,cos(a)*sin(t),sin(a),cos(a)*cos(t))
            }
            stroke(0x553c4349,1.2f*density)
        }
        for(i in 0..5){
            val longitude=i*PI/6+spin;path.reset()
            for(j in 0..48){
                val a=2*PI*j/48
                point(j,sin(a)*sin(longitude),cos(a),sin(a)*cos(longitude))
            }
            stroke(if(i==0)0xffe7bd67.toInt() else 0x997d7157.toInt(),if(i==0)1.8f*density else 1.1f*density)
        }
        paint.style=Paint.Style.STROKE;paint.strokeWidth=1.6f*density;paint.color=0xffe2bd71.toInt()
        canvas.drawCircle(cx,cy,r,paint)
        paint.strokeWidth=2.5f*density;paint.strokeCap=Paint.Cap.ROUND;paint.color=0xffffd28c.toInt()
        val ring=r+10*density
        canvas.drawArc(cx-ring,cy-ring,cx+ring,cy+ring,(elapsed*85).toFloat()%360f,72f,false,paint)
        paint.strokeCap=Paint.Cap.BUTT
        paint.style=Paint.Style.FILL;paint.color=0xffeeeeee.toInt()
        paint.textAlign=Paint.Align.CENTER;paint.textSize=14*resources.displayMetrics.scaledDensity
        canvas.drawText(phaseText,cx,cy+r+43*density,paint)
        if(isShown)postInvalidateDelayed(33)
    }
}
