package ca.pwalker.ultratone

import android.animation.ValueAnimator
import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.LinearGradient
import android.graphics.Paint
import android.graphics.Path
import android.graphics.RectF
import android.graphics.Shader
import android.graphics.Typeface
import android.os.Bundle
import android.util.TypedValue
import android.view.Gravity
import android.view.KeyEvent
import android.view.MotionEvent
import android.view.ViewConfiguration
import android.view.ViewGroup
import android.view.accessibility.AccessibilityNodeInfo
import android.view.animation.DecelerateInterpolator
import android.widget.TextView
import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.roundToInt

/**
 * A single moving strip: each label, its tick and the arrow use the same
 * measured cell centers and scroll offset. A selected mode is committed only
 * on release (or a label click), never during a drag or animation.
 */
internal class ModeSelectorView(
    context:Context,
    private val names:List<String>,
    private val onSelected:(Int)->Unit
):ViewGroup(context) {
    private val paint=Paint(Paint.ANTI_ALIAS_FLAG)
    private val arrow=Path()
    private val track=RectF()
    private val yellow=0xffffd052.toInt()
    private val labels=names.mapIndexed{i,name->
        TextView(context).apply{
            text=name
            textSize=13f
            // Selection changes colour only. Fixed font metrics keep the text
            // and its cell from shifting when the first/last mode is selected.
            typeface=Typeface.create("sans-serif-medium",Typeface.NORMAL)
            gravity=Gravity.CENTER
            includeFontPadding=false
            setSingleLine(true)
            ellipsize=android.text.TextUtils.TruncateAt.END
            contentDescription="$name photo mode"
            setPadding(dp(2),0,dp(2),0)
            setOnClickListener{commit(i)}
            addView(this,LayoutParams(0,0))
        }
    }
    private val starts=IntArray(names.size)
    private val ends=IntArray(names.size)
    private val centers=FloatArray(names.size)
    private var vertical=false
    private var axisLength=0
    private var crossLength=0
    private var labelCross=0
    private var contentLength=0
    private var scrollOffset=0f
    private var selectedIndex=0
    private var highlightedIndex=-1
    private var position=0f
    private var animator:ValueAnimator?=null
    private var animationTarget=-1
    private val slop=ViewConfiguration.get(context).scaledTouchSlop
    private var downAxis=0f
    private var downCross=0f
    private var downCoordinate=0f
    private var downOnRail=false
    private var dragging=false
    private var gesture=false

    init{
        require(names.isNotEmpty())
        setWillNotDraw(false)
        clipChildren=true
        clipToPadding=true
        isFocusable=true
        importantForAccessibility=IMPORTANT_FOR_ACCESSIBILITY_YES
        contentDescription="Camera mode, ${names[0]}"
        highlight(0)
    }
    private fun dp(value:Int)=(value*resources.displayMetrics.density+.5f).toInt()

    fun setVertical(value:Boolean){
        if(vertical==value)return
        cancelGesture()
        vertical=value
        animator?.cancel()
        animator=null
        position=selectedIndex.toFloat()
        scrollOffset=0f
        requestLayout()
        invalidate()
    }

    fun setSelected(index:Int,animate:Boolean=true){
        val next=index.coerceIn(0,names.lastIndex)
        selectedIndex=next
        contentDescription="Camera mode, ${names[next]}. Drag the arrow or tap a mode."
        animateTo(next,animate)
    }

    override fun setEnabled(enabled:Boolean){
        if(isEnabled==enabled)return
        super.setEnabled(enabled)
        labels.forEach{it.isEnabled=enabled}
        if(!enabled){
            cancelGesture()
            // Automatic panorama/sphere capture can disable the dial while the
            // selection is still settling. Do not snap the strip to the end.
            animateTo(selectedIndex,true)
        }
        alpha=if(enabled)1f else .48f
        invalidate()
    }

    override fun onMeasure(widthMeasureSpec:Int,heightMeasureSpec:Int){
        val w=resolveSize(dp(if(vertical)124 else 380),widthMeasureSpec)
        val h=resolveSize(dp(if(vertical)224 else 62),heightMeasureSpec)
        setMeasuredDimension(w,h)
        axisLength=if(vertical)h else w
        crossLength=if(vertical)w else h
        labelCross=(crossLength-dp(30)).coerceAtLeast(0)
        // Prefer a fixed strip. Spend any available slack on cell spacing,
        // rather than creating a few pixels of overflow that shift every label
        // at either end of the dial.
        val metrics=resources.displayMetrics
        val normalPx=TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_SP,13f,metrics)
        val compactPx=TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_SP,12f,metrics)
        val textPaint=Paint(labels.first().paint)
        fun textWidths(px:Float,scale:Float=1f):IntArray{
            textPaint.textSize=px
            textPaint.textScaleX=scale
            return IntArray(names.size){ceil(textPaint.measureText(names[it])).toInt()}
        }
        fun minimum(widths:IntArray)=IntArray(names.size){i->
            if(vertical)dp(28) else maxOf(dp(34),widths[i]+dp(5))
        }
        var fontPx=normalPx
        var textScale=1f
        var widths=textWidths(fontPx)
        var minSizes=minimum(widths)
        if(!vertical&&minSizes.sum()>axisLength){
            // Use the smaller font only if it eliminates scrolling completely.
            // On genuinely narrow or accessibility-scaled displays retain 13sp
            // and reveal only the labels which do not fit.
            val compactWidths=textWidths(compactPx)
            val compactMin=minimum(compactWidths)
            if(compactMin.sum()<=axisLength){
                fontPx=compactPx
                widths=compactWidths
                minSizes=compactMin
            }else{
                // A small residual overflow is not a reason to move the whole
                // strip. Slightly condense the compact font, but never make it
                // excessively narrow just to accommodate a tiny viewport or
                // very large accessibility text.
                val narrowest=.85f
                if(minimum(textWidths(compactPx,narrowest)).sum()<=axisLength){
                    var lo=narrowest
                    var hi=1f
                    repeat(12){
                        val mid=(lo+hi)*.5f
                        if(minimum(textWidths(compactPx,mid)).sum()<=axisLength)lo=mid else hi=mid
                    }
                    fontPx=compactPx
                    textScale=lo
                    widths=textWidths(fontPx,textScale)
                    minSizes=minimum(widths)
                }
            }
        }
        labels.forEach{
            if(abs(it.textSize-fontPx)>.01f)it.setTextSize(TypedValue.COMPLEX_UNIT_PX,fontPx)
            if(abs(it.textScaleX-textScale)>.0001f)it.textScaleX=textScale
        }
        val ideal=IntArray(names.size){i->
            if(vertical)dp(34) else maxOf(dp(45),widths[i]+dp(14))
        }
        val sizes=fitCells(minSizes,ideal,axisLength)
        var cursor=0
        for(i in names.indices){
            val size=sizes[i]
            starts[i]=cursor
            cursor+=size
            ends[i]=cursor
            centers[i]=(starts[i]+ends[i])*.5f
            val childWidth=if(vertical)labelCross else size
            val childHeight=if(vertical)size else labelCross
            labels[i].measure(MeasureSpec.makeMeasureSpec(childWidth,MeasureSpec.EXACTLY),
                MeasureSpec.makeMeasureSpec(childHeight,MeasureSpec.EXACTLY))
        }
        contentLength=cursor
    }
    override fun onLayout(changed:Boolean,l:Int,t:Int,r:Int,b:Int){
        for(i in names.indices){
            if(vertical)labels[i].layout(0,starts[i],labelCross,ends[i])
            else labels[i].layout(starts[i],0,ends[i],labelCross)
        }
        placeStrip()
    }
    private fun centerFor(value:Float):Float{
        val bounded=value.coerceIn(0f,names.lastIndex.toFloat())
        val a=floor(bounded).toInt()
        val b=(a+1).coerceAtMost(names.lastIndex)
        return centers[a]+(centers[b]-centers[a])*(bounded-a)
    }
    private fun positionFor(coordinate:Float):Float{
        if(coordinate<=centers.first())return 0f
        if(coordinate>=centers.last())return names.lastIndex.toFloat()
        for(i in 0 until names.lastIndex){
            if(coordinate<=centers[i+1]){
                return i+(coordinate-centers[i])/(centers[i+1]-centers[i]).coerceAtLeast(1f)
            }
        }
        return names.lastIndex.toFloat()
    }
    /**
     * If every label can fit, use all the available length with stable cells.
     * Compress only spacing before giving up and allowing genuine overflow.
     */
    private fun fitCells(minimum:IntArray,ideal:IntArray,available:Int):IntArray{
        val minTotal=minimum.sum()
        val idealTotal=ideal.sum()
        if(minTotal>available)return minimum.copyOf()
        if(idealTotal<=available){
            val extra=available-idealTotal
            return IntArray(ideal.size){i->ideal[i]+extra/ideal.size+if(i<extra%ideal.size)1 else 0}
        }
        val room=available-minTotal
        val optional=idealTotal-minTotal
        val result=IntArray(ideal.size){i->minimum[i]+((ideal[i]-minimum[i]).toLong()*room/optional).toInt()}
        // Integer rounding: distribute leftover pixels only to cells with room.
        var left=available-result.sum()
        for(i in result.indices){
            if(left==0)break
            if(result[i]<ideal[i]){result[i]++;left--}
        }
        return result
    }
    private fun placeStrip(){
        val overflow=(contentLength-axisLength).coerceAtLeast(0).toFloat()
        if(overflow==0f){
            // All labels are visible. Only the arrow and ribbed texture move.
            scrollOffset=0f
        }else{
            // A genuinely small viewport needs scrolling, but do not recenter
            // every mode. Reveal only the part of the selected cell that is
            // actually clipped. At the ends there is no bounce or extra shift.
            val bounded=position.coerceIn(0f,names.lastIndex.toFloat())
            val a=floor(bounded).toInt()
            val b=(a+1).coerceAtMost(names.lastIndex)
            val fraction=bounded-a
            val start=starts[a]+(starts[b]-starts[a])*fraction
            val end=ends[a]+(ends[b]-ends[a])*fraction
            val old=scrollOffset.coerceIn(0f,overflow)
            val needed=when{
                end-start>axisLength->centerFor(position)-axisLength*.5f
                start<old->start
                end>old+axisLength->end-axisLength
                else->old
            }
            scrollOffset=needed.coerceIn(0f,overflow)
        }
        labels.forEach{
            it.translationX=if(vertical)0f else -scrollOffset
            it.translationY=if(vertical)-scrollOffset else 0f
        }
        highlight(position.roundToInt().coerceIn(0,names.lastIndex))
        invalidate()
    }
    private fun highlight(index:Int){
        if(index==highlightedIndex)return
        highlightedIndex=index
        labels.forEachIndexed{i,label->
            val active=i==index
            label.isSelected=active
            label.setTextColor(if(active)yellow else 0xffd4d5d8.toInt())
        }
    }
    private fun animateTo(index:Int,animate:Boolean){
        if(animator?.isRunning==true && animationTarget==index && animate)return
        animator?.cancel()
        animator=null
        animationTarget=index
        if(!animate||!isLaidOut||abs(position-index)<.001f){
            position=index.toFloat()
            placeStrip()
            return
        }
        animator=ValueAnimator.ofFloat(position,index.toFloat()).apply{
            duration=(160+abs(position-index)*32).toLong().coerceAtMost(320)
            interpolator=DecelerateInterpolator(1.45f)
            addUpdateListener{
                position=it.animatedValue as Float
                placeStrip()
            }
            start()
        }
    }
    override fun onDraw(canvas:Canvas){
        super.onDraw(canvas)
        if(axisLength<=0||crossLength<dp(24))return
        val saved=canvas.save()
        // Draw in an axis/cross coordinate system; landscape swaps the axes.
        if(vertical){canvas.rotate(90f);canvas.scale(1f,-1f)}
        val barStart=(crossLength-dp(20)).toFloat()
        val barEnd=(crossLength-dp(4)).toFloat()
        val left=dp(4).toFloat()
        val right=axisLength-dp(4).toFloat()
        if(right<=left){canvas.restoreToCount(saved);return}
        track.set(left,barStart,right,barEnd)
        paint.style=Paint.Style.FILL
        paint.shader=LinearGradient(0f,barStart,0f,barEnd,
            intArrayOf(0xff4b4e54.toInt(),0xff222429.toInt(),0xff111216.toInt()),
            floatArrayOf(0f,.46f,1f),Shader.TileMode.CLAMP)
        canvas.drawRoundRect(track,dp(5).toFloat(),dp(5).toFloat(),paint)
        paint.shader=null
        // Ribs translate with the strip as the indicator moves.
        val clip=canvas.save()
        canvas.clipRect(track.left+dp(2),track.top+dp(2),track.right-dp(2),track.bottom-dp(2))
        val step=dp(5).coerceAtLeast(1).toFloat()
        val phase=((centerFor(position)*.48f+scrollOffset)%step+step)%step
        var x=left-phase
        while(x<right){
            paint.color=0xff101114.toInt()
            canvas.drawRect(x,barStart+dp(2),x+dp(2),barEnd-dp(2),paint)
            paint.color=0xff60636a.toInt()
            canvas.drawRect(x+dp(2),barStart+dp(2),x+dp(3),barEnd-dp(2),paint)
            x+=step
        }
        canvas.restoreToCount(clip)
        // Tick and arrow positions are derived from the same measured centers.
        paint.strokeWidth=dp(2).toFloat()
        paint.strokeCap=Paint.Cap.ROUND
        for(i in names.indices){
            val cx=centers[i]-scrollOffset
            if(cx<left||cx>right)continue
            paint.color=if(i==highlightedIndex)yellow else 0xffd4aa44.toInt()
            canvas.drawLine(cx,barStart-dp(7),cx,barStart-dp(3),paint)
        }
        paint.strokeCap=Paint.Cap.BUTT
        val cx=centerFor(position)-scrollOffset
        arrow.reset()
        arrow.moveTo(cx,barStart-dp(1))
        arrow.lineTo(cx-dp(6),barEnd-dp(3))
        arrow.lineTo(cx+dp(6),barEnd-dp(3))
        arrow.close()
        paint.color=Color.BLACK
        paint.style=Paint.Style.STROKE
        paint.strokeWidth=dp(2).toFloat()
        canvas.drawPath(arrow,paint)
        paint.style=Paint.Style.FILL
        paint.color=yellow
        canvas.drawPath(arrow,paint)
        canvas.restoreToCount(saved)
    }

    private fun axis(e:MotionEvent)=if(vertical)e.y else e.x
    private fun cross(e:MotionEvent)=if(vertical)e.x else e.y
    private fun beginGesture(e:MotionEvent){
        downAxis=axis(e)
        downCross=cross(e)
        downOnRail=downCross>=labelCross
        downCoordinate=if(downOnRail)downAxis+scrollOffset else centerFor(position)
        dragging=false
        gesture=true
    }
    private fun cancelGesture(){
        gesture=false
        dragging=false
        parent?.requestDisallowInterceptTouchEvent(false)
    }
    override fun onInterceptTouchEvent(e:MotionEvent):Boolean{
        if(!isEnabled)return false
        when(e.actionMasked){
            MotionEvent.ACTION_DOWN->{beginGesture(e);return downOnRail}
            MotionEvent.ACTION_MOVE->{
                if(gesture&&abs(axis(e)-downAxis)>slop&&abs(axis(e)-downAxis)>=abs(cross(e)-downCross)){
                    // The intercepted MOVE can be consumed while Android cancels
                    // the child's click. Apply it now so even a quick drag works.
                    dragging=true
                    animator?.cancel()
                    animator=null
                    position=positionFor(downCoordinate+axis(e)-downAxis)
                    placeStrip()
                    parent?.requestDisallowInterceptTouchEvent(true)
                    return true
                }
            }
            MotionEvent.ACTION_UP,MotionEvent.ACTION_CANCEL->cancelGesture()
        }
        return false
    }
    override fun onTouchEvent(e:MotionEvent):Boolean{
        if(!isEnabled)return false
        when(e.actionMasked){
            MotionEvent.ACTION_DOWN->{
                beginGesture(e)
                parent?.requestDisallowInterceptTouchEvent(true)
                return true
            }
            MotionEvent.ACTION_MOVE->{
                if(!gesture)return false
                if(!dragging&&abs(axis(e)-downAxis)>slop){
                    dragging=true
                    animator?.cancel()
                    animator=null
                    parent?.requestDisallowInterceptTouchEvent(true)
                }
                if(dragging){
                    position=positionFor(downCoordinate+axis(e)-downAxis)
                    placeStrip()
                }
                return true
            }
            MotionEvent.ACTION_UP->{
                if(!gesture)return true
                val index=if(dragging)position.roundToInt() else positionFor(axis(e)+scrollOffset).roundToInt()
                cancelGesture()
                performClick()
                commit(index)
                return true
            }
            MotionEvent.ACTION_CANCEL->{
                cancelGesture()
                animateTo(selectedIndex,true)
                return true
            }
            MotionEvent.ACTION_POINTER_DOWN,MotionEvent.ACTION_POINTER_UP->{
                cancelGesture()
                animateTo(selectedIndex,true)
                return true
            }
        }
        return true
    }
    override fun performClick():Boolean{
        super.performClick()
        return true
    }
    private fun commit(index:Int){
        if(isEnabled)onSelected(index.coerceIn(0,names.lastIndex))
    }
    override fun onInitializeAccessibilityNodeInfo(info:AccessibilityNodeInfo){
        super.onInitializeAccessibilityNodeInfo(info)
        info.className="android.widget.SeekBar"
        info.rangeInfo=AccessibilityNodeInfo.RangeInfo.obtain(
            AccessibilityNodeInfo.RangeInfo.RANGE_TYPE_INT,0f,names.lastIndex.toFloat(),selectedIndex.toFloat())
        if(isEnabled){
            if(selectedIndex<names.lastIndex)info.addAction(AccessibilityNodeInfo.AccessibilityAction.ACTION_SCROLL_FORWARD)
            if(selectedIndex>0)info.addAction(AccessibilityNodeInfo.AccessibilityAction.ACTION_SCROLL_BACKWARD)
            info.addAction(AccessibilityNodeInfo.AccessibilityAction.ACTION_SET_PROGRESS)
        }
    }
    override fun performAccessibilityAction(action:Int,arguments:Bundle?):Boolean{
        if(isEnabled){
            val index=when(action){
                AccessibilityNodeInfo.ACTION_SCROLL_FORWARD->selectedIndex+1
                AccessibilityNodeInfo.ACTION_SCROLL_BACKWARD->selectedIndex-1
                AccessibilityNodeInfo.AccessibilityAction.ACTION_SET_PROGRESS.id->
                    arguments?.getFloat(AccessibilityNodeInfo.ACTION_ARGUMENT_PROGRESS_VALUE,selectedIndex.toFloat())?.roundToInt()?:selectedIndex
                else->null
            }
            if(index!=null){commit(index);return true}
        }
        return super.performAccessibilityAction(action,arguments)
    }
    override fun onKeyDown(keyCode:Int,event:KeyEvent):Boolean{
        if(isEnabled){
            val step=when(keyCode){
                KeyEvent.KEYCODE_DPAD_LEFT,KeyEvent.KEYCODE_DPAD_UP->-1
                KeyEvent.KEYCODE_DPAD_RIGHT,KeyEvent.KEYCODE_DPAD_DOWN->1
                else->0
            }
            if(step!=0){commit(selectedIndex+step);return true}
        }
        return super.onKeyDown(keyCode,event)
    }
    override fun onDetachedFromWindow(){
        animator?.cancel()
        animator=null
        cancelGesture()
        position=selectedIndex.toFloat()
        super.onDetachedFromWindow()
    }
}
