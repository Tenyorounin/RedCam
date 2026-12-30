package ca.pwalker.ultratone

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.RectF
import android.net.Uri
import android.util.Xml
import android.view.MotionEvent
import android.view.View
import androidx.exifinterface.media.ExifInterface
import org.xmlpull.v1.XmlPullParser
import java.io.StringReader
import kotlin.math.*

/** GPano coordinates refer to the complete equirectangular canvas, not the crop. */
internal object SphereRepairImport {
    private const val GPANO="http://ns.google.com/photos/1.0/panorama/"
    private val viewKeys=setOf("PoseHeadingDegrees","PosePitchDegrees","PoseRollDegrees",
        "InitialViewHeadingDegrees","InitialViewPitchDegrees","InitialViewRollDegrees","InitialHorizontalFOVDegrees")
    data class Geometry(val width:Int,val height:Int,val left:Int,val top:Int,val cropWidth:Int,val cropHeight:Int,
                        val sourceCount:Int,val view:Map<String,Double>) {
        fun native()=intArrayOf(width,height,left,top)
    }
    data class Request(val sphere:Uri,val photos:List<Uri>,val marks:FloatArray)
    data class Preview(val bitmap:Bitmap,val geometry:Geometry)
    private fun parseXmp(xmp:String?):Map<String,String>{
        if(xmp.isNullOrBlank())return emptyMap()
        val values=mutableMapOf<String,String>()
        val parser=Xml.newPullParser()
        parser.setFeature(XmlPullParser.FEATURE_PROCESS_NAMESPACES,true)
        runCatching{parser.setFeature(XmlPullParser.FEATURE_PROCESS_DOCDECL,false)}
        parser.setInput(StringReader(xmp.trim{it<=' ' }))
        var property:String?=null
        while(parser.eventType!=XmlPullParser.END_DOCUMENT){
            when(parser.eventType){
                XmlPullParser.START_TAG -> {
                    for(i in 0 until parser.attributeCount)if(parser.getAttributeNamespace(i)==GPANO)
                        values[parser.getAttributeName(i)]=parser.getAttributeValue(i)
                    property=if(parser.namespace==GPANO)parser.name else null
                }
                XmlPullParser.TEXT -> property?.let{if(!parser.text.isNullOrBlank())values[it]=parser.text.trim()}
                XmlPullParser.END_TAG -> property=null
            }
            parser.next()
        }
        return values
    }
    internal fun geometry(rawWidth:Int,rawHeight:Int,rotation:Int,xmp:String?):Geometry {
        val swapped=rotation==90||rotation==270
        val cw=if(swapped)rawHeight else rawWidth
        val ch=if(swapped)rawWidth else rawHeight
        val gp=runCatching{parseXmp(xmp)}.getOrElse{
            if(xmp?.contains("GPano") == true)throw IllegalArgumentException("Cannot read Photo Sphere metadata")
            emptyMap()
        }
        require(gp["ProjectionType"]==null||gp["ProjectionType"]=="equirectangular"){"Select an equirectangular Photo Sphere"}
        val hasCrop=listOf("FullPanoWidthPixels","FullPanoHeightPixels","CroppedAreaImageWidthPixels","CroppedAreaImageHeightPixels",
            "CroppedAreaLeftPixels","CroppedAreaTopPixels").any{gp.containsKey(it)}
        fun value(name:String,default:Int):Int{
            if(!hasCrop)return default
            return if(gp.containsKey(name))gp[name]?.toIntOrNull()?:throw IllegalArgumentException("Invalid Photo Sphere crop metadata") else default
        }
        val w=value("FullPanoWidthPixels",cw);val h=value("FullPanoHeightPixels",ch)
        val x=value("CroppedAreaLeftPixels",0);val y=value("CroppedAreaTopPixels",0)
        require(w in 512..16000&&h>=256&&w==2*h&&w.toLong()*h<=100_000_000L&&
            cw>0&&ch>0&&cw==value("CroppedAreaImageWidthPixels",cw)&&ch==value("CroppedAreaImageHeightPixels",ch)&&
            x>=0&&y>=0&&cw<=w&&ch<=h&&x<=w-cw&&y<=h-ch){"Select a valid 2:1 Photo Sphere or a GPano-tagged crop (up to 100 MP)"}
        val view=gp.filterKeys{it in viewKeys}.mapNotNull{(k,v)->v.toDoubleOrNull()?.takeIf{it.isFinite()&&abs(it)<=360.0}?.let{k to it}}.toMap()
        return Geometry(w,h,x,y,cw,ch,gp["SourcePhotosCount"]?.toIntOrNull()?.coerceIn(0,100000)?:0,view)
    }
    fun readGeometry(context:Context,uri:Uri):Geometry{
        val bounds=BitmapFactory.Options().apply{inJustDecodeBounds=true}
        (context.contentResolver.openInputStream(uri)?:error("Cannot open selected Photo Sphere")).use{BitmapFactory.decodeStream(it,null,bounds)}
        val exif=runCatching{context.contentResolver.openInputStream(uri)?.use{ExifInterface(it)}}.getOrNull()
        require(exif?.isFlipped!=true){"Mirrored Photo Spheres are not supported"}
        return geometry(bounds.outWidth,bounds.outHeight,exif?.rotationDegrees?:0,exif?.getAttribute(ExifInterface.TAG_XMP))
    }
    fun preview(context:Context,uri:Uri):Preview{
        val g=readGeometry(context,uri)
        var sample=1
        while(max(g.cropWidth,g.cropHeight)/sample>1200)sample*=2
        val bitmap=context.contentResolver.openInputStream(uri)?.use{
            BitmapFactory.decodeStream(it,null,BitmapFactory.Options().apply{inSampleSize=sample})
        }?:error("Cannot preview Photo Sphere")
        val angle=runCatching{context.contentResolver.openInputStream(uri)?.use{ExifInterface(it).rotationDegrees}}.getOrNull()?:0
        val upright=if(angle==0)bitmap else Bitmap.createBitmap(bitmap,0,0,bitmap.width,bitmap.height,Matrix().apply{postRotate(angle.toFloat())},true).also{bitmap.recycle()}
        return Preview(upright,g)
    }
}

/** Touch marks are stored as normalized spherical coordinates, including the seam.
 * The mask preview uses the same 18-degree spherical radius as the native engine. */
internal class SphereRepairMarkView(context:Context,private val preview:SphereRepairImport.Preview):View(context){
    private val marks=ArrayList<Float>()
    private val paint=Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG)
    private val frame=RectF()
    private val mask=Bitmap.createBitmap(360,180,Bitmap.Config.ARGB_8888)
    private val pixels=IntArray(360*180)
    private val cosRadius=cos(Math.toRadians(18.0))
    private val rayX=DoubleArray(pixels.size);private val rayY=DoubleArray(pixels.size);private val rayZ=DoubleArray(pixels.size)
    init {
        contentDescription="Photo Sphere preview. Tap a damaged area to select it for replacement."
        for(y in 0 until 180)for(x in 0 until 360){
            val u=(x+.5)*2*PI/360-PI;val v=(y+.5)*PI/180;val i=y*360+x
            rayX[i]=sin(u)*sin(v);rayY[i]=-cos(v);rayZ[i]=cos(u)*sin(v)
        }
    }
    fun selections()=marks.toFloatArray()
    fun clearMarks(){marks.clear();updateMask()}
    private fun updateMask(){
        pixels.fill(0)
        for(i in marks.indices step 2){
            val u=marks[i]*2*PI-PI;val v=marks[i+1]*PI
            val cx=sin(u)*sin(v);val cy=-cos(v);val cz=cos(u)*sin(v)
            for(p in pixels.indices)if(cx*rayX[p]+cy*rayY[p]+cz*rayZ[p]>=cosRadius)pixels[p]=0x88ffd28c.toInt()
        }
        mask.setPixels(pixels,0,360,0,0,360,180);invalidate()
    }
    override fun onMeasure(widthMeasureSpec:Int,heightMeasureSpec:Int){
        val w=MeasureSpec.getSize(widthMeasureSpec);setMeasuredDimension(w,resolveSize(w/2,heightMeasureSpec))
    }
    override fun onDraw(canvas:Canvas){
        super.onDraw(canvas)
        val w=min(width.toFloat(),height*2f);val h=w/2f
        frame.set((width-w)/2,(height-h)/2,(width+w)/2,(height+h)/2)
        paint.color=Color.BLACK;canvas.drawRect(frame,paint)
        val g=preview.geometry
        val crop=RectF(frame.left+frame.width()*g.left/g.width,frame.top+frame.height()*g.top/g.height,
            frame.left+frame.width()*(g.left+g.cropWidth)/g.width,frame.top+frame.height()*(g.top+g.cropHeight)/g.height)
        canvas.drawBitmap(preview.bitmap,null,crop,paint)
        canvas.drawBitmap(mask,null,frame,paint)
    }
    override fun onTouchEvent(event:MotionEvent):Boolean{
        if(event.action==MotionEvent.ACTION_DOWN)return frame.contains(event.x,event.y)
        if(event.action==MotionEvent.ACTION_UP&&frame.contains(event.x,event.y)){
            val x=((event.x-frame.left)/frame.width()).coerceIn(0f,1f)
            val y=((event.y-frame.top)/frame.height()).coerceIn(0f,1f)
            val u=x*2*PI-PI;val v=y*PI
            var found=-1
            for(i in marks.indices step 2){
                val a=marks[i]*2*PI-PI;val b=marks[i+1]*PI
                if(sin(v)*sin(b)*cos(u-a)+cos(v)*cos(b)>cosRadius){found=i;break}
            }
            if(found>=0){marks.removeAt(found+1);marks.removeAt(found)}
            else if(marks.size<24){marks.add(x);marks.add(y)}
            updateMask();performClick();return true
        }
        return true
    }
    override fun performClick():Boolean{super.performClick();return true}
    fun release(){preview.bitmap.recycle();mask.recycle()}
}
