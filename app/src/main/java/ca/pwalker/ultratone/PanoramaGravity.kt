package ca.pwalker.ultratone

import kotlin.math.sqrt

internal object PanoramaGravity {
    // SensorManager's device-to-world rotation uses world +Z up.
    // Match the existing viewfinder's display rotation convention. OpenCV
    // decodes JPEG EXIF orientation into image right/down/forward axes.
    fun imageDown(row: FloatArray, displayRotation: Int): FloatArray? {
        if(row.size!=3 || row.any{!it.isFinite()})return null
        val n=sqrt(row.sumOf{(it*it).toDouble()}).toFloat()
        if(n !in .9f..1.1f)return null
        val x=row[0]/n;val y=row[1]/n;val z=row[2]/n
        return when(displayRotation){
            0 -> floatArrayOf(-x,y,z)
            1 -> floatArrayOf(y,x,z)
            2 -> floatArrayOf(x,-y,z)
            3 -> floatArrayOf(-y,-x,z)
            else -> null
        }
    }
}
