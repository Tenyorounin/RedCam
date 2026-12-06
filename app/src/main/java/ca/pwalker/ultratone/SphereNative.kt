package ca.pwalker.ultratone
internal object SphereNative {
    init { check(org.opencv.android.OpenCVLoader.initLocal()); System.loadLibrary("sphere_native") }
    external fun blend(directory:String,count:Int,width:Int,height:Int,output:String,exposure:Boolean,seams:Boolean)
}
