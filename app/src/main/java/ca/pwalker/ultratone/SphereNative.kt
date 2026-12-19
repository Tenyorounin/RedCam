package ca.pwalker.ultratone
internal object SphereNative {
    init { System.loadLibrary("sphere_native") }
    external fun stitchPanorama(paths:Array<String>,width:Int,output:String,report:String)
    external fun blend(directory:String,count:Int,width:Int,height:Int,output:String,exposure:Boolean,seams:Boolean)
}
