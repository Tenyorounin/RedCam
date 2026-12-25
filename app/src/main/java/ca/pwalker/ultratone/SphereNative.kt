package ca.pwalker.ultratone
internal object SphereNative {
    init { System.loadLibrary("sphere_native") }
    fun interface StageReporter { fun update(message:String) }
    external fun stitchPanorama(paths:Array<String>,width:Int,output:String,report:String,matchingMask:ByteArray,expectedMask:ByteArray,targetLabels:IntArray,groupedRequested:Boolean,recordedDirections:FloatArray,groundCalibration:FloatArray,maxIterations:Int,subjectModelPath:String,jointSurfaceRequested:Boolean,relativeDepthMaps:FloatArray,aiCleanupRequested:Boolean,stageReporter:StageReporter)
    external fun benchmarkPair(first:String,second:String,output:String,mode:Int):Int
    external fun blend(directory:String,count:Int,width:Int,height:Int,output:String,exposure:Boolean,seams:Boolean)
}


