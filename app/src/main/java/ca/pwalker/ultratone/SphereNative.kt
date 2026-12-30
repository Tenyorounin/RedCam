package ca.pwalker.ultratone
internal object SphereNative {
    init { System.loadLibrary("sphere_native") }
    fun interface StageReporter { fun update(message:String) }
    external fun repairSphere(base:String,paths:Array<String>,geometry:IntArray,marks:FloatArray,output:String,root:String,ai:Boolean,stageReporter:StageReporter)
    external fun recoverSphere(paths:Array<String>,width:Int,output:String,diagnosticDir:String,poses:FloatArray,ai:Boolean,stageReporter:StageReporter)
    external fun stitchPanorama(paths:Array<String>,width:Int,output:String,report:String,matchingMask:ByteArray,expectedMask:ByteArray,targetLabels:IntArray,groupedRequested:Boolean,recordedDirections:FloatArray,groundCalibration:FloatArray,maxIterations:Int,subjectModelPath:String,jointSurfaceRequested:Boolean,relativeDepthMaps:FloatArray,aiCleanupRequested:Boolean,horizontalPanorama:Boolean,panoramaAxis:Int,panoramaGravity:FloatArray,stageReporter:StageReporter)
}



