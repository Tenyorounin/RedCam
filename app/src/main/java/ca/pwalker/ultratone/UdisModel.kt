package ca.pwalker.ultratone

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.net.Uri
import java.io.File
import java.nio.FloatBuffer
import java.security.MessageDigest
import java.util.zip.ZipInputStream

/** Original FP32 UDIS++ frozen inference, not a substitute optical-flow model. */
internal class UdisModel(private val context:Context):AutoCloseable {
    private val env=OrtEnvironment.getEnvironment()
    private val global:OrtSession
    private val local:OrtSession
    private var composition:OrtSession?=null
    init {
        val root=UdisModelStore.root(context)
        check(UdisModelStore.ready(context)){"Install the verified UDIS++ model ZIP first"}
        global=open(File(root,"warp-global.onnx"))
        try { local=open(File(root,"warp-local.onnx")) }
        catch(t:Throwable){ global.close();throw t }
    }
    private fun open(path:File):OrtSession=OrtSession.SessionOptions().use { opts ->
        opts.setIntraOpNumThreads(4)
        opts.setInterOpNumThreads(1)
        opts.setMemoryPatternOptimization(false)
        env.createSession(path.absolutePath,opts)
    }
    private fun tensor(values:FloatArray,shape:LongArray)=OnnxTensor.createTensor(env,FloatBuffer.wrap(values),shape)
    private fun values(result:OrtSession.Result,i:Int):FloatArray {
        val b=(result[i] as OnnxTensor).floatBuffer
        return FloatArray(b.remaining()).also { b.get(it) }
    }
    /** BGR, planar, 512x512, values in [-1,1]; output: 8 corners + 338 mesh offsets. */
    fun predict(a:FloatArray,b:FloatArray):FloatArray {
        require(a.size==3*512*512&&b.size==a.size)
        val shape=longArrayOf(1,3,512,512)
        val first=tensor(a,shape).use { x -> tensor(b,shape).use { y ->
            global.run(mapOf("a" to x,"b" to y)).use { r -> Triple(values(r,0),values(r,1),values(r,2)) }
        } }
        val h=first.first
        require(h.size==8&&h.all{it.isFinite()})
        val featureShape=longArrayOf(1,512,64,64)
        val warped=SphereNative.udisWarpFeatures(first.third,h)
        val mesh=tensor(first.second,featureShape).use { x -> tensor(warped,featureShape).use { y ->
            local.run(mapOf("a" to x,"b" to y)).use { values(it,0) }
        } }
        require(mesh.size==338&&mesh.all{it.isFinite()})
        return h+mesh
    }
    /** Original learned composition mask, for already registered image pairs.
     * It is deliberately not used to independently choose sphere-wide seams. */
    fun compositionMask(a:FloatArray,b:FloatArray,width:Int,height:Int):FloatArray {
        require(width>=512&&height>=512&&a.size==3*width*height&&a.size==b.size)
        val net=composition?:open(File(UdisModelStore.root(context),"composition.onnx")).also{composition=it}
        val shape=longArrayOf(1,3,height.toLong(),width.toLong())
        return tensor(a,shape).use { x -> tensor(b,shape).use { y ->
            net.run(mapOf("a" to x,"b" to y)).use {values(it,0)}
        }}
    }
    override fun close(){try{composition?.close()}finally{try{local.close()}finally{global.close()}}}
}

/** Models are deliberately separate from the signed APK; install once, offline. */
internal object UdisModelStore {
    private val hashes=mapOf(
        "warp-global.onnx" to "7e4eda3bfae4a564073374874d59e9548b7599756782399231dc3bbe9427ece6",
        "warp-local.onnx" to "dd4222d81cdf86c50332a1c9696125bb7dbe7aa7ddd003de3271f2d291c5aad0",
        "composition.onnx" to "c774451bfb5866c3e107c81724f23cb53d99897ec035a35b891d7eb6dff1ce21"
    )
    private const val PREF="udisExperimental"
    fun root(context:Context)=File(context.filesDir,"udis-fp32-b415895")
    fun ready(context:Context)=hashes.keys.all{File(root(context),it).isFile}&&File(root(context),"verified").isFile
    fun enabled(context:Context)=ready(context)&&context.getSharedPreferences("SphereCaptureActivity",Context.MODE_PRIVATE).getBoolean(PREF,false)
    fun setEnabled(context:Context,enabled:Boolean){context.getSharedPreferences("SphereCaptureActivity",Context.MODE_PRIVATE).edit().putBoolean(PREF,enabled&&ready(context)).apply()}
    private fun digest(file:File):String {
        val md=MessageDigest.getInstance("SHA-256")
        file.inputStream().use { input -> val b=ByteArray(64*1024);while(true){val n=input.read(b);if(n<0)break;md.update(b,0,n)} }
        return md.digest().joinToString(""){"%02x".format(it.toInt() and 255)}
    }
    @Synchronized fun install(context:Context,uri:Uri) {
        val root=root(context)
        if(ready(context))return
        val tmp=File(context.filesDir,"udis-import-tmp")
        tmp.deleteRecursively();check(tmp.mkdirs())
        try {
            val found=mutableSetOf<String>()
            var entries=0
            var total=0L
            ZipInputStream(context.contentResolver.openInputStream(uri)?:error("Cannot read model ZIP")).use { zip ->
                while(true){
                    val entry=zip.nextEntry?:break
                    require(++entries<=12){"Unexpected model archive"}
                    if(entry.name in hashes) {
                        require(!entry.isDirectory&&found.add(entry.name)){"Duplicate model"}
                        val f=File(tmp,entry.name)
                        f.outputStream().use { out ->
                            val b=ByteArray(64*1024)
                            while(true){val n=zip.read(b);if(n<0)break;total+=n;require(total<=370_000_000L){"Model ZIP too large"};out.write(b,0,n)}
                        }
                        require(digest(f)==hashes[entry.name]){"Model checksum mismatch: "+entry.name}
                    } else {
                        require(entry.name in setOf("manifest.json","LICENSE","NOTICE.txt")){"Unexpected model ZIP entry"}
                        val b=ByteArray(4096)
                        var nread=0
                        while(true){val n=zip.read(b);if(n<0)break;nread+=n;require(nread<=100_000){"Oversized metadata"}}
                    }
                    zip.closeEntry()
                }
            }
            require(found==hashes.keys){"Model ZIP is incomplete"}
            File(tmp,"verified").writeText("UDIS++ b415895, original FP32 checkpoints")
            root.deleteRecursively()
            check(tmp.renameTo(root)){"Could not install model pack"}
        }finally{tmp.deleteRecursively()}
    }
}
