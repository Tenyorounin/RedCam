package ca.pwalker.ultratone

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.net.Uri
import java.io.File
import java.io.InputStream
import java.nio.FloatBuffer
import java.security.MessageDigest
import java.util.zip.ZipInputStream

/** Original or compact teacher-distilled UDIS++ inference. */
internal class UdisModel(private val context:Context):AutoCloseable {
    private val env=OrtEnvironment.getEnvironment()
    val variant=UdisModelStore.active(context) ?: error("Install a verified UDIS++ model ZIP first")
    private val global:OrtSession
    private val local:OrtSession
    private var composition:OrtSession?=null
    init {
        val root=UdisModelStore.root(context,variant)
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
        require(variant==UdisModelStore.Variant.FP32){"The Lite pack uses the existing spherical composition system"}
        val net=composition?:open(File(UdisModelStore.root(context,variant),"composition.onnx")).also{composition=it}
        val shape=longArrayOf(1,3,height.toLong(),width.toLong())
        return tensor(a,shape).use { x -> tensor(b,shape).use { y ->
            net.run(mapOf("a" to x,"b" to y)).use {values(it,0)}
        }}
    }
    override fun close(){try{composition?.close()}finally{try{local.close()}finally{global.close()}}}
}

/** Signed APK carries the verified Lite pack. Extract on the first background stitch. */
internal object UdisModelStore {
    enum class Variant(val label:String,val dir:String) {
        LITE("Lite","udis-lite-v1"), FP32("FP32 reference","udis-fp32-b415895")
    }
    private val reference=mapOf(
        "warp-global.onnx" to "7e4eda3bfae4a564073374874d59e9548b7599756782399231dc3bbe9427ece6",
        "warp-local.onnx" to "dd4222d81cdf86c50332a1c9696125bb7dbe7aa7ddd003de3271f2d291c5aad0",
        "composition.onnx" to "c774451bfb5866c3e107c81724f23cb53d99897ec035a35b891d7eb6dff1ce21"
    )
    private val lite=mapOf(
        "warp-global.onnx" to "f7109a00846012046610f65507b5b8608154686d8bbb7c0df2feb593361886a5",
        "warp-local.onnx" to "48423c3daed72c3da54d95487ea9d97fde9faa6c007d3f06da46d2bc2bfd111a"
    )
    private fun hashes(variant:Variant)=if(variant==Variant.LITE)lite else reference
    private const val MODEL_PREF="udisModelVariant"
    private const val BUNDLED_LITE="udis/UltraTone-UDISpp-Lite-models.zip"
    private fun prefs(context:Context)=context.getSharedPreferences("SphereCaptureActivity",Context.MODE_PRIVATE)
    fun root(context:Context,variant:Variant)=File(context.filesDir,variant.dir)
    fun ready(context:Context,variant:Variant)=hashes(variant).keys.all{File(root(context,variant),it).isFile}&&File(root(context,variant),"verified").isFile
    fun active(context:Context):Variant? {
        val selected=Variant.values().firstOrNull{it.name==prefs(context).getString(MODEL_PREF,null)}
        return selected?.takeIf{ready(context,it)} ?: Variant.values().firstOrNull{ready(context,it)}
    }
    fun ready(context:Context)=active(context)!=null
    fun select(context:Context,variant:Variant){require(ready(context,variant));prefs(context).edit().putString(MODEL_PREF,variant.name).apply()}
    private fun digest(file:File):String {
        val md=MessageDigest.getInstance("SHA-256")
        file.inputStream().use { input -> val b=ByteArray(64*1024);while(true){val n=input.read(b);if(n<0)break;md.update(b,0,n)} }
        return md.digest().joinToString(""){"%02x".format(it.toInt() and 255)}
    }
    fun bundledAvailable(context:Context)=runCatching {
        context.assets.list("udis")?.contains("UltraTone-UDISpp-Lite-models.zip")==true
    }.getOrDefault(false)
    @Synchronized fun ensureBundled(context:Context):Boolean {
        if(ready(context,Variant.LITE))return true
        if(!bundledAvailable(context))return false
        context.assets.open(BUNDLED_LITE).use { input ->
            check(installPack(context,input,Variant.LITE)==Variant.LITE)
        }
        return true
    }
    @Synchronized fun install(context:Context,uri:Uri):Variant {
        return (context.contentResolver.openInputStream(uri)?:error("Cannot read model ZIP")).use { input ->
            installPack(context,input,null).also{select(context,it)}
        }
    }
    private fun installPack(context:Context,input:InputStream,requiredVariant:Variant?):Variant {
        val tmp=File(context.filesDir,"udis-import-tmp")
        tmp.deleteRecursively();check(tmp.mkdirs())
        try {
            val found=mutableMapOf<String,String>()
            var entries=0
            var total=0L
            ZipInputStream(input).use { zip ->
                while(true){
                    val entry=zip.nextEntry?:break
                    require(++entries<=12){"Unexpected model archive"}
                    if(entry.name in reference) {
                        require(!entry.isDirectory&&entry.name !in found){"Duplicate model"}
                        val f=File(tmp,entry.name)
                        f.outputStream().use { out ->
                            val b=ByteArray(64*1024)
                            while(true){val n=zip.read(b);if(n<0)break;total+=n;require(total<=370_000_000L){"Model ZIP too large"};out.write(b,0,n)}
                        }
                        found[entry.name]=digest(f)
                    } else {
                        require(entry.name in setOf("manifest.json","LICENSE","NOTICE.txt")){"Unexpected model ZIP entry"}
                        val b=ByteArray(4096)
                        var nread=0
                        while(true){val n=zip.read(b);if(n<0)break;nread+=n;require(nread<=100_000){"Oversized metadata"}}
                    }
                    zip.closeEntry()
                }
            }
            val variant=Variant.values().firstOrNull{found==hashes(it)}?:error("Model ZIP checksum mismatch or incomplete pack")
            require(requiredVariant==null||variant==requiredVariant){"Wrong bundled model variant"}
            if(variant==Variant.LITE)require(total<=20_000_000L){"Lite pack exceeds 20 MB"}
            val root=root(context,variant)
            if(!ready(context,variant)){
                File(tmp,"verified").writeText("UDIS++ "+variant.label)
                root.deleteRecursively()
                check(tmp.renameTo(root)){"Could not install model pack"}
            }
            return variant
        }finally{tmp.deleteRecursively()}
    }
}
