import java.net.URL
import java.security.MessageDigest

plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

val portraitDepthModel = layout.projectDirectory.file("src/main/assets/fused_model_uint8_256.onnx")
val downloadPortraitDepthModel by tasks.registering {
    outputs.file(portraitDepthModel)
    doLast {
        val modelFile = portraitDepthModel.asFile
        if (!modelFile.exists() || modelFile.length() != 27_342_208L) {
            modelFile.parentFile.mkdirs()
            val temporary = modelFile.resolveSibling("${modelFile.name}.download")
            val url = URL(
                "https://github.com/shubham0204/Depth-Anything-Android/releases/download/model-v2/fused_model_uint8_256.onnx"
            )
            val connection = url.openConnection()
            connection.connectTimeout = 20_000
            connection.readTimeout = 120_000
            connection.getInputStream().use { input ->
                temporary.outputStream().use { output -> input.copyTo(output) }
            }
            check(temporary.length() == 27_342_208L) { "Portrait depth model download was incomplete" }
            check(modelFile.delete() || !modelFile.exists()) { "Could not replace the portrait depth model" }
            check(temporary.renameTo(modelFile)) { "Could not install the portrait depth model" }
        }
    }
}

// Small, offline COCO detector used only for Photo Sphere seam ownership.
val sphereSubjectModel = layout.projectDirectory.file("src/main/assets/sphere_nanodet.onnx")
val sphereSubjectSha256 = "4b82da9944b88577175ee23a459dce2e26e6e4be573def65b1055dc2d9720186"
val downloadSphereSubjectModel by tasks.registering {
    inputs.property("sha256",sphereSubjectSha256)
    outputs.file(sphereSubjectModel)
    doLast {
        val file = sphereSubjectModel.asFile
        fun verified(f: java.io.File): Boolean {
            if (!f.isFile || f.length()!=3_800_954L) return false
            val digest = MessageDigest.getInstance("SHA-256")
            f.inputStream().use { input ->
                val buffer = ByteArray(32*1024)
                while (true) {
                    val size=input.read(buffer)
                    if (size<0) break
                    digest.update(buffer,0,size)
                }
            }
            return digest.digest().joinToString("") { "%02x".format(it.toInt() and 255) } == sphereSubjectSha256
        }
        if (!verified(file)) {
            file.parentFile.mkdirs()
            val temporary = file.resolveSibling(file.name+".download")
            val url=URL("https://media.githubusercontent.com/media/opencv/opencv_zoo/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/object_detection_nanodet/object_detection_nanodet_2022nov.onnx")
            val connection=url.openConnection()
            connection.connectTimeout=20_000
            connection.readTimeout=120_000
            try {
                connection.getInputStream().use { input -> temporary.outputStream().use { output -> input.copyTo(output) } }
                check(verified(temporary)) { "Photo Sphere subject model failed SHA-256 verification" }
                check(file.delete()||!file.exists()) { "Could not replace subject model" }
                check(temporary.renameTo(file)) { "Could not install subject model" }
            } finally { temporary.delete() }
        }
    }
}

// Offline, optional generative pole-gap repair. Pinned MIT-licensed MI-GAN
// pipeline; no cloud inference or runtime download. An unavailable model
// must not prevent building the non-AI camera and gallery fixes.
val sphereInpaintModel=layout.projectDirectory.file("src/main/assets/sphere_migan_pipeline_v2.onnx")
val sphereInpaintSha256="6f1f3530a1a2324b19752018ce756088b07973cda8d7d890034ace5c8a48c40b"
val downloadSphereInpaintModel by tasks.registering {
    inputs.property("sha256",sphereInpaintSha256)
    outputs.file(sphereInpaintModel)
    doLast {
        val file=sphereInpaintModel.asFile
        fun verified(f:java.io.File):Boolean {
            if(!f.isFile)return false
            val digest=MessageDigest.getInstance("SHA-256")
            f.inputStream().use{input->
                val buffer=ByteArray(32*1024)
                while(true){val n=input.read(buffer);if(n<0)break;digest.update(buffer,0,n)}
            }
            return digest.digest().joinToString(""){"%02x".format(it.toInt() and 255)}==sphereInpaintSha256
        }
        if(!verified(file)){
            file.delete()
            file.parentFile.mkdirs()
            val temp=file.resolveSibling(file.name+".download")
            try{
                val url=URL("https://huggingface.co/andraniksargsyan/migan/resolve/1538c135034b8cfe7a8472f34d09c8a5a45b17a7/migan_pipeline_v2.onnx")
                val connection=url.openConnection()
                connection.connectTimeout=20_000
                connection.readTimeout=120_000
                connection.getInputStream().use{input->temp.outputStream().use{output->input.copyTo(output)}}
                check(verified(temp)){"MI-GAN model failed SHA-256 verification"}
                check(temp.renameTo(file)){"Cannot install MI-GAN model"}
                logger.lifecycle("Verified offline MI-GAN model bundled")
            }catch(e:Exception){
                logger.warn("Optional MI-GAN model unavailable; original Photo Sphere pipeline remains enabled: "+e.message)
            }finally{temp.delete()}
        }else logger.lifecycle("Verified cached offline MI-GAN model")
    }
}
tasks.named("preBuild").configure { dependsOn(downloadPortraitDepthModel,downloadSphereSubjectModel,downloadSphereInpaintModel) }

android {
    namespace = "ca.pwalker.ultratone"
    compileSdk = 35
    ndkVersion = "27.2.12479018"
    externalNativeBuild {
        cmake {
            path = file("src/main/cpp/CMakeLists.txt")
            version = "3.22.1"
        }
    }

    defaultConfig {
        applicationId = "ca.pwalker.ultratone"
        minSdk = 26
        targetSdk = 35
        versionCode = 69
        versionName = "1.1.0"
        externalNativeBuild { cmake { arguments += "-DANDROID_STL=c++_static" } }
        // Identify the installed CI build without changing release version or signing.
        resValue("string", "ultratone_build_number", System.getenv("GITHUB_RUN_NUMBER") ?: "local")
    }

    // Preserve the established signing identity so V1 installs over existing UltraTone builds.
    signingConfigs {
        create("sharedDebug") {
            storeFile = file("ultratone-ci-debug.keystore")
            storePassword = "android"
            keyAlias = "ultratone-debug"
            keyPassword = "android"
        }
    }

    buildTypes {
        getByName("debug") {
            signingConfig = signingConfigs.getByName("sharedDebug")
        }
        getByName("release") {
            signingConfig = signingConfigs.getByName("sharedDebug")
            isDebuggable = false
            // Preserve the validated processing code and reflected model dependencies.
            isMinifyEnabled = false
        }
    }

    // Build the arm64 APK first. Other Android ABIs can be added after validating
    // the rendering and capture path on the target phone.
    splits {
        abi {
            isEnable = true
            reset()
            include("arm64-v8a")
            isUniversalApk = false
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    kotlinOptions {
        jvmTarget = "17"
    }
}

dependencies {
    testImplementation("junit:junit:4.13.2")
    implementation("org.opencv:opencv:4.10.0")
    implementation("androidx.activity:activity-ktx:1.10.1")
    implementation("androidx.camera:camera-camera2:1.4.1")
    implementation("androidx.camera:camera-lifecycle:1.4.1")
    implementation("androidx.camera:camera-view:1.4.1")
    implementation("androidx.camera:camera-extensions:1.4.1")
    implementation("androidx.exifinterface:exifinterface:1.3.7")
    implementation("com.google.mlkit:segmentation-selfie:16.0.0-beta6")
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.22.0")
}


