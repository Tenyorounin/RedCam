plugins {
    id("com.android.application") version "8.6.1" apply false
    id("org.jetbrains.kotlin.android") version "2.0.21" apply false
}

// Native stitching links the full OpenCV Android SDK; the existing AAR remains for Java features.
// Keep the app's existing build types and signing configuration unchanged.
project(":app") {
    plugins.withId("com.android.application") {
        extensions.configure<com.android.build.api.dsl.ApplicationExtension> {
            defaultConfig.externalNativeBuild.cmake {
                arguments.add("-DANDROID_STL=c++_shared")
                abiFilters.add("arm64-v8a")
            }
            externalNativeBuild.cmake {
                path = project(":app").file("src/main/cpp/CMakeLists.txt")
                version = "3.22.1"
            }
        }
    }
}
