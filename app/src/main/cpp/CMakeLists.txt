cmake_minimum_required(VERSION 3.22.1)
project(sphere_native)

# The Maven AAR's shared library omits native stitching symbols. Use the
# matching official SDK static modules, privately linked into this JNI library.
include(FetchContent)
FetchContent_Declare(opencv_android_sdk
    URL https://github.com/opencv/opencv/releases/download/4.10.0/opencv-4.10.0-android-sdk.zip
    URL_HASH SHA256=464d55abe64b53af3aeb73197cf4620535abd909916d06e6a8b7c32712013966
)
FetchContent_GetProperties(opencv_android_sdk)
if(NOT opencv_android_sdk_POPULATED)
    FetchContent_Populate(opencv_android_sdk)
endif()
set(OpenCV_DIR "${opencv_android_sdk_SOURCE_DIR}/sdk/native/jni")
if(NOT EXISTS "${OpenCV_DIR}/OpenCVConfig.cmake")
    set(OpenCV_DIR "${opencv_android_sdk_SOURCE_DIR}/OpenCV-android-sdk/sdk/native/jni")
endif()
set(OpenCV_STATIC ON)
find_package(OpenCV 4.10.0 REQUIRED CONFIG COMPONENTS core imgproc imgcodecs features2d calib3d video stitching dnn)
add_library(sphere_native SHARED sphere_native.cpp)
target_compile_features(sphere_native PRIVATE cxx_std_17)
target_include_directories(sphere_native PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(sphere_native PRIVATE ${OpenCV_LIBS} log)
target_link_options(sphere_native PRIVATE "-Wl,--exclude-libs,ALL")
