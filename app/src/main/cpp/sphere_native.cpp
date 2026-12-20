#include <jni.h>
#include <opencv2/opencv.hpp>
#include <opencv2/stitching/detail/exposure_compensate.hpp>
#include <opencv2/stitching/detail/seam_finders.hpp>
#include <opencv2/stitching/detail/blenders.hpp>
#include <stdexcept>
#include <fstream>
using namespace cv;
using namespace cv::detail;
static std::string str(JNIEnv* e,jstring s){const char* p=e->GetStringUTFChars(s,nullptr);std::string v(p);e->ReleaseStringUTFChars(s,p);return v;}
extern "C" JNIEXPORT void JNICALL Java_ca_pwalker_ultratone_SphereNative_blend(JNIEnv* env,jobject,jstring dir,jint count,jint width,jint height,jstring output,jboolean exposure,jboolean seams){
try{
 const auto root=str(env,dir);
 auto load=[&](int i){Mat m=imread(root+"/warp-"+std::to_string(i)+".png",IMREAD_UNCHANGED);if(m.empty()||m.channels()!=4)throw std::runtime_error("Invalid warped image");return m;};
 std::vector<Point> corners(count,Point(0,0));
 std::vector<UMat> images(count),masks(count);
 const Size low(width/4,height/4);
 for(int i=0;i<count;i++){
   Mat rgba=load(i),small,bgr,alpha;resize(rgba,small,low,0,0,INTER_NEAREST);cvtColor(small,bgr,COLOR_BGRA2BGR);extractChannel(small,alpha,3);threshold(alpha,alpha,0,255,THRESH_BINARY);bgr.copyTo(images[i]);alpha.copyTo(masks[i]);
 }
 Ptr<ExposureCompensator> comp=exposure?ExposureCompensator::createDefault(ExposureCompensator::GAIN_BLOCKS):ExposureCompensator::createDefault(ExposureCompensator::NO);
 comp->feed(corners,images,masks);
 std::vector<UMat> floats(count);
 for(int i=0;i<count;i++){comp->apply(i,corners[i],images[i],masks[i]);images[i].convertTo(floats[i],CV_32F);}
 if(seams){GraphCutSeamFinder finder(GraphCutSeamFinderBase::COST_COLOR_GRAD);finder.find(floats,corners,masks);}
 floats.clear();images.clear();
 MultiBandBlender blender(false,5);blender.prepare(Rect(0,0,width,height));
 for(int i=0;i<count;i++){
   Mat rgba=load(i),bgr,alpha,mask,expanded,shortImage;
   cvtColor(rgba,bgr,COLOR_BGRA2BGR);extractChannel(rgba,alpha,3);threshold(alpha,alpha,0,255,THRESH_BINARY);
   comp->apply(i,Point(0,0),bgr,alpha);
   dilate(masks[i].getMat(ACCESS_READ),expanded,Mat(),Point(-1,-1),2);
   resize(expanded,mask,Size(width,height),0,0,INTER_LINEAR);bitwise_and(mask,alpha,mask);
   bgr.convertTo(shortImage,CV_16S);blender.feed(shortImage,mask,Point(0,0));
 }
 Mat result,mask,finalImage;blender.blend(result,mask);result.convertTo(finalImage,CV_8U);
 std::vector<uchar> bytes; if(!imencode(".jpg",finalImage,bytes,{IMWRITE_JPEG_QUALITY,95}))throw std::runtime_error("JPEG encode failed"); std::ofstream stream(str(env,output),std::ios::binary);stream.write(reinterpret_cast<const char*>(bytes.data()),bytes.size());if(!stream)throw std::runtime_error("JPEG write failed");
}catch(const std::exception& e){jclass c=env->FindClass("java/lang/IllegalStateException");env->ThrowNew(c,e.what());}
}

#include <opencv2/stitching.hpp>
#include <opencv2/stitching/detail/warpers.hpp>
#include <opencv2/stitching/detail/util.hpp>
#include <algorithm>
#include <cmath>
#include <chrono>

extern "C" JNIEXPORT void JNICALL Java_ca_pwalker_ultratone_SphereNative_stitchPanorama(
        JNIEnv* env,jobject,jobjectArray paths,jint width,jstring output,jstring reportPath,jbyteArray matchingMask) {
    try {
        const int n=env->GetArrayLength(paths);
        if(n<2 || width<2 || width%2) throw std::runtime_error("Invalid panorama inputs");
        const auto report=str(env,reportPath);
        std::vector<Mat> images;
        for(int i=0;i<n;++i) {
            auto path=(jstring)env->GetObjectArrayElement(paths,i);
            auto name=str(env,path);
            env->DeleteLocalRef(path);
            Mat image=imread(name,IMREAD_COLOR | IMREAD_REDUCED_COLOR_2);
            if(image.empty()) throw std::runtime_error("Cannot decode frame "+std::to_string(i));
            // Bound memory, without projecting, correcting or supplying capture pose.
            double scale=std::min(1.0,1200.0/std::max(image.cols,image.rows));
            if(scale<1.0)resize(image,image,Size(),scale,scale,INTER_AREA);
            images.push_back(image);
        }
        auto stitcher=Stitcher::create(Stitcher::PANORAMA);
        // Only standard OpenCV features, matching, bundle adjustment, wave correction,
        // spherical warping, exposure compensation, seams and blending.
        stitcher->setFeaturesFinder(SIFT::create(2000));
        stitcher->setRegistrationResol(-1);
        stitcher->setCompositingResol(-1);
        stitcher->setWarper(makePtr<cv::SphericalWarper>());
        // Limit candidate image pairs only. OpenCV still performs the feature
        // matching, camera solve and composition exactly as in the baseline.
        if(matchingMask!=nullptr && env->GetArrayLength(matchingMask)>0) {
            if(env->GetArrayLength(matchingMask)!=n*n)throw std::runtime_error("Invalid matching mask size");
            Mat mask(n,n,CV_8U);
            env->GetByteArrayRegion(matchingMask,0,n*n,reinterpret_cast<jbyte*>(mask.ptr<uchar>()));
            if(env->ExceptionCheck())return;
            UMat candidateMask;
            mask.copyTo(candidateMask);
            stitcher->setMatchingMask(candidateMask);
        }
        const auto estimateStart=std::chrono::steady_clock::now();
        const auto status=stitcher->estimateTransform(images);
        const auto estimateMs=std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now()-estimateStart).count();
        const auto included=stitcher->component();
        auto saveReport=[&](int stage,int code,int panoWidth,int panoHeight){
            std::ofstream f(report);
            f<<"{\"opencvVersion\":\""<<CV_VERSION<<"\",\"stage\":"<<stage
             <<",\"statusCode\":"<<code<<",\"included\":[";
            for(size_t i=0;i<included.size();++i){if(i)f<<",";f<<included[i];}
            f<<"],\"nativeWidth\":"<<panoWidth<<",\"nativeHeight\":"<<panoHeight<<",\"estimateTransformMs\":"<<estimateMs<<"}";
        };
        saveReport(1,static_cast<int>(status),0,0);
        if(status!=Stitcher::OK)throw std::runtime_error("OpenCV camera solve status "+std::to_string(status));
        if(included.size()<2)throw std::runtime_error("No connected panorama component");
        const auto cameras=stitcher->cameras();
        if(cameras.size()!=included.size())throw std::runtime_error("OpenCV camera/component mismatch");
        // OpenCV composes a cropped spherical projection. Recover its angular origin
        // using the same scale and warper, so the 2:1 container does not stretch it.
        std::vector<double> focals;
        for(const auto& camera:cameras) focals.push_back(camera.focal);
        std::sort(focals.begin(),focals.end());
        size_t mid=focals.size()/2;
        float focal=static_cast<float>(focals.size()%2?focals[mid]:(focals[mid-1]+focals[mid])*0.5);
        if(!std::isfinite(focal)||focal<=0||focal>10000)throw std::runtime_error("Invalid solved spherical scale");
        cv::detail::SphericalWarper warper(focal);
        std::vector<Point> corners;
        std::vector<Size> sizes;
        for(size_t i=0;i<cameras.size();++i) {
            Mat K;
            cameras[i].K().convertTo(K,CV_32F);
            auto roi=warper.warpRoi(images.at(included[i]).size(),K,cameras[i].R);
            corners.push_back(roi.tl());sizes.push_back(roi.size());
        }
        const Rect roi=resultRoi(corners,sizes);
        if(roi.width<=0||roi.height<=0||static_cast<int64_t>(roi.width)*roi.height>32000000)
            throw std::runtime_error("OpenCV estimated an excessive panorama extent");
        Mat pano;
        const auto composed=stitcher->composePanorama(pano);
        saveReport(2,static_cast<int>(composed),pano.cols,pano.rows);
        if(composed!=Stitcher::OK||pano.empty())throw std::runtime_error("OpenCV compose status "+std::to_string(composed));
        if(pano.size()!=roi.size())throw std::runtime_error("OpenCV spherical ROI mismatch");
        const double ratio=width/(2.0*CV_PI*focal);
        Mat transform=(Mat_<double>(2,3)<<ratio,0,ratio*roi.x+width/2.0,0,ratio,ratio*roi.y);
        Mat canvas;
        warpAffine(pano,canvas,transform,Size(width,width/2),INTER_LINEAR,BORDER_CONSTANT,Scalar::all(0));
        std::vector<uchar> bytes;
        if(!imencode(".jpg",canvas,bytes,{IMWRITE_JPEG_QUALITY,95}))throw std::runtime_error("JPEG encode failed");
        std::ofstream stream(str(env,output),std::ios::binary);
        stream.write(reinterpret_cast<const char*>(bytes.data()),bytes.size());
        if(!stream)throw std::runtime_error("JPEG write failed");
    }catch(const std::exception& e){
        jclass c=env->FindClass("java/lang/IllegalStateException");
        env->ThrowNew(c,e.what());
    }
}
