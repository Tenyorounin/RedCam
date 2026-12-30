// Camera Coach reads a small viewfinder sample, independently of capture and stitching.
#pragma once
#include <memory>
namespace camera_coach {
static std::mutex detectorLock;
static std::unique_ptr<sphere_render::SubjectDetector> detector;
static std::string detectorPath;
static bool failed=false;

static std::vector<float> analyze(const Mat& image,const std::string& path) {
    Mat gray,edge;
    cvtColor(image,gray,COLOR_BGR2GRAY);
    const float pixels=float(gray.total());
    float dark=float(countNonZero(gray<40))/pixels;
    // White or near-white preview regions are not proof of sensor clipping.
    float bright=float(countNonZero(gray>245))/pixels;
    Canny(gray,edge,65,150);
    float clutter=float(countNonZero(edge))/pixels;
    std::vector<Vec4i> lines;
    HoughLinesP(edge,lines,1,CV_PI/180,45,image.cols*.42,12);
    std::vector<std::pair<float,float>> angles;
    for(auto l:lines) {
        float dx=float(l[2]-l[0]),dy=float(l[3]-l[1]);
        if(dx<0){dx=-dx;dy=-dy;}
        if(dx<1)continue;
        float angle=std::atan2(dy,dx)*180.f/float(CV_PI);
        if(std::abs(angle)<=18.f)angles.push_back({angle,std::hypot(dx,dy)});
    }
    // A single sloping architectural edge is insufficient evidence of tilt.
    float angle=0,confidence=0;
    if(angles.size()>=2) {
        float best=0,total=0;
        for(auto a:angles)total+=a.second;
        for(auto a:angles){
            float weight=0,sum=0;int count=0;
            for(auto b:angles)if(std::abs(a.first-b.first)<=2.5f){weight+=b.second;sum+=b.first*b.second;++count;}
            if(count>=2&&weight>best){best=weight;angle=sum/weight;}
        }
        if(best>image.cols*.85f&&total>0)confidence=best/total;
    }
    std::vector<float> result{float(mean(gray)[0]/255.),dark,bright,angle,confidence,clutter,0.f};
    if(path.empty())return result;
    std::lock_guard<std::mutex> lock(detectorLock);
    try {
        if(detectorPath!=path){detector.reset();detectorPath=path;failed=false;}
        if(failed)return result;
        if(!detector)detector=std::make_unique<sphere_render::SubjectDetector>(path);
        sphere_render::Frame frame;frame.image=&image;
        auto boxes=sphere_render::dedupSubjects(detector->detect(frame,0,Rect(0,0,image.cols,image.rows),true));
        result[6]=1.f;
        for(size_t i=0;i<std::min(size_t(12),boxes.size());++i){
            const auto& b=boxes[i];
            Rect area(cvFloor(b.box.x),cvFloor(b.box.y),cvCeil(b.box.width),cvCeil(b.box.height));
            area&=Rect(0,0,image.cols,image.rows);
            if(area.empty())continue;
            result.insert(result.end(),{b.box.x/image.cols,b.box.y/image.rows,
                b.box.width/image.cols,b.box.height/image.rows,float(b.kind),b.confidence,
                float(mean(gray(area))[0]/255.)});
        }
    } catch(const std::exception&) { detector.reset();failed=true; }
    return result;
}
}
extern "C" JNIEXPORT jfloatArray JNICALL
Java_ca_pwalker_ultratone_CoachNative_analyze(JNIEnv* env,jobject,jintArray pixels,jint width,jint height,jstring model) {
    if(!pixels||width<48||height<48||width>480||height>480||env->GetArrayLength(pixels)!=width*height)return nullptr;
    try {
        std::string path;
        if(model){
            const char* chars=env->GetStringUTFChars(model,nullptr);
            if(chars){path=chars;env->ReleaseStringUTFChars(model,chars);}
        }
        std::vector<jint> argb(size_t(width)*height);
        env->GetIntArrayRegion(pixels,0,width*height,argb.data());
        if(env->ExceptionCheck())return nullptr;
        Mat image(height,width,CV_8UC3);
        for(int y=0;y<height;++y) for(int x=0;x<width;++x) {
            const uint32_t c=uint32_t(argb[size_t(y)*width+x]);
            image.at<Vec3b>(y,x)=Vec3b(c&255,(c>>8)&255,(c>>16)&255);
        }
        auto result=camera_coach::analyze(image,path);
        auto arr=env->NewFloatArray(jsize(result.size()));
        if(arr)env->SetFloatArrayRegion(arr,0,jsize(result.size()),result.data());
        return arr;
    } catch(const std::exception&) {return nullptr;}
}
extern "C" JNIEXPORT void JNICALL
Java_ca_pwalker_ultratone_CoachNative_release(JNIEnv*,jobject) {
    std::lock_guard<std::mutex> lock(camera_coach::detectorLock);
    camera_coach::detector.reset();camera_coach::detectorPath.clear();camera_coach::failed=false;
}
