// Experimental UDIS++ integration. Only independently corroborated predictions
// enter the existing spherical regional geometry stage; no pairwise image
// warp is applied globally, and no camera/pose/coverage is changed here.
#pragma once
#include "udis_geometry.hpp"
#include <jni.h>
#include <opencv2/opencv.hpp>
#include <numeric>
namespace udis_sphere {
inline cv::Mat normalized(const cv::Mat& image){
    cv::Mat resized,result;cv::resize(image,resized,{512,512},0,0,cv::INTER_LINEAR);
    resized.convertTo(result,CV_32FC3,1./127.5,-1.);return result;
}
inline std::vector<float> planar(const cv::Mat& image){
    std::vector<cv::Mat> c;cv::split(image,c);std::vector<float> out(3*512*512);
    for(int k=0;k<3;k++)std::copy_n(c[k].ptr<float>(),512*512,out.data()+k*512*512);return out;
}
inline bool inside(udis::Point p,double margin=.04){
    return std::isfinite(p.x)&&std::isfinite(p.y)&&p.x>=-1+margin&&p.y>=-1+margin&&p.x<=1-margin&&p.y<=1-margin;
}
inline float patchAgreement(const cv::Mat& a,const cv::Mat& b,const udis::TPS& t,udis::Point p){
    double sx=0,sy=0,xx=0,yy=0,xy=0;int n=0;
    // Sample a patch using the actual TPS field, so rotation/scale are not
    // incorrectly scored as translation. Validate on original image evidence.
    for(int i=-3;i<=3;i++)for(int j=-3;j<=3;j++){
        udis::Point u{p.x+j/256.,p.y+i/256.},v=t.map(u);
        if(!inside(u)||!inside(v))return -1;
        double x=udis::sample(a.ptr<float>(),512,512,(u.x+1)*256,(u.y+1)*256);
        double y=udis::sample(b.ptr<float>(),512,512,(v.x+1)*256,(v.y+1)*256);
        sx+=x;sy+=y;xx+=x*x;yy+=y*y;xy+=x*y;n++;
    }
    double vx=xx-sx*sx/n,vy=yy-sy*sy/n;
    if(vx/n<.003||vy/n<.003)return -1;
    return float((xy-sx*sy/n)/std::sqrt(vx*vy));
}
inline std::vector<std::pair<cv::Point2f,cv::Point2f>> corroborated(
        const cv::Mat& a,const cv::Mat& b,const float* offsets,
        const std::vector<std::pair<cv::Point2f,cv::Point2f>>& measured){
    if(measured.size()<12)return {};
    auto ms=udis::meshes(offsets,offsets+8);
    udis::TPS t(ms.first,ms.second);
    std::vector<double> residual;
    for(auto& pair:measured){
        auto q=t.map({2*pair.first.x-1,2*pair.first.y-1});
        residual.push_back(std::hypot((q.x+1)*.5-pair.second.x,(q.y+1)*.5-pair.second.y));
    }
    std::sort(residual.begin(),residual.end());
    if(!std::isfinite(residual.back())||residual[residual.size()/2]>.025||residual[residual.size()*3/4]>.055)return {};
    cv::Mat ga,gb;cv::cvtColor(a,ga,cv::COLOR_BGR2GRAY);cv::cvtColor(b,gb,cv::COLOR_BGR2GRAY);
    std::vector<std::pair<cv::Point2f,cv::Point2f>> result;
    for(int y=1;y<20;y++)for(int x=1;x<20;x++){
        cv::Point2f p(x/20.f,y/20.f);double nearest=1.;
        for(auto& e:measured)nearest=std::min(nearest,cv::norm(p-e.first));
        if(nearest<.025||nearest>.10)continue;
        udis::Point u{2*p.x-1,2*p.y-1},v=t.map(u);
        if(!inside(v))continue;
        auto vx=t.map({u.x+.005,u.y}),vy=t.map({u.x,u.y+.005});
        double j=((vx.x-v.x)*(vy.y-v.y)-(vx.y-v.y)*(vy.x-v.x))/.000025;
        if(!std::isfinite(j)||j<.2||j>5.)continue;
        if(patchAgreement(ga,gb,t,u)<.88)continue;
        result.emplace_back(p,cv::Point2f(float((v.x+1)*.5),float((v.y+1)*.5)));
    }
    if(result.size()<8)return {};
    if(result.size()>32){std::vector<std::pair<cv::Point2f,cv::Point2f>> out;for(size_t i=0;i<32;i++)out.push_back(result[i*result.size()/32]);return out;}
    return result;
}
inline std::vector<float> predict(JNIEnv* env,jobject callback,jmethodID method,const cv::Mat& a,const cv::Mat& b){
    auto x=planar(a),y=planar(b);jfloatArray ja=env->NewFloatArray(jsize(x.size())),jb=env->NewFloatArray(jsize(y.size()));
    if(!ja||!jb){if(ja)env->DeleteLocalRef(ja);if(jb)env->DeleteLocalRef(jb);if(env->ExceptionCheck())env->ExceptionClear();return {};}
    env->SetFloatArrayRegion(ja,0,jsize(x.size()),x.data());env->SetFloatArrayRegion(jb,0,jsize(y.size()),y.data());
    auto jr=(jfloatArray)env->CallObjectMethod(callback,method,ja,jb);
    env->DeleteLocalRef(ja);env->DeleteLocalRef(jb);
    if(env->ExceptionCheck()){env->ExceptionClear();return {};}
    std::vector<float> out;
    if(jr){if(env->GetArrayLength(jr)==346){out.resize(346);env->GetFloatArrayRegion(jr,0,346,out.data());}env->DeleteLocalRef(jr);}
    if(std::any_of(out.begin(),out.end(),[](float f){return !std::isfinite(f);}))out.clear();
    return out;
}
} // namespace udis_sphere
