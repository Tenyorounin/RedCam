// Recovery-only pose-rectified channel-wise RootSIFT. This is independent
// of the normal matching graph and never modifies verified camera geometry.
#pragma once
#include "sphere_coherent_fit.hpp"
#include <opencv2/features2d.hpp>
#include <opencv2/calib3d.hpp>
namespace sphere_coherent {
using namespace cv;
inline Mat normalizedChannel(const Mat& image,int c){
    Mat g;extractChannel(image,g,c);
    int hist[256]={0};for(int y=0;y<g.rows;++y){auto p=g.ptr<uchar>(y);for(int x=0;x<g.cols;++x)++hist[p[x]];}
    int n=int(g.total()),sum=0,lo=0,hi=255;
    for(int i=0;i<256;++i){sum+=hist[i];if(sum>=.035*n){lo=i;break;}}
    sum=0;for(int i=255;i>=0;--i){sum+=hist[i];if(sum>=.035*n){hi=i;break;}}
    float scale=235.f/std::max(12,hi-lo);g.convertTo(g,CV_8U,scale,10-lo*scale);
    Mat out;createCLAHE(2.,Size(8,8))->apply(g,out);return out;
}
inline void rootDescriptors(Mat& d){
    if(d.empty())return;for(int i=0;i<d.rows;++i){auto p=d.ptr<float>(i);float sum=0;for(int c=0;c<d.cols;++c)sum+=std::max(0.f,p[c]);
        float inv=1.f/std::max(sum,1e-8f);for(int c=0;c<d.cols;++c)p[c]=std::sqrt(std::max(0.f,p[c])*inv);}
}
inline std::vector<Observation> rectifyTracks(const Mat& candidate,const Mat& anchor,const Matx33f& P,const Matx33f& Q){
    if(candidate.empty()||anchor.empty())return {};
    const int w=candidate.cols,h=candidate.rows;
    Point2f shift(.35f*w,.55f*h);
    const Matx33f T(1,0,shift.x,0,1,shift.y,0,0,1);
    if(std::abs(determinant(Mat(Q)))<1e-8)return {};
    auto H=T*P*Q.inv();Size chart(cvRound(w*1.7),cvRound(h*1.3));
    Mat valid,white(anchor.size(),CV_8U,Scalar(255));warpPerspective(white,valid,H,chart);
    erode(valid,valid,getStructuringElement(MORPH_RECT,Size(11,11)));
    if(countNonZero(valid)<.02*w*h)return {};
    auto sift=SIFT::create(6000,3,.004,10.,1.4);
    std::vector<Point2f> actual,nominal;
    for(int c:{1,2,0}){
        Mat a=normalizedChannel(candidate,c),b=normalizedChannel(anchor,c);
        warpPerspective(b,b,H,chart);
        std::vector<KeyPoint> ka,kb;Mat da,db;
        sift->detectAndCompute(a,noArray(),ka,da);sift->detectAndCompute(b,valid,kb,db);
        if(da.rows<2||db.rows<2)continue;rootDescriptors(da);rootDescriptors(db);
        // Pose is a search-radius guide, never the accepted alignment.
        Mat gate(da.rows,db.rows,CV_8U);float maxD=.43f*h*.43f*h;
        for(int i=0;i<gate.rows;++i){auto p=gate.ptr<uchar>(i);for(int j=0;j<gate.cols;++j){auto d=ka[i].pt-kb[j].pt+shift;p[j]=d.dot(d)<maxD?1:0;}}
        BFMatcher matcher(NORM_L2);std::vector<std::vector<DMatch>> ab,ba;
        matcher.knnMatch(da,db,ab,2,gate);Mat reverse;transpose(gate,reverse);gate.release();matcher.knnMatch(db,da,ba,2,reverse);reverse.release();
        for(int i=0;i<int(ab.size());++i){
            const auto& m=ab[i];if(m.size()<2||m[0].distance>.84f*m[1].distance)continue;
            int j=m[0].trainIdx;const auto& back=ba[j];if(back.size()<2||back[0].trainIdx!=i||back[0].distance>.84f*back[1].distance)continue;
            Point2f p=ka[i].pt,q=kb[j].pt-shift;bool duplicate=false;
            for(size_t k=0;k<actual.size();++k)if(norm(p-actual[k])<4||norm(q-nominal[k])<4){duplicate=true;break;}
            if(!duplicate){actual.push_back(p);nominal.push_back(q);}
        }
    }
    if(actual.size()<15)return {};
    Mat inliers,fit=estimateAffinePartial2D(nominal,actual,inliers,RANSAC,h*.007,6000,.999,30);
    if(fit.empty()||countNonZero(inliers)<15)return {};
    std::vector<Observation> out;
    for(int k=0;k<int(actual.size());++k)if(inliers.at<uchar>(k)){
        Point2f q(nominal[k].x/(w-1),nominal[k].y/(h-1)),p(actual[k].x/(w-1),actual[k].y/(h-1));
        out.push_back({q,p,q});
    }
    // Each anchor's fit must be reliable on independently held-out tracks.
    auto check=sphere_region::groups(out,true);
    if(check.empty())return {};
    std::vector<Observation> confirmed;
    for(auto o:out)for(auto& r:check)if(norm(r.model.map(o.at)-o.actual)<.015f){confirmed.push_back(o);break;}
    return confirmed;
}
}
