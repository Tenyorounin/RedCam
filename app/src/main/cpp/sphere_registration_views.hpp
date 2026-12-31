// Matching-only representations; never replace the original colour image.
#pragma once
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <vector>
namespace sphere_registration {
using namespace cv;
struct Channel {int lo=0,hi=0;double quality=0;};
inline Channel measure(const Mat& m){
    int hist[256]={};int count=0,usable=0;
    for(int y=0;y<m.rows;y+=2)for(int x=0;x<m.cols;x+=2){int v=m.at<uchar>(y,x);++hist[v];++count;usable+=v>8&&v<248;}
    int a=0,b=255,sum=0;while(a<255&&(sum+=hist[a])<count*.035)++a;
    sum=0;while(b>0&&(sum+=hist[b])<count*.035)--b;
    return {a,b,double(std::max(0,b-a))*double(usable)/std::max(1,count)};
}
inline int commonChannel(const std::vector<Mat>& a,const std::vector<Mat>& b){
    int best=-1;double q=7.;
    for(int c=0;c<3;++c){double v=std::min(measure(a[c]).quality,measure(b[c]).quality);if(v>q){q=v;best=c;}}
    return best;
}
inline Mat normalized(const Mat& m){
    auto q=measure(m);Mat out;if(q.hi-q.lo>=12)m.convertTo(out,CV_8U,235./(q.hi-q.lo),10.-235.*q.lo/(q.hi-q.lo));
    else out=m.clone();createCLAHE(2.0,Size(8,8))->apply(out,out);return out;
}
inline std::vector<Point2f> junctions(const Mat& gray,const Mat& mask){
    std::vector<Vec4f> lines;createLineSegmentDetector(LSD_REFINE_STD)->detect(gray,lines);
    auto length=[](Vec4f v){return norm(Point2f(v[2]-v[0],v[3]-v[1]));};
    std::sort(lines.begin(),lines.end(),[&](Vec4f a,Vec4f b){return length(a)>length(b);});
    if(lines.size()>80)lines.resize(80);
    std::vector<Point2f> out;
    for(size_t i=0;i<lines.size()&&out.size()<80;++i)for(size_t j=i+1;j<lines.size()&&out.size()<80;++j){
        auto a=lines[i],b=lines[j];Point2f p(a[0],a[1]),v(a[2]-a[0],a[3]-a[1]),q(b[0],b[1]),w(b[2]-b[0],b[3]-b[1]);
        double l=norm(v),k=norm(w),cross=v.cross(w);if(l<12||k<12||std::abs(cross)<.38*l*k)continue;
        double t=(q-p).cross(w)/cross,u=(q-p).cross(v)/cross;
        if(t<-5/l||t>1+5/l||u<-5/k||u>1+5/k)continue;
        auto x=p+v*float(t);int xx=cvRound(x.x),yy=cvRound(x.y);
        if(xx<10||yy<10||xx>=gray.cols-10||yy>=gray.rows-10||!mask.at<uchar>(yy,xx))continue;
        bool distinct=true;for(auto y:out)if(norm(x-y)<6){distinct=false;break;}
        if(distinct)out.push_back(x);
    }
    return out;
}
}
