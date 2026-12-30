// Failure-only Photo Sphere reconstruction. Verified camera solutions take
// precedence over measured pose; missing coverage remains genuinely black.
#pragma once
#include "sphere_recovery_policy.hpp"
namespace sphere_partial {
using namespace cv;
using cv::detail::CameraParams;
struct Camera {
    Matx33d R=Matx33d::eye();
    double focal=0,cx=.5,cy=.5;
    int priority=0; // 2: verified matches, 1: recorded attitude, 0: unavailable
};
inline bool valid(const Camera& c){
    if(!std::isfinite(c.focal)||c.focal<.2||c.focal>3.0||
       !std::isfinite(c.cx)||!std::isfinite(c.cy)||c.cx<.1||c.cx>.9||c.cy<.1||c.cy>.9)return false;
    for(double v:c.R.val)if(!std::isfinite(v))return false;
    return norm(Mat(c.R.t()*c.R-Matx33d::eye()))<.12&&determinant(Mat(c.R))>.9;
}
// Use normalized intrinsics so recovery can sample the original JPEG instead
// of upscaling the registration input. The checkpoint is geometry only.
inline void checkpoint(const std::string& path,const std::vector<CameraParams>& cameras,
                       const std::vector<int>& included,const std::vector<Mat>& images){
    if(cameras.size()!=included.size())return;
    std::ofstream f(path+".tmp");
    for(size_t j=0;j<cameras.size();++j){
        const auto& a=cameras[j];const int i=included[j];
        if(i<0||i>=int(images.size())||images[i].empty())continue;
        Camera c;c.R=ground::mat33(a.R);c.focal=a.focal/std::max(images[i].cols,images[i].rows);
        c.cx=a.ppx/images[i].cols;c.cy=a.ppy/images[i].rows;
        if(!valid(c))continue;
        f<<i<<" "<<c.focal<<" "<<c.cx<<" "<<c.cy;
        for(double v:c.R.val)f<<" "<<v;
        f<<"\n";
    }
    f.close();if(f)std::rename((path+".tmp").c_str(),path.c_str());
}
inline std::vector<Camera> load(const std::string& path,int n){
    std::vector<Camera> result(n);std::ifstream f(path);int i;
    while(f>>i){
        Camera c;f>>c.focal>>c.cx>>c.cy;
        for(double& v:c.R.val)f>>v;
        if(f&&i>=0&&i<n&&valid(c)){c.priority=2;result[i]=c;}
    }
    return result;
}
// Align the complete verified component with the measured chart by a
// proper rigid rotation, never a per-frame warp. Reject disagreeing poses
// rather than introducing a second, incompatible world coordinate system.
inline std::vector<Camera> combine(std::vector<Camera> matched,const std::vector<Camera>& measured){
    Matx33d covariance=Matx33d::zeros();int common=0;
    for(size_t i=0;i<matched.size();++i)if(matched[i].priority==2&&measured[i].priority==1){
        covariance+=measured[i].R*matched[i].R.t();++common;
    }
    const bool any=std::any_of(matched.begin(),matched.end(),[](const Camera& c){return c.priority==2;});
    if(!any)return measured;
    if(!common)return matched;
    Mat w,u,vt;SVD::compute(Mat(covariance),w,u,vt,SVD::FULL_UV);
    Mat q=u*vt;
    if(determinant(q)<0){u.col(2)*=-1;q=u*vt;}
    auto Q=ground::mat33(q);
    int agree=0;
    for(size_t i=0;i<matched.size();++i)if(matched[i].priority==2&&measured[i].priority==1){
        const auto delta=measured[i].R.t()*Q*matched[i].R;
        if((delta(0,0)+delta(1,1)+delta(2,2)-1.)*.5>=std::cos(20.*CV_PI/180.))++agree;
    }
    for(auto& c:matched)if(c.priority==2)c.R=Q*c.R;
    if(agree*2>=common)for(size_t i=0;i<matched.size();++i)if(!matched[i].priority)matched[i]=measured[i];
    return matched;
}
inline Vec3b sample(const Mat& image,float x,float y){
    const int a=int(x),b=int(y),a1=std::min(a+1,image.cols-1),b1=std::min(b+1,image.rows-1);
    const float dx=x-a,dy=y-b;Vec3b out;
    const auto p=image.at<Vec3b>(b,a),q=image.at<Vec3b>(b,a1),r=image.at<Vec3b>(b1,a),s=image.at<Vec3b>(b1,a1);
    for(int c=0;c<3;++c)out[c]=saturate_cast<uchar>((1-dy)*((1-dx)*p[c]+dx*q[c])+dy*((1-dx)*r[c]+dx*s[c]));
    return out;
}
inline void projectImage(const Mat& source,const Camera& c,Mat& canvas,Mat& scores,const sphere_render::Rays& rays){
    const double f=c.focal*std::max(source.cols,source.rows);
    const Matx33d k(f,0,c.cx*source.cols,0,f,c.cy*source.rows,0,0,1);
    sphere_render::Frame frame;frame.image=&source;
    frame.invW=1.f/std::max(1,source.cols-1);frame.invH=1.f/std::max(1,source.rows-1);
    const auto p=k*c.R.t();
    for(int j=0;j<9;++j)frame.projection.val[j]=float(p.val[j]);
    parallel_for_(Range(0,canvas.rows),[&](const Range& rows){
        for(int y=rows.start;y<rows.end;++y){
            auto* out=canvas.ptr<Vec3b>(y);auto* best=scores.ptr<uchar>(y);
            for(int x=0;x<canvas.cols;++x){
                // Score bands ensure measured frames never overwrite verified
                // coverage, and center pixels win within the same band.
                if(best[x]>=128&&c.priority==1)continue;
                float sx,sy,score;
                if(!sphere_render::project(frame,rays.ray(x,y),sx,sy,score))continue;
                const int rank=sphere_recovery_policy::rank(c.priority,score);
                if(rank>best[x]){out[x]=sample(source,sx,sy);best[x]=uchar(rank);}
            }
        }
    });
}
// Reject large connected holes as a whole (including ones touching a
// longitude seam or pole). Only isolated, well-bounded defects go to AI.
inline Mat smallHoleMask(const Mat& coverage){
    const int step=8;Mat coarse;
    resize(coverage,coarse,Size(coverage.cols/step,coverage.rows/step),0,0,INTER_AREA);
    compare(coarse,Scalar(255),coarse,CMP_LT);
    Mat labels,stats,centers;
    const int n=connectedComponentsWithStats(coarse,labels,stats,centers,8,CV_32S);
    std::vector<uchar> admitted(n,0);
    int total=0;
    // At most 0.3% in any one component, 0.6% in total; bounded context.
    for(int i=1;i<n;++i){
        int x=stats.at<int>(i,CC_STAT_LEFT),y=stats.at<int>(i,CC_STAT_TOP);
        int w=stats.at<int>(i,CC_STAT_WIDTH),h=stats.at<int>(i,CC_STAT_HEIGHT),area=stats.at<int>(i,CC_STAT_AREA);
        if(!sphere_recovery_policy::admitHole(x,y,w,h,area,coarse.cols,coarse.rows,total))continue;
        admitted[i]=255;total+=area;
    }
    for(int y=0;y<coarse.rows;++y)for(int x=0;x<coarse.cols;++x)coarse.at<uchar>(y,x)=admitted[labels.at<int>(y,x)];
    Mat mask;resize(coarse,mask,coverage.size(),0,0,INTER_NEAREST);
    mask.setTo(0,coverage);return mask;
}
inline void recover(const std::vector<std::string>& paths,int width,const std::string& output,
                    const std::string& root,const std::vector<float>& poses,bool ai,const StageReporter& report){
    const int n=int(paths.size()),height=width/2;
    if(n<1||width<2||width%2)throw std::runtime_error("Invalid recovery inputs");
    auto matched=load(root+"/recovery-cameras.txt",n);
    std::vector<Camera> measured(n);
    // Android attitude is device-to-world. Portrait image right/down/forward
    // are device +X/-Y/-Z; chart right/down/forward are world X/-Z/+Y.
    const Matx33d chart(1,0,0,0,0,-1,0,1,0),device(1,0,0,0,-1,0,0,0,-1);
    if(poses.size()==size_t(n*10))for(int i=0;i<n;++i){
        Camera c;Matx33d R;for(int j=0;j<9;++j)R.val[j]=poses[i*10+j];
        c.R=chart*R*device;c.focal=poses[i*10+9];
        if(valid(c)){c.priority=1;measured[i]=c;}
    }
    auto cameras=combine(matched,measured);
    const auto slash=output.find_last_of('/');
    const std::string scratch=slash==std::string::npos?root:output.substr(0,slash);
    panorama_resolution::MappedMat backing(scratch,height,width,CV_8UC3),scoreBacking(scratch,height,width,CV_8U);
    auto& canvas=backing.mat;auto& scores=scoreBacking.mat;
    canvas.setTo(Scalar::all(0));scores.setTo(0);
    sphere_render::Rays rays(width,height);std::vector<int> included;
    int verified=0,pose=0;bool single=false;
    for(int pr=2;pr>=1;--pr)for(int i=0;i<n;++i)if(cameras[i].priority==pr){
        report("Photo Sphere recovery: projecting source "+std::to_string(i+1)+"/"+std::to_string(n));
        Mat image;try{image=imread(paths[i],IMREAD_COLOR);}catch(const cv::Exception&){}
        if(image.empty())try{image=imread(paths[i],IMREAD_REDUCED_COLOR_2);}catch(const cv::Exception&){}
        if(image.empty())continue;
        projectImage(image,cameras[i],canvas,scores,rays);
        included.push_back(i);if(pr==2)++verified;else ++pose;
    }
    // Legacy datasets with neither reliable matches nor attitude: preserve
    // a real decodable image, not an invented orientation for every frame.
    if(included.empty())for(int i=0;i<n;++i){
        Mat image;try{image=imread(paths[i],IMREAD_COLOR);}catch(const cv::Exception&){}
        if(image.empty())try{image=imread(paths[i],IMREAD_REDUCED_COLOR_2);}catch(const cv::Exception&){}
        if(image.empty())continue;
        Camera c;c.focal=.8;c.priority=1;projectImage(image,c,canvas,scores,rays);
        included.push_back(i);single=true;break;
    }
    if(included.empty())throw std::runtime_error("No recoverable source photographs");
    Mat coverage;compare(scores,Scalar(0),coverage,CMP_GT);
    const int covered=countNonZero(coverage);
    if(!covered)throw std::runtime_error("No recoverable spherical coverage");
    report("Photo Sphere recovery: saving best available reconstruction");
    std::vector<uchar> bytes;
    if(!imencode(".jpg",canvas,bytes,{IMWRITE_JPEG_QUALITY,95}))throw std::runtime_error("Recovery JPEG encode failed");
    std::ofstream f(output,std::ios::binary);f.write(reinterpret_cast<const char*>(bytes.data()),bytes.size());f.close();
    if(!f)throw std::runtime_error("Recovery JPEG write failed");
    if(ai&&covered<width*height){
        // Never let optional AI input creation invalidate the saved JPEG.
        try{
            Mat safe=smallHoleMask(coverage);
            if(countNonZero(safe)>0){
                imwrite(root+"/ai-recovery-mask.png",safe);
                imwrite(root+"/ai-coverage-full.png",coverage);
                imwrite(root+"/ai-baseline.png",canvas,{IMWRITE_PNG_COMPRESSION,1});
            }
        }catch(const std::exception&){}
    }
    std::ofstream json(root+"/recovery.json");
    json<<"{\"included\":[";
    for(size_t i=0;i<included.size();++i){if(i)json<<",";json<<included[i];}
    json<<"],\"verifiedFrames\":"<<verified<<",\"poseFrames\":"<<pose<<",\"singleFrameFallback\":"<<(single?"true":"false")
        <<",\"missingPixels\":"<<(width*height-covered)<<",\"outputWidth\":"<<width<<",\"outputHeight\":"<<height<<"}";
}
}
