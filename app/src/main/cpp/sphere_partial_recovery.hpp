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
}
#include "sphere_recovery_geometry.hpp"
namespace sphere_partial {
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
inline std::vector<Camera> combine(std::vector<Camera> matched,const std::vector<Camera>& measured,
                                   bool* upright=nullptr){
    if(upright)*upright=false;
    std::vector<Matx33d> gauges;
    for(size_t i=0;i<matched.size();++i)if(matched[i].priority==2&&measured[i].priority==1)
        gauges.push_back(measured[i].R*matched[i].R.t());
    const bool any=std::any_of(matched.begin(),matched.end(),[](const Camera& c){return c.priority==2;});
    if(!any){if(upright)*upright=true;return measured;}
    if(gauges.empty())return matched;
    // Robust single rotation. A bad attitude cannot tilt the entire solved core.
    auto distance=[](const Matx33d& a,const Matx33d& b){
        auto d=a.t()*b;return std::acos(std::clamp((d(0,0)+d(1,1)+d(2,2)-1.)*.5,-1.,1.))*180./CV_PI;
    };
    int best=0;Matx33d sum=Matx33d::zeros();
    for(auto& q:gauges){
        int count=0;Matx33d trial=Matx33d::zeros();
        for(auto& r:gauges)if(distance(q,r)<=12.){++count;trial+=r;}
        if(count>best){best=count;sum=trial;}
    }
    if(!best)return matched;
    auto Q=properRotation(sum);
    // Even a single recorded attitude provides an orientation for the core,
    // but only corroborated alignment licenses inserting additional frames.
    if(best*3<int(gauges.size())*2)return matched;
    for(auto& c:matched)if(c.priority==2)c.R=Q*c.R;
    if(upright)*upright=true;
    if(best<2)return matched;
    std::vector<double> scales;
    for(size_t i=0;i<matched.size();++i)if(matched[i].priority==2&&measured[i].priority==1&&
        distance(matched[i].R,measured[i].R)<=15.)scales.push_back(matched[i].focal/measured[i].focal);
    double scale=1.;
    if(scales.size()>=2){std::sort(scales.begin(),scales.end());double med=scales[scales.size()/2];
        if(med>=.7&&med<=1.4&&scales.back()-scales.front()<.12)scale=med;}
    for(size_t i=0;i<matched.size();++i)if(!matched[i].priority&&measured[i].priority){
        matched[i]=measured[i];matched[i].focal*=scale;
        if(!valid(matched[i]))matched[i]=Camera{};
    }
    return matched;
}
inline Vec3b sample(const Mat& image,float x,float y){
    const int a=int(x),b=int(y),a1=std::min(a+1,image.cols-1),b1=std::min(b+1,image.rows-1);
    const float dx=x-a,dy=y-b;Vec3b out;
    const auto p=image.at<Vec3b>(b,a),q=image.at<Vec3b>(b,a1),r=image.at<Vec3b>(b1,a),s=image.at<Vec3b>(b1,a1);
    for(int c=0;c<3;++c)out[c]=saturate_cast<uchar>((1-dy)*((1-dx)*p[c]+dx*q[c])+dy*((1-dx)*r[c]+dx*s[c]));
    return out;
}
}
// Include after Camera and the geometry helpers are defined.
#include "sphere_recovery_photometric.hpp"
#include "sphere_recovery_scene.hpp"
namespace sphere_partial {
inline void projectImage(const Mat& source,const Camera& c,Mat& canvas,Mat& scores,const sphere_render::Rays& rays,
                         const Photometric* photo=nullptr,int sourceIndex=-1,int target=-1,const Mat& mesh=Mat()){
    auto frame=recoveryFrame(source,c,target);frame.recoveryMesh=mesh;
    parallel_for_(Range(0,canvas.rows),[&](const Range& rows){
        for(int y=rows.start;y<rows.end;++y){
            auto* out=canvas.ptr<Vec3b>(y);auto* best=scores.ptr<uchar>(y);
            for(int x=0;x<canvas.cols;++x){
                if(best[x]==255)continue;
                bool chosen=false;
                if(photo&&!photo->seams.labels.empty()){
                    const Mat& labels=photo->seams.labels;
                    chosen=labels.at<short>(y*labels.rows/canvas.rows,x*labels.cols/canvas.cols)==sourceIndex;
                }
                if(!chosen&&best[x]>=128&&c.priority==1)continue;
                float sx,sy,score;const auto ray=rays.ray(x,y);
                if(!sphere_render::project(frame,ray,sx,sy,score))continue;
                const int rank=sphere_recovery_policy::rank(c.priority,score);
                if(chosen||rank>best[x]){
                    auto raw=sample(source,sx,sy);
                    if(photo){
                        auto v=featherColor(photo,sourceIndex,sx,sy,source,ray,x,y,canvas.cols,canvas.rows,raw);
                        out[x]=Vec3b(saturate_cast<uchar>(v[0]),saturate_cast<uchar>(v[1]),saturate_cast<uchar>(v[2]));
                    }else out[x]=raw;
                    best[x]=chosen?uchar(255):uchar(rank);
                }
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
    auto poseRefined=load(root+"/recovery-cameras.txt.pose",n);
    std::vector<Camera> measured(n);
    for(int i=0;i<n;++i)measured[i]=measuredCamera(poses,i);
    int refined=0;
    for(int i=0;i<n;++i)if(poseRefined[i].priority==2&&measured[i].priority==1)++refined;
    const int matchedCount=int(std::count_if(matched.begin(),matched.end(),[](const Camera& c){return c.priority==2;}));
    auto cameras=combine(matched,measured);
    // Never replace a verified component merely because more sensor-guided
    // cameras exist. The constrained chart is useful when no core survived.
    if(matchedCount==0&&refined){
        for(int i=0;i<n;++i)if(poseRefined[i].priority==2&&measured[i].priority==1)cameras[i]=poseRefined[i];
    }else refined=0;
    // Preserve the baseline camera solution. Additional corrections are
    // independent, bounded, and optional if recovery resources are limited.
    SceneStats scene;std::vector<Mat> meshes(n);
    try{
        std::vector<Mat> thumbs(n);
        for(int i=0;i<n;++i)if(cameras[i].priority){
            auto img=imread(paths[i],IMREAD_REDUCED_COLOR_4);if(img.empty())continue;
            double scale=std::min(1.,640./std::max(img.cols,img.rows));
            if(scale<1.)resize(img,thumbs[i],Size(),scale,scale,INTER_AREA);else thumbs[i]=img;
        }
        auto pairs=loadLocalMatches(root+"/recovery-cameras.txt.tracks",n);
        writeRecoveryCameras(root+"/recovery-cameras.txt.measured",measured);
        auto refinedCameras=cameras;
        // The complete successful native renderer and independently solved
        // component cameras are untouched. This repairs only the failed
        // component's contradictory measured-pose middle-ring geometry.
        if(matchedCount==0&&refined>0){
            report("Photo Sphere recovery: checking shared focal scale and middle-ring alignment");
            refineRing(paths,thumbs,measured,refinedCameras,pairs,scene);
            if(ringActive(scene))report("Photo Sphere recovery: coherent middle ring verified");
        }
        else if(matchedCount>0){
            // A solved component is not an exemption from evaluating ring
            // geometry. Keep its existing correspondences as a strict guard.
            report("Photo Sphere recovery: checking shared ring against verified component");
            auto candidate=refinedCameras;
            refineRing(paths,thumbs,measured,candidate,pairs,scene,true);
            if(ringActive(scene)){
                bool safe=true;
                for(const auto& p:pairs)if(p.points.size()>=16&&matched[p.a].priority==2&&matched[p.b].priority==2){
                    auto a=ringView(refinedCameras[p.a],thumbs[p.a]),b=ringView(refinedCameras[p.b],thumbs[p.b]);
                    auto c=ringView(candidate[p.a],thumbs[p.a]),d=ringView(candidate[p.b],thumbs[p.b]);
                    std::vector<double> before,after;
                    for(size_t k=0;k<p.points.size();++k)if(k%4==1){
                        auto t=p.points[k];before.push_back(sphere_ring::angle(a.R*sphere_ring::ray(a,t.first,1.),b.R*sphere_ring::ray(b,t.second,1.)));
                        after.push_back(sphere_ring::angle(c.R*sphere_ring::ray(c,t.first,1.),d.R*sphere_ring::ray(d,t.second,1.)));
                    }
                    if(sphere_ring::quantile(after,.5)>sphere_ring::quantile(before,.5)+.12||
                       sphere_ring::quantile(after,.8)>sphere_ring::quantile(before,.8)+.22){safe=false;break;}
                }
                if(safe)refinedCameras.swap(candidate);else{scene.ring.accepted=false;scene.closure.accepted=false;}
            }
        }
        report("Photo Sphere recovery: matching natural skyline contours");
        if(scene.ring.accepted){
            // Try the common scale on still-unregistered same-lens upper
            // views, but publish only independently corroborated contours.
            auto scaled=refinedCameras;SceneStats extra;
            for(int i=19;i<=26;++i)if(scaled[i].priority==1&&measured[i].priority&&
                std::abs(measured[i].focal/measured[9].focal-1.)<.035)scaled[i].focal=measured[i].focal*scene.ring.scale;
            refineSkylines(thumbs,scaled,extra);
            auto trial=refinedCameras;
            for(int i=19;i<=26;++i)if(trial[i].priority==1&&scaled[i].priority==2)trial[i]=scaled[i];
            if(newCoverageHoles(thumbs,refinedCameras,trial)<=12){
                refinedCameras.swap(trial);scene.skyFrames+=extra.skyFrames;scene.skyLinks+=extra.skyLinks;
            }
            scene.skyTests+=extra.skyTests;
        }
        refineSkylines(thumbs,refinedCameras,scene);
        // On a coherent ring, independently rotating the middle cameras
        // would reopen the newly closed seams. Apply horizon refinement
        // only to the old path; global gravity was retained in the solve.
        if(!ringActive(scene))refineWater(thumbs,refinedCameras,scene);
        cameras=std::move(refinedCameras);
        writeRecoveryCameras(root+"/recovery-cameras.txt.final",cameras);
        report("Photo Sphere recovery: aligning local ground and vegetation texture");
        meshes=localMeshes(thumbs,cameras,pairs,scene);
    }catch(const std::exception&){report("Photo Sphere recovery: optional scene refinement unavailable; retaining working geometry");}
    Photometric photo;bool photometric=false;
    try {
        std::vector<sphere_render::AlignmentLink> photoLinks;
        for(auto& p:loadLocalMatches(root+"/recovery-cameras.txt.tracks",n))photoLinks.push_back({p.a,p.b,std::move(p.points)});
        photo=preparePhotometric(paths,cameras,meshes,report,photoLinks);
        photometric=!photo.target.empty();
        if(photometric)report("Photo Sphere recovery: feathering exposure and sky transitions");
    }catch(const std::exception&){report("Photo Sphere recovery: exposure matching unavailable; preserving source pixels");}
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
        projectImage(image,cameras[i],canvas,scores,rays,photometric?&photo:nullptr,i,recoveryTarget(paths,i),meshes[i]);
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
        <<",\"poseRefinedFrames\":"<<refined<<",\"photometricApplied\":"<<(photometric?"true":"false")<<",\"finalColour\":"<<photo.diagnostics
        <<",\"featheredCells\":"<<photo.feathered<<",\"skyFeatherCells\":"<<photo.skyCells
        <<",\"missingPixels\":"<<(width*height-covered)<<",\"outputWidth\":"<<width<<",\"outputHeight\":"<<height;
    json<<",\"sceneRecovery\":{\"skylineProfiles\":"<<scene.profiles<<",\"skylineTests\":"<<scene.skyTests
        <<",\"skylineLinks\":"<<scene.skyLinks<<",\"skylineFrames\":"<<scene.skyFrames
        <<",\"waterRefinedFrames\":"<<scene.waterFinalFrames
        <<",\"localMeshFrames\":"<<scene.meshFrames<<",\"localMeshLinks\":"<<scene.localLinks
        <<",\"localMeshTracks\":"<<scene.meshTracks<<",\"localMeshHoldout\":"<<scene.meshHeld
        <<",\"localTrackAttempts\":"<<scene.localAttempts
        <<",\"localMeshMedianBefore\":"<<(scene.meshFrames?scene.meshBefore/scene.meshFrames:0)
        <<",\"localMeshMedianAfter\":"<<(scene.meshFrames?scene.meshAfter/scene.meshFrames:0)
        <<",\"seamGraphCuts\":"<<photo.seams.graphCuts
        <<",\"seamChangedCells\":"<<photo.seams.changed<<",\"seamCostBefore\":"<<photo.seams.before
        <<",\"seamCostAfter\":"<<photo.seams.after<<"}";
    json<<",\"ringCalibration\":{\"accepted\":"<<(scene.ring.accepted?"true":"false")
        <<",\"sharedFocalScale\":"<<scene.ring.scale<<",\"links\":"<<scene.ring.links<<",\"holdout\":"<<scene.ring.holdout
        <<",\"conflictingLinks\":"<<scene.ring.badLinks<<",\"meanBeforeDeg\":"<<scene.ring.before
        <<",\"meanAfterDeg\":"<<scene.ring.after<<",\"worstBeforeDeg\":"<<scene.ring.worstBefore
        <<",\"worstAfterDeg\":"<<scene.ring.worstAfter<<",\"meanAttitudeChangeDeg\":"<<scene.ring.prior
        <<",\"maxAttitudeChangeDeg\":"<<scene.ring.priorMax<<",\"focalPriorImprovedLinks\":"<<scene.ring.improvedPriors
        <<",\"upperFrames\":"<<scene.ringUpper<<",\"newCoverageHoles\":"<<scene.ringCoverageNewHoles
        <<",\"coverageRejected\":"<<(scene.ringCoverageRejected?"true":"false")<<",\"edgeBeforeDeg\":[";
    for(size_t j=0;j<scene.ring.edgeBefore.size();++j){if(j)json<<",";json<<scene.ring.edgeBefore[j];}
    json<<"],\"edgeAfterDeg\":[";
    for(size_t j=0;j<scene.ring.edgeAfter.size();++j){if(j)json<<",";json<<scene.ring.edgeAfter[j];}
    json<<"]}";
    json<<",\"ringClosure\":"<<closureDiagnostics(scene);
    std::ifstream geometry(root+"/recovery-cameras.txt.geometry.json");
    if(geometry){std::ostringstream data;data<<geometry.rdbuf();if(!data.str().empty())json<<",\"visualRecovery\":"<<data.str();}
    std::ifstream progressive(root+"/recovery-cameras.txt.progressive.json");
    if(progressive){std::ostringstream data;data<<progressive.rdbuf();if(!data.str().empty())json<<",\"progressiveRecovery\":"<<data.str();}
    json<<"}";
}
}
