// Register rectilinear photographs against known equirectangular pixels.
// This module is intentionally independent from capture/stitch processing.
#pragma once
#include "sphere_repair_math.hpp"
#include <atomic>
namespace sphere_repair {
using namespace cv;
constexpr int chartSize=896,registrationSize=1200;
constexpr double chartFocal=chartSize*.5/1.110612514829193; // 96-degree horizontal field
struct Chart {
    Matx33d R;
    std::vector<KeyPoint> keys;
    Mat descriptors;
    Ptr<FlannBasedMatcher> matcher;
};
struct Pair {Point2f source;Vec3d world;};
struct Fit {
    Matx33d R=Matx33d::eye();
    double focal=0,score=0,median=1;
    int inliers=0;
    bool valid=false;
};
inline Vec3d unit(Vec3d v){const double n=norm(v);return n>0?v/n:Vec3d(0,0,1);}
inline Matx33d basis(double yaw,double pitch){
    const Vec3d r(std::cos(yaw),0,-std::sin(yaw));
    const Vec3d f(std::sin(yaw)*std::cos(pitch),-std::sin(pitch),std::cos(yaw)*std::cos(pitch));
    const Vec3d d=f.cross(r);
    return Matx33d(r[0],d[0],f[0],r[1],d[1],f[1],r[2],d[2],f[2]);
}
inline Matx33d rotationFor(const std::vector<Pair>& pairs,const std::vector<int>& indices,
                           double f,double cx,double cy){
    Matx33d cov=Matx33d::zeros();
    for(int i:indices){
        const auto& p=pairs[i];auto c=unit(Vec3d((p.source.x-cx)/f,(p.source.y-cy)/f,1));
        for(int a=0;a<3;++a)for(int b=0;b<3;++b)cov(a,b)+=p.world[a]*c[b];
    }
    Mat w,u,vt;SVD::compute(Mat(cov),w,u,vt,SVD::FULL_UV);
    Mat r=u*vt;if(determinant(r)<0){u.col(2)*=-1;r=u*vt;}
    return ground::mat33(r);
}
inline double angleError(const Pair& p,const Matx33d& R,double f,double cx,double cy){
    auto c=unit(Vec3d((p.source.x-cx)/f,(p.source.y-cy)/f,1));
    return std::acos(std::clamp(p.world.dot(R*c),-1.,1.));
}
inline Fit fitRays(const std::vector<Pair>& pairs,const Size& size){
    Fit best;if(pairs.size()<18)return best;
    const double cx=size.width*.5,cy=size.height*.5,side=std::max(size.width,size.height);
    std::vector<int> all(pairs.size());for(size_t i=0;i<all.size();++i)all[i]=int(i);
    double bestLoss=1,bestF=.7*side;
    auto search=[&](double low,double high,int steps){
        for(int k=0;k<=steps;++k){
            double f=std::exp(std::log(low)+(std::log(high)-std::log(low))*k/steps);
            auto R=rotationFor(pairs,all,f,cx,cy);
            double loss=0;
            for(auto& p:pairs){double e=angleError(p,R,f,cx,cy);loss+=std::min(e*e,.0009);}
            loss/=pairs.size();
            if(loss<bestLoss){bestLoss=loss;bestF=f;}
        }
    };
    search(.28*side,2.6*side,24);search(std::max(.28*side,bestF*.85),std::min(2.6*side,bestF*1.18),16);
    auto R=rotationFor(pairs,all,bestF,cx,cy);
    std::vector<int> inliers;
    for(size_t i=0;i<pairs.size();++i)if(angleError(pairs[i],R,bestF,cx,cy)<=.015)inliers.push_back(int(i));
    if(inliers.size()<18)return best;
    // Refit on consensus rays, then verify spatially distributed agreement.
    R=rotationFor(pairs,inliers,bestF,cx,cy);
    std::vector<double> residuals;std::vector<Point2f> pixels;
    for(auto& p:pairs){double e=angleError(p,R,bestF,cx,cy);if(e<=.015){pixels.push_back(p.source);residuals.push_back(e);}}
    if(pixels.size()<18)return best;
    std::sort(residuals.begin(),residuals.end());
    const double median=residuals[residuals.size()/2];
    std::vector<Point2f> hull;convexHull(pixels,hull);
    const Rect bounds=boundingRect(pixels);
    const double hullFraction=contourArea(hull)/size.area();
    if(!sphere_repair_math::reliable(int(pixels.size()),int(pairs.size()),hullFraction,
           double(bounds.width)/size.width,double(bounds.height)/size.height,median))return best;
    best.R=R;best.focal=bestF;best.median=median;best.inliers=int(pixels.size());best.valid=true;
    best.score=best.inliers*(.5+std::min(.5,4*hullFraction))/(1+median*70);
    return best;
}
inline std::vector<Chart> buildCharts(const Mat& sphere,const Mat& valid,const StageReporter& report){
    auto sift=SIFT::create(2000);
    std::vector<Chart> charts;
    std::vector<std::pair<double,double>> angles;
    for(int p:{-45,0,45})for(int yaw=0;yaw<360;yaw+=45)angles.emplace_back(yaw*CV_PI/180.,p*CV_PI/180.);
    angles.emplace_back(0,-CV_PI/2);angles.emplace_back(0,CV_PI/2);
    const double center=chartSize*.5;
    for(size_t i=0;i<angles.size();++i){
        if(i%5==0)report("Photo Sphere repair: indexing existing sphere "+std::to_string(i+1)+"/"+std::to_string(angles.size()));
        Chart c;c.R=basis(angles[i].first,angles[i].second);
        Mat mx(chartSize,chartSize,CV_32F),my(chartSize,chartSize,CV_32F);
        parallel_for_(Range(0,chartSize),[&](const Range& rr){
            for(int y=rr.start;y<rr.end;++y)for(int x=0;x<chartSize;++x){
                auto v=c.R*Vec3d((x-center)/chartFocal,(y-center)/chartFocal,1.);
                auto p=sphere_repair_math::pixel({v[0],v[1],v[2]},sphere.cols,sphere.rows);
                mx.at<float>(y,x)=float(p.x);my.at<float>(y,x)=float(p.y);
            }
        });
        Mat mask;remap(valid,mask,mx,my,INTER_NEAREST,BORDER_WRAP);
        if(countNonZero(mask)<mask.total()*.10)continue;
        erode(mask,mask,getStructuringElement(MORPH_ELLIPSE,Size(11,11)));
        Mat view,gray;remap(sphere,view,mx,my,INTER_LINEAR,BORDER_WRAP);cvtColor(view,gray,COLOR_BGR2GRAY);
        sift->detectAndCompute(gray,mask,c.keys,c.descriptors);
        if(c.descriptors.rows<18)continue;
        c.matcher=makePtr<FlannBasedMatcher>();
        c.matcher->add(std::vector<Mat>{c.descriptors});c.matcher->train();
        charts.push_back(std::move(c));
    }
    return charts;
}
inline Fit registerPhoto(const Mat& input,const std::vector<Chart>& charts){
    auto sift=SIFT::create(2600);Mat gray;std::vector<KeyPoint> keys;Mat desc;
    cvtColor(input,gray,COLOR_BGR2GRAY);sift->detectAndCompute(gray,noArray(),keys,desc);
    if(desc.rows<18)return {};
    std::vector<Fit> fits;
    for(auto& c:charts){
        try{
            std::vector<std::vector<DMatch>> nearest;
            c.matcher->knnMatch(desc,nearest,2);
            std::vector<DMatch> candidates;
            for(auto& m:nearest)if(m.size()==2&&m[0].distance<.75f*m[1].distance)candidates.push_back(m[0]);
            if(candidates.size()<18)continue;
            std::sort(candidates.begin(),candidates.end(),[](const DMatch& a,const DMatch& b){return a.distance<b.distance;});
            std::vector<uchar> seen(c.keys.size(),0);std::vector<Point2f> a,b;
            for(auto& m:candidates){
                if(seen[m.trainIdx])continue;seen[m.trainIdx]=1;
                a.push_back(keys[m.queryIdx].pt);b.push_back(c.keys[m.trainIdx].pt);
            }
            if(a.size()<18)continue;
            Mat inliers;auto H=findHomography(a,b,RANSAC,4.,inliers,2000,.995);
            if(H.empty()||!checkRange(H)||countNonZero(inliers)<18||countNonZero(inliers)<.35*a.size())continue;
            std::vector<Pair> pairs;const double center=chartSize*.5;
            for(size_t j=0;j<a.size();++j)if(inliers.at<uchar>(int(j))){
                auto ray=unit(c.R*Vec3d((b[j].x-center)/chartFocal,(b[j].y-center)/chartFocal,1));
                pairs.push_back({a[j],ray});
            }
            auto f=fitRays(pairs,input.size());if(f.valid)fits.push_back(f);
        }catch(const cv::Exception&){/* A weak chart must not prevent testing the others. */}
    }
    if(fits.empty())return {};
    std::sort(fits.begin(),fits.end(),[](const Fit& a,const Fit& b){return a.score>b.score;});
    const auto& best=fits.front();const auto forward=best.R*Vec3d(0,0,1);
    for(size_t i=1;i<fits.size();++i)
        if(sphere_repair_math::ambiguous(best.score,fits[i].score,forward.dot(fits[i].R*Vec3d(0,0,1))))return {};
    return best;
}
// Only large essentially-black, textureless components qualify automatically.
// This is conservative for JPEG ringing; dark photographic texture stays intact.
inline void detectHoles(Mat& canvas,Mat& known){
    Mat black,small,labels,stats,centers;
    inRange(canvas,Scalar(0,0,0),Scalar(8,8,8),black);
    resize(black,small,Size(canvas.cols/8,canvas.rows/8),0,0,INTER_AREA);
    compare(small,Scalar(249),small,CMP_GE);
    int count=connectedComponentsWithStats(small,labels,stats,centers,8,CV_32S);
    std::vector<uchar> keep(count,0);
    for(int i=1;i<count;++i)if(stats.at<int>(i,CC_STAT_AREA)>=std::max(8.,small.total()*.00005))keep[i]=255;
    for(int y=0;y<small.rows;++y)for(int x=0;x<small.cols;++x)small.at<uchar>(y,x)=keep[labels.at<int>(y,x)];
    dilate(small,small,getStructuringElement(MORPH_RECT,Size(3,3)));
    Mat selected;resize(small,selected,canvas.size(),0,0,INTER_NEAREST);bitwise_and(selected,black,selected);
    known.setTo(0,selected);
    // Do not alter near-black source pixels until an actual photo repairs them.
}
inline bool projection(const Matx33d& P,const Mat& source,const Vec3f& ray,float& x,float& y,float& score){
    const auto v=P*Vec3d(ray[0],ray[1],ray[2]);
    if(v[2]<=1e-7||v[0]<0||v[1]<0||v[0]>(source.cols-1)*v[2]||v[1]>(source.rows-1)*v[2])return false;
    x=float(v[0]/v[2]);y=float(v[1]/v[2]);
    score=std::min({x/source.cols,1.f-x/source.cols,y/source.rows,1.f-y/source.rows});
    return true;
}
inline Vec3f gains(const Mat& sphere,const Mat& target,const Mat& known,const Mat& source,
                   const Matx33d& P,const sphere_render::Rays& rays){
    std::vector<float> c[3];
    const int step=std::max(4,sphere.cols/1024);
    for(int y=step/2;y<sphere.rows;y+=step)for(int x=step/2;x<sphere.cols;x+=step){
        if(target.at<uchar>(y,x)||!known.at<uchar>(y,x))continue;
        float sx,sy,score;if(!projection(P,source,rays.ray(x,y),sx,sy,score)||score<.015f)continue;
        auto a=sphere.at<Vec3b>(y,x);auto b=sphere_partial::sample(source,sx,sy);
        for(int k=0;k<3;++k)if(a[k]>24&&b[k]>24&&a[k]<244&&b[k]<244)c[k].push_back(float(a[k])/b[k]);
    }
    Vec3f g(1,1,1);
    for(int k=0;k<3;++k)if(c[k].size()>=30){
        auto mid=c[k].begin()+c[k].size()/2;std::nth_element(c[k].begin(),mid,c[k].end());
        g[k]=std::clamp(*mid,.65f,1.55f);
    }
    return g;
}
inline int fillPhoto(Mat& canvas,Mat& known,const Mat& target,const Mat& originalKnown,Mat& scores,
                     const Mat& source,const Fit& fit,Size regSize,const sphere_render::Rays& rays,
                     const std::vector<Vec3d>& marks){
    // Registration scale is only used for feature finding. Sample original pixels.
    const double f=fit.focal*std::max(source.cols,source.rows)/std::max(regSize.width,regSize.height);
    const Matx33d K(f,0,source.cols*.5,0,f,source.rows*.5,0,0,1),P=K*fit.R.t();
    const auto gain=gains(canvas,target,known,source,P,rays);std::atomic<int> changed{0};
    const double radius=18*CV_PI/180.;
    parallel_for_(Range(0,canvas.rows),[&](const Range& rr){
        int local=0;
        for(int y=rr.start;y<rr.end;++y){
            auto* dst=canvas.ptr<Vec3b>(y);auto* selected=target.ptr<uchar>(y);auto* cov=known.ptr<uchar>(y);
            const auto* original=originalKnown.ptr<uchar>(y);auto* best=scores.ptr<uchar>(y);
            for(int x=0;x<canvas.cols;++x){
                if(!selected[x])continue;
                auto ray=rays.ray(x,y);
                float sx,sy,score;if(!projection(P,source,ray,sx,sy,score))continue;
                // Skip the outermost pixels of a new image, where registration
                // errors and lens distortion are typically greatest.
                if(score<.004f)continue;
                int rank=1+int(std::clamp(score,0.f,.5f)*500.f);
                if(rank<=best[x])continue;
                auto color=sphere_partial::sample(source,sx,sy);
                // Blend competing recovered photographs only inside the repair.
                // Never feather a real source into the original black gap.
                float alpha=best[x]?std::clamp((rank-best[x])/24.f,.25f,1.f):1.f;
                if(original[x]){
                    // Explicit user-marked replacements taper inside the circle;
                    // no unrelated original pixel is ever changed.
                    double nearest=CV_PI;
                    for(auto m:marks)nearest=std::min(nearest,std::acos(std::clamp(m.dot(Vec3d(ray[0],ray[1],ray[2])),-1.,1.)));
                    alpha*=sphere_repair_math::feather(nearest,radius);
                    if(alpha<=0)continue;
                    if(best[x]&&sphere_repair_math::feather(nearest,radius)<.999f)continue; // no repeated feathering
                }
                for(int c=0;c<3;++c)dst[x][c]=saturate_cast<uchar>(alpha*color[c]*gain[c]+(1-alpha)*dst[x][c]);
                best[x]=uchar(rank);cov[x]=255;++local;
            }
        }
        changed.fetch_add(local,std::memory_order_relaxed);
    });
    return changed.load();
}
inline void repair(const std::string& path,const std::vector<std::string>& photos,
                   const std::vector<int>& geometry,const std::vector<float>& points,
                   const std::string& output,const std::string& root,bool ai,const StageReporter& report){
    if(geometry.size()!=4||photos.empty()||photos.size()>12)throw std::runtime_error("Invalid Photo Sphere repair selection");
    const int w=geometry[0],h=geometry[1],left=geometry[2],top=geometry[3];
    Mat original=imread(path,IMREAD_COLOR);
    if(original.empty()||!sphere_repair_math::validCanvas(w,h,left,top,original.cols,original.rows))
        throw std::runtime_error("Unsupported Photo Sphere projection or dimensions");
    panorama_resolution::MappedMat backing(root,h,w,CV_8UC3),scoreBacking(root,h,w,CV_8U);
    Mat& canvas=backing.mat;Mat& scores=scoreBacking.mat;
    canvas.setTo(Scalar::all(0));scores.setTo(0);
    Mat known(h,w,CV_8U,Scalar(0));
    Rect crop(left,top,original.cols,original.rows);original.copyTo(canvas(crop));known(crop).setTo(255);original.release();
    report("Photo Sphere repair: detecting missing coverage");
    detectHoles(canvas,known);
    Mat originalKnown=known.clone(),target;bitwise_not(known,target);
    const int missingBefore=w*h-countNonZero(known);
    sphere_render::Rays rays(w,h);std::vector<Vec3d> marks;
    for(size_t i=0;i+1<points.size();i+=2){
        if(!std::isfinite(points[i])||!std::isfinite(points[i+1])||points[i]<0||points[i]>1||points[i+1]<0||points[i+1]>1)continue;
        auto r=sphere_repair_math::ray(points[i]*w-.5,points[i+1]*h-.5,w,h);
        marks.emplace_back(r.x,r.y,r.z);
    }
    if(!marks.empty()){
        const double cosRadius=std::cos(18*CV_PI/180.);
        parallel_for_(Range(0,h),[&](const Range& rr){
            for(int y=rr.start;y<rr.end;++y)for(int x=0;x<w;++x){auto v=rays.ray(x,y);
                for(auto m:marks)if(m.dot(Vec3d(v[0],v[1],v[2]))>=cosRadius){target.at<uchar>(y,x)=255;break;}
            }
        });
    }
    if(!countNonZero(target))throw std::runtime_error("No black gaps found. Mark a damaged area to replace it.");
    std::vector<uchar> used(photos.size(),0);std::vector<int> repaired;int totalChanged=0;
    for(int pass=0;pass<3;++pass){
        Mat valid;bitwise_not(target,valid);bitwise_and(valid,known,valid);
        // Newly filled real pixels also become registration evidence.
        Mat recovered;compare(scores,Scalar(0),recovered,CMP_GT);bitwise_or(valid,recovered,valid);
        auto charts=buildCharts(canvas,valid,report);
        if(charts.empty())break;
        bool advanced=false;
        for(size_t i=0;i<photos.size();++i)if(!used[i]){
            report("Photo Sphere repair: matching photo "+std::to_string(i+1)+"/"+std::to_string(photos.size()));
            try{
                Mat source=imread(photos[i],IMREAD_COLOR);if(source.empty())continue;
                Mat input;const double scale=std::min(1.,double(registrationSize)/std::max(source.cols,source.rows));
                if(scale<1)resize(source,input,Size(),scale,scale,INTER_AREA);else input=source;
                auto fit=registerPhoto(input,charts);
                if(!fit.valid)continue;
                report("Photo Sphere repair: projecting photo "+std::to_string(i+1)+"/"+std::to_string(photos.size()));
                int count=fillPhoto(canvas,known,target,originalKnown,scores,source,fit,input.size(),rays,marks);
                if(count>0){used[i]=1;repaired.push_back(int(i));totalChanged+=count;advanced=true;}
            }catch(const cv::Exception&){/* Continue with other selected photographs. */}
        }
        if(!advanced||repaired.size()==photos.size())break;
    }
    if(repaired.empty())throw std::runtime_error("No selected photo reliably overlaps a missing or marked area");
    const int missingAfter=w*h-countNonZero(known);
    report("Photo Sphere repair: saving repaired image");
    std::vector<uchar> bytes;
    if(!imencode(".jpg",canvas,bytes,{IMWRITE_JPEG_QUALITY,100}))throw std::runtime_error("Repair JPEG encode failed");
    std::ofstream f(output,std::ios::binary);f.write(reinterpret_cast<const char*>(bytes.data()),bytes.size());f.close();
    if(!f)throw std::runtime_error("Repair JPEG write failed");
    std::ofstream result(root+"/repair.json");
    result<<"{\"included\":[";
    for(size_t i=0;i<repaired.size();++i){if(i)result<<",";result<<repaired[i];}
    result<<"],\"missingBefore\":"<<missingBefore<<",\"missingAfter\":"<<missingAfter<<",\"changedPixels\":"<<totalChanged<<"}";
    result.close();if(!result)throw std::runtime_error("Could not record repair result");
    if(ai&&missingAfter>0&&w>=2048&&w<=8704){
        try{
            Mat safe=sphere_partial::smallHoleMask(known);
            if(countNonZero(safe)>0){
                imwrite(root+"/ai-recovery-mask.png",safe);
                imwrite(root+"/ai-coverage-full.png",known);
                imwrite(root+"/ai-baseline.png",canvas,{IMWRITE_PNG_COMPRESSION,1});
            }
        }catch(const std::exception&){}
    }
}
}
