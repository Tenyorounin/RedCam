// Bounded spherical compositor. Render exactly one output-sized canvas,
// directly from calibrated original source pixels. No pairwise graph-cut
// graphs, full-width warped frame stacks, or native-resolution pyramids.
#pragma once
namespace sphere_render {
using namespace cv;
struct Frame {
    const Mat* image=nullptr;
    Matx33f projection=Matx33f::eye(), original=Matx33f::eye();
    int target=-1;
    float invW=0,invH=0;
    bool ground=false;
    // New floor transform is evaluated as a single continuous sample map,
    // never a second independently composited copy of the nadir.
    bool jointGround=false;
    Matx33f jointProjection=Matx33f::eye();
    Mat jointSupport; // 128x128 soft plane confidence in X/Y,Z/Y chart.
};
static std::vector<Frame> makeFrames(const std::vector<Mat>& images,
        const std::vector<detail::CameraParams>& cameras,const std::vector<int>& included,
        const std::vector<ground::Placement>& placement,bool applyGround,const std::vector<int>& labels){
    std::vector<Frame> frames;frames.reserve(cameras.size());
    for(size_t i=0;i<cameras.size();++i){
        const int source=included[i];Frame f;f.image=&images[source];
        f.invW=1.f/std::max(1,f.image->cols-1);f.invH=1.f/std::max(1,f.image->rows-1);
        Matx33d P,base=ground::mat33(cameras[i].K())*ground::mat33(cameras[i].R).t();
        f.target=labels.empty()?-1:labels[source];
        f.ground=applyGround&&placement[source].active;
        if(f.ground){
            // A point on the common ground plane is [X/Y,Z/Y,1].
            // Recover source pixels directly from its projective placement.
            P=placement[source].sourceToWorld.inv()*Matx33d(1,0,0,0,0,1,0,1,0);
        }else P=base;
        for(int j=0;j<9;++j){f.projection.val[j]=static_cast<float>(P.val[j]);f.original.val[j]=static_cast<float>(base.val[j]);}
        frames.push_back(f);
    }
    return frames;
}
struct Rays {
    std::vector<float> sinX,cosX,sinY,cosY;
    Rays(int width,int height):sinX(width),cosX(width),sinY(height),cosY(height){
        for(int x=0;x<width;++x){
            double u=(x+.5)*2.*CV_PI/width-CV_PI;
            sinX[x]=static_cast<float>(std::sin(u));cosX[x]=static_cast<float>(std::cos(u));
        }
        for(int y=0;y<height;++y){
            double v=(y+.5)*CV_PI/height;
            sinY[y]=static_cast<float>(std::sin(v));cosY[y]=static_cast<float>(-std::cos(v));
        }
    }
    Vec3f ray(int x,int y)const{return Vec3f(sinX[x]*sinY[y],cosY[y],cosX[x]*sinY[y]);}
};
struct Sample {int index=-1;float x=0,y=0,score=-2;};
inline float clamp01(float a){return std::max(0.f,std::min(1.f,a));}
inline float smooth(float a){a=clamp01(a);return a*a*(3.f-2.f*a);}
constexpr int jointSupportSize=128;
constexpr float jointChartRadius=3.2f;
inline float jointWeight(const Frame& f,const Vec3f& ray){
    if(!f.jointGround||ray[1]<=1e-5f)return 0.f;
    if(f.target==0)return 1.f; // one coherent pole mapping everywhere
    float a=ray[0]/ray[1],b=ray[2]/ray[1],r2=a*a+b*b;
    // Taper out before distant architecture; all steep floor stays available.
    float w=smooth((7.f-r2)/(7.f-1.2f));
    if(w<.001f||f.jointSupport.empty())return w;
    float x=(a/jointChartRadius+1.f)*.5f*(jointSupportSize-1),
          y=(b/jointChartRadius+1.f)*.5f*(jointSupportSize-1);
    if(x<0||x>=jointSupportSize-1||y<0||y>=jointSupportSize-1)return w;
    int i=int(x),j=int(y);float dx=x-i,dy=y-j;
    const float* m=f.jointSupport.ptr<float>(j),*n=f.jointSupport.ptr<float>(j+1);
    float g=(1-dy)*((1-dx)*m[i]+dx*m[i+1])+dy*((1-dx)*n[i]+dx*n[i+1]);
    return w*clamp01(g);
}
inline Vec3f projectedHomogeneous(const Frame& f,const Vec3f& ray,bool original=false){
    if(original)return f.original*ray;
    Vec3f h=f.projection*ray;
    if(f.jointGround){
        float w=jointWeight(f,ray);
        if(w>=.9999f)return f.jointProjection*ray;
        if(w>.0001f)h=h*(1.f-w)+(f.jointProjection*ray)*w;
    }
    return h;
}
inline bool project(const Frame& f,const Vec3f& ray,float& x,float& y,float& score,bool original=false){
    if(f.ground&&!original&&ray[1]<=1e-5f)return false;
    const auto h=projectedHomogeneous(f,ray,original);
    if(h[2]<=1e-7f||!std::isfinite(h[2]))return false;
    // Test homogeneous coordinates before division for rays outside the lens.
    if(h[0]<0||h[1]<0||h[0]>h[2]*(f.image->cols-1)||h[1]>h[2]*(f.image->rows-1))return false;
    const float z=1.f/h[2];x=h[0]*z;y=h[1]*z;
    if(!std::isfinite(x)||!std::isfinite(y))return false;
    const float u=x*f.invW,v=y*f.invH;
    score=std::min(std::min(u,1.f-u),std::min(v,1.f-v));
    // In the steep ground region, prefer an independently verified,
    // perspective-correct source over an equally usable rotation-only one.
    if(f.ground&&!original)score+=.025f*clamp01((ray[1]-.35f)*3.f);
    // Pole sources are caps, not substitutes for the well-registered ring.
    // Taper this preference by actual latitude; no cropped/rotated mask.
    // Allow pole pixels everywhere they are the only valid source.
    if(f.target==0||f.target==27){
        const float latitude=f.target==0?ray[1]:-ray[1];
        if(f.target==0)score-=.18f*(1.f-smooth((latitude-.82f)/.15f));
        else score-=.50f*(1.f-smooth((latitude-.91f)/.075f));
    }
    return true;
}
inline void bestTwo(const std::vector<Frame>& frames,const Vec3f& ray,Sample& first,Sample& second,int* counts=nullptr){
    first=Sample();second=Sample();
    for(int i=0;i<static_cast<int>(frames.size());++i){
        float x,y,score;if(!project(frames[i],ray,x,y,score))continue;
        if(counts)++counts[i];
        if(score>first.score){second=first;first={i,x,y,score};}
        else if(score>second.score)second={i,x,y,score};
    }
}
inline Vec3f color(const Frame& frame,const Sample& p){
    const Mat& img=*frame.image;
    const int x=std::max(0,std::min(img.cols-1,static_cast<int>(p.x)));
    const int y=std::max(0,std::min(img.rows-1,static_cast<int>(p.y)));
    const int nx=std::min(img.cols-1,x+1),ny=std::min(img.rows-1,y+1);
    const float fx=std::max(0.f,std::min(1.f,p.x-x)),fy=std::max(0.f,std::min(1.f,p.y-y));
    const auto a=img.ptr<Vec3b>(y),b=img.ptr<Vec3b>(ny);
    Vec3f out;
    for(int c=0;c<3;++c)out[c]=(1-fy)*((1-fx)*a[x][c]+fx*a[nx][c])+fy*((1-fx)*b[x][c]+fx*b[nx][c]);
    return out;
}
inline float luminance(const Vec3f& x){return .114f*x[0]+.587f*x[1]+.299f*x[2];}
static Mat coverage(const std::vector<Frame>& frames,int width,bool fallback=false){
    Mat mask(width/2,width,CV_8U,Scalar(0));Rays rays(width,mask.rows);
    parallel_for_(Range(0,mask.rows),[&](const Range& r){
        for(int y=r.start;y<r.end;++y){auto* out=mask.ptr<uchar>(y);
            for(int x=0;x<width;++x){
                const auto v=rays.ray(x,y);float a,b,score;
                for(const auto& f:frames)if(project(f,v,a,b,score)||(fallback&&f.ground&&project(f,v,a,b,score,true))){out[x]=255;break;}
            }
        }
    });return mask;
}
// Pole size is established by measured ground geometry. Do not enlarge
// or rotate it merely to hide a coverage gap: that changes paver scale and
// breaks actual ground-plane alignment. Genuine missing rays remain missing.
struct FloorExpansion {
    double scale=1.,anchorX=0.,anchorZ=0.,anchorMedianShift=0.;
    int anchorPoints=0,missingBefore=0,recovered=0;
};

// Photometric only: fit independent channel ratios across corresponding
// midtones, with robust graph consistency and a neutral colour prior.
static std::vector<Vec3f> exposure(const std::vector<Frame>& frames){
    const int n=static_cast<int>(frames.size()),w=384,h=192;
    Rays rays(w,h);std::vector<std::vector<Vec3f>> differences(n*n);
    std::vector<Vec3f> values(n);std::vector<int> valid;valid.reserve(n);
    for(int y=0;y<h;++y)for(int x=0;x<w;++x){
        const Vec3f ray=rays.ray(x,y);valid.clear();
        for(int i=0;i<n;++i){
            float sx,sy,score;if(!project(frames[i],ray,sx,sy,score))continue;
            if(std::min(std::min(sx*frames[i].invW,1.f-sx*frames[i].invW),
                        std::min(sy*frames[i].invH,1.f-sy*frames[i].invH))<.05f)continue;
            Vec3f c=color(frames[i],{i,sx,sy,score});
            if(luminance(c)<28.f||luminance(c)>228.f)continue;
            if(std::min(c[0],std::min(c[1],c[2]))<12.f||std::max(c[0],std::max(c[1],c[2]))>247.f)continue;
            values[i]=c;valid.push_back(i);
        }
        for(size_t a=0;a<valid.size();++a)for(size_t b=a+1;b<valid.size();++b){
            int i=valid[a],j=valid[b];Vec3f delta;
            for(int c=0;c<3;++c)delta[c]=std::log(values[j][c]/values[i][c]);
            const float spread=std::max(delta[0],std::max(delta[1],delta[2]))-std::min(delta[0],std::min(delta[1],delta[2]));
            if(spread<.30f&&std::abs((delta[0]+delta[1]+delta[2])/3)<.65f)
                differences[i*n+j].push_back(delta);
        }
    }
    struct Edge{int i,j;Vec3f ratio;double weight;};
    std::vector<Edge> edges;
    for(int i=0;i<n;++i)for(int j=i+1;j<n;++j){
        auto& v=differences[i*n+j];if(v.size()<30)continue;Vec3f m;double spread=0.;
        for(int c=0;c<3;++c){
            std::vector<float> t;t.reserve(v.size());for(auto q:v)t.push_back(q[c]);
            auto mid=t.begin()+t.size()/2;std::nth_element(t.begin(),mid,t.end());m[c]=*mid;
            for(auto& q:t)q=std::abs(q-m[c]);
            std::nth_element(t.begin(),mid,t.end());spread+=*mid/3.;
        }
        // Large overlap does not make inconsistent exposures authoritative.
        if(spread>.18)continue;
        edges.push_back({i,j,m,std::min(5.,v.size()/140.)/(1.+20.*spread)});
    }
    std::vector<Vec3f> logs(n,Vec3f(0,0,0)), gains(n,Vec3f(1,1,1));
    for(int iteration=0;iteration<4;++iteration){
        for(int c=0;c<3;++c){
            Mat A=Mat::eye(n,n,CV_64F)*.12,B=Mat::zeros(n,1,CV_64F);
            for(const auto& e:edges){
                const double residual=std::abs(logs[e.i][c]-logs[e.j][c]-e.ratio[c]);
                const double w=e.weight*(iteration?std::min(1.,.08/std::max(residual,1e-6)):1.);
                A.at<double>(e.i,e.i)+=w;A.at<double>(e.j,e.j)+=w;
                A.at<double>(e.i,e.j)-=w;A.at<double>(e.j,e.i)-=w;
                B.at<double>(e.i)+=w*e.ratio[c];B.at<double>(e.j)-=w*e.ratio[c];
            }
            Mat sol;if(cv::solve(A,B,sol,DECOMP_CHOLESKY))for(int i=0;i<n;++i)logs[i][c]=static_cast<float>(sol.at<double>(i));
        }
    }
    for(int i=0;i<n;++i){
        const float mean=(logs[i][0]+logs[i][1]+logs[i][2])/3.f;
        for(int c=0;c<3;++c)gains[i][c]=std::max(.65f,std::min(1.55f,std::exp(mean+std::max(-.12f,std::min(.12f,logs[i][c]-mean)))));
    }
    return gains;
}
inline Vec3f sampleLow(const Frame& f,const Mat& low,const Sample& p){
    Frame small=f;small.image=&low;
    Sample q=p;q.x*=f.invW*(low.cols-1);q.y*=f.invH*(low.rows-1);
    return color(small,q);
}
#include "sphere_local.hpp"
#include "sphere_subjects.hpp"
#include "sphere_ceiling.hpp"
#include "sphere_upper.hpp"
#include "sphere_floor_recovery.hpp"
#include "sphere_joint_ground.hpp"
// REW ablation: regularized thin-plate spline on verified spherical
// overlap residuals, with balanced spatial support and no extrapolation.
// REW measures the entire shared spherical footprint, independently of
// seam ownership. Bidirectional LK rejects unrepeatable feature tracks.
static std::vector<LocalMatch> rewOverlapMatches(const std::vector<Frame>& frames,
                                                 const std::function<void(const std::string&)>& report){
    const int n=int(frames.size());
    std::vector<ProjectedPatch> patches(n);
    for(int i=0;i<n;++i)patches[i]=projectedPatch(frames[i]);
    std::vector<LocalMatch> result;
    int tested=0;
    for(int a=0;a<n;++a)for(int b=a+1;b<n;++b){
        const auto& pa=patches[a];const auto& pb=patches[b];
        if(pa.high.empty()||pb.high.empty())continue;
        Rect overlap=pa.roi&pb.roi&Rect(localPad,24,localW,localH-48);
        if(overlap.area()<12000)continue;
        ++tested;
        Mat aa=Mat::zeros(overlap.size(),CV_8U),bb=Mat::zeros(overlap.size(),CV_8U);
        Mat valid=Mat::zeros(overlap.size(),CV_8U);
        for(int y=0;y<overlap.height;++y)for(int x=0;x<overlap.width;++x){
            int u=x+overlap.x,v=y+overlap.y;
            if(!pa.patch(u,v)||!pb.patch(u,v))continue;
            aa.at<uchar>(y,x)=saturate_cast<uchar>(pa.high.at<float>(v-pa.roi.y,u-pa.roi.x)*6+128);
            bb.at<uchar>(y,x)=saturate_cast<uchar>(pb.high.at<float>(v-pb.roi.y,u-pb.roi.x)*6+128);
            valid.at<uchar>(y,x)=255;
        }
        std::vector<Point2f> features,forward,backward;
        goodFeaturesToTrack(aa,features,700,.008,12,valid);
        if(features.size()<12)continue;
        std::vector<uchar> ok,reverse;std::vector<float> error,reverseError;
        calcOpticalFlowPyrLK(aa,bb,features,forward,ok,error,Size(25,25),3);
        calcOpticalFlowPyrLK(bb,aa,forward,backward,reverse,reverseError,Size(25,25),3);
        std::vector<LocalMatch> candidates;
        for(size_t i=0;i<features.size();++i){
            if(!ok[i]||!reverse[i]||norm(backward[i]-features[i])>1.5f||
               norm(forward[i]-features[i])>20.f)continue;
            int x=cvRound(forward[i].x),y=cvRound(forward[i].y);
            if(x<0||y<0||x>=valid.cols||y>=valid.rows||!valid.at<uchar>(y,x))continue;
            Point2f p=features[i]+Point2f(float(overlap.x-localPad),float(overlap.y));
            candidates.push_back({a,b,p,forward[i]-features[i],1.f});
        }
        if(candidates.size()<12)continue;
        // Robust global translation is only a verification gate; the local
        // residual variation is preserved for the elastic fit.
        std::vector<float> dx,dy;
        for(const auto& m:candidates){dx.push_back(m.d.x);dy.push_back(m.d.y);}
        auto median=[](std::vector<float>& v){auto mid=v.begin()+v.size()/2;std::nth_element(v.begin(),mid,v.end());return *mid;};
        float mx=median(dx),my=median(dy);
        std::array<int,48> occupied{};
        std::vector<LocalMatch> kept;
        for(const auto& m:candidates){
            if(norm(m.d-Point2f(mx,my))>7.f)continue;
            int bx=std::clamp(int(m.p.x*8/localW),0,7),by=std::clamp(int(m.p.y*6/localH),0,5);
            if(occupied[by*8+bx]++>=8)continue;
            kept.push_back(m);
        }
        if(kept.size()>=12)result.insert(result.end(),kept.begin(),kept.end());
    }
    report("REW: "+std::to_string(result.size())+" verified tracks across "+std::to_string(tested)+" spherical overlaps");
    return result;
}
static void applyRew(LocalAlignment& local,const std::vector<Frame>& frames,const std::function<void(const std::string&)>& report){
    const auto distributed=rewOverlapMatches(frames,report);
    const int n=int(local.field.size()),gw=localW/localStep,gh=localH/localStep+1;
    int fitted=0;
    for(int id=0;id<n;++id){
        std::array<std::vector<std::pair<Point2f,Vec2f>>,48> bins;
        for(const auto& m:distributed){
            if(m.a!=id&&m.b!=id)continue;
            Point2f p=m.p+m.d*.5f;
            int bx=std::clamp(int(p.x*8/localW),0,7),by=std::clamp(int(p.y*6/localH),0,5);
            // Symmetric displacement is a global multi-image constraint.
            Vec2f d(m.d.x*.5f,m.d.y*.5f);
            if(m.a==id)d=-d;
            bins[by*8+bx].push_back({p,d});
        }
        std::vector<Point2f> points;std::vector<Vec2f> displacements;
        for(size_t pass=0;pass<8;++pass)for(const auto& bin:bins){
            if(pass>=bin.size())continue;
            points.push_back(bin[pass].first);displacements.push_back(bin[pass].second);
        }
        if(points.size()<12)continue;
        int occupied=0;for(const auto& bin:bins)if(!bin.empty())++occupied;
        if(occupied<4)continue;
        const int k=int(points.size());
        // Normalized coordinates improve the conditioning of the TPS solve.
        Mat A=Mat::zeros(k+3,k+3,CV_64F),B=Mat::zeros(k+3,2,CV_64F);
        auto kernel=[](double r2){return r2<1e-10?0.:.5*r2*std::log(r2);};
        for(int i=0;i<k;++i){
            double x=points[i].x/localW,y=points[i].y/localH;
            for(int j=0;j<k;++j){
                double dx=x-points[j].x/localW,dy=y-points[j].y/localH;
                A.at<double>(i,j)=kernel(dx*dx+dy*dy);
            }
            A.at<double>(i,i)+=.002;
            A.at<double>(i,k)=A.at<double>(k,i)=1.;
            A.at<double>(i,k+1)=A.at<double>(k+1,i)=x;
            A.at<double>(i,k+2)=A.at<double>(k+2,i)=y;
            B.at<double>(i,0)=displacements[i][0];
            B.at<double>(i,1)=displacements[i][1];
        }
        Mat coefficients;
        if(!cv::solve(A,B,coefficients,DECOMP_SVD))continue;
        Mat field=Mat::zeros(gh,gw,CV_32FC2);
        for(int gy=0;gy<gh;++gy)for(int gx=0;gx<gw;++gx){
            Point2f p(gx*localStep,gy*localStep);
            double x=p.x/localW,y=p.y/localH;
            double dx=coefficients.at<double>(k,0)+coefficients.at<double>(k+1,0)*x+coefficients.at<double>(k+2,0)*y;
            double dy=coefficients.at<double>(k,1)+coefficients.at<double>(k+1,1)*x+coefficients.at<double>(k+2,1)*y;
            double nearest=1e12;
            for(int i=0;i<k;++i){
                double u=x-points[i].x/localW,v=y-points[i].y/localH,r2=u*u+v*v;
                nearest=std::min(nearest,r2);
                double w=kernel(r2);
                dx+=coefficients.at<double>(i,0)*w;
                dy+=coefficients.at<double>(i,1)*w;
            }
            // A sparse area receives no invented displacement.
            double support=std::clamp((.12-std::sqrt(nearest))/.07,0.,1.);
            field.at<Vec2f>(gy,gx)=Vec2f(float(dx*support),float(dy*support));
        }
        local.field[id]=field;
        ++fitted;
    }
    report("REW: fitted spatially supported TPS fields for "+std::to_string(fitted)+"/"+std::to_string(n)+" images");
}
inline float peak(const Vec3f& v){return std::max(v[0],std::max(v[1],v[2]));}
// Smooth shoulder for upward exposure corrections. Preserve channel ratios,
// and never create a saturated channel from previously unclipped detail.
inline Vec3f protectHighlights(const Vec3f& base,const Vec3f& brighter){
    const float b=peak(base),p=peak(brighter);
    if(p<=b||p<=220.f)return brighter;
    const float knee=std::max(220.f,b),headroom=std::max(0.f,254.49f-knee),extra=p-knee;
    const float limited=knee+(headroom>0.f?headroom*extra/(headroom+extra):0.f);
    return brighter*(limited/p);
}
inline Vec3f adjustColor(const Vec3f& raw,const Vec3f& gain){return protectHighlights(raw,raw.mul(gain));}
struct HighlightStats {long long sourceClipped=0,predictedClipped=0,newlyClipped=0,protectedPixels=0;};
struct Result {Mat image,mask;std::vector<int> supported,selected,fallback;std::vector<Vec3f> gains;LocalAlignment local;SubjectPlan subjects;ceiling::Plan overhead;upper::Plan sharedUpper,sharedLower;std::string highlightDiagnostics="{}"; long long subjectBlendExcluded=0;int seamMoved=0,groundPathMoved=0,groundPaths=0;double groundCostBefore=0,groundCostAfter=0;};
static Result compose(const std::vector<Frame>& frames,int width,const std::string& subjectModel,const pole::Proposal& proposal,const pole::Proposal& lowerProposal,const std::function<void(const std::string&)>& report,bool useRew=false){
    const int height=width/2,n=static_cast<int>(frames.size());Result result;
    result.image=Mat::zeros(height,width,CV_8UC3);result.mask=Mat::zeros(height,width,CV_8U);
    result.supported.assign(n,0);result.selected.assign(n,0);result.fallback.assign(n,0);
    Rays rays(width,height);
    report("OpenCV: matching brightness and colour across overlapping original photographs");
    // Keep the validated Build 230 middle/ceiling registration and exposure.
    // New joint floor geometry must not seed a second independent floor warp.
    const bool joint=std::any_of(frames.begin(),frames.end(),[](const Frame& f){return f.jointGround;});
    auto baseline=frames;for(auto& f:baseline)f.jointGround=false;
    result.gains=exposure(baseline);
    if(joint)joint_ground::pole_lines::balance(frames,result.gains);
    result.local=alignLocal(baseline,report);
    // Strong, localized parallax between middle views can pull a straight
    // facade into an S. Protect the full height of the affected column.
    // On the upper ring avoid spreading cap-only offsets down into beams.
    if(joint)for(int i=0;i<n;++i){
        auto& m=result.local.field[i];
        if(m.empty())continue;
        const int target=frames[i].target;
        std::vector<Point2f> peaks;
        for(auto& q:result.local.measurements)if(q.a==i||q.b==i){
            const int other=frames[q.a==i?q.b:q.a].target;
            if(target>=9&&target<=18&&other>=9&&other<=18&&std::abs(q.d.x)>=6)
                peaks.push_back(q.p+q.d*.5f);
            if(target>=19&&target<=26&&other==27&&std::abs(q.d.x)>=5)
                peaks.push_back(q.p+q.d*.5f);
        }
        if(peaks.size()<3)continue;
        for(int x=0;x<m.cols;++x)for(int y=0;y<m.rows;++y){
            float protect=0;
            for(auto p:peaks){
                float dx=std::abs(x*localStep-p.x);dx=std::min(dx,localW-dx);
                float dy=std::abs(y*localStep-p.y);
                protect=std::max(protect,smooth((92.f-dx)/44.f)*smooth((148.f-dy)/62.f));
            }
            auto& d=m.at<Vec2f>(y,x);
            float orig=d[0];d[0]*=1.f-protect;
            if(target>=19)d[1]*=1.f-protect;
            // Retain lateral parallax alignment at the actual middle seam,
            // taper it away from the seam instead of bending both views.
            else {
                float u=x*localStep,v=y*localStep;
                float sx,sy,score,other=-2;
                if(!project(frames[i],localRay(u,v),sx,sy,score))continue;
                for(int j=0;j<n;++j)if(j!=i&&frames[j].target>=9&&frames[j].target<=18){
                    float s;if(project(frames[j],localRay(u,v),sx,sy,s))other=std::max(s,other);
                }
                d[0]=orig*(1.f-protect*smooth((std::abs(score-other)-.012f)/.13f));
            }
        }
    }
    alignEdgeProfiles(baseline,result.local,report);
    // REW runs after the legacy line/column geometry modifiers so they cannot
    // overwrite its field before seam planning and final source sampling.
    if(useRew)applyRew(result.local,baseline,report);
    const auto seams=planSeams(frames,result.local,result.gains,report);result.seamMoved=seams.moved;result.groundPathMoved=seams.groundPathMoved;result.groundPaths=seams.groundPaths;result.groundCostBefore=seams.groundCostBefore;result.groundCostAfter=seams.groundCostAfter;
    // Retain the complete Build 221 geometry, even if subject detection
    // or the optional model is unavailable.
    try{result.subjects=planSubjects(subjectModel,frames,result.local,result.gains,seams.labels,report);}
    catch(const cv::Exception&){result.subjects.status="detector_opencv_error";report("OpenCV: subject detection unavailable; retaining baseline");}
    catch(const std::exception&){result.subjects.status="detector_error";report("OpenCV: subject detection unavailable; retaining baseline");}
    // The overhead plane is fitted after the complete baseline has been
    // established. It is evaluated solely on the supported overhead component.
    try{result.overhead=ceiling::fit(frames,result.gains,seams.labels,result.local,report);}
    catch(const cv::Exception&){result.overhead=ceiling::Plan();result.overhead.diagnostics="{\"applied\":false,\"reason\":\"opencv_exception\"}";}
    catch(const std::exception&){result.overhead=ceiling::Plan();result.overhead.diagnostics="{\"applied\":false,\"reason\":\"surface_exception\"}";}
    try{result.sharedUpper=upper::validate(proposal,frames,result.local,seams.labels,result.overhead,report);}
    catch(const std::exception&){result.sharedUpper.diagnostics="{\"applied\":false,\"reason\":\"validation_exception\"}";}
    // Ground residuals use the identical solver in a mirrored chart. The pole
    // itself remains the single coherent projection selected before composition.
    try{if(!joint)result.sharedLower=upper::validate(lowerProposal,frames,result.local,seams.labels,result.overhead,report,1);
        else result.sharedLower.diagnostics="{\"applied\":false,\"reason\":\"joint_geometry_already_validated\"}";}
    catch(const std::exception&){result.sharedLower.diagnostics="{\"applied\":false,\"reason\":\"validation_exception\"}";}
    // A tiny low-pass copy per source (approximately 1/64 original storage).
    // Blend only the low-frequency illumination, keep the chosen source's
    // fine details. No full-size warped stacks or graph-cut allocations.
    std::vector<Mat> low(n),movingSupport(n);
    for(int i=0;i<n;++i){
        const auto& m=*frames[i].image;
        resize(m,low[i],Size(std::max(2,m.cols/8),std::max(2,m.rows/8)),0,0,INTER_AREA);
        GaussianBlur(low[i],low[i],Size(0,0),2.);
        // The low-pass Gaussian includes nearby clothing and shadows even
        // when the actual sampled pixel is outside a subject rectangle.
        // Exclude that entire filter footprint from cross-source blending.
        Mat exclusion=Mat::zeros(low[i].size(),CV_8U);
        for(const auto& det:result.subjects.boxes)if(det.frame==i){
            float sx=float(exclusion.cols)/m.cols,sy=float(exclusion.rows)/m.rows;
            float dx=std::max(7.f,det.box.width*.12f),dy=std::max(7.f,det.box.height*.07f);
            int x0=int(std::floor((det.box.x-dx)*sx)),y0=int(std::floor((det.box.y-dy)*sy));
            int x1=int(std::ceil((det.box.br().x+dx)*sx)),y1=int(std::ceil((det.box.br().y+dy)*sy));
            Rect r(x0,y0,std::max(0,x1-x0+1),std::max(0,y1-y0+1));r&=Rect(0,0,exclusion.cols,exclusion.rows);
            if(!r.empty())exclusion(r).setTo(255);
        }
        if(countNonZero(exclusion)){
            // sigma=2 low-resolution pixels, truncate beyond 3.5 sigma
            // plus one interpolation/downsampling cell.
            dilate(exclusion,movingSupport[i],getStructuringElement(MORPH_ELLIPSE,Size(17,17)));
        }

    }
    auto contaminated=[&](const Sample& p){
        if(p.index<0||movingSupport[p.index].empty())return false;
        const Mat& m=movingSupport[p.index];const auto& f=frames[p.index];
        int x=std::max(0,std::min(m.cols-1,cvRound(p.x*f.invW*(m.cols-1))));
        int y=std::max(0,std::min(m.rows-1,cvRound(p.y*f.invH*(m.rows-1))));
        return m.at<uchar>(y,x)!=0;
    };
    constexpr int strip=64;
    std::vector<std::vector<int>> supportRows(height,std::vector<int>(n,0)),selectedRows(height,std::vector<int>(n,0)),fallbackRows(height,std::vector<int>(n,0));
    std::vector<int> subjectFallbackRows(height,0),ceilingRows(height,0),ceilingFallbackRows(height,0);
    std::vector<long long> excludedRows(height,0),upperRows(height,0),lowerRows(height,0);
    std::vector<HighlightStats> highlightRows(height);
    for(int start=0;start<height;start+=strip){
        const int stop=std::min(height,start+strip);
        report("OpenCV: composing sphere rows "+std::to_string(start+1)+"–"+std::to_string(stop)+" / "+std::to_string(height));
        parallel_for_(Range(start,stop),[&](const Range& range){
            std::vector<Sample> candidates;candidates.reserve(n);
            for(int y=range.start;y<range.end;++y){
                auto* out=result.image.ptr<Vec3b>(y);auto* mask=result.mask.ptr<uchar>(y);
                auto& supported=supportRows[y];auto& selected=selectedRows[y];
                for(int x=0;x<width;++x){
                    const Vec3f ray=rays.ray(x,y);Sample a,b;candidates.clear();
                    for(int i=0;i<n;++i){
                        float sx,sy,score;if(!projectLocal(frames[i],i,result.local,ray,(x+.5f)*localW/width-.5f,(y+.5f)*localH/height-.5f,sx,sy,score))continue;
                        ++supported[i];Sample p{i,sx,sy,score};candidates.push_back(p);
                        if(score>a.score){b=a;a=p;}else if(score>b.score)b=p;
                    }
                    // Use the content-aware label if it is still supported at
                    // full resolution; otherwise retain the valid best source.
                    int preferred=seams.labels.at<short>(std::min(seams.labels.rows-1,y*seams.labels.rows/height),std::min(seams.labels.cols-1,x*seams.labels.cols/width));
                    if(preferred>=0&&a.index>=0&&preferred!=a.index){
                        for(const auto& p:candidates)if(p.index==preferred&&a.score-p.score<=.28f){b=a;a=p;break;}
                    }
                    // Ground placement can leave a hole despite true camera
                    // coverage. Never render the floor pole twice with conflicting
                    // projections; keep genuine gaps if its corrected footprint ends.
                    // Use the original lower-ring projection ONLY in such holes,
                    // never to replace an accepted aligned pixel. Same mapping
                    // for footprint and sampling, no independently rotated clip.
                    if(a.index<0){
                        for(int i=0;i<n;++i)if(frames[i].ground&&frames[i].target!=0){
                            float sx,sy,score;if(!project(frames[i],ray,sx,sy,score,true))continue;
                            if(score>a.score)a={i,sx,sy,score};
                        }
                        if(a.index<0)continue;
                        ++supported[a.index];++fallbackRows[y][a.index];
                    }
                    bool subjectOwned=false;
                    if(!result.subjects.labels.empty()){
                        int chosen=result.subjects.labels.at<short>(std::min(result.subjects.labels.rows-1,y*result.subjects.labels.rows/height),
                            std::min(result.subjects.labels.cols-1,x*result.subjects.labels.cols/width));
                        if(chosen>=0){
                            for(const auto& p:candidates)if(p.index==chosen){a=p;subjectOwned=true;break;}
                            if(!subjectOwned)++subjectFallbackRows[y];
                        }
                    }
                    // Refine only the selected source samples, on top of
                    // existing geometry. No source ownership or sky/pole mask
                    // is replaced. Do not move protected detected subjects.
                    if(!subjectOwned&&!result.overhead.corrections.empty()){
                        float u=(x+.5f)*localW/width-.5f,v=(y+.5f)*localH/height-.5f;
                        if(ceiling::refine(result.overhead,frames,result.local,u,v,a))++ceilingRows[y];
                        if(b.index>=0)ceiling::refine(result.overhead,frames,result.local,u,v,b);
                        for(auto& p:candidates)ceiling::refine(result.overhead,frames,result.local,u,v,p);
                    }
                    if(!subjectOwned&&result.sharedUpper.accepted&&ray[1]<-.30f){
                        float u=(x+.5f)*localW/width-.5f,v=(y+.5f)*localH/height-.5f;
                        if(upper::refine(result.sharedUpper,frames,result.local,result.overhead,ray,u,v,a))++upperRows[y];
                        if(b.index>=0)upper::refine(result.sharedUpper,frames,result.local,result.overhead,ray,u,v,b);
                        for(auto& p:candidates)upper::refine(result.sharedUpper,frames,result.local,result.overhead,ray,u,v,p);
                    }
                    if(!subjectOwned&&result.sharedLower.accepted&&ray[1]>.30f&& !candidates.empty()){
                        float u=(x+.5f)*localW/width-.5f,v=(y+.5f)*localH/height-.5f;
                        if(upper::refine(result.sharedLower,frames,result.local,result.overhead,ray,u,v,a))++lowerRows[y];
                        if(b.index>=0)upper::refine(result.sharedLower,frames,result.local,result.overhead,ray,u,v,b);
                        for(auto& p:candidates)upper::refine(result.sharedLower,frames,result.local,result.overhead,ray,u,v,p);
                    }
                    const Vec3f gain=result.gains[a.index];
                    const Vec3f raw=color(frames[a.index],a),unprotected=raw.mul(gain);
                    Vec3f c=protectHighlights(raw,unprotected);
                    auto& h=highlightRows[y];
                    const bool sourceClipped=peak(raw)>=254.5f;
                    if(sourceClipped)++h.sourceClipped;
                    if(!sourceClipped&&peak(unprotected)>=254.5f)++h.predictedClipped;
                    if(peak(c)<peak(unprotected)-.05f)++h.protectedPixels;
                    ++selected[a.index];mask[x]=255;
                    const float band=ray[1]>.30f?.008f:.015f;
                    const bool blocked=contaminated(a);
                    if(!subjectOwned&&b.index>=0&&std::abs(a.score-b.score)<band&&(blocked||contaminated(b)))++excludedRows[y];
                    if(!subjectOwned&&!blocked&&b.index>=0&&!contaminated(b)&&std::abs(a.score-b.score)<band){
                        Vec3f other=adjustColor(color(frames[b.index],b),result.gains[b.index]);
                        const float disagreement=std::max(std::abs(c[0]-other[0]),std::max(std::abs(c[1]-other[1]),std::abs(c[2]-other[2])));
                        const float alpha=.5f*clamp01(1.f-std::abs(a.score-b.score)/band)*clamp01(1.f-disagreement/32.f);
                        if(alpha>.01f){c=c*(1.f-alpha)+other*alpha;++selected[b.index];}
                    }
                    // Wider blending of low-frequency colour and light, with
                    // a guard against mixing sky with roof or different objects.
                    // Strong edges and paver detail remain on the chosen source.
                    if(!subjectOwned&&blocked&&candidates.size()>1)++excludedRows[y];
                    if(!subjectOwned&&!blocked&&candidates.size()>1){
                        Vec3f base=adjustColor(sampleLow(frames[a.index],low[a.index],a),gain);
                        Vec3f sum=base;float total=1.f;
                        for(const auto& p:candidates){
                            if(p.index==a.index)continue;
                            if(contaminated(p)){++excludedRows[y];continue;}
                            float w=smooth(1.f-(a.score-p.score)/.19f);
                            if(w<.002f)continue;
                            Vec3f other=adjustColor(sampleLow(frames[p.index],low[p.index],p),result.gains[p.index]);
                            Vec3f d=other-base;
                            const float chroma=std::max(d[0],std::max(d[1],d[2]))-std::min(d[0],std::min(d[1],d[2]));
                            const float light=std::abs(luminance(d));
                            w*=clamp01((85.f-chroma)/55.f)*clamp01((100.f-light)/65.f);
                            if(w<=0.f)continue;
                            sum+=other*w;total+=w;
                        }
                        Vec3f correction=sum*(1.f/total)-base;
                        Vec3f adjusted=c;for(int k=0;k<3;++k)adjusted[k]+=std::max(-35.f,std::min(35.f,correction[k]));
                        c=protectHighlights(c,adjusted);
                    }
                    // A clipped secondary source may contribute to a previously
                    // unclipped primary; constrain the final pre-JPEG value too.
                    if(!sourceClipped&&peak(c)>254.49f)c*=254.49f/peak(c);
                    if(!sourceClipped&&peak(c)>=254.5f)++h.newlyClipped;
                    out[x]=Vec3b(saturate_cast<uchar>(c[0]),saturate_cast<uchar>(c[1]),saturate_cast<uchar>(c[2]));
                }
            }
        });
    }
    for(int y=0;y<height;++y)for(int i=0;i<n;++i){
        result.supported[i]+=supportRows[y][i];result.selected[i]+=selectedRows[y][i];result.fallback[i]+=fallbackRows[y][i];
    }
    for(int y=0;y<height;++y){
        result.subjects.fallback+=subjectFallbackRows[y];result.overhead.rendered+=ceilingRows[y];
        result.overhead.fallback+=ceilingFallbackRows[y];result.subjectBlendExcluded+=excludedRows[y];
    }
    HighlightStats top,bottom;
    for(int y=0;y<height;++y){
        result.sharedUpper.rendered+=upperRows[y];result.sharedLower.rendered+=lowerRows[y];auto& h=y<height/2?top:bottom;
        h.sourceClipped+=highlightRows[y].sourceClipped;h.predictedClipped+=highlightRows[y].predictedClipped;
        h.newlyClipped+=highlightRows[y].newlyClipped;h.protectedPixels+=highlightRows[y].protectedPixels;
    }
    auto json=[](const HighlightStats& h){return "{\"sourceClippedPixels\":"+std::to_string(h.sourceClipped)+
        ",\"unprotectedGainWouldClip\":"+std::to_string(h.predictedClipped)+",\"newClipsBeforeJpeg\":"+std::to_string(h.newlyClipped)+
        ",\"shoulderProtectedPixels\":"+std::to_string(h.protectedPixels)+"}";};
    result.highlightDiagnostics="{\"method\":\"channel_ratio_preserving_shoulder\",\"knee\":220,\"upper\":"+json(top)+",\"lower\":"+json(bottom)+"}";
    return result;
}
} // namespace sphere_render







