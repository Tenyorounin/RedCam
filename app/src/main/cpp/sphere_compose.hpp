// Bounded spherical compositor. Render exactly one output-sized canvas,
// directly from calibrated original source pixels. Optional graph cuts are
// confined to the small seam chart; no full-resolution warped frame stacks.
#pragma once
#include "sphere_panorama_resolution.hpp"
#include "sphere_scene_constraints.hpp"
#include "sphere_photometric_graph.hpp"
#include "sphere_regional_fit.hpp"
#include "sphere_coherent_fit.hpp"
#include "sphere_coherent_tracks.hpp"
#include "sphere_joint_foreground.hpp"
#include <array>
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
    Mat recoveryMesh; // Optional validated inverse source residual.
    int registrationPriority=2; // 2 verified, 1 pose-only (gap coverage)
    bool naturalProtected=false; // independently established plane/pole/line geometry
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
struct Sample {int index=-1;float x=0,y=0,score=-2;bool regional=false;bool coherent=false;bool joint=false;};
struct AlignmentLink {int a=-1,b=-1;std::vector<std::pair<Point2f,Point2f>> points;};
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
    if(!original&&!f.recoveryMesh.empty()){
        const auto d=sphere_scene::offset(f.recoveryMesh,Point2f(u,v));
        const float xx=x+d.x*(f.image->cols-1),yy=y+d.y*(f.image->rows-1);
        // A correction never removes real coverage at a sensor footprint.
        if(xx>=0&&yy>=0&&xx<=f.image->cols-1&&yy<=f.image->rows-1){x=xx;y=yy;}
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
// Sample the final source mappings at real overlapping rays. The caller
// chooses the exact geometry, including fallback, local and plane corrections.
inline Vec3f matchedPatch(const Frame& f,Point2f q){
    Vec3f c(0,0,0);int count=0;
    for(int y=-1;y<=1;++y)for(int x=-1;x<=1;++x){
        Point2f p=q+Point2f(x*.0025f,y*.0025f);
        if(p.x<0||p.y<0||p.x>1||p.y>1)continue;
        c+=color(f,{0,p.x/f.invW,p.y/f.invH,0});++count;
    }
    return c*(1.f/std::max(1,count));
}
template<class Projector>
static sphere_color::Result finalExposure(const std::vector<Frame>& frames,Projector projector,
                                           const std::vector<Vec3f>& provisional={},const std::vector<AlignmentLink>& links={}){
    const int n=int(frames.size()),w=512,h=256;Rays rays(w,h);
    sphere_color::Graph graph(n);std::vector<Vec3f> values(n);std::vector<int> valid;valid.reserve(n);
    for(int y=0;y<h;++y)for(int x=0;x<w;++x){
        auto ray=rays.ray(x,y);valid.clear();
        for(int i=0;i<n;++i){
            Sample p;if(!projector(i,ray,(x+.5f)/w,(y+.5f)/h,p))continue;
            auto& f=frames[i];
            if(std::min({p.x*f.invW,1.f-p.x*f.invW,p.y*f.invH,1.f-p.y*f.invH})<.035f)continue;
            values[i]=color(f,p);valid.push_back(i);
        }
        for(size_t a=0;a<valid.size();++a)for(size_t b=a+1;b<valid.size();++b)
            graph.add(valid[a],valid[b],values[valid[a]],values[valid[b]]);
    }
    std::vector<int> priorities;for(auto& f:frames)priorities.push_back(f.registrationPriority);
    // True local feature correspondences provide evidence even if the
    // same nominal ray intersects different depths in the two photographs.
    for(auto& e:links)if(e.a>=0&&e.b>e.a&&e.b<n&&e.points.size()>=8)
        for(auto t:e.points)graph.add(e.a,e.b,matchedPatch(frames[e.a],t.first),matchedPatch(frames[e.b],t.second),true);
    return graph.finish(provisional,priorities);
}
inline Vec3f sampleLow(const Frame& f,const Mat& low,const Sample& p){
    Frame small=f;small.image=&low;
    Sample q=p;q.x*=f.invW*(low.cols-1);q.y*=f.invH*(low.rows-1);
    return color(small,q);
}
#include "sphere_local.hpp"
#include "sphere_visible_shape.hpp"
#include "sphere_subjects.hpp"
#include "sphere_nadir_cleanup.hpp"
#include "sphere_ceiling.hpp"
#include "sphere_upper.hpp"
#include "sphere_floor_recovery.hpp"
#include "sphere_joint_ground.hpp"
// Structural REW: distributed, bidirectional corner tracks and independent
// horizontal/vertical edge-normal profiles. A straight edge constrains only
// its normal; it cannot invent a displacement along a featureless beam.
struct RewMatch {
    LocalMatch m;
    bool x=true,y=true;
};
static float rewMedian(std::vector<float> values){
    auto mid=values.begin()+values.size()/2;
    std::nth_element(values.begin(),mid,values.end());return *mid;
}
static float rewWrap(float x){
    while(x<0)x+=localW;while(x>=localW)x-=localW;return x;
}
static float rewDx(float x,float y){
    float d=x-y;while(d>localW/2)d-=localW;while(d<-localW/2)d+=localW;return d;
}
static std::vector<RewMatch> rewOverlapMatches(const std::vector<Frame>& frames,
        const std::function<void(const std::string&)>& report){
    const int n=int(frames.size());
    std::vector<ProjectedPatch> patches(n);
    for(int i=0;i<n;++i)patches[i]=projectedPatch(frames[i],nullptr,-1,true);
    std::vector<RewMatch> result;
    int tested=0,cornerCount=0,edgeCount=0;
    constexpr int cell=56;
    for(int a=0;a<n;++a)for(int b=a+1;b<n;++b){
        const auto& pa=patches[a];const auto& pb=patches[b];
        if(pa.high.empty()||pb.high.empty())continue;
        Rect overlap=pa.roi&pb.roi&Rect(0,24,localW+2*localPad,localH-48);
        if(overlap.area()<2400)continue;
        Mat aa,bb,valid;
        Rect ra(overlap.x-pa.roi.x,overlap.y-pa.roi.y,overlap.width,overlap.height);
        Rect rb(overlap.x-pb.roi.x,overlap.y-pb.roi.y,overlap.width,overlap.height);
        bitwise_and(pa.valid(ra),pb.valid(rb),valid);
        if(countNonZero(valid)<1300)continue;
        pa.high(ra).convertTo(aa,CV_8U,6.,128.);
        pb.high(rb).convertTo(bb,CV_8U,6.,128.);
        // Prevent the boundary of an invalid footprint from becoming a feature.
        aa.setTo(128,valid==0);bb.setTo(128,valid==0);
        ++tested;
        std::vector<Point2f> features,forward,backward;
        std::vector<RewMatch> candidates;
        for(int yy=0;yy<overlap.height;yy+=cell)for(int xx=0;xx<overlap.width;xx+=cell){
            Rect tile(xx,yy,std::min(cell,overlap.width-xx),std::min(cell,overlap.height-yy));
            if(tile.width<9||tile.height<9||countNonZero(valid(tile))<80)continue;
            std::vector<Point2f> points;
            goodFeaturesToTrack(aa(tile),points,14,.009,7.,valid(tile));
            for(auto p:points)features.push_back(p+Point2f(float(xx),float(yy)));
            // Up to two independent edge profiles per direction per tile.
            // Corners alone miss smooth columns, grout and ceiling beams.
            for(bool horizontal:{false,true}){
                std::vector<std::pair<float,Point>> keys;
                for(int y=tile.y+5;y<tile.br().y;y+=10)for(int x=tile.x+5;x<tile.br().x;x+=10){
                    Point p(x+overlap.x,y+overlap.y);
                    if(p.x<localPad||p.x>=localPad+localW||!valid.at<uchar>(y,x)||
                       !profileValid(pb,p,horizontal))continue;
                    float t=profileTexture(pa,p,horizontal);
                    if(t>2.5f)keys.push_back({t,p});
                }
                std::sort(keys.begin(),keys.end(),[](const auto& l,const auto& r){return l.first>r.first;});
                std::vector<Point> chosen;
                int tried=0;
                for(const auto& key:keys){
                    if(++tried>8)break;
                    bool close=false;for(auto p:chosen)if(norm(p-key.second)<18.)close=true;
                    if(close)continue;
                    Point q,back;float f1,f2;
                    if(!profileMatch(pa,pb,key.second,horizontal,q,f1)||
                       !profileMatch(pb,pa,q,horizontal,back,f2)||norm(back-key.second)>1.5)continue;
                    Point d=q-key.second;
                    candidates.push_back({{a,b,Point2f(float(key.second.x-localPad),float(key.second.y)),
                        Point2f(float(d.x),float(d.y)),.75f*std::min(f1,f2)},!horizontal,horizontal});
                    chosen.push_back(key.second);if(chosen.size()>=2)break;
                }
            }
        }
        if(!features.empty()){
            std::vector<uchar> ok,reverse;std::vector<float> error,reverseError;
            calcOpticalFlowPyrLK(aa,bb,features,forward,ok,error,Size(25,25),3);
            calcOpticalFlowPyrLK(bb,aa,forward,backward,reverse,reverseError,Size(25,25),3);
            for(size_t i=0;i<features.size();++i){
                if(!ok[i]||!reverse[i]||norm(backward[i]-features[i])>1.5f||
                   norm(forward[i]-features[i])>20.f||error[i]>32.f)continue;
                Point2f p=features[i]+Point2f(float(overlap.x-localPad),float(overlap.y));
                if(p.x<0||p.x>=localW)continue;
                int x=cvRound(forward[i].x),y=cvRound(forward[i].y);
                if(x<7||y<7||x>=valid.cols-7||y>=valid.rows-7||!valid.at<uchar>(y,x)||
                   features[i].x<7||features[i].y<7||features[i].x>=aa.cols-7||features[i].y>=aa.rows-7)continue;
                // Independently verify the actual matching image patches.
                Mat u,v;getRectSubPix(aa,Size(11,11),features[i],u);
                getRectSubPix(bb,Size(11,11),forward[i],v);
                Mat correlation;matchTemplate(u,v,correlation,TM_CCOEFF_NORMED);
                float c=correlation.at<float>(0,0);
                if(!std::isfinite(c)||c<.64f)continue;
                candidates.push_back({{a,b,p,forward[i]-features[i],c},true,true});
            }
        }
        // Different surfaces can have different motion: consensus is local,
        // not one translation for the whole overlap. Repeated patterns and
        // moving objects must have several independently verified neighbors.
        std::vector<RewMatch> kept;
        for(const auto& q:candidates){
            std::vector<float> dx,dy;
            for(const auto& k:candidates){
                if(&q==&k||std::abs(rewDx(q.m.p.x,k.m.p.x))>70.f||
                    std::abs(q.m.p.y-k.m.p.y)>70.f||norm(q.m.p-k.m.p)<7.f)continue;
                if(k.x)dx.push_back(k.m.d.x);if(k.y)dy.push_back(k.m.d.y);
            }
            if(q.x&&(dx.size()<2||std::abs(q.m.d.x-rewMedian(dx))>5.f))continue;
            if(q.y&&(dy.size()<2||std::abs(q.m.d.y-rewMedian(dy))>5.f))continue;
            kept.push_back(q);
        }
        if(kept.size()<8)continue;
        for(auto q:kept){if(q.x&&q.y)++cornerCount;else ++edgeCount;result.push_back(q);}
    }
    report("REW: "+std::to_string(cornerCount)+" corner tracks, "+std::to_string(edgeCount)+
        " edge normals across "+std::to_string(tested)+" spherical overlaps");
    return result;
}
static void applyRew(LocalAlignment& local,const std::vector<Frame>& frames,const std::function<void(const std::string&)>& report){
    const auto distributed=rewOverlapMatches(frames,report);
    const int n=int(local.field.size()),gw=localW/localStep,gh=localH/localStep+1;
    int fitted=0;
    local.rewApplied.assign(n,0);
    int corners=0,edges=0;for(const auto& q:distributed){if(q.x&&q.y)++corners;else ++edges;}
    // Fit independent TPS components so an edge normal never anchors its
    // unknown tangential displacement. Use a wrapped local chart per image.
    for(int id=0;id<n;++id){
        double sinX=0,cosX=0;int total=0;
        for(const auto& q:distributed)if(q.m.a==id||q.m.b==id){
            double angle=(q.m.p.x+q.m.d.x*.5f)*2.*CV_PI/localW;
            sinX+=std::sin(angle);cosX+=std::cos(angle);++total;
        }
        if(total<12)continue;
        float center=rewWrap(float(std::atan2(sinX,cosX)*localW/(2.*CV_PI)));
        Mat field=Mat::zeros(gh,gw,CV_32FC2);
        bool any=false;
        for(int axis=0;axis<2;++axis){
            struct Observation{Point2f p;double d,w;};
            std::array<std::vector<Observation>,192> bins;
            for(const auto& q:distributed){
                const auto& m=q.m;
                if((m.a!=id&&m.b!=id)||(axis==0?!q.x:!q.y))continue;
                Point2f p=m.p+m.d*.5f;p.x=rewDx(p.x,center)+localW*.5f;
                int bx=std::clamp(int(p.x*16/localW),0,15),by=std::clamp(int(p.y*12/localH),0,11);
                double d=(axis==0?m.d.x:m.d.y)*.5*(m.a==id?-1.:1.);
                bins[by*16+bx].push_back({p,d,m.confidence});
            }
            std::vector<Observation> points;int occupied=0;
            for(auto& bin:bins){
                if(!bin.empty())++occupied;
                std::sort(bin.begin(),bin.end(),[](const auto& a,const auto& b){return a.w>b.w;});
                std::vector<Point2f> chosen;
                for(const auto& p:bin){
                    bool close=false;for(auto v:chosen)if(norm(v-p.p)<9.)close=true;
                    if(close)continue;
                    points.push_back(p);chosen.push_back(p.p);if(chosen.size()>=4)break;
                }
            }
            if(points.size()<10||occupied<3)continue;
            const int k=int(points.size());
            Mat A=Mat::zeros(k+3,k+3,CV_64F),B=Mat::zeros(k+3,1,CV_64F);
            auto kernel=[](double r2){return r2<1e-10?0.:.5*r2*std::log(r2);};
            for(int i=0;i<k;++i){
                double x=points[i].p.x/localW,y=points[i].p.y/localH;
                for(int j=0;j<k;++j){
                    double dx=x-points[j].p.x/localW,dy=y-points[j].p.y/localH;
                    A.at<double>(i,j)=kernel(dx*dx+dy*dy);
                }
                A.at<double>(i,i)+=.0015/std::max(.3,points[i].w);
                A.at<double>(i,k)=A.at<double>(k,i)=1.;
                A.at<double>(i,k+1)=A.at<double>(k+1,i)=x;
                A.at<double>(i,k+2)=A.at<double>(k+2,i)=y;
                B.at<double>(i)=points[i].d;
            }
            Mat coefficients;
            if(!cv::solve(A,B,coefficients,DECOMP_SVD)||!checkRange(coefficients))continue;
            for(int gy=0;gy<gh;++gy)for(int gx=0;gx<gw;++gx){
                double x=(rewDx(float(gx*localStep),center)+localW*.5f)/localW,y=double(gy*localStep)/localH;
                double d=coefficients.at<double>(k)+coefficients.at<double>(k+1)*x+coefficients.at<double>(k+2)*y;
                double nearest=1e12;
                for(int i=0;i<k;++i){
                    double u=x-points[i].p.x/localW,v=y-points[i].p.y/localH,r2=u*u+v*v;
                    nearest=std::min(nearest,r2);d+=coefficients.at<double>(i)*kernel(r2);
                }
                double support=std::clamp((.105-std::sqrt(nearest))/.065,0.,1.);
                field.at<Vec2f>(gy,gx)[axis]=float(std::clamp(d,-12.,12.)*support);
            }
            any=true;
        }
        if(any){local.field[id]=field;local.rewApplied[id]=1;++fitted;}
    }
    // Jointly reconcile overlapping views, rather than independently asking
    // each frame to move halfway toward every neighbor. Damped residual
    // updates use only observed axes and a compact, bounded support radius.
    for(int pass=0;pass<3;++pass){
        std::vector<Mat> delta(n),weights(n);
        for(int i=0;i<n;++i){delta[i]=Mat::zeros(gh,gw,CV_32FC2);weights[i]=Mat::zeros(gh,gw,CV_32FC2);}
        for(const auto& q:distributed){
            const auto& m=q.m;Point2f p=m.p+m.d*.5f;
            Vec2f a=local.baseOffset(m.a,p.x,p.y),b=local.baseOffset(m.b,p.x,p.y);
            Vec2f residual=Vec2f(m.d.x,m.d.y)-(b-a);
            if(norm(residual)>15.f)continue;
            int cx=int(std::floor(p.x/localStep)),cy=int(std::floor(p.y/localStep));
            for(int oy=-3;oy<=3;++oy)for(int ox=-3;ox<=3;++ox){
                int y=cy+oy;if(y<0||y>=gh)continue;int x=(cx+ox+gw)%gw;
                float dx=rewDx(x*localStep,p.x),dy=y*localStep-p.y;
                float w=smooth((42.f-std::sqrt(dx*dx+dy*dy))/34.f)*m.confidence;
                for(int axis=0;axis<2;++axis){
                    if(axis==0?!q.x:!q.y)continue;
                    float r=std::clamp(residual[axis],-4.f,4.f);
                    delta[m.a].at<Vec2f>(y,x)[axis]-=w*r;delta[m.b].at<Vec2f>(y,x)[axis]+=w*r;
                    weights[m.a].at<Vec2f>(y,x)[axis]+=w;weights[m.b].at<Vec2f>(y,x)[axis]+=w;
                }
            }
        }
        for(int i=0;i<n;++i)if(local.rewApplied[i])
            for(int y=0;y<gh;++y)for(int x=0;x<gw;++x)for(int axis=0;axis<2;++axis){
                float& d=local.field[i].at<Vec2f>(y,x)[axis];
                d=std::clamp(d+.28f*delta[i].at<Vec2f>(y,x)[axis]/(2.f+weights[i].at<Vec2f>(y,x)[axis]),-12.f,12.f);
            }
    }
    // Suppress sharp changes in the displacement gradient, including at
    // the longitude seam. This preserves straight structures and prevents
    // a single uncertain observation from locally folding the projection.
    for(int id=0;id<n;++id)if(local.rewApplied[id]){
        for(int pass=0;pass<2;++pass){
            const Mat previous=local.field[id].clone();
            for(int y=0;y<gh;++y)for(int x=0;x<gw;++x){
                Vec2f d=previous.at<Vec2f>(y,x),sum(0,0);
                for(Point p:{Point((x+gw-1)%gw,y),Point((x+1)%gw,y),
                    Point(x,std::max(0,y-1)),Point(x,std::min(gh-1,y+1))})
                    sum+=previous.at<Vec2f>(p.y,p.x);
                Vec2f mean=sum*.25f;
                Vec2f change=d-mean;
                double magnitude=norm(change);
                if(magnitude>1.5)change*=float(1.5/magnitude);
                local.field[id].at<Vec2f>(y,x)=mean+change*.8f;
            }
        }
    }
    // Diagnostics distinguish actual REW evidence from legacy seam tracks.
    local.rewCorners=corners;local.rewEdges=edges;local.rewFitted=fitted;
    double before=0,after=0;int axes=0;
    for(const auto& q:distributed){
        const auto& m=q.m;auto p=m.p+m.d*.5f;
        Vec2f d=local.baseOffset(m.b,p.x,p.y)-local.baseOffset(m.a,p.x,p.y);
        for(int axis=0;axis<2;++axis)if(axis==0?q.x:q.y){
            float target=axis==0?m.d.x:m.d.y;
            before+=std::abs(target);after+=std::abs(target-d[axis]);++axes;
        }
    }
    local.rewErrorBefore=axes?before/axes:0;local.rewErrorAfter=axes?after/axes:0;
    report("REW: fitted "+std::to_string(fitted)+"/"+std::to_string(n)+" images; mean measured residual "+
        std::to_string(local.rewErrorBefore)+" -> "+std::to_string(local.rewErrorAfter)+" px");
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
inline Vec3f finalHighlight(const Vec3f& raw,const Vec3f& adjusted,bool independent){
    auto baseline=protectHighlights(raw,adjusted);
    if(!independent)return baseline;
    // An exact 8-bit clipping threshold created false contours in red
    // illumination: nearly identical 254/255 pixels got different math.
    // Transition smoothly to independent channel headroom for bright,
    // chromatic pixels. Neutral highlights retain the original shoulder.
    float range=peak(raw)-std::min({raw[0],raw[1],raw[2]});
    float w=smooth((peak(raw)-210.f)/37.f)*smooth((range-45.f)/90.f);
    return baseline*(1.f-w)+sphere_color::clippedCorrection(raw,adjusted)*w;
}
inline Vec3f finalColor(const Vec3f& raw,const Vec3f& gain,bool independent=true){return finalHighlight(raw,raw.mul(gain),independent);}
struct LocalColour {std::vector<std::array<Mat,3>> fields;std::string diagnostics="{}";};
inline Vec3f localGain(const LocalColour& plan,const std::vector<Frame>& frames,const std::vector<Vec3f>& gains,const Sample& p){
    auto g=gains[p.index];if(plan.fields.empty())return g;
    auto& f=frames[p.index];Point2f q(p.x*f.invW,p.y*f.invH);
    for(int c=0;c<3;++c)if(!plan.fields[p.index][c].empty())g[c]*=sphere_color::localSample(plan.fields[p.index][c],q);
    return g;
}
inline LocalColour localColour(const std::vector<Frame>& frames,const std::vector<Vec3f>& gains,const std::vector<AlignmentLink>& links){
    LocalColour out;out.fields.resize(frames.size());std::ostringstream d;d<<"[";bool first=true;
    for(int i=0;i<int(frames.size());++i){
        if(frames[i].registrationPriority!=1)continue;
        std::vector<sphere_color::LocalObservation> obs[3];
        for(auto& p:links){
            int j=p.a==i?p.b:p.b==i?p.a:-1;if(j<0||frames[j].registrationPriority!=2||p.points.size()<8)continue;
            for(auto t:p.points){
                Point2f at=p.a==i?t.first:t.second,ref=p.a==i?t.second:t.first;
                auto a=finalColor(matchedPatch(frames[i],at),gains[i]),b=finalColor(matchedPatch(frames[j],ref),gains[j]);
                for(int c=0;c<3;++c)if(a[c]>=14&&a[c]<=247&&b[c]>=14&&b[c]<=247){
                    float r=std::log(b[c]/a[c]);if(std::abs(r)<.65f)obs[c].push_back({at,r});
                }
            }
        }
        if(!first)d<<",";first=false;d<<"{\"frame\":"<<frames[i].target<<",\"channelsBGR\":[";
        for(int c=0;c<3;++c){
            auto f=sphere_color::fitLocal(obs[c]);out.fields[i][c]=f.gain;
            if(c)d<<",";d<<"{\"observations\":"<<obs[c].size()<<",\"held\":"<<f.held<<",\"before\":"<<f.before<<",\"after\":"<<f.after<<",\"accepted\":"<<(!f.gain.empty()?"true":"false")<<"}";
        }
        d<<"]}";
    }
    d<<"]";out.diagnostics=d.str();return out;
}
struct HighlightStats {long long sourceClipped=0,predictedClipped=0,newlyClipped=0,protectedPixels=0;};
struct Result {
    // Keep mapped output storage alive until the native encoder finishes.
    std::vector<std::shared_ptr<panorama_resolution::MappedMat>> backing;
    int chartWidth=0,chartHeight=0;
    panorama_crop::Crop viewport;
    std::vector<cv::Size> nativeSourceSizes;
    Mat image,mask,ownership,sceneRepair,nadirRepair; nadir_cleanup::Plan nadir;std::vector<int> supported,selected,fallback;std::vector<Vec3f> gains;LocalAlignment local;SubjectPlan subjects;ceiling::Plan overhead;upper::Plan sharedUpper,sharedLower;std::string highlightDiagnostics="{}",photometricDiagnostics="{}",regionDiagnostics="{}",localColourDiagnostics="{}"; long long subjectBlendExcluded=0,regionalSelected=0;int seamMoved=0,groundPathMoved=0,groundPaths=0,naturalGraphCuts=0,naturalSeamChanged=0;double groundCostBefore=0,groundCostAfter=0;};
// Measure the actual selected pixels, after all geometry and subject
// ownership decisions. The correction is only a tiny, common-coordinate
// patch inside a previously accepted narrow-overlap ground repair.
static visible_shape::Strip visibleShapeStrip(const Result& result,const NarrowWarp& warp){
    visible_shape::Strip s;s.cx=warp.x;s.left=warp.x-94;s.top=warp.top-28;
    s.w=565;s.h=int(std::ceil(warp.bottom-warp.top+75))*3+1;
    const int w=result.image.cols,h=result.image.rows;
    const size_t count=size_t(s.w)*s.h;
    std::vector<Vec3f> colors(count,Vec3f(0,0,0));s.owner.assign(count,-1);
    for(auto& g:s.grad)g.assign(count,0);
    for(int j=0;j<s.h;++j)for(int i=0;i<s.w;++i){
        float u=s.left+i*visible_shape::step,v=s.top+j*visible_shape::step;
        float x=(u+.5f)*w/localW-.5f,y=(v+.5f)*h/localH-.5f;
        if(y<0||y>=h-1)continue;
        int x0=int(std::floor(x)),y0=int(std::floor(y));float fx=x-x0,fy=y-y0;
        x0=(x0%w+w)%w;int x1=(x0+1)%w,y1=y0+1;
        if(!result.mask.at<uchar>(y0,x0)||!result.mask.at<uchar>(y0,x1)||
           !result.mask.at<uchar>(y1,x0)||!result.mask.at<uchar>(y1,x1))continue;
        const int q=(fx<.5f?x0:x1),r=(fy<.5f?y0:y1);
        int owner=int(result.ownership.at<ushort>(r,q))-1;if(owner<0)continue;
        const Vec3f c00=result.image.at<Vec3b>(y0,x0),c01=result.image.at<Vec3b>(y0,x1);
        const Vec3f c10=result.image.at<Vec3b>(y1,x0),c11=result.image.at<Vec3b>(y1,x1);
        const Vec3f c=(c00*(1-fx)+c01*fx)*(1-fy)+(c10*(1-fx)+c11*fx)*fy;
        size_t k=size_t(j)*s.w+i;s.owner[k]=owner;
        colors[k]=Vec3f(luminance(c),c[2]-c[0],c[1]-.5f*(c[0]+c[2]));
    }
    for(int j=2;j<s.h-2;++j)for(int i=0;i<s.w;++i){
        size_t k=size_t(j)*s.w+i,lo=k-2*s.w,hi=k+2*s.w;
        if(s.owner[k]<0||s.owner[lo]<0||s.owner[hi]<0){s.owner[k]=-1;continue;}
        Vec3f d=colors[hi]-colors[lo];for(int l=0;l<3;++l)s.grad[l][k]=d[l];
    }
    for(int i=0;i<2*s.w;++i){s.owner[i]=-1;s.owner[count-1-i]=-1;}
    return s;
}
static void refineVisibleNarrowShape(Result& result,const std::function<void(const std::string&)>& report){
    const int w=result.image.cols,h=result.image.rows;
    int applied=0;std::ostringstream json;json<<"{\"pairs\":[";bool comma=false;
    for(const auto& warp:result.local.narrowWarps){
        // Only narrow, line-validated ground seams. No global mesh pass.
        auto strip=visibleShapeStrip(result,warp);
        auto c=visible_shape::estimate(strip,warp.top,warp.bottom,warp.a,warp.b);
        const char* reason=c.accepted?"rejected_safety":"no_coherent_rendered_band";
        int changed=0;float before=0,after=0;
        if(c.accepted){
            struct Edit {int x,y;Vec3b oldColor,newColor;ushort oldOwner,newOwner;};
            std::vector<Edit> edits;bool safe=true;
            auto protectedPixel=[&](int x,int y){
                if(!result.sceneRepair.empty()&&result.sceneRepair.at<uchar>(y,x))return true;
                if(!result.nadirRepair.empty()&&result.nadirRepair.at<uchar>(y,x))return true;
                const auto& m=result.subjects.labels;
                if(!m.empty()&&m.at<short>(std::min(m.rows-1,y*m.rows/h),std::min(m.cols-1,x*m.cols/w))>=0)return true;
                return false;
            };
            int xmin=int(std::floor((warp.x-c.lw+.5f)*w/localW-.5f));
            int xmax=int(std::ceil((warp.x+c.rw+.5f)*w/localW-.5f));
            // Iterate only the local support, including periodic longitude.
            for(int xi=xmin;xi<=xmax&&safe;++xi){
                float dx=(xi+.5f)*localW/w-.5f-warp.x;
                int x=(xi%w+w)%w;
                float cy=visible_shape::lineY(c.a,c.b,dx),half=c.gap*.5f+23;
                int ymin=std::max(1,int(std::floor((cy-half+.5f)*h/localH-.5f)));
                int ymax=std::min(h-2,int(std::ceil((cy+half+.5f)*h/localH-.5f)));
                for(int y=ymin;y<=ymax;++y){
                    float v=(y+.5f)*localH/h-.5f;
                    float d=c.displacement(dx,v)*h/localH;
                    if(std::abs(d)<.08f)continue;
                    float sy=y+d;int lo=int(std::floor(sy)),hi=lo+1;
                    if(lo<0||hi>=h||!result.mask.at<uchar>(y,x)||!result.mask.at<uchar>(lo,x)||!result.mask.at<uchar>(hi,x)||
                        protectedPixel(x,y)||protectedPixel(x,lo)||protectedPixel(x,hi)){safe=false;break;}
                    float f=sy-lo;
                    Vec3f rgb=Vec3f(result.image.at<Vec3b>(lo,x))*(1-f)+Vec3f(result.image.at<Vec3b>(hi,x))*f;
                    Vec3b col(saturate_cast<uchar>(rgb[0]),saturate_cast<uchar>(rgb[1]),saturate_cast<uchar>(rgb[2]));
                    ushort own=result.ownership.at<ushort>(f<.5f?lo:hi,x);
                    if(!own){safe=false;break;}
                    edits.push_back({x,y,result.image.at<Vec3b>(y,x),col,result.ownership.at<ushort>(y,x),own});
                }
            }
            // Hard upper bound: a successful whole sphere remains unchanged
            // outside this sub-percent local patch. No missing pixel is filled.
            if(safe&&!edits.empty()&&edits.size()<result.image.total()/120){
                for(const auto& e:edits){result.image.at<Vec3b>(e.y,e.x)=e.newColor;result.ownership.at<ushort>(e.y,e.x)=e.newOwner;}
                auto rendered=visibleShapeStrip(result,warp);
                if(visible_shape::verify(rendered,c,before,after)){
                    ++applied;changed=int(edits.size());reason="verified_rendered_edges";
                }else{
                    for(const auto& e:edits){result.image.at<Vec3b>(e.y,e.x)=e.oldColor;result.ownership.at<ushort>(e.y,e.x)=e.oldOwner;}
                    reason="rendered_holdout_not_improved";
                }
            }
        }
        if(comma)json<<",";comma=true;
        json<<"{\"a\":"<<warp.a<<",\"b\":"<<warp.b<<",\"x\":"<<warp.x<<",\"tracks\":"<<c.tracks
            <<",\"bands\":"<<c.pairs<<",\"accepted\":"<<(changed?"true":"false")<<",\"reason\":\""<<reason<<"\""
            <<",\"shift\":"<<c.shift<<",\"left\":"<<c.lw<<",\"right\":"<<c.rw<<",\"bandCenter\":"<<c.y
            <<",\"predictedBefore\":"<<c.heldBefore<<",\"predictedAfter\":"<<c.heldAfter
            <<",\"measuredBefore\":"<<before<<",\"measuredAfter\":"<<after<<",\"changedPixels\":"<<changed<<"}";
    }
    json<<"],\"applied\":"<<applied<<"}";result.local.visibleShapeDiagnostics=json.str();
    if(applied)report("REW: verified "+std::to_string(applied)+" final visible seam shape correction");
}

// Evaluate the natural seam graph against the actual primary-renderer
// source samples, after its existing local flow and line corrections.
// Never change an already validated plane, pole or unrelated scene region.
static sphere_scene::Seams naturalSeamPass(const std::vector<Frame>& frames,const LocalAlignment& local,
        const std::vector<Vec3f>& gains,const Mat& labels){
    const int n=int(frames.size()),w=labels.cols,h=labels.rows;
    Mat band(h,w,CV_8U,Scalar(0));Rays rays(w,h);
    for(int y=1;y<h-1;++y)for(int x=0;x<w;++x){
        int a=labels.at<short>(y,x);
        if(a<0||frames[a].naturalProtected)continue;
        for(Point p:{Point((x+w-1)%w,y),Point((x+1)%w,y),Point(x,y-1),Point(x,y+1)}){
            int b=labels.at<short>(p);
            if(b>=0&&b!=a&&!frames[b].naturalProtected){band.at<uchar>(y,x)=255;break;}
        }
    }
    if(!countNonZero(band))return {};
    // Dilation wraps at longitude 0. Chart borders are not new seams.
    Mat padded;copyMakeBorder(band,padded,0,0,8,8,BORDER_WRAP);
    dilate(padded,padded,getStructuringElement(MORPH_RECT,Size(15,15)));
    band=padded(Rect(8,0,w,h)).clone();
    std::vector<sphere_scene::Layer> layers(n);
    Mat eligible(h,w,CV_8U,Scalar(0));
    std::vector<Mat> gradients(n);
    for(int i=0;i<n;++i){
        auto& l=layers[i];l.verified=true;l.rank=Mat(h,w,CV_8U,Scalar(0));
        l.color=Mat(h,w,CV_8UC3,Scalar(0,0,0));l.edge=Mat(h,w,CV_8U,Scalar(0));
        Mat gray,gx,gy;cvtColor(*frames[i].image,gray,COLOR_BGR2GRAY);
        Sobel(gray,gx,CV_32F,1,0,3,.25);Sobel(gray,gy,CV_32F,0,1,3,.25);magnitude(gx,gy,gradients[i]);
    }
    parallel_for_(Range(0,h),[&](const Range& rr){
        for(int y=rr.start;y<rr.end;++y)for(int x=0;x<w;++x){
            if(!band.at<uchar>(y,x))continue;
            int owner=labels.at<short>(y,x);if(owner<0||frames[owner].naturalProtected)continue;
            auto ray=rays.ray(x,y);int natural=0,validCount=0;bool ownerNatural=false;
            for(int i=0;i<n;++i){
                if(frames[i].naturalProtected)continue;
                float sx,sy,score;
                if(!projectLocal(frames[i],i,local,ray,(x+.5f)*localW/w-.5f,(y+.5f)*localH/h-.5f,sx,sy,score))continue;
                auto c=adjustColor(color(frames[i],{i,sx,sy,score}),gains[i]);
                Vec3b v(saturate_cast<uchar>(c[0]),saturate_cast<uchar>(c[1]),saturate_cast<uchar>(c[2]));
                auto& l=layers[i];l.rank.at<uchar>(y,x)=uchar(128+int(std::clamp(score,0.f,.5f)*250.f));
                l.color.at<Vec3b>(y,x)=v;l.edge.at<uchar>(y,x)=saturate_cast<uchar>(
                    gradients[i].at<float>(std::clamp(cvRound(sy),0,gradients[i].rows-1),std::clamp(cvRound(sx),0,gradients[i].cols-1))*3.f);
                // Real green vegetation, blue sky/water. Neutral indoor
                // walls, bright white ceilings and paving are not evidence.
                bool evidence=(v[0]>v[2]+15&&v[0]>v[1]+4&&v[1]>v[2]+4)||
                    (v[1]>v[0]+10&&v[1]>v[2]-5&&v[2]>v[0]+4);
                ++validCount;natural+=evidence;if(i==owner)ownerNatural=evidence;
            }
            if(ownerNatural&&natural>=2&&validCount>=2&&layers[owner].rank.at<uchar>(y,x))
                eligible.at<uchar>(y,x)=255;
        }
    });
    return sphere_scene::refineSeededSeams(layers,labels,eligible);
}

// Late regional registration operates against the actual composed geometry
// (including REW and ceiling/floor corrections), never the initial pose.
struct RegionalPlan {
    std::vector<std::vector<sphere_region::Fit>> regions;
    std::vector<sphere_coherent::Fit> coherent;
    std::vector<Mat> foreground;
    std::vector<sphere_joint_fg::Plan> jointForeground;
    int tested=0,accepted=0,sourceCount=0;std::string diagnostics="{}";
};
inline bool regionalSample(const Frame& f,const std::vector<sphere_region::Fit>& regions,const Vec3f& ray,Sample& p,const sphere_coherent::Fit* coherent=nullptr){
    if(coherent&&coherent->accepted){
        auto h=f.original*ray;if(h[2]<=1e-7f)return false;
        Point2f q(h[0]/h[2]*f.invW,h[1]/h[2]*f.invH),actual;
        // No competing local patches across an object once its coherent
        // mapping is validated. Outside its footprint retain gap fallback.
        if(!coherent->inverse(q,actual))return false;
        const float edge=std::min({actual.x,actual.y,1-actual.x,1-actual.y});
        p.x=actual.x/f.invW;p.y=actual.y/f.invH;p.score=edge+.08f;
        p.regional=true;p.coherent=true;return true;
    }
    if(regions.empty())return false;
    auto h=f.original*ray;if(h[2]<=1e-7f)return false;
    Point2f nominal(h[0]/h[2]*f.invW,h[1]/h[2]*f.invH),best;bool found=false;float trust=0;
    for(auto& r:regions){Point2f q;if(!r.map(nominal,q))continue;
        if(found&&norm(q-best)>.025f)return false; // incompatible depths
        const float quality=r.good/(.003f+r.after);
        if(!found||quality>trust){best=q;trust=quality;found=true;}
    }
    if(!found)return false;
    p.x=best.x/f.invW;p.y=best.y/f.invH;p.score=std::min({best.x,best.y,1-best.x,1-best.y})-.035f;p.regional=true;
    return true;
}
template<class Projector>
static bool anchorRay(const Frame& f,int id,Point2f ref,Projector projectFinal,Vec3f& ray){
    Matx33d P;for(int k=0;k<9;++k)P.val[k]=f.projection.val[k];
    if(std::abs(determinant(Mat(P)))<1e-9)return false;
    auto r=P.inv()*Vec3d(ref.x/f.invW,ref.y/f.invH,1.);
    if(norm(r)<1e-8)return false;r*=1./norm(r);
    float u=float((std::atan2(r[0],r[2])+CV_PI)*localW/(2.*CV_PI)-.5);
    float v=float(std::acos(std::clamp(-r[1],-1.,1.))*localH/CV_PI-.5);
    auto evaluate=[&](float x,float y,Point2f& q){
        Sample p{id};if(!projectFinal(id,localRay(x,y),x,y,p))return false;
        q={p.x*f.invW,p.y*f.invH};return true;
    };
    for(int k=0;k<8;++k){
        Point2f q,dx,dy;if(!evaluate(u,v,q))return false;
        auto e=ref-q;if(norm(e)<.002f){ray=localRay(u,v);return true;}
        if(!evaluate(u+1,v,dx)||!evaluate(u,v+1,dy))return false;
        dx-=q;dy-=q;float det=dx.cross(dy);if(std::abs(det)<1e-9f)return false;
        u+=std::clamp(float(e.cross(dy)/det),-32.f,32.f);v+=std::clamp(float(dx.cross(e)/det),-32.f,32.f);
        if(v<0||v>=localH)return false;
        while(u<0)u+=localW;while(u>=localW)u-=localW;
    }
    Point2f q;if(!evaluate(u,v,q)||norm(ref-q)>.0035f)return false;ray=localRay(u,v);return true;
}
// A near object's upper part can belong to two different exposures, even
// when the ceiling has excellent matches. Search those overlaps separately.
static sphere_joint_fg::Plan jointForegroundPlan(const std::vector<Frame>& frames,const std::vector<Mat>& depth,
        int i,const sphere_coherent::Fit& fit,const std::vector<std::pair<int,std::vector<sphere_region::Observation>>>& groups){
    using namespace sphere_joint_fg;
    Plan empty;if(groups.size()<2||std::hypot(fit.a,fit.b)>.89f)return empty;
    auto input=[&](int j){Matx33d P;for(int k=0;k<9;++k)P.val[k]=frames[j].original.val[k];return Input{j,frames[j].image,&depth[j],P};};
    auto low=input(i);auto inv=low.projection.inv()*pixels(low);
    std::vector<std::pair<double,int>> nearby;
    for(int j=0;j<int(frames.size());++j){
        if(j==i||frames[j].target<9||frames[j].target>18||frames[j].registrationPriority!=2||depth[j].empty())continue;
        auto q=input(j);auto P=q.projection*inv;double score=0;
        for(int y=0;y<=10;++y)for(int x=0;x<=10;++x){
            auto r=P*Vec3d(.05+.09*x,-.26+.056*y,1.);
            if(r[2]<=0)continue;double u=r[0]/r[2]*frames[j].invW,v=r[1]/r[2]*frames[j].invH;
            score+=std::max(0.,std::min({u,v,1-u,1-v}));
        }
        if(score>2.0)nearby.emplace_back(score,j);
    }
    std::sort(nearby.begin(),nearby.end(),[](auto a,auto b){return a.first>b.first;});
    if(nearby.size()<2)return empty;
    // The two strongest angular overlaps are enough for a joint foreground
    // test; no unbounded pairwise SIFT search on the phone.
    std::vector<Input> candidates{input(nearby[0].second),input(nearby[1].second)};
    std::vector<Pair> tracks;for(auto& g:groups)for(auto o:g.second)tracks.push_back({o.actual,o.at,1.});
    auto T=normToPhys(fit.aspect);auto M=T.inv()*Matx33d(fit.a,-fit.b,fit.dx,fit.b,fit.a,fit.dy,0,0,1)*T;
    auto plan=solve(low,candidates,tracks,M);
    if(plan.accepted)for(auto& g:groups)if(g.first>=0&&g.first<int(depth.size())&&!depth[g.first].empty()){
        std::vector<Pair> side;for(auto o:g.second)side.push_back({o.actual,o.at,1.});addSide(plan,low,input(g.first),side);
    }
    return plan;
}
inline bool jointSample(const RegionalPlan& regional,const std::vector<Frame>& frames,int i,const Vec3f& ray,Sample& p,bool fallback=false){
    for(auto& plan:regional.jointForeground){Point2f uv;if(!plan.sample(i,ray,uv,fallback))continue;
        p={i,uv.x/frames[i].invW,uv.y/frames[i].invH,std::min({uv.x,uv.y,1-uv.x,1-uv.y})+.08f,true,true,true};return true;}
    return false;
}
inline int jointOwner(const RegionalPlan& regional,const Vec3f& ray){
    for(auto& plan:regional.jointForeground){int i=plan.preferred(ray);if(i>=0)return i;}return -1;
}
inline bool jointMainContext(const RegionalPlan& regional,int i,const Vec3f& ray){
    for(auto& plan:regional.jointForeground){Point2d q;if(plan.hasMain(i)&&plan.chartPoint(ray,q))return true;}return false;
}
inline bool jointOld(const RegionalPlan& regional,int i,const Vec3f& ray){
    for(auto& plan:regional.jointForeground)if(plan.duplicate(i,ray))return true;return false;
}
template<class Projector>
static RegionalPlan lateRegions(const std::vector<Frame>& frames,const std::vector<AlignmentLink>& links,
        Projector projector,const std::vector<Mat>& depth){
    RegionalPlan out;out.regions.resize(frames.size());out.coherent.resize(frames.size());out.foreground.resize(frames.size());std::ostringstream details;details<<"[";bool first=true;
    for(size_t i=0;i<frames.size();++i){
        auto& frame=frames[i];if(frame.registrationPriority!=1||frame.ground||frame.jointGround||frame.target==0||frame.target==27||
            (frame.naturalProtected&&frame.target>=19))continue;
        std::vector<sphere_region::Observation> pooled;
        std::vector<std::vector<sphere_region::Observation>> coherentGroups,rawGroups;
        std::vector<int> coherentAnchors;
        auto add=[&](const std::vector<sphere_region::Observation>& obs,int anchor){
            if(obs.size()<7)return;
            ++out.tested;auto regions=sphere_region::groups(obs,true);
            if(!first)details<<",";first=false;
            details<<"{\"frame\":"<<frame.target<<",\"anchor\":"<<anchor<<",\"tracks\":"<<obs.size()<<",\"accepted\":"<<regions.size();
            if(anchor>=0&&!regions.empty()){
                std::vector<sphere_region::Observation> support;
                for(auto o:obs)for(auto& r:regions){
                    if(norm(r.model.map(o.at)-o.actual)<.015f){support.push_back(o);break;}
                }
                if(support.size()>=12)coherentGroups.push_back(std::move(support));
            }
            details<<",\"fits\":[";bool a=true;
            for(auto& r:regions){
                if(!a)details<<",";a=false;details<<"{\"held\":"<<r.held<<",\"good\":"<<r.good<<",\"before\":"<<r.before<<",\"after\":"<<r.after<<"}";
                // Group-specific model remains local; never change the
                // camera, verified source, pole or unsupported ray.
                out.regions[i].push_back(std::move(r));++out.accepted;
            }
            details<<"]}";
        };
        for(auto& e:links){
            int j=e.a==int(i)?e.b:e.b==int(i)?e.a:-1;
            if(j<0||j>=int(frames.size())||frames[j].registrationPriority!=2||e.points.size()<7)continue;
            auto& anchor=frames[j];std::vector<sphere_region::Observation> obs,direct;
            auto invAnchor=anchor.original.inv();
            for(auto t:e.points){
                auto actual=e.a==int(i)?t.first:t.second,ref=e.a==int(i)?t.second:t.first;
                if(frame.target>=1&&frame.target<=8&&anchor.target>=1&&anchor.target<=8&&!anchor.ground&&!anchor.jointGround){
                    auto h=frame.original*(invAnchor*Vec3f(ref.x/anchor.invW,ref.y/anchor.invH,1));
                    if(h[2]>1e-7f){
                        Point2f q(h[0]/h[2]*frame.invW,h[1]/h[2]*frame.invH);
                        direct.push_back({q,actual,q});
                    }
                }
                Vec3f ray;if(!anchorRay(anchor,j,ref,projector,ray))continue;
                auto h=frame.original*ray;if(h[2]<=1e-7f)continue;
                Point2f nominal(h[0]/h[2]*frame.invW,h[1]/h[2]*frame.invH),baseline=nominal;
                float u=float((std::atan2(ray[0],ray[2])+CV_PI)*localW/(2.*CV_PI)-.5);
                float v=float(std::acos(std::clamp(-double(ray[1]),-1.,1.))*localH/CV_PI-.5);
                Sample p{int(i)};if(projector(int(i),ray,u,v,p))baseline={p.x*frame.invW,p.y*frame.invH};
                obs.push_back({nominal,actual,baseline});
            }
            add(obs,frames[j].target);
            if(direct.size()>=12){
                auto fits=sphere_region::groups(direct,true);
                std::vector<sphere_region::Observation> supported;
                for(auto o:direct)for(auto& r:fits)if(norm(r.model.map(o.at)-o.actual)<.015f){supported.push_back(o);break;}
                if(supported.size()>=12){
                    rawGroups.push_back(std::move(supported));coherentAnchors.push_back(j);
                }
            }
            pooled.insert(pooled.end(),obs.begin(),obs.end());
        }
        // Use the opposing independently validated groups together. A
        // rotation-only or piecewise fit cannot repair apparent close-object
        // magnification caused by camera translation.
        if(frame.target>=1&&frame.target<=8&&depth.size()==frames.size()&&!depth[i].empty()){
            auto fit=sphere_coherent::fit(rawGroups,frame.invH/frame.invW);
            std::vector<std::pair<int,std::vector<sphere_region::Observation>>> independentGroups;
            // The pose-guided optical flow groups may align locally yet
            // contain repeated texture correspondences that bias the shared
            // apparent scale. Independently re-detect the two supported sides.
            // The ordinary graph may omit a photographed neighbour. If a
            // substantial residual is already measured, search the two sides
            // of its expected lower-ring overlap directly, even without a link.
            if(coherentAnchors.size()<2&&!pooled.empty()){
                std::vector<float> drift;for(auto o:pooled)drift.push_back(norm(o.actual-o.at));
                if(sphere_coherent::median(drift)>.045f){
                    auto inv=frame.original.inv();
                    std::vector<std::pair<float,int>> neighbours;
                    for(int j=0;j<int(frames.size());++j){
                        auto& a=frames[j];if(j==int(i)||a.target<1||a.target>8||a.registrationPriority!=2||a.ground||a.jointGround)continue;
                        if(std::find(coherentAnchors.begin(),coherentAnchors.end(),j)!=coherentAnchors.end())continue;
                        float coverage=0.f;for(int y=1;y<10;++y)for(int x=1;x<10;++x){
                            auto ray=inv*Vec3f(x/(10.f*frame.invW),y/(10.f*frame.invH),1.f);
                            float sx,sy,sc;if(project(a,ray,sx,sy,sc,true))coverage+=std::max(0.f,sc);
                        }
                        if(coverage>.25f)neighbours.push_back({coverage,j});
                    }
                    std::sort(neighbours.begin(),neighbours.end(),[](auto a,auto b){return a.first>b.first;});
                    for(auto e:neighbours)if(coherentAnchors.size()<2)coherentAnchors.push_back(e.second);
                }
            }
            if(coherentAnchors.size()>=2){
                std::vector<std::vector<sphere_region::Observation>> independentlyMatched;
                for(int j:coherentAnchors)try{
                    auto points=sphere_coherent::rectifyTracks(*frame.image,*frames[j].image,frame.original,frames[j].original);
                    if(points.size()>=15){independentGroups.emplace_back(j,points);independentlyMatched.push_back(std::move(points));}
                }catch(const cv::Exception&){}
                auto alternative=sphere_coherent::fit(independentlyMatched,frame.invH/frame.invW);
                if(alternative.accepted&&(!fit.accepted||alternative.after<fit.after*1.15f))fit=alternative;
            }
            if(!fit.accepted)fit=sphere_coherent::fit(coherentGroups,frame.invH/frame.invW);
            if(fit.accepted){
                if(independentGroups.size()>=2)try{
                    auto plan=jointForegroundPlan(frames,depth,int(i),fit,independentGroups);
                    if(!first)details<<",";first=false;
                    details<<"{\"frame\":"<<frame.target<<",\"jointForeground\":\""<<plan.status<<"\",\"upperTracks\":"<<plan.upperTracks
                           <<",\"upperHeld\":"<<plan.upperHeld<<",\"upperHeldErrorPx\":"<<plan.upperError
                           <<",\"bridgeProposals\":"<<plan.proposals<<",\"bridgeTracks\":"<<plan.lowerTracks
                           <<",\"bridgeHeld\":"<<plan.lowerHeld<<",\"sideAnchors\":"<<plan.sideAnchors<<"}";
                    if(plan.accepted){out.jointForeground.push_back(std::move(plan));++out.accepted;}
                }catch(const cv::Exception&){}
                // Adjacent middle-ring images may contain too few reliable
                // point tracks on a close object. Match their depth silhouette
                // in the candidate's physical chart, without using depth as
                // a camera distance or warping individual object parts.
                auto srcMask=sphere_coherent::mask(depth[i],true);
                auto srcStructure=sphere_coherent::structure(*frame.image);
                constexpr int side=270;constexpr float span=1.40f,offset=.20f;
                Mat rank=Mat::zeros(side,side,CV_32F),dm=rank.clone(),st=rank.clone();
                const auto inv=frame.original.inv();
                for(size_t k=0;k<frames.size();++k){
                    auto& a=frames[k];
                    if(a.target<9||a.target>18||a.registrationPriority!=2||depth[k].empty())continue;
                    auto m=sphere_coherent::mask(depth[k],false);if(m.empty())continue;
                    // Restrict expensive reference preprocessing to real
                    // overlapping fields of view.
                    Mat aStructure;bool prepared=false;
                    for(int y=0;y<side;++y)for(int x=0;x<side;++x){
                        Point2f q(float(x)/(side-1)*span-offset,float(y)/(side-1)*span-offset);
                        if(q.y>.62f)continue;
                        auto ray=inv*Vec3f(q.x/frame.invW,q.y/frame.invH,1);
                        float xx,yy,score;if(!project(a,ray,xx,yy,score,true))continue;
                        Point2f uv(xx*a.invW,yy*a.invH);
                        float r=std::min({uv.x,uv.y,1-uv.x,1-uv.y});
                        if(r<=rank.at<float>(y,x))continue;
                        if(!prepared){aStructure=sphere_coherent::structure(*a.image);prepared=true;}
                        rank.at<float>(y,x)=r;
                        dm.at<float>(y,x)=sphere_coherent::sample(m,uv);
                        st.at<float>(y,x)=sphere_coherent::sample(aStructure,uv);
                    }
                }
                auto ref=[&](Point2f q,float& d,float& g){
                    Point2f uv((q.x+offset)/span,(q.y+offset)/span);
                    if(sphere_coherent::sample(rank,uv)<.003f)return false;
                    d=sphere_coherent::sample(dm,uv);g=sphere_coherent::sample(st,uv);return true;
                };
                // Require independent silhouette evidence before extending a
                // correction beyond the actual feature-track hulls.
                if(sphere_coherent::refineSilhouette(fit,srcMask,srcStructure,ref)){
                    out.coherent[i]=fit;out.foreground[i]=srcMask;
                    if(!first)details<<",";first=false;
                    details<<"{\"frame\":"<<frame.target<<",\"coherent\":true,\"anchors\":"<<fit.anchors
                           <<",\"held\":"<<fit.held<<",\"before\":"<<fit.before<<",\"after\":"<<fit.after
                           <<",\"scale\":"<<std::hypot(fit.a,fit.b)<<",\"silhouetteBefore\":"<<fit.maskBefore
                           <<",\"silhouetteAfter\":"<<fit.maskAfter<<",\"parameters\":["<<fit.a<<","<<fit.b<<","<<fit.dx<<","<<fit.dy<<","<<fit.topX<<","<<fit.topY<<","<<fit.topScale<<"]}";
                    ++out.accepted;
                }else{
                    if(!first)details<<",";first=false;
                    details<<"{\"frame\":"<<frame.target<<",\"coherent\":false,\"reason\":\"silhouette_validation_rejected\",\"before\":"<<fit.before<<",\"after\":"<<fit.after<<"}";
                }
            }else if(rawGroups.size()>=2||coherentGroups.size()>=2){
                if(!first)details<<",";first=false;
                details<<"{\"frame\":"<<frame.target<<",\"coherent\":false,\"reason\":\"opposing_anchor_validation_rejected\",\"rawGroups\":"<<rawGroups.size()<<",\"finalGroups\":"<<coherentGroups.size()<<"}";
            }
        }
        // Multiple neighbours can corroborate a single physical patch when
        // each contributes too few features to solve it independently.
        if(!pooled.empty())add(pooled,-1);
        if(!out.regions[i].empty()){
            ++out.sourceCount;
            auto& r=out.regions[i];std::sort(r.begin(),r.end(),[](auto& a,auto& b){return a.good*a.box.area()>b.good*b.box.area();});
            if(r.size()>16)r.resize(16);
        }
    }
    details<<"]";std::ostringstream d;d<<"{\"testedGroups\":"<<out.tested<<",\"acceptedModels\":"<<out.accepted<<",\"sourceCount\":"<<out.sourceCount<<",\"groups\":"<<details.str()<<"}";out.diagnostics=d.str();return out;
}

static Result compose(const std::vector<Frame>& frames,int width,const std::string& subjectModel,const pole::Proposal& proposal,const pole::Proposal& lowerProposal,const std::function<void(const std::string&)>& report,bool useRew,const Mat& nadirDepth,bool nadirRequested,const panorama_resolution::Input* originals=nullptr,bool horizontalCrop=false,Vec3f chartGravity=Vec3f(0,0,0),const std::vector<AlignmentLink>& alignmentLinks={},const std::vector<Mat>& depth={}){
    int height=width/2;const int n=static_cast<int>(frames.size());Result result;
    result.supported.assign(n,0);result.selected.assign(n,0);result.fallback.assign(n,0);
    report("OpenCV: estimating provisional source gains for seam and structure tests");
    // Keep the validated Build 230 middle/ceiling registration and exposure.
    // New joint floor geometry must not seed a second independent floor warp.
    const bool joint=std::any_of(frames.begin(),frames.end(),[](const Frame& f){return f.jointGround;});
    auto baseline=frames;for(auto& f:baseline)f.jointGround=false;
    result.gains=exposure(baseline);
    if(joint)joint_ground::pole_lines::balance(frames,result.gains);
    result.local=alignLocal(baseline,report);
    if(horizontalCrop)result.local.horizonGravity=chartGravity;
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
    if(useRew)applyRew(result.local,frames,report);
    auto seams=planSeams(frames,result.local,result.gains,report);
    // Re-check the actual boundaries using fully REW-corrected sources.
    // The accepted residuals change geometry, so re-plan ownership once.
    if(useRew&&refineRemainingSeams(frames,result.local,seams.labels,report))
        seams=planSeams(frames,result.local,result.gains,report);
    if(useRew&&refineNarrowSeams(frames,result.local,seams.labels,report))
        seams=planSeams(frames,result.local,result.gains,report);
    if(!horizontalCrop){
        report("Photo Sphere: checking graph-cut seams against established source boundaries");
        try{
            auto candidate=naturalSeamPass(frames,result.local,result.gains,seams.labels);
            if(candidate.changed>0&&candidate.graphCuts>0){
                seams.labels=std::move(candidate.labels);
                result.naturalGraphCuts=candidate.graphCuts;result.naturalSeamChanged=candidate.changed;
            }
        }catch(const std::exception&){}
    }
    result.seamMoved=seams.moved;result.groundPathMoved=seams.groundPathMoved;result.groundPaths=seams.groundPaths;result.groundCostBefore=seams.groundCostBefore;result.groundCostAfter=seams.groundCostAfter;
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

    // Identify only compact foreground at the edge of the nadir source.
    // Keep its projection, ownership and coverage intact; the later AI pass
    // receives a separate mask of the actual selected foreground samples.
    int nadirIndex=-1;
    if(nadirRequested)for(int i=0;i<n;++i)if(frames[i].target==0){
        nadirIndex=i;
        try{result.nadir=nadir_cleanup::detect(frames[i],nadirDepth);}
        catch(const std::exception&){result.nadir.status="detection_failed";}
        if(!result.nadir.mask.empty()){

            report("OpenCV: marked "+std::to_string(result.nadir.components)+" compact photographer-foot regions from the original ground image");
        }
        break;
    }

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
        if(i==nadirIndex&&!result.nadir.mask.empty()){
            Mat foot;resize(result.nadir.mask,foot,exclusion.size(),0,0,INTER_AREA);
            cv::bitwise_or(exclusion,foot,exclusion);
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
    auto finalBase=[&](int i,const Vec3f& ray,float u,float v,Sample& p){
        float x,y,score;
        if(!projectLocal(frames[i],i,result.local,ray,u,v,x,y,score)){
            if(!frames[i].ground||frames[i].target==0||!project(frames[i],ray,x,y,score,true))return false;
            p={i,x,y,score};return !contaminated(p);
        }
        p={i,x,y,score};
        if(!result.overhead.corrections.empty())ceiling::refine(result.overhead,frames,result.local,u,v,p);
        if(result.sharedUpper.accepted&&ray[1]<-.30f)upper::refine(result.sharedUpper,frames,result.local,result.overhead,ray,u,v,p);
        if(result.sharedLower.accepted&&ray[1]>.30f)upper::refine(result.sharedLower,frames,result.local,result.overhead,ray,u,v,p);
        return !contaminated(p);
    };
    RegionalPlan regional;regional.regions.resize(n);regional.coherent.resize(n);regional.foreground.resize(n);
    if(!horizontalCrop&&!alignmentLinks.empty())try{
        report("Photo Sphere: validating independent local surface alignment against final geometry");
        regional=lateRegions(frames,alignmentLinks,finalBase,depth);result.regionDiagnostics=regional.diagnostics;
        report("Photo Sphere: validated "+std::to_string(regional.accepted)+" regional models in "+std::to_string(regional.sourceCount)+" sources");
    }catch(const std::exception&){result.regionDiagnostics="{\"status\":\"failed_preserved_baseline\"}";}
    // Once a close foreground has a validated coherent mapping, its old
    // projection must not paint a second, differently scaled copy of it.
    // Only background pixels may retain the old projection for gap coverage.
    auto duplicatedForeground=[&](int i,const Sample& p){
        if(!regional.coherent[i].accepted||regional.foreground[i].empty()||p.coherent)return false;
        return sphere_coherent::sample(regional.foreground[i],{p.x*frames[i].invW,p.y*frames[i].invH})>.32f;
    };
    std::vector<int> coherentSources;for(int i=0;i<n;++i)if(regional.coherent[i].accepted)coherentSources.push_back(i);
    auto referenceContext=[&](const Vec3f& ray){
        for(int i:coherentSources){auto h=frames[i].original*ray;if(h[2]<=1e-7f)continue;
            Point2f q(h[0]/h[2]*frames[i].invW,h[1]/h[2]*frames[i].invH);
            auto p=regional.coherent[i].inverseBase(q);
            // The validated silhouette referenced the original middle-ring
            // projections. Keep that exact local chart across the join, rather
            // than applying a second local warp to the upper object.
            if(p.x>-.10f&&p.x<1.10f&&p.y>-.68f&&p.y<.22f)return true;
        }return false;
    };
    auto originalReference=[&](int i,const Vec3f& ray,Sample& p){
        auto& f=frames[i];if(f.target<9||f.target>18||f.registrationPriority!=2)return false;
        float x,y,score;if(!project(f,ray,x,y,score,true))return false;
        p={i,x,y,score+.06f,true,false};return !contaminated(p);
    };
    auto priority=[&](const Sample& p){return p.coherent?3:p.regional?2:frames[p.index].registrationPriority;};
    std::vector<Vec3f> castGains(n,Vec3f(1,1,1));std::vector<Vec3i> castRefs(n,Vec3i(-1,-1,-1));
    if(!horizontalCrop){
        report("Photo Sphere: final colour matching across all aligned and fallback photographs");
        try{
            auto final=finalExposure(frames,[&](int i,const Vec3f& ray,float nx,float ny,Sample& p){
                p.index=i;
                if(jointSample(regional,frames,i,ray,p))return true;
                if(jointOld(regional,i,ray))return false;
                if(!jointMainContext(regional,i,ray)&&regionalSample(frames[i],regional.regions[i],ray,p,&regional.coherent[i])&&!contaminated(p))return true;
                if(referenceContext(ray)&&originalReference(i,ray,p))return true;
                return finalBase(i,ray,nx*localW-.5f,ny*localH-.5f,p)&&!duplicatedForeground(i,p);
            },result.gains,alignmentLinks);
            result.photometricDiagnostics=final.diagnostics();result.gains=std::move(final.gain);
            castGains=std::move(final.castGain);castRefs=std::move(final.castRef);
        }catch(const std::exception&){result.photometricDiagnostics="{\"status\":\"provisional_retained_after_exception\"}";}
    }
    LocalColour localPhoto;
    if(!horizontalCrop&&!alignmentLinks.empty())try{
        localPhoto=localColour(frames,result.gains,alignmentLinks);result.localColourDiagnostics=localPhoto.diagnostics;
    }catch(const std::exception&){}
    auto gainFor=[&](const Sample& p,Vec3f raw){
        auto g=sphere_color::castAdjustedGain(localGain(localPhoto,frames,result.gains,p),raw,castGains[p.index],castRefs[p.index]);
        if(p.joint)for(auto& plan:regional.jointForeground)if(plan.layer(p.index)){
            g=g.mul(sphere_joint_fg::residualGain(plan,p.index,{p.x*frames[p.index].invW,p.y*frames[p.index].invH}));break;
        }
        return g;
    };
    for(auto& plan:regional.jointForeground)try{
        sphere_joint_fg::replan(plan,[&](int i,Point2f uv){
            Sample p{i,uv.x/frames[i].invW,uv.y/frames[i].invH,0,true,true};
            Vec3f raw=color(frames[i],p),out=finalColor(raw,gainFor(p,raw),true);
            return Vec3b(saturate_cast<uchar>(out[0]),saturate_cast<uchar>(out[1]),saturate_cast<uchar>(out[2]));
        });
    }catch(const cv::Exception&){}
    // Registration, colour matching and seam planning stay at their validated
    // working resolution. Final output samples the original JPEGs directly.
    // Landscape computes a crop and angular scale; a Photo Sphere keeps the
    // requested complete 2:1 chart, including the existing pole corrections.
    panorama_crop::Crop viewport{0,0,width,height},crop=viewport;
    const int planWidth=width,planHeight=height;
    std::vector<std::shared_ptr<panorama_resolution::MappedMat>> original;
    if(horizontalCrop){
        if(!originals)throw std::runtime_error("Missing original panorama input");
        Rays planRays(planWidth,planHeight);
        Mat covered=Mat::zeros(planHeight,planWidth,CV_8U);
        report("OpenCV: measuring panorama crop at registration resolution");
        parallel_for_(Range(0,planHeight),[&](const Range& range){
            for(int y=range.start;y<range.end;++y)for(int x=0;x<planWidth;++x){
                const auto ray=planRays.ray(x,y);float sx,sy,score;
                for(int i=0;i<n;++i){
                    if(projectLocal(frames[i],i,result.local,ray,(x+.5f)*localW/planWidth-.5f,(y+.5f)*localH/planHeight-.5f,sx,sy,score)||
                      (frames[i].ground&&frames[i].target!=0&&project(frames[i],ray,sx,sy,score,true))){
                        covered.ptr<uchar>(y)[x]=255;break;
                    }
                }
            }
        });
        std::vector<int> centers,centerRows;
        for(double longitude:originals->longitude)centers.push_back(panorama_resolution::column(longitude,planWidth));
        if(originals->imported)for(double latitude:originals->latitude)centerRows.push_back(panorama_resolution::row(latitude,planHeight));
        crop=panorama_crop::find(planWidth,planHeight,planHeight/2,centers,[&](int x,int y){return covered.ptr<uchar>(y)[x]!=0;},
            true,centerRows,!originals->imported);
        if(crop.height<2||crop.width<2||(!originals->imported&&(crop.height<std::max(1,planHeight/10)||crop.width<=crop.height)))
            throw std::runtime_error(originals->imported?"No fully covered crop includes every selected photo. Choose photos with more overlap.":"No fully covered panorama across every captured frame. Keep the phone aligned and recapture.");
    }
    std::vector<double> nativeFocal;
    if(originals){
        for(int i=0;i<n;++i){
            report("OpenCV: loading original JPEG "+std::to_string(i+1)+"/"+std::to_string(n));
            Mat full=imread(originals->jpegPaths.at(i),IMREAD_COLOR);
            if(full.empty())throw std::runtime_error("Cannot decode original photograph "+std::to_string(i+1));
            const Mat& reduced=*frames[i].image;
            const double sx=double(full.cols)/reduced.cols,sy=double(full.rows)/reduced.rows;
            if(std::abs(sx/sy-1.)>.015)
                throw std::runtime_error("Original photograph orientation differs from registration image");
            nativeFocal.push_back(originals->focal.at(i)*std::max(sx,sy));
            result.nativeSourceSizes.push_back(full.size());
            auto backing=std::make_shared<panorama_resolution::MappedMat>(originals->scratchDir,full.rows,full.cols,CV_8UC3);
            full.copyTo(backing->mat);full.release();backing->releasePages();
            original.push_back(std::move(backing));
        }
    }
    if(horizontalCrop){
        width=panorama_resolution::chartWidth(nativeFocal);height=width/2;
        const double scale=double(width)/planWidth;
        const int left=int(std::ceil(crop.x*scale));
        const int right=int(std::floor((crop.x+crop.width)*scale));
        const int top=int(std::ceil(crop.y*scale));
        const int bottom=int(std::floor((crop.y+crop.height)*scale));
        viewport={left%width,top,std::min(width,right-left),bottom-top};
        if((!originals->imported&&viewport.width<=viewport.height)||viewport.width<1||viewport.height<1||
           viewport.width>65500||viewport.height>65500||viewport.area()>std::numeric_limits<int>::max())
            throw std::runtime_error("Full-resolution panorama exceeds the JPEG raster limits");
        report("OpenCV: rendering original-resolution panorama "+std::to_string(viewport.width)+" x "+std::to_string(viewport.height));
    }else if(originals){
        report("OpenCV: rendering Photo Sphere from original photographs "+std::to_string(width)+" x "+std::to_string(height));
    }
    result.chartWidth=width;result.chartHeight=height;result.viewport=viewport;
    const int outW=viewport.width,outH=viewport.height;
    auto raster=[&](int type)->Mat{
        if(!originals)return Mat::zeros(outH,outW,type);
        auto backing=std::make_shared<panorama_resolution::MappedMat>(originals->scratchDir,outH,outW,type);
        Mat image=backing->mat;result.backing.push_back(std::move(backing));return image;
    };
    result.image=raster(CV_8UC3);result.mask=raster(CV_8U);result.ownership=raster(CV_16U);
    if(result.subjects.sceneRepairCells>0)result.sceneRepair=raster(CV_8U);
    if(nadirIndex>=0&&!result.nadir.mask.empty())result.nadirRepair=raster(CV_8U);
    Rays rays(width,height);
    auto sourceColor=[&](const Sample& p){
        if(!originals)return color(frames[p.index],p);
        Frame f;f.image=&original[p.index]->mat;
        Sample native=p;
        // The work-image projection uses pixel-centre coordinates.
        native.x=(p.x+.5f)*f.image->cols/frames[p.index].image->cols-.5f;
        native.y=(p.y+.5f)*f.image->rows/frames[p.index].image->rows-.5f;
        return color(f,native);
    };
    const bool mixedPriority=std::any_of(frames.begin(),frames.end(),[](const Frame& f){return f.registrationPriority==1;});
    constexpr int strip=64;
    std::vector<std::vector<int>> supportRows(outH,std::vector<int>(n,0)),selectedRows(outH,std::vector<int>(n,0)),fallbackRows(outH,std::vector<int>(n,0));
    std::vector<int> subjectFallbackRows(outH,0),ceilingRows(outH,0),ceilingFallbackRows(outH,0);
    std::vector<long long> excludedRows(outH,0),upperRows(outH,0),lowerRows(outH,0),regionalRows(outH,0);
    std::vector<HighlightStats> highlightRows(outH);
    for(int start=0;start<outH;start+=strip){
        const int stop=std::min(outH,start+strip);
        report("OpenCV: composing sphere rows "+std::to_string(start+1)+"–"+std::to_string(stop)+" / "+std::to_string(outH));
        parallel_for_(Range(start,stop),[&](const Range& range){
            std::vector<Sample> candidates;candidates.reserve(n);
            for(int oy=range.start;oy<range.end;++oy){
                const int y=oy+viewport.y;
                auto* out=result.image.ptr<Vec3b>(oy);auto* mask=result.mask.ptr<uchar>(oy);
                auto& supported=supportRows[oy];auto& selected=selectedRows[oy];
                for(int ox=0;ox<outW;++ox){
                    const int x=(ox+viewport.x)%width;
                    const Vec3f ray=rays.ray(x,y);Sample a,b,coherentCoverageFallback;candidates.clear();
                    bool coherentReference=referenceContext(ray);
                    int jointPreferred=jointOwner(regional,ray);
                    for(int i=0;i<n;++i){
                        Sample p{i};
                        const bool jointMapped=jointSample(regional,frames,i,ray,p);
                        if(!jointMapped&&jointOld(regional,i,ray))continue;
                        const bool mapped=jointMapped||(!jointMainContext(regional,i,ray)&&regionalSample(frames[i],regional.regions[i],ray,p,&regional.coherent[i]));
                        // A detector can mistake static machinery for a moving
                        // person. Never veto independently validated geometry
                        // with a low-pass *blend* exclusion mask.
                        if(!sphere_coherent::primaryEligible(mapped,p.coherent,mapped&&contaminated(p))){
                            if(!coherentReference||!originalReference(i,ray,p)){
                                float sx,sy,score;if(!projectLocal(frames[i],i,result.local,ray,(x+.5f)*localW/width-.5f,(y+.5f)*localH/height-.5f,sx,sy,score))continue;
                                p={i,sx,sy,score};
                                if(duplicatedForeground(i,p)){
                                    // Avoid a second copy wherever verified
                                    // content exists. If this is the only
                                    // photographed coverage, retain it as the
                                    // last native fallback, never as a blend.
                                    if(p.score>coherentCoverageFallback.score)coherentCoverageFallback=p;
                                    continue;
                                }
                            }
                        }
                        ++supported[i];candidates.push_back(p);
                        if(p.score>a.score){b=a;a=p;}else if(p.score>b.score)b=p;
                    }
                    // A sensor-only photo supplies coverage, but cannot
                    // replace or blur a region with verified visual geometry.
                    // Re-rank only when priorities differ; successful full
                    // OpenCV compositions retain exactly their old selection.
                    if(mixedPriority&&a.index>=0){
                        int high=0;for(const auto& p:candidates)high=std::max(high,priority(p));
                        if(std::any_of(candidates.begin(),candidates.end(),[&](const Sample& p){return priority(p)<high;})){
                            candidates.erase(std::remove_if(candidates.begin(),candidates.end(),[&](const Sample& p){
                                return priority(p)<std::min(high,2);
                            }),candidates.end());
                            a=Sample();b=Sample();for(const auto& p:candidates){
                                if(a.index<0||priority(p)>priority(a)||(priority(p)==priority(a)&&p.score>a.score)){b=a;a=p;}
                                else if(b.index<0||p.score>b.score)b=p;
                            }
                        }
                    }
                    // Use the content-aware label if it is still supported at
                    // full resolution; otherwise retain the valid best source.
                    int preferred=seams.labels.at<short>(std::min(seams.labels.rows-1,y*seams.labels.rows/height),std::min(seams.labels.cols-1,x*seams.labels.cols/width));
                    if(preferred>=0&&a.index>=0&&preferred!=a.index&&!a.regional){
                        // The planner has already evaluated source-centre
                        // loss and structural agreement. Do not silently
                        // substitute a new seam just for a score fluctuation.
                        for(const auto& p:candidates)if(p.index==preferred){b=a;a=p;break;}
                    }
                    if(jointPreferred>=0){
                        for(const auto& p:candidates)if(p.index==jointPreferred&&p.coherent){a=p;b=Sample();break;}
                    }
                    // Prefer independently verified side extension over
                    // the original misplaced foreground if pixels are missing.
                    if(a.index<0)for(int i=0;i<n;++i){
                        Sample p{i};if(jointSample(regional,frames,i,ray,p,true)&&p.score>a.score)a=p;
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
                        if(a.index<0&&coherentCoverageFallback.index>=0)a=coherentCoverageFallback;
                        if(a.index<0)continue;
                        ++supported[a.index];++fallbackRows[oy][a.index];
                    }
                    bool subjectOwned=false;
                    if(!result.subjects.labels.empty()&&!a.coherent&&!coherentReference){
                        int chosen=result.subjects.labels.at<short>(std::min(result.subjects.labels.rows-1,y*result.subjects.labels.rows/height),
                            std::min(result.subjects.labels.cols-1,x*result.subjects.labels.cols/width));
                        if(chosen>=0){
                            for(const auto& p:candidates)if(p.index==chosen){a=p;subjectOwned=true;break;}
                            if(!subjectOwned)++subjectFallbackRows[oy];
                        }
                    }
                    // Refine only the selected source samples, on top of
                    // existing geometry. No source ownership or sky/pole mask
                    // is replaced. Do not move protected detected subjects.
                    if(!subjectOwned&&!result.overhead.corrections.empty()){
                        float u=(x+.5f)*localW/width-.5f,v=(y+.5f)*localH/height-.5f;
                        if(!a.regional&&ceiling::refine(result.overhead,frames,result.local,u,v,a))++ceilingRows[oy];
                        if(b.index>=0&&!b.regional)ceiling::refine(result.overhead,frames,result.local,u,v,b);
                        for(auto& p:candidates)if(!p.regional)ceiling::refine(result.overhead,frames,result.local,u,v,p);
                    }
                    if(!subjectOwned&&result.sharedUpper.accepted&&ray[1]<-.30f){
                        float u=(x+.5f)*localW/width-.5f,v=(y+.5f)*localH/height-.5f;
                        if(!a.regional&&upper::refine(result.sharedUpper,frames,result.local,result.overhead,ray,u,v,a))++upperRows[oy];
                        if(b.index>=0&&!b.regional)upper::refine(result.sharedUpper,frames,result.local,result.overhead,ray,u,v,b);
                        for(auto& p:candidates)if(!p.regional)upper::refine(result.sharedUpper,frames,result.local,result.overhead,ray,u,v,p);
                    }
                    if(!subjectOwned&&result.sharedLower.accepted&&ray[1]>.30f&& !candidates.empty()){
                        float u=(x+.5f)*localW/width-.5f,v=(y+.5f)*localH/height-.5f;
                        if(!a.regional&&upper::refine(result.sharedLower,frames,result.local,result.overhead,ray,u,v,a))++lowerRows[oy];
                        if(b.index>=0&&!b.regional)upper::refine(result.sharedLower,frames,result.local,result.overhead,ray,u,v,b);
                        for(auto& p:candidates)if(!p.regional)upper::refine(result.sharedLower,frames,result.local,result.overhead,ray,u,v,p);
                    }
                    const Vec3f raw=sourceColor(a),gain=gainFor(a,raw),unprotected=raw.mul(gain);
                    Vec3f c=finalHighlight(raw,unprotected,!horizontalCrop);
                    auto& h=highlightRows[oy];
                    const bool sourceClipped=peak(raw)>=254.5f;
                    if(sourceClipped)++h.sourceClipped;
                    if(!sourceClipped&&peak(unprotected)>=254.5f)++h.predictedClipped;
                    if(peak(c)<peak(unprotected)-.05f)++h.protectedPixels;
                    ++selected[a.index];mask[ox]=255;if(a.regional)++regionalRows[oy];
                    result.ownership.ptr<ushort>(oy)[ox]=ushort(a.index+1);
                    if(a.index==nadirIndex&&!result.nadirRepair.empty()&&y>=3*height/4&&
                       nadir_cleanup::contains(result.nadir.mask,frames[a.index],a))
                        result.nadirRepair.ptr<uchar>(oy)[ox]=255;
                    if(!result.sceneRepair.empty()){
                        const auto& m=result.subjects.sceneRepair;
                        int id=m.at<short>(std::min(m.rows-1,y*m.rows/height),std::min(m.cols-1,x*m.cols/width));
                        if(id==a.index)result.sceneRepair.at<uchar>(oy,ox)=255;
                    }
                    const float band=ray[1]>.30f?.008f:.015f;
                    if(jointPreferred<0&&a.coherent&&!subjectOwned&&b.index>=0&&!contaminated(b)){
                        auto other=finalColor(sourceColor(b),gainFor(b,sourceColor(b)),!horizontalCrop);
                        float edge=std::min({a.x*frames[a.index].invW,a.y*frames[a.index].invH,1-a.x*frames[a.index].invW,1-a.y*frames[a.index].invH});
                        float alpha=(1-smooth(edge/.014f))*.72f*clamp01(1.f-norm(c-other)/80.f);
                        c=c*(1-alpha)+other*alpha;
                    }
                    // Smooth only the low-frequency colour of verified
                    // floor-like boundary pixels, using a real alternate
                    // photograph. Never average the engine or the rail geometry.
                    if(a.joint&&jointPreferred>=0){
                        float w=0.f;for(auto& plan:regional.jointForeground)w=std::max(w,sphere_joint_fg::featherWeight(plan,a.index,{a.x*frames[a.index].invW,a.y*frames[a.index].invH}));
                        if(w>.005f){
                            Sample bg;for(auto p:candidates)if(!p.coherent&&p.index!=a.index&&!contaminated(p)&&p.score>bg.score)bg=p;
                            if(bg.index>=0){Vec3f ar=sampleLow(frames[a.index],low[a.index],a),br=sampleLow(frames[bg.index],low[bg.index],bg);
                                Vec3f ca=finalColor(ar,gainFor(a,ar),true),cb=finalColor(br,gainFor(bg,br),true);
                                Vec3f d=cb-ca;w*=clamp01(1.f-norm(d)/100.f);Vec3f adjusted=c+d*w;
                                for(int k=0;k<3;++k)adjusted[k]=std::clamp(adjusted[k],0.f,255.f);
                                c=finalHighlight(c,adjusted,true);
                            }
                        }
                    }
                    const bool blocked=contaminated(a);
                    if(!subjectOwned&&b.index>=0&&std::abs(a.score-b.score)<band&&(blocked||contaminated(b)))++excludedRows[oy];
                    if(!subjectOwned&&!blocked&&b.index>=0&&!contaminated(b)&&std::abs(a.score-b.score)<band){
                        Vec3f other=finalColor(sourceColor(b),gainFor(b,sourceColor(b)),!horizontalCrop);
                        const float disagreement=std::max(std::abs(c[0]-other[0]),std::max(std::abs(c[1]-other[1]),std::abs(c[2]-other[2])));
                        const float alpha=.5f*clamp01(1.f-std::abs(a.score-b.score)/band)*clamp01(1.f-disagreement/32.f);
                        if(alpha>.01f){c=c*(1.f-alpha)+other*alpha;++selected[b.index];}
                    }
                    // Wider blending of low-frequency colour and light, with
                    // a guard against mixing sky with roof or different objects.
                    // Strong edges and paver detail remain on the chosen source.
                    if(!subjectOwned&&blocked&&candidates.size()>1)++excludedRows[oy];
                    if(!subjectOwned&&!blocked&&!a.coherent&&candidates.size()>1){
                        Vec3f baseRaw=sampleLow(frames[a.index],low[a.index],a);
                        Vec3f base=finalColor(baseRaw,gainFor(a,baseRaw),!horizontalCrop);
                        auto clearBlue=[](const Vec3f& v){return v[0]>v[2]+15.f&&v[0]>v[1]+4.f&&v[1]>v[2]+4.f;};
                        const bool skyCheck=!horizontalCrop&&ray[1]<-.045f&&!frames[a.index].naturalProtected&&
                            clearBlue(base)&&norm(c-base)<28.f;
                        bool skyFeather=false;
                        Vec3f sum=base;float total=1.f;
                        for(const auto& p:candidates){
                            if(p.index==a.index)continue;
                            if(contaminated(p)){++excludedRows[oy];continue;}
                            float w=smooth(1.f-(a.score-p.score)/.19f);
                            if(w<.002f&&!skyCheck)continue;
                            Vec3f otherRaw=sampleLow(frames[p.index],low[p.index],p);
                            Vec3f other=finalColor(otherRaw,gainFor(p,otherRaw),!horizontalCrop);
                            const bool realSky=skyCheck&&!frames[p.index].naturalProtected&&clearBlue(other);
                            if(skyCheck&&!realSky)continue; // don't feather a roof/tree into blue sky
                            if(realSky){w=smooth(1.f-(a.score-p.score)/.30f);skyFeather=true;}
                            if(w<.002f)continue;
                            Vec3f d=other-base;
                            const float chroma=std::max(d[0],std::max(d[1],d[2]))-std::min(d[0],std::min(d[1],d[2]));
                            const float light=std::abs(luminance(d));
                            w*=realSky?clamp01((105.f-chroma)/55.f)*clamp01((140.f-light)/80.f):
                                clamp01((85.f-chroma)/55.f)*clamp01((100.f-light)/65.f);
                            if(w<=0.f)continue;
                            sum+=other*w;total+=w;
                        }
                        Vec3f correction=sum*(1.f/total)-base;
                        const float limit=skyFeather?48.f:35.f;
                        Vec3f adjusted=c;for(int k=0;k<3;++k)adjusted[k]+=std::max(-limit,std::min(limit,correction[k]));
                        c=finalHighlight(c,adjusted,!horizontalCrop);
                    }
                    // A clipped secondary source may contribute to a previously
                    // unclipped primary; constrain the final pre-JPEG value too.
                    if(!sourceClipped&&peak(c)>254.49f)c*=254.49f/peak(c);
                    if(!sourceClipped&&peak(c)>=254.5f)++h.newlyClipped;
                    out[ox]=Vec3b(saturate_cast<uchar>(c[0]),saturate_cast<uchar>(c[1]),saturate_cast<uchar>(c[2]));
                }
            }
        });
    }
    for(int oy=0;oy<outH;++oy)for(int i=0;i<n;++i){
        result.supported[i]+=supportRows[oy][i];result.selected[i]+=selectedRows[oy][i];result.fallback[i]+=fallbackRows[oy][i];
    }
    for(int oy=0;oy<outH;++oy){
        result.regionalSelected+=regionalRows[oy];result.subjects.fallback+=subjectFallbackRows[oy];result.overhead.rendered+=ceilingRows[oy];
        result.overhead.fallback+=ceilingFallbackRows[oy];result.subjectBlendExcluded+=excludedRows[oy];
    }
    HighlightStats top,bottom;
    for(int oy=0;oy<outH;++oy){
        result.sharedUpper.rendered+=upperRows[oy];result.sharedLower.rendered+=lowerRows[oy];auto& h=oy+viewport.y<height/2?top:bottom;
        h.sourceClipped+=highlightRows[oy].sourceClipped;h.predictedClipped+=highlightRows[oy].predictedClipped;
        h.newlyClipped+=highlightRows[oy].newlyClipped;h.protectedPixels+=highlightRows[oy].protectedPixels;
    }
    auto json=[](const HighlightStats& h){return "{\"sourceClippedPixels\":"+std::to_string(h.sourceClipped)+
        ",\"unprotectedGainWouldClip\":"+std::to_string(h.predictedClipped)+",\"newClipsBeforeJpeg\":"+std::to_string(h.newlyClipped)+
        ",\"shoulderProtectedPixels\":"+std::to_string(h.protectedPixels)+"}";};
    result.highlightDiagnostics="{\"method\":\"channel_ratio_preserving_shoulder\",\"knee\":220,\"upper\":"+json(top)+",\"lower\":"+json(bottom)+"}";
    if(!horizontalCrop&&useRew&&!result.local.narrowWarps.empty())refineVisibleNarrowShape(result,report);
    return result;
}
} // namespace sphere_render
