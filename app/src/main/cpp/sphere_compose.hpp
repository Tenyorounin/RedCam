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
inline bool project(const Frame& f,const Vec3f& ray,float& x,float& y,float& score,bool original=false){
    if(f.ground&&!original&&ray[1]<=1e-5f)return false;
    const auto h=(original?f.original:f.projection)*ray;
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
// Controlled floor footprint enlargement around verified ground matches.
// It is a single similarity in the ground plane: straight grout lines remain
// straight, and no region is sampled from a second, differently rotated pole.
struct FloorExpansion {
    double scale=1.,anchorX=0.,anchorZ=0.,anchorMedianShift=0.;
    int anchorPoints=0,missingBefore=0,recovered=0;
};
static FloorExpansion expandFloor(std::vector<Frame>& frames,
                                  const std::vector<Point2d>& anchors,
                                  const std::function<void(const std::string&)>& report){
    FloorExpansion info;int floor=-1;
    for(int i=0;i<static_cast<int>(frames.size());++i)if(frames[i].ground&&frames[i].target==0){floor=i;break;}
    if(floor<0||anchors.size()<8)return info;
    std::vector<double> ax,az;
    for(auto p:anchors){if(std::isfinite(p.x)&&std::isfinite(p.y)&&norm(p)<2.){ax.push_back(p.x);az.push_back(p.y);}}
    if(ax.size()<8)return info;
    info.anchorPoints=static_cast<int>(ax.size());info.anchorX=ground::median(ax);info.anchorZ=ground::median(az);
    const Point2d pivot(info.anchorX,info.anchorZ);
    constexpr int w=1024,h=512;Rays rays(w,h);
    Mat other=Mat::zeros(h,w,CV_8U),old=Mat::zeros(h,w,CV_8U);
    auto missing=[&](const Frame& f,Mat& mask){
        parallel_for_(Range(0,h),[&](const Range& r){
            for(int y=r.start;y<r.end;++y)for(int x=0;x<w;++x){
                if(other.at<uchar>(y,x))continue;
                float sx,sy,score;
                if(project(f,rays.ray(x,y),sx,sy,score))mask.at<uchar>(y,x)=255;
            }
        });
    };
    parallel_for_(Range(0,h),[&](const Range& r){
        for(int y=r.start;y<r.end;++y)for(int x=0;x<w;++x){
            auto ray=rays.ray(x,y);
            for(int i=0;i<static_cast<int>(frames.size());++i)if(i!=floor){
                float sx,sy,score;
                if(project(frames[i],ray,sx,sy,score)||(frames[i].ground&&project(frames[i],ray,sx,sy,score,true))){
                    other.at<uchar>(y,x)=255;break;
                }
            }
        }
    });
    Frame base=frames[floor];missing(base,old);
    Mat target=Mat::zeros(h,w,CV_8U);
    // Count only uncovered rays for which the original photographed pole also
    // provides evidence, not arbitrary regions outside the captured sphere.
    parallel_for_(Range(0,h),[&](const Range& r){
        for(int y=r.start;y<r.end;++y)for(int x=0;x<w;++x){
            if(other.at<uchar>(y,x)||old.at<uchar>(y,x))continue;
            float sx,sy,score;auto ray=rays.ray(x,y);
            if(ray[1]>.75f&&project(base,ray,sx,sy,score,true))target.at<uchar>(y,x)=255;
        }
    });
    info.missingBefore=countNonZero(target);
    if(info.missingBefore<16)return info;
    Matx33d P;for(int k=0;k<9;++k)P.val[k]=base.projection.val[k];
    const Matx33d J(1,0,0,0,0,1,0,1,0);
    Frame best=base;
    // Use the smallest expansion that recovers most of the recoverable gap,
    // capped at 15% to avoid trading continuity for exaggerated tile size.
    for(double s:{1.03,1.06,1.09,1.12,1.15}){
        std::vector<double> shifts;double worst=0.;
        for(auto p:anchors){double d=(s-1.)*norm(p-pivot);shifts.push_back(d);worst=std::max(worst,d);}
        double med=ground::median(shifts);
        if(med>.018||worst>.045)continue;
        const Matx33d T(s,0,(1-s)*pivot.x,0,s,(1-s)*pivot.y,0,0,1);
        const Matx33d Q=P*J*T.inv()*J;
        Frame trial=base;for(int k=0;k<9;++k)trial.projection.val[k]=static_cast<float>(Q.val[k]);
        Mat cover=Mat::zeros(h,w,CV_8U);missing(trial,cover);
        Mat rec;bitwise_and(cover,target,rec);const int recovered=countNonZero(rec);
        Mat inv,lost;bitwise_not(cover,inv);bitwise_and(inv,old,lost);
        if(countNonZero(lost)>0)continue;
        if(recovered>info.recovered){
            info.recovered=recovered;info.scale=s;info.anchorMedianShift=med;best=trial;
        }
        if(recovered>=.65*info.missingBefore)break;
    }
    if(info.scale>1.){
        frames[floor]=best;
        report("OpenCV: expanded single floor footprint by "+std::to_string(int(std::round(100*(info.scale-1))))+
               "% around verified ground points; recovered "+std::to_string(info.recovered)+" diagnostic pixels");
    }
    return info;
}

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
struct Result {Mat image,mask;std::vector<int> supported,selected,fallback;std::vector<Vec3f> gains;LocalAlignment local;int seamMoved=0;};
static Result compose(const std::vector<Frame>& frames,int width,const std::function<void(const std::string&)>& report){
    const int height=width/2,n=static_cast<int>(frames.size());Result result;
    result.image=Mat::zeros(height,width,CV_8UC3);result.mask=Mat::zeros(height,width,CV_8U);
    result.supported.assign(n,0);result.selected.assign(n,0);result.fallback.assign(n,0);
    Rays rays(width,height);
    report("OpenCV: matching brightness and colour across overlapping original photographs");
    result.gains=exposure(frames);
    result.local=alignLocal(frames,report);
    alignEdgeProfiles(frames,result.local,report);
    const auto seams=planSeams(frames,result.local,result.gains,report);result.seamMoved=seams.moved;
    // A tiny low-pass copy per source (approximately 1/64 original storage).
    // Blend only the low-frequency illumination, keep the chosen source's
    // fine details. No full-size warped stacks or graph-cut allocations.
    std::vector<Mat> low(n);
    for(int i=0;i<n;++i){
        const auto& m=*frames[i].image;
        resize(m,low[i],Size(std::max(2,m.cols/8),std::max(2,m.rows/8)),0,0,INTER_AREA);
        GaussianBlur(low[i],low[i],Size(0,0),2.);
    }
    constexpr int strip=64;
    std::vector<std::vector<int>> supportRows(height,std::vector<int>(n,0)),selectedRows(height,std::vector<int>(n,0)),fallbackRows(height,std::vector<int>(n,0));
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
                    const Vec3f gain=result.gains[a.index];
                    Vec3f c=color(frames[a.index],a).mul(gain);
                    ++selected[a.index];mask[x]=255;
                    const float band=ray[1]>.30f?.008f:.015f;
                    if(b.index>=0&&std::abs(a.score-b.score)<band){
                        Vec3f other=color(frames[b.index],b).mul(result.gains[b.index]);
                        const float disagreement=std::max(std::abs(c[0]-other[0]),std::max(std::abs(c[1]-other[1]),std::abs(c[2]-other[2])));
                        const float alpha=.5f*clamp01(1.f-std::abs(a.score-b.score)/band)*clamp01(1.f-disagreement/32.f);
                        if(alpha>.01f){c=c*(1.f-alpha)+other*alpha;++selected[b.index];}
                    }
                    // Wider blending of low-frequency colour and light, with
                    // a guard against mixing sky with roof or different objects.
                    // Strong edges and paver detail remain on the chosen source.
                    if(candidates.size()>1){
                        Vec3f base=sampleLow(frames[a.index],low[a.index],a).mul(gain);
                        Vec3f sum=base;float total=1.f;
                        for(const auto& p:candidates){
                            if(p.index==a.index)continue;
                            float w=smooth(1.f-(a.score-p.score)/.19f);
                            if(w<.002f)continue;
                            Vec3f other=sampleLow(frames[p.index],low[p.index],p).mul(result.gains[p.index]);
                            Vec3f d=other-base;
                            const float chroma=std::max(d[0],std::max(d[1],d[2]))-std::min(d[0],std::min(d[1],d[2]));
                            const float light=std::abs(luminance(d));
                            w*=clamp01((85.f-chroma)/55.f)*clamp01((100.f-light)/65.f);
                            if(w<=0.f)continue;
                            sum+=other*w;total+=w;
                        }
                        Vec3f correction=sum*(1.f/total)-base;
                        for(int k=0;k<3;++k)c[k]+=std::max(-35.f,std::min(35.f,correction[k]));
                    }
                    out[x]=Vec3b(saturate_cast<uchar>(c[0]),saturate_cast<uchar>(c[1]),saturate_cast<uchar>(c[2]));
                }
            }
        });
    }
    for(int y=0;y<height;++y)for(int i=0;i<n;++i){
        result.supported[i]+=supportRows[y][i];result.selected[i]+=selectedRows[y][i];result.fallback[i]+=fallbackRows[y][i];
    }
    return result;
}
} // namespace sphere_render


