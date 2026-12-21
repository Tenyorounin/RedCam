// Included inside sphere_render after the basic projection and sampling helpers.
// All registration measurements are made on a fixed, modest-resolution sphere.
// The original source photographs are still sampled for the final render.
constexpr int localW=1536,localH=768,localPad=28,localStep=12;
struct LocalMatch {
    int a,b;Point2f p,d;float confidence;
};
struct LocalPair {
    int a,b,raw=0,accepted=0;float medianShift=0;
};
struct LocalAlignment {
    std::vector<Mat> field;
    std::vector<int> accepted;
    std::vector<LocalPair> pairs;
    std::vector<LocalMatch> measurements,edgeMeasurements;
    std::vector<LocalPair> edgePairs;
    int count=0;
    Vec2f offset(int id,float x,float y) const {
        if(id<0||id>=static_cast<int>(field.size())||field[id].empty())return Vec2f(0,0);
        const auto& m=field[id];
        float gx=x/localStep,gy=std::max(0.f,std::min(float(m.rows-1),y/localStep));
        int ix=static_cast<int>(std::floor(gx)),iy=static_cast<int>(gy);
        float fx=gx-ix,fy=gy-iy;
        ix=(ix%m.cols+m.cols)%m.cols;int jx=(ix+1)%m.cols,jy=std::min(m.rows-1,iy+1);
        return (m.at<Vec2f>(iy,ix)*(1-fx)+m.at<Vec2f>(iy,jx)*fx)*(1-fy)
             +(m.at<Vec2f>(jy,ix)*(1-fx)+m.at<Vec2f>(jy,jx)*fx)*fy;
    }
};
inline Vec3f localRay(float x,float y){
    float yaw=(x+.5f)*(2.f*CV_PI/localW)-CV_PI,v=(y+.5f)*(CV_PI/localH);
    float s=std::sin(v);return Vec3f(std::sin(yaw)*s,-std::cos(v),std::cos(yaw)*s);
}
inline bool projectLocal(const Frame& f,int id,const LocalAlignment& local,const Vec3f& ray,
                          float u,float v,float& x,float& y,float& score){
    if(!project(f,ray,x,y,score))return false;
    const auto d=local.offset(id,u,v);
    if(std::abs(d[0])+std::abs(d[1])>.03f){
        float px,py,ps;
        if(project(f,localRay(u+d[0],v+d[1]),px,py,ps)){x=px;y=py;score=ps;}
    }
    // Never sacrifice genuine base coverage to a local correction.
    return true;
}
struct ProjectedPatch {
    Rect roi;
    Mat high,valid,validHorizontal,validVertical;
    bool patch(int x,int y)const{
        return roi.contains(Point(x,y))&&valid.at<uchar>(y-roi.y,x-roi.x)!=0;
    }
};
static ProjectedPatch projectedPatch(const Frame& frame,const LocalAlignment* local=nullptr,int id=-1){
    constexpr int padded=localW+2*localPad;
    Mat gray(localH,padded,CV_32F,Scalar(0)),mask(localH,padded,CV_8U,Scalar(0));
    Rays rays(localW,localH);
    parallel_for_(Range(0,localH),[&](const Range& range){
        for(int y=range.start;y<range.end;++y){
            auto* g=gray.ptr<float>(y);auto* m=mask.ptr<uchar>(y);
            for(int x=0;x<padded;++x){
                float sx,sy,s;int xx=(x-localPad+localW)%localW;
                if(local?projectLocal(frame,id,*local,rays.ray(xx,y),float(xx),float(y),sx,sy,s):project(frame,rays.ray(xx,y),sx,sy,s)){
                    g[x]=luminance(color(frame,{0,sx,sy,s}));m[x]=255;
                }
            }
        }
    });
    ProjectedPatch out;out.roi=boundingRect(mask);
    if(out.roi.empty())return out;
    // A padded ROI retains pixels for patches around footprints, but never
    // lets the invalid black border become a matchable image feature.
    out.roi=Rect(out.roi.x-24,out.roi.y-24,out.roi.width+48,out.roi.height+48)&Rect(0,0,padded,localH);
    Mat a,b;GaussianBlur(gray(out.roi),a,Size(0,0),.5);GaussianBlur(gray(out.roi),b,Size(0,0),2.);
    out.high=a-b;
    erode(mask(out.roi),out.valid,getStructuringElement(MORPH_RECT,Size(15,15)),Point(-1,-1),1,BORDER_CONSTANT,Scalar(0));
    if(local){
        erode(mask(out.roi),out.validHorizontal,getStructuringElement(MORPH_RECT,Size(9,25)),Point(-1,-1),1,BORDER_CONSTANT,Scalar(0));
        erode(mask(out.roi),out.validVertical,getStructuringElement(MORPH_RECT,Size(25,9)),Point(-1,-1),1,BORDER_CONSTANT,Scalar(0));
    }
    return out;
}
static bool patchMatch(const ProjectedPatch& a,const ProjectedPatch& b,Point p,Point& q,float& quality){
    constexpr int r=6,s=18;
    if(!a.patch(p.x,p.y)||a.high.empty()||b.high.empty())return false;
    Rect ta(p.x-r-a.roi.x,p.y-r-a.roi.y,2*r+1,2*r+1);
    if((ta&Rect(0,0,a.high.cols,a.high.rows))!=ta)return false;
    Rect search(p.x-r-s,p.y-r-s,2*(r+s)+1,2*(r+s)+1);
    search&=b.roi;
    if(search.width<2*r+1||search.height<2*r+1)return false;
    Scalar mu,sd;meanStdDev(a.high(ta),mu,sd);if(sd[0]<1.4)return false;
    Mat response;
    matchTemplate(b.high(Rect(search.x-b.roi.x,search.y-b.roi.y,search.width,search.height)),a.high(ta),response,TM_CCOEFF_NORMED);
    for(int yy=0;yy<response.rows;++yy)for(int xx=0;xx<response.cols;++xx){
        if(!b.patch(search.x+xx+r,search.y+yy+r))response.at<float>(yy,xx)=-2.f;
    }
    double peak,second;Point loc;
    minMaxLoc(response,nullptr,&peak,nullptr,&loc);
    if(!std::isfinite(peak)||peak<.70)return false;
    q=Point(search.x+loc.x+r,search.y+loc.y+r);
    Rect exclusion(loc.x-4,loc.y-4,9,9);exclusion&=Rect(0,0,response.cols,response.rows);
    response(exclusion).setTo(-2.f);minMaxLoc(response,nullptr,&second);
    if(peak-second<.10)return false;
    quality=static_cast<float>(peak);
    return true;
}
static LocalAlignment alignLocal(const std::vector<Frame>& frames,const std::function<void(const std::string&)>& report){
    const int n=static_cast<int>(frames.size());LocalAlignment out;out.field.resize(n);out.accepted.assign(n,0);
    // Limit matching to source pairs that actually meet at a seam on the
    // solved sphere, not arbitrary pairs of repeated ground textures.
    constexpr int ow=384,oh=192;Rays rays(ow,oh);Mat owners(oh,ow,CV_16S,Scalar(-1));
    for(int y=0;y<oh;++y)for(int x=0;x<ow;++x){Sample a,b;bestTwo(frames,rays.ray(x,y),a,b);owners.at<short>(y,x)=a.index;}
    std::vector<int> borders(n*n,0);
    for(int y=0;y<oh;++y)for(int x=0;x<ow;++x){
        int a=owners.at<short>(y,x);if(a<0)continue;
        for(Point q:{Point((x+1)%ow,y),Point(x,std::min(oh-1,y+1))}){
            int b=owners.at<short>(q);if(b>=0&&b!=a)++borders[std::min(a,b)*n+std::max(a,b)];
        }
    }
    std::vector<std::pair<int,int>> pairs;
    for(int i=0;i<n;++i)for(int j=i+1;j<n;++j)if(borders[i*n+j]>=3)pairs.emplace_back(i,j);
    std::sort(pairs.begin(),pairs.end(),[&](auto a,auto b){return borders[a.first*n+a.second]>borders[b.first*n+b.second];});
    if(pairs.size()>80)pairs.resize(80);
    report("OpenCV: testing local alignment at "+std::to_string(pairs.size())+" actual source boundaries");
    std::vector<ProjectedPatch> patches(n);
    std::vector<char> needed(n,0);for(auto q:pairs)needed[q.first]=needed[q.second]=1;
    for(int i=0;i<n;++i)if(needed[i])patches[i]=projectedPatch(frames[i]);
    std::vector<LocalMatch> accepted;
    int done=0;
    for(auto pair:pairs){
        if((done++%10)==0)report("OpenCV: verifying overlap offsets "+std::to_string(done)+"/"+std::to_string(pairs.size()));
        const int i=pair.first,j=pair.second;const auto& a=patches[i];const auto& b=patches[j];LocalPair result{i,j};
        const auto overlap=a.roi&b.roi&Rect(localPad,44,localW,localH-88);
        if(overlap.empty()){out.pairs.push_back(result);continue;}
        struct Key{float texture;Point p;};
        std::vector<Key> candidates;
        for(int y=((overlap.y+5)/8)*8+2;y<overlap.br().y;y+=8)for(int x=localPad+((overlap.x-localPad+7)/8)*8;x<overlap.br().x;x+=8){
            if(!a.patch(x,y)||!b.patch(x,y))continue;
            Vec3f ray=localRay(x-localPad,y);float sx,sy,sa,sb;
            if(!project(frames[i],ray,sx,sy,sa)||!project(frames[j],ray,sx,sy,sb)||std::abs(sa-sb)>.32f)continue;
            Rect r(x-a.roi.x-6,y-a.roi.y-6,13,13);
            if((r&Rect(0,0,a.high.cols,a.high.rows))!=r)continue;
            Scalar mean,sd;meanStdDev(a.high(r),mean,sd);if(sd[0]>=1.4)candidates.push_back({static_cast<float>(sd[0]),Point(x,y)});
        }
        std::sort(candidates.begin(),candidates.end(),[](const Key& a,const Key& b){return a.texture>b.texture;});
        std::vector<Point> chosen;std::vector<LocalMatch> matches;
        for(auto k:candidates){
            bool near=false;for(auto v:chosen)if(norm(v-k.p)<9){near=true;break;}
            if(near)continue;
            chosen.push_back(k.p);
            Point q,back;float peak,reverse;
            if(patchMatch(a,b,k.p,q,peak)&&patchMatch(b,a,q,back,reverse)&&norm(back-k.p)<=2.){
                Point d=q-k.p;matches.push_back({i,j,Point2f(k.p.x-localPad,k.p.y),Point2f(d),std::min(peak,reverse)});
            }
            if(chosen.size()>=120)break;
        }
        result.raw=static_cast<int>(matches.size());std::vector<float> shifts;
        for(const auto& m:matches){
            int votes=0;
            for(const auto& q:matches)if(norm(q.p-m.p)<60.f&&norm(q.d-m.d)<3.5f)++votes;
            // At least three independently placed texture patches must agree.
            // Do not move an image for a lone plausible tile correspondence.
            if(votes<3)continue;
            shifts.push_back(static_cast<float>(norm(m.d)));++result.accepted;
            if(norm(m.d)<.6)continue;
            accepted.push_back(m);++out.accepted[i];++out.accepted[j];
        }
        if(!shifts.empty()){
            std::sort(shifts.begin(),shifts.end());result.medianShift=shifts[shifts.size()/2];
        }
        out.pairs.push_back(result);
    }
    patches.clear();
    const int gw=localW/localStep,gh=localH/localStep+1;
    std::vector<Mat> sum(n),weight(n);
    for(int i=0;i<n;++i)if(out.accepted[i]>0){
        sum[i]=Mat::zeros(gh,gw,CV_32FC2);weight[i]=Mat::zeros(gh,gw,CV_32F);
    }
    for(auto m:accepted){
        const Point2f mid=m.p+m.d*.5f;
        for(int gy=std::max(0,int((mid.y-48)/localStep));gy<=std::min(gh-1,int((mid.y+48)/localStep));++gy)
            for(int gx=int(std::floor((mid.x-48)/localStep));gx<=int(std::ceil((mid.x+48)/localStep));++gx){
                const double dist=norm(Point2f(gx*localStep,gy*localStep)-mid);
                float w=std::max(0.f,1.f-static_cast<float>(dist)/48.f);w=w*w*m.confidence;
                if(w<=0)continue;
                int x=(gx%gw+gw)%gw;
                Vec2f d(m.d.x*.5f,m.d.y*.5f);
                sum[m.a].at<Vec2f>(gy,x)-=d*w;sum[m.b].at<Vec2f>(gy,x)+=d*w;
                weight[m.a].at<float>(gy,x)+=w;weight[m.b].at<float>(gy,x)+=w;
            }
    }
    for(int i=0;i<n;++i)if(!sum[i].empty()){
        out.field[i]=sum[i];
        for(int y=0;y<gh;++y)for(int x=0;x<gw;++x)out.field[i].at<Vec2f>(y,x)*=1.f/std::max(1.f,weight[i].at<float>(y,x));
    }
    out.count=static_cast<int>(accepted.size());out.measurements=std::move(accepted);
    report("OpenCV: "+std::to_string(out.count)+" mutually verified local offset measurements");
    return out;
}

// A long straight edge often has no distinctive corner, so conventional
// square-patch tracking ignores it. Match a narrow *profile across* several
// edges instead. This constrains only normal displacement, not a fictitious
// correspondence along the edge.
static bool profileValid(const ProjectedPatch& p,Point q,bool horizontal){
    const Mat& valid=horizontal?p.validHorizontal:p.validVertical;
    return !valid.empty()&&p.roi.contains(q)&&valid.at<uchar>(q.y-p.roi.y,q.x-p.roi.x)!=0;
}
static Rect profileRect(const ProjectedPatch& p,Point q,bool horizontal){
    int rx=horizontal?3:11,ry=horizontal?11:3;
    return Rect(q.x-p.roi.x-rx,q.y-p.roi.y-ry,2*rx+1,2*ry+1);
}
static float profileTexture(const ProjectedPatch& a,Point p,bool horizontal){
    if(!profileValid(a,p,horizontal))return 0.f;
    const Rect r=profileRect(a,p,horizontal);
    if((r&Rect(0,0,a.high.cols,a.high.rows))!=r)return 0.f;
    const Mat t=a.high(r);Scalar mean,sd;meanStdDev(t,mean,sd);
    if(sd[0]<2.)return 0.f;
    float ex=0,ey=0;
    for(int y=0;y<t.rows-1;++y)for(int x=0;x<t.cols-1;++x){
        float dx=t.at<float>(y,x+1)-t.at<float>(y,x),dy=t.at<float>(y+1,x)-t.at<float>(y,x);
        ex+=dx*dx;ey+=dy*dy;
    }
    const float normal=horizontal?ey:ex,tangent=horizontal?ex:ey;
    if(normal<1.8f*std::max(tangent,1.f))return 0.f;
    return static_cast<float>(sd[0]);
}
static bool profileMatch(const ProjectedPatch& a,const ProjectedPatch& b,Point p,bool horizontal,Point& q,float& quality){
    if(profileTexture(a,p,horizontal)<=0)return false;
    const Rect rr=profileRect(a,p,horizontal);
    int rx=horizontal?3:11,ry=horizontal?11:3,dx=horizontal?0:14,dy=horizontal?14:0;
    Rect search(p.x-rx-dx,p.y-ry-dy,2*(rx+dx)+1,2*(ry+dy)+1);
    search&=b.roi;
    if(search.width<rr.width||search.height<rr.height)return false;
    Mat response;
    matchTemplate(b.high(Rect(search.x-b.roi.x,search.y-b.roi.y,search.width,search.height)),a.high(rr),response,TM_CCOEFF_NORMED);
    for(int yy=0;yy<response.rows;++yy)for(int xx=0;xx<response.cols;++xx){
        Point q(search.x+xx+rx,search.y+yy+ry);
        if(!profileValid(b,q,horizontal)||(horizontal?q.x!=p.x:q.y!=p.y))response.at<float>(yy,xx)=-2.f;
    }
    double peak,second;Point loc;minMaxLoc(response,nullptr,&peak,nullptr,&loc);
    if(!std::isfinite(peak)||peak<.78)return false;
    q=Point(search.x+loc.x+rx,search.y+loc.y+ry);
    if(profileTexture(b,q,horizontal)<=0)return false;
    Rect exclusion(loc.x-3,loc.y-3,7,7);exclusion&=Rect(0,0,response.cols,response.rows);
    response(exclusion).setTo(-2.f);minMaxLoc(response,nullptr,&second);
    if(peak-second<.15)return false;
    quality=static_cast<float>(peak);return true;
}
static void alignEdgeProfiles(const std::vector<Frame>& frames,LocalAlignment& out,const std::function<void(const std::string&)>& report){
    const int n=static_cast<int>(frames.size());
    report("OpenCV: verifying residual alignment across continuous structural edges");
    // Start from the already-corrected point alignment. Only measure remaining
    // displacement, so a good distant building cannot pull a near step back.
    std::vector<ProjectedPatch> patches(n);
    std::vector<char> needed(n,0);
    for(auto p:out.pairs){
        if(frames[p.a].target==0||frames[p.b].target==0||frames[p.a].target==27||frames[p.b].target==27)continue;
        needed[p.a]=needed[p.b]=1;
    }
    for(int i=0;i<n;++i)if(needed[i])patches[i]=projectedPatch(frames[i],&out,i);
    struct Vote {LocalMatch m;bool horizontal;};
    std::vector<Vote> accepted;
    for(const auto& pair:out.pairs){
        int i=pair.a,j=pair.b;if(!needed[i]||!needed[j])continue;
        if(frames[i].target==0||frames[j].target==0||frames[i].target==27||frames[j].target==27)continue;
        const auto& a=patches[i];const auto& b=patches[j];
        Rect overlap=a.roi&b.roi&Rect(localPad,70,localW,localH-140);
        if(overlap.empty())continue;
        LocalPair stats{i,j};std::vector<float> shifts;
        for(bool horizontal:{true,false}){
            struct Key{float texture;Point p;};
            std::vector<Key> keys;
            for(int y=((overlap.y+5)/8)*8+2;y<overlap.br().y;y+=8)for(int x=localPad+((overlap.x-localPad+7)/8)*8;x<overlap.br().x;x+=8){
                Point q(x,y);
                if(!profileValid(a,q,horizontal)||!profileValid(b,q,horizontal))continue;
                float sx,sy,sa,sb;auto ray=localRay(x-localPad,y);
                if(!projectLocal(frames[i],i,out,ray,x-localPad,y,sx,sy,sa)||!projectLocal(frames[j],j,out,ray,x-localPad,y,sx,sy,sb)||std::abs(sa-sb)>.32f)continue;
                float texture=profileTexture(a,q,horizontal);
                if(texture>0)keys.push_back({texture,q});
            }
            std::sort(keys.begin(),keys.end(),[](const Key& a,const Key& b){return a.texture>b.texture;});
            std::vector<Point> chosen;std::vector<LocalMatch> m;
            for(auto k:keys){
                bool close=false;for(auto v:chosen)if(norm(v-k.p)<9){close=true;break;}
                if(close)continue;chosen.push_back(k.p);
                Point q,back;float p1,p2;
                if(profileMatch(a,b,k.p,horizontal,q,p1)&&profileMatch(b,a,q,horizontal,back,p2)&&norm(back-k.p)<=1.5){
                    auto d=q-k.p;
                    m.push_back({i,j,Point2f(k.p.x-localPad,k.p.y),Point2f(d),std::min(p1,p2)});
                }
                if(chosen.size()>=100)break;
            }
            stats.raw+=static_cast<int>(m.size());
            for(auto v:m){
                int supporters=0;bool independent=false;
                for(auto q:m)if(norm(q.p-v.p)<56.f&&norm(q.d-v.d)<=2.f){
                    ++supporters;
                    // Several non-identical profiles must support the same
                    // motion across a sequence of edges or wider line extent.
                    if(std::abs(horizontal?q.p.y-v.p.y:q.p.x-v.p.x)>=20.f||
                       std::abs(horizontal?q.p.x-v.p.x:q.p.y-v.p.y)>=16.f)independent=true;
                }
                if(supporters<3||!independent)continue;
                ++stats.accepted;shifts.push_back(static_cast<float>(norm(v.d)));
                if(norm(v.d)<1.)continue;
                accepted.push_back({v,horizontal});
            }
        }
        if(!shifts.empty()){std::sort(shifts.begin(),shifts.end());stats.medianShift=shifts[shifts.size()/2];}
        out.edgePairs.push_back(stats);
    }
    patches.clear();
    const int gw=localW/localStep,gh=localH/localStep+1;
    std::vector<Mat> sum(n),weight(n);
    for(const auto& e:accepted){
        const auto& m=e.m;const int axis=e.horizontal?1:0;
        for(int i:{m.a,m.b})if(sum[i].empty()){
            sum[i]=Mat::zeros(gh,gw,CV_32FC2);weight[i]=Mat::zeros(gh,gw,CV_32FC2);
        }
        Point2f middle=m.p+m.d*.5f;
        // Tight support normal to the edge, wider along the line. No global
        // warp and no extrapolation into the already aligned background.
        const float rx=e.horizontal?44.f:30.f,ry=e.horizontal?30.f:44.f;
        for(int y=std::max(0,int((middle.y-ry)/localStep));y<=std::min(gh-1,int((middle.y+ry)/localStep));++y)
            for(int x=int(std::floor((middle.x-rx)/localStep));x<=int(std::ceil((middle.x+rx)/localStep));++x){
                float z=std::hypot((x*localStep-middle.x)/rx,(y*localStep-middle.y)/ry);
                float w=std::max(0.f,1.f-z);w=w*w*m.confidence;if(w<=0)continue;
                int ix=(x%gw+gw)%gw;float d=(axis==0?m.d.x:m.d.y)*.5f;
                sum[m.a].at<Vec2f>(y,ix)[axis]-=d*w;sum[m.b].at<Vec2f>(y,ix)[axis]+=d*w;
                weight[m.a].at<Vec2f>(y,ix)[axis]+=w;weight[m.b].at<Vec2f>(y,ix)[axis]+=w;
            }
        out.edgeMeasurements.push_back(m);++out.accepted[m.a];++out.accepted[m.b];
    }
    // Compose the edge-normal refinement into the prior point field instead
    // of replacing that field; exact sampling remains from original JPEGs.
    for(int i=0;i<n;++i)if(!sum[i].empty()){
        Mat combined=Mat::zeros(gh,gw,CV_32FC2);
        for(int y=0;y<gh;++y)for(int x=0;x<gw;++x){
            Vec2f d=sum[i].at<Vec2f>(y,x),w=weight[i].at<Vec2f>(y,x);
            for(int k=0;k<2;++k)d[k]/=std::max(1.f,w[k]);
            combined.at<Vec2f>(y,x)=d+out.offset(i,x*localStep+d[0],y*localStep+d[1]);
        }
        out.field[i]=combined;
    }
    report("OpenCV: "+std::to_string(out.edgeMeasurements.size())+" verified residual edge-normal offsets");
}

// Fixed-size seam optimization: prefer a source that can preserve continuity
// across content, rather than an arbitrary equal-distance-to-edge boundary.
// No graph-cut or full-resolution multi-image buffers.
struct SeamCandidate {short id=-1;float score=-2;Vec3b c=Vec3b(0,0,0);};
struct SeamCell {SeamCandidate v[4];};
struct SeamPlan {Mat labels;int moved=0;};
static SeamPlan planSeams(const std::vector<Frame>& frames,const LocalAlignment& local,
                           const std::vector<Vec3f>& gains,const std::function<void(const std::string&)>& report){
    constexpr int w=768,h=384;Rays rays(w,h);
    std::vector<SeamCell> cells(w*h);SeamPlan plan;plan.labels=Mat(h,w,CV_16S,Scalar(-1));
    report("OpenCV: selecting low-disagreement source boundaries");
    parallel_for_(Range(0,h),[&](const Range& r){
        for(int y=r.start;y<r.end;++y)for(int x=0;x<w;++x){
            auto& cell=cells[y*w+x];Vec3f ray=rays.ray(x,y);
            for(int i=0;i<static_cast<int>(frames.size());++i){
                float sx,sy,s;
                if(!projectLocal(frames[i],i,local,ray,(x+.5f)*localW/w-.5f,(y+.5f)*localH/h-.5f,sx,sy,s))continue;
                if(s<=cell.v[3].score)continue;
                auto c=color(frames[i],{i,sx,sy,s}).mul(gains[i]);SeamCandidate q;
                q.id=static_cast<short>(i);q.score=s;q.c=Vec3b(saturate_cast<uchar>(c[0]),saturate_cast<uchar>(c[1]),saturate_cast<uchar>(c[2]));
                for(int k=0;k<4;++k)if(s>cell.v[k].score){
                    for(int t=3;t>k;--t)cell.v[t]=cell.v[t-1];cell.v[k]=q;break;
                }
            }
            plan.labels.at<short>(y,x)=cell.v[0].id;
        }
    });
    auto distance=[](Vec3b a,Vec3b b){return (std::abs(int(a[0])-int(b[0]))+std::abs(int(a[1])-int(b[1]))+std::abs(int(a[2])-int(b[2])))/3.f;};
    auto find=[](const SeamCell& c,short id)->const SeamCandidate*{for(const auto& a:c.v)if(a.id==id)return &a;return nullptr;};
    for(int iter=0;iter<10;++iter){
        int changed=0;
        for(int parity=0;parity<2;++parity)for(int y=0;y<h;++y)for(int x=(parity-y%2+2)%2;x<w;x+=2){
            auto& cell=cells[y*w+x];if(cell.v[1].id<0)continue;
            short& owner=plan.labels.at<short>(y,x);
            float bestCost=1e9f;short best=owner;
            for(auto& q:cell.v){
                if(q.id<0)continue;
                // Preserve the pole cap and source-centre priority except
                // where meaningful overlap makes a better seam possible.
                if(cell.v[0].score-q.score>.26f)continue;
                float cost=10.f*(cell.v[0].score-q.score);
                for(Point p:{Point((x+w-1)%w,y),Point((x+1)%w,y),Point(x,std::max(0,y-1)),Point(x,std::min(h-1,y+1))}){
                    if(p==Point(x,y))continue;
                    short other=plan.labels.at<short>(p);if(other<0||other==q.id)continue;
                    const auto& neighbor=cells[p.y*w+p.x];const auto* b=find(cell,other);
                    const auto* an=find(neighbor,q.id);const auto* bn=find(neighbor,other);
                    if(b&&an&&bn)cost+=.5f+std::min(6.f,.035f*(distance(q.c,b->c)+distance(an->c,bn->c)));
                    else cost+=3.5f;
                }
                if(cost<bestCost-1e-5f||(std::abs(cost-bestCost)<1e-5f&&q.id==owner)){bestCost=cost;best=q.id;}
            }
            if(best!=owner){owner=best;++changed;}
        }
        if(!changed)break;
    }
    for(int y=0;y<h;++y)for(int x=0;x<w;++x)if(plan.labels.at<short>(y,x)!=cells[y*w+x].v[0].id)++plan.moved;
    return plan;
}

