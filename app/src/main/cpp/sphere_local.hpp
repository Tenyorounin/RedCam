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
// One coherent foreground band, evaluated analytically rather than as
// independently moving mesh vertices. x taper stays outside the supported
// structure and falls to zero before other already registered boundaries.
struct EdgeBand {
    int a=-1,b=-1;
    float x=0,top=0,bottom=0,dy=0,slope=0,split=.5f;
    float leftA=0,rightA=0,leftB=0,rightB=0;
    float improvement=0;
    int supports=0,validatedBands=0;
    float vertical(float y) const {
        const float v=std::max(top,std::min(bottom,y))-(top+bottom)*.5f;
        return (dy+slope*v)*smooth((y-(top-47.f))/43.f)*smooth(((bottom+52.f)-y)/38.f);
    }
    float shift(int id,float u,float v) const {
        if(id!=a&&id!=b)return 0.f;
        float dx=u-x;while(dx>localW/2)dx-=localW;while(dx<-localW/2)dx+=localW;
        float left=id==a?leftA:leftB,right=id==a?rightA:rightB;
        float edge=dx<0?left+dx:right-dx;
        // Constant horizontal displacement inside the entire structure.
        float wx=smooth(edge/40.f);
        return vertical(v)*wx*(id==a?-split:1.f-split);
    }
};
// Analytic, strain-limited transition for a verified narrow ground seam.
// The relative displacement remains fixed in its core. Only the common
// position and the blend into the surrounding surface are optimized.
static float narrowEase(float t){
    t=clamp01(t);constexpr float e=.22f;
    auto ramp=[](float x){constexpr float a=.22f;return .5f*(x-a/float(CV_PI)*std::sin(float(CV_PI)*x/a))/(1.f-a);};
    if(t<e)return ramp(t);
    if(t>1.f-e)return 1.f-ramp(1.f-t);
    return (t-.5f*e)/(1.f-e);
}
struct NarrowWarp {
    int a=-1,b=-1;
    float x=0,top=0,bottom=0,widthA=42,widthB=42;
    Vec2f da=Vec2f(0,0),db=Vec2f(0,0);
    bool legacy=false;
    // Common-mode ground displacement, evaluated identically for both
    // source views. Relative alignment at the seam is preserved.
    float commonY=0,commonTilt=0,commonLeft=48,commonRight=32,commonStart=0,commonEnd=0;
    float common(float u,float v) const {
        if(std::abs(commonY)+std::abs(commonTilt)<1e-5f)return 0.f;
        float dx=u-x;while(dx>localW/2)dx-=localW;while(dx<-localW/2)dx+=localW;
        float width=dx<0?commonLeft:commonRight;
        if(std::abs(dx)>=width||v<=commonStart||v>=commonEnd)return 0.f;
        float wx=smooth(1.f-std::abs(dx)/width);
        float wy=smooth((v-commonStart)/12.f)*smooth((commonEnd-v)/22.f);
        return (commonY+commonTilt*dx)*wx*wy;
    }
    Vec2f direct(int id,float u,float v) const {
        if(id!=a&&id!=b)return Vec2f(0,0);
        float dx=u-x;while(dx>localW/2)dx-=localW;while(dx<-localW/2)dx+=localW;
        float width=id==a?widthA:widthB;
        // Fast rejection outside the compact support, including the
        // periodic longitude. The rest of the sphere is untouched.
        float start=std::max(localH*.50f,top-30.f);
        if(std::abs(dx)>=30.f+width||v<=start||v>=bottom+42.f)return Vec2f(0,0);
        auto ease=[&](float t){return legacy?smooth(t):narrowEase(t);};
        float wx=ease((30.f+width-std::abs(dx))/width);
        float wy=ease((v-start)/std::max(8.f,top-start))*ease((bottom+42.f-v)/42.f);
        return (id==a?da:db)*(wx*wy);
    }
    Vec2f shift(int id,float u,float v)const{
        if(id!=a&&id!=b)return Vec2f(0,0);
        if(!legacy)return direct(id,u,v)+Vec2f(0,common(u,v));
        // Reproduce Build 286's bilinear residual grid for the baseline
        // of the shape test. The candidate uses a continuous analytic map.
        float gx=u/localStep,gy=v/localStep;
        int ix=int(std::floor(gx)),iy=int(std::floor(gy));
        float fx=gx-ix,fy=gy-iy;
        float x0=float(ix*localStep),y0=float(iy*localStep);
        return (direct(id,x0,y0)*(1-fx)+direct(id,x0+localStep,y0)*fx)*(1-fy)
             +(direct(id,x0,y0+localStep)*(1-fx)+direct(id,x0+localStep,y0+localStep)*fx)*fy+Vec2f(0,common(u,v));
    }
};
struct LocalAlignment {
    std::vector<Mat> field, seamResidual;
    // Only set for a panorama with a trustworthy global level. A horizontal
    // horizon is a constant row; for an up/down panorama it is a constant
    // working-chart longitude (the final output is rotated by 90 degrees).
    Vec3f horizonGravity=Vec3f(0,0,0);
    void protectHorizon(const Vec3f& ray,Vec2f& shift) const {
        if(std::abs(horizonGravity[1])>.99f){
            shift[1]*=smooth(std::abs(ray[1])/.06975647f);
        }else if(std::abs(horizonGravity[0])+std::abs(horizonGravity[2])>.9f){
            const float radial=std::hypot(ray[0],ray[2]);
            if(radial>1e-5f){
                const float distance=std::abs(ray[0]*horizonGravity[0]+ray[2]*horizonGravity[2])/radial;
                shift[0]*=smooth(distance/.06975647f);
            }
        }
    }

    std::string seamResidualDiagnostics="{}",narrowSeamDiagnostics="{}",visibleShapeDiagnostics="{}";
    std::vector<int> accepted;
    std::vector<LocalPair> pairs;
    std::vector<LocalMatch> measurements,edgeMeasurements;
    std::vector<LocalPair> edgePairs;
    std::vector<EdgeBand> bands;
    std::vector<NarrowWarp> narrowWarps;
    int count=0;
    int rewCorners=0,rewEdges=0,rewFitted=0;
    std::vector<uchar> rewApplied;
    double rewErrorBefore=0,rewErrorAfter=0;
    static Vec2f sampleField(const std::vector<Mat>& maps,int id,float x,float y) {
        if(id<0||id>=static_cast<int>(maps.size())||maps[id].empty())return Vec2f(0,0);
        const auto& m=maps[id];
        float gx=x/localStep,gy=std::max(0.f,std::min(float(m.rows-1),y/localStep));
        int ix=static_cast<int>(std::floor(gx)),iy=static_cast<int>(gy);
        float fx=gx-ix,fy=gy-iy;
        ix=(ix%m.cols+m.cols)%m.cols;int jx=(ix+1)%m.cols,jy=std::min(m.rows-1,iy+1);
        return (m.at<Vec2f>(iy,ix)*(1-fx)+m.at<Vec2f>(iy,jx)*fx)*(1-fy)
             +(m.at<Vec2f>(jy,ix)*(1-fx)+m.at<Vec2f>(jy,jx)*fx)*fy;
    }
    Vec2f baseOffset(int id,float x,float y) const {return sampleField(field,id,x,y);}
    Vec2f residualOffset(int id,float x,float y) const {
        Vec2f d=sampleField(seamResidual,id,x,y);
        for(const auto& warp:narrowWarps)d+=warp.shift(id,x,y);
        return d;
    }
    Vec2f offset(int id,float x,float y) const {
        float dy=0.f;
        for(const auto& band:bands)dy+=band.shift(id,x,y);
        return Vec2f(0,dy)+baseOffset(id,x,y+dy);
    }
};
inline Vec3f localRay(float x,float y){
    float yaw=(x+.5f)*(2.f*CV_PI/localW)-CV_PI,v=(y+.5f)*(CV_PI/localH);
    float s=std::sin(v);return Vec3f(std::sin(yaw)*s,-std::cos(v),std::cos(yaw)*s);
}
inline bool projectLocalBase(const Frame& f,int id,const LocalAlignment& local,const Vec3f& ray,
                          float u,float v,float& x,float& y,float& score){
    if(!project(f,ray,x,y,score))return false;
    // Avoid a second local floor warp where the joint plane is active,
    // but keep previously accepted architecture offsets outside that area.
    Vec2f d=local.offset(id,u,v);
    if(f.jointGround){
        const float w=jointWeight(f,ray);
        // REW is measured on the actual joint projection, not on the
        // old rotation-only floor. Do not suppress its verified residual.
        if(id<int(local.rewApplied.size())&&local.rewApplied[id]){
            Vec2f elastic=local.baseOffset(id,u,v);
            d=elastic+(d-elastic)*(1.f-w);
        }else d*=1.f-w;
    }
    local.protectHorizon(ray,d);
    if(std::abs(d[0])+std::abs(d[1])>.03f){
        float px,py,ps;
        // Never silently switch to the unwarped image when the corrected
        // ray leaves the source. That creates a second, unplanned seam.
        if(!project(f,localRay(u+d[0],v+d[1]),px,py,ps))return false;
        x=px;y=py;score=ps;
    }
    return true;
}
inline bool projectLocal(const Frame& f,int id,const LocalAlignment& local,const Vec3f& ray,
                          float u,float v,float& x,float& y,float& score){
    // Compose the residual in output coordinates with the already solved
    // REW/plane map: do not replace it or add a second image resampling.
    Vec2f d=local.residualOffset(id,u,v);
    local.protectHorizon(ray,d);
    if(std::abs(d[0])+std::abs(d[1])>.03f)
        return projectLocalBase(f,id,local,localRay(u+d[0],v+d[1]),u+d[0],v+d[1],x,y,score);
    return projectLocalBase(f,id,local,ray,u,v,x,y,score);
}
struct ProjectedPatch {
    Rect roi;
    Mat high,valid,validHorizontal,validVertical;
    bool patch(int x,int y)const{
        return roi.contains(Point(x,y))&&valid.at<uchar>(y-roi.y,x-roi.x)!=0;
    }
};
static ProjectedPatch projectedPatch(const Frame& frame,const LocalAlignment* local=nullptr,int id=-1,bool edgeProfiles=false){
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
    if(local||edgeProfiles){
        erode(mask(out.roi),out.validHorizontal,getStructuringElement(MORPH_RECT,Size(9,25)),Point(-1,-1),1,BORDER_CONSTANT,Scalar(0));
        erode(mask(out.roi),out.validVertical,getStructuringElement(MORPH_RECT,Size(25,9)),Point(-1,-1),1,BORDER_CONSTANT,Scalar(0));
    }
    return out;
}
static bool patchMatch(const ProjectedPatch& a,const ProjectedPatch& b,Point p,Point& q,float& quality,int s=18){
    constexpr int r=6;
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
// Compare entire held-out strips, not the individual patch centres that
// proposed an offset. This provides a check for wrong repeated stair edges
// and for degradation of a previously aligned part of the image.
static bool highSample(const ProjectedPatch& p,float x,float y,float& value){
    float u=x+localPad-p.roi.x,v=y-p.roi.y;
    int ix=int(std::floor(u)),iy=int(std::floor(v));
    if(ix<0||iy<0||ix+1>=p.high.cols||iy+1>=p.high.rows)return false;
    if(!p.valid.at<uchar>(iy,ix)||!p.valid.at<uchar>(iy+1,ix+1))return false;
    float fx=u-ix,fy=v-iy;
    value=(1-fy)*((1-fx)*p.high.at<float>(iy,ix)+fx*p.high.at<float>(iy,ix+1))
         +fy*((1-fx)*p.high.at<float>(iy+1,ix)+fx*p.high.at<float>(iy+1,ix+1));
    return true;
}
struct BandCorrelation {
    double a=0,b=0,aa=0,bb=0,ab=0;int n=0;
    void add(float x,float y){a+=x;b+=y;aa+=x*x;bb+=y*y;ab+=x*y;++n;}
    double correlation() const {
        if(n<24)return -2.;
        double va=aa-a*a/n,vb=bb-b*b/n;
        if(va<4*n||vb<4*n)return -2.;
        return (ab-a*b/n)/std::sqrt(va*vb);
    }
};
static bool checkBand(const ProjectedPatch& a,const ProjectedPatch& b,EdgeBand& model,float xmin,float xmax){
    double total=0.;int tested=0,improved=0,damaged=0;
    // x samples are deliberately offset from the 8-pixel detection grid.
    // Separate 12-row windows observe different step levels.
    int start=std::max(45,int(std::floor(model.top-47)));
    int stop=std::min(localH-45,int(std::ceil(model.bottom+16)));
    for(int y0=start;y0+12<=stop;y0+=12){
        BandCorrelation before,after;
        for(int y=y0+1;y<y0+12;y+=2)for(float x=xmin+2;x<=xmax-1;x+=3){
            if(x<0||x>=localW)continue;
            float va,vb,wa,wb;
            if(!highSample(a,x,y,va)||!highSample(b,x,y,vb)||
               !highSample(a,x,y-model.split*model.vertical(y),wa)||
               !highSample(b,x,y+(1.f-model.split)*model.vertical(y),wb))continue;
            before.add(va,vb);after.add(wa,wb);
        }
        double r0=before.correlation(),r1=after.correlation();
        if(r0<-1||r1<-1)continue;
        ++tested;total+=r1-r0;
        if(r1-r0>.15&&r1>.40)++improved;
        if(r0>.55&&r1<r0-.15)++damaged;
    }
    model.validatedBands=improved;model.improvement=tested?float(total/tested):0.f;
    return tested>=4&&improved>=3&&damaged==0&&model.improvement>.18f;
}
static void alignEdgeProfiles(const std::vector<Frame>& frames,LocalAlignment& out,const std::function<void(const std::string&)>& report){
    const int n=static_cast<int>(frames.size());
    report("OpenCV: checking complete foreground edge sequences");
    // A rotation-only camera solution is already good far away. More
    // isolated offsets there tended to bend architecture. Restrict this
    // model to actual adjacent middle-ring foreground overlaps.
    auto eligible=[&](int i,int j){
        int a=frames[i].target,b=frames[j].target;
        const bool middle=a>=9&&a<=18&&b>=9&&b<=18&&(std::abs(a-b)==1||std::abs(a-b)==9);
        const bool upper=a>=19&&a<=26&&b>=19&&b<=26&&(std::abs(a-b)==1||std::abs(a-b)==7);
        return middle||upper;
    };
    std::vector<ProjectedPatch> patches(n);std::vector<char> needed(n,0),used(n,0);
    for(const auto& p:out.pairs)if(eligible(p.a,p.b))needed[p.a]=needed[p.b]=1;
    for(int i=0;i<n;++i)if(needed[i])patches[i]=projectedPatch(frames[i],&out,i);
    for(const auto& pair:out.pairs){
        int i=pair.a,j=pair.b;if(!eligible(i,j))continue;
        const auto& a=patches[i];const auto& b=patches[j];
        const bool upper=frames[i].target>=19&&frames[i].target<=26;
        // Upper-ring architecture occupies the top of the sphere. Avoid
        // fitting floor or moving pedestrian edges as ceiling beams.
        Rect zone=upper?Rect(localPad,int(localH*.12f),localW,int(localH*.34f))
                       :Rect(localPad,int(localH*.46f),localW,int(localH*.24f));
        Rect overlap=a.roi&b.roi&zone;
        if(overlap.empty())continue;
        LocalPair stats{i,j};
        struct Key{float texture;Point p;};std::vector<Key> keys;
        for(int y=((overlap.y+5)/8)*8+2;y<overlap.br().y;y+=8)for(int x=localPad+((overlap.x-localPad+7)/8)*8;x<overlap.br().x;x+=8){
            Point q(x,y);
            if(!profileValid(a,q,true)||!profileValid(b,q,true))continue;
            float sx,sy,sa,sb;auto ray=localRay(x-localPad,y);
            if(!projectLocal(frames[i],i,out,ray,x-localPad,y,sx,sy,sa)||
               !projectLocal(frames[j],j,out,ray,x-localPad,y,sx,sy,sb)||std::abs(sa-sb)>.32f)continue;
            float texture=profileTexture(a,q,true);
            if(texture>0)keys.push_back({texture,q});
        }
        std::sort(keys.begin(),keys.end(),[](const Key& a,const Key& b){return a.texture>b.texture;});
        std::vector<Point> chosen;std::vector<LocalMatch> matches;
        for(auto k:keys){
            bool close=false;for(auto v:chosen)if(norm(v-k.p)<9){close=true;break;}
            if(close)continue;chosen.push_back(k.p);
            Point q,back;float p1,p2;
            if(profileMatch(a,b,k.p,true,q,p1)&&profileMatch(b,a,q,true,back,p2)&&norm(back-k.p)<=1.5){
                auto d=q-k.p;
                matches.push_back({i,j,Point2f(k.p.x-localPad,k.p.y),Point2f(d),std::min(p1,p2)});
            }
            if(chosen.size()>=140)break;
        }
        stats.raw=int(matches.size());
        // Seek one consensus spanning several distinct levels; a run of
        // similar matches on just one grout line cannot activate this.
        std::vector<LocalMatch> cluster;
        for(const auto& s:matches){
            if(std::abs(s.d.y)<(upper?2.f:3.f)||std::abs(s.d.y)>(upper?14.f:10.f))continue;
            std::vector<LocalMatch> trial;
            for(const auto& m:matches)if(std::abs(m.d.y-s.d.y)<=1.5f&&
                    std::abs(m.p.x-s.p.x)<=48&&std::abs(m.p.y-s.p.y)<=90)trial.push_back(m);
            if(trial.size()>cluster.size())cluster=std::move(trial);
        }
        if(cluster.size()<6||used[i]||used[j]){out.edgePairs.push_back(stats);continue;}
        std::vector<float> shifts;float xmin=localW,xmax=0,top=localH,bottom=0;
        for(auto m:cluster){
            shifts.push_back(m.d.y);xmin=std::min(xmin,m.p.x);xmax=std::max(xmax,m.p.x);
            float mid=m.p.y+m.d.y*.5f;top=std::min(top,mid);bottom=std::max(bottom,mid);
        }
        std::sort(shifts.begin(),shifts.end());
        float dy=shifts[shifts.size()/2];
        std::vector<int> levels;
        for(const auto& m:cluster){int level=int((m.p.y+m.d.y*.5f)/12.f);
            if(std::find(levels.begin(),levels.end(),level)==levels.end())levels.push_back(level);}
        if(levels.size()<4||xmax-xmin<16||bottom-top<28||bottom-top>(upper?160:105)){out.edgePairs.push_back(stats);continue;}
        EdgeBand model;model.a=i;model.b=j;model.x=(xmin+xmax)*.5f;model.top=top;model.bottom=bottom;
        // Fit just one affine progression of displacement with depth in
        // screen space. No separate step-by-step scale or local edge splats.
        float meanY=0,meanD=0;
        for(const auto& m:cluster){meanY+=m.p.y+m.d.y*.5f;meanD+=m.d.y;}
        meanY/=cluster.size();meanD/=cluster.size();
        float cov=0,var=0;
        for(const auto& m:cluster){float t=m.p.y+m.d.y*.5f-meanY;
            cov+=t*(m.d.y-meanD);var+=t*t;}
        model.slope=std::max(-.04f,std::min(.04f,cov/std::max(1.f,var)));
        model.dy=meanD+model.slope*((top+bottom)*.5f-meanY);
        model.supports=int(cluster.size());
        // Preserve other already registered seams. Reduce the available
        // support on the side toward their independently verified points.
        auto extent=[&](int id,bool left){
            float limit=160.f;
            for(const auto& q:out.measurements){
                if((q.a!=id&&q.b!=id)||(q.a==i&&q.b==j)||norm(q.d)>4.f||
                   q.p.y<top-47||q.p.y>bottom+52)continue;
                float dx=q.p.x-model.x;while(dx>localW/2)dx-=localW;while(dx<-localW/2)dx+=localW;
                if((left?dx<0:dx>0)&&std::abs(dx)>32)
                    limit=std::min(limit,std::abs(dx)-10.f);
            }
            return limit;
        };
        model.leftA=extent(i,true);model.rightA=extent(i,false);
        model.leftB=extent(j,true);model.rightB=extent(j,false);
        float need=(xmax-xmin)*.5f+40.f;
        // Candidate models use identical vertical geometry across all
        // levels. Prefer anchoring the existing image with the stronger
        // coherent horizontal structure when its validation is comparable.
        auto structure=[&](const ProjectedPatch& p){
            float score=0;
            Rect r=p.roi&Rect(localPad+int(model.x-160),int(top),320,int(bottom-top)+1);
            for(int y=r.y;y<r.br().y;y+=4)for(int x=r.x;x<r.br().x;x+=6){
                float f=profileTexture(p,Point(x,y),true);
                if(f>5)score+=std::min(f,25.f);
            }
            return score;
        };
        float sa=structure(a),sb=structure(b);
        EdgeBand best;float bestScore=-1e9f;
        for(float split:{0.f,.5f,1.f}){
            EdgeBand candidate=model;candidate.split=split;
            if(split>0&&(model.leftA<need||model.rightA<need))continue;
            if(split<1&&(model.leftB<need||model.rightB<need))continue;
            if(!checkBand(a,b,candidate,xmin,xmax))continue;
            float quality=candidate.improvement;
            if(split==0&&sa>1.15f*sb)quality+=.08f;
            if(split==1&&sb>1.15f*sa)quality+=.08f;
            if(split==.5f)quality+=.015f;
            if(quality>bestScore){bestScore=quality;best=candidate;}
        }
        if(best.a>=0){
            out.bands.push_back(best);used[i]=used[j]=1;
            stats.accepted=int(cluster.size());stats.medianShift=std::abs(dy);
            out.edgeMeasurements.insert(out.edgeMeasurements.end(),cluster.begin(),cluster.end());
            out.accepted[i]+=stats.accepted;out.accepted[j]+=stats.accepted;
        }
        out.edgePairs.push_back(stats);
    }
    report("OpenCV: "+std::to_string(out.bands.size())+" validated coherent structural bands (middle and upper rings)");
}

// Fixed-size seam optimization: prefer a source that can preserve continuity
// across content, rather than an arbitrary equal-distance-to-edge boundary.
// No graph-cut or full-resolution multi-image buffers.
struct SeamCandidate {short id=-1;float score=-2;Vec3b c=Vec3b(0,0,0);};
struct SeamCell {SeamCandidate v[4];};
struct SeamPlan {Mat labels;int moved=0,groundPathMoved=0,groundPaths=0;double groundCostBefore=0,groundCostAfter=0;};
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
    // On ground, middle-ring storefronts and upper-ring beams, optimize an entire continuous boundary at
    // once. Independent cell updates cannot move a seam across several
    // pavers to a less visible path. This bounded DP never warps a source:
    // it chooses which already projected, genuinely covered pixel to use.
    constexpr int radius=24,choices=2*radius+1;
    const float inf=1e8f;
    auto wrap=[&](int x){return (x%w+w)%w;};
    auto candidate=[&](int x,int y,short id){return find(cells[y*w+wrap(x)],id);};
    auto luma=[](Vec3b c){return .114f*c[0]+.587f*c[1]+.299f*c[2];};
    auto pathDistance=[&](int a,int b){int d=std::abs(wrap(a)-wrap(b));return std::min(d,w-d);};
    auto solvePath=[&](const std::vector<Point>& run,short left,short right){
        if(run.size()<10)return;
        auto cost=[&](int row,int base,int off){
            if(row<h*45/100&&std::abs(off)>12)return inf;
            int cut=base+off;
            const auto* a=candidate(cut,row,left);const auto* b=candidate(cut,row,right);
            const auto* c=candidate(cut+1,row,left);const auto* d=candidate(cut+1,row,right);
            if(!a||!b||!c||!d)return inf;
            // Difference in directional gradients: a grout line present
            // on just one side is expensive even if its two tile colours
            // happen to be nearly identical.
            float grad=0.f;
            for(int x:{cut,cut+1}){
                const auto* ap=candidate(x,row+1,left);const auto* am=candidate(x,row-1,left);
                const auto* bp=candidate(x,row+1,right);const auto* bm=candidate(x,row-1,right);
                if(ap&&am&&bp&&bm)grad+=.5f*std::abs((luma(ap->c)-luma(am->c))-(luma(bp->c)-luma(bm->c)));
            }
            float value=1.f+.035f*(distance(a->c,b->c)+distance(c->c,d->c))+.055f*grad;
            short target=off>0?left:right;
            for(int x=std::min(base,cut)+1;x<=std::max(base,cut);++x){
                int xx=wrap(x);short old=plan.labels.at<short>(row,xx);
                if(old!=left&&old!=right)return inf;
                const auto* q=candidate(x,row,target);if(!q)return inf;
                const auto& cell=cells[row*w+xx];
                float loss=cell.v[0].score-q->score;
                if(loss>.26f)return inf;
                value+=3.f*std::max(0.f,loss);
            }
            return value;
        };
        std::vector<std::array<float,choices>> dp(run.size());
        std::vector<std::array<short,choices>> prev(run.size());
        float baseline=0;
        for(size_t r=0;r<run.size();++r){
            int y=run[r].y,base=run[r].x;
            float c0=cost(y,base,0);if(c0>=inf)return;
            baseline+=c0;
            if(r)baseline+=.25f*pathDistance(base,run[r-1].x);
            dp[r].fill(inf);prev[r].fill(-1);
            for(int k=0;k<choices;++k){
                int off=k-radius;if((r==0||r+1==run.size())&&off!=0)continue;
                float c=cost(y,base,off);if(c>=inf)continue;
                if(!r){dp[r][k]=c;continue;}
                for(int j=0;j<choices;++j){
                    int delta=pathDistance(base+off,run[r-1].x+j-radius);
                    if(delta>4||dp[r-1][j]>=inf)continue;
                    float value=c+dp[r-1][j]+.25f*delta;
                    if(value<dp[r][k]){dp[r][k]=value;prev[r][k]=short(j);}
                }
            }
        }
        const float optimum=dp.back()[radius];
        // Anchor both ends; reject small, ambiguous improvements.
        if(optimum>=inf||optimum>baseline*.88f)return;
        std::vector<int> path(run.size());int k=radius;
        for(int r=int(run.size())-1;r>=0;--r){if(k<0)return;path[r]=k-radius;k=prev[r][k];}
        int changed=0;
        for(size_t r=0;r<run.size();++r){
            int base=run[r].x,cut=base+path[r],y=run[r].y;
            short target=path[r]>0?left:right;
            for(int x=std::min(base,cut)+1;x<=std::max(base,cut);++x){
                auto& old=plan.labels.at<short>(y,wrap(x));if(old!=target){old=target;++changed;}
            }
        }
        if(changed){plan.groundPathMoved+=changed;++plan.groundPaths;plan.groundCostBefore+=baseline;plan.groundCostAfter+=optimum;}
    };
    // Enumerate actual directed boundaries instead of assuming that an
    // owner to the left always has a smaller target index or is in the
    // same capture ring. Mixed middle/lower and reverse seams are common.
    std::set<std::pair<int,int>> directed;
    for(int y=10;y<h-10;++y)for(int x=0;x<w;++x){
        int a=plan.labels.at<short>(y,x),b=plan.labels.at<short>(y,wrap(x+1));
        if(a>=0&&b>=0&&a!=b)directed.emplace(a,b);
    }
    for(auto pair:directed){
        const int ia=pair.first,ib=pair.second;
        std::vector<Point> run;
        auto flush=[&](){solvePath(run,short(ia),short(ib));run.clear();};
        for(int y=10;y<h-10;++y){
            if(y<h*45/100){
                int a=frames[ia].target,b=frames[ib].target;
                bool upper=a>=19&&a<=26&&b>=19&&b<=26&&
                    (std::abs(a-b)==1||std::abs(a-b)==7)&&y>=int(h*.10f);
                bool middle=a>=9&&a<=18&&b>=9&&b<=18&&
                    (std::abs(a-b)==1||std::abs(a-b)==9)&&y>=int(h*.36f);
                if(!(upper||middle)){flush();continue;}
            }
            int cut=-1,count=0;
            for(int x=0;x<w;++x)if(plan.labels.at<short>(y,x)==ia&&plan.labels.at<short>(y,wrap(x+1))==ib){cut=x;++count;}
            if(count!=1){flush();continue;}
            if(!run.empty()&&pathDistance(cut,run.back().x)>4)flush();
            run.emplace_back(cut,y);
        }flush();
    }
    if(plan.groundPaths)report("OpenCV: optimized "+std::to_string(plan.groundPaths)+" continuous structural seam paths");
    for(int y=0;y<h;++y)for(int x=0;x<w;++x)if(plan.labels.at<short>(y,x)!=cells[y*w+x].v[0].id)++plan.moved;
    return plan;
}

// The camera graph can connect an image indirectly through another ring
// even when its immediate neighbor has no reliable match. Re-measure the
// remaining *actual* boundaries after REW, rather than fitting those pairs
// on raw images again. Use coherent local translations only if independent
// texture windows verify the result.
static bool refineRemainingSeams(const std::vector<Frame>& frames,LocalAlignment& local,
        const Mat& owners,const std::function<void(const std::string&)>& report){
    const int w=owners.cols,h=owners.rows,n=int(frames.size());
    struct Region {int a,b;Point2f p;float priority=0;};
    std::vector<Region> regions;
    std::map<std::array<int,4>,std::pair<Point2f,int>> bins;
    // Include every actual seam orientation in the lower middle and ground
    // bands; no restriction to nominal adjacent targets.
    for(int y=h*45/100;y<h*89/100;++y)for(int x=0;x<w;++x){
        int a=owners.at<short>(y,x);if(a<0)continue;
        for(Point q:{Point((x+1)%w,y),Point(x,y+1)}){
            int b=owners.at<short>(q);if(b<0||a==b)continue;
            int i=std::min(a,b),j=std::max(a,b);
            Point2f p((x+.5f)*localW/w-.5f,(y+.5f)*localH/h-.5f);
            auto& bin=bins[{i,j,int(p.x/60),int(p.y/60)}];
            bin.first+=p;++bin.second;
        }
    }
    std::vector<ProjectedPatch> patches(n);
    std::vector<char> needed(n,0);
    for(const auto& e:bins)if(e.second.second>=3){needed[e.first[0]]=needed[e.first[1]]=1;}
    report("REW: checking actual post-alignment source boundaries");
    for(int i=0;i<n;++i)if(needed[i])patches[i]=projectedPatch(frames[i],&local,i);
    auto wrap=[](float x){while(x<0)x+=localW;while(x>=localW)x-=localW;return x;};
    auto distance=[&](Point2f a,Point2f b){float dx=std::abs(a.x-b.x);dx=std::min(dx,localW-dx);return std::hypot(dx,a.y-b.y);};
    // Texture window correlation, with only common valid source samples.
    auto corr=[&](int a,int b,Point2f p,Point2f da,Point2f db){
        BandCorrelation c;
        for(int y=-6;y<=6;y+=2)for(int x=-6;x<=6;x+=2){
            float va,vb;
            if(!highSample(patches[a],wrap(p.x+x+da.x),p.y+y+da.y,va)||
               !highSample(patches[b],wrap(p.x+x+db.x),p.y+y+db.y,vb))continue;
            c.add(va,vb);
        }
        return c.correlation();
    };
    for(const auto& e:bins){
        if(e.second.second<3)continue;
        Region r{e.first[0],e.first[1],e.second.first*(1.f/e.second.second)};
        double sum=0;int count=0;
        for(int y=-24;y<=24;y+=12)for(int x:{-12,0,12}){
            auto c=corr(r.a,r.b,r.p+Point2f(float(x),float(y)),{0,0},{0,0});
            if(c>-1){sum+=c;++count;}
        }
        // Insufficient common texture is not evidence of alignment.
        if(count<3||sum/count>.62)continue;
        r.priority=float(1.-sum/count)+.007f*std::min(40,e.second.second);
        regions.push_back(r);
    }
    std::sort(regions.begin(),regions.end(),[](const auto& a,const auto& b){return a.priority>b.priority;});
    if(regions.size()>112)regions.resize(112);
    struct Trial {Region r;Point2f shift;float split=0.5f;int tracks=0,windows=0;double before=0,after=0,merit=0;};
    std::vector<Trial> trials;
    int checked=0,coherent=0;
    // The larger search is justified only at unresolved, textured seams,
    // bounded to 32 px on the 1536x768 registration sphere.
    for(const auto& r:regions){
        ++checked;
        if(checked%16==0)report("REW: checking residual seam "+std::to_string(checked)+"/"+std::to_string(regions.size()));
        const auto& a=patches[r.a];const auto& b=patches[r.b];
        struct Match {Point2f p,d;};
        std::vector<Match> matches;
        for(int oy=-30;oy<=30;oy+=15)for(int ox=-30;ox<=30;ox+=15){
            Point p(cvRound(wrap(r.p.x+ox))%localW+localPad,cvRound(r.p.y+oy)),q,back;float fwd,rev;
            if(!patchMatch(a,b,p,q,fwd,32)||!patchMatch(b,a,q,back,rev,32)||
               norm(back-p)>1.5||std::min(fwd,rev)<.76f)continue;
            Point2f d(float(q.x-p.x),float(q.y-p.y));
            if(norm(d)>32.)continue;
            matches.push_back({Point2f(float(ox),float(oy)),d});
        }
        if(matches.size()<5)continue;
        std::vector<Match> best;
        for(const auto& m:matches){
            std::vector<Match> group;
            for(const auto& k:matches)if(norm(m.d-k.d)<=3.5)group.push_back(k);
            if(group.size()>best.size())best=std::move(group);
        }
        // Distinct patches in both spatial dimensions are required; a
        // repeated grout stripe or a single moving person is not enough.
        if(best.size()<5||best.size()*2<matches.size())continue;
        float minX=1000,maxX=-1000,minY=1000,maxY=-1000;Point2f d(0,0);
        for(const auto& m:best){minX=std::min(minX,m.p.x);maxX=std::max(maxX,m.p.x);
            minY=std::min(minY,m.p.y);maxY=std::max(maxY,m.p.y);d+=m.d;}
        d*=1.f/best.size();
        if(maxX-minX<25||maxY-minY<25||norm(d)<2.5f)continue;
        ++coherent;
        // Anchor the established ground plane where it has genuine
        // support; otherwise split the correction symmetrically.
        const auto ray=localRay(r.p.x,r.p.y);
        float wa=jointWeight(frames[r.a],ray),wb=jointWeight(frames[r.b],ray);
        float split=.5f;
        if(norm(d)<=20.){
            if(wa>.5f&&wb<.1f)split=0.f;
            if(wb>.5f&&wa<.1f)split=1.f;
        }
        double before=0,after=0;int nw=0,better=0,worse=0;
        // Hold-out patch centers offset from the measurement lattice.
        // Validate the same pair on both sides of the actual boundary.
        for(int oy=-24;oy<=24;oy+=12)for(int ox=-24;ox<=24;ox+=12){
            Point2f p=r.p+Point2f(float(ox+5),float(oy+5));
            double c0=corr(r.a,r.b,p,{0,0},{0,0});
            double c1=corr(r.a,r.b,p,d*(-split),d*(1.f-split));
            if(c0<-1||c1<-1)continue;
            before+=c0;after+=c1;++nw;
            if(c1-c0>.12&&c1>.43)++better;
            if(c0>.50&&c1<c0-.15)++worse;
        }
        if(nw<6||better<4||worse>nw/8||after/nw<.40||(after-before)/nw<.16)continue;
        trials.push_back({r,d,split,int(best.size()),nw,before/nw,after/nw,(after-before)/nw});
    }
    std::sort(trials.begin(),trials.end(),[](const auto& a,const auto& b){return a.merit>b.merit;});
    local.seamResidual.resize(n);
    constexpr int gw=localW/localStep,gh=localH/localStep+1;
    std::vector<Trial> accepted;
    std::ostringstream log;
    log<<"{\"testedRegions\":"<<checked<<",\"coherentRegions\":"<<coherent<<",\"validatedRegions\":"<<trials.size()<<",\"applied\":[";
    for(const auto& t:trials){
        bool conflicts=false;
        for(const auto& q:accepted)if((t.r.a==q.r.a||t.r.a==q.r.b||t.r.b==q.r.a||t.r.b==q.r.b)&&distance(t.r.p,q.r.p)<156.f){
            conflicts=true;break;
        }
        if(conflicts)continue;
        for(int id:{t.r.a,t.r.b}){
            Point2f shift=t.shift*(id==t.r.a?-t.split:1.f-t.split);
            if(norm(shift)<.05)continue;
            if(local.seamResidual[id].empty())local.seamResidual[id]=Mat::zeros(gh,gw,CV_32FC2);
            auto& field=local.seamResidual[id];
            // Wide, smooth taper so the translation cannot create another
            // hard step or significantly shear neighboring structure.
            for(int gy=0;gy<gh;++gy)for(int gx=0;gx<gw;++gx){
                float r=distance(t.r.p,Point2f(float(gx*localStep),float(gy*localStep)));
                float weight=smooth((77.f-r)/37.f);
                field.at<Vec2f>(gy,gx)+=Vec2f(shift.x,shift.y)*weight;
            }
        }
        if(!accepted.empty())log<<",";
        log<<"{\"a\":"<<t.r.a<<",\"b\":"<<t.r.b<<",\"targetA\":"<<frames[t.r.a].target<<",\"targetB\":"<<frames[t.r.b].target
           <<",\"x\":"<<t.r.p.x<<",\"y\":"<<t.r.p.y<<",\"dx\":"<<t.shift.x<<",\"dy\":"<<t.shift.y
           <<",\"matches\":"<<t.tracks<<",\"holdoutWindows\":"<<t.windows<<",\"correlationBefore\":"<<t.before<<",\"correlationAfter\":"<<t.after<<"}";
        accepted.push_back(t);
    }
    log<<"],\"appliedRegions\":"<<accepted.size()<<"}";
    local.seamResidualDiagnostics=log.str();
    report("REW: "+std::to_string(accepted.size())+" independently validated residual boundary repairs");
    return !accepted.empty();
}

// The normal REW patches require a 15x15 valid interior in both views.
// A nearly edge-to-edge pair can have less than that in common even though
// it shares an entire vertical seam. Match the actual corrected source
// samples in a small, oversampled strip, without eroding the longitude
// coverage away. No source pixels are invented or stretched at the border.
struct NarrowStrip {
    Mat gradient,valid,chroma1,chroma2;
};
static NarrowStrip narrowStrip(const Frame& frame,int id,const LocalAlignment& local,
        float left,float top,int width,int height,int scale,bool colorEdges=false){
    Mat gray(height,width,CV_32F,Scalar(0)),mask(height,width,CV_8U,Scalar(0)),chroma1,chroma2;
    if(colorEdges){chroma1=Mat::zeros(height,width,CV_32F);chroma2=Mat::zeros(height,width,CV_32F);}
    parallel_for_(Range(0,height),[&](const Range& rows){
        for(int y=rows.start;y<rows.end;++y)for(int x=0;x<width;++x){
            float u=left+float(x)/scale,v=top+float(y)/scale,sx,sy,score;
            if(projectLocal(frame,id,local,localRay(u,v),u,v,sx,sy,score)){
                auto rgb=color(frame,{id,sx,sy,score});
                gray.at<float>(y,x)=luminance(rgb);
                if(colorEdges){
                    chroma1.at<float>(y,x)=rgb[2]-rgb[0];
                    chroma2.at<float>(y,x)=rgb[1]-.5f*(rgb[0]+rgb[2]);
                }
                mask.at<uchar>(y,x)=255;
            }
        }
    });
    NarrowStrip out;out.gradient=Mat::zeros(height,width,CV_32F);out.valid=Mat::zeros(height,width,CV_8U);
    if(colorEdges){out.chroma1=Mat::zeros(height,width,CV_32F);out.chroma2=Mat::zeros(height,width,CV_32F);}
    // The vertically oriented derivative sees horizontal grout/step edges
    // with only one valid column, and never sees invalid black borders.
    for(int y=2;y<height-2;++y)for(int x=0;x<width;++x){
        if(mask.at<uchar>(y-2,x)&&mask.at<uchar>(y,x)&&mask.at<uchar>(y+2,x)){
            out.gradient.at<float>(y,x)=gray.at<float>(y+2,x)-gray.at<float>(y-2,x);
            if(colorEdges){
                out.chroma1.at<float>(y,x)=chroma1.at<float>(y+2,x)-chroma1.at<float>(y-2,x);
                out.chroma2.at<float>(y,x)=chroma2.at<float>(y+2,x)-chroma2.at<float>(y-2,x);
            }
            out.valid.at<uchar>(y,x)=255;
        }
    }
    return out;
}
struct NarrowScore {
    BandCorrelation before,after;
    int possible=0;
    double gain()const{return after.correlation()-before.correlation();}
    bool usable()const{return before.correlation()>-1.5&&after.correlation()>-1.5
        &&after.n>=80&&after.n>=possible*.72;}
};
struct NarrowFit {
    Point a,b;double before=-2,after=-2;int samples=0,better=0,worse=0;
    bool valid=false;
};
// Coordinates are in oversampled strip pixels. Split the fit/holdout by
// spatial blocks, not adjacent pixels from the same texture patch.
static NarrowScore narrowScore(const NarrowStrip& a,const NarrowStrip& b,
        Point da,Point db,Rect window,int partition,int scale){
    NarrowScore out;
    for(int y=window.y;y<window.br().y;y+=2){
        if(partition>=0&&((y-window.y)/(6*scale))%2!=partition)continue;
        for(int x=window.x;x<window.br().x;x+=2){
            if(!a.valid.at<uchar>(y,x)||!b.valid.at<uchar>(y,x))continue;
            ++out.possible;
            if(!a.valid.at<uchar>(y+da.y,x+da.x)||!b.valid.at<uchar>(y+db.y,x+db.x))continue;
            out.before.add(a.gradient.at<float>(y,x),b.gradient.at<float>(y,x));
            out.after.add(a.gradient.at<float>(y+da.y,x+da.x),b.gradient.at<float>(y+db.y,x+db.x));
        }
    }
    return out;
}
static NarrowFit fitNarrowStrip(const NarrowStrip& a,const NarrowStrip& b,Rect window,
        int scale,bool fixedB,int maxX,int maxY){
    NarrowFit best;
    double merit=-1e9;
    struct Trial{Point d;double merit;};
    std::vector<Trial> tested;
    for(int dy=-maxY*scale;dy<=maxY*scale;dy+=scale)
        for(int dx=-maxX*scale;dx<=maxX*scale;dx+=scale){
            Point d(dx,dy),da=fixedB?-d:Point(-dx/2,-dy/2),db=fixedB?Point():da+d;
            auto s=narrowScore(a,b,da,db,window,0,scale);
            if(!s.usable())continue;
            double value=s.after.correlation()-.003*norm(d)/scale;
            tested.push_back({d,value});
            if(value>merit){merit=value;best.a=da;best.b=db;}
        }
    if(tested.empty())return best;
    const Point d=best.b-best.a;
    if(norm(d)<1.5*scale)return best;
    double rival=-1e9;
    for(const auto& t:tested)if(std::abs(t.d.y-d.y)>3*scale)rival=std::max(rival,t.merit);
    // Reject repeated paving patterns with a competing displacement.
    if(merit-rival<.035)return best;
    auto s=narrowScore(a,b,best.a,best.b,window,1,scale);
    if(!s.usable()||s.after.correlation()<.36||s.gain()<.13)return best;
    best.before=s.before.correlation();best.after=s.after.correlation();best.samples=s.after.n;
    int bands=0;
    for(int y=window.y;y+12*scale<=window.br().y;y+=12*scale){
        auto q=narrowScore(a,b,best.a,best.b,Rect(window.x,y,window.width,12*scale),-1,scale);
        if(!q.usable())continue;
        ++bands;
        if(q.gain()>.10&&q.after.correlation()>.30)++best.better;
        if(q.before.correlation()>.45&&q.gain()<-.13)++best.worse;
    }
    best.valid=bands>=2&&best.better>=2&&best.worse==0;
    return best;
}
// Match the *continuation* of grout/step profiles on opposite sides
// of a seam. Unlike overlapping-patch registration, the two strips need
// not contain any of the same pixels. Extrapolate directional derivatives
// to a common longitude; separate inner/outer strips verify the offset.
static NarrowFit fitLineContinuation(const NarrowStrip& a,const NarrowStrip& b,
        Rect core,int scale,float& chosenSlope){
    const int cx=core.x+core.width/2,top=core.y,length=core.height;
    // A source boundary can wander by several chart pixels. The strips
    // lie outside that thin boundary, on the respective owning sides.
    auto profile=[&](const NarrowStrip& image,int side,int lo,int hi,float slope){
        std::vector<float> v(length,std::numeric_limits<float>::quiet_NaN());
        for(int y=0;y<length;++y){
            float sum=0;int count=0;
            for(int dx=lo*scale;dx<hi*scale;dx+=2){
                int x=cx+side*dx,yy=top+y+cvRound(slope*side*dx);
                if(x<0||x>=image.gradient.cols||yy<0||yy>=image.gradient.rows||!image.valid.at<uchar>(yy,x))continue;
                sum+=image.gradient.at<float>(yy,x);++count;
            }
            if(count>=std::max(3,(hi-lo)*scale/4))v[y]=sum/count;
        }
        return v;
    };
    auto compare=[&](const std::vector<float>& u,const std::vector<float>& v,int dy){
        BandCorrelation c;
        for(int i=0;i<length;++i)if(i+dy>=0&&i+dy<length&&std::isfinite(u[i])&&std::isfinite(v[i+dy]))
            c.add(u[i],v[i+dy]);
        if(c.n<length*.45f)return -2.;
        return c.correlation();
    };
    // Fit both longitudinal slope and relative vertical intercept on
    // the inner strips. Score an entirely different outer strip later.
    NarrowFit best;double merit=-1e9;
    struct C{int shift;float slope;double fit;};
    std::vector<C> candidates;
    for(int k=-16;k<=16;++k){
        float slope=.05f*k;
        auto u=profile(a,-1,9,18,slope),v=profile(b,1,9,18,slope);
        for(int d=-16*scale;d<=16*scale;++d){
            if(std::abs(d)<2*scale)continue;
            double score=compare(u,v,d)-.0015*std::abs(d)/scale;
            candidates.push_back({d,slope,score});
        }
    }
    std::sort(candidates.begin(),candidates.end(),[](const auto& x,const auto& y){return x.fit>y.fit;});
    if(candidates.empty())return best;
    // One line family can fit the inner strip but be a false extrapolation.
    // Fit on two disjoint strips, then verify an untouched third strip.
    // This also resolves the slope/intercept ambiguity of a short seam.
    C c{0,0,-2};double selected=-1e9;
    std::vector<C> compatible;
    for(const auto& t:candidates){
        if(t.fit<.48)break;
        auto u=profile(a,-1,18,24,t.slope),v=profile(b,1,18,24,t.slope);
        double base=compare(u,v,0),after=compare(u,v,t.shift);
        if(base<-1.5||after<.30||after-base<.14)continue;
        double combined=t.fit+after;
        compatible.push_back({t.shift,t.slope,combined});
        if(combined>selected){selected=combined;c=t;}
    }
    if(compatible.empty())return best;
    double rival=-2;
    for(const auto& q:compatible)if(std::abs(q.shift-c.shift)>5*scale)rival=std::max(rival,q.fit);
    if(selected-rival<.035)return best;
    auto u=profile(a,-1,24,30,c.slope),v=profile(b,1,24,30,c.slope);
    double before=compare(u,v,0),after=compare(u,v,c.shift);
    if(before<-1.5||after<.30||after-before<.14)return best;
    // Require agreement in independent rows as well. The strongest line
    // may dominate, but a contradictory second structure must reject it.
    int good=0,bad=0;
    for(int begin=0;begin<length;begin+=12*scale){
        BandCorrelation pre,post;
        for(int y=begin;y<std::min(length,begin+12*scale);++y){
            if(y+c.shift<0||y+c.shift>=length||!std::isfinite(u[y])||!std::isfinite(v[y])||!std::isfinite(v[y+c.shift]))continue;
            pre.add(u[y],v[y]);post.add(u[y],v[y+c.shift]);
        }
        double p=pre.correlation(),q=post.correlation();
        if(p<-1.5||q<-1.5)continue;
        if(q-p>.10&&q>.25)++good;
        if(p>.50&&q<p-.20)++bad;
    }
    if(!good||bad) return best;
    best.a=Point(0,-c.shift/2);best.b=Point(0,c.shift-c.shift/2);
    best.before=before;best.after=after;best.samples=length;best.better=good;best.valid=true;
    chosenSlope=c.slope;
    return best;
}
// A straight physical edge projects to a great circle on the sphere.
// Detect long, signed luminance/chroma edges on both sides of the
// underconstrained seam, including the color edges of bands of pavers.
// The outer portions of these same edges are the fixed geometry anchors.
struct NarrowLine {
    int channel=0,sign=0;
    float y=0,slope=0,strength=0;
    std::vector<Point2f> points; // longitude offset and chart y
};
static float narrowLineY(float y,float slope,float dx){
    const float a=std::tan((y+.5f)*float(CV_PI)/localH-float(CV_PI)/2.f);
    const float v=dx*2.f*float(CV_PI)/localW;
    return (std::atan(a*std::cos(v)+slope*(1.f+a*a)*std::sin(v))+float(CV_PI)/2.f)*localH/float(CV_PI)-.5f;
}
static std::vector<NarrowLine> traceNarrowLines(const NarrowStrip& strip,int side,float center,
        float left,float top,float y0,float y1,int scale){
    std::vector<NarrowLine> found;
    const Mat* bands[]={&strip.gradient,&strip.chroma1,&strip.chroma2};
    for(int k=0;k<3;++k){
        if(bands[k]->empty())continue;
        for(float y=y0+1;y<y1-1;y+=1.f)for(int sk=-13;sk<=13;++sk){
            float slope=.05f*sk;
            for(int sign:{-1,1}){
                NarrowLine line;line.channel=k;line.sign=sign;line.y=y;line.slope=slope;
                int samples=0,near=0,far=0;float merit=0;
                for(float d=10.f;d<94.f;d+=2.5f){
                    float dx=side*d;
                    int x=cvRound((center+dx-left)*scale);
                    int yy=cvRound((narrowLineY(y,slope,dx)-top)*scale);
                    ++samples;
                    if(x<0||x>=strip.valid.cols||yy<scale+2||yy>=strip.valid.rows-scale-2)continue;
                    float best=0;int by=yy;
                    // Track a thin, consistently signed edge around the
                    // physical great-circle hypothesis, not repeated tiles.
                    for(int t=-scale;t<=scale;++t)if(strip.valid.at<uchar>(yy+t,x)){
                        float v=sign*bands[k]->at<float>(yy+t,x);
                        if(v>best){best=v;by=yy+t;}
                    }
                    merit+=std::min(35.f,best);
                    if(best<=5)continue;
                    line.points.emplace_back(dx,top+float(by)/scale);
                    if(d<40)++near;
                    if(d>=65)++far;
                }
                if(line.points.size()<.65f*samples||near<7||far<7||merit/samples<7)continue;
                line.strength=merit/samples;found.push_back(std::move(line));
            }
        }
    }
    std::sort(found.begin(),found.end(),[](const auto& a,const auto& b){return a.strength>b.strength;});
    std::vector<NarrowLine> keep;
    for(auto& p:found){
        bool same=false;
        for(const auto& q:keep)if(p.channel==q.channel&&p.sign==q.sign&&std::abs(p.y-q.y)<3&&std::abs(p.slope-q.slope)<.12f){same=true;break;}
        if(same)continue;
        keep.push_back(std::move(p));if(keep.size()>=30)break;
    }
    return keep;
}
struct NarrowShapeLine {
    std::vector<Point2f> a,b;
    double planeA=0,planeB=0;
};
static bool anchorNarrowShapeLine(NarrowShapeLine& line){
    double ss=0,cc=0,sc=0,sz=0,cz=0;int na=0,nb=0;
    for(const auto* points:{&line.a,&line.b})for(auto p:*points){
        if(std::abs(p.x)<65)continue;
        double x=p.x*2.*CV_PI/localW,s=std::sin(x),c=std::cos(x),z=std::tan((p.y+.5)*CV_PI/localH-CV_PI/2);
        ss+=s*s;cc+=c*c;sc+=s*c;sz+=s*z;cz+=c*z;
        if(p.x<0)++na;else ++nb;
    }
    const double det=ss*cc-sc*sc;
    if(na<5||nb<5||det<1e-9)return false;
    line.planeA=(sz*cc-cz*sc)/det;line.planeB=(cz*ss-sz*sc)/det;
    return true;
}
static double shapeLineError(const NarrowShapeLine& line,const NarrowWarp& warp,int partition){
    double sum=0;int n=0;
    for(const auto* points:{&line.a,&line.b})for(auto p:*points){
        if(std::abs(p.x)>=65||int(std::floor(std::abs(p.x)/5))%2!=partition)continue;
        const int id=p.x<0?warp.a:warp.b;
        float x=warp.x+p.x,y=p.y;
        // Invert the candidate output-to-source map. Nothing is resampled
        // while testing: this just evaluates the measured line coordinates.
        for(int i=0;i<5;++i)y=p.y-warp.shift(id,x,y)[1];
        const double phi=p.x*2.*CV_PI/localW;
        const double expected=(std::atan(line.planeA*std::sin(phi)+line.planeB*std::cos(phi))+CV_PI/2)*localH/CV_PI-.5;
        sum+=std::min(8.,std::abs(y-expected));++n;
    }
    return n>=6?sum/n:999.;
}
struct NarrowShapeResult {
    bool accepted=false;
    const char* reason="not_tested";
    int tracks=0,better=0,junctionChecks=0;
    float split=.5f;
    double before=0,after=0,fitBefore=0,fitAfter=0,junctionBefore=0,junctionAfter=0;
    NarrowWarp warp;
};
static NarrowShapeResult optimizeNarrowShape(const std::vector<Frame>& frames,const LocalAlignment& local,
        int a,int b,float cx,float y0,float y1,Point da,Point db,int scale){
    NarrowShapeResult res;
    const float relative=float(db.y-da.y)/scale;
    if(std::abs(relative)<1.5f||da.x!=0||db.x!=0)return res;
    const float left=cx-108,top=y0-48;
    const int width=217*scale,height=(int(std::ceil(y1-y0))+97)*scale;
    const auto pa=narrowStrip(frames[a],a,local,left,top,width,height,scale,true);
    const auto pb=narrowStrip(frames[b],b,local,left,top,width,height,scale,true);
    auto la=traceNarrowLines(pa,-1,cx,left,top,y0,y1,scale);
    auto lb=traceNarrowLines(pb,1,cx,left,top,y0,y1,scale);
    struct Pair{int a,b;float merit;};std::vector<Pair> pairs;
    for(int i=0;i<int(la.size());++i)for(int j=0;j<int(lb.size());++j){
        const auto& p=la[i];const auto& q=lb[j];
        if(p.channel!=q.channel||p.sign!=q.sign||std::abs(q.y-p.y-relative)>2.2f||std::abs(q.slope-p.slope)>.18f)continue;
        pairs.push_back({i,j,std::min(p.strength,q.strength)-.7f*std::abs(q.y-p.y-relative)-4.f*std::abs(q.slope-p.slope)});
    }
    std::sort(pairs.begin(),pairs.end(),[](const auto& p,const auto& q){return p.merit>q.merit;});
    std::set<int> ua,ub;std::vector<NarrowShapeLine> lines;std::vector< std::pair<float,float> > used;
    for(auto p:pairs){
        if(ua.count(p.a)||ub.count(p.b))continue;
        const auto& r=la[p.a];const auto& s=lb[p.b];
        bool duplicate=false;for(auto q:used)if(std::abs(r.y-q.first)<3&&std::abs(r.slope-q.second)<.15f){duplicate=true;break;}
        if(duplicate)continue;
        NarrowShapeLine line{r.points,s.points};
        if(!anchorNarrowShapeLine(line))continue;
        ua.insert(p.a);ub.insert(p.b);used.emplace_back(r.y,r.slope);lines.push_back(std::move(line));
        if(lines.size()>=12)break;
    }
    res.tracks=int(lines.size());
    if(lines.size()<2){res.reason="insufficient_independent_lines";return res;}
    NarrowWarp baseline;baseline.a=a;baseline.b=b;baseline.x=cx;baseline.top=y0;baseline.bottom=y1;
    baseline.da=Vec2f(0,float(da.y)/scale);baseline.db=Vec2f(0,float(db.y)/scale);baseline.legacy=true;
    const float oldSplit=-baseline.da[1]/relative;
    res.split=oldSplit;
    auto score=[&](const NarrowWarp& w,int partition){
        double total=0;for(const auto& line:lines)total+=shapeLineError(line,w,partition);
        return total/lines.size();
    };
    res.fitBefore=score(baseline,0);res.before=score(baseline,1);
    if(res.fitBefore>20||res.before>20){res.reason="invalid_anchor_error";return res;}
    // Match or lower the original maximum horizontal strain. A more
    // heavily moved image gets a wider fade, not a more abrupt bend.
    const float maxShift=std::max(std::abs(baseline.da[1]),std::abs(baseline.db[1]));
    const float strain=std::max(.025f,maxShift*1.5f/42.f);
    const float upper=std::max(8.f,y0-std::max(localH*.50f,y0-30.f));
    const float upperStrain=maxShift*1.5f/upper;
    double best=res.fitBefore;NarrowWarp choice=baseline;
    for(int j=4;j<=12;++j){
        const float split=float(j)/16.f;
        NarrowWarp w=baseline;w.legacy=false;
        w.da[1]=-relative*split;w.db[1]=relative*(1.f-split);
        w.widthA=std::max(36.f,std::abs(w.da[1])/(.78f*strain));
        w.widthB=std::max(36.f,std::abs(w.db[1])/(.78f*strain));
        if(w.widthA>64||w.widthB>64)continue;
        if(std::max(std::abs(w.da[1]),std::abs(w.db[1]))/(.78f*upper)>upperStrain*1.12f)continue;
        // Fit on alternating longitudinal blocks, with a mild preference
        // for the already proven allocation when candidates are equivalent.
        double value=score(w,0)+.035*std::abs(split-oldSplit);
        if(value<best){best=value;choice=w;res.split=split;}
    }
    // The narrow-overlap offset fixes the relative position, but bisecting
    // that offset can put BOTH edges on the wrong absolute great circle.
    // Fit a common-mode adjustment against the unchanged outer line anchors.
    // The support is ground-only, shorter on either side where the measured
    // line has already recovered, and identical for the two source views.
    // This does not change the accepted relative displacement at any ray.
    std::vector<float> centers;
    for(const auto& line:lines){
        float y=float((std::atan(line.planeB)+CV_PI/2)*localH/CV_PI-.5);
        if(std::isfinite(y))centers.push_back(y);
    }
    std::sort(centers.begin(),centers.end());
    if(!centers.empty()){
        float center=centers[centers.size()/2];
        NarrowWarp base=choice;
        // The fit and holdout blocks are distinct; the width never reaches
        // the outer anchor samples (|x|>=65). Avoid the architecture and
        // person above the paving, and fade before the lower ring.
        for(float leftWidth:{32.f,48.f,64.f})for(float rightWidth:{24.f,40.f,56.f})
            for(int step=-7;step<=7;++step)for(float tilt:{-.05f,0.f,.05f}){
                NarrowWarp w=base;w.commonY=.5f*step;w.commonTilt=tilt;
                w.commonLeft=leftWidth;w.commonRight=rightWidth;
                w.commonStart=std::max(y0+6.f,center-26.f);
                w.commonEnd=std::min(y1+34.f,center+34.f);
                if(w.commonEnd-w.commonStart<28.f)continue;
                // Enforce bounded common-mode gradients; this is an
                // additional shape adjustment, not a new pair alignment.
                if(std::abs(w.commonY)+std::abs(tilt)*std::max(leftWidth,rightWidth)*.25f>3.8f)continue;
                double v=score(w,0)+.015*std::abs(w.commonY)+.15*std::abs(tilt);
                if(v<best){best=v;choice=w;}
            }
    }
    if(choice.legacy&&std::abs(choice.commonY)+std::abs(choice.commonTilt)<1e-5f){res.reason="no_improving_shape";return res;}
    res.fitAfter=score(choice,0);res.after=score(choice,1);
    if(res.fitBefore-res.fitAfter<.035||res.before-res.after<std::max(.035,res.before*.04)){res.reason="heldout_line_error";return res;}
    int better=0,worse=0;
    for(const auto& line:lines){
        double p=shapeLineError(line,baseline,1),q=shapeLineError(line,choice,1);
        if(q<p-.03)++better;
        if(q>p+.32||q>p*1.35+.10)++worse;
    }
    res.better=better;
    if(better<2||worse>int(lines.size())/5){res.reason="inconsistent_line_improvement";return res;}
    // The lower ring may take ownership just below the narrow seam.
    // Preserve any already verified agreement at that three-view junction.
    // Use identical valid samples for the old and proposed projections.
    for(int k=0;k<int(frames.size());++k){
        if(frames[k].target<1||frames[k].target>8)continue;
        int visible=0;for(float y=y1-3;y<=y1+30;y+=6)for(float dx:{-40.f,0.f,40.f}){
            float x=cx+dx,sx,sy,s;
            if(projectLocal(frames[k],k,local,localRay(x,y),x,y,sx,sy,s))++visible;
        }
        if(visible<5)continue;
        auto ground=narrowStrip(frames[k],k,local,left,top,width,height,scale);
        for(int id:{a,b}){
            const auto& strip=id==a?pa:pb;BandCorrelation previous,current;
            for(float y=y1-3;y<y1+33;y+=1.5f)for(float dx=8;dx<68;dx+=1.5f){
                float x=cx+(id==a?-dx:dx);
                auto old=baseline.shift(id,x,y),now=choice.shift(id,x,y);
                int px=cvRound((x-left)*scale),py=cvRound((y-top)*scale);
                int oy=cvRound((y+old[1]-top)*scale),ny=cvRound((y+now[1]-top)*scale);
                if(px<0||px>=ground.valid.cols||py<0||py>=ground.valid.rows||oy<0||oy>=strip.valid.rows||ny<0||ny>=strip.valid.rows)continue;
                if(!ground.valid.at<uchar>(py,px)||!strip.valid.at<uchar>(oy,px)||!strip.valid.at<uchar>(ny,px))continue;
                float v=ground.gradient.at<float>(py,px);
                previous.add(strip.gradient.at<float>(oy,px),v);
                current.add(strip.gradient.at<float>(ny,px),v);
            }
            if(previous.n<80)continue;
            double p=previous.correlation(),q=current.correlation();
            if(p<-1.5||q<-1.5)continue;
            ++res.junctionChecks;res.junctionBefore+=p;res.junctionAfter+=q;
            if(p>.48&&q<p-.13){res.reason="lower_junction_regression";return res;}
        }
    }
    if(res.junctionChecks){res.junctionBefore/=res.junctionChecks;res.junctionAfter/=res.junctionChecks;}
    // Coverage must remain intact. Test on actual source rays at the
    // seam, and retain the previous geometry if this introduces holes.
    for(float y=y0-8;y<=y1+42;y+=3)for(float dx=-75;dx<=75;dx+=3){
        float x=cx+dx;bool old=false,now=false;
        for(int id:{a,b}){
            auto covered=[&](const NarrowWarp& w){auto d=w.shift(id,x,y);float sx,sy,s;
                return projectLocal(frames[id],id,local,localRay(x+d[0],y+d[1]),x+d[0],y+d[1],sx,sy,s);};
            old|=covered(baseline);now|=covered(choice);
        }
        if(old&&!now){
            bool other=false;float sx,sy,s;
            for(int id=0;id<int(frames.size());++id)if(id!=a&&id!=b&&projectLocal(frames[id],id,local,localRay(x,y),x,y,sx,sy,s)){other=true;break;}
            if(!other){res.reason="coverage_regression";return res;}
        }
    }
    res.warp=choice;res.accepted=true;res.reason="accepted";
    return res;
}
static bool refineNarrowSeams(const std::vector<Frame>& frames,LocalAlignment& local,
        const Mat& owners,const std::function<void(const std::string&)>& report){
    const int w=owners.cols,h=owners.rows,n=int(frames.size()),scale=3;
    constexpr int gw=localW/localStep,gh=localH/localStep+1;
    auto wrap=[](float x){while(x<0)x+=localW;while(x>=localW)x-=localW;return x;};
    auto diff=[](float x,float y){float d=x-y;while(d>localW/2)d-=localW;while(d<-localW/2)d+=localW;return d;};
    struct Run{int a,b;std::vector<Point2f> p;};
    std::map<std::pair<int,int>,Run> runs;
    // This targeted repair is confined to the ground-facing portion of
    // underconstrained middle-ring neighbors. Do not touch buildings,
    // ceiling beams or well-supported pairs from the previous solution.
    for(int y=h*52/100;y<h*74/100;++y)for(int x=0;x<w;++x){
        int a=owners.at<short>(y,x),b=owners.at<short>(y,(x+1)%w);
        if(a<0||b<0||a==b)continue;
        int ta=frames[a].target,tb=frames[b].target;
        if(ta<9||ta>18||tb<9||tb>18||(std::abs(ta-tb)!=1&&std::abs(ta-tb)!=9))continue;
        bool supported=false;
        for(const auto& p:local.pairs)if(((p.a==a&&p.b==b)||(p.a==b&&p.b==a))&&p.accepted>=3){supported=true;break;}
        if(supported)continue;
        auto& r=runs[{a,b}];r.a=a;r.b=b;
        r.p.emplace_back((x+1.f)*localW/w-.5f,(y+.5f)*localH/h-.5f);
    }
    std::ostringstream log;log<<"{\"candidates\":"<<runs.size()<<",\"pairs\":[";
    int applied=0,checked=0;bool comma=false;
    local.seamResidual.resize(n);
    for(const auto& entry:runs){
        const auto& r=entry.second;if(r.p.size()<12)continue;
        float mid=r.p.front().x;
        std::vector<float> xs,ys;
        for(auto p:r.p){xs.push_back(mid+diff(p.x,mid));ys.push_back(p.y);}
        std::sort(xs.begin(),xs.end());std::sort(ys.begin(),ys.end());
        float cx=wrap(xs[xs.size()/2]),y0=ys.front(),y1=ys.back();
        if(xs.back()-xs.front()>30||y1-y0<24)continue;
        // Do not compose another correction over an already repaired seam.
        bool occupied=false;
        for(int id:{r.a,r.b})for(float y=y0;y<=y1;y+=12)
            if(norm(local.residualOffset(id,cx,y))>.4)occupied=true;
        if(occupied)continue;
        // Include search margins on both sides and sample at slightly
        // ABOVE final-resolution scale (3 x 1536 = 4608).
        const float left=cx-74,top=y0-26;
        const int width=149*scale,height=(int(std::ceil(y1-y0))+53)*scale;
        NarrowStrip a=narrowStrip(frames[r.a],r.a,local,left,top,width,height,scale);
        NarrowStrip b=narrowStrip(frames[r.b],r.b,local,left,top,width,height,scale);
        Rect core(56*scale,26*scale,37*scale,std::max(1,int(y1-y0))*scale);
        // Count the actual valid common width, rather than trusting a
        // nominal camera FOV or a weak initial feature match.
        std::vector<int> overlap;
        for(int y=core.y;y<core.br().y;y+=3*scale){
            int common=0;
            for(int x=core.x;x<core.br().x;++x)
                if(a.valid.at<uchar>(y,x)&&b.valid.at<uchar>(y,x))++common;
            overlap.push_back(common);
        }
        if(overlap.empty())continue;
        std::sort(overlap.begin(),overlap.end());float common=float(overlap[overlap.size()/2])/scale;
        if(common>18)continue;
        ++checked;
        auto fit=fitNarrowStrip(a,b,core,scale,false,3,19);
        Point da=fit.a,db=fit.b;int anchor=-1;float lineSlope=0;bool lineContinuation=false;
        NarrowFit fa,fb;
        // A third, lower-ring view may see the same static paving on both
        // sides of a very narrow direct seam. Measure each neighbor
        // against that common reference on its own wider overlap.
        if(!fit.valid){
            double merit=-1e9;
            for(int k=0;k<n;++k){
                if(frames[k].target<1||frames[k].target>8)continue;
                float sx,sy,sc;int covers=0;
                for(float y=y0;y<=y1;y+=8)for(float x:{cx-20,cx,cx+20})
                    if(projectLocal(frames[k],k,local,localRay(x,y),x,y,sx,sy,sc))++covers;
                if(covers<9)continue;
                auto c=narrowStrip(frames[k],k,local,left,top,width,height,scale);
                Rect broad(19*scale,26*scale,111*scale,core.height);
                auto pa=fitNarrowStrip(a,c,broad,scale,true,5,19);
                auto pb=fitNarrowStrip(b,c,broad,scale,true,5,19);
                // Allow a reference that is already aligned on one side,
                // but only when that side has strong independent support.
                auto stationary=[&](const NarrowStrip& v,NarrowFit& f){
                    if(f.valid)return;
                    auto s=narrowScore(v,c,Point(),Point(),broad,1,scale);
                    if(s.usable()&&s.after.correlation()>.60){f=NarrowFit();f.valid=true;
                        f.before=f.after=s.after.correlation();f.samples=s.after.n;}
                };
                stationary(a,pa);stationary(b,pb);
                if(!pa.valid||!pb.valid||norm(pa.a-pb.a)<2*scale)continue;
                // Check the direct overlap too, whenever it supports a
                // measurement. Do not replace evidence with an indirect
                // graph estimate that disagrees with the source pixels.
                auto verify=narrowScore(a,b,pa.a,pb.a,core,1,scale);
                if(verify.usable()&&verify.gain()<.04)continue;
                double value=pa.after+pb.after;
                if(value>merit){merit=value;anchor=k;fa=pa;fb=pb;da=pa.a;db=pb.a;}
            }
        }
        if(!fit.valid&&anchor<0){
            auto line=fitLineContinuation(a,b,core,scale,lineSlope);
            if(line.valid){fit=line;da=line.a;db=line.b;lineContinuation=true;}
        }
        bool accept=fit.valid||anchor>=0;
        NarrowShapeResult shape;
        if(accept&&lineContinuation){
            try{shape=optimizeNarrowShape(frames,local,r.a,r.b,cx,y0,y1,da,db,scale);}
            catch(const cv::Exception&){shape.reason="shape_opencv_exception";}
        }
        // Require a smooth, spatially bounded correction. A constant
        // translation in the measured region cannot bend grout lines
        // within that region. The upper taper stays below the storefront.
        if(accept){
            if(shape.accepted){
                local.narrowWarps.push_back(shape.warp);
            }else for(int id:{r.a,r.b}){
                Point d=id==r.a?da:db;
                if(norm(d)<.05)continue;
                if(local.seamResidual[id].empty())local.seamResidual[id]=Mat::zeros(gh,gw,CV_32FC2);
                auto& field=local.seamResidual[id];
                for(int gy=0;gy<gh;++gy)for(int gx=0;gx<gw;++gx){
                    float x=float(gx*localStep),y=float(gy*localStep);
                    float wx=smooth((72.f-std::abs(diff(x,cx)))/42.f);
                    float wy=smooth((y-std::max(localH*.50f,y0-30.f))/std::max(8.f,y0-std::max(localH*.50f,y0-30.f)))*smooth((y1+42.f-y)/42.f);
                    field.at<Vec2f>(gy,gx)+=Vec2f(float(d.x)/scale,float(d.y)/scale)*(wx*wy);
                }
            }
            ++applied;
        }
        if(comma)log<<",";comma=true;
        log<<"{\"a\":"<<r.a<<",\"b\":"<<r.b<<",\"x\":"<<cx<<",\"top\":"<<y0<<",\"bottom\":"<<y1
           <<",\"medianOverlap\":"<<common<<",\"lineContinuation\":"<<(lineContinuation?"true":"false")<<",\"lineSlope\":"<<lineSlope<<",\"applied\":"<<(accept?"true":"false")<<",\"anchor\":"<<anchor
           <<",\"dxA\":"<<float(da.x)/scale<<",\"dyA\":"<<float(da.y)/scale
           <<",\"dxB\":"<<float(db.x)/scale<<",\"dyB\":"<<float(db.y)/scale
           <<",\"shapeApplied\":"<<(shape.accepted?"true":"false")<<",\"shapeReason\":\""<<shape.reason<<"\""
           <<",\"shapeTracks\":"<<shape.tracks
           <<",\"shapeBetterTracks\":"<<shape.better<<",\"shapeSplit\":"<<shape.split<<",\"shapeBefore\":"<<shape.before
           <<",\"shapeAfter\":"<<shape.after<<",\"shapeFitBefore\":"<<shape.fitBefore<<",\"shapeFitAfter\":"<<shape.fitAfter
           <<",\"shapeJunctionChecks\":"<<shape.junctionChecks<<",\"shapeJunctionBefore\":"<<shape.junctionBefore<<",\"shapeJunctionAfter\":"<<shape.junctionAfter
           <<",\"shapeActualDyA\":"<<(shape.accepted?shape.warp.da[1]:float(da.y)/scale)
           <<",\"shapeActualDyB\":"<<(shape.accepted?shape.warp.db[1]:float(db.y)/scale)
           <<",\"shapeCommonY\":"<<shape.warp.commonY<<",\"shapeCommonTilt\":"<<shape.warp.commonTilt
           <<",\"shapeCommonLeft\":"<<shape.warp.commonLeft<<",\"shapeCommonRight\":"<<shape.warp.commonRight
           <<",\"shapeCommonStart\":"<<shape.warp.commonStart<<",\"shapeCommonEnd\":"<<shape.warp.commonEnd
           <<",\"shapeFadeA\":"<<(shape.accepted?shape.warp.widthA:42.f)<<",\"shapeFadeB\":"<<(shape.accepted?shape.warp.widthB:42.f)
           <<",\"directBefore\":"<<fit.before<<",\"directAfter\":"<<fit.after<<",\"directHoldout\":"<<fit.samples
           <<",\"anchorBeforeA\":"<<fa.before<<",\"anchorAfterA\":"<<fa.after
           <<",\"anchorBeforeB\":"<<fb.before<<",\"anchorAfterB\":"<<fb.after<<"}";
    }
    log<<"],\"tested\":"<<checked<<",\"applied\":"<<applied<<"}";
    local.narrowSeamDiagnostics=log.str();
    report("REW: "+std::to_string(applied)+"/"+std::to_string(checked)+" narrow-overlap seam repairs");
    return applied>0;
}
