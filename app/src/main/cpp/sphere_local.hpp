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
struct ForegroundAlternative {EdgeBand base,desired;};
struct LocalAlignment {
    std::vector<Mat> field;
    std::vector<int> accepted;
    std::vector<LocalPair> pairs;
    std::vector<LocalMatch> measurements,edgeMeasurements;
    std::vector<LocalPair> edgePairs;
    std::vector<EdgeBand> bands;
    std::vector<ForegroundAlternative> foregroundAlternatives;
    int count=0;
    Vec2f baseOffset(int id,float x,float y) const {
        if(id<0||id>=static_cast<int>(field.size())||field[id].empty())return Vec2f(0,0);
        const auto& m=field[id];
        float gx=x/localStep,gy=std::max(0.f,std::min(float(m.rows-1),y/localStep));
        int ix=static_cast<int>(std::floor(gx)),iy=static_cast<int>(gy);
        float fx=gx-ix,fy=gy-iy;
        ix=(ix%m.cols+m.cols)%m.cols;int jx=(ix+1)%m.cols,jy=std::min(m.rows-1,iy+1);
        return (m.at<Vec2f>(iy,ix)*(1-fx)+m.at<Vec2f>(iy,jx)*fx)*(1-fy)
             +(m.at<Vec2f>(jy,ix)*(1-fx)+m.at<Vec2f>(jy,jx)*fx)*fy;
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
    Mat high,valid,validHorizontal,validVertical,chroma,lines;
    bool patch(int x,int y)const{
        return roi.contains(Point(x,y))&&valid.at<uchar>(y-roi.y,x-roi.x)!=0;
    }
};
static ProjectedPatch projectedPatch(const Frame& frame,const LocalAlignment* local=nullptr,int id=-1,bool structural=false){
    constexpr int padded=localW+2*localPad;
    Mat gray(localH,padded,CV_32F,Scalar(0)),mask(localH,padded,CV_8U,Scalar(0));
    Mat chroma; if(structural)chroma=Mat(localH,padded,CV_8U,Scalar(255));
    Rays rays(localW,localH);
    parallel_for_(Range(0,localH),[&](const Range& range){
        for(int y=range.start;y<range.end;++y){
            auto* g=gray.ptr<float>(y);auto* m=mask.ptr<uchar>(y);
            for(int x=0;x<padded;++x){
                float sx,sy,s;int xx=(x-localPad+localW)%localW;
                if(local?projectLocal(frame,id,*local,rays.ray(xx,y),float(xx),float(y),sx,sy,s):project(frame,rays.ray(xx,y),sx,sy,s)){
                    auto c=color(frame,{0,sx,sy,s});g[x]=luminance(c);m[x]=255;
                    if(structural)chroma.at<uchar>(y,x)=saturate_cast<uchar>(std::max(c[0],std::max(c[1],c[2]))-std::min(c[0],std::min(c[1],c[2])));
                }
            }
        }
    });
    ProjectedPatch out;out.roi=boundingRect(mask);
    if(out.roi.empty())return out;
    // A padded ROI retains pixels for patches around footprints, but never
    // lets the invalid black border become a matchable image feature.
    out.roi=Rect(out.roi.x-24,out.roi.y-24,out.roi.width+48,out.roi.height+48)&Rect(0,0,padded,localH);
    Mat a,b;GaussianBlur(gray(out.roi),a,Size(0,0),structural?.65:.5);GaussianBlur(gray(out.roi),b,Size(0,0),structural?4.:2.);
    out.high=a-b;
    erode(mask(out.roi),out.valid,getStructuringElement(MORPH_RECT,Size(structural?23:15,structural?23:15)),Point(-1,-1),1,BORDER_CONSTANT,Scalar(0));
    if(structural){
        out.chroma=chroma(out.roi).clone();out.lines=Mat::zeros(out.roi.size(),CV_8U);
        Mat contrast;out.high.convertTo(contrast,CV_8U,12.,128.);
        std::vector<Vec4f> segments;createLineSegmentDetector(LSD_REFINE_STD)->detect(contrast,segments);
        for(const auto& l:segments){Point a(cvRound(l[0]),cvRound(l[1])),b(cvRound(l[2]),cvRound(l[3]));
            if(norm(a-b)<20||!Rect(0,0,out.roi.width,out.roi.height).contains(a)||!Rect(0,0,out.roi.width,out.roi.height).contains(b))continue;
            Point mid=(a+b)*.5;if(!out.valid.at<uchar>(mid))continue;line(out.lines,a,b,Scalar(255),19);}
    }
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
        return a>=9&&a<=18&&b>=9&&b<=18&&(std::abs(a-b)==1||std::abs(a-b)==9);
    };
    std::vector<ProjectedPatch> patches(n);std::vector<char> needed(n,0),used(n,0);
    for(const auto& p:out.pairs)if(eligible(p.a,p.b))needed[p.a]=needed[p.b]=1;
    for(int i=0;i<n;++i)if(needed[i])patches[i]=projectedPatch(frames[i],&out,i);
    for(const auto& pair:out.pairs){
        int i=pair.a,j=pair.b;if(!eligible(i,j))continue;
        const auto& a=patches[i];const auto& b=patches[j];
        Rect overlap=a.roi&b.roi&Rect(localPad,int(localH*.46f),localW,int(localH*.24f));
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
            if(std::abs(s.d.y)<3||std::abs(s.d.y)>10)continue;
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
        if(levels.size()<4||xmax-xmin<16||bottom-top<28||bottom-top>105){out.edgePairs.push_back(stats);continue;}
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
        auto extent=[&](int id,bool left,bool lockGround=true){
            float limit=160.f;
            for(const auto& q:out.measurements){
                if(!lockGround&&(frames[q.a].ground||frames[q.b].ground))continue;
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
            // Keep the complete Build 221 band/ground solution as the baseline.
            // Consider a distinct foreground-only band with the ground anchors
            // excluded from the *extent* decision. The compositor masks this
            // alternative out of every ray supported by the solved floor.
            EdgeBand alt=model;alt.leftA=extent(i,true,false);alt.rightA=extent(i,false,false);
            alt.leftB=extent(j,true,false);alt.rightB=extent(j,false,false);
            EdgeBand desired=best;float structuralScore=bestScore;
            for(float split:{0.f,.5f,1.f}){
                EdgeBand candidate=alt;candidate.split=split;
                if(split>0&&(alt.leftA<need||alt.rightA<need))continue;
                if(split<1&&(alt.leftB<need||alt.rightB<need))continue;
                if(!checkBand(a,b,candidate,xmin,xmax))continue;
                float quality=candidate.improvement;
                if(split==0&&sa>1.15f*sb)quality+=.08f;
                if(split==1&&sb>1.15f*sa)quality+=.08f;
                if(split==.5f)quality+=.015f;
                // Prefer a better supported structural reference; do not
                // arbitrarily re-anchor a band with comparable validation.
                if(quality>structuralScore+.003f){structuralScore=quality;desired=candidate;}
            }
            if(desired.split!=best.split||desired.leftA!=best.leftA||desired.rightA!=best.rightA||
               desired.leftB!=best.leftB||desired.rightB!=best.rightB)
                out.foregroundAlternatives.push_back({best,desired});
            stats.accepted=int(cluster.size());stats.medianShift=std::abs(dy);
            out.edgeMeasurements.insert(out.edgeMeasurements.end(),cluster.begin(),cluster.end());
            out.accepted[i]+=stats.accepted;out.accepted[j]+=stats.accepted;
        }
        out.edgePairs.push_back(stats);
    }
    report("OpenCV: "+std::to_string(out.bands.size())+" validated coherent foreground bands spanning multiple structural levels");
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
    // On the ground only, optimize an entire continuous boundary at
    // once. Independent cell updates cannot move a seam across several
    // pavers to a less visible path. This bounded DP never warps a source:
    // it chooses which already projected, genuinely covered pixel to use.
    constexpr int radius=12,choices=2*radius+1;
    const float inf=1e8f;
    auto wrap=[&](int x){return (x%w+w)%w;};
    auto candidate=[&](int x,int y,short id){return find(cells[y*w+wrap(x)],id);};
    auto luma=[](Vec3b c){return .114f*c[0]+.587f*c[1]+.299f*c[2];};
    auto pathDistance=[&](int a,int b){int d=std::abs(wrap(a)-wrap(b));return std::min(d,w-d);};
    auto solvePath=[&](const std::vector<Point>& run,short left,short right){
        if(run.size()<10)return;
        auto cost=[&](int row,int base,int off){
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
    for(int ia=0;ia<int(frames.size());++ia)for(int ib=0;ib<int(frames.size());++ib){
        const auto& a=frames[ia];const auto& b=frames[ib];
        if(!a.ground||!b.ground||a.target<1||a.target>8||b.target<1||b.target>8||
           (std::abs(a.target-b.target)!=1&&std::abs(a.target-b.target)!=7))continue;
        std::vector<Point> run;
        auto flush=[&](){solvePath(run,short(ia),short(ib));run.clear();};
        for(int y=int(h*.57f);y<h-10;++y){
            int cut=-1,count=0;
            for(int x=0;x<w;++x)if(plan.labels.at<short>(y,x)==ia&&plan.labels.at<short>(y,wrap(x+1))==ib){cut=x;++count;}
            if(count!=1){flush();continue;}
            if(!run.empty()&&pathDistance(cut,run.back().x)>4)flush();
            run.emplace_back(cut,y);
        }flush();
    }
    if(plan.groundPaths)report("OpenCV: optimized "+std::to_string(plan.groundPaths)+" continuous paving seam paths");
    for(int y=0;y<h;++y)for(int x=0;x<w;++x)if(plan.labels.at<short>(y,x)!=cells[y*w+x].v[0].id)++plan.moved;
    return plan;
}





