// Residual structural registration on the actual, already-aligned spherical
// overlap. Keep the source ownership, ground homographies and existing local
// correction intact. No plane re-render or reassignment of sky/roof pixels.
#pragma once
namespace ceiling {
using namespace cv;
struct Correction {
    int source=-1;
    float center=0,halfWidth=0,top=0,bottom=0,anchor=0,dy=0,slope=0,xSlope=0;
    bool plane=false;
    Matx33d inversePlane=Matx33d::eye();
    float blend=1.f;
    float envelope(float dx,float y)const{
        return smooth((halfWidth-std::abs(dx))/35.f)*smooth((y-(top-25.f))/25.f)*smooth((bottom-y)/22.f);
    }
    // One coherent affine progression, not independent line splats. The
    // taper is outside the measured structure; ground is never modified.
    float shift(float x,float y)const{
        float dx=x-center;while(dx>localW/2)dx-=localW;while(dx<-localW/2)dx+=localW;
        return envelope(dx,y)*std::max(-6.f,std::min(6.f,dy+slope*(y-anchor)+xSlope*dx));
    }
    Point2f offset(float x,float y)const{
        if(!plane)return Point2f(0,shift(x,y));
        float dx=x-center;while(dx>localW/2)dx-=localW;while(dx<-localW/2)dx+=localW;
        float w=envelope(dx,y)*blend;if(w<.001f)return Point2f();
        Point2f d;if(!planeDelta(x,y,d))return Point2f();
        return d*w;
    }
    bool planeDelta(float x,float y,Point2f& d)const{
        Vec3f ray=localRay(x,y);if(ray[1]>=-.28f)return false;
        Point2d at(ray[0]/(-ray[1]),ray[2]/(-ray[1])),q=ground::tracks::mapped(inversePlane,at);
        if(!std::isfinite(q.x)||!std::isfinite(q.y)||norm(q-at)>.22)return false;
        float u=float((std::atan2(q.x,q.y)+CV_PI)*localW/(2*CV_PI)-.5);
        float v=float(std::atan(std::hypot(q.x,q.y))*localH/CV_PI-.5);
        float du=u-x;while(du>localW/2)du-=localW;while(du<-localW/2)du+=localW;
        d=Point2f(du,v-y);
        return std::abs(du)<=10.f&&std::abs(v-y)<=8.f;
    }
};
struct Plan {
    Mat region,labels; // retained for diagnostics compatibility, never relabelled
    std::vector<Correction> corrections;
    std::string diagnostics="{\"applied\":false,\"reason\":\"not_attempted\"}";
    int rendered=0,fallback=0;
};
struct OutlinePoint {float x,ya,yb;bool held;};
struct Profile {
    int a=-1,b=-1;
    float x=0,y=0,shift=0,peak=0,baseline=0;
    bool skyline=false,holdout=false;
    std::vector<float> corr;
    float at(float shift)const{
        float t=std::max(0.f,std::min(28.f,(shift+7.f)*2.f));
        int k=std::min(27,int(t));float f=t-k;
        return corr[k]*(1.f-f)+corr[k+1]*f;
    }
};
struct Seam {
    int a=-1,b=-1;
    std::vector<std::vector<float>> columns;
    std::vector<Profile> profiles;
    std::vector<OutlinePoint> outline;
    int outlineCandidates=0;float outlineMedian=0;
    float x(float y)const{
        int row=std::max(0,std::min(int(columns.size())-1,cvRound(y/2.f)));
        for(int d=0;d<=3;++d)for(int r:{row-d,row+d})if(r>=0&&r<int(columns.size())&&!columns[r].empty()){
            auto v=columns[r];std::sort(v.begin(),v.end());return v[v.size()/2];
        }
        return -1.f;
    }
};
static bool material(const Vec3f& c){
    float hi=std::max(c[0],std::max(c[1],c[2])),lo=std::min(c[0],std::min(c[1],c[2]));
    return hi-lo<43.f&&hi<215.f&&luminance(c)>53.f;
}
static bool sky(const Vec3f& c){
    float hi=std::max(c[0],std::max(c[1],c[2])),lo=std::min(c[0],std::min(c[1],c[2]));
    return hi-lo>45.f||luminance(c)>215.f;
}
static bool sample(const std::vector<Frame>& frames,const LocalAlignment& local,const std::vector<Vec3f>& gains,
        int i,float x,float y,Vec3f& c){
    float sx,sy,s;if(!projectLocal(frames[i],i,local,localRay(x,y),x,y,sx,sy,s))return false;
    c=color(frames[i],{i,sx,sy,s}).mul(gains[i]);return true;
}
// Surface classification must see original sensor values, not the
// exposure-compensated values. A reduced exposure gain turns white clouds
// into apparently neutral roof panels and can move the silhouette by
// several pixels. Find the physical sky-to-material edge independently
// on many columns on both sides of the real seam.
static bool rawSample(const std::vector<Frame>& frames,const LocalAlignment& local,int id,float x,float y,Vec3f& c){
    float sx,sy,s;
    if(!projectLocal(frames[id],id,local,localRay(x,y),x,y,sx,sy,s))return false;
    c=color(frames[id],{id,sx,sy,s});return true;
}
static float columnEdge(const std::vector<Frame>& frames,const LocalAlignment& local,const Seam& seam,int id,float x){
    constexpr int begin=40,end=236;
    std::vector<Vec3f> rgb(end-begin+1);std::vector<char> valid(rgb.size(),0);
    for(int y=begin;y<=end;++y)valid[y-begin]=rawSample(frames,local,id,x,float(y),rgb[y-begin]);
    float best=0,at=-1;
    for(int y=55;y<=213;++y){
        float sx=seam.x(float(y));if(sx<0||std::abs(sx-x)>25.f)continue;
        int k=y-begin,below=0,above=0;bool ok=true;
        for(int d=-12;d<20;++d)if(!valid[k+d]){ok=false;break;}
        if(!ok)continue;
        for(int d=3;d<20;++d)if(material(rgb[k+d]))++below;
        for(int d=-12;d<-2;++d)if(sky(rgb[k+d]))++above;
        if(below<13||above<5)continue;
        Vec3f a=(rgb[k-2]+rgb[k-1])*.5f,b=(rgb[k+1]+rgb[k+2])*.5f;
        float contrast=float(norm(a-b));
        // A real roof edge drops into neutral material; bright cloud
        // transitions alone cannot establish a plane.
        if(contrast<15.f||luminance(a)<luminance(b)+12.f)continue;
        float score=contrast*below/17.f*above/10.f;
        if(score>best){best=score;at=float(y);}
    }
    return at;
}
static bool measureOutline(const std::vector<Frame>& frames,const LocalAlignment& local,Seam& s,float& edge){
    std::vector<double> centers;
    for(int y=60;y<220;y+=2){float x=s.x(float(y));if(x>=0)centers.push_back(x);}
    if(centers.size()<15)return false;
    float center=float(ground::median(centers));
    std::vector<OutlinePoint> points;std::vector<double> ds;
    for(int k=0;k<19;++k){
        float x=center-18.f+2.f*k;
        float a=columnEdge(frames,local,s,s.a,x),b=columnEdge(frames,local,s,s.b,x);
        if(a<0||b<0||std::abs(b-a)>9.f)continue;
        ds.push_back(b-a);points.push_back({x,a,b,(k%2)!=0});
    }
    s.outlineCandidates=int(points.size());
    if(points.size()<8)return false;
    double shift=ground::median(ds);s.outlineMedian=float(shift);
    std::vector<double> ya,yb;int train=0,test=0;
    for(auto p:points)if(std::abs(p.yb-p.ya-shift)<=1.5f){
        s.outline.push_back(p);ya.push_back(p.ya);yb.push_back(p.yb);
        if(p.held)++test;else ++train;
    }
    if(train<4||test<4||s.outline.size()<points.size()*.70f){s.outline.clear();return false;}
    edge=float((ground::median(ya)+ground::median(yb))*.5);
    return true;
}
struct Corr {
    double a=0,b=0,aa=0,bb=0,ab=0;int n=0;
    void add(float x,float y){a+=x;b+=y;aa+=x*x;bb+=y*y;ab+=x*y;++n;}
    float value()const{
        if(n<85)return -2;
        double va=aa-a*a/n,vb=bb-b*b/n;
        if(va<.85*n||vb<.85*n)return -2;
        return float((ab-a*b/n)/std::sqrt(va*vb));
    }
};
// Center each strip on the actual source boundary, and use signed normal
// displacement of the complete edge profile. Half-pixel candidates include
// the unchanged solution. Split x columns for independent validation.
static Profile profile(const ProjectedPatch& a,const ProjectedPatch& b,const Seam& seam,
        float y,bool outline,bool holdout){
    Profile p;p.a=seam.a;p.b=seam.b;p.x=seam.x(y);p.y=y;p.skyline=outline;p.holdout=holdout;
    p.corr.assign(29,-2.f);if(p.x<0)return p;
    for(int k=0;k<29;++k){
        float d=(k-14)*.5f;Corr corr;
        for(int yy=-7;yy<=7;++yy)for(int xx=-14+(holdout?1:0);xx<=14;xx+=2){
            float v,w;
            if(highSample(a,p.x+xx,y+yy,v)&&highSample(b,p.x+xx,y+yy+d,w))corr.add(v,w);
        }
        p.corr[k]=corr.value();
    }
    p.baseline=p.corr[14];auto it=std::max_element(p.corr.begin(),p.corr.end());
    p.peak=*it;p.shift=float(it-p.corr.begin()-14)*.5f;
    // Distinct matches only; do not snap to another repeated panel/step.
    float second=-2;int index=int(it-p.corr.begin());
    for(int k=0;k<29;++k)if(std::abs(k-index)>=5)second=std::max(second,p.corr[k]);
    if(p.peak<.58f||p.peak-second<.12f||p.baseline< -1.f)p.peak=-2.f;
    return p;
}
// The same rectified physical coordinate system and shared line-track
// optimizer used for ground pavers, reflected across the equator. The
// chart is a measurement space only; render from baseline projectLocal.
static Point2d chartPoint(float x,float y){
    Vec3f r=localRay(x,y);return Point2d(r[0]/std::max(.01f,-r[1]),r[2]/std::max(.01f,-r[1]));
}
static bool fitSegment(const std::vector<Point2d>& points,ground::Segment& line){
    if(points.size()<5)return false;
    std::vector<Point2f> f;for(auto p:points)f.emplace_back(p);
    Vec4f l;fitLine(f,l,DIST_HUBER,0,.001,.001);
    Point2d d(l[0],l[1]),p(l[2],l[3]),n(-d.y,d.x);std::vector<double> residuals;
    double mn=1e6,mx=-1e6;
    for(auto q:points){double t=(q-p).dot(d);mn=std::min(mn,t);mx=std::max(mx,t);residuals.push_back(std::abs((q-p).dot(n)));}
    if(mx-mn<.025||ground::median(residuals)>.009)return false;
    line={p+d*mn,p+d*mx};return true;
}
static bool panelSegments(const ProjectedPatch& a,const ProjectedPatch& b,const Profile& p,
        ground::Segment& la,ground::Segment& lb){
    std::vector<Point2d> pa,pb;
    for(int dx=-12;dx<=12;dx+=3){
        float x=p.x+dx,best=0,ya=0,yb=0;
        for(int dy=-6;dy<=6;++dy){
            float y=p.y+dy,a0,a1;
            if(!highSample(a,x,y-1,a0)||!highSample(a,x,y+1,a1))continue;
            float ga=a1-a0;
            if(std::abs(ga)<1.2f)continue;
            for(float e:{-1.f,-.5f,0.f,.5f,1.f}){
                float q=y+p.shift+e,b0,b1;
                if(!highSample(b,x,q-1,b0)||!highSample(b,x,q+1,b1))continue;
                float gb=b1-b0;if(ga*gb<=0||std::abs(gb)<1.2f)continue;
                float score=std::min(std::abs(ga),std::abs(gb))-.35f*std::abs(e);
                if(score>best){best=score;ya=y;yb=q;}
            }
        }
        if(best>1.2f){pa.push_back(chartPoint(x,ya));pb.push_back(chartPoint(x,yb));}
    }
    if(!fitSegment(pa,la)||!fitSegment(pb,lb))return false;
    Point2d u=la.b-la.a,v=lb.b-lb.a;
    return std::abs(u.dot(v)/(norm(u)*norm(v)))>.97;
}
struct Evaluation {
    float score=-1,before=0,after=0,outlineBefore=0,outlineAfter=0;
    int profiles=0,improved=0,borders=0,damaged=0;
    bool accepted=false;
};
// For each boundary, compare its independently traced physical outline
// with the proposed mapping. Projected-x changes are accounted for by the
// measured local line slope; do not trade a corrected edge for overshoot.
static void evaluateOutline(const Seam& s,const Correction& c,bool held,Evaluation& e,double& sum,double& w){
    std::vector<double> old,newer;std::vector<const OutlinePoint*> points;
    for(auto& p:s.outline)if(p.held==held)points.push_back(&p);
    if(points.size()<4)return;
    bool sourceA=c.source==s.a;
    auto p0=points.front(),p1=points.back();
    float slope=(sourceA?p1->ya-p0->ya:p1->yb-p0->yb)/std::max(1.f,p1->x-p0->x);
    for(auto p:points){
        float y=(p->ya+p->yb)*.5f;auto d=c.offset(p->x,y);
        float original=p->yb-p->ya,corrected=original+(sourceA?1.f:-1.f)*(d.y-slope*d.x);
        old.push_back(std::abs(original));newer.push_back(std::abs(corrected));
        if(std::abs(original)>1.5f&&corrected*original<0&&std::abs(corrected)>1.25f)++e.damaged;
    }
    float a=float(ground::median(old)),b=float(ground::median(newer));
    ++e.borders;e.outlineBefore+=a;e.outlineAfter+=b;
    if(b>a+.5f||(a>1.5f&&b>std::max(1.1f,a*.60f)))++e.damaged;
    if(a>1.5f&&a-b>.9f)++e.improved;
    sum+=3.*(a-b)/std::max(1.5f,a);w+=3.;
}
static Evaluation evaluateRoof(const Correction& c,const std::vector<Seam>& seams,
        const std::vector<ProjectedPatch>& patches,bool held,bool approximate=false){
    Evaluation e;double sum=0,w=0,bef=0,aft=0;int panelsImproved=0;
    for(const auto& s:seams)if((s.a==c.source||s.b==c.source)&&!s.outline.empty()){
        evaluateOutline(s,c,held,e,sum,w);
        for(const auto& p:s.profiles)if(p.holdout==held){
            float r0=p.baseline,r1=-2.f;
            if(approximate&&!c.plane){
                float pred=c.shift(p.x,p.y)*(p.a==c.source?-1.f:1.f);
                r1=p.at(pred);
            }else{
                Corr before,after;
                for(int yy=-7;yy<=7;++yy)for(int xx=-14+(held?1:0);xx<=14;xx+=2){
                    float u=p.x+xx,v=p.y+yy;
                    auto d=c.offset(u,v);float va,vb,wa,wb;
                    auto da=p.a==c.source?d:Point2f(),db=p.b==c.source?d:Point2f();
                    if(!highSample(patches[p.a],u,v,va)||!highSample(patches[p.b],u,v,vb)||
                       !highSample(patches[p.a],u+da.x,v+da.y,wa)||!highSample(patches[p.b],u+db.x,v+db.y,wb))continue;
                    before.add(va,vb);after.add(wa,wb);
                }
                r0=before.value();r1=after.value();
            }
            if(r0<-1.f||r1<-1.f){++e.damaged;continue;}
            float gain=r1-r0;sum+=gain;w+=1.;bef+=r0;aft+=r1;++e.profiles;
            if(gain>.10f)++panelsImproved;
            if(r0>.65f&&gain<-.13f)++e.damaged;
        }
    }
    if(e.profiles){e.before=float(bef/e.profiles);e.after=float(aft/e.profiles);}
    if(e.borders){e.outlineBefore/=e.borders;e.outlineAfter/=e.borders;}
    e.score=w?float(sum/w):-1.f;
    // Both observed boundaries must pass and internal line continuity
    // must improve as well; the sky cannot decide the panel geometry.
    e.accepted=e.borders>=2&&e.profiles>=3&&e.improved>=1&&panelsImproved>=2&&e.damaged==0&&e.score>.10f;
    return e;
}
static std::vector<Correction> planeCandidates(const Correction& base,const std::vector<Seam>& seams,
        const std::vector<ProjectedPatch>& patches,int n,int& trackCount){
    using namespace ground::tracks;
    std::vector<View> views(n);std::vector<LineTrack> tracks;std::vector<Group> groups;
    auto add=[&](const Seam& s,ground::Segment a,ground::Segment b){
        int i=int(views[s.a].lines.size()),j=int(views[s.b].lines.size());
        views[s.a].lines.push_back(a);views[s.b].lines.push_back(b);
        tracks.push_back({{{s.a,i},{s.b,j}}});
    };
    for(const auto& s:seams)if((s.a==base.source||s.b==base.source)&&!s.outline.empty()){
        std::vector<Point2d> a,b;ground::Segment la,lb;
        for(auto p:s.outline)if(!p.held){a.push_back(chartPoint(p.x,p.ya));b.push_back(chartPoint(p.x,p.yb));}
        if(fitSegment(a,la)&&fitSegment(b,lb))add(s,la,lb);
        for(auto p:s.profiles)if(!p.holdout&&panelSegments(patches[s.a],patches[s.b],p,la,lb))add(s,la,lb);
    }
    trackCount=int(tracks.size());
    if(tracks.size()<4)return {};
    for(auto& v:views)if(!v.lines.empty()){
        for(auto l:v.lines)v.pivot+=(l.a+l.b)*.5;
        v.pivot*=1./v.lines.size();
    }
    std::vector<int> vars(n,-1);vars[base.source]=0;std::vector<Correction> out;
    for(bool projective:{false,true}){
        if(projective&&tracks.size()<7)continue;
        auto matrices=optimize(views,groups,tracks,vars,2.,projective);
        Matx33d T=matrices[base.source];double scale;
        if(!bounded(T,views[base.source],scale)||scale<.90||scale>1.10)continue;
        for(float fraction:{.4f,.6f,.8f,1.f}){
            Matx33d F=Matx33d::eye()+(T-Matx33d::eye())*double(fraction);
            Correction c=base;c.plane=true;c.inversePlane=F.inv();
            bool safe=true;
            for(float y=c.top-25;y<=c.bottom;y+=8.f)for(float x=c.center-c.halfWidth;x<=c.center+c.halfWidth;x+=8.f){
                if(c.envelope(x-c.center,y)<.01f)continue;
                Point2f d;if(!c.planeDelta(x,y,d))safe=false;
            }
            if(safe)out.push_back(c);
        }
    }
    return out;
}
static Plan fit(const std::vector<Frame>& frames,const std::vector<Vec3f>& gains,
        const Mat& ownership,const LocalAlignment& local,const std::function<void(const std::string&)>& report){
    Plan out;int n=int(frames.size());
    const bool joint=std::any_of(frames.begin(),frames.end(),[](const Frame& f){return f.jointGround;});
    if(ownership.empty())return out;
    report("OpenCV: checking roof outlines and full structural edge sequences on the existing seams");
    std::vector<Seam> seams;
    auto eligible=[&](int a,int b){
        if(a<0||b<0||a==b)return false;
        int i=frames[a].target,j=frames[b].target;
        if(i>=19&&i<=26&&j>=19&&j<=26&&(std::abs(i-j)==1||std::abs(i-j)==7))return true;
        for(const auto& q:local.bands)if(q.a==a&&q.b==b&&q.top<localH*.54f)return true;
        return false;
    };
    for(int y=0;y<ownership.rows;++y)for(int x=1;x<ownership.cols;++x){
        int a=ownership.at<short>(y,x-1),b=ownership.at<short>(y,x);
        if(a>b)std::swap(a,b);if(!eligible(a,b))continue;
        auto it=std::find_if(seams.begin(),seams.end(),[&](const Seam& s){return s.a==a&&s.b==b;});
        if(it==seams.end()){Seam s;s.a=a;s.b=b;s.columns.resize(ownership.rows);seams.push_back(std::move(s));it=seams.end()-1;}
        it->columns[y].push_back(float(x*2)-.5f);
    }
    std::vector<ProjectedPatch> patches(n);std::vector<char> ready(n,0);
    auto get=[&](int i)->const ProjectedPatch& {
        if(!ready[i]){patches[i]=projectedPatch(frames[i],&local,i);ready[i]=1;}return patches[i];
    };
    std::vector<float> roofTop(n,1e5f),roofEnd(n,0.f);
    int outlines=0,measurements=0;
    for(auto& s:seams){
        bool upper=frames[s.a].target>=19;
        float begin=0,end=0,edge=0;
        if(upper){
            if(!measureOutline(frames,local,s,edge))continue;
            ++outlines;end=std::min(256.f,edge+145.f);
            for(int i:{s.a,s.b}){roofTop[i]=std::min(roofTop[i],edge-5);roofEnd[i]=std::max(roofEnd[i],end+22);}
            begin=edge+8;        }else{
            for(const auto& q:local.bands)if(q.a==s.a&&q.b==s.b){begin=q.top-35.f;end=q.top+19.f;}
        }
        if(end<=begin)continue;
        for(float y=begin;y<=end;y+=8.f){
            float x=s.x(y);if(x<0)continue;
            if(upper){
                // Do not use clouds or distant buildings as panel evidence.
                int good=0,attempt=0;
                for(int dx:{-10,0,10})for(int dy:{-4,4})for(int id:{s.a,s.b}){
                    Vec3f c;++attempt;if(rawSample(frames,local,id,x+dx,y+dy,c)&&material(c))++good;
                }
                if(good<attempt*3/4)continue;
            }
            auto p=profile(get(s.a),get(s.b),s,y,false,false);
            auto verify=profile(get(s.a),get(s.b),s,y,false,true);
            if(p.peak<0||verify.peak<0||std::abs(p.shift-verify.shift)>1.f)continue;
            s.profiles.push_back(std::move(p));s.profiles.push_back(std::move(verify));++measurements;
        }
    }
    // Search a small, physically coherent vertical scale/translation for a
    // source. Candidate must improve the silhouette *and* internal lines
    // against both adjacent seams, using held-out columns. Zero remains the
    // default. No changed pixels are allowed at unmeasured lower latitudes.
    struct Choice{bool beam=false;Correction c;float score=0,before=0,after=0;int held=0,edges=0,tracks=0;float outlineBefore=0,outlineAfter=0;};
    std::vector<Choice> choices;
    for(int i=0;i<n;++i){
        bool upper=frames[i].target>=19&&frames[i].target<=26;
        if(upper)continue;
        std::vector<const Profile*> ps;std::vector<int> neighbours;
        for(auto& s:seams)if(s.a==i||s.b==i){
            if(s.profiles.empty())continue;
            neighbours.push_back(s.a==i?s.b:s.a);
            for(auto& p:s.profiles)ps.push_back(&p);
        }
        if(ps.size()<8||(upper&&neighbours.size()<2))continue;
        Correction base;base.source=i;
        float minX=1e5f,maxX=-1e5f;
        for(auto p:ps){minX=std::min(minX,p->x);maxX=std::max(maxX,p->x);}
        if(maxX-minX>330.f)continue; // do not bridge unrelated longitude regions
        base.center=(minX+maxX)*.5f;base.halfWidth=(maxX-minX)*.5f+65.f;
        if(upper){
            base.top=roofTop[i];base.bottom=std::min(278.f,roofEnd[i]);base.anchor=base.top;
        }else{
            bool found=false;for(const auto& q:local.bands)if(q.a==i||q.b==i){
                base.top=q.top-35.f;base.anchor=q.top-20.f;base.bottom=std::min(localH*.55f,q.top+15.f);found=true;break;}
            if(!found)continue;
        }
        Choice best;float bestTraining=-1.f;
        for(float dy=upper?-6.f:-3.f;dy<=(upper?6.f:3.f);dy+=.5f)
            for(float slope=upper?-.055f:-.025f;slope<=(upper?.0551f:.0251f);slope+=upper?.005f:.0125f)
            for(float xs=upper?-.012f:0.f;xs<=(upper?.0121f:.0001f);xs+=.003f){
                if(std::abs(dy)<.25f&&std::abs(slope)<.003f&&std::abs(xs)<.001f)continue;
                Correction c=base;c.dy=dy;c.slope=slope;c.xSlope=xs;
                double train=0;int nt=0,improved=0,damaged=0,edges=0,edgeImproved=0;
                for(auto p:ps)if(!p->holdout){
                    float pred=c.shift(p->x,p->y)*(p->a==i?-1.f:1.f);
                    float r0=p->baseline,r1=p->at(pred);
                    if(r1<-1.f){++damaged;continue;}
                    float gain=r1-r0;train+=gain*(p->skyline?3.f:1.f);++nt;
                    if(gain>.10f)++improved;
                    if(r0>.62f&&gain<-.11f)++damaged;
                    if(p->skyline){
                        ++edges;float old=std::abs(p->shift),now=std::abs(p->shift-pred);
                        if(now>old+.5f||(old>=1.5f&&now>old*.75f))++damaged;
                        if(old>=1.5f&&now<old*.65f)++edgeImproved;
                    }
                }
                if(nt<4||damaged||improved<(upper?3:2)||train/nt<(upper?.08:.055))continue;
                if(upper&&(edges<2||edgeImproved<1))continue;
                // Candidate selection only uses training columns.
                float quality=float(train/nt);
                if(quality>bestTraining){bestTraining=quality;best.c=c;}
            }
        if(best.c.source>=0){
            // Validate the actual mapping of the chosen source, not the
            // approximate relative-shift model used to search candidates.
            double bef=0,aft=0,weight=0;int improved=0,damaged=0,edges=0,edgeImproved=0,nh=0;
            for(auto p:ps)if(p->holdout){
                Corr before,after;
                const auto& a=get(p->a);const auto& b=get(p->b);
                for(int yy=-7;yy<=7;++yy)for(int xx=-13;xx<=14;xx+=2){
                    float u=p->x+xx,v=p->y+yy,d=best.c.shift(u,v),va,vb,wa,wb;
                    if(!highSample(a,u,v,va)||!highSample(b,u,v,vb)||
                       !highSample(a,u,v+(p->a==i?d:0.f),wa)||!highSample(b,u,v+(p->b==i?d:0.f),wb))continue;
                    before.add(va,vb);after.add(wa,wb);
                }
                float r0=before.value(),r1=after.value();
                if(r0<-1.f||r1<-1.f){++damaged;continue;}
                float gain=r1-r0,w=p->skyline?3.f:1.f;bef+=r0*w;aft+=r1*w;weight+=w;++nh;
                if(gain>.10f)++improved;
                if(r0>.62f&&gain<-.11f)++damaged;
                if(p->skyline){
                    ++edges;
                    float pred=best.c.shift(p->x,p->y)*(p->a==i?-1.f:1.f);
                    float old=std::abs(p->shift),now=std::abs(p->shift-pred);
                    if(now>old+.5f||(old>=1.5f&&(now>old*.75f||gain<.12f)))++damaged;
                    if(old>=1.5f&&now<old*.65f&&gain>.12f)++edgeImproved;
                }
            }
            float quality=weight>0?float((aft-bef)/weight):0.f;
            if(nh<4||damaged||improved<(upper?3:2)||quality<(upper?.12f:.065f)||
                (upper&&(edges<2||edgeImproved<1)))best.c.source=-1;
            else{best.score=quality;best.before=float(bef/weight);best.after=float(aft/weight);best.held=nh;best.edges=edges;}
        }
        if(best.c.source>=0)choices.push_back(best);
    }
    // Train only on even-column observations. Use the ground plane
    // optimizer for roof hypotheses first; also test the bounded residual
    // model when the planar constraint is underdetermined or non-planar.
    std::ostringstream attempts;attempts<<"[";bool comma=false;
    for(int i=0;i<n;++i){
        if(frames[i].target<19||frames[i].target>26)continue;
        int borders=0,profiles=0;float minX=1e5f,maxX=-1e5f;
        for(const auto& s:seams)if((s.a==i||s.b==i)&&!s.outline.empty()){
            ++borders;profiles+=int(s.profiles.size());
            for(auto p:s.outline){minX=std::min(minX,p.x);maxX=std::max(maxX,p.x);}
        }
        if(borders<2||profiles<6||maxX-minX>330.f)continue;
        Correction base;base.source=i;base.center=(minX+maxX)*.5f;base.halfWidth=(maxX-minX)*.5f+65.f;
        base.top=roofTop[i];base.anchor=base.top;base.bottom=std::min(278.f,roofEnd[i]);
        int tracks=0;auto candidates=planeCandidates(base,seams,patches,n,tracks);
        // Rank the vertical model by training columns only. It uses three
        // smooth affine parameters, no independent per-line displacement.
        std::vector<std::pair<float,Correction>> ranked;
        for(float dy=-6;dy<=6;dy+=.5f)for(float slope=-.055f;slope<=.0551f;slope+=.005f)
            for(float xs=-.012f;xs<=.0121f;xs+=.003f){
                Correction c=base;c.dy=dy;c.slope=slope;c.xSlope=xs;
                auto e=evaluateRoof(c,seams,patches,false,true);
                if(e.accepted)ranked.emplace_back(e.score,c);
            }
        std::sort(ranked.begin(),ranked.end(),[](const auto& a,const auto& b){return a.first>b.first;});
        for(size_t k=0;k<std::min<size_t>(8,ranked.size());++k)candidates.push_back(ranked[k].second);
        Correction chosen;Evaluation bestTrain;float best=-1;
        for(auto c:candidates){
            auto e=evaluateRoof(c,seams,patches,false);
            if(e.accepted&&(e.score>best+.025f||(chosen.plane==c.plane&&e.score>best)||(c.plane&&!chosen.plane&&e.score>best-.025f))){best=e.score;chosen=c;bestTrain=e;}
        }
        Evaluation validation;
        if(chosen.source>=0)validation=evaluateRoof(chosen,seams,patches,true);
        if(comma)attempts<<",";comma=true;
        attempts<<"{\"source\":"<<i<<",\"borders\":"<<borders<<",\"profiles\":"<<profiles
            <<",\"planeTracks\":"<<tracks<<",\"trainingCandidates\":"<<candidates.size()
            <<",\"trainingScore\":"<<best<<",\"validationScore\":"<<validation.score<<",\"validationDamage\":"<<validation.damaged
            <<",\"validated\":"<<(validation.accepted?"true":"false")<<"}";
        if(chosen.source>=0&&validation.accepted){
            Choice c;c.c=chosen;c.score=validation.score;c.before=validation.before;c.after=validation.after;
            c.held=validation.profiles;c.edges=validation.borders;c.tracks=tracks;c.outlineBefore=validation.outlineBefore;c.outlineAfter=validation.outlineAfter;
            choices.push_back(c);
        }
    }
    attempts<<"]";
    std::sort(choices.begin(),choices.end(),[](const Choice& a,const Choice& b){return a.score+.10f*(a.outlineBefore-a.outlineAfter)>b.score+.10f*(b.outlineBefore-b.outlineAfter);});
    std::vector<char> occupied(n,0);
    std::ostringstream log;log<<"{\"applied\":";
    // Keep independent corrections independent. Two candidates sharing a
    // verified boundary would invalidate the held-out single-source test.
    std::vector<Choice> accepted;
    for(auto c:choices){
        int i=c.c.source;if(occupied[i])continue;
        accepted.push_back(c);out.corrections.push_back(c.c);occupied[i]=1;
        for(auto& s:seams)if((!s.profiles.empty()||!s.outline.empty())&&(s.a==i||s.b==i))occupied[s.a==i?s.b:s.a]=1;
    }
    // Bright panel roofs often have no sky silhouette. Register a dark
    // beam by its paired falling/rising edges on the actual overlap.
    // Estimate on alternate columns, then check the same shift on the rest.
    if(joint)for(const auto& seam:seams){
        if(frames[seam.a].target<19||occupied[seam.a]||occupied[seam.b])continue;
        for(int y=60;y<=184;y+=4){
            float x=seam.x(y);if(x<0)continue;
            auto stripe=[&](int id,float u,float v,float& edge){
                float lo=255,top=0,bottom=0;
                int at=0;
                for(int k=-20;k<=20;++k){
                    Vec3f rgb;if(!rawSample(frames,local,id,u,v+k,rgb))return false;
                    float l=luminance(rgb);
                    if(l<lo){lo=l;at=k;}
                    if(k<=-15)top+=l/6;
                    if(k>=15)bottom+=l/6;
                }
                if(std::abs(at)>9||std::min(top,bottom)<165||std::min(top,bottom)-lo<95)return false;
                // Subpixel lower edge, where the beam meets the bright panel.
                float level=(bottom+lo)*.5f,prev=lo;
                for(int k=at+1;k<=13;++k){
                    Vec3f rgb;if(!rawSample(frames,local,id,u,v+k,rgb))return false;
                    float l=luminance(rgb);
                    if(l>=level){edge=v+k-1+(level-prev)/(l-prev);return true;}
                    prev=l;
                }
                return false;
            };
            std::vector<float> train,held;
            for(int j=-12;j<=12;++j){
                float a,b;
                if(stripe(seam.a,x+j,y,a)&&stripe(seam.b,x+j,y,b))
                    (j%2?held:train).push_back(b-a);
            }
            if(train.size()<8||held.size()<8)continue;
            std::sort(train.begin(),train.end());
            float d=train[train.size()/2];
            if(std::abs(d)<.8f||std::abs(d)>4.5f||train[train.size()-3]-train[2]>1.1f)continue;
            float before=0,after=0;
            for(float q:held){before+=std::abs(q);after+=std::abs(q-d);}
            before/=held.size();after/=held.size();
            if(after>.55f||after>before*.4f)continue;
            bool clash=false;
            for(auto& c:out.corrections)if(c.source==seam.a||c.source==seam.b){
                float dx=std::abs(x-c.center);dx=std::min(dx,localW-dx);
                if(dx<c.halfWidth+76&&y>c.top-29&&y<c.bottom+15)clash=true;
            }
            if(clash)continue;
            for(int id:{seam.a,seam.b}){
                Choice q;auto& c=q.c;c.source=id;c.center=x;c.halfWidth=76;
                c.top=y-8;c.bottom=y+30;c.dy=(id==seam.a?-.5f:.5f)*d;
                q.held=int(held.size());q.edges=1;q.outlineBefore=before;q.outlineAfter=after;
                q.beam=true;accepted.push_back(q);out.corrections.push_back(c);
            }
        }
    }
    // Where both sides of one view agree on an elevated beam, anchor
    // that entire central beam to its own source and shift its neighbours.
    // Preserve the validated relative displacement across each seam.
    for(size_t i=0;i+1<accepted.size();++i)if(accepted[i].beam){
        auto& a=accepted[i].c;
        for(size_t j=i+1;j<accepted.size();++j)if(accepted[j].beam){
            auto& b=accepted[j].c;
            if(a.source!=b.source||std::abs(a.top-b.top)>8||a.dy*b.dy<=0)continue;
            for(auto k:{i,j}){
                auto& c=accepted[k].c;
                for(auto& q:accepted)if(q.beam&&q.c.center==c.center&&q.c.top==c.top&&q.c.source!=c.source)q.c.dy-=c.dy;
                c.dy=0;
            }
        }
    }
    out.corrections.clear();
    for(auto& q:accepted)if(!q.beam||q.c.dy!=0)out.corrections.push_back(q.c);
    log<<(accepted.empty()?"false":"true")<<",\"reason\":\"actual_seam_residual_validation\",\"verifiedOutlines\":"<<outlines<<",\"profileMeasurements\":"<<measurements<<",\"roofAttempts\":"<<attempts.str()<<",\"outlinePairs\":[";
    bool firstOutline=true;for(const auto& seam:seams)if(frames[seam.a].target>=19){if(!firstOutline)log<<",";firstOutline=false;std::vector<double> delta;for(auto p:seam.outline)delta.push_back(p.yb-p.ya);log<<"{\"a\":"<<seam.a<<",\"b\":"<<seam.b<<",\"candidateColumns\":"<<seam.outlineCandidates<<",\"columns\":"<<seam.outline.size()<<",\"signedOffset\":"<<seam.outlineMedian<<"}";}log<<"],\"members\":[";
    for(size_t k=0;k<accepted.size();++k){if(k)log<<",";auto q=accepted[k];
        log<<"{\"source\":"<<q.c.source<<",\"surface\":\""<<(frames[q.c.source].target>=19?"overhead":"foreground_steps")<<"\",\"center\":"<<q.c.center<<",\"top\":"<<q.c.top<<",\"bottom\":"<<q.c.bottom
           <<",\"dy\":"<<q.c.dy<<",\"slope\":"<<q.c.slope<<",\"xSlope\":"<<q.c.xSlope<<",\"anchor\":"<<q.c.anchor<<",\"heldOutProfiles\":"<<q.held
           <<",\"outlineChecks\":"<<q.edges<<",\"correlationBefore\":"<<q.before<<",\"correlationAfter\":"<<q.after<<",\"model\":\""<<(q.beam?"paired_beam_edges":q.c.plane?"shared_plane_line_tracks":"bounded_residual")<<"\",\"planeTracks\":"<<q.tracks<<",\"outlineErrorBefore\":"<<q.outlineBefore<<",\"outlineErrorAfter\":"<<q.outlineAfter;
        if(q.c.plane){log<<",\"inversePlane\":[";for(int j=0;j<9;++j){if(j)log<<",";log<<q.c.inversePlane.val[j];}log<<"]";}log<<"}";
    }
    log<<"]}";out.diagnostics=log.str();
    report("OpenCV: "+std::to_string(accepted.size())+" independently verified structural residual corrections");
    return out;
}
inline bool refine(const Plan& plan,const std::vector<Frame>& frames,const LocalAlignment& local,
        float u,float v,Sample& p){
    for(const auto& c:plan.corrections)if(c.source==p.index){
        auto d=c.offset(u,v);if(std::abs(d.x)+std::abs(d.y)<.03f)continue;
        float sx,sy,s;
        if(projectLocal(frames[p.index],p.index,local,localRay(u+d.x,v+d.y),u+d.x,v+d.y,sx,sy,s)){
            p.x=sx;p.y=sy;return true; // preserve ownership score
        }
        return false;
    }
    return false;
}
} // namespace ceiling

