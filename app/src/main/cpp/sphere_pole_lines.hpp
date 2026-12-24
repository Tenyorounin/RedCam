// Included inside joint_ground. A pole with matches concentrated on one
// side can drift across a plain floor. Check long lines that continue into
// the ring in a metric top-down chart. Never resize an image to close gaps.
namespace pole_lines {
constexpr int side=800;
constexpr double center=400., focal=440.;
struct Line { Point2d a,b,n; };
struct SampleLine { Point2d p,n; double d; int group; };

static std::vector<Line> detect(const Mat& image,const Mat& valid){
    Mat gray,base,mask; cvtColor(image,gray,COLOR_BGR2GRAY);
    gray.convertTo(gray,CV_32F);
    GaussianBlur(gray,base,Size(31,31),6.);
    subtract(gray,base,gray);gray.convertTo(gray,CV_8U,4,128);
    erode(valid,mask,Mat::ones(13,13,CV_8U));
    std::vector<Vec4f> raw;
    createLineSegmentDetector(LSD_REFINE_NONE)->detect(gray,raw);
    std::vector<Line> out;
    for(auto l:raw){
        Point2d a(l[0],l[1]),b(l[2],l[3]),mid=(a+b)*.5;
        double length=norm(a-b);
        if(length<45||!mask.at<uchar>(cvRound(mid.y),cvRound(mid.x)))continue;
        Point2d n((b.y-a.y)/length,(a.x-b.x)/length);
        if(n.x+n.y<0)n=-n;
        out.push_back({a,b,n});
    }
    std::sort(out.begin(),out.end(),[](const Line&a,const Line&b){return norm(a.a-a.b)>norm(b.a-b.b);});
    if(out.size()>160)out.resize(160);
    return out;
}

// Fit one near-identity affine map. Six parameters keep every straight
// line straight. Endpoints constrain only displacement normal to a line.
using Row=Vec<double,6>;
static Row basis(const SampleLine& s){
    double x=s.p.x-center,y=s.p.y-center;
    return Row(x*s.n.x,y*s.n.x,center*s.n.x,x*s.n.y,y*s.n.y,center*s.n.y);
}
static Row estimate(const std::vector<SampleLine>& obs,int omit){
    Row r=Row::all(0);
    for(int step=0;step<6;++step){
        Matx<double,6,6> A=Matx<double,6,6>::zeros();Row b=Row::all(0);
        for(int j=0;j<6;++j)A(j,j)=(j%3==2?225.:10000.);
        for(auto& s:obs)if(s.group!=omit){
            Row h=basis(s);double e=(h.dot(r)-s.d)/4,w=1/(1+e*e);
            for(int i=0;i<6;++i){
                b[i]+=w*h[i]*s.d;
                for(int j=0;j<6;++j)A(i,j)+=w*h[i]*h[j];
            }
        }
        r=A.solve(b,DECOMP_CHOLESKY);
    }
    return r;
}

static std::string refine(std::vector<Frame>& frames){
    int id=-1;std::vector<int> lower;
    for(int i=0;i<int(frames.size());++i)if(frames[i].jointGround){
        if(frames[i].target==0)id=i;
        else if(frames[i].target>=1&&frames[i].target<=8)lower.push_back(i);
    }
    if(id<0||lower.size()!=8)return R"({"applied":false,"reason":"missing_plane"})";
    Mat pole=Mat::zeros(side,side,CV_8UC3),ring=pole.clone();
    Mat pm=Mat::zeros(side,side,CV_8U),rm=pm.clone();
    parallel_for_(Range(0,side),[&](const Range& range){
        for(int y=range.start;y<range.end;++y)for(int x=0;x<side;++x){
            Vec3f ray(float((x-center)/focal),1,float((y-center)/focal));
            ray*=float(1./norm(ray));
            float u,v,s,best=-2;
            auto write=[&](int j,Mat& dst,Mat& mask){
                Vec3f c=color(frames[j],{j,u,v,s});
                dst.at<Vec3b>(y,x)=Vec3b(saturate_cast<uchar>(c[0]),saturate_cast<uchar>(c[1]),saturate_cast<uchar>(c[2]));
                mask.at<uchar>(y,x)=255;
            };
            if(project(frames[id],ray,u,v,s))write(id,pole,pm);
            for(int i:lower)if(project(frames[i],ray,u,v,s)&&s>best){best=s;write(i,ring,rm);}
        }
    });
    auto a=detect(pole,pm),b=detect(ring,rm);
    std::vector<Line> groups;
    std::vector<SampleLine> obs;
    for(auto& l:a)for(auto& t:b){
        if(std::abs(l.n.dot(t.n))<.998)continue;
        Point2d e=t.b-t.a;
        auto dist=[&](Point2d x){
            return norm(x-t.a-e*std::clamp((x-t.a).dot(e)/e.dot(e),0.,1.));
        };
        Point2d q=dist(l.a)<dist(l.b)?l.a:l.b;
        double d=(t.a-q).dot(t.n);
        if(dist(q)>95||std::abs(d)>26)continue;
        int group=0;
        for(auto& g:groups){
            if(std::abs(l.n.dot(g.n))>.996&&std::abs((q-g.a).dot(g.n))<10)break;
            ++group;
        }
        if(group==int(groups.size()))groups.push_back(l);
        obs.push_back({q,t.n,d,group});
    }
    std::ostringstream log;
    log<<"{\"tracks\":"<<groups.size()<<",\"samples\":"<<obs.size();
    auto reject=[&](std::string why){return log.str()+",\"applied\":false,\"reason\":\""+why+"\"}";};
    if(groups.size()<5||groups.size()>30||obs.size()<15)return reject("insufficient_lines");
    // Leave out a complete collinear track, including both sides of
    // a grout line. A cluster of duplicate segments gets only one vote.
    double before=0,after=0;int improved=0,damaged=0;bool crossed=false;
    for(int k=0;k<int(groups.size());++k){
        Row fit=estimate(obs,k);
        double u=0,v=0;int count=0;
        for(auto& s:obs)if(s.group==k){
            u+=std::min(18.,std::abs(s.d));
            v+=std::min(18.,std::abs(basis(s).dot(fit)-s.d));++count;
        }
        before+=u/count;after+=v/count;
        improved+=v+count<u;damaged+=v>u+3*count;
        for(int j=0;j<k;++j)if(std::abs(groups[k].n.dot(groups[j].n))<.55)crossed=true;
    }
    before/=groups.size();after/=groups.size();
    log<<",\"heldBefore\":"<<before<<",\"heldAfter\":"<<after<<",\"improved\":"<<improved<<",\"damaged\":"<<damaged;
    if(!crossed||improved<3||damaged||before<3||after>.78*before)return reject("held_line_error");
    Row r=estimate(obs,-1);
    Matx33d T(1+r[0],r[1],r[2]*center/focal,r[3],1+r[4],r[5]*center/focal,0,0,1);
    log<<",\"chartTransform\":[";for(int k=0;k<6;++k){if(k)log<<",";log<<T.val[k];}log<<"]";
    double length=std::sqrt(r[0]*r[0]+r[1]*r[1]+r[3]*r[3]+r[4]*r[4]);
    if(!std::isfinite(length)||length>.085||std::hypot(r[2],r[5])>.055)return reject("large_motion");
    // A line fit must not pull an already aligned part of the ring apart.
    double drift=0;int anchors=0;
    for(auto& s:obs)if(std::abs(s.d)<2){
        drift+=std::abs(basis(s).dot(r));++anchors;
    }
    log<<",\"anchorDrift\":"<<drift/std::max(1,anchors);
    if(anchors<3||drift>2*anchors)return reject("anchor_drift");
    auto temp=frames;Matx33d P,S(1,0,0,0,0,1,0,1,0);
    for(int k=0;k<9;++k)P.val[k]=frames[id].jointProjection.val[k];
    P=P*S*T.inv()*S;
    for(int k=0;k<9;++k)temp[id].jointProjection.val[k]=float(P.val[k]);
    if(!safeRendered(frames[id],temp[id]))return reject("unsafe_projection");
    Mat old=realCoverage(frames),next=realCoverage(temp);
    int lost=countNonZero(old&~next),gained=countNonZero(next&~old);
    log<<",\"lost\":"<<lost<<",\"gained\":"<<gained;
    const int missing=int(old.total())-countNonZero(old);
    if(lost>int(old.total()*.003)||lost>std::max(12,int(.32*missing))||countNonZero((old.rowRange(0,old.rows*3/4)&~next.rowRange(0,next.rows*3/4))))return reject("coverage_loss");
    frames[id].jointProjection=temp[id].jointProjection;
    return log.str()+",\"applied\":true}";
}

// A global exposure limit can clip all three pole gains even though
// independent overlaps still agree. Recheck only the pole midtones.
static void balance(const std::vector<Frame>& frames,std::vector<Vec3f>& gains){
    int id=-1;
    std::vector<int> lower;
    for(int i=0;i<int(frames.size());++i)if(frames[i].jointGround){
        if(frames[i].target==0)id=i;
        else if(frames[i].target>=1&&frames[i].target<=8)lower.push_back(i);
    }
    if(id<0||lower.size()!=8)return;
    using Channels=std::array<std::vector<float>,3>;
    std::vector<Channels> train(frames.size()),held(frames.size());
    auto midtone=[](Vec3f a){return std::min({a[0],a[1],a[2]})>30&&std::max({a[0],a[1],a[2]})<232;};
    for(int y=0;y<side;++y)for(int x=0;x<side;++x){
        Vec3f ray(float((x-center)/focal),1,float((y-center)/focal));
        ray*=float(1./norm(ray));
        float u,v,s;
        if(!project(frames[id],ray,u,v,s)||s<.012f)continue;
        Vec3f a=color(frames[id],{id,u,v,s});
        if(!midtone(a))continue;
        Sample other;
        for(int i:lower)if(project(frames[i],ray,u,v,s)&&s>other.score)other={i,u,v,s};
        if(other.index<0||other.score<.04f)continue;
        Vec3f b=color(frames[other.index],other);
        if(!midtone(b))continue;
        a=a.mul(gains[id]);b=b.mul(gains[other.index]);
        auto& set=((x/12+y/12)%2?held:train)[other.index];
        for(int k=0;k<3;++k)set[k].push_back(b[k]/a[k]);
    }
    auto median=[](std::vector<float>& v){
        std::sort(v.begin(),v.end());return .5f*(v[v.size()/2]+v[(v.size()-1)/2]);
    };
    Channels ratios;
    for(int i:lower)if(train[i][0].size()>=30&&held[i][0].size()>=30)
        for(int k=0;k<3;++k)ratios[k].push_back(median(train[i][k]));
    if(ratios[0].size()<3)return;
    Vec3f correction;
    for(int k=0;k<3;++k)correction[k]=std::clamp(median(ratios[k]),.84f,1.12f);
    if(std::max({correction[0],correction[1],correction[2]})-std::min({correction[0],correction[1],correction[2]})>.08f)return;
    float before=0,after=0;int better=0;
    for(int i:lower)if(train[i][0].size()>=30&&held[i][0].size()>=30){
        float a=0,b=0;
        for(int k=0;k<3;++k){
            float q=median(held[i][k]);
            a+=std::abs(q-1.f);b+=std::abs(q-correction[k]);
        }
        if(b>a+.09f)return;
        before+=a;after+=b;better+=b<a;
    }
    if(better>=3&&after<before*.75f)gains[id]=gains[id].mul(correction);
}
} // namespace pole_lines
