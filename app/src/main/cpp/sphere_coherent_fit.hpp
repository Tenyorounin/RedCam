// A single coherent similarity for close objects whose opposing overlaps
// disagree with a rotation-only camera model. Never deform verified cameras.
#pragma once
#include "sphere_regional_fit.hpp"
namespace sphere_coherent {
using namespace cv;
using Observation=sphere_region::Observation;
// Subject boxes and their dilated low-pass masks protect against ghosting.
// They are not evidence that a photographed pixel is geometrically invalid.
// An independently checked coherent surface may own the primary sample;
// it still participates in the normal contamination checks for blending.
inline bool primaryEligible(bool mapped,bool coherent,bool blendExcluded){
    return mapped&&(coherent||!blendExcluded);
}

struct Fit {
    bool accepted=false, silhouette=false;
    float aspect=1.f,a=1.f,b=0.f,dx=0.f,dy=0.f,before=0.f,after=0.f,p80=0.f;
    float topX=0.f,topY=0.f,topScale=1.f,maskBefore=0.f,maskAfter=0.f;
    int held=0,anchors=0;
    Point2f physical(Point2f p)const{return {(p.x-.5f)*aspect,p.y-.5f};}
    Point2f normalized(Point2f p)const{return {p.x/aspect+.5f,p.y+.5f};}
    Point2f base(Point2f p)const{p=physical(p);return normalized({a*p.x-b*p.y+dx,b*p.x+a*p.y+dy});}
    Point2f forward(Point2f p)const{
        auto q=base(p);float t=std::clamp((.55f-p.y)/.35f,0.f,1.f);t=t*t*(3-2*t);
        q.x+=((q.x-.5f)*(topScale-1.f)+topX)*t;q.y+=topY*t;return q;
    }
    Point2f inverseBase(Point2f q)const{
        q=physical(q)-Point2f(dx,dy);float d=a*a+b*b;
        return normalized({(a*q.x+b*q.y)/d,(-b*q.x+a*q.y)/d});
    }
    bool inverse(Point2f q,Point2f& p)const{
        if(!accepted||q.x<-.25f||q.x>1.25f||q.y<-.25f||q.y>1.25f)return false;
        p=inverseBase(q);
        if(silhouette)for(int k=0;k<5;++k){auto f=forward(p);p=inverseBase(q-f+base(p));}
        return p.x>=0&&p.y>=0&&p.x<=1&&p.y<=1&&norm(forward(p)-q)<.002f;
    }
};
inline float median(std::vector<float> v){return sphere_region::quantile(std::move(v),.5f);}
inline Fit fit(const std::vector<std::vector<Observation>>& groups,float aspect){
    Fit r;r.aspect=aspect;
    std::vector<Observation> train,held;std::vector<std::vector<Observation>> tests;
    std::vector<Point2f> centers,shifts;
    for(auto g:groups){
        std::sort(g.begin(),g.end(),[](auto a,auto b){return a.actual.y==b.actual.y?a.actual.x<b.actual.x:a.actual.y<b.actual.y;});
        std::vector<Observation> unique;
        for(auto o:g)if(std::isfinite(o.at.x)&&std::isfinite(o.at.y)&&norm(o.at-o.actual)<.45f&&
            std::none_of(unique.begin(),unique.end(),[&](auto p){return norm(p.actual-o.actual)<.006f||norm(p.at-o.at)<.006f;}))unique.push_back(o);
        if(unique.size()<12)continue;
        Point2f c,s;std::vector<Observation> test;
        for(size_t i=0;i<unique.size();++i){auto o=unique[i];c+=o.actual;s+=o.at-o.actual;
            if(i%3==1)test.push_back(o);else train.push_back(o);}
        c*=1.f/unique.size();s*=1.f/unique.size();centers.push_back(c);shifts.push_back(s);
        held.insert(held.end(),test.begin(),test.end());tests.push_back(std::move(test));
    }
    if(tests.size()<2||held.size()<8)return r;
    // Require opposing displacements, not a small common camera rotation.
    bool opposition=false;
    for(size_t i=0;i<centers.size();++i)for(size_t j=i+1;j<centers.size();++j)
        if(std::abs(centers[i].x-centers[j].x)>.24f&&shifts[i].x*shifts[j].x<-.0025f)opposition=true;
    if(!opposition)return r;
    // Robust iteratively reweighted physical-pixel similarity.
    auto solveModel=[&](const std::vector<Observation>& train){
    for(int it=0;it<12;++it){
        Mat A(int(train.size()*2),4,CV_64F),B(A.rows,1,CV_64F);
        for(size_t k=0;k<train.size();++k){
            auto o=train[k];auto p=r.physical(o.actual),q=r.physical(o.at);
            double e=norm(r.physical(r.base(o.actual))-q);
            double w=it?std::pow(1.+e*e/(.008*.008),-.25):1.;
            auto x=A.ptr<double>(2*k);x[0]=w*p.x;x[1]=-w*p.y;x[2]=w;x[3]=0;B.at<double>(2*k)=w*q.x;
            auto y=A.ptr<double>(2*k+1);y[0]=w*p.y;y[1]=w*p.x;y[2]=0;y[3]=w;B.at<double>(2*k+1)=w*q.y;
        }
        Mat X;if(!solve(A,B,X,DECOMP_SVD))return false;
        r.a=float(X.at<double>(0));r.b=float(X.at<double>(1));r.dx=float(X.at<double>(2));r.dy=float(X.at<double>(3));
    }
    return true;};
    if(!solveModel(train))return Fit();
    float scale=std::hypot(r.a,r.b);
    if(scale<.50f||scale>.85f||std::abs(std::atan2(r.b,r.a))>.24f||std::abs(r.dx)>.19f||std::abs(r.dy)>.22f)return Fit();
    std::vector<float> before,after;
    for(auto& t:tests){std::vector<float> b,a;for(auto o:t){
        b.push_back(float(norm(r.physical(o.actual)-r.physical(o.at))));
        a.push_back(float(norm(r.physical(r.base(o.actual))-r.physical(o.at))));
    }if(median(b)<.025f||median(a)>median(b)*.64f)return Fit();
        before.insert(before.end(),b.begin(),b.end());after.insert(after.end(),a.begin(),a.end());
    }
    r.before=median(before);r.after=median(after);r.p80=sphere_region::quantile(after,.8f);r.held=int(held.size());r.anchors=int(tests.size());
    r.accepted=r.before>.06f&&r.after<r.before*.40f&&r.p80<.065f;
    if(r.accepted){
        auto validated=r;train.insert(train.end(),held.begin(),held.end());
        if(!solveModel(train)||std::abs(std::hypot(r.a,r.b)-std::hypot(validated.a,validated.b))>.06f)r=validated;
    }
    return r;
}
// Relative depth is useful as a silhouette only, not a calibrated distance.
inline float sample(const Mat& m,Point2f p){
    if(m.empty()||p.x<0||p.y<0||p.x>1||p.y>1)return -1.f;
    float x=p.x*(m.cols-1),y=p.y*(m.rows-1);int u=std::min(int(x),m.cols-2),v=std::min(int(y),m.rows-2);
    float dx=x-u,dy=y-v;return (1-dy)*((1-dx)*m.at<float>(v,u)+dx*m.at<float>(v,u+1))+dy*((1-dx)*m.at<float>(v+1,u)+dx*m.at<float>(v+1,u+1));
}
inline Mat structure(const Mat& image){
    if(image.empty())return {};
    Mat g;extractChannel(image,g,1);resize(g,g,Size(256,336),0,0,INTER_AREA);
    std::vector<float> data;data.reserve(g.total());
    for(int y=0;y<g.rows;y+=2)for(int x=0;x<g.cols;x+=2)data.push_back(float(g.at<uchar>(y,x)));
    float lo=sphere_region::quantile(data,.035f),hi=sphere_region::quantile(data,.965f);
    g.convertTo(g,CV_8U,235.f/std::max(12.f,hi-lo),10.f-lo*235.f/std::max(12.f,hi-lo));
    Mat clahe;createCLAHE(2.,Size(8,8))->apply(g,clahe);clahe.convertTo(g,CV_32F,1./255.);
    Mat blur,absG;GaussianBlur(g,blur,Size(),1.7);g-=blur;absdiff(g,Scalar(0),absG);GaussianBlur(absG,blur,Size(),2.2);divide(g,blur+.035,g);return g;
}
inline Mat mask(const Mat& depth,bool top){
    if(depth.empty()||depth.type()!=CV_32F)return {};
    std::vector<float> v;for(int y=0;y<depth.rows;++y)if(top?y<depth.rows*.30:y>=depth.rows*.72)
        for(int x=0;x<depth.cols;++x)v.push_back(depth.at<float>(y,x));
    float lo=sphere_region::quantile(v,.20f),hi=sphere_region::quantile(v,.65f);
    if(hi-lo<.05f)return {};
    Mat m=(depth-lo)/(hi-lo);cv::max(m,0,m);cv::min(m,1,m);return m;
}
struct DepthPoint {Point2f p;float a,structure,edge;bool held;};
struct Evidence {float score=100.f,mask=1.f,edge=1.f,corr=0.f;int valid=0,confident=0;};
template<class Ref>
inline Evidence evaluate(const Fit& fit,const std::vector<DepthPoint>& points,Ref reference,bool held){
    Evidence r;float sum=0,edge=0,sa=0,sb=0,saa=0,sbb=0,sab=0;int edges=0,n=0;
    for(auto p:points){if(p.held!=held)continue;
        float b,g;if(!reference(fit.forward(p.p),b,g))continue;
        ++r.valid;
        if(std::abs(p.a-.5f)>.18f&&std::abs(b-.5f)>.18f){sum+=std::abs(p.a-b);++r.confident;}
        if(p.edge>.22f){edge+=std::abs(p.a-b);++edges;}
        if(std::abs(p.structure)>.15f&&std::abs(g)>.15f){sa+=p.structure;sb+=g;saa+=p.structure*p.structure;sbb+=g*g;sab+=p.structure*g;++n;}
    }
    if(r.valid<25||r.confident<18)return r;
    r.mask=sum/r.confident;r.edge=edges>=5?edge/edges:.5f;
    if(n>20)r.corr=(sab-sa*sb/n)/std::sqrt(std::max(1e-6f,(saa-sa*sa/n)*(sbb-sb*sb/n)));
    r.score=r.mask+.35f*r.edge-.22f*r.corr+.04f*(std::abs(fit.topX)*fit.aspect+std::abs(fit.topY)+std::abs(fit.topScale-1.f))
        +.10f*std::max(0,(held?120:240)-r.valid)/float(held?120:240);
    return r;
}
template<class Ref>
inline bool refineSilhouette(Fit& f,const Mat& mask,const Mat& structure,Ref ref){
    if(!f.accepted||mask.empty()||structure.empty())return false;
    Mat gx,gy;Sobel(mask,gx,CV_32F,1,0,3);Sobel(mask,gy,CV_32F,0,1,3);
    std::vector<DepthPoint> points;
    for(int y=2;y<mask.rows*.33;y+=1)for(int x=2;x<mask.cols-2;x+=1){
        Point2f p(float(x)/(mask.cols-1),float(y)/(mask.rows-1));
        points.push_back({p,mask.at<float>(y,x),sample(structure,p),std::hypot(gx.at<float>(y,x),gy.at<float>(y,x)),((x/3+y/3)%3)==1});
    }
    auto start=evaluate(f,points,ref,false),check=evaluate(f,points,ref,true);
    if(start.score>=99.f||check.score>=99.f)return false;
    Fit best=f;auto cost=start;
    for(int dy=-5;dy<=2;++dy)for(int dx=-4;dx<=4;++dx)for(int s=-2;s<=2;++s){
        Fit z=f;z.topX=dx*.025f;z.topY=dy*.018f;z.topScale=1+s*.045f;
        auto e=evaluate(z,points,ref,false);if(e.valid>=start.valid*.85f&&e.score<cost.score){cost=e;best=z;}
    }
    Fit seed=best;
    for(int dy=-2;dy<=2;++dy)for(int dx=-2;dx<=2;++dx)for(int s=-1;s<=1;++s){
        Fit z=seed;z.topX+=dx*.006f;z.topY+=dy*.006f;z.topScale+=s*.013f;
        auto e=evaluate(z,points,ref,false);if(e.valid>=start.valid*.85f&&e.score<cost.score){cost=e;best=z;}
    }
    auto validation=evaluate(best,points,ref,true);
    if(cost.score>=start.score*.90f||validation.score>=check.score*.92f||
        validation.mask>check.mask*.96f||validation.valid<std::max(70.f,check.valid*.85f))return false;
    // Reject any fold in the corrected chart.
    for(int y=0;y<10;++y)for(int x=0;x<10;++x){
        Point2f p(x*.1f,y*.1f);auto a=best.forward(p),u=best.forward(p+Point2f(.01f,0))-a,v=best.forward(p+Point2f(0,.01f))-a;
        if(u.cross(v)<.000018f)return false;
    }
    best.silhouette=true;best.maskBefore=check.mask;best.maskAfter=validation.mask;f=best;return true;
}
}
