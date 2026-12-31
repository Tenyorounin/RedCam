// Independently validated local similarity models. A bounded patch may align
// even when parallax makes a single full-frame homography impossible.
#pragma once
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <vector>
namespace sphere_region {
using namespace cv;
struct Observation {Point2f at,actual,baseline;};
struct Model {
    float a=1,b=0;Point2f t;
    Point2f map(Point2f p)const{return {a*p.x-b*p.y+t.x,b*p.x+a*p.y+t.y};}
    bool bounded()const{
        float s=std::hypot(a,b);
        return s>=.65f&&s<=1.55f&&std::abs(std::atan2(b,a))<.48f;
    }
};
struct Fit {
    Model model;std::vector<Point2f> hull;std::vector<int> inliers;
    Rect2f box;float before=0,after=0,p80=0;int held=0,good=0;
    bool valid()const{return hull.size()>=3;}
    bool map(Point2f p,Point2f& q)const{
        if(!valid()||p.x<box.x||p.y<box.y||p.x>box.x+box.width||p.y>box.y+box.height)return false;
        // Never promote pixels beyond observed support. Only the convex
        // region backed by training AND independent validation is eligible.
        if(pointPolygonTest(hull,p,false)<0)return false;
        q=model.map(p);
        return q.x>=0&&q.y>=0&&q.x<=1&&q.y<=1;
    }
};
inline float quantile(std::vector<float> v,float f){
    if(v.empty())return 1e6f;auto p=v.begin()+size_t(f*(v.size()-1));std::nth_element(v.begin(),p,v.end());return *p;
}
inline bool fromTwo(const Observation& x,const Observation& y,Model& m){
    Point2f p=y.at-x.at,q=y.actual-x.actual;float d=p.dot(p);
    if(d<.0016f)return false;
    m.a=p.dot(q)/d;m.b=p.cross(q)/d;m.t=x.actual-Point2f(m.a*x.at.x-m.b*x.at.y,m.b*x.at.x+m.a*x.at.y);
    return m.bounded();
}
inline bool refine(const std::vector<Observation>& p,const std::vector<int>& ids,Model& m){
    if(ids.size()<4)return false;
    Mat A(int(ids.size()*2),4,CV_64F),B(A.rows,1,CV_64F);
    for(size_t k=0;k<ids.size();++k){
        auto v=p[ids[k]];auto u=v.at;auto x=v.actual;
        auto r=A.ptr<double>(2*k);r[0]=u.x;r[1]=-u.y;r[2]=1;r[3]=0;B.at<double>(2*k)=x.x;
        r=A.ptr<double>(2*k+1);r[0]=u.y;r[1]=u.x;r[2]=0;r[3]=1;B.at<double>(2*k+1)=x.y;
    }
    Mat X;if(!solve(A,B,X,DECOMP_SVD))return false;
    m={float(X.at<double>(0)),float(X.at<double>(1)),{float(X.at<double>(2)),float(X.at<double>(3))}};return m.bounded();
}
inline Fit fit(const std::vector<Observation>& input,bool requireImprovement=true){
    // Deduplicate real features in both images, then split spatially.
    std::vector<Observation> p;
    for(auto o:input){
        if(!std::isfinite(o.at.x)||!std::isfinite(o.at.y)||!std::isfinite(o.actual.x)||!std::isfinite(o.actual.y)
           ||o.at.x<-.25f||o.at.x>1.25f||o.at.y<-.25f||o.at.y>1.25f||norm(o.actual-o.at)>.34f)continue;
        if(std::none_of(p.begin(),p.end(),[&](auto q){return norm(o.at-q.at)<.008f||norm(o.actual-q.actual)<.008f;}))p.push_back(o);
    }
    if(p.size()<7)return {};
    // A few highly distinctive real source features can support a rigid
    // local surface even when duplicate removal leaves fewer than ten.
    // Require near-unit similarity and leave-one-out validation at EVERY
    // independent feature; no minimum-inlier reduction for global pose.
    if(p.size()<10){
        std::vector<int> all;for(int k=0;k<int(p.size());++k)all.push_back(k);
        Model m;if(!refine(p,all,m))return {};
        float scale=std::hypot(m.a,m.b);
        if(scale<.85f||scale>1.15f||std::abs(std::atan2(m.b,m.a))>.18f)return {};
        Fit out;out.model=m;out.held=int(p.size());std::vector<float> before,after;std::vector<Point2f> supported;
        for(int k=0;k<int(p.size());++k){
            auto train=all;train.erase(train.begin()+k);Model held;
            if(!refine(p,train,held))return {};
            float error=norm(held.map(p[k].at)-p[k].actual),base=norm(p[k].baseline-p[k].actual);
            before.push_back(base);after.push_back(error);
            if(error<.009f&&(!requireImprovement||error<=base+.002f)){
                ++out.good;supported.push_back(p[k].at);
            }
            if(error>.021f||norm(m.map(p[k].at)-p[k].actual)>.009f)return {};
        }
        out.before=quantile(before,.5f);out.after=quantile(after,.5f);out.p80=quantile(after,.8f);
        if(out.good<int(p.size())-1||out.p80>.009f||
           (requireImprovement&&(out.before<.045f||out.after>out.before*.20f)))return {};
        convexHull(supported,out.hull);
        if(out.hull.size()<3||std::abs(contourArea(out.hull))<.003f)return {};
        float x0=2,y0=2,x1=-2,y1=-2;
        for(auto q:out.hull){x0=std::min(x0,q.x);x1=std::max(x1,q.x);y0=std::min(y0,q.y);y1=std::max(y1,q.y);}
        out.box=Rect2f(x0,y0,x1-x0,y1-y0);
        if(out.box.width<.06f||out.box.height<.06f)return {};
        for(int i=0;i<int(input.size());++i){Point2f q;if(out.map(input[i].at,q)&&norm(q-input[i].actual)<.009f)out.inliers.push_back(i);}
        return out;
    }
    std::sort(p.begin(),p.end(),[](auto a,auto b){return a.at.y==b.at.y?a.at.x<b.at.x:a.at.y<b.at.y;});
    std::vector<int> train,held;for(int i=0;i<int(p.size());++i)(i%3==1?held:train).push_back(i);
    if(train.size()<6||held.size()<3)return {};
    Model best;std::vector<int> support;double bestCost=1e9;
    // Fixed bounded hypothesis budget. Spatial groups are small, so test
    // pairs spread throughout the training set rather than random corners.
    int step=std::max(1,int(train.size()/36));
    for(size_t i=0;i<train.size();i+=step)for(size_t j=i+1;j<train.size();j+=step){
        Model m;if(!fromTwo(p[train[i]],p[train[j]],m))continue;
        std::vector<int> in;double cost=0;
        for(int k:train){double e=norm(m.map(p[k].at)-p[k].actual);if(e<.013){in.push_back(k);cost+=e;}}
        if(in.size()>support.size()||(in.size()==support.size()&&cost<bestCost)){support=std::move(in);best=m;bestCost=cost;}
    }
    if(support.size()<6||support.size()<.55*train.size()||!refine(p,support,best))return {};
    Fit out;out.model=best;out.held=int(held.size());std::vector<float> before,after;std::vector<Point2f> points;
    for(int k:held){
        auto o=p[k];float a=norm(best.map(o.at)-o.actual),b=norm(o.baseline-o.actual);
        before.push_back(b);after.push_back(a);
        if(a<.013f&&(!requireImprovement||a<=b+.002f)){++out.good;points.push_back(o.at);}
    }
    out.before=quantile(before,.5f);out.after=quantile(after,.5f);out.p80=quantile(after,.8f);
    if(out.good<3||out.good<.72f*held.size()||out.p80>.025f||
       (requireImprovement&&(out.before<.007f||out.after>out.before*.65f)))return {};
    for(int k:support)if(norm(best.map(p[k].at)-p[k].actual)<.013f)points.push_back(p[k].at);
    convexHull(points,out.hull);
    if(out.hull.size()<3||std::abs(contourArea(out.hull))<.0018)return {};
    float x0=2,y0=2,x1=-2,y1=-2;
    for(auto q:out.hull){x0=std::min(x0,q.x);x1=std::max(x1,q.x);y0=std::min(y0,q.y);y1=std::max(y1,q.y);}
    out.box=Rect2f(x0,y0,x1-x0,y1-y0);
    if(out.box.width<.05f||out.box.height<.05f)return {};
    // Return original observations corroborated by the validated model.
    for(int i=0;i<int(input.size());++i){Point2f q;if(out.map(input[i].at,q)&&norm(q-input[i].actual)<.013f)out.inliers.push_back(i);}
    return out;
}
inline std::vector<Fit> groups(const std::vector<Observation>& points,bool requireImprovement=true){
    std::vector<Fit> result;
    auto add=[&](const std::vector<Observation>& p){
        auto f=fit(p,requireImprovement);if(!f.valid())return;
        // Only retain distinct support patches, not overlapping duplicates.
        for(auto& q:result){auto inter=f.box&q.box;
            if(inter.area()>.72f*std::min(f.box.area(),q.box.area())&&norm(f.model.map(f.box.tl())-q.model.map(f.box.tl()))<.016){
                if(f.box.area()>q.box.area())q=std::move(f);return;
            }}
        result.push_back(std::move(f));
    };
    add(points);
    for(float span:{.30f,.50f})for(float y=-.05f;y<=1.05f;y+=span*.65f)for(float x=-.05f;x<=1.05f;x+=span*.65f){
        std::vector<Observation> p;
        for(auto v:points)if(std::abs(v.at.x-x)<span*.5f&&std::abs(v.at.y-y)<span*.5f)p.push_back(v);
        if(p.size()>=7)add(p);
    }
    std::sort(result.begin(),result.end(),[](auto& a,auto& b){return a.good*a.box.area()>b.good*b.box.area();});
    if(result.size()>10)result.resize(10);return result;
}
}
