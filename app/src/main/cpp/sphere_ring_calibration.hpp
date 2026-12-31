// Same-lens focal calibration and coherent equatorial camera
// graph. Fit actual correspondences, never "zoom" a single source to hide a
// seam. The measured chart constrains loop order, gravity and global gauge.
#pragma once
#include <opencv2/core.hpp>
#include <opencv2/calib3d.hpp>
#include <algorithm>
#include <cmath>
#include <vector>
#include <limits>
#include <utility>
namespace sphere_ring {
using namespace cv;
constexpr double deg=CV_PI/180.;
struct View {
    Matx33d R=Matx33d::eye();
    double focal=0,cx=.5,cy=.5;
    Size size;
};
struct Pair {int a=-1,b=-1;std::vector<std::pair<Point2f,Point2f>> points;};
inline double angle(Vec3d a,Vec3d b){return std::acos(std::clamp(a.dot(b),-1.,1.))/deg;}
inline double rotationDistance(const Matx33d& a,const Matx33d& b){
    auto d=a.t()*b;return std::acos(std::clamp((d(0,0)+d(1,1)+d(2,2)-1.)*.5,-1.,1.))/deg;
}
inline Matx33d rotation(const Matx33d& c){
    Mat w,u,v;SVD::compute(Mat(c),w,u,v,SVD::FULL_UV);
    Mat q=u*v;if(determinant(q)<0){u.col(2)*=-1;q=u*v;}
    Matx33d result;for(int i=0;i<9;++i)result.val[i]=q.at<double>(i/3,i%3);return result;
}
inline Vec3d ray(const View& v,Point2f p,double scale){
    double f=v.focal*scale*std::max(v.size.width,v.size.height);
    Vec3d r((p.x*(v.size.width-1)-v.cx*v.size.width)/f,
            (p.y*(v.size.height-1)-v.cy*v.size.height)/f,1.);
    return r/norm(r);
}
inline double quantile(std::vector<double> v,double f){
    if(v.empty())return 1e6;
    auto i=v.begin()+std::min(v.size()-1,size_t(f*v.size()));std::nth_element(v.begin(),i,v.end());return *i;
}
inline bool finiteView(const View& v){
    if(!std::isfinite(v.focal)||v.focal<.2||v.focal>3||v.size.width<2||v.size.height<2)return false;
    for(double x:v.R.val)if(!std::isfinite(x))return false;
    return norm(Mat(v.R.t()*v.R-Matx33d::eye()))<.1&&determinant(Mat(v.R))>.9;
}
inline Pair deduplicate(Pair p){
    std::sort(p.points.begin(),p.points.end(),[](const auto& a,const auto& b){
        return a.first.x==b.first.x?a.first.y<b.first.y:a.first.x<b.first.x;});
    std::vector<std::pair<Point2f,Point2f>> pts;
    for(auto t:p.points){
        if(!std::isfinite(t.first.x)||!std::isfinite(t.first.y)||!std::isfinite(t.second.x)||!std::isfinite(t.second.y)||
           t.first.x<0||t.first.x>1||t.first.y<0||t.first.y>1||t.second.x<0||t.second.x>1||t.second.y<0||t.second.y>1)continue;
        bool duplicate=false;for(auto q:pts)if(norm(t.first-q.first)<.0025||norm(t.second-q.second)<.0025){duplicate=true;break;}
        if(!duplicate)pts.push_back(t);
    }
    p.points=std::move(pts);return p;
}
struct Relative {
    int a=-1,b=-1,support=0,held=0;
    Matx33d Q=Matx33d::eye(); // maps b's local unit rays into a's
    double error=0,priorDisagreement=0;
    std::vector<std::pair<Vec3d,Vec3d>> validation;
};
inline bool fitRelative(const View& a,const View& b,const Pair& p,double scaleA,double scaleB,Relative& out){
    if(!finiteView(a)||!finiteView(b)||p.points.size()<15)return false;
    std::vector<std::pair<Vec3d,Vec3d>> train,held;Vec3d center(0,0,0);
    for(size_t i=0;i<p.points.size();++i){
        auto u=ray(a,p.points[i].first,scaleA),v=ray(b,p.points[i].second,scaleB);
        if(i%4==1)held.push_back({u,v});else{train.push_back({u,v});center+=u;}
    }
    if(train.size()<11||held.size()<4||norm(center)<1e-6)return false;
    center/=norm(center);double spread=0;for(auto t:train)spread=std::max(spread,angle(t.first,center));
    if(spread<3.5)return false;
    Matx33d Q=Matx33d::eye();
    for(int it=0;it<5;++it){
        Matx33d c=Matx33d::zeros();
        for(auto t:train){
            double weight=it?std::min(1.,.75/std::max(1e-5,angle(t.first,Q*t.second))):1.;
            for(int r=0;r<3;++r)for(int k=0;k<3;++k)c(r,k)+=weight*t.first[r]*t.second[k];
        }
        Q=rotation(c);
    }
    int good=0;for(auto t:train)good+=angle(t.first,Q*t.second)<1.5;
    std::vector<double> errs;for(auto t:held)errs.push_back(angle(t.first,Q*t.second));
    double e=quantile(errs,.5);
    double prior=rotationDistance(a.R.t()*b.R,Q);
    if(good<.75*train.size()||e>.9||quantile(errs,.8)>1.55||prior>25.)return false;
    out={p.a,p.b,good,int(held.size()),Q,e,prior,std::move(held)};return true;
}
inline double edgeResidual(const Relative& e,const std::vector<Matx33d>& r){
    std::vector<double> errs;for(auto t:e.validation)errs.push_back(angle(r[e.a]*t.first,r[e.b]*t.second));
    return quantile(errs,.5);
}
inline double weight(const Relative& e){return std::clamp(e.support/28.,.5,3.)/(1.+e.error);}
inline double yaw(const Matx33d& r){return std::atan2(r(0,2),r(2,2))/deg;}
inline double wrap(double a){while(a>180)a-=360;while(a<=-180)a+=360;return a;}
struct Solve {
    bool accepted=false;double scale=1,before=0,after=0,worstBefore=0,worstAfter=0,prior=0,priorMax=0,score=1e9;
    int links=0,holdout=0,badLinks=0,improvedPriors=0;
    std::vector<Matx33d> poses;
    std::vector<double> edgeBefore,edgeAfter;
};
// Fit only the ten known adjacent middle-ring targets. Ring topology is a
// physical capture constraint, not an invented visual match for a missing
// ocean/sky overlap. The missing link stays unobserved in the objective.
inline Solve solve(const std::vector<View>& prior,const std::vector<View>& baseline,std::vector<Pair> pairs){
    Solve best;const int n=int(prior.size());
    if(n!=10||baseline.size()!=prior.size())return best;
    for(int i=0;i<n;++i)if(!finiteView(prior[i])||!finiteView(baseline[i])||
       std::abs(prior[i].focal/prior[0].focal-1.)>.035)return best;
    std::vector<Pair> usable;
    std::vector<Relative> original;
    for(auto p:pairs){
        if(p.a<0||p.b>=n||p.a>=p.b||!(p.b==p.a+1||(p.a==0&&p.b==n-1)))continue;
        p=deduplicate(std::move(p));Relative e;
        if(fitRelative(prior[p.a],prior[p.b],p,1.,1.,e)){usable.push_back(std::move(p));original.push_back(std::move(e));}
    }
    if(usable.size()<9)return best;
    std::vector<Matx33d> old;for(const auto& v:baseline)old.push_back(v.R);
    double oldPrior=0;for(auto& e:original){
        oldPrior+=e.priorDisagreement;
        // Compare against the actual baseline intrinsics, not the EXIF
        // prior. A successful bundle adjustment may already have corrected
        // the lens scale; evaluating it at the wrong focal would regress it.
        const auto& p=usable[best.edgeBefore.size()];
        std::vector<double> errs;
        for(size_t k=0;k<p.points.size();++k)if(k%4==1)
            errs.push_back(angle(old[e.a]*ray(baseline[e.a],p.points[k].first,1.),
                                 old[e.b]*ray(baseline[e.b],p.points[k].second,1.)));
        double error=quantile(errs,.5);best.before+=error;best.worstBefore=std::max(best.worstBefore,error);
        best.badLinks+=error>2.5;best.edgeBefore.push_back(error);
    }
    best.before/=original.size();oldPrior/=original.size();best.links=int(original.size());
    if(best.badLinks<2||best.before<1.2)return best; // already good: exact no-op
    const Solve initial=best;
    double sign=0;for(int i=0;i<n;++i)sign+=wrap(yaw(prior[(i+1)%n].R)-yaw(prior[i].R));
    sign=sign>=0?1.:-1.;
    for(int step=0;step<=38;++step){
        const double scale=.92+.01*step;
        std::vector<Relative> edges;double local=0,baseLocal=0,trialPrior=0;int hold=0,better=0;
        for(size_t k=0;k<usable.size();++k){
            auto& p=usable[k];Relative e;
            if(!fitRelative(prior[p.a],prior[p.b],p,scale,scale,e))break;
            local+=e.error;baseLocal+=original[k].error;trialPrior+=e.priorDisagreement;
            better+=e.priorDisagreement+.4<original[k].priorDisagreement;
            hold+=e.held;edges.push_back(std::move(e));
        }
        if(edges.size()!=usable.size()||local>baseLocal+.23*edges.size())continue;
        trialPrior/=edges.size();
        if(std::abs(scale-1.)>.025&&(better<5||trialPrior>oldPrior*.85))continue;
        // Propagate a real connected component, then align its gauge to the
        // recorded world chart. Require every middle image to be connected.
        std::vector<Matx33d> r(n,Matx33d::eye());std::vector<uchar> seen(n,0);
        r[0]=prior[0].R;seen[0]=1;
        for(int pass=0;pass<n;++pass)for(auto& e:edges){
            if(seen[e.a]&&!seen[e.b]){r[e.b]=r[e.a]*e.Q;seen[e.b]=1;}
            else if(seen[e.b]&&!seen[e.a]){r[e.a]=r[e.b]*e.Q.t();seen[e.a]=1;}
        }
        if(std::count(seen.begin(),seen.end(),1)!=n)continue;
        Matx33d c=Matx33d::zeros();for(int i=0;i<n;++i)c+=prior[i].R*r[i].t();
        auto gauge=rotation(c);for(auto& v:r)v=gauge*v;
        // Mild gravity/attitude regularization, without freezing independent
        // islands in incompatible coordinate systems. Neighbor consensus
        // dominates and every candidate is checked on held-out real rays.
        for(int it=0;it<12;++it){
            std::vector<Matx33d> next(n,Matx33d::zeros());std::vector<double> sw(n,0);
            for(auto& e:edges){double w=weight(e);next[e.a]+=w*r[e.b]*e.Q.t();next[e.b]+=w*r[e.a]*e.Q;sw[e.a]+=w;sw[e.b]+=w;}
            for(int i=0;i<n;++i){
                if(sw[i]<=0)continue;
                next[i]+=sw[i]*.035*prior[i].R+sw[i]*.25*r[i];
                r[i]=rotation(next[i]);
            }
        }
        double sum=0,priorError=0,priorMax=0;bool ordered=true;
        for(int i=0;i<n;++i){
            double gap=sign*wrap(yaw(r[(i+1)%n])-yaw(r[i]));sum+=gap;
            if(gap<18||gap>55)ordered=false;
            double d=rotationDistance(prior[i].R,r[i]);priorError+=d;priorMax=std::max(priorMax,d);
        }
        priorError/=n;
        if(!ordered||std::abs(sum-360.)>1.||priorError>11.||priorMax>16.)continue;
        Solve candidate=initial;candidate.scale=scale;candidate.prior=priorError;candidate.priorMax=priorMax;
        candidate.links=int(edges.size());candidate.holdout=hold;candidate.improvedPriors=better;
        candidate.after=0;candidate.worstAfter=0;bool safe=true;
        for(size_t k=0;k<edges.size();++k){
            double e=edgeResidual(edges[k],r);
            candidate.edgeAfter.push_back(e);candidate.after+=e;candidate.worstAfter=std::max(candidate.worstAfter,e);
            // Do not sacrifice already aligned pairs for an average score.
            if(initial.edgeBefore[k]<1.0&&e>std::max(.85,initial.edgeBefore[k]+.55))safe=false;
        }
        candidate.after/=edges.size();
        if(!safe||candidate.worstAfter>2.0||candidate.after>initial.before*.5||candidate.after>1.2)continue;
        candidate.score=candidate.after+.22*priorError+.25*std::abs(scale-1.);
        if(candidate.score>=best.score)continue;
        candidate.accepted=true;candidate.poses=std::move(r);best=std::move(candidate);
    }
    return best;
}
}
