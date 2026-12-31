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
// Source-pixel horizon observations are independent of the fitted camera
// attitude. Reproject them with the actual calibrated focal length.
struct Horizon {int frame=-1;Point2f a,b;};
struct Closure {
    bool accepted=false;int observations=0,missingA=-1,missingB=-1,links=0;
    double stepBefore=0,stepAfter=0,levelBefore=0,levelAfter=0,meanBefore=0,meanAfter=0,worstAfter=0;
    std::vector<Matx33d> poses;
    std::vector<Horizon> horizons;
};
inline Vec3d horizonNormal(const View& v,const Horizon& h){
    auto n=ray(v,h.a,1.).cross(ray(v,h.b,1.));
    if(n[1]<0)n=-n;
    return n/std::max(1e-12,norm(n));
}
inline double horizonStep(const std::vector<Matx33d>& r,const std::vector<Vec3d>& normals,int a,int b,double meridian){
    const Vec3d d(sin(meridian),0,cos(meridian));
    const auto u=r[a]*normals[a],v=r[b]*normals[b];
    return std::abs(std::atan2(u.dot(d),u[1])-std::atan2(v.dot(d),v[1]))/deg;
}
inline Matx33d crossJacobian(const Vec3d& v){
    // d x v, with derivative taken with respect to d.
    return Matx33d(0,v[2],-v[1],-v[2],0,v[0],v[1],-v[0],0);
}
inline Matx33d expRotation(const Vec3d& v){
    Matx33d R;Rodrigues(v,R);return R;
}
// Fill the missing physical horizon constraint on a nearly closed ring.
// A featureless ocean gives gravity, not a longitude match. Only real point
// tracks constrain relative heading. Optimize the existing ring as one
// graph, with per-link held-out validation and a conservative pose bound.
inline Closure closeHorizon(const std::vector<View>& views,const std::vector<View>& prior,
                            const std::vector<Pair>& pairs,const std::vector<Horizon>& horizons){
    Closure out;const int n=int(views.size());out.observations=int(horizons.size());
    if(n!=10||prior.size()!=views.size()||horizons.size()<2)return out;
    std::vector<Matx33d> base;for(const auto& v:views){if(!finiteView(v))return out;base.push_back(v.R);}
    std::vector<Vec3d> normals(n,Vec3d(0,0,0));std::vector<uchar> seen(n,0);
    for(auto h:horizons)if(h.frame>=0&&h.frame<n){
        auto q=horizonNormal(views[h.frame],h);
        if(norm(q)>.99){normals[h.frame]=q;seen[h.frame]=1;}
    }
    struct Edge {int a,b;std::vector<std::pair<Vec3d,Vec3d>> train,test;double med=0,tail=0;};
    std::vector<Edge> edges;bool graph[10][10]={};
    auto errors=[](const Edge& e,const std::vector<Matx33d>& r){
        std::vector<double> errs;for(auto t:e.test)errs.push_back(angle(r[e.a]*t.first,r[e.b]*t.second));
        return std::make_pair(quantile(errs,.5),quantile(errs,.8));
    };
    for(auto p:pairs){
        if(p.a<0||p.b>=n||p.a>=p.b||!(p.b==p.a+1||(p.a==0&&p.b==n-1))||graph[p.a][p.b])continue;
        p=deduplicate(std::move(p));Relative e;
        // Same real-track quality test as the shared-focal solution.
        if(!fitRelative(views[p.a],views[p.b],p,1.,1.,e))continue;
        Edge edge{p.a,p.b,{},{}};
        for(size_t k=0;k<p.points.size();++k){
            auto t=p.points[k];auto a=ray(views[p.a],t.first,1.),b=ray(views[p.b],t.second,1.);
            if(k%4==1)edge.test.emplace_back(a,b);else edge.train.emplace_back(a,b);
        }
        auto e0=errors(edge,base);edge.med=e0.first;edge.tail=e0.second;
        if(edge.med>1.6||edge.tail>2.5)continue;
        graph[p.a][p.b]=graph[p.b][p.a]=true;edges.push_back(std::move(edge));
    }
    out.links=int(edges.size());if(edges.size()!=9)return out;
    int a=-1,b=-1;
    for(int i=0;i<n;++i)if(!graph[i][(i+1)%n]){if(a>=0)return out;a=i;b=(i+1)%n;}
    if(a<0||!seen[a]||!seen[b])return out;
    out.missingA=a;out.missingB=b;
    const double meridian=(yaw(base[a])+.5*wrap(yaw(base[b])-yaw(base[a])))*deg;
    auto level=[&](const std::vector<Matx33d>& r){
        double e=0;int count=0;
        for(int i=0;i<n;++i)if(seen[i]){e+=angle(r[i]*normals[i],Vec3d(0,1,0));++count;}
        return e/std::max(1,count);
    };
    out.stepBefore=out.stepAfter=horizonStep(base,normals,a,b,meridian);
    out.levelBefore=out.levelAfter=level(base);
    if(out.stepBefore<1.0)return out;
    for(auto& e:edges)out.meanBefore+=e.med;out.meanBefore/=edges.size();out.meanAfter=out.meanBefore;
    double score=1e9;
    for(double hw:{.125,.25,.5,1.,2.,4.,8.,16.}){
        auto r=base;
        // Joint robust Gauss-Newton over camera rotation increments in the
        // world frame. Normal equations are only 30x30.
        for(int it=0;it<20;++it){
            Mat A=Mat::eye(3*n,3*n,CV_64F)*.012,B=Mat::zeros(3*n,1,CV_64F);
            auto add=[&](int i,int j,const Matx33d& J,const Matx33d& K,const Vec3d& residual,double w){
                auto ji=J.t();auto jj=ji*J;auto g=ji*residual;
                for(int x=0;x<3;++x){
                    B.at<double>(3*i+x)-=w*g[x];
                    for(int y=0;y<3;++y)A.at<double>(3*i+x,3*i+y)+=w*jj(x,y);
                }
                if(j<0)return;
                auto kt=K.t(),kk=kt*K,jk=ji*K;auto v=kt*residual;
                for(int x=0;x<3;++x){
                    B.at<double>(3*j+x)-=w*v[x];
                    for(int y=0;y<3;++y){
                        A.at<double>(3*j+x,3*j+y)+=w*kk(x,y);
                        A.at<double>(3*i+x,3*j+y)+=w*jk(x,y);
                        A.at<double>(3*j+y,3*i+x)+=w*jk(x,y);
                    }
                }
            };
            for(auto& e:edges)for(auto t:e.train){
                auto u=r[e.a]*t.first,v=r[e.b]*t.second,d=u-v;
                double w=std::min(1.,.014/std::max(1e-8,norm(d)))/e.train.size();
                add(e.a,e.b,crossJacobian(u),-crossJacobian(v),d,w);
            }
            for(int i=0;i<n;++i){
                Mat rv;Rodrigues(Mat(r[i]*base[i].t()),rv);
                for(int k=0;k<3;++k)B.at<double>(3*i+k)-=.012*rv.at<double>(k);
                if(seen[i]){
                    auto u=r[i]*normals[i];
                    add(i,-1,crossJacobian(u),Matx33d::zeros(),u-Vec3d(0,1,0),hw);
                }
            }
            Mat delta;if(!cv::solve(A,B,delta,DECOMP_CHOLESKY))break;
            double maxChange=0;
            for(int i=0;i<n;++i){
                Vec3d d(delta.at<double>(3*i),delta.at<double>(3*i+1),delta.at<double>(3*i+2));
                double s=norm(d);if(s>.08)d*=.08/s;
                r[i]=expRotation(d)*r[i];maxChange=std::max(maxChange,norm(d));
            }
            if(maxChange<1e-5)break;
        }
        bool safe=true;double mean=0,worst=0;
        for(auto& e:edges){
            auto err=errors(e,r);mean+=err.first;worst=std::max(worst,err.first);
            if(err.first>std::max(.8,e.med+.4)||err.second>std::max(1.,e.tail+.55))safe=false;
        }
        mean/=edges.size();
        double step=horizonStep(r,normals,a,b,meridian),lev=level(r);
        double direction=wrap(yaw(prior[1].R)-yaw(prior[0].R))>=0?1.:-1.;
        for(int i=0;i<n;++i){
            double gap=direction*wrap(yaw(r[(i+1)%n])-yaw(r[i]));
            if(gap<18||gap>55||rotationDistance(r[i],base[i])>10.||
               rotationDistance(r[i],prior[i].R)>16.)safe=false;
            // No individual observed horizon may deteriorate substantially.
            if(seen[i]&&angle(r[i]*normals[i],Vec3d(0,1,0))>angle(base[i]*normals[i],Vec3d(0,1,0))+.2)safe=false;
        }
        if(!safe||mean>std::max(.55,out.meanBefore+.12)||worst>1.5||
           step>std::min(1.25,out.stepBefore*.45)||lev>out.levelBefore*.6)continue;
        double value=step+lev*.4+mean*.45;
        if(value>=score)continue;score=value;
        out.accepted=true;out.stepAfter=step;out.levelAfter=lev;out.meanAfter=mean;out.worstAfter=worst;
        out.poses=std::move(r);out.horizons=horizons;
    }
    return out;
}
}
