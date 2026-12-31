// Joint camera solve for a nearly complete visual graph. A blank nadir or
// sky cannot create descriptor correspondences. Keep its measured attitude,
// not a fictitious match, while solving the supported cameras together.
#pragma once
#include "sphere_ring_calibration.hpp"
namespace sphere_capture {
using namespace cv;
using namespace sphere_ring;
struct Solution{
    bool accepted=false;double scale=1,before=0,after=0,worst=0,coverageBefore=0,coverageAfter=0;
    int links=0,holdout=0,core=0,visual=0,poseOnly=0;
    std::vector<View> views;
    std::vector<uchar> supported;
};
struct Edge{
    int a,b;
    std::vector<std::pair<Vec3d,Vec3d>> train,test;
    double weight=1,local=0,prior=0;
};
inline std::pair<double,double> residual(const Edge& e,const std::vector<Matx33d>& R){
    std::vector<double> errors;for(auto t:e.test)errors.push_back(angle(R[e.a]*t.first,R[e.b]*t.second));
    return {quantile(errors,.5),quantile(errors,.8)};
}
inline std::vector<Edge> edgesAt(const std::vector<View>& prior,const std::vector<Pair>& pairs,double scale){
    std::vector<Edge> edges;
    for(const auto& p:pairs){
        Relative e;if(!fitRelative(prior[p.a],prior[p.b],p,scale,scale,e)||e.priorDisagreement>19.)continue;
        Edge edge{p.a,p.b,{},{}};
        edge.weight=std::clamp(p.points.size()/50.,.5,2.)/(1.+e.error);
        edge.local=e.error;edge.prior=e.priorDisagreement;
        for(size_t k=0;k<p.points.size();++k){
            auto t=p.points[k];auto a=ray(prior[p.a],t.first,scale),b=ray(prior[p.b],t.second,scale);
            (k%4==1?edge.test:edge.train).emplace_back(a,b);
        }
        edges.push_back(std::move(edge));
    }
    return edges;
}
inline double coverage(const std::vector<View>& views){
    constexpr int w=360,h=180;int covered=0;
    for(int y=0;y<h;++y){
        double p=(y+.5)*CV_PI/h,sp=sin(p),cp=-cos(p);
        for(int x=0;x<w;++x){
            double a=(x+.5)*2.*CV_PI/w-CV_PI;
            Vec3d q(sin(a)*sp,cp,cos(a)*sp);
            for(auto& v:views){
                auto r=v.R.t()*q;if(r[2]<=1e-8)continue;
                double f=v.focal*std::max(v.size.width,v.size.height);
                double u=r[0]/r[2]*f+v.cx*v.size.width,t=r[1]/r[2]*f+v.cy*v.size.height;
                if(u>=0&&t>=0&&u<=v.size.width-1&&t<=v.size.height-1){++covered;break;}
            }
        }
    }
    return double(covered)/(w*h);
}
inline int largestCore(int n,const std::vector<Edge>& edges){
    std::vector<int> parent(n);for(int i=0;i<n;++i)parent[i]=i;
    auto root=[&](int i){while(parent[i]!=i)i=parent[i];return i;};
    for(auto& e:edges)parent[root(e.a)]=root(e.b);
    std::vector<int> counts(n);for(int i=0;i<n;++i)++counts[root(i)];
    return *std::max_element(counts.begin(),counts.end());
}
inline std::vector<Matx33d> optimize(const std::vector<View>& prior,const std::vector<Edge>& edges){
    const int n=int(prior.size());std::vector<Matx33d> base,R;
    for(auto& v:prior)base.push_back(v.R);R=base;
    // Robust, small normal equations. The physical phone attitude is the
    // gauge and weak prior; real ray matches dominate on supported cameras.
    constexpr double reg=.025;
    for(int it=0;it<25;++it){
        Mat A=Mat::eye(3*n,3*n,CV_64F)*reg,B=Mat::zeros(3*n,1,CV_64F);
        for(int i=0;i<n;++i){
            Mat d;Rodrigues(Mat(R[i]*base[i].t()),d);
            for(int k=0;k<3;++k)B.at<double>(3*i+k)-=reg*d.at<double>(k);
        }
        for(auto& e:edges)for(auto pair:e.train){
            auto u=R[e.a]*pair.first,v=R[e.b]*pair.second,d=u-v;
            double w=e.weight*std::min(1.,.022/std::max(1e-8,norm(d)))/e.train.size();
            auto J=crossJacobian(u),K=-crossJacobian(v);
            auto jj=J.t()*J,kk=K.t()*K,jk=J.t()*K;
            auto j=J.t()*d,k=K.t()*d;
            for(int x=0;x<3;++x){
                B.at<double>(3*e.a+x)-=w*j[x];B.at<double>(3*e.b+x)-=w*k[x];
                for(int y=0;y<3;++y){
                    A.at<double>(3*e.a+x,3*e.a+y)+=w*jj(x,y);
                    A.at<double>(3*e.b+x,3*e.b+y)+=w*kk(x,y);
                    A.at<double>(3*e.a+x,3*e.b+y)+=w*jk(x,y);
                    A.at<double>(3*e.b+y,3*e.a+x)+=w*jk(x,y);
                }
            }
        }
        Mat delta;if(!cv::solve(A,B,delta,DECOMP_CHOLESKY))return {};
        double change=0;
        for(int i=0;i<n;++i){
            Vec3d d(delta.at<double>(3*i),delta.at<double>(3*i+1),delta.at<double>(3*i+2));
            double s=norm(d);if(s>.07)d*=.07/s;
            R[i]=expRotation(d)*R[i];change=std::max(change,norm(d));
        }
        if(change<1e-5)break;
    }
    return R;
}
inline Solution solveGraph(const std::vector<View>& prior,const std::vector<Pair>& input){
    Solution out;const int n=int(prior.size());
    if(n!=28)return out;
    for(auto& v:prior)if(!finiteView(v)||std::abs(v.focal/prior[0].focal-1.)>.035)return out;
    // Eliminate near-floor/parallax evidence from the camera rotation
    // objective only. The original tracks stay available to the existing
    // shared plane, local mesh and compositing tools. Holdout is fixed across
    // focal candidates (do not cherry-pick a different test set per scale).
    std::vector<Pair> pairs;
    for(auto p:input){
        if(p.a<0||p.b>=n||p.a>=p.b)continue;
        p=deduplicate(std::move(p));Pair far{p.a,p.b,{}};
        for(auto t:p.points){
            auto u=prior[p.a].R*ray(prior[p.a],t.first,1.15),v=prior[p.b].R*ray(prior[p.b],t.second,1.15);
            if(u[1]<.55&&v[1]<.55&&angle(u,v)<20.)far.points.push_back(t);
        }
        if(far.points.size()>=15)pairs.push_back(std::move(far));
    }
    if(pairs.size()<18)return out;
    struct Trial{double scale,score,meanPrior;std::vector<Edge> edges;};
    std::vector<Trial> trials;
    int maxLinks=0;double nominalPrior=0;int nominalLinks=0;
    for(int step=0;step<=20;++step){
        double scale=.92+.02*step;
        auto edges=edgesAt(prior,pairs,scale);
        if(edges.size()<18)continue;
        double local=0,attitude=0;
        for(auto& e:edges){local+=e.local;attitude+=e.prior;}
        local/=edges.size();attitude/=edges.size();
        if(step==4){nominalPrior=attitude;nominalLinks=int(edges.size());}
        maxLinks=std::max(maxLinks,int(edges.size()));
        trials.push_back({scale,attitude+4.*local,attitude,std::move(edges)});
    }
    if(trials.empty())return out;
    for(auto& t:trials)t.score+=.45*(maxLinks-t.edges.size());
    std::sort(trials.begin(),trials.end(),[](const Trial& a,const Trial& b){return a.score<b.score;});
    std::vector<Matx33d> base;for(auto& v:prior)base.push_back(v.R);
    out.coverageBefore=coverage(prior);double best=1e9;
    for(size_t index=0;index<std::min<size_t>(6,trials.size());++index){
        auto& t=trials[index];auto& es=t.edges;
        if(es.size()<.85*maxLinks||largestCore(n,es)<18)continue;
        if(std::abs(t.scale-1.)>.06&&(nominalLinks<18||t.meanPrior>nominalPrior*.83))continue;
        auto r=optimize(prior,es);if(r.size()!=prior.size())continue;
        Solution cand;cand.scale=t.scale;cand.links=int(es.size());cand.core=largestCore(n,es);
        cand.supported.assign(n,0);bool safe=true;double tail=0;
        for(auto& e:es){
            auto a=residual(e,base),b=residual(e,r);
            cand.before+=a.first;cand.after+=b.first;cand.worst=std::max(cand.worst,b.first);tail=std::max(tail,b.second);
            cand.holdout+=int(e.test.size());
            if(b.first>std::max(.8,a.first+.30)||b.second>std::max(1.2,a.second+.45))safe=false;
            if(b.first<1.5&&b.second<2.4)cand.supported[e.a]=cand.supported[e.b]=1;
        }
        cand.before/=es.size();cand.after/=es.size();
        cand.visual=int(std::count(cand.supported.begin(),cand.supported.end(),uchar(1)));cand.poseOnly=n-cand.visual;
        int middle=0;for(int i=9;i<=18;++i)middle+=cand.supported[i]!=0;
        if(!safe||cand.visual<20||middle<8||cand.holdout<65||cand.after>.85||
           cand.worst>1.9||tail>2.6||cand.after>cand.before*.70)continue;
        cand.views=prior;
        for(int i=0;i<n;++i){
            if(rotationDistance(base[i],r[i])>15.)safe=false;
            cand.views[i].R=cand.supported[i]?r[i]:base[i];
            cand.views[i].focal=prior[i].focal*t.scale;
        }
        // Keep known order around the ring; never exchange neighboring
        // frames or create an arbitrary rotation at an unsupported pole.
        double sign=wrap(yaw(base[10])-yaw(base[9]))>=0?1.:-1.;
        for(int i=9;i<=18;++i){
            int j=i==18?9:i+1;
            double gap=sign*wrap(yaw(cand.views[j].R)-yaw(cand.views[i].R));
            if(gap<14||gap>60)safe=false;
        }
        if(!safe)continue;
        cand.coverageBefore=out.coverageBefore;cand.coverageAfter=coverage(cand.views);
        if(cand.coverageAfter<.995||cand.coverageAfter+.004<cand.coverageBefore)continue;
        double score=cand.after+.06*t.score+60.*(1.-cand.coverageAfter);
        if(score>=best)continue;
        best=score;cand.accepted=true;out=std::move(cand);
    }
    return out;
}
}
