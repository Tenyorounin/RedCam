// Robust overlap-only colour estimation. Each channel is a separate
// observation: clipping or darkness in blue does not invalidate green.
#pragma once
#include <opencv2/core.hpp>
#include <algorithm>
#include <cmath>
#include <sstream>
#include <vector>
namespace sphere_color {
using namespace cv;
// In a clipped coloured light, the remaining measured channels may
// still contain useful detail. A clipped red must not block green gain.
// Only the already clipped channel is fixed; other channels retain a
// smooth highlight shoulder. Unclipped pixels use the established renderer.
inline Vec3f clippedCorrection(const Vec3f& raw,const Vec3f& adjusted){
    Vec3f out=adjusted;
    for(int c=0;c<3;++c){
        if(raw[c]>=254.5f){out[c]=raw[c];continue;}
        if(adjusted[c]<=raw[c]||adjusted[c]<=220.f)continue;
        float knee=std::max(220.f,raw[c]),headroom=std::max(0.f,254.49f-knee),extra=adjusted[c]-knee;
        out[c]=knee+(headroom>0.f?headroom*extra/(headroom+extra):0.f);
    }
    return out;
}
struct Edge {int a,b;double delta,weight;};
inline double median(std::vector<float> v){
    if(v.empty())return 0.;
    auto m=v.begin()+v.size()/2;std::nth_element(v.begin(),m,v.end());return *m;
}
struct Result {
    std::vector<Vec3f> gain;
    std::vector<Vec3i> links;
    std::vector<int> brightnessLinks;
    int pairs=0,independentChannelEdges=0;
    std::string diagnostics()const{
        std::ostringstream out;out<<"{\"method\":\"final_overlap_independent_channels\",\"pairs\":"<<pairs
            <<",\"independentChannelEdges\":"<<independentChannelEdges<<",\"frames\":[";
        for(size_t i=0;i<gain.size();++i){
            if(i)out<<",";
            out<<"{\"index\":"<<i<<",\"brightnessLinks\":"<<brightnessLinks[i]
               <<",\"channelLinksBGR\":["<<links[i][0]<<","<<links[i][1]<<","<<links[i][2]<<"],\"gainBGR\":["
               <<gain[i][0]<<","<<gain[i][1]<<","<<gain[i][2]<<"],\"supported\":"<<(brightnessLinks[i]?"true":"false")<<"}";
        }
        out<<"]}";return out.str();
    }
};
class Graph {
    int n;
    struct Pair {std::vector<float> channel[3];};
    std::vector<Pair> pairs;
    static std::vector<double> solve(int n,const std::vector<Edge>& edges,const std::vector<double>& prior,double regularization){
        auto logs=prior;
        for(int iteration=0;iteration<4;++iteration){
            Mat A=Mat::eye(n,n,CV_64F)*regularization,B(n,1,CV_64F);
            for(int i=0;i<n;++i)B.at<double>(i)=regularization*prior[i];
            for(auto e:edges){
                double residual=std::abs(logs[e.a]-logs[e.b]-e.delta);
                double w=e.weight*(iteration?std::min(1.,.12/std::max(1e-6,residual)):1.);
                A.at<double>(e.a,e.a)+=w;A.at<double>(e.b,e.b)+=w;A.at<double>(e.a,e.b)-=w;A.at<double>(e.b,e.a)-=w;
                B.at<double>(e.a)+=w*e.delta;B.at<double>(e.b)-=w*e.delta;
            }
            Mat sol;if(cv::solve(A,B,sol,DECOMP_CHOLESKY))for(int i=0;i<n;++i)logs[i]=sol.at<double>(i);
        }
        return logs;
    }
public:
    explicit Graph(int count):n(count),pairs(size_t(count)*count){}
    void add(int i,int j,const Vec3f& a,const Vec3f& b){
        if(i<0||j<0||i>=n||j>=n||i>=j)return;
        // Independently reject clipped, nearly black and extreme samples.
        // Never recover missing colour by inventing a channel.
        for(int c=0;c<3;++c){
            float x=a[c],y=b[c];
            if(!std::isfinite(x)||!std::isfinite(y)||x<14||y<14||x>247||y>247)continue;
            float d=std::log(y/x);
            if(std::abs(d)<=.85f)pairs[i*n+j].channel[c].push_back(d);
        }
    }
    Result finish(const std::vector<Vec3f>& provisional={})const{
        Result r;r.gain.assign(n,Vec3f(1,1,1));r.links.assign(n,Vec3i(0,0,0));r.brightnessLinks.assign(n,0);
        if(n==0)return r;
        std::vector<Edge> all,channels[3];
        for(int i=0;i<n;++i)for(int j=i+1;j<n;++j){
            std::vector<float> common;double weights=0.;
            for(int c=0;c<3;++c){
                const auto& v=pairs[i*n+j].channel[c];if(v.size()<30)continue;
                double m=median(v);std::vector<float> dev;dev.reserve(v.size());for(float x:v)dev.push_back(std::abs(x-m));
                double mad=median(dev);
                // Different objects or bad geometry give inconsistent ratios.
                if(mad>.19)continue;
                double weight=std::min(5.,v.size()/120.)/(1.+18.*mad);
                channels[c].push_back({i,j,m,weight});++r.links[i][c];++r.links[j][c];++r.independentChannelEdges;
                common.push_back(float(m));weights+=weight;
            }
            if(!common.empty()){
                // Median across usable channels, not grey-world normalization.
                // One well-observed channel can constrain shared exposure.
                double m=median(common);
                if(common.size()==2)m=(common[0]+common[1])*.5;
                all.push_back({i,j,m,std::min(5.,weights/common.size())});
                ++r.brightnessLinks[i];++r.brightnessLinks[j];++r.pairs;
            }
        }
        std::vector<double> prior(n,0.);
        if(provisional.size()==size_t(n))for(int i=0;i<n;++i)
            for(int c=0;c<3;++c)prior[i]+=std::log(std::clamp(double(provisional[i][c]),.65,1.55))/3.;
        auto common=solve(n,all,prior,.12);
        for(int c=0;c<3;++c){
            auto channel=solve(n,channels[c],common,.28);
            for(int i=0;i<n;++i){
                // An unobserved channel inherits exposure, not a white balance
                // guessed from a clipped or dark pixel. Keep the authentic cast.
                double value=r.links[i][c]?channel[i]:common[i];
                double g=common[i]+std::clamp(value-common[i],-.12,.12);
                r.gain[i][c]=float(std::clamp(std::exp(g),.65,1.55));
                if(!r.brightnessLinks[i]&&provisional.size()==size_t(n))r.gain[i][c]=provisional[i][c];
            }
        }
        return r;
    }
};
}
