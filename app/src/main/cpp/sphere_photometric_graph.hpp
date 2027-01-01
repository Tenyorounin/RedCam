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
        // Smoothly protect the clipped endpoint when darkening instead of
        // switching discontinuously between 254 and 255. A clipped pixel
        // contains no additional highlight detail to reconstruct.
        if(adjusted[c]<raw[c]&&raw[c]>220.f){
            float w=std::clamp((raw[c]-220.f)/35.f,0.f,1.f);w=w*w*(3-2*w);
            out[c]=adjusted[c]*(1-w)+raw[c]*w;continue;
        }
        if(adjusted[c]<=raw[c]||adjusted[c]<=220.f)continue;
        float knee=std::max(220.f,raw[c]),headroom=std::max(0.f,254.49f-knee),extra=adjusted[c]-knee;
        out[c]=knee+(headroom>0.f?headroom*extra/(headroom+extra):0.f);
    }
    return out;
}
// Smooth bounded residual correction on a real source image. Samples are
// matched physical features, not arbitrary adjacent world-ray colours.
struct LocalObservation {Point2f at;float logRatio;};
inline float localSample(const Mat& grid,Point2f p){
    if(grid.empty())return 1.f;
    float x=std::clamp(p.x,0.f,1.f)*(grid.cols-1),y=std::clamp(p.y,0.f,1.f)*(grid.rows-1);
    int i=std::min(int(x),grid.cols-2),j=std::min(int(y),grid.rows-2);float u=x-i,v=y-j;
    return (grid.at<float>(j,i)*(1-u)+grid.at<float>(j,i+1)*u)*(1-v)
          +(grid.at<float>(j+1,i)*(1-u)+grid.at<float>(j+1,i+1)*u)*v;
}
struct LocalFit {Mat gain;int held=0;float before=0,after=0;};
inline LocalFit fitLocal(std::vector<LocalObservation> points){
    LocalFit out;if(points.size()<15)return out;
    std::sort(points.begin(),points.end(),[](auto a,auto b){return a.at.y==b.at.y?a.at.x<b.at.x:a.at.y<b.at.y;});
    std::vector<LocalObservation> train,test;
    for(size_t i=0;i<points.size();++i)(i%3==1?test:train).push_back(points[i]);
    if(test.size()<5)return out;
    auto med=[](std::vector<float> v){if(v.empty())return 0.f;auto p=v.begin()+v.size()/2;std::nth_element(v.begin(),p,v.end());return *p;};
    Mat grid(11,11,CV_32F,Scalar(1));
    for(int y=0;y<grid.rows;++y)for(int x=0;x<grid.cols;++x){
        Point2f p(float(x)/(grid.cols-1),float(y)/(grid.rows-1));
        std::vector<float> values;float weight=0;std::vector<std::pair<float,float>> deltas;
        for(auto o:train){float dist=norm(o.at-p);if(dist>.30f)continue;float w=std::exp(-dist*dist/.018f);
            values.push_back(o.logRatio);deltas.push_back({o.logRatio,w});weight+=w;}
        if(values.size()<4||weight<.25f)continue;
        float m=med(values);std::vector<float> dev;for(float v:values)dev.push_back(std::abs(v-m));
        if(med(dev)>.14f)continue;
        float sum=0,total=0;for(auto d:deltas){float w=d.second*std::min(1.f,.08f/std::max(.001f,std::abs(d.first-m)));sum+=w*d.first;total+=w;}
        if(total>.15f)grid.at<float>(y,x)=std::exp(std::clamp(sum/total,-.32f,.32f)*std::clamp(weight/1.1f,0.f,1.f));
    }
    std::vector<float> before,after;int better=0;
    for(auto t:test){float b=std::abs(t.logRatio),a=std::abs(t.logRatio-std::log(localSample(grid,t.at)));before.push_back(b);after.push_back(a);better+=a<=b+.012f;}
    out.held=int(test.size());out.before=med(before);out.after=med(after);
    if(out.before>.035f&&out.after<out.before*.78f&&better>=.8f*test.size())out.gain=grid;
    return out;
}
struct Edge {int a,b;double delta,weight;};
inline double median(std::vector<float> v){
    if(v.empty())return 0.;
    auto m=v.begin()+v.size()/2;std::nth_element(v.begin(),m,v.end());return *m;
}
struct Result {
    std::vector<Vec3f> gain,castGain;
    std::vector<Vec3i> castRef;
    std::vector<Vec3i> links;
    std::vector<int> brightnessLinks;
    int pairs=0,independentChannelEdges=0,matchedEdges=0,matchedSamples=0,severeCastFrames=0;
    std::string diagnostics()const{
        std::ostringstream out;out<<"{\"method\":\"final_overlap_independent_channels\",\"pairs\":"<<pairs
            <<",\"severeCastFrames\":"<<severeCastFrames<<",\"independentChannelEdges\":"<<independentChannelEdges<<",\"matchedSurfaceEdges\":"<<matchedEdges<<",\"matchedSurfaceSamples\":"<<matchedSamples<<",\"frames\":[";
        for(size_t i=0;i<gain.size();++i){
            if(i)out<<",";
            out<<"{\"index\":"<<i<<",\"brightnessLinks\":"<<brightnessLinks[i]
               <<",\"channelLinksBGR\":["<<links[i][0]<<","<<links[i][1]<<","<<links[i][2]<<"],\"gainBGR\":["
               <<gain[i][0]<<","<<gain[i][1]<<","<<gain[i][2]<<"],\"castGainBGR\":["<<castGain[i][0]<<","<<castGain[i][1]<<","<<castGain[i][2]<<"],\"supported\":"<<(brightnessLinks[i]?"true":"false")<<"}";
        }
        out<<"]}";return out.str();
    }
};
// A severe chromatic imbalance should not turn neutral or already
// bright highlights green. Apply the measured extra correction only to
// the deficient channel in pixels exhibiting that actual cast.
inline Vec3f castAdjustedGain(Vec3f gain,Vec3f raw,Vec3f extra,Vec3i refs){
    auto base=gain;
    for(int c=0;c<3;++c){
        int ref=refs[c];if(ref<0||ref>2||extra[c]<=1.f||raw[ref]<25.f||raw[c]<5.f)continue;
        float ratio=raw[c]/std::max(1.f,raw[ref]);
        float t=std::clamp((.83f-ratio)/.34f,0.f,1.f);t=t*t*(3.f-2.f*t);
        float headroom=std::max(1.f,.91f*raw[ref]*base[ref]/std::max(1.f,raw[c]*base[c]));
        gain[c]*=std::min(std::pow(extra[c],t),headroom);
    }
    return gain;
}
class Graph {
    int n;
    struct Pair {std::vector<float> channel[3],matched[3],chroma[3][3];};
    int matchedSamples=0;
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
    void add(int i,int j,const Vec3f& a,const Vec3f& b,bool matched=false){
        if(i<0||j<0||i>=n||j>=n||i>=j)return;
        if(matched){
            ++matchedSamples;
            // Contrast in a weak channel relative to a strong measured
            // channel. Never use a clipped or near-black reference.
            for(int c=0;c<3;++c)for(int ref=0;ref<3;++ref)if(c!=ref&&
                a[c]>=8&&b[c]>=8&&a[c]<247&&b[c]<247&&a[ref]>=40&&b[ref]>=40&&
                a[ref]<247&&b[ref]<247&&a[c]<.85f*a[ref]&&b[c]<.85f*b[ref]){
                float d=std::log(b[c]/a[c])-std::log(b[ref]/a[ref]);
                if(std::isfinite(d)&&std::abs(d)<1.65f)pairs[i*n+j].chroma[c][ref].push_back(d);
            }
        }
        // Independently reject clipped, nearly black and extreme samples.
        // Never recover missing colour by inventing a channel.
        for(int c=0;c<3;++c){
            float x=a[c],y=b[c];
            if(!std::isfinite(x)||!std::isfinite(y)||x<14||y<14||x>247||y>247)continue;
            float d=std::log(y/x);
            if(std::abs(d)<=.85f)(matched?pairs[i*n+j].matched[c]:pairs[i*n+j].channel[c]).push_back(d);
        }
    }
    Result finish(const std::vector<Vec3f>& provisional={},const std::vector<int>& priority={})const{
        Result r;r.gain.assign(n,Vec3f(1,1,1));r.castGain.assign(n,Vec3f(1,1,1));r.castRef.assign(n,Vec3i(-1,-1,-1));r.links.assign(n,Vec3i(0,0,0));r.brightnessLinks.assign(n,0);
        r.matchedSamples=matchedSamples;if(n==0)return r;
        std::vector<Edge> all,channels[3];
        for(int i=0;i<n;++i)for(int j=i+1;j<n;++j){
            std::vector<float> common;double weights=0.;
            for(int c=0;c<3;++c){
                const auto& pair=pairs[i*n+j];const auto& actual=pair.matched[c];
                auto dispersion=[](const std::vector<float>& v){double m=median(v);std::vector<float> dev;dev.reserve(v.size());for(float x:v)dev.push_back(std::abs(x-m));return std::make_pair(m,median(dev));};
                bool proven=actual.size()>=8&&dispersion(actual).second<=.20;
                const auto& v=proven?actual:pair.channel[c];
                if(v.size()<(proven?8:30))continue;
                auto fit=dispersion(v);double m=fit.first,mad=fit.second;
                // Different objects or bad geometry give inconsistent ratios.
                if(mad>(proven?.20:.19))continue;
                double weight=proven?std::min(8.,1.5+v.size()/12.)/(1.+8.*mad):std::min(5.,v.size()/120.)/(1.+18.*mad);
                // Rely less on rays from pose-only pictures: they can
                // intersect different physical surfaces despite overlap.
                if(!proven&&priority.size()==size_t(n)&&(priority[i]<2||priority[j]<2))weight*=.28;
                if(proven)++r.matchedEdges;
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
                double g=common[i]+std::clamp(value-common[i],r.matchedEdges?-.22:-.12,r.matchedEdges?.22:.12);
                r.gain[i][c]=float(std::clamp(std::exp(g),.65,1.55));
                if(!r.brightnessLinks[i]&&provisional.size()==size_t(n))r.gain[i][c]=provisional[i][c];
            }
        }
        // A clipped-colour scene can exceed the normal colour/exposure
        // guard substantially. Keep the normal solver unchanged, then
        // extend ONLY a weak measured channel on a proven severe cast.
        // Match relative channel ratios to the less-cast source; do not
        // globally white-balance the scene or darken its reference.
        struct CastEdge {int a,b,c,ref;float raw,residual;};
        std::vector<CastEdge> cast;
        for(int i=0;i<n;++i)for(int j=i+1;j<n;++j)for(int c=0;c<3;++c)for(int ref=0;ref<3;++ref){
            const auto& v=pairs[i*n+j].chroma[c][ref];if(v.size()<15)continue;
            std::vector<float> train,test,dev;
            for(size_t k=0;k<v.size();++k)(k%3==1?test:train).push_back(v[k]);
            float m=float(median(train));for(float d:train)dev.push_back(std::abs(d-m));
            if(median(dev)>.18)continue;dev.clear();for(float d:test)dev.push_back(std::abs(d-m));
            if(test.size()<5||median(dev)>.24)continue;
            float current=std::log((r.gain[i][c]/r.gain[i][ref])/(r.gain[j][c]/r.gain[j][ref]));
            cast.push_back({i,j,c,ref,m,m-current});
        }
        std::vector<Vec3f> correction(n,Vec3f(0,0,0));std::vector<Vec3i> refId(n,Vec3i(-1,-1,-1));
        for(auto e:cast)if(std::abs(e.raw)>.55f&&std::abs(e.residual)>.30f&&e.raw*e.residual>0){
            int target=e.raw<0?e.b:e.a;float amount=.85f*std::abs(e.residual);
            if(amount>correction[target][e.c]){correction[target][e.c]=amount;refId[target][e.c]=e.ref;}
        }
        // Carry the correction into immediately adjacent same-cast frames
        // only where measured matches also support it. Stop at two hops;
        // never extend it through a different illumination boundary.
        for(int hop=0;hop<2;++hop){
            auto next=correction;auto refs=refId;
            for(auto e:cast)if(std::abs(e.raw)<.18f&&std::abs(e.residual)<.22f){
                for(int dir:{0,1}){
                    int from=dir?e.b:e.a,to=dir?e.a:e.b;
                    if(refId[from][e.c]!=e.ref||correction[from][e.c]<.22f||correction[to][e.c]>.12f)continue;
                    float amount=correction[from][e.c]+(dir?e.residual:-e.residual);
                    if(amount>.18f){next[to][e.c]=std::min(amount,correction[from][e.c]+.08f);refs[to][e.c]=e.ref;}
                }
            }
            correction.swap(next);refId.swap(refs);
        }
        for(int i=0;i<n;++i){bool changed=false;for(int c=0;c<3;++c)if(correction[i][c]>.18f){
            r.castGain[i][c]=std::min(3.2f,r.gain[i][c]*std::exp(std::min(.9f,correction[i][c])))/r.gain[i][c];
            r.castRef[i][c]=refId[i][c];changed=true;
        }if(changed)++r.severeCastFrames;}
        return r;
    }
};
}
