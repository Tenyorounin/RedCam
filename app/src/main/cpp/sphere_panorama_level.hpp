#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

// Operate in the already registered camera world. One common rotation
// establishes the horizon; no individual camera pose is replaced.
namespace panorama_level {
using Vec=std::array<double,3>;
inline double dot(Vec a,Vec b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
inline Vec add(Vec a,Vec b){return {a[0]+b[0],a[1]+b[1],a[2]+b[2]};}
inline Vec scale(Vec a,double s){return {a[0]*s,a[1]*s,a[2]*s};}
inline Vec cross(Vec a,Vec b){return {a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]};}
inline Vec unit(Vec a){const double n=std::sqrt(dot(a,a));return std::isfinite(n)&&n>1e-8?scale(a,1/n):Vec{0,0,0};}
inline bool valid(Vec v){return dot(v,v)>.99;}
struct Estimate {Vec gravity{0,0,0};int support=0;double rmsDegrees=0;};
inline Estimate consensus(const std::vector<Vec>& measurements) {
    // Reject inconsistent poses rather than tilting a well-registered scene
    // to accommodate one moving/stale sensor reading.
    constexpr double cutoff=.996194698; // 5 degrees
    std::vector<Vec> dirs;
    for(auto d:measurements){d=unit(d);if(valid(d))dirs.push_back(d);}
    if(dirs.size()<2)return {};
    Estimate best;
    for(auto seed:dirs){
        Vec sum{0,0,0};int count=0;
        for(auto d:dirs)if(dot(seed,d)>=cutoff){sum=add(sum,d);++count;}
        auto axis=unit(sum);
        if(!valid(axis))continue;
        sum={0,0,0};count=0;
        for(auto d:dirs)if(dot(axis,d)>=cutoff){sum=add(sum,d);++count;}
        axis=unit(sum);
        if(!valid(axis)||count<2||count*3<int(dirs.size())*2)continue;
        double square=0;int finalCount=0;
        for(auto d:dirs)if(dot(axis,d)>=cutoff){
            const double angle=std::acos(std::clamp(dot(axis,d),-1.,1.))*57.295779513;
            square+=angle*angle;++finalCount;
        }
        if(finalCount<2||finalCount*3<int(dirs.size())*2)continue;
        const double rms=std::sqrt(square/finalCount);
        if(finalCount>best.support||(finalCount==best.support&&rms<best.rmsDegrees))best={axis,finalCount,rms};
    }
    return best;
}

// For vertical panoramas the chart's equator is the vertical sweep plane,
// so true gravity must lie IN that plane, not be its normal.
inline Vec chartDown(Vec sweepNormal,Vec gravity,bool vertical){
    return vertical?unit(add(sweepNormal,scale(gravity,-dot(sweepNormal,gravity)))):unit(gravity);
}

struct Line {Vec normal;int frame;double weight;};
// Vertical 3-D lines give planes containing gravity. Intersect independent
// planes and only accept a solution corroborated across different images.
// A single sloping edge/roof/road cannot determine a new world vertical.
inline Estimate verticalLines(const std::vector<Line>& lines,Vec prior){
    constexpr double maxTilt=.965925826; // within 15 degrees of upright prior
    constexpr double inlier=.034899497; // 2 degree plane residual
    Estimate best;double bestScore=0,priorScore=0;
    auto evaluate=[&](Vec axis){
        double score=0,square=0;int count=0;
        std::vector<int> frames;
        for(const auto& l:lines){
            const double e=std::abs(dot(axis,l.normal));
            if(e>inlier)continue;
            score+=l.weight*(1.-.5*e/inlier);
            square+=e*e;++count;
            if(std::find(frames.begin(),frames.end(),l.frame)==frames.end())frames.push_back(l.frame);
        }
        return std::array<double,4>{score,double(count),double(frames.size()),count?std::sqrt(square/count)*57.295779513:0.};
    };
    prior=unit(prior);
    if(!valid(prior))return {};
    priorScore=evaluate(prior)[0];
    for(size_t i=0;i<lines.size();++i)for(size_t j=i+1;j<lines.size();++j){
        if(lines[i].frame==lines[j].frame)continue;
        auto intersection=cross(lines[i].normal,lines[j].normal);
        if(dot(intersection,intersection)<.09)continue; // near-parallel planes give unstable estimates
        auto axis=unit(intersection);
        if(dot(axis,prior)<0)axis=scale(axis,-1);
        if(dot(axis,prior)<maxTilt)continue;
        auto evidence=evaluate(axis);
        if(evidence[1]<4||evidence[2]<2||evidence[0]<=bestScore)continue;
        bestScore=evidence[0];best={axis,int(evidence[1]),evidence[3]};
    }
    // Reject weak evidence and preserve an already well-supported upright solution.
    if(bestScore<=0.)return {};
    if(bestScore<priorScore*1.15){
        const auto evidence=evaluate(prior);
        if(evidence[1]>=4&&evidence[2]>=2&&dot(best.gravity,prior)>.999390827)
            return {prior,int(evidence[1]),evidence[3]};
        return {};
    }
    return best;
}
// A distant straight horizon is a common plane through the optical center.
// Only accept long, nearly level line normals recurring across images.
// Ambiguous parallel scene edges are not a reliable horizon measurement.
inline Estimate horizonLines(const std::vector<Line>& lines,Vec prior){
    constexpr double inlier=.999390827; // 2 degrees
    constexpr double maxTilt=.990268069; // 8 degrees: conservative without gravity
    Estimate best;double bestScore=0;
    struct Candidate{Vec axis;double score;};
    std::vector<Candidate> candidates;
    for(const auto& seed:lines){
        Vec sum{0,0,0};std::vector<int> frames;std::vector<double> weights;int n=0;
        for(const auto& l:lines)if(dot(seed.normal,l.normal)>=inlier){
            ++n;sum=add(sum,scale(l.normal,l.weight));
            auto it=std::find(frames.begin(),frames.end(),l.frame);
            if(it==frames.end()){frames.push_back(l.frame);weights.push_back(l.weight);}
            else{auto index=static_cast<size_t>(it-frames.begin());weights[index]=std::max(weights[index],l.weight);}
        }
        if(frames.size()<2)continue;
        auto axis=unit(sum);if(dot(axis,prior)<maxTilt)continue;
        double score=0;for(double w:weights)score+=w;
        candidates.push_back({axis,score});
        if(score>bestScore){bestScore=score;best={axis,n,0};}
    }
    if(best.support==0)return best;
    for(const auto& c:candidates)
        if(c.score>=bestScore*.8&&dot(c.axis,best.gravity)<inlier)return {};
    double square=0;int count=0;
    for(const auto& l:lines)if(dot(best.gravity,l.normal)>=inlier){
        const double e=std::acos(std::clamp(dot(best.gravity,l.normal),-1.,1.))*57.295779513;
        square+=e*e;++count;
    }
    best.rmsDegrees=count?std::sqrt(square/count):0.;
    return best;
}

}
