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

// World-space camera axes (each column of a solved camera-to-world matrix).
struct PoseAxes {Vec right,down,forward;};

// A panoramic sweep can be pitched UP while the phone rotates about true
// vertical. Fitting the plane through optical centres incorrectly treats
// that small circle as the equator. Rotation axes and image-right axes
// provide independent evidence about vertical without that assumption.
inline Estimate sweepGravity(const std::vector<PoseAxes>& poses,Vec prior){
    prior=unit(prior);if(!valid(prior))return {};
    constexpr double minBaseline=.20; // sin(11.5 degrees)
    constexpr double maxTilt=.707106781; // sign/rough upright bound, 45 degrees
    std::vector<Vec> yaw,rights;
    auto addAxis=[&](std::vector<Vec>& out,Vec v){
        if(dot(v,v)<minBaseline*minBaseline)return;
        v=unit(v);if(dot(v,prior)<0)v=scale(v,-1);
        if(dot(v,prior)>=maxTilt)out.push_back(v);
    };
    for(size_t i=0;i<poses.size();++i)for(size_t j=i+1;j<poses.size();++j){
        auto a=poses[i],b=poses[j];
        if(dot(a.forward,b.forward)>.9781476)continue; // less than 12 degrees
        addAxis(rights,cross(a.right,b.right));
        // sum of cross products of corresponding orthonormal axes
        // is twice sin(relative angle) times its rotation axis.
        addAxis(yaw,scale(add(add(cross(a.right,b.right),cross(a.down,b.down)),
                                  cross(a.forward,b.forward)),.5));
    }
    auto ry=consensus(yaw),rr=consensus(rights);
    // Two images only yield one rotation. Accept a mutually corroborated
    // result, not a single unconstrained axis.
    if(poses.size()==2&&yaw.size()==1&&rights.size()==1&&dot(yaw[0],rights[0])>.99756405)
        return {unit(add(yaw[0],rights[0])),2,0};
    if(ry.support>=2&&rr.support>=2&&dot(ry.gravity,rr.gravity)>.996194698)
        return {unit(add(scale(ry.gravity,2.),rr.gravity)),ry.support+rr.support,
                std::max(ry.rmsDegrees,rr.rmsDegrees)};
    // Consistent rotations recover gravity even with constant nonzero roll.
    // Alternatively, consistent image-right planes recover gravity even
    // where the photographer changes pitch between views.
    if(ry.support>=3&&ry.rmsDegrees<2.)return ry;
    if(rr.support>=3&&rr.rmsDegrees<2.)return rr;
    return {};
}

struct SceneEstimate {
    Estimate level;
    double score=0,priorScore=0,coverage=0,spread=0;
    int frames=0;
};

// Robust vertical-vanishing-point fit for imported images. Every normal is
// the plane through the optical centre and a detected image line. A real
// vertical line's plane contains the same world gravity direction regardless
// of pitch, yaw, focal length, or distance. Competing facade/bridge diagonals
// do not get to set the global level merely because one photo has more lines.
inline SceneEstimate sceneVerticals(std::vector<Line> lines,Vec prior){
    prior=unit(prior);if(!valid(prior)||lines.size()<4)return {};
    constexpr double inlier=.034899497; // sin(2 degrees)
    constexpr double maxTilt=.573576436; // 55 degrees from approximate upright
    std::vector<int> frames;
    std::vector<double> totals;
    for(auto& l:lines){
        l.normal=unit(l.normal);
        if(!valid(l.normal)||!std::isfinite(l.weight)||l.weight<=0){l.weight=0;continue;}
        auto at=std::find(frames.begin(),frames.end(),l.frame);
        if(at==frames.end()){frames.push_back(l.frame);totals.push_back(l.weight);}
        else totals[size_t(at-frames.begin())]+=l.weight;
    }
    if(frames.size()<2)return {};
    for(auto& l:lines)if(l.weight>0){
        const auto at=std::find(frames.begin(),frames.end(),l.frame);
        // Cap each view's total influence. Retain length weighting within it.
        l.weight/=std::max(.25,totals[size_t(at-frames.begin())]);
    }
    struct Evidence{double score=0,total=0,square=0,inlierWeight=0,spread=0;int count=0,frames=0;};
    auto evaluate=[&](Vec axis,bool detailed){
        Evidence e;std::vector<double> perFrame(frames.size(),0.);
        std::vector<Vec> normals;
        for(const auto& l:lines){
            if(l.weight<=0)continue;
            e.total+=l.weight;
            const double residual=std::abs(dot(axis,l.normal));
            if(residual>inlier)continue;
            // Redescending kernel prioritizes actual common-plane agreement.
            const double w=l.weight*(1.-.5*residual/inlier);
            e.score+=w;e.square+=l.weight*residual*residual;e.inlierWeight+=l.weight;++e.count;
            const auto at=std::find(frames.begin(),frames.end(),l.frame);
            perFrame[size_t(at-frames.begin())]+=w;
            if(detailed)normals.push_back(l.normal);
        }
        for(double w:perFrame)if(w>=.08)++e.frames;
        if(detailed)for(size_t i=0;i<normals.size();++i)for(size_t j=i+1;j<normals.size();++j)
            e.spread=std::max(e.spread,1.-std::pow(dot(normals[i],normals[j]),2));
        return e;
    };
    Vec best=prior;
    const auto priorEvidence=evaluate(prior,true);
    Evidence bestE;
    auto consider=[&](Vec axis){
        if(dot(axis,prior)<0)axis=scale(axis,-1);
        if(dot(axis,prior)<maxTilt)return;
        auto e=evaluate(axis,false);
        if(e.count>=4&&e.frames>=2&&e.score>bestE.score){best=axis;bestE=e;}
    };
    consider(prior);
    for(size_t i=0;i<lines.size();++i)for(size_t j=i+1;j<lines.size();++j){
        if(lines[i].weight<=0||lines[j].weight<=0||lines[i].frame==lines[j].frame)continue;
        Vec n=cross(lines[i].normal,lines[j].normal);
        if(dot(n,n)<.04322727)continue; // independent planes separated by 12 degrees
        consider(unit(n));
    }
    if(bestE.count<4)return {};
    // Weighted tangent-plane least squares. Refine the RANSAC intersection
    // rather than accepting a noisy pair of detected edges as exact.
    for(int iter=0;iter<5;++iter){
        Vec u=unit(cross(best,std::abs(best[0])<.8?Vec{1,0,0}:Vec{0,0,1}));
        Vec v=cross(best,u);
        double aa=0,ab=0,bb=0,ac=0,bc=0;
        for(const auto& l:lines){
            if(l.weight<=0)continue;
            const double r=dot(best,l.normal);
            if(std::abs(r)>inlier)continue;
            const double w=l.weight*(1.-.5*std::abs(r)/inlier);
            const double x=dot(u,l.normal),y=dot(v,l.normal);
            aa+=w*x*x;ab+=w*x*y;bb+=w*y*y;ac+=w*x*r;bc+=w*y*r;
        }
        const double det=aa*bb-ab*ab;if(det<1e-8)break;
        const double dx=(-bb*ac+ab*bc)/det,dy=(ab*ac-aa*bc)/det;
        auto candidate=unit(add(add(best,scale(u,dx)),scale(v,dy)));
        if(dot(candidate,prior)<maxTilt)break;
        auto e=evaluate(candidate,false);
        if(e.count<4||e.frames<2||e.score<bestE.score*.97)break;
        best=candidate;bestE=e;
        if(dx*dx+dy*dy<1e-10)break;
    }
    auto e=evaluate(best,true);
    // Independent geometry must span enough azimuth to constrain pitch as
    // well as roll. Require meaningful support across multiple photos;
    // reject ambiguous, parallel facade fragments.
    if(e.count<4||e.frames<2||e.spread<.04322727||e.inlierWeight<.22||e.inlierWeight<.22*e.total)return {};
    if(e.score<priorEvidence.score*1.12&&dot(best,prior)<.998629535)return {};
    // If several very different axes explain nearly the same amount of
    // evidence, do not arbitrarily select one. Scene verticals in a real
    // panorama converge to one antipodal direction.
    for(size_t i=0;i<lines.size();++i)for(size_t j=i+1;j<lines.size();++j){
        if(lines[i].weight<=0||lines[j].weight<=0||lines[i].frame==lines[j].frame)continue;
        auto n=cross(lines[i].normal,lines[j].normal);
        if(dot(n,n)<.04322727)continue;
        auto g=unit(n);if(dot(g,prior)<0)g=scale(g,-1);
        if(dot(g,prior)<maxTilt||dot(g,best)>.984807753)continue;
        auto alt=evaluate(g,false);
        if(alt.frames>=2&&alt.count>=4&&alt.score>=e.score*.94)return {};
    }
    SceneEstimate out;
    out.level={best,e.count,std::sqrt(e.square/std::max(1e-9,e.inlierWeight))*57.295779513};
    out.score=e.score;out.priorScore=priorEvidence.score;out.coverage=e.inlierWeight/std::max(1e-9,e.total);
    out.frames=e.frames;out.spread=e.spread;
    return out;
}

}
