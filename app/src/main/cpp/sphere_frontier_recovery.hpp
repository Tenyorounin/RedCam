// Grow solved cameras by checking every plausible overlap against registered
// anchors; a good local match need not pretend to be a pure camera rotation.
#pragma once
#include "sphere_frontier_policy.hpp"
#include "sphere_regional_fit.hpp"
#include <opencv2/features2d.hpp>
namespace sphere_partial {
struct FrontierTracks {std::vector<SourcePair> global,local;};
inline double frontierScore(int i,int j,const std::vector<match_recovery::Frame>& frames,
        const Mat& expected,const std::vector<SourcePair>& original){
    if(frames[i].gray.empty()||frames[j].gray.empty())return 0.;
    double overlap=std::max(predictedOverlap(frames[i],frames[j]),predictedOverlap(frames[j],frames[i]));
    bool hinted=!expected.empty()&&(expected.at<uchar>(i,j)||expected.at<uchar>(j,i));
    bool tracked=std::any_of(original.begin(),original.end(),[&](const auto& e){return (e.a==i&&e.b==j)||(e.a==j&&e.b==i);});
    return (tracked||overlap>=.075||(hinted&&overlap>=.035))?std::max(.01,overlap)+(hinted?.025:0.):0.;
}
inline SourcePair frontierSource(int a,int b,const std::vector<match_recovery::Candidate>& tracks,
        const match_recovery::Edge& edge,const std::vector<Mat>& thumbs){
    SourcePair p{std::min(a,b),std::max(a,b),{}};
    for(size_t k=0;k<tracks.size();++k)if(edge.inliers[k]){
        Point2f x(tracks[k].p.x/(thumbs[a].cols-1),tracks[k].p.y/(thumbs[a].rows-1));
        Point2f y(tracks[k].q.x/(thumbs[b].cols-1),tracks[k].q.y/(thumbs[b].rows-1));
        p.points.emplace_back(a<b?x:y,a<b?y:x);
    }
    return p;
}
// Independent scale/rotation-tolerant descriptor pass. Unlike optical
// flow it does not depend on a good initial pixel displacement. Registered
// pose bounds the search; reciprocal distinctiveness and local geometry
// decide whether to retain a match.
inline std::vector<match_recovery::Candidate> descriptorTracks(const match_recovery::Frame& a,
        const match_recovery::Frame& b,bool rectify){
    auto h=b.K*b.R.t()*a.R*a.K.inv();Mat other,mask;
    if(!rectify)other=b.gray;
    if(rectify){
        warpPerspective(b.gray,other,Mat(h),a.gray.size(),INTER_LINEAR|WARP_INVERSE_MAP);
        Mat white(b.gray.size(),CV_8U,Scalar(255));warpPerspective(white,mask,Mat(h),a.gray.size(),INTER_NEAREST|WARP_INVERSE_MAP);
        erode(mask,mask,getStructuringElement(MORPH_RECT,Size(15,15)));
        if(countNonZero(mask)<900)return {};
    }
    auto detector=SIFT::create(1800,3,.012,12.,1.4);
    std::vector<KeyPoint> ka,kb;Mat da,db;
    detector->detectAndCompute(a.gray,Mat(),ka,da);
    detector->detectAndCompute(other,mask,kb,db);
    if(da.rows<2||db.rows<2)return {};
    // RootSIFT reduces sensitivity to illumination/contrast changes.
    for(auto* d:{&da,&db})for(int i=0;i<d->rows;++i){
        float* p=d->ptr<float>(i);float total=0;for(int k=0;k<d->cols;++k)total+=std::abs(p[k]);
        if(total>0)for(int k=0;k<d->cols;++k)p[k]=std::sqrt(std::max(0.f,p[k]/total));
    }
    BFMatcher matcher(NORM_L2);std::vector<std::vector<DMatch>> ab,ba;matcher.knnMatch(da,db,ab,2);matcher.knnMatch(db,da,ba,2);
    std::vector<match_recovery::Candidate> out;
    for(int i=0;i<int(ab.size());++i){
        if(ab[i].size()<2||ab[i][0].distance>=.78f*ab[i][1].distance)continue;
        int j=ab[i][0].trainIdx;
        if(j<0||j>=int(ba.size())||ba[j].size()<2||ba[j][0].trainIdx!=i||ba[j][0].distance>=.78f*ba[j][1].distance)continue;
        Point2f p=ka[i].pt,q=kb[j].pt,expected;
        if(rectify){
            if(norm(q-p)>.34*std::max(a.gray.cols,a.gray.rows)||!match_recovery::project(h,q,q))continue;
        }else if(!match_recovery::project(h,p,expected)||norm(expected-q)>.34*std::max(b.gray.cols,b.gray.rows))continue;
        if(q.x<3||q.y<3||q.x>b.gray.cols-4||q.y>b.gray.rows-4)continue;
        auto u=a.full(p),v=b.full(q);
        bool unique=true;for(auto t:out)if(norm(t.p-u)<5||norm(t.q-v)<5){unique=false;break;}
        if(unique)out.push_back({u,v,.85f});
    }
    return out;
}
inline std::vector<SourcePair> piecewiseTracks(int a,int b,const std::vector<match_recovery::Candidate>& tracks,
        const match_recovery::Frame& fa,const match_recovery::Frame& fb,const std::vector<Mat>& thumbs,int& models){
    auto h=fb.K*fb.R.t()*fa.R*fa.K.inv();
    std::vector<sphere_region::Observation> observations;std::vector<int> indices;
    for(int k=0;k<int(tracks.size());++k){
        auto v=tracks[k];Point2f p((v.p.x+.5f)*fa.gray.cols/fa.original.width-.5f,(v.p.y+.5f)*fa.gray.rows/fa.original.height-.5f),q;
        if(!match_recovery::project(h,p,q))continue;
        q=fb.full(q);q.x/=fb.original.width-1;q.y/=fb.original.height-1;
        Point2f actual(v.q.x/(fb.original.width-1),v.q.y/(fb.original.height-1));
        observations.push_back({q,actual,q});indices.push_back(k);
    }
    auto regions=sphere_region::groups(observations,false);models=int(regions.size());
    if(regions.empty())return {};
    // Only validated local model inliers; do not distribute them into the
    // global rotation solver. They are evidence of a surface, not pose.
    match_recovery::Edge local;local.inliers.assign(tracks.size(),0);
    for(auto& r:regions)for(int k=0;k<int(observations.size());++k){
        Point2f q;if(r.map(observations[k].at,q)&&norm(q-observations[k].actual)<.013) local.inliers[indices[k]]=1;
    }
    auto edge=frontierSource(a,b,tracks,local,thumbs);
    return edge.points.size()>=7?std::vector<SourcePair>{std::move(edge)}:std::vector<SourcePair>{};
}
inline FrontierTracks frontierPair(int a,int b,const std::vector<Mat>& thumbs,
        const std::vector<match_recovery::Frame>& frames,UnifiedStats& stats){
    FrontierTracks out;auto fa=frames[a],fb=frames[b];
    auto tracks=match_recovery::track(fa,fb);
    mergeDistinct(tracks,match_recovery::naturalTracks(fa,fb),false);
    int initial=int(tracks.size()),normalized=0,descriptors=0,models=0;
    auto record=[&](){std::ostringstream d;d<<"{\"anchor\":"<<a<<",\"candidate\":"<<b<<",\"initialTracks\":"<<initial<<",\"normalizedTracks\":"<<normalized<<",\"descriptorTracks\":"<<descriptors<<",\"globalInliers\":"<<(out.global.empty()?0:out.global[0].points.size())<<",\"regionalModels\":"<<models<<",\"regionalInliers\":"<<(out.local.empty()?0:out.local[0].points.size())<<"}";stats.frontierPairReports.push_back(d.str());};
    match_recovery::Edge ordinary;
    if(match_recovery::fit(tracks,fa,fb,ordinary)){
        out.global.push_back(frontierSource(a,b,tracks,ordinary,thumbs));
        if(out.global.back().points.size()>=40){record();return out;}
    }
    // Saturated red/blue may hide detail in standard grayscale. Select the
    // same usable channel in both images, stretch and match real gradients.
    std::vector<Mat> ca,cb;split(thumbs[a],ca);split(thumbs[b],cb);
    int c=sphere_registration::commonChannel(ca,cb);
    if(c>=0){
        auto grayA=sphere_registration::normalized(ca[c]),grayB=sphere_registration::normalized(cb[c]);
        Mat scaledA,scaledB;resize(grayA,scaledA,fa.gray.size(),0,0,INTER_AREA);resize(grayB,scaledB,fb.gray.size(),0,0,INTER_AREA);fa.gray=std::move(scaledA);fb.gray=std::move(scaledB);
    }
    ++stats.frontierNormalized;
    auto more=match_recovery::track(fa,fb);mergeDistinct(more,match_recovery::naturalTracks(fa,fb,true),false);
    mergeDistinct(tracks,more,false);normalized=int(tracks.size())-initial;
    // Search raw and pose-rectified scale-invariant descriptors. Reverse
    // direction avoids missing corners near narrow overlap boundaries.
    auto d=descriptorTracks(fa,fb,false);mergeDistinct(d,descriptorTracks(fa,fb,true),false);
    int previous=int(tracks.size());mergeDistinct(tracks,d,false);descriptors=int(tracks.size())-previous;
    match_recovery::Edge combined;
    if(match_recovery::fit(tracks,fa,fb,combined)){
        auto p=frontierSource(a,b,tracks,combined,thumbs);
        if(out.global.empty()||p.points.size()>out.global[0].points.size())out.global={std::move(p)};
    }
    // In close indoor scenes one homography cannot model every depth.
    // Validate bounded spatial groups independently; keep these out of the
    // global rotation and plane-solving tracks.
    if(out.global.empty()||out.global[0].points.size()<40){
        for(int y=0;y<3;++y)for(int x=0;x<3;++x){
            std::vector<match_recovery::Candidate> local;
            for(auto t:tracks)if(std::abs(t.p.x/(fa.original.width-1)-(.17+.33*x))<.34&&
                                  std::abs(t.p.y/(fa.original.height-1)-(.17+.33*y))<.34)local.push_back(t);
            if(local.size()<18)continue;
            match_recovery::Edge e;if(!match_recovery::fit(local,fa,fb,e))continue;
            out.local=mergeSourcePairs(out.local,{frontierSource(a,b,local,e,thumbs)});
        }
    }
    auto piecewise=piecewiseTracks(a,b,tracks,fa,fb,thumbs,models);
    out.local=mergeSourcePairs(out.local,piecewise);
    record();return out;
}
inline FrontierTracks frontierRecover(const std::vector<Mat>& thumbs,std::vector<Camera>& cameras,
        const Mat& expected,const std::vector<SourcePair>& original,UnifiedStats& stats,const StageReporter& report){
    FrontierTracks out;int n=int(cameras.size());
    struct RestoreRng{uint64_t state;~RestoreRng(){theRNG().state=state;}} restore{theRNG().state};
    std::vector<match_recovery::Frame> frames(n);std::vector<int> state;
    std::vector<sphere_ring::View> views;
    for(int i=0;i<n;++i){state.push_back(cameras[i].priority);views.push_back(ringView(cameras[i],thumbs[i]));
        if(cameras[i].priority&&!thumbs[i].empty())frames[i]=registrationFrame(thumbs[i],cameras[i]);}
    auto result=sphere_frontier::grow(state,[&](int i,int j){return frontierScore(i,j,frames,expected,original);},
        [&](int i,const std::vector<int>& neighbors){
            report("Photo Sphere: aligning frame "+std::to_string(i+1)+" against "+std::to_string(neighbors.size())+" registered overlaps");
            for(int j:neighbors){++stats.testedPairs;
                try{auto p=frontierPair(j,i,thumbs,frames,stats);
                    for(auto& e:p.global){++stats.naturalPairs;stats.naturalPoints+=int(e.points.size());}
                    stats.frontierLocalPairs+=int(p.local.size());
                    out.global=mergeSourcePairs(out.global,p.global);out.local=mergeSourcePairs(out.local,p.local);
                }catch(const cv::Exception&){}
            }
            auto merged=mergeSourcePairs(original,out.global);std::vector<sphere_ring::Pair> tracks;
            for(auto& p:merged)tracks.push_back({p.a,p.b,p.points});
            auto proposed=state;auto attached=sphere_assembly::attach(views,proposed,tracks,i);
            std::ostringstream d;d<<"{\"candidate\":"<<i<<",\"tested\":"<<attached.tested
                <<",\"relativeRejected\":"<<attached.relativeRejected<<",\"poseRejected\":"<<attached.poseRejected
                <<",\"proposals\":"<<attached.proposals<<",\"disagreement\":"<<attached.disagreement
                <<",\"singleWeak\":"<<attached.singleWeak<<",\"holdoutRejected\":"<<attached.holdoutRejected
                <<",\"promoted\":"<<attached.promoted<<"}";stats.frontierAttachReports.push_back(d.str());
            if(!attached.promoted)return false;
            cameras[i].R=views[i].R;cameras[i].priority=2;frames[i].R=views[i].R;return true;
        });
    stats.frontierOrder=result.order;stats.frontierChecks=result.checks;stats.frontierPromoted=result.promoted;
    return out;
}
// Refine unresolved source regions against the actual reference mapping.
// A regionally corrected frame retains lower ownership priority. It can be
// used as an anchor only around independently supported control locations.
inline void frontierMeshes(const std::vector<Mat>& thumbs,const std::vector<Camera>& cameras,const Mat& expected,
        const std::vector<SourcePair>& verified,FrontierTracks& tracks,const std::vector<int>& included,
        std::vector<sphere_render::Frame>& render,UnifiedStats& stats,const StageReporter& report){
    const int n=int(cameras.size());std::vector<int> index(n,-1),state(n,0);
    std::vector<match_recovery::Frame> frames(n);std::vector<std::vector<Point2f>> regional(n);
    for(size_t k=0;k<included.size();++k){int i=included[k];index[i]=int(k);state[i]=cameras[i].priority;
        if(state[i]&&!thumbs[i].empty())frames[i]=registrationFrame(thumbs[i],cameras[i]);}
    auto pairs=mergeSourcePairs(mergeSourcePairs(verified,tracks.global),tracks.local);
    auto r=sphere_frontier::grow(state,[&](int i,int j){return frontierScore(i,j,frames,expected,pairs);},
      [&](int i,const std::vector<int>& neighbors){
        if(index[i]<0)return false;auto& f=render[index[i]];
        if(f.ground||f.jointGround||f.target==0||f.target==27||(f.naturalProtected&&f.target>=19))return false;
        // Global frontier already searched verified anchors; only a newly
        // regionally aligned neighbor needs fresh source-image matching.
        for(int j:neighbors)if(!regional[j].empty())try{
            auto found=frontierPair(j,i,thumbs,frames,stats);++stats.frontierRegionalChecks;
            pairs=mergeSourcePairs(pairs,found.global);pairs=mergeSourcePairs(pairs,found.local);tracks.local=mergeSourcePairs(tracks.local,found.global);tracks.local=mergeSourcePairs(tracks.local,found.local);
        }catch(const cv::Exception&){}
        std::vector<sphere_scene::Constraint> constraints;std::vector<std::vector<sphere_scene::Constraint>> links;
        for(auto& p:pairs){
            int j=p.a==i?p.b:p.b==i?p.a:-1;if(j<0||index[j]<0||state[j]!=2)continue;
            auto& anchor=render[index[j]];
            if(anchor.jointGround)continue;
            std::vector<sphere_scene::Constraint> link;
            // The projection matrix maps world direction to actual source
            // pixels for both calibrated projection and planar placement.
            Matx33d P;for(int k=0;k<9;++k)P.val[k]=anchor.projection.val[k];
            auto inverse=P.inv();if(std::abs(determinant(Mat(P)))<1e-9)continue;
            for(auto t:p.points){
                Point2f actual=p.a==i?t.first:t.second,ref=p.a==i?t.second:t.first,q;
                if(!regional[j].empty()&&std::none_of(regional[j].begin(),regional[j].end(),[&](auto c){return norm(c-ref)<.14;}))continue;
                ref=sphere_scene::inverseOffset(anchor.recoveryMesh,ref);
                Vec3d ray=inverse*Vec3d(ref.x/anchor.invW,ref.y/anchor.invH,1.);
                if(!raySource(cameras[i],thumbs[i].size(),ray,q)||norm(actual-q)>.14)continue;
                link.push_back({q,actual-q,1.f});
            }
            if(link.size()>=8){constraints.insert(constraints.end(),link.begin(),link.end());links.push_back(std::move(link));}
        }
        if(constraints.size()<20||links.empty())return false;
        ++stats.meshCandidates;
        auto fit=sphere_scene::fitMesh(constraints,.14f,protectedHorizon(stats.scene,i));
        if(fit.field.empty()||fit.holdout<5||fit.after>fit.before*.75f) return false;
        // Check each incident supported overlap, not only pooled error.
        for(auto& link:links){
            std::vector<float> b,a;for(auto c:link){
                b.push_back(float(norm(c.delta)));a.push_back(float(norm(c.delta-sphere_scene::offset(fit.field,c.at))));
            }
            if(sphere_scene::median(a)>sphere_scene::median(b)+.002f)return false;
        }
        f.recoveryMesh=fit.field;++stats.meshAccepted;++stats.frontierRegional;
        stats.scene.meshBefore+=fit.before;stats.scene.meshAfter+=fit.after;stats.scene.meshHeld+=fit.holdout;
        for(auto c:constraints)if(norm(c.delta-sphere_scene::offset(fit.field,c.at))<.012)regional[i].push_back(c.at+c.delta);
        report("Photo Sphere: locally refined source "+std::to_string(i+1)+" against "+std::to_string(links.size())+" supported overlaps");
        return !regional[i].empty();
      });
}
}
