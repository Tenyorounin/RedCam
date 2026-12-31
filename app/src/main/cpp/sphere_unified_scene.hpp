// Additional scene observations are evaluated for successful as well as
// incomplete spheres. The successful native renderer owns the baseline;
// independent candidates must improve real matches and preserve every good
// join before becoming its input. No scene-wide indoor/outdoor switch.
#pragma once
namespace sphere_partial {
struct UnifiedStats {
    SceneStats scene;
    int testedPairs=0,naturalPairs=0,naturalPoints=0,protectedFrames=0;
    int cameraCandidates=0,cameraAccepted=0,meshCandidates=0,meshAccepted=0;
    int frontierPromoted=0,frontierNormalized=0,frontierLocalPairs=0,frontierRegional=0,frontierRegionalChecks=0;
    std::vector<int> frontierOrder,frontierChecks;
    std::vector<std::string> frontierPairReports,frontierAttachReports;
    int horizonObservations=0; bool globalLevel=false,ringTested=false,ringRejected=false;
    double before=0,after=0;
};
inline std::vector<Camera> fromSolved(const std::vector<detail::CameraParams>& solved,
                                      const std::vector<int>& included,const std::vector<Mat>& images){
    std::vector<Camera> cameras(images.size());
    for(size_t k=0;k<solved.size();++k){
        int i=included[k];const auto& s=solved[k];
        Camera c;c.R=ground::mat33(s.R);c.focal=s.focal/std::max(images[i].cols,images[i].rows);
        c.cx=s.ppx/images[i].cols;c.cy=s.ppy/images[i].rows;if(valid(c)){c.priority=2;cameras[i]=c;}
    }
    return cameras;
}
inline std::vector<Mat> sceneThumbnails(const std::vector<Mat>& images){
    std::vector<Mat> thumbs(images.size());
    for(size_t i=0;i<images.size();++i)if(!images[i].empty()){
        double scale=std::min(1.,640./std::max(images[i].cols,images[i].rows));
        if(scale<1.)resize(images[i],thumbs[i],Size(),scale,scale,INTER_AREA);else thumbs[i]=images[i];
    }
    return thumbs;
}
inline double angularError(const std::vector<Camera>& cameras,const std::vector<Mat>& thumbs,
                           const SourcePair& p,double quantile=.5){
    std::vector<double> residuals;
    const auto a=ringView(cameras[p.a],thumbs[p.a]),b=ringView(cameras[p.b],thumbs[p.b]);
    for(size_t k=0;k<p.points.size();++k)if(k%4==1)
        residuals.push_back(sphere_ring::angle(a.R*sphere_ring::ray(a,p.points[k].first,1.),
                                               b.R*sphere_ring::ray(b,p.points[k].second,1.)));
    return sphere_ring::quantile(std::move(residuals),quantile);
}
inline bool changedCamera(const Camera& a,const Camera& b){
    return std::abs(a.focal-b.focal)>1e-7||std::abs(a.cx-b.cx)>1e-7||std::abs(a.cy-b.cy)>1e-7||
           norm(Mat(a.R-b.R))>1e-6;
}
// Every old verified edge is checked, not merely the average of the new
// natural observations. Include cross-ring links and an upper-tail guard.
inline bool acceptCameraCandidate(const std::vector<Mat>& thumbs,const std::vector<Camera>& before,
        const std::vector<Camera>& after,const std::vector<SourcePair>& verified,
        const std::vector<SourcePair>& natural,const std::vector<uchar>& protectedFrames,
        UnifiedStats& stats,bool horizonClosure=false){
    double old=0,now=0;int links=0,improved=0;
    for(size_t i=0;i<before.size();++i)if(changedCamera(before[i],after[i])){
        if(protectedFrames[i]||!valid(after[i]))return false;
    }
    auto inspect=[&](const std::vector<SourcePair>& pairs,bool original){
        for(auto& p:pairs){
            if(p.points.size()<16||(!changedCamera(before[p.a],after[p.a])&&!changedCamera(before[p.b],after[p.b])))continue;
            const double b=angularError(before,thumbs,p),a=angularError(after,thumbs,p);
            const double bt=angularError(before,thumbs,p,.8),at=angularError(after,thumbs,p,.8);
            if(original&&(a>b+.12||at>bt+.22))return false;
            if(!original&&(a>b+.22||at>bt+.35))return false;
            if(b>1.0&&a<b*.80)++improved;
            old+=b;now+=a;++links;
        }
        return true;
    };
    if(!inspect(verified,true)||!inspect(natural,false)||links<2)return false;
    if(horizonClosure?now>old+links*.06:(improved<2||now>old*.86))return false;
    if(newCoverageHoles(thumbs,before,after)>4)return false;
    stats.before+=old/links;stats.after+=now/links;return true;
}
inline std::vector<SourcePair> supplementalTracks(const std::vector<Mat>& thumbs,
        const std::vector<Camera>& cameras,const Mat& expected,const std::vector<SourcePair>& verified,
        UnifiedStats& stats,const StageReporter& report,bool frontier=false){
    int n=int(cameras.size());std::vector<SourcePair> result;
    struct RestoreRng{uint64_t state;~RestoreRng(){theRNG().state=state;}} restore{theRNG().state};
    std::vector<match_recovery::Frame> frames(n);
    for(int i=0;i<n;++i)if(cameras[i].priority&&!thumbs[i].empty())frames[i]=registrationFrame(thumbs[i],cameras[i]);
    struct CandidatePair{int a,b;double quality;};std::vector<CandidatePair> candidates;
    for(int a=0;a<n;++a)for(int b=a+1;b<n;++b){
        if(frames[a].gray.empty()||frames[b].gray.empty())continue;
        double overlap=std::max(predictedOverlap(frames[a],frames[b]),predictedOverlap(frames[b],frames[a]));
        bool hinted=!expected.empty()&&expected.at<uchar>(a,b);
        if(overlap<.10&&(!hinted||overlap<.035))continue;
        const SourcePair* edge=nullptr;for(auto& p:verified)if(p.a==a&&p.b==b){edge=&p;break;}
        double error=edge?angularError(cameras,thumbs,*edge):4.;
        // Strong, already aligned overlaps don't need another costly pixel
        // search. Every overlap was evaluated; focus on weak/residual joins.
        if(edge&&edge->points.size()>=40&&error<.65&&(!frontier||cameras[a].priority==cameras[b].priority))continue;
        candidates.push_back({a,b,std::min(5.,error)*2.+(edge?0.:2.)+overlap+(hinted?.2:0.)+(frontier&&cameras[a].priority!=cameras[b].priority?20.:0.)});
    }
    std::sort(candidates.begin(),candidates.end(),[](auto a,auto b){return a.quality>b.quality;});
    std::vector<int> perFrame(n,0);
    report("Photo Sphere: checking natural-feature alignment on weak and residual overlaps");
    for(auto c:candidates){
        if(stats.testedPairs>=24)break;
        if(perFrame[c.a]>=3||perFrame[c.b]>=3)continue;
        ++perFrame[c.a];++perFrame[c.b];++stats.testedPairs;
        try{
            auto tracks=match_recovery::track(frames[c.a],frames[c.b]);
            auto additional=match_recovery::naturalTracks(frames[c.a],frames[c.b]);
            mergeDistinct(tracks,additional,false);
            match_recovery::Edge e;
            if(!match_recovery::fit(tracks,frames[c.a],frames[c.b],e))continue;
            SourcePair pair{c.a,c.b,{}};
            for(size_t k=0;k<tracks.size();++k)if(e.inliers[k]){
                auto t=tracks[k];const auto& a=thumbs[c.a];const auto& b=thumbs[c.b];
                pair.points.emplace_back(Point2f(t.p.x/(a.cols-1),t.p.y/(a.rows-1)),
                                         Point2f(t.q.x/(b.cols-1),t.q.y/(b.rows-1)));
            }
            if(pair.points.size()<16)continue;
            stats.naturalPoints+=int(pair.points.size());++stats.naturalPairs;result.push_back(std::move(pair));
        }catch(const cv::Exception&){}
    }
    return result;
}
inline std::vector<SourcePair> mergeSourcePairs(const std::vector<SourcePair>& original,const std::vector<SourcePair>& extra){
    auto out=original;for(auto p:extra){
        auto it=std::find_if(out.begin(),out.end(),[&](const SourcePair& q){return p.a==q.a&&p.b==q.b;});
        if(it==out.end())out.push_back(std::move(p));
        else{
            auto v=it->points;v.insert(v.end(),p.points.begin(),p.points.end());
            auto merged=sphere_ring::deduplicate({p.a,p.b,std::move(v)});it->points=std::move(merged.points);
        }
    }
    return out;
}
inline void evaluateSolvedScene(const std::vector<std::string>& paths,const std::vector<Mat>& thumbs,
        const std::vector<float>& calibration,const std::vector<SourcePair>& verified,const std::vector<SourcePair>& natural,
        std::vector<uchar>& protectedFrames,std::vector<Camera>& cameras,UnifiedStats& stats,const StageReporter& report){
    const int n=int(cameras.size());
    // Match the measured yaw gauge to the already upright solved chart.
    // Never move the native camera solution simply because the phone differs.
    std::vector<Camera> measured(n);double sx=0,sy=0;int support=0;
    for(int i=0;i<n;++i){
        measured[i]=measuredCamera(calibration,i);
        if(measured[i].priority&&cameras[i].priority&&std::abs(measured[i].R(1,2))<.25&&std::abs(cameras[i].R(1,2))<.25){
            double a=(sphere_ring::yaw(cameras[i].R)-sphere_ring::yaw(measured[i].R))*sphere_ring::deg;
            sx+=cos(a);sy+=sin(a);++support;
        }
    }
    report("Photo Sphere: checking shared focal scale and 360-degree ring alignment");
    stats.ringTested=true;
    if(support>=8&&std::hypot(sx,sy)>support*.85){
        auto gauge=poseRotation(Vec3d(0,std::atan2(sy,sx),0));
        for(auto& c:measured)if(c.priority)c.R=gauge*c.R;
        auto candidate=cameras;auto pairs=mergeSourcePairs(verified,natural);
        refineRing(paths,thumbs,measured,candidate,pairs,stats.scene,true);
        if(ringActive(stats.scene)){
            ++stats.cameraCandidates;
            if(acceptCameraCandidate(thumbs,cameras,candidate,verified,natural,protectedFrames,stats,stats.scene.closure.accepted)){
                cameras.swap(candidate);++stats.cameraAccepted;
            }else{stats.ringRejected=true;stats.scene.ring.accepted=false;stats.scene.closure.accepted=false;}
        }
    }
    // Distinctive gradient/texture tracks also propose a bounded camera
    // correction when several known neighbors agree. Not limited to trees,
    // sky or the equator. An accepted coherent middle ring is never reopened.
    for(int i=0;i<n;++i){
        if(!cameras[i].priority||protectedFrames[i]||(ringActive(stats.scene)&&i>=9&&i<=18))continue;
        std::vector<std::pair<Matx33d,double>> proposals;
        for(auto p:natural){
            int j=p.a==i?p.b:p.b==i?p.a:-1;if(j<0)continue;
            sphere_ring::Pair link{j,i,p.points};
            if(p.a==i)for(auto& t:link.points)std::swap(t.first,t.second);
            link=sphere_ring::deduplicate(std::move(link));sphere_ring::Relative e;
            auto a=ringView(cameras[j],thumbs[j]),b=ringView(cameras[i],thumbs[i]);
            if(!sphere_ring::fitRelative(a,b,link,1.,1.,e))continue;
            auto R=a.R*e.Q;double shift=sphere_ring::rotationDistance(R,b.R);
            if(shift<.25||shift>5.)continue;
            proposals.emplace_back(R,sphere_ring::weight(e));
        }
        if(proposals.size()<2)continue;
        int agreement=0;Matx33d best=Matx33d::zeros();
        for(auto& p:proposals){
            int count=0;Matx33d sum=Matx33d::zeros();
            for(auto& q:proposals)if(sphere_ring::rotationDistance(p.first,q.first)<1.3){++count;sum+=q.second*q.first;}
            if(count>agreement){agreement=count;best=sum;}
        }
        if(agreement<2||agreement*2<=int(proposals.size()))continue;
        auto candidate=cameras;candidate[i].R=sphere_ring::rotation(best);++stats.cameraCandidates;
        if(acceptCameraCandidate(thumbs,cameras,candidate,verified,natural,protectedFrames,stats)){
            cameras.swap(candidate);++stats.cameraAccepted;
        }
    }
    report("Photo Sphere: checking natural skyline contours against solved geometry");
    std::vector<std::vector<float>> profiles(n);std::vector<int> counts(n,0);
    for(int i=0;i<n;++i){
        profiles[i]=sourceSkyline(thumbs[i],cameras[i]);
        counts[i]=int(std::count_if(profiles[i].begin(),profiles[i].end(),[](float y){return y>=0;}));
        if(counts[i]>=40)++stats.scene.profiles;
    }
    // A coherent accepted ring has precedence over independent rotations.
    // Even then, the skyline observations are evaluated and logged.
    for(int i=0;i<n;++i)if(counts[i]>=40){
        std::vector<Vec3d> proposals;
        for(int j=0;j<n;++j)if(j!=i&&counts[j]>=40&&
            angleBetween(cameras[i].R*Vec3d(0,0,1),cameras[j].R*Vec3d(0,0,1))<85.*sphere_ring::deg){
            ++stats.scene.skyTests;sphere_scene::SkyMatch m;Vec3d d;
            if(sphere_scene::matchSkyline(profiles[j],profiles[i],m)&&skylineRotation(profiles[j],profiles[i],m,d))
                proposals.push_back(d);
        }
        if(proposals.empty()||protectedFrames[i]||(ringActive(stats.scene)&&i>=9&&i<=18))continue;
        Vec3d best(0,0,0);int agree=0;
        for(auto p:proposals){Vec3d sum(0,0,0);int count=0;for(auto q:proposals)if(norm(p-q)<1.5*sphere_ring::deg){sum+=q;++count;}
            if(count>agree){agree=count;best=sum*(1./count);}}
        if(agree<2||agree*2<=int(proposals.size())||norm(best)<.25*sphere_ring::deg||norm(best)>4.*sphere_ring::deg)continue;
        auto candidate=cameras;candidate[i].R=poseRotation(best)*candidate[i].R;++stats.cameraCandidates;
        if(acceptCameraCandidate(thumbs,cameras,candidate,verified,natural,protectedFrames,stats)){
            cameras.swap(candidate);++stats.cameraAccepted;++stats.scene.skyFrames;stats.scene.skyLinks+=agree;
            profiles[i]=sourceSkyline(thumbs[i],cameras[i]);
        }
    }
    // Level the entire solved chart rigidly (not individual cameras). This
    // preserves every relative camera rotation and avoids opening good joins.
    report("Photo Sphere: checking real ocean horizons");
    std::vector<std::pair<int,Vec3d>> horizons;
    for(int i=0;i<n;++i){Vec3d d;if(cameras[i].priority&&waterHorizon(thumbs[i],cameras[i],d)&&norm(d)<3.*sphere_ring::deg)horizons.emplace_back(i,d);}
    stats.horizonObservations=int(horizons.size());
    if(!stats.scene.closure.accepted&&horizons.size()>=2){
        Vec3d average(0,0,0);for(auto h:horizons)average+=h.second;average*=1./horizons.size();
        int agree=0;for(auto h:horizons)agree+=norm(h.second-average)<.8*sphere_ring::deg;
        if(agree>=2&&agree*2>=int(horizons.size())&&norm(average)>.12*sphere_ring::deg){
            auto candidate=cameras;const auto Q=poseRotation(average);
            for(auto& c:candidate)if(c.priority)c.R=Q*c.R;
            double before=0,after=0;int good=0;
            for(auto h:horizons){Vec3d d;if(waterHorizon(thumbs[h.first],candidate[h.first],d)){
                before+=norm(h.second);after+=norm(d);++good;}}
            // A world tilt changes vertical plane assumptions. Preserve the
            // established independent architectural plane when present.
            if(good==int(horizons.size())&&after<before*.60&&
               std::none_of(protectedFrames.begin(),protectedFrames.end(),[](uchar x){return x!=0;})&&
               newCoverageHoles(thumbs,cameras,candidate)<=4){
                cameras.swap(candidate);stats.globalLevel=true;stats.scene.waterFinalFrames=good;
            }
        }
    }
    // Avoid moving the horizon again in later native dense registration.
    // The previously established architectural protections remain intact.
    if(stats.scene.closure.accepted)for(auto h:stats.scene.closure.horizons)protectedFrames[h.frame+9]=1;
}
inline void publishSolved(const std::vector<Camera>& candidate,const std::vector<int>& included,
        const std::vector<Mat>& images,std::vector<detail::CameraParams>& cameras){
    for(size_t k=0;k<cameras.size();++k){
        int i=included[k];const auto& c=candidate[i];if(!c.priority)continue;
        auto& q=cameras[k];Mat(c.R).convertTo(q.R,q.R.type());
        q.focal=c.focal*std::max(images[i].cols,images[i].rows);q.ppx=c.cx*images[i].cols;q.ppy=c.cy*images[i].rows;
    }
}
// Fit a residual only for a rotation-projected, non-protected frame. Other
// frames are fixed reference witnesses. Planes and polar corrections remain
// independent; subsequent native local flow measures the remaining error.
inline void evaluateSolvedMeshes(const std::vector<Mat>& thumbs,const std::vector<Camera>& cameras,
        const std::vector<SourcePair>& verified,const std::vector<SourcePair>& natural,
        const std::vector<int>& included,std::vector<sphere_render::Frame>& frames,UnifiedStats& stats,bool verifiedOnly=false){
    auto pairs=mergeSourcePairs(verified,natural);
    std::vector<int> index(cameras.size(),-1);for(size_t i=0;i<included.size();++i)index[included[i]]=int(i);
    std::vector<Mat> meshes(cameras.size());std::vector<uchar> changed(cameras.size(),0);
    for(int i:included){
        if(verifiedOnly&&cameras[i].priority!=2)continue;
        auto& f=frames[index[i]];
        std::vector<sphere_scene::Constraint> constraints;int links=0;
        for(auto& p:pairs){
            int j=p.a==i?p.b:p.b==i?p.a:-1;if(j<0||p.points.size()<16||index[j]<0||(verifiedOnly&&cameras[j].priority!=2))continue;
            const auto& anchor=frames[index[j]];
            // No use of a different plane model as a rotation reference.
            if(anchor.ground||anchor.jointGround||changed[j])continue;
            size_t start=constraints.size();
            for(auto t:p.points){
                Point2f actual=p.a==i?t.first:t.second,ref=p.a==i?t.second:t.first,q;
                if(!raySource(cameras[i],thumbs[i].size(),localRay(cameras[j],thumbs[j].size(),ref),q))continue;
                constraints.push_back({q,actual-q,1.f});
            }
            links+=constraints.size()>=start+12;
        }
        if(links<2)continue;
        ++stats.meshCandidates;auto fit=sphere_scene::fitMesh(constraints,.055f,protectedHorizon(stats.scene,i));
        if(fit.field.empty()||fit.before<.008f||fit.after>fit.before*.70f||fit.holdout<8||
           f.ground||f.jointGround||f.naturalProtected||f.target==0||f.target==27)continue;
        // Separate validation on every original incident link, including
        // neighbors not used to fit the mesh. Don't worsen a clean join.
        bool safe=true;int improved=0;
        for(auto& p:verified){
            int j=p.a==i?p.b:p.b==i?p.a:-1;if(j<0||p.points.size()<16||index[j]<0||(verifiedOnly&&cameras[j].priority!=2))continue;
            if(frames[index[j]].ground||frames[index[j]].jointGround){safe=false;break;}
            std::vector<float> before,after;
            for(size_t k=0;k<p.points.size();++k)if(k%4==1){
                auto t=p.points[k];Point2f actual=p.a==i?t.first:t.second,ref=p.a==i?t.second:t.first,q;
                ref=sphere_scene::inverseOffset(meshes[j],ref);
                if(!raySource(cameras[i],thumbs[i].size(),localRay(cameras[j],thumbs[j].size(),ref),q))continue;
                before.push_back(float(norm(actual-q)));after.push_back(float(norm(actual-q-sphere_scene::offset(fit.field,q))));
            }
            if(before.size()<4)continue;
            float b=sphere_scene::median(before),a=sphere_scene::median(after);
            if(a>b+.0015f){safe=false;break;}if(b>.006f&&a<b*.75f)++improved;
        }
        if(!safe||improved<1)continue;
        f.recoveryMesh=fit.field;meshes[i]=fit.field;changed[i]=1;++stats.meshAccepted;
        stats.scene.meshBefore+=fit.before;stats.scene.meshAfter+=fit.after;stats.scene.meshHeld+=fit.holdout;
    }
}
inline std::string unifiedDiagnostics(const UnifiedStats& s){
    std::ostringstream f;f<<"{\"naturalPairChecks\":"<<s.testedPairs<<",\"naturalPairs\":"<<s.naturalPairs
      <<",\"naturalPoints\":"<<s.naturalPoints<<",\"protectedFrames\":"<<s.protectedFrames
      <<",\"ringChecked\":"<<(s.ringTested?"true":"false")<<",\"ringAccepted\":"<<(s.scene.ring.accepted?"true":"false")
      <<",\"ringRejectedByExistingLinks\":"<<(s.ringRejected?"true":"false")<<",\"ringScale\":"<<s.scene.ring.scale
      <<",\"skylineProfiles\":"<<s.scene.profiles<<",\"skylineChecks\":"<<s.scene.skyTests<<",\"skylineAccepted\":"<<s.scene.skyFrames
      <<",\"waterHorizons\":"<<s.horizonObservations<<",\"globalLevel\":"<<(s.globalLevel?"true":"false")
      <<",\"cameraCandidates\":"<<s.cameraCandidates<<",\"cameraAccepted\":"<<s.cameraAccepted
      <<",\"cameraErrorBefore\":"<<s.before<<",\"cameraErrorAfter\":"<<s.after
      <<",\"meshCandidates\":"<<s.meshCandidates<<",\"meshAccepted\":"<<s.meshAccepted
      <<",\"meshHeldOut\":"<<s.scene.meshHeld<<",\"ringClosure\":"<<closureDiagnostics(s.scene)
      <<",\"frontierPromoted\":"<<s.frontierPromoted<<",\"frontierNormalized\":"<<s.frontierNormalized
      <<",\"frontierLocalPairs\":"<<s.frontierLocalPairs<<",\"frontierRegional\":"<<s.frontierRegional
      <<",\"frontierRegionalChecks\":"<<s.frontierRegionalChecks<<",\"frontierOrder\":[";
    for(size_t i=0;i<s.frontierOrder.size();++i){if(i)f<<",";f<<s.frontierOrder[i];}
    f<<"],\"frontierChecksByFrame\":[";for(size_t i=0;i<s.frontierChecks.size();++i){if(i)f<<",";f<<s.frontierChecks[i];}
    f<<"],\"frontierPairReports\":[";
    for(size_t i=0;i<s.frontierPairReports.size();++i){if(i)f<<",";f<<s.frontierPairReports[i];}
    f<<"],\"frontierAttachmentReports\":[";
    for(size_t i=0;i<s.frontierAttachReports.size();++i){if(i)f<<",";f<<s.frontierAttachReports[i];}
    f<<"]}";return f.str();
}
}
