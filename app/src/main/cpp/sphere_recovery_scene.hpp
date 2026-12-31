// Additional scene registration. A failed global stitch still has
// genuine point matches; retain and reuse them for localized mesh warps.
// Skyline matching adds a separate observation for sparse natural contours.
#pragma once
#include "sphere_ring_calibration.hpp"
namespace sphere_partial {
struct SceneStats{sphere_ring::Solve ring;sphere_ring::Closure closure;int ringUpper=0,ringCoverageNewHoles=0;bool ringCoverageRejected=false;int profiles=0,skyTests=0,skyLinks=0,skyFrames=0,waterFinalFrames=0,localLinks=0,meshFrames=0,meshTracks=0,meshHeld=0,localAttempts=0;double meshBefore=0,meshAfter=0;};
inline bool ringActive(const SceneStats& s){return s.ring.accepted||s.closure.accepted;}
inline std::string closureDiagnostics(const SceneStats& s){
    const auto& c=s.closure;
    std::ostringstream f;f<<"{\"accepted\":"<<(c.accepted?"true":"false")
        <<",\"observations\":"<<c.observations<<",\"links\":"<<c.links
        <<",\"missingTargetA\":"<<(c.missingA<0?-1:c.missingA+9)
        <<",\"missingTargetB\":"<<(c.missingB<0?-1:c.missingB+9)
        <<",\"horizonStepBeforeDeg\":"<<c.stepBefore<<",\"horizonStepAfterDeg\":"<<(c.accepted?c.stepAfter:c.stepBefore)
        <<",\"meanLevelBeforeDeg\":"<<c.levelBefore<<",\"meanLevelAfterDeg\":"<<(c.accepted?c.levelAfter:c.levelBefore)
        <<",\"meanTrackBeforeDeg\":"<<c.meanBefore<<",\"meanTrackAfterDeg\":"<<(c.accepted?c.meanAfter:c.meanBefore)
        <<",\"worstTrackAfterDeg\":"<<c.worstAfter<<"}";return f.str();
}
inline std::pair<Point2f,Point2f> protectedHorizon(const SceneStats& stats,int frame){
    if(stats.closure.accepted)for(auto h:stats.closure.horizons)
        if(h.frame+9==frame)return {h.a,h.b};
    return {};
}
struct SourcePair {int a=-1,b=-1;std::vector<std::pair<Point2f,Point2f>> points;};
inline void saveLocalMatches(const std::string& path,
        const std::vector<cv::detail::ImageFeatures>& fs,const std::vector<cv::detail::MatchesInfo>& ms){
    const int n=int(fs.size());if(ms.size()!=size_t(n*n))return;
    std::ofstream file(path+".tmp");file.precision(8);
    for(int a=0;a<n;++a)for(int b=a+1;b<n;++b){
        const auto& m=ms[a*n+b];
        if(m.H.empty()||m.confidence<=.4||m.inliers_mask.size()!=m.matches.size()||m.num_inliers<12)continue;
        int step=std::max(1,m.num_inliers/240),cnt=0;
        for(size_t k=0;k<m.matches.size();++k){
            if(!m.inliers_mask[k]||cnt++%step)continue;
            const auto& t=m.matches[k];
            if(t.queryIdx<0||t.trainIdx<0||t.queryIdx>=int(fs[a].keypoints.size())||t.trainIdx>=int(fs[b].keypoints.size()))continue;
            auto u=fs[a].keypoints[t.queryIdx].pt,v=fs[b].keypoints[t.trainIdx].pt;
            if(fs[a].img_size.width<2||fs[b].img_size.width<2||fs[a].img_size.height<2||fs[b].img_size.height<2)continue;
            file<<a<<" "<<b<<" "<<u.x/(fs[a].img_size.width-1)<<" "<<u.y/(fs[a].img_size.height-1)<<" "<<v.x/(fs[b].img_size.width-1)<<" "<<v.y/(fs[b].img_size.height-1)<<"\n";
        }
    }
    file.close();if(file)std::rename((path+".tmp").c_str(),path.c_str());
}
inline std::vector<SourcePair> loadLocalMatches(const std::string& path,int n){
    std::vector<SourcePair> p;std::ifstream f(path);int a,b;Point2f u,v;
    while(f>>a>>b>>u.x>>u.y>>v.x>>v.y){
        if(a<0||b<=a||b>=n||!std::isfinite(u.x)||!std::isfinite(u.y)||!std::isfinite(v.x)||!std::isfinite(v.y)||
           u.x<0||u.x>1||u.y<0||u.y>1||v.x<0||v.x>1||v.y<0||v.y>1)continue;
        if(p.empty()||p.back().a!=a||p.back().b!=b)p.push_back({a,b,{}});
        if(p.back().points.size()<300)p.back().points.emplace_back(u,v);
    }
    return p;
}
inline sphere_ring::View ringView(const Camera& c,const Mat& thumb){
    return {c.R,c.focal,c.cx,c.cy,thumb.size()};
}
inline int newCoverageHoles(const std::vector<Mat>& thumbs,const std::vector<Camera>& before,
                            const std::vector<Camera>& after){
    constexpr int w=360,h=180; sphere_render::Rays rays(w,h);
    std::vector<sphere_render::Frame> a,b;
    for(int i=0;i<int(thumbs.size());++i)if(!thumbs[i].empty()&&before[i].priority&&after[i].priority){
        a.push_back(recoveryFrame(thumbs[i],before[i],i));b.push_back(recoveryFrame(thumbs[i],after[i],i));
    }
    int missing=0;
    for(int y=0;y<h;++y)for(int x=0;x<w;++x){
        auto ray=rays.ray(x,y);float u,v,score;bool old=false,now=false;
        for(auto& f:b)if(sphere_render::project(f,ray,u,v,score)){now=true;break;}
        if(now)continue;
        for(auto& f:a)if(sphere_render::project(f,ray,u,v,score)){old=true;break;}
        missing+=old;
    }
    return missing;
}
inline void refineRing(const std::vector<std::string>& paths,const std::vector<Mat>& thumbs,
                       const std::vector<Camera>& measured,std::vector<Camera>& cameras,
                       const std::vector<SourcePair>& pairs,SceneStats& stats,bool solved=false){
    const int n=int(cameras.size());if(n!=28||paths.size()!=28||measured.size()!=28)return;
    for(int i=0;i<n;++i)if(recoveryTarget(paths,i)!=i)return;
    constexpr int first=9,last=18;
    std::vector<sphere_ring::View> prior,baseline;
    for(int i=first;i<=last;++i){
        if(!measured[i].priority||!cameras[i].priority||thumbs[i].empty()||std::abs(measured[i].R(1,2))>.25||
           (!solved&&std::abs(cameras[i].focal/measured[i].focal-1.)>.005))return;
        prior.push_back(ringView(measured[i],thumbs[i]));
        baseline.push_back(ringView(cameras[i],thumbs[i]));
    }
    std::vector<sphere_ring::Pair> ringPairs;
    for(auto& p:pairs)if(p.a>=first&&p.b<=last)ringPairs.push_back({p.a-first,p.b-first,p.points});
    stats.ring=sphere_ring::solve(prior,baseline,ringPairs);
    auto trial=cameras;double scale=stats.ring.scale;
    if(stats.ring.accepted)for(int i=first;i<=last;++i){
        trial[i].R=stats.ring.poses[i-first];trial[i].focal=measured[i].focal*scale;trial[i].cx=measured[i].cx;trial[i].cy=measured[i].cy;trial[i].priority=2;
        if(!valid(trial[i])){stats.ring.accepted=false;return;}
    }
    stats.ringCoverageNewHoles=newCoverageHoles(thumbs,cameras,trial);
    if(stats.ringCoverageNewHoles>12){stats.ringCoverageRejected=true;stats.ring.accepted=false;return;}
    // Detect once against the recorded attitude; a misleveled fitted
    // camera must not prevent its strongest independent horizon evidence
    // from participating. Reproject the same pixels at the fitted focal.
    std::vector<sphere_ring::View> calibrated;std::vector<sphere_ring::Horizon> water;
    for(int i=first;i<=last;++i){
        calibrated.push_back(ringView(trial[i],thumbs[i]));
        Vec3d d;std::pair<Point2f,Point2f> line;
        if(waterHorizon(thumbs[i],measured[i],d,&line))water.push_back({i-first,line.first,line.second});
    }
    stats.closure=sphere_ring::closeHorizon(calibrated,prior,ringPairs,water);
    if(stats.closure.accepted){
        auto closed=trial;for(int i=first;i<=last;++i)closed[i].R=stats.closure.poses[i-first];
        int holes=newCoverageHoles(thumbs,cameras,closed);
        if(holes<=12&&newCoverageHoles(thumbs,trial,closed)<=12){
            trial.swap(closed);stats.ringCoverageNewHoles=holes;stats.waterFinalFrames+=stats.closure.observations;
        }else stats.closure.accepted=false;
    }
    if(!ringActive(stats))return;
    if(!stats.ring.accepted){
        // A successful native solve can still have a missing ocean join:
        // keep its intrinsics and existing non-ring cameras unchanged.
        cameras.swap(trial);return;
    }
    const auto ringOnly=trial;
    // Upper-ring distant features may independently confirm the same scale.
    // Ground planes and texture-only skies are kept at their existing
    // projection unless their own visual evidence supports a correction.
    int upper=0;std::vector<uchar> upperChanged(n,0);
    for(int i=19;i<=26;++i)if(measured[i].priority&&cameras[i].priority&&!thumbs[i].empty()&&
        std::abs(measured[i].focal/measured[first].focal-1.)<.035){
        struct Proposal{int anchor; sphere_ring::Relative edge;Matx33d R;std::vector<std::pair<Point2f,Point2f>> points;};
        std::vector<Proposal> proposed;
        for(auto& p:pairs){
            int j=p.b==i?p.a:(p.a==i?p.b:-1);
            if(j<first||j>last||p.points.size()<15)continue;
            sphere_ring::Pair link{j,i,p.points};
            if(p.a==i)for(auto& t:link.points)std::swap(t.first,t.second);
            link=sphere_ring::deduplicate(std::move(link));
            sphere_ring::Relative e;
            auto a=ringView(trial[j],thumbs[j]),b=ringView(measured[i],thumbs[i]);
            if(!sphere_ring::fitRelative(a,b,link,1.,scale,e))continue;
            Matx33d r=trial[j].R*e.Q;
            if(sphere_ring::rotationDistance(r,measured[i].R)>13.)continue;
            proposed.push_back({j,std::move(e),r,std::move(link.points)});
        }
        if(proposed.empty())continue;
        bool agree=true;Matx33d sum=Matx33d::zeros();
        for(auto& p:proposed){
            if(sphere_ring::rotationDistance(p.R,proposed.front().R)>2.)agree=false;
            sum+=sphere_ring::weight(p.edge)*p.R;
        }
        if(!agree)continue;
        if(proposed.size()==1&&(proposed[0].edge.support<16||proposed[0].edge.held<6||
           proposed[0].edge.error>.40||sphere_ring::rotationDistance(proposed[0].R,measured[i].R)>8.))continue;
        Camera c=trial[i];c.R=sphere_ring::rotation(sum);c.focal=measured[i].focal*scale;c.priority=2;
        if(!valid(c))continue;
        bool good=true;
        for(auto& p:proposed){
            std::vector<double> oldErr,newErr;
            auto va=ringView(cameras[p.anchor],thumbs[p.anchor]),vb=ringView(cameras[i],thumbs[i]);
            auto na=ringView(trial[p.anchor],thumbs[p.anchor]),nb=ringView(c,thumbs[i]);
            for(size_t k=0;k<p.points.size();++k)if(k%4==1){
                auto t=p.points[k];oldErr.push_back(sphere_ring::angle(va.R*sphere_ring::ray(va,t.first,1.),vb.R*sphere_ring::ray(vb,t.second,1.)));
                newErr.push_back(sphere_ring::angle(na.R*sphere_ring::ray(na,t.first,1.),nb.R*sphere_ring::ray(nb,t.second,1.)));
            }
            double before=sphere_ring::quantile(oldErr,.5),after=sphere_ring::quantile(newErr,.5);
            if(after>std::max(.65,before+.12)||after>1.2)good=false;
        }
        if(good){trial[i]=c;++upper;upperChanged[i]=1;}
    }
    // One gravity correction for the entire coherent ring, rather than
    // independent per-frame leveling that would reopen its real matches.
    // Use two or more actual sea horizons and accept only a better level.
    int levelFrames=0;std::vector<std::pair<int,Vec3d>> horizons;
    for(int i=first;i<=last;++i){Vec3d d;if(waterHorizon(thumbs[i],trial[i],d)&&norm(d)<4.*CV_PI/180.)horizons.emplace_back(i,d);}
    if(!stats.closure.accepted&&horizons.size()>=2){
        Vec3d avg(0,0,0);for(auto h:horizons)avg+=h.second;avg*=1./horizons.size();
        int agree=0;for(auto h:horizons)agree+=norm(h.second-avg)<1.6*CV_PI/180.;
        if(agree>=2&&agree*2>=int(horizons.size())&&norm(avg)>.08*CV_PI/180.){
            auto level=trial;auto Q=poseRotation(avg);double before=0,after=0;int tested=0;
            for(int i=first;i<=last;++i)level[i].R=Q*trial[i].R;
            for(int i=19;i<=26;++i)if(upperChanged[i])level[i].R=Q*trial[i].R;
            for(auto h:horizons){Vec3d d;if(waterHorizon(thumbs[h.first],level[h.first],d)){before+=norm(h.second);after+=norm(d);++tested;}}
            if(tested>=2&&after<before*.85){trial.swap(level);levelFrames=tested;}
        }
    }
    // Do not exchange a clean, complete sphere for holes at the ring joins.
    // This coarse check is deliberately independent of seam/color selection.
    int optionalHoles=newCoverageHoles(thumbs,cameras,trial);
    if(optionalHoles>12){
        // Keep the validated ring if an optional upper/leveling refinement
        // would remove coverage at a pole or band boundary.
        trial=ringOnly;upper=0;levelFrames=0;
    }else stats.ringCoverageNewHoles=optionalHoles;
    cameras.swap(trial);stats.ringUpper=upper;stats.waterFinalFrames+=levelFrames;
}
inline void writeRecoveryCameras(const std::string& path,const std::vector<Camera>& cameras){
    std::ofstream f(path+".tmp");f.precision(12);
    for(size_t i=0;i<cameras.size();++i)if(cameras[i].priority&&valid(cameras[i])){
        auto& c=cameras[i];f<<i<<" "<<c.focal<<" "<<c.cx<<" "<<c.cy;
        for(double v:c.R.val)f<<" "<<v;
        f<<" "<<c.priority<<"\n";
    }
    f.close();if(f)std::rename((path+".tmp").c_str(),path.c_str());
}
inline std::vector<float> sourceSkyline(const Mat& thumb,const Camera& c){
    using namespace sphere_scene;
    if(thumb.empty()||!c.priority||c.R(1,2)>.40)return std::vector<float>(skyWidth,-1.f);
    const int top=int(skyHeight*.30),bottom=int(skyHeight*.57);
    Mat strip(bottom-top,skyWidth,CV_8UC3,Scalar(0,0,0)),valid(strip.size(),CV_8U,Scalar(0));
    sphere_render::Rays rays(skyWidth,skyHeight);
    auto frame=recoveryFrame(thumb,c);
    for(int y=top;y<bottom;++y)for(int x=0;x<skyWidth;++x){
        float u,v,score;
        if(!sphere_render::project(frame,rays.ray(x,y),u,v,score)||score<.008f)continue;
        strip.at<Vec3b>(y-top,x)=sample(thumb,u,v);valid.at<uchar>(y-top,x)=255;
    }
    return skyline(strip,valid,top);
}
inline Vec3d chartRay(int x,float y,int w,int h){
    double u=(x+.5)*2.*CV_PI/w-CV_PI,v=(y+.5)*CV_PI/h;
    return {sin(u)*sin(v),-cos(v),cos(u)*sin(v)};
}
inline bool skylineRotation(const std::vector<float>& a,const std::vector<float>& b,
        const sphere_scene::SkyMatch& m,Vec3d& result){
    using namespace sphere_scene;
    Matx33d covariance=Matx33d::zeros();std::vector<std::pair<Vec3d,Vec3d>> held;
    int support=0;
    for(int x=0;x<skyWidth;++x){
        int j=wrap(x+m.dx,skyWidth);
        if(a[x]<0||b[j]<0||std::abs(b[j]-a[x]-m.dy)>3.5f)continue;
        auto u=chartRay(x,a[x],skyWidth,skyHeight),v=chartRay(j,b[j],skyWidth,skyHeight);
        if((x/7)%3==1){held.emplace_back(u,v);continue;}
        for(int r=0;r<3;++r)for(int c=0;c<3;++c)covariance(r,c)+=u[r]*v[c];
        ++support;
    }
    if(support<25||held.size()<10)return false;
    auto R=properRotation(covariance);result=poseLog(R);
    if(norm(result)>8.*CV_PI/180.)return false;
    std::vector<float> err,initial;
    for(auto u:held){err.push_back(float(angleBetween(u.first,R*u.second)*180./CV_PI));initial.push_back(float(angleBetween(u.first,u.second)*180./CV_PI));}
    return median(err)<.85f&&median(err)<=median(initial)+.1f;
}
inline void refineSkylines(const std::vector<Mat>& thumbs,std::vector<Camera>& cameras,SceneStats& stats){
    using namespace sphere_scene;
    const int n=int(cameras.size());
    std::vector<std::vector<float>> profiles(n);
    std::vector<int> counts(n,0);
    for(int i=0;i<n;++i){
        profiles[i]=sourceSkyline(thumbs[i],cameras[i]);counts[i]=int(std::count_if(profiles[i].begin(),profiles[i].end(),[](float y){return y>=0;}));
        if(counts[i]>=40)++stats.profiles;
    }
    // Iterate from the corrected component. Sky-only images are not promoted
    // by their color; only an independently distinctive physical silhouette.
    std::vector<std::vector<uchar>> tested(n,std::vector<uchar>(n,0));
    for(int pass=0;pass<n;++pass){
        int pick=-1;Vec3d best(0,0,0);double quality=0;int links=0;
        for(int i=0;i<n;++i)if(cameras[i].priority==1&&counts[i]>=40){
            struct Proposal{Vec3d d;SkyMatch m;};std::vector<Proposal> proposed;
            for(int j=0;j<n;++j)if(cameras[j].priority==2&&counts[j]>=40&&!tested[i][j]){
                tested[i][j]=1;
                if(angleBetween(cameras[i].R*Vec3d(0,0,1),cameras[j].R*Vec3d(0,0,1))>85.*CV_PI/180.)continue;
                ++stats.skyTests;SkyMatch m;Vec3d d;
                if(matchSkyline(profiles[j],profiles[i],m)&&skylineRotation(profiles[j],profiles[i],m,d))proposed.push_back({d,m});
            }
            for(const auto& p:proposed){
                Vec3d sum(0,0,0);int corroborated=0;double total=0;
                for(auto q:proposed)if(norm(q.d-p.d)<2.*CV_PI/180.){
                    double w=q.m.correlation*std::min(160,q.m.support);sum+=w*q.d;total+=w;++corroborated;
                }
                if(corroborated<2&&!p.m.strong)continue;
                if(proposed.size()>1&&corroborated*2<=int(proposed.size()))continue; // conflicting anchors
                double value=total*(corroborated>=2?2.:1.);
                if(value>quality){quality=value;pick=i;best=sum/total;links=corroborated;}
            }
            // Other qualified candidates may be considered again after
            // the best-supported observation becomes an anchor.
            if(!proposed.empty())for(int j=0;j<n;++j)if(cameras[j].priority==2)tested[i][j]=0;
        }
        if(pick<0)break;
        Camera c=cameras[pick];c.R=poseRotation(best)*c.R;
        if(!valid(c))break;
        c.priority=2;cameras[pick]=c;
        profiles[pick]=sourceSkyline(thumbs[pick],c);counts[pick]=int(std::count_if(profiles[pick].begin(),profiles[pick].end(),[](float y){return y>=0;}));
        ++stats.skyFrames;stats.skyLinks+=links;
    }
}
// Level each independently detected long open-water horizon against
// gravity after skyline correction. This addresses residual steps between
// neighboring sea views without straightening a natural hill or treeline.
inline void refineWater(const std::vector<Mat>& thumbs,std::vector<Camera>& cameras,SceneStats& stats){
    for(int i=0;i<int(cameras.size());++i)if(cameras[i].priority&&!thumbs[i].empty()){
        Vec3d d,after;
        if(!waterHorizon(thumbs[i],cameras[i],d))continue;
        double error=norm(d),limit=(cameras[i].priority==2?2.:4.)*CV_PI/180.;
        if(error<.08*CV_PI/180.||error>limit)continue;
        Camera c=cameras[i];c.R=poseRotation(d)*c.R;
        if(!valid(c)||!waterHorizon(thumbs[i],c,after)||norm(after)>error*.3)continue;
        cameras[i]=c;++stats.waterFinalFrames;
    }
}
inline Vec3d localRay(const Camera& c,const Size& size,Point2f normalized){
    return worldRay(c,size,Point2f(normalized.x*(size.width-1),normalized.y*(size.height-1)));
}
inline bool raySource(const Camera& c,const Size& size,Vec3d ray,Point2f& p){
    auto r=c.R.t()*ray;if(r[2]<=1e-6)return false;
    double focal=c.focal*std::max(size.width,size.height);
    p=Point2f(float((focal*r[0]/r[2]+c.cx*size.width)/(size.width-1)),
              float((focal*r[1]/r[2]+c.cy*size.height)/(size.height-1)));
    return std::isfinite(p.x)&&std::isfinite(p.y);
}
inline match_recovery::Frame registrationFrame(const Mat& thumbnail,const Camera& c){
    match_recovery::Frame f;f.original=thumbnail.size();cvtColor(thumbnail,f.gray,COLOR_BGR2GRAY);f.R=c.R;
    double z=c.focal*std::max(f.gray.cols,f.gray.rows);f.K=Matx33d(z,0,c.cx*f.gray.cols,0,z,c.cy*f.gray.rows,0,0,1);
    return f;
}
inline std::vector<Mat> localMeshes(const std::vector<Mat>& thumbs,const std::vector<Camera>& cameras,
                                   std::vector<SourcePair> pairs,SceneStats& stats){
    using namespace sphere_scene;
    int n=int(cameras.size());std::vector<Mat> meshes(n);std::vector<uchar> established(n,0),done(n,0);
    std::vector<int> degree(n,0);
    for(auto& e:pairs)if(e.points.size()>=12){degree[e.a]+=int(e.points.size());degree[e.b]+=int(e.points.size());}
    int root=-1;
    for(int i=0;i<n;++i)if(cameras[i].priority==2&&!thumbs[i].empty()&&(root<0||degree[i]>degree[root]))root=i;
    if(root<0)return meshes;
    // Every already-corrected camera is an anchor. A new, pose-only frame
    // becomes a usable anchor only when held-out real correspondences
    // demonstrate its local correction or confirm its existing projection.
    for(int i=0;i<n;++i)if(cameras[i].priority==2&&!thumbs[i].empty())established[i]=1;
    done[root]=1;
    for(int pass=0;pass<n;++pass){
        int pick=-1,priority=-1;
        for(int i=0;i<n;++i)if(!done[i]&&cameras[i].priority&&!thumbs[i].empty()){
            int links=0,points=0;for(auto& p:pairs){int j=p.a==i?p.b:p.b==i?p.a:-1;
                if(j>=0&&established[j]&&done[j]&&p.points.size()>=12){++links;points+=std::min(120,int(p.points.size()));}}
            int value=links*1000+points+((cameras[i].priority==2)?40:0);
            if(value>priority){pick=i;priority=value;}
        }
        if(pick<0)break;done[pick]=1;
        std::vector<Constraint> constraints;int links=0;
        auto add=[&](int j,const std::vector<std::pair<Point2f,Point2f>>& points,bool flip){
            size_t before=constraints.size();
            for(auto p:points){
                Point2f ref=flip?p.first:p.second,actual=flip?p.second:p.first;
                auto nominal=inverseOffset(meshes[j],ref);
                if(nominal.x<0||nominal.x>1||nominal.y<0||nominal.y>1)continue;
                Point2f q;
                if(!raySource(cameras[pick],thumbs[pick].size(),localRay(cameras[j],thumbs[j].size(),nominal),q))continue;
                constraints.push_back({q,actual-q,cameras[j].priority==2?1.f:.7f});
            }
            if(constraints.size()>=before+10)++links;
        };
        for(auto& p:pairs){int j=p.a==pick?p.b:p.b==pick?p.a:-1;if(j>=0&&established[j]&&done[j]&&p.points.size()>=12)add(j,p.points,p.b==pick);}
        // A few bounded extra searches help the unresolved nadir/vegetation.
        // No more global homography requirement: held-out mesh evidence, the
        // physical displacement bound and nonfolding check decide acceptance.
        if(constraints.size()<16&&cameras[pick].priority==1&&stats.localAttempts<12&&cameras[pick].R(1,2)>.20){
            std::vector<std::pair<double,int>> near;
            for(int j=0;j<n;++j)if(j!=pick&&established[j]&&done[j]&&!thumbs[j].empty()){
                double a=angleBetween(cameras[pick].R*Vec3d(0,0,1),cameras[j].R*Vec3d(0,0,1));
                if(a<60.*CV_PI/180.)near.emplace_back(a,j);
            }
            std::sort(near.begin(),near.end());
            for(size_t k=0;k<std::min<size_t>(2,near.size())&&stats.localAttempts<12;++k){
                int j=near[k].second;++stats.localAttempts;
                auto a=registrationFrame(thumbs[j],cameras[j]),b=registrationFrame(thumbs[pick],cameras[pick]);
                auto tracks=match_recovery::naturalTracks(a,b);
                std::vector<std::pair<Point2f,Point2f>> pts;
                for(auto t:tracks)pts.emplace_back(Point2f(t.p.x/(a.original.width-1),t.p.y/(a.original.height-1)),
                                                   Point2f(t.q.x/(b.original.width-1),t.q.y/(b.original.height-1)));
                if(pts.size()>=14)add(j,pts,true);
            }
        }
        const float bound=cameras[pick].R(1,2)>.3?.14f:.09f;
        auto fit=fitMesh(constraints,bound,protectedHorizon(stats,pick));
        if(!fit.field.empty()){
            meshes[pick]=fit.field;established[pick]=1;++stats.meshFrames;stats.localLinks+=links;stats.meshTracks+=fit.support;stats.meshHeld+=fit.holdout;
            stats.meshBefore+=fit.before;stats.meshAfter+=fit.after;
        }else if(links&&fit.holdout>=4&&fit.before<.006f)established[pick]=1;
    }
    return meshes;
}
}
