// Grow the existing verified image component along its real overlap frontier.
// Pose guides search only; accepted visual matches are fed back into OpenCV.
#pragma once
namespace sphere_partial {
struct ProgressiveStats {int seed=-1,initial=0,linked=0,tested=0,natural=0,links=0,corroborated=0,rotationUpdates=0;};
inline match_recovery::Frame registrationFrame(const Mat& image,const Camera& camera,Ptr<CLAHE> clahe){
    match_recovery::Frame f;f.original=image.size();
    double scale=std::min(1.,720./std::max(image.cols,image.rows));Mat gray;
    cvtColor(image,gray,COLOR_BGR2GRAY);resize(gray,gray,Size(),scale,scale,INTER_AREA);clahe->apply(gray,f.gray);
    double focal=camera.focal*std::max(f.gray.cols,f.gray.rows);
    f.K=Matx33d(focal,0,camera.cx*f.gray.cols,0,focal,camera.cy*f.gray.rows,0,0,1);
    f.R=camera.R;return f;
}
// Sample predicted coverage, not merely the angle between the two camera
// centers. The same test works for portrait, sky and ground frames.
inline double predictedOverlap(const match_recovery::Frame& unknown,const match_recovery::Frame& anchor){
    Matx33d projection=anchor.K*anchor.R.t()*unknown.R*unknown.K.inv();
    int hits=0;constexpr int grid=12;
    for(int y=0;y<grid;++y)for(int x=0;x<grid;++x){
        Point2f p((x+.5f)*unknown.gray.cols/grid,(y+.5f)*unknown.gray.rows/grid),q;
        if(match_recovery::project(projection,p,q)&&q.x>=-20&&q.y>=-20&&
            q.x<anchor.gray.cols+20&&q.y<anchor.gray.rows+20)++hits;
    }
    return double(hits)/(grid*grid);
}
inline void mergeDistinct(std::vector<match_recovery::Candidate>& into,const std::vector<match_recovery::Candidate>& more,bool reverse){
    for(auto c:more){
        if(reverse)std::swap(c.p,c.q);
        bool distinct=true;for(auto v:into)if(norm(v.p-c.p)<7||norm(v.q-c.q)<7){distinct=false;break;}
        if(distinct)into.push_back(c);
    }
}
inline bool recoverRotation(int a,int b,const Camera& ca,const Camera& cb,
                            const match_recovery::Frame& fa,const match_recovery::Frame& fb,
                            const std::vector<match_recovery::Candidate>& tracks,const match_recovery::Edge& edge,
                            RecoveryEdge& rotation){
    cv::detail::ImageFeatures x,y;x.img_size=fa.original;y.img_size=fb.original;
    cv::detail::MatchesInfo m;m.H=edge.H;m.inliers_mask=edge.inliers;
    for(size_t k=0;k<tracks.size();++k){
        x.keypoints.emplace_back(tracks[k].p,5.f);y.keypoints.emplace_back(tracks[k].q,5.f);
        m.matches.emplace_back(int(k),int(k),1.f-tracks[k].corr);
        m.num_inliers+=edge.inliers[k]!=0;
    }
    m.confidence=std::min(1.5,m.num_inliers/(8.+.3*m.matches.size()));
    return fitRecoveryEdge(a,b,ca,cb,x,y,m,rotation);
}
inline void recordProgressiveEdge(match_recovery::Data& data,int a,int b,
        const std::vector<match_recovery::Candidate>& tracks,match_recovery::Edge edge,bool corroborated){
    edge.a=a;edge.b=b;edge.corroborated=corroborated;
    for(auto t:tracks){
        const int u=int(data.points[a].size()),v=int(data.points[b].size());
        data.points[a].push_back(t.p);data.points[b].push_back(t.q);edge.tracks.push_back({u,v,t.corr});
    }
    data.edges.push_back(std::move(edge));
}
inline match_recovery::Data prepareProgressive(const std::vector<Mat>& images,const std::vector<float>& calibration,
        const Mat& expected,const std::vector<int>& included,const std::vector<cv::detail::ImageFeatures>& features,
        const std::vector<cv::detail::MatchesInfo>& pairs,const StageReporter& report,ProgressiveStats& stats){
    const int n=int(images.size());match_recovery::Data data;data.points.resize(n);
    if(n<2||calibration.size()!=size_t(n*10)||included.empty()||included.size()==images.size()||
        features.size()!=size_t(n)||pairs.size()!=size_t(n*n))return data;
    // First estimate the established component in the measured world from
    // verified feature inliers. Unknown sky/poles remain on measured poses.
    std::vector<Camera> cameras;auto geometry=refineMeasured(images,features,pairs,calibration,cameras);
    if(cameras.size()!=size_t(n))return data;
    std::vector<double> degree(n,0);std::vector<uchar> known(n,0),member(n,0);
    for(int i:included)if(i>=0&&i<n&&cameras[i].priority)member[i]=1;
    for(int i=0;i<n;++i)for(int j=i+1;j<n;++j){
        const auto& m=pairs[i*n+j];
        if(m.H.empty()||!std::isfinite(m.confidence)||m.confidence<=.4||m.num_inliers<12)continue;
        const double w=1.+std::min(3.,m.num_inliers/50.)*std::min(2.,m.confidence);
        degree[i]+=w;degree[j]+=w;
    }
    for(int i=0;i<n;++i)if(member[i]&&(stats.seed<0||degree[i]>degree[stats.seed]))stats.seed=i;
    if(stats.seed<0)return data;
    // Visit from the most connected anchor outwards along verified graph
    // edges. Never discard a known graph link just because its texture
    // happens to lie on near ground rather than a distant rotation model.
    std::vector<int> queue{stats.seed};known[stats.seed]=1;
    for(size_t k=0;k<queue.size();++k){
        int a=queue[k];std::vector<int> next;
        for(int b=0;b<n;++b)if(member[b]&&!known[b]&&!pairs[a*n+b].H.empty()&&pairs[a*n+b].confidence>.4)next.push_back(b);
        std::sort(next.begin(),next.end(),[&](int x,int y){return degree[x]>degree[y];});
        for(int b:next)if(!known[b]){known[b]=1;queue.push_back(b);}
    }
    // The caller already independently validated component membership.
    for(int i=0;i<n;++i)if(member[i])known[i]=1;
    stats.initial=int(std::count(known.begin(),known.end(),uchar(1)));
    auto clahe=createCLAHE(2.,Size(8,8));std::vector<match_recovery::Frame> frames(n);
    for(int i=0;i<n;++i)if(cameras[i].priority)frames[i]=registrationFrame(images[i],cameras[i],clahe);
    report("OpenCV: growing from anchor "+std::to_string(stats.seed+1)+" and "+std::to_string(stats.initial)+
           " connected images ("+std::to_string(geometry.refined)+" visually constrained poses)");
    std::vector<uchar> attempted(n*n,0);
    // The candidate list is recomputed after EACH accepted frame; the
    // just-recovered image is immediately eligible as an additional anchor.
    // A failed pair is not repeatedly processed with unchanged geometry.
    const int budget=std::min(n*n,96);
    while(stats.tested<budget){
        struct Neighbor{int id;double overlap,rank;};
        struct Frontier{sphere_progressive_policy::Candidate candidate;std::vector<Neighbor> neighbors;};
        std::vector<Frontier> frontier;
        for(int b=0;b<n;++b)if(!known[b]&&cameras[b].priority){
            Frontier f;f.candidate.id=b;f.candidate.degree=degree[b];
            for(int a=0;a<n;++a)if(known[a]&&cameras[a].priority&&!attempted[a*n+b]){
                double overlap=predictedOverlap(frames[b],frames[a]);
                const bool nominal=expected.empty()||expected.at<uchar>(a,b)!=0;
                if(overlap<(nominal?.035:.075))continue;
                double rank=overlap*(cameras[a].priority==2?1.4:1.)*(1.+std::min(.4,degree[a]*.015));
                f.neighbors.push_back({a,overlap,rank});f.candidate.area+=overlap;
            }
            if(!f.neighbors.empty()){
                f.candidate.neighbors=int(f.neighbors.size());
                frontier.push_back(std::move(f));
            }
        }
        if(frontier.empty())break;
        std::sort(frontier.begin(),frontier.end(),[](const Frontier& a,const Frontier& b){
            return sphere_progressive_policy::better(a.candidate,b.candidate);
        });
        auto f=std::move(frontier[0]);const int b=f.candidate.id;
        std::sort(f.neighbors.begin(),f.neighbors.end(),[](const Neighbor& a,const Neighbor& b){return a.rank>b.rank;});
        struct Link{
            int a;std::vector<match_recovery::Candidate> tracks;match_recovery::Edge edge;
            RecoveryEdge rotation;bool hasRotation=false;int inliers=0;double score=0;
        };
        std::vector<Link> links;
        report("OpenCV: testing actual overlap at frame "+std::to_string(b+1)+" against "+std::to_string(f.neighbors.size())+" known neighbors");
        for(size_t k=0;k<std::min(size_t(4),f.neighbors.size())&&stats.tested<budget;++k){
            const int a=f.neighbors[k].id;attempted[a*n+b]=attempted[b*n+a]=1;++stats.tested;
            try{
                // The stronger known image is the reference. Standard
                // pixel tracks remain the first choice. Natural-gradient
                // contour and patch searches supply complementary matches.
                auto tracks=match_recovery::track(frames[a],frames[b]);
                match_recovery::Edge edge;
                bool fitted=match_recovery::fit(tracks,frames[a],frames[b],edge);
                if(!fitted||tracks.size()<35){
                    const size_t previous=tracks.size();
                    mergeDistinct(tracks,match_recovery::naturalTracks(frames[a],frames[b]),false);
                    if(tracks.size()>previous)++stats.natural;
                    match_recovery::Edge combined;
                    if(match_recovery::fit(tracks,frames[a],frames[b],combined)){edge=std::move(combined);fitted=true;}
                    else if(fitted){tracks.resize(previous);}
                    else{
                        auto reverse=match_recovery::track(frames[b],frames[a]);
                        mergeDistinct(tracks,reverse,true);
                        match_recovery::Edge recovered;
                        if(match_recovery::fit(tracks,frames[a],frames[b],recovered)){edge=std::move(recovered);fitted=true;}
                    }
                }
                if(!fitted||edge.inliers.size()!=tracks.size())continue;
                Link link;link.a=a;link.tracks=std::move(tracks);link.edge=std::move(edge);
                link.inliers=int(std::count(link.edge.inliers.begin(),link.edge.inliers.end(),uchar(1)));
                link.hasRotation=recoverRotation(a,b,cameras[a],cameras[b],frames[a],frames[b],link.tracks,link.edge,link.rotation);
                link.score=link.inliers*(link.hasRotation?1.25:1.)*(cameras[a].priority==2?1.15:1.);
                links.push_back(std::move(link));
            }catch(const cv::Exception&){continue;}
        }
        if(links.empty())continue;
        std::sort(links.begin(),links.end(),[](const Link& x,const Link& y){return x.score>y.score;});
        // Agreement across multiple independent known source photos is
        // stronger than any one patch. Never average inconsistent solutions.
        int reference=-1;for(size_t k=0;k<links.size();++k)if(links[k].hasRotation){reference=int(k);break;}
        Vec3d correction(0,0,0);double weight=0;int corroboration=0;
        if(reference>=0){
            const auto seed=links[reference].rotation.rotation;
            for(auto& l:links)if(l.hasRotation){
                double difference=norm(l.rotation.rotation-seed)*180./CV_PI;
                if(!sphere_progressive_policy::consistent(difference,0.,l.inliers))continue;
                double w=l.rotation.weight;correction+=w*l.rotation.rotation;weight+=w;++corroboration;
            }
            if(weight>0){
                correction/=weight;
                Camera proposed=cameras[b];proposed.R=poseRotation(correction)*proposed.R;
                // Bound the cumulative displacement from the independently
                // measured attitude, not just the last incremental step.
                auto measured=measuredCamera(calibration,b);
                if(valid(proposed)&&norm(poseLog(proposed.R*measured.R.t()))<10.*CV_PI/180.){
                    proposed.priority=2;cameras[b]=proposed;frames[b].R=proposed.R;++stats.rotationUpdates;
                }
            }
        }
        const size_t primary=reference>=0?size_t(reference):0;
        // At least one individually verified homography extends the graph.
        // Extra links are admitted only when their rotation estimates agree.
        auto& first=links[primary];recordProgressiveEdge(data,first.a,b,first.tracks,std::move(first.edge),false);++stats.links;
        if(reference>=0&&corroboration>=2)for(size_t k=0;k<links.size();++k)if(k!=primary&&links[k].hasRotation){
            auto& l=links[k];double difference=norm(l.rotation.rotation-links[reference].rotation.rotation)*180./CV_PI;
            if(sphere_progressive_policy::consistent(difference,0.,l.inliers)){
                recordProgressiveEdge(data,l.a,b,l.tracks,std::move(l.edge),true);++stats.links;++stats.corroborated;
            }
        }
        known[b]=1;++stats.linked;degree[b]+=first.inliers/20.;
        report("OpenCV: registered frame "+std::to_string(b+1)+" with "+std::to_string(first.inliers)+
            " verified natural/image tracks; "+std::to_string(stats.initial+stats.linked)+"/"+std::to_string(n)+" connected");
    }
    report("OpenCV: progressive overlap recovery connected "+std::to_string(stats.linked)+" more frames, "+
        std::to_string(stats.links)+" verified links, "+std::to_string(stats.natural)+" gradient-track additions, "+
        std::to_string(stats.tested)+" overlap tests");
    return data;
}
}
