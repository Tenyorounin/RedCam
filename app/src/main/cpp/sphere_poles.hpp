// Both physical planes use the same ground line/point and junction solver.
// Reflect only the coordinate chart, never the input photographs or the
// final cameras. Upper placements are independent candidates, not BA inputs.
#pragma once
namespace pole {
using namespace cv;
constexpr int grid=384;
constexpr float chartScale=60.f, chartCenter=grid*.5f;
struct Surface {
    Mat support;
    Matx33f projection=Matx33f::eye();
    int target=-1,points=0;
};
struct Evidence {
    int a=-1,b=-1;
    std::vector<Point2d> pa,pb;
    std::vector<std::pair<ground::Segment,ground::Segment>> lines;
    bool rectified=false;
};
struct Proposal {
    std::vector<Surface> surfaces;
    std::vector<Evidence> evidence;
    std::string diagnostics="{\"reason\":\"not_attempted\"}";
};
inline int mirrorId(int id){
    if(id==0)return 27;if(id==27)return 0;
    if(id<=8)return id+18;if(id>=19)return id-18;return id;
}
static Proposal prepareUpper(const std::vector<Mat>& images,const std::vector<int>& ids,
        const std::vector<float>& calibration,const Mat& expected,
        const std::vector<detail::CameraParams>& cameras,const std::vector<int>& included,
        const std::vector<Vec3d>& sensor,const std::vector<GeometricLink>& links,
        const std::string& diagnostic,const std::function<void(const std::string&)>& report){
    Proposal out;out.surfaces.resize(cameras.size());
    if(ids.size()!=28||images.size()!=28||calibration.size()!=280||sensor.size()!=28||included.size()!=28)return out;
    struct RestoreRNG{uint64_t state;~RestoreRNG(){theRNG().state=state;}} rng{theRNG().state};
    auto labels=ids;for(int& id:labels)id=mirrorId(id);
    auto cal=calibration;for(int i=0;i<28;++i)for(int j=6;j<9;++j)cal[i*10+j]*=-1;
    auto reflected=cameras;
    for(auto& cam:reflected){
        Matx33d r=Matx33d(1,0,0,0,-1,0,0,0,1)*ground::mat33(cam.R);
        Mat copy;Mat(r).convertTo(copy,cam.R.type());cam.R=copy;
    }
    auto notify=[&](const std::string& s){
        std::string msg=s;auto replace=[&](const std::string& from,const std::string& to){
            size_t p=0;while((p=msg.find(from,p))!=std::string::npos){msg.replace(p,from.size(),to);p+=to.size();}
        };
        replace("ground","ceiling");replace("lower/pole","upper/pole");
        report(msg);
    };
    report("OpenCV: running the same structural plane solver for upper ring and zenith");
    ground::Model model;model.prepare(images,labels,cal,expected,notify,true);model.addVerified(links);
    auto placed=model.solve(reflected,included,sensor,notify);
    ground::refineSharedStructure(model,images,reflected,included,placed,notify,true);
    model.save(diagnostic,placed); // target IDs in this file use the mirrored chart.
    std::vector<std::vector<Point2f>> points(28);
    std::vector<std::vector<int>> neighbors(28);
    auto supported=[&](int i){return labels[i]<=18&&(labels[i]>8||placed[i].active);};
    std::vector<int> cameraIndex(28,-1);for(int k=0;k<28;++k)cameraIndex[included[k]]=k;
    for(const auto& e:model.edges){
        // A failed all-image plane must not erase good local correspondences.
        // Keep the same independently verified source points/line identities;
        // never pass the absolute mirrored projection into a local residual.
        if((e.used||e.accepted)&&e.pa.size()>=8&&cameraIndex[e.a]>=0&&cameraIndex[e.b]>=0){
            Evidence v;v.a=cameraIndex[e.a];v.b=cameraIndex[e.b];v.pa=e.pa;v.pb=e.pb;v.lines=e.linePairs;
            v.rectified=e.method=="rectified_points_and_lines";out.evidence.push_back(std::move(v));
        }
        if(!supported(e.a)||!supported(e.b))continue;
        bool known=e.used;
        if(!known)for(int i:{e.a,e.b})if(placed[i].weakRefitApplied){
            int other=e.a==i?e.b:e.a;
            for(const auto& c:placed[i].weakChecks)if(c.target==labels[other]&&!c.used&&c.after>=0&&c.after<.04&&size_t(c.points)==e.pa.size())known=true;
        }
        if(!known)continue;
        for(int i:{e.a,e.b})if(placed[i].active){
            int other=e.a==i?e.b:e.a;
            auto& ns=neighbors[i];if(std::find(ns.begin(),ns.end(),other)==ns.end())ns.push_back(other);
            const auto& raw=e.a==i?e.pa:e.pb;
            for(auto p:raw){Point2d q;if(ground::project(placed[i].sourceToWorld,p,q)&&norm(q)<3.0)points[i].emplace_back(q);}
        }
    }
    int active=0;bool zenith=false;
    std::ostringstream log;log<<"{\"solver\":\"shared_plane_reflection\",\"frames\":[";
    for(size_t k=0;k<included.size();++k){
        int i=included[k];auto& s=out.surfaces[k];s.target=ids[i];s.points=int(points[i].size());
        if(k)log<<",";
        bool valid=placed[i].active&&points[i].size()>=10&&neighbors[i].size()>=(ids[i]==27?2u:1u);
        if(valid){
            std::vector<Point2f> hull;convexHull(points[i],hull);
            if(hull.size()>=3&&contourArea(hull)>.003){
                std::vector<Point> poly;for(auto p:hull)poly.emplace_back(cvRound(chartCenter+p.x*chartScale),cvRound(chartCenter+p.y*chartScale));
                Mat mask=Mat::zeros(grid,grid,CV_8U);fillConvexPoly(mask,poly,Scalar(255));
                // Taper inside the actual supported plane; no extrapolation into sky.
                distanceTransform(mask,s.support,DIST_L2,3);s.support/=6.f;
                Matx33d H=placed[i].sourceToWorld.inv()*Matx33d(1,0,0,0,0,1,0,-1,0);
                for(int j=0;j<9;++j)s.projection.val[j]=float(H.val[j]);
                ++active;zenith|=ids[i]==27;
            }
        }
        log<<"{\"targetId\":"<<ids[i]<<",\"inputIndex\":"<<i<<",\"supportPoints\":"<<s.points
            <<",\"independentNeighbors\":"<<neighbors[i].size()<<",\"candidate\":"<<(!s.support.empty()?"true":"false")<<"}";
    }
    log<<"],\"localEvidenceEdges\":"<<out.evidence.size()<<",\"candidateFrames\":"<<active<<",\"zenithCandidate\":"<<(zenith?"true":"false")
       <<",\"mirroredTargetIdsInLineReport\":true,\"jointStructuralTracks\":"<<model.jointDiagnostics<<"}";
    out.diagnostics=log.str();
    if(active<3)for(auto& s:out.surfaces)s.support.release();
    return out;
}
// Reuse actual accepted ground feature/line identities without running a
// second sensor matcher or changing camera estimation.
static Proposal prepareLower(const ground::Model& model,const std::vector<int>& included){
    Proposal out;int n=int(model.frames.size());std::vector<int> cameraIndex(n,-1);
    for(int k=0;k<int(included.size());++k)if(included[k]>=0&&included[k]<n)cameraIndex[included[k]]=k;
    for(const auto& e:model.edges)if((e.used||e.accepted)&&e.pa.size()>=8&&e.pa.size()==e.pb.size()&&
        e.a>=0&&e.b>=0&&e.a<n&&e.b<n&&cameraIndex[e.a]>=0&&cameraIndex[e.b]>=0){
        Evidence v;v.a=cameraIndex[e.a];v.b=cameraIndex[e.b];v.pa=e.pa;v.pb=e.pb;v.lines=e.linePairs;
        v.rectified=e.method=="rectified_points_and_lines";out.evidence.push_back(std::move(v));
    }
    return out;
}
} // namespace pole
