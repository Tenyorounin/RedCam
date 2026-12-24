// Coverage recovery must agree with independently observed floor geometry.
// Work in a metric-looking nadir chart, not the stretched polar panorama.
// Only one projection of the real ground photo can be used.
#pragma once
namespace floor_recovery {
using namespace cv;
constexpr int size=640;
constexpr float center=(size-1)*.5f, units=200.f;
constexpr int radius=12, searchRadius=16;
struct Patch {
    Mat high,valid;
};
struct Match {
    int neighbor;
    Point2f a,b;
    float score;
    bool hold;
};
struct Result {
    bool applied=false;
    int gained=0,lost=0,independentNeighbors=0,training=0,held=0;
    double scale=1,angle=0,medianBefore=0,medianAfter=0;
    std::string diagnostics="{\"applied\":false,\"reason\":\"not_attempted\"}";
};
static Point2f world(Point2f p) {return (p-Point2f(center,center))*(1.f/units);}
static Patch rectify(const Frame& frame){
    Mat mx(size,size,CV_32F,Scalar(-1)),my=mx.clone(),mask(size,size,CV_8U,Scalar(0));
    for(int y=0;y<size;++y)for(int x=0;x<size;++x){
        float u,v,s;const Vec3f ray((x-center)/units,1.f,(y-center)/units);
        if(project(frame,ray,u,v,s)){mx.at<float>(y,x)=u;my.at<float>(y,x)=v;mask.at<uchar>(y,x)=255;}
    }
    Mat input,g,sm,fine;
    cvtColor(*frame.image,input,COLOR_BGR2GRAY);
    remap(input,g,mx,my,INTER_LINEAR,BORDER_CONSTANT);
    g.convertTo(g,CV_32F);
    GaussianBlur(g,fine,Size(0,0),.6);
    GaussianBlur(g,sm,Size(0,0),3.);
    Patch out;out.high=fine-sm;
    // Remove false structural edges at the projected image boundary.
    erode(mask,out.valid,getStructuringElement(MORPH_RECT,Size(2*(radius+8)+1,2*(radius+8)+1)),
          Point(-1,-1),1,BORDER_CONSTANT,Scalar(0));
    return out;
}
static bool findPatch(const Patch& a,const Patch& b,Point p,Point& q,float& score){
    const Rect all(0,0,size,size);
    Rect tile(p.x-radius,p.y-radius,2*radius+1,2*radius+1);
    if((tile&all)!=tile||!a.valid.at<uchar>(p.y,p.x))return false;
    Scalar mean,sd;meanStdDev(a.high(tile),mean,sd);
    if(sd[0]<1.4)return false;
    Rect window(p.x-radius-searchRadius,p.y-radius-searchRadius,
                2*(radius+searchRadius)+1,2*(radius+searchRadius)+1);
    window&=all;if(window.width<tile.width||window.height<tile.height)return false;
    Mat response;matchTemplate(b.high(window),a.high(tile),response,TM_CCOEFF_NORMED);
    for(int y=0;y<response.rows;++y)for(int x=0;x<response.cols;++x)
        if(!b.valid.at<uchar>(window.y+y+radius,window.x+x+radius)||
            !std::isfinite(response.at<float>(y,x)))response.at<float>(y,x)=-2;
    double best,second;Point loc;minMaxLoc(response,nullptr,&best,nullptr,&loc);
    if(best<.64)return false;
    q=loc+window.tl()+Point(radius,radius);
    Rect ignore(loc.x-5,loc.y-5,11,11);ignore&=Rect(0,0,response.cols,response.rows);
    response(ignore).setTo(-2);minMaxLoc(response,nullptr,&second);
    // Repetitive grout or brick lines do not establish a unique displacement.
    if(best-second<.10)return false;
    score=float(best);return true;
}
static std::vector<Match> correspondences(const Patch& a,const Patch& b,int neighbor){
    Mat shared;bitwise_and(a.valid,b.valid,shared);
    if(countNonZero(shared)<800)return {};
    // Corners/intersections/material transitions, including non-repeating
    // marks in otherwise repetitive paving, are stronger than a lone line.
    std::vector<Point2f> corners;
    goodFeaturesToTrack(a.high,corners,140,.008,11,shared,5);
    std::vector<Match> out;
    for(auto c:corners){
        Point p(cvRound(c.x),cvRound(c.y)),q,r;float s,t;
        if(!findPatch(a,b,p,q,s)||!findPatch(b,a,q,r,t)||norm(r-p)>1.5)continue;
        // Hold out whole spatial cells, not adjacent samples of the same joint.
        bool hold=((p.x/36+2*(p.y/36))%3)==0;
        out.push_back({neighbor,world(Point2f(p)),world(Point2f(q)),std::min(s,t),hold});
    }
    return out;
}
static bool sourceWorld(const Frame& f,Point2d uv,Point2d& q){
    Vec3f r=f.projection.inv()*Vec3f(float(uv.x),float(uv.y),1.f);
    if(r[1]<=1e-7f)return false;
    q=Point2d(r[0]/r[1],r[2]/r[1]);return std::isfinite(q.x)&&std::isfinite(q.y)&&norm(q)<2.6;
}
static bool supported(const Frame& f,const Vec3f& ray,bool original=false){
    float u,v,s;return project(f,ray,u,v,s,original);
}
static Result solve(std::vector<Frame>& frames,const pole::Proposal& evidence,
                    const std::function<void(const std::string&)>& report){
    Result out;int id=-1;std::vector<int> ring;
    for(int i=0;i<int(frames.size());++i){
        if(frames[i].target==0&&frames[i].ground)id=i;
        if(frames[i].target>=1&&frames[i].target<=8&&frames[i].ground)ring.push_back(i);
    }
    std::vector<Match> matches;std::vector<int> perNeighbor;
    std::string reason="insufficient_validated_lower_ring";
    auto finish=[&](){
        std::ostringstream d;
        d<<"{\"applied\":"<<(out.applied?"true":"false")<<",\"reason\":\""<<reason<<"\",\"method\":\"rectified_mutual_unique_corner_patches_single_plane\","
         <<"\"matchedPatches\":"<<matches.size()<<",\"trainingPatches\":"<<out.training<<",\"heldOutPatches\":"<<out.held
         <<",\"independentNeighbors\":"<<out.independentNeighbors<<",\"scale\":"<<out.scale<<",\"rotationDeg\":"<<out.angle
         <<",\"heldOutMedianBefore\":"<<out.medianBefore<<",\"heldOutMedianAfter\":"<<out.medianAfter
         <<",\"candidateGainCells\":"<<out.gained<<",\"candidateLostCells\":"<<out.lost<<",\"gridWidth\":1024,\"gridHeight\":512,\"neighbors\":[";
        for(size_t k=0;k<perNeighbor.size();++k){if(k)d<<",";d<<"{\"target\":"<<frames[ring[k]].target<<",\"mutualMatches\":"<<perNeighbor[k]<<"}";}
        d<<"]}";out.diagnostics=d.str();return out;
    };
    if(id<0||ring.size()<3)return finish();
    report("OpenCV: verifying ground pole overlap in a rectified floor chart");
    const Patch nadir=rectify(frames[id]);
    for(int j:ring){
        auto p=correspondences(nadir,rectify(frames[j]),j);
        perNeighbor.push_back(int(p.size()));matches.insert(matches.end(),p.begin(),p.end());
    }
    std::vector<Point2f> a,b;std::map<int,int> support,heldSupport;
    for(const auto& m:matches){
        if(m.hold){++out.held;++heldSupport[m.neighbor];}
        else {a.push_back(m.a);b.push_back(m.b);++support[m.neighbor];}
    }
    out.training=int(a.size());
    for(auto p:support)if(p.second>=4&&heldSupport[p.first]>=2)++out.independentNeighbors;
    reason="insufficient_independent_spatial_support";
    if(out.independentNeighbors<3||out.training<18||out.held<9)return finish();
    std::vector<Point2f> hull;convexHull(a,hull);
    if(hull.size()<3||contourArea(hull)<.025)return finish();
    // Fit only training patches; withheld patch locations and the original
    // independent feature/line correspondences never enter the fit.
    Mat inliers,A=estimateAffinePartial2D(a,b,inliers,RANSAC,.012,1500,.995,10);
    reason="unstable_similarity";
    if(A.empty()||countNonZero(inliers)<.80*a.size())return finish();
    Matx33d T(A.at<double>(0,0),A.at<double>(0,1),A.at<double>(0,2),
              A.at<double>(1,0),A.at<double>(1,1),A.at<double>(1,2),0,0,1);
    out.scale=std::hypot(T(0,0),T(1,0));
    out.angle=std::atan2(T(1,0),T(0,0))*180/CV_PI;
    if(!std::isfinite(out.scale)||out.scale<.91||out.scale>1.09||std::abs(out.angle)>5||
       std::hypot(T(0,2),T(1,2))>.10)return finish();
    auto err=[&](Point2d p,Point2d q,bool corrected){return norm((corrected?ground::tracks::mapped(T,p):p)-q);};
    std::map<int,std::vector<double>> oldErrors,newErrors;
    std::vector<double> oldAll,newAll;
    for(const auto& m:matches)if(m.hold){
        double x=err(m.a,m.b,false),y=err(m.a,m.b,true);
        oldErrors[m.neighbor].push_back(x);newErrors[m.neighbor].push_back(y);
        oldAll.push_back(x);newAll.push_back(y);
    }
    out.medianBefore=ground::median(oldAll);out.medianAfter=ground::median(newAll);
    reason="held_out_patch_regression";
    if(out.medianAfter>out.medianBefore*.8||out.medianBefore-out.medianAfter<.003)return finish();
    for(const auto& item:oldErrors)if(item.second.size()>=2){
        double x=ground::median(item.second),y=ground::median(newErrors[item.first]);
        if(y>x+.002||y>std::max(.012,x*1.15))return finish();
    }
    // Existing established feature and line identities are an independent veto.
    std::map<int,std::vector<double>> verifiedBefore,verifiedAfter;
    int checkedLines=0;
    for(const auto& e:evidence.evidence){
        if(e.a!=id&&e.b!=id)continue;
        int j=e.a==id?e.b:e.a;
        if(std::find(ring.begin(),ring.end(),j)==ring.end())continue;
        bool forward=e.a==id;
        for(size_t k=0;k<e.pa.size();++k){
            Point2d p,q;
            if(!sourceWorld(frames[id],forward?e.pa[k]:e.pb[k],p)||
               !sourceWorld(frames[j],forward?e.pb[k]:e.pa[k],q)||norm(p-q)>.15)continue;
            verifiedBefore[j].push_back(err(p,q,false));verifiedAfter[j].push_back(err(p,q,true));
        }
        for(auto pair:e.lines){
            auto l=forward?pair.first:pair.second,m=forward?pair.second:pair.first;
            ground::Segment p,q;
            if(!sourceWorld(frames[id],l.a,p.a)||!sourceWorld(frames[id],l.b,p.b)||
               !sourceWorld(frames[j],m.a,q.a)||!sourceWorld(frames[j],m.b,q.b))continue;
            if(norm(p.b-p.a)<.025||norm(q.b-q.a)<.025)continue;
            ++checkedLines;
            if(ground::tracks::lineError(ground::tracks::mapped(T,p),q)>ground::tracks::lineError(p,q)+.004){
                reason="established_line_regression";return finish();
            }
        }
    }
    reason="established_point_regression";
    int verifiedNeighbors=0;
    for(auto item:verifiedBefore)if(item.second.size()>=8){
        ++verifiedNeighbors;double x=ground::median(item.second),y=ground::median(verifiedAfter[item.first]);
        if(y>x+.002||y>std::max(.010,x*1.12))return finish();
    }
    if(verifiedNeighbors<2||checkedLines<2){reason="insufficient_independent_feature_or_line_checks";return finish();}
    // Apply one coherent inverse plane transform. No extra, inconsistent
    // copy of the floor source can ever be selected for a hole.
    auto H=T.inv();
    Matx33f worldInverse(float(H(0,0)),float(H(0,2)),float(H(0,1)),
                         0.f,1.f,0.f,float(H(1,0)),float(H(1,2)),float(H(1,1)));
    Frame candidate=frames[id];candidate.projection=frames[id].projection*worldInverse;
    Rays rays(1024,512);
    for(int y=256;y<512;++y)for(int x=0;x<1024;++x){
        const auto ray=rays.ray(x,y);bool old=supported(frames[id],ray),now=supported(candidate,ray);
        if(old==now)continue;
        bool other=false;
        for(int j=0;j<int(frames.size());++j)if(j!=id&&
            (supported(frames[j],ray)||(now&&frames[j].ground&&frames[j].target!=0&&supported(frames[j],ray,true)))){other=true;break;}
        if(!other){if(now)++out.gained;else ++out.lost;}
    }
    reason="no_safe_coverage_gain";
    if(out.gained<32||out.lost>0)return finish();
    frames[id].projection=candidate.projection;out.applied=true;reason="validated";
    report("OpenCV: recovered floor coverage using a single independently verified projection");
    return finish();
}
} // namespace floor_recovery
