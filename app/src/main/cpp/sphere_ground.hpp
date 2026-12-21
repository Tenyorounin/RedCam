// Ground-plane placement for full Photo Spheres. Perspective-rectified
// descriptors are matching aids only; final pixels come from original JPEGs.
#pragma once
namespace ground {
using namespace cv;
constexpr int W=1200;
constexpr double S=180., C=W/2.;
inline Matx33d mat33(const Mat& m) {
    Mat d;m.convertTo(d,CV_64F);
    return Matx33d(d.at<double>(0,0),d.at<double>(0,1),d.at<double>(0,2),
                   d.at<double>(1,0),d.at<double>(1,1),d.at<double>(1,2),
                   d.at<double>(2,0),d.at<double>(2,1),d.at<double>(2,2));
}
inline bool project(const Matx33d& h,Point2d p,Point2d& q) {
    const Vec3d v=h*Vec3d(p.x,p.y,1);
    if(!std::isfinite(v[2])||std::abs(v[2])<1e-8)return false;
    q={v[0]/v[2],v[1]/v[2]};return std::isfinite(q.x)&&std::isfinite(q.y);
}
inline double median(std::vector<double> a){if(a.empty())return -1;std::sort(a.begin(),a.end());return a[a.size()/2];}
struct Segment {Point2d a,b;};
struct Frame {
    bool valid=false;int originalLines=0;Size size;
    Matx33d H=Matx33d::eye(),inv=Matx33d::eye();
    std::vector<Point2f> points;Mat descriptors;std::vector<Segment> lines;
    bool toGround(Point2d p,Point2d& q)const {
        if(!valid)return false;
        Vec3d v=H*Vec3d(p.x,p.y,1);
        if(v[2]<0.13)return false;
        q={v[0]/v[2],v[1]/v[2]};
        return std::isfinite(q.x)&&std::isfinite(q.y)&&q.x>=0&&q.y>=0&&q.x<W&&q.y<W;
    }
};
struct Edge {
    int a,b,points=0,lines=0;
    double lineLength=0,ratio=0,error=-1,scale=0,angle=0,translation=0;
    bool accepted=false,used=false;std::string method,reason;
    Matx33d A=Matx33d::eye();
    std::vector<Point2d> pa,pb; // Original pixel locations, never fabricated.
    std::vector<std::pair<Segment,Segment>> linePairs;
};
struct Placement {
    bool active=false;int edges=0,points=0;double error=-1,scale=0,angle=0,translation=0;
    int poleCheckedEdges=0,poleCorroboratedEdges=0;double poleCheckError=-1;bool poleAdjusted=false;
    Matx33d sourceToWorld=Matx33d::eye();
};
struct Model {
    std::vector<Frame> frames;std::vector<Edge> edges;
    std::vector<int> ids;
    int rectifiedEdges=0,rawEdges=0,conflictingEdges=0,rotationRejected=0;
    bool ready=false;
    static Matx33d D(){return Matx33d(S,0,C,0,S,C,0,0,1);}
    static std::pair<int,double> support(const std::vector<Segment>& a,const std::vector<Segment>& b,const Matx33d& H,std::vector<std::pair<Segment,Segment>>* matches=nullptr){
        int count=0;double length=0;
        for(const auto& l:a){
            Point2d p,q;if(!project(H,l.a,p)||!project(H,l.b,q))continue;
            Point2d v=q-p;double len=norm(v);if(len<12)continue;v*=1/len;double best=0;const Segment* selected=nullptr;
            for(const auto& k:b){
                Point2d d=k.b-k.a;double lb=norm(d);if(lb<12)continue;d*=1/lb;
                if(std::abs(v.dot(d))<.985)continue;
                Point2d n(-d.y,d.x);
                if(std::max(std::abs((p-k.a).dot(n)),std::abs((q-k.a).dot(n)))>7)continue;
                double u=(p-k.a).dot(d),w=(q-k.a).dot(d);
                double ov=std::min(std::max(u,w),lb)-std::max(std::min(u,w),0.);
                if(ov>12&&ov>.4*std::min(len,lb)&&ov>best){best=ov;selected=&k;}
            }
            if(best>0){++count;length+=best;if(matches&&selected)matches->push_back({l,*selected});}
        }
        return {count,length};
    }
    Edge estimate(int i,int j,const std::vector<Point2f>& a,const std::vector<Point2f>& b,bool raw) {
        Edge e;e.a=i;e.b=j;e.method=raw?"verified_source_points":"rectified_points_and_lines";e.points=static_cast<int>(a.size());
        if(a.size()<10){e.reason="insufficient_points";return e;}
        Mat mask,aff;
        try{aff=estimateAffinePartial2D(a,b,mask,RANSAC,raw?6.:6.,4000,.999,10);}
        catch(const cv::Exception&){e.reason="similarity_exception";return e;}
        if(aff.empty()||mask.empty()){e.reason="no_ground_similarity";return e;}
        Mat m;aff.convertTo(m,CV_64F);e.A=Matx33d(m.at<double>(0,0),m.at<double>(0,1),m.at<double>(0,2),m.at<double>(1,0),m.at<double>(1,1),m.at<double>(1,2),0,0,1);
        e.scale=std::hypot(e.A(0,0),e.A(1,0));e.angle=std::atan2(e.A(1,0),e.A(0,0))*180/CV_PI;
        Point2d center;project(e.A,{C,C},center);e.translation=norm(center-Point2d(C,C))/S;
        std::vector<Point2f> ia,ib;std::vector<double> errors;
        for(size_t k=0;k<a.size();++k)if(mask.at<uchar>(static_cast<int>(k))){
            Point2d x,y,p; if(!project(frames[i].inv,a[k],x)||!project(frames[j].inv,b[k],y)||!project(e.A,a[k],p))continue;
            ia.push_back(a[k]);ib.push_back(b[k]);e.pa.push_back(x);e.pb.push_back(y);errors.push_back(norm(p-Point2d(b[k])));
        }
        e.ratio=double(ia.size())/a.size();e.error=median(errors);
        if(ia.size()<10||e.ratio<.28||e.error>5.){e.reason="poor_ground_consensus";return e;}
        if(e.scale<.40||e.scale>2.5||std::abs(e.angle)>20||e.translation>.85){e.reason="inconsistent_with_capture_pose";return e;}
        std::vector<Point2f> hull;convexHull(ia,hull);
        if(hull.size()<3||contourArea(hull)<150){e.reason="clustered_ground_points";return e;}
        convexHull(ib,hull);if(hull.size()<3||contourArea(hull)<100){e.reason="clustered_reference_points";return e;}
        std::vector<std::pair<Segment,Segment>> lp;
        auto l=support(frames[i].lines,frames[j].lines,e.A,&lp);auto r=support(frames[j].lines,frames[i].lines,e.A.inv());
        // Both directions may see different visible portions of a physical line.
        e.lines=std::max(l.first,r.first);e.lineLength=std::max(l.second,r.second);
        // Independently verified source matches may anchor very sparse flooring,
        // but a new rectified match must have structural support.
        if(e.lines<3||e.lineLength<45){
            if(!raw||ia.size()<14||e.ratio<.72||e.error>3.5){e.reason="insufficient_line_support";return e;}
        }
        for(const auto& pair:lp){
            Segment a,b;if(project(frames[i].inv,pair.first.a,a.a)&&project(frames[i].inv,pair.first.b,a.b)&&
                project(frames[j].inv,pair.second.a,b.a)&&project(frames[j].inv,pair.second.b,b.b))e.linePairs.push_back({a,b});
        }
        e.accepted=true;e.reason="verified_ground_geometry";return e;
    }
    void prepare(const std::vector<Mat>& images,const std::vector<int>& labels,const std::vector<float>& calibration,
                 const Mat& expected,const std::function<void(const std::string&)>& report){
        ids=labels;frames.resize(images.size());if(labels.size()!=28||images.size()!=28)return;
        auto lsd=createLineSegmentDetector(LSD_REFINE_STD);
        auto sift=SIFT::create(3500,3,.007);
        const bool calibrate=calibration.size()==images.size()*10;
        for(size_t i=0;i<images.size();++i){
            auto& f=frames[i];f.size=images[i].size();
            Mat gray;cvtColor(images[i],gray,COLOR_BGR2GRAY);std::vector<Vec4f> rawLines;lsd->detect(gray,rawLines);
            for(auto l:rawLines)if(norm(Point2f(l[2]-l[0],l[3]-l[1]))>45)++f.originalLines;
            if(!calibrate||ids[i]>18)continue;
            double focal=calibration[i*10+9]*std::max(gray.rows,gray.cols);
            if(focal<.35*std::max(gray.rows,gray.cols)||focal>2.*std::max(gray.rows,gray.cols))continue;
            Matx33d R;for(int k=0;k<9;++k)R.val[k]=calibration[i*10+k];
            R=R*Matx33d(1,0,0,0,-1,0,0,0,-1);
            Matx33d K(focal,0,gray.cols*.5,0,focal,gray.rows*.5,0,0,1);
            Matx33d P=R*K.inv();
            f.H=D()*Matx33d(1,0,0,0,1,0,0,0,-1)*P;f.inv=f.H.inv();
            Mat mask(gray.size(),CV_8U);
            for(int y=0;y<gray.rows;++y){uchar* p=mask.ptr<uchar>(y);for(int x=0;x<gray.cols;++x)
                p[x]=(P(2,0)*x+P(2,1)*y+P(2,2)<-.13)?255:0;}
            Mat rect,valid;warpPerspective(gray,rect,Mat(f.H),Size(W,W));warpPerspective(mask,valid,Mat(f.H),Size(W,W),INTER_NEAREST);
            erode(valid,valid,getStructuringElement(MORPH_RECT,Size(13,13)));rect.setTo(0,valid==0);
            if(countNonZero(valid)<1000)continue;
            std::vector<KeyPoint> kp;sift->detectAndCompute(rect,valid,kp,f.descriptors);for(auto k:kp)f.points.push_back(k.pt);
            std::vector<Vec4f> lines;lsd->detect(rect,lines);
            auto inside=[&](Point2d p){int x=static_cast<int>(p.x),y=static_cast<int>(p.y);return x>=0&&x<W&&y>=0&&y<W&&valid.at<uchar>(y,x)>0;};
            for(auto l:lines){Point2d a(l[0],l[1]),b(l[2],l[3]);if(norm(a-b)>22&&inside(a)&&inside(b)&&inside((a+b)*.5))f.lines.push_back({a,b});}
            f.valid=f.points.size()>=10;
        }
        if(!calibrate)return;
        report("OpenCV: matching structural lines and rectified ground features");
        BFMatcher bf(NORM_L2);
        for(int i=0;i<static_cast<int>(frames.size());++i)for(int j=i+1;j<static_cast<int>(frames.size());++j){
            const auto& a=frames[i];const auto& b=frames[j];
            if(!a.valid||!b.valid||(ids[i]>8&&ids[j]>8)||(!expected.empty()&&!expected.at<uchar>(i,j)))continue;
            try{
                std::vector<std::vector<DMatch>> ab,ba;bf.knnMatch(a.descriptors,b.descriptors,ab,2);bf.knnMatch(b.descriptors,a.descriptors,ba,2);
                std::vector<int> back(b.points.size(),-1);
                for(const auto& x:ba)if(x.size()==2&&x[0].distance<.85*x[1].distance)back[x[0].queryIdx]=x[0].trainIdx;
                std::vector<Point2f> p,q;
                for(const auto& x:ab)if(x.size()==2&&x[0].distance<.85*x[1].distance&&back[x[0].trainIdx]==x[0].queryIdx){
                    auto u=a.points[x[0].queryIdx],v=b.points[x[0].trainIdx];if(norm(u-v)<1.4*S){p.push_back(u);q.push_back(v);}
                }
                Edge e=estimate(i,j,p,q,false);if(e.accepted)++rectifiedEdges;edges.push_back(std::move(e));
            }catch(const cv::Exception&){continue;}
        }
        ready=true;
        for(auto& f:frames){f.descriptors.release();f.points.clear();}
        report("OpenCV: "+std::to_string(rectifiedEdges)+" independent, line-supported ground connections");
    }
    // Evaluate and supplement the actual verified SIFT graph BEFORE rotation
    // estimation. A ground translation is not a camera rotation: do not add
    // these projective matches to OpenCV's rotation-only bundle adjuster.
    void addVerified(const std::vector<GeometricLink>& links) {
        if(!ready)return;
        edges.erase(std::remove_if(edges.begin(),edges.end(),[](const Edge& e){return e.method=="verified_source_points";}),edges.end());
        rawEdges=0;conflictingEdges=0;rotationRejected=0;
        const int n=static_cast<int>(frames.size());
        std::vector<std::vector<GeometricLink>> groups(n*n);
        for(const auto& l:links)if(l.a>=0&&l.b>=0&&l.a<n&&l.b<n&&std::min(ids[l.a],ids[l.b])<=8&&frames[l.a].valid&&frames[l.b].valid)groups[l.a*n+l.b].push_back(l);
        for(int i=0;i<n;++i)for(int j=i+1;j<n;++j){
            if(groups[i*n+j].empty())continue;
            std::vector<Point2f> p,q;
            for(auto l:groups[i*n+j]){Point2d x,y;if(frames[i].toGround(l.p,x)&&frames[j].toGround(l.q,y)){p.emplace_back(x);q.emplace_back(y);}}
            Edge e=estimate(i,j,p,q,true);
            if(e.accepted){
                // Independent rectified edge must agree on the actual overlap.
                for(const auto& r:edges)if(r.accepted&&r.a==i&&r.b==j&&r.method=="rectified_points_and_lines"){
                    std::vector<double> residual;
                    for(auto x:p){Point2d a,b;if(project(e.A,x,a)&&project(r.A,x,b))residual.push_back(norm(a-b));}
                    if(median(residual)>15){e.accepted=false;e.reason="conflicts_with_independent_line_match";++conflictingEdges;}
                }
            }
            if(e.accepted)++rawEdges;edges.push_back(std::move(e));
        }
    }
    void save(const std::string& path,const std::vector<Placement>& placed={})const{
        std::ofstream f(path);f<<"{\"method\":\"sensor-rectified line and point ground graph\",\"calibrationAvailable\":"<<(ready?"true":"false")
            <<",\"rotationalEdgesRejected\":"<<rotationRejected<<",\"rectifiedAcceptedEdges\":"<<rectifiedEdges<<",\"sourceAcceptedEdges\":"<<rawEdges<<",\"conflictingSourceEdges\":"<<conflictingEdges<<",\"frames\":[";
        for(size_t i=0;i<frames.size();++i){if(i)f<<",";const auto& a=frames[i];f<<"{\"inputIndex\":"<<i<<",\"targetId\":"<<(ids.size()==frames.size()?ids[i]:-1)<<",\"sourceLines\":"<<a.originalLines<<",\"rectifiedLines\":"<<a.lines.size();
            if(i<placed.size()){const auto& p=placed[i];f<<",\"planeApplied\":"<<(p.active?"true":"false")<<",\"supportEdges\":"<<p.edges<<",\"supportPoints\":"<<p.points<<",\"medianGroundError\":"<<p.error<<",\"scale\":"<<p.scale<<",\"rotationDeg\":"<<p.angle<<",\"translation\":"<<p.translation<<",\"poleCheckedEdges\":"<<p.poleCheckedEdges<<",\"poleCorroboratedEdges\":"<<p.poleCorroboratedEdges<<",\"poleCheckError\":"<<p.poleCheckError<<",\"poleAdjusted\":"<<(p.poleAdjusted?"true":"false");}f<<"}";}
        f<<"],\"edges\":[";
        for(size_t i=0;i<edges.size();++i){if(i)f<<",";const auto& e=edges[i];f<<"{\"a\":"<<e.a<<",\"b\":"<<e.b<<",\"method\":\""<<e.method<<"\",\"accepted\":"<<(e.accepted?"true":"false")<<",\"used\":"<<(e.used?"true":"false")<<",\"reason\":\""<<e.reason<<"\",\"candidatePoints\":"<<e.points<<",\"inliers\":"<<e.pa.size()<<",\"linePairsUsedAsConstraints\":"<<e.linePairs.size()<<",\"lineSupports\":"<<e.lines<<",\"lineOverlapPx\":"<<e.lineLength<<",\"relativeScale\":"<<e.scale<<",\"angleDeg\":"<<e.angle<<",\"translation\":"<<e.translation<<",\"medianRectifiedErrorPx\":"<<e.error<<"}";}
        f<<"]}";
    }
    // Joint ground-plane solve. Middle-ring points are in the final OpenCV
    // virtual camera frame; lower/floor unknowns each have a single similarity
    // on the physical plane, with robust edge and point weighting.
    std::vector<Placement> solve(const std::vector<cv::detail::CameraParams>& cameras,const std::vector<int>& included,
                                 const std::vector<Vec3d>& sensor,const std::function<void(const std::string&)>& report){
        const int n=static_cast<int>(frames.size());std::vector<Placement> placed(n);
        if(!ready||included.size()!=frames.size()||sensor.size()!=frames.size())return placed;
        std::vector<int> ci(n,-1),var(n,-1);for(int k=0;k<n;++k)ci[included[k]]=k;
        int nv=0;double cosine=0,sine=0;
        for(int i=0;i<n;++i){
            if(ids[i]<=8)var[i]=nv++;
            if(ids[i]>=9&&ids[i]<=18){const Vec3d d=mat33(cameras[ci[i]].R)*Vec3d(0,0,1),a=sensor[i];cosine+=a[0]*d[0]+a[1]*d[2];sine+=a[1]*d[0]-a[0]*d[2];}
        }
        const double mag=std::hypot(cosine,sine);if(mag<5||nv!=9)return placed;
        const double c=cosine/mag,s=sine/mag;
        Matx33d orient(c,s,0,-s,c,0,0,0,1),Dinv=D().inv();
        std::vector<Matx33d> H(n);
        for(int i=0;i<n;++i)if(var[i]<0){const auto& cam=cameras[ci[i]];H[i]=Matx33d(1,0,0,0,0,1,0,1,0)*mat33(cam.R)*mat33(cam.K()).inv();}
        auto coord=[&](int i,Point2d pixel,Point2d& p){
            if(var[i]>=0){Point2d q;if(!frames[i].toGround(pixel,q))return false;return project(orient*Dinv,q,p);}
            Vec3d v=H[i]*Vec3d(pixel.x,pixel.y,1);if(v[2]<.13)return false;
            p={v[0]/v[2],v[1]/v[2]};return std::isfinite(p.x)&&std::isfinite(p.y)&&norm(p)<4.;
        };
        struct Observation {int a,b,edge;Point2d p,q;double weight;};
        std::vector<Observation> obs;std::vector<int> supportCount(edges.size(),0);
        struct LineObservation {int a,b,edge;Segment p,q;double weight;};
        std::vector<LineObservation> lineObs;
        for(size_t k=0;k<edges.size();++k){auto& e=edges[k];e.used=false;if(!e.accepted)continue;
            const double weight=(e.method=="rectified_points_and_lines"?1.6:1.)*(ids[e.a]>8||ids[e.b]>8?2.:1.)/std::sqrt(std::max<size_t>(1,e.pa.size()));
            for(size_t t=0;t<e.pa.size();++t){Point2d p,q;if(coord(e.a,e.pa[t],p)&&coord(e.b,e.pb[t],q)){obs.push_back({e.a,e.b,static_cast<int>(k),p,q,weight});++supportCount[k];}}
            for(const auto& l:e.linePairs){Segment p,q;if(coord(e.a,l.first.a,p.a)&&coord(e.a,l.first.b,p.b)&&coord(e.b,l.second.a,q.a)&&coord(e.b,l.second.b,q.b))lineObs.push_back({e.a,e.b,static_cast<int>(k),p,q,weight*.65});}
        }
        std::vector<uchar> allowed(edges.size(),0);
        for(size_t k=0;k<edges.size();++k)allowed[k]=supportCount[k]>=8;
        std::vector<uchar> connected(n,0);
        auto connect=[&](){for(int i=0;i<n;++i)connected[i]=ids[i]>=9&&ids[i]<=18;
            for(int pass=0;pass<n;++pass)for(size_t k=0;k<edges.size();++k)if(allowed[k]){auto& e=edges[k];if(connected[e.a]||connected[e.b])connected[e.a]=connected[e.b]=1;}};
        const int dim=4*nv;Mat x=Mat::zeros(dim,1,CV_64F);
        for(int i=0;i<nv;++i)x.at<double>(4*i)=.65;
        auto apply=[&](int i,Point2d p){if(var[i]<0)return p;int k=var[i]*4;const double a=x.at<double>(k),b=x.at<double>(k+1);return Point2d(a*p.x-b*p.y+x.at<double>(k+2),b*p.x+a*p.y+x.at<double>(k+3));};
        auto optimize=[&](){
            connect();
            for(int pass=0;pass<7;++pass){
                Mat A=Mat::zeros(dim,dim,CV_64F),B=Mat::zeros(dim,1,CV_64F);
                auto row=[&](const std::vector<std::pair<int,double>>& v,double target,double weight){
                    for(auto a:v){B.at<double>(a.first)+=weight*a.second*target;for(auto b:v)A.at<double>(a.first,b.first)+=weight*a.second*b.second;}
                };
                for(int i=0;i<nv;++i)for(int k=0;k<4;++k)row({{i*4+k,1.}},k==0?.65:0.,.04);
                for(const auto& o:obs)if(allowed[o.edge]&&connected[o.a]&&connected[o.b]){
                    const double delta=norm(apply(o.a,o.p)-apply(o.b,o.q));
                    const double robust=pass?std::min(1.,.035/std::max(delta,1e-7)):1.;
                    for(int axis=0;axis<2;++axis){
                        std::vector<std::pair<int,double>> v;double target=0;
                        auto add=[&](int i,Point2d p,double sign){if(var[i]<0){target-=sign*(axis?p.y:p.x);return;}int k=var[i]*4;
                            v.emplace_back(k,sign*(axis?p.y:p.x));v.emplace_back(k+1,sign*(axis?p.x:-p.y));v.emplace_back(k+2+axis,sign);};
                        add(o.a,o.p,1);add(o.b,o.q,-1);row(v,target,o.weight*robust);
                    }
                }
                // A line constrains perpendicular displacement, not endpoint identity.
                // Iteratively estimate its normal from the current joint plane.
                for(const auto& l:lineObs)if(allowed[l.edge]&&connected[l.a]&&connected[l.b]){
                    auto side=[&](int i,int j,Segment p,Segment q){
                        Point2d d=apply(j,q.b)-apply(j,q.a);double length=norm(d);if(length<.03)return;
                        Point2d normal(-d.y/length,d.x/length);
                        for(Point2d point:{p.a,p.b}){
                            double delta=std::abs(normal.dot(apply(i,point)-apply(j,q.a)));
                            if(pass&&delta>.14)continue;
                            std::vector<std::pair<int,double>> v;double target=0;
                            auto add=[&](int id,Point2d x,double sign){
                                if(var[id]<0){target-=sign*normal.dot(x);return;}int k=4*var[id];
                                v.emplace_back(k,sign*(normal.x*x.x+normal.y*x.y));
                                v.emplace_back(k+1,sign*(-normal.x*x.y+normal.y*x.x));
                                v.emplace_back(k+2,sign*normal.x);v.emplace_back(k+3,sign*normal.y);
                            };
                            add(i,point,1);add(j,q.a,-1);row(v,target,l.weight*std::min(1.,.035/std::max(delta,1e-7)));
                        }
                    };
                    side(l.a,l.b,l.p,l.q);side(l.b,l.a,l.q,l.p);
                }
                if(!cv::solve(A,B,x,DECOMP_CHOLESKY))return false;
            }return true;
        };
        if(!optimize())return placed;
        // Multi-view consistency: reject the weakest inconsistent edge, then
        // recompute the whole plane, rather than bending toward that edge.
        for(int pass=0;pass<5;++pass){
            std::vector<std::vector<double>> errors(edges.size());
            for(auto& o:obs)if(allowed[o.edge]&&connected[o.a]&&connected[o.b])errors[o.edge].push_back(norm(apply(o.a,o.p)-apply(o.b,o.q)));
            int worst=-1;double worstScore=0;
            for(size_t k=0;k<edges.size();++k)if(allowed[k]&&!errors[k].empty()){
                double err=median(errors[k]);double score=err/(edges[k].method=="rectified_points_and_lines"?1.4:1.);
                if(err>.085&&score>worstScore){worstScore=score;worst=static_cast<int>(k);}
            }
            if(worst<0)break;
            allowed[worst]=0;edges[worst].reason="rejected_by_joint_ground_consistency";
            if(!optimize())return placed;
        }
        std::vector<std::vector<double>> residual(n);
        for(auto& o:obs)if(allowed[o.edge]&&connected[o.a]&&connected[o.b]){
            double error=norm(apply(o.a,o.p)-apply(o.b,o.q));residual[o.a].push_back(error);residual[o.b].push_back(error);
        }
        for(size_t k=0;k<edges.size();++k)if(allowed[k]&&connected[edges[k].a]&&connected[edges[k].b]){edges[k].used=true;++placed[edges[k].a].edges;++placed[edges[k].b].edges;}
        int accepted=0;
        for(int i=0;i<n;++i)if(var[i]>=0&&connected[i]){
            auto& p=placed[i];p.points=static_cast<int>(residual[i].size());p.error=median(residual[i]);int k=var[i]*4;
            double a=x.at<double>(k),b=x.at<double>(k+1),tx=x.at<double>(k+2),ty=x.at<double>(k+3);
            p.scale=std::hypot(a,b);p.angle=std::atan2(b,a)*180/CV_PI;p.translation=std::hypot(tx,ty);
            if(p.points<12||p.error<0||p.error>.085||p.scale<.25||p.scale>2.5||std::abs(p.angle)>30||p.translation>1.0)continue;
            p.sourceToWorld=Matx33d(a,-b,tx,b,a,ty,0,0,1)*orient*Dinv*frames[i].H;p.active=true;++accepted;
        }
        // A pole with only one accepted edge is unusually vulnerable to a
        // repeated tile pattern. Check other verified source matches in the
        // already-fixed world plane, then permit a SMALL floor-only correction
        // only if a second, independent ring neighbour corroborates it.
        for(int floor=0;floor<n;++floor)if(ids[floor]==0&&placed[floor].active){
            auto& p=placed[floor];
            struct Check{int neighbor;bool used;std::vector<Point2f> a,b;double before;};
            std::vector<Check> checks;
            std::vector<double> heldOut;
            for(const auto& e:edges){
                if(e.a!=floor&&e.b!=floor)continue;
                if(e.method!="verified_source_points"&&!e.used)continue;
                const int other=e.a==floor?e.b:e.a;
                if(ids[other]<1||ids[other]>8||!placed[other].active)continue;
                if(!e.used&&(e.reason!="insufficient_line_support"||e.pa.size()<12||e.ratio<.72||e.error>2.5))continue;
                Check check{other,e.used,{},{},-1};std::vector<double> error;
                for(size_t j=0;j<e.pa.size();++j){
                    Point2d x,y;const auto a=e.a==floor?e.pa[j]:e.pb[j],b=e.a==floor?e.pb[j]:e.pa[j];
                    if(!project(p.sourceToWorld,a,x)||!project(placed[other].sourceToWorld,b,y))continue;
                    if(norm(x)>3.||norm(y)>3.)continue;
                    check.a.emplace_back(x);check.b.emplace_back(y);error.push_back(norm(x-y));
                }
                if(error.size()<12)continue;
                check.before=median(error);
                if(!e.used){++p.poleCheckedEdges;heldOut.push_back(check.before);}
                if(check.before>.085)continue;
                if(!e.used)++p.poleCorroboratedEdges;
                checks.push_back(std::move(check));
            }
            p.poleCheckError=median(heldOut);
            std::vector<int> neighbors;std::vector<Point2f> a,b;
            for(auto& k:checks){
                if(std::find(neighbors.begin(),neighbors.end(),k.neighbor)==neighbors.end())neighbors.push_back(k.neighbor);
                a.insert(a.end(),k.a.begin(),k.a.end());b.insert(b.end(),k.b.begin(),k.b.end());
            }
            if(neighbors.size()<2)continue;
            Mat inliers,aff;
            try{aff=estimateAffinePartial2D(a,b,inliers,RANSAC,.045,1500,.995,10);}catch(const cv::Exception&){continue;}
            if(aff.empty())continue;
            Mat m;aff.convertTo(m,CV_64F);
            Matx33d T(m.at<double>(0,0),m.at<double>(0,1),m.at<double>(0,2),m.at<double>(1,0),m.at<double>(1,1),m.at<double>(1,2),0,0,1);
            const double sc=std::hypot(T(0,0),T(1,0)),rot=std::atan2(T(1,0),T(0,0))*180/CV_PI;
            if(sc<.85||sc>1.15||std::abs(rot)>8||std::hypot(T(0,2),T(1,2))>.12)continue;
            double before=0,after=0;bool valid=true;
            for(const auto& k:checks){
                std::vector<double> errors;int good=0;
                for(size_t j=0;j<k.a.size();++j){Point2d q;if(project(T,k.a[j],q)){double e=norm(q-Point2d(k.b[j]));errors.push_back(e);if(e<.055)++good;}}
                double v=median(errors);before+=k.before;after+=v;
                if(good<6||v<0||v>k.before+.009||v>.055){valid=false;break;}
            }
            if(valid&&after+.003<before){
                p.sourceToWorld=T*p.sourceToWorld;p.poleAdjusted=true;
                p.angle+=rot;p.scale*=sc;
                report("OpenCV: floor pole placement refined against independent neighboring images");
            }
        }
        report("OpenCV: joint line-supported ground placement verified for "+std::to_string(accepted)+"/9 lower/pole photographs");
        return placed;
    }
};
} // namespace ground

