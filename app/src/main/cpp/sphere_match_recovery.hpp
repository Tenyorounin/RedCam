#pragma once
// Recovery only after the unmodified image-only graph fails. Sensor
// calibration predicts WHERE to search; every recovered edge is fitted from
// independently tracked, real image corners, not a sensor-generated match.
namespace match_recovery {
struct Track {int a=-1,b=-1;float correlation=0;};
struct Edge {int a=-1,b=-1;std::vector<Track> tracks;cv::Mat H;std::vector<uchar> inliers;int held=0,heldGood=0;bool corroborated=false;};
struct Data {
    std::vector<std::vector<cv::Point2f>> points;
    std::vector<Edge> edges;
};
struct Frame {
    cv::Mat gray;
    cv::Matx33d K,R;
    cv::Size original;
    cv::Point2f full(cv::Point2f p)const{
        return {(p.x+.5f)*original.width/gray.cols-.5f,(p.y+.5f)*original.height/gray.rows-.5f};
    }
};
static bool project(const cv::Matx33d& h,cv::Point2f p,cv::Point2f& q){
    auto v=h*cv::Vec3d(p.x,p.y,1);
    if(!std::isfinite(v[2])||v[2]<=1e-7)return false;
    q=cv::Point2f(float(v[0]/v[2]),float(v[1]/v[2]));
    return std::isfinite(q.x)&&std::isfinite(q.y);
}
static bool inside(const cv::Mat& m,cv::Point2f p,int margin){
    return p.x>=margin&&p.y>=margin&&p.x<m.cols-margin-1&&p.y<m.rows-margin-1&&m.at<uchar>(cvRound(p.y),cvRound(p.x))!=0;
}
static cv::Matx33d matrix(const cv::Mat& m){
    cv::Mat d;m.convertTo(d,CV_64F);cv::Matx33d r;
    for(int i=0;i<9;++i)r.val[i]=d.at<double>(i/3,i%3);
    return r;
}
static double error(const cv::Matx33d& h,const cv::Matx33d& inv,cv::Point2f p,cv::Point2f q){
    // Unlike a camera ray, a centered homography may have either global
    // sign. The fitted matrices are normalized consistently below.
    auto a=h*cv::Vec3d(p.x,p.y,1),b=inv*cv::Vec3d(q.x,q.y,1);
    if(std::abs(a[2])<1e-8||std::abs(b[2])<1e-8)return 1e9;
    return std::max(cv::norm(cv::Point2d(a[0]/a[2],a[1]/a[2])-cv::Point2d(q)),
                    cv::norm(cv::Point2d(b[0]/b[2],b[1]/b[2])-cv::Point2d(p)));
}
struct Candidate {cv::Point2f p,q;float corr;};
static std::vector<Candidate> track(const Frame& a,const Frame& b){
    const auto h=b.K*b.R.t()*a.R*a.K.inv();
    cv::Mat warped,valid;
    cv::warpPerspective(b.gray,warped,cv::Mat(h),a.gray.size(),cv::INTER_LINEAR|cv::WARP_INVERSE_MAP);
    cv::Mat white(b.gray.size(),CV_8U,cv::Scalar(255));
    cv::warpPerspective(white,valid,cv::Mat(h),a.gray.size(),cv::INTER_NEAREST|cv::WARP_INVERSE_MAP);
    for(int y=0;y<valid.rows;++y){auto* v=valid.ptr<uchar>(y);for(int x=0;x<valid.cols;++x)
        if(h(2,0)*x+h(2,1)*y+h(2,2)<=1e-7)v[x]=0;}
    cv::erode(valid,valid,cv::getStructuringElement(cv::MORPH_RECT,cv::Size(33,33)),cv::Point(-1,-1),1,cv::BORDER_CONSTANT,cv::Scalar(0));
    if(cv::countNonZero(valid)<1800)return {};
    // The phone pose may be several degrees off; real overlap can be
    // outside the nominal footprint. Search the surrounding A pixels but
    // require every B endpoint to lie inside its actual source footprint.
    cv::Mat searchable;cv::dilate(valid,searchable,cv::getStructuringElement(cv::MORPH_RECT,cv::Size(151,151)));
    std::vector<cv::Point2f> p;
    cv::goodFeaturesToTrack(a.gray,p,320,.002,11,searchable,5,false);
    if(p.size()<18)return {};
    std::vector<Candidate> out;
    auto refine=[&](const std::vector<cv::Point2f>& p,std::vector<cv::Point2f> q,bool seeded){
    if(p.empty())return;
    std::vector<cv::Point2f> back;
    std::vector<uchar> ok,rev;std::vector<float> errors,reverseErrors;
    cv::calcOpticalFlowPyrLK(a.gray,warped,p,q,ok,errors,cv::Size(31,31),3,
        cv::TermCriteria(cv::TermCriteria::COUNT|cv::TermCriteria::EPS,35,.015),seeded?cv::OPTFLOW_USE_INITIAL_FLOW:0);
    for(size_t k=0;k<q.size();++k)if(!ok[k]||!std::isfinite(q[k].x)||!std::isfinite(q[k].y)){ok[k]=0;q[k]=p[k];}
    if(seeded)back=p;
    cv::calcOpticalFlowPyrLK(warped,a.gray,q,back,rev,reverseErrors,cv::Size(31,31),3,
        cv::TermCriteria(cv::TermCriteria::COUNT|cv::TermCriteria::EPS,35,.015),seeded?cv::OPTFLOW_USE_INITIAL_FLOW:0);
    for(size_t k=0;k<p.size();++k){
        if(!ok[k]||!rev[k]||cv::norm(p[k]-back[k])>1.25||cv::norm(p[k]-q[k])>142||
           p[k].x<12||p[k].y<12||p[k].x>=a.gray.cols-13||p[k].y>=a.gray.rows-13||!inside(valid,q[k],24))continue;
        cv::Point2f rawB;if(!project(h,q[k],rawB))continue;
        if(rawB.x<9||rawB.y<9||rawB.x>=b.gray.cols-10||rawB.y>=b.gray.rows-10)continue;
        cv::Mat patch,other;cv::getRectSubPix(a.gray,cv::Size(19,19),p[k],patch,CV_32F);
        cv::getRectSubPix(warped,cv::Size(19,19),q[k],other,CV_32F);
        cv::Scalar m,s,n,t;cv::meanStdDev(patch,m,s);cv::meanStdDev(other,n,t);
        if(s[0]<3.5||t[0]<3.5)continue;
        cv::Mat scores;cv::matchTemplate(other,patch,scores,cv::TM_CCOEFF_NORMED);
        float corr=scores.at<float>(0,0);if(!std::isfinite(corr)||corr<.76)continue;
        // Reject periodic textures and aperture ambiguity: an adjacent
        // alternate patch must not explain the observed corner equally well.
        cv::Mat search;cv::getRectSubPix(warped,cv::Size(43,43),q[k],search,CV_32F);
        cv::matchTemplate(search,patch,scores,cv::TM_CCOEFF_NORMED);
        double peak;cv::Point best;cv::minMaxLoc(scores,nullptr,&peak,nullptr,&best);
        if(cv::norm(best-cv::Point(12,12))>2.5||peak<.76)continue;
        int x0=std::max(0,best.x-4),x1=std::min(scores.cols,best.x+5);
        int y0=std::max(0,best.y-4),y1=std::min(scores.rows,best.y+5);
        scores(cv::Rect(x0,y0,x1-x0,y1-y0)).setTo(-1);
        double rival;cv::minMaxLoc(scores,nullptr,&rival);
        if(peak-rival<.035)continue;
        auto x=a.full(p[k]),y=b.full(rawB);
        // Both coordinates are measured image points, and distinct tracks
        // must have distinct spatial support in BOTH photographs.
        bool distinct=true;for(auto& v:out)if(cv::norm(v.p-x)<7||cv::norm(v.q-y)<7){distinct=false;break;}
        if(distinct)out.push_back({x,y,corr});
    }
    };
    std::vector<cv::Point2f> direct;
    for(auto x:p)if(inside(valid,x,24))direct.push_back(x);
    refine(direct,{},false);
    // If rotation error/parallax put the true corner outside the local
    // optical-flow basin, search a larger rectified neighborhood at half
    // scale. A distinctive coarse patch only seeds subpixel refinement.
    if(out.size()<32){
        cv::Mat smallA,smallB,smallValid;
        cv::resize(a.gray,smallA,cv::Size(),.5,.5,cv::INTER_AREA);
        cv::resize(warped,smallB,smallA.size(),0,0,cv::INTER_AREA);
        cv::resize(valid,smallValid,smallA.size(),0,0,cv::INTER_NEAREST);
        std::vector<cv::Point2f> guessP,guessQ;
        for(auto x:p){
            bool already=false;for(const auto& t:out)if(cv::norm(t.p-a.full(x))<7){already=true;break;}
            if(already)continue;
            const cv::Point2f u((x.x+.5f)*.5f-.5f,(x.y+.5f)*.5f-.5f);
            if(u.x<7||u.y<7||u.x>=smallA.cols-8||u.y>=smallA.rows-8)continue;
            cv::Mat patch,search,scores;
            cv::getRectSubPix(smallA,cv::Size(13,13),u,patch,CV_32F);
            // Clipped search windows are essential at narrow image edges.
            // Invalid/padded pixels never qualify as a candidate template.
            const int radius=70,half=6,ux=cvRound(u.x),uy=cvRound(u.y);
            const int lx=std::max(0,ux-radius-half),ly=std::max(0,uy-radius-half);
            const int rx=std::min(smallB.cols,ux+radius+half+1),ry=std::min(smallB.rows,uy+radius+half+1);
            if(rx-lx<13||ry-ly<13)continue;
            smallB(cv::Rect(lx,ly,rx-lx,ry-ly)).convertTo(search,CV_32F);
            cv::Scalar avg,sd;cv::meanStdDev(patch,avg,sd);if(sd[0]<3.5)continue;
            cv::matchTemplate(search,patch,scores,cv::TM_CCOEFF_NORMED);
            for(int yy=0;yy<scores.rows;++yy){float* row=scores.ptr<float>(yy);for(int xx=0;xx<scores.cols;++xx)
                if(!smallValid.at<uchar>(ly+yy+half,lx+xx+half))row[xx]=-1;}
            double peak;cv::Point best;cv::minMaxLoc(scores,nullptr,&peak,nullptr,&best);
            if(!std::isfinite(peak)||peak<.70)continue;
            int x0=std::max(0,best.x-4),x1=std::min(scores.cols,best.x+5);
            int y0=std::max(0,best.y-4),y1=std::min(scores.rows,best.y+5);
            scores(cv::Rect(x0,y0,x1-x0,y1-y0)).setTo(-1);
            double rival;cv::minMaxLoc(scores,nullptr,&rival);if(peak-rival<.045)continue;
            cv::Point2f v(float((lx+best.x+half+.5)*2-.5),float((ly+best.y+half+.5)*2-.5));
            if(!inside(valid,v,24))continue;
            guessP.push_back(x);guessQ.push_back(v);
        }
        refine(guessP,guessQ,true);
    }
    return out;
}
static bool fit(const std::vector<Candidate>& tracks,const Frame& a,const Frame& b,Edge& e){
    if(tracks.size()<18)return false;
    std::vector<cv::Point2f> p,q,trainP,trainQ;
    const cv::Point2f ca(a.original.width*.5f,a.original.height*.5f),cb(b.original.width*.5f,b.original.height*.5f);
    for(size_t k=0;k<tracks.size();++k){
        p.push_back(tracks[k].p-ca);q.push_back(tracks[k].q-cb);
        // Interleaved spatially distributed corner order, not a second fit
        // to the exact same points used to estimate the transform.
        if(k%3!=1){trainP.push_back(p.back());trainQ.push_back(q.back());}
    }
    cv::Mat mask;
    cv::Mat H=cv::findHomography(trainP,trainQ,cv::RANSAC,4.0,mask,2500,.995);
    if(H.empty()||!cv::checkRange(H))return false;
    auto h=matrix(H);cv::Mat invMat;if(cv::invert(H,invMat,cv::DECOMP_LU)==0)return false;
    auto inv=matrix(invMat);
    int trained=0;
    for(size_t k=0;k<p.size();++k){
        double err=error(h,inv,p[k],q[k]);
        if(k%3==1){++e.held;if(err<=5)++e.heldGood;}
        else if(err<=5)++trained;
    }
    if(trained<12||e.heldGood<5||e.heldGood<.65*e.held)return false;
    H=cv::findHomography(p,q,cv::RANSAC,4.0,mask,2500,.995);
    if(H.empty()||!cv::checkRange(H)||cv::invert(H,invMat,cv::DECOMP_LU)==0)return false;
    h=matrix(H);inv=matrix(invMat);
    std::vector<cv::Point2f> pa,pb;std::vector<double> errs;
    e.inliers.assign(p.size(),0);
    for(size_t k=0;k<p.size();++k){
        if(!mask.at<uchar>(int(k)))continue;
        double err=error(h,inv,p[k],q[k]);if(err>5)continue;
        e.inliers[k]=1;pa.push_back(p[k]);pb.push_back(q[k]);errs.push_back(err);
    }
    if(pa.size()<16||pa.size()<.60*p.size())return false;
    std::vector<cv::Point2f> hullA,hullB;cv::convexHull(pa,hullA);cv::convexHull(pb,hullB);
    if(std::abs(cv::contourArea(hullA))<.002*a.original.area()||
       std::abs(cv::contourArea(hullB))<.002*b.original.area())return false;
    // Do not accept a strong but physically impossible extrapolation from
    // a repeated tile or a single long edge. Compare the fitted rotation
    // seed with the recorded relative attitude at distributed real rays.
    cv::Matx33d ka(a.K(0,0)*a.original.width/a.gray.cols,0,0,0,a.K(1,1)*a.original.height/a.gray.rows,0,0,0,1);
    cv::Matx33d kb(b.K(0,0)*b.original.width/b.gray.cols,0,0,0,b.K(1,1)*b.original.height/b.gray.rows,0,0,0,1);
    const auto prior=kb*b.R.t()*a.R*ka.inv();
    int plausible=0;
    for(size_t k=0;k<pa.size();++k){
        cv::Point2f predicted;
        if(project(prior,pa[k],predicted)&&cv::norm(predicted-pb[k])<240)++plausible;
    }
    if(plausible<.85*pa.size())return false;
    e.H=H;return true;
}
static Data prepare(const std::vector<cv::Mat>& images,const std::vector<float>& calibration,
                    const cv::Mat& expected,const std::vector<int>& included,
                    const std::function<void(const std::string&)>& report){
    Data data;const int n=int(images.size());data.points.resize(n);
    if(calibration.size()!=size_t(n*10)||included.empty()||included.size()==images.size())return data;
    std::vector<Frame> frames(n);std::vector<uchar> core(n,0);
    for(int i:included)if(i>=0&&i<n)core[i]=1;
    auto clahe=cv::createCLAHE(2.,cv::Size(8,8));
    for(int i=0;i<n;++i){
        auto& f=frames[i];f.original=images[i].size();
        double scale=std::min(1.,720./std::max(images[i].cols,images[i].rows));
        cv::Mat gray;cv::cvtColor(images[i],gray,cv::COLOR_BGR2GRAY);
        cv::resize(gray,gray,cv::Size(),scale,scale,cv::INTER_AREA);clahe->apply(gray,f.gray);
        const double focal=calibration[i*10+9]*std::max(f.gray.cols,f.gray.rows);
        if(!std::isfinite(focal)||focal<.35*std::max(f.gray.cols,f.gray.rows)||focal>2.*std::max(f.gray.cols,f.gray.rows))return data;
        f.K=cv::Matx33d(focal,0,f.gray.cols*.5,0,focal,f.gray.rows*.5,0,0,1);
        for(int k=0;k<9;++k)f.R.val[k]=calibration[i*10+k];
        f.R=f.R*cv::Matx33d(1,0,0,0,-1,0,0,0,-1);
        if(std::abs(cv::determinant(cv::Mat(f.R))-1.)>.03||cv::norm(cv::Mat(f.R.t()*f.R-cv::Matx33d::eye()))>.04)return data;
    }
    int tested=0;
    for(int i=0;i<n;++i)for(int j=i+1;j<n;++j){
        if(core[i]&&core[j])continue;
        const auto& a=frames[i];const auto& b=frames[j];
        const auto z=a.R.t()*b.R*cv::Vec3d(0,0,1);
        // Expected neighbors first, and actual pose-overlap neighbors
        // outside the old nominal layout if their axes are close enough.
        const bool nominal=expected.empty()||expected.at<uchar>(i,j)!=0;
        if(z[2]<(nominal?.15:.46))continue;
        ++tested;
        try{
            auto tracks=track(a,b);
            // Try the reverse direction when one frame has more usable
            // texture near the overlap. Both directions are verified.
            if(tracks.size()<40){
                auto reverse=track(b,a);
                for(auto t:reverse){
                    Candidate c{t.q,t.p,t.corr};bool distinct=true;
                    for(auto v:tracks)if(cv::norm(v.p-c.p)<7||cv::norm(v.q-c.q)<7){distinct=false;break;}
                    if(distinct)tracks.push_back(c);
                }
            }
            Edge e;e.a=i;e.b=j;if(!fit(tracks,a,b,e))continue;
            for(auto t:tracks){
                int u=int(data.points[i].size()),v=int(data.points[j].size());
                data.points[i].push_back(t.p);data.points[j].push_back(t.q);e.tracks.push_back({u,v,t.corr});
            }
            report("OpenCV: pixel-verified pose-guided link "+std::to_string(i+1)+"–"+std::to_string(j+1)+
                   " ("+std::to_string(std::count(e.inliers.begin(),e.inliers.end(),uchar(1)))+" inliers)");
            data.edges.push_back(std::move(e));
        }catch(const cv::Exception&){continue;}
    }
    report("OpenCV: pose-guided recovery verified "+std::to_string(data.edges.size())+" of "+std::to_string(tested)+" candidate overlaps");
    return data;
}
}
