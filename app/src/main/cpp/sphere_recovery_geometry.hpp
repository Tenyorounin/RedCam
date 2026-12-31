// Pose-constrained, visual recovery for a disconnected spherical match graph.
// No synthetic feature correspondences; ground close to the camera is not
// assumed to share the distant-scene rotation model.
#pragma once
namespace sphere_partial {
struct RecoveryEdge { int i=0,j=0; Vec3d rotation; double weight=0; };
struct RecoveryGeometryStats { int edges=0, horizons=0, refined=0; double before=0,after=0; };
inline Matx33d poseRotation(const Vec3d& r) {
    Mat q; Rodrigues(r,q); return ground::mat33(q);
}
inline Vec3d poseLog(const Matx33d& q) {
    Mat r; Rodrigues(Mat(q),r); return Vec3d(r.at<double>(0),r.at<double>(1),r.at<double>(2));
}
inline Camera measuredCamera(const std::vector<float>& poses,int i) {
    Camera c;
    if(i<0||size_t((i+1)*10)>poses.size())return c;
    const Matx33d chart(1,0,0,0,0,-1,0,1,0),device(1,0,0,0,-1,0,0,0,-1);
    Matx33d R;for(int j=0;j<9;++j)R.val[j]=poses[i*10+j];
    c.R=chart*R*device;c.focal=poses[i*10+9];
    if(valid(c))c.priority=1;return c;
}
inline Vec3d worldRay(const Camera& c,const Size& size,Point2f p) {
    double f=c.focal*std::max(size.width,size.height);
    Vec3d v=c.R*Vec3d((p.x-c.cx*size.width)/f,(p.y-c.cy*size.height)/f,1.);
    return v/norm(v);
}
inline Matx33d properRotation(const Matx33d& covariance) {
    Mat w,u,vt;SVD::compute(Mat(covariance),w,u,vt,SVD::FULL_UV);
    Mat q=u*vt;if(determinant(q)<0){u.col(2)*=-1;q=u*vt;}
    return ground::mat33(q);
}
inline double angleBetween(const Vec3d& a,const Vec3d& b) {
    return std::acos(std::clamp(a.dot(b),-1.,1.));
}
inline bool fitRecoveryEdge(int i,int j,const Camera& a,const Camera& b,
                            const cv::detail::ImageFeatures& fa,const cv::detail::ImageFeatures& fb,
                            const cv::detail::MatchesInfo& pair,RecoveryEdge& out) {
    if(pair.H.empty()||pair.confidence<=.4||pair.inliers_mask.size()!=pair.matches.size())return false;
    constexpr double deg=CV_PI/180.;
    std::vector<std::pair<Vec3d,Vec3d>> rays;
    Vec3d avg(0,0,0);
    const int interval=std::max(1,pair.num_inliers/350);int count=0;
    for(size_t k=0;k<pair.matches.size();++k){
        if(!pair.inliers_mask[k]||count++%interval)continue;
        auto m=pair.matches[k];
        if(m.queryIdx<0||m.trainIdx<0||m.queryIdx>=int(fa.keypoints.size())||m.trainIdx>=int(fb.keypoints.size()))continue;
        Vec3d v=worldRay(a,fa.img_size,fa.keypoints[m.queryIdx].pt);
        Vec3d w=worldRay(b,fb.img_size,fb.keypoints[m.trainIdx].pt);
        // Nearby grass, pavement and nadir have genuine translational
        // parallax. They must not pull the entire distant-scene camera solve.
        if(v[1]>.45||w[1]>.45||angleBetween(v,w)>12*deg)continue;
        avg+=v;rays.push_back({v,w});
    }
    if(rays.size()<12||norm(avg)<1e-6)return false;
    avg/=norm(avg);
    double spread=0;for(auto r:rays)spread=std::max(spread,angleBetween(avg,r.first));
    if(spread<5*deg)return false;
    Matx33d Q=Matx33d::eye();
    for(int it=0;it<5;++it){
        Matx33d covariance=Matx33d::zeros();
        for(auto r:rays){
            double residual=angleBetween(r.first,Q*r.second);
            const double weight=it?std::min(1.,(1.2*deg)/std::max(residual,1e-7)):1.;
            for(int a=0;a<3;++a)for(int b=0;b<3;++b)covariance(a,b)+=weight*r.first[a]*r.second[b];
        }
        Q=properRotation(covariance);
    }
    int support=0;double error=0,raw=0;
    for(auto r:rays){double d=angleBetween(r.first,Q*r.second);if(d<1.8*deg){++support;error+=d;raw+=angleBetween(r.first,r.second);}}
    Vec3d delta=poseLog(Q);
    if(support<12||support<.55*rays.size()||norm(delta)>10*deg||error/support>1.1*deg)return false;
    // A nearly perfect edge is valuable too: it prevents drift propagated by
    // a less reliable neighboring match.
    if(error>raw+support*.1*deg)return false;
    out={i,j,delta,std::clamp(support/35.,.5,4.)/(1.+error/support/deg)};
    return true;
}
// An open-water horizon provides independent gravity evidence even when
// waves and a featureless sky provide no reliable keypoint correspondences.
// Require a long, nearly horizontal blue-over-darker-blue boundary, close
// to the recorded horizon. Indoor edges and ground lines are not accepted.
inline bool waterHorizon(const Mat& img,const Camera& camera,Vec3d& correction,
                         std::pair<Point2f,Point2f>* observation=nullptr) {
    if(img.empty()||camera.R(1,2)>.30||camera.R(1,2)<-.30)return false;
    Mat small,gray,edge;
    double scale=std::min(1.,640./std::max(img.cols,img.rows));
    resize(img,small,Size(),scale,scale,INTER_AREA);cvtColor(small,gray,COLOR_BGR2GRAY);
    Canny(gray,edge,45,95);
    std::vector<Vec4i> lines;
    HoughLinesP(edge,lines,1,CV_PI/180,45,small.cols*.42,small.cols*.045);
    constexpr double deg=CV_PI/180.;double best=0;
    for(auto l:lines){
        if(l[2]<l[0]){std::swap(l[0],l[2]);std::swap(l[1],l[3]);}
        double dx=l[2]-l[0],dy=l[3]-l[1];
        if(dx<small.cols*.42||std::abs(dy)>dx*.20)continue;
        auto a=worldRay(camera,small.size(),Point2f(l[0],l[1]));
        auto b=worldRay(camera,small.size(),Point2f(l[2],l[3]));
        Vec3d normal=a.cross(b);if(norm(normal)<1e-5)continue;normal/=norm(normal);
        if(normal[1]<0)normal=-normal;
        Vec3d vertical(0,1,0);double tilt=angleBetween(normal,vertical);
        if(tilt>7*deg)continue;
        int hits=0,checks=0;double contrast=0;
        for(int k=1;k<=10;++k){
            int x=cvRound(l[0]+dx*k/11.),y=cvRound(l[1]+dy*k/11.);
            const int gap=std::max(4,small.rows/100);
            if(y-gap<0||y+gap>=small.rows||x<0||x>=small.cols)continue;
            ++checks;auto top=small.at<Vec3b>(y-gap,x),bottom=small.at<Vec3b>(y+gap,x);
            auto blue=[](const Vec3b& c){return int(c[0])-int(c[2])>15 && int(c[1])-int(c[2])>3;};
            double diff=(int(top[0])+int(top[1])+int(top[2])-int(bottom[0])-int(bottom[1])-int(bottom[2]))/3.;
            if(blue(top)&&blue(bottom)&&diff>7){++hits;contrast+=diff;}
        }
        if(checks<8||hits<8)continue;
        double score=dx*hits*(1.+std::min(40.,contrast/hits)/40.);
        if(score<=best)continue;best=score;
        if(observation)*observation={Point2f(float(l[0])/(small.cols-1),float(l[1])/(small.rows-1)),
                                     Point2f(float(l[2])/(small.cols-1),float(l[3])/(small.rows-1))};
        Vec3d axis=normal.cross(vertical);
        correction=norm(axis)>1e-8?axis*(tilt/norm(axis)):Vec3d(0,0,0);
    }
    return best>0;
}
inline RecoveryGeometryStats refineMeasured(const std::vector<Mat>& images,
        const std::vector<cv::detail::ImageFeatures>& features,
        const std::vector<cv::detail::MatchesInfo>& pairs,const std::vector<float>& poses,
        std::vector<Camera>& result) {
    RecoveryGeometryStats stats;const int n=int(images.size());
    if(poses.size()!=size_t(n*10)||features.size()!=size_t(n)||pairs.size()!=size_t(n*n))return stats;
    result.resize(n);for(int i=0;i<n;++i)result[i]=measuredCamera(poses,i);
    std::vector<RecoveryEdge> edges;std::vector<int> support(n,0);
    for(int i=0;i<n;++i)if(result[i].priority)for(int j=i+1;j<n;++j)if(result[j].priority){
        RecoveryEdge e;if(!fitRecoveryEdge(i,j,result[i],result[j],features[i],features[j],pairs[i*n+j],e))continue;
        edges.push_back(e);++support[i];++support[j];
    }
    stats.edges=int(edges.size());
    std::vector<Vec3d> horizons(n),correction(n,Vec3d(0,0,0));std::vector<uchar> water(n,0);
    for(int i=0;i<n;++i)if(result[i].priority&&waterHorizon(images[i],result[i],horizons[i])){
        water[i]=1;++stats.horizons;
    }
    if(edges.empty()&&!stats.horizons)return stats;
    // Small logarithmic rotation corrections anchored to measured gravity.
    // For a verified pair a=D*b, corrected rays meet when delta_j-delta_i=log(D).
    // Robust graph solve bounds bad constraints and prevents arbitrary yaw or
    // global drift. Horizons constrain only two axes, not yaw around gravity.
    for(int iteration=0;iteration<5;++iteration)for(int axis=0;axis<3;++axis){
        Mat A=Mat::eye(n,n,CV_64F)*.12,B=Mat::zeros(n,1,CV_64F);
        for(const auto& e:edges){
            double residual=norm(correction[e.j]-correction[e.i]-e.rotation);
            double w=e.weight*(iteration?std::min(1.,.035/std::max(1e-8,residual)):1.);
            A.at<double>(e.i,e.i)+=w;A.at<double>(e.j,e.j)+=w;
            A.at<double>(e.i,e.j)-=w;A.at<double>(e.j,e.i)-=w;
            B.at<double>(e.i)-=w*e.rotation[axis];B.at<double>(e.j)+=w*e.rotation[axis];
        }
        if(axis!=1)for(int i=0;i<n;++i)if(water[i]){
            A.at<double>(i,i)+=8.;B.at<double>(i)+=8.*horizons[i][axis];
        }
        Mat solution;if(cv::solve(A,B,solution,DECOMP_CHOLESKY))
            for(int i=0;i<n;++i)correction[i][axis]=solution.at<double>(i);
    }
    for(int i=0;i<n;++i)if(norm(correction[i])>8.*CV_PI/180.) correction[i]=Vec3d(0,0,0);
    double before=0,after=0,weight=0;
    for(const auto& e:edges){
        before+=e.weight*norm(e.rotation);after+=e.weight*norm(correction[e.j]-correction[e.i]-e.rotation);weight+=e.weight;
    }
    stats.before=weight?before/weight*180./CV_PI:0;stats.after=weight?after/weight*180./CV_PI:0;
    double initialObjective=before,finalObjective=after;
    for(int i=0;i<n;++i)if(water[i]){
        initialObjective+=8.*norm(horizons[i]);Vec3d d=correction[i]-horizons[i];d[1]=0;
        finalObjective+=8.*norm(d);
    }
    if(finalObjective>initialObjective+.001*std::max(1.,weight))return stats;
    // Require actually supported geometry; untouched sky/poles keep the
    // measured orientation and are never claimed as visually registered.
    for(int i=0;i<n;++i)if(result[i].priority&&(support[i]||water[i])){
        result[i].R=poseRotation(correction[i])*result[i].R;
        if(valid(result[i])){result[i].priority=2;++stats.refined;}
    }
    return stats;
}
inline void saveRefined(const std::string& path,const std::vector<Camera>& cameras){
    std::ofstream f(path+".tmp");f.precision(12);
    for(size_t i=0;i<cameras.size();++i)if(cameras[i].priority==2&&valid(cameras[i])){
        const auto& c=cameras[i];f<<i<<" "<<c.focal<<" "<<c.cx<<" "<<c.cy;
        for(double v:c.R.val)f<<" "<<v;f<<"\n";
    }
    f.close();if(f)std::rename((path+".tmp").c_str(),path.c_str());
}
}
