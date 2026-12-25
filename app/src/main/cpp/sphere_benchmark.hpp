#pragma once
// Standalone pairwise experimental algorithms. They do not alter the production
// spherical compositor. Each variant starts from the same two source images.
namespace sphere_benchmark {
struct Match {cv::Point2f a,b;};
inline std::vector<Match> correspondences(const cv::Mat& a,const cv::Mat& b,bool lineGuided){
    cv::Mat ga,gb;cv::cvtColor(a,ga,cv::COLOR_BGR2GRAY);cv::cvtColor(b,gb,cv::COLOR_BGR2GRAY);
    std::vector<cv::Point2f> pts;
    if(lineGuided){
        auto detector=cv::createLineSegmentDetector(cv::LSD_REFINE_STD);
        std::vector<cv::Vec4f> lines;detector->detect(ga,lines);
        for(const auto& l:lines){
            cv::Point2f p(l[0],l[1]),q(l[2],l[3]);
            float length=cv::norm(q-p);
            if(length<25)continue;
            for(float t=.15f;t<.95f;t+=.17f)pts.push_back(p+(q-p)*t);
        }
    }else cv::goodFeaturesToTrack(ga,pts,1200,.008,8);
    if(pts.size()>2000)pts.resize(2000);
    if(pts.empty())return {};
    std::vector<cv::Point2f> next,back;
    std::vector<uchar> ok,okBack;std::vector<float> errors,backErrors;
    cv::calcOpticalFlowPyrLK(ga,gb,pts,next,ok,errors);
    cv::calcOpticalFlowPyrLK(gb,ga,next,back,okBack,backErrors);
    std::vector<Match> matches;
    for(size_t i=0;i<pts.size();++i)
        if(ok[i]&&okBack[i]&&cv::norm(back[i]-pts[i])<1.5&&
           next[i].x>=0&&next[i].y>=0&&next[i].x<b.cols&&next[i].y<b.rows)
            matches.push_back({pts[i],next[i]});
    if(matches.size()<12)return {};
    std::vector<cv::Point2f> p,q;for(auto& m:matches){p.push_back(m.a);q.push_back(m.b);}
    cv::Mat inliers;cv::findHomography(q,p,cv::RANSAC,3,inliers);
    std::vector<Match> verified;
    if(inliers.empty())return {};
    for(int i=0;i<inliers.rows;++i)if(inliers.at<uchar>(i))verified.push_back(matches[i]);
    return verified;
}
inline cv::Mat render(const cv::Mat& a,const cv::Mat& b,const std::vector<Match>& matches,int mode){
    if(matches.size()<12)throw std::runtime_error("Insufficient verified correspondences");
    std::vector<cv::Point2f> p,q;for(auto& m:matches){p.push_back(m.a);q.push_back(m.b);}
    cv::Mat H=cv::findHomography(q,p,0);
    if(H.empty())throw std::runtime_error("Homography failed");
    H.convertTo(H,CV_64F);
    cv::Mat warped(a.size(),CV_8UC3,cv::Scalar(0,0,0));
    const int tile=24;
    for(int y=0;y<a.rows;y+=tile)for(int x=0;x<a.cols;x+=tile){
        cv::Rect region(x,y,std::min(tile,a.cols-x),std::min(tile,a.rows-y));
        cv::Mat transform=H;
        if(mode==1){
            // APAP moving-DLT: Gaussian weighted normalized DLT in each cell.
            // Homogeneous point coordinates are normalized to image dimensions.
            cv::Mat A(int(matches.size())*2,9,CV_64F,cv::Scalar(0));
            const double sx=2./a.cols,sy=2./a.rows;
            for(size_t i=0;i<matches.size();++i){
                double u=matches[i].b.x*sx-1,v=matches[i].b.y*sy-1;
                double X=matches[i].a.x*sx-1,Y=matches[i].a.y*sy-1;
                double dx=matches[i].a.x-(x+region.width*.5);
                double dy=matches[i].a.y-(y+region.height*.5);
                double w=std::sqrt(std::max(.02,std::exp(-(dx*dx+dy*dy)/(2.*180.*180.))));
                double* r=A.ptr<double>(int(i)*2);double* s=A.ptr<double>(int(i)*2+1);
                r[0]=-u*w;r[1]=-v*w;r[2]=-w;r[6]=X*u*w;r[7]=X*v*w;r[8]=X*w;
                s[3]=-u*w;s[4]=-v*w;s[5]=-w;s[6]=Y*u*w;s[7]=Y*v*w;s[8]=Y*w;
            }
            cv::SVD svd(A,cv::SVD::FULL_UV);
            cv::Mat h=svd.vt.row(8).reshape(1,3).clone();
            cv::Mat N=(cv::Mat_<double>(3,3)<<sx,0,-1,0,sy,-1,0,0,1);
            cv::Mat candidate=N.inv()*h*N;
            if(std::abs(cv::determinant(candidate))>1e-7)transform=candidate;
        }else if(mode==2){
            // Elastic local translation, regularized toward the global warp.
            // This is a REW-inspired baseline, NOT the original REW solver.
            cv::Point2d delta(0,0);double weight=0;
            for(const auto& m:matches){
                std::vector<cv::Point2f> src{m.b},dst;cv::perspectiveTransform(src,dst,H);
                double dx=m.a.x-(x+region.width*.5),dy=m.a.y-(y+region.height*.5);
                double w=std::exp(-(dx*dx+dy*dy)/(2.*110.*110.));
                delta+=cv::Point2d(m.a-dst[0])*w;weight+=w;
            }
            delta*=1./(weight+8.); // Regularization limits local distortion.
            transform=H.clone();transform.at<double>(0,2)+=delta.x;
            transform.at<double>(1,2)+=delta.y;
        }
        cv::Matx33d inverse(transform.inv());
        for(int yy=region.y;yy<region.y+region.height;++yy){
            auto* dest=warped.ptr<cv::Vec3b>(yy);
            for(int xx=region.x;xx<region.x+region.width;++xx){
                cv::Vec3d v=inverse*cv::Vec3d(xx,yy,1);
                if(std::abs(v[2])<1e-8)continue;
                int u=int(std::round(v[0]/v[2])),t=int(std::round(v[1]/v[2]));
                if(u>=0&&t>=0&&u<b.cols&&t<b.rows)dest[xx]=b.at<cv::Vec3b>(t,u);
            }
        }
    }
    cv::Mat composite;cv::addWeighted(a,.5,warped,.5,0,composite);return composite;
}
}
