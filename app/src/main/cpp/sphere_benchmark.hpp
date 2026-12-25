#pragma once
// Standalone pairwise experimental algorithms. They do not alter the production
// spherical compositor. Each variant starts from the same two source images.
namespace sphere_benchmark {
struct Match {cv::Point2f a,b;};
inline std::vector<Match> correspondences(const cv::Mat& a,const cv::Mat& b,bool lineGuided){
    cv::Mat ga,gb;cv::cvtColor(a,ga,cv::COLOR_BGR2GRAY);cv::cvtColor(b,gb,cv::COLOR_BGR2GRAY);
    std::vector<cv::Point2f> pts;
    std::vector<int> lineIds;
    if(lineGuided){
        auto detector=cv::createLineSegmentDetector(cv::LSD_REFINE_STD);
        std::vector<cv::Vec4f> lines;detector->detect(ga,lines);
        int id=0;
        for(const auto& l:lines){
            cv::Point2f p(l[0],l[1]),q(l[2],l[3]);
            float length=cv::norm(q-p);
            if(length<30)continue;
            for(float t=.12f;t<.96f;t+=.12f){
                pts.push_back(p+(q-p)*t);lineIds.push_back(id);
            }
            ++id;
            if(pts.size()>=1800)break;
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
    if(lineGuided){
        // Accept whole lines only when several tracked samples preserve
        // their ordering and remain collinear in the destination.
        std::map<int,std::vector<int>> grouped;
        for(size_t i=0;i<pts.size();++i)if(ok[i]&&okBack[i]&&
            cv::norm(back[i]-pts[i])<1.5f)grouped[lineIds[i]].push_back(int(i));
        std::vector<Match> structural;
        for(const auto& group:grouped){
            const auto& ids=group.second;
            if(ids.size()<4)continue;
            const auto p0=next[ids.front()],p1=next[ids.back()];
            const auto axis=p1-p0;float length=cv::norm(axis);
            if(length<15)continue;
            float maxDeviation=0;bool monotonic=true;float previous=-1e8f;
            for(int idx:ids){
                auto d=next[idx]-p0;
                maxDeviation=std::max(maxDeviation,std::abs(d.x*axis.y-d.y*axis.x)/length);
                float projection=d.dot(axis)/length;
                if(projection+2<previous)monotonic=false;
                previous=projection;
            }
            if(maxDeviation>2.5f||!monotonic)continue;
            for(int idx:ids)structural.push_back({pts[idx],next[idx]});
        }
        matches.swap(structural);
    }
    if(matches.size()<12)return {};
    std::vector<cv::Point2f> p,q;for(auto& m:matches){p.push_back(m.a);q.push_back(m.b);}
    cv::Mat inliers;cv::findHomography(q,p,cv::RANSAC,3,inliers);
    std::vector<Match> verified;
    if(inliers.empty())return {};
    for(int i=0;i<inliers.rows;++i)if(inliers.at<uchar>(i))verified.push_back(matches[i]);
    return verified;
}
// Robust Elastic Warping: thin-plate spline fitted to the residuals of a
// global projective transform, iteratively removing high-influence matches.
// Follows the published REW formulation and the independently available
// Python reference's TPS kernel, regularization and 3-sigma weight rejection.
struct ElasticTPS {
    cv::Mat coefficients;
    std::vector<cv::Point2d> centers;
    double lambda=0,falloff=1;
    cv::Rect2d support;
    static double kernel(double r2){return r2<1e-8?0:.5*r2*std::log(r2);}
    cv::Point2d displacement(double x,double y)const{
        double dx=coefficients.at<double>(int(centers.size()),0)*x+
                  coefficients.at<double>(int(centers.size())+1,0)*y+
                  coefficients.at<double>(int(centers.size())+2,0);
        double dy=coefficients.at<double>(int(centers.size()),1)*x+
                  coefficients.at<double>(int(centers.size())+1,1)*y+
                  coefficients.at<double>(int(centers.size())+2,1);
        for(size_t i=0;i<centers.size();++i){
            const double u=x-centers[i].x,v=y-centers[i].y;
            const double k=kernel(u*u+v*v);
            dx+=coefficients.at<double>(int(i),0)*k;
            dy+=coefficients.at<double>(int(i),1)*k;
        }
        const double distance=std::max({0.,support.x-x,x-(support.x+support.width),
            support.y-y,y-(support.y+support.height)});
        const double eta=std::clamp(1.-distance/falloff,0.,1.);
        return {dx*eta,dy*eta};
    }
};
inline ElasticTPS fitElastic(const std::vector<Match>& matches,const cv::Mat& H){
    std::vector<cv::Point2d> centers,residuals;
    std::vector<cv::Point2f> q,pred;
    for(const auto& m:matches)q.push_back(m.a);
    cv::perspectiveTransform(q,pred,H.inv());
    // Unique rounded source/target points prevent singular TPS systems.
    std::set<std::array<int,4>> seen;
    for(size_t i=0;i<matches.size();++i){
        const auto& m=matches[i];
        std::array<int,4> key{int(std::round(pred[i].x)),int(std::round(pred[i].y)),
                              int(std::round(m.b.x)),int(std::round(m.b.y))};
        if(!seen.insert(key).second)continue;
        centers.emplace_back(m.a);residuals.emplace_back(cv::Point2d(m.b-pred[i]));
        if(centers.size()==240)break;
    }
    if(centers.size()<8)throw std::runtime_error("Insufficient TPS control points");
    double xmin=1e10,ymin=1e10,xmax=-1e10,ymax=-1e10,maxBias=0;
    for(size_t i=0;i<centers.size();++i){
        xmin=std::min(xmin,centers[i].x);xmax=std::max(xmax,centers[i].x);
        ymin=std::min(ymin,centers[i].y);ymax=std::max(ymax,centers[i].y);
        maxBias=std::max(maxBias,std::max(std::abs(residuals[i].x),std::abs(residuals[i].y)));
    }
    ElasticTPS model;model.lambda=.001*640.*640.;
    model.support=cv::Rect2d(xmin,ymin,xmax-xmin,ymax-ymin);
    model.falloff=std::max(1.,5.*maxBias);
    // REW's Bayesian refinement removes correspondences whose TPS radial
    // weights are more than three standard deviations from the mean.
    for(int iteration=0;iteration<10;++iteration){
        const int n=int(centers.size());
        cv::Mat A=cv::Mat::zeros(n+3,n+3,CV_64F),rhs=cv::Mat::zeros(n+3,2,CV_64F);
        for(int i=0;i<n;++i){
            for(int j=0;j<n;++j){
                double dx=centers[i].x-centers[j].x,dy=centers[i].y-centers[j].y;
                A.at<double>(i,j)=i==j?model.lambda*8.*CV_PI:ElasticTPS::kernel(dx*dx+dy*dy);
            }
            A.at<double>(i,n)=A.at<double>(n,i)=centers[i].x;
            A.at<double>(i,n+1)=A.at<double>(n+1,i)=centers[i].y;
            A.at<double>(i,n+2)=A.at<double>(n+2,i)=1.;
            rhs.at<double>(i,0)=residuals[i].x;rhs.at<double>(i,1)=residuals[i].y;
        }
        cv::Mat weights;
        if(!cv::solve(A,rhs,weights,cv::DECOMP_SVD))throw std::runtime_error("TPS solve failed");
        model.coefficients=weights;model.centers=centers;
        if(n<12)break;
        cv::Scalar mean,stddev;cv::meanStdDev(weights.rowRange(0,n),mean,stddev);
        std::vector<cv::Point2d> keepCenters,keepResiduals;
        for(int i=0;i<n;++i){
            if(std::abs(weights.at<double>(i,0)-mean[0])>3.*std::max(1e-10,stddev[0])||
               std::abs(weights.at<double>(i,1)-mean[1])>3.*std::max(1e-10,stddev[1]))continue;
            keepCenters.push_back(centers[i]);keepResiduals.push_back(residuals[i]);
        }
        if(keepCenters.size()==centers.size()||keepCenters.size()<8)break;
        centers.swap(keepCenters);residuals.swap(keepResiduals);
    }
    return model;
}
inline cv::Mat render(const cv::Mat& a,const cv::Mat& b,const std::vector<Match>& matches,int mode){
    if(matches.size()<12)throw std::runtime_error("Insufficient verified correspondences");
    std::vector<cv::Point2f> p,q;for(auto& m:matches){p.push_back(m.a);q.push_back(m.b);}
    cv::Mat H=cv::findHomography(q,p,0);
    if(H.empty())throw std::runtime_error("Homography failed");
    H.convertTo(H,CV_64F);
    cv::Mat warped(a.size(),CV_8UC3,cv::Scalar(0,0,0));
    const int tile=24;
    std::unique_ptr<ElasticTPS> elastic;
    if(mode==2)elastic.reset(new ElasticTPS(fitElastic(matches,H)));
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

        }
        cv::Mat inverse=transform.inv();
        for(int yy=region.y;yy<region.y+region.height;++yy){
            auto* dest=warped.ptr<cv::Vec3b>(yy);
            for(int xx=region.x;xx<region.x+region.width;++xx){
                cv::Vec3d v(inverse.at<double>(0,0)*xx+inverse.at<double>(0,1)*yy+inverse.at<double>(0,2),inverse.at<double>(1,0)*xx+inverse.at<double>(1,1)*yy+inverse.at<double>(1,2),inverse.at<double>(2,0)*xx+inverse.at<double>(2,1)*yy+inverse.at<double>(2,2));
                if(std::abs(v[2])<1e-8)continue;
                double u0=v[0]/v[2],t0=v[1]/v[2];
                if(elastic){auto d=elastic->displacement(xx,yy);u0+=d.x;t0+=d.y;}
                int u=int(std::round(u0)),t=int(std::round(t0));
                if(u>=0&&t>=0&&u<b.cols&&t<b.rows)dest[xx]=b.at<cv::Vec3b>(t,u);
            }
        }
    }
    cv::Mat composite;cv::addWeighted(a,.5,warped,.5,0,composite);return composite;
}
}
