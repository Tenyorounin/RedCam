#pragma once
// Standalone pairwise experimental algorithms. They do not alter the production
// spherical compositor. Each variant starts from the same two source images.
namespace sphere_benchmark {
struct Match {cv::Point2f a,b;};
inline std::vector<Match> descriptorMatches(const cv::Mat& a,const cv::Mat& b){
    cv::Mat ga,gb;cv::cvtColor(a,ga,cv::COLOR_BGR2GRAY);cv::cvtColor(b,gb,cv::COLOR_BGR2GRAY);
    auto orb=cv::ORB::create(2200,1.2f,8,31,0,2,cv::ORB::HARRIS_SCORE,31,12);
    std::vector<cv::KeyPoint> ka,kb;cv::Mat da,db;
    orb->detectAndCompute(ga,cv::noArray(),ka,da);
    orb->detectAndCompute(gb,cv::noArray(),kb,db);
    if(da.empty()||db.empty())return {};
    cv::BFMatcher matcher(cv::NORM_HAMMING);
    std::vector<std::vector<cv::DMatch>> candidates;
    matcher.knnMatch(da,db,candidates,2);
    std::vector<Match> found;
    for(const auto& c:candidates)
        if(c.size()==2&&c[0].distance<.76f*c[1].distance)
            found.push_back({ka[c[0].queryIdx].pt,kb[c[0].trainIdx].pt});
    if(found.size()<12)return {};
    std::vector<cv::Point2f> p,q;
    for(const auto& m:found){p.push_back(m.a);q.push_back(m.b);}
    cv::Mat mask;cv::findHomography(q,p,cv::RANSAC,4.,mask,2000,.995);
    if(mask.empty())return {};
    std::vector<Match> verified;
    for(int i=0;i<mask.rows;++i)if(mask.at<uchar>(i))verified.push_back(found[i]);
    return verified;
}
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
        // Independently detect target-image segments and require each
        // tracked source line to correspond to a plausible target line.
        // Unique target assignments suppress repeated-beam ambiguity.
        auto targetDetector=cv::createLineSegmentDetector(cv::LSD_REFINE_STD);
        std::vector<cv::Vec4f> targetLines;targetDetector->detect(gb,targetLines);
        struct Candidate{int source,target;double cost;};
        std::vector<Candidate> candidates;
        for(const auto& group:grouped){
            const auto& ids=group.second;
            if(ids.size()<4)continue;
            const cv::Point2f start=next[ids.front()],end=next[ids.back()];
            const cv::Point2f axis=end-start;
            const double length=cv::norm(axis);
            if(length<15)continue;
            const cv::Point2f mid=(start+end)*.5f;
            for(size_t j=0;j<targetLines.size();++j){
                const auto& line=targetLines[j];
                cv::Point2f p(line[0],line[1]),q(line[2],line[3]),d=q-p;
                double len=cv::norm(d);
                if(len<20)continue;
                double cosine=std::abs(axis.dot(d)/(length*len));
                if(cosine<.97)continue;
                double perpendicular=std::abs((mid-p).x*d.y-(mid-p).y*d.x)/len;
                if(perpendicular>4.)continue;
                double along=(mid-p).dot(d)/(len*len);
                if(along<-.2||along>1.2)continue;
                candidates.push_back({group.first,int(j),perpendicular+8.*(1.-cosine)});
            }
        }
        std::sort(candidates.begin(),candidates.end(),
                  [](const Candidate& a,const Candidate& b){return a.cost<b.cost;});
        std::set<int> usedSources,usedTargets;
        std::set<int> acceptedLines;
        for(const auto& c:candidates)
            if(usedSources.insert(c.source).second){
                if(usedTargets.insert(c.target).second)acceptedLines.insert(c.source);
                else usedSources.erase(c.source);
            }
        structural.clear();
        for(const auto& group:grouped){
            if(!acceptedLines.count(group.first)||group.second.size()<4)continue;
            for(int idx:group.second)structural.push_back({pts[idx],next[idx]});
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
// Spread the control points across the actual overlap rather than letting
// a high-texture roof or facade monopolize the TPS constraints.
inline std::vector<Match> distributedMatches(const std::vector<Match>& input,
                                               int width,int height,int maxCount=240){
    constexpr int gx=8,gy=6;
    std::array<std::vector<Match>,gx*gy> bins;
    for(const auto& m:input){
        int x=std::clamp(int(m.a.x*gx/std::max(1,width)),0,gx-1);
        int y=std::clamp(int(m.a.y*gy/std::max(1,height)),0,gy-1);
        bins[y*gx+x].push_back(m);
    }
    std::vector<Match> result;
    const size_t perBin=std::max(size_t(1),size_t(maxCount)/(gx*gy));
    for(auto& bin:bins){
        if(bin.empty())continue;
        // Deterministic even sampling, not first-N selection.
        const size_t n=std::min(perBin,bin.size());
        for(size_t j=0;j<n;++j)
            result.push_back(bin[(j*bin.size()+bin.size()/2)/n]);
    }
    // Additional passes preserve coverage while using available constraints.
    for(size_t pass=perBin;result.size()<size_t(maxCount);++pass){
        bool added=false;
        for(const auto& bin:bins){
            if(pass>=bin.size())continue;
            result.push_back(bin[pass]);added=true;
            if(result.size()==size_t(maxCount))break;
        }
        if(!added)break;
    }
    return result;
}
inline ElasticTPS fitElastic(const std::vector<Match>& matches,const cv::Mat& H,int width,int height){
    const auto spread=distributedMatches(matches,width,height);
    std::vector<cv::Point2d> centers,residuals;
    std::vector<cv::Point2f> q,pred;
    for(const auto& m:spread)q.push_back(m.a);
    cv::perspectiveTransform(q,pred,H.inv());
    // TPS is evaluated in the reference image coordinate system. The inverse
    // global warp maps reference pixels to source pixels; residuals therefore
    // must be stored at reference points, not source points.
    // Unique rounded source/target points prevent singular TPS systems.
    std::set<std::array<int,4>> seen;
    for(size_t i=0;i<spread.size();++i){
        const auto& m=spread[i];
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
    ElasticTPS model;model.lambda=.001*std::max(1.,(xmax-xmin)*(ymax-ymin));
    model.support=cv::Rect2d(xmin,ymin,xmax-xmin,ymax-ymin);
    model.falloff=std::max(24.,5.*maxBias);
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
        cv::Scalar meanX,stdX,meanY,stdY;
        cv::meanStdDev(weights.col(0).rowRange(0,n),meanX,stdX);
        cv::meanStdDev(weights.col(1).rowRange(0,n),meanY,stdY);
        std::vector<cv::Point2d> keepCenters,keepResiduals;
        for(int i=0;i<n;++i){
            if(std::abs(weights.at<double>(i,0)-meanX[0])>3.*std::max(1e-10,stdX[0])||
               std::abs(weights.at<double>(i,1)-meanY[0])>3.*std::max(1e-10,stdY[0]))continue;
            keepCenters.push_back(centers[i]);keepResiduals.push_back(residuals[i]);
        }
        if(keepCenters.size()==centers.size()||keepCenters.size()<8)break;
        centers.swap(keepCenters);residuals.swap(keepResiduals);
        // Refit after pruning, including when the final iteration prunes.
        if(iteration==9){
            const int n2=int(centers.size());
            cv::Mat B=cv::Mat::zeros(n2+3,n2+3,CV_64F),R=cv::Mat::zeros(n2+3,2,CV_64F);
            for(int i=0;i<n2;++i){
                for(int j=0;j<n2;++j){
                    double dx=centers[i].x-centers[j].x,dy=centers[i].y-centers[j].y;
                    B.at<double>(i,j)=i==j?model.lambda*8.*CV_PI:ElasticTPS::kernel(dx*dx+dy*dy);
                }
                B.at<double>(i,n2)=B.at<double>(n2,i)=centers[i].x;
                B.at<double>(i,n2+1)=B.at<double>(n2+1,i)=centers[i].y;
                B.at<double>(i,n2+2)=B.at<double>(n2+2,i)=1.;
                R.at<double>(i,0)=residuals[i].x;R.at<double>(i,1)=residuals[i].y;
            }
            cv::solve(B,R,model.coefficients,cv::DECOMP_SVD);
            model.centers=centers;
        }
    }
    return model;
}
inline cv::Mat render(const cv::Mat& a,const cv::Mat& b,const std::vector<Match>& matches,int mode,bool overlay=false){
    if(matches.size()<12)throw std::runtime_error("Insufficient verified correspondences");
    std::vector<cv::Point2f> p,q;for(auto& m:matches){p.push_back(m.a);q.push_back(m.b);}
    cv::Mat H=cv::findHomography(q,p,cv::RANSAC,3.);
    if(H.empty())throw std::runtime_error("Homography failed");
    H.convertTo(H,CV_64F);
    cv::Mat warped(a.size(),CV_8UC3,cv::Scalar(0,0,0));
    const int tile=24;
    std::unique_ptr<ElasticTPS> elastic;
    if(mode==2)elastic.reset(new ElasticTPS(fitElastic(matches,H,a.cols,a.rows)));
    // APAP: estimate a moving DLT at every mesh vertex, then interpolate
    // source coordinates continuously inside each cell. No tile seams.
    const int cols=(a.cols+tile-1)/tile+1,rows=(a.rows+tile-1)/tile+1;
    std::vector<cv::Point2d> apap;
    if(mode==1){
        apap.resize(size_t(cols)*rows);
        const double sx=2./a.cols,sy=2./a.rows;
        const cv::Mat N=(cv::Mat_<double>(3,3)<<sx,0,-1,0,sy,-1,0,0,1);
        for(int j=0;j<rows;++j)for(int i=0;i<cols;++i){
            const double x=std::min(i*tile,a.cols-1),y=std::min(j*tile,a.rows-1);
            cv::Mat A(int(matches.size())*2,9,CV_64F,cv::Scalar(0));
            for(size_t k=0;k<matches.size();++k){
                const double u=matches[k].b.x*sx-1,v=matches[k].b.y*sy-1;
                const double X=matches[k].a.x*sx-1,Y=matches[k].a.y*sy-1;
                const double dx=matches[k].a.x-x,dy=matches[k].a.y-y;
                const double w=std::sqrt(std::max(.02,std::exp(-(dx*dx+dy*dy)/(2.*180.*180.))));
                double* h=A.ptr<double>(int(k)*2);double* g=A.ptr<double>(int(k)*2+1);
                h[0]=-u*w;h[1]=-v*w;h[2]=-w;h[6]=X*u*w;h[7]=X*v*w;h[8]=X*w;
                g[3]=-u*w;g[4]=-v*w;g[5]=-w;g[6]=Y*u*w;g[7]=Y*v*w;g[8]=Y*w;
            }
            cv::SVD svd(A,cv::SVD::FULL_UV);
            cv::Mat h=svd.vt.row(8).reshape(1,3).clone();
            cv::Mat T=N.inv()*h*N;
            if(!cv::checkRange(T)||std::abs(cv::determinant(T))<1e-9)T=H;
            cv::Mat inv=T.inv();
            const double z=inv.at<double>(2,0)*x+inv.at<double>(2,1)*y+inv.at<double>(2,2);
            cv::Point2d point(-1,-1);
            if(std::abs(z)>1e-8)point={
                (inv.at<double>(0,0)*x+inv.at<double>(0,1)*y+inv.at<double>(0,2))/z,
                (inv.at<double>(1,0)*x+inv.at<double>(1,1)*y+inv.at<double>(1,2))/z};
            apap[size_t(j)*cols+i]=point;
        }
    }
    cv::Mat globalInverse=H.inv();
    for(int y=0;y<a.rows;++y){
        auto* dest=warped.ptr<cv::Vec3b>(y);
        for(int x=0;x<a.cols;++x){
            double u0=0,t0=0;
            if(mode==1){
                int ix=std::min(x/tile,cols-2),iy=std::min(y/tile,rows-2);
                double fx=double(x-ix*tile)/tile,fy=double(y-iy*tile)/tile;
                auto p00=apap[size_t(iy)*cols+ix],p10=apap[size_t(iy)*cols+ix+1];
                auto p01=apap[size_t(iy+1)*cols+ix],p11=apap[size_t(iy+1)*cols+ix+1];
                auto p=p00*((1-fx)*(1-fy))+p10*(fx*(1-fy))+
                       p01*((1-fx)*fy)+p11*(fx*fy);
                u0=p.x;t0=p.y;
            }else{
                const double z=globalInverse.at<double>(2,0)*x+
                    globalInverse.at<double>(2,1)*y+globalInverse.at<double>(2,2);
                if(std::abs(z)<1e-8)continue;
                u0=(globalInverse.at<double>(0,0)*x+
                    globalInverse.at<double>(0,1)*y+globalInverse.at<double>(0,2))/z;
                t0=(globalInverse.at<double>(1,0)*x+
                    globalInverse.at<double>(1,1)*y+globalInverse.at<double>(1,2))/z;
                if(elastic){auto d=elastic->displacement(x,y);u0+=d.x;t0+=d.y;}
            }
            int u=int(std::round(u0)),v=int(std::round(t0));
            if(u>=0&&v>=0&&u<b.cols&&v<b.rows)dest[x]=b.at<cv::Vec3b>(v,u);
        }
    }
    cv::Mat composite;
    if(overlay){
        cv::addWeighted(a,.5,warped,.5,0,composite);
        return composite;
    }
    // Keep a full-strength image where only one image contributes.
    // Blend inside the true warped footprint, rather than darkening
    // uncovered regions with a black canvas.
    cv::Mat mask(a.size(),CV_8UC1,cv::Scalar(0));
    for(int y=0;y<warped.rows;++y)
        for(int x=0;x<warped.cols;++x)
            if(warped.at<cv::Vec3b>(y,x)!=cv::Vec3b(0,0,0))
                mask.at<uchar>(y,x)=255;
    cv::Mat distance;
    cv::distanceTransform(mask,distance,cv::DIST_L2,3);
    composite=a.clone();
    for(int y=0;y<a.rows;++y){
        auto* dst=composite.ptr<cv::Vec3b>(y);
        for(int x=0;x<a.cols;++x){
            if(!mask.at<uchar>(y,x))continue;
            const float alpha=std::min(.5f,distance.at<float>(y,x)/32.f);
            const auto source=warped.at<cv::Vec3b>(y,x);
            for(int c=0;c<3;++c)
                dst[x][c]=cv::saturate_cast<uchar>((1-alpha)*dst[x][c]+alpha*source[c]);
        }
    }
    return composite;
}
}
