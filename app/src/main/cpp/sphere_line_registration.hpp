// Independent structural-line constraints applied inside camera registration,
// after OpenCV point BA and before any panorama projection or seam selection.
// Original implementation; no Google proprietary code is embedded.
#pragma once
namespace sphere_line_registration {
struct Segment {cv::Point2f a,b;cv::Vec3d normal;double length;};
struct Constraint {int a,b;cv::Vec3d na,nb;double weight;};
inline cv::Matx33d rotation(const cv::detail::CameraParams& c){
    cv::Mat r;c.R.convertTo(r,CV_64F);return cv::Matx33d(r);
}
inline cv::Vec3d ray(const cv::Point2f& p,const cv::detail::CameraParams& c){
    cv::Vec3d v((p.x-c.ppx)/c.focal,(p.y-c.ppy)/c.focal,1);
    return v/cv::norm(v);
}
inline std::vector<Segment> detect(const cv::Mat& input,const cv::detail::CameraParams& c){
    cv::Mat gray;
    if(input.channels()==3)cv::cvtColor(input,gray,cv::COLOR_BGR2GRAY);
    else if(input.channels()==4)cv::cvtColor(input,gray,cv::COLOR_BGRA2GRAY);
    else gray=input;
    cv::Ptr<cv::LineSegmentDetector> lsd=cv::createLineSegmentDetector(cv::LSD_REFINE_STD);
    std::vector<cv::Vec4f> lines;lsd->detect(gray,lines);
    std::vector<Segment> out;out.reserve(std::min<size_t>(lines.size(),180));
    for(auto l:lines){
        cv::Point2f a(l[0],l[1]),b(l[2],l[3]);
        double length=cv::norm(a-b);
        if(length<std::max(gray.cols,gray.rows)*.065)continue;
        cv::Vec3d n=ray(a,c).cross(ray(b,c));double mag=cv::norm(n);
        if(mag<1e-7)continue;
        out.push_back({a,b,n/mag,length});
    }
    std::sort(out.begin(),out.end(),[](const Segment& a,const Segment& b){return a.length>b.length;});
    if(out.size()>110)out.resize(110);
    return out;
}
inline double residual(const Constraint& c,const std::vector<cv::Matx33d>& R){
    const cv::Vec3d a=R[c.a]*c.na,b=R[c.b]*c.nb;
    return std::acos(std::clamp(std::abs(a.dot(b)),-1.,1.));
}
inline void refine(const std::vector<cv::Mat>& images,
                   const std::vector<cv::detail::ImageFeatures>& features,
                   const std::vector<cv::detail::MatchesInfo>& pairs,
                   std::vector<cv::detail::CameraParams>& cameras,
                   const std::function<void(const std::string&)>& report){
    const int n=int(cameras.size());
    if(n<2||int(images.size())!=n||int(features.size())!=n)return;
    std::vector<std::vector<Segment>> lines(n);
    for(int i=0;i<n;++i)lines[i]=detect(images[i],cameras[i]);
    std::vector<cv::Matx33d> baseline(n);
    for(int i=0;i<n;++i)baseline[i]=rotation(cameras[i]);
    std::vector<Constraint> train,hold;
    for(int i=0;i<n;++i)for(int j=i+1;j<n;++j){
        const auto& link=pairs[i*n+j];
        if(link.num_inliers<12||link.confidence<.3)continue;
        // Require a real point-supported overlap before comparing lines.
        // A projected line normal alone is ambiguous on repeated architecture.
        std::vector<unsigned char> used(lines[j].size(),0);
        for(size_t k=0;k<lines[i].size();++k){
            const auto& a=lines[i][k];cv::Vec3d wa=baseline[i]*a.normal;
            int best=-1;double bestErr=.035;
            for(size_t t=0;t<lines[j].size();++t){
                if(used[t])continue;
                const auto& b=lines[j][t];cv::Vec3d wb=baseline[j]*b.normal;
                double error=std::acos(std::clamp(std::abs(wa.dot(wb)),-1.,1.));
                if(error>=bestErr)continue;
                // A matching great-circle normal is insufficient: ensure
                // both segments occupy nearby positions along that circle.
                cv::Vec3d ca=baseline[i]*ray((a.a+a.b)*.5f,cameras[i]);
                cv::Vec3d cb=baseline[j]*ray((b.a+b.b)*.5f,cameras[j]);
                if(std::acos(std::clamp(ca.dot(cb),-1.,1.))>.14)continue;
                bestErr=error;best=int(t);
            }
            if(best<0)continue;
            used[best]=1;
            const auto& b=lines[j][best];
            Constraint c{i,j,a.normal,b.normal,std::min(a.length,b.length)};
            if(((i*31+j*17+int(k))%5)==0)hold.push_back(c);else train.push_back(c);
        }
    }
    // Robust line-pair consensus: reject large residuals relative to each
    // overlap's own median and median absolute deviation. This is analogous
    // in purpose to LightCycle's named rotation/outlier stages, not a copy
    // of its undocumented thresholds or implementation.
    const size_t rawTrain=train.size();
    std::map<std::pair<int,int>,std::vector<double>> pairErrors;
    for(const auto& c:train)pairErrors[{c.a,c.b}].push_back(residual(c,baseline));
    auto median=[](std::vector<double> v){
        if(v.empty())return 0.;
        const size_t k=v.size()/2;
        std::nth_element(v.begin(),v.begin()+k,v.end());return v[k];
    };
    std::map<std::pair<int,int>,double> limits;
    for(const auto& item:pairErrors){
        const double m=median(item.second);
        std::vector<double> deviations;
        for(double e:item.second)deviations.push_back(std::abs(e-m));
        const double mad=median(std::move(deviations));
        limits[item.first]=std::min(.035,std::max(.006,m+2.5*1.4826*mad));
    }
    train.erase(std::remove_if(train.begin(),train.end(),[&](const Constraint& c){
        const auto key=std::make_pair(c.a,c.b);
        return pairErrors[key].size()<4 || residual(c,baseline)>limits[key];
    }),train.end());
    report("StructuralRegistration: robust line consensus kept="+
           std::to_string(train.size())+"/"+std::to_string(rawTrain)+
           " pairs="+std::to_string(limits.size()));
    if(train.size()<size_t(n*3)||hold.size()<size_t(n)){
        report("StructuralRegistration: insufficient verified lines; preserving point BA");
        return;
    }
    // Reuse independently verified point inliers to guard against an
    // improvement to parallel lines that breaks corners and other features.
    struct PointPair{int a,b;cv::Vec3d u,v;};
    std::vector<PointPair> points;
    for(int i=0;i<n;++i)for(int j=i+1;j<n;++j){
        const auto& p=pairs[i*n+j];
        if(p.matches.size()!=p.inliers_mask.size())continue;
        for(size_t k=0;k<p.matches.size();k+=7){
            if(!p.inliers_mask[k])continue;
            const auto& m=p.matches[k];
            if(m.queryIdx<0||m.trainIdx<0||m.queryIdx>=int(features[i].keypoints.size())||m.trainIdx>=int(features[j].keypoints.size()))continue;
            points.push_back({i,j,ray(features[i].keypoints[m.queryIdx].pt,cameras[i]),ray(features[j].keypoints[m.trainIdx].pt,cameras[j])});
        }
    }
    auto lineScore=[&](const std::vector<cv::Matx33d>& R,const std::vector<Constraint>& set){
        double total=0,weight=0;
        for(const auto& c:set){double e=residual(c,R);double w=std::min(c.weight,250.);total+=w*std::min(e*e,.05*.05);weight+=w;}
        return std::sqrt(total/std::max(1.,weight));
    };
    auto pointScore=[&](const std::vector<cv::Matx33d>& R){
        double total=0;
        for(const auto& p:points){cv::Vec3d a=R[p.a]*p.u,b=R[p.b]*p.v;double e=std::acos(std::clamp(a.dot(b),-1.,1.));total+=std::min(e*e,.08*.08);}
        return std::sqrt(total/std::max<size_t>(1,points.size()));
    };
    const double baseTrain=lineScore(baseline,train),baseHold=lineScore(baseline,hold),basePoint=pointScore(baseline);
    std::vector<cv::Matx33d> candidate=baseline;
    std::vector<cv::Vec3d> updates(n,cv::Vec3d(0,0,0));
    for(int iter=0;iter<35;++iter){
        std::vector<cv::Vec3d> grad(n,cv::Vec3d(0,0,0));std::vector<double> weight(n,20.);
        for(const auto& c:train){
            cv::Vec3d a=candidate[c.a]*c.na,b=candidate[c.b]*c.nb;
            if(a.dot(b)<0)b=-b;
            double angle=std::acos(std::clamp(a.dot(b),-1.,1.));
            double w=std::min(1.,.012/std::max(1e-7,angle));
            cv::Vec3d g=a.cross(b)*w;
            grad[c.a]+=g;grad[c.b]-=g;weight[c.a]+=w;weight[c.b]+=w;
        }
        for(int i=1;i<n;++i){
            updates[i]+=grad[i]*(0.08/weight[i]);
            double mag=cv::norm(updates[i]);
            if(mag>.01745)updates[i]*=.01745/mag;
            cv::Mat R;cv::Rodrigues(updates[i],R);
            candidate[i]=cv::Matx33d(R)*baseline[i];
        }
    }
    const double afterTrain=lineScore(candidate,train),afterHold=lineScore(candidate,hold),afterPoint=pointScore(candidate);
    // Test progressively smaller rotations; never sacrifice point geometry.
    bool accepted=false;double scale=0;
    for(double t:{1.,.5,.25,.125}){
        std::vector<cv::Matx33d> trial(n);
        for(int i=0;i<n;++i){cv::Mat R;cv::Rodrigues(updates[i]*t,R);trial[i]=cv::Matx33d(R)*baseline[i];}
        if(lineScore(trial,train)<baseTrain*.99&&lineScore(trial,hold)<baseHold*.99&&pointScore(trial)<=basePoint*1.005){
            candidate=std::move(trial);accepted=true;scale=t;break;
        }
    }
    if(accepted)for(int i=0;i<n;++i)cv::Mat(candidate[i]).convertTo(cameras[i].R,CV_32F);
    report(std::string("StructuralRegistration: ")+(accepted?"accepted":"rejected")+
           " train="+std::to_string(baseTrain*180/CV_PI)+"->"+std::to_string(afterTrain*180/CV_PI)+
           " hold="+std::to_string(baseHold*180/CV_PI)+"->"+std::to_string(afterHold*180/CV_PI)+
           " point="+std::to_string(basePoint*180/CV_PI)+"->"+std::to_string(afterPoint*180/CV_PI)+
           " scale="+std::to_string(scale)+" lines="+std::to_string(train.size())+"/"+std::to_string(hold.size()));
}
}
