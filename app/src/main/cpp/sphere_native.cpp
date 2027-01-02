#include <jni.h>
#include <opencv2/opencv.hpp>
#include <opencv2/stitching/detail/exposure_compensate.hpp>
#include <opencv2/stitching/detail/seam_finders.hpp>
#include <opencv2/stitching/detail/blenders.hpp>
#include <opencv2/video/tracking.hpp>
#include <stdexcept>
#include <fstream>
#include <array>
#include <set>
#include <map>
#include <sstream>
#include <cstdint>
#include <limits>
#include <opencv2/dnn.hpp>
#include "sphere_line_registration.hpp"
#include "sphere_panorama_crop.hpp"
#include "sphere_panorama_axis.hpp"
#include "sphere_panorama_level.hpp"
#include "udis_sphere.hpp"
using namespace cv;
using namespace cv::detail;
static std::string str(JNIEnv* e,jstring s){const char* p=e->GetStringUTFChars(s,nullptr);std::string v(p);e->ReleaseStringUTFChars(s,p);return v;}
#include <opencv2/stitching.hpp>
#include <opencv2/stitching/detail/warpers.hpp>
#include <opencv2/stitching/detail/util.hpp>
#include <algorithm>
#include <cmath>
#include <chrono>
#include <functional>
#include <mutex>
#include <cstdio>
#include <utility>
#include <opencv2/stitching/detail/motion_estimators.hpp>


// These wrappers only report stages while preserving OpenCV's native algorithms.
using StageReporter = std::function<void(const std::string&)>;
#include "sphere_match_recovery.hpp"
#include "sphere_natural_tracks.hpp"

// Use the same OpenCV SIFT descriptors; only increase detector sensitivity on
// low-feature images. No pose input, image correction or invented features.
class AdaptiveSift : public cv::Feature2D {
    StageReporter report_;
    std::vector<cv::Ptr<cv::SIFT>> detectors_;
    std::vector<double> thresholds_{0.04,0.01,0.003,0.0005};
    std::vector<uchar> boosted_;
    cv::Ptr<cv::SIFT> denseDetector_;
    const match_recovery::Data* guide_;
public:
    std::vector<std::vector<int>> guideIndices;
    std::vector<int> originalFeatureCounts;
    std::vector<int> initialCounts,baselineCounts,denseCounts;
    std::vector<double> selectedThresholds;
    std::vector<int> selectedCaps;
    explicit AdaptiveSift(const StageReporter& report,const std::vector<uchar>& boosted,const match_recovery::Data* guide=nullptr):report_(report),boosted_(boosted),guide_(guide){
        for(double threshold:thresholds_)
            detectors_.push_back(cv::SIFT::create(2000,3,threshold,10.0,1.6));
        if(std::find(boosted_.begin(),boosted_.end(),1)!=boosted_.end())denseDetector_=cv::SIFT::create(6000,3,0.01,10.0,1.6);
    }
    int descriptorSize() const override{return detectors_[0]->descriptorSize();}
    int descriptorType() const override{return detectors_[0]->descriptorType();}
    int defaultNorm() const override{return detectors_[0]->defaultNorm();}
    bool empty() const override{return false;}
    void detectAndCompute(cv::InputArray image,cv::InputArray mask,
                          std::vector<cv::KeyPoint>& keypoints,cv::OutputArray descriptors,
                          bool useProvidedKeypoints=false) override {
        if(image.empty()){
            keypoints.clear();
            if(descriptors.needed())descriptors.release();
            return;
        }
        if(!useProvidedKeypoints){
            detectors_[0]->detect(image,keypoints,mask);
            const int initial=static_cast<int>(keypoints.size());
            size_t chosen=0;
            // A few points are insufficient for reliable homographies. Stop
            // at the first adequate sensitivity; keep the largest valid set.
            constexpr size_t targetFeatures=120;
            if(keypoints.size()<targetFeatures){
                for(size_t i=1;i<detectors_.size();++i){
                    std::vector<cv::KeyPoint> candidate;
                    detectors_[i]->detect(image,candidate,mask);
                    if(candidate.size()>keypoints.size()){
                        keypoints.swap(candidate);
                        chosen=i;
                    }
                    if(keypoints.size()>=targetFeatures)break;
                }
            }
            const bool dense=!denseDetector_.empty() && initialCounts.size()<boosted_.size() && boosted_[initialCounts.size()]!=0;
            int cap=2000;
            double contrast=thresholds_[chosen];
            baselineCounts.push_back(static_cast<int>(keypoints.size()));
            int additional=0;
            if(dense){
                std::vector<cv::KeyPoint> candidate;
                denseDetector_->detect(image,candidate,mask);
                additional=static_cast<int>(candidate.size());
                // Keep baseline indices stable; use dense descriptors only for bridge matching.
                keypoints.insert(keypoints.end(),candidate.begin(),candidate.end());
                cap+=6000;
            }
            denseCounts.push_back(additional);
            initialCounts.push_back(initial);
            selectedThresholds.push_back(contrast);
            selectedCaps.push_back(cap);
            if(chosen>0 || dense)report_("OpenCV: recovering features in image "+std::to_string(initialCounts.size())+
                                " ("+std::to_string(initial)+" to "+std::to_string(keypoints.size())+")");
        }
        if(descriptors.needed()){
            // The original detector and its descriptor order remain
            // untouched. Add genuine independently tracked corners only
            // AFTER normal SIFT feature computation, on the recovery run.
            if(keypoints.empty())descriptors.release();
            else detectors_[0]->compute(image,keypoints,descriptors);
        }
        if(!useProvidedKeypoints){
            const int i=int(initialCounts.size())-1;
            originalFeatureCounts.push_back(int(keypoints.size()));
            guideIndices.emplace_back();
            if(guide_&&i>=0&&i<int(guide_->points.size())&&descriptors.needed()&&!guide_->points[i].empty()){
                auto& indices=guideIndices.back();indices.assign(guide_->points[i].size(),-1);
                std::vector<cv::KeyPoint> extra;extra.reserve(indices.size());
                for(size_t k=0;k<indices.size();++k)extra.emplace_back(guide_->points[i][k],12.f,0.f,1.f,0,int(k));
                cv::Mat extraDescriptors;detectors_[0]->compute(image,extra,extraDescriptors);
                if(!extraDescriptors.empty()&&extraDescriptors.rows==int(extra.size())){
                    cv::Mat combined;
                    if(keypoints.empty())combined=extraDescriptors;
                    else cv::vconcat(descriptors.getMat(),extraDescriptors,combined);
                    for(size_t k=0;k<extra.size();++k){
                        const int index=extra[k].class_id;
                        if(index>=0&&index<int(indices.size()))indices[index]=int(keypoints.size())+int(k);
                    }
                    keypoints.insert(keypoints.end(),extra.begin(),extra.end());
                    combined.copyTo(descriptors);
                }
            }
        }
    }
};
class IncompleteComponent : public std::runtime_error {
public:
    std::vector<int> included;
    explicit IncompleteComponent(std::vector<int> component)
        :std::runtime_error("OpenCV matching graph does not connect every image"),included(std::move(component)){}
};

struct GeometricLink {
    int a,b;
    cv::Point2f p,q;
    float weight;
};
#include "sphere_ground.hpp"
#include "sphere_tracks.hpp"
#include "sphere_poles.hpp"
#include "sphere_compose.hpp"
#include "sphere_partial_recovery.hpp"
#include "sphere_progressive_recovery.hpp"
#include "sphere_unified_scene.hpp"
#include "sphere_capture_graph.hpp"
#include "sphere_capture_assembly.hpp"
#include "sphere_frontier_recovery.hpp"
#include "sphere_repair.hpp"
#include "coach_native.hpp"
struct VerifiedMatchCache {
    std::vector<GeometricLink> geometry;
    std::vector<cv::detail::ImageFeatures> baseline;
    std::vector<cv::detail::MatchesInfo> pairs;
    bool ready=false;
    bool preservePartial=false;
    size_t bestSize=0;
    std::vector<cv::detail::ImageFeatures> recoveryFeatures;
    std::vector<cv::detail::MatchesInfo> recoveryPairs;
};
class ReportingMatcher : public cv::detail::BestOf2NearestMatcher {
    using Features=std::vector<cv::detail::ImageFeatures>;
    using Matches=std::vector<cv::detail::MatchesInfo>;
    StageReporter report_;
    std::string featureReport_;
    cv::Ptr<AdaptiveSift> detector_;
    float normalConfidence_,componentConfidence_;
    cv::Mat expectedOverlap_;
    bool recover_;
    VerifiedMatchCache* cache_;
    ground::Model* ground_;
    std::string groundReport_;
    const match_recovery::Data* guide_;
    std::mutex failuresMutex_;
    std::vector<std::pair<int,int>> rejectedKnnPairs_;
    struct PairLog {
        int i=0,j=0,matches=0,inliers=0;
        double confidence=0,ratio=0,coverageA=0,coverageB=0,medianError=-1;
        bool homography=false,accepted=false;
        int guidedHoldout=0,guidedHoldoutGood=0;
        std::string method,reason;
    };
    PairLog inspect(int i,int j,const cv::detail::MatchesInfo& m,const std::string& method)const{
        PairLog p;
        p.i=i;p.j=j;p.matches=static_cast<int>(m.matches.size());p.inliers=m.num_inliers;
        p.confidence=std::isfinite(m.confidence)?m.confidence:0;
        p.ratio=p.matches>0?static_cast<double>(p.inliers)/p.matches:0;
        p.homography=!m.H.empty() && cv::checkRange(m.H);
        p.method=method;
        if(p.matches<6)p.reason="too_few_descriptor_matches";
        else if(!p.homography)p.reason="no_valid_homography";
        else if(p.confidence==0 && p.inliers/(8.0+0.3*p.matches)>3.0)p.reason="high_confidence_suppressed_by_stock_matcher";
        else if(p.confidence<=normalConfidence_)p.reason="below_normal_connection_confidence";
        else {p.reason="normal_connection";p.accepted=true;}
        return p;
    }
    static double coverage(const std::vector<cv::Point2f>& points,const cv::Size& size){
        if(points.size()<3 || size.area()<=0)return 0;
        std::vector<cv::Point2f> hull;
        cv::convexHull(points,hull);
        return std::abs(cv::contourArea(hull))/static_cast<double>(size.area());
    }
    bool validate(const Features& features,const cv::detail::MatchesInfo& m,PairLog& p)const{
        // Apply the same geometric checks to every edge before camera estimation.
        // No invented keypoints, orientations, or inflated confidence values.
        p.accepted=false;
        if(!p.homography){p.reason="recovery_no_valid_homography";return false;}
        if(p.inliers<12 || p.ratio<0.20){p.reason="recovery_insufficient_geometric_inliers";return false;}
        if(p.confidence<=componentConfidence_){p.reason="recovery_confidence_too_low";return false;}
        const auto& a=features[p.i];const auto& b=features[p.j];
        std::vector<cv::Point2f> x,y;
        if(m.inliers_mask.size()!=m.matches.size()){p.reason="recovery_invalid_inlier_mask";return false;}
        for(size_t k=0;k<m.matches.size();++k){
            if(!m.inliers_mask[k])continue;
            const auto& match=m.matches[k];
            if(match.queryIdx<0 || match.trainIdx<0 || static_cast<size_t>(match.queryIdx)>=a.keypoints.size() ||
               static_cast<size_t>(match.trainIdx)>=b.keypoints.size()){p.reason="recovery_invalid_keypoint_index";return false;}
            x.push_back(a.keypoints[match.queryIdx].pt-cv::Point2f(a.img_size.width*0.5f,a.img_size.height*0.5f));
            y.push_back(b.keypoints[match.trainIdx].pt-cv::Point2f(b.img_size.width*0.5f,b.img_size.height*0.5f));
        }
        p.coverageA=coverage(x,a.img_size);p.coverageB=coverage(y,b.img_size);
        if(x.size()<12 || std::min(p.coverageA,p.coverageB)<0.0015){p.reason="recovery_inliers_too_clustered";return false;}
        cv::Mat inverse;
        if(cv::invert(m.H,inverse,cv::DECOMP_LU)==0 || !cv::checkRange(inverse)){p.reason="recovery_singular_homography";return false;}
        std::vector<cv::Point2f> predictedY,predictedX;
        cv::perspectiveTransform(x,predictedY,m.H);
        cv::perspectiveTransform(y,predictedX,inverse);
        std::vector<double> residuals;
        for(size_t k=0;k<x.size();++k){
            const double error=std::max(cv::norm(predictedY[k]-y[k]),cv::norm(predictedX[k]-x[k]));
            if(!std::isfinite(error)){p.reason="recovery_nonfinite_reprojection";return false;}
            residuals.push_back(error);
        }
        std::sort(residuals.begin(),residuals.end());
        p.medianError=residuals[residuals.size()/2];
        if(p.medianError>6.0){p.reason="recovery_excessive_reprojection_error";return false;}
        p.reason="validated_bridge_candidate";
        return true;
    }
    static std::vector<int> component(const Features& features,const Matches& pairs,float confidence){
        auto f=features;auto m=pairs;
        return cv::detail::leaveBiggestComponent(f,m,confidence);
    }
    bool expected(int i,int j)const{
        return expectedOverlap_.empty() || expectedOverlap_.at<uchar>(i,j)!=0;
    }
    void writeLog(std::ostream& f,const PairLog& p)const{
        f<<"{\"srcIndex\":"<<p.i<<",\"dstIndex\":"<<p.j
         <<",\"expectedOverlap\":"<<(expectedOverlap_.empty()?"null":expected(p.i,p.j)?"true":"false")
         <<",\"descriptorMatches\":"<<p.matches<<",\"inliers\":"<<p.inliers
         <<",\"inlierRatio\":"<<p.ratio<<",\"confidence\":"<<p.confidence
         <<",\"homography\":"<<(p.homography?"true":"false")
         <<",\"method\":\""<<p.method<<"\",\"reason\":\""<<p.reason<<"\""
         <<",\"accepted\":"<<(p.accepted?"true":"false")
         <<",\"coverageA\":"<<p.coverageA<<",\"coverageB\":"<<p.coverageB
         <<",\"medianSymmetricError\":"<<p.medianError
         <<",\"guidedHoldout\":"<<p.guidedHoldout<<",\"guidedHoldoutGood\":"<<p.guidedHoldoutGood<<"}";
    }
    Features featureView(const Features& features,bool dense,std::vector<int>* offsets=nullptr)const{
        Features view=features;
        if(offsets)offsets->assign(features.size(),0);
        for(size_t i=0;i<features.size();++i){
            const auto& frame=features[i];
            const int total=static_cast<int>(frame.keypoints.size());
            if(frame.descriptors.rows!=total)throw std::runtime_error("SIFT descriptor/keypoint count mismatch");
            const int baseline=i<detector_->baselineCounts.size()?detector_->baselineCounts[i]:total;
            if(baseline<0 || baseline>total)throw std::runtime_error("SIFT baseline index range changed");
            const int siftEnd=i<detector_->originalFeatureCounts.size()?detector_->originalFeatureCounts[i]:total;
            if(siftEnd<baseline||siftEnd>total)throw std::runtime_error("SIFT recovery index range changed");
            const int begin=dense && siftEnd>baseline?baseline:0;
            const int end=dense && siftEnd>baseline?siftEnd:baseline;
            view[i].keypoints.assign(frame.keypoints.begin()+begin,frame.keypoints.begin()+end);
            if(begin==end)view[i].descriptors.release();
            else view[i].descriptors=frame.descriptors.rowRange(begin,end);
            if(offsets)(*offsets)[i]=begin;
        }
        return view;
    }
    static bool sameBaseline(const Features& a,const Features& b){
        if(a.size()!=b.size())return false;
        for(size_t i=0;i<a.size();++i){
            if(a[i].img_size!=b[i].img_size || a[i].img_idx!=b[i].img_idx ||
               a[i].keypoints.size()!=b[i].keypoints.size())return false;
            for(size_t k=0;k<a[i].keypoints.size();++k){
                const auto& x=a[i].keypoints[k];const auto& y=b[i].keypoints[k];
                if(x.pt!=y.pt || x.size!=y.size || x.angle!=y.angle || x.octave!=y.octave)return false;
            }
        }
        return true;
    }
    static cv::detail::MatchesInfo remap(cv::detail::MatchesInfo m,int queryOffset,int trainOffset){
        for(auto& match:m.matches){match.queryIdx+=queryOffset;match.trainIdx+=trainOffset;}
        return m;
    }
    void recoverBridges(const Features& features,Matches& pairs,
                        std::vector<int>& connected,std::vector<PairLog>& recoveryLogs) {
        const int n=static_cast<int>(features.size());
        std::vector<int> offsets;
        auto dense=featureView(features,true,&offsets);
        // Never replace a verified baseline edge. Only connect disconnected frames.
        for(int pass=0;pass<n && connected.size()<features.size();++pass){
            report_("OpenCV: recovering "+std::to_string(features.size()-connected.size())+" disconnected frames");
            std::vector<uchar> inCore(n,0);
            for(int index:connected)inCore[index]=1;
            Mat candidates=Mat::zeros(n,n,CV_8U);
            int candidateCount=0;
            for(int i=0;i<n;++i)for(int j=i+1;j<n;++j)
                if(inCore[i]!=inCore[j] && expected(i,j) &&
                   dense[i].descriptors.rows>=2 && dense[j].descriptors.rows>=2){
                    candidates.at<uchar>(i,j)=candidates.at<uchar>(j,i)=1;++candidateCount;
                }
            if(candidateCount==0)break;
            UMat retryMask;candidates.copyTo(retryMask);
            struct Bridge {int i,j;double score;size_t log;cv::detail::MatchesInfo forward,reverse;};
            std::vector<Bridge> bridges;
            const float ratios[]={0.35f,0.30f,0.25f};
            const char* methods[]={"targeted_ratio_0.35","targeted_ratio_0.30","targeted_ratio_0.25"};
            for(int attempt=0;attempt<3;++attempt){
                report_("OpenCV: testing "+std::to_string(candidateCount)+" expected bridge pairs ("+methods[attempt]+")");
                Matches alternate;
                try{
                    cv::detail::BestOf2NearestMatcher retry(false,ratios[attempt],6,6,4.0);
                    retry(dense,alternate,retryMask);
                }catch(const cv::Exception&){
                    report_("OpenCV: bridge matching failed at this ratio");
                    continue;
                }
                if(alternate.size()!=pairs.size())continue;
                for(int i=0;i<n;++i)for(int j=i+1;j<n;++j){
                    if(!candidates.at<uchar>(i,j))continue;
                    const auto& m=alternate[i*n+j];
                    auto p=inspect(i,j,m,methods[attempt]);
                    bool valid=false;
                    try{valid=validate(dense,m,p);}
                    catch(const cv::Exception&){p.reason="recovery_geometry_exception";p.accepted=false;}
                    if(valid){
                        const double score=p.inliers*p.ratio*std::sqrt(std::min(p.coverageA,p.coverageB));
                        bridges.push_back({i,j,score,recoveryLogs.size(),
                            remap(m,offsets[i],offsets[j]),remap(alternate[j*n+i],offsets[j],offsets[i])});
                    }
                    recoveryLogs.push_back(p);
                }
            }
            std::sort(bridges.begin(),bridges.end(),[](const Bridge& a,const Bridge& b){return a.score>b.score;});
            std::vector<int> added(n,0);
            Mat used=Mat::zeros(n,n,CV_8U);
            for(const auto& bridge:bridges){
                const int i=bridge.i,j=bridge.j;
                const int missing=inCore[i]?j:i;
                if(added[missing]>=2 || used.at<uchar>(i,j)!=0 || !pairs[i*n+j].H.empty())continue;
                pairs[i*n+j]=bridge.forward;
                pairs[j*n+i]=bridge.reverse;
                used.at<uchar>(i,j)=1;++added[missing];
                recoveryLogs[bridge.log].accepted=true;
                recoveryLogs[bridge.log].reason="accepted_verified_bridge";
                report_("OpenCV: recovered frame "+std::to_string(missing+1)+" with "+std::to_string(recoveryLogs[bridge.log].inliers)+" geometric inliers");
            }
            auto next=component(features,pairs,componentConfidence_);
            if(next.size()<=connected.size())break;
            connected=std::move(next);
        }
    }
    void recoverGuided(const Features& features,Matches& pairs,std::vector<int>& connected,std::vector<PairLog>& logs){
        if(!guide_||guide_->edges.empty())return;
        const int n=int(features.size());
        struct Bridge {int a,b;double score;size_t log;cv::detail::MatchesInfo forward,reverse;bool corroborated=false;};
        std::vector<Bridge> bridges;
        for(const auto& e:guide_->edges){
            if(e.a<0||e.b<0||e.a>=n||e.b>=n||e.a==e.b||e.H.empty()||e.tracks.size()!=e.inliers.size())continue;
            if(e.a>=int(detector_->guideIndices.size())||e.b>=int(detector_->guideIndices.size()))continue;
            const auto& ia=detector_->guideIndices[e.a];const auto& ib=detector_->guideIndices[e.b];
            cv::detail::MatchesInfo m;
            m.src_img_idx=e.a;m.dst_img_idx=e.b;m.H=e.H.clone();
            for(size_t k=0;k<e.tracks.size();++k){
                const auto& t=e.tracks[k];
                if(t.a<0||t.b<0||t.a>=int(ia.size())||t.b>=int(ib.size())||ia[t.a]<0||ib[t.b]<0)continue;
                m.matches.emplace_back(ia[t.a],ib[t.b],float(1.-t.correlation));
                m.inliers_mask.push_back(e.inliers[k]);m.num_inliers+=e.inliers[k]!=0;
            }
            m.confidence=std::min(1.5, m.num_inliers/(8.+.3*m.matches.size()));
            auto p=inspect(e.a,e.b,m,"pose_guided_pixel_tracks");
            p.guidedHoldout=e.held;p.guidedHoldoutGood=e.heldGood;
            bool valid=false;try{valid=validate(features,m,p);}catch(const cv::Exception&){p.reason="guided_geometry_exception";}
            if(valid){
                cv::detail::MatchesInfo reverse=m;reverse.src_img_idx=e.b;reverse.dst_img_idx=e.a;
                cv::Mat reverseH;
                if(cv::invert(m.H,reverseH,cv::DECOMP_LU)==0)valid=false;
                else reverse.H=reverseH;
                for(auto& d:reverse.matches)std::swap(d.queryIdx,d.trainIdx);
                if(valid){
                    double score=p.inliers*p.ratio*std::sqrt(std::min(p.coverageA,p.coverageB));
                    bridges.push_back({e.a,e.b,score,logs.size(),m,reverse,e.corroborated});
                    p.reason="validated_guided_candidate";
                }
            }
            logs.push_back(p);
        }
        std::sort(bridges.begin(),bridges.end(),[](const Bridge& a,const Bridge& b){return a.score>b.score;});
        // A maximum-quality bridge forest, never replacing an already
        // verified edge or adding an unnecessary competing camera constraint.
        for(int step=0;step<n&&connected.size()<features.size();++step){
            std::vector<uchar> core(n,0);for(int i:connected)core[i]=1;
            bool found=false;
            for(const auto& b:bridges){
                if(core[b.a]==core[b.b]||!pairs[b.a*n+b.b].H.empty())continue;
                pairs[b.a*n+b.b]=b.forward;pairs[b.b*n+b.a]=b.reverse;
                auto next=component(features,pairs,componentConfidence_);
                if(next.size()<=connected.size()){
                    pairs[b.a*n+b.b]=cv::detail::MatchesInfo();pairs[b.b*n+b.a]=cv::detail::MatchesInfo();continue;
                }
                connected=std::move(next);logs[b.log].accepted=true;logs[b.log].reason="accepted_pixel_verified_pose_bridge";
                report_("OpenCV: pose-guided pixel matches connected "+std::to_string(connected.size())+"/"+std::to_string(n)+" frames");
                found=true;break;
            }
            if(!found)break;
        }
        // The progressive tracker independently confirmed these additional
        // anchor links in a common pose chart. Keep them for global bundle
        // adjustment rather than reducing successful recovery to a tree.
        std::vector<uchar> core(n,0);for(int i:connected)core[i]=1;
        for(const auto& b:bridges)if(b.corroborated&&core[b.a]&&core[b.b]&&pairs[b.a*n+b.b].H.empty()){
            pairs[b.a*n+b.b]=b.forward;pairs[b.b*n+b.a]=b.reverse;
            logs[b.log].accepted=true;logs[b.log].reason="accepted_independent_anchor_confirmation";
        }
    }
public:
    ReportingMatcher(const StageReporter& report,const std::string& featureReport,
                     const cv::Ptr<AdaptiveSift>& detector,float matchConfidence,float normalConfidence,
                     float componentConfidence,const cv::Mat& expectedOverlap,bool recover,VerifiedMatchCache* cache,ground::Model* ground,const std::string& groundReport,const match_recovery::Data* guide=nullptr)
        :BestOf2NearestMatcher(false,matchConfidence),report_(report),featureReport_(featureReport),
         detector_(detector),normalConfidence_(normalConfidence),componentConfidence_(componentConfidence),
         expectedOverlap_(expectedOverlap),recover_(recover),cache_(cache),ground_(ground),groundReport_(groundReport),guide_(guide){}
protected:
    void match(const cv::detail::ImageFeatures& a,const cv::detail::ImageFeatures& b,
               cv::detail::MatchesInfo& info) override {
        if(a.descriptors.rows<2 || b.descriptors.rows<2)return;
        try{
            cv::detail::BestOf2NearestMatcher::match(a,b,info);
        }catch(const cv::Exception& e){
            if(e.code!=cv::Error::StsAssert || std::string(e.what()).find("knn <= index_->size()")==std::string::npos)throw;
            info=cv::detail::MatchesInfo();
            std::lock_guard<std::mutex> lock(failuresMutex_);
            rejectedKnnPairs_.emplace_back(a.img_idx,b.img_idx);
        }
    }
    void match(const Features& features,Matches& pairs,const cv::UMat& mask) override {
        const int count=static_cast<int>(features.size());
        Mat safe;
        if(mask.empty())safe=Mat::ones(count,count,CV_8U);
        else safe=mask.getMat(ACCESS_READ).clone();
        const auto baseline=featureView(features,false);
        bool cacheReused=cache_ && cache_->ready && sameBaseline(baseline,cache_->baseline);
        int requested=0,eligible=0,weak=0;
        std::vector<int> insufficient,connected,connectedBeforeRecovery;
        std::vector<PairLog> pairLogs,recoveryLogs;
        for(int i=0;i<count;++i)for(int j=i+1;j<count;++j)
            if(safe.at<uchar>(i,j)!=0)++requested;
        for(int i=0;i<count;++i){
            if(baseline[i].descriptors.rows<2 || baseline[i].keypoints.size()<2){
                safe.row(i).setTo(Scalar::all(0));safe.col(i).setTo(Scalar::all(0));
            }
            if(features[i].descriptors.rows<2 || features[i].keypoints.size()<2){
                ++weak;insufficient.push_back(i);
            }
        }
        for(int i=0;i<count;++i)for(int j=i+1;j<count;++j)
            if(safe.at<uchar>(i,j)!=0)++eligible;
        rejectedKnnPairs_.clear();
        auto saveFeatures=[&](bool finished){
            std::lock_guard<std::mutex> lock(failuresMutex_);
            std::ofstream f(featureReport_);
            f<<"{\"candidatePairsBeforeGuard\":"<<requested
             <<",\"candidatePairsAfterGuard\":"<<eligible
             <<",\"insufficientFeatureFrames\":"<<weak
             <<",\"baselineCacheReused\":"<<(cacheReused?"true":"false")
             <<",\"expectedConnectionConfidence\":"<<componentConfidence_
             <<",\"normalConnectionConfidence\":"<<normalConfidence_
             <<",\"finalConnectionConfidence\":"<<componentConfidence_
             <<",\"matchingCompleted\":"<<(finished?"true":"false")
             <<",\"frames\":[";
            for(int i=0;i<count;++i){
                if(i)f<<",";
                const auto& feature=features[i];
                f<<"{\"index\":"<<i<<",\"keypoints\":"<<feature.keypoints.size()
                 <<",\"descriptors\":"<<feature.descriptors.rows
                 <<",\"baselineKeypoints\":"<<baseline[i].keypoints.size()
                 <<",\"additionalKeypoints\":"<<(feature.keypoints.size()-baseline[i].keypoints.size())
                 <<",\"poseGuidedKeypoints\":"<<(feature.keypoints.size()-(i<int(detector_->originalFeatureCounts.size())?detector_->originalFeatureCounts[i]:feature.keypoints.size()))
                 <<",\"denseContrastThreshold\":"<<(i<int(detector_->denseCounts.size())&&detector_->denseCounts[i]>0?0.01:0.0)
                 <<",\"initialKeypoints\":"<<(i<static_cast<int>(detector_->initialCounts.size())?detector_->initialCounts[i]:-1)
                 <<",\"siftContrastThreshold\":"<<(i<static_cast<int>(detector_->selectedThresholds.size())?detector_->selectedThresholds[i]:-1)
                 <<",\"siftFeatureCap\":"<<(i<static_cast<int>(detector_->selectedCaps.size())?detector_->selectedCaps[i]:-1)
                 <<",\"insufficientFeatures\":"
                 <<((feature.descriptors.rows<2 || feature.keypoints.size()<2)?"true":"false")<<"}";
            }
            f<<"],\"connectedBeforeRecovery\":[";
            for(size_t i=0;i<connectedBeforeRecovery.size();++i){if(i)f<<",";f<<connectedBeforeRecovery[i];}
            f<<"],\"connectedBeforeOptimization\":[";
            for(size_t i=0;i<connected.size();++i){if(i)f<<",";f<<connected[i];}
            f<<"],\"rejectedKnnPairs\":[";
            for(size_t i=0;i<rejectedKnnPairs_.size();++i){if(i)f<<",";f<<"["<<rejectedKnnPairs_[i].first<<","<<rejectedKnnPairs_[i].second<<"]";}
            f<<"],\"pairMatches\":[";
            for(size_t i=0;i<pairLogs.size();++i){if(i)f<<",";writeLog(f,pairLogs[i]);}
            f<<"],\"recoveryPairs\":[";
            for(size_t i=0;i<recoveryLogs.size();++i){if(i)f<<",";writeLog(f,recoveryLogs[i]);}
            f<<"]}";
        };
        saveFeatures(false);
        if(cacheReused){
            report_("OpenCV: retaining verified baseline matches");
            pairs=cache_->pairs;
        }else{
            report_("OpenCV: matching "+std::to_string(eligible)+" baseline candidate pairs");
            UMat eligibleMask;safe.copyTo(eligibleMask);
            cv::detail::FeaturesMatcher::match(baseline,pairs,eligibleMask);
        }
        report_("OpenCV: validating image match geometry");
        for(int i=0;i<count;++i)for(int j=i+1;j<count;++j){
            const int k=i*count+j;
            if(safe.at<uchar>(i,j)==0 && pairs[k].H.empty())continue;
            auto p=inspect(i,j,pairs[k],cacheReused?"cached_baseline":"normal_matcher");
            bool valid=false;
            try{
                valid=validate(baseline,pairs[k],p);
                if(valid && !expected(i,j) && p.confidence<=normalConfidence_){
                    valid=false;p.reason="unexpected_overlap_below_confidence";
                }
            }catch(const cv::Exception&){p.reason="baseline_geometry_exception";p.accepted=false;}
            if(valid){p.accepted=true;p.reason="accepted_verified_baseline";}
            else{
                p.accepted=false;
                // Estimator can access H irrespective of confidence; remove rejected H entirely.
                pairs[k]=cv::detail::MatchesInfo();
                pairs[j*count+i]=cv::detail::MatchesInfo();
            }
            pairLogs.push_back(p);
        }
        if(cache_ && !cacheReused){
            cache_->baseline=baseline;cache_->pairs=pairs;cache_->ready=true;
        }
        connectedBeforeRecovery=component(features,pairs,componentConfidence_);
        connected=connectedBeforeRecovery;
        if(recover_ && connected.size()!=features.size())
            recoverBridges(features,pairs,connected,recoveryLogs);
        if(recover_ && connected.size()!=features.size() && guide_){
            report_("OpenCV: validating pose-guided image tracks for disconnected components");
            recoverGuided(features,pairs,connected,recoveryLogs);
        }
        saveFeatures(true);
        if(cache_&&cache_->preservePartial&&connected.size()>=2&&connected.size()>=cache_->bestSize){
            cache_->bestSize=connected.size();
            cache_->recoveryFeatures=features;cache_->recoveryPairs=pairs;
        }
        if(connected.size()!=features.size())throw IncompleteComponent(connected);
        if(cache_){
            cache_->geometry.clear();
            for(int i=0;i<count;++i)for(int j=i+1;j<count;++j){
                const auto& link=pairs[i*count+j];
                if(link.H.empty()||link.confidence<=componentConfidence_||link.inliers_mask.size()!=link.matches.size())continue;
                // The mesh uses only inliers from the already verified match graph.
                const int stride=std::max(1,link.num_inliers/180);
                int seen=0;
                for(size_t k=0;k<link.matches.size();++k){
                    if(!link.inliers_mask[k]||seen++%stride!=0)continue;
                    const auto& m=link.matches[k];
                    if(m.queryIdx<0||m.trainIdx<0||static_cast<size_t>(m.queryIdx)>=features[i].keypoints.size()||
                       static_cast<size_t>(m.trainIdx)>=features[j].keypoints.size())continue;
                    cache_->geometry.push_back({i,j,features[i].keypoints[m.queryIdx].pt,features[j].keypoints[m.trainIdx].pt,
                                                static_cast<float>(std::min(1.5,link.confidence))});
                }
            }
        }
        if(ground_&&cache_&&ground_->ready){
            ground_->addVerified(cache_->geometry);
            for(const auto& edge:ground_->edges)if(edge.reason=="conflicts_with_independent_line_match"){
                int i=edge.a,j=edge.b;auto ab=pairs[i*count+j],ba=pairs[j*count+i];
                pairs[i*count+j]=MatchesInfo();pairs[j*count+i]=MatchesInfo();
                if(component(features,pairs,componentConfidence_).size()!=features.size()){
                    pairs[i*count+j]=ab;pairs[j*count+i]=ba;
                }else{
                    ++ground_->rotationRejected;
                    for(auto& log:pairLogs)if(log.i==i&&log.j==j){log.accepted=false;log.reason="rejected_by_independent_ground_lines";}
                    for(auto& log:recoveryLogs)if(log.i==i&&log.j==j){log.accepted=false;log.reason="rejected_by_independent_ground_lines";}
                }
            }
            ground_->save(groundReport_);saveFeatures(true);
            report_("OpenCV: checked verified camera matches against independent ground lines");
        }
        if(cache_&&cache_->preservePartial){
            cache_->recoveryFeatures=features;cache_->recoveryPairs=pairs;
        }
        report_("OpenCV: all images connected; estimating camera rotations");
    }
};
// Hierarchical initialization uses only OpenCV feature matches and camera
// estimators. Every original image is retained for the final joint solve.
class GroupedEstimator : public cv::detail::Estimator {
    using Features = std::vector<cv::detail::ImageFeatures>;
    using Matches = std::vector<cv::detail::MatchesInfo>;
    using Cameras = std::vector<cv::detail::CameraParams>;
    StageReporter report_;
    std::vector<int> targetIds_;
    float confidence_;
    int localIterations_;
    bool &used_, &fallback_;
    int &completed_;
    bool reliable(const cv::detail::MatchesInfo& m) const {
        return !m.H.empty() && m.num_inliers>=4 && m.confidence>confidence_;
    }
    bool subset(const Features& features,const Matches& pairs,const std::vector<int>& ids,
                Features& local,Matches& links) const {
        const size_t total=features.size(),count=ids.size();
        if(count<2 || pairs.size()!=total*total)return false;
        local.clear();
        links.assign(count*count,cv::detail::MatchesInfo());
        for(size_t i=0;i<count;++i){
            local.push_back(features[ids[i]]);
            local.back().img_idx=static_cast<int>(i);
            for(size_t j=0;j<count;++j){
                if(i==j)continue;
                const auto& original=pairs[ids[i]*total+ids[j]];
                if(!reliable(original))continue;
                auto& link=links[i*count+j];
                link=original;
                link.src_img_idx=static_cast<int>(i);
                link.dst_img_idx=static_cast<int>(j);
            }
        }
        auto f=local;
        auto m=links;
        return cv::detail::leaveBiggestComponent(f,m,confidence_).size()==count;
    }
    bool solve(const Features& local,const Matches& links,Cameras& solved) const {
        cv::detail::HomographyBasedEstimator estimator;
        if(!estimator(local,links,solved) || solved.size()!=local.size())return false;
        for(auto& camera:solved)camera.R.convertTo(camera.R,CV_32F);
        cv::detail::BundleAdjusterRay adjuster;
        adjuster.setConfThresh(confidence_);
        adjuster.setTermCriteria(cv::TermCriteria(cv::TermCriteria::COUNT|cv::TermCriteria::EPS,localIterations_,1e-6));
        if(!adjuster(local,links,solved))return false;
        for(const auto& camera:solved)
            if(!std::isfinite(camera.focal) || camera.focal<=0 ||
               camera.R.rows!=3 || camera.R.cols!=3 || !cv::checkRange(camera.R))return false;
        return true;
    }
    bool attach(const Features& features,const Matches& pairs,const std::vector<int>& fresh,
                const std::vector<int>& anchors,Cameras& global,const std::string& name) {
        report_("OpenCV: aligning "+name+" ("+std::to_string(fresh.size())+" new frames)");
        // Select the strongest shared original photographs. Add more anchors
        // only if necessary for connectivity; never remove a new frame.
        const size_t total=features.size();
        std::vector<std::pair<double,int>> ranked;
        for(int a:anchors){
            double strength=0;
            for(int b:fresh){
                const auto& link=pairs[a*total+b];
                if(reliable(link))strength+=link.num_inliers*link.confidence;
            }
            if(strength>0)ranked.emplace_back(strength,a);
        }
        std::sort(ranked.begin(),ranked.end(),[](const std::pair<double,int>& a,const std::pair<double,int>& b){return a.first>b.first;});
        if(ranked.empty())return false;
        std::vector<int> ids=fresh;
        Features local;
        Matches links;
        bool connected=false;
        for(size_t i=0;i<ranked.size();++i){
            ids.push_back(ranked[i].second);
            if(i+1>=std::min<size_t>(3,ranked.size()) && subset(features,pairs,ids,local,links)){
                connected=true;break;
            }
        }
        if(!connected)return false;
        Cameras solved;
        if(!solve(local,links,solved))return false;
        // Both solutions have arbitrary world coordinate origins. Shared
        // anchor rotations define the frame change; project their average to
        // the nearest proper rotation with OpenCV SVD. No sensor pose input.
        cv::Mat sum=cv::Mat::zeros(3,3,CV_32F);
        for(size_t i=fresh.size();i<ids.size();++i){
            cv::Mat alignment=global[ids[i]].R * solved[i].R.t();
            sum+=alignment;
        }
        cv::SVD svd(sum,cv::SVD::FULL_UV);
        cv::Mat rotation=svd.u*svd.vt;
        if(cv::determinant(rotation)<0){
            cv::Mat last=svd.u.col(2);
            last*=-1;
            rotation=svd.u*svd.vt;
        }
        if(!cv::checkRange(rotation))return false;
        for(size_t i=0;i<fresh.size();++i){
            cv::Mat aligned=rotation*solved[i].R;
            global[fresh[i]]=solved[i];
            global[fresh[i]].R=aligned;
        }
        ++completed_;
        report_("OpenCV: "+name+" aligned using "+std::to_string(ids.size()-fresh.size())+" shared anchors");
        return true;
    }
    bool grouped(const Features& features,const Matches& pairs,Cameras& cameras) {
        if(features.size()!=28 || targetIds_.size()!=features.size() || pairs.size()!=features.size()*features.size())return false;
        std::vector<int> middle,upper,lower,ceiling,floor;
        for(size_t i=0;i<targetIds_.size();++i){
            int id=targetIds_[i];
            if(id==0)floor.push_back(i);
            else if(id>=1 && id<=8)lower.push_back(i);
            else if(id>=9 && id<=18)middle.push_back(i);
            else if(id>=19 && id<=26)upper.push_back(i);
            else if(id==27)ceiling.push_back(i);
            else return false;
        }
        if(middle.size()!=10 || upper.size()!=8 || lower.size()!=8 || ceiling.size()!=1 || floor.size()!=1)return false;
        report_("OpenCV: solving middle ring (10 frames)");
        Features local;
        Matches links;
        Cameras solved;
        if(!subset(features,pairs,middle,local,links) || !solve(local,links,solved))return false;
        cameras.assign(features.size(),cv::detail::CameraParams());
        for(size_t i=0;i<middle.size();++i)cameras[middle[i]]=solved[i];
        ++completed_;
        report_("OpenCV: middle ring aligned");
        if(!attach(features,pairs,upper,middle,cameras,"upper ring"))return false;
        if(!attach(features,pairs,lower,middle,cameras,"lower ring"))return false;
        if(!attach(features,pairs,ceiling,upper,cameras,"ceiling"))return false;
        if(!attach(features,pairs,floor,lower,cameras,"floor"))return false;
        report_("OpenCV: all five sections aligned; refining all 28 original cameras");
        return true;
    }
public:
    GroupedEstimator(const StageReporter& report,std::vector<int> targetIds,float confidence,int maxIterations,
                     bool* used,bool* fallback,int* completed)
        :report_(report),targetIds_(std::move(targetIds)),confidence_(confidence),
         localIterations_(maxIterations>0?std::min(25,maxIterations):25),used_(*used),fallback_(*fallback),completed_(*completed){}
protected:
    bool estimate(const Features& features,const Matches& pairs,Cameras& cameras) override {
        try{
            if(grouped(features,pairs,cameras)){used_=true;return true;}
        }catch(const cv::Exception&){
            // Failure to initialize one group is not permission to omit it.
            // Reuse the identical full match graph with the standard estimator.
        }
        fallback_=true;
        report_("OpenCV: grouped initialization incomplete; using full-image camera solve");
        cameras.clear();
        cv::detail::HomographyBasedEstimator estimator;
        return estimator(features,pairs,cameras);
    }
};


namespace sphere_parallax {
// Pairwise, held-out geometric diagnosis. A camera rotation moves all bearing
// rays rigidly. Translation through a scene with varying depths produces
// spatially inconsistent residuals that cannot be fixed by one rotation.
// This module deliberately does NOT alter cameras or warp pixels.
struct Sample {cv::Vec3d a,b;cv::Point2f pixel;int cell;};
inline double angle(const cv::Vec3d& a,const cv::Vec3d& b){
    return std::acos(std::clamp(a.dot(b),-1.,1.));
}
inline double median(std::vector<double> x){
    if(x.empty())return 0.;
    size_t m=x.size()/2;std::nth_element(x.begin(),x.begin()+m,x.end());
    return x[m];
}
inline void diagnose(const std::vector<cv::detail::ImageFeatures>& features,
                     const std::vector<cv::detail::MatchesInfo>& pairs,
                     const std::vector<cv::detail::CameraParams>& cameras,
                     const std::function<void(const std::string&)>& report){
    const int n=int(cameras.size());
    if(n<2||int(features.size())!=n||int(pairs.size())!=n*n)return;
    int registration=0,parallax=0,uncertain=0,analyzed=0;
    std::vector<std::pair<double,std::string>> ranked;
    for(int i=0;i<n;++i)for(int j=i+1;j<n;++j){
        const auto& match=pairs[i*n+j];
        if(match.inliers_mask.size()!=match.matches.size()||match.num_inliers<24)continue;
        const auto& ca=cameras[i],&cb=cameras[j];
        if(ca.focal<=0||cb.focal<=0)continue;
        cv::Mat ma,mb;ca.R.convertTo(ma,CV_64F);cb.R.convertTo(mb,CV_64F);
        cv::Matx33d Ra(ma),Rb(mb);
        std::vector<Sample> train,hold;
        const auto& fa=features[i],&fb=features[j];
        const double w=std::max(1,fa.img_size.width),h=std::max(1,fa.img_size.height);
        for(size_t k=0;k<match.matches.size();++k){
            if(!match.inliers_mask[k])continue;
            const auto& m=match.matches[k];
            if(m.queryIdx<0||m.trainIdx<0||m.queryIdx>=int(fa.keypoints.size())||m.trainIdx>=int(fb.keypoints.size()))continue;
            cv::Point2f p=fa.keypoints[m.queryIdx].pt,q=fb.keypoints[m.trainIdx].pt;
            cv::Vec3d a((p.x-ca.ppx)/ca.focal,(p.y-ca.ppy)/ca.focal,1.),
                      b((q.x-cb.ppx)/cb.focal,(q.y-cb.ppy)/cb.focal,1.);
            a=Ra*(a/cv::norm(a));b=Rb*(b/cv::norm(b));
            int cell=std::clamp(int(p.x/w*4),0,3)+4*std::clamp(int(p.y/h*3),0,2);
            Sample sample{a,b,p,cell};
            // Deterministic spatially interleaved holdout, not a random seed.
            if((k%5)==0)hold.push_back(sample);else train.push_back(sample);
        }
        if(train.size()<20||hold.size()<8)continue;
        // Estimate the single rigid rotation which best explains all training
        // rays (orthogonal Procrustes). This is a DIAGNOSTIC only.
        cv::Mat H=cv::Mat::zeros(3,3,CV_64F);
        for(const auto& p:train){
            for(int y=0;y<3;++y)for(int x=0;x<3;++x)
                H.at<double>(y,x)+=p.a[y]*p.b[x];
        }
        cv::SVD svd(H,cv::SVD::FULL_UV);
        cv::Mat Q=svd.u*svd.vt;
        if(cv::determinant(Q)<0){
            cv::Mat U=svd.u.clone();U.col(2)*=-1;Q=U*svd.vt;
        }
        cv::Matx33d rotation(Q);
        auto score=[&](const std::vector<Sample>& data,bool fitted){
            std::vector<double> errors;errors.reserve(data.size());
            for(const auto& p:data)errors.push_back(angle(p.a,fitted?rotation*p.b:p.b));
            return median(std::move(errors));
        };
        double before=score(hold,false),after=score(hold,true);
        std::array<std::vector<double>,12> cells;
        for(const auto& p:hold)cells[p.cell].push_back(angle(p.a,rotation*p.b));
        std::vector<double> medians;
        for(const auto& c:cells)if(c.size()>=2)medians.push_back(median(c));
        if(medians.size()<3)continue;
        ++analyzed;
        const double spatialSpread=*std::max_element(medians.begin(),medians.end())-
                                   *std::min_element(medians.begin(),medians.end());
        const double globalGain=before-after;
        // Classify only when a meaningful signal survives held-out testing.
        // Rotation-correctable errors have a coherent global rigid solution;
        // depth-dependent parallax retains heterogeneous local residuals.
        std::string kind="uncertain";
        if(globalGain>.0026&&after<before*.70&&spatialSpread<.009){
            kind="registration";++registration;
        }else if(after>.0044&&spatialSpread>.006&&globalGain<spatialSpread*.75){
            kind="parallax_candidate";++parallax;
        }else ++uncertain;
        double severity=after+spatialSpread;
        ranked.push_back({severity,"pair="+std::to_string(i)+":"+std::to_string(j)+
            " kind="+kind+" heldout="+std::to_string(hold.size())+
            " rigidBeforeDeg="+std::to_string(before*180/CV_PI)+
            " rigidAfterDeg="+std::to_string(after*180/CV_PI)+
            " spatialSpreadDeg="+std::to_string(spatialSpread*180/CV_PI)});
    }
    std::sort(ranked.begin(),ranked.end(),[](const auto& a,const auto& b){return a.first>b.first;});
    report("ParallaxDiagnosis: analyzed="+std::to_string(analyzed)+
        " rotationCandidates="+std::to_string(registration)+
        " parallaxCandidates="+std::to_string(parallax)+
        " uncertain="+std::to_string(uncertain)+
        " (diagnostic only; no unvalidated local warps)");
    for(size_t k=0;k<std::min<size_t>(ranked.size(),12);++k)
        report("ParallaxDiagnosis: "+ranked[k].second);
}
}

class ReportingBundleAdjuster : public cv::detail::BundleAdjusterRay {
    StageReporter report_;
    const std::vector<cv::Mat>& sourceImages_;
public:
    ReportingBundleAdjuster(const StageReporter& report,int maxIterations,const std::vector<cv::Mat>& images):report_(report),sourceImages_(images){
        if(maxIterations>0) setTermCriteria(cv::TermCriteria(cv::TermCriteria::COUNT|cv::TermCriteria::EPS,maxIterations,1e-6));
    }
protected:
    bool estimate(const std::vector<cv::detail::ImageFeatures>& features,
                  const std::vector<cv::detail::MatchesInfo>& pairs,
                  std::vector<cv::detail::CameraParams>& cameras) override {
        report_("OpenCV: optimizing camera alignment ("+std::to_string(cameras.size())+" cameras)");
        const bool ok=cv::detail::BundleAdjusterBase::estimate(features,pairs,cameras);
        if(ok && cameras.size()==features.size() && cameras.size()>1){
            // Experimental robust global rotation refinement, applied to the
            // actual OpenCV camera solution. Retain the baseline unless both
            // fitting and held-out feature rays improve.
            struct RayPair {int a,b;cv::Vec3d u,v;double weight;};
            std::vector<RayPair> training,heldOut;
            const int n=static_cast<int>(cameras.size());
            for(int a=0;a<n;++a)for(int b=a+1;b<n;++b){
                const auto& pair=pairs[a*n+b];
                const auto& correspondences=pair.matches;
                const auto& mask=pair.inliers_mask;
                if(mask.size()!=correspondences.size())continue;
                int added=0;
                for(size_t k=0;k<correspondences.size();++k){
                    if(!mask[k] || (++added%3)!=0)continue;
                    const auto& m=correspondences[k];
                    if(m.queryIdx<0||m.trainIdx<0||
                       m.queryIdx>=static_cast<int>(features[a].keypoints.size())||
                       m.trainIdx>=static_cast<int>(features[b].keypoints.size()))continue;
                    const auto& p=features[a].keypoints[m.queryIdx].pt;
                    const auto& q=features[b].keypoints[m.trainIdx].pt;
                    const auto& ca=cameras[a];const auto& cb=cameras[b];
                    if(ca.focal<=0||cb.focal<=0)continue;
                    cv::Vec3d u((p.x-ca.ppx)/ca.focal,(p.y-ca.ppy)/ca.focal,1);
                    cv::Vec3d v((q.x-cb.ppx)/cb.focal,(q.y-cb.ppy)/cb.focal,1);
                    u/=cv::norm(u);v/=cv::norm(v);
                    RayPair item{a,b,u,v,1.0};
                    if((k%5)==0)heldOut.push_back(item);else training.push_back(item);
                }
            }
            if(training.size()>=static_cast<size_t>(n*5)&&heldOut.size()>=static_cast<size_t>(n)){
                std::vector<cv::Matx33d> baseline(n);
                for(int i=0;i<n;++i){cv::Mat rotation;cameras[i].R.convertTo(rotation,CV_64F);
                    baseline[i]=rotation;}
                auto score=[&](const std::vector<cv::Matx33d>& rotations,const std::vector<RayPair>& data){
                    double sum=0;for(const auto& p:data){
                        const cv::Vec3d u=rotations[p.a]*p.u,v=rotations[p.b]*p.v;
                        const double angle=std::acos(std::clamp(u.dot(v),-1.0,1.0));
                        sum+=angle*angle;
                    }
                    return std::sqrt(sum/std::max<size_t>(1,data.size()));
                };
                const double beforeTrain=score(baseline,training),beforeHeld=score(baseline,heldOut);
                std::vector<cv::Matx33d> rotations=baseline;
                std::vector<cv::Vec3d> corrections(n,cv::Vec3d(0,0,0));
                for(int iteration=0;iteration<50;++iteration){
                    std::vector<cv::Vec3d> gradients(n,cv::Vec3d(0,0,0));
                    std::vector<double> weights(n,12.0);
                    for(const auto& p:training){
                        const cv::Vec3d u=rotations[p.a]*p.u,v=rotations[p.b]*p.v;
                        const double angle=std::acos(std::clamp(u.dot(v),-1.0,1.0));
                        const double w=std::min(1.0,0.02618/std::max(1e-8,angle));
                        const cv::Vec3d g=u.cross(v)*w;
                        gradients[p.a]+=g;gradients[p.b]-=g;
                        weights[p.a]+=w;weights[p.b]+=w;
                    }
                    // Fix the first camera to eliminate the global rotation gauge.
                    for(int i=1;i<n;++i){
                        cv::Vec3d delta=gradients[i]*(0.12/weights[i]);
                        cv::Vec3d next=corrections[i]+delta;
                        const double magnitude=cv::norm(next);
                        if(magnitude>0.05236)next*=0.05236/magnitude;
                        corrections[i]=next;
                        cv::Mat update;cv::Rodrigues(next,update);
                        rotations[i]=cv::Matx33d(update)*baseline[i];
                    }
                }
                const double afterTrain=score(rotations,training),afterHeld=score(rotations,heldOut);
                const bool accepted=std::isfinite(afterTrain)&&std::isfinite(afterHeld)&&
                    afterTrain<beforeTrain*0.98&&afterHeld<beforeHeld*0.98;
                report_(std::string("RotationGraph: ")+(accepted?"applied":"rejected")+
                    " train="+std::to_string(beforeTrain*180/CV_PI)+"->"+
                    std::to_string(afterTrain*180/CV_PI)+" heldOut="+
                    std::to_string(beforeHeld*180/CV_PI)+"->"+
                    std::to_string(afterHeld*180/CV_PI));
                if(accepted)for(int i=0;i<n;++i)cv::Mat(rotations[i]).convertTo(cameras[i].R,CV_32F);
            }else report_("RotationGraph: insufficient independent inlier rays; baseline retained");
        }
        if(ok){
            try{sphere_line_registration::refine(sourceImages_,features,pairs,cameras,report_);}
            catch(const cv::Exception& e){report_(std::string("StructuralRegistration: OpenCV error, baseline retained: ")+e.what());}
            catch(const std::exception& e){report_(std::string("StructuralRegistration: error, baseline retained: ")+e.what());}
        }
        if(ok){
            try{sphere_parallax::diagnose(features,pairs,cameras,report_);}
            catch(const cv::Exception& e){report_(std::string("ParallaxDiagnosis: skipped: ")+e.what());}
        }
        report_("OpenCV: camera optimization complete");
        return ok;
    }
};


 // All rotations remain OpenCV's solution. Only a common world-frame rotation
 // is applied after the solve, using the known ring labels to establish down.
static cv::Vec3d cameraDirection(const CameraParams& camera){
    Mat R;camera.R.convertTo(R,CV_64F);
    cv::Vec3d d(R.at<double>(0,2),R.at<double>(1,2),R.at<double>(2,2));
    const double n=cv::norm(d);
    if(!std::isfinite(n)||n<1e-8)throw std::runtime_error("Invalid camera direction");
    return d/n;
}
static cv::Mat orientSphere(std::vector<CameraParams>& cameras,const std::vector<int>& included,
                            const std::vector<int>& targets,cv::Vec3d& down,bool& applied){
    Mat Q=Mat::eye(3,3,CV_32F);
    down=cv::Vec3d(0,1,0);applied=false;
    if(targets.size()!=28||cameras.size()!=included.size()||cameras.size()<6)return Q;
    cv::Vec3d lower(0,0,0),upper(0,0,0);
    Mat covariance=Mat::zeros(3,3,CV_64F);
    for(size_t i=0;i<cameras.size();++i){
        const int id=targets.at(included[i]);
        const auto d=cameraDirection(cameras[i]);
        if(id>=1&&id<=8)lower+=d;
        else if(id>=19&&id<=26)upper+=d;
        else if(id>=9&&id<=18)
            for(int r=0;r<3;++r)for(int c=0;c<3;++c)covariance.at<double>(r,c)+=d[r]*d[c];
    }
    auto ringDown=lower-upper;
    const double separation=cv::norm(ringDown);
    if(!std::isfinite(separation)||separation<1e-6)return Q;
    ringDown/=separation;
    Mat values,vectors;
    if(!cv::eigen(covariance,values,vectors))return Q;
    down=cv::Vec3d(vectors.at<double>(2,0),vectors.at<double>(2,1),vectors.at<double>(2,2));
    if(down.dot(ringDown)<0)down=-down;
    // If the middle ring is not a good plane, rely on the two ring means.
    if(down.dot(ringDown)<0.5 || values.at<double>(1)<0.5 ||
       values.at<double>(2)>0.5*values.at<double>(1))down=ringDown;
    down/=cv::norm(down);
    cv::Vec3d forward(0,0,1);
    forward-=down*forward.dot(down);
    if(cv::norm(forward)<1e-6){forward=cv::Vec3d(1,0,0);forward-=down*forward.dot(down);}
    forward/=cv::norm(forward);
    cv::Vec3d right=down.cross(forward);
    right/=cv::norm(right);
    forward=right.cross(down);
    Matx33d rotation(right[0],right[1],right[2],down[0],down[1],down[2],forward[0],forward[1],forward[2]);
    Mat(rotation).convertTo(Q,CV_32F);
    for(auto& camera:cameras){
        Mat R;camera.R.convertTo(R,CV_32F);
        camera.R=Q*R;
    }
    applied=true;
    return Q;
}


// One rigid world rotation for the entire horizontal ring. Camera centers
// and relative rotations remain exactly as estimated by OpenCV.
static panorama_level::Vec levelVec(const Vec3d& v){return {v[0],v[1],v[2]};}
static Vec3d cvVec(const panorama_level::Vec& v){return Vec3d(v[0],v[1],v[2]);}

static panorama_level::Estimate visualPanoramaGravity(const std::vector<CameraParams>& cameras,
        const std::vector<Mat>& images,const std::vector<int>& included,
        bool imported,bool verticalSweep,std::string& method,const StageReporter& report){
    using namespace panorama_level;
    panorama_level::Vec prior{0,0,0};
    std::vector<PoseAxes> poses;
    for(const auto& c:cameras){
        Mat R;c.R.convertTo(R,CV_64F);
        PoseAxes axes;
        for(int j=0;j<3;++j){axes.right[j]=R.at<double>(j,0);axes.down[j]=R.at<double>(j,1);axes.forward[j]=R.at<double>(j,2);}
        prior=add(prior,axes.down);poses.push_back(axes);
    }
    prior=unit(prior);if(!valid(prior))return {};
    // A constant-pitch panorama is NOT a level great-circle sweep. Infer
    // the axis of rotation from the camera attitudes, rather than the
    // plane through their optical centres. Useful even over featureless water.
    const auto motion=imported&&!verticalSweep?sweepGravity(poses,prior):panorama_level::Estimate{};
    if(motion.support)prior=motion.gravity;
    std::vector<panorama_level::Line> vertical,horizontal;
    auto detector=cv::createLineSegmentDetector(cv::LSD_REFINE_STD);
    for(size_t i=0;i<cameras.size();++i){
        const Mat& image=images[included[i]];
        Mat gray;cvtColor(image,gray,COLOR_BGR2GRAY);
        std::vector<Vec4f> lines;detector->detect(gray,lines);
        const double size=std::max(image.rows,image.cols);
        if(imported){
            // Small distant skyline edges can be broken into fragments.
            // A bounded Hough pass connects coherent vertical building edges
            // rather than discarding them on a 10%-of-image length cutoff.
            Mat edges;cv::Canny(gray,edges,45,135);
            std::vector<Vec4i> joined;
            cv::HoughLinesP(edges,joined,1,CV_PI/180,25,std::max(18.,size*.025),std::max(5.,size*.012));
            for(const auto& l:joined)lines.emplace_back(float(l[0]),float(l[1]),float(l[2]),float(l[3]));
        }
        auto length=[](const Vec4f& l){return std::hypot(l[2]-l[0],l[3]-l[1]);};
        std::sort(lines.begin(),lines.end(),[&](const Vec4f& a,const Vec4f& b){return length(a)>length(b);});
        Mat R,K;cameras[i].R.convertTo(R,CV_64F);cameras[i].K().convertTo(K,CV_64F);
        Matx33d projection;Mat P=R*K.inv();
        for(int y=0;y<3;++y)for(int x=0;x<3;++x)projection(y,x)=P.at<double>(y,x);
        const int limit=imported?32:16;
        int nv=0,nh=0;
        std::vector<panorama_level::Vec> acceptedNormals;
        for(const auto& l:lines){
            const double len=length(l);
            if(len<std::max(imported?18.:0.,size*(imported?.022:.10))||(nv>=limit&&nh>=8))break;
            const Vec3d a=projection*Vec3d(l[0],l[1],1),b=projection*Vec3d(l[2],l[3],1);
            auto normal=unit(levelVec(a.cross(b)));
            if(!valid(normal))continue;
            const double alignment=dot(normal,prior);
            if(std::abs(alignment)<(imported?.819152044:.258819045)&&nv<limit){
                const double dx=l[2]-l[0],dy=l[3]-l[1];
                if(std::abs(dy)<(imported?.90:.75)*std::abs(dx))continue;
                // Many repeated window edges in one photo should not outvote
                // independent evidence elsewhere in the panorama.
                if(imported&&std::any_of(acceptedNormals.begin(),acceptedNormals.end(),
                    [&](const panorama_level::Vec& v){return std::abs(dot(normal,v))>.999902524;}))continue;
                acceptedNormals.push_back(normal);
                vertical.push_back({normal,int(i),len/size});++nv;
            }else if(std::abs(alignment)>.990268069&&len>size*.24&&nh<8){
                if(alignment<0)normal=scale(normal,-1);
                horizontal.push_back({normal,int(i),len/size});++nh;
            }
        }
    }
    if(imported){
        const auto v=sceneVerticals(vertical,prior);
        report("OpenCV: imported panorama verticals="+std::to_string(vertical.size())+
               " motionSupports="+std::to_string(motion.support)+
               " sceneSupports="+std::to_string(v.level.support)+
               " sceneViews="+std::to_string(v.frames)+
               " sceneCoverage="+std::to_string(v.coverage)+
               " sceneScore="+std::to_string(v.score)+
               " priorScore="+std::to_string(v.priorScore));
        // Scene structure is direct evidence of level. If it contradicts an
        // exceptionally consistent motion axis, insist on stronger evidence
        // before accepting a large change (e.g. diagonal bridge trusses).
        if(v.level.support&&(!motion.support||dot(v.level.gravity,motion.gravity)>.99756405||
             (v.coverage>=.34&&v.spread>=.08&&v.score>1.30*v.priorScore))){
            method="robust multi-view vertical vanishing direction";
            return v.level;
        }
        if(motion.support){method="corroborated camera rotation and right-axis leveling";return motion;}
    }else{
        auto v=verticalLines(vertical,prior);
        if(v.support){method="corroborated scene verticals";return v;}
    }
    // A shore or roof is not necessarily the true horizon. Use only
    // conservative recurring distant-line evidence where verticals and
    // independently solved camera attitudes did not establish level.
    if(vertical.size()>=4)return {};
    auto h=horizonLines(horizontal,prior);
    if(h.support)method="corroborated distant horizon";
    return h;
}

static void orientHorizontalPanorama(std::vector<CameraParams>& cameras,cv::Vec3d& down,bool& applied,bool vertical,
        const panorama_level::Estimate& gravity,Vec3d& chartGravity,bool imported){
    // For a vertical sweep use camera-right as chart-down. The same
    // original-resolution chart renderer then sweeps horizontally in working
    // coordinates. A single counterclockwise raster rotation restores upright.
    down=cv::Vec3d(0,0,0);applied=false;
    Mat covariance=Mat::zeros(3,3,CV_64F);
    for(const auto& camera:cameras){
        Mat R;camera.R.convertTo(R,CV_64F);
        const int axis=vertical?0:1;
        down+=cv::Vec3d(R.at<double>(0,axis),R.at<double>(1,axis),R.at<double>(2,axis));
        const auto d=cameraDirection(camera);
        for(int r=0;r<3;++r)for(int c=0;c<3;++c)covariance.at<double>(r,c)+=d[r]*d[c];
    }
    const double n=cv::norm(down);
    if(!std::isfinite(n)||n<1e-6)return;
    down/=n;
    // Do not flatten a pitched imported horizontal camera-centre sweep;
    // that is the source of curved horizons and leaning buildings.
    if(cameras.size()>=3&&(!imported||vertical)){ 
        Mat values,vectors;
        if(cv::eigen(covariance,values,vectors)){
            cv::Vec3d normal(vectors.at<double>(2,0),vectors.at<double>(2,1),vectors.at<double>(2,2));
            if(normal.dot(down)<0)normal=-normal;
            if(normal.dot(down)>.85 && values.at<double>(1)>.15 && values.at<double>(2)<.1*values.at<double>(1))down=normal;
        }
    }
    if(gravity.support>0){
        const auto corrected=panorama_level::chartDown(levelVec(down),gravity.gravity,vertical);
        if(panorama_level::valid(corrected))down=cvVec(corrected);
    }
    auto forward=cameraDirection(cameras.front());
    forward-=down*forward.dot(down);
    if(cv::norm(forward)<1e-6)return;
    forward/=cv::norm(forward);
    auto right=down.cross(forward);right/=cv::norm(right);
    forward=right.cross(down);
    Matx33d rotation(right[0],right[1],right[2],down[0],down[1],down[2],forward[0],forward[1],forward[2]);
    Mat Q;Mat(rotation).convertTo(Q,CV_32F);
    for(auto& camera:cameras){Mat R;camera.R.convertTo(R,CV_32F);camera.R=Q*R;}
    if(gravity.support>0){
        Vec3d g=rotation*cvVec(gravity.gravity);
        if(vertical?std::abs(g[1])<1e-5:std::abs(g[1]-1.)<1e-5)chartGravity=g;
    }
    applied=true;
}

static cv::Matx33d matrix33(const Mat& m){
    Mat d;m.convertTo(d,CV_64F);
    return Matx33d(d.at<double>(0,0),d.at<double>(0,1),d.at<double>(0,2),
                   d.at<double>(1,0),d.at<double>(1,1),d.at<double>(1,2),
                   d.at<double>(2,0),d.at<double>(2,1),d.at<double>(2,2));
}
struct LocalProjection {
    Matx33d R,K,Ki;
    Size size;
    LocalProjection(const CameraParams& c,Size sz):R(matrix33(c.R)),K(matrix33(c.K())),Ki(K.inv()),size(sz){}
    Point2d normalize(const Point2f& p)const{return Point2d(p.x/std::max(1,size.width-1),p.y/std::max(1,size.height-1));}
    Vec3d ray(Point2d p)const{return R*(Ki*Vec3d(p.x*(size.width-1),p.y*(size.height-1),1));}
    bool project(const Vec3d& world,Point2d& p)const{
        const Vec3d v=K*(R.t()*world);
        if(v[2]<=1e-7 || !std::isfinite(v[2]))return false;
        p=Point2d(v[0]/v[2]/std::max(1,size.width-1),v[1]/v[2]/std::max(1,size.height-1));
        return std::isfinite(p.x)&&std::isfinite(p.y);
    }
};

// A normalized, smoothly regularized inverse mesh. It maps each already-
// projected pixel back to a real source pixel. All middle/upper tiles remain
// identity. Mesh coordinates are independent of OpenCV's seam/compose scale.
struct LocalMesh {
    enum { G=9,N=G*G };
    static constexpr double lo=-0.4,hi=1.4;
    std::vector<Point2d> delta=std::vector<Point2d>(N,Point2d(0,0));
    Matx33d rinv=Matx33d::eye();
    bool active=false,projective=false;
    Matx33d planeH=Matx33d::eye();Rect2d planeBounds=Rect2d(0,0,1,1);
    int evidence=0,groundPlaneSupports=0,groundDifferentials=0;
    double before=-1,after=-1,maxShift=0,groundScaleBefore=-1,groundScaleAfter=-1;
    void weights(Point2d p,int* ix,double* w)const{
        const double x=std::max(0.0,std::min(static_cast<double>(G-1),(p.x-lo)*(G-1)/(hi-lo)));
        const double y=std::max(0.0,std::min(static_cast<double>(G-1),(p.y-lo)*(G-1)/(hi-lo)));
        const int i=std::min(G-2,static_cast<int>(x)),j=std::min(G-2,static_cast<int>(y));
        const double a=x-i,b=y-j;
        ix[0]=j*G+i;ix[1]=ix[0]+1;ix[2]=ix[0]+G;ix[3]=ix[2]+1;
        w[0]=(1-a)*(1-b);w[1]=a*(1-b);w[2]=(1-a)*b;w[3]=a*b;
    }
    Point2d displacement(Point2d p)const{
        int ix[4];double w[4];weights(p,ix,w);
        Point2d d(0,0);for(int k=0;k<4;++k)d+=delta[ix[k]]*w[k];return d;
    }
    Point2d source(Point2d q)const{
        if(active&&projective){Point2d p;if(ground::project(planeH,q,p))return p;return Point2d(-100,-100);}
        return active?q+displacement(q):q;
    }
    bool forward(Point2d p,Point2d& q)const{
        q=p;if(!active)return true;
        // Invert the small smooth displacement, rather than rewarping a
        // downsampled intermediate image.
        for(int k=0;k<12;++k){
            const Point2d residual=source(q)-p;
            if(cv::norm(residual)<0.0003)return true;
            q-=residual*0.7;
        }
        return cv::norm(source(q)-p)<0.006;
    }
    bool regular()const{
        const double step=(hi-lo)/(G-1);
        for(auto d:delta)if(!std::isfinite(d.x)||!std::isfinite(d.y)||std::abs(d.x)>0.38||std::abs(d.y)>0.38)return false;
        for(int y=0;y<G-1;++y)for(int x=0;x<G-1;++x){
            const int a=y*G+x,b=a+1,c=a+G,d=c+1;
            for(int v=0;v<2;++v)for(int u=0;u<2;++u){
                const Point2d dx=Point2d(1,0)+(v?delta[d]-delta[c]:delta[b]-delta[a])*(1/step);
                const Point2d dy=Point2d(0,1)+(u?delta[d]-delta[b]:delta[c]-delta[a])*(1/step);
                const double det=dx.x*dy.y-dx.y*dy.x;
                if(det<0.30||det>3.5||cv::norm(dx)>2.2||cv::norm(dy)>2.2)return false;
            }
        }
        return true;
    }
    // Conservative projected bounds: q=p-d(q). Include every possible
    // source sample, then let the warped source mask decide real coverage.
    Rect2d bounds()const{
        if(active&&projective)return planeBounds;
        double minx=0,maxx=0,miny=0,maxy=0;
        if(active)for(const auto& d:delta){
            minx=std::min(minx,d.x);maxx=std::max(maxx,d.x);
            miny=std::min(miny,d.y);maxy=std::max(maxy,d.y);
        }
        return Rect2d(-maxx,-maxy,1+maxx-minx,1+maxy-miny);
    }
};
struct MeshObservation {Point2d q,p;double weight;int reference;bool ground;};
struct GroundDifferential {Point2d a,b,delta;double weight;};
struct RefinementResult {
    std::vector<LocalMesh> meshes;
    std::vector<CameraParams> guided;
    std::vector<uchar> guideAvailable;
    bool sensorGuided=false;
    int accepted=0,flowLinks=0;
};
static double medianValue(std::vector<double> v){
    if(v.empty())return -1;
    std::sort(v.begin(),v.end());return v[v.size()/2];
}
// A plane seen from different camera positions has a projective
// correspondence, not a uniform shift or scale. Fit the local differential
// only to verified ground-facing observations from one overlapping reference.
static std::vector<GroundDifferential> groundPerspective(const std::vector<MeshObservation>& obs,int& supports){
    std::vector<GroundDifferential> result;
    supports=0;
    for(int ref=0;ref<28;++ref){
        std::vector<Point2f> q,p;
        for(const auto& o:obs)if(o.ground&&o.reference==ref){
            q.emplace_back(static_cast<float>(o.q.x),static_cast<float>(o.q.y));
            p.emplace_back(static_cast<float>(o.p.x),static_cast<float>(o.p.y));
        }
        if(q.size()<12)continue;
        Mat H,mask;
        try{H=cv::findHomography(q,p,RANSAC,0.009,mask,2000,0.995);}
        catch(const cv::Exception&){continue;}
        if(H.empty()||mask.empty())continue;
        const int count=cv::countNonZero(mask);
        if(count<12||count<0.60*q.size())continue;
        std::vector<Point2f> qi;
        for(size_t i=0;i<q.size();++i)if(mask.at<uchar>(static_cast<int>(i)))qi.push_back(q[i]);
        std::vector<Point2f> hull;cv::convexHull(qi,hull);
        if(hull.size()<3||cv::contourArea(hull)<0.003)continue;
        const Matx33d h=matrix33(H);
        auto map=[&](Point2d x,Point2d& y){
            const Vec3d v=h*Vec3d(x.x,x.y,1.0);
            if(!std::isfinite(v[2])||std::abs(v[2])<1e-7)return false;
            y=Point2d(v[0]/v[2],v[1]/v[2]);
            return std::isfinite(y.x)&&std::isfinite(y.y);
        };
        // Sample throughout the supported hull, not beyond it into buildings,
        // people or an unobserved section of floor.
        constexpr double step=0.035;
        std::vector<Point2d> chosen;
        const size_t old=result.size();
        // boundingRect returns integer bounds, so explicitly use normalized extrema.
        double x0=1.4,x1=-0.4,y0=1.4,y1=-0.4;
        for(const auto& v:hull){x0=std::min(x0,double(v.x));x1=std::max(x1,double(v.x));y0=std::min(y0,double(v.y));y1=std::max(y1,double(v.y));}
        for(int gy=0;gy<9;++gy)for(int gx=0;gx<9;++gx){
            const Point2d center(x0+(x1-x0)*(gx+0.5)/9.0,y0+(y1-y0)*(gy+0.5)/9.0);
            if(center.x<LocalMesh::lo+step||center.x>LocalMesh::hi-step||
               center.y<LocalMesh::lo+step||center.y>LocalMesh::hi-step)continue;
            if(cv::pointPolygonTest(hull,Point2f(center),true)<step)continue;
            bool near=false;for(const auto& c:chosen)if(cv::norm(c-center)<0.065){near=true;break;}
            if(near)continue;
            Point2d ax=center-Point2d(step,0),bx=center+Point2d(step,0);
            Point2d ay=center-Point2d(0,step),by=center+Point2d(0,step);
            Point2d pax,pbx,pay,pby;
            if(!map(ax,pax)||!map(bx,pbx)||!map(ay,pay)||!map(by,pby))continue;
            const Point2d dx=(pbx-pax)*(1/(2*step)),dy=(pby-pay)*(1/(2*step));
            const double determinant=dx.x*dy.y-dx.y*dy.x;
            if(determinant<0.30||determinant>3.5||cv::norm(dx)>2.2||cv::norm(dy)>2.2||
               cv::norm(dx)<0.35||cv::norm(dy)<0.35)continue;
            const double weight=0.035*std::min(1.0,count/36.0);
            result.push_back({ax,bx,dx*(2*step)-(bx-ax),weight});
            result.push_back({ay,by,dy*(2*step)-(by-ay),weight});
            chosen.push_back(center);
        }
        if(result.size()-old>=6)++supports;
        else result.resize(old);
    }
    return result;
}
static double groundScaleError(const LocalMesh& mesh,const std::vector<GroundDifferential>& constraints){
    std::vector<double> errors;
    for(const auto& c:constraints){
        const Point2d predicted=(mesh.source(c.b)-c.b)-(mesh.source(c.a)-c.a);
        errors.push_back(cv::norm(predicted-c.delta)/cv::norm(c.b-c.a));
    }
    return medianValue(errors);
}
static Matx33d minimalTurn(Vec3d a,Vec3d b){
    a/=cv::norm(a);b/=cv::norm(b);
    Vec3d axis=a.cross(b);
    const double mag=cv::norm(axis),dot=std::max(-1.0,std::min(1.0,a.dot(b)));
    if(mag<1e-7)return Matx33d::eye();
    Mat rot;cv::Rodrigues(axis*(std::atan2(mag,dot)/mag),rot);return matrix33(rot);
}
static void fitMesh(LocalMesh& mesh,const std::vector<MeshObservation>& obs,const LocalProjection& base,
                    const LocalProjection* guide,const LocalMesh* previous=nullptr){
    mesh.evidence=static_cast<int>(obs.size());
    if(obs.size()<18)return;
    // Spatially stratified, deterministic independent validation. Held-out
    // correspondences are never used to fit the mesh or ground-plane Jacobian.
    // This prevents an attractive but incorrect local warp from validating
    // against the very matches that created it.
    std::vector<MeshObservation> training,validation;
    training.reserve(obs.size());validation.reserve(obs.size()/4+1);
    for(const auto& o:obs){
        const int cx=std::clamp(int(o.q.x*8),0,7);
        const int cy=std::clamp(int(o.q.y*8),0,7);
        const int hx=std::clamp(int(o.p.x*8),0,7);
        const int hy=std::clamp(int(o.p.y*8),0,7);
        const unsigned key=unsigned(cx*71+cy*37+hx*19+hy*13+o.reference*11);
        if(key%5==0)validation.push_back(o);else training.push_back(o);
    }
    if(training.size()<12||validation.size()<4)return;
    std::vector<double> errors;
    for(const auto& o:validation)errors.push_back(cv::norm(o.p-o.q));
    const double validationBefore=medianValue(errors);
    for(const auto& o:training)errors.push_back(cv::norm(o.p-o.q));
    mesh.before=validationBefore;
    const auto scaleConstraints=groundPerspective(training,mesh.groundPlaneSupports);
    mesh.groundDifferentials=static_cast<int>(scaleConstraints.size());
    mesh.groundScaleBefore=groundScaleError(LocalMesh(),scaleConstraints);
    const double previousScale=previous?groundScaleError(*previous,scaleConstraints):mesh.groundScaleBefore;
    std::vector<Point2d> priors(LocalMesh::N,Point2d(0,0));
    if(guide)for(int y=0;y<LocalMesh::G;++y)for(int x=0;x<LocalMesh::G;++x){
        Point2d q(LocalMesh::lo+(LocalMesh::hi-LocalMesh::lo)*x/(LocalMesh::G-1),
                  LocalMesh::lo+(LocalMesh::hi-LocalMesh::lo)*y/(LocalMesh::G-1)),p;
        if(guide->project(base.ray(q),p)){
            Point2d d=p-q;
            // Bound only the LOCAL warp to prevent folds, never the solved focal length.
            const double m=std::max(std::abs(d.x),std::abs(d.y));
            if(m>0.34)d*=0.34/m;
            priors[y*LocalMesh::G+x]=d;
        }
    }
    LocalMesh trial=mesh;trial.active=true;
    for(int pass=0;pass<3;++pass){
        Mat A=Mat::zeros(LocalMesh::N,LocalMesh::N,CV_64F),B=Mat::zeros(LocalMesh::N,2,CV_64F);
        auto row=[&](const int* ids,const double* weights,int n,Point2d target,double weight){
            for(int a=0;a<n;++a){
                B.at<double>(ids[a],0)+=weight*weights[a]*target.x;
                B.at<double>(ids[a],1)+=weight*weights[a]*target.y;
                for(int b=0;b<n;++b)A.at<double>(ids[a],ids[b])+=weight*weights[a]*weights[b];
            }
        };
        for(int k=0;k<LocalMesh::N;++k){
            const double one=1;row(&k,&one,1,priors[k],guide?0.9:1.0);
            const int x=k%LocalMesh::G,y=k/LocalMesh::G;
            auto smooth=[&](int other){
                int ids[]={k,other};double w[]={1,-1};
                row(ids,w,2,(priors[k]-priors[other])*0.6,3.0);
            };
            if(x+1<LocalMesh::G)smooth(k+1);
            if(y+1<LocalMesh::G)smooth(k+LocalMesh::G);
        }
        for(const auto& o:training){
            int ids[4];double w[4];trial.weights(o.q,ids,w);
            const double residual=pass?cv::norm(trial.source(o.q)-o.p):0;
            const double robust=residual>0.02?0.02/residual:1.0;
            row(ids,w,4,o.p-o.q,o.weight*robust);
        }
        for(const auto& c:scaleConstraints){
            int ids[8];double w[8];trial.weights(c.a,ids,w);trial.weights(c.b,ids+4,w+4);
            const double length=cv::norm(c.b-c.a);
            for(int j=0;j<4;++j){w[j]/=-length;w[j+4]/=length;}
            const double err=pass?cv::norm((trial.source(c.b)-c.b)-(trial.source(c.a)-c.a)-c.delta)/length:0;
            const double robust=err>0.25?0.25/err:1.0;
            row(ids,w,8,c.delta*(1/length),c.weight*robust);
        }
        Mat solved;if(!cv::solve(A,B,solved,DECOMP_CHOLESKY))return;
        for(int k=0;k<LocalMesh::N;++k)trial.delta[k]=Point2d(solved.at<double>(k,0),solved.at<double>(k,1));
    }
    // Line search towards the unmodified projection eliminates folded or
    // extreme cells, and rejects fits that make verified alignment worse.
    const auto original=trial.delta;
    for(double scale:{1.0,0.75,0.5,0.25}){
        for(int k=0;k<LocalMesh::N;++k)trial.delta[k]=original[k]*scale;
        if(!trial.regular())continue;
        errors.clear();
        for(const auto& o:validation)errors.push_back(cv::norm(trial.source(o.q)-o.p));
        const double med=medianValue(errors);
        // The independent median must improve by at least 5%, unless the
        // original residual is already below 0.15% of image dimensions.
        if(med>=validationBefore*0.95 || med>0.035)continue;
        // A median alone can hide a few badly damaged architectural edges.
        // Guard the 80th percentile and the number of worsened held-out points.
        std::vector<double> beforeErrors,afterErrors;
        int damaged=0;
        for(const auto& o:validation){
            double old=cv::norm(o.p-o.q),now=cv::norm(trial.source(o.q)-o.p);
            beforeErrors.push_back(old);afterErrors.push_back(now);
            if(now>old+0.006 && now>old*1.25)++damaged;
        }
        auto percentile80=[](std::vector<double>& v){
            const size_t k=std::min(v.size()-1,size_t(v.size()*0.8));
            std::nth_element(v.begin(),v.begin()+k,v.end());return v[k];
        };
        if(damaged>int(validation.size()/8)||
           percentile80(afterErrors)>std::max(0.007,percentile80(beforeErrors)*1.05))continue;
        trial.groundScaleAfter=groundScaleError(trial,scaleConstraints);
        // Do not trade worse tile size/angle for position alignment.
        if(previousScale>=0&&trial.groundScaleAfter>std::max(0.04,previousScale*1.05+0.005))continue;
        trial.before=mesh.before;trial.after=med;trial.maxShift=0;
        for(auto d:trial.delta)trial.maxShift=std::max(trial.maxShift,cv::norm(d));
        if(trial.maxShift<0.002)continue;
        mesh=std::move(trial);return;
    }
}

static std::vector<GeometricLink> extendLocalEvidence(const std::vector<GeometricLink>& original,
                           const std::vector<Mat>& images,const std::vector<int>& targets,int& flowCount){
    auto extended=original;flowCount=0;
    if(targets.size()!=images.size())return extended;
    const int n=static_cast<int>(images.size());
    std::vector<std::vector<GeometricLink>> groups(n*n);
    for(const auto& l:original)if(targets[l.a]<=8||targets[l.b]<=8)groups[l.a*n+l.b].push_back(l);
    for(int i=0;i<n;++i)for(int j=i+1;j<n;++j){
        const auto& group=groups[i*n+j];if(group.size()<12)continue;
        try{
            std::vector<Point2f> p,q;for(const auto& l:group){p.push_back(l.p);q.push_back(l.q);}
            Mat inliers,H=cv::findHomography(p,q,RANSAC,2.5,inliers);
            if(H.empty()||cv::countNonZero(inliers)<12)continue;
            std::vector<Point2f> hull;cv::convexHull(p,hull);
            if(cv::contourArea(hull)<0.0015*images[i].size().area())continue;
            std::vector<Point> polygon;for(auto x:hull)polygon.emplace_back(cvRound(x.x),cvRound(x.y));
            Mat a,b,warped,valid,area=Mat::zeros(images[i].size(),CV_8U);
            cvtColor(images[i],a,COLOR_BGR2GRAY);cvtColor(images[j],b,COLOR_BGR2GRAY);
            warpPerspective(b,warped,H,a.size(),INTER_LINEAR|WARP_INVERSE_MAP,BORDER_CONSTANT);
            Mat source(b.size(),CV_8U,Scalar(255));
            warpPerspective(source,valid,H,a.size(),INTER_NEAREST|WARP_INVERSE_MAP,BORDER_CONSTANT);
            fillConvexPoly(area,polygon,Scalar(255));
            dilate(area,area,getStructuringElement(MORPH_ELLIPSE,Size(31,31)));
            erode(valid,valid,getStructuringElement(MORPH_RECT,Size(11,11)));
            bitwise_and(area,valid,area);
            std::vector<Point2f> corners,tracked,back;
            goodFeaturesToTrack(a,corners,std::min(80,static_cast<int>(group.size())),0.015,16.0,area);
            if(corners.size()<6)continue;
            std::vector<uchar> st1,st2;std::vector<float> er1,er2;
            tracked=corners;
            cv::calcOpticalFlowPyrLK(a,warped,corners,tracked,st1,er1,Size(21,21),2,
                                      TermCriteria(TermCriteria::COUNT|TermCriteria::EPS,20,0.03),OPTFLOW_USE_INITIAL_FLOW);
            back=corners;
            cv::calcOpticalFlowPyrLK(warped,a,tracked,back,st2,er2,Size(21,21),2,
                                      TermCriteria(TermCriteria::COUNT|TermCriteria::EPS,20,0.03),OPTFLOW_USE_INITIAL_FLOW);
            std::vector<Point2f> mapped;perspectiveTransform(tracked,mapped,H);
            for(size_t k=0;k<corners.size();++k){
                if(!st1[k]||!st2[k]||er1[k]>20||er2[k]>20||cv::norm(back[k]-corners[k])>0.9||cv::norm(tracked[k]-corners[k])>12)continue;
                const auto x=mapped[k];
                if(x.x<5||x.y<5||x.x>=b.cols-5||x.y>=b.rows-5||!std::isfinite(x.x)||!std::isfinite(x.y))continue;
                // These local correspondences supplement, but never outweigh,
                // the original verified SIFT inliers. No new pair is created.
                extended.push_back({i,j,corners[k],x,0.30f});++flowCount;
            }
        }catch(const cv::Exception&){continue;}
    }
    return extended;
}

static RefinementResult refineLowerGeometry(const std::vector<CameraParams>& cameras,const std::vector<Mat>& images,
                                           const std::vector<int>& included,const std::vector<int>& targets,
                                           const std::vector<Vec3d>& sensor,const std::vector<GeometricLink>& links,
                                           const StageReporter& report){
    RefinementResult result;const int n=static_cast<int>(cameras.size());
    result.meshes.resize(n);result.guided=cameras;result.guideAvailable.assign(n,0);
    if(n!=28||targets.size()!=28)return result;
    std::vector<int> ids(n),position(n,-1);
    std::vector<LocalProjection> base;
    for(int i=0;i<n;++i){
        ids[i]=targets.at(included[i]);position[included[i]]=i;
        base.emplace_back(cameras[i],images.at(included[i]).size());
        result.meshes[i].rinv=base.back().R.t();
    }
    // Only directions, not raw sensor roll or focal, are used. Align the
    // sensor's gravity frame to the successful middle ring's heading.
    if(sensor.size()==static_cast<size_t>(n)){
        double cosine=0,sine=0;
        for(int i=0;i<n;++i)if(ids[i]>=9&&ids[i]<=18){
            const Vec3d a=sensor[included[i]],b=cameraDirection(cameras[i]);
            const double x=a[0],z=a[1];
            cosine+=x*b[0]+z*b[2];sine+=z*b[0]-x*b[2];
        }
        const double strength=std::hypot(cosine,sine);
        if(strength>5.0){
            const double c=cosine/strength,s=sine/strength;result.sensorGuided=true;
            for(int i=0;i<n;++i)if(ids[i]<=8){
                const auto a=sensor[included[i]];
                Vec3d wanted(c*a[0]+s*a[1],-a[2],-s*a[0]+c*a[1]);
                const Vec3d original=cameraDirection(cameras[i]);
                const double angle=std::acos(std::max(-1.0,std::min(1.0,original.dot(wanted))));
                if(!std::isfinite(angle)||angle>35*CV_PI/180)continue;
                Mat guidedRotation;Mat(minimalTurn(original,wanted)*base[i].R).convertTo(guidedRotation,CV_32F);
                result.guided[i].R=guidedRotation; // do not mutate OpenCV's shared Mat storage
                result.guideAvailable[i]=1;
            }
        }
    }
    std::vector<LocalProjection> guided;
    for(int i=0;i<n;++i)guided.emplace_back(result.guided[i],base[i].size);
    report("OpenCV: checking local overlap with forward/backward optical flow");
    const auto localLinks=extendLocalEvidence(links,images,targets,result.flowLinks);
    report("OpenCV: verified "+std::to_string(result.flowLinks)+" supplemental local flow points");
    std::vector<uchar> anchored(n,0),processed(n,0);
    for(int i=0;i<n;++i)if(ids[i]>=9){anchored[i]=1;processed[i]=1;}
    auto observations=[&](int i){
        std::vector<MeshObservation> obs;
        for(const auto& l:localLinks){
            const int ia=position[l.a],ib=position[l.b];
            if(ia!=i&&ib!=i)continue;
            const int j=ia==i?ib:ia;
            if(j<0||!anchored[j]||ids[j]==0||(ids[i]==0&&ids[j]>=9))continue;
            const Point2d p=base[i].normalize(ia==i?l.p:l.q);
            const Point2d other=base[j].normalize(ia==i?l.q:l.p);
            Point2d corrected,q;
            if(!result.meshes[j].forward(other,corrected))continue;
            const Vec3d world=base[j].ray(corrected);
            if(!base[i].project(world,q))continue;
            const Point2d d=p-q;
            if(q.x<LocalMesh::lo||q.x>LocalMesh::hi||q.y<LocalMesh::lo||q.y>LocalMesh::hi||
               std::abs(d.x)>0.38||std::abs(d.y)>0.38)continue;
            const bool ground=world[1]>std::sin(20.0*CV_PI/180.0)*cv::norm(world);
            obs.push_back({q,p,l.weight*(ids[j]>=9?3.0:1.5),j,ground});
        }
        return obs;
    };
    // Grow outward from fixed middle-ring anchors. The weakly connected
    // floor may use the lower ring, but never pulls the lower ring around.
    for(int pass=0;pass<8;++pass){
        int best=-1;std::vector<MeshObservation> chosen;
        for(int i=0;i<n;++i)if(!processed[i]&&ids[i]>0&&ids[i]<=8){
            auto obs=observations(i);
            if(obs.size()>chosen.size()){best=i;chosen=std::move(obs);}
        }
        if(best<0||chosen.size()<12)break;
        fitMesh(result.meshes[best],chosen,base[best],result.guideAvailable[best]?&guided[best]:nullptr);
        anchored[best]=1;processed[best]=1;
    }
    // Give each lower frame one more fit against all its anchored neighbors.
    // Keep its prior solution if the joint local fit cannot pass the checks.
    for(int i=0;i<n;++i)if(ids[i]>0&&ids[i]<=8&&anchored[i]){
        LocalMesh candidate;candidate.rinv=base[i].R.t();
        auto obs=observations(i);
        fitMesh(candidate,obs,base[i],result.guideAvailable[i]?&guided[i]:nullptr,&result.meshes[i]);
        if(candidate.active){
            std::vector<double> old;
            for(const auto& o:obs)old.push_back(cv::norm(result.meshes[i].source(o.q)-o.p));
            if(candidate.after<=medianValue(old)+0.002)result.meshes[i]=std::move(candidate);
        }
    }
    for(int i=0;i<n;++i)if(ids[i]==0){
        fitMesh(result.meshes[i],observations(i),base[i],result.guideAvailable[i]?&guided[i]:nullptr);
    }
    for(const auto& m:result.meshes)if(m.active)++result.accepted;
    int planes=0;for(const auto& m:result.meshes)if(m.active)planes+=m.groundPlaneSupports;
    report("OpenCV: verified local geometry on "+std::to_string(result.accepted)+" lower/pole images ("+std::to_string(planes)+" ground-plane supports)");
    return result;
}

// Keep OpenCV's spherical projector, but correct its bounds for real pole
// visibility and add periodic padding wherever a frame reaches the longitude cut.
// This changes neither image feature matches nor relative camera orientations.
class PoleSafeWarper : public cv::detail::SphericalWarper {
    const std::vector<LocalMesh>* meshes_;
    const LocalMesh* mesh()const{
        if(!meshes_)return nullptr;
        for(const auto& m:*meshes_)if(m.active){
            double error=0;for(int k=0;k<9;++k)error+=std::abs(m.rinv.val[k]-projector_.rinv[k]);
            if(error<0.001)return &m;
        }
        return nullptr;
    }
public:
    explicit PoleSafeWarper(float scale,const std::vector<LocalMesh>* meshes=nullptr)
        :cv::detail::SphericalWarper(scale),meshes_(meshes){}
    Rect buildMaps(Size sz,InputArray K,InputArray R,OutputArray xmap,OutputArray ymap) override {
        const Rect roi=cv::detail::SphericalWarper::buildMaps(sz,K,R,xmap,ymap);
        const LocalMesh* m=mesh();if(!m)return roi;
        Mat mx=xmap.getMat(),my=ymap.getMat();
        const double w=std::max(1,sz.width-1),h=std::max(1,sz.height-1);
        // OpenCV produces the inverse perspective maps. Adjust the maps,
        // not the images, so the final pixels are sampled only once.
        cv::parallel_for_(Range(0,mx.rows),[&](const Range& range){
            for(int y=range.start;y<range.end;++y){
                float* px=mx.ptr<float>(y);float* py=my.ptr<float>(y);
                for(int x=0;x<mx.cols;++x){
                    if(px[x]==-1.f&&py[x]==-1.f)continue;
                    const double u=px[x]/w,v=py[x]/h;
                    if(!std::isfinite(u)||!std::isfinite(v)||
                       (m->projective?(u<m->planeBounds.x-.01||u>m->planeBounds.x+m->planeBounds.width+.01||
                                      v<m->planeBounds.y-.01||v>m->planeBounds.y+m->planeBounds.height+.01):
                                      (u<LocalMesh::lo||u>LocalMesh::hi||v<LocalMesh::lo||v>LocalMesh::hi))){
                        px[x]=py[x]=-1.f;continue;
                    }
                    const auto p=m->source(Point2d(u,v));
                    px[x]=static_cast<float>(p.x*w);py[x]=static_cast<float>(p.y*h);
                }
            }
        });
        return roi;
    }
protected:
    void detectResultRoi(cv::Size size,cv::Point& tl,cv::Point& br) override {
        const LocalMesh* m=mesh();
        const Rect2d bounds=m?m->bounds():Rect2d(0,0,1,1);
        if(!m)detectResultRoiByBorder(size,tl,br);
        else{
            const double w=std::max(1,size.width-1),h=std::max(1,size.height-1);
            const float left=static_cast<float>(bounds.x*w),right=static_cast<float>((bounds.x+bounds.width)*w);
            const float top=static_cast<float>(bounds.y*h),bottom=static_cast<float>((bounds.y+bounds.height)*h);
            float minx=1e20f,miny=1e20f,maxx=-1e20f,maxy=-1e20f;
            auto sample=[&](float x,float y){
                float u,v;projector_.mapForward(x,y,u,v);
                if(!std::isfinite(u)||!std::isfinite(v))return;
                minx=std::min(minx,u);miny=std::min(miny,v);maxx=std::max(maxx,u);maxy=std::max(maxy,v);
            };
            const int steps=std::max(size.width,size.height)+1;
            for(int k=0;k<=steps;++k){
                const float t=static_cast<float>(k)/steps;
                sample(left+(right-left)*t,top);sample(left+(right-left)*t,bottom);
                sample(left,top+(bottom-top)*t);sample(right,top+(bottom-top)*t);
            }
            if(minx>maxx||miny>maxy)throw std::runtime_error("Invalid local mesh projection bounds");
            tl=Point(static_cast<int>(std::floor(minx)),static_cast<int>(std::floor(miny)));
            br=Point(static_cast<int>(std::ceil(maxx)),static_cast<int>(std::ceil(maxy)));
        }
        const float half=static_cast<float>(CV_PI)*projector_.scale;
        const int edge=static_cast<int>(std::ceil(half));
        const int pad=std::max(4,static_cast<int>(std::ceil(projector_.scale*0.10f)));
        auto containsPole=[&](float direction){
            const float depth=direction*projector_.k_rinv[7];
            if(depth<=1e-6f)return false;
            const double x=direction*projector_.k_rinv[1]/depth/std::max(1,size.width-1);
            const double y=direction*projector_.k_rinv[4]/depth/std::max(1,size.height-1);
            return x>=bounds.x && x<=bounds.x+bounds.width && y>=bounds.y && y<=bounds.y+bounds.height;
        };
        const bool north=containsPole(-1.f),south=containsPole(1.f);
        if(north)tl.y=0;
        if(south)br.y=edge;
        if(north||south||tl.x<=-edge+pad||br.x>=edge-pad||br.x-tl.x>edge){
            tl.x=-edge-pad;br.x=edge+pad;
        }else{--tl.x;++br.x;}
        tl.y=std::max(0,tl.y-1);br.y=std::min(edge,br.y+1);
    }
};
class PoleSafeWarperCreator : public cv::WarperCreator {
    const std::vector<LocalMesh>* meshes_;
public:
    explicit PoleSafeWarperCreator(const std::vector<LocalMesh>* meshes=nullptr):meshes_(meshes){}
    cv::Ptr<cv::detail::RotationWarper> create(float scale) const override {
        return cv::makePtr<PoleSafeWarper>(scale,meshes_);
    }
};
class DiagnosticSeamFinder : public cv::detail::SeamFinder {
    cv::Ptr<cv::detail::SeamFinder> inner_;
public:
    std::vector<int> before,after;
    explicit DiagnosticSeamFinder(const cv::Ptr<cv::detail::SeamFinder>& inner):inner_(inner){}
    void find(const std::vector<UMat>& src,const std::vector<Point>& corners,std::vector<UMat>& masks) override {
        before.clear();after.clear();
        for(const auto& mask:masks)before.push_back(cv::countNonZero(mask));
        inner_->find(src,corners,masks);
        for(const auto& mask:masks)after.push_back(cv::countNonZero(mask));
    }
};
static Mat fullSphereCanvas(const Mat& src,const Rect& roi,float focal,int width,int interpolation){
    const double scale=width/(2.0*CV_PI*focal);
    // Pixel centers sample the periodic sphere; the padded native panorama
    // includes real samples on both sides of the longitude cut.
    Mat transform=(Mat_<double>(2,3)<<scale,0,scale*roi.x+width/2.0-0.5,0,scale,scale*roi.y-0.5);
    Mat canvas;
    warpAffine(src,canvas,transform,Size(width,width/2),interpolation,BORDER_CONSTANT,Scalar::all(0));
    return canvas;
}
static bool inImage(const Point2f& p,const Size& size){
    return std::isfinite(p.x)&&std::isfinite(p.y)&&p.x>=0&&p.x<=size.width-1&&p.y>=0&&p.y<=size.height-1;
}

extern "C" JNIEXPORT jfloatArray JNICALL Java_ca_pwalker_ultratone_SphereNative_udisWarpFeatures(
        JNIEnv* env,jobject,jfloatArray feature,jfloatArray homography){
    try{
        constexpr int n=512*64*64;
        if(env->GetArrayLength(feature)!=n||env->GetArrayLength(homography)!=8)throw std::runtime_error("Invalid UDIS++ feature input");
        std::vector<float> in(n),out(n);float h[8];
        env->GetFloatArrayRegion(feature,0,n,in.data());env->GetFloatArrayRegion(homography,0,8,h);
        udis::warpFeatures(in.data(),h,out.data());
        jfloatArray result=env->NewFloatArray(n);
        if(result)env->SetFloatArrayRegion(result,0,n,out.data());
        return result;
    }catch(const std::exception& e){auto c=env->FindClass("java/lang/IllegalStateException");if(c)env->ThrowNew(c,e.what());return nullptr;}
}

extern "C" JNIEXPORT void JNICALL Java_ca_pwalker_ultratone_SphereNative_stitchPanorama(
        JNIEnv* env,jobject,jobjectArray paths,jint width,jstring output,jstring reportPath,jbyteArray matchingMask,jbyteArray expectedMask,jintArray targetLabels,jboolean groupedRequested,jfloatArray recordedDirections,jfloatArray groundCalibration,jint maxIterations,jstring subjectModel,jboolean jointSurfaceRequested,jfloatArray relativeDepthMaps,jboolean aiCleanupRequested,jboolean horizontalPanorama,jint panoramaAxis,jfloatArray panoramaGravity,jobject udisPredictor,jobject stageReporter) {
    try {
        const int n=env->GetArrayLength(paths);
        if(n<2 || width<2 || width%2 || panoramaAxis<0 || panoramaAxis>2) throw std::runtime_error("Invalid panorama inputs");
        const bool importedPanorama=horizontalPanorama&&panoramaAxis==2;
        if(importedPanorama&&n>5)throw std::runtime_error("Select 2 to 5 photos");
        const auto report=str(env,reportPath);
        const auto stagePath=report.substr(0,report.find_last_of('/'))+"/opencv-stages.txt";
        const auto featurePath=report.substr(0,report.find_last_of('/'))+"/opencv-features.json";
        const auto started=std::chrono::steady_clock::now();
        std::ofstream stages(stagePath,std::ios::trunc);
        jclass reporterClass=env->GetObjectClass(stageReporter);
        jmethodID update=env->GetMethodID(reporterClass,"update","(Ljava/lang/String;)V");
        env->DeleteLocalRef(reporterClass);
        if(env->ExceptionCheck()||!update)return;
        StageReporter reportStage=[&](const std::string& message){
            auto elapsed=std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now()-started).count();
            stages<<elapsed<<" ms: "<<message<<std::endl;
            if(env->ExceptionCheck())throw std::runtime_error("Progress callback failed");
            jstring text=env->NewStringUTF(message.c_str());
            if(!text)throw std::runtime_error("Progress allocation failed");
            env->CallVoidMethod(stageReporter,update,text);
            env->DeleteLocalRef(text);
            if(env->ExceptionCheck())throw std::runtime_error("Progress callback failed");
        };
        std::vector<Mat> images;
        std::vector<std::string> originalPaths;
        for(int i=0;i<n;++i) {
            reportStage("OpenCV: loading "+std::to_string(i+1)+"/"+std::to_string(n)+" frames");
            auto path=(jstring)env->GetObjectArrayElement(paths,i);
            auto name=str(env,path);
            env->DeleteLocalRef(path);
            originalPaths.push_back(name);
            Mat image=imread(name,IMREAD_COLOR | IMREAD_REDUCED_COLOR_2);
            if(image.empty()) throw std::runtime_error("Cannot decode frame "+std::to_string(i));
            // Bound memory, without projecting, correcting or supplying capture pose.
            double scale=std::min(1.0,1200.0/std::max(image.cols,image.rows));
            if(scale<1.0)resize(image,image,Size(),scale,scale,INTER_AREA);
            images.push_back(image);
        }
        // Optional AI depth maps follow original image order and orientation.
        std::vector<Mat> aiDepth(n);
        constexpr int ds=sphere_render::joint_ground::depthSize;
        if(jointSurfaceRequested&&relativeDepthMaps&&env->GetArrayLength(relativeDepthMaps)==n*ds*ds){
            for(int i=0;i<n;++i){
                Mat d(ds,ds,CV_32F);env->GetFloatArrayRegion(relativeDepthMaps,i*ds*ds,ds*ds,d.ptr<jfloat>());
                if(env->ExceptionCheck())return;
                if(d.at<float>(0,0)>=0&&cv::checkRange(d,true,nullptr,0.,1.00001))aiDepth[i]=std::move(d);
            }
        }
        // Always consider every possible pair from the start. The expected
        // overlap layout remains a validation/recovery hint, not a mask.
        (void)matchingMask;
        Mat expectedOverlap;
        if(expectedMask!=nullptr && env->GetArrayLength(expectedMask)>0) {
            if(env->GetArrayLength(expectedMask)!=n*n)throw std::runtime_error("Invalid expected overlap layout");
            expectedOverlap.create(n,n,CV_8U);
            env->GetByteArrayRegion(expectedMask,0,n*n,reinterpret_cast<jbyte*>(expectedOverlap.ptr<uchar>()));
            if(env->ExceptionCheck())return;
        }
        std::vector<int> targetIds;
        if(targetLabels!=nullptr && env->GetArrayLength(targetLabels)>0){
            if(n!=28 || env->GetArrayLength(targetLabels)!=n)throw std::runtime_error("Invalid grouped target layout");
            std::vector<jint> ids(n);
            env->GetIntArrayRegion(targetLabels,0,n,ids.data());
            if(env->ExceptionCheck())return;
            targetIds.assign(ids.begin(),ids.end());
            auto sorted=targetIds;
            std::sort(sorted.begin(),sorted.end());
            for(int i=0;i<n;++i)if(sorted[i]!=i)throw std::runtime_error("Invalid grouped target IDs");
        }
        std::vector<Vec3d> sensor;
        if(recordedDirections!=nullptr&&env->GetArrayLength(recordedDirections)==n*3){
            std::vector<jfloat> data(n*3);
            env->GetFloatArrayRegion(recordedDirections,0,n*3,data.data());
            if(env->ExceptionCheck())return;
            for(int i=0;i<n;++i){
                Vec3d d(data[3*i],data[3*i+1],data[3*i+2]);const double norm=cv::norm(d);
                if(!std::isfinite(norm)||norm<0.9||norm>1.1){sensor.clear();break;}
                sensor.push_back(d/norm);
            }
        }
        // One compact contact sheet shows exactly what each labeled source
        // photograph contains, including both poles, even if stitching fails.
        {
            constexpr int columns=7,cellWidth=192,cellHeight=156;
            const int rows=(n+columns-1)/columns;
            Mat contact(rows*cellHeight,columns*cellWidth,CV_8UC3,Scalar(24,24,24));
            for(int i=0;i<n;++i){
                const int x=(i%columns)*cellWidth,y=(i/columns)*cellHeight;
                const auto& image=images[i];
                const double scale=std::min((cellWidth-4.0)/image.cols,(cellHeight-24.0)/image.rows);
                Mat thumb;cv::resize(image,thumb,Size(),scale,scale,INTER_AREA);
                thumb.copyTo(contact(Rect(x+(cellWidth-thumb.cols)/2,y+2,thumb.cols,thumb.rows)));
                const int id=targetIds.empty()?i:targetIds[i];
                cv::putText(contact,"Target "+std::to_string(id),Point(x+5,y+cellHeight-6),FONT_HERSHEY_SIMPLEX,0.45,Scalar(230,230,230),1,LINE_AA);
            }
            cv::imwrite(report.substr(0,report.find_last_of('/'))+"/source-contact.jpg",contact,{IMWRITE_JPEG_QUALITY,88});
        }
        const std::string groundReport=report.substr(0,report.find_last_of('/'))+"/opencv-ground-lines.json";
        ground::Model groundModel;std::vector<float> calibration;
        if(groundCalibration!=nullptr&&env->GetArrayLength(groundCalibration)==n*10){
            calibration.resize(n*10);env->GetFloatArrayRegion(groundCalibration,0,n*10,calibration.data());
            if(env->ExceptionCheck())return;
        }
        reportStage("OpenCV: detecting straight lines in source photographs");
        try{groundModel.prepare(images,targetIds,calibration,expectedOverlap,reportStage);}
        catch(const cv::Exception&){groundModel.ready=false;reportStage("OpenCV: ground line preparation unavailable; preserving full-image stitching");}
        groundModel.save(groundReport);
        const std::vector<int> groupIds=groupedRequested?targetIds:std::vector<int>();
        Ptr<Stitcher> stitcher;
        Stitcher::Status status=Stitcher::ERR_NEED_MORE_IMGS;
        std::vector<int> included;
        int attemptCount=0;
        bool retryUsed=false;
        bool groupedUsed=false,groupedFallback=false,groupedEverUsed=false,groupedEverFallback=false;
        int groupedCompleted=0,groupedBestCompleted=0;
        VerifiedMatchCache verifiedCache;
        verifiedCache.preservePartial=!horizontalPanorama;
        const std::string recoverySeed=report.substr(0,report.find_last_of('/'))+"/recovery-cameras.txt";
        float matchConfidence=0.3f,normalConfidence=1.0f,componentConfidence=0.4f;
        const auto estimateStart=std::chrono::steady_clock::now();
        int64_t estimateMs=0;
        sphere_capture::Solution captureGraph;
        std::vector<CameraParams> captureCameras;
        int initialVisualComponent=0;
        bool partialAssembly=false,assemblyUpright=false;
        std::vector<sphere_partial::Camera> assemblyCameras;
        std::string assemblyBase="full_opencv";
        std::vector<int> assemblyPriority(n,2);
        int assemblyPromoted=0,assemblyBaseVisual=0,missingPixels=0;
        auto saveReport=[&](int stage,int code,int panoWidth,int panoHeight){
            std::ofstream f(report);
            f<<"{\"opencvVersion\":\""<<CV_VERSION<<"\",\"stage\":"<<stage
             <<",\"statusCode\":"<<code<<",\"included\":[";
            for(size_t i=0;i<included.size();++i){if(i)f<<",";f<<included[i];}
            f<<"],\"nativeWidth\":"<<panoWidth<<",\"nativeHeight\":"<<panoHeight
             <<",\"estimateTransformMs\":"<<estimateMs<<",\"attemptCount\":"<<attemptCount
             <<",\"retryUsed\":"<<(retryUsed?"true":"false")
             <<",\"finalMatchingMaskApplied\":false"
             <<",\"matchConfidence\":"<<matchConfidence
             <<",\"normalConfidence\":"<<normalConfidence
             <<",\"componentConfidence\":"<<componentConfidence
             <<",\"groupedRequested\":"<<(!groupIds.empty()?"true":"false")
             <<",\"groupedApplied\":"<<(groupedUsed?"true":"false")
             <<",\"groupedEverApplied\":"<<(groupedEverUsed?"true":"false")
             <<",\"groupedFallback\":"<<((groupedFallback||groupedEverFallback)?"true":"false")
             <<",\"groupedSectionsCompleted\":"<<groupedCompleted
             <<",\"groupedBestSectionsCompleted\":"<<groupedBestCompleted
             <<",\"captureGraph\":{\"accepted\":"<<(captureGraph.accepted?"true":"false")
             <<",\"initialVisualComponent\":"<<initialVisualComponent
             <<",\"visualFrames\":"<<captureGraph.visual<<",\"poseOnlyFrames\":"<<captureGraph.poseOnly
             <<",\"links\":"<<captureGraph.links<<",\"largestRotationCore\":"<<captureGraph.core
             <<",\"heldOutTracks\":"<<captureGraph.holdout<<",\"sharedFocalScale\":"<<captureGraph.scale
             <<",\"meanHeldOutBeforeDeg\":"<<captureGraph.before<<",\"meanHeldOutAfterDeg\":"<<captureGraph.after
             <<",\"worstHeldOutMedianDeg\":"<<captureGraph.worst
             <<",\"coverageBefore\":"<<captureGraph.coverageBefore<<",\"coverageAfter\":"<<captureGraph.coverageAfter
             <<",\"poseOnlyInputIndices\":[";
            bool first=true;
            if(captureGraph.accepted)for(int i=0;i<int(captureGraph.supported.size());++i)if(!captureGraph.supported[i]){
                if(!first)f<<",";first=false;f<<i;
            }
            f<<"]},\"assembly\":{\"active\":"<<(partialAssembly||captureGraph.accepted?"true":"false")
             <<",\"base\":\""<<assemblyBase<<"\",\"baseVisual\":"<<assemblyBaseVisual
             <<",\"attached\":"<<assemblyPromoted<<",\"missingPixels\":"<<missingPixels
             <<",\"priorities\":[";
            for(int i=0;i<n;++i){if(i)f<<",";f<<assemblyPriority[i];}
            f<<"]}}";
        };
        match_recovery::Data guided;
        for(int attempt=0;attempt<2;++attempt){
            ++attemptCount;
            retryUsed=attempt>0;
            // The baseline settings never change on recovery.
            matchConfidence=0.3f;
            normalConfidence=1.0f;
            componentConfidence=0.4f;
            std::vector<uchar> boosted(n,0);
            // Prepare dense polar descriptors in the first pass so a weak
            // pole connection can be recovered BEFORE the camera solve.
            const bool fullLayout=targetIds.size()==28;
            if(fullLayout)for(int i=0;i<n;++i)if(targetIds[i]<=8||targetIds[i]>=19)boosted[i]=1;
            if(retryUsed){
                std::rename(featurePath.c_str(),(report.substr(0,report.find_last_of('/'))+"/opencv-features-attempt1.json").c_str());
                if(included.size()<static_cast<size_t>(n)){
                    for(int i=0;i<n;++i)if(std::find(included.begin(),included.end(),i)==included.end()){
                        boosted[i]=1;
                        if(!expectedOverlap.empty())for(int j=0;j<n;++j)
                            if(expectedOverlap.at<uchar>(i,j)!=0)boosted[j]=1;
                    }
                    reportStage("OpenCV: increasing feature density for disconnected images and their expected neighbors");
                    if(fullLayout&&calibration.size()==size_t(n*10)){
                        reportStage("OpenCV: searching actual overlaps from the verified image component");
                        try {
                            sphere_partial::ProgressiveStats progress;
                            if(verifiedCache.bestSize>=2)
                                guided=sphere_partial::prepareProgressive(images,calibration,expectedOverlap,included,
                                    verifiedCache.recoveryFeatures,verifiedCache.recoveryPairs,reportStage,progress);
                            else guided=match_recovery::prepare(images,calibration,expectedOverlap,included,reportStage);
                            std::ofstream g(recoverySeed+".progressive.json");g<<"{\"seed\":"<<progress.seed
                              <<",\"initialFrames\":"<<progress.initial<<",\"newFrames\":"<<progress.linked
                              <<",\"testedOverlaps\":"<<progress.tested<<",\"naturalTrackAdditions\":"<<progress.natural
                              <<",\"verifiedLinks\":"<<progress.links<<",\"corroboratedLinks\":"<<progress.corroborated
                              <<",\"rotationUpdates\":"<<progress.rotationUpdates<<"}";
                        }catch(const cv::Exception&){reportStage("OpenCV: progressive pixel tracking unavailable; retaining descriptor recovery");}
                    }
                }else reportStage("OpenCV: retrying camera initialization with verified matches");
            }
            stitcher=Stitcher::create(Stitcher::PANORAMA);
            auto detector=makePtr<AdaptiveSift>(reportStage,boosted,retryUsed?&guided:nullptr);
            stitcher->setFeaturesFinder(detector);
            stitcher->setPanoConfidenceThresh(componentConfidence);
            stitcher->setFeaturesMatcher(makePtr<ReportingMatcher>(reportStage,featurePath,detector,matchConfidence,normalConfidence,componentConfidence,expectedOverlap,fullLayout||retryUsed,&verifiedCache,&groundModel,groundReport,retryUsed?&guided:nullptr));
            groupedUsed=false;groupedFallback=false;groupedCompleted=0;
            // If a grouped seed already failed global optimization, use the
            // original OpenCV initialization on retry instead of repeating it.
            if(!groupIds.empty() && !(retryUsed && groupedEverUsed)){
                stitcher->setEstimator(makePtr<GroupedEstimator>(reportStage,groupIds,componentConfidence,maxIterations,
                                                               &groupedUsed,&groupedFallback,&groupedCompleted));
            }else if(!groupIds.empty()){
                groupedFallback=true;
                reportStage("OpenCV: retrying with standard full-image camera initialization");
            }
            stitcher->setBundleAdjuster(makePtr<ReportingBundleAdjuster>(reportStage,maxIterations,images));
            stitcher->setRegistrationResol(-1);
            stitcher->setCompositingResol(-1);
            stitcher->setWarper(makePtr<cv::SphericalWarper>());
            reportStage(retryUsed?"OpenCV: recovering unresolved full-set geometry":"OpenCV: detecting features for all "+std::to_string(n)+" images");
            included.clear();
            try{
                status=stitcher->estimateTransform(images);
                included=stitcher->component();
            }catch(const IncompleteComponent& e){
                included=e.included;
                status=Stitcher::ERR_NEED_MORE_IMGS;
            }catch(const cv::Exception&){
                if(horizontalPanorama)throw;
                // Try the verified graph and then measured poses even if an
                // OpenCV camera optimizer throws rather than returns a status.
                status=Stitcher::ERR_CAMERA_PARAMS_ADJUST_FAIL;
                if(verifiedCache.bestSize>=2){
                    auto fs=verifiedCache.recoveryFeatures;auto ms=verifiedCache.recoveryPairs;
                    included=cv::detail::leaveBiggestComponent(fs,ms,componentConfidence);
                }
            }
            groupedEverUsed=groupedEverUsed||groupedUsed;
            groupedEverFallback=groupedEverFallback||groupedFallback;
            groupedBestCompleted=std::max(groupedBestCompleted,groupedCompleted);
            estimateMs=std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now()-estimateStart).count();
            saveReport(1,static_cast<int>(status),0,0);
            if(status==Stitcher::OK && included.size()==static_cast<size_t>(n))break;
        }
        initialVisualComponent=int(included.size());
        // An isolated featureless floor/pole must not force 27 usable
        // photographs out of the normal renderer. Before any partial
        // recovery, solve a coherent full capture chart using real tracks
        // and the recorded camera attitude, with one calibrated lens scale.
        // Only a sufficiently supported, held-out-validated solution may
        // enter the SAME renderer used by the successful OpenCV path.
        if(!horizontalPanorama&&(status!=Stitcher::OK||included.size()!=size_t(n))&&
           n==28&&targetIds.size()==28&&verifiedCache.bestSize>=20&&calibration.size()==size_t(n*10)){
            const auto priorIncluded=included;const auto priorStatus=status;
            try{
                bool ordered=true;for(int i=0;i<n;++i)ordered=ordered&&targetIds[i]==i;
                if(ordered){
                    reportStage("Photo Sphere: checking full capture geometry against verified image tracks");
                    auto& fs=verifiedCache.recoveryFeatures;auto& ms=verifiedCache.recoveryPairs;
                    sphere_partial::saveLocalMatches(recoverySeed+".tracks",fs,ms);
                    auto matches=sphere_partial::loadLocalMatches(recoverySeed+".tracks",n);
                    std::vector<sphere_ring::Pair> pairs;
                    for(auto& p:matches)pairs.push_back({p.a,p.b,p.points});
                    std::vector<sphere_ring::View> prior;
                    for(int i=0;i<n;++i)prior.push_back(sphere_partial::ringView(sphere_partial::measuredCamera(calibration,i),images[i]));
                    captureGraph=sphere_capture::solveGraph(prior,pairs);
                    if(captureGraph.accepted){
                        captureCameras.resize(n);
                        for(int i=0;i<n;++i){
                            auto& v=captureGraph.views[i];auto& c=captureCameras[i];
                            c.focal=v.focal*std::max(v.size.width,v.size.height);c.aspect=1.;
                            c.ppx=v.cx*v.size.width;c.ppy=v.cy*v.size.height;
                            Mat(v.R).convertTo(c.R,CV_32F);
                        }
                        included.resize(n);for(int i=0;i<n;++i)included[i]=i;
                        status=Stitcher::OK;
                        reportStage("Photo Sphere: full capture graph verified ("+std::to_string(captureGraph.visual)+
                            " visually supported cameras, "+std::to_string(captureGraph.poseOnly)+" recorded-pose cameras)");
                        // The ordinary matcher could throw before it passed
                        // the verified original points to the floor/ceiling
                        // model. Preserve them independently of rotation fits.
                        try{
                            verifiedCache.geometry.clear();
                            for(auto& p:matches)for(auto t:p.points){
                                auto a=images[p.a].size(),b=images[p.b].size();
                                verifiedCache.geometry.push_back({p.a,p.b,
                                    Point2f(t.first.x*(a.width-1),t.first.y*(a.height-1)),
                                    Point2f(t.second.x*(b.width-1),t.second.y*(b.height-1)),1.f});
                            }
                            if(groundModel.ready)groundModel.addVerified(verifiedCache.geometry);
                            groundModel.save(groundReport);
                        }catch(const std::exception&){reportStage("Photo Sphere: optional ground-track transfer unavailable");}
                    }else reportStage("Photo Sphere: full capture graph did not pass validation; retaining partial recovery");
                }
            }catch(const std::exception&){captureGraph.accepted=false;captureCameras.clear();included=priorIncluded;status=priorStatus;}
            estimateMs=std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now()-estimateStart).count();
            saveReport(1,static_cast<int>(status),0,0);
        }
        // The two main estimation attempts have finished. A missing image
        // is not a renderer failure. Retain the strongest independently solved
        // component, or the constrained measured chart if BA cannot converge.
        if(!horizontalPanorama&&(status!=Stitcher::OK||included.size()!=size_t(n))){
            partialAssembly=true;assemblyBase="measured_attitude";
            std::vector<sphere_partial::Camera> measured(n),refined,core(n);
            for(int i=0;i<n;++i)measured[i]=sphere_partial::measuredCamera(calibration,i);
            if(verifiedCache.bestSize>=2)try{
                reportStage("Photo Sphere: retaining strongest verified image component");
                auto fs=verifiedCache.recoveryFeatures;auto ms=verifiedCache.recoveryPairs;
                sphere_partial::saveLocalMatches(recoverySeed+".tracks",fs,ms);
                try{
                auto stats=sphere_partial::refineMeasured(images,fs,ms,calibration,refined);
                if(stats.refined)sphere_partial::saveRefined(recoverySeed+".pose",refined);
                std::ofstream g(recoverySeed+".geometry.json");
                g<<"{\"rotationLinks\":"<<stats.edges<<",\"waterHorizons\":"<<stats.horizons
                 <<",\"refinedFrames\":"<<stats.refined<<",\"rotationResidualBeforeDeg\":"<<stats.before
                 <<",\"rotationResidualAfterDeg\":"<<stats.after<<"}";
                }catch(const std::exception&){refined.clear();}
                auto ids=cv::detail::leaveBiggestComponent(fs,ms,componentConfidence);
                std::vector<CameraParams> solved;
                cv::detail::HomographyBasedEstimator estimator;
                if(ids.size()>=2&&estimator(fs,ms,solved)){
                    for(auto& c:solved)c.R.convertTo(c.R,CV_32F);
                    cv::detail::BundleAdjusterRay adjust;adjust.setConfThresh(componentConfidence);
                    adjust.setTermCriteria(cv::TermCriteria(cv::TermCriteria::COUNT|cv::TermCriteria::EPS,100,1e-6));
                    if(adjust(fs,ms,solved)){
                        core=sphere_partial::fromSolved(solved,ids,images);
                        sphere_partial::checkpoint(recoverySeed,solved,ids,images);
                    }
                }
            }catch(const std::exception&){reportStage("Photo Sphere: component optimizer unavailable; using verified measured chart");}
            assemblyBaseVisual=int(std::count_if(core.begin(),core.end(),[](const auto& c){return c.priority==2;}));
            if(assemblyBaseVisual){
                assemblyBase="verified_component";
                assemblyCameras=sphere_partial::combine(core,measured,&assemblyUpright);
            }else{
                assemblyCameras=refined.size()==size_t(n)?refined:measured;assemblyUpright=true;
                assemblyBaseVisual=int(std::count_if(assemblyCameras.begin(),assemblyCameras.end(),[](const auto& c){return c.priority==2;}));
                if(assemblyBaseVisual)assemblyBase="visually_constrained_measured_chart";
            }
            included.clear();
            for(int i=0;i<n;++i)if(assemblyCameras[i].priority&&sphere_partial::valid(assemblyCameras[i])){
                const auto& v=assemblyCameras[i];CameraParams c;
                c.focal=v.focal*std::max(images[i].cols,images[i].rows);c.aspect=1.;
                c.ppx=v.cx*images[i].cols;c.ppy=v.cy*images[i].rows;
                Mat(v.R).convertTo(c.R,CV_32F);captureCameras.push_back(c);included.push_back(i);
            }
            if(included.empty())throw std::runtime_error("No usable visual or measured camera geometry");
            status=Stitcher::OK;
        }
        // Panorama still requires a single fully connected, complete result.
        if(horizontalPanorama&&(included.size()!=size_t(n)||status!=Stitcher::OK))
            throw std::runtime_error("OpenCV could not solve all panorama images; no partial panorama saved");
        verifiedCache.baseline.clear();verifiedCache.pairs.clear();
        // Final verified matches, after independent structural-line checks,
        // are available to the same scene checks on a successful solve.
        std::vector<sphere_partial::SourcePair> sceneVerified,sceneNatural;
        if(!horizontalPanorama){
            try{
                sphere_partial::saveLocalMatches(recoverySeed+".tracks",verifiedCache.recoveryFeatures,verifiedCache.recoveryPairs);
                sceneVerified=sphere_partial::loadLocalMatches(recoverySeed+".tracks",n);
            }catch(const std::exception&){}
        }
        verifiedCache.recoveryFeatures.clear();verifiedCache.recoveryPairs.clear();
        sphere_partial::UnifiedStats unified;
        sphere_partial::FrontierTracks frontier;
        std::vector<sphere_render::AlignmentLink> finalAlignmentLinks;
        std::vector<sphere_partial::Camera> sceneCameras;
        std::vector<Mat> sceneThumbs;
        std::vector<uchar> protectedSceneFrames(n,0);
        reportStage("OpenCV: orienting solved sphere and calculating spherical layout");
        auto cameras=(captureGraph.accepted||partialAssembly)?std::move(captureCameras):stitcher->cameras();
        if(cameras.size()!=included.size())throw std::runtime_error("OpenCV camera/component mismatch");
        std::vector<cv::Vec3d> originalDirections;
        for(const auto& c:cameras)originalDirections.push_back(cameraDirection(c));
        cv::Vec3d down;bool oriented=false;
        bool verticalPanorama=horizontalPanorama&&panoramaAxis==1;
        if(importedPanorama){
            std::vector<panorama_axis::View> views;
            for(const auto& camera:cameras){
                Mat R;camera.R.convertTo(R,CV_64F);
                panorama_axis::View v;
                for(int j=0;j<3;++j){v.right[j]=R.at<double>(j,0);v.down[j]=R.at<double>(j,1);v.forward[j]=R.at<double>(j,2);}
                views.push_back(v);
            }
            verticalPanorama=panorama_axis::inferVertical(views);
        }
        panorama_level::Estimate level;
        std::string orientationMethod="middle-ring plane with upper/lower sign";
        Vec3d chartGravity(0,0,0);
        if(horizontalPanorama){
            if(panoramaGravity&&env->GetArrayLength(panoramaGravity)==n*3){
                std::vector<jfloat> data(n*3);
                env->GetFloatArrayRegion(panoramaGravity,0,n*3,data.data());
                if(env->ExceptionCheck())return;
                std::vector<panorama_level::Vec> measured;
                for(size_t i=0;i<cameras.size();++i){
                    const int j=included[i]*3;
                    Vec3d g(data[j],data[j+1],data[j+2]);
                    if(!std::isfinite(cv::norm(g))||std::abs(cv::norm(g)-1.)>.1)continue;
                    measured.push_back(levelVec(matrix33(cameras[i].R)*g));
                }
                level=panorama_level::consensus(measured);
            }
            if(level.support>0)orientationMethod="gravity-aligned camera world";
            else{
                try{level=visualPanoramaGravity(cameras,images,included,importedPanorama,verticalPanorama,orientationMethod,reportStage);}
                catch(const cv::Exception&){level={};}
                if(!level.support)orientationMethod=verticalPanorama?"vertical camera sweep and camera right axes":
                    importedPanorama?"unconstrained average image upright (no reliable level evidence)":"horizontal camera sweep and camera down axes";
            }
            orientHorizontalPanorama(cameras,down,oriented,verticalPanorama,level,chartGravity,importedPanorama);
            if(!oriented)throw std::runtime_error("Could not establish panorama orientation");
            reportStage("OpenCV: panorama leveling: "+orientationMethod+" ("+std::to_string(level.support)+" supports)");
        }else {
            if(captureGraph.accepted||(partialAssembly&&assemblyUpright)){
                // The measured graph is already in the upright chart. An
                // arbitrary ring-based world tilt would undo its gravity.
                down=Vec3d(0,1,0);oriented=true;
                orientationMethod=partialAssembly?"retained component in measured chart":"calibrated capture graph with measured gravity";
            }else orientSphere(cameras,included,targetIds,down,oriented);
            // The established renderer remains the baseline. Extra scene
            // observations are tested in its upright chart before plane
            // geometry, so no correction invalidates a previously fitted plane.
            try{
                sceneCameras=sphere_partial::fromSolved(cameras,included,images);
                if(partialAssembly)for(int i=0;i<n;++i)sceneCameras[i].priority=assemblyCameras[i].priority;
                if(captureGraph.accepted){assemblyBase="verified_capture_graph";assemblyBaseVisual=captureGraph.visual;}

                if(captureGraph.accepted)for(int i=0;i<n;++i)
                    if(!captureGraph.supported[i]&&sceneCameras[i].priority)sceneCameras[i].priority=1;
                sceneThumbs=sphere_partial::sceneThumbnails(images);
                for(const auto& edge:groundModel.edges)if(edge.accepted&&edge.lines>=3){
                    protectedSceneFrames[edge.a]=protectedSceneFrames[edge.b]=1;
                }
                unified.protectedFrames=int(std::count(protectedSceneFrames.begin(),protectedSceneFrames.end(),uchar(1)));
                // Source tracks refer to original file indices. Do not
                // evaluate a correspondence against an unavailable camera.
                if(!partialAssembly&&!captureGraph.accepted&&std::any_of(sceneCameras.begin(),sceneCameras.end(),[](const auto& c){return !c.priority;}))
                    throw std::runtime_error("Scene refinement camera unavailable");
                if(partialAssembly)sceneVerified.erase(std::remove_if(sceneVerified.begin(),sceneVerified.end(),[&](const auto& p){
                    return !sceneCameras[p.a].priority||!sceneCameras[p.b].priority;
                }),sceneVerified.end());
                if(partialAssembly||captureGraph.accepted){
                    // Search the actual solved chart, not a second independent
                    // pose-only chart. Its known cameras are fixed anchors.
                    frontier=sphere_partial::frontierRecover(sceneThumbs,sceneCameras,expectedOverlap,sceneVerified,unified,reportStage);
                    sceneNatural=frontier.global;assemblyPromoted=unified.frontierPromoted;
                    auto accepted=sceneNatural;
                    accepted.erase(std::remove_if(accepted.begin(),accepted.end(),[&](const auto& p){return sceneCameras[p.a].priority!=2||sceneCameras[p.b].priority!=2;}),accepted.end());
                    auto merged=sphere_partial::mergeSourcePairs(sceneVerified,accepted);
                    sphere_partial::publishSolved(sceneCameras,included,images,cameras);
                    // Transfer verified original point tracks to the existing
                    // structural plane tools, even when matching threw early.
                    if(partialAssembly||!accepted.empty())verifiedCache.geometry.clear();
                    if(partialAssembly||!accepted.empty())for(auto& p:merged)for(auto t:p.points){
                        auto a=images[p.a].size(),b=images[p.b].size();
                        verifiedCache.geometry.push_back({p.a,p.b,Point2f(t.first.x*(a.width-1),t.first.y*(a.height-1)),
                            Point2f(t.second.x*(b.width-1),t.second.y*(b.height-1)),1.f});
                    }
                    if((partialAssembly||!accepted.empty())&&groundModel.ready)groundModel.addVerified(verifiedCache.geometry);
                }else sceneNatural=sphere_partial::supplementalTracks(sceneThumbs,sceneCameras,expectedOverlap,sceneVerified,unified,reportStage);
                auto candidate=sceneCameras;
                sphere_partial::evaluateSolvedScene(originalPaths,sceneThumbs,calibration,sceneVerified,sceneNatural,
                    protectedSceneFrames,candidate,unified,reportStage);
                if(unified.cameraAccepted||unified.globalLevel){
                    sphere_partial::publishSolved(candidate,included,images,cameras);
                    sceneCameras.swap(candidate);
                }
            }catch(const std::exception&){
                sceneThumbs.clear();
                if(!partialAssembly&&!captureGraph.accepted)sceneCameras.clear();
                reportStage("Photo Sphere: optional scene checks unavailable; keeping established camera geometry");
            }
            if(partialAssembly||captureGraph.accepted){
                for(int i=0;i<n;++i)assemblyPriority[i]=sceneCameras.size()==size_t(n)?sceneCameras[i].priority:
                    (partialAssembly?assemblyCameras[i].priority:(captureGraph.supported[i]?2:1));
                reportStage("Photo Sphere: composing "+std::to_string(included.size())+" sources using retained visual geometry");
            }
            // If later geometry/compositing fails the solved camera set survives.
            try{
                if(partialAssembly||captureGraph.accepted){
                    std::vector<CameraParams> known;std::vector<int> ids;
                    for(size_t k=0;k<included.size();++k)if(assemblyPriority[included[k]]==2){known.push_back(cameras[k]);ids.push_back(included[k]);}
                    if(!known.empty())sphere_partial::checkpoint(recoverySeed,known,ids,images);
                }else sphere_partial::checkpoint(recoverySeed,cameras,included,images);
            }catch(const std::exception&){}
        }
        reportStage("OpenCV: solving shared ground plane from verified lines and points");
        std::vector<ground::Placement> placements(images.size());
        try{placements=groundModel.solve(cameras,included,sensor,reportStage);}
        catch(const cv::Exception&){reportStage("OpenCV: ground solve unavailable; retaining original projections");}
        try{ground::refineSharedStructure(groundModel,images,cameras,included,placements,reportStage);}
        catch(const cv::Exception&){reportStage("OpenCV: shared structural fit unavailable; retaining baseline ground placements");}
        // A single projective mapping for each sufficiently supported lower
        // photograph. No free-form mesh, sensor fallback patch, or image pre-warp.
        RefinementResult refinement;refinement.meshes.resize(cameras.size());refinement.guided=cameras;
        refinement.guideAvailable.assign(cameras.size(),0);
        for(size_t i=0;i<cameras.size();++i){
            const int index=included[i];auto& placement=placements[index];auto& m=refinement.meshes[i];
            if(!placement.active)continue;
            const auto sz=images[index].size();const double w=sz.width-1,h=sz.height-1;
            const Matx33d R=matrix33(cameras[i].R),K=matrix33(cameras[i].K());
            const Matx33d pixel(w,0,0,0,h,0,0,0,1);
            const Matx33d world=Matx33d(1,0,0,0,0,1,0,1,0)*R*K.inv()*pixel;
            const Matx33d H=pixel.inv()*placement.sourceToWorld.inv()*world,inv=H.inv();
            double minx=1e10,miny=1e10,maxx=-1e10,maxy=-1e10,sign=0;
            bool valid=true;
            for(Point2d corner:{Point2d(0,0),Point2d(0,1),Point2d(1,0),Point2d(1,1)}){
                const Vec3d v=inv*Vec3d(corner.x,corner.y,1);
                if(!std::isfinite(v[2])||std::abs(v[2])<1e-8||(sign!=0&&sign*v[2]<0)){valid=false;break;}
                sign=v[2];const Point2d q(v[0]/v[2],v[1]/v[2]);
                if(!std::isfinite(q.x)||!std::isfinite(q.y)||q.x<-1.5||q.x>2.5||q.y<-1.5||q.y>2.5){valid=false;break;}
                minx=std::min(minx,q.x);maxx=std::max(maxx,q.x);miny=std::min(miny,q.y);maxy=std::max(maxy,q.y);
            }
            // Never project through infinity or turn a near-ground frame into
            // a vast image covering unrelated scene content.
            if(!valid||maxx-minx>3.2||maxy-miny>3.2){placement.active=false;continue;}
            m.active=m.projective=true;m.planeH=H;m.rinv=R.t();
            m.planeBounds=Rect2d(minx,miny,maxx-minx,maxy-miny);m.evidence=placement.points;m.groundPlaneSupports=placement.edges;
            ++refinement.accepted;
        }
        groundModel.save(groundReport,placements);
        auto lowerProposal=pole::prepareLower(groundModel,included);
        pole::Proposal upperProposal;
        try{upperProposal=pole::prepareUpper(images,targetIds,calibration,expectedOverlap,cameras,included,sensor,verifiedCache.geometry,
            report.substr(0,report.find_last_of('/'))+"/opencv-upper-lines.json",reportStage);}
        catch(const std::exception&){reportStage("OpenCV: upper plane unavailable; retaining Build 227 geometry");}
        verifiedCache.geometry.clear();
        const auto diagnosticRoot=report.substr(0,report.find_last_of('/'));
        // Camera estimation is complete. Release the Stitcher and all its
        // retained image/feature/warp state before allocating the output.
        stitcher.release();
        constexpr int diagnosticWidth=1024;
        const int oldThreadCount=cv::getNumThreads();
        struct RestoreThreads {int count;~RestoreThreads(){cv::setNumThreads(count);}} restoreThreads{oldThreadCount};
        cv::setNumThreads(std::max(1,std::min(6,cv::getNumberOfCPUs())));
        reportStage("OpenCV: checking exact source footprints on the virtual sphere");
        auto renderFrames=sphere_render::makeFrames(images,cameras,included,placements,true,targetIds);
        auto baseFrames=sphere_render::makeFrames(images,cameras,included,placements,false,targetIds);
        Mat before=sphere_render::coverage(baseFrames,diagnosticWidth);
        Mat after=sphere_render::coverage(renderFrames,diagnosticWidth);
        const int originalCoveragePixels=cv::countNonZero(before);
        int planeCoveragePixels=cv::countNonZero(after),rejectedCoveragePlacements=0;
        cv::imwrite(diagnosticRoot+"/coverage-before-refinement.png",before);
        // Same whole-plane quality guard as the previous build; use the
        // exact new output mapping for the coverage comparison.
        if(planeCoveragePixels+diagnosticWidth*diagnosticWidth/40<originalCoveragePixels){
            for(size_t i=0;i<cameras.size();++i)if(placements[included[i]].active){
                placements[included[i]].active=false;refinement.meshes[i].active=false;++rejectedCoveragePlacements;
            }
            refinement.accepted=0;renderFrames=baseFrames;planeCoveragePixels=originalCoveragePixels;after=before.clone();
        }
        const int beforeFloorExpansionCoverage=planeCoveragePixels;
        sphere_render::joint_ground::Result jointResult;
        if(jointSurfaceRequested){
            try{
                auto candidateFrames=renderFrames;
                jointResult=sphere_render::joint_ground::solve(candidateFrames,groundModel,included,aiDepth,aiCleanupRequested&&!horizontalPanorama,reportStage);
                if(jointResult.applied){
                    Mat candidateCoverage=sphere_render::coverage(candidateFrames,diagnosticWidth);
                    renderFrames=std::move(candidateFrames);after=std::move(candidateCoverage);
                    planeCoveragePixels=cv::countNonZero(after);
                }
            }catch(const std::exception&){jointResult=sphere_render::joint_ground::Result();
                jointResult.diagnostics="{\"applied\":false,\"reason\":\"solver_exception\"}";
                reportStage("OpenCV: joint floor solve unavailable; retaining Build 230 fallback");
            }
        }else jointResult.diagnostics="{\"applied\":false,\"reason\":\"disabled\"}";
        // Keep the geometry-driven pole projection as a single original
        // footprint. Coverage is measured, never used to stretch it.
        sphere_render::FloorExpansion floorExpansion;
        sphere_render::floor_recovery::Result poleRecovery;
        if(jointResult.applied) poleRecovery.diagnostics="{\"applied\":false,\"reason\":\"joint_surface_selected\"}";
        else try{
            auto candidateFrames=renderFrames;
            poleRecovery=sphere_render::floor_recovery::solve(candidateFrames,lowerProposal,reportStage);
            if(poleRecovery.applied){
                Mat candidateCoverage=sphere_render::coverage(candidateFrames,diagnosticWidth);
                renderFrames=std::move(candidateFrames);
                // Keep the stored source-to-world mapping in step with the
                // exact projection used by all subsequent stages.
                for(size_t i=0;i<renderFrames.size();++i)if(renderFrames[i].target==0){
                    Matx33d P;for(int k=0;k<9;++k)P.val[k]=renderFrames[i].projection.val[k];
                    placements[included[i]].sourceToWorld=Matx33d(1,0,0,0,0,1,0,1,0)*P.inv();
                    placements[included[i]].scale*=poleRecovery.scale;
                }
                after=std::move(candidateCoverage);
                planeCoveragePixels=cv::countNonZero(after);
                floorExpansion.scale=poleRecovery.scale;floorExpansion.recovered=poleRecovery.gained;
            }
        }catch(const std::exception&){reportStage("OpenCV: pole recovery unavailable; retaining measured projection");}
        reportStage("OpenCV: preserving a single verified floor-pole projection");
        if(!horizontalPanorama){
            for(size_t i=0;i<renderFrames.size();++i){
                const int id=included[i];
                bool upperLine=false;
                for(const auto& edge:upperProposal.evidence)if(edge.lines.size()>=3&&
                    (edge.a==int(i)||edge.b==int(i)))upperLine=true;
                renderFrames[i].naturalProtected=upperLine||protectedSceneFrames[id]||placements[id].active||
                    renderFrames[i].ground||renderFrames[i].jointGround||renderFrames[i].target==0||renderFrames[i].target==27;
            }
            reportStage("Photo Sphere: checking local natural-feature mesh residuals");
            if(!sceneCameras.empty()&&!sceneThumbs.empty())try{
                auto candidateFrames=renderFrames;
                sphere_partial::evaluateSolvedMeshes(sceneThumbs,sceneCameras,sceneVerified,sceneNatural,included,candidateFrames,unified,partialAssembly||captureGraph.accepted);
                if(partialAssembly||captureGraph.accepted)sphere_partial::frontierMeshes(sceneThumbs,sceneCameras,expectedOverlap,sceneVerified,frontier,included,candidateFrames,unified,reportStage);
                if(unified.meshAccepted)renderFrames.swap(candidateFrames);
            }catch(const std::exception&){}
            std::ofstream sceneReport(diagnosticRoot+"/unified-scene.json");
            sceneReport<<sphere_partial::unifiedDiagnostics(unified);
            // Preserve real, normalized source correspondences through the
            // final geometry/colour stage; indexes must match renderFrames.
            if(partialAssembly||captureGraph.accepted){
                auto links=sphere_partial::mergeSourcePairs(sphere_partial::mergeSourcePairs(sceneVerified,frontier.global),frontier.local);
                std::vector<int> index(n,-1);for(size_t k=0;k<included.size();++k)index[included[k]]=int(k);
                for(auto& p:links)if(p.a>=0&&p.b>=0&&p.a<n&&p.b<n&&index[p.a]>=0&&index[p.b]>=0){
                    int a=index[p.a],b=index[p.b];if(a>b){std::swap(a,b);for(auto& t:p.points)std::swap(t.first,t.second);}
                    finalAlignmentLinks.push_back({a,b,std::move(p.points)});
                }
            }
            if(udisPredictor){
                int attempted=0,accepted=0,points=0;
                try{
                    auto cls=env->GetObjectClass(udisPredictor);
                    auto method=env->GetMethodID(cls,"predict","([F[F)[F");env->DeleteLocalRef(cls);
                    if(env->ExceptionCheck()){env->ExceptionClear();method=nullptr;}
                    if(method){
                        auto pairs=sceneVerified;
                        std::sort(pairs.begin(),pairs.end(),[](const auto& a,const auto& b){return a.points.size()>b.points.size();});
                        std::vector<int> idx(n,-1);for(size_t k=0;k<included.size();k++)idx[included[k]]=int(k);
                        std::set<int> visited;
                        // Bounded, diverse verified pairs. No independently warped
                        // photograph is substituted for a spherical source frame.
                        for(int pass=0;pass<2&&attempted<8;pass++)for(const auto& pair:pairs){
                            if(attempted>=8)break;
                            if(pair.a<0||pair.b<0||pair.a>=n||pair.b>=n||idx[pair.a]<0||idx[pair.b]<0||pair.points.size()<12)continue;
                            if(visited.count(pair.a)&&visited.count(pair.b))continue;
                            if(pass==0&&visited.count(pair.a)+visited.count(pair.b)>0)continue;
                            visited.insert(pair.a);visited.insert(pair.b);attempted++;
                            reportStage("UDIS++: verifying overlap "+std::to_string(attempted)+"/8");
                            try {
                                auto a=udis_sphere::normalized(images[pair.a]),b=udis_sphere::normalized(images[pair.b]);
                                auto motion=udis_sphere::predict(env,udisPredictor,method,a,b);
                                if(motion.empty())continue;
                                auto p=udis_sphere::corroborated(a,b,motion.data(),pair.points);
                                if(p.empty())continue;
                                int i=idx[pair.a],j=idx[pair.b];
                                if(i>j){std::swap(i,j);for(auto& t:p)std::swap(t.first,t.second);}
                                points+=int(p.size());accepted++;
                                auto link=std::find_if(finalAlignmentLinks.begin(),finalAlignmentLinks.end(),[&](const auto& l){return l.a==i&&l.b==j;});
                                if(link!=finalAlignmentLinks.end())link->points.insert(link->points.end(),p.begin(),p.end());
                                else finalAlignmentLinks.push_back({i,j,std::move(p)});
                            }catch(const std::exception&){}
                        }
                    }
                }catch(const std::exception&){}
                std::ofstream f(diagnosticRoot+"/udis.json");
                f<<"{\"model\":\"UDIS++ FP32\",\"attemptedPairs\":"<<attempted<<",\"acceptedPairs\":"<<accepted<<",\"corroboratedPoints\":"<<points<<",\"independentPairSeamsDisabled\":true}";
            }
            sceneThumbs.clear();sceneCameras.clear();sceneVerified.clear();sceneNatural.clear();
        }
        groundModel.save(groundReport,placements);
        cv::imwrite(diagnosticRoot+"/coverage-before-blend.png",after);
        baseFrames.clear();before.release();
        if(partialAssembly||captureGraph.accepted)for(size_t k=0;k<renderFrames.size();++k)
            renderFrames[k].registrationPriority=assemblyPriority[included[k]];
        reportStage("OpenCV: using "+std::to_string(refinement.accepted)+" line-supported ground placements; bounded composition");
        std::vector<double> focals;
        for(const auto& c:cameras)focals.push_back(c.focal);
        std::sort(focals.begin(),focals.end());
        const size_t mid=focals.size()/2;
        const double focal=focals.size()%2?focals[mid]:(focals[mid-1]+focals[mid])*.5;
        auto angle=[](double radians){return radians*180.0/CV_PI;};
        auto pitch=[&](const cv::Vec3d& d){return angle(std::asin(std::max(-1.0,std::min(1.0,-d[1]))));};
        auto yaw=[&](const cv::Vec3d& d){return angle(std::atan2(d[0],d[2]));};
        std::vector<int> frameCoverage(cameras.size(),0),frameSelected(cameras.size(),0);
        std::vector<Vec3f> gains(cameras.size(),Vec3f(1,1,1));
        std::vector<int> fallback(cameras.size(),0);
        int prePixels=-1,postPixels=-1,finalPixels=-1,recoveredPixels=0;
        sphere_render::LocalAlignment localDiagnostics;sphere_render::SubjectPlan subjectDiagnostics;sphere_render::ceiling::Plan ceilingDiagnostics;long long subjectBlendExcluded=0;std::string upperValidation="{}",lowerValidation="{}",highlightDiagnostics="{}",photometricDiagnostics="{}",regionDiagnostics="{}",localColourDiagnostics="{}";long long regionalSelected=0;long long upperRendered=0,lowerRendered=0;int naturalGraphCuts=0,naturalSeamChanged=0;
        int seamMoved=0,groundPathMoved=0,groundPaths=0;double groundCostBefore=0,groundCostAfter=0;
        std::string nadirDiagnostics="{\"status\":\"not_requested\"}";
        auto saveProjection=[&](const std::string& stage){
            std::ofstream f(diagnosticRoot+"/opencv-projection.json");
            f<<"{\"stage\":\""<<stage<<"\",\"orientationApplied\":"<<(oriented?"true":"false")
             <<",\"orientationMethod\":\""<<orientationMethod<<"\",\"relativeCameraGeometryChanged\":false"
             <<",\"panoramaLevelSupports\":"<<level.support<<",\"panoramaLevelResidualDegrees\":"<<level.rmsDegrees<<",\"focalOptimizationUnrestricted\":true,\"localRefinementApplied\":"<<((localDiagnostics.rewFitted>0||localDiagnostics.count>0||!localDiagnostics.edgeMeasurements.empty())?"true":"false")<<",\"groundPlaneRefinementApplied\":"<<(refinement.accepted>0?"true":"false")
             <<",\"sensorDirectionGuidanceAvailable\":false,\"acceptedLocalMeshes\":"<<std::count_if(localDiagnostics.accepted.begin(),localDiagnostics.accepted.end(),[](int n){return n>0;})<<",\"freeFormMeshDisabled\":true,\"boundedMeasuredOffsets\":true"
             <<",\"acceptedGroundPlanePlacements\":"<<refinement.accepted<<",\"rejectedCoveragePlacements\":"<<rejectedCoveragePlacements
             <<",\"compositor\":\"direct_output_strip_verified_point_coherent_band_and_seam_composition\",\"multibandDisabled\":true,\"contrastAwareNarrowFeather\":true"
             <<",\"unifiedScene\":"<<sphere_partial::unifiedDiagnostics(unified)<<",\"naturalSeamGraphCuts\":"<<naturalGraphCuts<<",\"naturalSeamChangedCells\":"<<naturalSeamChanged
             <<",\"ringPreferredAtPoles\":true,\"lowFrequencyColourBlend\":true,\"originalProjectionHoleFallback\":true,\"floorDuplicateProjectionDisabled\":true,\"contentAwareSeams\":true"
             <<",\"floorCoverageStretchDisabled\":true,\"floorFootprintScale\":"<<floorExpansion.scale<<",\"floorFootprintAnchor\":["<<floorExpansion.anchorX<<","<<floorExpansion.anchorZ<<"]"
             <<",\"floorFootprintAnchorPoints\":"<<floorExpansion.anchorPoints<<",\"floorFootprintAnchorMedianShift\":"<<floorExpansion.anchorMedianShift
             <<",\"floorFootprintRecoverableBefore\":"<<floorExpansion.missingBefore<<",\"floorFootprintRecovered\":"<<floorExpansion.recovered
             <<",\"floorRecovery\":"<<poleRecovery.diagnostics
             <<",\"nadirCleanup\":"<<nadirDiagnostics
              <<",\"jointGroundCorrection\":"<<jointResult.diagnostics
             <<",\"primaryCoverageBeforeFloorExpansion\":"<<beforeFloorExpansionCoverage
             <<",\"rew\":{\"cornerTracks\":"<<localDiagnostics.rewCorners
             <<",\"edgeNormalTracks\":"<<localDiagnostics.rewEdges
             <<",\"fittedFrames\":"<<localDiagnostics.rewFitted
             <<",\"meanMeasuredResidualBefore\":"<<localDiagnostics.rewErrorBefore
             <<",\"meanMeasuredResidualAfter\":"<<localDiagnostics.rewErrorAfter<<"}"
             <<",\"seamResidual\":"<<localDiagnostics.seamResidualDiagnostics
             <<",\"narrowSeams\":"<<localDiagnostics.narrowSeamDiagnostics
             <<",\"visibleShape\":"<<localDiagnostics.visibleShapeDiagnostics
             <<",\"verifiedEdgeNormalMeasurements\":"<<localDiagnostics.edgeMeasurements.size()
             <<",\"coherentForegroundBands\":"<<localDiagnostics.bands.size()
             <<",\"compositionStripRows\":64,\"compositionThreads\":"<<cv::getNumThreads()
             <<",\"outputWidth\":"<<width<<",\"outputHeight\":"<<width/2
             <<",\"originalCoveragePixels\":"<<originalCoveragePixels<<",\"planeCoveragePixels\":"<<planeCoveragePixels
             <<",\"originalRecoverableCoveragePixels\":"<<originalCoveragePixels<<",\"meshRecoverableCoveragePixels\":"<<planeCoveragePixels
             <<",\"guidedRecoveredPixels\":0,\"verifiedSupplementalFlowPoints\":"<<localDiagnostics.count<<",\"gradientAwareSeams\":true,\"groundSeamPaths\":"<<groundPaths<<",\"groundSeamPathChangedCells\":"<<groundPathMoved<<",\"groundSeamCostBefore\":"<<groundCostBefore<<",\"groundSeamCostAfter\":"<<groundCostAfter<<",\"seamChangedCells\":"<<seamMoved<<",\"seamGridWidth\":768,\"seamGridHeight\":384"
             <<",\"estimatedOriginalDown\":["<<down[0]<<","<<down[1]<<","<<down[2]<<"]"
             <<",\"nativeFocal\":"<<focal<<",\"renderFocal\":"<<width/(2.0*CV_PI)
             <<",\"nativeRoi\":[0,0,"<<width<<","<<width/2<<"]"
             <<",\"periodicPadding\":false,\"directPeriodicLongitude\":true,\"coverageMapWidth\":"<<diagnosticWidth<<",\"coverageMapHeight\":"<<diagnosticWidth/2
             <<",\"preBlendCoveredPixels\":"<<prePixels<<",\"postBlendCoveredPixels\":"<<postPixels
             <<",\"finalCoveredPixels\":"<<finalPixels<<",\"recoveredCoveredPixels\":"<<recoveredPixels<<",\"frames\":[";
            for(size_t i=0;i<cameras.size();++i){
                if(i)f<<",";const auto d=cameraDirection(cameras[i]);
                const int id=included[i];float x,y,score;
                const bool north=sphere_render::project(renderFrames[i],Vec3f(0,-1,0),x,y,score);
                const bool south=sphere_render::project(renderFrames[i],Vec3f(0,1,0),x,y,score);
                f<<"{\"inputIndex\":"<<id<<",\"targetId\":"<<(targetIds.empty()?-1:targetIds.at(id))
                 <<",\"originalYawDeg\":"<<yaw(originalDirections[i])<<",\"originalPitchDeg\":"<<pitch(originalDirections[i])
                 <<",\"yawDeg\":"<<yaw(d)<<",\"pitchDeg\":"<<pitch(d)<<",\"focal\":"<<cameras[i].focal
                 <<",\"containsSkyPole\":"<<(north?"true":"false")<<",\"containsFloorPole\":"<<(south?"true":"false")
                 <<",\"localMeshApplied\":"<<(i<localDiagnostics.accepted.size()&&localDiagnostics.accepted[i]>0?"true":"false")<<",\"verifiedLocalMeasurements\":"<<(i<localDiagnostics.accepted.size()?localDiagnostics.accepted[i]:0)<<",\"groundPlaneApplied\":"<<(placements[id].active?"true":"false")
                 <<",\"groundPlaneSupports\":"<<placements[id].edges<<",\"groundMedianError\":"<<placements[id].error
                 <<",\"groundPlaneScale\":"<<placements[id].scale
                 <<",\"sourceSupportedOutputPixels\":"<<frameCoverage[i]<<",\"sourceSelectedOutputPixels\":"<<frameSelected[i]
                 <<",\"exposureGain\":"<<sphere_render::luminance(gains[i])
                 <<",\"exposureGainBGR\":["<<gains[i][0]<<","<<gains[i][1]<<","<<gains[i][2]<<"]"
                 <<",\"originalProjectionFallbackPixels\":"<<fallback[i]
                 <<",\"projectionMatrix\":[";
                for(int k=0;k<9;++k){if(k)f<<",";f<<renderFrames[i].projection.val[k];}
                f<<"],\"jointGroundApplied\":"<<(renderFrames[i].jointGround?"true":"false")<<",\"jointProjectionMatrix\":[";
                for(int k=0;k<9;++k){if(k)f<<",";f<<renderFrames[i].jointProjection.val[k];}
                f<<"],\"originalProjectionMatrix\":[";
                for(int k=0;k<9;++k){if(k)f<<",";f<<renderFrames[i].original.val[k];}
                f<<"],\"sourceSize\":["<<images[id].cols<<","<<images[id].rows<<"]}";
            }
            f<<"],\"localReferenceWidth\":1536,\"localReferenceHeight\":768,\"localPairs\":[";
            for(size_t k=0;k<localDiagnostics.pairs.size();++k){
                if(k)f<<",";auto p=localDiagnostics.pairs[k];
                f<<"{\"a\":"<<included[p.a]<<",\"b\":"<<included[p.b]<<",\"raw\":"<<p.raw<<",\"accepted\":"<<p.accepted<<",\"medianDisplacementPx\":"<<p.medianShift<<"}";
            }
            f<<"],\"localMeasurements\":[";
            for(size_t k=0;k<localDiagnostics.measurements.size();++k){
                if(k)f<<",";auto m=localDiagnostics.measurements[k];
                f<<"["<<included[m.a]<<","<<included[m.b]<<","<<m.p.x<<","<<m.p.y<<","<<m.d.x<<","<<m.d.y<<","<<m.confidence<<"]";
            }
            f<<"],\"edgePairs\":[";
            for(size_t k=0;k<localDiagnostics.edgePairs.size();++k){
                if(k)f<<",";auto p=localDiagnostics.edgePairs[k];
                f<<"{\"a\":"<<included[p.a]<<",\"b\":"<<included[p.b]<<",\"raw\":"<<p.raw<<",\"accepted\":"<<p.accepted<<",\"medianDisplacementPx\":"<<p.medianShift<<"}";
            }
            f<<"],\"edgeMeasurements\":[";
            for(size_t k=0;k<localDiagnostics.edgeMeasurements.size();++k){
                if(k)f<<",";auto m=localDiagnostics.edgeMeasurements[k];
                f<<"["<<included[m.a]<<","<<included[m.b]<<","<<m.p.x<<","<<m.p.y<<","<<m.d.x<<","<<m.d.y<<","<<m.confidence<<"]";
            }
            f<<"],\"foregroundBands\":[";
            for(size_t k=0;k<localDiagnostics.bands.size();++k){
                if(k)f<<",";const auto& m=localDiagnostics.bands[k];
                f<<"{\"a\":"<<included[m.a]<<",\"b\":"<<included[m.b]<<",\"x\":"<<m.x
                 <<",\"top\":"<<m.top<<",\"bottom\":"<<m.bottom<<",\"dy\":"<<m.dy
                 <<",\"slope\":"<<m.slope<<",\"split\":"<<m.split<<",\"extentA\":["<<m.leftA<<","<<m.rightA
                 <<"],\"extentB\":["<<m.leftB<<","<<m.rightB<<"],\"supports\":"<<m.supports
                 <<",\"heldOutBandImprovement\":"<<m.improvement<<",\"validatedBands\":"<<m.validatedBands<<"}";
            }
            f<<"],\"sharedUpperProposal\":"<<upperProposal.diagnostics<<",\"sharedUpperValidation\":"<<upperValidation<<",\"sharedUpperRenderedPixels\":"<<upperRendered<<",\"sharedLowerValidation\":"<<lowerValidation<<",\"sharedLowerRenderedPixels\":"<<lowerRendered<<",\"lateRegionalGeometry\":"<<regionDiagnostics<<",\"regionalSelectedPixels\":"<<regionalSelected<<",\"localColourResidual\":"<<localColourDiagnostics<<",\"finalColour\":"<<photometricDiagnostics<<",\"highlightProtection\":"<<highlightDiagnostics<<",\"ceilingStructure\":"<<ceilingDiagnostics.diagnostics<<",\"ceilingRenderedPixels\":"<<ceilingDiagnostics.rendered
             <<",\"ceilingFallbackPixels\":"<<ceilingDiagnostics.fallback<<",\"subjectBlendExcludedContributions\":"<<subjectBlendExcluded
             <<",\"subjectSelection\":{\"status\":\"" <<subjectDiagnostics.status<<"\",\"geometryUntouched\":true,\"framesInferred\":"<<subjectDiagnostics.inferred
             <<",\"inferencePasses\":"<<subjectDiagnostics.passes<<",\"candidateRegions\":"<<subjectDiagnostics.regions
             <<",\"changedCells\":"<<subjectDiagnostics.changedCells<<",\"cleanRegions\":"<<subjectDiagnostics.cleanRegions
             <<",\"silhouetteKept\":"<<subjectDiagnostics.silhouetteKept<<",\"silhouetteRemoved\":"<<subjectDiagnostics.silhouetteRemoved<<",\"sceneRepairCells\":"<<subjectDiagnostics.sceneRepairCells<<",\"keptCompleteRegions\":"<<subjectDiagnostics.keptRegions<<",\"fullResolutionFallbackPixels\":"<<subjectDiagnostics.fallback<<",\"detections\":[";
            for(size_t k=0;k<subjectDiagnostics.boxes.size();++k){
                if(k)f<<",";const auto& d=subjectDiagnostics.boxes[k];
                f<<"{\"inputIndex\":"<<included[d.frame]<<",\"classId\":"<<d.kind<<",\"confidence\":"<<d.confidence
                 <<",\"box\":["<<d.box.x<<","<<d.box.y<<","<<d.box.width<<","<<d.box.height<<"],\"clipped\":"<<(d.clipped?"true":"false")
                 <<",\"cropClipped\":"<<(d.cropClipped?"true":"false")
                 <<",\"projectedCells\":"<<d.projectedCells<<",\"visibleBefore\":"<<d.visibleBefore<<",\"visibleAfter\":"<<d.visibleAfter
                 <<",\"cutBefore\":"<<(d.cutBefore?"true":"false")<<",\"cutAfter\":"<<(d.cutAfter?"true":"false")<<"}";
            }
            f<<"],\"decisions\":[";
            for(size_t k=0;k<subjectDiagnostics.decisions.size();++k){
                if(k)f<<",";const auto& d=subjectDiagnostics.decisions[k];
                f<<"{\"source\":"<<(d.source<0?-1:included[d.source])<<",\"cells\":"<<d.cells<<",\"subjects\":"<<d.subjects
                 <<",\"bounds\":["<<d.bounds.x<<","<<d.bounds.y<<","<<d.bounds.width<<","<<d.bounds.height<<"]"
                 <<",\"partial\":"<<d.partial<<",\"remaining\":"<<d.remaining<<",\"changed\":"<<d.changed
                 <<",\"borderAgreement\":"<<d.borderAgreement<<",\"method\":\""<<d.method<<"\",\"seedBox\":"<<d.seedBox
                 <<",\"resolved\":"<<d.resolved<<",\"coverageRejected\":"<<d.coverageRejected<<",\"subjectRejected\":"<<d.subjectRejected
                 <<",\"borderRejected\":"<<d.borderRejected<<",\"evidenceRejected\":"<<d.evidenceRejected<<",\"reason\":\""<<d.reason<<"\"}";
            }
            f<<"]}}";
        };
        saveProjection("oriented");
        Mat nadirDepth;
        for(size_t i=0;i<renderFrames.size();++i)if(renderFrames[i].target==0){nadirDepth=aiDepth[included[i]];break;}
        panorama_resolution::Input panorama;
        panorama.imported=importedPanorama;
        // Keep the existing small developer preview. The standard sphere and
        // Landscape both sample original JPEGs, but only Landscape crops and
        // derives its final chart scale from camera focal length.
        const bool useOriginals=horizontalPanorama||width>4096;
        if(useOriginals){
            const std::string outputName=str(env,output);
            const auto slash=outputName.find_last_of('/');
            panorama.scratchDir=horizontalPanorama?diagnosticRoot:
                (slash==std::string::npos?diagnosticRoot:outputName.substr(0,slash));
            for(size_t i=0;i<cameras.size();++i){
                panorama.jpegPaths.push_back(originalPaths.at(included[i]));
                panorama.focal.push_back(cameras[i].focal);
                const auto d=cameraDirection(cameras[i]);
                panorama.longitude.push_back(std::atan2(d[0],d[2]));
                panorama.latitude.push_back(std::asin(std::clamp(d[1],-1.,1.)));
            }
        }
        std::vector<Mat> renderDepth;for(int i:included)renderDepth.push_back(aiDepth[i]);
        auto composed=sphere_render::compose(renderFrames,width,subjectModel?str(env,subjectModel):std::string(),upperProposal,lowerProposal,reportStage,true,nadirDepth,aiCleanupRequested&&!horizontalPanorama,useOriginals?&panorama:nullptr,horizontalPanorama,Vec3f(float(chartGravity[0]),float(chartGravity[1]),float(chartGravity[2])),finalAlignmentLinks,renderDepth);
        if(horizontalPanorama)width=composed.chartWidth;
        else {
            std::ofstream resolution(diagnosticRoot+"/sphere-resolution.json");
            resolution<<"{\"outputWidth\":"<<composed.image.cols<<",\"outputHeight\":"<<composed.image.rows
                <<",\"originalJpegSampling\":"<<(useOriginals?"true":"false")<<",\"sourceDimensions\":[";
            for(size_t i=0;i<composed.nativeSourceSizes.size();++i){
                if(i)resolution<<",";
                const auto size=composed.nativeSourceSizes[i];resolution<<"["<<size.width<<","<<size.height<<"]";
            }
            resolution<<"]}";
        }
        const int nadirPixels=composed.nadirRepair.empty()?0:cv::countNonZero(composed.nadirRepair);
        const auto& nd=composed.nadir;
        std::ostringstream nadirReport;
        nadirReport<<"{\"status\":\""<<nd.status<<"\",\"method\":\"source_edge_chroma_and_relative_depth\",\"components\":"<<nd.components
                   <<",\"sourceMaskPixels\":"<<nd.sourcePixels<<",\"outputMaskPixels\":"<<nadirPixels
                   <<",\"depthReliable\":"<<(nd.depthReliable?"true":"false")<<",\"depthError\":"<<nd.depthError
                   <<",\"depthThreshold\":"<<nd.depthThreshold<<",\"geometryUntouched\":true}";
        nadirDiagnostics=nadirReport.str();
        if(!nd.mask.empty())cv::imwrite(diagnosticRoot+"/nadir-source-mask.png",nd.mask);
        if(nadirPixels>0)cv::imwrite(diagnosticRoot+"/nadir-repair-mask.png",composed.nadirRepair);

        if(horizontalPanorama){
            // Keep diagnostic outputs bounded; the final JPEG is not resized.
            Mat ownership;
            cv::resize(composed.ownership,ownership,Size(std::min(4096,composed.ownership.cols),
                std::max(1,int(double(std::min(4096,composed.ownership.cols))*composed.ownership.rows/composed.ownership.cols))),0,0,INTER_NEAREST);
            cv::imwrite(diagnosticRoot+"/actual-render-ownership.png",ownership);
        }else{
            cv::imwrite(diagnosticRoot+"/actual-render-ownership.png",composed.ownership);
            if(!composed.sceneRepair.empty())cv::imwrite(diagnosticRoot+"/scene-repair-mask.png",composed.sceneRepair);
        }
        composed.ownership.release();
        upperValidation=composed.sharedUpper.diagnostics;upperRendered=composed.sharedUpper.rendered;lowerValidation=composed.sharedLower.diagnostics;lowerRendered=composed.sharedLower.rendered;highlightDiagnostics=composed.highlightDiagnostics;photometricDiagnostics=composed.photometricDiagnostics;regionDiagnostics=composed.regionDiagnostics;localColourDiagnostics=composed.localColourDiagnostics;regionalSelected=composed.regionalSelected;
        frameCoverage=composed.supported;frameSelected=composed.selected;gains=composed.gains;fallback=composed.fallback;localDiagnostics=std::move(composed.local);subjectDiagnostics=std::move(composed.subjects);ceilingDiagnostics=std::move(composed.overhead);subjectBlendExcluded=composed.subjectBlendExcluded;
        if(!subjectDiagnostics.labels.empty()){Mat ownership;subjectDiagnostics.labels.convertTo(ownership,CV_8U,1,1);cv::imwrite(diagnosticRoot+"/subject-ownership.png",ownership);subjectDiagnostics.labels.release();}
        if(!ceilingDiagnostics.labels.empty()){Mat ownership;ceilingDiagnostics.labels.convertTo(ownership,CV_8U,1,1);cv::imwrite(diagnosticRoot+"/ceiling-ownership.png",ownership);ceilingDiagnostics.labels.release();}
        if(!ceilingDiagnostics.region.empty()){cv::imwrite(diagnosticRoot+"/ceiling-plane-mask.png",ceilingDiagnostics.region);ceilingDiagnostics.region.release();}
        if(!subjectDiagnostics.baselineLabels.empty()){Mat ownership;subjectDiagnostics.baselineLabels.convertTo(ownership,CV_8U,1,1);cv::imwrite(diagnosticRoot+"/baseline-ownership.png",ownership);subjectDiagnostics.baselineLabels.release();}
        naturalGraphCuts=composed.naturalGraphCuts;naturalSeamChanged=composed.naturalSeamChanged;
        seamMoved=composed.seamMoved;groundPathMoved=composed.groundPathMoved;groundPaths=composed.groundPaths;groundCostBefore=composed.groundCostBefore;groundCostAfter=composed.groundCostAfter;
        Mat finalMap;
        if(horizontalPanorama){
            // Place the actual cropped coverage back on the diagnostic chart,
            // including a sweep crossing the periodic longitude boundary.
            const int w=composed.chartWidth,h=composed.chartHeight;
            const auto& v=composed.viewport;
            finalMap=Mat::zeros(diagnosticWidth/2,diagnosticWidth,CV_8U);
            for(int y=0;y<finalMap.rows;++y){
                const int sy=int((y+.5)*h/finalMap.rows)-v.y;
                if(sy<0||sy>=v.height)continue;
                for(int x=0;x<finalMap.cols;++x){
                    const int sx=(int((x+.5)*w/finalMap.cols)-v.x+w)%w;
                    if(sx<v.width)finalMap.ptr<uchar>(y)[x]=composed.mask.ptr<uchar>(sy)[sx];
                }
            }
        }else cv::resize(composed.mask,finalMap,Size(diagnosticWidth,diagnosticWidth/2),0,0,INTER_NEAREST);
        prePixels=planeCoveragePixels;postPixels=finalPixels=cv::countNonZero(finalMap);
        cv::imwrite(diagnosticRoot+"/coverage-after-blend.png",finalMap);
        cv::imwrite(diagnosticRoot+"/coverage-final.png",finalMap);
        Mat empty=Mat::zeros(finalMap.size(),CV_8U);
        Mat recovered;cv::bitwise_not(after,recovered);cv::bitwise_and(recovered,finalMap,recovered);
        recoveredPixels=cv::countNonZero(recovered);
        cv::imwrite(diagnosticRoot+"/coverage-recovered.png",recovered);
        cv::imwrite(diagnosticRoot+"/coverage-direction-recovered.png",empty);
        if(!horizontalPanorama)missingPixels=int(composed.mask.total()-cv::countNonZero(composed.mask));
        saveReport(2,static_cast<int>(Stitcher::OK),composed.image.cols,composed.image.rows);
        saveProjection("composed");
        if(!horizontalPanorama)reportStage("OpenCV: encoding upright 2:1 photo sphere");
        // Keep native coverage separate from explicitly identified
        // truncated foreground. The AI may write only the supplied masks.
        const bool sceneRepair=!composed.sceneRepair.empty()&&cv::countNonZero(composed.sceneRepair)>0;
        if(!horizontalPanorama && aiCleanupRequested && (sceneRepair||nadirPixels>0||cv::countNonZero(composed.mask)<composed.mask.total())){
            try{
                cv::imwrite(diagnosticRoot+"/ai-coverage-full.png",composed.mask);
                if(partialAssembly||captureGraph.accepted){
                    Mat safe=sphere_partial::smallHoleMask(composed.mask);
                    cv::imwrite(diagnosticRoot+"/ai-recovery-mask.png",safe);
                }
                if(sceneRepair)cv::imwrite(diagnosticRoot+"/ai-scene-repair-full.png",composed.sceneRepair);
                cv::imwrite(diagnosticRoot+"/ai-baseline.png",composed.image,{cv::IMWRITE_PNG_COMPRESSION,1});
            }catch(const std::exception&){ /* optional AI must not block the original JPEG */ }
        }
        Mat canvas=composed.image;
        std::unique_ptr<panorama_resolution::MappedMat> upright;
        if(horizontalPanorama){
            reportStage("OpenCV: checking original-resolution panorama coverage");
            const auto& v=composed.viewport;
            const int w=composed.chartWidth,h=composed.chartHeight;
            panorama_crop::Crop crop{0,0,v.width,v.height};
            if(importedPanorama||cv::countNonZero(composed.mask)!=composed.mask.total()){
                // The coarse crop was measured at registration scale. Trim
                // any subpixel border gaps against the actual full-res mask.
                std::vector<int> centers,centerRows;
                for(double longitude:panorama.longitude){
                    const int x=(panorama_resolution::column(longitude,w)-v.x+w)%w;
                    if(x>=v.width)throw std::runtime_error("Full-resolution panorama lost a captured centre");
                    centers.push_back(x);
                }
                if(importedPanorama)for(double latitude:panorama.latitude){
                    const int y=panorama_resolution::row(latitude,h)-v.y;
                    if(y<0||y>=v.height)throw std::runtime_error("Full-resolution panorama lost a selected photo centre");
                    centerRows.push_back(y);
                }
                // Imported sets need not include the working horizon.
                const int horizon=importedPanorama?centerRows.front():h/2-v.y;
                crop=panorama_crop::find(v.width,v.height,horizon,centers,
                    [&](int x,int y){return composed.mask.ptr<uchar>(y)[x]!=0;},false,centerRows,!importedPanorama);
            }
            if(crop.height<2||crop.width<2||(!importedPanorama&&(crop.height<std::max(1,h/10)||crop.width<=crop.height)))
                throw std::runtime_error(importedPanorama?"No fully covered panorama includes every selected photo. Choose photos with more overlap.":"No fully covered original-resolution panorama across every captured frame. Keep the phone aligned and recapture.");
            const Rect roi(crop.x,crop.y,crop.width,crop.height);
            if(cv::countNonZero(composed.mask(roi))!=crop.area())
                throw std::runtime_error("Panorama crop contains uncovered pixels");
            canvas=composed.image(roi);
            if(verticalPanorama){
                // Exact pixel permutation (no resampling, no extra JPEG encode).
                // File-backed output avoids a second large heap allocation.
                reportStage("OpenCV: rotating the vertical panorama upright");
                upright=std::make_unique<panorama_resolution::MappedMat>(diagnosticRoot,canvas.cols,canvas.rows,canvas.type());
                cv::rotate(canvas,upright->mat,cv::ROTATE_90_COUNTERCLOCKWISE);
                canvas=upright->mat;
            }
            std::ofstream cropReport(diagnosticRoot+"/panorama-crop.json");
            cropReport<<"{\"x\":"<<(v.x+crop.x)%w<<",\"y\":"<<v.y+crop.y<<",\"width\":"<<crop.width<<",\"height\":"<<crop.height
                <<",\"outputWidth\":"<<canvas.cols<<",\"outputHeight\":"<<canvas.rows<<",\"vertical\":"<<(verticalPanorama?"true":"false")<<",\"imported\":"<<(importedPanorama?"true":"false")
                <<",\"chartWidth\":"<<w<<",\"chartHeight\":"<<h<<",\"coveredPixels\":"<<crop.area()
                <<",\"fullResolutionSourceSampling\":true,\"resampledFromPreview\":false,\"renderFocalPx\":"<<w/(2*CV_PI)<<",\"sourceDimensions\":[";
            for(size_t i=0;i<composed.nativeSourceSizes.size();++i){
                if(i)cropReport<<",";
                const auto size=composed.nativeSourceSizes[i];cropReport<<"["<<size.width<<","<<size.height<<"]";
            }
            cropReport<<"]}";
            saveReport(2,static_cast<int>(Stitcher::OK),canvas.cols,canvas.rows);
            reportStage("OpenCV: encoding original-resolution panorama");
        }
        std::vector<uchar> bytes;
        if(!imencode(".jpg",canvas,bytes,{IMWRITE_JPEG_QUALITY,95}))throw std::runtime_error("JPEG encode failed");
        std::ofstream stream(str(env,output),std::ios::binary);
        stream.write(reinterpret_cast<const char*>(bytes.data()),bytes.size());
        if(!stream)throw std::runtime_error("JPEG write failed");
        reportStage("OpenCV: finished");
    }catch(const std::exception& e){
        if(env->ExceptionCheck())return;
        jclass c=env->FindClass("java/lang/IllegalStateException");
        env->ThrowNew(c,e.what());
    }
}

extern "C" JNIEXPORT void JNICALL Java_ca_pwalker_ultratone_SphereNative_recoverSphere(
        JNIEnv* env,jobject,jobjectArray paths,jint width,jstring output,jstring diagnosticDir,
        jfloatArray poses,jboolean ai,jobject reporter){
    try{
        std::vector<std::string> files;
        for(int i=0;i<env->GetArrayLength(paths);++i){
            auto p=(jstring)env->GetObjectArrayElement(paths,i);files.push_back(str(env,p));env->DeleteLocalRef(p);
        }
        std::vector<float> data(env->GetArrayLength(poses));
        if(!data.empty())env->GetFloatArrayRegion(poses,0,data.size(),data.data());
        jclass cls=env->GetObjectClass(reporter);jmethodID update=env->GetMethodID(cls,"update","(Ljava/lang/String;)V");env->DeleteLocalRef(cls);
        if(env->ExceptionCheck()||!update)return;
        StageReporter stage=[&](const std::string& msg){
            auto text=env->NewStringUTF(msg.c_str());
            if(!text)throw std::runtime_error("Recovery progress allocation failed");
            env->CallVoidMethod(reporter,update,text);env->DeleteLocalRef(text);
            if(env->ExceptionCheck())throw std::runtime_error("Recovery progress callback failed");
        };
        sphere_partial::recover(files,width,str(env,output),str(env,diagnosticDir),data,ai,stage);
    }catch(const std::exception& e){
        if(!env->ExceptionCheck())env->ThrowNew(env->FindClass("java/lang/IllegalStateException"),e.what());
    }
}

extern "C" JNIEXPORT void JNICALL Java_ca_pwalker_ultratone_SphereNative_repairSphere(
        JNIEnv* env,jobject,jstring base,jobjectArray paths,jintArray geometry,jfloatArray marks,
        jstring output,jstring root,jboolean ai,jobject reporter){
    try{
        std::vector<std::string> files;
        for(int i=0;i<env->GetArrayLength(paths);++i){
            auto p=(jstring)env->GetObjectArrayElement(paths,i);files.push_back(str(env,p));env->DeleteLocalRef(p);
        }
        std::vector<int> g(env->GetArrayLength(geometry));env->GetIntArrayRegion(geometry,0,g.size(),g.data());
        std::vector<float> points(env->GetArrayLength(marks));if(!points.empty())env->GetFloatArrayRegion(marks,0,points.size(),points.data());
        jclass cls=env->GetObjectClass(reporter);jmethodID update=env->GetMethodID(cls,"update","(Ljava/lang/String;)V");env->DeleteLocalRef(cls);
        if(env->ExceptionCheck()||!update)return;
        StageReporter stage=[&](const std::string& msg){
            auto text=env->NewStringUTF(msg.c_str());if(!text)throw std::runtime_error("Repair progress allocation failed");
            env->CallVoidMethod(reporter,update,text);env->DeleteLocalRef(text);
            if(env->ExceptionCheck())throw std::runtime_error("Repair progress callback failed");
        };
        sphere_repair::repair(str(env,base),files,g,points,str(env,output),str(env,root),ai,stage);
    }catch(const std::exception& e){
        if(!env->ExceptionCheck())env->ThrowNew(env->FindClass("java/lang/IllegalStateException"),e.what());
    }
}
