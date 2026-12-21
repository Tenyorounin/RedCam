#include <jni.h>
#include <opencv2/opencv.hpp>
#include <opencv2/stitching/detail/exposure_compensate.hpp>
#include <opencv2/stitching/detail/seam_finders.hpp>
#include <opencv2/stitching/detail/blenders.hpp>
#include <stdexcept>
#include <fstream>
using namespace cv;
using namespace cv::detail;
static std::string str(JNIEnv* e,jstring s){const char* p=e->GetStringUTFChars(s,nullptr);std::string v(p);e->ReleaseStringUTFChars(s,p);return v;}
extern "C" JNIEXPORT void JNICALL Java_ca_pwalker_ultratone_SphereNative_blend(JNIEnv* env,jobject,jstring dir,jint count,jint width,jint height,jstring output,jboolean exposure,jboolean seams){
try{
 const auto root=str(env,dir);
 auto load=[&](int i){Mat m=imread(root+"/warp-"+std::to_string(i)+".png",IMREAD_UNCHANGED);if(m.empty()||m.channels()!=4)throw std::runtime_error("Invalid warped image");return m;};
 std::vector<Point> corners(count,Point(0,0));
 std::vector<UMat> images(count),masks(count);
 const Size low(width/4,height/4);
 for(int i=0;i<count;i++){
   Mat rgba=load(i),small,bgr,alpha;resize(rgba,small,low,0,0,INTER_NEAREST);cvtColor(small,bgr,COLOR_BGRA2BGR);extractChannel(small,alpha,3);threshold(alpha,alpha,0,255,THRESH_BINARY);bgr.copyTo(images[i]);alpha.copyTo(masks[i]);
 }
 Ptr<ExposureCompensator> comp=exposure?ExposureCompensator::createDefault(ExposureCompensator::GAIN_BLOCKS):ExposureCompensator::createDefault(ExposureCompensator::NO);
 comp->feed(corners,images,masks);
 std::vector<UMat> floats(count);
 for(int i=0;i<count;i++){comp->apply(i,corners[i],images[i],masks[i]);images[i].convertTo(floats[i],CV_32F);}
 if(seams){GraphCutSeamFinder finder(GraphCutSeamFinderBase::COST_COLOR_GRAD);finder.find(floats,corners,masks);}
 floats.clear();images.clear();
 MultiBandBlender blender(false,5);blender.prepare(Rect(0,0,width,height));
 for(int i=0;i<count;i++){
   Mat rgba=load(i),bgr,alpha,mask,expanded,shortImage;
   cvtColor(rgba,bgr,COLOR_BGRA2BGR);extractChannel(rgba,alpha,3);threshold(alpha,alpha,0,255,THRESH_BINARY);
   comp->apply(i,Point(0,0),bgr,alpha);
   dilate(masks[i].getMat(ACCESS_READ),expanded,Mat(),Point(-1,-1),2);
   resize(expanded,mask,Size(width,height),0,0,INTER_LINEAR);bitwise_and(mask,alpha,mask);
   bgr.convertTo(shortImage,CV_16S);blender.feed(shortImage,mask,Point(0,0));
 }
 Mat result,mask,finalImage;blender.blend(result,mask);result.convertTo(finalImage,CV_8U);
 std::vector<uchar> bytes; if(!imencode(".jpg",finalImage,bytes,{IMWRITE_JPEG_QUALITY,95}))throw std::runtime_error("JPEG encode failed"); std::ofstream stream(str(env,output),std::ios::binary);stream.write(reinterpret_cast<const char*>(bytes.data()),bytes.size());if(!stream)throw std::runtime_error("JPEG write failed");
}catch(const std::exception& e){jclass c=env->FindClass("java/lang/IllegalStateException");env->ThrowNew(c,e.what());}
}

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

// Use the same OpenCV SIFT descriptors; only increase detector sensitivity on
// low-feature images. No pose input, image correction or invented features.
class AdaptiveSift : public cv::Feature2D {
    StageReporter report_;
    std::vector<cv::Ptr<cv::SIFT>> detectors_;
    std::vector<double> thresholds_{0.04,0.01,0.003,0.0005};
    std::vector<uchar> boosted_;
    cv::Ptr<cv::SIFT> denseDetector_;
public:
    std::vector<int> initialCounts,baselineCounts,denseCounts;
    std::vector<double> selectedThresholds;
    std::vector<int> selectedCaps;
    explicit AdaptiveSift(const StageReporter& report,const std::vector<uchar>& boosted):report_(report),boosted_(boosted){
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
            if(keypoints.empty())descriptors.release();
            else detectors_[0]->compute(image,keypoints,descriptors);
        }
    }
};
class IncompleteComponent : public std::runtime_error {
public:
    std::vector<int> included;
    explicit IncompleteComponent(std::vector<int> component)
        :std::runtime_error("OpenCV matching graph does not connect every image"),included(std::move(component)){}
};

struct VerifiedMatchCache {
    std::vector<cv::detail::ImageFeatures> baseline;
    std::vector<cv::detail::MatchesInfo> pairs;
    bool ready=false;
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
    std::mutex failuresMutex_;
    std::vector<std::pair<int,int>> rejectedKnnPairs_;
    struct PairLog {
        int i=0,j=0,matches=0,inliers=0;
        double confidence=0,ratio=0,coverageA=0,coverageB=0,medianError=-1;
        bool homography=false,accepted=false;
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
         <<",\"medianSymmetricError\":"<<p.medianError<<"}";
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
            const int begin=dense && total>baseline?baseline:0;
            const int end=dense && total>baseline?total:baseline;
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
public:
    ReportingMatcher(const StageReporter& report,const std::string& featureReport,
                     const cv::Ptr<AdaptiveSift>& detector,float matchConfidence,float normalConfidence,
                     float componentConfidence,const cv::Mat& expectedOverlap,bool recover,VerifiedMatchCache* cache)
        :BestOf2NearestMatcher(false,matchConfidence),report_(report),featureReport_(featureReport),
         detector_(detector),normalConfidence_(normalConfidence),componentConfidence_(componentConfidence),
         expectedOverlap_(expectedOverlap),recover_(recover),cache_(cache){}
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
                 <<",\"denseContrastThreshold\":"<<(feature.keypoints.size()>baseline[i].keypoints.size()?0.01:0.0)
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
        saveFeatures(true);
        if(connected.size()!=features.size())throw IncompleteComponent(connected);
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

class ReportingBundleAdjuster : public cv::detail::BundleAdjusterRay {
    StageReporter report_;
public:
    ReportingBundleAdjuster(const StageReporter& report,int maxIterations):report_(report){
        if(maxIterations>0) setTermCriteria(cv::TermCriteria(cv::TermCriteria::COUNT|cv::TermCriteria::EPS,maxIterations,1e-6));
    }
protected:
    bool estimate(const std::vector<cv::detail::ImageFeatures>& features,
                  const std::vector<cv::detail::MatchesInfo>& pairs,
                  std::vector<cv::detail::CameraParams>& cameras) override {
        report_("OpenCV: optimizing camera alignment ("+std::to_string(cameras.size())+" cameras)");
        const bool ok=cv::detail::BundleAdjusterBase::estimate(features,pairs,cameras);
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
    if(targets.size()!=28||cameras.size()!=28||included.size()!=28)return Q;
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

// Keep OpenCV's spherical projector, but correct its bounds for real pole
// visibility and add periodic padding wherever a frame reaches the longitude cut.
// This changes neither image feature matches nor relative camera orientations.
class PoleSafeWarper : public cv::detail::SphericalWarper {
public:
    explicit PoleSafeWarper(float scale):cv::detail::SphericalWarper(scale){}
protected:
    void detectResultRoi(cv::Size size,cv::Point& tl,cv::Point& br) override {
        detectResultRoiByBorder(size,tl,br);
        const float half=static_cast<float>(CV_PI)*projector_.scale;
        const int edge=static_cast<int>(std::ceil(half));
        const int pad=std::max(4,static_cast<int>(std::ceil(projector_.scale*0.10f)));
        // A pole is inside only if its camera-space depth is positive and its
        // backward-projected pixel is inside the actual source image.
        auto containsPole=[&](float direction){
            const float depth=direction*projector_.k_rinv[7];
            if(depth<=1e-6f)return false;
            const float x=direction*projector_.k_rinv[1]/depth;
            const float y=direction*projector_.k_rinv[4]/depth;
            return x>=0 && x<=size.width-1 && y>=0 && y<=size.height-1;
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
public:
    cv::Ptr<cv::detail::RotationWarper> create(float scale) const override {
        return cv::makePtr<PoleSafeWarper>(scale);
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

extern "C" JNIEXPORT void JNICALL Java_ca_pwalker_ultratone_SphereNative_stitchPanorama(
        JNIEnv* env,jobject,jobjectArray paths,jint width,jstring output,jstring reportPath,jbyteArray matchingMask,jbyteArray expectedMask,jintArray targetLabels,jboolean groupedRequested,jint maxIterations,jobject stageReporter) {
    try {
        const int n=env->GetArrayLength(paths);
        if(n<2 || width<2 || width%2) throw std::runtime_error("Invalid panorama inputs");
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
        for(int i=0;i<n;++i) {
            reportStage("OpenCV: loading "+std::to_string(i+1)+"/"+std::to_string(n)+" frames");
            auto path=(jstring)env->GetObjectArrayElement(paths,i);
            auto name=str(env,path);
            env->DeleteLocalRef(path);
            Mat image=imread(name,IMREAD_COLOR | IMREAD_REDUCED_COLOR_2);
            if(image.empty()) throw std::runtime_error("Cannot decode frame "+std::to_string(i));
            // Bound memory, without projecting, correcting or supplying capture pose.
            double scale=std::min(1.0,1200.0/std::max(image.cols,image.rows));
            if(scale<1.0)resize(image,image,Size(),scale,scale,INTER_AREA);
            images.push_back(image);
        }
        // Use the selected matching mode first. Retry only if OpenCV cannot
        // connect every frame, using unrestricted candidates and slightly
        // more permissive native matching parameters.
        UMat candidateMask;
        if(matchingMask!=nullptr && env->GetArrayLength(matchingMask)>0) {
            if(env->GetArrayLength(matchingMask)!=n*n)throw std::runtime_error("Invalid matching mask size");
            Mat mask(n,n,CV_8U);
            env->GetByteArrayRegion(matchingMask,0,n*n,reinterpret_cast<jbyte*>(mask.ptr<uchar>()));
            if(env->ExceptionCheck())return;
            mask.copyTo(candidateMask);
        }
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
        const std::vector<int> groupIds=groupedRequested?targetIds:std::vector<int>();
        Ptr<Stitcher> stitcher;
        Stitcher::Status status=Stitcher::ERR_NEED_MORE_IMGS;
        std::vector<int> included;
        int attemptCount=0;
        bool retryUsed=false;
        bool groupedUsed=false,groupedFallback=false,groupedEverUsed=false,groupedEverFallback=false;
        int groupedCompleted=0,groupedBestCompleted=0;
        VerifiedMatchCache verifiedCache;
        float matchConfidence=0.3f,normalConfidence=1.0f,componentConfidence=0.4f;
        const auto estimateStart=std::chrono::steady_clock::now();
        int64_t estimateMs=0;
        auto saveReport=[&](int stage,int code,int panoWidth,int panoHeight){
            std::ofstream f(report);
            f<<"{\"opencvVersion\":\""<<CV_VERSION<<"\",\"stage\":"<<stage
             <<",\"statusCode\":"<<code<<",\"included\":[";
            for(size_t i=0;i<included.size();++i){if(i)f<<",";f<<included[i];}
            f<<"],\"nativeWidth\":"<<panoWidth<<",\"nativeHeight\":"<<panoHeight
             <<",\"estimateTransformMs\":"<<estimateMs<<",\"attemptCount\":"<<attemptCount
             <<",\"retryUsed\":"<<(retryUsed?"true":"false")
             <<",\"finalMatchingMaskApplied\":"<<((!retryUsed&&!candidateMask.empty())?"true":"false")
             <<",\"matchConfidence\":"<<matchConfidence
             <<",\"normalConfidence\":"<<normalConfidence
             <<",\"componentConfidence\":"<<componentConfidence
             <<",\"groupedRequested\":"<<(!groupIds.empty()?"true":"false")
             <<",\"groupedApplied\":"<<(groupedUsed?"true":"false")
             <<",\"groupedEverApplied\":"<<(groupedEverUsed?"true":"false")
             <<",\"groupedFallback\":"<<((groupedFallback||groupedEverFallback)?"true":"false")
             <<",\"groupedSectionsCompleted\":"<<groupedCompleted
             <<",\"groupedBestSectionsCompleted\":"<<groupedBestCompleted<<"}";
        };
        for(int attempt=0;attempt<2;++attempt){
            ++attemptCount;
            retryUsed=attempt>0;
            // The baseline settings never change on recovery.
            matchConfidence=0.3f;
            normalConfidence=1.0f;
            componentConfidence=0.4f;
            std::vector<uchar> boosted(n,0);
            if(retryUsed){
                std::rename(featurePath.c_str(),(report.substr(0,report.find_last_of('/'))+"/opencv-features-attempt1.json").c_str());
                if(included.size()<static_cast<size_t>(n)){
                    for(int i=0;i<n;++i)if(std::find(included.begin(),included.end(),i)==included.end()){
                        boosted[i]=1;
                        if(!expectedOverlap.empty())for(int j=0;j<n;++j)
                            if(expectedOverlap.at<uchar>(i,j)!=0)boosted[j]=1;
                    }
                    reportStage("OpenCV: increasing feature density for disconnected images and their expected neighbors");
                }else reportStage("OpenCV: retrying camera initialization with verified matches");
            }
            stitcher=Stitcher::create(Stitcher::PANORAMA);
            auto detector=makePtr<AdaptiveSift>(reportStage,boosted);
            stitcher->setFeaturesFinder(detector);
            stitcher->setPanoConfidenceThresh(componentConfidence);
            stitcher->setFeaturesMatcher(makePtr<ReportingMatcher>(reportStage,featurePath,detector,matchConfidence,normalConfidence,componentConfidence,expectedOverlap,retryUsed,&verifiedCache));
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
            stitcher->setBundleAdjuster(makePtr<ReportingBundleAdjuster>(reportStage,maxIterations));
            stitcher->setRegistrationResol(-1);
            stitcher->setCompositingResol(-1);
            stitcher->setWarper(makePtr<cv::SphericalWarper>());
            if(!retryUsed && !candidateMask.empty())stitcher->setMatchingMask(candidateMask);
            reportStage("OpenCV: detecting image features (attempt "+std::to_string(attemptCount)+")");
            included.clear();
            try{
                status=stitcher->estimateTransform(images);
                included=stitcher->component();
            }catch(const IncompleteComponent& e){
                included=e.included;
                status=Stitcher::ERR_NEED_MORE_IMGS;
            }
            groupedEverUsed=groupedEverUsed||groupedUsed;
            groupedEverFallback=groupedEverFallback||groupedFallback;
            groupedBestCompleted=std::max(groupedBestCompleted,groupedCompleted);
            estimateMs=std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now()-estimateStart).count();
            saveReport(1,static_cast<int>(status),0,0);
            if(status==Stitcher::OK && included.size()==static_cast<size_t>(n))break;
        }
        if(included.size()!=static_cast<size_t>(n)){
            std::string missing;
            for(int i=0;i<n;++i)if(std::find(included.begin(),included.end(),i)==included.end()){
                if(!missing.empty())missing+=", ";
                missing+=std::to_string(i+1);
            }
            throw std::runtime_error("OpenCV could not connect all "+std::to_string(n)+" images. Disconnected input positions: "+missing+"; no partial sphere saved");
        }
        if(status!=Stitcher::OK)throw std::runtime_error("OpenCV camera solve status "+std::to_string(status)+"; no partial sphere saved");
        verifiedCache.baseline.clear();verifiedCache.pairs.clear();
        reportStage("OpenCV: orienting solved sphere and calculating spherical layout");
        auto cameras=stitcher->cameras();
        if(cameras.size()!=included.size())throw std::runtime_error("OpenCV camera/component mismatch");
        std::vector<cv::Vec3d> originalDirections;
        for(const auto& c:cameras)originalDirections.push_back(cameraDirection(c));
        cv::Vec3d down;bool oriented=false;
        orientSphere(cameras,included,targetIds,down,oriented);
        // setTransform reuses the solved intrinsics and rotations without
        // running feature matching or bundle adjustment again.
        if(stitcher->setTransform(images,cameras,included)!=Stitcher::OK)
            throw std::runtime_error("OpenCV could not restore oriented cameras");
        stitcher->setWarper(makePtr<PoleSafeWarperCreator>());
        auto diagnosticSeams=makePtr<DiagnosticSeamFinder>(stitcher->seamFinder());
        stitcher->setSeamFinder(diagnosticSeams);
        std::vector<double> focals;
        for(const auto& camera:cameras)focals.push_back(camera.focal);
        std::sort(focals.begin(),focals.end());
        size_t mid=focals.size()/2;
        const float focal=static_cast<float>(focals.size()%2?focals[mid]:(focals[mid-1]+focals[mid])*0.5);
        if(!std::isfinite(focal)||focal<=0||focal>10000)throw std::runtime_error("Invalid solved spherical scale");
        PoleSafeWarper warper(focal);
        std::vector<Point> corners;
        std::vector<Size> sizes;
        std::vector<Mat> intrinsics;
        for(size_t i=0;i<cameras.size();++i){
            Mat K;cameras[i].K().convertTo(K,CV_32F);
            intrinsics.push_back(K);
            auto r=warper.warpRoi(images.at(included[i]).size(),K,cameras[i].R);
            corners.push_back(r.tl());sizes.push_back(r.size());
        }
        const Rect roi=resultRoi(corners,sizes);
        if(roi.width<=0||roi.height<=0||static_cast<int64_t>(roi.width)*roi.height>32000000)
            throw std::runtime_error("OpenCV estimated an excessive panorama extent");
        const auto diagnosticRoot=report.substr(0,report.find_last_of('/'));
        auto angle=[](double radians){return radians*180.0/CV_PI;};
        auto pitch=[&](const cv::Vec3d& d){return angle(std::asin(std::max(-1.0,std::min(1.0,-d[1]))));};
        auto yaw=[&](const cv::Vec3d& d){return angle(std::atan2(d[0],d[2]));};
        std::vector<int> frameCoverage(cameras.size(),0);
        int prePixels=-1,postPixels=-1,finalPixels=-1,recoveredPixels=-1;
        constexpr int diagnosticWidth=1024;
        auto saveProjection=[&](const std::string& stage){
            std::ofstream f(diagnosticRoot+"/opencv-projection.json");
            f<<"{\"stage\":\""<<stage<<"\",\"orientationApplied\":"<<(oriented?"true":"false")
             <<",\"orientationMethod\":\"middle-ring plane with upper/lower sign\",\"relativeCameraGeometryChanged\":false"
             <<",\"estimatedOriginalDown\":["<<down[0]<<","<<down[1]<<","<<down[2]<<"]"
             <<",\"nativeFocal\":"<<focal<<",\"nativeRoi\":["<<roi.x<<","<<roi.y<<","<<roi.width<<","<<roi.height<<"]"
             <<",\"periodicPadding\":true,\"coverageMapWidth\":"<<diagnosticWidth<<",\"coverageMapHeight\":"<<diagnosticWidth/2
             <<",\"preBlendCoveredPixels\":"<<prePixels<<",\"postBlendCoveredPixels\":"<<postPixels
             <<",\"finalCoveredPixels\":"<<finalPixels<<",\"recoveredCoveredPixels\":"<<recoveredPixels
             <<",\"frames\":[";
            for(size_t i=0;i<cameras.size();++i){
                if(i)f<<",";
                const auto d=cameraDirection(cameras[i]);
                const auto sz=images.at(included[i]).size();
                const bool north=inImage(warper.warpPointBackward(Point2f(0,0),intrinsics[i],cameras[i].R),sz);
                const bool south=inImage(warper.warpPointBackward(Point2f(0,static_cast<float>(CV_PI)*focal),intrinsics[i],cameras[i].R),sz);
                f<<"{\"inputIndex\":"<<included[i]<<",\"targetId\":"<<(targetIds.empty()?-1:targetIds.at(included[i]))
                 <<",\"originalYawDeg\":"<<yaw(originalDirections[i])<<",\"originalPitchDeg\":"<<pitch(originalDirections[i])
                 <<",\"yawDeg\":"<<yaw(d)<<",\"pitchDeg\":"<<pitch(d)<<",\"focal\":"<<cameras[i].focal
                 <<",\"containsSkyPole\":"<<(north?"true":"false")<<",\"containsFloorPole\":"<<(south?"true":"false")
                 <<",\"rawNativeCoveragePixels\":"<<frameCoverage[i]
                 <<",\"seamInputPixels\":"<<(i<diagnosticSeams->before.size()?diagnosticSeams->before[i]:-1)
                 <<",\"seamSelectedPixels\":"<<(i<diagnosticSeams->after.size()?diagnosticSeams->after[i]:-1)
                 <<",\"warpedRoi\":["<<corners[i].x<<","<<corners[i].y<<","<<sizes[i].width<<","<<sizes[i].height<<"]}";
            }
            f<<"]}";
        };
        saveProjection("oriented");
        Mat pano;
        reportStage("OpenCV: warping, finding seams and blending");
        const auto composed=stitcher->composePanorama(pano);
        saveReport(2,static_cast<int>(composed),pano.cols,pano.rows);
        if(composed!=Stitcher::OK||pano.empty())throw std::runtime_error("OpenCV compose status "+std::to_string(composed));
        if(pano.size()!=roi.size())throw std::runtime_error("OpenCV spherical ROI mismatch");
        Mat post=stitcher->resultMask().getMat(ACCESS_READ).clone();
        cv::threshold(post,post,0,255,THRESH_BINARY);
        if(post.size()!=pano.size()||post.type()!=CV_8U)throw std::runtime_error("OpenCV blend mask mismatch");
        Mat raw=Mat::zeros(pano.size(),CV_8U),finalMask=post.clone(),bestDistance;
        Mat missing;cv::bitwise_not(post,missing);
        const Rect canonical(-static_cast<int>(std::floor(CV_PI*focal)),0,
                             2*static_cast<int>(std::floor(CV_PI*focal))+1,static_cast<int>(std::ceil(CV_PI*focal))+1);
        reportStage("OpenCV: checking source coverage and recovering pixels lost in blending");
        auto exposure=stitcher->exposureCompensator();
        for(size_t i=0;i<cameras.size();++i){
            const Mat& image=images.at(included[i]);
            Mat sourceMask(image.size(),CV_8U,Scalar(255)),warpedMask;
            const Point corner=warper.warp(sourceMask,intrinsics[i],cameras[i].R,INTER_NEAREST,BORDER_CONSTANT,warpedMask);
            const Rect frameRect(corner,warpedMask.size());
            const Rect shared=frameRect & roi;
            if(shared.empty())continue;
            const Rect local(shared.tl()-frameRect.tl(),shared.size());
            const Rect dest(shared.tl()-roi.tl(),shared.size());
            const Rect central=frameRect & canonical;
            if(!central.empty())frameCoverage[i]=cv::countNonZero(warpedMask(Rect(central.tl()-frameRect.tl(),central.size())));
            cv::bitwise_or(raw(dest),warpedMask(local),raw(dest));
            Mat repair;cv::bitwise_and(missing(dest),warpedMask(local),repair);
            if(cv::countNonZero(repair)==0)continue;
            // Recover only pixels with genuine source support. Select the
            // source farthest from its edge; never invent missing pole content.
            if(bestDistance.empty())bestDistance=Mat::zeros(pano.size(),CV_32F);
            Mat imageWarped,distance,better;
            warper.warp(image,intrinsics[i],cameras[i].R,INTER_LINEAR,BORDER_REFLECT,imageWarped);
            exposure->apply(static_cast<int>(i),corner,imageWarped,warpedMask);
            cv::distanceTransform(warpedMask,distance,DIST_L2,3);
            cv::compare(distance(local),bestDistance(dest),better,CMP_GT);
            cv::bitwise_and(better,repair,better);
            imageWarped(local).copyTo(pano(dest),better);
            distance(local).copyTo(bestDistance(dest),better);
            finalMask(dest).setTo(Scalar(255),better);
        }
        bestDistance.release();missing.release();
        Mat beforeMap=fullSphereCanvas(raw,roi,focal,diagnosticWidth,INTER_NEAREST);
        Mat afterMap=fullSphereCanvas(post,roi,focal,diagnosticWidth,INTER_NEAREST);
        Mat finalMap=fullSphereCanvas(finalMask,roi,focal,diagnosticWidth,INTER_NEAREST);
        Mat recoveredMap;cv::bitwise_not(afterMap,recoveredMap);cv::bitwise_and(finalMap,recoveredMap,recoveredMap);
        prePixels=cv::countNonZero(beforeMap);postPixels=cv::countNonZero(afterMap);
        finalPixels=cv::countNonZero(finalMap);recoveredPixels=cv::countNonZero(recoveredMap);
        cv::imwrite(diagnosticRoot+"/coverage-before-blend.png",beforeMap);
        cv::imwrite(diagnosticRoot+"/coverage-after-blend.png",afterMap);
        cv::imwrite(diagnosticRoot+"/coverage-final.png",finalMap);
        cv::imwrite(diagnosticRoot+"/coverage-recovered.png",recoveredMap);
        saveProjection("composed");
        reportStage("OpenCV: writing upright 2:1 photo sphere");
        Mat canvas=fullSphereCanvas(pano,roi,focal,width,INTER_LINEAR);
        Mat canvasMask=fullSphereCanvas(finalMask,roi,focal,width,INTER_NEAREST);
        // Do not bleed into genuinely uncovered areas during final interpolation.
        canvas.setTo(Scalar::all(0),canvasMask==0);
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
