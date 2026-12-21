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
public:
    std::vector<int> initialCounts;
    std::vector<double> selectedThresholds;
    explicit AdaptiveSift(const StageReporter& report):report_(report){
        for(double threshold:thresholds_)
            detectors_.push_back(cv::SIFT::create(2000,3,threshold,10.0,1.6));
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
            initialCounts.push_back(initial);
            selectedThresholds.push_back(thresholds_[chosen]);
            if(chosen>0)report_("OpenCV: recovering features in image "+std::to_string(initialCounts.size())+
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

class ReportingMatcher : public cv::detail::BestOf2NearestMatcher {
    StageReporter report_;
    std::string featureReport_;
    cv::Ptr<AdaptiveSift> detector_;
    float componentConfidence_;
    std::mutex failuresMutex_;
    std::vector<std::pair<int,int>> rejectedKnnPairs_;
public:
    ReportingMatcher(const StageReporter& report,const std::string& featureReport,
                     const cv::Ptr<AdaptiveSift>& detector,float matchConfidence,float componentConfidence)
        :BestOf2NearestMatcher(false,matchConfidence),report_(report),featureReport_(featureReport),
         detector_(detector),componentConfidence_(componentConfidence){}
protected:
    // OpenCV requests two nearest neighbours in both directions.
    void match(const cv::detail::ImageFeatures& a,const cv::detail::ImageFeatures& b,
               cv::detail::MatchesInfo& info) override {
        if(a.descriptors.rows<2 || b.descriptors.rows<2)return;
        try{
            cv::detail::BestOf2NearestMatcher::match(a,b,info);
        }catch(const cv::Exception& e){
            // Only handle this specific FLANN assertion; other errors must surface.
            if(e.code!=cv::Error::StsAssert || std::string(e.what()).find("knn <= index_->size()")==std::string::npos)throw;
            info=cv::detail::MatchesInfo();
            std::lock_guard<std::mutex> lock(failuresMutex_);
            rejectedKnnPairs_.emplace_back(a.img_idx,b.img_idx);
        }
    }
    void match(const std::vector<cv::detail::ImageFeatures>& features,
               std::vector<cv::detail::MatchesInfo>& pairs,
               const cv::UMat& mask) override {
        const int count=static_cast<int>(features.size());
        Mat safe;
        if(mask.empty())safe=Mat::ones(count,count,CV_8U);
        else safe=mask.getMat(ACCESS_READ).clone();
        int requested=0,eligible=0,weak=0;
        std::vector<int> insufficient;
        std::vector<int> connected;
        for(int i=0;i<count;++i)for(int j=i+1;j<count;++j)
            if(safe.at<uchar>(i,j)!=0)++requested;
        for(int i=0;i<count;++i){
            if(features[i].descriptors.rows<2 || features[i].keypoints.size()<2){
                safe.row(i).setTo(Scalar::all(0));
                safe.col(i).setTo(Scalar::all(0));
                ++weak;
                insufficient.push_back(i);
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
             <<",\"matchingCompleted\":"<<(finished?"true":"false")
             <<",\"frames\":[";
            for(int i=0;i<count;++i){
                if(i)f<<",";
                const auto& feature=features[i];
                f<<"{\"index\":"<<i<<",\"keypoints\":"<<feature.keypoints.size()
                 <<",\"descriptors\":"<<feature.descriptors.rows
                 <<",\"initialKeypoints\":"<<(i<static_cast<int>(detector_->initialCounts.size())?detector_->initialCounts[i]:-1)
                 <<",\"siftContrastThreshold\":"<<(i<static_cast<int>(detector_->selectedThresholds.size())?detector_->selectedThresholds[i]:-1)
                 <<",\"insufficientFeatures\":"
                 <<((feature.descriptors.rows<2 || feature.keypoints.size()<2)?"true":"false")<<"}";
            }
            f<<"],\"connectedBeforeOptimization\":[";
            for(size_t i=0;i<connected.size();++i){if(i)f<<",";f<<connected[i];}
            f<<"],\"rejectedKnnPairs\":[";
            for(size_t i=0;i<rejectedKnnPairs_.size();++i){
                if(i)f<<",";
                f<<"["<<rejectedKnnPairs_[i].first<<","<<rejectedKnnPairs_[i].second<<"]";
            }
            f<<"]}";
        };
        saveFeatures(false);
        if(weak>0){
            std::string missing;
            for(int i:insufficient){if(!missing.empty())missing+=", ";missing+=std::to_string(i+1);}
            throw std::runtime_error("Images with too few features after adaptive SIFT (input positions): "+missing+"; no frames may be omitted");
        }
        report_("OpenCV: matching "+std::to_string(eligible)+" candidate pairs");
        UMat eligibleMask;
        safe.copyTo(eligibleMask);
        cv::detail::FeaturesMatcher::match(features,pairs,eligibleMask);
        // Ask OpenCV whether every input belongs to the same match graph.
        // Copies preserve the actual features and matches used by the stitcher.
        auto featureCopy=features;
        auto pairCopy=pairs;
        connected=cv::detail::leaveBiggestComponent(featureCopy,pairCopy,componentConfidence_);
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

extern "C" JNIEXPORT void JNICALL Java_ca_pwalker_ultratone_SphereNative_stitchPanorama(
        JNIEnv* env,jobject,jobjectArray paths,jint width,jstring output,jstring reportPath,jbyteArray matchingMask,jintArray groupTargets,jint maxIterations,jobject stageReporter) {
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
        std::vector<int> groupIds;
        if(groupTargets!=nullptr && env->GetArrayLength(groupTargets)>0){
            if(n!=28 || env->GetArrayLength(groupTargets)!=n)throw std::runtime_error("Invalid grouped target layout");
            std::vector<jint> ids(n);
            env->GetIntArrayRegion(groupTargets,0,n,ids.data());
            if(env->ExceptionCheck())return;
            groupIds.assign(ids.begin(),ids.end());
            auto sorted=groupIds;
            std::sort(sorted.begin(),sorted.end());
            for(int i=0;i<n;++i)if(sorted[i]!=i)throw std::runtime_error("Invalid grouped target IDs");
        }
        Ptr<Stitcher> stitcher;
        Stitcher::Status status=Stitcher::ERR_NEED_MORE_IMGS;
        std::vector<int> included;
        int attemptCount=0;
        bool retryUsed=false;
        bool groupedUsed=false,groupedFallback=false,groupedEverUsed=false,groupedEverFallback=false;
        int groupedCompleted=0,groupedBestCompleted=0;
        float matchConfidence=0.3f,componentConfidence=1.0f;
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
            matchConfidence=retryUsed?0.25f:0.3f;
            componentConfidence=retryUsed?0.7f:1.0f;
            if(retryUsed){
                std::rename(featurePath.c_str(),(report.substr(0,report.find_last_of('/'))+"/opencv-features-attempt1.json").c_str());
                reportStage("OpenCV: retrying all overlaps with relaxed matching settings");
            }
            stitcher=Stitcher::create(Stitcher::PANORAMA);
            auto detector=makePtr<AdaptiveSift>(reportStage);
            stitcher->setFeaturesFinder(detector);
            stitcher->setPanoConfidenceThresh(componentConfidence);
            stitcher->setFeaturesMatcher(makePtr<ReportingMatcher>(reportStage,featurePath,detector,matchConfidence,componentConfidence));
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
        reportStage("OpenCV: calculating spherical image layout");
        const auto cameras=stitcher->cameras();
        if(cameras.size()!=included.size())throw std::runtime_error("OpenCV camera/component mismatch");
        // OpenCV composes a cropped spherical projection. Recover its angular origin
        // using the same scale and warper, so the 2:1 container does not stretch it.
        std::vector<double> focals;
        for(const auto& camera:cameras) focals.push_back(camera.focal);
        std::sort(focals.begin(),focals.end());
        size_t mid=focals.size()/2;
        float focal=static_cast<float>(focals.size()%2?focals[mid]:(focals[mid-1]+focals[mid])*0.5);
        if(!std::isfinite(focal)||focal<=0||focal>10000)throw std::runtime_error("Invalid solved spherical scale");
        cv::detail::SphericalWarper warper(focal);
        std::vector<Point> corners;
        std::vector<Size> sizes;
        for(size_t i=0;i<cameras.size();++i) {
            Mat K;
            cameras[i].K().convertTo(K,CV_32F);
            auto roi=warper.warpRoi(images.at(included[i]).size(),K,cameras[i].R);
            corners.push_back(roi.tl());sizes.push_back(roi.size());
        }
        const Rect roi=resultRoi(corners,sizes);
        if(roi.width<=0||roi.height<=0||static_cast<int64_t>(roi.width)*roi.height>32000000)
            throw std::runtime_error("OpenCV estimated an excessive panorama extent");
        Mat pano;
        reportStage("OpenCV: warping, finding seams and blending");
        const auto composed=stitcher->composePanorama(pano);
        saveReport(2,static_cast<int>(composed),pano.cols,pano.rows);
        if(composed!=Stitcher::OK||pano.empty())throw std::runtime_error("OpenCV compose status "+std::to_string(composed));
        if(pano.size()!=roi.size())throw std::runtime_error("OpenCV spherical ROI mismatch");
        reportStage("OpenCV: writing the photo sphere");
        const double ratio=width/(2.0*CV_PI*focal);
        Mat transform=(Mat_<double>(2,3)<<ratio,0,ratio*roi.x+width/2.0,0,ratio,ratio*roi.y);
        Mat canvas;
        warpAffine(pano,canvas,transform,Size(width,width/2),INTER_LINEAR,BORDER_CONSTANT,Scalar::all(0));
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
