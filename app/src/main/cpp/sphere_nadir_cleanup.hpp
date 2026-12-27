// Photographer-foot cleanup is evaluated on the original nadir photograph,
// not on an equirectangular crop. Never resize the calibrated floor footprint.
#pragma once
namespace nadir_cleanup {
struct Plan {
    Mat mask;
    int components=0,sourcePixels=0;
    bool depthReliable=false;
    double depthError=0,depthThreshold=0;
    std::string status="not_requested";
};
static double percentile(std::vector<double> values,double fraction){
    if(values.empty())return 0.;
    size_t k=std::min(values.size()-1,size_t(fraction*(values.size()-1)));
    std::nth_element(values.begin(),values.begin()+k,values.end());
    return values[k];
}
// Fit relative inverse depth to the unobstructed part of the source.
// The pole's planar surface can have a modest slant; do not select
// background merely because it has a different absolute depth.
static Mat depthResidual(const Mat& depth,Size size,Plan& plan){
    if(depth.empty()||depth.type()!=CV_32F)return {};
    Mat d;resize(depth,d,size,0,0,INTER_LINEAR);
    struct Obs{Vec3d p;double z;};
    std::vector<Obs> samples;
    for(int y=4;y<d.rows-4;y+=4)for(int x=4;x<d.cols-4;x+=4){
        if(y>=d.rows*.67&&x>=d.cols*.13&&x<d.cols*.87)continue;
        double z=d.at<float>(y,x);if(!std::isfinite(z)||z<0||z>1)continue;
        samples.push_back({Vec3d(1.,double(x)/d.cols-.5,double(y)/d.rows-.5),z});
    }
    if(samples.size()<64)return {};
    Vec3d t(0.5,0,0);
    for(int pass=0;pass<5;++pass){
        Matx33d a=Matx33d::eye()*.0001;Vec3d b(0,0,0);
        for(size_t k=0;k<samples.size();++k)if(k%4!=0){
            auto q=samples[k];double weight=pass?std::min(1.,.035/std::max(.001,std::abs(t.dot(q.p)-q.z))):1.;
            for(int i=0;i<3;++i){b[i]+=weight*q.p[i]*q.z;for(int j=0;j<3;++j)a(i,j)+=weight*q.p[i]*q.p[j];}
        }
        t=a.inv(DECOMP_SVD)*b;
    }
    std::vector<double> errors;
    for(size_t k=0;k<samples.size();k+=4)errors.push_back(std::abs(samples[k].z-t.dot(samples[k].p)));
    plan.depthError=percentile(errors,.90);
    plan.depthThreshold=std::max(.095,2.8*plan.depthError);
    if(!std::isfinite(plan.depthError)||plan.depthError>.075||!std::isfinite(t[0]+t[1]+t[2]))return {};
    plan.depthReliable=true;
    Mat residual(size,CV_32F);
    for(int y=0;y<d.rows;++y)for(int x=0;x<d.cols;++x)
        residual.at<float>(y,x)=float(d.at<float>(y,x)-t.dot(Vec3d(1.,double(x)/d.cols-.5,double(y)/d.rows-.5)));
    return residual;
}
static Plan detect(const Frame& pole,const Mat& depth){
    Plan plan;plan.status="no_compact_edge_foreground";
    if(pole.target!=0||!pole.image||pole.image->empty())return plan;
    const Mat& source=*pole.image;
    const int h=256,w=std::max(96,cvRound(double(source.cols)*h/source.rows));
    Mat small,lab;resize(source,small,Size(w,h),0,0,INTER_AREA);
    GaussianBlur(small,small,Size(3,3),.7);
    cvtColor(small,lab,COLOR_BGR2Lab);
    // Learn the actual floor's chroma from above the shoe region and both
    // sides. Use several common chroma bins instead of a hard-coded shoe color.
    Mat hist=Mat::zeros(64,64,CV_32S);int training=0;
    for(int y=0;y<h;++y)for(int x=0;x<w;++x){
        if(y>=h*.67&&x>=w*.13&&x<w*.87)continue;
        Vec3b c=lab.at<Vec3b>(y,x);++hist.at<int>(c[1]/4,c[2]/4);++training;
    }
    Mat unknown(64,64,CV_8U,Scalar(255));int common=0;
    for(int y=0;y<64;++y)for(int x=0;x<64;++x)
        if(hist.at<int>(y,x)>=std::max(4,int(training*.0003))){unknown.at<uchar>(y,x)=0;++common;}
    if(!common)return plan;
    Mat distance;distanceTransform(unknown,distance,DIST_L2,DIST_MASK_PRECISE);
    const Mat residual=depthResidual(depth,small.size(),plan);
    Mat weak=Mat::zeros(small.size(),CV_8U),strong=weak.clone(),nearStrong=weak.clone();
    for(int y=int(h*.65);y<h;++y)for(int x=int(w*.12);x<int(w*.88);++x){
        Vec3b c=lab.at<Vec3b>(y,x);
        const float chroma=4.f*distance.at<float>(c[1]/4,c[2]/4);
        const float z=residual.empty()?0.f:residual.at<float>(y,x);
        if(chroma>=5.f||(!residual.empty()&&z>=.55*plan.depthThreshold))weak.at<uchar>(y,x)=255;
        if(chroma>=9.f||(!residual.empty()&&z>=plan.depthThreshold))strong.at<uchar>(y,x)=255;
        if(!residual.empty()&&z>=plan.depthThreshold)nearStrong.at<uchar>(y,x)=255;
    }
    // Close small laces or color interruptions without expanding to a
    // rectangle. Strong seeds must still occupy a material part of each blob.
    morphologyEx(weak,weak,MORPH_CLOSE,getStructuringElement(MORPH_RECT,Size(9,9)));
    Mat labels,stats,centers;int count=connectedComponentsWithStats(weak,labels,stats,centers,8,CV_32S);
    struct Blob {int id;Rect box;int area,seeds,nearSeeds;};
    std::vector<Blob> blobs;
    for(int id=1;id<count;++id){
        Rect b(stats.at<int>(id,CC_STAT_LEFT),stats.at<int>(id,CC_STAT_TOP),
            stats.at<int>(id,CC_STAT_WIDTH),stats.at<int>(id,CC_STAT_HEIGHT));
        int area=stats.at<int>(id,CC_STAT_AREA);
        // Feet must be compact, at the bottom of the downward-facing view,
        // and attached to or close to the captured edge. Reject long boards,
        // broad floor stripes, and isolated objects further from the camera.
        if(b.y<h*.64||b.br().y<h*.90||b.x<w*.10||b.br().x>w*.90||
           b.width<w*.035||b.width>w*.45||b.height<h*.035||b.height>h*.35||
           area<.00085*w*h||area>.08*w*h||area<.22*b.area())continue;
        int seeds=0,nearSeeds=0;
        for(int y=b.y;y<b.br().y;++y)for(int x=b.x;x<b.br().x;++x)if(labels.at<int>(y,x)==id){
            seeds+=strong.at<uchar>(y,x)!=0;nearSeeds+=nearStrong.at<uchar>(y,x)!=0;
        }
        if(seeds<.12*area)continue;
        blobs.push_back({id,b,area,seeds,nearSeeds});
    }
    Mat selected=Mat::zeros(small.size(),CV_8U);
    for(const auto& b:blobs){
        // The depth cue is preferred. A pair of similarly sized chromatic
        // anomalies extending from the edge is also strong evidence of shoes.
        // A single color-only anomaly must reach almost to the image edge.
        bool pair=false;
        for(const auto& other:blobs)if(other.id!=b.id){
            const double dx=std::abs((b.box.x+b.box.width*.5)-(other.box.x+other.box.width*.5));
            const double ratio=double(b.area)/std::max(1,other.area);
            if(dx>=w*.075&&dx<w*.39&&std::abs(b.box.y-other.box.y)<h*.12&&
               ratio>=.23&&ratio<=4.4){pair=true;break;}
        }
        bool depthEvidence=b.nearSeeds>=.12*b.area;
        bool edgeEvidence=b.box.br().y>=h*.975&&b.seeds>=.18*b.area&&b.box.width<w*.27;
        if(!depthEvidence&&!pair&&!edgeEvidence)continue;
        std::vector<Point> points;
        int tailMin=w,tailMax=-1;
        for(int y=b.box.y;y<b.box.br().y;++y)for(int x=b.box.x;x<b.box.br().x;++x)
            if(labels.at<int>(y,x)==b.id){
                points.emplace_back(x,y);
                if(y>=b.box.y+b.box.height*2/3){tailMin=std::min(tailMin,x);tailMax=std::max(tailMax,x);}
            }
        // A few dark ankle pixels can be neutral like the floor. Follow only
        // the narrow bottom end of the already validated blob to the edge.
        if(tailMax>=tailMin&&h-b.box.br().y<=h*.10){
            points.emplace_back(std::max(0,tailMin-2),h-1);
            points.emplace_back(std::min(w-1,tailMax+2),h-1);
        }
        std::vector<Point> hull;convexHull(points,hull);
        if(hull.size()<3)continue;
        fillConvexPoly(selected,hull,Scalar(255));++plan.components;
    }
    if(!plan.components)return plan;
    dilate(selected,selected,getStructuringElement(MORPH_ELLIPSE,Size(9,9)));
    plan.sourcePixels=countNonZero(selected);
    // Protect against a mistaken broad selection: use the original composite.
    if(plan.sourcePixels>.105*selected.total()){
        plan.status="mask_too_large";plan.components=0;plan.sourcePixels=0;return plan;
    }
    plan.status="compact_edge_foreground";plan.mask=std::move(selected);return plan;
}
static bool contains(const Mat& mask,const Frame& pole,const Sample& p){
    if(mask.empty())return false;
    int x=std::clamp(cvRound(p.x*pole.invW*(mask.cols-1)),0,mask.cols-1);
    int y=std::clamp(cvRound(p.y*pole.invH*(mask.rows-1)),0,mask.rows-1);
    return mask.at<uchar>(y,x)!=0;
}
}
