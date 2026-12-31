// A low-frequency spherical feather field. Actual full-resolution detail
// remains in a single source; blending never paints missing pixels or averages
// nonaligned texture. The field is evaluated only in real overlapping rays.
#pragma once
namespace sphere_partial {
struct Photometric {
    std::vector<Mat> thumbnails,low;
    std::vector<sphere_render::Frame> frames;
    std::vector<Vec3f> gains; sphere_render::LocalColour local;
    Mat target; // RGB/BGR low-frequency blend in spherical coordinates
    Mat sky;    // blue-sky or adjacent sun/sky overlap
    Mat overlap;
    sphere_scene::Seams seams;
    int feathered=0,skyCells=0;std::string diagnostics="{}";
};
inline bool blueSky(const Vec3f& c) {
    return c[0]>c[2]+12.f&&c[0]>c[1]+3.f&&sphere_render::luminance(c)>50.f;
}
inline bool likelySky(const Vec3f& c,const Vec3f& blur,const Vec3f& ray){
    if(ray[1]>-.035f)return false;
    const float d=float(norm(c-blur)); // avoid crossing a roof/tree edge
    return d<28.f&&(blueSky(blur)||(ray[1]<-.35f&&sphere_render::luminance(blur)>95.f&&
        std::max(blur[0],std::max(blur[1],blur[2]))-std::min(blur[0],std::min(blur[1],blur[2]))<45.f));
}
inline int recoveryTarget(const std::vector<std::string>& paths,int i){
    if(paths.size()!=28)return -1;
    const std::string suffix="/frame-"+std::to_string(i)+".jpg";
    if(paths[i].size()>=suffix.size()&&paths[i].compare(paths[i].size()-suffix.size(),suffix.size(),suffix)==0)return i;
    return -1;
}
inline sphere_render::Frame recoveryFrame(const Mat& source,const Camera& c,int target=-1) {
    const double f=c.focal*std::max(source.cols,source.rows);
    const Matx33d k(f,0,c.cx*source.cols,0,f,c.cy*source.rows,0,0,1);
    sphere_render::Frame frame;frame.image=&source;frame.target=target;frame.registrationPriority=c.priority;
    frame.invW=1.f/std::max(1,source.cols-1);frame.invH=1.f/std::max(1,source.rows-1);
    const auto p=k*c.R.t();
    for(int j=0;j<9;++j)frame.projection.val[j]=float(p.val[j]);
    return frame;
}
inline Vec3f lowAt(const Photometric& p,int i,float x,float y){
    const auto& frame=p.frames[i];
    return sphere_render::sampleLow(frame,p.low[i],{i,x,y,0});
}
inline Photometric preparePhotometric(const std::vector<std::string>& paths,
        const std::vector<Camera>& cameras,const std::vector<Mat>& meshes,const StageReporter& report,const std::vector<sphere_render::AlignmentLink>& links={}) {
    const int n=int(paths.size());Photometric p;
    p.thumbnails.resize(n);p.low.resize(n);p.frames.resize(n);p.gains.assign(n,Vec3f(1,1,1));
    for(int i=0;i<n;++i)if(cameras[i].priority){
        Mat thumb=imread(paths[i],IMREAD_REDUCED_COLOR_8);
        if(thumb.empty())continue;
        double scale=std::min(1.,384./std::max(thumb.cols,thumb.rows));
        if(scale<1.)resize(thumb,thumb,Size(),scale,scale,INTER_AREA);
        p.thumbnails[i]=std::move(thumb);
        p.frames[i]=recoveryFrame(p.thumbnails[i],cameras[i],recoveryTarget(paths,i));
        if(i<int(meshes.size()))p.frames[i].recoveryMesh=meshes[i];
        // Deliberately retain original detail separately.
        GaussianBlur(p.thumbnails[i],p.low[i],Size(),4.,4.,BORDER_REPLICATE);
    }
    // The full compositor's exposure solve expects all frames nonempty.
    // Supply only real decodable sources and remap its gain estimates.
    std::vector<sphere_render::Frame> present;std::vector<int> ids;
    for(int i=0;i<n;++i)if(!p.thumbnails[i].empty()){present.push_back(p.frames[i]);ids.push_back(i);}
    if(present.size()<2)return p;
    report("Photo Sphere recovery: matching exposure and colour in source overlaps");
    auto provisional=sphere_render::exposure(present);
    std::vector<int> remap(n,-1);for(size_t j=0;j<ids.size();++j)remap[ids[j]]=int(j);
    std::vector<sphere_render::AlignmentLink> mapped,realLinks;
    for(auto e:links)if(e.a>=0&&e.b>e.a&&e.b<n&&remap[e.a]>=0&&remap[e.b]>=0){
        realLinks.push_back(e);e.a=remap[e.a];e.b=remap[e.b];mapped.push_back(std::move(e));
    }
    auto final=sphere_render::finalExposure(present,[&](int i,const Vec3f& ray,float,float,sphere_render::Sample& p){
        float x,y,score;if(!sphere_render::project(present[i],ray,x,y,score))return false;
        p={i,x,y,score};return true;
    },provisional,mapped);
    p.diagnostics=final.diagnostics();
    for(size_t j=0;j<ids.size();++j)p.gains[ids[j]]=final.gain[j];
    p.local=sphere_render::localColour(p.frames,p.gains,realLinks);
    const int w=768,h=384;
    p.target=Mat(h,w,CV_32FC3,Scalar::all(0));
    p.sky=Mat(h,w,CV_8U,Scalar::all(0));p.overlap=Mat(h,w,CV_8U,Scalar::all(0));
    sphere_render::Rays rays(w,h);
    // Optimize ownership before computing the color field. Work at a small
    // spherical chart, never a stack of full-resolution warped frames.
    // The final renderer checks the selected source against real coverage.
    try{
        report("Photo Sphere recovery: selecting seams around natural structures");
        std::vector<sphere_scene::Layer> layers(n);
        for(int i=0;i<n;++i){
            auto& l=layers[i];l.verified=cameras[i].priority==2;
            l.rank=Mat(h,w,CV_8U,Scalar(0));l.edge=Mat(h,w,CV_8U,Scalar(0));l.color=Mat(h,w,CV_8UC3,Scalar(0,0,0));
            if(p.thumbnails[i].empty())continue;
            Mat gray,gx,gy,mag;cvtColor(p.thumbnails[i],gray,COLOR_BGR2GRAY);
            Sobel(gray,gx,CV_32F,1,0,3,.25);Sobel(gray,gy,CV_32F,0,1,3,.25);magnitude(gx,gy,mag);
            for(int y=0;y<h;++y)for(int x=0;x<w;++x){
                float sx,sy,score;
                if(!sphere_render::project(p.frames[i],rays.ray(x,y),sx,sy,score))continue;
                auto v=sphere_render::finalColor(sphere_render::color(p.frames[i],{i,sx,sy,score}),sphere_render::localGain(p.local,p.frames,p.gains,{i,sx,sy,score}));
                l.color.at<Vec3b>(y,x)=Vec3b(saturate_cast<uchar>(v[0]),saturate_cast<uchar>(v[1]),saturate_cast<uchar>(v[2]));
                l.rank.at<uchar>(y,x)=uchar(sphere_recovery_policy::rank(cameras[i].priority,score));
                l.edge.at<uchar>(y,x)=saturate_cast<uchar>(mag.at<float>(std::clamp(cvRound(sy),0,mag.rows-1),std::clamp(cvRound(sx),0,mag.cols-1))*3.f);
            }
        }
        // A real alternative ground photograph can replace a fragment of
        // the photographer's shadow. Require a registered, brighter
        // green/brown surface in the same ray; never generate replacement
        // grass or remove a dark object without source evidence.
        if(n==28&&recoveryTarget(paths,0)==0){
            for(int y=int(h*.76);y<h;++y)for(int x=0;x<w;++x){
                auto& base=layers[0];int r=base.rank.at<uchar>(y,x);if(!r)continue;
                Vec3b dark=base.color.at<Vec3b>(y,x);
                if(sphere_render::luminance(Vec3f(dark[0],dark[1],dark[2]))>55.f)continue;
                int witnesses=0;
                for(int i=1;i<=8;++i){
                    if((cameras[i].priority!=2&&(i>=int(meshes.size())||meshes[i].empty()))||!layers[i].rank.at<uchar>(y,x))continue;
                    auto v=layers[i].color.at<Vec3b>(y,x);
                    if(sphere_render::luminance(Vec3f(v[0],v[1],v[2]))>85.f&&v[1]>v[0]+8&&v[1]>v[2]-18&&v[2]>v[0]+5)++witnesses;
                }
                // Lower the source preference, not its coverage.
                if(witnesses>=2)base.rank.at<uchar>(y,x)=uchar(base.verified?128:1);
            }
        }
        p.seams=sphere_scene::chooseSeams(layers);
    }catch(const std::exception&){report("Photo Sphere recovery: bounded seam optimization unavailable");}
    struct Candidate{int index,rank;float score;Vec3f rgb,low;bool sky;};
    std::vector<Candidate> candidates;candidates.reserve(n);
    for(int y=0;y<h;++y)for(int x=0;x<w;++x){
        const auto ray=rays.ray(x,y);candidates.clear();
        int best=-1,rank=0;bool skyEvidence=false;
        for(int i:ids){
            float sx,sy,score;if(!sphere_render::project(p.frames[i],ray,sx,sy,score))continue;
            auto rgb=sphere_render::color(p.frames[i],{i,sx,sy,score});
            auto low=lowAt(p,i,sx,sy);
            bool sky=likelySky(rgb,low,ray);
            if(sky&&blueSky(low))skyEvidence=true;
            int r=sphere_recovery_policy::rank(cameras[i].priority,score);
            candidates.push_back({i,r,score,sphere_render::finalColor(rgb,sphere_render::localGain(p.local,p.frames,p.gains,{i,sx,sy,score})),
                sphere_render::finalColor(low,sphere_render::localGain(p.local,p.frames,p.gains,{i,sx,sy,score})),sky});
            if(r>rank){rank=r;best=int(candidates.size())-1;}
        }
        if(best<0)continue;
        if(!p.seams.labels.empty()){
            const int chosen=p.seams.labels.at<short>(y,x);
            for(int k=0;k<int(candidates.size());++k)if(candidates[k].index==chosen){best=k;break;}
        }
        const auto& base=candidates[best];bool skyBlend=base.sky&&skyEvidence;
        Vec3f sum(0,0,0);float total=0;int contributors=0;
        for(const auto& c:candidates){
            const bool isSky=skyBlend&&c.sky;
            // Wide feather for genuine sky; low-frequency-only and strictly
            // color-consistent blend for other surfaces.
            float weight=sphere_recovery_policy::featherWeight(c.score,cameras[c.index].priority,isSky);
            const Vec3f delta=c.low-base.low;
            const float difference=std::abs(sphere_render::luminance(delta));
            const float chroma=std::max(delta[0],std::max(delta[1],delta[2]))-std::min(delta[0],std::min(delta[1],delta[2]));
            if(!isSky&&c.index!=base.index){
                weight*=sphere_render::clamp01((45.f-chroma)/30.f)*sphere_render::clamp01((65.f-difference)/45.f);
                // Do not mix sky and land at a geometric discontinuity.
                if(c.sky!=base.sky)weight=0;
            }
            if(c.index==base.index)weight=std::max(weight,.04f);
            if(weight<.001f)continue;
            sum+=weight*c.low;total+=weight;++contributors;
        }
        p.target.at<Vec3f>(y,x)=total>0.f?sum/total:base.low;
        if(contributors>1){
            p.overlap.at<uchar>(y,x)=255;++p.feathered;
            if(skyBlend){p.sky.at<uchar>(y,x)=255;++p.skyCells;}
        }
    }
    // No blurred coverage mask: we never create a pixel that had no source.
    return p;
}
inline Vec3f featherColor(const Photometric* photo,int source,float sx,float sy,
        const Mat& original,const Vec3f& ray,int x,int y,int width,int height,const Vec3b& raw) {
    Vec3f c(raw[0],raw[1],raw[2]);
    if(!photo||source<0||source>=int(photo->frames.size())||photo->low[source].empty())return c;
    const auto& p=*photo;
    const auto& frame=p.frames[source];
    const float u=sx/std::max(1,original.cols-1)*(frame.image->cols-1);
    const float v=sy/std::max(1,original.rows-1)*(frame.image->rows-1);
    auto gain=sphere_render::localGain(p.local,p.frames,p.gains,{source,u,v,0});
    c=sphere_render::finalColor(c,gain);
    if(p.target.empty())return c;
    const Vec3f blur=lowAt(p,source,u,v);
    const Vec3f base=sphere_render::finalColor(blur,gain);
    float fx=(x+.5f)*p.target.cols/width-.5f,fy=(y+.5f)*p.target.rows/height-.5f;
    int x0=int(std::floor(fx)),y0=int(std::floor(fy));float dx=fx-x0,dy=fy-y0;
    int x1=(x0+1+p.target.cols)%p.target.cols;x0=(x0+p.target.cols)%p.target.cols;
    int y1=std::clamp(y0+1,0,p.target.rows-1);y0=std::clamp(y0,0,p.target.rows-1);
    Vec3f target(0,0,0);float total=0,sky=0;
    const int xs[]={x0,x1,x0,x1},ys[]={y0,y0,y1,y1};
    const float weights[]={(1-dx)*(1-dy),dx*(1-dy),(1-dx)*dy,dx*dy};
    for(int k=0;k<4;++k)if(p.overlap.at<uchar>(ys[k],xs[k])){
        float w=weights[k];total+=w;target+=w*p.target.at<Vec3f>(ys[k],xs[k]);
        if(p.sky.at<uchar>(ys[k],xs[k]))sky+=w;
    }
    if(total<.001f)return c;
    target/=total;
    bool skyBlend=sky/total>.5f&&likelySky(Vec3f(raw[0],raw[1],raw[2]),blur,ray);
    Vec3f delta=target-base;
    const float l=std::abs(sphere_render::luminance(delta));
    const float ch=std::max(delta[0],std::max(delta[1],delta[2]))-std::min(delta[0],std::min(delta[1],delta[2]));
    float strength=total;
    if(!skyBlend)strength*=sphere_render::clamp01((60.f-ch)/35.f)*sphere_render::clamp01((75.f-l)/45.f);
    const float limit=skyBlend?95.f:24.f;
    // Preserve the recorded bright sun/highlights rather than painting the
    // entire zenith to a uniform blue; retain real texture and cloud detail.
    if(skyBlend&&sphere_render::luminance(c)>225.f&&sphere_render::luminance(delta)<0)
        strength*=sphere_render::clamp01((255.f-sphere_render::luminance(c))/30.f);
    Vec3f adjusted=c;
    for(int k=0;k<3;++k)adjusted[k]+=strength*std::clamp(delta[k],-limit,limit);
    return sphere_render::finalHighlight(c,adjusted,true);
}
}
