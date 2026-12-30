// Subject-aware compositing after the validated geometric and seam solve.
// A detector supplies semantic bounding rectangles; they never affect camera
// parameters, image coordinates, calibration or coverage. Each accepted
// region uses one original source, not a mosaic of different capture times.
#pragma once
struct SubjectBox {
    int frame=-1,kind=-1;
    Rect2f box;
    float confidence=0;
    bool clipped=false,cropClipped=false;
    int projectedCells=0,visibleBefore=0,visibleAfter=0;
    bool cutBefore=false,cutAfter=false;
};
struct SubjectDecision {
    int source=-1,cells=0,subjects=0,partial=0,remaining=0;
    Rect bounds;
    int changed=0,seedBox=-1,resolved=0,coverageRejected=0,subjectRejected=0,borderRejected=0,evidenceRejected=0;
    std::string method="whole_group";
    float borderAgreement=0;
    std::string reason="no_safe_complete_source";
};
struct SubjectPlan {
    Mat labels; // -1 retains the baseline blend.
    Mat baselineLabels; // exact pre-subject coarse owner map, diagnostics only.
    Mat sceneRepair; // source id for unresolved, explicitly segmented foreground fragments
    int silhouetteKept=0,silhouetteRemoved=0,sceneRepairCells=0;
    std::vector<SubjectBox> boxes;
    std::vector<SubjectDecision> decisions;
    int inferred=0,passes=0,regions=0,changedCells=0,cleanRegions=0,keptRegions=0,fallback=0;
    std::string status="unavailable";
};
static bool dynamicClass(int k){
    // COCO class indices: people, cycles, cars, motorcycles, buses,
    // trains, trucks. Boats and aircraft need no special handling here.
    return k==0||k==1||k==2||k==3||k==5||k==6||k==7;
}
static float iouSubjects(Rect2f a,Rect2f b){
    float overlap=(a&b).area();return overlap/std::max(1.f,a.area()+b.area()-overlap);
}
class SubjectDetector {
    dnn::Net net;
public:
    explicit SubjectDetector(const std::string& file){
        net=dnn::readNetFromONNX(file);
        net.setPreferableBackend(dnn::DNN_BACKEND_OPENCV);
        net.setPreferableTarget(dnn::DNN_TARGET_CPU);
        if(net.empty())throw std::runtime_error("empty subject detector");
    }
    std::vector<SubjectBox> detect(const Frame& frame,int id,Rect crop,bool allClasses=false){
        constexpr int side=416;
        auto& im=*frame.image;
        crop&=Rect(0,0,im.cols,im.rows);
        if(crop.width<48||crop.height<48)return {};
        float ratio=std::min(float(side)/crop.width,float(side)/crop.height);
        int rw=std::max(1,int(crop.width*ratio)),rh=std::max(1,int(crop.height*ratio));
        int left=(side-rw)/2,top=(side-rh)/2;
        Mat scaled,canvas(side,side,CV_8UC3,Scalar(0));
        resize(im(crop),scaled,Size(rw,rh),0,0,INTER_AREA);
        scaled.copyTo(canvas(Rect(left,top,rw,rh)));
        Mat rgb,normed;cvtColor(canvas,rgb,COLOR_BGR2RGB);rgb.convertTo(normed,CV_32FC3);
        // Model-specific RGB normalization per NanoDet's published model
        // interface, with aspect-preserving, centered letterboxing.
        parallel_for_(Range(0,side),[&](const Range& r){
            for(int y=r.start;y<r.end;++y){
                auto* row=normed.ptr<Vec3f>(y);
                for(int x=0;x<side;++x){
                    auto& c=row[x];c[0]=(c[0]-103.53f)/57.375f;
                    c[1]=(c[1]-116.28f)/57.12f;c[2]=(c[2]-123.675f)/58.395f;
                }
            }
        });
        net.setInput(dnn::blobFromImage(normed));
        std::vector<Mat> outs;net.forward(outs,net.getUnconnectedOutLayersNames());
        struct Level{int n=0,side=0,stride=0;Mat classes,dist;};
        std::vector<Level> levels;
        for(const auto& out:outs){
            if(out.empty()||out.type()!=CV_32F||out.dims<2)continue;
            int last=out.size[out.dims-1];
            if(last!=80&&last!=32)continue;
            int n=int(out.total()/last),g=cvRound(std::sqrt(double(n)));
            if(g*g!=n)continue;
            int stride=g==52?8:g==26?16:g==13?32:g==6||g==7?64:0;
            if(!stride)continue;
            auto it=std::find_if(levels.begin(),levels.end(),[&](const Level& l){return l.n==n;});
            if(it==levels.end()){levels.push_back({n,g,stride,{},{}});it=levels.end()-1;}
            int shape[]={n,last};Mat flat=out.reshape(1,2,shape);
            if(last==80)it->classes=flat;else it->dist=flat;
        }
        int usable=0;std::vector<SubjectBox> boxes;
        const float sx=float(crop.width)/rw,sy=float(crop.height)/rh;
        for(const auto& l:levels){
            if(l.classes.empty()||l.dist.empty())continue;++usable;
            for(int k=0;k<l.n;++k){
                const float* c=l.classes.ptr<float>(k);
                int cls=int(std::max_element(c,c+80)-c);
                if((!allClasses&&!dynamicClass(cls))||!std::isfinite(c[cls])||c[cls]<(allClasses?.40f:(cls==0?.34f:.40f)))continue;
                const float* dist=l.dist.ptr<float>(k);float d[4]={};
                bool valid=true;
                for(int j=0;j<4;++j){
                    const float* p=dist+8*j;float maxv=*std::max_element(p,p+8);
                    double sum=0,weighted=0;
                    for(int k=0;k<8;++k){double e=std::exp(double(p[k]-maxv));sum+=e;weighted+=k*e;}
                    if(!std::isfinite(sum)||sum<=0){valid=false;break;}
                    d[j]=float(weighted/sum*l.stride);
                }
                if(!valid)continue;
                float ax=(k%l.side)*l.stride+.5f*(l.stride-1),ay=(k/l.side)*l.stride+.5f*(l.stride-1);
                float x0=crop.x+(ax-d[0]-left)*sx,y0=crop.y+(ay-d[1]-top)*sy;
                float x1=crop.x+(ax+d[2]-left)*sx,y1=crop.y+(ay+d[3]-top)*sy;
                Rect2f raw(x0,y0,x1-x0,y1-y0);
                if(raw.width<=0||raw.height<=0)continue;
                Rect2f b=raw&Rect2f(float(crop.x),float(crop.y),float(crop.width),float(crop.height));
                if(b.width<7||b.height<10||b.area()<.55f*raw.area())continue;
                if(b.area()>(allClasses?.98f:.55f)*im.total())continue;
                bool clipped=b.x<3||b.y<3||b.br().x>im.cols-4||b.br().y>im.rows-4;
                bool cropClipped=b.x<crop.x+3||b.y<crop.y+3||b.br().x>crop.br().x-4||b.br().y>crop.br().y-4;
                boxes.push_back({id,cls,b,c[cls],clipped,cropClipped&&!clipped});
            }
        }
        if(!usable)throw std::runtime_error("unexpected NanoDet output shape");
        return boxes;
    }
};
static std::vector<SubjectBox> dedupSubjects(std::vector<SubjectBox> boxes){
    std::sort(boxes.begin(),boxes.end(),[](const SubjectBox& a,const SubjectBox& b){
        return a.confidence*(a.cropClipped?.65f:1.f)>b.confidence*(b.cropClipped?.65f:1.f);
    });
    std::vector<SubjectBox> out;out.reserve(std::min(size_t(100),boxes.size()));
    for(auto b:boxes){
        bool duplicate=false;
        for(const auto& a:out){
            if(a.kind!=b.kind)continue;
            if(iouSubjects(a.box,b.box)>.42f){duplicate=true;break;}
            const float common=(a.box&b.box).area()/std::max(1.f,std::min(a.box.area(),b.box.area()));
            if(common>.85f&&(a.cropClipped||b.cropClipped)){duplicate=true;break;}
        }
        if(!duplicate)out.push_back(b);
        if(out.size()>=100)break;
    }
    return out;
}
struct SubjectPixel {
    short id=-1;float score=-2;
    Point2f source;Vec3b color;
};
struct SubjectCell {
    SubjectPixel p[6];uint32_t subjectMask=0;
};
struct ProjectedSubject {
    int box=-1,visible=0,covered=0;
    bool cut=false;
    std::vector<int> region,core;
};
static float subjectDifference(Vec3b a,Vec3b b){
    return (std::abs(int(a[0])-int(b[0]))+std::abs(int(a[1])-int(b[1]))+std::abs(int(a[2])-int(b[2])))/3.f;
}
// Segment within the detector rectangle, instead of treating every
// background pixel in an overlapping pair of boxes as a person.
// Small source ROIs keep GrabCut bounded on the phone.
struct SubjectSilhouette {
    Rect roi;Mat mask;
    bool contains(Point2f p)const{
        int x=cvRound(p.x)-roi.x,y=cvRound(p.y)-roi.y;
        return !mask.empty()&&x>=0&&x<mask.cols&&y>=0&&y<mask.rows&&mask.at<uchar>(y,x)!=0;
    }
};
static SubjectSilhouette subjectSilhouette(const Frame& f,const SubjectBox& box){
    SubjectSilhouette out;
    const auto& im=*f.image;
    Rect r(cvFloor(box.box.x),cvFloor(box.box.y),cvCeil(box.box.width),cvCeil(box.box.height));
    r&=Rect(0,0,im.cols,im.rows);
    if(r.width<7||r.height<12||r.area()>im.total()*.12)return out;
    int padding=std::max(10,std::min(35,cvRound(r.height*.16f)));
    out.roi=(Rect(r.x-padding,r.y-padding,r.width+2*padding,r.height+2*padding)&Rect(0,0,im.cols,im.rows));
    Rect inner(r.x-out.roi.x,r.y-out.roi.y,r.width,r.height);
    Mat labels(out.roi.size(),CV_8U,Scalar(GC_BGD)),bg,fg;
    try{
        grabCut(im(out.roi),labels,inner,bg,fg,2,GC_INIT_WITH_RECT);
    }catch(const cv::Exception&){return SubjectSilhouette();}
    Mat m=(labels==GC_FGD)|(labels==GC_PR_FGD);
    int count=countNonZero(m);
    if(count<r.area()*.075||count>r.area()*.90)return SubjectSilhouette();
    // Retain only substantial connected foreground, with a small margin
    // to include antialiased clothing edges. Never fill a whole rectangle.
    Mat ids,stats,centers;int num=connectedComponentsWithStats(m,ids,stats,centers,8,CV_32S);
    Mat keep=Mat::zeros(m.size(),CV_8U);
    for(int k=1;k<num;++k)if(stats.at<int>(k,CC_STAT_AREA)>=std::max(8,r.area()/70))
        keep.setTo(255,ids==k);
    if(countNonZero(keep)<r.area()*.075)return SubjectSilhouette();
    dilate(keep,out.mask,getStructuringElement(MORPH_ELLIPSE,Size(5,5)));
    return out;
}
static SubjectPlan planSubjects(const std::string& model,const std::vector<Frame>& frames,
        const LocalAlignment& local,const std::vector<Vec3f>& gains,const Mat& baseline,
        const std::function<void(const std::string&)>& report){
    SubjectPlan out;
    if(model.empty()){out.status="model_unavailable";return out;}
    const int w=baseline.cols,h=baseline.rows,n=int(frames.size());
    if(n>32){out.status="too_many_sources_for_subject_mask";return out;}
    const int first=std::max(0,int(h*.28f)),last=std::min(h,int(h*.72f));
    const int rows=last-first;
    std::vector<char> needed(n,0);
    // Run the detector only on images bordering an actual baseline seam
    // in the scene-content band. The sky and nadir remain untouched.
    for(int y=first;y<last;++y)for(int x=0;x<w;++x){
        int i=baseline.at<short>(y,x);if(i<0)continue;
        for(Point p:{Point((x+1)%w,y),Point(x,std::min(last-1,y+1))}){
            int j=baseline.at<short>(p);if(j>=0&&i!=j)needed[i]=needed[j]=1;
        }
    }
    SubjectDetector detector(model);
    std::vector<std::vector<int>> byFrame(n);std::vector<char> inferredFrames(n,0);
    for(int i=0;i<n;++i)if(needed[i]&&frames[i].target!=0&&frames[i].target!=27){
        const Mat& im=*frames[i].image;
        report("OpenCV: checking moving subjects near source boundaries ("+std::to_string(i+1)+"/"+std::to_string(n)+")");
        std::vector<SubjectBox> all=detector.detect(frames[i],i,Rect(0,0,im.cols,im.rows));++out.passes;
        // Distant people on the middle ring may occupy too few pixels in
        // the overview. Two overlapping central crops retain more detail.
        if(frames[i].target>=1&&frames[i].target<=18&&im.cols>=500&&im.rows>=500){
            int side=std::min(im.cols,int(im.rows*.59f));
            int y=std::max(0,std::min(im.rows-side,int(im.rows*(frames[i].target<=8?.30f:.54f)-side*.5f)));
            for(int x:{0,im.cols-side}){
                auto q=detector.detect(frames[i],i,Rect(x,y,side,side));++out.passes;
                all.insert(all.end(),q.begin(),q.end());
                if(im.cols==side)break;
            }
        }
        ++out.inferred;inferredFrames[i]=1;
        auto boxes=dedupSubjects(std::move(all));
        for(const auto& b:boxes){
            byFrame[i].push_back(int(out.boxes.size()));out.boxes.push_back(b);
        }
    }
    out.status="detected";
    out.baselineLabels=baseline.clone();
    if(out.boxes.empty()){out.status="no_subjects_detected";return out;}
    // The candidate grid is confined to the content band. It adds no
    // native-size warped buffers, maps or source-image modifications.
    std::vector<SubjectCell> cells(rows*w);Rays rays(w,h);
    parallel_for_(Range(first,last),[&](const Range& r){
        for(int y=r.start;y<r.end;++y)for(int x=0;x<w;++x){
            auto& cell=cells[(y-first)*w+x];
            Vec3f ray=rays.ray(x,y);
            for(int i=0;i<n;++i){
                float sx,sy,s;
                if(!projectLocal(frames[i],i,local,ray,(x+.5f)*localW/w-.5f,(y+.5f)*localH/h-.5f,sx,sy,s))continue;
                Point2f v(sx,sy);
                for(int k:byFrame[i]){
                    const auto& box=out.boxes[k].box;
                    if(box.contains(v)){cell.subjectMask|=uint32_t(1)<<i;break;}
                }
                if(s<=cell.p[5].score)continue;
                Vec3f c=color(frames[i],{i,sx,sy,s}).mul(gains[i]);
                SubjectPixel p;p.id=short(i);p.score=s;p.source=v;
                p.color=Vec3b(saturate_cast<uchar>(c[0]),saturate_cast<uchar>(c[1]),saturate_cast<uchar>(c[2]));
                for(int k=0;k<6;++k)if(s>cell.p[k].score){
                    for(int t=5;t>k;--t)cell.p[t]=cell.p[t-1];cell.p[k]=p;break;
                }
            }
        }
    });
    auto wrap=[&](int x){return (x%w+w)%w;};
    auto sample=[&](int p,int id)->const SubjectPixel*{
        if(p<0||p>=rows*w||id<0)return nullptr;
        for(const auto& c:cells[p].p)if(c.id==id)return &c;return nullptr;
    };
    auto owner=[&](int p){return int(baseline.at<short>(p/w+first,p%w));};
    // Project all detected rectangles, dilating just enough to encompass
    // their edge and avoid blending remnants. The real pixel projection is
    // exactly the same as for the output compositor.
    std::vector<std::vector<int>> frameCells(n);
    for(int p=0;p<rows*w;++p)for(const auto& q:cells[p].p)if(q.id>=0)frameCells[q.id].push_back(p);
    std::vector<ProjectedSubject> projected(out.boxes.size());
    Mat unionMask(rows,w,CV_8U,Scalar(0));
    for(int k=0;k<int(out.boxes.size());++k){
        const auto& det=out.boxes[k];auto& proj=projected[k];proj.box=k;
        Rect2f box=det.box;
        float dx=std::max(7.f,box.width*.12f),dy=std::max(7.f,box.height*.07f);
        Rect2f padded(box.x-dx,box.y-dy,box.width+2*dx,box.height+2*dy);
        bool adjacent=false;
        for(int p:frameCells[det.frame]){
            const auto* q=sample(p,det.frame);if(!q||!padded.contains(q->source))continue;
            proj.region.push_back(p);
            if(box.contains(q->source)){
                proj.core.push_back(p);++proj.covered;if(owner(p)==det.frame)++proj.visible;
            }
            int y=p/w,x=p%w;
            if(owner(p)==det.frame)for(Point u:{Point(wrap(x-1),y),Point(wrap(x+1),y),Point(x,std::max(0,y-1)),Point(x,std::min(rows-1,y+1))}){
                int b=owner(u.y*w+u.x);if(b>=0&&b!=det.frame)adjacent=true;
            }
        }
        proj.cut=proj.visible>0&&(proj.visible+1<proj.covered||((det.clipped||det.cropClipped)&&adjacent));
        out.boxes[k].projectedCells=proj.covered;out.boxes[k].visibleBefore=proj.visible;out.boxes[k].cutBefore=proj.cut;
        for(int p:proj.region)unionMask.at<uchar>(p/w,p%w)=255;
    }
    // A connected group encompasses every overlapping subject rectangle,
    // including any subject in a possible replacement image. A candidate
    // therefore cannot introduce the cropped half of a different person.
    Mat expanded;dilate(unionMask,expanded,getStructuringElement(MORPH_ELLIPSE,Size(3,3)));
    // Longitude is periodic. Components touching either outer edge are
    // conservatively excluded rather than inadvertently split.
    Mat groups,stats,centroids;
    int count=connectedComponentsWithStats(expanded,groups,stats,centroids,8,CV_32S);
    std::vector<std::vector<int>> subjects(count);
    for(int k=0;k<int(projected.size());++k){
        const auto& p=projected[k];if(p.region.empty())continue;
        int id=groups.at<int>(p.region[0]/w,p.region[0]%w);
        if(id>0)subjects[id].push_back(k);
    }
    out.labels=Mat(h,w,CV_16S,Scalar(-1));
    for(int g=1;g<count;++g){
        int px=stats.at<int>(g,CC_STAT_LEFT),py=stats.at<int>(g,CC_STAT_TOP);
        int bw=stats.at<int>(g,CC_STAT_WIDTH),bh=stats.at<int>(g,CC_STAT_HEIGHT),area=stats.at<int>(g,CC_STAT_AREA);
        if(px<2||px+bw>=w-2||py<2||py+bh>=rows-2||area<5||area>6000)continue;
        SubjectDecision decision;decision.cells=area;decision.bounds=Rect(px,py+first,bw,bh);decision.subjects=int(subjects[g].size());
        for(int k:subjects[g])if(projected[k].cut)++decision.partial;
        if(!decision.partial)continue;
        ++out.regions;
        std::vector<int> region,border;
        for(int y=py;y<py+bh;++y)for(int x=px;x<px+bw;++x){
            if(groups.at<int>(y,x)!=g)continue;
            int p=y*w+x;region.push_back(p);
            for(Point q:{Point(x-1,y),Point(x+1,y),Point(x,y-1),Point(x,y+1)})
                if(groups.at<int>(q)!=g){border.push_back(p);break;}
        }
        if(region.empty())continue;
        int best=-1,remaining=0;float merit=-1e9f,bestAgreement=0;
        for(int i=0;i<n;++i){
            if(!inferredFrames[i])continue;
            // Every pixel of the entire object group must have real source
            // coverage with margin. No inpainting, partial replacement or
            // fallback projection is counted as proof of coverage.
            int objects=0,clipped=0,changed=0,objectCells=0;
            double loss=0;
            for(int k:subjects[g])if(out.boxes[k].frame==i){
                ++objects;clipped+=out.boxes[k].clipped||out.boxes[k].cropClipped;
            }
            if(clipped)continue;
            bool valid=true;
            for(int p:region){
                const auto* q=sample(p,i);
                if(!q||q->score<.018f||cells[p].p[0].score-q->score>.30f){valid=false;break;}
                float u=q->source.x*frames[i].invW,v=q->source.y*frames[i].invH;
                if(std::min(std::min(u,1-u),std::min(v,1-v))<.012f){valid=false;break;}
                if(owner(p)!=i)++changed;
                if(cells[p].subjectMask&(uint32_t(1)<<i))++objectCells;
                loss+=std::max(0.f,cells[p].p[0].score-q->score);
            }
            if(!valid||changed==0)continue;
            int comparable=0,agree=0,veryBad=0,ownedBorder=0,missingBorder=0;double delta=0;
            for(int p:border){
                const auto* a=sample(p,i);int old=owner(p);
                if(old==i){++ownedBorder;continue;}
                const auto* b=sample(p,old);
                if(!a||!b){++missingBorder;continue;}
                // Check the surrounding static material, not pixels
                // deliberately covered by any detected subject.
                if(cells[p].subjectMask)continue;
                float d=subjectDifference(a->color,b->color);
                ++comparable;delta+=d;if(d<28)++agree;if(d>65)++veryBad;
            }
            if(comparable<4&&ownedBorder<.8f*border.size())continue;
            if(comparable&&(agree<.65f*comparable||veryBad>.12f*comparable))continue;
            if(missingBorder>.12f*border.size())continue;
            // A real difference inside a currently cut subject confirms
            // the other source is not merely a missed duplicate detection.
            int evidence=0,disagree=0;
            for(int k:subjects[g])if(projected[k].cut){
                int j=out.boxes[k].frame;if(i==j)continue;
                for(int p:projected[k].region){
                    if(groups.at<int>(p/w,p%w)!=g)continue;
                    if(!(cells[p].subjectMask&(uint32_t(1)<<j)))continue;
                    const auto* a=sample(p,i);const auto* b=sample(p,j);if(!a||!b)continue;
                    ++evidence;if(subjectDifference(a->color,b->color)>20)++disagree;
                }
            }
            if(!objects&&(evidence<3||disagree<.20f*evidence))continue;
            // First prefer real unobstructed background; otherwise keep
            // the smallest complete set of subjects. Favor the original
            // source geometry and a well-correlated perimeter on ties.
            float quality=(objects?0.f:10.f)-3.f*objectCells/area
                -float(loss/area)-.025f*float(delta/std::max(1,comparable))-.35f*float(changed)/area;
            if(quality>merit){best=i;merit=quality;remaining=objects;bestAgreement=comparable?float(agree)/comparable:1.f;}
        }
        if(best>=0&&out.changedCells+area<=15000){
            decision.source=best;decision.remaining=remaining;decision.borderAgreement=bestAgreement;
            decision.reason=remaining?"keep_complete_subjects":"prefer_unobstructed_background";
            for(int p:region){
                out.labels.at<short>(p/w+first,p%w)=short(best);
                if(owner(p)!=best){++decision.changed;++out.changedCells;}
            }
            if(remaining)++out.keptRegions;else ++out.cleanRegions;
        }
        out.decisions.push_back(decision);
    }

    // Whole-group selection is intentionally conservative. Different capture
    // times can cause unrelated rectangles to overlap transitively; requiring
    // one frame to cover all of them needlessly rejects good local solutions.
    // Resolve only the still-cut subjects. A candidate absorbs *visible*
    // fragments it would otherwise sever, and the entire footprint of any
    // complete subject it introduces. This closure is source-specific, not
    // the union of all detections in every source.
    auto currentOwner=[&](int p){
        int chosen=out.labels.at<short>(p/w+first,p%w);
        return chosen>=0?chosen:owner(p);
    };
    auto neighbors=[&](int p){
        int y=p/w,x=p%w;
        return std::array<int,4>{y*w+wrap(x-1),y*w+wrap(x+1),std::max(0,y-1)*w+x,std::min(rows-1,y+1)*w+x};
    };
    auto isCut=[&](int k,const auto& getOwner,int* visibleCount=nullptr){
        const auto& q=projected[k];const auto& b=out.boxes[k];
        int visible=0;bool adjacent=false;
        for(int p:q.core)if(getOwner(p)==b.frame)++visible;
        if(visible&&(b.clipped||b.cropClipped)){
            for(int p:q.region)if(getOwner(p)==b.frame){
                for(int t:neighbors(p))if(getOwner(t)>=0&&getOwner(t)!=b.frame){adjacent=true;break;}
                if(adjacent)break;
            }
        }
        if(visibleCount)*visibleCount=visible;
        return visible>0&&(visible+1<q.covered||adjacent);
    };
    std::vector<int> pending;
    for(int k=0;k<int(projected.size());++k)if(projected[k].cut)pending.push_back(k);
    std::sort(pending.begin(),pending.end(),[&](int a,int b){return projected[a].visible>projected[b].visible;});
    // Each accepted patch must strictly decrease the number of cut
    // detections and may not create a new one. The loop is bounded.
    for(int pass=0;pass<2;++pass){
        bool improved=false;
        for(int k:pending){
            if(!isCut(k,currentOwner))continue;
            const auto& seed=projected[k];int original=out.boxes[k].frame;
            SubjectDecision decision;decision.method="visible_fragment_closure";decision.seedBox=k;
            decision.reason="no_safe_local_source";decision.partial=1;decision.subjects=1;
            std::vector<char> before(projected.size(),0);
            for(int l=0;l<int(projected.size());++l)before[l]=isCut(l,currentOwner);
            std::vector<int> bestRegion;int best=-1,bestResolved=0,bestObjects=0;float bestMerit=-1e9f,bestAgreement=0;
            for(int i=0;i<n;++i){
                if(!inferredFrames[i])continue;
                // Cheap rejection before attempting closure.
                bool possible=true;
                for(int p:seed.core)if(currentOwner(p)==original||i==original){
                    const auto* q=sample(p,i);if(!q||q->score<.018f||cells[p].p[0].score-q->score>.30f){possible=false;break;}
                }
                if(!possible){++decision.coverageRejected;continue;}
                std::vector<uchar> patch(rows*w,0);
                std::vector<int> region;region.reserve(seed.region.size()*2);
                auto add=[&](int p){if(!patch[p]){patch[p]=1;region.push_back(p);}};
                for(int p:seed.region)if(i==original||currentOwner(p)==original)add(p);
                if(region.empty())continue;
                bool bad=false,closed=false;std::vector<char> absorbed(projected.size(),0);
                // Include a complete detected subject in the chosen photo
                // whenever the patch intersects its core. For other photos
                // absorb only their currently visible portion, not the
                // hidden projections of people who have since moved away.
                for(int it=0;it<12;++it){
                    size_t old=region.size();
                    for(int l=0;l<int(projected.size());++l){
                        if(absorbed[l])continue;
                        const auto& b=out.boxes[l];const auto& pr=projected[l];
                        bool intersects=false;
                        for(int p:pr.core)if(patch[p]&&(b.frame==i||currentOwner(p)==b.frame)){intersects=true;break;}
                        if(!intersects)continue;
                        if(b.frame==i&&(b.clipped||b.cropClipped)){bad=true;break;}
                        absorbed[l]=1;
                        for(int p:pr.region)if(b.frame==i||currentOwner(p)==b.frame)add(p);
                    }
                    if(bad||region.size()>6000)break;
                    if(region.size()==old){closed=true;break;}
                }
                if(bad||!closed){++decision.subjectRejected;continue;}
                int changed=0,objects=0,objectCells=0;double loss=0;
                for(int l=0;l<int(projected.size());++l)if(absorbed[l]&&out.boxes[l].frame==i)++objects;
                for(int p:region){
                    const auto* q=sample(p,i);
                    if(!q||q->score<.018f||cells[p].p[0].score-q->score>.30f){possible=false;break;}
                    float u=q->source.x*frames[i].invW,v=q->source.y*frames[i].invH;
                    if(std::min(std::min(u,1-u),std::min(v,1-v))<.012f){possible=false;break;}
                    // Do not overwrite already validated subject-patch
                    // ownership with a different frame.
                    int forced=out.labels.at<short>(p/w+first,p%w);
                    if(forced>=0&&forced!=i){possible=false;break;}
                    changed+=currentOwner(p)!=i;
                    objectCells+=(cells[p].subjectMask&(uint32_t(1)<<i))!=0;
                    loss+=std::max(0.f,cells[p].p[0].score-q->score);
                }
                if(!possible||!changed||out.changedCells+changed>15000){++decision.coverageRejected;continue;}
                auto afterOwner=[&](int p){return patch[p]?i:currentOwner(p);};
                int resolved=0;bool introduced=false;
                for(int l=0;l<int(projected.size());++l){
                    bool after=isCut(l,afterOwner);
                    if(before[l]&&!after)++resolved;
                    if(!before[l]&&after){introduced=true;break;}
                }
                if(introduced||!resolved||isCut(k,afterOwner)){++decision.subjectRejected;continue;}
                // Retain the same perimeter checks used for whole groups.
                // Only static material is compared, and no new sampling
                // coordinates are introduced.
                int comparable=0,agree=0,veryBad=0,ownedBorder=0,missingBorder=0,borderCount=0;double delta=0;
                for(int p:region){
                    bool edge=false;for(int t:neighbors(p))if(!patch[t]){edge=true;break;}
                    if(!edge)continue;++borderCount;
                    int old=currentOwner(p);if(old==i){++ownedBorder;continue;}
                    const auto* a=sample(p,i);const auto* b=sample(p,old);
                    if(!a||!b){++missingBorder;continue;}
                    if(cells[p].subjectMask)continue;
                    float d=subjectDifference(a->color,b->color);++comparable;delta+=d;
                    if(d<28)++agree;if(d>65)++veryBad;
                }
                if(!borderCount||(comparable<4&&ownedBorder<.8f*borderCount)
                    ||(comparable&&(agree<.65f*comparable||veryBad>.12f*comparable))
                    ||missingBorder>.12f*borderCount){++decision.borderRejected;continue;}
                int evidence=0,disagree=0;
                if(i!=original){
                    for(int p:seed.core)if(currentOwner(p)==original){
                        const auto* a=sample(p,i);const auto* b=sample(p,original);
                        if(!a||!b)continue;++evidence;
                        if(subjectDifference(a->color,b->color)>20)++disagree;
                    }
                }
                if(!objects&&(evidence<3||disagree<.20f*evidence)){++decision.evidenceRejected;continue;}
                float agreement=comparable?float(agree)/comparable:1.f;
                float merit=5.f*resolved+(objects?0.f:10.f)-3.f*objectCells/region.size()
                    -float(loss/region.size())-.025f*float(delta/std::max(1,comparable))-.35f*float(changed)/region.size();
                if(merit>bestMerit){bestMerit=merit;best=i;bestRegion=std::move(region);
                    bestResolved=resolved;bestObjects=objects;bestAgreement=agreement;}
            }
            if(best>=0){
                int minX=w,minY=h,maxX=-1,maxY=-1;
                decision.source=best;decision.cells=int(bestRegion.size());decision.resolved=bestResolved;
                decision.remaining=bestObjects;decision.borderAgreement=bestAgreement;
                decision.reason=bestObjects?"local_keep_complete_subjects":"local_prefer_unobstructed_background";
                for(int p:bestRegion){
                    if(currentOwner(p)!=best){++decision.changed;++out.changedCells;}
                    int x=p%w,y=p/w+first;
                    out.labels.at<short>(y,x)=short(best);
                    minX=std::min(minX,x);minY=std::min(minY,y);maxX=std::max(maxX,x);maxY=std::max(maxY,y);
                }
                decision.bounds=Rect(minX,minY,maxX-minX+1,maxY-minY+1);
                if(bestObjects)++out.keptRegions;else ++out.cleanRegions;
                improved=true;
            }
            out.decisions.push_back(decision);
        }
        if(!improved)break;
    }
    // Edge-to-edge captures can contain one complete person and the
    // cropped fragment of another in overlapping detection rectangles.
    // The full-group closure above then rejects BOTH possible sources.
    // Protect the complete detection's core and replace only the exclusive
    // cropped fragment with a verified, genuinely covered clean source.
    // Never move geometry, invent missing pixels, or overwrite an accepted patch.
    for(int k:pending){
        const auto& seed=projected[k];const auto& box=out.boxes[k];int original=box.frame;
        if(!box.clipped||!isCut(k,currentOwner)||frames[original].target<9||frames[original].target>18)continue;
        std::vector<uchar> protectedCore(rows*w,0),inSeed(rows*w,0);
        for(int p:seed.core)inSeed[p]=1;
        std::vector<int> complete;
        for(int l=0;l<int(projected.size());++l){
            const auto& q=out.boxes[l];if(l==k||q.frame!=original||q.clipped||q.cropClipped)continue;
            bool touches=false;for(int p:projected[l].core)if(inSeed[p]){touches=true;break;}
            if(!touches)continue;
            complete.push_back(l);
            for(int p:projected[l].core)protectedCore[p]=1;
        }
        if(complete.empty())continue;
        int visible=0,exclusive=0;
        for(int p:seed.core)if(currentOwner(p)==original){++visible;if(!protectedCore[p])++exclusive;}
        if(exclusive<5||exclusive<.65f*visible)continue;
        SubjectDecision decision;decision.method="narrow_clipped_fragment";decision.seedBox=k;
        decision.reason="no_safe_exclusive_background";decision.partial=1;decision.subjects=1;
        int best=-1;float bestMerit=-1e9f;std::vector<int> bestPatch,bestProtect;
        for(int i=0;i<n;++i){
            if(i==original||!inferredFrames[i])continue;
            int ta=frames[original].target,tb=frames[i].target;
            if(tb<9||tb>18||(std::abs(ta-tb)!=1&&std::abs(ta-tb)!=9))continue;
            bool narrow=false;
            for(const auto& q:local.pairs)if(((q.a==original&&q.b==i)||(q.a==i&&q.b==original))&&q.accepted<3)narrow=true;
            if(!narrow)continue;
            auto safe=[&](int p){
                const auto* q=sample(p,i);
                if(!q||q->score<=0.f||(cells[p].subjectMask&(uint32_t(1)<<i)))return false;
                int forced=out.labels.at<short>(p/w+first,p%w);
                if(forced>=0&&forced!=i)return false;
                // A real projected sample is sufficient in the tiny
                // overlap, not the full rectangular margin of a wide view.
                return q->source.x>=1.f&&q->source.y>=1.f&&
                    q->source.x*frames[i].invW<1.f-frames[i].invW&&
                    q->source.y*frames[i].invH<1.f-frames[i].invH;
            };
            bool valid=true;int evidence=0,disagree=0;
            for(int p:seed.core)if(currentOwner(p)==original&&!protectedCore[p]){
                const auto* a=sample(p,i);const auto* b=sample(p,original);
                if(!safe(p)||!a||!b){valid=false;break;}
                ++evidence;if(subjectDifference(a->color,b->color)>20)++disagree;
            }
            if(!valid||evidence<5||disagree<.25f*evidence){++decision.coverageRejected;continue;}
            std::vector<uchar> patch(rows*w,0),keep(rows*w,0);
            std::vector<int> region,protect;
            for(int p:seed.region)if(!protectedCore[p]&&currentOwner(p)==original&&safe(p)){
                patch[p]=1;region.push_back(p);
            }
            // Restore the few missing pixels of the complete detection
            // only from its own source and only if truly covered.
            for(int l:complete)for(int p:projected[l].core)if(currentOwner(p)!=original&&!keep[p]){
                const auto* q=sample(p,original);
                int forced=out.labels.at<short>(p/w+first,p%w);
                if(!q||(forced>=0&&forced!=original)){valid=false;break;}
                keep[p]=1;protect.push_back(p);
            }
            if(!valid)continue;
            auto after=[&](int p){return keep[p]?original:(patch[p]?i:currentOwner(p));};
            for(int l=0;l<int(projected.size());++l)if(l!=k){
                if(!isCut(l,currentOwner)&&isCut(l,after)){valid=false;break;}
            }
            // A replacement may not leave a newly cut complete person.
            for(int l:complete)if(isCut(l,after))valid=false;
            if(!valid){++decision.subjectRejected;continue;}
            int comparable=0,agree=0,missing=0,owned=0,borders=0;
            for(int p:region){
                bool edge=false;for(int t:neighbors(p))if(!patch[t]){edge=true;break;}
                if(!edge||cells[p].subjectMask)continue;
                ++borders;int old=currentOwner(p);
                if(old==i){++owned;continue;}
                const auto* a=sample(p,i);const auto* b=sample(p,old);
                if(!a||!b){++missing;continue;}
                ++comparable;if(subjectDifference(a->color,b->color)<28)++agree;
            }
            if(comparable<4||agree<.65f*comparable||missing>.15f*borders){
                ++decision.borderRejected;continue;
            }
            float merit=float(agree)/comparable+.005f*evidence;
            if(merit>bestMerit){best=i;bestMerit=merit;bestPatch=std::move(region);bestProtect=std::move(protect);
                decision.borderAgreement=float(agree)/comparable;}
        }
        if(best>=0&&out.changedCells+bestPatch.size()+bestProtect.size()<=15000){
            decision.source=best;decision.reason="exclusive_clipped_fragment_background";
            decision.remaining=int(complete.size());decision.cells=int(bestPatch.size()+bestProtect.size());
            int minX=w,minY=h,maxX=-1,maxY=-1;
            auto assign=[&](int p,int id){
                if(currentOwner(p)!=id){++decision.changed;++out.changedCells;}
                int x=p%w,y=p/w+first;out.labels.at<short>(y,x)=short(id);
                minX=std::min(minX,x);minY=std::min(minY,y);maxX=std::max(maxX,x);maxY=std::max(maxY,y);
            };
            for(int p:bestPatch)assign(p,best);
            for(int p:bestProtect)assign(p,original);
            decision.bounds=Rect(minX,minY,maxX-minX+1,maxY-minY+1);
            decision.resolved=int(complete.size());++out.keptRegions;
        }
        out.decisions.push_back(decision);
    }
    // Last resort for genuine cut detections: resolve silhouettes, rather
    // than requiring overlapping bounding rectangles to share one owner.
    // Complete people are kept from one photograph. Clipped people can
    // instead be removed using clean observed background, or explicitly
    // marked for local, masked AI fill if no clean photograph covers them.
    std::vector<std::vector<int>> silhouettes(projected.size());
    std::vector<uchar> segmented(projected.size(),0);
    for(int k=0;k<int(projected.size());++k){
        const auto& box=out.boxes[k];
        if(box.kind!=0||projected[k].visible<=0)continue;
        auto shape=subjectSilhouette(frames[box.frame],box);
        if(shape.mask.empty())continue;
        for(int p:projected[k].region){
            const auto* q=sample(p,box.frame);
            if(q&&shape.contains(q->source))silhouettes[k].push_back(p);
        }
        if(silhouettes[k].size()>=5)segmented[k]=1;
    }
    Mat keepOwner(rows,w,CV_16S,Scalar(-1));
    // Existing full subjects get first refusal on their measured foreground.
    for(int k=0;k<int(projected.size());++k){
        const auto& box=out.boxes[k];
        if(box.kind!=0||box.clipped||box.cropClipped||!segmented[k])continue;
        for(int p:silhouettes[k])if(currentOwner(p)==box.frame)keepOwner.at<short>(p/w,p%w)=short(box.frame);
    }
    for(int k:pending){
        const auto& box=out.boxes[k];int id=box.frame;
        if(box.kind!=0||box.clipped||box.cropClipped||!segmented[k]||!isCut(k,currentOwner))continue;
        int visible=0,missing=0;bool valid=true;
        for(int p:silhouettes[k]){
            if(currentOwner(p)==id)++visible;else ++missing;
            int forced=out.labels.at<short>(p/w+first,p%w),kept=keepOwner.at<short>(p/w,p%w);
            const auto* q=sample(p,id);
            if(!q||(forced>=0&&forced!=id)||(kept>=0&&kept!=id)){valid=false;break;}
        }
        if(!valid||!missing||visible<3||visible<.30f*silhouettes[k].size())continue;
        // No candidate is required to cover the surrounding rectangles:
        // the entire foreground itself is available in this photograph.
        for(int p:silhouettes[k]){
            if(currentOwner(p)!=id)++out.changedCells;
            out.labels.at<short>(p/w+first,p%w)=short(id);
            keepOwner.at<short>(p/w,p%w)=short(id);
        }
        ++out.silhouetteKept;
    }
    out.sceneRepair=Mat(h,w,CV_16S,Scalar(-1));
    // Bound synthetic repairs to genuinely visible cut-off foreground.
    // Nearby complete silhouettes are protected, even if their boxes overlap.
    for(int k:pending){
        const auto& box=out.boxes[k];int id=box.frame;
        if(box.kind!=0||!box.clipped||!segmented[k]||!isCut(k,currentOwner))continue;
        std::vector<int> region;
        for(int p:silhouettes[k]){
            if(currentOwner(p)!=id)continue;
            bool protectedPixel=keepOwner.at<short>(p/w,p%w)>=0;
            for(int t:neighbors(p))if(keepOwner.at<short>(t/w,t%w)>=0)protectedPixel=true;
            if(!protectedPixel)region.push_back(p);
        }
        if(region.size()<5||region.size()>500||out.sceneRepairCells+int(region.size())>1300)continue;
        int best=-1,bestCovered=0;float bestAgreement=0;
        for(int i=0;i<n;++i)if(i!=id&&inferredFrames[i]){
            int covered=0,evidence=0,changed=0,compared=0,agree=0;
            for(int p:region){
                const auto* a=sample(p,i);const auto* b=sample(p,id);
                int forced=out.labels.at<short>(p/w+first,p%w);
                if(!a||!b||a->score<=0||(cells[p].subjectMask&(uint32_t(1)<<i))||(forced>=0&&forced!=i))continue;
                ++covered;++evidence;if(subjectDifference(a->color,b->color)>20)++changed;
                for(int t:neighbors(p)){
                    if(cells[t].subjectMask)continue;
                    const auto* u=sample(t,i);const auto* v=sample(t,id);
                    if(u&&v){++compared;if(subjectDifference(u->color,v->color)<30)++agree;}
                }
            }
            if(covered<3||evidence<3||changed<.20f*evidence)continue;
            if(compared>=4&&agree<.55f*compared)continue;
            float quality=compared?float(agree)/compared:0.f;
            if(covered>bestCovered||(covered==bestCovered&&quality>bestAgreement)){best=i;bestCovered=covered;bestAgreement=quality;}
        }
        int replaced=0,masked=0;
        for(int p:region){
            // Prefer real, unoccluded data. Do not use boundary samples
            // from a different detected person, or invalidate a kept subject.
            const auto* q=best>=0?sample(p,best):nullptr;
            int forced=out.labels.at<short>(p/w+first,p%w);
            if(q&&q->score>0&&!(cells[p].subjectMask&(uint32_t(1)<<best))&&(forced<0||forced==best)){
                out.labels.at<short>(p/w+first,p%w)=short(best);++replaced;++out.changedCells;
            }else if(forced<0||forced==id){
                out.sceneRepair.at<short>(p/w+first,p%w)=short(id);++masked;
            }
        }
        if(replaced||masked){
            ++out.silhouetteRemoved;out.sceneRepairCells+=masked;
            SubjectDecision d;d.seedBox=k;d.source=best;d.changed=replaced;d.cells=int(region.size());
            d.method="silhouette_fragment";d.reason=masked?"clean_background_and_masked_scene_fill":"clean_background_silhouette";
            d.borderAgreement=bestAgreement;out.decisions.push_back(d);
        }
    }
    for(int k=0;k<int(projected.size());++k)
        out.boxes[k].cutAfter=isCut(k,currentOwner,&out.boxes[k].visibleAfter);
    out.status="complete";
    report("OpenCV: "+std::to_string(out.cleanRegions)+" background regions, "+std::to_string(out.keptRegions)+" complete-subject regions");
    return out;
}
