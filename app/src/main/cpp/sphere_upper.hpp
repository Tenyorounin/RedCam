// Reuse the ground shared point/line-track optimizer, but fit residual
// corrections in separate local upper-plane charts of the established sphere.
// A cloud, distant facade and nearby roof are not one physical plane.
#pragma once
namespace upper {
using namespace cv;
using ground::Segment;
struct Region {
    int source=-1;
    Matx33d inverse=Matx33d::eye();
    Mat support;
    Point2d center;
    int points=0,held=0,lines=0,neighbors=0;
    double pointBefore=0,pointAfter=0;
    double seamBefore=0,seamAfter=0;
    int seamPatches=0,seams=0;
    std::string reason="not_checked";
};
struct Plan {
    int side=-1; // -1 upper, +1 lower; the same physical-plane chart
    bool accepted=false;
    std::string diagnostics="{\"applied\":false}";
    long long rendered=0;
    std::vector<Region> regions;
};
inline Point2d chart(const Vec3f& ray,int side){
    return {ray[0]/(side*ray[1]),ray[2]/(side*ray[1])};
}
inline Point2f spherical(Point2d p,int side){
    const double theta=std::atan(norm(p))*localH/CV_PI;
    return {float((std::atan2(p.x,p.y)+CV_PI)*localW/(2*CV_PI)-.5),
        float((side<0?theta:localH-theta)-.5)};
}
inline float wrap(float d){while(d>localW/2)d-=localW;while(d< -localW/2)d+=localW;return d;}
inline bool baseline(const std::vector<Frame>& frames,const LocalAlignment& local,
        const ceiling::Plan& previous,int i,float u,float v,Sample& p){
    float sx,sy,score;
    if(!projectLocal(frames[i],i,local,localRay(u,v),u,v,sx,sy,score))return false;
    p={i,sx,sy,score};ceiling::refine(previous,frames,local,u,v,p);return true;
}
// Invert the exact existing compositor mapping, including accepted local
// and roof offsets. Match observations must live in that mapping, not just
// in the sensor-estimated pose. Verify the resulting source pixel.
static bool sourceChart(const std::vector<Frame>& frames,const LocalAlignment& local,
        const ceiling::Plan& previous,const std::vector<Matx33f>& inv,int i,Point2d pixel,Point2d& q,int side){
    Vec3f ray=inv[i]*Vec3f(float(pixel.x),float(pixel.y),1.f);
    float len=float(norm(ray));if(len<1e-8f||side*ray[1]/len<=.30f)return false;
    auto uv=spherical(chart(ray,side),side);Sample p;
    for(int k=0;k<6;++k){
        if(!baseline(frames,local,previous,i,uv.x,uv.y,p))return false;
        Point2d e(pixel.x-p.x,pixel.y-p.y);
        if(norm(e)<1.2){q=chart(localRay(uv.x,uv.y),side);return norm(q)<3.05;}
        Sample a,b;
        if(!baseline(frames,local,previous,i,uv.x+.5f,uv.y,a)||!baseline(frames,local,previous,i,uv.x,uv.y+.5f,b))return false;
        double ax=2*(a.x-p.x),ay=2*(a.y-p.y),bx=2*(b.x-p.x),by=2*(b.y-p.y),det=ax*by-ay*bx;
        if(std::abs(det)<1e-5)return false;
        double dx=(by*e.x-bx*e.y)/det,dy=(ax*e.y-ay*e.x)/det;
        if(!std::isfinite(dx)||!std::isfinite(dy)||std::hypot(dx,dy)>18)return false;
        uv.x+=float(dx);uv.y+=float(dy);
        if(uv.y<0||uv.y>=localH||(side<0?uv.y>localH*.41f:uv.y<localH*.59f))return false;
    }
    return false;
}
inline float supportWeight(const Region& r,Point2d p){
    float gx=pole::chartCenter+pole::chartScale*float(p.x),gy=pole::chartCenter+pole::chartScale*float(p.y);
    int x=int(gx),y=int(gy);
    if(r.support.empty()||gx<0||gy<0||x>=pole::grid-1||y>=pole::grid-1)return 0;
    float fx=gx-x,fy=gy-y;
    return smooth((1-fy)*((1-fx)*r.support.at<float>(y,x)+fx*r.support.at<float>(y,x+1))+
        fy*((1-fx)*r.support.at<float>(y+1,x)+fx*r.support.at<float>(y+1,x+1)));
}
inline bool refineRegion(const Region& r,const std::vector<Frame>& frames,const LocalAlignment& local,
        const ceiling::Plan& previous,const Vec3f& ray,float u,float v,Sample& p,int side){
    if(side*ray[1]<=.30f||r.source!=p.index)return false;
    Point2d c=chart(ray,side);float w=supportWeight(r,c);if(w<.001f)return false;
    Point2d q=ground::tracks::mapped(r.inverse,c);
    if(!std::isfinite(q.x)||!std::isfinite(q.y)||norm(q-c)>.10)return false;
    // Move only within the verified plane, not the whole photograph.
    auto uv=spherical(q,side);float du=wrap(uv.x-u),dv=uv.y-v;
    if(std::abs(du)>12||std::abs(dv)>9)return false;
    du*=w;dv*=w;if(std::abs(du)+std::abs(dv)<.03f)return false;
    Sample shifted;
    if(!baseline(frames,local,previous,p.index,u+du,v+dv,shifted))return false;
    p.x=shifted.x;p.y=shifted.y;return true;
}
inline bool refine(const Plan& plan,const std::vector<Frame>& frames,const LocalAlignment& local,
        const ceiling::Plan& previous,const Vec3f& ray,float u,float v,Sample& p){
    for(const auto& r:plan.regions)if(r.source==p.index&&refineRegion(r,frames,local,previous,ray,u,v,p,plan.side))return true;
    return false;
}
struct Observation {
    int a=-1,b=-1;
    std::vector<Point2d> pa,pb;
    std::vector<std::pair<Segment,Segment>> lines;
};
static Mat supportMask(const std::vector<Point2d>& points){
    std::vector<Point2f> p;for(auto q:points)if(norm(q)<3.05)p.emplace_back(q);
    std::vector<Point2f> hull;if(p.size()<6)return {};convexHull(p,hull);
    if(hull.size()<3||contourArea(hull)<.0015)return {};
    std::vector<Point> poly;for(auto q:hull)poly.emplace_back(cvRound(pole::chartCenter+q.x*pole::chartScale),cvRound(pole::chartCenter+q.y*pole::chartScale));
    Mat mask=Mat::zeros(pole::grid,pole::grid,CV_8U),out;fillConvexPoly(mask,poly,Scalar(255));
    // Modest margin around real observations for a smooth continuous seam.
    // No extension between distant surfaces.
    dilate(mask,mask,getStructuringElement(MORPH_ELLIPSE,Size(9,9)));
    distanceTransform(mask,out,DIST_L2,3);out/=4.f;return out;
}
struct SeamPatch {int a,b;Point2f uv;};
static double gradientCorrelation(const float (&a)[7][7],const float (&b)[7][7]){
    double aa=0,bb=0,ab=0;
    for(int y=0;y<6;++y)for(int x=0;x<6;++x){
        double ax=a[y][x+1]-a[y][x],ay=a[y+1][x]-a[y][x],bx=b[y][x+1]-b[y][x],by=b[y+1][x]-b[y][x];
        aa+=ax*ax+ay*ay;bb+=bx*bx+by*by;ab+=ax*bx+ay*by;
    }
    if(aa<72*2.25||bb<72*2.25)return -2;
    return ab/std::sqrt(aa*bb);
}
// A separate check of actual overlap texture, not the feature/line
// residuals used to fit the transform. Re-evaluate with accepted regions
// present so independent candidates cannot undo one another.
static bool checkSeams(Region& r,const Plan& accepted,const std::vector<SeamPatch>& patches,
        const std::vector<Frame>& frames,const LocalAlignment& local,const ceiling::Plan& previous){
    struct Stats{double before=0,after=0;int n=0,better=0,worse=0;};
    std::map<int,Stats> stats;
    for(const auto& p:patches){
        if(p.a!=r.source&&p.b!=r.source)continue;
        if(supportWeight(r,chart(localRay(p.uv.x,p.uv.y),accepted.side))<.2f)continue;
        float v[4][7][7];bool valid=true,changed=false;
        for(int yy=0;yy<7&&valid;++yy)for(int xx=0;xx<7&&valid;++xx){
            float u=p.uv.x+2*(xx-3),y=p.uv.y+2*(yy-3);auto ray=localRay(u,y);
            for(int k=0;k<2;++k){
                int id=k?p.b:p.a;Sample old;
                if(!baseline(frames,local,previous,id,u,y,old)){valid=false;break;}
                refine(accepted,frames,local,previous,ray,u,y,old);
                Sample now=old;changed|=refineRegion(r,frames,local,previous,ray,u,y,now,accepted.side);
                v[k][yy][xx]=luminance(color(frames[id],old));v[k+2][yy][xx]=luminance(color(frames[id],now));
            }
        }
        if(!valid||!changed)continue;
        double a=gradientCorrelation(v[0],v[1]),b=gradientCorrelation(v[2],v[3]);
        if(a< -1.5)continue;if(b< -1.5)b=-1.;
        auto& s=stats[p.a==r.source?p.b:p.a];
        s.before+=a;s.after+=b;++s.n;s.better+=b-a>.055;s.worse+=a>.60&&b-a<-.12;
    }
    int n=0,better=0,worse=0,positive=0;double bef=0,aft=0;bool regressed=false;
    for(auto& item:stats){const auto& s=item.second;
        if(s.n>=3&&(s.after-s.before)<-.06*s.n)regressed=true;
        n+=s.n;better+=s.better;worse+=s.worse;bef+=s.before;aft+=s.after;
        positive+=s.n>=3&&s.after-s.before>.045*s.n;
    }
    r.seamPatches=n;r.seams=positive;r.seamBefore=n?bef/n:0;r.seamAfter=n?aft/n:0;
    r.reason=regressed?"neighbor_regression":n<6?"insufficient_textured_seam_patches":
        worse>1?"established_structure_regression":better<3||positive<1||r.seamAfter-r.seamBefore<=.055?"insufficient_seam_improvement":"validated";
    return r.reason=="validated";
}
static Plan validate(const pole::Proposal& proposal,const std::vector<Frame>& frames,const LocalAlignment& local,
                     const Mat& labels,const ceiling::Plan& previous,const std::function<void(const std::string&)>& report,int side=-1){
    using namespace ground::tracks;
    Plan out;out.side=side;
    auto movable=[&](int index){int target=frames[index].target;return side<0?target>=19:target>=1&&target<=8;};
    if(labels.empty()||proposal.evidence.empty())return out;
    report(side<0?"OpenCV: fitting separate verified upper surfaces in the existing projection":"OpenCV: fitting separate verified lower surfaces in the existing projection");
    const int n=int(frames.size());
    std::vector<Matx33f> inv;for(auto& f:frames)inv.push_back(f.projection.inv());
    // Merge rectified and verified feature evidence by actual frame pair,
    // keeping unique original observations and matching line identities.
    std::map<std::pair<int,int>,Observation> obs;
    for(const auto& e:proposal.evidence){
        auto& o=obs[{e.a,e.b}];o.a=e.a;o.b=e.b;
        for(size_t k=0;k<e.pa.size();++k){
            Point2d a,b;
            if(!sourceChart(frames,local,previous,inv,e.a,e.pa[k],a,side)||!sourceChart(frames,local,previous,inv,e.b,e.pb[k],b,side)||norm(a-b)>.12)continue;
            bool duplicate=false;for(size_t j=0;j<o.pa.size();++j)if(norm(a-o.pa[j])<.0025&&norm(b-o.pb[j])<.003){duplicate=true;break;}
            if(!duplicate){o.pa.push_back(a);o.pb.push_back(b);}
        }
        for(auto l:e.lines){
            Segment a,b;
            if(!sourceChart(frames,local,previous,inv,e.a,l.first.a,a.a,side)||!sourceChart(frames,local,previous,inv,e.a,l.first.b,a.b,side)||
               !sourceChart(frames,local,previous,inv,e.b,l.second.a,b.a,side)||!sourceChart(frames,local,previous,inv,e.b,l.second.b,b.b,side))continue;
            Point2d u=a.b-a.a,v=b.b-b.a;if(norm(u)<.025||norm(v)<.025||std::abs(u.dot(v)/(norm(u)*norm(v)))<.97)continue;
            if(norm((a.a+a.b-b.a-b.b)*.5)>.30)continue;
            bool dup=false;for(auto k:o.lines)if(norm((k.first.a+k.first.b-a.a-a.b)*.5)<.018&&
                std::abs((k.first.b-k.first.a).dot(u)/(norm(k.first.b-k.first.a)*norm(u)))>.985){dup=true;break;}
            if(!dup)o.lines.push_back({a,b});
        }
    }
    std::vector<SeamPatch> patches;std::map<std::pair<int,int>,std::vector<Point2f>> cells;
    for(int y=side<0?2:int(std::ceil(labels.rows*.60f));y<(side<0?int(std::ceil(labels.rows*.40f)):labels.rows-2);++y)for(int x=0;x<labels.cols;++x){
        int a=labels.at<short>(y,x);
        for(int b:{int(labels.at<short>(y,(x+1)%labels.cols)),int(labels.at<short>(y+1,x))}){
            if(a<0||b<0||a==b||(!movable(a)&&!movable(b)))continue;
            cells[{std::min(a,b),std::max(a,b)}].emplace_back((x+.5f)*localW/labels.cols-.5f,(y+.5f)*localH/labels.rows-.5f);
        }
    }
    for(auto& e:cells){
        // Densely sample seams but cap cost. Spatially distinct centers
        // provide independent checks even in narrow roof overlap.
        size_t stride=std::max<size_t>(2,e.second.size()/150);
        for(size_t k=1;k<e.second.size();k+=stride)patches.push_back({e.first.first,e.first.second,e.second[k]});
    }
    std::vector<Region> candidates;int fitted=0,heldRejected=0;
    for(int i=0;i<n;++i){
        if(!movable(i))continue;
        // Cluster around real feature groups; nearby roof/panel lines
        // can share one fit, distant sky and walls cannot pull on it.
        std::vector<Point2d> centers;
        for(auto& item:obs){auto& o=item.second;if(o.a!=i&&o.b!=i)continue;
            auto& pts=o.a==i?o.pa:o.pb;if(pts.size()<8)continue;
            std::vector<double> xs,ys;for(auto p:pts){xs.push_back(p.x);ys.push_back(p.y);}
            Point2d c(ground::median(xs),ground::median(ys));
            bool close=false;for(auto q:centers)if(norm(q-c)<.22)close=true;
            if(!close)centers.push_back(c);
        }
        for(auto center:centers)for(double radius:{.42,.72}){
            std::vector<View> views(n);std::vector<Group> groups;std::vector<LineTrack> trainLines;
            std::vector<std::pair<Segment,Segment>> heldLines;std::vector<Point2d> support;
            std::vector<int> vars(n,-1);vars[i]=0;views[i].pivot=center;
            int total=0,neighbors=0;
            for(auto& item:obs){
                auto& o=item.second;if(o.a!=i&&o.b!=i)continue;
                int j=o.a==i?o.b:o.a;auto& p=o.a==i?o.pa:o.pb;auto& q=o.a==i?o.pb:o.pa;
                Group g;g.a=i;g.b=j;g.established=true;g.weight=1.;
                std::vector<double> dx,dy;
                for(size_t k=0;k<p.size();++k)if(norm(p[k]-center)<radius){dx.push_back(q[k].x-p[k].x);dy.push_back(q[k].y-p[k].y);}
                if(dx.size()<7)continue;
                Point2d d(ground::median(dx),ground::median(dy));
                // A locally coherent point set rather than an entire ring.
                for(size_t k=0;k<p.size();++k)if(norm(p[k]-center)<radius&&norm(q[k]-p[k]-d)<.028){
                    g.p.push_back(p[k]);g.q.push_back(q[k]);
                }
                if(g.p.size()<7)continue;
                sortGroup(g);total+=int(g.p.size());++neighbors;
                for(size_t k=0;k<g.p.size();++k)if(!heldPoint(g,k))support.push_back(g.q[k]);
                groups.push_back(g);
                int count=0;
                for(auto pair:o.lines){
                    Segment a=o.a==i?pair.first:pair.second,b=o.a==i?pair.second:pair.first;
                    if(norm((a.a+a.b)*.5-center)>radius||norm(a.a-center)>radius*1.35||norm(a.b-center)>radius*1.35)continue;
                    if(++count%3==0){heldLines.push_back({a,b});continue;}
                    int ai=int(views[i].lines.size()),bi=int(views[j].lines.size());
                    views[i].lines.push_back(a);views[j].lines.push_back(b);trainLines.push_back({{{i,ai},{j,bi}}});
                    support.push_back(b.a);support.push_back(b.b);
                    if(count>=12)break;
                }
            }
            if(total<15||trainLines.size()<2||neighbors<1||(neighbors==1&&heldLines.empty())||(frames[i].target==27&&neighbors<2))continue;
            Mat mask=supportMask(support);if(mask.empty())continue;
            auto matrices=optimize(views,groups,trainLines,vars,.35,false);
            Matx33d T=matrices[i];double scale;
            if(!bounded(T,views[i],scale)||scale<.90||scale>1.10)continue;
            ++fitted;
            double bef=0,aft=0;int held=0;bool damage=false;
            for(auto& g:groups){
                double b=0,a=0;int kcount=0;
                for(size_t k=0;k<g.p.size();++k)if(heldPoint(g,k)){
                    b+=norm(g.p[k]-g.q[k]);a+=norm(mapped(T,g.p[k])-g.q[k]);++kcount;
                }
                if(kcount>=2&&a>b+.005*kcount)damage=true;
                bef+=b;aft+=a;held+=kcount;
            }
            // Line checks are independent of the optimizer's training tracks.
            double lb=0,la=0;
            for(auto line:heldLines){lb+=lineError(line.first,line.second);la+=lineError(mapped(T,line.first),line.second);}
            if(!heldLines.empty()&&la>lb+.004*heldLines.size())damage=true;
            if(damage||held<5||bef/held<.0025||(bef-aft)/held<.0015||aft>bef*.83){++heldRejected;continue;}
            Region r;r.source=i;r.inverse=T.inv();r.support=mask;r.center=center;r.points=total;r.held=held;
            r.lines=int(trainLines.size());r.neighbors=neighbors;r.pointBefore=bef/held;r.pointAfter=aft/held;
            candidates.push_back(std::move(r));
        }
    }
    report("OpenCV: validating "+std::to_string(candidates.size())+(side<0?" independent upper surface hypotheses on actual seams":" independent lower surface hypotheses on actual seams"));
    // Independently test the entire local projective correction and smaller
    // versions of the same fitted transform. LightCycle's separate seam and
    // image-adjustment stages motivate validation in the actual compositor,
    // but these thresholds and the search are original UltraTone code.
    // The matrix is an affine plane correction (bottom row [0,0,1]).
    // Interpolating towards identity preserves its fixed point and avoids
    // inventing a second transform using the validation pixels.
    auto chooseStrength=[&](Region& candidate,const Plan& accepted)->bool{
        const Matx33d fitted=candidate.inverse;
        bool found=false;Region best;
        double bestScore=-1e20;
        for(double strength:{1.0,0.80,0.60,0.40,0.25}){
            Region test=candidate;
            test.inverse=Matx33d::eye()*(1.0-strength)+fitted*strength;
            // Never permit projective denominators or near-singular transforms.
            if(std::abs(determinant(test.inverse))<.35)continue;
            if(!checkSeams(test,accepted,patches,frames,local,previous))continue;
            const double gain=test.seamAfter-test.seamBefore;
            const double score=gain*std::sqrt(double(test.seamPatches));
            if(score>bestScore){bestScore=score;best=std::move(test);found=true;}
        }
        if(found)candidate=std::move(best);
        return found;
    };
    // Rank on changed seam patches, not on unaffected regions. Greedy
    // validation is repeated against the currently accepted composition.
    struct Ranked {Region r;double score;};
    std::vector<Ranked> ranked;int tested=0;
    std::ostringstream attempts;attempts<<"[";bool comma=false;
    for(auto r:candidates){
        ++tested;bool ok=chooseStrength(r,out);
        if(comma)attempts<<",";comma=true;
        attempts<<"{\"target\":"<<frames[r.source].target<<",\"center\":["<<r.center.x<<","<<r.center.y<<"],\"points\":"<<r.points
            <<",\"held\":"<<r.held<<",\"lines\":"<<r.lines<<",\"neighbors\":"<<r.neighbors<<",\"pointBefore\":"<<r.pointBefore
            <<",\"pointAfter\":"<<r.pointAfter<<",\"seamPatches\":"<<r.seamPatches<<",\"seamBefore\":"<<r.seamBefore
            <<",\"seamAfter\":"<<r.seamAfter<<",\"reason\":\""<<r.reason<<"\",\"passed\":"<<(ok?"true":"false")<<"}";
        if(ok)ranked.push_back({r,(r.seamAfter-r.seamBefore)*std::sqrt(double(r.seamPatches))});
    }
    attempts<<"]";
    std::sort(ranked.begin(),ranked.end(),[](const Ranked& a,const Ranked& b){return a.score>b.score;});
    for(auto x:ranked){
        // One coherent surface correction per source in this validation
        // build. More than one image can be accepted independently.
        bool used=false;for(auto& r:out.regions)if(r.source==x.r.source)used=true;
        if(!used&&chooseStrength(x.r,out))out.regions.push_back(x.r);
    }
    out.accepted=!out.regions.empty();
    std::ostringstream log;log<<"{\"applied\":"<<(out.accepted?"true":"false")
        <<",\"method\":\"shared_point_line_residual_on_local_surfaces\",\"evidencePairs\":"<<obs.size()
        <<",\"fittedRegions\":"<<fitted<<",\"heldOutRejected\":"<<heldRejected<<",\"testedRegions\":"<<tested
        <<",\"acceptedRegions\":"<<out.regions.size()<<",\"attempts\":"<<attempts.str()<<",\"regions\":[";
    for(size_t k=0;k<out.regions.size();++k){if(k)log<<",";const auto& r=out.regions[k];
        log<<"{\"target\":"<<frames[r.source].target<<",\"center\":["<<r.center.x<<","<<r.center.y<<"],\"points\":"<<r.points
            <<",\"lineTracks\":"<<r.lines<<",\"neighbors\":"<<r.neighbors<<",\"heldOutPoints\":"<<r.held
            <<",\"seamPatches\":"<<r.seamPatches<<",\"seamBefore\":"<<r.seamBefore<<",\"seamAfter\":"<<r.seamAfter<<",\"inverse\":[";
        for(int j=0;j<9;++j){if(j)log<<",";log<<r.inverse.val[j];}log<<"]}";
    }
    log<<"]}";out.diagnostics=log.str();
    report(out.accepted?"OpenCV: accepted "+std::to_string(out.regions.size())+(side<0?" independently validated upper surfaces":" independently validated lower surfaces"):(side<0?"OpenCV: no local upper correction passed validation; retaining prior geometry":"OpenCV: no local lower correction passed validation; retaining prior geometry"));
    return out;
}
} // namespace upper
