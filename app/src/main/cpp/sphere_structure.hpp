// Second-pass metric plane refinement. All measurements are made in the
// already solved ground plane, and all corrections are one homography per
// photograph. No mesh vertices, synthetic pixels, or coverage-driven scale.
#pragma once
namespace ground {
namespace structure {
constexpr int raster=1280;
constexpr double resolution=320., center=raster/2.;
struct LineSet {
    std::vector<Segment> lines;
    Mat mask;
    double angle=0, support=0;
    int family[2]={0,0};
    bool grid=false;
};
inline double angle90(double x) {
    while(x>=45)x-=90;
    while(x< -45)x+=90;
    return x;
}
inline double direction(const Segment& l) {
    Point2d d=l.b-l.a;return std::atan2(d.y,d.x)*180/CV_PI;
}
inline bool mapped(const Matx33d& h,const Segment& s,Segment& d) {
    return project(h,s.a,d.a)&&project(h,s.b,d.b);
}
static LineSet measure(const Mat& image,const Matx33d& plane) {
    LineSet out;
    const Matx33d rasterH(resolution,0,center,0,resolution,center,0,0,1);
    // This mask is the exact valid source footprint, eroded before detecting
    // lines so a black image border cannot be mistaken for a grout line.
    Mat gray,raw,warped,mask(image.size(),CV_8U,Scalar(255));
    cvtColor(image,gray,COLOR_BGR2GRAY);
    warpPerspective(gray,raw,Mat(rasterH*plane),Size(raster,raster),INTER_LINEAR);
    warpPerspective(mask,out.mask,Mat(rasterH*plane),Size(raster,raster),INTER_NEAREST);
    erode(out.mask,out.mask,getStructuringElement(MORPH_RECT,Size(17,17)));
    GaussianBlur(raw,warped,Size(0,0),.85);
    std::vector<Vec4f> found;
    createLineSegmentDetector(LSD_REFINE_STD)->detect(warped,found);
    auto valid=[&](Point2d p){
        int x=int(std::round(p.x)),y=int(std::round(p.y));
        return x>=0&&y>=0&&x<raster&&y<raster&&out.mask.at<uchar>(y,x);
    };
    std::vector<Segment> all;
    for(auto l:found){
        Point2d a(l[0],l[1]),b(l[2],l[3]);
        if(norm(a-b)<.085*resolution||!valid(a)||!valid(b)||!valid((a+b)*.5))continue;
        all.push_back({(a-Point2d(center,center))/resolution,(b-Point2d(center,center))/resolution});
    }
    std::sort(all.begin(),all.end(),[](const Segment& a,const Segment& b){return norm(a.b-a.a)>norm(b.b-b.a);});
    for(auto l:all){
        Point2d d=l.b-l.a;double len=norm(d);d*=1/len;Point2d n(-d.y,d.x);
        bool duplicate=false;
        for(auto q:out.lines){
            Point2d v=q.b-q.a;v*=1/std::max(1e-6,norm(v));
            Point2d shift=(q.a+q.b-l.a-l.b)*.5;
            if(std::abs(d.dot(v))>.997&&std::abs(n.dot(shift))<.012&&std::abs(d.dot(shift))<.065){duplicate=true;break;}
        }
        if(!duplicate)out.lines.push_back(l);
        if(out.lines.size()>=130)break;
    }
    double best=0,total=0;
    for(auto l:out.lines)total+=std::min(.45,norm(l.b-l.a));
    for(int a=-45;a<45;++a){
        double score=0;
        for(auto l:out.lines)score+=std::min(.45,norm(l.b-l.a))*std::max(0.,1.-std::abs(angle90(direction(l)-a))/8.);
        if(score>best){best=score;out.angle=a;}
    }
    double delta=0,weight=0;
    for(auto l:out.lines){
        double d=angle90(direction(l)-out.angle);
        if(std::abs(d)>7)continue;
        double w=std::min(.45,norm(l.b-l.a));delta+=w*d;weight+=w;
        int f=std::abs(std::cos((direction(l)-out.angle)*CV_PI/180))>.707?0:1;++out.family[f];
    }
    if(weight>0)out.angle=angle90(out.angle+delta/weight);
    out.support=total>0?weight/total:0;
    // Require both independent line families, not a single long shadow or curb.
    out.grid=out.family[0]>=3&&out.family[1]>=3&&out.support>=.42;
    return out;
}
struct Anchor {
    int neighbor=-1;
    std::vector<Point2d> a,b;
};
inline Point2d apply(const Matx33d& t,Point2d p) {
    Point2d q;if(!project(t,p,q))return Point2d(1e6,1e6);return q;
}
static double shapeError(const Anchor& c,const Matx33d& t,bool held) {
    // Real within-neighbour point separations. Do not let a small cluster
    // of 30 near-identical pixel positions override its measured local scale.
    std::vector<double> e;
    for(size_t i=0;i<c.a.size();++i)for(size_t j=i+1;j<c.a.size();++j){
        if(held&&(i%3!=2&&j%3!=2))continue;
        double da=norm(apply(t,c.a[i])-apply(t,c.a[j])),db=norm(c.b[i]-c.b[j]);
        if(da<.012||db<.012||da>.40||db>.40)continue;
        e.push_back(std::abs(std::log(da/db)));
    }
    return median(e);
}
static double shapeRatio(const Anchor& c) {
    std::vector<double> v;
    for(size_t i=0;i<c.a.size();++i)for(size_t j=i+1;j<c.a.size();++j){
        double a=norm(c.a[i]-c.a[j]),b=norm(c.b[i]-c.b[j]);
        if(a>.012&&b>.012&&a<.40&&b<.40)v.push_back(b/a);
    }return median(v);
}
static double anchorError(const Anchor& c,const Matx33d& t,bool held){
    std::vector<double> e;for(size_t i=0;i<c.a.size();++i){
        if(held&&i%3!=2)continue;e.push_back(norm(apply(t,c.a[i])-c.b[i]));
    }return median(e);
}
inline double angularError(const Segment& l,double desired) {
    return std::abs(angle90(direction(l)-desired));
}
static double orientationError(const std::vector<Segment>& lines,const Matx33d& t,double angle,bool held){
    double sum=0,w=0;
    for(size_t j=0;j<lines.size();++j){
        if(held&&j%3!=2)continue;
        Segment q;if(!mapped(t,lines[j],q))continue;
        double weight=std::min(.4,norm(lines[j].b-lines[j].a));
        sum+=weight*angularError(q,angle);w+=weight;
    }
    return w>0?sum/w:-1;
}
static bool nearFootprint(const LineSet& ref,Segment l) {
    if(ref.mask.empty())return false;
    for(int k=0;k<=6;++k){
        auto p=(l.a*(6-k)+l.b*k)/6.;
        int x=int(p.x*resolution+center),y=int(p.y*resolution+center);
        // A short continuation may meet just beyond the photograph's edge.
        for(int dy:{-20,0,20})for(int dx:{-20,0,20}){
            int xx=x+dx,yy=y+dy;
            if(xx>=0&&yy>=0&&xx<raster&&yy<raster&&ref.mask.at<uchar>(yy,xx))return true;
        }
    }
    return false;
}
static double continuityCost(const Segment& l,const LineSet& ref) {
    Point2d u=l.b-l.a;double len=norm(u);if(len<.025)return .17;u*=1/len;
    double best=.17;
    for(auto q:ref.lines){
        Point2d d=q.b-q.a;double length=norm(d);if(length<.035)continue;d*=1/length;
        double dot=std::abs(d.dot(u));if(dot<.975)continue;
        Point2d n(-d.y,d.x);double a=(l.a-q.a).dot(d),b=(l.b-q.a).dot(d);
        double overlap=std::min(std::max(a,b),length)-std::max(std::min(a,b),0.);
        if(overlap<.025)continue;
        double na=std::abs((l.a-q.a).dot(n)),nb=std::abs((l.b-q.a).dot(n));
        if(std::max(na,nb)>.17)continue;
        best=std::min(best,.5*(na+nb)+.4*(1-dot));
    }return best;
}
// A line match provides perpendicular position only. Reject two plausible
// different grout lines rather than selecting an arbitrary repeated tile.
static bool continuationMatch(const Segment& l,const LineSet& ref,Segment& match) {
    Point2d u=l.b-l.a;double len=norm(u);if(len<.06)return false;u*=1/len;
    struct Candidate {Segment line;double cost;};
    std::vector<Candidate> candidates;
    for(auto q:ref.lines){
        Point2d d=q.b-q.a;double length=norm(d);if(length<.07)continue;d*=1/length;
        double dot=std::abs(d.dot(u));if(dot<.982)continue;
        Point2d n(-d.y,d.x);double a=(l.a-q.a).dot(d),b=(l.b-q.a).dot(d);
        double overlap=std::min(std::max(a,b),length)-std::max(std::min(a,b),0.);
        if(overlap<.035||overlap<.25*std::min(len,length))continue;
        double na=std::abs((l.a-q.a).dot(n)),nb=std::abs((l.b-q.a).dot(n));
        if(std::max(na,nb)>.115)continue;
        candidates.push_back({q,.5*(na+nb)+.4*(1-dot)});
    }
    if(candidates.empty())return false;
    std::sort(candidates.begin(),candidates.end(),[](const Candidate& a,const Candidate& b){return a.cost<b.cost;});
    const auto& best=candidates.front();
    Point2d d=best.line.b-best.line.a;d*=1/norm(d);Point2d normal(-d.y,d.x);
    for(size_t i=1;i<candidates.size();++i){
        auto c=candidates[i];if(c.cost-best.cost>.023)break;
        double separation=std::abs(normal.dot((c.line.a+c.line.b-best.line.a-best.line.b)*.5));
        if(separation>.026)return false;
    }
    match=best.line;return true;
}
static double continuity(const std::vector<Segment>& lines,const Matx33d& t,const LineSet& ref,bool held,int& count){
    double cost=0;count=0;
    for(size_t j=0;j<lines.size();++j){
        if(held&&j%3!=2)continue;
        // Fixed validation set determined by the original overlap; moving
        // out of the overlap cannot improve the cost.
        if(!nearFootprint(ref,lines[j]))continue;
        Segment q;if(!mapped(t,lines[j],q))continue;
        cost+=continuityCost(q,ref);++count;
    }return count>0?cost/count:-1;
}
// Solve incremental affine/projective transformations in coordinates
// centred at the verified anchor cluster. Direction constraints are
// normal-only; they never invent a corresponding line endpoint.
static bool fit(const std::vector<Anchor>& anchors,const std::vector<Segment>& lines,
                double angle,Point2d pivot,bool pole,bool projective,
                double directionWeight,double shapeWeight,double continuationWeight,const std::vector<const LineSet*>& refs,bool held,Matx33d& out) {
    int dim=projective?8:6;
    Matx33d T=Matx33d::eye(),shift(1,0,pivot.x,0,1,pivot.y,0,0,1);
    for(int pass=0;pass<7;++pass){
        Mat A=Mat::zeros(dim,dim,CV_64F),B=Mat::zeros(dim,1,CV_64F);
        auto row=[&](const Vec<double,8>& v,double target,double weight){
            for(int i=0;i<dim;++i){B.at<double>(i)+=weight*v[i]*target;
                for(int j=0;j<dim;++j)A.at<double>(i,j)+=weight*v[i]*v[j];}
        };
        for(int i=0;i<dim;++i){Vec<double,8> v=Vec<double,8>::all(0);v[i]=1;
            row(v,0,i>=6?.012:.004);}
        auto point=[&](Point2d p,Point2d q,double w){
            row(Vec<double,8>(p.x,p.y,1,0,0,0,-q.x*p.x,-q.x*p.y),q.x-p.x,w);
            row(Vec<double,8>(0,0,0,p.x,p.y,1,-q.y*p.x,-q.y*p.y),q.y-p.y,w);
        };
        auto lp=[&](Point2d p,Point2d n,double k,double w){
            row(Vec<double,8>(n.x*p.x,n.x*p.y,n.x,n.y*p.x,n.y*p.y,n.y,-k*p.x,-k*p.y),
                k-n.dot(p),w);
        };
        for(const auto& c:anchors){
            Point2d ca,cb;int count=0;
            for(size_t j=0;j<c.a.size();++j){
                if(held&&j%3==2)continue;ca+=c.a[j]-pivot;cb+=c.b[j]-pivot;++count;
            }
            if(count<5)continue;
            ca*=1./count;cb*=1./count;
            Point2d mappedCenter=apply(T,ca);
            double spread=0;
            for(size_t j=0;j<c.a.size();++j){
                if(held&&j%3==2)continue;
                Point2d p=c.a[j]-pivot,q=c.b[j]-pivot;
                double e=norm(apply(T,p)-q);
                point(p,q,2./(count*anchors.size())*std::min(1.,.026/std::max(e,1e-6)));
                spread+=norm(p-ca);
            }
            spread/=count;
            // A real measured difference vector within each neighbouring
            // photograph constrains the local Jacobian, independently of its
            // centroid. This is critical when two small pole patches anchor
            // scale poorly in a global position-only fit.
            if(pole&&shapeWeight>0&&spread>.008){
                for(size_t j=0;j<c.a.size();++j){
                    if(held&&j%3==2)continue;
                    Point2d p=c.a[j]-pivot,q=c.b[j]-pivot;
                    Point2d actual=mappedCenter+q-cb;
                    double e=norm(apply(T,p)-actual);
                    point(p,actual,shapeWeight/(count*anchors.size())*std::min(1.,.018/std::max(e,1e-6)));
                }
            }
        }
        if(directionWeight>0&&!lines.empty()){
            for(size_t j=0;j<lines.size();++j){
                if(held&&j%3==2)continue;
                Point2d a=lines[j].a-pivot,b=lines[j].b-pivot;
                double len=norm(b-a);if(len<.06)continue;
                double desired=angle+90.*std::round((direction(lines[j])-angle)/90.);
                double theta=desired*CV_PI/180.;Point2d n(-std::sin(theta),std::cos(theta));
                double k=n.dot((apply(T,a)+apply(T,b))*.5);
                // Normalize for the observed segment's length. Each distinct
                // segment constrains angle, not the pixel count of that line.
                double w=directionWeight/(lines.size()*std::max(.014,len*len));
                lp(a,n,k,w);lp(b,n,k,w);
                if(continuationWeight>0){
                    Segment moved{apply(T,a)+pivot,apply(T,b)+pivot};
                    for(const auto* ref:refs){
                        if(!nearFootprint(*ref,lines[j]))continue;
                        Segment match;if(!continuationMatch(moved,*ref,match))continue;
                        Point2d v=match.b-match.a;v*=1/norm(v);Point2d normal(-v.y,v.x);
                        double offset=normal.dot(match.a-pivot);
                        const double ww=continuationWeight/(lines.size()*std::max<size_t>(1,refs.size()));
                        lp(a,normal,offset,ww);lp(b,normal,offset,ww);
                    }
                }
            }
        }
        Mat d;if(!cv::solve(A,B,d,DECOMP_SVD))return false;
        auto z=[&](int i){return i<dim?d.at<double>(i):0.;};
        T=Matx33d(1+z(0),z(1),z(2),z(3),1+z(4),z(5),z(6),z(7),1);
        for(auto v:T.val)if(!std::isfinite(v))return false;
    }
    out=shift*T*shift.inv();
    return true;
}
struct Bound {bool valid=false;double scale=1,anisotropy=1,rotation=0;};
static Bound bounds(const Matx33d& T,const LineSet& l,Point2d pivot,bool pole) {
    Bound out;std::vector<double> scales;
    std::vector<Point2d> points{pivot};
    if(!l.mask.empty()){
        Rect r=boundingRect(l.mask);
        for(int y=r.y;y<r.br().y;y+=std::max(1,r.height/5))
            for(int x=r.x;x<r.br().x;x+=std::max(1,r.width/5))
                if(l.mask.at<uchar>(y,x))points.push_back({(x-center)/resolution,(y-center)/resolution});
    }
    for(auto p:points){
        Point2d q=apply(T,p),x=(apply(T,p+Point2d(.002,0))-q)*500.,y=(apply(T,p+Point2d(0,.002))-q)*500.;
        const double det=x.x*y.y-x.y*y.x,trace=x.dot(x)+y.dot(y);
        if(det<=0||!std::isfinite(det)||!std::isfinite(trace))return out;
        double disc=std::sqrt(std::max(0.,trace*trace-4*det*det));
        double hi=std::sqrt((trace+disc)*.5),lo=std::sqrt(std::max(0.,(trace-disc)*.5));
        if(lo<(pole?.73:.82)||hi>(pole?1.14:1.18)||hi/std::max(1e-6,lo)>(pole?1.25:1.23)||norm(q-p)>(pole?.16:.28))return out;
        double rot=std::atan2(x.y-y.x,x.x+y.y)*180/CV_PI;
        if(std::abs(rot)>13)return out;
        out.anisotropy=std::max(out.anisotropy,hi/lo);scales.push_back(std::sqrt(det));
        if(norm(p-pivot)<1e-7)out.rotation=rot;
    }
    out.scale=median(scales);out.valid=true;return out;
}
} // namespace structure
static void refineStructure(Model& model,const std::vector<Mat>& images,
                            const std::vector<detail::CameraParams>& cameras,const std::vector<int>& included,
                            std::vector<Placement>& placed,const std::function<void(const std::string&)>& report) {
    using namespace structure;
    const int n=int(placed.size());
    if(!model.ready||n!=28||model.ids.size()!=placed.size()||included.size()!=placed.size())return;
    std::vector<int> ci(n,-1),byTarget(28,-1);for(int k=0;k<n;++k){if(model.ids[k]<0||model.ids[k]>=28)return;ci[included[k]]=k;byTarget[model.ids[k]]=k;}
    std::vector<int> order;
    for(int i=0;i<n;++i)if(model.ids[i]>=1&&model.ids[i]<=8&&placed[i].active&&placed[i].edges<=1)order.push_back(i);
    for(int i=0;i<n;++i)if(model.ids[i]==0&&placed[i].active)order.push_back(i);
    if(order.empty())return;
    report("OpenCV: measuring straight ground lines on the solved plane");
    std::vector<LineSet> sets(n);
    for(int i=0;i<n;++i)if(model.ids[i]<=8&&placed[i].active)sets[i]=measure(images[i],placed[i].sourceToWorld);
    for(int id:order){
        auto& p=placed[id];const int target=model.ids[id];const bool pole=target==0;
        auto& own=sets[id];p.structuralReason="insufficient_validated_structure";
        p.structuralLineCount=int(own.lines.size());
        std::vector<Anchor> anchors;
        for(const auto& e:model.edges){
            if(e.a!=id&&e.b!=id)continue;int other=e.a==id?e.b:e.a;
            if(model.ids[other]>18||(model.ids[other]<=8&&!placed[other].active))continue;
            bool verified=e.used;
            if(!verified&&p.weakRefitApplied)
                for(const auto& c:p.weakChecks)if(c.target==model.ids[other]&&!c.used&&c.after>=0&&c.after<.040&&e.pa.size()==size_t(c.points))verified=true;
            if(!verified||e.pa.size()<8)continue;
            Matx33d ref;
            if(model.ids[other]<=8)ref=placed[other].sourceToWorld;
            else{const auto& cam=cameras[ci[other]];ref=Matx33d(1,0,0,0,0,1,0,1,0)*mat33(cam.R)*mat33(cam.K()).inv();}
            Anchor c;c.neighbor=other;
            for(size_t k=0;k<e.pa.size();++k){
                Point2d a,b;if(!project(p.sourceToWorld,e.a==id?e.pa[k]:e.pb[k],a)||
                    !project(ref,e.a==id?e.pb[k]:e.pa[k],b)||norm(a)>2.5||norm(b)>2.5)continue;
                c.a.push_back(a);c.b.push_back(b);
            }
            if(c.a.size()<8||anchorError(c,Matx33d::eye(),false)>.045)continue;
            auto prev=std::find_if(anchors.begin(),anchors.end(),[&](const Anchor& z){return z.neighbor==other;});
            if(prev!=anchors.end()){if(c.a.size()>prev->a.size())*prev=std::move(c);}
            else anchors.push_back(std::move(c));
        }
        for(auto& c:anchors){
            std::vector<int> sorted(c.a.size());for(int k=0;k<int(sorted.size());++k)sorted[k]=k;
            std::sort(sorted.begin(),sorted.end(),[&](int a,int b){return c.a[a].x+.37*c.a[a].y<c.a[b].x+.37*c.a[b].y;});
            auto aa=c.a,bb=c.b;for(size_t k=0;k<sorted.size();++k){c.a[k]=aa[sorted[k]];c.b[k]=bb[sorted[k]];}
        }
        p.structuralAnchors=int(anchors.size());
        if(anchors.empty()||(pole&&anchors.size()<2))continue;
        Point2d pivot;int num=0;
        for(auto& c:anchors)for(auto q:c.a){pivot+=q;++num;}pivot*=1./std::max(1,num);
        std::vector<int> refs;
        if(!pole){
            for(int t:{target==1?8:target-1,target==8?1:target+1}){
                int k=byTarget[t];if(k>=0&&sets[k].grid)refs.push_back(k);
            }
            if(refs.size()!=2||!own.grid||std::abs(angle90(sets[refs[0]].angle-sets[refs[1]].angle))>6){
                p.structuralReason="neighbour_line_families_not_corroborated";continue;
            }
        }
        double angle=own.angle;
        if(refs.size()==2)angle=angle90(sets[refs[0]].angle+.5*angle90(sets[refs[1]].angle-sets[refs[0]].angle));
        std::vector<Segment> lines;
        if(!pole){
            for(auto l:own.lines)if(angularError(l,own.angle)<8)lines.push_back(l);
            std::sort(lines.begin(),lines.end(),[](const Segment& a,const Segment& b){
                Point2d x=(a.a+a.b)*.5,y=(b.a+b.b)*.5;return x.x+.53*x.y<y.x+.53*y.y;
            });
            if(lines.size()<12)continue;
        }
        const Matx33d I=Matx33d::eye();
        double before=orientationError(lines,I,angle,true);
        p.structuralAngleBefore=before;p.structuralReferenceAngle=angle;
        std::vector<double> shapeBefore,ratios,anchorBefore;
        for(auto& c:anchors){shapeBefore.push_back(shapeError(c,I,true));ratios.push_back(shapeRatio(c));anchorBefore.push_back(anchorError(c,I,true));}
        p.structuralMeasuredScale=median(ratios);
        p.structuralShapeBefore=median(shapeBefore);
        p.structuralAnchorBefore=median(anchorBefore);
        // Two independent local metric measurements must both indicate a
        // larger-than-reference pole, not just one shifted shoe correspondence.
        if(pole){
            if(ratios.size()<2||std::any_of(ratios.begin(),ratios.end(),[](double r){return r<.65||r>.99;})||
               *std::max_element(ratios.begin(),ratios.end())-*std::min_element(ratios.begin(),ratios.end())>.22){
                p.structuralReason="pole_local_scale_not_independently_corroborated";continue;
            }
        }else if(before<1.5){p.structuralReason="ground_line_directions_already_consistent";continue;}
        std::vector<double> contBefore;std::vector<int> contCount;
        for(int k:refs){int count;contBefore.push_back(continuity(lines,I,sets[k],true,count));contCount.push_back(count);}
        p.structuralContinuityBefore=median(contBefore);
        std::vector<const LineSet*> refSets;for(int r:refs)refSets.push_back(&sets[r]);
        struct Verdict {double score=-1e9,angle=-1,shape=-1,anchor=-1,continuity=-1;Bound b;};
        auto verify=[&](const Matx33d& T,bool held){
            Verdict v;v.b=bounds(T,own,pivot,pole);if(!v.b.valid)return v;
            std::vector<double> shape,err;double improvement=0;
            for(size_t k=0;k<anchors.size();++k){
                auto& c=anchors[k];double eb=anchorError(c,I,held),ea=anchorError(c,T,held);
                double sb=shapeError(c,I,held),sa=shapeError(c,T,held);
                if(ea<0||ea>std::max(pole?.017:.021,eb+(pole?.009:.008)))return Verdict();
                err.push_back(ea);shape.push_back(sa);
                if(pole){
                    if(sb<0||sa<0||sa>sb+.015)return Verdict();
                    improvement+=sb-sa;
                }
            }
            v.anchor=median(err);v.shape=median(shape);
            if(pole){
                // Measured local scales must improve on BOTH image sets and
                // the entire footprint may not grow to hide a missing ray.
                if(v.b.scale>.985||improvement<.025*anchors.size()||v.shape<0)return Verdict();
                v.score=improvement/anchors.size()-.7*v.anchor;
                return v;
            }
            v.angle=orientationError(lines,T,angle,held);
            double original=orientationError(lines,I,angle,held);
            if(v.angle<0||v.angle>original*.80||original-v.angle<.5)return Verdict();
            std::vector<double> costs;double gain=0;int tested=0,weakImproved=0;
            for(size_t k=0;k<refs.size();++k){
                int ct,bt;
                double b=continuity(lines,I,sets[refs[k]],held,bt),a=continuity(lines,T,sets[refs[k]],held,ct);
                if(bt<4||ct!=bt||a<0)continue;
                bool anchored=std::any_of(anchors.begin(),anchors.end(),[&](const Anchor& z){return z.neighbor==refs[k];});
                // The well-registered boundary may not be sacrificed to
                // correct the opposite side, even if total error decreases.
                if(a>b+.007)return Verdict();
                if(!anchored&&a<b-.004)++weakImproved;
                costs.push_back(a);gain+=b-a;++tested;
            }
            if(tested<2||weakImproved<1||gain<.006)return Verdict();
            v.continuity=median(costs);v.score=gain*4.+(original-v.angle)*.012-.5*v.anchor;
            return v;
        };
        Verdict best;Matx33d winner=I;bool proj=false;double dw=0,sw=0,cw=0;
        for(bool projective:{false,true})for(double strength:{.5,1.,2.,4.,8.})for(double continuationWeight:{0.,.6}){
            if(pole&&continuationWeight>0)continue;
            double directionWeight=pole?0:.075*strength,shapeWeight=pole?strength*6.:0;
            Matx33d T;if(!fit(anchors,lines,angle,pivot,pole,projective,directionWeight,shapeWeight,continuationWeight,refSets,true,T))continue;
            auto v=verify(T,true);
            if(v.score>best.score){best=v;winner=T;proj=projective;dw=directionWeight;sw=shapeWeight;cw=continuationWeight;}
        }
        if(best.score<=-1e8){p.structuralReason="no_perspective_candidate_passed_held_out_geometry";continue;}
        // Keep the independently validated candidate unless an all-evidence
        // fit also passes; it is never necessary to relax the guard.
        Matx33d final=winner,trial;
        auto valid=verify(winner,false);
        if(fit(anchors,lines,angle,pivot,pole,proj,dw,sw,cw,refSets,false,trial)){
            auto v=verify(trial,false);if(v.score>valid.score){valid=v;final=trial;}
        }
        if(valid.score<=-1e8){p.structuralReason="full_geometry_validation_failed";continue;}
        // Repeat the compositor's corner validity guard here so an
        // unsuccessful perspective hypothesis cannot disable the previously
        // accepted ground image during native projection validation.
        Matx33d candidate=final*p.sourceToWorld;
        const auto& cam=cameras[ci[id]];
        const double w=images[id].cols-1,h=images[id].rows-1;
        Matx33d pixels(w,0,0,0,h,0,0,0,1);
        Matx33d world=Matx33d(1,0,0,0,0,1,0,1,0)*mat33(cam.R)*mat33(cam.K()).inv()*pixels;
        Matx33d inverse=(pixels.inv()*candidate.inv()*world).inv();
        double minx=1e10,maxx=-1e10,miny=1e10,maxy=-1e10,sign=0;bool safe=true;
        for(Point2d corner:{Point2d(0,0),Point2d(0,1),Point2d(1,0),Point2d(1,1)}){
            Vec3d v=inverse*Vec3d(corner.x,corner.y,1);
            if(!std::isfinite(v[2])||std::abs(v[2])<1e-8||(sign!=0&&sign*v[2]<0)){safe=false;break;}
            sign=v[2];Point2d q(v[0]/v[2],v[1]/v[2]);
            if(!std::isfinite(q.x)||!std::isfinite(q.y)||q.x<-1.5||q.x>2.5||q.y<-1.5||q.y>2.5){safe=false;break;}
            minx=std::min(minx,q.x);maxx=std::max(maxx,q.x);miny=std::min(miny,q.y);maxy=std::max(maxy,q.y);
        }
        if(!safe||maxx-minx>3.2||maxy-miny>3.2){p.structuralReason="projection_bounds_rejected";continue;}
        p.sourceToWorld=candidate;
        p.scale*=valid.b.scale;p.angle+=valid.b.rotation;
        p.structuralApplied=true;p.structuralReason=pole?"validated_local_metric_scale":"validated_straight_line_continuity";
        p.structuralScale=valid.b.scale;p.structuralAnisotropy=valid.b.anisotropy;
        // Report the same full measurement sets before and after.
        p.structuralAngleBefore=orientationError(lines,I,angle,false);
        std::vector<double> fullA,fullS,fullC;
        for(auto& c:anchors){fullA.push_back(anchorError(c,I,false));fullS.push_back(shapeError(c,I,false));}
        for(int r:refs){int count;fullC.push_back(continuity(lines,I,sets[r],false,count));}
        p.structuralAnchorBefore=median(fullA);p.structuralShapeBefore=median(fullS);p.structuralContinuityBefore=median(fullC);
        p.structuralAngleAfter=valid.angle;p.structuralContinuityAfter=valid.continuity;
        p.structuralAnchorAfter=valid.anchor;p.structuralShapeAfter=valid.shape;p.structuralMatrix=final;
        // Refresh references if a later floor fit uses the corrected ring.
        sets[id]=measure(images[id],p.sourceToWorld);
        report("OpenCV: target "+std::to_string(target)+(pole?" metric pole scale verified":" coherent ground perspective verified"));
    }
}
} // namespace ground
