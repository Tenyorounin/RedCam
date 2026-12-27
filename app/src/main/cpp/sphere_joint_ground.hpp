// Cycle-consistent floor registration using only original-pixel identities.
// The camera solution and the validated old compositor are never destroyed.
// Depth is a relative, optional assistance signal; it cannot create pixels.
#pragma once
namespace joint_ground {
using namespace cv;
constexpr int depthSize=128;
using Params=std::array<double,8>;
struct PairPoint {Point2d a,b,ua,ub;double weight=1.;bool hold=false;};
struct Group {int a=-1,b=-1;bool used=false;std::vector<PairPoint> points;};
struct DepthGuide {
    Mat depth;
    Vec3d plane={0,0,0};
    bool reliable=false;
    int samples=0,held=0;
    double error=0,range=0;
};
struct Result {
    bool applied=false;int gain=0,lost=0,oldMissing=0,newMissing=0;
    std::string diagnostics="{\"applied\":false,\"reason\":\"not_attempted\"}";
};
inline bool finitePoint(Point2d p){return std::isfinite(p.x)&&std::isfinite(p.y);}
inline Point2d map(const Matx33d& t,Point2d p){
    Vec3d v=t*Vec3d(p.x,p.y,1.);
    if(v[2]<=.20||!std::isfinite(v[2]))return {1e5,1e5};
    return {v[0]/v[2],v[1]/v[2]};
}
inline Matx33d matrix(const Params& p){return Matx33d(1+p[0],p[1],p[2],p[3],1+p[4],p[5],p[6],p[7],1);}
inline bool sourceChart(const Frame& f,Point2d pixel,Point2d& q){
    Vec3f v=f.projection.inv()*Vec3f(float(pixel.x),float(pixel.y),1.f);
    if(v[1]<1e-7f)return false;q={v[0]/v[1],v[2]/v[1]};
    return finitePoint(q)&&norm(q)<3.2;
}
static float depthAt(const Mat& d,const Frame& f,Point2d p){
    if(d.empty()||p.x<0||p.y<0||p.x>f.image->cols-1||p.y>f.image->rows-1)return -1;
    float x=float(p.x*f.invW)*(d.cols-1),y=float(p.y*f.invH)*(d.rows-1);
    int i=std::min(d.cols-2,int(x)),j=std::min(d.rows-2,int(y));float dx=x-i,dy=y-j;
    return (1-dy)*((1-dx)*d.at<float>(j,i)+dx*d.at<float>(j,i+1))+
        dy*((1-dx)*d.at<float>(j+1,i)+dx*d.at<float>(j+1,i+1));
}
static DepthGuide fitDepth(const Frame& f,const Mat& depth,const std::vector<Point2d>& pixels){
    DepthGuide g;g.depth=depth;
    if(depth.empty()||pixels.size()<16||f.target==0)return g;
    struct D {Vec3d v;double z;bool held;};
    std::vector<D> samples;std::vector<Point2f> hullPts;std::vector<double> values;
    // One sample per spatial cell, not dozens of almost-identical SIFT features.
    std::set<std::pair<int,int>> cells;
    for(auto p:pixels){
        double x=p.x*f.invW,y=p.y*f.invH,z=depthAt(depth,f,p);
        if(z<0||z>1||x<0||x>1||y<0||y>1)continue;
        int ix=int(x*30),iy=int(y*30);
        if(!cells.emplace(ix,iy).second)continue;
        samples.push_back({Vec3d(1,x-.5,y-.5),z,((ix+2*iy)%4)==0});
        hullPts.emplace_back(float(x),float(y));values.push_back(z);
    }
    g.samples=int(samples.size());if(samples.size()<16)return g;
    std::vector<Point2f> hull;convexHull(hullPts,hull);
    if(hull.size()<3||contourArea(hull)<.025)return g;
    std::sort(values.begin(),values.end());g.range=values[values.size()*9/10]-values[values.size()/10];
    if(g.range<.055)return g;
    Vec3d t(ground::median(values),0,0);
    for(int pass=0;pass<5;++pass){
        Matx33d A=Matx33d::eye()*.0002;Vec3d b(0,0,0);
        for(auto q:samples)if(!q.held){
            double w=std::min(1.,.065/std::max(.001,std::abs(t.dot(q.v)-q.z)));
            for(int i=0;i<3;++i){b[i]+=w*q.v[i]*q.z;
                for(int j=0;j<3;++j)A(i,j)+=w*q.v[i]*q.v[j];}
        }
        t=A.inv(DECOMP_SVD)*b;
    }
    std::vector<double> held;
    for(auto q:samples)if(q.held)held.push_back(std::abs(t.dot(q.v)-q.z));
    g.held=int(held.size());g.error=ground::median(held);
    g.plane=t;g.reliable=g.held>=4&&g.error>=0&&g.error<std::min(.065,g.range*.42)&&
        std::isfinite(t[0])&&std::isfinite(t[1])&&std::isfinite(t[2]);
    return g;
}
// Independent relative-depth fits: evaluate within each image only.
inline float depthAgreement(const DepthGuide& g,const Frame& f,Point2d p){
    if(!g.reliable)return 1.f;float z=depthAt(g.depth,f,p);if(z<0)return 1.f;
    double ref=g.plane.dot(Vec3d(1,p.x*f.invW-.5,p.y*f.invH-.5));
    double tolerance=std::max(.075,3.0*g.error);
    return smooth(float((tolerance*2.-std::abs(ref-z))/tolerance));
}
static Mat supportMap(const DepthGuide& guide,const Frame& f){
    if(!guide.reliable||f.target==0)return {};
    Mat m(jointSupportSize,jointSupportSize,CV_32F,Scalar(1));
    for(int y=0;y<m.rows;++y)for(int x=0;x<m.cols;++x){
        double a=(2.*x/(m.cols-1)-1)*jointChartRadius,b=(2.*y/(m.rows-1)-1)*jointChartRadius;
        Vec3f ray(float(a),1.f,float(b)),v=f.jointProjection*ray;
        if(v[2]<=1e-7f)continue;
        Point2d p(v[0]/v[2],v[1]/v[2]);
        float agree=depthAgreement(guide,f,p);
        // In deep nadir ground, use the verified plane even if monocular depth
        // is imperfect. Outside it, fade correction at real depth boundaries.
        float nearFloor=smooth(float((.80-a*a-b*b)/.55));
        m.at<float>(y,x)=std::max(nearFloor,.30f+.70f*agree);
    }
    GaussianBlur(m,m,Size(5,5),1.);
    return m;
}
static std::vector<Group> groupsFrom(const ground::Model& model,const std::vector<int>& included,
                                    const std::vector<Frame>& frames){
    std::vector<int> index(model.frames.size(),-1);
    for(int k=0;k<int(included.size());++k)if(included[k]>=0&&included[k]<int(index.size()))index[included[k]]=k;
    std::map<std::pair<int,int>,Group> found;
    for(const auto& e:model.edges){
        // A verified but globally rejected edge is evidence for cycle drift,
        // not automatically an outlier. Keep it for independent validation.
        if(!e.accepted||e.pa.size()<8||e.pa.size()!=e.pb.size()||e.a<0||e.b<0||
           e.a>=int(index.size())||e.b>=int(index.size()))continue;
        int a=index[e.a],b=index[e.b];if(a<0||b<0)continue;
        int ta=frames[a].target,tb=frames[b].target;
        if(ta>18||tb>18||ta<0||tb<0||std::min(ta,tb)>8)continue;
        if(ta<=8&&tb<=8&&ta!=0&&tb!=0&&std::abs(ta-tb)!=1&&std::abs(ta-tb)!=7)continue;
        auto& g=found[{std::min(a,b),std::max(a,b)}];g.a=std::min(a,b);g.b=std::max(a,b);g.used|=e.used;
        for(size_t k=0;k<e.pa.size();++k){
            Point2d u=a==g.a?e.pa[k]:e.pb[k],v=a==g.a?e.pb[k]:e.pa[k],p,q;
            if(!sourceChart(frames[g.a],u,p)||!sourceChart(frames[g.b],v,q)||norm(p-q)>.65)continue;
            bool duplicate=false;for(auto& r:g.points)if(norm(p-r.a)<.0015&&norm(q-r.b)<.0015){duplicate=true;break;}
            if(!duplicate)g.points.push_back({p,q,u,v,1.,false});
        }
    }
    std::vector<Group> groups;
    for(auto& x:found){
        Group g=std::move(x.second);if(g.points.size()<8)continue;
        // Preserve spatial distribution while capping cost. All points in a
        // withheld chart cell are independent of training.
        std::sort(g.points.begin(),g.points.end(),[](auto a,auto b){return a.a.x+.53*a.a.y<b.a.x+.53*b.a.y;});
        if(g.points.size()>256){
            auto all=std::move(g.points);for(int k=0;k<256;++k)g.points.push_back(all[k*(all.size()-1)/255]);
        }
        int h=0;for(auto& p:g.points){
            int x=int(std::floor(p.a.x/.08)),y=int(std::floor(p.a.y/.08));
            p.hold=((x+2*y)%3)==0;h+=p.hold;
        }
        if(h<3||int(g.points.size())-h<6){
            for(size_t k=0;k<g.points.size();++k)g.points[k].hold=k%3==0;
        }
        groups.push_back(std::move(g));
    }return groups;
}
struct Eval {Point2d p;Params x{},y{};};
static Eval eval(const Params& m,Point2d p){
    double d=1+m[6]*p.x+m[7]*p.y;
    if(d<.25)d=.25;
    double x=((1+m[0])*p.x+m[1]*p.y+m[2])/d,
           y=(m[3]*p.x+(1+m[4])*p.y+m[5])/d;
    return {{x,y},{p.x/d,p.y/d,1/d,0,0,0,-x*p.x/d,-x*p.y/d},
                   {0,0,0,p.x/d,p.y/d,1/d,-y*p.x/d,-y*p.y/d}};
}
static std::vector<Matx33d> fit(const std::vector<Group>& groups,const std::vector<int>& vars,double anchor,int dim){
    const int n=int(vars.size()),nv=1+*std::max_element(vars.begin(),vars.end()),d=nv*dim;
    std::vector<Params> v(n);for(auto& p:v)p.fill(0);
    constexpr double robust=.0018,prior=.05;
    auto cost=[&](const std::vector<Params>& p){
        double sum=0;
        auto loss=[&](double e){return robust*robust*(std::sqrt(1+e*e/(robust*robust))-1);};
        for(auto& g:groups){
            int k=0;for(auto q:g.points)k+=!q.hold;
            if(k==0)continue;
            double scale=(vars[g.a]<0||vars[g.b]<0?anchor:1.)/std::sqrt(double(k));
            for(auto& q:g.points)if(!q.hold){
                Vec3d a=matrix(p[g.a])*Vec3d(q.a.x,q.a.y,1),b=matrix(p[g.b])*Vec3d(q.b.x,q.b.y,1);
                if(a[2]<.25||b[2]<.25)return 1e10;
                Point2d e(a[0]/a[2]-b[0]/b[2],a[1]/a[2]-b[1]/b[2]);double s=scale*std::sqrt(q.weight);
                sum+=loss(e.x*s)+loss(e.y*s);
            }
        }
        for(int i=0;i<n;++i)if(vars[i]>=0)for(int k=0;k<dim;++k)sum+=loss(prior*p[i][k]);
        return sum;
    };
    for(int pass=0;pass<36;++pass){
        Mat A=Mat::eye(d,d,CV_64F)*1e-6,B=Mat::zeros(d,1,CV_64F);
        using Row=std::vector<std::pair<int,double>>;
        auto row=[&](const Row& r,double e){
            double w=1./std::sqrt(1.+(e/robust)*(e/robust));
            for(auto a:r){B.at<double>(a.first)-=w*a.second*e;
                for(auto b:r)A.at<double>(a.first,b.first)+=w*a.second*b.second;}
        };
        for(int i=0;i<n;++i)if(vars[i]>=0)for(int k=0;k<dim;++k)
            row({{vars[i]*dim+k,prior}},v[i][k]*prior);
        for(auto& g:groups){
            int count=0;for(auto q:g.points)count+=!q.hold;
            if(!count)continue;
            double scale=(vars[g.a]<0||vars[g.b]<0?anchor:1.)/std::sqrt(double(count));
            for(auto& q:g.points)if(!q.hold){
                auto a=eval(v[g.a],q.a),b=eval(v[g.b],q.b);
                Point2d e=a.p-b.p;double s=scale*std::sqrt(q.weight);
                for(int axis=0;axis<2;++axis){
                    Row r;auto& ja=axis?a.y:a.x;auto& jb=axis?b.y:b.x;
                    if(vars[g.a]>=0)for(int j=0;j<dim;++j)r.emplace_back(vars[g.a]*dim+j,s*ja[j]);
                    if(vars[g.b]>=0)for(int j=0;j<dim;++j)r.emplace_back(vars[g.b]*dim+j,-s*jb[j]);
                    row(r,s*(axis?e.y:e.x));
                }
            }
        }
        Mat step;if(!cv::solve(A,B,step,DECOMP_CHOLESKY))break;
        const double prev=cost(v);double move=0;bool ok=false;
        for(double alpha:{1.,.5,.25,.125,.0625}){
            auto test=v;move=0;
            for(int i=0;i<n;++i)if(vars[i]>=0)for(int k=0;k<dim;++k){
                double limit=k==2||k==5?.40:(k>=6?.20:.35);
                double delta=std::clamp(step.at<double>(vars[i]*dim+k),-.14,.14)*alpha;
                test[i][k]=std::clamp(v[i][k]+delta,-limit,limit);move=std::max(move,std::abs(test[i][k]-v[i][k]));
            }
            if(cost(test)<prev){v=std::move(test);ok=true;break;}
        }
        if(!ok||move<1e-5)break;
    }
    std::vector<Matx33d> result;for(auto m:v)result.push_back(matrix(m));return result;
}
static bool checkTransform(const Matx33d& T,const std::vector<Point2d>& p){
    if(p.size()<8)return false;
    for(auto a:p){
        if(norm(a)>3.2)continue;
        Point2d q=map(T,a),x=(map(T,a+Point2d(.001,0))-q)*1000.,y=(map(T,a+Point2d(0,.001))-q)*1000.;
        double det=x.x*y.y-x.y*y.x,trace=x.dot(x)+y.dot(y);
        double delta=std::sqrt(std::max(0.,trace*trace-4*det*det));
        double hi=std::sqrt(std::max(0.,(trace+delta)*.5)),lo=std::sqrt(std::max(0.,(trace-delta)*.5));
        if(!finitePoint(q)||!std::isfinite(det)||det<=0||lo<.60||hi>1.55||hi/lo>1.75||norm(q-a)>.70)return false;
    }
    return true;
}
// Invert precisely the projection that the compositor uses (including its
// depth-constrained taper), rather than validating an unused ideal matrix.
static bool renderedChart(const Frame& f,Point2d src,Point2d initial,Point2d& q){
    q=initial;
    auto sample=[&](Point2d a,Point2d& p){
        Vec3f h=projectedHomogeneous(f,Vec3f(float(a.x),1.f,float(a.y)));
        if(h[2]<=1e-7f||!std::isfinite(h[2]))return false;
        p={h[0]/h[2],h[1]/h[2]};return finitePoint(p);
    };
    for(int k=0;k<8;++k){
        Point2d p,a,b;if(!sample(q,p))return false;
        Point2d e=src-p;if(norm(e)<.6)return finitePoint(q)&&norm(q)<3.8;
        if(!sample(q+Point2d(.001,0),a)||!sample(q+Point2d(0,.001),b))return false;
        a=(a-p)*1000.;b=(b-p)*1000.;
        double det=a.x*b.y-a.y*b.x;if(std::abs(det)<1e-4)return false;
        Point2d step((b.y*e.x-b.x*e.y)/det,(a.x*e.y-a.y*e.x)/det);
        if(!finitePoint(step)||norm(step)>.65)return false;q+=step;
    }return false;
}
struct Metrics {
    int n=0,good=0,bad=0,patches=0,positive=0,conflictResolved=0;
    int poleScaleNeighbors=0,poleScaleGood=0,polePositionGood=0,polePositionBad=0;
    double before=0,after=0,photoBefore=0,photoAfter=0,poleScaleBefore=-1,poleScaleAfter=-1;
    bool valid=false;std::string edges="[]";
};
// Relative scale is measured from spacing between the SAME held-out original
// features in overlapping views. Translation cannot improve this test.
// Use the actual rendered chart, not the optimizer's untapered homography.
struct ScaleSample {Point2d oldPole,oldRing,newPole,newRing;};
struct ScaleCheck {int distances=0;double before=-1,after=-1,signedBefore=0,signedAfter=0;};
static ScaleCheck measurePoleScale(const std::vector<ScaleSample>& samples){
    ScaleCheck c;std::vector<double> old,newer,oldSigned,newSigned;
    for(size_t i=0;i<samples.size();++i)for(size_t j=i+1;j<samples.size();++j){
        const auto& a=samples[i];const auto& b=samples[j];
        double op=norm(a.oldPole-b.oldPole),orr=norm(a.oldRing-b.oldRing),
               np=norm(a.newPole-b.newPole),nr=norm(a.newRing-b.newRing);
        // Exclude nearly coincident points and very long baselines that span
        // different depths. Keep exactly the same distances in both tests.
        if(std::min(op,orr)<.018||std::max(op,orr)>.80||std::min(np,nr)<.01)continue;
        const double x=std::log(op/orr),y=std::log(np/nr);
        if(!std::isfinite(x)||!std::isfinite(y))continue;
        old.push_back(std::abs(x));newer.push_back(std::abs(y));
        oldSigned.push_back(x);newSigned.push_back(y);
    }
    c.distances=int(old.size());
    if(c.distances>=3){
        c.before=ground::median(old);c.after=ground::median(newer);
        c.signedBefore=ground::median(oldSigned);c.signedAfter=ground::median(newSigned);
    }
    return c;
}
static double patch(const Frame& a,const Frame& b,Point2d p,double scale){
    float A[7][7],B[7][7];
    // Check structural detail at two scales, rather than mistaking fine
    // repeating grain or slight blur for an entire misplaced tile.
    const double spacing=scale*std::max(1.,norm(p)*.6);
    for(int y=0;y<7;++y)for(int x=0;x<7;++x){
        Vec3f r(float(p.x+(x-3)*spacing),1.f,float(p.y+(y-3)*spacing));
        float u,v,s,t,w,z;if(!project(a,r,u,v,s)||!project(b,r,t,w,z))return -2;
        A[y][x]=luminance(color(a,{0,u,v,s}));B[y][x]=luminance(color(b,{0,t,w,z}));
    }
    return upper::gradientCorrelation(A,B);
}
static Metrics validate(const std::vector<Frame>& base,const std::vector<Frame>& candidate,const std::vector<Group>& groups,
                        const std::vector<Matx33d>& T){
    Metrics m;std::vector<double> bet,aft,photoOld,photoNew,scaleOld,scaleNew;std::ostringstream log;log<<"[";bool comma=false;
    int unsafe=0;
    for(auto& g:groups){
        bool ring=base[g.a].target<=8&&base[g.b].target<=8;
        const bool poleA=base[g.a].target==0,poleB=base[g.b].target==0;
        const bool pole=ring&&(poleA||poleB);
        std::vector<ScaleSample> scaleSamples;
        std::vector<double> before,after,pc,pb;int kk=0;std::set<std::pair<int,int>> checked;
        for(auto& q:g.points)if(q.hold){
            Point2d a,b;before.push_back(norm(q.a-q.b));
            if(!renderedChart(candidate[g.a],q.ua,map(T[g.a],q.a),a)||
               !renderedChart(candidate[g.b],q.ub,map(T[g.b],q.b),b)){after.push_back(.65);continue;}
            after.push_back(norm(a-b));
            if(pole)scaleSamples.push_back(poleA?ScaleSample{q.a,q.b,a,b}:ScaleSample{q.b,q.a,b,a});
            Point2d center=(a+b)*.5;
            int x=int(std::floor(center.x/.042)),y=int(std::floor(center.y/.042));
            if(kk>=22||!checked.emplace(x,y).second)continue;++kk;
            for(double scale:{.018,.024}){
                double s=patch(candidate[g.a],candidate[g.b],center,scale);
                double old=patch(base[g.a],base[g.b],(q.a+q.b)*.5,scale);
                if(s>=-1){pc.push_back(s);if(old>=-1){pb.push_back(old);photoOld.push_back(old);photoNew.push_back(s);}}
            }
        }
        if(after.size()<3)continue;
        double be=ground::median(before),af=ground::median(after),
               pn=pc.empty()?-2:ground::median(pc),po=pb.empty()?-2:ground::median(pb);
        bet.push_back(be);aft.push_back(af);++m.n;m.good+=af<be*.8&&be-af>.002;
        m.bad+=af>be+.018&&af>be*1.35;m.patches+=int(pc.size());m.positive+=pc.size()>=3&&pn>.38;
        // Protect the actual ring; a distant middle anchor outside the
        // correction is assessed as a soft check, not a demand to warp it.
        if(ring&&g.used&&af>std::max(.04,be+.023)&&af>be*1.3)++unsafe;
        if(!g.used&&ring&&be>.09&&af<be*.35&&pc.size()>=3&&pn>.38)++m.conflictResolved;
        ScaleCheck scale;
        if(pole){
            m.polePositionGood+=af<be*.65&&be-af>.002;
            m.polePositionBad+=af>be+.008&&af>be*1.25;
            scale=measurePoleScale(scaleSamples);
            // Do not reward a candidate that can only invert a subset of the
            // held-out evidence. Each neighboring photograph has one vote.
            if(scaleSamples.size()*4>=after.size()*3&&scale.distances>=3){
                ++m.poleScaleNeighbors;scaleOld.push_back(scale.before);scaleNew.push_back(scale.after);
                m.poleScaleGood+=scale.before>.025&&scale.after<scale.before*.80&&scale.before-scale.after>.012;
            }
        }
        if(comma)log<<",";comma=true;
        log<<"{\"a\":"<<base[g.a].target<<",\"b\":"<<base[g.b].target<<",\"usedByPrior\":"<<(g.used?"true":"false")
           <<",\"heldOut\":"<<after.size()<<",\"before\":"<<be<<",\"after\":"<<af
           <<",\"photoPatches\":"<<pc.size()<<",\"photoBefore\":"<<po<<",\"photoAfter\":"<<pn;
        if(pole)log<<",\"poleScaleDistances\":"<<scale.distances<<",\"poleLogScaleErrorBefore\":"<<scale.before
            <<",\"poleLogScaleErrorAfter\":"<<scale.after<<",\"poleSignedLogScaleBefore\":"<<scale.signedBefore
            <<",\"poleSignedLogScaleAfter\":"<<scale.signedAfter;
        log<<"}";
    }
    log<<"]";m.edges=log.str();m.before=ground::median(bet);m.after=ground::median(aft);
    m.photoBefore=ground::median(photoOld);m.photoAfter=ground::median(photoNew);
    m.poleScaleBefore=ground::median(scaleOld);m.poleScaleAfter=ground::median(scaleNew);
    m.valid=m.n>=8&&m.good>=4&&m.after>=0&&m.after<m.before*.78&&m.before-m.after>.003&&
        m.bad<=std::max(2,m.n/5)&&unsafe==0&&m.patches>=20&&m.positive>=3&&photoOld.size()>=12&&
        m.photoAfter>.23&&m.photoAfter>m.photoBefore+.045;
    // An omitted ring link that changes substantially must be corroborated
    // by actual photographic content, not just its input SIFT matches.
    bool largeConflict=false;
    for(auto& g:groups)if(!g.used&&base[g.a].target<=8&&base[g.b].target<=8){
        std::vector<double> d;for(auto q:g.points)d.push_back(norm(q.a-q.b));
        if(ground::median(d)>.12)largeConflict=true;
    }
    if(largeConflict&&m.conflictResolved==0)m.valid=false;
    return m;
}
// Also test the *actual* tapered mapping between source points. The fitted
// homography alone cannot detect a fold introduced in the transition to the
// unchanged architecture or by a spatial AI support mask.
static bool safeRendered(const Frame& base,const Frame& candidate){
    auto sample=[](const Frame& f,Point2d xy,Point2d& p){
        Vec3f h=projectedHomogeneous(f,Vec3f(float(xy.x),1.f,float(xy.y)));
        if(h[2]<=1e-6f)return false;
        p={h[0]/h[2],h[1]/h[2]};return finitePoint(p);
    };
    for(int y=-32;y<=32;++y)for(int x=-32;x<=32;++x){
        Point2d q(.1*x,.1*y);
        if(norm(q)>3.2)continue;
        Point2d a,b,ax,ay,bx,by;
        if(!sample(candidate,q,a)||a.x<0||a.y<0||a.x>candidate.image->cols-1||a.y>candidate.image->rows-1)continue;
        if(!sample(base,q,b)||!sample(candidate,q+Point2d(.001,0),ax)||!sample(candidate,q+Point2d(0,.001),ay)||
           !sample(base,q+Point2d(.001,0),bx)||!sample(base,q+Point2d(0,.001),by))continue;
        ax-=a;ay-=a;bx-=b;by-=b;
        const double d=bx.x*by.y-bx.y*by.x;
        if(std::abs(d)<1e-8)continue;
        Matx22d A(ax.x,ay.x,ax.y,ay.y),B(by.y/d,-by.x/d,-bx.y/d,bx.x/d),C=A*B;
        const double det=C(0,0)*C(1,1)-C(0,1)*C(1,0);
        double trace=0;for(double v:C.val)trace+=v*v;
        double delta=std::sqrt(std::max(0.,trace*trace-4*det*det));
        double hi=std::sqrt(std::max(0.,(trace+delta)*.5)),lo=std::sqrt(std::max(0.,(trace-delta)*.5));
        if(!std::isfinite(det)||det<=0||lo<.33||hi>1.9||hi/lo>2.3)return false;
    }return true;
}
static Mat realCoverage(const std::vector<Frame>& frames){
    constexpr int w=1024,h=512;Mat out(h,w,CV_8U,Scalar(0));Rays rays(w,h);
    parallel_for_(Range(0,h),[&](const Range& range){
        for(int y=range.start;y<range.end;++y)for(int x=0;x<w;++x){
            auto r=rays.ray(x,y);float u,v,s;
            for(auto& f:frames)if(project(f,r,u,v,s)||(f.ground&&f.target!=0&&project(f,r,u,v,s,true))){
                out.at<uchar>(y,x)=255;break;
            }
        }
    });return out;
}
#include "sphere_pole_lines.hpp"
static Result solve(std::vector<Frame>& frames,const ground::Model& model,const std::vector<int>& included,
                    const std::vector<Mat>& depth,bool polarRepairAvailable,const std::function<void(const std::string&)>& report){
    Result out;
    std::vector<int> vars(frames.size(),-1);int n=0;
    for(int i=0;i<int(frames.size());++i)if(frames[i].target>=0&&frames[i].target<=8&&frames[i].ground)vars[i]=n++;
    if(n!=9){out.diagnostics="{\"applied\":false,\"reason\":\"incomplete_ground_plane\"}";return out;}
    auto groups=groupsFrom(model,included,frames);if(groups.size()<8){out.diagnostics="{\"applied\":false,\"reason\":\"insufficient_cycle_evidence\"}";return out;}
    // Require the actual 360-degree ring graph, including the closing 8/1 link.
    bool links[8]={};int poleNeighbors=0;std::set<int> anchors;
    std::vector<std::vector<Point2d>> points(frames.size()),pixels(frames.size());
    for(auto& g:groups){
        int a=frames[g.a].target,b=frames[g.b].target;
        if(a>=1&&a<=8&&b>=1&&b<=8){int lo=std::min(a,b),hi=std::max(a,b);if(hi-lo==1)links[lo-1]=true;else if(lo==1&&hi==8)links[7]=true;}
        if(a==0||b==0)++poleNeighbors;
        if((a<=8)!=(b<=8))anchors.insert(a<=8?a:b);
        for(auto q:g.points){
            points[g.a].push_back(q.a);points[g.b].push_back(q.b);
            if(g.used&&!q.hold){pixels[g.a].push_back(q.ua);pixels[g.b].push_back(q.ub);}
        }
    }
    if(std::count(links,links+8,true)<8||poleNeighbors<2||anchors.size()<4){
        out.diagnostics="{\"applied\":false,\"reason\":\"open_or_underconstrained_ring\"}";return out;
    }
    report("OpenCV: jointly solving all eight lower images and the pole; closing the 360-degree ring");
    std::vector<DepthGuide> guides(frames.size());int inferred=0,usable=0,weighted=0;
    for(int i=0;i<int(frames.size());++i)if(vars[i]>=0&&included[i]>=0&&included[i]<int(depth.size())&&!depth[included[i]].empty()){
        ++inferred;guides[i]=fitDepth(frames[i],depth[included[i]],pixels[i]);usable+=guides[i].reliable;
    }
    for(auto& g:groups)for(auto& q:g.points){
        float a=depthAgreement(guides[g.a],frames[g.a],q.ua),b=depthAgreement(guides[g.b],frames[g.b],q.ub);
        q.weight=.65+.35*std::min(a,b);weighted+=q.weight<.95;
    }
    Mat old=realCoverage(frames);out.oldMissing=old.total()-countNonZero(old);
    double best=-1e10;std::vector<Frame> chosen;Metrics selected;bool selectedAi=false,selectedWithRepair=false;
    std::ostringstream trials;trials<<"[";bool comma=false;
    struct Configuration {int degrees;double anchor;bool ai;};
    std::vector<Configuration> configurations{{8,4.,true},{8,2.,true},{6,4.,true},{8,1.,true}};
    if(usable>0){configurations.push_back({8,4.,false});configurations.push_back({8,2.,false});}
    for(auto config:configurations){
        auto active=groups;
        if(!config.ai)for(auto& g:active)for(auto& q:g.points)q.weight=1.;
        auto T=fit(active,vars,config.anchor,config.degrees);
        auto temp=frames;bool ok=true;
        Matx33d S(1,0,0,0,0,1,0,1,0);
        for(int i=0;i<int(temp.size());++i)if(vars[i]>=0){
            if(!checkTransform(T[i],points[i])){ok=false;break;}
            auto& f=temp[i];Matx33d P;for(int k=0;k<9;++k)P.val[k]=f.projection.val[k];
            Matx33d M=P*S*T[i].inv()*S;for(int k=0;k<9;++k)f.jointProjection.val[k]=float(M.val[k]);
            f.jointGround=true;f.jointSupport=config.ai?supportMap(guides[i],f):Mat();
            if(!safeRendered(frames[i],f)){ok=false;break;}
        }
        if(comma)trials<<",";comma=true;
        trials<<"{\"degrees\":"<<config.degrees<<",\"anchorWeight\":"<<config.anchor<<",\"aiGuided\":"<<(config.ai&&usable>0?"true":"false");
        if(!ok){trials<<",\"accepted\":false,\"reason\":\"unsafe_projection\"}";continue;}
        Metrics m=validate(frames,temp,groups,T);
        trials<<",\"heldMedianBefore\":"<<m.before<<",\"heldMedianAfter\":"<<m.after<<",\"photoBefore\":"<<m.photoBefore
            <<",\"photoAfter\":"<<m.photoAfter<<",\"positivePhotoPairs\":"<<m.positive<<",\"photoPatches\":"<<m.patches
            <<",\"resolvedPriorConflicts\":"<<m.conflictResolved<<",\"poleScaleNeighbors\":"<<m.poleScaleNeighbors
            <<",\"poleScaleImprovedNeighbors\":"<<m.poleScaleGood<<",\"poleLogScaleErrorBefore\":"<<m.poleScaleBefore
            <<",\"poleLogScaleErrorAfter\":"<<m.poleScaleAfter<<",\"polePositionImprovedNeighbors\":"<<m.polePositionGood
            <<",\"polePositionRegressedNeighbors\":"<<m.polePositionBad<<",\"edges\":"<<m.edges;
        if(!m.valid){trials<<",\"accepted\":false,\"reason\":\"independent_geometry_or_texture_check\"}";continue;}
        Mat next=realCoverage(temp),gain,loss;bitwise_and(next,~old,gain);bitwise_and(old,~next,loss);
        int g=countNonZero(gain),l=countNonZero(loss),missing=next.total()-countNonZero(next);
        int nonFloorLoss=countNonZero(loss(Rect(0,0,loss.cols,loss.rows*3/4)));
        bool covered=nonFloorLoss<=40&&l<=std::max(48,int(g*.32))&&
            (out.oldMissing>256?g-l>=std::max(32,int(out.oldMissing*.12)):missing<=out.oldMissing+24);
        // The nadir is often shot closer to the floor than its neighbors.
        // A physically correct smaller footprint may reveal missing rays.
        // Allow that trade only when independent point spacing, position,
        // and texture all corroborate it, with NO new non-polar holes.
        // Reserve room in the 2% AI mask budget for foreground cleanup and
        // differences between this coarse estimate and final source sampling.
        const bool scaleVerified=m.poleScaleNeighbors>=2&&m.poleScaleGood>=2&&
            m.poleScaleBefore>=.035&&m.poleScaleAfter>=0&&m.poleScaleAfter<m.poleScaleBefore*.80&&
            m.polePositionGood>=2&&m.polePositionBad==0;
        const bool repair= !covered&&polarRepairAvailable&&scaleVerified&&nonFloorLoss==0&&
            missing<=int(old.total()*.008)&&missing-out.oldMissing<=int(old.total()*.002)&&
            l<=int(old.total()*.003);
        trials<<",\"gain\":"<<g<<",\"lost\":"<<l<<",\"nonFloorLoss\":"<<nonFloorLoss<<",\"newMissing\":"<<missing
             <<",\"poleScaleVerified\":"<<(scaleVerified?"true":"false")
             <<",\"polarRepairBudgetAccepted\":"<<(repair?"true":"false")
             <<",\"accepted\":"<<((covered||repair)?"true":"false")<<",\"reason\":\""
             <<(covered?"validated":repair?"validated_scale_with_polar_repair":"coverage_regression")<<"\"}";
        if(!covered&&!repair)continue;
        // Keep the original strict selection whenever it succeeds. Only
        // compare geometry-first repair candidates if none passes that path.
        double score=(m.before-m.after)*8.+(m.photoAfter-m.photoBefore);
        if(repair)score+=m.poleScaleBefore-m.poleScaleAfter;
        if(chosen.empty()||(selectedWithRepair&&!repair)||(selectedWithRepair==repair&&score>best)){
            best=score;chosen=std::move(temp);selected=m;selectedAi=config.ai&&usable>0;selectedWithRepair=repair;
            out.gain=g;out.lost=l;out.newMissing=missing;
        }
    }
    trials<<"]";out.applied=!chosen.empty();
    if(out.applied){
        frames=std::move(chosen);
        report(selectedWithRepair?"OpenCV: floor scale verified; retaining correct geometry and masking missing polar rays"
                                 :"OpenCV: joint ground registration accepted after independent texture and coverage checks");
    }
    else {out.newMissing=out.oldMissing;report("OpenCV: joint ground hypotheses rejected; retaining Build 230 fallback");}
    std::string poleCheck=R"({"applied":false,"reason":"no_joint_plane"})";
    // Do not refit the independently validated scale just to recover pixels.
    if(out.applied&&selectedWithRepair)poleCheck=R"({"applied":false,"reason":"preserve_independently_verified_pole_scale"})";
    else if(out.applied){
        report("OpenCV: checking floor pole against independent line continuations");
        try{
            auto candidate=frames;
            poleCheck=pole_lines::refine(candidate);
            Mat actual=realCoverage(candidate);
            out.gain=countNonZero(actual&~old);out.lost=countNonZero(old&~actual);
            out.newMissing=int(actual.total())-countNonZero(actual);
            frames=std::move(candidate);
        }catch(const std::exception&){poleCheck=R"({"applied":false,"reason":"line_check_failed"})";}
    }
    std::ostringstream log;log<<"{\"poleLineCheck\":"<<poleCheck<<",\"applied\":"<<(out.applied?"true":"false")<<",\"method\":\"cycle_consistent_surface_projective_graph\","
        <<"\"reason\":\""<<(out.applied?(selectedWithRepair?"validated_scale_with_polar_repair":"validated"):"no_safe_candidate")<<"\",\"groups\":"<<groups.size()
        <<",\"polarRepairAvailable\":"<<(polarRepairAvailable?"true":"false")
        <<",\"geometryFirstPolarRepair\":"<<(selectedWithRepair?"true":"false")
        <<",\"selectedPoleLogScaleErrorBefore\":"<<selected.poleScaleBefore
        <<",\"selectedPoleLogScaleErrorAfter\":"<<selected.poleScaleAfter
        <<",\"selectedPoleScaleImprovedNeighbors\":"<<selected.poleScaleGood
        <<",\"selectedAiGuidance\":"<<(selectedAi?"true":"false")<<",\"ringLinks\":8,\"poleNeighbors\":"<<poleNeighbors<<",\"middleAnchors\":"<<anchors.size()
        <<",\"validationPatchScales\":[0.018,0.024],\"oldMissing\":"<<out.oldMissing<<",\"newMissing\":"<<out.newMissing<<",\"gained\":"<<out.gain<<",\"lost\":"<<out.lost
        <<",\"aiRelativeDepth\":"<<(inferred?"true":"false")<<",\"depthInferred\":"<<inferred<<",\"depthReliablePlanes\":"<<usable
        <<",\"depthWeightedPoints\":"<<weighted<<",\"depthFrames\":[";
    bool first=true;for(int i=0;i<int(frames.size());++i)if(vars[i]>=0){if(!first)log<<",";first=false;
        auto& q=guides[i];log<<"{\"target\":"<<frames[i].target<<",\"inferred\":"<<(!q.depth.empty()?"true":"false")
            <<",\"reliable\":"<<(q.reliable?"true":"false")<<",\"samples\":"<<q.samples<<",\"held\":"<<q.held
            <<",\"error\":"<<q.error<<",\"depthRange\":"<<q.range<<"}";
    }
    log<<"],\"trials\":"<<trials.str()<<"}";out.diagnostics=log.str();return out;
}
} // namespace joint_ground
