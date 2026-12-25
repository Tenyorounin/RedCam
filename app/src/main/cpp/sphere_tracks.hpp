// Shared ground-plane structure graph. Original photographs are never
// deformed here: a rectified raster is used only for finding lines/junctions.
// A single joint fit estimates all nine ground mappings and shared lines.
#pragma once
namespace ground {
namespace tracks {
constexpr int N=1280;
constexpr double S=320.,C=N/2.;
using Params=Vec<double,8>;
struct Junction {
    Point2d p,d,e;int arms=0,l0=-1,l1=-1;
};
struct Patch {
    std::array<float,625> raw{},high{};
    std::array<uchar,625> valid{};
    bool ok=false;
};
struct View {
    Mat gray,mask;Rect roi;
    std::vector<Segment> lines;
    std::vector<Junction> junctions;
    std::vector<std::array<Patch,3>> patches;
    Point2d pivot;
};
inline Point2d mapped(const Matx33d& T,Point2d p){
    Point2d q;if(!project(T,p,q))return {1e6,1e6};return q;
}
inline Segment mapped(const Matx33d& T,Segment l){return {mapped(T,l.a),mapped(T,l.b)};}
inline double cross(Point2d a,Point2d b){return a.x*b.y-a.y*b.x;}
inline bool sample(const View& v,Point2d p,float& value){
    double x=p.x*S+C-v.roi.x,y=p.y*S+C-v.roi.y;
    int ix=int(std::floor(x)),iy=int(std::floor(y));
    if(ix<0||iy<0||ix+1>=v.gray.cols||iy+1>=v.gray.rows)return false;
    if(!v.mask.at<uchar>(iy,ix)||!v.mask.at<uchar>(iy+1,ix+1))return false;
    float fx=float(x-ix),fy=float(y-iy);
    value=(1-fy)*((1-fx)*v.gray.at<uchar>(iy,ix)+fx*v.gray.at<uchar>(iy,ix+1))
          +fy*((1-fx)*v.gray.at<uchar>(iy+1,ix)+fx*v.gray.at<uchar>(iy+1,ix+1));
    return true;
}
static Patch patch(const View& v,const Junction& j,double scale){
    Patch p;int count=0;double sum=0;
    for(int y=0;y<25;++y)for(int x=0;x<25;++x){
        int k=y*25+x;Point2d q=j.p+j.d*((x-12)*.095/12*scale)+j.e*((y-12)*.095/12*scale);
        if(sample(v,q,p.raw[k])){p.valid[k]=1;sum+=p.raw[k];++count;}
    }
    if(count<365)return p;
    Mat raw(25,25,CV_32F,p.raw.data()),low;
    for(int k=0;k<625;++k)if(!p.valid[k])p.raw[k]=float(sum/count);
    GaussianBlur(raw,low,Size(0,0),3.);
    for(int k=0;k<625;++k)p.high[k]=p.raw[k]-low.at<float>(k/25,k%25);
    p.ok=true;return p;
}
static double compare(const Patch& a,const Patch& b){
    if(!a.ok||!b.ok)return -2;
    double sa=0,sb=0,aa=0,bb=0,ab=0,ha=0,hb=0,haa=0,hbb=0,hab=0;int n=0;
    for(int k=0;k<625;++k)if(a.valid[k]&&b.valid[k]){
        double x=a.raw[k],y=b.raw[k],u=a.high[k],v=b.high[k];
        sa+=x;sb+=y;aa+=x*x;bb+=y*y;ab+=x*y;
        ha+=u;hb+=v;haa+=u*u;hbb+=v*v;hab+=u*v;++n;
    }
    if(n<300)return -2;
    auto corr=[&](double a,double b,double aa,double bb,double ab){
        double va=aa-a*a/n,vb=bb-b*b/n;
        return va>n*.5&&vb>n*.5?(ab-a*b/n)/std::sqrt(va*vb):-2.;
    };
    double r=corr(sa,sb,aa,bb,ab),h=corr(ha,hb,haa,hbb,hab);
    return r< -1||h< -1?-2:.5*(r+h);
}
static View measure(const Mat& image,const Matx33d& plane){
    View v;Mat gray,srcMask(image.size(),CV_8U),mask,raw,smoothed;
    cvtColor(image,gray,COLOR_BGR2GRAY);
    for(int y=0;y<image.rows;++y){uchar* row=srcMask.ptr<uchar>(y);
        for(int x=0;x<image.cols;++x)row[x]=(plane(2,0)*x+plane(2,1)*y+plane(2,2)>.035)?255:0;}
    Matx33d R(S,0,C,0,S,C,0,0,1);
    warpPerspective(gray,raw,Mat(R*plane),Size(N,N),INTER_LINEAR);
    warpPerspective(srcMask,mask,Mat(R*plane),Size(N,N),INTER_NEAREST);
    erode(mask,mask,getStructuringElement(MORPH_RECT,Size(13,13)));
    if(countNonZero(mask)<300)return v;
    v.roi=boundingRect(mask);v.mask=mask(v.roi).clone();
    GaussianBlur(raw,smoothed,Size(0,0),1.15);v.gray=smoothed(v.roi).clone();
    v.pivot={(v.roi.x+v.roi.width*.5-C)/S,(v.roi.y+v.roi.height*.5-C)/S};
    std::vector<Vec4f> segments;
    createLineSegmentDetector(LSD_REFINE_STD)->detect(smoothed,segments);
    // Complement segmented LSD lines with longer continuous edge fragments.
    Mat edges;Canny(smoothed,edges,28,75);bitwise_and(edges,mask,edges);
    std::vector<Vec4i> hough;HoughLinesP(edges,hough,1,CV_PI/180,26,30,11);
    for(auto l:hough)segments.emplace_back(float(l[0]),float(l[1]),float(l[2]),float(l[3]));
    auto valid=[&](Point2d p){
        int x=int(std::round(p.x)),y=int(std::round(p.y));
        return x>=0&&y>=0&&x<N&&y<N&&mask.at<uchar>(y,x);
    };
    std::vector<Segment> candidates;
    for(auto l:segments){
        Point2d a(l[0],l[1]),b(l[2],l[3]);
        if(norm(a-b)<.095*S||!valid(a)||!valid(b)||!valid((a+b)*.5))continue;
        candidates.push_back({(a-Point2d(C,C))/S,(b-Point2d(C,C))/S});
    }
    std::sort(candidates.begin(),candidates.end(),[](Segment a,Segment b){return norm(a.b-a.a)>norm(b.b-b.a);});
    for(auto l:candidates){
        Point2d d=l.b-l.a;double len=norm(d);d*=1/len;Point2d n(-d.y,d.x);bool dup=false;
        for(auto q:v.lines){
            Point2d e=q.b-q.a;double qlen=norm(e);e*=1/qlen;
            Point2d shift=(q.a+q.b-l.a-l.b)*.5;
            if(std::abs(d.dot(e))>.995&&std::abs(n.dot(shift))<.018&&std::abs(d.dot(shift))<.40*(len+qlen)){dup=true;break;}
        }
        if(!dup)v.lines.push_back(l);if(v.lines.size()>=105)break;
    }
    for(int i=0;i<int(v.lines.size())&&v.junctions.size()<64;++i)for(int j=i+1;j<int(v.lines.size());++j){
        Segment a=v.lines[i],b=v.lines[j];Point2d d=a.b-a.a,e=b.b-b.a;double ld=norm(d),le=norm(e);
        d*=1/ld;e*=1/le;if(std::abs(d.dot(e))>.25)continue;
        double det=cross(d,e);if(std::abs(det)<.8)continue;
        double t=cross(b.a-a.a,e)/det,u=cross(b.a-a.a,d)/det;
        // t*d - u*e = b.a-a.a; u=cross(b.a-a.a,d)/cross(d,e).
        if(t<-.035||t>ld+.035||u<-.035||u>le+.035)continue;
        if(std::min(t,ld-t)<.025&&std::min(u,le-u)<.025)continue;
        Point2d p=a.a+d*t;int l0=i,l1=j;
        if(std::abs(d.x)<std::abs(d.y)){std::swap(d,e);std::swap(t,u);std::swap(ld,le);std::swap(l0,l1);}
        if(d.x<0){d=-d;t=ld-t;}if(e.y<0){e=-e;u=le-u;}
        int arms=(t>.055?1:0)|(ld-t>.055?2:0)|(u>.055?4:0)|(le-u>.055?8:0);
        int count=0;for(int z=0;z<4;++z)count+=(arms>>z)&1;if(count<3)continue;
        bool duplicate=false;for(auto q:v.junctions)if(norm(q.p-p)<.025){duplicate=true;break;}
        if(!duplicate)v.junctions.push_back({p,d,e,arms,l0,l1});
        if(v.junctions.size()>=64)break;
    }
    if(v.junctions.size()>64)v.junctions.resize(64);
    for(auto j:v.junctions)v.patches.push_back({patch(v,j,.87),patch(v,j,1.),patch(v,j,1.13)});
    return v;
}
struct Group {
    int a=-1,b=-1;bool established=false,junction=false;
    double weight=1.;
    std::vector<Point2d> p,q;
};
struct JMatch {int a,b,i,j;double score;};
struct LineMatch {int a,b,i,j;double score;bool held=false;};
struct LineTrack {std::vector<std::pair<int,int>> lines;};
static void sortGroup(Group& g){
    std::vector<int> ix(g.p.size());for(int k=0;k<int(ix.size());++k)ix[k]=k;
    std::sort(ix.begin(),ix.end(),[&](int a,int b){return g.p[a].x+.53*g.p[a].y<g.p[b].x+.53*g.p[b].y;});
    auto p=g.p,q=g.q;g.p.clear();g.q.clear();
    const size_t count=std::min<size_t>(64,ix.size());
    for(size_t k=0;k<count;++k){
        size_t t=count>1?k*(ix.size()-1)/(count-1):0;g.p.push_back(p[ix[t]]);g.q.push_back(q[ix[t]]);
    }
}
inline bool heldPoint(const Group& g,size_t k){return g.p.size()>=3?k%3==2:g.p.size()==2&&k==1;}
static bool rawGroup(const Edge& e,const std::vector<Matx33d>& plane,Group& g){
    g.a=e.a;g.b=e.b;g.established=e.used;g.p.clear();g.q.clear();
    for(size_t k=0;k<e.pa.size();++k){
        Point2d p,q;
        if(project(plane[e.a],e.pa[k],p)&&project(plane[e.b],e.pb[k],q)&&norm(p)<3.1&&norm(q)<3.1){
            g.p.push_back(p);g.q.push_back(q);
        }
    }return g.p.size()>=8;
}
static bool guidance(const Group& g,Matx33d& H) {
    std::vector<Point2f> a,b;for(size_t k=0;k<g.p.size();++k){a.emplace_back(g.p[k]);b.emplace_back(g.q[k]);}
    Mat mask,m=estimateAffinePartial2D(a,b,mask,RANSAC,.027,1000,.995,10);
    if(m.empty()||mask.empty()||countNonZero(mask)<std::max(a.size()>=8?7:3,int(.65*a.size())))return false;
    m.convertTo(m,CV_64F);
    H=Matx33d(m.at<double>(0,0),m.at<double>(0,1),m.at<double>(0,2),
              m.at<double>(1,0),m.at<double>(1,1),m.at<double>(1,2),0,0,1);
    return std::hypot(H(0,0),H(1,0))>.70&&std::hypot(H(0,0),H(1,0))<1.35;
}
static std::vector<JMatch> matchJunctions(int i,int j,const View& a,const View& b,const Group* guide){
    Matx33d H=Matx33d::eye();bool guided=guide&&guidance(*guide,H);
    struct Match{int k=-1;double score=-2;};
    auto direction=[&](const View& u,const View& v,const Matx33d& T){
        std::vector<Match> out(u.junctions.size());
        for(int k=0;k<int(u.junctions.size());++k){
            auto p=u.junctions[k];double best=-2,second=-2;int at=-1;
            for(int l=0;l<int(v.junctions.size());++l){
                auto q=v.junctions[l];if(norm(p.p-q.p)>.38||p.d.dot(q.d)<.96||p.e.dot(q.e)<.96)continue;
                if(guided&&norm(mapped(T,p.p)-q.p)>.075)continue;
                int diff=p.arms^q.arms,count=0;for(int z=0;z<4;++z)count+=(diff>>z)&1;if(count>1)continue;
                double s=-2;for(int scale=0;scale<3;++scale)s=std::max(s,compare(u.patches[k][1],v.patches[l][scale]));
                if(s>best){second=best;best=s;at=l;}else second=std::max(second,s);
            }
            if(at>=0&&best>=.50&&best-second>=.09)out[k]={at,best};
        }return out;
    };
    auto ab=direction(a,b,H),ba=direction(b,a,H.inv());
    std::vector<JMatch> out;
    for(int k=0;k<int(ab.size());++k){auto m=ab[k];if(m.k>=0&&ba[m.k].k==k)out.push_back({i,j,k,m.k,std::min(m.score,ba[m.k].score)});}
    return out;
}
inline Matx33d transform(const Params& p,Point2d pivot){
    Matx33d shift(1,0,pivot.x,0,1,pivot.y,0,0,1);
    return shift*Matx33d(1+p[0],p[1],p[2],p[3],1+p[4],p[5],p[6],p[7],1)*shift.inv();
}
inline bool near(const View& v,Segment l) {
    for(int k=0;k<=4;++k){float value;if(sample(v,(l.a*(4-k)+l.b*k)/4.,value))return true;}return false;
}
static std::pair<int,double> lineCandidate(Segment l,const std::vector<Segment>& b){
    Point2d u=l.b-l.a;double len=norm(u);if(len<.05)return {-1,1};u*=1/len;
    std::vector<std::pair<int,double>> c;
    for(int k=0;k<int(b.size());++k){
        auto q=b[k];Point2d d=q.b-q.a;double length=norm(d);if(length<.05)continue;d*=1/length;
        double dot=std::abs(d.dot(u));if(dot<.975)continue;
        Point2d n(-d.y,d.x);double a=(l.a-q.a).dot(d),b=(l.b-q.a).dot(d);
        double ov=std::min(std::max(a,b),length)-std::max(std::min(a,b),0.);
        if(ov<.035||ov<.22*std::min(len,length))continue;
        double na=std::abs((l.a-q.a).dot(n)),nb=std::abs((l.b-q.a).dot(n));
        if(std::max(na,nb)>.105)continue;
        c.emplace_back(k,.5*(na+nb)+.7*(1-dot));
    }
    if(c.empty())return {-1,1};
    std::sort(c.begin(),c.end(),[](auto a,auto b){return a.second<b.second;});
    if(c[0].second>.07)return {-1,1};
    auto q=b[c[0].first];Point2d d=q.b-q.a;d*=1/norm(d);Point2d normal(-d.y,d.x);
    for(size_t k=1;k<c.size()&&c[k].second-c[0].second<.016;++k){
        auto r=b[c[k].first];if(std::abs(normal.dot((r.a+r.b-q.a-q.b)*.5))>.025)return {-1,1};
    }return c[0];
}
static double lineError(Segment a,Segment b){
    Point2d u=a.b-a.a,v=b.b-b.a;u*=1/std::max(1e-7,norm(u));v*=1/std::max(1e-7,norm(v));
    Point2d n(-u.y,u.x),m(-v.y,v.x);
    return .25*(std::abs((b.a-a.a).dot(n))+std::abs((b.b-a.a).dot(n))+
        std::abs((a.a-b.a).dot(m))+std::abs((a.b-b.a).dot(m)));
}
// Union line observations into shared tracks while rejecting contradictory
// identities (a track cannot contain two different lines from one image).
static std::vector<LineTrack> buildTracks(const std::vector<LineMatch>& matches,int n){
    std::vector<LineTrack> ts;
    for(auto m:matches){
        if(m.held)continue;
        std::pair<int,int> a(m.a,m.i),b(m.b,m.j);int u=-1,v=-1;
        for(int k=0;k<int(ts.size());++k){
            if(std::find(ts[k].lines.begin(),ts[k].lines.end(),a)!=ts[k].lines.end())u=k;
            if(std::find(ts[k].lines.begin(),ts[k].lines.end(),b)!=ts[k].lines.end())v=k;
        }
        if(u==v&&u>=0)continue;
        auto conflict=[](const LineTrack& t,std::pair<int,int> x){
            return std::any_of(t.lines.begin(),t.lines.end(),[&](auto q){return q.first==x.first&&q.second!=x.second;});
        };
        if(u<0&&v<0)ts.push_back({{a,b}});
        else if(u>=0&&v<0){if(!conflict(ts[u],b))ts[u].lines.push_back(b);}
        else if(v>=0&&u<0){if(!conflict(ts[v],a))ts[v].lines.push_back(a);}
        else{
            bool ok=true;for(auto x:ts[v].lines)if(conflict(ts[u],x))ok=false;
            if(ok){ts[u].lines.insert(ts[u].lines.end(),ts[v].lines.begin(),ts[v].lines.end());ts[v].lines.clear();}
        }
    }
    ts.erase(std::remove_if(ts.begin(),ts.end(),[](const LineTrack& t){return t.lines.size()<2;}),ts.end());
    return ts;
}
struct Eval {
    Point2d p;std::array<double,8> x{},y{};
};
static Eval evaluate(const Params& p,Point2d a,Point2d pivot){
    double x=a.x-pivot.x,y=a.y-pivot.y,den=1+p[6]*x+p[7]*y;
    if(std::abs(den)<.3)den=den<0?-.3:.3;
    double u=((1+p[0])*x+p[1]*y+p[2])/den,v=(p[3]*x+(1+p[4])*y+p[5])/den;
    Eval e;e.p={u+pivot.x,v+pivot.y};e.x={x/den,y/den,1/den,0,0,0,-u*x/den,-u*y/den};
    e.y={0,0,0,x/den,y/den,1/den,-v*x/den,-v*y/den};return e;
}
static std::vector<Matx33d> optimize(const std::vector<View>& views,const std::vector<Group>& groups,
                    const std::vector<LineTrack>& lines,const std::vector<int>& vars,
                    double strength,bool projective) {
    int nv=0;for(int v:vars)nv=std::max(nv,v+1);
    int d=projective?8:6,dim=nv*d;
    std::vector<Params> values(views.size(),Params::all(0));
    std::vector<Matx33d> result(views.size(),Matx33d::eye());
    if(dim==0)return result;
    auto ev=[&](int i,Point2d p){return evaluate(values[i],p,views[i].pivot);};
    for(int pass=0;pass<12;++pass){
        Mat A=Mat::zeros(dim,dim,CV_64F),B=Mat::zeros(dim,1,CV_64F);
        using Row=std::vector<std::pair<int,double>>;
        auto row=[&](const Row& v,double err,double w){
            for(auto a:v){B.at<double>(a.first)-=w*a.second*err;
                for(auto b:v)A.at<double>(a.first,b.first)+=w*a.second*b.second;}
        };
        auto add=[&](Row& r,int i,const Eval& e,double nx,double ny,double sign){
            if(vars[i]<0)return;
            for(int k=0;k<d;++k)r.emplace_back(vars[i]*d+k,sign*(nx*e.x[k]+ny*e.y[k]));
        };
        for(int i=0;i<int(views.size());++i)if(vars[i]>=0)
            for(int k=0;k<d;++k)row({{vars[i]*d+k,1.}},values[i][k],k>=6?.04:.025);
        for(const auto& g:groups){
            double w0=g.weight/std::max<size_t>(1,g.p.size());
            for(size_t k=0;k<g.p.size();++k){
                if(heldPoint(g,k))continue;
                Eval a=ev(g.a,g.p[k]),b=ev(g.b,g.q[k]);Point2d err=a.p-b.p;
                double w=w0*std::min(1.,.045/std::max(1e-6,norm(err)));
                for(int axis=0;axis<2;++axis){Row r;add(r,g.a,a,axis?0:1,axis?1:0,1);add(r,g.b,b,axis?0:1,axis?1:0,-1);
                    row(r,axis?err.y:err.x,w);}
            }
            // The pole's local scale is measured from true point separations,
            // not from a desired coverage area. Centroids may move jointly.
            if(g.established&&(views[g.a].lines.size()>0)&&(vars[g.a]>=0||vars[g.b]>=0)){
                // Only small, real feature separations constrain local metric.
                for(size_t k=0;k+3<g.p.size();k+=3){
                    size_t l=k+3;if(heldPoint(g,k)||heldPoint(g,l))continue;
                    double len=norm(g.p[k]-g.p[l]);if(len<.018||len>.30)continue;
                    auto a=ev(g.a,g.p[k]),a2=ev(g.a,g.p[l]),b=ev(g.b,g.q[k]),b2=ev(g.b,g.q[l]);
                    Point2d e=(a.p-a2.p)-(b.p-b2.p);
                    for(int axis=0;axis<2;++axis){double x=axis?0:1,y=axis?1:0;Row r;
                        add(r,g.a,a,x,y,1);add(r,g.a,a2,x,y,-1);add(r,g.b,b,x,y,-1);add(r,g.b,b2,x,y,1);
                        row(r,axis?e.y:e.x,w0*.5*std::min(1.,.025/std::max(1e-6,norm(e))));}
                }
            }
        }
        // Shared physical line variables: fit one normal and offset to
        // ALL current observations, then constrain perpendicular residuals.
        // This permits different visible endpoints of the same actual line.
        for(const auto& track:lines){
            std::vector<std::pair<int,Point2d>> samples;
            Point2d mean;double total=0;
            for(auto id:track.lines){auto l=views[id.first].lines[id.second];
                for(auto q:{l.a,l.b}){double w=vars[id.first]<0?2.:1.;mean+=ev(id.first,q).p*w;total+=w;samples.push_back({id.first,q});}}
            if(total<4)continue;mean*=1/total;
            double xx=0,xy=0,yy=0;
            for(auto s:samples){Point2d p=ev(s.first,s.second).p-mean;double w=vars[s.first]<0?2.:1.;xx+=w*p.x*p.x;xy+=w*p.x*p.y;yy+=w*p.y*p.y;}
            double angle=.5*std::atan2(2*xy,xx-yy);Point2d normal(-std::sin(angle),std::cos(angle));
            for(auto s:samples){auto e=ev(s.first,s.second);double err=(e.p-mean).dot(normal);Row r;
                add(r,s.first,e,normal.x,normal.y,1);
                row(r,err,strength/std::max<size_t>(2,samples.size())*std::min(1.,.035/std::max(1e-6,std::abs(err))));}
        }
        Mat step;if(!cv::solve(A,B,step,DECOMP_SVD))break;
        double maxChange=0;
        for(int i=0;i<int(views.size());++i)if(vars[i]>=0)for(int k=0;k<d;++k){
            double delta=std::max(-.04,std::min(.04,step.at<double>(vars[i]*d+k)))*.85;
            double limit=k==2||k==5?.22:(k>=6?.10:.16);
            values[i][k]=std::max(-limit,std::min(limit,values[i][k]+delta));maxChange=std::max(maxChange,std::abs(delta));
        }
        if(maxChange<1e-5)break;
    }
    for(int i=0;i<int(views.size());++i)if(vars[i]>=0)result[i]=transform(values[i],views[i].pivot);
    return result;
}
static bool bounded(const Matx33d& T,const View& v,double& scale){
    std::vector<double> scales;std::vector<Point2d> points{v.pivot};
    for(auto l:v.lines){points.push_back(l.a);points.push_back(l.b);}
    for(auto p:points){
        Point2d q=mapped(T,p),x=(mapped(T,p+Point2d(.002,0))-q)*500.,y=(mapped(T,p+Point2d(0,.002))-q)*500.;
        double det=cross(x,y),tr=x.dot(x)+y.dot(y);if(det<=0||!std::isfinite(det)||!std::isfinite(tr)||norm(q-p)>.31)return false;
        double delta=std::sqrt(std::max(0.,tr*tr-4*det*det)),hi=std::sqrt((tr+delta)*.5),lo=std::sqrt(std::max(0.,(tr-delta)*.5));
        if(lo<.77||hi>1.24||hi/lo>1.27)return false;scales.push_back(std::sqrt(det));
    }scale=median(scales);return true;
}
static bool safeProjection(const Matx33d& P,const Mat& image,const detail::CameraParams& camera) {
    double w=image.cols-1,h=image.rows-1;Matx33d px(w,0,0,0,h,0,0,0,1);
    Matx33d world=Matx33d(1,0,0,0,0,1,0,1,0)*mat33(camera.R)*mat33(camera.K()).inv()*px;
    Matx33d inverse=(px.inv()*P.inv()*world).inv();double minx=1e10,maxx=-1e10,miny=1e10,maxy=-1e10,sign=0;
    for(Point2d p:{Point2d(0,0),Point2d(0,1),Point2d(1,0),Point2d(1,1)}){
        Vec3d z=inverse*Vec3d(p.x,p.y,1);if(!std::isfinite(z[2])||std::abs(z[2])<1e-8||(sign!=0&&sign*z[2]<0))return false;
        sign=z[2];double x=z[0]/z[2],y=z[1]/z[2];
        if(!std::isfinite(x)||!std::isfinite(y)||x< -1.5||x>2.5||y< -1.5||y>2.5)return false;
        minx=std::min(minx,x);maxx=std::max(maxx,x);miny=std::min(miny,y);maxy=std::max(maxy,y);
    }return maxx-minx<=3.2&&maxy-miny<=3.2;
}
} // namespace tracks
static void refineSharedStructure(Model& model,const std::vector<Mat>& images,
                                  const std::vector<detail::CameraParams>& cameras,const std::vector<int>& included,
                                  std::vector<Placement>& placed,const std::function<void(const std::string&)>& report,bool allowPartial=false) {
    using namespace tracks;
    int n=int(placed.size());if(!model.ready||n!=28||included.size()!=placed.size()||model.ids.size()!=placed.size())return;
    std::vector<int> ci(n,-1),byId(28,-1),vars(n,-1);
    for(int i=0;i<n;++i){if(model.ids[i]<0||model.ids[i]>=28)return;ci[included[i]]=i;byId[model.ids[i]]=i;}
    int nv=0;std::vector<Matx33d> plane(n,Matx33d::eye());std::vector<uchar> enabled(n,0);
    for(int i=0;i<n;++i){
        if(model.ids[i]<=8){if(!placed[i].active){if(!allowPartial)return;continue;}enabled[i]=1;vars[i]=nv++;plane[i]=placed[i].sourceToWorld;}
        else if(model.ids[i]<=18){enabled[i]=1;auto& c=cameras[ci[i]];plane[i]=Matx33d(1,0,0,0,0,1,0,1,0)*mat33(c.R)*mat33(c.K()).inv();}
    }
    if(allowPartial?nv<3:nv!=9)return;
    report("OpenCV: detecting shared ground lines and junction patterns");
    std::vector<View> views(n);int lineCount=0,junctionCount=0;
    for(int i=0;i<n;++i)if(enabled[i]){
        views[i]=measure(images[i],plane[i]);lineCount+=int(views[i].lines.size());junctionCount+=int(views[i].junctions.size());
    }
    std::vector<Group> groups;
    std::vector<JMatch> junctions;
    std::vector<std::pair<int,int>> pairs;
    std::vector<int> rawIndex(n*n,-1),strongIndex(n*n,-1);
    // Preserve all existing verified image relationships, including a
    // previously corroborated pole neighbor. Do not invent point matches.
    for(int k=0;k<int(model.edges.size());++k){
        const auto& e=model.edges[k];if(!enabled[e.a]||!enabled[e.b]||e.pa.size()<8)continue;
        bool known=e.used;
        for(int id:{e.a,e.b})if(model.ids[id]==0&&placed[id].weakRefitApplied){
            int other=e.a==id?e.b:e.a;
            for(auto c:placed[id].weakChecks)if(c.target==model.ids[other]&&!c.used&&c.after>=0&&c.after<.04&&size_t(c.points)==e.pa.size())known=true;
        }
        bool tentative=e.reason=="insufficient_line_support"||e.reason=="poor_ground_consensus";
        if(!known&&(!tentative||e.error<0||e.error>3.2||e.ratio<.28))continue;
        int at=e.a*n+e.b;
        if(known&&(strongIndex[at]<0||model.edges[strongIndex[at]].pa.size()<e.pa.size()))strongIndex[at]=k;
        if(rawIndex[at]<0||model.edges[rawIndex[at]].pa.size()<e.pa.size())rawIndex[at]=k;
    }
    for(int a=0;a<n;++a)for(int b=a+1;b<n;++b){
        if(!enabled[a]||!enabled[b]||std::min(model.ids[a],model.ids[b])>8)continue;
        int at=a*n+b,raw=rawIndex[at],strong=strongIndex[at];
        int ta=model.ids[a],tb=model.ids[b];bool ring=ta>=1&&ta<=8&&tb>=1&&tb<=8&&(std::abs(ta-tb)==1||std::abs(ta-tb)==7);
        bool pole=std::min(ta,tb)==0&&std::max(ta,tb)<=8;
        if(raw<0&&!ring&&!pole)continue;pairs.emplace_back(a,b);
        Group known;bool haveStrong=strong>=0&&rawGroup(model.edges[strong],plane,known);
        if(haveStrong){known.established=true;known.weight=.90;sortGroup(known);groups.push_back(known);}
        Group tentative;bool haveRaw=raw>=0&&rawGroup(model.edges[raw],plane,tentative);
        const Group* prior=haveStrong?&known:(haveRaw?&tentative:nullptr);
        auto matches=matchJunctions(a,b,views[a],views[b],prior);
        // Independent junction context corroborates the tentative point set.
        // A repeated tile may fit a point-only transform, but it must also
        // match the same T/cross junction and surrounding material.
        Matx33d guide;bool hasGuide=prior&&guidance(*prior,guide);
        std::vector<JMatch> confirmed;
        for(auto m:matches){
            if(hasGuide&&norm(mapped(guide,views[a].junctions[m.i].p)-views[b].junctions[m.j].p)>.045)continue;
            confirmed.push_back(m);
        }
        if(!hasGuide){
            if(confirmed.size()<3)continue;
            Group trial;trial.a=a;trial.b=b;for(auto m:confirmed){trial.p.push_back(views[a].junctions[m.i].p);trial.q.push_back(views[b].junctions[m.j].p);}
            std::vector<Point2f> p;for(auto q:trial.p)p.emplace_back(q);std::vector<Point2f> hull;convexHull(p,hull);
            if(hull.size()<3||contourArea(hull)<.002||!guidance(trial,guide))continue;
            confirmed.erase(std::remove_if(confirmed.begin(),confirmed.end(),[&](const JMatch& m){
                return norm(mapped(guide,views[a].junctions[m.i].p)-views[b].junctions[m.j].p)>.035;
            }),confirmed.end());
            if(confirmed.size()<3)continue;
        }
        if(confirmed.empty()||(!haveStrong&&confirmed.size()<2&&confirmed[0].score<.73))continue;
        if(!haveStrong&&haveRaw&&hasGuide){tentative.established=false;tentative.weight=.78;sortGroup(tentative);groups.push_back(tentative);}
        Group jp;jp.a=a;jp.b=b;jp.junction=true;jp.weight=.8;
        for(auto m:confirmed){jp.p.push_back(views[a].junctions[m.i].p);jp.q.push_back(views[b].junctions[m.j].p);junctions.push_back(m);}
        sortGroup(jp);groups.push_back(std::move(jp));
    }
    if(junctions.size()<3){
        model.jointDiagnostics="{\"applied\":false,\"reason\":\"insufficient_distinct_junction_matches\",\"lines\":"+std::to_string(lineCount)+",\"junctions\":"+std::to_string(junctionCount)+",\"matchedJunctions\":"+std::to_string(junctions.size())+"}";return;
    }
    report("OpenCV: jointly estimating ground geometry from matched junctions");
    auto initial=optimize(views,groups,{},vars,0.,true);
    // Once the shared junction fit predicts the correct physical location,
    // find continuous line identities across the plane. Matching is done
    // once, before the final fit; held-out lines are not fitted.
    std::vector<LineMatch> matches;
    for(auto pair:pairs){
        int a=pair.first,b=pair.second;std::vector<Segment> u,v;
        for(auto l:views[a].lines)u.push_back(mapped(initial[a],l));
        for(auto l:views[b].lines)v.push_back(mapped(initial[b],l));
        std::vector<std::pair<int,double>> ab,ba;
        for(auto l:u)ab.push_back(lineCandidate(l,v));for(auto l:v)ba.push_back(lineCandidate(l,u));
        std::vector<LineMatch> m;
        for(int k=0;k<int(ab.size());++k){int l=ab[k].first;if(l>=0&&ba[l].first==k)m.push_back({a,b,k,l,ab[k].second,false});}
        bool anchored=std::any_of(groups.begin(),groups.end(),[&](const Group& g){return g.a==a&&g.b==b;});
        if(m.size()<(anchored?2u:3u))continue;
        if(!anchored){
            bool two=false;for(auto x:m)for(auto y:m){
                Point2d d=u[x.i].b-u[x.i].a,e=u[y.i].b-u[y.i].a;
                if(std::abs(d.dot(e)/(norm(d)*norm(e)))<.35)two=true;
            }if(!two)continue;
        }
        std::sort(m.begin(),m.end(),[&](const LineMatch& x,const LineMatch& y){
            Point2d p=(u[x.i].a+u[x.i].b)*.5,q=(u[y.i].a+u[y.i].b)*.5;
            return p.x+.53*p.y<q.x+.53*q.y;
        });
        for(size_t k=0;k<m.size();++k){m[k].held=m.size()>=3&&k%3==2;matches.push_back(m[k]);}
    }
    // Exclude entire validation lines, not merely the pair edge: a line
    // in a different training track would leak the held-out observation.
    bool changed=true;
    while(changed){changed=false;
        for(auto& m:matches)if(!m.held)for(const auto& h:matches)
            if(h.held&&((m.a==h.a&&m.i==h.i)||(m.a==h.b&&m.i==h.j)||(m.b==h.a&&m.j==h.i)||(m.b==h.b&&m.j==h.j))) {m.held=true;changed=true;break;}}
    
    auto lineTracks=buildTracks(matches,n);
    int heldLines=0;for(auto m:matches)heldLines+=m.held;
    if(lineTracks.size()<4||heldLines<4){
        model.jointDiagnostics="{\"applied\":false,\"reason\":\"insufficient_independent_line_tracks\",\"detectedLines\":"+std::to_string(lineCount)+
            ",\"detectedJunctions\":"+std::to_string(junctionCount)+",\"matchedJunctions\":"+std::to_string(junctions.size())+
            ",\"trainingLineTracks\":"+std::to_string(lineTracks.size())+",\"heldOutLines\":"+std::to_string(heldLines)+"}";return;
    }
    report("OpenCV: solving "+std::to_string(lineTracks.size())+" shared physical line tracks");
    struct Score {double score=-1e9,pointBefore=0,pointAfter=0,lineBefore=0,lineAfter=0,estBefore=0,estAfter=0;int pointCount=0,lineCount=0;std::string reason="rejected";};
    std::vector<Matx33d> I(n,Matx33d::eye());
    auto verify=[&](const std::vector<Matx33d>& T){
        Score s;
        for(int i=0;i<n;++i)if(vars[i]>=0){double scale;
            if(!bounded(T[i],views[i],scale)||!safeProjection(T[i]*plane[i],images[i],cameras[ci[i]])){s.reason="projection_bounds";return s;}}
        int established=0;
        for(const auto& g:groups){
            std::vector<double> before,after;
            for(size_t k=0;k<g.p.size();++k)if(heldPoint(g,k)){
                before.push_back(norm(g.p[k]-g.q[k]));
                after.push_back(norm(mapped(T[g.a],g.p[k])-mapped(T[g.b],g.q[k])));}
            if(before.empty())continue;double b=median(before),a=median(after);
            if(g.established){
                ++established;s.estBefore+=b;s.estAfter+=a;
                if(a>std::max(.037,b+.018)){s.reason="established_point_group_regressed";return s;}
            }else{s.pointBefore+=b;s.pointAfter+=a;++s.pointCount;}
        }
        if(established){s.estBefore/=established;s.estAfter/=established;}
        if(s.estAfter>s.estBefore+.008){s.reason="established_points_global_regression";return s;}
        if(s.pointCount){s.pointBefore/=s.pointCount;s.pointAfter/=s.pointCount;}
        for(auto m:matches)if(m.held){
            auto a=views[m.a].lines[m.i],b=views[m.b].lines[m.j];
            s.lineBefore+=lineError(a,b);s.lineAfter+=lineError(mapped(T[m.a],a),mapped(T[m.b],b));++s.lineCount;
        }
        if(s.lineCount){s.lineBefore/=s.lineCount;s.lineAfter/=s.lineCount;}
        if(s.pointCount<2||s.pointBefore-s.pointAfter<std::max(.0015,s.pointBefore*.08)||s.pointAfter>s.pointBefore*.92){s.reason="held_out_point_evidence_not_improved";return s;}
        if(s.lineCount<4||s.lineBefore-s.lineAfter<std::max(.001,s.lineBefore*.06)||s.lineAfter>s.lineBefore*.94){s.reason="held_out_line_continuity_not_improved";return s;}
        s.score=(s.pointBefore-s.pointAfter)+(s.lineBefore-s.lineAfter)-2*std::max(0.,s.estAfter-s.estBefore);
        s.reason="validated_shared_geometry";return s;
    };
    Score best;std::vector<Matx33d> chosen=I;
    int candidates=0,projectionRejected=0,establishedRejected=0;
    // A valid full-strength structural fit may still project a corner
    // outside its original camera footprint. Search smaller steps toward
    // the identity instead of discarding all 165 measured line tracks.
    // Each trial is checked against independent point AND line evidence.
    for(bool projective:{false,true})for(double strength:{.04,.09,.18}){
        const auto proposed=optimize(views,groups,lineTracks,vars,strength,projective);
        for(double alpha:{1.0,.75,.5,.35,.25,.125,.0625}){
            std::vector<Matx33d> trial(n,Matx33d::eye());
            for(int i=0;i<n;++i)if(vars[i]>=0){
                const Matx33d H=proposed[i];
                const double normal=H(2,2);
                if(!std::isfinite(normal)||std::abs(normal)<1e-9)continue;
                trial[i]=Matx33d::eye()*(1.-alpha)+(H*(1./normal))*alpha;
            }
            const auto score=verify(trial);++candidates;
            if(score.reason=="projection_bounds")++projectionRejected;
            if(score.reason=="established_point_group_regressed"||
               score.reason=="established_points_global_regression")++establishedRejected;
            if(score.score>best.score){best=score;chosen=std::move(trial);}
            else if(best.score<=-1e8)best=score;
        }
    }
    report("OpenCV: structural fit evaluated "+std::to_string(candidates)+
           " bounded candidates; projection rejected="+std::to_string(projectionRejected)+
           " established-point rejected="+std::to_string(establishedRejected));
    bool applied=best.score>-1e8;
    if(applied)for(int i=0;i<n;++i)if(vars[i]>=0){double scale=1;bounded(chosen[i],views[i],scale);placed[i].sourceToWorld=chosen[i]*plane[i];placed[i].scale*=scale;}
    std::ostringstream out;out<<"{\"applied\":"<<(applied?"true":"false")<<",\"reason\":\""<<best.reason
        <<"\",\"detectedLines\":"<<lineCount<<",\"detectedJunctions\":"<<junctionCount<<",\"matchedJunctions\":"<<junctions.size()
        <<",\"pointGroups\":"<<groups.size()<<",\"lineMatches\":"<<matches.size()<<",\"trainingLineTracks\":"<<lineTracks.size()<<",\"heldOutLines\":"<<heldLines
        <<",\"pointBefore\":"<<best.pointBefore<<",\"pointAfter\":"<<best.pointAfter<<",\"establishedBefore\":"<<best.estBefore<<",\"establishedAfter\":"<<best.estAfter
        <<",\"lineBefore\":"<<best.lineBefore<<",\"lineAfter\":"<<best.lineAfter<<",\"junctionMatches\":[";
    for(size_t k=0;k<junctions.size();++k){if(k)out<<",";auto m=junctions[k];auto a=views[m.a].junctions[m.i].p,b=views[m.b].junctions[m.j].p;
        out<<"["<<model.ids[m.a]<<","<<model.ids[m.b]<<","<<a.x<<","<<a.y<<","<<b.x<<","<<b.y<<","<<m.score<<"]";}
    out<<"],\"pointGroupChecks\":[";
    for(size_t k=0;k<groups.size();++k){if(k)out<<",";const auto& g=groups[k];std::vector<double> b,a;
        for(size_t j=0;j<g.p.size();++j)if(heldPoint(g,j)){
            b.push_back(norm(g.p[j]-g.q[j]));a.push_back(norm(mapped(chosen[g.a],g.p[j])-mapped(chosen[g.b],g.q[j])));}
        out<<"{\"a\":"<<model.ids[g.a]<<",\"b\":"<<model.ids[g.b]<<",\"established\":"<<(g.established?"true":"false")
           <<",\"junction\":"<<(g.junction?"true":"false")<<",\"points\":"<<g.p.size()<<",\"heldOut\":"<<b.size()
           <<",\"before\":"<<median(b)<<",\"after\":"<<median(a)<<"}";
    }
    out<<"],\"lineCorrespondences\":[";
    for(size_t k=0;k<matches.size();++k){if(k)out<<",";auto m=matches[k];auto a=views[m.a].lines[m.i],b=views[m.b].lines[m.j];
        out<<"["<<model.ids[m.a]<<","<<model.ids[m.b]<<","<<a.a.x<<","<<a.a.y<<","<<a.b.x<<","<<a.b.y<<","<<b.a.x<<","<<b.a.y<<","<<b.b.x<<","<<b.b.y<<","<<(m.held?1:0)<<"]";}
    out<<"],\"correctionMatrices\":[";
    for(int i=0;i<n;++i){if(i)out<<",";out<<"[";for(int k=0;k<9;++k){if(k)out<<",";out<<chosen[i].val[k];}out<<"]";}out<<"]}";
    model.jointDiagnostics=out.str();
    report(applied?"OpenCV: validated shared ground structure geometry":"OpenCV: shared structure fit rejected; preserving baseline ground geometry");
}
} // namespace ground

