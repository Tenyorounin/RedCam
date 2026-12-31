// Conservative outdoor recovery constraints, evaluated on actual source
// pixels. Independent evidence for each operation; no generated detail.
#pragma once
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>
namespace sphere_scene {
using namespace cv;
constexpr int skyWidth=1440,skyHeight=720,meshSize=13;
inline int wrap(int x,int n){return (x%n+n)%n;}
inline float median(std::vector<float> v){
    if(v.empty())return 0.f;
    auto m=v.begin()+v.size()/2;std::nth_element(v.begin(),m,v.end());return *m;
}
inline bool skyColor(Vec3b p){
    // Blue sky or sufficiently bright neutral cloud. Do NOT treat a grey
    // roof, haze, dark water or grass as a sky observation.
    int b=p[0],g=p[1],r=p[2];
    return (b>r+15&&b>g+4&&g>r+4&&b>105)||
        (std::min({b,g,r})>155&&std::max({b,g,r})-std::min({b,g,r})<55);
}
inline bool landColor(Vec3b p){
    int b=p[0],g=p[1],r=p[2];
    return !skyColor(p)&& ((g>b+6&&g>=r-12)||(r>b+13)||
        (std::max({b,g,r})<125&&b<g+12&&b<r+16));
}
// Pixels in this strip are already reprojected to a shared, gravity-aligned
// spherical chart. A continuous run of actual sky above actual land is
// needed: neither a frame edge nor a cloud boundary is a match.
inline std::vector<float> skyline(const Mat& color,const Mat& valid,int top){
    std::vector<float> p(color.cols,-1.f);
    for(int x=0;x<color.cols;++x)for(int y=7;y<color.rows-7;++y){
        int above=0,below=0;bool full=true;
        for(int k=1;k<=7;++k){
            if(!valid.at<uchar>(y-k,x)||!valid.at<uchar>(y+k,x)){full=false;break;}
            above+=skyColor(color.at<Vec3b>(y-k,x));
            below+=landColor(color.at<Vec3b>(y+k,x));
        }
        if(full&&above>=6&&below>=5){p[x]=float(y+top);break;}
    }
    // Remove isolated roof/sun/cloud detections and unobserved endpoints.
    auto q=p;
    for(int x=0;x<color.cols;++x)if(p[x]>=0){
        std::vector<float> v;
        for(int k=-3;k<=3;++k){float a=p[wrap(x+k,color.cols)];if(a>=0)v.push_back(a);}
        if(v.size()<5||std::abs(p[x]-median(v))>9.f)q[x]=-1;
    }
    return q;
}
struct SkyMatch{int dx=0;float dy=0,error=0,correlation=0;int support=0;bool strong=false;};
inline bool matchSkyline(const std::vector<float>& a,const std::vector<float>& b,SkyMatch& result){
    if(a.size()!=b.size()||a.size()<120)return false;
    const int n=int(a.size()),search=std::max(3,n/45); // +/- 8 degrees
    struct Fit{int dx=0,count=0;float dy=0,err=1e6f,corr=0,shape=0,cost=1e6f,hold=1e6f;};
    std::vector<Fit> fits;
    for(int dx=-search;dx<=search;++dx){
        std::vector<float> dif,held;std::vector<Point2f> xz;
        for(int x=0;x<n;++x){
            float u=a[x],v=b[wrap(x+dx,n)];if(u<0||v<0)continue;
            if((x/7)%3==1)held.push_back(v-u);
            else{dif.push_back(v-u);xz.emplace_back(u,v);}
        }
        if(dif.size()<26||held.size()<10)continue;
        Fit f;f.dx=dx;f.count=int(dif.size()+held.size());f.dy=median(dif);
        if(std::abs(f.dy)>search)continue;
        std::vector<float> errs,he;double au=0,av=0;
        for(auto t:xz){au+=t.x;av+=t.y;}
        au/=xz.size();av/=xz.size();
        double aa=0,bb=0,ab=0,da=0,db=0,dab=0;int ns=0;
        for(auto t:xz){
            double u=t.x-au,v=t.y-av;aa+=u*u;bb+=v*v;ab+=u*v;
            errs.push_back(std::abs(t.y-t.x-f.dy));
        }
        // Compare the irregular shape, not merely a common linear slope.
        for(int x=0;x<n;++x){
            int j=wrap(x+dx,n),xp=wrap(x+4,n),jp=wrap(j+4,n),xm=wrap(x-4,n),jm=wrap(j-4,n);
            if((x/7)%3==1||a[x]<0||b[j]<0||a[xp]<0||a[xm]<0||b[jp]<0||b[jm]<0)continue;
            double u=a[xp]+a[xm]-2*a[x],v=b[jp]+b[jm]-2*b[j];da+=u*u;db+=v*v;dab+=u*v;++ns;
        }
        if(ns<15||aa<1e-6||bb<1e-6||da<1e-6||db<1e-6)continue;
        f.shape=float(std::sqrt(std::min(da,db)/ns));
        if(f.shape<.85f)continue; // level or straight sloping boundaries are ambiguous
        f.corr=float(.5*ab/std::sqrt(aa*bb)+.5*dab/std::sqrt(da*db));
        if(f.corr<.60f)continue;
        for(float v:held)he.push_back(std::abs(v-f.dy));
        f.err=median(errs);f.hold=median(he);
        int good=0;for(float v:errs)good+=v<=3.5f;
        if(good<.78*errs.size()||f.hold>2.8f||f.err>2.2f)continue;
        f.cost=f.err+.6f*f.hold+4.f*(1-f.corr)+.015f*std::abs(dx)+.025f*std::abs(f.dy);
        fits.push_back(f);
    }
    if(fits.empty())return false;
    std::sort(fits.begin(),fits.end(),[](const Fit& a,const Fit& b){return a.cost<b.cost;});
    const auto& best=fits.front();float rival=1e6f;
    for(auto f:fits)if(std::abs(f.dx-best.dx)>3)rival=std::min(rival,f.cost);
    if(best.corr<.78f||rival-best.cost<.50f||best.count<40)return false;
    result={best.dx,best.dy,best.err,best.corr,best.count,
        best.corr>.90f&&best.err<1.4f&&best.hold<1.8f&&best.count>=60&&rival-best.cost>.85f};
    return true;
}
// Normalized inverse image coordinate mesh: the spherical ray first gives a
// nominal pinhole pixel; the field samples the real corresponding pixel.
struct Constraint {Point2f at,delta;float weight=1;};
inline Point2f offset(const Mat& grid,Point2f p){
    if(grid.empty()||p.x<0||p.y<0||p.x>1||p.y>1)return {};
    float x=p.x*(grid.cols-1),y=p.y*(grid.rows-1);
    int i=std::min(int(x),grid.cols-2),j=std::min(int(y),grid.rows-2);
    float dx=x-i,dy=y-j;
    auto a=grid.at<Vec2f>(j,i),b=grid.at<Vec2f>(j,i+1),c=grid.at<Vec2f>(j+1,i),d=grid.at<Vec2f>(j+1,i+1);
    auto v=(a*(1-dx)+b*dx)*(1-dy)+(c*(1-dx)+d*dx)*dy;
    return Point2f(v[0],v[1]);
}
inline Point2f inverseOffset(const Mat& grid,Point2f actual){
    Point2f p=actual;
    for(int k=0;k<8;++k)p=actual-offset(grid,p);
    return p;
}
struct MeshFit {Mat field;float before=0,after=0;int support=0,holdout=0;};
inline MeshFit fitMesh(const std::vector<Constraint>& points,float bound=.09f,
                      std::pair<Point2f,Point2f> horizon={}){
    MeshFit out;
    std::vector<Constraint> train,test;
    bool cells[6][6]={};int used=0;
    for(auto c:points){
        if(!std::isfinite(c.at.x)||!std::isfinite(c.at.y)||!std::isfinite(c.delta.x)||!std::isfinite(c.delta.y)||
           c.at.x<.015f||c.at.x>.985f||c.at.y<.015f||c.at.y>.985f||norm(c.delta)>bound||c.weight<=0)continue;
        int x=int(c.at.x*6),y=int(c.at.y*6);if(!cells[y][x]){cells[y][x]=true;++used;}
        // Deterministic held-out observations distributed along the source
        // track order, including both neighboring anchors when present.
        if((train.size()+test.size())%4==1)test.push_back(c);else train.push_back(c);
    }
    if(train.size()<10||test.size()<4||used<4)return out;
    Mat grid(meshSize,meshSize,CV_32FC2,Scalar(0,0));
    for(int y=0;y<meshSize;++y)for(int x=0;x<meshSize;++x){
        Point2f p(float(x)/(meshSize-1),float(y)/(meshSize-1));
        Point2f v;float total=0;std::vector<std::pair<Point2f,float>> local;
        for(auto c:train){
            float dist=float(norm(c.at-p));if(dist>.26f)continue;
            float w=std::exp(-dist*dist/.026f)*std::clamp(c.weight,.15f,2.f);
            local.push_back({c.delta,w});v+=c.delta*w;total+=w;
        }
        if(total<.35f||local.size()<3)continue;
        v*=1.f/total;
        // Reject local outliers and taper to the measured projection where
        // there is no evidence. No extrapolated dense displacement.
        for(int it=0;it<3;++it){
            Point2f a;float s=.18f;
            for(auto c:local){float w=c.second*std::min(1.f,.018f/std::max(.00001f,float(norm(c.first-v))));a+=c.first*w;s+=w;}
            v=a*(1.f/s);
        }
        float edge=std::min({p.x,p.y,1-p.x,1-p.y});
        // Nonzero at near-edge controls, with smooth taper outside measured
        // coverage. The final projector independently checks valid pixels.
        v*=std::clamp(total/1.6f,0.f,1.f)*std::clamp((edge+.025f)/.085f,0.f,1.f);
        // Keep the measured sky/water boundary fixed. Every grid
        // corner of a cell crossing it is zero; taper out gradually.
        const auto line=horizon.second-horizon.first;
        const double length=norm(line);
        if(length>.3){
            auto d=p-horizon.first;
            double distance=std::abs(d.x*line.y-d.y*line.x)/length;
            double cell=std::sqrt(2.)/(meshSize-1);
            v*=float(std::clamp((distance-cell)/cell,0.,1.));
        }
        grid.at<Vec2f>(y,x)=Vec2f(v.x,v.y);
    }
    // Bound the displacement Jacobian (in normalized image coordinates).
    // Its operator norm stays below one, preventing folds and reversals.
    float maxSlope=0;
    for(int y=0;y<meshSize-1;++y)for(int x=0;x<meshSize-1;++x){
        auto a=grid.at<Vec2f>(y,x),b=grid.at<Vec2f>(y,x+1),c=grid.at<Vec2f>(y+1,x),d=grid.at<Vec2f>(y+1,x+1);
        maxSlope=std::max(maxSlope,float(std::max(norm(b-a),norm(d-c))+std::max(norm(c-a),norm(d-b)))*(meshSize-1));
    }
    if(maxSlope>.64f)grid*=.64f/maxSlope;
    std::vector<float> before,after;int improved=0;
    for(auto c:test){float b=float(norm(c.delta)),a=float(norm(c.delta-offset(grid,c.at)));before.push_back(b);after.push_back(a);improved+=a<=b+.002f;}
    out.before=median(before);out.after=median(after);out.support=int(train.size());out.holdout=int(test.size());
    if(out.before>.0025f&&out.after<out.before*.82f&&improved>=.75*test.size())out.field=grid;
    return out;
}
// A bounded label graph. Data costs favor corrected, central real pixels;
// switching sources costs more where they disagree or cross strong objects.
// Longitude is periodic; no unobserved pixel is assigned a source.
struct Layer {Mat rank,edge,color;bool verified=false;};
inline float dataCost(const Layer& l,int y,int x){
    const int r=l.rank.at<uchar>(y,x);if(!r)return 1e6f;
    return (l.verified?0.f:1.8f)+3.5f*(1.f-float(r-(l.verified?128:1))/125.f);
}
inline float mismatch(const Layer& a,const Layer& b,int y,int x){
    if(!a.rank.at<uchar>(y,x)||!b.rank.at<uchar>(y,x))return 2.5f;
    auto c=a.color.at<Vec3b>(y,x),d0=b.color.at<Vec3b>(y,x);
    Vec3f v(c[0],c[1],c[2]),w(d0[0],d0[1],d0[2]);
    float d=float(norm(v-w));
    float e=std::max(a.edge.at<uchar>(y,x),b.edge.at<uchar>(y,x))/255.f;
    return std::min(8.f,d/16.f)+3.f*e;
}
inline float seamCost(const std::vector<Layer>& layers,int a,int b,int y,int x,int ny,int nx){
    if(a<0||b<0||a==b)return 0.f;
    return .6f+.5f*(mismatch(layers[a],layers[b],y,x)+mismatch(layers[a],layers[b],ny,nx));
}
// Pairwise binary graph cut over the overlap of two currently adjacent
// labels. The per-edge cost is symmetric and nonnegative, so each swap
// minimizes exactly the same local energy as the full spherical objective.
class CutGraph {
    struct Edge{int v,rev;float cap;};
    std::vector<std::vector<Edge>> graph;
    std::vector<int> level,next;
    bool levels(int s,int t){
        std::fill(level.begin(),level.end(),-1);std::vector<int> q{ s };level[s]=0;
        for(size_t i=0;i<q.size();++i){int u=q[i];for(const auto& e:graph[u])if(e.cap>1e-5f&&level[e.v]<0){level[e.v]=level[u]+1;q.push_back(e.v);}}
        return level[t]>=0;
    }
    float send(int u,int t,float amount){
        if(u==t)return amount;
        for(int& k=next[u];k<int(graph[u].size());++k){
            auto& e=graph[u][k];if(e.cap<=1e-5f||level[e.v]!=level[u]+1)continue;
            float f=send(e.v,t,std::min(amount,e.cap));
            if(f>1e-5f){e.cap-=f;graph[e.v][e.rev].cap+=f;return f;}
        }
        return 0;
    }
public:
    explicit CutGraph(int n):graph(n),level(n),next(n){}
    void link(int u,int v,float cap,float reverse=0){
        int a=int(graph[u].size()),b=int(graph[v].size());
        graph[u].push_back({v,b,cap});graph[v].push_back({u,a,reverse});
    }
    std::vector<int> cut(int s,int t){
        while(levels(s,t)){
            std::fill(next.begin(),next.end(),0);
            while(send(s,t,1e8f)>1e-5f){}
        }
        // The final residual reachability is the source side of the cut.
        return level;
    }
};
inline int swapLabels(const std::vector<Layer>& layers,Mat& labels,int a,int b,const Mat& eligible=Mat()){
    int w=labels.cols,h=labels.rows;
    Mat index(h,w,CV_32S,Scalar(-1));std::vector<Point> pts;
    for(int y=0;y<h;++y)for(int x=0;x<w;++x){
        int k=labels.at<short>(y,x);
        if((eligible.empty()||eligible.at<uchar>(y,x))&&(k==a||k==b)&&layers[a].rank.at<uchar>(y,x)&&layers[b].rank.at<uchar>(y,x)){
            index.at<int>(y,x)=int(pts.size());pts.emplace_back(x,y);
        }
    }
    // Bound the allocation and recursive augmenting path length on mobile.
    if(pts.empty()||pts.size()>45000)return 0;
    int source=int(pts.size()),sink=source+1;CutGraph graph(sink+1);
    for(int i=0;i<source;++i){
        int x=pts[i].x,y=pts[i].y;float ca=dataCost(layers[a],y,x),cb=dataCost(layers[b],y,x);
        const int xs[]={wrap(x-1,w),wrap(x+1,w),x,x},ys[]={y,y,y-1,y+1};
        for(int k=0;k<4;++k){
            int nx=xs[k],ny=ys[k];if(ny<0||ny>=h)continue;
            int j=index.at<int>(ny,nx);
            if(j>=0){
                if(j>i){float c=seamCost(layers,a,b,y,x,ny,nx);graph.link(i,j,c,c);}
            }else{
                int fixed=labels.at<short>(ny,nx);
                ca+=seamCost(layers,a,fixed,y,x,ny,nx);cb+=seamCost(layers,b,fixed,y,x,ny,nx);
            }
        }
        graph.link(source,i,cb);graph.link(i,sink,ca);
    }
    auto reachable=graph.cut(source,sink);int changed=0;
    for(int i=0;i<source;++i){auto& v=labels.at<short>(pts[i]);short k=short(reachable[i]>=0?a:b);changed+=k!=v;v=k;}
    return changed;
}
struct Seams {Mat labels;int changed=0,graphCuts=0;double before=0,after=0;};
inline Seams chooseSeams(const std::vector<Layer>& layers){
    Seams out;if(layers.empty()||layers[0].rank.empty())return out;
    Size sz=layers[0].rank.size();const int n=int(layers.size()),w=sz.width,h=sz.height;
    out.labels=Mat(sz,CV_16S,Scalar(-1));
    // Flat packed candidate lists: 28 frames fit in a uint32 mask. The
    // recovery layout normally has 2-5 photographs per spherical cell.
    if(n>32)return {};
    Mat possible(sz,CV_32SC1,Scalar(0));
    for(int y=0;y<h;++y)for(int x=0;x<w;++x){
        uint32_t bits=0;int best=-1,r=0;
        for(int k=0;k<n;++k){int rank=layers[k].rank.at<uchar>(y,x);if(!rank)continue;bits|=uint32_t(1)<<k;if(rank>r){r=rank;best=k;}}
        possible.at<int>(y,x)=int(bits);out.labels.at<short>(y,x)=short(best);
    }
    Mat initial=out.labels.clone();
    auto objective=[&](){double sum=0;for(int y=0;y<h;++y)for(int x=0;x<w;++x){
        int l=out.labels.at<short>(y,x);if(l<0)continue;
        sum+=dataCost(layers[l],y,x);
        int xx=(x+1)%w;sum+=seamCost(layers,l,out.labels.at<short>(y,xx),y,x,y,xx);
        if(y+1<h)sum+=seamCost(layers,l,out.labels.at<short>(y+1,x),y,x,y+1,x);
    }return sum;};
    out.before=objective();
    // Region moves escape the single-pixel local minimum of a straight
    // seam. Every candidate is physically valid across the entire tile.
    // Local energy includes all incident edges, so accepted moves cannot
    // make the global objective worse.
    for(int side:{16,8,4})for(int shift:{0,side/2}){
        for(int y0=-shift;y0<h;y0+=side)for(int x0=-shift;x0<w-shift;x0+=side){
            int y1=std::max(0,y0),y2=std::min(h,y0+side),len=std::min(side,w-shift-x0);
            if(y1>=y2||len<=0||len>=w)continue;
            uint32_t bits=~uint32_t(0);bool mixed=false;
            short first=out.labels.at<short>(y1,wrap(x0,w));
            for(int y=y1;y<y2&&bits;++y)for(int dx=0;dx<len;++dx){
                int x=wrap(x0+dx,w);bits&=uint32_t(possible.at<int>(y,x));mixed|=out.labels.at<short>(y,x)!=first;
            }
            if(!mixed||!bits)continue;
            auto region=[&](int replacement){
                double cost=0;
                for(int y=y1;y<y2;++y)for(int dx=0;dx<len;++dx){
                    int x=wrap(x0+dx,w),nx=wrap(x+1,w);
                    int k=replacement<0?out.labels.at<short>(y,x):replacement;
                    cost+=dataCost(layers[k],y,x);
                    int right=(replacement>=0&&dx<len-1)?replacement:out.labels.at<short>(y,nx);
                    cost+=seamCost(layers,k,right,y,x,y,nx);
                    if(y+1<h){
                        int bottom=(replacement>=0&&y+1<y2)?replacement:out.labels.at<short>(y+1,x);
                        cost+=seamCost(layers,k,bottom,y,x,y+1,x);
                    }
                    if(dx==0){int lx=wrap(x-1,w);cost+=seamCost(layers,k,out.labels.at<short>(y,lx),y,x,y,lx);}
                    if(y==y1&&y>0)cost+=seamCost(layers,k,out.labels.at<short>(y-1,x),y,x,y-1,x);
                }
                return cost;
            };
            int best=-1;double e=region(-1);
            for(int k=0;k<n;++k)if(bits&(uint32_t(1)<<k)){double v=region(k);if(v+1e-5<e){best=k;e=v;}}
            if(best>=0)for(int y=y1;y<y2;++y)for(int dx=0;dx<len;++dx)out.labels.at<short>(y,wrap(x0+dx,w))=short(best);
        }
    }
    for(int it=0;it<8;++it){
        int changes=0;
        for(int yy=0;yy<h;++yy)for(int xx=0;xx<w;++xx){
            int y=(it&1)?h-1-yy:yy,x=(it&1)?w-1-xx:xx;
            uint32_t bits=uint32_t(possible.at<int>(y,x));if(!bits||(bits&(bits-1))==0)continue;
            auto& v=out.labels.at<short>(y,x);int best=v;
            const int xs[]={wrap(x-1,w),wrap(x+1,w),x,x},ys[]={y,y,y-1,y+1};
            auto cost=[&](int k){float e=dataCost(layers[k],y,x);for(int j=0;j<4;++j)if(ys[j]>=0&&ys[j]<h)e+=seamCost(layers,k,out.labels.at<short>(ys[j],xs[j]),y,x,ys[j],xs[j]);return e;};
            float e=cost(v);
            for(int k=0;k<n;++k)if(bits&(uint32_t(1)<<k)){float t=cost(k);if(t+1e-4f<e){best=k;e=t;}}
            if(best!=v){v=short(best);++changes;}
        }
        if(!changes)break;
    }
    // Optimize adjacent source pairs globally within their real overlap.
    // Unlike local pixel/tile moves, the cut can reroute a whole long seam
    // around a displaced tree, pole, mountain or other coherent object.
    for(int pass=0;pass<2;++pass){
        std::vector<int> adjacent(n*n,0);
        auto count=[&](int a,int b){if(a>=0&&b>=0&&a!=b){if(a>b)std::swap(a,b);++adjacent[a*n+b];}};
        for(int y=0;y<h;++y)for(int x=0;x<w;++x){
            int a=out.labels.at<short>(y,x);count(a,out.labels.at<short>(y,wrap(x+1,w)));
            if(y+1<h)count(a,out.labels.at<short>(y+1,x));
        }
        std::vector<std::pair<int,int>> ordered;
        for(int a=0;a<n;++a)for(int b=a+1;b<n;++b)if(adjacent[a*n+b]>=4)ordered.emplace_back(adjacent[a*n+b],a*n+b);
        std::sort(ordered.rbegin(),ordered.rend());
        int changes=0;
        for(size_t k=0;k<std::min<size_t>(48,ordered.size());++k){
            int pair=ordered[k].second;
            // Numerical tolerance and the periodic chart edge are verified
            // against the exact objective before publication.
            int c=swapLabels(layers,out.labels,pair/n,pair%n);
            if(c){++out.graphCuts;changes+=c;}
        }
        if(!changes)break;
    }
    out.after=objective();
    if(out.after>out.before+1e-4){out.labels=initial;out.after=out.before;out.graphCuts=0;}
    out.changed=countNonZero(out.labels!=initial);
    return out;
}
// Additive graph-cut pass starting from the established full-renderer seam.
// Only cells admitted by the caller's evidence mask may change. The old
// labels, including protected geometry and genuine holes, remain fixed.
inline Seams refineSeededSeams(const std::vector<Layer>& layers,const Mat& baseline,const Mat& eligible){
    Seams out;out.labels=baseline.clone();
    if(layers.empty()||baseline.empty()||eligible.size()!=baseline.size()||
       countNonZero(eligible)==0)return out;
    int n=int(layers.size()),w=baseline.cols,h=baseline.rows;
    auto objective=[&](const Mat& labels){
        double sum=0;
        for(int y=0;y<h;++y)for(int x=0;x<w;++x){
            int a=labels.at<short>(y,x);if(a<0||a>=n)continue;
            if(eligible.at<uchar>(y,x))sum+=dataCost(layers[a],y,x);
            int xx=wrap(x+1,w);
            if(eligible.at<uchar>(y,x)||eligible.at<uchar>(y,xx))
                sum+=seamCost(layers,a,labels.at<short>(y,xx),y,x,y,xx);
            if(y+1<h&&(eligible.at<uchar>(y,x)||eligible.at<uchar>(y+1,x)))
                sum+=seamCost(layers,a,labels.at<short>(y+1,x),y,x,y+1,x);
        }
        return sum;
    };
    out.before=objective(out.labels);out.after=out.before;
    std::vector<int> adjacent(n*n,0);
    auto count=[&](int a,int b){if(a>=0&&b>=0&&a<n&&b<n&&a!=b){if(a>b)std::swap(a,b);++adjacent[a*n+b];}};
    for(int y=0;y<h;++y)for(int x=0;x<w;++x)if(eligible.at<uchar>(y,x)){
        int a=baseline.at<short>(y,x);count(a,baseline.at<short>(y,wrap(x+1,w)));
        if(y+1<h)count(a,baseline.at<short>(y+1,x));
    }
    std::vector<std::pair<int,int>> order;
    for(int a=0;a<n;++a)for(int b=a+1;b<n;++b)if(adjacent[a*n+b]>=4)order.emplace_back(adjacent[a*n+b],a*n+b);
    std::sort(order.rbegin(),order.rend());
    for(size_t i=0;i<std::min<size_t>(30,order.size());++i){
        int p=order[i].second;Mat candidate=out.labels.clone();
        int changed=swapLabels(layers,candidate,p/n,p%n,eligible);
        if(!changed)continue;
        double cost=objective(candidate);
        if(cost+std::max(.05,out.after*.00001)<out.after){
            out.labels=std::move(candidate);out.after=cost;++out.graphCuts;
        }
    }
    out.changed=countNonZero(out.labels!=baseline);
    return out;
}

}
