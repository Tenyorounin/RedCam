// An independent, shared *surface* fit for overhead architectural panels.
// No existing camera, ground or local-alignment parameters are modified.
// Rectification is only a measurement chart; composition samples original images.
#pragma once
namespace ceiling {
using namespace cv;
using ground::Segment;
using ground::tracks::Group;
using ground::tracks::View;
using ground::tracks::LineMatch;
constexpr int N=1536;
constexpr double S=256.,C=N*.5;
static const Matx33d Q(1,0,0,0,0,1,0,-1,0);
static const Matx33d D(S,0,C,0,S,C,0,0,1);
struct SurfaceView {
    Mat gray,valid,material,component,feature,matchMask;
    View tracks;
    std::vector<Point2f> keys;
    int area=0;
};
struct Plan {
    Mat region,labels;
    std::vector<Frame> frames;
    std::vector<int> members;
    std::string diagnostics="{\"applied\":false,\"reason\":\"not_attempted\"}";
    int rendered=0,fallback=0;
};
static Point2d chart(Point2d p){return (p-Point2d(C,C))*(1./S);}
static Point2d pixel(Point2d p){return p*S+Point2d(C,C);}
static bool inside(const Mat& m,Point2d p){
    int x=cvRound(p.x),y=cvRound(p.y);
    return x>=0&&y>=0&&x<m.cols&&y<m.rows&&m.at<uchar>(y,x);
}
static SurfaceView measure(const Frame& f,const Vec3f& gain){
    SurfaceView out;
    const auto& im=*f.image;
    Matx33d P;for(int j=0;j<9;++j)P.val[j]=f.original.val[j];
    Matx33d plane=Q*P.inv();
    Mat mask(im.size(),CV_8U,Scalar(0)),balanced;
    for(int y=0;y<im.rows;++y){
        uchar* row=mask.ptr<uchar>(y);
        for(int x=0;x<im.cols;++x)if(plane(2,0)*x+plane(2,1)*y+plane(2,2)>.12)row[x]=255;
    }
    Mat rgb;warpPerspective(im,rgb,Mat(D*plane),Size(N,N),INTER_LINEAR);
    warpPerspective(mask,out.valid,Mat(D*plane),Size(N,N),INTER_NEAREST);
    erode(out.valid,out.valid,getStructuringElement(MORPH_RECT,Size(9,9)));
    out.material=Mat::zeros(N,N,CV_8U);
    for(int y=0;y<N;++y){
        auto* c=rgb.ptr<Vec3b>(y);auto* v=out.valid.ptr<uchar>(y);auto* m=out.material.ptr<uchar>(y);
        for(int x=0;x<N;++x){
            if(!v[x])continue;
            Vec3f a=Vec3f(float(c[x][0]),float(c[x][1]),float(c[x][2])).mul(gain);
            float hi=std::max(a[0],std::max(a[1],a[2])),lo=std::min(a[0],std::min(a[1],a[2]));
            // Conservative material proposal: neutral, non-saturated
            // surfaces. Blue sky and white clouds are not planar anchors.
            if(hi-lo<43.f&&hi<215.f&&luminance(a)>53.f)m[x]=255;
        }
    }
    morphologyEx(out.material,out.material,MORPH_CLOSE,getStructuringElement(MORPH_ELLIPSE,Size(7,7)));
    morphologyEx(out.material,out.material,MORPH_OPEN,getStructuringElement(MORPH_ELLIPSE,Size(5,5)));
    bitwise_and(out.material,out.valid,out.material);
    Mat stats,centroids;int count=connectedComponentsWithStats(out.material,out.component,stats,centroids,8,CV_32S);
    for(int y=0;y<N;++y){auto* m=out.material.ptr<uchar>(y);auto* l=out.component.ptr<int>(y);
        for(int x=0;x<N;++x)if(l[x]==0||stats.at<int>(l[x],CC_STAT_AREA)<3500){m[x]=0;l[x]=0;}}
    out.area=countNonZero(out.material);
    if(out.area<6000)return out;
    cvtColor(rgb,out.gray,COLOR_BGR2GRAY);rgb.release();
    Mat g,blur,inner,mf,lowMask,high;
    out.gray.convertTo(g,CV_32F);
    GaussianBlur(g,blur,Size(0,0),3.0);
    erode(out.material,inner,getStructuringElement(MORPH_RECT,Size(11,11)));
    out.material.convertTo(mf,CV_32F,1./255.);
    GaussianBlur(mf,lowMask,Size(0,0),3.0);
    high=(g-blur)*3.0;high.setTo(0,inner==0);
    out.feature=high+65.f*(mf-lowMask);
    erode(out.valid,out.matchMask,getStructuringElement(MORPH_RECT,Size(29,29)));
    out.feature.setTo(0,out.matchMask==0);
    // Corners from actual panel texture and the physical boundary; no
    // corner can be fabricated at a camera-footprint edge.
    Mat searchMask;dilate(out.material,searchMask,getStructuringElement(MORPH_ELLIPSE,Size(17,17)));
    bitwise_and(searchMask,out.matchMask,searchMask);
    goodFeaturesToTrack(out.feature,out.keys,260,.0009,15.,searchMask,5,false);
    // Recover long continuous line fragments as in the ground solver.
    // The enhanced image emphasizes faint panel joints; the binary edge
    // image contributes the roof silhouette independently.
    Mat sharp,shape,enhanced=high*4.0+128.0; enhanced.convertTo(sharp,CV_8U);
    GaussianBlur(out.material,shape,Size(0,0),1.);
    auto lsd=createLineSegmentDetector(LSD_REFINE_STD);
    std::vector<Vec4f> lines,tmp;
    lsd->detect(sharp,lines);lsd->detect(shape,tmp);
    lines.insert(lines.end(),tmp.begin(),tmp.end());
    std::sort(lines.begin(),lines.end(),[](const Vec4f& a,const Vec4f& b){
        return norm(Point2f(a[2]-a[0],a[3]-a[1]))>norm(Point2f(b[2]-b[0],b[3]-b[1]));});
    for(auto l:lines){
        Point2d a(l[0],l[1]),b(l[2],l[3]);double len=norm(b-a);
        if(len<31||!inside(out.matchMask,a)||!inside(out.matchMask,b)||!inside(searchMask,(a+b)*.5))continue;
        Segment q{chart(a),chart(b)};Point2d v=(q.b-q.a)*(1./norm(q.b-q.a)),normal(-v.y,v.x);
        bool duplicate=false;
        for(auto k:out.tracks.lines){Point2d d=(k.b-k.a)*(1./norm(k.b-k.a));
            Point2d shift=(q.a+q.b-k.a-k.b)*.5;
            if(std::abs(v.dot(d))>.995&&std::abs(normal.dot(shift))<.013&&std::abs(v.dot(shift))<.40*(norm(q.b-q.a)+norm(k.b-k.a))){duplicate=true;break;}}
        if(!duplicate)out.tracks.lines.push_back(q);
        if(out.tracks.lines.size()>=95)break;
    }
    Moments mo=moments(out.material,true);
    out.tracks.pivot=chart(Point2d(mo.m10/mo.m00,mo.m01/mo.m00));
    out.gray.release();out.valid.release();
    return out;
}
struct Match {Point2d a,b;float confidence=0;};
static bool matchPoint(const SurfaceView& a,const SurfaceView& b,Point2d p,Point2d& q,float& quality){
    constexpr int r=11,s=28;
    Point at(cvRound(p.x),cvRound(p.y));
    Rect patch(at.x-r,at.y-r,2*r+1,2*r+1),search(at.x-r-s,at.y-r-s,2*(r+s)+1,2*(r+s)+1);
    Rect extent(0,0,N,N);
    if((patch&extent)!=patch||(search&extent)!=search||!inside(a.matchMask,at))return false;
    Scalar mu,sd;meanStdDev(a.feature(patch),mu,sd);if(sd[0]<.27)return false;
    Mat response;matchTemplate(b.feature(search),a.feature(patch),response,TM_CCOEFF_NORMED);
    for(int y=0;y<response.rows;++y)for(int x=0;x<response.cols;++x)
        if(!inside(b.matchMask,Point2d(search.x+x+r,search.y+y+r)))response.at<float>(y,x)=-2.f;
    double peak,second;Point best;
    minMaxLoc(response,nullptr,&peak,nullptr,&best);
    if(!std::isfinite(peak)||peak<.66)return false;
    q=Point2d(search.x+best.x+r,search.y+best.y+r);
    Rect reject(best.x-4,best.y-4,9,9);reject&=Rect(0,0,response.cols,response.rows);
    response(reject).setTo(-2.f);minMaxLoc(response,nullptr,&second);
    if(peak-second<.07)return false;
    quality=float(peak);return true;
}
struct Pair {
    int a=-1,b=-1;
    Group points;
    Matx33d guide=Matx33d::eye();
    bool guided=false;
    int raw=0;
    std::vector<LineMatch> lines;
};
static Pair pairFit(const SurfaceView& a,const SurfaceView& b,int i,int j){
    Pair out;out.a=i;out.b=j;out.points.a=i;out.points.b=j;out.points.weight=.9;
    Mat overlap,da,db;
    auto kernel=getStructuringElement(MORPH_ELLIPSE,Size(17,17));
    dilate(a.material,da,kernel);dilate(b.material,db,kernel);
    bitwise_and(da,db,overlap);bitwise_and(overlap,a.matchMask,overlap);bitwise_and(overlap,b.matchMask,overlap);
    if(countNonZero(overlap)<3500)return out;
    std::vector<Match> matches;
    auto collect=[&](const SurfaceView& x,const SurfaceView& y,bool reverse){
        for(auto p:x.keys){
            if(!inside(overlap,p))continue;Point2d q,back;float c,r;
            if(!matchPoint(x,y,p,q,c)||!matchPoint(y,x,q,back,r)||norm(back-Point2d(p))>2.5)continue;
            Point2d u=reverse?q:Point2d(p),v=reverse?Point2d(p):q;
            bool duplicate=false;for(auto m:matches)if(norm(m.a-u)<10||norm(m.b-v)<10){duplicate=true;break;}
            if(!duplicate)matches.push_back({u,v,std::min(c,r)});
            if(matches.size()>=72)break;
        }
    };
    collect(a,b,false);if(matches.size()<36)collect(b,a,true);
    out.raw=int(matches.size());
    if(matches.size()>=2){
        std::vector<Point2f> p,q;
        for(auto m:matches){p.emplace_back(chart(m.a));q.emplace_back(chart(m.b));}
        Mat inliers,aff;
        if(matches.size()>=4)aff=estimateAffinePartial2D(p,q,inliers,RANSAC,.020,1500,.995,10);
        if(!aff.empty()&&countNonZero(inliers)>=std::max(4,int(.60*matches.size()))){
            aff.convertTo(aff,CV_64F);
            Matx33d H(aff.at<double>(0,0),aff.at<double>(0,1),aff.at<double>(0,2),
                      aff.at<double>(1,0),aff.at<double>(1,1),aff.at<double>(1,2),0,0,1);
            double scale=std::hypot(H(0,0),H(1,0)),angle=std::abs(std::atan2(H(1,0),H(0,0)));
            if(scale>.90&&scale<1.10&&angle<.09&&norm(ground::tracks::mapped(H,a.tracks.pivot)-a.tracks.pivot)<.14){
                out.guide=H;out.guided=true;
                for(int k=0;k<int(p.size());++k)if(inliers.at<uchar>(k)){out.points.p.emplace_back(p[k]);out.points.q.emplace_back(q[k]);}
            }
        }
        if(!out.guided){
            std::vector<double> dx,dy;for(auto m:matches){dx.push_back((m.b.x-m.a.x)/S);dy.push_back((m.b.y-m.a.y)/S);}
            Point2d shift(ground::median(dx),ground::median(dy));
            for(auto m:matches)if(norm((m.b-m.a)*(1./S)-shift)<.019){
                out.points.p.push_back(chart(m.a));out.points.q.push_back(chart(m.b));}
            if(out.points.p.size()>=2&&out.points.p.size()>=.60*matches.size()&&norm(shift)<.12){
                out.guide=Matx33d(1,0,shift.x,0,1,shift.y,0,0,1);out.guided=true;
            }else{out.points.p.clear();out.points.q.clear();}
        }
    }
    if(out.guided)ground::tracks::sortGroup(out.points);
    // Match line identities in the same rectified physical coordinate
    // chart. The independently matched point features disambiguate the
    // nearest repeating panel. Both directions must select the same line.
    if(!out.guided)return out;
    std::vector<Segment> aa,bb=b.tracks.lines;
    for(auto l:a.tracks.lines)aa.push_back(ground::tracks::mapped(out.guide,l));
    std::vector<std::pair<int,double>> ab,ba;
    for(auto l:aa)ab.push_back(ground::tracks::lineCandidate(l,bb));
    for(auto l:bb)ba.push_back(ground::tracks::lineCandidate(l,aa));
    for(int k=0;k<int(ab.size());++k){int other=ab[k].first;
        if(other>=0&&ba[other].first==k&&ab[k].second<.045)out.lines.push_back({i,j,k,other,ab[k].second,false});}
    return out;
}
static bool safe(const Matx33d& T,const SurfaceView& v){
    double scale=1;
    if(!ground::tracks::bounded(T,v.tracks,scale)||scale<.91||scale>1.09)return false;
    // Roof changes are intentionally small. Reject unbounded or anisotropic
    // mappings even if a few repetitive feature matches happen to agree.
    for(auto l:v.tracks.lines)for(auto p:{l.a,l.b}){
        Point2d q=ground::tracks::mapped(T,p);
        if(norm(q-p)>.15)return false;
    }
    return true;
}
static bool projectSample(const Plan& plan,int id,const Vec3f& ray,Sample& p){
    float x,y,s;if(!project(plan.frames[id],ray,x,y,s))return false;
    p={id,x,y,s};return true;
}
static bool contains(const Plan& plan,const Vec3f& ray){
    if(plan.region.empty()||ray[1]>=-.27f)return false;
    const float k=float(S)/(-ray[1]);
    return inside(plan.region,Point2d(C+k*ray[0],C+k*ray[2]));
}
static Plan fit(const std::vector<Frame>& frames,const std::vector<Vec3f>& gains,const Mat& baseline,const LocalAlignment& local,
                const std::function<void(const std::string&)>& report){
    Plan out;const int n=int(frames.size());
    if(n!=28)return out;
    report("OpenCV: measuring overhead panel lines in a shared plane");
    std::vector<SurfaceView> views(n);
    std::vector<int> eligible;
    for(int i=0;i<n;++i)if(frames[i].target>=19&&frames[i].target<=26){
        views[i]=measure(frames[i],gains[i]);
        if(views[i].area>10000&&views[i].tracks.lines.size()>=5)eligible.push_back(i);
        else views[i]=SurfaceView();
    }
    int lines=0,keys=0;for(int i:eligible){lines+=views[i].tracks.lines.size();keys+=views[i].keys.size();}
    std::vector<Pair> pairs;std::vector<std::array<int,5>> attempts;int raw=0;
    for(size_t a=0;a<eligible.size();++a)for(size_t b=a+1;b<eligible.size();++b){
        int i=eligible[a],j=eligible[b];int diff=std::abs(frames[i].target-frames[j].target);
        if(diff!=1&&diff!=7)continue;
        auto p=pairFit(views[i],views[j],i,j);raw+=p.raw;
        attempts.push_back({i,j,p.raw,int(p.points.p.size()),int(p.lines.size())});
        // Require point evidence and independent line support. In a weak
        // two-point overlap, at least two differently oriented physical
        // lines must corroborate the predicted placement.
        bool two=false;for(auto x:p.lines)for(auto y:p.lines){
            auto l=views[i].tracks.lines[x.i],k=views[i].tracks.lines[y.i];Point2d d=l.b-l.a,e=k.b-k.a;
            if(std::abs(d.dot(e)/(norm(d)*norm(e)))<.70)two=true;}
        if(p.guided&&p.points.p.size()>=2&&p.lines.size()>=3&&(two||p.points.p.size()>=6))
            pairs.push_back(std::move(p));
    }
    auto reason=[&](const std::string& why,int tracks,int held){
        std::ostringstream os;os<<"{\"applied\":false,\"reason\":\""<<why<<"\",\"eligibleFrames\":"<<eligible.size()
          <<",\"detectedLines\":"<<lines<<",\"candidateCorners\":"<<keys<<",\"rawMatches\":"<<raw
          <<",\"verifiedPairs\":"<<pairs.size()<<",\"trainingLineTracks\":"<<tracks<<",\"heldOutLines\":"<<held<<",\"pairAttempts\":[";
        for(size_t k=0;k<attempts.size();++k){if(k)os<<",";os<<"[";for(int j=0;j<5;++j){if(j)os<<",";os<<attempts[k][j];}os<<"]";}os<<"]}";
        out.diagnostics=os.str();
    };
    for(int i:eligible){views[i].feature.release();views[i].matchMask.release();views[i].material.release();}
    if(pairs.empty()){reason("no_verified_overhead_surface_pair",0,0);return out;}
    // Choose the connected surface with the strongest measured support, not
    // a fixed yaw or any hard-coded scene location.
    std::vector<int> component(n,-1);
    for(int i:eligible)component[i]=i;
    for(auto& p:pairs){int a=component[p.a],b=component[p.b];if(a!=b)for(int& c:component)if(c==b)c=a;}
    std::vector<double> strength(n,0);
    for(auto& p:pairs)strength[component[p.a]]+=p.points.p.size()+2.*p.lines.size();
    int selected=int(std::max_element(strength.begin(),strength.end())-strength.begin());
    std::vector<Group> groups;
    std::vector<LineMatch> matches;
    int anchor=-1;
    for(int i:eligible)if(component[i]==selected){out.members.push_back(i);if(anchor<0||views[i].area>views[anchor].area)anchor=i;}
    std::vector<Mat> componentMasks(n);
    // Keep only the neutral connected component(s) supported by matched
    // physical points. Unrelated gray walls or clouds cannot be warped.
    for(int i:out.members){
        auto& v=views[i];std::map<int,int> votes;
        for(auto& p:pairs)if(component[p.a]==selected&&(p.a==i||p.b==i)){
            for(Point2d q:(p.a==i?p.points.p:p.points.q)){
                Point2d pix=pixel(q);int x=cvRound(pix.x),y=cvRound(pix.y);
                for(int dy:{-5,0,5})for(int dx:{-5,0,5})if(x+dx>=0&&x+dx<N&&y+dy>=0&&y+dy<N){
                    int l=v.component.at<int>(y+dy,x+dx);if(l>0)++votes[l];}
            }
        }
        if(votes.empty()){reason("surface_component_not_identified",0,0);return out;}
        int best=0,score=0;for(auto kv:votes)if(kv.second>score){best=kv.first;score=kv.second;}
        componentMasks[i]=(v.component==best);
        if(countNonZero(componentMasks[i])<6000){reason("surface_component_too_small",0,0);return out;}
    }
    for(auto& p:pairs)if(component[p.a]==selected){
        Group g=p.points;g.established=false;
        // Use only point pairs from the chosen material or its silhouette.
        auto near=[&](int i,Point2d q){Point2d pp=pixel(q);for(int dy:{-8,0,8})for(int dx:{-8,0,8})if(inside(componentMasks[i],pp+Point2d(dx,dy)))return true;return false;};
        Group filtered=g;filtered.p.clear();filtered.q.clear();
        for(size_t k=0;k<g.p.size();++k)if(near(p.a,g.p[k])&&near(p.b,g.q[k])){filtered.p.push_back(g.p[k]);filtered.q.push_back(g.q[k]);}
        if(filtered.p.size()<2)continue;
        ground::tracks::sortGroup(filtered);groups.push_back(filtered);
        std::vector<LineMatch> ls;
        for(auto m:p.lines){
            auto a=views[m.a].tracks.lines[m.i],b=views[m.b].tracks.lines[m.j];
            if(near(m.a,(a.a+a.b)*.5)&&near(m.b,(b.a+b.b)*.5))ls.push_back(m);
        }
        std::sort(ls.begin(),ls.end(),[&](const LineMatch& x,const LineMatch& y){
            auto a=views[x.a].tracks.lines[x.i],b=views[y.a].tracks.lines[y.i];
            Point2d pa=(a.a+a.b)*.5,pb=(b.a+b.b)*.5;return pa.x+.53*pa.y<pb.x+.53*pb.y;});
        for(size_t k=0;k<ls.size();++k){ls[k].held=ls.size()>=3&&k%3==2;matches.push_back(ls[k]);}
    }
    // Anchor the lower boundary to the already aligned middle ring.
    // Reuse verified original feature correspondences, but only those
    // whose upper-ring observation belongs to this exact roof component.
    // Middle-ring cameras and their local adjustments remain untouched.
    std::map<std::pair<int,int>,Group> anchors;
    auto planePoint=[](float x,float y,Point2d& p){Vec3f r=localRay(x,y);
        if(r[1]>=-.27f)return false;p=Point2d(r[0]/(-r[1]),r[2]/(-r[1]));
        return std::abs(p.x)<C/S&&std::abs(p.y)<C/S;};
    for(auto m:local.measurements){
        int a=m.a,b=m.b;Point2f pa=m.p,pb=m.p+m.d;
        if(a<0||b<0||a>=n||b>=n)continue;
        if(frames[a].target>=9&&frames[a].target<=18){std::swap(a,b);std::swap(pa,pb);}
        if(std::find(out.members.begin(),out.members.end(),a)==out.members.end()||frames[b].target<9||frames[b].target>18)continue;
        Point2d u,v;
        if(!planePoint(pa.x,pa.y,u)||!inside(componentMasks[a],pixel(u)))continue;
        auto off=local.offset(b,pb.x,pb.y);
        if(!planePoint(pb.x-off[0],pb.y-off[1],v)||norm(u-v)>.12)continue;
        auto& g=anchors[{a,b}];g.a=a;g.b=b;g.established=true;g.weight=1.15;g.p.push_back(u);g.q.push_back(v);
    }
    int anchorGroups=0;
    for(auto& kv:anchors)if(kv.second.p.size()>=3){ground::tracks::sortGroup(kv.second);groups.push_back(kv.second);++anchorGroups;}
    // Hold out entire physical lines, as in the ground model.
    bool changed=true;while(changed){changed=false;
        for(auto& m:matches)if(!m.held)for(auto h:matches)if(h.held&&
            ((m.a==h.a&&m.i==h.i)||(m.a==h.b&&m.i==h.j)||(m.b==h.a&&m.j==h.i)||(m.b==h.b&&m.j==h.j))){m.held=true;changed=true;break;}}
    auto tracks=ground::tracks::buildTracks(matches,n);int held=0;for(auto m:matches)held+=m.held;
    if(groups.empty()||tracks.size()<2||held<1){reason("insufficient_independent_surface_lines",int(tracks.size()),held);return out;}
    std::vector<View> tv(n);for(int i:out.members)tv[i]=views[i].tracks;
    std::vector<int> vars(n,-1);int nv=0;
    for(int i:out.members)if(i!=anchor&&std::any_of(groups.begin(),groups.end(),[&](const Group& g){return g.a==i||g.b==i;}))vars[i]=nv++;
    if(nv<1){reason("no_connected_surface_variables",int(tracks.size()),held);return out;}
    report("OpenCV: solving shared overhead lines and validating held-out panel geometry");
    struct Eval {double merit=-1e9,pb=0,pa=0,lb=0,la=0;int np=0,nl=0;};
    auto verify=[&](const std::vector<Matx33d>& T){
        Eval e;
        for(int i:out.members)if(vars[i]>=0&&!safe(T[i],views[i]))return e;
        for(auto& g:groups){
            std::vector<double> b,a;
            for(size_t k=0;k<g.p.size();++k)if(ground::tracks::heldPoint(g,k)){
                b.push_back(norm(g.p[k]-g.q[k]));
                a.push_back(norm(ground::tracks::mapped(T[g.a],g.p[k])-ground::tracks::mapped(T[g.b],g.q[k])));}
            if(b.empty())continue;double pb=ground::median(b),pa=ground::median(a);
            if(g.established){if(pa>std::max(.017,pb+.007))return e;continue;}
            if(pa>pb+.010)return e;e.pb+=pb;e.pa+=pa;++e.np;
        }
        for(auto m:matches)if(m.held){
            auto a=views[m.a].tracks.lines[m.i],b=views[m.b].tracks.lines[m.j];
            double lb=ground::tracks::lineError(a,b),la=ground::tracks::lineError(ground::tracks::mapped(T[m.a],a),ground::tracks::mapped(T[m.b],b));
            if(la>lb+.014)return e;e.lb+=lb;e.la+=la;++e.nl;
        }
        if(e.np<1||e.nl<1)return e;
        e.pb/=e.np;e.pa/=e.np;e.lb/=e.nl;e.la/=e.nl;
        if(e.pb-e.pa<.002||e.pa>.85*e.pb||e.lb-e.la<.0015||e.la>.87*e.lb)return e;
        e.merit=e.pb-e.pa+e.lb-e.la;return e;
    };
    Eval best;std::vector<Matx33d> chosen(n,Matx33d::eye());
    // Test a constrained affine common-plane fit first; permit projective
    // only if the independent evidence is better, just as on the floor.
    for(bool projective:{false,true})for(double s:{.09,.22,.48}){
        auto t=ground::tracks::optimize(tv,groups,tracks,vars,s,projective);auto e=verify(t);
        if(e.merit>best.merit){best=e;chosen=std::move(t);}
    }
    if(best.merit<=-1e8){reason("held_out_geometry_not_improved",int(tracks.size()),held);return out;}
    out.frames=frames;
    out.region=Mat::zeros(N,N,CV_8U);
    std::vector<Mat> correctedMask(n);
    for(int i:out.members){
        Matx33d P;for(int k=0;k<9;++k)P.val[k]=frames[i].original.val[k];
        Matx33d corrected=P*Q.inv()*chosen[i].inv()*Q;
        for(int k=0;k<9;++k)out.frames[i].projection.val[k]=float(corrected.val[k]);
        out.frames[i].ground=false;
        warpPerspective(componentMasks[i],correctedMask[i],Mat(D*chosen[i]*D.inv()),Size(N,N),INTER_NEAREST);
        bitwise_or(out.region,componentMasks[i],out.region);
        bitwise_or(out.region,correctedMask[i],out.region);
    }
    // Include the physical silhouette on both sides of the very small
    // displacement. No geometric taper or unrelated sky/ground warp.
    morphologyEx(out.region,out.region,MORPH_CLOSE,getStructuringElement(MORPH_ELLIPSE,Size(9,9)));
    dilate(out.region,out.region,getStructuringElement(MORPH_ELLIPSE,Size(15,15)));
    out.labels=Mat(baseline.size(),CV_16S,Scalar(-1));Rays rays(baseline.cols,baseline.rows);
    int labelled=0;
    for(int y=0;y<baseline.rows/2;++y)for(int x=0;x<baseline.cols;++x){
        auto ray=rays.ray(x,y);if(!contains(out,ray))continue;
        int original=baseline.at<short>(y,x);
        if(original<0||(frames[original].target!=27&&std::find(out.members.begin(),out.members.end(),original)==out.members.end()))continue;
        Sample bestSample;float bestScore=-9;
        Point2d plane(C+S*ray[0]/(-ray[1]),C+S*ray[2]/(-ray[1]));
        int votes=0;for(int i:out.members)if(inside(correctedMask[i],plane))++votes;
        for(int i:out.members){
            Sample p;if(!projectSample(out,i,ray,p))continue;
            float merit=p.score+(i==original?.055f:0.f);
            if(votes>=2&&!inside(correctedMask[i],plane))merit-=.18f;
            if(merit>bestScore){bestScore=merit;bestSample=p;}
        }
        if(bestSample.index>=0){out.labels.at<short>(y,x)=short(bestSample.index);++labelled;}
    }
    if(labelled<100){out.region.release();out.labels.release();reason("surface_footprint_too_small",int(tracks.size()),held);return out;}
    std::ostringstream os;os<<"{\"applied\":true,\"reason\":\"validated_shared_overhead_plane\",\"anchor\":"<<anchor
      <<",\"eligibleFrames\":"<<eligible.size()<<",\"detectedLines\":"<<lines<<",\"candidateCorners\":"<<keys
      <<",\"rawMatches\":"<<raw<<",\"verifiedPairs\":"<<pairs.size()<<",\"middleAnchorGroups\":"<<anchorGroups<<",\"trainingLineTracks\":"<<tracks.size()
      <<",\"heldOutLines\":"<<held<<",\"pointBefore\":"<<best.pb<<",\"pointAfter\":"<<best.pa
      <<",\"lineBefore\":"<<best.lb<<",\"lineAfter\":"<<best.la<<",\"labelledCells\":"<<labelled<<",\"members\":[";
    for(size_t k=0;k<out.members.size();++k){if(k)os<<",";int i=out.members[k];os<<"{\"source\":"<<i<<",\"matrix\":[";
        for(int j=0;j<9;++j){if(j)os<<",";os<<chosen[i].val[j];}os<<"]}";}
    os<<"],\"pairs\":[";
    for(size_t k=0;k<pairs.size();++k){if(k)os<<",";auto& p=pairs[k];os<<"{\"a\":"<<p.a<<",\"b\":"<<p.b<<",\"raw\":"<<p.raw
        <<",\"pointSupports\":"<<p.points.p.size()<<",\"lineSupports\":"<<p.lines.size()<<"}";}
    os<<"]}";out.diagnostics=os.str();
    report("OpenCV: independently validated shared overhead-panel geometry");
    return out;
}
} // namespace ceiling
