// Independent actual-seam validation of the mirrored physical plane.
// Compare against the complete Build 227 projection, not a weaker baseline.
#pragma once
namespace upper {
using namespace cv;
struct Plan {bool accepted=false;std::string diagnostics="{\"applied\":false}";long long rendered=0;};
inline bool has(const pole::Proposal& p,int i){return i>=0&&i<int(p.surfaces.size())&&!p.surfaces[i].support.empty();}
inline bool refine(const pole::Proposal& plan,const std::vector<Frame>& frames,const Vec3f& ray,Sample& p){
    if(ray[1]>=-.30f||!has(plan,p.index))return false;
    const auto& s=plan.surfaces[p.index];
    float gx=pole::chartCenter+pole::chartScale*ray[0]/(-ray[1]),gy=pole::chartCenter+pole::chartScale*ray[2]/(-ray[1]);
    int x=int(gx),y=int(gy);if(gx<0||gy<0||x>=pole::grid-1||y>=pole::grid-1)return false;
    float fx=gx-x,fy=gy-y;
    float w=smooth((1-fy)*((1-fx)*s.support.at<float>(y,x)+fx*s.support.at<float>(y,x+1))+
        fy*((1-fx)*s.support.at<float>(y+1,x)+fx*s.support.at<float>(y+1,x+1)));
    if(w<.001f)return false;
    Vec3f h=s.projection*ray;if(h[2]<=1e-7f||!std::isfinite(h[2]))return false;
    float px=h[0]/h[2],py=h[1]/h[2];const auto& f=frames[p.index];
    if(!std::isfinite(px)||!std::isfinite(py)||px<0||py<0||px>f.image->cols-1||py>f.image->rows-1)return false;
    // Bound correction symmetrically and taper at the source image border.
    // A rejected point always retains the baseline sample.
    float d=std::hypot((px-p.x)*f.invW,(py-p.y)*f.invH);
    w*=smooth((.16f-d)/.035f)*smooth((std::min(std::min(px*f.invW,1-px*f.invW),std::min(py*f.invH,1-py*f.invH)))/.025f);
    if(w<.001f||d*w<.00015f)return false;
    p.x+=w*(px-p.x);p.y+=w*(py-p.y);return true;
}
static Plan validate(const pole::Proposal& candidate,const std::vector<Frame>& frames,const LocalAlignment& local,
                     const Mat& labels,const ceiling::Plan& previous,const std::function<void(const std::string&)>& report){
    Plan result;
    if(labels.empty()||std::none_of(candidate.surfaces.begin(),candidate.surfaces.end(),[](const pole::Surface& s){return !s.support.empty();}))return result;
    report("OpenCV: checking shared ceiling and zenith geometry against existing seams");
    struct Pair {std::vector<Point2f> cells;double before=0,after=0;int count=0,changed=0;};
    std::map<std::pair<int,int>,Pair> pairs;
    for(int y=2;y<labels.rows*0.42f;++y)for(int x=0;x<labels.cols;++x){
        int a=labels.at<short>(y,x);
        for(int b:{int(labels.at<short>(y,(x+1)%labels.cols)),int(labels.at<short>(y+1,x))}){
            if(a<0||b<0||a==b||(!has(candidate,a)&&!has(candidate,b)))continue;
            auto& p=pairs[{std::min(a,b),std::max(a,b)}];
            p.cells.emplace_back((x+.5f)*localW/labels.cols-.5f,(y+.5f)*localH/labels.rows-.5f);
        }
    }
    auto corr=[](const std::vector<float>& a,const std::vector<float>& b){
        double aa=0,bb=0,ab=0;
        for(size_t k=0;k<a.size();++k){aa+=a[k]*a[k];bb+=b[k]*b[k];ab+=a[k]*b[k];}
        if(aa<a.size()*2.25||bb<b.size()*2.25)return -2.;
        return ab/std::sqrt(aa*bb);
    };
    for(auto& entry:pairs){
        int a=entry.first.first,b=entry.first.second;auto& p=entry.second;
        const int stride=std::max(3,int(p.cells.size()/80));
        for(size_t j=1;j<p.cells.size();j+=stride){
            auto center=p.cells[j];float v[4][7][7];bool ok=true,changed=false;
            for(int dy=0;dy<7&&ok;++dy)for(int dx=0;dx<7&&ok;++dx){
                float u=center.x+2*(dx-3),y=center.y+2*(dy-3);
                Vec3f ray=localRay(u,y);
                for(int k=0;k<2;++k){
                    int id=k?b:a;float sx,sy,score;
                    if(!projectLocal(frames[id],id,local,ray,u,y,sx,sy,score)){ok=false;break;}
                    Sample old{id,sx,sy,score},now=old;
                    ceiling::refine(previous,frames,local,u,y,old);
                    if(has(candidate,id))changed|=refine(candidate,frames,ray,now);
                    else now=old;
                    v[k][dy][dx]=luminance(color(frames[id],old));
                    v[k+2][dy][dx]=luminance(color(frames[id],now));
                }
            }
            if(!ok)continue;
            std::vector<float> g[4];
            for(int k=0;k<4;++k)for(int y=0;y<6;++y)for(int x=0;x<6;++x){
                g[k].push_back(v[k][y][x+1]-v[k][y][x]);g[k].push_back(v[k][y+1][x]-v[k][y][x]);
            }
            double before=corr(g[0],g[1]),after=corr(g[2],g[3]);
            // Losing texture after a correction is itself a regression.
            if(before< -1.5)continue;if(after< -1.5)after=-1.;
            p.before+=before;p.after+=after;++p.count;p.changed+=changed;
        }
    }
    int tested=0,improved=0,patches=0,changed=0;bool regressed=false;
    double before=0,after=0;
    std::vector<int> evidence(frames.size(),0);
    std::ostringstream log;log<<"[";
    bool comma=false;
    for(auto& e:pairs){
        auto& p=e.second;int a=e.first.first,b=e.first.second;
        if(comma)log<<",";comma=true;
        double x=p.count?p.before/p.count:0,y=p.count?p.after/p.count:0;
        log<<"{\"a\":"<<frames[a].target<<",\"b\":"<<frames[b].target<<",\"patches\":"<<p.count
           <<",\"changed\":"<<p.changed<<",\"before\":"<<x<<",\"after\":"<<y<<"}";
        if(p.count<4)continue;
        ++tested;patches+=p.count;changed+=p.changed;before+=x;after+=y;
        if(y-x>.045&&p.changed>=3){++improved;++evidence[a];++evidence[b];}
        if(y<x-.075)regressed=true;
    }
    log<<"]";
    bool allSupported=true;
    for(size_t k=0;k<frames.size();++k)if(has(candidate,int(k))&&evidence[k]==0)allSupported=false;
    result.accepted=tested>=3&&patches>=18&&changed>=12&&improved>=2&&!regressed&&allSupported&&(after-before)>.035*tested;
    std::ostringstream stats;
    stats<<"{\"applied\":"<<(result.accepted?"true":"false")<<",\"comparedAgainst\":\"build_227\",\"testedSeams\":"<<tested
         <<",\"improvedSeams\":"<<improved<<",\"patches\":"<<patches<<",\"regression\":"<<(regressed?"true":"false")
         <<",\"everyCandidateCorroborated\":"<<(allSupported?"true":"false")<<",\"pairs\":"<<log.str()<<"}";
    result.diagnostics=stats.str();
    report(result.accepted?"OpenCV: shared upper plane validated":"OpenCV: shared upper plane rejected; retaining Build 227 geometry");
    return result;
}
} // namespace upper
