// Residual structural registration on the actual, already-aligned spherical
// overlap. Keep the source ownership, ground homographies and existing local
// correction intact. No plane re-render or reassignment of sky/roof pixels.
#pragma once
namespace ceiling {
using namespace cv;
struct Correction {
    int source=-1;
    float center=0,halfWidth=0,top=0,bottom=0,anchor=0,dy=0,slope=0,xSlope=0;
    // One coherent affine progression, not independent line splats. The
    // taper is outside the measured structure; ground is never modified.
    float shift(float x,float y)const{
        float dx=x-center;while(dx>localW/2)dx-=localW;while(dx<-localW/2)dx+=localW;
        float wx=smooth((halfWidth-std::abs(dx))/35.f);
        float wy=smooth((y-(top-25.f))/25.f)*smooth((bottom-y)/22.f);
        return wx*wy*std::max(-6.f,std::min(6.f,dy+slope*(y-anchor)+xSlope*dx));
    }
};
struct Plan {
    Mat region,labels; // retained for diagnostics compatibility, never relabelled
    std::vector<Correction> corrections;
    std::string diagnostics="{\"applied\":false,\"reason\":\"not_attempted\"}";
    int rendered=0,fallback=0;
};
struct Profile {
    int a=-1,b=-1;
    float x=0,y=0,shift=0,peak=0,baseline=0;
    bool skyline=false,holdout=false;
    std::vector<float> corr;
    float at(float shift)const{
        float t=std::max(0.f,std::min(28.f,(shift+7.f)*2.f));
        int k=std::min(27,int(t));float f=t-k;
        return corr[k]*(1.f-f)+corr[k+1]*f;
    }
};
struct Seam {
    int a=-1,b=-1;
    std::vector<std::vector<float>> columns;
    std::vector<Profile> profiles;
    float x(float y)const{
        int row=std::max(0,std::min(int(columns.size())-1,cvRound(y/2.f)));
        for(int d=0;d<=3;++d)for(int r:{row-d,row+d})if(r>=0&&r<int(columns.size())&&!columns[r].empty()){
            auto v=columns[r];std::sort(v.begin(),v.end());return v[v.size()/2];
        }
        return -1.f;
    }
};
static bool material(const Vec3f& c){
    float hi=std::max(c[0],std::max(c[1],c[2])),lo=std::min(c[0],std::min(c[1],c[2]));
    return hi-lo<43.f&&hi<215.f&&luminance(c)>53.f;
}
static bool sky(const Vec3f& c){
    float hi=std::max(c[0],std::max(c[1],c[2])),lo=std::min(c[0],std::min(c[1],c[2]));
    return hi-lo>45.f||luminance(c)>215.f;
}
static bool sample(const std::vector<Frame>& frames,const LocalAlignment& local,const std::vector<Vec3f>& gains,
        int i,float x,float y,Vec3f& c){
    float sx,sy,s;if(!projectLocal(frames[i],i,local,localRay(x,y),x,y,sx,sy,s))return false;
    c=color(frames[i],{i,sx,sy,s}).mul(gains[i]);return true;
}
// Independent silhouette detection on each source. Require actual sky above
// and a substantial continuous neutral surface below, not an image border.
static float skyline(const std::vector<Frame>& frames,const LocalAlignment& local,const std::vector<Vec3f>& gains,
        const Seam& seam,int id){
    float best=-1,by=-1;
    for(int y=55;y<=213;y+=2){
        float x=seam.x(float(y));if(x<0)continue;
        int below=0,above=0,valid=0;
        for(int dx=-14;dx<=14;dx+=4){
            for(int dy:{-11,-7,-3,4,9,14,19}){
                Vec3f c;if(!sample(frames,local,gains,id,x+dx,y+dy,c))continue;++valid;
                if(dy<0&&sky(c))++above;
                if(dy>0&&material(c))++below;
            }
        }
        if(valid<49||below<19||above<12)continue;
        const float q=float(below)/32.f*float(above)/24.f;
        if(q>best){best=q;by=float(y);}
    }
    return by;
}
struct Corr {
    double a=0,b=0,aa=0,bb=0,ab=0;int n=0;
    void add(float x,float y){a+=x;b+=y;aa+=x*x;bb+=y*y;ab+=x*y;++n;}
    float value()const{
        if(n<85)return -2;
        double va=aa-a*a/n,vb=bb-b*b/n;
        if(va<.85*n||vb<.85*n)return -2;
        return float((ab-a*b/n)/std::sqrt(va*vb));
    }
};
// Center each strip on the actual source boundary, and use signed normal
// displacement of the complete edge profile. Half-pixel candidates include
// the unchanged solution. Split x columns for independent validation.
static Profile profile(const ProjectedPatch& a,const ProjectedPatch& b,const Seam& seam,
        float y,bool outline,bool holdout){
    Profile p;p.a=seam.a;p.b=seam.b;p.x=seam.x(y);p.y=y;p.skyline=outline;p.holdout=holdout;
    p.corr.assign(29,-2.f);if(p.x<0)return p;
    for(int k=0;k<29;++k){
        float d=(k-14)*.5f;Corr corr;
        for(int yy=-7;yy<=7;++yy)for(int xx=-14+(holdout?1:0);xx<=14;xx+=2){
            float v,w;
            if(highSample(a,p.x+xx,y+yy,v)&&highSample(b,p.x+xx,y+yy+d,w))corr.add(v,w);
        }
        p.corr[k]=corr.value();
    }
    p.baseline=p.corr[14];auto it=std::max_element(p.corr.begin(),p.corr.end());
    p.peak=*it;p.shift=float(it-p.corr.begin()-14)*.5f;
    // Distinct matches only; do not snap to another repeated panel/step.
    float second=-2;int index=int(it-p.corr.begin());
    for(int k=0;k<29;++k)if(std::abs(k-index)>=5)second=std::max(second,p.corr[k]);
    if(p.peak<.58f||p.peak-second<.12f||p.baseline< -1.f)p.peak=-2.f;
    return p;
}
static Plan fit(const std::vector<Frame>& frames,const std::vector<Vec3f>& gains,
        const Mat& ownership,const LocalAlignment& local,const std::function<void(const std::string&)>& report){
    Plan out;int n=int(frames.size());
    if(ownership.empty())return out;
    report("OpenCV: checking roof outlines and full structural edge sequences on the existing seams");
    std::vector<Seam> seams;
    auto eligible=[&](int a,int b){
        if(a<0||b<0||a==b)return false;
        int i=frames[a].target,j=frames[b].target;
        if(i>=19&&i<=26&&j>=19&&j<=26&&(std::abs(i-j)==1||std::abs(i-j)==7))return true;
        for(const auto& q:local.bands)if(q.a==a&&q.b==b&&q.top<localH*.54f)return true;
        return false;
    };
    for(int y=0;y<ownership.rows;++y)for(int x=1;x<ownership.cols;++x){
        int a=ownership.at<short>(y,x-1),b=ownership.at<short>(y,x);
        if(a>b)std::swap(a,b);if(!eligible(a,b))continue;
        auto it=std::find_if(seams.begin(),seams.end(),[&](const Seam& s){return s.a==a&&s.b==b;});
        if(it==seams.end()){Seam s;s.a=a;s.b=b;s.columns.resize(ownership.rows);seams.push_back(std::move(s));it=seams.end()-1;}
        it->columns[y].push_back(float(x*2)-.5f);
    }
    std::vector<ProjectedPatch> patches(n);std::vector<char> ready(n,0);
    auto get=[&](int i)->const ProjectedPatch& {
        if(!ready[i]){patches[i]=projectedPatch(frames[i],&local,i);ready[i]=1;}return patches[i];
    };
    std::vector<float> roofTop(n,1e5f),roofEnd(n,0.f);
    int outlines=0,measurements=0;
    for(auto& s:seams){
        bool upper=frames[s.a].target>=19;
        float begin=0,end=0,edge=0;
        if(upper){
            float a=skyline(frames,local,gains,s,s.a),b=skyline(frames,local,gains,s,s.b);
            if(a<0||b<0||std::abs(a-b)>10.f)continue;
            edge=(a+b)*.5f;begin=edge;end=std::min(256.f,edge+145.f);
            auto first=profile(get(s.a),get(s.b),s,edge,true,false);
            auto check=profile(get(s.a),get(s.b),s,edge,true,true);
            // Sign and size must agree with independently detected outlines.
            if(first.peak<0||check.peak<0||std::abs(first.shift-(b-a))>3.f||std::abs(first.shift-check.shift)>1.5f)continue;
            s.profiles.push_back(first);s.profiles.push_back(check);++outlines;
            for(int i:{s.a,s.b}){roofTop[i]=std::min(roofTop[i],edge-5);roofEnd[i]=std::max(roofEnd[i],end+22);}
            begin=edge+12;
        }else{
            for(const auto& q:local.bands)if(q.a==s.a&&q.b==s.b){begin=q.top-35.f;end=q.top+19.f;}
        }
        if(end<=begin)continue;
        for(float y=begin;y<=end;y+=8.f){
            float x=s.x(y);if(x<0)continue;
            if(upper){
                // Do not use clouds or distant buildings as panel evidence.
                int good=0,attempt=0;
                for(int dx:{-10,0,10})for(int dy:{-4,4})for(int id:{s.a,s.b}){
                    Vec3f c;++attempt;if(sample(frames,local,gains,id,x+dx,y+dy,c)&&material(c))++good;
                }
                if(good<attempt*3/4)continue;
            }
            auto p=profile(get(s.a),get(s.b),s,y,false,false);
            auto verify=profile(get(s.a),get(s.b),s,y,false,true);
            if(p.peak<0||verify.peak<0||std::abs(p.shift-verify.shift)>1.f)continue;
            s.profiles.push_back(std::move(p));s.profiles.push_back(std::move(verify));++measurements;
        }
    }
    // Search a small, physically coherent vertical scale/translation for a
    // source. Candidate must improve the silhouette *and* internal lines
    // against both adjacent seams, using held-out columns. Zero remains the
    // default. No changed pixels are allowed at unmeasured lower latitudes.
    struct Choice{Correction c;float score=0,before=0,after=0;int held=0,edges=0;};
    std::vector<Choice> choices;
    for(int i=0;i<n;++i){
        bool upper=frames[i].target>=19&&frames[i].target<=26;
        std::vector<const Profile*> ps;std::vector<int> neighbours;
        for(auto& s:seams)if(s.a==i||s.b==i){
            if(s.profiles.empty())continue;
            neighbours.push_back(s.a==i?s.b:s.a);
            for(auto& p:s.profiles)ps.push_back(&p);
        }
        if(ps.size()<8||(upper&&neighbours.size()<2))continue;
        Correction base;base.source=i;
        float minX=1e5f,maxX=-1e5f;
        for(auto p:ps){minX=std::min(minX,p->x);maxX=std::max(maxX,p->x);}
        if(maxX-minX>330.f)continue; // do not bridge unrelated longitude regions
        base.center=(minX+maxX)*.5f;base.halfWidth=(maxX-minX)*.5f+65.f;
        if(upper){
            base.top=roofTop[i];base.bottom=std::min(278.f,roofEnd[i]);base.anchor=base.top;
        }else{
            bool found=false;for(const auto& q:local.bands)if(q.a==i||q.b==i){
                base.top=q.top-35.f;base.anchor=q.top-20.f;base.bottom=std::min(localH*.55f,q.top+15.f);found=true;break;}
            if(!found)continue;
        }
        Choice best;float bestTraining=-1.f;
        for(float dy=upper?-6.f:-3.f;dy<=(upper?6.f:3.f);dy+=.5f)
            for(float slope=upper?-.055f:-.025f;slope<=(upper?.0551f:.0251f);slope+=upper?.005f:.0125f)
            for(float xs=upper?-.012f:0.f;xs<=(upper?.0121f:.0001f);xs+=.003f){
                if(std::abs(dy)<.25f&&std::abs(slope)<.003f&&std::abs(xs)<.001f)continue;
                Correction c=base;c.dy=dy;c.slope=slope;c.xSlope=xs;
                double train=0;int nt=0,improved=0,damaged=0,edges=0,edgeImproved=0;
                for(auto p:ps)if(!p->holdout){
                    float pred=c.shift(p->x,p->y)*(p->a==i?-1.f:1.f);
                    float r0=p->baseline,r1=p->at(pred);
                    if(r1<-1.f){++damaged;continue;}
                    float gain=r1-r0;train+=gain*(p->skyline?3.f:1.f);++nt;
                    if(gain>.10f)++improved;
                    if(r0>.62f&&gain<-.11f)++damaged;
                    if(p->skyline){
                        ++edges;float old=std::abs(p->shift),now=std::abs(p->shift-pred);
                        if(now>old+.5f||(old>=1.5f&&now>old*.75f))++damaged;
                        if(old>=1.5f&&now<old*.65f)++edgeImproved;
                    }
                }
                if(nt<4||damaged||improved<(upper?3:2)||train/nt<(upper?.08:.055))continue;
                if(upper&&(edges<2||edgeImproved<1))continue;
                // Candidate selection only uses training columns.
                float quality=float(train/nt);
                if(quality>bestTraining){bestTraining=quality;best.c=c;}
            }
        if(best.c.source>=0){
            // Validate the actual mapping of the chosen source, not the
            // approximate relative-shift model used to search candidates.
            double bef=0,aft=0,weight=0;int improved=0,damaged=0,edges=0,edgeImproved=0,nh=0;
            for(auto p:ps)if(p->holdout){
                Corr before,after;
                const auto& a=get(p->a);const auto& b=get(p->b);
                for(int yy=-7;yy<=7;++yy)for(int xx=-13;xx<=14;xx+=2){
                    float u=p->x+xx,v=p->y+yy,d=best.c.shift(u,v),va,vb,wa,wb;
                    if(!highSample(a,u,v,va)||!highSample(b,u,v,vb)||
                       !highSample(a,u,v+(p->a==i?d:0.f),wa)||!highSample(b,u,v+(p->b==i?d:0.f),wb))continue;
                    before.add(va,vb);after.add(wa,wb);
                }
                float r0=before.value(),r1=after.value();
                if(r0<-1.f||r1<-1.f){++damaged;continue;}
                float gain=r1-r0,w=p->skyline?3.f:1.f;bef+=r0*w;aft+=r1*w;weight+=w;++nh;
                if(gain>.10f)++improved;
                if(r0>.62f&&gain<-.11f)++damaged;
                if(p->skyline){
                    ++edges;
                    float pred=best.c.shift(p->x,p->y)*(p->a==i?-1.f:1.f);
                    float old=std::abs(p->shift),now=std::abs(p->shift-pred);
                    if(now>old+.5f||(old>=1.5f&&(now>old*.75f||gain<.12f)))++damaged;
                    if(old>=1.5f&&now<old*.65f&&gain>.12f)++edgeImproved;
                }
            }
            float quality=weight>0?float((aft-bef)/weight):0.f;
            if(nh<4||damaged||improved<(upper?3:2)||quality<(upper?.12f:.065f)||
                (upper&&(edges<2||edgeImproved<1)))best.c.source=-1;
            else{best.score=quality;best.before=float(bef/weight);best.after=float(aft/weight);best.held=nh;best.edges=edges;}
        }
        if(best.c.source>=0)choices.push_back(best);
    }
    std::sort(choices.begin(),choices.end(),[](const Choice& a,const Choice& b){return a.score>b.score;});
    std::vector<char> occupied(n,0);
    std::ostringstream log;log<<"{\"applied\":";
    // Keep independent corrections independent. Two candidates sharing a
    // verified boundary would invalidate the held-out single-source test.
    std::vector<Choice> accepted;
    for(auto c:choices){
        int i=c.c.source;if(occupied[i])continue;
        accepted.push_back(c);out.corrections.push_back(c.c);occupied[i]=1;
        for(auto& s:seams)if(!s.profiles.empty()&&(s.a==i||s.b==i))occupied[s.a==i?s.b:s.a]=1;
    }
    log<<(accepted.empty()?"false":"true")<<",\"reason\":\"actual_seam_residual_validation\",\"verifiedOutlines\":"<<outlines<<",\"profileMeasurements\":"<<measurements<<",\"members\":[";
    for(size_t k=0;k<accepted.size();++k){if(k)log<<",";auto q=accepted[k];
        log<<"{\"source\":"<<q.c.source<<",\"surface\":\""<<(frames[q.c.source].target>=19?"overhead":"foreground_steps")<<"\",\"center\":"<<q.c.center<<",\"top\":"<<q.c.top<<",\"bottom\":"<<q.c.bottom
           <<",\"dy\":"<<q.c.dy<<",\"slope\":"<<q.c.slope<<",\"xSlope\":"<<q.c.xSlope<<",\"anchor\":"<<q.c.anchor<<",\"heldOutProfiles\":"<<q.held
           <<",\"outlineChecks\":"<<q.edges<<",\"correlationBefore\":"<<q.before<<",\"correlationAfter\":"<<q.after<<"}";
    }
    log<<"]}";out.diagnostics=log.str();
    report("OpenCV: "+std::to_string(accepted.size())+" independently verified structural residual corrections");
    return out;
}
inline bool refine(const Plan& plan,const std::vector<Frame>& frames,const LocalAlignment& local,
        float u,float v,Sample& p){
    for(const auto& c:plan.corrections)if(c.source==p.index){
        float dy=c.shift(u,v);if(std::abs(dy)<.03f)return false;
        float sx,sy,s;
        if(projectLocal(frames[p.index],p.index,local,localRay(u,v+dy),u,v+dy,sx,sy,s)){
            p.x=sx;p.y=sy;return true; // preserve ownership score
        }
        return false;
    }
    return false;
}
} // namespace ceiling
