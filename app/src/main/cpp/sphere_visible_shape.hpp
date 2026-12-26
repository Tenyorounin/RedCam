// Final-visible residual measurement only. No camera poses or source meshes
// are changed. A pair of parallel, oppositely signed edges must independently
// agree that a small coherent bend remains after the accepted narrow repair.
#pragma once
namespace visible_shape {
constexpr double pi=3.14159265358979323846;
constexpr float step=1.f/3;
struct Strip {
    int w=0,h=0;float left=0,top=0,cx=0;
    std::vector<float> grad[3];
    std::vector<int> owner;
    bool edge(int k,float dx,float y,int sign,float radius,float minimum,float& py,float& strength)const{
        int x=int(std::lround((cx+dx-left)/step)),iy=int(std::lround((y-top)/step));
        if(x<0||x>=w||iy<0||iy>=h)return false;
        float best=0;int by=iy;
        int r=int(std::ceil(radius/step));
        for(int t=-r;t<=r;++t){
            int j=iy+t;if(j<0||j>=h||owner[j*w+x]<0)continue;
            float v=sign*grad[k][j*w+x],merit=v-.35f*std::abs(t);
            if(merit>best){best=merit;by=j;}
        }
        strength=sign*grad[k][by*w+x];py=top+by*step;
        return best>0&&strength>=minimum;
    }
};
static float lineY(double a,double b,float dx){
    double phi=dx*2*pi/1536;
    return float((std::atan(a*std::sin(phi)+b*std::cos(phi))+pi/2)*768/pi-.5);
}
struct Sample {float x,y,r,strength;};
struct Track {
    int k=0,sign=0;double a=0,b=0;float y=0,slope=0,quality=0,center=0,anchorError=0;
    std::vector<Sample> inner;
};
struct Correction {
    bool accepted=false;int tracks=0,pairs=0,k=-1;
    float lw=0,rw=0,shift=0,y=0,slope=0,gap=0,top=0,bottom=0,fitBefore=0,fitAfter=0,heldBefore=0,heldAfter=0;
    double a=0,b=0;
    Track first,second;
    float displacement(float dx,float yy) const {
        if(!accepted)return 0;
        auto ease=[](float t){t=std::max(0.f,std::min(1.f,t));return t*t*(3-2*t);};
        float width=dx<0?lw:rw;
        float dist=std::abs(dx);
        if(dist>=width)return 0;
        // Move both visible edges as one band. Fade outside the band,
        // not independently through its texture; no other geometry changes.
        float center=lineY(a,b,dx),z=yy-center;
        return shift*ease(1-dist/width)*ease((z+gap*.5f+23)/18)*ease((gap*.5f+23-z)/18);
    }
};
static bool fitAnchors(const std::vector<Sample>& p,double& a,double& b){
    double ss=0,cc=0,sc=0,sz=0,cz=0;
    for(const auto& s:p){double u=s.x*2*pi/1536,t=std::sin(u),c=std::cos(u),z=std::tan((s.y+.5)*pi/768-pi/2);ss+=t*t;cc+=c*c;sc+=t*c;sz+=t*z;cz+=c*z;}
    double det=ss*cc-sc*sc;
    if(det<1e-8)return false;
    a=(sz*cc-cz*sc)/det;b=(cz*ss-sz*sc)/det;return true;
}
static std::vector<Track> tracks(const Strip& s,float y0,float y1,int leftOwner,int rightOwner){
    std::vector<Track> candidates;
    for(int k=0;k<3;++k)for(int sign:{-1,1})for(float y=y0+6;y<=y1-1;y+=.75f)for(int si=-24;si<=24;++si){
        float slope=si*.025f;double b=std::tan((y+.5)*pi/768-pi/2),a=slope*(1+b*b);
        std::vector<Sample> outer;float strength=0;int sides[2]={0,0};
        for(int side:{-1,1})for(float d=55;d<=88;d+=3){
            float dx=side*d,py,v;
            if(!s.edge(k,dx,lineY(a,b,dx),sign,1.0f,5.f,py,v))continue;
            int x=int(std::lround((s.cx+dx-s.left)/step)),iy=int(std::lround((py-s.top)/step));
            if(s.owner[iy*s.w+x]!=(side<0?leftOwner:rightOwner))continue;
            outer.push_back({dx,py,0,v});strength+=std::min(v,35.f);++sides[side>0];
        }
        if(sides[0]<8||sides[1]<8||strength/24<7||!fitAnchors(outer,a,b))continue;
        float err=0;for(auto p:outer)err+=std::abs(p.y-lineY(a,b,p.x));
        err/=outer.size();if(err>.58f)continue;
        Track t;t.k=k;t.sign=sign;t.a=a;t.b=b;t.y=lineY(a,b,0);t.slope=(lineY(a,b,2)-lineY(a,b,-2))/4;
        t.anchorError=err;t.quality=strength/24;
        float sum=0,signSum=0;int n=0,central=0;float minStrength=std::max(5.f,t.quality*.48f);
        for(float dx=-50;dx<=50;dx+=2.5f){
            float expected=lineY(a,b,dx),py,v;
            if(!s.edge(k,dx,expected,sign,3.4f,minStrength,py,v))continue;
            int x=int(std::lround((s.cx+dx-s.left)/step)),iy=int(std::lround((py-s.top)/step));
            if(std::abs(dx)>12&&s.owner[iy*s.w+x]!=(dx<0?leftOwner:rightOwner))continue;
            float residual=py-expected;t.inner.push_back({dx,py,residual,v});
            if(std::abs(dx)<23){sum+=residual;++central;signSum+=residual>0?1:-1;}
            ++n;
        }
        if(n<31||central<14||std::abs(signSum)<central*.75f)continue;
        t.center=sum/central;if(std::abs(t.center)<.95f||std::abs(t.center)>3.3f)continue;
        // Do not interpret a mismatched isolated tile as a continuous edge.
        int jumps=0;for(size_t i=1;i<t.inner.size();++i)if(t.inner[i].x-t.inner[i-1].x<=3&&std::abs(t.inner[i].r-t.inner[i-1].r)>1.65f)++jumps;
        if(jumps>5)continue;
        candidates.push_back(std::move(t));
    }
    std::sort(candidates.begin(),candidates.end(),[](const Track& a,const Track& b){return a.quality-3*a.anchorError>b.quality-3*b.anchorError;});
    std::vector<Track> keep;
    for(auto& t:candidates){
        bool duplicate=false;for(const auto& u:keep)if(t.k==u.k&&t.sign==u.sign&&std::abs(t.y-u.y)<1.8f&&std::abs(t.slope-u.slope)<.045f){duplicate=true;break;}
        if(duplicate)continue;keep.push_back(std::move(t));if(keep.size()>=50)break;
    }
    return keep;
}
static float error(const Track& t,const Correction& c,int fold){
    float total=0;int n=0;
    for(auto p:t.inner){
        if(int(std::floor((p.x+50)/5))%2!=fold)continue;
        float d=c.displacement(p.x,lineY(t.a,t.b,p.x));
        total+=std::abs(p.r-d);++n;
    }
    return n>=12?total/n:100;
}
static Correction estimate(const Strip& s,float y0,float y1,int a,int b){
    auto lines=tracks(s,y0,y1,a,b);Correction best;best.tracks=int(lines.size());float merit=0;int pairs=0;
    for(size_t i=0;i<lines.size();++i)for(size_t j=i+1;j<lines.size();++j){
        const auto& l=lines[i];const auto& r=lines[j];
        float gap=std::abs(l.y-r.y);
        if(l.k!=r.k||l.sign==r.sign||gap<4||gap>17||std::abs(l.slope-r.slope)>.065f||l.center*r.center<=0||std::abs(l.center-r.center)>.8f)continue;
        ++pairs;Correction c;c.accepted=true;c.k=l.k;c.a=(l.a+r.a)/2;c.b=(l.b+r.b)/2;c.y=lineY(c.a,c.b,0);c.slope=(l.slope+r.slope)/2;c.gap=gap;
        // Entire influence is below the architecture, within the previous
        // verified narrow repair's vicinity. Never follow the paired edge
        // into adjacent, already good image regions.
        c.top=y0;c.bottom=y1+28;
        Correction none;
        float f0=error(l,none,0),f1=error(r,none,0),h0=error(l,none,1),h1=error(r,none,1);
        if(std::min(h0,h1)<.65f)continue;
        float minfit=1e9;Correction fitted;
        for(float lw:{40.f,48.f,56.f,64.f,72.f})for(float rw:{24.f,32.f,40.f,48.f,56.f,64.f})for(int i=3;i<=13;++i){
            c.lw=lw;c.rw=rw;c.shift=(l.center>0?1:-1)*i*.25f;
            // Bound strain and maximum displacement; small and smooth.
            if(std::abs(c.shift)*1.5f/std::min(lw,rw)>.18f)continue;
            float x=error(l,c,0),y=error(r,c,0);
            if(x+y<minfit){minfit=x+y;fitted=c;}
        }
        if(!fitted.accepted)continue;
        float h2=error(l,fitted,1),h3=error(r,fitted,1);
        if(h2>h0*.62f||h3>h1*.62f||h0-h2<.35f||h1-h3<.35f||minfit>(f0+f1)*.62f)continue;
        fitted.fitBefore=(f0+f1)/2;fitted.fitAfter=minfit/2;
        fitted.heldBefore=(h0+h1)/2;fitted.heldAfter=(h2+h3)/2;
        float score=(fitted.heldBefore-fitted.heldAfter)*std::min(l.quality,r.quality)/(1+fitted.heldAfter);
        if(score>merit){merit=score;fitted.first=l;fitted.second=r;best=fitted;}
    }
    best.tracks=int(lines.size());best.pairs=pairs;return best;
}
// Check the actual resampled pixels, not merely the displacement model.
static bool verify(const Strip& s,const Correction& c,float& verifiedBefore,float& verifiedAfter){
    verifiedBefore=verifiedAfter=0;
    for(const Track* t:{&c.first,&c.second}){
        float before=0,after=0;int n=0,possible=0;
        for(auto p:t->inner){
            if(int(std::floor((p.x+50)/5))%2!=1)continue;
            ++possible;float py,strength;
            float expected=lineY(t->a,t->b,p.x);
            if(!s.edge(t->k,p.x,expected,t->sign,3.4f,std::max(4.f,t->quality*.4f),py,strength))continue;
            before+=std::abs(p.r);after+=std::abs(py-expected);++n;
        }
        if(n<12||n<possible*.90f)return false;
        before/=n;after/=n;
        if(after>before*.72f||before-after<.28f)return false;
        verifiedBefore+=before*.5f;verifiedAfter+=after*.5f;
    }
    return true;
}
} // namespace visible_shape
