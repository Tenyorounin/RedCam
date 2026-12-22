// A second, isolated layer of evidence for structures that are not on the
// solved floor. Never changes the camera solve, ground homographies, coverage,
// exposure, baseline local field, or source/seam scores.
#pragma once
struct SurfaceMatch {Point2f p,d;float confidence;bool line=false,hold=false;};
struct SurfaceWarp {
    int a=-1,b=-1;
    Point2f center,lo,hi;
    Vec2f value=Vec2f(0,0),dx=Vec2f(0,0),dy=Vec2f(0,0);
    float split=.5f,before=0,after=0,correlationGain=0;
    int matched=0,held=0,lineSupport=0;
    Vec2f displacement(float x,float y)const{
        auto d=value+dx*((x-center.x)/64.f)+dy*((y-center.y)/64.f);
        float m=float(norm(d));if(m>10.f)d*=10.f/m;
        return d;
    }
    float weight(float x,float y)const{
        // One coherent mapping over the measured panel; feather only
        // outside its support. Never move the lower half of the sphere.
        return smooth((x-lo.x+48.f)/48.f)*smooth((hi.x+48.f-x)/48.f)
             *smooth((y-lo.y+60.f)/60.f)*smooth((hi.y+46.f-y)/46.f)
             *smooth((localH*.43f-y)/20.f);
    }
    Vec2f offset(int id,float x,float y)const{
        if(id!=a&&id!=b)return Vec2f(0,0);
        return displacement(x,y)*(weight(x,y)*(id==a?-split:1.f-split));
    }
};
struct SurfaceCheck {int a=-1,b=-1,raw=0,neutral=0,lines=0;std::string reason="insufficient_structure";};
struct SurfacePlan {
    std::vector<SurfaceWarp> warps;
    std::vector<SurfaceCheck> checks;
    Mat floorDistance; // positive only outside verified ground coverage
    int changedPixels=0,protectedPixels=0;
};
static bool structureMatch(const ProjectedPatch& a,const ProjectedPatch& b,Point p,Point& q,float& quality){
    constexpr int r=10,s=18;
    if(!a.patch(p.x,p.y)||a.high.empty()||b.high.empty())return false;
    Rect t(p.x-r-a.roi.x,p.y-r-a.roi.y,2*r+1,2*r+1);
    if((t&Rect(0,0,a.high.cols,a.high.rows))!=t)return false;
    Rect search(p.x-r-s,p.y-r-s,2*(r+s)+1,2*(r+s)+1);
    search&=b.roi;if(search.width<t.width||search.height<t.height)return false;
    Scalar mean,sd;meanStdDev(a.high(t),mean,sd);
    // A station panel joint is often only a few grey levels darker than
    // the adjacent panel. Do not discard it as "untextured".
    if(sd[0]<.28)return false;
    Mat response;
    matchTemplate(b.high(Rect(search.x-b.roi.x,search.y-b.roi.y,search.width,search.height)),a.high(t),response,TM_CCOEFF_NORMED);
    for(int yy=0;yy<response.rows;++yy)for(int xx=0;xx<response.cols;++xx)
        if(!b.patch(search.x+xx+r,search.y+yy+r))response.at<float>(yy,xx)=-2.f;
    double peak,second;Point loc;minMaxLoc(response,nullptr,&peak,nullptr,&loc);
    if(!std::isfinite(peak)||peak<.72)return false;
    q=Point(search.x+loc.x+r,search.y+loc.y+r);
    Rect exclusion(loc.x-4,loc.y-4,9,9);
    response(exclusion&Rect(0,0,response.cols,response.rows)).setTo(-2.f);
    minMaxLoc(response,nullptr,&second);if(peak-second<.06)return false;
    quality=float(peak);return true;
}
// Local line orientation also recognizes faint curved panel joints that
// are too short for a single LSD segment at this sampling resolution.
static bool surfaceLineAt(const ProjectedPatch& patch,Point p){
    if(!patch.patch(p.x,p.y))return false;
    const Point q=p-patch.roi.tl();
    if(!patch.lines.empty()&&patch.lines.at<uchar>(q))return true;
    if(q.x<9||q.y<9||q.x+9>=patch.high.cols||q.y+9>=patch.high.rows)return false;
    double xx=0,yy=0,xy=0;
    for(int y=q.y-8;y<=q.y+8;++y)for(int x=q.x-8;x<=q.x+8;++x){
        double u=patch.high.at<float>(y,x+1)-patch.high.at<float>(y,x-1);
        double v=patch.high.at<float>(y+1,x)-patch.high.at<float>(y-1,x);
        xx+=u*u;yy+=v*v;xy+=u*v;
    }
    return xx+yy>10.&&std::hypot(xx-yy,2*xy)>.48*(xx+yy);
}
static float surfaceMedian(std::vector<float> v){
    if(v.empty())return 1e6f;
    auto m=v.begin()+v.size()/2;std::nth_element(v.begin(),m,v.end());return *m;
}
static bool surfaceFit(const std::vector<SurfaceMatch>& matches,int terms,SurfaceWarp& w){
    std::vector<float> xs,ys,us,vs;
    for(const auto& m:matches)if(!m.hold){xs.push_back(m.p.x);ys.push_back(m.p.y);us.push_back(m.d.x);vs.push_back(m.d.y);}
    if(xs.size()<8)return false;
    w.center=Point2f(surfaceMedian(xs),surfaceMedian(ys));
    w.value=Vec2f(surfaceMedian(us),surfaceMedian(vs));w.dx=w.dy=Vec2f(0,0);
    for(int it=0;it<7;++it){
        Mat A=Mat::zeros(terms,terms,CV_64F),B=Mat::zeros(terms,2,CV_64F);
        for(const auto& m:matches)if(!m.hold){
            double f[3]={1.,(m.p.x-w.center.x)/64.,(m.p.y-w.center.y)/64.};
            Vec2f pred=w.displacement(m.p.x,m.p.y);
            float r=float(norm(pred-Vec2f(m.d.x,m.d.y)));
            double q=m.confidence/std::sqrt(1.+r*r/(1.3*1.3));
            for(int j=0;j<terms;++j){
                for(int k=0;k<terms;++k)A.at<double>(j,k)+=q*f[j]*f[k];
                B.at<double>(j,0)+=q*f[j]*m.d.x;B.at<double>(j,1)+=q*f[j]*m.d.y;
            }
        }
        for(int j=0;j<terms;++j)A.at<double>(j,j)+=j?.025:.0001;
        Mat solved;if(!solve(A,B,solved,DECOMP_CHOLESKY))return false;
        auto term=[&](int t){return t<terms?Vec2f(float(solved.at<double>(t,0)),float(solved.at<double>(t,1))):Vec2f(0,0);};
        w.value=term(0);w.dx=term(1);w.dy=term(2);
        if(norm(w.value)>10||norm(w.dx)>4.5||norm(w.dy)>4.5)return false;
    }
    std::vector<float> before,after;int improvement=0,supported=0,heldGood=0,lineSupport=0;
    w.lo=Point2f(localW,localH);w.hi=Point2f(0,0);
    for(const auto& m:matches){
        float r0=float(norm(m.d)),r1=float(norm(w.displacement(m.p.x,m.p.y)-Vec2f(m.d.x,m.d.y)));
        if(m.hold){before.push_back(r0);after.push_back(r1);if(r0-r1>.5f)++improvement;}
        if(r1<2.5f){
            if(m.hold)++heldGood;
            else {
                ++supported;if(m.line)++lineSupport;
                w.lo.x=std::min(w.lo.x,m.p.x);w.hi.x=std::max(w.hi.x,m.p.x);
                w.lo.y=std::min(w.lo.y,m.p.y);w.hi.y=std::max(w.hi.y,m.p.y);
            }
        }
    }
    w.matched=int(matches.size());w.held=int(before.size());w.lineSupport=lineSupport;
    w.before=surfaceMedian(before);w.after=surfaceMedian(after);
    // Spatially dispersed measurements and several reserved samples, not
    // two points on the same repeated tile edge.
    return supported>=8&&lineSupport>=3&&w.held>=4&&heldGood>=3&&improvement>=3&&
           w.hi.x-w.lo.x>=24&&w.hi.y-w.lo.y>=28&&w.before>=1.4f&&
           w.after<=w.before*.75f&&w.before-w.after>=.55f;
}
static double surfaceCorrelation(const BandCorrelation& q){
    if(q.n<36)return -2.;
    double va=q.aa-q.a*q.a/q.n,vb=q.bb-q.b*q.b/q.n;
    if(va<.07*q.n||vb<.07*q.n)return -2.;
    return (q.ab-q.a*q.b/q.n)/std::sqrt(va*vb);
}
static bool verifySurface(const ProjectedPatch& a,const ProjectedPatch& b,const std::vector<SurfaceMatch>& matches,SurfaceWarp& w){
    float best=-1.f,bestSplit=.5f;
    for(float split:{.5f,0.f,1.f}){
        int count=0,better=0,damaged=0;double gain=0;
        for(const auto& m:matches)if(m.hold){
            BandCorrelation x,y;
            for(int v=-8;v<=8;v+=2)for(int u=-8;u<=8;u+=2){
                float px=m.p.x+u,py=m.p.y+v;auto d=w.displacement(px,py)*w.weight(px,py);
                float a0,b0,a1,b1;
                if(!highSample(a,px,py,a0)||!highSample(b,px,py,b0)||
                    !highSample(a,px-split*d[0],py-split*d[1],a1)||
                    !highSample(b,px+(1-split)*d[0],py+(1-split)*d[1],b1))continue;
                x.add(a0,b0);y.add(a1,b1);
            }
            double r0=surfaceCorrelation(x),r1=surfaceCorrelation(y);
            if(r0<-1||r1<-1)continue;
            ++count;gain+=r1-r0;
            if(r1-r0>.04)++better;
            if(r0>.65&&r1<r0-.20)++damaged;
        }
        if(count>=4&&better>=3&&damaged<=1&&gain/count>.035&&gain/count>best){
            best=float(gain/count);bestSplit=split;
        }
    }
    if(best<0)return false;w.split=bestSplit;w.correlationGain=best;return true;
}
static SurfacePlan refineNonGround(const std::vector<Frame>& frames,const LocalAlignment& baseline,
                                  const std::function<void(const std::string&)>& report){
    SurfacePlan out;const int n=int(frames.size());
    report("OpenCV: checking upper structures without changing solved ground");
    std::vector<ProjectedPatch> patches(n);std::vector<char> needed(n,0);
    auto eligible=[&](int i,int j){
        int a=frames[i].target,b=frames[j].target;
        return a>=19&&a<=26&&b>=19&&b<=26&&(std::abs(a-b)==1||std::abs(a-b)==7);
    };
    for(const auto& p:baseline.pairs)if(eligible(p.a,p.b))needed[p.a]=needed[p.b]=1;
    for(int i=0;i<n;++i)if(needed[i])patches[i]=projectedPatch(frames[i],&baseline,i,true);
    for(const auto& p:baseline.pairs)if(eligible(p.a,p.b)){
        const int i=p.a,j=p.b;const auto& a=patches[i];const auto& b=patches[j];
        SurfaceCheck check;check.a=i;check.b=j;
        Rect roi=a.roi&b.roi&Rect(localPad+32,64,localW-64,int(localH*.43f)-64);
        if(roi.empty()){out.checks.push_back(check);continue;}
        std::vector<SurfaceMatch> neutral,lines;
        // The validation subset is determined by spatial grid location,
        // before matching/fitting; training samples cannot migrate into it.
        for(int y=64+std::max(0,(roi.y-64+9)/10)*10;y<roi.br().y;y+=10)
          for(int x=localPad+5+std::max(0,(roi.x-localPad-5+9)/10)*10;x<roi.br().x;x+=10){
            Point point(x,y);if(!a.patch(x,y)||!b.patch(x,y))continue;
            const auto atA=point-a.roi.tl();
            if(a.chroma.empty()||a.lines.empty())continue;
            bool plain=a.chroma.at<uchar>(atA)<=38;
            bool edge=surfaceLineAt(a,point);
            if(!plain&&!edge)continue;
            Point q,back;float c,reverse;
            if(!structureMatch(a,b,point,q,c)||!structureMatch(b,a,q,back,reverse)||norm(back-point)>2.)continue;
            Point atB=q-b.roi.tl();
            if(!b.roi.contains(q))continue;
            bool bothPlain=plain&&b.chroma.at<uchar>(atB)<=38;
            bool line=edge||surfaceLineAt(b,q);
            if(!bothPlain&&!line)continue;
            Point d=q-point;
            SurfaceMatch m{Point2f(float(x-localPad),float(y)),Point2f(float(d.x),float(d.y)),std::min(c,reverse),
                line,((x-localPad-5)/10+(y-4)/10)%3==0};
            ++check.raw;if(line){lines.push_back(m);++check.lines;}if(bothPlain){neutral.push_back(m);++check.neutral;}
        }
        SurfaceWarp best;float merit=-1e9f;
        // A low-chroma surface suppresses sky matches; the line-based pool
        // also handles coloured roofs, walls and other structural materials.
        for(const auto* pool:{&neutral,&lines}){
            if(pool->size()<12)continue;
            for(int terms:{1,3}){
                SurfaceWarp trial;trial.a=i;trial.b=j;
                if(!surfaceFit(*pool,terms,trial)){check.reason="held_out_geometry_not_improved";continue;}
                if(!verifySurface(a,b,*pool,trial)){check.reason="held_out_texture_not_improved";continue;}
                float quality=(trial.before-trial.after)+3.f*trial.correlationGain-(terms==3?.12f:0.f);
                if(quality>merit){best=trial;merit=quality;}
            }
            // Prefer the same-surface subset if independently validated.
            if(best.a>=0)break;
        }
        if(best.a>=0){out.warps.push_back(best);check.reason="validated_coherent_surface";}
        out.checks.push_back(check);
    }
    // Build a conservative distance mask of solved ground. The exact ray
    // is also tested at final resolution, so interpolation never unlocks a
    // ground-supported pixel. This mask affects only foreground alternatives.
    if(!baseline.foregroundAlternatives.empty()){
        Mat clear(localH,localW,CV_8U,Scalar(255));Rays rays(localW,localH);
        parallel_for_(Range(localH/2,localH),[&](const Range& r){
            for(int y=r.start;y<r.end;++y)for(int x=0;x<localW;++x){
                Vec3f ray=rays.ray(x,y);float u,v,s;
                for(const auto& f:frames)if(f.ground&&project(f,ray,u,v,s)){clear.at<uchar>(y,x)=0;break;}
            }
        });
        distanceTransform(clear,out.floorDistance,DIST_L2,3);
    }
    report("OpenCV: "+std::to_string(out.warps.size())+" separately validated upper-surface corrections, "+
        std::to_string(baseline.foregroundAlternatives.size())+" protected foreground alternatives");
    return out;
}
// Correct source sampling only. The baseline seam, ranking, coverage and
// exposure remain identical. Ground-supported rays cannot be changed.
static bool adjustSurfaceSamples(const std::vector<Frame>& frames,const LocalAlignment& baseline,
        const SurfacePlan& surface,const Vec3f& ray,float u,float v,
        std::vector<Sample>& candidates,Sample& a,Sample& b,bool& locked){
    locked=false;
    if(surface.warps.empty()&&baseline.foregroundAlternatives.empty())return false;
    bool upper=v<localH*.43f&&!surface.warps.empty(),foreground=false;
    if(!baseline.foregroundAlternatives.empty()){
        for(const auto& alt:baseline.foregroundAlternatives){
            if(v>alt.base.top-28.f&&v<alt.base.bottom+4.f){
                float x=u-alt.base.x;while(x>localW/2)x-=localW;while(x<-localW/2)x+=localW;
                if(std::abs(x)<168.f){foreground=true;break;}
            }
        }
    }
    if(!upper&&!foreground)return false;
    if(ray[1]>0.f){
        float sx,sy,score;
        for(const auto& f:frames)if(f.ground&&project(f,ray,sx,sy,score)){locked=true;return false;}
    }
    float guard=1.f;
    if(foreground&&!surface.floorDistance.empty()){
        int ix=(cvRound(u)%localW+localW)%localW,iy=std::max(0,std::min(localH-1,cvRound(v)));
        guard=smooth((surface.floorDistance.at<float>(iy,ix)-1.f)/7.f);
    }
    bool changed=false;
    for(auto& p:candidates){
        const auto& f=frames[p.index];if(f.ground)continue;
        Vec2f correction(0,0);
        if(upper&&f.target>=19&&f.target<=26){
            float sum=0;
            for(const auto& w:surface.warps)if(w.a==p.index||w.b==p.index){
                correction+=w.offset(p.index,u,v);sum+=w.weight(u,v);
            }
            correction*=1.f/std::max(1.f,sum);
        }
        float baselineY=v,adjustedY=v;
        for(const auto& alt:baseline.foregroundAlternatives)if(foreground&&(alt.base.a==p.index||alt.base.b==p.index)){
            float mask=guard*smooth((v-(alt.base.top-28.f))/24.f)*smooth((alt.base.bottom+4.f-v)/12.f);
            adjustedY+=mask*(alt.desired.shift(p.index,u,v)-alt.base.shift(p.index,u,v));
        }
        // For the alternate band use the same original field at the
        // adjusted band position, rather than composing independent splats.
        if(std::abs(adjustedY-baselineY)>.03f){
            float baseBand=0;for(const auto& band:baseline.bands)baseBand+=band.shift(p.index,u,v);
            auto f0=baseline.baseOffset(p.index,u,v+baseBand);
            auto f1=baseline.baseOffset(p.index,u,v+baseBand+adjustedY-v);
            correction+=Vec2f(0,adjustedY-v)+f1-f0;
        }
        if(norm(correction)<.05f)continue;
        // Upper estimates are in the already locally registered sphere.
        // Foreground alternatives alter its band sampling instead.
        float px,py,score;
        bool valid=false;
        if(upper&&f.target>=19&&f.target<=26){
            float u1=u+correction[0],v1=v+correction[1];
            valid=projectLocal(f,p.index,baseline,localRay(u1,v1),u1,v1,px,py,score);
        }else{
            auto d=baseline.offset(p.index,u,v)+correction;
            valid=project(f,localRay(u+d[0],v+d[1]),px,py,score);
        }
        if(!valid)continue;
        p.x=px;p.y=py;changed=true;
        if(p.index==a.index){a.x=px;a.y=py;}if(p.index==b.index){b.x=px;b.y=py;}
    }
    return changed;
}
