#include <cassert>
#include <iostream>
#include "../../main/cpp/sphere_ring_calibration.hpp"
#include "../../main/cpp/sphere_capture_graph.hpp"
#include "../../main/cpp/sphere_capture_assembly.hpp"
#include "../../main/cpp/sphere_frontier_policy.hpp"
#include "../../main/cpp/sphere_photometric_graph.hpp"
using namespace cv;
using namespace sphere_ring;
static Matx33d yawR(double y){double a=y*deg;return Matx33d(cos(a),0,sin(a),0,1,0,-sin(a),0,cos(a));}
static Point2f pixel(const View& v,Vec3d world){
    auto q=v.R.t()*world;double f=v.focal*std::max(v.size.width,v.size.height);
    return Point2f(float((q[0]/q[2]*f+v.cx*v.size.width)/(v.size.width-1)),
                   float((q[1]/q[2]*f+v.cy*v.size.height)/(v.size.height-1)));
}

// Full capture with a genuinely unmatchable floor pole. Real correspondences
// span the remaining overlapping frames. The primary chart must include the
// floor at recorded pose without inventing any descriptor matches.
static void testFullCapture(){
    std::vector<View> actual,measured;
    auto pitch=[](double p){double a=-p*deg;return Matx33d(1,0,0,0,cos(a),-sin(a),0,sin(a),cos(a));};
    for(int i=0;i<28;++i){
        double yaw=0,p=0;
        if(i==0)p=90;
        else if(i<=8){yaw=(i-1)*45.;p=43;}
        else if(i<=18)yaw=(i-9)*36.;
        else if(i<=26){yaw=(i-19)*45.;p=-43;}
        else p=-90;
        View v{yawR(yaw)*pitch(p),.85,.5,.5,Size(480,640)};actual.push_back(v);
        v.focal=.7046569;v.R=expRotation(Vec3d(2*sin(i*1.3),2*cos(i*.9),1.2*sin(i*.7))*deg)*v.R;
        measured.push_back(v);
    }
    std::vector<Pair> pairs;
    for(int a=1;a<28;++a)for(int b=a+1;b<28;++b){
        Pair e{a,b,{}};
        for(int x=1;x<20;++x)for(int y=1;y<24;++y){
            Point2f u(x/20.f,y/24.f);
            auto world=actual[a].R*ray(actual[a],u,1.);
            if((actual[b].R.t()*world)[2]<=0)continue;
            auto q=pixel(actual[b],world);
            if(q.x<.02||q.x>.98||q.y<.02||q.y>.98)continue;
            q+=Point2f(.0003f*sin(x*3+y*7),.0003f*cos(x*5-y*2));
            e.points.emplace_back(u,q);
        }
        if(e.points.size()<20)continue;
        std::vector<std::pair<Point2f,Point2f>> limited;
        int step=std::max(1,int(e.points.size()/80));
        for(size_t i=0;i<e.points.size();i+=step)limited.push_back(e.points[i]);
        e.points.swap(limited);pairs.push_back(std::move(e));
    }
    auto r=sphere_capture::solveGraph(measured,pairs);
    std::cout<<"Full capture graph "<<r.accepted<<": "<<r.visual<<" visual, "<<r.poseOnly
             <<" pose-only, scale "<<r.scale<<", held-out "<<r.before<<" -> "<<r.after
             <<", coverage "<<r.coverageAfter<<"\n";
    assert(r.accepted&&r.views.size()==28&&r.visual>=20&&r.poseOnly>=1&&!r.supported[0]);
    assert(rotationDistance(r.views[0].R,measured[0].R)<.001);
    assert(r.after<.85&&r.after<r.before*.70&&r.coverageAfter>=.995);
    assert(std::abs(r.scale-.85/.7046569)<.08);
    // A sparse or corrupted graph must still use the established recovery.
    pairs.resize(4);assert(!sphere_capture::solveGraph(measured,pairs).accepted);
}

// A disconnected tail joins one verified camera at a time. The anchors
// remain bit-for-bit unchanged; a blank frame and an absent frame are not
// promoted, and unrelated correspondences cannot create a visual camera.
static void testProgressiveAssembly(){
    std::vector<View> truth,views;
    for(int i=0;i<6;++i){View v{yawR(i*19.),.85,.5,.5,Size(480,640)};truth.push_back(v);views.push_back(v);}
    views[2].R=yawR(42.);views[3].R=yawR(52.);views[4].R=yawR(81.);
    views[5].focal=0.;
    const auto before=views;std::vector<int> priority{2,2,1,1,1,0};
    std::vector<Pair> pairs;
    for(auto ids:std::vector<std::pair<int,int>>{{0,2},{1,2},{2,3}}){
        Pair p{ids.first,ids.second,{}};
        for(int x=1;x<22;++x)for(int y=1;y<22;++y){
            Point2f u(x/22.f,y/22.f);
            auto world=truth[p.a].R*ray(truth[p.a],u,1.);
            if((truth[p.b].R.t()*world)[2]<=0)continue;
            auto q=pixel(truth[p.b],world);
            if(q.x>.02&&q.x<.98&&q.y>.02&&q.y<.98)p.points.emplace_back(u,q);
        }
        pairs.push_back(std::move(p));
    }
    auto r=sphere_assembly::attach(views,priority,pairs);
    assert(r.promoted==2&&priority==std::vector<int>({2,2,2,2,1,0}));
    assert(cv::norm(Mat(views[0].R-before[0].R))==0&&cv::norm(Mat(views[1].R-before[1].R))==0);
    assert(rotationDistance(views[2].R,truth[2].R)<.05&&rotationDistance(views[3].R,truth[3].R)<.05);
    assert(cv::norm(Mat(views[4].R-before[4].R))==0&&views[5].focal==0.);
    std::cout<<"Progressive chart: "<<r.promoted<<" attached, original core unchanged\n";
}
static void testFinalColourAndFrontier(){
    sphere_color::Graph g(3);
    for(int i=0;i<180;++i)g.add(0,1,Vec3f(2,60+(i%5),255),Vec3f(3,100+(i%5),255));
    auto corrected=g.finish();
    assert(corrected.links[0]==Vec3i(0,1,0)&&corrected.brightnessLinks[1]==1);
    assert(corrected.gain[2]==Vec3f(1,1,1));
    auto a=sphere_color::clippedCorrection(Vec3f(2,62,255),Vec3f(2,62,255).mul(corrected.gain[0]));
    auto b=sphere_color::clippedCorrection(Vec3f(3,102,255),Vec3f(3,102,255).mul(corrected.gain[1]));
    assert(std::abs(a[1]-b[1])<5&&a[2]==255&&b[2]==255&&a[0]<4&&b[0]<4);
    // Near-saturated red pixels must not switch green exposure at the
    // last 8-bit code value; the old exact 255 branch created false bands.
    auto near=sphere_color::clippedCorrection(Vec3f(2,62,254),Vec3f(2,62,254).mul(corrected.gain[0]));
    assert(std::abs(near[1]-a[1])<1.0f&&std::abs(near[2]-a[2])<1.5f);
    // Real feature matches outweigh spurious coincident rays from a
    // pose-only frame whose different depth looks falsely brighter.
    sphere_color::Graph match(2);
    for(int i=0;i<300;++i)match.add(0,1,Vec3f(2,120,255),Vec3f(2,75,255));
    for(int i=0;i<30;++i)match.add(0,1,Vec3f(2,65,255),Vec3f(2,100,255),true);
    auto matchResult=match.finish({}, {1,2});assert(matchResult.matchedEdges==1&&matchResult.gain[0][1]>matchResult.gain[1][1]);
    std::vector<sphere_color::LocalObservation> local;
    for(int y=0;y<6;++y)for(int x=0;x<6;++x)local.push_back({Point2f(.22f+.055f*x,.22f+.055f*y),.20f});
    auto residual=sphere_color::fitLocal(local);assert(!residual.gain.empty()&&residual.after<residual.before*.78f);
    assert(sphere_color::localSample(residual.gain,Point2f(.35f,.35f))>1.1f);
    assert(std::abs(sphere_color::localSample(residual.gain,Point2f(.95f,.95f))-1.f)<.005f);
    // Two initial anchors; 2 has two overlapping anchors, 3 can only be
    // recovered after 2; 4 has no eligible match and is still attempted.
    std::vector<int> state{2,2,1,1,1,1};
    auto score=[](int i,int j){return (i==2&&(j==0||j==1))||(i==3&&j==2)||(i==5&&(j==0||j==3))?.2:0.;};
    auto r=sphere_frontier::grow(state,score,[&](int i,const std::vector<int>& neighbors){
        if(i==2){assert(neighbors.size()==2);return true;}
        if(i==3){assert(neighbors.size()==1&&neighbors[0]==2);return true;}
        if(i==5)return std::find(neighbors.begin(),neighbors.end(),3)!=neighbors.end();
        assert(i==4&&neighbors.empty());return false;
    });
    assert(r.order[0]==2&&r.promoted==3&&r.checks[5]==2&&state[4]==1);
}
int main(){
    testFinalColourAndFrontier();
    testProgressiveAssembly();
    std::cout<<std::unitbuf;
    std::vector<View> actual,prior,baseline;
    const double nominal=.7046569,trueFocal=.84558828;
    for(int i=0;i<10;++i){
        View v{yawR(i*36.+1.25*sin(i*1.6)),trueFocal,.5,.5,Size(480,640)};actual.push_back(v);
        v.focal=nominal;v.R=yawR(i*36.+.4*cos(i));prior.push_back(v);
        // Independently solved camera islands (same wrong focal) with
        // contradictory neighbor offsets, like a failed full sphere stitch.
        v.R=yawR(i*36.+(i>=3&&i<=5?11.5:i>=6&&i<=7?-10.5:0));baseline.push_back(v);
    }
    std::vector<Pair> pairs;
    for(int a=0;a<10;++a){
        int b=(a+1)%10;if(a==2)continue; // open-water overlap: no features
        Pair e{std::min(a,b),std::max(a,b),{}};
        double center=(a+.5)*36.;
        for(int x=-4;x<=4;++x)for(int y=-4;y<=4;++y){
            double yaw=(center+x)*deg,pitch=y*3.5*deg;
            Vec3d r(sin(yaw)*cos(pitch),sin(pitch),cos(yaw)*cos(pitch));
            auto u=pixel(actual[e.a],r),v=pixel(actual[e.b],r);
            if(u.x<.01||v.x<.01||u.x>.99||v.x>.99||u.y<.01||v.y<.01||u.y>.99||v.y>.99)continue;
            // Small deterministic feature localization noise.
            v.x+=float(.00035*sin(3*x+7*y));v.y+=float(.0003*cos(5*x-2*y));
            e.points.emplace_back(u,v);
        }
        assert(e.points.size()>=24);pairs.push_back(std::move(e));
    }
    auto r=solve(prior,baseline,pairs);
    std::cout<<"Ring accepted "<<r.accepted<<", focal scale "<<r.scale<<", held-out angular error "<<r.before<<" -> "<<r.after<<", holdout "<<r.holdout<<"\n";
    assert(r.accepted&&r.holdout>80&&r.links==9);
    assert(std::abs(r.scale-trueFocal/nominal)<.07);
    assert(r.after<.65&&r.after<r.before*.5);
    for(int i=0;i<10;++i)assert(rotationDistance(actual[i].R,r.poses[i])<4.);
    // No-op on an already coherent, correctly calibrated sphere; no change
    // in the complete good stitching path or insufficiently linked ring.
    auto good=solve(actual,actual,pairs);assert(!good.accepted&&good.badLinks==0);
    // A good OpenCV solve may have a substantially different focal from EXIF.
    auto calibrated=solve(prior,actual,pairs);assert(!calibrated.accepted&&calibrated.badLinks==0);
    // Nine real joins may all be strong while an otherwise good sphere
    // still has a large tilt step at the only unmatched water boundary.
    auto drift=actual;std::vector<Horizon> horizons;
    const double mid=90.*deg;
    Vec3d axis(cos(mid),0,-sin(mid));
    for(int k=0;k<10;++k){
        int i=(3+k)%10;drift[i].R=expRotation(axis*((4.-k*8./9.)*deg))*actual[i].R;
    }
    for(int i:{1,2,3}){
        double center=yaw(actual[i].R);
        auto sample=[&](double a){a*=deg;return pixel(actual[i],Vec3d(sin(a),0,cos(a)));};
        horizons.push_back({i,sample(center-15.),sample(center+15.)});
    }
    auto closed=closeHorizon(drift,prior,pairs,horizons);
    std::cout<<"Water loop closure accepted "<<closed.accepted<<", horizon step "<<closed.stepBefore<<" -> "<<closed.stepAfter
             <<", real-track error "<<closed.meanBefore<<" -> "<<closed.meanAfter<<"\n";
    assert(closed.accepted&&closed.missingA==2&&closed.missingB==3);
    assert(closed.stepBefore>5.&&closed.stepAfter<1.25&&closed.meanAfter<.55);
    assert(!closeHorizon(drift,prior,pairs,{}).accepted); // architecture, no water
    assert(!closeHorizon(actual,prior,pairs,horizons).accepted); // already aligned
    auto incomplete=horizons;incomplete.pop_back();
    assert(!closeHorizon(drift,prior,pairs,incomplete).accepted); // no evidence at missing end
    pairs.pop_back();assert(!solve(prior,baseline,pairs).accepted);
    assert(!closeHorizon(drift,prior,pairs,horizons).accepted);
    testFullCapture();
}
