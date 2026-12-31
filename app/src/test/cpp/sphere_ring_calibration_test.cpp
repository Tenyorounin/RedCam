#include <cassert>
#include <iostream>
#include "../../main/cpp/sphere_ring_calibration.hpp"
using namespace cv;
using namespace sphere_ring;
static Matx33d yawR(double y){double a=y*deg;return Matx33d(cos(a),0,sin(a),0,1,0,-sin(a),0,cos(a));}
static Point2f pixel(const View& v,Vec3d world){
    auto q=v.R.t()*world;double f=v.focal*std::max(v.size.width,v.size.height);
    return Point2f(float((q[0]/q[2]*f+v.cx*v.size.width)/(v.size.width-1)),
                   float((q[1]/q[2]*f+v.cy*v.size.height)/(v.size.height-1)));
}
int main(){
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
}
