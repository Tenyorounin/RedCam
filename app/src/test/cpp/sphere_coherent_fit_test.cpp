#include "../../main/cpp/sphere_coherent_fit.hpp"
#include "../../main/cpp/sphere_photometric_graph.hpp"
#include <cassert>
#include <iostream>
using namespace cv;
int main(){
    // Close stand viewed from displaced camera: opposing shifts in the
    // two side overlaps, with one physically coherent scale.
    sphere_coherent::Fit known;known.aspect=.75f;known.a=.62f;known.b=-.025f;known.dx=-.025f;known.dy=.07f;
    std::vector<std::vector<sphere_region::Observation>> groups(2);
    for(int side=0;side<2;++side)for(int y=0;y<6;++y)for(int x=0;x<4;++x){
        Point2f p((side?.75f:.05f)+.05f*x,.37f+.07f*y),q=known.base(p);
        q.x+=.002f*std::sin(float(x+3*y));q.y+=.002f*std::cos(float(2*x+y));
        groups[side].push_back({q,p,q});
    }
    auto result=sphere_coherent::fit(groups,.75f);
    assert(result.accepted&&result.anchors==2&&result.held>=8);
    assert(std::abs(result.a-known.a)<.02f&&result.after<result.before*.1f);
    Point2f p;assert(result.inverse(result.base({.5f,.5f}),p)&&norm(p-Point2f(.5f,.5f))<.001f);
    auto one=groups;one.pop_back();assert(!sphere_coherent::fit(one,.75f).accepted);
    for(auto& g:groups)for(auto& o:g)o.at=o.actual+Point2f(.02f,.01f);
    assert(!sphere_coherent::fit(groups,.75f).accepted);
    // A false-positive subject detector must not erase verified static
    // geometry. Unvalidated regional models remain excluded as before.
    assert(sphere_coherent::primaryEligible(true,true,true));
    assert(!sphere_coherent::primaryEligible(true,false,true));
    assert(!sphere_coherent::primaryEligible(false,true,false));
    assert(sphere_coherent::primaryEligible(true,false,false));
    // Strong red illumination: the green channel is present but the
    // uncorrected relative red/green response differs by more than 2x.
    sphere_color::Graph graph(3);
    for(int i=0;i<60;++i){
        float a=float(i%10);
        Vec3f warm(20+a,96+a,190+a),cast(15+a,26+a,212+a),cast2=cast*.96f;
        graph.add(0,1,warm,cast,true);graph.add(1,2,cast,cast2,true);
    }
    auto col=graph.finish();
    assert(col.severeCastFrames>=2);assert(col.gain[1][1]*col.castGain[1][1]>1.55f&&col.gain[2][1]*col.castGain[2][1]>1.55f);
    auto neutral=sphere_color::castAdjustedGain(col.gain[1],Vec3f(150,150,150),col.castGain[1],col.castRef[1]);
    assert(norm(neutral-col.gain[1])<.001f);
    auto weak=sphere_color::castAdjustedGain(col.gain[1],Vec3f(20,40,200),col.castGain[1],col.castRef[1]);
    assert(weak[1]>col.gain[1][1]);
    sphere_color::Graph normal(2);for(int i=0;i<40;++i)normal.add(0,1,Vec3f(100,120,130),Vec3f(115,138,149),true);
    assert(normal.finish().severeCastFrames==0);
    std::cout<<"Coherent foreground and severe cast tests passed\n";
}
