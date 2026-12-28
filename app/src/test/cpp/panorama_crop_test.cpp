#include "../../main/cpp/sphere_panorama_crop.hpp"
#include "../../main/cpp/sphere_panorama_axis.hpp"
#include "../../main/cpp/sphere_panorama_level.hpp"
#include <cassert>
#include <cmath>
#include <algorithm>

int main(){
    auto wrap=panorama_crop::find(20,10,5,{18,1},[](int x,int y){
        return (x>=16||x<=4)&&y>=3&&y<=7;
    });
    assert(wrap.x==16&&wrap.width==9&&wrap.height==5);
    auto bounded=panorama_crop::find(20,10,5,{3,13},[](int x,int y){
        return x>=2&&x<=17&&y>=2&&y<=8;
    },false);
    assert(bounded.x==2&&bounded.y==2&&bounded.width==16&&bounded.height==7);
    auto gap=panorama_crop::find(20,10,5,{3,13},[](int x,int y){
        return x!=8&&y>=2&&y<=8;
    },false);
    assert(gap.area()==0); // no seam wrap when checking an already cropped partial sweep
    auto all=panorama_crop::find(20,10,5,{0,19},[](int,int){return true;});
    assert(all.x==0&&all.width==20&&all.height==10);

    // The imported crop can be tall, square, or off the working horizon.
    auto tall=panorama_crop::find(20,20,10,{9,10},[](int x,int y){
        return x>=7&&x<=12&&y>=1&&y<=16;
    },false,{3,15},false);
    assert(tall.x==7&&tall.y==1&&tall.width==6&&tall.height==16);
    auto grid=panorama_crop::find(20,20,10,{4,15},[](int x,int y){
        return x>=2&&x<=17&&y>=1&&y<=8;
    },false,{3,7},false);
    assert(grid.x==2&&grid.y==1&&grid.width==16&&grid.height==8);
    auto disconnected=panorama_crop::find(20,20,10,{4,15},[](int x,int y){
        return x!=10&&y>=1&&y<=8;
    },false,{3,7},false);
    assert(disconnected.area()==0);

    // No picker order, timestamps or pose labels are needed for axis selection.
    using panorama_axis::View;
    std::vector<View> vertical,horizontal;
    for(double a:{-.7,-.35,0.,.35,.7}){
        const auto c=std::cos(a),s=std::sin(a);
        vertical.push_back({{1.,0.,0.},{0.,c,-s},{0.,s,c}});
        horizontal.push_back({{c,0.,-s},{0.,1.,0.},{s,0.,c}});
    }
    assert(panorama_axis::inferVertical(vertical));
    assert(!panorama_axis::inferVertical(horizontal));
    std::reverse(vertical.begin(),vertical.end());
    std::rotate(horizontal.begin(),horizontal.begin()+2,horizontal.end());
    assert(panorama_axis::inferVertical(vertical));
    assert(!panorama_axis::inferVertical(horizontal));
    assert(panorama_axis::inferVertical({vertical[0],vertical[4]}));
    assert(!panorama_axis::inferVertical({horizontal[1],horizontal[3]}));
    // Gravity determines the horizon even when the whole sweep is tilted.
    using namespace panorama_level;
    const Vec gravity=unit({.15,.97,-.18});
    auto estimate=consensus({gravity,unit({.16,.97,-.17}),unit({.14,.97,-.19}),{1,0,0}});
    assert(estimate.support==3&&panorama_level::dot(estimate.gravity,gravity)>.9999);
    assert(consensus({{1,0,0},{0,1,0},{0,0,1}}).support==0);
    assert(consensus({{0,1,0},{0,0,0}}).support==0);
    const auto horizontalDown=chartDown({0,1,0},estimate.gravity,false);
    assert(panorama_level::dot(horizontalDown,gravity)>.9999);
    const auto verticalDown=chartDown({1,.12,0},estimate.gravity,true);
    assert(valid(verticalDown)&&std::abs(panorama_level::dot(verticalDown,estimate.gravity))<1e-10);
    // The vertical chart equator contains gravity; after the exact 90-degree
    // output rotation its two horizon crossings are horizontal rows.
    assert(std::abs(panorama_level::dot(verticalDown,estimate.gravity))<1e-10);

    // Lines from two independent images establish world vertical despite roll.
    const Vec tilted=unit({.10,.99,.04});
    const auto normal=[&](Vec along){return unit(cross(along,tilted));};
    const std::vector<Line> structural={
        {normal({1,0,0}),0,.4},{normal({.7,0,.7}),0,.4},
        {normal({0,0,1}),1,.4},{normal({-.7,0,.7}),1,.4},
        {{1,0,0},0,.11}};
    const auto visual=verticalLines(structural,{0,1,0});
    assert(visual.support>=4&&panorama_level::dot(visual.gravity,tilted)>.99999);
    assert(verticalLines({structural[0],structural[1]},{0,1,0}).support==0);
    assert(verticalLines({structural[0],structural[0],structural[0],structural[0]},{0,1,0}).support==0);
    const auto distant=horizonLines({{tilted,0,.45},{tilted,1,.40}},{0,1,0});
    assert(distant.support==2&&panorama_level::dot(distant.gravity,tilted)>.99999);
    assert(horizonLines({{tilted,0,.45},{tilted,0,.40}},{0,1,0}).support==0);

    // Imported photos pitched up by 27 degrees, even though the camera
    // moves sideways. The optical centres form a small circle. Its plane
    // is NOT a safe horizon reference, especially for a short sweep.
    auto pAxes=[](double yaw,double pitch,double roll){
        using namespace panorama_level;
        const Vec right{std::cos(yaw),0,-std::sin(yaw)};
        const Vec forward{std::sin(yaw)*std::cos(pitch),-std::sin(pitch),std::cos(yaw)*std::cos(pitch)};
        const auto down=cross(forward,right);
        return PoseAxes{add(scale(right,std::cos(roll)),scale(down,std::sin(roll))),
                        add(scale(down,std::cos(roll)),scale(right,-std::sin(roll))),forward};
    };
    auto rough=[](const std::vector<PoseAxes>& poses){
        Vec d{0,0,0};for(auto p:poses)d=add(d,p.down);return unit(d);
    };
    for(int count:{2,3,5}){
        std::vector<PoseAxes> views;
        for(int i=0;i<count;++i)views.push_back(pAxes(-.6+1.2*i/(count-1),.47,0));
        const auto approx=rough(views);
        assert(panorama_level::dot(approx,{0,1,0})<.96);
        const auto solved=sweepGravity(views,approx);
        assert(solved.support>=2&&panorama_level::dot(solved.gravity,{0,1,0})>.99999);
        std::reverse(views.begin(),views.end());
        assert(panorama_level::dot(sweepGravity(views,rough(views)).gravity,{0,1,0})>.99999);
    }
    // The image-right planes still recover vertical when pitch changes,
    // and the yaw-rotation axes recover it with constant nonzero roll.
    std::vector<PoseAxes> changing,rolled;
    for(int i=0;i<5;++i){
        changing.push_back(pAxes(-.7+.35*i,.20+.12*i,0));
        rolled.push_back(pAxes(-.7+.35*i,.44,.13));
    }
    assert(panorama_level::dot(sweepGravity(changing,rough(changing)).gravity,{0,1,0})>.99999);
    assert(panorama_level::dot(sweepGravity(rolled,rough(rolled)).gravity,{0,1,0})>.99999);
    // Near-identical views cannot determine a motion axis.
    assert(sweepGravity({pAxes(0,.4,0),pAxes(.01,.4,0)},{0,1,0}).support==0);

    // Multiple small skyline edges at separated headings reveal gravity
    // despite a badly pitched nominal camera-up direction. Add long
    // misleading diagonals from ONE frame and short noisy observations.
    const Vec trueDown=unit({.12,.87,-.48});
    Vec roughDown={0,1,0};
    std::vector<Line> skyline;
    for(int f=0;f<3;++f)for(int k=0;k<5;++k){
        double heading=-1.05+f*.95+k*.035;
        Vec ray{std::sin(heading),.15+.02*k,std::cos(heading)};
        skyline.push_back({unit(cross(ray,trueDown)),f,.04+.007*k});
    }
    for(int k=0;k<14;++k)skyline.push_back({unit({1.,.23+.02*k,.35+.01*k}),0,.14});
    const auto strong=sceneVerticals(skyline,roughDown);
    assert(strong.level.support>=10&&strong.frames>=2);
    assert(panorama_level::dot(strong.level.gravity,trueDown)>.9999);
    std::reverse(skyline.begin(),skyline.end());
    assert(panorama_level::dot(sceneVerticals(skyline,roughDown).level.gravity,trueDown)>.9999);
    assert(sceneVerticals({{normal({1,0,0}),0,.3},{normal({1,0,0}),0,.3},
        {normal({1,0,0}),1,.3},{normal({1,0,0}),1,.3}},roughDown).level.support==0);

}
