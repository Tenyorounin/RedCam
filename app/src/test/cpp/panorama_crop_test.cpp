#include "../../main/cpp/sphere_panorama_crop.hpp"
#include "../../main/cpp/sphere_panorama_axis.hpp"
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
}
