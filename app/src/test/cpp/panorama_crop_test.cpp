#include "../../main/cpp/sphere_panorama_crop.hpp"
#include <cassert>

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
}
