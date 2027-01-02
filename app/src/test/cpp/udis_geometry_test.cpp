#include "../../main/cpp/udis_geometry.hpp"
#include <cassert>
#include <iostream>
int main(){
    float h[8]={20,-13,20,-13,20,-13,20,-13};float m[338]={};
    auto H=udis::homography(h);auto p=udis::project(H,{100,200});
    assert(std::abs(p.x-120)<1e-8&&std::abs(p.y-187)<1e-8);
    auto ms=udis::meshes(h,m);udis::TPS t(ms.first,ms.second);
    auto q=t.map({0,0});assert(std::abs(q.x-20./256)<1e-7&&std::abs(q.y+13./256)<1e-7);
    float f[]={1,2,3,4};assert(udis::sample(f,2,2,.5,.5)==2.5f);
    assert(udis::sample(f,2,2,1,.5)==0.f);
    std::cout<<"UDIS++ DLT, inverse mesh, TPS and boundary sampling passed\n";
}
