#include "../../main/cpp/sphere_repair_math.hpp"
#include <cassert>
int main(){
    using namespace sphere_repair_math;
    const int w=8704,h=4352;
    assert(validCanvas(w,h,0,0,w,h));
    assert(validCanvas(w,h,100,200,w-300,h-400));
    assert(!validCanvas(w,h,100,0,w,h));
    assert(!validCanvas(w,h,0,0,w+1,h));
    assert(!validCanvas(12000,5000,0,0,12000,5000));
    assert(!validCanvas(16000,8000,0,0,16000,8000));
    for(int y: {1,200,2176,4000,4350})for(int x: {1,200,4352,8000,8702}){
        auto p=pixel(ray(x,y,w,h),w,h);
        assert(std::abs(p.x-x)<1e-7&&std::abs(p.y-y)<1e-7);
    }
    auto a=ray(0,h/2,w,h),b=ray(w-1,h/2,w,h);
    assert(dot(a,b)>.99999); // seam neighbours remain adjacent
    assert(reliable(30,40,.02,.2,.2,.004));
    assert(!reliable(18,40,.02,.2,.2,.004));
    assert(!reliable(30,40,.0001,.2,.2,.004));
    assert(!reliable(30,40,.02,.2,.02,.004));
    assert(!reliable(30,40,.02,.2,.2,.015));
    assert(ambiguous(100,95,0));
    assert(!ambiguous(100,95,.99));
    assert(!ambiguous(100,60,0));
    assert(feather(0,.3)==1.f&&feather(.3,.3)==0.f);
}
