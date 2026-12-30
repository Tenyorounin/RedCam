#include "../../main/cpp/sphere_recovery_policy.hpp"
#include <cassert>
int main(){
    using namespace sphere_recovery_policy;
    assert(rank(1,.5f)<rank(2,0.f));
    assert(rank(2,.5f)<256);
    assert(rank(0,.5f)==0);
    assert(rank(1,0.f)>0);
    assert(rank(2,.4f)>rank(2,.1f));
    assert(featherWeight(0.f,1,true)==0.f);
    assert(featherWeight(-.4f,2,true)==0.f);
    assert(featherWeight(.5f,0,true)==0.f);
    assert(featherWeight(.5f,2,true)==1.f);
    assert(featherWeight(.5f,1,true)==.75f);
    assert(featherWeight(.04f,1,true)<featherWeight(.10f,1,true));
    assert(featherWeight(.10f,1,true)<featherWeight(.10f,1,false));
    assert(featherWeight(.03f,2,true)<featherWeight(.2f,1,true)); // soft pose transition
    const int w=1088,h=544;
    assert(admitHole(100,100,10,10,100,w,h,0));
    assert(!admitHole(0,100,10,10,100,w,h,0));
    assert(!admitHole(100,0,10,10,100,w,h,0));
    assert(!admitHole(w-10,100,10,10,100,w,h,0));
    assert(!admitHole(100,100,100,10,100,w,h,0)); // long thin missing region
    assert(!admitHole(100,100,60,60,3600,w,h,0)); // too much missing content
    assert(!admitHole(100,100,10,10,100,w,h,3500)); // total AI cap
    // A separate small gap remains eligible regardless of a large gap
    // elsewhere, as long as there is surrounding real photographic context.
    assert(admitHole(300,200,5,10,50,w,h,0));
}
