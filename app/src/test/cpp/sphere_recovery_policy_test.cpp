#include "../../main/cpp/sphere_recovery_policy.hpp"
#include "../../main/cpp/sphere_progressive_policy.hpp"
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
    using sphere_progressive_policy::Candidate;
    using sphere_progressive_policy::better;
    // Multiple established neighbors are stronger than a lone overlap.
    assert(better(Candidate{9,3,.5,1},Candidate{1,1,.8,8}));
    assert(better(Candidate{3,2,.8,0},Candidate{4,2,.5,10}));
    assert(!better(Candidate{4,2,.5,10},Candidate{3,2,.8,0}));
    assert(better(Candidate{3,2,.5,2},Candidate{4,2,.5,1}));
    using sphere_progressive_policy::distinctive;
    assert(distinctive(.9,.71,.85,1.,.7));
    assert(!distinctive(.9,.88,.85,1.,.7)); // repeated texture, ambiguous
    assert(!distinctive(.9,.71,.85,4.,.7)); // not reverse consistent
    assert(!distinctive(.9,.71,.85,1.,.2)); // unrelated intensity content
    assert(!distinctive(.9,.71,.4,1.,.7)); // poor reverse match
    assert(sphere_progressive_policy::consistent(1.,.7,20));
    assert(!sphere_progressive_policy::consistent(3.,.7,20));
    assert(!sphere_progressive_policy::consistent(1.,.7,8));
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
