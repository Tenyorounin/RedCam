#pragma once
#include <algorithm>
#include <cstddef>
namespace sphere_recovery_policy {
// Zero is genuine missing coverage. Priority bands disallow a pose-only
// estimate from overwriting any pixel supplied by a verified component.
inline int rank(int priority,float score){
    if(priority!=1&&priority!=2)return 0;
    return (priority==2?128:1)+int(std::clamp(score,0.f,.5f)*250.f);
}
// Continuous feather weights across real overlaps. Verified geometry is
// preferred but a pose-derived source must transition smoothly at its edge.
inline float featherWeight(float score,int priority,bool sky){
    if(priority!=1&&priority!=2)return 0.f;
    float t=std::clamp(score/(sky?.23f:.13f),0.f,1.f);
    return t*t*(3.f-2.f*t)*(priority==2?1.f:.75f);
}
inline bool admitHole(int x,int y,int w,int h,int area,int chartW,int chartH,int already){
    if(w<=0||h<=0||area<=0||chartW<=0||chartH<=0)return false;
    const double pixels=double(chartW)*chartH;
    return x>0&&y>0&&x+w<chartW&&y+h<chartH&&
        w<=chartW*.065&&h<=chartW*.065&&area<=pixels*.003&&already+area<=pixels*.006;
}
}
