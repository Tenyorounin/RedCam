#pragma once
#include <algorithm>
#include <cmath>
namespace sphere_repair_math {
constexpr double pi=3.14159265358979323846;
struct Vec {double x,y,z;};
inline double dot(Vec a,Vec b){return a.x*b.x+a.y*b.y+a.z*b.z;}
inline Vec ray(double x,double y,int w,int h){
    const double u=(x+.5)*2*pi/w-pi,v=(y+.5)*pi/h;
    return {std::sin(u)*std::sin(v),-std::cos(v),std::cos(u)*std::sin(v)};
}
struct Pixel {double x,y;};
inline Pixel pixel(Vec v,int w,int h){
    const double length=std::sqrt(dot(v,v));
    const double u=std::atan2(v.x,v.z),p=std::asin(std::clamp(v.y/length,-1.,1.));
    double x=(u/(2*pi)+.5)*w-.5;
    if(x<-.5)x+=w;
    if(x>=w-.5)x-=w;
    return {x,std::clamp((p/pi+.5)*h-.5,0.,double(h-1))};
}
inline bool validCanvas(int w,int h,int x,int y,int cw,int ch){
    return w>=512&&h>=256&&w==2*h&&w<=16000&&
        static_cast<long long>(w)*h<=100000000LL&&x>=0&&y>=0&&cw>0&&ch>0&&
        cw<=w&&ch<=h&&x<=w-cw&&y<=h-ch;
}
inline bool reliable(int inliers,int homographyInliers,double hullFraction,
                     double spanX,double spanY,double medianRadians){
    return inliers>=18&&inliers>=.65*homographyInliers&&hullFraction>=.008&&
        spanX>=.08&&spanY>=.08&&medianRadians<=.007;
}
inline bool ambiguous(double first,double second,double dotForward){
    return first>0&&second>=first*.85&&dotForward<std::cos(25*pi/180.);
}
inline float feather(double angle,double radius){
    return float(std::clamp((radius-angle)/(radius*.18),0.,1.));
}
}
