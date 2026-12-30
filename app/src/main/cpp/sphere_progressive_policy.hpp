#pragma once
#include <algorithm>
#include <cmath>
#include <vector>
namespace sphere_progressive_policy {
// Rank unknown frames by the number and area of their untested overlaps
// with the established visual component, not by capture order.
struct Candidate { int id=-1,neighbors=0; double area=0,degree=0; };
inline bool better(const Candidate& a,const Candidate& b){
    if(a.neighbors!=b.neighbors)return a.neighbors>b.neighbors;
    if(std::abs(a.area-b.area)>1e-8)return a.area>b.area;
    if(std::abs(a.degree-b.degree)>1e-8)return a.degree>b.degree;
    return a.id<b.id;
}
inline bool distinctive(double peak,double rival,double reverse,
                       double reverseDistance,double grayCorrelation){
    return std::isfinite(peak)&&std::isfinite(rival)&&std::isfinite(reverse)&&
        std::isfinite(reverseDistance)&&std::isfinite(grayCorrelation)&&
        peak>=.68&&peak-rival>=.045&&reverse>=.65&&reverseDistance<=2.0&&grayCorrelation>=.52;
}
inline bool consistent(double differenceDegrees,double residualDegrees,int inliers){
    return std::isfinite(differenceDegrees)&&std::isfinite(residualDegrees)&&
        differenceDegrees<=2.5&&residualDegrees<=1.1&&inliers>=12;
}
}
