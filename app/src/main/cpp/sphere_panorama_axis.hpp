#pragma once
#include <array>
#include <vector>

namespace panorama_axis {
using Vec=std::array<double,3>;
struct View {Vec right,down,forward;};
inline double dot(const Vec& a,const Vec& b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
// Compare all solved sight lines against each camera's image axes. This is
// invariant to selection order and a common world rotation of the cameras.
inline bool inferVertical(const std::vector<View>& cameras) {
    double horizontal=0.,vertical=0.;
    for(const auto& a:cameras)for(const auto& b:cameras){
        const double x=dot(a.right,b.forward),y=dot(a.down,b.forward);
        horizontal+=x*x;vertical+=y*y;
    }
    // Near-diagonal sets use the default upright horizontal chart; imported
    // crops can have any aspect, so we never force a diagonal set to be tall.
    return vertical>horizontal*1.05;
}
}
