#include "../../app/src/main/cpp/udis_geometry.hpp"
extern "C" int warp_features(const float* in,const float* h,float* out){
    try{udis::warpFeatures(in,h,out);return 0;}catch(...){return -1;}
}
extern "C" int tps_map(const float* h,const float* m,const float* xy,int count,float* out){
    try{auto p=udis::meshes(h,m);udis::TPS t(p.first,p.second);
        for(int i=0;i<count;i++){auto q=t.map({xy[2*i],xy[2*i+1]});out[2*i]=q.x;out[2*i+1]=q.y;}
        return 0;
    }catch(...){return -1;}
}
