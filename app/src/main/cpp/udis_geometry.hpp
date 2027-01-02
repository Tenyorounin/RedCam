// UDIS++ geometric operators, ported from Warp/Codes/utils/torch_DLT.py,
// torch_homo_transform.py and torch_tps_transform.py (Apache-2.0).
// Original: Nie et al., ICCV 2023, github.com/nie-lang/UDIS2.
// Modified for local CPU execution; coordinates follow upstream convention.
#pragma once
#include <array>
#include <vector>
#include <cmath>
#include <algorithm>
#include <stdexcept>
#include <limits>
namespace udis {
struct Point {double x,y;};
using Matrix=std::array<double,9>;
inline std::vector<double> solve(std::vector<double> a,std::vector<double> b,int n,int k) {
    for(int i=0;i<n;i++){
        int pivot=i;for(int j=i+1;j<n;j++)if(std::abs(a[j*n+i])>std::abs(a[pivot*n+i]))pivot=j;
        if(!std::isfinite(a[pivot*n+i])||std::abs(a[pivot*n+i])<1e-12)throw std::runtime_error("Singular UDIS++ geometry");
        for(int j=i;j<n;j++)std::swap(a[i*n+j],a[pivot*n+j]);
        for(int j=0;j<k;j++)std::swap(b[i*k+j],b[pivot*k+j]);
        for(int j=i+1;j<n;j++){
            double r=a[j*n+i]/a[i*n+i];
            for(int t=i+1;t<n;t++)a[j*n+t]-=r*a[i*n+t];
            for(int t=0;t<k;t++)b[j*k+t]-=r*b[i*k+t];
        }
    }
    for(int i=n-1;i>=0;i--)for(int t=0;t<k;t++){
        for(int j=i+1;j<n;j++)b[i*k+t]-=a[i*n+j]*b[j*k+t];
        b[i*k+t]/=a[i*n+i];
    }
    return b;
}
inline Matrix homography(const float* offset,double side=512) {
    std::vector<double> a(64),b(8);
    for(int i=0;i<4;i++){
        double x=(i%2)*side,y=(i/2)*side,u=x+offset[2*i]*side/512,v=y+offset[2*i+1]*side/512;
        double* r=&a[(2*i)*8];r[0]=x;r[1]=y;r[2]=1;r[6]=-x*u;r[7]=-y*u;
        r+=8;r[3]=x;r[4]=y;r[5]=1;r[6]=-x*v;r[7]=-y*v;b[2*i]=u;b[2*i+1]=v;
    }
    auto h=solve(a,b,8,1);Matrix m{};std::copy(h.begin(),h.end(),m.begin());m[8]=1;return m;
}
inline Point project(const Matrix& h,Point p){
    double z=h[6]*p.x+h[7]*p.y+h[8];if(std::abs(z)<1e-7)z+=1e-6;
    return {(h[0]*p.x+h[1]*p.y+h[2])/z,(h[3]*p.x+h[4]*p.y+h[5])/z};
}
inline Matrix inverse(const Matrix& h){
    auto a=std::vector<double>(h.begin(),h.end());auto v=solve(a,{1,0,0,0,1,0,0,0,1},3,3);
    Matrix out{};std::copy(v.begin(),v.end(),out.begin());return out;
}
// Upstream clamps both neighbours BEFORE computing interpolation weights.
// They cancel at/after the last pixel and outside the image, unlike border padding.
inline float sample(const float* p,int w,int h,double x,double y){
    if(!std::isfinite(x)||!std::isfinite(y)||x<0||y<0||x>=w-1||y>=h-1)return 0;
    int x0=int(x),y0=int(y);float fx=float(x-x0),fy=float(y-y0);
    return (1-fx)*(1-fy)*p[y0*w+x0]+(1-fx)*fy*p[(y0+1)*w+x0]+fx*(1-fy)*p[y0*w+x0+1]+fx*fy*p[(y0+1)*w+x0+1];
}
inline void warpFeatures(const float* feature,const float* offset,float* out,int channels=512,int side=64){
    auto h=homography(offset,side);
    for(int y=0;y<side;y++)for(int x=0;x<side;x++){
        auto q=project(h,{double(x)*side/(side-1),double(y)*side/(side-1)});
        for(int c=0;c<channels;c++)out[c*side*side+y*side+x]=sample(feature+c*side*side,side,side,q.x,q.y);
    }
}
inline double radial(double x,double y){double d=x*x+y*y;return d*std::log(d+1e-6);}
struct TPS {
    std::vector<Point> src;std::vector<double> coeff;
    TPS(const std::vector<Point>& source,const std::vector<Point>& target):src(source) {
        const int n=int(src.size()),m=n+3;
        if(n<3||target.size()!=src.size())throw std::runtime_error("Invalid UDIS++ mesh");
        std::vector<double> a(m*m),b(m*2);
        for(int i=0;i<n;i++){
            a[i*m+n]=a[n*m+i]=1;a[i*m+n+1]=a[(n+1)*m+i]=src[i].x;a[i*m+n+2]=a[(n+2)*m+i]=src[i].y;
            for(int j=0;j<n;j++)a[i*m+j]=radial(src[i].x-src[j].x,src[i].y-src[j].y);
            b[i*2]=target[i].x;b[i*2+1]=target[i].y;
        }
        coeff=solve(a,b,m,2);
    }
    Point map(Point p)const{
        int n=int(src.size());
        Point q{coeff[2*n]+coeff[2*n+2]*p.x+coeff[2*n+4]*p.y,coeff[2*n+1]+coeff[2*n+3]*p.x+coeff[2*n+5]*p.y};
        for(int i=0;i<n;i++){double r=radial(p.x-src[i].x,p.y-src[i].y);q.x+=coeff[i*2]*r;q.y+=coeff[i*2+1]*r;}
        return q;
    }
};
inline std::pair<std::vector<Point>,std::vector<Point>> meshes(const float* offset,const float* motion){
    auto h=inverse(homography(offset));std::vector<Point> rigid,mesh;
    for(int y=0;y<=12;y++)for(int x=0;x<=12;x++){
        int i=y*13+x;Point p{x*512./12,y*512./12};auto q=project(h,p);
        rigid.push_back({p.x/256-1,p.y/256-1});
        mesh.push_back({(q.x+motion[2*i])/256-1,(q.y+motion[2*i+1])/256-1});
    }
    return {mesh,rigid};
}
} // namespace udis
