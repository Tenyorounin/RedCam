#include "../../main/cpp/sphere_joint_foreground.hpp"
#include <cassert>
#include <iostream>
using namespace sphere_joint_fg;
int main(){
    // Low confidence cannot change the existing pipeline.
    Plan none;Point2f uv;assert(none.preferred(Vec3f(0,0,1))==-1);
    assert(!none.sample(3,Vec3f(0,0,1),uv));assert(!none.duplicate(3,Vec3f(0,0,1)));
    // Measured supports cannot be replaced by a pixel from outside a photo.
    Size size(80,50);Mat a(size,CV_8UC3,Scalar(24,90,150)),b(size,CV_8UC3,Scalar(25,92,152));
    Mat va=Mat::zeros(size,CV_8U),vb=va.clone();va(Rect(0,0,48,50)).setTo(255);vb(Rect(25,0,55,50)).setTo(255);
    auto owner=seam(a,va,b,vb);
    for(int y=0;y<size.height;++y)for(int x=0;x<size.width;++x){
        assert(!owner.at<uchar>(y,x)||va.at<uchar>(y,x));
        assert(!va.at<uchar>(y,x)||vb.at<uchar>(y,x)||owner.at<uchar>(y,x));
    }
    // A local photometric estimate uses the registered overlap, not clipped
    // values or the whole frame. A textureless overlap does not vote.
    Layer l;Mat both(size,CV_8U,Scalar(255));
    auto unchanged=residualColour(l,a,b,both);assert(norm(unchanged,a,NORM_INF)==0.);
    // A projective camera support never includes points behind its image plane.
    Mat image(100,100,CV_8UC3,Scalar(100,100,100)),depth(30,30,CV_32F,Scalar(.6f));
    Input in{4,&image,&depth,Matx33d::eye()};
    auto w=warp(in,Matx33d(-99,0,0,0,-99,0,0,0,-1),Size(100,100));assert(countNonZero(w.valid)==0);
    // A geometrically unrelated set of tracks must not create a bridge.
    std::vector<Pair> side,upper;
    for(int j=0;j<12;++j)for(int i=0;i<4;++i){Point2d p(.1+i*.2,.42+j*.035);side.push_back({p,p,1.});}
    for(int j=0;j<10;++j)upper.push_back({{.1+j*.08,.1},{.1+j*.08,.9},1.});
    auto rejected=lower(side,upper,Matx33d::eye(),.75);assert(!rejected.accepted);
    std::cout<<"Joint foreground geometry, source support and colour guard passed\n";
}
