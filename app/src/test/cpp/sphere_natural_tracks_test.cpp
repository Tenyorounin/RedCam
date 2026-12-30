// Host integration test for the exact OpenCV code compiled into UltraTone.
// Synthetic texture is deterministic and has a known displacement.
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/calib3d.hpp>
#include <opencv2/video/tracking.hpp>
#include <algorithm>
#include <cmath>
#include <functional>
#include <iostream>
#include <cassert>
#include "../../main/cpp/sphere_match_recovery.hpp"
#include "../../main/cpp/sphere_natural_tracks.hpp"
using namespace cv;
int main(){
    Mat image(480,360,CV_8U,Scalar(115));RNG rng(20261231);
    // Irregular rock-like shapes, branched edges, isolated ridges, and patches
    // of foliage-like texture; no identical repeated checkerboard tiles.
    for(int k=0;k<95;++k){
        Point c(rng.uniform(10,350),rng.uniform(10,470));
        int r=rng.uniform(5,19),tone=rng.uniform(35,210);
        std::vector<Point> poly;
        for(int j=0;j<7;++j){double t=2*CV_PI*j/7;int d=rng.uniform(r/2,r+1);poly.emplace_back(c.x+cvRound(d*cos(t)),c.y+cvRound(d*sin(t)));}
        fillConvexPoly(image,poly,Scalar(tone),LINE_AA);
        line(image,c,Point(c.x+rng.uniform(-22,23),c.y+rng.uniform(-20,21)),Scalar(rng.uniform(35,220)),2,LINE_AA);
    }
    Mat blurred;GaussianBlur(image,blurred,Size(),.65);image=blurred;
    Mat moved;Matx23d M(1,0,19,0,1,-11);
    warpAffine(image,moved,Mat(M),image.size(),INTER_LINEAR,BORDER_CONSTANT,Scalar(115));
    moved.convertTo(moved,CV_8U,.79,22); // strong exposure change
    match_recovery::Frame a,b;
    a.gray=image;b.gray=moved;a.original=b.original=image.size();
    a.R=b.R=Matx33d::eye();
    a.K=b.K=Matx33d(400,0,180,0,400,240,0,0,1);
    auto matches=match_recovery::naturalTracks(a,b);
    int good=0;
    for(auto m:matches)if(norm(m.q-m.p-Point2f(19,-11))<2.5)++good;
    std::cout<<"Natural-gradient tracks: "<<matches.size()<<", geometrically correct: "<<good<<"\n";
    assert(matches.size()>=12);
    assert(good>=.85*matches.size());
    // Featureless sky must not be converted into invented correspondences.
    a.gray=Mat(image.size(),CV_8U,Scalar(165));b.gray=Mat(image.size(),CV_8U,Scalar(125));
    assert(match_recovery::naturalTracks(a,b).empty());
}
