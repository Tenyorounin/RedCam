#include <cassert>
#include <iostream>
#include "../../main/cpp/sphere_scene_constraints.hpp"
#include "../../main/cpp/sphere_registration_views.hpp"
#include "../../main/cpp/sphere_regional_fit.hpp"
using namespace cv;
using namespace sphere_scene;
int main(){
    std::cout<<std::unitbuf;
    // Two different depths disagree with one global transform. A local
    // solution must improve independent held-out tracks and not extrapolate.
    std::vector<sphere_region::Observation> regional;
    for(int y=0;y<5;++y)for(int x=0;x<5;++x){
        Point2f q(.18f+.032f*x,.22f+.034f*y);
        regional.push_back({q,Point2f(1.12f*q.x+.048f,1.12f*q.y-.045f),q});
    }
    auto patch=sphere_region::fit(regional);
    assert(patch.valid()&&patch.good>=5&&patch.after<.003f);
    Point2f correctedPoint;assert(patch.map(Point2f(.24f,.28f),correctedPoint));
    assert(norm(correctedPoint-Point2f(1.12f*.24f+.048f,1.12f*.28f-.045f))<.004f);
    assert(!patch.map(Point2f(.75f,.75f),correctedPoint));
    // Regression from the 329 diagnostic: original accepted target 2/3
    // correspondences in the solved source chart. Pose-only frame 2 had a
    // 21% horizontal residual; the old 14% mesh guard rejected all of them.
    const std::vector<sphere_region::Observation> museum{
        {{0.44134913f,0.77184551f},{0.65674078f,0.77286029f},{0.44134913f,0.77184551f}},
        {{0.44134913f,0.77184551f},{0.65674078f,0.77286029f},{0.44134913f,0.77184551f}},
        {{0.44635299f,0.81694295f},{0.65999019f,0.81682533f},{0.44635299f,0.81694295f}},
        {{0.44635299f,0.81694295f},{0.65999019f,0.81682533f},{0.44635299f,0.81694295f}},
        {{0.44876220f,0.82233963f},{0.66157794f,0.82237500f},{0.44876220f,0.82233963f}},
        {{0.45180045f,0.80794407f},{0.66584224f,0.80726224f},{0.45180045f,0.80794407f}},
        {{0.46405768f,0.80601140f},{0.67633945f,0.80603361f},{0.46405768f,0.80601140f}},
        {{0.46933635f,0.80763868f},{0.68185860f,0.80687892f},{0.46933635f,0.80763868f}},
        {{0.49730046f,0.77187655f},{0.70660359f,0.77064931f},{0.49730046f,0.77187655f}},
        {{0.50243121f,0.76544258f},{0.71133822f,0.76479834f},{0.50243121f,0.76544258f}},
        {{0.57309016f,0.69456101f},{0.77447492f,0.69122976f},{0.57309016f,0.69456101f}},
        {{0.57201876f,0.69933244f},{0.77471316f,0.69643700f},{0.57201876f,0.69933244f}},
        {{0.74563660f,0.46861497f},{0.93360835f,0.45244780f},{0.74563660f,0.46861497f}},
    };
    auto recovered=sphere_region::fit(museum);
    assert(recovered.valid()&&recovered.held==7&&recovered.good>=6);
    assert(recovered.before>.19f&&recovered.after<.009f);
    assert(!recovered.map(Point2f(.2f,.2f),correctedPoint));
    // Random/contradictory control points must not promote a region.
    auto bad=regional;for(size_t j=0;j<bad.size();++j)bad[j].actual+=Point2f(.10f*sin(j*3.7),.12f*cos(j*6.2));
    assert(!sphere_region::fit(bad).valid());
    // A red-lit room can have almost no recoverable red or blue detail.
    // Matching still has a real shared green-channel structure.
    std::vector<Mat> ca{Mat(160,200,CV_8U,Scalar(2)),Mat(160,200,CV_8U,Scalar(45)),Mat(160,200,CV_8U,Scalar(255))};
    std::vector<Mat> cb{Mat(160,200,CV_8U,Scalar(3)),Mat(160,200,CV_8U,Scalar(80)),Mat(160,200,CV_8U,Scalar(255))};
    rectangle(ca[1],Rect(30,30,130,90),Scalar(130),3);rectangle(cb[1],Rect(30,30,130,90),Scalar(230),3);
    assert(sphere_registration::commonChannel(ca,cb)==1);
    auto normal=sphere_registration::normalized(ca[1]);Mat lineMask(normal.size(),CV_8U,Scalar(255));
    assert(!sphere_registration::junctions(normal,lineMask).empty());
    // An actual sky/land color boundary, including a gap in source coverage.
    Mat scene(110,skyWidth,CV_8UC3,Scalar(205,145,85)),valid(scene.size(),CV_8U,Scalar(0));
    for(int x=40;x<480;++x){
        valid.col(x).setTo(255);
        int edge=55+cvRound(7*sin(.075*x)+4*cos(.19*x)+3*sin(.37*x));
        for(int y=edge;y<scene.rows;++y)scene.at<Vec3b>(y,x)=Vec3b(45,100,83);
    }
    auto a=skyline(scene,valid,210);
    int found=0;for(float v:a)found+=v>=0;
    assert(found>380);
    std::vector<float> b(skyWidth,-1);
    for(int x=0;x<skyWidth;++x)if(a[x]>=0)b[wrap(x+13,skyWidth)]=a[x]-7.f;
    SkyMatch m;assert(matchSkyline(a,b,m));
    std::cout<<"Skyline offset "<<m.dx<<","<<m.dy<<" from "<<m.support<<" real profile observations\n";
    assert(m.dx==13&&std::abs(m.dy+7.f)<.01f&&m.strong);
    scene.setTo(Scalar(200,145,83));assert(std::count_if(a.begin(),a.end(),[](float v){return v>=0;})>0);
    auto skyOnly=skyline(scene,valid,210);assert(std::none_of(skyOnly.begin(),skyOnly.end(),[](float v){return v>=0;}));
    std::vector<float> flat(skyWidth,300);assert(!matchSkyline(flat,flat,m));
    // Distinct but locally varying translation and scale: the held-out
    // points must improve; sparse observations must not deform the image.
    std::vector<Constraint> pts;
    for(int y=1;y<=9;++y)for(int x=1;x<=9;++x){
        Point2f p(x*.1f,y*.1f);
        Point2f d(.022f+.018f*(p.x-.5f),-.018f+.016f*(p.y-.5f));
        if((x+3*y)%13==0)d+=Point2f(-.028f,.035f);
        pts.push_back({p,d,1});
    }
    auto mesh=fitMesh(pts);
    assert(!mesh.field.empty());
    std::cout<<"Mesh held-out median error: "<<mesh.before<<" -> "<<mesh.after<<" ("<<mesh.holdout<<" held out)\n";
    assert(mesh.after<mesh.before*.82f);
    for(int y=1;y<9;++y)for(int x=1;x<9;++x){
        Point2f p(x*.1f,y*.1f);auto q=p+offset(mesh.field,p);
        assert(norm(inverseOffset(mesh.field,q)-p)<.002f);
    }
    pts.resize(6);assert(fitMesh(pts).field.empty());
    // Two overlapping images with a displaced dark object at the initial
    // hard seam; the optimization should reduce the graph energy and
    // never assign a source outside its original coverage.
    const int w=96,h=64;
    std::vector<Layer> layers(2);
    for(auto& l:layers){l.verified=true;l.rank=Mat(h,w,CV_8U,Scalar(0));l.edge=Mat(h,w,CV_8U,Scalar(0));l.color=Mat(h,w,CV_8UC3,Scalar(170,170,170));}
    for(int y=1;y<h-1;++y)for(int x=0;x<w;++x){
        if(x<75)layers[0].rank.at<uchar>(y,x)=uchar(230-x);
        if(x>=20)layers[1].rank.at<uchar>(y,x)=uchar(134+x);
        if(x>=42&&x<=52){layers[0].color.at<Vec3b>(y,x)=Vec3b(15,35,25);layers[0].edge.at<uchar>(y,x)=230;}
        if(x>=48&&x<=58){layers[1].color.at<Vec3b>(y,x)=Vec3b(15,35,25);layers[1].edge.at<uchar>(y,x)=230;}
    }
    auto seams=chooseSeams(layers);
    std::cout<<"Seam cost: "<<seams.before<<" -> "<<seams.after<<", changed "<<seams.changed<<" cells\n";
    assert(seams.changed>0&&seams.after<seams.before&&seams.graphCuts>0);
    for(int y=0;y<h;++y)for(int x=0;x<w;++x){
        int i=seams.labels.at<short>(y,x);
        if(y==0||y==h-1)assert(i==-1);else assert(i>=0&&layers[i].rank.at<uchar>(y,x)>0);
    }
    // Seeded refinement on an already composed sphere: lock the ceiling,
    // floor and uncovered cells. A candidate may only modify the mask.
    Mat baseline(h,w,CV_16S,Scalar(-1)),eligible(h,w,CV_8U,Scalar(0));
    for(int y=1;y<h-1;++y)for(int x=0;x<w;++x){
        baseline.at<short>(y,x)=short(x<48?0:1);
        if(y>8&&y<h-9&&x>=30&&x<=65)eligible.at<uchar>(y,x)=255;
    }
    auto seeded=refineSeededSeams(layers,baseline,eligible);
    assert(seeded.after<=seeded.before);
    assert(seeded.changed>0&&seeded.graphCuts>0);
    for(int y=0;y<h;++y)for(int x=0;x<w;++x){
        int i=seeded.labels.at<short>(y,x);
        if(!eligible.at<uchar>(y,x))assert(i==baseline.at<short>(y,x));
        if(i>=0)assert(layers[i].rank.at<uchar>(y,x)>0);
    }
    eligible.setTo(0);
    auto guarded=refineSeededSeams(layers,baseline,eligible);
    assert(guarded.changed==0&&countNonZero(guarded.labels!=baseline)==0);

}
