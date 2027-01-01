// Joint close-foreground registration.  A depth mask is only a search/ownership
// prior; all accepted geometry comes from independently measured image features.
// The normal photographic stitch, background, poles and natural-feature passes
// are untouched. No scene-specific frame numbers, coordinates or pixel content.
#pragma once
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/features2d.hpp>
#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc/detail/gcgraph.hpp>
#include <random>
#include <algorithm>
#include <array>
#include <numeric>
#include <map>
#include <set>
#include <cmath>
#include <vector>
namespace sphere_joint_fg {
using namespace cv;
struct Input {int id=-1;const Mat* image=nullptr;const Mat* depth=nullptr;Matx33d projection=Matx33d::eye();};
struct Pair {Point2d a,b;double quality=1.;}; // original normalized source coordinates
struct Match {Point2d a,b,chartA,chartB;double quality;};
struct Layer {int id=-1;Matx33d sourceToChart=Matx33d::eye(),chartToSource=Matx33d::eye();Mat mask,oldMask;bool fallbackOnly=false;Vec3f logColour{0,0,0};Mat colourWeight,fallbackMask,feather;};
struct Plan {bool accepted=false;Matx33d chart=Matx33d::eye();Size size;std::vector<Layer> layers;Mat owner;int upperTracks=0,upperHeld=0,lowerTracks=0,lowerHeld=0;double upperError=0.,lowerError=0.,sideBefore=0.,sideAfter=0.;int proposals=0,sideAnchors=0;const char* status="not_attempted";
    bool chartPoint(Vec3f ray,Point2d& p)const{auto h=chart*Vec3d(ray[0],ray[1],ray[2]);if(h[2]<=1.e-7)return false;p={h[0]/h[2],h[1]/h[2]};return p.x>=0&&p.y>=0&&p.x<size.width&&p.y<size.height;}
    const Layer* layer(int id)const{for(auto& l:layers)if(l.id==id)return &l;return nullptr;}
    int preferred(Vec3f ray)const{Point2d p;if(!accepted||owner.empty()||!chartPoint(ray,p))return -1;return owner.at<short>(std::clamp(cvRound(p.y),0,size.height-1),std::clamp(cvRound(p.x),0,size.width-1));}
    bool sample(int id,Vec3f ray,Point2f& src,bool fallback=false)const{auto l=layer(id);if(!l||(!fallback&&l->fallbackOnly))return false;const Mat& m=fallback&&!l->fallbackMask.empty()?l->fallbackMask:l->mask;if(fallback&&!l->fallbackOnly&&l->fallbackMask.empty())return false;Point2d p;if(!accepted||!chartPoint(ray,p))return false;if(m.empty()||!m.at<uchar>(std::clamp(cvRound(p.y),0,size.height-1),std::clamp(cvRound(p.x),0,size.width-1)))return false;auto h=l->chartToSource*Vec3d(p.x,p.y,1.);if(h[2]<=1.e-8)return false;src={float(h[0]/h[2]),float(h[1]/h[2])};return src.x>=0&&src.x<=1&&src.y>=0&&src.y<=1;}
    bool hasMain(int id)const{auto l=layer(id);return l&&!l->fallbackOnly;}
    bool duplicate(int id,Vec3f ray)const{auto l=layer(id);if(!l||l->oldMask.empty())return false;Point2d p;if(!accepted||!chartPoint(ray,p))return false;return l->oldMask.at<uchar>(std::clamp(cvRound(p.y),0,size.height-1),std::clamp(cvRound(p.x),0,size.width-1));}
};
inline double median(std::vector<double> z){if(z.empty())return 1e8;std::nth_element(z.begin(),z.begin()+z.size()/2,z.end());return z[z.size()/2];}
inline Point2d point(Matx33d H,Point2d p){auto q=H*Vec3d(p.x,p.y,1);if(std::abs(q[2])<1.e-9)return {1e6,1e6};return {q[0]/q[2],q[1]/q[2]};}
inline Matx33d pixels(const Input& f){return Matx33d(f.image->cols-1,0,0,0,f.image->rows-1,0,0,0,1);}
inline Matx33d radial(double r){return Matx33d(1,0,r*.5,0,1,r*.5,0,0,1+r);}
inline Matx33d mat33(const Mat& a){Mat m;a.convertTo(m,CV_64F);Matx33d x;for(int y=0;y<3;++y)for(int t=0;t<3;++t)x(y,t)=m.at<double>(y,t);return x;}
inline Matx33d affine(const Mat& a){Mat m;a.convertTo(m,CV_64F);return Matx33d(m.at<double>(0,0),m.at<double>(0,1),m.at<double>(0,2),m.at<double>(1,0),m.at<double>(1,1),m.at<double>(1,2),0,0,1);}
inline Matx33d sourceChart(const Input& f,Matx33d chart,Matx33d H=Matx33d::eye()){return chart*f.projection.inv()*pixels(f)*H;}
inline Matx33d makeChart(const Input& f,Size sz){
    auto z=f.projection.inv()*Vec3d((f.image->cols-1)*.5,(f.image->rows-1)*.055,1);z/=norm(z);
    Vec3d down(0,1,0),right=down.cross(z);if(norm(right)<.05)right=Vec3d(1,0,0).cross(z);right/=norm(right);down=z.cross(right);down/=norm(down);
    Matx33d R(right[0],right[1],right[2],down[0],down[1],down[2],z[0],z[1],z[2]);double fl=sz.height*.5/std::tan(38.*CV_PI/180.);
    return Matx33d(fl,0,(sz.width-1)*.5,0,fl,(sz.height-1)*.5,0,0,1)*R;
}
struct Warped {Mat image,valid,depth;Matx33d H;};
inline Warped warp(const Input& f,Matx33d H,Size sz){Warped w;w.H=H;auto T=H*pixels(f).inv();warpPerspective(*f.image,w.image,T,sz);Mat white(f.image->size(),CV_8U,Scalar(255));warpPerspective(white,w.valid,T,sz,INTER_NEAREST);auto inverse=H.inv();for(int y=0;y<sz.height;++y){auto* m=w.valid.ptr<uchar>(y);for(int x=0;x<sz.width;++x)if(m[x]&&inverse(2,0)*x+inverse(2,1)*y+inverse(2,2)<=0)m[x]=0;}Mat depth;resize(*f.depth,depth,f.image->size(),0,0,INTER_LINEAR);warpPerspective(depth,w.depth,T,sz,INTER_LINEAR);return w;}
inline Mat normalized(const Mat& im,int c){Mat g;if(c==3)cvtColor(im,g,COLOR_BGR2GRAY);else extractChannel(im,g,c);Mat z;g.convertTo(z,CV_32F);z+=1.;log(z,z);std::vector<float> v;v.reserve(z.total()/16);for(int y=0;y<z.rows;y+=4)for(int x=0;x<z.cols;x+=4)if(z.at<float>(y,x)>0)v.push_back(z.at<float>(y,x));if(v.empty())return g;auto q=[&](double t){size_t k=std::min(v.size()-1,size_t(v.size()*t));std::nth_element(v.begin(),v.begin()+k,v.end());return v[k];};float lo=q(.02),hi=q(.98);z.convertTo(g,CV_8U,255./std::max(.2f,hi-lo),-lo*255./std::max(.2f,hi-lo));createCLAHE(3.,Size(12,12))->apply(g,g);return g;}
inline void roots(Mat& m){for(int y=0;y<m.rows;++y){auto p=m.ptr<float>(y);float s=0;for(int x=0;x<m.cols;++x)s+=std::max(0.f,p[x]);for(int x=0;x<m.cols;++x)p[x]=std::sqrt(std::max(0.f,p[x])/std::max(1e-8f,s));}}
inline std::vector<Match> match(const Warped& a,const Warped& b,int radius,float ratio=.87f,float cut=.38f){
    Mat ma,mb;compare(a.depth,cut,ma,CMP_GT);compare(b.depth,.38,mb,CMP_GT);bitwise_and(ma,a.valid,ma);bitwise_and(mb,b.valid,mb);Mat da,db,k=getStructuringElement(MORPH_ELLIPSE,Size(2*radius+1,2*radius+1));dilate(ma,da,k);dilate(mb,db,k);bitwise_and(ma,db,ma);bitwise_and(mb,da,mb);Mat av,bv;erode(a.valid,av,getStructuringElement(MORPH_RECT,Size(9,9)));erode(b.valid,bv,getStructuringElement(MORPH_RECT,Size(9,9)));bitwise_and(ma,av,ma);bitwise_and(mb,bv,mb);if(countNonZero(ma)<1500||countNonZero(mb)<1500)return {};
    auto sift=SIFT::create(8500,3,.007,12.,1.2);BFMatcher bf(NORM_L2);std::vector<Match> out;auto ia=a.H.inv(),ib=b.H.inv();const double r2=radius*radius;
    for(int c:{1,2,0,3}){Mat ag=normalized(a.image,c),bg=normalized(b.image,c);std::vector<KeyPoint> ka,kb;Mat aa,bb;sift->detectAndCompute(ag,ma,ka,aa);sift->detectAndCompute(bg,mb,kb,bb);if(aa.rows<2||bb.rows<2)continue;roots(aa);roots(bb);Mat gate(aa.rows,bb.rows,CV_8U);for(int i=0;i<gate.rows;++i){auto p=gate.ptr<uchar>(i);for(int j=0;j<gate.cols;++j){auto d=ka[i].pt-kb[j].pt;p[j]=d.dot(d)<r2;}}std::vector<std::vector<DMatch>> ab,ba;bf.knnMatch(aa,bb,ab,2,gate);Mat rev;transpose(gate,rev);gate.release();bf.knnMatch(bb,aa,ba,2,rev);for(int i=0;i<int(ab.size());++i){auto& p=ab[i];if(p.size()<2||p[0].distance>=ratio*p[1].distance)continue;int j=p[0].trainIdx;auto& q=ba[j];if(q.size()<2||q[0].trainIdx!=i||q[0].distance>=ratio*q[1].distance)continue;Point2d u=ka[i].pt,v=kb[j].pt;if(std::any_of(out.begin(),out.end(),[&](auto m){return norm(m.chartA-u)<4||norm(m.chartB-v)<4;}))continue;out.push_back({point(ia,u),point(ib,v),u,v,p[0].distance/p[1].distance});}}
    return out;
}
struct Upper {bool accepted=false;Matx33d a,b;std::vector<Match> matches;int held=0;double error=1e8;};
inline Upper upper(const Warped& a,const Warped& b,int radius){Upper o;auto m=match(a,b,radius);if(m.size()<24)return o;std::vector<Point2f> p,q;for(auto x:m){p.emplace_back(x.chartA);q.emplace_back(x.chartB);}Mat in;Mat fit=estimateAffinePartial2D(q,p,in,RANSAC,a.image.rows*.0031,10000,.999,20);if(fit.empty())return o;auto M=affine(fit);std::vector<int> ids;for(int i=0;i<int(m.size());++i)if(in.at<uchar>(i))ids.push_back(i);std::sort(ids.begin(),ids.end(),[&](int i,int j){return m[i].quality<m[j].quality;});std::vector<Match> z;for(int i:ids)if(std::none_of(z.begin(),z.end(),[&](auto t){return norm(t.chartA-m[i].chartA)<9||norm(t.chartB-m[i].chartB)<9;}))z.push_back(m[i]);if(z.size()<24)return o;
    std::sort(z.begin(),z.end(),[](auto x,auto y){return x.chartA.y<y.chartA.y;});if(z.back().chartA.y-z.front().chartA.y<a.image.rows*.075)return o;std::vector<Point2f> trA,trB;std::vector<Match> held;for(int k=0;k<int(z.size());++k)if(k%4==2)held.push_back(z[k]);else{trA.emplace_back(z[k].chartA);trB.emplace_back(z[k].chartB);}fit=estimateAffinePartial2D(trB,trA,in,LMEDS);if(fit.empty()||held.size()<6)return o;M=affine(fit);double sc=std::hypot(M(0,0),M(1,0));if(sc<.80||sc>1.22||std::abs(std::atan2(M(1,0),M(0,0)))>.16)return o;std::vector<double> e,old;for(auto x:held){e.push_back(norm(point(M,x.chartB)-x.chartA));old.push_back(norm(x.chartB-x.chartA));}o.error=median(e);if(o.error>a.image.rows*.004||o.error>median(old)*.45)return o;
    // Split the measured similarity symmetrically between the two foreground
    // views. This is a single line-preserving mapping for each surface.
    Matx33d S=(Matx33d::eye()+M.inv())*.5;o.a=S*a.H;o.b=S*M*b.H;o.matches=std::move(z);o.held=int(held.size());o.accepted=true;return o;
}
inline Point2d phys(Point2d p,double aspect){return {(p.x-.5)*aspect,p.y-.5};}
inline Matx33d normToPhys(double aspect){return Matx33d(aspect,0,-.5*aspect,0,1,-.5,0,0,1);}
inline std::array<double,8> params(Matx33d H){H*=1./H(2,2);return {H(0,0),H(0,1),H(0,2),H(1,0),H(1,1),H(1,2),H(2,0),H(2,1)};}
inline Matx33d matrix(std::array<double,8> p){return Matx33d(p[0],p[1],p[2],p[3],p[4],p[5],p[6],p[7],1.);}
inline double dist(Matx33d H,Pair p){return norm(point(H,p.a)-p.b);}
inline Matx33d solveFit(const std::vector<Pair>& side,const std::vector<Pair>& up,const std::vector<int>& ids,Matx33d prior,double w,double reg,bool robust=false){
    auto p=params(prior);Matx33d M=prior;for(int iter=0;iter<(robust?7:1);++iter){Mat A(int((side.size()+ids.size())*2+8),8,CV_64F,Scalar(0)),Q(A.rows,1,CV_64F,Scalar(0));int k=0;auto row=[&](Pair m,double s){if(iter)s*=std::pow(1.+std::pow(dist(M,m)/.009,2),-.25);auto a=m.a,b=m.b;double* x=A.ptr<double>(k);x[0]=a.x*s;x[1]=a.y*s;x[2]=s;x[6]=-a.x*b.x*s;x[7]=-a.y*b.x*s;Q.at<double>(k++)=b.x*s;double* y=A.ptr<double>(k);y[3]=a.x*s;y[4]=a.y*s;y[5]=s;y[6]=-a.x*b.y*s;y[7]=-a.y*b.y*s;Q.at<double>(k++)=b.y*s;};for(auto a:side)row(a,1.);for(int i:ids)row(up[i],w);for(int i=0;i<8;++i){A.at<double>(k,i)=reg;Q.at<double>(k++)=reg*p[i];}Mat X;if(!solve(A,Q,X,DECOMP_SVD))return prior;std::array<double,8> a;for(int i=0;i<8;++i)a[i]=X.at<double>(i);M=matrix(a);}
    return M;
}
struct Lower {bool accepted=false;Matx33d H;int tracks=0,held=0;double error=1e8,before=1e8,after=1e8;};
inline Lower lower(const std::vector<Pair>& sideNorm,const std::vector<Pair>& upperNorm,Matx33d init,double aspect){Lower o;if(sideNorm.size()<24||upperNorm.size()<18)return o;auto T=normToPhys(aspect),Ti=T.inv();Matx33d prior=T*init*Ti;std::vector<Pair> side,heldS,up,heldU;for(int i=0;i<int(sideNorm.size());++i){auto p=sideNorm[i];Pair q{phys(p.a,aspect),phys(p.b,aspect),p.quality};(i%3==1?heldS:side).push_back(q);}for(int i=0;i<int(upperNorm.size());++i){auto p=upperNorm[i];Pair q{phys(p.a,aspect),phys(p.b,aspect),p.quality};(i%5==1?heldU:up).push_back(q);}std::vector<double> old;for(auto p:heldS)old.push_back(dist(prior,p));o.before=median(old);std::mt19937 rng(120);double best=-1e8;Matx33d bestH=prior;std::vector<int> inl;
    auto score=[&](Matx33d M,std::vector<int>& ids){if(std::abs(M(2,0))>.55||std::abs(M(2,1))>.55)return -1e8;for(Point2d p:std::vector<Point2d>{{0,0},{1,0},{0,1},{1,1}}){auto q=point(Ti*M*T,p);if(q.x<-.12||q.x>1.12||q.y<-.25||q.y>1.15)return -1e8;}std::vector<double> low;for(auto p:side)low.push_back(dist(M,p));double s=-100*median(low);for(int k=0;k<int(up.size());++k){double e=dist(M,up[k]);if(e<.026){ids.push_back(k);s+=std::max(0.,.024-e)/.024*(1.4-up[k].quality);}}return s;};
    for(int it=0;it<4000;++it){std::set<int> a;int n=2+rng()%4;while(int(a.size())<n)a.insert(rng()%up.size());std::vector<int> ids(a.begin(),a.end());auto h=solveFit(side,up,ids,prior,1.+double(rng()%40)/10.,.13);std::vector<int> z;double v=score(h,z);if(v>best&&z.size()>=9){best=v;bestH=h;inl=std::move(z);}}
    if(inl.size()<9)return o;auto H=solveFit(side,up,inl,prior,1.75,.20,true);std::vector<double> sl,ul;for(auto p:heldS)sl.push_back(dist(H,p));for(auto p:heldU)if(dist(H,p)<.025)ul.push_back(dist(H,p));o.after=median(sl);o.error=median(ul); if(ul.size()<3||o.after>std::max(.023,o.before*1.20)||o.error>.022)return o;std::vector<int> final;score(H,final);if(final.size()<9)return o;o.tracks=int(final.size());o.held=int(ul.size());o.H=Ti*H*T;o.accepted=true;return o;
}
inline Mat component(const Warped& w,const std::vector<Point2d>& seeds,double threshold){Mat mask;compare(w.depth,threshold,mask,CMP_GT);bitwise_and(mask,w.valid,mask);Mat label,stats,cent;int n=connectedComponentsWithStats(mask,label,stats,cent,8,CV_32S);std::vector<int> votes(n,0);for(auto p:seeds){int x=cvRound(p.x),y=cvRound(p.y);if(x>=0&&x<mask.cols&&y>=0&&y<mask.rows){int k=label.at<int>(y,x);if(k>0)++votes[k];}}if(n<2||*std::max_element(votes.begin(),votes.end())==0)return Mat();int k=int(std::max_element(votes.begin(),votes.end())-votes.begin());compare(label,k,mask,CMP_EQ);dilate(mask,mask,getStructuringElement(MORPH_ELLIPSE,Size(11,11)));bitwise_and(mask,w.valid,mask);return mask;}
inline Mat seam(const Mat& A,const Mat& va,const Mat& B,const Mat& vb){Mat overlap,un;bitwise_and(va,vb,overlap);bitwise_or(va,vb,un);if(countNonZero(overlap)<30)return va.clone();Mat aa,bb;GaussianBlur(A,aa,Size(),.65);GaussianBlur(B,bb,Size(),.65);Mat ga,gb;cv::cvtColor(aa,ga,COLOR_BGR2GRAY);cv::cvtColor(bb,gb,COLOR_BGR2GRAY);Mat ax,ay,bx,by;Sobel(ga,ax,CV_32F,1,0,3,.125);Sobel(ga,ay,CV_32F,0,1,3,.125);Sobel(gb,bx,CV_32F,1,0,3,.125);Sobel(gb,by,CV_32F,0,1,3,.125);Mat dt,labels,notO;bitwise_not(overlap,notO);distanceTransform(notO,dt,labels,DIST_L2,5,DIST_LABEL_PIXEL);double mx;minMaxLoc(labels,nullptr,&mx);std::vector<float> cost(int(mx)+1,50.f);for(int y=0;y<A.rows;++y)for(int x=0;x<A.cols;++x)if(overlap.at<uchar>(y,x)){Vec3b u=aa.at<Vec3b>(y,x),v=bb.at<Vec3b>(y,x);float d=(std::abs(int(u[0])-int(v[0]))+std::abs(int(u[1])-int(v[1]))+std::abs(int(u[2])-int(v[2])))/3.f;float dx=ax.at<float>(y,x),dy=ay.at<float>(y,x),ex=bx.at<float>(y,x),ey=by.at<float>(y,x);cost[labels.at<int>(y,x)]=std::min(120.f,3+d+.8f*(std::abs(dx-ex)+std::abs(dy-ey))+.4f*std::max(std::hypot(dx,dy),std::hypot(ex,ey)));}Mat da,db;distanceTransform(va,da,DIST_L2,3);distanceTransform(vb,db,DIST_L2,3);detail::GCGraph<float> g(A.rows*A.cols,A.rows*A.cols*4);int w=A.cols,h=A.rows;for(int y=0;y<h;++y)for(int x=0;x<w;++x){int i=g.addVtx();bool a=va.at<uchar>(y,x),b=vb.at<uchar>(y,x);float c0=!a?100000.f:.3f*db.at<float>(y,x)/(da.at<float>(y,x)+db.at<float>(y,x)+1),c1=!b?100000.f:.3f*da.at<float>(y,x)/(da.at<float>(y,x)+db.at<float>(y,x)+1);if(!a&&!b)c0=c1=0;g.addTermWeights(i,c1,c0);auto edge=[&](int xx,int yy,int j){float e=.5f*(cost[labels.at<int>(y,x)]+cost[labels.at<int>(yy,xx)])+.5f;g.addEdges(i,j,e,e);};if(x)edge(x-1,y,i-1);if(y)edge(x,y-1,i-w);}g.maxFlow();Mat mask(A.size(),CV_8U);for(int y=0;y<h;++y)for(int x=0;x<w;++x)mask.at<uchar>(y,x)=va.at<uchar>(y,x)&&g.inSourceSegment(y*w+x)?255:0;return mask;}
// Near the boundary of a corrected lower photograph, allow only smooth
// floor-like regions to harmonize with a real neighbouring background.
// Elevated rails, supports, texture and all engine edges are protected.
inline Mat backgroundFeather(const Input& f,Matx33d H,const Mat& support,Size sz){
    Mat depth;resize(*f.depth,depth,f.image->size(),0,0,INTER_LINEAR);
    Mat clean(depth.size(),CV_32F,Scalar(0));std::vector<float> row(depth.cols);
    for(int y=0;y<depth.rows;++y){auto q=depth.ptr<float>(y);std::copy(q,q+depth.cols,row.begin());
        std::nth_element(row.begin(),row.begin()+row.size()/4,row.end());float base=row[row.size()/4];
        auto p=clean.ptr<float>(y);for(int x=0;x<depth.cols;++x)p[x]=std::clamp((.075f-std::max(0.f,q[x]-base))/.055f,0.f,1.f);}
    Mat gray,gx,gy,mag,edge; cvtColor(*f.image,gray,COLOR_BGR2GRAY);GaussianBlur(gray,gray,Size(),.8);
    Sobel(gray,gx,CV_32F,1,0,3,.125);Sobel(gray,gy,CV_32F,0,1,3,.125);magnitude(gx,gy,mag);
    dilate(mag,edge,getStructuringElement(MORPH_ELLIPSE,Size(15,15)));
    for(int y=0;y<depth.rows;++y)for(int x=0;x<depth.cols;++x)clean.at<float>(y,x)*=std::clamp((13.f-edge.at<float>(y,x))/9.f,0.f,1.f);
    Mat w,dist;warpPerspective(clean,w,H*pixels(f).inv(),sz);distanceTransform(support,dist,DIST_L2,3);
    for(int y=0;y<sz.height;++y)for(int x=0;x<sz.width;++x)w.at<float>(y,x)*=support.at<uchar>(y,x)?.65f*std::clamp(1.f-dist.at<float>(y,x)/18.f,0.f,1.f):0.f;
    return w;
}
inline float featherWeight(const Plan& p,int id,Point2f uv){
    auto l=p.layer(id);if(!l||l->feather.empty())return 0.f;
    auto q=point(l->sourceToChart,uv);if(q.x<0||q.y<0||q.x>=p.size.width||q.y>=p.size.height)return 0.f;
    return l->feather.at<float>(std::clamp(cvRound(q.y),0,p.size.height-1),std::clamp(cvRound(q.x),0,p.size.width-1));
}
inline Plan solve(const Input& low,const std::vector<Input>& candidates,const std::vector<Pair>& side,Matx33d lowInit){Plan p;Size hi(1200,1650),lo(400,550);auto Q=makeChart(low,hi);if(candidates.size()<2){p.status="no_overlapping_upper_pair";return p;}std::vector<Warped> a;for(auto f:candidates)a.push_back(warp(f,sourceChart(f,Q,radial(.20)),hi));Upper best;int iBest=-1,jBest=-1;for(int i=0;i<int(a.size());++i)for(int j=i+1;j<int(a.size());++j){auto u=upper(a[i],a[j],135);if(u.accepted&&(iBest<0||u.matches.size()>best.matches.size())){best=std::move(u);iBest=i;jBest=j;}}if(iBest<0){p.status="upper_match_rejected";return p;}p.upperTracks=int(best.matches.size());p.upperHeld=best.held;p.upperError=best.error/3;
    auto& fa=candidates[iBest];auto& fb=candidates[jBest];auto ua=warp(fa,best.a,hi),ub=warp(fb,best.b,hi);std::vector<Pair> matches;Matx33d orig=sourceChart(low,Q);double aspect=double(low.image->cols-1)/(low.image->rows-1);auto T=normToPhys(aspect),Ti=T.inv();
    for(auto off:std::vector<Point2d>{{0.,0.},{.07,-.06},{0.,-.08},{.10,-.10}}){auto q=T*lowInit*Ti;q(0,1)-=off.x*aspect/.65;q(0,2)+=off.x*aspect*.15/.65;q(1,1)-=off.y/.65;q(1,2)+=off.y*.15/.65;auto w=warp(low,orig*Ti*q*T,hi);for(auto ref:{&ua,&ub}){auto ms=match(w,*ref,155,.87f,.30f);for(auto m:ms){Pair z{m.a,point(orig.inv(),m.chartB),m.quality};if(std::none_of(matches.begin(),matches.end(),[&](auto a){return norm(a.a-z.a)<.004&&norm(a.b-z.b)<.006;}))matches.push_back(z);}}if(matches.size()>220)break;}
    p.proposals=int(matches.size());auto l=lower(side,matches,lowInit,aspect);p.lowerTracks=l.tracks;p.lowerHeld=l.held;p.lowerError=l.error;p.sideBefore=l.before;p.sideAfter=l.after;if(!l.accepted){p.status="lower_bridge_rejected";return p;}
    Matx33d S(.333333333,0,0,0,.333333333,0,0,0,1);p.chart=S*Q;p.size=lo;auto Ha=S*best.a,Hb=S*best.b,Hl=S*orig*l.H;auto wa=warp(fa,Ha,lo),wb=warp(fb,Hb,lo),wl=warp(low,Hl,lo);std::vector<Point2d> sa,sb,oa,ob;for(auto m:best.matches){sa.push_back(point(Ha,m.a));sb.push_back(point(Hb,m.b));oa.push_back(point(sourceChart(fa,p.chart),m.a));ob.push_back(point(sourceChart(fb,p.chart),m.b));}Mat ma=component(wa,sa,.60),mb=component(wb,sb,.60);if(ma.empty()||mb.empty()){p.status="foreground_mask_rejected";return p;}Mat upperOwner=seam(wb.image,mb,wa.image,ma),uv,up=wa.image.clone();bitwise_or(ma,mb,uv);wb.image.copyTo(up,upperOwner);Mat ownLow=seam(wl.image,wl.valid,up,uv);p.owner=Mat(lo,CV_16S,Scalar(-1));p.owner.setTo(fa.id,ma);p.owner.setTo(fb.id,upperOwner);p.owner.setTo(low.id,ownLow);auto oldA=warp(fa,sourceChart(fa,p.chart),lo),oldB=warp(fb,sourceChart(fb,p.chart),lo);Mat oma=component(oldA,oa,.60),omb=component(oldB,ob,.60);p.layers.push_back({fa.id,Ha,Ha.inv(),ma,oma});p.layers.push_back({fb.id,Hb,Hb.inv(),mb,omb});p.layers.push_back({low.id,Hl,Hl.inv(),wl.valid,{}});p.layers.back().feather=backgroundFeather(low,Hl,wl.valid,lo);p.upperTracks=int(best.matches.size());p.upperHeld=best.held;p.upperError=best.error/3;p.lowerTracks=l.tracks;p.lowerHeld=l.held;p.lowerError=l.error;p.sideBefore=l.before;p.sideAfter=l.after;p.accepted=true;p.status="accepted";return p;
}
// The lower bridge is supported by distinct side neighbours. Reuse their
// measured local geometry only for holes; never replace a valid base pixel.
inline bool addSide(Plan& p,const Input& low,const Input& side,const std::vector<Pair>& points){
    if(!p.accepted||points.size()<20||p.layer(side.id))return false;
    auto l=p.layer(low.id);if(!l)return false;
    auto base=sourceChart(low,p.chart);std::vector<Point2f> a,b;std::vector<Point2d> ha,hb;
    for(int k=0;k<int(points.size());++k){auto q=point(base,points[k].b),v=point(l->sourceToChart,points[k].a);
        if(k%3==1){ha.push_back(q);hb.push_back(v);}else{a.emplace_back(q);b.emplace_back(v);}}
    if(ha.size()<6)return false;Mat in;auto fit=estimateAffinePartial2D(a,b,in,RANSAC,5.,5000,.999,20);if(fit.empty()||countNonZero(in)<12)return false;
    auto H=affine(fit);double scale=std::hypot(H(0,0),H(1,0));if(scale<.65||scale>1.45||std::abs(std::atan2(H(1,0),H(0,0)))>.36)return false;
    std::vector<double> before,after;for(int i=0;i<int(ha.size());++i){before.push_back(norm(ha[i]-hb[i]));after.push_back(norm(point(H,ha[i])-hb[i]));}
    if(median(after)>3.5||median(after)>.70*median(before))return false;
    auto Q=H*sourceChart(side,p.chart);auto w=warp(side,Q,p.size);
    if(countNonZero(w.valid)<200)return false;
    // Restrict primary side ownership to the actual observed nearby stand.
    // Floor/ceiling elsewhere retains its established camera projection.
    std::vector<Point2d> seeds,oldSeeds;std::vector<double> dep;
    for(auto z:points){auto before=point(base,z.b),after=point(H,before);seeds.push_back(after);oldSeeds.push_back(before);
        int x=cvRound(after.x),y=cvRound(after.y);if(x>=0&&y>=0&&x<p.size.width&&y<p.size.height&&w.valid.at<uchar>(y,x))dep.push_back(w.depth.at<float>(y,x));}
    Layer layer{side.id,Q,Q.inv(),w.valid,{},true};
    if(dep.size()>=15){
        std::sort(dep.begin(),dep.end());double cut=std::max(.35,dep[dep.size()/10]-.12);
        auto near=[&](const Warped& z,const std::vector<Point2d>& s){
            auto m=component(z,s,cut);if(m.empty())return m;
            double x0=1e6,y0=1e6,x1=-1e6,y1=-1e6;for(auto q:s){x0=std::min(x0,q.x);y0=std::min(y0,q.y);x1=std::max(x1,q.x);y1=std::max(y1,q.y);}
            const double pad=p.size.height*.10;Rect box(int(std::floor(x0-pad)),int(std::floor(y0-pad)),int(std::ceil(x1-x0+2*pad)),int(std::ceil(y1-y0+2*pad)));
            box&=Rect(0,0,p.size.width,p.size.height);Mat out=Mat::zeros(p.size,CV_8U);if(box.area()>0)m(box).copyTo(out(box));return out;
        };
        auto main=near(w,seeds);auto prior=warp(side,sourceChart(side,p.chart),p.size);auto old=near(prior,oldSeeds);
        if(!main.empty()&&!old.empty()&&countNonZero(main)>150&&countNonZero(main)<p.size.area()*.32){
            layer.mask=main;layer.oldMask=old;layer.fallbackMask=w.valid;layer.fallbackOnly=false;
        }
    }
    if(!layer.fallbackOnly)layer.feather=backgroundFeather(side,Q,layer.mask,p.size);p.layers.push_back(std::move(layer));++p.sideAnchors;return true;
}
// Estimate local residual colour using only compatible gradients in a
// genuinely overlapping registered surface. Clipped channels do not vote.
inline Mat residualColour(Layer& l,const Mat& image,const Mat& ref,const Mat& overlap){
    if(countNonZero(overlap)<100)return image;
    Mat a,b,ga,gb,ax,ay,bx,by;GaussianBlur(image,a,Size(),1.1);GaussianBlur(ref,b,Size(),1.1);
    cvtColor(a,ga,COLOR_BGR2GRAY);cvtColor(b,gb,COLOR_BGR2GRAY);
    Sobel(ga,ax,CV_32F,1,0,3,.125);Sobel(ga,ay,CV_32F,0,1,3,.125);
    Sobel(gb,bx,CV_32F,1,0,3,.125);Sobel(gb,by,CV_32F,0,1,3,.125);
    std::array<std::vector<double>,3> votes;
    for(int y=0;y<image.rows;++y)for(int x=0;x<image.cols;++x)if(overlap.at<uchar>(y,x)){
        float u=ax.at<float>(y,x),v=ay.at<float>(y,x),w=bx.at<float>(y,x),z=by.at<float>(y,x);
        float den=std::hypot(u,v)*std::hypot(w,z);
        if(den<3||u*w+v*z<.5f*den||ga.at<uchar>(y,x)<18||gb.at<uchar>(y,x)<18)continue;
        auto c=a.at<Vec3b>(y,x),d=b.at<Vec3b>(y,x);
        for(int k=0;k<3;++k)if(c[k]>9&&c[k]<245&&d[k]>9&&d[k]<245)votes[k].push_back(std::log((d[k]+2.)/(c[k]+2.)));
    }
    for(int k=0;k<3;++k)l.logColour[k]=votes[k].size()>=40?float(std::clamp(median(votes[k]),-.20,.20)):0.f;
    Mat notO,dt;bitwise_not(overlap,notO);distanceTransform(notO,dt,DIST_L2,3);
    l.colourWeight=Mat(image.size(),CV_32F);Mat out=image.clone();
    for(int y=0;y<image.rows;++y)for(int x=0;x<image.cols;++x){
        float t=std::exp(-dt.at<float>(y,x)/(.145f*image.rows));l.colourWeight.at<float>(y,x)=t;
        auto& pix=out.at<Vec3b>(y,x);for(int k=0;k<3;++k)pix[k]=saturate_cast<uchar>(pix[k]*std::exp(l.logColour[k]*t));
    }
    return out;
}
inline Vec3f residualGain(const Plan& plan,int i,Point2f uv){
    auto l=plan.layer(i);if(!l||l->colourWeight.empty())return Vec3f(1,1,1);
    auto p=point(l->sourceToChart,uv);if(p.x<0||p.y<0||p.x>=plan.size.width||p.y>=plan.size.height)return Vec3f(1,1,1);
    float t=l->colourWeight.at<float>(std::clamp(cvRound(p.y),0,plan.size.height-1),std::clamp(cvRound(p.x),0,plan.size.width-1));
    return Vec3f(std::exp(t*l->logColour[0]),std::exp(t*l->logColour[1]),std::exp(t*l->logColour[2]));
}
// After final exposure has been solved across every photograph, choose the
// seam on the final colour-corrected samples rather than the raw colour cast.
template<class Colour>inline void replan(Plan& p,Colour colour){
    if(!p.accepted||p.layers.size()<3)return;
    std::vector<Mat> images;for(int k=0;k<3;++k){const auto& l=p.layers[k];Mat im(p.size,CV_8UC3,Scalar(0));
        for(int y=0;y<p.size.height;++y)for(int x=0;x<p.size.width;++x)if(l.mask.at<uchar>(y,x)){
            auto uv=point(l.chartToSource,{double(x),double(y)});if(uv.x>=0&&uv.x<=1&&uv.y>=0&&uv.y<=1)im.at<Vec3b>(y,x)=colour(l.id,Point2f(uv));}
        images.push_back(std::move(im));}
    auto& a=p.layers[0];auto& b=p.layers[1];auto& c=p.layers[2];
    Mat overlap;bitwise_and(a.mask,b.mask,overlap);images[1]=residualColour(b,images[1],images[0],overlap);
    Mat upperOwner=seam(images[1],b.mask,images[0],a.mask),uv,up=images[0].clone();
    bitwise_or(a.mask,b.mask,uv);images[1].copyTo(up,upperOwner);
    bitwise_and(c.mask,uv,overlap);images[2]=residualColour(c,images[2],up,overlap);
    Mat ownLow=seam(images[2],c.mask,up,uv);
    p.owner.setTo(-1);p.owner.setTo(a.id,a.mask);p.owner.setTo(b.id,upperOwner);p.owner.setTo(c.id,ownLow);
    Mat composite=up.clone(),support;images[2].copyTo(composite,ownLow);bitwise_or(uv,c.mask,support);
    for(int k=3;k<int(p.layers.size());++k){
        auto& l=p.layers[k];if(l.fallbackOnly)continue;
        Mat im(p.size,CV_8UC3,Scalar(0)),allowed=l.mask.clone();
        // The high engine belongs to its two validated upper frames.
        allowed.setTo(0,uv);
        for(int y=0;y<p.size.height;++y)for(int x=0;x<p.size.width;++x)if(allowed.at<uchar>(y,x)){
            auto q=point(l.chartToSource,{double(x),double(y)});if(q.x>=0&&q.x<=1&&q.y>=0&&q.y<=1)im.at<Vec3b>(y,x)=colour(l.id,Point2f(q));
        }
        Mat shared;bitwise_and(allowed,support,shared);im=residualColour(l,im,composite,shared);
        Mat own=seam(im,allowed,composite,support);p.owner.setTo(l.id,own);im.copyTo(composite,own);bitwise_or(support,allowed,support);
    }
}

}
