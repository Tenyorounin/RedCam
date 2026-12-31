// Natural-scene overlap matching. A normalized gradient descriptor identifies
// contour bends, ridges, rock texture and tree/branch junctions even when
// brightness changes. No pixel comes from a generated or stitched image.
#pragma once
#include "sphere_progressive_policy.hpp"
#include "sphere_registration_views.hpp"
namespace match_recovery {
using namespace cv;
static Mat naturalChannels(const Mat& gray){
    Mat f,sm,gx,gy,mag,local,denom,hp;
    gray.convertTo(f,CV_32F,1./255.);
    GaussianBlur(f,sm,Size(),.8);
    Sobel(sm,gx,CV_32F,1,0,3,1./4.);
    Sobel(sm,gy,CV_32F,0,1,3,1./4.);
    magnitude(gx,gy,mag);
    // Locally normalized signed gradients retain edge direction, not merely
    // brightness or magnitude. A noise floor suppresses textureless sky.
    GaussianBlur(mag,local,Size(),3.);
    denom=local+.025f;divide(gx,denom,gx);divide(gy,denom,gy);
    GaussianBlur(sm,local,Size(),2.5);hp=sm-local;divide(hp,denom,hp);
    std::vector<Mat> channels{gx,gy,hp};Mat result;merge(channels,result);return result;
}
static bool patchPeak(const Mat& source,const Mat& templ,Point2f expected,int radius,
                      const Mat& valid,Point2f& location,double& peak,double& rival){
    const int r=templ.cols/2,s=templ.rows/2,x=cvRound(expected.x),y=cvRound(expected.y);
    int l=std::max(0,x-radius-r),t=std::max(0,y-radius-s),
        right=std::min(source.cols,x+radius+r+1),bottom=std::min(source.rows,y+radius+s+1);
    if(right-l<templ.cols||bottom-t<templ.rows)return false;
    Mat scores;matchTemplate(source(Rect(l,t,right-l,bottom-t)),templ,scores,TM_CCORR_NORMED);
    for(int yy=0;yy<scores.rows;++yy){
        float* row=scores.ptr<float>(yy);
        for(int xx=0;xx<scores.cols;++xx){
            int px=l+xx+r,py=t+yy+s;
            if(!valid.at<uchar>(py,px)||!std::isfinite(row[xx]))row[xx]=-1.f;
        }
    }
    Point best;minMaxLoc(scores,nullptr,&peak,nullptr,&best);
    if(peak<.60)return false;
    // Subpixel localization of the correlation maximum before suppressing it.
    float dx=0,dy=0;
    auto refine=[](float a,float b,float c){
        const float denom=a-2*b+c;
        return denom<-.0001f?std::clamp(.5f*(a-c)/denom,-.5f,.5f):0.f;
    };
    if(best.x>0&&best.x+1<scores.cols)dx=refine(scores.at<float>(best.y,best.x-1),scores.at<float>(best),scores.at<float>(best.y,best.x+1));
    if(best.y>0&&best.y+1<scores.rows)dy=refine(scores.at<float>(best.y-1,best.x),scores.at<float>(best),scores.at<float>(best.y+1,best.x));
    location=Point2f(l+best.x+r+dx,t+best.y+s+dy);
    Rect suppression(best.x-4,best.y-4,9,9);suppression&=Rect(0,0,scores.cols,scores.rows);
    scores(suppression).setTo(-1);minMaxLoc(scores,nullptr,&rival);
    return true;
}
static Mat extractPatch(const Mat& image,Point2f p,int side){
    // getRectSubPix supports 1 or 3 channels; our signed descriptor is CV_32FC3.
    Mat patch;getRectSubPix(image,Size(side,side),p,patch);return patch;
}
static std::vector<Candidate> naturalTracks(const Frame& a,const Frame& b,bool structural=false){
    const auto h=b.K*b.R.t()*a.R*a.K.inv();
    Mat warped,valid,white(b.gray.size(),CV_8U,Scalar(255));
    warpPerspective(b.gray,warped,Mat(h),a.gray.size(),INTER_LINEAR|WARP_INVERSE_MAP);
    warpPerspective(white,valid,Mat(h),a.gray.size(),INTER_NEAREST|WARP_INVERSE_MAP);
    for(int y=0;y<valid.rows;++y){auto* v=valid.ptr<uchar>(y);for(int x=0;x<valid.cols;++x)
        if(h(2,0)*x+h(2,1)*y+h(2,2)<=1e-7)v[x]=0;}
    // Half-scale search permits a much wider motion basin than a local
    // corner tracker; full-scale signed gradient matching refines it.
    Mat sa,sb,mask;
    resize(a.gray,sa,Size(),.5,.5,INTER_AREA);resize(warped,sb,sa.size(),0,0,INTER_AREA);
    resize(valid,mask,sa.size(),0,0,INTER_NEAREST);
    erode(mask,mask,getStructuringElement(MORPH_RECT,Size(19,19)),Point(-1,-1),1,BORDER_CONSTANT,Scalar(0));
    if(countNonZero(mask)<400)return {};
    Mat baseMask(sa.size(),CV_8U,Scalar(255));
    baseMask.rowRange(0,10).setTo(0);baseMask.rowRange(sa.rows-10,sa.rows).setTo(0);
    baseMask.colRange(0,10).setTo(0);baseMask.colRange(sa.cols-10,sa.cols).setTo(0);
    Mat searchMask;dilate(mask,searchMask,getStructuringElement(MORPH_RECT,Size(103,103)));bitwise_and(searchMask,baseMask,searchMask);
    Mat da=naturalChannels(sa),db=naturalChannels(sb);
    Mat fa=naturalChannels(a.gray),fb=naturalChannels(warped),fullMask;
    erode(valid,fullMask,getStructuringElement(MORPH_RECT,Size(31,31)),Point(-1,-1),1,BORDER_CONSTANT,Scalar(0));
    // Detect both grayscale junctions and bends in signed gradient ridges.
    Mat gx,gy,mag,ridges;Sobel(sa,gx,CV_32F,1,0,3);Sobel(sa,gy,CV_32F,0,1,3);
    magnitude(gx,gy,mag);mag.convertTo(ridges,CV_8U,.25);
    std::vector<Point2f> corners,bends;goodFeaturesToTrack(sa,corners,240,.003,6,searchMask,5,false);
    goodFeaturesToTrack(ridges,bends,180,.005,6,searchMask,5,false);
    // Spread evidence across the overlap, rather than allowing dense foliage
    // or a single rock to dominate all the correspondences.
    std::vector<Point2f> points;int cellCount[8][8]={};
    if(structural)for(auto p:sphere_registration::junctions(sa,searchMask)){
        int cx=std::clamp(int(p.x*8/sa.cols),0,7),cy=std::clamp(int(p.y*8/sa.rows),0,7);
        if(cellCount[cy][cx]<2){points.push_back(p);++cellCount[cy][cx];}
    }
    for(size_t k=0;k<std::max(corners.size(),bends.size());++k){
        for(int kind=0;kind<2;++kind){
            const auto& src=kind?bends:corners;if(k>=src.size())continue;auto p=src[k];
            int cx=std::clamp(int(p.x*8/sa.cols),0,7),cy=std::clamp(int(p.y*8/sa.rows),0,7);
            if(cellCount[cy][cx]>=3)continue;
            bool distinct=true;for(auto q:points)if(norm(p-q)<6){distinct=false;break;}
            if(distinct){points.push_back(p);++cellCount[cy][cx];}
        }
    }
    std::vector<Candidate> out;
    for(auto p:points){
        if(out.size()>=100)break;
        if(!inside(baseMask,p,8))continue;
        Mat grayPatch=extractPatch(sa,p,13);Scalar mean,sd;meanStdDev(grayPatch,mean,sd);
        if(sd[0]<3.5)continue;
        Mat patch=extractPatch(da,p,13);if(norm(patch,NORM_L2)<2.0)continue;
        Point2f q;double peak=0,rival=0;
        if(!patchPeak(db,patch,p,48,mask,q,peak,rival)||peak<.68||peak-rival<.045)continue;
        // Independently track the target patch back to the original anchor.
        Mat reversePatch=extractPatch(db,q,13);Point2f back;double reverse=0,reverseRival=0;
        if(!patchPeak(da,reversePatch,p,13,baseMask,back,reverse,reverseRival)||reverse-reverseRival<.025)continue;
        Mat otherGray=extractPatch(sb,q,13),scores;matchTemplate(otherGray,grayPatch,scores,TM_CCOEFF_NORMED);
        const double grayCorr=scores.at<float>(0,0);
        if(!sphere_progressive_policy::distinctive(peak,rival,reverse,norm(back-p),grayCorr))continue;
        Point2f u((p.x+.5f)*2-.5f,(p.y+.5f)*2-.5f),v((q.x+.5f)*2-.5f,(q.y+.5f)*2-.5f);
        if(!inside(fullMask,v,12)||u.x<13||u.y<13||u.x>=a.gray.cols-14||u.y>=a.gray.rows-14)continue;
        // Refine in the full registration image, still with actual gradient
        // evidence, and reject an inconsistent high-resolution displacement.
        Mat detail=extractPatch(fa,u,23);Point2f vv;double fine=0,fineRival=0;
        if(!patchPeak(fb,detail,v,5,fullMask,vv,fine,fineRival)||fine<.65||norm(vv-v)>5.)continue;
        Point2f rawB;if(!project(h,vv,rawB))continue;
        if(rawB.x<10||rawB.y<10||rawB.x>=b.gray.cols-11||rawB.y>=b.gray.rows-11)continue;
        auto x=a.full(u),y=b.full(rawB);
        bool distinct=true;for(auto c:out)if(norm(x-c.p)<7||norm(y-c.q)<7){distinct=false;break;}
        if(distinct)out.push_back({x,y,float(std::min(fine,peak))});
    }
    return out;
}
}
