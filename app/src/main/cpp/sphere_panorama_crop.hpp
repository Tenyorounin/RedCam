#pragma once
#include <algorithm>
#include <cstdint>
#include <vector>

namespace panorama_crop {
struct Crop {
    int x=0,y=0,width=0,height=0;
    std::int64_t area() const { return std::int64_t(width)*height; }
};

// Largest covered wide rectangle containing the horizon and all solved camera
// center longitudes. The chart is periodic, so a sweep across +/-180 degrees
// is one interval rather than two. O(width*height), O(width) extra memory.
template<class Covered>
Crop find(int width,int height,int horizon,const std::vector<int>& centers,Covered covered,bool periodic=true,const std::vector<int>& centerRows={},bool wideOnly=true) {
    Crop best;
    if(width<2||height<1||horizon<0||horizon>=height||centers.empty())return best;
    // Imported photos can form a grid or diagonal rather than a level sweep.
    // Require every solved centre in both dimensions and allow any aspect.
    if(!centerRows.empty()&&centerRows.size()!=centers.size())return best;
    int requiredTop=horizon,requiredBottom=horizon;
    if(!centerRows.empty()){
        requiredTop=*std::min_element(centerRows.begin(),centerRows.end());
        requiredBottom=*std::max_element(centerRows.begin(),centerRows.end());
        if(requiredTop<0||requiredBottom>=height)return best;
    }
    std::vector<int> required(width,0);
    for(int x:centers) {
        if(x<0||x>=width)return best;
        ++required[x];
    }
    const int columns=periodic?2*width:width;
    std::vector<int> prefix(columns+1,0),hist(columns,0),stack;
    stack.reserve(columns);
    for(int x=0;x<columns;++x)prefix[x+1]=prefix[x]+required[x%width];
    for(int y=0;y<height;++y) {
        for(int x=0;x<width;++x) {
            hist[x]=covered(x,y)?hist[x]+1:0;
            if(periodic)hist[x+width]=hist[x];
        }
        if(y<requiredBottom)continue;
        stack.clear();
        for(int x=0;x<=columns;++x) {
            const int h=x<columns?hist[x]:0;
            while(!stack.empty()&&hist[stack.back()]>h) {
                const int H=hist[stack.back()];stack.pop_back();
                const int left=stack.empty()?0:stack.back()+1;
                const int w=std::min(width,x-left);
                if(w<2||y-H+1>requiredTop)continue;
                const int start=w==width?0:left%width;
                if(prefix[start+w]-prefix[start]!=static_cast<int>(centers.size()))continue;
                const int ch=wideOnly?std::min(H,w-1):H;
                if(ch<requiredBottom-requiredTop+1)continue;
                // Fit the widest valid aspect while keeping the horizon inside.
                const int minTop=std::max(y-H+1,requiredBottom-ch+1);
                const int maxTop=std::min(y-ch+1,requiredTop);
                if(minTop>maxTop)continue;
                const int top=std::clamp(requiredTop+(requiredBottom-requiredTop)/2-ch/2,minTop,maxTop);
                Crop c{start,top,w,ch};
                if(c.area()>best.area()||(c.area()==best.area()&&c.width>best.width))best=c;
            }
            if(x<columns)stack.push_back(x);
        }
    }
    return best;
}
}
