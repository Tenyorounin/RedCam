// Extend a verified chart without moving its established cameras.
#pragma once
#include "sphere_ring_calibration.hpp"
namespace sphere_assembly {
using namespace cv;
struct Attachment {int promoted=0,tested=0,relativeRejected=0,poseRejected=0,proposals=0,disagreement=0,singleWeak=0,holdoutRejected=0;};
inline Attachment attach(std::vector<sphere_ring::View>& views,std::vector<int>& priority,
                         const std::vector<sphere_ring::Pair>& input,int only=-1){
    using namespace sphere_ring;
    Attachment stats;std::vector<Pair> pairs;
    for(auto p:input)if(p.a>=0&&p.b>=0&&p.a<int(views.size())&&p.b<int(views.size())&&p.a!=p.b)
        pairs.push_back(deduplicate(std::move(p)));
    // At most N promotions. Always grow the candidate with the most
    // independent, already registered neighbors. Unverified sensor-only
    // sources cannot serve as anchors until their own alignment is proven.
    for(size_t step=0;step<views.size();++step){
        struct Proposal {int anchor;Matx33d R;Relative edge;};
        int pick=-1,bestCount=0;double bestQuality=0;Matx33d bestR;
        for(int i=0;i<int(views.size());++i)if(priority[i]==1&&(only<0||i==only)){
            std::vector<Proposal> proposals;
            for(auto p:pairs){
                int j=p.a==i?p.b:p.b==i?p.a:-1;
                if(j<0||priority[j]!=2)continue;
                if(p.a==i){std::swap(p.a,p.b);for(auto& t:p.points)std::swap(t.first,t.second);}
                Relative e;++stats.tested;
                if(!fitRelative(views[j],views[i],p,1.,1.,e)){++stats.relativeRejected;continue;}
                auto R=views[j].R*e.Q;
                if(rotationDistance(R,views[i].R)>12.){++stats.poseRejected;continue;}
                proposals.push_back({j,R,std::move(e)});++stats.proposals;
            }
            for(auto& p:proposals){
                int count=0;double quality=0;Matx33d sum=Matx33d::zeros();
                for(auto& q:proposals)if(rotationDistance(p.R,q.R)<1.3){
                    ++count;double w=weight(q.edge);sum+=w*q.R;quality+=w;
                }
                if(count*2<=int(proposals.size())||!count){++stats.disagreement;continue;}
                // One exceptionally strong overlap is sufficient; weaker
                // matches require independent agreement from two neighbors.
                if(count==1&&(p.edge.support<30||p.edge.held<9||p.edge.error>.45)){++stats.singleWeak;continue;}
                auto R=rotation(sum);bool safe=true;int improved=0;
                for(auto& q:proposals){
                    std::vector<double> before,after;
                    for(auto t:q.edge.validation){
                        auto a=views[q.anchor].R*t.first;
                        before.push_back(angle(a,views[i].R*t.second));
                        after.push_back(angle(a,R*t.second));
                    }
                    double b=quantile(before,.5),a=quantile(after,.5);
                    if(a>.9||a>b+.12||quantile(after,.8)>quantile(before,.8)+.22){safe=false;break;}
                    if(a<b*.85||a<.35)++improved;
                }
                if(!safe||!improved){++stats.holdoutRejected;continue;}
                if(count>bestCount||(count==bestCount&&quality>bestQuality)){
                    pick=i;bestCount=count;bestQuality=quality;bestR=R;
                }
            }
        }
        if(pick<0)break;
        views[pick].R=bestR;priority[pick]=2;++stats.promoted;
    }
    return stats;
}
}
