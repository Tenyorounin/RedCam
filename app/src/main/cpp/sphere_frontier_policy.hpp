// A finite, evidence-driven frontier. Only validated cameras become anchors.
// Failed candidates are retried when a new overlapping anchor becomes known.
#pragma once
#include <algorithm>
#include <vector>
namespace sphere_frontier {
struct Stats {std::vector<int> order,checks;int promoted=0;};
template<class Score,class Attempt>
Stats grow(std::vector<int>& state,Score score,Attempt attempt){
    const int n=int(state.size());Stats s;s.checks.assign(n,0);
    std::vector<unsigned char> tested(size_t(n)*n,0);
    std::vector<unsigned char> visited(n,0);
    while(true){
        int pick=-1,bestCount=-1;double bestArea=-1.;std::vector<int> pending;
        for(int i=0;i<n;++i)if(state[i]==1){
            int count=0;double area=0;std::vector<int> fresh;
            for(int j=0;j<n;++j)if(state[j]==2){
                double overlap=score(i,j);if(overlap<=0)continue;
                ++count;area+=overlap;if(!tested[i*n+j])fresh.push_back(j);
            }
            if(fresh.empty()&&visited[i])continue;
            if(count>bestCount||(count==bestCount&&area>bestArea)){
                pick=i;bestCount=count;bestArea=area;pending=std::move(fresh);
            }
        }
        if(pick<0)break;
        visited[pick]=1;s.order.push_back(pick);
        std::sort(pending.begin(),pending.end(),[&](int a,int b){return score(pick,a)>score(pick,b);});
        for(int j:pending){tested[pick*n+j]=1;++s.checks[pick];}
        if(attempt(pick,pending)){state[pick]=2;++s.promoted;}
    }
    return s;
}
}
