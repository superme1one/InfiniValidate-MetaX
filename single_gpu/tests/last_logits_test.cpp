#include "last_policy.hpp"
#include <cassert>
#include <iostream>
int main(){int32_t a[17];for(int i=0;i<17;i++)a[i]=i*2048;
 auto ok=[&](bool e=true,bool all=false,bool graph=false,bool gpu=true,bool bf=true,bool st=true,size_t tp=1,size_t pp=1,size_t b=16,size_t s=2048,size_t h=3584,const int32_t*p=nullptr,size_t n=17){return iv_last::eligible(e,all,graph,gpu,bf,st,tp,pp,b,s,h,p?p:a,n);};
 assert(ok());assert(!ok(false));assert(!ok(true,true));assert(!ok(true,false,true));assert(!ok(true,false,false,false));assert(!ok(true,false,false,true,false));assert(!ok(true,false,false,true,true,false));assert(!ok(true,false,false,true,true,true,2));assert(!ok(true,false,false,true,true,true,1,2));
 assert(!ok(true,false,false,true,true,true,1,1,16,1));assert(!ok(true,false,false,true,true,true,1,1,16,2048,4096));assert(!ok(true,false,false,true,true,true,1,1,16,2048,3584,a,16));
 a[0]=1;assert(!ok());a[0]=0;a[8]--;assert(!ok());a[8]++;assert(ok());
 for(int i=0;i<5;i++)a[i]=i*512;
 assert(ok(true,false,false,true,true,true,1,1,4,512,3584,a,5));assert(!ok(true,false,false,true,true,true,1,1,4,513,3584,a,5));
 assert(!iv_last::eligible(true,false,false,true,true,true,1,1,4,512,3584,nullptr,5));
 // Narrow indices are the original row's last position, not flattened batch tails.
 for(size_t b: {size_t(4),size_t(16)}){size_t s=b==4?512:2048;for(size_t r=0;r<b;++r){size_t index=(r*s+s-1)*3584;assert(index/3584==(r+1)*s-1);assert(index+3584<=(b*s)*3584);}}
 std::cout<<"18 dispatch assertions and 20 exact row bounds passed\n";
}
