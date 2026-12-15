#include "pair_policy.hpp"
#include <cassert>
#include <iostream>
#include <string>
#include <vector>
struct Buffer{void*base;};
struct Resource{void*stream=nullptr;void*handle=nullptr;bool peer_owned=false;std::vector<Buffer>allocations;};
struct Fake {std::vector<std::string> events;int nth=0,fail=-1,device=-1;int emit(std::string e){events.push_back(e);return ++nth==fail?7:0;}int set(int d){device=d;return emit("set"+std::to_string(d));}int sync(void*){return emit("sync"+std::to_string(device));}int destroy(void*){return emit("destroy"+std::to_string(device));}int free(void*){return emit("free"+std::to_string(device));}int stream_destroy(void*){return emit("stream_destroy"+std::to_string(device));}int disable(int){return emit("disable"+std::to_string(device));}};
int main(){
 using namespace iv_pair_policy;
 assert(eligible(16,2048,3584,true,true,false,1,1,1,false,0));
 for(size_t s:{1,512,2047,2049})assert(!eligible(16,s,3584,true,true,false,1,1,1,false,0));
 assert(!eligible(16,2048,3584,true,true,false,1,2,1,false,0));assert(!eligible(16,2048,3584,true,true,false,1,1,1,true,0));assert(!eligible(16,2048,3584,true,true,true,1,1,1,false,0));
 int keys[29];Cycle c;for(int round=0;round<3;++round)for(int i=0;i<28;++i){assert(c.enter(&keys[i])==size_t(i));c.completed();}assert(c.layers==28&&c.calls==84);
 bool reject=false;try{c.enter(&keys[1]);}catch(...){reject=true;}assert(reject);
 Cycle q;q.enter(&keys[0]);q.completed();reject=false;try{q.enter(&keys[0]);}catch(...){reject=true;}assert(reject);
 for(int f=-1;f<=16;++f){std::array<Resource,2>r;for(auto&x:r){x.stream=&keys[0];x.handle=&keys[1];x.peer_owned=true;x.allocations={Buffer{&keys[2]},Buffer{&keys[3]}};}Fake a;a.fail=f;int rc=close(a,r);assert(a.device==0);for(auto&x:r)assert(!x.stream&&!x.handle&&!x.peer_owned&&x.allocations.empty());assert((rc!=0)==(f>0&&f<=a.nth));assert(a.events[1]=="sync1"&&a.events[3]=="sync0");for(size_t j=0;j<a.events.size();++j)if(a.events[j].find("free")==0)assert(j>3);}
 std::cout<<"{\"eligible_scope\":true,\"three_complete_cycles\":true,\"order_rejections\":true,\"cleanup_failure_positions\":18,\"synchronize_before_release\":true}\n";
}
