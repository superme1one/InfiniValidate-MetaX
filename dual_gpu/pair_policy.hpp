#pragma once
#include <array>
#include <cstddef>
#include <stdexcept>
namespace iv_pair_policy {
constexpr size_t H=3584,I=18944,B=16,S=2048,ROWS=B*S/2,GUARD=256;
constexpr size_t GATE_BYTES=H*2*I*2,DOWN_BYTES=H*I*2,MIRROR_BYTES=28*(GATE_BYTES+DOWN_BYTES);
static_assert(ROWS==16384 && MIRROR_BYTES==11406409728ULL);
constexpr size_t PRIMARY_ROWS=17408,PEER_ROWS=15360;
static_assert(PRIMARY_ROWS+PEER_ROWS==B*S && PRIMARY_ROWS%256==0 && PEER_ROWS%256==0);
inline bool eligible(size_t b,size_t s,size_t h,bool bf16,bool contiguous,bool bias,float alpha,int tp,int pp,bool graph,int device) {
 return b==B&&s==S&&h==H&&bf16&&contiguous&&!bias&&alpha==1.0f&&tp==1&&pp==1&&!graph&&device==0;
}
struct Cycle {
 std::array<const void*,28> keys{};size_t calls=0,layers=0;
 size_t enter(const void* key) {
  if(!key)throw std::runtime_error("null MLP identity");
  size_t i=calls%28;
  if(i==layers) {if(layers==28)throw std::runtime_error("MLP layer overflow");for(size_t j=0;j<layers;++j)if(keys[j]==key)throw std::runtime_error("duplicate MLP layer");keys[layers++]=key;}
  else if(keys[i]!=key)throw std::runtime_error("changed MLP layer order");
  return i;
 }
 void completed(){++calls;}
};
// The actual backend and the CPU fake use this same cleanup order.
template<class Api,class Resources> int close(Api& a,Resources& r) noexcept {
 int error=0;auto record=[&](int code){if(code&&!error)error=code;};
 for(int d=1;d>=0;--d){record(a.set(d));if(r[d].stream)record(a.sync(r[d].stream));}
 for(int d=1;d>=0;--d){record(a.set(d));auto& x=r[d];
  if(x.handle){record(a.destroy(x.handle));x.handle=nullptr;}
  for(auto it=x.allocations.rbegin();it!=x.allocations.rend();++it)record(a.free(it->base));x.allocations.clear();
  if(x.stream){record(a.stream_destroy(x.stream));x.stream=nullptr;}
  if(x.peer_owned){record(a.disable(1-d));x.peer_owned=false;}
 }
 record(a.set(0));return error;
}
}
