#pragma once
#include "pair_policy.hpp"
#include <infinicore/context/context.hpp>
#include <mcblas/mcblas.h>
#include <mcr/mc_runtime_api.h>
#include <dlfcn.h>
#include <array>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <vector>
namespace infinilm::quantization {
__attribute__((visibility("hidden"))) infinicore::Tensor iv_pair_packed_gate(const BaseQuantization*,const infinicore::Tensor&);
}
namespace {
using namespace iv_pair_policy;
using Tensor=infinicore::Tensor;
std::atomic<unsigned long long> iv_pair_calls{0},iv_pair_fallback{0},iv_pair_layers{0},iv_pair_mirror_bytes{0},iv_pair_cleanup_status{0},iv_pair_checks{0};
std::mutex iv_pair_mutex;
std::string iv_pair_error;
struct PairApi {
 void *rt=nullptr,*bl=nullptr,*sw=nullptr;
 decltype(&mcSetDevice) set;decltype(&mcGetDevice) get;decltype(&mcGetDeviceCount) count;decltype(&mcDeviceGetPCIBusId) pci;
 decltype(&mcDeviceEnablePeerAccess) enable;decltype(&mcDeviceDisablePeerAccess) disable;
 using Malloc=mcError_t(*)(void**,size_t);decltype(static_cast<Malloc>(&mcMalloc)) malloc;decltype(&mcFree) free;decltype(&mcMemset) memset;decltype(&mcMemcpy) copy;decltype(&mcMemcpyPeerAsync) peer;
 decltype(&mcStreamCreate) stream_create;decltype(&mcStreamDestroy) stream_destroy;decltype(&mcStreamSynchronize) sync;
 using Gemm=mcblasStatus_t(*)(mcblasHandle_t,mcblasOperation_t,mcblasOperation_t,int,int,int,const void*,const void*,macaDataType,int,long long,const void*,macaDataType,int,long long,const void*,void*,macaDataType,int,long long,int,mcblasComputeType_t,mcblasGemmAlgo_t);
 decltype(&mcblasCreate) create;decltype(&mcblasDestroy) destroy;decltype(&mcblasSetStream) set_stream;decltype(static_cast<Gemm>(&mcblasGemmStridedBatchedEx)) gemm;
 using Swi=int(*)(void*,uint64_t,const void*,uint64_t,unsigned,void*);Swi swiglu;
 template<class T>static T symbol(void* lib,const char* name,const char* path){auto p=::dlsym(lib,name);Dl_info info{};if(!p||!::dladdr(p,&info)||std::strcmp(info.dli_fname,path))throw std::runtime_error(std::string("pair provider ")+name);return reinterpret_cast<T>(p);}
 static void* library(const char* path){auto p=::dlopen(path,RTLD_NOW|RTLD_LOCAL);if(!p)throw std::runtime_error(std::string("pair dlopen ")+path);return p;}
 PairApi(){
  static_assert(MACA_R_16BF==14&&MCBLAS_COMPUTE_32F==68&&MCBLAS_GEMM_DEFAULT_TENSOR_OP==99);
  const char *rp=std::getenv("IV_MCRUNTIME_SO");
  const char *bp=std::getenv("IV_MCBLAS_SO");
  const char *sp=std::getenv("IV_CHAIN_SO");
  if (!rp || !bp || !sp || *rp!='/' || *bp!='/' || *sp!='/')
    throw std::runtime_error("expected absolute paths to all three libraries");
  try {rt=library(rp);bl=library(bp);sw=library(sp);
#define IV_RT(member,name) member=symbol<decltype(member)>(rt,#name,rp)
   IV_RT(set,mcSetDevice);IV_RT(get,mcGetDevice);IV_RT(count,mcGetDeviceCount);IV_RT(pci,mcDeviceGetPCIBusId);
   IV_RT(enable,mcDeviceEnablePeerAccess);IV_RT(disable,mcDeviceDisablePeerAccess);IV_RT(malloc,mcMalloc);IV_RT(free,mcFree);IV_RT(memset,mcMemset);IV_RT(copy,mcMemcpy);IV_RT(peer,mcMemcpyPeerAsync);IV_RT(stream_create,mcStreamCreate);IV_RT(stream_destroy,mcStreamDestroy);IV_RT(sync,mcStreamSynchronize);
#undef IV_RT
#define IV_BL(member,name) member=symbol<decltype(member)>(bl,#name,bp)
   IV_BL(create,mcblasCreate);IV_BL(destroy,mcblasDestroy);IV_BL(set_stream,mcblasSetStream);IV_BL(gemm,mcblasGemmStridedBatchedEx);
#undef IV_BL
   swiglu=symbol<Swi>(sw,"iv_chain_swiglu",sp);
  }catch(...){unload();throw;}
 }
 void unload()noexcept {if(sw)::dlclose(sw);if(bl)::dlclose(bl);if(rt)::dlclose(rt);sw=bl=rt=nullptr;}
 ~PairApi(){unload();}
 PairApi(const PairApi&)=delete;
};
void pair_ok(int status,const char* op){if(status)throw std::runtime_error(std::string(op)+":"+std::to_string(status));}
struct PairBuffer{void*base;size_t bytes;unsigned char* data()const{return static_cast<unsigned char*>(base)+GUARD;}};
struct PairResource{mcStream_t stream=nullptr;mcblasHandle_t handle=nullptr;std::vector<PairBuffer> allocations;bool peer_owned=false;};
struct PairWeights {const void*key;Tensor original,gate,down;unsigned char* mirror_gate;unsigned char* mirror_down;};
struct PairOwner {
 PairApi a;std::array<PairResource,2> r;std::vector<PairWeights> weights;Cycle cycle;
 unsigned char *g[2]{},*s[2]{},*x1=nullptr,*y1=nullptr;bool closed=false,poisoned=false;
 PairOwner(){
  try {int n=-1,dev=-1;pair_ok(a.count(&n),"count");pair_ok(a.get(&dev),"get");if(n!=2||dev!=0)throw std::runtime_error("pair visible/initial device");
   const char* buses[]={std::getenv("IV_PRIMARY_PCI"), std::getenv("IV_PEER_PCI")};
   if (!buses[0] || !buses[1] || !*buses[0] || !*buses[1] || !std::strcmp(buses[0],buses[1]))
    throw std::runtime_error("expected two distinct PCI IDs");
   for(int d=0;d<2;++d){char b[64]{};pair_ok(a.pci(b,64,d),"pci");if(std::strcmp(b,buses[d]))throw std::runtime_error("pair PCI");pair_ok(a.set(d),"set");
    int rc=a.enable(1-d,0);if(rc==mcSuccess)r[d].peer_owned=true;else if(rc!=mcErrorPeerAccessAlreadyEnabled)pair_ok(rc,"enable");
    pair_ok(a.stream_create(&r[d].stream),"stream_create");pair_ok(a.create(&r[d].handle),"create");pair_ok(a.set_stream(r[d].handle,r[d].stream),"set_stream");
    size_t n=d?PEER_ROWS:PRIMARY_ROWS;g[d]=allocate(d,n*2*I*2);s[d]=allocate(d,n*I*2);
   }
   x1=allocate(1,PEER_ROWS*H*2);y1=allocate(1,PEER_ROWS*H*2);pair_ok(a.set(0),"restore");
  }catch(...){close();throw;}
 }
 unsigned char* allocate(int d,size_t bytes){pair_ok(a.set(d),"alloc_set");void*p=nullptr;pair_ok(a.malloc(&p,bytes+2*GUARD),"malloc");try{r[d].allocations.push_back({p,bytes});}catch(...){a.free(p);throw;}pair_ok(a.memset(p,0xa5,GUARD),"guard1");pair_ok(a.memset(static_cast<unsigned char*>(p)+GUARD+bytes,0xa5,GUARD),"guard2");return static_cast<unsigned char*>(p)+GUARD;}
 int close()noexcept {if(closed)return 0;int rc=iv_pair_policy::close(a,r);weights.clear();closed=true;iv_pair_cleanup_status.store(rc);return rc;}
 ~PairOwner(){close();}
 PairWeights& layer(const void*key,const Tensor& original,const Tensor& gate,const Tensor& down){
  size_t i=cycle.enter(key);
  if(i==weights.size()){
   if(i>=28)throw std::runtime_error("too many pair weights");
   auto pg=allocate(1,GATE_BYTES),pd=allocate(1,DOWN_BYTES);
   pair_ok(a.peer(pg,1,gate->data(),0,GATE_BYTES,r[1].stream),"gate_mirror");pair_ok(a.peer(pd,1,down->data(),0,DOWN_BYTES,r[1].stream),"down_mirror");pair_ok(a.sync(r[1].stream),"weight_sync");
   weights.push_back({key,original,gate,down,pg,pd});iv_pair_layers.store(weights.size());iv_pair_mirror_bytes.fetch_add(GATE_BYTES+DOWN_BYTES);
  }
  auto& w=weights.at(i);if(w.key!=key||w.original->data()!=original->data()||w.gate->data()!=gate->data()||w.down->data()!=down->data())throw std::runtime_error("pair changed/reloaded weights");return w;
 }
 void check(){
  unsigned char host[2*GUARD];
  for(int d=0;d<2;++d){pair_ok(a.set(d),"check_set");pair_ok(a.sync(r[d].stream),"check_sync");for(const auto& b:r[d].allocations){pair_ok(a.copy(host,b.base,GUARD,mcMemcpyDeviceToHost),"guard_read1");pair_ok(a.copy(host+GUARD,b.data()+b.bytes,GUARD,mcMemcpyDeviceToHost),"guard_read2");for(auto v:host)if(v!=0xa5)throw std::runtime_error("pair buffer guard");}}
  pair_ok(a.set(0),"check_restore");++iv_pair_checks;
 }
 Tensor forward(const void*key,const Tensor& input,const Tensor& original,const Tensor& gate,const Tensor& down){
  if(closed||poisoned)throw std::runtime_error("closed/failed pair owner");
  // Tensor/Runtime producers remain alive, and complete before the foreign streams consume.
  int initial=-1;pair_ok(a.get(&initial),"get_forward");if(initial!=0)throw std::runtime_error("pair forward initial device");
  infinicore::context::syncStream();
  auto output=Tensor::empty(input->shape(),input->dtype(),input->device());
  try {
  auto& w=layer(key,original,gate,down);float alpha=1,beta=0;
  pair_ok(a.set(1),"set_peer");pair_ok(a.peer(x1,1,input->data()+PRIMARY_ROWS*H*2,0,PEER_ROWS*H*2,r[1].stream),"input_peer");
  for(int d=1;d>=0;--d){size_t n=d?PEER_ROWS:PRIMARY_ROWS;pair_ok(a.set(d),"set_compute");const void* aweight=d?static_cast<const void*>(w.mirror_gate):w.gate->data();const void* dweight=d?static_cast<const void*>(w.mirror_down):w.down->data();const void* x=d?static_cast<const void*>(x1):input->data();void* y=d?static_cast<void*>(y1):output->data();
   pair_ok(a.gemm(r[d].handle,MCBLAS_OP_N,MCBLAS_OP_N,2*I,n,H,&alpha,aweight,MACA_R_16BF,2*I,0,x,MACA_R_16BF,H,0,&beta,g[d],MACA_R_16BF,2*I,0,1,MCBLAS_COMPUTE_32F,MCBLAS_GEMM_DEFAULT_TENSOR_OP),"gateup");
   pair_ok(a.swiglu(s[d],n*I*2,g[d],n*2*I*2,unsigned(n),r[d].stream),"swiglu");
   pair_ok(a.gemm(r[d].handle,MCBLAS_OP_T,MCBLAS_OP_N,H,n,I,&alpha,dweight,MACA_R_16BF,I,0,s[d],MACA_R_16BF,I,0,&beta,y,MACA_R_16BF,H,0,1,MCBLAS_COMPUTE_32F,MCBLAS_GEMM_DEFAULT_TENSOR_OP),"down");
  }
  pair_ok(a.set(1),"set_output");pair_ok(a.peer(output->data()+PRIMARY_ROWS*H*2,0,y1,1,PEER_ROWS*H*2,r[1].stream),"output_peer");pair_ok(a.sync(r[1].stream),"complete_peer");pair_ok(a.set(0),"restore_output");pair_ok(a.sync(r[0].stream),"complete_local");cycle.completed();++iv_pair_calls;return output;
  }catch(...){poisoned=true;close();throw;} // Synchronize before local Runtime output can be destroyed.
 }
};
std::unique_ptr<PairOwner> iv_pair_owner;
bool iv_pair_enabled(){const char*f=std::getenv("IV_PAIR_MLP");if(!f)return false;if(std::strcmp(f,"1"))throw std::runtime_error("pair flag must be1 or absent");return true;}
Tensor iv_pair_try(const void* key,const Tensor& input,const infinilm::layers::linear::GateUpParallelLinear& gate,const infinilm::layers::linear::RowParallelLinear& down,bool bias){
 if(!iv_pair_enabled())return {};
 const auto& rank=infinilm::global_state::get_tensor_model_parallel_rank_info();
 if(input->ndim()!=3||!eligible(input->size(0),input->size(1),input->size(2),input->dtype()==infinicore::DataType::BF16,input->is_contiguous(),bias||gate.has_gate_bias()||gate.has_up_bias()||down.has_bias(),gate.alpha()*down.alpha(),rank.tp_size,rank.pp_size,infinicore::context::isGraphRecording(),input->device().getType()==infinicore::Device::Type::METAX?int(input->device().getIndex()):-1)){++iv_pair_fallback;return {};}
 std::unique_lock<std::mutex> lock(iv_pair_mutex,std::try_to_lock);if(!lock.owns_lock())throw std::runtime_error("concurrent pair forward");
 if(!iv_pair_owner)throw std::runtime_error("pair session not explicitly open");
 try {auto original=gate.weight();auto packed=infinilm::quantization::iv_pair_packed_gate(gate.get_quantization().get(),original);auto d=down.weight();
  auto valid=[](const Tensor&t,size_t a,size_t b){return t&&t->dtype()==infinicore::DataType::BF16&&t->is_contiguous()&&t->shape()==infinicore::Shape{a,b}&&t->device()==infinicore::Device(infinicore::Device::Type::METAX,0);};
  if(!valid(original,2*I,H)||!valid(packed,H,2*I)||!valid(d,H,I)||gate.alpha()!=1.0f||down.alpha()!=1.0f)throw std::runtime_error("pair exact loaded layout");
  return iv_pair_owner->forward(key,input,original,packed,d);
 }catch(...){iv_pair_owner->poisoned=true;iv_pair_owner->close();throw;}
}
}
extern "C" int iv_pair_open(){std::lock_guard<std::mutex> lock(iv_pair_mutex);try{if(!iv_pair_enabled()||iv_pair_owner)throw std::runtime_error("pair open scope");iv_pair_owner=std::make_unique<PairOwner>();return 0;}catch(const std::exception&e){iv_pair_error=e.what();return 1;}}
extern "C" int iv_pair_close(){std::lock_guard<std::mutex> lock(iv_pair_mutex);if(!iv_pair_owner)return 0;int rc=iv_pair_owner->close();iv_pair_owner.reset();return rc;}
extern "C" int iv_pair_check(){std::lock_guard<std::mutex> lock(iv_pair_mutex);try{if(!iv_pair_owner)throw std::runtime_error("no pair owner");iv_pair_owner->check();return 0;}catch(const std::exception&e){iv_pair_error=e.what();if(iv_pair_owner)iv_pair_owner->close();return 1;}}
extern "C" const char* iv_pair_last_error(){return iv_pair_error.c_str();}
extern "C" unsigned long long iv_pair_stat(unsigned i){switch(i){case 0:return iv_pair_calls;case 1:return iv_pair_fallback;case 2:return iv_pair_layers;case 3:return iv_pair_mirror_bytes;case 4:return iv_pair_cleanup_status;case 5:return bool(iv_pair_owner);case 6:return iv_pair_checks;default:return ~0ULL;}}
