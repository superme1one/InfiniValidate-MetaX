
#include <atomic>
namespace {
std::atomic<unsigned long long> iv_swiglu_fast{0};
struct alignas(16) IVPack {cuda_bfloat16 val[8];};
INFINIOP_METAX_KERNEL ivSwiGLURows(cuda_bfloat16* out,const cuda_bfloat16* up,const cuda_bfloat16* gate){
 const size_t pack=blockIdx.x*blockDim.x+threadIdx.x;
 if(pack>=18944/8)return;
 const size_t row=blockIdx.y,col=pack*8;
 const IVPack a=*reinterpret_cast<const IVPack*>(up+row*37888+col);
 const IVPack b=*reinterpret_cast<const IVPack*>(gate+row*37888+col);
 IVPack y;
 #pragma unroll
 for(int k=0;k<8;++k){
  cuda_bfloat16 gate=b.val[k],up=a.val[k],sig=sigmoid(gate);
  float gatef=__bfloat162float(gate),sigf=__bfloat162float(sig),upf=__bfloat162float(up);
  y.val[k]=__float2bfloat16_rn(__fmul_rn(__fmul_rn(gatef,sigf),upf));
 }
 *reinterpret_cast<IVPack*>(out+row*18944+col)=y;
}
bool ivSwiGLUEligible(const op::swiglu_cuda::SwiGLUCudaInfo& info,void* out,const void* up,const void* gate){
 if(info.batch!=16 || info.seq_len!=2048 || info.hidden_dim!=18944 || info.length!=16ull*2048*18944)return false;
 if(info.c_strides_0!=2048*18944 || info.c_strides_1!=18944 || info.c_strides_2!=1)return false;
 if(info.a_strides_0!=2048*37888 || info.a_strides_1!=37888 || info.a_strides_2!=1)return false;
 if(info.b_strides_0!=2048*37888 || info.b_strides_1!=37888 || info.b_strides_2!=1)return false;
 const uintptr_t o=reinterpret_cast<uintptr_t>(out),a=reinterpret_cast<uintptr_t>(up),b=reinterpret_cast<uintptr_t>(gate);
 const size_t output_bytes=16ull*2048*18944*2,input_span=((16ull*2048-1)*37888+18944)*2;
 if(!o||!a||!b||((o|a|b)&15)||o>UINTPTR_MAX-output_bytes||a>UINTPTR_MAX-input_span||b>UINTPTR_MAX-input_span)return false;
 if(!(o+output_bytes<=a || a+input_span<=o) || !(o+output_bytes<=b || b+input_span<=o))return false;
 return true;
}
}
extern "C" unsigned long long iv_swiglu_rows_calls(){return iv_swiglu_fast.load();}
