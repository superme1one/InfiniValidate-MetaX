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
