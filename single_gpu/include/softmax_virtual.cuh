// 128 physical threads retain the original 1024 logical partials and warp folds.
template<unsigned THREADS,typename Tdata,typename Tcompute>
INFINIOP_METAX_KERNEL ivCausalSoftmaxVirtual(Tdata* y_,const Tdata* x_,size_t batch,size_t height,size_t width,ptrdiff_t ysb,ptrdiff_t ysh,ptrdiff_t xsb,ptrdiff_t xsh) {
    static_assert(THREADS==128);
    constexpr int W=CUB_PTX_WARP_THREADS;
    static_assert(W==32 || W==64);
    constexpr int PHYSICAL_WARPS=THREADS/W;
    constexpr int LOGICAL_WARPS=1024/W;
    constexpr int GROUPS=1024/THREADS;
    using WarpMax=cub::WarpReduce<Tdata,W>;
    using WarpSum=cub::WarpReduce<Tcompute,W>;
    __shared__ typename WarpMax::TempStorage max_temp[PHYSICAL_WARPS];
    __shared__ typename WarpSum::TempStorage sum_temp[PHYSICAL_WARPS];
    __shared__ Tdata max_parts[LOGICAL_WARPS];
    __shared__ Tcompute sum_parts[LOGICAL_WARPS];
    __shared__ Tdata maximum;
    __shared__ Tcompute total;
    Tdata* y=y_+blockIdx.y*ysb+blockIdx.x*ysh;
    const Tdata* x=x_+blockIdx.y*xsb+blockIdx.x*xsh;
    const unsigned warp=threadIdx.x/W,lane=threadIdx.x%W;
    const size_t valid=width-height+1+blockIdx.x;
    #pragma unroll
    for(int g=0;g<GROUPS;++g) {
        const size_t logical=threadIdx.x+g*THREADS;
        Tdata m=x[0];
        for(size_t i=logical;i<valid;i+=1024) m=cub::Max()(m,x[i]);
        Tdata aggregate=WarpMax(max_temp[warp]).Reduce(m,cub::Max());
        if(lane==0) max_parts[g*PHYSICAL_WARPS+warp]=aggregate;
    }
    __syncthreads();
    if(threadIdx.x==0) {
        Tdata v=max_parts[0];
        #pragma unroll
        for(int i=1;i<LOGICAL_WARPS;++i) v=cub::Max()(v,max_parts[i]);
        maximum=v;
    }
    __syncthreads();
    Tdata numerator[2*GROUPS];
    #pragma unroll
    for(int g=0;g<GROUPS;++g) {
        const size_t col=threadIdx.x+g*THREADS;
        numerator[g]=col<valid ? hexp(x[col]-maximum) : Tdata(0);
        numerator[g+GROUPS]=col+1024<valid ? hexp(x[col+1024]-maximum) : Tdata(0);
    }
    __syncthreads();
    #pragma unroll
    for(int g=0;g<GROUPS;++g) {
        Tcompute partial=0;
        partial+=Tcompute(numerator[g]);
        partial+=Tcompute(numerator[g+GROUPS]);
        Tcompute aggregate=WarpSum(sum_temp[warp]).Sum(partial);
        if(lane==0) sum_parts[g*PHYSICAL_WARPS+warp]=aggregate;
    }
    __syncthreads();
    if(threadIdx.x==0) {
        Tcompute v=sum_parts[0];
        #pragma unroll
        for(int i=1;i<LOGICAL_WARPS;++i) v+=sum_parts[i];
        total=v;
    }
    __syncthreads();
    #pragma unroll
    for(int g=0;g<2*GROUPS;++g) {
        const size_t col=threadIdx.x+g*THREADS;
        Tdata v=numerator[g];
        v/=Tdata(total);
        y[col]=v;
    }
}
