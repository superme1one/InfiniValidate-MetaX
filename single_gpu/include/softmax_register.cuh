// Private exact-shape BF16 experiment. Original1024-thread reduction topology retained.
template<unsigned BLOCK_SIZE,typename Tdata,typename Tcompute>
INFINIOP_METAX_KERNEL ivCausalSoftmaxRegister(Tdata* y_,const Tdata* x_,size_t batch,size_t height,size_t width,ptrdiff_t ysb,ptrdiff_t ysh,ptrdiff_t xsb,ptrdiff_t xsh) {
    static_assert(BLOCK_SIZE==1024);
    Tdata* y=y_+blockIdx.y*ysb+blockIdx.x*ysh;
    const Tdata* x=x_+blockIdx.y*xsb+blockIdx.x*xsh;
    __shared__ Tdata maximum;
    Tdata m=op::common_cuda::reduce_op::max<BLOCK_SIZE,Tdata>(x,width-height+1+blockIdx.x);
    if(threadIdx.x==0) maximum=m;
    __syncthreads();
    // At most two entries per thread for the only supported widths512/2048.
    Tdata numerator[2];
    for(size_t col=threadIdx.x;col<width;col+=BLOCK_SIZE) {
        size_t i=col/BLOCK_SIZE;
        if(width+blockIdx.x>=col+height) numerator[i]=hexp(x[col]-maximum);
        else numerator[i]=Tdata(0);
    }
    __syncthreads();
    Tcompute partial=0;
    for(size_t col=threadIdx.x;col<width;col+=BLOCK_SIZE) partial+=Tcompute(numerator[col/BLOCK_SIZE]);
    using BlockReduce=cub::BlockReduce<Tcompute,BLOCK_SIZE>;
    __shared__ typename BlockReduce::TempStorage temp_storage;
    Tcompute sum0=BlockReduce(temp_storage).Sum(partial);
    __shared__ Tcompute total;
    if(threadIdx.x==0) total=sum0;
    __syncthreads();
    for(size_t col=threadIdx.x;col<width;col+=BLOCK_SIZE) {
        Tdata v=numerator[col/BLOCK_SIZE];
        v/=Tdata(total);
        y[col]=v;
    }
}
