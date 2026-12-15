#ifndef __DIV_CUDA_H__
#define __DIV_CUDA_H__

namespace op::div::cuda {
struct DivOp {
    static constexpr size_t num_inputs = 2;

    template <typename T>
    __device__ __forceinline__ T operator()(
        const T &lhs,
        const T &rhs) const {
        if constexpr (std::is_same_v<T, half>) {
            return __float2half(__half2float(lhs) / __half2float(rhs));
        } else if constexpr (std::is_same_v<T, cuda_bfloat16>) {
            return __float2bfloat16(
                __bfloat162float(lhs) / __bfloat162float(rhs));
        } else {
            return lhs / rhs;
        }
    }
};
} // namespace op::div::cuda

#endif
