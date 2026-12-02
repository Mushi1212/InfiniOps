#ifndef INFINI_OPS_CUDA_SOFTPLUS_KERNEL_CUH_
#define INFINI_OPS_CUDA_SOFTPLUS_KERNEL_CUH_

#include <cmath>
#include <cstddef>
#include <type_traits>

#include "native/cuda/caster.cuh"
#include "native/cuda/kernel_commons.cuh"

namespace infini::ops {

template <Device::Type kDev, typename T>
__global__ void SoftplusKernel(T* __restrict__ out, const T* __restrict__ input,
                               const size_t* __restrict__ out_shape,
                               const size_t* __restrict__ input_shape,
                               const ptrdiff_t* __restrict__ out_strides,
                               const ptrdiff_t* __restrict__ input_strides,
                               size_t output_size, size_t ndim,
                               bool out_contiguous, bool input_contiguous,
                               double beta, double threshold) {
  size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < output_size) {
    size_t out_idx =
        out_contiguous ? idx : IndexToOffset(idx, ndim, out_shape, out_strides);
    size_t in_idx = input_contiguous
                        ? idx
                        : IndexToOffset(idx, ndim, input_shape, input_strides);
    if constexpr (std::is_same_v<T, double>) {
      double x = input[in_idx];
      double bx = beta * x;
      out[out_idx] = (bx > threshold) ? x : (log1p(exp(bx)) / beta);
    } else {
      float x = Caster<kDev>::template Cast<float>(input[in_idx]);
      float b = static_cast<float>(beta);
      float bx = b * x;
      float y =
          (bx > static_cast<float>(threshold)) ? x : (log1pf(expf(bx)) / b);
      out[out_idx] = Caster<kDev>::template Cast<T>(y);
    }
  }
}

}  // namespace infini::ops

#endif
