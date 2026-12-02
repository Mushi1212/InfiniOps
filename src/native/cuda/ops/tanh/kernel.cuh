#ifndef INFINI_OPS_CUDA_TANH_KERNEL_CUH_
#define INFINI_OPS_CUDA_TANH_KERNEL_CUH_

#include <cmath>
#include <cstddef>
#include <type_traits>

#include "native/cuda/caster.cuh"
#include "native/cuda/kernel_commons.cuh"

namespace infini::ops {

template <Device::Type kDev, typename T>
__global__ void TanhKernel(T* __restrict__ out, const T* __restrict__ input,
                           const size_t* __restrict__ out_shape,
                           const size_t* __restrict__ input_shape,
                           const ptrdiff_t* __restrict__ out_strides,
                           const ptrdiff_t* __restrict__ input_strides,
                           size_t output_size, size_t ndim, bool out_contiguous,
                           bool input_contiguous) {
  size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < output_size) {
    size_t out_idx =
        out_contiguous ? idx : IndexToOffset(idx, ndim, out_shape, out_strides);
    size_t in_idx = input_contiguous
                        ? idx
                        : IndexToOffset(idx, ndim, input_shape, input_strides);
    if constexpr (std::is_same_v<T, double>) {
      out[out_idx] = tanh(input[in_idx]);
    } else {
      float v = Caster<kDev>::template Cast<float>(input[in_idx]);
      out[out_idx] = Caster<kDev>::template Cast<T>(tanhf(v));
    }
  }
}

}  // namespace infini::ops

#endif
