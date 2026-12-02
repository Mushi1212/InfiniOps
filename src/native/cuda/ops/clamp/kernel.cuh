#ifndef INFINI_OPS_CUDA_CLAMP_KERNEL_CUH_
#define INFINI_OPS_CUDA_CLAMP_KERNEL_CUH_

#include <cstddef>

#include "native/cuda/caster.cuh"
#include "native/cuda/kernel_commons.cuh"

namespace infini::ops {

template <Device::Type kDev, typename T>
__global__ void ClampScalarKernel(T* __restrict__ out,
                                  const T* __restrict__ input,
                                  const size_t* __restrict__ out_shape,
                                  const size_t* __restrict__ input_shape,
                                  const ptrdiff_t* __restrict__ out_strides,
                                  const ptrdiff_t* __restrict__ input_strides,
                                  size_t output_size, size_t ndim,
                                  bool out_contiguous, bool input_contiguous,
                                  bool has_min, float min_val, bool has_max,
                                  float max_val) {
  size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < output_size) {
    size_t out_idx =
        out_contiguous ? idx : IndexToOffset(idx, ndim, out_shape, out_strides);
    size_t in_idx = input_contiguous
                        ? idx
                        : IndexToOffset(idx, ndim, input_shape, input_strides);
    float v = Caster<kDev>::template Cast<float>(input[in_idx]);
    if (has_min && v < min_val) v = min_val;
    if (has_max && v > max_val) v = max_val;
    out[out_idx] = Caster<kDev>::template Cast<T>(v);
  }
}

template <Device::Type kDev, typename T, typename BoundT>
__global__ void ClampTensorBoundKernel(
    T* __restrict__ out, const T* __restrict__ input,
    const BoundT* __restrict__ min_ptr, const BoundT* __restrict__ max_ptr,
    const size_t* __restrict__ out_shape,
    const size_t* __restrict__ input_shape,
    const ptrdiff_t* __restrict__ out_strides,
    const ptrdiff_t* __restrict__ input_strides, size_t output_size,
    size_t ndim, bool out_contiguous, bool input_contiguous) {
  size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < output_size) {
    size_t out_idx =
        out_contiguous ? idx : IndexToOffset(idx, ndim, out_shape, out_strides);
    size_t in_idx = input_contiguous
                        ? idx
                        : IndexToOffset(idx, ndim, input_shape, input_strides);
    float v = Caster<kDev>::template Cast<float>(input[in_idx]);
    if (min_ptr != nullptr) {
      float lo = Caster<kDev>::template Cast<float>(min_ptr[0]);
      if (v < lo) v = lo;
    }
    if (max_ptr != nullptr) {
      float hi = Caster<kDev>::template Cast<float>(max_ptr[0]);
      if (v > hi) v = hi;
    }
    out[out_idx] = Caster<kDev>::template Cast<T>(v);
  }
}

}  // namespace infini::ops

#endif
