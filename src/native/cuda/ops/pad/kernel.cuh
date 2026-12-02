#ifndef INFINI_OPS_CUDA_PAD_KERNEL_CUH_
#define INFINI_OPS_CUDA_PAD_KERNEL_CUH_

#include <cstddef>
#include <cstdint>

#include "native/cuda/caster.cuh"
#include "native/cuda/kernel_commons.cuh"

namespace infini::ops {

template <Device::Type kDev, typename T>
__global__ void PadConstantKernel(T* __restrict__ out,
                                  const T* __restrict__ input,
                                  const size_t* __restrict__ out_shape,
                                  const size_t* __restrict__ in_shape,
                                  const ptrdiff_t* __restrict__ out_strides,
                                  const ptrdiff_t* __restrict__ in_strides,
                                  const int64_t* __restrict__ pad_before,
                                  size_t output_size, size_t ndim, T fill_val) {
  size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= output_size) return;

  size_t tmp = idx;
  size_t out_off = 0;
  size_t in_off = 0;
  bool in_bounds = true;
  for (size_t d = ndim; d-- > 0;) {
    size_t coord = tmp % out_shape[d];
    tmp /= out_shape[d];
    out_off += coord * out_strides[d];
    int64_t in_coord = static_cast<int64_t>(coord) - pad_before[d];
    if (in_coord < 0 || in_coord >= static_cast<int64_t>(in_shape[d])) {
      in_bounds = false;
    } else {
      in_off += static_cast<size_t>(in_coord) * in_strides[d];
    }
  }
  out[out_off] = in_bounds ? input[in_off] : fill_val;
}

}  // namespace infini::ops

#endif
