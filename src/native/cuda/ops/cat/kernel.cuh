#ifndef INFINI_OPS_CUDA_CAT_KERNEL_CUH_
#define INFINI_OPS_CUDA_CAT_KERNEL_CUH_

#include <cstddef>

#include "native/cuda/kernel_commons.cuh"

namespace infini::ops {

template <typename T>
__global__ void CatCopySliceKernel(T* __restrict__ out,
                                   const T* __restrict__ in,
                                   const size_t* __restrict__ in_shape,
                                   const ptrdiff_t* __restrict__ out_strides,
                                   const ptrdiff_t* __restrict__ in_strides,
                                   size_t numel, size_t ndim, size_t cat_dim,
                                   size_t cat_offset) {
  size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= numel) return;
  size_t tmp = idx;
  size_t in_off = 0;
  size_t out_off = 0;
  for (size_t d = ndim; d-- > 0;) {
    size_t c = tmp % in_shape[d];
    tmp /= in_shape[d];
    in_off += c * in_strides[d];
    out_off += (d == cat_dim ? (c + cat_offset) : c) * out_strides[d];
  }
  out[out_off] = in[in_off];
}

}  // namespace infini::ops

#endif
