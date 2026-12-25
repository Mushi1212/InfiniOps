#ifndef INFINI_OPS_CUDA_GELU_TANH_MUL_KERNEL_CUH_
#define INFINI_OPS_CUDA_GELU_TANH_MUL_KERNEL_CUH_

#include <cstddef>

#include "native/cuda/caster.cuh"
#include "native/cuda/kernel_commons.cuh"
#include "native/cuda/ops/gelutanh_infinilm/kernel.cuh"

namespace infini::ops {

template <unsigned int block_size, Device::Type kDev, typename T>
__global__ void GeluTanhMulKernel(const T* input, T* out, const T* other,
                                  size_t count) {
  size_t i = static_cast<size_t>(blockIdx.x) * block_size + threadIdx.x;
  if (i < count) {
    const T gate = GeluTanhApprox<kDev>(input[i]);
    out[i] = Caster<kDev>::template Cast<T>(
        Caster<kDev>::template Cast<float>(gate) *
        Caster<kDev>::template Cast<float>(other[i]));
  }
}

}  // namespace infini::ops

#endif
