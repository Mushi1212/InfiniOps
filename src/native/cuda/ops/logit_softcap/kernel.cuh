#ifndef INFINI_OPS_CUDA_LOGIT_SOFTCAP_KERNEL_CUH_
#define INFINI_OPS_CUDA_LOGIT_SOFTCAP_KERNEL_CUH_

#include <cmath>
#include <cstddef>

#include "native/cuda/caster.cuh"
#include "native/cuda/kernel_commons.cuh"

namespace infini::ops {

template <unsigned int block_size, Device::Type kDev, typename T>
__global__ void LogitSoftcapKernel(const T* input, T* out, size_t count,
                                   float inverse, float cap) {
  size_t i = static_cast<size_t>(blockIdx.x) * block_size + threadIdx.x;
  if (i < count) {
    float x = Caster<kDev>::template Cast<float>(input[i]);
    out[i] = Caster<kDev>::template Cast<T>(tanhf(x * inverse) * cap);
  }
}

}  // namespace infini::ops

#endif
