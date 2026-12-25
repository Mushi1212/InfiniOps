#ifndef INFINI_OPS_CUDA_RMS_NORM_MUL_KERNEL_CUH_
#define INFINI_OPS_CUDA_RMS_NORM_MUL_KERNEL_CUH_

#include <cmath>
#include <cstddef>

#include "native/cuda/caster.cuh"
#include "native/cuda/kernel_commons.cuh"
#include "native/cuda/ops/rms_norm/kernel.cuh"

namespace infini::ops {

template <unsigned int block_size, Device::Type kDev, typename T>
__global__ void RmsNormMulKernel(const T* input, T* out, float epsilon,
                                 const T* weight, const T* scale, size_t dim) {
  size_t row = blockIdx.x;
  input += row * dim;
  out += row * dim;
  float ss = SumSquared<block_size, kDev, T, float>(input, dim);
  __shared__ float rms;
  if (!threadIdx.x) rms = rsqrtf(ss / static_cast<float>(dim) + epsilon);
  __syncthreads();
  for (size_t i = threadIdx.x; i < dim; i += block_size) {
    // The unweighted normalization must round before the channel scale.
    T norm = Caster<kDev>::template Cast<T>(
        Caster<kDev>::template Cast<float>(input[i]) * rms);
    T value = Caster<kDev>::template Cast<T>(
        Caster<kDev>::template Cast<float>(norm) *
        Caster<kDev>::template Cast<float>(weight[i]));
    out[i] = Caster<kDev>::template Cast<T>(
        Caster<kDev>::template Cast<float>(value) *
        Caster<kDev>::template Cast<float>(*scale));
  }
}

}  // namespace infini::ops

#endif
