#ifndef INFINI_OPS_CUDA_RMS_NORM_ADD_MUL_KERNEL_CUH_
#define INFINI_OPS_CUDA_RMS_NORM_ADD_MUL_KERNEL_CUH_

#include <cmath>
#include <cstddef>

#include "native/cuda/caster.cuh"
#include "native/cuda/kernel_commons.cuh"
#include "native/cuda/ops/rms_norm/kernel.cuh"

namespace infini::ops {

template <unsigned int block_size, Device::Type kDev, typename T>
__global__ void RmsNormAddMulKernel(const T* input, T* out, const T* weight,
                                    float epsilon, const T* residual,
                                    const T* scale, size_t dim) {
  const size_t row = blockIdx.x;
  input += row * dim;
  float ss = SumSquared<block_size, kDev, T, float>(input, dim);
  __shared__ float rms;
  if (!threadIdx.x) rms = rsqrtf(ss / static_cast<float>(dim) + epsilon);
  __syncthreads();

  for (size_t i = threadIdx.x; i < dim; i += block_size) {
    size_t j = row * dim + i;
    // Preserve both dtype conversions before optional scaling.
    T norm = Caster<kDev>::template Cast<T>(
        Caster<kDev>::template Cast<float>(input[i]) *
        Caster<kDev>::template Cast<float>(weight[i]) * rms);
    T sum = Caster<kDev>::template Cast<T>(
        Caster<kDev>::template Cast<float>(residual[j]) +
        Caster<kDev>::template Cast<float>(norm));
    out[j] = scale ? Caster<kDev>::template Cast<T>(
                         Caster<kDev>::template Cast<float>(sum) *
                         Caster<kDev>::template Cast<float>(*scale))
                   : sum;
  }
}

}  // namespace infini::ops

#endif
