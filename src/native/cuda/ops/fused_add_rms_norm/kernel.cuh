#ifndef INFINI_OPS_CUDA_FUSED_ADD_RMS_NORM_KERNEL_CUH_
#define INFINI_OPS_CUDA_FUSED_ADD_RMS_NORM_KERNEL_CUH_

#include <cstddef>
#include <cstdint>
#include <cub/block/block_reduce.cuh>

#include "native/cuda/caster.cuh"
#include "native/cuda/kernel_commons.cuh"

namespace infini::ops {

template <unsigned int block_size, Device::Type kDev, typename TCompute,
          typename TData>
__global__ void FusedAddRmsNormKernel(TData* input, int64_t stride_input,
                                      TData* residual, int64_t stride_residual,
                                      const TData* __restrict__ weight,
                                      size_t dim, float epsilon) {
  auto input_ptr = input + blockIdx.x * stride_input;
  auto residual_ptr = residual + blockIdx.x * stride_residual;

  TCompute ss = 0;
  for (size_t i = threadIdx.x; i < dim; i += block_size) {
    const TCompute sum = Caster<kDev>::template Cast<TCompute>(input_ptr[i]) +
                         Caster<kDev>::template Cast<TCompute>(residual_ptr[i]);
    const TData rounded = Caster<kDev>::template Cast<TData>(sum);
    residual_ptr[i] = rounded;
    // Reduce the stored precision to match a separate add followed by RMSNorm.
    const TCompute value = Caster<kDev>::template Cast<TCompute>(rounded);
    ss += value * value;
  }

  using BlockReduce = cub::BlockReduce<TCompute, block_size>;
  __shared__ typename BlockReduce::TempStorage temp_storage;
  const TCompute sum_squared = BlockReduce(temp_storage).Sum(ss);
  __shared__ TCompute rms;
  if (threadIdx.x == 0) {
    rms = Caster<kDev>::template Cast<TCompute>(rsqrtf(
        sum_squared / Caster<kDev>::template Cast<TCompute>(dim) + epsilon));
  }
  __syncthreads();

  for (size_t i = threadIdx.x; i < dim; i += block_size) {
    TCompute value = Caster<kDev>::template Cast<TCompute>(residual_ptr[i]);
    if (weight != nullptr) {
      value *= Caster<kDev>::template Cast<TCompute>(weight[i]);
    }
    input_ptr[i] = Caster<kDev>::template Cast<TData>(value * rms);
  }
}

}  // namespace infini::ops

#endif
