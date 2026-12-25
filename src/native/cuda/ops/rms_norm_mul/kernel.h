#ifndef INFINI_OPS_CUDA_RMS_NORM_MUL_KERNEL_H_
#define INFINI_OPS_CUDA_RMS_NORM_MUL_KERNEL_H_
#include "base/rms_norm_mul.h"
#include "data_type.h"
#include "dispatcher.h"
#include "native/cuda/kernel_commons.cuh"
#include "native/cuda/ops/rms_norm/kernel.cuh"
#include "native/cuda/runtime_utils.h"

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

template <typename Backend>
class CudaRmsNormMul : public RmsNormMul {
 public:
  using RmsNormMul::RmsNormMul;
  void operator()(const Tensor input, float epsilon, const Tensor weight,
                  const Tensor scale, Tensor out) const override {
    if (!input.numel()) return;
    auto stream = static_cast<typename Backend::Stream>(stream_ ? stream_ : 0);
    int threads = RuntimeUtils<Backend::kDeviceType>::GetOptimalBlockSize();
    DispatchFunc<ConcatType<List<DataType::kFloat32>, ReducedFloatTypes>,
                 AllCudaBlockSizes>(
        {static_cast<int64_t>(input.dtype()), threads},
        [&](auto tag) {
          using T = TypeMapType<Backend::kDeviceType, ListGet<0>(tag)>;
          constexpr int n = ListGet<1>(tag);
          RmsNormMulKernel<n, Backend::kDeviceType, T>
              <<<static_cast<unsigned int>(input.numel() / input.size(-1)), n,
                 0, stream>>>(reinterpret_cast<const T*>(input.data()),
                              reinterpret_cast<T*>(out.data()), epsilon,
                              reinterpret_cast<const T*>(weight.data()),
                              reinterpret_cast<const T*>(scale.data()),
                              input.size(-1));
        },
        "CudaRmsNormMul::operator()");
  }
};
}  // namespace infini::ops
#endif
