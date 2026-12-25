#ifndef INFINI_OPS_CUDA_RMS_NORM_ADD_MUL_KERNEL_H_
#define INFINI_OPS_CUDA_RMS_NORM_ADD_MUL_KERNEL_H_
#include "base/rms_norm_add_mul.h"
#include "data_type.h"
#include "dispatcher.h"
#include "native/cuda/kernel_commons.cuh"
#include "native/cuda/ops/rms_norm/kernel.cuh"
#include "native/cuda/runtime_utils.h"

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

template <typename Backend>
class CudaRmsNormAddMul : public RmsNormAddMul {
 public:
  using RmsNormAddMul::RmsNormAddMul;
  void operator()(const Tensor input, const Tensor weight, float epsilon,
                  const Tensor residual, const std::optional<Tensor> scale,
                  Tensor out) const override {
    if (!input.numel()) return;
    auto stream = static_cast<typename Backend::Stream>(stream_ ? stream_ : 0);
    int threads = RuntimeUtils<Backend::kDeviceType>::GetOptimalBlockSize();
    DispatchFunc<ConcatType<List<DataType::kFloat32>, ReducedFloatTypes>,
                 AllCudaBlockSizes>(
        {static_cast<int64_t>(input.dtype()), threads},
        [&](auto tag) {
          using T = TypeMapType<Backend::kDeviceType, ListGet<0>(tag)>;
          constexpr int n = ListGet<1>(tag);
          RmsNormAddMulKernel<n, Backend::kDeviceType, T>
              <<<static_cast<unsigned int>(input.numel() / input.size(-1)), n,
                 0, stream>>>(
                  reinterpret_cast<const T*>(input.data()),
                  reinterpret_cast<T*>(out.data()),
                  reinterpret_cast<const T*>(weight.data()), epsilon,
                  reinterpret_cast<const T*>(residual.data()),
                  scale ? reinterpret_cast<const T*>(scale->data()) : nullptr,
                  input.size(-1));
        },
        "CudaRmsNormAddMul::operator()");
  }
};
}  // namespace infini::ops
#endif
