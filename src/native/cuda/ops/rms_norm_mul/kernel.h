#ifndef INFINI_OPS_CUDA_RMS_NORM_MUL_KERNEL_H_
#define INFINI_OPS_CUDA_RMS_NORM_MUL_KERNEL_H_

#include <cstdint>

#include "base/rms_norm_mul.h"
#include "data_type.h"
#include "dispatcher.h"
#include "native/cuda/kernel_commons.cuh"
#include "native/cuda/ops/rms_norm_mul/kernel.cuh"
#include "native/cuda/runtime_utils.h"

namespace infini::ops {

template <typename Backend>
class CudaRmsNormMul : public RmsNormMul {
 public:
  using RmsNormMul::RmsNormMul;

  void operator()(const Tensor input, float epsilon, const Tensor weight,
                  const Tensor scale, Tensor out) const override {
    if (input.numel() == 0) return;

    auto stream = static_cast<typename Backend::Stream>(stream_ ? stream_ : 0);
    const int threads =
        RuntimeUtils<Backend::kDeviceType>::GetOptimalBlockSize();
    DispatchFunc<ConcatType<List<DataType::kFloat32>, ReducedFloatTypes>,
                 AllCudaBlockSizes>(
        {static_cast<int64_t>(input.dtype()), threads},
        [&](auto tag) {
          using T = TypeMapType<Backend::kDeviceType, ListGet<0>(tag)>;
          constexpr int kBlockSize = ListGet<1>(tag);
          RmsNormMulKernel<kBlockSize, Backend::kDeviceType, T>
              <<<static_cast<unsigned int>(input.numel() / input.size(-1)),
                 kBlockSize, 0, stream>>>(
                  reinterpret_cast<const T*>(input.data()),
                  reinterpret_cast<T*>(out.data()), epsilon,
                  reinterpret_cast<const T*>(weight.data()),
                  reinterpret_cast<const T*>(scale.data()), input.size(-1));
        },
        "CudaRmsNormMul::operator()");
  }
};

}  // namespace infini::ops

#endif
