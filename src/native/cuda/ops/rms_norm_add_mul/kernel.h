#ifndef INFINI_OPS_CUDA_RMS_NORM_ADD_MUL_KERNEL_H_
#define INFINI_OPS_CUDA_RMS_NORM_ADD_MUL_KERNEL_H_

#include <cstdint>
#include <optional>

#include "base/rms_norm_add_mul.h"
#include "data_type.h"
#include "dispatcher.h"
#include "native/cuda/kernel_commons.cuh"
#include "native/cuda/ops/rms_norm_add_mul/kernel.cuh"
#include "native/cuda/runtime_utils.h"

namespace infini::ops {

template <typename Backend>
class CudaRmsNormAddMul : public RmsNormAddMul {
 public:
  using RmsNormAddMul::RmsNormAddMul;

  void operator()(const Tensor input, const Tensor weight, float epsilon,
                  const Tensor residual, const std::optional<Tensor> scale,
                  Tensor out) const override {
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
          RmsNormAddMulKernel<kBlockSize, Backend::kDeviceType, T>
              <<<static_cast<unsigned int>(input.numel() / input.size(-1)),
                 kBlockSize, 0, stream>>>(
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
