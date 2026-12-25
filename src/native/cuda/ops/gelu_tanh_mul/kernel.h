#ifndef INFINI_OPS_CUDA_GELU_TANH_MUL_KERNEL_H_
#define INFINI_OPS_CUDA_GELU_TANH_MUL_KERNEL_H_

#include <cstdint>

#include "base/gelu_tanh_mul.h"
#include "data_type.h"
#include "dispatcher.h"
#include "native/cuda/kernel_commons.cuh"
#include "native/cuda/ops/gelu_tanh_mul/kernel.cuh"
#include "native/cuda/runtime_utils.h"

namespace infini::ops {

template <typename Backend>
class CudaGeluTanhMul : public GeluTanhMul {
 public:
  using GeluTanhMul::GeluTanhMul;

  void operator()(const Tensor input, const Tensor other,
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
          GeluTanhMulKernel<kBlockSize, Backend::kDeviceType, T>
              <<<static_cast<unsigned int>((input.numel() + kBlockSize - 1) /
                                           kBlockSize),
                 kBlockSize, 0, stream>>>(
                  reinterpret_cast<const T*>(input.data()),
                  reinterpret_cast<T*>(out.data()),
                  reinterpret_cast<const T*>(other.data()), input.numel());
        },
        "CudaGeluTanhMul::operator()");
  }
};

}  // namespace infini::ops

#endif
