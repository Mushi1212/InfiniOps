#ifndef INFINI_OPS_CUDA_CAUSAL_WINDOW_SOFTMAX_KERNEL_H_
#define INFINI_OPS_CUDA_CAUSAL_WINDOW_SOFTMAX_KERNEL_H_

#include <cstdint>

#include "base/causal_window_softmax.h"
#include "data_type.h"
#include "dispatcher.h"
#include "native/cuda/kernel_commons.cuh"
#include "native/cuda/ops/causal_window_softmax/kernel.cuh"
#include "native/cuda/runtime_utils.h"

namespace infini::ops {

template <typename Backend>
class CudaCausalWindowSoftmax : public CausalWindowSoftmax {
 public:
  using CausalWindowSoftmax::CausalWindowSoftmax;

  void operator()(const Tensor input, int64_t diagonal, int64_t window,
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
          CausalWindowSoftmaxKernel<kBlockSize, Backend::kDeviceType, T>
              <<<static_cast<unsigned int>(input.numel() / input.size(-1)),
                 kBlockSize, 0, stream>>>(
                  reinterpret_cast<const T*>(input.data()),
                  reinterpret_cast<T*>(out.data()), input.size(1),
                  input.size(2), diagonal, window);
        },
        "CudaCausalWindowSoftmax::operator()");
  }
};

}  // namespace infini::ops

#endif
