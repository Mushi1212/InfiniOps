#ifndef INFINI_OPS_CUDA_LOGIT_SOFTCAP_KERNEL_H_
#define INFINI_OPS_CUDA_LOGIT_SOFTCAP_KERNEL_H_

#include <cstdint>

#include "base/logit_softcap.h"
#include "data_type.h"
#include "dispatcher.h"
#include "native/cuda/kernel_commons.cuh"
#include "native/cuda/ops/logit_softcap/kernel.cuh"
#include "native/cuda/runtime_utils.h"

namespace infini::ops {

template <typename Backend>
class CudaLogitSoftcap : public LogitSoftcap {
 public:
  using LogitSoftcap::LogitSoftcap;

  void operator()(const Tensor input, double cap, Tensor out) const override {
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
          LogitSoftcapKernel<kBlockSize, Backend::kDeviceType, T>
              <<<static_cast<unsigned int>((input.numel() + kBlockSize - 1) /
                                           kBlockSize),
                 kBlockSize, 0, stream>>>(
                  reinterpret_cast<const T*>(input.data()),
                  reinterpret_cast<T*>(out.data()), input.numel(),
                  static_cast<float>(1.0 / cap), static_cast<float>(cap));
        },
        "CudaLogitSoftcap::operator()");
  }
};

}  // namespace infini::ops

#endif
