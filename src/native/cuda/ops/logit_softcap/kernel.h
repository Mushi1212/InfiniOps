#ifndef INFINI_OPS_CUDA_LOGIT_SOFTCAP_KERNEL_H_
#define INFINI_OPS_CUDA_LOGIT_SOFTCAP_KERNEL_H_
#include "base/logit_softcap.h"
#include "data_type.h"
#include "dispatcher.h"
#include "native/cuda/kernel_commons.cuh"
#include "native/cuda/ops/tanh/kernel.cuh"
#include "native/cuda/runtime_utils.h"

namespace infini::ops {
template <unsigned int block_size, Device::Type kDev, typename T>
__global__ void LogitSoftcapKernel(const T* input, T* out, size_t count,
                                   float inverse, float cap) {
  size_t i = static_cast<size_t>(blockIdx.x) * block_size + threadIdx.x;
  if (i < count) {
    float x = Caster<kDev>::template Cast<float>(input[i]);
    out[i] = Caster<kDev>::template Cast<T>(tanhf(x * inverse) * cap);
  }
}

template <typename Backend>
class CudaLogitSoftcap : public LogitSoftcap {
 public:
  using LogitSoftcap::LogitSoftcap;
  void operator()(const Tensor input, double cap, Tensor out) const override {
    if (!input.numel()) return;
    auto stream = static_cast<typename Backend::Stream>(stream_ ? stream_ : 0);
    int threads = RuntimeUtils<Backend::kDeviceType>::GetOptimalBlockSize();
    DispatchFunc<ConcatType<List<DataType::kFloat32>, ReducedFloatTypes>,
                 AllCudaBlockSizes>(
        {static_cast<int64_t>(input.dtype()), threads},
        [&](auto tag) {
          using T = TypeMapType<Backend::kDeviceType, ListGet<0>(tag)>;
          constexpr int n = ListGet<1>(tag);
          LogitSoftcapKernel<n, Backend::kDeviceType, T>
              <<<static_cast<unsigned int>((input.numel() + n - 1) / n), n, 0,
                 stream>>>(reinterpret_cast<const T*>(input.data()),
                           reinterpret_cast<T*>(out.data()), input.numel(),
                           static_cast<float>(1.0 / cap),
                           static_cast<float>(cap));
        },
        "CudaLogitSoftcap::operator()");
  }
};
}  // namespace infini::ops
#endif
