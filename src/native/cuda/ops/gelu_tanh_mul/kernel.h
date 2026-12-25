#ifndef INFINI_OPS_CUDA_GELU_TANH_MUL_KERNEL_H_
#define INFINI_OPS_CUDA_GELU_TANH_MUL_KERNEL_H_
#include "base/gelu_tanh_mul.h"
#include "data_type.h"
#include "dispatcher.h"
#include "native/cuda/kernel_commons.cuh"
#include "native/cuda/ops/gelutanh_infinilm/kernel.cuh"
#include "native/cuda/runtime_utils.h"

namespace infini::ops {
template <unsigned int block_size, Device::Type kDev, typename T>
__global__ void GeluTanhMulKernel(const T* input, T* out, const T* other,
                                  size_t count) {
  size_t i = static_cast<size_t>(blockIdx.x) * block_size + threadIdx.x;
  if (i < count) {
    const T gate = GeluTanhApprox<kDev>(input[i]);
    out[i] = Caster<kDev>::template Cast<T>(
        Caster<kDev>::template Cast<float>(gate) *
        Caster<kDev>::template Cast<float>(other[i]));
  }
}

template <typename Backend>
class CudaGeluTanhMul : public GeluTanhMul {
 public:
  using GeluTanhMul::GeluTanhMul;
  void operator()(const Tensor input, const Tensor other,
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
          GeluTanhMulKernel<n, Backend::kDeviceType, T>
              <<<static_cast<unsigned int>((input.numel() + n - 1) / n), n, 0,
                 stream>>>(reinterpret_cast<const T*>(input.data()),
                           reinterpret_cast<T*>(out.data()),
                           reinterpret_cast<const T*>(other.data()),
                           input.numel());
        },
        "CudaGeluTanhMul::operator()");
  }
};
}  // namespace infini::ops
#endif
