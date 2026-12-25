#ifndef INFINI_OPS_CUDA_CAUSAL_WINDOW_SOFTMAX_KERNEL_H_
#define INFINI_OPS_CUDA_CAUSAL_WINDOW_SOFTMAX_KERNEL_H_
#include "base/causal_window_softmax.h"
#include "data_type.h"
#include "dispatcher.h"
#include "native/cuda/kernel_commons.cuh"
#include "native/cuda/ops/softmax_infinilm/kernel.cuh"
#include "native/cuda/runtime_utils.h"

namespace infini::ops {
template <unsigned int block_size, Device::Type kDev, typename T>
__global__ void CausalWindowSoftmaxKernel(const T* input, T* out, size_t rows,
                                          size_t cols, size_t diagonal,
                                          size_t window) {
  // Keep the original column-to-thread mapping and rounded exponentials.
  const size_t row = blockIdx.x;
  const size_t end = diagonal + row % rows + 1;
  const size_t start = window && end > window ? end - window : 0;
  input += row * cols;
  out += row * cols;
  float local_max = -FLT_MAX;
  for (size_t i = threadIdx.x; i < end; i += block_size) {
    if (i >= start) {
      float v = Caster<kDev>::template Cast<float>(input[i]);
      local_max = local_max > v ? local_max : v;
    }
  }
  float maximum = BlockMax<block_size>(local_max);
  __shared__ float max_value, sum_value;
  if (!threadIdx.x) max_value = maximum;
  __syncthreads();
  float sum = 0;
  for (size_t i = threadIdx.x; i < cols; i += block_size) {
    float v =
        i >= start && i < end
            ? expf(Caster<kDev>::template Cast<float>(input[i]) - max_value)
            : 0.f;
    sum += v;
    out[i] = Caster<kDev>::template Cast<T>(v);
  }
  float total = BlockSum<block_size>(sum);
  if (!threadIdx.x) sum_value = total;
  __syncthreads();
  for (size_t i = threadIdx.x; i < end; i += block_size) {
    if (i >= start)
      out[i] = Caster<kDev>::template Cast<T>(
          Caster<kDev>::template Cast<float>(out[i]) / sum_value);
  }
}

template <typename Backend>
class CudaCausalWindowSoftmax : public CausalWindowSoftmax {
 public:
  using CausalWindowSoftmax::CausalWindowSoftmax;
  void operator()(const Tensor input, int64_t diagonal, int64_t window,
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
          CausalWindowSoftmaxKernel<n, Backend::kDeviceType, T>
              <<<static_cast<unsigned int>(input.numel() / input.size(-1)), n,
                 0, stream>>>(reinterpret_cast<const T*>(input.data()),
                              reinterpret_cast<T*>(out.data()), input.size(1),
                              input.size(2), diagonal, window);
        },
        "CudaCausalWindowSoftmax::operator()");
  }
};
}  // namespace infini::ops
#endif
