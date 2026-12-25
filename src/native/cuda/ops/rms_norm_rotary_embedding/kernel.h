#ifndef INFINI_OPS_CUDA_RMS_NORM_ROTARY_EMBEDDING_KERNEL_H_
#define INFINI_OPS_CUDA_RMS_NORM_ROTARY_EMBEDDING_KERNEL_H_
#include "base/rms_norm_rotary_embedding.h"
#include "data_type.h"
#include "dispatcher.h"
#include "native/cuda/kernel_commons.cuh"
#include "native/cuda/ops/rms_norm/kernel.cuh"
#include "native/cuda/runtime_utils.h"

namespace infini::ops {
template <unsigned int block_size, Device::Type kDev, typename T>
__global__ void RmsNormRotaryEmbeddingKernel(const T* input, T* out,
                                             const T* weight, float epsilon,
                                             const int64_t* positions,
                                             const T* cache, size_t seq,
                                             size_t heads, size_t dim) {
  const size_t row = blockIdx.x;
  input += row * dim;
  float ss = SumSquared<block_size, kDev, T, float>(input, dim);
  __shared__ float rms;
  if (!threadIdx.x) rms = rsqrtf(ss / static_cast<float>(dim) + epsilon);
  __syncthreads();

  // Write directly from [B,S,H,D] to [B,H,S,D]. Values omit rotation.
  const size_t token = row / heads;
  out += ((token / seq * heads + row % heads) * seq + token % seq) * dim;
  const size_t half_dim = dim / 2;
  if (cache) cache += positions[token] * dim;
  for (size_t i = threadIdx.x; i < half_dim; i += block_size) {
    const size_t j = i + half_dim;
    T a = Caster<kDev>::template Cast<T>(
        Caster<kDev>::template Cast<float>(input[i]) *
        Caster<kDev>::template Cast<float>(weight[i]) * rms);
    T b = Caster<kDev>::template Cast<T>(
        Caster<kDev>::template Cast<float>(input[j]) *
        Caster<kDev>::template Cast<float>(weight[j]) * rms);
    if (cache) {
      float c = Caster<kDev>::template Cast<float>(cache[i]),
            s = Caster<kDev>::template Cast<float>(cache[j]);
      float x = Caster<kDev>::template Cast<float>(a),
            y = Caster<kDev>::template Cast<float>(b);
      a = Caster<kDev>::template Cast<T>(x * c - y * s);
      b = Caster<kDev>::template Cast<T>(y * c + x * s);
    }
    out[i] = a;
    out[j] = b;
  }
}

template <typename Backend>
class CudaRmsNormRotaryEmbedding : public RmsNormRotaryEmbedding {
 public:
  using RmsNormRotaryEmbedding::RmsNormRotaryEmbedding;
  void operator()(const Tensor input, const Tensor weight, float epsilon,
                  const std::optional<Tensor> positions,
                  const std::optional<Tensor> cache,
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
          RmsNormRotaryEmbeddingKernel<n, Backend::kDeviceType, T>
              <<<static_cast<unsigned int>(input.numel() / input.size(-1)), n,
                 0, stream>>>(
                  reinterpret_cast<const T*>(input.data()),
                  reinterpret_cast<T*>(out.data()),
                  reinterpret_cast<const T*>(weight.data()), epsilon,
                  positions
                      ? reinterpret_cast<const int64_t*>(positions->data())
                      : nullptr,
                  cache ? reinterpret_cast<const T*>(cache->data()) : nullptr,
                  input.size(1), input.size(2), input.size(3));
        },
        "CudaRmsNormRotaryEmbedding::operator()");
  }
};
}  // namespace infini::ops
#endif
