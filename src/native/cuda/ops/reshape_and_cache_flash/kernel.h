#ifndef INFINI_OPS_CUDA_RESHAPE_AND_CACHE_FLASH_KERNEL_H_
#define INFINI_OPS_CUDA_RESHAPE_AND_CACHE_FLASH_KERNEL_H_

#include <algorithm>
#include <cstdint>
#include <limits>
#include <string>

#include "base/reshape_and_cache_flash.h"
#include "data_type.h"
#include "dispatcher.h"
#include "native/cuda/kernel_commons.cuh"
#include "native/cuda/ops/reshape_and_cache_flash/kernel.cuh"
#include "native/cuda/runtime_utils.h"

namespace infini::ops {

// Backends may lower the launch cap for this kernel without changing the
// default launch policy used by other CUDA-compatible platforms.
template <typename Backend,
          int kMaxBlockSize = BackendMaxBlockSize<Backend>::value>
class CudaReshapeAndCacheFlash : public ReshapeAndCacheFlash {
 public:
  using ReshapeAndCacheFlash::ReshapeAndCacheFlash;

  // The CUDA kernel copies value with its own head size, so unlike the base
  // kernels (one shared `head_size`, which would overrun the value rows) it
  // also accepts the MLA latent pair. Inherited by every CUDA-family vendor
  // specialization; other backends keep the base `supports`.
  static bool supports(const Config& config, const Tensor& key,
                       const Tensor& value, const Tensor& slots,
                       const Tensor& k_scale, const Tensor& v_scale,
                       const std::string& mode, const Tensor& key_cache,
                       const Tensor& value_cache) {
    if (!SupportsCommon(key, value, slots, k_scale, v_scale, mode, key_cache,
                        value_cache) ||
        !(key.shape() == value.shape() || MlaLatentPair(key, value))) {
      return false;
    }
    if constexpr (Backend::kDeviceType == Device::Type::kNvidia ||
                  Backend::kDeviceType == Device::Type::kMetax ||
                  Backend::kDeviceType == Device::Type::kMoore ||
                  Backend::kDeviceType == Device::Type::kIluvatar) {
      if (config.implementation_index() == Config::kAutomaticImplementation &&
          detail::ListContains(
              static_cast<std::size_t>(9),
              typename ActiveImplementations<ReshapeAndCacheFlash,
                                             Backend::kDeviceType>::type{})) {
        const auto num_tokens = slots.size(0);
        const auto head_size = key.size(2);
        const auto total_elems = key.size(1) * head_size;
        const bool nt_ok =
            key.shape() == value.shape() &&
            num_tokens <= static_cast<Tensor::Size>(
                              std::numeric_limits<uint32_t>::max()) &&
            total_elems > 0 && (total_elems % 16) == 0 &&
            total_elems <= static_cast<Tensor::Size>(
                               std::numeric_limits<int32_t>::max()) &&
            static_cast<std::size_t>(key.stride(1)) == head_size &&
            static_cast<std::size_t>(value.stride(1)) == head_size &&
            static_cast<std::size_t>(key_cache.stride(2)) == head_size &&
            static_cast<std::size_t>(value_cache.stride(2)) == head_size &&
            (key.stride(0) % 16) == 0 && (value.stride(0) % 16) == 0 &&
            (key_cache.stride(0) % 16) == 0 &&
            (key_cache.stride(1) % 16) == 0 &&
            (value_cache.stride(0) % 16) == 0 &&
            (value_cache.stride(1) % 16) == 0 &&
            (reinterpret_cast<std::uintptr_t>(key.data()) % 16) == 0 &&
            (reinterpret_cast<std::uintptr_t>(value.data()) % 16) == 0 &&
            (reinterpret_cast<std::uintptr_t>(key_cache.data()) % 16) == 0 &&
            (reinterpret_cast<std::uintptr_t>(value_cache.data()) % 16) == 0;
        if (nt_ok) {
          return false;
        }
      }
    }
    return true;
  }

  void operator()(const Tensor key, const Tensor value,
                  const Tensor slot_mapping, const Tensor /*k_scale*/,
                  const Tensor /*v_scale*/,
                  const std::string /*kv_cache_dtype*/, Tensor key_cache,
                  Tensor value_cache) const override {
    if (num_tokens_ == 0) {
      return;
    }

    auto cuda_stream =
        static_cast<typename Backend::Stream>(stream_ ? stream_ : 0);
    int block_size =
        std::min(RuntimeUtils<Backend::kDeviceType>::GetOptimalBlockSize(),
                 kMaxBlockSize);
    dim3 grid(static_cast<unsigned>(num_heads_),
              static_cast<unsigned>(num_tokens_));

    DispatchFunc<ConcatType<List<DataType::kFloat32>, ReducedFloatTypes>,
                 SupportedCudaBlockSizesType<kMaxBlockSize>>(
        {static_cast<int64_t>(dtype_), block_size},
        [&](auto list_tag) {
          using T = TypeMapType<Backend::kDeviceType, ListGet<0>(list_tag)>;
          constexpr int kBlockSize = ListGet<1>(list_tag);

          ReshapeAndCacheFlashKernel<T, kBlockSize>
              <<<grid, kBlockSize, 0, cuda_stream>>>(
                  reinterpret_cast<T*>(key_cache.data()),
                  reinterpret_cast<T*>(value_cache.data()),
                  reinterpret_cast<const T*>(key.data()),
                  reinterpret_cast<const T*>(value.data()),
                  reinterpret_cast<const int64_t*>(slot_mapping.data()),
                  head_size_, value_head_size_, block_size_, key_token_stride_,
                  value_token_stride_, key_head_stride_, value_head_stride_,
                  key_cache_block_stride_, value_cache_block_stride_,
                  key_cache_head_stride_, value_cache_head_stride_,
                  key_cache_page_stride_, value_cache_page_stride_);
        },
        "CudaReshapeAndCacheFlash::operator()");
  }
};

}  // namespace infini::ops

#endif
