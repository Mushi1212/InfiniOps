#ifndef INFINI_OPS_NINETOOTHED_RESHAPE_AND_CACHE_FLASH_H_
#define INFINI_OPS_NINETOOTHED_RESHAPE_AND_CACHE_FLASH_H_

#include <cassert>
#include <cstdint>
#include <limits>
#include <string>

#include "base/reshape_and_cache_flash.h"
#include "data_type.h"
#include "reshape_and_cache_flash/infini_ops_ninetoothed_reshape_and_cache_flash.h"

namespace infini::ops {

namespace detail {

class NineToothedReshapeAndCacheFlashImpl : public ReshapeAndCacheFlash {
 public:
  using ReshapeAndCacheFlash::ReshapeAndCacheFlash;
  using ReshapeAndCacheFlash::operator();

  static bool supports(const Tensor& key, const Tensor& value,
                       const Tensor& slots, const Tensor& k_scale,
                       const Tensor& v_scale, const std::string& mode,
                       const Tensor& key_cache, const Tensor& value_cache) {
    if (!SupportsCommon(key, value, slots, k_scale, v_scale, mode, key_cache,
                        value_cache) ||
        key.shape() != value.shape()) {
      return false;
    }
    const auto num_tokens = slots.size(0);
    if (num_tokens >
        static_cast<Tensor::Size>(std::numeric_limits<uint32_t>::max())) {
      return false;
    }
    const auto num_heads = key.size(1);
    const auto head_size = key.size(2);
    const auto total_elems = num_heads * head_size;
    if (total_elems == 0 || (total_elems % 16) != 0 ||
        total_elems >
            static_cast<Tensor::Size>(std::numeric_limits<int32_t>::max())) {
      return false;
    }
    if (static_cast<std::size_t>(key.stride(1)) != head_size ||
        static_cast<std::size_t>(value.stride(1)) != head_size ||
        static_cast<std::size_t>(key_cache.stride(2)) != head_size ||
        static_cast<std::size_t>(value_cache.stride(2)) != head_size) {
      return false;
    }
    if ((key.stride(0) % 16) != 0 || (value.stride(0) % 16) != 0 ||
        (key_cache.stride(0) % 16) != 0 || (key_cache.stride(1) % 16) != 0 ||
        (value_cache.stride(0) % 16) != 0 ||
        (value_cache.stride(1) % 16) != 0) {
      return false;
    }
    if ((reinterpret_cast<std::uintptr_t>(key.data()) % 16) != 0 ||
        (reinterpret_cast<std::uintptr_t>(value.data()) % 16) != 0 ||
        (reinterpret_cast<std::uintptr_t>(key_cache.data()) % 16) != 0 ||
        (reinterpret_cast<std::uintptr_t>(value_cache.data()) % 16) != 0) {
      return false;
    }
    return true;
  }

  bool capture_safe() const override { return true; }

  void operator()(const Tensor key, const Tensor value,
                  const Tensor slot_mapping, const Tensor /*k_scale*/,
                  const Tensor /*v_scale*/,
                  const std::string /*kv_cache_dtype*/, Tensor key_cache,
                  Tensor value_cache) const override {
    if (num_tokens_ == 0) {
      return;
    }
    int dtype_code = -1;
    if (dtype_ == DataType::kFloat16) {
      dtype_code = 0;
    } else if (dtype_ == DataType::kBFloat16) {
      dtype_code = 1;
    } else if (dtype_ == DataType::kFloat32) {
      dtype_code = 2;
    }
    assert(dtype_code >= 0 &&
           "NineToothed `ReshapeAndCacheFlash` supports only float16, "
           "bfloat16, and float32");
    const int64_t total_elems = static_cast<int64_t>(num_heads_ * head_size_);
    const int rc = launch_infini_ops_ninetoothed_reshape_and_cache_flash(
        stream_, key.data(), value.data(), slot_mapping.data(),
        key_cache.data(), value_cache.data(), static_cast<int64_t>(num_tokens_),
        key_token_stride_, value_token_stride_, key_cache_block_stride_,
        key_cache_page_stride_, value_cache_block_stride_,
        value_cache_page_stride_, static_cast<int64_t>(block_size_),
        total_elems, dtype_code);
    assert(rc == 0 && "NineToothed `ReshapeAndCacheFlash` launch failed");
  }
};

}  // namespace detail

#ifdef WITH_NVIDIA
template <>
class Operator<ReshapeAndCacheFlash, Device::Type::kNvidia, 9>
    : public detail::NineToothedReshapeAndCacheFlashImpl {
 public:
  using detail::NineToothedReshapeAndCacheFlashImpl::
      NineToothedReshapeAndCacheFlashImpl;
  using detail::NineToothedReshapeAndCacheFlashImpl::operator();
};
#endif

#ifdef WITH_METAX
template <>
class Operator<ReshapeAndCacheFlash, Device::Type::kMetax, 9>
    : public detail::NineToothedReshapeAndCacheFlashImpl {
 public:
  using detail::NineToothedReshapeAndCacheFlashImpl::
      NineToothedReshapeAndCacheFlashImpl;
  using detail::NineToothedReshapeAndCacheFlashImpl::operator();
};
#endif

#ifdef WITH_ILUVATAR
template <>
class Operator<ReshapeAndCacheFlash, Device::Type::kIluvatar, 9>
    : public detail::NineToothedReshapeAndCacheFlashImpl {
 public:
  using detail::NineToothedReshapeAndCacheFlashImpl::
      NineToothedReshapeAndCacheFlashImpl;
  using detail::NineToothedReshapeAndCacheFlashImpl::operator();
};
#endif


#ifdef WITH_ASCEND
template <>
class Operator<ReshapeAndCacheFlash, Device::Type::kAscend, 9>
    : public detail::NineToothedReshapeAndCacheFlashImpl {
 public:
  using detail::NineToothedReshapeAndCacheFlashImpl::
      NineToothedReshapeAndCacheFlashImpl;
  using detail::NineToothedReshapeAndCacheFlashImpl::operator();

  static bool supports(const Tensor& key, const Tensor& value,
                       const Tensor& slots, const Tensor& k_scale,
                       const Tensor& v_scale, const std::string& mode,
                       const Tensor& key_cache, const Tensor& value_cache) {
    if (slots.size(0) < 32) {
      return false;
    }
    return detail::NineToothedReshapeAndCacheFlashImpl::supports(
        key, value, slots, k_scale, v_scale, mode, key_cache, value_cache);
  }
};
#endif

}  // namespace infini::ops

#endif
