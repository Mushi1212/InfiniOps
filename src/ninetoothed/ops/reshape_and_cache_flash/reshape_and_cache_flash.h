#ifndef INFINI_OPS_NINETOOTHED_RESHAPE_AND_CACHE_FLASH_H_
#define INFINI_OPS_NINETOOTHED_RESHAPE_AND_CACHE_FLASH_H_

#include <cstdint>
#include <limits>
#include <string>

#include "base/reshape_and_cache_flash.h"
#include "common/operator_check.h"
#include "data_type.h"
#include "ninetoothed/dispatch_policy.h"
#include "ninetoothed/tensor.h"
#include "reshape_and_cache_flash/infini_ops_ninetoothed_reshape_and_cache_flash.h"
#if defined(WITH_MOORE) || defined(WITH_METAX)
#include "reshape_and_cache_flash/infini_ops_ninetoothed_reshape_and_cache_flash_flat.h"
#endif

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
    const auto width = num_heads_ * head_size_;
    std::uint64_t shape[] = {num_tokens_, width};
    std::uint64_t mapping[] = {num_tokens_, 1};
    std::int64_t unit[] = {1, 1};
    std::int64_t ks[] = {key_token_stride_, 1};
    std::int64_t vs[] = {value_token_stride_, 1};
    const ninetoothed::Tensor k(const_cast<void*>(key.data()), shape, ks);
    const ninetoothed::Tensor v(const_cast<void*>(value.data()), shape, vs);
    const ninetoothed::Tensor slots(const_cast<void*>(slot_mapping.data()),
                                    mapping, unit);
    int rc;
#if defined(WITH_MOORE) || defined(WITH_METAX)
    // A linear slot addresses the entire cache only when pages have no gaps.
    if (ninetoothed::UseFlatCache(key.device().type(), num_tokens_) &&
        width != 0 && (width & (width - 1)) == 0 &&
        num_tokens_ <= std::numeric_limits<std::int32_t>::max() / width &&
        key_cache.IsContiguous() && value_cache.IsContiguous() &&
        num_tokens_ * width <= key_cache.numel()) {
      std::int32_t shift = 0;
      for (auto n = width; n > 1; n >>= 1) ++shift;
      std::uint64_t elements = key_cache.numel();
      std::int64_t capacity = elements / width;
      rc = launch_infini_ops_ninetoothed_reshape_and_cache_flash_flat(
          stream_, k, v, slots, NineToothedTensor{&shift, nullptr, nullptr},
          NineToothedTensor{&capacity, nullptr, nullptr},
          ninetoothed::Tensor(key_cache.data(), &elements, unit),
          ninetoothed::Tensor(value_cache.data(), &elements, unit),
          ninetoothed::DataTypeIndex(dtype_));
    } else
#endif
    {
      std::uint64_t pages[] = {key_cache.size(0), block_size_, width};
      std::int64_t kc[] = {key_cache_block_stride_, key_cache_page_stride_, 1};
      std::int64_t vc[] = {value_cache_block_stride_, value_cache_page_stride_,
                           1};
      rc = launch_infini_ops_ninetoothed_reshape_and_cache_flash(
          stream_, k, v, slots,
          ninetoothed::Tensor(key_cache.data(), pages, kc),
          ninetoothed::Tensor(value_cache.data(), pages, vc),
          ninetoothed::DataTypeIndex(dtype_));
    }
    if (rc != 0)
      return INFINI_OPS_FAILURE(
          "NineToothed `ReshapeAndCacheFlash` launch failed", rc);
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

#ifdef WITH_MOORE
template <>
class Operator<ReshapeAndCacheFlash, Device::Type::kMoore, 9>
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

  static bool prefers(const Tensor& key, const Tensor& value,
                      const Tensor& slots, const Tensor& k_scale,
                      const Tensor& v_scale, const std::string& mode,
                      const Tensor& key_cache, const Tensor& value_cache) {
    if (!supports(key, value, slots, k_scale, v_scale, mode, key_cache,
                  value_cache)) {
      return false;
    }
#ifdef INFINI_HAS_CUSTOM_KERNELS
    // Prefer the measured single-tile BF16 path only when the AOT unit-stride
    // variant can run. Keep other layouts on the native strided implementation.
    constexpr std::size_t kRowWidth = 512;
    if (key.dtype() != DataType::kBFloat16 ||
        key.size(1) * key.size(2) != kRowWidth || !key_cache.IsContiguous() ||
        !value_cache.IsContiguous()) {
      return false;
    }
    for (const auto* tensor :
         {&key, &value, &slots, &key_cache, &value_cache}) {
      if (reinterpret_cast<std::uintptr_t>(tensor->data()) % 16 != 0) {
        return false;
      }
    }
#endif
    return true;
  }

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
