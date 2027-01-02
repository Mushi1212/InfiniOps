#ifndef INFINI_OPS_NINETOOTHED_FLASH_ATTN_WITH_KVCACHE_H_
#define INFINI_OPS_NINETOOTHED_FLASH_ATTN_WITH_KVCACHE_H_

#include <cmath>
#include <cstdint>
#include <optional>
#include <type_traits>
#include <vector>

#include "base/flash_attn_with_kvcache.h"
#include "common/operator_check.h"
#include "flash_attn_with_kvcache/infini_ops_ninetoothed_flash_attn_with_kvcache.h"
#include "operator.h"
#if defined(WITH_ASCEND)
#include "ascend_vision_fa/infini_ops_ninetoothed_ascend_vision_fa.h"
#include "native/ascend/workspace_pool_.h"
#endif

namespace infini::ops {

template <Device::Type device_type>
class NineToothedFlashAttnWithKvcache : public FlashAttnWithKvcache {
 public:
  template <typename Lengths>
  static bool supports(const Tensor q, Tensor k_cache, Tensor v_cache,
                       const std::optional<Tensor> k,
                       const std::optional<Tensor> v,
                       const std::optional<Tensor> rotary_cos,
                       const std::optional<Tensor> rotary_sin,
                       const Lengths cache_seqlens,
                       const std::optional<Tensor> cache_batch_idx,
                       const std::optional<Tensor> cache_leftpad,
                       const std::optional<Tensor> block_table,
                       const std::optional<Tensor> alibi_slopes,
                       const std::optional<double> softmax_scale,
                       const bool causal,
                       const std::vector<int64_t> window_size,
                       const double softcap, const bool rotary_interleaved,
                       const int64_t num_splits, const bool return_softmax_lse,
                       Tensor out, std::optional<Tensor> softmax_lse) {
    if (!FlashAttnWithKvcache::supports(
            q, k_cache, v_cache, k, v, rotary_cos, rotary_sin, cache_seqlens,
            cache_batch_idx, cache_leftpad, block_table, alibi_slopes,
            softmax_scale, causal, window_size, softcap, rotary_interleaved,
            num_splits, return_softmax_lse, out, softmax_lse)) {
      return false;
    }
    if constexpr (std::is_convertible_v<Lengths, int64_t>) {
      return false;
    } else {
      if constexpr (device_type == Device::Type::kAscend) {
        if (q.size(1) > 1) {
          // Only full, unmasked self-attention. No cache updates or GQA.
          return !causal && !block_table && !cache_seqlens && !k && !v &&
                 !rotary_cos && !rotary_sin && !cache_batch_idx &&
                 !cache_leftpad && !alibi_slopes && !softmax_lse &&
                 !return_softmax_lse && softcap == 0.0 && num_splits == 0 &&
                 window_size.size() == 2 && window_size[0] == -1 &&
                 window_size[1] == -1 && q.dtype() == DataType::kBFloat16 &&
                 q.size(3) <= 128 && q.shape() == k_cache.shape() &&
                 q.shape() == v_cache.shape() && out.IsContiguous();
        }
      }
#ifdef INFINI_ILUVATAR_VISION_FA
      if constexpr (device_type == Device::Type::kIluvatar) {
        if (q.size(1) > 1) {
          const auto packed = [](const Tensor& x) {
            return x.size(1) == 1026 && x.size(2) == 16 && x.size(3) == 72 &&
                   x.stride(0) == 3545856 && x.stride(1) == 3456 &&
                   x.stride(2) == 72 && x.stride(3) == 1 &&
                   reinterpret_cast<uintptr_t>(x.data()) % 16 == 0;
          };
          return !causal && !block_table && !cache_seqlens && !k && !v &&
                 !rotary_cos && !rotary_sin && !cache_batch_idx &&
                 !cache_leftpad && !alibi_slopes && !softmax_lse &&
                 !return_softmax_lse && softcap == 0.0 && num_splits == 0 &&
                 window_size.size() == 2 && window_size[0] == -1 &&
                 window_size[1] == -1 && q.dtype() == DataType::kBFloat16 &&
                 q.shape() == k_cache.shape() && q.shape() == v_cache.shape() &&
                 packed(q) && packed(k_cache) && packed(v_cache) &&
                 out.IsContiguous() &&
                 reinterpret_cast<uintptr_t>(out.data()) % 16 == 0;
        }
      }
#endif
      if (!cache_seqlens.has_value() ||
          cache_seqlens->dtype() != DataType::kInt32 ||
          cache_seqlens->ndim() != 1 || !cache_seqlens->IsContiguous()) {
        return false;
      }
    }
    if (q.size(1) != 1) return false;
    if (k.has_value() || v.has_value() || rotary_cos.has_value() ||
        rotary_sin.has_value() || cache_batch_idx.has_value() ||
        cache_leftpad.has_value() || alibi_slopes.has_value() ||
        softmax_lse.has_value() || return_softmax_lse) {
      return false;
    }
    if (window_size.size() != 2 || window_size[0] != -1 ||
        window_size[1] != -1 || softcap != 0.0 || num_splits != 0) {
      return false;
    }
    const auto d = q.size(3);
    if ((d != 64 && d != 128) || k_cache.size(3) != d || v_cache.size(3) != d) {
      return false;
    }
    if (q.strides()[3] != 1 || k_cache.strides()[3] != 1 ||
        v_cache.strides()[3] != 1 || out.strides()[3] != 1) {
      return false;
    }
    if (q.strides()[0] % 16 != 0 || q.strides()[2] % 16 != 0 ||
        k_cache.strides()[0] % 16 != 0 || k_cache.strides()[1] % 16 != 0 ||
        k_cache.strides()[2] % 16 != 0 || v_cache.strides()[0] % 16 != 0 ||
        v_cache.strides()[1] % 16 != 0 || v_cache.strides()[2] % 16 != 0 ||
        out.strides()[0] % 16 != 0 || out.strides()[2] % 16 != 0) {
      return false;
    }
    if (q.size(2) % k_cache.size(2) != 0) return false;
    if (k_cache.size(1) <= 0 || k_cache.size(1) != v_cache.size(1)) {
      return false;
    }
    if (block_table.has_value()) {
      if (block_table->ndim() != 2 || block_table->size(1) < 1 ||
          block_table->dtype() != DataType::kInt32 ||
          !block_table->IsContiguous()) {
        return false;
      }
      constexpr Tensor::Size kMinPageDiv =
          (device_type == Device::Type::kAscend) ? 128 : 64;
      if (block_table->size(1) > 1 && k_cache.size(1) % kMinPageDiv != 0) {
        return false;
      }
    }
    return true;
  }

  static bool supports(const Tensor, Tensor, Tensor, Tensor) { return false; }

  NineToothedFlashAttnWithKvcache(const Tensor q, Tensor k_cache,
                                  Tensor v_cache, Tensor out)
      : FlashAttnWithKvcache(q, k_cache, v_cache, out),
        required_workspace_bytes_(ComputeSplitKvWorkspaceBytes(q)) {}

  NineToothedFlashAttnWithKvcache(
      const Tensor q, Tensor k_cache, Tensor v_cache,
      const std::optional<Tensor> k, const std::optional<Tensor> v,
      const std::optional<Tensor> rotary_cos,
      const std::optional<Tensor> rotary_sin, const int64_t cache_seqlens,
      const std::optional<Tensor> cache_batch_idx,
      const std::optional<Tensor> cache_leftpad,
      const std::optional<Tensor> block_table,
      const std::optional<Tensor> alibi_slopes,
      const std::optional<double> softmax_scale, const bool causal,
      const std::vector<int64_t> window_size, const double softcap,
      const bool rotary_interleaved, const int64_t num_splits,
      const bool return_softmax_lse, Tensor out,
      std::optional<Tensor> softmax_lse)
      : FlashAttnWithKvcache(q, k_cache, v_cache, k, v, rotary_cos, rotary_sin,
                             cache_seqlens, cache_batch_idx, cache_leftpad,
                             block_table, alibi_slopes, softmax_scale, causal,
                             window_size, softcap, rotary_interleaved,
                             num_splits, return_softmax_lse, out, softmax_lse),
        required_workspace_bytes_(ComputeSplitKvWorkspaceBytes(q)) {}

  NineToothedFlashAttnWithKvcache(
      const Tensor q, Tensor k_cache, Tensor v_cache,
      const std::optional<Tensor> k, const std::optional<Tensor> v,
      const std::optional<Tensor> rotary_cos,
      const std::optional<Tensor> rotary_sin,
      const std::optional<Tensor> cache_seqlens,
      const std::optional<Tensor> cache_batch_idx,
      const std::optional<Tensor> cache_leftpad,
      const std::optional<Tensor> block_table,
      const std::optional<Tensor> alibi_slopes,
      const std::optional<double> softmax_scale, const bool causal,
      const std::vector<int64_t> window_size, const double softcap,
      const bool rotary_interleaved, const int64_t num_splits,
      const bool return_softmax_lse, Tensor out,
      std::optional<Tensor> softmax_lse)
      : FlashAttnWithKvcache(q, k_cache, v_cache, k, v, rotary_cos, rotary_sin,
                             cache_seqlens, cache_batch_idx, cache_leftpad,
                             block_table, alibi_slopes, softmax_scale, causal,
                             window_size, softcap, rotary_interleaved,
                             num_splits, return_softmax_lse, out, softmax_lse),
        required_workspace_bytes_(ComputeSplitKvWorkspaceBytes(q)) {}

  using FlashAttnWithKvcache::operator();

  std::size_t workspace_size_in_bytes() const override {
    return required_workspace_bytes_;
  }

  void operator()(const Tensor, Tensor, Tensor, const std::optional<Tensor>,
                  const std::optional<Tensor>, const std::optional<Tensor>,
                  const std::optional<Tensor>, const int64_t,
                  const std::optional<Tensor>, const std::optional<Tensor>,
                  const std::optional<Tensor>, const std::optional<Tensor>,
                  const std::optional<double>, const bool,
                  const std::vector<int64_t>, const double, const bool,
                  const int64_t, const bool, Tensor,
                  std::optional<Tensor>) const override {
    return INFINI_OPS_FAILURE(
        "NineToothed `FlashAttnWithKvcache` requires a `cache_seqlens` tensor",
        -1);
  }

  void operator()(const Tensor q, Tensor k_cache, Tensor v_cache,
                  const std::optional<Tensor> k, const std::optional<Tensor> v,
                  const std::optional<Tensor> rotary_cos,
                  const std::optional<Tensor> rotary_sin,
                  const std::optional<Tensor> cache_seqlens,
                  const std::optional<Tensor> cache_batch_idx,
                  const std::optional<Tensor> cache_leftpad,
                  const std::optional<Tensor> block_table,
                  const std::optional<Tensor> alibi_slopes,
                  const std::optional<double> softmax_scale, const bool causal,
                  const std::vector<int64_t> window_size, const double softcap,
                  const bool rotary_interleaved, const int64_t num_splits,
                  const bool return_softmax_lse, Tensor out,
                  std::optional<Tensor> softmax_lse) const override {
    (void)k;
    (void)v;
    (void)rotary_cos;
    (void)rotary_sin;
    (void)cache_batch_idx;
    (void)cache_leftpad;
    (void)alibi_slopes;
    (void)causal;
    (void)window_size;
    (void)softcap;
    (void)rotary_interleaved;
    (void)num_splits;
    (void)return_softmax_lse;
    (void)softmax_lse;

    const int32_t B = static_cast<int32_t>(q.size(0));
    const int32_t H = static_cast<int32_t>(q.size(2));
    const int32_t H_KV = static_cast<int32_t>(k_cache.size(2));
    const int32_t D = static_cast<int32_t>(q.size(3));
    const int32_t dtype_code = (q.dtype() == DataType::kFloat16) ? 0 : 1;
    const float scale = static_cast<float>(
        softmax_scale.value_or(1.0 / std::sqrt(static_cast<double>(D))));
#if defined(WITH_ASCEND)
    if constexpr (device_type == Device::Type::kAscend) {
      if (q.size(1) > 1) {
        int32_t strides[9];
        int i = 0;
        for (const auto* tensor : {&q, static_cast<const Tensor*>(&k_cache),
                                   static_cast<const Tensor*>(&v_cache)}) {
          for (int dim = 0; dim < 3; ++dim)
            strides[i++] = static_cast<int32_t>(tensor->strides()[dim]);
        }
        auto& arena = ascend::GetWorkspacePool().Ensure(
            stream_, vision_fa_workspace(), "vision_fa");
        const int rc = launch_vision_fa(stream_, q.data(), k_cache.data(),
                                        v_cache.data(), out.data(), arena.buf,
                                        B, q.size(1), H, D, strides, scale);
        if (rc != 0)
          return INFINI_OPS_FAILURE(
              "Ascend vision FlashAttention launch failed", rc);
        return;
      }
    }
#endif
    const int32_t has_bt = block_table.has_value() ? 1 : 0;
    const void* bt_ptr = has_bt ? block_table->data() : nullptr;
    const int32_t stride_bt_b =
        has_bt ? static_cast<int32_t>(block_table->strides()[0]) : 0;
    const int32_t page_size = static_cast<int32_t>(k_cache.size(1));

    const int rc = launch_infini_ops_ninetoothed_flash_attn_with_kvcache(
        stream_, q.data(), k_cache.data(), v_cache.data(), out.data(),
        cache_seqlens ? cache_seqlens->data() : nullptr, bt_ptr, workspace_,
        workspace_size_in_bytes_, B, H, H_KV, D, dtype_code,
        static_cast<int32_t>(q.strides()[0]),
        static_cast<int32_t>(q.strides()[2]),
        static_cast<int32_t>(k_cache.strides()[0]),
        static_cast<int32_t>(k_cache.strides()[1]),
        static_cast<int32_t>(k_cache.strides()[2]),
        static_cast<int32_t>(v_cache.strides()[0]),
        static_cast<int32_t>(v_cache.strides()[1]),
        static_cast<int32_t>(v_cache.strides()[2]),
        static_cast<int32_t>(out.strides()[0]),
        static_cast<int32_t>(out.strides()[2]), scale, has_bt, stride_bt_b,
        page_size);
    if (rc != 0)
      return INFINI_OPS_FAILURE(
          "NineToothed `FlashAttnWithKvcache` launch failed", rc);
  }

 private:
  static std::size_t AlignUp256(std::size_t n) {
    return (n + 255U) & ~static_cast<std::size_t>(255U);
  }

  static std::size_t ComputeSplitKvWorkspaceBytes(const Tensor& q) {
    if constexpr (device_type == Device::Type::kAscend) return 0;
    if (q.ndim() != 4 || q.size(1) != 1) return 0;
    const std::size_t bh = q.size(0) * q.size(2);
    const std::size_t d = q.size(3);
    if (bh == 0 || d == 0) return 0;
    const std::size_t num_splits = (bh <= 32) ? 16U : 8U;
    const std::size_t mid_o_bytes =
        AlignUp256(bh * num_splits * d * sizeof(float));
    const std::size_t mid_ml_bytes =
        AlignUp256(bh * num_splits * sizeof(float));
    return mid_o_bytes + 2U * mid_ml_bytes;
  }

  std::size_t required_workspace_bytes_{0};
};

#if defined(WITH_MOORE)
template <>
class Operator<FlashAttnWithKvcache, Device::Type::kMoore, 9>
    : public NineToothedFlashAttnWithKvcache<Device::Type::kMoore> {
 public:
  using NineToothedFlashAttnWithKvcache<
      Device::Type::kMoore>::NineToothedFlashAttnWithKvcache;
};
#endif

#if defined(WITH_METAX)
template <>
class Operator<FlashAttnWithKvcache, Device::Type::kMetax, 9>
    : public NineToothedFlashAttnWithKvcache<Device::Type::kMetax> {
 public:
  using NineToothedFlashAttnWithKvcache<
      Device::Type::kMetax>::NineToothedFlashAttnWithKvcache;
};
#endif

#if defined(WITH_NVIDIA)
template <>
class Operator<FlashAttnWithKvcache, Device::Type::kNvidia, 9>
    : public NineToothedFlashAttnWithKvcache<Device::Type::kNvidia> {
 public:
  using NineToothedFlashAttnWithKvcache<
      Device::Type::kNvidia>::NineToothedFlashAttnWithKvcache;
};
#endif

#if defined(WITH_ILUVATAR)
template <>
class Operator<FlashAttnWithKvcache, Device::Type::kIluvatar, 9>
    : public NineToothedFlashAttnWithKvcache<Device::Type::kIluvatar> {
 public:
  using NineToothedFlashAttnWithKvcache<
      Device::Type::kIluvatar>::NineToothedFlashAttnWithKvcache;
};
#endif

#if defined(WITH_ASCEND)
template <>
class Operator<FlashAttnWithKvcache, Device::Type::kAscend, 9>
    : public NineToothedFlashAttnWithKvcache<Device::Type::kAscend> {
 public:
  using NineToothedFlashAttnWithKvcache<
      Device::Type::kAscend>::NineToothedFlashAttnWithKvcache;
};
#endif

}  // namespace infini::ops

#endif
