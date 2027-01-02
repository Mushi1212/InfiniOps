#ifndef INFINI_OPS_NINETOOTHED_FLASH_ATTN_VARLEN_FUNC_H_
#define INFINI_OPS_NINETOOTHED_FLASH_ATTN_VARLEN_FUNC_H_

#include <cmath>
#include <cstdint>
#include <optional>
#include <vector>

#include "base/flash_attn_varlen_func.h"
#include "common/operator_check.h"
#include "flash_attn_varlen_func/infini_ops_ninetoothed_flash_attn_varlen_func.h"
#include "operator.h"

namespace infini::ops {

template <Device::Type device_type>
class NineToothedFlashAttnVarlenFunc : public FlashAttnVarlenFunc {
 public:
  static constexpr int64_t kMaxShortSeqLen = 64;

  static bool supports(
      const Tensor q, const Tensor k, const Tensor v, const Tensor cu_seqlens_q,
      const Tensor cu_seqlens_k, const std::optional<Tensor> alibi_slopes,
      const std::optional<Tensor> block_table, const int64_t max_seqlen_q,
      const int64_t max_seqlen_k, const double dropout_p,
      const std::optional<double> softmax_scale, const bool causal,
      const std::vector<int64_t> window_size, const double softcap,
      const bool deterministic, const bool return_attn_probs, Tensor out,
      std::optional<Tensor> softmax_lse, std::optional<Tensor> s_dmask) {
    if (!FlashAttnVarlenFunc::supports(
            q, k, v, cu_seqlens_q, cu_seqlens_k, alibi_slopes, block_table,
            max_seqlen_q, max_seqlen_k, dropout_p, softmax_scale, causal,
            window_size, softcap, deterministic, return_attn_probs, out,
            softmax_lse, s_dmask)) {
      return false;
    }
    if (!causal || alibi_slopes.has_value() || return_attn_probs ||
        softmax_lse.has_value() || s_dmask.has_value() || dropout_p != 0.0 ||
        softcap != 0.0 || deterministic) {
      return false;
    }
    if (window_size.size() != 2 || window_size[0] != -1 ||
        window_size[1] != -1) {
      return false;
    }
    if (max_seqlen_q <= 0 || max_seqlen_k <= 0) {
      return false;
    }
    if constexpr (device_type == Device::Type::kMetax) {
      if (max_seqlen_q > kMaxShortSeqLen || max_seqlen_k > kMaxShortSeqLen) {
        return false;
      }
    }
    const auto d = q.size(2);
    if ((d != 64 && d != 128) || k.size(-1) != d || v.size(-1) != d ||
        out.size(2) != d) {
      return false;
    }
    if (q.strides()[2] != 1 || out.strides()[2] != 1 ||
        q.strides()[0] % 16 != 0 || q.strides()[1] % 16 != 0 ||
        out.strides()[0] % 16 != 0 || out.strides()[1] % 16 != 0) {
      return false;
    }
    if (block_table.has_value()) {
      if (k.ndim() != 4 || v.ndim() != 4 || k.size(1) <= 0 ||
          k.size(1) != v.size(1) || !block_table->IsContiguous() ||
          block_table->size(1) < 1) {
        return false;
      }
      if (block_table->size(1) > 1 && k.size(1) % 32 != 0) {
        return false;
      }
      if (k.strides()[3] != 1 || v.strides()[3] != 1 ||
          k.strides()[0] % 16 != 0 || k.strides()[1] % 16 != 0 ||
          k.strides()[2] % 16 != 0 || v.strides()[0] % 16 != 0 ||
          v.strides()[1] % 16 != 0 || v.strides()[2] % 16 != 0) {
        return false;
      }
    } else {
      if (k.ndim() != 3 || v.ndim() != 3 || k.strides()[2] != 1 ||
          v.strides()[2] != 1 || k.strides()[0] % 16 != 0 ||
          k.strides()[1] % 16 != 0 || v.strides()[0] % 16 != 0 ||
          v.strides()[1] % 16 != 0) {
        return false;
      }
    }
    return true;
  }

  static bool supports(const Tensor, const Tensor, const Tensor, const Tensor,
                       const Tensor, const int64_t, const int64_t, Tensor) {
    return false;
  }

  using FlashAttnVarlenFunc::FlashAttnVarlenFunc;
  using FlashAttnVarlenFunc::operator();

  void operator()(const Tensor q, const Tensor k, const Tensor v,
                  const Tensor cu_seqlens_q, const Tensor cu_seqlens_k,
                  const std::optional<Tensor> alibi_slopes,
                  const std::optional<Tensor> block_table,
                  const int64_t max_seqlen_q, const int64_t max_seqlen_k,
                  const double dropout_p,
                  const std::optional<double> softmax_scale, const bool causal,
                  const std::vector<int64_t> window_size, const double softcap,
                  const bool deterministic, const bool return_attn_probs,
                  Tensor out, std::optional<Tensor> softmax_lse,
                  std::optional<Tensor> s_dmask) const override {
    (void)alibi_slopes;
    (void)max_seqlen_k;
    (void)dropout_p;
    (void)causal;
    (void)window_size;
    (void)softcap;
    (void)deterministic;
    (void)return_attn_probs;
    (void)softmax_lse;
    (void)s_dmask;

    const int32_t B = static_cast<int32_t>(cu_seqlens_q.size(0) - 1);
    const int32_t H = static_cast<int32_t>(q.size(1));
    const int32_t H_KV = static_cast<int32_t>(k.size(-2));
    const int32_t D = static_cast<int32_t>(q.size(2));
    const int32_t dtype_code = (q.dtype() == DataType::kFloat16) ? 0 : 1;
    const float scale = static_cast<float>(
        softmax_scale.value_or(1.0 / std::sqrt(static_cast<double>(D))));
    const int32_t has_bt = block_table.has_value() ? 1 : 0;
    const void* bt_ptr = has_bt ? block_table->data() : nullptr;
    const int32_t stride_bt_b =
        has_bt ? static_cast<int32_t>(block_table->strides()[0]) : 0;
    const int32_t page_size = has_bt ? static_cast<int32_t>(k.size(1))
                                     : static_cast<int32_t>(k.size(0));

    const int32_t stride_kb = has_bt ? static_cast<int32_t>(k.strides()[0]) : 0;
    const int32_t stride_ks =
        static_cast<int32_t>(has_bt ? k.strides()[1] : k.strides()[0]);
    const int32_t stride_kh =
        static_cast<int32_t>(has_bt ? k.strides()[2] : k.strides()[1]);
    const int32_t stride_vb = has_bt ? static_cast<int32_t>(v.strides()[0]) : 0;
    const int32_t stride_vs =
        static_cast<int32_t>(has_bt ? v.strides()[1] : v.strides()[0]);
    const int32_t stride_vh =
        static_cast<int32_t>(has_bt ? v.strides()[2] : v.strides()[1]);

    const int rc = launch_infini_ops_ninetoothed_flash_attn_varlen_func(
        stream_, q.data(), k.data(), v.data(), out.data(), cu_seqlens_q.data(),
        cu_seqlens_k.data(), bt_ptr, B, H, H_KV, D, dtype_code,
        static_cast<int32_t>(max_seqlen_q),
        static_cast<int32_t>(q.strides()[0]),
        static_cast<int32_t>(q.strides()[1]), stride_kb, stride_ks, stride_kh,
        stride_vb, stride_vs, stride_vh, static_cast<int32_t>(out.strides()[0]),
        static_cast<int32_t>(out.strides()[1]), has_bt, stride_bt_b, page_size,
        scale);
    if (rc != 0)
      return INFINI_OPS_FAILURE(
          "NineToothed `FlashAttnVarlenFunc` launch failed", rc);
  }
};

#if defined(WITH_MOORE)
template <>
class Operator<FlashAttnVarlenFunc, Device::Type::kMoore, 9>
    : public NineToothedFlashAttnVarlenFunc<Device::Type::kMoore> {
 public:
  using NineToothedFlashAttnVarlenFunc<
      Device::Type::kMoore>::NineToothedFlashAttnVarlenFunc;
};
#endif

#if defined(WITH_METAX)
template <>
class Operator<FlashAttnVarlenFunc, Device::Type::kMetax, 9>
    : public NineToothedFlashAttnVarlenFunc<Device::Type::kMetax> {
 public:
  using NineToothedFlashAttnVarlenFunc<
      Device::Type::kMetax>::NineToothedFlashAttnVarlenFunc;
};
#endif

#if defined(WITH_NVIDIA)
template <>
class Operator<FlashAttnVarlenFunc, Device::Type::kNvidia, 9>
    : public NineToothedFlashAttnVarlenFunc<Device::Type::kNvidia> {
 public:
  using NineToothedFlashAttnVarlenFunc<
      Device::Type::kNvidia>::NineToothedFlashAttnVarlenFunc;
};
#endif

#if defined(WITH_ILUVATAR)
template <>
class Operator<FlashAttnVarlenFunc, Device::Type::kIluvatar, 9>
    : public NineToothedFlashAttnVarlenFunc<Device::Type::kIluvatar> {
 public:
  using NineToothedFlashAttnVarlenFunc<
      Device::Type::kIluvatar>::NineToothedFlashAttnVarlenFunc;
};
#endif

}  // namespace infini::ops

#endif
