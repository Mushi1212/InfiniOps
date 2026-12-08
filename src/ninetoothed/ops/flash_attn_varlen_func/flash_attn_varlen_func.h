#ifndef INFINI_OPS_NINETOOTHED_FLASH_ATTN_VARLEN_FUNC_H_
#define INFINI_OPS_NINETOOTHED_FLASH_ATTN_VARLEN_FUNC_H_

#include <cassert>
#include <cmath>
#include <cstdint>
#include <optional>
#include <vector>

#include "base/flash_attn_varlen_func.h"
#include "flash_attn_varlen_func/infini_ops_ninetoothed_flash_attn_varlen_func.h"
#include "operator.h"

#if defined(WITH_ASCEND)
#include "native/ascend/workspace_pool_.h"
#endif

namespace infini::ops {

template <Device::Type device_type>
class NineToothedFlashAttnVarlenFunc : public FlashAttnVarlenFunc {
 public:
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
    if (alibi_slopes.has_value() || block_table.has_value() ||
        return_attn_probs || softmax_lse.has_value() || s_dmask.has_value()) {
      return false;
    }
    if (window_size.size() != 2 || window_size[0] != -1 ||
        window_size[1] != -1 || dropout_p != 0.0 || softcap != 0.0 ||
        deterministic) {
      return false;
    }
    const auto d = q.size(2);
    if ((d != 64 && d != 128) || k.size(2) != d || v.size(2) != d ||
        out.size(2) != d) {
      return false;
    }
    if (q.strides()[2] != 1 || k.strides()[2] != 1 || v.strides()[2] != 1 ||
        out.strides()[2] != 1) {
      return false;
    }
    if (q.size(1) % k.size(1) != 0) {
      return false;
    }
    return true;
  }

  static bool supports(const Tensor q, const Tensor k, const Tensor v,
                       const Tensor cu_seqlens_q, const Tensor cu_seqlens_k,
                       const int64_t max_seqlen_q, const int64_t max_seqlen_k,
                       Tensor out) {
    return supports(q, k, v, cu_seqlens_q, cu_seqlens_k, std::nullopt,
                    std::nullopt, max_seqlen_q, max_seqlen_k, 0.0, std::nullopt,
                    false, {-1, -1}, 0.0, false, false, out, std::nullopt,
                    std::nullopt);
  }

  using FlashAttnVarlenFunc::FlashAttnVarlenFunc;
  using FlashAttnVarlenFunc::operator();

  bool capture_safe() const override { return true; }

  void operator()(
      const Tensor q, const Tensor k, const Tensor v, const Tensor cu_seqlens_q,
      const Tensor cu_seqlens_k, const std::optional<Tensor> alibi_slopes,
      const std::optional<Tensor> block_table, const int64_t max_seqlen_q,
      const int64_t max_seqlen_k, const double dropout_p,
      const std::optional<double> softmax_scale, const bool causal,
      const std::vector<int64_t> window_size, const double softcap,
      const bool deterministic, const bool return_attn_probs, Tensor out,
      std::optional<Tensor> softmax_lse,
      std::optional<Tensor> s_dmask) const override {
    (void)alibi_slopes;
    (void)block_table;
    (void)max_seqlen_k;
    (void)dropout_p;
    (void)window_size;
    (void)softcap;
    (void)deterministic;
    (void)return_attn_probs;
    (void)softmax_lse;
    (void)s_dmask;

    const int32_t B = static_cast<int32_t>(cu_seqlens_q.size(0) - 1);
    const int32_t H = static_cast<int32_t>(q.size(1));
    const int32_t H_KV = static_cast<int32_t>(k.size(1));
    const int32_t D = static_cast<int32_t>(q.size(2));
    const int32_t dtype_code = (q.dtype() == DataType::kFloat16) ? 0 : 1;
    const float scale = static_cast<float>(
        softmax_scale.value_or(1.0 / std::sqrt(static_cast<double>(D))));

    void* ws_ptr = nullptr;
#if defined(WITH_ASCEND)
    const uint64_t ws_bytes =
        workspace_infini_ops_ninetoothed_flash_attn_varlen_func(
            B, H, static_cast<int32_t>(max_seqlen_q), D, dtype_code);
    if (ws_bytes > 0) {
      auto& arena = ascend::GetWorkspacePool().Ensure(
          static_cast<aclrtStream>(stream_), ws_bytes, "nt_fa_varlen");
      ws_ptr = arena.buf;
    }
#endif

    const int rc = launch_infini_ops_ninetoothed_flash_attn_varlen_func(
        stream_, ws_ptr, q.data(), k.data(), v.data(), out.data(),
        cu_seqlens_q.data(), cu_seqlens_k.data(), B, H, H_KV,
        static_cast<int32_t>(max_seqlen_q), D, dtype_code,
        static_cast<int32_t>(q.strides()[0]),
        static_cast<int32_t>(q.strides()[1]),
        static_cast<int32_t>(k.strides()[0]),
        static_cast<int32_t>(k.strides()[1]),
        static_cast<int32_t>(v.strides()[0]),
        static_cast<int32_t>(v.strides()[1]),
        static_cast<int32_t>(out.strides()[0]),
        static_cast<int32_t>(out.strides()[1]), causal ? 1 : 0, scale);
    assert(rc == 0);
    (void)rc;
  }
};

#if defined(WITH_ASCEND)
template <>
class Operator<FlashAttnVarlenFunc, Device::Type::kAscend, 9>
    : public NineToothedFlashAttnVarlenFunc<Device::Type::kAscend> {
 public:
  using NineToothedFlashAttnVarlenFunc<
      Device::Type::kAscend>::NineToothedFlashAttnVarlenFunc;
};
#endif

}  // namespace infini::ops

#endif
