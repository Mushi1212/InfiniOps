#pragma once

#include <algorithm>
#include <string>

#include "base/causal_conv1d.h"

#ifdef INFINI_HAS_CUSTOM_KERNELS
#include "acl/acl.h"
#include "aclrtlaunch_causal_conv1d.h"

namespace infini::ops {
template <>
class Operator<CausalConv1d, Device::Type::kAscend> : public CausalConv1d {
 public:
  Operator(const Tensor qkv, const Tensor weight, Tensor conv_state,
           const std::optional<Tensor> bias,
           const std::optional<Tensor> cu_seqlens,
           const std::optional<Tensor> initial_state_indices,
           const std::optional<Tensor> final_state_indices, Tensor out,
           std::optional<Tensor> final_conv_state)
      : CausalConv1d(qkv, weight, conv_state, bias, cu_seqlens,
                     initial_state_indices, final_state_indices, out,
                     final_conv_state) {
    if (device_.type() != Device::Type::kAscend || weight.size(2) != 4 ||
        conv_state.size(2) != 3 ||
        final_state_indices.has_value() == final_conv_state.has_value())
      throw std::invalid_argument(
          "Ascend causal conv requires K4, state length 3 and one destination");
    if (dtype_ != DataType::kFloat32 && dtype_ != DataType::kFloat16 &&
        dtype_ != DataType::kBFloat16)
      throw std::invalid_argument("Unsupported causal conv dtype");
  }

  void operator()(const Tensor qkv, const Tensor weight, Tensor conv_state,
                  const std::optional<Tensor> bias,
                  const std::optional<Tensor> cu_seqlens,
                  const std::optional<Tensor> initial_state_indices,
                  const std::optional<Tensor> final_state_indices, Tensor out,
                  std::optional<Tensor> final_conv_state) const override {
    const Views views{qkv, weight, conv_state, bias, cu_seqlens,
                      initial_state_indices, final_state_indices, out,
                      final_conv_state};
    for (size_t i = 0; i < views.size(); ++i) {
      const auto& v = views[i];
      if (v.has_value() != metadata_[i].has_value() ||
          (v && (!std::equal_to<Tensor>{}(*v, *metadata_[i]) ||
                 (v->numel() && !v->data()))))
        throw std::invalid_argument("Invalid causal conv tensor after Make");
    }
    if (!requests_ || !channels_) return;
    auto ptr = [&](size_t i) -> void* {
      return views[i] ? const_cast<void*>(views[i]->data()) : nullptr;
    };
    auto wide = [&](size_t i) -> int32_t {
      return views[i] && views[i]->dtype() == DataType::kInt64;
    };
    const auto& x = qkv.strides();
    const auto& w = weight.strides();
    const auto& s = conv_state.strides();
    const auto& y = out.strides();
    const auto& f = final_conv_state ? final_conv_state->strides() : s;
    const int32_t dtype = dtype_ == DataType::kFloat32 ? 0
                          : dtype_ == DataType::kFloat16 ? 1 : 2;
    const uint32_t blocks =
        std::min<size_t>(48, requests_ * ((channels_ + 31) / 32));
    auto status = aclrtlaunch_causal_conv1d(
        blocks, static_cast<aclrtStream>(stream_), ptr(0), ptr(1), ptr(2),
        ptr(3), ptr(4), ptr(5), ptr(6), ptr(7), ptr(final_state_indices ? 2 : 8),
        dtype, wide(4), wide(5), wide(6), static_cast<int64_t>(requests_),
        static_cast<int64_t>(tokens_), static_cast<int64_t>(channels_),
        static_cast<int64_t>(pool_), x[0], x[1], x[2], w[0], w[2], s[0], s[1],
        s[2], bias ? bias->stride(0) : 0, y[0], y[1], y[2], f[0], f[1], f[2]);
    if (status != ACL_SUCCESS)
      throw std::runtime_error("CausalConv1d launch failed with ACL status " +
                               std::to_string(status));
  }
};
}  // namespace infini::ops
#endif
