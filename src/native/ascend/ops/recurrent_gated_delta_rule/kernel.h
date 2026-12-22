#pragma once

#include <algorithm>
#include <string>

#include "base/recurrent_gated_delta_rule.h"

#ifdef INFINI_HAS_CUSTOM_KERNELS
#include "acl/acl.h"
#include "aclrtlaunch_gated_delta_rule.h"

namespace infini::ops {
namespace ascend::delta {
// Common launch order follows ChunkGatedDeltaRule. Decode inserts an empty cu.
using Views = std::array<std::optional<Tensor>, 11>;

inline int32_t FloatId(DataType type) {
  switch (type) {
    case DataType::kFloat32: return 0;
    case DataType::kFloat16: return 1;
    case DataType::kBFloat16: return 2;
    default: throw std::invalid_argument("Unsupported Ascend delta dtype");
  }
}

inline void CheckLayout(const Tensor& q, const Tensor& k, const Tensor& v,
                        const Tensor& out, bool indexed, bool separate) {
  if (q.device().type() != Device::Type::kAscend || !q.size(2) || !v.size(2) ||
      v.size(2) % q.size(2) || !v.size(3) || !q.size(3) || q.size(3) > 512 ||
      indexed == separate)
    throw std::invalid_argument(
        "Invalid Ascend delta layout or Dk outside [1, 512]");
  for (auto* t : {&q, &k, &v, &out})
    if (t->numel() && t->stride(3) != 1)
      throw std::invalid_argument(
          "Delta innermost data dimension must be contiguous");
}

inline void Launch(const Views& tensors, size_t requests, bool norm,
                   bool recurrent, aclrtStream stream) {
  if (!requests) return;
  auto ptr = [&](size_t i) -> void* {
    return tensors[i] ? const_cast<void*>(tensors[i]->data()) : nullptr;
  };
  auto wide = [&](size_t i) -> int32_t {
    return tensors[i] && tensors[i]->dtype() == DataType::kInt64;
  };
  const auto& q = *tensors[0];
  const auto& v = *tensors[2];
  const auto& state = *tensors[5];
  const size_t dest = tensors[8] ? 5 : 10;
  const auto qs = q.strides();
  const auto ks = tensors[1]->strides();
  const auto vs = v.strides();
  const auto gs = tensors[3]->strides();
  const auto bs = tensors[4]->strides();
  const auto ss = state.strides();
  const auto os = tensors[9]->strides();
  const auto fs = tensors[dest]->strides();
  const size_t tiles = (v.size(3) + 15) / 16;
  const uint32_t blocks = std::min<size_t>(48, requests * v.size(2) * tiles);
  auto status = aclrtlaunch_gated_delta_rule(
      blocks, stream, ptr(0), ptr(1), ptr(2), ptr(3), ptr(4), ptr(5), ptr(6),
      ptr(7), ptr(8), ptr(9), ptr(dest), FloatId(q.dtype()),
      FloatId(tensors[3]->dtype()), wide(6), wide(7), wide(8),
      static_cast<int32_t>(norm), static_cast<int32_t>(recurrent),
      static_cast<int64_t>(requests), static_cast<int64_t>(q.size(1)),
      static_cast<int64_t>(state.size(0)), static_cast<int64_t>(v.size(2)),
      static_cast<int64_t>(v.size(2) / q.size(2)),
      static_cast<int32_t>(q.size(3)), static_cast<int64_t>(v.size(3)),
      qs[0], qs[1], qs[2], ks[0], ks[1], ks[2], vs[0], vs[1], vs[2],
      gs[0], gs[1], gs[2], bs[0], bs[1], bs[2], ss[0], ss[1], ss[2], ss[3],
      os[0], os[1], os[2], fs[0], fs[1], fs[2], fs[3]);
  if (status != ACL_SUCCESS)
    throw std::runtime_error(std::string(recurrent ? "Recurrent" : "Chunk") +
                             "GatedDeltaRule launch failed with ACL status " +
                             std::to_string(status));
}
}  // namespace ascend::delta

template <>
class Operator<RecurrentGatedDeltaRule, Device::Type::kAscend>
    : public RecurrentGatedDeltaRule {
 public:
  Operator(const Tensor q, const Tensor k, const Tensor v, const Tensor g,
           const Tensor beta, Tensor initial_state,
           const std::optional<Tensor> initial_state_indices,
           const std::optional<Tensor> final_state_indices, Tensor out,
           std::optional<Tensor> final_state, bool use_qk_l2norm)
      : RecurrentGatedDeltaRule(q, k, v, g, beta, initial_state,
                                initial_state_indices, final_state_indices, out,
                                final_state, use_qk_l2norm) {
    ascend::delta::CheckLayout(q, k, v, out, final_state_indices.has_value(),
                               final_state.has_value());
  }

  void operator()(const Tensor q, const Tensor k, const Tensor v,
                  const Tensor g, const Tensor beta, Tensor initial_state,
                  const std::optional<Tensor> initial_state_indices,
                  const std::optional<Tensor> final_state_indices, Tensor out,
                  std::optional<Tensor> final_state,
                  bool use_qk_l2norm) const override {
    CheckInvocation({q, k, v, g, beta, initial_state, initial_state_indices,
                     final_state_indices, out, final_state}, use_qk_l2norm);
    ascend::delta::Launch({q, k, v, g, beta, initial_state, std::nullopt,
                           initial_state_indices, final_state_indices, out,
                           final_state},
                          B_, norm_, true, static_cast<aclrtStream>(stream_));
  }
};
}  // namespace infini::ops
#endif
