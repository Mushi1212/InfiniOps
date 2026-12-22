#pragma once

#include "base/chunk_gated_delta_rule.h"

#ifdef INFINI_HAS_CUSTOM_KERNELS
#include "native/ascend/ops/recurrent_gated_delta_rule/kernel.h"

namespace infini::ops {
template <>
class Operator<ChunkGatedDeltaRule, Device::Type::kAscend>
    : public ChunkGatedDeltaRule {
 public:
  Operator(const Tensor q, const Tensor k, const Tensor v, const Tensor g,
           const Tensor beta, Tensor initial_state,
           const std::optional<Tensor> cu_seqlens,
           const std::optional<Tensor> initial_state_indices,
           const std::optional<Tensor> final_state_indices, Tensor out,
           std::optional<Tensor> final_state, bool use_qk_l2norm,
           size_t chunk_size)
      : ChunkGatedDeltaRule(q, k, v, g, beta, initial_state, cu_seqlens,
                            initial_state_indices, final_state_indices, out,
                            final_state, use_qk_l2norm, chunk_size) {
    ascend::delta::CheckLayout(q, k, v, out, final_state_indices.has_value(),
                               final_state.has_value());
    if (!chunk_size) throw std::invalid_argument("Chunk size must be positive");
  }

  void operator()(const Tensor q, const Tensor k, const Tensor v,
                  const Tensor g, const Tensor beta, Tensor initial_state,
                  const std::optional<Tensor> cu_seqlens,
                  const std::optional<Tensor> initial_state_indices,
                  const std::optional<Tensor> final_state_indices, Tensor out,
                  std::optional<Tensor> final_state, bool use_qk_l2norm,
                  size_t chunk_size) const override {
    const Views views{q, k, v, g, beta, initial_state, cu_seqlens,
                      initial_state_indices, final_state_indices, out,
                      final_state};
    CheckInvocation(views, use_qk_l2norm, chunk_size);
    ascend::delta::Launch(views, B_, norm_, false,
                          static_cast<aclrtStream>(stream_));
  }
};
}  // namespace infini::ops
#endif
