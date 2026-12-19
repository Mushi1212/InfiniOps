#pragma once

#include <algorithm>
#include <limits>
#include <stdexcept>

#include "base/chunk_gated_delta_rule.h"
#include "chunk_gated_delta_rule/infini_ops_ninetoothed_chunk_gated_delta_rule.h"
#include "native/cuda/device_buffer.h"
#ifdef WITH_METAX
#include "native/cuda/metax/runtime_.h"
#endif
#ifdef WITH_NVIDIA
#include "native/cuda/nvidia/runtime_.h"
#endif
#include "ninetoothed/tensor.h"

namespace infini::ops {

// Keep the public operator declaration unchanged. Only builds containing
// this provider need metadata-based selection.
template <>
struct detail::AutomaticDefault<ChunkGatedDeltaRule> : std::true_type {};

namespace detail {
template <Device::Type Dev>
class NineToothedChunkDelta : public ChunkGatedDeltaRule {
 public:
  using ChunkGatedDeltaRule::ChunkGatedDeltaRule;
  using ChunkGatedDeltaRule::operator();

  // A packed request starts at floor(cu[b] / P) + b. Reserving one
  // extra panel per boundary avoids host reads of device sequence offsets.
  static size_t PanelCount(size_t batch, size_t tokens, bool packed) {
    if (!batch || !tokens) return 0;
    const size_t panels = 1 + (tokens - 1) / kChunkDeltaPanel;
    constexpr size_t limit = 65535;  // GPU grid.y
    if (batch > limit || panels > limit) return limit + 1;
    return packed ? panels + batch - 1 : panels * batch;
  }

  static bool supports(const Tensor& q, const Tensor& k, const Tensor& v,
                       const Tensor& g, const Tensor& beta,
                       const Tensor& initial, const std::optional<Tensor>& cu,
                       const std::optional<Tensor>& read,
                       const std::optional<Tensor>& write, const Tensor& out,
                       const std::optional<Tensor>& final, bool, size_t chunk) {
    const auto dim = q.size(3);
    const auto batch = cu ? cu->numel() - 1 : q.size(0);
    if (chunk != 64 || (dim != 64 && dim != 128) || v.size(3) != dim ||
        batch > 65535 || PanelCount(batch, q.size(1), cu.has_value()) > 65535 ||
        v.size(2) > 65535 || !q.size(2) || !v.size(2) ||
        v.size(2) % q.size(2) || write.has_value() == final.has_value())
      return false;
    if (ninetoothed::DataTypeIndex(q.dtype()) < 0 ||
        ninetoothed::DataTypeIndex(g.dtype()) < 0 ||
        beta.dtype() != g.dtype() || initial.dtype() != q.dtype() ||
        (final && final->dtype() != q.dtype()))
      return false;
    for (const Tensor* x : {&q, &k, &v, &out}) {
      if (x->dtype() != q.dtype() || x->strides()[3] != 1) return false;
    }
    for (const auto* index : {&cu, &read, &write}) {
      if (*index && (!(*index)->IsContiguous() ||
                     ((*index)->dtype() != DataType::kInt32 &&
                      (*index)->dtype() != DataType::kInt64)))
        return false;
    }
    return true;
  }

  size_t workspace_size_in_bytes() const override {
    const auto panels = PanelCount(B_, T_, metadata_[6].has_value());
    if (panels > 65535 || B_ > 65535 || Hv_ > 65535)
      throw std::overflow_error("Chunk WY grid exceeds GPU limits");
    // Each head and panel uses two P x P matrices and four P-vectors.
    // Both kernels address all workspace elements as FP32.
    constexpr size_t p = kChunkDeltaPanel;
    constexpr size_t bytes = (2 * p + 4) * p * sizeof(float);
    if (Hv_ && panels > std::numeric_limits<size_t>::max() / bytes / Hv_)
      throw std::overflow_error("Chunk WY workspace size overflows");
    return panels * Hv_ * bytes;
  }

  void operator()(const Tensor q, const Tensor k, const Tensor v,
                  const Tensor g, const Tensor beta, Tensor initial,
                  const std::optional<Tensor> cu,
                  const std::optional<Tensor> read,
                  const std::optional<Tensor> write, Tensor out,
                  std::optional<Tensor> final, bool norm,
                  size_t chunk) const override {
    CheckInvocation({q, k, v, g, beta, initial, cu, read, write, out, final},
                    norm, chunk);
    if (!B_) return;
    auto& dst = final ? *final : initial;
    ChunkDeltaArgs args{};
    const auto bytes = workspace_size_in_bytes();
    // A zero-length batch still needs a state copy in the second kernel.
    if (bytes) {
      args.workspace = workspace_ && workspace_size_in_bytes_ >= bytes &&
                               reinterpret_cast<uintptr_t>(workspace_) % 16 == 0
                           ? workspace_
                           : scratch_.Allocate(bytes);
    }
    auto bind = [](const Tensor& x, void*& ptr, auto& strides) {
      ptr = const_cast<void*>(x.data());
      std::copy_n(x.strides().begin(), std::size(strides), strides);
    };
    bind(q, args.q, args.q_stride);
    bind(k, args.k, args.k_stride);
    bind(v, args.v, args.v_stride);
    bind(g, args.g, args.g_stride);
    bind(beta, args.beta, args.beta_stride);
    bind(initial, args.initial, args.initial_stride);
    bind(out, args.out, args.out_stride);
    bind(dst, args.final_state, args.final_stride);
    auto index = [](const std::optional<Tensor>& x, void*& ptr) {
      if (!x) return 0;
      ptr = const_cast<void*>(x->data());
      return x->dtype() == DataType::kInt64 ? 8 : 4;
    };
    args.cu_width = index(cu, args.cu);
    args.read_width = index(read, args.read);
    args.write_width = index(write, args.write);
    args.tokens = T_;
    args.pool = pool_;
    args.group_size = Hv_ / Hk_;
    args.norm = norm;
    // Validate alignment at call time. Cached descriptors can be reused
    // with differently aligned base pointers, including views with offsets.
    bool aligned = true;
    for (const Tensor* x : std::initializer_list<const Tensor*>{
             &q, &k, &v, &out, &initial, &dst}) {
      aligned &= reinterpret_cast<uintptr_t>(x->data()) % 16 == 0;
      for (size_t i = 0; i < 3; ++i) aligned &= x->strides()[i] % 16 == 0;
    }
    if (launch_infini_ops_ninetoothed_chunk_gated_delta_rule(
            stream_, args, ninetoothed::DataTypeIndex(data_type_),
            ninetoothed::DataTypeIndex(gate_type_), B_, Hv_, D_,
            PanelCount(B_, T_, cu.has_value()), aligned) != 0)
      throw std::runtime_error("ChunkGatedDeltaRule WY launch failed");
  }

 private:
  mutable CudaDeviceBuffer<Runtime<Dev>> scratch_;
};
}  // namespace detail

#ifdef WITH_METAX
template <>
class Operator<ChunkGatedDeltaRule, Device::Type::kMetax, 9>
    : public detail::NineToothedChunkDelta<Device::Type::kMetax> {
 public:
  using detail::NineToothedChunkDelta<
      Device::Type::kMetax>::NineToothedChunkDelta;
};
#endif
#ifdef WITH_NVIDIA
template <>
class Operator<ChunkGatedDeltaRule, Device::Type::kNvidia, 9>
    : public detail::NineToothedChunkDelta<Device::Type::kNvidia> {
 public:
  using detail::NineToothedChunkDelta<
      Device::Type::kNvidia>::NineToothedChunkDelta;
};
#endif
}  // namespace infini::ops
