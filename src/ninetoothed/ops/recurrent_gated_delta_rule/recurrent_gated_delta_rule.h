#pragma once

#include <limits>
#include <stdexcept>

#include "base/recurrent_gated_delta_rule.h"
#include "ninetoothed/tensor.h"
#include "recurrent_gated_delta_rule/infini_ops_ninetoothed_recurrent_gated_delta_rule.h"

namespace infini::ops {

template <>
struct detail::AutomaticDefault<RecurrentGatedDeltaRule> : std::true_type {};

namespace detail {
class NineToothedRecurrentDelta : public RecurrentGatedDeltaRule {
 public:
  using RecurrentGatedDeltaRule::RecurrentGatedDeltaRule;
  using RecurrentGatedDeltaRule::operator();

  static bool supports(const Tensor& q, const Tensor& k, const Tensor& v,
                       const Tensor& g, const Tensor& beta,
                       const Tensor& initial, const std::optional<Tensor>& read,
                       const std::optional<Tensor>& write, const Tensor& out,
                       const std::optional<Tensor>& final, bool) {
    const auto dim = q.size(3);
    if (q.size(1) != 1 || (dim != 64 && dim != 128) || v.size(3) != dim ||
        q.size(0) >= std::numeric_limits<int32_t>::max() || v.size(2) > 65535 ||
        !q.size(2) || !v.size(2) || v.size(2) % q.size(2) ||
        write.has_value() == final.has_value())
      return false;
    if (ninetoothed::DataTypeIndex(q.dtype()) < 0 ||
        ninetoothed::DataTypeIndex(g.dtype()) < 0 ||
        beta.dtype() != g.dtype() || initial.dtype() != q.dtype() ||
        (final && final->dtype() != q.dtype()))
      return false;
    for (const Tensor* x : {&q, &k, &v, &out}) {
      if (x->dtype() != q.dtype() || x->strides()[3] != 1) return false;
    }
    for (const auto* index : {&read, &write}) {
      if (*index && (!(*index)->IsContiguous() ||
                     ((*index)->dtype() != DataType::kInt32 &&
                      (*index)->dtype() != DataType::kInt64)))
        return false;
    }
    return true;
  }

  void operator()(const Tensor q, const Tensor k, const Tensor v,
                  const Tensor g, const Tensor beta, Tensor initial,
                  const std::optional<Tensor> read,
                  const std::optional<Tensor> write, Tensor out,
                  std::optional<Tensor> final, bool norm) const override {
    CheckInvocation({q, k, v, g, beta, initial, read, write, out, final}, norm);
    if (!B_) return;
    const auto& dst = final ? *final : initial;
    RecurrentDeltaArgs args{};
    // Decode is restricted to a single token. Only the batch and head
    // strides enter addressing, even for sliced query/key/value views.
    auto bind = [](const Tensor& x, void*& ptr, int64_t& batch, int64_t& head) {
      ptr = const_cast<void*>(x.data());
      batch = x.strides()[0];
      head = x.strides()[2];
    };
    bind(q, args.q, args.qb, args.qh);
    bind(k, args.k, args.kb, args.kh);
    bind(v, args.v, args.vb, args.vh);
    bind(g, args.g, args.gb, args.gh);
    bind(beta, args.beta, args.bb, args.bh);
    bind(out, args.out, args.ob, args.oh);

    auto bind_state = [](const Tensor& x, void*& ptr, int64_t& batch,
                         int64_t& head, int64_t& value, int64_t& key) {
      ptr = const_cast<void*>(x.data());
      batch = x.strides()[0];
      head = x.strides()[1];
      value = x.strides()[2];
      key = x.strides()[3];
      return key == 1 && reinterpret_cast<uintptr_t>(ptr) % 16 == 0 &&
             batch % 16 == 0 && head % 16 == 0 && value % 16 == 0;
    };
    const bool aligned_src =
        bind_state(initial, args.initial, args.sb, args.sh, args.sv, args.sk);
    const bool aligned_dst =
        bind_state(dst, args.final_state, args.fb, args.fh, args.fv, args.fk);
    auto index = [](const std::optional<Tensor>& x, void*& ptr) {
      if (!x) return 0;
      ptr = const_cast<void*>(x->data());
      return x->dtype() == DataType::kInt64 ? 8 : 4;
    };
    args.read_width = index(read, args.read);
    args.write_width = index(write, args.write);
    args.pool = pool_;
    args.ratio = Hv_ / Hk_;
    args.norm = norm;
    if (launch_infini_ops_ninetoothed_recurrent_gated_delta_rule(
            stream_, args, ninetoothed::DataTypeIndex(data_type_),
            ninetoothed::DataTypeIndex(gate_type_), B_, Hv_, D_,
            aligned_src && aligned_dst))
      throw std::runtime_error("NineToothed recurrent delta launch failed");
  }
};
}  // namespace detail

#ifdef WITH_METAX
template <>
class Operator<RecurrentGatedDeltaRule, Device::Type::kMetax, 9>
    : public detail::NineToothedRecurrentDelta {
 public:
  using detail::NineToothedRecurrentDelta::NineToothedRecurrentDelta;
};
#endif

#ifdef WITH_NVIDIA
template <>
class Operator<RecurrentGatedDeltaRule, Device::Type::kNvidia, 9>
    : public detail::NineToothedRecurrentDelta {
 public:
  using detail::NineToothedRecurrentDelta::NineToothedRecurrentDelta;
};
#endif
}  // namespace infini::ops
