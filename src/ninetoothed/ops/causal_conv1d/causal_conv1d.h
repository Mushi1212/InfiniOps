#pragma once

#include <limits>
#include <stdexcept>

#include "base/causal_conv1d.h"
#include "causal_conv1d/infini_ops_ninetoothed_causal_conv1d.h"
#include "ninetoothed/tensor.h"

namespace infini::ops {

template <>
struct detail::AutomaticDefault<CausalConv1d> : std::true_type {};

namespace detail {
class NineToothedCausalConv : public CausalConv1d {
 public:
  using CausalConv1d::CausalConv1d;
  using CausalConv1d::operator();

  static bool supports(const Tensor& x, const Tensor& weight,
                       const Tensor& state, const std::optional<Tensor>& bias,
                       const std::optional<Tensor>& cu,
                       const std::optional<Tensor>& read,
                       const std::optional<Tensor>& write, const Tensor& out,
                       const std::optional<Tensor>& final) {
    const auto batch = cu ? cu->numel() - 1 : x.size(0);
    if (batch >= std::numeric_limits<int32_t>::max() ||
        x.size(2) > 65535 * kCausalConvChannelBlock || weight.size(2) == 0 ||
        weight.size(2) > std::numeric_limits<int64_t>::max() - x.size(1) ||
        write.has_value() == final.has_value())
      return false;
    const auto dtype = x.dtype();
    if (ninetoothed::DataTypeIndex(dtype) < 0 || weight.dtype() != dtype ||
        state.dtype() != dtype || out.dtype() != dtype ||
        (bias && bias->dtype() != dtype) || (final && final->dtype() != dtype))
      return false;
    for (const auto* index : {&cu, &read, &write}) {
      if (*index && (!(*index)->IsContiguous() ||
                     ((*index)->dtype() != DataType::kInt32 &&
                      (*index)->dtype() != DataType::kInt64)))
        return false;
    }
    return true;
  }

  void operator()(const Tensor x, const Tensor weight, Tensor state,
                  const std::optional<Tensor> bias,
                  const std::optional<Tensor> cu,
                  const std::optional<Tensor> read,
                  const std::optional<Tensor> write, Tensor out,
                  std::optional<Tensor> final) const override {
    const Views views{x, weight, state, bias, cu, read, write, out, final};
    for (size_t i = 0; i < views.size(); ++i) {
      const auto& t = views[i];
      if (t.has_value() != metadata_[i].has_value() ||
          (t && (!std::equal_to<Tensor>{}(*t, *metadata_[i]) ||
                 (t->numel() && !t->data()))))
        throw std::invalid_argument(
            "causal conv metadata changed or storage missing");
    }
    if (!requests_ || !channels_) return;
    const auto& dst = final ? *final : state;
    auto ptr = [](const Tensor& t) { return const_cast<void*>(t.data()); };
    auto index = [&](const std::optional<Tensor>& t, void*& p) {
      if (!t) return 0;
      p = ptr(*t);
      return t->dtype() == DataType::kInt64 ? 8 : 4;
    };
    CausalConvArgs args{};
    args.x = ptr(x);
    args.weight = ptr(weight);
    args.state = ptr(state);
    args.out = ptr(out);
    args.final_state = ptr(dst);
    args.cu_width = index(cu, args.cu);
    args.read_width = index(read, args.read);
    args.write_width = index(write, args.write);
    if (bias) {
      args.bias = ptr(*bias);
      args.bc = bias->strides()[0];
      args.has_bias = 1;
    }
    auto bind = [](const Tensor& t, int64_t& a, int64_t& b, int64_t& c) {
      a = t.strides()[0];
      b = t.strides()[1];
      c = t.strides()[2];
    };
    bind(x, args.xb, args.xt, args.xc);
    bind(out, args.ob, args.ot, args.oc);
    bind(state, args.sb, args.sc, args.sw);
    bind(dst, args.fb, args.fc, args.fw);
    args.wc = weight.strides()[0];
    args.ww = weight.strides()[2];
    args.channels = channels_;
    args.tokens = tokens_;
    args.width = weight.size(2);
    args.pool = pool_;
    // Match every AOT divisibility hint, including the tail mask.
    auto aligned = [](const Tensor& t) {
      return reinterpret_cast<uintptr_t>(t.data()) % 16 == 0 &&
             t.strides()[0] % 16 == 0 && t.strides()[1] % 16 == 0 &&
             t.strides()[2] == 1;
    };
    const bool vectorized =
        args.width == 4 && channels_ % 16 == 0 && aligned(x) && aligned(out);
    if (launch_infini_ops_ninetoothed_causal_conv1d(
            stream_, args, ninetoothed::DataTypeIndex(dtype_), requests_,
            vectorized))
      throw std::runtime_error("NineToothed causal conv launch failed");
  }
};
}  // namespace detail

#ifdef WITH_METAX
template <>
class Operator<CausalConv1d, Device::Type::kMetax, 9>
    : public detail::NineToothedCausalConv {
 public:
  using detail::NineToothedCausalConv::NineToothedCausalConv;
};
#endif

#ifdef WITH_NVIDIA
template <>
class Operator<CausalConv1d, Device::Type::kNvidia, 9>
    : public detail::NineToothedCausalConv {
 public:
  using detail::NineToothedCausalConv::NineToothedCausalConv;
};
#endif
}  // namespace infini::ops
