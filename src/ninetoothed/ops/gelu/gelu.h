#ifndef INFINI_OPS_NINETOOTHED_GELU_H_
#define INFINI_OPS_NINETOOTHED_GELU_H_

#include <cassert>
#include <stdexcept>
#include <cstdint>
#include <string>

#include "base/gelu.h"
#include "data_type.h"
#include "gelu/infini_ops_ninetoothed_gelu.h"
#include "ninetoothed/tensor.h"

namespace infini::ops {

namespace detail {

class NineToothedGeluImpl : public Gelu {
 public:
  using Gelu::Gelu;
  using Gelu::operator();

  static bool supports(const Tensor input, const std::string approximate,
                       Tensor out) {
#ifdef WITH_ILUVATAR
    if (input.dtype() != DataType::kBFloat16 || input.numel() > INT32_MAX - 2048) return false;
#endif
    if (approximate != "none" && approximate != "tanh") return false;
    if (input.shape() != out.shape() || input.dtype() != out.dtype()) {
      return false;
    }
    if (ninetoothed::DataTypeIndex(out.dtype()) < 0) return false;
    return input.IsContiguous() && out.IsContiguous();
  }

  void operator()(const Tensor input, const std::string approximate,
                  Tensor out) const override {
#ifdef WITH_ILUVATAR
    const int rc = launch_iluvatar_gelu(
        stream_, input.data(), out.data(), out.numel(), approximate == "tanh");
    if (rc != 0) throw std::runtime_error("Iluvatar Gelu launch failed");
#else
    assert(supports(input, approximate, out) &&
           "NineToothed `Gelu` received unsupported arguments");
    if (out.numel() == 0) return;

    std::uint64_t shape_1d[1] = {static_cast<std::uint64_t>(out.numel())};
    std::int64_t strides_1d[1] = {1};

    ninetoothed::Tensor in_t(const_cast<void*>(input.data()), shape_1d,
                             strides_1d);
    ninetoothed::Tensor out_t(const_cast<void*>(out.data()), shape_1d,
                              strides_1d);

    const int dtype_index = ninetoothed::DataTypeIndex(out.dtype());
    const int mode = (approximate == "tanh") ? 1 : 0;
    auto result = launch_infini_ops_ninetoothed_gelu(
        static_cast<NineToothedStream>(stream_), in_t, out_t, dtype_index,
        mode);
    assert(result == 0 && "NineToothed `Gelu` launch failed");
#endif
  }
};

}  // namespace detail

#ifdef WITH_ILUVATAR
// Let the dispatcher check the supported shape before selecting a provider.
template <>
struct detail::AutomaticDefault<Gelu> : std::true_type {};

template <>
class Operator<Gelu, Device::Type::kIluvatar, 9>
    : public detail::NineToothedGeluImpl {
 public:
  using detail::NineToothedGeluImpl::NineToothedGeluImpl;
  using detail::NineToothedGeluImpl::operator();
};
#endif

#ifdef WITH_NVIDIA
template <>
class Operator<Gelu, Device::Type::kNvidia, 9>
    : public detail::NineToothedGeluImpl {
 public:
  using detail::NineToothedGeluImpl::NineToothedGeluImpl;
  using detail::NineToothedGeluImpl::operator();
};
#endif

#ifdef WITH_METAX
template <>
class Operator<Gelu, Device::Type::kMetax, 9>
    : public detail::NineToothedGeluImpl {
 public:
  using detail::NineToothedGeluImpl::NineToothedGeluImpl;
  using detail::NineToothedGeluImpl::operator();
};
#endif

}  // namespace infini::ops

#endif
