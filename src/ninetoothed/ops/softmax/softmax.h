#ifndef INFINI_OPS_NINETOOTHED_SOFTMAX_H_
#define INFINI_OPS_NINETOOTHED_SOFTMAX_H_

#include <cassert>
#include <stdexcept>
#include <cstdint>
#include <optional>

#include "base/softmax.h"
#include "data_type.h"
#include "ninetoothed/tensor.h"
#include "softmax/infini_ops_ninetoothed_softmax.h"

namespace infini::ops {

namespace detail {

class NineToothedSoftmaxImpl : public Softmax {
 public:
  using Softmax::Softmax;
  using Softmax::operator();

  static bool supports(const Tensor input, const int64_t dim,
                       const std::optional<DataType> dtype, Tensor out) {
#ifdef WITH_ILUVATAR
    if (input.dtype() != DataType::kBFloat16 || input.ndim() < 1 || input.size(-1) != 1026 || input.numel() > INT32_MAX) return false;
#endif
    if (input.ndim() < 1 || input.shape() != out.shape()) return false;
    const int64_t norm_dim = dim < 0 ? dim + static_cast<int64_t>(input.ndim()) : dim;
    if (norm_dim != static_cast<int64_t>(input.ndim()) - 1) return false;
    if (input.size(norm_dim) > 4096) return false;
    if (input.dtype() != out.dtype()) return false;
    if (dtype.has_value() && *dtype != out.dtype()) return false;
    if (ninetoothed::DataTypeIndex(out.dtype()) < 0) return false;
    // Require contiguous tensors so leading dims flatten cleanly into [rows, dim_size].
    auto is_contiguous = [](const Tensor& t) {
      const auto& sh = t.shape();
      const auto& st = t.strides();
      if (st.empty()) return true;
      int64_t expected = 1;
      for (int i = static_cast<int>(sh.size()) - 1; i >= 0; --i) {
        if (sh[i] > 1 && static_cast<int64_t>(st[i]) != expected) return false;
        expected *= static_cast<int64_t>(sh[i]);
      }
      return true;
    };
    return is_contiguous(input) && is_contiguous(out);
  }

  void operator()(const Tensor input, const int64_t dim,
                  const std::optional<DataType> dtype,
                  Tensor out) const override {
#ifdef WITH_ILUVATAR
    const int rc = launch_iluvatar_softmax(
        stream_, input.data(), out.data(), out.numel() / 1026, 1026);
    if (rc != 0) throw std::runtime_error("Iluvatar Softmax launch failed");
#else
    assert(supports(input, dim, dtype, out) &&
           "NineToothed `Softmax` received unsupported arguments");
    if (out.numel() == 0) return;

    const std::uint64_t cols = static_cast<std::uint64_t>(dim_size_);
    const std::uint64_t rows = static_cast<std::uint64_t>(row_count_);
    std::uint64_t shape_2d[2] = {rows, cols};
    std::int64_t strides_2d[2] = {static_cast<std::int64_t>(cols), 1};

    int bucket = 0;
    if (cols <= 1024) {
      bucket = 0;
    } else if (cols <= 2048) {
      bucket = 1;
    } else {
      bucket = 2;
    }

    const int dtype_index = ninetoothed::DataTypeIndex(out.dtype());
    assert(dtype_index >= 0);

    ninetoothed::Tensor input_tensor(const_cast<void*>(input.data()), shape_2d,
                                     strides_2d);
    ninetoothed::Tensor out_tensor(const_cast<void*>(out.data()), shape_2d,
                                   strides_2d);

    auto result = launch_infini_ops_ninetoothed_softmax(
        static_cast<NineToothedStream>(stream_), input_tensor, out_tensor,
        dtype_index, bucket);
    assert(result == 0 && "NineToothed `Softmax` launch failed");
#endif
  }
};

}  // namespace detail

#ifdef WITH_ILUVATAR
// Let the dispatcher check the supported shape before selecting a provider.
template <>
struct detail::AutomaticDefault<Softmax> : std::true_type {};

template <>
class Operator<Softmax, Device::Type::kIluvatar, 9>
    : public detail::NineToothedSoftmaxImpl {
 public:
  using detail::NineToothedSoftmaxImpl::NineToothedSoftmaxImpl;
  using detail::NineToothedSoftmaxImpl::operator();
};
#endif

#ifdef WITH_NVIDIA
template <>
class Operator<Softmax, Device::Type::kNvidia, 9>
    : public detail::NineToothedSoftmaxImpl {
 public:
  using detail::NineToothedSoftmaxImpl::NineToothedSoftmaxImpl;
  using detail::NineToothedSoftmaxImpl::operator();
};
#endif

#ifdef WITH_METAX
template <>
class Operator<Softmax, Device::Type::kMetax, 9>
    : public detail::NineToothedSoftmaxImpl {
 public:
  using detail::NineToothedSoftmaxImpl::NineToothedSoftmaxImpl;
  using detail::NineToothedSoftmaxImpl::operator();
};
#endif

}  // namespace infini::ops

#endif
