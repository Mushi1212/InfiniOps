#ifndef INFINI_OPS_NINETOOTHED_SOFTMAX_H_
#define INFINI_OPS_NINETOOTHED_SOFTMAX_H_

#include <cstdint>
#include <optional>

#include "base/softmax.h"
#include "common/operator_check.h"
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
    if (input.ndim() < 1 || input.shape() != out.shape()) return false;
    const int64_t norm_dim =
        dim < 0 ? dim + static_cast<int64_t>(input.ndim()) : dim;
    if (norm_dim != static_cast<int64_t>(input.ndim()) - 1) return false;
    if (input.size(norm_dim) > 4096) return false;
    if (input.dtype() != out.dtype()) return false;
    if (dtype.has_value() && *dtype != out.dtype()) return false;
    if (ninetoothed::DataTypeIndex(out.dtype()) < 0) return false;
    // Require contiguous tensors so leading dimensions flatten into
    // `[rows, dim_size]`.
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
#ifndef NDEBUG
    if (!supports(input, dim, dtype, out))
      return INFINI_OPS_FAILURE(
          "NineToothed `Softmax` received unsupported arguments", -1);
#endif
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
    if (dtype_index < 0)
      return INFINI_OPS_FAILURE("Unsupported `Softmax` data type", dtype_index);

    ninetoothed::Tensor input_tensor(const_cast<void*>(input.data()), shape_2d,
                                     strides_2d);
    ninetoothed::Tensor out_tensor(const_cast<void*>(out.data()), shape_2d,
                                   strides_2d);

    auto result = launch_infini_ops_ninetoothed_softmax(
        static_cast<NineToothedStream>(stream_), input_tensor, out_tensor,
        dtype_index, bucket);
    if (result != 0)
      return INFINI_OPS_FAILURE("NineToothed `Softmax` launch failed", result);
  }
};

}  // namespace detail

#if defined(WITH_ILUVATAR) || defined(WITH_MOORE)
// Let the dispatcher check the supported shape before selecting a provider.
template <>
struct detail::AutomaticDefault<Softmax> : std::true_type {};
#endif

#ifdef WITH_ILUVATAR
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

#ifdef WITH_MOORE
template <>
class Operator<Softmax, Device::Type::kMoore, 9>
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
