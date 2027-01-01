#ifndef INFINI_OPS_NINETOOTHED_ADD_H_
#define INFINI_OPS_NINETOOTHED_ADD_H_

#include <cstdint>
#include <limits>
#include <stdexcept>

#include "add/infini_ops_ninetoothed_add.h"
#include "base/add.h"
#include "data_type.h"
#include "ninetoothed/tensor.h"
#ifdef WITH_METAX
#include "add/infini_ops_ninetoothed_add_rows.h"
#endif

namespace infini::ops {

namespace detail {

class NineToothedAddImpl : public Add {
 public:
  using Add::Add;
  using Add::operator();

  static bool IsRowBroadcastOther(const Tensor input, const Tensor other,
                                  const Tensor out) {
    if (out.ndim() < 2 || input.shape() != out.shape()) {
      return false;
    }
    const auto c = out.size(-1);
    if (c == 0 || (c % 16) != 0 ||
        c > static_cast<Tensor::Size>(std::numeric_limits<int32_t>::max())) {
      return false;
    }
    if (other.ndim() == 0 || other.size(-1) != c || other.numel() != c) {
      return false;
    }
    return other.IsContiguous();
  }

  static bool supports(const Tensor input, const Tensor other, double,
                       Tensor out) {
    if (!out.IsContiguous() ||
        (!input.IsContiguous() &&
         (input.ndim() != 3 || other.shape() != out.shape()))) {
      return false;
    }
    if (input.dtype() != other.dtype() || input.dtype() != out.dtype()) {
      return false;
    }
    const bool dtype_ok = input.dtype() == DataType::kFloat16 ||
                          input.dtype() == DataType::kBFloat16 ||
                          input.dtype() == DataType::kFloat32;
    if (!dtype_ok) {
      return false;
    }
    const auto n = out.numel();
    if (n == 0 || n > std::numeric_limits<int32_t>::max()) {
      return false;
    }
    if ((reinterpret_cast<std::uintptr_t>(input.data()) % 16) != 0 ||
        (reinterpret_cast<std::uintptr_t>(other.data()) % 16) != 0 ||
        (reinterpret_cast<std::uintptr_t>(out.data()) % 16) != 0) {
      return false;
    }
    if (input.shape() == out.shape() && other.shape() == out.shape() &&
        other.IsContiguous()) {
      return ((n + 1023) / 1024) <=
             static_cast<Tensor::Size>(std::numeric_limits<uint32_t>::max());
    }
    if (IsRowBroadcastOther(input, other, out)) {
      const auto num_rows = n / out.size(-1);
      return num_rows > 0 &&
             num_rows <= static_cast<Tensor::Size>(
                             std::numeric_limits<uint32_t>::max());
    }
    return false;
  }

  static bool supports(const Tensor input, const Tensor other, Tensor out) {
    return supports(input, other, 1.0, out);
  }

  bool capture_safe() const override { return true; }

  void operator()(const Tensor input, const Tensor other, const double alpha,
                  Tensor out) const override {
    if (output_size_ == 0) {
      return;
    }
    // Dense inputs and broadcast rows use flat descriptors. Keep the
    // original rank and strides for the non-contiguous variant.
    enum Mode { kDense, kRow, kStrided };
    const Mode mode = !input.IsContiguous()           ? kStrided
                      : other.numel() == output_size_ ? kDense
                                                      : kRow;
    std::uint64_t size = output_size_, rhs_size = other.numel();
    std::int64_t stride = 1;
    double factor = alpha;
    int rc;
#ifdef WITH_METAX
    // The flat broadcast kernel is faster for small batches.
    constexpr Tensor::Size kMinTiledRows = 64;
    if (input.device().type() == Device::Type::kMetax && mode == kRow &&
        size >= kMinTiledRows * rhs_size) {
      std::uint64_t shape[] = {size / rhs_size, rhs_size};
      std::uint64_t row[] = {1, rhs_size};
      std::int64_t strides[] = {static_cast<std::int64_t>(rhs_size), 1};
      rc = launch_infini_ops_ninetoothed_add_rows(
          stream_,
          ninetoothed::Tensor(const_cast<void*>(input.data()), shape, strides),
          ninetoothed::Tensor(const_cast<void*>(other.data()), row, strides),
          NineToothedTensor{&factor, nullptr, nullptr},
          ninetoothed::Tensor(out.data(), shape, strides),
          ninetoothed::DataTypeIndex(out.dtype()));
    } else
#endif
    {
      auto view = [&](const Tensor& tensor, std::uint64_t& length) {
        if (mode == kStrided) return ninetoothed::Tensor(tensor);
        return ninetoothed::Tensor(const_cast<void*>(tensor.data()), &length,
                                   &stride);
      };
      rc = launch_infini_ops_ninetoothed_add(
          stream_, view(input, size), view(other, rhs_size),
          NineToothedTensor{&factor, nullptr, nullptr}, view(out, size),
          ninetoothed::DataTypeIndex(out.dtype()), mode);
    }
    if (rc != 0) throw std::runtime_error("NineToothed add launch failed");
  }
};

}  // namespace detail

#ifdef WITH_NVIDIA
template <>
class Operator<Add, Device::Type::kNvidia, 9>
    : public detail::NineToothedAddImpl {
 public:
  using detail::NineToothedAddImpl::NineToothedAddImpl;
  using detail::NineToothedAddImpl::operator();
};
#endif

#ifdef WITH_MOORE
template <>
class Operator<Add, Device::Type::kMoore, 9>
    : public detail::NineToothedAddImpl {
 public:
  using detail::NineToothedAddImpl::NineToothedAddImpl;
  using detail::NineToothedAddImpl::operator();
};
#endif

#ifdef WITH_METAX
template <>
class Operator<Add, Device::Type::kMetax, 9>
    : public detail::NineToothedAddImpl {
 public:
  using detail::NineToothedAddImpl::NineToothedAddImpl;
  using detail::NineToothedAddImpl::operator();
};
#endif

#ifdef WITH_ILUVATAR
template <>
class Operator<Add, Device::Type::kIluvatar, 9>
    : public detail::NineToothedAddImpl {
 public:
  using detail::NineToothedAddImpl::NineToothedAddImpl;
  using detail::NineToothedAddImpl::operator();
};
#endif

}  // namespace infini::ops

#endif
