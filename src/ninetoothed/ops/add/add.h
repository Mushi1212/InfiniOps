#ifndef INFINI_OPS_NINETOOTHED_ADD_H_
#define INFINI_OPS_NINETOOTHED_ADD_H_

#include <cassert>
#include <cstdint>
#include <limits>

#include "add/infini_ops_ninetoothed_add.h"
#include "base/add.h"
#include "data_type.h"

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
    if (!input.IsContiguous() || !out.IsContiguous()) {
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
    if (n == 0) {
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
             num_rows <=
                 static_cast<Tensor::Size>(std::numeric_limits<uint32_t>::max());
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
    int dtype_code = -1;
    if (out_type_ == DataType::kFloat16) {
      dtype_code = 0;
    } else if (out_type_ == DataType::kBFloat16) {
      dtype_code = 1;
    } else if (out_type_ == DataType::kFloat32) {
      dtype_code = 2;
    }
    assert(dtype_code >= 0 &&
           "NineToothed `Add` supports only float16, bfloat16, and float32");
    const bool is_row_bcast = IsRowBroadcastOther(input, other, out);
    const int64_t C = is_row_bcast ? static_cast<int64_t>(out.size(-1))
                                   : static_cast<int64_t>(output_size_);
    const int64_t num_rows =
        is_row_bcast ? static_cast<int64_t>(output_size_ / out.size(-1)) : 1;
    const int rc = launch_infini_ops_ninetoothed_add(
        stream_, input.data(), other.data(), out.data(),
        static_cast<float>(alpha), num_rows, C, is_row_bcast ? 1 : 0,
        dtype_code);
    assert(rc == 0 && "NineToothed `Add` launch failed");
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
