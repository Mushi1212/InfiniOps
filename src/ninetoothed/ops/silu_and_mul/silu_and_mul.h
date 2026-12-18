#ifndef INFINI_OPS_NINETOOTHED_SILU_AND_MUL_H_
#define INFINI_OPS_NINETOOTHED_SILU_AND_MUL_H_

#include <cassert>
#include <cstdint>
#include <limits>

#include "base/silu_and_mul.h"
#include "data_type.h"
#include "silu_and_mul/infini_ops_ninetoothed_silu_and_mul.h"

namespace infini::ops {

namespace detail {

class NineToothedSiluAndMulImpl : public SiluAndMul {
 public:
  using SiluAndMul::SiluAndMul;
  using SiluAndMul::operator();

  static bool supports(const Tensor input, Tensor out) {
    if (!input.IsContiguous() || !out.IsContiguous()) {
      return false;
    }
    if (input.dtype() != out.dtype()) {
      return false;
    }
    const bool dtype_ok = input.dtype() == DataType::kFloat16 ||
                          input.dtype() == DataType::kBFloat16 ||
                          input.dtype() == DataType::kFloat32;
    if (!dtype_ok) {
      return false;
    }
    const auto hidden_size = out.size(-1);
    if (hidden_size == 0 || (hidden_size % 16) != 0 ||
        hidden_size >
            static_cast<Tensor::Size>(std::numeric_limits<int32_t>::max() / 2)) {
      return false;
    }
    const auto num_rows = out.numel() / hidden_size;
    if (num_rows == 0 ||
        num_rows >
            static_cast<Tensor::Size>(std::numeric_limits<uint32_t>::max())) {
      return false;
    }
    if ((reinterpret_cast<std::uintptr_t>(input.data()) % 16) != 0 ||
        (reinterpret_cast<std::uintptr_t>(out.data()) % 16) != 0) {
      return false;
    }
    return true;
  }

  bool capture_safe() const override { return true; }

  void operator()(const Tensor input, Tensor out) const override {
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
           "NineToothed `SiluAndMul` supports only float16, bfloat16, and "
           "float32");
    const int64_t H = static_cast<int64_t>(hidden_size_);
    const int64_t num_rows = static_cast<int64_t>(output_size_ / hidden_size_);
    const int rc = launch_infini_ops_ninetoothed_silu_and_mul(
        stream_, input.data(), out.data(), num_rows, 2 * H, H, H, dtype_code);
    assert(rc == 0 && "NineToothed `SiluAndMul` launch failed");
  }
};

}  // namespace detail

#ifdef WITH_NVIDIA
template <>
class Operator<SiluAndMul, Device::Type::kNvidia, 9>
    : public detail::NineToothedSiluAndMulImpl {
 public:
  using detail::NineToothedSiluAndMulImpl::NineToothedSiluAndMulImpl;
  using detail::NineToothedSiluAndMulImpl::operator();
};
#endif

#ifdef WITH_METAX
template <>
class Operator<SiluAndMul, Device::Type::kMetax, 9>
    : public detail::NineToothedSiluAndMulImpl {
 public:
  using detail::NineToothedSiluAndMulImpl::NineToothedSiluAndMulImpl;
  using detail::NineToothedSiluAndMulImpl::operator();
};
#endif

#ifdef WITH_ILUVATAR
template <>
class Operator<SiluAndMul, Device::Type::kIluvatar, 9>
    : public detail::NineToothedSiluAndMulImpl {
 public:
  using detail::NineToothedSiluAndMulImpl::NineToothedSiluAndMulImpl;
  using detail::NineToothedSiluAndMulImpl::operator();
};
#endif

}  // namespace infini::ops

#endif
