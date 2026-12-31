#ifndef INFINI_OPS_NINETOOTHED_SILU_AND_MUL_H_
#define INFINI_OPS_NINETOOTHED_SILU_AND_MUL_H_

#include <cstdint>
#include <limits>
#include <stdexcept>

#include "base/silu_and_mul.h"
#include "data_type.h"
#include "ninetoothed/tensor.h"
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
        hidden_size > static_cast<Tensor::Size>(
                          std::numeric_limits<int32_t>::max() / 2)) {
      return false;
    }
    const auto num_rows = out.numel() / hidden_size;
    if (out.numel() > std::numeric_limits<int32_t>::max() || num_rows == 0 ||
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
    std::uint64_t in_size = input.numel(), out_size = output_size_;
    std::int64_t stride = 1;
    auto width = static_cast<std::int32_t>(hidden_size_);
    // Compute the fixed-point reciprocal once per launch. The bounds in
    // supports() keep the product with each output index within int64_t.
    std::int64_t reciprocal = (std::int64_t{1} << 32) / width;
    const int rc = launch_infini_ops_ninetoothed_silu_and_mul(
        stream_,
        ninetoothed::Tensor(const_cast<void*>(input.data()), &in_size, &stride),
        NineToothedTensor{&width, nullptr, nullptr},
        NineToothedTensor{&reciprocal, nullptr, nullptr},
        ninetoothed::Tensor(out.data(), &out_size, &stride),
        ninetoothed::DataTypeIndex(out.dtype()));
    if (rc != 0)
      throw std::runtime_error("NineToothed silu_and_mul launch failed");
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

#ifdef WITH_MOORE
template <>
class Operator<SiluAndMul, Device::Type::kMoore, 9>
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
