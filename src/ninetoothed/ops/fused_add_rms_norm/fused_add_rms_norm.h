#ifndef INFINI_OPS_NINETOOTHED_FUSED_ADD_RMS_NORM_H_
#define INFINI_OPS_NINETOOTHED_FUSED_ADD_RMS_NORM_H_

#include <cassert>
#include <cstdint>
#include <limits>
#include <optional>

#include "base/fused_add_rms_norm.h"
#include "data_type.h"
#include "fused_add_rms_norm/infini_ops_ninetoothed_fused_add_rms_norm.h"

namespace infini::ops {

namespace detail {

class NineToothedFusedAddRmsNormImpl : public FusedAddRmsNorm {
 public:
  using FusedAddRmsNorm::FusedAddRmsNorm;
  using FusedAddRmsNorm::operator();

  static bool supports(Tensor input, Tensor residual,
                       const std::optional<Tensor> weight, float) {
    if (input.ndim() < 2 || input.shape() != residual.shape() ||
        input.dtype() != residual.dtype()) {
      return false;
    }
    const bool dtype_ok = input.dtype() == DataType::kFloat16 ||
                          input.dtype() == DataType::kBFloat16 ||
                          input.dtype() == DataType::kFloat32;
    if (!dtype_ok || (weight.has_value() && weight->dtype() != input.dtype())) {
      return false;
    }
    const auto dim = input.size(-1);
    if (dim == 0 || dim > 8192 || (dim % 16) != 0) {
      return false;
    }
    const auto num_tokens = input.numel() / dim;
    if (num_tokens == 0 ||
        num_tokens >
            static_cast<Tensor::Size>(std::numeric_limits<uint32_t>::max())) {
      return false;
    }
    if (input.stride(-1) != 1 || residual.stride(-1) != 1) {
      return false;
    }
    const auto stride_in = input.stride(input.ndim() - 2);
    const auto stride_res = residual.stride(residual.ndim() - 2);
    if (stride_in <= 0 || stride_res <= 0 || (stride_in % 16) != 0 ||
        (stride_res % 16) != 0) {
      return false;
    }
    if ((reinterpret_cast<std::uintptr_t>(input.data()) % 16) != 0 ||
        (reinterpret_cast<std::uintptr_t>(residual.data()) % 16) != 0) {
      return false;
    }
    if (weight.has_value()) {
      if (weight->ndim() != 1 || weight->size(0) != dim ||
          weight->stride(0) != 1 ||
          (reinterpret_cast<std::uintptr_t>(weight->data()) % 16) != 0) {
        return false;
      }
    }
    return true;
  }

  bool capture_safe() const override { return true; }

  void operator()(Tensor input, Tensor residual,
                  const std::optional<Tensor> weight,
                  float epsilon) const override {
    if (num_tokens_ == 0 || dim_ == 0) {
      return;
    }
    int dtype_code = -1;
    if (input.dtype() == DataType::kFloat16) {
      dtype_code = 0;
    } else if (input.dtype() == DataType::kBFloat16) {
      dtype_code = 1;
    } else if (input.dtype() == DataType::kFloat32) {
      dtype_code = 2;
    }
    assert(dtype_code >= 0 &&
           "NineToothed `FusedAddRmsNorm` supports only float16, bfloat16, and "
           "float32");
    const int64_t in_stride = input_strides_[input_strides_.size() - 2];
    const int64_t res_stride = residual_strides_[residual_strides_.size() - 2];
    const void* weight_ptr = weight.has_value() ? weight->data() : nullptr;
    const int32_t has_weight = weight.has_value() ? 1 : 0;
    const int rc = launch_infini_ops_ninetoothed_fused_add_rms_norm(
        stream_, input.data(), residual.data(), weight_ptr,
        static_cast<int64_t>(num_tokens_), in_stride, res_stride,
        static_cast<int64_t>(dim_), epsilon, has_weight, dtype_code);
    assert(rc == 0 && "NineToothed `FusedAddRmsNorm` launch failed");
  }
};

}  // namespace detail

#ifdef WITH_NVIDIA
template <>
class Operator<FusedAddRmsNorm, Device::Type::kNvidia, 9>
    : public detail::NineToothedFusedAddRmsNormImpl {
 public:
  using detail::NineToothedFusedAddRmsNormImpl::NineToothedFusedAddRmsNormImpl;
  using detail::NineToothedFusedAddRmsNormImpl::operator();
};
#endif

#ifdef WITH_METAX
template <>
class Operator<FusedAddRmsNorm, Device::Type::kMetax, 9>
    : public detail::NineToothedFusedAddRmsNormImpl {
 public:
  using detail::NineToothedFusedAddRmsNormImpl::NineToothedFusedAddRmsNormImpl;
  using detail::NineToothedFusedAddRmsNormImpl::operator();
};
#endif

#ifdef WITH_ILUVATAR
template <>
class Operator<FusedAddRmsNorm, Device::Type::kIluvatar, 9>
    : public detail::NineToothedFusedAddRmsNormImpl {
 public:
  using detail::NineToothedFusedAddRmsNormImpl::NineToothedFusedAddRmsNormImpl;
  using detail::NineToothedFusedAddRmsNormImpl::operator();
};
#endif

}  // namespace infini::ops

#endif
