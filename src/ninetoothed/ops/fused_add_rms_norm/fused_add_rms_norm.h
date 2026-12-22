#ifndef INFINI_OPS_NINETOOTHED_FUSED_ADD_RMS_NORM_H_
#define INFINI_OPS_NINETOOTHED_FUSED_ADD_RMS_NORM_H_

#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>

#include "base/fused_add_rms_norm.h"
#include "data_type.h"
#include "fused_add_rms_norm/infini_ops_ninetoothed_fused_add_rms_norm.h"
#include "ninetoothed/tensor.h"

namespace infini::ops {

namespace detail {

class NineToothedFusedAddRmsNormImpl : public FusedAddRmsNorm {
 private:
  // Vector width is in elements. AOT v1 requires pointer alignment in bytes.
  static constexpr std::uint64_t kVectorWidth = 16;
  static constexpr std::uintptr_t kAlignmentBytes = 16;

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
    if (dim == 0 || dim > 8192 || (dim % kVectorWidth) != 0) {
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
    if (stride_in <= 0 || stride_res <= 0 || (stride_in % kVectorWidth) != 0 ||
        (stride_res % kVectorWidth) != 0) {
      return false;
    }
    const auto aligned = [](const void* data) {
      return reinterpret_cast<std::uintptr_t>(data) % kAlignmentBytes == 0;
    };
    if (!aligned(input.data()) || !aligned(residual.data())) {
      return false;
    }
    if (weight.has_value()) {
      if (weight->ndim() != 1 || weight->size(0) != dim ||
          weight->stride(0) != 1 || !aligned(weight->data())) {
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
    // build.py samples every kVectorWidth-th row. Ending at the last sample
    // gives one tile per token, including for a single token. Dividing each
    // row stride by the same factor preserves the physical row addresses.
    constexpr auto step = static_cast<std::int64_t>(kVectorWidth);
    std::uint64_t shape[] = {(num_tokens_ - 1) * kVectorWidth + 1, kVectorWidth,
                             dim_};
    // After permute, dilation selects each vector base along dim_ and the
    // unit-stride middle axis supplies its lanes. supports() rules out tails.
    std::int64_t xs[] = {input_strides_[input_strides_.size() - 2] / step, 1,
                         1};
    std::int64_t rs[] = {residual_strides_[residual_strides_.size() - 2] / step,
                         1, 1};
    std::int64_t ws[] = {0, 1, 1};
    std::int32_t present = weight.has_value();
    double eps = epsilon;
    std::int64_t width = dim_;
    const int bucket = dim_ <= 1024 ? 0 : (dim_ <= 4096 ? 1 : 2);
    const int rc = launch_infini_ops_ninetoothed_fused_add_rms_norm(
        stream_, ninetoothed::Tensor(input.data(), shape, xs),
        ninetoothed::Tensor(residual.data(), shape, rs),
        ninetoothed::Tensor(
            weight ? const_cast<void*>(weight->data()) : input.data(), shape,
            ws),
        NineToothedTensor{&present, nullptr, nullptr},
        NineToothedTensor{&eps, nullptr, nullptr},
        NineToothedTensor{&width, nullptr, nullptr},
        ninetoothed::DataTypeIndex(input.dtype()), bucket);
    if (rc != 0)
      throw std::runtime_error("NineToothed fused_add_rms_norm launch failed");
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
