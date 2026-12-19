#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

#include "base/upsample_bilinear2d.h"
#include "ninetoothed/tensor.h"
#include "upsample_bilinear2d/infini_ops_ninetoothed_upsample_bilinear2d.h"

namespace infini::ops {
namespace detail {

template <Device::Type Dev>
class NineToothedBilinear : public UpsampleBilinear2d {
 public:
  using UpsampleBilinear2d::UpsampleBilinear2d;
  using UpsampleBilinear2d::operator();

  static bool supports(const Tensor& input, const std::vector<int64_t>& size,
                       bool align, std::optional<double> sh,
                       std::optional<double> sw, const Tensor& out) {
    if (input.device().type() != Dev || input.device() != out.device() ||
        input.dtype() != out.dtype() ||
        ninetoothed::DataTypeIndex(input.dtype()) < 0 || input.ndim() != 4 ||
        out.ndim() != 4 || input.strides().size() != 4 ||
        out.strides().size() != 4 || size.size() != 2 || size[0] <= 0 ||
        size[1] <= 0 || input.size(0) != out.size(0) ||
        input.size(1) != out.size(1) ||
        out.size(2) != static_cast<size_t>(size[0]) ||
        out.size(3) != static_cast<size_t>(size[1]))
      return false;
    if (!align && (!ValidScale(sh) || !ValidScale(sw))) return false;
    // The flat AOT iteration counter is signed 32-bit. Addressing uses
    // the original 64-bit strides and may span a larger physical buffer.
    return Span(input, false) && Span(out, true) &&
           out.numel() <= std::numeric_limits<int32_t>::max();
  }

  bool capture_safe() const override { return true; }

  void operator()(const Tensor input, const std::vector<int64_t> size,
                  bool align, std::optional<double> sh,
                  std::optional<double> sw, Tensor out) const override {
    if (!supports(input, size, align, sh, sw, out) ||
        input.shape() != input_shape_ || input.strides() != input_strides_ ||
        input.dtype() != input_type_ || out.strides() != out_strides_ ||
        size != output_size_ || align != align_corners_ || sh != scales_h_ ||
        sw != scales_w_ || out.device().index() != device_index_) {
      throw std::invalid_argument("UpsampleBilinear2d incompatible metadata");
    }
    // Cached descriptors may be rebound to different storage at each call.
    const auto x = reinterpret_cast<uintptr_t>(input.data());
    const auto y = reinterpret_cast<uintptr_t>(out.data());
    const auto width = input.element_size();
    if (!x || !y || x % width || y % width ||
        (x <= y ? y - x < Span(input, false) : x - y < Span(out, true)))
      throw std::invalid_argument(
          "UpsampleBilinear2d invalid or aliased storage");

    // NineToothed passes floating scalars by value through host double views.
    double scale_h = Ratio(input.size(2), size[0], align, sh);
    double scale_w = Ratio(input.size(3), size[1], align, sw);
    double shift = align ? 0.0 : 0.5;
    if (launch_infini_ops_ninetoothed_upsample_bilinear2d(
            stream_, ninetoothed::Tensor(input), ninetoothed::Tensor(out),
            NineToothedTensor{&scale_h, nullptr, nullptr},
            NineToothedTensor{&scale_w, nullptr, nullptr},
            NineToothedTensor{&shift, nullptr, nullptr},
            ninetoothed::DataTypeIndex(input.dtype())) != 0)
      throw std::runtime_error("UpsampleBilinear2d launch failed");
  }

 private:
  static bool ValidScale(std::optional<double> scale) {
    return !scale ||
           (std::isfinite(*scale) &&
            (*scale <= 0 || std::isfinite(static_cast<float>(1.0 / *scale))));
  }

  static float Ratio(int64_t in, int64_t out, bool align,
                     std::optional<double> scale) {
    if (in == out) return 1.0f;
    if (align) return out == 1 ? 0.0f : static_cast<float>(in - 1) / (out - 1);
    // ATen also accepts a nonpositive sentinel for an inferred ratio.
    return scale && *scale > 0 ? static_cast<float>(1.0 / *scale)
                               : static_cast<float>(in) / out;
  }

  // Return the byte span, or zero for an unsafe layout. Read-only inputs
  // may broadcast. Output axes must describe disjoint slices in stride order.
  static size_t Span(const Tensor& t, bool writable) {
    std::array<int, 4> axes{0, 1, 2, 3};
    const auto& strides = t.strides();
    if (writable)
      std::sort(axes.begin(), axes.end(),
                [&](int i, int j) { return strides[i] < strides[j]; });
    const size_t limit = std::numeric_limits<int64_t>::max() / t.element_size();
    size_t span = 1;
    for (int i : axes) {
      const auto extent = t.size(i);
      if (!extent || extent > limit || strides[i] < 0) return 0;
      if (extent == 1) continue;
      const auto stride = static_cast<size_t>(strides[i]);
      if ((writable && stride < span) || stride > (limit - span) / (extent - 1))
        return 0;
      span += (extent - 1) * stride;
    }
    return span * t.element_size();
  }
};
}  // namespace detail

#ifdef WITH_METAX
template <>
class Operator<UpsampleBilinear2d, Device::Type::kMetax, 9>
    : public detail::NineToothedBilinear<Device::Type::kMetax> {
 public:
  using detail::NineToothedBilinear<Device::Type::kMetax>::NineToothedBilinear;
};
#endif

#ifdef WITH_NVIDIA
template <>
class Operator<UpsampleBilinear2d, Device::Type::kNvidia, 9>
    : public detail::NineToothedBilinear<Device::Type::kNvidia> {
 public:
  using detail::NineToothedBilinear<Device::Type::kNvidia>::NineToothedBilinear;
};
#endif
}  // namespace infini::ops
