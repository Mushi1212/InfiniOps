#ifndef INFINI_OPS_NINETOOTHED_CONVOLUTION_H_
#define INFINI_OPS_NINETOOTHED_CONVOLUTION_H_

#include <cassert>
#include <stdexcept>
#include <cstdint>
#include <optional>
#include <vector>

#include "base/convolution.h"
#include "convolution/infini_ops_ninetoothed_convolution.h"
#include "data_type.h"
#include "ninetoothed/tensor.h"

namespace infini::ops {

namespace detail {

class NineToothedConvolutionImpl : public Convolution {
 public:
  using Convolution::Convolution;
  using Convolution::operator();

  static bool supports(const Tensor input, const Tensor weight,
                       std::optional<Tensor> bias,
                       const std::vector<int64_t> stride,
                       const std::vector<int64_t> padding,
                       const std::vector<int64_t> dilation,
                       const bool transposed,
                       const std::vector<int64_t> output_padding,
                       const int64_t groups, Tensor out) {
#ifdef WITH_ILUVATAR
    if (input.dtype() != DataType::kBFloat16 || input.ndim() != 4 || input.size(1) != 3 ||
        input.size(2) != 14 || input.size(3) != 14364 ||
        weight.shape() != Tensor::Shape{1152, 3, 14, 14} ||
        !weight.IsContiguous() || !input.IsContiguous() || !out.IsContiguous() ||
        (bias && (!bias->IsContiguous() || bias->numel() != 1152)) ||
        out.numel() > INT32_MAX) return false;
#endif
    if (transposed || groups != 1) return false;
    if (input.ndim() != 4 || weight.ndim() != 4 || out.ndim() != 4) return false;
    if (stride.size() != 2 || padding.size() != 2 || dilation.size() != 2 ||
        output_padding.size() != 2) {
      return false;
    }
    if (padding[0] != 0 || padding[1] != 0 || dilation[0] != 1 ||
        dilation[1] != 1 || output_padding[0] != 0 || output_padding[1] != 0) {
      return false;
    }
    const auto kh = static_cast<int64_t>(weight.size(2));
    const auto kw = static_cast<int64_t>(weight.size(3));
    if (stride[0] != kh || stride[1] != kw) return false;
    if (static_cast<int64_t>(input.size(2)) !=
            static_cast<int64_t>(out.size(2)) * kh ||
        static_cast<int64_t>(input.size(3)) !=
            static_cast<int64_t>(out.size(3)) * kw) {
      return false;
    }
    if (input.dtype() != weight.dtype() || input.dtype() != out.dtype()) {
      return false;
    }
    if (ninetoothed::DataTypeIndex(input.dtype()) < 0) return false;
    if (bias.has_value() && bias->dtype() != input.dtype()) return false;
    // Require contiguous weight so [C_out, C_in, kH, kW] flattens cleanly to [C_out, K].
    const auto& ws = weight.shape();
    const auto& wst = weight.strides();
    if (wst.size() == 4) {
      const int64_t expected_w2 = static_cast<int64_t>(ws[3]);
      const int64_t expected_w1 = expected_w2 * static_cast<int64_t>(ws[2]);
      const int64_t expected_w0 = expected_w1 * static_cast<int64_t>(ws[1]);
      if (wst[3] != 1 || wst[2] != expected_w2 || wst[1] != expected_w1 ||
          wst[0] != expected_w0) {
        return false;
      }
    }
    return true;
  }

  void operator()(const Tensor input, const Tensor weight,
                  std::optional<Tensor> bias,
                  const std::vector<int64_t> stride,
                  const std::vector<int64_t> padding,
                  const std::vector<int64_t> dilation, const bool transposed,
                  const std::vector<int64_t> output_padding,
                  const int64_t groups, Tensor out) const override {
#ifdef WITH_ILUVATAR
    const int rc = launch_iluvatar_convolution(
        stream_, input.data(), weight.data(), bias ? bias->data() : nullptr,
        out.data(), input.size(0));
    if (rc != 0) throw std::runtime_error("Iluvatar Convolution launch failed");
#else
    assert(supports(input, weight, bias, stride, padding, dilation, transposed,
                    output_padding, groups, out) &&
           "NineToothed `Convolution` received unsupported arguments");

    const std::uint64_t n = static_cast<std::uint64_t>(input.size(0));
    const std::uint64_t c_in = static_cast<std::uint64_t>(input.size(1));
    const std::uint64_t c_out = static_cast<std::uint64_t>(weight.size(0));
    const std::uint64_t kh = static_cast<std::uint64_t>(weight.size(2));
    const std::uint64_t kw = static_cast<std::uint64_t>(weight.size(3));
    const std::uint64_t out_h = static_cast<std::uint64_t>(out.size(2));
    const std::uint64_t out_w = static_cast<std::uint64_t>(out.size(3));

    const auto& in_st = input.strides();
    std::uint64_t input_6d_shape[6] = {n, out_h, out_w, c_in, kh, kw};
    std::int64_t input_6d_strides[6] = {
        static_cast<std::int64_t>(in_st[0]),
        static_cast<std::int64_t>(in_st[2]) * static_cast<std::int64_t>(kh),
        static_cast<std::int64_t>(in_st[3]) * static_cast<std::int64_t>(kw),
        static_cast<std::int64_t>(in_st[1]),
        static_cast<std::int64_t>(in_st[2]),
        static_cast<std::int64_t>(in_st[3]),
    };

    const std::uint64_t k_total = c_in * kh * kw;
    std::uint64_t weight_2d_shape[2] = {c_out, k_total};
    std::int64_t weight_2d_strides[2] = {static_cast<std::int64_t>(k_total), 1};

    const std::uint64_t m_total = n * out_h * out_w;
    std::uint64_t bias_2d_shape[2] = {m_total, c_out};
    std::int64_t bias_2d_strides[2] = {
        0,
        bias.has_value()
            ? (bias->strides().empty()
                   ? 1
                   : static_cast<std::int64_t>(bias->strides().back()))
            : 0,
    };

    double has_bias_value = bias.has_value() ? 1.0 : 0.0;
    std::uint64_t empty_shape[1] = {};
    std::int64_t empty_strides[1] = {};

    ninetoothed::Tensor input_tensor(const_cast<void*>(input.data()),
                                     input_6d_shape, input_6d_strides);
    ninetoothed::Tensor weight_tensor(const_cast<void*>(weight.data()),
                                      weight_2d_shape, weight_2d_strides);
    ninetoothed::Tensor bias_tensor(
        bias.has_value() ? const_cast<void*>(bias->data())
                         : const_cast<void*>(out.data()),
        bias_2d_shape, bias_2d_strides);
    ninetoothed::Tensor has_bias_tensor(has_bias_value, empty_shape,
                                        empty_strides);
    ninetoothed::Tensor out_tensor(out);

    const int dtype_index = ninetoothed::DataTypeIndex(out.dtype());
    assert(dtype_index >= 0 &&
           "NineToothed `Convolution` supports only float16, bfloat16, and "
           "float32");

    auto result = launch_infini_ops_ninetoothed_convolution(
        static_cast<NineToothedStream>(stream_), input_tensor, weight_tensor,
        bias_tensor, has_bias_tensor, out_tensor, dtype_index);
    assert(result == 0 && "NineToothed `Convolution` launch failed");
#endif
  }
};

}  // namespace detail

#ifdef WITH_ILUVATAR
// Let the dispatcher check the supported shape before selecting a provider.
template <>
struct detail::AutomaticDefault<Convolution> : std::true_type {};

template <>
class Operator<Convolution, Device::Type::kIluvatar, 9>
    : public detail::NineToothedConvolutionImpl {
 public:
  using detail::NineToothedConvolutionImpl::NineToothedConvolutionImpl;
  using detail::NineToothedConvolutionImpl::operator();
};
#endif

#ifdef WITH_NVIDIA
template <>
class Operator<Convolution, Device::Type::kNvidia, 9>
    : public detail::NineToothedConvolutionImpl {
 public:
  using detail::NineToothedConvolutionImpl::NineToothedConvolutionImpl;
  using detail::NineToothedConvolutionImpl::operator();
};
#endif

#ifdef WITH_METAX
template <>
class Operator<Convolution, Device::Type::kMetax, 9>
    : public detail::NineToothedConvolutionImpl {
 public:
  using detail::NineToothedConvolutionImpl::NineToothedConvolutionImpl;
  using detail::NineToothedConvolutionImpl::operator();
};
#endif

}  // namespace infini::ops

#endif
