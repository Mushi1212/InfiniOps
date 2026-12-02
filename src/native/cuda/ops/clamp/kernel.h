#ifndef INFINI_OPS_CUDA_CLAMP_KERNEL_H_
#define INFINI_OPS_CUDA_CLAMP_KERNEL_H_

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstring>
#include <optional>
#include <vector>

#include "base/clamp.h"
#include "common/generic_utils.h"
#include "data_type.h"
#include "dispatcher.h"
#include "native/cuda/device_buffer.h"
#include "native/cuda/kernel_commons.cuh"
#include "native/cuda/ops/clamp/kernel.cuh"
#include "native/cuda/runtime_utils.h"

namespace infini::ops {

template <typename Backend>
class CudaClamp : public Clamp {
 public:
  CudaClamp(const Tensor input, const std::optional<double> min,
            const std::optional<double> max, Tensor out)
      : Clamp{input, min, max, out},
        ndim_{out.ndim()},
        output_size_{out.numel()},
        is_input_contiguous_{input.IsContiguous()},
        is_out_contiguous_{out.IsContiguous()} {
    InitMetadata();
  }

  CudaClamp(const Tensor input, const std::optional<Tensor> min,
            const std::optional<Tensor> max, Tensor out)
      : Clamp{input, min, max, out},
        ndim_{out.ndim()},
        output_size_{out.numel()},
        is_input_contiguous_{input.IsContiguous()},
        is_out_contiguous_{out.IsContiguous()} {
    assert((!min.has_value() || min->numel() == 1) &&
           "`CudaClamp` tensor `min` must be scalar");
    assert((!max.has_value() || max->numel() == 1) &&
           "`CudaClamp` tensor `max` must be scalar");
    InitMetadata();
  }

  void operator()(const Tensor input, const std::optional<double> min,
                  const std::optional<double> max, Tensor out) const override {
    if (output_size_ == 0) {
      return;
    }

    auto cuda_stream =
        static_cast<typename Backend::Stream>(stream_ ? stream_ : 0);
    dim3 block(std::min(static_cast<Tensor::Size>(256), output_size_));
    dim3 grid(utils::CeilDiv(output_size_, block.x));
    const bool has_lo = min.has_value();
    const bool has_hi = max.has_value();
    const float lo = has_lo ? static_cast<float>(*min) : 0.0f;
    const float hi = has_hi ? static_cast<float>(*max) : 0.0f;
    DispatchFunc<AllFloatTypes>(
        {static_cast<int64_t>(out_type_)},
        [&](auto list_tag) {
          using T = TypeMapType<Backend::kDeviceType, ListGet<0>(list_tag)>;
          ClampScalarKernel<Backend::kDeviceType, T>
              <<<grid, block, 0, cuda_stream>>>(
                  reinterpret_cast<T*>(out.data()),
                  reinterpret_cast<const T*>(input.data()), d_out_shape_,
                  d_input_shape_, d_out_strides_, d_input_strides_,
                  output_size_, ndim_, is_out_contiguous_, is_input_contiguous_,
                  has_lo, lo, has_hi, hi);
        },
        "CudaClamp::operator()(scalar)");
  }

  void operator()(const Tensor input, const std::optional<Tensor> min,
                  const std::optional<Tensor> max, Tensor out) const override {
    if (output_size_ == 0) {
      return;
    }

    auto cuda_stream =
        static_cast<typename Backend::Stream>(stream_ ? stream_ : 0);
    dim3 block(std::min(static_cast<Tensor::Size>(256), output_size_));
    dim3 grid(utils::CeilDiv(output_size_, block.x));
    DataType bound_dt = min.has_value()
                            ? min->dtype()
                            : (max.has_value() ? max->dtype() : out_type_);
    assert((!min.has_value() || !max.has_value() ||
            min->dtype() == max->dtype()) &&
           "`CudaClamp` `min` and `max` tensor dtypes must match");
    using FloatTypes =
        List<DataType::kFloat32, DataType::kFloat16, DataType::kBFloat16>;
    DispatchFunc<FloatTypes, FloatTypes>(
        {static_cast<int64_t>(out_type_), static_cast<int64_t>(bound_dt)},
        [&](auto list_tag) {
          using T = TypeMapType<Backend::kDeviceType, ListGet<0>(list_tag)>;
          using BoundT =
              TypeMapType<Backend::kDeviceType, ListGet<1>(list_tag)>;
          const BoundT* min_ptr =
              min.has_value() ? reinterpret_cast<const BoundT*>(min->data())
                              : nullptr;
          const BoundT* max_ptr =
              max.has_value() ? reinterpret_cast<const BoundT*>(max->data())
                              : nullptr;
          ClampTensorBoundKernel<Backend::kDeviceType, T, BoundT>
              <<<grid, block, 0, cuda_stream>>>(
                  reinterpret_cast<T*>(out.data()),
                  reinterpret_cast<const T*>(input.data()), min_ptr, max_ptr,
                  d_out_shape_, d_input_shape_, d_out_strides_,
                  d_input_strides_, output_size_, ndim_, is_out_contiguous_,
                  is_input_contiguous_);
        },
        "CudaClamp::operator()(tensor)");
  }

 private:
  void InitMetadata() {
    assert(input_shape_ == out_shape_ &&
           "`Clamp` input and output shapes must match");
    assert(input_type_ == out_type_ &&
           "`Clamp` input and output dtypes must match");

    if (output_size_ == 0 || (is_input_contiguous_ && is_out_contiguous_)) {
      return;
    }

    const size_t shape_size = ndim_ * sizeof(*d_input_shape_);
    const size_t strides_size = ndim_ * sizeof(*d_input_strides_);
    const size_t metadata_size = 2 * (shape_size + strides_size);
    if (metadata_size == 0) {
      return;
    }

    std::vector<std::byte> metadata(metadata_size);
    auto* d_meta = metadata_.Allocate(metadata_size);
    size_t offset = 0;

    d_input_shape_ = reinterpret_cast<Tensor::Size*>(d_meta + offset);
    std::memcpy(metadata.data() + offset, input_shape_.data(), shape_size);
    offset += shape_size;

    d_out_shape_ = reinterpret_cast<Tensor::Size*>(d_meta + offset);
    std::memcpy(metadata.data() + offset, out_shape_.data(), shape_size);
    offset += shape_size;

    d_input_strides_ = reinterpret_cast<Tensor::Stride*>(d_meta + offset);
    std::memcpy(metadata.data() + offset, input_strides_.data(), strides_size);
    offset += strides_size;

    d_out_strides_ = reinterpret_cast<Tensor::Stride*>(d_meta + offset);
    std::memcpy(metadata.data() + offset, out_strides_.data(), strides_size);

    const auto status = Backend::Memcpy(d_meta, metadata.data(), metadata_size,
                                        Backend::kMemcpyHostToDevice);
    assert(status == Backend::kSuccess && "`CudaClamp` metadata copy failed");
    (void)status;
  }

  Tensor::Size ndim_{0};

  Tensor::Size output_size_{0};

  bool is_input_contiguous_{false};

  bool is_out_contiguous_{false};

  CudaDeviceBuffer<Backend> metadata_;

  Tensor::Size* d_input_shape_{nullptr};

  Tensor::Size* d_out_shape_{nullptr};

  Tensor::Stride* d_input_strides_{nullptr};

  Tensor::Stride* d_out_strides_{nullptr};
};

}  // namespace infini::ops

#endif
