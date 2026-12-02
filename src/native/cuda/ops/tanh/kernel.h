#ifndef INFINI_OPS_CUDA_TANH_KERNEL_H_
#define INFINI_OPS_CUDA_TANH_KERNEL_H_

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstring>
#include <vector>

#include "base/tanh.h"
#include "common/generic_utils.h"
#include "data_type.h"
#include "dispatcher.h"
#include "native/cuda/device_buffer.h"
#include "native/cuda/kernel_commons.cuh"
#include "native/cuda/ops/tanh/kernel.cuh"
#include "native/cuda/runtime_utils.h"

namespace infini::ops {

template <typename Backend>
class CudaTanh : public Tanh {
 public:
  CudaTanh(const Tensor input, Tensor out)
      : Tanh{input, out},
        ndim_{out.ndim()},
        output_size_{out.numel()},
        is_input_contiguous_{input.IsContiguous()},
        is_out_contiguous_{out.IsContiguous()} {
    assert(input_shape_ == out_shape_ &&
           "`Tanh` input and output shapes must match");
    assert(input_type_ == out_type_ &&
           "`Tanh` input and output dtypes must match");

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
    assert(status == Backend::kSuccess && "`CudaTanh` metadata copy failed");
    (void)status;
  }

  void operator()(const Tensor input, Tensor out) const override {
    if (output_size_ == 0) {
      return;
    }

    auto cuda_stream =
        static_cast<typename Backend::Stream>(stream_ ? stream_ : 0);
    dim3 block(std::min(static_cast<Tensor::Size>(256), output_size_));
    dim3 grid(utils::CeilDiv(output_size_, block.x));
    DispatchFunc<AllFloatTypes>(
        {static_cast<int64_t>(out_type_)},
        [&](auto list_tag) {
          using T = TypeMapType<Backend::kDeviceType, ListGet<0>(list_tag)>;
          TanhKernel<Backend::kDeviceType, T><<<grid, block, 0, cuda_stream>>>(
              reinterpret_cast<T*>(out.data()),
              reinterpret_cast<const T*>(input.data()), d_out_shape_,
              d_input_shape_, d_out_strides_, d_input_strides_, output_size_,
              ndim_, is_out_contiguous_, is_input_contiguous_);
        },
        "CudaTanh::operator()");
  }

 private:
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
