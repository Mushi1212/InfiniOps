#ifndef INFINI_OPS_CUDA_CAST_KERNEL_H_
#define INFINI_OPS_CUDA_CAST_KERNEL_H_

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstring>
#include <vector>

#include "base/cast.h"
#include "common/generic_utils.h"
#include "data_type.h"
#include "dispatcher.h"
#include "native/cuda/device_buffer.h"
#include "native/cuda/kernel_commons.cuh"
#include "native/cuda/ops/cast/kernel.cuh"
#include "native/cuda/runtime_utils.h"

namespace infini::ops {

template <typename Backend>
class CudaCast : public Cast {
 public:
  static bool supports(const Tensor input, Tensor out) {
    if (input.device() != out.device() || input.shape() != out.shape()) {
      return false;
    }
    auto ok = [](DataType dt) {
      return dt == DataType::kFloat32 || dt == DataType::kFloat16 ||
             dt == DataType::kBFloat16 || dt == DataType::kFloat64;
    };
    return ok(input.dtype()) && ok(out.dtype());
  }

  CudaCast(const Tensor input, Tensor out) : Cast{input, out} {
    assert(input.device() == out.device() &&
           "`Cast` input and output devices must match");
    assert(input.shape() == out.shape() &&
           "`Cast` input and output shapes must match");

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
    assert(status == Backend::kSuccess && "`CudaCast` metadata copy failed");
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
    using FloatTypes = List<DataType::kFloat32, DataType::kFloat16,
                            DataType::kBFloat16, DataType::kFloat64>;
    DispatchFunc<FloatTypes, FloatTypes>(
        {static_cast<int64_t>(input_dtype_), static_cast<int64_t>(out_dtype_)},
        [&](auto list_tag) {
          using InT = TypeMapType<Backend::kDeviceType, ListGet<0>(list_tag)>;
          using OutT = TypeMapType<Backend::kDeviceType, ListGet<1>(list_tag)>;
          CastKernel<Backend::kDeviceType, InT, OutT>
              <<<grid, block, 0, cuda_stream>>>(
                  reinterpret_cast<OutT*>(out.data()),
                  reinterpret_cast<const InT*>(input.data()), d_out_shape_,
                  d_input_shape_, d_out_strides_, d_input_strides_,
                  output_size_, ndim_, is_out_contiguous_,
                  is_input_contiguous_);
        },
        "CudaCast::operator()");
  }

 private:
  CudaDeviceBuffer<Backend> metadata_;

  Tensor::Size* d_input_shape_{nullptr};

  Tensor::Size* d_out_shape_{nullptr};

  Tensor::Stride* d_input_strides_{nullptr};

  Tensor::Stride* d_out_strides_{nullptr};
};

}  // namespace infini::ops

#endif
