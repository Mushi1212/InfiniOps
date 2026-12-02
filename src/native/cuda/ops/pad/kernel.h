#ifndef INFINI_OPS_CUDA_PAD_KERNEL_H_
#define INFINI_OPS_CUDA_PAD_KERNEL_H_

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <string>
#include <vector>

#include "base/pad.h"
#include "common/generic_utils.h"
#include "data_type.h"
#include "dispatcher.h"
#include "native/cuda/device_buffer.h"
#include "native/cuda/kernel_commons.cuh"
#include "native/cuda/ops/pad/kernel.cuh"
#include "native/cuda/runtime_utils.h"

namespace infini::ops {

template <typename Backend>
class CudaPad : public Pad {
 public:
  static bool supports(const Tensor input, const std::vector<int64_t> pad,
                       const std::string mode, const std::optional<double>,
                       Tensor out) {
    if (mode != "constant") {
      return false;
    }
    if (input.device() != out.device() || input.dtype() != out.dtype()) {
      return false;
    }
    if (input.ndim() != out.ndim() || (pad.size() % 2) != 0 ||
        pad.size() > 2 * input.ndim()) {
      return false;
    }
    return true;
  }

  CudaPad(const Tensor input, const std::vector<int64_t> pad,
          const std::string mode, const std::optional<double> value, Tensor out)
      : Pad{input, pad, mode, value, out},
        ndim_{out.ndim()},
        output_size_{out.numel()} {
    assert(mode == "constant" && "`CudaPad` only supports `constant` mode");

    if (output_size_ == 0) {
      return;
    }

    std::vector<int64_t> pad_before(ndim_, 0);
    const size_t num_pairs = pad.size() / 2;
    for (size_t i = 0; i < num_pairs; ++i) {
      pad_before[ndim_ - 1 - i] = pad[2 * i];
    }

    const size_t shape_bytes = ndim_ * sizeof(size_t);
    const size_t stride_bytes = ndim_ * sizeof(ptrdiff_t);
    const size_t pad_bytes = ndim_ * sizeof(int64_t);
    const size_t total = 2 * shape_bytes + 2 * stride_bytes + pad_bytes;

    std::vector<std::byte> host(total);
    auto* d_meta = metadata_.Allocate(total);
    size_t off = 0;

    d_out_shape_ = reinterpret_cast<size_t*>(d_meta + off);
    std::memcpy(host.data() + off, out.shape().data(), shape_bytes);
    off += shape_bytes;

    d_in_shape_ = reinterpret_cast<size_t*>(d_meta + off);
    std::memcpy(host.data() + off, input.shape().data(), shape_bytes);
    off += shape_bytes;

    d_out_strides_ = reinterpret_cast<ptrdiff_t*>(d_meta + off);
    std::memcpy(host.data() + off, out.strides().data(), stride_bytes);
    off += stride_bytes;

    d_in_strides_ = reinterpret_cast<ptrdiff_t*>(d_meta + off);
    std::memcpy(host.data() + off, input.strides().data(), stride_bytes);
    off += stride_bytes;

    d_pad_before_ = reinterpret_cast<int64_t*>(d_meta + off);
    std::memcpy(host.data() + off, pad_before.data(), pad_bytes);

    const auto status = Backend::Memcpy(d_meta, host.data(), total,
                                        Backend::kMemcpyHostToDevice);
    assert(status == Backend::kSuccess && "`CudaPad` metadata copy failed");
    (void)status;
  }

  void operator()(const Tensor input, const std::vector<int64_t>,
                  const std::string, const std::optional<double> value,
                  Tensor out) const override {
    if (output_size_ == 0) {
      return;
    }

    auto cuda_stream =
        static_cast<typename Backend::Stream>(stream_ ? stream_ : 0);
    dim3 block(std::min(static_cast<size_t>(256), output_size_));
    dim3 grid(utils::CeilDiv(output_size_, static_cast<size_t>(block.x)));
    const double fill_d = value.value_or(0.0);
    DispatchFunc<AllFloatTypes>(
        {static_cast<int64_t>(out.dtype())},
        [&](auto list_tag) {
          using T = TypeMapType<Backend::kDeviceType, ListGet<0>(list_tag)>;
          T fill_val = Caster<Backend::kDeviceType>::template Cast<T>(
              static_cast<float>(fill_d));
          PadConstantKernel<Backend::kDeviceType, T>
              <<<grid, block, 0, cuda_stream>>>(
                  reinterpret_cast<T*>(out.data()),
                  reinterpret_cast<const T*>(input.data()), d_out_shape_,
                  d_in_shape_, d_out_strides_, d_in_strides_, d_pad_before_,
                  output_size_, ndim_, fill_val);
        },
        "CudaPad::operator()");
  }

 private:
  size_t ndim_{0};

  size_t output_size_{0};

  CudaDeviceBuffer<Backend> metadata_;

  size_t* d_out_shape_{nullptr};

  size_t* d_in_shape_{nullptr};

  ptrdiff_t* d_out_strides_{nullptr};

  ptrdiff_t* d_in_strides_{nullptr};

  int64_t* d_pad_before_{nullptr};
};

}  // namespace infini::ops

#endif
