#ifndef INFINI_OPS_CUDA_ADD_KERNEL_H_
#define INFINI_OPS_CUDA_ADD_KERNEL_H_

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

#include "base/add.h"
#include "common/generic_utils.h"
#include "host_range_profiler.h"
#include "native/cuda/device_buffer.h"
#include "native/cuda/kernel_commons.cuh"
#include "native/cuda/ops/add/kernel.cuh"
#include "native/cuda/runtime_utils.h"

namespace infini::ops {

template <typename Backend>
class CudaAdd : public Add {
 public:
  static bool supports(const Config& config, const Tensor input,
                       const Tensor other, double, Tensor out) {
    if constexpr (Backend::kDeviceType == Device::Type::kMetax ||
                  Backend::kDeviceType == Device::Type::kNvidia ||
                  Backend::kDeviceType == Device::Type::kMoore ||
                  Backend::kDeviceType == Device::Type::kIluvatar) {
      if (config.implementation_index() == Config::kAutomaticImplementation &&
          detail::ListContains(
              static_cast<std::size_t>(9),
              typename ActiveImplementations<Add,
                                             Backend::kDeviceType>::type{})) {
        const bool dtype_ok = input.dtype() == DataType::kFloat16 ||
                              input.dtype() == DataType::kBFloat16 ||
                              input.dtype() == DataType::kFloat32;
        const auto n = out.numel();
        const bool base_ok =
            out.IsContiguous() && input.dtype() == other.dtype() &&
            input.dtype() == out.dtype() && dtype_ok && n > 0 &&
            n <= std::numeric_limits<int32_t>::max() &&
            (reinterpret_cast<std::uintptr_t>(input.data()) % 16) == 0 &&
            (reinterpret_cast<std::uintptr_t>(other.data()) % 16) == 0 &&
            (reinterpret_cast<std::uintptr_t>(out.data()) % 16) == 0;
        if (base_ok) {
          const bool flat_ok =
              (input.IsContiguous() || input.ndim() == 3) &&
              input.shape() == out.shape() && other.shape() == out.shape() &&
              other.IsContiguous() &&
              ((n + 1023) / 1024) <= static_cast<Tensor::Size>(
                                         std::numeric_limits<uint32_t>::max());
          bool bcast_ok = false;
          if (!flat_ok && input.IsContiguous() && out.ndim() >= 2 &&
              input.shape() == out.shape() && other.ndim() > 0 &&
              other.IsContiguous()) {
            const auto c = out.size(-1);
            if (c > 0 && (c % 16) == 0 &&
                c <= static_cast<Tensor::Size>(
                         std::numeric_limits<int32_t>::max()) &&
                other.size(-1) == c && other.numel() == c) {
              const auto num_rows = n / c;
              bcast_ok = num_rows > 0 &&
                         num_rows <= static_cast<Tensor::Size>(
                                         std::numeric_limits<uint32_t>::max());
            }
          }
          if (flat_ok || bcast_ok) {
            return false;
          }
        }
      }
    }
    return true;
  }

  static bool supports(const Config& config, const Tensor input,
                       const Tensor other, Tensor out) {
    return supports(config, input, other, 1.0, out);
  }

  CudaAdd(const Tensor input, const Tensor other, const double alpha,
          Tensor out)
      : Add{input, other, alpha, out} {
    const size_t shape_size = ndim_ * sizeof(*d_input_shape_);
    const size_t strides_size = ndim_ * sizeof(*d_input_strides_);
    const size_t metadata_size = 3 * (shape_size + strides_size);
    if (!metadata_size) return;
    std::vector<std::byte> metadata(metadata_size);

    auto* d_metadata_ = metadata_.Allocate(metadata_size);

    size_t offset = 0;
    d_input_shape_ = reinterpret_cast<Tensor::Size*>(d_metadata_ + offset);
    std::memcpy(metadata.data() + offset, input_shape_.data(), shape_size);
    offset += shape_size;

    d_other_shape_ = reinterpret_cast<Tensor::Size*>(d_metadata_ + offset);
    std::memcpy(metadata.data() + offset, other_shape_.data(), shape_size);
    offset += shape_size;

    d_out_shape_ = reinterpret_cast<Tensor::Size*>(d_metadata_ + offset);
    std::memcpy(metadata.data() + offset, out_shape_.data(), shape_size);
    offset += shape_size;

    d_input_strides_ = reinterpret_cast<Tensor::Stride*>(d_metadata_ + offset);
    std::memcpy(metadata.data() + offset, input_strides_.data(), strides_size);
    offset += strides_size;

    d_other_strides_ = reinterpret_cast<Tensor::Stride*>(d_metadata_ + offset);
    std::memcpy(metadata.data() + offset, other_strides_.data(), strides_size);
    offset += strides_size;

    d_out_strides_ = reinterpret_cast<Tensor::Stride*>(d_metadata_ + offset);
    std::memcpy(metadata.data() + offset, out_strides_.data(), strides_size);

    if (Backend::Memcpy(d_metadata_, metadata.data(), metadata_size,
                        Backend::kMemcpyHostToDevice) != Backend::kSuccess)
      throw std::runtime_error("CudaAdd metadata copy failed");
  }

  CudaAdd(const Tensor input, const Tensor other, Tensor out)
      : CudaAdd{input, other, 1.0, out} {}

  void operator()(const Tensor input, const Tensor other, const double alpha,
                  Tensor out) const override {
    if (output_size_ == 0) {
      return;
    }

    [[maybe_unused]] HostRangeScope host_range_backend_submit{
        HostRangeLayer::kBackendSubmit};

    DispatchFunc<AllTypes, AllCudaBlockSizes>(
        {static_cast<int64_t>(out_type_), block_size_},
        [&](auto list_tag) {
          using T = TypeMapType<Backend::kDeviceType, ListGet<0>(list_tag)>;
          constexpr int kBlockSize = ListGet<1>(list_tag);

          auto cuda_stream =
              static_cast<typename Backend::Stream>(stream_ ? stream_ : 0);
          dim3 blockDims(
              std::min(static_cast<Tensor::Size>(block_size_), output_size_));
          dim3 gridDims(utils::CeilDiv(output_size_, blockDims.x));

          T* d_out = reinterpret_cast<T*>(out.data());
          const T* d_input = reinterpret_cast<const T*>(input.data());
          const T* d_other = reinterpret_cast<const T*>(other.data());

          AddKernel<Backend::kDeviceType, T, kBlockSize>
              <<<gridDims, blockDims, 0, cuda_stream>>>(
                  d_out, d_input, d_other, d_out_shape_, d_input_shape_,
                  d_other_shape_, d_out_strides_, d_input_strides_,
                  d_other_strides_, output_size_, ndim_, is_out_contiguous_,
                  is_input_contiguous_, is_other_contiguous_, alpha);
        },
        "CudaAdd::operator()");
  }

 private:
  const int block_size_ =
      RuntimeUtils<Backend::kDeviceType>::GetOptimalBlockSize();
  CudaDeviceBuffer<Backend> metadata_;

  Tensor::Size* d_input_shape_{nullptr};

  Tensor::Size* d_other_shape_{nullptr};

  Tensor::Size* d_out_shape_{nullptr};

  Tensor::Stride* d_input_strides_{nullptr};

  Tensor::Stride* d_other_strides_{nullptr};

  Tensor::Stride* d_out_strides_{nullptr};
};

}  // namespace infini::ops

#endif
