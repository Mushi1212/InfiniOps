#ifndef INFINI_OPS_CUDA_FUSED_ADD_RMS_NORM_KERNEL_H_
#define INFINI_OPS_CUDA_FUSED_ADD_RMS_NORM_KERNEL_H_

#include <cassert>
#include <cstdint>
#include <limits>
#include <optional>

#include "base/fused_add_rms_norm.h"
#include "data_type.h"
#include "dispatcher.h"
#include "native/cuda/kernel_commons.cuh"
#include "native/cuda/ops/fused_add_rms_norm/kernel.cuh"
#include "native/cuda/runtime_utils.h"

namespace infini::ops {

template <typename Backend>
class CudaFusedAddRmsNorm : public FusedAddRmsNorm {
 public:
  using FusedAddRmsNorm::FusedAddRmsNorm;

  static bool supports(const Config& config, Tensor input, Tensor residual,
                       const std::optional<Tensor> weight, float) {
    if constexpr (Backend::kDeviceType == Device::Type::kMetax ||
                  Backend::kDeviceType == Device::Type::kNvidia ||
                  Backend::kDeviceType == Device::Type::kIluvatar) {
      if (config.implementation_index() == Config::kAutomaticImplementation &&
          detail::ListContains(
              static_cast<std::size_t>(9),
              typename ActiveImplementations<FusedAddRmsNorm,
                                             Backend::kDeviceType>::type{})) {
        const auto dim = input.size(-1);
        const auto num_tokens = dim == 0 ? 0 : input.numel() / dim;
        const bool dtype_supported =
            input.dtype() == DataType::kFloat16 ||
            input.dtype() == DataType::kBFloat16 ||
            input.dtype() == DataType::kFloat32;
        const bool stride_ok =
            input.ndim() >= 2 && input.stride(-1) == 1 &&
            residual.stride(-1) == 1 &&
            input.stride(input.ndim() - 2) > 0 &&
            residual.stride(residual.ndim() - 2) > 0 &&
            (input.stride(input.ndim() - 2) % 16) == 0 &&
            (residual.stride(residual.ndim() - 2) % 16) == 0;
        const bool ptr_ok =
            (reinterpret_cast<std::uintptr_t>(input.data()) % 16) == 0 &&
            (reinterpret_cast<std::uintptr_t>(residual.data()) % 16) == 0 &&
            (!weight.has_value() ||
             (weight->ndim() == 1 && weight->size(0) == dim &&
              weight->stride(0) == 1 &&
              (reinterpret_cast<std::uintptr_t>(weight->data()) % 16) == 0));
        const bool nt_supported =
            input.shape() == residual.shape() && dim > 0 && dim <= 8192 && (dim % 16) == 0 &&
            num_tokens > 0 &&
            num_tokens <= static_cast<Tensor::Size>(
                              std::numeric_limits<uint32_t>::max()) &&
            dtype_supported && input.dtype() == residual.dtype() &&
            (!weight.has_value() || weight->dtype() == input.dtype()) &&
            stride_ok && ptr_ok;
        if (nt_supported) {
          if constexpr (Backend::kDeviceType == Device::Type::kMetax) {
            constexpr Tensor::Size kMetaxNineToothedMaxTokens = 128;
            if (num_tokens <= kMetaxNineToothedMaxTokens) {
              return false;
            }
          } else {
            return false;
          }
        }
      }
    }
    return true;
  }

  void operator()(Tensor input, Tensor residual,
                  const std::optional<Tensor> weight, float) const override {
    auto cuda_stream =
        static_cast<typename Backend::Stream>(stream_ ? stream_ : 0);

    int block_size = RuntimeUtils<Backend::kDeviceType>::GetOptimalBlockSize();

    DispatchFunc<ConcatType<List<DataType::kFloat32>, ReducedFloatTypes>,
                 AllCudaBlockSizes>(
        {static_cast<int64_t>(input.dtype()), block_size},
        [&](auto list_tag) {
          using T = TypeMapType<Backend::kDeviceType, ListGet<0>(list_tag)>;
          constexpr int kBlockSize = ListGet<1>(list_tag);

          auto weight_data = weight.has_value()
                                 ? reinterpret_cast<const T*>(weight->data())
                                 : nullptr;
          FusedAddRmsNormKernel<kBlockSize, Backend::kDeviceType, float, T>
              <<<static_cast<uint32_t>(num_tokens_), kBlockSize, 0,
                 cuda_stream>>>(reinterpret_cast<T*>(input.data()),
                                input_strides_[input_strides_.size() - 2],
                                reinterpret_cast<T*>(residual.data()),
                                residual_strides_[residual_strides_.size() - 2],
                                weight_data, dim_, epsilon_);
        },
        "CudaFusedAddRmsNorm::operator()");
  }
};

}  // namespace infini::ops

#endif
