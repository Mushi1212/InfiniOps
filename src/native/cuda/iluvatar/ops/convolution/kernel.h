#ifndef INFINI_OPS_ILUVATAR_CONVOLUTION_KERNEL_H_
#define INFINI_OPS_ILUVATAR_CONVOLUTION_KERNEL_H_

#include <utility>

#include "native/cuda/iluvatar/caster.cuh"
#include "native/cuda/iluvatar/runtime_.h"
#include "native/cuda/ops/convolution/kernel.h"

#if defined(WITH_NINETOOTHED) && \
    __has_include("convolution/infini_ops_ninetoothed_convolution.h")
#include "ninetoothed/ops/convolution/convolution.h"
#endif

namespace infini::ops {

template <>
class Operator<Convolution, Device::Type::kIluvatar>
    : public CudaConv<Runtime<Device::Type::kIluvatar>, Convolution> {
 public:
  using CudaConv<Runtime<Device::Type::kIluvatar>, Convolution>::CudaConv;
#if defined(WITH_NINETOOTHED) && \
    __has_include("convolution/infini_ops_ninetoothed_convolution.h")
  template <typename... Args>
  static bool supports(const Config& config, Args&&... args) {
    return config.implementation_index() != Config::kAutomaticImplementation ||
           !detail::ListContains(
               std::size_t{9},
               typename ActiveImplementations<
                   Convolution, Device::Type::kIluvatar>::type{}) ||
           !detail::NineToothedConvolutionImpl::supports(
               std::forward<Args>(args)...);
  }
#endif
};

}  // namespace infini::ops

#endif
