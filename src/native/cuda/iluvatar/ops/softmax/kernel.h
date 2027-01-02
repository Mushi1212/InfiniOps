#ifndef INFINI_OPS_ILUVATAR_SOFTMAX_KERNEL_H_
#define INFINI_OPS_ILUVATAR_SOFTMAX_KERNEL_H_

#include <utility>

#include "native/cuda/iluvatar/caster.cuh"
#include "native/cuda/iluvatar/runtime_.h"
#include "native/cuda/ops/softmax/kernel.h"

#if defined(WITH_NINETOOTHED) && \
    __has_include("softmax/infini_ops_ninetoothed_softmax.h")
#include "ninetoothed/ops/softmax/softmax.h"
#endif

namespace infini::ops {

template <>
class Operator<Softmax, Device::Type::kIluvatar>
    : public CudaSoftmax<Runtime<Device::Type::kIluvatar>> {
 public:
  using CudaSoftmax<Runtime<Device::Type::kIluvatar>>::CudaSoftmax;
#if defined(WITH_NINETOOTHED) && \
    __has_include("softmax/infini_ops_ninetoothed_softmax.h")
  template <typename... Args>
  static bool supports(const Config& config, Args&&... args) {
    return config.implementation_index() != Config::kAutomaticImplementation ||
           !detail::ListContains(
               std::size_t{9}, typename ActiveImplementations<
                                   Softmax, Device::Type::kIluvatar>::type{}) ||
           !detail::NineToothedSoftmaxImpl::supports(
               std::forward<Args>(args)...);
  }
#endif
};

}  // namespace infini::ops

#endif
