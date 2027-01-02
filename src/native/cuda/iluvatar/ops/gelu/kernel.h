#ifndef INFINI_OPS_ILUVATAR_GELU_KERNEL_H_
#define INFINI_OPS_ILUVATAR_GELU_KERNEL_H_

#include <utility>

#include "native/cuda/iluvatar/caster.cuh"
#include "native/cuda/iluvatar/runtime_.h"
#include "native/cuda/ops/gelu/kernel.h"

#if defined(WITH_NINETOOTHED) && \
    __has_include("gelu/infini_ops_ninetoothed_gelu.h")
#include "ninetoothed/ops/gelu/gelu.h"
#endif

namespace infini::ops {

template <>
class Operator<Gelu, Device::Type::kIluvatar>
    : public CudaGelu<Runtime<Device::Type::kIluvatar>> {
 public:
  using CudaGelu<Runtime<Device::Type::kIluvatar>>::CudaGelu;
#if defined(WITH_NINETOOTHED) && \
    __has_include("gelu/infini_ops_ninetoothed_gelu.h")
  template <typename... Args>
  static bool supports(const Config& config, Args&&... args) {
    return config.implementation_index() != Config::kAutomaticImplementation ||
           !detail::ListContains(std::size_t{9},
                                 typename ActiveImplementations<
                                     Gelu, Device::Type::kIluvatar>::type{}) ||
           !detail::NineToothedGeluImpl::supports(std::forward<Args>(args)...);
  }
#endif
};

}  // namespace infini::ops

#endif
