#ifndef INFINI_OPS_MOORE_GELU_KERNEL_H_
#define INFINI_OPS_MOORE_GELU_KERNEL_H_

#include <utility>

#include "native/cuda/moore/caster.cuh"
#include "native/cuda/moore/polyfills.cuh"
#include "native/cuda/moore/runtime_.h"
#include "native/cuda/ops/gelu/kernel.h"

namespace infini::ops {

template <>
class Operator<Gelu, Device::Type::kMoore>
    : public CudaGelu<Runtime<Device::Type::kMoore>> {
 public:
  using CudaGelu<Runtime<Device::Type::kMoore>>::CudaGelu;

#ifdef WITH_NINETOOTHED
  template <typename NineToothed = Operator<Gelu, Device::Type::kMoore, 9>,
            typename... Args>
  static bool supports(const Config& config, const Args&... args) {
    if (config.requires_config_aware_provider()) return false;
    if constexpr (std::is_base_of_v<Gelu, NineToothed>) {
      if (config.implementation_index() == Config::kAutomaticImplementation &&
          NineToothed::supports(args...)) {
        return false;
      }
    }
    return true;
  }
#endif
};

}  // namespace infini::ops

#endif
