#ifndef INFINI_OPS_MOORE_SOFTMAX_KERNEL_H_
#define INFINI_OPS_MOORE_SOFTMAX_KERNEL_H_

#include <utility>

#include "native/cuda/moore/caster.cuh"
#include "native/cuda/moore/polyfills.cuh"
#include "native/cuda/moore/runtime_.h"
#include "native/cuda/ops/softmax/kernel.h"

namespace infini::ops {

template <>
class Operator<Softmax, Device::Type::kMoore>
    : public CudaSoftmax<Runtime<Device::Type::kMoore>> {
 public:
  using CudaSoftmax<Runtime<Device::Type::kMoore>>::CudaSoftmax;

#ifdef WITH_NINETOOTHED
  template <typename NineToothed = Operator<Softmax, Device::Type::kMoore, 9>,
            typename... Args>
  static bool supports(const Config& config, const Args&... args) {
    if (config.requires_config_aware_provider()) return false;
    if constexpr (std::is_base_of_v<Softmax, NineToothed>) {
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
