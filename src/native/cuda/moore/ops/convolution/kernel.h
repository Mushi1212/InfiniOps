#ifndef INFINI_OPS_MOORE_CONVOLUTION_KERNEL_H_
#define INFINI_OPS_MOORE_CONVOLUTION_KERNEL_H_

#include <utility>

#include "native/cuda/moore/caster.cuh"
#include "native/cuda/moore/polyfills.cuh"
#include "native/cuda/moore/runtime_.h"
#include "native/cuda/ops/convolution/kernel.h"

namespace infini::ops {

template <>
class Operator<Convolution, Device::Type::kMoore>
    : public CudaConv<Runtime<Device::Type::kMoore>, Convolution> {
 public:
  using CudaConv<Runtime<Device::Type::kMoore>, Convolution>::CudaConv;

#ifdef WITH_NINETOOTHED
  template <
      typename NineToothed = Operator<Convolution, Device::Type::kMoore, 9>,
      typename... Args>
  static bool supports(const Config& config, const Args&... args) {
    if (config.requires_config_aware_provider()) return false;
    if constexpr (std::is_base_of_v<Convolution, NineToothed>) {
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
