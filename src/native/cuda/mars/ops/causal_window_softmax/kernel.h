#ifndef INFINI_OPS_MARS_CAUSAL_WINDOW_SOFTMAX_KERNEL_H_
#define INFINI_OPS_MARS_CAUSAL_WINDOW_SOFTMAX_KERNEL_H_

#include <utility>

#include "native/cuda/mars/caster.cuh"
#include "native/cuda/mars/runtime_.h"
#include "native/cuda/ops/causal_window_softmax/kernel.h"

namespace infini::ops {

template <>
class Operator<CausalWindowSoftmax, Device::Type::kMars>
    : public CudaCausalWindowSoftmax<Runtime<Device::Type::kMars>> {
 public:
  using CudaCausalWindowSoftmax<
      Runtime<Device::Type::kMars>>::CudaCausalWindowSoftmax;
};

}  // namespace infini::ops

#endif
