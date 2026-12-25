#ifndef INFINI_OPS_NVIDIA_CAUSAL_WINDOW_SOFTMAX_KERNEL_H_
#define INFINI_OPS_NVIDIA_CAUSAL_WINDOW_SOFTMAX_KERNEL_H_

#include <utility>

#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/nvidia/runtime_.h"
#include "native/cuda/ops/causal_window_softmax/kernel.h"

namespace infini::ops {

template <>
class Operator<CausalWindowSoftmax, Device::Type::kNvidia>
    : public CudaCausalWindowSoftmax<Runtime<Device::Type::kNvidia>> {
 public:
  using CudaCausalWindowSoftmax<
      Runtime<Device::Type::kNvidia>>::CudaCausalWindowSoftmax;
  bool capture_safe() const override { return true; }
};

}  // namespace infini::ops

#endif
