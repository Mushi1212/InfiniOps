#ifndef INFINI_OPS_NVIDIA_LOGIT_SOFTCAP_KERNEL_H_
#define INFINI_OPS_NVIDIA_LOGIT_SOFTCAP_KERNEL_H_

#include <utility>

#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/nvidia/runtime_.h"
#include "native/cuda/ops/logit_softcap/kernel.h"

namespace infini::ops {

template <>
class Operator<LogitSoftcap, Device::Type::kNvidia>
    : public CudaLogitSoftcap<Runtime<Device::Type::kNvidia>> {
 public:
  using CudaLogitSoftcap<Runtime<Device::Type::kNvidia>>::CudaLogitSoftcap;
  bool capture_safe() const override { return true; }
};

}  // namespace infini::ops

#endif
