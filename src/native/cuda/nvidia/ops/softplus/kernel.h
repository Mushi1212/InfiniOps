#ifndef INFINI_OPS_NVIDIA_SOFTPLUS_KERNEL_H_
#define INFINI_OPS_NVIDIA_SOFTPLUS_KERNEL_H_

#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/nvidia/runtime_.h"
#include "native/cuda/ops/softplus/kernel.h"

namespace infini::ops {

template <>
class Operator<Softplus, Device::Type::kNvidia>
    : public CudaSoftplus<Runtime<Device::Type::kNvidia>> {
 public:
  using CudaSoftplus<Runtime<Device::Type::kNvidia>>::CudaSoftplus;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NVIDIA_SOFTPLUS_KERNEL_H_
