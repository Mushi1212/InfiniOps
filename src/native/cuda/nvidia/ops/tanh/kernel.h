#ifndef INFINI_OPS_NVIDIA_TANH_KERNEL_H_
#define INFINI_OPS_NVIDIA_TANH_KERNEL_H_

#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/nvidia/runtime_.h"
#include "native/cuda/ops/tanh/kernel.h"

namespace infini::ops {

template <>
class Operator<Tanh, Device::Type::kNvidia>
    : public CudaTanh<Runtime<Device::Type::kNvidia>> {
 public:
  using CudaTanh<Runtime<Device::Type::kNvidia>>::CudaTanh;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NVIDIA_TANH_KERNEL_H_
