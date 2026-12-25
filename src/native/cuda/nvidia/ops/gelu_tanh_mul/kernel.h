#ifndef INFINI_OPS_NVIDIA_GELU_TANH_MUL_KERNEL_H_
#define INFINI_OPS_NVIDIA_GELU_TANH_MUL_KERNEL_H_

#include <utility>

#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/nvidia/runtime_.h"
#include "native/cuda/ops/gelu_tanh_mul/kernel.h"

namespace infini::ops {

template <>
class Operator<GeluTanhMul, Device::Type::kNvidia>
    : public CudaGeluTanhMul<Runtime<Device::Type::kNvidia>> {
 public:
  using CudaGeluTanhMul<Runtime<Device::Type::kNvidia>>::CudaGeluTanhMul;
  bool capture_safe() const override { return true; }
};

}  // namespace infini::ops

#endif
