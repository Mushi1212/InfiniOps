#ifndef INFINI_OPS_NVIDIA_RMS_NORM_ADD_MUL_KERNEL_H_
#define INFINI_OPS_NVIDIA_RMS_NORM_ADD_MUL_KERNEL_H_

#include <utility>

#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/nvidia/runtime_.h"
#include "native/cuda/ops/rms_norm_add_mul/kernel.h"

namespace infini::ops {

template <>
class Operator<RmsNormAddMul, Device::Type::kNvidia>
    : public CudaRmsNormAddMul<Runtime<Device::Type::kNvidia>> {
 public:
  using CudaRmsNormAddMul<Runtime<Device::Type::kNvidia>>::CudaRmsNormAddMul;
  bool capture_safe() const override { return true; }
};

}  // namespace infini::ops

#endif
