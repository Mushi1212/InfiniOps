#ifndef INFINI_OPS_NVIDIA_RMS_NORM_MUL_KERNEL_H_
#define INFINI_OPS_NVIDIA_RMS_NORM_MUL_KERNEL_H_

#include <utility>

#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/nvidia/runtime_.h"
#include "native/cuda/ops/rms_norm_mul/kernel.h"

namespace infini::ops {

template <>
class Operator<RmsNormMul, Device::Type::kNvidia>
    : public CudaRmsNormMul<Runtime<Device::Type::kNvidia>> {
 public:
  using CudaRmsNormMul<Runtime<Device::Type::kNvidia>>::CudaRmsNormMul;
  bool capture_safe() const override { return true; }
};

}  // namespace infini::ops

#endif
