#ifndef INFINI_OPS_MARS_RMS_NORM_MUL_KERNEL_H_
#define INFINI_OPS_MARS_RMS_NORM_MUL_KERNEL_H_

#include <utility>

#include "native/cuda/mars/caster.cuh"
#include "native/cuda/mars/runtime_.h"
#include "native/cuda/ops/rms_norm_mul/kernel.h"

namespace infini::ops {

template <>
class Operator<RmsNormMul, Device::Type::kMars>
    : public CudaRmsNormMul<Runtime<Device::Type::kMars>> {
 public:
  using CudaRmsNormMul<Runtime<Device::Type::kMars>>::CudaRmsNormMul;
};

}  // namespace infini::ops

#endif
