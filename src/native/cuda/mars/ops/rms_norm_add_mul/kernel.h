#ifndef INFINI_OPS_MARS_RMS_NORM_ADD_MUL_KERNEL_H_
#define INFINI_OPS_MARS_RMS_NORM_ADD_MUL_KERNEL_H_

#include <utility>

#include "native/cuda/mars/caster.cuh"
#include "native/cuda/mars/runtime_.h"
#include "native/cuda/ops/rms_norm_add_mul/kernel.h"

namespace infini::ops {

template <>
class Operator<RmsNormAddMul, Device::Type::kMars>
    : public CudaRmsNormAddMul<Runtime<Device::Type::kMars>> {
 public:
  using CudaRmsNormAddMul<Runtime<Device::Type::kMars>>::CudaRmsNormAddMul;
};

}  // namespace infini::ops

#endif
