#ifndef INFINI_OPS_METAX_RMS_NORM_MUL_KERNEL_H_
#define INFINI_OPS_METAX_RMS_NORM_MUL_KERNEL_H_

#include <utility>

#include "native/cuda/metax/caster.cuh"
#include "native/cuda/metax/runtime_.h"
#include "native/cuda/ops/rms_norm_mul/kernel.h"

namespace infini::ops {

template <>
class Operator<RmsNormMul, Device::Type::kMetax>
    : public CudaRmsNormMul<Runtime<Device::Type::kMetax>> {
 public:
  using CudaRmsNormMul<Runtime<Device::Type::kMetax>>::CudaRmsNormMul;
};

}  // namespace infini::ops

#endif
