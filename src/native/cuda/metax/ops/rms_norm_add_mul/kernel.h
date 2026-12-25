#ifndef INFINI_OPS_METAX_RMS_NORM_ADD_MUL_KERNEL_H_
#define INFINI_OPS_METAX_RMS_NORM_ADD_MUL_KERNEL_H_

#include <utility>

#include "native/cuda/metax/caster.cuh"
#include "native/cuda/metax/runtime_.h"
#include "native/cuda/ops/rms_norm_add_mul/kernel.h"

namespace infini::ops {

template <>
class Operator<RmsNormAddMul, Device::Type::kMetax>
    : public CudaRmsNormAddMul<Runtime<Device::Type::kMetax>> {
 public:
  using CudaRmsNormAddMul<Runtime<Device::Type::kMetax>>::CudaRmsNormAddMul;
};

}  // namespace infini::ops

#endif
