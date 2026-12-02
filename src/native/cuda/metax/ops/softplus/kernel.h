#ifndef INFINI_OPS_METAX_SOFTPLUS_KERNEL_H_
#define INFINI_OPS_METAX_SOFTPLUS_KERNEL_H_

#include "native/cuda/metax/caster.cuh"
#include "native/cuda/metax/runtime_.h"
#include "native/cuda/ops/softplus/kernel.h"

namespace infini::ops {

template <>
class Operator<Softplus, Device::Type::kMetax>
    : public CudaSoftplus<Runtime<Device::Type::kMetax>> {
 public:
  using CudaSoftplus<Runtime<Device::Type::kMetax>>::CudaSoftplus;
};

}  // namespace infini::ops

#endif
