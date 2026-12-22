#ifndef INFINI_OPS_MARS_SOFTPLUS_KERNEL_H_
#define INFINI_OPS_MARS_SOFTPLUS_KERNEL_H_

#include "native/cuda/mars/caster.cuh"
#include "native/cuda/mars/runtime_.h"
#include "native/cuda/ops/softplus/kernel.h"

namespace infini::ops {

template <>
class Operator<Softplus, Device::Type::kMars>
    : public CudaSoftplus<Runtime<Device::Type::kMars>> {
 public:
  using CudaSoftplus<Runtime<Device::Type::kMars>>::CudaSoftplus;
};

}  // namespace infini::ops

#endif
