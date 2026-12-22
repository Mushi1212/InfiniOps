#ifndef INFINI_OPS_MARS_CLAMP_KERNEL_H_
#define INFINI_OPS_MARS_CLAMP_KERNEL_H_

#include "native/cuda/mars/caster.cuh"
#include "native/cuda/mars/runtime_.h"
#include "native/cuda/ops/clamp/kernel.h"

namespace infini::ops {

template <>
class Operator<Clamp, Device::Type::kMars>
    : public CudaClamp<Runtime<Device::Type::kMars>> {
 public:
  using CudaClamp<Runtime<Device::Type::kMars>>::CudaClamp;
};

}  // namespace infini::ops

#endif
