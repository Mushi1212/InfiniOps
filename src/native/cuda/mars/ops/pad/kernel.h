#ifndef INFINI_OPS_MARS_PAD_KERNEL_H_
#define INFINI_OPS_MARS_PAD_KERNEL_H_

#include "native/cuda/mars/caster.cuh"
#include "native/cuda/mars/runtime_.h"
#include "native/cuda/ops/pad/kernel.h"

namespace infini::ops {

template <>
class Operator<Pad, Device::Type::kMars>
    : public CudaPad<Runtime<Device::Type::kMars>> {
 public:
  using CudaPad<Runtime<Device::Type::kMars>>::CudaPad;
};

}  // namespace infini::ops

#endif
