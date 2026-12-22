#ifndef INFINI_OPS_MARS_CAST_KERNEL_H_
#define INFINI_OPS_MARS_CAST_KERNEL_H_

#include "native/cuda/mars/caster.cuh"
#include "native/cuda/mars/runtime_.h"
#include "native/cuda/ops/cast/kernel.h"

namespace infini::ops {

template <>
class Operator<Cast, Device::Type::kMars>
    : public CudaCast<Runtime<Device::Type::kMars>> {
 public:
  using CudaCast<Runtime<Device::Type::kMars>>::CudaCast;
};

}  // namespace infini::ops

#endif
