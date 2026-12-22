#ifndef INFINI_OPS_MARS_CAT_KERNEL_H_
#define INFINI_OPS_MARS_CAT_KERNEL_H_

#include "native/cuda/mars/caster.cuh"
#include "native/cuda/mars/runtime_.h"
#include "native/cuda/ops/cat/kernel.h"

namespace infini::ops {

template <>
class Operator<Cat, Device::Type::kMars>
    : public CudaCat<Runtime<Device::Type::kMars>> {
 public:
  using CudaCat<Runtime<Device::Type::kMars>>::CudaCat;
};

}  // namespace infini::ops

#endif
