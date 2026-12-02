#ifndef INFINI_OPS_METAX_PAD_KERNEL_H_
#define INFINI_OPS_METAX_PAD_KERNEL_H_

#include "native/cuda/metax/caster.cuh"
#include "native/cuda/metax/runtime_.h"
#include "native/cuda/ops/pad/kernel.h"

namespace infini::ops {

template <>
class Operator<Pad, Device::Type::kMetax>
    : public CudaPad<Runtime<Device::Type::kMetax>> {
 public:
  using CudaPad<Runtime<Device::Type::kMetax>>::CudaPad;
};

}  // namespace infini::ops

#endif
