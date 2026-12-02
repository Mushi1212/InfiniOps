#ifndef INFINI_OPS_METAX_CAST_KERNEL_H_
#define INFINI_OPS_METAX_CAST_KERNEL_H_

#include "native/cuda/metax/caster.cuh"
#include "native/cuda/metax/runtime_.h"
#include "native/cuda/ops/cast/kernel.h"

namespace infini::ops {

template <>
class Operator<Cast, Device::Type::kMetax>
    : public CudaCast<Runtime<Device::Type::kMetax>> {
 public:
  using CudaCast<Runtime<Device::Type::kMetax>>::CudaCast;
};

}  // namespace infini::ops

#endif
