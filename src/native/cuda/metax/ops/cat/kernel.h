#ifndef INFINI_OPS_METAX_CAT_KERNEL_H_
#define INFINI_OPS_METAX_CAT_KERNEL_H_

#include "native/cuda/metax/caster.cuh"
#include "native/cuda/metax/runtime_.h"
#include "native/cuda/ops/cat/kernel.h"

namespace infini::ops {

template <>
class Operator<Cat, Device::Type::kMetax>
    : public CudaCat<Runtime<Device::Type::kMetax>> {
 public:
  using CudaCat<Runtime<Device::Type::kMetax>>::CudaCat;
};

}  // namespace infini::ops

#endif
