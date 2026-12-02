#ifndef INFINI_OPS_METAX_TANH_KERNEL_H_
#define INFINI_OPS_METAX_TANH_KERNEL_H_

#include "native/cuda/metax/caster.cuh"
#include "native/cuda/metax/runtime_.h"
#include "native/cuda/ops/tanh/kernel.h"

namespace infini::ops {

template <>
class Operator<Tanh, Device::Type::kMetax>
    : public CudaTanh<Runtime<Device::Type::kMetax>> {
 public:
  using CudaTanh<Runtime<Device::Type::kMetax>>::CudaTanh;
};

}  // namespace infini::ops

#endif
