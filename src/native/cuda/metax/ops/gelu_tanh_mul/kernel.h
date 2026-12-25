#ifndef INFINI_OPS_METAX_GELU_TANH_MUL_KERNEL_H_
#define INFINI_OPS_METAX_GELU_TANH_MUL_KERNEL_H_

#include <utility>

#include "native/cuda/metax/caster.cuh"
#include "native/cuda/metax/runtime_.h"
#include "native/cuda/ops/gelu_tanh_mul/kernel.h"

namespace infini::ops {

template <>
class Operator<GeluTanhMul, Device::Type::kMetax>
    : public CudaGeluTanhMul<Runtime<Device::Type::kMetax>> {
 public:
  using CudaGeluTanhMul<Runtime<Device::Type::kMetax>>::CudaGeluTanhMul;
};

}  // namespace infini::ops

#endif
