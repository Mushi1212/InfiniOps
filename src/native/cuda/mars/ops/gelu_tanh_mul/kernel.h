#ifndef INFINI_OPS_MARS_GELU_TANH_MUL_KERNEL_H_
#define INFINI_OPS_MARS_GELU_TANH_MUL_KERNEL_H_

#include <utility>

#include "native/cuda/mars/caster.cuh"
#include "native/cuda/mars/runtime_.h"
#include "native/cuda/ops/gelu_tanh_mul/kernel.h"

namespace infini::ops {

template <>
class Operator<GeluTanhMul, Device::Type::kMars>
    : public CudaGeluTanhMul<Runtime<Device::Type::kMars>> {
 public:
  using CudaGeluTanhMul<Runtime<Device::Type::kMars>>::CudaGeluTanhMul;
};

}  // namespace infini::ops

#endif
