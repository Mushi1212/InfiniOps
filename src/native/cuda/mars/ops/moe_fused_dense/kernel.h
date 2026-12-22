#ifndef INFINI_OPS_MARS_MOE_FUSED_DENSE_KERNEL_H_
#define INFINI_OPS_MARS_MOE_FUSED_DENSE_KERNEL_H_

#include <utility>

#include "native/cuda/blas.h"
#include "native/cuda/mars/blas.h"
#include "native/cuda/mars/caster.cuh"
#include "native/cuda/mars/runtime_.h"
#include "native/cuda/ops/moe_fused_dense/kernel.h"

namespace infini::ops {

template <>
class Operator<MoeFusedDense, Device::Type::kMars>
    : public CudaMoeFusedDense<Blas<Device::Type::kMars>> {
 public:
  using CudaMoeFusedDense<Blas<Device::Type::kMars>>::CudaMoeFusedDense;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_MARS_MOE_FUSED_DENSE_KERNEL_H_
