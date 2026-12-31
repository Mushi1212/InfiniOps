#ifndef INFINI_OPS_MOORE_LAYER_NORM_KERNEL_H_
#define INFINI_OPS_MOORE_LAYER_NORM_KERNEL_H_

#include <utility>

// clang-format off
#include <musa_runtime.h>
// clang-format on

#include "native/cuda/moore/caster.cuh"
#include "native/cuda/moore/runtime_.h"
#include "native/cuda/ops/layer_norm/kernel.h"

namespace infini::ops {

template <>
class Operator<LayerNorm, Device::Type::kMoore>
    : public CudaLayerNorm<Runtime<Device::Type::kMoore>> {
 public:
  using CudaLayerNorm<Runtime<Device::Type::kMoore>>::CudaLayerNorm;
};

}  // namespace infini::ops

#endif
