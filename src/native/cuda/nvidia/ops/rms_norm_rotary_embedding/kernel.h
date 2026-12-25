#ifndef INFINI_OPS_NVIDIA_RMS_NORM_ROTARY_EMBEDDING_KERNEL_H_
#define INFINI_OPS_NVIDIA_RMS_NORM_ROTARY_EMBEDDING_KERNEL_H_

#include <utility>

#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/nvidia/runtime_.h"
#include "native/cuda/ops/rms_norm_rotary_embedding/kernel.h"

namespace infini::ops {

template <>
class Operator<RmsNormRotaryEmbedding, Device::Type::kNvidia>
    : public CudaRmsNormRotaryEmbedding<Runtime<Device::Type::kNvidia>> {
 public:
  using CudaRmsNormRotaryEmbedding<
      Runtime<Device::Type::kNvidia>>::CudaRmsNormRotaryEmbedding;
  bool capture_safe() const override { return true; }
};

}  // namespace infini::ops

#endif
