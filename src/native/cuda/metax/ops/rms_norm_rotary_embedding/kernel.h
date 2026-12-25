#ifndef INFINI_OPS_METAX_RMS_NORM_ROTARY_EMBEDDING_KERNEL_H_
#define INFINI_OPS_METAX_RMS_NORM_ROTARY_EMBEDDING_KERNEL_H_

#include <utility>

#include "native/cuda/metax/caster.cuh"
#include "native/cuda/metax/runtime_.h"
#include "native/cuda/ops/rms_norm_rotary_embedding/kernel.h"

namespace infini::ops {

template <>
class Operator<RmsNormRotaryEmbedding, Device::Type::kMetax>
    : public CudaRmsNormRotaryEmbedding<Runtime<Device::Type::kMetax>> {
 public:
  using CudaRmsNormRotaryEmbedding<
      Runtime<Device::Type::kMetax>>::CudaRmsNormRotaryEmbedding;
};

}  // namespace infini::ops

#endif
