#ifndef INFINI_OPS_METAX_LOGIT_SOFTCAP_KERNEL_H_
#define INFINI_OPS_METAX_LOGIT_SOFTCAP_KERNEL_H_

#include <utility>

#include "native/cuda/metax/caster.cuh"
#include "native/cuda/metax/runtime_.h"
#include "native/cuda/ops/logit_softcap/kernel.h"

namespace infini::ops {

template <>
class Operator<LogitSoftcap, Device::Type::kMetax>
    : public CudaLogitSoftcap<Runtime<Device::Type::kMetax>> {
 public:
  using CudaLogitSoftcap<Runtime<Device::Type::kMetax>>::CudaLogitSoftcap;
};

}  // namespace infini::ops

#endif
