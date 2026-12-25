#ifndef INFINI_OPS_MARS_LOGIT_SOFTCAP_KERNEL_H_
#define INFINI_OPS_MARS_LOGIT_SOFTCAP_KERNEL_H_

#include <utility>

#include "native/cuda/mars/caster.cuh"
#include "native/cuda/mars/runtime_.h"
#include "native/cuda/ops/logit_softcap/kernel.h"

namespace infini::ops {

template <>
class Operator<LogitSoftcap, Device::Type::kMars>
    : public CudaLogitSoftcap<Runtime<Device::Type::kMars>> {
 public:
  using CudaLogitSoftcap<Runtime<Device::Type::kMars>>::CudaLogitSoftcap;
};

}  // namespace infini::ops

#endif
