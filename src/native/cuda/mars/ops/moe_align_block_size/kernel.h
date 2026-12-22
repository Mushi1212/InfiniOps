#ifndef INFINI_OPS_MARS_MOE_ALIGN_BLOCK_SIZE_KERNEL_H_
#define INFINI_OPS_MARS_MOE_ALIGN_BLOCK_SIZE_KERNEL_H_

#include <hcr/hc_runtime.h>

#include "native/cuda/mars/runtime_.h"
#include "native/cuda/ops/moe_align_block_size/kernel.h"

namespace infini::ops {

template <>
class Operator<MoeAlignBlockSize, Device::Type::kMars, 0>
    : public CudaMoeAlignBlockSize<Runtime<Device::Type::kMars>,
                                   hcGetLastError> {
 public:
  using CudaMoeAlignBlockSize<Runtime<Device::Type::kMars>,
                              hcGetLastError>::CudaMoeAlignBlockSize;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_MARS_MOE_ALIGN_BLOCK_SIZE_KERNEL_H_
