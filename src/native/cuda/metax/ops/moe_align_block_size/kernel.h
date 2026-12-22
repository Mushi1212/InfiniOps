#ifndef INFINI_OPS_METAX_MOE_ALIGN_BLOCK_SIZE_KERNEL_H_
#define INFINI_OPS_METAX_MOE_ALIGN_BLOCK_SIZE_KERNEL_H_

#include <mcr/mc_runtime.h>

#include "native/cuda/metax/runtime_.h"
#include "native/cuda/ops/moe_align_block_size/kernel.h"

namespace infini::ops {

template <>
class Operator<MoeAlignBlockSize, Device::Type::kMetax, 0>
    : public CudaMoeAlignBlockSize<Runtime<Device::Type::kMetax>,
                                   mcGetLastError> {
 public:
  using CudaMoeAlignBlockSize<Runtime<Device::Type::kMetax>,
                              mcGetLastError>::CudaMoeAlignBlockSize;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_METAX_MOE_ALIGN_BLOCK_SIZE_KERNEL_H_
