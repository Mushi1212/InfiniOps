#ifndef INFINI_OPS_NINETOOTHED_FLASH_ATTN_VARLEN_FUNC_MOORE_H_
#define INFINI_OPS_NINETOOTHED_FLASH_ATTN_VARLEN_FUNC_MOORE_H_

#ifdef WITH_MOORE
#include "ninetoothed/moore.h"
#include "ninetoothed/ops/flash_attn_varlen_func/flash_attn_varlen_func.h"

namespace infini::ops {

template <>
class Operator<FlashAttnVarlenFunc, Device::Type::kMoore, 9>
    : public NineToothedFlashAttnVarlenFunc<Device::Type::kMoore> {
 public:
  using NineToothedFlashAttnVarlenFunc<
      Device::Type::kMoore>::NineToothedFlashAttnVarlenFunc;
};

}  // namespace infini::ops
#endif

#endif  // INFINI_OPS_NINETOOTHED_FLASH_ATTN_VARLEN_FUNC_MOORE_H_
