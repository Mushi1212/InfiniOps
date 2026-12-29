#ifndef INFINI_OPS_NINETOOTHED_FLASH_ATTN_WITH_KVCACHE_MOORE_H_
#define INFINI_OPS_NINETOOTHED_FLASH_ATTN_WITH_KVCACHE_MOORE_H_

#ifdef WITH_MOORE
#include "ninetoothed/moore.h"
#include "ninetoothed/ops/flash_attn_with_kvcache/flash_attn_with_kvcache.h"

namespace infini::ops {

template <>
class Operator<FlashAttnWithKvcache, Device::Type::kMoore, 9>
    : public NineToothedFlashAttnWithKvcache<Device::Type::kMoore> {
 public:
  using NineToothedFlashAttnWithKvcache<
      Device::Type::kMoore>::NineToothedFlashAttnWithKvcache;
};

}  // namespace infini::ops
#endif

#endif  // INFINI_OPS_NINETOOTHED_FLASH_ATTN_WITH_KVCACHE_MOORE_H_
