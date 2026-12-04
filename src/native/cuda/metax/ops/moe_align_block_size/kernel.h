#ifndef INFINI_OPS_METAX_MOE_ALIGN_BLOCK_SIZE_KERNEL_H_
#define INFINI_OPS_METAX_MOE_ALIGN_BLOCK_SIZE_KERNEL_H_

#include <mcr/mc_runtime.h>

#include <cassert>
#include <cstdint>
#include <optional>

#include "base/moe_align_block_size.h"
#include "native/cuda/nvidia/ops/moe_align_block_size/kernel.cuh"

namespace infini::ops {

template <>
class Operator<MoeAlignBlockSize, Device::Type::kMetax, 0>
    : public MoeAlignBlockSize {
 public:
  Operator(const Tensor topk_ids, const std::optional<Tensor> expert_map,
           const int64_t num_experts, const int64_t block_size,
           Tensor sorted_token_ids, Tensor experts_ids,
           Tensor num_tokens_post_pad)
      : MoeAlignBlockSize{topk_ids,           expert_map,       num_experts,
                          block_size,         sorted_token_ids, experts_ids,
                          num_tokens_post_pad},
        device_index_{topk_ids.device().index()} {}

  using MoeAlignBlockSize::operator();

  bool capture_safe() const override { return true; }

 protected:
  void Run(const Tensor topk_ids, const std::optional<Tensor> maybe_expert_map,
           const int64_t num_experts, const int64_t block_size,
           Tensor sorted_token_ids, Tensor experts_ids,
           Tensor num_tokens_post_pad) const override {
    int previous_device = 0;
    bool restore = false;
    auto status = mcGetDevice(&previous_device);
    assert(status == mcSuccess &&
           "MoeAlignBlockSize failed to query the current MetaX device");
    if (previous_device != device_index_) {
      status = mcSetDevice(device_index_);
      assert(status == mcSuccess &&
             "MoeAlignBlockSize failed to select the input MetaX device");
      restore = true;
    }

    constexpr int32_t kThreads = 256;
    const auto shared_memory_size =
        static_cast<size_t>(num_experts_) * sizeof(int32_t);
    moe_align_block_size_detail::MoeAlignBlockSizeKernel<<<
        1, kThreads, shared_memory_size, static_cast<mcStream_t>(stream_)>>>(
        reinterpret_cast<const int32_t*>(topk_ids.data()),
        maybe_expert_map
            ? reinterpret_cast<const int32_t*>(maybe_expert_map->data())
            : nullptr,
        reinterpret_cast<int32_t*>(sorted_token_ids.data()),
        reinterpret_cast<int32_t*>(experts_ids.data()),
        reinterpret_cast<int32_t*>(num_tokens_post_pad.data()), numel_,
        static_cast<int32_t>(num_experts_), static_cast<int32_t>(block_size_),
        sorted_token_ids_size_, experts_ids_size_,
        maybe_expert_map ? static_cast<int32_t>(maybe_expert_map->numel()) : 0);

    status = mcGetLastError();
    assert(status == mcSuccess &&
           "MoeAlignBlockSize MetaX kernel launch failed");

    if (restore) {
      status = mcSetDevice(previous_device);
      assert(status == mcSuccess &&
             "MoeAlignBlockSize failed to restore the MetaX device");
    }
  }

 private:
  int device_index_{0};
};

}  // namespace infini::ops

#endif  // INFINI_OPS_METAX_MOE_ALIGN_BLOCK_SIZE_KERNEL_H_
