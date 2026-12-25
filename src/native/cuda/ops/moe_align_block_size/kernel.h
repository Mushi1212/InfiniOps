#ifndef INFINI_OPS_CUDA_MOE_ALIGN_BLOCK_SIZE_KERNEL_H_
#define INFINI_OPS_CUDA_MOE_ALIGN_BLOCK_SIZE_KERNEL_H_

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <optional>

#include "base/moe_align_block_size.h"
#include "native/cuda/nvidia/ops/moe_align_block_size/kernel.cuh"
#include "native/cuda/ops/moe_align_block_size/kernel.cuh"

namespace infini::ops {

template <typename Backend, auto GetLastError>
class CudaMoeAlignBlockSize : public MoeAlignBlockSize {
 public:
  using MoeAlignBlockSize::MoeAlignBlockSize;

  bool capture_safe() const override { return true; }

 protected:
  void Run(const Tensor topk_ids, const std::optional<Tensor> maybe_expert_map,
           int64_t, int64_t, Tensor sorted_token_ids, Tensor experts_ids,
           Tensor num_tokens_post_pad) const override {
    const int device = topk_ids_metadata_.device().index();
    int previous_device = 0;
    [[maybe_unused]] auto status = Backend::GetDevice(&previous_device);
    assert(status == Backend::kSuccess &&
           "MoeAlignBlockSize failed to query the current device");
    if (previous_device != device) {
      status = Backend::SetDevice(device);
      assert(status == Backend::kSuccess &&
             "MoeAlignBlockSize failed to select the input device");
    }

    constexpr int32_t kThreads = 256;
    const auto shared_memory_size =
        static_cast<size_t>(num_experts_) * sizeof(int32_t);
    const bool parallel =
        !maybe_expert_map && numel_ >= 1024 && num_experts_ <= 256;
    moe_align_block_size_detail::MoeAlignBlockSizeKernel<<<
        1, kThreads, shared_memory_size,
        static_cast<typename Backend::Stream>(stream_)>>>(
        reinterpret_cast<const int32_t*>(topk_ids.data()),
        maybe_expert_map
            ? reinterpret_cast<const int32_t*>(maybe_expert_map->data())
            : nullptr,
        reinterpret_cast<int32_t*>(sorted_token_ids.data()),
        reinterpret_cast<int32_t*>(experts_ids.data()),
        reinterpret_cast<int32_t*>(num_tokens_post_pad.data()), numel_,
        static_cast<int32_t>(num_experts_), static_cast<int32_t>(block_size_),
        sorted_token_ids_size_, experts_ids_size_,
        maybe_expert_map ? static_cast<int32_t>(maybe_expert_map->numel()) : 0,
        parallel);
    if (parallel) {
      moe_align_block_size_detail::ScatterExpertPairsKernel<kThreads>
          <<<num_experts_, kThreads, 0,
             static_cast<typename Backend::Stream>(stream_)>>>(
              reinterpret_cast<const int32_t*>(topk_ids.data()),
              reinterpret_cast<int32_t*>(sorted_token_ids.data()),
              reinterpret_cast<const int32_t*>(experts_ids.data()),
              reinterpret_cast<const int32_t*>(num_tokens_post_pad.data()),
              static_cast<int>(numel_), static_cast<int>(block_size_));
    }

    status = GetLastError();
    assert(status == Backend::kSuccess &&
           "MoeAlignBlockSize kernel launch failed");

    if (previous_device != device) {
      status = Backend::SetDevice(previous_device);
      assert(status == Backend::kSuccess &&
             "MoeAlignBlockSize failed to restore the device");
    }
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_CUDA_MOE_ALIGN_BLOCK_SIZE_KERNEL_H_
