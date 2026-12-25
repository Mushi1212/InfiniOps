#ifndef INFINI_OPS_CUDA_MOE_ALIGN_BLOCK_SIZE_KERNEL_CUH_
#define INFINI_OPS_CUDA_MOE_ALIGN_BLOCK_SIZE_KERNEL_CUH_

#include <cstdint>
#include <cub/block/block_scan.cuh>

namespace infini::ops::moe_align_block_size_detail {

// Each block owns one expert. The aligned layout is sorted, so the first
// block for this expert gives the destination without a host-side prefix.
template <int kThreads>
__global__ void ScatterExpertPairsKernel(const int32_t* ids, int32_t* sorted,
                                         const int32_t* experts,
                                         const int32_t* total, int pairs,
                                         int block_size) {
  const int expert = blockIdx.x;
  int lo = 0, hi = *total / block_size;
  const int blocks = hi;
  while (lo < hi) {
    const int mid = lo + (hi - lo) / 2;
    if (experts[mid] < expert)
      lo = mid + 1;
    else
      hi = mid;
  }
  if (lo == blocks || experts[lo] != expert) return;
  using Scan = cub::BlockScan<int, kThreads>;
  __shared__ typename Scan::TempStorage storage;
  int offset = lo * block_size;
  // Exclusive ranks keep the original order even for duplicate routes.
  for (int64_t base = 0; base < pairs; base += kThreads) {
    const int64_t pair = base + threadIdx.x;
    const int match = pair < pairs && ids[pair] == expert;
    int rank, count;
    Scan(storage).ExclusiveSum(match, rank, count);
    if (match) sorted[offset + rank] = static_cast<int32_t>(pair);
    offset += count;
    __syncthreads();
  }
}

}  // namespace infini::ops::moe_align_block_size_detail

#endif
