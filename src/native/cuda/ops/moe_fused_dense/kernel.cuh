#ifndef INFINI_OPS_CUDA_MOE_FUSED_DENSE_KERNEL_CUH_
#define INFINI_OPS_CUDA_MOE_FUSED_DENSE_KERNEL_CUH_

#include <cmath>
#include <cub/block/block_scan.cuh>

#include "native/cuda/kernel_commons.cuh"

namespace infini::ops {
namespace moe_fused_dense_detail {

// For small expert sets, produce counts and offsets in a single block.
// The padded length is device-resident, including for empty local shards.
template <int kThreads>
__global__ void ExpertOffsetsKernel(const int* experts, const int* total,
                                    int* counts, int* offsets, int num_experts,
                                    int block_size) {
  using Scan = cub::BlockScan<int, kThreads>;
  __shared__ typename Scan::TempStorage storage;
  __shared__ int rows[kThreads];
  const int tid = threadIdx.x;
  rows[tid] = 0;
  __syncthreads();
  const int blocks = *total / block_size;
  for (int i = tid; i < blocks; i += kThreads) {
    const int expert = experts[i];
    if (expert >= 0 && expert < num_experts)
      atomicAdd(rows + expert, block_size);
  }
  __syncthreads();
  int offset, sum;
  Scan(storage).ExclusiveSum(rows[tid], offset, sum);
  if (tid < num_experts) {
    counts[tid] = rows[tid];
    offsets[tid] = offset;
  }
  if (tid == 0) offsets[num_experts] = sum;
}

// Computes the inclusive prefix sum of `counts[0..num_experts-1]`,
// storing the exclusive prefix in `offsets[0..num_experts-1]` and the
// total in `offsets[num_experts]`. Only one thread (thread 0) is used.
template <Device::Type kDev>
__global__ void ExclusivePrefixCountsKernel(const int* counts, int* offsets,
                                            int num_experts) {
  if (threadIdx.x == 0) {
    offsets[0] = 0;
    int sum = 0;
    for (int i = 0; i < num_experts; ++i) {
      sum += counts[i];
      offsets[i + 1] = sum;
    }
  }
}

// For each aligned block of `block_size` tokens, atomically adds `block_size`
// to the count of the expert that owns the block. Rows whose expert id is
// out of range (padding rows) are skipped. `num_tokens_post_padded` stays on
// the device.
__global__ void CountAlignedExpertsKernel(const int* expert_ids,
                                          const int* num_tokens_post_padded,
                                          int* counts, int num_experts,
                                          int block_size) {
  int block = blockIdx.x * blockDim.x + threadIdx.x;
  int num_blocks = (*num_tokens_post_padded + block_size - 1) / block_size;
  if (block >= num_blocks) {
    return;
  }
  int expert = expert_ids[block];
  if (expert >= 0 && expert < num_experts) {
    atomicAdd(counts + expert, block_size);
  }
}

// Split each expert group into equal-sized blocks so both projections can
// use pointer-batched GEMM even when the number of routes varies by expert.
struct Projection {
  const void** weights;
  const void** inputs;
  void** outputs;
};

__global__ void PrepareProjectionKernel(Projection batch, const int* experts,
                                        const uint8_t* weights,
                                        const uint8_t* inputs, uint8_t* outputs,
                                        int blocks, int rows, int n, int k,
                                        int num_experts, int element_size) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= blocks) return;
  const int e = experts[i];
  const size_t expert = e >= 0 && e < num_experts ? e : 0;
  const size_t offset = static_cast<size_t>(i) * rows * element_size;
  batch.weights[i] = weights + expert * n * k * element_size;
  batch.inputs[i] = inputs + offset * k;
  batch.outputs[i] = outputs + offset * n;
}

// All routes of one token share the same input. Build one BLAS tile and
// route duplicate selections to its expert's first output row. The sorted
// list, not the original IDs, determines which pairs survived expert mapping.
template <typename T>
__global__ void PrepareDecodeKernel(Projection batch, const T* hidden,
                                    const T* weights, T* packed, T* gate_up,
                                    const int* sorted, const int* experts,
                                    const int* total, int* permutation,
                                    int* active, int topk, int rows, int h,
                                    int n, int num_experts) {
  const int i = threadIdx.x;
  const int row = blockIdx.x;
  for (int col = i; col < h; col += blockDim.x)
    packed[row * h + col] = hidden[col];
  if (row != 0) return;

  const int blocks = *total >= 0 && *total <= rows * topk ? *total / rows : 0;
  if (i == 0) active[topk] = blocks * rows;
  if (i < topk) permutation[i] = -1;
  __syncthreads();
  if (i < blocks) {
    const int e = experts[i] >= 0 && experts[i] < num_experts ? experts[i] : 0;
    active[i] = e;
    batch.weights[i] = weights + static_cast<size_t>(e) * n * h;
    batch.inputs[i] = packed;
    batch.outputs[i] = gate_up + static_cast<size_t>(i) * rows * n;
  }
  for (int pos = i; pos < blocks * rows; pos += blockDim.x) {
    const int pair = sorted[pos];
    if (pair >= 0 && pair < topk && experts[pos / rows] >= 0 &&
        experts[pos / rows] < num_experts)
      permutation[pair] = (pos / rows) * rows;
  }
}

// Gathers hidden states into a packed, expert-bucketed buffer. Each output
// row `row` maps to `pair = sorted_token_ids[row]`, and its hidden state is
// copied from the source token `pair / topk`. Rows pointing past the valid
// pair range (padding) are zero-filled.
template <Device::Type kDev, typename T>
__global__ void PackHiddenAlignedKernel(const T* hidden,
                                        const int* sorted_token_ids,
                                        int* output_permutation,
                                        T* packed_hidden, int pairs, int topk,
                                        int hidden_size,
                                        int max_num_tokens_padded) {
  int row = blockIdx.x;
  int tid = threadIdx.x;
  if (row >= max_num_tokens_padded) {
    return;
  }
  int pair = sorted_token_ids[row];
  if (pair >= 0 && pair < pairs) {
    if (tid == 0) {
      output_permutation[pair] = row;
    }
    int token = pair / topk;
    for (int h = tid; h < hidden_size; h += blockDim.x) {
      packed_hidden[static_cast<size_t>(row) * hidden_size + h] =
          hidden[static_cast<size_t>(token) * hidden_size + h];
    }
  } else {
    for (int h = tid; h < hidden_size; h += blockDim.x) {
      packed_hidden[static_cast<size_t>(row) * hidden_size + h] =
          Caster<kDev>::template Cast<T>(0.0f);
    }
  }
}

// Initialize each aligned block for GEMM with beta=1.
template <typename T>
__global__ void FillBiasKernel(T* output, const T* bias, const int* experts,
                               int rows, int cols, int num_experts) {
  int expert = experts[blockIdx.x];
  if (expert < 0 || expert >= num_experts) return;
  for (size_t i = threadIdx.x; i < static_cast<size_t>(rows) * cols;
       i += blockDim.x)
    output[static_cast<size_t>(blockIdx.x) * rows * cols + i] =
        bias[static_cast<size_t>(expert) * cols + i % cols];
}

// SwiGLU activation: out = up * silu(gate), where silu(x) = x / (1 + exp(-x)).
// GeGLU (gelu_pytorch_tanh) activation: out = up * gelu_tanh(gate),
// aligned with vLLM fused_experts(activation="gelu_pytorch_tanh" / "geglu").
template <Device::Type kDev, typename T>
__global__ void GegluTanhKernel(const T* gate_up, T* activated, int rows,
                                int intermediate_size) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= rows * intermediate_size) return;
  int row = idx / intermediate_size;
  int col = idx % intermediate_size;
  const T* base = gate_up + static_cast<size_t>(row) * intermediate_size * 2;
  float gate = Caster<kDev>::template Cast<float>(base[col]);
  float up = Caster<kDev>::template Cast<float>(base[intermediate_size + col]);
  constexpr float kSqrt2OverPi = 0.7978845608028654f;
  constexpr float kCoeff = 0.044715f;
  float inner = kSqrt2OverPi * (gate + kCoeff * gate * gate * gate);
  float gelu = 0.5f * gate * (1.0f + tanhf(inner));
  activated[idx] = Caster<kDev>::template Cast<T>(up * gelu);
}

template <Device::Type kDev, typename T>
__global__ void SwigluKernel(const T* gate_up, T* activated, int rows,
                             int intermediate_size) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = rows * intermediate_size;
  if (idx >= total) {
    return;
  }
  int row = idx / intermediate_size;
  int col = idx - row * intermediate_size;
  const T* base = gate_up + static_cast<size_t>(row) * intermediate_size * 2;
  float gate = Caster<kDev>::template Cast<float>(base[col]);
  float up = Caster<kDev>::template Cast<float>(base[intermediate_size + col]);
  float silu = gate / (1.0f + expf(-gate));
  activated[idx] = Caster<kDev>::template Cast<T>(up * silu);
}

// Scatters the weighted expert outputs back to the original token rows. For
// each token `token`, sums over its `topk` pairs, gathering rows through
// `output_permutation` and weighting by `topk_weights`.
template <Device::Type kDev, typename T>
__global__ void ApplyShuffleMulSumKernel(
    const T* __restrict__ expert_out, T* __restrict__ out,
    const int* __restrict__ output_permutation,
    const float* __restrict__ topk_weights, int num_tokens, int topk,
    int hidden_size) {
  int token = blockIdx.x;
  if (token >= num_tokens) {
    return;
  }

  for (int h = threadIdx.x; h < hidden_size; h += blockDim.x) {
    float sum = 0.0f;
    for (int k = 0; k < topk; ++k) {
      int pair = token * topk + k;
      int src_row = output_permutation[pair];
      if (src_row >= 0) {
        sum += Caster<kDev>::template Cast<float>(
                   expert_out[static_cast<size_t>(src_row) * hidden_size + h]) *
               topk_weights[pair];
      }
    }
    out[static_cast<size_t>(token) * hidden_size + h] =
        Caster<kDev>::template Cast<T>(sum);
  }
}

}  // namespace moe_fused_dense_detail
}  // namespace infini::ops

#endif  // INFINI_OPS_CUDA_MOE_FUSED_DENSE_KERNEL_CUH_
