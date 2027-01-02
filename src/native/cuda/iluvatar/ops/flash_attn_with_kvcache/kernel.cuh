#ifndef INFINI_OPS_ILUVATAR_FLASH_ATTN_WITH_KVCACHE_KERNEL_CUH_
#define INFINI_OPS_ILUVATAR_FLASH_ATTN_WITH_KVCACHE_KERNEL_CUH_

#include <cmath>
#include <cstdint>

#include "native/cuda/iluvatar/caster.cuh"

namespace infini::ops::flash_attn_with_kvcache_iluvatar_detail {

// Eight cooperating lanes cover one 72-element SigLIP attention head.
constexpr int kDenseVisionHeadDim = 72;
constexpr int kDenseVisionLanesPerRow = 8;
constexpr int kDenseVisionDimsPerLane =
    kDenseVisionHeadDim / kDenseVisionLanesPerRow;
constexpr int kDenseVisionRowsPerBlock = 16;
constexpr int kDenseVisionBlockTokens = 64;

template <typename T>
__global__ void DenseVisionAttentionKernel(
    const T* __restrict__ q, const T* __restrict__ k, const T* __restrict__ v,
    T* __restrict__ out, int seq_len, int num_heads, int64_t stride_qb,
    int64_t stride_qs, int64_t stride_qh, int64_t stride_kb, int64_t stride_ks,
    int64_t stride_kh, int64_t stride_vb, int64_t stride_vs, int64_t stride_vh,
    int64_t stride_ob, int64_t stride_os, int64_t stride_oh, float scale) {
  const int tid = static_cast<int>(threadIdx.x);
  const int row_local = tid / kDenseVisionLanesPerRow;
  const int lane_group = tid % kDenseVisionLanesPerRow;
  const int qpos =
      static_cast<int>(blockIdx.y) * kDenseVisionRowsPerBlock + row_local;
  const int b = static_cast<int>(blockIdx.x) / num_heads;
  const int h = static_cast<int>(blockIdx.x) % num_heads;
  const bool active = qpos < seq_len;

  __shared__ T sh_k[kDenseVisionBlockTokens * kDenseVisionHeadDim];
  __shared__ T sh_v[kDenseVisionBlockTokens * kDenseVisionHeadDim];

  float qreg[kDenseVisionDimsPerLane];
#pragma unroll
  for (int i = 0; i < kDenseVisionDimsPerLane; ++i) {
    const int d = lane_group + i * kDenseVisionLanesPerRow;
    qreg[i] = 0.0f;
    if (active && d < kDenseVisionHeadDim) {
      qreg[i] = Caster<Device::Type::kIluvatar>::template Cast<float>(
          q[b * stride_qb + h * stride_qh + qpos * stride_qs + d]);
    }
  }

  float m = -INFINITY;
  float l = 0.0f;
  float acc[kDenseVisionDimsPerLane];
#pragma unroll
  for (int i = 0; i < kDenseVisionDimsPerLane; ++i) {
    acc[i] = 0.0f;
  }

  const int block_threads = kDenseVisionRowsPerBlock * kDenseVisionLanesPerRow;
  for (int kbase = 0; kbase < seq_len; kbase += kDenseVisionBlockTokens) {
    const int valid = min(kDenseVisionBlockTokens, seq_len - kbase);
    for (int e = tid; e < kDenseVisionBlockTokens * kDenseVisionHeadDim;
         e += block_threads) {
      const int r = e / kDenseVisionHeadDim;
      const int d = e % kDenseVisionHeadDim;
      if (r < valid) {
        const int kp = kbase + r;
        sh_k[e] = k[b * stride_kb + h * stride_kh + kp * stride_ks + d];
        sh_v[e] = v[b * stride_vb + h * stride_vh + kp * stride_vs + d];
      }
    }
    __syncthreads();

    for (int j = 0; j < valid; ++j) {
      float dot = 0.0f;
      const int base = j * kDenseVisionHeadDim;
#pragma unroll
      for (int i = 0; i < kDenseVisionDimsPerLane; ++i) {
        const int d = lane_group + i * kDenseVisionLanesPerRow;
        if (d < kDenseVisionHeadDim) {
          dot +=
              qreg[i] * Caster<Device::Type::kIluvatar>::template Cast<float>(
                            sh_k[base + d]);
        }
      }
      dot += __shfl_xor_sync(0xffffffffffffffffULL, dot, 4, 8);
      dot += __shfl_xor_sync(0xffffffffffffffffULL, dot, 2, 8);
      dot += __shfl_xor_sync(0xffffffffffffffffULL, dot, 1, 8);
      const float score = dot * scale;
      const float new_m = fmaxf(m, score);
      const float alpha = expf(m - new_m);
      const float p = expf(score - new_m);
      l = l * alpha + p;
      m = new_m;
#pragma unroll
      for (int i = 0; i < kDenseVisionDimsPerLane; ++i) {
        const int d = lane_group + i * kDenseVisionLanesPerRow;
        if (d < kDenseVisionHeadDim) {
          acc[i] = acc[i] * alpha +
                   p * Caster<Device::Type::kIluvatar>::template Cast<float>(
                           sh_v[base + d]);
        }
      }
    }
    __syncthreads();
  }

  if (active) {
    const float inv_l = l > 0.0f ? 1.0f / l : 0.0f;
#pragma unroll
    for (int i = 0; i < kDenseVisionDimsPerLane; ++i) {
      const int d = lane_group + i * kDenseVisionLanesPerRow;
      if (d < kDenseVisionHeadDim) {
        out[b * stride_ob + h * stride_oh + qpos * stride_os + d] =
            Caster<Device::Type::kIluvatar>::template Cast<T>(acc[i] * inv_l);
      }
    }
  }
}

}  // namespace infini::ops::flash_attn_with_kvcache_iluvatar_detail

#endif
