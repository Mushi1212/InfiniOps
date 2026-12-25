#ifndef INFINI_OPS_CUDA_MOE_FUSED_DENSE_KERNEL_H_
#define INFINI_OPS_CUDA_MOE_FUSED_DENSE_KERNEL_H_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include "base/moe_fused_dense.h"
#include "data_type.h"
#include "dispatcher.h"
#include "native/cuda/device_buffer.h"
#include "native/cuda/ops/moe_fused_dense/kernel.cuh"
#include "native/cuda/runtime_utils.h"

namespace infini::ops {

// Grouped expert projections for CUDA-like backends with pointer-batched BLAS.
template <typename Backend>
class CudaMoeFusedDense : public MoeFusedDense {
 public:
  CudaMoeFusedDense(Tensor output, const Tensor hidden_states, const Tensor w13,
                    const Tensor w2, const Tensor topk_weights,
                    const Tensor topk_ids, const Tensor sorted_token_ids,
                    const Tensor expert_ids,
                    const Tensor num_tokens_post_padded, size_t block_size,
                    const std::optional<Tensor> bias1 = std::nullopt,
                    const std::optional<Tensor> bias2 = std::nullopt,
                    const std::string activation = "silu")
      : MoeFusedDense{output,
                      hidden_states,
                      w13,
                      w2,
                      topk_weights,
                      topk_ids,
                      sorted_token_ids,
                      expert_ids,
                      num_tokens_post_padded,
                      block_size,
                      bias1,
                      bias2,
                      activation} {
    moe_detail::Require(
        hidden_states.IsContiguous() && w13.IsContiguous() &&
        w2.IsContiguous() && topk_weights.IsContiguous() &&
        topk_ids.IsContiguous() && sorted_token_ids.IsContiguous() &&
        expert_ids.IsContiguous() && num_tokens_post_padded.IsContiguous() &&
        output.IsContiguous());
    moe_detail::Require(hidden_states.dtype() == DataType::kFloat16 ||
                        hidden_states.dtype() == DataType::kBFloat16);
    if (bias1) {
      moe_detail::Require(bias1->IsContiguous());
    }
    if (bias2) {
      moe_detail::Require(bias2->IsContiguous());
    }
  }

  ~CudaMoeFusedDense() override = default;

  std::size_t workspace_size_in_bytes() const override {
    const auto& metadata_ = MoeFusedDense::metadata_;
    const auto dtype = metadata_[1].dtype();
    const std::size_t dtype_size = kDataTypeToSize.at(dtype);
    const std::size_t num_tokens = metadata_[1].size(0);
    const std::size_t hidden_size = metadata_[1].size(1);
    const std::size_t intermediate_size = metadata_[3].size(2);
    const std::size_t topk = metadata_[5].size(1);
    const std::size_t max_num_tokens_padded = metadata_[6].numel();
    const std::size_t pairs = num_tokens * topk;
    std::size_t bytes = 0;
    bytes += 2 * AlignUp((metadata_[2].size(0) + 1) * sizeof(int));
    bytes += 3 * AlignUp((max_num_tokens_padded / block_size_) * sizeof(void*));

    bytes += AlignUp(pairs * sizeof(int));
    bytes += AlignUp(max_num_tokens_padded * hidden_size * dtype_size);
    bytes +=
        AlignUp(max_num_tokens_padded * intermediate_size * 2 * dtype_size);
    bytes += AlignUp(max_num_tokens_padded * intermediate_size * dtype_size);
    bytes += AlignUp(max_num_tokens_padded * hidden_size * dtype_size);
    return bytes;
  }

  bool capture_safe() const override { return false; }

  void operator()(Tensor output, const Tensor hidden_states, const Tensor w13,
                  const Tensor w2, const Tensor weights, const Tensor ids,
                  const Tensor sorted_token_ids, const Tensor expert_ids,
                  const Tensor num_tokens_post_padded, size_t block_size,
                  const std::optional<Tensor> bias1,
                  const std::optional<Tensor> bias2,
                  const std::string activation) const override {
    Invocation(output, hidden_states, w13, w2, weights, ids, sorted_token_ids,
               expert_ids, num_tokens_post_padded, block_size, bias1, bias2,
               activation);

    const int num_tokens = static_cast<int>(hidden_states.size(0));
    const int hidden_size = static_cast<int>(hidden_states.size(1));
    const int num_experts = static_cast<int>(w13.size(0));
    const int intermediate_size = static_cast<int>(w2.size(2));
    const int topk = static_cast<int>(ids.size(1));
    const int num_tokens_padded = static_cast<int>(sorted_token_ids.numel());

    const int pairs = num_tokens * topk;
    const int block_size_i = static_cast<int>(block_size);
    const std::size_t dtype_size = kDataTypeToSize.at(hidden_states.dtype());

    auto stream = static_cast<typename Backend::Stream>(stream_);

    void* workspace_ptr = workspace_;
    if (workspace_ptr == nullptr ||
        workspace_size_in_bytes_ < workspace_size_in_bytes()) {
      // The dispatch Call path passes an explicit workspace when the caller
      // provides one (C API / engine). Callers without workspace acquisition
      // (python bindings) fall back to a buffer owned by this instance;
      // CudaDeviceBuffer::Allocate is idempotent for equal or smaller
      // sizes, and `Operator::operator()` resets `workspace_` from the
      // handle on every call, so the allocation is reused across them.
      auto* self = const_cast<CudaMoeFusedDense*>(this);
      workspace_ptr = self->fallback_.Allocate(workspace_size_in_bytes());
      self->workspace_ = workspace_ptr;
      self->workspace_size_in_bytes_ = workspace_size_in_bytes();
    }

    std::uint8_t* ptr = reinterpret_cast<std::uint8_t*>(workspace_ptr);
    const int capacity = num_tokens_padded / block_size_i;

    moe_fused_dense_detail::Projection batch{
        Advance<const void*>(ptr, capacity),
        Advance<const void*>(ptr, capacity), Advance<void*>(ptr, capacity)};
    int* counts = Advance<int>(ptr, num_experts + 1);
    int* offsets = Advance<int>(ptr, num_experts + 1);
    int* output_permutation = Advance<int>(ptr, pairs);
    void* packed_hidden =
        AdvanceBytes(ptr, static_cast<std::size_t>(num_tokens_padded) *
                              hidden_size * dtype_size);
    void* gate_up =
        AdvanceBytes(ptr, static_cast<std::size_t>(num_tokens_padded) *
                              intermediate_size * 2 * dtype_size);
    void* activated =
        AdvanceBytes(ptr, static_cast<std::size_t>(num_tokens_padded) *
                              intermediate_size * dtype_size);
    void* expert_out =
        AdvanceBytes(ptr, static_cast<std::size_t>(num_tokens_padded) *
                              hidden_size * dtype_size);

    const bool use_geglu =
        (activation == "gelu_pytorch_tanh" || activation == "geglu");
    auto& blas_handle = GetHandle();
    Backend::BlasSetStream(blas_handle, stream);

    const auto* experts = reinterpret_cast<const int*>(expert_ids.data());
    // One aligned block per active expert, including repeated selections.
    const bool decode = num_tokens == 1 && topk <= num_experts &&
                        topk <= block_size_i && block_size_i <= 32 &&
                        hidden_size >= 2 * intermediate_size;
    if (decode) {
      DispatchFunc<List<DataType::kFloat16, DataType::kBFloat16>>(
          {static_cast<int64_t>(hidden_states.dtype())},
          [&](auto type_tag) {
            using T = TypeMapType<Backend::kDeviceType, ListGet<0>(type_tag)>;
            moe_fused_dense_detail::PrepareDecodeKernel<T>
                <<<block_size_i, 256, 0, stream>>>(
                    batch, reinterpret_cast<const T*>(hidden_states.data()),
                    reinterpret_cast<const T*>(w13.data()),
                    static_cast<T*>(packed_hidden), static_cast<T*>(gate_up),
                    reinterpret_cast<const int*>(sorted_token_ids.data()),
                    experts,
                    reinterpret_cast<const int*>(num_tokens_post_padded.data()),
                    output_permutation, offsets, topk, block_size_i,
                    hidden_size, 2 * intermediate_size, num_experts);
          },
          "CudaMoeFusedDense::PrepareDecode");
    } else {
      Backend::Memset(output_permutation, 0xFF, pairs * sizeof(int));

      Backend::Memset(expert_out, 0,
                      static_cast<std::size_t>(num_tokens_padded) *
                          hidden_size * dtype_size);

      constexpr int kThreads = 256;
      if (num_experts <= kThreads) {
        moe_fused_dense_detail::ExpertOffsetsKernel<kThreads>
            <<<1, kThreads, 0, stream>>>(
                reinterpret_cast<const int*>(expert_ids.data()),
                reinterpret_cast<const int*>(num_tokens_post_padded.data()),
                counts, offsets, num_experts, block_size_i);
      } else {
        Backend::Memset(counts, 0, (num_experts + 1) * sizeof(int));
        const int max_blocks = (num_tokens_padded - 1) / block_size_i + 1;
        moe_fused_dense_detail::CountAlignedExpertsKernel<<<
            (max_blocks + 255) / 256, 256, 0, stream>>>(
            reinterpret_cast<const int*>(expert_ids.data()),
            reinterpret_cast<const int*>(num_tokens_post_padded.data()), counts,
            num_experts, block_size_i);
        moe_fused_dense_detail::ExclusivePrefixCountsKernel<
            Backend::kDeviceType>
            <<<1, 1, 0, stream>>>(counts, offsets, num_experts);
      }

      DispatchFunc<List<DataType::kFloat16, DataType::kBFloat16>>(
          {static_cast<int64_t>(hidden_states.dtype())},
          [&](auto type_tag) {
            using T = TypeMapType<Backend::kDeviceType, ListGet<0>(type_tag)>;
            moe_fused_dense_detail::PackHiddenAlignedKernel<
                Backend::kDeviceType, T><<<num_tokens_padded, 256, 0, stream>>>(
                reinterpret_cast<const T*>(hidden_states.data()),
                reinterpret_cast<const int*>(sorted_token_ids.data()),
                output_permutation, reinterpret_cast<T*>(packed_hidden), pairs,
                topk, hidden_size, num_tokens_padded);
          },
          "CudaMoeFusedDense::PackHiddenAligned");
    }
    // Decode only needs the active expert IDs and padded length.
    std::vector<int> host_metadata((decode ? topk : num_experts) + 1);
    Backend::Memcpy(host_metadata.data(), offsets,
                    host_metadata.size() * sizeof(int),
                    Backend::kMemcpyDeviceToHost);
    Backend::DeviceSynchronize();

    const int active_rows = host_metadata.back();
    const int blocks = active_rows / block_size_i;
    const auto dtype = hidden_states.dtype() == DataType::kFloat16
                           ? Backend::R_16F
                           : Backend::R_16BF;
    auto project = [&](const Tensor& weight, const void* input, void* out,
                       int n, int k, const std::optional<Tensor>& bias) {
      if (!blocks) return;
      if (bias) {
        DispatchFunc<List<DataType::kFloat16, DataType::kBFloat16>>(
            {static_cast<int64_t>(hidden_states.dtype())},
            [&](auto type_tag) {
              using T = TypeMapType<Backend::kDeviceType, ListGet<0>(type_tag)>;
              moe_fused_dense_detail::FillBiasKernel<T>
                  <<<blocks, 256, 0, stream>>>(
                      static_cast<T*>(out),
                      reinterpret_cast<const T*>(bias->data()), experts,
                      block_size_i, n, num_experts);
            },
            "CudaMoeFusedDense::FillBias");
      }
      const float alpha = 1.0f, beta = bias ? 1.0f : 0.0f;
      // Keep long expert runs intact. Splitting them into small GEMMs
      // would repeatedly load the same weights during prefill.
      if (pairs > num_experts || blocks < 2 || k < n) {
        for (int i = 0; i < (decode ? blocks : num_experts); ++i) {
          const int e = decode ? host_metadata[i] : i;
          const int m =
              decode ? block_size_i : host_metadata[i + 1] - host_metadata[i];
          if (!m) continue;
          const size_t off = static_cast<size_t>(decode ? i * block_size_i
                                                        : host_metadata[i]) *
                             dtype_size;
          const auto status = Backend::BlasGemmStridedBatchedEx(
              blas_handle, Backend::BLAS_OP_T, Backend::BLAS_OP_N, n, m, k,
              &alpha,
              reinterpret_cast<const uint8_t*>(weight.data()) +
                  static_cast<size_t>(e) * n * k * dtype_size,
              dtype, k, 0, static_cast<const uint8_t*>(input) + off * k, dtype,
              k, 0, &beta, static_cast<uint8_t*>(out) + off * n, dtype, n, 0, 1,
              Backend::BLAS_COMPUTE_32F, Backend::BLAS_GEMM_DEFAULT);
          moe_detail::Require(status == 0);
        }
        return;
      }
      if (!decode) {
        moe_fused_dense_detail::
            PrepareProjectionKernel<<<(blocks + 255) / 256, 256, 0, stream>>>(
                batch, experts, reinterpret_cast<const uint8_t*>(weight.data()),
                static_cast<const uint8_t*>(input), static_cast<uint8_t*>(out),
                blocks, block_size_i, n, k, num_experts, dtype_size);
      }
      const auto status = Backend::BlasGemmBatchedEx(
          blas_handle, Backend::BLAS_OP_T, Backend::BLAS_OP_N, n, block_size_i,
          k, &alpha, batch.weights, dtype, k, batch.inputs, dtype, k, &beta,
          batch.outputs, dtype, n, blocks, Backend::BLAS_COMPUTE_32F,
          Backend::BLAS_GEMM_DEFAULT);
      moe_detail::Require(status == 0);
    };
    project(w13, packed_hidden, gate_up, 2 * intermediate_size, hidden_size,
            bias1);

    DispatchFunc<List<DataType::kFloat16, DataType::kBFloat16>>(
        {static_cast<int64_t>(hidden_states.dtype())},
        [&](auto type_tag) {
          using T = TypeMapType<Backend::kDeviceType, ListGet<0>(type_tag)>;

          if (active_rows == 0) return;
          const int grid = (active_rows * intermediate_size - 1) / 256 + 1;
          if (use_geglu) {
            moe_fused_dense_detail::GegluTanhKernel<Backend::kDeviceType, T>
                <<<grid, 256, 0, stream>>>(reinterpret_cast<const T*>(gate_up),
                                           reinterpret_cast<T*>(activated),
                                           active_rows, intermediate_size);
          } else {
            moe_fused_dense_detail::SwigluKernel<Backend::kDeviceType, T>
                <<<grid, 256, 0, stream>>>(reinterpret_cast<const T*>(gate_up),
                                           reinterpret_cast<T*>(activated),
                                           active_rows, intermediate_size);
          }
        },
        "CudaMoeFusedDense::Activation");

    project(w2, activated, expert_out, hidden_size, intermediate_size, bias2);

    DispatchFunc<List<DataType::kFloat16, DataType::kBFloat16>>(
        {static_cast<int64_t>(hidden_states.dtype())},
        [&](auto type_tag) {
          using T = TypeMapType<Backend::kDeviceType, ListGet<0>(type_tag)>;
          moe_fused_dense_detail::ApplyShuffleMulSumKernel<Backend::kDeviceType,
                                                           T>
              <<<num_tokens, std::min(hidden_size, 1024), 0, stream>>>(
                  reinterpret_cast<const T*>(expert_out),
                  reinterpret_cast<T*>(output.data()), output_permutation,
                  reinterpret_cast<const float*>(weights.data()), num_tokens,
                  topk, hidden_size);
        },
        "CudaMoeFusedDense::ApplyShuffleMulSum");
  }

 protected:
  static std::size_t AlignUp(std::size_t value, std::size_t alignment = 16) {
    return (value + alignment - 1) / alignment * alignment;
  }

  template <typename T>
  static T* Advance(std::uint8_t*& ptr, std::size_t count) {
    T* out = reinterpret_cast<T*>(ptr);
    ptr += AlignUp(count * sizeof(T));
    return out;
  }

  static void* AdvanceBytes(std::uint8_t*& ptr, std::size_t bytes) {
    void* out = reinterpret_cast<void*>(ptr);
    ptr += AlignUp(bytes);
    return out;
  }

  static typename Backend::BlasHandle& GetHandle() {
    thread_local typename Backend::BlasHandle handle = []() {
      typename Backend::BlasHandle h;
      Backend::BlasCreate(&h);
      return h;
    }();
    return handle;
  }

 private:
  // Fallback scratch for dispatch paths that provide no workspace. The
  // device memory outlives every asynchronous launch of this instance.
  mutable CudaDeviceBuffer<Backend> fallback_;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_CUDA_MOE_FUSED_DENSE_KERNEL_H_
