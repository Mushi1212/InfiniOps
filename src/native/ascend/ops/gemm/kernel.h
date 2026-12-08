#ifndef INFINI_OPS_ASCEND_GEMM_KERNEL_H_
#define INFINI_OPS_ASCEND_GEMM_KERNEL_H_

#include <cstdint>
#include <vector>

#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#include "aclnnop/aclnn_addmm.h"
#include "aclnnop/aclnn_baddbmm.h"
#include "aclnnop/aclnn_batch_matmul.h"
#include "aclnnop/aclnn_matmul.h"
#include "base/gemm.h"
#include "native/ascend/common.h"
#include "native/ascend/workspace_pool_.h"
#include "operator.h"

namespace infini::ops {

template <>
class Operator<Gemm, Device::Type::kAscend> : public Gemm {
 public:
  Operator(const Tensor a, const Tensor b, const std::optional<Tensor> c,
           std::optional<float> alpha, std::optional<float> beta,
           std::optional<int> trans_a, std::optional<int> trans_b, Tensor y)
      : Gemm(a, b, c, alpha, beta, trans_a, trans_b, y),
        batched_{batch_count_ > 1},
        alpha_val_{alpha.value_or(1.0f)},
        beta_val_{0.0f},
        unit_alpha_{alpha_val_ == 1.0f},
        a_batch_byte_stride_{static_cast<size_t>(batch_stride_a_) *
                             a.element_size()},
        b_batch_byte_stride_{static_cast<size_t>(batch_stride_b_) *
                             b.element_size()},
        y_batch_byte_stride_{static_cast<size_t>(batch_stride_y_) *
                             y.element_size()} {
    alpha_scalar_ = aclCreateScalar(&alpha_val_, ACL_FLOAT);
    beta_scalar_ = aclCreateScalar(&beta_val_, ACL_FLOAT);

    // For small-batch 3D GEMMs with non-contiguous batch strides (e.g. GQA KV
    // cache slices), CANN's 3D Baddbmm/BatchMatMul inserts an expensive
    // AsStrided copy on every call. Unrolling into 2D slices avoids AsStrided
    // completely while preserving exact FP32 alpha scaling via Addmm/Matmul.
    uint64_t non_contig_bytes = 0;
    if (!a.IsContiguous()) non_contig_bytes += a.numel() * a.element_size();
    if (!b.IsContiguous()) non_contig_bytes += b.numel() * b.element_size();
    if (!y.IsContiguous()) non_contig_bytes += y.numel() * y.element_size();
    // For batch_count > 4, sequential 2D launch overhead only pays off once
    // avoided AsStrided copy volume exceeds ~128 KiB per extra batch slice.
    const uint64_t min_copy_bytes =
        batch_count_ > 4 ? (batch_count_ - 4) * (128ULL * 1024ULL) : 0ULL;

    if (batched_ && batch_count_ <= 8 && a.ndim() == 3 && b.ndim() == 3 &&
        y.ndim() == 3 && non_contig_bytes > 0 &&
        non_contig_bytes >= min_copy_bytes &&
        Is2DSliceContiguous(a) && Is2DSliceContiguous(b) &&
        Is2DSliceContiguous(y)) {
      use_2d_slice_loop_ = true;
      auto a2d = Make2DSliceTensor(a);
      auto b2d = Make2DSliceTensor(b);
      auto y2d = Make2DSliceTensor(y);
      self_cache_ = ascend::AclTensorCache(y2d);
      a_cache_ = ascend::AclTensorCache(a2d, trans_a_);
      b_cache_ = ascend::AclTensorCache(b2d, trans_b_);
      out_cache_ = ascend::AclTensorCache(y2d);
    } else {
      self_cache_ = ascend::AclTensorCache(y);
      a_cache_ = ascend::AclTensorCache(a, trans_a_);
      b_cache_ = ascend::AclTensorCache(b, trans_b_);
      out_cache_ = ascend::AclTensorCache(y);
    }
  }

  Operator(const Tensor a, const Tensor b, Tensor y)
      : Operator{a,
                 b,
                 std::nullopt,
                 std::nullopt,
                 std::nullopt,
                 std::nullopt,
                 std::nullopt,
                 y} {}

  using Gemm::operator();

  ~Operator() {
    if (!ascend::IsAclRuntimeAlive()) return;

    // Null cached descriptors — see `AclTensorCache::release()`.
    self_cache_.release();
    a_cache_.release();
    b_cache_.release();
    out_cache_.release();

    if (alpha_scalar_) aclDestroyScalar(alpha_scalar_);
    if (beta_scalar_) aclDestroyScalar(beta_scalar_);
  }

  bool capture_safe() const override { return true; }

  void operator()(const Tensor a, const Tensor b, const std::optional<Tensor> c,
                  std::optional<float> alpha, std::optional<float> beta,
                  std::optional<int> trans_a, std::optional<int> trans_b,
                  Tensor y) const override {
    static_cast<void>(EffectiveBeta(c, beta));
    auto stream = static_cast<aclrtStream>(stream_);

    if (use_2d_slice_loop_) {
      auto* a_base = static_cast<const uint8_t*>(a.data());
      auto* b_base = static_cast<const uint8_t*>(b.data());
      auto* y_base = static_cast<uint8_t*>(y.data());
      for (size_t i = 0; i < batch_count_; ++i) {
        void* a_ptr = const_cast<uint8_t*>(a_base + i * a_batch_byte_stride_);
        void* b_ptr = const_cast<uint8_t*>(b_base + i * b_batch_byte_stride_);
        void* y_ptr = y_base + i * y_batch_byte_stride_;
        auto t_a = a_cache_.get(a_ptr);
        auto t_b = b_cache_.get(b_ptr);
        auto t_out = out_cache_.get(y_ptr);
        if (unit_alpha_) {
          if (!executor_) {
            aclnnMatmulGetWorkspaceSize(t_a, t_b, t_out, 0, &ws_size_,
                                        &executor_);
            aclSetAclOpExecutorRepeatable(executor_);
          } else {
            aclSetInputTensorAddr(executor_, 0, t_a, a_ptr);
            aclSetInputTensorAddr(executor_, 1, t_b, b_ptr);
            aclSetOutputTensorAddr(executor_, 0, t_out, y_ptr);
          }
          auto& arena = ascend::GetWorkspacePool().Ensure(stream, ws_size_);
          aclnnMatmul(arena.buf, ws_size_, executor_, stream);
        } else {
          auto t_self = self_cache_.get(y_ptr);
          if (!executor_) {
            aclnnAddmmGetWorkspaceSize(t_self, t_a, t_b, beta_scalar_,
                                       alpha_scalar_, t_out, 0, &ws_size_,
                                       &executor_);
            aclSetAclOpExecutorRepeatable(executor_);
          } else {
            aclSetInputTensorAddr(executor_, 0, t_self, y_ptr);
            aclSetInputTensorAddr(executor_, 1, t_a, a_ptr);
            aclSetInputTensorAddr(executor_, 2, t_b, b_ptr);
            aclSetOutputTensorAddr(executor_, 0, t_out, y_ptr);
          }
          auto& arena = ascend::GetWorkspacePool().Ensure(stream, ws_size_);
          aclnnAddmm(arena.buf, ws_size_, executor_, stream);
        }
      }
      return;
    }

    auto t_a = a_cache_.get(const_cast<void*>(a.data()));
    auto t_b = b_cache_.get(const_cast<void*>(b.data()));
    auto t_out = out_cache_.get(y.data());

    if (batched_ && unit_alpha_) {
      if (!executor_) {
        aclnnBatchMatMulGetWorkspaceSize(t_a, t_b, t_out, 0, &ws_size_,
                                         &executor_);
        aclSetAclOpExecutorRepeatable(executor_);
      } else {
        aclSetInputTensorAddr(executor_, 0, t_a, const_cast<void*>(a.data()));
        aclSetInputTensorAddr(executor_, 1, t_b, const_cast<void*>(b.data()));
        aclSetOutputTensorAddr(executor_, 0, t_out, y.data());
      }
      auto& arena = ascend::GetWorkspacePool().Ensure(stream, ws_size_);
      aclnnBatchMatMul(arena.buf, ws_size_, executor_, stream);
      return;
    }

    auto t_self = self_cache_.get(y.data());
    if (!executor_) {
      if (batched_) {
        aclnnBaddbmmGetWorkspaceSize(t_self, t_a, t_b, beta_scalar_,
                                     alpha_scalar_, t_out, 0, &ws_size_,
                                     &executor_);
      } else {
        aclnnAddmmGetWorkspaceSize(t_self, t_a, t_b, beta_scalar_,
                                   alpha_scalar_, t_out, 0, &ws_size_,
                                   &executor_);
      }
      aclSetAclOpExecutorRepeatable(executor_);
    } else {
      aclSetInputTensorAddr(executor_, 0, t_self, y.data());
      aclSetInputTensorAddr(executor_, 1, t_a, const_cast<void*>(a.data()));
      aclSetInputTensorAddr(executor_, 2, t_b, const_cast<void*>(b.data()));
      aclSetOutputTensorAddr(executor_, 0, t_out, y.data());
    }

    auto& arena = ascend::GetWorkspacePool().Ensure(stream, ws_size_);
    if (batched_) {
      aclnnBaddbmm(arena.buf, ws_size_, executor_, stream);
    } else {
      aclnnAddmm(arena.buf, ws_size_, executor_, stream);
    }
  }

 private:
  static bool Is2DSliceContiguous(const Tensor& t) {
    if (t.ndim() != 3) return false;
    const auto d1 = static_cast<int64_t>(t.shape()[1]);
    const auto d2 = static_cast<int64_t>(t.shape()[2]);
    const auto s1 = t.strides()[1];
    const auto s2 = t.strides()[2];
    const bool row_major = (s2 == 1) && (d1 <= 1 || s1 == d2);
    const bool col_major = (s1 == 1) && (d2 <= 1 || s2 == d1);
    return row_major || col_major;
  }

  static Tensor Make2DSliceTensor(const Tensor& t) {
    Tensor::Shape shape{t.shape()[1], t.shape()[2]};
    Tensor::Strides strides{t.strides()[1], t.strides()[2]};
    return Tensor{const_cast<void*>(t.data()), shape, t.dtype(), t.device(),
                  strides};
  }

  bool batched_;

  float alpha_val_;

  float beta_val_;

  bool unit_alpha_;

  bool use_2d_slice_loop_{false};

  size_t a_batch_byte_stride_{0};

  size_t b_batch_byte_stride_{0};

  size_t y_batch_byte_stride_{0};

  aclScalar* alpha_scalar_ = nullptr;

  aclScalar* beta_scalar_ = nullptr;

  mutable ascend::AclTensorCache self_cache_;

  mutable ascend::AclTensorCache a_cache_;

  mutable ascend::AclTensorCache b_cache_;

  mutable ascend::AclTensorCache out_cache_;

  mutable aclOpExecutor* executor_ = nullptr;

  mutable uint64_t ws_size_ = 0;
};

}  // namespace infini::ops

#endif
