#ifndef INFINI_OPS_ASCEND_LAYER_NORM_KERNEL_H_
#define INFINI_OPS_ASCEND_LAYER_NORM_KERNEL_H_

#include <cstdint>
#include <optional>
#include <vector>

#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#include "aclnnop/aclnn_layer_norm.h"
#include "base/layer_norm.h"
#include "native/ascend/common.h"
#include "native/ascend/error_.h"
#include "native/ascend/workspace_pool_.h"
#include "operator.h"

namespace infini::ops {

template <>
class Operator<LayerNorm, Device::Type::kAscend> : public LayerNorm {
 public:
  static bool supports(const Tensor input, const Tensor weight,
                       const std::optional<Tensor> bias, float, Tensor out) {
    if (input.ndim() < 1 || weight.ndim() != 1 ||
        input.shape() != out.shape()) {
      return false;
    }
    if (input.shape().back() != weight.shape()[0]) return false;
    if (bias.has_value() &&
        (bias->ndim() != 1 || bias->shape()[0] != weight.shape()[0])) {
      return false;
    }
    auto dt = input.dtype();
    return dt == DataType::kFloat16 || dt == DataType::kBFloat16 ||
           dt == DataType::kFloat32;
  }

  Operator(const Tensor input, const Tensor weight,
           const std::optional<Tensor> bias, float eps, Tensor out)
      : LayerNorm(input, weight, bias, eps, out),
        in_cache_(input),
        weight_cache_(weight),
        out_cache_(out),
        has_bias_(bias.has_value()),
        normalized_shape_{static_cast<int64_t>(input.shape().back())} {
    if (has_bias_) {
      bias_cache_ = ascend::AclTensorCache(*bias);
    }
  }

  ~Operator() {
    if (!ascend::IsAclRuntimeAlive()) return;
    in_cache_.release();
    weight_cache_.release();
    if (has_bias_) bias_cache_.release();
    out_cache_.release();
  }

  void operator()(const Tensor input, const Tensor weight,
                  const std::optional<Tensor> bias, float eps,
                  Tensor out) const override {
    if (input.numel() == 0) return;
    auto stream = static_cast<aclrtStream>(stream_);
    auto t_in = in_cache_.get(const_cast<void*>(input.data()));
    auto t_weight = weight_cache_.get(const_cast<void*>(weight.data()));
    aclTensor* t_bias = nullptr;
    if (bias.has_value()) {
      t_bias = bias_cache_.get(const_cast<void*>(bias->data()));
    }
    auto t_out = out_cache_.get(out.data());
    auto* norm_shape =
        aclCreateIntArray(normalized_shape_.data(), normalized_shape_.size());
    uint64_t ws_size = 0;
    aclOpExecutor* executor = nullptr;
    ascend::CheckAcl(
        aclnnLayerNormGetWorkspaceSize(t_in, norm_shape, t_weight, t_bias,
                                       static_cast<double>(eps), t_out, nullptr,
                                       nullptr, &ws_size, &executor),
        "LayerNorm workspace query");
    aclDestroyIntArray(norm_shape);
    auto& arena =
        ascend::GetWorkspacePool().Ensure(stream, ws_size, "layer_norm");
    ascend::CheckAcl(aclnnLayerNorm(arena.buf, ws_size, executor, stream),
                     "LayerNorm execution");
  }

 private:
  mutable ascend::AclTensorCache in_cache_;
  mutable ascend::AclTensorCache weight_cache_;
  mutable ascend::AclTensorCache bias_cache_;
  mutable ascend::AclTensorCache out_cache_;
  bool has_bias_{false};
  std::vector<int64_t> normalized_shape_;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_ASCEND_LAYER_NORM_KERNEL_H_
