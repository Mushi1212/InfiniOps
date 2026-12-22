#ifndef INFINI_OPS_ASCEND_SIGMOID_KERNEL_H_
#define INFINI_OPS_ASCEND_SIGMOID_KERNEL_H_

#include <cstdint>

#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#include "aclnnop/aclnn_sigmoid.h"
#include "base/sigmoid.h"
#include "native/ascend/common.h"
#include "native/ascend/error_.h"
#include "native/ascend/workspace_pool_.h"
#include "operator.h"

namespace infini::ops {

template <>
class Operator<Sigmoid, Device::Type::kAscend> : public Sigmoid {
 public:
  Operator(const Tensor input, Tensor out)
      : Sigmoid(input, out), in_cache_(input), out_cache_(out) {}

  ~Operator() {
    if (!ascend::IsAclRuntimeAlive()) return;
    in_cache_.release();
    out_cache_.release();
  }

  bool capture_safe() const override { return true; }

  void operator()(const Tensor input, Tensor out) const override {
    if (output_size_ == 0) return;
    auto stream = static_cast<aclrtStream>(stream_);
    auto t_in = in_cache_.get(const_cast<void*>(input.data()));
    auto t_out = out_cache_.get(out.data());
    uint64_t ws_size = 0;
    aclOpExecutor* executor = nullptr;
    ascend::CheckAcl(
        aclnnSigmoidGetWorkspaceSize(t_in, t_out, &ws_size, &executor),
        "Sigmoid workspace query");
    auto& arena = ascend::GetWorkspacePool().Ensure(stream, ws_size, "sigmoid");
    ascend::CheckAcl(aclnnSigmoid(arena.buf, ws_size, executor, stream),
                     "Sigmoid execution");
  }

 private:
  mutable ascend::AclTensorCache in_cache_;
  mutable ascend::AclTensorCache out_cache_;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_ASCEND_SIGMOID_KERNEL_H_
