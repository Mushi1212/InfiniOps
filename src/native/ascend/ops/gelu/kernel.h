#ifndef INFINI_OPS_ASCEND_GELU_KERNEL_H_
#define INFINI_OPS_ASCEND_GELU_KERNEL_H_

#include <cstdint>
#include <string>

#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#include "aclnnop/aclnn_gelu_v2.h"
#include "base/gelu.h"
#include "native/ascend/common.h"
#include "native/ascend/error_.h"
#include "native/ascend/workspace_pool_.h"
#include "operator.h"

namespace infini::ops {

template <>
class Operator<Gelu, Device::Type::kAscend> : public Gelu {
 public:
  Operator(const Tensor input, const std::string approximate, Tensor out)
      : Gelu(input, approximate, out),
        approx_mode_(approximate == "tanh" ? 1 : 0),
        in_cache_(input),
        out_cache_(out) {}

  ~Operator() {
    if (!ascend::IsAclRuntimeAlive()) return;
    in_cache_.release();
    out_cache_.release();
  }

  void operator()(const Tensor input, const std::string approximate,
                  Tensor out) const override {
    if (output_size_ == 0) return;
    auto stream = static_cast<aclrtStream>(stream_);
    auto t_in = in_cache_.get(const_cast<void*>(input.data()));
    auto t_out = out_cache_.get(out.data());
    int64_t approx = (approximate == "tanh") ? 1 : 0;
    uint64_t ws_size = 0;
    aclOpExecutor* executor = nullptr;
    ascend::CheckAcl(
        aclnnGeluV2GetWorkspaceSize(t_in, approx, t_out, &ws_size, &executor),
        "GeluV2 workspace query");
    auto& arena = ascend::GetWorkspacePool().Ensure(stream, ws_size, "gelu");
    ascend::CheckAcl(aclnnGeluV2(arena.buf, ws_size, executor, stream),
                     "GeluV2 execution");
  }

 private:
  int64_t approx_mode_{0};
  mutable ascend::AclTensorCache in_cache_;
  mutable ascend::AclTensorCache out_cache_;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_ASCEND_GELU_KERNEL_H_
