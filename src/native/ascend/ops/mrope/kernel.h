#pragma once

#include <algorithm>
#include <stdexcept>
#include <string>

#include "base/mrope.h"

#ifdef INFINI_HAS_CUSTOM_KERNELS
#include "acl/acl.h"
#include "aclrtlaunch_mrope.h"

namespace infini::ops {
template <>
class Operator<Mrope, Device::Type::kAscend> : public Mrope {
 public:
  Operator(const Tensor q, const Tensor k, const Tensor cos, const Tensor sin,
           const Tensor p, int head, int rot, int st, int sh, int sw,
           bool interleaved, Tensor qo, Tensor ko)
      : Mrope(q, k, cos, sin, p, head, rot, st, sh, sw, interleaved, qo, ko) {
    if (q.device().type() != Device::Type::kAscend ||
        (q.dtype() != DataType::kFloat32 && q.dtype() != DataType::kFloat16 &&
         q.dtype() != DataType::kBFloat16))
      throw std::invalid_argument("Unsupported Ascend Mrope device or dtype");
  }

  void operator()(const Tensor q, const Tensor k, const Tensor cos,
                  const Tensor sin, const Tensor p, int head, int rot, int st,
                  int sh, int sw, bool interleaved, Tensor qo,
                  Tensor ko) const override {
    if (!q.size(0)) return;
    if (head <= 0 || (rot && !cos.size(0)))
      throw std::invalid_argument("Invalid Mrope head or empty rotary table");
    const int64_t nq = q.size(1) / head;
    const int64_t nk = k.size(1) / head;
    if (!nq && !nk) return;
    const uint32_t blocks = std::min<size_t>(48, q.size(0) * (nq + nk));
    const int32_t dtype = q.dtype() == DataType::kFloat32 ? 0
                          : q.dtype() == DataType::kFloat16 ? 1 : 2;
    auto status = aclrtlaunch_mrope(
        blocks, static_cast<aclrtStream>(stream_), const_cast<void*>(q.data()),
        const_cast<void*>(k.data()), const_cast<void*>(cos.data()),
        const_cast<void*>(sin.data()), const_cast<void*>(p.data()), qo.data(),
        ko.data(), dtype, static_cast<int32_t>(p.dtype() == DataType::kInt64),
        static_cast<int64_t>(q.size(0)), nq, nk, head, rot, st, sh, sw,
        static_cast<int32_t>(interleaved), q.stride(0), k.stride(0),
        qo.stride(0), ko.stride(0), cos.stride(0), sin.stride(0),
        p.ndim() == 2 ? p.stride(0) : 0, p.stride(-1),
        static_cast<int64_t>(cos.size(0)));
    if (status != ACL_SUCCESS)
      throw std::runtime_error("Mrope launch failed with ACL status " +
                               std::to_string(status));
  }
};
}  // namespace infini::ops
#endif
