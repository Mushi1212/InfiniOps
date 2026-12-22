#pragma once

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>

#include "base/fused_gated_delta_net_gating.h"

#ifdef INFINI_HAS_CUSTOM_KERNELS
#include "acl/acl.h"
#include "aclrtlaunch_fused_gated_delta_net_gating.h"

namespace infini::ops {
template <>
class Operator<FusedGatedDeltaNetGating, Device::Type::kAscend>
    : public FusedGatedDeltaNetGating {
 public:
  Operator(Tensor A_log, Tensor a, Tensor b, Tensor dt_bias, float beta,
           float threshold, Tensor g, Tensor beta_output)
      : FusedGatedDeltaNetGating(A_log, a, b, dt_bias, beta, threshold, g,
                                 beta_output) {
    if (device_.type() != Device::Type::kAscend ||
        (a.dtype() != DataType::kFloat32 && a.dtype() != DataType::kFloat16 &&
         a.dtype() != DataType::kBFloat16) ||
        A_log.dtype() != a.dtype() || dt_bias.dtype() != a.dtype() ||
        b.dtype() != a.dtype() || g.dtype() != DataType::kFloat32 ||
        beta_output.dtype() != DataType::kFloat32)
      throw std::invalid_argument("Invalid Ascend gating device or dtype");
  }

  bool capture_safe() const override { return true; }

  void operator()(Tensor A_log, Tensor a, Tensor b, Tensor dt_bias, float beta,
                  float threshold, Tensor g, Tensor beta_output) const override {
    const std::array<Tensor, 6> inputs{A_log, a, b, dt_bias, g, beta_output};
    for (size_t i = 0; i < inputs.size(); ++i)
      if (!std::equal_to<Tensor>{}(inputs[i], metadata_[i]) ||
          (inputs[i].numel() && !inputs[i].data()))
        throw std::invalid_argument("Invalid gating tensor after Make");
    if (std::memcmp(&beta, &beta_, sizeof(float)) ||
        std::memcmp(&threshold, &threshold_, sizeof(float)))
      throw std::invalid_argument("Gating attributes changed after Make");
    if (!total_) return;

    const int32_t dtype = a.dtype() == DataType::kFloat32 ? 0
                          : a.dtype() == DataType::kFloat16 ? 1 : 2;
    const auto& as = metadata_[1].strides();
    const auto& bs = metadata_[2].strides();
    const auto& gs = metadata_[4].strides();
    const auto& os = metadata_[5].strides();
    const uint32_t blocks = std::min<size_t>(48, total_);
    auto status = aclrtlaunch_fused_gated_delta_net_gating(
        blocks, static_cast<aclrtStream>(stream_), A_log.data(), a.data(),
        b.data(), dt_bias.data(), g.data(), beta_output.data(), dtype,
        static_cast<int64_t>(total_), static_cast<int64_t>(seq_),
        static_cast<int64_t>(hidden_), beta, threshold, metadata_[0].stride(0),
        as[0], as[1], as[2], bs[0], bs[1], bs[2], metadata_[3].stride(0),
        gs[0], gs[1], gs[2], os[0], os[1], os[2]);
    if (status != ACL_SUCCESS)
      throw std::runtime_error("FusedGatedDeltaNetGating launch failed with ACL status " +
                               std::to_string(status));
  }
};
}  // namespace infini::ops
#endif
