#ifndef INFINI_OPS_BASE_LOGIT_SOFTCAP_H_
#define INFINI_OPS_BASE_LOGIT_SOFTCAP_H_
#include <cassert>
#include <cstdint>
#include <optional>

#include "operator.h"
#include "tensor.h"
namespace infini::ops {
class LogitSoftcap : public Operator<LogitSoftcap> {
 public:
  LogitSoftcap(const Tensor input, double cap, Tensor out) {
    assert(input.IsContiguous() && out.IsContiguous());
    assert(input.dtype() == out.dtype() && input.device() == out.device());
    assert(input.dtype() == DataType::kFloat32 ||
           input.dtype() == DataType::kFloat16 ||
           input.dtype() == DataType::kBFloat16);
    assert(cap > 0 && input.shape() == out.shape());
  }
  virtual void operator()(const Tensor input, double cap, Tensor out) const = 0;
};
}  // namespace infini::ops
#endif
