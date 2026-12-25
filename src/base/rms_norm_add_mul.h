#ifndef INFINI_OPS_BASE_RMS_NORM_ADD_MUL_H_
#define INFINI_OPS_BASE_RMS_NORM_ADD_MUL_H_

#include <cassert>
#include <optional>

#include "data_type.h"
#include "operator.h"
#include "tensor.h"

namespace infini::ops {

class RmsNormAddMul : public Operator<RmsNormAddMul> {
 public:
  RmsNormAddMul(const Tensor input, const Tensor weight, float epsilon,
                const Tensor residual, const std::optional<Tensor> scale,
                Tensor out) {
    assert(input.IsContiguous() && out.IsContiguous());
    assert(input.dtype() == out.dtype() && input.device() == out.device());
    assert(input.dtype() == DataType::kFloat32 ||
           input.dtype() == DataType::kFloat16 ||
           input.dtype() == DataType::kBFloat16);
    assert(input.ndim() >= 2 && input.size(-1) > 0);
    assert(weight.ndim() == 1 && weight.size(0) == input.size(-1) &&
           weight.IsContiguous());
    assert(weight.dtype() == input.dtype() &&
           weight.device() == input.device());
    assert(input.shape() == out.shape() && input.shape() == residual.shape());
    assert(input.dtype() == residual.dtype() &&
           input.device() == residual.device() && residual.IsContiguous());
    assert(!scale ||
           (scale->numel() == 1 && scale->device() == input.device() &&
            scale->dtype() == input.dtype()));
  }

  virtual void operator()(const Tensor input, const Tensor weight,
                          float epsilon, const Tensor residual,
                          const std::optional<Tensor> scale,
                          Tensor out) const = 0;
};

}  // namespace infini::ops

#endif
