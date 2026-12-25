#ifndef INFINI_OPS_BASE_CAUSAL_WINDOW_SOFTMAX_H_
#define INFINI_OPS_BASE_CAUSAL_WINDOW_SOFTMAX_H_

#include <cassert>
#include <cstddef>
#include <cstdint>

#include "data_type.h"
#include "operator.h"
#include "tensor.h"

namespace infini::ops {

class CausalWindowSoftmax : public Operator<CausalWindowSoftmax> {
 public:
  CausalWindowSoftmax(const Tensor input, int64_t diagonal, int64_t window,
                      Tensor out) {
    assert(input.IsContiguous() && out.IsContiguous());
    assert(input.dtype() == out.dtype() && input.device() == out.device());
    assert(input.dtype() == DataType::kFloat32 ||
           input.dtype() == DataType::kFloat16 ||
           input.dtype() == DataType::kBFloat16);
    assert(input.ndim() == 3 && input.shape() == out.shape());
    assert(diagonal >= 0 && window >= 0);
    assert(input.size(1) <= input.size(2) &&
           static_cast<size_t>(diagonal) <= input.size(2) - input.size(1));
  }

  virtual void operator()(const Tensor input, int64_t diagonal, int64_t window,
                          Tensor out) const = 0;
};

}  // namespace infini::ops

#endif
