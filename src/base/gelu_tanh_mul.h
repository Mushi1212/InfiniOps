#ifndef INFINI_OPS_BASE_GELU_TANH_MUL_H_
#define INFINI_OPS_BASE_GELU_TANH_MUL_H_
#include <cassert>
#include <cstdint>
#include <optional>

#include "operator.h"
#include "tensor.h"
namespace infini::ops {
class GeluTanhMul : public Operator<GeluTanhMul> {
 public:
  GeluTanhMul(const Tensor input, const Tensor other, Tensor out) {
    assert(input.IsContiguous() && out.IsContiguous());
    assert(input.dtype() == out.dtype() && input.device() == out.device());
    assert(input.dtype() == DataType::kFloat32 ||
           input.dtype() == DataType::kFloat16 ||
           input.dtype() == DataType::kBFloat16);
    assert(input.shape() == other.shape() && input.shape() == out.shape());
    assert(other.dtype() == input.dtype() && other.device() == input.device() &&
           other.IsContiguous());
  }
  virtual void operator()(const Tensor input, const Tensor other,
                          Tensor out) const = 0;
};
}  // namespace infini::ops
#endif
