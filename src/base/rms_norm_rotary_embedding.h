#ifndef INFINI_OPS_BASE_RMS_NORM_ROTARY_EMBEDDING_H_
#define INFINI_OPS_BASE_RMS_NORM_ROTARY_EMBEDDING_H_

#include <cassert>
#include <optional>

#include "data_type.h"
#include "operator.h"
#include "tensor.h"

namespace infini::ops {

class RmsNormRotaryEmbedding : public Operator<RmsNormRotaryEmbedding> {
 public:
  RmsNormRotaryEmbedding(const Tensor input, const Tensor weight, float epsilon,
                         const std::optional<Tensor> positions,
                         const std::optional<Tensor> cache, Tensor out) {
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
    assert(input.ndim() == 4 && out.ndim() == 4 && input.size(3) % 2 == 0);
    assert(input.size(0) == out.size(0) && input.size(1) == out.size(2) &&
           input.size(2) == out.size(1) && input.size(3) == out.size(3));
    assert(positions.has_value() == cache.has_value());
    if (positions) {
      assert(positions->dtype() == DataType::kInt64 &&
             positions->IsContiguous() &&
             positions->device() == input.device());
      assert(positions->numel() == input.size(0) * input.size(1));
      assert(cache->ndim() == 2 && cache->size(1) == input.size(3) &&
             cache->IsContiguous());
      assert(cache->device() == input.device() &&
             cache->dtype() == input.dtype());
    }
  }

  virtual void operator()(const Tensor input, const Tensor weight,
                          float epsilon, const std::optional<Tensor> positions,
                          const std::optional<Tensor> cache,
                          Tensor out) const = 0;
};

}  // namespace infini::ops

#endif
