#ifndef INFINI_OPS_NINETOOTHED_GEMM_H_
#define INFINI_OPS_NINETOOTHED_GEMM_H_

#ifdef WITH_MOORE

#include <cstdlib>
#include <iostream>
#include <limits>
#include <optional>

#include "base/gemm.h"
#include "gemm/infini_ops_ninetoothed_gemm.h"

namespace infini::ops {

template <>
struct detail::AutomaticDefault<Gemm> : std::true_type {};

template <>
class Operator<Gemm, Device::Type::kMoore, 9> : public Gemm {
 public:
  using Gemm::Gemm;
  using Gemm::operator();

  static bool supports(const Tensor& a, const Tensor& b, const Tensor& y) {
    if (a.ndim() != 2 || b.ndim() != 2 || y.ndim() != 2 ||
        a.dtype() != DataType::kBFloat16 || b.dtype() != a.dtype() ||
        y.dtype() != a.dtype()) {
      return false;
    }
    const auto k = a.size(1);
    const auto n = b.size(1);
    // Each program reduces complete tiles of a column-major weight matrix.
    return a.size(0) == 1 && b.size(0) == k && y.size(0) == 1 &&
           y.size(1) == n && a.stride(1) == 1 && b.stride(0) == 1 &&
           b.stride(1) == static_cast<Tensor::Stride>(k) && y.stride(1) == 1 &&
           k > 0 && n > 0 && k % ninetoothed::kGemvTileK == 0 &&
           n % ninetoothed::kGemvColumns == 0 &&
           n <= std::numeric_limits<int>::max() / k;
  }

  static bool supports(const Tensor& a, const Tensor& b,
                       const std::optional<Tensor>& c,
                       std::optional<float> alpha, std::optional<float> beta,
                       std::optional<int> trans_a, std::optional<int> trans_b,
                       const Tensor& y) {
    return !c && alpha.value_or(1) == 1 && beta.value_or(0) == 0 &&
           !trans_a.value_or(0) && !trans_b.value_or(0) && supports(a, b, y);
  }

  void operator()(const Tensor a, const Tensor b, const std::optional<Tensor>,
                  std::optional<float>, std::optional<float>,
                  std::optional<int>, std::optional<int>,
                  Tensor y) const override {
    const int status = launch_infini_ops_ninetoothed_gemm(
        stream_, a.data(), b.data(), y.data(), static_cast<int>(n_),
        static_cast<int>(k_));
    if (status != 0) {
      std::cerr << "NineToothed GEMV launch failed with status " << status
                << '\n';
      std::abort();
    }
  }
};

}  // namespace infini::ops

#endif  // WITH_MOORE

#endif  // INFINI_OPS_NINETOOTHED_GEMM_H_
