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
    if (b.size(0) != k || y.size(0) != a.size(0) || y.size(1) != n ||
        a.stride(1) != 1 || b.stride(0) != 1 || y.stride(1) != 1 ||
        b.stride(1) != static_cast<Tensor::Stride>(k) || k == 0 || n == 0 ||
        n > std::numeric_limits<int>::max() / k) {
      return false;
    }
    if (a.size(0) == 1) {
      return k % ninetoothed::kGemvTileK == 0 &&
             n % ninetoothed::kGemvColumns == 0;
    }
    // Split K only for short, packed projections with a long reduction.
    return ninetoothed::kSplitKPrefill &&
           a.size(0) == ninetoothed::kPrefillTile && a.IsContiguous() &&
           y.IsContiguous() && k >= 8192 && k % 256 == 0 && n <= 8192 &&
           n % ninetoothed::kPrefillTile == 0;
  }

  static bool supports(const Tensor& a, const Tensor& b,
                       const std::optional<Tensor>& c,
                       std::optional<float> alpha, std::optional<float> beta,
                       std::optional<int> trans_a, std::optional<int> trans_b,
                       const Tensor& y) {
    return !c && alpha.value_or(1) == 1 && beta.value_or(0) == 0 &&
           !trans_a.value_or(0) && !trans_b.value_or(0) && supports(a, b, y);
  }

  std::size_t workspace_size_in_bytes() const override {
    return m_ == 1 ? 0 : ninetoothed::kSplits * m_ * n_ * sizeof(float);
  }

  void operator()(const Tensor a, const Tensor b, const std::optional<Tensor>,
                  std::optional<float>, std::optional<float>,
                  std::optional<int>, std::optional<int>,
                  Tensor y) const override {
    void* partial = nullptr;
    if (m_ != 1) {
      // Cached operators may be reused with different addresses and workspaces.
      const auto addresses = reinterpret_cast<uintptr_t>(a.data()) |
                             reinterpret_cast<uintptr_t>(b.data()) |
                             reinterpret_cast<uintptr_t>(workspace_);
      if (!workspace_ || workspace_size_in_bytes_ < workspace_size_in_bytes() ||
          (addresses & 15) != 0) {
        Handle handle;
        handle.set_stream(stream_);
        Config fallback;
        fallback.set_implementation_index(0);
        Gemm::Call(handle, fallback, a, b, y);
        return;
      }
      partial = workspace_;
    }
    const int status = launch_infini_ops_ninetoothed_gemm(
        stream_, a.data(), b.data(), y.data(), static_cast<int>(n_),
        static_cast<int>(k_), partial);
    if (status != 0) {
      std::cerr << "NineToothed GEMM launch failed with status " << status
                << '\n';
      std::abort();
    }
  }
};

}  // namespace infini::ops

#endif  // WITH_MOORE

#endif  // INFINI_OPS_NINETOOTHED_GEMM_H_
