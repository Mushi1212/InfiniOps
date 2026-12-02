#ifndef INFINI_OPS_CUDA_CAT_KERNEL_H_
#define INFINI_OPS_CUDA_CAT_KERNEL_H_

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstring>
#include <vector>

#include "base/cat.h"
#include "common/generic_utils.h"
#include "data_type.h"
#include "dispatcher.h"
#include "native/cuda/device_buffer.h"
#include "native/cuda/kernel_commons.cuh"
#include "native/cuda/ops/cat/kernel.cuh"
#include "native/cuda/runtime_utils.h"

namespace infini::ops {

template <typename Backend>
class CudaCat : public Cat {
 public:
  CudaCat(const std::vector<Tensor> tensors, const int64_t dim, Tensor out)
      : Cat{tensors, dim, out}, ndim_{out.ndim()} {
    const size_t shape_bytes = ndim_ * sizeof(size_t);
    const size_t stride_bytes = ndim_ * sizeof(ptrdiff_t);
    const size_t total =
        stride_bytes + tensors.size() * (shape_bytes + stride_bytes);
    if (total == 0) {
      return;
    }

    std::vector<std::byte> host(total);
    auto* d_meta = metadata_.Allocate(total);
    size_t off = 0;

    d_out_strides_ = reinterpret_cast<ptrdiff_t*>(d_meta + off);
    std::memcpy(host.data() + off, out.strides().data(), stride_bytes);
    off += stride_bytes;

    d_in_shapes_.resize(tensors.size());
    d_in_strides_.resize(tensors.size());
    for (size_t i = 0; i < tensors.size(); ++i) {
      d_in_shapes_[i] = reinterpret_cast<size_t*>(d_meta + off);
      std::memcpy(host.data() + off, tensors[i].shape().data(), shape_bytes);
      off += shape_bytes;
      d_in_strides_[i] = reinterpret_cast<ptrdiff_t*>(d_meta + off);
      std::memcpy(host.data() + off, tensors[i].strides().data(), stride_bytes);
      off += stride_bytes;
    }

    const auto status = Backend::Memcpy(d_meta, host.data(), total,
                                        Backend::kMemcpyHostToDevice);
    assert(status == Backend::kSuccess && "`CudaCat` metadata copy failed");
    (void)status;
  }

  void operator()(const std::vector<Tensor> tensors, const int64_t,
                  Tensor out) const override {
    auto cuda_stream =
        static_cast<typename Backend::Stream>(stream_ ? stream_ : 0);
    DispatchFunc<AllFloatTypes>(
        {static_cast<int64_t>(out_type_)},
        [&](auto list_tag) {
          using T = TypeMapType<Backend::kDeviceType, ListGet<0>(list_tag)>;
          size_t cat_offset = 0;
          for (size_t i = 0; i < tensors.size(); ++i) {
            const size_t numel = tensors[i].numel();
            if (numel > 0) {
              dim3 block(std::min(static_cast<size_t>(256), numel));
              dim3 grid(utils::CeilDiv(numel, static_cast<size_t>(block.x)));
              CatCopySliceKernel<T><<<grid, block, 0, cuda_stream>>>(
                  reinterpret_cast<T*>(out.data()),
                  reinterpret_cast<const T*>(tensors[i].data()),
                  d_in_shapes_[i], d_out_strides_, d_in_strides_[i], numel,
                  ndim_, static_cast<size_t>(dim_), cat_offset);
            }
            cat_offset += tensors[i].size(dim_);
          }
        },
        "CudaCat::operator()");
  }

 private:
  size_t ndim_{0};

  CudaDeviceBuffer<Backend> metadata_;

  ptrdiff_t* d_out_strides_{nullptr};

  std::vector<size_t*> d_in_shapes_;

  std::vector<ptrdiff_t*> d_in_strides_;
};

}  // namespace infini::ops

#endif
