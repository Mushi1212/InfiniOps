#ifndef INFINI_OPS_CUDA_COPY_KERNEL_H_
#define INFINI_OPS_CUDA_COPY_KERNEL_H_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "base/copy.h"
#include "common/generic_utils.h"
#include "data_type.h"
#include "dispatcher.h"
#include "native/cuda/device_buffer.h"
#include "native/cuda/kernel_commons.cuh"
#include "native/cuda/ops/copy/kernel.cuh"
#include "native/cuda/runtime_utils.h"

namespace infini::ops {

namespace copy_detail {

inline bool IsAligned16(const void* pointer) {
  return (reinterpret_cast<uintptr_t>(pointer) & uintptr_t{15}) == 0;
}

template <typename T>
inline bool IsRowAligned16(const CopyRowMeta& meta, const void* input,
                           const void* out) {
  constexpr size_t kVecElems = 16 / sizeof(T);
  static_assert(16 % sizeof(T) == 0,
                "Copy vector path requires an element size dividing 16");
  if (!IsAligned16(input) || !IsAligned16(out)) return false;
  if (meta.row_elems % kVecElems != 0) return false;
  for (size_t i = 0; i < meta.outer_ndim; ++i) {
    if (meta.in_strides[i] % static_cast<ptrdiff_t>(kVecElems) != 0 ||
        meta.out_strides[i] % static_cast<ptrdiff_t>(kVecElems) != 0) {
      return false;
    }
  }
  return true;
}

inline void ChooseRowLaunch(size_t cols, size_t rows, int block_size,
                            size_t& cols_per_block, size_t& rows_per_block,
                            size_t& col_blocks, size_t& row_blocks) {
  cols_per_block = std::min<size_t>(cols, static_cast<size_t>(block_size));
  const size_t max_rows_per_block =
      static_cast<size_t>(block_size) / cols_per_block;
  constexpr size_t kTargetBlocks = 256;
  rows_per_block = 1;
  if (rows >= max_rows_per_block && max_rows_per_block > 1) {
    const size_t wanted = (rows + kTargetBlocks - 1) / kTargetBlocks;
    rows_per_block =
        std::min<size_t>(max_rows_per_block, std::max<size_t>(1, wanted));
  }
  col_blocks = utils::CeilDiv(cols, cols_per_block);
  row_blocks = utils::CeilDiv(rows, rows_per_block);
}

inline dim3 MakeRowBlock(size_t cols_per_block, size_t rows_per_block) {
  return dim3(static_cast<unsigned>(cols_per_block),
              static_cast<unsigned>(rows_per_block));
}

inline dim3 MakeRowGrid(size_t col_blocks, size_t row_blocks) {
  return dim3(static_cast<unsigned>(std::min<size_t>(
                  col_blocks, static_cast<size_t>(0x7fffffff))),
              static_cast<unsigned>(
                  std::min<size_t>(row_blocks, static_cast<size_t>(65535))));
}

}  // namespace copy_detail

template <typename Backend>
class CudaCopy : public Copy {
 public:
  CudaCopy(const Tensor input, const bool non_blocking, Tensor out)
      : Copy{input, non_blocking, out} {
    if (!output_size_) return;

    // Coalesce adjacent dimensions and drop size-1 dimensions. Keeping the
    // merged metadata in a POD avoids constructor-time device allocation/H2D
    // for the common contiguous and row-contiguous layouts.
    std::vector<Tensor::Size> merged_shape;
    std::vector<Tensor::Stride> merged_in_strides;
    std::vector<Tensor::Stride> merged_out_strides;
    merged_shape.reserve(ndim_);
    merged_in_strides.reserve(ndim_);
    merged_out_strides.reserve(ndim_);
    for (Tensor::Size i = 0; i < ndim_; ++i) {
      const Tensor::Size dim = out_shape_[i];
      if (dim == 1) continue;
      const Tensor::Stride in_stride = input_strides_[i];
      const Tensor::Stride out_stride = out_strides_[i];
      if (!merged_shape.empty()) {
        const size_t last = merged_shape.size() - 1;
        const Tensor::Stride prev_in = merged_in_strides[last];
        const Tensor::Stride prev_out = merged_out_strides[last];
        const auto matches = [dim](Tensor::Stride prev, Tensor::Stride cur) {
          if (prev < 0 || cur < 0) return false;
          if (cur == 0) return prev == 0;
          const auto prev_u = static_cast<Tensor::Size>(prev);
          return prev_u % dim == 0 &&
                 prev_u / dim == static_cast<Tensor::Size>(cur);
        };
        if (matches(prev_in, in_stride) && matches(prev_out, out_stride)) {
          merged_shape[last] *= dim;
          merged_in_strides[last] = in_stride;
          merged_out_strides[last] = out_stride;
          continue;
        }
      }
      merged_shape.push_back(dim);
      merged_in_strides.push_back(in_stride);
      merged_out_strides.push_back(out_stride);
    }

    if (merged_shape.empty()) {
      contiguous_fast_ = true;
      return;
    }
    if (is_input_contiguous_ && is_out_contiguous_) {
      contiguous_fast_ = true;
      return;
    }

    const size_t merged_ndim = merged_shape.size();
    const size_t last = merged_ndim - 1;
    if (merged_ndim <= 8 && merged_in_strides[last] == 1 &&
        merged_out_strides[last] == 1) {
      row_fast_ = true;
      row_meta_.row_elems = merged_shape[last];
      row_meta_.outer_ndim = merged_ndim - 1;
      row_meta_.total_rows = 1;
      for (size_t i = 0; i < row_meta_.outer_ndim; ++i) {
        row_meta_.shape[i] = merged_shape[i];
        row_meta_.in_strides[i] = merged_in_strides[i];
        row_meta_.out_strides[i] = merged_out_strides[i];
        row_meta_.total_rows *= merged_shape[i];
      }
      return;
    }

    size_t shape_size = ndim_ * sizeof(*d_input_shape_);
    size_t strides_size = ndim_ * sizeof(*d_input_strides_);
    const size_t metadata_size = 2 * (shape_size + strides_size);
    std::vector<std::byte> metadata(metadata_size);

    auto* d_metadata_ = metadata_.Allocate(metadata_size);

    size_t offset = 0;
    d_input_shape_ = reinterpret_cast<Tensor::Size*>(d_metadata_ + offset);
    std::memcpy(metadata.data() + offset, input_shape_.data(), shape_size);
    offset += shape_size;

    d_out_shape_ = reinterpret_cast<Tensor::Size*>(d_metadata_ + offset);
    std::memcpy(metadata.data() + offset, out_shape_.data(), shape_size);
    offset += shape_size;

    d_input_strides_ = reinterpret_cast<Tensor::Stride*>(d_metadata_ + offset);
    std::memcpy(metadata.data() + offset, input_strides_.data(), strides_size);
    offset += strides_size;

    d_out_strides_ = reinterpret_cast<Tensor::Stride*>(d_metadata_ + offset);
    std::memcpy(metadata.data() + offset, out_strides_.data(), strides_size);

    const bool copied =
        Backend::Memcpy(d_metadata_, metadata.data(), metadata_size,
                        Backend::kMemcpyHostToDevice) == Backend::kSuccess;
    if (!copied) throw std::runtime_error("CudaCopy metadata copy failed");
  }

  void operator()(const Tensor input, const bool /*non_blocking*/,
                  Tensor out) const override {
    if (output_size_ == 0 || SameView(input, out)) return;

    auto cuda_stream =
        static_cast<typename Backend::Stream>(stream_ ? stream_ : 0);

    DispatchFunc<AllTypes, List<128, 256, 512, 1024>>(
        {static_cast<int64_t>(out_type_), block_size_},
        [&](auto list_tag) {
          using T = TypeMapType<Backend::kDeviceType, ListGet<0>(list_tag)>;
          constexpr int kBlockSize = ListGet<1>(list_tag);
          T* out_ptr = reinterpret_cast<T*>(out.data());
          const T* in_ptr = reinterpret_cast<const T*>(input.data());

          if (contiguous_fast_) {
            const size_t numel = output_size_;
            if (copy_detail::IsAligned16(in_ptr) &&
                copy_detail::IsAligned16(out_ptr)) {
              constexpr size_t kVecElems = 16 / sizeof(T);
              static_assert(16 % sizeof(T) == 0,
                            "Copy vector path requires an element size "
                            "dividing 16");
              const size_t vecs = numel / kVecElems;
              const size_t work = vecs + (vecs * kVecElems < numel ? 1 : 0);
              dim3 block(
                  std::min<size_t>(static_cast<size_t>(kBlockSize), work));
              dim3 grid(utils::CeilDiv(work, static_cast<size_t>(block.x)));
              CopyKernelContiguousVector<T, kBlockSize>
                  <<<grid, block, 0, cuda_stream>>>(out_ptr, in_ptr, numel);
            } else {
              dim3 block(
                  std::min<size_t>(static_cast<size_t>(kBlockSize), numel));
              dim3 grid(utils::CeilDiv(numel, static_cast<size_t>(block.x)));
              CopyKernelContiguous<T, kBlockSize>
                  <<<grid, block, 0, cuda_stream>>>(out_ptr, in_ptr, numel);
            }
            return;
          }

          if (row_fast_) {
            const CopyRowMeta& meta = row_meta_;
            if (copy_detail::IsRowAligned16<T>(meta, in_ptr, out_ptr)) {
              constexpr size_t kVecElems = 16 / sizeof(T);
              const size_t row_vecs = meta.row_elems / kVecElems;
              size_t cols_per_block;
              size_t rows_per_block;
              size_t col_blocks;
              size_t row_blocks;
              copy_detail::ChooseRowLaunch(
                  row_vecs, meta.total_rows, kBlockSize, cols_per_block,
                  rows_per_block, col_blocks, row_blocks);
              dim3 block =
                  copy_detail::MakeRowBlock(cols_per_block, rows_per_block);
              dim3 grid = copy_detail::MakeRowGrid(col_blocks, row_blocks);
              CopyKernelRowVector<T, kBlockSize>
                  <<<grid, block, 0, cuda_stream>>>(out_ptr, in_ptr, meta,
                                                    row_vecs);
            } else {
              size_t cols_per_block;
              size_t rows_per_block;
              size_t col_blocks;
              size_t row_blocks;
              copy_detail::ChooseRowLaunch(
                  meta.row_elems, meta.total_rows, kBlockSize, cols_per_block,
                  rows_per_block, col_blocks, row_blocks);
              dim3 block =
                  copy_detail::MakeRowBlock(cols_per_block, rows_per_block);
              dim3 grid = copy_detail::MakeRowGrid(col_blocks, row_blocks);
              CopyKernelRowScalar<T, kBlockSize>
                  <<<grid, block, 0, cuda_stream>>>(out_ptr, in_ptr, meta);
            }
            return;
          }

          dim3 block(
              std::min(static_cast<Tensor::Size>(block_size_), output_size_));
          dim3 grid(utils::CeilDiv(output_size_, block.x));
          CopyKernel<T, kBlockSize><<<grid, block, 0, cuda_stream>>>(
              out_ptr, in_ptr, d_out_shape_, d_input_shape_, d_out_strides_,
              d_input_strides_, output_size_, ndim_, is_out_contiguous_,
              is_input_contiguous_);
        },
        "CudaCopy::operator()");
  }

 private:
  const int block_size_ =
      std::min(RuntimeUtils<Backend::kDeviceType>::GetOptimalBlockSize(), 1024);
  CudaDeviceBuffer<Backend> metadata_;

  Tensor::Size* d_input_shape_{nullptr};

  Tensor::Size* d_out_shape_{nullptr};

  Tensor::Stride* d_input_strides_{nullptr};

  Tensor::Stride* d_out_strides_{nullptr};

  bool contiguous_fast_{false};

  bool row_fast_{false};

  CopyRowMeta row_meta_{};
};

}  // namespace infini::ops

#endif
