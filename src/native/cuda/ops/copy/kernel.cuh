#ifndef INFINI_OPS_CUDA_COPY_KERNEL_CUH_
#define INFINI_OPS_CUDA_COPY_KERNEL_CUH_

#include <cstddef>
#include <cstdint>

#include "native/cuda/kernel_commons.cuh"

namespace infini::ops {

// Row layout passed by value to the 2D row kernels: outer dimensions are
// coalesced to at most 7 dims and the innermost (contiguous) dim is row_elems.
struct CopyRowMeta {
  static constexpr size_t kMaxOuterDims = 7;
  size_t row_elems{0};
  size_t total_rows{0};
  size_t outer_ndim{0};
  size_t shape[kMaxOuterDims]{};
  ptrdiff_t in_strides[kMaxOuterDims]{};
  ptrdiff_t out_strides[kMaxOuterDims]{};
};

__device__ __forceinline__ void CopyRowOffsets(size_t row,
                                               const CopyRowMeta& meta,
                                               ptrdiff_t& in_offset,
                                               ptrdiff_t& out_offset) {
  ptrdiff_t in_off = 0;
  ptrdiff_t out_off = 0;
  size_t flat = row;
  for (size_t i = meta.outer_ndim; i-- > 1;) {
    const size_t dim = meta.shape[i];
    const size_t coord = flat % dim;
    flat /= dim;
    in_off += static_cast<ptrdiff_t>(coord) * meta.in_strides[i];
    out_off += static_cast<ptrdiff_t>(coord) * meta.out_strides[i];
  }
  if (meta.outer_ndim > 0) {
    const ptrdiff_t coord = static_cast<ptrdiff_t>(flat);
    in_off += coord * meta.in_strides[0];
    out_off += coord * meta.out_strides[0];
  }
  in_offset = in_off;
  out_offset = out_off;
}

template <typename T, unsigned int block_size>
__global__ void CopyKernel(T* __restrict__ out, const T* __restrict__ input,
                           const size_t* __restrict__ out_shape,
                           const size_t* __restrict__ input_shape,
                           const ptrdiff_t* __restrict__ out_strides,
                           const ptrdiff_t* __restrict__ input_strides,
                           size_t output_size, size_t ndim, bool out_contiguous,
                           bool input_contiguous) {
  size_t idx = blockIdx.x * blockDim.x + threadIdx.x;

  if (idx < output_size) {
    size_t out_idx =
        out_contiguous ? idx : IndexToOffset(idx, ndim, out_shape, out_strides);
    size_t input_idx =
        input_contiguous ? idx
                         : IndexToOffset(idx, ndim, input_shape, input_strides);
    out[out_idx] = input[input_idx];
  }
}

template <typename T, unsigned int block_size>
__global__ void CopyKernelContiguous(T* __restrict__ out,
                                     const T* __restrict__ input,
                                     size_t numel) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < numel) {
    out[idx] = input[idx];
  }
}

template <typename T, unsigned int block_size>
__global__ void CopyKernelContiguousVector(T* __restrict__ out,
                                           const T* __restrict__ input,
                                           size_t numel) {
  constexpr size_t kVecElems = 16 / sizeof(T);
  const size_t vecs = numel / kVecElems;
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < vecs) {
    reinterpret_cast<uint4*>(out)[idx] =
        reinterpret_cast<const uint4*>(input)[idx];
  } else if (idx == vecs) {
    for (size_t i = vecs * kVecElems; i < numel; ++i) {
      out[i] = input[i];
    }
  }
}

template <typename T, unsigned int block_size>
__global__ void CopyKernelRowScalar(T* __restrict__ out,
                                    const T* __restrict__ input,
                                    CopyRowMeta meta) {
  const size_t col = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (col >= meta.row_elems) return;
  const size_t row_stride = static_cast<size_t>(gridDim.y) * blockDim.y;
  for (size_t row = static_cast<size_t>(blockIdx.y) * blockDim.y + threadIdx.y;
       row < meta.total_rows; row += row_stride) {
    ptrdiff_t in_off;
    ptrdiff_t out_off;
    CopyRowOffsets(row, meta, in_off, out_off);
    out[out_off + static_cast<ptrdiff_t>(col)] =
        input[in_off + static_cast<ptrdiff_t>(col)];
  }
}

template <typename T, unsigned int block_size>
__global__ void CopyKernelRowVector(T* __restrict__ out,
                                    const T* __restrict__ input,
                                    CopyRowMeta meta, size_t row_vecs) {
  const size_t col = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (col >= row_vecs) return;
  const size_t row_stride = static_cast<size_t>(gridDim.y) * blockDim.y;
  for (size_t row = static_cast<size_t>(blockIdx.y) * blockDim.y + threadIdx.y;
       row < meta.total_rows; row += row_stride) {
    ptrdiff_t in_off;
    ptrdiff_t out_off;
    CopyRowOffsets(row, meta, in_off, out_off);
    reinterpret_cast<uint4*>(out + out_off)[col] =
        reinterpret_cast<const uint4*>(input + in_off)[col];
  }
}

}  // namespace infini::ops

#endif
