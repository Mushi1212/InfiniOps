#ifndef INFINI_OPS_ASCEND_CONVOLUTION_KERNEL_H_
#define INFINI_OPS_ASCEND_CONVOLUTION_KERNEL_H_

#include <cstdint>
#include <optional>
#include <vector>

#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#include "aclnnop/aclnn_convolution.h"
#include "base/convolution.h"
#include "native/ascend/common.h"
#include "native/ascend/error_.h"
#include "native/ascend/workspace_pool_.h"
#include "operator.h"

namespace infini::ops {

template <>
class Operator<Convolution, Device::Type::kAscend> : public Convolution {
 public:
  Operator(const Tensor input, const Tensor weight, std::optional<Tensor> bias,
           const std::vector<int64_t> stride,
           const std::vector<int64_t> padding,
           const std::vector<int64_t> dilation, const bool transposed,
           const std::vector<int64_t> output_padding, const int64_t groups,
           Tensor out)
      : Convolution(input, weight, bias, stride, padding, dilation, transposed,
                    output_padding, groups, out) {}

  void operator()(const Tensor input, const Tensor weight,
                  std::optional<Tensor> bias, const std::vector<int64_t> stride,
                  const std::vector<int64_t> padding,
                  const std::vector<int64_t> dilation, const bool transposed,
                  const std::vector<int64_t> output_padding,
                  const int64_t groups, Tensor out) const override {
    if (out.numel() == 0) return;
    auto stream = static_cast<aclrtStream>(stream_);
    aclFormat fmt = ACL_FORMAT_NCHW;
    if (input.ndim() == 3)
      fmt = ACL_FORMAT_NCL;
    else if (input.ndim() == 5)
      fmt = ACL_FORMAT_NCDHW;

    auto make_tensor = [](const Tensor& t, aclFormat f) -> aclTensor* {
      std::vector<int64_t> shape(t.shape().begin(), t.shape().end());
      std::vector<int64_t> strides(t.strides().begin(), t.strides().end());
      int64_t storage_elems = 1;
      for (size_t i = 0; i < shape.size(); ++i) {
        if (shape[i] == 0) {
          storage_elems = 0;
          break;
        }
        if (strides[i] > 0 && shape[i] > 1) {
          storage_elems += (shape[i] - 1) * strides[i];
        }
      }
      std::vector<int64_t> storage_shape = {storage_elems};
      return aclCreateTensor(shape.data(), static_cast<int64_t>(shape.size()),
                             ascend::ToAclDtype(t.dtype()), strides.data(), 0,
                             f, storage_shape.data(),
                             static_cast<int64_t>(storage_shape.size()),
                             const_cast<void*>(t.data()));
    };

    aclTensor* t_in = make_tensor(input, fmt);
    aclTensor* t_w = make_tensor(weight, fmt);
    aclTensor* t_b =
        bias.has_value() ? make_tensor(*bias, ACL_FORMAT_ND) : nullptr;
    aclTensor* t_out = make_tensor(out, fmt);

    aclIntArray* a_stride = aclCreateIntArray(stride.data(), stride.size());
    aclIntArray* a_pad = aclCreateIntArray(padding.data(), padding.size());
    aclIntArray* a_dil = aclCreateIntArray(dilation.data(), dilation.size());
    aclIntArray* a_opad =
        aclCreateIntArray(output_padding.data(), output_padding.size());

    uint64_t ws_size = 0;
    aclOpExecutor* executor = nullptr;
    int8_t cube_math_type = 1;
    ascend::CheckAcl(
        aclnnConvolutionGetWorkspaceSize(t_in, t_w, t_b, a_stride, a_pad, a_dil,
                                         transposed, a_opad, groups, t_out,
                                         cube_math_type, &ws_size, &executor),
        "Convolution workspace query");
    auto& arena = ascend::GetWorkspacePool().Ensure(stream, ws_size, "conv");
    ascend::CheckAcl(aclnnConvolution(arena.buf, ws_size, executor, stream),
                     "Convolution execution");

    aclDestroyIntArray(a_stride);
    aclDestroyIntArray(a_pad);
    aclDestroyIntArray(a_dil);
    aclDestroyIntArray(a_opad);
    aclDestroyTensor(t_in);
    aclDestroyTensor(t_w);
    if (t_b) aclDestroyTensor(t_b);
    aclDestroyTensor(t_out);
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_ASCEND_CONVOLUTION_KERNEL_H_
