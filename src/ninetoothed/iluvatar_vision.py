"""BI-V150 wave64 kernels using the NineToothed Triton 3.2 AOT driver."""
import triton
import triton.language as tl
from ninetoothed.backends.materializers.triton import build_gpu_aot_module


@triton.jit
def _gelu(X, Y, size, TANH: tl.constexpr):
    i = tl.program_id(0) * 2048 + tl.arange(0, 2048)
    x = tl.load(X + i, i < size, 0.).to(tl.float32)
    if TANH:
        y = x * tl.sigmoid(1.5957691216057308 * (x + 0.044715 * x * x * x))
    else:
        y = x * 0.5 * (1. + tl.erf(x * 0.7071067811865475))
    tl.store(Y + i, y, i < size)


@triton.jit
def _softmax(X, Y, cols):
    row = tl.program_id(0)
    j = tl.arange(0, 2048)
    off = row * cols + j
    x = tl.load(X + off, j < cols, -float("inf")).to(tl.float32)
    p = tl.exp(x - tl.max(x, 0))
    tl.store(Y + off, p / tl.sum(p, 0), j < cols)


@triton.jit
def _patch(X, W, Bias, Y, has_bias):
    # NCHW [B,3,14,14364] -> [B,1152,1,1026]. Fuse patch gather and GEMM.
    b = tl.program_id(2)
    m = tl.program_id(0) * 64 + tl.arange(0, 64)
    n = tl.program_id(1) * 64 + tl.arange(0, 64)
    acc = tl.zeros((64, 64), tl.float32)
    for t in range(19):
        k = t * 32 + tl.arange(0, 32)
        off = (b * 42 + k // 14) * 14364 + k % 14
        x = tl.load(X + m[:, None] * 14 + off[None, :],
                    (m[:, None] < 1026) & (k[None, :] < 588), 0.)
        w = tl.load(W + n[:, None] * 588 + k[None, :], k[None, :] < 588, 0.)
        acc += tl.dot(x, tl.trans(w))
    if has_bias:
        acc += tl.load(Bias + n)[None, :].to(tl.float32)
    tl.store(Y + (b * 1152 + n[None, :]) * 1026 + m[:, None], acc, m[:, None] < 1026)


def build_vision(output_dir, op):
    if op == "convolution":
        fn = _patch
        signature = dict.fromkeys(("X", "W", "Bias", "Y"), "*bf16")
        signature.update(has_bias="i32")
        params = "const void* x, const void* w, const void* bias, void* y, int batch"
        args = "&x, &w, &bias, &y, &has_bias"
        setup = "int has_bias = bias != nullptr;"
        grid = "17, 18, batch"
        configs = [("true", {})]
    elif op == "gelu":
        fn = _gelu
        signature = dict(X="*bf16", Y="*bf16", size="i32", TANH="constexpr")
        params = "const void* x, void* y, int size, bool tanh_mode"
        args, setup, grid = "&x, &y, &size", "", "(size + 2047) / 2048, 1, 1"
        configs = [("tanh_mode", {"TANH": True}), ("!tanh_mode", {"TANH": False})]
    else:
        fn = _softmax
        signature = dict(X="*bf16", Y="*bf16", cols="i32")
        params = "const void* x, void* y, int rows, int cols"
        args, setup, grid = "&x, &y, &cols", "", "rows, 1, 1"
        configs = [("true", {})]
    decl = f"int launch_iluvatar_{op}(void* stream, {params})"
    launch = decl + """ {{
  int index = -1;
{dispatch_cases}
  """ + setup + """
  void* args[] = {{""" + args + """}};
  return LaunchVariant(index, stream, """ + grid + """, args, sizeof(args)/sizeof(args[0]));
}}"""
    build_gpu_aot_module(
        output_dir=output_dir, op_name=op, header_code="#pragma once\n" + decl + ";\n",
        stub_cpp_code="", kernel_fn=fn, launch_fn_code=launch,
        variants=[dict(signature=signature, constants=c, dispatch_cond=cond,
                       dispatch_var="index", num_warps=1 if op == "softmax" else 4,
                       num_stages=2) for cond, c in configs],
    )
