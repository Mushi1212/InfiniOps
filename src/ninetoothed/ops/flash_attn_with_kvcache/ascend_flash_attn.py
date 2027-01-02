"""Ascend AOT kernels and launchers for attention with a KV cache."""

import triton
import triton.language as tl
from ninetoothed.backends.materializers.triton import build_ascend_aot_module


@triton.jit
def _nt_ascend_paged_decode_1h(
    Q_ptr,
    K_ptr,
    V_ptr,
    Out_ptr,
    Seqlens_ptr,
    BlockTable_ptr,
    stride_qb,
    stride_qh,
    stride_kb,
    stride_ks,
    stride_kh,
    stride_vb,
    stride_vs,
    stride_vh,
    stride_ob,
    stride_oh,
    H,
    ngroup,
    stride_bt_b,
    page_size,
    scale,
    D: tl.constexpr,
    BLOCK_N: tl.constexpr,
    OUT_IS_FP16: tl.constexpr,
    HAS_BT: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // H
    h = pid % H
    h_kv = h // ngroup
    seqlen = tl.load(Seqlens_ptr + b)
    offs_d = tl.arange(0, D)

    if seqlen <= 0:
        z = tl.zeros([D], dtype=tl.float16 if OUT_IS_FP16 else tl.bfloat16)
        tl.store(Out_ptr + b * stride_ob + h * stride_oh + offs_d, z)

        return

    q = tl.load(Q_ptr + b * stride_qb + h * stride_qh + offs_d).to(tl.float32)

    m_i = -float("inf")
    l_i = 0.0
    acc = tl.zeros([D], dtype=tl.float32)

    for start_n in range(0, seqlen, BLOCK_N):
        if HAS_BT:
            lpage = start_n // page_size
            in_page = start_n % page_size
            pblk = tl.load(BlockTable_ptr + b * stride_bt_b + lpage)
        else:
            pblk = b
            in_page = start_n

        offs_n = in_page + tl.arange(0, BLOCK_N)
        mask_n = (start_n + tl.arange(0, BLOCK_N)) < seqlen
        k = tl.load(
            K_ptr
            + pblk * stride_kb
            + offs_n[:, None] * stride_ks
            + h_kv * stride_kh
            + offs_d[None, :],
            mask=mask_n[:, None],
            other=0.0,
        ).to(tl.float32)
        scores = tl.sum(k * q[None, :], axis=1) * scale
        scores = tl.where(mask_n, scores, -float("inf"))
        m_ij = tl.max(scores, axis=0)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(scores - m_new)
        l_i = l_i * alpha + tl.sum(p, axis=0)
        v = tl.load(
            V_ptr
            + pblk * stride_vb
            + offs_n[:, None] * stride_vs
            + h_kv * stride_vh
            + offs_d[None, :],
            mask=mask_n[:, None],
            other=0.0,
        ).to(tl.float32)
        acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
        m_i = m_new

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    out_f32 = acc * inv_l
    out = out_f32.to(tl.float16) if OUT_IS_FP16 else out_f32.to(tl.bfloat16)
    tl.store(Out_ptr + b * stride_ob + h * stride_oh + offs_d, out)


_ASCEND_EXTRA_PREAMBLE = """
#include <acl/acl_rt.h>

struct AscendFlashDecodeArgs {
  void* ffts_addr;
  void* sync_lock;
  void* workspace;
  void* Q_ptr;
  void* K_ptr;
  void* V_ptr;
  void* Out_ptr;
  void* Seqlens_ptr;
  void* BlockTable_ptr;
  int32_t stride_qb;
  int32_t stride_qh;
  int32_t stride_kb;
  int32_t stride_ks;
  int32_t stride_kh;
  int32_t stride_vb;
  int32_t stride_vs;
  int32_t stride_vh;
  int32_t stride_ob;
  int32_t stride_oh;
  int32_t H;
  int32_t ngroup;
  int32_t stride_bt_b;
  int32_t page_size;
  float scale;
  int32_t grid_x;
  int32_t grid_y;
  int32_t grid_z;
  void* debug_ptr;
};
"""

_ASCEND_LAUNCH_FN_CODE = """extern "C" int launch_infini_ops_ninetoothed_flash_attn_with_kvcache(
    void* stream, const void* q_ptr, const void* k_ptr, const void* v_ptr,
    void* out_ptr, const void* seqlens_ptr, const void* block_table_ptr,
    void* workspace_ptr, uint64_t workspace_bytes,
    int32_t B, int32_t H, int32_t H_KV, int32_t D, int32_t dtype_code,
    int32_t stride_qb, int32_t stride_qh, int32_t stride_kb, int32_t stride_ks,
    int32_t stride_kh, int32_t stride_vb, int32_t stride_vs, int32_t stride_vh,
    int32_t stride_ob, int32_t stride_oh, float scale, int32_t has_block_table,
    int32_t stride_bt_b, int32_t page_size) {{
  (void)workspace_bytes;
  if (B <= 0 || H <= 0 || H_KV <= 0 || (H % H_KV) != 0) {{
    return 1;
  }}
  EnsureRegistered();
  const void* stub = nullptr;
{dispatch_cases}
  if (stub == nullptr) {{
    return 1;
  }}
  uint64_t ffts_addr = 0;
  uint32_t ffts_len = 0;
  (void)rtGetC2cCtrlAddr(&ffts_addr, &ffts_len);

  const uint32_t grid_x = static_cast<uint32_t>(B * H);
  AscendFlashDecodeArgs args{{}};
  args.ffts_addr = reinterpret_cast<void*>(ffts_addr);
  args.sync_lock = nullptr;
  args.workspace = workspace_ptr;
  args.Q_ptr = const_cast<void*>(q_ptr);
  args.K_ptr = const_cast<void*>(k_ptr);
  args.V_ptr = const_cast<void*>(v_ptr);
  args.Out_ptr = out_ptr;
  args.Seqlens_ptr = const_cast<void*>(seqlens_ptr);
  args.BlockTable_ptr = const_cast<void*>(block_table_ptr ? block_table_ptr : seqlens_ptr);
  args.stride_qb = stride_qb;
  args.stride_qh = stride_qh;
  args.stride_kb = stride_kb;
  args.stride_ks = stride_ks;
  args.stride_kh = stride_kh;
  args.stride_vb = stride_vb;
  args.stride_vs = stride_vs;
  args.stride_vh = stride_vh;
  args.stride_ob = stride_ob;
  args.stride_oh = stride_oh;
  args.H = H;
  args.ngroup = H / H_KV;
  args.stride_bt_b = stride_bt_b;
  args.page_size = page_size;
  args.scale = scale;
  args.grid_x = static_cast<int32_t>(grid_x);
  args.grid_y = 1;
  args.grid_z = 1;
  args.debug_ptr = nullptr;
  static const uint32_t kNumAiv = []() -> uint32_t {{
    int32_t dev_id = 0;
    if (aclrtGetDevice(&dev_id) == ACL_SUCCESS) {{
      int64_t val = 0;
      if (aclrtGetDeviceInfo(static_cast<uint32_t>(dev_id), ACL_DEV_ATTR_VECTOR_CORE_NUM, &val) == ACL_SUCCESS && val > 0) {{
        return static_cast<uint32_t>(val);
      }}
    }}
    return 48u;
  }}();
  const uint32_t block_dim = (grid_x < kNumAiv) ? grid_x : kNumAiv;
  rtError_t err = rtKernelLaunch(stub, block_dim, &args, sizeof(args), nullptr, stream);
  return (err == 0) ? 0 : static_cast<int>(err);
}}"""


@triton.jit
def _nt_ascend_vision_fa(
    Q,
    K,
    V,
    out,
    B,
    S,
    H,
    D,
    qb,
    qs,
    qh,
    kb,
    ks,
    kh,
    vb,
    vs,
    vh,
    scale,
    PACKED: tl.constexpr,
):
    M: tl.constexpr = 128
    N: tl.constexpr = 128
    P: tl.constexpr = 128
    # Fold the SigLIP packed projection strides and tail masks at compile time.

    if PACKED:
        S = 1026
        H = 16
        D = 72
        qb, kb, vb = 3545856, 3545856, 3545856
        qs, ks, vs = 3456, 3456, 3456
        qh, kh, vh = 72, 72, 72

    for t in range(tl.program_id(0), B * H * tl.cdiv(S, M), tl.num_programs(0)):
        bh = t // tl.cdiv(S, M)
        b = bh // H
        h = bh % H
        i = t % tl.cdiv(S, M) * M + tl.arange(0, M)
        d = tl.arange(0, P)
        q = tl.load(
            Q + b * qb + h * qh + i[:, None] * qs + d[None, :],
            (i[:, None] < S) & (d[None, :] < D),
            0.0,
        )
        mx = tl.full((M,), -float("inf"), tl.float32)
        den = tl.zeros((M,), tl.float32)
        acc = tl.zeros((M, P), tl.float32)

        for j in range(0, tl.cdiv(S, N)):
            n = j * N + tl.arange(0, N)
            valid = (n[:, None] < S) & (d[None, :] < D)
            k = tl.load(K + b * kb + h * kh + n[:, None] * ks + d[None, :], valid, 0.0)
            v = tl.load(V + b * vb + h * vh + n[:, None] * vs + d[None, :], valid, 0.0)
            x = tl.dot(q, tl.trans(k)) * scale
            x = tl.where(n[None, :] < S, x, -float("inf"))
            new = tl.maximum(mx, tl.max(x, 1))
            p = tl.exp(x - new[:, None])
            a = tl.exp(mx - new)
            den = den * a + tl.sum(p, 1)
            acc = acc * a[:, None] + tl.dot(p.to(tl.bfloat16), v)
            mx = new

        tl.store(
            out + ((b * S + i[:, None]) * H + h) * D + d[None, :],
            acc / den[:, None],
            (i[:, None] < S) & (d[None, :] < D),
        )


_VISION_HEADER = """
#pragma once
#include <cstdint>

uint64_t vision_fa_workspace();
int launch_vision_fa(void* stream, const void* q, const void* k, const void* v,
                     void* out, void* workspace, int32_t B, int32_t S,
                     int32_t H, int32_t D, const int32_t* strides, float scale);
"""

_VISION_WS = """
uint64_t vision_fa_workspace() {{
  return 24 * (kWsPerBlock_0 > kWsPerBlock_1 ? kWsPerBlock_0 : kWsPerBlock_1);
}}
"""

_VISION_LAUNCH = """
int launch_vision_fa(void* stream, const void* q, const void* k, const void* v,
                     void* out, void* workspace, int32_t B, int32_t S,
                     int32_t H, int32_t D, const int32_t* strides, float scale) {{
  // AUTO_MAP uses at most 24 Cube cores on 910B2. Each handles multiple tiles.
  constexpr int32_t grid = 24;
  bool packed = S == 1026 && H == 16 && D == 72;
  for (int i = 0; i < 9; i += 3)
    packed &= strides[i] == 3545856 && strides[i+1] == 3456 && strides[i+2] == 72;
  EnsureRegistered();
  const void* stub = nullptr;
{dispatch_cases}
  uint64_t addr = 0;
  uint32_t len = 0;
  if (rtGetC2cCtrlAddr(&addr, &len) != 0) return 1;
  struct Args {{
    uint64_t ffts;
    void *lock, *workspace;
    const void *q, *k, *v;
    void* out;
    int32_t b, s, h, d, strides[9];
    float scale;
    int32_t x, y, z;
    void* debug;
  }} args{{addr, nullptr, workspace, q, k, v, out, B, S, H, D, {{}},
          scale, grid, 1, 1, nullptr}};
  for (int i = 0; i < 9; ++i) args.strides[i] = strides[i];
  return rtKernelLaunch(stub, grid, &args, sizeof(args), nullptr, stream);
}}
"""


def _build_vision_fa(output_dir):
    signature = dict.fromkeys(("Q", "K", "V", "out"), "*bf16")
    signature.update(dict.fromkeys("B S H D qb qs qh kb ks kh vb vs vh".split(), "i32"))
    signature.update(scale="fp32", PACKED="constexpr")
    build_ascend_aot_module(
        output_dir=output_dir,
        op_name="ascend_vision_fa",
        header_code=_VISION_HEADER,
        stub_cpp_code="",
        kernel_fn=_nt_ascend_vision_fa,
        variants=[
            dict(
                signature=signature,
                constants={"PACKED": packed},
                dispatch_cond="packed" if packed else "!packed",
            )
            for packed in (True, False)
        ],
        extra_cpp_preamble="",
        workspace_fn_code=_VISION_WS,
        launch_fn_code=_VISION_LAUNCH,
    )


def build_ascend(output_dir, header_code, stub_cpp_code):
    """Build dense vision and paged decode kernels for Ascend."""
    _build_vision_fa(output_dir)
    ascend_variants = []

    for dtype_code, ptr_ty, out_fp16 in ((0, "*fp16", True), (1, "*bf16", False)):
        for d_val in (64, 128):
            for has_bt_int, has_bt_bool in ((0, False), (1, True)):
                ascend_variants.append(
                    {
                        "dispatch_cond": f"dtype_code == {dtype_code} && D == {d_val} && has_block_table == {has_bt_int}",
                        "signature": {
                            "Q_ptr": ptr_ty,
                            "K_ptr": ptr_ty,
                            "V_ptr": ptr_ty,
                            "Out_ptr": ptr_ty,
                            "Seqlens_ptr": "*i32",
                            "BlockTable_ptr": "*i32",
                            "stride_qb": "i32",
                            "stride_qh": "i32",
                            "stride_kb": "i32",
                            "stride_ks": "i32",
                            "stride_kh": "i32",
                            "stride_vb": "i32",
                            "stride_vs": "i32",
                            "stride_vh": "i32",
                            "stride_ob": "i32",
                            "stride_oh": "i32",
                            "H": "i32",
                            "ngroup": "i32",
                            "stride_bt_b": "i32",
                            "page_size": "i32",
                            "scale": "fp32",
                            "D": "constexpr",
                            "BLOCK_N": "constexpr",
                            "OUT_IS_FP16": "constexpr",
                            "HAS_BT": "constexpr",
                        },
                        "constants": {
                            "D": d_val,
                            "BLOCK_N": 128,
                            "OUT_IS_FP16": out_fp16,
                            "HAS_BT": has_bt_bool,
                        },
                    }
                )

    build_ascend_aot_module(
        output_dir=output_dir,
        op_name="flash_attn_with_kvcache",
        header_code=header_code,
        stub_cpp_code=stub_cpp_code,
        kernel_fn=_nt_ascend_paged_decode_1h,
        variants=ascend_variants,
        extra_cpp_preamble=_ASCEND_EXTRA_PREAMBLE,
        workspace_fn_code="",
        launch_fn_code=_ASCEND_LAUNCH_FN_CODE,
    )
