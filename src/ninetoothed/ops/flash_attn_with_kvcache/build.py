import pathlib
try:
    import torch  # noqa: F401
    import torch_npu  # noqa: F401
except Exception:
    pass
import triton
import triton.language as tl


@triton.jit
def _nt_flash_decode_kernel(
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
    has_block_table,
    scale,
    D: tl.constexpr,
    BLOCK_N: tl.constexpr,
    OUT_IS_FP16: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // H
    h = pid % H
    h_kv = h // ngroup
    seqlen = tl.load(Seqlens_ptr + b)
    block_idx = tl.load(BlockTable_ptr + b) if has_block_table != 0 else b

    offs_d = tl.arange(0, D)
    q = tl.load(Q_ptr + b * stride_qb + h * stride_qh + offs_d).to(tl.float32)

    m_i = -float("inf")
    l_i = 0.0
    acc = tl.zeros([D], dtype=tl.float32)

    k_base = K_ptr + block_idx * stride_kb + h_kv * stride_kh
    v_base = V_ptr + block_idx * stride_vb + h_kv * stride_vh

    for start_n in range(0, seqlen, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        mask_n = offs_n < seqlen
        k = tl.load(
            k_base + offs_n[:, None] * stride_ks + offs_d[None, :],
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
            v_base + offs_n[:, None] * stride_vs + offs_d[None, :],
            mask=mask_n[:, None],
            other=0.0,
        ).to(tl.float32)
        acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
        m_i = m_new

    out_f32 = acc / l_i
    out = out_f32.to(tl.float16) if OUT_IS_FP16 else out_f32.to(tl.bfloat16)
    tl.store(Out_ptr + b * stride_ob + h * stride_oh + offs_d, out)


def _format_c_bytes(data: bytes) -> str:
    hex_bytes = [f"0x{b:02x}" for b in data]
    lines = []
    for i in range(0, len(hex_bytes), 16):
        lines.append("    " + ", ".join(hex_bytes[i : i + 16]) + ",")
    return "\n".join(lines)


def build(output_dir):
    out_dir = pathlib.Path(output_dir) / "flash_attn_with_kvcache"
    out_dir.mkdir(parents=True, exist_ok=True)

    target = triton.runtime.driver.active.get_current_target()
    backend = getattr(target, "backend", "cuda")

    header_path = out_dir / "infini_ops_ninetoothed_flash_attn_with_kvcache.h"
    cpp_path = out_dir / "infini_ops_ninetoothed_flash_attn_with_kvcache.cpp"

    header_path.write_text(
        """#ifndef INFINI_OPS_NINETOOTHED_FLASH_ATTN_WITH_KVCACHE_GEN_H_
#define INFINI_OPS_NINETOOTHED_FLASH_ATTN_WITH_KVCACHE_GEN_H_

#include <cstdint>

extern "C" int launch_infini_ops_ninetoothed_flash_attn_with_kvcache(
    void* stream, const void* q, const void* k_cache, const void* v_cache,
    void* out, const void* seqlens, const void* block_table,
    int32_t B, int32_t H, int32_t H_KV, int32_t D, int32_t dtype_code,
    int32_t stride_qb, int32_t stride_qh,
    int32_t stride_kb, int32_t stride_ks, int32_t stride_kh,
    int32_t stride_vb, int32_t stride_vs, int32_t stride_vh,
    int32_t stride_ob, int32_t stride_oh,
    float scale, int32_t has_block_table);

#endif
"""
    )

    if backend != "npu":
        cpp_path.write_text(
            """#include "flash_attn_with_kvcache/infini_ops_ninetoothed_flash_attn_with_kvcache.h"
extern "C" int launch_infini_ops_ninetoothed_flash_attn_with_kvcache(
    void*, const void*, const void*, const void*, void*, const void*,
    const void*, int32_t, int32_t, int32_t, int32_t, int32_t,
    int32_t, int32_t, int32_t, int32_t, int32_t,
    int32_t, int32_t, int32_t, int32_t, int32_t, float, int32_t) {
  return -1;
}
"""
        )
        return

    variants = [
        (0, "*fp16", True, 64, 64),
        (0, "*fp16", True, 128, 64),
        (1, "*bf16", False, 64, 64),
        (1, "*bf16", False, 128, 64),
    ]

    bin_decls = []
    reg_entries = []
    dispatch_cases = []

    for idx, (dtype_code, ptr_ty, out_is_fp16, head_dim, block_n) in enumerate(variants):
        src = triton.compiler.ASTSource(
            fn=_nt_flash_decode_kernel,
            signature={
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
                "has_block_table": "i32",
                "scale": "fp32",
                "D": "constexpr",
                "BLOCK_N": "constexpr",
                "OUT_IS_FP16": "constexpr",
            },
            constants={"D": head_dim, "BLOCK_N": block_n, "OUT_IS_FP16": out_is_fp16},
        )
        cc = triton.compile(src)
        npubin = cc.asm["npubin"]
        md = cc.metadata._asdict()
        kname = md["kernel_name"]
        magic = (
            "RT_DEV_BINARY_MAGIC_ELF_AIVEC"
            if md.get("mix_mode") == "aiv"
            else "RT_DEV_BINARY_MAGIC_ELF"
        )

        bin_decls.append(
            f"static const unsigned char kBin_{idx}[] = {{\n{_format_c_bytes(npubin)}\n}};\n"
            f"static size_t kStub_{idx} = 0;\n"
        )
        reg_entries.append(
            f'  RegisterVariant({idx}, kBin_{idx}, sizeof(kBin_{idx}), {magic}, "{kname}", "nt_fa_kv_stub_{idx}", &kStub_{idx});'
        )
        dispatch_cases.append(
            f"  if (dtype_code == {dtype_code} && D == {head_dim}) stub = &kStub_{idx};"
        )

    cpp_src = f'''#include "flash_attn_with_kvcache/infini_ops_ninetoothed_flash_attn_with_kvcache.h"

#include <cstddef>
#include <cstdint>
#include <mutex>

extern "C" {{
typedef int32_t rtError_t;
typedef void* rtStream_t;
typedef struct {{
  uint32_t magic;
  uint32_t version;
  const void* data;
  uint64_t length;
}} rtDevBinary_t;
constexpr uint32_t RT_DEV_BINARY_MAGIC_ELF = 0x43554245U;
constexpr uint32_t RT_DEV_BINARY_MAGIC_ELF_AIVEC = 0x41415246U;
rtError_t rtDevBinaryRegister(const rtDevBinary_t* bin, void** handle);
rtError_t rtFunctionRegister(void* binHandle, const void* stubFunc,
                             const char* stubName, const void* devFunc,
                             uint32_t funcMode);
rtError_t rtGetC2cCtrlAddr(uint64_t* addr, uint32_t* len);
rtError_t rtKernelLaunch(const void* stubFunc, uint32_t blockDim, void* args,
                         uint32_t argsSize, void* smDesc, rtStream_t stm);
}}

namespace {{

{"".join(bin_decls)}
static void* kDevBinHandles[4] = {{nullptr, nullptr, nullptr, nullptr}};
static std::once_flag kInitOnce;

static void RegisterVariant(int idx, const unsigned char* data, size_t len,
                            uint32_t magic, const char* kname,
                            const char* stub_name, void* stub_ptr) {{
  rtDevBinary_t devbin{{magic, 0, data, len}};
  if (rtDevBinaryRegister(&devbin, &kDevBinHandles[idx]) == 0) {{
    rtFunctionRegister(kDevBinHandles[idx], stub_ptr, stub_name,
                       const_cast<char*>(kname), 0);
  }}
}}

static void EnsureRegistered() {{
  std::call_once(kInitOnce, []() {{
{chr(10).join(reg_entries)}
  }});
}}

}}  // namespace

extern "C" int launch_infini_ops_ninetoothed_flash_attn_with_kvcache(
    void* stream, const void* q, const void* k_cache, const void* v_cache,
    void* out, const void* seqlens, const void* block_table,
    int32_t B, int32_t H, int32_t H_KV, int32_t D, int32_t dtype_code,
    int32_t stride_qb, int32_t stride_qh,
    int32_t stride_kb, int32_t stride_ks, int32_t stride_kh,
    int32_t stride_vb, int32_t stride_vs, int32_t stride_vh,
    int32_t stride_ob, int32_t stride_oh,
    float scale, int32_t has_block_table) {{
  EnsureRegistered();
  const void* stub = nullptr;
{chr(10).join(dispatch_cases)}
  if (!stub) return -1;

  void* ffts_addr = nullptr;
  uint32_t ffts_len = 0;
  if (rtGetC2cCtrlAddr(reinterpret_cast<uint64_t*>(&ffts_addr), &ffts_len) != 0) {{
    return -2;
  }}

  const int32_t grid_x = B * H;
  const int32_t ngroup = H / H_KV;

  struct __attribute__((packed)) Args {{
    void* ffts_addr __attribute__((aligned(8)));
    void* syncBlockLock __attribute__((aligned(8)));
    void* workspace_addr __attribute__((aligned(8)));
    const void* Q_ptr __attribute__((aligned(8)));
    const void* K_ptr __attribute__((aligned(8)));
    const void* V_ptr __attribute__((aligned(8)));
    void* Out_ptr __attribute__((aligned(8)));
    const void* Seqlens_ptr __attribute__((aligned(8)));
    const void* BlockTable_ptr __attribute__((aligned(8)));
    int32_t stride_qb __attribute__((aligned(4)));
    int32_t stride_qh __attribute__((aligned(4)));
    int32_t stride_kb __attribute__((aligned(4)));
    int32_t stride_ks __attribute__((aligned(4)));
    int32_t stride_kh __attribute__((aligned(4)));
    int32_t stride_vb __attribute__((aligned(4)));
    int32_t stride_vs __attribute__((aligned(4)));
    int32_t stride_vh __attribute__((aligned(4)));
    int32_t stride_ob __attribute__((aligned(4)));
    int32_t stride_oh __attribute__((aligned(4)));
    int32_t H __attribute__((aligned(4)));
    int32_t ngroup __attribute__((aligned(4)));
    int32_t has_block_table __attribute__((aligned(4)));
    float scale __attribute__((aligned(4)));
    int32_t gridX __attribute__((aligned(4)));
    int32_t gridY __attribute__((aligned(4)));
    int32_t gridZ __attribute__((aligned(4)));
  }};

  Args args{{
      ffts_addr, nullptr, nullptr,
      q, k_cache, v_cache, out, seqlens,
      block_table ? block_table : seqlens,
      stride_qb, stride_qh,
      stride_kb, stride_ks, stride_kh,
      stride_vb, stride_vs, stride_vh,
      stride_ob, stride_oh,
      H, ngroup, has_block_table, scale,
      grid_x, 1, 1}};

  return rtKernelLaunch(stub, static_cast<uint32_t>(grid_x), &args,
                        sizeof(args), nullptr, static_cast<rtStream_t>(stream));
}}
'''
    cpp_path.write_text(cpp_src)
