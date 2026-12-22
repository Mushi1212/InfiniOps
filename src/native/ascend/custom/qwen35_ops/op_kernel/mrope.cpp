#include "kernel_operator.h"

namespace {
using namespace AscendC;
constexpr int32_t kPairs = 128;

struct Rotary {
  int64_t tokens, nq, nk, head, rot, st, sh, sw;
  int64_t qs, ks, qos, kos, cs, ss, pa, pt, table_len;
  int32_t interleaved, i64;

  __aicore__ inline int64_t Axis(int64_t i) const {
    if (!interleaved) return i < st ? 0 : (i < st + sh ? 1 : 2);
    if (i % 3 == 1 && i < sh * 3) return 1;
    if (i % 3 == 2 && i < sw * 3) return 2;
    return 0;
  }

  __aicore__ inline int64_t Position(GM_ADDR p, int64_t t, int64_t axis) const {
    const int64_t off = t * pt + axis * pa;
    const int64_t raw = i64 ? ((__gm__ int64_t*)p)[off]
                            : ((__gm__ int32_t*)p)[off];
    return raw >= 0 && raw < table_len ? raw : 0;
  }
};

template <typename T>
__aicore__ inline void Read(GlobalTensor<T>& src, int64_t off,
                            LocalTensor<float> dst, LocalTensor<T> raw,
                            DataCopyExtParams params, int32_t n) {
  if constexpr (sizeof(T) == 4) raw = dst;
  DataCopyPadExtParams<T> pad{};
  DataCopyPad(raw, src[off], params, pad);
  PipeBarrier<PIPE_ALL>();
  if constexpr (sizeof(T) == 2) {
    Cast(dst, raw, RoundMode::CAST_NONE, n);
    PipeBarrier<PIPE_ALL>();
  }
}

template <typename T>
__aicore__ inline void Table(GM_ADDR table, int64_t stride, const int64_t* pos,
                             const Rotary& r, int64_t i, LocalTensor<float> dst,
                             LocalTensor<T> raw, DataCopyExtParams params,
                             int32_t n) {
  if (pos[0] == pos[1] && pos[0] == pos[2]) {
    GlobalTensor<T> src;
    src.SetGlobalBuffer((__gm__ T*)table + pos[0] * stride);
    Read(src, i, dst, raw, params, n);
    return;
  }
  if constexpr (sizeof(T) == 4) raw = dst;
  for (int32_t j = 0; j < n; ++j) {
    const int64_t row = pos[r.Axis(i + j)];
    raw.SetValue(j, ((__gm__ T*)table)[row * stride + i + j]);
  }
  PipeBarrier<PIPE_ALL>();
  if constexpr (sizeof(T) == 2) {
    Cast(dst, raw, RoundMode::CAST_NONE, n);
    PipeBarrier<PIPE_ALL>();
  }
}

template <typename T>
__aicore__ inline void Write(GlobalTensor<T>& dst, int64_t off,
                             LocalTensor<float> src, LocalTensor<T> raw,
                             DataCopyExtParams params, int32_t n) {
  if constexpr (sizeof(T) == 2) {
    Cast(raw, src, RoundMode::CAST_RINT, n);
    PipeBarrier<PIPE_ALL>();
    DataCopyPad(dst[off], raw, params);
  } else {
    DataCopyPad(dst[off], src, params);
  }
  PipeBarrier<PIPE_ALL>();
}

template <typename T>
__aicore__ inline void Rotate(GM_ADDR q, GM_ADDR k, GM_ADDR cos_table,
                              GM_ADDR sin_table, GM_ADDR p, GM_ADDR qo,
                              GM_ADDR ko, const Rotary& r) {
  TPipe pipe;
  TBuf<TPosition::VECIN> work, staging;
  pipe.InitBuffer(work, 7 * kPairs * sizeof(float));
  pipe.InitBuffer(staging, kPairs * sizeof(T));
  auto raw = staging.Get<T>();
  auto x = work.Get<float>();
  auto y = x[kPairs];
  auto c = x[2 * kPairs];
  auto s = x[3 * kPairs];
  auto rx = x[4 * kPairs];
  auto ry = x[5 * kPairs];
  auto tmp = x[6 * kPairs];
  DataCopyPadExtParams<T> pad{};
  const int64_t pairs = r.rot / 2;
  const int64_t heads = r.nq + r.nk;
  for (int64_t job = GetBlockIdx(); job < r.tokens * heads; job += GetBlockNum()) {
    const int64_t t = job / heads;
    const int64_t h = job % heads;
    const bool query = h < r.nq;
    const int64_t base = (query ? h : h - r.nq) * r.head;
    const int64_t is = query ? r.qs : r.ks;
    const int64_t os = query ? r.qos : r.kos;
    GM_ADDR in = query ? q : k;
    GM_ADDR out = query ? qo : ko;
    GlobalTensor<T> src, dst;
    src.SetGlobalBuffer((__gm__ T*)in + t * is + base);
    dst.SetGlobalBuffer((__gm__ T*)out + t * os + base);

    int64_t pos[3];
    if (pairs) {
      for (int32_t axis = 0; axis < 3; ++axis)
        pos[axis] = r.Position(p, t, axis);
    }
    for (int64_t i = 0; i < pairs; i += kPairs) {
      const int32_t n = pairs - i < kPairs ? pairs - i : kPairs;
      DataCopyExtParams params{1, static_cast<uint32_t>(n * sizeof(T)), 0, 0, 0};
      // Stage both halves before committing either result for in-place RoPE.
      Read(src, i, x, raw, params, n);
      Read(src, i + pairs, y, raw, params, n);
      Table(cos_table, r.cs, pos, r, i, c, raw, params, n);
      Table(sin_table, r.ss, pos, r, i, s, raw, params, n);

      Mul(rx, x, c, n);
      Mul(ry, y, c, n);
      Mul(tmp, y, s, n);
      PipeBarrier<PIPE_V>();
      Sub(rx, rx, tmp, n);
      PipeBarrier<PIPE_V>();
      Mul(tmp, x, s, n);
      PipeBarrier<PIPE_V>();
      Add(ry, ry, tmp, n);
      PipeBarrier<PIPE_ALL>();
      Write(dst, i, rx, raw, params, n);
      Write(dst, i + pairs, ry, raw, params, n);
    }

    if (in == out && is == os) continue;
    for (int64_t i = r.rot; i < r.head; i += kPairs) {
      const int32_t n = r.head - i < kPairs ? r.head - i : kPairs;
      DataCopyExtParams params{1, static_cast<uint32_t>(n * sizeof(T)), 0, 0, 0};
      DataCopyPad(raw, src[i], params, pad);
      PipeBarrier<PIPE_ALL>();
      DataCopyPad(dst[i], raw, params);
      PipeBarrier<PIPE_ALL>();
    }
  }
}
}  // namespace

extern "C" __global__ __aicore__ void mrope(
    GM_ADDR q, GM_ADDR k, GM_ADDR cos_table, GM_ADDR sin_table, GM_ADDR p,
    GM_ADDR qo, GM_ADDR ko, int32_t dtype, int32_t i64, int64_t tokens,
    int64_t nq, int64_t nk, int32_t head, int32_t rot, int32_t st, int32_t sh,
    int32_t sw, int32_t interleaved, int64_t qs, int64_t ks, int64_t qos,
    int64_t kos, int64_t cs, int64_t ss, int64_t pa, int64_t pt,
    int64_t table_len) {
  const Rotary r{tokens, nq, nk, head, rot, st, sh, sw, qs, ks, qos, kos,
                 cs, ss, pa, pt, table_len, interleaved, i64};
  if (dtype == 0)
    Rotate<float>(q, k, cos_table, sin_table, p, qo, ko, r);
  else if (dtype == 1)
    Rotate<half>(q, k, cos_table, sin_table, p, qo, ko, r);
  else
    Rotate<bfloat16_t>(q, k, cos_table, sin_table, p, qo, ko, r);
}
