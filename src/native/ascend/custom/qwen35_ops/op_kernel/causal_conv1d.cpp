#include "kernel_operator.h"

namespace {
using namespace AscendC;
constexpr int32_t kChannels = 32;

struct ConvLayout {
  int32_t cu64, initial64, final64;
  int64_t requests, tokens, channels, pool;
  int64_t xb, xt, xc, wc, wk, sb, sc, sk, bc, yb, yt, yc, fb, fc, fk;
};

__aicore__ inline int64_t Index(GM_ADDR data, int32_t wide, int64_t i) {
  if (!data) return i;
  return wide ? ((__gm__ int64_t*)data)[i] : ((__gm__ int32_t*)data)[i];
}

template <typename T>
__aicore__ inline void Load(GM_ADDR data, int64_t offset, int64_t stride,
                            LocalTensor<float> dst, LocalTensor<T> raw, int32_t n) {
  GlobalTensor<T> src;
  src.SetGlobalBuffer((__gm__ T*)data + offset);
  if constexpr (sizeof(T) == 4) raw = dst;
  if (stride == 1) {
    DataCopyExtParams p{1, static_cast<uint32_t>(n * sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<T> pad{};
    DataCopyPad(raw, src, p, pad);
  } else {
    for (int32_t i = 0; i < n; ++i)
      raw.SetValue(i, ((__gm__ T*)data)[offset + i * stride]);
  }
  PipeBarrier<PIPE_ALL>();
  if constexpr (sizeof(T) == 2) {
    Cast(dst, raw, RoundMode::CAST_NONE, n);
    PipeBarrier<PIPE_ALL>();
  }
}

template <typename T>
__aicore__ inline void Save(GM_ADDR data, int64_t offset, int64_t stride,
                            LocalTensor<float> src, LocalTensor<T> raw,
                            LocalTensor<T> spaced, int32_t n) {
  GlobalTensor<T> dst;
  dst.SetGlobalBuffer((__gm__ T*)data + offset);
  if constexpr (sizeof(T) == 2)
    Cast(raw, src, RoundMode::CAST_RINT, n);
  else
    raw = src;
  PipeBarrier<PIPE_ALL>();
  DataCopyExtParams p{1, static_cast<uint32_t>(n * sizeof(T)), 0, 0, 0};
  if (stride == 1) {
    DataCopyPad(dst, raw, p);
  } else {
    // Each short DMA block starts on a fresh 32-byte UB boundary.
    p.blockLen = sizeof(T);
    for (int32_t i = 0; i < n; ++i)
      spaced.SetValue(i * (32 / sizeof(T)), raw.GetValue(i));
    PipeBarrier<PIPE_ALL>();
    if (stride > 0 && stride <= 0xffffffffLL / static_cast<int64_t>(sizeof(T))) {
      p.blockCount = static_cast<uint16_t>(n);
      p.dstStride = static_cast<uint32_t>((stride - 1) * sizeof(T));
      DataCopyPad(dst, spaced, p);
    } else {
      for (int32_t i = 0; i < n; ++i) {
        dst.SetGlobalBuffer((__gm__ T*)data + offset + i * stride);
        DataCopyPad(dst, spaced[i * (32 / sizeof(T))], p);
      }
    }
  }
  PipeBarrier<PIPE_ALL>();
}

template <typename T>
__aicore__ inline void Convolve(GM_ADDR x, GM_ADDR weight, GM_ADDR state,
                                GM_ADDR bias, GM_ADDR cu, GM_ADDR initial,
                                GM_ADDR final_ids, GM_ADDR out, GM_ADDR target,
                                const ConvLayout& l) {
  TPipe pipe;
  TBuf<TPosition::VECIN> work, staging;
  pipe.InitBuffer(work, 11 * kChannels * sizeof(float));
  pipe.InitBuffer(staging, kChannels * (sizeof(T) + 32));
  auto raw = staging.Get<T>();
  auto spaced = raw[kChannels];
  auto w0 = work.Get<float>();
  auto w1 = w0[kChannels];
  auto w2 = w0[2 * kChannels];
  auto w3 = w0[3 * kChannels];
  auto b = w0[4 * kChannels];
  auto acc = w0[5 * kChannels];
  auto tmp = w0[6 * kChannels];
  const int64_t tiles = (l.channels + kChannels - 1) / kChannels;
  for (int64_t job = GetBlockIdx(); job < l.requests * tiles; job += GetBlockNum()) {
    const int64_t request = job / tiles;
    const int64_t c = job % tiles * kChannels;
    const int32_t n = l.channels - c < kChannels ? l.channels - c : kChannels;
    const int64_t batch = cu ? 0 : request;
    const int64_t begin = cu ? Index(cu, l.cu64, request) : 0;
    const int64_t end = cu ? Index(cu, l.cu64, request + 1) : l.tokens;
    const int64_t read = Index(initial, l.initial64, request);
    const int64_t write = Index(final_ids, l.final64, request);
    if (begin < 0 || end < begin || end > l.tokens || read < 0 ||
        read >= l.pool || write < 0 || (final_ids && write >= l.pool))
      continue;

    auto h0 = w0[7 * kChannels];
    auto h1 = w0[8 * kChannels];
    auto h2 = w0[9 * kChannels];
    auto next = w0[10 * kChannels];
    const int64_t base = read * l.sb + c * l.sc;
    Load(state, base, l.sc, h0, raw, n);
    Load(state, base + l.sk, l.sc, h1, raw, n);
    Load(state, base + 2 * l.sk, l.sc, h2, raw, n);
    Load(weight, c * l.wc, l.wc, w0, raw, n);
    Load(weight, c * l.wc + l.wk, l.wc, w1, raw, n);
    Load(weight, c * l.wc + 2 * l.wk, l.wc, w2, raw, n);
    Load(weight, c * l.wc + 3 * l.wk, l.wc, w3, raw, n);
    if (bias) Load(bias, c * l.bc, l.bc, b, raw, n);

    for (int64_t t = begin; t < end; ++t) {
      Load(x, batch * l.xb + t * l.xt + c * l.xc, l.xc, next, raw, n);
      Mul(acc, w0, h0, n);
      Mul(tmp, w1, h1, n);
      PipeBarrier<PIPE_V>();
      Add(acc, acc, tmp, n);
      PipeBarrier<PIPE_V>();
      Mul(tmp, w2, h2, n);
      PipeBarrier<PIPE_V>();
      Add(acc, acc, tmp, n);
      PipeBarrier<PIPE_V>();
      Mul(tmp, w3, next, n);
      PipeBarrier<PIPE_V>();
      Add(acc, acc, tmp, n);
      if (bias) {
        PipeBarrier<PIPE_V>();
        Add(acc, acc, b, n);
      }
      PipeBarrier<PIPE_ALL>();
      Save(out, batch * l.yb + t * l.yt + c * l.yc, l.yc, acc, raw, spaced, n);
      auto oldest = h0;
      h0 = h1;
      h1 = h2;
      h2 = next;
      next = oldest;
    }
    // All three final history vectors are resident, even for lengths 0, 1, 2.
    const int64_t dest = write * l.fb + c * l.fc;
    Save(target, dest, l.fc, h0, raw, spaced, n);
    Save(target, dest + l.fk, l.fc, h1, raw, spaced, n);
    Save(target, dest + 2 * l.fk, l.fc, h2, raw, spaced, n);
  }
}
}  // namespace

extern "C" __global__ __aicore__ void causal_conv1d(
    GM_ADDR x, GM_ADDR weight, GM_ADDR state, GM_ADDR bias, GM_ADDR cu,
    GM_ADDR initial, GM_ADDR final_ids, GM_ADDR out, GM_ADDR target,
    int32_t dtype, int32_t cu64, int32_t initial64, int32_t final64,
    int64_t requests, int64_t tokens, int64_t channels, int64_t pool,
    int64_t xb, int64_t xt, int64_t xc, int64_t wc, int64_t wk, int64_t sb,
    int64_t sc, int64_t sk, int64_t bc, int64_t yb, int64_t yt, int64_t yc,
    int64_t fb, int64_t fc, int64_t fk) {
  const ConvLayout l{cu64, initial64, final64, requests, tokens, channels, pool,
                     xb, xt, xc, wc, wk, sb, sc, sk, bc, yb, yt, yc, fb, fc, fk};
  if (dtype == 0)
    Convolve<float>(x, weight, state, bias, cu, initial, final_ids, out, target, l);
  else if (dtype == 1)
    Convolve<half>(x, weight, state, bias, cu, initial, final_ids, out, target, l);
  else
    Convolve<bfloat16_t>(x, weight, state, bias, cu, initial, final_ids, out, target, l);
}
