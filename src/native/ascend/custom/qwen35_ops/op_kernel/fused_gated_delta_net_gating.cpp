#include "kernel_operator.h"

namespace {
using namespace AscendC;
constexpr int32_t kTile = 64;

struct Strides {
  int64_t batch, token, head;

  __aicore__ inline int64_t Offset(int64_t b, int64_t t, int64_t h) const {
    return b * batch + t * token + h * head;
  }
};

template <typename T>
__aicore__ inline void Gather(GM_ADDR base, int64_t start, int64_t stride,
                              LocalTensor<float> dst, TBuf<TPosition::VECIN>& raw,
                              int32_t n) {
  auto values = raw.Get<T>();
  if constexpr (sizeof(T) == 4) values = dst;
  if (stride == 1) {
    GlobalTensor<T> src;
    src.SetGlobalBuffer((__gm__ T*)base + start);
    DataCopyExtParams p{1, static_cast<uint32_t>(n * sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<T> pad{};
    DataCopyPad(values, src, p, pad);
  } else {
    for (int32_t i = 0; i < n; ++i)
      values.SetValue(i, ((__gm__ T*)base)[start + i * stride]);
  }
  PipeBarrier<PIPE_ALL>();
  if constexpr (sizeof(T) == 2) {
    Cast(dst, values, RoundMode::CAST_NONE, n);
    PipeBarrier<PIPE_ALL>();
  }
}

__aicore__ inline void Store(GM_ADDR base, int64_t start, int64_t stride,
                             LocalTensor<float> data, LocalTensor<float> tmp,
                             int32_t n) {
  GlobalTensor<float> dst;
  dst.SetGlobalBuffer((__gm__ float*)base + start);
  DataCopyExtParams p{1, static_cast<uint32_t>(n * sizeof(float)), 0, 0, 0};
  PipeBarrier<PIPE_ALL>();
  if (stride == 1) {
    DataCopyPad(dst, data, p);
  } else {
    p.blockLen = sizeof(float);
    for (int32_t i = 0; i < n; ++i) {
      tmp.SetValue(0, data.GetValue(i));
      PipeBarrier<PIPE_ALL>();
      dst.SetGlobalBuffer((__gm__ float*)base + start + i * stride);
      DataCopyPad(dst, tmp, p);
      PipeBarrier<PIPE_ALL>();
    }
  }
  PipeBarrier<PIPE_ALL>();
}

template <typename T>
__aicore__ inline void Gate(GM_ADDR log_a, GM_ADDR a, GM_ADDR b, GM_ADDR dt,
                            GM_ADDR g, GM_ADDR beta_out, int64_t total,
                            int64_t seq, int64_t hidden, float beta,
                            float threshold, int64_t ls, Strides as, Strides bs,
                            int64_t ds, Strides gs, Strides os) {
  TPipe pipe;
  TBuf<TPosition::VECIN> work, raw;
  pipe.InitBuffer(work, 8 * kTile * sizeof(float));
  pipe.InitBuffer(raw, kTile * sizeof(float));
  auto x = work.Get<float>();
  auto bv = x[kTile];
  auto factor = x[2 * kTile];
  auto bias = x[3 * kTile];
  auto z = x[4 * kTile];
  auto sigmoid_exp = x[5 * kTile];
  auto sum = x[6 * kTile];
  auto log_sum = x[7 * kTile];

  const int64_t blocks = GetBlockNum();
  const int64_t span = (total + blocks - 1) / blocks;
  const int64_t start = GetBlockIdx() * span;
  const int64_t end = start + span < total ? start + span : total;
  for (int64_t pos = start; pos < end;) {
    const int64_t h = pos % hidden;
    const int64_t t = pos / hidden % seq;
    const int64_t batch = pos / hidden / seq;
    const int64_t left = end - pos < hidden - h ? end - pos : hidden - h;
    const int32_t n = left < kTile ? left : kTile;
    Gather<T>(a, as.Offset(batch, t, h), as.head, x, raw, n);
    Gather<T>(b, bs.Offset(batch, t, h), bs.head, bv, raw, n);
    Gather<T>(log_a, h * ls, ls, factor, raw, n);
    Gather<T>(dt, h * ds, ds, bias, raw, n);
    Add(x, x, bias, n);
    Exp(factor, factor, n);
    Abs(sigmoid_exp, bv, n);
    PipeBarrier<PIPE_V>();
    Muls(sigmoid_exp, sigmoid_exp, -1.0f, n);
    Muls(bias, x, beta, n);
    PipeBarrier<PIPE_V>();
    Exp(sigmoid_exp, sigmoid_exp, n);
    Exp(z, bias, n);
    PipeBarrier<PIPE_V>();
    Adds(sum, z, 1.0f, n);
    PipeBarrier<PIPE_V>();
    Ln(log_sum, sum, n);
    PipeBarrier<PIPE_ALL>();
    for (int32_t i = 0; i < n; ++i) {
      float softplus = x.GetValue(i);
      if (bias.GetValue(i) <= threshold) {
        // Correct rounding in 1 + z, including the case where it rounds to 1.
        const float u = sum.GetValue(i);
        float log1p_z = log_sum.GetValue(i);
        if (u <= 3.402823466e38f)
          log1p_z += (z.GetValue(i) - (u - 1.0f)) / u;
        softplus = log1p_z / beta;
      }
      x.SetValue(i, -factor.GetValue(i) * softplus);
      const float e = sigmoid_exp.GetValue(i);
      bv.SetValue(i, (bv.GetValue(i) >= 0.0f ? 1.0f : e) / (1.0f + e));
    }
    Store(g, gs.Offset(batch, t, h), gs.head, x, sum, n);
    Store(beta_out, os.Offset(batch, t, h), os.head, bv, sum, n);
    pos += n;
  }
}
}  // namespace

extern "C" __global__ __aicore__ void fused_gated_delta_net_gating(
    GM_ADDR log_a, GM_ADDR a, GM_ADDR b, GM_ADDR dt, GM_ADDR g, GM_ADDR beta_out,
    int32_t dtype, int64_t total, int64_t seq, int64_t hidden, float beta,
    float threshold, int64_t ls, int64_t ab, int64_t at, int64_t ah,
    int64_t bb, int64_t bt, int64_t bh, int64_t ds, int64_t gb, int64_t gt,
    int64_t gh, int64_t ob, int64_t ot, int64_t oh) {
  const Strides as{ab, at, ah}, bs{bb, bt, bh}, gs{gb, gt, gh}, os{ob, ot, oh};
  if (dtype == 0)
    Gate<float>(log_a, a, b, dt, g, beta_out, total, seq, hidden, beta,
                threshold, ls, as, bs, ds, gs, os);
  else if (dtype == 1)
    Gate<half>(log_a, a, b, dt, g, beta_out, total, seq, hidden, beta,
               threshold, ls, as, bs, ds, gs, os);
  else
    Gate<bfloat16_t>(log_a, a, b, dt, g, beta_out, total, seq, hidden, beta,
                     threshold, ls, as, bs, ds, gs, os);
}
