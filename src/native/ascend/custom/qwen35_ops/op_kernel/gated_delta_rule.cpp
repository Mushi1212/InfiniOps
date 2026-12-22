// Ascend adaptation of the InfiniCore recurrent and chunk delta rules.
// Copyright 2025 InfiniTensor. MIT notice in LICENSES/InfiniCore-MIT.txt.
#include "kernel_operator.h"

namespace {
using namespace AscendC;
constexpr int32_t kRows = 16;

struct TokenStrides {
  int64_t batch, token, head;

  __aicore__ inline int64_t Offset(int64_t b, int64_t t, int64_t h) const {
    return batch * b + token * t + head * h;
  }
};

struct StateStrides {
  int64_t slot, head, row, col;

  __aicore__ inline int64_t Offset(int64_t i, int64_t h, int64_t d) const {
    return slot * i + head * h + row * d;
  }
};

struct GdrLayout {
  int32_t gates, cu64, initial64, final64, norm, recurrent;
  int64_t requests, tokens, pool, heads, ratio;
  int32_t dk;
  int64_t dv;
  TokenStrides q, k, v, g, beta;
  StateStrides state;
  TokenStrides out;
  StateStrides target;
};

__aicore__ inline int64_t Slot(GM_ADDR data, int32_t wide, int64_t i) {
  if (!data) return i;
  return wide ? ((__gm__ int64_t*)data)[i] : ((__gm__ int32_t*)data)[i];
}

template <typename T>
class Delta {
 public:
  __aicore__ inline Delta() {}

  __aicore__ inline void Run(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g,
                            GM_ADDR beta, GM_ADDR state, GM_ADDR cu,
                            GM_ADDR initial, GM_ADDR final_ids, GM_ADDR out,
                            GM_ADDR target, const GdrLayout& l) {
    // All rows start at 32-byte boundaries. At Dk=512 the state uses 32 KiB,
    // four scratch rows 8 KiB, cast staging <=32 KiB and scatter <=16 KiB.
    const int32_t pitch = (l.dk + 15) / 16 * 16;
    pipe_.InitBuffer(work_, ((kRows + 4) * pitch + 48) * sizeof(float));
    pipe_.InitBuffer(raw_, kRows * pitch * sizeof(T));
    pipe_.InitBuffer(scatter_, pitch * 32);
    auto rows = work_.Get<float>();
    auto qf = rows[kRows * pitch];
    auto kf = qf[pitch];
    auto vf = qf[4 * pitch];
    auto result = vf[kRows];
    auto scalars = result[kRows];
    const float scale = InvSqrt(scalars, static_cast<float>(l.dk));
    const int64_t tiles = (l.dv + kRows - 1) / kRows;
    const int64_t jobs = l.requests * l.heads * tiles;
    for (int64_t job = GetBlockIdx(); job < jobs; job += GetBlockNum()) {
      const int64_t request = job / tiles / l.heads;
      const int64_t hv = job / tiles % l.heads;
      const int64_t hk = hv / l.ratio;
      const int64_t d = job % tiles * kRows;
      const int32_t n = l.dv - d < kRows ? l.dv - d : kRows;
      const int64_t batch = cu ? 0 : request;
      const int64_t begin = cu ? Slot(cu, l.cu64, request) : 0;
      const int64_t end = cu ? Slot(cu, l.cu64, request + 1) : l.tokens;
      if (begin < 0 || end < begin || end > l.tokens) continue;
      const int64_t read = Slot(initial, l.initial64, request);
      const int64_t write = Slot(final_ids, l.final64, request);
      if (read < 0 || read >= l.pool ||
          (final_ids && (write < 0 || write >= l.pool))) {
        // Decode zeros invalid outputs. Prefill leaves them untouched.
        if (l.recurrent) {
          Duplicate(result, 0.0f, n);
          PipeBarrier<PIPE_ALL>();
          for (int64_t t = begin; t < end; ++t)
            Store(out, l.out.Offset(batch, t, hv) + d, 1, result, n);
        }
        continue;
      }

      const int64_t src = l.state.Offset(read, hv, d);
      if (l.state.col == 1 && l.state.row == l.dk && pitch == l.dk) {
        Load(state, src, 1, rows, n * pitch);
      } else {
        for (int32_t i = 0; i < n; ++i)
          Load(state, src + i * l.state.row, l.state.col, rows[i * pitch], l.dk);
      }

      for (int64_t t = begin; t < end; ++t) {
        Load(q, l.q.Offset(batch, t, hk), 1, qf, l.dk);
        Load(k, l.k.Offset(batch, t, hk), 1, kf, l.dk);
        Load(v, l.v.Offset(batch, t, hv) + d, 1, vf, n);
        float qscale = scale;
        if (l.norm) {
          qscale *= InvSqrt(scalars, Dot(qf, qf, pitch, l.dk) + 1e-6f);
          const float kscale = InvSqrt(scalars, Dot(kf, kf, pitch, l.dk) + 1e-6f);
          Muls(kf, kf, kscale, l.dk);
        }
        Muls(qf, qf, qscale, l.dk);
        PipeBarrier<PIPE_ALL>();
        LoadGates(g, beta, l.g.Offset(batch, t, hv), l.beta.Offset(batch, t, hv),
                  l.gates, scalars);
        const float decay = scalars.GetValue(0);
        const float strength = scalars.GetValue(1);
        const float kq = l.recurrent ? Dot(kf, qf, pitch, l.dk) : 0.0f;
        for (int32_t i = 0; i < n; ++i) {
          auto row = rows[i * pitch];
          // Match the two legacy evaluation orders. Decode projects a decayed
          // row and prefill applies decay to the projection of the old row.
          float delta, y;
          if (l.recurrent) {
            Muls(row, row, decay, l.dk);
            PipeBarrier<PIPE_V>();
            const float kv = Dot(row, kf, pitch, l.dk);
            const float hq = Dot(row, qf, pitch, l.dk);
            delta = (vf.GetValue(i) - kv) * strength;
            y = hq + delta * kq;
          } else {
            const float projected = Dot(row, kf, pitch, l.dk);
            delta = strength * (vf.GetValue(i) - decay * projected);
            Muls(row, row, decay, l.dk);
            PipeBarrier<PIPE_V>();
          }
          auto update = qf[2 * pitch];  // Reuse the dot-product scratch row.
          Muls(update, kf, delta, l.dk);
          PipeBarrier<PIPE_V>();
          Add(row, row, update, l.dk);
          PipeBarrier<PIPE_V>();
          if (!l.recurrent) y = Dot(row, qf, pitch, l.dk);
          result.SetValue(i, y);
        }
        PipeBarrier<PIPE_ALL>();
        Store(out, l.out.Offset(batch, t, hv) + d, 1, result, n);
      }

      // Keep FP32 state through the whole sequence, including packed requests.
      const int64_t dst = l.target.Offset(write, hv, d);
      if (l.target.col == 1 && l.target.row == l.dk && pitch == l.dk) {
        Store(target, dst, 1, rows, n * pitch);
      } else {
        for (int32_t i = 0; i < n; ++i)
          Store(target, dst + i * l.target.row, l.target.col, rows[i * pitch], l.dk);
      }
    }
  }

 private:
  __aicore__ inline float InvSqrt(LocalTensor<float> tmp, float value) {
    tmp.SetValue(0, value);
    PipeBarrier<PIPE_ALL>();
    Sqrt(tmp, tmp, 1);
    PipeBarrier<PIPE_ALL>();
    return 1.0f / tmp.GetValue(0);
  }

  __aicore__ inline float Dot(LocalTensor<float> a, LocalTensor<float> b,
                             int32_t pitch, int32_t n) {
    auto product = work_.Get<float>()[(kRows + 2) * pitch];
    auto scratch = product[pitch];
    auto sum = product[2 * pitch + 2 * kRows + 8];
    Mul(product, a, b, n);
    PipeBarrier<PIPE_V>();
    ReduceSum(sum, product, scratch, n);
    PipeBarrier<PIPE_ALL>();
    return sum.GetValue(0);
  }

  template <typename Gate>
  __aicore__ inline void CastGates(GM_ADDR g, GM_ADDR beta, int64_t gi,
                                  int64_t bi, LocalTensor<float> values) {
    auto raw = raw_.Get<Gate>();
    raw.SetValue(0, ((__gm__ Gate*)g)[gi]);
    raw.SetValue(1, ((__gm__ Gate*)beta)[bi]);
    PipeBarrier<PIPE_ALL>();
    Cast(values, raw, RoundMode::CAST_NONE, 2);
    PipeBarrier<PIPE_ALL>();
  }

  __aicore__ inline void LoadGates(GM_ADDR g, GM_ADDR beta, int64_t gi,
                                  int64_t bi, int32_t dtype,
                                  LocalTensor<float> values) {
    if (dtype == 0) {
      values.SetValue(0, ((__gm__ float*)g)[gi]);
      values.SetValue(1, ((__gm__ float*)beta)[bi]);
      PipeBarrier<PIPE_ALL>();
    } else if (dtype == 1) {
      CastGates<half>(g, beta, gi, bi, values);
    } else {
      CastGates<bfloat16_t>(g, beta, gi, bi, values);
    }
    Exp(values, values, 1);
    PipeBarrier<PIPE_ALL>();
  }

  __aicore__ inline void Load(GM_ADDR data, int64_t offset, int64_t stride,
                              LocalTensor<float> dst, int32_t n) {
    GlobalTensor<T> src;
    src.SetGlobalBuffer((__gm__ T*)data + offset);
    auto raw = raw_.Get<T>();
    if (stride == 1) {
      DataCopyExtParams p{1, static_cast<uint32_t>(n * sizeof(T)), 0, 0, 0};
      DataCopyPadExtParams<T> pad{};
      if constexpr (sizeof(T) == 2)
        DataCopyPad(raw, src, p, pad);
      else
        DataCopyPad(dst, src, p, pad);
    } else {
      for (int32_t i = 0; i < n; ++i) {
        if constexpr (sizeof(T) == 2)
          raw.SetValue(i, src.GetValue(i * stride));
        else
          dst.SetValue(i, src.GetValue(i * stride));
      }
    }
    PipeBarrier<PIPE_ALL>();
    if constexpr (sizeof(T) == 2) {
      Cast(dst, raw, RoundMode::CAST_NONE, n);
      PipeBarrier<PIPE_ALL>();
    }
  }

  __aicore__ inline void Store(GM_ADDR data, int64_t offset, int64_t stride,
                               LocalTensor<float> src, int32_t n) {
    GlobalTensor<T> dst;
    dst.SetGlobalBuffer((__gm__ T*)data + offset);
    auto raw = raw_.Get<T>();
    if constexpr (sizeof(T) == 2) {
      Cast(raw, src, RoundMode::CAST_RINT, n);
      PipeBarrier<PIPE_ALL>();
    } else {
      raw = src;
    }
    DataCopyExtParams p{1, static_cast<uint32_t>(n * sizeof(T)), 0, 0, 0};
    if (stride == 1) {
      DataCopyPad(dst, raw, p);
    } else {
      // A strided state row has at most Dk elements. Pack one per UB block
      // for exact-width scatter, avoiding scalar GM writes on shared lines.
      auto spaced = scatter_.Get<T>();
      for (int32_t i = 0; i < n; ++i)
        spaced.SetValue(i * (32 / sizeof(T)), raw.GetValue(i));
      PipeBarrier<PIPE_ALL>();
      p.blockLen = sizeof(T);
      if (stride > 0 && stride <= 0xffffffffLL / static_cast<int64_t>(sizeof(T))) {
        p.blockCount = static_cast<uint16_t>(n);
        p.dstStride = static_cast<uint32_t>((stride - 1) * sizeof(T));
        DataCopyPad(dst, spaced, p);
      } else {
        for (int32_t i = 0; i < n; ++i)
          DataCopyPad(dst[i * stride], spaced[i * (32 / sizeof(T))], p);
      }
    }
    PipeBarrier<PIPE_ALL>();
  }

  TPipe pipe_;
  TBuf<TPosition::VECIN> work_, raw_;
  TBuf<TPosition::VECOUT> scatter_;
};
}  // namespace

extern "C" __global__ __aicore__ void gated_delta_rule(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta, GM_ADDR state,
    GM_ADDR cu, GM_ADDR initial, GM_ADDR final_ids, GM_ADDR out, GM_ADDR target,
    int32_t dtype, int32_t gates, int32_t cu64, int32_t initial64,
    int32_t final64, int32_t norm, int32_t recurrent, int64_t requests,
    int64_t tokens, int64_t pool, int64_t heads, int64_t ratio, int32_t dk,
    int64_t dv, int64_t qb, int64_t qt, int64_t qh, int64_t kb, int64_t kt,
    int64_t kh, int64_t vb, int64_t vt, int64_t vh, int64_t gb, int64_t gt,
    int64_t gh, int64_t bb, int64_t bt, int64_t bh, int64_t ss, int64_t sh,
    int64_t sr, int64_t sc, int64_t ob, int64_t ot, int64_t oh, int64_t fs,
    int64_t fh, int64_t fr, int64_t fc) {
  const GdrLayout l{gates, cu64, initial64, final64, norm, recurrent, requests,
                 tokens, pool, heads, ratio, dk, dv, {qb, qt, qh}, {kb, kt, kh},
                 {vb, vt, vh}, {gb, gt, gh}, {bb, bt, bh}, {ss, sh, sr, sc},
                 {ob, ot, oh}, {fs, fh, fr, fc}};
  if (dtype == 0) {
    Delta<float> op;
    op.Run(q, k, v, g, beta, state, cu, initial, final_ids, out, target, l);
  } else if (dtype == 1) {
    Delta<half> op;
    op.Run(q, k, v, g, beta, state, cu, initial, final_ids, out, target, l);
  } else {
    Delta<bfloat16_t> op;
    op.Run(q, k, v, g, beta, state, cu, initial, final_ids, out, target, l);
  }
}
