#include "kernels/attn/common/ptx.cuh"
#include "kernels/attn/rows.cuh"
#include "kernels/attn/phases.h"
#include "kernels/linear/blas.h"

#include "core/check.h"
#include "core/math.h"
#include "core/os.h"

#include <cuda_fp16.h>

#include <climits>
#include <cmath>
#include <cstdlib>
#include <optional>
#include <stdexcept>

namespace h3::attn {

// Turing (sm_75) mma_int8 kernels in dense_turing.cu; selected by cached compute capability in run_dense below.
namespace turing {
void run_dense(const Source& src, const std::int32_t* order, int rows, int heads, const DenseOperands& ops,
               __nv_bfloat16* out, cudaStream_t stream);
}

namespace {

constexpr int k_bytes = tile * head_dim;
constexpr float scale_log2 = 0.08838834764831845f * 1.4426950408889634f;

using namespace h3::attn::ptx;

struct PvF16 {
  static constexpr float pv_tau = -11.0f;
  static constexpr int v_bytes = tile * head_dim * 2;
  static constexpr bool is_lazy = true, is_tile_max = false, has_tile_v = false, has_f16_buf = false;
  static constexpr float limit = 32768.f;

  __device__ static uint32_t v_dst(int tid) { return swizzle_xor8(tid >> 4, tid & 15, 256); }

  __device__ static void accumulate_packed(const uint32_t (&a)[4][4], uint32_t v, int lane, float (&o)[16][4]) {
    const int key = ((lane >> 3) & 1) * 8 + (lane & 7), half = lane >> 4;
    uint32_t b[2][4];
    ldsm4_t(b[0], v + swizzle_xor8(key, half, 256));
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
#pragma unroll
      for (int dp = 0; dp < 8; ++dp) {
        const int cur = dp & 1, nxt = cur ^ 1;
        if (dp + 1 < 8)
          ldsm4_t(b[nxt], v + swizzle_xor8(16 * kk + key, 2 * (dp + 1) + half, 256));
        else if (kk + 1 < 4)
          ldsm4_t(b[nxt], v + swizzle_xor8(16 * (kk + 1) + key, half, 256));
        mma_f16(o[2 * dp], a[kk], b[cur][0], b[cur][1]);
        mma_f16(o[2 * dp + 1], a[kk], b[cur][2], b[cur][3]);
      }
    }
  }
  __device__ static float2 v_scale2(const DenseOperands&, int, int) { return make_float2(1.f, 1.f); }
};

struct PvFp8 {
  static constexpr int v_bytes = tile * head_dim;
  static constexpr bool is_lazy = false, is_tile_max = false, has_tile_v = false, has_f16_buf = true;
  static constexpr int f16_flush_tiles = 4;
  static constexpr float slack = 0.f, shift = 8.f, pv_tau = -11.0f;

  __device__ static uint32_t v_dst(int tid) { return swizzle64(tid >> 2, tid & 3); }

  __device__ static void accumulate_f16(const float (&p)[8][4], uint32_t v, int lane, uint32_t (&o16)[16][2]) {
    uint32_t a[2][4];
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      const int n = 4 * kk;
      a[kk][0] = pack_e4m3(p[n][0], p[n][1], p[n + 1][0], p[n + 1][1]);
      a[kk][1] = pack_e4m3(p[n][2], p[n][3], p[n + 1][2], p[n + 1][3]);
      a[kk][2] = pack_e4m3(p[n + 2][0], p[n + 2][1], p[n + 3][0], p[n + 3][1]);
      a[kk][3] = pack_e4m3(p[n + 2][2], p[n + 2][3], p[n + 3][2], p[n + 3][3]);
    }
    uint32_t b[2][4];
    ldsm4(b[0], v + swizzle64(lane & 7, lane >> 3));
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
      const int cur = nt & 1;
      if (nt + 1 < 16) ldsm4(b[cur ^ 1], v + swizzle64((nt + 1) * 8 + (lane & 7), lane >> 3));
      mma_e4m3_f16(o16[nt], a[0], b[cur][0], b[cur][1]);
      mma_e4m3_f16(o16[nt], a[1], b[cur][2], b[cur][3]);
    }
  }
  __device__ static float2 v_scale2(const DenseOperands& ops, int h, int dim) {
    return *reinterpret_cast<const float2*>(ops.v_scale + h * head_dim + dim);
  }
};

struct PvInt8 {
  static constexpr int v_bytes = tile * head_dim;
  static constexpr bool is_tile_max = true, has_tile_v = true, has_f16_buf = false;
  static constexpr float shift = 7.99435344f, pv_tau = -12.5f;
  __device__ static uint32_t v_dst(int tid) { return PvFp8::v_dst(tid); }

  __device__ static void accumulate(const float (&p)[8][4], uint32_t v, const float* vpeak, int lane, const float (&alpha)[2],
                                    float (&l)[2], float (&o)[16][4]) {
    uint32_t a[2][4];
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      const int n = 4 * kk;
      a[kk][0] = pack_u8(p[n][0], p[n][1], p[n + 1][0], p[n + 1][1]);
      a[kk][1] = pack_u8(p[n][2], p[n][3], p[n + 1][2], p[n + 1][3]);
      a[kk][2] = pack_u8(p[n + 2][0], p[n + 2][1], p[n + 3][0], p[n + 3][1]);
      a[kk][3] = pack_u8(p[n + 2][2], p[n + 2][3], p[n + 3][2], p[n + 3][3]);
    }
    unsigned sum[2] = {0u, 0u};
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      sum[0] = __dp4a(a[kk][0], 0x01010101u, __dp4a(a[kk][2], 0x01010101u, sum[0]));
      sum[1] = __dp4a(a[kk][1], 0x01010101u, __dp4a(a[kk][3], 0x01010101u, sum[1]));
    }
    l[0] = fmaf(l[0], alpha[0], float(sum[0]));
    l[1] = fmaf(l[1], alpha[1], float(sum[1]));
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
      uint32_t b[4];
      ldsm4(b, v + swizzle64(nt * 8 + (lane & 7), lane >> 3));
      int d[4] = {0, 0, 0, 0};
      mma_u8s8(d, a[0], b[0], b[1]);
      mma_u8s8(d, a[1], b[2], b[3]);
      const float2 unit = *reinterpret_cast<const float2*>(vpeak + nt * 8 + 2 * (lane & 3));
      const float f0 = __int_as_float(int(unsigned(d[0]) + 0x4B400000u)) - 12582912.f;
      const float f1 = __int_as_float(int(unsigned(d[1]) + 0x4B400000u)) - 12582912.f;
      const float f2 = __int_as_float(int(unsigned(d[2]) + 0x4B400000u)) - 12582912.f;
      const float f3 = __int_as_float(int(unsigned(d[3]) + 0x4B400000u)) - 12582912.f;
      o[nt][0] = fmaf(o[nt][0], alpha[0], f0 * unit.x);
      o[nt][1] = fmaf(o[nt][1], alpha[0], f1 * unit.y);
      o[nt][2] = fmaf(o[nt][2], alpha[1], f2 * unit.x);
      o[nt][3] = fmaf(o[nt][3], alpha[1], f3 * unit.y);
    }
  }
  __device__ static float2 v_scale2(const DenseOperands&, int, int) { return make_float2(1.f / 127.f, 1.f / 127.f); }
};

template <class Pv, int stages>
struct Smem {
  static constexpr int stage = k_bytes + Pv::v_bytes;
  static constexpr int scales = stages * stage;
  static constexpr int per_stage = tile * 8 + (Pv::has_tile_v ? head_dim * 4 : 0);
  static constexpr int bytes = scales + stages * per_stage;
};

template <class Pv, int warps, int stages>
constexpr int min_ctas = 2 * (Smem<Pv, stages>::bytes + 1024) <= 100 * 1024 && 2 * warps <= 8 ? 2 : 1;

struct Params {
  Source src;
  const std::int32_t* order;
  DenseOperands ops;
  int rows, tiles, heads;
  __nv_bfloat16* out;
  float pv_tau;
  float pv_eps;
  bool reverse_kv;
};

// Fused QK IMMA + smem key scale per n-tile keeps 4 s32 accs live instead of 64 regs, enabling 12-warp (168 reg/thread) 0-spill CTAs.
__device__ __forceinline__ void scores_and_scale(uint32_t kt, const float2* ks, const uint32_t (&qa)[4][4], int lane,
                                                 float (&t)[8][4]) {
  const int c = 2 * (lane & 3);
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    int s[4] = {0, 0, 0, 0};
#pragma unroll
    for (int kp = 0; kp < 2; ++kp) {
      uint32_t b[4];
      ldsm4(b, kt + swizzle_xor8(nt * 8 + (lane & 7), 4 * kp + (lane >> 3), head_dim));
      mma_s8(s, qa[2 * kp], b[0], b[1]);
      mma_s8(s, qa[2 * kp + 1], b[2], b[3]);
    }
    const float4 kq = *reinterpret_cast<const float4*>(ks + nt * 8 + c);
    t[nt][0] = fmaf(__int_as_float(int(unsigned(s[0]) + 0x4B400000u)), kq.x, kq.y);
    t[nt][1] = fmaf(__int_as_float(int(unsigned(s[1]) + 0x4B400000u)), kq.z, kq.w);
    t[nt][2] = fmaf(__int_as_float(int(unsigned(s[2]) + 0x4B400000u)), kq.x, kq.y);
    t[nt][3] = fmaf(__int_as_float(int(unsigned(s[3]) + 0x4B400000u)), kq.z, kq.w);
  }
}

template <class Pv>
__device__ __forceinline__ void exponentiate(float (&t)[8][4], const float (&qs)[2], const float (&m)[2], float (&sum)[2]) {
  const float ref[2] = {Pv::shift - m[0], Pv::shift - m[1]};
  sum[0] = sum[1] = 0.f;
#pragma unroll
  for (int nt = 0; nt < 8; ++nt)
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float v = ex2(fmaf(t[nt][e], qs[e >> 1], ref[e >> 1]));
      t[nt][e] = v;
      sum[e >> 1] += v;
    }
}

// Fused QK IMMA + ex2 + pack_f16 overlaps 32 MUFU.EX2 with 16 IMMAs and drops the 32-reg score tile so 12-warp CTAs compile at 0 spills.
__device__ __forceinline__ void scores_ex2_pack_f16(uint32_t kt, const float2* ks, const uint32_t (&qa)[4][4],
                                                    const float (&qs)[2], const float (&m)[2], int lane,
                                                    uint32_t (&a)[4][4], float (&sum)[2]) {
  const int c = 2 * (lane & 3);
  const float ref0 = -m[0], ref1 = -m[1];
  sum[0] = sum[1] = 0.f;
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    int s[4] = {0, 0, 0, 0};
#pragma unroll
    for (int kp = 0; kp < 2; ++kp) {
      uint32_t b[4];
      ldsm4(b, kt + swizzle_xor8(nt * 8 + (lane & 7), 4 * kp + (lane >> 3), head_dim));
      mma_s8(s, qa[2 * kp], b[0], b[1]);
      mma_s8(s, qa[2 * kp + 1], b[2], b[3]);
    }
    const float4 kq = *reinterpret_cast<const float4*>(ks + nt * 8 + c);
    const float v0 = ex2(fmaf(fmaf(__int_as_float(int(unsigned(s[0]) + 0x4B400000u)), kq.x, kq.y), qs[0], ref0));
    const float v1 = ex2(fmaf(fmaf(__int_as_float(int(unsigned(s[1]) + 0x4B400000u)), kq.z, kq.w), qs[0], ref0));
    const float v2 = ex2(fmaf(fmaf(__int_as_float(int(unsigned(s[2]) + 0x4B400000u)), kq.x, kq.y), qs[1], ref1));
    const float v3 = ex2(fmaf(fmaf(__int_as_float(int(unsigned(s[3]) + 0x4B400000u)), kq.z, kq.w), qs[1], ref1));
    sum[0] += v0;
    sum[0] += v1;
    sum[1] += v2;
    sum[1] += v3;
    const int kk = nt >> 1, off = (nt & 1) << 1;
    a[kk][off] = pack_f16(v0, v1);
    a[kk][off + 1] = pack_f16(v2, v3);
  }
}

__device__ __forceinline__ void apply_max_rescale(const float (&top)[2], const bool (&up)[2], float (&m)[2],
                                                  float (&l)[2], float (&o)[16][4]) {
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const float alpha = up[r] ? ex2(m[r] - top[r]) : 1.f;
    m[r] = up[r] ? top[r] : m[r];
    l[r] *= alpha;
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) o[nt][2 * r] *= alpha, o[nt][2 * r + 1] *= alpha;
  }
}

template <class Pv>
__device__ __forceinline__ bool track_max_or_skip(const float (&t)[8][4], const float (&qs)[2], unsigned live_q, float pv_tau,
                                                  float (&m)[2], float (&l)[2], float (&o)[16][4], uint32_t (&o16)[16][2],
                                                  int& acc_n) {
  float top[2] = {-3e38f, -3e38f};
#pragma unroll
  for (int nt = 0; nt < 8; ++nt)
#pragma unroll
    for (int e = 0; e < 4; ++e) top[e >> 1] = fmaxf(top[e >> 1], t[nt][e]);
  bool up[2];
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    top[r] = fmaxf(top[r], __shfl_xor_sync(0xffffffffu, top[r], 1));
    top[r] = fmaxf(top[r], __shfl_xor_sync(0xffffffffu, top[r], 2)) * qs[r];
    up[r] = ((live_q >> r) & 1u) && top[r] > m[r] + Pv::slack;
  }
  if (!__any_sync(0xffffffffu, ((live_q & 1u) && top[0] > m[0] + pv_tau) ||
                               ((live_q & 2u) && top[1] > m[1] + pv_tau)))
    return false;
  if (!__any_sync(0xffffffffu, up[0] || up[1])) return true;
  if constexpr (Pv::has_f16_buf) {
    if (acc_n > 0) flush_f16(o16, o), acc_n = 0;
  }
  apply_max_rescale(top, up, m, l, o);
  return true;
}

__device__ __forceinline__ void scores_track_max(uint32_t kt, const float2* ks, const uint32_t (&qa)[4][4],
                                                 const float (&qs)[2], float (&m)[2], float (&l)[2], float (&o)[16][4],
                                                 int lane) {
  const int c = 2 * (lane & 3);
  float top[2] = {-3e38f, -3e38f};
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    int s[4] = {0, 0, 0, 0};
#pragma unroll
    for (int kp = 0; kp < 2; ++kp) {
      uint32_t b[4];
      ldsm4(b, kt + swizzle_xor8(nt * 8 + (lane & 7), 4 * kp + (lane >> 3), head_dim));
      mma_s8(s, qa[2 * kp], b[0], b[1]);
      mma_s8(s, qa[2 * kp + 1], b[2], b[3]);
    }
    const float4 kq = *reinterpret_cast<const float4*>(ks + nt * 8 + c);
    top[0] = fmaxf(top[0], fmaf(__int_as_float(int(unsigned(s[0]) + 0x4B400000u)), kq.x, kq.y));
    top[0] = fmaxf(top[0], fmaf(__int_as_float(int(unsigned(s[1]) + 0x4B400000u)), kq.z, kq.w));
    top[1] = fmaxf(top[1], fmaf(__int_as_float(int(unsigned(s[2]) + 0x4B400000u)), kq.x, kq.y));
    top[1] = fmaxf(top[1], fmaf(__int_as_float(int(unsigned(s[3]) + 0x4B400000u)), kq.z, kq.w));
  }
  bool up[2];
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    top[r] = fmaxf(top[r], __shfl_xor_sync(0xffffffffu, top[r], 1));
    top[r] = fmaxf(top[r], __shfl_xor_sync(0xffffffffu, top[r], 2)) * qs[r];
    up[r] = top[r] > m[r];
  }
  if (__any_sync(0xffffffffu, up[0] || up[1])) apply_max_rescale(top, up, m, l, o);
}

template <class Pv>
__device__ __forceinline__ void softmax_pv(uint32_t kt, const float2* ks, const float* vpeak, const uint32_t (&qa)[4][4],
                                           const float (&qs)[2], unsigned live_q, float pv_tau, float pv_eps, float (&m)[2], float (&c)[2],
                                           float (&l)[2], float (&o)[16][4], uint32_t (&o16)[16][2], int& acc_n, int lane) {
  if constexpr (Pv::is_tile_max) {
    float t[8][4], sum[2];
    scores_and_scale(kt, ks, qa, lane, t);
    float top[2] = {-3e38f, -3e38f};
#pragma unroll
    for (int nt = 0; nt < 8; ++nt)
#pragma unroll
      for (int e = 0; e < 4; ++e) top[e >> 1] = fmaxf(top[e >> 1], t[nt][e]);
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      top[r] = fmaxf(top[r], __shfl_xor_sync(0xffffffffu, top[r], 1));
      top[r] = fmaxf(top[r], __shfl_xor_sync(0xffffffffu, top[r], 2)) * qs[r];
    }

    if (!__any_sync(0xffffffffu, ((live_q & 1u) && top[0] > m[0] + pv_tau) ||
                                 ((live_q & 2u) && top[1] > m[1] + pv_tau)))
      return;
    float ref[2], alpha[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      ref[r] = fmaxf(m[r] - 20.f, top[r]);
      alpha[r] = ex2(c[r] - ref[r]);
      c[r] = ref[r];
      m[r] = fmaxf(m[r], ref[r]);
    }
    exponentiate<Pv>(t, qs, ref, sum);
    Pv::accumulate(t, kt + k_bytes, vpeak, lane, alpha, l, o);
  } else if constexpr (Pv::is_lazy) {
    uint32_t a[4][4];
    float sum[2];
    scores_ex2_pack_f16(kt, ks, qa, qs, m, lane, a, sum);
    if (__any_sync(0xffffffffu, !(sum[0] <= Pv::limit && sum[1] <= Pv::limit))) {
      scores_track_max(kt, ks, qa, qs, m, l, o, lane);
      scores_ex2_pack_f16(kt, ks, qa, qs, m, lane, a, sum);
    }
    if (!__any_sync(0xffffffffu, ((live_q & 1u) && sum[0] > pv_eps) || ((live_q & 2u) && sum[1] > pv_eps))) return;
    l[0] += sum[0];
    l[1] += sum[1];
    Pv::accumulate_packed(a, kt + k_bytes, lane, o);
  } else {
    float t[8][4], sum[2];
    scores_and_scale(kt, ks, qa, lane, t);
    if (!track_max_or_skip<Pv>(t, qs, live_q, pv_tau, m, l, o, o16, acc_n)) return;
    exponentiate<Pv>(t, qs, m, sum);
    l[0] += sum[0];
    l[1] += sum[1];
    Pv::accumulate_f16(t, kt + k_bytes, lane, o16);
    if (++acc_n == Pv::f16_flush_tiles) {
      flush_f16(o16, o);
      acc_n = 0;
    }
  }
}

template <class Pv, int warps, int stages>
__global__ void __launch_bounds__(warps * 32, (min_ctas<Pv, warps, stages>)) attend_dense(const Params p) {
  using S = Smem<Pv, stages>;
  constexpr int threads = warps * 32, block_rows = warps * 16;
  extern __shared__ __align__(128) unsigned char smem[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, t4 = lane & 3;
  const int h = blockIdx.y, row0 = blockIdx.x * block_rows + warp * 16;
  const uint32_t base = to_smem(smem);

  uint32_t qa[4][4];
  float qs[2];
  bool any_query = false;
  {
    unsigned char* q8 = smem + warp * 16 * head_dim;
    float* qscale = reinterpret_cast<float*>(smem + block_rows * head_dim) + warp * 16;
    if (p.ops.q) {
      for (int i = 0; i < 16; ++i) {
        const int r = row0 + i;
        uint32_t word = 0u;
        float qs_i = -1.f;
        if (r < p.rows) {
          qs_i = p.ops.q_scale[std::size_t(h) * p.rows + r];
          if (qs_i >= 0.f) {
            any_query = true;
            word = *reinterpret_cast<const uint32_t*>(p.ops.q + (std::size_t(h) * p.rows + r) * head_dim + 4 * lane);
          }
        }
        *reinterpret_cast<uint32_t*>(q8 + swizzle_xor8(i, lane >> 2, head_dim) + 4 * (lane & 3)) = word;
        if (lane == 0) qscale[i] = qs_i;
      }
    } else {
      for (int i = 0; i < 16; ++i) {
        const int r = row0 + i, e = r < p.rows ? p.order[std::size_t(h) * p.rows + r] : -1;
        float x[4] = {0.f, 0.f, 0.f, 0.f};
        if (e >= 0 && e < p.src.queries) {
          any_query = true;
          load_head_row(p.src.q, p.src.q_norm, p.src, e, h, lane, x);
        }
        rotate(x, lane);
        float a = fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])));
#pragma unroll
        for (int o = 16; o; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
        const float inv = a > 0.f ? 127.f / a : 0.f;
        *reinterpret_cast<uint32_t*>(q8 + swizzle_xor8(i, lane >> 2, head_dim) + 4 * (lane & 3)) =
            pack_s8x4(x[0] * inv, x[1] * inv, x[2] * inv, x[3] * inv);
        if (lane == 0) qscale[i] = (e >= 0 && e < p.src.queries) ? a * (scale_log2 / 127.f) : -1.f;
      }
    }
    __syncwarp();
    const int row = ((lane >> 3) & 1) * 8 + (lane & 7);
#pragma unroll
    for (int kc = 0; kc < 4; ++kc) ldsm4(qa[kc], to_smem(q8) + swizzle_xor8(row, 2 * kc + (lane >> 4), head_dim));
    qs[0] = qscale[gid];
    qs[1] = qscale[gid + 8];
  }
  const unsigned live_q = (qs[0] >= 0.f ? 1u : 0u) | (qs[1] >= 0.f ? 2u : 0u);
  qs[0] = fmaxf(qs[0], 0.f);
  qs[1] = fmaxf(qs[1], 0.f);
  if (!__syncthreads_or(any_query)) return;

  const char* kg = reinterpret_cast<const char*>(p.ops.k) + std::size_t(h) * p.tiles * k_bytes;
  const char* vg = static_cast<const char*>(p.ops.v) + std::size_t(h) * p.tiles * Pv::v_bytes;
  const float2* ksg = p.ops.k_scale + std::size_t(h) * p.tiles * tile;
  const float* vpg = Pv::has_tile_v ? p.ops.v_peak + std::size_t(h) * p.tiles * head_dim : nullptr;

  // Multiple-of-128 threads advance copy rows by multiples of 8, keeping XOR swizzle invariant across cp.async iterations.
  static_assert(threads % 128 == 0, "the copy offsets assume a multiple of 128 threads");
  const uint32_t kdst = swizzle_xor8(tid >> 3, tid & 7, head_dim), vdst = k_bytes + Pv::v_dst(tid);
  const std::ptrdiff_t start_tile = p.reverse_kv ? (p.tiles - 1) : 0;
  const std::ptrdiff_t step_dir = p.reverse_kv ? -1 : 1;
  const char* ksrc = kg + start_tile * k_bytes + 16 * tid;
  const char* vsrc = vg + start_tile * Pv::v_bytes + 16 * tid;
  ksg += start_tile * tile;
  if constexpr (Pv::has_tile_v) vpg += start_tile * head_dim;
  auto issue = [&](int slot) {
    constexpr int kc = k_bytes / 16, vc = Pv::v_bytes / 16;
    const uint32_t st = base + slot * S::stage;
#pragma unroll
    for (int n = 0; n < (kc + threads - 1) / threads; ++n)
      if (kc % threads == 0 || tid + n * threads < kc) cp_async16(st + kdst + 16 * threads * n, ksrc + 16 * threads * n);
#pragma unroll
    for (int n = 0; n < (vc + threads - 1) / threads; ++n)
      if (vc % threads == 0 || tid + n * threads < vc) cp_async16(st + vdst + 16 * threads * n, vsrc + 16 * threads * n);
    if (tid < tile * 8 / 16) cp_async16(base + S::scales + slot * S::per_stage + 16 * tid, ksg + 2 * tid);
    if constexpr (Pv::has_tile_v)
      if (tid >= 32 && tid < 64) cp_async16(base + S::scales + slot * S::per_stage + tile * 8 + 16 * (tid - 32), vpg + 4 * (tid - 32));
    ksrc += step_dir * k_bytes, vsrc += step_dir * Pv::v_bytes, ksg += step_dir * tile;
    if constexpr (Pv::has_tile_v) vpg += step_dir * head_dim;
  };

  float o[16][4];
  uint32_t o16[16][2];
  int acc_n = 0;
#pragma unroll
  for (int nt = 0; nt < 16; ++nt) {
    o[nt][0] = o[nt][1] = o[nt][2] = o[nt][3] = 0.f;
    if constexpr (Pv::has_f16_buf) o16[nt][0] = o16[nt][1] = 0u;
  }
  float m[2] = {-INFINITY, -INFINITY}, c[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
#pragma unroll
  for (int j = 0; j < stages - 1; ++j) {
    if (j < p.tiles) issue(j);
    cp_commit();
  }
  int slot = 0, next = stages - 1;
  for (int j = 0; j < p.tiles; ++j) {
    cp_wait<stages - 2>();
    __syncthreads();
    if (j + stages - 1 < p.tiles) issue(next);
    cp_commit();
    next = next + 1 == stages ? 0 : next + 1;
    const unsigned char* scales = smem + S::scales + slot * S::per_stage;
    softmax_pv<Pv>(base + slot * S::stage, reinterpret_cast<const float2*>(scales), reinterpret_cast<const float*>(scales + tile * 8),
                   qa, qs, live_q, p.pv_tau, p.pv_eps, m, c, l, o, o16, acc_n, lane);
    slot = slot + 1 == stages ? 0 : slot + 1;
  }
  cp_wait<0>();
  if constexpr (Pv::has_f16_buf) {
    if (acc_n > 0) flush_f16(o16, o);
  }

#pragma unroll
  for (int r = 0; r < 2; ++r) {
    l[r] += __shfl_xor_sync(0xffffffffu, l[r], 1);
    l[r] += __shfl_xor_sync(0xffffffffu, l[r], 2);
  }
#pragma unroll
  for (int rr = 0; rr < 2; ++rr) {
    const int r = row0 + gid + 8 * rr, e = r < p.rows ? p.order[std::size_t(h) * p.rows + r] : -1;
    if (e < 0 || e >= p.src.queries) continue;
    const float inv = 1.f / l[rr];
    __nv_bfloat16* dst = p.out + std::size_t(e) * (p.heads * head_dim) + h * head_dim + 2 * t4;
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
      const int d = nt * 8 + 2 * t4;
      const float2 vs = Pv::v_scale2(p.ops, h, d);
      *reinterpret_cast<__nv_bfloat162*>(dst + nt * 8) =
          __floats2bfloat162_rn(o[nt][2 * rr] * inv * vs.x, o[nt][2 * rr + 1] * inv * vs.y);
    }
  }
}

template <class Pv, int warps, int stages>
void launch(const Params& p, cudaStream_t stream) {
  constexpr int bytes = Smem<Pv, stages>::bytes;
  configure_smem<attend_dense<Pv, warps, stages>>(bytes);
  const dim3 grid((p.rows + warps * 16 - 1) / (warps * 16), p.heads);
  attend_dense<Pv, warps, stages><<<grid, warps * 32, bytes, stream>>>(p);
  CUDA_CHECK(cudaGetLastError());
}

}

// 12-warp CTAs (168 regs/thread, 0 spills) fit PvF16 (12x3/12x2) and PvInt8 (12x2); PvFp8 uses 8x3/4x3 for L1/MMA balance.
Shape pick_shape(Path path, const Device& device) {
  switch (path) {
    case Path::mma_int8_f16:
      return device.smem_per_sm >= Smem<PvF16, 3>::bytes + 1024 ? Shape{12, 3} : Shape{12, 2};
    case Path::mma_fp8:
      return device.smem_per_sm >= Smem<PvFp8, 3>::bytes + 1024 ? Shape{8, 3} : Shape{4, 3};
    case Path::mma_int8:
      return device.smem_per_sm >= Smem<PvInt8, 2>::bytes + 1024 ? Shape{12, 2} : Shape{4, 3};
  }
  return Shape{8, 3};
}

template <class Pv>
void dispatch(const Params& p, Shape shape, cudaStream_t stream) {
  switch (shape.warps * 10 + shape.stages) {
    case 43: return launch<Pv, 4, 3>(p, stream);
    case 83: return launch<Pv, 8, 3>(p, stream);
    case 122:
      if constexpr (!Pv::has_f16_buf) return launch<Pv, 12, 2>(p, stream);
      return launch<Pv, 8, 3>(p, stream);
    case 123:
      if constexpr (!Pv::has_f16_buf) return launch<Pv, 12, 3>(p, stream);
      return launch<Pv, 8, 3>(p, stream);
  }
  throw std::runtime_error("dense attention: no kernel for " + std::to_string(shape.warps) + " warps x " +
                           std::to_string(shape.stages) + " stages");
}

void run_dense(Path path, const Source& src, const std::int32_t* order, int rows, int heads, const DenseOperands& ops,
               Shape shape, __nv_bfloat16* out, cudaStream_t stream) {
  if (path == Path::mma_int8 && linear::device_sm() == 75)
    return turing::run_dense(src, order, rows, heads, ops, out, stream);
  auto make_params = [&](float pv_tau) {
    const float pv_eps = pv_tau > -120.f ? std::exp2(pv_tau) : 0.f;
    return Params{src, order, ops, rows, div_up(rows, tile), heads, out, pv_tau, pv_eps, true};
  };
  switch (path) {
    case Path::mma_int8_f16: return dispatch<PvF16>(make_params(PvF16::pv_tau), shape, stream);
    case Path::mma_fp8: return dispatch<PvFp8>(make_params(PvFp8::pv_tau), shape, stream);
    case Path::mma_int8: return dispatch<PvInt8>(make_params(PvInt8::pv_tau), shape, stream);
  }
}

}
