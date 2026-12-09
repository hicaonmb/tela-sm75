#include "kernels/attn/common/ptx.cuh"
#include "kernels/common/l2.cuh"
#include "kernels/flash/flash.h"
#include "kernels/linear/blas.h"

#include "core/check.h"
#include "core/math.h"

#include <cuda_fp16.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace h3::flash {

#if H3_HAVE_FLASH_SM75
// Vendored FlashAttention-2 sm75 forward path (flash_turing.cu), selected on compute capability 7.5 below.
namespace turing {
void attend(const Args& args, cudaStream_t stream);
}
#endif

namespace {

constexpr int k_tile = 64;
constexpr float log2_e = 1.4426950408889634f;

using namespace h3::attn::ptx;

// D=72 pads to 176 B/row (44 banks = 12 mod 32) for conflict-free 8-row smem strides; D=64/128 use swizzle_xor8 at 0 byte overhead.
template <int D>
constexpr int k_pad = (D == 72) ? 80 : D;

template <int D>
constexpr int k_row_bytes = (D == 72) ? 176 : (k_pad<D> * 2);

template <int D>
__device__ __forceinline__ uint32_t swizzle(int r, int c) {
  if constexpr (D == 72) {
    return uint32_t(r * k_row_bytes<D> + (c << 4));
  } else {
    return swizzle_xor8(r, c, k_row_bytes<D>);
  }
}

template <class T>
struct Traits;

template <>
struct Traits<__nv_bfloat16> {
  using Vec2 = __nv_bfloat162;
  static __device__ __forceinline__ float to_f(const __nv_bfloat16& v) { return __bfloat162float(v); }
  static __device__ __forceinline__ __nv_bfloat16 from_f(float v) { return __float2bfloat16_rn(v); }
  static __device__ __forceinline__ float2 to_f2(Vec2 v) { return __bfloat1622float2(v); }
  static __device__ __forceinline__ Vec2 from_f2(float a, float b) { return __floats2bfloat162_rn(a, b); }
  static __device__ __forceinline__ uint32_t pack2(float a, float b) { return pack_bf16(a, b); }
  static __device__ __forceinline__ void mma(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    mma_bf16(d, a, b0, b1);
  }
};

template <>
struct Traits<__half> {
  using Vec2 = __half2;
  static __device__ __forceinline__ float to_f(const __half& v) { return __half2float(v); }
  static __device__ __forceinline__ __half from_f(float v) { return __float2half_rn(v); }
  static __device__ __forceinline__ float2 to_f2(Vec2 v) { return __half22float2(v); }
  static __device__ __forceinline__ Vec2 from_f2(float a, float b) { return __floats2half2_rn(a, b); }
  static __device__ __forceinline__ uint32_t pack2(float a, float b) { return pack_f16(a, b); }
  static __device__ __forceinline__ void mma(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    mma_f16(d, a, b0, b1);
  }
};

template <int D, class T>
__device__ __forceinline__ void copy_head(T* dst, const T* src, int lane, T* dst2 = nullptr) {
  if constexpr (D == 64) {
    const uint32_t v = reinterpret_cast<const uint32_t*>(src)[lane];
    reinterpret_cast<uint32_t*>(dst)[lane] = v;
    if (dst2 != nullptr) reinterpret_cast<uint32_t*>(dst2)[lane] = v;
  } else if constexpr (D == 128) {
    const uint2 v = reinterpret_cast<const uint2*>(src)[lane];
    reinterpret_cast<uint2*>(dst)[lane] = v;
    if (dst2 != nullptr) reinterpret_cast<uint2*>(dst2)[lane] = v;
  } else {
    if (lane < D / 8) {
      const uint4 v = reinterpret_cast<const uint4*>(src)[lane];
      reinterpret_cast<uint4*>(dst)[lane] = v;
      if (dst2 != nullptr) reinterpret_cast<uint4*>(dst2)[lane] = v;
    }
  }
}

template <int D, class T>
__device__ __forceinline__ float rope_elem(const float* frow, const float2* s_rope, int p, int d) {
  if (d < p) {
    const float2 cs = s_rope[d];
    return fmaf(frow[d], cs.x, -(frow[d + p] * cs.y));
  }
  if (d < 2 * p) {
    const float2 cs = s_rope[d - p];
    return fmaf(frow[d - p], cs.y, frow[d] * cs.x);
  }
  return frow[d];
}

template <int D, class T>
__global__ void __launch_bounds__(256) prepare_kernel(Args a) {
  using Tr = Traits<T>;
  using Vec2 = typename Tr::Vec2;
  constexpr int warps = 8;
  __shared__ float fmem[warps][D];
  __shared__ float2 s_rope[D / 2];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int r = blockIdx.x;
  const int slot = blockIdx.y * warps + warp;
  const int total_heads = a.q_heads + a.kv_heads + (a.kv_out != nullptr ? a.kv_heads : 0);
  const bool has_rope = (a.rope != nullptr && a.rope_pairs > 0);

  if (has_rope) {
    if (r < a.rows && tid < a.rope_pairs) s_rope[tid] = a.rope[std::size_t(r) * a.rope_pairs + tid];
    __syncthreads();
  }
  if (r >= a.rows || slot >= total_heads) return;

  const bool paired_qk = (a.q_heads == a.kv_heads && a.kv_out == nullptr);
  bool is_q = false;
  int h = 0;
  if (paired_qk) {
    is_q = (slot & 1) == 0;
    h = slot >> 1;
  } else if (slot >= a.q_heads + a.kv_heads) {
    h = slot - a.q_heads - a.kv_heads;
    const T* src = reinterpret_cast<const T*>(a.v) + std::size_t(r) * a.row_stride + std::size_t(h) * a.head_stride;
    T* dst = reinterpret_cast<T*>(a.kv_out) + (std::size_t(a.kv_heads + h) * a.rows + r) * D;
    copy_head<D, T>(dst, src, lane);
    return;
  } else {
    is_q = slot < a.q_heads;
    h = is_q ? slot : slot - a.q_heads;
  }

  if (is_q && a.norm == Norm::none && !has_rope) return;

  T* ptr = reinterpret_cast<T*>(is_q ? a.q : a.k) + std::size_t(r) * a.row_stride + std::size_t(h) * a.head_stride;
  T* kv_dst = (!is_q && a.kv_out != nullptr) ? (reinterpret_cast<T*>(a.kv_out) + (std::size_t(h) * a.rows + r) * D) : nullptr;

  if (!is_q && a.norm == Norm::none && !has_rope) {
    if (kv_dst != nullptr) copy_head<D, T>(kv_dst, ptr, lane);
    return;
  }

  float ss = 0.f;
  if constexpr (D == 64) {
    const float2 fv = Tr::to_f2(reinterpret_cast<const Vec2*>(ptr)[lane]);
    ss = fv.x * fv.x + fv.y * fv.y;
    float inv = 1.f;
    if (a.norm != Norm::none) {
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
      inv = rsqrtf(ss * (1.f / 64.f) + a.eps);
    }
    float x0 = fv.x, x1 = fv.y;
    if (a.norm == Norm::rms) {
      x0 *= inv;
      x1 *= inv;
    } else if (a.norm == Norm::rms_weight) {
      const float2 wv = Tr::to_f2(reinterpret_cast<const Vec2*>(is_q ? a.q_norm : a.k_norm)[lane]);
      x0 = x0 * inv * wv.x;
      x1 = x1 * inv * wv.y;
    }
    if (!has_rope) {
      const Vec2 out = Tr::from_f2(x0, x1);
      reinterpret_cast<Vec2*>(ptr)[lane] = out;
      if (kv_dst != nullptr) reinterpret_cast<Vec2*>(kv_dst)[lane] = out;
      return;
    }
    fmem[warp][2 * lane] = x0;
    fmem[warp][2 * lane + 1] = x1;
    __syncwarp();
    const int p = a.rope_pairs;
    const Vec2 out = Tr::from_f2(rope_elem<D, T>(fmem[warp], s_rope, p, 2 * lane),
                                 rope_elem<D, T>(fmem[warp], s_rope, p, 2 * lane + 1));
    reinterpret_cast<Vec2*>(ptr)[lane] = out;
    if (kv_dst != nullptr) reinterpret_cast<Vec2*>(kv_dst)[lane] = out;
  } else if constexpr (D == 128) {
    const uint2 raw = reinterpret_cast<const uint2*>(ptr)[lane];
    const Vec2* v2 = reinterpret_cast<const Vec2*>(&raw);
    const float2 f0 = Tr::to_f2(v2[0]);
    const float2 f1 = Tr::to_f2(v2[1]);
    ss = f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y;
    float inv = 1.f;
    if (a.norm != Norm::none) {
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
      inv = rsqrtf(ss * (1.f / 128.f) + a.eps);
    }
    float x0 = f0.x, x1 = f0.y, x2 = f1.x, x3 = f1.y;
    if (a.norm == Norm::rms) {
      x0 *= inv;
      x1 *= inv;
      x2 *= inv;
      x3 *= inv;
    } else if (a.norm == Norm::rms_weight) {
      const uint2 wraw = reinterpret_cast<const uint2*>(is_q ? a.q_norm : a.k_norm)[lane];
      const Vec2* w2 = reinterpret_cast<const Vec2*>(&wraw);
      const float2 wf0 = Tr::to_f2(w2[0]);
      const float2 wf1 = Tr::to_f2(w2[1]);
      x0 = x0 * inv * wf0.x;
      x1 = x1 * inv * wf0.y;
      x2 = x2 * inv * wf1.x;
      x3 = x3 * inv * wf1.y;
    }
    if (!has_rope) {
      uint2 out;
      auto* op = reinterpret_cast<Vec2*>(&out);
      op[0] = Tr::from_f2(x0, x1);
      op[1] = Tr::from_f2(x2, x3);
      reinterpret_cast<uint2*>(ptr)[lane] = out;
      if (kv_dst != nullptr) reinterpret_cast<uint2*>(kv_dst)[lane] = out;
      return;
    }
    fmem[warp][4 * lane] = x0;
    fmem[warp][4 * lane + 1] = x1;
    fmem[warp][4 * lane + 2] = x2;
    fmem[warp][4 * lane + 3] = x3;
    __syncwarp();
    const int p = a.rope_pairs;
    uint2 out;
    auto* op = reinterpret_cast<Vec2*>(&out);
    op[0] = Tr::from_f2(rope_elem<D, T>(fmem[warp], s_rope, p, 4 * lane),
                        rope_elem<D, T>(fmem[warp], s_rope, p, 4 * lane + 1));
    op[1] = Tr::from_f2(rope_elem<D, T>(fmem[warp], s_rope, p, 4 * lane + 2),
                        rope_elem<D, T>(fmem[warp], s_rope, p, 4 * lane + 3));
    reinterpret_cast<uint2*>(ptr)[lane] = out;
    if (kv_dst != nullptr) reinterpret_cast<uint2*>(kv_dst)[lane] = out;
  } else {
    __shared__ __align__(16) T bmem[warps][D];
    if (lane < D / 8) reinterpret_cast<uint4*>(bmem[warp])[lane] = reinterpret_cast<const uint4*>(ptr)[lane];
    __syncwarp();
    float vals[3];
#pragma unroll
    for (int i = 0; i < 3; ++i) {
      const int d = lane + i * 32;
      if (d < D) {
        const float x = Tr::to_f(bmem[warp][d]);
        vals[i] = x;
        ss += x * x;
      }
    }
    float inv = 1.f;
    if (a.norm != Norm::none) {
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
      inv = rsqrtf(ss / float(D) + a.eps);
    }
    const T* w = (a.norm == Norm::rms_weight) ? reinterpret_cast<const T*>(is_q ? a.q_norm : a.k_norm) : nullptr;
#pragma unroll
    for (int i = 0; i < 3; ++i) {
      const int d = lane + i * 32;
      if (d < D) {
        float x = vals[i];
        if (a.norm == Norm::rms) x *= inv;
        else if (a.norm == Norm::rms_weight) x = x * inv * Tr::to_f(w[d]);
        fmem[warp][d] = x;
      }
    }
    __syncwarp();
    if (has_rope) {
      const int p = a.rope_pairs;
      for (int j = lane; j < p; j += 32) {
        const float2 cs = s_rope[j];
        const float x1 = fmem[warp][j];
        const float x2 = fmem[warp][j + p];
        bmem[warp][j] = Tr::from_f(x1 * cs.x - x2 * cs.y);
        bmem[warp][j + p] = Tr::from_f(x2 * cs.x + x1 * cs.y);
      }
      for (int d = 2 * p + lane; d < D; d += 32) bmem[warp][d] = Tr::from_f(fmem[warp][d]);
    } else {
      for (int d = lane; d < D; d += 32) bmem[warp][d] = Tr::from_f(fmem[warp][d]);
    }
    __syncwarp();
    copy_head<D, T>(ptr, bmem[warp], lane, kv_dst);
  }
}

template <int D, int k_iters, class T>
__device__ __forceinline__ void compute_qk(uint32_t k_smem, const uint32_t (&qa)[k_iters][4], int k_key_in_16,
                                           int k_chunk_half, float (&s)[8][4]) {
  using Tr = Traits<T>;
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
  uint32_t b[2][4];
  ldsm4(b[0], k_smem + swizzle<D>(k_key_in_16, k_chunk_half));
#pragma unroll
  for (int kc = 0; kc < k_iters; ++kc) {
#pragma unroll
    for (int nt2 = 0; nt2 < 4; ++nt2) {
      const int cur = (kc * 4 + nt2) & 1;
      const int nxt_idx = kc * 4 + nt2 + 1;
      if (nxt_idx < k_iters * 4) {
        const int nkc = nxt_idx >> 2;
        const int nnt2 = nxt_idx & 3;
        ldsm4(b[cur ^ 1], k_smem + swizzle<D>(nnt2 * 16 + k_key_in_16, 2 * nkc + k_chunk_half));
      }
      Tr::mma(s[2 * nt2], qa[kc], b[cur][0], b[cur][1]);
      Tr::mma(s[2 * nt2 + 1], qa[kc], b[cur][2], b[cur][3]);
    }
  }
}

template <int o_ntiles>
__device__ __forceinline__ void online_softmax_rescale(const float (&s)[8][4], float scale_log2, float (&m)[2],
                                                       float (&l)[2], float (&o)[o_ntiles][4]) {
  float top[2] = {-3e38f, -3e38f};
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    top[0] = fmaxf(top[0], fmaxf(s[nt][0], s[nt][1]));
    top[1] = fmaxf(top[1], fmaxf(s[nt][2], s[nt][3]));
  }
  bool up[2];
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    top[r] = fmaxf(top[r], __shfl_xor_sync(0xffffffffu, top[r], 1));
    top[r] = fmaxf(top[r], __shfl_xor_sync(0xffffffffu, top[r], 2));
    top[r] *= scale_log2;
    up[r] = top[r] > m[r];
  }
  if (__any_sync(0xffffffffu, up[0] || up[1])) {
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const float alpha = up[r] ? ex2(m[r] - top[r]) : 1.f;
      m[r] = up[r] ? top[r] : m[r];
      l[r] *= alpha;
#pragma unroll
      for (int nt = 0; nt < o_ntiles; ++nt) {
        o[nt][2 * r] *= alpha;
        o[nt][2 * r + 1] *= alpha;
      }
    }
  }
}

template <class T>
__device__ __forceinline__ void pack_p_chunk(const float (&s)[8][4], int kk, float scale_log2, float ref0, float ref1,
                                             float (&sum)[2], uint32_t (&pa)[4]) {
  using Tr = Traits<T>;
  const int n0 = 2 * kk, n1 = n0 + 1;
  const float p00 = ex2(fmaf(s[n0][0], scale_log2, ref0));
  const float p01 = ex2(fmaf(s[n0][1], scale_log2, ref0));
  const float p02 = ex2(fmaf(s[n0][2], scale_log2, ref1));
  const float p03 = ex2(fmaf(s[n0][3], scale_log2, ref1));
  const float p10 = ex2(fmaf(s[n1][0], scale_log2, ref0));
  const float p11 = ex2(fmaf(s[n1][1], scale_log2, ref0));
  const float p12 = ex2(fmaf(s[n1][2], scale_log2, ref1));
  const float p13 = ex2(fmaf(s[n1][3], scale_log2, ref1));
  sum[0] += p00 + p01;
  sum[0] += p10 + p11;
  sum[1] += p02 + p03;
  sum[1] += p12 + p13;
  pa[0] = Tr::pack2(p00, p01);
  pa[1] = Tr::pack2(p02, p03);
  pa[2] = Tr::pack2(p10, p11);
  pa[3] = Tr::pack2(p12, p13);
}

template <int D, int k_iters, int o_ntiles, class T>
__device__ __forceinline__ void accumulate_pv_interleaved(uint32_t v_smem, const float (&s)[8][4], float scale_log2,
                                                          const float (&m)[2], float (&l)[2], int v_key_in_16,
                                                          int v_chunk_half, uint32_t (&pa0)[4], float (&sum)[2],
                                                          float (&o)[o_ntiles][4]) {
  using Tr = Traits<T>;
  const float ref0 = -m[0], ref1 = -m[1];
  uint32_t pa[2][4];
#pragma unroll
  for (int i = 0; i < 4; ++i) pa[0][i] = pa0[i];
  uint32_t b[2][4];
  ldsm4_t(b[0], v_smem + swizzle<D>(v_key_in_16, v_chunk_half));
#pragma unroll
  for (int kk = 0; kk < 4; ++kk) {
    const int pcur = kk & 1;
#pragma unroll
    for (int dp = 0; dp < k_iters; ++dp) {
      const int idx = kk * k_iters + dp;
      const int bcur = idx & 1;
      const int nxt = idx + 1;
      if (nxt < 4 * k_iters) {
        const int nkk = nxt / k_iters;
        const int ndp = nxt - nkk * k_iters;
        ldsm4_t(b[bcur ^ 1], v_smem + swizzle<D>(16 * nkk + v_key_in_16, 2 * ndp + v_chunk_half));
      }
      if (dp == 0 && kk + 1 < 4) {
        pack_p_chunk<T>(s, kk + 1, scale_log2, ref0, ref1, sum, pa[pcur ^ 1]);
      }
      Tr::mma(o[2 * dp], pa[pcur], b[bcur][0], b[bcur][1]);
      Tr::mma(o[2 * dp + 1], pa[pcur], b[bcur][2], b[bcur][3]);
    }
  }
  l[0] += sum[0];
  l[1] += sum[1];
}

// SMEM rings: D=64 uses 3 stages (48 KB), D=72 uses 2 (44 KB, min_ctas=1 at 8 warps for 0 spills), D=128 uses 3 half-tile slots (48 KB).
template <int D, int warps>
constexpr int kv_stages_for = (D == 64) ? 3 : (D == 72 ? 2 : 0);

template <int D, int warps>
constexpr int smem_bytes_for =
    (D == 128) ? (3 * k_tile * k_row_bytes<D>) : (kv_stages_for<D, warps> * 2 * k_tile * k_row_bytes<D>);

template <int D, int warps>
constexpr int min_ctas_for = (D == 64) ? 2 : ((D == 72 && warps == 8) ? 1 : (warps == 4 ? 2 : 1));

template <int D, int warps, bool is_causal, class T>
__global__ void __launch_bounds__(warps * 32, (min_ctas_for<D, warps>)) attend_kernel(Args a, int max_tiles) {
  using Tr = Traits<T>;
  using Vec2 = typename Tr::Vec2;
  constexpr int D_pad = k_pad<D>;
  constexpr int threads = warps * 32;
  constexpr int Br = warps * 16;
  constexpr int chunks = D_pad / 8;
  constexpr int valid_chunks = D / 8;
  constexpr int k_iters = D_pad / 16;
  constexpr int o_ntiles = D_pad / 8;
  constexpr int out_ntiles = D / 8;
  constexpr int half_bytes = k_tile * k_row_bytes<D>;
  constexpr int stages = kv_stages_for<D, warps>;
  const float scale_log2 = (1.f / sqrtf(float(D))) * log2_e;

  extern __shared__ __align__(128) unsigned char smem[];
  __shared__ int seg_info[4];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gid = lane >> 2;
  const int t4 = lane & 3;
  const int h = blockIdx.y;
  const int kv_h = h / (a.q_heads / a.kv_heads);
  const int tile_idx = is_causal ? (max_tiles - 1 - int(blockIdx.x)) : int(blockIdx.x);

  int seg_begin = 0, seg_end = a.rows, q_local0 = tile_idx * Br;
  if (a.segments != nullptr && a.segment_count > 1) {
    if (tid == 0) {
      int acc = 0, sb = 0, se = 0, ql = -1;
      for (int s = 0; s < a.segment_count; ++s) {
        const int b = a.segments[s];
        const int e = a.segments[s + 1];
        const int nt = (e - b + Br - 1) / Br;
        if (tile_idx < acc + nt) {
          sb = b;
          se = e;
          ql = (tile_idx - acc) * Br;
          break;
        }
        acc += nt;
      }
      seg_info[0] = sb;
      seg_info[1] = se;
      seg_info[2] = ql;
    }
    __syncthreads();
    seg_begin = seg_info[0];
    seg_end = seg_info[1];
    q_local0 = seg_info[2];
    if (q_local0 < 0) return;
  } else {
    if (q_local0 >= seg_end) return;
  }

  const int seg_len = seg_end - seg_begin;
  const uint32_t base = to_smem(smem);

  const T* q_ptr = reinterpret_cast<const T*>(a.q);
  const T* k_ptr = reinterpret_cast<const T*>(a.k);
  const T* v_ptr = reinterpret_cast<const T*>(a.v);
  const T* p_ptr = reinterpret_cast<const T*>(a.prefix);
  T* o_ptr = reinterpret_cast<T*>(a.out);

  const T* q_seg = q_ptr + std::size_t(seg_begin) * a.row_stride + std::size_t(h) * a.head_stride;
  {
    constexpr int q_chunks = Br * chunks;
#pragma unroll
    for (int idx = tid; idx < q_chunks; idx += threads) {
      const int r = idx / chunks;
      const int c = idx - r * chunks;
      const int ql = q_local0 + r;
      const bool valid = (ql < seg_len) && (c < valid_chunks);
      const T* src = valid ? (q_seg + std::size_t(ql) * a.row_stride + c * 8) : q_seg;
      cp_async16_z(base + swizzle<D>(r, c), src, valid ? 16 : 0);
    }
    cp_commit();
    cp_wait<0>();
    __syncthreads();
  }

  uint32_t qa[k_iters][4];
  {
    const int row_in_16 = ((lane >> 3) & 1) * 8 + (lane & 7);
    const int half = lane >> 4;
#pragma unroll
    for (int kc = 0; kc < k_iters; ++kc)
      ldsm4(qa[kc], base + swizzle<D>(warp * 16 + row_in_16, 2 * kc + half));
  }
  __syncthreads();

  const int prefix_rows = (is_causal && p_ptr != nullptr && a.prefix_rows > 0) ? a.prefix_rows : 0;
  const int n_prefix_tiles = is_causal ? ((prefix_rows + k_tile - 1) / k_tile) : 0;
  const int max_seg_k = is_causal ? min(seg_len, q_local0 + Br) : seg_len;
  const int n_seg_tiles = (max_seg_k + k_tile - 1) / k_tile;
  const int total_tiles = n_prefix_tiles + n_seg_tiles;

  const T* pk_base = (is_causal && prefix_rows > 0) ? (p_ptr + std::size_t(kv_h) * prefix_rows * D) : k_ptr;
  const T* pv_base = (is_causal && prefix_rows > 0) ? (p_ptr + std::size_t(a.kv_heads + kv_h) * prefix_rows * D) : v_ptr;
  const T* sk_base = k_ptr + std::size_t(seg_begin) * a.row_stride + std::size_t(kv_h) * a.head_stride;
  const T* sv_base = v_ptr + std::size_t(seg_begin) * a.row_stride + std::size_t(kv_h) * a.head_stride;

  constexpr int kv_chunks = k_tile * chunks;
  constexpr int kv_steps = (kv_chunks + threads - 1) / threads;

  auto issue_tile = [&](const T* src_base, int k0, int row_limit, std::size_t stride, uint32_t slot_base) {
    const bool full_rows = (k0 + k_tile <= row_limit);
    const T* tile_ptr = src_base + std::size_t(k0) * stride;
#pragma unroll
    for (int st = 0; st < kv_steps; ++st) {
      const int idx = tid + st * threads;
      if (kv_chunks % threads != 0 && idx >= kv_chunks) break;
      const int r = idx / chunks;
      const int c = idx - r * chunks;
      const bool valid = (full_rows || (k0 + r < row_limit)) && (c < valid_chunks);
      const T* src = valid ? (tile_ptr + std::size_t(r) * stride + c * 8) : src_base;
      cp_async16_z(slot_base + swizzle<D>(r, c), src, valid ? 16 : 0);
    }
  };

  auto issue_half = [&](int t, bool is_v, uint32_t slot_base) {
    if constexpr (is_causal) {
      if (t < n_prefix_tiles) {
        issue_tile(is_v ? pv_base : pk_base, t * k_tile, prefix_rows, std::size_t(D), slot_base);
        return;
      }
    }
    const int j = is_causal ? (t - n_prefix_tiles) : t;
    issue_tile(is_v ? sv_base : sk_base, j * k_tile, seg_len, a.row_stride, slot_base);
  };

  float o[o_ntiles][4];
#pragma unroll
  for (int nt = 0; nt < o_ntiles; ++nt) o[nt][0] = o[nt][1] = o[nt][2] = o[nt][3] = 0.f;
  float m[2] = {-3e38f, -3e38f};
  float l[2] = {0.f, 0.f};

  const int q_row_0 = q_local0 + warp * 16 + gid;
  const int q_row_1 = q_row_0 + 8;
  const int k_key_in_16 = (lane >> 4) * 8 + (lane & 7);
  const int k_chunk_half = (lane >> 3) & 1;
  const int v_key_in_16 = ((lane >> 3) & 1) * 8 + (lane & 7);
  const int v_chunk_half = lane >> 4;

  auto apply_mask = [&](int t, float (&s)[8][4]) {
    if constexpr (is_causal) {
      if (t < n_prefix_tiles) {
        const int k0 = t * k_tile;
        if (k0 + k_tile > prefix_rows) {
#pragma unroll
          for (int nt = 0; nt < 8; ++nt) {
            const int c0 = k0 + nt * 8 + 2 * t4;
            if (c0 >= prefix_rows) s[nt][0] = s[nt][2] = -INFINITY;
            if (c0 + 1 >= prefix_rows) s[nt][1] = s[nt][3] = -INFINITY;
          }
        }
        return;
      }
      const int k0 = (t - n_prefix_tiles) * k_tile;
      if (k0 + k_tile - 1 > q_local0) {
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          const int c0 = k0 + nt * 8 + 2 * t4;
          const int c1 = c0 + 1;
          if (c0 > q_row_0 || c0 >= seg_len) s[nt][0] = -INFINITY;
          if (c1 > q_row_0 || c1 >= seg_len) s[nt][1] = -INFINITY;
          if (c0 > q_row_1 || c0 >= seg_len) s[nt][2] = -INFINITY;
          if (c1 > q_row_1 || c1 >= seg_len) s[nt][3] = -INFINITY;
        }
      }
    } else {
      const int k0 = t * k_tile;
      if (k0 + k_tile > seg_len) {
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          const int c0 = k0 + nt * 8 + 2 * t4;
          if (c0 >= seg_len) s[nt][0] = s[nt][2] = -INFINITY;
          if (c0 + 1 >= seg_len) s[nt][1] = s[nt][3] = -INFINITY;
        }
      }
    }
  };

  if constexpr (stages > 0) {
    constexpr int stage_bytes = 2 * half_bytes;
#pragma unroll
    for (int st = 0; st < stages - 1; ++st) {
      if (st < total_tiles) {
        const uint32_t sbase = base + uint32_t(st * stage_bytes);
        issue_half(st, false, sbase);
        issue_half(st, true, sbase + half_bytes);
      }
      cp_commit();
    }
    int slot = 0, next_slot = stages - 1;
    for (int t = 0; t < total_tiles; ++t) {
      cp_wait<stages - 2>();
      __syncthreads();
      if (t + stages - 1 < total_tiles) {
        const uint32_t nbase = base + uint32_t(next_slot * stage_bytes);
        issue_half(t + stages - 1, false, nbase);
        issue_half(t + stages - 1, true, nbase + half_bytes);
      }
      cp_commit();
      next_slot = (next_slot + 1 == stages) ? 0 : (next_slot + 1);

      const uint32_t cur = base + uint32_t(slot * stage_bytes);
      float s[8][4];
      compute_qk<D, k_iters, T>(cur, qa, k_key_in_16, k_chunk_half, s);
      apply_mask(t, s);
      online_softmax_rescale<o_ntiles>(s, scale_log2, m, l, o);
      uint32_t pa0[4];
      float sum[2] = {0.f, 0.f};
      pack_p_chunk<T>(s, 0, scale_log2, -m[0], -m[1], sum, pa0);
      accumulate_pv_interleaved<D, k_iters, o_ntiles, T>(cur + half_bytes, s, scale_log2, m, l, v_key_in_16,
                                                         v_chunk_half, pa0, sum, o);
      slot = (slot + 1 == stages) ? 0 : (slot + 1);
    }
    cp_wait<0>();
  } else {
    if (total_tiles > 0) issue_half(0, false, base);
    cp_commit();
    if (total_tiles > 0) issue_half(0, true, base + half_bytes);
    cp_commit();

    int sk = 0, sv = 1, sf = 2;
    for (int t = 0; t < total_tiles; ++t) {
      cp_wait<1>();
      __syncthreads();
      if (t + 1 < total_tiles) issue_half(t + 1, false, base + uint32_t(sf * half_bytes));
      cp_commit();

      float s[8][4];
      compute_qk<D, k_iters, T>(base + uint32_t(sk * half_bytes), qa, k_key_in_16, k_chunk_half, s);
      apply_mask(t, s);
      online_softmax_rescale<o_ntiles>(s, scale_log2, m, l, o);
      uint32_t pa0[4];
      float sum[2] = {0.f, 0.f};
      pack_p_chunk<T>(s, 0, scale_log2, -m[0], -m[1], sum, pa0);

      cp_wait<1>();
      __syncthreads();
      if (t + 1 < total_tiles) issue_half(t + 1, true, base + uint32_t(sk * half_bytes));
      cp_commit();

      accumulate_pv_interleaved<D, k_iters, o_ntiles, T>(base + uint32_t(sv * half_bytes), s, scale_log2, m, l,
                                                         v_key_in_16, v_chunk_half, pa0, sum, o);
      const int old_sk = sk, old_sv = sv, old_sf = sf;
      sk = old_sf;
      sv = old_sk;
      sf = old_sv;
    }
    cp_wait<0>();
  }

#pragma unroll
  for (int r = 0; r < 2; ++r) {
    l[r] += __shfl_xor_sync(0xffffffffu, l[r], 1);
    l[r] += __shfl_xor_sync(0xffffffffu, l[r], 2);
  }
#pragma unroll
  for (int rr = 0; rr < 2; ++rr) {
    const int ql = q_local0 + warp * 16 + gid + 8 * rr;
    if (ql >= seg_len) continue;
    const int qg = seg_begin + ql;
    const float inv = 1.f / l[rr];
    T* dst = o_ptr + std::size_t(qg) * (a.q_heads * D) + std::size_t(h) * D + 2 * t4;
#pragma unroll
    for (int nt = 0; nt < out_ntiles; ++nt) {
      *reinterpret_cast<Vec2*>(dst + nt * 8) = Tr::from_f2(o[nt][2 * rr] * inv, o[nt][2 * rr + 1] * inv);
    }
  }
}

int smem_per_sm_for_current_device() {
  static std::atomic<int> cache[16]{};
  int dev = 0;
  CUDA_CHECK(cudaGetDevice(&dev));
  if (dev >= 0 && dev < 16) {
    const int smem = cache[dev].load(std::memory_order_relaxed);
    if (smem > 0) return smem;
  }
  int smem = 0;
  CUDA_CHECK(cudaDeviceGetAttribute(&smem, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev));
  if (dev >= 0 && dev < 16) cache[dev].store(smem, std::memory_order_relaxed);
  return smem;
}

template <int D, int warps, bool is_causal, class T>
void launch_attend(const Args& a, cudaStream_t stream) {
  constexpr int bytes = smem_bytes_for<D, warps>;
  if constexpr (bytes >= 32 * 1024) configure_smem<attend_kernel<D, warps, is_causal, T>, true>(bytes);
  constexpr int Br = warps * 16;
  const int segs = (a.segments != nullptr && a.segment_count > 0) ? a.segment_count : 1;
  const int max_tiles = (a.rows + segs * (Br - 1)) / Br;
  if (max_tiles <= 0) return;
  const dim3 grid(max_tiles, a.q_heads);
  attend_kernel<D, warps, is_causal, T><<<grid, warps * 32, bytes, stream>>>(a, max_tiles);
  CUDA_CHECK(cudaGetLastError());
}

template <int D, class T>
void run_for_dim(const Args& a, cudaStream_t stream) {
  const bool need_prepare = (a.norm != Norm::none) || (a.rope != nullptr && a.rope_pairs > 0) || (a.kv_out != nullptr);
  if (need_prepare) {
    const int total_heads = a.q_heads + a.kv_heads + (a.kv_out != nullptr ? a.kv_heads : 0);
    const dim3 grid(a.rows, (total_heads + 7) / 8);
    prepare_kernel<D, T><<<grid, 256, 0, stream>>>(a);
    CUDA_CHECK(cudaGetLastError());
  }

  // D<=72 uses 8 warps (Br=128) when 2 CTAs fit in SMEM; D=128 uses 4 warps (Br=64) so 2 CTAs fit in 100 KB SMEM at 0 spills.
  if constexpr (D == 128) {
    if (a.mask == Mask::causal) launch_attend<128, 4, true, T>(a, stream);
    else launch_attend<128, 4, false, T>(a, stream);
    return;
  } else {
    if (smem_per_sm_for_current_device() >= 2 * smem_bytes_for<D, 8> + 1024) {
      if (a.mask == Mask::causal) launch_attend<D, 8, true, T>(a, stream);
      else launch_attend<D, 8, false, T>(a, stream);
      return;
    }
    if (a.mask == Mask::causal) launch_attend<D, 4, true, T>(a, stream);
    else launch_attend<D, 4, false, T>(a, stream);
  }
}

template <class T>
void dispatch_dtype(const Args& args, cudaStream_t stream) {
  switch (args.head_dim) {
    case 64: return run_for_dim<64, T>(args, stream);
    case 72: return run_for_dim<72, T>(args, stream);
    case 128: return run_for_dim<128, T>(args, stream);
  }
  throw std::invalid_argument("flash::attend: unsupported head_dim " + std::to_string(args.head_dim));
}

}

void run_prepare(const Args& a, cudaStream_t stream) {
  const int total_heads = a.q_heads + a.kv_heads + (a.kv_out != nullptr ? a.kv_heads : 0);
  const dim3 grid(a.rows, (total_heads + 7) / 8);
  switch (a.head_dim) {
    case 64:
      if (a.dtype == Dtype::fp16) prepare_kernel<64, __half><<<grid, 256, 0, stream>>>(a);
      else prepare_kernel<64, __nv_bfloat16><<<grid, 256, 0, stream>>>(a);
      break;
    case 72:
      if (a.dtype == Dtype::fp16) prepare_kernel<72, __half><<<grid, 256, 0, stream>>>(a);
      else prepare_kernel<72, __nv_bfloat16><<<grid, 256, 0, stream>>>(a);
      break;
    default:
      if (a.dtype == Dtype::fp16) prepare_kernel<128, __half><<<grid, 256, 0, stream>>>(a);
      else prepare_kernel<128, __nv_bfloat16><<<grid, 256, 0, stream>>>(a);
      break;
  }
  CUDA_CHECK(cudaGetLastError());
}

void attend(const Args& args, cudaStream_t stream) {
  if (args.rows <= 0) return;
  if (args.q == nullptr || args.k == nullptr || args.v == nullptr || args.out == nullptr)
    throw std::invalid_argument("flash::attend: null q, k, v or out pointer");
  if (args.q_heads <= 0 || args.kv_heads <= 0 || args.q_heads % args.kv_heads != 0)
    throw std::invalid_argument("flash::attend: invalid q_heads/kv_heads (" + std::to_string(args.q_heads) + "/" +
                                std::to_string(args.kv_heads) + ")");
  if (args.rope != nullptr && (args.rope_pairs < 0 || 2 * args.rope_pairs > args.head_dim))
    throw std::invalid_argument("flash::attend: invalid rope_pairs " + std::to_string(args.rope_pairs));
  if (args.norm == Norm::rms_weight && (args.q_norm == nullptr || args.k_norm == nullptr))
    throw std::invalid_argument("flash::attend: Norm::rms_weight requires q_norm and k_norm");

#if H3_HAVE_FLASH_SM75
  if (linear::device_sm() == 75) return turing::attend(args, stream);
#endif

  if (args.dtype == Dtype::fp16) dispatch_dtype<__half>(args, stream);
  else dispatch_dtype<__nv_bfloat16>(args, stream);
}

}
