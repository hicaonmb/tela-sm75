// Turing (sm_75) INT8 GEMMs on mma.m8n8k16 s8 tensor cores with synchronous smem staging (no cp.async there).
// sm_80+ keeps the CUTLASS path in int8.cu; the dispatch is by cached compute capability.
#include "core/check.h"
#include "core/math.h"
#include "kernels/linear/blas.h"
#include "kernels/linear/linear.h"

#include <cuda_bf16.h>

#include <cstdint>
#include <stdexcept>
#include <string>

namespace h3::linear {
namespace turing {
namespace {

constexpr int k_threads = 256;
constexpr int k_bk = 64;
constexpr int k_pad = 16;  // 80-byte tile rows: an 8-row x 4-col-group fragment load hits 32 distinct banks
constexpr int k_stride = k_bk + k_pad;

// m8n8k16 fragment map (validated on sm_75): lane t holds A[row t/4][k (t%4)*4..+4] as one s8x4,
// B[k (t%4)*4..+4][n t/4] as one s8x4, and D[row t/4][n (t%4)*2+{0,1}] as two s32.
__device__ __forceinline__ void mma_s8(int (&d)[2], std::uint32_t a, std::uint32_t b) {
  asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
      : "+r"(d[0]), "+r"(d[1])
      : "r"(a), "r"(b));
}

struct PlainArgs {
  const std::int8_t* x = nullptr;
  const float* x_scale = nullptr;
  const std::int8_t* w = nullptr;
  const float* w_scale = nullptr;
  const __nv_bfloat16* bias = nullptr;
  __nv_bfloat16* y = nullptr;
  int m = 0, n = 0, k = 0;
};

struct GateArgs {
  const float* table = nullptr;
  int stride = 0;
  const norm::Range* ranges = nullptr;
  int count = 0, begin = 0;
  __nv_bfloat16* h = nullptr;  // in-place residual: read and written at the same element
};

// CTA 128x128 over (m, n); BK=128 (256 threads, warp 64x32) for large m, BK=64 with 128 threads
// (warp 64x64) for small m where the deeper tile's occupancy cost dominates. Autotune on sm_75:
// BK=128 is 1.85-1.95x the old BK=64/256t config at DiT shapes (84.7/84.4/79.6 vs 45.5/45.7/40.9
// TOPS on qkv/fc1/fc2), BK=64/128t is best at TE-like small m (93.0 TOPS at m=388).
// Gate=false writes y; Gate=true applies the ranged table and residual in place on h, matching the
// CUTLASS epilogue's op order bit for bit.
template <bool Gate, int BK, int THREADS>
__global__ void __launch_bounds__(THREADS) gemm_kernel(const PlainArgs p, const GateArgs g) {
  constexpr int k_stride = BK + k_pad;
  constexpr int k_mb = 8;                      // m8 bands per warp (warp m-tile 64)
  constexpr int k_nb = THREADS == 256 ? 4 : 8;  // n8 bands per warp (warp 64x32 or 64x64)
  __shared__ __align__(16) std::int8_t s_a[128 * k_stride];
  __shared__ __align__(16) std::int8_t s_b[128 * k_stride];

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int wm = (warp >> 2) * 64, wn = (warp & 3) * 32;
  const int wm_u = THREADS == 256 ? wm : (warp >> 1) * 64;
  const int wn_u = THREADS == 256 ? wn : (warp & 1) * 64;
  const int m0 = blockIdx.x * 128, n0 = blockIdx.y * 128;
  const int gid = lane >> 2, t4 = lane & 3;

  int acc[k_mb][k_nb][2] = {};
  for (int k0 = 0; k0 < p.k; k0 += BK) {
    __syncthreads();
    for (int i = tid; i < 128 * (BK / 16); i += THREADS) {
      constexpr int k_chunks = BK / 16;
      const int row = i / k_chunks, chunk = i % k_chunks, gcol = k0 + chunk * 16;
      uint4 av = {}, bv = {};
      if (m0 + row < p.m && gcol < p.k)
        av = *reinterpret_cast<const uint4*>(p.x + std::size_t(m0 + row) * p.k + gcol);
      if (n0 + row < p.n && gcol < p.k)
        bv = *reinterpret_cast<const uint4*>(p.w + std::size_t(n0 + row) * p.k + gcol);
      *reinterpret_cast<uint4*>(s_a + row * k_stride + chunk * 16) = av;
      *reinterpret_cast<uint4*>(s_b + row * k_stride + chunk * 16) = bv;
    }
    __syncthreads();
#pragma unroll
    for (int k16 = 0; k16 < BK / 16; ++k16) {
      std::uint32_t a[k_mb], b[k_nb];
#pragma unroll
      for (int mb = 0; mb < k_mb; ++mb)
        a[mb] = *reinterpret_cast<const std::uint32_t*>(s_a + (wm_u + mb * 8 + gid) * k_stride + k16 * 16 + t4 * 4);
#pragma unroll
      for (int nb = 0; nb < k_nb; ++nb)
        b[nb] = *reinterpret_cast<const std::uint32_t*>(s_b + (wn_u + nb * 8 + gid) * k_stride + k16 * 16 + t4 * 4);
#pragma unroll
      for (int mb = 0; mb < k_mb; ++mb)
#pragma unroll
        for (int nb = 0; nb < k_nb; ++nb) mma_s8(acc[mb][nb], a[mb], b[nb]);
    }
  }

#pragma unroll
  for (int mb = 0; mb < k_mb; ++mb) {
    const int r = m0 + wm_u + mb * 8 + gid;
    if (r >= p.m) continue;
    const float xs = p.x_scale[r];
    int mod = 0;
    const float* table_row = nullptr;
    __nv_bfloat16* out_row = nullptr;
    if constexpr (Gate) {
      const int actual = g.begin + r;
      for (int q = 0; q < g.count; ++q)
        if (actual >= g.ranges[q].begin && actual < g.ranges[q].end) mod = g.ranges[q].mod;
      table_row = g.table + std::size_t(mod) * g.stride;
      out_row = g.h + std::size_t(r) * p.n;
    }
#pragma unroll
    for (int nb = 0; nb < k_nb; ++nb) {
      const int c = n0 + wn_u + nb * 8 + t4 * 2;
      if (c >= p.n) continue;
      const bool pair = c + 1 < p.n;
      float t0 = __fmul_rn(__fmul_rn(static_cast<float>(acc[mb][nb][0]), xs), p.w_scale[c]);
      float t1 = 0.f;
      if (pair) t1 = __fmul_rn(__fmul_rn(static_cast<float>(acc[mb][nb][1]), xs), p.w_scale[c + 1]);
      if (p.bias) {
        t0 = __fadd_rn(t0, __bfloat162float(p.bias[c]));
        if (pair) t1 = __fadd_rn(t1, __bfloat162float(p.bias[c + 1]));
      }
      if constexpr (!Gate) {
        __nv_bfloat16* at = p.y + std::size_t(r) * p.n + c;
        if (pair) *reinterpret_cast<__nv_bfloat162*>(at) = __floats2bfloat162_rn(t0, t1);
        else *at = __float2bfloat16_rn(t0);
      } else {
        // WithBias rounds to bf16 before the gate multiply; multiply_add contracts to one fma.
        const float gv0 = __bfloat162float(__float2bfloat16_rn(t0));
        __nv_bfloat16* at = out_row + c;
        if (pair) {
          const float gv1 = __bfloat162float(__float2bfloat16_rn(t1));
          const float2 hv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(at));
          *reinterpret_cast<__nv_bfloat162*>(at) =
              __floats2bfloat162_rn(__fmaf_rn(gv0, table_row[c], hv.x), __fmaf_rn(gv1, table_row[c + 1], hv.y));
        } else {
          *at = __float2bfloat16_rn(__fmaf_rn(gv0, table_row[c], __bfloat162float(*at)));
        }
      }
    }
  }
}

struct SwiGLUArgs {
  const std::int8_t* x = nullptr;
  const float* x_scale = nullptr;
  const std::int8_t* w = nullptr;  // 2h rows: [0, h) gate, [h, 2h) up
  const float* w_scale = nullptr;
  const __nv_bfloat16* bias = nullptr;
  __nv_bfloat16* y = nullptr;  // m x h
  int m = 0, h = 0, k = 0;
};

// CTA 64x64 over the h-space output; warp = 16 rows of one half (gate or up). Dequantized halves stage through
// smem in 32-row rounds (unioned over the freed k tiles) so swiglu sees both halves of every element.
template <int BK>
__global__ void __launch_bounds__(k_threads) gemm_swiglu_kernel(const SwiGLUArgs p) {
  constexpr int k_wstride = BK + 16;  // 16B-aligned rows for uint4 smem staging
  constexpr int k_stage_stride = 68;  // 64 cols + 4-float pad keeps staged rows 16-byte aligned
  union Smem {
    struct {
      std::int8_t a[64 * (BK + 16)];
      std::int8_t b_gate[64 * (BK + 16)];
      std::int8_t b_up[64 * (BK + 16)];
    } tiles;
    struct {
      float gate[32 * k_stage_stride];
      float up[32 * k_stage_stride];
    } stage;
  };
  __shared__ __align__(16) Smem smem;

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int band = warp & 3, half = warp >> 2;
  const int wm = band * 16;
  const int m0 = blockIdx.x * 64, n0 = blockIdx.y * 64;
  const int gid = lane >> 2, t4 = lane & 3;
  // Tile loads are half-agnostic: every thread fills both B tiles from their fixed bases, so a half=0 warp can
  // never write gate data into the up tile. Only staging and fragment reads select a half.
  const std::int8_t* w_up = p.w + std::int64_t(p.h) * p.k;
  const float* ws_half = p.w_scale + (half ? p.h : 0);
  const __nv_bfloat16* bias_half = p.bias ? p.bias + (half ? p.h : 0) : nullptr;

  int acc[2][8][2] = {};
  for (int k0 = 0; k0 < p.k; k0 += BK) {
    __syncthreads();
    for (int i = tid; i < 64 * (BK / 16); i += k_threads) {
      constexpr int k_chunks = BK / 16;
      const int row = i / k_chunks, chunk = i % k_chunks, gcol = k0 + chunk * 16;
      uint4 av = {}, bv0 = {}, bv1 = {};
      if (m0 + row < p.m && gcol < p.k)
        av = *reinterpret_cast<const uint4*>(p.x + std::size_t(m0 + row) * p.k + gcol);
      if (gcol < p.k) {
        bv0 = *reinterpret_cast<const uint4*>(p.w + std::size_t(n0 + row) * p.k + gcol);
        bv1 = *reinterpret_cast<const uint4*>(w_up + std::size_t(n0 + row) * p.k + gcol);
      }
      *reinterpret_cast<uint4*>(smem.tiles.a + row * k_wstride + chunk * 16) = av;
      *reinterpret_cast<uint4*>(smem.tiles.b_gate + row * k_wstride + chunk * 16) = bv0;
      *reinterpret_cast<uint4*>(smem.tiles.b_up + row * k_wstride + chunk * 16) = bv1;
    }
    __syncthreads();
#pragma unroll
    for (int k16 = 0; k16 < BK / 16; ++k16) {
      std::uint32_t a[2], b[8];
#pragma unroll
      for (int mb = 0; mb < 2; ++mb)
        a[mb] = *reinterpret_cast<const std::uint32_t*>(smem.tiles.a + (wm + mb * 8 + gid) * k_wstride + k16 * 16 + t4 * 4);
      const std::int8_t* bs = half ? smem.tiles.b_up : smem.tiles.b_gate;
#pragma unroll
      for (int nb = 0; nb < 8; ++nb)
        b[nb] = *reinterpret_cast<const std::uint32_t*>(bs + (nb * 8 + gid) * k_wstride + k16 * 16 + t4 * 4);
#pragma unroll
      for (int mb = 0; mb < 2; ++mb)
#pragma unroll
        for (int nb = 0; nb < 8; ++nb) mma_s8(acc[mb][nb], a[mb], b[nb]);
    }
  }

  // Round r: bands 2r and 2r+1 stage CTA rows [32r, 32r+32); then every thread folds its 8 columns.
  // The top barrier ends the prior round's staging reads (and the k-loop's tile reads) before the union is reused.
  for (int round = 0; round < 2; ++round) {
    __syncthreads();
    if ((band >> 1) == round) {
      float* dst = half ? smem.stage.up : smem.stage.gate;
      const int local_row = (band & 1) * 16;
#pragma unroll
      for (int mb = 0; mb < 2; ++mb) {
        const int r = m0 + wm + mb * 8 + gid;
        if (r >= p.m) continue;
        const float xs = p.x_scale[r];
        const int sr = local_row + mb * 8 + gid;
#pragma unroll
        for (int nb = 0; nb < 8; ++nb) {
          const int c = nb * 8 + t4 * 2;
          const float2 ws = *reinterpret_cast<const float2*>(ws_half + n0 + c);
          float b0 = 0.f, b1 = 0.f;
          if (bias_half) {
            const float2 bp = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(bias_half + n0 + c));
            b0 = bp.x, b1 = bp.y;
          }
          // Match dual_swiglu_kernel's contraction: (acc * xs) * ws + bias folds the add into one fma.
          dst[sr * k_stage_stride + c] = __fmaf_rn(__fmul_rn(static_cast<float>(acc[mb][nb][0]), xs), ws.x, b0);
          dst[sr * k_stage_stride + c + 1] = __fmaf_rn(__fmul_rn(static_cast<float>(acc[mb][nb][1]), xs), ws.y, b1);
        }
      }
    }
    __syncthreads();
    const int gr = m0 + round * 32 + tid / 8;
    if (gr >= p.m) continue;
    const int col = (tid & 7) * 8;
    const float* gp = smem.stage.gate + (tid / 8) * k_stage_stride + col;
    const float* up = smem.stage.up + (tid / 8) * k_stage_stride + col;
    uint4 vo;
    __nv_bfloat162* po = reinterpret_cast<__nv_bfloat162*>(&vo);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 gv = *reinterpret_cast<const float2*>(gp + 2 * i);
      const float2 uv = *reinterpret_cast<const float2*>(up + 2 * i);
      const float g0 = __fdividef(gv.x, 1.f + __expf(-gv.x));
      const float g1 = __fdividef(gv.y, 1.f + __expf(-gv.y));
      po[i] = __floats2bfloat162_rn(g0 * uv.x, g1 * uv.y);
    }
    *reinterpret_cast<uint4*>(p.y + std::size_t(gr) * p.h + n0 + col) = vo;
  }
}

}

void multiply(const Coded& x, const Weight& w, __nv_bfloat16* y, cudaStream_t stream) {
  if (w.rows % 2 != 0) throw std::invalid_argument("int8 turing multiply: output width must be even for paired bf16 stores");
  const PlainArgs p{.x = static_cast<const std::int8_t*>(x.codes),
                    .x_scale = x.scale,
                    .w = static_cast<const std::int8_t*>(w.codes),
                    .w_scale = w.scale,
                    .bias = w.bias,
                    .y = y,
                    .m = x.rows,
                    .n = w.rows,
                    .k = w.cols};
  const GateArgs g{};
  const dim3 grid(div_up(p.m, 128), div_up(p.n, 128));
  if (p.m >= 1024) gemm_kernel<false, 128, 256><<<grid, 256, 0, stream>>>(p, g);
  else gemm_kernel<false, 64, 128><<<grid, 128, 0, stream>>>(p, g);
  CUDA_CHECK(cudaGetLastError());
}

void multiply_gate(const Coded& x, const Weight& w, const Gate& gate, cudaStream_t stream) {
  const PlainArgs p{.x = static_cast<const std::int8_t*>(x.codes),
                    .x_scale = x.scale,
                    .w = static_cast<const std::int8_t*>(w.codes),
                    .w_scale = w.scale,
                    .bias = w.bias,
                    .y = nullptr,
                    .m = x.rows,
                    .n = w.rows,
                    .k = w.cols};
  const GateArgs g{.table = gate.table,
                   .stride = gate.stride,
                   .ranges = gate.ranges,
                   .count = gate.count,
                   .begin = gate.begin,
                   .h = gate.h + std::size_t(gate.begin) * w.rows};
  const dim3 grid(div_up(p.m, 128), div_up(p.n, 128));
  if (p.m >= 1024) gemm_kernel<true, 128, 256><<<grid, 256, 0, stream>>>(p, g);
  else gemm_kernel<true, 64, 128><<<grid, 128, 0, stream>>>(p, g);
  CUDA_CHECK(cudaGetLastError());
}

void multiply_swiglu(const Coded& x, const Weight& w, __nv_bfloat16* y, cudaStream_t stream) {
  const SwiGLUArgs p{.x = static_cast<const std::int8_t*>(x.codes),
                     .x_scale = x.scale,
                     .w = static_cast<const std::int8_t*>(w.codes),
                     .w_scale = w.scale,
                     .bias = w.bias,
                     .y = y,
                     .m = x.rows,
                     .h = w.rows / 2,
                     .k = w.cols};
  const dim3 grid(div_up(p.m, 64), div_up(p.h, 64));
  if (p.m >= 1024) gemm_swiglu_kernel<128><<<grid, k_threads, 0, stream>>>(p);
  else gemm_swiglu_kernel<64><<<grid, k_threads, 0, stream>>>(p);
  CUDA_CHECK(cudaGetLastError());
}

}
}