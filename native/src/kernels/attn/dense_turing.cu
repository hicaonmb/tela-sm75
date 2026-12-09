// Turing (sm_75) dense attention for the mma_int8 path: m8n8k16 s8 Q·Kᵀ and u8×s8 P·V with the same
// online-softmax/tau-skip semantics as dense.cu's PvInt8 branch. prepare_dense's transposed V tile and
// row-major K tile make every B fragment a plain aligned u32 gmem load (L1 absorbs the warp reuse). The P
// A-fragment layout (4 consecutive keys per lane) is a transpose of the QK D-layout, so P stages through a
// per-warp smem tile; no cp.async pipeline exists on sm_75 anyway.
#include "kernels/attn/common/ptx.cuh"
#include "kernels/attn/phases.h"
#include "kernels/attn/rows.cuh"

#include "core/check.h"
#include "core/math.h"

#include <cuda_bf16.h>

#include <cmath>
#include <cstdint>

namespace h3::attn::turing {
namespace {

using namespace h3::attn::ptx;

constexpr int k_warps = 4;
constexpr int k_block_rows = k_warps * 16;
constexpr int k_q_stride = head_dim + 16;  // 144B Q rows: 8 row-blocks x 4 col-groups hit 32 distinct banks
constexpr int k_p_stride = tile + 4;       // 68-float P rows keep the float4 fragment reads 16B aligned
constexpr float k_scale_log2 = 0.08838834764831845f * 1.4426950408889634f;
constexpr float k_shift = 7.99435344f, k_tau = -12.5f;

// m8n8k16 fragment map (validated on sm_75): lane t holds A[row t/4][k (t%4)*4..+4], B[k (t%4)*4..+4][n t/4],
// and D[row t/4][n (t%4)*2+{0,1}].
__device__ __forceinline__ void mma_s8_8x16(int (&d)[2], std::uint32_t a, std::uint32_t b) {
  asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
      : "+r"(d[0]), "+r"(d[1])
      : "r"(a), "r"(b));
}

__device__ __forceinline__ void mma_u8s8_8x16(int (&d)[2], std::uint32_t a, std::uint32_t b) {
  asm("mma.sync.aligned.m8n8k16.row.col.s32.u8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
      : "+r"(d[0]), "+r"(d[1])
      : "r"(a), "r"(b));
}

struct Params {
  Source src;
  const std::int32_t* order;
  DenseOperands ops;
  int rows, tiles, heads;
  __nv_bfloat16* out;
};

__global__ void __launch_bounds__(k_warps * 32)
attend_dense_turing_kernel(const Params p) {
  __shared__ std::int8_t q8[k_warps][16 * k_q_stride];
  __shared__ float qscale[k_warps][16];
  __shared__ float p_stage[k_warps][16 * k_p_stride];

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int h = blockIdx.y, row0 = blockIdx.x * k_block_rows + warp * 16;
  const int gid = lane >> 2, t4 = lane & 3;

  // ---- Q: pre-quantized operands load straight into fragments; otherwise absmax-quantize the rotated source ----
  std::uint32_t qa[2][8];
  float qs[2];
  bool any_query = false;
  if (p.ops.q) {
#pragma unroll
    for (int rb = 0; rb < 2; ++rb) {
      const int r = row0 + rb * 8 + gid;
      const bool ok = r < p.rows;
      const float sc = ok ? p.ops.q_scale[std::size_t(h) * p.rows + r] : -1.f;
      if (ok && sc >= 0.f) {
        any_query = true;
#pragma unroll
        for (int kc = 0; kc < 8; ++kc)
          qa[rb][kc] = *reinterpret_cast<const std::uint32_t*>(
              p.ops.q + (std::size_t(h) * p.rows + r) * head_dim + kc * 16 + t4 * 4);
      } else {
#pragma unroll
        for (int kc = 0; kc < 8; ++kc) qa[rb][kc] = 0u;
      }
      qs[rb] = sc;
    }
  } else {
    std::int8_t* q8w = q8[warp];
    for (int i = 0; i < 16; ++i) {
      const int r = row0 + i, e = r < p.rows ? p.order[std::size_t(h) * p.rows + r] : -1;
      float x[4] = {0.f, 0.f, 0.f, 0.f};
      if (e >= 0 && e < p.src.queries) {
        any_query = true;
        load_head_row(p.src.q, p.src.q_norm, p.src, e, h, lane, x);
      }
      rotate(x, lane);  // Hadamard convrot: matches prepare_dense's rotated K, so Q·Kᵀ is rotation-invariant.
      const float a = warp_absmax4(x);
      const float inv = a > 0.f ? 127.f / a : 0.f;
      *reinterpret_cast<std::uint32_t*>(q8w + i * k_q_stride + 4 * lane) =
          pack_s8x4(x[0] * inv, x[1] * inv, x[2] * inv, x[3] * inv);
      if (lane == 0) qscale[warp][i] = (e >= 0 && e < p.src.queries) ? a * (k_scale_log2 / 127.f) : -1.f;
    }
    __syncwarp();
#pragma unroll
    for (int rb = 0; rb < 2; ++rb)
#pragma unroll
      for (int kc = 0; kc < 8; ++kc)
        qa[rb][kc] = *reinterpret_cast<const std::uint32_t*>(q8w + (rb * 8 + gid) * k_q_stride + kc * 16 + t4 * 4);
    qs[0] = qscale[warp][gid];
    qs[1] = qscale[warp][gid + 8];
  }

  const unsigned live_q = (qs[0] >= 0.f ? 1u : 0u) | (qs[1] >= 0.f ? 2u : 0u);
  qs[0] = fmaxf(qs[0], 0.f);
  qs[1] = fmaxf(qs[1], 0.f);
  if (!__syncthreads_or(any_query)) return;

  const std::int8_t* k_base = p.ops.k + std::size_t(h) * p.tiles * tile * head_dim;
  const float2* k_scale = p.ops.k_scale + std::size_t(h) * p.tiles * tile;
  const std::int8_t* v_base = static_cast<const std::int8_t*>(p.ops.v) + std::size_t(h) * p.tiles * tile * head_dim;
  const float* v_peak = p.ops.v_peak + std::size_t(h) * p.tiles * head_dim;

  float o[16][2][2] = {};
  float m[2] = {-INFINITY, -INFINITY};
  float c[2] = {-INFINITY, -INFINITY};
  float l[2] = {0.f, 0.f};

  for (int t = 0; t < p.tiles; ++t) {
    // ---- Q·Kᵀ: 2 row-blocks x 8 key-blocks x 8 head-dim chunks; scores dequantized per key column ----
    float sc[2][8][2];
#pragma unroll
    for (int rb = 0; rb < 2; ++rb)
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) {
        int s[2] = {0, 0};
        // prepare_dense stores K rows and their scales at slot_of(key), a fixed bit permutation of the
        // 16-key groups; the fragment key here is kb*8+gid, so address through the same map.
        const std::int8_t* krow = k_base + (std::size_t(t) * tile + slot_of(kb * 8 + gid)) * head_dim;
#pragma unroll
        for (int kc = 0; kc < 8; ++kc) {
          const std::uint32_t b = *reinterpret_cast<const std::uint32_t*>(krow + kc * 16 + t4 * 4);
          mma_s8_8x16(s, qa[rb][kc], b);
        }
        const float4 kq = *reinterpret_cast<const float4*>(k_scale + std::size_t(t) * tile + slot_of(kb * 8 + t4 * 2));
        // The 0x4B400000 add makes I2F exact and the fmaf's +offset cancels it per key: scales differ
        // across keys, so a plain I2F would leave a key-dependent bias in every score comparison.
        sc[rb][kb][0] = fmaf(__int_as_float(int(unsigned(s[0]) + 0x4B400000u)), kq.x, kq.y);
        sc[rb][kb][1] = fmaf(__int_as_float(int(unsigned(s[1]) + 0x4B400000u)), kq.z, kq.w);
      }

    // ---- tile max + tau skip (same decisions as dense.cu's PvInt8 branch) ----
    float top[2] = {-3e38f, -3e38f};
#pragma unroll
    for (int rb = 0; rb < 2; ++rb)
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) {
        top[rb] = fmaxf(top[rb], sc[rb][kb][0]);
        top[rb] = fmaxf(top[rb], sc[rb][kb][1]);
      }
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      top[r] = fmaxf(top[r], __shfl_xor_sync(0xffffffffu, top[r], 1));
      top[r] = fmaxf(top[r], __shfl_xor_sync(0xffffffffu, top[r], 2)) * qs[r];
    }
    if (!__any_sync(0xffffffffu,
                    ((live_q & 1u) && top[0] > m[0] + k_tau) || ((live_q & 2u) && top[1] > m[1] + k_tau)))
      continue;

    float alpha[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const float ref = fmaxf(m[r] - 20.f, top[r]);
      alpha[r] = ex2(c[r] - ref);
      c[r] = ref;
      m[r] = fmaxf(m[r], ref);
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) {
        sc[r][kb][0] = ex2(fmaf(sc[r][kb][0], qs[r], k_shift - ref));
        sc[r][kb][1] = ex2(fmaf(sc[r][kb][1], qs[r], k_shift - ref));
      }
    }

    // ---- P -> u8 A fragments: stage through smem, then reload 4-consecutive-key float4s ----
    float* pst = p_stage[warp];
#pragma unroll
    for (int rb = 0; rb < 2; ++rb)
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) {
        pst[(rb * 8 + gid) * k_p_stride + kb * 8 + t4 * 2] = sc[rb][kb][0];
        pst[(rb * 8 + gid) * k_p_stride + kb * 8 + t4 * 2 + 1] = sc[rb][kb][1];
      }
    __syncwarp();
    std::uint32_t a_frag[2][4];
    float rowsum[2] = {0.f, 0.f};
#pragma unroll
    for (int rb = 0; rb < 2; ++rb)
#pragma unroll
      for (int kc = 0; kc < 4; ++kc) {
        const float4 pv =
            *reinterpret_cast<const float4*>(pst + (rb * 8 + gid) * k_p_stride + kc * 16 + t4 * 4);
        a_frag[rb][kc] = pack_u8(pv.x, pv.y, pv.z, pv.w);
        rowsum[rb] += float(__dp4a(a_frag[rb][kc], 0x01010101u, 0u));
      }
    __syncwarp();
#pragma unroll
    for (int r = 0; r < 2; ++r) l[r] = fmaf(l[r], alpha[r], rowsum[r]);

    // ---- P·V: 16 col-blocks x 2 row-blocks x 4 key chunks; V^T tile makes B fragments plain u32 loads ----
#pragma unroll
    for (int cb = 0; cb < 16; ++cb) {
      const float2 unit = *reinterpret_cast<const float2*>(v_peak + std::size_t(t) * head_dim + cb * 8 + t4 * 2);
      const std::int8_t* vcol = v_base + std::size_t(t) * tile * head_dim + (cb * 8 + gid) * tile;
#pragma unroll
      for (int rb = 0; rb < 2; ++rb) {
        int d[2] = {0, 0};
#pragma unroll
        for (int kc = 0; kc < 4; ++kc) {
          const std::uint32_t b = *reinterpret_cast<const std::uint32_t*>(vcol + kc * 16 + t4 * 4);
          mma_u8s8_8x16(d, a_frag[rb][kc], b);
        }
        o[cb][rb][0] = fmaf(o[cb][rb][0], alpha[rb], static_cast<float>(d[0]) * unit.x);
        o[cb][rb][1] = fmaf(o[cb][rb][1], alpha[rb], static_cast<float>(d[1]) * unit.y);
      }
    }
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
    __nv_bfloat16* dst = p.out + std::size_t(e) * (p.heads * head_dim) + h * head_dim + t4 * 2;
#pragma unroll
    for (int cb = 0; cb < 16; ++cb) {
      *reinterpret_cast<__nv_bfloat162*>(dst + cb * 8) =
          __floats2bfloat162_rn(o[cb][rr][0] * inv * (1.f / 127.f), o[cb][rr][1] * inv * (1.f / 127.f));
    }
  }
}

}

void run_dense(const Source& src, const std::int32_t* order, int rows, int heads, const DenseOperands& ops,
               __nv_bfloat16* out, cudaStream_t stream) {
  const int tiles = div_up(rows, tile);
  const Params p{.src = src, .order = order, .ops = ops, .rows = rows, .tiles = tiles, .heads = heads, .out = out};
  const dim3 grid(div_up(rows, k_block_rows), heads);
  attend_dense_turing_kernel<<<grid, k_warps * 32, 0, stream>>>(p);
  CUDA_CHECK(cudaGetLastError());
}

}