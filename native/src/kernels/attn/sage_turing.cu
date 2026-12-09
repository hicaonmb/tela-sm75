// Turing (sm_75) DiT dense attention through the vendored SageAttention2 sm75 fork (M2: int8 QK +
// u8P x s8V PV, per-thread reference path). The reference kernel is full-attention only with
// head_dim 128, which is exactly the DiT shape: Q/K pass through tela's norm+rope, V stays raw, and
// the sage front-end does its own per-thread quantization + Hadamard + K anchor.
//
// Memory-gated production path: K is quantized per row-chunk into a full-length int8 buffer (the
// vendored quant_k kernel takes global row/scale-block offsets), V is quantized once straight from
// tela's strided bf16 source, and Q/O stream through chunk-sized bf16/fp16 buffers. Peak workspace
// stays ~0.43 GB at production DiT shapes (15.8k rows x 56 heads), where the unchunked fp16 q/k/v/o
// copies (~0.97 GB) would OOM a 22 GB card mid-stream. sage_ws_bytes() previews the peak so callers
// can gate on memory instead of row count.
#include "kernels/attn/phases.h"
#include "kernels/attn/rows.cuh"

#include "core/arena.h"
#include "core/check.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <mutex>

// Vendored sage entry points (torch-free section of qk_int8_pv_int8_cuda.cu).
namespace sage_sm75 {
void m2_ws_sizes(int B, int Hq, int Hkv, int Lq, int Lk, int D, std::size_t &q_i8, std::size_t &k_i8,
                 std::size_t &v_i8, std::size_t &q_sc, std::size_t &k_sc, std::size_t &v_sc,
                 std::size_t &anchor, std::size_t &total);
void m2_attn(const void *q, const void *k, const void *v, void *out, int B, int Hq, int Hkv, int Lq, int Lk,
             int D, float sm_scale, std::byte *ws, cudaStream_t stream);
void m2_anchor_bf16(const void *k, void *anchor, int B, int Hkv, int Lk, int D, std::int64_t sb,
                    std::int64_t sh, std::int64_t sn, cudaStream_t stream);
void m2_quant_v_half(const void *v, void *v_i8, void *v_sc, int B, int Hkv, int Lk, int D, std::int64_t sb,
                     std::int64_t sh, std::int64_t sn, cudaStream_t stream);
void m2_quant_k_chunk(const void *k_chunk, void *k_i8, void *k_sc, const void *anchor, int B, int Hkv,
                      int Lk_chunk, int Lk_full, int c0, int D, int cta_k, int rot, bool anchor_preapplied,
                      cudaStream_t stream);
void m2_quant_q_chunk(const void *q_chunk, void *q_i8, void *q_sc, int B, int Hq, int Lq_chunk, int Lq_full,
                      int D, int c0, int rot, cudaStream_t stream);
void m2_attn_only(const void *q_i8, const void *q_sc, const void *k_i8, const void *k_sc, const void *v_i8,
                  const void *v_sc, void *out, int B, int Hq, int Hkv, int Lq, int Lk, int D, float sm_scale,
                  cudaStream_t stream);
}

namespace h3::attn::turing {

constexpr int k_block = 256;    // 8 warps; one warp per (row, head) unit
constexpr int k_sage_chunk = 4096;

int sage_chunk_rows();

namespace {

std::size_t align256(std::size_t x) { return (x + 255) & ~std::size_t(255); }

// Per-device grow-only workspace; allocations live in core::Arena so this file never calls cudaMalloc.
std::mutex g_ws_mutex;
Arena g_ws[64];
// Scratch Arena for fp16 K/V staging (released after each quantization to cap peak workspace).
Arena g_ws_stage[64];

void *ensure_ws(int dev, std::size_t bytes) {
  std::lock_guard<std::mutex> lock(g_ws_mutex);
  if (dev < 0 || dev >= 64) throw std::runtime_error("sage turing: device index out of range");
  if (g_ws[dev].capacity() < bytes && !g_ws[dev].try_resize(bytes))
    throw std::runtime_error("sage turing: workspace allocation failed (" + std::to_string(bytes) + " bytes)");
  return g_ws[dev].at(0);
}

// Rows [r0, r1) x heads -> HND bf16 chunk buffers. q/k get norm+rope; invalid rows stay zero.
__global__ void sage_convert_kernel(const Source src, const std::int32_t *order, int rows, int heads, int r0,
                                    int r1, int chunk_rows, bool do_q, bool do_k, bool do_v,
                                    const std::int32_t *anchor, __nv_bfloat16 *q_chunk,
                                    __nv_bfloat16 *k_chunk, __half *v16) {
  const int warps = k_block / 32;
  const int lane = threadIdx.x & 31;
  const int total = (r1 - r0) * heads;
  for (int unit = blockIdx.x * warps + (threadIdx.x >> 5); unit < total; unit += gridDim.x * warps) {
    const int r = r0 + unit / heads;
    const int h = unit % heads;
    const int e = order != nullptr ? order[std::size_t(h) * rows + r] : r;
    const bool ok = e >= 0 && e < src.queries;
    float xq[4] = {0.f, 0.f, 0.f, 0.f}, xk[4] = {0.f, 0.f, 0.f, 0.f}, xv[4] = {0.f, 0.f, 0.f, 0.f};
    if (ok) {
      if (do_q) load_head_row(src.q, src.q_norm, src, e, h, lane, xq);
      if (do_k) {
        load_head_row(src.k, src.k_norm, src, e, h, lane, xk);
        // Pre-subtract the anchor row (roped K) so the chunked quantizer never dereferences a global
        // anchor index inside a chunk-local buffer; process_k then runs with centering disabled.
        if (anchor != nullptr) {
          const int ai = anchor[h];
          if (ai >= 0 && ai < src.queries) {
            float xa[4] = {0.f, 0.f, 0.f, 0.f};
            load_head_row(src.k, src.k_norm, src, ai, h, lane, xa);
            for (int i = 0; i < 4; ++i) xk[i] -= xa[i];
          }
        }
      }
      if (do_v)
        unpack_bf16x4(*reinterpret_cast<const uint2 *>(src.v + std::size_t(e) * src.row_stride +
                                                       std::size_t(h) * src.head_stride + 4 * lane),
                      xv);
    }
    if (do_q) {
      uint2 o = {};
      __nv_bfloat16 *ov = reinterpret_cast<__nv_bfloat16 *>(&o);
#pragma unroll
      for (int i = 0; i < 4; ++i) ov[i] = __float2bfloat16_rn(xq[i]);
      const std::size_t dst = (std::size_t(h) * chunk_rows + (r - r0)) * head_dim + 4 * lane;
      *reinterpret_cast<uint2 *>(q_chunk + dst) = o;
    }
    if (do_k) {
      uint2 o = {};
      __nv_bfloat16 *ov = reinterpret_cast<__nv_bfloat16 *>(&o);
#pragma unroll
      for (int i = 0; i < 4; ++i) ov[i] = __float2bfloat16_rn(xk[i]);
      const std::size_t dst = (std::size_t(h) * chunk_rows + (r - r0)) * head_dim + 4 * lane;
      *reinterpret_cast<uint2 *>(k_chunk + dst) = o;
    }
    if (do_v) {
      uint2 o = {};
      __half *hv = reinterpret_cast<__half *>(&o);
#pragma unroll
      for (int i = 0; i < 4; ++i) hv[i] = __float2half_rn(xv[i]);
      const std::size_t dst = (std::size_t(h) * chunk_rows + (r - r0)) * head_dim + 4 * lane;
      *reinterpret_cast<uint2 *>(v16 + dst) = o;
    }
  }
}

// o16 chunk (HND fp16, chunk_rows rows) -> out rows [r0, r0+chunk_rows); mirrors dense_turing's indexing.
__global__ void sage_convert_out_kernel(const __half *o16, const std::int32_t *order, int rows, int heads,
                                        int r0, int chunk_rows, int queries, __nv_bfloat16 *out) {
  const int warps = k_block / 32;
  const int lane = threadIdx.x & 31;
  const int total = chunk_rows * heads;
  const std::size_t width = std::size_t(heads) * head_dim;
  for (int unit = blockIdx.x * warps + (threadIdx.x >> 5); unit < total; unit += gridDim.x * warps) {
    const int r = r0 + unit / heads;
    const int h = unit % heads;
    const int e = order != nullptr ? order[std::size_t(h) * rows + r] : r;
    if (e < 0 || e >= queries) continue;
    const std::size_t src_i = (std::size_t(h) * chunk_rows + (r - r0)) * head_dim + 4 * lane;
    const uint2 in = *reinterpret_cast<const uint2 *>(o16 + src_i);
    const __half *iv = reinterpret_cast<const __half *>(&in);
    uint2 ov = {};
    __nv_bfloat16 *o = reinterpret_cast<__nv_bfloat16 *>(&ov);
#pragma unroll
    for (int i = 0; i < 4; ++i) o[i] = __float2bfloat16_rn(__half2float(iv[i]));
    *reinterpret_cast<uint2 *>(out + std::size_t(e) * width + std::size_t(h) * head_dim + 4 * lane) = ov;
  }
}

}  // namespace

// Host-side preview of run_sage_dense's peak workspace for a (rows, heads) call, so callers can
// gate on memory rather than row count (heads multiplies every copy).
std::size_t sage_ws_bytes(int rows, int heads) {
  const int cl = std::min(rows, k_sage_chunk);
  const int cta_k = (rows > 1024) ? 128 : 64;
  const std::size_t padded_n = ((std::max(rows, 1) + cta_k - 1) / cta_k) * cta_k;
  const std::size_t chunk_n = align256(std::size_t(cl) * heads * head_dim * 2);
  const std::size_t o16_n = align256(((std::size_t(cl) + 127) / 128) * 128 * heads * head_dim * 2);
  std::size_t q_i8, k_i8, v_i8, q_sc, k_sc, v_sc, anchor, fused_total;
  sage_sm75::m2_ws_sizes(1, heads, heads, cl, rows, head_dim, q_i8, k_i8, v_i8, q_sc, k_sc, v_sc, anchor,
                         fused_total);
  return align256(std::size_t(rows) * heads * head_dim) + align256(std::size_t(heads) * head_dim * padded_n) +
         align256(std::size_t(heads) * ((rows + cta_k - 1) / cta_k) * 4 * 4) +
         align256(std::size_t(heads) * head_dim * 4) + align256(std::size_t(heads) * 4) +
         2 * chunk_n + align256(std::size_t(rows) * heads * head_dim * 2) + q_i8 + q_sc + o16_n;
}

int sage_chunk_rows() { return k_sage_chunk; }

void run_sage_dense(const Source &src, const std::int32_t *order, int rows, int heads, __nv_bfloat16 *out,
                    cudaStream_t stream) {
  int dev = 0;
  CUDA_CHECK(cudaGetDevice(&dev));
  const int cl = std::min(rows, k_sage_chunk);
  const int cta_k = (rows > 1024) ? 128 : 64;
  const int rot = (rows <= 256) ? 4 : 128;  // DISPATCH_C128's rule on the full kv length.
  const std::size_t padded_n = ((std::max(rows, 1) + cta_k - 1) / cta_k) * cta_k;
  const std::size_t k_i8_n = align256(std::size_t(rows) * heads * head_dim);
  const std::size_t v_i8_n = align256(std::size_t(heads) * head_dim * padded_n);
  const std::size_t k_sc_n = align256(std::size_t(heads) * ((rows + cta_k - 1) / cta_k) * 4 * 4);
  const std::size_t v_sc_n = align256(std::size_t(heads) * head_dim * 4);
  const std::size_t anchor_n = align256(std::size_t(heads) * 4);
  const std::size_t chunk_n = align256(std::size_t(cl) * heads * head_dim * 2);
  const std::size_t v16_n = align256(std::size_t(rows) * heads * head_dim * 2);
  const std::size_t q_i8_n = align256(std::size_t(cl) * heads * head_dim);
  const std::size_t q_sc_n = align256(std::size_t(heads) * ((cl + 127) / 128) * 32 * 4);
  const std::size_t o16_n = align256(((std::size_t(cl) + 127) / 128) * 128 * heads * head_dim * 2);
  std::byte *ws = static_cast<std::byte *>(
      ensure_ws(dev, k_i8_n + v_i8_n + k_sc_n + v_sc_n + anchor_n + 2 * chunk_n + v16_n + q_i8_n + q_sc_n + o16_n));
  std::int8_t *k_i8 = reinterpret_cast<std::int8_t *>(ws);
  std::int8_t *v_i8 = reinterpret_cast<std::int8_t *>(ws + k_i8_n);
  float *k_sc = reinterpret_cast<float *>(ws + k_i8_n + v_i8_n);
  float *v_sc = reinterpret_cast<float *>(reinterpret_cast<std::byte *>(k_sc) + k_sc_n);
  std::int32_t *anchor = reinterpret_cast<std::int32_t *>(reinterpret_cast<std::byte *>(v_sc) + v_sc_n);
  __nv_bfloat16 *q_chunk = reinterpret_cast<__nv_bfloat16 *>(ws + k_i8_n + v_i8_n + k_sc_n + v_sc_n + anchor_n);
  __nv_bfloat16 *k_chunk = q_chunk + std::size_t(cl) * heads * head_dim;
  __half *v16 = reinterpret_cast<__half *>(reinterpret_cast<std::byte *>(k_chunk) + chunk_n);
  std::int8_t *q_i8 = reinterpret_cast<std::int8_t *>(reinterpret_cast<std::byte *>(v16) + v16_n);
  float *q_sc = reinterpret_cast<float *>(reinterpret_cast<std::byte *>(q_i8) + q_i8_n);
  __half *o16 = reinterpret_cast<__half *>(reinterpret_cast<std::byte *>(q_sc) + q_sc_n);

  // tela's qkv source is strided ([rows][3*width] with per-head slices): batch stride is unused
  // (B=1), head stride and row stride come straight from the Source layout.
  const std::int64_t sb = 0, sh = src.head_stride, sn = src.row_stride;
  const int warps = k_block / 32;
  auto blocks_for = [&](int n_units) { return (n_units + warps - 1) / warps; };

  // Anchor + V: V quantizes from fp16 (the vendored quant_v only supports fp16; its bf16 path is
  // broken), converted once into a contiguous HND fp16 buffer.
  sage_sm75::m2_anchor_bf16(src.k, anchor, 1, heads, rows, head_dim, sb, sh, sn, stream);
  sage_convert_kernel<<<blocks_for(rows * heads), k_block, 0, stream>>>(src, order, rows, heads, 0, rows, rows,
                                                                        false, false, true, nullptr, nullptr,
                                                                        nullptr, v16);
  CUDA_CHECK(cudaGetLastError());
  sage_sm75::m2_quant_v_half(v16, v_i8, v_sc, 1, heads, rows, head_dim, std::int64_t(rows) * heads * head_dim,
                             std::int64_t(rows) * head_dim, head_dim, stream);

  // K quantized per row-chunk into the full-length int8 buffer.
  for (int c0 = 0; c0 < rows; c0 += k_sage_chunk) {
    const int c1 = std::min(rows, c0 + k_sage_chunk);
    const int n = c1 - c0;
    sage_convert_kernel<<<blocks_for(n * heads), k_block, 0, stream>>>(src, order, rows, heads, c0, c1, n,
                                                                       false, true, false, anchor, nullptr,
                                                                       k_chunk, nullptr);
    CUDA_CHECK(cudaGetLastError());
    sage_sm75::m2_quant_k_chunk(k_chunk, k_i8, k_sc, anchor, 1, heads, n, rows, c0, head_dim, cta_k, rot,
                                true, stream);
  }

  // Q per chunk: convert, quantize, attend, convert back.
  for (int c0 = 0; c0 < rows; c0 += k_sage_chunk) {
    const int c1 = std::min(rows, c0 + k_sage_chunk);
    const int n = c1 - c0;
    sage_convert_kernel<<<blocks_for(n * heads), k_block, 0, stream>>>(src, order, rows, heads, c0, c1, n, true,
                                                                       false, false, nullptr, q_chunk, nullptr,
                                                                       nullptr);
    CUDA_CHECK(cudaGetLastError());
    sage_sm75::m2_quant_q_chunk(q_chunk, q_i8, q_sc, 1, heads, n, rows, head_dim, c0, rot, stream);
    sage_sm75::m2_attn_only(q_i8, q_sc, k_i8, k_sc, v_i8, v_sc, o16, 1, heads, heads, n, rows, head_dim,
                            1.f / std::sqrt(static_cast<float>(head_dim)), stream);
    sage_convert_out_kernel<<<blocks_for(n * heads), k_block, 0, stream>>>(o16, order, rows, heads, c0, n,
                                                                           src.queries, out);
    CUDA_CHECK(cudaGetLastError());
  }
}

}  // namespace h3::attn::turing