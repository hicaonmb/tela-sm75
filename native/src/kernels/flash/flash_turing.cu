// Turing (sm_75) flash attention: drives the vendored FlashAttention-2 sm75 forward kernels (third_party/
// flash_attn_sm75). tela's fused prepare (qk-norm + rope + kv_out) runs first and is architecture-agnostic; the
// fp16-only FA2 kernels then read converted buffers. bf16 callers pay one convert in and one convert out; fp16
// callers without a prefix cache skip both. head_dim 72 runs as zero-padded 96 with the 1/sqrt(72) scale kept.
// The per-device workspace assumes one render at a time per device (the engine's pipeline invariant).
#include "kernels/flash/flash.h"

#include "core/arena.h"
#include "core/check.h"

// The vendored params header, addressed through the flash_attn_sm75 include root: a bare "flash.h" would resolve
// to this directory's own kernels/flash/flash.h first. The kernel machinery stays in the vendored .cu TUs.
#include "src/flash.h"
#include "cutlass/numeric_types.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cmath>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace fa = ::flash;

// Defined in flash_fwd_launch_template.h and instantiated by the vendored flash_fwd_hdim*_fp16*_sm80.cu objects;
// declared here so this TU links against those instead of re-instantiating every kernel.
namespace flash {
template <typename T, int Headdim, bool Is_causal> void run_mha_fwd_(Flash_fwd_params& params, cudaStream_t stream);
}

namespace h3::flash::turing {
namespace {

constexpr int k_block = 256;

std::size_t updiv(std::size_t a, std::size_t b) { return (a + b - 1) / b; }
std::size_t align256(std::size_t x) { return (x + 255) & ~std::size_t(255); }

// Per-device grow-only workspace. Allocation lives in core::Arena so this file never calls cudaMalloc itself.
std::mutex g_ws_mutex;
Arena g_ws[64];

void* ensure_ws(int dev, std::size_t bytes) {
  std::lock_guard<std::mutex> lock(g_ws_mutex);
  if (dev < 0 || dev >= 64) throw std::runtime_error("flash turing: device index out of range");
  if (g_ws[dev].capacity() < bytes && !g_ws[dev].try_resize(bytes))
    throw std::runtime_error("flash turing: workspace allocation failed (" + std::to_string(bytes) + " bytes)");
  return g_ws[dev].at(0);
}

// q/k/v (strided, T) -> q16/k16/v16 (contiguous rows x heads x D_pad fp16, zero-padded past D).
template <int D, int D_pad, class T>
__global__ void convert_qkv_kernel(const T* __restrict__ q, const T* __restrict__ k, const T* __restrict__ v,
                                   __half* __restrict__ q16, __half* __restrict__ k16, __half* __restrict__ v16,
                                   long long row_stride, long long head_stride, int rows, int q_heads, int kv_heads) {
  constexpr int k_vecs = D_pad / 8;
  const int total_heads = q_heads + 2 * kv_heads;
  const std::size_t units = std::size_t(rows) * total_heads * k_vecs;
  for (std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < units;
       idx += std::size_t(gridDim.x) * blockDim.x) {
    const int vec = int(idx % k_vecs);
    const int rest = int(idx / k_vecs);
    const int slot = rest % total_heads;
    const int r = rest / total_heads;
    const int col0 = vec * 8;
    uint4 out = {};
    if (col0 < D) {
      const T* src = slot < q_heads
                         ? q + std::size_t(r) * row_stride + std::size_t(slot) * head_stride
                         : (slot < q_heads + kv_heads
                                ? k + std::size_t(r) * row_stride + std::size_t(slot - q_heads) * head_stride
                                : v + std::size_t(r) * row_stride +
                                      std::size_t(slot - q_heads - kv_heads) * head_stride);
      const uint4 in = *reinterpret_cast<const uint4*>(src + col0);
      if constexpr (std::is_same_v<T, __half>) {
        out = in;  // fp16 in, fp16 out: pure layout move.
      } else {
        const __nv_bfloat16* iv = reinterpret_cast<const __nv_bfloat16*>(&in);
        __half* ov = reinterpret_cast<__half*>(&out);
#pragma unroll
        for (int i = 0; i < 8; ++i) ov[i] = __float2half_rn(__bfloat162float(iv[i]));
      }
    }
    __half* dst = slot < q_heads
                     ? q16 + (std::size_t(r) * q_heads + slot) * D_pad + col0
                     : (slot < q_heads + kv_heads ? k16 + (std::size_t(r) * kv_heads + slot - q_heads) * D_pad + col0
                                                  : v16 + (std::size_t(r) * kv_heads + slot - q_heads - kv_heads) *
                                                               D_pad + col0);
    *reinterpret_cast<uint4*>(dst) = out;
  }
}

// Prefix-case K/V assembly: per sequence, [prefix (P rows, bf16) ; segment rows (fp16 from k16/v16)] -> contiguous
// fp16 kcat/vcat laid out (cu_k[count], kv_heads, D_pad). One launch per tensor (is_v selects K or V).
template <int D, int D_pad>
__global__ void assemble_prefix_kernel(const __nv_bfloat16* __restrict__ prefix, const __half* __restrict__ seg16,
                                       __half* __restrict__ dst, int prefix_rows, int kv_heads,
                                       const std::int32_t* __restrict__ segments,
                                       const std::int32_t* __restrict__ cu_k, int count, int total_rows, bool is_v) {
  constexpr int k_vecs = D_pad / 8;
  const std::size_t units = std::size_t(total_rows) * kv_heads * k_vecs;
  for (std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < units;
       idx += std::size_t(gridDim.x) * blockDim.x) {
    const int vec = int(idx % k_vecs);
    const int rest = int(idx / k_vecs);
    const int kv_h = rest % kv_heads;
    const int row = rest / kv_heads;
    const int col0 = vec * 8;
    int s = 0;
    while (s + 1 < count && row >= cu_k[s + 1]) ++s;
    const int local = row - cu_k[s];
    uint4 out = {};
    if (col0 < D) {
      if (local < prefix_rows) {
        const __nv_bfloat16* src = is_v ? prefix + (std::size_t(kv_heads + kv_h) * prefix_rows + local) * D + col0
                                        : prefix + (std::size_t(kv_h) * prefix_rows + local) * D + col0;
        const uint4 in = *reinterpret_cast<const uint4*>(src);
        const __nv_bfloat16* iv = reinterpret_cast<const __nv_bfloat16*>(&in);
        __half* ov = reinterpret_cast<__half*>(&out);
#pragma unroll
        for (int i = 0; i < 8; ++i) ov[i] = __float2half_rn(__bfloat162float(iv[i]));
      } else {
        const int seg_row = segments[s] + (local - prefix_rows);
        out = *reinterpret_cast<const uint4*>(seg16 + (std::size_t(seg_row) * kv_heads + kv_h) * D_pad + col0);
      }
    }
    *reinterpret_cast<uint4*>(dst + (std::size_t(row) * kv_heads + kv_h) * D_pad + col0) = out;
  }
}

// o16 (fp16, rows x q_heads x D_pad) -> out (T_out, rows x q_heads x D contiguous).
template <int D, int D_pad, class T_out>
__global__ void convert_out_kernel(const __half* __restrict__ o16, T_out* __restrict__ out, int rows, int q_heads) {
  constexpr int k_vecs = D / 8;
  const std::size_t units = std::size_t(rows) * q_heads * k_vecs;
  for (std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < units;
       idx += std::size_t(gridDim.x) * blockDim.x) {
    const int vec = int(idx % k_vecs);
    const int rest = int(idx / k_vecs);
    const int h = rest % q_heads;
    const int r = rest / q_heads;
    const int col0 = vec * 8;
    const uint4 in = *reinterpret_cast<const uint4*>(o16 + (std::size_t(r) * q_heads + h) * D_pad + col0);
    uint4 outv = {};
    if constexpr (std::is_same_v<T_out, __half>) {
      outv = in;
    } else {
      const __half* iv = reinterpret_cast<const __half*>(&in);
      __nv_bfloat16* ov = reinterpret_cast<__nv_bfloat16*>(&outv);
#pragma unroll
      for (int i = 0; i < 8; ++i) ov[i] = __float2bfloat16_rn(__half2float(iv[i]));
    }
    *reinterpret_cast<uint4*>(out + (std::size_t(r) * q_heads + h) * D + col0) = outv;
  }
}

// cu_seqlens construction: single sequence -> q [0, rows], k [0, rows+P]; multi-sequence prefix -> k = cumsum(P+seg).
__global__ void build_cu_kernel(const std::int32_t* __restrict__ segments, int count, int prefix_rows, int rows,
                                std::int32_t* __restrict__ cu_q, std::int32_t* __restrict__ cu_k) {
  if (threadIdx.x != 0) return;
  // Either array may be null: the prefix path feeds a.segments straight in as cu_seqlens_q and only asks
  // for the assembled K offsets, so every write is guarded.
  if (segments == nullptr || count <= 1) {
    if (cu_q != nullptr) {
      cu_q[0] = 0;
      cu_q[1] = rows;
    }
    if (cu_k != nullptr) {
      cu_k[0] = 0;
      cu_k[1] = rows + prefix_rows;
    }
    return;
  }
  if (cu_q != nullptr) cu_q[0] = 0;
  if (cu_k != nullptr) cu_k[0] = 0;
  for (int s = 0; s < count; ++s) {
    if (cu_q != nullptr) cu_q[s + 1] = cu_q[s] + (segments[s + 1] - segments[s]);
    if (cu_k != nullptr) cu_k[s + 1] = cu_k[s] + prefix_rows + (segments[s + 1] - segments[s]);
  }
}

template <int D, int D_pad, class T>
void launch_convert_qkv(const Args& a, __half* q16, __half* k16, __half* v16, cudaStream_t stream) {
  const std::size_t units = std::size_t(a.rows) * (a.q_heads + 2 * a.kv_heads) * (D_pad / 8);
  const dim3 grid(unsigned(updiv(units, k_block)));
  convert_qkv_kernel<D, D_pad, T><<<grid, k_block, 0, stream>>>(
      reinterpret_cast<const T*>(a.q), reinterpret_cast<const T*>(a.k), reinterpret_cast<const T*>(a.v), q16, k16, v16, a.row_stride,
      a.head_stride, a.rows, a.q_heads, a.kv_heads);
  CUDA_CHECK(cudaGetLastError());
}

template <int D, int D_pad>
void launch_assemble(const Args& a, const __half* seg16, __half* dst, int total_rows, bool is_v,
                     const std::int32_t* cu_k, int count, cudaStream_t stream) {
  const dim3 grid(1024);  // grid-stride; the prefix path is cold enough that a fixed grid keeps launches cheap
  assemble_prefix_kernel<D, D_pad><<<grid, k_block, 0, stream>>>(a.prefix, seg16, dst, a.prefix_rows, a.kv_heads,
                                                                 a.segments, cu_k, count, total_rows, is_v);
  CUDA_CHECK(cudaGetLastError());
}

template <int D, int D_pad, class T_out>
void launch_convert_out(const __half* o16, T_out* out, int rows, int q_heads, cudaStream_t stream) {
  const std::size_t units = std::size_t(rows) * q_heads * (D / 8);
  const dim3 grid(unsigned(updiv(units, k_block)));
  convert_out_kernel<D, D_pad, T_out><<<grid, k_block, 0, stream>>>(o16, out, rows, q_heads);
  CUDA_CHECK(cudaGetLastError());
}

void fill_common(fa::Flash_fwd_params& p, const Args& a, int seg_count, int d, float scale) {
  p.is_bf16 = false;
  p.h = a.q_heads;
  p.h_k = a.kv_heads;
  p.h_h_k_ratio = a.q_heads / a.kv_heads;
  p.b = seg_count;
  p.total_q = a.rows;
  p.seqlen_q = a.rows;
  p.seqlen_k = a.rows;
  p.seqlen_q_rounded = int(updiv(std::size_t(a.rows), 128) * 128);
  p.seqlen_k_rounded = int(updiv(std::size_t(a.rows), 128) * 128);
  p.d = d;
  p.d_rounded = d;
  p.scale_softmax = scale;
  p.scale_softmax_log2 = scale * 1.4426950408889634f;
  p.seqused_k = nullptr;
  p.softmax_lseaccum_ptr = nullptr;
  p.oaccum_ptr = nullptr;
  p.unpadded_lse = true;
  p.softcap = 0.f;
  p.window_size_left = -1;
  p.window_size_right = -1;
  p.p_dropout = 0.f;
  p.p_dropout_in_uint8_t = 0;
  p.rotary_dim = 0;
  p.rotary_cos_ptr = nullptr;
  p.rotary_sin_ptr = nullptr;
  p.philox_args[0] = p.philox_args[1] = p.philox_args[2] = p.philox_args[3] = 0;
  p.blockmask = nullptr;
  p.leftpad_k = nullptr;
  p.cache_batch_idx = nullptr;
  p.block_table = nullptr;
  p.block_table_batch_stride = 0;
  p.page_block_size = 0;
  p.knew_ptr = nullptr;
  p.vnew_ptr = nullptr;
  p.knew_batch_stride = p.knew_row_stride = p.knew_head_stride = 0;
  p.vnew_batch_stride = p.vnew_row_stride = p.vnew_head_stride = 0;
  p.seqlen_knew = 0;
  p.num_splits = 1;
}

template <int D_kernel>
void launch_fa2(fa::Flash_fwd_params& p, bool causal, cudaStream_t stream) {
  using cutlass::half_t;
  switch (D_kernel) {
    case 64:
      if (causal) fa::run_mha_fwd_<half_t, 64, true>(p, stream);
      else fa::run_mha_fwd_<half_t, 64, false>(p, stream);
      break;
    case 96:
      if (causal) fa::run_mha_fwd_<half_t, 96, true>(p, stream);
      else fa::run_mha_fwd_<half_t, 96, false>(p, stream);
      break;
    default:
      if (causal) fa::run_mha_fwd_<half_t, 128, true>(p, stream);
      else fa::run_mha_fwd_<half_t, 128, false>(p, stream);
      break;
  }
  CUDA_CHECK(cudaGetLastError());
}

}

void attend(const Args& a, cudaStream_t stream) {
  if (a.head_dim != 64 && a.head_dim != 72 && a.head_dim != 128)
    throw std::invalid_argument("flash turing: unsupported head_dim " + std::to_string(a.head_dim));

  const bool prefix_case = (a.mask == Mask::causal) && a.prefix != nullptr && a.prefix_rows > 0;
  const bool need_prepare =
      (a.norm != Norm::none) || (a.rope != nullptr && a.rope_pairs > 0) || (a.kv_out != nullptr);
  if (need_prepare) run_prepare(a, stream);

  const int D = a.head_dim;
  const int D_pad = (D == 72) ? 96 : D;
  const float scale = 1.f / std::sqrt(static_cast<float>(D));
  const int seg_count = (a.segments != nullptr && a.segment_count > 0) ? a.segment_count : 1;
  const bool single_seq = (a.segments == nullptr || seg_count <= 1);
  // Direct path: fp16 buffers already in place (after optional prepare), no prefix assembly, FA2 writes out directly.
  const bool direct = !prefix_case && a.dtype == Dtype::fp16;

  int dev = 0;
  CUDA_CHECK(cudaGetDevice(&dev));

  // Workspace layout: lse | cu scratch + rng + p dummy | q16/k16/v16 | o16 | kcat/vcat.
  const std::size_t lse_bytes = align256(std::size_t(a.rows) * a.q_heads * sizeof(float));
  const std::size_t cu_bytes = align256(2 * (seg_count + 1) * sizeof(std::int32_t));
  const std::size_t small_bytes = align256(cu_bytes + 16 + 256);  // cu | rng (2xu64) | p dummy (never written)
  const std::size_t q_bytes = align256(std::size_t(a.rows) * a.q_heads * D_pad * 2);
  const std::size_t kv_bytes = align256(std::size_t(a.rows) * a.kv_heads * D_pad * 2);
  const std::size_t o_bytes = align256(std::size_t(a.rows) * a.q_heads * D_pad * 2);
  const std::size_t cat_rows = std::size_t(seg_count) * a.prefix_rows + a.rows;  // host-known upper bound
  const std::size_t cat_bytes = prefix_case ? 2 * align256(cat_rows * a.kv_heads * D_pad * 2) : 0;
  const std::size_t qkv_bytes = direct ? 0 : q_bytes + 2 * kv_bytes;
  const std::size_t total = lse_bytes + small_bytes + qkv_bytes + (direct ? 0 : o_bytes) + cat_bytes;
  auto* base = static_cast<std::byte*>(ensure_ws(dev, total));

  float* lse = reinterpret_cast<float*>(base);
  std::byte* small = base + lse_bytes;
  std::int32_t* cu_scratch = reinterpret_cast<std::int32_t*>(small);
  std::uint64_t* rng = reinterpret_cast<std::uint64_t*>(small + cu_bytes);
  void* p_dummy = small + cu_bytes + 16;

  const std::int32_t* cu_q = nullptr;
  const std::int32_t* cu_k = nullptr;
  if (single_seq) {
    cu_q = cu_scratch;
    cu_k = cu_scratch + 2;
    build_cu_kernel<<<1, 32, 0, stream>>>(nullptr, 1, prefix_case ? a.prefix_rows : 0, a.rows,
                                          const_cast<std::int32_t*>(cu_q), const_cast<std::int32_t*>(cu_k));
    CUDA_CHECK(cudaGetLastError());
  } else if (prefix_case) {
    cu_q = a.segments;
    cu_k = cu_scratch + 2;
    build_cu_kernel<<<1, 32, 0, stream>>>(a.segments, seg_count, a.prefix_rows, a.rows, nullptr,
                                          const_cast<std::int32_t*>(cu_k));
    CUDA_CHECK(cudaGetLastError());
  } else {
    cu_q = cu_k = a.segments;
  }

  fa::Flash_fwd_params p{};
  fill_common(p, a, seg_count, D_pad, scale);
  p.softmax_lse_ptr = lse;
  p.p_ptr = p_dummy;
  p.rng_state = rng;
  p.cu_seqlens_q = const_cast<std::int32_t*>(cu_q);
  p.cu_seqlens_k = const_cast<std::int32_t*>(cu_k);
  // build_cu_kernel emits cumulative K offsets ([0, P+seg0, P+seg0+seg1, ...]); without this flag the
  // vendored BlockInfo reads cu_seqlens_k as per-batch K lengths and every batch gets seqlen_k = cu_k[0] = 0.
  p.is_seqlens_k_cumulative = true;

  __half *q16 = nullptr, *k16 = nullptr, *v16 = nullptr, *o16 = nullptr, *kcat = nullptr, *vcat = nullptr;
  if (direct) {
    p.q_ptr = static_cast<void*>(a.q);  // fp16 buffers reach us through the bf16-typed Args fields.
    p.k_ptr = static_cast<void*>(a.k);
    p.v_ptr = const_cast<__nv_bfloat16*>(a.v);
    p.q_row_stride = p.k_row_stride = p.v_row_stride = a.row_stride;
    p.q_head_stride = p.k_head_stride = p.v_head_stride = a.head_stride;
    p.q_batch_stride = p.k_batch_stride = p.v_batch_stride = 0;
    p.o_ptr = static_cast<void*>(a.out);
    p.o_row_stride = std::int64_t(a.q_heads) * D;
    p.o_head_stride = D;
    p.o_batch_stride = 0;
  } else {
    q16 = reinterpret_cast<__half*>(base + lse_bytes + small_bytes);
    k16 = reinterpret_cast<__half*>(base + lse_bytes + small_bytes + q_bytes);
    v16 = reinterpret_cast<__half*>(base + lse_bytes + small_bytes + q_bytes + kv_bytes);
    o16 = reinterpret_cast<__half*>(base + lse_bytes + small_bytes + qkv_bytes);
    p.q_ptr = q16;
    p.k_ptr = k16;
    p.v_ptr = v16;
    p.q_row_stride = std::int64_t(a.q_heads) * D_pad;
    p.k_row_stride = p.v_row_stride = std::int64_t(a.kv_heads) * D_pad;
    p.q_head_stride = p.k_head_stride = p.v_head_stride = D_pad;
    p.q_batch_stride = p.k_batch_stride = p.v_batch_stride = 0;
    p.o_ptr = o16;
    p.o_row_stride = std::int64_t(a.q_heads) * D_pad;
    p.o_head_stride = D_pad;
    p.o_batch_stride = 0;
  }

  const bool causal = (a.mask == Mask::causal);
  // The vendored sm75 port folds window_size into its causal mask formula as a real offset (mask.h),
  // unlike upstream FA2's "-1 means unbounded" convention: causal needs an unbounded left window and
  // a right window of exactly 0 (limit_right = row + 1 + prefix, diagonal included). Non-causal keeps
  // -1 so the launch template's LOCAL_SWITCH leaves Is_local off and attention stays global.
  p.window_size_left = causal ? (1 << 20) : -1;
  p.window_size_right = causal ? 0 : -1;
  if (prefix_case) {
    kcat = reinterpret_cast<__half*>(base + lse_bytes + small_bytes + qkv_bytes + o_bytes);
    vcat = reinterpret_cast<__half*>(reinterpret_cast<std::byte*>(kcat) + align256(cat_rows * a.kv_heads * D_pad * 2));
    p.k_ptr = kcat;
    p.v_ptr = vcat;
    p.k_row_stride = p.v_row_stride = std::int64_t(a.kv_heads) * D_pad;
    p.seqlen_k = a.rows + a.prefix_rows;
    p.seqlen_k_rounded = int(updiv(std::size_t(a.rows + a.prefix_rows), 128) * 128);
  }

  if (!direct) {
    if (a.dtype == Dtype::fp16) {
      switch (D) {
        case 64: launch_convert_qkv<64, 64, __half>(a, q16, k16, v16, stream); break;
        case 72: launch_convert_qkv<72, 96, __half>(a, q16, k16, v16, stream); break;
        default: launch_convert_qkv<128, 128, __half>(a, q16, k16, v16, stream); break;
      }
    } else {
      switch (D) {
        case 64: launch_convert_qkv<64, 64, __nv_bfloat16>(a, q16, k16, v16, stream); break;
        case 72: launch_convert_qkv<72, 96, __nv_bfloat16>(a, q16, k16, v16, stream); break;
        default: launch_convert_qkv<128, 128, __nv_bfloat16>(a, q16, k16, v16, stream); break;
      }
    }
  }
  if (prefix_case) {
    switch (D) {
      case 64:
        launch_assemble<64, 64>(a, k16, kcat, int(cat_rows), false, cu_k, seg_count, stream);
        launch_assemble<64, 64>(a, v16, vcat, int(cat_rows), true, cu_k, seg_count, stream);
        break;
      case 72:
        launch_assemble<72, 96>(a, k16, kcat, int(cat_rows), false, cu_k, seg_count, stream);
        launch_assemble<72, 96>(a, v16, vcat, int(cat_rows), true, cu_k, seg_count, stream);
        break;
      default:
        launch_assemble<128, 128>(a, k16, kcat, int(cat_rows), false, cu_k, seg_count, stream);
        launch_assemble<128, 128>(a, v16, vcat, int(cat_rows), true, cu_k, seg_count, stream);
        break;
    }
  }

  switch (D_pad) {
    case 64: launch_fa2<64>(p, causal, stream); break;
    case 96: launch_fa2<96>(p, causal, stream); break;
    default: launch_fa2<128>(p, causal, stream); break;
  }

  if (!direct) {
    __half* out16 = reinterpret_cast<__half*>(a.out);
    if (a.dtype == Dtype::fp16) {
      switch (D) {
        case 64: launch_convert_out<64, 64, __half>(o16, out16, a.rows, a.q_heads, stream); break;
        case 72: launch_convert_out<72, 96, __half>(o16, out16, a.rows, a.q_heads, stream); break;
        default: launch_convert_out<128, 128, __half>(o16, out16, a.rows, a.q_heads, stream); break;
      }
    } else {
      switch (D) {
        case 64: launch_convert_out<64, 64, __nv_bfloat16>(o16, a.out, a.rows, a.q_heads, stream); break;
        case 72: launch_convert_out<72, 96, __nv_bfloat16>(o16, a.out, a.rows, a.q_heads, stream); break;
        default: launch_convert_out<128, 128, __nv_bfloat16>(o16, a.out, a.rows, a.q_heads, stream); break;
      }
    }
  }
}

}