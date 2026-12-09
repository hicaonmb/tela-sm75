#pragma once

#include "core/check.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>

namespace h3::attn::ptx {

__device__ __forceinline__ std::uint32_t to_smem(const void* p) {
  return static_cast<std::uint32_t>(__cvta_generic_to_shared(p));
}

// cp.async is sm_80+; below it the same 16-byte slot copy runs synchronously (commit/wait become no-ops), which
// keeps every multi-stage pipeline semantically intact on Turing at the cost of load/compute overlap.
__device__ __forceinline__ void cp_async16(std::uint32_t dst, const void* src) {
#if __CUDA_ARCH__ >= 800
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src));
#else
  std::uint32_t v0, v1, v2, v3;
  asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v0), "=r"(v1), "=r"(v2), "=r"(v3) : "l"(src));
  asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" ::"r"(dst), "r"(v0), "r"(v1), "r"(v2), "r"(v3));
#endif
}

__device__ __forceinline__ void cp_async16_z(std::uint32_t dst, const void* src, int src_bytes) {
#if __CUDA_ARCH__ >= 800
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(src_bytes));
#else
  if (src_bytes >= 16) {
    cp_async16(dst, src);
    return;
  }
  // Partial tail: read only src_bytes (the rest may be past the tensor), zero-fill, one aligned 16B store.
  std::uint32_t w[4] = {0u, 0u, 0u, 0u};
  const auto* s = static_cast<const std::uint8_t*>(src);
  for (int i = 0; i < src_bytes; ++i) w[i >> 2] |= std::uint32_t(s[i]) << (8 * (i & 3));
  asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" ::"r"(dst), "r"(w[0]), "r"(w[1]), "r"(w[2]), "r"(w[3]));
#endif
}

__device__ __forceinline__ void cp_commit() {
#if __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;");
#endif
}

template <int N>
__device__ __forceinline__ void cp_wait() {
#if __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group %0;" ::"n"(N));
#endif
}

__device__ __forceinline__ void ldsm4(std::uint32_t (&r)[4], std::uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr));
}

__device__ __forceinline__ void ldsm4_t(std::uint32_t (&r)[4], std::uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr));
}

__device__ __forceinline__ void mma_s8(int (&d)[4], const std::uint32_t (&a)[4], std::uint32_t b0, std::uint32_t b1) {
#if __CUDA_ARCH__ >= 800
  asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  (void)d; (void)a; (void)b0; (void)b1;
  __trap();
#endif
}

__device__ __forceinline__ void mma_s8_sat(std::int32_t (&d)[4], const std::uint32_t (&a)[4], std::uint32_t b0,
                                           std::uint32_t b1) {
#if __CUDA_ARCH__ >= 800
  asm("mma.sync.aligned.m16n8k32.row.col.satfinite.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  (void)d; (void)a; (void)b0; (void)b1;
  __trap();
#endif
}

__device__ __forceinline__ void mma_u8s8(int (&d)[4], const std::uint32_t (&a)[4], std::uint32_t b0, std::uint32_t b1) {
#if __CUDA_ARCH__ >= 800
  asm("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  (void)d; (void)a; (void)b0; (void)b1;
  __trap();
#endif
}

__device__ __forceinline__ void mma_u8s8_sat(std::int32_t (&d)[4], const std::uint32_t (&a)[4], std::uint32_t b0,
                                             std::uint32_t b1) {
#if __CUDA_ARCH__ >= 800
  asm("mma.sync.aligned.m16n8k32.row.col.satfinite.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  (void)d; (void)a; (void)b0; (void)b1;
  __trap();
#endif
}

__device__ __forceinline__ void mma_f16(float (&d)[4], const std::uint32_t (&a)[4], std::uint32_t b0, std::uint32_t b1) {
#if __CUDA_ARCH__ >= 800
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  (void)d; (void)a; (void)b0; (void)b1;
  __trap();
#endif
}

__device__ __forceinline__ void mma_bf16(float (&d)[4], const std::uint32_t (&a)[4], std::uint32_t b0, std::uint32_t b1) {
#if __CUDA_ARCH__ >= 800
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  (void)d; (void)a; (void)b0; (void)b1;
  __trap();
#endif
}

__device__ __forceinline__ void mma_e4m3_f16(std::uint32_t (&d)[2], const std::uint32_t (&a)[4], std::uint32_t b0,
                                             std::uint32_t b1) {
#if __CUDA_ARCH__ >= 890
  asm("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
      : "+r"(d[0]), "+r"(d[1])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  (void)d;
  (void)a;
  (void)b0;
  (void)b1;
  __trap();
#endif
}

__device__ __forceinline__ float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ std::uint32_t pack_u8(float a, float b, float c, float d) {
  std::uint32_t qa, qb, qc, qd, hi, packed;
  asm("cvt.rni.s32.f32 %0, %1;" : "=r"(qa) : "f"(a));
  asm("cvt.rni.s32.f32 %0, %1;" : "=r"(qb) : "f"(b));
  asm("cvt.rni.s32.f32 %0, %1;" : "=r"(qc) : "f"(c));
  asm("cvt.rni.s32.f32 %0, %1;" : "=r"(qd) : "f"(d));
  asm("cvt.pack.sat.u8.s32.b32 %0, %1, %2, 0;" : "=r"(hi) : "r"(qd), "r"(qc));
  asm("cvt.pack.sat.u8.s32.b32 %0, %1, %2, %3;" : "=r"(packed) : "r"(qb), "r"(qa), "r"(hi));
  return packed;
}

__device__ __forceinline__ std::uint32_t pack_f16(float lo, float hi) {
  const __half2 h = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<const std::uint32_t*>(&h);
}

__device__ __forceinline__ std::uint32_t pack_bf16(float lo, float hi) {
  const __nv_bfloat162 h = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<const std::uint32_t*>(&h);
}

__device__ __forceinline__ std::uint16_t pack_e4m3x2(float a, float b) {
#if __CUDA_ARCH__ >= 890
  std::uint16_t lo;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(b), "f"(a));
  return lo;
#else
  (void)a;
  (void)b;
  __trap();
  return 0u;
#endif
}

__device__ __forceinline__ std::uint32_t pack_e4m3(float a, float b, float c, float d) {
#if __CUDA_ARCH__ >= 890
  const std::uint16_t lo = pack_e4m3x2(a, b);
  const std::uint16_t hi = pack_e4m3x2(c, d);
  return std::uint32_t(lo) | (std::uint32_t(hi) << 16);
#else
  (void)a;
  (void)b;
  (void)c;
  (void)d;
  __trap();
  return 0u;
#endif
}

// XOR swizzle of 16-byte chunks: 8-row bank-conflict-free layout for >=128-byte rows.
__device__ __forceinline__ std::uint32_t swizzle_xor8(int r, int c, int row_bytes) {
  return static_cast<std::uint32_t>(r * row_bytes + ((c ^ (r & 7)) << 4));
}

// XOR swizzle of 16-byte chunks for 64-byte rows (4 chunks/row; pairs of rows span 128B lines).
__device__ __forceinline__ std::uint32_t swizzle64(int r, int c) {
  return static_cast<std::uint32_t>(r * 64 + ((c ^ ((r >> 1) & 3)) << 4));
}

template <int N>
__device__ __forceinline__ void flush_f16(std::uint32_t (&o16)[N][2], float (&o)[N][4]) {
#pragma unroll
  for (int nt = 0; nt < N; ++nt) {
    const float2 p0 = __half22float2(*reinterpret_cast<const __half2*>(&o16[nt][0]));
    const float2 p1 = __half22float2(*reinterpret_cast<const __half2*>(&o16[nt][1]));
    o[nt][0] += p0.x, o[nt][1] += p0.y, o[nt][2] += p1.x, o[nt][3] += p1.y;
    o16[nt][0] = 0u, o16[nt][1] = 0u;
  }
}

inline bool device_has_fp8() {
  static std::atomic<std::uint64_t> checked{0}, has_mask{0};
  int dev = 0;
  CUDA_CHECK(cudaGetDevice(&dev));
  if (dev >= 0 && dev < 64) {
    const std::uint64_t bit = 1ull << dev;
    if ((checked.load(std::memory_order_acquire) & bit) == 0) {
      int major = 0, minor = 0;
      CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
      CUDA_CHECK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev));
      if (major * 10 + minor >= 89) has_mask.fetch_or(bit, std::memory_order_relaxed);
      checked.fetch_or(bit, std::memory_order_release);
    }
    return (has_mask.load(std::memory_order_acquire) & bit) != 0;
  }
  int major = 0, minor = 0;
  CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
  CUDA_CHECK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev));
  return major * 10 + minor >= 89;
}

template <auto Kernel, bool MaxCarveout = false>
inline void configure_smem(int dyn_bytes) {
  static std::atomic<std::uint64_t> configured_mask{0};
  int dev = 0;
  CUDA_CHECK(cudaGetDevice(&dev));
  const std::uint64_t bit = (dev >= 0 && dev < 64) ? (1ull << dev) : 0ull;
  if (bit == 0ull || (configured_mask.load(std::memory_order_acquire) & bit) == 0ull) {
    if constexpr (MaxCarveout) {
      CUDA_CHECK(cudaFuncSetAttribute(Kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
                                      cudaSharedmemCarveoutMaxShared));
    }
    if (dyn_bytes > 0) {
      CUDA_CHECK(cudaFuncSetAttribute(Kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, dyn_bytes));
    }
    if (bit != 0ull) configured_mask.fetch_or(bit, std::memory_order_release);
  }
}

}
