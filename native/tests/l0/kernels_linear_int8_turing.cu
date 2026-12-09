// Bit-exactness bars for the Turing (sm_75) INT8 GEMM kernels: a naive scalar reference kernel reproduces each
// epilogue's op order, and the tiled kernels must match it bit for bit, tails included. Runs on every arch
// (the m8n8k16 s8 mma exists from sm_75 up); on Turing these are also the engine's only int8 path.
#include "check.h"
#include "core/check.h"
#include "kernels/linear/blas.h"
#include "kernels/linear/linear.h"
#include "test_gpu_utils.h"

#include <cuda_bf16.h>

#include <cstdint>
#include <cstring>
#include <vector>

namespace h3 {
namespace linear {
namespace turing {
void multiply(const Coded& x, const Weight& w, __nv_bfloat16* y, cudaStream_t stream);
void multiply_gate(const Coded& x, const Weight& w, const Gate& gate, cudaStream_t stream);
void multiply_swiglu(const Coded& x, const Weight& w, __nv_bfloat16* y, cudaStream_t stream);
}
}
}

namespace {

using namespace h3;
using check::require;
using test_gpu::DeviceBuf;
using test_gpu::Rng;
using test_gpu::sz;

std::uint16_t bits(const __nv_bfloat16& v) {
  std::uint16_t b;
  std::memcpy(&b, &v, sizeof(b));
  return b;
}

template <class T>
bool bit_equal(const std::vector<T>& a, const std::vector<T>& b) {
  if (a.size() != b.size()) return false;
  for (std::size_t i = 0; i < a.size(); ++i)
    if (bits(a[i]) != bits(b[i])) return false;
  return true;
}

float bf16_to_f32(const __nv_bfloat16& v) {  // host-side: bf16 is the top half of an f32
  std::uint32_t u;
  std::memcpy(&u, &v, sizeof(u));
  u <<= 16;
  float f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

void report_mismatch(const std::vector<__nv_bfloat16>& got, const std::vector<__nv_bfloat16>& want, int cols,
                     const char* what) {
  int shown = 0;
  for (std::size_t i = 0; i < got.size() && shown < 6; ++i) {
    if (bits(got[i]) == bits(want[i])) continue;
    std::printf("    %s mismatch [%d,%d]: got %04x want %04x (f32 %g vs %g)\n", what, int(i / cols), int(i % cols),
                unsigned(bits(got[i])), unsigned(bits(want[i])), bf16_to_f32(got[i]), bf16_to_f32(want[i]));
    ++shown;
  }
}

std::vector<std::int8_t> rand_codes(Rng& rng, std::size_t n) {
  std::vector<std::int8_t> v(n);
  for (std::int8_t& c : v) c = static_cast<std::int8_t>(static_cast<int>(rng.uniform() * 255.f) - 127);
  return v;
}

std::vector<float> rand_scales(Rng& rng, std::size_t n) {
  std::vector<float> v(n);
  for (float& s : v) s = 1e-4f + 1e-3f * static_cast<float>(rng.uniform());
  return v;
}

std::vector<__nv_bfloat16> rand_bf16(Rng& rng, std::size_t n) {
  std::vector<__nv_bfloat16> v(n);
  for (__nv_bfloat16& b : v) b = __float2bfloat16_rn(2.f * static_cast<float>(rng.uniform()) - 1.f);
  return v;
}

__global__ void ref_multiply(const std::int8_t* x, const float* xs, const std::int8_t* w, const float* ws,
                             const __nv_bfloat16* bias, __nv_bfloat16* y, int m, int n, int k) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const int r = int(idx / n), c = int(idx % n);
  if (r >= m || c >= n) return;
  long long acc = 0;
  for (int i = 0; i < k; ++i) acc += std::int64_t(x[std::size_t(r) * (k) + i]) * std::int64_t(w[std::size_t(c) * (k) + i]);
  float t = __fmul_rn(__fmul_rn(static_cast<float>(acc), xs[r]), ws[c]);
  if (bias) t = __fadd_rn(t, __bfloat162float(bias[c]));
  y[std::size_t(r) * (n) + c] = __float2bfloat16_rn(t);
}

__global__ void ref_gate(const std::int8_t* x, const float* xs, const std::int8_t* w, const float* ws,
                         const __nv_bfloat16* bias, const float* table, int stride, const norm::Range* ranges, int count,
                         int begin, const __nv_bfloat16* h, __nv_bfloat16* out, int m, int n, int k) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const int r = int(idx / n), c = int(idx % n);
  if (r >= m || c >= n) return;
  long long acc = 0;
  for (int i = 0; i < k; ++i) acc += std::int64_t(x[std::size_t(r) * (k) + i]) * std::int64_t(w[std::size_t(c) * (k) + i]);
  float t = __fmul_rn(__fmul_rn(static_cast<float>(acc), xs[r]), ws[c]);
  if (bias) t = __fadd_rn(t, __bfloat162float(bias[c]));
  int mod = 0;
  const int actual = begin + r;
  for (int q = 0; q < count; ++q)
    if (actual >= ranges[q].begin && actual < ranges[q].end) mod = ranges[q].mod;
  const float g = __bfloat162float(__float2bfloat16_rn(t));
  out[std::size_t(r) * (n) + c] = __float2bfloat16_rn(__fmaf_rn(g, table[std::size_t(mod) * stride + c], __bfloat162float(h[std::size_t(begin + r) * (n) + c])));
}

__global__ void ref_swiglu(const std::int8_t* x, const float* xs, const std::int8_t* w, const float* ws,
                           const __nv_bfloat16* bias, __nv_bfloat16* y, int m, int h, int k) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const int r = int(idx / h), j = int(idx % h);
  if (r >= m || j >= h) return;
  long long acc_g = 0, acc_u = 0;
  for (int i = 0; i < k; ++i) {
    const std::int64_t xv = x[std::size_t(r) * (k) + i];
    acc_g += xv * std::int64_t(w[std::size_t(j) * (k) + i]);
    acc_u += xv * std::int64_t(w[std::size_t(h + j) * (k) + i]);
  }
  const float bg = bias ? __bfloat162float(bias[j]) : 0.f;
  const float bu = bias ? __bfloat162float(bias[h + j]) : 0.f;
  const float g = __fmaf_rn(__fmul_rn(static_cast<float>(acc_g), xs[r]), ws[j], bg);
  const float u = __fmaf_rn(__fmul_rn(static_cast<float>(acc_u), xs[r]), ws[h + j], bu);
  y[std::size_t(r) * (h) + j] = __float2bfloat16_rn(__fdividef(g, 1.f + __expf(-g)) * u);
}

void test_multiply(Rng& rng) {
  struct Case {
    int m, n, k;
    bool bias, zero_row;
  };
  for (const Case c : {Case{1, 8, 16, false, false},    Case{63, 130, 64, false, true},
                       Case{129, 256, 512, true, false}, Case{257, 1024, 5376, true, false},
                       Case{512, 512, 256, false, false}}) {
    auto x = rand_codes(rng, sz(c.m, c.k));
    if (c.zero_row) std::fill(x.begin(), x.begin() + c.k, 0);
    const auto xs = rand_scales(rng, c.m);
    auto w = rand_codes(rng, sz(c.n, c.k));
    const auto ws = rand_scales(rng, c.n);
    auto bias = c.bias ? rand_bf16(rng, c.n) : std::vector<__nv_bfloat16>{};
    const DeviceBuf<std::int8_t> dx(x), dw(w);
    const DeviceBuf<float> dxs(xs), dws(ws);
    const DeviceBuf<__nv_bfloat16> dbias(bias);
    DeviceBuf<__nv_bfloat16> fast(sz(c.m, c.n)), ref(sz(c.m, c.n));
    const linear::Coded coded{.codes = dx.ptr, .scale = dxs.ptr, .rows = c.m, .cols = c.k};
    const linear::Weight weight{.codes = dw.ptr, .scale = dws.ptr, .bias = bias.empty() ? nullptr : dbias.ptr,
                                .rows = c.n, .cols = c.k};
    linear::turing::multiply(coded, weight, fast.ptr, 0);
    ref_multiply<<<unsigned((sz(c.m, c.n) + 255) / 256), 256>>>(dx.ptr, dxs.ptr, dw.ptr, dws.ptr,
                                                                bias.empty() ? nullptr : dbias.ptr, ref.ptr, c.m, c.n, c.k);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    require(bit_equal(fast.download(), ref.download()),
            "multiply bit-exact mismatch at m=" + std::to_string(c.m) + " n=" + std::to_string(c.n) + " k=" +
                std::to_string(c.k) + (c.bias ? " with bias" : " without bias"));
    if (c.zero_row) {
      const auto out = fast.download(c.n);
      require(std::all_of(out.begin(), out.end(), [](const __nv_bfloat16& v) { return __bfloat162float(v) == 0.f; }),
              "multiply: the all-zero row did not give zeros");
    }
  }
  std::printf("  multiply: bit-exact on 5 shapes (tails, bias, zero row)\n");
}

void test_gate(Rng& rng) {
  for (const auto c : {std::pair<int, int>{63, 130}, {257, 512}}) {
    const int m = c.first, n = c.second, k = 512, begin = 3;
    auto x = rand_codes(rng, sz(m, k));
    const auto xs = rand_scales(rng, m);
    auto w = rand_codes(rng, sz(n, k));
    const auto ws = rand_scales(rng, n);
    auto bias = rand_bf16(rng, n);
    const std::vector<norm::Range> ranges = m > 100
                                               ? std::vector<norm::Range>{{0, 100, 0}, {100, 200, 1}, {200, m, 2}}
                                               : std::vector<norm::Range>{{0, 20, 1}, {20, m, 2}};
    const int stride = n + 3;
    auto table = std::vector<float>(sz(4, stride));
    for (float& t : table) t = 0.5f + static_cast<float>(rng.uniform());
    auto h = rand_bf16(rng, sz(begin + m, n));
    const DeviceBuf<std::int8_t> dx(x), dw(w);
    const DeviceBuf<float> dxs(xs), dws(ws), dtable(table);
    const DeviceBuf<__nv_bfloat16> dbias(bias), dh(h);
    DeviceBuf<norm::Range> dranges(ranges);
    DeviceBuf<__nv_bfloat16> inout(sz(begin + m, n)), ref(sz(m, n));
    inout.upload(h);
    const linear::Coded coded{.codes = dx.ptr, .scale = dxs.ptr, .rows = m, .cols = k};
    const linear::Weight weight{.codes = dw.ptr, .scale = dws.ptr, .bias = dbias.ptr, .rows = n, .cols = k};
    const linear::Gate gate{.h = inout.ptr,
                            .table = dtable.ptr,
                            .stride = stride,
                            .ranges = dranges.ptr,
                            .count = static_cast<int>(ranges.size()),
                            .begin = begin};
    linear::turing::multiply_gate(coded, weight, gate, 0);
    ref_gate<<<unsigned((sz(m, n) + 255) / 256), 256>>>(dx.ptr, dxs.ptr, dw.ptr, dws.ptr, dbias.ptr, dtable.ptr,
                                                        stride, dranges.ptr, static_cast<int>(ranges.size()), begin,
                                                        dh.ptr, ref.ptr, m, n, k);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    // The kernel writes rows [begin, begin+m) of h; compare exactly that region.
    require(bit_equal(test_gpu::download_vec<__nv_bfloat16>(inout.ptr + sz(begin, n), sz(m, n)), ref.download()),
            "multiply_gate bit-exact mismatch at m=" + std::to_string(m) + " n=" + std::to_string(n));
  }
  std::printf("  multiply_gate: bit-exact on 2 shapes (ranges, strided table, in-place h)\n");
}

void test_swiglu(Rng& rng) {
  for (const auto c : {std::pair<int, int>{63, 64}, {129, 256}, {257, 512}}) {
    const int m = c.first, h = c.second, k = 512;
    auto x = rand_codes(rng, sz(m, k));
    const auto xs = rand_scales(rng, m);
    auto w = rand_codes(rng, sz(2 * h, k));
    const auto ws = rand_scales(rng, 2 * h);
    auto bias = rand_bf16(rng, 2 * h);
    const DeviceBuf<std::int8_t> dx(x), dw(w);
    const DeviceBuf<float> dxs(xs), dws(ws);
    const DeviceBuf<__nv_bfloat16> dbias(bias);
    DeviceBuf<__nv_bfloat16> fast(sz(m, h)), ref(sz(m, h));
    const linear::Coded coded{.codes = dx.ptr, .scale = dxs.ptr, .rows = m, .cols = k};
    const linear::Weight weight{.codes = dw.ptr, .scale = dws.ptr, .bias = dbias.ptr, .rows = 2 * h, .cols = k};
    linear::turing::multiply_swiglu(coded, weight, fast.ptr, 0);
    const std::size_t elems = sz(m, h);
    ref_swiglu<<<unsigned((elems + 255) / 256), 256>>>(dx.ptr, dxs.ptr, dw.ptr, dws.ptr, dbias.ptr, ref.ptr, m, h, k);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    const auto fast_out = fast.download(), ref_out = ref.download();
    if (!bit_equal(fast_out, ref_out)) report_mismatch(fast_out, ref_out, h, "swiglu");
    require(bit_equal(fast_out, ref_out),
            "multiply_swiglu bit-exact mismatch at m=" + std::to_string(m) + " h=" + std::to_string(h));
  }
  std::printf("  multiply_swiglu: bit-exact on 3 shapes (gate/up split, staged halves)\n");
}

}

int main() {
  return check::run("kernels_linear_int8_turing", [] {
    test_gpu::require_cuda();
    Rng rng(20261205);
    std::printf("  device sm_%d (engine dispatches to these kernels on sm_75)\n", linear::device_sm());
    test_multiply(rng);
    test_gate(rng);
    test_swiglu(rng);
  });
}