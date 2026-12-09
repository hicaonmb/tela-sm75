// Dense attention (mma_int8) verification: run_dense dispatches to the m8n8k16 Turing kernels on sm_75 and to
// the Sage-style kernel on sm_80+, and both are judged against the same FP64 oracle. The bar absorbs the INT8
// quantization floor while still catching structural errors (wrong fragment halves, scales, or tile order give
// O(1) relative error). Input::normed keeps the kernel-side path under test: rotate + quantize + mma + softmax.
#include "check.h"
#include "core/check.h"
#include "attn_oracle.h"
#include "kernels/attn/phases.h"
#include "kernels/linear/blas.h"
#include "test_gpu_utils.h"

#include <cuda_bf16.h>

#include <cmath>
#include <cstdint>
#include <vector>

namespace {

using namespace h3;
using check::require;

constexpr int k_head_dim = attn::head_dim;
constexpr double k_scale = 0.08838834764831845;  // 1/sqrt(128)
constexpr double k_bar = 0.15;

double rel_l2(const std::vector<double>& want, const std::vector<__nv_bfloat16>& got) {
  double diff = 0, norm = 0;
  for (std::size_t i = 0; i < want.size(); ++i) {
    const double e = double(__bfloat162float(got[i])) - want[i];
    diff += e * e;
    norm += want[i] * want[i];
  }
  return std::sqrt(diff / norm);
}

void run_case(int rows, int heads, bool zero_input, const char* tag) {
  test_gpu::Rng rng(97 + rows * 131 + heads * 17);
  const std::size_t width = std::size_t(heads) * k_head_dim;
  const std::size_t elems = std::size_t(rows) * 3 * width;
  std::vector<__nv_bfloat16> host(elems);
  for (__nv_bfloat16& v : host)
    v = zero_input ? __float2bfloat16_rn(0.f)
                   : __float2bfloat16_rn(static_cast<float>(0.5 * test_gpu::gaussian4(rng)));

  void* dqkv = nullptr;
  void* dorder = nullptr;
  void* dws = nullptr;
  void* dout = nullptr;
  CUDA_CHECK(cudaMalloc(&dqkv, elems * sizeof(__nv_bfloat16)));
  CUDA_CHECK(cudaMalloc(&dout, std::size_t(rows) * width * sizeof(__nv_bfloat16)));
  CUDA_CHECK(cudaMemcpy(dqkv, host.data(), elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

  std::vector<std::int32_t> order(std::size_t(heads) * rows);
  for (int h = 0; h < heads; ++h)
    for (int r = 0; r < rows; ++r) order[std::size_t(h) * rows + r] = r;
  CUDA_CHECK(cudaMalloc(&dorder, order.size() * sizeof(std::int32_t)));
  CUDA_CHECK(cudaMemcpy(dorder, order.data(), order.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice));

  const std::size_t ws_bytes = attn::dense_bytes(attn::Path::mma_int8, rows, heads);
  CUDA_CHECK(cudaMalloc(&dws, ws_bytes));

  const attn::Source src{.q = static_cast<__nv_bfloat16*>(dqkv),
                         .k = static_cast<__nv_bfloat16*>(dqkv) + width,
                         .v = static_cast<__nv_bfloat16*>(dqkv) + 2 * width,
                         .row_stride = static_cast<long long>(3 * width),
                         .head_stride = k_head_dim,
                         .input = attn::Input::normed,
                         .q_norm = nullptr,
                         .k_norm = nullptr,
                         .rope = nullptr,
                         .eps = 0.f,
                         .queries = rows,
                         .reuse_tail = false};
  const attn::DenseOperands ops = attn::carve_dense(attn::Path::mma_int8, dws, rows, heads);
  attn::prepare_dense(attn::Path::mma_int8, src, static_cast<const std::int32_t*>(dorder), rows, heads, ops, 0);
  attn::run_dense(attn::Path::mma_int8, src, static_cast<const std::int32_t*>(dorder), rows, heads, ops,
                  attn::Shape{4, 2}, static_cast<__nv_bfloat16*>(dout), 0);
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<__nv_bfloat16> out(std::size_t(rows) * width);
  CUDA_CHECK(cudaMemcpy(out.data(), dout, out.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

  for (int h = 0; h < heads; ++h) {
    std::vector<__nv_bfloat16> qh(std::size_t(rows) * k_head_dim), kh(qh.size()), vh(qh.size());
    for (int r = 0; r < rows; ++r) {
      for (int d = 0; d < k_head_dim; ++d) {
        const std::size_t src_i = std::size_t(r) * 3 * width + std::size_t(h) * k_head_dim + d;
        qh[std::size_t(r) * k_head_dim + d] = host[src_i];
        kh[std::size_t(r) * k_head_dim + d] = host[src_i + width];
        vh[std::size_t(r) * k_head_dim + d] = host[src_i + 2 * width];
      }
    }
    const auto want = h3::oracle::exact(qh.data(), kh.data(), vh.data(), rows, k_scale);
    std::vector<__nv_bfloat16> got(std::size_t(rows) * k_head_dim);
    for (int r = 0; r < rows; ++r)
      for (int d = 0; d < k_head_dim; ++d)
        got[std::size_t(r) * k_head_dim + d] = out[std::size_t(r) * width + std::size_t(h) * k_head_dim + d];
    if (zero_input) {
      require(std::all_of(got.begin(), got.end(),
                          [](const __nv_bfloat16& v) { return __bfloat162float(v) == 0.f; }),
              std::string(tag) + ": zero input gave nonzero output");
      continue;
    }
    const double err = rel_l2(want, got);
    std::printf("  %-14s rows=%-5d heads=%d  rel_l2 %.4e (bar %.2f)\n", tag, rows, heads, err, k_bar);
    require(err <= k_bar, std::string(tag) + ": rel_l2 " + std::to_string(err) + " above bar " + std::to_string(k_bar));
  }

  cudaFree(dqkv);
  cudaFree(dorder);
  cudaFree(dws);
  cudaFree(dout);
}

void run_orthogonal_case() {
  // Q_r = 8*e_r, K_k = 8*e_k: rotation-invariant scores are diagonal, so softmax(r) ~ 1 and out_r must be V_r.
  const int rows = 3, heads = 1;
  const std::size_t width = std::size_t(heads) * k_head_dim;
  std::vector<__nv_bfloat16> host(std::size_t(rows) * 3 * width, __float2bfloat16_rn(0.f));
  test_gpu::Rng rng(555);
  for (int r = 0; r < rows; ++r) {
    host[std::size_t(r) * 3 * width + r] = __float2bfloat16_rn(8.f);           // q block
    host[std::size_t(r) * 3 * width + width + r] = __float2bfloat16_rn(8.f);   // k block
    for (std::size_t i = 0; i < width; ++i)                                    // v block random
      host[std::size_t(r) * 3 * width + 2 * width + i] =
          __float2bfloat16_rn(static_cast<float>(test_gpu::gaussian4(rng)));
  }
  void* dqkv = nullptr;
  void* dorder = nullptr;
  void* dws = nullptr;
  void* dout = nullptr;
  CUDA_CHECK(cudaMalloc(&dqkv, host.size() * sizeof(__nv_bfloat16)));
  CUDA_CHECK(cudaMalloc(&dout, std::size_t(rows) * width * sizeof(__nv_bfloat16)));
  CUDA_CHECK(cudaMemcpy(dqkv, host.data(), host.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
  std::vector<std::int32_t> order(std::size_t(heads) * rows);
  for (int r = 0; r < rows; ++r) order[r] = r;
  CUDA_CHECK(cudaMalloc(&dorder, order.size() * sizeof(std::int32_t)));
  CUDA_CHECK(cudaMemcpy(dorder, order.data(), order.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice));
  const std::size_t ws_bytes = attn::dense_bytes(attn::Path::mma_int8, rows, heads);
  CUDA_CHECK(cudaMalloc(&dws, ws_bytes));
  const attn::Source src{.q = static_cast<__nv_bfloat16*>(dqkv),
                         .k = static_cast<__nv_bfloat16*>(dqkv) + width,
                         .v = static_cast<__nv_bfloat16*>(dqkv) + 2 * width,
                         .row_stride = static_cast<long long>(3 * width),
                         .head_stride = k_head_dim,
                         .input = attn::Input::normed,
                         .q_norm = nullptr,
                         .k_norm = nullptr,
                         .rope = nullptr,
                         .eps = 0.f,
                         .queries = rows,
                         .reuse_tail = false};
  const attn::DenseOperands ops = attn::carve_dense(attn::Path::mma_int8, dws, rows, heads);
  attn::prepare_dense(attn::Path::mma_int8, src, static_cast<const std::int32_t*>(dorder), rows, heads, ops, 0);
  attn::run_dense(attn::Path::mma_int8, src, static_cast<const std::int32_t*>(dorder), rows, heads, ops,
                  attn::Shape{4, 2}, static_cast<__nv_bfloat16*>(dout), 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  std::vector<__nv_bfloat16> out(std::size_t(rows) * width);
  CUDA_CHECK(cudaMemcpy(out.data(), dout, out.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
  for (int r = 0; r < rows; ++r) {
    double err = 0;
    for (int d = 0; d < k_head_dim; ++d) {
      const double e = double(__bfloat162float(out[std::size_t(r) * width + d])) -
                       double(__bfloat162float(host[std::size_t(r) * 3 * width + 2 * width + d]));
      err = std::max(err, std::fabs(e));
    }
    std::printf("  orthogonal     row %d max_abs_err %.5f (expect ~V_r)\n", r, err);
    require(err <= 0.05, "orthogonal: out row differs from V row");
  }
  cudaFree(dqkv);
  cudaFree(dorder);
  cudaFree(dws);
  cudaFree(dout);
}

}

int main() {
  return check::run("kernels_attn_dense_turing", [] {
    test_gpu::require_cuda();
    std::printf("  device sm_%d (engine dispatches the mma_int8 path by compute capability)\n", linear::device_sm());
    run_orthogonal_case();
    run_case(1, 1, false, "tiny");
    run_case(2, 1, false, "two-keys");
    run_case(3, 1, false, "three-keys");
    run_case(64, 2, false, "one-tile");
    run_case(65, 1, false, "tail-row");
    run_case(129, 3, false, "two-tiles");
    run_case(512, 4, false, "multi-tile");
    run_case(128, 2, true, "zero-input");
  });
}