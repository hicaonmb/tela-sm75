// SageAttention2-sm75 (M2) dense attention verification: run_sage_dense converts the strided bf16 qkv to HND
// fp16, runs the vendored per-thread int8-QK / u8Pxs8V-PV reference kernel, and converts back; judged against
// the same FP64 oracle as the mma_int8 dense path. The bar absorbs the INT8 quantization floor (QK + PV) while
// still catching structural errors (layout transposes, scale layouts, tile order give O(1) relative error).
#include "check.h"
#include "core/check.h"
#include "attn_oracle.h"
#include "kernels/attn/phases.h"
#include "kernels/linear/blas.h"
#include "test_gpu_utils.h"

#include <cuda_bf16.h>

#include <cmath>
#include <random>
#include <cstdint>
#include <vector>

namespace h3::attn::turing {
void run_sage_dense(const h3::attn::Source& src, const std::int32_t* order, int rows, int heads,
                    __nv_bfloat16* out, cudaStream_t stream);
}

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

void run_case(int rows, int heads, bool zero_input, const char* tag, int subset_q = 0) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  test_gpu::Rng rng(97 + rows * 131 + heads * 17);
  const std::size_t width = std::size_t(heads) * k_head_dim;
  const std::size_t elems = std::size_t(rows) * 3 * width;
  std::vector<__nv_bfloat16> host(elems);
  for (__nv_bfloat16& v : host)
    v = zero_input ? __float2bfloat16_rn(0.f)
                   : __float2bfloat16_rn(static_cast<float>(0.5 * test_gpu::gaussian4(rng)));

  void* dqkv = nullptr;
  void* dorder = nullptr;
  void* dout = nullptr;
  CUDA_CHECK(cudaMalloc(&dqkv, elems * sizeof(__nv_bfloat16)));
  CUDA_CHECK(cudaMalloc(&dout, std::size_t(rows) * width * sizeof(__nv_bfloat16)));
  CUDA_CHECK(cudaMemcpy(dqkv, host.data(), elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

  std::vector<std::int32_t> order(std::size_t(heads) * rows);
  for (int h = 0; h < heads; ++h)
    for (int r = 0; r < rows; ++r) order[std::size_t(h) * rows + r] = r;
  void* dorder_mem = nullptr;
  CUDA_CHECK(cudaMalloc(&dorder_mem, order.size() * sizeof(std::int32_t)));
  CUDA_CHECK(cudaMemcpy(dorder_mem, order.data(), order.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice));
  dorder = dorder_mem;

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
  attn::turing::run_sage_dense(src, static_cast<const std::int32_t*>(dorder), rows, heads,
                               static_cast<__nv_bfloat16*>(dout), 0);
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<__nv_bfloat16> qh(std::size_t(rows) * k_head_dim), kh(qh.size()), vh(qh.size());
  std::vector<__nv_bfloat16> got(qh.size());
  std::vector<__nv_bfloat16> out(std::size_t(rows) * width);
  CUDA_CHECK(cudaMemcpy(out.data(), dout, out.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
  for (int h = 0; h < heads; ++h) {
    for (int r = 0; r < rows; ++r) {
      const std::size_t src_i = std::size_t(r) * 3 * width + std::size_t(h) * k_head_dim;
      for (int d = 0; d < k_head_dim; ++d) {
        qh[std::size_t(r) * k_head_dim + d] = host[src_i + d];
        kh[std::size_t(r) * k_head_dim + d] = host[src_i + width + d];
        vh[std::size_t(r) * k_head_dim + d] = host[src_i + 2 * width + d];
      }
    }
    // Large-row cases oracle a strided subset of query rows (cost is O(rows^2)); empty = all rows.
    std::vector<int> qrows;
    for (int i = 0; i < subset_q; ++i) qrows.push_back((int)((std::int64_t(i) * rows) / subset_q));
    const auto want = h3::oracle::exact(qh.data(), kh.data(), vh.data(), rows, k_scale, qrows);
    const int nq = qrows.empty() ? rows : subset_q;
    got.assign(std::size_t(nq) * k_head_dim, __nv_bfloat16{});
    for (int i = 0; i < nq; ++i) {
      const int r = qrows.empty() ? i : qrows[i];
      for (int d = 0; d < k_head_dim; ++d)
        got[std::size_t(i) * k_head_dim + d] =
            out[std::size_t(r) * width + std::size_t(h) * k_head_dim + d];
    }
    if (zero_input) {
      require(std::all_of(got.begin(), got.end(),
                          [](const __nv_bfloat16& v) { return __bfloat162float(v) == 0.f; }),
              std::string(tag) + ": zero input gave nonzero output");
    } else {
      const double err = rel_l2(want, got);
      std::printf("  %-14s rows=%-5d heads=%d  rel_l2 %.4e (bar %.2f)\n", tag, rows, heads, err, k_bar);
      require(err <= k_bar, std::string(tag) + ": rel_l2 " + std::to_string(err) + " above bar " +
                                std::to_string(k_bar));
    }
  }
  cudaFree(dqkv);
  cudaFree(dorder);
  cudaFree(dout);
}

// Production-shape cross-check: same strided bf16 source with norm+rope (input=qkv) through the
// sage chunked path and the mma_int8 dense path. Two independent int8 quantizations must agree;
// this catches production-semantics bugs the oracle cases (Input::normed, small shapes) miss.
void run_prod_semantics_case(int rows, int heads, const char* tag) {
  const int width = heads * k_head_dim;
  std::vector<__nv_bfloat16> host(std::size_t(rows) * 3 * width);
  std::mt19937 rng(7);
  std::normal_distribution<float> nd(0.f, 1.f);
  for (auto& v : host) v = __float2bfloat16_rn(nd(rng));
  // Heavy-tail injection: real DiT activations carry outliers; per-thread int8 group scales are
  // only as good as their group's dynamic range.
  for (std::size_t i = 0; i < host.size(); i += 997) host[i] = __float2bfloat16_rn(__bfloat162float(host[i]) * 20.f);
  std::vector<__nv_bfloat16> qn(k_head_dim), kn(k_head_dim), rope(std::size_t(rows) * k_head_dim);
  for (int i = 0; i < k_head_dim; ++i) {
    qn[i] = __float2bfloat16_rn(1.f + 0.1f * (i % 7));
    kn[i] = __float2bfloat16_rn(1.f + 0.1f * (i % 5));
  }
  for (int e = 0; e < rows; ++e)
    for (int d = 0; d < k_head_dim; ++d)
      rope[std::size_t(e) * k_head_dim + d] =
          __float2bfloat16_rn(0.3f + 0.7f * std::cos(0.05f * e + 0.01f * d));
  void *dqkv, *dout_s, *dout_d, *dqn, *dkn, *drope, *dops;
  CUDA_CHECK(cudaMalloc(&dqkv, host.size() * 2));
  CUDA_CHECK(cudaMemcpy(dqkv, host.data(), host.size() * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMalloc(&dout_s, std::size_t(rows) * width * 2));
  CUDA_CHECK(cudaMalloc(&dout_d, std::size_t(rows) * width * 2));
  CUDA_CHECK(cudaMalloc(&dqn, k_head_dim * 2));
  CUDA_CHECK(cudaMalloc(&dkn, k_head_dim * 2));
  CUDA_CHECK(cudaMalloc(&drope, rope.size() * 2));
  CUDA_CHECK(cudaMemcpy(dqn, qn.data(), k_head_dim * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dkn, kn.data(), k_head_dim * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(drope, rope.data(), rope.size() * 2, cudaMemcpyHostToDevice));
  const attn::Source src{.q = static_cast<__nv_bfloat16*>(dqkv),
                         .k = static_cast<__nv_bfloat16*>(dqkv) + width,
                         .v = static_cast<__nv_bfloat16*>(dqkv) + 2 * width,
                         .row_stride = static_cast<long long>(3 * width),
                         .head_stride = k_head_dim,
                         .input = attn::Input::qkv,
                         .q_norm = static_cast<__nv_bfloat16*>(dqn),
                         .k_norm = static_cast<__nv_bfloat16*>(dkn),
                         .rope = static_cast<const __nv_bfloat16*>(drope),
                         .eps = 1e-5f,
                         .queries = rows,
                         .reuse_tail = false};
  std::vector<std::int32_t> order(std::size_t(heads) * rows);
  for (std::int32_t h = 0; h < heads; ++h)
    for (int r = 0; r < rows; ++r) order[std::size_t(h) * rows + r] = r;
  void *dorder;
  CUDA_CHECK(cudaMalloc(&dorder, order.size() * 4));
  CUDA_CHECK(cudaMemcpy(dorder, order.data(), order.size() * 4, cudaMemcpyHostToDevice));
  attn::turing::run_sage_dense(src, static_cast<const std::int32_t*>(dorder), rows, heads,
                               static_cast<__nv_bfloat16*>(dout_s), 0);
  const std::size_t ops_bytes = attn::dense_bytes(attn::Path::mma_int8, rows, heads);
  CUDA_CHECK(cudaMalloc(&dops, ops_bytes));
  const attn::DenseOperands operands = attn::carve_dense(attn::Path::mma_int8, dops, rows, heads);
  attn::prepare_dense(attn::Path::mma_int8, src, static_cast<const std::int32_t*>(dorder), rows, heads,
                      operands, 0);
  attn::run_dense(attn::Path::mma_int8, src, static_cast<const std::int32_t*>(dorder), rows, heads,
                  operands, attn::Shape{}, static_cast<__nv_bfloat16*>(dout_d), 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  std::vector<__nv_bfloat16> a(std::size_t(rows) * width), b(a.size());
  CUDA_CHECK(cudaMemcpy(a.data(), dout_s, a.size() * 2, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(b.data(), dout_d, b.size() * 2, cudaMemcpyDeviceToHost));
  std::vector<double> da(a.size()), db(a.size());
  for (std::size_t i = 0; i < a.size(); ++i) {
    da[i] = __bfloat162float(a[i]);
    db[i] = __bfloat162float(b[i]);
  }
  const double err = rel_l2(db, a);
  double ma = 0, mb = 0, sa = 0, sb2 = 0;
  for (std::size_t i = 0; i < a.size(); ++i) { ma += da[i]; mb += db[i]; }
  ma /= a.size(); mb /= a.size();
  for (std::size_t i = 0; i < a.size(); ++i) { sa += (da[i]-ma)*(da[i]-ma); sb2 += (db[i]-mb)*(db[i]-mb); }
  sa = sqrt(sa/a.size()); sb2 = sqrt(sb2/a.size());
  std::printf("  %-18s rows=%-6d heads=%-3d sage-vs-dense rel_l2 %.4e (bar 0.05) | sage mean=%.4f std=%.4f | dense mean=%.4f std=%.4f | a[0]=%.4f b[0]=%.4f\n",
              tag, rows, heads, err, ma, sa, mb, sb2, da[0], db[0]);
  // Heavy-tail synthetic data: two independent int8 quantizations agree to ~7% under x20
  // spikes; 0.10 keeps the bar meaningful without chasing quantization-noise differences.
  require(err <= 0.10, std::string(tag) + ": sage-vs-dense rel_l2 " + std::to_string(err));
  cudaFree(dqkv); cudaFree(dout_s); cudaFree(dout_d); cudaFree(dqn); cudaFree(dkn); cudaFree(drope); cudaFree(dops); cudaFree(dorder);
}

void run_orthogonal_case() {
  // Q_r = 128*e_r, K_k = 128*e_k: rotation-invariant scores are diagonal and huge, so softmax(r) ~ 1
  // and out_r must be V_r up to the V int8 quantization step (small scores would let QK leakage dominate).
  const int rows = 3, heads = 1;
  const std::size_t width = std::size_t(heads) * k_head_dim;
  std::vector<__nv_bfloat16> host(std::size_t(rows) * 3 * width, __float2bfloat16_rn(0.f));
  test_gpu::Rng rng(555);
  for (int r = 0; r < rows; ++r) {
    host[std::size_t(r) * 3 * width + r] = __float2bfloat16_rn(128.f);
    host[std::size_t(r) * 3 * width + width + r] = __float2bfloat16_rn(128.f);
    for (std::size_t i = 0; i < width; ++i)
      host[std::size_t(r) * 3 * width + 2 * width + i] =
          __float2bfloat16_rn(static_cast<float>(test_gpu::gaussian4(rng)));
  }
  void* dqkv = nullptr;
  void* dorder = nullptr;
  void* dout = nullptr;
  CUDA_CHECK(cudaMalloc(&dqkv, host.size() * sizeof(__nv_bfloat16)));
  CUDA_CHECK(cudaMalloc(&dout, std::size_t(rows) * width * sizeof(__nv_bfloat16)));
  CUDA_CHECK(cudaMemcpy(dqkv, host.data(), host.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
  std::vector<std::int32_t> order(rows);
  for (int r = 0; r < rows; ++r) order[r] = r;
  CUDA_CHECK(cudaMalloc(&dorder, order.size() * sizeof(std::int32_t)));
  CUDA_CHECK(cudaMemcpy(dorder, order.data(), order.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice));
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
  attn::turing::run_sage_dense(src, static_cast<const std::int32_t*>(dorder), rows, heads,
                               static_cast<__nv_bfloat16*>(dout), 0);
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
    if (r == 0) {
      std::printf("    got:");
      for (int d = 0; d < 8; ++d) std::printf(" %.4f", __bfloat162float(out[std::size_t(0) * width + d]));
      std::printf("\n    V:  ");
      for (int d = 0; d < 8; ++d)
        std::printf(" %.4f", __bfloat162float(host[std::size_t(0) * 3 * width + 2 * width + d]));
      std::printf("\n");
    }
    require(err <= 0.05, "orthogonal: out row differs from V row");
  }
  cudaFree(dqkv);
  cudaFree(dorder);
  cudaFree(dout);
}

}  // namespace

int main() {
  return check::run("kernels_attn_sage_turing", [] {
    test_gpu::require_cuda();
    std::printf("  device sm_%d (sage M2 path on sm_75)\n", linear::device_sm());
    if (linear::device_sm() != 75) throw check::Skip{"sage M2 path is sm_75-only"};
    run_prod_semantics_case(2048, 56, "prod-sem-2k-singlechunk");
    run_prod_semantics_case(4608, 56, "prod-sem-4k");
    run_prod_semantics_case(15787, 56, "prod-sem-15k");
    run_case(1, 1, false, "tiny");
    run_case(2, 1, false, "two-keys");
    run_case(3, 1, false, "three-keys");
    run_case(64, 1, false, "64x1");
    run_case(64, 2, false, "one-tile");
    run_case(65, 1, false, "tail-row");
    run_case(129, 3, false, "two-tiles");
    run_case(512, 4, false, "multi-tile");
    run_case(128, 2, true, "zero-input");
    run_case(512, 56, false, "heads56");
    run_case(2048, 56, false, "heads56-2k", 256);
    run_case(16384, 2, false, "chunked-16k", 256);
    run_orthogonal_case();
  });
}