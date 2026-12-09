#include "check.h"
#include "core/check.h"
#include "core/math.h"
#include "core/safetensors.h"
#include "gpu/profile.h"
#include "kernels/linear/linear.h"
#include "kernels/norm/norm.h"
#include "test_gpu_utils.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace {

using namespace h3;
using check::require;
using test_gpu::DeviceBuf;
using test_gpu::Int4DeviceWeight;
using test_gpu::Int4HostWeight;
using test_gpu::Rng;
using test_gpu::sz;

void test_synthetic_shapes(bool break_lora, bool break_nibble) {
  struct Case {
    const char* name;
    int m, n, k, r, g;
    bool bias;
  };
  const Case cases[] = {
      {"g64_tiny_odd_k", 1, 64, 64, 64, 64, false},    {"g64_odd_k192", 17, 136, 192, 64, 64, true},
      {"g64_rank32", 64, 256, 256, 32, 64, false},     {"g128_tiny", 1, 128, 128, 64, 128, false},
      {"g128_non_mult", 131, 256, 512, 64, 128, true}, {"g128_dit_qkv", 145, 512, 5376, 64, 128, false},
      {"g128_rank32", 64, 256, 256, 32, 128, false},
  };
  Rng rng{42};
  for (const auto& c : cases) {
    const Int4HostWeight hw = test_gpu::make_int4_weight(rng, c.n, c.k, c.r, c.g, c.bias);
    const auto x_host = test_gpu::rand_bf16_g4(rng, sz(c.m, c.k));
    std::vector<int> rows;
    const int n_check = std::min(c.m, 6);
    for (int ri = 0; ri < n_check; ++ri) rows.push_back((ri * (c.m - 1)) / std::max(1, n_check - 1));
    const double max_rel = test_gpu::run_int4_oracle(hw, x_host, c.m, linear::Path::base, rows, break_lora, break_nibble);
    std::printf("  [synthetic %-14s] m=%-4d n=%-4d k=%-4d r=%-2d g=%-3d rel_l2=%.3e\n", c.name, c.m, c.n, c.k, c.r, c.g, max_rel);
    require(max_rel < 6.0e-3, std::string("synthetic oracle mismatch on ") + c.name + ": rel_l2=" + std::to_string(max_rel));
  }
}

void test_fused_ops(bool break_swiglu_quant) {
  Rng rng{1337};
  for (int grp : {128, 64}) {
    const double rel = test_gpu::check_int4_dual_swiglu(rng, linear::Path::base, 133, 160, 512, 64, grp);
    std::printf("  [DualSwiGLU g=%-3d] rel_l2=%.3e\n", grp, rel);
    require(rel < 5.0e-3, "DualSwiGLU mismatch");
  }

  const std::size_t gate_diffs = test_gpu::check_int4_gate(rng, linear::Path::base, 160, 256, 512, 64, 128, 0);
  std::printf("  [multiply_gate g=128] bit_diffs=%zu / %zu\n", gate_diffs, sz(160, 256) * 2u);
  require(gate_diffs == 0, "multiply_gate bit mismatch");

  for (int grp : {128, 64}) {
    const auto p = test_gpu::check_int4_quantize_norm(rng, linear::Path::base, 0, 135, 256, 5376, 64, grp);
    std::printf("  [quantize_norm g=%-3d] q_code_diffs=%d / %zu | lora_t_rel=%.3e\n", grp, p.q_diffs, p.q_bytes, p.t_rel);
    require(p.q_big_diffs == 0 && p.q_diffs < static_cast<int>(p.q_bytes / 10000u), "quantize_norm code mismatch");
    require(p.t_rel < 2.0e-3, "quantize_norm lora_t mismatch");
  }

  for (int grp : {128, 64}) {
    const int n = 32, k = 256;
    const auto res = test_gpu::rand_f32_g4(rng, sz(n, k));
    const DeviceBuf<float> res_dev(res);
    DeviceBuf<std::uint8_t> qw_dev(sz(n, k / 2));
    DeviceBuf<__half> ws_dev(sz(n, k / grp));
    linear::int4::quantize_residual_weight(res_dev.ptr, n, k, 0.90f, qw_dev.ptr, ws_dev.ptr, 0, grp);
    CUDA_CHECK(cudaDeviceSynchronize());
    const auto qw_h = qw_dev.download();

    int mismatches = 0;
    std::vector<double> blk(sz(grp));
    for (int r = 0; r < n; ++r) {
      for (int g = 0; g < k / grp; ++g) {
        for (int j = 0; j < grp; ++j) blk[sz(j)] = static_cast<double>(res[sz(r, k) + sz(g * grp + j)]);
        test_gpu::hadamard_f64(blk.data(), grp);
        double pm = 0.0, nm = 0.0;
        for (int j = 0; j < grp; ++j) {
          pm = std::max(pm, blk[sz(j)]);
          nm = std::max(nm, -blk[sz(j)]);
        }
        const double s = test_gpu::scalar_f64(__float2half_rn(static_cast<float>(std::clamp(std::max(pm / 7.0, nm / 8.0) * 0.90, 1e-7, 65504.0))));
        for (int j = 0; j < grp; ++j) {
          const int col = g * grp + j;
          const int q_ref = static_cast<int>(std::clamp(std::lrint(blk[sz(j)] / s), -8L, 7L));
          const int q_got = test_gpu::unpack_s4(qw_h[sz(r, k / 2) + sz(col >> 1)], col & 1);
          if (std::abs(q_ref - q_got) > 1) ++mismatches;
        }
      }
    }
    std::printf("  [quantize_residual_weight g=%-3d] mismatches=%d\n", grp, mismatches);
    require(mismatches == 0, "quantize_residual_weight mismatch");
  }

  {
    const auto p = test_gpu::check_int4_swiglu_quantize(rng, linear::Path::base, 145, 256, 256, 128, 64, 64, 128, break_swiglu_quant);
    std::printf("  [multiply_swiglu_quantize g=128] q_diffs=%zu s_diffs=%zu lora_t_rel=%.3e fc2_y_rel=%.3e\n",
                p.q_diffs, p.s_diffs, p.t_rel, p.y_rel);
    require(p.q_diffs == 0 && p.s_diffs == 0, "multiply_swiglu_quantize code/scale mismatch");
    require(p.t_rel < 2.0e-3 && p.y_rel < 1.0e-3, "multiply_swiglu_quantize lora_t/fc2 mismatch");
  }

  for (int r_fc1 : {32, 0}) {
    const auto p = test_gpu::check_int4_swiglu_quantize(rng, linear::Path::base, 277, 512, 512, 256, r_fc1, 32, 256);
    std::printf("  [multiply_swiglu_quantize g=256 r_fc1=%d] lora_t_rel=%.3e fc2_y_rel=%.3e\n", r_fc1, p.t_rel, p.y_rel);
    require(p.t_rel < 3.0e-3 && p.y_rel < 3.0e-3, "multiply_swiglu_quantize g=256 mismatch");
  }
}

void test_real_checkpoint(const std::filesystem::path& ckpt_path, bool break_lora, bool break_nibble) {
  if (!std::filesystem::exists(ckpt_path)) {
    std::printf("  [real checkpoint] %s not found, skipping real-weight oracle\n", ckpt_path.c_str());
    return;
  }
  Safetensors st(ckpt_path);
  Rng rng{2026};
  for (const char* lname : {"blocks.0.attn.qkv_proj", "blocks.33.attn.out_proj", "blocks.24.mlp.fc1", "blocks.49.mlp.fc2"}) {
    const std::string p(lname);
    const TensorView &qw_v = st.at(p + ".q_weight"), &ws_v = st.at(p + ".w_scale"), &lu_v = st.at(p + ".lora_up");
    Int4HostWeight hw{static_cast<int>(qw_v.shape[0]), static_cast<int>(qw_v.shape[1]) * 2, static_cast<int>(lu_v.shape[1]),
                      (static_cast<int>(qw_v.shape[1]) * 2) / static_cast<int>(ws_v.shape[1]),
                      check::read<std::uint8_t>(st, p + ".q_weight"), check::read<__half>(st, p + ".w_scale"),
                      check::read<__nv_bfloat16>(st, p + ".lora_up"), check::read<__nv_bfloat16>(st, p + ".lora_down"),
                      check::read<__nv_bfloat16>(st, p + ".smooth_scale"), {}};
    const int m = 32;
    const bool is_fc2 = p.find("fc2") != std::string::npos;
    std::vector<__nv_bfloat16> x_host(sz(m, hw.k));
    for (int r = 0; r < m; ++r)
      for (int c = 0; c < hw.k; ++c)
        x_host[sz(r, hw.k) + sz(c)] = __float2bfloat16_rn(
            static_cast<float>(test_gpu::gaussian4(rng) * test_gpu::scalar_f64(hw.smooth_scale[sz(c)]) * (is_fc2 && c % 257 == 3 ? 50.0 : 1.0)));

    const double max_rel = test_gpu::run_int4_oracle(hw, x_host, m, linear::Path::base, {0, 15, 31}, break_lora, break_nibble);
    std::printf("  [real %-24s] [%5d x %5d] g=%-3d rel_l2=%.3e\n", lname, hw.n, hw.k, hw.grp, max_rel);
    require(max_rel < 3.5e-3, std::string("real oracle mismatch on ") + lname + ": rel_l2=" + std::to_string(max_rel));
  }
}

void run_bench(int grp) {
  struct BenchShape {
    const char* name;
    int m, n, k;
    bool swiglu;
  };
  constexpr int rank = 64;
  double total_ms = 0.0, total_flops = 0.0;
  std::printf("\n=== W4A4 SVDQuant (r=64, g=%d, H_%d) DiT 4-Shape Benchmark (M=30310) ===\n", grp, grp);
  std::printf("%-10s %14s %9s %9s %9s %10s %10s\n", "layer", "shape", "quant_ms", "gemm_ms", "total_ms", "gemm_TOPS", "eff_TOPS");
  Rng rng{77};
  for (const auto& s : {BenchShape{"qkv_proj", 30310, 21504, 5376, false}, {"out_proj", 30310, 5376, 7168, false},
                        {"mlp_fc1", 30310, 28672, 5376, true}, {"mlp_fc2", 30310, 5376, 14336, false}}) {
    const Int4DeviceWeight dw(test_gpu::make_int4_weight(rng, s.n, s.k, rank, grp));
    DeviceBuf<__nv_bfloat16> x_dev(sz(s.m, s.k)), y_dev(sz(s.m, s.swiglu ? s.n / 2 : s.n));
    DeviceBuf<std::uint8_t> coded_mem(linear::int4::coded_bytes(linear::Input::plain, s.m, s.k, rank, grp));
    x_dev.fill_byte(0x3c);
    linear::Coded c{};
    const double q_ms = test_gpu::bench_ms([&] {
      c = linear::quantize(linear::Format::int4, linear::Path::base, linear::Input::plain, x_dev.ptr, s.m, s.k, coded_mem.ptr, 0, &dw.view);
    }, 3, 15);
    const double g_ms = test_gpu::bench_ms([&] {
      if (s.swiglu) linear::multiply_swiglu(linear::Format::int4, linear::Path::base, c, dw.view, y_dev.ptr, 0);
      else linear::multiply(linear::Format::int4, linear::Path::base, c, dw.view, y_dev.ptr, 0);
    }, 3, 15);
    const double tot = q_ms + g_ms, flops = 2.0 * static_cast<double>(s.m) * s.n * s.k;
    total_ms += tot;
    total_flops += flops;
    char sh[32];
    std::snprintf(sh, sizeof(sh), "%d->%d", s.k, s.n);
    std::printf("%-10s %14s %9.3f %9.3f %9.3f %10.1f %10.1f\n", s.name, sh, q_ms, g_ms, tot, flops / (g_ms * 1e9), flops / (tot * 1e9));
  }
  std::printf("TOTAL 1 block = %.3f ms | 300 block calls (6 steps x 50 blks) = %.3f s | eff TOPS-eq = %.1f\n",
              total_ms, total_ms * 0.3, total_flops / (total_ms * 1e9));
}

void run_block_pipeline_bench(int M, const char* tag) {
  constexpr int rank = 64, grp = 128, hidden = 5376, attn_k = 7168, ffn = 14336, chunk = 6144;
  Rng rng{88};
  const Int4DeviceWeight w_qkv(test_gpu::make_int4_weight(rng, 21504, hidden, rank, grp));
  const Int4DeviceWeight w_out(test_gpu::make_int4_weight(rng, hidden, attn_k, rank, grp));
  const Int4DeviceWeight w_fc1(test_gpu::make_int4_weight(rng, 2 * ffn, hidden, rank, grp));
  const Int4DeviceWeight w_fc2(test_gpu::make_int4_weight(rng, hidden, ffn, rank, grp));

  DeviceBuf<__nv_bfloat16> h_dev(sz(M, hidden)), qkv_dev(sz(M, 21504)), attn_dev(sz(M, attn_k)), y_dev(sz(M, hidden));
  DeviceBuf<__nv_bfloat16> fc1_buf(sz(chunk, ffn)), norm_w(sz(hidden));
  DeviceBuf<float> mod_tbl(sz(6, hidden));
  const DeviceBuf<norm::Range> ranges_dev(std::vector<norm::Range>{{0, M, 0}});
  h_dev.fill_byte(0x3c);
  attn_dev.fill_byte(0x3c);
  norm_w.fill_byte(0x3f);
  mod_tbl.zero();

  DeviceBuf<std::uint8_t> c_qkv(linear::int4::coded_bytes(linear::Input::plain, M, hidden, rank, grp));
  DeviceBuf<std::uint8_t> c_out(linear::int4::coded_bytes(linear::Input::plain, M, attn_k, rank, grp));
  DeviceBuf<std::uint8_t> c_fc1(linear::int4::coded_bytes(linear::Input::plain, chunk, hidden, rank, grp));
  DeviceBuf<std::uint8_t> c_fc2(linear::int4::coded_bytes(linear::Input::plain, chunk, ffn, rank, grp));

  const linear::Norm norm1{norm_w.ptr, 1e-6f, mod_tbl.ptr, mod_tbl.ptr + hidden, 6 * hidden, ranges_dev.ptr, 1, std::nullopt};
  const linear::Norm norm2{norm_w.ptr, 1e-6f, mod_tbl.ptr + 3 * hidden, mod_tbl.ptr + 4 * hidden, 6 * hidden, ranges_dev.ptr, 1, std::nullopt};
  const linear::Gate gate1{h_dev.ptr, mod_tbl.ptr + 2 * hidden, 6 * hidden, ranges_dev.ptr, 1, 0};
  const linear::Gate gate2{h_dev.ptr, mod_tbl.ptr + 5 * hidden, 6 * hidden, ranges_dev.ptr, 1, 0};

  auto run_block = [&](bool fused) {
    const linear::Coded cq = linear::quantize_norm(linear::Format::int4, linear::Path::base, norm1, h_dev.ptr, 0, M, hidden, c_qkv.ptr, 0, &w_qkv.view, y_dev.ptr);
    linear::multiply(linear::Format::int4, linear::Path::base, cq, w_qkv.view, qkv_dev.ptr, 0);
    const linear::Coded co = linear::quantize(linear::Format::int4, linear::Path::base, linear::Input::plain, attn_dev.ptr, M, attn_k, c_out.ptr, 0, &w_out.view);
    if (fused) {
      linear::multiply_gate(linear::Format::int4, linear::Path::base, co, w_out.view, gate1, 0);
    } else {
      linear::multiply(linear::Format::int4, linear::Path::base, co, w_out.view, y_dev.ptr, 0);
      norm::gate(h_dev.ptr, y_dev.ptr, mod_tbl.ptr + 2 * hidden, 6 * hidden, ranges_dev.ptr, 1, hidden, 0);
    }
    for (int begin = 0; begin < M; begin += chunk) {
      const int n = std::min(chunk, M - begin);
      const linear::Coded cf1 = linear::quantize_norm(linear::Format::int4, linear::Path::base, norm2, h_dev.ptr, begin, n, hidden, c_fc1.ptr, 0, &w_fc1.view, y_dev.ptr);
      if (fused) {
        const linear::Coded cf2 = linear::int4::multiply_swiglu_quantize(cf1, w_fc1.view, w_fc2.view, c_fc2.ptr, fc1_buf.ptr, 0);
        linear::Gate g2 = gate2;
        g2.begin = begin;
        linear::multiply_gate(linear::Format::int4, linear::Path::base, cf2, w_fc2.view, g2, 0);
      } else {
        linear::multiply_swiglu(linear::Format::int4, linear::Path::base, cf1, w_fc1.view, fc1_buf.ptr, 0);
        const linear::Coded cf2 = linear::quantize(linear::Format::int4, linear::Path::base, linear::Input::plain, fc1_buf.ptr, n, ffn, c_fc2.ptr, 0, &w_fc2.view);
        linear::multiply(linear::Format::int4, linear::Path::base, cf2, w_fc2.view, y_dev.ptr + sz(begin, hidden), 0);
      }
    }
    if (!fused) norm::gate(h_dev.ptr, y_dev.ptr, mod_tbl.ptr + 5 * hidden, 6 * hidden, ranges_dev.ptr, 1, hidden, 0);
  };

  const double block_flops = 2.0 * static_cast<double>(M) *
                             (21504.0 * hidden + static_cast<double>(hidden) * attn_k + 2.0 * ffn * hidden + static_cast<double>(hidden) * ffn);
  const double ms_unfused = test_gpu::bench_ms([&] { run_block(false); }, 2, 8);
  const double ms_fused = test_gpu::bench_ms([&] { run_block(true); }, 2, 8);
  std::printf("\n=== DiT Full Block Linear Pipeline (%s, M=%d, chunk=%d) ===\n", tag, M, chunk);
  std::printf("  Unfused (sep SwiGLU+Q+Gate): %7.3f ms/blk | 300 blks = %6.3f s | eff = %6.1f TOPS-eq\n",
              ms_unfused, ms_unfused * 0.3, block_flops / (ms_unfused * 1e9));
  std::printf("  Fused   (SwiGLUQuant+Gate ): %7.3f ms/blk | 300 blks = %6.3f s | eff = %6.1f TOPS-eq (delta = %+.3f ms/blk, %+.3f s/300blks)\n",
              ms_fused, ms_fused * 0.3, block_flops / (ms_fused * 1e9), ms_fused - ms_unfused, (ms_fused - ms_unfused) * 0.3);
}

}

int main(int argc, char** argv) {
  return check::run("kernels_linear_int4", [&] {
    test_gpu::require_cuda();
    if (gpu::read(0).cc < 80) throw check::Skip{"INT4/W4A4 requires sm_80+ (s8/s4 MMA + SWAR unpack)"};
    bool do_bench = false, break_lora = false, break_nibble = false, break_sq = false;
    const char* ckpt_env = std::getenv("H3_W4A4_CKPT");
    std::filesystem::path ckpt_path = ckpt_env ? std::filesystem::path(ckpt_env) : std::filesystem::path{};
    for (int i = 1; i < argc; ++i) {
      const std::string arg(argv[i]);
      if (arg == "--bench") do_bench = true;
      else if (arg == "--break-lora") break_lora = true;
      else if (arg == "--break-nibble") break_nibble = true;
      else if (arg == "--break-swiglu-quant") break_sq = true;
      else if (arg == "--ckpt" && i + 1 < argc) ckpt_path = argv[++i];
    }

    std::printf("=== test_kernels_linear_int4%s%s ===\n", break_lora ? " [BREAK-LORA]" : "",
                break_nibble ? " [BREAK-NIBBLE]" : "");
    test_synthetic_shapes(break_lora, break_nibble);
    if (!break_lora && !break_nibble) test_fused_ops(break_sq);
    if (!ckpt_path.empty()) test_real_checkpoint(ckpt_path, break_lora, break_nibble);
    if (do_bench) {
      run_bench(128);
      run_block_pipeline_bench(30310, "3s 0.92MP");
      run_block_pipeline_bench(92641, "10.1s 0.92MP");
    }
  });
}
