#include "check.h"
#include "gpu/profile.h"
#include "core/check.h"
#include "int8_oracle.h"
#include "kernels/flash/flash.h"
#include "models/h3/kernels/video_vae_kernels.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {

using namespace h3;
using namespace h3::vae;

struct Grid {
  static constexpr int T = 2, H = 6, W = 6, th = 4, tw = 4, tiles = 4;
  static constexpr int hw = H * W, tile_hw = th * tw, S = T * tile_hw + k_dec_suffix_tokens;
  static constexpr int n_unique = T * hw, n_shared = n_unique + tiles * k_dec_suffix_tokens;
  static constexpr int tile_yx[8] = {0, 0, 0, 2, 2, 0, 2, 2};
  std::vector<int> offsets, owned_counts;
  std::vector<TileCover> covers;
  std::vector<std::int16_t> owned_lyx;
  int max_owned = 0;

  Grid() : offsets(hw + 1, 0), owned_counts(tiles, 0), owned_lyx(tiles * tile_hw, 0) {
    std::vector<std::vector<TileCover>> buckets(hw);
    auto w1 = [](int i, int u) { return (i > 0 && u < 2 ? (u + .5f) * .5f : 1.f) * (i == 0 && u >= 2 ? (3.5f - u) * .5f : 1.f); };
    for (int b = 0; b < tiles; ++b)
      for (int ly = 0; ly < th; ++ly)
        for (int lx = 0; lx < tw; ++lx)
          buckets[(tile_yx[2 * b] + ly) * W + tile_yx[2 * b + 1] + lx].push_back(
              {std::int16_t(b), std::int16_t(ly * tw + lx), w1(b / 2, ly) * w1(b % 2, lx)});
    for (int yx = 0; yx < hw; ++yx) {
      auto& vec = buckets[yx];
      float sum = 0.f;
      int best = 0;
      for (int i = 0; i < int(vec.size()); ++i) { sum += vec[i].weight; if (vec[i].weight > vec[best].weight) best = i; }
      for (TileCover& c : vec) { c.weight /= sum; covers.push_back(c); }
      offsets[yx + 1] = int(covers.size());
      owned_lyx[vec[best].tile * tile_hw + owned_counts[vec[best].tile]] = vec[best].local_yx;
      max_owned = std::max(max_owned, ++owned_counts[vec[best].tile]);
    }
  }
};

void verify_attention_and_gather(const Grid& g, cudaStream_t stream) {
  oracle::Random rng(20261203ULL);
  std::vector<__nv_bfloat16> qkv_s(std::size_t(g.n_shared) * k_dec_qkv_dim), qkv_d(std::size_t(g.tiles) * g.S * k_dec_qkv_dim);
  for (auto& v : qkv_s) v = __float2bfloat16(float(rng.gaussian() * 0.5));
  for (int b = 0; b < g.tiles; ++b)
    for (int r = 0; r < g.S; ++r) {
      const int sr = r < g.T * g.tile_hw
          ? ((r / g.tile_hw) * g.H + g.tile_yx[2 * b] + (r % g.tile_hw) / g.tw) * g.W + g.tile_yx[2 * b + 1] + (r % g.tw)
          : g.n_unique + b * k_dec_suffix_tokens + (r - g.T * g.tile_hw);
      std::memcpy(&qkv_d[std::size_t(b * g.S + r) * k_dec_qkv_dim], &qkv_s[std::size_t(sr) * k_dec_qkv_dim],
                  k_dec_qkv_dim * sizeof(__nv_bfloat16));
    }

  oracle::Buffer<__nv_bfloat16> d_qkv_s(qkv_s), d_qkv_d(qkv_d), d_qkv_ref(qkv_d);
  oracle::Buffer<__nv_bfloat16> d_ref(std::size_t(g.tiles) * g.S * k_dec_dim);
  oracle::Buffer<__nv_bfloat16> d_i8_d(std::size_t(g.tiles) * g.S * k_dec_dim), d_i8_t(std::size_t(g.n_shared) * k_dec_dim);
  oracle::Buffer<float2> d_rope(std::size_t(g.tiles) * g.S * k_dec_rope_pairs);
  oracle::Buffer<std::int32_t> d_segs(g.tiles + 1);
  oracle::Buffer<std::byte> d_ws(dec_attn_workspace_bytes(g.tiles, g.S));
  oracle::Buffer<int> d_yx(std::vector<int>(g.tile_yx, g.tile_yx + 8)), d_own_cnt(g.owned_counts);
  oracle::Buffer<std::int16_t> d_own_lyx(g.owned_lyx);
  const int s4_d = ((g.tiles * g.S + 7) / 8) * 8, s4_t = ((g.n_shared + 7) / 8) * 8;
  oracle::Buffer<std::uint8_t> d_q4_d(std::size_t(g.tiles) * g.S * (k_dec_dim / 2)), d_q4_t(std::size_t(g.n_shared) * (k_dec_dim / 2));
  oracle::Buffer<__half> d_s4_d(std::size_t(k_dec_heads) * s4_d), d_s4_t(std::size_t(k_dec_heads) * s4_t);

  launch_build_rope(g.tiles, g.T, g.th, g.tw, d_rope.pointer, d_segs.pointer, stream);
  flash::attend({.q = d_qkv_ref.pointer, .k = d_qkv_ref.pointer + k_dec_head_dim, .v = d_qkv_ref.pointer + 2 * k_dec_head_dim,
                 .row_stride = k_dec_qkv_dim, .head_stride = 3 * k_dec_head_dim, .rows = g.tiles * g.S,
                 .q_heads = k_dec_heads, .kv_heads = k_dec_heads, .head_dim = k_dec_head_dim, .norm = flash::Norm::rms,
                 .eps = k_dec_eps, .rope = d_rope.pointer, .rope_pairs = k_dec_rope_pairs, .mask = flash::Mask::full,
                 .segments = d_segs.pointer, .segment_count = g.tiles, .out = d_ref.pointer}, stream);
  launch_dec_attend_bf16(d_qkv_d.pointer, d_rope.pointer, g.tiles, g.S, d_ws.pointer, d_i8_d.pointer, stream);
  launch_dec_attend_quant(d_qkv_d.pointer, d_rope.pointer, g.tiles, g.S, d_ws.pointer, d_q4_d.pointer, d_s4_d.pointer, s4_d, stream);
  for (int tg = 0; tg < g.tiles; tg += 2) {
    const TileShareGather gather{d_yx.pointer + tg * 2, d_own_cnt.pointer + tg, d_own_lyx.pointer + tg * g.tile_hw,
                                 g.max_owned, tg, g.T, g.H, g.W, g.th, g.tw};
    launch_dec_attend_bf16(d_qkv_s.pointer, d_rope.pointer, 2, g.S, d_ws.pointer, d_i8_t.pointer, stream, gather);
    launch_dec_attend_quant(d_qkv_s.pointer, d_rope.pointer, 2, g.S, d_ws.pointer, d_q4_t.pointer, d_s4_t.pointer, s4_t, stream, gather);
  }
  CUDA_CHECK(cudaStreamSynchronize(stream));

  const auto ref = d_ref.download(), i8_d = d_i8_d.download(), i8_t = d_i8_t.download();
  const auto q4_d = d_q4_d.download(), q4_t = d_q4_t.download();
  const auto sc4_d = d_s4_d.download(), sc4_t = d_s4_t.download();
  double dot = 0, na = 0, nb = 0;
  for (std::size_t i = 0; i < ref.size(); ++i) {
    const double a = double(__bfloat162float(i8_d[i])), b = double(__bfloat162float(ref[i]));
    dot += a * b; na += a * a; nb += b * b;
  }
  check::require(dot / std::sqrt(na * nb) >= 0.999, "INT8 quantized attention cosine below 0.999");

  auto check_row = [&](int sr, int dr) {
    check::require(std::memcmp(&i8_t[std::size_t(sr) * k_dec_dim], &i8_d[std::size_t(dr) * k_dec_dim], k_dec_dim * 2) == 0 &&
                   std::memcmp(&q4_t[std::size_t(sr) * (k_dec_dim / 2)], &q4_d[std::size_t(dr) * (k_dec_dim / 2)], k_dec_dim / 2) == 0,
                   "TileShare gather output mismatch");
    for (int h = 0; h < k_dec_heads; ++h)
      check::require(std::memcmp(&sc4_t[std::size_t(h) * s4_t + sr], &sc4_d[std::size_t(h) * s4_d + dr], 2) == 0, "INT4 scale mismatch");
  };
  for (int b = 0; b < g.tiles; ++b) {
    for (int t = 0; t < g.T; ++t)
      for (int k = 0; k < g.owned_counts[b]; ++k) {
        const int lyx = g.owned_lyx[b * g.tile_hw + k];
        check_row((t * g.H + g.tile_yx[2 * b] + lyx / g.tw) * g.W + g.tile_yx[2 * b + 1] + lyx % g.tw, b * g.S + t * g.tile_hw + lyx);
      }
    for (int s = 0; s < k_dec_suffix_tokens; ++s)
      check_row(g.n_unique + b * k_dec_suffix_tokens + s, b * g.S + g.T * g.tile_hw + s);
  }
}

void verify_blend_norm_quant(const Grid& g, cudaStream_t stream) {
  oracle::Random rng(987654321ULL);
  std::vector<__half> x_tile(std::size_t(g.tiles) * g.S * k_dec_dim);
  std::vector<float> norm_w(k_dec_dim);
  for (auto& v : x_tile) v = __float2half(float(rng.gaussian()));
  for (auto& v : norm_w) v = float(0.5 + rng.uniform());

  const int s4 = ((g.n_shared + 7) / 8) * 8;
  oracle::Buffer<__half> d_xt(x_tile), d_xs8(std::size_t(g.n_shared) * k_dec_dim),
      d_xs4a(std::size_t(g.n_shared) * k_dec_dim), d_xs4b(std::size_t(g.n_shared) * k_dec_dim),
      d_s4a(std::size_t(k_dec_dim / 128) * s4), d_s4b(std::size_t(k_dec_dim / 128) * s4);
  oracle::Buffer<int> d_off(g.offsets);
  oracle::Buffer<TileCover> d_cov(g.covers);
  oracle::Buffer<float> d_nw(norm_w), d_acc(std::size_t(g.n_shared) * k_dec_dim), d_s8(g.n_shared);
  oracle::Buffer<std::int8_t> d_q8(std::size_t(g.n_shared) * k_dec_dim);
  oracle::Buffer<std::uint8_t> d_q4a(std::size_t(g.n_shared) * (k_dec_dim / 2)), d_q4b(std::size_t(g.n_shared) * (k_dec_dim / 2));

  auto mk = [&](int tg, int B, __half* xs) {
    return TileShareBlend{d_xt.pointer + std::size_t(tg) * g.S * k_dec_dim, d_off.pointer, d_cov.pointer,
                          tg, B, g.T, g.H, g.W, g.tile_hw, g.S, g.tiles, d_nw.pointer, d_acc.pointer, xs};
  };
  launch_tileshare_blend_norm_quant(mk(0, g.tiles, d_xs4a.pointer), d_q4a.pointer, d_s4a.pointer, s4, stream);
  for (int tg = 0; tg < g.tiles; tg += 2) {
    launch_tileshare_blend_norm_quant(mk(tg, 2, d_xs8.pointer), d_q8.pointer, d_s8.pointer, stream);
    launch_tileshare_blend_norm_quant(mk(tg, 2, d_xs4b.pointer), d_q4b.pointer, d_s4b.pointer, s4, stream);
  }
  CUDA_CHECK(cudaStreamSynchronize(stream));

  const auto xs8 = d_xs8.download(), xs4a = d_xs4a.download(), xs4b = d_xs4b.download();
  const auto q8 = d_q8.download();
  const auto s8 = d_s8.download();
  const auto q4a = d_q4a.download(), q4b = d_q4b.download();
  const auto s4a = d_s4a.download(), s4b = d_s4b.download();
  check::require(std::memcmp(xs4a.data(), xs4b.data(), xs4a.size() * 2) == 0 &&
                 std::memcmp(q4a.data(), q4b.data(), q4a.size()) == 0 &&
                 std::memcmp(s4a.data(), s4b.data(), s4a.size() * 2) == 0, "INT4 micro-batch blend mismatch");

  for (int r = 0; r < g.n_shared; ++r) {
    std::vector<double> row(k_dec_dim, 0.0);
    if (r < g.n_unique) {
      for (int e = g.offsets[r % g.hw]; e < g.offsets[r % g.hw + 1]; ++e) {
        const int tr = g.covers[e].tile * g.S + (r / g.hw) * g.tile_hw + g.covers[e].local_yx;
        for (int j = 0; j < k_dec_dim; ++j) row[j] += double(g.covers[e].weight) * double(__half2float(x_tile[std::size_t(tr) * k_dec_dim + j]));
      }
    } else {
      const int idx = r - g.n_unique, tr = (idx / k_dec_suffix_tokens) * g.S + g.T * g.tile_hw + (idx % k_dec_suffix_tokens);
      for (int j = 0; j < k_dec_dim; ++j) row[j] = double(__half2float(x_tile[std::size_t(tr) * k_dec_dim + j]));
    }
    double ss = 0.0;
    for (int j = 0; j < k_dec_dim; ++j) {
      const float hf = __half2float(__float2half(float(row[j])));
      check::require(std::abs(double(__half2float(xs8[std::size_t(r) * k_dec_dim + j])) - double(hf)) <= 1e-3, "INT8 x_shared mismatch");
      row[j] = double(hf); ss += row[j] * row[j];
    }
    const double rstd = 1.0 / std::sqrt(ss / double(k_dec_dim) + double(k_dec_eps));
    for (int j = 0; j < k_dec_dim; ++j) row[j] *= rstd * double(norm_w[j]);
    const std::vector<double> rot = oracle::rotate(row);
    double peak = 0.0;
    for (double v : rot) peak = std::max(peak, std::abs(v));
    const double ref_s = std::max(peak, 1e-30) / 127.0;
    check::require(std::abs(double(s8[r]) - ref_s) / ref_s < 1e-5, "INT8 blend scale mismatch");
    for (int j = 0; j < k_dec_dim; ++j)
      check::require(std::abs(int(q8[std::size_t(r) * k_dec_dim + j]) - std::clamp(int(std::nearbyint(rot[j] / ref_s)), -127, 127)) <= 1, "INT8 ConvRot code mismatch");
  }
}

}

int main() {
  return check::run("vae_tileshare", [] {
    if (gpu::read(0).cc < 80) throw check::Skip{"video VAE tileshare attention requires sm_80+"};
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) throw check::Skip{"no CUDA device"};
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));
    const Grid g;
    verify_attention_and_gather(g, stream);
    verify_blend_norm_quant(g, stream);
    CUDA_CHECK(cudaStreamDestroy(stream));
  });
}
