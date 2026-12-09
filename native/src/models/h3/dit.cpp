#include "models/h3/dit_graph.h"
#include "models/common/hessian.h"
#include "kernels/linear/blas.h"
#include "models/h3/dit.h"
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cstdio>
#include <vector>
#include "models/h3/dit_sampler.h"
#include "models/h3/dit_sampler_internal.h"

#include "core/check.h"
#include "core/math.h"
#include "core/perf.h"
#include "kernels/attn/attn.h"
#include "kernels/attn/chunked.h"
#include "kernels/attn/reuse.h"
#include "models/h3/kernels/dit_embed.h"
#include "nn/ctx.h"
#include "nn/linear.h"
#include "nn/mlp.h"
#include "nn/norm.h"
#include "plan/cache.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace h3::plan {
void blend_pdd_head_gpu(const __nv_bfloat16* head_bank, const float* bias_bank, std::size_t one_w, std::size_t one_b,
                        int start, int count, const float* host_weights, __nv_bfloat16* out_w, float* out_b,
                        cudaStream_t stream);
}

namespace h3::model {
namespace {

constexpr int k_inner = heads * head_dim;
constexpr float k_visual_pin = 0.999f;
constexpr float k_audio_pin = 1.f;

void add_block_linears(std::vector<lora::Linear>& out, const std::string& prefix) {
  out.push_back({prefix + "attn.qkv_proj", 3 * k_inner, hidden});
  out.push_back({prefix + "attn.out_proj", hidden, k_inner});
  out.push_back({prefix + "mlp.fc1", 2 * ffn, hidden});
  out.push_back({prefix + "mlp.fc2", hidden, ffn});
}

void require_audio_stream(bool available) {
  if (!available)
    throw std::runtime_error("evaluate: image-only checkpoint has no audio stream (pass --frames 1 --audio none)");
}

int tag_of(layout::Kind kind) {
  switch (kind) {
    case layout::Kind::text: return 1;
    case layout::Kind::audio:
    case layout::Kind::cond_audio:
    case layout::Kind::ref_audio: return 2;
    case layout::Kind::video:
    case layout::Kind::cond:
    case layout::Kind::ref_img: return 0;
  }
  throw std::runtime_error("modulation: unknown segment kind");
}

std::vector<float> frame_timesteps(std::span<const float> mask, int frames, std::size_t channels, float stream_t,
                                   float sigma, float pin) {
  if (frames <= 0 || mask.empty()) return {};
  if (std::all_of(mask.begin(), mask.end(), [](float m) { return m >= 1.f - 1e-3f; })) return {};
  const std::size_t denom = channels * std::size_t(frames);
  if (denom == 0 || mask.size() % denom != 0)
    throw std::runtime_error("request: per-row denoise mask levels are not supported");
  const std::size_t spatial = mask.size() / denom;
  const auto label = [&](float m) { return m >= 1.f - 1e-3f ? stream_t : std::min(1.f - m * sigma, pin); };
  std::vector<float> out(std::size_t(frames), stream_t);
  for (int t = 0; t < frames; ++t) {
    const float first = label(mask[std::size_t(t) * spatial]);
    for (std::size_t c = 0; c < channels; ++c) {
      const std::size_t base = (c * std::size_t(frames) + std::size_t(t)) * spatial;
      for (std::size_t s = 0; s < spatial; ++s)
        if (label(mask[base + s]) != first)
          throw std::runtime_error("request: per-row denoise mask levels are not supported");
    }
    out[std::size_t(t)] = first;
  }
  return out;
}

float active_stream_timestep(std::span<const float> per_frame, float stream_t) {
  if (per_frame.empty()) return stream_t;
  for (float t : per_frame)
    if (t == stream_t) return stream_t;
  return per_frame.front();
}

int count_ranges(const Modulation& mod, int rows) {
  return int(std::count_if(mod.ranges.begin(), mod.ranges.end(), [&](const norm::Range& r) { return r.begin < rows; }));
}

bool should_fuse_gate(const gpu::Profile& profile) noexcept {
  return linear::is_quantized(profile.precision.weights);
}

nn::Linear make_linear(const linear::Weight& w, linear::Format format, linear::Path path,
                       std::span<const lora::Factors> branch) noexcept {
  return {.w = w, .format = format, .path = path, .branch = branch, .chunk_rows = 0};
}

nn::Mlp make_mlp(const linear::Weight& fc1, const linear::Weight& fc2, linear::Format format, linear::Path path,
                 std::span<const lora::Factors> fc1_branch, std::span<const lora::Factors> fc2_branch,
                 int fused_chunk_rows) noexcept {
  return {.fc1 = make_linear(fc1, format, path, fc1_branch),
          .fc2 = make_linear(fc2, format, path, fc2_branch),
          .act = nn::Activation::swiglu,
          .chunk_rows = mlp_rows,
          .fused_chunk_rows = fused_chunk_rows};
}

linear::Weight sized_weight(const linear::Weight& w, int rows, int cols) noexcept {
  if (w.rows > 0 && w.cols > 0) return w;
  linear::Weight out = w;
  out.rows = rows;
  out.cols = cols;
  return out;
}

nn::AdaNorm refiner_norm(const __nv_bfloat16* weight, const Buffers& b) noexcept {
  return {.weight = weight, .eps = eps, .shift = b.zeros, .scale = b.zeros, .stride = 0,
          .ranges = b.text_range, .count = 1};
}

struct RefPostCtx {
  const lora::RefBranch* ref_lora = nullptr;
  const lora::RefBlock* blk = nullptr;
  const nn::AdaNorm* norm = nullptr;
  const __nv_bfloat16* h = nullptr;
  void* scratch = nullptr;
};

void post_ref_qkv(void* raw, int row_begin, nn::Tensor<__nv_bfloat16> out, const nn::Gate*,
                  nn::Tensor<const __nv_bfloat16>, linear::Input, cudaStream_t stream) {
  const auto* r = static_cast<const RefPostCtx*>(raw);
  r->ref_lora->add_qkv(*r->blk, r->norm->raw(), r->h, row_begin, row_begin + out.rows, out.data, r->scratch, stream,
                       row_begin);
}

void post_ref_out(void* raw, int, nn::Tensor<__nv_bfloat16> out, const nn::Gate* gate,
                  nn::Tensor<const __nv_bfloat16> in, linear::Input, cudaStream_t stream) {
  const auto* r = static_cast<const RefPostCtx*>(raw);
  if (gate) r->ref_lora->add_out_gate(*r->blk, in.data, 0, in.rows, gate->raw(), r->scratch, stream);
  else r->ref_lora->add_out(*r->blk, in.data, 0, in.rows, out.data, r->scratch, stream);
}

void post_ref_fc1(void* raw, int row_begin, nn::Tensor<__nv_bfloat16> out, const nn::Gate*,
                  nn::Tensor<const __nv_bfloat16>, linear::Input, cudaStream_t stream) {
  const auto* r = static_cast<const RefPostCtx*>(raw);
  r->ref_lora->add_fc1(*r->blk, r->norm->raw(), r->h, row_begin, out.rows, row_begin, row_begin + out.rows, out.data,
                       r->scratch, stream);
}

void post_ref_fc2(void* raw, int row_begin, nn::Tensor<__nv_bfloat16> out, const nn::Gate* gate,
                  nn::Tensor<const __nv_bfloat16> in, linear::Input in_kind, cudaStream_t stream) {
  const auto* r = static_cast<const RefPostCtx*>(raw);
  if (gate)
    r->ref_lora->add_fc2_gate(*r->blk, in.data, row_begin, in.rows, row_begin, row_begin + in.rows, gate->raw(),
                              r->scratch, stream, in_kind);
  else
    r->ref_lora->add_fc2(*r->blk, in.data, row_begin, in.rows, row_begin, row_begin + in.rows, out.data, r->scratch,
                         stream, in_kind);
}

void run_qkv_chunked_attn(Model& model, const Block& block, const plan::Position& at, const plan::Settings& attention,
                          const attn::Rows& rows, const nn::AdaNorm& norm1, nn::Tensor<__nv_bfloat16> h,
                          const nn::Linear& qkv_lin, const nn::LinearHooks& qkv_hooks, nn::Ctx& ac) {
  const gpu::Precision& precision = model.profile.precision;
  Buffers& b = model.buffers;
  const cudaStream_t stream = ac.stream;
  const int n = rows.active_rows, total_rows = at.layout->rows;
  std::fprintf(stderr, "[trace] chunked_attn variant=%d chunk=%d step=%d\n", int(attention.variant),
               b.qkv_chunk, at.step);  // TEMP
  const int stat_slot = at.block * 2 + b.qkv_cfg_branch;
  float* lagged_k_mean = b.qkv_stats + std::size_t(stat_slot) * attn::chunked::stats_floats_per_slot(heads);
  float* lagged_v_peak = lagged_k_mean + std::size_t(heads) * attn::head_dim;
  const bool has_lagged = b.qkv_stats_valid[stat_slot];
  const int tail_begin = plan::reusable_begin(*at.layout);
  auto attn_ws = ac.alloc_ws(b.attn_ws_bytes);

  __nv_bfloat16* reuse_store =
      rows.reuse == attn::Reuse::store ? model.plan.cache->acquire_store(at.block, stream) : nullptr;
  const __nv_bfloat16* reuse_load =
      rows.reuse == attn::Reuse::load ? model.plan.cache->acquire_load(at.block, stream) : nullptr;

  auto feed_chunks = [&](auto&& consume_chunk, auto&& consume_tail) {
    perf::Range nvtx_lin("linear");
    for (int r0 = 0; r0 < n; r0 += b.qkv_chunk) {
      auto cs = ac.scope();
      const int len = std::min(b.qkv_chunk, n - r0);
      auto qkv = ac.alloc<__nv_bfloat16>(len, 3 * k_inner);
      qkv_lin.forward_slice(ac, norm1, h, r0, len, qkv, qkv_hooks);
      if (reuse_store)
        attn::chunked::extract_reuse_kv_chunk(qkv.data, block.k_norm, b.rope, eps, r0, len, tail_begin, total_rows,
                                              heads, reuse_store, stream);
      consume_chunk(qkv.data, r0, len);
    }
    if (reuse_store) model.plan.cache->commit_store(at.block, stream);
    if (reuse_load) {
      consume_tail(reuse_load);
      model.plan.cache->release_load(at.block, stream, at.block + 1 < plan::reuse_blocks_for_step(attention, at));
    }
  };

  perf::state().qkv_chunk.hit(true);
  if (plan::is_dense_step(attention, at)) {
    const auto* dense_order = static_cast<const std::int32_t*>(b.plan_state);
    const auto* dense_inv = dense_order + std::size_t(heads) * total_rows;
    const attn::chunked::DenseCtx dctx = attn::chunked::dense_begin(
        precision.dense, total_rows, n, heads, has_lagged, attn_ws.data, dense_order, dense_inv, block.q_norm,
        block.k_norm, b.rope, eps, b.attn, lagged_k_mean, lagged_v_peak, b.qkv_v_peak_next, stream);
    feed_chunks([&](const __nv_bfloat16* qkv, int r0, int len) { attn::chunked::dense_consume_chunk(dctx, qkv, r0, len, stream); },
                [&](const __nv_bfloat16* tail) { attn::chunked::dense_consume_reuse_tail(dctx, tail, stream); });
    perf::Range nvtx_attn("attention");
    attn::chunked::dense_finish_and_run(dctx, attn::pick_shape(precision.dense, gpu::device(model.profile.facts)),
                                        b.attn, stream);
  } else {
    const void* spark_state = static_cast<const char*>(b.plan_state) + plan::dense_state_bytes(*at.layout, heads);
    const plan::SparkTables st = plan::spark_tables(*at.layout, heads, spark_state);
    const std::size_t perm_stride = round_up(std::size_t(heads) * st.sparse_rows * 4, std::size_t(256));
    auto* query_perm = static_cast<std::int32_t*>(b.plan_scratch);
    auto* key_perm = reinterpret_cast<std::int32_t*>(static_cast<char*>(b.plan_scratch) + perm_stride);

    plan::ReblockCache* rb_cache = model.plan.reblock_cache.get();
    if (rb_cache) rb_cache->wait_d2h(stream);
    const int warmup = plan::warmup_steps(attention, at.steps), spark_idx = at.step - warmup;
    const bool want_reuse = rb_cache && at.steps >= warmup + 2 && spark_idx > 0 &&
                            rb_cache->can_reuse(at.block, at.step, st.sparse_rows, heads);
    if (want_reuse) {
      rb_cache->load_async(at.block, at.step, key_perm, stream);
      if (rows.reuse == attn::Reuse::load)
        attn::compact_query_permutation(key_perm, st.order, total_rows, st.sparse_rows, heads, n, query_perm, stream);
      else
        query_perm = key_perm;
    }
    attn::chunked::SparkCtx sctx = attn::chunked::spark_begin(
        precision.sparse, total_rows, n, heads, st.sparse_rows, attention.topk, want_reuse, has_lagged, attn_ws.data,
        b.attn, st.order, st.q_samples, st.sample_slot, st.sample_count, query_perm, key_perm, block.q_norm,
        block.k_norm, b.rope, eps, lagged_k_mean, lagged_v_peak, b.qkv_v_peak_next, stream);
    feed_chunks([&](const __nv_bfloat16* qkv, int r0, int len) { attn::chunked::spark_consume_chunk(sctx, qkv, r0, len, stream); },
                [&](const __nv_bfloat16* tail) { attn::chunked::spark_consume_reuse_tail(sctx, tail, stream); });
    perf::Range nvtx_attn("attention");
    if (!want_reuse) {
      attn::chunked::spark_even_reblock(sctx, stream);
      if (rb_cache && at.steps >= warmup + 2 && spark_idx >= 0 && at.step + 1 < at.steps)
        rb_cache->store_async(at.block, at.step, key_perm, stream);
      if (rows.reuse == attn::Reuse::load)
        attn::compact_query_permutation(key_perm, st.order, total_rows, st.sparse_rows, heads, n, query_perm, stream);
      else
        sctx.query_perm = key_perm;
    }
    attn::chunked::spark_finish_and_run(sctx, b.attn, stream);
    if (rb_cache) rb_cache->wait_d2h(stream);
  }
  b.qkv_stats_valid[stat_slot] = true;
}

void run_full_attn(Model& model, const Block& block, const plan::Position& at, const plan::Settings& attention,
                   const attn::Rows& rows, const nn::AdaNorm& norm1, nn::Tensor<__nv_bfloat16> h,
                   const nn::Linear& qkv_lin, const nn::LinearHooks& qkv_hooks, nn::Ctx& ac) {
  const gpu::Precision& precision = model.profile.precision;
  const Buffers& b = model.buffers;
  const cudaStream_t stream = ac.stream;
  perf::state().qkv_chunk.hit(false, b.qkv_chunk <= 0 ? "rows<=32k" : "bf16", false);

  auto qkv_full = ac.alloc<__nv_bfloat16>(at.layout->rows, 3 * k_inner);
  {
    perf::Range nvtx_lin("linear");
    qkv_lin.forward_slice(ac, norm1, h, 0, rows.active_rows, qkv_full.slice(0, rows.active_rows), qkv_hooks);
  }
  auto attn_ws = ac.alloc_ws(b.attn_ws_bytes);
  attn::Args args{.qkv = qkv_full.data, .q_norm = block.q_norm, .k_norm = block.k_norm, .rope = b.rope, .eps = eps,
                  .rows = at.layout->rows, .heads = heads, .device = gpu::device(model.profile.facts),
                  .path = precision.dense, .workspace = attn_ws.data, .workspace_bytes = attn_ws.bytes, .out = b.attn};
  perf::Range nvtx_attn("attention");
  const attn::Plan plan = plan::make(attention, at, rows, args, model.plan, b.plan_state, b.plan_scratch, stream);
  std::fprintf(stderr, "[trace] full_attn variant=%d keys=%d step=%d\n", int(attention.variant), int(plan.keys),
               at.step);  // TEMP
  if (plan.keys != attn::Keys::all) args.path = precision.sparse;
  attn::attend(args, plan, stream);
  plan::finish(attention, at, plan, model.plan, b.plan_state, b.attn, stream);
}

std::vector<float> build_pdd_grid(int n, float flow_shift) {
  std::vector<float> grid(std::size_t(n) + 1);
  const float shift = flow_shift > 0.f ? flow_shift : 1.f;
  for (int k = 0; k <= n; ++k) grid[std::size_t(k)] = shift_sigma(float(n - k) / float(n), 1.f, shift);
  return grid;
}

std::pair<const __nv_bfloat16*, const float*> select_video_head(const Weights& w, const Request& request, int step,
                                                                cudaStream_t stream) {
  if (w.pdd_steps <= 1) return {w.video_head, w.video_head_bias};
  const float cur_sigma = request.sigmas[step];
  const float next_sigma = request.sigmas[std::min(step + 1, int(request.sigmas.size()) - 1)];
  std::vector<float> fallback;
  std::span<const float> grid = w.pdd_sigmas;
  if (int(grid.size()) < w.pdd_steps + 1) {
    fallback = build_pdd_grid(w.pdd_steps, request.shift_video);
    grid = fallback;
  }
  const PddSpan span = pdd_span(grid, w.pdd_steps, cur_sigma, next_sigma);
  const std::size_t one_w = std::size_t(video_in) * hidden, one_b = std::size_t(video_in);
  if (span.stop == span.start + 1)
    return {w.video_head + std::size_t(span.start) * one_w, w.video_head_bias + std::size_t(span.start) * one_b};

  const int count = span.stop - span.start;
  float weights[64];
  float dt_sum = 0.f;
  for (int k = 0; k < count && k < 64; ++k) {
    weights[k] = grid[span.start + k] - grid[span.start + k + 1];
    dt_sum += weights[k];
  }
  if (!(dt_sum > 0.f)) throw std::runtime_error("select_video_head: non-positive dt span");
  for (int k = 0; k < count && k < 64; ++k) weights[k] /= dt_sum;
  plan::blend_pdd_head_gpu(w.video_head, w.video_head_bias, one_w, one_b, span.start, count, weights, w.video_head_dyn,
                           w.video_head_dyn_bias, stream);
  return {w.video_head_dyn, w.video_head_dyn_bias};
}

void embed_layout_inputs(const Weights& w, const Buffers& b, const Request& request, float sigma, const float* x_in,
                         cudaStream_t stream) {
  const layout::Layout& layout = request.layout;
  const float* x_audio = x_in + b.latents.video_floats;
  const float sigma_v = std::max(sigma, 1e-6f);
  const float carry =
      request.audio_scale == 1.f ? 1.f : shift_sigma(sigma_v, request.shift_video, request.shift_audio) / sigma_v;
  embed::patchify(x_in, request.video_t, request.video_h, request.video_w, b.video_rows, stream);
  if (request.audio_t > 0) embed::pack_audio(x_audio, request.audio_t, carry, b.audio_rows, stream);

  int cond_video = 0, cond_audio = 0;
  for (const layout::Segment& segment : layout.segments) {
    const int n = segment.end - segment.begin;
    __nv_bfloat16* to = b.h + std::size_t(layout.engine_row[segment.begin]) * hidden;
    switch (segment.kind) {
      case layout::Kind::text:
        CUDA_CHECK(cudaMemcpyAsync(to, b.text, std::size_t(n) * hidden * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice,
                                   stream));
        break;
      case layout::Kind::cond:
      case layout::Kind::ref_img:
        embed::project(b.cond_video + std::size_t(cond_video) * video_in, n, video_in, w.video_patch,
                       w.video_patch_bias, to, stream);
        cond_video += n;
        break;
      case layout::Kind::cond_audio:
      case layout::Kind::ref_audio:
        require_audio_stream(w.audio_patch != nullptr);
        embed::project(b.cond_audio + std::size_t(cond_audio) * audio_in, n, audio_in, w.audio_patch,
                       w.audio_patch_bias, to, stream);
        cond_audio += n;
        break;
      case layout::Kind::audio:
        require_audio_stream(w.audio_patch != nullptr);
        embed::project(b.audio_rows, n, audio_in, w.audio_patch, w.audio_patch_bias, to, stream);
        break;
      case layout::Kind::video:
        embed::project(b.video_rows, n, video_in, w.video_patch, w.video_patch_bias, to, stream);
        break;
    }
  }
}

void run_dit_blocks_eager(Model& model, const Request& request, int step, const Modulation& mod,
                          const plan::Settings& attention, bool allow_block_progress, cudaStream_t stream) {
  const Weights& w = model.weights;
  const Buffers& b = model.buffers;
  const layout::Layout& layout = request.layout;
  const int steps = int(request.sigmas.size()) - 1;
  std::optional<Ring> ring;
  if (model.resident_blocks < block_count) {
    if (b.stream_ring == nullptr ||
        model.stream_pieces.copies.size() != std::size_t(block_count - model.resident_blocks))
      throw std::logic_error("evaluate: stream_ring or stream_pieces not prepared for streamed blocks");
    ring.emplace(model.stream_pieces, 2, static_cast<std::byte*>(b.stream_ring), stream);
    ring->prefetch();
  }
  for (int block = 0; block < block_count; ++block) {
    const plan::Position at{.step = step, .steps = steps, .block = block, .layout = &layout};
    if (block < model.resident_blocks) {
      run_block(model, w.blocks[block], at, mod, attention, b.h, stream);
    } else {
      auto guard = ring->lease(block - model.resident_blocks);
      const Block local =
          rebase_block(w.blocks[block], model.heap.base_address() + w.block_offset[block], std::uintptr_t(guard.ptr));
      run_block(model, local, at, mod, attention, b.h, stream);
    }
    if (allow_block_progress && model.progress && model.progress->on_block &&
        (((block + 1) % 5 == 0) || block + 1 == block_count)) {
      model.progress->on_block(model.progress->ctx, step, steps, block + 1, block_count, stream);
    }
  }
}

void run_dit_blocks(Model& model, const Request& request, int step, const Modulation& mod,
                    const plan::Settings& attention, cudaStream_t stream) {
  struct EagerCtx {
    Model* model;
    const Request* request;
    int step;
    const Modulation* mod;
    const plan::Settings* attention;
    cudaStream_t stream;
  };
  EagerCtx ctx{&model, &request, step, &mod, &attention, stream};
  dispatch_dit_blocks(
      model, request, step, int(request.sigmas.size()) - 1, attention, stream,
      [](void* raw, bool allow_block_progress) {
        auto* c = static_cast<EagerCtx*>(raw);
        run_dit_blocks_eager(*c->model, *c->request, c->step, *c->mod, *c->attention, allow_block_progress, c->stream);
      },
      &ctx);
}

void capture_head_outputs(const Weights& w, const Buffers& b, const Request& request, int step, float sigma,
                          const Modulation& mod, const float* x_in, float* denoised, const DwdCapture* capture,
                          cudaStream_t stream) {
  const layout::Layout& layout = request.layout;
  const auto video = std::find_if(layout.segments.begin(), layout.segments.end(),
                                  [](const layout::Segment& segment) { return segment.kind == layout::Kind::video; });
  const float* curve = b.curve + std::size_t(step) * b.timesteps * curve_dim;
  if (capture != nullptr) {
    const int v_rows = video->end - video->begin;
    const __nv_bfloat16* vh = b.h + std::size_t(layout.engine_row[video->begin]) * hidden;
    if (capture->video_h)
      CUDA_CHECK(cudaMemcpyAsync(capture->video_h, vh, std::size_t(v_rows) * hidden * sizeof(__nv_bfloat16),
                                 cudaMemcpyDeviceToDevice, stream));
    if (capture->t_emb)
      CUDA_CHECK(cudaMemcpyAsync(capture->t_emb, curve + std::size_t(mod.video_t) * curve_dim,
                                 std::size_t(curve_dim) * sizeof(float), cudaMemcpyDeviceToDevice, stream));
  }
  norm::project_adaln(curve, int(mod.timesteps.size()), w.head_adaln, w.head_adaln_bias, 2 * hidden, b.head_adaln,
                      stream);
  const float* shift = b.head_adaln + std::size_t(mod.video_t) * 2 * hidden;
  const auto [vh_ptr, vb_ptr] = select_video_head(w, request, step, stream);
  embed::run_head(b.h + std::size_t(layout.engine_row[video->begin]) * hidden, video->end - video->begin, w.head_norm,
                  eps, shift, shift + hidden, vh_ptr, vb_ptr, video_in, b.head_rows, stream);
  embed::denoise(b.head_rows, request.video_t, request.video_h, request.video_w, x_in, sigma, denoised, stream);
  if (request.audio_t <= 0) return;

  const float* x_audio = x_in + b.latents.video_floats;
  const bool audio_forced = !request.mask_audio.empty() &&
                            std::all_of(request.mask_audio.begin(), request.mask_audio.end(), [](float m) { return m == 0.f; });
  if (audio_forced) {
    CUDA_CHECK(cudaMemcpyAsync(denoised + b.latents.video_floats, x_audio,
                               (b.latents.floats - b.latents.video_floats) * sizeof(float), cudaMemcpyDeviceToDevice,
                               stream));
    return;
  }
  const auto audio = std::find_if(layout.segments.begin(), layout.segments.end(),
                                  [](const layout::Segment& segment) { return segment.kind == layout::Kind::audio; });
  const float* ashift = b.head_adaln + std::size_t(mod.audio_t) * 2 * hidden;
  embed::run_head(b.h + std::size_t(layout.engine_row[audio->begin]) * hidden, audio->end - audio->begin, w.head_norm,
                  eps, ashift, ashift + hidden, w.audio_head, w.audio_head_bias, audio_in, b.head_rows, stream);
  const float sigma_v = std::max(sigma, 1e-6f);
  const float sigma_a =
      request.audio_scale == 1.f ? sigma_v : shift_sigma(sigma_v, request.shift_video, request.shift_audio);
  embed::denoise_audio(b.head_rows, request.audio_t, x_audio, sigma, sigma_a, request.audio_scale,
                       denoised + b.latents.video_floats, stream);
}

}

namespace detail {

DitScratchBytes measure_dit_scratch(const Model& model, int rows, int text, int ref_rows,
                                    const plan::Settings& attention, const layout::Layout& layout,
                                    const layout::Layout* layout_uncond) {
  const gpu::Precision& precision = model.profile.precision;
  const linear::Format format = precision.weights;
  const linear::Path lin_path = precision.linear;
  const bool fused_quant = linear::is_quantized(format);
  const bool fuse_gate = should_fuse_gate(model.profile);

  DitScratchBytes out;
  out.needs_full_y = !fuse_gate;
  out.swiglu_chunk = fused_quant ? std::min(rows, model.profile.facts.l2 >= (32ull << 20) ? 6144 : 8192)
                                 : std::min(mlp_rows, rows);
  // sm_75 long sequences: when Sage M2 fits its workspace gate, skip QKV chunking so attention
  // runs through run_full_attn's sage path instead of the chunked dense one -- sage is ~1.5x the
  // dense mma_int8 kernel, and its full-sequence K/V quantization needs the unchunked QKV anyway.
  out.qkv_chunk = (fused_quant && !attn::sage_fits(rows, heads)) ? plan::resolve_qkv_chunk(attention, rows, model.profile.facts.l2) : 0;

  if (out.qkv_chunk > 0) {
    out.attn_ws = attn::chunked::dense_workspace_bytes(precision.dense, rows, heads);
    if (attention.variant == plan::Variant::spark) {
      const int sparse_n = layout_uncond
                               ? std::max(plan::spark_sparse_rows(layout), plan::spark_sparse_rows(*layout_uncond))
                               : plan::spark_sparse_rows(layout);
      out.attn_ws = std::max(out.attn_ws, attn::chunked::spark_workspace_bytes(rows, sparse_n, heads));
    }
  } else {
    out.attn_ws = attn::workspace_bytes(precision.dense, rows, heads);
    if (attention.variant == plan::Variant::spark)
      out.attn_ws = std::max(out.attn_ws, attn::workspace_bytes(precision.sparse, rows, heads));
  }
  out.attn_ws = round_up(out.attn_ws, std::size_t(256));

  static constexpr __nv_bfloat16 k_dummy_bf16{};
  static constexpr float k_dummy_f32 = 0.f;
  static constexpr norm::Range k_dummy_range{0, 1, 0};
  const auto dummy_tap = +[](void*, int, const __nv_bfloat16*, int, int, cudaStream_t) {};
  const auto dummy_post = +[](void*, int, nn::Tensor<__nv_bfloat16>, const nn::Gate*,
                              nn::Tensor<const __nv_bfloat16>, linear::Input, cudaStream_t) {};

  const nn::AdaNorm ada{.weight = &k_dummy_bf16, .eps = eps, .shift = &k_dummy_f32, .scale = &k_dummy_f32,
                        .stride = 6 * hidden, .ranges = &k_dummy_range, .count = 1};
  const nn::Tensor<__nv_bfloat16> h_text{nullptr, text, hidden}, attn_text{nullptr, text, k_inner};
  const nn::Tensor<__nv_bfloat16> h_full{nullptr, rows, hidden}, attn_full{nullptr, rows, k_inner};
  const nn::Gate gate = nn::Gate::ranged(h_full, &k_dummy_f32, 6 * hidden, &k_dummy_range, 1);
  const Weights& w = model.weights;

  nn::Ctx ref_ac = nn::Ctx::measure(), ref_oc = nn::Ctx::measure(), ref_mc = nn::Ctx::measure();
  auto scoped = [](nn::Ctx& c, auto&& fn) { auto s = c.scope(); fn(); };

  if (text > 0) {
    const std::size_t ref_attn_ws = round_up(attn::workspace_bytes(precision.dense, text, heads), std::size_t(256));
    scoped(ref_ac, [&] {
      make_linear(sized_weight(w.condition, hidden, text_dim), linear::Format::bf16, lin_path, w.condition_branch)
          .forward(ref_ac, {nullptr, text, text_dim}, h_text);
    });
    for (const RefinerBlock& rb : w.refiner) {
      const linear::Weight fc1 = sized_weight(rb.fc1, 2 * ffn, hidden), fc2 = sized_weight(rb.fc2, hidden, ffn);
      scoped(ref_ac, [&] {
        auto qkv = ref_ac.alloc<__nv_bfloat16>(text, 3 * k_inner);
        make_linear(sized_weight(rb.qkv, 3 * k_inner, hidden), linear::Format::bf16, lin_path, rb.branch[0])
            .forward(ref_ac, ada, h_text, qkv);
        ref_ac.alloc_ws(ref_attn_ws);
      });
      scoped(ref_oc, [&] {
        make_linear(sized_weight(rb.out, hidden, k_inner), linear::Format::bf16, lin_path, rb.branch[1])
            .forward(ref_oc, attn_text, h_text);
      });
      scoped(ref_mc, [&] { make_mlp(fc1, fc2, linear::Format::bf16, lin_path, rb.branch[2], rb.branch[3], 0).forward(ref_mc, ada, h_text, h_text); });
      if (model.refiner_pinned != nullptr) {
        scoped(ref_mc, [&] {
          const int n = std::min(mlp_rows, text);
          auto fc1_buf = ref_mc.alloc<__nv_bfloat16>(n, 2 * ffn);
          make_linear(fc1, linear::Format::bf16, lin_path, rb.branch[2]).forward_slice(ref_mc, ada, h_text, 0, n, fc1_buf);
          const nn::Linear fc2_lin = make_linear(fc2, linear::Format::bf16, lin_path, rb.branch[3]);
          fc2_lin.forward_coded(ref_mc, fc2_lin.quantize(ref_mc, fc1_buf, linear::Input::swiglu), {nullptr, n, hidden});
        });
      }
    }
  }

  const nn::Tap dit_tap = model.hessian_capture ? nn::Tap{dummy_tap, nullptr, 0} : nn::Tap{};
  nn::Ctx ac = nn::Ctx::measure(dit_tap), oc = nn::Ctx::measure(dit_tap), mc = nn::Ctx::measure(dit_tap);
  for (int i = 0; rows > 0 && i < block_count; ++i) {
    const Block& blk = w.blocks[i];
    scoped(ac, [&] {
      const nn::Linear qkv_lin = make_linear(sized_weight(blk.qkv, 3 * k_inner, hidden), format, lin_path, blk.branch[0]);
      if (out.qkv_chunk > 0) {
        ac.alloc_ws(out.attn_ws);
        const int len = std::min(out.qkv_chunk, rows);
        qkv_lin.forward_slice(ac, ada, h_full, 0, len, ac.alloc<__nv_bfloat16>(len, 3 * k_inner));
      } else {
        qkv_lin.forward(ac, ada, h_full, ac.alloc<__nv_bfloat16>(rows, 3 * k_inner));
        ac.alloc_ws(out.attn_ws);
      }
    });
    scoped(oc, [&] {
      const nn::Linear out_lin = make_linear(sized_weight(blk.out, hidden, k_inner), format, lin_path, blk.branch[1]);
      if (fuse_gate) out_lin.add_to(oc, attn_full, gate);
      else out_lin.forward(oc, attn_full, h_full);
    });
    const nn::Mlp mlp = make_mlp(sized_weight(blk.fc1, 2 * ffn, hidden), sized_weight(blk.fc2, hidden, ffn), format,
                                 lin_path, blk.branch[2], blk.branch[3], out.swiglu_chunk);
    auto measure_mlp = [&](const nn::MlpHooks& hooks) {
      scoped(mc, [&] {
        if (fuse_gate) mlp.add_to(mc, ada, gate, hooks);
        else mlp.forward(mc, ada, h_full, h_full, hooks);
      });
    };
    measure_mlp(nn::MlpHooks{.tap_fc1_slot = 2});
    if (model.ref_lora != nullptr && ref_rows > 0) {
      const bool has_fc1 = model.ref_lora->has_fc1(i);
      const bool has_fc2 = model.ref_lora->has_fc2(i);
      if (has_fc1 || has_fc2) {
        measure_mlp(nn::MlpHooks{.tap_fc1_slot = 2,
                                 .post_fc1_pre_act = has_fc1 ? dummy_post : nullptr,
                                 .post_fc2 = has_fc2 ? dummy_post : nullptr,
                                 .post_begin = 0,
                                 .post_end = rows});
      }
    }
  }

  out.attn_scratch = std::max(ref_ac.total_bytes(), ac.total_bytes());
  out.out_scratch = std::max(ref_oc.total_bytes(), oc.total_bytes());
  out.mlp_scratch = std::max(ref_mc.total_bytes(), mc.total_bytes());
  return out;
}

}

std::vector<lora::Linear> linears() {
  std::vector<lora::Linear> out;
  for (int block = 0; block < block_count; ++block)
    add_block_linears(out, "diffusion_model.blocks." + std::to_string(block) + ".");
  for (int block = 0; block < refiner_block_count; ++block)
    add_block_linears(out, "diffusion_model.token_refiner.blocks." + std::to_string(block) + ".");
  out.push_back({"diffusion_model.condition_proj", hidden, text_dim});
  return out;
}

std::vector<hessian::LayerSpec> default_dit_layers(int blocks) {
  static constexpr std::pair<const char*, int> k_kinds[4] = {
      {"attn.qkv_proj", hidden},
      {"attn.out_proj", k_inner},
      {"mlp.fc1", hidden},
      {"mlp.fc2", ffn},
  };
  std::vector<hessian::LayerSpec> out;
  out.reserve(std::size_t(blocks) * 4);
  for (int b = 0; b < blocks; ++b)
    for (const auto& [suf, dim] : k_kinds)
      out.push_back(hessian::LayerSpec{.name = "blocks." + std::to_string(b) + "." + suf, .block = b, .dim = dim});
  return out;
}

Modulation assign_modulation(const Request& request, float sigma) {
  const float sigma_v = std::max(sigma, 1e-6f);
  const float t_v = 1.f - sigma_v;
  const float t_a = 1.f - shift_sigma(sigma_v, request.shift_video, request.shift_audio);
  const std::vector<float> video_frames_t =
      frame_timesteps(request.mask_video, request.video_t, latent_channels, t_v, sigma_v, std::max(t_v, k_visual_pin));
  const std::vector<float> audio_frames_t =
      frame_timesteps(request.mask_audio, request.audio_t, std::size_t(audio_in) * audio_streams, t_a, 1.f - t_a,
                      std::max(t_a, k_audio_pin));
  const float video = active_stream_timestep(video_frames_t, t_v);
  const float audio = active_stream_timestep(audio_frames_t, t_a);

  const auto timestep_of = [&](layout::Kind kind) {
    switch (kind) {
      case layout::Kind::text: return t_v;
      case layout::Kind::video: return video;
      case layout::Kind::audio: return audio;
      case layout::Kind::cond:
      case layout::Kind::ref_img: return std::max(t_v, request.visual_aug);
      case layout::Kind::cond_audio:
      case layout::Kind::ref_audio: return std::max(t_a, request.audio_aug);
    }
    throw std::runtime_error("modulation: unknown segment kind");
  };

  const layout::Layout& layout = request.layout;
  Modulation mod;
  mod.timesteps = {t_v, t_a};
  for (const layout::Segment& segment : layout.segments) mod.timesteps.push_back(timestep_of(segment.kind));
  mod.timesteps.insert(mod.timesteps.end(), video_frames_t.begin(), video_frames_t.end());
  mod.timesteps.insert(mod.timesteps.end(), audio_frames_t.begin(), audio_frames_t.end());
  std::sort(mod.timesteps.begin(), mod.timesteps.end());
  mod.timesteps.erase(std::unique(mod.timesteps.begin(), mod.timesteps.end()), mod.timesteps.end());
  const auto row_of = [&](float timestep) {
    return int(std::lower_bound(mod.timesteps.begin(), mod.timesteps.end(), timestep) - mod.timesteps.begin());
  };
  mod.video_t = row_of(video);
  mod.audio_t = row_of(audio);

  auto emit_frame_runs = [&](int first, int total_rows, std::span<const float> per_frame, int tag) {
    const int frames = int(per_frame.size()), rows_per_frame = total_rows / frames;
    for (int f = 0, run = 0; f < frames; ++f) {
      if (f + 1 == frames || per_frame[f + 1] != per_frame[run]) {
        mod.ranges.push_back({first + run * rows_per_frame, first + (f + 1) * rows_per_frame,
                              row_of(per_frame[run]) * modalities + tag});
        run = f + 1;
      }
    }
  };
  for (const layout::Segment& segment : layout.segments) {
    const int first = layout.engine_row[segment.begin], count = segment.end - segment.begin;
    if (segment.kind == layout::Kind::video && !video_frames_t.empty()) {
      emit_frame_runs(first, count, video_frames_t, tag_of(segment.kind));
      continue;
    }
    if (segment.kind == layout::Kind::audio && !audio_frames_t.empty()) {
      const bool uniform = std::all_of(audio_frames_t.begin(), audio_frames_t.end(),
                                       [&](float v) { return v == audio_frames_t.front(); });
      if (uniform) {
        mod.ranges.push_back({first, first + count, row_of(audio_frames_t.front()) * modalities + tag_of(segment.kind)});
        continue;
      }
      const int frames = int(audio_frames_t.size());
      const int streams = (frames > 0 && count % frames == 0) ? (count / frames) : 1;
      for (int s = 0; s < streams; ++s) emit_frame_runs(first + s * frames, frames, audio_frames_t, tag_of(segment.kind));
      continue;
    }
    const int base = row_of(timestep_of(segment.kind)) * modalities;
    if (segment.kind != layout::Kind::text) {
      mod.ranges.push_back({first, first + count, base + tag_of(segment.kind)});
      continue;
    }
    for (int row = 0, run = 0; row < count; ++row)
      if (row + 1 == count || layout.tags[row + 1] != layout.tags[run]) {
        mod.ranges.push_back({first + run, first + row + 1, base + layout.tags[run]});
        run = row + 1;
      }
  }
  std::sort(mod.ranges.begin(), mod.ranges.end(), [](const norm::Range& a, const norm::Range& b) { return a.begin < b.begin; });
  return mod;
}

Block rebase_block(const Block& src, std::uintptr_t old_base, std::uintptr_t new_base) {
  const std::intptr_t delta = std::intptr_t(new_base) - std::intptr_t(old_base);
  auto shift = [delta]<class T>(T* p) -> T* {
    return p ? reinterpret_cast<T*>(reinterpret_cast<std::uintptr_t>(p) + delta) : nullptr;
  };
  auto shift_w = [&](linear::Weight w) {
    w.codes = shift(w.codes); w.scale = shift(w.scale); w.bias = shift(w.bias); w.w_scale = shift(w.w_scale);
    w.block_scale = shift(w.block_scale); w.lora_up = shift(w.lora_up); w.lora_down = shift(w.lora_down);
    w.smooth_scale = shift(w.smooth_scale);
    return w;
  };
  Block dst = src;
  dst.qkv = shift_w(src.qkv); dst.out = shift_w(src.out); dst.fc1 = shift_w(src.fc1); dst.fc2 = shift_w(src.fc2);
  dst.norm1 = shift(src.norm1); dst.norm2 = shift(src.norm2); dst.q_norm = shift(src.q_norm); dst.k_norm = shift(src.k_norm);
  dst.adaln = shift(src.adaln); dst.adaln_bias = shift(src.adaln_bias);
  return dst;
}

void run_block(Model& model, const Block& block, const plan::Position& at, const Modulation& mod,
               const plan::Settings& attention, __nv_bfloat16* h, cudaStream_t stream) {
  Buffers& b = model.buffers;
  const gpu::Precision& precision = model.profile.precision;
  const attn::Rows rows = plan::begin_block(attention, at, model.plan, b.plan_state, h, stream);
  const int n = rows.active_rows;
  const int count = b.use_step_staging ? b.range_count : count_ranges(mod, n);
  const int num_timesteps = b.use_step_staging ? b.timesteps : int(mod.timesteps.size());
  const int ref_begin = at.layout->ref_video_begin, ref_end = std::min(at.layout->ref_video_end, n);
  const bool ref_active = model.ref_lora != nullptr && ref_end > ref_begin && model.ref_lora->has_block(at.block);
  const lora::RefBlock ref_blk =
      ref_active ? model.ref_lora->acquire(at.block, b.ref_branch_scratch, stream) : lora::RefBlock{};
  const norm::Range* ranges = b.use_step_staging ? b.step_ranges : (b.ranges + std::size_t(at.step) * b.range_count);
  const float* curve = b.use_step_staging ? b.step_curve : (b.curve + std::size_t(at.step) * b.timesteps * curve_dim);

  constexpr int stride = 6 * hidden;
  norm::project_adaln(curve, num_timesteps, block.adaln, block.adaln_bias, modalities * stride, b.adaln, stream);
  const float* table = b.adaln;
  const bool fused_quant = linear::is_quantized(precision.weights);

  const nn::Tensor<__nv_bfloat16> h_t{h, n, hidden}, attn_t{b.attn, n, k_inner}, y_t{b.y, n, hidden};
  const nn::AdaNorm norm1{.weight = block.norm1, .eps = eps, .shift = table, .scale = table + hidden,
                          .stride = stride, .ranges = ranges, .count = count};
  nn::AdaNorm norm2{.weight = block.norm2, .eps = eps, .shift = table + 3 * hidden, .scale = table + 4 * hidden,
                    .stride = stride, .ranges = ranges, .count = count};
  const nn::Gate attn_gate = nn::Gate::ranged(h_t, table + 2 * hidden, stride, ranges, count);
  const nn::Gate mlp_gate = nn::Gate::ranged(h_t, table + 5 * hidden, stride, ranges, count);

  struct LayoutTap {
    hessian::Capture* capture = nullptr;
    const layout::Layout* layout = nullptr;
    static void emit(void* ctx, int slot, const __nv_bfloat16* x, int rows, int row_begin, cudaStream_t s) {
      auto* self = static_cast<LayoutTap*>(ctx);
      self->capture->record(slot, x, rows, row_begin, *self->layout, s);
    }
    nn::Tap tap(int slot_base) noexcept { return (capture && layout) ? nn::Tap{&emit, this, slot_base} : nn::Tap{}; }
  };
  LayoutTap htap{model.hessian_capture, at.layout};
  const nn::Tap block_tap = htap.tap(at.block * 4);
  RefPostCtx ref_post{model.ref_lora.get(), &ref_blk, &norm1, h, b.ref_branch_scratch};

  const nn::Linear qkv_lin = make_linear(block.qkv, precision.weights, precision.linear, block.branch[0]);
  const nn::LinearHooks qkv_hooks{.tap_slot = 0, .post = ref_active ? &post_ref_qkv : nullptr,
                                  .post_ctx = &ref_post, .post_begin = ref_begin, .post_end = ref_end,
                                  .post_needs_input = false};
  {
    nn::Ctx ac = nn::Ctx::over(b.attn_scratch, b.attn_scratch_bytes, stream, block_tap, true);
    if (b.qkv_chunk > 0 && fused_quant)
      run_qkv_chunked_attn(model, block, at, attention, rows, norm1, h_t, qkv_lin, qkv_hooks, ac);
    else
      run_full_attn(model, block, at, attention, rows, norm1, h_t, qkv_lin, qkv_hooks, ac);
  }

  const bool fuse_gate = should_fuse_gate(model.profile);
  const char* gate_off = !fused_quant ? "bf16" : "small_l2";
  perf::state().attn_gate.hit(fuse_gate, gate_off, false);
  perf::state().mlp_gate.hit(fuse_gate, gate_off, false);

  const nn::Linear out_lin = make_linear(block.out, precision.weights, precision.linear, block.branch[1]);
  const nn::LinearHooks out_hooks{.tap_slot = 1, .post = ref_active ? &post_ref_out : nullptr,
                                  .post_ctx = &ref_post, .post_begin = ref_begin, .post_end = ref_end};
  {
    perf::Range nvtx_lin("linear");
    nn::Ctx oc = nn::Ctx::over(b.out_scratch, b.out_scratch_bytes, stream, block_tap, true);
    if (fuse_gate) out_lin.add_to(oc, attn_t, attn_gate, out_hooks);
    else out_lin.forward(oc, attn_t, y_t, out_hooks);
  }

  if (!fuse_gate) norm2.residual = linear::Residual{.y = b.y, .gate = table + 2 * hidden};
  ref_post.norm = &norm2;

  const nn::Mlp mlp = make_mlp(block.fc1, block.fc2, precision.weights, precision.linear, block.branch[2],
                               block.branch[3], b.swiglu_chunk);
  const nn::MlpHooks mlp_hooks{.tap_fc1_slot = 2,
                               .post_fc1_pre_act = (ref_active && bool(ref_blk.fc1)) ? &post_ref_fc1 : nullptr,
                               .post_fc2 = (ref_active && bool(ref_blk.fc2)) ? &post_ref_fc2 : nullptr,
                               .post_ctx = &ref_post, .post_begin = ref_begin, .post_end = ref_end};
  {
    perf::Range nvtx_lin("linear");
    nn::Ctx mc = nn::Ctx::over(b.mlp_scratch, b.mlp_scratch_bytes, stream, block_tap, true);
    if (fuse_gate) {
      mlp.add_to(mc, norm2, mlp_gate, mlp_hooks);
    } else {
      mlp.forward(mc, norm2, h_t, y_t, mlp_hooks);
      nn::add_gated(mc, mlp_gate, y_t);
    }
  }
  if (ref_active) model.ref_lora->release(at.block, stream);
}

void run_block(Model& model, const plan::Position& at, const Modulation& mod, const plan::Settings& attention,
               __nv_bfloat16* h, cudaStream_t stream) {
  run_block(model, model.weights.blocks[at.block], at, mod, attention, h, stream);
}

void run_refiner(Model& model, const __nv_bfloat16* states, int rows, __nv_bfloat16* text, cudaStream_t stream) {
  using bf16 = __nv_bfloat16;
  const Weights& w = model.weights;
  const Buffers& b = model.buffers;
  constexpr linear::Format format = linear::Format::bf16;
  const linear::Path path = model.profile.precision.linear;

  const nn::Tensor<bf16> x{b.h, rows, hidden}, attn_t{b.attn, rows, k_inner}, y_t{b.y, rows, hidden};
  const nn::Gate g_one = nn::Gate::ranged(x, b.ones, 0, b.text_range, 1);
  nn::Ctx ac = nn::Ctx::over(b.attn_scratch, b.attn_scratch_bytes, stream);
  nn::Ctx oc = nn::Ctx::over(b.out_scratch, b.out_scratch_bytes, stream);
  nn::Ctx mc = nn::Ctx::over(b.mlp_scratch, b.mlp_scratch_bytes, stream);
  {
    auto s = ac.scope();
    make_linear(w.condition, format, path, w.condition_branch).forward(ac, {states, rows, text_dim}, x);
  }

  const attn::Plan plan{.keys = attn::Keys::all, .order = b.text_order, .inverse = b.text_order,
                        .rows = {rows, attn::Reuse::none}};
  const std::size_t attn_ws_bytes =
      round_up(attn::workspace_bytes(model.profile.precision.dense, rows, heads), std::size_t(256));

  const bool offloaded = model.refiner_pinned != nullptr;
  const std::size_t n1_bytes = round_up(std::size_t(hidden) * sizeof(bf16), std::size_t(256));
  const std::size_t qk_bytes = round_up(std::size_t(head_dim) * sizeof(bf16), std::size_t(256));
  const std::size_t norm_bytes = 2 * n1_bytes + 2 * qk_bytes;
  bf16 *d_norm1 = nullptr, *d_norm2 = nullptr, *d_q_norm = nullptr, *d_k_norm = nullptr;
  std::byte* d_lin = nullptr;
  std::size_t avail_lin = 0;

  if (offloaded) {
    std::size_t max_lin_bytes = 0;
    for (const RefinerBlock& block : w.refiner)
      for (const linear::Weight* lw : {&block.qkv, &block.out, &block.fc1, &block.fc2})
        max_lin_bytes = std::max(max_lin_bytes, linear::weight_bytes(format, lw->rows, lw->cols));
    const std::size_t ring_bytes = model.stream_pieces.slot_bytes * 2;
    if (b.stream_ring == nullptr || ring_bytes < norm_bytes + max_lin_bytes)
      throw std::logic_error("run_refiner: arena stream_ring not prepared for offloaded refiner");
    auto* stage = static_cast<std::byte*>(b.stream_ring);
    d_norm1 = reinterpret_cast<bf16*>(stage);
    d_norm2 = reinterpret_cast<bf16*>(stage + n1_bytes);
    d_q_norm = reinterpret_cast<bf16*>(stage + 2 * n1_bytes);
    d_k_norm = reinterpret_cast<bf16*>(stage + 2 * n1_bytes + qk_bytes);
    d_lin = stage + norm_bytes;
    avail_lin = ring_bytes - norm_bytes;
  }

  auto stage_vec = [&](bf16* dst, const bf16* src, int count) -> const bf16* {
    if (!offloaded) return src;
    CUDA_CHECK(cudaMemcpyAsync(dst, src, std::size_t(count) * sizeof(bf16), cudaMemcpyHostToDevice, stream));
    return dst;
  };
  auto stage_w = [&](const linear::Weight& hw, std::byte* dst) {
    if (!offloaded) return hw;
    CUDA_CHECK(cudaMemcpyAsync(dst, hw.codes, linear::weight_bytes(format, hw.rows, hw.cols), cudaMemcpyHostToDevice, stream));
    linear::Weight dw = hw;
    dw.codes = dst;
    return dw;
  };

  for (const RefinerBlock& block : w.refiner) {
    const nn::AdaNorm n1 = refiner_norm(stage_vec(d_norm1, block.norm1, hidden), b);
    const nn::AdaNorm n2 = refiner_norm(stage_vec(d_norm2, block.norm2, hidden), b);
    const bf16* q_norm = stage_vec(d_q_norm, block.q_norm, head_dim);
    const bf16* k_norm = stage_vec(d_k_norm, block.k_norm, head_dim);

    {
      auto s = ac.scope();
      auto qkv = ac.alloc<bf16>(rows, 3 * k_inner);
      make_linear(stage_w(block.qkv, d_lin), format, path, block.branch[0]).forward(ac, n1, x, qkv);
      auto ws = ac.alloc_ws(attn_ws_bytes);
      const attn::Args args{.qkv = qkv.data, .q_norm = q_norm, .k_norm = k_norm, .rope = b.text_rope, .eps = eps,
                            .rows = rows, .heads = heads, .device = gpu::device(model.profile.facts),
                            .path = model.profile.precision.dense, .workspace = ws.data, .workspace_bytes = ws.bytes,
                            .out = b.attn};
      attn::attend(args, plan, stream);
    }
    {
      auto s = oc.scope();
      make_linear(stage_w(block.out, d_lin), format, path, block.branch[1]).forward(oc, attn_t, y_t);
      nn::add_gated(oc, g_one, y_t);
    }

    const std::size_t fc1_b = round_up(linear::weight_bytes(format, block.fc1.rows, block.fc1.cols), std::size_t(256));
    const std::size_t fc2_b = round_up(linear::weight_bytes(format, block.fc2.rows, block.fc2.cols), std::size_t(256));
    if (!offloaded || avail_lin >= fc1_b + fc2_b) {
      auto s = mc.scope();
      make_mlp(stage_w(block.fc1, d_lin), stage_w(block.fc2, d_lin + fc1_b), format, path, block.branch[2],
               block.branch[3], 0)
          .forward(mc, n2, x, y_t);
    } else {
      for (int begin = 0; begin < rows; begin += mlp_rows) {
        auto s = mc.scope();
        const int n = std::min(mlp_rows, rows - begin);
        auto fc1_buf = mc.alloc<bf16>(n, 2 * ffn);
        make_linear(stage_w(block.fc1, d_lin), format, path, block.branch[2]).forward_slice(mc, n2, x, begin, n, fc1_buf);
        const nn::Linear fc2_lin = make_linear(stage_w(block.fc2, d_lin), format, path, block.branch[3]);
        fc2_lin.forward_coded(mc, fc2_lin.quantize(mc, fc1_buf, linear::Input::swiglu), y_t.slice(begin, n));
      }
    }
    nn::add_gated(mc, g_one, y_t);
  }
  refiner_norm(w.refiner_norm, b).forward(ac, x, {text, rows, hidden});
}

void evaluate(Model& model, const Request& request, int step, const plan::Settings& attention, const float* x_in,
              float* denoised, cudaStream_t stream) {
  evaluate_with_capture(model, request, step, attention, x_in, denoised, nullptr, stream);
}

void evaluate_with_capture(Model& model, const Request& request, int step, const plan::Settings& attention,
                           const float* x_in, float* denoised, const DwdCapture* capture, cudaStream_t stream) {
  const Weights& w = model.weights;
  const Buffers& b = model.buffers;
  if (request.audio_t > 0 || !request.cond_audio.empty()) require_audio_stream(w.has_audio);
  const float sigma = request.sigmas[step];
  const Modulation mod = assign_modulation(request, sigma);
  embed_layout_inputs(w, b, request, sigma, x_in, stream);
  run_dit_blocks(model, request, step, mod, attention, stream);
  capture_head_outputs(w, b, request, step, sigma, mod, x_in, denoised, capture, stream);
}

}
