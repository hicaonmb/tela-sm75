#include "plan/cache.h"
#include "plan/plan.h"

#include "core/check.h"
#include "core/math.h"
#include "kernels/attn/reuse.h"
#include "kernels/attn/spark/reblock.h"

#include <cstdint>
#include <stdexcept>

namespace h3::plan {
namespace {





bool is_sparse(const layout::Segment& s) { return s.kind == layout::Kind::video || (s.kind == layout::Kind::ref_img && s.t > 1); }

int sparse_rows(const layout::Layout& layout) {
  int n = 0;
  for (const layout::Segment& s : layout.segments)
    if (is_sparse(s)) n += s.end - s.begin;
  return n;
}

std::vector<std::int32_t> samples(const layout::Layout& layout, bool active_only) {
  if (active_only) {
    const int tail = reusable_begin(layout);
    if (tail < layout.rows) {
      const SparkOrder order = spark_order(layout);
      const int leaves = order.sparse_rows / attn::tile;
      std::vector<std::int32_t> active;
      active.reserve(std::size_t(order.sparse_rows));
      for (int idx = 0; idx < order.sparse_rows; ++idx)
        if (layout.engine_row[order.rows[idx]] < tail) active.push_back(idx);
      if (leaves > 0 && int(active.size()) >= leaves) {
        std::vector<std::int32_t> out(static_cast<std::size_t>(leaves));
        for (int i = 0; i < leaves; ++i)
          out[std::size_t(i)] = active[std::size_t((std::int64_t(i) * int(active.size()) + active.size() / 2) / leaves)];
        return out;
      }
    }
  }
  return attn::reblock_samples({1, 1, sparse_rows(layout)});
}

}

SparkOrder spark_order(const layout::Layout& layout) {
  SparkOrder order;
  for (const layout::Segment& s : layout.segments)
    if (is_sparse(s))
      for (int r = s.begin; r < s.end; ++r) order.rows.push_back(r);
  order.sparse_rows = int(order.rows.size());
  for (const layout::Segment& s : layout.segments)
    if (!is_sparse(s))
      for (int r = s.begin; r < s.end; ++r) order.rows.push_back(r);
  return order;
}

int spark_sparse_rows(const layout::Layout& layout) { return sparse_rows(layout); }

std::size_t spark_state_bytes(const layout::Layout& layout, int heads) {
  return round_up(std::size_t(heads) * layout.rows * 4, 256) + round_up(samples(layout, false).size() * 4, 256) +
         round_up(std::size_t(layout.rows) * 4, 256);
}

std::size_t spark_scratch_bytes(const layout::Layout& layout, int heads) {
  const int sparse = sparse_rows(layout);
  return 2 * round_up(std::size_t(heads) * sparse * 4, 256);
}

void begin_spark(const layout::Layout& layout, int heads, void* state, cudaStream_t stream, bool active_samples_only) {
  const SparkOrder order = spark_order(layout);
  std::vector<std::int32_t> table(std::size_t(heads) * layout.rows);
  for (int h = 0; h < heads; ++h)
    for (int r = 0; r < layout.rows; ++r) table[std::size_t(h) * layout.rows + r] = layout.engine_row[order.rows[r]];
  const std::vector<std::int32_t> q_samples = samples(layout, active_samples_only);
  std::vector<std::int32_t> sample_slot(std::size_t(layout.rows), -1);
  for (int i = 0; i < int(q_samples.size()); ++i) {
    const int e = layout.engine_row[order.rows[q_samples[i]]];
    if (e >= 0 && e < layout.rows) sample_slot[e] = i;
  }
  auto* at = static_cast<char*>(state);
  const std::size_t t_bytes = round_up(table.size() * 4, 256);
  const std::size_t s_bytes = round_up(q_samples.size() * 4, 256);
  CUDA_CHECK(cudaMemcpyAsync(at, table.data(), table.size() * 4, cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(at + t_bytes, q_samples.data(), q_samples.size() * 4, cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(at + t_bytes + s_bytes, sample_slot.data(), sample_slot.size() * 4, cudaMemcpyHostToDevice, stream));
}

SparkTables spark_tables(const layout::Layout& layout, int heads, const void* spark_state) {
  const auto* base = static_cast<const char*>(spark_state);
  const std::size_t t_bytes = round_up(std::size_t(heads) * layout.rows * 4, 256);
  const int sparse = sparse_rows(layout);
  const std::size_t s_bytes = round_up(std::size_t(sparse / attn::tile) * 4, 256);
  return {reinterpret_cast<const std::int32_t*>(base),
          reinterpret_cast<const std::int32_t*>(base + t_bytes),
          reinterpret_cast<const std::int32_t*>(base + t_bytes + s_bytes),
          sparse,
          sparse / attn::tile};
}

attn::Plan make_spark(const Settings& settings, const Position& at, const attn::Rows& rows, const attn::Args& args,
                      ReblockCache* reblock_cache, void* state, void* scratch, cudaStream_t stream) {
  const layout::Layout& layout = *at.layout;
  if (args.rows != layout.rows) throw std::runtime_error("spark plan: attention has " + std::to_string(args.rows) + " rows, the layout " + std::to_string(layout.rows));
  const int sparse = sparse_rows(layout), heads = args.heads;
  const std::size_t perm_stride = round_up(std::size_t(heads) * sparse * 4, 256);
  const std::size_t planner_bytes = attn::reblock_bytes(sparse, heads);
  if (!args.workspace || args.workspace_bytes < planner_bytes)
    throw std::runtime_error("spark plan: attention workspace smaller than reblock_bytes()");
  const std::size_t qkv_bytes = std::size_t(layout.rows) * 3 * heads * attn::head_dim * sizeof(__nv_bfloat16);
  if (overlaps(args.workspace, planner_bytes, args.qkv, qkv_bytes))
    throw std::runtime_error("spark plan: reblock workspace overlaps qkv");
  if (overlaps(args.workspace, planner_bytes, scratch, 2 * perm_stride))
    throw std::runtime_error("spark plan: reblock workspace overlaps permutations");
  const auto* order = static_cast<const std::int32_t*>(state);
  const auto* q_samples = reinterpret_cast<const std::int32_t*>(static_cast<const char*>(state) + round_up(std::size_t(heads) * layout.rows * 4, 256));
  auto* query_permutation = static_cast<std::int32_t*>(scratch);
  auto* key_permutation = reinterpret_cast<std::int32_t*>(static_cast<char*>(scratch) + perm_stride);
  const attn::Domain domain{.rows = order, .samples = q_samples, .video_tokens = sparse, .heads = heads};
  attn::Source src = attn::source(args, rows.active_rows);
  if (rows.reuse == attn::Reuse::load) src.reuse_tail = true;

  if (reblock_cache) reblock_cache->wait_d2h(stream);
  const int warmup = warmup_steps(settings, at.steps);
  const int spark_idx = at.step - warmup;
  const bool want_reuse = reblock_cache && at.steps >= warmup + 2 && spark_idx > 0 &&
                          reblock_cache->can_reuse(at.block, at.step, sparse, heads);
  if (want_reuse) {
    reblock_cache->load_async(at.block, at.step, key_permutation, stream);
  } else {
    attn::reblock(src, domain, nullptr, args.workspace, key_permutation, key_permutation, stream);
    if (reblock_cache && at.steps >= warmup + 2 && spark_idx >= 0 && at.step + 1 < at.steps)
      reblock_cache->store_async(at.block, at.step, key_permutation, stream);
  }
  if (rows.reuse == attn::Reuse::load)
    attn::compact_query_permutation(key_permutation, order, layout.rows, sparse, heads, rows.active_rows,
                                    query_permutation, stream);
  else
    query_permutation = key_permutation;
  attn::Plan plan;
  plan.keys = attn::Keys::routed;
  plan.order = order;
  plan.sparse_rows = sparse;
  plan.topk = settings.topk;
  plan.tau = settings.tau;
  plan.query_permutation = query_permutation;
  plan.key_permutation = key_permutation;
  return plan;
}

}
