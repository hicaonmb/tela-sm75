#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <utility>

namespace h3::attn {

inline constexpr int tile = 64;

enum class Path : std::uint8_t {
  mma_int8_f16,
  mma_fp8,
  mma_int8,
};
inline constexpr std::pair<std::string_view, Path> path_names[] = {
    {"mma_int8_f16", Path::mma_int8_f16}, {"mma_fp8", Path::mma_fp8}, {"mma_int8", Path::mma_int8}};

enum class Keys : std::uint8_t {
  all,
  routed,
  listed,
};

enum class Reuse : std::uint8_t {
  none,
  store,
  load,
};

struct Rows {
  int active_rows = 0;
  Reuse reuse = Reuse::none;
};

struct Plan {
  Keys keys = Keys::all;
  const std::int32_t* order = nullptr;
  const std::int32_t* inverse = nullptr;
  int sparse_rows = 0;
  float topk = 0, tau = 0;
  const std::int32_t* query_permutation = nullptr;
  const std::int32_t* key_permutation = nullptr;
  std::int32_t* tile_offsets = nullptr;
  std::int32_t* tile_keys = nullptr;
  Rows rows;
};

struct Device {
  int sms = 0;
  std::size_t smem_per_sm = 0;
  std::size_t l2 = 0;
};

struct Args {
  const __nv_bfloat16* qkv = nullptr;
  const __nv_bfloat16* q_norm = nullptr;
  const __nv_bfloat16* k_norm = nullptr;
  const __nv_bfloat16* rope = nullptr;
  float eps = 0;
  int rows = 0, heads = 0;
  Device device;
  Path path;
  void* workspace = nullptr;
  std::size_t workspace_bytes = 0;
  __nv_bfloat16* out = nullptr;
};

std::size_t workspace_bytes(Path path, int rows, int heads);

// True when the sm_75 SageAttention2-sm75 M2 path can serve (rows, heads) within its peak
// workspace budget. Dispatch and long-sequence DiT routing both gate on this, so the two
// decisions can never drift apart.
bool sage_fits(int rows, int heads);

void attend(const Args& args, const Plan& plan, cudaStream_t stream);

}
