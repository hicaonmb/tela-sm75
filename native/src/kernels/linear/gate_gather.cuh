#pragma once

// Gate-table gather visitor for the fused int8 gate epilogue: loads the ranges-selected
// modulation table row for each output fragment. Shared by the sm80+ GemmGate epilogue
// (int8.cu) and the vendored sm75 CUTLASS gate kernel (turing_cutlass_int8.cu); the two
// must stay bit-identical, so there is exactly one definition.

#include "kernels/norm/norm.h"

// Self-contained include chain (same order the vendored sm75 CUTLASS file uses): visitors.hpp
// is not standalone in this CUTLASS version and needs the gemm headers parsed first.
#include <cutlass/cutlass.h>
#include <cutlass/gemm/device/gemm_universal_adapter.h>
#include <cutlass/gemm/kernel/default_gemm_universal_with_visitor.h>
#include <cutlass/epilogue/threadblock/fusion/visitors.hpp>

namespace h3::linear {

template <class ThreadMap>
struct VisitorGateGather {
  struct Arguments {
    const float* table = nullptr;
    int stride = 0;
    const norm::Range* ranges = nullptr;
    int count = 0, begin = 0;
    // Optional row->mod LUT (m ints, local rows): O(1) lookup replaces the O(count) per-element
    // range scan. Null falls back to the scan.
    const int* row_mod_lut = nullptr;
  };
  using Params = Arguments;
  struct SharedStorage {};

  static constexpr int Stages = ThreadMap::Stages;
  static constexpr int vec_bits = ThreadMap::kElementsPerAccess * cutlass::sizeof_bits<float>::value;
  using VecType = cutlass::uint_bit_t<cute::min(128, vec_bits)>;
  static constexpr int VecLength = sizeof(VecType) / sizeof(float);

  template <class ProblemShape>
  static constexpr Params to_underlying_arguments(ProblemShape const&, Arguments const& args, void*) {
    return args;
  }
  template <class ProblemShape>
  static size_t get_workspace_size(ProblemShape const&, Arguments const&) {
    return 0;
  }

  CUTLASS_HOST_DEVICE VisitorGateGather() {}
  CUTLASS_HOST_DEVICE VisitorGateGather(Params const& params, SharedStorage const&) : params_ptr(&params) {}

  Params const* params_ptr = nullptr;

  template <class RTensor, class CTensor, class ProblemShape>
  struct Callbacks : cutlass::epilogue::threadblock::EmptyCallbacks {
    CUTLASS_DEVICE Callbacks(RTensor&& r_gate, CTensor&& c_gate, ProblemShape problem_shape, Params const* params_ptr)
        : r_gate(cute::forward<RTensor>(r_gate)), c_gate(cute::forward<CTensor>(c_gate)),
          problem_shape(problem_shape), params_ptr(params_ptr) {}

    RTensor r_gate;
    CTensor c_gate;
    ProblemShape problem_shape;
    Params const* params_ptr;

    CUTLASS_DEVICE void begin_step(int step_idx) {
      using namespace cute;
      clear(r_gate(_, _, _, step_idx % Stages));
      auto coord_v = filter(c_gate(_, _, _, step_idx));
      auto dst_v = filter(r_gate(_, _, _, step_idx % Stages));
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < size(dst_v); ++i) {
        const auto c = coord_v(i);
        const bool guard = elem_less(c, problem_shape);
        int mod = 0;
        if (guard) {
          if (params_ptr->row_mod_lut != nullptr) {
            mod = params_ptr->row_mod_lut[int(get<0>(c))];
          } else {
            const int row = params_ptr->begin + int(get<0>(c));
            for (int r = 0; r < params_ptr->count; ++r)
              if (row >= params_ptr->ranges[r].begin && row < params_ptr->ranges[r].end) mod = params_ptr->ranges[r].mod;
          }
        }
        const void* src = params_ptr->table + std::size_t(mod) * params_ptr->stride + int(get<1>(c));
        cutlass::arch::global_load<VecType, sizeof(VecType)>(dst_v(i), src, guard);
      }
    }

    template <class ElementAccumulator, int FragmentSize>
    CUTLASS_DEVICE auto visit(int iter_idx, int, int, int frg_idx, cutlass::Array<ElementAccumulator, FragmentSize> const&) {
      using namespace cute;
      auto r_frg = recast<cutlass::Array<float, FragmentSize>>(coalesce(r_gate(_, _, _, iter_idx % Stages)));
      return r_frg(frg_idx);
    }
  };

  template <class ProblemShape>
  CUTLASS_DEVICE auto get_callbacks(cutlass::gemm::GemmCoord threadblock_tile_offset, int thread_idx, ProblemShape problem_shape) {
    using namespace cute;
    auto m_dummy = make_tensor(make_gmem_ptr(static_cast<float const*>(nullptr)), problem_shape,
                               make_stride(int64_t(get<1>(problem_shape)), _1{}, int64_t(0)));
    auto t_g_dummy = recast<VecType>(group_modes<3, 6>(ThreadMap::partition(m_dummy, thread_idx, threadblock_tile_offset)));
    auto r_gate = make_tensor<VecType>(make_layout(flatten(make_shape(take<0, 3>(t_g_dummy.shape()), Int<Stages>{}))));
    auto c_id = make_identity_tensor(problem_shape);
    auto c_gate = outer_partition(group_modes<3, 6>(ThreadMap::partition(c_id, thread_idx, threadblock_tile_offset)),
                                  Shape<Int<VecLength>>{}, (_0{}));
    return Callbacks<decltype(r_gate), decltype(c_gate), ProblemShape>(cute::move(r_gate), cute::move(c_gate), problem_shape, params_ptr);
  }
};

}  // namespace h3::linear
