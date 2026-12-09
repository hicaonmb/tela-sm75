// SPDX-License-Identifier: Apache-2.0
// Ported from comfy-kitchen (backends/cuda/ops/turing_int8.cu), Apache-2.0:
// Native SM75 signed-INT8 GEMM (CUTLASS 3.x, arch::Sm75, m8n8k16 s8) with fused
// per-row/per-col dequant + bias epilogue, plus the fused ranged-gate epilogue
// (dequant + bias + modulation-table gate, in-place on h). tela's sm_75 int8 linear
// dispatch uses both; the swiglu path runs two of the plain halves from int8.cu.
// Adaptation: COMFY_HAVE_CUTLASS guard removed (tela always links CUTLASS).

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <climits>
#include <cstdint>

#include "cutlass/cutlass.h"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/default_gemm_universal_with_visitor.h"
#include "cutlass/epilogue/threadblock/fusion/visitors.hpp"

#include "kernels/linear/gate_gather.cuh"

namespace {
using namespace cute;

template <typename ThreadMap, bool Scalar>
struct TuringWeightScaleBroadcast;

template <typename ThreadMap>
struct TuringWeightScaleBroadcast<ThreadMap, false> {
    using Type = cutlass::epilogue::threadblock::VisitorRowBroadcast<
        ThreadMap, float, cute::Stride<_0, _1, int32_t>>;

    static typename Type::Arguments arguments(const float* scale, int n) {
        return {scale, 0.f, {_0{}, _1{}, n}};
    }
};

template <typename ThreadMap>
struct TuringWeightScaleBroadcast<ThreadMap, true> {
    using Type = cutlass::epilogue::threadblock::VisitorScalarBroadcast<float>;

    static typename Type::Arguments arguments(const float* scale, int) {
        typename Type::Arguments result{};
        result.scalar_ptrs[0] = scale;
        return result;
    }
};

template <typename Output, bool ScalarWeightScale, int SwizzleN, int TBM, int TBN, int WM, int WN>
struct TuringInt8Gemm {
    using ElementA = int8_t;
    using ElementB = int8_t;
    using ElementC = Output;
    using ElementAcc = int32_t;
    using ElementCompute = float;
    using LayoutA = cutlass::layout::RowMajor;
    using LayoutB = cutlass::layout::ColumnMajor;
    using LayoutC = cutlass::layout::RowMajor;
    static constexpr int AlignA = 16;
    static constexpr int AlignB = 16;
    static constexpr int AlignC = 128 / cutlass::sizeof_bits<ElementC>::value;
    using TB = cutlass::gemm::GemmShape<TBM, TBN, 64>;
    using Warp = cutlass::gemm::GemmShape<WM, WN, 64>;
    using Inst = cutlass::gemm::GemmShape<8, 8, 16>;
    static constexpr int EVTStages = 1;

    using ThreadMap = cutlass::epilogue::threadblock::OutputTileThreadLayout<
        TB, Warp, ElementC, AlignC, EVTStages>;
    using Accum = cutlass::epilogue::threadblock::VisitorAccFetch;
    using XScale = cutlass::epilogue::threadblock::VisitorColBroadcast<
        ThreadMap, ElementCompute, cute::Stride<_1, _0, int32_t>>;
    using WScale = typename TuringWeightScaleBroadcast<
        ThreadMap, ScalarWeightScale>::Type;
    using Bias = cutlass::epilogue::threadblock::VisitorRowBroadcast<
        ThreadMap, Output, cute::Stride<_0, _1, int32_t>>;
    using Mul0 = cutlass::epilogue::threadblock::VisitorCompute<
        cutlass::multiplies, ElementCompute, ElementCompute,
        cutlass::FloatRoundStyle::round_to_nearest>;
    using EVT0 = cutlass::epilogue::threadblock::Sm80EVT<Mul0, Accum, XScale>;
    using Mul1 = cutlass::epilogue::threadblock::VisitorCompute<
        cutlass::multiplies, ElementCompute, ElementCompute,
        cutlass::FloatRoundStyle::round_to_nearest>;
    using EVT1 = cutlass::epilogue::threadblock::Sm80EVT<Mul1, EVT0, WScale>;
    using Add2 = cutlass::epilogue::threadblock::VisitorCompute<
        cutlass::plus, Output, ElementCompute,
        cutlass::FloatRoundStyle::round_to_nearest>;
    using EVT2 = cutlass::epilogue::threadblock::Sm80EVT<Add2, EVT1, Bias>;
    using StoreD = cutlass::epilogue::threadblock::VisitorAuxStore<
        ThreadMap, Output, cutlass::FloatRoundStyle::round_to_nearest,
        cute::Stride<int64_t, _1, int64_t>>;
    using EVTD = cutlass::epilogue::threadblock::Sm80EVT<StoreD, EVT2>;

    using GemmKernel = typename cutlass::gemm::kernel::DefaultGemmWithVisitor<
        ElementA, LayoutA, cutlass::ComplexTransform::kNone, AlignA,
        ElementB, LayoutB, cutlass::ComplexTransform::kNone, AlignB,
        ElementC, LayoutC, AlignC, ElementAcc, ElementCompute,
        cutlass::arch::OpClassTensorOp, cutlass::arch::Sm75,
        TB, Warp, Inst, EVTD,
        cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<SwizzleN>,
        2, cutlass::arch::OpMultiplyAddSaturate, EVTStages>::GemmKernel;
    using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;

    static bool run(
        const int8_t* activation,
        const int8_t* weight,
        const float* activation_scale,
        const float* weight_scale,
        const Output* bias,
        Output* output,
        int m,
        int n,
        int k,
        cudaStream_t stream) {
        cutlass::gemm::GemmCoord problem(m, n, k);
        const auto weight_scale_args = TuringWeightScaleBroadcast<
            ThreadMap, ScalarWeightScale>::arguments(weight_scale, n);
        typename EVTD::Arguments callbacks{
            {{{{}, {const_cast<float*>(activation_scale), 0.f,
                    {_1{}, _0{}, m}}, {}},
              weight_scale_args, {}},
             {const_cast<Output*>(bias), Output(0), {_0{}, _1{}, n}}, {}},
            {output, {n, _1{}, m * n}}};
        typename Gemm::Arguments arguments(
            cutlass::gemm::GemmUniversalMode::kGemm,
            problem,
            1,
            callbacks,
            const_cast<int8_t*>(activation),
            const_cast<int8_t*>(weight),
            nullptr,
            nullptr,
            static_cast<int64_t>(m) * k,
            static_cast<int64_t>(n) * k,
            0,
            0,
            k,
            k,
            0,
            0);
        Gemm gemm;
        if (gemm.can_implement(arguments) != cutlass::Status::kSuccess) return false;
        if (Gemm::get_workspace_size(arguments) != 0) return false;
        if (gemm.initialize(arguments, nullptr, stream) != cutlass::Status::kSuccess) return false;
        return gemm(stream) == cutlass::Status::kSuccess;
    }
};

template <typename Output, bool ScalarWeightScale, int SwizzleN, int TBM, int TBN, int WM, int WN>
struct TuringInt8GemmNoBias {
    using ElementA = int8_t;
    using ElementB = int8_t;
    using ElementC = Output;
    using ElementAcc = int32_t;
    using ElementCompute = float;
    using LayoutA = cutlass::layout::RowMajor;
    using LayoutB = cutlass::layout::ColumnMajor;
    using LayoutC = cutlass::layout::RowMajor;
    static constexpr int AlignA = 16;
    static constexpr int AlignB = 16;
    static constexpr int AlignC = 128 / cutlass::sizeof_bits<ElementC>::value;
    using TB = cutlass::gemm::GemmShape<TBM, TBN, 64>;
    using Warp = cutlass::gemm::GemmShape<WM, WN, 64>;
    using Inst = cutlass::gemm::GemmShape<8, 8, 16>;
    static constexpr int EVTStages = 1;

    using ThreadMap = cutlass::epilogue::threadblock::OutputTileThreadLayout<
        TB, Warp, ElementC, AlignC, EVTStages>;
    using Accum = cutlass::epilogue::threadblock::VisitorAccFetch;
    using XScale = cutlass::epilogue::threadblock::VisitorColBroadcast<
        ThreadMap, ElementCompute, cute::Stride<_1, _0, int32_t>>;
    using WScale = typename TuringWeightScaleBroadcast<
        ThreadMap, ScalarWeightScale>::Type;
    using Mul0 = cutlass::epilogue::threadblock::VisitorCompute<
        cutlass::multiplies, ElementCompute, ElementCompute,
        cutlass::FloatRoundStyle::round_to_nearest>;
    using EVT0 = cutlass::epilogue::threadblock::Sm80EVT<Mul0, Accum, XScale>;
    using Mul1 = cutlass::epilogue::threadblock::VisitorCompute<
        cutlass::multiplies, Output, ElementCompute,
        cutlass::FloatRoundStyle::round_to_nearest>;
    using EVT1 = cutlass::epilogue::threadblock::Sm80EVT<Mul1, EVT0, WScale>;
    using StoreD = cutlass::epilogue::threadblock::VisitorAuxStore<
        ThreadMap, Output, cutlass::FloatRoundStyle::round_to_nearest,
        cute::Stride<int64_t, _1, int64_t>>;
    using EVTD = cutlass::epilogue::threadblock::Sm80EVT<StoreD, EVT1>;

    using GemmKernel = typename cutlass::gemm::kernel::DefaultGemmWithVisitor<
        ElementA, LayoutA, cutlass::ComplexTransform::kNone, AlignA,
        ElementB, LayoutB, cutlass::ComplexTransform::kNone, AlignB,
        ElementC, LayoutC, AlignC, ElementAcc, ElementCompute,
        cutlass::arch::OpClassTensorOp, cutlass::arch::Sm75,
        TB, Warp, Inst, EVTD,
        cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<SwizzleN>,
        2, cutlass::arch::OpMultiplyAddSaturate, EVTStages>::GemmKernel;
    using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;

    static bool run(
        const int8_t* activation,
        const int8_t* weight,
        const float* activation_scale,
        const float* weight_scale,
        Output* output,
        int m,
        int n,
        int k,
        cudaStream_t stream) {
        cutlass::gemm::GemmCoord problem(m, n, k);
        const auto weight_scale_args = TuringWeightScaleBroadcast<
            ThreadMap, ScalarWeightScale>::arguments(weight_scale, n);
        typename EVTD::Arguments callbacks{
            {{{}, {const_cast<float*>(activation_scale), 0.f,
                   {_1{}, _0{}, m}}, {}},
             weight_scale_args, {}},
            {output, {n, _1{}, m * n}}};
        typename Gemm::Arguments arguments(
            cutlass::gemm::GemmUniversalMode::kGemm,
            problem,
            1,
            callbacks,
            const_cast<int8_t*>(activation),
            const_cast<int8_t*>(weight),
            nullptr,
            nullptr,
            static_cast<int64_t>(m) * k,
            static_cast<int64_t>(n) * k,
            0,
            0,
            k,
            k,
            0,
            0);
        Gemm gemm;
        if (gemm.can_implement(arguments) != cutlass::Status::kSuccess) return false;
        if (Gemm::get_workspace_size(arguments) != 0) return false;
        if (gemm.initialize(arguments, nullptr, stream) != cutlass::Status::kSuccess) return false;
        return gemm(stream) == cutlass::Status::kSuccess;
    }
};

template <typename Output, bool ScalarWeightScale, int SwizzleN, int TBM, int TBN, int WM, int WN>
bool run_turing_int8_tile(
    const int8_t* activation,
    const int8_t* weight,
    const float* activation_scale,
    const float* weight_scale,
    const Output* bias,
    Output* output,
    int m,
    int n,
    int k,
    cudaStream_t stream) {
    if (bias != nullptr) {
        return TuringInt8Gemm<Output, ScalarWeightScale, SwizzleN, TBM, TBN, WM, WN>::run(
            activation, weight, activation_scale, weight_scale, bias,
            output, m, n, k, stream);
    }
    return TuringInt8GemmNoBias<Output, ScalarWeightScale, SwizzleN, TBM, TBN, WM, WN>::run(
        activation, weight, activation_scale, weight_scale,
        output, m, n, k, stream);
}

template <typename Output, bool ScalarWeightScale>
bool dispatch_turing_int8(
    const int8_t* activation,
    const int8_t* weight,
    const float* activation_scale,
    const float* weight_scale,
    const Output* bias,
    Output* output,
    int m,
    int n,
    int k,
    cudaStream_t stream) {
    if (m <= 32) {
        return run_turing_int8_tile<Output, ScalarWeightScale, 0, 16, 64, 16, 32>(
            activation, weight, activation_scale, weight_scale, bias,
            output, m, n, k, stream);
    }
    if (m <= 128 && n < 8192) {
        return run_turing_int8_tile<Output, ScalarWeightScale, 0, 32, 64, 32, 32>(
            activation, weight, activation_scale, weight_scale, bias,
            output, m, n, k, stream);
    }
    if (m <= 512) {
        return run_turing_int8_tile<Output, ScalarWeightScale, 0, 64, 128, 32, 64>(
            activation, weight, activation_scale, weight_scale, bias,
            output, m, n, k, stream);
    }
    // Large tile: swizzle 8 groups CTAs so consecutive waves share B column slices in L2
    // (measured on the 2080 Ti's 5.5 MB L2: fc2-dn m16384 n5376 k14336 138T -> 153T,
    // qkv-shaped k=5376 138T -> 149T; int32 accumulation is tile-order independent, so
    // outputs stay bit-identical). Small tiles keep the identity swizzle.
    return run_turing_int8_tile<Output, ScalarWeightScale, 8, 128, 256, 64, 64>(
        activation, weight, activation_scale, weight_scale, bias,
        output, m, n, k, stream);
}

template <typename Output>
bool dispatch_scale_mode(
    const int8_t* activation,
    const int8_t* weight,
    const float* activation_scale,
    const float* weight_scale,
    const Output* bias,
    Output* output,
    int m,
    int n,
    int k,
    bool scalar_weight_scale,
    cudaStream_t stream) {
    if (scalar_weight_scale) {
        return dispatch_turing_int8<Output, true>(
            activation, weight, activation_scale, weight_scale, bias,
            output, m, n, k, stream);
    }
    return dispatch_turing_int8<Output, false>(
        activation, weight, activation_scale, weight_scale, bias,
        output, m, n, k, stream);
}

// Fused gate epilogue: h = bf16(gv * table[mod(row) * stride + col] + h_old), with
// gv = bf16(acc * x_scale * w_scale + bias) -- the same op order as the sm80 GemmGate
// epilogue and turing::gemm_kernel<Gate=true> (int8_turing.cu), so all three are
// bit-interchangeable. The bias add rounds to bf16 before the gate multiply, and
// multiply_add contracts to one fma; the old h is loaded in place via AuxLoad.
template <typename Output, bool ScalarWeightScale, bool HasBias, int SwizzleN, int TBM, int TBN, int WM, int WN>
struct TuringInt8GemmGate {
    using ElementA = int8_t;
    using ElementB = int8_t;
    using ElementC = Output;
    using ElementAcc = int32_t;
    using ElementCompute = float;
    using LayoutA = cutlass::layout::RowMajor;
    using LayoutB = cutlass::layout::ColumnMajor;
    using LayoutC = cutlass::layout::RowMajor;
    static constexpr int AlignA = 16;
    static constexpr int AlignB = 16;
    static constexpr int AlignC = 128 / cutlass::sizeof_bits<ElementC>::value;
    using TB = cutlass::gemm::GemmShape<TBM, TBN, 64>;
    using Warp = cutlass::gemm::GemmShape<WM, WN, 64>;
    using Inst = cutlass::gemm::GemmShape<8, 8, 16>;
    static constexpr int EVTStages = 1;

    using ThreadMap = cutlass::epilogue::threadblock::OutputTileThreadLayout<
        TB, Warp, ElementC, AlignC, EVTStages>;
    using Accum = cutlass::epilogue::threadblock::VisitorAccFetch;
    using XScale = cutlass::epilogue::threadblock::VisitorColBroadcast<
        ThreadMap, ElementCompute, cute::Stride<_1, _0, int32_t>>;
    using WScale = typename TuringWeightScaleBroadcast<ThreadMap, ScalarWeightScale>::Type;
    using Bias = cutlass::epilogue::threadblock::VisitorRowBroadcast<
        ThreadMap, Output, cute::Stride<_0, _1, int32_t>>;
    using Mul0 = cutlass::epilogue::threadblock::VisitorCompute<
        cutlass::multiplies, ElementCompute, ElementCompute,
        cutlass::FloatRoundStyle::round_to_nearest>;
    using EVT0 = cutlass::epilogue::threadblock::Sm80EVT<Mul0, Accum, XScale>;
    // With bias the second multiply stays in fp32 and Add2 rounds the sum to bf16; without
    // bias the multiply itself rounds to bf16, matching the hand-rolled pre-gate rounding.
    using Mul1F = cutlass::epilogue::threadblock::VisitorCompute<
        cutlass::multiplies, ElementCompute, ElementCompute,
        cutlass::FloatRoundStyle::round_to_nearest>;
    using Mul1O = cutlass::epilogue::threadblock::VisitorCompute<
        cutlass::multiplies, Output, ElementCompute,
        cutlass::FloatRoundStyle::round_to_nearest>;
    using EVT1F = cutlass::epilogue::threadblock::Sm80EVT<Mul1F, EVT0, WScale>;
    using EVT1O = cutlass::epilogue::threadblock::Sm80EVT<Mul1O, EVT0, WScale>;
    using Add2 = cutlass::epilogue::threadblock::VisitorCompute<
        cutlass::plus, Output, ElementCompute,
        cutlass::FloatRoundStyle::round_to_nearest>;
    using EVT2 = cutlass::epilogue::threadblock::Sm80EVT<Add2, EVT1F, Bias>;
    using AuxLoadH = cutlass::epilogue::threadblock::VisitorAuxLoad<
        ThreadMap, Output, cute::Stride<int64_t, _1, int64_t>>;
    using GateGather = h3::linear::VisitorGateGather<ThreadMap>;
    using MulAdd = cutlass::epilogue::threadblock::VisitorCompute<
        cutlass::multiply_add, Output, ElementCompute,
        cutlass::FloatRoundStyle::round_to_nearest>;
    using PreGate = std::conditional_t<HasBias, EVT2, EVT1O>;
    using Fused = cutlass::epilogue::threadblock::Sm80EVT<MulAdd, PreGate, GateGather, AuxLoadH>;
    using StoreD = cutlass::epilogue::threadblock::VisitorAuxStore<
        ThreadMap, Output, cutlass::FloatRoundStyle::round_to_nearest,
        cute::Stride<int64_t, _1, int64_t>>;
    using EVTD = cutlass::epilogue::threadblock::Sm80EVT<StoreD, Fused>;

    using GemmKernel = typename cutlass::gemm::kernel::DefaultGemmWithVisitor<
        ElementA, LayoutA, cutlass::ComplexTransform::kNone, AlignA,
        ElementB, LayoutB, cutlass::ComplexTransform::kNone, AlignB,
        ElementC, LayoutC, AlignC, ElementAcc, ElementCompute,
        cutlass::arch::OpClassTensorOp, cutlass::arch::Sm75,
        TB, Warp, Inst, EVTD,
        cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<SwizzleN>,
        2, cutlass::arch::OpMultiplyAddSaturate, EVTStages>::GemmKernel;
    using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;

    static bool run(
        const int8_t* activation,
        const int8_t* weight,
        const float* activation_scale,
        const float* weight_scale,
        const Output* bias,
        Output* h,
        const float* table,
        int stride,
        const h3::norm::Range* ranges,
        int count,
        int begin,
        const int* row_mod_lut,
        int m,
        int n,
        int k,
        cudaStream_t stream) {
        cutlass::gemm::GemmCoord problem(m, n, k);
        const auto weight_scale_args = TuringWeightScaleBroadcast<
            ThreadMap, ScalarWeightScale>::arguments(weight_scale, n);
        const cute::Stride<int64_t, _1, int64_t> h_stride{int64_t(n), _1{}, int64_t(m) * n};
        const typename GateGather::Arguments gate_args{table, stride, ranges, count, begin, row_mod_lut};
        const typename AuxLoadH::Arguments aux_load_args{h, Output(0), h_stride};
        const typename StoreD::Arguments store_args{h, h_stride};
        typename EVTD::Arguments callbacks;
        if constexpr (HasBias) {
            // Bias: Fused{ EVT2{ EVT1F{ EVT0{ Accum, XScale }, WScale }, Bias }, GateGather, AuxLoadH }
            const typename EVT0::Arguments evt0_args{
                {}, {const_cast<float*>(activation_scale), 0.f, {_1{}, _0{}, m}}, {}};
            const typename EVT1F::Arguments evt1f_args{evt0_args, weight_scale_args, {}};
            const typename EVT2::Arguments evt2_args{
                evt1f_args, {const_cast<Output*>(bias), Output(0), {_0{}, _1{}, n}}, {}};
            const typename Fused::Arguments fused_args{evt2_args, gate_args, aux_load_args, {}};
            callbacks = typename EVTD::Arguments{fused_args, store_args};
        } else {
            // No bias: Fused{ EVT1O{ EVT0{ Accum, XScale }, WScale }, GateGather, AuxLoadH }
            const typename EVT0::Arguments evt0_args{
                {}, {const_cast<float*>(activation_scale), 0.f, {_1{}, _0{}, m}}, {}};
            const typename EVT1O::Arguments evt1o_args{evt0_args, weight_scale_args, {}};
            const typename Fused::Arguments fused_args{evt1o_args, gate_args, aux_load_args, {}};
            callbacks = typename EVTD::Arguments{fused_args, store_args};
        }
        typename Gemm::Arguments arguments(
            cutlass::gemm::GemmUniversalMode::kGemm,
            problem,
            1,
            callbacks,
            const_cast<int8_t*>(activation),
            const_cast<int8_t*>(weight),
            nullptr,
            nullptr,
            static_cast<int64_t>(m) * k,
            static_cast<int64_t>(n) * k,
            0,
            0,
            k,
            k,
            0,
            0);
        Gemm gemm;
        if (gemm.can_implement(arguments) != cutlass::Status::kSuccess) return false;
        if (Gemm::get_workspace_size(arguments) != 0) return false;
        if (gemm.initialize(arguments, nullptr, stream) != cutlass::Status::kSuccess) return false;
        return gemm(stream) == cutlass::Status::kSuccess;
    }
};

template <typename Output, bool ScalarWeightScale, bool HasBias, int SwizzleN, int TBM, int TBN, int WM, int WN>
bool run_turing_int8_gate_tile(
    const int8_t* activation,
    const int8_t* weight,
    const float* activation_scale,
    const float* weight_scale,
    const Output* bias,
    Output* h,
    const float* table,
    int stride,
    const h3::norm::Range* ranges,
    int count,
    int begin,
    const int* row_mod_lut,
    int m,
    int n,
    int k,
    cudaStream_t stream) {
    return TuringInt8GemmGate<Output, ScalarWeightScale, HasBias, SwizzleN, TBM, TBN, WM, WN>::run(
        activation, weight, activation_scale, weight_scale, bias, h, table, stride, ranges, count, begin, row_mod_lut,
        m, n, k, stream);
}

template <typename Output, bool ScalarWeightScale, bool HasBias>
bool dispatch_turing_int8_gate_tiles(
    const int8_t* activation,
    const int8_t* weight,
    const float* activation_scale,
    const float* weight_scale,
    const Output* bias,
    Output* h,
    const float* table,
    int stride,
    const h3::norm::Range* ranges,
    int count,
    int begin,
    const int* row_mod_lut,
    int m,
    int n,
    int k,
    cudaStream_t stream) {
    if (m <= 32) {
        return run_turing_int8_gate_tile<Output, ScalarWeightScale, HasBias, 0, 16, 64, 16, 32>(
            activation, weight, activation_scale, weight_scale, bias, h, table, stride, ranges, count, begin, row_mod_lut, m, n, k,
            stream);
    }
    if (m <= 128 && n < 8192) {
        return run_turing_int8_gate_tile<Output, ScalarWeightScale, HasBias, 0, 32, 64, 32, 32>(
            activation, weight, activation_scale, weight_scale, bias, h, table, stride, ranges, count, begin, row_mod_lut, m, n, k,
            stream);
    }
    if (m <= 512) {
        return run_turing_int8_gate_tile<Output, ScalarWeightScale, HasBias, 0, 64, 128, 32, 64>(
            activation, weight, activation_scale, weight_scale, bias, h, table, stride, ranges, count, begin, row_mod_lut, m, n, k,
            stream);
    }
    return run_turing_int8_gate_tile<Output, ScalarWeightScale, HasBias, 8, 128, 256, 64, 64>(
        activation, weight, activation_scale, weight_scale, bias, h, table, stride, ranges, count, begin, row_mod_lut, m, n, k,
        stream);
}

template <typename Output, bool ScalarWeightScale>
bool dispatch_turing_int8_gate(
    const int8_t* activation,
    const int8_t* weight,
    const float* activation_scale,
    const float* weight_scale,
    const Output* bias,
    Output* h,
    const float* table,
    int stride,
    const h3::norm::Range* ranges,
    int count,
    int begin,
    const int* row_mod_lut,
    int m,
    int n,
    int k,
    cudaStream_t stream) {
    if (bias != nullptr) {
        return dispatch_turing_int8_gate_tiles<Output, ScalarWeightScale, true>(
            activation, weight, activation_scale, weight_scale, bias, h, table, stride, ranges, count, begin, row_mod_lut, m, n, k,
            stream);
    }
    return dispatch_turing_int8_gate_tiles<Output, ScalarWeightScale, false>(
        activation, weight, activation_scale, weight_scale, bias, h, table, stride, ranges, count, begin, row_mod_lut, m, n, k,
        stream);
}

}  // namespace
extern "C" bool launch_cutlass_turing_int8_dequant(
    const void* activation,
    const void* weight,
    const void* activation_scale,
    const void* weight_scale,
    const void* bias,
    void* output,
    int64_t m,
    int64_t n,
    int64_t k,
    int output_dtype_code,
    bool scalar_weight_scale,
    cudaStream_t stream) {
    if (m == 0 || n == 0 || k == 0) return true;
    if (k % 16 != 0 || m > INT_MAX || n > INT_MAX || k > INT_MAX) return false;
    const auto* a = static_cast<const int8_t*>(activation);
    const auto* b = static_cast<const int8_t*>(weight);
    const auto* x_scale = static_cast<const float*>(activation_scale);
    const auto* w_scale = static_cast<const float*>(weight_scale);
    switch (output_dtype_code) {
        case 0:
            return dispatch_scale_mode(
                a, b, x_scale, w_scale, static_cast<const float*>(bias),
                static_cast<float*>(output), m, n, k, scalar_weight_scale, stream);
        case 1:
            return dispatch_scale_mode(
                a, b, x_scale, w_scale, static_cast<const cutlass::half_t*>(bias),
                static_cast<cutlass::half_t*>(output), m, n, k,
                scalar_weight_scale, stream);
        case 2:
            return dispatch_scale_mode(
                a, b, x_scale, w_scale, static_cast<const cutlass::bfloat16_t*>(bias),
                static_cast<cutlass::bfloat16_t*>(output), m, n, k,
                scalar_weight_scale, stream);
        default:
            return false;
    }
}

extern "C" bool launch_cutlass_turing_int8_gate(
    const void* activation, const void* weight, const void* activation_scale, const void* weight_scale,
    const void* bias, void* h, const void* table, int stride, const void* ranges, int count, int begin,
    const void* row_mod_lut, int64_t m, int64_t n, int64_t k, bool scalar_weight_scale, cudaStream_t stream) {
    if (m == 0 || n == 0 || k == 0) return true;
    if (k % 16 != 0 || m > INT_MAX || n > INT_MAX || k > INT_MAX) return false;
    using Output = cutlass::bfloat16_t;
    const auto* a = static_cast<const int8_t*>(activation);
    const auto* b = static_cast<const int8_t*>(weight);
    const auto* x_scale = static_cast<const float*>(activation_scale);
    const auto* w_scale = static_cast<const float*>(weight_scale);
    const Output* bias_o = static_cast<const Output*>(bias);  // optional
    Output* h_o = static_cast<Output*>(h);
    const float* table_f = static_cast<const float*>(table);
    const h3::norm::Range* ranges_o = static_cast<const h3::norm::Range*>(ranges);
    const int* lut_o = static_cast<const int*>(row_mod_lut);
    if (scalar_weight_scale)
        return dispatch_turing_int8_gate<Output, true>(
            a, b, x_scale, w_scale, bias_o, h_o, table_f, stride, ranges_o, count, begin, lut_o,
            static_cast<int>(m), static_cast<int>(n), static_cast<int>(k), stream);
    return dispatch_turing_int8_gate<Output, false>(
        a, b, x_scale, w_scale, bias_o, h_o, table_f, stride, ranges_o, count, begin, lut_o,
        static_cast<int>(m), static_cast<int>(n), static_cast<int>(k), stream);
}
