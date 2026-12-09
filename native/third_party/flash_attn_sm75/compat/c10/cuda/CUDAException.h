// tela compat shim: the vendored FlashAttention-2 sm75 kernels check CUDA errors through PyTorch's C10 macros.
// Dropin replacements keep the vendored sources untouched; inference never exercises the dropout path.
#pragma once

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

#define C10_CUDA_CHECK(expr)                                                      \
  do {                                                                            \
    cudaError_t tela_c10_err = (expr);                                             \
    if (tela_c10_err != cudaSuccess) {                                             \
      throw std::runtime_error(std::string(__FILE__) + ":" + std::to_string(__LINE__) + \
                               ": " + cudaGetErrorString(tela_c10_err));           \
    }                                                                             \
  } while (0)

#define C10_CUDA_KERNEL_LAUNCH_CHECK() C10_CUDA_CHECK(cudaGetLastError())
