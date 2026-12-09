cmake_minimum_required(VERSION 3.28)

# Pick a host compiler new enough for C++20 on Linux when none is given, so `cmake --workflow --preset dev` is
# one command on a machine whose default g++ is older (the 3090's is 11); nvcc is taken from PATH, CUDACXX or /usr/local/cuda.
if(UNIX AND NOT DEFINED CMAKE_CXX_COMPILER AND NOT DEFINED ENV{CXX})
  find_program(H3_CXX NAMES g++-15 g++-14 g++-13 g++)
  if(H3_CXX)
    set(CMAKE_CXX_COMPILER ${H3_CXX})
    set(CMAKE_CUDA_HOST_COMPILER ${H3_CXX})
  endif()
endif()
if(UNIX AND NOT DEFINED CMAKE_CUDA_COMPILER AND NOT DEFINED ENV{CUDACXX} AND EXISTS /usr/local/cuda/bin/nvcc)
  set(CMAKE_CUDA_COMPILER /usr/local/cuda/bin/nvcc)
endif()

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 86 89 120)
endif()

project(h3 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)  # the static targets end up in libh3.so
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
option(H3_TESTS "Build the tests" ON)

if(MSVC)
  add_compile_options(
    "$<$<COMPILE_LANGUAGE:CXX>:/W4;/utf-8;/Zc:preprocessor;/Zc:__cplusplus;/bigobj;/wd4100;/wd4244;/wd4267;/wd4324>"
    "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8,/Zc:__cplusplus,/bigobj>"
  )
  add_compile_definitions(_CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
else()
  add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wno-missing-field-initializers;-Wno-dangling-reference>")
endif()

find_package(CUDAToolkit REQUIRED)

# One static library per folder, sources by glob so adding a file never edits the build; each links the folders
# below it in the dependency graph. A source that needs an architecture-specific feature, in any folder, is named
# *_120a.cu: it builds only when 120 is among the architectures (the dev and sm120 presets: a compile-only gate, as no
# test runs it without the card), in an object library of its folder's target for that architecture alone.
set(h3_has_120 -1)
set(h3_120a_archs)
foreach(_arch IN LISTS CMAKE_CUDA_ARCHITECTURES)
  if(_arch MATCHES "^(12[01])(a|f)?$")
    set(h3_has_120 1)
    list(APPEND h3_120a_archs ${CMAKE_MATCH_1}a)
  endif()
endforeach()
# An sm_120a cubin does not load on sm_121 (GB10): without the 120f family target, build each listed arch's own.
if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 12.9 AND CMAKE_VERSION VERSION_GREATER_EQUAL 3.31)
  set(h3_120_arch 120f)
else()
  set(h3_120_arch ${h3_120a_archs})
endif()
function(h3_library name)
  file(GLOB_RECURSE sources CONFIGURE_DEPENDS ${ARGN})
  # w4a4_c.cu is compiled exclusively into the standalone tela_w4a4 shared library with TELA_W4A4_BUILDING_SHARED.
  # flash_turing.cu is compiled exclusively into h3_flash_turing (it needs the vendored FA2 sm75 include order).
  list(FILTER sources EXCLUDE REGEX "(^|/)(w4a4_c|flash_turing)\\.cu$")
  set(arch_sources ${sources})
  list(FILTER sources EXCLUDE REGEX "_120a\\.cu$")
  list(FILTER arch_sources INCLUDE REGEX "_120a\\.cu$")
  add_library(${name} STATIC ${sources})
  if(arch_sources AND h3_has_120 GREATER -1)
    add_library(${name}_120a OBJECT ${arch_sources})
    set_target_properties(${name}_120a PROPERTIES CUDA_ARCHITECTURES "${h3_120_arch}")
    target_include_directories(${name}_120a PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include)
    target_include_directories(${name}_120a SYSTEM PRIVATE ${PROJECT_SOURCE_DIR}/third_party/cutlass/include)
    target_compile_definitions(${name} PRIVATE H3_HAVE_SM120_ARCH=1)
    target_sources(${name} PRIVATE $<TARGET_OBJECTS:${name}_120a>)
  endif()
endfunction()

h3_library(h3_core src/core/*.cpp src/core/*.cu)
target_include_directories(h3_core PUBLIC src include)
target_include_directories(h3_core SYSTEM PRIVATE third_party)  # nlohmann/json, for safetensors.cpp
target_link_libraries(h3_core PUBLIC CUDA::cudart)
if(UNIX AND NOT APPLE)
  target_link_libraries(h3_core PRIVATE ${CMAKE_DL_LIBS})
endif()

h3_library(h3_kernels src/kernels/*.cpp src/kernels/*.cu)
target_link_libraries(h3_kernels PUBLIC h3_core CUDA::cublasLt)
target_include_directories(h3_kernels SYSTEM PRIVATE third_party/cutlass/include)  # the INT8 GEMM (CUTLASS, headers only)

# Vendored FlashAttention-2 sm_75 forward kernels (third_party/flash_attn_sm75, inference-only, dropout disabled)
# and the Turing adapter that drives them. Both build for the pre-Ampere archs of the list alone and only when one
# is present, mirroring the *_120a.cu gate; flash.cu dispatches to them behind H3_HAVE_FLASH_SM75.
set(h3_has_7x 0)
set(h3_7x_archs)
foreach(_arch IN LISTS CMAKE_CUDA_ARCHITECTURES)
  if(_arch MATCHES "^7[0-9]$")
    set(h3_has_7x 1)
    list(APPEND h3_7x_archs ${_arch})
  endif()
endforeach()
if(h3_has_7x EQUAL 1)
  file(GLOB h3_fa_sm75_sources CONFIGURE_DEPENDS ${PROJECT_SOURCE_DIR}/third_party/flash_attn_sm75/src/*.cu)
  add_library(h3_flash_sm75 OBJECT ${h3_fa_sm75_sources})
  set_target_properties(h3_flash_sm75 PROPERTIES CUDA_ARCHITECTURES "${h3_7x_archs}")
  target_include_directories(h3_flash_sm75 PRIVATE
    ${PROJECT_SOURCE_DIR}/third_party/flash_attn_sm75/src
    ${PROJECT_SOURCE_DIR}/third_party/flash_attn_sm75/compat
    ${PROJECT_SOURCE_DIR}/third_party/flash_attn_sm75/cutlass/include)
  target_compile_definitions(h3_flash_sm75 PRIVATE FLASHATTENTION_DISABLE_DROPOUT)
  # The flags the upstream sm75 port was validated with (its setup.py nvcc_flags).
  set_source_files_properties(${h3_fa_sm75_sources} PROPERTIES COMPILE_OPTIONS
    "--expt-relaxed-constexpr" "--expt-extended-lambda" "--use_fast_math"
    "-U__CUDA_NO_HALF_OPERATORS__" "-U__CUDA_NO_HALF_CONVERSIONS__"
    "-U__CUDA_NO_HALF2_OPERATORS__" "-U__CUDA_NO_BFLOAT16_CONVERSIONS__")

  add_library(h3_flash_turing OBJECT src/kernels/flash/flash_turing.cu)
  set_target_properties(h3_flash_turing PROPERTIES CUDA_ARCHITECTURES "${h3_7x_archs}")
  target_include_directories(h3_flash_turing PRIVATE
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/third_party/flash_attn_sm75
    ${PROJECT_SOURCE_DIR}/third_party/flash_attn_sm75/src
    ${PROJECT_SOURCE_DIR}/third_party/flash_attn_sm75/compat
    ${PROJECT_SOURCE_DIR}/third_party/flash_attn_sm75/cutlass/include)
  target_compile_definitions(h3_flash_turing PRIVATE FLASHATTENTION_DISABLE_DROPOUT H3_HAVE_FLASH_SM75=1)

  # SageAttention2 sm75 fork (M2: int8 QK + u8P x s8V PV), vendored from the user's Turing port with the
  # torch wrappers stripped; only the per-thread reference path (full attention, head_dim 128) is used.
  add_library(h3_sage_sm75 OBJECT third_party/sageattention_sm75/qattn/qk_int8_pv_int8_cuda.cu)
  set_target_properties(h3_sage_sm75 PROPERTIES CUDA_ARCHITECTURES "${h3_7x_archs}")
  target_include_directories(h3_sage_sm75 PRIVATE
    ${PROJECT_SOURCE_DIR}/third_party/sageattention_sm75
    ${PROJECT_SOURCE_DIR}/third_party/sageattention_sm75/qattn)
  set_source_files_properties(third_party/sageattention_sm75/qattn/qk_int8_pv_int8_cuda.cu PROPERTIES COMPILE_OPTIONS
    "--use_fast_math" "-U__CUDA_NO_HALF_OPERATORS__" "-U__CUDA_NO_HALF_CONVERSIONS__" "-DNDEBUG"
    "-diag-suppress=174")

  target_sources(h3_kernels PRIVATE $<TARGET_OBJECTS:h3_flash_sm75> $<TARGET_OBJECTS:h3_flash_turing>
                     $<TARGET_OBJECTS:h3_sage_sm75>)
  target_compile_definitions(h3_kernels PRIVATE H3_HAVE_FLASH_SM75=1 H3_HAVE_SAGE_SM75=1)
endif()

# Spark's kernels give comfy-kitchen's bits only when built the way it builds them, with --use_fast_math (the
# division, exp2, log2 and reciprocal it lowers differ without it); the rest of the engine keeps the default flags.
file(GLOB h3_spark_sources CONFIGURE_DEPENDS src/kernels/attn/spark/*.cu)
list(FILTER h3_spark_sources EXCLUDE REGEX "reblock\\.cu$")  # the planner is ours, not Spark's kernel: default flags
set_source_files_properties(${h3_spark_sources} PROPERTIES COMPILE_OPTIONS --use_fast_math)

h3_library(h3_layout src/layout/*.cpp)
target_link_libraries(h3_layout PUBLIC h3_core)

h3_library(h3_gpu src/gpu/*.cpp)
target_link_libraries(h3_gpu PUBLIC h3_kernels)

h3_library(h3_plan src/plan/*.cpp src/plan/*.cu)
target_link_libraries(h3_plan PUBLIC h3_kernels h3_layout)

h3_library(h3_lora src/lora/*.cpp src/lora/*.cu)
target_link_libraries(h3_lora PUBLIC h3_kernels)
target_include_directories(h3_lora SYSTEM PRIVATE third_party)  # nlohmann/json, for ref_branch safetensors metadata

add_library(h3_nn STATIC
  src/nn/norm.cpp
  src/nn/linear.cpp
  src/nn/mlp.cpp
)
target_link_libraries(h3_nn PUBLIC h3_kernels h3_lora)

add_library(h3_common STATIC
  src/models/common/graph.cpp
  src/models/common/sampler.cu
  src/models/common/quantize.cpp
  src/models/common/hessian.cu
  src/models/common/tokenizer.cpp
  src/models/common/fit.cpp
  src/models/common/tile.cpp
  src/models/common/resample.cpp
)
target_link_libraries(h3_common PUBLIC h3_nn h3_gpu h3_plan)
target_include_directories(h3_common SYSTEM PRIVATE third_party)

add_library(h3_dit STATIC
  src/models/h3/dit.cpp
  src/models/h3/dit_graph.cpp
  src/models/h3/dit_quantize.cpp
  src/models/h3/dit_weights.cpp
  src/models/h3/dit_sampler.cpp
  src/models/h3/dit_windowed.cpp
  src/models/h3/dwd_head.cpp
  src/models/h3/kernels/dit_embed.cu
  src/models/h3/kernels/dwd_kernels.cu
)
target_link_libraries(h3_dit PUBLIC h3_common)
target_include_directories(h3_dit SYSTEM PRIVATE third_party)

add_library(h3_video_vae STATIC
  src/models/h3/video_vae.cpp
  src/models/h3/video_vae_encode.cpp
  src/models/h3/image_vae.cpp
  src/models/h3/kernels/video_vae_attn.cu
  src/models/h3/kernels/video_vae_patch.cu
  src/models/h3/kernels/video_vae_quant.cu
  src/models/h3/kernels/video_vae_w4a4.cu
  src/models/h3/kernels/image_vae_kernels.cu
)
target_link_libraries(h3_video_vae PUBLIC h3_common)

add_library(h3_audio_vae STATIC
  src/models/h3/audio_vae.cpp
  src/models/h3/audio_vae_weights.cpp
  src/models/h3/kernels/audio_vae_kernels.cu
)
target_link_libraries(h3_audio_vae PUBLIC h3_common)

add_library(h3_qwen3vl STATIC
  src/models/qwen3vl/qwen3vl.cpp
  src/models/qwen3vl/qwen3vl_weights.cpp
  src/models/qwen3vl/qwen3vl_tokens.cpp
  src/models/qwen3vl/kernels/qwen3vl_kernels.cu
)
target_link_libraries(h3_qwen3vl PUBLIC h3_common)

h3_library(h3_engine src/engine/*.cpp)
target_link_libraries(h3_engine PUBLIC h3_dit h3_video_vae h3_audio_vae h3_qwen3vl h3_common)
# PUBLIC on static h3_engine so c_api.cpp exports H3_API for h3.dll while static CLI/test targets resolve
# h3_* directly without dllimport; external consumers linking shared `h3` do not inherit H3_BUILDING_SHARED.
target_compile_definitions(h3_engine PUBLIC H3_BUILDING_SHARED)
target_compile_definitions(h3_engine PRIVATE H3_ASSETS_DIR="${PROJECT_SOURCE_DIR}/assets")
target_compile_definitions(h3_common PRIVATE H3_ASSETS_DIR="${PROJECT_SOURCE_DIR}/assets")

# Patched static FFmpeg 5.1 (H.264 decoder + MOV demuxer only, LGPL-2.1) for native C++ CodecOPSD token pruning.
set(H3_CODEC_GAZER_ROOT "" CACHE PATH "Prefix of patched static FFmpeg 5.1 (codec_gazer) libs")
foreach(_cg_cand "${H3_CODEC_GAZER_ROOT}" "$ENV{H3_CODEC_GAZER_ROOT}" "$ENV{H3_DATA}/tools/codec_gazer")
  if(_cg_cand AND EXISTS "${_cg_cand}/lib/libavformat.a" AND EXISTS "${_cg_cand}/lib/libavcodec.a" AND EXISTS "${_cg_cand}/lib/libavutil.a")
    set(_h3_cg_dir "${_cg_cand}")
    break()
  endif()
endforeach()
if(_h3_cg_dir)
  target_include_directories(h3_engine SYSTEM PRIVATE "${_h3_cg_dir}/include")
  target_compile_definitions(h3_engine PRIVATE H3_HAVE_CODEC_GAZER=1)
  target_link_libraries(h3_engine PUBLIC "${_h3_cg_dir}/lib/libavformat.a" "${_h3_cg_dir}/lib/libavcodec.a" "${_h3_cg_dir}/lib/libavutil.a")
  if(UNIX)
    target_link_libraries(h3_engine PUBLIC m pthread)
  endif()
endif()

add_library(h3 SHARED $<TARGET_OBJECTS:h3_engine>)
target_include_directories(h3 PUBLIC $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include> $<INSTALL_INTERFACE:include>)
target_link_libraries(h3 PRIVATE h3_dit h3_video_vae h3_audio_vae h3_qwen3vl h3_common)
if(_h3_cg_dir)
  target_link_libraries(h3 PRIVATE "${_h3_cg_dir}/lib/libavformat.a" "${_h3_cg_dir}/lib/libavcodec.a" "${_h3_cg_dir}/lib/libavutil.a")
  if(UNIX)
    target_link_libraries(h3 PRIVATE m pthread)
  endif()
endif()
if(UNIX AND NOT APPLE)
  file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/h3.map" "{\n  global: h3_*;\n  local: *;\n};\n")
  target_link_options(h3 PRIVATE "-Wl,--version-script=${CMAKE_CURRENT_BINARY_DIR}/h3.map")
  set_target_properties(h3 PROPERTIES BUILD_RPATH "$ORIGIN" INSTALL_RPATH "$ORIGIN")
endif()

# Standalone pure-CUDA W4A4 shared library (ComfyUI-Tela): static cudart, zero libtorch, zero Python.
add_library(tela_w4a4 SHARED
  src/core/check.cpp
  src/core/os.cpp
  src/kernels/linear/int4_quant.cu
  src/kernels/linear/int4_gemm.cu
  src/kernels/linear/w4a8_gemm.cu
  src/kernels/linear/blas.cpp
  src/kernels/linear/w4a4_c.cu
)
target_compile_definitions(tela_w4a4 PRIVATE TELA_W4A4_BUILDING_SHARED)
target_include_directories(tela_w4a4
  PUBLIC $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include> $<INSTALL_INTERFACE:include>
  PRIVATE src ${CUDAToolkit_INCLUDE_DIRS}
)
target_link_libraries(tela_w4a4 PRIVATE CUDA::cublasLt)
set_target_properties(tela_w4a4 PROPERTIES
  CUDA_RUNTIME_LIBRARY Static
  CXX_VISIBILITY_PRESET hidden
  CUDA_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN ON
)
if(UNIX AND NOT APPLE)
  file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/tela_w4a4.map" "{\n  global: tela_w4a4_*; tela_w4a8_*;\n  local: *;\n};\n")
  target_link_options(tela_w4a4 PRIVATE "-Wl,--version-script=${CMAKE_CURRENT_BINARY_DIR}/tela_w4a4.map")
  set_target_properties(tela_w4a4 PROPERTIES BUILD_RPATH "$ORIGIN" INSTALL_RPATH "$ORIGIN")
endif()

add_executable(h3-cli apps/h3/main.cpp apps/h3/serve.cpp apps/h3/preview.cpp)
set_target_properties(h3-cli PROPERTIES OUTPUT_NAME tela)
target_include_directories(h3-cli PRIVATE apps/h3)
target_include_directories(h3-cli SYSTEM PRIVATE third_party)
if(WIN32)
  target_link_libraries(h3-cli PRIVATE ws2_32)
endif()
add_executable(h3-validate apps/validate/main.cpp)
add_executable(h3-bench apps/bench/main.cpp)
foreach(app h3-cli h3-validate h3-bench)
  target_link_libraries(${app} PRIVATE h3_engine)
  if(UNIX AND NOT APPLE)
    set_target_properties(${app} PROPERTIES BUILD_RPATH "$ORIGIN" INSTALL_RPATH "$ORIGIN/../lib;$ORIGIN")
  endif()
endforeach()

# h3-bench --coverage prints the vendored kernel sources: every source file under third_party/ except the libraries that
# hold no kernels. The list is written at configure time (CONFIGURE_DEPENDS re-runs it when the tree changes).
if(TARGET CUDA::nvml)
  target_link_libraries(h3-bench PRIVATE CUDA::nvml)
endif()
file(GLOB_RECURSE h3_vendored CONFIGURE_DEPENDS RELATIVE ${PROJECT_SOURCE_DIR}
  third_party/*.cu third_party/*.cuh third_party/*.cpp third_party/*.cc third_party/*.h third_party/*.hpp third_party/*.inl)
list(FILTER h3_vendored EXCLUDE REGEX "^third_party/(nlohmann|stb|cutlass)/")
list(APPEND h3_vendored "third_party/cutlass/ (CUTLASS headers: the INT8 GEMM)")  # one entry for the whole header library
set(h3_vendored_lines "")
foreach(path ${h3_vendored})
  string(APPEND h3_vendored_lines "\"${path}\",\n")
endforeach()
file(CONFIGURE OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/vendored.inc CONTENT "${h3_vendored_lines}" @ONLY)
target_include_directories(h3-bench PRIVATE ${CMAKE_CURRENT_BINARY_DIR})

install(TARGETS h3-cli RUNTIME DESTINATION bin)
install(TARGETS h3 tela_w4a4
  RUNTIME DESTINATION bin
  LIBRARY DESTINATION lib
  ARCHIVE DESTINATION lib
)
install(DIRECTORY include/h3 DESTINATION include)
install(DIRECTORY assets/ DESTINATION assets)
install(DIRECTORY presets/ DESTINATION presets)

if(UNIX)
  install(CODE "
    file(CREATE_LINK libh3${CMAKE_SHARED_LIBRARY_SUFFIX} \"\$ENV{DESTDIR}\${CMAKE_INSTALL_PREFIX}/lib/libtela${CMAKE_SHARED_LIBRARY_SUFFIX}\" SYMBOLIC)
  ")
elseif(WIN32)
  install(CODE "
    file(COPY_FILE \"\$ENV{DESTDIR}\${CMAKE_INSTALL_PREFIX}/bin/h3.dll\" \"\$ENV{DESTDIR}\${CMAKE_INSTALL_PREFIX}/bin/tela.dll\")
  ")
endif()

# Tests by rule, not by list: tests/<label>/<target>_<name>.cpp (or .cu, when the test needs a kernel of its own) is one test, labelled <label> (cpu, l0, l1), where
# <target> is the folder of the code it exercises. It links h3_<target>, h3_gpu (for gpu::supported, the one skip rule)
# and h3_engine (engine::read_request on captured requests).
if(H3_TESTS)
  enable_testing()
  file(GLOB h3_tests CONFIGURE_DEPENDS tests/*/*.cpp tests/*/*.cu)
  foreach(file ${h3_tests})
    get_filename_component(name ${file} NAME_WE)
    get_filename_component(dir ${file} DIRECTORY)
    get_filename_component(label ${dir} NAME)
    if(name MATCHES "^text_encoder_")
      set(target qwen3vl)
    elseif(name MATCHES "^audio_vae_")
      set(target audio_vae)
    elseif(name MATCHES "^vae_")
      set(target video_vae)
    elseif(name MATCHES "^model_")
      set(target dit)
    else()
      string(REGEX MATCH "^[a-z]+" target ${name})
    endif()
    add_executable(test_${name} ${file})
    if(TARGET h3_${target})
      target_link_libraries(test_${name} PRIVATE h3_${target} h3_gpu)
    else()
      target_link_libraries(test_${name} PRIVATE h3_gpu)
    endif()
    target_include_directories(test_${name} PRIVATE tests apps/h3)
    target_include_directories(test_${name} SYSTEM PRIVATE third_party)
    add_test(NAME ${name} COMMAND test_${name})
    set_tests_properties(${name} PROPERTIES LABELS ${label} SKIP_RETURN_CODE 77)
  endforeach()

  foreach(t
    test_gpu_pick test_kernels_nvfp4_format test_model_block test_model_modulation
    test_model_nvfp4_cache test_model_pdd test_model_pih3_adapter test_model_reuse
    test_plan_make test_vae_image test_vae_image_decode)
    if(TARGET ${t})
      target_link_libraries(${t} PRIVATE h3_engine)
    endif()
  endforeach()
  foreach(t test_lora_kohya test_nvfp4_parity test_kernels_embed test_kernels_embed_golden)
    if(TARGET ${t})
      target_link_libraries(${t} PRIVATE h3_dit)
    endif()
  endforeach()
  if(TARGET test_kernels_hessian_gptq)
    target_link_libraries(test_kernels_hessian_gptq PRIVATE h3_dit)
  endif()
  if(TARGET test_kernels_roofline)
    target_link_libraries(test_kernels_roofline PRIVATE h3_video_vae h3_qwen3vl)
  endif()
  if(TARGET test_model_pdd)
    target_link_libraries(test_model_pdd PRIVATE h3_qwen3vl)
  endif()
  if(TARGET test_kernels_w4a4_c)
    target_link_libraries(test_kernels_w4a4_c PRIVATE tela_w4a4)
  endif()
  if(TARGET test_engine_options)
    add_dependencies(test_engine_options h3-cli)
  endif()
endif()
