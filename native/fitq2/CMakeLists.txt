# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright 2026 Say-A Contributors

cmake_minimum_required(VERSION 3.27)

set(SAY_A_BACKEND "CUDA" CACHE STRING "GPU backend (CUDA or HIP)")
set_property(CACHE SAY_A_BACKEND PROPERTY STRINGS CUDA HIP)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")

if(SAY_A_BACKEND STREQUAL "CUDA")
    include(CudaArchitectures)
    say_a_prepare_cuda_architectures_pre_project()
    project(SayAFitq2 VERSION 1.0.0 LANGUAGES C CXX CUDA)
    say_a_configure_cuda_architectures()
elseif(SAY_A_BACKEND STREQUAL "HIP")
    if(CMAKE_VERSION VERSION_LESS 3.28)
        message(FATAL_ERROR "Say-A FITQ 2.0 HIP builds require CMake >= 3.28 (got ${CMAKE_VERSION}).")
    endif()
    if(NOT DEFINED CMAKE_HIP_ARCHITECTURES AND NOT DEFINED ENV{HIP_ARCHITECTURES})
        set(CMAKE_HIP_ARCHITECTURES "gfx1100"
            CACHE STRING "Target AMD HIP GPU architectures (e.g. gfx1030;gfx1100;gfx1101;gfx1102;gfx1200;gfx1201;gfx90a;gfx942)")
    endif()
    project(SayAFitq2 VERSION 1.0.0 LANGUAGES C CXX HIP)
    if(NOT CMAKE_HIP_PLATFORM STREQUAL "amd")
        message(FATAL_ERROR "Say-A FITQ 2.0 HIP backend requires CMAKE_HIP_PLATFORM=amd (got '${CMAKE_HIP_PLATFORM}').")
    endif()
else()
    message(FATAL_ERROR "Unsupported SAY_A_BACKEND='${SAY_A_BACKEND}' (expected CUDA or HIP).")
endif()

if(NOT CMAKE_SIZEOF_VOID_P EQUAL 8)
    message(FATAL_ERROR "Say-A FITQ 2.0 requires a 64-bit target architecture.")
endif()

include(CTest)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(SAY_A_BACKEND STREQUAL "CUDA")
    set(CMAKE_CUDA_STANDARD 20)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    set(CMAKE_CUDA_EXTENSIONS OFF)
    set(CMAKE_CUDA_RUNTIME_LIBRARY Static)
else()
    set(CMAKE_HIP_STANDARD 20)
    set(CMAKE_HIP_STANDARD_REQUIRED ON)
    set(CMAKE_HIP_EXTENSIONS OFF)
endif()

if(MSVC)
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
    add_compile_options(
        $<$<COMPILE_LANGUAGE:C,CXX>:/utf-8>
        $<$<COMPILE_LANGUAGE:C,CXX>:/W3>
        $<$<COMPILE_LANGUAGE:C,CXX>:/wd4100>
        $<$<COMPILE_LANGUAGE:C,CXX>:/wd4127>
        $<$<COMPILE_LANGUAGE:C,CXX>:/wd4267>
        $<$<COMPILE_LANGUAGE:C,CXX>:/wd4996>
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/wd4100>
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/wd4267>
    )
    add_link_options($<$<CONFIG:Release>:/Brepro>)
endif()

if(SAY_A_BACKEND STREQUAL "CUDA")
    if(CMAKE_CUDA_ARCHITECTURES MATCHES "(^|;)(100|120)(-real|-virtual)?(;|$)")
        find_package(CUDAToolkit 12.8 REQUIRED)
    else()
        find_package(CUDAToolkit 12.0 REQUIRED)
    endif()
else()
    find_package(hip CONFIG REQUIRED)
endif()

set(SAY_A_FITQ2_KERNEL_DIR "${CMAKE_CURRENT_SOURCE_DIR}/kernels")

add_library(yyjson STATIC
    third_party/yyjson/yyjson.c
)
target_include_directories(yyjson PUBLIC
    third_party/yyjson
)

add_library(utf8proc STATIC
    third_party/utf8proc/utf8proc.c
)
target_compile_definitions(utf8proc PUBLIC UTF8PROC_STATIC)
target_include_directories(utf8proc PUBLIC
    third_party/utf8proc
)

add_library(llama_tokenizer STATIC
    third_party/llama_tokenizer/unicode.cpp
    third_party/llama_tokenizer/unicode-data.cpp
    third_party/llama_tokenizer/bpe-core.cpp
)
target_include_directories(llama_tokenizer PUBLIC
    third_party/llama_tokenizer
)

set(SAY_A_GPU_RUNTIME_SOURCES
    cuda/fitq2_launch.cu
    cuda/ops_gemm.cu
    cuda/ops_layer_norm_attn.cu
    cuda/ops_layer_gdn.cu
    cuda/ops_layer_decode.cu
)

set(SAY_A_CODEC_GPU_SOURCES
    cuda/codec_cuda.cu
)

if(SAY_A_BACKEND STREQUAL "HIP")
    set_source_files_properties(${SAY_A_GPU_RUNTIME_SOURCES} ${SAY_A_CODEC_GPU_SOURCES} PROPERTIES LANGUAGE HIP)
endif()

# Layer 1: GPU Runtime (CUDA / HIP device management + FITQ 2.0 & transformer kernels)
add_library(say_a_gpu_runtime STATIC
    ${SAY_A_GPU_RUNTIME_SOURCES}
    src/cuda_utils.cpp
)
target_include_directories(say_a_gpu_runtime
    PUBLIC
        include
    PRIVATE
        "${SAY_A_FITQ2_KERNEL_DIR}"
)
if(SAY_A_BACKEND STREQUAL "CUDA")
    set_source_files_properties(src/cuda_utils.cpp PROPERTIES
        COMPILE_DEFINITIONS "SAY_A_CUDA_MIN_CC=${SAY_A_CUDA_MIN_CC};SAY_A_CUDA_REAL=${SAY_A_CUDA_REAL_CSV};SAY_A_CUDA_PTX=${SAY_A_CUDA_PTX_CSV}"
    )
    set_target_properties(say_a_gpu_runtime PROPERTIES
        CUDA_RUNTIME_LIBRARY Static
        CUDA_SEPARABLE_COMPILATION OFF
    )
    target_link_libraries(say_a_gpu_runtime PUBLIC CUDA::cudart_static)
else()
    target_compile_definitions(say_a_gpu_runtime PUBLIC SAY_A_USE_HIP=1)
    target_compile_options(say_a_gpu_runtime PRIVATE
        $<$<COMPILE_LANGUAGE:HIP>:-fno-fast-math>
        $<$<COMPILE_LANGUAGE:HIP>:-ffp-contract=off>
    )
    target_link_libraries(say_a_gpu_runtime PUBLIC hip::host)
endif()
if(WIN32)
    target_link_libraries(say_a_gpu_runtime PUBLIC dxgi psapi)
else()
    target_link_libraries(say_a_gpu_runtime PUBLIC ${CMAKE_DL_LIBS})
endif()

# Layer 2a: Audio Codec & Binary I/O (Modded-DAC CPU/GPU codec, WAV, Safetensors)
add_library(say_a_codec STATIC
    ${SAY_A_CODEC_GPU_SOURCES}
    src/safetensors.cpp
    src/wav.cpp
    src/codec_gpu.cpp
    src/codec_cpu.cpp
    src/codec.cpp
)
target_include_directories(say_a_codec
    PUBLIC
        include
    PRIVATE
        third_party/yyjson
)
target_link_libraries(say_a_codec
    PUBLIC
        say_a_gpu_runtime
    PRIVATE
        yyjson
)
if(SAY_A_BACKEND STREQUAL "CUDA")
    set_target_properties(say_a_codec PROPERTIES
        CUDA_RUNTIME_LIBRARY Static
        CUDA_SEPARABLE_COMPILATION OFF
    )
else()
    target_compile_options(say_a_codec PRIVATE
        $<$<COMPILE_LANGUAGE:HIP>:-fno-fast-math>
        $<$<COMPILE_LANGUAGE:HIP>:-ffp-contract=off>
    )
endif()

# Layer 2b: FITQ 2.0 TTS Engine (manifest, config, tokenizer, prompt, VRAM planner, loader, engine)
add_library(say_a_engine STATIC
    src/manifest.cpp
    src/config.cpp
    src/tokenizer.cpp
    src/prompt.cpp
    src/planner.cpp
    src/model_loader.cpp
    src/engine.cpp
    src/engine_blocks.cpp
    src/engine_moe.cpp
    src/engine_generate.cpp
)
target_include_directories(say_a_engine
    PUBLIC
        include
    PRIVATE
        third_party/yyjson
        "${SAY_A_FITQ2_KERNEL_DIR}"
)
target_link_libraries(say_a_engine
    PUBLIC
        say_a_gpu_runtime
        say_a_codec
    PRIVATE
        yyjson
        utf8proc
        llama_tokenizer
)
if(WIN32)
    target_link_libraries(say_a_engine PUBLIC psapi)
endif()

# Embeddable TTS Runtime umbrella (zero HTTP / socket / Web UI dependencies)
add_library(fitq2_core INTERFACE)
target_link_libraries(fitq2_core
    INTERFACE
        say_a_engine
        say_a_codec
        say_a_gpu_runtime
)

# Layer 3: HTTP/1.1 Server, Built-in Web Console (Vite singlefile), REST / OpenAI / Batch API
set(SAY_A_STUDIO_DIST_HTML "${CMAKE_CURRENT_SOURCE_DIR}/web/studio/dist/index.html")
if(NOT EXISTS "${SAY_A_STUDIO_DIST_HTML}")
    message(FATAL_ERROR
        "Missing built Web Console bundle: ${SAY_A_STUDIO_DIST_HTML}\n"
        "Build it first with:\n"
        "  cd ${CMAKE_CURRENT_SOURCE_DIR}/web/studio && npm ci && npm run build"
    )
endif()

set(SAY_A_WEB_ASSETS_HEADER "${CMAKE_CURRENT_BINARY_DIR}/generated/web_assets.h")
add_custom_command(
    OUTPUT "${SAY_A_WEB_ASSETS_HEADER}"
    COMMAND "${CMAKE_COMMAND}"
        "-DSTUDIO_HTML=${SAY_A_STUDIO_DIST_HTML}"
        "-DDOCS_HTML=${CMAKE_CURRENT_SOURCE_DIR}/web/docs.html"
        "-DOPENAPI_JSON=${CMAKE_CURRENT_SOURCE_DIR}/web/openapi.json"
        "-DOUT_HEADER=${SAY_A_WEB_ASSETS_HEADER}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/EmbedWebAssets.cmake"
    DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/cmake/EmbedWebAssets.cmake"
        "${SAY_A_STUDIO_DIST_HTML}"
        "${CMAKE_CURRENT_SOURCE_DIR}/web/docs.html"
        "${CMAKE_CURRENT_SOURCE_DIR}/web/openapi.json"
    COMMENT "Embedding built Web Console, Docs, and OpenAPI assets into generated/web_assets.h"
    VERBATIM
)

add_library(say_a_server STATIC
    "${SAY_A_WEB_ASSETS_HEADER}"
    src/server/server_assets.cpp
    src/server/server_http.cpp
    src/server/server_security.cpp
    src/server/server_tunnel.cpp
    src/server/server_media.cpp
    src/server/server_request.cpp
    src/server/server_synthesis.cpp
    src/server/server_stream.cpp
    src/server/server_routes.cpp
    src/server/server.cpp
)
target_include_directories(say_a_server
    PUBLIC
        include
    PRIVATE
        src/server
        "${CMAKE_CURRENT_BINARY_DIR}/generated"
        third_party/yyjson
)
target_compile_definitions(say_a_server PRIVATE SAY_A_VERSION_STR="${PROJECT_VERSION}")
target_link_libraries(say_a_server
    PUBLIC
        fitq2_core
    PRIVATE
        yyjson
)
if(WIN32)
    target_link_libraries(say_a_server PUBLIC ws2_32)
endif()

function(say_a_configure_gpu_target target_name)
    if(SAY_A_BACKEND STREQUAL "CUDA")
        set_target_properties(${target_name} PROPERTIES CUDA_RUNTIME_LIBRARY Static)
    endif()
endfunction()

# Layer 4: CLI Executable
add_executable(say-a
    src/main.cpp
)
target_compile_definitions(say-a PRIVATE SAY_A_VERSION_STR="${PROJECT_VERSION}")
say_a_configure_gpu_target(say-a)
if(WIN32)
    target_sources(say-a PRIVATE
        resources/version.rc
        resources/app.manifest
    )
endif()
target_link_libraries(say-a PRIVATE say_a_server fitq2_core)

include(Install)

if(BUILD_TESTING)
    add_executable(fitq2_m0_tests
        tests/test_m0_kernels_and_loader.cpp
    )
    say_a_configure_gpu_target(fitq2_m0_tests)
    if(WIN32)
        target_sources(fitq2_m0_tests PRIVATE resources/app.manifest)
    endif()
    target_include_directories(fitq2_m0_tests PRIVATE
        include
        "${SAY_A_FITQ2_KERNEL_DIR}"
    )
    target_link_libraries(fitq2_m0_tests PRIVATE fitq2_core)
    add_test(NAME fitq2_m0_tests COMMAND fitq2_m0_tests)
    set_tests_properties(fitq2_m0_tests PROPERTIES TIMEOUT 120)

    add_executable(fitq2_m1_tokenizer_tests
        tests/test_m1_tokenizer_parity.cpp
    )
    say_a_configure_gpu_target(fitq2_m1_tokenizer_tests)
    if(WIN32)
        target_sources(fitq2_m1_tokenizer_tests PRIVATE resources/app.manifest)
    endif()
    target_include_directories(fitq2_m1_tokenizer_tests PRIVATE
        include
        third_party/yyjson
    )
    target_link_libraries(fitq2_m1_tokenizer_tests PRIVATE fitq2_core yyjson)
    add_test(NAME fitq2_m1_tokenizer_tests COMMAND fitq2_m1_tokenizer_tests)
    set_tests_properties(fitq2_m1_tokenizer_tests PROPERTIES TIMEOUT 120)

    add_executable(fitq2_m1_ops_tests
        tests/test_m1_ops_parity.cpp
    )
    say_a_configure_gpu_target(fitq2_m1_ops_tests)
    if(WIN32)
        target_sources(fitq2_m1_ops_tests PRIVATE resources/app.manifest)
    endif()
    target_include_directories(fitq2_m1_ops_tests PRIVATE
        include
        "${SAY_A_FITQ2_KERNEL_DIR}"
    )
    target_link_libraries(fitq2_m1_ops_tests PRIVATE fitq2_core)
    add_test(NAME fitq2_m1_ops_tests COMMAND fitq2_m1_ops_tests)
    set_tests_properties(fitq2_m1_ops_tests PROPERTIES TIMEOUT 180)

    add_executable(fitq2_m2_engine_tests
        tests/test_m2_engine_bench_and_kl.cpp
    )
    say_a_configure_gpu_target(fitq2_m2_engine_tests)
    if(WIN32)
        target_sources(fitq2_m2_engine_tests PRIVATE resources/app.manifest)
    endif()
    target_include_directories(fitq2_m2_engine_tests PRIVATE include)
    target_link_libraries(fitq2_m2_engine_tests PRIVATE fitq2_core)
    add_test(NAME fitq2_m2_engine_tests COMMAND fitq2_m2_engine_tests)
    set_tests_properties(fitq2_m2_engine_tests PROPERTIES TIMEOUT 300)

    add_executable(fitq2_m3_codec_tests
        tests/test_m3_codec_parity.cpp
    )
    say_a_configure_gpu_target(fitq2_m3_codec_tests)
    if(WIN32)
        target_sources(fitq2_m3_codec_tests PRIVATE resources/app.manifest)
    endif()
    target_include_directories(fitq2_m3_codec_tests PRIVATE include)
    target_link_libraries(fitq2_m3_codec_tests PRIVATE fitq2_core)
    add_test(NAME fitq2_m3_codec_tests COMMAND fitq2_m3_codec_tests)
    set_tests_properties(fitq2_m3_codec_tests PROPERTIES TIMEOUT 300)

    add_executable(fitq2_m4_low_vram_tests
        tests/test_m4_low_vram_offload.cpp
    )
    say_a_configure_gpu_target(fitq2_m4_low_vram_tests)
    if(WIN32)
        target_sources(fitq2_m4_low_vram_tests PRIVATE resources/app.manifest)
    endif()
    target_include_directories(fitq2_m4_low_vram_tests PRIVATE include)
    target_link_libraries(fitq2_m4_low_vram_tests PRIVATE fitq2_core)
    add_test(NAME fitq2_m4_low_vram_tests COMMAND fitq2_m4_low_vram_tests)
    set_tests_properties(fitq2_m4_low_vram_tests PROPERTIES TIMEOUT 600)

    add_executable(say_a_server_tests
        tests/test_server_security.cpp
    )
    say_a_configure_gpu_target(say_a_server_tests)
    if(WIN32)
        target_sources(say_a_server_tests PRIVATE resources/app.manifest)
    endif()
    target_include_directories(say_a_server_tests PRIVATE
        include
        src/server
        third_party/yyjson
    )
    target_link_libraries(say_a_server_tests PRIVATE say_a_server fitq2_core yyjson)
    add_test(NAME say_a_server_tests COMMAND say_a_server_tests)
    set_tests_properties(say_a_server_tests PROPERTIES TIMEOUT 120)
endif()
