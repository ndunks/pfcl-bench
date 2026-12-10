
cmake_minimum_required(VERSION 3.20)

project(pfcl-bench
    VERSION 0.1.0
    LANGUAGES C CXX
)

set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Disable unnecessary llama.cpp applications.
set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_APP OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_COMMON OFF CACHE BOOL "" FORCE)

# CPU-only initial configuration.
set(GGML_CUDA OFF CACHE BOOL "" FORCE)
set(GGML_METAL OFF CACHE BOOL "" FORCE)
set(GGML_VULKAN OFF CACHE BOOL "" FORCE)
set(GGML_SYCL OFF CACHE BOOL "" FORCE)

# Include llama.cpp and its GGML dependencies.
add_subdirectory(
    third_party/llama.cpp
    EXCLUDE_FROM_ALL
)

# GGUF inspector.
add_executable(pfcl-inspect
    core/src/inspector/main.c
    core/src/inspector/gguf.c
)

target_include_directories(pfcl-inspect PRIVATE
    core/include
)

target_link_libraries(pfcl-inspect PRIVATE
    ggml
)

# Inference runner.
add_executable(pfcl-run
    core/src/runner/main.c
    core/src/runner/model.c
    core/src/runner/generation.c
)

target_include_directories(pfcl-run PRIVATE
    core/include
)

target_link_libraries(pfcl-run PRIVATE
    llama
)

