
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
    core/src/inspector/inspector.c
    core/src/inspector/quantization.c
    core/src/output/json_writer.c
    core/src/output/terminal.c
)

target_include_directories(pfcl-inspect PRIVATE
    core/include
)

target_compile_options(pfcl-inspect PRIVATE
    $<$<C_COMPILER_ID:GNU,Clang>:-Wall -Wextra -Wpedantic -Wconversion -Wshadow>
    $<$<C_COMPILER_ID:MSVC>:/W4>
)

target_link_libraries(pfcl-inspect PRIVATE
    ggml
)

# PFCL-owned hash CLI using llama.cpp's pinned GGUF and hash libraries.
add_executable(pfcl-hash
    core/src/hash/main.cpp
)

target_link_libraries(pfcl-hash PRIVATE
    vendor::hash
    ggml
    ${CMAKE_THREAD_LIBS_INIT}
)
target_compile_features(pfcl-hash PRIVATE cxx_std_17)
target_compile_options(pfcl-hash PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang>:-Wall -Wextra -Wpedantic -Wconversion -Wshadow>
    $<$<CXX_COMPILER_ID:MSVC>:/W4>
)

option(PFCL_SANITIZERS "Build PFCL targets with address and undefined behavior sanitizers" OFF)
if(PFCL_SANITIZERS AND CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(pfcl-inspect PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
    target_link_options(pfcl-inspect PRIVATE -fsanitize=address,undefined)
    target_compile_options(pfcl-hash PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
    target_link_options(pfcl-hash PRIVATE -fsanitize=address,undefined)
endif()

include(CTest)
if(BUILD_TESTING)
    add_executable(pfcl-gguf-fixture tests/gguf_fixture.cpp)
    target_link_libraries(pfcl-gguf-fixture PRIVATE ggml)

    add_executable(pfcl-inspector-unit
        tests/unit_inspector.c
        core/src/inspector/inspector.c
        core/src/inspector/quantization.c
        core/src/output/json_writer.c
        core/src/output/terminal.c
    )
    target_include_directories(pfcl-inspector-unit PRIVATE core/include)
    target_link_libraries(pfcl-inspector-unit PRIVATE ggml)

    add_test(NAME inspector-unit COMMAND pfcl-inspector-unit)
    add_test(NAME gguf-fixture
        COMMAND pfcl-gguf-fixture "${CMAKE_CURRENT_BINARY_DIR}/pfcl-test.gguf")
    set_tests_properties(gguf-fixture PROPERTIES FIXTURES_SETUP PFCL_GGUF)
    add_test(NAME gguf-fixture-metadata
        COMMAND pfcl-gguf-fixture "${CMAKE_CURRENT_BINARY_DIR}/pfcl-test-metadata.gguf"
            --metadata-variant)
    set_tests_properties(gguf-fixture-metadata PROPERTIES FIXTURES_SETUP PFCL_GGUF)
    add_test(NAME hash-sha256
        COMMAND pfcl-hash --sha256 "${CMAKE_CURRENT_BINARY_DIR}/pfcl-test.gguf")
    set_tests_properties(hash-sha256 PROPERTIES FIXTURES_REQUIRED PFCL_GGUF)
    add_test(NAME hash-json
        COMMAND pfcl-hash "${CMAKE_CURRENT_BINARY_DIR}/pfcl-test.gguf" --sha256
            --outfile "${CMAKE_CURRENT_BINARY_DIR}/pfcl-hash.json")
    set_tests_properties(hash-json PROPERTIES FIXTURES_REQUIRED PFCL_GGUF FIXTURES_SETUP PFCL_HASH_JSON)
    add_test(NAME hash-json-verify
        COMMAND ${CMAKE_COMMAND}
            -DJSON_FILE=${CMAKE_CURRENT_BINARY_DIR}/pfcl-hash.json
            -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/verify_hash_json.cmake)
    set_tests_properties(hash-json-verify PROPERTIES FIXTURES_REQUIRED PFCL_HASH_JSON)
    add_test(NAME hash-metadata-identity
        COMMAND ${CMAKE_COMMAND}
            -DHASH_TOOL=$<TARGET_FILE:pfcl-hash>
            -DINSPECTOR=$<TARGET_FILE:pfcl-inspect>
            -DMODEL_A=${CMAKE_CURRENT_BINARY_DIR}/pfcl-test.gguf
            -DMODEL_B=${CMAKE_CURRENT_BINARY_DIR}/pfcl-test-metadata.gguf
            -DHASH_A=${CMAKE_CURRENT_BINARY_DIR}/pfcl-hash-baseline.json
            -DHASH_B=${CMAKE_CURRENT_BINARY_DIR}/pfcl-hash-metadata.json
            -DINSPECT_A=${CMAKE_CURRENT_BINARY_DIR}/pfcl-inspect-baseline.json
            -DINSPECT_B=${CMAKE_CURRENT_BINARY_DIR}/pfcl-inspect-metadata.json
            -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/verify_hash_metadata_identity.cmake)
    set_tests_properties(hash-metadata-identity PROPERTIES FIXTURES_REQUIRED PFCL_GGUF)
    add_test(NAME inspector-json
        COMMAND pfcl-inspect "${CMAKE_CURRENT_BINARY_DIR}/pfcl-test.gguf"
            --format json --tensors --tokenizer --template --capabilities
            --outfile "${CMAKE_CURRENT_BINARY_DIR}/pfcl-test.json")
    set_tests_properties(inspector-json PROPERTIES FIXTURES_REQUIRED PFCL_GGUF FIXTURES_SETUP PFCL_JSON)
    add_test(NAME inspector-json-verify
        COMMAND ${CMAKE_COMMAND}
            -DJSON_FILE=${CMAKE_CURRENT_BINARY_DIR}/pfcl-test.json
            -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/verify_json.cmake)
    set_tests_properties(inspector-json-verify PROPERTIES FIXTURES_REQUIRED PFCL_JSON)
    add_test(NAME inspector-invalid
        COMMAND ${CMAKE_COMMAND}
            -DINSPECTOR=$<TARGET_FILE:pfcl-inspect>
            -DINPUT_FILE=${CMAKE_CURRENT_BINARY_DIR}/invalid.gguf
            -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/invalid_input.cmake)
    add_test(NAME inspector-empty-cli COMMAND pfcl-inspect --definitely-invalid)
    set_tests_properties(inspector-empty-cli PROPERTIES WILL_FAIL TRUE)

    if(DEFINED ENV{PFCL_MODEL})
        add_test(NAME inspector-user-model
            COMMAND pfcl-inspect "$ENV{PFCL_MODEL}" --format json
            --outfile "${CMAKE_CURRENT_BINARY_DIR}/pfcl-user-model.json")
    endif()
endif()

# Inference runner (added when its implementation is present).
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/core/src/runner/main.c")
    add_executable(pfcl-run
        core/src/runner/main.c
        core/src/runner/model.c
        core/src/runner/generation.c
    )
    target_include_directories(pfcl-run PRIVATE core/include)
    target_link_libraries(pfcl-run PRIVATE llama)
endif()

