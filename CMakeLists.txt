cmake_minimum_required(VERSION 3.22)
project(CPM3ngine VERSION 0.1.0 LANGUAGES C CXX)

option(MINI_TERMINAL_UI "Build the interactive ncurses interface" ON)

if(NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# Leave unused llama.cpp entry points out of the Release binaries.
add_compile_options(
    $<$<CONFIG:Release>:-ffunction-sections>
    $<$<CONFIG:Release>:-fdata-sections>)
add_link_options($<$<CONFIG:Release>:LINKER:--gc-sections>)

# Build only the local llama.cpp library and its built-in CPU backend.
set(BUILD_SHARED_LIBS OFF)
set(LLAMA_USE_SYSTEM_GGML OFF)
set(LLAMA_BUILD_COMMON OFF)
set(LLAMA_BUILD_APP OFF)
set(LLAMA_BUILD_MTMD OFF)
set(GGML_CPU ON)
set(GGML_BACKEND_DL OFF)
set(GGML_CPU_ALL_VARIANTS OFF)
set(GGML_CCACHE OFF)
set(GGML_CPU_KLEIDIAI OFF)
set(GGML_OPENMP OFF)
set(GGML_OPENMP_FETCH OFF)

# ggml-org/llama.cpp 0980447e53de96698b19db261baba9a21d6a3707 (MiniCPM5 MoE)
# Extract the pinned source archive from this checkout.
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
include(FetchContent)
if(POLICY CMP0135)
    cmake_policy(SET CMP0135 NEW)
endif()
find_package(Git REQUIRED)
FetchContent_Declare(llama_cpp
    URL "${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama-minicpm5.tar.gz"
    URL_HASH SHA256=278b18a9e1544e846973d5ec761cb1e9d2c4a89038c28cedb098e313afccab98
    PATCH_COMMAND "${GIT_EXECUTABLE}" apply --no-index "${CMAKE_CURRENT_SOURCE_DIR}/third_party/minicpm5-lazy.patch"
)
FetchContent_MakeAvailable(llama_cpp)
# Existing build trees have already completed FetchContent's patch step.
# Apply decode patches to the pinned sources on both fresh and incremental builds.
if(NOT FETCHCONTENT_SOURCE_DIR_LLAMA_CPP)
    # The hybrid scheduler replaces the original Q6_K row loop. Once it
    # is installed, that part of the base patch no longer reverse-applies.
    execute_process(COMMAND "${GIT_EXECUTABLE}" apply --no-index --reverse --check
        "${CMAKE_CURRENT_SOURCE_DIR}/third_party/minicpm5-hybrid.patch"
        WORKING_DIRECTORY "${llama_cpp_SOURCE_DIR}" RESULT_VARIABLE needs_hybrid ERROR_QUIET)
    set(decode_patches minicpm5-prefetch minicpm5-q8-attention minicpm5-q8-keys minicpm5-q8-k
                       minicpm5-grouped-attention minicpm5-batch)
    if(needs_hybrid)
        list(PREPEND decode_patches minicpm5-q6 minicpm5-hybrid)
    endif()
    foreach(patch_name IN LISTS decode_patches)
        set(decode_patch "${CMAKE_CURRENT_SOURCE_DIR}/third_party/${patch_name}.patch")
        execute_process(COMMAND "${GIT_EXECUTABLE}" apply --no-index --reverse --check "${decode_patch}"
            WORKING_DIRECTORY "${llama_cpp_SOURCE_DIR}" RESULT_VARIABLE needs_patch ERROR_QUIET)
        if(needs_patch)
            execute_process(COMMAND "${GIT_EXECUTABLE}" apply --no-index "${decode_patch}"
                WORKING_DIRECTORY "${llama_cpp_SOURCE_DIR}" COMMAND_ERROR_IS_FATAL ANY)
        endif()
    endforeach()
    set_property(SOURCE "${llama_cpp_SOURCE_DIR}/ggml/src/ggml-cpu/ops.cpp"
        "${llama_cpp_SOURCE_DIR}/ggml/src/ggml-cpu/arch/x86/quants.c"
        TARGET_DIRECTORY ggml-cpu APPEND PROPERTY INCLUDE_DIRECTORIES "${CMAKE_CURRENT_SOURCE_DIR}/src/backend")
endif()
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    # Restrict demand-zero initialization to private KV buffers, never mapped weights.
    target_sources(llama PRIVATE src/backend/kv_clear.c)
    set_property(SOURCE
        "${llama_cpp_SOURCE_DIR}/src/llama-memory.cpp"
        "${llama_cpp_SOURCE_DIR}/src/llama-kv-cache.cpp"
        TARGET_DIRECTORY llama APPEND PROPERTY COMPILE_DEFINITIONS
        ggml_backend_buffer_clear=mini_kv_clear)
    add_executable(CPM3ngine-test-kv EXCLUDE_FROM_ALL tests/kv_clear.c)
    target_link_libraries(CPM3ngine-test-kv PRIVATE llama)
    add_executable(CPM3ngine-test-q8-k EXCLUDE_FROM_ALL tests/q8_k.c)
    target_include_directories(CPM3ngine-test-q8-k PRIVATE "${llama_cpp_SOURCE_DIR}/ggml/src")
    target_link_libraries(CPM3ngine-test-q8-k PRIVATE ggml-cpu ggml-base m)
    add_executable(CPM3ngine-test-attention EXCLUDE_FROM_ALL tests/grouped_attention.c)
    target_include_directories(CPM3ngine-test-attention PRIVATE "${llama_cpp_SOURCE_DIR}/ggml/src")
    target_link_libraries(CPM3ngine-test-attention PRIVATE ggml-cpu ggml-base m)
endif()
add_library(mini-engine STATIC src/engine.c src/backend/minicpm_chat_sampler.c src/backend/minicpm5_draft.c)
if(NOT FETCHCONTENT_SOURCE_DIR_LLAMA_CPP)
    target_compile_definitions(mini-engine PRIVATE MINI_VERIFY_ROUTER)
endif()
target_include_directories(mini-engine PUBLIC src)
target_compile_features(mini-engine PUBLIC c_std_11)
target_compile_options(mini-engine PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(mini-engine PRIVATE llama)
set(mini_chat_target CPM3ngine)
if(MINI_TERMINAL_UI AND CMAKE_SYSTEM_NAME STREQUAL "Linux"
        AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64|aarch64|arm64)$"
        AND CMAKE_SIZEOF_VOID_P EQUAL 8 AND CMAKE_C_COMPILER_ID MATCHES "^(GNU|Clang)$")
    enable_language(ASM)
    add_executable(CPM3ngine src/app/welcome.c src/app/linux_start.S)
    target_compile_features(CPM3ngine PRIVATE c_std_11)
    target_compile_options(CPM3ngine PRIVATE
        "$<$<COMPILE_LANGUAGE:C>:-Wall;-Wextra;-Wpedantic;-Os;-ffreestanding;-fPIE;-fno-stack-protector;-fno-unwind-tables;-fno-asynchronous-unwind-tables>")
    set(mini_welcome_layout "${CMAKE_CURRENT_SOURCE_DIR}/src/app/welcome.ld")
    target_link_options(CPM3ngine PRIVATE -nostdlib -static-pie
        "LINKER:--no-dynamic-linker,-T,${mini_welcome_layout}"
        $<$<CONFIG:Release>:LINKER:--strip-all>)
    set_property(TARGET CPM3ngine APPEND PROPERTY LINK_DEPENDS "${mini_welcome_layout}")
    set(mini_chat_target CPM3ngine-chat)
    add_dependencies(CPM3ngine CPM3ngine-chat)
endif()

add_executable(${mini_chat_target}
    src/app/main.c
    src/app/engine_loader.c
    src/app/model_preference.c
    src/app/terminal_io.c)
target_include_directories(${mini_chat_target} PRIVATE src)
target_compile_features(${mini_chat_target} PRIVATE c_std_11)
target_link_libraries(${mini_chat_target} PRIVATE ${CMAKE_DL_LIBS})
if(MINI_TERMINAL_UI)
    set(CURSES_NEED_WIDE TRUE)
    find_package(Curses REQUIRED)
    find_package(Threads REQUIRED)
    target_sources(${mini_chat_target} PRIVATE src/app/terminal_chat.c)
    target_compile_definitions(${mini_chat_target} PRIVATE MINI_TERMINAL_UI)
    target_include_directories(${mini_chat_target} PRIVATE ${CURSES_INCLUDE_DIRS})
    target_link_libraries(${mini_chat_target} PRIVATE ${CURSES_LIBRARIES} Threads::Threads)
endif()
target_compile_options(${mini_chat_target} PRIVATE -Wall -Wextra -Wpedantic $<$<CONFIG:Release>:-Os>)
target_link_options(${mini_chat_target} PRIVATE $<$<CONFIG:Release>:LINKER:--strip-all>)

add_library(CPM3ngine-engine MODULE src/app/engine_module.c)
target_link_libraries(CPM3ngine-engine PRIVATE mini-engine)
target_link_options(CPM3ngine-engine PRIVATE
    LINKER:--exclude-libs,ALL
    $<$<CONFIG:Release>:LINKER:--strip-all>)
set_target_properties(CPM3ngine-engine PROPERTIES PREFIX "")
add_dependencies(${mini_chat_target} CPM3ngine-engine)

add_executable(CPM3ngine-bench EXCLUDE_FROM_ALL
    src/app/benchmark.c
    src/app/terminal_io.c)
target_compile_options(CPM3ngine-bench PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(CPM3ngine-bench PRIVATE mini-engine)

if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND NOT FETCHCONTENT_SOURCE_DIR_LLAMA_CPP)
    add_executable(CPM3ngine-prepare-draft EXCLUDE_FROM_ALL src/app/prepare_draft.c)
    target_link_libraries(CPM3ngine-prepare-draft PRIVATE llama)
endif()
