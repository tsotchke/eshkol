# ADR-0067 Phase 1: Genuinely LLVM-Free Portable Compiler, HIR, ESKB & Hosted VM Build
#
# Enabled when -DESHKOL_ENABLE_LLVM=OFF. Neither llvm-config nor any LLVM
# headers or libraries are searched, included, or linked.

message(STATUS "=== PORTABLE LLVM-FREE BUILD MODE (ADR-0067 Phase 1) ===")
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)

enable_testing()

# Generate installed stdlib module manifest (zero LLVM)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
execute_process(
    COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/scripts/generate_stdlib_modules.py"
    OUTPUT_VARIABLE ESHKOL_STDLIB_MODULES
    RESULT_VARIABLE _portable_modules_status
)
if(NOT _portable_modules_status EQUAL 0)
    message(FATAL_ERROR "Could not generate stdlib_modules.inc for portable build")
endif()
configure_file(cmake/stdlib_modules.inc.in
    "${ESHKOL_GENERATED_INCLUDE_DIR}/eshkol/stdlib_modules.inc" @ONLY)

# Core portable frontend + type system + Typed HIR + ESKB lowerer + embedded CLI docs
file(GLOB ESHKOL_PORTABLE_FRONTEND_SRCS "${CMAKE_CURRENT_SOURCE_DIR}/lib/frontend/*.cpp")
list(FILTER ESHKOL_PORTABLE_FRONTEND_SRCS EXCLUDE REGEX "incremental_plan_host\\.cpp$")
list(FILTER ESHKOL_PORTABLE_FRONTEND_SRCS EXCLUDE REGEX "scalar_lowering_host\\.cpp$")

file(GLOB ESHKOL_PORTABLE_TYPES_SRCS
    "${CMAKE_CURRENT_SOURCE_DIR}/lib/types/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/lib/types/cubical/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/lib/types/smt/*.cpp")

file(GLOB ESHKOL_PORTABLE_HIR_SRCS "${CMAKE_CURRENT_SOURCE_DIR}/lib/hir/*.cpp")
list(FILTER ESHKOL_PORTABLE_HIR_SRCS EXCLUDE REGEX "hir_lower_llvm\\.cpp$")

file(GLOB ESHKOL_PORTABLE_MIR_SRCS "${CMAKE_CURRENT_SOURCE_DIR}/lib/mir/*.cpp")

# Pure C/C++ portable runtime (zero LLVM)
set(ESHKOL_PORTABLE_RUNTIME_SRCS
    lib/core/abi_fingerprint.c
    lib/core/layout_registry.c
    lib/core/escape_ledger.c
    lib/core/residence.c
    lib/core/ring_carrier.c
    lib/core/ring_carrier_tagged.cpp
    lib/core/tensor_view.c
    lib/core/kernels/kernels_ml_ops.c
    lib/core/reader_limits.c
    lib/core/ad_tape_builtins.c
    lib/core/bignum.cpp
    lib/core/bignum_io.cpp
    lib/core/bignum_bitwise.cpp
    lib/core/complex_math.cpp
    lib/core/rational.cpp
    lib/core/i128_runtime.cpp
    lib/core/runtime.cpp
    lib/core/runtime_arena_core.cpp
    lib/core/runtime_autodiff.cpp
    lib/core/runtime_bytevector.cpp
    lib/core/runtime_closure_alloc.cpp
    lib/core/runtime_closure_reflection.cpp
    lib/core/runtime_continuations.cpp
    lib/core/runtime_deep_equal.cpp
    lib/core/runtime_math_compat.c
    lib/core/runtime_hash_table.cpp
    lib/core/table_hash.cpp
    lib/core/runtime_list_helpers.cpp
    lib/core/linear_solve.cpp
    lib/core/linear_solve_portable.c
    lib/core/memory_abi_v2.cpp
    lib/core/runtime_object_alloc.cpp
    lib/core/runtime_regions.cpp
    lib/core/runtime_regions_evacuation.cpp
    lib/core/runtime_regions_handles.cpp
    lib/core/runtime_regions_resident.cpp
    lib/core/runtime_shared_memory.cpp
    lib/core/runtime_string.cpp
    lib/core/unicode.cpp
    lib/core/runtime_tagged_cons.cpp
    lib/core/runtime_tail_transfer.cpp
    lib/core/runtime_taylor.c
    lib/core/runtime_tensor_alloc.cpp
    lib/core/runtime_tensor_dtype.cpp
    lib/core/runtime_tensor_quant.cpp
    lib/core/runtime_tensor_index.cpp
    lib/core/runtime_tensor_fill.cpp
    lib/core/runtime_tensor_math.cpp
    lib/core/runtime_exact_tensor.cpp
    lib/core/tensor_validation.cpp
    lib/core/runtime_vector_mutation.cpp
    lib/core/tensor_cross_entropy.c
    lib/core/doc_query.cpp
    lib/core/config.cpp
    lib/core/logger.cpp
    lib/core/platform_runtime.cpp
    lib/core/platform_runtime_exec.cpp
    lib/core/resource_limits.cpp
    lib/core/runtime_handle.cpp
    lib/core/runtime_arena_diagnostics_hosted.cpp
    lib/core/runtime_arena_sync_hosted.cpp
    lib/core/runtime_display_hosted.cpp
    lib/core/runtime_errors_hosted.cpp
    lib/core/runtime_exceptions_hosted.cpp
    lib/core/runtime_exports_hosted.cpp
    lib/core/capability_policy.cpp
    lib/core/runtime_lifecycle_hosted.cpp
    lib/core/runtime_operations_hosted.cpp
    lib/core/runtime_parameters_hosted.cpp
    lib/core/runtime_language_coverage_hosted.cpp
    lib/core/runtime_reader_hosted.cpp
    lib/core/runtime_shutdown_hooks_hosted.cpp
    lib/core/runtime_signals_hosted.cpp
    lib/core/runtime_stack_hosted.cpp
    lib/core/runtime_coroutines_hosted.cpp
    lib/core/linear_solve_hosted.cpp
    lib/core/runtime_string_ports_hosted.cpp
    lib/core/system_builtins.c
    lib/core/system_builtins_net_data.c
    lib/core/event_loop.c
    lib/core/http_event_server.c
    lib/core/collectives.c
    lib/core/ast.cpp
    lib/core/crypto_primitives.c
    lib/core/gensym_sequence.cpp
    lib/core/introspection.cpp
    lib/core/logic.cpp
    lib/core/model_io_atomic.c
    lib/core/onnx_export.c
    lib/core/resident_cognition.cpp
    lib/core/runtime_gensym.cpp
    lib/core/runtime_type_name.cpp
    lib/core/sexp_to_ast.cpp
    lib/core/symbol_intern.cpp
    lib/core/image_io.c
    lib/core/image_bmp.cpp
    lib/core/image_jpeg_decode.cpp
    lib/core/image_jpeg_encode.cpp
    lib/core/image_png.cpp
    lib/core/image_webp.cpp
    lib/core/image_zlib.cpp
    lib/core/prng.cpp
    lib/core/inference.cpp
    lib/core/workspace.cpp
    lib/quantum/quantum_rng.c
    lib/quantum/quantum_rng_wrapper.c
    lib/backend/thread_pool.cpp
)
if(APPLE)
    list(APPEND ESHKOL_PORTABLE_RUNTIME_SRCS lib/core/event_loop_kqueue.c)
elseif(UNIX)
    list(APPEND ESHKOL_PORTABLE_RUNTIME_SRCS lib/core/event_loop_epoll.c)
else()
    list(APPEND ESHKOL_PORTABLE_RUNTIME_SRCS lib/core/event_loop_poll.c)
endif()
set_source_files_properties(lib/core/image_io.c PROPERTIES LANGUAGE CXX)

add_library(eshkol-portable-core STATIC
    ${ESHKOL_PORTABLE_FRONTEND_SRCS}
    ${ESHKOL_PORTABLE_TYPES_SRCS}
    ${ESHKOL_PORTABLE_HIR_SRCS}
    ${ESHKOL_PORTABLE_MIR_SRCS}
    ${ESHKOL_PORTABLE_RUNTIME_SRCS}
)
target_include_directories(eshkol-portable-core PUBLIC
    "${ESHKOL_GENERATED_INCLUDE_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}/inc"
)
target_compile_definitions(eshkol-portable-core PUBLIC
    ESHKOL_VER="${ESHKOL_RELEASE_VERSION}"
    ESHKOL_MEMORY_ABI_V2_ENABLED=1
    ESHKOL_LLVM_FREE_BUILD=1
)
if(UNIX AND NOT APPLE)
    find_package(OpenSSL QUIET)
    if(OpenSSL_FOUND)
        target_link_libraries(eshkol-portable-core PUBLIC m pthread dl OpenSSL::Crypto)
    else()
        target_link_libraries(eshkol-portable-core PUBLIC m pthread dl crypto)
    endif()
elseif(APPLE)
    target_link_libraries(eshkol-portable-core PUBLIC m pthread "-framework Security")
elseif(WIN32)
    target_link_libraries(eshkol-portable-core PUBLIC ws2_32 bcrypt)
endif()

# Hosted production bytecode VM (100% C11, zero LLVM)
add_library(eshkol-vm-static STATIC
    "${CMAKE_CURRENT_SOURCE_DIR}/lib/backend/eshkol_vm.c"
)
set_target_properties(eshkol-vm-static PROPERTIES
    OUTPUT_NAME "eshkol-vm"
    POSITION_INDEPENDENT_CODE ON
    C_STANDARD 11
    C_STANDARD_REQUIRED ON
)
target_compile_definitions(eshkol-vm-static PRIVATE
    ESHKOL_VM_LIBRARY_MODE
    ESHKOL_MEMORY_ABI_V2_ENABLED=1
    ESHKOL_VM_MAX_HEAP=65536
    ESHKOL_VM_MAX_STACK=262144
    ESHKOL_VM_MAX_FRAMES=256
    ESHKOL_VM_MAX_FRAME_CEILING=65536
    ESHKOL_VM_MAX_CONSTS=4096
    ESHKOL_VM_MAX_CODE=1000000
)
target_include_directories(eshkol-vm-static PUBLIC
    "${ESHKOL_GENERATED_INCLUDE_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}/inc"
)
target_link_libraries(eshkol-vm-static PUBLIC eshkol-portable-core)

# Standalone production bytecode VM executable (zero LLVM)
add_executable(eshkol-vm-standalone
    "${CMAKE_CURRENT_SOURCE_DIR}/lib/backend/eshkol_vm.c"
)
set_target_properties(eshkol-vm-standalone PROPERTIES
    C_STANDARD 11
    C_STANDARD_REQUIRED ON
)
target_compile_definitions(eshkol-vm-standalone PRIVATE
    ESHKOL_MEMORY_ABI_V2_ENABLED=1
    ESHKOL_VM_MAX_HEAP=65536
    ESHKOL_VM_MAX_STACK=262144
    ESHKOL_VM_MAX_FRAMES=256
    ESHKOL_VM_MAX_FRAME_CEILING=65536
    ESHKOL_VM_MAX_CONSTS=4096
    ESHKOL_VM_MAX_CODE=1000000
)
target_include_directories(eshkol-vm-standalone PRIVATE
    "${ESHKOL_GENERATED_INCLUDE_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}/inc"
)
target_link_libraries(eshkol-vm-standalone PRIVATE eshkol-portable-core)

# Portable zero-LLVM CLI driver (introspective docs + HIR->ESKB + production VM)
add_executable(eshkol-portable
    "${CMAKE_CURRENT_SOURCE_DIR}/exe/eshkol-portable.cpp"
)
target_compile_definitions(eshkol-portable PRIVATE
    ESHKOL_SOURCE_INC_DIR="${CMAKE_CURRENT_SOURCE_DIR}/inc"
)
target_link_libraries(eshkol-portable PRIVATE eshkol-vm-static)

# Phase 1 verification test: real Eshkol source -> Typed HIR -> ESKB -> production VM (zero LLVM)
add_executable(hir_portable_nollvm_test
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/hir/hir_portable_nollvm_test.cpp"
)
target_link_libraries(hir_portable_nollvm_test PRIVATE eshkol-vm-static)
add_test(NAME hir_portable_nollvm_test COMMAND hir_portable_nollvm_test)
set_tests_properties(hir_portable_nollvm_test PROPERTIES
    TIMEOUT 60
    PASS_REGULAR_EXPRESSION "PASS: hir_portable_nollvm_test"
)

# Phase 2 + Phase 4 verification test: Executable MIR + Portable ISO C11 AOT (zero LLVM)
add_executable(mir_c11_differential_test
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/mir/mir_c11_differential_test.cpp"
)
target_compile_definitions(mir_c11_differential_test PRIVATE
    ESHKOL_SOURCE_INC_DIR="${CMAKE_CURRENT_SOURCE_DIR}/inc"
)
target_link_libraries(mir_c11_differential_test PRIVATE eshkol-vm-static)
add_test(NAME mir_c11_differential_test COMMAND mir_c11_differential_test)
set_tests_properties(mir_c11_differential_test PROPERTIES
    TIMEOUT 120
    PASS_REGULAR_EXPRESSION "PASS: mir_c11_differential_test"
)
