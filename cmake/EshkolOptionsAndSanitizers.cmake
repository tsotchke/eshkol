if(ESHKOL_PYTHON_BINDINGS AND UNIX AND NOT APPLE)
    set(CMAKE_POSITION_INDEPENDENT_CODE ON)
endif()

set(ESHKOL_USING_MSVC FALSE)
if(MSVC)
    set(ESHKOL_USING_MSVC TRUE)
endif()

# ── cross-engine floating-point determinism ───────────────────────────────
# Eshkol promises that the native LLVM codegen, the bytecode VM and the
# WebAssembly build of that VM compute the same IEEE-754 binary64 bits for the
# same program (docs/VM_PARITY.md; gated by scripts/run_vm_parity.sh and
# scripts/run_wasm_differential.sh).  Fusing `a * b + c` into a single
# multiply-add is a per-target liberty, not a per-language one: AArch64 and
# x86-64-with-FMA fuse it and round once, while WebAssembly has no scalar f64
# FMA instruction and must round twice.  At the compiler default
# (`-ffp-contract=on`) one and the same C kernel therefore yields different
# bits on different engines — which is exactly how the forward-dual quotient
# rule in the layer-norm AD kernel came to differ by one ulp between native
# and WASM (tests/vm_parity/corpus/551_tensor_transformer_dual.esk).
#
# The parity contract is "evaluate binary64 arithmetic as written", so
# contraction is switched off for every translation unit of the project.  A
# kernel that WANTS a fused, singly-rounded product spells it with an explicit
# `fma()` call, which is contraction-independent and identical on every
# engine.  The WASM build of the VM carries the same flag
# (scripts/run_wasm_differential.sh) so the two sides stay explicit rather
# than accidentally agreeing.
include(CheckCCompilerFlag)
set(ESHKOL_FP_CONTRACT_FLAG "")
if(ESHKOL_USING_MSVC)
    # clang-cl (the only Windows front end Eshkol builds with) takes GCC-style
    # options through the `/clang:` escape hatch.
    check_c_compiler_flag("/clang:-ffp-contract=off" ESHKOL_HAVE_CLANGCL_FP_CONTRACT)
    if(ESHKOL_HAVE_CLANGCL_FP_CONTRACT)
        set(ESHKOL_FP_CONTRACT_FLAG "/clang:-ffp-contract=off")
    endif()
else()
    check_c_compiler_flag("-ffp-contract=off" ESHKOL_HAVE_FP_CONTRACT_OFF)
    if(ESHKOL_HAVE_FP_CONTRACT_OFF)
        set(ESHKOL_FP_CONTRACT_FLAG "-ffp-contract=off")
    endif()
endif()
if(ESHKOL_FP_CONTRACT_FLAG)
    # C and C++ only: nvcc (CUDA) does not accept this spelling and, with
    # -forward-unknown-to-host-compiler, misreads it as an input file. The
    # cross-engine determinism contract covers the native, VM and WASM
    # binary64 paths; GPU kernels keep their own contraction policy.
    add_compile_options("$<$<COMPILE_LANGUAGE:C,CXX>:${ESHKOL_FP_CONTRACT_FLAG}>")
else()
    message(WARNING
        "This compiler does not accept an -ffp-contract=off spelling. Fused "
        "multiply-add contraction stays enabled, and cross-engine binary64 "
        "parity (docs/VM_PARITY.md) is not guaranteed for this build.")
endif()

set(ESHKOL_CLANG_BUILTINS_LIB "")
set(ESHKOL_EXTRA_LINK_LIBS "")
set(ESHKOL_HOST_CXX_COMPILER_EXPLICIT FALSE)
if(DEFINED ESHKOL_HOST_CXX_COMPILER AND NOT "${ESHKOL_HOST_CXX_COMPILER}" STREQUAL "")
    set(ESHKOL_HOST_CXX_COMPILER_EXPLICIT TRUE)
    file(TO_CMAKE_PATH "${ESHKOL_HOST_CXX_COMPILER}" ESHKOL_HOST_CXX_COMPILER)
else()
    set(ESHKOL_HOST_CXX_COMPILER "${CMAKE_CXX_COMPILER}")
endif()
set(ESHKOL_HOST_CXX_COMPILER "${ESHKOL_HOST_CXX_COMPILER}" CACHE FILEPATH
    "C++ compiler driver used by eshkol-run when linking generated programs" FORCE)

if(APPLE AND EXISTS "/usr/bin/c++" AND
   (NOT ESHKOL_HOST_CXX_COMPILER_EXPLICIT OR
    ESHKOL_HOST_CXX_COMPILER MATCHES "/Library/Developer/CommandLineTools/usr/bin/c\\+\\+$"))
    # Generated executable links run outside CMake's full driver context.
    # The CLT-internal c++ path can fail to locate libc++; the xcrun shim
    # preserves Apple's SDK lookup behavior.
    set(ESHKOL_HOST_CXX_COMPILER "/usr/bin/c++" CACHE FILEPATH
        "C++ compiler driver used by eshkol-run when linking generated programs" FORCE)
endif()

if(ESHKOL_USING_MSVC AND CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
    # Visual Studio's ClangCL toolset drives lld-link directly, so compiler-rt
    # builtins do not get auto-added the way they would through the Clang driver.
    #
    # Generated executable links inside eshkol-run/LLVM codegen use GCC-style
    # flags (-L/-l/-o), so prefer the sibling clang++ driver there instead of
    # clang-cl's CL-style frontend.
    get_filename_component(_eshkol_clang_bin_dir "${CMAKE_CXX_COMPILER}" DIRECTORY)
    if(NOT ESHKOL_HOST_CXX_COMPILER_EXPLICIT)
        set(_eshkol_host_clangxx_candidate "${_eshkol_clang_bin_dir}/clang++.exe")
        if(EXISTS "${_eshkol_host_clangxx_candidate}")
            file(TO_CMAKE_PATH "${_eshkol_host_clangxx_candidate}" ESHKOL_HOST_CXX_COMPILER)
            set(ESHKOL_HOST_CXX_COMPILER "${ESHKOL_HOST_CXX_COMPILER}" CACHE FILEPATH
                "C++ compiler driver used by eshkol-run when linking generated programs" FORCE)
        endif()
    endif()

    execute_process(
        COMMAND "${CMAKE_CXX_COMPILER}" --print-resource-dir
        OUTPUT_VARIABLE _eshkol_clang_resource_dir_raw
        OUTPUT_STRIP_TRAILING_WHITESPACE
        RESULT_VARIABLE _eshkol_clang_resource_dir_result
        ERROR_QUIET
    )
    set(_eshkol_clang_builtins_arch "x86_64")
    if(CMAKE_VS_PLATFORM_NAME STREQUAL "ARM64" OR
       CMAKE_SYSTEM_PROCESSOR MATCHES "^(ARM64|arm64|AARCH64|aarch64)$")
        set(_eshkol_clang_builtins_arch "aarch64")
    endif()

    if(_eshkol_clang_resource_dir_result EQUAL 0 AND NOT "${_eshkol_clang_resource_dir_raw}" STREQUAL "")
        file(TO_CMAKE_PATH "${_eshkol_clang_resource_dir_raw}" _eshkol_clang_resource_dir)
        set(_eshkol_clang_builtins_candidate
            "${_eshkol_clang_resource_dir}/lib/windows/clang_rt.builtins-${_eshkol_clang_builtins_arch}.lib")
        if(EXISTS "${_eshkol_clang_builtins_candidate}")
            set(ESHKOL_CLANG_BUILTINS_LIB "${_eshkol_clang_builtins_candidate}")
        endif()
    endif()

    if(NOT ESHKOL_CLANG_BUILTINS_LIB)
        get_filename_component(_eshkol_clang_root "${_eshkol_clang_bin_dir}" DIRECTORY)
        file(GLOB _eshkol_clang_builtins LIST_DIRECTORIES FALSE
            "${_eshkol_clang_root}/lib/clang/*/lib/windows/clang_rt.builtins-${_eshkol_clang_builtins_arch}.lib"
        )
        list(LENGTH _eshkol_clang_builtins _eshkol_clang_builtins_count)
        if(_eshkol_clang_builtins_count GREATER 0)
            list(GET _eshkol_clang_builtins 0 ESHKOL_CLANG_BUILTINS_LIB)
        endif()
    endif()

    if(ESHKOL_CLANG_BUILTINS_LIB)
        list(APPEND ESHKOL_EXTRA_LINK_LIBS "${ESHKOL_CLANG_BUILTINS_LIB}")
    else()
        message(WARNING
            "ClangCL compiler-rt builtins were not found; native Windows links may fail "
            "on __divti3/__chkstk_ms-style symbols.")
    endif()
endif()

if(WIN32)
    list(APPEND ESHKOL_EXTRA_LINK_LIBS Advapi32.lib Ntdll.lib)
endif()

include(CTest)
include(cmake/CheckTestExit.cmake)
include(GNUInstallDirs)
include(FindPkgConfig)
include(CheckSymbolExists)

if(NOT WIN32)
    set(_eshkol_saved_required_definitions "${CMAKE_REQUIRED_DEFINITIONS}")
    list(APPEND CMAKE_REQUIRED_DEFINITIONS -D_GNU_SOURCE)
    check_symbol_exists(mkostemp "stdlib.h;fcntl.h" ESHKOL_HAVE_MKOSTEMP)
    set(CMAKE_REQUIRED_DEFINITIONS "${_eshkol_saved_required_definitions}")
    unset(_eshkol_saved_required_definitions)
endif()

# Hosted CI restores immutable FetchContent source trees across runs. Keep the
# location explicit and opt-in so developer builds retain CMake's normal
# per-build default, while CI can survive a transient GitHub/GitLab/DNS outage
# without recloning Eigen and the full tree-sitter grammar set in every matrix
# leg. FetchContent still validates and updates each dependency against the
# pinned declaration below; this changes storage location, not dependency
# identity.
if(DEFINED ENV{ESHKOL_FETCHCONTENT_BASE_DIR} AND
   NOT "$ENV{ESHKOL_FETCHCONTENT_BASE_DIR}" STREQUAL "")
    file(TO_CMAKE_PATH "$ENV{ESHKOL_FETCHCONTENT_BASE_DIR}"
         _eshkol_fetchcontent_base_dir)
    set(FETCHCONTENT_BASE_DIR "${_eshkol_fetchcontent_base_dir}" CACHE PATH
        "Shared cache for Eshkol's pinned FetchContent source trees" FORCE)
    message(STATUS "FetchContent source cache: ${FETCHCONTENT_BASE_DIR}")
endif()

# Native image I/O capability and optional requirement. The same production
# module is exercised by tests/toolchain/test_native_image_io_contract.py.
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/EshkolImageIO.cmake")

# Set C standard
set(CMAKE_C_STANDARD 17)
set(CMAKE_CXX_STANDARD 20)

# Options
option(ESHKOL_BUILD_TESTS "Build tests" ON)

# Refinement types (ADR-0044) are decided by a built-in procedure on every
# platform. This option adds the z3 backend (SMT-LIB2 over a pipe to the z3
# executable; no library link), selectable with ESHKOL_REFINEMENT_SOLVER=z3 or
# =cross at compile time of a program, and a corpus test that compares the two.
option(ESHKOL_REFINEMENT_Z3 "Build the optional z3 backend for refinement types" OFF)
if(ESHKOL_REFINEMENT_Z3)
    if(WIN32)
        message(FATAL_ERROR "ESHKOL_REFINEMENT_Z3 needs a POSIX host (the backend spawns z3 over a pipe)")
    endif()
    find_program(ESHKOL_Z3_EXECUTABLE z3)
    if(ESHKOL_Z3_EXECUTABLE)
        set(_eshkol_z3_default "${ESHKOL_Z3_EXECUTABLE}")
    else()
        set(_eshkol_z3_default "z3")
        message(STATUS "Refinement z3 backend: z3 not found now; ESHKOL_Z3 or PATH decides at run time")
    endif()
    add_compile_definitions(ESHKOL_REFINEMENT_Z3=1 ESHKOL_Z3_DEFAULT_PATH="${_eshkol_z3_default}")
    message(STATUS "Refinement z3 backend: ON (${_eshkol_z3_default})")
endif()
option(ESHKOL_BUILD_EXAMPLES "Build examples" OFF)
option(ESHKOL_BUILD_INTEGRATION_TESTS "Build integration tests" OFF)
# OALR object/layout ABI v2 (ADR-0001 SS3, ADR-0000 Stage 4). MUST stay OFF by
# default: turning it on changes the heap object representation, and the whole
# toolchain -- runtime archive, precompiled stdlib bitcode, JIT modules and AOT
# objects -- has to be rebuilt together or the mismatch is a silent miscompile
# rather than a link error. Phase A only defines and pins the layouts; no
# allocation site is migrated yet, so ON and OFF currently produce identical
# object code apart from the reported ABI version. See
# docs/design/ABI_V2_MIGRATION_INVENTORY.md.
option(ESHKOL_MEMORY_ABI_V2 "Select the 32-byte OALR object header (ABI v2)" OFF)
option(ESHKOL_ENABLE_ASAN "Enable Address Sanitizer"            OFF)
option(ESHKOL_ENABLE_UBSAN "Enable Undefined Behavior Sanitizer" OFF)
option(ESHKOL_ENABLE_TSAN "Enable Thread Sanitizer"              OFF)
option(ESHKOL_ENABLE_MSAN "Enable Memory Sanitizer"              OFF)
option(ESHKOL_ENABLE_LSAN "Enable Leak Sanitizer (standalone)"   OFF)
option(ESHKOL_ENABLE_FUZZ "Build seeded probes (any compiler) and libFuzzer targets (clang only)" OFF)
option(ESHKOL_FUZZ_ASAN "Build seeded reader/ESKM fuzz probes and their runtime with ASan+UBSan" OFF)
option(ESHKOL_TENSORCORE_ENABLED
       "Enable the canonical Eshkol adapter against an installed TensorCore package" OFF)
set(ESHKOL_TENSORCORE_MIN_VERSION "0.1.22" CACHE STRING
    "Oldest TensorCore public ABI supported by Eshkol's adapter")
set(ESHKOL_TENSORCORE_MAX_TESTED_VERSION "0.2.0" CACHE STRING
    "Newest TensorCore public ABI covered by Eshkol release gates")

# The qLLM tensor backend is opt-in, matching docs/SDNC.md §13: the default
# build of eshkol-qllm-run uses the portable C reference matmul and has no
# external dependency; -DUSE_QLLM additionally links the qLLM NEON/Metal
# backend for an accelerated benchmark. Turning this ON is what defines
# USE_QLLM for that target (see the eshkol-qllm-run section below).
option(ESHKOL_QLLM_ENABLED
       "Link the real qLLM tensor and ESKB ABI into Eshkol and eshkol-qllm-run" OFF)
set(ESHKOL_QLLM_ROOT "" CACHE PATH
    "Root of an installed libsemiclassical_qllm; expects include/semiclassical_qllm and build/lib or lib")
include(cmake/QllmBridge.cmake)
include(cmake/EmbedHottLibrary.cmake)
eshkol_embed_hott_library("${CMAKE_CURRENT_BINARY_DIR}/generated/hott")

# lib/backend/vm_geometric.c used to carry a SECOND dispatch body for the same
# 62 VM builtins (ids 804-861), selected by a legacy qLLM build branch and
# dispatching through libsemiclassical_qllm.  No target defined that macro and
# nothing in the build system could, so the closed-form body was the one every
# CI lane, every release binary and the WASM playground compiled -- and the
# other one was unreachable from every configuration of this repository.
#
# It has been DELETED rather than wired up, and the option that briefly existed
# to select it is gone with it.  Measured, not assumed: a syntax-only pass of
# lib/backend/eshkol_vm.c against a current
# libsemiclassical_qllm include directory reported 19 errors inside
# vm_geometric.c alone -- changed arities on qllm_hyperbolic_exp_map / _log_map
# / _distance / _parallel_transport / _mobius_add / _mobius_scalar,
# qllm_hyperbolic_project taking a qllm_tensor_t* where the call passed a
# float*, and SO(3)/SE(3) arms naming types the library no longer declares --
# and it was fp32 throughout, which inc/eshkol/backend/frechet_mean_core.h
# already documents as unable to satisfy the exact-derivative gate.  An
# unreachable body that does not compile is not a second implementation kept in
# reserve; it is a second set of claims no gate in this repository can check.
#
# The geometry the VM computes now lives in one place,
# inc/eshkol/backend/riemannian_core.h and
# inc/eshkol/backend/differential_form_core.h, gated by
# tests/vm/geometric_riemannian_surface_regression.esk.  The DIFFERENTIABLE
# route to the same geometry is lib/bridge/qllm_bridge.cpp, a live integration
# that this deletion does not touch.

# Moonlab is deliberately opt-in: normal Eshkol builds neither fetch nor link
# the simulator.  c613234cd8498804428f3838aa46dd730b1de810 is pinned by object
# SHA (rather than the mutable v1.1.0-rc name) for reproducible builds.  At the
# upstream repository this annotated object peels to commit 572c3940faf8e275a0e3730f2947411eefb1fa19.
option(ESHKOL_QUANTUM_ENABLED "Enable the opt-in Moonlab quantum simulator integration" OFF)
set(ESHKOL_MOONLAB_REPO "https://github.com/tsotchke/moonlab.git" CACHE STRING
    "Moonlab git repository used when ESHKOL_QUANTUM_ENABLED is ON")
set(ESHKOL_MOONLAB_LIBRARY_DIR "")
set(ESHKOL_MOONLAB_LIBRARY_FILE "")

if(ESHKOL_QUANTUM_ENABLED)
    include(FetchContent)

    # Stage 1 needs only libquantumsim.  Disable Moonlab's standalone products
    # and optional accelerators so this opt-in dependency remains focused on
    # the CPU state-vector/QRNG surface bound below.
    set(QSIM_BUILD_SHARED ON CACHE BOOL "Build Moonlab as a shared library for Eshkol" FORCE)
    set(QSIM_BUILD_STATIC OFF CACHE BOOL "Build Moonlab static library for Eshkol" FORCE)
    set(QSIM_BUILD_TESTS OFF CACHE BOOL "Build Moonlab tests as an Eshkol dependency" FORCE)
    set(QSIM_BUILD_EXAMPLES OFF CACHE BOOL "Build Moonlab examples as an Eshkol dependency" FORCE)
    set(QSIM_BUILD_VISUALIZATION OFF CACHE BOOL "Build Moonlab visualization as an Eshkol dependency" FORCE)
    set(QSIM_BUILD_BENCHMARKS OFF CACHE BOOL "Build Moonlab benchmarks as an Eshkol dependency" FORCE)
    set(QSIM_ENABLE_OPENMP OFF CACHE BOOL "Enable Moonlab OpenMP as an Eshkol dependency" FORCE)
    set(QSIM_ENABLE_METAL OFF CACHE BOOL "Enable Moonlab Metal as an Eshkol dependency" FORCE)
    set(QSIM_ENABLE_TLS OFF CACHE BOOL "Enable Moonlab TLS as an Eshkol dependency" FORCE)
    set(QSIM_ENABLE_LTO OFF CACHE BOOL "Enable Moonlab LTO as an Eshkol dependency" FORCE)
    set(QSIM_NATIVE_ARCH OFF CACHE BOOL "Disable -march=native in Moonlab for portable Eshkol builds" FORCE)
    set(QSIM_WERROR OFF CACHE BOOL "Treat Moonlab warnings as errors as an Eshkol dependency" FORCE)

    FetchContent_Declare(moonlab
        GIT_REPOSITORY "${ESHKOL_MOONLAB_REPO}"
        # Moonlab v1.4.0 (published 2026-12-03, 265 commits ahead of v1.2.0).
        # Pinned by the tag's peeled commit SHA (the v1.4.0 *tag object* itself
        # is 79dc49550aeab70bfcad3a015e1cff80015b5b5c; git peels it to this
        # commit automatically, matching FetchContent's ref-cache comparison).
        GIT_TAG 5e98cb10b7d3971bbebb512ba6cd6a993914bcc4
        GIT_SHALLOW FALSE
    )
    FetchContent_MakeAvailable(moonlab)

    # Verified against Moonlab's CMakeLists.txt at the pinned revision:
    # add_library(quantumsim ...), producing libquantumsim.
    if(NOT TARGET quantumsim)
        message(FATAL_ERROR "Moonlab dependency did not define the expected quantumsim target")
    endif()

    # Moonlab's shared target uses CMake's standard output location.  The AOT
    # linker receives this concrete path plus an rpath in the unconditional
    # hosted-runtime link closure below.  Moonlab's QRNG wrapper is part of the
    # general runtime, so this dependency must not be gated on `(require agent.*)`.
    set(ESHKOL_MOONLAB_LIBRARY_DIR "${moonlab_BINARY_DIR}")
    if(WIN32)
        # A Windows linker consumes the import library, not the runtime DLL.
        set(ESHKOL_MOONLAB_LIBRARY_FILE
            "${ESHKOL_MOONLAB_LIBRARY_DIR}/${CMAKE_IMPORT_LIBRARY_PREFIX}quantumsim${CMAKE_IMPORT_LIBRARY_SUFFIX}")
    else()
        set(ESHKOL_MOONLAB_LIBRARY_FILE
            "${ESHKOL_MOONLAB_LIBRARY_DIR}/${CMAKE_SHARED_LIBRARY_PREFIX}quantumsim${CMAKE_SHARED_LIBRARY_SUFFIX}")
    endif()
    message(STATUS "Moonlab quantum integration: ENABLED (target=quantumsim)")
endif()

if(ESHKOL_BUILD_TESTS)
    enable_testing()
endif()

# XLA Backend Support (optional, default OFF)
# When enabled, provides accelerated tensor operations via XLA/StableHLO
# Requires MLIR and StableHLO libraries
option(ESHKOL_XLA_ENABLED "Enable XLA backend for accelerated tensor operations" OFF)
if(ESHKOL_XLA_ENABLED AND UNIX AND CMAKE_DL_LIBS)
    # PJRT's POSIX plugin loader is part of the guarded XLA runtime objects.
    # Carry its loader dependency through static/runtime consumers as well.
    list(APPEND ESHKOL_EXTRA_LINK_LIBS ${CMAKE_DL_LIBS})
    list(REMOVE_DUPLICATES ESHKOL_EXTRA_LINK_LIBS)
endif()
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/LLVMToolchain.cmake)
set(ESHKOL_LLVM_USE_CMAKE_PACKAGE FALSE)
set(ESHKOL_LLVM_ROOT "")

# StableHLO Root (for XLA builds with bundled LLVM/MLIR/StableHLO)
# Set this to the path where StableHLO was built (e.g., /tmp/stablehlo)
# When set, uses the bundled LLVM/MLIR instead of the lite/native system LLVM toolchain
set(STABLEHLO_ROOT "" CACHE PATH "Path to StableHLO installation with bundled LLVM/MLIR")

# ===== Sanitizers =====
# Mutual-exclusivity check: ASan / TSan / MSan each rewrite the runtime
# in incompatible ways. A build that enables more than one fails at link
# time with a cryptic message; fail loudly up front instead. UBSan is
# compatible with ASan + TSan but not MSan.
set(ESHKOL_PRIMARY_SANITIZER_COUNT 0)
foreach(san ASAN TSAN MSAN)
    if(ESHKOL_ENABLE_${san})
        math(EXPR ESHKOL_PRIMARY_SANITIZER_COUNT "${ESHKOL_PRIMARY_SANITIZER_COUNT} + 1")
    endif()
endforeach()
if(ESHKOL_PRIMARY_SANITIZER_COUNT GREATER 1)
    message(FATAL_ERROR
        "At most one of ESHKOL_ENABLE_ASAN / _TSAN / _MSAN may be set. "
        "They use incompatible runtimes. UBSan may combine with ASan or TSan.")
endif()

if(ESHKOL_ENABLE_ASAN)
    message(STATUS "Address Sanitizer: ENABLED")
    # -g1, not -g. A sanitizer report needs two things from debug info: the
    # symbol names LSan's `leak:<function>` suppression rules match on, and
    # the line tables that turn a frame into file:line. -g1 carries both. It
    # drops local-variable and type DWARF, which no sanitizer stack trace
    # reads -- and which is what made this build stop fitting a CI runner.
    #
    # Measured on a 4-CPU / 16 GiB / 4 GiB-swap container running the hosted
    # lane's exact toolchain (Ubuntu 22.04, gcc 11.4.0, LLVM 21, CMake
    # 3.31.6), compiling lib/backend/llvm_codegen.cpp -- this repo's largest
    # translation unit -- at ASan+UBSan, one job, nothing else running:
    #
    #   -O3 -g    peak RSS 15.92 GiB, 11m30s, FAILED: the assembler was
    #                                          OOM-killed building the DWARF
    #   -O3 -g1   peak RSS  3.93 GiB,  5m24s, succeeded
    #
    # A 4.1x reduction in peak memory and 2.1x in wall time, from the debug
    # level alone. At -g that single object could not be compiled on a
    # 16 GiB runner at ANY parallelism, which is what took the
    # linux-x64-asan-ubsan lane down: its Build step died with exit 143 and
    # "the hosted runner lost communication with the server" while this one
    # object was still in flight. Do not raise this back to -g without
    # re-measuring; see ledger entry DD-17 for the underlying size problem
    # this is holding at bay.
    add_compile_options(-fsanitize=address -fno-omit-frame-pointer -g1)
    add_link_options(-fsanitize=address)
    # ASan needs the runtime loaded before LLVM static init; disable the
    # deprecated -bind_at_load trick elsewhere in this file for ASan
    # builds by signaling via a compile definition.
    add_compile_definitions(ESHKOL_SANITIZER_BUILD=1)
endif()

if(ESHKOL_ENABLE_UBSAN)
    message(STATUS "Undefined Behavior Sanitizer: ENABLED")
    # -fno-sanitize-recover makes the first UB a hard abort so CI fails
    # fast instead of logging the violation and continuing with a
    # corrupt state. Disable alignment checks on the LLVM source that
    # deliberately misaligns (see lib/backend) via per-function
    # attributes if needed.
    # -g1 rather than -g, for the reason measured in the ASan block above:
    # full DWARF on this repo's largest translation units is what stops a
    # sanitizer build fitting a CI runner, and no sanitizer stack trace reads
    # the part -g1 leaves out.
    add_compile_options(-fsanitize=undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -g1)
    add_link_options(-fsanitize=undefined)
    add_compile_definitions(ESHKOL_SANITIZER_BUILD=1)
endif()

if(ESHKOL_ENABLE_TSAN)
    message(STATUS "Thread Sanitizer: ENABLED")
    if(APPLE)
        message(STATUS "  Note: TSan on Apple silicon requires macOS 12+ clang")
    endif()
    add_compile_options(-fsanitize=thread -fno-omit-frame-pointer -g)
    add_link_options(-fsanitize=thread)
    add_compile_definitions(ESHKOL_SANITIZER_BUILD=1)
endif()

if(ESHKOL_ENABLE_MSAN)
    message(STATUS "Memory Sanitizer: ENABLED (requires instrumented libstdc++/libc++)")
    add_compile_options(-fsanitize=memory -fsanitize-memory-track-origins=2
                        -fno-omit-frame-pointer -g)
    add_link_options(-fsanitize=memory)
    add_compile_definitions(ESHKOL_SANITIZER_BUILD=1)
endif()

# ===== Profile-Guided Optimization (v1.3-evolve) =====
# Two-phase build:
#   1. `cmake -DESHKOL_PGO=generate -DCMAKE_BUILD_TYPE=Release`
#      builds the compiler/runtime instrumented to emit profile data
#      via `-fprofile-instr-generate=<dir>/eshkol-%p.profraw`.
#   2. Run a representative workload (typically the v1.2 edge-case
#      tests + the smoke harness + a couple of canonical examples).
#   3. `llvm-profdata merge` the raw files into a single profile.
#   4. `cmake -DESHKOL_PGO=use -DESHKOL_PGO_PROFILE=<merged.profdata>
#         -DCMAKE_BUILD_TYPE=Release` rebuilds using the profile.
#
# The default (OFF / unset) is the existing non-PGO build path.
set(ESHKOL_PGO "OFF" CACHE STRING
    "Profile-Guided Optimization mode: OFF (default), generate (instrument), or use (consume profile)")
set_property(CACHE ESHKOL_PGO PROPERTY STRINGS OFF generate use)
set(ESHKOL_PGO_PROFILE "" CACHE FILEPATH
    "Path to the merged .profdata file when ESHKOL_PGO=use")
set(ESHKOL_PGO_RAW_DIR "${CMAKE_BINARY_DIR}/pgo-raw" CACHE PATH
    "Directory where instrumented binaries write .profraw files")

if(NOT ESHKOL_PGO STREQUAL "OFF")
    if(NOT (CMAKE_CXX_COMPILER_ID MATCHES "Clang|AppleClang"))
        # ADR-0007: non-Clang toolchains must fail configure rather than silently
        # degrading to an unprofiled build.
        message(FATAL_ERROR "ESHKOL_PGO=${ESHKOL_PGO} requires Clang/AppleClang (got '${CMAKE_CXX_COMPILER_ID}')")
    elseif(ESHKOL_PGO STREQUAL "generate")
        message(STATUS "PGO: instrumentation phase (writes .profraw to ${ESHKOL_PGO_RAW_DIR})")
        file(MAKE_DIRECTORY "${ESHKOL_PGO_RAW_DIR}")
        add_compile_options(-fprofile-instr-generate=${ESHKOL_PGO_RAW_DIR}/eshkol-%p.profraw)
        add_link_options(-fprofile-instr-generate=${ESHKOL_PGO_RAW_DIR}/eshkol-%p.profraw)
        add_compile_definitions(ESHKOL_PGO_INSTRUMENTED=1)
    elseif(ESHKOL_PGO STREQUAL "use")
        if(NOT ESHKOL_PGO_PROFILE)
            message(FATAL_ERROR "ESHKOL_PGO=use requires -DESHKOL_PGO_PROFILE=<merged.profdata>")
        endif()
        if(NOT EXISTS "${ESHKOL_PGO_PROFILE}")
            message(FATAL_ERROR "ESHKOL_PGO_PROFILE not found: ${ESHKOL_PGO_PROFILE}")
        endif()
        message(STATUS "PGO: consumption phase (reading ${ESHKOL_PGO_PROFILE})")
        # ADR-0007: stale or unprofiled PGO data must never be silently ignored.
        add_compile_options(-fprofile-instr-use=${ESHKOL_PGO_PROFILE}
                            -Werror=profile-instr-out-of-date
                            -Werror=profile-instr-unprofiled)
        add_link_options(-fprofile-instr-use=${ESHKOL_PGO_PROFILE})
        add_compile_definitions(ESHKOL_PGO_OPTIMIZED=1)
    else()
        message(FATAL_ERROR "ESHKOL_PGO must be OFF, generate, or use (got '${ESHKOL_PGO}')")
    endif()
endif()

# ADR-0007 PGO & performance orchestration targets
add_custom_target(eshkol-pgo-train
    COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_pgo_pipeline.sh" --stage train
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    COMMENT "ADR-0007: run canonical bench/pgo_corpus/ PGO training workload"
)
add_custom_target(eshkol-pgo-merge
    COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_pgo_pipeline.sh" --stage merge
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    COMMENT "ADR-0007: merge .profraw files via llvm-profdata"
)
add_custom_target(eshkol-pgo-verify
    COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_pgo_pipeline.sh" --stage verify
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    COMMENT "ADR-0007: verify PGO-optimized build against baseline"
)
add_custom_target(eshkol-perf-gate
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/benchmarks/competitive_suite.py" --smoke
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    COMMENT "ADR-0007: run performance regression smoke gate"
)

# Whole-Program Optimization / Link-Time Optimization (v1.3.0 / ADR-0007):
# Enables cross-module inlining and dead code elimination across the compiler
# and runtime libraries.
set(ESHKOL_LTO "OFF" CACHE STRING
    "Whole-program LTO mode: OFF | thin | full")
set_property(CACHE ESHKOL_LTO PROPERTY STRINGS OFF thin full)
if(NOT ESHKOL_LTO STREQUAL "OFF")
    if(ESHKOL_LTO STREQUAL "thin" OR ESHKOL_LTO STREQUAL "full")
        if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
            message(STATUS "Whole-Program LTO: ENABLED (${ESHKOL_LTO})")
            add_compile_options(-flto=${ESHKOL_LTO} -ffunction-sections -fdata-sections)
            add_link_options(-flto=${ESHKOL_LTO})
            if(APPLE)
                add_link_options(-Wl,-dead_strip)
            elseif(UNIX)
                add_link_options(-Wl,--gc-sections)
            endif()
            add_compile_definitions(ESHKOL_LTO_ENABLED=1)
        else()
            include(CheckIPOSupported)
            check_ipo_supported(RESULT ESHKOL_IPO_OK OUTPUT ESHKOL_IPO_ERR)
            if(ESHKOL_IPO_OK)
                message(STATUS "Whole-Program LTO: ENABLED via CMake IPO (${ESHKOL_LTO})")
                set(CMAKE_INTERPROCEDURAL_OPTIMIZATION ON)
                add_compile_definitions(ESHKOL_LTO_ENABLED=1)
            else()
                message(WARNING "ESHKOL_LTO=${ESHKOL_LTO} requested but IPO not supported: ${ESHKOL_IPO_ERR}")
            endif()
        endif()
    else()
        message(FATAL_ERROR "ESHKOL_LTO must be OFF, thin, or full (got '${ESHKOL_LTO}')")
    endif()
endif()

if(ESHKOL_ENABLE_LSAN)
    # LSan standalone — only valid when NOT combined with ASan (ASan
    # enables LSan automatically). Useful on Linux for leak-only CI.
    if(ESHKOL_ENABLE_ASAN)
        message(STATUS "Leak Sanitizer: subsumed by ASan")
    else()
        message(STATUS "Leak Sanitizer: ENABLED (standalone)")
        add_compile_options(-fsanitize=leak -fno-omit-frame-pointer -g)
        add_link_options(-fsanitize=leak)
        add_compile_definitions(ESHKOL_SANITIZER_BUILD=1)
    endif()
endif()

# LLVM backend is always enabled
set(ESHKOL_BUILD_BACKEND ON)

# Generated build config for toolchain/runtime helpers.  Keep this available
# for every build mode; hosted runtime code includes it before the lite/XLA
# target graph is assembled.
set(ESHKOL_HOST_RUNTIME_LINK_ARGS "")
set(ESHKOL_HOST_LLVM_LINK_ARGS "")
set(ESHKOL_HOST_AGENT_FFI_LINK_ARGS "")
set(ESHKOL_HOST_BLAS_LINK_ARGS "")
set(ESHKOL_HOST_CUDA_MAJOR 0)
set(ESHKOL_HOST_TENSORCORE_LINK_ARGS "")

set(ESHKOL_TENSORCORE_TARGET "")
if(ESHKOL_TENSORCORE_ENABLED)
    # Installed-package discovery is intentional: Eshkol consumes only
    # TensorCore's exported public ABI and never reaches into its source tree.
    find_package(tensorcore CONFIG REQUIRED)
    if(NOT DEFINED tensorcore_VERSION OR "${tensorcore_VERSION}" STREQUAL "")
        message(FATAL_ERROR
            "TensorCore package did not publish tensorcore_VERSION; cannot prove ABI compatibility")
    endif()
    if(tensorcore_VERSION VERSION_LESS ESHKOL_TENSORCORE_MIN_VERSION)
        message(FATAL_ERROR
            "TensorCore ${tensorcore_VERSION} is too old; Eshkol requires public ABI >= "
            "${ESHKOL_TENSORCORE_MIN_VERSION}")
    endif()
    string(REPLACE "." ";" _eshkol_tc_version_parts "${tensorcore_VERSION}")
    list(LENGTH _eshkol_tc_version_parts _eshkol_tc_version_part_count)
    if(_eshkol_tc_version_part_count LESS 3)
        message(FATAL_ERROR
            "TensorCore version '${tensorcore_VERSION}' is not a three-part semantic version")
    endif()
    list(GET _eshkol_tc_version_parts 0 _eshkol_tc_major)
    list(GET _eshkol_tc_version_parts 1 _eshkol_tc_minor)
    if(DEFINED tensorcore_ABI_EPOCH AND NOT "${tensorcore_ABI_EPOCH}" STREQUAL "")
        if(NOT tensorcore_ABI_EPOCH STREQUAL "1")
            message(FATAL_ERROR
                "TensorCore ${tensorcore_VERSION} publishes ABI epoch ${tensorcore_ABI_EPOCH}; Eshkol requires ABI epoch 1")
        endif()
    elseif(NOT _eshkol_tc_major STREQUAL "0" OR NOT _eshkol_tc_minor MATCHES "^(1|2)$")
        message(FATAL_ERROR
            "TensorCore ${tensorcore_VERSION} is outside Eshkol's supported 0.1.x-0.2.x ABI epoch 1 window")
    endif()
    if(tensorcore_VERSION VERSION_GREATER ESHKOL_TENSORCORE_MAX_TESTED_VERSION)
        message(WARNING
            "TensorCore ${tensorcore_VERSION} is ABI-compatible by policy but newer than the "
            "release-tested ${ESHKOL_TENSORCORE_MAX_TESTED_VERSION}")
    endif()

    # Generated Eshkol programs are linked by the compiler driver rather than
    # by CMake. Requiring the exported shared target keeps that link closure
    # explicit and portable; a static target may carry backend-specific
    # transitive dependencies that cannot be safely flattened into one string.
    if(TARGET tensorcore::tensorcore_shared)
        set(ESHKOL_TENSORCORE_TARGET tensorcore::tensorcore_shared)
    else()
        message(FATAL_ERROR
            "TensorCore package does not export required target tensorcore::tensorcore_shared")
    endif()

    get_target_property(_eshkol_tc_include_dirs
                        "${ESHKOL_TENSORCORE_TARGET}"
                        INTERFACE_INCLUDE_DIRECTORIES)
    set(_eshkol_tc_capabilities_header "")
    foreach(_include_dir IN LISTS _eshkol_tc_include_dirs)
        if(NOT _include_dir MATCHES "^\\$<" AND
           EXISTS "${_include_dir}/tensorcore/capabilities.h")
            set(_eshkol_tc_capabilities_header
                "${_include_dir}/tensorcore/capabilities.h")
        endif()
    endforeach()
    if("${_eshkol_tc_capabilities_header}" STREQUAL "")
        message(FATAL_ERROR
            "TensorCore ${tensorcore_VERSION} does not provide the required "
            "tc_runtime_capabilities_get ABI v1 public header")
    endif()

    set(_eshkol_tc_link_artifact "")
    if(WIN32)
        set(_eshkol_tc_import_properties
            IMPORTED_IMPLIB_RELEASE IMPORTED_IMPLIB_RELWITHDEBINFO
            IMPORTED_IMPLIB_MINSIZEREL IMPORTED_IMPLIB_DEBUG IMPORTED_IMPLIB
            IMPORTED_LOCATION_RELEASE IMPORTED_LOCATION_RELWITHDEBINFO
            IMPORTED_LOCATION_MINSIZEREL IMPORTED_LOCATION_DEBUG IMPORTED_LOCATION)
    else()
        set(_eshkol_tc_import_properties
            IMPORTED_LOCATION_RELEASE IMPORTED_LOCATION_RELWITHDEBINFO
            IMPORTED_LOCATION_MINSIZEREL IMPORTED_LOCATION_DEBUG IMPORTED_LOCATION)
    endif()
    foreach(_property IN LISTS _eshkol_tc_import_properties)
        if("${_eshkol_tc_link_artifact}" STREQUAL "")
            get_target_property(_candidate "${ESHKOL_TENSORCORE_TARGET}" ${_property})
            if(_candidate AND NOT _candidate MATCHES "-NOTFOUND$")
                set(_eshkol_tc_link_artifact "${_candidate}")
            endif()
        endif()
    endforeach()
    if("${_eshkol_tc_link_artifact}" STREQUAL "")
        message(FATAL_ERROR
            "Could not resolve an installed link artifact for ${ESHKOL_TENSORCORE_TARGET}")
    endif()
    file(TO_CMAKE_PATH "${_eshkol_tc_link_artifact}" _eshkol_tc_link_artifact)
    if(APPLE)
        # Keep generated AOT links relocatable.  The marker is resolved by the
        # installed compiler beside lib/eshkol/providers, with the build-tree
        # path retained only as a source-build fallback.
        get_filename_component(_eshkol_tc_filename
                               "${_eshkol_tc_link_artifact}" NAME)
        list(APPEND ESHKOL_HOST_TENSORCORE_LINK_ARGS
            "__ESHKOL_PROVIDER__/${_eshkol_tc_filename}|${_eshkol_tc_link_artifact}")
    else()
        list(APPEND ESHKOL_HOST_TENSORCORE_LINK_ARGS "${_eshkol_tc_link_artifact}")
    endif()
    if(NOT WIN32 AND NOT APPLE)
        get_filename_component(_eshkol_tc_library_dir "${_eshkol_tc_link_artifact}" DIRECTORY)
        list(APPEND ESHKOL_HOST_TENSORCORE_LINK_ARGS
            "-Wl,-rpath,${_eshkol_tc_library_dir}")
        # Eshkol's installed compiler, REPL, and language server consume the
        # same imported shared library. Preserve that package location in the
        # installed binaries; the generated-program rpath above only applies
        # to executables produced later by eshkol-run.
        list(APPEND CMAKE_INSTALL_RPATH "${_eshkol_tc_library_dir}")
        list(REMOVE_DUPLICATES CMAKE_INSTALL_RPATH)
    endif()

    string(REPLACE ";" " " ESHKOL_HOST_TENSORCORE_LINK_ARGS
                   "${ESHKOL_HOST_TENSORCORE_LINK_ARGS}")
    message(STATUS
        "TensorCore adapter: ENABLED (version=${tensorcore_VERSION}, target=${ESHKOL_TENSORCORE_TARGET})")
else()
    message(STATUS "TensorCore adapter: explicit-unavailable stubs")
endif()
set(ESHKOL_GENERATED_INCLUDE_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated")
file(MAKE_DIRECTORY "${ESHKOL_GENERATED_INCLUDE_DIR}/eshkol")
configure_file(cmake/version.h.in "${ESHKOL_GENERATED_INCLUDE_DIR}/eshkol/version.h" @ONLY)
include_directories("${ESHKOL_GENERATED_INCLUDE_DIR}")
install(FILES "${ESHKOL_GENERATED_INCLUDE_DIR}/eshkol/version.h"
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/eshkol)
configure_file(
  "${CMAKE_CURRENT_SOURCE_DIR}/cmake/build_config.h.in"
  "${ESHKOL_GENERATED_INCLUDE_DIR}/eshkol/build_config.h"
  @ONLY
)

