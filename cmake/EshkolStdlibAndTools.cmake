# ===== Reproducible Eshkol compiler-pass bootstrap =====
option(ESHKOL_SELF_HOSTED_INCREMENTAL "Use the Eshkol-written incremental planner in native tools" ON)
option(ESHKOL_SELF_HOSTED_SCALAR_LOWERING "Use Eshkol-written scalar arithmetic lowering in native tools" ON)
if(CMAKE_CROSSCOMPILING)
    message(FATAL_ERROR "The compiler-pass bootstrap requires a native host build; cross-compiling the compiler is not supported")
endif()
add_executable(eshkol-bootstrap EXCLUDE_FROM_ALL exe/eshkol-run.cpp)
set_property(TARGET eshkol-bootstrap PROPERTY ESHKOL_COMPILER_SEED_HOST TRUE)
target_compile_options(eshkol-bootstrap PRIVATE ${LLVM_CXXFLAGS_LIST} ${ESHKOL_EXE_COMPILE_FLAGS})
target_compile_definitions(eshkol-bootstrap PRIVATE ESHKOL_LLVM_BACKEND_ENABLED)
target_include_directories(eshkol-bootstrap PRIVATE inc/)
eshkol_target_llvm_includes(eshkol-bootstrap)
if(LLVM_LIBRARY_DIRS)
    target_link_directories(eshkol-bootstrap PRIVATE ${LLVM_LIBRARY_DIRS})
endif()
target_link_libraries(eshkol-bootstrap PRIVATE eshkol-static ${ESHKOL_EXTRA_LINK_LIBS} ${LLVM_LIBS_LIST} ${LLVM_SYSTEM_LIBS_LIST})

add_executable(eshkol-bootstrap-object EXCLUDE_FROM_ALL tools/compiler/bootstrap_object.cpp)
target_compile_features(eshkol-bootstrap-object PRIVATE cxx_std_20)
eshkol_target_llvm_includes(eshkol-bootstrap-object)
if(LLVM_LIBRARY_DIRS)
    target_link_directories(eshkol-bootstrap-object PRIVATE ${LLVM_LIBRARY_DIRS})
endif()
target_link_libraries(eshkol-bootstrap-object PRIVATE ${LLVM_LIBS_LIST} ${LLVM_SYSTEM_LIBS_LIST})

set(_incremental_bootstrap_dir "${CMAKE_CURRENT_BINARY_DIR}/compiler-bootstrap")
set(_incremental_plan_object "${_incremental_bootstrap_dir}/incremental-plan.o")
set(_incremental_runtime_object "${_incremental_bootstrap_dir}/incremental-runtime.o")
set(_scalar_lower_object "${_incremental_bootstrap_dir}/incremental-scalar.o")
foreach(_part IN ITEMS plan runtime scalar)
    set(_seed "${_incremental_bootstrap_dir}/incremental-${_part}-seed")
    set(_object "${_incremental_bootstrap_dir}/incremental-${_part}.o")
    if(_part STREQUAL "plan")
        set(_source "${CMAKE_CURRENT_SOURCE_DIR}/tools/compiler/incremental_plan_entry.esk")
        set(_entry eshkol_incremental_plan_entry)
        set(_thunk eshkol_incremental_plan_call)
    elseif(_part STREQUAL "scalar")
        set(_source "${CMAKE_CURRENT_SOURCE_DIR}/tools/compiler/scalar_lower_entry.esk")
        set(_entry eshkol_scalar_lower_entry)
        set(_thunk eshkol_scalar_lower_call)
    else()
        set(_source "${CMAKE_CURRENT_SOURCE_DIR}/lib/core/compiler/incremental_runtime.esk")
        set(_entry -)
        set(_thunk eshkol_incremental_plan_call)
    endif()
    add_custom_command(OUTPUT "${_object}"
        BYPRODUCTS "${_seed}.o" "${_seed}.bc"
        COMMAND ${CMAKE_COMMAND} -E make_directory "${_incremental_bootstrap_dir}"
        COMMAND ${CMAKE_COMMAND} -E env "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib"
            "ESHKOL_TARGET_CPU=generic" "ESHKOL_TARGET_FEATURES="
            $<TARGET_FILE:eshkol-bootstrap> --no-stdlib --strict-types --shared-lib -c -O1 -o "${_seed}" "${_source}"
        COMMAND $<TARGET_FILE:eshkol-bootstrap-object> "${_seed}.bc" "${_object}"
            "__eshkol_incremental_${_part}" "${_entry}" "${_thunk}"
        DEPENDS eshkol-bootstrap eshkol-bootstrap-object "${_source}"
            "${CMAKE_CURRENT_SOURCE_DIR}/lib/core/compiler/incremental_plan.esk"
            "${CMAKE_CURRENT_SOURCE_DIR}/lib/core/compiler/scalar_lower.esk"
        VERBATIM)
    set_source_files_properties("${_object}" PROPERTIES GENERATED TRUE EXTERNAL_OBJECT TRUE)
endforeach()
add_custom_target(eshkol-incremental-bootstrap DEPENDS "${_incremental_plan_object}" "${_incremental_runtime_object}" "${_scalar_lower_object}")
target_sources(eshkol-runtime PRIVATE "${_incremental_runtime_object}")
# Several targets take these objects as sources. Each one depends on the single
# target that produces them, so every generator runs the three commands once
# and the consumers wait for that one run instead of each starting its own.
add_dependencies(eshkol-runtime eshkol-incremental-bootstrap)

# Final native tools register the packaged pass at startup; the seed remains
# the explicit reference backend and no final-tool build retries after refusal.
foreach(_native_tool IN LISTS EXES)
    target_sources(${_native_tool} PRIVATE "${_incremental_runtime_object}")
    add_dependencies(${_native_tool} eshkol-incremental-bootstrap)
    if(ESHKOL_SELF_HOSTED_INCREMENTAL)
        target_sources(${_native_tool} PRIVATE lib/frontend/incremental_plan_host.cpp "${_incremental_plan_object}")
        target_compile_features(${_native_tool} PRIVATE cxx_std_20)
        target_compile_definitions(${_native_tool} PRIVATE ESHKOL_SELF_HOSTED_INCREMENTAL)
    endif()
    if(ESHKOL_SELF_HOSTED_SCALAR_LOWERING)
        target_sources(${_native_tool} PRIVATE lib/frontend/scalar_lowering_host.cpp "${_scalar_lower_object}")
        target_compile_features(${_native_tool} PRIVATE cxx_std_20)
        target_compile_definitions(${_native_tool} PRIVATE ESHKOL_SELF_HOSTED_SCALAR_LOWERING)
    endif()
endforeach()

# ===== Pre-compiled Standard Library =====
# Compile stdlib.esk to stdlib.o/stdlib.bc for faster loading of user programs
set(ESHKOL_STDLIB_TARGET_CPU "" CACHE STRING
    "CPU used only for precompiled stdlib artifacts; empty keeps host-specialized development builds")
set(ESHKOL_STDLIB_TARGET_FEATURES "" CACHE STRING
    "LLVM target features used only for precompiled stdlib artifacts")
set(STDLIB_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/lib/stdlib.esk")
set(STDLIB_OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/stdlib.o")
set(STDLIB_BITCODE "${CMAKE_CURRENT_BINARY_DIR}/stdlib.bc")
set(STDLIB_WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
set(STDLIB_CODEGEN_ENV "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib")

if(NOT "${ESHKOL_STDLIB_TARGET_CPU}" STREQUAL "")
  list(APPEND STDLIB_CODEGEN_ENV
       "ESHKOL_TARGET_CPU=${ESHKOL_STDLIB_TARGET_CPU}"
       "ESHKOL_TARGET_FEATURES=${ESHKOL_STDLIB_TARGET_FEATURES}")
elseif(NOT "${ESHKOL_STDLIB_TARGET_FEATURES}" STREQUAL "")
  list(APPEND STDLIB_CODEGEN_ENV
       "ESHKOL_TARGET_FEATURES=${ESHKOL_STDLIB_TARGET_FEATURES}")
endif()

# stdlib.esk is a thin top-level that (require)s every module in
# lib/core/, lib/math/, lib/signal/, etc.  CMake's DEPENDS list must
# track those transitive sources too — otherwise edits to
# lib/core/json_schema.esk (or any other required module) don't
# trigger a stdlib rebuild and the user gets stale stdlib.o.  Glob
# the union; CONFIGURE_DEPENDS asks CMake to re-glob on every build,
# so newly-added .esk modules are picked up without needing a manual
# `cmake ..` re-run.
file(GLOB_RECURSE STDLIB_TRANSITIVE_SOURCES CONFIGURE_DEPENDS
     "${CMAKE_CURRENT_SOURCE_DIR}/lib/*.esk")

find_package(Python3 REQUIRED COMPONENTS Interpreter)
set(_module_generator "${CMAKE_CURRENT_SOURCE_DIR}/scripts/generate_stdlib_modules.py")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${_module_generator}" "${CMAKE_CURRENT_SOURCE_DIR}/scripts/gen_language_surface.py")
execute_process(COMMAND "${Python3_EXECUTABLE}" -B "${_module_generator}"
    OUTPUT_VARIABLE ESHKOL_STDLIB_MODULES RESULT_VARIABLE _modules_status)
if(NOT _modules_status EQUAL 0)
    message(FATAL_ERROR "Could not generate the installed stdlib module manifest")
endif()
configure_file(cmake/stdlib_modules.inc.in
    "${ESHKOL_GENERATED_INCLUDE_DIR}/eshkol/stdlib_modules.inc" @ONLY)

# The stdlib's identity travels inside stdlib.o and stdlib.bc, so every
# package path carries it automatically with the artifacts. Fingerprint the
# complete source closure (including relative paths) and effective object ABI;
# reconfigure when any input changes so the compiler and generated artifacts
# agree about the expected identity.
set(_stdlib_identity_inputs "${STDLIB_SOURCE};${STDLIB_TRANSITIVE_SOURCES}")
# The source digest describes compatibility of emitted and consumed stdlib
# artifacts, not just the Scheme-level library text. Include the compiler,
# runtime ABI, JIT consumer, and their CMake/configuration inputs so same-release
# codegen or layout changes cannot retain an old identity. Use filesystem globs
# rather than git metadata so source archives configure identically.
file(GLOB_RECURSE _stdlib_identity_native_inputs CONFIGURE_DEPENDS
     "${CMAKE_CURRENT_SOURCE_DIR}/inc/eshkol/*"
     "${CMAKE_CURRENT_SOURCE_DIR}/lib/backend/*"
     "${CMAKE_CURRENT_SOURCE_DIR}/lib/core/*"
     "${CMAKE_CURRENT_SOURCE_DIR}/lib/repl/*"
     "${CMAKE_CURRENT_SOURCE_DIR}/cmake/*")
file(GLOB _stdlib_identity_config_inputs CONFIGURE_DEPENDS
     "${CMAKE_CURRENT_SOURCE_DIR}/CMakeLists.txt")
list(APPEND _stdlib_identity_inputs
     ${_stdlib_identity_native_inputs}
     ${_stdlib_identity_config_inputs}
     "${CMAKE_CURRENT_SOURCE_DIR}/exe/eshkol-run.cpp")
list(REMOVE_DUPLICATES _stdlib_identity_inputs)
list(SORT _stdlib_identity_inputs)
set(_stdlib_identity_source_material "")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
     ${_stdlib_identity_inputs})
foreach(_stdlib_input IN LISTS _stdlib_identity_inputs)
  file(SHA256 "${_stdlib_input}" _stdlib_input_sha256)
  file(RELATIVE_PATH _stdlib_input_relative
       "${CMAKE_CURRENT_SOURCE_DIR}" "${_stdlib_input}")
  string(APPEND _stdlib_identity_source_material
         "${_stdlib_input_relative}:${_stdlib_input_sha256}\n")
endforeach()
string(APPEND _stdlib_identity_source_material
       "${ESHKOL_STDLIB_MODULES}"
       "toolchain:c=${CMAKE_C_COMPILER_ID}-${CMAKE_C_COMPILER_VERSION};"
       "cxx=${CMAKE_CXX_COMPILER_ID}-${CMAKE_CXX_COMPILER_VERSION};"
       "llvm=${LLVM_PACKAGE_VERSION}\n")
string(SHA256 ESHKOL_STDLIB_SOURCE_FINGERPRINT
       "${_stdlib_identity_source_material}")
if(ESHKOL_MEMORY_ABI_V2)
  set(ESHKOL_STDLIB_IDENTITY_ABI "object-abi-v2")
else()
  set(ESHKOL_STDLIB_IDENTITY_ABI "object-abi-v1")
endif()
set(ESHKOL_STDLIB_RELEASE_STRING "${ESHKOL_RELEASE_VERSION}")
string(REGEX REPLACE "[^A-Za-z0-9_]" "_" ESHKOL_STDLIB_IDENTITY_RELEASE
       "${ESHKOL_STDLIB_RELEASE_STRING}")
string(REGEX REPLACE "[^A-Za-z0-9_]" "_" ESHKOL_STDLIB_IDENTITY_ABI_SYMBOL
       "${ESHKOL_STDLIB_IDENTITY_ABI}")
set(ESHKOL_STDLIB_IDENTITY_SYMBOL
    "eshkol_stdlib_identity_release_${ESHKOL_STDLIB_IDENTITY_RELEASE}_abi_${ESHKOL_STDLIB_IDENTITY_ABI_SYMBOL}_source_${ESHKOL_STDLIB_SOURCE_FINGERPRINT}")
configure_file(cmake/stdlib_identity.h.in
    "${ESHKOL_GENERATED_INCLUDE_DIR}/eshkol/stdlib_identity_config.h" @ONLY)

if(WIN32)
  set(STDLIB_CODEGEN_LAUNCHER)
else()
  # Runs eshkol-run under a raised, finite stack limit (the script explains
  # why). A script file rather than an inline `sh -c` body: CMake splits a
  # variable on the semicolons a shell script is full of.
  set(STDLIB_CODEGEN_LAUNCHER sh "${CMAKE_CURRENT_SOURCE_DIR}/scripts/lib/stack_limit_exec.sh")
endif()

set(ESHKOL_STDLIB_OPT_LEVEL "1" CACHE STRING
    "Optimization level passed to eshkol-run when building stdlib.o (0-3; default 1 avoids multi-minute -O2 compile times on monolithic stdlib)")

add_custom_command(
  OUTPUT ${STDLIB_OUTPUT}
  BYPRODUCTS ${STDLIB_BITCODE}
  # On POSIX hosts the compiler runs under a raised, finite stack limit
  # (scripts/lib/stack_limit_exec.sh explains why; user programs retain the
  # ordinary guarded limit). A Windows build must not depend on an `sh` being
  # on PATH: the hosted runners happen to carry one, a plain Windows node does
  # not, and the stack request has no meaning there anyway (Windows sizes the
  # thread stack at link time).
  # The compiler finds the trusted stdlib root separately from ESHKOL_PATH.
  # Name the shipped modules explicitly for builds outside the checkout.
  COMMAND ${CMAKE_COMMAND} -E env ${STDLIB_CODEGEN_ENV}
          "ESHKOL_LIB_DIR=${CMAKE_CURRENT_SOURCE_DIR}/lib"
          ${STDLIB_CODEGEN_LAUNCHER}
          $<TARGET_FILE:eshkol-run> -O ${ESHKOL_STDLIB_OPT_LEVEL} --shared-lib -c -o "${CMAKE_CURRENT_BINARY_DIR}/stdlib"
          --embed-stdlib-identity=${ESHKOL_STDLIB_IDENTITY_SYMBOL} "${STDLIB_SOURCE}"
          # -c pins the library-mode OBJECT flavour: stdlib.o/stdlib.bc are
          # linked into every user binary and loaded by the REPL JIT, so this
          # edge wants a relocatable object, not the loadable shared library
          # `--shared-lib` produces on its own.
  DEPENDS eshkol-run ${STDLIB_SOURCE} ${STDLIB_TRANSITIVE_SOURCES}
  WORKING_DIRECTORY ${STDLIB_WORKING_DIRECTORY}
  COMMENT "Compiling standard library to ${STDLIB_OUTPUT}"
  VERBATIM
)

add_custom_target(stdlib ALL DEPENDS ${STDLIB_OUTPUT})

if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run AND NOT WIN32)
  find_program(ESHKOL_STDLIB_IDENTITY_LLVM_AS
      NAMES llvm-as-${ESHKOL_REQUIRED_LLVM_MAJOR} llvm-as
      HINTS ${LLVM_TOOLS_BINARY_DIR} "${ESHKOL_LLVM_ROOT}/bin")
  find_program(ESHKOL_STDLIB_IDENTITY_LLC
      NAMES llc-${ESHKOL_REQUIRED_LLVM_MAJOR} llc
      HINTS ${LLVM_TOOLS_BINARY_DIR} "${ESHKOL_LLVM_ROOT}/bin")
  if(NOT ESHKOL_STDLIB_IDENTITY_LLVM_AS)
    set(ESHKOL_STDLIB_IDENTITY_LLVM_AS "")
  endif()
  if(NOT ESHKOL_STDLIB_IDENTITY_LLC)
    set(ESHKOL_STDLIB_IDENTITY_LLC "")
  endif()
  add_test(NAME stdlib_identity_compatibility
      COMMAND bash
          "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/stdlib_identity_test.sh"
          "$<TARGET_FILE:eshkol-run>"
          "${ESHKOL_STDLIB_IDENTITY_SYMBOL}"
          "${ESHKOL_STDLIB_IDENTITY_RELEASE}"
          "${ESHKOL_STDLIB_IDENTITY_ABI_SYMBOL}"
          "${ESHKOL_STDLIB_SOURCE_FINGERPRINT}"
          "${CMAKE_CURRENT_BINARY_DIR}"
          "${ESHKOL_STDLIB_IDENTITY_LLVM_AS}"
          "${ESHKOL_STDLIB_IDENTITY_LLC}")
  set_tests_properties(stdlib_identity_compatibility PROPERTIES TIMEOUT 180)
endif()

if(ESHKOL_BUILD_TESTS AND NOT WIN32)
  add_test(NAME memory_compile_refusal_contract
      COMMAND bash
          "${CMAKE_CURRENT_SOURCE_DIR}/tests/memory/memory_compile_refusal_contract_test.sh")
  set_tests_properties(memory_compile_refusal_contract PROPERTIES TIMEOUT 20)
endif()

# Install stdlib artifacts to lib directory.  The REPL prefers stdlib.bc so
# stdlib and later REPL batches share the same ORC IR compilation pipeline;
# stdlib.o remains available for legacy/load-time fallback paths.
install(FILES ${STDLIB_OUTPUT} ${STDLIB_BITCODE} DESTINATION ${CMAKE_INSTALL_LIBDIR}/eshkol)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/release-tag" DESTINATION ${CMAKE_INSTALL_DATADIR}/eshkol)
install(FILES lib/tensorcore.esk DESTINATION ${CMAKE_INSTALL_DATADIR}/eshkol/lib)
install(FILES inc/eshkol/tensorcore_adapter.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/eshkol)
install(FILES inc/eshkol/agent_platform.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/eshkol)
install(FILES inc/eshkol/eshkol_ffi.h
              inc/eshkol/eshkol.h
              inc/eshkol/memory_abi_v2.h
              inc/eshkol/abi_fingerprint.h
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/eshkol)
install(FILES inc/eshkol/core/tensor_view.h
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/eshkol/core)
install(FILES inc/eshkol/frontend/module_interface.h
              inc/eshkol/frontend/interop_emit.h
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/eshkol/frontend)
install(FILES inc/eshkol/types/witness_reflection.h
              inc/eshkol/types/post_cubical.h
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/eshkol/types)
install(FILES inc/eshkol/backend/tensorcore_codegen.h
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/eshkol/backend)

# ── find_package(Eshkol) consumer contract (BI-29) ──────────────────────
# cmake/FindEshkol.cmake and docs/BUILD_INTEGRATION.md already document
# `find_package(Eshkol REQUIRED)` + `include(EshkolCompile)` against
# <prefix>/share/eshkol/cmake/ as the one downstream discovery path (a
# Find module, not a generated Config package — kept as the single
# contract rather than adding a second, divergent EshkolConfig.cmake).
# Before this block, `cmake --install` shipped neither the two cmake/
# modules FindEshkol.cmake itself says every packaging pipeline installs,
# nor the eshkol-runtime archive, nor the lib/*.esk module sources
# Eshkol_STDLIB_MODULE_DIR searches for — only the release workflow and the
# homebrew formula staged those by hand, so an install from source (the
# path this repository's own build documents) could not satisfy
# find_package(Eshkol)'s REQUIRED_VARS.
if(TARGET eshkol-runtime)
  install(TARGETS eshkol-runtime ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}/eshkol)
endif()
if(TARGET eshkol-vm-static)
  install(TARGETS eshkol-vm-static eshkol-vm-embed
          ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}/eshkol
          LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}/eshkol
          RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
  install(FILES "${CMAKE_CURRENT_BINARY_DIR}/EshkolVmLink.cmake"
          DESTINATION ${CMAKE_INSTALL_DATADIR}/eshkol/cmake)
  install(FILES inc/eshkol/backend/vm.h inc/eshkol/backend/vm_limits.h
          DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/eshkol/backend)
endif()
install(FILES cmake/FindEshkol.cmake cmake/EshkolCompile.cmake
        DESTINATION ${CMAKE_INSTALL_DATADIR}/eshkol/cmake)
# The full (require ...)/(import ...) module-source tree, preserving lib/'s
# relative layout, so Eshkol_STDLIB_MODULE_DIR (share/eshkol/lib) resolves
# stdlib.esk AND every module stdlib.esk (require)s (core.manifold included)
# from an installed prefix, not just the entry file.
install(DIRECTORY lib/ DESTINATION ${CMAKE_INSTALL_DATADIR}/eshkol/lib
        FILES_MATCHING PATTERN "*.esk")

# pkg-config module for non-CMake consumers (`pkg-config eshkol --libs
# --cflags`), generated at configure time so its link line matches
# Eshkol::eshkol's INTERFACE_LINK_LIBRARIES on this platform exactly (same
# two-archive / stdlib.o contract FindEshkol.cmake documents, just reached
# through pkg-config instead of find_package()).
set(ESHKOL_PC_EXTRA_LIBS "")
if(APPLE)
  set(ESHKOL_PC_EXTRA_LIBS
      "-framework Accelerate -framework Metal -framework MetalPerformanceShaders -framework Foundation -framework Security -framework CoreFoundation -lobjc")
elseif(WIN32)
  set(ESHKOL_PC_EXTRA_LIBS "-lbcrypt -lws2_32")
endif()
set(ESHKOL_PC_ABI_CFLAGS "")
if(ESHKOL_MEMORY_ABI_V2)
  set(ESHKOL_PC_ABI_CFLAGS "-DESHKOL_MEMORY_ABI_V2_ENABLED=1")
endif()
configure_file(cmake/eshkol.pc.in ${CMAKE_CURRENT_BINARY_DIR}/eshkol.pc @ONLY)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/eshkol.pc
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/pkgconfig)

# v1.4.1 Packaged Embedding SDK pkg-config descriptor (eshkol-ffi.pc).
if(APPLE)
  set(ESHKOL_FFI_PC_LIBS
      "-Wl,-force_load,\${libdir}/libeshkol-evaluator-compiler.a -Wl,-force_load,\${libdir}/libeshkol-repl-lib.a -L\${libdir}/runtime-deps -lLLVM -lncurses -lc++")
elseif(WIN32)
  set(ESHKOL_FFI_PC_LIBS
      "-L\${libdir} -leshkol-evaluator-compiler -leshkol-repl-lib")
else()
  set(ESHKOL_FFI_PC_LIBS
      "-Wl,--whole-archive \${libdir}/libeshkol-evaluator-compiler.a \${libdir}/libeshkol-repl-lib.a -Wl,--no-whole-archive -ldl -lpthread -lm -lstdc++")
endif()
configure_file(cmake/eshkol-ffi.pc.in ${CMAKE_CURRENT_BINARY_DIR}/eshkol-ffi.pc @ONLY)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/eshkol-ffi.pc
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/pkgconfig)

message(STATUS "Standard library will be pre-compiled to: ${STDLIB_OUTPUT} and ${STDLIB_BITCODE}")
if(NOT "${ESHKOL_STDLIB_TARGET_CPU}" STREQUAL "")
  message(STATUS
      "Precompiled standard library target: CPU=${ESHKOL_STDLIB_TARGET_CPU}, features='${ESHKOL_STDLIB_TARGET_FEATURES}'")
endif()

# ===== REPL Support =====
# Optional REPL with JIT execution

option(BUILD_REPL "Build the interactive REPL" ON)

if(REPL_SRC)
  # REPL library
  add_library(eshkol-repl-lib STATIC ${REPL_SRC})
  install(TARGETS eshkol-repl-lib ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}/eshkol)
  if(TARGET eshkol-static AND TARGET eshkol-repl-lib)
    install(FILES "$<TARGET_FILE:eshkol-static>" DESTINATION ${CMAKE_INSTALL_LIBDIR}/eshkol
            RENAME "${CMAKE_STATIC_LIBRARY_PREFIX}eshkol-evaluator-compiler${CMAKE_STATIC_LIBRARY_SUFFIX}")
    if(WIN32)
      install(FILES "${CMAKE_BINARY_DIR}/eshkol-run_runtime_exports.def"
              DESTINATION ${CMAKE_INSTALL_LIBDIR}/eshkol RENAME eshkol-evaluator-runtime.def)
    endif()
  endif()

  target_include_directories(eshkol-repl-lib
    PUBLIC
      $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/inc/>
    PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/lib/repl
  )

  # REPL needs LLVM ORC JIT components
  target_compile_options(eshkol-repl-lib PRIVATE ${LLVM_CXXFLAGS_LIST})
  target_compile_definitions(eshkol-repl-lib PRIVATE ESHKOL_LLVM_BACKEND_ENABLED)

  eshkol_target_llvm_includes(eshkol-repl-lib)

  if(LLVM_LIBRARY_DIRS)
    target_link_directories(eshkol-repl-lib PRIVATE ${LLVM_LIBRARY_DIRS})
  endif()

  # Link against main compiler library and LLVM
  target_link_libraries(eshkol-repl-lib PUBLIC eshkol-static ${ESHKOL_EXTRA_LINK_LIBS} ${LLVM_LIBS_LIST} ${LLVM_SYSTEM_LIBS_LIST})

  # REPL executable (only if we have the source)
  if(BUILD_REPL AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/exe/eshkol-repl.cpp")
    add_executable(eshkol-repl exe/eshkol-repl.cpp)

    target_compile_options(eshkol-repl PRIVATE ${LLVM_CXXFLAGS_LIST})
    target_compile_definitions(eshkol-repl PRIVATE ESHKOL_LLVM_BACKEND_ENABLED)
    target_include_directories(eshkol-repl PRIVATE inc/)

    eshkol_target_llvm_includes(eshkol-repl)

    if(LLVM_LIBRARY_DIRS)
      target_link_directories(eshkol-repl PRIVATE ${LLVM_LIBRARY_DIRS})
    endif()

    # Find readline library (optional but recommended)
    find_library(READLINE_LIBRARY readline)
    if(READLINE_LIBRARY)
      message(STATUS "Found readline: ${READLINE_LIBRARY}")
      target_link_libraries(eshkol-repl PRIVATE ${READLINE_LIBRARY})
      target_compile_definitions(eshkol-repl PRIVATE HAVE_READLINE)
    else()
      message(WARNING "readline not found - REPL will use basic input (no history)")
    endif()

    target_link_libraries(eshkol-repl PRIVATE eshkol-repl-lib ${ESHKOL_EXTRA_LINK_LIBS})

    # Force-load ALL symbols from eshkol-static into the REPL binary.
    # Without this, the macOS linker dead-strips archive members that aren't
    # directly referenced (e.g. XLA runtime) but ARE needed by JIT-compiled
    # code at runtime. Combined with -export_dynamic below, this makes
    # DynamicLibrarySearchGenerator auto-resolve ALL runtime symbols.
    if(APPLE)
      target_link_options(eshkol-repl PRIVATE
        "-Wl,-force_load" "$<TARGET_FILE:eshkol-static>")
    elseif(WIN32 AND ESHKOL_USING_MSVC)
      # The generated /DEF table names every bounded JIT-visible runtime
      # symbol. lld-link treats those exports as references and extracts the
      # defining archive members, so force-loading the LLVM-bearing compiler
      # archive is both unnecessary and incorrect.
    elseif(WIN32)
      # MSYS2/MinGW GNU driver: whole-archive the runtime so every object
      # (incl. JIT-only-referenced runtime helpers) is pulled into the exe,
      # matching the macOS -force_load / Linux --whole-archive behaviour.
      target_link_options(eshkol-repl PRIVATE
        "-Wl,--whole-archive" "$<TARGET_FILE:eshkol-static>" "-Wl,--no-whole-archive")
    else()
      target_link_options(eshkol-repl PRIVATE
        "-Wl,--whole-archive" "$<TARGET_FILE:eshkol-static>" "-Wl,--no-whole-archive")
    endif()

    # Export the runtime symbols so the in-process JIT can resolve host symbols
    # via DynamicLibrarySearchGenerator::GetForCurrentProcess.
    if(APPLE)
      target_link_options(eshkol-repl PRIVATE "-Wl,-export_dynamic")
    elseif(WIN32 AND ESHKOL_USING_MSVC)
      # The bounded export table is attached after eshkol-agent-ffi exists, so
      # generated agent modules and core runtime calls share one PE namespace.
    elseif(WIN32)
      # PE/COFF: export only the bounded Eshkol runtime namespace via a
      # generated .def (--export-all-symbols overflows the 65535 PE export
      # limit because the exe statically links all of LLVM).
      # The unified runtime export table is attached after optional agent FFI.
    else()
      target_link_options(eshkol-repl PRIVATE "-Wl,--export-dynamic")
    endif()

    # Install REPL executable
    install(TARGETS eshkol-repl DESTINATION bin)

    message(STATUS "REPL build enabled - target: eshkol-repl")
  endif()

  # ===== Link eshkol-run with REPL library for -e/--eval JIT support =====
  # This must come after eshkol-repl-lib is defined
  foreach(_jit_host IN ITEMS eshkol-run eshkol-bootstrap)
  target_link_libraries(${_jit_host} PRIVATE eshkol-repl-lib)

  # Agent FFI linkage is applied AFTER the eshkol-agent-ffi target is
  # defined (see the block at the end of the agent-FFI section further
  # down). At this point in the file the target doesn't exist yet, so
  # if(TARGET …) would evaluate false and silently drop the linkage.
  # Force-load eshkol-static for JIT symbol resolution (same as REPL).
  # Also force-load eshkol-repl-lib so its strong eval_bridge_impl.cpp
  # overrides (eshkol_eval_jit_get_*) beat the weak defaults in
  # eshkol-static. Without force_load, ld64 skips the TU because no
  # *other* symbol references it.
  if(APPLE)
    # ld64's -force_load only applies to the single archive that
    # immediately follows it. Combining the flag with two paths on the
    # same line still force-loads only the first archive. Use the
    # comma-prefixed -Wl,-force_load,PATH form so each archive gets its
    # own flag. This matters for eshkol-repl-lib: its eval_bridge_impl
    # TU has a static constructor that registers bridge pointers with
    # eshkol-static, but with only `eshkol_eval_bridge_linked` as an
    # external symbol the archive gets dead-stripped without
    # force_load.
    target_link_options(${_jit_host} PRIVATE
      "-Wl,-force_load,$<TARGET_FILE:eshkol-static>"
      "-Wl,-force_load,$<TARGET_FILE:eshkol-repl-lib>")
    # NOTE: agent-ffi force_load is applied separately AFTER the
    # eshkol-agent-ffi target is defined later in this file (line
    # 1467+ area). See the matching block at the bottom of the agent
    # FFI section. This split is because `if(TARGET eshkol-agent-ffi)`
    # here evaluates at configure time and the target doesn't exist
    # yet.
    target_link_options(${_jit_host} PRIVATE "-Wl,-export_dynamic")
    # 512MB stack for deep recursion (main thread stack set at link time on macOS)
    target_link_options(${_jit_host} PRIVATE "-Wl,-stack_size,0x20000000")
    target_link_options(${_jit_host} PRIVATE "-Wl,-bind_at_load")
  elseif(WIN32 AND ESHKOL_USING_MSVC)
    # The bounded /DEF table attached after the agent target exists performs
    # both precise archive retention and PE export.  Do not /WHOLEARCHIVE the
    # compiler archives: that defeats the bounded design. LLVM target
    # initializers are ordinary references to the same static LLVM instance.
  elseif(WIN32)
    # MSYS2/MinGW GNU driver: mirror the macOS/Linux path so the in-process
    # JIT (used by `-r` and -e/--eval) can resolve every host runtime symbol.
    # whole-archive pulls in the full runtime closure (incl. eval_bridge
    # overrides + JIT-only helpers); the generated .def exports exactly the
    # Eshkol runtime namespace so GetForCurrentProcess resolves them. PE does
    # not export symbols by default — see cmake/gen_runtime_def.cmake.
    target_link_options(${_jit_host} PRIVATE
      "-Wl,--whole-archive"
      "$<TARGET_FILE:eshkol-static>"
      "$<TARGET_FILE:eshkol-repl-lib>"
      "-Wl,--no-whole-archive")
    # The unified runtime export table is attached after optional agent FFI.
  else()
    target_link_options(${_jit_host} PRIVATE
      "-Wl,--whole-archive"
      "$<TARGET_FILE:eshkol-static>"
      "$<TARGET_FILE:eshkol-repl-lib>"
      "-Wl,--no-whole-archive")
    target_link_options(${_jit_host} PRIVATE "-Wl,--export-dynamic")
    # 512MB stack for deep recursion
    target_link_options(${_jit_host} PRIVATE "-Wl,-z,stack-size=536870912")
    # Linker hardening: full RELRO + immediate binding
    target_link_options(${_jit_host} PRIVATE "-Wl,-z,relro" "-Wl,-z,now")
  endif()

  endforeach()

  # Linux binary releases may stage runtime dependencies under
  # lib/eshkol/runtime-deps (none today: the image codecs are built into the
  # runtime).  Keep the tools relocatable: the same binaries use distro
  # libraries in the build tree, then resolve any packaged SONAMEs through
  # this relative RUNPATH after archive extraction.  Generated AOT/cache
  # executables receive an absolute path to the relocated directory at link
  # time via platform_runtime.cpp.
  if(UNIX AND NOT APPLE)
    set(_eshkol_packaged_runtime_rpath
        "\$ORIGIN/../lib:\$ORIGIN/../lib/eshkol/runtime-deps")
    set_property(TARGET eshkol-run APPEND PROPERTY
        BUILD_RPATH "${_eshkol_packaged_runtime_rpath}")
    set_property(TARGET eshkol-run APPEND PROPERTY
        INSTALL_RPATH "${_eshkol_packaged_runtime_rpath}")
    if(TARGET eshkol-repl)
      set_property(TARGET eshkol-repl APPEND PROPERTY
          BUILD_RPATH "${_eshkol_packaged_runtime_rpath}")
      set_property(TARGET eshkol-repl APPEND PROPERTY
          INSTALL_RPATH "${_eshkol_packaged_runtime_rpath}")
    endif()
  elseif(APPLE)
    # Keep Darwin packaged tools relocatable so staged providers
    # (libquantumsim, libtensorcore, libeshkol-vm-embed) resolve from the
    # relocated package before any host/developer SDK path.
    set(_eshkol_packaged_runtime_rpath
        "@executable_path/../lib;@executable_path/../lib/eshkol/runtime-deps")
    set_property(TARGET eshkol-run APPEND PROPERTY
        INSTALL_RPATH "${_eshkol_packaged_runtime_rpath}")
    if(TARGET eshkol-repl)
      set_property(TARGET eshkol-repl APPEND PROPERTY
          INSTALL_RPATH "${_eshkol_packaged_runtime_rpath}")
    endif()
  endif()
  message(STATUS "eshkol-run linked with REPL JIT for -e/--eval support")

  # Install compiler executable
  install(TARGETS eshkol-run DESTINATION bin)
endif()

# ===== Package Manager =====
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tools/pkg/eshkol_pkg.cpp")
    message(STATUS "Building package manager: eshkol-pkg")

    add_executable(eshkol-pkg tools/pkg/eshkol_pkg.cpp)
    target_compile_features(eshkol-pkg PRIVATE cxx_std_17)
    target_include_directories(eshkol-pkg PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/inc)

    install(TARGETS eshkol-pkg DESTINATION bin)

    if(ESHKOL_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/pkg/path_validation_test.cpp")
        add_executable(eshkol-pkg-path-validation-test tests/pkg/path_validation_test.cpp)
        target_compile_features(eshkol-pkg-path-validation-test PRIVATE cxx_std_17)
        target_include_directories(eshkol-pkg-path-validation-test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/inc)
        add_test(
            NAME eshkol-pkg-path-validation
            COMMAND eshkol-pkg-path-validation-test $<TARGET_FILE:eshkol-pkg>
        )
    endif()

    if(ESHKOL_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/pkg/command_injection_test.cpp")
        add_executable(eshkol-pkg-command-injection-test tests/pkg/command_injection_test.cpp)
        target_compile_features(eshkol-pkg-command-injection-test PRIVATE cxx_std_17)
        target_include_directories(eshkol-pkg-command-injection-test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/inc)
        add_test(
            NAME eshkol-pkg-command-injection
            COMMAND eshkol-pkg-command-injection-test $<TARGET_FILE:eshkol-pkg>
        )
    endif()

    if(ESHKOL_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/pkg/subprocess_timeout_test.cpp")
        add_executable(eshkol-pkg-subprocess-timeout-test tests/pkg/subprocess_timeout_test.cpp)
        target_compile_features(eshkol-pkg-subprocess-timeout-test PRIVATE cxx_std_17)
        target_include_directories(eshkol-pkg-subprocess-timeout-test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/inc)
        add_test(
            NAME eshkol-pkg-subprocess-timeout
            COMMAND eshkol-pkg-subprocess-timeout-test
        )
    endif()
endif()

# ===== LSP Server =====
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tools/lsp/eshkol_lsp.cpp")
    message(STATUS "Building LSP server: eshkol-lsp")

    add_executable(eshkol-lsp tools/lsp/eshkol_lsp.cpp)
    target_compile_features(eshkol-lsp PRIVATE cxx_std_20)
    target_include_directories(eshkol-lsp PRIVATE inc/)
    target_link_libraries(eshkol-lsp PRIVATE eshkol-workspace)

    install(TARGETS eshkol-lsp DESTINATION bin)
endif()

