# ─────────────────────────────────────────────────────────────────────────
# FindEshkol.cmake — canonical downstream CMake discovery module.
#
# This is the ONE Find module Eshkol ships and packages (homebrew + the
# GitHub release tarball both install it under
# <prefix>/share/eshkol/cmake/FindEshkol.cmake), so a downstream project's
# own guess at library names can never drift from the real, current
# packaging layout the way a hand-rolled Find module can. Add the installed
# cmake directory to CMAKE_MODULE_PATH and call find_package(Eshkol):
#
#   list(APPEND CMAKE_MODULE_PATH "<prefix>/share/eshkol/cmake")
#   find_package(Eshkol REQUIRED)
#   include(EshkolCompile)   # eshkol_compile_executable() / eshkol_compile_library()
#
# Result variables:
#   Eshkol_FOUND             — TRUE if a usable install was located
#   Eshkol_VERSION           — version reported by `eshkol-run --version`
#   Eshkol_COMPILER          — path to the eshkol-run driver
#   Eshkol_LIBRARY           — path to the runtime archive (libeshkol-runtime.a /
#                              eshkol-runtime.lib) that a COMPILED PROGRAM links
#                              against — NOT the compiler/tool aggregate (see
#                              "Two archives, two audiences" below)
#   Eshkol_STDLIB_OBJECT     — path to stdlib.o (see "Every program needs
#                              stdlib.o" below)
#   Eshkol_STDLIB_MODULE_DIR — <prefix>/share/eshkol/lib, the (require ...)/
#                              (import ...) module-source root
#
# Imported target:
#   Eshkol::eshkol           — link this from a target holding .o files that
#                              eshkol-run --emit-object produced. Carries the
#                              runtime archive, stdlib.o, and (on Apple) the
#                              system frameworks the runtime needs as its
#                              INTERFACE_LINK_LIBRARIES, so one
#                              target_link_libraries(... Eshkol::eshkol) is a
#                              complete, working link line — see
#                              cmake/EshkolCompile.cmake, which links every
#                              eshkol_compile_executable()/eshkol_compile_library()
#                              target against this automatically when it
#                              exists.
#
# Hints (CMake variable or environment variable):
#   Eshkol_ROOT / ESHKOL_ROOT — override search root (checked first)
#
# ── Two archives, two audiences ─────────────────────────────────────────
# Source builds produce TWO static archives that are easy to confuse because
# both spell "eshkol":
#
#   eshkol-runtime  — the lean hosted runtime (arena, tagged values, printer,
#                      AD tower) that CODE eshkol-run COMPILES links against.
#                      This is Eshkol_LIBRARY / Eshkol::eshkol.
#   eshkol-static   — the compiler/tool aggregate (parser, HoTT checker,
#                      LLVM codegen, the whole eshkol-run binary's own
#                      internals) used when embedding the COMPILER itself,
#                      not for linking a generated program.
#
# Official v1.4.1+ packages ship BOTH the generated-program runtime surface
# (`Eshkol::eshkol` / `eshkol.pc`) AND the packaged Embedding SDK
# (`Eshkol::ffi`, `Eshkol::vm`, `Eshkol::vm_embed`, `eshkol-ffi.pc`, public
# headers under `include/eshkol/`, and `EshkolFfiLink.cmake` carrying the
# exact LLVM/platform link contract). See docs/api/eshkol_ffi.md.
#
# A find_library() call that accepts bare names like "eshkol-static" or
# "libeshkol" as a stand-in for "the Eshkol library" can silently resolve to
# the wrong one — eshkol-static is really the compiler-and-a-half archive
# and a normal downstream program should never need it. This module only
# ever looks for eshkol-runtime under its own name for Eshkol_LIBRARY.
#
# ── Every program needs stdlib.o ────────────────────────────────────────
# Every eshkol-run-compiled program calls __eshkol_lib_init__ from its
# native `main`, whether or not it `(require stdlib)` — codegen only ever
# DEFINES that symbol inside stdlib.o. A downstream link line that carries
# the runtime archive but not stdlib.o fails at link time with an undefined
# `__eshkol_lib_init__` reference no matter how trivial the compiled
# program is. Eshkol::eshkol's INTERFACE_LINK_LIBRARIES therefore always
# includes Eshkol_STDLIB_OBJECT, unconditionally.
# ─────────────────────────────────────────────────────────────────────────
include(FindPackageHandleStandardArgs)

set(_eshkol_search_roots)
foreach(_v Eshkol_ROOT ESHKOL_ROOT)
  if(DEFINED ${_v} AND NOT "${${_v}}" STREQUAL "")
    list(APPEND _eshkol_search_roots "${${_v}}")
  endif()
  if(DEFINED ENV{${_v}} AND NOT "$ENV{${_v}}" STREQUAL "")
    list(APPEND _eshkol_search_roots "$ENV{${_v}}")
  endif()
endforeach()

# Same system prefixes lib/core/platform_runtime.cpp's install_library_roots()
# / install_module_roots() fall back to at runtime — kept in sync so a
# find_package(Eshkol) success implies eshkol-run's OWN resolution will also
# succeed from the same prefix, and vice versa.
list(APPEND _eshkol_search_roots
  /usr/local
  /usr
  /opt/homebrew)

find_program(Eshkol_COMPILER
  NAMES eshkol-run
  HINTS ${_eshkol_search_roots}
  PATH_SUFFIXES bin
  DOC "Eshkol compiler driver (eshkol-run)")

find_library(Eshkol_LIBRARY
  NAMES eshkol-runtime
  HINTS ${_eshkol_search_roots}
  PATH_SUFFIXES lib lib/eshkol
  DOC "Eshkol hosted runtime archive (links a COMPILED PROGRAM, not the compiler)")

find_library(Eshkol_VM_LIBRARY
  NAMES eshkol-vm
  HINTS ${_eshkol_search_roots}
  PATH_SUFFIXES lib lib/eshkol
  DOC "Eshkol embeddable C11 VM archive")

find_library(Eshkol_VM_EMBED_LIBRARY
  NAMES eshkol-vm-embed
  HINTS ${_eshkol_search_roots}
  PATH_SUFFIXES lib lib/eshkol
  DOC "Loadable Eshkol VM for in-process interpreter hosts")

find_path(Eshkol_VM_INCLUDE_DIR
  NAMES eshkol/backend/vm.h
  HINTS ${_eshkol_search_roots}
  PATH_SUFFIXES include
  DOC "Eshkol embeddable VM header")

find_path(Eshkol_FFI_INCLUDE_DIR
  NAMES eshkol/eshkol_ffi.h
  HINTS ${_eshkol_search_roots}
  PATH_SUFFIXES include
  DOC "Eshkol C FFI / JIT Embedding SDK header")

find_library(Eshkol_COMPILER_ARCHIVE
  NAMES eshkol-evaluator-compiler eshkol-static
  HINTS ${_eshkol_search_roots}
  PATH_SUFFIXES lib lib/eshkol
  DOC "Eshkol compiler/JIT embedding static archive")

find_library(Eshkol_REPL_LIBRARY
  NAMES eshkol-repl-lib
  HINTS ${_eshkol_search_roots}
  PATH_SUFFIXES lib lib/eshkol
  DOC "Eshkol REPL/eval-bridge static archive (force-loaded for BridgeRegistrar)")

find_file(Eshkol_STDLIB_OBJECT
  NAMES stdlib.o
  HINTS ${_eshkol_search_roots}
  PATH_SUFFIXES lib lib/eshkol
  DOC "Precompiled stdlib object — every compiled program's main() calls into it")

find_file(Eshkol_STDLIB_BITCODE
  NAMES stdlib.bc
  HINTS ${_eshkol_search_roots}
  PATH_SUFFIXES lib lib/eshkol
  DOC "Portable LLVM bitcode form of the stdlib (JIT / -r path)")

find_path(Eshkol_STDLIB_MODULE_DIR
  NAMES stdlib.esk
  HINTS ${_eshkol_search_roots}
  PATH_SUFFIXES share/eshkol/lib
  DOC "Eshkol (require ...)/(import ...) module-source root")

set(Eshkol_VERSION "")
if(Eshkol_COMPILER)
  execute_process(
    COMMAND "${Eshkol_COMPILER}" --version
    OUTPUT_VARIABLE _eshkol_version_out
    ERROR_QUIET
    OUTPUT_STRIP_TRAILING_WHITESPACE
    TIMEOUT 5)
  string(REGEX MATCH "[0-9]+\\.[0-9]+\\.[0-9]+" Eshkol_VERSION "${_eshkol_version_out}")
endif()

find_package_handle_standard_args(Eshkol
  REQUIRED_VARS Eshkol_COMPILER Eshkol_LIBRARY Eshkol_STDLIB_OBJECT Eshkol_STDLIB_MODULE_DIR
  VERSION_VAR   Eshkol_VERSION)

if(Eshkol_FOUND AND NOT TARGET Eshkol::eshkol)
  add_library(Eshkol::eshkol UNKNOWN IMPORTED)
  set_target_properties(Eshkol::eshkol PROPERTIES
    IMPORTED_LOCATION "${Eshkol_LIBRARY}")

  set(_eshkol_interface_link_libraries "${Eshkol_STDLIB_OBJECT}")

  if(APPLE)
    # The default (no GPU/quantum/external-BLAS) build's system-framework
    # closure, verified directly against a fresh default build's link step —
    # see docs/BUILD_INTEGRATION.md. A build with ESHKOL_GPU_BACKEND,
    # ESHKOL_QUANTUM_ENABLED, or an external BLAS turned on links additional
    # libraries this module does not know about; that combination is not
    # covered by the packaged release build and is a documented limitation,
    # not silently unsupported.
    foreach(_eshkol_framework IN ITEMS
        Accelerate Metal MetalPerformanceShaders Foundation
        Security CoreFoundation)
      find_library(_eshkol_${_eshkol_framework}_framework NAMES ${_eshkol_framework})
      if(_eshkol_${_eshkol_framework}_framework)
        list(APPEND _eshkol_interface_link_libraries "${_eshkol_${_eshkol_framework}_framework}")
      endif()
    endforeach()
    list(APPEND _eshkol_interface_link_libraries "-lobjc" "c++")
    # Relocatable macOS TLS packages carry static OpenSSL archives for
    # downstream AOT consumers. Link by package-relative discovery so the
    # consumer does not inherit the runner's Homebrew paths or dylib RPATHs.
    get_filename_component(_eshkol_prefix "${Eshkol_COMPILER}" DIRECTORY)
    get_filename_component(_eshkol_prefix "${_eshkol_prefix}" DIRECTORY)
    set(_eshkol_tls_dir "${_eshkol_prefix}/lib/eshkol/runtime-deps")
    set(_eshkol_found_reloc_tls FALSE)
    foreach(_eshkol_tls_archive IN ITEMS libssl.a libcrypto.a)
      if(EXISTS "${_eshkol_tls_dir}/${_eshkol_tls_archive}" AND
         NOT IS_SYMLINK "${_eshkol_tls_dir}/${_eshkol_tls_archive}")
        list(APPEND _eshkol_interface_link_libraries
          "${_eshkol_tls_dir}/${_eshkol_tls_archive}")
        set(_eshkol_found_reloc_tls TRUE)
      endif()
    endforeach()
    if(NOT _eshkol_found_reloc_tls AND EXISTS "${CMAKE_CURRENT_LIST_DIR}/EshkolFfiLink.cmake")
      include("${CMAKE_CURRENT_LIST_DIR}/EshkolFfiLink.cmake")
      if(_eshkol_ffi_tls_libs)
        list(APPEND _eshkol_interface_link_libraries ${_eshkol_ffi_tls_libs})
      endif()
    endif()
  elseif(WIN32)
    list(APPEND _eshkol_interface_link_libraries bcrypt ws2_32)
  else()
    # GNU ld resolves static archives in a single left-to-right pass.
    # Eshkol::eshkol's IMPORTED_LOCATION (${Eshkol_LIBRARY}) is emitted before
    # INTERFACE_LINK_LIBRARIES (${Eshkol_STDLIB_OBJECT}), so re-list
    # ${Eshkol_LIBRARY} after stdlib.o to satisfy stdlib.o -> runtime symbols.
    list(APPEND _eshkol_interface_link_libraries "${Eshkol_LIBRARY}")
    if(EXISTS "${CMAKE_CURRENT_LIST_DIR}/EshkolFfiLink.cmake")
      include("${CMAKE_CURRENT_LIST_DIR}/EshkolFfiLink.cmake")
      if(_eshkol_ffi_tls_libs)
        list(APPEND _eshkol_interface_link_libraries ${_eshkol_ffi_tls_libs})
      endif()
      if(_eshkol_ffi_extra_libs)
        list(APPEND _eshkol_interface_link_libraries ${_eshkol_ffi_extra_libs})
      endif()
    endif()
    list(APPEND _eshkol_interface_link_libraries stdc++ m pthread ${CMAKE_DL_LIBS})
  endif()

  set_target_properties(Eshkol::eshkol PROPERTIES
    INTERFACE_LINK_LIBRARIES "${_eshkol_interface_link_libraries}")
  if(Eshkol_FFI_INCLUDE_DIR)
    set_target_properties(Eshkol::eshkol PROPERTIES
      INTERFACE_INCLUDE_DIRECTORIES "${Eshkol_FFI_INCLUDE_DIR}")
  endif()
  if(EXISTS "${CMAKE_CURRENT_LIST_DIR}/EshkolFfiLink.cmake")
    include("${CMAKE_CURRENT_LIST_DIR}/EshkolFfiLink.cmake")
    if(_eshkol_ffi_abi_defs)
      set_property(TARGET Eshkol::eshkol APPEND PROPERTY
        INTERFACE_COMPILE_DEFINITIONS "${_eshkol_ffi_abi_defs}")
    endif()
  endif()
endif()

if(Eshkol_FOUND AND Eshkol_VM_EMBED_LIBRARY AND Eshkol_VM_INCLUDE_DIR
   AND NOT TARGET Eshkol::vm_embed)
  add_library(Eshkol::vm_embed UNKNOWN IMPORTED)
  set_target_properties(Eshkol::vm_embed PROPERTIES
    IMPORTED_LOCATION "${Eshkol_VM_EMBED_LIBRARY}"
    INTERFACE_INCLUDE_DIRECTORIES "${Eshkol_VM_INCLUDE_DIR}")
endif()

if(Eshkol_FOUND AND Eshkol_VM_LIBRARY AND Eshkol_VM_INCLUDE_DIR
   AND NOT TARGET Eshkol::vm)
  add_library(Eshkol::vm UNKNOWN IMPORTED)
  set_target_properties(Eshkol::vm PROPERTIES
    IMPORTED_LOCATION "${Eshkol_VM_LIBRARY}"
    INTERFACE_INCLUDE_DIRECTORIES "${Eshkol_VM_INCLUDE_DIR}"
    INTERFACE_LINK_LIBRARIES "Eshkol::eshkol;${CMAKE_DL_LIBS}")
  if(EXISTS "${CMAKE_CURRENT_LIST_DIR}/EshkolVmLink.cmake")
    include("${CMAKE_CURRENT_LIST_DIR}/EshkolVmLink.cmake")
  elseif(APPLE)
    set(_eshkol_vm_cxx_runtime c++)
  elseif(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang" OR CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
    set(_eshkol_vm_cxx_runtime stdc++)
  else()
    set(_eshkol_vm_cxx_runtime "")
  endif()
  if(_eshkol_vm_cxx_runtime)
    set_property(TARGET Eshkol::vm APPEND PROPERTY
      INTERFACE_LINK_LIBRARIES "${_eshkol_vm_cxx_runtime}")
  endif()
  unset(_eshkol_vm_cxx_runtime)
endif()

if(Eshkol_FOUND AND Eshkol_FFI_INCLUDE_DIR AND Eshkol_COMPILER_ARCHIVE AND Eshkol_REPL_LIBRARY
   AND NOT TARGET Eshkol::ffi)
  add_library(Eshkol::ffi INTERFACE IMPORTED)
  set_target_properties(Eshkol::ffi PROPERTIES
    INTERFACE_INCLUDE_DIRECTORIES "${Eshkol_FFI_INCLUDE_DIR}")
  set(_eshkol_ffi_links)
  if(APPLE)
    list(APPEND _eshkol_ffi_links
      "-Wl,-force_load,${Eshkol_COMPILER_ARCHIVE}"
      "-Wl,-force_load,${Eshkol_REPL_LIBRARY}"
      "Eshkol::eshkol"
      "c++")
  elseif(MSVC)
    list(APPEND _eshkol_ffi_links
      "/WHOLEARCHIVE:${Eshkol_COMPILER_ARCHIVE}"
      "/WHOLEARCHIVE:${Eshkol_REPL_LIBRARY}"
      "Eshkol::eshkol")
  else()
    list(APPEND _eshkol_ffi_links
      "-Wl,--whole-archive"
      "${Eshkol_COMPILER_ARCHIVE}"
      "${Eshkol_REPL_LIBRARY}"
      "${Eshkol_LIBRARY}"
      "-Wl,--no-whole-archive"
      "Eshkol::eshkol"
      "${CMAKE_DL_LIBS}"
      "stdc++")
    set_property(TARGET Eshkol::ffi APPEND PROPERTY
      INTERFACE_LINK_OPTIONS "-Wl,--export-dynamic")
  endif()
  if(EXISTS "${CMAKE_CURRENT_LIST_DIR}/EshkolFfiLink.cmake")
    include("${CMAKE_CURRENT_LIST_DIR}/EshkolFfiLink.cmake")
    get_filename_component(_eshkol_ffi_prefix "${Eshkol_COMPILER}" DIRECTORY)
    get_filename_component(_eshkol_ffi_prefix "${_eshkol_ffi_prefix}" DIRECTORY)
    set(_eshkol_sdk_deps_dir "${_eshkol_ffi_prefix}/lib/eshkol/sdk-deps")
    foreach(_dep_name IN LISTS _eshkol_ffi_sdk_dep_archives)
      if(EXISTS "${_eshkol_sdk_deps_dir}/${_dep_name}")
        list(APPEND _eshkol_ffi_links "${_eshkol_sdk_deps_dir}/${_dep_name}")
      endif()
    endforeach()
    if(_eshkol_ffi_llvm_link_dirs)
      set_target_properties(Eshkol::ffi PROPERTIES
        INTERFACE_LINK_DIRECTORIES "${_eshkol_ffi_llvm_link_dirs}")
      if(NOT WIN32)
        set(_eshkol_ffi_rpaths)
        foreach(_ldir IN LISTS _eshkol_ffi_llvm_link_dirs)
          list(APPEND _eshkol_ffi_rpaths "-Wl,-rpath,${_ldir}")
        endforeach()
        set_property(TARGET Eshkol::ffi APPEND PROPERTY
          INTERFACE_LINK_OPTIONS ${_eshkol_ffi_rpaths})
        unset(_eshkol_ffi_rpaths)
      endif()
    endif()
    if(_eshkol_ffi_apple_frameworks)
      list(APPEND _eshkol_ffi_links ${_eshkol_ffi_apple_frameworks})
    endif()
    if(_eshkol_ffi_tls_libs)
      list(APPEND _eshkol_ffi_links ${_eshkol_ffi_tls_libs})
    endif()
    if(_eshkol_ffi_extra_libs)
      list(APPEND _eshkol_ffi_links ${_eshkol_ffi_extra_libs})
    endif()
    if(_eshkol_ffi_llvm_libs)
      list(APPEND _eshkol_ffi_links ${_eshkol_ffi_llvm_libs})
    endif()
    unset(_eshkol_ffi_llvm_link_dirs)
    unset(_eshkol_ffi_llvm_libs)
    unset(_eshkol_ffi_extra_libs)
    unset(_eshkol_ffi_tls_libs)
    unset(_eshkol_ffi_apple_frameworks)
    unset(_eshkol_ffi_sdk_dep_archives)
    unset(_eshkol_ffi_prefix)
    unset(_eshkol_sdk_deps_dir)
  endif()
  set_target_properties(Eshkol::ffi PROPERTIES
    INTERFACE_LINK_LIBRARIES "${_eshkol_ffi_links}")
  unset(_eshkol_ffi_links)
  set(Eshkol_FFI_FOUND TRUE)
endif()

mark_as_advanced(
  Eshkol_COMPILER
  Eshkol_LIBRARY
  Eshkol_STDLIB_OBJECT
  Eshkol_STDLIB_BITCODE
  Eshkol_STDLIB_MODULE_DIR
  Eshkol_VM_LIBRARY
  Eshkol_VM_EMBED_LIBRARY
  Eshkol_VM_INCLUDE_DIR
  Eshkol_FFI_INCLUDE_DIR
  Eshkol_COMPILER_ARCHIVE
  Eshkol_REPL_LIBRARY)
