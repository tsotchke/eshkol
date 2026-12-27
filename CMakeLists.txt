#
# Copyright (C) tsotchke
#
# SPDX-License-Identifier: MIT
#
cmake_minimum_required(VERSION 3.14)

# The semantic ABI ratchet reads the compile database. A target picks the
# setting up when it is created, so it belongs ahead of every target rather
# than beside the test that consumes it.
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(POLICY CMP0091)
    cmake_policy(SET CMP0091 NEW)
endif()

project("Eshkol" VERSION 1.4.1 LANGUAGES C CXX)
set(ESHKOL_RELEASE_NAME "connection")
set(ESHKOL_RELEASE_VERSION "${PROJECT_VERSION}-${ESHKOL_RELEASE_NAME}")
file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/release-tag" CONTENT "v${ESHKOL_RELEASE_VERSION}\n")

# Release macOS packages carry the OpenSSL closure. Keep developer builds
# compatible with their existing host OpenSSL installation, while allowing
# the release compiler to resolve AOT TLS links from the relocated package.
option(ESHKOL_RELOCATABLE_MACOS_TLS
    "Resolve macOS AOT OpenSSL archives from the installed Eshkol package"
    OFF)
if(APPLE AND ESHKOL_RELOCATABLE_MACOS_TLS)
    add_compile_definitions(ESHKOL_RELOCATABLE_MACOS_TLS=1)
endif()

# Python's ELF extension force-loads the static compiler, REPL, runtime and
# agent dependency closure into a shared object. Enable PIC before creating
# any project or FetchContent targets so every CMake-built static archive in
# that closure inherits it. Ordinary builds retain the narrower PIC scope
# applied to runtime and agent-FFI targets below.
option(ESHKOL_PYTHON_BINDINGS "Build Python bindings via pybind11" OFF)
option(ESHKOL_ENABLE_HEAVY_NIGHTLY_TESTS
    "Include multi-hour algebraic-topology VM and wide-parameter stress tests (run in pillars-nightly)"
    OFF)
option(ESHKOL_ENABLE_LLVM
    "Enable optional LLVM backend (OFF builds genuinely LLVM-free portable frontend, HIR, ESKB, and hosted VM — ADR-0067 Phase 1)"
    ON)

# Modular build definition (ADR-0066 Phase 1 / ADR-0067 Phase 1)
include(${CMAKE_CURRENT_LIST_DIR}/cmake/EshkolOptionsAndSanitizers.cmake)
if(NOT ESHKOL_ENABLE_LLVM)
    include(${CMAKE_CURRENT_LIST_DIR}/cmake/EshkolPortableCore.cmake)
    return()
endif()
include(${CMAKE_CURRENT_LIST_DIR}/cmake/EshkolLLVMAndBackends.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/cmake/EshkolGPUAndCoreTargets.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/cmake/EshkolStdlibAndTools.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/cmake/EshkolTestsFrontendAndCore.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/cmake/EshkolTestsRuntimeAndAD.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/cmake/EshkolTestsStdlibAndMath.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/cmake/EshkolTestsLanguageAndVM.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/cmake/EshkolTestsModulesAndGates.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/cmake/EshkolSDNCAndAgentFFI.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/cmake/EshkolPythonAndExtendedTests.cmake)
