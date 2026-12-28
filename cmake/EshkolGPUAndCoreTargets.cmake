# ===== GPU Acceleration (Platform-specific) =====
# Provides GPU-accelerated tensor operations via Metal (macOS) or CUDA (Linux/Windows)
option(ESHKOL_GPU_ENABLED "Enable GPU acceleration for tensor operations" ON)
option(ESHKOL_REQUIRE_GPU_BACKEND
    "Fail configuration when GPU acceleration is requested but no real backend is available"
    OFF)
set(ESHKOL_CUDA_ARCHITECTURES "72;75;80;86;89;90;100;120;121" CACHE STRING
    "CUDA architectures for portable Eshkol GPU binaries")
set(ESHKOL_GPU_BACKEND "NONE" CACHE INTERNAL
    "Resolved Eshkol GPU backend (NONE, METAL, CUDA, or WEBGPU)" FORCE)

if(ESHKOL_REQUIRE_GPU_BACKEND AND NOT ESHKOL_GPU_ENABLED)
    message(FATAL_ERROR
        "ESHKOL_REQUIRE_GPU_BACKEND=ON requires ESHKOL_GPU_ENABLED=ON")
endif()

if(ESHKOL_GPU_ENABLED)
    set(GPU_FOUND FALSE)
    set(GPU_LIBRARIES "")
    set(GPU_SOURCES "")
    set(ESHKOL_CUDA_RUNTIME_LINK_NAMES "")

    if(EMSCRIPTEN)
        # Browser WebGPU (wasm target). Compute is dispatched into
        # web/eshkol-webgpu.js through imports that EshkolWebGPU.attachVm()
        # replaces with JSPI-suspending bridges when the page has a device
        # (ADR-0029), so there is nothing to find and no Dawn port or
        # Asyncify. JSPI cannot suspend across JavaScript frames, so
        # setjmp/longjmp and C++ exceptions must use native wasm exception
        # handling rather than Emscripten's invoke_* trampolines.
        set(GPU_FOUND TRUE)
        set(ESHKOL_GPU_BACKEND "WEBGPU" CACHE INTERNAL
            "Resolved Eshkol GPU backend (NONE, METAL, CUDA, or WEBGPU)" FORCE)
        add_compile_definitions(ESHKOL_GPU_WEBGPU_ENABLED)
        set(GPU_SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/lib/backend/gpu/gpu_memory_webgpu.cpp")
        add_compile_options(-fwasm-exceptions -sSUPPORT_LONGJMP=wasm)
        add_link_options(-fwasm-exceptions -sSUPPORT_LONGJMP=wasm)
        message(STATUS "GPU: WebGPU (browser compute, wasm target)")
    elseif(APPLE)
        # Use Apple Metal framework (macOS/iOS)
        find_library(METAL_FRAMEWORK Metal)
        find_library(MPS_FRAMEWORK MetalPerformanceShaders)
        find_library(FOUNDATION_FRAMEWORK Foundation)

        if(METAL_FRAMEWORK AND MPS_FRAMEWORK)
            set(GPU_FOUND TRUE)
            set(ESHKOL_GPU_BACKEND "METAL" CACHE INTERNAL
                "Resolved Eshkol GPU backend (NONE, METAL, CUDA, or WEBGPU)" FORCE)
            set(GPU_LIBRARIES ${METAL_FRAMEWORK} ${MPS_FRAMEWORK} ${FOUNDATION_FRAMEWORK})
            add_compile_definitions(ESHKOL_GPU_METAL_ENABLED)
            message(STATUS "GPU: Apple Metal (unified memory)")

            # Generate embedded Metal shader source from canonical header
            # metal_softfloat.h is the single source of truth for sf64 emulation
            set(METAL_SF64_HEADER "${CMAKE_CURRENT_SOURCE_DIR}/lib/backend/gpu/metal_softfloat.h")
            set(METAL_SF64_EMBEDDED "${CMAKE_BINARY_DIR}/metal_sf64_embedded.inc")
            add_custom_command(
                OUTPUT ${METAL_SF64_EMBEDDED}
                COMMAND ${CMAKE_COMMAND}
                    -DINPUT_FILE=${METAL_SF64_HEADER}
                    -DOUTPUT_FILE=${METAL_SF64_EMBEDDED}
                    -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_metal_shader.cmake
                DEPENDS ${METAL_SF64_HEADER}
                        ${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_metal_shader.cmake
                COMMENT "Embedding Metal SoftFloat shader from metal_softfloat.h"
            )
            add_custom_target(metal_sf64_shader DEPENDS ${METAL_SF64_EMBEDDED})

            # Add GPU source file (Objective-C++)
            set(GPU_SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/lib/backend/gpu/gpu_memory.mm")

            # Enable Objective-C++ with ARC for the Metal GPU source
            set_source_files_properties(${GPU_SOURCES} PROPERTIES
                COMPILE_FLAGS "-x objective-c++ -fobjc-arc"
            )
            list(APPEND GPU_SOURCES
                "${CMAKE_CURRENT_SOURCE_DIR}/lib/backend/gpu/ozaki_scheme.c")
        endif()
    else()
        # Try CUDA on Linux/Windows
        find_package(CUDAToolkit QUIET)
        if(CUDAToolkit_FOUND)
            set(ESHKOL_HOST_CUDA_MAJOR "${CUDAToolkit_VERSION_MAJOR}"
                CACHE INTERNAL "CUDA toolkit major used by this build" FORCE)
            # CMake seeds CMAKE_CUDA_ARCHITECTURES from $ENV{CUDAARCHS} only when
            # CUDA is enabled, which happens after this point, so honor it here;
            # otherwise the portable default below would silently replace it.
            if((NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR
                "${CMAKE_CUDA_ARCHITECTURES}" STREQUAL "") AND
               NOT "$ENV{CUDAARCHS}" STREQUAL "")
                set(CMAKE_CUDA_ARCHITECTURES "$ENV{CUDAARCHS}"
                    CACHE STRING "CUDA architectures" FORCE)
            endif()
            if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR
               "${CMAKE_CUDA_ARCHITECTURES}" STREQUAL "")
                # #606: the portable default is resolved against what the
                # installed nvcc compiles for (cmake/EshkolCudaArchitectures.cmake):
                # SM72 stays for CUDA 12 and older (the verified embedded-GPU
                # path), and is dropped where the toolkit no longer accepts
                # it, such as CUDA 13. An explicit CMAKE_CUDA_ARCHITECTURES is
                # never filtered.
                include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/EshkolCudaArchitectures.cmake")
                set(_eshkol_nvcc "${CUDAToolkit_NVCC_EXECUTABLE}")
                if(CMAKE_CUDA_COMPILER)
                    set(_eshkol_nvcc "${CMAKE_CUDA_COMPILER}")
                endif()
                eshkol_resolve_cuda_architectures("${ESHKOL_CUDA_ARCHITECTURES}"
                    "${_eshkol_nvcc}" "${CUDAToolkit_VERSION}"
                    _eshkol_cuda_architectures _eshkol_cuda_supported)
                set(ESHKOL_CUDA_SUPPORTED_ARCHITECTURES "${_eshkol_cuda_supported}"
                    CACHE INTERNAL
                    "CUDA architectures the toolkit compiles for (nvcc list, or RANGE;low;high)"
                    FORCE)
                set(CMAKE_CUDA_ARCHITECTURES "${_eshkol_cuda_architectures}"
                    CACHE STRING "CUDA architectures" FORCE)
            endif()
            if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND
               CUDAToolkit_VERSION VERSION_LESS 13.0 AND
               CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 14)
                message(FATAL_ERROR
                    "CUDA ${CUDAToolkit_VERSION} does not support GNU "
                    "${CMAKE_CXX_COMPILER_VERSION}. Reconfigure the entire build with "
                    "a compatible compiler (for example CC=gcc-13 CXX=g++-13). "
                    "Selecting only CMAKE_CUDA_HOST_COMPILER is unsafe because it can "
                    "mix libstdc++ ABI/library search paths at the final link.")
            endif()

            set(GPU_FOUND TRUE)
            set(ESHKOL_GPU_BACKEND "CUDA" CACHE INTERNAL
                "Resolved Eshkol GPU backend (NONE, METAL, CUDA, or WEBGPU)" FORCE)
            # cuBLAS is admitted by the CUDA GEMM loader on first use. Linking
            # it here loads its large host image into CPU-only programs and
            # JIT/VM hosts before a GPU operation is requested. Keep the eager
            # target interface and generated AOT/cache link closure identical:
            # cudart provides kernels; cuBLAS stays a typed runtime capability.
            set(GPU_LIBRARIES CUDA::cudart ${CMAKE_DL_LIBS})
            set(ESHKOL_CUDA_RUNTIME_LINK_NAMES cudart)

            if(WIN32)
                set(ESHKOL_CUDA_DEVICE_RUNTIME "")
                find_library(
                    ESHKOL_CUDA_DEVICE_RUNTIME
                    NAMES cudadevrt
                    HINTS
                        "${CUDAToolkit_ROOT}/lib/x64"
                        "${CUDAToolkit_BIN_DIR}/../lib/x64"
                    NO_DEFAULT_PATH
                )
                if(ESHKOL_CUDA_DEVICE_RUNTIME)
                    list(APPEND ESHKOL_CUDA_RUNTIME_LINK_NAMES cudadevrt)
                endif()
            endif()

            add_compile_definitions(ESHKOL_GPU_CUDA_ENABLED)
            if(UNIX AND NOT APPLE)
                if(NOT CMAKE_CUDA_FLAGS MATCHES "(^| )-U_GNU_SOURCE($| )")
                    string(APPEND CMAKE_CUDA_FLAGS " -U_GNU_SOURCE")
                    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS}" CACHE STRING
                        "Flags used by the CUDA compiler" FORCE)
                endif()
                execute_process(
                    COMMAND getconf GNU_LIBC_VERSION
                    OUTPUT_VARIABLE _eshkol_glibc_version_raw
                    OUTPUT_STRIP_TRAILING_WHITESPACE
                    ERROR_QUIET
                )
                if(_eshkol_glibc_version_raw MATCHES "glibc[ ]+([0-9]+\\.[0-9]+)")
                    set(_eshkol_glibc_version "${CMAKE_MATCH_1}")
                    if(_eshkol_glibc_version VERSION_GREATER_EQUAL 2.43)
                        set(ESHKOL_CUDA_GLIBC_COMPAT_HEADER
                            "${CMAKE_BINARY_DIR}/eshkol_cuda_glibc_compat.h")
                        file(WRITE "${ESHKOL_CUDA_GLIBC_COMPAT_HEADER}" [=[
#pragma once
/*
 * CUDA/glibc compatibility pre-include.
 *
 * CUDA 13.x point releases and glibc 2.43 have disagreed about a few
 * IEC-60559 math declarations in crt/math_functions.h. Keep this header
 * intentionally narrow: it is force-included only for CUDA compilation and
 * gives us a stable CMake-controlled shim point without patching CUDA's
 * installation headers.
 */
#if defined(__CUDACC__) && defined(__GLIBC__) && defined(__GLIBC_MINOR__)
#  if (__GLIBC__ > 2) || (__GLIBC__ == 2 && __GLIBC_MINOR__ >= 43)
#    ifndef __STDC_WANT_IEC_60559_FUNCS_EXT__
#      define __STDC_WANT_IEC_60559_FUNCS_EXT__ 1
#    endif
#  endif
#endif
]=])
                        if(NOT CMAKE_CUDA_FLAGS MATCHES "eshkol_cuda_glibc_compat\\.h")
                            string(APPEND CMAKE_CUDA_FLAGS " -include ${ESHKOL_CUDA_GLIBC_COMPAT_HEADER}")
                            set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS}" CACHE STRING
                                "Flags used by the CUDA compiler" FORCE)
                        endif()
                        message(STATUS
                            "CUDA: glibc ${_eshkol_glibc_version} compatibility shim enabled")
                    endif()
                endif()
            endif()
            enable_language(CUDA)
            message(STATUS
                "GPU: NVIDIA CUDA (architectures: ${CMAKE_CUDA_ARCHITECTURES})")

            # CUDA backend — .cpp host code + .cu kernels
            set(GPU_SOURCES
                "${CMAKE_CURRENT_SOURCE_DIR}/lib/backend/gpu/gpu_memory_cuda.cpp"
                "${CMAKE_CURRENT_SOURCE_DIR}/lib/backend/gpu/cublas_loader.cpp"
                "${CMAKE_CURRENT_SOURCE_DIR}/lib/backend/gpu/ozaki_scheme.c"
                "${CMAKE_CURRENT_SOURCE_DIR}/lib/backend/gpu/gpu_cuda_kernels.cu")
        else()
            message(STATUS "GPU: CUDA not found (install NVIDIA CUDA Toolkit for GPU support)")
        endif()
    endif()

    # ── Vulkan compute (ADR-0053) ───────────────────────────────────────
    # lib/backend/gpu/gpu_vulkan.c opens the Vulkan loader (libvulkan.so.1)
    # at run time, so the build needs neither the loader nor the Khronos
    # headers and no binary gains a link-time Vulkan dependency. In a CUDA
    # build it is the fallback device backend of gpu_memory_cuda.cpp; without
    # CUDA it is the device backend of gpu_memory_stub.cpp. Linux/BSD only;
    # Windows (vulkan-1.dll) and Apple (MoltenVK) are not wired yet.
    # ESHKOL_REQUIRE_GPU_BACKEND keeps its meaning (Metal or CUDA): a
    # run-time-loaded backend never satisfies it.
    option(ESHKOL_VULKAN_COMPUTE "Build the run-time-loaded Vulkan compute backend" ON)
    set(ESHKOL_VULKAN_COMPUTE_ENABLED FALSE)
    if(ESHKOL_VULKAN_COMPUTE AND UNIX AND NOT APPLE AND NOT EMSCRIPTEN)
        if(GPU_FOUND)
            set(ESHKOL_VULKAN_COMPUTE_ENABLED TRUE)
            list(APPEND GPU_SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/lib/backend/gpu/gpu_vulkan.c")
            message(STATUS "GPU: Vulkan compute linked as the fallback device backend (loader opened at run time)")
        elseif(NOT ESHKOL_REQUIRE_GPU_BACKEND)
            set(ESHKOL_VULKAN_COMPUTE_ENABLED TRUE)
            set(GPU_FOUND TRUE)
            set(ESHKOL_GPU_BACKEND "VULKAN" CACHE INTERNAL
                "Resolved Eshkol GPU backend (NONE, METAL, CUDA, VULKAN, or WEBGPU)" FORCE)
            set(GPU_LIBRARIES ${CMAKE_DL_LIBS})
            set(GPU_SOURCES
                "${CMAKE_CURRENT_SOURCE_DIR}/lib/backend/gpu/gpu_memory_stub.cpp"
                "${CMAKE_CURRENT_SOURCE_DIR}/lib/backend/gpu/gpu_vulkan.c")
            message(STATUS "GPU: Vulkan compute (loader opened at run time; CPU when no device)")
        endif()
    endif()

    if(GPU_FOUND)
        add_compile_definitions(ESHKOL_GPU_ENABLED)
        message(STATUS "GPU acceleration: ENABLED")
    else()
        if(ESHKOL_REQUIRE_GPU_BACKEND)
            message(FATAL_ERROR
                "A real GPU backend was required, but neither Metal nor CUDA was found. "
                "Refusing to compile the CPU stub as a GPU-labeled build.")
        endif()
        message(STATUS "GPU acceleration: DISABLED (no GPU framework found)")
        # Still compile the stub so GPU API symbols resolve at link time
        set(GPU_SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/lib/backend/gpu/gpu_memory_stub.cpp")
        set(ESHKOL_GPU_ENABLED OFF)
    endif()
else()
    message(STATUS "GPU acceleration: DISABLED (enable with -DESHKOL_GPU_ENABLED=ON)")
    # Keep the GPU API linked even when the feature is explicitly disabled.
    # XLA and tensor runtime code call into this surface and rely on the
    # CPU-backed stub implementation when no real GPU backend is enabled.
    set(GPU_SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/lib/backend/gpu/gpu_memory_stub.cpp")
endif()

if(ESHKOL_GPU_BACKEND STREQUAL "CUDA")
    # The backend is resolved below project setup. Keep CUDA's three
    # device-independent CTest contracts available even when the broad test
    # suite is disabled by the Windows CUDA CI configuration.
    enable_testing()
endif()

macro(eshkol_append_host_runtime_link_arg item)
    if(NOT "${item}" STREQUAL "")
        set(_eshkol_runtime_link_arg "")

        if(TARGET "${item}")
            if(WIN32)
                foreach(_prop
                    IMPORTED_IMPLIB_RELEASE
                    IMPORTED_IMPLIB_RELWITHDEBINFO
                    IMPORTED_IMPLIB_MINSIZEREL
                    IMPORTED_IMPLIB_DEBUG
                    IMPORTED_IMPLIB
                    IMPORTED_LOCATION_RELEASE
                    IMPORTED_LOCATION_RELWITHDEBINFO
                    IMPORTED_LOCATION_MINSIZEREL
                    IMPORTED_LOCATION_DEBUG
                    IMPORTED_LOCATION
                )
                    if("${_eshkol_runtime_link_arg}" STREQUAL "")
                        get_target_property(_candidate "${item}" ${_prop})
                        if(_candidate AND NOT _candidate MATCHES "-NOTFOUND$")
                            set(_eshkol_runtime_link_arg "${_candidate}")
                        endif()
                    endif()
                endforeach()
            else()
                foreach(_prop
                    IMPORTED_LOCATION_RELEASE
                    IMPORTED_LOCATION_RELWITHDEBINFO
                    IMPORTED_LOCATION_MINSIZEREL
                    IMPORTED_LOCATION_DEBUG
                    IMPORTED_LOCATION
                )
                    if("${_eshkol_runtime_link_arg}" STREQUAL "")
                        get_target_property(_candidate "${item}" ${_prop})
                        if(_candidate AND NOT _candidate MATCHES "-NOTFOUND$")
                            set(_eshkol_runtime_link_arg "${_candidate}")
                        endif()
                    endif()
                endforeach()
            endif()
        else()
            set(_eshkol_runtime_link_arg "${item}")
            if(WIN32 AND _eshkol_runtime_link_arg MATCHES "^[A-Za-z0-9_.-]+\\.lib$")
                string(REGEX REPLACE "\\.lib$" "" _eshkol_runtime_link_arg "${_eshkol_runtime_link_arg}")
                set(_eshkol_runtime_link_arg "-l${_eshkol_runtime_link_arg}")
            elseif(NOT _eshkol_runtime_link_arg MATCHES "^-" AND
                   NOT _eshkol_runtime_link_arg MATCHES "[/\\\\]" AND
                   NOT _eshkol_runtime_link_arg MATCHES "\\.(a|so|dylib|lib)$")
                set(_eshkol_runtime_link_arg "-l${_eshkol_runtime_link_arg}")
            endif()
        endif()

        if(NOT "${_eshkol_runtime_link_arg}" STREQUAL "")
            file(TO_CMAKE_PATH "${_eshkol_runtime_link_arg}" _eshkol_runtime_link_arg_norm)
            list(APPEND ESHKOL_HOST_RUNTIME_LINK_ARGS "${_eshkol_runtime_link_arg_norm}")
        endif()
    endif()
endmacro()

if(NOT APPLE AND NOT WIN32)
    # lib/core/crypto_primitives.c (SHA256/HMAC/secure random) is always
    # compiled into eshkol-runtime (see ESHKOL_RUNTIME_SUPPORT_SRC) — probe
    # for OpenSSL here, outside the optional ESHKOL_BUILD_AGENT_FFI block
    # below, so libcrypto is linked into every AOT/-r build unconditionally.
    # Apple uses CommonCrypto+Security (system-provided, no probe needed);
    # Windows uses BCrypt (system-provided, no probe needed). See Noesis bug
    # report #2 (2026-07-04): these symbols must not depend on the separate,
    # more-frequently-rebuilt eshkol-agent-ffi archive being complete/whole
    # at AOT-link time.
    find_package(OpenSSL)
elseif(APPLE AND ESHKOL_RELOCATABLE_MACOS_TLS)
    # The release workflow stages this exact provider's dynamic and static
    # closure. Fail configuration if TLS cannot be packaged as promised.
    find_package(OpenSSL 1.1.1 REQUIRED)
endif()

# Discover optional OpenSSL early enough to populate generated AOT link args.
set(ESHKOL_TLS_AVAILABLE 0)
if(NOT WIN32 AND NOT EMSCRIPTEN)
    if(OpenSSL_FOUND AND OPENSSL_VERSION VERSION_GREATER_EQUAL "1.1.1")
        set(ESHKOL_TLS_OPENSSL_FOUND TRUE)
        set(ESHKOL_TLS_AVAILABLE 1)
    elseif(NOT OpenSSL_FOUND)
        find_package(OpenSSL 1.1.1 QUIET)
        if(OpenSSL_FOUND)
            set(ESHKOL_TLS_OPENSSL_FOUND TRUE)
            set(ESHKOL_TLS_AVAILABLE 1)
        endif()
    endif()
endif()
set(ESHKOL_TLS_AVAILABLE "${ESHKOL_TLS_AVAILABLE}" CACHE INTERNAL
    "Whether the optional OpenSSL TLS API is compiled" FORCE)

if(NOT APPLE)
    foreach(_extra_runtime_lib IN LISTS ESHKOL_EXTRA_LINK_LIBS)
        # The ClangCL-built Eshkol executables need the build toolchain's
        # compiler-rt archive, but generated programs are linked later through
        # the selected consumer clang++ driver. platform_runtime resolves that
        # driver's matching compiler-rt archive at runtime. Replaying this
        # absolute build-host path in ESHKOL_HOST_RUNTIME_LINK_ARGS makes
        # installed Windows packages depend on the runner image's Visual Studio
        # layout (and can mix Clang major versions). Keep it on CMake target
        # link lines only.
        if(ESHKOL_CLANG_BUILTINS_LIB AND
           "${_extra_runtime_lib}" STREQUAL "${ESHKOL_CLANG_BUILTINS_LIB}")
            continue()
        endif()
        eshkol_append_host_runtime_link_arg("${_extra_runtime_lib}")
    endforeach()

    if(BLAS_FOUND AND ESHKOL_HOST_BLAS_LINK_ARGS)
        foreach(_blas_lib IN LISTS ESHKOL_HOST_BLAS_LINK_ARGS)
            eshkol_append_host_runtime_link_arg("${_blas_lib}")
        endforeach()
    endif()

    if(ESHKOL_GPU_BACKEND STREQUAL "CUDA" AND
       ESHKOL_CUDA_RUNTIME_LINK_NAMES)
        # Imported CUDA targets resolve to absolute build-host paths. Generated
        # AOT and persistent-cache links run on the consumer, whose valid CUDA
        # installation may use a distro multiarch directory or a different
        # toolkit root. Preserve stable logical names and let platform_runtime
        # resolve one consumer-side library directory at link time.
        foreach(_cuda_runtime_name IN LISTS ESHKOL_CUDA_RUNTIME_LINK_NAMES)
            list(APPEND ESHKOL_HOST_RUNTIME_LINK_ARGS
                "__ESHKOL_CUDA_LIB__/${_cuda_runtime_name}")
        endforeach()
        foreach(_cuda_loader_lib IN LISTS CMAKE_DL_LIBS)
            eshkol_append_host_runtime_link_arg("${_cuda_loader_lib}")
        endforeach()
    elseif(GPU_FOUND AND GPU_LIBRARIES)
        foreach(_gpu_lib IN LISTS GPU_LIBRARIES)
            eshkol_append_host_runtime_link_arg("${_gpu_lib}")
        endforeach()
    endif()

    # Crypto system lib for lib/core/crypto_primitives.c — see comment above.
    if(WIN32)
        eshkol_append_host_runtime_link_arg("bcrypt")
    elseif(OpenSSL_FOUND)
        eshkol_append_host_runtime_link_arg("OpenSSL::SSL")
        eshkol_append_host_runtime_link_arg("OpenSSL::Crypto")
    else()
        message(WARNING
            "OpenSSL (libcrypto) not found: eshkol_sha256/eshkol_hmac_sha256/"
            "eshkol_random_bytes/eshkol_random_hex (lib/core/crypto_primitives.c, "
            "always linked into eshkol-run AOT/-r binaries) will fail to LINK on "
            "this host. Install libssl-dev (Debian/Ubuntu), openssl-devel "
            "(Fedora/RHEL), or the platform equivalent.")
    endif()

    # ESH-0011: lib/core/event_loop_iocp.c calls WSAStartup/WSAPoll/getsockopt
    # for the socket half of its readiness path, so every AOT-linked user
    # program on Windows needs Winsock in its base runtime closure — the
    # event-loop builtins are in the always-linked hosted runtime, not the
    # optional agent-FFI archive.
    if(WIN32)
        eshkol_append_host_runtime_link_arg("ws2_32")
    endif()
endif()

# Apple normally uses platform Security APIs and has no OpenSSL runtime
# dependency. If optional OpenSSL was discovered for TLS, carry its dylibs
# into generated AOT links as well as the CMake runtime targets below.
if(APPLE AND ESHKOL_TLS_OPENSSL_FOUND)
    if(ESHKOL_RELOCATABLE_MACOS_TLS)
        list(APPEND ESHKOL_HOST_RUNTIME_LINK_ARGS
            "__ESHKOL_OPENSSL_STATIC__/libssl.a"
            "__ESHKOL_OPENSSL_STATIC__/libcrypto.a")
    else()
        eshkol_append_host_runtime_link_arg("OpenSSL::SSL")
        eshkol_append_host_runtime_link_arg("OpenSSL::Crypto")
        get_target_property(_eshkol_tls_ssl_location OpenSSL::SSL IMPORTED_LOCATION)
        if(_eshkol_tls_ssl_location)
            get_filename_component(_eshkol_tls_ssl_dir "${_eshkol_tls_ssl_location}" DIRECTORY)
            eshkol_append_host_runtime_link_arg("-Wl,-rpath,${_eshkol_tls_ssl_dir}")
        endif()
    endif()
endif()

# Moonlab's QRNG/PQC wrappers are compiled into the ordinary hosted runtime,
# not only the optional agent-FFI archive.  Every quantum-enabled AOT link must
# therefore carry Moonlab in its base runtime closure even when the source has
# no `(require agent.*)` form.  This also makes the generated executable's
# runtime lookup deterministic on Unix instead of relying on ambient loader
# paths.
if(ESHKOL_QUANTUM_ENABLED AND TARGET quantumsim AND ESHKOL_MOONLAB_LIBRARY_FILE)
    if(APPLE)
        get_filename_component(_eshkol_moonlab_filename
                               "${ESHKOL_MOONLAB_LIBRARY_FILE}" NAME)
        eshkol_append_host_runtime_link_arg(
            "__ESHKOL_PROVIDER__/${_eshkol_moonlab_filename}|${ESHKOL_MOONLAB_LIBRARY_FILE}")
    else()
        eshkol_append_host_runtime_link_arg("${ESHKOL_MOONLAB_LIBRARY_FILE}")
    endif()
    if(NOT WIN32 AND NOT APPLE)
        eshkol_append_host_runtime_link_arg("-Wl,-rpath,${ESHKOL_MOONLAB_LIBRARY_DIR}")
    endif()
endif()

# ── Sanitizer link-flag propagation ──────────────────────────────
# When libeshkol-static is built with -fsanitize=address /
# -fsanitize=undefined / -fsanitize=thread / -fsanitize=memory,
# its objects emit unresolved references to the sanitizer runtime
# (__asan_*, __ubsan_*, __tsan_*, __msan_*). User programs that
# link against libeshkol-static must therefore also pull in the
# sanitizer runtimes — otherwise `ld` fails with `undefined
# reference to __asan_report_storeN` etc.
#
# eshkol-run drives the user link step, and reads
# ESHKOL_HOST_RUNTIME_LINK_ARGS from build_config.h to compose
# that command line. Append the sanitizer flags here so the user
# link automatically picks them up; nothing is added on a
# non-sanitized build.
if(ESHKOL_ENABLE_ASAN)
    eshkol_append_host_runtime_link_arg("-fsanitize=address")
endif()
if(ESHKOL_ENABLE_UBSAN)
    eshkol_append_host_runtime_link_arg("-fsanitize=undefined")
endif()
if(ESHKOL_ENABLE_TSAN)
    eshkol_append_host_runtime_link_arg("-fsanitize=thread")
endif()
if(ESHKOL_ENABLE_MSAN)
    eshkol_append_host_runtime_link_arg("-fsanitize=memory")
endif()

eshkol_append_elf_runtime_search_paths(ESHKOL_HOST_RUNTIME_LINK_ARGS)

if(DEFINED ESHKOL_GENERATED_INCLUDE_DIR)
    configure_file(
      "${CMAKE_CURRENT_SOURCE_DIR}/cmake/build_config.h.in"
      "${ESHKOL_GENERATED_INCLUDE_DIR}/eshkol/build_config.h"
      @ONLY
    )
endif()

# Make uninstall.
add_custom_target("uninstall" COMMENT "Uninstall installed files")
add_custom_command(
    TARGET "uninstall"
    POST_BUILD
    COMMENT "Uninstall files with install_manifest.txt"
    COMMAND xargs rm -vf < install_manifest.txt || echo Nothing in
            install_manifest.txt to be uninstalled!
)

# Debug repos
add_custom_target("debug" COMMENT "Creates all debug files for the supported operating systems.")
add_custom_command(
  TARGET "debug"
  POST_BUILD
  COMMENT "Creates the debian files for building the debug files."
  COMMAND cd ${CMAKE_CURRENT_SOURCE_DIR} && ${CMAKE_CURRENT_SOURCE_DIR}/scripts/make-docker.sh ${CMAKE_CURRENT_BINARY_DIR} ${ESHKOL_RELEASE_VERSION} debug
)

# Get all the source code recursively.
file(GLOB_RECURSE EXE_SRC RELATIVE ${CMAKE_SOURCE_DIR} "exe/*.cpp")
file(GLOB_RECURSE LIB_SRC RELATIVE ${CMAKE_SOURCE_DIR} "lib/*.c*")
list(REMOVE_ITEM LIB_SRC lib/frontend/incremental_plan_host.cpp lib/frontend/scalar_lowering_host.cpp)

# Exclude REPL sources from main library (REPL will be separate)
list(FILTER LIB_SRC EXCLUDE REGEX "lib/repl/.*")

# Exclude GPU backend sources — they are added explicitly via GPU_SOURCES
# (Metal .mm on macOS, stub .cpp on Linux/no-GPU)
list(FILTER LIB_SRC EXCLUDE REGEX "lib/backend/gpu/.*")

# Exclude agent FFI sources — they are in eshkol-agent-ffi static library
# with their own dependency management (sqlite3, pcre2, etc.)
list(FILTER LIB_SRC EXCLUDE REGEX "lib/agent/.*")

# Exclude ALL .c files from lib/backend/ — they are either standalone programs
# (weight_matrices.c, eshkol_asm.c, etc.) or unity-build
# includes (vm_*.c, eskb_*.c are #included by eshkol_vm.c).
# Only eshkol_vm.c is added back below (compiled in library mode).
list(FILTER LIB_SRC EXCLUDE REGEX "lib/backend/[^/]*\\.c$")
# `archive/` holds historical SDNC predecessors (weight_matrices_v1.c,
# weight_matrices_v2.c, eshkol_compiler_standalone.c, qllm_interpreter_v1.c).
# These are reference-only — kept for paper-section history but never linked.
list(FILTER LIB_SRC EXCLUDE REGEX "lib/backend/archive/.*")
# lib/platform/embedded/ is the freestanding runtime subset for bare-metal
# targets.  It is cross-compiled per target by the embedded-runtime block
# (ESHKOL_BUILD_EMBEDDED_RUNTIME) and never belongs to a host library.
list(FILTER LIB_SRC EXCLUDE REGEX "lib/platform/embedded/.*")
# The hosted platform layer (windows, audio, MIDI; ADR-0053) is listed in
# cmake/EshkolPlatform.cmake and compiled into the runtime-support archive.
list(FILTER LIB_SRC EXCLUDE REGEX "lib/platform/(platform\\.c|event/|window/|audio/|midi/)")

# ESH-0011: exactly one event-loop backend is compiled, chosen below the same
# way GPU_SOURCES picks gpu_memory.mm / gpu_memory_cuda.cpp / gpu_memory_stub.cpp.
# file(GLOB_RECURSE) would otherwise sweep all four in and every backend symbol
# would be multiply defined. lib/core/event_loop.c (the portable half) has no
# underscore suffix, so it deliberately stays in the glob.
list(FILTER LIB_SRC EXCLUDE REGEX "lib/core/event_loop_[a-z]+\\.c$")

# ADR-0064 Wave 2 portable pure-C11 kernels are included once in the VM unity
# translation unit (eshkol_vm.c) so native and WASM builds share identical code
# without duplicate symbols in eshkol-static.
list(FILTER LIB_SRC EXCLUDE REGEX "lib/core/kernels/.*\\.c$")

# Eshkol OS Phase U5: freestanding in-OS ESKB VM shell links exclusively against
# `eshkol_os_syscall6` and ships in its own zero-LLVM/zero-POSIX target
# (`eshkol-os-vm-shell`), never inside hosted `eshkol-static`.
list(FILTER LIB_SRC EXCLUDE REGEX "lib/core/os_vm_shell\\.c$")

# Exclude standalone .cpp programs with main()
list(FILTER LIB_SRC EXCLUDE REGEX "lib/backend/weight_compiler\\.cpp$")
# platform_runtime.cpp stays in eshkol-static so the REPL, compiler, and JIT
# share the same path/process helpers on every platform.

# file(GLOB_RECURSE) is evaluated at configure time, so make newly added
# optional backend bridges explicit for incremental build trees too.
if(NOT "lib/backend/tensorcore_codegen.cpp" IN_LIST LIB_SRC)
    list(APPEND LIB_SRC lib/backend/tensorcore_codegen.cpp)
endif()

# The LLVM code generator's orchestration, builtin factory, and REPL resolver
# are separate translation units. Keep them explicit so existing configure
# trees pick up the extraction even when the recursive glob is not refreshed.
foreach(_eshkol_codegen_src
    lib/backend/module_init_codegen.cpp
    lib/backend/builtin_factory_codegen.cpp
    lib/backend/repl_resolution_codegen.cpp
    lib/backend/llvm_codegen_numeric.cpp
    lib/backend/llvm_codegen_control_flow.cpp
    lib/backend/llvm_codegen_tco_guard.cpp
    lib/backend/llvm_codegen_tensor_ops.cpp
    lib/backend/llvm_codegen_prng_signal.cpp
    lib/backend/llvm_codegen_bitwise.cpp
    lib/backend/llvm_codegen_closures.cpp
    lib/backend/llvm_codegen_symbolic_quoted.cpp
    lib/backend/llvm_codegen_builtins_workspace.cpp
    lib/backend/llvm_codegen_call_dispatch.cpp
    lib/backend/llvm_codegen_hardware_abi.cpp
    lib/backend/llvm_codegen_functions.cpp
    lib/backend/llvm_codegen_opt_and_link.cpp
    lib/backend/llvm_codegen_generate_ir.cpp
    lib/backend/llvm_codegen_declarations.cpp
    lib/backend/llvm_codegen_exports_main.cpp
    lib/backend/llvm_codegen_ast_dispatch.cpp
    lib/backend/llvm_codegen_c_api.cpp
    lib/backend/llvm_codegen_closure_call.cpp
    lib/backend/llvm_codegen_typed_values.cpp
    lib/backend/llvm_codegen_variadic_wrappers.cpp
    lib/backend/arithmetic_codegen_ops.cpp
    lib/frontend/parser_ast_transforms.cpp
    lib/frontend/parser_tokenizer.cpp
    lib/frontend/parser_types.cpp
    lib/frontend/parser_datum.cpp
    lib/backend/autodiff_gradient_jacobian.cpp
    lib/backend/autodiff_taylor_veccalc.cpp
    lib/backend/autodiff_backprop.cpp
    lib/hir/flow_env.cpp
    lib/hir/hir_elaborator.cpp
    lib/hir/hir_verifier.cpp
    lib/hir/hir_eraser.cpp
    lib/hir/hir_printer.cpp
    lib/hir/hir_lower_llvm.cpp
    lib/hir/hir_lower_vm.cpp
    lib/hir/hir_opt.cpp
    lib/hir/hir_diff_net.cpp
    lib/mir/mir_verifier.cpp
    lib/mir/hir_lower_mir.cpp
    lib/mir/mir_lower_c11.cpp
    lib/mir/mir_lower_eskb.cpp
    lib/mir/mir_interactive.cpp
    lib/types/cubical/post_cubical.cpp
    lib/types/witness_reflection.cpp
    lib/types/type_checker_control.cpp
    lib/types/type_checker_linear.cpp
)
    if(NOT "${_eshkol_codegen_src}" IN_LIST LIB_SRC)
        list(APPEND LIB_SRC "${_eshkol_codegen_src}")
    endif()
endforeach()

set(ESHKOL_VM_CORE_COMPONENT_SRC
  lib/backend/vm_core.c
  lib/backend/vm_run.c
  lib/backend/vm_limits.c
  lib/backend/vm_ops.c
  lib/backend/vm_control.c
  lib/backend/vm_frame.c
  lib/backend/vm_lifecycle.c
  lib/backend/vm_complex.c
  lib/backend/vm_rational.c
  lib/backend/vm_bignum.c
  lib/backend/vm_dual.c
  lib/backend/vm_hyperdual.c
  lib/backend/vm_autodiff.c
  lib/backend/vm_tensor.c
  lib/backend/vm_tensor_ops.c
  lib/backend/vm_logic.c
  lib/backend/vm_inference.c
  lib/backend/vm_workspace.c
  lib/backend/vm_string.c
  lib/backend/vm_hashtable.c
  lib/backend/vm_bytevector.c
  lib/backend/vm_multivalue.c
  lib/backend/vm_error.c
  lib/backend/vm_parameter.c
  lib/backend/vm_geometric.c
  lib/backend/vm_symbolic_ad.c
)

set(ESHKOL_VM_HOSTED_COMPONENT_SRC
  lib/backend/eskb_writer.c
  lib/backend/eskb_reader.c
  lib/backend/vm_io.c
  lib/backend/vm_model_io.c
  lib/backend/vm_parallel.c
  lib/backend/vm_native_helpers.c
  lib/backend/vm_native_ad_io.c
  lib/backend/vm_native.c
  lib/backend/vm_native_dispatch_ext.c
  # Stage-1 region evacuator (SW-14). HOSTED rather than CORE because its
  # deep-walk reaches hosted payload types — VmFuture's thread primitives,
  # VmPort's FILE* — and because it reads its policy through the hosted
  # vm_host_env_* hooks, which CORE sources are forbidden from doing directly.
  lib/backend/vm_region_evac.c
  lib/backend/vm_embed_api.c
  lib/backend/vm_lowlevel_mem.c
  lib/backend/vm_provider_ext.c
  lib/backend/vm_prelude_cache.c
  lib/backend/vm_host_ops_hosted.c
  lib/backend/vm_host_ops_wasm.c
  lib/backend/vm_coroutine_ext.c
  lib/backend/vm_curvature_ext.c
  lib/backend/vm_eval_env_ext.c
  lib/backend/vm_tensor_linalg_ext.c
)

set(ESHKOL_VM_TOOLCHAIN_COMPONENT_SRC
  lib/backend/vm_parser.c
  lib/backend/vm_macro.c
  lib/backend/vm_compiler.c
  lib/backend/vm_compiler_forms.c
  lib/backend/vm_match.c
  lib/backend/vm_peephole.c
)

set(ESHKOL_VM_TEST_COMPONENT_SRC
  lib/backend/vm_tests.c
)

set(ESHKOL_VM_FULL_UNITY_SRC
  lib/backend/eshkol_vm.c
)

set(ESHKOL_VM_STUB_SRC
  lib/backend/eshkol_vm_stub.c
  lib/backend/vm_autodiff.c
)

set(ESHKOL_VM_HEAP_SIZE "65536" CACHE STRING
    "Bytecode VM heap object table capacity")
set(ESHKOL_VM_STACK_SIZE "262144" CACHE STRING
    "Bytecode VM value stack slot count")
set(ESHKOL_VM_MAX_FRAMES "256" CACHE STRING
    "Bytecode VM initial call frame capacity")
set(ESHKOL_VM_MAX_FRAMES_CEILING "65536" CACHE STRING
    "Bytecode VM maximum call frame capacity")
set(ESHKOL_VM_MAX_CONSTS "4096" CACHE STRING
    "Bytecode VM constant pool capacity")
set(ESHKOL_VM_MAX_CODE "1000000" CACHE STRING
    "Bytecode VM decoded instruction capacity")

if(ESHKOL_VM_MAX_FRAMES_CEILING LESS ESHKOL_VM_MAX_FRAMES)
    message(FATAL_ERROR "ESHKOL_VM_MAX_FRAMES_CEILING must be >= ESHKOL_VM_MAX_FRAMES")
endif()
if(ESHKOL_VM_MAX_FRAMES_CEILING GREATER_EQUAL 2147483647)
    message(FATAL_ERROR "ESHKOL_VM_MAX_FRAMES_CEILING must be less than INT_MAX")
endif()

foreach(_eshkol_vm_limit_name IN ITEMS
    ESHKOL_VM_HEAP_SIZE
    ESHKOL_VM_STACK_SIZE
    ESHKOL_VM_MAX_FRAMES
    ESHKOL_VM_MAX_FRAMES_CEILING
    ESHKOL_VM_MAX_CONSTS
    ESHKOL_VM_MAX_CODE
)
    if(NOT "${${_eshkol_vm_limit_name}}" MATCHES "^[1-9][0-9]*$")
        message(FATAL_ERROR
            "${_eshkol_vm_limit_name} must be a positive integer, got "
            "'${${_eshkol_vm_limit_name}}'")
    endif()
endforeach()

# An optional second argument overrides the operand-stack slot count for one
# target (the small-stack VM test build).
function(eshkol_apply_vm_limit_definitions target_name)
    set(_eshkol_vm_stack_size ${ESHKOL_VM_STACK_SIZE})
    if(ARGC GREATER 1)
        set(_eshkol_vm_stack_size ${ARGV1})
    endif()
    target_compile_definitions(${target_name} PRIVATE
        ESHKOL_VM_HEAP_SIZE=${ESHKOL_VM_HEAP_SIZE}
        ESHKOL_VM_STACK_SIZE=${_eshkol_vm_stack_size}
        ESHKOL_VM_MAX_FRAMES=${ESHKOL_VM_MAX_FRAMES}
        ESHKOL_VM_MAX_FRAMES_CEILING=${ESHKOL_VM_MAX_FRAMES_CEILING}
        ESHKOL_VM_MAX_CONSTS=${ESHKOL_VM_MAX_CONSTS}
        ESHKOL_VM_MAX_CODE=${ESHKOL_VM_MAX_CODE}
    )
endfunction()

set(ESHKOL_VM_UNITY_SRC)

# Native Windows REPL builds do not use the bytecode VM / ESKB compiler path.
# Building the VM currently drags in a large POSIX-only unity build, so use a
# stub there and keep the full VM everywhere else.
if(WIN32)
    list(APPEND LIB_SRC ${ESHKOL_VM_STUB_SRC})
    message(STATUS "Bytecode VM / ESKB emission: DISABLED for native Windows builds")
else()
    set(ESHKOL_VM_UNITY_SRC ${ESHKOL_VM_FULL_UNITY_SRC})
endif()

list(LENGTH ESHKOL_VM_CORE_COMPONENT_SRC ESHKOL_VM_CORE_COMPONENT_SRC_COUNT)
list(LENGTH ESHKOL_VM_HOSTED_COMPONENT_SRC ESHKOL_VM_HOSTED_COMPONENT_SRC_COUNT)
list(LENGTH ESHKOL_VM_TOOLCHAIN_COMPONENT_SRC ESHKOL_VM_TOOLCHAIN_COMPONENT_SRC_COUNT)
list(LENGTH ESHKOL_VM_TEST_COMPONENT_SRC ESHKOL_VM_TEST_COMPONENT_SRC_COUNT)
message(STATUS
  "VM source families: core=${ESHKOL_VM_CORE_COMPONENT_SRC_COUNT}, "
  "hosted=${ESHKOL_VM_HOSTED_COMPONENT_SRC_COUNT}, "
  "toolchain=${ESHKOL_VM_TOOLCHAIN_COMPONENT_SRC_COUNT}, "
  "test=${ESHKOL_VM_TEST_COMPONENT_SRC_COUNT}"
)
message(STATUS
  "VM limits: heap=${ESHKOL_VM_HEAP_SIZE}, "
  "stack=${ESHKOL_VM_STACK_SIZE}, "
  "frames=${ESHKOL_VM_MAX_FRAMES}, "
  "frame_ceiling=${ESHKOL_VM_MAX_FRAMES_CEILING}, "
  "consts=${ESHKOL_VM_MAX_CONSTS}, "
  "code=${ESHKOL_VM_MAX_CODE}"
)

# ─────────────────────────────────────────────────────────────────────
# ESH-0011 portable event loop: select the one platform backend.
#
# Readiness-style surface (kqueue/epoll shape). The Windows file owns a real
# completion port but derives readiness from WSAPoll/PeekNamedPipe — see the
# header comment in lib/core/event_loop_iocp.c for the adaptation and its
# limits. Emscripten has no descriptors at all, so it gets the fail-closed
# stub and `(make-event-loop n)` returns #f there.
# ─────────────────────────────────────────────────────────────────────
if(EMSCRIPTEN)
    set(ESHKOL_EVENT_LOOP_SRC lib/core/event_loop_stub.c)
    set(ESHKOL_EVENT_LOOP_BACKEND "stub (no descriptors on this target)")
elseif(WIN32)
    set(ESHKOL_EVENT_LOOP_SRC lib/core/event_loop_iocp.c)
    set(ESHKOL_EVENT_LOOP_BACKEND "IOCP + WSAPoll/PeekNamedPipe readiness")
elseif(APPLE OR CMAKE_SYSTEM_NAME MATCHES "BSD|DragonFly")
    set(ESHKOL_EVENT_LOOP_SRC lib/core/event_loop_kqueue.c)
    set(ESHKOL_EVENT_LOOP_BACKEND "kqueue")
elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux" OR CMAKE_SYSTEM_NAME MATCHES "Android")
    set(ESHKOL_EVENT_LOOP_SRC lib/core/event_loop_epoll.c)
    set(ESHKOL_EVENT_LOOP_BACKEND "epoll")
else()
    set(ESHKOL_EVENT_LOOP_SRC lib/core/event_loop_stub.c)
    set(ESHKOL_EVENT_LOOP_BACKEND "stub (unrecognised platform)")
endif()
list(APPEND LIB_SRC ${ESHKOL_EVENT_LOOP_SRC})
message(STATUS "Event-loop backend: ${ESHKOL_EVENT_LOOP_BACKEND} (${ESHKOL_EVENT_LOOP_SRC})")

# Image I/O (built-in runtime codecs; no external codec library)
set(ESHKOL_IMAGE_CODEC_SRC
  lib/core/image_zlib.cpp
  lib/core/image_png.cpp
  lib/core/image_jpeg_decode.cpp
  lib/core/image_jpeg_encode.cpp
  lib/core/image_bmp.cpp
  lib/core/image_webp.cpp)
list(APPEND LIB_SRC lib/core/image_io.c ${ESHKOL_IMAGE_CODEC_SRC})
set_source_files_properties(lib/core/image_io.c PROPERTIES LANGUAGE CXX)

# C FFI (stable embedding API)
list(APPEND LIB_SRC lib/ffi/eshkol_ffi.cpp)

# Exclude XLA sources from main library when XLA is disabled
if(NOT ESHKOL_XLA_ENABLED)
    list(FILTER LIB_SRC EXCLUDE REGEX "lib/backend/xla/.*")
elseif(NOT UNIX)
    # The portable XLA host path may be enabled on Windows, but this PJRT
    # loader currently has only a POSIX implementation.
    list(FILTER LIB_SRC EXCLUDE REGEX "lib/backend/xla/pjrt_client\\.cpp$")
endif()

# Get REPL sources separately
file(GLOB REPL_SRC RELATIVE ${CMAKE_SOURCE_DIR} "lib/repl/*.cpp")

add_compile_definitions(
  ESHKOL_VER="${ESHKOL_RELEASE_VERSION}"
)

# ADR-0001 SS3 / ADR-0000 Stage 4. Whole-project, not per-target: the object
# header is a prefix every translation unit computes independently, so a
# per-target definition would let half the build disagree with the other half.
if(ESHKOL_MEMORY_ABI_V2)
    add_compile_definitions(ESHKOL_MEMORY_ABI_V2_ENABLED=1)
    message(STATUS "Eshkol object ABI: v2 (32-byte header, default — ADR-0012)")
else()
    message(STATUS "Eshkol object ABI: v1 (8-byte header, rollback mode)")
endif()

if(ESHKOL_USING_MSVC)
    set(ESHKOL_WARNING_FLAGS /W4 /wd4100 /wd4018)
    set(ESHKOL_HARDENING_FLAGS /GS)
    set(ESHKOL_EXE_COMPILE_FLAGS "")
else()
    set(ESHKOL_WARNING_FLAGS
      -Wall -Wextra -Wno-unused-parameter -Wno-sign-compare
      -Wformat -Wformat-security
    )
    set(ESHKOL_HARDENING_FLAGS -fstack-protector-strong)
    set(ESHKOL_EXE_COMPILE_FLAGS -fPIE)
endif()

# Runtime stratification starts here. `eshkol-runtime` is the archive linked
# into generated programs; `eshkol-static` remains the compiler/tool aggregate.
# Scheme's `round` is ties-to-even, which the backend emits as
# llvm.roundeven.f64. That intrinsic is an instruction on AArch64 and a call
# to the C library's `roundeven` on x86-64 without SSE4.1 in the baseline --
# and `roundeven` is C23, which neither the Windows CRT nor Apple's libm
# ships. lib/core/runtime_math_compat.c supplies it when the platform does
# not, which is decided here rather than by guessing from the platform name.
include(CheckSymbolExists)
set(CMAKE_REQUIRED_LIBRARIES_SAVED "${CMAKE_REQUIRED_LIBRARIES}")
list(APPEND CMAKE_REQUIRED_LIBRARIES m)
check_symbol_exists(roundeven "math.h" ESHKOL_HAVE_ROUNDEVEN)
set(CMAKE_REQUIRED_LIBRARIES "${CMAKE_REQUIRED_LIBRARIES_SAVED}")
if(ESHKOL_HAVE_ROUNDEVEN)
  add_compile_definitions(ESHKOL_HAVE_ROUNDEVEN=1)
  message(STATUS "roundeven: provided by the platform C library")
else()
  message(STATUS "roundeven: supplied by lib/core/runtime_math_compat.c")
endif()

set(ESHKOL_RUNTIME_CORE_SRC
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
)

set(ESHKOL_RUNTIME_HOSTED_SRC
  lib/backend/thread_pool.cpp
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
  # The capability policy store: one copy, linked by the native runtime, the
  # bytecode VM and the VM's WebAssembly bundle (scripts/lib/wasm_vm_sources.sh).
  lib/core/capability_policy.cpp
  lib/core/runtime_lifecycle_hosted.cpp
  lib/core/runtime_operations_hosted.cpp
  lib/core/runtime_parameters_hosted.cpp
  lib/core/runtime_language_coverage_hosted.cpp
  lib/core/runtime_reader_hosted.cpp
  lib/core/runtime_shutdown_hooks_hosted.cpp
  lib/core/runtime_signals_hosted.cpp
  lib/core/runtime_stack_hosted.cpp
  # Stackful coroutines (inc/eshkol/core/coroutine.h): stacks, the machine
  # context switch and the coroutine builtins. Hosted: it maps memory.
  lib/core/runtime_coroutines_hosted.cpp
  lib/core/linear_solve_hosted.cpp
  lib/core/runtime_string_ports_hosted.cpp
  lib/core/system_builtins.c
  lib/core/system_builtins_net_data.c
  # ESH-0011 event loop: hosted, not core — it is nothing but OS calls. Must
  # live in this list rather than only in LIB_SRC, because the event-loop
  # builtins in system_builtins.c are compiled into libeshkol-runtime.a and
  # every AOT/JIT user link resolves against that archive alone.
  lib/core/event_loop.c
  lib/core/http_event_server.c
  lib/core/collectives.c
)

# The selected event-loop backend is appended rather than listed above because
# tests/toolchain/runtime_core_boundary_test.cpp parses that set() block
# TEXTUALLY and requires every line to name a file that exists — a
# ${VARIABLE} reference inside the block reads as a missing source. Appending
# here (before the REMOVE_ITEM below) still keeps it out of
# ESHKOL_NON_RUNTIME_SRC, so it is compiled exactly once.
list(APPEND ESHKOL_RUNTIME_HOSTED_SRC ${ESHKOL_EVENT_LOOP_SRC})

list(REMOVE_ITEM LIB_SRC
  ${ESHKOL_RUNTIME_CORE_SRC}
  ${ESHKOL_RUNTIME_HOSTED_SRC}
)

set(ESHKOL_NON_RUNTIME_SRC ${LIB_SRC})

set(ESHKOL_BACKEND_RUNTIME_SRC
  lib/backend/blas_backend.cpp
  lib/backend/cpu_features.cpp
  lib/backend/eigen_cblas_compat.cpp
  lib/backend/parallel_codegen.cpp
  lib/backend/tensor_backward.cpp
  # Shared conv2d forward kernel (eshkol_rt_conv2d) the generated code calls;
  # must live in the slim runtime archive so AOT user binaries resolve it.
  lib/backend/tensor_conv_kernel.cpp
)

option(ESHKOL_ENABLE_EXPERIMENTAL_ESKM_V2 "Build provisional hosted ESKM v2 reader/writer" OFF)
if(ESHKOL_ENABLE_EXPERIMENTAL_ESKM_V2)
  add_compile_definitions(ESHKOL_ENABLE_EXPERIMENTAL_ESKM_V2=1)
endif()

set(ESHKOL_RUNTIME_SUPPORT_SRC
  # Forward half of the Eshkol <-> qLLM bridge (inc/eshkol/bridge/qllm_bridge.h).
  # Creates the AD_NODE_TENSOR_* / geometric nodes that lib/bridge/tensor_backward.cpp
  # already knows how to differentiate; without it those backward rules are unreachable.
  lib/bridge/qllm_bridge.cpp
  lib/bridge/qllm_interop.cpp
  lib/bridge/tensor_backward.cpp
  # Native AD primitive for squared geodesic distance and its product factors.
  lib/bridge/space_form_ad.cpp
  lib/bridge/tensorcore_adapter.cpp
  lib/core/crypto_primitives.c
  # Native face of the ADR-0018 signed-curvature chart (core.curvature).
  lib/core/curvature_runtime.c
  lib/core/keychain_native.c
  lib/core/dnc_api.c
  lib/core/image_io.c
  ${ESHKOL_IMAGE_CODEC_SRC}
  lib/core/inference.cpp
  lib/core/kb_persistence.cpp
  lib/core/sdnc_api.c
  # Exact-forward control fine-tuning of the constructed SDNC interpreter
  # (tied-gate threshold optimizer; ADR 0032).
  lib/core/sdnc_finetune.c
  lib/core/logic.cpp
  lib/core/logic_builtins.cpp
  lib/core/cdcl_sat.cpp
  lib/core/slg_table.cpp
  lib/core/nars_truth.cpp
  lib/core/forney_fg.cpp
  lib/core/soft_unify_semiring.cpp
  lib/core/asp_solver.cpp
  lib/core/diff_egglog.cpp
  lib/core/ce_persist.cpp
  lib/core/vsa_hdc.cpp
  lib/core/sheaf_workspace.cpp
  lib/core/gflownet_ebm.cpp
  lib/core/resident_cognition.cpp
  lib/core/holomorphic_wfr.cpp
  lib/core/staged_value_grad.cpp
  lib/core/dbsp_zset_kg.cpp
  lib/core/interval_taylor_enclosure.cpp
  lib/core/cert_chain_v2.cpp
  lib/core/recursive_ivm.cpp
  lib/core/program_capsule.cpp
  lib/core/cls_zset_memory.cpp
  lib/core/stl_control_loop.cpp
  lib/core/fenced_cognitive_ckpt.cpp
  lib/core/qtt_incremental_psi.cpp
  lib/core/starlight_unified_diff_zx.cpp
  lib/core/merkle.c
  lib/core/model_io_atomic.c
  lib/core/model_io.cpp
  lib/core/onnx_export.c
  lib/core/printer.cpp
  lib/core/prng.cpp
  lib/core/runtime_arena_cpp.cpp
  lib/core/runtime_frame_trace.cpp
  lib/core/gensym_sequence.cpp
  lib/core/runtime_gensym.cpp
  lib/core/runtime_type_name.cpp
  lib/core/symbol_intern.cpp
  lib/core/threads.c
  lib/core/net.c
  lib/core/tls.c
  lib/core/resource_lease.c
  lib/core/workspace.cpp
  lib/quantum/quantum_rng.c
  lib/quantum/quantum_rng_wrapper.c
)

if(ESHKOL_ENABLE_EXPERIMENTAL_ESKM_V2)
  list(APPEND ESHKOL_RUNTIME_SUPPORT_SRC lib/core/eskm_v2_preflight.c)
endif()

# Platform layer: windows/events, real-time audio, MIDI (ADR-0053).
set(ESHKOL_PLATFORM_STAGE sources)
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/EshkolPlatform.cmake")

list(REMOVE_ITEM ESHKOL_NON_RUNTIME_SRC
  ${ESHKOL_BACKEND_RUNTIME_SRC}
  ${ESHKOL_RUNTIME_SUPPORT_SRC}
)

# xla_runtime.cpp defines the runtime dispatch (eshkol_xla_elementwise/transpose
# /…) that generated code calls. It must live in the slim eshkol-runtime archive
# so AOT user binaries resolve those symbols — the runtime stratification
# otherwise leaves all of lib/backend/xla/ in eshkol-static only, breaking the
# XLA-build AOT link of the .esk tests. It has no MLIR codegen dependencies.
# Move it out of NON_RUNTIME so it isn't double-compiled into eshkol-static.
set(ESHKOL_XLA_RUNTIME_SRC "")
if(ESHKOL_XLA_ENABLED)
  set(ESHKOL_XLA_RUNTIME_SRC lib/backend/xla/xla_runtime.cpp)
  if(UNIX)
    # The PJRT wrapper uses the POSIX dlopen/dlsym interface. Keep it in the
    # guarded XLA runtime object set; native Windows support needs a loader
    # implementation using LoadLibrary/GetProcAddress.
    list(APPEND ESHKOL_XLA_RUNTIME_SRC
      lib/backend/xla/pjrt_client.cpp
      lib/backend/xla/stablehlo_emitter.cpp
      lib/backend/xla/device_lowering.cpp
      lib/backend/xla/geometric_lowering.cpp
      lib/backend/xla/region_formation.cpp
      lib/backend/xla/region_execution.cpp
      lib/backend/xla/training_step_lowering.cpp
      lib/backend/xla/shape_specialization_cache.cpp
      lib/ml/mixed_curvature_step.cpp
      lib/ml/training_checkpoint.cpp
      lib/ml/sharded_checkpoint.cpp
    )
  else()
    message(STATUS
      "PJRT plugin loading is unavailable on this platform; "
      "the XLA host runtime remains enabled"
    )
  endif()
  list(REMOVE_ITEM ESHKOL_NON_RUNTIME_SRC ${ESHKOL_XLA_RUNTIME_SRC})
endif()

list(LENGTH ESHKOL_RUNTIME_CORE_SRC ESHKOL_RUNTIME_CORE_SRC_COUNT)
list(LENGTH ESHKOL_RUNTIME_HOSTED_SRC ESHKOL_RUNTIME_HOSTED_SRC_COUNT)
message(STATUS
  "Runtime source sets: core=${ESHKOL_RUNTIME_CORE_SRC_COUNT}, "
  "hosted=${ESHKOL_RUNTIME_HOSTED_SRC_COUNT}"
)

set(ESHKOL_BUILD_INTERFACE_INCLUDE_DIRS
  "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/inc/>"
)
if(DEFINED ESHKOL_GENERATED_INCLUDE_DIR)
    list(APPEND ESHKOL_BUILD_INTERFACE_INCLUDE_DIRS
      "$<BUILD_INTERFACE:${ESHKOL_GENERATED_INCLUDE_DIR}>"
    )
endif()

# This is an offline loader contract test. Its fixture libraries export either
# no PJRT entry point or an intentionally incompatible API major version; no
# plugin discovery, device, or model is needed.
if(ESHKOL_BUILD_TESTS AND UNIX)
    add_executable(pjrt_cpu_execution_smoke
        tests/xla/pjrt_cpu_execution_smoke.cpp
        lib/backend/xla/pjrt_client.cpp
        lib/core/capability_policy.cpp
    )
    target_include_directories(pjrt_cpu_execution_smoke PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/inc
        ${CMAKE_CURRENT_SOURCE_DIR}/deps/pjrt
    )
    target_compile_features(pjrt_cpu_execution_smoke PRIVATE cxx_std_17)
    target_link_libraries(pjrt_cpu_execution_smoke PRIVATE ${CMAKE_DL_LIBS})
endif()

if(ESHKOL_XLA_ENABLED AND ESHKOL_BUILD_TESTS AND UNIX)
    add_executable(pjrt_loader_test
        tests/xla/pjrt_loader_test.cpp
        lib/backend/xla/pjrt_client.cpp
        lib/core/capability_policy.cpp
    )
    target_include_directories(pjrt_loader_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/inc
        ${CMAKE_CURRENT_SOURCE_DIR}/deps/pjrt
    )
    target_compile_features(pjrt_loader_test PRIVATE cxx_std_17)
    target_link_libraries(pjrt_loader_test PRIVATE ${CMAKE_DL_LIBS})


    add_library(pjrt_test_nonplugin MODULE tests/xla/pjrt_test_nonplugin.cpp)
    add_library(pjrt_test_incompatible MODULE tests/xla/pjrt_test_incompatible.cpp)
    add_library(pjrt_test_short_table MODULE tests/xla/pjrt_test_short_table.cpp)
    add_library(pjrt_test_null_initializer MODULE tests/xla/pjrt_test_null_initializer.cpp)
    add_library(pjrt_test_compatible MODULE tests/xla/pjrt_test_compatible.cpp)
    add_library(pjrt_test_missing_buffer_element_type MODULE
        tests/xla/pjrt_test_compatible.cpp
    )
    target_compile_definitions(pjrt_test_missing_buffer_element_type PRIVATE
        PJRT_TEST_MISSING_BUFFER_ELEMENT_TYPE=1
    )
    add_library(pjrt_test_output_mismatch MODULE
        tests/xla/pjrt_test_output_mismatch.cpp
    )
    target_compile_features(pjrt_test_output_mismatch PRIVATE cxx_std_17)
    target_include_directories(pjrt_test_output_mismatch PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/deps/pjrt
    )
    target_include_directories(pjrt_test_incompatible PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/deps/pjrt
    )
    target_include_directories(pjrt_test_short_table PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/deps/pjrt
    )
    target_include_directories(pjrt_test_null_initializer PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/deps/pjrt
    )
    target_include_directories(pjrt_test_compatible PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/deps/pjrt
    )
    target_include_directories(pjrt_test_missing_buffer_element_type PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/deps/pjrt
    )
    set_target_properties(
        pjrt_test_nonplugin pjrt_test_incompatible pjrt_test_short_table
        pjrt_test_null_initializer pjrt_test_compatible
        pjrt_test_missing_buffer_element_type pjrt_test_output_mismatch PROPERTIES
        PREFIX ""
    )
    add_dependencies(pjrt_loader_test
        pjrt_test_nonplugin pjrt_test_incompatible pjrt_test_short_table
        pjrt_test_null_initializer pjrt_test_compatible
        pjrt_test_missing_buffer_element_type pjrt_test_output_mismatch
    )

    add_test(NAME pjrt_loader_missing_library
        COMMAND pjrt_loader_test missing
            "${CMAKE_CURRENT_BINARY_DIR}/pjrt-intentionally-absent${CMAKE_SHARED_LIBRARY_SUFFIX}"
    )
    add_test(NAME pjrt_loader_non_pjrt_library
        COMMAND pjrt_loader_test nonplugin $<TARGET_FILE:pjrt_test_nonplugin>
    )
    add_test(NAME pjrt_loader_incompatible_api_version
        COMMAND pjrt_loader_test incompatible $<TARGET_FILE:pjrt_test_incompatible>
    )
    add_test(NAME pjrt_loader_short_api_table
        COMMAND pjrt_loader_test short $<TARGET_FILE:pjrt_test_short_table>
    )
    add_test(NAME pjrt_loader_null_initializer
        COMMAND pjrt_loader_test null_init $<TARGET_FILE:pjrt_test_null_initializer>
    )
    add_test(NAME pjrt_loader_compatible_initialize_unload
        COMMAND pjrt_loader_test compatible $<TARGET_FILE:pjrt_test_compatible>
    )
    add_test(NAME pjrt_loader_missing_buffer_element_type
        COMMAND pjrt_loader_test missing_element_type
            $<TARGET_FILE:pjrt_test_missing_buffer_element_type>
    )

    # Runtime control test: verifies the default-off path still executes a
    # host function and that the StableHLO entry point refuses to imply a
    # device compile when PJRT was not selected.
    add_executable(pjrt_runtime_control_test
        tests/xla/pjrt_runtime_control_test.cpp
    )
    target_include_directories(pjrt_runtime_control_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/inc
    )
    target_compile_options(pjrt_runtime_control_test PRIVATE ${LLVM_CXXFLAGS_LIST})
    eshkol_target_llvm_includes(pjrt_runtime_control_test)
    target_link_libraries(pjrt_runtime_control_test PRIVATE
        eshkol-static
        ${ESHKOL_EXTRA_LINK_LIBS}
        ${LLVM_LIBS_LIST}
        ${LLVM_SYSTEM_LIBS_LIST}
        ${CMAKE_DL_LIBS}
    )
    if(MLIR_AVAILABLE AND MLIR_LIBRARIES)
        target_link_libraries(pjrt_runtime_control_test PRIVATE ${MLIR_LIBRARIES})
    endif()
    if(STABLEHLO_LIBRARIES)
        target_link_libraries(pjrt_runtime_control_test PRIVATE ${STABLEHLO_LIBRARIES})
    endif()
    if(APPLE)
        target_link_libraries(pjrt_runtime_control_test PRIVATE "-framework Accelerate")
    else()
        target_link_options(pjrt_runtime_control_test PRIVATE "-Wl,--export-dynamic")
    endif()
    add_test(NAME pjrt_runtime_cpu_control
        COMMAND pjrt_runtime_control_test off
    )
    add_test(NAME pjrt_runtime_requested_plugin_refusal
        COMMAND pjrt_runtime_control_test missing-plugin
            "${CMAKE_CURRENT_BINARY_DIR}/pjrt-intentionally-absent${CMAKE_SHARED_LIBRARY_SUFFIX}"
    )

    # Offline fake-plugin controls prove output metadata mismatches refuse
    # before a host copy and still release input/output/executable handles.
    # Legacy pre-S0-S9 PJRT tests (superseded by pjrt_smoke_test, pjrt_roundtrip_test,
    # and bf16_numerics_test after the S0-S9 XLARuntime API consolidation).
    if(ESHKOL_BUILD_LEGACY_PJRT_TESTS)
    add_executable(pjrt_runtime_output_mismatch_test
        tests/xla/pjrt_runtime_output_mismatch_test.cpp
    )
    add_dependencies(pjrt_runtime_output_mismatch_test pjrt_test_output_mismatch)
    target_include_directories(pjrt_runtime_output_mismatch_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/inc
    )
    target_compile_options(pjrt_runtime_output_mismatch_test PRIVATE ${LLVM_CXXFLAGS_LIST})
    eshkol_target_llvm_includes(pjrt_runtime_output_mismatch_test)
    target_link_libraries(pjrt_runtime_output_mismatch_test PRIVATE
        eshkol-static
        ${ESHKOL_EXTRA_LINK_LIBS}
        ${LLVM_LIBS_LIST}
        ${LLVM_SYSTEM_LIBS_LIST}
        ${CMAKE_DL_LIBS}
    )
    if(MLIR_AVAILABLE AND MLIR_LIBRARIES)
        target_link_libraries(pjrt_runtime_output_mismatch_test PRIVATE ${MLIR_LIBRARIES})
    endif()
    if(STABLEHLO_LIBRARIES)
        target_link_libraries(pjrt_runtime_output_mismatch_test PRIVATE ${STABLEHLO_LIBRARIES})
    endif()
    if(APPLE)
        target_link_libraries(pjrt_runtime_output_mismatch_test PRIVATE "-framework Accelerate")
    else()
        target_link_options(pjrt_runtime_output_mismatch_test PRIVATE "-Wl,--export-dynamic")
    endif()
    add_test(NAME pjrt_runtime_output_dtype_mismatch
        COMMAND pjrt_runtime_output_mismatch_test dtype
            $<TARGET_FILE:pjrt_test_output_mismatch>
    )
    add_test(NAME pjrt_runtime_output_shape_mismatch
        COMMAND pjrt_runtime_output_mismatch_test shape
            $<TARGET_FILE:pjrt_test_output_mismatch>
    )
    add_test(NAME pjrt_runtime_reject_on_device_input
        COMMAND pjrt_runtime_output_mismatch_test on-device-input
            $<TARGET_FILE:pjrt_test_output_mismatch>
    )
    add_test(NAME pjrt_runtime_reject_on_device_output
        COMMAND pjrt_runtime_output_mismatch_test on-device-output
            $<TARGET_FILE:pjrt_test_output_mismatch>
    )

    # Typed host descriptors exercise semantic f32/bf16 metadata, same-width
    # integer mismatches, and all-or-nothing host output staging offline.
    add_executable(pjrt_typed_buffers_test
        tests/xla/pjrt_typed_buffers_test.cpp
    )
    add_dependencies(pjrt_typed_buffers_test pjrt_test_output_mismatch)
    target_include_directories(pjrt_typed_buffers_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/inc
        ${CMAKE_CURRENT_SOURCE_DIR}/deps/pjrt
    )
    target_compile_options(pjrt_typed_buffers_test PRIVATE ${LLVM_CXXFLAGS_LIST})
    eshkol_target_llvm_includes(pjrt_typed_buffers_test)
    target_link_libraries(pjrt_typed_buffers_test PRIVATE
        eshkol-static ${ESHKOL_EXTRA_LINK_LIBS} ${LLVM_LIBS_LIST}
        ${LLVM_SYSTEM_LIBS_LIST} ${CMAKE_DL_LIBS}
    )
    if(MLIR_AVAILABLE AND MLIR_LIBRARIES)
        target_link_libraries(pjrt_typed_buffers_test PRIVATE ${MLIR_LIBRARIES})
    endif()
    if(STABLEHLO_LIBRARIES)
        target_link_libraries(pjrt_typed_buffers_test PRIVATE ${STABLEHLO_LIBRARIES})
    endif()
    if(APPLE)
        target_link_libraries(pjrt_typed_buffers_test PRIVATE "-framework Accelerate")
    else()
        target_link_options(pjrt_typed_buffers_test PRIVATE "-Wl,--export-dynamic")
    endif()
    foreach(_pjrt_typed_mode f32 bf16 f32-matrix f32-int32 bf16-uint16 later-transfer-failure overflow negative on-device output-shape output-on-device invalid-output-type)
        add_test(NAME pjrt_typed_buffers_${_pjrt_typed_mode}
            COMMAND pjrt_typed_buffers_test ${_pjrt_typed_mode}
                $<TARGET_FILE:pjrt_test_output_mismatch>
        )
    endforeach()

    add_executable(pjrt_reusable_program_test
        tests/xla/pjrt_reusable_program_test.cpp
    )
    add_dependencies(pjrt_reusable_program_test pjrt_test_output_mismatch)
    target_include_directories(pjrt_reusable_program_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    target_compile_options(pjrt_reusable_program_test PRIVATE ${LLVM_CXXFLAGS_LIST})
    eshkol_target_llvm_includes(pjrt_reusable_program_test)
    target_link_libraries(pjrt_reusable_program_test PRIVATE
        eshkol-static ${ESHKOL_EXTRA_LINK_LIBS} ${LLVM_LIBS_LIST}
        ${LLVM_SYSTEM_LIBS_LIST} ${CMAKE_DL_LIBS}
    )
    if(MLIR_AVAILABLE AND MLIR_LIBRARIES)
        target_link_libraries(pjrt_reusable_program_test PRIVATE ${MLIR_LIBRARIES})
    endif()
    if(STABLEHLO_LIBRARIES)
        target_link_libraries(pjrt_reusable_program_test PRIVATE ${STABLEHLO_LIBRARIES})
    endif()
    if(APPLE)
        target_link_libraries(pjrt_reusable_program_test PRIVATE "-framework Accelerate")
    else()
        target_link_options(pjrt_reusable_program_test PRIVATE "-Wl,--export-dynamic")
    endif()
    foreach(control reuse baseline owner reinit moved-from compile-fail no-active
            uninitialized empty typed-dtype typed-shape
            typed-on-device-input typed-on-device-output)
        add_test(NAME pjrt_reusable_program_${control}
            COMMAND pjrt_reusable_program_test ${control}
                $<TARGET_FILE:pjrt_test_output_mismatch>
        )
    endforeach()
    endif() # ESHKOL_BUILD_LEGACY_PJRT_TESTS
endif()

# ───────────────────────────────────────────────────────────────────────────
# EXHAUSTIVE CLOSED-ENUM DISPATCH  (see inc/eshkol/exhaustive_dispatch.h)
#
# PR #498 found four tensor-valued AD node types falling into an early
# `default:` in eshkol_tensor_backward_dispatch that did nothing: gradients
# exactly 0.0, no diagnostic, exit 0. The default's comment asserted the case
# was impossible, reasoning from a numeric band of enum values that the four
# new node types had already left. The same shape produced ESH-0214d, where
# heap subtypes dropped to a shallow-leaf `default:` in the region evacuator.
#
# The files below own dispatch over CLOSED enums — enums the program itself
# produces every value of — and their switches carry no `default:`. Compiling
# them with -Werror=switch -Werror=switch-enum turns "someone added an enum
# member and did not handle it here" from a runtime silence into a build
# failure. Both flags are needed: -Wswitch is the one that fires for an
# unhandled member in a default-less switch, and -Wswitch-enum is the one that
# still fires once someone re-adds a `default:` — which is precisely the move
# that reopens this class, and precisely where -Wswitch goes quiet.
#
# SCOPE IS DELIBERATELY NARROW. This is set per source file, not globally:
# switches over values that arrive from OUTSIDE the program (bytecode opcodes,
# serialized subtype bytes, FFI integers) are dispatching over an open set and
# must keep a default — a LOUD, value-naming abort. Arming those files would
# force a dishonest exhaustiveness onto genuinely open dispatch. Individual
# switches inside otherwise-unarmed files use ESHKOL_EXHAUSTIVE_SWITCH_BEGIN /
# _END from inc/eshkol/exhaustive_dispatch.h instead.
#
# MSVC has no equivalent diagnostic; on that toolchain the property is carried
# by the other compilers in the matrix, and the ICC invariant
# INV-closed-enum-dispatch-exhaustive re-derives it from source on every lane.
function(eshkol_require_exhaustive_dispatch)
    if(ESHKOL_USING_MSVC)
        return()
    endif()
    foreach(_src ${ARGN})
        get_source_file_property(_existing "${_src}" COMPILE_OPTIONS)
        if(_existing STREQUAL "NOTFOUND")
            set(_existing "")
        endif()
        # BOTH diagnostics, because they are not redundant and each covers a
        # hole the other leaves. -Wswitch is what actually fires for a member
        # unhandled in a switch that has no default (measured: adding an AD
        # node type with no arm reports under -Wswitch, so escalating only
        # -Wswitch-enum would have shipped a red-proof that produced a warning
        # and a green build). -Wswitch-enum is what still fires when someone
        # re-adds a `default:` — the exact move that reopens this class, and
        # the one -Wswitch goes silent for.
        list(APPEND _existing "-Werror=switch" "-Werror=switch-enum")
        set_source_files_properties("${_src}" PROPERTIES COMPILE_OPTIONS "${_existing}")
    endforeach()
endfunction()

eshkol_require_exhaustive_dispatch(
  # Reverse-mode AD dispatch over ad_node_type_t. The #498 site itself: the
  # switch is generated-plus-hand-written from inc/eshkol/ad_node_registry.def
  # and names all 83 node types with no default.
  lib/backend/tensor_backward.cpp
  # The bridge backward table, generated from the same registry rows.
  lib/bridge/tensor_backward.cpp
  # Region evacuation: heap_subtype_t -> EvacKind classification and the
  # EvacKind interior-walk switch. The ESH-0214d class — a subtype that falls
  # to a shallow leaf copy leaves interior pointers in a reclaimed arena.
  # The other region units keep the flags they were compiled with before the
  # region code was split into four translation units.
  lib/core/runtime_regions.cpp
  lib/core/runtime_regions_evacuation.cpp
  lib/core/runtime_regions_handles.cpp
  lib/core/runtime_regions_resident.cpp
)

function(eshkol_apply_common_compile_settings target_name)
    target_include_directories(${target_name} PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/inc/"
    )
    if(DEFINED ESHKOL_GENERATED_INCLUDE_DIR)
        target_include_directories(${target_name} PRIVATE "${ESHKOL_GENERATED_INCLUDE_DIR}")
    endif()
    target_compile_options(${target_name} PRIVATE
      $<$<COMPILE_LANGUAGE:C,CXX>:${LLVM_CXXFLAGS_LIST}>
      $<$<COMPILE_LANGUAGE:C,CXX>:${ESHKOL_WARNING_FLAGS}>
      $<$<COMPILE_LANGUAGE:C,CXX>:${ESHKOL_HARDENING_FLAGS}>
    )
    if(NOT ESHKOL_USING_MSVC)
        target_compile_definitions(${target_name} PRIVATE $<$<NOT:$<CONFIG:Debug>>:_FORTIFY_SOURCE=2>)
    endif()
    target_compile_definitions(${target_name} PRIVATE ESHKOL_LLVM_BACKEND_ENABLED)
    target_compile_definitions(${target_name} PRIVATE ESHKOL_VM_LIBRARY_MODE)
    eshkol_target_llvm_includes(${target_name})
endfunction()

add_library(eshkol-runtime-core-obj OBJECT ${ESHKOL_RUNTIME_CORE_SRC})
add_library(eshkol-runtime-hosted-obj OBJECT ${ESHKOL_RUNTIME_HOSTED_SRC})
add_library(eshkol-backend-runtime-obj OBJECT ${ESHKOL_BACKEND_RUNTIME_SRC})
add_library(eshkol-runtime-support-obj OBJECT ${ESHKOL_RUNTIME_SUPPORT_SRC})
target_link_libraries(eshkol-runtime-support-obj PRIVATE eshkol-qllm-abi)
if(ESHKOL_TLS_OPENSSL_FOUND)
    set_source_files_properties(lib/core/tls.c PROPERTIES
        COMPILE_DEFINITIONS ESHKOL_TLS_AVAILABLE=${ESHKOL_TLS_AVAILABLE})
    target_link_libraries(eshkol-runtime-support-obj PRIVATE OpenSSL::SSL OpenSSL::Crypto)
else()
    set_source_files_properties(lib/core/tls.c PROPERTIES
        COMPILE_DEFINITIONS ESHKOL_TLS_AVAILABLE=${ESHKOL_TLS_AVAILABLE})
endif()
set(ESHKOL_VM_UNITY_OBJECTS)
if(ESHKOL_VM_UNITY_SRC)
    add_library(eshkol-vm-unity-obj OBJECT ${ESHKOL_VM_UNITY_SRC})
    set(ESHKOL_VM_UNITY_OBJECTS $<TARGET_OBJECTS:eshkol-vm-unity-obj>)
endif()
set(ESHKOL_GPU_RUNTIME_OBJECTS)
if(GPU_SOURCES)
    add_library(eshkol-gpu-runtime-obj OBJECT ${GPU_SOURCES})
    set(ESHKOL_GPU_RUNTIME_OBJECTS $<TARGET_OBJECTS:eshkol-gpu-runtime-obj>)
endif()
set(ESHKOL_XLA_RUNTIME_OBJECTS)
if(ESHKOL_XLA_RUNTIME_SRC)
    add_library(eshkol-xla-runtime-obj OBJECT ${ESHKOL_XLA_RUNTIME_SRC})
    if(ESHKOL_XLA_ENABLED AND UNIX)
        target_compile_definitions(eshkol-xla-runtime-obj PRIVATE
            ESHKOL_XLA_PJRT_AVAILABLE=1
        )
    endif()
    set(ESHKOL_XLA_RUNTIME_OBJECTS $<TARGET_OBJECTS:eshkol-xla-runtime-obj>)
endif()

foreach(_eshkol_runtime_obj_target IN ITEMS
    eshkol-runtime-core-obj
    eshkol-runtime-hosted-obj
    eshkol-backend-runtime-obj
    eshkol-runtime-support-obj
)
    eshkol_apply_common_compile_settings(${_eshkol_runtime_obj_target})
endforeach()
if(ESHKOL_HAVE_MKOSTEMP)
    target_compile_definitions(eshkol-runtime-support-obj PRIVATE
        ESHKOL_HAVE_MKOSTEMP=1)
endif()
# Object-library sources are compiled before eshkol-runtime/eshkol-static link
# interfaces are evaluated.  Apply BLAS usage requirements to the object that
# includes cblas.h as well as to the final archives below.
if(ESHKOL_BLAS_USAGE_TARGET)
    target_link_libraries(eshkol-backend-runtime-obj PRIVATE
        ${ESHKOL_BLAS_USAGE_TARGET})
endif()
if(TARGET eshkol-vm-unity-obj)
    eshkol_apply_common_compile_settings(eshkol-vm-unity-obj)
    eshkol_apply_vm_limit_definitions(eshkol-vm-unity-obj)
    if(CMAKE_C_COMPILER_ID MATCHES "Clang|GNU")
        target_compile_options(eshkol-vm-unity-obj PRIVATE -Wno-unused-function)
    endif()
endif()
if(ESHKOL_VM_UNITY_SRC)
    add_library(eshkol-vm-embed-obj OBJECT lib/backend/eshkol_vm.c)
    set_target_properties(eshkol-vm-embed-obj PROPERTIES
        POSITION_INDEPENDENT_CODE ON C_STANDARD 11 C_STANDARD_REQUIRED ON)
    target_compile_definitions(eshkol-vm-embed-obj PRIVATE ESHKOL_VM_LIBRARY_MODE)
    eshkol_apply_common_compile_settings(eshkol-vm-embed-obj)
    eshkol_apply_vm_limit_definitions(eshkol-vm-embed-obj)
    if(CMAKE_C_COMPILER_ID MATCHES "Clang|GNU")
        target_compile_options(eshkol-vm-embed-obj PRIVATE -Wno-unused-function)
    endif()

    add_library(eshkol-vm-static STATIC $<TARGET_OBJECTS:eshkol-vm-embed-obj>)
    set_target_properties(eshkol-vm-static PROPERTIES OUTPUT_NAME "eshkol-vm")
    target_include_directories(eshkol-vm-static PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/inc>)

    # Interpreter hosts can load the same C API directly into their process.
    add_library(eshkol-vm-embed SHARED $<TARGET_OBJECTS:eshkol-vm-embed-obj>)
    set_target_properties(eshkol-vm-embed PROPERTIES
        LINKER_LANGUAGE CXX WINDOWS_EXPORT_ALL_SYMBOLS ON)
    target_include_directories(eshkol-vm-embed PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/inc>)
    add_library(eshkol::vm_embed ALIAS eshkol-vm-embed)
endif()
if(TARGET eshkol-gpu-runtime-obj)
    eshkol_apply_common_compile_settings(eshkol-gpu-runtime-obj)
    if(CUDAToolkit_FOUND)
        target_include_directories(eshkol-gpu-runtime-obj SYSTEM PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
    endif()
    if(ESHKOL_VULKAN_COMPUTE_ENABLED)
        # Only the GPU backend objects see the Vulkan switch. The admission
        # probe's host references must stay unfused.
        target_compile_definitions(eshkol-gpu-runtime-obj PRIVATE ESHKOL_GPU_VULKAN_ENABLED=1)
        if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
            set_source_files_properties(
                "${CMAKE_CURRENT_SOURCE_DIR}/lib/backend/gpu/gpu_vulkan.c"
                PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
        endif()
    endif()
endif()
if(TARGET eshkol-xla-runtime-obj)
    eshkol_apply_common_compile_settings(eshkol-xla-runtime-obj)
    eshkol_target_llvm_includes(eshkol-xla-runtime-obj)
endif()

# ── Position independence for the generated-program runtime ────────────────
#
# `libeshkol-runtime.a` is linked into `--shared-lib` output, and an ELF linker
# REFUSES a non-PIC object in a `-shared` link ("relocation R_X86_64_32S ...
# can not be used when making a shared object; recompile with -fPIC").  So
# position independence is not an optimization choice here: it is a property
# the artifact must have for a documented capability to work at all.  macOS
# hid this because Mach-O codegen is position-independent by default; both
# Linux lite lanes caught it.
#
# The property is set on the OBJECT libraries, not on the `eshkol-runtime`
# archive below.  That is the load-bearing detail: the archive only aggregates
# `$<TARGET_OBJECTS:...>`, and compile flags come from the target that does the
# compiling, so POSITION_INDEPENDENT_CODE on the STATIC target would be a
# silent no-op.
#
# In ordinary builds, deliberately set PIC on only the runtime and agent-FFI
# targets consumed by generated `-shared` outputs; the compiler, parser and
# REPL are linked only into executables. The optional Python ELF extension
# force-loads those archives and the static agent dependency closure too, so
# CMAKE_POSITION_INDEPENDENT_CODE is enabled near project() above, before any
# targets or FetchContent dependencies are created, only for that build mode.
#
# Accepted consequence: these objects are also members of `eshkol-static`, so
# the compiler's own runtime half becomes PIC too.  The alternative — a second,
# PIC-only copy of the runtime archive — was rejected: it doubles runtime
# compile time and adds a permanent second artifact to build, install, discover
# (resolve_runtime_archive) and ship, to avoid a cost that is small on x86-64
# global-data access and already largely paid, since these objects are linked
# into executables built -fPIE and most Linux distributions default to PIE.
set(ESHKOL_RUNTIME_PIC_OBJ_TARGETS
    eshkol-runtime-core-obj
    eshkol-runtime-hosted-obj
    eshkol-backend-runtime-obj
    eshkol-runtime-support-obj
)
foreach(_eshkol_pic_target IN ITEMS
    eshkol-vm-unity-obj
    eshkol-gpu-runtime-obj
    eshkol-xla-runtime-obj
)
    if(TARGET ${_eshkol_pic_target})
        list(APPEND ESHKOL_RUNTIME_PIC_OBJ_TARGETS ${_eshkol_pic_target})
    endif()
endforeach()
foreach(_eshkol_pic_target IN LISTS ESHKOL_RUNTIME_PIC_OBJ_TARGETS)
    set_target_properties(${_eshkol_pic_target} PROPERTIES
        POSITION_INDEPENDENT_CODE ON)
endforeach()

set(ESHKOL_RUNTIME_OBJECTS
  $<TARGET_OBJECTS:eshkol-runtime-core-obj>
  $<TARGET_OBJECTS:eshkol-runtime-hosted-obj>
  $<TARGET_OBJECTS:eshkol-backend-runtime-obj>
  $<TARGET_OBJECTS:eshkol-runtime-support-obj>
  ${ESHKOL_GPU_RUNTIME_OBJECTS}
  ${ESHKOL_XLA_RUNTIME_OBJECTS}
  ${ESHKOL_VM_UNITY_OBJECTS}
)

add_library(eshkol-runtime STATIC
  ${ESHKOL_RUNTIME_OBJECTS}
)
# Agent implementations need the native runtime helpers, never compiler-generated
# incremental objects. Reuse the already compiled objects in an uninstalled base
# archive so bootstrapping the compiler cannot depend on its own output.
add_library(eshkol-runtime-base STATIC EXCLUDE_FROM_ALL ${ESHKOL_RUNTIME_OBJECTS})
target_include_directories(eshkol-runtime-base PUBLIC ${ESHKOL_BUILD_INTERFACE_INCLUDE_DIRS})
target_link_libraries(eshkol-runtime-base PUBLIC
    "$<TARGET_PROPERTY:eshkol-runtime,INTERFACE_LINK_LIBRARIES>")
target_include_directories(
  eshkol-runtime
  PUBLIC
    ${ESHKOL_BUILD_INTERFACE_INCLUDE_DIRS}
)

# Create static library for compiler/tools. The generated-program runtime is
# split into libeshkol-runtime.a so user binaries no longer force-load LLVM
# compiler objects.
add_library(eshkol-static STATIC
  ${ESHKOL_NON_RUNTIME_SRC}
  ${ESHKOL_RUNTIME_OBJECTS}
)
target_include_directories(
  eshkol-static
  PUBLIC
    ${ESHKOL_BUILD_INTERFACE_INCLUDE_DIRS}
)
eshkol_apply_common_compile_settings(eshkol-static)
target_link_libraries(eshkol-static PUBLIC eshkol-qllm-abi)
target_link_libraries(eshkol-runtime PUBLIC eshkol-qllm-abi)

# LLVM-free workspace analysis.  Keep the parser, semantic identity tables,
# module graph, and path resolver in a separately linkable target so analysis
# clients cannot acquire the execution backend merely by asking for `check`.
# The runtime archive is intentionally the only dependency: it contains the
# hosted reader/runtime support but no LLVM libraries or code-generation TU.
add_library(eshkol-workspace STATIC
  lib/frontend/parser.cpp
  lib/frontend/parser_ast_transforms.cpp
  lib/frontend/parser_tokenizer.cpp
  lib/frontend/parser_types.cpp
  lib/frontend/parser_datum.cpp
  lib/frontend/differentiation_graph.cpp
  lib/frontend/scalar_lowering.cpp
  lib/frontend/ast_strings.cpp
  lib/frontend/source_paths.cpp
  lib/frontend/node_identity.cpp
  lib/frontend/semantic_identity.cpp
  lib/frontend/syntax_datum.cpp
  lib/frontend/diagnostic.cpp
  lib/frontend/library_registry.cpp
  lib/core/doc_query.cpp
  lib/frontend/module_interface.cpp
  lib/frontend/interop_emit.cpp
  lib/frontend/workspace.cpp
  lib/types/hott_types.cpp
  lib/types/hott_forms.cpp
  lib/types/cubical/interval.cpp
  lib/types/cubical/eval.cpp
  lib/types/cubical/conv.cpp
  lib/types/cubical/elab.cpp
  lib/types/cubical/decl.cpp
  lib/types/cubical/post_cubical.cpp
  lib/types/type_relation.cpp
  lib/types/quantum_index.cpp
  lib/types/type_term.cpp
  lib/types/witness_reflection.cpp
  lib/core/ast.cpp
)
target_include_directories(eshkol-workspace PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/inc)
target_compile_features(eshkol-workspace PUBLIC cxx_std_20)
target_compile_options(eshkol-workspace PRIVATE
  ${ESHKOL_WARNING_FLAGS} ${ESHKOL_HARDENING_FLAGS})
target_link_libraries(eshkol-workspace PUBLIC eshkol-runtime)

if(ESHKOL_TENSORCORE_ENABLED)
    target_compile_definitions(eshkol-runtime-support-obj PRIVATE
        ESHKOL_TENSORCORE_ENABLED=1
    )
    target_link_libraries(eshkol-runtime-support-obj PRIVATE ${ESHKOL_TENSORCORE_TARGET})
    target_link_libraries(eshkol-runtime PUBLIC ${ESHKOL_TENSORCORE_TARGET})
    target_link_libraries(eshkol-static PUBLIC ${ESHKOL_TENSORCORE_TARGET})
endif()

# Unified front door for non-executing workspace analysis.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/exe/eshkol.cpp")
    add_executable(eshkol exe/eshkol.cpp)
    target_compile_features(eshkol PRIVATE cxx_std_20)
    target_include_directories(eshkol PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    target_link_libraries(eshkol PRIVATE eshkol-workspace eshkol-runtime)
    install(TARGETS eshkol DESTINATION bin)
endif()

if(ESHKOL_QUANTUM_ENABLED)
    # The runtime wrapper is the one place that includes Moonlab's stable QRNG
    # header; target usage requirements provide the verified src/ include path.
    target_compile_definitions(eshkol-runtime-support-obj PRIVATE ESHKOL_MOONLAB_QRNG_ENABLED=1)
    target_link_libraries(eshkol-runtime-support-obj PRIVATE quantumsim)

    # Both archives carry the wrapper object.  Keep quantumsim PUBLIC so
    # CMake consumers and the Eshkol host executables link the same target.
    target_link_libraries(eshkol-runtime PUBLIC quantumsim)
    target_link_libraries(eshkol-static PUBLIC quantumsim)
endif()

# Extract library directories from LDFLAGS for proper linking
if(NOT LLVM_LIBRARY_DIRS)
    set(LLVM_LIBRARY_DIRS "")
    if(ESHKOL_USING_MSVC)
        string(REGEX MATCHALL "[-/]LIBPATH:[^ ]+" LLVM_LIBRARY_DIR_FLAGS "${LLVM_LDFLAGS}")
        foreach(lib_dir_flag ${LLVM_LIBRARY_DIR_FLAGS})
            string(REGEX REPLACE "^[-/]LIBPATH:" "" lib_dir "${lib_dir_flag}")
            file(TO_CMAKE_PATH "${lib_dir}" lib_dir)
            list(APPEND LLVM_LIBRARY_DIRS "${lib_dir}")
        endforeach()
    else()
        string(REGEX MATCHALL "-L[^ ]+" LLVM_LIBRARY_DIR_FLAGS "${LLVM_LDFLAGS}")
        foreach(lib_dir_flag ${LLVM_LIBRARY_DIR_FLAGS})
            string(REGEX REPLACE "^-L" "" lib_dir "${lib_dir_flag}")
            list(APPEND LLVM_LIBRARY_DIRS "${lib_dir}")
        endforeach()
    endif()
endif()

# Add library directories if found
if(LLVM_LIBRARY_DIRS)
    target_link_directories(eshkol-static PRIVATE ${LLVM_LIBRARY_DIRS})
endif()
if(TARGET pjrt_runtime_control_test AND LLVM_LIBRARY_DIRS)
    # This test target is declared before LLVM's library search directories are
    # normalized from llvm-config; attach them here after that discovery.
    target_link_directories(pjrt_runtime_control_test PRIVATE ${LLVM_LIBRARY_DIRS})
endif()
if(TARGET pjrt_runtime_output_mismatch_test AND LLVM_LIBRARY_DIRS)
    target_link_directories(pjrt_runtime_output_mismatch_test PRIVATE ${LLVM_LIBRARY_DIRS})
endif()
if(TARGET pjrt_typed_buffers_test AND LLVM_LIBRARY_DIRS)
    target_link_directories(pjrt_typed_buffers_test PRIVATE ${LLVM_LIBRARY_DIRS})
endif()
if(TARGET pjrt_reusable_program_test AND LLVM_LIBRARY_DIRS)
    target_link_directories(pjrt_reusable_program_test PRIVATE ${LLVM_LIBRARY_DIRS})
endif()

# Propagate the runtime's transitive system link deps (Apple CoreFoundation/
# Security, Windows Advapi32/Ntdll, clang builtins) to the static/runtime
# libraries' PUBLIC interface. Image I/O adds none: its codecs are built in. Previously
# these lived only on the eshkol-run/eshkol-repl executables, so a downstream
# consumer linking libeshkol-static.a directly (e.g. libnoesis-core) hit
# "Undefined symbols: _CGImageDestinationCreateWithURL ..." and had to re-declare
# the frameworks itself. The library should own its transitive link deps.
if(ESHKOL_EXTRA_LINK_LIBS)
    target_link_libraries(eshkol-runtime PUBLIC ${ESHKOL_EXTRA_LINK_LIBS})
    target_link_libraries(eshkol-static PUBLIC ${ESHKOL_EXTRA_LINK_LIBS})
endif()

# Link BLAS libraries if available
if(ESHKOL_BLAS_ENABLED AND BLAS_LIBRARIES)
    target_link_libraries(eshkol-runtime PUBLIC ${BLAS_LIBRARIES})
    target_link_libraries(eshkol-static PUBLIC ${BLAS_LIBRARIES})
endif()

if(ESHKOL_BUILD_TESTS AND ESHKOL_BLAS_ENABLED)
    find_package(Threads REQUIRED)
    add_executable(eshkol-blas-peak-calibration-test
        tests/backend/blas_peak_calibration_test.cpp)
    target_link_libraries(eshkol-blas-peak-calibration-test PRIVATE Threads::Threads)
    add_executable(eshkol-blas-provider-test
        tests/backend/blas_provider_test.cpp)
    target_include_directories(eshkol-blas-provider-test PRIVATE
        ${CMAKE_SOURCE_DIR}/inc)
    target_link_libraries(eshkol-blas-provider-test PRIVATE eshkol-runtime)
    if(BUILD_TESTING)
        add_test(NAME blas-peak-calibration COMMAND eshkol-blas-peak-calibration-test)
        set_tests_properties(blas-peak-calibration PROPERTIES RUN_SERIAL TRUE)
        set_tests_properties(blas-peak-calibration PROPERTIES TIMEOUT 30)
        add_test(NAME blas-provider COMMAND eshkol-blas-provider-test)
        set_tests_properties(blas-provider PROPERTIES TIMEOUT 30)
    endif()
endif()

# Link MLIR and StableHLO libraries if available (for full XLA backend)
if(ESHKOL_XLA_ENABLED AND MLIR_AVAILABLE AND MLIR_LIBRARIES)
    target_link_libraries(eshkol-static PUBLIC ${MLIR_LIBRARIES})
    if(STABLEHLO_AVAILABLE AND STABLEHLO_LIBRARIES)
        target_link_libraries(eshkol-static PUBLIC ${STABLEHLO_LIBRARIES})
        message(STATUS "Linking StableHLO libraries: ${STABLEHLO_LIBRARIES}")
    endif()
endif()

if(GPU_FOUND AND GPU_LIBRARIES)
    target_link_libraries(eshkol-runtime PUBLIC ${GPU_LIBRARIES})
    target_link_libraries(eshkol-static PUBLIC ${GPU_LIBRARIES})
    message(STATUS "Linking GPU libraries: ${GPU_LIBRARIES}")
endif()
# Metal shader embedding: gpu_memory.mm includes the generated .inc file
if(TARGET metal_sf64_shader AND TARGET eshkol-gpu-runtime-obj)
    add_dependencies(eshkol-gpu-runtime-obj metal_sf64_shader)
    target_include_directories(eshkol-gpu-runtime-obj PRIVATE ${CMAKE_BINARY_DIR})
endif()

# Crypto system libs for lib/core/crypto_primitives.c (SHA256/HMAC/secure
# random — see ESHKOL_RUNTIME_SUPPORT_SRC above). Always compiled into
# eshkol-runtime/eshkol-static, so these link unconditionally here,
# independent of ESHKOL_BUILD_AGENT_FFI (which historically gated the same
# symbols via a separate, optional archive — Noesis bug report #2,
# 2026-07-04). This covers the `eshkol-run`/`eshkol-repl` tool binaries and
# any other CMake target linking eshkol-runtime/eshkol-static directly; the
# AOT-compiled-user-program link path (raw clang++ invocation in
# exe/eshkol-run.cpp) is covered separately — see append_host_runtime_link_args()
# there for non-Apple, and the hardcoded Apple framework list for Apple.
if(APPLE)
    target_link_libraries(eshkol-runtime PUBLIC "-framework CoreFoundation")
    target_link_libraries(eshkol-static PUBLIC "-framework CoreFoundation")
    target_link_libraries(eshkol-runtime PUBLIC "-framework Security")
    target_link_libraries(eshkol-static PUBLIC "-framework Security")
elseif(WIN32)
    # ws2_32: Winsock for the socket half of lib/core/event_loop_iocp.c (ESH-0011).
    target_link_libraries(eshkol-runtime PUBLIC bcrypt ws2_32)
    target_link_libraries(eshkol-static PUBLIC bcrypt ws2_32)
elseif(OpenSSL_FOUND)
    target_link_libraries(eshkol-runtime PUBLIC OpenSSL::Crypto)
    target_link_libraries(eshkol-static PUBLIC OpenSSL::Crypto)
endif()
if(ESHKOL_TLS_OPENSSL_FOUND)
    target_link_libraries(eshkol-runtime PUBLIC OpenSSL::SSL OpenSSL::Crypto)
    target_link_libraries(eshkol-static PUBLIC OpenSSL::SSL OpenSSL::Crypto)
endif()

# Public C11 embedding target. The VM unity archive contains the VM/compiler
# implementation; external consumers also need the hosted runtime and the
# C++/platform closure carried by that runtime.
if(TARGET eshkol-vm-static)
    set(_ESHKOL_VM_CXX_RUNTIME "")
    foreach(_runtime IN ITEMS c++ stdc++)
        if(_runtime IN_LIST CMAKE_CXX_IMPLICIT_LINK_LIBRARIES)
            set(_ESHKOL_VM_CXX_RUNTIME "${_runtime}")
            break()
        endif()
    endforeach()
    # The installed consumer may enable only C. Record the C++ runtime
    # selected by the producer instead of guessing from its consumer.
    file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/EshkolVmLink.cmake"
        "set(_eshkol_vm_cxx_runtime \"${_ESHKOL_VM_CXX_RUNTIME}\")\n")
    target_link_libraries(eshkol-vm-static PUBLIC
        eshkol-runtime ${CMAKE_DL_LIBS} ${_ESHKOL_VM_CXX_RUNTIME})
    target_link_libraries(eshkol-vm-embed PRIVATE eshkol-runtime ${CMAKE_DL_LIBS})
    add_library(eshkol::vm ALIAS eshkol-vm-static)
    if(ESHKOL_BUILD_TESTS)
        add_executable(eskb_environment_metadata_test tests/vm/eskb_environment_metadata_test.c)
        target_include_directories(eskb_environment_metadata_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/inc)
        add_test(NAME eskb_environment_metadata
            COMMAND eskb_environment_metadata_test ${CMAKE_CURRENT_BINARY_DIR}/eskb-environment-test.eskb)
        add_executable(vm_embed_sdnc_test tests/vm/embed_sdnc_test.c)
        target_link_libraries(vm_embed_sdnc_test PRIVATE eshkol::vm_embed)
        add_test(NAME vm_embed_sdnc COMMAND vm_embed_sdnc_test)
        # Embedded instances on separate threads compile concurrently; the
        # compiler's process-wide state serializes them and every answer is
        # the instance's own.
        find_package(Threads REQUIRED)
        # The compiler's tables are shared by every VM in the process, so one
        # instance must not leave the next reading storage its teardown
        # returned.
        add_executable(vm_embed_successive_instances_test
            tests/vm/embed_successive_instances_test.c)
        target_link_libraries(vm_embed_successive_instances_test PRIVATE eshkol::vm_embed)
        add_test(NAME vm_embed_successive_instances
            COMMAND vm_embed_successive_instances_test)
        set_tests_properties(vm_embed_successive_instances PROPERTIES
            TIMEOUT 600 LABELS "vm;embed;regression"
            PASS_REGULAR_EXPRESSION "PASS: 6 successive embedded instances")
        # The same instances with every compiler section end sweeping the pool.
        add_test(NAME vm_embed_successive_instances_sweep_always
            COMMAND vm_embed_successive_instances_test)
        set_tests_properties(vm_embed_successive_instances_sweep_always PROPERTIES
            ENVIRONMENT "ESHKOL_VM_NAME_POOL_SWEEP_ALWAYS=1"
            TIMEOUT 900 LABELS "vm;embed;regression"
            PASS_REGULAR_EXPRESSION "PASS: 6 successive embedded instances")
        # A continuation captured by one evaluation is re-entered from a later
        # one, across the definitions made in between.
        add_executable(vm_embed_continuation_reentry_test
            tests/vm/embed_continuation_reentry_test.c)
        target_link_libraries(vm_embed_continuation_reentry_test PRIVATE eshkol::vm_embed)
        add_test(NAME vm_embed_continuation_reentry
            COMMAND vm_embed_continuation_reentry_test)
        set_tests_properties(vm_embed_continuation_reentry PROPERTIES
            TIMEOUT 600 LABELS "vm;embed;regression"
            PASS_REGULAR_EXPRESSION "PASS: continuations re-entered across evaluations")
    endif()
endif()

# For each executable inside the executable files create the executable with LLVM backend.
set(EXES)
foreach (exe ${EXE_SRC})
  get_filename_component(exename ${exe} NAME_WE)

  # Skip eshkol-repl - it's handled separately below
  if(exename STREQUAL "eshkol-repl" OR exename STREQUAL "eshkol")
    continue()
  endif()

  list(APPEND EXES ${exename})

  # Compile main executable source as object file
  add_executable(${exename} ${exe})
  target_compile_options(${exename} PRIVATE ${LLVM_CXXFLAGS_LIST} ${ESHKOL_EXE_COMPILE_FLAGS})
  target_compile_definitions(${exename} PRIVATE ESHKOL_LLVM_BACKEND_ENABLED)
  target_include_directories(${exename} PRIVATE inc/)
  
  # Add LLVM include directories for enhanced cross-platform support
  eshkol_target_llvm_includes(${exename})
  
  # Add library directories for executables
  if(LLVM_LIBRARY_DIRS)
      target_link_directories(${exename} PRIVATE ${LLVM_LIBRARY_DIRS})
  endif()
  
  target_link_libraries(${exename} PUBLIC eshkol-static ${ESHKOL_EXTRA_LINK_LIBS} ${LLVM_LIBS_LIST} ${LLVM_SYSTEM_LIBS_LIST})
  if(exename STREQUAL "eshkol-run")
      add_dependencies(${exename} eshkol-runtime)
  endif()
endforeach ()

