# ===== LLVM Configuration =====
# Two modes:
# 1. STABLEHLO_ROOT set: Use StableHLO's bundled LLVM (XLA build)
# 2. STABLEHLO_ROOT not set: Use system llvm-config (Lite/native build)

if(STABLEHLO_ROOT AND EXISTS "${STABLEHLO_ROOT}/llvm-build")
    # ===== XLA BUILD: Use StableHLO's bundled LLVM =====
    message(STATUS "=== XLA BUILD MODE: Using StableHLO's bundled LLVM ===")
    set(USING_STABLEHLO_LLVM TRUE)

    set(STABLEHLO_LLVM_BUILD "${STABLEHLO_ROOT}/llvm-build")
    set(STABLEHLO_LLVM_LIB "${STABLEHLO_LLVM_BUILD}/lib")
    set(ESHKOL_LLVM_ROOT "${STABLEHLO_LLVM_BUILD}")

    # StableHLO build may not include llvm-config, so use direct paths
    # Include directories for bundled LLVM/MLIR
    set(LLVM_INCLUDE_DIRS
        "${STABLEHLO_LLVM_BUILD}/include"
        "${STABLEHLO_ROOT}/llvm-project/llvm/include"
        "${STABLEHLO_ROOT}/llvm-project/mlir/include"
        "${STABLEHLO_LLVM_BUILD}/tools/mlir/include"
    )

    # LLVM compile flags for bundled LLVM (manual since no llvm-config)
    # Don't include -std= since CMAKE_CXX_STANDARD handles it
    # IMPORTANT: StableHLO's LLVM is built with RTTI disabled, so we must also disable RTTI
    # Use separate_arguments to convert to list
    set(LLVM_CXXFLAGS_RAW "-D__STDC_CONSTANT_MACROS -D__STDC_FORMAT_MACROS -D__STDC_LIMIT_MACROS -fno-rtti")
    separate_arguments(LLVM_CXXFLAGS UNIX_COMMAND "${LLVM_CXXFLAGS_RAW}")

    # LLVM link flags
    set(LLVM_LDFLAGS "-L${STABLEHLO_LLVM_LIB}")

    # Find LLVM libraries in the build directory - link ALL static libraries directly
    # Use full paths to static libraries for proper symbol resolution on both ARM and x86
    file(GLOB LLVM_STATIC_LIBS "${STABLEHLO_LLVM_LIB}/libLLVM*.a")
    list(LENGTH LLVM_STATIC_LIBS LLVM_LIB_COUNT)
    message(STATUS "Found ${LLVM_LIB_COUNT} LLVM libraries")

    # Handle circular dependencies in LLVM static libraries
    # On macOS: force-load LLVMSupport to ensure typeinfo symbols are exported
    # On Linux: use linker groups
    if(APPLE)
        # Find LLVMSupport specifically for force loading
        find_library(LLVM_SUPPORT_LIB LLVMSupport HINTS ${STABLEHLO_LLVM_LIB} NO_DEFAULT_PATH)
        if(LLVM_SUPPORT_LIB)
            set(LLVM_LIBS "-Wl,-force_load,${LLVM_SUPPORT_LIB}" ${LLVM_STATIC_LIBS})
        else()
            set(LLVM_LIBS ${LLVM_STATIC_LIBS})
        endif()
    else()
        # On Linux, wrap with linker group to handle circular deps
        set(LLVM_LIBS "-Wl,--start-group" ${LLVM_STATIC_LIBS} "-Wl,--end-group")
    endif()

    # System libraries
    # Note: StableHLO's LLVM is built with zstd support
    # Find zstd - search standard paths (no hardcoded Homebrew paths)
    find_library(ZSTD_LIB zstd)
    if(ZSTD_LIB)
        message(STATUS "Found zstd: ${ZSTD_LIB}")
        set(ZSTD_LINK "${ZSTD_LIB}")
    else()
        message(STATUS "zstd not found, trying -lzstd")
        set(ZSTD_LINK "-lzstd")
    endif()

    if(APPLE)
        set(LLVM_SYSTEM_LIBS "-lm -lz -lcurses -lxml2")
    else()
        set(LLVM_SYSTEM_LIBS "-lrt -ldl -lpthread -lm -lz")
    endif()
    # Append zstd separately (full path works better)
    set(LLVM_SYSTEM_LIBS "${LLVM_SYSTEM_LIBS} ${ZSTD_LINK}")

    set(LLVM_CONFIG_EXECUTABLE "STABLEHLO_BUNDLED")

    message(STATUS "StableHLO LLVM Build: ${STABLEHLO_LLVM_BUILD}")
    message(STATUS "StableHLO LLVM Include: ${STABLEHLO_LLVM_BUILD}/include")
else()
    # ===== LITE BUILD: Use system LLVM selected by ESHKOL_REQUIRED_LLVM_MAJOR =====
    message(STATUS "=== LITE BUILD MODE: Using system LLVM ===")
    set(USING_STABLEHLO_LLVM FALSE)

    eshkol_find_lite_llvm()

    if(WIN32 AND NOT MINGW)
        set(ESHKOL_LLVM_USE_CMAKE_PACKAGE TRUE)
        find_package(LibXml2 QUIET)
        set(ESHKOL_WINDOWS_LLVM_HAS_LIBXML2 FALSE)
        if(TARGET LibXml2::LibXml2)
            set(ESHKOL_WINDOWS_LLVM_HAS_LIBXML2 TRUE)
        else()
            # The official Windows LLVM SDK can reference LibXml2::LibXml2 from
            # LLVMWindowsManifest even when libxml2 is not installed locally.
            # Provide a placeholder target so the package loads, then omit that
            # optional LLVM library from our link set below.
            add_library(LibXml2::LibXml2 INTERFACE IMPORTED)
        endif()
        find_package(LLVM CONFIG REQUIRED)

        set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>" CACHE STRING
            "Match the official LLVM Windows SDK runtime linkage" FORCE)

        eshkol_validate_llvm_major("${LLVM_PACKAGE_VERSION}" "${LLVM_DIR}")

        if(TARGET LLVMDebugInfoPDB)
            get_target_property(_eshkol_pdb_link_libs LLVMDebugInfoPDB INTERFACE_LINK_LIBRARIES)
            if(_eshkol_pdb_link_libs)
                set(_eshkol_pdb_link_libs_patched "")
                foreach(_llvm_dep IN LISTS _eshkol_pdb_link_libs)
                    if(_llvm_dep MATCHES "[/\\\\]DIA SDK[/\\\\]lib[/\\\\](amd64|arm64)[/\\\\]diaguids\\.lib$" AND
                       NOT EXISTS "${_llvm_dep}")
                        set(_eshkol_dia_arch "${CMAKE_MATCH_1}")
                        set(_eshkol_dia_sdk_libs "")

                        # LLVM's official Windows SDK has historically embedded
                        # the absolute DIA SDK path from the machine that produced
                        # LLVMExports.cmake.  Imported targets must remain relocatable:
                        # resolve the same architecture's GUID definitions from the
                        # active Visual Studio instance instead of retaining a stale
                        # VS edition/year path.
                        foreach(_eshkol_vs_root IN ITEMS
                                "${CMAKE_GENERATOR_INSTANCE}"
                                "$ENV{VSINSTALLDIR}")
                            if(NOT "${_eshkol_vs_root}" STREQUAL "")
                                file(TO_CMAKE_PATH "${_eshkol_vs_root}" _eshkol_vs_root_normalized)
                                list(APPEND _eshkol_dia_sdk_libs
                                    "${_eshkol_vs_root_normalized}/DIA SDK/lib/${_eshkol_dia_arch}/diaguids.lib")
                            endif()
                        endforeach()
                        file(GLOB _eshkol_dia_sdk_globbed LIST_DIRECTORIES FALSE
                            "C:/Program Files/Microsoft Visual Studio/*/*/DIA SDK/lib/${_eshkol_dia_arch}/diaguids.lib"
                            "C:/Program Files (x86)/Microsoft Visual Studio/*/*/DIA SDK/lib/${_eshkol_dia_arch}/diaguids.lib"
                        )
                        list(APPEND _eshkol_dia_sdk_libs ${_eshkol_dia_sdk_globbed})

                        set(_eshkol_diaguids_replacement "")
                        foreach(_eshkol_dia_candidate IN LISTS _eshkol_dia_sdk_libs)
                            if(EXISTS "${_eshkol_dia_candidate}")
                                set(_eshkol_diaguids_replacement "${_eshkol_dia_candidate}")
                                break()
                            endif()
                        endforeach()

                        if(NOT _eshkol_diaguids_replacement)
                            message(FATAL_ERROR
                                "LLVM ${LLVM_PACKAGE_VERSION} references missing DIA library '${_llvm_dep}', "
                                "and no ${_eshkol_dia_arch} diaguids.lib was found in the active Visual Studio "
                                "instance '${CMAKE_GENERATOR_INSTANCE}'. Install the Visual Studio DIA SDK component.")
                        endif()

                        message(STATUS
                            "LLVM DIA SDK: replacing non-relocatable '${_llvm_dep}' with "
                            "'${_eshkol_diaguids_replacement}'")
                        list(APPEND _eshkol_pdb_link_libs_patched "${_eshkol_diaguids_replacement}")
                    else()
                        list(APPEND _eshkol_pdb_link_libs_patched "${_llvm_dep}")
                    endif()
                endforeach()
                set_target_properties(LLVMDebugInfoPDB PROPERTIES
                    INTERFACE_LINK_LIBRARIES "${_eshkol_pdb_link_libs_patched}")
            endif()
        endif()

        set(ESHKOL_LLVM_VERSION "${LLVM_PACKAGE_VERSION}")
        set(ESHKOL_LLVM_ROOT "${LLVM_INSTALL_PREFIX}")
        set(LLVM_CXXFLAGS "${LLVM_DEFINITIONS}")
        set(LLVM_LDFLAGS "")
        set(LLVM_INCLUDE_DIRS ${LLVM_INCLUDE_DIRS})
        set(LLVM_LIBRARY_DIRS ${LLVM_LIBRARY_DIRS})
        # The installed Windows package exposes imported targets for every
        # library via LLVM_AVAILABLE_LIBS, but the "all" pseudo-component does
        # not expand reliably outside LLVM's own build tree.
        set(LLVM_LIBS_LIST ${LLVM_AVAILABLE_LIBS})
        # The C++ compiler and ORC JIT use the SDK's static LLVM components.
        # LLVM-C imports the same target initializers from a DLL with its own
        # TargetRegistry; initializing that copy leaves the static JIT empty.
        # Keep initialization and code generation in one LLVM instance, and
        # make the public headers declare static rather than dllimport APIs.
        list(REMOVE_ITEM LLVM_LIBS_LIST LLVM-C)
        add_compile_definitions(LLVM_BUILD_STATIC)
        if(NOT ESHKOL_WINDOWS_LLVM_HAS_LIBXML2)
            list(REMOVE_ITEM LLVM_LIBS_LIST LLVMWindowsManifest)
        endif()
        set(LLVM_SYSTEM_LIBS_LIST ${LLVM_SYSTEM_LIBS})

        # The official Windows SDK ships release libraries only. Map the other
        # multi-config variants to Release so native VS generators stay usable.
        set(CMAKE_MAP_IMPORTED_CONFIG_DEBUG Release)
        set(CMAKE_MAP_IMPORTED_CONFIG_MINSIZEREL Release)
        set(CMAKE_MAP_IMPORTED_CONFIG_RELWITHDEBINFO Release)
    else()
        # Get LLVM configuration
        execute_process(COMMAND ${LLVM_CONFIG_EXECUTABLE} --cxxflags OUTPUT_VARIABLE LLVM_CXXFLAGS OUTPUT_STRIP_TRAILING_WHITESPACE)
        execute_process(COMMAND ${LLVM_CONFIG_EXECUTABLE} --ldflags OUTPUT_VARIABLE LLVM_LDFLAGS OUTPUT_STRIP_TRAILING_WHITESPACE)
        execute_process(COMMAND ${LLVM_CONFIG_EXECUTABLE} --libs all OUTPUT_VARIABLE LLVM_LIBS OUTPUT_STRIP_TRAILING_WHITESPACE)
        execute_process(COMMAND ${LLVM_CONFIG_EXECUTABLE} --system-libs OUTPUT_VARIABLE LLVM_SYSTEM_LIBS OUTPUT_STRIP_TRAILING_WHITESPACE)
        execute_process(COMMAND ${LLVM_CONFIG_EXECUTABLE} --includedir OUTPUT_VARIABLE LLVM_INCLUDE_DIR OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)

        # Enhanced LLVM include directory detection (backwards-compatible)
        # Extract include directories from CXXFLAGS for better cross-platform support
        string(REGEX MATCHALL "-I[^ ]+" LLVM_INCLUDE_FLAGS "${LLVM_CXXFLAGS}")
        set(LLVM_INCLUDE_DIRS "")

        foreach(include_flag ${LLVM_INCLUDE_FLAGS})
            string(REGEX REPLACE "^-I" "" include_dir "${include_flag}")
            list(APPEND LLVM_INCLUDE_DIRS "${include_dir}")
        endforeach()

        # Prefer llvm-config's canonical include directory when available.
        if(LLVM_INCLUDE_DIR AND EXISTS "${LLVM_INCLUDE_DIR}")
            list(APPEND LLVM_INCLUDE_DIRS "${LLVM_INCLUDE_DIR}")
        endif()

        get_filename_component(LLVM_CONFIG_DIR "${LLVM_CONFIG_EXECUTABLE}" DIRECTORY)
        get_filename_component(ESHKOL_LLVM_ROOT "${LLVM_CONFIG_DIR}" DIRECTORY)

        # Additional fallback for common LLVM installation patterns
        if(NOT LLVM_INCLUDE_DIRS)
            set(POTENTIAL_INCLUDE_DIRS
                "${ESHKOL_LLVM_ROOT}/include"
                "${ESHKOL_LLVM_ROOT}/include/llvm"
                "/usr/include/llvm"
                "/usr/local/include/llvm"
            )
            foreach(potential_dir ${POTENTIAL_INCLUDE_DIRS})
                if(EXISTS "${potential_dir}/llvm/IR/LLVMContext.h")
                    list(APPEND LLVM_INCLUDE_DIRS "${potential_dir}")
                    break()
                endif()
            endforeach()
        endif()
    endif()
endif()

# Convert llvm-config output to CMake lists.
if(ESHKOL_LLVM_USE_CMAKE_PACKAGE)
    separate_arguments(LLVM_CXXFLAGS_LIST WINDOWS_COMMAND "${LLVM_CXXFLAGS}")
    set(LLVM_LDFLAGS_LIST "")
elseif(WIN32)
    separate_arguments(LLVM_CXXFLAGS_LIST WINDOWS_COMMAND "${LLVM_CXXFLAGS}")
    separate_arguments(LLVM_LDFLAGS_LIST WINDOWS_COMMAND "${LLVM_LDFLAGS}")
    separate_arguments(LLVM_LIBS_LIST WINDOWS_COMMAND "${LLVM_LIBS}")
    separate_arguments(LLVM_SYSTEM_LIBS_LIST WINDOWS_COMMAND "${LLVM_SYSTEM_LIBS}")

    set(_normalized_llvm_libs "")
    foreach(llvm_item IN LISTS LLVM_LIBS_LIST)
        file(TO_CMAKE_PATH "${llvm_item}" llvm_item_normalized)
        list(APPEND _normalized_llvm_libs "${llvm_item_normalized}")
    endforeach()
    set(LLVM_LIBS_LIST "${_normalized_llvm_libs}")

    set(_normalized_llvm_system_libs "")
    foreach(llvm_item IN LISTS LLVM_SYSTEM_LIBS_LIST)
        file(TO_CMAKE_PATH "${llvm_item}" llvm_item_normalized)
        list(APPEND _normalized_llvm_system_libs "${llvm_item_normalized}")
    endforeach()
    set(LLVM_SYSTEM_LIBS_LIST "${_normalized_llvm_system_libs}")
else()
    separate_arguments(LLVM_CXXFLAGS_LIST UNIX_COMMAND "${LLVM_CXXFLAGS}")
    separate_arguments(LLVM_LDFLAGS_LIST UNIX_COMMAND "${LLVM_LDFLAGS}")
    separate_arguments(LLVM_LIBS_LIST UNIX_COMMAND "${LLVM_LIBS}")
    separate_arguments(LLVM_SYSTEM_LIBS_LIST UNIX_COMMAND "${LLVM_SYSTEM_LIBS}")
endif()

function(eshkol_resolve_host_link_arg item out_var)
    set(_eshkol_host_link_arg "")

    if(NOT "${item}" STREQUAL "")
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
                    if("${_eshkol_host_link_arg}" STREQUAL "")
                        get_target_property(_candidate "${item}" ${_prop})
                        if(_candidate AND NOT _candidate MATCHES "-NOTFOUND$")
                            set(_eshkol_host_link_arg "${_candidate}")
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
                    if("${_eshkol_host_link_arg}" STREQUAL "")
                        get_target_property(_candidate "${item}" ${_prop})
                        if(_candidate AND NOT _candidate MATCHES "-NOTFOUND$")
                            set(_eshkol_host_link_arg "${_candidate}")
                        endif()
                    endif()
                endforeach()
            endif()
        else()
            set(_eshkol_host_link_arg "${item}")
            if(WIN32 AND
               NOT _eshkol_host_link_arg MATCHES "^[-/]" AND
               NOT _eshkol_host_link_arg MATCHES "[/\\\\]" AND
               NOT _eshkol_host_link_arg MATCHES "\\.(a|so|dylib|lib)$")
                set(_eshkol_found_lib "")
                foreach(_llvm_lib_dir IN LISTS LLVM_LIBRARY_DIRS)
                    foreach(_suffix IN ITEMS ".lib" ".a")
                        if("${_eshkol_found_lib}" STREQUAL "" AND
                           EXISTS "${_llvm_lib_dir}/${_eshkol_host_link_arg}${_suffix}")
                            set(_eshkol_found_lib "${_llvm_lib_dir}/${_eshkol_host_link_arg}${_suffix}")
                        endif()
                    endforeach()
                endforeach()
                if(NOT "${_eshkol_found_lib}" STREQUAL "")
                    set(_eshkol_host_link_arg "${_eshkol_found_lib}")
                endif()
            endif()
        endif()
    endif()

    if(NOT "${_eshkol_host_link_arg}" STREQUAL "")
        file(TO_CMAKE_PATH "${_eshkol_host_link_arg}" _eshkol_host_link_arg)
    endif()
    set(${out_var} "${_eshkol_host_link_arg}" PARENT_SCOPE)
endfunction()

# AOT-generated ELF executables must be runnable without inheriting the build
# shell's LD_LIBRARY_PATH. CMake/llvm-config can express shared dependencies
# either as `-L<dir> -l<name>` pairs or as absolute `.so[.N]` paths. The
# compiler driver records only the dependency SONAME in DT_NEEDED, so preserve
# every corresponding directory as a DT_RUNPATH entry. This is especially
# important for immutable Nix-store paths, but is equally correct for ordinary
# non-system dependency prefixes. Mach-O libraries carry install names and
# Windows resolves DLLs through PATH, so this is deliberately ELF-only.
function(eshkol_append_elf_runtime_search_paths list_var)
    if(APPLE OR WIN32 OR ESHKOL_USING_MSVC)
        set(${list_var} "${${list_var}}" PARENT_SCOPE)
        return()
    endif()

    set(_eshkol_link_args ${${list_var}})
    set(_eshkol_runtime_dirs "")
    foreach(_eshkol_link_arg IN LISTS _eshkol_link_args)
        set(_eshkol_runtime_dir "")
        if(_eshkol_link_arg MATCHES "^-L(.+)$")
            set(_eshkol_runtime_dir "${CMAKE_MATCH_1}")
        elseif(IS_ABSOLUTE "${_eshkol_link_arg}")
            if(_eshkol_link_arg MATCHES "\\.so(\\.[0-9]+)*$")
                get_filename_component(_eshkol_runtime_dir
                    "${_eshkol_link_arg}" DIRECTORY)
            endif()
        endif()

        if(NOT "${_eshkol_runtime_dir}" STREQUAL "")
            file(TO_CMAKE_PATH "${_eshkol_runtime_dir}" _eshkol_runtime_dir)
            list(APPEND _eshkol_runtime_dirs "${_eshkol_runtime_dir}")
        endif()
    endforeach()

    list(REMOVE_DUPLICATES _eshkol_runtime_dirs)
    foreach(_eshkol_runtime_dir IN LISTS _eshkol_runtime_dirs)
        set(_eshkol_rpath_arg "-Wl,-rpath,${_eshkol_runtime_dir}")
        list(FIND _eshkol_link_args "${_eshkol_rpath_arg}" _eshkol_rpath_index)
        if(_eshkol_rpath_index EQUAL -1)
            list(APPEND _eshkol_link_args "${_eshkol_rpath_arg}")
        endif()
    endforeach()

    set(${list_var} "${_eshkol_link_args}" PARENT_SCOPE)
endfunction()

# The compiler driver also injects its C++ ABI/runtime libraries implicitly;
# those paths never appear in llvm-config or target_link_libraries. Raw Nix
# clang installations rely on their development shell's LD_LIBRARY_PATH for
# libstdc++, which makes an otherwise valid generated binary non-relocatable.
# Ask the exact host driver used for AOT links where its shared runtimes live
# and preserve those directories beside the explicit dependency RUNPATHs.
function(eshkol_append_host_cxx_runtime_search_paths list_var)
    if(APPLE OR WIN32 OR ESHKOL_USING_MSVC)
        set(${list_var} "${${list_var}}" PARENT_SCOPE)
        return()
    endif()

    set(_eshkol_link_args ${${list_var}})
    foreach(_eshkol_runtime_name IN ITEMS
            libstdc++.so.6
            libc++.so.1
            libgcc_s.so.1)
        execute_process(
            COMMAND "${ESHKOL_HOST_CXX_COMPILER}"
                    "-print-file-name=${_eshkol_runtime_name}"
            RESULT_VARIABLE _eshkol_runtime_probe_rc
            OUTPUT_VARIABLE _eshkol_runtime_file
            OUTPUT_STRIP_TRAILING_WHITESPACE
            ERROR_QUIET)
        if(_eshkol_runtime_probe_rc EQUAL 0 AND
           IS_ABSOLUTE "${_eshkol_runtime_file}" AND
           EXISTS "${_eshkol_runtime_file}")
            get_filename_component(_eshkol_runtime_dir
                "${_eshkol_runtime_file}" DIRECTORY)
            file(TO_CMAKE_PATH "${_eshkol_runtime_dir}" _eshkol_runtime_dir)
            set(_eshkol_rpath_arg "-Wl,-rpath,${_eshkol_runtime_dir}")
            list(FIND _eshkol_link_args
                "${_eshkol_rpath_arg}" _eshkol_rpath_index)
            if(_eshkol_rpath_index EQUAL -1)
                list(APPEND _eshkol_link_args "${_eshkol_rpath_arg}")
            endif()
        endif()
    endforeach()

    set(${list_var} "${_eshkol_link_args}" PARENT_SCOPE)
endfunction()

set(ESHKOL_HOST_LLVM_LINK_ARGS "")
foreach(_llvm_lib_dir IN LISTS LLVM_LIBRARY_DIRS)
    list(APPEND ESHKOL_HOST_LLVM_LINK_ARGS "-L${_llvm_lib_dir}")
    # Also bake an RPATH so AOT-compiled programs (which link libLLVM through
    # these args, incl. the -r persistent run-cache binary) can find libLLVM.so
    # at runtime. On ELF (Linux/*nix — including Nix-store library paths) a -L
    # alone leaves NO runtime search path, so the cached run binary dies with
    # "libLLVM.so.NN: cannot open shared object file". macOS resolves via the
    # dylib's absolute install_name and Windows via PATH, so this is ELF-only.
    if(NOT APPLE AND NOT WIN32 AND NOT ESHKOL_USING_MSVC)
        list(APPEND ESHKOL_HOST_LLVM_LINK_ARGS "-Wl,-rpath,${_llvm_lib_dir}")
    endif()
endforeach()
# In CMake-package mode, LLVM_LIBS_LIST holds CMake target / component names
# (e.g. "LLVMSupport", "LLVMX86CodeGen") rather than file paths or -l flags.
# These are baked into ESHKOL_HOST_LLVM_LINK_ARGS, which the `-r` persistent
# run-cache passes verbatim to the compiler driver when linking the cached AOT
# binary. The MinGW/GNU driver then treats each bare name as a filename and
# fails: "clang++: error: no such file or directory: 'LLVMSupport'". Resolve
# each component name to its concrete archive path so the run-cache link works.
# (MSVC/ClangCL keeps the legacy behaviour; its run-cache path is unaffected.)
function(eshkol_resolve_llvm_lib_arg out_var lib_arg)
    set(${out_var} "${lib_arg}" PARENT_SCOPE)
    if(NOT ESHKOL_LLVM_USE_CMAKE_PACKAGE OR ESHKOL_USING_MSVC)
        return()
    endif()
    # Already a path or a flag? leave it.
    if(lib_arg MATCHES "[/\\]" OR lib_arg MATCHES "^-")
        return()
    endif()
    foreach(_dir IN LISTS LLVM_LIBRARY_DIRS)
        foreach(_cand "${_dir}/lib${lib_arg}.a" "${_dir}/${lib_arg}.lib" "${_dir}/lib${lib_arg}.dll.a")
            if(EXISTS "${_cand}")
                set(${out_var} "${_cand}" PARENT_SCOPE)
                return()
            endif()
        endforeach()
    endforeach()
endfunction()

foreach(_llvm_link_arg IN LISTS LLVM_LDFLAGS_LIST LLVM_LIBS_LIST LLVM_SYSTEM_LIBS_LIST)
    if(NOT "${_llvm_link_arg}" STREQUAL "")
        eshkol_resolve_host_link_arg("${_llvm_link_arg}" _eshkol_host_llvm_link_arg)
        if(NOT "${_eshkol_host_llvm_link_arg}" STREQUAL "")
            eshkol_resolve_llvm_lib_arg(_eshkol_host_llvm_link_arg_resolved "${_eshkol_host_llvm_link_arg}")
            list(APPEND ESHKOL_HOST_LLVM_LINK_ARGS "${_eshkol_host_llvm_link_arg_resolved}")
        endif()
    endif()
endforeach()
eshkol_append_elf_runtime_search_paths(ESHKOL_HOST_LLVM_LINK_ARGS)
eshkol_append_host_cxx_runtime_search_paths(ESHKOL_HOST_LLVM_LINK_ARGS)
if(APPLE AND ESHKOL_RELOCATABLE_MACOS_TLS)
    # `-r` cached programs link the shared LLVM dylib. Record a package marker
    # so the installed compiler derives its search/RPATH directory after the
    # package has moved, instead of embedding the builder's Homebrew prefix.
    set(_eshkol_relocatable_llvm_args "")
    foreach(_llvm_arg IN LISTS ESHKOL_HOST_LLVM_LINK_ARGS)
        set(_is_builder_llvm_search_path FALSE)
        if(_llvm_arg MATCHES "^-L(.+)$")
            set(_llvm_arg_libdir "${CMAKE_MATCH_1}")
            list(FIND LLVM_LIBRARY_DIRS "${_llvm_arg_libdir}" _llvm_arg_libdir_index)
            if(NOT _llvm_arg_libdir_index EQUAL -1 OR
               _llvm_arg_libdir MATCHES "/llvm(@[^/]+)?/lib$" OR
               _llvm_arg_libdir MATCHES "/Cellar/llvm@[^/]+/[^/]+/lib$")
                set(_is_builder_llvm_search_path TRUE)
            endif()
        endif()
        if(NOT _is_builder_llvm_search_path)
            list(APPEND _eshkol_relocatable_llvm_args "${_llvm_arg}")
        endif()
    endforeach()
    set(ESHKOL_HOST_LLVM_LINK_ARGS "${_eshkol_relocatable_llvm_args}")
    list(PREPEND ESHKOL_HOST_LLVM_LINK_ARGS "__ESHKOL_MACOS_LLVM_LINK__")
endif()

# Keep LLVM's defines and unwind flags, but let the project control language mode
# and exception support.
if(ESHKOL_USING_MSVC)
    list(FILTER LLVM_CXXFLAGS_LIST EXCLUDE REGEX "^-I")
    list(FILTER LLVM_CXXFLAGS_LIST EXCLUDE REGEX "^[-/]std[:=]")
    list(FILTER LLVM_CXXFLAGS_LIST EXCLUDE REGEX "^/EH")
    list(FILTER LLVM_CXXFLAGS_LIST EXCLUDE REGEX "^-fno-exceptions$")
else()
    list(FILTER LLVM_CXXFLAGS_LIST EXCLUDE REGEX "^-I")
    list(FILTER LLVM_CXXFLAGS_LIST EXCLUDE REGEX "^-std=")
    list(FILTER LLVM_CXXFLAGS_LIST EXCLUDE REGEX "^-fno-exceptions$")
endif()

set(ESHKOL_LLVM_TARGET_INCLUDE_DIRS "${LLVM_INCLUDE_DIRS}")
if(LLVM_INCLUDE_DIRS AND NOT WIN32)
    # Put only LLVM's public namespaces ahead of compiler-default includes.
    # Adding the whole LLVM include root with -isystem also shadows the host
    # standard library's top-level cxxabi.h, which is incompatible when LLVM
    # was built with libc++ but Eshkol is compiled with GCC/libstdc++.  A tiny
    # symlink overlay gives <llvm/...> and <llvm-c/...> priority over a stale
    # /usr/include/llvm without changing any C/C++ ABI header lookup.
    # ONE OVERLAY PER CONTRIBUTING DIRECTORY, not one overlay in total.
    #
    # An LLVM build tree splits the `llvm` namespace across two roots: the
    # generated headers (llvm/Config/llvm-config.h, the .inc and .gen files)
    # live under the build directory, and the checked-in sources
    # (llvm/IR/LLVMContext.h and every other real header) live under
    # llvm-project/llvm/include.  A single overlay that symlinks the first
    # `llvm` directory it encounters therefore captures the generated root and
    # makes every source header unreachable, and because the overlay then
    # REPLACED the whole include list rather than extending it, the second root
    # was never searched at all.  That presents as `llvm/IR/LLVMContext.h: No
    # such file or directory` from a configure that reported no error.
    #
    # Giving each root its own overlay restores ordinary multi-directory
    # include search while preserving the property the overlay exists for: only
    # the llvm/ and llvm-c/ namespaces are exposed, so an -isystem on a full
    # LLVM install root cannot shadow the host standard library's top-level
    # cxxabi.h.
    string(SHA256 _eshkol_llvm_include_hash "${LLVM_INCLUDE_DIRS}")
    string(SUBSTRING "${_eshkol_llvm_include_hash}" 0 12 _eshkol_llvm_include_hash)
    set(_eshkol_llvm_overlay_root
        "${ESHKOL_GENERATED_INCLUDE_DIR}/llvm-selected-${_eshkol_llvm_include_hash}")
    set(_eshkol_llvm_overlay_dirs "")
    set(_eshkol_llvm_overlay_index 0)
    foreach(_llvm_include_dir IN LISTS LLVM_INCLUDE_DIRS)
        set(_eshkol_llvm_overlay
            "${_eshkol_llvm_overlay_root}/${_eshkol_llvm_overlay_index}")
        set(_eshkol_llvm_dir_shadowed FALSE)
        foreach(_llvm_namespace llvm llvm-c)
            if(EXISTS "${_llvm_include_dir}/${_llvm_namespace}")
                file(MAKE_DIRECTORY "${_eshkol_llvm_overlay}")
                if(NOT EXISTS "${_eshkol_llvm_overlay}/${_llvm_namespace}")
                    file(CREATE_LINK
                        "${_llvm_include_dir}/${_llvm_namespace}"
                        "${_eshkol_llvm_overlay}/${_llvm_namespace}"
                        SYMBOLIC RESULT _eshkol_llvm_link_result)
                    if(NOT "${_eshkol_llvm_link_result}" STREQUAL "0")
                        message(FATAL_ERROR
                            "Failed to create selected-LLVM header overlay for "
                            "${_llvm_namespace}: ${_eshkol_llvm_link_result}")
                    endif()
                endif()
                set(_eshkol_llvm_dir_shadowed TRUE)
            endif()
        endforeach()
        if(_eshkol_llvm_dir_shadowed)
            list(APPEND _eshkol_llvm_overlay_dirs "${_eshkol_llvm_overlay}")
        else()
            # Directories carrying no llvm/ namespace (the MLIR roots, the
            # vendored PJRT header) pose no shadowing risk, so they are passed
            # through unchanged instead of being dropped.
            list(APPEND _eshkol_llvm_overlay_dirs "${_llvm_include_dir}")
        endif()
        math(EXPR _eshkol_llvm_overlay_index "${_eshkol_llvm_overlay_index} + 1")
    endforeach()
    if(_eshkol_llvm_overlay_dirs)
        set(ESHKOL_LLVM_TARGET_INCLUDE_DIRS ${_eshkol_llvm_overlay_dirs})
    endif()
endif()

function(eshkol_target_llvm_includes target_name)
    if(NOT LLVM_INCLUDE_DIRS)
        return()
    endif()

    # Apple Clang searches user paths (including CPATH) before all -isystem
    # paths. A globally linked Homebrew LLVM can therefore override a selected
    # keg. Our overlays expose only llvm/ and llvm-c/, never libc++ headers.
    if(APPLE)
        target_include_directories(${target_name} BEFORE PRIVATE
            ${ESHKOL_LLVM_TARGET_INCLUDE_DIRS})
    else()
        target_include_directories(${target_name} SYSTEM BEFORE PRIVATE
            ${ESHKOL_LLVM_TARGET_INCLUDE_DIRS})
    endif()
endfunction()

# ===== Windows (MinGW/MSYS2) runtime symbol export for the in-process JIT =====
# Generates a .def listing the Eshkol runtime namespace from the runtime
# archives and links the given executable against it, so
# DynamicLibrarySearchGenerator::GetForCurrentProcess can resolve host symbols
# (the PE equivalent of --export-dynamic). See cmake/gen_runtime_def.cmake for
# the rationale (PE 65535-export cap rules out --export-all-symbols).
function(eshkol_windows_export_runtime target_name)
    if(NOT WIN32)
        return()
    endif()

    # Locate an nm for symbol discovery (prefer llvm-nm shipped with the SDK).
    if(NOT ESHKOL_RUNTIME_DEF_NM)
        find_program(ESHKOL_RUNTIME_DEF_NM
            NAMES llvm-nm llvm-nm.exe nm nm.exe
            HINTS "${ESHKOL_LLVM_ROOT}/bin")
    endif()
    if(NOT ESHKOL_RUNTIME_DEF_NM)
        message(WARNING
            "eshkol_windows_export_runtime: no nm found; ${target_name} runtime "
            "symbols will not be exported and `-r` JIT lookups will fail.")
        return()
    endif()

    set(_eshkol_runtime_export_targets
        eshkol-static
        eshkol-runtime
        eshkol-repl-lib)
    get_target_property(_eshkol_seed_host ${target_name} ESHKOL_COMPILER_SEED_HOST)
    if(_eshkol_seed_host)
        list(REMOVE_ITEM _eshkol_runtime_export_targets eshkol-runtime)
    endif()
    if(TARGET eshkol-agent-ffi)
        list(APPEND _eshkol_runtime_export_targets eshkol-agent-ffi)
    endif()
    set(_eshkol_runtime_export_archives "")
    foreach(_eshkol_runtime_export_target IN LISTS _eshkol_runtime_export_targets)
        list(APPEND _eshkol_runtime_export_archives
            "$<TARGET_FILE:${_eshkol_runtime_export_target}>")
    endforeach()
    if(ESHKOL_CLANG_BUILTINS_LIB)
        list(APPEND _eshkol_runtime_export_archives
            "${ESHKOL_CLANG_BUILTINS_LIB}")
    endif()

    set(_def_file "${CMAKE_BINARY_DIR}/${target_name}_runtime_exports.def")
    add_custom_command(
        OUTPUT "${_def_file}"
        COMMAND "${CMAKE_COMMAND}"
                "-DARCHIVES=${_eshkol_runtime_export_archives}"
                "-DNM=${ESHKOL_RUNTIME_DEF_NM}"
                "-DOUTPUT=${_def_file}"
                -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/gen_runtime_def.cmake"
        DEPENDS ${_eshkol_runtime_export_targets}
                ${ESHKOL_CLANG_BUILTINS_LIB}
                "${CMAKE_CURRENT_SOURCE_DIR}/cmake/gen_runtime_def.cmake"
        COMMENT "Generating Eshkol runtime export .def for ${target_name}"
        VERBATIM)

    add_custom_target(${target_name}_runtime_def DEPENDS "${_def_file}")
    add_dependencies(${target_name} ${target_name}_runtime_def)

    # Publish exactly the bounded Eshkol namespace on both supported Windows
    # driver families.  ClangCL/MSVC requires /DEF; the GNU driver accepts the
    # module-definition file as a direct linker input.
    if(ESHKOL_USING_MSVC)
        target_link_options(${target_name} PRIVATE "/DEF:${_def_file}")
    else()
        target_link_options(${target_name} PRIVATE "${_def_file}")
    endif()
endfunction()

# Publish the bounded agent capability ABI from executables that host the
# standalone VM.  vm_native.c resolves optional production capabilities from
# the current process so one bytecode runtime works with or without the agent
# archive.  Force-loading the archive is necessary but not sufficient: ELF
# needs --export-dynamic, Mach-O needs -export_dynamic, and PE needs an explicit
# export table for GetProcAddress(GetModuleHandle(NULL), ...).
function(eshkol_export_host_agent_api target_name)
    if(NOT TARGET ${target_name})
        message(FATAL_ERROR
            "eshkol_export_host_agent_api called for missing target '${target_name}'")
    endif()

    if(WIN32)
        file(STRINGS
            "${CMAKE_CURRENT_SOURCE_DIR}/inc/eshkol/agent_capabilities.h"
            _eshkol_agent_api_declarations
            REGEX "^ESHKOL_AGENT_API.*eshkol_[A-Za-z0-9_]+\\(")
        set(_eshkol_agent_exports "")
        foreach(_eshkol_agent_declaration IN LISTS _eshkol_agent_api_declarations)
            string(REGEX MATCH "eshkol_[A-Za-z0-9_]+"
                _eshkol_agent_symbol "${_eshkol_agent_declaration}")
            if(NOT "${_eshkol_agent_symbol}" STREQUAL "")
                list(APPEND _eshkol_agent_exports "${_eshkol_agent_symbol}")
            endif()
        endforeach()
        list(REMOVE_DUPLICATES _eshkol_agent_exports)
        list(SORT _eshkol_agent_exports)
        if(NOT _eshkol_agent_exports)
            message(FATAL_ERROR "No host agent API symbols found for ${target_name}")
        endif()

        set(_eshkol_agent_def
            "${CMAKE_CURRENT_BINARY_DIR}/${target_name}_agent_exports.def")
        file(WRITE "${_eshkol_agent_def}"
            "; Generated from inc/eshkol/agent_capabilities.h\nEXPORTS\n")
        foreach(_eshkol_agent_symbol IN LISTS _eshkol_agent_exports)
            file(APPEND "${_eshkol_agent_def}" "    ${_eshkol_agent_symbol}\n")
        endforeach()
        if(MSVC)
            target_link_options(${target_name} PRIVATE
                "/DEF:${_eshkol_agent_def}")
        else()
            target_link_options(${target_name} PRIVATE
                "${_eshkol_agent_def}")
        endif()
    elseif(APPLE)
        target_link_options(${target_name} PRIVATE "-Wl,-export_dynamic")
    else()
        target_link_options(${target_name} PRIVATE "-Wl,--export-dynamic")
    endif()
endfunction()

# Debug output for troubleshooting
if(ESHKOL_LLVM_USE_CMAKE_PACKAGE)
    message(STATUS "LLVM Package: ${LLVM_DIR}")
else()
    message(STATUS "LLVM Config: ${LLVM_CONFIG_EXECUTABLE}")
endif()
if(ESHKOL_LLVM_VERSION)
    message(STATUS "LLVM Version: ${ESHKOL_LLVM_VERSION}")
endif()
eshkol_qllm_check_host_llvm("${ESHKOL_LLVM_VERSION}")
message(STATUS "LLVM Include Dirs: ${LLVM_INCLUDE_DIRS}")
if(CMAKE_BUILD_TYPE STREQUAL "Debug")
    message(STATUS "LLVM CXXFLAGS: ${LLVM_CXXFLAGS}")
endif()

# ===== XLA Backend Configuration (Optional) =====
if(ESHKOL_XLA_ENABLED)
    message(STATUS "XLA backend: ENABLED")

    # Define XLA enabled for code
    add_compile_definitions(ESHKOL_XLA_ENABLED)

    # The vendored PJRT C ABI header, on the include path for EVERY XLA build.
    #
    # It used to be added only inside the STABLEHLO_ROOT branch below, as one
    # entry of STABLEHLO_INCLUDE_DIRS. But lib/backend/xla/ sources enter
    # eshkol-static through the LIB_SRC glob, and ESHKOL_XLA_RUNTIME_SRC
    # (lib/backend/xla/xla_runtime.cpp) is selected, on ESHKOL_XLA_ENABLED
    # alone, with no reference to STABLEHLO_ROOT. A PJRT client source there
    # that includes deps/pjrt/pjrt_c_api.h is compiled whenever XLA is ON, so
    # an include path added only under STABLEHLO_ROOT breaks
    # -DESHKOL_XLA_ENABLED=ON without STABLEHLO_ROOT (the system-LLVM
    # fallback documented immediately below as a supported mode) with
    # "fatal error: 'pjrt_c_api.h' file not found".
    #
    # The condition guarding the include path and the condition selecting the
    # sources have to be the same condition. This is that condition. The
    # entry in STABLEHLO_INCLUDE_DIRS is left in place: it is idempotent, and
    # deleting it would leave the bundled-LLVM branch's include list looking
    # deliberately incomplete to the next reader.
    include_directories("${CMAKE_SOURCE_DIR}/deps/pjrt")

    # ===== MLIR/StableHLO Detection =====
    # Two modes:
    # 1. STABLEHLO_ROOT set: Use bundled LLVM/MLIR/StableHLO (XLA build)
    # 2. STABLEHLO_ROOT not set: Try the configured system LLVM (lite build fallback)

    if(STABLEHLO_ROOT AND EXISTS "${STABLEHLO_ROOT}")
        message(STATUS "Using StableHLO installation at: ${STABLEHLO_ROOT}")

        # StableHLO build structure (two modes):
        # Mode 1: Bundled LLVM — ${STABLEHLO_ROOT}/llvm-build/ exists
        # Mode 2: System LLVM — StableHLO built against system LLVM (no llvm-build/)
        if(EXISTS "${STABLEHLO_ROOT}/llvm-build")
            set(STABLEHLO_LLVM_BUILD "${STABLEHLO_ROOT}/llvm-build")
            message(STATUS "StableHLO: using bundled LLVM at ${STABLEHLO_LLVM_BUILD}")
        else()
            # StableHLO built against system LLVM — reuse the resolved lite toolchain root.
            set(STABLEHLO_LLVM_BUILD "${ESHKOL_LLVM_ROOT}")
            message(STATUS "StableHLO: using system LLVM at ${STABLEHLO_LLVM_BUILD}")
        endif()
        set(STABLEHLO_BUILD "${STABLEHLO_ROOT}/build")

        # Set CMake paths for find_package
        set(MLIR_DIR "${STABLEHLO_LLVM_BUILD}/lib/cmake/mlir" CACHE PATH "MLIR CMake dir" FORCE)
        set(LLVM_DIR "${STABLEHLO_LLVM_BUILD}/lib/cmake/llvm" CACHE PATH "LLVM CMake dir" FORCE)

        # Include directories for StableHLO and MLIR
        # Note: STABLEHLO_ROOT is the base so "stablehlo/dialect/..." resolves correctly
        set(STABLEHLO_INCLUDE_DIRS
            "${STABLEHLO_ROOT}"
            # The vendored PJRT C ABI header. It belongs on the global XLA-mode
            # include path rather than only in LLVM_INCLUDE_DIRS, because the
            # lib/backend/xla/ sources that use it build into eshkol-static,
            # which does not consume the per-target LLVM include list.
            "${CMAKE_SOURCE_DIR}/deps/pjrt"
            "${STABLEHLO_ROOT}/llvm-project/llvm/include"
            "${STABLEHLO_ROOT}/llvm-project/mlir/include"
            "${STABLEHLO_LLVM_BUILD}/include"
            "${STABLEHLO_LLVM_BUILD}/tools/mlir/include"
            "${STABLEHLO_BUILD}"
        )

        # Add include directories
        foreach(inc_dir ${STABLEHLO_INCLUDE_DIRS})
            if(EXISTS "${inc_dir}")
                include_directories("${inc_dir}")
                message(STATUS "  Include: ${inc_dir}")
            endif()
        endforeach()

        # Find MLIR/LLVM libraries from StableHLO build
        set(MLIR_LIB_DIR "${STABLEHLO_LLVM_BUILD}/lib")
        set(STABLEHLO_LIB_DIR "${STABLEHLO_BUILD}/lib")

        # Link ALL MLIR libraries - the dependency chain is too complex to manage manually
        file(GLOB MLIR_STATIC_LIBS "${MLIR_LIB_DIR}/libMLIR*.a")
        set(MLIR_LIBRARIES ${MLIR_STATIC_LIBS})
        message(STATUS "Found ${CMAKE_MATCH_COUNT} MLIR libraries")

        # StableHLO libraries (dialect + lowering passes)
        set(STABLEHLO_LIBS
            StablehloOps
            StablehloBase
            StablehloBroadcastUtils
            StablehloBroadcastLowering
            StablehloAssemblyFormat
            StablehloTypeInference
            StablehloLinalgTransforms
            StablehloPasses
            StablehloTypeConversion
            ChloOps
        )

        set(STABLEHLO_LIBRARIES "")
        foreach(lib ${STABLEHLO_LIBS})
            find_library(${lib}_LIB ${lib} HINTS ${STABLEHLO_LIB_DIR} NO_DEFAULT_PATH)
            if(${lib}_LIB)
                list(APPEND STABLEHLO_LIBRARIES ${${lib}_LIB})
            endif()
        endforeach()

        # Enable full XLA if we have both MLIR and StableHLO
        if(MLIR_LIBRARIES AND STABLEHLO_LIBRARIES)
            set(MLIR_AVAILABLE ON)
            set(STABLEHLO_AVAILABLE ON)
            add_compile_definitions(ESHKOL_MLIR_AVAILABLE)
            add_compile_definitions(ESHKOL_STABLEHLO_AVAILABLE)
            add_compile_definitions(ESHKOL_XLA_FULL_MLIR)
            message(STATUS "MLIR: AVAILABLE (bundled)")
            message(STATUS "StableHLO: AVAILABLE (bundled)")
            message(STATUS "XLA: FULL MLIR SUPPORT ENABLED")
        elseif(MLIR_LIBRARIES)
            set(MLIR_AVAILABLE ON)
            set(STABLEHLO_AVAILABLE OFF)
            add_compile_definitions(ESHKOL_MLIR_AVAILABLE)
            message(STATUS "MLIR: AVAILABLE (bundled)")
            message(STATUS "StableHLO: libraries not found in ${STABLEHLO_LIB_DIR}")
        else()
            set(MLIR_AVAILABLE OFF)
            set(STABLEHLO_AVAILABLE OFF)
            message(WARNING "STABLEHLO_ROOT set but MLIR libraries not found in ${MLIR_LIB_DIR}")
        endif()

        # Link directories for StableHLO build
        link_directories("${MLIR_LIB_DIR}")
        link_directories("${STABLEHLO_LIB_DIR}")

    else()
        # Fallback: Try system LLVM (Lite build mode)
        set(LLVM_ROOT_DIR "${ESHKOL_LLVM_ROOT}")

        # Check for MLIR headers in system LLVM
        if(EXISTS "${LLVM_ROOT_DIR}/include/mlir/IR/MLIRContext.h")
            set(MLIR_AVAILABLE ON)
            set(MLIR_INCLUDE_DIR "${LLVM_ROOT_DIR}/include")
            add_compile_definitions(ESHKOL_MLIR_AVAILABLE)
            message(STATUS "MLIR: AVAILABLE at ${MLIR_INCLUDE_DIR}")

            # Find MLIR libraries in LLVM lib directory
            # Full set includes core + StableHLO→LLVM lowering pipeline passes
            set(MLIR_LIB_DIR "${LLVM_ROOT_DIR}/lib")
            set(MLIR_LIBS
                # Core MLIR infrastructure
                MLIRIR
                MLIRSupport
                MLIRParser
                MLIRTransforms
                # Dialects used by StableHLO pipeline
                MLIRFuncDialect
                MLIRArithDialect
                MLIRLinalgDialect
                MLIRSCFDialect
                MLIRMemRefDialect
                MLIRLLVMDialect
                MLIRControlFlowDialect
                # Lowering passes: StableHLO → Linalg → SCF → CF → LLVM
                MLIRLinalgTransforms
                MLIRSCFToControlFlow
                MLIRFuncToLLVM
                MLIRArithToLLVM
                MLIRMemRefToLLVM
                MLIRReconcileUnrealizedCasts
                # LLVM IR translation (MLIR LLVM dialect → actual LLVM IR)
                MLIRLLVMToLLVMIRTranslation
                MLIRTargetLLVMIRExport
                MLIRBuiltinToLLVMIRTranslation
            )
            set(MLIR_LIBRARIES "")
            foreach(lib ${MLIR_LIBS})
                find_library(${lib}_LIB ${lib} HINTS ${MLIR_LIB_DIR} NO_DEFAULT_PATH)
                if(${lib}_LIB)
                    list(APPEND MLIR_LIBRARIES ${${lib}_LIB})
                endif()
            endforeach()

            if(MLIR_LIBRARIES)
                message(STATUS "MLIR libraries: FOUND")
            else()
                message(STATUS "MLIR libraries: NOT FOUND (headers only)")
                set(MLIR_AVAILABLE OFF)
                remove_definitions(-DESHKOL_MLIR_AVAILABLE)
            endif()

            # Check for StableHLO (rare in system LLVM)
            if(EXISTS "${LLVM_ROOT_DIR}/include/stablehlo/dialect/StablehloOps.h")
                set(STABLEHLO_AVAILABLE ON)
                add_compile_definitions(ESHKOL_STABLEHLO_AVAILABLE)
                message(STATUS "StableHLO: AVAILABLE")
            else()
                set(STABLEHLO_AVAILABLE OFF)
                message(STATUS "StableHLO: NOT FOUND (use -DSTABLEHLO_ROOT=path for full XLA)")
            endif()
        else()
            set(MLIR_AVAILABLE OFF)
            set(STABLEHLO_AVAILABLE OFF)
            message(STATUS "MLIR: NOT FOUND in system LLVM (XLA will use stubs)")
        endif()
    endif()
else()
    message(STATUS "XLA backend: DISABLED (enable with -DESHKOL_XLA_ENABLED=ON)")
endif()

# ===== BLAS Acceleration (Platform-specific) =====
# Provides optimized matrix operations via platform BLAS libraries
option(ESHKOL_BLAS_ENABLED "Enable BLAS acceleration for matrix operations" ON)

if(ESHKOL_BLAS_ENABLED)
    set(BLAS_FOUND FALSE)
    set(BLAS_LIBRARIES "")
    set(ESHKOL_BLAS_USAGE_TARGET "")
    set(ESHKOL_HOST_BLAS_LINK_ARGS "")

    if(WIN32 AND ESHKOL_USING_MSVC)
        # A MinGW OpenBLAS archive is not ABI-compatible with ClangCL/MSVC:
        # it brings MinGW CRT and GNU OpenMP dependencies into a COFF link.
        # Use Eigen's native, vectorized kernels instead. This pinned,
        # header-only provider needs no extra runtime DLL or raw AOT link
        # argument and supports both Windows x64 and ARM64.
        include(FetchContent)
        set(EIGEN_BUILD_TESTING OFF CACHE BOOL "Build Eigen tests" FORCE)
        set(EIGEN_BUILD_BLAS OFF CACHE BOOL "Build Eigen BLAS library" FORCE)
        set(EIGEN_BUILD_LAPACK OFF CACHE BOOL "Build Eigen LAPACK library" FORCE)
        set(EIGEN_BUILD_DOC OFF CACHE BOOL "Build Eigen documentation" FORCE)
        set(EIGEN_BUILD_DEMOS OFF CACHE BOOL "Build Eigen demos" FORCE)
        set(EIGEN_BUILD_PKGCONFIG OFF CACHE BOOL "Build Eigen pkg-config metadata" FORCE)
        set(EIGEN_BUILD_CMAKE_PACKAGE OFF CACHE BOOL "Build Eigen CMake package metadata" FORCE)
        if(POLICY CMP0135)
            cmake_policy(SET CMP0135 NEW)
        endif()
        FetchContent_Declare(eshkol_eigen
            # Keep the same 5.0.1 commit without cloning GitLab's full history.
            # Its archive endpoint remains available when git-upload-pack is
            # load-shed. Verify the bytes before extracting any source.
            URL https://gitlab.com/libeigen/eigen/-/archive/bc3b39870ecb690a623a3f49149a358b95c5781d/eigen-bc3b39870ecb690a623a3f49149a358b95c5781d.tar.gz
            URL_HASH SHA256=5f6557d1aca6e959a4b955c55f2935261fd30de59c0c79e35bc6d5cbe1de22d1
        )
        FetchContent_MakeAvailable(eshkol_eigen)
        if(NOT TARGET Eigen3::Eigen)
            message(FATAL_ERROR "Pinned Eigen 5.0.1 did not define Eigen3::Eigen")
        endif()
        set(BLAS_FOUND TRUE)
        set(ESHKOL_BLAS_USAGE_TARGET Eigen3::Eigen)
        add_compile_definitions(ESHKOL_BLAS_EIGEN)
        message(STATUS "BLAS: pinned Eigen 5.0.1 native Windows kernels")
    elseif(APPLE)
        # Use Apple Accelerate framework (built into macOS)
        # Provides highly optimized BLAS for Apple Silicon (NEON, AMX)
        find_library(ACCELERATE_FRAMEWORK Accelerate)
        if(ACCELERATE_FRAMEWORK)
            set(BLAS_FOUND TRUE)
            set(BLAS_LIBRARIES ${ACCELERATE_FRAMEWORK})
            add_compile_definitions(ESHKOL_BLAS_ACCELERATE)
            message(STATUS "BLAS: Apple Accelerate framework")
        endif()
    else()
        # Try OpenBLAS on Linux/other platforms
        find_package(BLAS QUIET)
        if(BLAS_FOUND)
            # FindBLAS exposes the concrete driver arguments separately from
            # its convenient BLAS::BLAS target.  Preserve that raw closure for
            # eshkol-run's generated-program link: imported INTERFACE targets
            # do not necessarily have an IMPORTED_LOCATION, so reducing
            # BLAS::BLAS through eshkol_append_host_runtime_link_arg() can
            # silently emit no BLAS argument at all.
            if(BLAS_LINKER_FLAGS)
                separate_arguments(_eshkol_blas_linker_flags
                    NATIVE_COMMAND "${BLAS_LINKER_FLAGS}")
                list(APPEND ESHKOL_HOST_BLAS_LINK_ARGS
                    ${_eshkol_blas_linker_flags})
            endif()
            list(APPEND ESHKOL_HOST_BLAS_LINK_ARGS ${BLAS_LIBRARIES})
            if(TARGET BLAS::BLAS)
                set(BLAS_LIBRARIES BLAS::BLAS)
                set(ESHKOL_BLAS_USAGE_TARGET BLAS::BLAS)
            endif()
            add_compile_definitions(ESHKOL_BLAS_OPENBLAS)
            message(STATUS "BLAS: ${BLAS_LIBRARIES}")
        else()
            # Try pkg-config for OpenBLAS. Keep the imported target rather than
            # reducing pkg-config's result to a bare library name: the target
            # preserves include paths, concrete archives, and transitive flags.
            pkg_check_modules(OPENBLAS QUIET IMPORTED_TARGET GLOBAL openblas)
            if(OPENBLAS_FOUND)
                set(BLAS_FOUND TRUE)
                set(BLAS_LIBRARIES PkgConfig::OPENBLAS)
                set(ESHKOL_BLAS_USAGE_TARGET PkgConfig::OPENBLAS)
                # OPENBLAS_LDFLAGS is the concrete, transitive driver closure
                # represented by the imported pkg-config target above.  It is
                # what packaged/raw AOT links need after libeshkol-runtime.a.
                set(ESHKOL_HOST_BLAS_LINK_ARGS ${OPENBLAS_LDFLAGS})
                add_compile_definitions(ESHKOL_BLAS_OPENBLAS)
                message(STATUS "BLAS: OpenBLAS via pkg-config")
            endif()
        endif()
    endif()

    if(BLAS_FOUND)
        add_compile_definitions(ESHKOL_BLAS_ENABLED)
        message(STATUS "BLAS acceleration: ENABLED")
    else()
        message(WARNING "BLAS acceleration: DISABLED (no BLAS library found). "
            "On Ubuntu/Debian: sudo apt install libopenblas-dev. "
            "On Fedora/RHEL: sudo dnf install openblas-devel. "
            "On Arch: sudo pacman -S openblas.")
        set(ESHKOL_BLAS_ENABLED OFF)
    endif()
else()
    message(STATUS "BLAS acceleration: DISABLED (enable with -DESHKOL_BLAS_ENABLED=ON)")
endif()

