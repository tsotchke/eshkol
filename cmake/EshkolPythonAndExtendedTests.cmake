# ===== Python Bindings (pybind11) =====
if(ESHKOL_PYTHON_BINDINGS)
    # Earlier test registration discovers only the interpreter. Modern
    # pybind11 reuses that discovery, so request the development component
    # explicitly to provide Python3_add_library and the matching headers.
    find_package(Python3 REQUIRED COMPONENTS Interpreter Development)
    find_package(pybind11 QUIET)
    if(pybind11_FOUND)
        pybind11_add_module(eshkol_py bindings/python/eshkol_module.cpp)
        target_include_directories(eshkol_py PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/inc)
        if(LLVM_LIBRARY_DIRS)
            target_link_directories(eshkol_py PRIVATE ${LLVM_LIBRARY_DIRS})
        endif()
        # Force-load eshkol-static AND eshkol-repl-lib so JIT can resolve
        # all runtime symbols. Force-loading eshkol-static alone (the
        # previous state of this block) is not enough: eshkol-repl-lib's
        # eval_bridge_impl.cpp carries the strong eshkol_eval_jit_get_*
        # overrides behind a static-constructor registrar
        # (BridgeRegistrar in lib/repl/eval_bridge_impl.cpp), and nothing
        # else in this module references that translation unit by symbol.
        # Without force-loading the archive itself, the linker drops it
        # entirely, eshkol_ffi_init() finds every eval_bridge accessor
        # null, and every Context() construction fails at runtime with
        # "JIT runtime is not linked" — the module never actually worked.
        # This mirrors the eshkol-run / eshkol-agent-ffi-consumer force-load
        # pairs elsewhere in this file (see the "-Wl,-force_load,PATH"
        # comment on eshkol-run above): ld64's -force_load only applies to
        # the single archive immediately following it, so each archive
        # needs its own flag on Apple; --whole-archive/--no-whole-archive
        # brackets the whole list on ELF/COFF linkers instead.
        if(APPLE)
            target_link_libraries(eshkol_py PRIVATE eshkol-repl-lib
                ${ESHKOL_EXTRA_LINK_LIBS} ${LLVM_LIBS_LIST} ${LLVM_SYSTEM_LIBS_LIST})
            target_link_options(eshkol_py PRIVATE
                "-Wl,-force_load,$<TARGET_FILE:eshkol-static>"
                "-Wl,-force_load,$<TARGET_FILE:eshkol-repl-lib>")
        else()
            target_link_libraries(eshkol_py PRIVATE eshkol-repl-lib
                "-Wl,--whole-archive" "$<TARGET_FILE:eshkol-static>" "$<TARGET_FILE:eshkol-repl-lib>" "-Wl,--no-whole-archive"
                ${ESHKOL_EXTRA_LINK_LIBS} ${LLVM_LIBS_LIST} ${LLVM_SYSTEM_LIBS_LIST})
        endif()
        if(TARGET eshkol-agent-ffi)
            target_link_libraries(eshkol_py PRIVATE eshkol-agent-ffi)
        endif()
        # Platform libraries
        if(APPLE)
            target_link_libraries(eshkol_py PRIVATE
                "-framework Accelerate" "-framework Metal"
                "-framework MetalPerformanceShaders" "-framework Foundation"
                "-lobjc" "-lncurses")
        endif()
        set_target_properties(eshkol_py PROPERTIES OUTPUT_NAME "eshkol")
        message(STATUS "Python bindings: ENABLED (pybind11 ${pybind11_VERSION})")

        # ctest wiring for the Python binding regression suite. There was no
        # prior wiring at all — tests/v1_2_edge_cases/python_ffi_test.py and
        # tests/stdlib/v12_python_test.py both predate this and have always
        # been loose scripts a developer had to remember to run by hand.
        # audit H1 (the NumPy tensor capsule lifetime fix) is the first
        # binding-level fix in this repo to need reliable proof it stays
        # fixed, so it gets the first real ctest entry; the two pre-existing
        # scripts are unaffected and remain available for manual runs.
        #
        # ESHKOL_PYTHON3_EXECUTABLE is discovered earlier in this file (see
        # its find_program(... NAMES python3 python) call above) and is the
        # same interpreter every other Python-script ctest in this project
        # uses. ESHKOL_PYTHON_MODULE_DIR points the test at THIS build's
        # eshkol_py output directory directly via a generator expression,
        # so it resolves correctly regardless of the build directory name
        # (build, build-asan, build-xla, ...) — unlike the two older scripts'
        # hardcoded "../../build" relative guess.
        if(ESHKOL_BUILD_TESTS AND ESHKOL_PYTHON3_EXECUTABLE)
            add_test(NAME python_bindings_capsule_lifetime
                     COMMAND "${ESHKOL_PYTHON3_EXECUTABLE}"
                             "${CMAKE_CURRENT_SOURCE_DIR}/tests/bindings/python_capsule_lifetime_test.py")
            set_tests_properties(python_bindings_capsule_lifetime PROPERTIES
                ENVIRONMENT "ESHKOL_PYTHON_MODULE_DIR=$<TARGET_FILE_DIR:eshkol_py>"
                PASS_REGULAR_EXPRESSION "RESULT: ALL PASS"
                FAIL_REGULAR_EXPRESSION "SKIP:|FAIL:")
            add_test(NAME python_bindings_exactness_boundary
                     COMMAND "${ESHKOL_PYTHON3_EXECUTABLE}"
                             "${CMAKE_CURRENT_SOURCE_DIR}/tests/bindings/python_exactness_boundary_test.py")
            set_tests_properties(python_bindings_exactness_boundary PROPERTIES
                ENVIRONMENT "ESHKOL_PYTHON_MODULE_DIR=$<TARGET_FILE_DIR:eshkol_py>"
                PASS_REGULAR_EXPRESSION "RESULT: ALL PASS"
                FAIL_REGULAR_EXPRESSION "SKIP:|FAIL:")
        endif()
    else()
        message(STATUS "Python bindings: pybind11 not found, skipping")
    endif()
endif()

if(ESHKOL_ENABLE_FUZZ AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/fuzz/CMakeLists.txt")
    add_subdirectory(tests/fuzz)
endif()

# ADR-0000 Stage 1 and Stage 2 executable gates. These invoke the built
# native/VM/tooling consumers so the status table cannot be advanced by a
# source-only claim.
if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run AND TARGET eshkol-vm-standalone-test)
    add_test(NAME adr0000_stage1_gate
             COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_adr0000_stage1_gate.sh"
                     "$<TARGET_FILE:eshkol-run>"
                     "$<TARGET_FILE:eshkol-vm-standalone-test>")
    set_tests_properties(adr0000_stage1_gate PROPERTIES
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        TIMEOUT 300
        FAIL_REGULAR_EXPRESSION "FAIL:")
endif()

if(ESHKOL_BUILD_TESTS AND TARGET eshkol AND TARGET eshkol-lsp)
    add_test(NAME adr0000_stage2_gate
             COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_adr0000_stage2_gate.sh"
                     "$<TARGET_FILE:eshkol>"
                     "$<TARGET_FILE:eshkol-lsp>")
    set_tests_properties(adr0000_stage2_gate PROPERTIES
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        TIMEOUT 300
        FAIL_REGULAR_EXPRESSION "FAIL:")
endif()

# ESH-0215: build-integration fixture exercising cmake/EshkolCompile.cmake's
# --emit-depfile-backed dependency tracking (a (load …)ed dependency must
# retrigger a recompile+relink on a single `ninja` invocation).
if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run AND TARGET eshkol-runtime AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/build_integration/CMakeLists.txt")
    add_subdirectory(tests/build_integration)
endif()

# Hash/JSON regressions are intentionally exercised on both native execution
# axes.  The VM parity corpus carries the corresponding hash reduction through
# vm-src and emitted ESKB; these native tests keep the JIT and AOT paths from
# drifting independently.
# image-read/image-write/image-to-grayscale through compiled Eshkol code.
# Merkle leaf/interior domain separation: a node cannot be presented as a
# leaf. Run on the JIT and on the AOT path. There is no bytecode-VM lane:
# core.merkle reaches the VM through an extern the VM does not admit today,
# so the VM lane would measure that gap rather than the domain separation.
if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run)
    add_test(
        NAME merkle_domain_separation_jit
        COMMAND sh -c
            "cd '${CMAKE_CURRENT_SOURCE_DIR}' && '$<TARGET_FILE:eshkol-run>' -r tests/core/merkle_domain_separation_test.esk -L'${CMAKE_CURRENT_BINARY_DIR}'"
    )
    set_tests_properties(merkle_domain_separation_jit PROPERTIES
        TIMEOUT 600
        PASS_REGULAR_EXPRESSION "MERKLE-DOMAIN-SEPARATION OK"
        FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")

    add_test(
        NAME merkle_domain_separation_aot
        COMMAND sh -c
            "cd '${CMAKE_CURRENT_SOURCE_DIR}' && '$<TARGET_FILE:eshkol-run>' -O0 -o '${CMAKE_CURRENT_BINARY_DIR}/merkle_domain_separation_aot' tests/core/merkle_domain_separation_test.esk -L'${CMAKE_CURRENT_BINARY_DIR}' && '${CMAKE_CURRENT_BINARY_DIR}/merkle_domain_separation_aot'"
    )
    set_tests_properties(merkle_domain_separation_aot PROPERTIES
        TIMEOUT 600
        PASS_REGULAR_EXPRESSION "MERKLE-DOMAIN-SEPARATION OK"
        FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")

    add_executable(http_response_framing_test tests/protocol/http_response_framing_test.c)
    target_include_directories(http_response_framing_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/inc")
    add_test(NAME http_response_framing_test COMMAND http_response_framing_test)
    set_tests_properties(http_response_framing_test PROPERTIES
        TIMEOUT 60
        PASS_REGULAR_EXPRESSION "PASS: http_response_framing_test"
        FAIL_REGULAR_EXPRESSION "FAIL:")

    if(UNIX AND NOT EMSCRIPTEN)
        add_executable(http_event_loop_10k_gate
            tests/protocol/http_event_loop_10k_gate.c
            lib/core/http_event_server.c
            lib/core/event_loop.c
            ${ESHKOL_EVENT_LOOP_SRC}
            lib/core/runtime_handle.cpp)
        target_include_directories(http_event_loop_10k_gate PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/inc"
            "${CMAKE_CURRENT_SOURCE_DIR}/lib/core")
        target_link_libraries(http_event_loop_10k_gate PRIVATE Threads::Threads)
        add_test(NAME http_event_loop_10k_gate COMMAND http_event_loop_10k_gate)
        set_tests_properties(http_event_loop_10k_gate PROPERTIES
            TIMEOUT 180
            PASS_REGULAR_EXPRESSION "PASS: http_event_loop_10k_gate"
            FAIL_REGULAR_EXPRESSION "FAIL:")

        add_executable(native_collectives_socket_test
            tests/protocol/native_collectives_socket_test.c
            lib/core/collectives.c
            lib/core/net.c
            lib/core/resource_lease.c
            lib/core/event_loop.c
            ${ESHKOL_EVENT_LOOP_SRC}
            lib/core/runtime_handle.cpp)
        target_compile_features(native_collectives_socket_test PRIVATE c_std_11 cxx_std_17)
        target_compile_definitions(native_collectives_socket_test PRIVATE _GNU_SOURCE)
        target_include_directories(native_collectives_socket_test PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/inc"
            "${CMAKE_CURRENT_SOURCE_DIR}/lib/core")
        target_link_libraries(native_collectives_socket_test PRIVATE Threads::Threads)
        add_test(NAME native_collectives_socket_test COMMAND native_collectives_socket_test)
        set_tests_properties(native_collectives_socket_test PROPERTIES
            TIMEOUT 60
            PASS_REGULAR_EXPRESSION "PASS: native_collectives_socket_test"
            FAIL_REGULAR_EXPRESSION "FAIL:")
    endif()

    add_test(
        NAME security_hardening_jit
        COMMAND sh -c
            "cd '${CMAKE_CURRENT_SOURCE_DIR}' && '$<TARGET_FILE:eshkol-run>' -r tests/features/security_hardening_test.esk -L'${CMAKE_CURRENT_BINARY_DIR}'"
    )
    set_tests_properties(security_hardening_jit PROPERTIES
        TIMEOUT 600
        PASS_REGULAR_EXPRESSION "PASS: security_hardening_test"
        FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")

    add_test(
        NAME security_hardening_aot
        COMMAND sh -c
            "cd '${CMAKE_CURRENT_SOURCE_DIR}' && '$<TARGET_FILE:eshkol-run>' -O0 -o '${CMAKE_CURRENT_BINARY_DIR}/security_hardening_aot' tests/features/security_hardening_test.esk -L'${CMAKE_CURRENT_BINARY_DIR}' && '${CMAKE_CURRENT_BINARY_DIR}/security_hardening_aot'"
    )
    set_tests_properties(security_hardening_aot PROPERTIES
        TIMEOUT 600
        PASS_REGULAR_EXPRESSION "PASS: security_hardening_test"
        FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")

    if(TARGET eshkol-vm-standalone-test)
        add_test(
            NAME security_hardening_vm
            COMMAND sh -c
                "cd '${CMAKE_CURRENT_SOURCE_DIR}' && '$<TARGET_FILE:eshkol-vm-standalone-test>' tests/features/security_hardening_vm_test.esk"
        )
        set_tests_properties(security_hardening_vm PROPERTIES
            TIMEOUT 600
            PASS_REGULAR_EXPRESSION "PASS: security_hardening_vm_test"
            FAIL_REGULAR_EXPRESSION "FAIL:|VM ERROR|fatal signal")
    endif()
endif()

# The request grammar as a program sees it: hostile methods, URLs, header
# lines and reserved framing fields driven through (http-request ...) and
# (websocket-connect ...), asserting the refusal is a catchable Eshkol error.
# The C++ grammar tests link the header; these run the engines, so the
# JIT/AOT/VM parity claim rests on execution rather than on inspection.
if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run)
    add_test(
        NAME http_hostile_input_jit
        COMMAND sh -c
            "cd '${CMAKE_CURRENT_SOURCE_DIR}' && '$<TARGET_FILE:eshkol-run>' -r tests/agent/http_hostile_input_test.esk -L'${CMAKE_CURRENT_BINARY_DIR}'"
    )
    set_tests_properties(http_hostile_input_jit PROPERTIES
        TIMEOUT 600
        PASS_REGULAR_EXPRESSION "HTTP-HOSTILE-INPUT OK"
        FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")

    add_test(
        NAME http_hostile_input_aot
        COMMAND sh -c
            "cd '${CMAKE_CURRENT_SOURCE_DIR}' && '$<TARGET_FILE:eshkol-run>' -O0 -o '${CMAKE_CURRENT_BINARY_DIR}/http_hostile_input_aot' tests/agent/http_hostile_input_test.esk -L'${CMAKE_CURRENT_BINARY_DIR}' && '${CMAKE_CURRENT_BINARY_DIR}/http_hostile_input_aot'"
    )
    set_tests_properties(http_hostile_input_aot PROPERTIES
        TIMEOUT 600
        PASS_REGULAR_EXPRESSION "HTTP-HOSTILE-INPUT OK"
        FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
endif()

# The same hostile inputs through agent.http, so the module's own URL and
# reserved-name checks and the native clients' per-line check are exercised
# too. JIT and AOT only: the bytecode VM does not admit this module's externs.
if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run)
    add_test(
        NAME http_wrapper_hostile_input_jit
        COMMAND sh -c
            "cd '${CMAKE_CURRENT_SOURCE_DIR}' && '$<TARGET_FILE:eshkol-run>' -r tests/agent/http_wrapper_hostile_input_test.esk -L'${CMAKE_CURRENT_BINARY_DIR}'"
    )
    set_tests_properties(http_wrapper_hostile_input_jit PROPERTIES
        TIMEOUT 600
        PASS_REGULAR_EXPRESSION "HTTP-WRAPPER-HOSTILE-INPUT OK"
        FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")

    add_test(
        NAME http_wrapper_hostile_input_aot
        COMMAND sh -c
            "cd '${CMAKE_CURRENT_SOURCE_DIR}' && '$<TARGET_FILE:eshkol-run>' -O0 -o '${CMAKE_CURRENT_BINARY_DIR}/http_wrapper_hostile_input_aot' tests/agent/http_wrapper_hostile_input_test.esk -L'${CMAKE_CURRENT_BINARY_DIR}' && '${CMAKE_CURRENT_BINARY_DIR}/http_wrapper_hostile_input_aot'"
    )
    set_tests_properties(http_wrapper_hostile_input_aot PROPERTIES
        TIMEOUT 600
        PASS_REGULAR_EXPRESSION "HTTP-WRAPPER-HOSTILE-INPUT OK"
        FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
endif()

if(ESHKOL_BUILD_TESTS AND TARGET eshkol-vm-standalone-test)
    add_test(NAME http_hostile_input_vm
        COMMAND ${CMAKE_COMMAND} -E env ESHKOL_VM_NO_DISASM=1
            $<TARGET_FILE:eshkol-vm-standalone-test>
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/agent/http_hostile_input_test.esk")
    set_tests_properties(http_hostile_input_vm PROPERTIES
        TIMEOUT 600
        PASS_REGULAR_EXPRESSION "HTTP-HOSTILE-INPUT OK"
        FAIL_REGULAR_EXPRESSION "FAIL:|TOTAL FAILURES|ERROR: VM terminated|fatal signal")
endif()

if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run)
    add_test(
        NAME image_io_language_test
        COMMAND sh -c
            "cd '${CMAKE_CURRENT_SOURCE_DIR}' && '$<TARGET_FILE:eshkol-run>' -r tests/v1_2_edge_cases/image_io_test.esk -L'${CMAKE_CURRENT_BINARY_DIR}'"
    )
    set_tests_properties(image_io_language_test PROPERTIES
        TIMEOUT 600
        PASS_REGULAR_EXPRESSION "RESULT: ALL PASS"
        FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
endif()

if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run)
    add_test(
        NAME hash_constructor_or_jit_smoke
        COMMAND sh -c
            "cd '${CMAKE_CURRENT_SOURCE_DIR}' && '$<TARGET_FILE:eshkol-run>' -r tests/v1_2_edge_cases/hash_table_test.esk -L'${CMAKE_CURRENT_BINARY_DIR}'"
    )
    set_tests_properties(hash_constructor_or_jit_smoke PROPERTIES
        TIMEOUT 600
        PASS_REGULAR_EXPRESSION "RESULT: ALL PASS"
        FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")

    add_test(
        NAME hash_constructor_or_aot_smoke
        COMMAND sh -c
            "cd '${CMAKE_CURRENT_SOURCE_DIR}' && '$<TARGET_FILE:eshkol-run>' -O0 -o '${CMAKE_CURRENT_BINARY_DIR}/hash_constructor_or_aot' tests/v1_2_edge_cases/hash_table_test.esk -L'${CMAKE_CURRENT_BINARY_DIR}' && '${CMAKE_CURRENT_BINARY_DIR}/hash_constructor_or_aot'"
    )
    set_tests_properties(hash_constructor_or_aot_smoke PROPERTIES
        TIMEOUT 900
        PASS_REGULAR_EXPRESSION "RESULT: ALL PASS"
        FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")

    add_test(
        NAME json_core_jit_smoke
        COMMAND sh -c
            "cd '${CMAKE_CURRENT_SOURCE_DIR}' && '$<TARGET_FILE:eshkol-run>' -r tests/json/json_test.esk -L'${CMAKE_CURRENT_BINARY_DIR}'"
    )
    set_tests_properties(json_core_jit_smoke PROPERTIES
        TIMEOUT 900
        PASS_REGULAR_EXPRESSION "ALL TESTS PASSED!"
        FAIL_REGULAR_EXPRESSION "FAIL -|SOME TESTS FAILED|LLVM module verification failed|fatal signal")

    add_test(
        NAME json_core_aot_smoke
        COMMAND sh -c
            "cd '${CMAKE_CURRENT_SOURCE_DIR}' && '$<TARGET_FILE:eshkol-run>' -O0 -o '${CMAKE_CURRENT_BINARY_DIR}/json_core_aot' tests/json/json_test.esk -L'${CMAKE_CURRENT_BINARY_DIR}' && '${CMAKE_CURRENT_BINARY_DIR}/json_core_aot'"
    )
    set_tests_properties(json_core_aot_smoke PROPERTIES
        TIMEOUT 1200
        PASS_REGULAR_EXPRESSION "ALL TESTS PASSED!"
        FAIL_REGULAR_EXPRESSION "FAIL -|SOME TESTS FAILED|LLVM module verification failed|fatal signal")
endif()

# Experimental v2 validation is private to these tests; public I/O remains v1.
if(ESHKOL_BUILD_TESTS)
    add_library(eskm_v2_preflight_test_parser OBJECT lib/core/eskm_v2_preflight.c)
    target_compile_features(eskm_v2_preflight_test_parser PRIVATE c_std_17)
    target_include_directories(eskm_v2_preflight_test_parser PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/lib/core)
    add_executable(eskm_v2_preflight_test tests/core/eskm_v2_preflight_test.c)
    target_link_libraries(eskm_v2_preflight_test PRIVATE eskm_v2_preflight_test_parser)
    add_executable(eskm_v2_preflight_cpp_test tests/core/eskm_v2_preflight_cpp_test.cpp)
    target_link_libraries(eskm_v2_preflight_cpp_test PRIVATE eskm_v2_preflight_test_parser)
    add_test(NAME eskm_v2_preflight_test COMMAND eskm_v2_preflight_test
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/core/fixtures/eskm-v2)
    add_test(NAME eskm_v2_preflight_cpp_test COMMAND eskm_v2_preflight_cpp_test)
    set_tests_properties(eskm_v2_preflight_test eskm_v2_preflight_cpp_test
        PROPERTIES TIMEOUT 30 LABELS "serialization;experimental")
    if(ESHKOL_PYTHON3_EXECUTABLE)
        add_test(NAME eskm_v2_fixture_oracle_test
            COMMAND ${ESHKOL_PYTHON3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_eskm_v2_fixtures.py
                --self-test --fixtures ${CMAKE_CURRENT_SOURCE_DIR}/tests/core/fixtures/eskm-v2
                --test-executable $<TARGET_FILE:eskm_v2_preflight_test>)
        set_tests_properties(eskm_v2_fixture_oracle_test
            PROPERTIES TIMEOUT 30 LABELS "serialization;experimental")
    endif()
endif()

# Public ESKM tensor-file parity requires both native and VM test executables.
if(ESHKOL_BUILD_TESTS AND NOT WIN32 AND ESHKOL_PYTHON3_EXECUTABLE AND
   TARGET eshkol-run AND TARGET eshkol-vm-standalone-test)
    add_test(NAME eskm_tensor_engine_parity
             COMMAND ${ESHKOL_PYTHON3_EXECUTABLE}
                     ${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_eskm_tensor_engine_parity.py
                     $<TARGET_FILE:eshkol-run> $<TARGET_FILE:eshkol-vm-standalone-test>
                     --self-test)
    set_tests_properties(eskm_tensor_engine_parity PROPERTIES
        TIMEOUT 1500 LABELS "serialization;parity")
    add_test(NAME eskm_tensor_oracle_self_test
             COMMAND ${ESHKOL_PYTHON3_EXECUTABLE}
                     ${CMAKE_CURRENT_SOURCE_DIR}/scripts/test_eskm_tensor_engine_parity.py)
    set_tests_properties(eskm_tensor_oracle_self_test PROPERTIES
        TIMEOUT 30 LABELS "serialization;parity")
endif()

# Generative JIT / AOT / VM differential over a fixed seed set. Programs are a
# pure function of (seed, index) (scripts/gen_vm_diff_sweep.py); each runs on
# eshkol-run -r, an AOT binary, the VM from source and the VM from .eskb, and
# any disagreement not listed in tests/vm_parity/diff_sweep_known.json fails
# the test with the delta-reduced program. Long runs:
#   scripts/run_vm_diff_sweep.py --build-dir build --workdir DIR --seeds 1-400 --count 50
if(ESHKOL_BUILD_TESTS AND NOT WIN32 AND ESHKOL_PYTHON3_EXECUTABLE AND
   TARGET eshkol-run AND TARGET eshkol-vm-standalone-test)
    add_test(NAME vm_differential_fuzz_quick
             COMMAND ${ESHKOL_PYTHON3_EXECUTABLE}
                     ${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_vm_diff_sweep.py
                     --build-dir ${CMAKE_CURRENT_BINARY_DIR}
                     --workdir ${CMAKE_CURRENT_BINARY_DIR}/vm_differential_fuzz_quick
                     --seeds 9001-9004 --count 15 --jobs 6 --timeout 60
                     --shrink-budget 40 --quick --max-rss-mb 2048)
    set_tests_properties(vm_differential_fuzz_quick PROPERTIES
        TIMEOUT 300 LABELS "parity;fuzz")

    # The memory ceiling the generated-program harnesses enforce is itself
    # checked, on JIT, AOT and the bytecode VM: a program that allocates
    # without end must be stopped by the runtime's heap ceiling or killed by
    # the harness watchdog, never left to run. A 1 GiB cap keeps the check
    # cheap enough for an ordinary test run while exercising the same code
    # path as a sweep's default ceiling. It stays well above what an engine
    # needs to start, so a pass means the cap stopped the program rather than
    # an allocation failing for want of address space.
    add_test(NAME vm_sweep_memory_cap_self_test
             COMMAND ${ESHKOL_PYTHON3_EXECUTABLE}
                     ${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_vm_limits_sweep.py
                     --build-dir ${CMAKE_CURRENT_BINARY_DIR}
                     --workdir ${CMAKE_CURRENT_BINARY_DIR}/vm_sweep_memory_cap_self_test
                     --max-rss-mb 1024 --timeout 120 --self-test-memory-cap)
    set_tests_properties(vm_sweep_memory_cap_self_test PROPERTIES
        TIMEOUT 300 LABELS "parity;fuzz;limits"
        PASS_REGULAR_EXPRESSION "PASS: (the watchdog killed|the runtime refused)")
    # And that a program which outlives its timeout leaves nothing behind: a
    # child that ignores SIGTERM and forks a grandchild is the shape that used
    # to be reparented to init and keep running.
    add_test(NAME vm_sweep_timeout_cleanup_self_test
             COMMAND ${ESHKOL_PYTHON3_EXECUTABLE}
                     ${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_vm_diff_sweep.py
                     --build-dir ${CMAKE_CURRENT_BINARY_DIR}
                     --workdir ${CMAKE_CURRENT_BINARY_DIR}/vm_sweep_timeout_cleanup
                     --self-test-timeout-cleanup)
    set_tests_properties(vm_sweep_timeout_cleanup_self_test PROPERTIES
        TIMEOUT 120 LABELS "parity;fuzz"
        PASS_REGULAR_EXPRESSION "PASS: the timeout left no process of the run alive"
        FAIL_REGULAR_EXPRESSION "FAIL:")

    set_tests_properties(vm_sweep_memory_cap_self_test PROPERTIES
        TIMEOUT 300 LABELS "parity;fuzz;limits"
        PASS_REGULAR_EXPRESSION "PASS: the watchdog killed the program at the cap on every engine"
        FAIL_REGULAR_EXPRESSION "FAIL:")

    # A call through a procedure value dispatches on the callee's arity, so a
    # wide call's compile cost is the one thing that must stay bounded: these
    # pin a stated memory budget at the parameter counts where an unbounded
    # dispatch would already be in the gigabytes, and at one count past the
    # declaration ceiling, where the refusal has to be cheap too. The time
    # budget alongside it is a runaway guard, not a performance assertion:
    # these run beside the rest of the suite on a shared machine.
    if(ESHKOL_ENABLE_HEAVY_NIGHTLY_TESTS)
        add_test(NAME compile_budget_wide_parameters
                 COMMAND ${ESHKOL_PYTHON3_EXECUTABLE}
                         ${CMAKE_CURRENT_SOURCE_DIR}/tests/vm_parity/check_compile_budget.py
                         $<TARGET_FILE:eshkol-run>
                         ${CMAKE_CURRENT_BINARY_DIR}/compile-budget
                         --params 1024 4096 --max-seconds 900 --max-rss-mb 3072)
        set_tests_properties(compile_budget_wide_parameters PROPERTIES
            TIMEOUT 3600 LABELS "limits;codegen;heavy_nightly"
            PASS_REGULAR_EXPRESSION "PASS: every parameter count compiled"
            FAIL_REGULAR_EXPRESSION "FAIL:")
    endif()
    add_test(NAME compile_budget_over_limit_parameters
             COMMAND ${ESHKOL_PYTHON3_EXECUTABLE}
                     ${CMAKE_CURRENT_SOURCE_DIR}/tests/vm_parity/check_compile_budget.py
                     $<TARGET_FILE:eshkol-run>
                     ${CMAKE_CURRENT_BINARY_DIR}/compile-budget-over
                     --params 4097 --max-seconds 300 --max-rss-mb 2048
                     --expect-refusal "takes at most 4096 parameters")
    set_tests_properties(compile_budget_over_limit_parameters PROPERTIES
        TIMEOUT 1200 LABELS "limits;codegen"
        PASS_REGULAR_EXPRESSION "PASS: every parameter count compiled"
        FAIL_REGULAR_EXPRESSION "FAIL:")
endif()

# where to find our CMake modules
set(CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(Packing)

if(ESHKOL_BUILD_TESTS AND Python3_Interpreter_FOUND)
    foreach(_shape_engine IN ITEMS jit vm)
        if(_shape_engine STREQUAL "jit")
            set(_shape_runner eshkol-run)
        else()
            set(_shape_runner eshkol-vm-standalone-test)
        endif()
        if(TARGET ${_shape_runner})
            add_test(NAME tensor_shape_boundaries_${_shape_engine}
                COMMAND ${Python3_EXECUTABLE}
                    ${CMAKE_CURRENT_SOURCE_DIR}/tests/tensor/shape_boundary_regression.py
                    --runner $<TARGET_FILE:${_shape_runner}>
                    --engine ${_shape_engine}
                    --artifact-root ${CMAKE_CURRENT_BINARY_DIR}/test-artifacts)
            set_tests_properties(tensor_shape_boundaries_${_shape_engine} PROPERTIES
                TIMEOUT 360 PASS_REGULAR_EXPRESSION "PASS: shape boundaries")
        endif()
    endforeach()
endif()

# Higher-order tensor application must execute identical callable and AD cases
# through every local compiler/interpreter entry, with no engine skips.
if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run AND TARGET eshkol-vm-standalone-test)
    find_package(Python3 COMPONENTS Interpreter REQUIRED)
    add_test(NAME tensor_apply_callable_matrix
        COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_tensor_apply_callable_matrix.py
            --build ${CMAKE_CURRENT_BINARY_DIR})
    set_tests_properties(tensor_apply_callable_matrix PROPERTIES
        TIMEOUT 900 LABELS "tensor;callable;ad;vm;parity")
endif()

if(BUILD_TESTING)
    add_subdirectory(tests/bridge/qllm_private_abi)
endif()

if(ESHKOL_BUILD_TESTS AND ESHKOL_PYTHON3_EXECUTABLE AND TARGET eshkol-run AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/memory/ownership_nested_diagnostics_test.py")
    add_test(NAME ownership_nested_diagnostics
        COMMAND ${ESHKOL_PYTHON3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/memory/ownership_nested_diagnostics_test.py
            $<TARGET_FILE:eshkol-run>)
    set_tests_properties(ownership_nested_diagnostics PROPERTIES
        TIMEOUT 90 LABELS "ownership;memory;regression")
endif()

if(ESHKOL_BUILD_TESTS AND ESHKOL_PYTHON3_EXECUTABLE AND TARGET eshkol-run AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/memory/ownership_lexical_scope_test.py")
    add_test(NAME ownership_lexical_scope
        COMMAND ${ESHKOL_PYTHON3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/memory/ownership_lexical_scope_test.py
            $<TARGET_FILE:eshkol-run>
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/memory)
    set_tests_properties(ownership_lexical_scope PROPERTIES
        TIMEOUT 900 LABELS "ownership;memory;regression")
endif()

if(ESHKOL_BUILD_TESTS AND ESHKOL_PYTHON3_EXECUTABLE AND TARGET eshkol-vm-standalone-test AND TARGET eshkol-repl)
    add_test(NAME ascription_runtime
        COMMAND ${ESHKOL_PYTHON3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/typesystem/ascription_runtime.py
            $<TARGET_FILE:eshkol-run> $<TARGET_FILE:eshkol-vm-standalone-test>)
    foreach(case IN ITEMS move borrow joined_borrow borrow_result alias_data alias_closure
                          closure_let_alias borrow_closure escape_set escape_call escape_hof
                          escape_unknown captured_move loop_move unfollowed accepted loaded_alias)
        add_test(NAME ownership_default_${case}
            COMMAND ${ESHKOL_PYTHON3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/tests/memory/ownership_default_modes.py
                $<TARGET_FILE:eshkol-run> $<TARGET_FILE:eshkol-vm-standalone-test>
                $<TARGET_FILE:eshkol-repl> ${case})
        set_tests_properties(ownership_default_${case} PROPERTIES TIMEOUT 900 LABELS "ownership;memory")
    endforeach()
endif()

# Opt-in native resource checking has its own compiled falsifier corpus and
# JIT/AOT loopback test. Runtime tests bind fresh ephemeral ports in Python;
# no generated endpoint or executable is checked into the source tree.
if(ESHKOL_BUILD_TESTS AND ESHKOL_PYTHON3_EXECUTABLE AND TARGET eshkol-run AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/v1_4_resource_ownership/test_compiled.py")
    add_executable(strict_source_identity_helper_test
        tests/v1_4_resource_ownership/source_identity_helper_test.cpp)
    target_include_directories(strict_source_identity_helper_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    add_test(NAME strict_source_identity_helper COMMAND strict_source_identity_helper_test)
    set_tests_properties(strict_source_identity_helper PROPERTIES
        LABELS "ownership;strict-resources;regression")
    add_test(NAME strict_resource_profile_compiled
        COMMAND ${ESHKOL_PYTHON3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/v1_4_resource_ownership/test_compiled.py
            --runner $<TARGET_FILE:eshkol-run>
            --lib-dir ${CMAKE_CURRENT_BINARY_DIR})
    set_tests_properties(strict_resource_profile_compiled PROPERTIES
        TIMEOUT 300 LABELS "ownership;strict-resources;regression")
    # The corpus is about 115 independent compiles at 10-13 s each on a loaded
    # build host; four parallel workers measured 516 s there.
    set_tests_properties(strict_resource_profile_compiled PROPERTIES TIMEOUT 1800)
    add_test(NAME strict_resource_profile_runtime
        COMMAND ${ESHKOL_PYTHON3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/v1_4_resource_ownership/test_runtime.py
            --runner $<TARGET_FILE:eshkol-run>
            --lib-dir ${CMAKE_CURRENT_BINARY_DIR}
            --case loopback --case borrow --case both-branches --case scalar-shadow)
    set_tests_properties(strict_resource_profile_runtime PROPERTIES
        TIMEOUT 600 LABELS "ownership;strict-resources;runtime;network")
    # Every other handle family (file ports, threads, the event loop) on JIT
    # and AOT, plus the borrow scopes' close-on-raise and close-on-escape.
    set(_strict_handle_cases
        file-borrow-scopes file-call-with-port file-loop-drain file-do-loop
        file-for-each function-handles tail-recursive-drain dynamic-wind-close
        guard-handle callcc-escape thread-join event-loop
        lend-closes-on-raise lend-closes-on-escape)
    set(_strict_handle_case_args)
    foreach(_case IN LISTS _strict_handle_cases)
        list(APPEND _strict_handle_case_args --case ${_case})
    endforeach()
    add_test(NAME strict_resource_handles_runtime
        COMMAND ${ESHKOL_PYTHON3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/v1_4_resource_ownership/test_runtime.py
            --runner $<TARGET_FILE:eshkol-run>
            --lib-dir ${CMAKE_CURRENT_BINARY_DIR}
            ${_strict_handle_case_args})
    set_tests_properties(strict_resource_handles_runtime PROPERTIES
        TIMEOUT 900 LABELS "ownership;strict-resources;runtime")
    add_test(NAME strict_resource_contract_pins
        COMMAND ${ESHKOL_PYTHON3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/scripts/strict_resource_pins.py --check)
    set_tests_properties(strict_resource_contract_pins PROPERTIES
        TIMEOUT 60 LABELS "ownership;strict-resources")
endif()

if(ESHKOL_BUILD_TESTS AND ESHKOL_PYTHON3_EXECUTABLE AND TARGET eshkol-run AND
   TARGET eshkol-vm-standalone-test AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/memory/ownership_single_eval_gate.py" AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/memory/ownership_single_eval_test.esk")
    add_test(NAME ownership_single_evaluation
        COMMAND ${ESHKOL_PYTHON3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/memory/ownership_single_eval_gate.py
            --native $<TARGET_FILE:eshkol-run>
            --vm $<TARGET_FILE:eshkol-vm-standalone-test>
            --source ${CMAKE_CURRENT_SOURCE_DIR}/tests/memory/ownership_single_eval_test.esk
            --evidence-dir ${CMAKE_CURRENT_BINARY_DIR}/ownership-single-eval-evidence)
    set_tests_properties(ownership_single_evaluation PROPERTIES
        TIMEOUT 1200 LABELS "ownership;memory;regression")
endif()

if(ESHKOL_BUILD_TESTS AND NOT WIN32 AND ESHKOL_PYTHON3_EXECUTABLE
   AND TARGET eshkol-run AND TARGET eshkol-vm-standalone-test)
    foreach(_case IN ITEMS interpolation_ranges character_scalars character_hex
                           desugar_temporaries)
        foreach(_engine IN ITEMS jit aot vm)
            add_test(NAME ${_case}_${_engine}
                COMMAND ${ESHKOL_PYTHON3_EXECUTABLE}
                    ${CMAKE_CURRENT_SOURCE_DIR}/tests/parser/reader_values.py
                    $<TARGET_FILE:eshkol-run> $<TARGET_FILE:eshkol-vm-standalone-test>
                    ${_case} ${_engine})
        endforeach()
    endforeach()
    foreach(_case IN ITEMS reserved_identifiers character_encoding character_hex_range)
        foreach(_engine IN ITEMS jit aot vm)
            add_test(NAME ${_case}_${_engine}
                COMMAND ${ESHKOL_PYTHON3_EXECUTABLE}
                    ${CMAKE_CURRENT_SOURCE_DIR}/tests/parser/reader_rejections.py
                    $<TARGET_FILE:eshkol-run> $<TARGET_FILE:eshkol-vm-standalone-test>
                    ${_case} ${_engine})
        endforeach()
    endforeach()
    add_test(NAME eval_pattern_syntax_jit
        COMMAND ${ESHKOL_PYTHON3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/parser/reader_values.py
            $<TARGET_FILE:eshkol-run> $<TARGET_FILE:eshkol-vm-standalone-test>
            eval_pattern_syntax jit)
    # Hosted eval: conditions a guard catches, a million-level datum, and the
    # macro scope shared by the body and an environment's values.
    add_test(NAME eval_conditions_jit
        COMMAND ${ESHKOL_PYTHON3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/parser/reader_values.py
            $<TARGET_FILE:eshkol-run> $<TARGET_FILE:eshkol-vm-standalone-test>
            eval_conditions jit)
    set_tests_properties(eval_conditions_jit PROPERTIES TIMEOUT 900)
    add_test(NAME eval_input_cap_jit
        COMMAND ${ESHKOL_PYTHON3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/parser/reader_values.py
            $<TARGET_FILE:eshkol-run> $<TARGET_FILE:eshkol-vm-standalone-test>
            eval_input_cap jit)
    set_tests_properties(eval_input_cap_jit PROPERTIES
        ENVIRONMENT "ESHKOL_MAX_SOURCE_BYTES=65536")
    # The runtime `read` procedure has no hidden length or depth limit: a
    # token of any length (integer, negative integer, rational, decimal, #x
    # integer, identifier, |...| identifier, string, character; 255, 256,
    # 1000 and 100000 characters) is one datum, and data nest 100000 deep.
    # A token over the input cap, and every malformed datum, raises a
    # catchable condition; the next read resumes after the refused datum,
    # and a pipe that never sends a delimiter is refused at once. Tokens are
    # classified by length and bytes, so one holding a NUL byte is never
    # read as the boolean or character name it begins with.
    foreach(_read_tokens_engine jit aot vm)
        foreach(_read_tokens_mode tokens cap malformed depth stream source nul)
            add_test(NAME read_long_${_read_tokens_mode}_${_read_tokens_engine}
                COMMAND ${ESHKOL_PYTHON3_EXECUTABLE}
                    ${CMAKE_CURRENT_SOURCE_DIR}/tests/parser/read_long_tokens.py
                    $<TARGET_FILE:eshkol-run> $<TARGET_FILE:eshkol-vm-standalone-test>
                    ${_read_tokens_mode} ${_read_tokens_engine})
            set_tests_properties(read_long_${_read_tokens_mode}_${_read_tokens_engine}
                PROPERTIES TIMEOUT 1200 LABELS "parser;reader;regression"
                PASS_REGULAR_EXPRESSION "PASS: ${_read_tokens_engine} ${_read_tokens_mode}")
        endforeach()
    endforeach()
    # A string literal longer than 1 MiB on a VM whose operand stack has 4096
    # slots: a literal is built at a constant stack depth.
    if(TARGET eshkol-vm-small-stack-test)
        add_test(NAME read_long_source_vm_small_stack
            COMMAND ${ESHKOL_PYTHON3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/tests/parser/read_long_tokens.py
                $<TARGET_FILE:eshkol-run> $<TARGET_FILE:eshkol-vm-small-stack-test>
                source vm)
        set_tests_properties(read_long_source_vm_small_stack
            PROPERTIES TIMEOUT 1200 LABELS "parser;reader;regression;vm"
            PASS_REGULAR_EXPRESSION "PASS: vm source")
        # A maximum-width literal operand list on the same 4096-slot VM: the
        # operand depth a `list` form needs does not grow with its length.
        add_test(NAME long_operand_list_vm_small_stack
            COMMAND ${ESHKOL_PYTHON3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/tests/vm_parity/large_programs_engine_agreement.py
                $<TARGET_FILE:eshkol-run> $<TARGET_FILE:eshkol-vm-small-stack-test>
                ${CMAKE_CURRENT_BINARY_DIR} long_operand_list small-stack)
        set_tests_properties(long_operand_list_vm_small_stack PROPERTIES
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
            TIMEOUT 1200 LABELS "vm;regression"
            PASS_REGULAR_EXPRESSION "PASS: long_operand_list agrees"
            FAIL_REGULAR_EXPRESSION "FAIL:")
    endif()
    # Bytecode for a literal longer than one packed piece declares the
    # version whose native ids it uses; a version-2 claim over those ids is
    # refused by the loader.
    add_executable(eskb_packed_literal_version_test tests/vm/eskb_packed_literal_version_test.c)
    target_include_directories(eskb_packed_literal_version_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    add_test(NAME eskb_packed_literal_version
        COMMAND eskb_packed_literal_version_test ${CMAKE_CURRENT_BINARY_DIR})
    set_tests_properties(eskb_packed_literal_version PROPERTIES
        TIMEOUT 120 LABELS "vm;serialization;regression"
        PASS_REGULAR_EXPRESSION "PASS: bytecode declares the version its native ids need")
    add_test(NAME macro_definition_scope
        COMMAND ${ESHKOL_PYTHON3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/macros/macro_definition_scope_test.py
            --native $<TARGET_FILE:eshkol-run>
            --vm $<TARGET_FILE:eshkol-vm-standalone-test>)
    set_tests_properties(macro_definition_scope PROPERTIES
        TIMEOUT 360 LABELS "macros;parity;regression"
        PASS_REGULAR_EXPRESSION "PASS: 14 macro scope values")
    # ADR-0026 / SW-192: one syntax-rules engine and one renaming rule; the
    # hand-computed hygiene matrix must hold on native JIT, AOT and the VM.
    add_test(NAME macro_hygiene_matrix
        COMMAND ${ESHKOL_PYTHON3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/macros/macro_hygiene_matrix_test.py
            --native $<TARGET_FILE:eshkol-run>
            --vm $<TARGET_FILE:eshkol-vm-standalone-test>)
    set_tests_properties(macro_hygiene_matrix PROPERTIES
        TIMEOUT 600 LABELS "macros;parity;regression"
        PASS_REGULAR_EXPRESSION "PASS: [0-9]+ hygiene checks agree")
endif()

# Expansion renames binders and their references at every nesting depth, and
# limits only the nesting that expansion itself introduces.
if(ESHKOL_BUILD_TESTS AND NOT WIN32 AND ESHKOL_PYTHON3_EXECUTABLE
   AND TARGET eshkol-run AND TARGET eshkol-vm-standalone-test)
    add_test(NAME macro_expansion_depth
        COMMAND ${ESHKOL_PYTHON3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/macros/macro_expansion_depth_test.py
            --native $<TARGET_FILE:eshkol-run>
            --vm $<TARGET_FILE:eshkol-vm-standalone-test>)
    set_tests_properties(macro_expansion_depth PROPERTIES
        TIMEOUT 600 LABELS "macros"
        ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib"
        PASS_REGULAR_EXPRESSION "PASS: [0-9]+ macro expansion depth checks")
endif()

if(ESHKOL_BUILD_TESTS AND NOT WIN32 AND ESHKOL_PYTHON3_EXECUTABLE AND TARGET eshkol-repl)
    add_test(NAME repl_macro_keyword_scope
        COMMAND ${ESHKOL_PYTHON3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/repl/macro_keyword_scope_test.py
            $<TARGET_FILE:eshkol-repl>)
    set_tests_properties(repl_macro_keyword_scope PROPERTIES
        TIMEOUT 360 LABELS "macros;repl;regression"
        PASS_REGULAR_EXPRESSION "PASS: REPL keyword macro")
endif()

# VM parallel callback control and result ownership (SW-195/196/198). Each
# program runs once as its own test, then 50 times in a row, because a worker
# publication or unwind-boundary defect is scheduling dependent: a single
# clean run is not evidence. Sanitizer configurations run the same tests.
if(ESHKOL_BUILD_TESTS AND NOT WIN32 AND TARGET eshkol-vm-standalone-test)
    set(_eshkol_vm_parallel_cases
        "vm_parity/corpus/error_irritants_lifetime|error irritants lifetime PASS"
        "vm_parity/corpus/parallel_ad_carrier_lifetime|parallel AD carrier lifetime PASS"
        "vm_parity/corpus/parallel_callback_raise|parallel callback raise PASS"
        "vm/parallel_worker_settle_regression|parallel worker settle PASS"
        "vm/closure_arity_catchable_regression|closure arity catchable PASS"
        "vm_parity/corpus/parallel_continuation_escape|parallel continuation escape PASS"
        "vm_parity/corpus/map_arity_protocol|map arity protocol PASS"
        "vm_parity/corpus/variadic_builtin_values|variadic builtin values PASS")
    set(_eshkol_vm_parallel_files "")
    foreach(_case IN LISTS _eshkol_vm_parallel_cases)
        string(REPLACE "|" ";" _parts "${_case}")
        list(GET _parts 0 _path)
        list(GET _parts 1 _pass)
        get_filename_component(_name "${_path}" NAME)
        set(_file "${CMAKE_CURRENT_SOURCE_DIR}/tests/${_path}.esk")
        list(APPEND _eshkol_vm_parallel_files "'${_file}'")
        add_test(NAME vm_${_name}
            COMMAND $<TARGET_FILE:eshkol-vm-standalone-test> "${_file}")
        set_tests_properties(vm_${_name} PROPERTIES
            ENVIRONMENT "ESHKOL_VM_NO_DISASM=1"
            TIMEOUT 120 LABELS "vm;parallel;regression"
            PASS_REGULAR_EXPRESSION "${_pass}"
            FAIL_REGULAR_EXPRESSION "ERROR:|mismatch|Sanitizer")
    endforeach()
    list(JOIN _eshkol_vm_parallel_files " " _eshkol_vm_parallel_argv)
    add_test(NAME vm_parallel_callbacks_repeat50
        COMMAND sh -c "i=0; while [ $i -lt 50 ]; do for f in ${_eshkol_vm_parallel_argv}; do out=$('$<TARGET_FILE:eshkol-vm-standalone-test>' \"$f\" 2>&1) || { echo \"FAIL: run $i $f\"; echo \"$out\"; exit 1; }; case \"$out\" in *ERROR:*|*mismatch*|*Sanitizer*) echo \"FAIL: run $i $f\"; echo \"$out\"; exit 1;; esac; done; i=$((i+1)); done; echo 'PASS: 50 VM parallel callback runs'")
    set_tests_properties(vm_parallel_callbacks_repeat50 PROPERTIES
        ENVIRONMENT "ESHKOL_VM_NO_DISASM=1"
        TIMEOUT 600 LABELS "vm;parallel;regression"
        PASS_REGULAR_EXPRESSION "PASS: 50 VM parallel callback runs"
        FAIL_REGULAR_EXPRESSION "FAIL:")
endif()

# Native parallel callbacks raise into the caller (SW-201): JIT once, and an AOT
# binary 50 times in a row, since the unwind boundary runs on pool threads.
if(ESHKOL_BUILD_TESTS AND NOT WIN32 AND TARGET eshkol-run)
    set(_eshkol_par_raise "${CMAKE_CURRENT_SOURCE_DIR}/tests/vm_parity/corpus/parallel_callback_raise.esk")
    add_test(NAME native_parallel_callback_raise_jit
        COMMAND ${CMAKE_COMMAND} -E env ESHKOL_JIT_CACHE=0
            $<TARGET_FILE:eshkol-run> -r "${_eshkol_par_raise}")
    add_test(NAME native_parallel_callback_raise_aot_repeat50
        COMMAND sh -c "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/parallel_callback_raise_aot' '${_eshkol_par_raise}' -L'${CMAKE_CURRENT_BINARY_DIR}' || exit 1; i=0; while [ $i -lt 50 ]; do out=$('${CMAKE_CURRENT_BINARY_DIR}/parallel_callback_raise_aot' 2>/dev/null) || { echo \"FAIL: run $i exit\"; echo \"$out\"; exit 1; }; case \"$out\" in *'parallel callback raise PASS'*) ;; *) echo \"FAIL: run $i\"; echo \"$out\"; exit 1;; esac; i=$((i+1)); done; echo 'PASS: 50 native parallel callback runs'")
    set_tests_properties(native_parallel_callback_raise_jit PROPERTIES
        TIMEOUT 180 LABELS "parallel;regression"
        PASS_REGULAR_EXPRESSION "parallel callback raise PASS"
        FAIL_REGULAR_EXPRESSION "Unhandled exception|fatal signal")
    set_tests_properties(native_parallel_callback_raise_aot_repeat50 PROPERTIES
        TIMEOUT 600 LABELS "parallel;regression"
        PASS_REGULAR_EXPRESSION "PASS: 50 native parallel callback runs"
        FAIL_REGULAR_EXPRESSION "FAIL:")
endif()

# The closure call protocol (SW-204, SW-216, SW-217): JIT and AOT refuse a
# wrong argument count or a non-procedure with a catchable error.
if(ESHKOL_BUILD_TESTS AND NOT WIN32 AND TARGET eshkol-run)
    set(_eshkol_call_protocol "${CMAKE_CURRENT_SOURCE_DIR}/tests/vm_parity/corpus/procedure_call_protocol.esk")
    add_test(NAME native_procedure_call_protocol_jit
        COMMAND ${CMAKE_COMMAND} -E env ESHKOL_JIT_CACHE=0
            $<TARGET_FILE:eshkol-run> -r "${_eshkol_call_protocol}")
    add_test(NAME native_procedure_call_protocol_aot
        COMMAND sh -c "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/procedure_call_protocol_aot' '${_eshkol_call_protocol}' -L'${CMAKE_CURRENT_BINARY_DIR}' && '${CMAKE_CURRENT_BINARY_DIR}/procedure_call_protocol_aot'")
    set_tests_properties(native_procedure_call_protocol_jit native_procedure_call_protocol_aot PROPERTIES
        TIMEOUT 180 LABELS "regression"
        PASS_REGULAR_EXPRESSION "procedure call protocol PASS"
        FAIL_REGULAR_EXPRESSION "Unhandled exception|fatal signal")
endif()

# SW-205 / SW-226 on native: continuation escapes from parallel callbacks (JIT
# once, AOT 50 times) and map arity through the call protocol (JIT and AOT).
if(ESHKOL_BUILD_TESTS AND NOT WIN32 AND TARGET eshkol-run)
    set(_eshkol_par_cont "${CMAKE_CURRENT_SOURCE_DIR}/tests/vm_parity/corpus/parallel_continuation_escape.esk")
    set(_eshkol_map_arity "${CMAKE_CURRENT_SOURCE_DIR}/tests/vm_parity/corpus/map_arity_protocol.esk")
    add_test(NAME native_parallel_continuation_escape_jit
        COMMAND ${CMAKE_COMMAND} -E env ESHKOL_JIT_CACHE=0
            $<TARGET_FILE:eshkol-run> -r "${_eshkol_par_cont}")
    add_test(NAME native_parallel_continuation_escape_aot_repeat50
        COMMAND sh -c "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/parallel_continuation_escape_aot' '${_eshkol_par_cont}' -L'${CMAKE_CURRENT_BINARY_DIR}' || exit 1; i=0; while [ $i -lt 50 ]; do out=$('${CMAKE_CURRENT_BINARY_DIR}/parallel_continuation_escape_aot' 2>/dev/null) || { echo \"FAIL: run $i exit\"; exit 1; }; case \"$out\" in *'parallel continuation escape PASS'*) ;; *) echo \"FAIL: run $i\"; echo \"$out\"; exit 1;; esac; i=$((i+1)); done; echo 'PASS: 50 native continuation escape runs'")
    add_test(NAME native_map_arity_protocol_jit
        COMMAND ${CMAKE_COMMAND} -E env ESHKOL_JIT_CACHE=0
            $<TARGET_FILE:eshkol-run> -r "${_eshkol_map_arity}")
    add_test(NAME native_map_arity_protocol_aot
        COMMAND sh -c "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/map_arity_protocol_aot' '${_eshkol_map_arity}' -L'${CMAKE_CURRENT_BINARY_DIR}' && '${CMAKE_CURRENT_BINARY_DIR}/map_arity_protocol_aot'")
    set_tests_properties(native_parallel_continuation_escape_jit PROPERTIES
        TIMEOUT 180 LABELS "parallel;regression"
        PASS_REGULAR_EXPRESSION "parallel continuation escape PASS"
        FAIL_REGULAR_EXPRESSION "Unhandled exception|fatal signal")
    set_tests_properties(native_parallel_continuation_escape_aot_repeat50 PROPERTIES
        TIMEOUT 600 LABELS "parallel;regression"
        PASS_REGULAR_EXPRESSION "PASS: 50 native continuation escape runs"
        FAIL_REGULAR_EXPRESSION "FAIL:")
    set_tests_properties(native_map_arity_protocol_jit native_map_arity_protocol_aot PROPERTIES
        TIMEOUT 180 LABELS "regression"
        PASS_REGULAR_EXPRESSION "map arity protocol PASS"
        FAIL_REGULAR_EXPRESSION "Unhandled exception|fatal signal|verification failed")
endif()

# SW-241: variadic builtins passed as values are variadic procedures natively.
if(ESHKOL_BUILD_TESTS AND NOT WIN32 AND TARGET eshkol-run)
    set(_eshkol_variadic_values "${CMAKE_CURRENT_SOURCE_DIR}/tests/vm_parity/corpus/variadic_builtin_values.esk")
    add_test(NAME native_variadic_builtin_values_jit
        COMMAND ${CMAKE_COMMAND} -E env ESHKOL_JIT_CACHE=0
            $<TARGET_FILE:eshkol-run> -r "${_eshkol_variadic_values}")
    add_test(NAME native_variadic_builtin_values_aot
        COMMAND sh -c "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/variadic_builtin_values_aot' '${_eshkol_variadic_values}' -L'${CMAKE_CURRENT_BINARY_DIR}' && '${CMAKE_CURRENT_BINARY_DIR}/variadic_builtin_values_aot'")
    set_tests_properties(native_variadic_builtin_values_jit native_variadic_builtin_values_aot PROPERTIES
        TIMEOUT 180 LABELS "regression"
        PASS_REGULAR_EXPRESSION "variadic builtin values PASS"
        FAIL_REGULAR_EXPRESSION "Unhandled exception|fatal signal|verification failed")
endif()

# SW-248: gradient of a rest-parameter procedure on JIT, AOT and VM.
if(ESHKOL_BUILD_TESTS AND NOT WIN32 AND TARGET eshkol-run AND TARGET eshkol-vm-standalone-test)
    set(_eshkol_var_grad "${CMAKE_CURRENT_SOURCE_DIR}/tests/vm_parity/corpus/variadic_gradient_matrix.esk")
    add_test(NAME variadic_gradient_matrix_jit
        COMMAND ${CMAKE_COMMAND} -E env ESHKOL_JIT_CACHE=0
            $<TARGET_FILE:eshkol-run> -r "${_eshkol_var_grad}")
    add_test(NAME variadic_gradient_matrix_aot
        COMMAND sh -c "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/variadic_gradient_matrix_aot' '${_eshkol_var_grad}' -L'${CMAKE_CURRENT_BINARY_DIR}' && '${CMAKE_CURRENT_BINARY_DIR}/variadic_gradient_matrix_aot'")
    add_test(NAME variadic_gradient_matrix_vm
        COMMAND $<TARGET_FILE:eshkol-vm-standalone-test> "${_eshkol_var_grad}")
    set_tests_properties(variadic_gradient_matrix_jit variadic_gradient_matrix_aot variadic_gradient_matrix_vm PROPERTIES
        ENVIRONMENT "ESHKOL_VM_NO_DISASM=1"
        TIMEOUT 180 LABELS "ad;parity;regression"
        PASS_REGULAR_EXPRESSION "variadic gradient matrix PASS"
        FAIL_REGULAR_EXPRESSION "FAIL:|ERROR|Unhandled exception|fatal signal|verification failed")
endif()

# HoTT kernel (ADR-0043): the kernel-level driver and the four-route gate
# (kernel, JIT, AOT, bytecode VM) over tests/hott, positive and negative.
if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run AND NOT WIN32)
    add_executable(hott_kernel_driver
        tests/hott/hott_kernel_driver.cpp
        lib/types/cubical/interval.cpp
        lib/types/cubical/eval.cpp
        lib/types/cubical/conv.cpp
        lib/types/cubical/elab.cpp
        lib/types/cubical/decl.cpp)
    target_include_directories(hott_kernel_driver PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    target_compile_features(hott_kernel_driver PRIVATE cxx_std_20)
    add_test(NAME hott_gate
        COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_hott_gate.sh"
                "${CMAKE_CURRENT_BINARY_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}")
    set_tests_properties(hott_gate PROPERTIES TIMEOUT 1800
        LABELS "hott;types;parity"
        ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_JIT_CACHE=0"
        PASS_REGULAR_EXPRESSION "RESULT: PASS"
        FAIL_REGULAR_EXPRESSION "RESULT: FAIL")
endif()

include(cmake/AllocationHardeningTests.cmake)
include(cmake/QuantumCircuitTests.cmake)
include(cmake/NativeJitRegressionTests.cmake)

if(ESHKOL_BUILD_TESTS AND Python3_Interpreter_FOUND AND TARGET eshkol-run)
    set(_program_entry_vm_args)
    if(TARGET eshkol-vm-standalone-test)
        list(APPEND _program_entry_vm_args --vm-runner $<TARGET_FILE:eshkol-vm-standalone-test>)
    endif()
    add_test(NAME program_entry_diagnostics
        COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/test_program_entry_diagnostics.py
            --runner $<TARGET_FILE:eshkol-run> ${_program_entry_vm_args})
    set_tests_properties(program_entry_diagnostics PROPERTIES
        LABELS "compiler;repl;regression" TIMEOUT 300)
endif()

if(ESHKOL_BUILD_TESTS AND ESHKOL_ENABLE_EXPERIMENTAL_ESKM_V2 AND UNIX)
    # These hosted fault-injection tests use POSIX environment and GNU linker wrapping.
    add_executable(eskm_v2_backend_test tests/core/eskm_v2_backend_test.c lib/core/eskm_v2_preflight.c)
    target_compile_options(eskm_v2_backend_test PRIVATE -UNDEBUG)
    add_test(NAME eskm_v2_backend_test COMMAND eskm_v2_backend_test)
    foreach(test IN ITEMS eskm_v2_runtime_test eskm_v2_vm_allocation_test)
        if(test STREQUAL "eskm_v2_runtime_test")
            add_executable(${test} tests/core/eskm_v2_runtime_test.cpp)
            target_compile_features(${test} PRIVATE cxx_std_20)
        else()
            add_executable(${test} tests/backend/eskm_v2_vm_allocation_test.c)
            eshkol_apply_vm_limit_definitions(${test})
        endif()
        target_compile_options(${test} PRIVATE -UNDEBUG)
        target_include_directories(${test} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/inc ${CMAKE_CURRENT_BINARY_DIR}/generated)
        eshkol_target_llvm_includes(${test})
        target_link_directories(${test} PRIVATE ${LLVM_LIBRARY_DIRS})
        target_link_libraries(${test} PRIVATE eshkol-static ${ESHKOL_EXTRA_LINK_LIBS} ${LLVM_LIBS_LIST} ${LLVM_SYSTEM_LIBS_LIST})
    endforeach()
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        target_compile_definitions(eskm_v2_runtime_test PRIVATE ESKM_V2_MALLOC_INJECTION=1)
        target_link_options(eskm_v2_runtime_test PRIVATE -Wl,--wrap=malloc)
    endif()
    add_test(NAME eskm_v2_runtime_test COMMAND eskm_v2_runtime_test
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/core/fixtures/eskm-v2/annotations-scalar.eskm)
    add_test(NAME eskm_v2_vm_allocation_test COMMAND eskm_v2_vm_allocation_test)
endif()

if(ESHKOL_BUILD_TESTS AND ESHKOL_ENABLE_EXPERIMENTAL_ESKM_V2 AND UNIX AND ESHKOL_PYTHON3_EXECUTABLE)
    add_test(NAME eskm_v2_engine_parity_test
        COMMAND ${ESHKOL_PYTHON3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_eskm_v2_engine_parity.py
            $<TARGET_FILE:eshkol-run> $<TARGET_FILE:eshkol-vm-standalone-test> --self-test)
    set_tests_properties(eskm_v2_engine_parity_test PROPERTIES TIMEOUT 180)
endif()

# Focused library acceptance: source-tree imports and both native modes.
if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run)
    add_test(NAME exact_foundations_local_stdlib
        COMMAND ${CMAKE_COMMAND}
            "-DESHKOL_LINK_DIR=${CMAKE_CURRENT_BINARY_DIR}"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/require_local_stdlib.cmake")
    set_tests_properties(exact_foundations_local_stdlib PROPERTIES
        FIXTURES_SETUP exact_foundations_local_stdlib)

    add_test(NAME exact_affine_jit COMMAND $<TARGET_FILE:eshkol-run> -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/exact_affine_test.esk" "-L${CMAKE_CURRENT_BINARY_DIR}")
    add_test(NAME exact_affine_aot COMMAND ${CMAKE_COMMAND}
        "-DESHKOL_RUN=$<TARGET_FILE:eshkol-run>"
        "-DESHKOL_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/exact_affine_test.esk"
        "-DESHKOL_BINARY=${CMAKE_CURRENT_BINARY_DIR}/exact_affine_aot${CMAKE_EXECUTABLE_SUFFIX}"
        "-DESHKOL_LINK_DIR=${CMAKE_CURRENT_BINARY_DIR}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_stdlib_aot.cmake")
    set_tests_properties(exact_affine_jit exact_affine_aot PROPERTIES TIMEOUT 900
        ENVIRONMENT "${STDLIB_CODEGEN_ENV};ESHKOL_LIB_DIR=${CMAKE_CURRENT_BINARY_DIR};ESHKOL_JIT_CACHE=0"
        FIXTURES_REQUIRED exact_foundations_local_stdlib
        PASS_REGULAR_EXPRESSION "PASS: exact_affine_test"
        FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|LLVM module verification failed|fatal signal")

# Source-tree native acceptance for the signed-curvature module.
    # core.curvature (ADR-0018) on both native modes, through the shared core.
    add_test(NAME signed_curvature_jit COMMAND $<TARGET_FILE:eshkol-run> -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/geometry/signed_curvature_test.esk" "-L${CMAKE_CURRENT_BINARY_DIR}")
    add_test(NAME signed_curvature_aot COMMAND ${CMAKE_COMMAND}
        "-DESHKOL_RUN=$<TARGET_FILE:eshkol-run>"
        "-DESHKOL_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/tests/geometry/signed_curvature_test.esk"
        "-DESHKOL_VERDICT=ALL PASS"
        "-DESHKOL_BINARY=${CMAKE_CURRENT_BINARY_DIR}/signed_curvature_aot${CMAKE_EXECUTABLE_SUFFIX}"
        "-DESHKOL_LINK_DIR=${CMAKE_CURRENT_BINARY_DIR}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_stdlib_aot.cmake")
    set_tests_properties(signed_curvature_jit signed_curvature_aot PROPERTIES TIMEOUT 900
        ENVIRONMENT "${STDLIB_CODEGEN_ENV};ESHKOL_LIB_DIR=${CMAKE_CURRENT_BINARY_DIR};ESHKOL_JIT_CACHE=0"
        FIXTURES_REQUIRED exact_foundations_local_stdlib
        PASS_REGULAR_EXPRESSION "PASS: signed_curvature_test"
        FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|LLVM module verification failed|fatal signal")

    # core.manifold.atlas: atlases as gluing data (ADR-0018 amendment, charts
    # as gluing data) on core.sheaf; cross-checks the sphere and space-form
    # atlases against core.manifold and core.curvature, so it runs beside them.
    add_test(NAME manifold_atlas_jit COMMAND $<TARGET_FILE:eshkol-run> -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/manifold/manifold_atlas_test.esk" "-L${CMAKE_CURRENT_BINARY_DIR}")
    add_test(NAME manifold_atlas_aot COMMAND ${CMAKE_COMMAND}
        "-DESHKOL_RUN=$<TARGET_FILE:eshkol-run>"
        "-DESHKOL_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/tests/manifold/manifold_atlas_test.esk"
        "-DESHKOL_BINARY=${CMAKE_CURRENT_BINARY_DIR}/manifold_atlas_aot${CMAKE_EXECUTABLE_SUFFIX}"
        "-DESHKOL_LINK_DIR=${CMAKE_CURRENT_BINARY_DIR}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_stdlib_aot.cmake")
    set_tests_properties(manifold_atlas_jit manifold_atlas_aot PROPERTIES TIMEOUT 900
        ENVIRONMENT "${STDLIB_CODEGEN_ENV};ESHKOL_LIB_DIR=${CMAKE_CURRENT_BINARY_DIR};ESHKOL_JIT_CACHE=0"
        FIXTURES_REQUIRED exact_foundations_local_stdlib
        PASS_REGULAR_EXPRESSION "PASS: manifold_atlas_test"
        FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|error:|Unhandled exception|LLVM module verification failed|fatal signal")

    add_test(NAME exact_psd_jit COMMAND $<TARGET_FILE:eshkol-run> -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/exact_psd_test.esk" "-L${CMAKE_CURRENT_BINARY_DIR}")
    add_test(NAME exact_psd_aot COMMAND ${CMAKE_COMMAND}
        "-DESHKOL_RUN=$<TARGET_FILE:eshkol-run>"
        "-DESHKOL_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/exact_psd_test.esk"
        "-DESHKOL_BINARY=${CMAKE_CURRENT_BINARY_DIR}/exact_psd_aot${CMAKE_EXECUTABLE_SUFFIX}"
        "-DESHKOL_LINK_DIR=${CMAKE_CURRENT_BINARY_DIR}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_stdlib_aot.cmake")
    set_tests_properties(exact_psd_jit exact_psd_aot PROPERTIES TIMEOUT 900
        ENVIRONMENT "${STDLIB_CODEGEN_ENV};ESHKOL_LIB_DIR=${CMAKE_CURRENT_BINARY_DIR};ESHKOL_JIT_CACHE=0"
        FIXTURES_REQUIRED exact_foundations_local_stdlib
        PASS_REGULAR_EXPRESSION "PASS: exact_psd_test"
        FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|LLVM module verification failed|fatal signal")

    # ADR-0058: the exact tensor element type (construction, exact kernels,
    # contagion, refusals, lib/math.esk exact seeds, NS mechanization steps),
    # cross-checked against core.exact_linalg under JIT and AOT.
    add_test(NAME exact_tensor_jit COMMAND $<TARGET_FILE:eshkol-run> -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/exact_tensor_test.esk" "-L${CMAKE_CURRENT_BINARY_DIR}")
    add_test(NAME exact_tensor_aot COMMAND ${CMAKE_COMMAND}
        "-DESHKOL_RUN=$<TARGET_FILE:eshkol-run>"
        "-DESHKOL_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/exact_tensor_test.esk"
        "-DESHKOL_BINARY=${CMAKE_CURRENT_BINARY_DIR}/exact_tensor_aot${CMAKE_EXECUTABLE_SUFFIX}"
        "-DESHKOL_LINK_DIR=${CMAKE_CURRENT_BINARY_DIR}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_stdlib_aot.cmake")
    set_tests_properties(exact_tensor_jit exact_tensor_aot PROPERTIES TIMEOUT 900
        ENVIRONMENT "${STDLIB_CODEGEN_ENV};ESHKOL_LIB_DIR=${CMAKE_CURRENT_BINARY_DIR};ESHKOL_JIT_CACHE=0"
        FIXTURES_REQUIRED exact_foundations_local_stdlib
        PASS_REGULAR_EXPRESSION "PASS: exact_tensor_test"
        FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|LLVM module verification failed|fatal signal")

    add_test(NAME tensor_snapshot_jit COMMAND $<TARGET_FILE:eshkol-run> -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/tensor_snapshot_test.esk" "-L${CMAKE_CURRENT_BINARY_DIR}")
    add_test(NAME tensor_snapshot_aot COMMAND ${CMAKE_COMMAND}
        "-DESHKOL_RUN=$<TARGET_FILE:eshkol-run>"
        "-DESHKOL_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/tensor_snapshot_test.esk"
        "-DESHKOL_BINARY=${CMAKE_CURRENT_BINARY_DIR}/tensor_snapshot_aot${CMAKE_EXECUTABLE_SUFFIX}"
        "-DESHKOL_LINK_DIR=${CMAKE_CURRENT_BINARY_DIR}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_stdlib_aot.cmake")
    set_tests_properties(tensor_snapshot_jit tensor_snapshot_aot PROPERTIES TIMEOUT 900
        ENVIRONMENT "${STDLIB_CODEGEN_ENV};ESHKOL_LIB_DIR=${CMAKE_CURRENT_BINARY_DIR};ESHKOL_JIT_CACHE=0"
        FIXTURES_REQUIRED exact_foundations_local_stdlib
        PASS_REGULAR_EXPRESSION "PASS: tensor_snapshot_test"
        FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|LLVM module verification failed|fatal signal")

    add_test(NAME polynomial_exact_jit COMMAND $<TARGET_FILE:eshkol-run> -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/polynomial_exact_test.esk" "-L${CMAKE_CURRENT_BINARY_DIR}")
    add_test(NAME polynomial_exact_aot COMMAND ${CMAKE_COMMAND}
        "-DESHKOL_RUN=$<TARGET_FILE:eshkol-run>"
        "-DESHKOL_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/polynomial_exact_test.esk"
        "-DESHKOL_BINARY=${CMAKE_CURRENT_BINARY_DIR}/polynomial_exact_aot${CMAKE_EXECUTABLE_SUFFIX}"
        "-DESHKOL_LINK_DIR=${CMAKE_CURRENT_BINARY_DIR}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_stdlib_aot.cmake")
    add_test(NAME algebraic_field_jit COMMAND $<TARGET_FILE:eshkol-run> -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/algebraic_field_test.esk" "-L${CMAKE_CURRENT_BINARY_DIR}")
    add_test(NAME algebraic_field_aot COMMAND ${CMAKE_COMMAND}
        "-DESHKOL_RUN=$<TARGET_FILE:eshkol-run>"
        "-DESHKOL_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/algebraic_field_test.esk"
        "-DESHKOL_BINARY=${CMAKE_CURRENT_BINARY_DIR}/algebraic_field_aot${CMAKE_EXECUTABLE_SUFFIX}"
        "-DESHKOL_LINK_DIR=${CMAKE_CURRENT_BINARY_DIR}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_stdlib_aot.cmake")
    set_tests_properties(polynomial_exact_jit polynomial_exact_aot PROPERTIES TIMEOUT 900
        ENVIRONMENT "${STDLIB_CODEGEN_ENV};ESHKOL_LIB_DIR=${CMAKE_CURRENT_BINARY_DIR};ESHKOL_JIT_CACHE=0"
        FIXTURES_REQUIRED exact_foundations_local_stdlib
        PASS_REGULAR_EXPRESSION "PASS: polynomial_exact_test"
        FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|LLVM module verification failed|fatal signal")
    set_tests_properties(algebraic_field_jit algebraic_field_aot PROPERTIES TIMEOUT 900
        ENVIRONMENT "${STDLIB_CODEGEN_ENV};ESHKOL_LIB_DIR=${CMAKE_CURRENT_BINARY_DIR};ESHKOL_JIT_CACHE=0"
        FIXTURES_REQUIRED exact_foundations_local_stdlib
        PASS_REGULAR_EXPRESSION "PASS: algebraic_field_test"
        FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|LLVM module verification failed|fatal signal")

    # core.symbolic: the Q suite and the coefficient-field / norm /
    # polynomial-valued-dual suite, each under JIT and AOT.
    foreach(_sym_suite symbolic symbolic_fields)
        add_test(NAME ${_sym_suite}_jit COMMAND $<TARGET_FILE:eshkol-run> -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/${_sym_suite}_test.esk" "-L${CMAKE_CURRENT_BINARY_DIR}")
        add_test(NAME ${_sym_suite}_aot COMMAND ${CMAKE_COMMAND}
            "-DESHKOL_RUN=$<TARGET_FILE:eshkol-run>"
            "-DESHKOL_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/${_sym_suite}_test.esk"
            "-DESHKOL_BINARY=${CMAKE_CURRENT_BINARY_DIR}/${_sym_suite}_aot${CMAKE_EXECUTABLE_SUFFIX}"
            "-DESHKOL_LINK_DIR=${CMAKE_CURRENT_BINARY_DIR}"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_stdlib_aot.cmake")
        set(_sym_suite_tests ${_sym_suite}_jit ${_sym_suite}_aot)
        if(TARGET eshkol-vm-standalone-test)
            add_test(NAME ${_sym_suite}_vm COMMAND ${CMAKE_COMMAND}
                "-DESHKOL_RUN=$<TARGET_FILE:eshkol-run>"
                "-DESHKOL_VM=$<TARGET_FILE:eshkol-vm-standalone-test>"
                "-DESHKOL_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/${_sym_suite}_test.esk"
                "-DESHKOL_BINARY=${CMAKE_CURRENT_BINARY_DIR}/${_sym_suite}_vm.eskb"
                "-DESHKOL_LINK_DIR=${CMAKE_CURRENT_BINARY_DIR}"
                -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_stdlib_aot.cmake")
            list(APPEND _sym_suite_tests ${_sym_suite}_vm)
        endif()
        set_tests_properties(${_sym_suite_tests} PROPERTIES TIMEOUT 900
            ENVIRONMENT "${STDLIB_CODEGEN_ENV};ESHKOL_LIB_DIR=${CMAKE_CURRENT_BINARY_DIR};ESHKOL_JIT_CACHE=0"
            FIXTURES_REQUIRED exact_foundations_local_stdlib
            PASS_REGULAR_EXPRESSION "Failed: 0"
            FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|LLVM module verification failed|fatal signal")
    endforeach()

    # SymPy differential oracle on the exact-AD surface (JIT + AOT). SKIPs
    # (77) with the reason when no interpreter can import SymPy; point
    # ESHKOL_SYMPY_PYTHON at one that can.
    find_package(Python3 COMPONENTS Interpreter QUIET)
    if(Python3_Interpreter_FOUND)
        add_test(NAME sympy_exact_ad_oracle
            COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/scripts/sympy_exact_ad_oracle.py"
                --eshkol-run $<TARGET_FILE:eshkol-run>
                --lib-dir "${CMAKE_CURRENT_BINARY_DIR}"
                --trace-dir "${CMAKE_CURRENT_BINARY_DIR}/icc_traces"
                --work-dir "${CMAKE_CURRENT_BINARY_DIR}/sympy-oracle-work")
        set_tests_properties(sympy_exact_ad_oracle PROPERTIES TIMEOUT 1800
            ENVIRONMENT "${STDLIB_CODEGEN_ENV};ESHKOL_LIB_DIR=${CMAKE_CURRENT_BINARY_DIR}"
            FIXTURES_REQUIRED exact_foundations_local_stdlib
            SKIP_RETURN_CODE 77
            LABELS "oracle;ad;sympy")
    endif()

    add_test(NAME dbsp_circuit_jit COMMAND $<TARGET_FILE:eshkol-run> -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/dbsp_circuit_test.esk" "-L${CMAKE_CURRENT_BINARY_DIR}")
    add_test(NAME dbsp_circuit_aot COMMAND ${CMAKE_COMMAND}
        "-DESHKOL_RUN=$<TARGET_FILE:eshkol-run>"
        "-DESHKOL_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/dbsp_circuit_test.esk"
        "-DESHKOL_BINARY=${CMAKE_CURRENT_BINARY_DIR}/dbsp_circuit_aot${CMAKE_EXECUTABLE_SUFFIX}"
        "-DESHKOL_LINK_DIR=${CMAKE_CURRENT_BINARY_DIR}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_stdlib_aot.cmake")
    set_tests_properties(dbsp_circuit_jit dbsp_circuit_aot PROPERTIES TIMEOUT 900
        ENVIRONMENT "${STDLIB_CODEGEN_ENV};ESHKOL_LIB_DIR=${CMAKE_CURRENT_BINARY_DIR};ESHKOL_JIT_CACHE=0"
        FIXTURES_REQUIRED exact_foundations_local_stdlib
        PASS_REGULAR_EXPRESSION "PASS: dbsp_circuit_test"
        FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|LLVM module verification failed|fatal signal")

    # Wave 3 weighted ordered index: exact batch oracle in native JIT and AOT.
    add_test(NAME dbsp_ordered_jit COMMAND $<TARGET_FILE:eshkol-run> -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/dbsp_ordered_test.esk" "-L${CMAKE_CURRENT_BINARY_DIR}")
    add_test(NAME dbsp_ordered_aot COMMAND ${CMAKE_COMMAND}
        "-DESHKOL_RUN=$<TARGET_FILE:eshkol-run>"
        "-DESHKOL_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/dbsp_ordered_test.esk"
        "-DESHKOL_BINARY=${CMAKE_CURRENT_BINARY_DIR}/dbsp_ordered_aot${CMAKE_EXECUTABLE_SUFFIX}"
        "-DESHKOL_LINK_DIR=${CMAKE_CURRENT_BINARY_DIR}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_stdlib_aot.cmake")
    set_tests_properties(dbsp_ordered_jit dbsp_ordered_aot PROPERTIES TIMEOUT 900
        ENVIRONMENT "${STDLIB_CODEGEN_ENV};ESHKOL_LIB_DIR=${CMAKE_CURRENT_BINARY_DIR};ESHKOL_JIT_CACHE=0"
        FIXTURES_REQUIRED exact_foundations_local_stdlib
        PASS_REGULAR_EXPRESSION "RESULT: PASS"
        FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|LLVM module verification failed|fatal signal")

    # Event-time admission and direct-filter oracle in native JIT and AOT.
    add_test(NAME dbsp_window_jit COMMAND $<TARGET_FILE:eshkol-run> -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/dbsp_window_test.esk" "-L${CMAKE_CURRENT_BINARY_DIR}")
    add_test(NAME dbsp_window_aot COMMAND ${CMAKE_COMMAND}
        "-DESHKOL_RUN=$<TARGET_FILE:eshkol-run>"
        "-DESHKOL_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/dbsp_window_test.esk"
        "-DESHKOL_BINARY=${CMAKE_CURRENT_BINARY_DIR}/dbsp_window_aot${CMAKE_EXECUTABLE_SUFFIX}"
        "-DESHKOL_LINK_DIR=${CMAKE_CURRENT_BINARY_DIR}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_stdlib_aot.cmake")
    set_tests_properties(dbsp_window_jit dbsp_window_aot PROPERTIES TIMEOUT 900
        ENVIRONMENT "${STDLIB_CODEGEN_ENV};ESHKOL_LIB_DIR=${CMAKE_CURRENT_BINARY_DIR};ESHKOL_JIT_CACHE=0"
        FIXTURES_REQUIRED exact_foundations_local_stdlib
        PASS_REGULAR_EXPRESSION "RESULT: PASS"
        FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|LLVM module verification failed|fatal signal")

    add_test(NAME dbsp_checkpoint_jit COMMAND $<TARGET_FILE:eshkol-run> -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/dbsp_checkpoint_test.esk" "-L${CMAKE_CURRENT_BINARY_DIR}")
    add_test(NAME dbsp_checkpoint_aot COMMAND ${CMAKE_COMMAND}
        "-DESHKOL_RUN=$<TARGET_FILE:eshkol-run>"
        "-DESHKOL_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/dbsp_checkpoint_test.esk"
        "-DESHKOL_BINARY=${CMAKE_CURRENT_BINARY_DIR}/dbsp_checkpoint_aot${CMAKE_EXECUTABLE_SUFFIX}"
        "-DESHKOL_LINK_DIR=${CMAKE_CURRENT_BINARY_DIR}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_stdlib_aot.cmake")
    set_tests_properties(dbsp_checkpoint_jit dbsp_checkpoint_aot PROPERTIES TIMEOUT 900
        ENVIRONMENT "${STDLIB_CODEGEN_ENV};ESHKOL_LIB_DIR=${CMAKE_CURRENT_BINARY_DIR};ESHKOL_JIT_CACHE=0"
        FIXTURES_REQUIRED exact_foundations_local_stdlib
        PASS_REGULAR_EXPRESSION "PASS: dbsp_checkpoint_test"
        FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|LLVM module verification failed|fatal signal")
    if(Python3_Interpreter_FOUND AND NOT WIN32)
        add_test(NAME dbsp_checkpoint_process COMMAND ${CMAKE_COMMAND}
            "-DESHKOL_RUN=$<TARGET_FILE:eshkol-run>"
            "-DESHKOL_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/dbsp_checkpoint_test.esk"
            "-DESHKOL_BINARY=${CMAKE_CURRENT_BINARY_DIR}/dbsp_checkpoint_process${CMAKE_EXECUTABLE_SUFFIX}"
            "-DESHKOL_LINK_DIR=${CMAKE_CURRENT_BINARY_DIR}"
            "-DESHKOL_PYTHON=${Python3_EXECUTABLE}"
            "-DESHKOL_HARNESS=${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/test_dbsp_checkpoint_process.py"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_dbsp_checkpoint_process.cmake")
        set_tests_properties(dbsp_checkpoint_process PROPERTIES TIMEOUT 2400
            ENVIRONMENT "${STDLIB_CODEGEN_ENV};ESHKOL_LIB_DIR=${CMAKE_CURRENT_BINARY_DIR}"
            PASS_REGULAR_EXPRESSION "\"process_runs\": 28"
            FAIL_REGULAR_EXPRESSION "Traceback|AssertionError")
    endif()
endif()

# Event-time window acceptance also executes on the direct VM backend.
if(ESHKOL_BUILD_TESTS AND TARGET eshkol-vm-standalone-test)
    add_test(NAME dbsp_window_vm
        COMMAND $<TARGET_FILE:eshkol-vm-standalone-test>
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/dbsp_window_test.esk")
    set_tests_properties(dbsp_window_vm PROPERTIES TIMEOUT 900 LABELS "dbsp;vm;parity"
        ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_LIB_DIR=${CMAKE_CURRENT_BINARY_DIR};ESHKOL_JIT_CACHE=0"
        PASS_REGULAR_EXPRESSION "RESULT: PASS"
        FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|Unhandled exception|fatal signal")
endif()

# The ordered-index acceptance also executes on the direct VM backend.
if(ESHKOL_BUILD_TESTS AND TARGET eshkol-vm-standalone-test)
    add_test(NAME dbsp_ordered_vm
        COMMAND $<TARGET_FILE:eshkol-vm-standalone-test>
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/dbsp_ordered_test.esk")
    set_tests_properties(dbsp_ordered_vm PROPERTIES TIMEOUT 900 LABELS "dbsp;vm;parity"
        ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_LIB_DIR=${CMAKE_CURRENT_BINARY_DIR};ESHKOL_JIT_CACHE=0"
        PASS_REGULAR_EXPRESSION "RESULT: PASS"
        FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|Unhandled exception|fatal signal")
endif()

if(ESHKOL_BUILD_TESTS AND Python3_EXECUTABLE AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/architecture/iterator_end_comparison_test.py")
    add_test(
        NAME iterator_end_comparison
        COMMAND ${Python3_EXECUTABLE}
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/architecture/iterator_end_comparison_test.py"
                "${CMAKE_CURRENT_SOURCE_DIR}")
    set_tests_properties(iterator_end_comparison PROPERTIES
        TIMEOUT 120
        PASS_REGULAR_EXPRESSION "PASS: every iterator"
        FAIL_REGULAR_EXPRESSION "FAIL:")
endif()

if(ESHKOL_BUILD_TESTS AND UNIX AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/architecture/v14_connection_gate_status_test.sh")
    add_test(NAME v14_connection_gate_status_test
        COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/tests/architecture/v14_connection_gate_status_test.sh")
    set_tests_properties(v14_connection_gate_status_test PROPERTIES TIMEOUT 30)
endif()

if(ESHKOL_BUILD_TESTS AND UNIX AND Python3_Interpreter_FOUND AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/architecture/test_timeout_cancellation_test.sh")
    add_test(NAME test_timeout_cancellation_test
        COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/tests/architecture/test_timeout_cancellation_test.sh")
    set_tests_properties(test_timeout_cancellation_test PROPERTIES TIMEOUT 30)
endif()

# Certified native solve pullback acceptance (primal and transpose are checked independently).
if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run)
    add_test(NAME certified_solve_pullback_jit COMMAND $<TARGET_FILE:eshkol-run> -r
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/certified_solve_pullback_test.esk" "-L${CMAKE_CURRENT_BINARY_DIR}")
    add_test(NAME certified_solve_pullback_aot COMMAND ${CMAKE_COMMAND}
        "-DESHKOL_RUN=$<TARGET_FILE:eshkol-run>"
        "-DESHKOL_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/certified_solve_pullback_test.esk"
        "-DESHKOL_BINARY=${CMAKE_CURRENT_BINARY_DIR}/certified_solve_pullback_aot${CMAKE_EXECUTABLE_SUFFIX}"
        "-DESHKOL_LINK_DIR=${CMAKE_CURRENT_BINARY_DIR}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_stdlib_aot.cmake")
    set_tests_properties(certified_solve_pullback_jit certified_solve_pullback_aot PROPERTIES TIMEOUT 900
        ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_JIT_CACHE=0"
        PASS_REGULAR_EXPRESSION "RESULT: PASS"
        FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|LLVM module verification failed|fatal signal")
endif()
if(ESHKOL_BUILD_TESTS AND TARGET eshkol-vm-standalone-test)
    add_test(NAME certified_solve_pullback_vm
        COMMAND $<TARGET_FILE:eshkol-vm-standalone-test>
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/certified_solve_pullback_test.esk")
    set_tests_properties(certified_solve_pullback_vm PROPERTIES TIMEOUT 900 LABELS "math;vm;parity"
        ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_LIB_DIR=${CMAKE_CURRENT_BINARY_DIR};ESHKOL_JIT_CACHE=0"
        PASS_REGULAR_EXPRESSION "RESULT: PASS"
        FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|Unhandled exception|fatal signal")
endif()

# Keyed aggregates and fixed-parameter AD consumers use the same strict driver.
if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run)
    function(eshkol_add_dbsp_acceptance name source verdict)
        add_test(NAME ${name}_jit COMMAND $<TARGET_FILE:eshkol-run> -r
            "${CMAKE_CURRENT_SOURCE_DIR}/${source}" "-L${CMAKE_CURRENT_BINARY_DIR}")
        add_test(NAME ${name}_aot COMMAND ${CMAKE_COMMAND}
            "-DESHKOL_RUN=$<TARGET_FILE:eshkol-run>"
            "-DESHKOL_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/${source}"
            "-DESHKOL_BINARY=${CMAKE_CURRENT_BINARY_DIR}/${name}_aot${CMAKE_EXECUTABLE_SUFFIX}"
            "-DESHKOL_LINK_DIR=${CMAKE_CURRENT_BINARY_DIR}"
            "-DESHKOL_VERDICT=${verdict}"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_stdlib_aot.cmake")
        set_tests_properties(${name}_jit ${name}_aot PROPERTIES TIMEOUT 900
            ENVIRONMENT "${STDLIB_CODEGEN_ENV};ESHKOL_JIT_CACHE=0"
            PASS_REGULAR_EXPRESSION "RESULT: ${verdict}"
            FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|LLVM module verification failed|fatal signal")
    endfunction()
    eshkol_add_dbsp_acceptance(dbsp_aggregate "tests/stdlib/dbsp_aggregate_test.esk" "PASS")
    eshkol_add_dbsp_acceptance(dbsp_ad "tests/stdlib/dbsp_ad_test.esk" "PASS")
    eshkol_add_dbsp_acceptance(tensor_circuit "tests/stdlib/tensor_circuit_test.esk" "PASS")
    add_test(NAME tensor_circuit_planner_jit COMMAND $<TARGET_FILE:eshkol-run> -r
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/tensor_circuit_planner_test.esk" "-L${CMAKE_CURRENT_BINARY_DIR}")
    add_test(NAME tensor_circuit_planner_aot COMMAND ${CMAKE_COMMAND}
        "-DESHKOL_RUN=$<TARGET_FILE:eshkol-run>"
        "-DESHKOL_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/tensor_circuit_planner_test.esk"
        "-DESHKOL_BINARY=${CMAKE_CURRENT_BINARY_DIR}/tensor_circuit_planner_aot${CMAKE_EXECUTABLE_SUFFIX}"
        "-DESHKOL_LINK_DIR=${CMAKE_CURRENT_BINARY_DIR}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_stdlib_aot.cmake")
    set_tests_properties(tensor_circuit_planner_jit tensor_circuit_planner_aot PROPERTIES TIMEOUT 900
        ENVIRONMENT "${STDLIB_CODEGEN_ENV};ESHKOL_LIB_DIR=${CMAKE_CURRENT_BINARY_DIR};ESHKOL_JIT_CACHE=0"
        PASS_REGULAR_EXPRESSION "RESULT: PASS"
        FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|LLVM module verification failed|fatal signal")
    add_test(NAME tensor_circuit_reverse_jit COMMAND $<TARGET_FILE:eshkol-run> -r
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/tensor_circuit_reverse_test.esk" "-L${CMAKE_CURRENT_BINARY_DIR}")
    add_test(NAME tensor_circuit_reverse_aot COMMAND ${CMAKE_COMMAND}
        "-DESHKOL_RUN=$<TARGET_FILE:eshkol-run>"
        "-DESHKOL_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/tensor_circuit_reverse_test.esk"
        "-DESHKOL_BINARY=${CMAKE_CURRENT_BINARY_DIR}/tensor_circuit_reverse_aot${CMAKE_EXECUTABLE_SUFFIX}"
        "-DESHKOL_LINK_DIR=${CMAKE_CURRENT_BINARY_DIR}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_stdlib_aot.cmake")
    set_tests_properties(tensor_circuit_reverse_jit tensor_circuit_reverse_aot PROPERTIES TIMEOUT 900
        ENVIRONMENT "${STDLIB_CODEGEN_ENV};ESHKOL_LIB_DIR=${CMAKE_CURRENT_BINARY_DIR};ESHKOL_JIT_CACHE=0"
        PASS_REGULAR_EXPRESSION "RESULT: PASS"
        FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|LLVM module verification failed|fatal signal")
    eshkol_add_dbsp_acceptance(streaming_least_squares "examples/streaming_least_squares.esk" "ALL PASS")
endif()

if(ESHKOL_BUILD_TESTS AND TARGET eshkol-vm-standalone-test)
    add_test(NAME tensor_circuit_reverse_vm
        COMMAND $<TARGET_FILE:eshkol-vm-standalone-test>
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/tensor_circuit_reverse_test.esk")
    set_tests_properties(tensor_circuit_reverse_vm PROPERTIES TIMEOUT 900 LABELS "dbsp;ad;vm;parity"
        ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_LIB_DIR=${CMAKE_CURRENT_BINARY_DIR};ESHKOL_JIT_CACHE=0"
        PASS_REGULAR_EXPRESSION "RESULT: PASS"
        FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|Unhandled exception|fatal signal")
endif()

if(ESHKOL_BUILD_TESTS AND TARGET eshkol-vm-standalone-test)
    add_test(NAME tensor_circuit_planner_vm
        COMMAND $<TARGET_FILE:eshkol-vm-standalone-test>
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/tensor_circuit_planner_test.esk")
    set_tests_properties(tensor_circuit_planner_vm PROPERTIES TIMEOUT 900 LABELS "dbsp;vm;parity"
        ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_LIB_DIR=${CMAKE_CURRENT_BINARY_DIR};ESHKOL_JIT_CACHE=0"
        PASS_REGULAR_EXPRESSION "RESULT: PASS"
        FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|Unhandled exception|fatal signal")
endif()

# Exact field-valued AD uses the shared strict library AOT driver.
if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run)
    function(eshkol_add_algebraic_ad_acceptance name source)
        add_test(NAME ${name}_jit COMMAND $<TARGET_FILE:eshkol-run> -r
            "${CMAKE_CURRENT_SOURCE_DIR}/${source}" "-L${CMAKE_CURRENT_BINARY_DIR}")
        add_test(NAME ${name}_aot COMMAND ${CMAKE_COMMAND}
            "-DESHKOL_RUN=$<TARGET_FILE:eshkol-run>"
            "-DESHKOL_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/${source}"
            "-DESHKOL_BINARY=${CMAKE_CURRENT_BINARY_DIR}/${name}_aot${CMAKE_EXECUTABLE_SUFFIX}"
            "-DESHKOL_LINK_DIR=${CMAKE_CURRENT_BINARY_DIR}"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_stdlib_aot.cmake")
        set_tests_properties(${name}_jit ${name}_aot PROPERTIES TIMEOUT 900
            ENVIRONMENT "${STDLIB_CODEGEN_ENV};ESHKOL_JIT_CACHE=0"
            PASS_REGULAR_EXPRESSION "RESULT: PASS"
            FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|LLVM module verification failed|fatal signal")
    endfunction()
    eshkol_add_algebraic_ad_acceptance(algebraic_ad "tests/stdlib/algebraic_ad_test.esk")
    eshkol_add_algebraic_ad_acceptance(algebraic_ad_example "examples/algebraic_ad.esk")
endif()

# Composed fields and explicit nested scopes share the exact AD acceptance driver.
if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run)
    eshkol_add_algebraic_ad_acceptance(algebraic_compositum "tests/stdlib/algebraic_compositum_test.esk")
    eshkol_add_algebraic_ad_acceptance(algebraic_ad_nested "tests/stdlib/algebraic_ad_nested_test.esk")
    eshkol_add_algebraic_ad_acceptance(nested_algebraic_fields "examples/nested_algebraic_fields.esk")
endif()

if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run)
    eshkol_add_algebraic_ad_acceptance(algebraic_linalg "tests/stdlib/algebraic_linalg_test.esk")
endif()

if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run)
    eshkol_add_algebraic_ad_acceptance(algebraic_spectral "tests/stdlib/algebraic_spectral_test.esk")
    eshkol_add_algebraic_ad_acceptance(algebraic_spectral_example "examples/algebraic_spectral.esk")
endif()

# Exact invariant-subspace differentiation runs through native JIT, AOT and the actual VM.
if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run)
    eshkol_add_algebraic_ad_acceptance(algebraic_subspace "tests/stdlib/algebraic_subspace_test.esk")
endif()
if(ESHKOL_BUILD_TESTS AND TARGET eshkol-vm-standalone-test)
    add_test(NAME algebraic_subspace_vm
        COMMAND $<TARGET_FILE:eshkol-vm-standalone-test>
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/algebraic_subspace_test.esk")
    set_tests_properties(algebraic_subspace_vm PROPERTIES
        TIMEOUT 900 LABELS "ad;vm;parity"
        ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_LIB_DIR=${CMAKE_CURRENT_BINARY_DIR};ESHKOL_JIT_CACHE=0"
        PASS_REGULAR_EXPRESSION "RESULT: PASS"
        FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|Unhandled exception|fatal signal")
endif()

# Projector construction from certified characteristic-polynomial splits.
if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run)
    eshkol_add_algebraic_ad_acceptance(algebraic_projector "tests/stdlib/algebraic_projector_test.esk")
endif()
if(ESHKOL_BUILD_TESTS AND TARGET eshkol-vm-standalone-test)
    add_test(NAME algebraic_projector_vm
        COMMAND $<TARGET_FILE:eshkol-vm-standalone-test>
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/algebraic_projector_test.esk")
    set_tests_properties(algebraic_projector_vm PROPERTIES TIMEOUT 900 LABELS "ad;vm;parity"
        ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_LIB_DIR=${CMAKE_CURRENT_BINARY_DIR};ESHKOL_JIT_CACHE=0"
        PASS_REGULAR_EXPRESSION "RESULT: PASS"
        FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|Unhandled exception|fatal signal")
endif()

if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run)
    eshkol_add_algebraic_ad_acceptance(algebraic_implicit "tests/stdlib/algebraic_implicit_test.esk")
    eshkol_add_algebraic_ad_acceptance(algebraic_implicit_example "examples/algebraic_implicit.esk")
endif()

if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run)
    eshkol_add_algebraic_ad_acceptance(algebraic_batch "tests/stdlib/algebraic_batch_test.esk")
endif()

if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run)
    eshkol_add_algebraic_ad_acceptance(algebraic_batch_example "examples/algebraic_batch.esk")
endif()

if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run)
    eshkol_add_algebraic_ad_acceptance(algebraic_batch_bench "bench/algebraic_batch.esk")
endif()

if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run)
    eshkol_add_algebraic_ad_acceptance(algebraic_sparse "tests/stdlib/algebraic_sparse_test.esk")
    eshkol_add_algebraic_ad_acceptance(algebraic_sparse_example "examples/algebraic_sparse.esk")
endif()

if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run)
    eshkol_add_algebraic_ad_acceptance(hessian_sparsity "tests/stdlib/hessian_sparsity_test.esk")
endif()

if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run)
    eshkol_add_algebraic_ad_acceptance(algebraic_incremental "tests/stdlib/algebraic_incremental_test.esk")
endif()

if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run)
    eshkol_add_algebraic_ad_acceptance(algebraic_incremental_bench "bench/algebraic_incremental.esk")
endif()

if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run)
    eshkol_add_algebraic_ad_acceptance(algebraic_frontiers "examples/algebraic_frontiers.esk")
    eshkol_add_algebraic_ad_acceptance(algebraic_incremental_example "examples/algebraic_incremental.esk")
endif()

if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run)
    eshkol_add_algebraic_ad_acceptance(algebraic_reverse "tests/stdlib/algebraic_reverse_test.esk")
endif()

if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run)
    eshkol_add_algebraic_ad_acceptance(algebraic_reverse_example "examples/algebraic_reverse.esk")
    eshkol_add_algebraic_ad_acceptance(incremental_reverse "tests/stdlib/incremental_reverse_test.esk")
    eshkol_add_algebraic_ad_acceptance(incremental_reverse_sparse "tests/stdlib/incremental_reverse_sparse_test.esk")
    eshkol_add_algebraic_ad_acceptance(incremental_reverse_alias_seed "tests/stdlib/incremental_reverse_alias_seed_test.esk")
    eshkol_add_algebraic_ad_acceptance(algebraic_pullback "tests/stdlib/algebraic_pullback_test.esk")
    eshkol_add_algebraic_ad_acceptance(algebraic_pullback_example "examples/algebraic_pullback.esk")
endif()

if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run)
    eshkol_add_algebraic_ad_acceptance(algebraic_ridge "tests/stdlib/algebraic_ridge_test.esk")
    eshkol_add_algebraic_ad_acceptance(algebraic_ridge_example "examples/algebraic_ridge.esk")
endif()

# Sparse incremental reverse bookkeeping also executes on the actual VM.
if(ESHKOL_BUILD_TESTS AND TARGET eshkol-vm-standalone-test)
    add_test(NAME incremental_reverse_sparse_vm
        COMMAND $<TARGET_FILE:eshkol-vm-standalone-test>
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/incremental_reverse_sparse_test.esk")
    set_tests_properties(incremental_reverse_sparse_vm PROPERTIES TIMEOUT 900 LABELS "ad;vm;parity"
        ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_LIB_DIR=${CMAKE_CURRENT_BINARY_DIR};ESHKOL_JIT_CACHE=0"
        PASS_REGULAR_EXPRESSION "RESULT: PASS"
        FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|Unhandled exception|fatal signal")
endif()

# Certified bounded quadratic programs share the exact AD acceptance driver.
if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run)
    eshkol_add_algebraic_ad_acceptance(algebraic_qp "tests/stdlib/algebraic_qp_test.esk")
    eshkol_add_algebraic_ad_acceptance(algebraic_qp_example "examples/algebraic_qp.esk")
endif()

if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run)
    eshkol_add_algebraic_ad_acceptance(algebraic_update "tests/stdlib/algebraic_update_test.esk")
    eshkol_add_algebraic_ad_acceptance(algebraic_update_example "examples/algebraic_updates.esk")
endif()
# Exact admission of a received linear solve, with cache-disabled JIT and AOT.
if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run)
    add_test(NAME certified_solve_jit COMMAND $<TARGET_FILE:eshkol-run> -r
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/certified_solve_test.esk" "-L${CMAKE_CURRENT_BINARY_DIR}")
    add_test(NAME certified_solve_aot COMMAND ${CMAKE_COMMAND}
        "-DESHKOL_RUN=$<TARGET_FILE:eshkol-run>"
        "-DESHKOL_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/certified_solve_test.esk"
        "-DESHKOL_BINARY=${CMAKE_CURRENT_BINARY_DIR}/certified_solve_aot${CMAKE_EXECUTABLE_SUFFIX}"
        "-DESHKOL_LINK_DIR=${CMAKE_CURRENT_BINARY_DIR}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_stdlib_aot.cmake")
    if(TARGET eshkol-vm-standalone-test)
        add_test(NAME certified_solve_direct_vm
            COMMAND $<TARGET_FILE:eshkol-vm-standalone-test>
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/certified_solve_test.esk")
    endif()
    # ADR-0047: the (certify ...) rewrite on the bytecode VM (registered here,
    # after the VM test driver target exists).
    if(TARGET eshkol-vm-standalone-test)
        add_test(NAME certify_form_direct_vm
            COMMAND $<TARGET_FILE:eshkol-vm-standalone-test>
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/certify_form_test.esk")
        set_tests_properties(certify_form_direct_vm PROPERTIES TIMEOUT 600
            ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_LIB_DIR=${CMAKE_CURRENT_BINARY_DIR};ESHKOL_JIT_CACHE=0"
            PASS_REGULAR_EXPRESSION "PASS: certify_form_test"
            FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|Unhandled exception|fatal signal")
    endif()
    set(_certified_solve_tests certified_solve_jit certified_solve_aot)
    if(TARGET eshkol-vm-standalone-test)
        list(APPEND _certified_solve_tests certified_solve_direct_vm)
    endif()
    set_tests_properties(${_certified_solve_tests} PROPERTIES TIMEOUT 900
        ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_LIB_DIR=${CMAKE_CURRENT_BINARY_DIR};ESHKOL_JIT_CACHE=0"
        PASS_REGULAR_EXPRESSION "RESULT: PASS"
        FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|LLVM module verification failed|fatal signal")
endif()


# One pure polynomial supplies derivatives and its complete finite change.
if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run)
    eshkol_add_algebraic_ad_acceptance(derived_operator "tests/stdlib/derived_operator_test.esk")
    eshkol_add_algebraic_ad_acceptance(derived_operator_example "examples/mathematics_derived_operator.esk")
endif()
if(ESHKOL_BUILD_TESTS AND TARGET eshkol-vm-standalone-test)
    add_test(NAME derived_operator_vm
        COMMAND $<TARGET_FILE:eshkol-vm-standalone-test>
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/derived_operator_test.esk")
    set_tests_properties(derived_operator_vm PROPERTIES
        TIMEOUT 900 LABELS "ad;vm;parity"
        ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_LIB_DIR=${CMAKE_CURRENT_BINARY_DIR};ESHKOL_JIT_CACHE=0"
        PASS_REGULAR_EXPRESSION "RESULT: PASS"
        FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|Unhandled exception|fatal signal")
endif()

# Unicode string->list uses the same self-asserting fixture in native modes.
if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run)
    add_test(NAME string_to_list_unicode_jit
        COMMAND $<TARGET_FILE:eshkol-run> -r
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/string_to_list_unicode_test.esk"
            -L"${CMAKE_CURRENT_BINARY_DIR}")
    add_test(NAME string_to_list_unicode_aot COMMAND ${CMAKE_COMMAND}
        "-DESHKOL_RUN=$<TARGET_FILE:eshkol-run>"
        "-DESHKOL_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/string_to_list_unicode_test.esk"
        "-DESHKOL_BINARY=${CMAKE_CURRENT_BINARY_DIR}/string_to_list_unicode_aot${CMAKE_EXECUTABLE_SUFFIX}"
        "-DESHKOL_LINK_DIR=${CMAKE_CURRENT_BINARY_DIR}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_stdlib_aot.cmake")
    set_tests_properties(string_to_list_unicode_jit string_to_list_unicode_aot PROPERTIES
        ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_JIT_CACHE=0"
        TIMEOUT 600 PASS_REGULAR_EXPRESSION "RESULT: PASS"
        FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|LLVM module verification failed|fatal signal")
endif()

# Wave 2 acceptance: root_branch
if(ESHKOL_BUILD_TESTS)
    add_test(NAME root_branch_jit COMMAND $<TARGET_FILE:eshkol-run> -r
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/root_branch_test.esk" "-L${CMAKE_CURRENT_BINARY_DIR}")
    add_test(NAME root_branch_aot COMMAND ${CMAKE_COMMAND}
        "-DESHKOL_RUN=$<TARGET_FILE:eshkol-run>"
        "-DESHKOL_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/root_branch_test.esk"
        "-DESHKOL_BINARY=${CMAKE_CURRENT_BINARY_DIR}/root_branch_aot${CMAKE_EXECUTABLE_SUFFIX}"
        "-DESHKOL_LINK_DIR=${CMAKE_CURRENT_BINARY_DIR}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_stdlib_aot.cmake")
    set_tests_properties(root_branch_jit root_branch_aot PROPERTIES TIMEOUT 900
        ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_JIT_CACHE=0"
        PASS_REGULAR_EXPRESSION "RESULT: PASS"
        FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|LLVM module verification failed|fatal signal")
endif()

# Wave 3 acceptance: mixed-radical algebraic fields.
if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run)
    add_test(NAME multiquadratic_field_jit COMMAND $<TARGET_FILE:eshkol-run> -r
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/multiquadratic_field_test.esk" "-L${CMAKE_CURRENT_BINARY_DIR}")
    add_test(NAME multiquadratic_field_aot COMMAND ${CMAKE_COMMAND}
        "-DESHKOL_RUN=$<TARGET_FILE:eshkol-run>"
        "-DESHKOL_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/multiquadratic_field_test.esk"
        "-DESHKOL_BINARY=${CMAKE_CURRENT_BINARY_DIR}/multiquadratic_field_aot${CMAKE_EXECUTABLE_SUFFIX}"
        "-DESHKOL_LINK_DIR=${CMAKE_CURRENT_BINARY_DIR}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_stdlib_aot.cmake")
    set_tests_properties(multiquadratic_field_jit multiquadratic_field_aot PROPERTIES TIMEOUT 900
        ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_JIT_CACHE=0"
        PASS_REGULAR_EXPRESSION "RESULT: PASS"
        FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|LLVM module verification failed|fatal signal")
endif()
if(ESHKOL_BUILD_TESTS AND TARGET eshkol-vm-standalone-test)
    add_test(NAME multiquadratic_field_vm
        COMMAND $<TARGET_FILE:eshkol-vm-standalone-test>
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/multiquadratic_field_test.esk")
    set_tests_properties(multiquadratic_field_vm PROPERTIES TIMEOUT 900
        ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_LIB_DIR=${CMAKE_CURRENT_BINARY_DIR};ESHKOL_JIT_CACHE=0"
        PASS_REGULAR_EXPRESSION "RESULT: PASS"
        FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|Unhandled exception|fatal signal")
endif()
if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run)
    eshkol_add_algebraic_ad_acceptance(multiquadratic_field_independent
        "tests/stdlib/multiquadratic_field_independent_test.esk")
endif()
if(ESHKOL_BUILD_TESTS AND TARGET eshkol-vm-standalone-test)
    add_test(NAME multiquadratic_field_independent_vm
        COMMAND $<TARGET_FILE:eshkol-vm-standalone-test>
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/multiquadratic_field_independent_test.esk")
    set_tests_properties(multiquadratic_field_independent_vm PROPERTIES TIMEOUT 900
        ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_LIB_DIR=${CMAKE_CURRENT_BINARY_DIR};ESHKOL_JIT_CACHE=0"
        PASS_REGULAR_EXPRESSION "RESULT: PASS"
        FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|Unhandled exception|fatal signal")
endif()

# The root-branch fixture must execute on the VM, not a renamed AOT driver.
if(ESHKOL_BUILD_TESTS AND TARGET eshkol-vm-standalone-test)
    add_test(NAME root_branch_vm
        COMMAND $<TARGET_FILE:eshkol-vm-standalone-test>
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/root_branch_test.esk")
    set_tests_properties(root_branch_vm PROPERTIES
        TIMEOUT 600
        ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_LIB_DIR=${CMAKE_CURRENT_BINARY_DIR};ESHKOL_JIT_CACHE=0"
        PASS_REGULAR_EXPRESSION "RESULT: PASS"
        FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|Unhandled exception|fatal signal")
endif()

# Standalone networking boundary: independent POSIX peers, no LLVM rebuild.
# Sockets own their descriptors through the shared resource lease layer and
# wait on the portable event loop, so every standalone test links that stack.
set(ESHKOL_NET_LEASE_STACK_SRC
    lib/core/resource_lease.c lib/core/runtime_handle.cpp
    lib/core/event_loop.c ${ESHKOL_EVENT_LOOP_SRC}
    # net.c consults the capability policy before it creates a socket, so every
    # standalone executable that compiles it links the one policy store.
    lib/core/capability_policy.cpp)
if(ESHKOL_BUILD_TESTS)
    add_executable(net_runtime_test tests/network/net_runtime_test.c lib/core/net.c
        ${ESHKOL_NET_LEASE_STACK_SRC})
    target_include_directories(net_runtime_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    if(NOT WIN32 AND NOT EMSCRIPTEN)
        find_package(Threads REQUIRED)
        target_link_libraries(net_runtime_test PRIVATE Threads::Threads)
    endif()
    add_executable(net_clock_failure_test tests/network/net_clock_failure_test.c lib/core/net.c
        lib/core/capability_policy.cpp
        lib/core/runtime_handle.cpp lib/core/event_loop.c ${ESHKOL_EVENT_LOOP_SRC})
    target_include_directories(net_clock_failure_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    if(NOT WIN32 AND NOT EMSCRIPTEN)
        target_link_libraries(net_clock_failure_test PRIVATE Threads::Threads)
    endif()
    add_test(NAME net_clock_failure_test COMMAND net_clock_failure_test)
    set_tests_properties(net_clock_failure_test PROPERTIES TIMEOUT 10
        FAIL_REGULAR_EXPRESSION "FAIL:")
    add_test(NAME net_runtime_test COMMAND net_runtime_test)
    set_tests_properties(net_runtime_test PROPERTIES TIMEOUT 30)

    add_executable(tls_context_test
        tests/network/tls_context_test.c lib/core/net.c lib/core/tls.c
        ${ESHKOL_NET_LEASE_STACK_SRC})
    target_include_directories(tls_context_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    if(ESHKOL_TLS_OPENSSL_FOUND)
        set_source_files_properties(tests/network/tls_context_test.c PROPERTIES
            COMPILE_DEFINITIONS ESHKOL_TLS_AVAILABLE=${ESHKOL_TLS_AVAILABLE})
        target_link_libraries(tls_context_test PRIVATE OpenSSL::SSL OpenSSL::Crypto)
    else()
        set_source_files_properties(tests/network/tls_context_test.c PROPERTIES
            COMPILE_DEFINITIONS ESHKOL_TLS_AVAILABLE=${ESHKOL_TLS_AVAILABLE})
    endif()
    if(NOT WIN32 AND NOT EMSCRIPTEN)
        find_package(Threads REQUIRED)
        target_link_libraries(tls_context_test PRIVATE Threads::Threads)
    endif()
endif()

# Local test PKI, generated under the build directory for every TLS lease test;
# the trust anchors and leaves never leave the build tree and no test uses the
# network beyond loopback.
if(ESHKOL_BUILD_TESTS AND ESHKOL_TLS_OPENSSL_FOUND AND UNIX AND NOT EMSCRIPTEN)
    set(ESHKOL_TLS_TEST_PKI "${CMAKE_CURRENT_BINARY_DIR}/tls-test-pki")
    add_executable(tls_test_ca tests/network/tls_test_ca.c)
    target_link_libraries(tls_test_ca PRIVATE OpenSSL::SSL OpenSSL::Crypto)
    add_test(NAME tls_test_pki COMMAND $<TARGET_FILE:tls_test_ca> "${ESHKOL_TLS_TEST_PKI}")
    set_tests_properties(tls_test_pki PROPERTIES FIXTURES_SETUP tls_test_pki
        PASS_REGULAR_EXPRESSION "PASS: test PKI written")
    add_executable(tls_lease_test tests/network/tls_lease_test.c lib/core/net.c lib/core/tls.c
        ${ESHKOL_NET_LEASE_STACK_SRC})
    target_include_directories(tls_lease_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    set_source_files_properties(tests/network/tls_lease_test.c PROPERTIES
        COMPILE_DEFINITIONS ESHKOL_TLS_AVAILABLE=${ESHKOL_TLS_AVAILABLE})
    target_link_libraries(tls_lease_test PRIVATE OpenSSL::SSL OpenSSL::Crypto Threads::Threads)
    add_test(NAME tls_lease_test COMMAND tls_lease_test "${ESHKOL_TLS_TEST_PKI}")
    set_tests_properties(tls_lease_test PROPERTIES TIMEOUT 180 RUN_SERIAL TRUE
        FIXTURES_REQUIRED tls_test_pki LABELS "network;tls;ownership"
        PASS_REGULAR_EXPRESSION "RESULT: PASS" FAIL_REGULAR_EXPRESSION "FAIL:")
endif()

# TLS acceptance is registered only for a build with the verified native
# OpenSSL implementation. These tests exercise the public C, Scheme JIT, AOT,
# and Python SSL peer paths on loopback; unsupported builds expose stubs only.
if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run AND TARGET tls_context_test)
    find_package(Python3 COMPONENTS Interpreter QUIET)
    if(ESHKOL_TLS_AVAILABLE AND Python3_Interpreter_FOUND)
        target_compile_definitions(tls_context_test PRIVATE
            ESHKOL_TEST_PYTHON=\"${Python3_EXECUTABLE}\")
        add_test(NAME tls_context_native COMMAND $<TARGET_FILE:tls_context_test>)
        set_tests_properties(tls_context_native PROPERTIES
            TIMEOUT 90 RUN_SERIAL TRUE
            PASS_REGULAR_EXPRESSION "PASS: TLS handshake, binary roundtrip, peer verification, and cleanup"
            FAIL_REGULAR_EXPRESSION "FAIL:|Assertion failed|Unhandled exception|fatal signal")

        add_test(NAME tls_public_scheme_jit COMMAND $<TARGET_FILE:eshkol-run> -r
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/network/tls_public_api.esk")
        add_test(NAME tls_public_scheme_aot COMMAND sh -c
            "'$<TARGET_FILE:eshkol-run>' -O 1 -o '${CMAKE_CURRENT_BINARY_DIR}/tls_public_api_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/network/tls_public_api.esk' '-L${CMAKE_CURRENT_BINARY_DIR}' && '${CMAKE_CURRENT_BINARY_DIR}/tls_public_api_aot'")
        set_tests_properties(tls_public_scheme_jit tls_public_scheme_aot PROPERTIES
            TIMEOUT 180 RUN_SERIAL TRUE
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
            ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_JIT_CACHE=0"
            PASS_REGULAR_EXPRESSION "TLS public API: 20 passed, 0 failed"
            FAIL_REGULAR_EXPRESSION "FAIL:|Unhandled exception|LLVM module verification failed|fatal signal")

        foreach(_tls_mode jit aot)
            foreach(_tls_case python fatal)
                if(_tls_case STREQUAL "python")
                    set(_tls_source "${CMAKE_CURRENT_SOURCE_DIR}/tests/network/tls_public_python_client.esk")
                    set(_tls_scenario normal)
                    set(_tls_pass "TLS Python public API: 7 passed, 0 failed")
                else()
                    set(_tls_source "${CMAKE_CURRENT_SOURCE_DIR}/tests/network/tls_public_fatal_client.esk")
                    set(_tls_scenario fatal)
                    set(_tls_pass "PASS: fatal TLS errors close without another SSL operation")
                endif()
                add_test(NAME tls_public_${_tls_case}_${_tls_mode}
                    COMMAND "${Python3_EXECUTABLE}"
                        "${CMAKE_CURRENT_SOURCE_DIR}/tests/network/tls_public_python_harness.py"
                        --runtime "$<TARGET_FILE:eshkol-run>"
                        --source "${_tls_source}"
                        --mode "${_tls_mode}"
                        --scenario "${_tls_scenario}"
                        --work-dir "${CMAKE_CURRENT_BINARY_DIR}/tls-public-${_tls_case}-${_tls_mode}"
                        --lib-dir "${CMAKE_CURRENT_SOURCE_DIR}/lib"
                        --link-dir "${CMAKE_CURRENT_BINARY_DIR}")
                set_tests_properties(tls_public_${_tls_case}_${_tls_mode} PROPERTIES
                    TIMEOUT 300 RUN_SERIAL TRUE
                    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
                    ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_JIT_CACHE=0"
                    PASS_REGULAR_EXPRESSION "${_tls_pass}"
                    FAIL_REGULAR_EXPRESSION "FAIL:|Unhandled exception|LLVM module verification failed|fatal signal")
            endforeach()
        endforeach()
    endif()
endif()

# Explicit resident ownership reuses the core evacuation transaction.
if(ESHKOL_BUILD_TESTS AND TARGET eshkol-static)
    find_package(Threads REQUIRED)
    add_executable(dbsp_resident_owner_test tests/core/dbsp_resident_owner_test.cpp)
    target_compile_features(dbsp_resident_owner_test PRIVATE cxx_std_17)
    target_include_directories(dbsp_resident_owner_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    eshkol_target_llvm_includes(dbsp_resident_owner_test)
    if(LLVM_LIBRARY_DIRS)
        target_link_directories(dbsp_resident_owner_test PRIVATE ${LLVM_LIBRARY_DIRS})
    endif()
    target_link_libraries(dbsp_resident_owner_test PRIVATE Threads::Threads eshkol-static ${ESHKOL_EXTRA_LINK_LIBS} ${LLVM_LIBS_LIST} ${LLVM_SYSTEM_LIBS_LIST})
    add_test(NAME dbsp_resident_owner_test COMMAND dbsp_resident_owner_test)
    set_tests_properties(dbsp_resident_owner_test PROPERTIES TIMEOUT 120
        PASS_REGULAR_EXPRESSION "PASS: resident owner movement, sharing and rollback"
        FAIL_REGULAR_EXPRESSION "FAIL:")
endif()

# Wave 2 acceptance: dbsp_resident
if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run)
    add_test(NAME dbsp_resident_jit COMMAND $<TARGET_FILE:eshkol-run> -r
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/dbsp_resident_test.esk" "-L${CMAKE_CURRENT_BINARY_DIR}")
    add_test(NAME dbsp_resident_aot COMMAND ${CMAKE_COMMAND}
        "-DESHKOL_RUN=$<TARGET_FILE:eshkol-run>"
        "-DESHKOL_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/dbsp_resident_test.esk"
        "-DESHKOL_BINARY=${CMAKE_CURRENT_BINARY_DIR}/dbsp_resident_aot${CMAKE_EXECUTABLE_SUFFIX}"
        "-DESHKOL_LINK_DIR=${CMAKE_CURRENT_BINARY_DIR}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_stdlib_aot.cmake")
    set_tests_properties(dbsp_resident_jit dbsp_resident_aot PROPERTIES TIMEOUT 900
        ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_JIT_CACHE=0"
        PASS_REGULAR_EXPRESSION "RESULT: PASS"
        FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|LLVM module verification failed|fatal signal")
endif()

if(ESHKOL_BUILD_TESTS)
    set(_resident_tests)
    if(TARGET dbsp_resident_owner_test)
        list(APPEND _resident_tests dbsp_resident_owner_test)
    endif()
    if(TARGET eshkol-run)
        list(APPEND _resident_tests dbsp_resident_jit dbsp_resident_aot)
    endif()
    if(_resident_tests)
        set_tests_properties(${_resident_tests}
            PROPERTIES ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_JIT_CACHE=0;ESHKOL_ARENA_POISON=1")
    endif()
endif()
if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run AND ESHKOL_PYTHON3_EXECUTABLE AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
    add_test(NAME dbsp_resident_memory_family
        COMMAND ${ESHKOL_PYTHON3_EXECUTABLE}
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/dbsp_resident_memory_gate.py"
            --runner $<TARGET_FILE:eshkol-run>
            --source "${CMAKE_CURRENT_SOURCE_DIR}/bench/dbsp_resident.esk"
            --lib-dir "${CMAKE_CURRENT_BINARY_DIR}"
            --work-dir "${CMAKE_CURRENT_BINARY_DIR}/dbsp-resident-memory")
    set_tests_properties(dbsp_resident_memory_family PROPERTIES TIMEOUT 1800
        ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_JIT_CACHE=0"
        PASS_REGULAR_EXPRESSION "RESULT: PASS"
        FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|fatal signal" SKIP_RETURN_CODE 77)
endif()

# Native public module path, including capability/error and binary-data checks.
if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run AND UNIX AND NOT EMSCRIPTEN)
    add_test(NAME net_roundtrip_jit COMMAND $<TARGET_FILE:eshkol-run> -r
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/v1_2_edge_cases/net_roundtrip_test.esk" "-L${CMAKE_CURRENT_BINARY_DIR}")
    add_test(NAME net_roundtrip_aot COMMAND ${CMAKE_COMMAND}
        "-DESHKOL_RUN=$<TARGET_FILE:eshkol-run>"
        "-DESHKOL_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/tests/v1_2_edge_cases/net_roundtrip_test.esk"
        "-DESHKOL_BINARY=${CMAKE_CURRENT_BINARY_DIR}/net_roundtrip_aot${CMAKE_EXECUTABLE_SUFFIX}"
        "-DESHKOL_LINK_DIR=${CMAKE_CURRENT_BINARY_DIR}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_stdlib_aot.cmake")
    set_tests_properties(net_roundtrip_jit net_roundtrip_aot PROPERTIES TIMEOUT 120
        ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_JIT_CACHE=0;ESHKOL_LIB_DIR=${CMAKE_CURRENT_BINARY_DIR}"
        PASS_REGULAR_EXPRESSION "PASS: UDP roundtrip"
        FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|LLVM module verification failed|fatal signal")
endif()

# Public core.net/core.tls lease surfaces on both native engines.
if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run AND UNIX AND NOT EMSCRIPTEN)
    set(_net_core_cases net_core net_scope_continuation)
    if(ESHKOL_TLS_OPENSSL_FOUND AND TARGET tls_test_ca)
        list(APPEND _net_core_cases tls_net_core)
    endif()
    foreach(_case IN LISTS _net_core_cases)
        set(_source "${CMAKE_CURRENT_SOURCE_DIR}/tests/network/${_case}_test.esk")
        add_test(NAME ${_case}_jit COMMAND $<TARGET_FILE:eshkol-run> -r "${_source}"
            "-L${CMAKE_CURRENT_BINARY_DIR}")
        add_test(NAME ${_case}_aot COMMAND ${CMAKE_COMMAND}
            "-DESHKOL_RUN=$<TARGET_FILE:eshkol-run>"
            "-DESHKOL_SOURCE=${_source}"
            "-DESHKOL_BINARY=${CMAKE_CURRENT_BINARY_DIR}/${_case}_aot${CMAKE_EXECUTABLE_SUFFIX}"
            "-DESHKOL_LINK_DIR=${CMAKE_CURRENT_BINARY_DIR}"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_stdlib_aot.cmake")
        set_tests_properties(${_case}_jit ${_case}_aot PROPERTIES TIMEOUT 300 RUN_SERIAL TRUE
            LABELS "network;ownership"
            ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_JIT_CACHE=0;ESHKOL_LIB_DIR=${CMAKE_CURRENT_BINARY_DIR};ESHKOL_TLS_TEST_PKI=${CMAKE_CURRENT_BINARY_DIR}/tls-test-pki"
            PASS_REGULAR_EXPRESSION "RESULT: PASS"
            FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|LLVM module verification failed|fatal signal")
        if(_case STREQUAL "tls_net_core")
            set_tests_properties(${_case}_jit ${_case}_aot PROPERTIES FIXTURES_REQUIRED tls_test_pki)
        endif()
    endforeach()
endif()

# The bytecode VM has no hosted socket leases: compiling core.net for it is
# refused with an explicit message rather than producing a partial program.
if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run)
    add_test(NAME net_vm_refusal COMMAND $<TARGET_FILE:eshkol-run> --profile hosted-vm
        --emit-eskb "${CMAKE_CURRENT_BINARY_DIR}/net_vm_refusal.eskb"
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/network/net_vm_refusal.esk" "-L${CMAKE_CURRENT_BINARY_DIR}")
    set_tests_properties(net_vm_refusal PROPERTIES ESHKOL_EXPECTED_EXIT 1 TIMEOUT 120 LABELS "network;vm"
        ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_JIT_CACHE=0"
        PASS_REGULAR_EXPRESSION "core.net and core.tls are not supported by the bytecode VM")
endif()

if(ESHKOL_BUILD_TESTS AND UNIX AND NOT EMSCRIPTEN)
    add_executable(net_deadline_ready_test tests/network/net_deadline_ready_test.c
        lib/core/net.c lib/core/capability_policy.cpp
        lib/core/runtime_handle.cpp lib/core/event_loop.c ${ESHKOL_EVENT_LOOP_SRC})
    target_include_directories(net_deadline_ready_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    target_link_libraries(net_deadline_ready_test PRIVATE Threads::Threads)
    add_test(NAME net_deadline_ready_test COMMAND net_deadline_ready_test)
    set_tests_properties(net_deadline_ready_test PROPERTIES TIMEOUT 30
        PASS_REGULAR_EXPRESSION "RESULT: PASS" FAIL_REGULAR_EXPRESSION "FAIL:")
    add_executable(net_close_concurrency_test tests/network/net_close_concurrency_test.c
        lib/core/net.c lib/core/capability_policy.cpp
        lib/core/runtime_handle.cpp lib/core/event_loop.c ${ESHKOL_EVENT_LOOP_SRC})
    target_include_directories(net_close_concurrency_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    target_link_libraries(net_close_concurrency_test PRIVATE Threads::Threads)
    add_test(NAME net_close_concurrency_test COMMAND net_close_concurrency_test)
    set_tests_properties(net_close_concurrency_test PROPERTIES TIMEOUT 30
        PASS_REGULAR_EXPRESSION "RESULT: PASS" FAIL_REGULAR_EXPRESSION "FAIL:")
endif()

# Socket leases: partial writes, reset, deadlines, cancellation, shutdown,
# truncation and a constant descriptor count across 1,000 cycles.
if(ESHKOL_BUILD_TESTS AND UNIX AND NOT EMSCRIPTEN)
    add_executable(net_lease_test tests/network/net_lease_test.c lib/core/net.c
        ${ESHKOL_NET_LEASE_STACK_SRC})
    target_include_directories(net_lease_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    target_link_libraries(net_lease_test PRIVATE Threads::Threads)
    add_test(NAME net_lease_test COMMAND net_lease_test)
    set_tests_properties(net_lease_test PROPERTIES TIMEOUT 120 RUN_SERIAL TRUE
        LABELS "network;ownership"
        PASS_REGULAR_EXPRESSION "RESULT: PASS" FAIL_REGULAR_EXPRESSION "FAIL:")
endif()

if(ESHKOL_BUILD_TESTS AND TARGET eshkol-vm-standalone-test)
    foreach(reverse_fixture IN ITEMS incremental_reverse incremental_reverse_alias_seed certified_nonlinear certified_nonlinear_independent certified_continuation certified_continuation_independent)
        add_test(NAME ${reverse_fixture}_vm
            COMMAND $<TARGET_FILE:eshkol-vm-standalone-test>
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/${reverse_fixture}_test.esk")
        set_tests_properties(${reverse_fixture}_vm PROPERTIES TIMEOUT 300
            ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_LIB_DIR=${CMAKE_CURRENT_BINARY_DIR};ESHKOL_JIT_CACHE=0"
            PASS_REGULAR_EXPRESSION "RESULT: PASS"
            FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|Unhandled exception|fatal signal")
    endforeach()
endif()

# Wave 3 acceptance: certified_nonlinear
if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run)
    add_test(NAME certified_nonlinear_jit COMMAND $<TARGET_FILE:eshkol-run> -r
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/certified_nonlinear_test.esk" "-L${CMAKE_CURRENT_BINARY_DIR}")
    add_test(NAME certified_nonlinear_aot COMMAND ${CMAKE_COMMAND}
        "-DESHKOL_RUN=$<TARGET_FILE:eshkol-run>"
        "-DESHKOL_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/certified_nonlinear_test.esk"
        "-DESHKOL_BINARY=${CMAKE_CURRENT_BINARY_DIR}/certified_nonlinear_aot${CMAKE_EXECUTABLE_SUFFIX}"
        "-DESHKOL_LINK_DIR=${CMAKE_CURRENT_BINARY_DIR}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_stdlib_aot.cmake")
    set_tests_properties(certified_nonlinear_jit certified_nonlinear_aot PROPERTIES TIMEOUT 900
        ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_JIT_CACHE=0"
        PASS_REGULAR_EXPRESSION "RESULT: PASS"
        FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|LLVM module verification failed|fatal signal")
endif()

if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run)
    eshkol_add_algebraic_ad_acceptance(certified_nonlinear_independent "tests/stdlib/certified_nonlinear_independent_test.esk")
    eshkol_add_algebraic_ad_acceptance(certified_continuation_independent "tests/stdlib/certified_continuation_independent_test.esk")
endif()

# Wave 4 acceptance: certified_continuation
if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run)
    add_test(NAME certified_continuation_jit COMMAND $<TARGET_FILE:eshkol-run> -r
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/certified_continuation_test.esk" "-L${CMAKE_CURRENT_BINARY_DIR}")
    add_test(NAME certified_continuation_aot COMMAND ${CMAKE_COMMAND}
        "-DESHKOL_RUN=$<TARGET_FILE:eshkol-run>"
        "-DESHKOL_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/certified_continuation_test.esk"
        "-DESHKOL_BINARY=${CMAKE_CURRENT_BINARY_DIR}/certified_continuation_aot${CMAKE_EXECUTABLE_SUFFIX}"
        "-DESHKOL_LINK_DIR=${CMAKE_CURRENT_BINARY_DIR}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_stdlib_aot.cmake")
    set_tests_properties(certified_continuation_jit certified_continuation_aot PROPERTIES TIMEOUT 900
        ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_JIT_CACHE=0"
        PASS_REGULAR_EXPRESSION "RESULT: PASS"
        FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|LLVM module verification failed|fatal signal")
endif()

# Wave 4 acceptance: certified_native_solve
if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run)
    add_test(NAME certified_native_solve_jit COMMAND $<TARGET_FILE:eshkol-run> -r
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/certified_native_solve_test.esk" "-L${CMAKE_CURRENT_BINARY_DIR}")
    add_test(NAME certified_native_solve_aot COMMAND ${CMAKE_COMMAND}
        "-DESHKOL_RUN=$<TARGET_FILE:eshkol-run>"
        "-DESHKOL_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/certified_native_solve_test.esk"
        "-DESHKOL_BINARY=${CMAKE_CURRENT_BINARY_DIR}/certified_native_solve_aot${CMAKE_EXECUTABLE_SUFFIX}"
        "-DESHKOL_LINK_DIR=${CMAKE_CURRENT_BINARY_DIR}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_stdlib_aot.cmake")
    set_tests_properties(certified_native_solve_jit certified_native_solve_aot PROPERTIES TIMEOUT 900
        ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_JIT_CACHE=0"
        PASS_REGULAR_EXPRESSION "RESULT: PASS"
        FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|LLVM module verification failed|fatal signal")
endif()

# Execute the unchanged numerical acceptance suite on both VM routes.
if(ESHKOL_BUILD_TESTS AND TARGET eshkol-vm-standalone-test)
    add_test(NAME certified_native_solve_vm COMMAND $<TARGET_FILE:eshkol-vm-standalone-test>
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/certified_native_solve_test.esk")
    set_tests_properties(certified_native_solve_vm PROPERTIES TIMEOUT 900
        ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_VM_NO_DISASM=1"
        PASS_REGULAR_EXPRESSION "RESULT: PASS"
        FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|fatal signal")
endif()
if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run AND TARGET eshkol-vm-standalone-test)
    add_test(NAME certified_native_solve_eskb_vm COMMAND ${CMAKE_COMMAND}
        "-DESHKOL_RUN=$<TARGET_FILE:eshkol-run>"
        "-DESHKOL_VM=$<TARGET_FILE:eshkol-vm-standalone-test>"
        "-DESHKOL_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/certified_native_solve_test.esk"
        "-DESHKOL_BINARY=${CMAKE_CURRENT_BINARY_DIR}/certified_native_solve_vm.eskb"
        "-DESHKOL_LINK_DIR=${CMAKE_CURRENT_BINARY_DIR}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_stdlib_aot.cmake")
    set_tests_properties(certified_native_solve_eskb_vm PROPERTIES TIMEOUT 900
        ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_VM_NO_DISASM=1"
        PASS_REGULAR_EXPRESSION "RESULT: PASS"
        FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|fatal signal")
endif()

# Shared C kernel is used by native, VM, and WebAssembly callers.
if(ESHKOL_BUILD_TESTS)
    add_executable(tensor_inverse_checked_test tests/tensor_inverse_checked_test.c)
    target_include_directories(tensor_inverse_checked_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/inc")
    set_target_properties(tensor_inverse_checked_test PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED ON)
    if(UNIX)
        target_link_libraries(tensor_inverse_checked_test PRIVATE m)
    endif()
    add_test(NAME tensor_inverse_checked_test COMMAND tensor_inverse_checked_test)
    set_tests_properties(tensor_inverse_checked_test PROPERTIES TIMEOUT 30
        PASS_REGULAR_EXPRESSION "RESULT: PASS" FAIL_REGULAR_EXPRESSION "FAIL")
endif()

# Independent rational VJP oracle, including an asymmetric seed.
if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run)
    eshkol_add_algebraic_ad_acceptance(algebraic_subspace_independent "tests/stdlib/algebraic_subspace_independent_test.esk")
endif()
if(ESHKOL_BUILD_TESTS AND TARGET eshkol-vm-standalone-test)
    add_test(NAME algebraic_subspace_independent_vm COMMAND $<TARGET_FILE:eshkol-vm-standalone-test>
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/algebraic_subspace_independent_test.esk")
    set_tests_properties(algebraic_subspace_independent_vm PROPERTIES TIMEOUT 300
        ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_LIB_DIR=${CMAKE_CURRENT_BINARY_DIR};ESHKOL_VM_NO_DISASM=1"
        PASS_REGULAR_EXPRESSION "RESULT: PASS" FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|ERROR|fatal signal")
endif()

# Exact infeasibility witnesses for bounded rational/algebraic systems.
if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run)
    add_test(NAME algebraic_farkas_jit COMMAND $<TARGET_FILE:eshkol-run> -r
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/algebraic_farkas_test.esk" "-L${CMAKE_CURRENT_BINARY_DIR}")
    add_test(NAME algebraic_farkas_aot COMMAND ${CMAKE_COMMAND}
        "-DESHKOL_RUN=$<TARGET_FILE:eshkol-run>"
        "-DESHKOL_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/algebraic_farkas_test.esk"
        "-DESHKOL_BINARY=${CMAKE_CURRENT_BINARY_DIR}/algebraic_farkas_aot${CMAKE_EXECUTABLE_SUFFIX}"
        "-DESHKOL_LINK_DIR=${CMAKE_CURRENT_BINARY_DIR}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_stdlib_aot.cmake")
    set_tests_properties(algebraic_farkas_jit algebraic_farkas_aot PROPERTIES TIMEOUT 900
        ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_JIT_CACHE=0"
        PASS_REGULAR_EXPRESSION "RESULT: PASS"
        FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|LLVM module verification failed|fatal signal")
endif()
if(ESHKOL_BUILD_TESTS AND TARGET eshkol-vm-standalone-test)
    add_test(NAME algebraic_farkas_vm
        COMMAND $<TARGET_FILE:eshkol-vm-standalone-test>
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/algebraic_farkas_test.esk")
    set_tests_properties(algebraic_farkas_vm PROPERTIES TIMEOUT 900 LABELS "math;vm;parity"
        ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_LIB_DIR=${CMAKE_CURRENT_BINARY_DIR};ESHKOL_JIT_CACHE=0"
        PASS_REGULAR_EXPRESSION "RESULT: PASS"
        FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|Unhandled exception|fatal signal")
endif()

# Standalone VM acceptance for DBSP recursive and SQLite state contracts.
if(ESHKOL_BUILD_TESTS AND TARGET eshkol-vm-standalone-test)
    foreach(feature recursive sqlite_changefeed)
        if(feature STREQUAL "recursive")
            set(_dbsp_vm_source tests/stdlib/dbsp_recursive_test.esk)
        else()
            set(_dbsp_vm_source tests/stdlib/dbsp_sqlite_changefeed_test.esk)
        endif()
        add_test(NAME dbsp_${feature}_vm COMMAND $<TARGET_FILE:eshkol-vm-standalone-test>
            "${CMAKE_CURRENT_SOURCE_DIR}/${_dbsp_vm_source}")
        set_tests_properties(dbsp_${feature}_vm PROPERTIES TIMEOUT 900
            ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_LIB_DIR=${CMAKE_CURRENT_BINARY_DIR};ESHKOL_VM_NO_DISASM=1"
            PASS_REGULAR_EXPRESSION "RESULT: PASS"
            FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|ERROR|fatal signal")
    endforeach()
endif()

# Preserve the same 28-assertion SQLite contract through serialized hosted-VM
# bytecode as well as direct source compilation. The external SQLite symbols
# stay late-resolved; ESKB contains only the stable VM native IDs.
if(ESHKOL_BUILD_TESTS AND TARGET eshkol-vm-standalone-test AND
   TARGET eshkol-run AND TARGET eshkol-agent-ffi)
    add_test(NAME dbsp_sqlite_changefeed_eskb_vm COMMAND ${CMAKE_COMMAND}
        "-DESHKOL_RUN=$<TARGET_FILE:eshkol-run>"
        "-DESHKOL_VM=$<TARGET_FILE:eshkol-vm-standalone-test>"
        "-DESHKOL_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/dbsp_sqlite_changefeed_test.esk"
        "-DESHKOL_BINARY=${CMAKE_CURRENT_BINARY_DIR}/dbsp_sqlite_changefeed_vm.eskb"
        "-DESHKOL_LINK_DIR=${CMAKE_CURRENT_BINARY_DIR}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_stdlib_aot.cmake")
    set_tests_properties(dbsp_sqlite_changefeed_eskb_vm PROPERTIES TIMEOUT 900
        ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_LIB_DIR=${CMAKE_CURRENT_BINARY_DIR};ESHKOL_VM_NO_DISASM=1"
        PASS_REGULAR_EXPRESSION "RESULT: PASS"
        FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|ERROR|fatal signal")
endif()

# Exercise the standalone VM's actual typed SQLite ABI with a successful
# open/bind/query round-trip. The existing changefeed VM suite remains the
# 28-assertion compatibility gate; this smaller fixture pins UTF-8 buffer
# marshalling and must not pass when the agent SQLite symbols are unavailable.
if(ESHKOL_BUILD_TESTS AND TARGET eshkol-vm-standalone-test AND TARGET eshkol-agent-ffi)
    add_test(NAME sqlite_typed_ffi_vm_regression
        COMMAND $<TARGET_FILE:eshkol-vm-standalone-test>
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/vm/sqlite_typed_ffi_regression.esk")
    set_tests_properties(sqlite_typed_ffi_vm_regression PROPERTIES TIMEOUT 120
        ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_LIB_DIR=${CMAKE_CURRENT_BINARY_DIR};ESHKOL_VM_NO_DISASM=1"
        PASS_REGULAR_EXPRESSION "RESULT: PASS"
        FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|SQLite extern is unavailable|ERROR|fatal signal")
endif()

# Wave 2 acceptance: dbsp_recursive
if(ESHKOL_BUILD_TESTS)
    add_test(NAME dbsp_recursive_jit COMMAND $<TARGET_FILE:eshkol-run> -r
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/dbsp_recursive_test.esk" "-L${CMAKE_CURRENT_BINARY_DIR}")
    add_test(NAME dbsp_recursive_aot COMMAND ${CMAKE_COMMAND}
        "-DESHKOL_RUN=$<TARGET_FILE:eshkol-run>"
        "-DESHKOL_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/dbsp_recursive_test.esk"
        "-DESHKOL_BINARY=${CMAKE_CURRENT_BINARY_DIR}/dbsp_recursive_aot${CMAKE_EXECUTABLE_SUFFIX}"
        "-DESHKOL_LINK_DIR=${CMAKE_CURRENT_BINARY_DIR}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_stdlib_aot.cmake")
    set_tests_properties(dbsp_recursive_jit dbsp_recursive_aot PROPERTIES TIMEOUT 900
        ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_JIT_CACHE=0"
        PASS_REGULAR_EXPRESSION "RESULT: PASS"
        FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|LLVM module verification failed|fatal signal")
endif()

# Wave 5 acceptance: dbsp_sqlite_changefeed
if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run AND TARGET eshkol-agent-ffi)
    add_test(NAME dbsp_sqlite_changefeed_jit COMMAND $<TARGET_FILE:eshkol-run> -r
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/dbsp_sqlite_changefeed_test.esk" "-L${CMAKE_CURRENT_BINARY_DIR}")
    add_test(NAME dbsp_sqlite_changefeed_aot COMMAND ${CMAKE_COMMAND}
        "-DESHKOL_RUN=$<TARGET_FILE:eshkol-run>"
        "-DESHKOL_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/dbsp_sqlite_changefeed_test.esk"
        "-DESHKOL_BINARY=${CMAKE_CURRENT_BINARY_DIR}/dbsp_sqlite_changefeed_aot${CMAKE_EXECUTABLE_SUFFIX}"
        "-DESHKOL_LINK_DIR=${CMAKE_CURRENT_BINARY_DIR}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_stdlib_aot.cmake")
    set_tests_properties(dbsp_sqlite_changefeed_jit dbsp_sqlite_changefeed_aot PROPERTIES TIMEOUT 900
        ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_JIT_CACHE=0"
        PASS_REGULAR_EXPRESSION "RESULT: PASS"
        FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|LLVM module verification failed|fatal signal")
endif()

if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run AND TARGET eshkol-agent-ffi)
    find_package(Python3 COMPONENTS Interpreter)
    if(Python3_Interpreter_FOUND AND UNIX)
        foreach(mode jit aot)
            add_test(NAME dbsp_sqlite_crash_${mode} COMMAND ${Python3_EXECUTABLE}
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/dbsp_sqlite_crash.py"
                --runner $<TARGET_FILE:eshkol-run> --link-dir "${CMAKE_CURRENT_BINARY_DIR}" --mode ${mode})
            set_tests_properties(dbsp_sqlite_crash_${mode} PROPERTIES TIMEOUT 900
                ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_JIT_CACHE=0"
                PASS_REGULAR_EXPRESSION "RESULT: PASS"
                FAIL_REGULAR_EXPRESSION "Traceback|FAIL:|RESULT: FAIL|LLVM module verification failed|fatal signal")
        endforeach()
    endif()
endif()

# Shared differentiation graph: this unit has no LLVM or runtime dependency.
if(ESHKOL_BUILD_TESTS)
    add_executable(differentiation_graph_test tests/frontend/differentiation_graph_test.cpp
        lib/frontend/differentiation_graph.cpp lib/frontend/scalar_lowering.cpp)
    target_include_directories(differentiation_graph_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    target_compile_features(differentiation_graph_test PRIVATE cxx_std_20)
    add_test(NAME differentiation_graph_test COMMAND differentiation_graph_test)
    set_tests_properties(differentiation_graph_test PROPERTIES PASS_REGULAR_EXPRESSION "RESULT: PASS"
        FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL")
endif()

if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run AND UNIX)
    set(_differentiation_test "${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/compiler_differentiation_test.esk")
    add_test(NAME compiler_differentiation_jit
        COMMAND ${CMAKE_COMMAND} -E env ESHKOL_JIT_CACHE=0
            $<TARGET_FILE:eshkol-run> --strict-types -r "${_differentiation_test}" -L${CMAKE_CURRENT_BINARY_DIR})
    add_test(NAME compiler_differentiation_aot
        COMMAND sh -c "'$<TARGET_FILE:eshkol-run>' --strict-types -O1 -o '${CMAKE_CURRENT_BINARY_DIR}/compiler_differentiation_aot' '${_differentiation_test}' -L'${CMAKE_CURRENT_BINARY_DIR}' && '${CMAKE_CURRENT_BINARY_DIR}/compiler_differentiation_aot'")
    set_tests_properties(compiler_differentiation_jit compiler_differentiation_aot PROPERTIES
        ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib"
        TIMEOUT 180 LABELS "compiler;ad;regression"
        PASS_REGULAR_EXPRESSION "RESULT: PASS" FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|verification failed")
    if(Python3_Interpreter_FOUND)
        set(_differentiation_vm_args)
        if(TARGET eshkol-vm-standalone-test)
            list(APPEND _differentiation_vm_args --vm-runner $<TARGET_FILE:eshkol-vm-standalone-test>)
        endif()
        add_test(NAME compiler_differentiation_diagnostics
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/frontend/differentiation_diagnostics.py
                --runner $<TARGET_FILE:eshkol-run> --link-dir ${CMAKE_CURRENT_BINARY_DIR} ${_differentiation_vm_args})
        set_tests_properties(compiler_differentiation_diagnostics PROPERTIES
            ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib"
            TIMEOUT 300 LABELS "compiler;ad;regression")
    endif()
endif()

# Both compiler-pass bootstrap tests must exercise the staged REPL when built.
set(_selfhost_repl_args)
if(TARGET eshkol-repl)
    list(APPEND _selfhost_repl_args --repl-runner $<TARGET_FILE:eshkol-repl>)
endif()

# Scalar DAG-to-core lowering: seed, compiled Eshkol pass, and native integration.
if(ESHKOL_BUILD_TESTS)
    foreach(_lower_test IN ITEMS seed_scalar_lowering_test selfhost_scalar_lowering_test)
        add_executable(${_lower_test} tests/frontend/selfhost_scalar_test.cpp)
        target_include_directories(${_lower_test} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/inc)
        target_compile_features(${_lower_test} PRIVATE cxx_std_20)
        if(LLVM_LIBRARY_DIRS)
            target_link_directories(${_lower_test} PRIVATE ${LLVM_LIBRARY_DIRS})
        endif()
        target_link_libraries(${_lower_test} PRIVATE eshkol-static ${LLVM_LIBS_LIST} ${LLVM_SYSTEM_LIBS_LIST})
        if(_lower_test STREQUAL "selfhost_scalar_lowering_test")
            target_sources(${_lower_test} PRIVATE lib/frontend/scalar_lowering_host.cpp "${_scalar_lower_object}")
            add_dependencies(${_lower_test} eshkol-incremental-bootstrap)
            target_compile_definitions(${_lower_test} PRIVATE ESHKOL_EXPECT_SELFHOST)
        endif()
        add_test(NAME ${_lower_test} COMMAND ${_lower_test})
        set_tests_properties(${_lower_test} PROPERTIES TIMEOUT 180
            PASS_REGULAR_EXPRESSION "RESULT: PASS" FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL")
    endforeach()
endif()

if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run AND UNIX)
    set(_scalar_test_source "${CMAKE_CURRENT_SOURCE_DIR}/tests/compiler/scalar_lower_test.esk")
    add_test(NAME scalar_lower_jit COMMAND ${CMAKE_COMMAND} -E env ESHKOL_JIT_CACHE=0
        $<TARGET_FILE:eshkol-run> --strict-types -r "${_scalar_test_source}" -L${CMAKE_CURRENT_BINARY_DIR})
    add_test(NAME scalar_lower_aot COMMAND sh -c
        "'$<TARGET_FILE:eshkol-run>' --strict-types -O1 -o '${CMAKE_CURRENT_BINARY_DIR}/scalar_lower_aot' '${_scalar_test_source}' -L'${CMAKE_CURRENT_BINARY_DIR}' && '${CMAKE_CURRENT_BINARY_DIR}/scalar_lower_aot'")
    set_tests_properties(scalar_lower_jit scalar_lower_aot PROPERTIES
        ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib" TIMEOUT 180
        PASS_REGULAR_EXPRESSION "RESULT: PASS" FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL")
    if(TARGET eshkol-vm-standalone-test)
        add_test(NAME scalar_lower_vm COMMAND ${CMAKE_COMMAND} -E env ESHKOL_VM_NO_DISASM=1
            $<TARGET_FILE:eshkol-vm-standalone-test> "${_scalar_test_source}")
        set_tests_properties(scalar_lower_vm PROPERTIES
            ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib" TIMEOUT 120
            PASS_REGULAR_EXPRESSION "RESULT: PASS" FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL")
    endif()
    if(Python3_Interpreter_FOUND)
        add_test(NAME selfhost_scalar_bootstrap COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/frontend/selfhost_scalar_bootstrap.py
            --runner $<TARGET_FILE:eshkol-run> --seed $<TARGET_FILE:eshkol-bootstrap>
            --packager $<TARGET_FILE:eshkol-bootstrap-object>
            --lower-test $<TARGET_FILE:selfhost_scalar_lowering_test> --seed-test $<TARGET_FILE:seed_scalar_lowering_test>
            --link-dir ${CMAKE_CURRENT_BINARY_DIR} ${_selfhost_repl_args})
        set_tests_properties(selfhost_scalar_bootstrap PROPERTIES TIMEOUT 600
            ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_JIT_CACHE=0"
            PASS_REGULAR_EXPRESSION "RESULT: PASS" FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL")
    endif()
endif()

foreach(_native_tool IN ITEMS eshkol-repl)
    if(TARGET ${_native_tool})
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
    endif()
endforeach()

# Finite incremental interpretation of the same admitted compiler graph.
if(ESHKOL_BUILD_TESTS)
    add_executable(incrementalize_test tests/frontend/incrementalize_test.cpp
        lib/frontend/differentiation_graph.cpp lib/frontend/incrementalize.cpp
        lib/frontend/incremental_plan_seed.cpp lib/frontend/scalar_lowering.cpp)
    target_include_directories(incrementalize_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    target_compile_features(incrementalize_test PRIVATE cxx_std_20)
    add_test(NAME incrementalize_test COMMAND incrementalize_test)
    set_tests_properties(incrementalize_test PROPERTIES PASS_REGULAR_EXPRESSION "RESULT: PASS"
        FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL")
endif()
if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run AND UNIX)
    set(_incremental_test "${CMAKE_CURRENT_SOURCE_DIR}/tests/incremental/compiler_incremental_test.esk")
    add_test(NAME compiler_incremental_jit
        COMMAND ${CMAKE_COMMAND} -E env ESHKOL_JIT_CACHE=0
            $<TARGET_FILE:eshkol-run> --strict-types -r "${_incremental_test}" -L${CMAKE_CURRENT_BINARY_DIR})
    add_test(NAME compiler_incremental_aot
        COMMAND sh -c "'$<TARGET_FILE:eshkol-run>' --strict-types -O1 -o '${CMAKE_CURRENT_BINARY_DIR}/compiler_incremental_aot' '${_incremental_test}' -L'${CMAKE_CURRENT_BINARY_DIR}' && '${CMAKE_CURRENT_BINARY_DIR}/compiler_incremental_aot'")
    set_tests_properties(compiler_incremental_jit compiler_incremental_aot PROPERTIES
        ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib"
        TIMEOUT 900 LABELS "compiler;incremental;regression"
        PASS_REGULAR_EXPRESSION "RESULT: PASS" FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|verification failed")
    if(Python3_Interpreter_FOUND)
        add_test(NAME compiler_incremental_locality
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/frontend/incrementalize_locality.py
                --runner $<TARGET_FILE:eshkol-run> --link-dir ${CMAKE_CURRENT_BINARY_DIR})
        set_tests_properties(compiler_incremental_locality PROPERTIES
            ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_JIT_CACHE=0"
            TIMEOUT 1200 LABELS "compiler;incremental;regression")
    endif()
endif()

if(ESHKOL_BUILD_TESTS)
    foreach(_planner_test IN ITEMS seed_incremental_plan_test selfhost_incremental_test)
        add_executable(${_planner_test} tests/frontend/selfhost_incremental_test.cpp)
        target_include_directories(${_planner_test} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/inc)
        target_compile_features(${_planner_test} PRIVATE cxx_std_20)
        if(LLVM_LIBRARY_DIRS)
            target_link_directories(${_planner_test} PRIVATE ${LLVM_LIBRARY_DIRS})
        endif()
        target_link_libraries(${_planner_test} PRIVATE eshkol-static ${LLVM_LIBS_LIST} ${LLVM_SYSTEM_LIBS_LIST})
        if(_planner_test STREQUAL "selfhost_incremental_test")
            target_sources(${_planner_test} PRIVATE lib/frontend/incremental_plan_host.cpp
                "${_incremental_plan_object}" "${_incremental_runtime_object}")
            add_dependencies(${_planner_test} eshkol-incremental-bootstrap)
            eshkol_target_llvm_includes(${_planner_test})
            target_compile_definitions(${_planner_test} PRIVATE ESHKOL_EXPECT_SELFHOST)
        endif()
        add_test(NAME ${_planner_test} COMMAND ${_planner_test})
        set_tests_properties(${_planner_test} PROPERTIES TIMEOUT 120
            PASS_REGULAR_EXPRESSION "RESULT: PASS" FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL")
    endforeach()
endif()

if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run AND UNIX)
    set(_plan_test_source "${CMAKE_CURRENT_SOURCE_DIR}/tests/compiler/incremental_plan_test.esk")
    add_test(NAME incremental_plan_jit COMMAND ${CMAKE_COMMAND} -E env ESHKOL_JIT_CACHE=0
        $<TARGET_FILE:eshkol-run> --strict-types -r "${_plan_test_source}" -L${CMAKE_CURRENT_BINARY_DIR})
    add_test(NAME incremental_plan_aot COMMAND sh -c
        "'$<TARGET_FILE:eshkol-run>' --strict-types -O1 -o '${CMAKE_CURRENT_BINARY_DIR}/incremental_plan_aot' '${_plan_test_source}' -L'${CMAKE_CURRENT_BINARY_DIR}' && '${CMAKE_CURRENT_BINARY_DIR}/incremental_plan_aot'")
    set_tests_properties(incremental_plan_jit incremental_plan_aot PROPERTIES
        ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib" TIMEOUT 180
        PASS_REGULAR_EXPRESSION "RESULT: PASS" FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL")
    if(TARGET eshkol-vm-standalone-test)
        add_test(NAME incremental_plan_vm COMMAND ${CMAKE_COMMAND} -E env ESHKOL_VM_NO_DISASM=1
            $<TARGET_FILE:eshkol-vm-standalone-test> "${_plan_test_source}")
        set_tests_properties(incremental_plan_vm PROPERTIES
            ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib" TIMEOUT 120
            PASS_REGULAR_EXPRESSION "RESULT: PASS" FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL")
    endif()
    if(Python3_Interpreter_FOUND)
        add_test(NAME selfhost_incremental_bootstrap COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/frontend/selfhost_incremental_bootstrap.py
            --runner $<TARGET_FILE:eshkol-run> --seed $<TARGET_FILE:eshkol-bootstrap>
            --packager $<TARGET_FILE:eshkol-bootstrap-object>
            --plan-test $<TARGET_FILE:selfhost_incremental_test> --seed-test $<TARGET_FILE:seed_incremental_plan_test>
            --link-dir ${CMAKE_CURRENT_BINARY_DIR} ${_selfhost_repl_args})
        set_tests_properties(selfhost_incremental_bootstrap PROPERTIES TIMEOUT 600
            ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_JIT_CACHE=0"
            PASS_REGULAR_EXPRESSION "RESULT: PASS" FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL")
    endif()
endif()

if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run)
    foreach(_fixture IN ITEMS native_match_corpus native_match_grammar)
        set(_source "${CMAKE_CURRENT_SOURCE_DIR}/tests/features/${_fixture}.esk")
        add_test(NAME ${_fixture}_jit COMMAND ${CMAKE_COMMAND}
            "-DESHKOL_EXE=$<TARGET_FILE:eshkol-run>" "-DESHKOL_SOURCE=${_source}"
            "-DESHKOL_LINK_DIR=${CMAKE_CURRENT_BINARY_DIR}" "-DESHKOL_MODE=jit"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_stdlib_direct.cmake")
        add_test(NAME ${_fixture}_aot COMMAND ${CMAKE_COMMAND}
            "-DESHKOL_RUN=$<TARGET_FILE:eshkol-run>" "-DESHKOL_SOURCE=${_source}"
            "-DESHKOL_BINARY=${CMAKE_CURRENT_BINARY_DIR}/${_fixture}_aot${CMAKE_EXECUTABLE_SUFFIX}"
            "-DESHKOL_LINK_DIR=${CMAKE_CURRENT_BINARY_DIR}"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_stdlib_aot.cmake")
        set_tests_properties(${_fixture}_jit ${_fixture}_aot PROPERTIES TIMEOUT 360
            ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_JIT_CACHE=0")
    endforeach()
endif()

# Content hashes are required by DBSP checkpoint identity on every execution route.
if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run AND TARGET eshkol-vm-standalone-test)
    set(_content_hash_source "${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/content_hash_test.esk")
    add_test(NAME content_hash_jit COMMAND $<TARGET_FILE:eshkol-run> -r "${_content_hash_source}" "-L${CMAKE_CURRENT_BINARY_DIR}")
    add_test(NAME content_hash_aot COMMAND ${CMAKE_COMMAND}
        "-DESHKOL_RUN=$<TARGET_FILE:eshkol-run>" "-DESHKOL_SOURCE=${_content_hash_source}"
        "-DESHKOL_BINARY=${CMAKE_CURRENT_BINARY_DIR}/content_hash_aot${CMAKE_EXECUTABLE_SUFFIX}"
        "-DESHKOL_LINK_DIR=${CMAKE_CURRENT_BINARY_DIR}" -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_stdlib_aot.cmake")
    add_test(NAME content_hash_vm COMMAND $<TARGET_FILE:eshkol-vm-standalone-test> "${_content_hash_source}")
    add_test(NAME content_hash_eskb_vm COMMAND ${CMAKE_COMMAND}
        "-DESHKOL_RUN=$<TARGET_FILE:eshkol-run>" "-DESHKOL_VM=$<TARGET_FILE:eshkol-vm-standalone-test>"
        "-DESHKOL_SOURCE=${_content_hash_source}" "-DESHKOL_BINARY=${CMAKE_CURRENT_BINARY_DIR}/content_hash.eskb"
        "-DESHKOL_LINK_DIR=${CMAKE_CURRENT_BINARY_DIR}" -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_stdlib_aot.cmake")
    add_test(NAME content_hash_typed_ffi_vm_regression COMMAND $<TARGET_FILE:eshkol-vm-standalone-test>
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/vm/content_hash_typed_ffi_regression.esk")
    set_tests_properties(content_hash_jit content_hash_aot content_hash_vm content_hash_eskb_vm content_hash_typed_ffi_vm_regression
        PROPERTIES TIMEOUT 180 ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_JIT_CACHE=0;ESHKOL_VM_NO_DISASM=1"
        PASS_REGULAR_EXPRESSION "RESULT: PASS" FAIL_REGULAR_EXPRESSION "FAIL:|ERROR|fatal signal")
endif()

# Keep the focused contracts on each available execution route. The CMake
# runners check exit status and the explicit verdict; a printed pass marker
# must never override a failing child process through CTest's PASS regex.
if(ESHKOL_BUILD_TESTS)
    foreach(_fixture IN ITEMS coverage_conversion_probes hosted_vm_char_order
            hash_ref_optional_contract string_split_byte_contract
            coverage_pure_helpers coverage_interval_dataframe native_char_comparison_chains
            coverage_remaining_pure_calls named_let_initializer_slots)
        set(_fixture_source "${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/${_fixture}_test.esk")
        set(_fixture_tests)
        if(TARGET eshkol-run)
            add_test(NAME ${_fixture}_jit COMMAND ${CMAKE_COMMAND}
                "-DESHKOL_EXE=$<TARGET_FILE:eshkol-run>" "-DESHKOL_SOURCE=${_fixture_source}"
                "-DESHKOL_LINK_DIR=${CMAKE_CURRENT_BINARY_DIR}" "-DESHKOL_MODE=jit"
                -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_stdlib_direct.cmake")
            add_test(NAME ${_fixture}_aot COMMAND ${CMAKE_COMMAND}
                "-DESHKOL_RUN=$<TARGET_FILE:eshkol-run>" "-DESHKOL_SOURCE=${_fixture_source}"
                "-DESHKOL_BINARY=${CMAKE_CURRENT_BINARY_DIR}/${_fixture}_aot${CMAKE_EXECUTABLE_SUFFIX}"
                "-DESHKOL_LINK_DIR=${CMAKE_CURRENT_BINARY_DIR}"
                -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_stdlib_aot.cmake")
            list(APPEND _fixture_tests ${_fixture}_jit ${_fixture}_aot)
        endif()
        foreach(_vm_target IN ITEMS eshkol-vm-standalone-test eshkol-vm-switch-dispatch-test)
            if(TARGET ${_vm_target} AND NOT _fixture STREQUAL "native_char_comparison_chains")
                if(_vm_target STREQUAL "eshkol-vm-standalone-test")
                    set(_vm_route vm)
                else()
                    set(_vm_route vm_switch)
                endif()
                add_test(NAME ${_fixture}_${_vm_route}_source COMMAND ${CMAKE_COMMAND}
                    "-DESHKOL_EXE=$<TARGET_FILE:${_vm_target}>" "-DESHKOL_SOURCE=${_fixture_source}"
                    "-DESHKOL_MODE=vm"
                    -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_stdlib_direct.cmake")
                list(APPEND _fixture_tests ${_fixture}_${_vm_route}_source)
                if(TARGET eshkol-run)
                    add_test(NAME ${_fixture}_${_vm_route}_eskb COMMAND ${CMAKE_COMMAND}
                        "-DESHKOL_RUN=$<TARGET_FILE:eshkol-run>" "-DESHKOL_VM=$<TARGET_FILE:${_vm_target}>"
                        "-DESHKOL_SOURCE=${_fixture_source}"
                        "-DESHKOL_BINARY=${CMAKE_CURRENT_BINARY_DIR}/${_fixture}_${_vm_route}.eskb"
                        "-DESHKOL_LINK_DIR=${CMAKE_CURRENT_BINARY_DIR}"
                        -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_stdlib_aot.cmake")
                    list(APPEND _fixture_tests ${_fixture}_${_vm_route}_eskb)
                endif()
            endif()
        endforeach()
        if(_fixture_tests)
            set_tests_properties(${_fixture_tests} PROPERTIES TIMEOUT 900
                ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_JIT_CACHE=0;ESHKOL_VM_NO_DISASM=1"
                FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|FAILURES DETECTED|ERROR:|fatal signal|LLVM module verification failed")
        endif()
    endforeach()
endif()

if(ESHKOL_BUILD_TESTS AND Python3_Interpreter_FOUND AND TARGET eshkol-run AND TARGET eshkol-vm-standalone-test)
    add_test(NAME bytevector_constructor_all_routes COMMAND ${Python3_EXECUTABLE}
        "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_bytevector_constructor_gate.py"
        --runner $<TARGET_FILE:eshkol-run> --vm-runner $<TARGET_FILE:eshkol-vm-standalone-test>)
    set_tests_properties(bytevector_constructor_all_routes PROPERTIES TIMEOUT 900
        ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_JIT_CACHE=0;ESHKOL_VM_NO_DISASM=1"
        PASS_REGULAR_EXPRESSION "PASS: bytevector constructor four execution routes"
        FAIL_REGULAR_EXPRESSION "FAIL:|Traceback|ERROR:|fatal signal")

    add_test(NAME msgpack_wire_all_routes COMMAND ${Python3_EXECUTABLE}
        "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_msgpack_gate.py"
        --runner $<TARGET_FILE:eshkol-run> --vm-runner $<TARGET_FILE:eshkol-vm-standalone-test>
        --all-routes)
    set_tests_properties(msgpack_wire_all_routes PROPERTIES TIMEOUT 900
        PASS_REGULAR_EXPRESSION "PASS: MessagePack four execution routes"
        FAIL_REGULAR_EXPRESSION "FAIL:|Traceback|ERROR:|fatal signal")

    add_test(NAME protobuf_wire_all_routes COMMAND ${Python3_EXECUTABLE}
        "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_wire_format_gate.py" --suite protobuf
        --runner $<TARGET_FILE:eshkol-run> --vm-runner $<TARGET_FILE:eshkol-vm-standalone-test>
        --native-test $<TARGET_FILE:protobuf_wire_test>
        --all-routes)
    set_tests_properties(protobuf_wire_all_routes PROPERTIES TIMEOUT 900
        PASS_REGULAR_EXPRESSION "PASS: Protocol Buffers four execution routes"
        FAIL_REGULAR_EXPRESSION "FAIL:|Traceback|ERROR:|fatal signal")

    set(_metadata_name_source "${CMAKE_CURRENT_SOURCE_DIR}/tests/frontend/metadata_name_collision.esk")
    add_test(NAME metadata_name_collision_jit COMMAND $<TARGET_FILE:eshkol-run> -r "${_metadata_name_source}" "-L${CMAKE_CURRENT_BINARY_DIR}")
    add_test(NAME metadata_name_collision_aot COMMAND ${CMAKE_COMMAND}
        "-DESHKOL_RUN=$<TARGET_FILE:eshkol-run>" "-DESHKOL_SOURCE=${_metadata_name_source}"
        "-DESHKOL_BINARY=${CMAKE_CURRENT_BINARY_DIR}/metadata_name_collision${CMAKE_EXECUTABLE_SUFFIX}"
        "-DESHKOL_LINK_DIR=${CMAKE_CURRENT_BINARY_DIR}" "-DESHKOL_COMPILE_TIMEOUT=120"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_stdlib_aot.cmake")
    set_tests_properties(metadata_name_collision_jit metadata_name_collision_aot PROPERTIES TIMEOUT 300
        ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_JIT_CACHE=0"
        PASS_REGULAR_EXPRESSION "RESULT: PASS" FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")

    add_test(NAME metadata_name_collision_vm
        COMMAND $<TARGET_FILE:eshkol-vm-standalone-test> "${_metadata_name_source}")
    set_tests_properties(metadata_name_collision_vm PROPERTIES
        ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib"
        PASS_REGULAR_EXPRESSION "RESULT: PASS" FAIL_REGULAR_EXPRESSION "FAIL:|fatal signal")
    add_test(NAME procedure_metadata_aot_ir
        COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/procedure_metadata_ir.py"
            $<TARGET_FILE:eshkol-run> "${_metadata_name_source}" "${CMAKE_CURRENT_BINARY_DIR}")
    set_tests_properties(procedure_metadata_aot_ir PROPERTIES TIMEOUT 120
        ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib")

    foreach(_vm_case IN ITEMS bytevector_constructor logic_registry_reset utf8_case_capacity reverse_gradient_real_tape_surface)
        set(_vm_case_source "${CMAKE_CURRENT_SOURCE_DIR}/tests/vm/${_vm_case}_regression.esk")
        if(_vm_case STREQUAL "logic_registry_reset")
            set(_vm_case_source "${CMAKE_CURRENT_SOURCE_DIR}/tests/vm/logic_registry_reset_vm_regression.esk")
        endif()
        add_test(NAME ${_vm_case}_vm COMMAND $<TARGET_FILE:eshkol-vm-standalone-test> "${_vm_case_source}")
        add_test(NAME ${_vm_case}_eskb_vm COMMAND ${CMAKE_COMMAND}
            "-DESHKOL_RUN=$<TARGET_FILE:eshkol-run>" "-DESHKOL_VM=$<TARGET_FILE:eshkol-vm-standalone-test>"
            "-DESHKOL_SOURCE=${_vm_case_source}" "-DESHKOL_BINARY=${CMAKE_CURRENT_BINARY_DIR}/${_vm_case}.eskb"
            "-DESHKOL_LINK_DIR=${CMAKE_CURRENT_BINARY_DIR}" "-DESHKOL_COMPILE_TIMEOUT=120"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_stdlib_aot.cmake")
        set_tests_properties(${_vm_case}_vm ${_vm_case}_eskb_vm PROPERTIES TIMEOUT 300
            ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_JIT_CACHE=0;ESHKOL_VM_NO_DISASM=1"
            PASS_REGULAR_EXPRESSION "RESULT: PASS" FAIL_REGULAR_EXPRESSION "FAIL:|ERROR:|fatal signal")
    endforeach()

    add_test(NAME vm_parser_prefix_refusal COMMAND ${Python3_EXECUTABLE}
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/vm/parser_prefix_refusal.py"
        --runner $<TARGET_FILE:eshkol-run> --vm $<TARGET_FILE:eshkol-vm-standalone-test>
        --link-dir "${CMAKE_CURRENT_BINARY_DIR}")
    set_tests_properties(vm_parser_prefix_refusal PROPERTIES TIMEOUT 300
        PASS_REGULAR_EXPRESSION "RESULT: PASS" FAIL_REGULAR_EXPRESSION "Traceback|AssertionError")
endif()

# Invalid UTF-8 can expand when decoded to replacement characters. Verify
# actual output allocation extents, including in Release/NDEBUG builds.
if(ESHKOL_BUILD_TESTS)
    add_executable(vm_string_case_capacity_test
        tests/vm/vm_string_case_capacity_test.c
        lib/core/unicode.cpp)
    target_include_directories(vm_string_case_capacity_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    add_test(NAME vm_string_case_capacity COMMAND vm_string_case_capacity_test)
    set_tests_properties(vm_string_case_capacity PROPERTIES
        TIMEOUT 30 LABELS "vm;utf8;memory;regression")
endif()

if(ESHKOL_BUILD_TESTS)
    add_executable(vm_arena_growth_test tests/vm/vm_arena_growth_test.c)
    target_include_directories(vm_arena_growth_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    add_test(NAME vm_arena_growth COMMAND vm_arena_growth_test)
    set_tests_properties(vm_arena_growth PROPERTIES
        TIMEOUT 60 LABELS "vm;memory;regression"
        PASS_REGULAR_EXPRESSION "RESULT: PASS")
endif()

if(ESHKOL_BUILD_TESTS)
    add_executable(vm_arena_checked_allocation_test
        tests/vm/vm_arena_checked_allocation_test.c)
    target_include_directories(vm_arena_checked_allocation_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    add_test(NAME vm_arena_checked_allocation COMMAND vm_arena_checked_allocation_test)
    set_tests_properties(vm_arena_checked_allocation PROPERTIES
        TIMEOUT 30 LABELS "vm;memory;regression")
endif()

if(ESHKOL_BUILD_TESTS)
    add_executable(vm_integer_arithmetic_test tests/vm/vm_integer_arithmetic_test.c)
    target_include_directories(vm_integer_arithmetic_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/lib/backend)
    add_test(NAME vm_integer_remainder_boundaries COMMAND vm_integer_arithmetic_test)
    set_tests_properties(vm_integer_remainder_boundaries PROPERTIES
        TIMEOUT 30 LABELS "vm;numeric;regression"
        PASS_REGULAR_EXPRESSION "PASS: VM integer remainder boundaries")
endif()


if(ESHKOL_BUILD_TESTS AND Python3_Interpreter_FOUND AND TARGET eshkol-run)
    add_test(NAME named_let_tco_control_flow COMMAND ${Python3_EXECUTABLE}
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/named_let_tco_control_flow_test.py
        $<TARGET_FILE:eshkol-run> ${CMAKE_CURRENT_BINARY_DIR})
    set_tests_properties(named_let_tco_control_flow PROPERTIES TIMEOUT 600
        ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_JIT_CACHE=0"
        PASS_REGULAR_EXPRESSION "PASS: named-let control flow 11 cases across JIT and AOT"
        FAIL_REGULAR_EXPRESSION "FAIL:|Traceback|LLVM module verification failed")

    add_test(NAME jit_batch_lookup_failure_exit_status COMMAND ${Python3_EXECUTABLE}
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/jit_batch_exit_status_test.py
        --runner $<TARGET_FILE:eshkol-run>
        --repo-root ${CMAKE_CURRENT_SOURCE_DIR}
        --link-dir ${CMAKE_CURRENT_BINARY_DIR})
    set_tests_properties(jit_batch_lookup_failure_exit_status PROPERTIES TIMEOUT 300
        ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_LIB_DIR=${CMAKE_CURRENT_BINARY_DIR};ESHKOL_JIT_CACHE=0"
        PASS_REGULAR_EXPRESSION "PASS: JIT batch lookup failure affects file exit status"
        FAIL_REGULAR_EXPRESSION "FAIL:|Traceback")
endif()

if(ESHKOL_BUILD_TESTS AND TARGET eshkol-static)
    add_executable(function_cache_type_contract_test tests/toolchain/function_cache_type_contract_test.cpp)
    target_include_directories(function_cache_type_contract_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/inc ${LLVM_INCLUDE_DIRS})
    target_compile_definitions(function_cache_type_contract_test PRIVATE ESHKOL_LLVM_BACKEND_ENABLED=1)
    if(LLVM_LIBRARY_DIRS)
        target_link_directories(function_cache_type_contract_test PRIVATE ${LLVM_LIBRARY_DIRS})
    endif()
    target_link_libraries(function_cache_type_contract_test PRIVATE eshkol-static
        ${ESHKOL_EXTRA_LINK_LIBS} ${LLVM_LIBS_LIST} ${LLVM_SYSTEM_LIBS_LIST})
    add_test(NAME function_cache_type_contract COMMAND function_cache_type_contract_test)
    set_tests_properties(function_cache_type_contract PROPERTIES TIMEOUT 30
        PASS_REGULAR_EXPRESSION "PASS: function-cache declaration contracts 10 checks"
        FAIL_REGULAR_EXPRESSION "FAIL:")
endif()

# Keep exported-origin read evidence separate from procedure invocation.
if(ESHKOL_BUILD_TESTS AND ESHKOL_PYTHON3_EXECUTABLE)
    add_test(NAME vm_binding_origins_current
        COMMAND "${ESHKOL_PYTHON3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/scripts/gen_vm_binding_origins.py" --check)
    add_test(NAME binding_read_evidence_policy
        COMMAND "${ESHKOL_PYTHON3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/coverage/test_binding_read_evidence.py")
    if(TARGET eshkol-run AND TARGET eshkol-vm-standalone-test AND TARGET eshkol-vm-switch-dispatch-test)
        add_test(NAME vm_binding_read_runtime
            COMMAND "${ESHKOL_PYTHON3_EXECUTABLE}"
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/coverage/binding_read_runtime_test.py"
                --compiler $<TARGET_FILE:eshkol-run>
                --vm $<TARGET_FILE:eshkol-vm-standalone-test>
                --switch $<TARGET_FILE:eshkol-vm-switch-dispatch-test>)
        set_tests_properties(vm_binding_read_runtime PROPERTIES TIMEOUT 180)
    endif()
endif()

if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run AND TARGET eshkol-vm-standalone-test AND UNIX)
    add_test(NAME sblc_rng_parity_gate
        COMMAND ${CMAKE_COMMAND} -E env "ESHKOL_BIN=$<TARGET_FILE:eshkol-run>"
            "VM_BIN=$<TARGET_FILE:eshkol-vm-standalone-test>"
            bash "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_sblc_rng_parity_gate.sh")
    set_tests_properties(sblc_rng_parity_gate PROPERTIES TIMEOUT 1800 LABELS "stdlib;sblc;vm;parity")
endif()

# Source-specific stochastic resource laws and independent native replay.
if(ESHKOL_BUILD_TESTS AND UNIX AND ESHKOL_PYTHON3_EXECUTABLE)
    if(TARGET eshkol-run)
        add_test(NAME sblc_resource_gate
            COMMAND "${ESHKOL_PYTHON3_EXECUTABLE}"
                "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_sblc_resource_gate.py"
                --eshkol-bin $<TARGET_FILE:eshkol-run>)
        set_tests_properties(sblc_resource_gate PROPERTIES TIMEOUT 1000)
    endif()
    add_test(NAME sblc_resource_gate_readiness
        COMMAND "${ESHKOL_PYTHON3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/scripts/sblc_resource_gate_self_test.py")
    set_tests_properties(sblc_resource_gate_readiness PROPERTIES TIMEOUT 45)
endif()

# Complete finite-class Busy Beaver proof replay (follow-up source donation).
if(ESHKOL_BUILD_TESTS AND UNIX AND ESHKOL_PYTHON3_EXECUTABLE)
    if(TARGET eshkol-run)
        add_test(NAME bb_maximality_gate
            COMMAND "${ESHKOL_PYTHON3_EXECUTABLE}"
                "${CMAKE_CURRENT_SOURCE_DIR}/repro/busy-beaver-maximality/run_gate.py"
                --eshkol-bin $<TARGET_FILE:eshkol-run>
                --source-root "${CMAKE_CURRENT_SOURCE_DIR}")
        set_tests_properties(bb_maximality_gate PROPERTIES TIMEOUT 600)
    endif()
    add_test(NAME bb_maximality_gate_readiness
        COMMAND "${ESHKOL_PYTHON3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/repro/busy-beaver-maximality/self_test.py")
    set_tests_properties(bb_maximality_gate_readiness PROPERTIES TIMEOUT 45)
endif()

# Standalone source-bound cost proof: require clean JIT/AOT exits and a red control.
if(UNIX AND ESHKOL_BUILD_TESTS AND TARGET eshkol-run AND Python3_Interpreter_FOUND)
    add_test(NAME busy_beaver_certificates
        COMMAND "${Python3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/repro/busy-beaver-certificates/run_gate.py"
            --eshkol-bin "$<TARGET_FILE:eshkol-run>"
            --source-root "${CMAKE_CURRENT_SOURCE_DIR}")
    add_test(NAME busy_beaver_certificates_self_test
        COMMAND "${Python3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/repro/busy-beaver-certificates/self_test.py")
    set_tests_properties(busy_beaver_certificates busy_beaver_certificates_self_test
        PROPERTIES TIMEOUT 900 LABELS "stdlib;exact")
endif()

# Selected finite-field source donation: exact independent native oracle.
if(ESHKOL_BUILD_TESTS AND UNIX AND ESHKOL_PYTHON3_EXECUTABLE)
    if(TARGET eshkol-run)
        add_test(NAME extension_field_gate
            COMMAND "${ESHKOL_PYTHON3_EXECUTABLE}"
                "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_extension_field_gate.py"
                --eshkol-bin $<TARGET_FILE:eshkol-run>)
        set_tests_properties(extension_field_gate PROPERTIES TIMEOUT 600)
    endif()
    add_test(NAME extension_field_gate_readiness
        COMMAND "${ESHKOL_PYTHON3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/scripts/extension_field_gate_self_test.py")
    set_tests_properties(extension_field_gate_readiness PROPERTIES TIMEOUT 45)
endif()

# Exact observable-space compiler and independent source replay.
if(ESHKOL_BUILD_TESTS AND UNIX AND ESHKOL_PYTHON3_EXECUTABLE)
    if(TARGET eshkol-run)
        add_test(NAME observable_closure_gate
            COMMAND "${ESHKOL_PYTHON3_EXECUTABLE}"
                "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_observable_closure_gate.py"
                --eshkol-bin $<TARGET_FILE:eshkol-run>)
        set_tests_properties(observable_closure_gate PROPERTIES TIMEOUT 1000)
    endif()
    add_test(NAME observable_closure_gate_readiness
        COMMAND "${ESHKOL_PYTHON3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/scripts/observable_closure_gate_self_test.py")
    set_tests_properties(observable_closure_gate_readiness PROPERTIES TIMEOUT 45)
endif()

# Platform layer tests (ADR-0053).
set(ESHKOL_PLATFORM_STAGE tests)
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/EshkolPlatform.cmake")

# Bounded native HTTP SSE stream tests (PR #954).
if(ESHKOL_BUILD_TESTS AND UNIX)
    find_package(Threads REQUIRED)
    add_executable(http_sse_adapter_scaffold_test
        tests/agent/http_sse_adapter_scaffold_test.c
        tests/agent/http_sse_fixture_support.c
        lib/agent/c/agent_http_server.c
        lib/core/resource_lease.c
        lib/core/event_loop.c
        ${ESHKOL_EVENT_LOOP_SRC}
        lib/core/runtime_handle.cpp)
    target_compile_features(http_sse_adapter_scaffold_test PRIVATE c_std_11 cxx_std_17)
    target_compile_definitions(http_sse_adapter_scaffold_test PRIVATE _GNU_SOURCE ESHKOL_SSE_ADAPTER_TESTING)
    target_include_directories(http_sse_adapter_scaffold_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    target_link_libraries(http_sse_adapter_scaffold_test PRIVATE Threads::Threads)
    add_test(NAME http_sse_adapter_scaffold_test COMMAND http_sse_adapter_scaffold_test)
    set_tests_properties(http_sse_adapter_scaffold_test PROPERTIES TIMEOUT 30 LABELS "resource;ipc;sse")

    add_executable(http_sse_stream_test
        tests/agent/http_sse_stream_test.c
        tests/agent/http_sse_fixture_support.c
        lib/agent/c/agent_http_sse_stream.c
        lib/agent/c/agent_http_server.c
        lib/agent/c/agent_sse.c
        lib/core/resource_lease.c lib/core/event_loop.c
        ${ESHKOL_EVENT_LOOP_SRC} lib/core/runtime_handle.cpp)
    target_compile_features(http_sse_stream_test PRIVATE c_std_11 cxx_std_17)
    target_compile_definitions(http_sse_stream_test PRIVATE _GNU_SOURCE)
    target_include_directories(http_sse_stream_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/inc ${CMAKE_CURRENT_SOURCE_DIR}/lib/agent/c)
    target_link_libraries(http_sse_stream_test PRIVATE Threads::Threads)
    add_test(NAME http_sse_stream_test COMMAND http_sse_stream_test)
    set_tests_properties(http_sse_stream_test PROPERTIES TIMEOUT 30 LABELS "resource;ipc;sse")

    if(ESHKOL_PYTHON3_EXECUTABLE AND (CMAKE_SYSTEM_NAME STREQUAL "Linux" OR APPLE))
        add_test(NAME http_sse_mixed_loop_test
            COMMAND "${CMAKE_CURRENT_SOURCE_DIR}/tests/agent/run_http_sse_mixed_loop_test.sh"
                "${CMAKE_CURRENT_SOURCE_DIR}")
        set_tests_properties(http_sse_mixed_loop_test PROPERTIES
            TIMEOUT 120 SKIP_RETURN_CODE 77 LABELS "resource;ipc;sse")

        if(TARGET eshkol-run AND TARGET eshkol-agent-ffi)
            foreach(mode jit aot)
                add_test(NAME http_sse_scope_${mode}
                    COMMAND "${ESHKOL_PYTHON3_EXECUTABLE}"
                        "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/http_sse_scope.py"
                        --runner $<TARGET_FILE:eshkol-run>
                        --link-dir "${CMAKE_CURRENT_BINARY_DIR}" --mode ${mode})
                set_tests_properties(http_sse_scope_${mode} PROPERTIES
                    TIMEOUT 300 LABELS "resource;ipc;sse"
                    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
                    ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib")
            endforeach()
            add_test(NAME agent_session_persistence_jit
                COMMAND ${CMAKE_COMMAND} -E env
                    "ESHKOL_LIB_DIR=${CMAKE_CURRENT_BINARY_DIR}"
                    "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib"
                    "ESHKOL_SESSION_TEST_DB=${CMAKE_CURRENT_BINARY_DIR}/agent_session_persistence_jit.db"
                    $<TARGET_FILE:eshkol-run> -r
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/agent/session_persistence_test.esk")
            set_tests_properties(agent_session_persistence_jit PROPERTIES
                TIMEOUT 120 LABELS "agent;session"
                PASS_REGULAR_EXPRESSION "PASS: session_persistence_test"
                FAIL_REGULAR_EXPRESSION "FAIL:")
        endif()
    endif()
endif()
if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run AND UNIX)
    add_test(NAME repl_stdlib_global_resolution_test
        COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/tests/repl/repl_stdlib_global_resolution_test.sh"
            $<TARGET_FILE:eshkol-run> "${CMAKE_CURRENT_BINARY_DIR}")
    set_tests_properties(repl_stdlib_global_resolution_test PROPERTIES
        TIMEOUT 120 LABELS "repl;compiler"
        PASS_REGULAR_EXPRESSION "PASS: repl_stdlib_global_resolution_test"
        FAIL_REGULAR_EXPRESSION "FAIL:")
endif()
# Every harness that resolves the compiler, the VM or the compile database by
# itself reads BUILD_DIR and falls back to a directory literally named "build".
# Name this build tree for all of them at once, so the suite runs from any
# configured build directory. APPEND leaves a test's own ENVIRONMENT entries in
# place.
get_property(ESHKOL_REGISTERED_TESTS DIRECTORY PROPERTY TESTS)
foreach(ESHKOL_REGISTERED_TEST IN LISTS ESHKOL_REGISTERED_TESTS)
    set_property(TEST "${ESHKOL_REGISTERED_TEST}" APPEND PROPERTY
                 ENVIRONMENT "BUILD_DIR=${CMAKE_CURRENT_BINARY_DIR}")
endforeach()
if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run AND UNIX)
    add_test(NAME mix_gate
        COMMAND ${CMAKE_COMMAND} -E env
            "ESHKOL_BIN=$<TARGET_FILE:eshkol-run>"
            bash "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_mix_gate.sh")
    set_tests_properties(mix_gate PROPERTIES TIMEOUT 3600 LABELS "stdlib;compiler;parity")
    add_test(NAME mix_verify_gate
        COMMAND ${CMAKE_COMMAND} -E env
            "ESHKOL_BIN=$<TARGET_FILE:eshkol-run>"
            bash "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_mix_verify_gate.sh")
    set_tests_properties(mix_verify_gate PROPERTIES TIMEOUT 600 LABELS "stdlib;compiler;parity")
endif()
include(repro/quantum-qec/CTest.cmake)
include(repro/nonlinear-observability/CTest.cmake)
include(repro/sparse-solves/CTest.cmake)
include(repro/sat-proof-admission/CTest.cmake)

if(ESHKOL_BUILD_TESTS)
    if(UNIX)
        add_test(NAME module_resolution_browser_registry
            COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/test_wasm_embedded_module_generator.py")
    endif()
    find_program(NODE_EXECUTABLE node)
    if(NODE_EXECUTABLE)
        add_test(NAME module_resolution_browser_bundle
            COMMAND "${NODE_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/vm/product_wasm_embedded_modules_test.cjs"
                    "${CMAKE_CURRENT_SOURCE_DIR}/site/static/eshkol-vm.js")
        add_test(NAME product_wasm_module_integrity
            COMMAND "${NODE_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/vm/product_wasm_module_integrity_test.cjs"
                    "${CMAKE_CURRENT_SOURCE_DIR}/site/static/eshkol-vm.js")
        if(Python3_EXECUTABLE)
            add_test(NAME verificatum_product_verdicts
                COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/verification/lean-kernel/replay.py" --product-only)
            set_tests_properties(verificatum_product_verdicts PROPERTIES TIMEOUT 320)
        endif()
    endif()
    foreach(_engine IN ITEMS jit aot vm repl)
        if(_engine STREQUAL "vm")
            set(_module_runner eshkol-vm-standalone-test)
        elseif(_engine STREQUAL "repl")
            set(_module_runner eshkol-repl)
        else()
            set(_module_runner eshkol-run)
        endif()
        if(TARGET ${_module_runner})
            foreach(_case IN ITEMS namespace conditions roots)
                add_test(NAME module_resolution_${_case}_${_engine}
                    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/module_resolution_test.py"
                            ${_case} ${_engine} $<TARGET_FILE:${_module_runner}>)
                set_tests_properties(module_resolution_${_case}_${_engine} PROPERTIES TIMEOUT 320)
            endforeach()
        endif()
    endforeach()
    if(Python3_EXECUTABLE
       AND TARGET eshkol-run
       AND TARGET eshkol-vm-standalone-test
       AND TARGET eshkol-lsp
       AND TARGET eshkol-pkg
       AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/security/v140_redteam_regression_test.py")
        add_test(NAME v140_redteam_regression_test
            COMMAND "${Python3_EXECUTABLE}"
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/security/v140_redteam_regression_test.py"
                    --eshkol-run $<TARGET_FILE:eshkol-run>
                    --eshkol-vm $<TARGET_FILE:eshkol-vm-standalone-test>
                    --eshkol-lsp $<TARGET_FILE:eshkol-lsp>
                    --eshkol-pkg $<TARGET_FILE:eshkol-pkg>
                    --lib-dir "${CMAKE_CURRENT_BINARY_DIR}")
        set_tests_properties(v140_redteam_regression_test PROPERTIES
            TIMEOUT 180
            LABELS "security;regression;numerics"
            ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib")
    endif()
endif()

# ── ADR-0070 Eshkol OS K5 Layer-0 Scene Graph ABI + Tier-3 Zero-PJRT C99/C11 CPU Rasterizer ──
add_library(eshkol_scene_v1 STATIC
    lib/graphics/scene_v1_cpu.c
)
target_include_directories(eshkol_scene_v1 PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/inc
)
set_target_properties(eshkol_scene_v1 PROPERTIES
    C_STANDARD 11
    C_STANDARD_REQUIRED ON
    C_EXTENSIONS OFF
)
if(NOT MSVC)
    target_compile_options(eshkol_scene_v1 PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
    target_link_libraries(eshkol_scene_v1 PUBLIC m)
endif()

if(BUILD_TESTING)
    find_package(Threads REQUIRED)
    add_executable(scene_v1_unit tests/graphics/test_scene_v1.c)
    target_link_libraries(scene_v1_unit PRIVATE eshkol_scene_v1 Threads::Threads)
    set_target_properties(scene_v1_unit PROPERTIES
        C_STANDARD 11
        C_STANDARD_REQUIRED ON
        C_EXTENSIONS OFF
    )
    if(NOT MSVC)
        target_compile_options(scene_v1_unit PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
    endif()
    add_test(NAME scene_v1_unit COMMAND scene_v1_unit)
    set_tests_properties(scene_v1_unit PROPERTIES
        TIMEOUT 60
        LABELS "graphics;os;abi;unit"
    )
    if(TARGET eshkol-os-k5-k6-services)
        add_executable(os_k5_scene_bridge_test
            tests/graphics/test_os_k5_scene_bridge.c
            lib/graphics/os_k5_scene_bridge.c
        )
        target_link_libraries(os_k5_scene_bridge_test PRIVATE eshkol_scene_v1 eshkol-os-k5-k6-services)
        set_target_properties(os_k5_scene_bridge_test PROPERTIES
            C_STANDARD 11
            C_STANDARD_REQUIRED ON
            C_EXTENSIONS OFF
        )
        if(NOT MSVC)
            target_compile_options(os_k5_scene_bridge_test PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
        endif()
        add_test(NAME os_k5_scene_bridge_test COMMAND os_k5_scene_bridge_test)
        set_tests_properties(os_k5_scene_bridge_test PROPERTIES
            TIMEOUT 60
            PASS_REGULAR_EXPRESSION "PASS: os_k5_scene_bridge_test"
            LABELS "graphics;os;abi;unit"
        )
    endif()
    add_executable(layout_registry_test
        tests/core/layout_registry_test.c
        lib/core/layout_registry.c
  lib/core/escape_ledger.c
  lib/core/ring_carrier.c
    )
    target_include_directories(layout_registry_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/inc
        ${CMAKE_CURRENT_BINARY_DIR}/inc
    )
    set_target_properties(layout_registry_test PROPERTIES
        C_STANDARD 11
        C_STANDARD_REQUIRED ON
    )
    add_test(NAME layout_registry_test COMMAND layout_registry_test)
    set_tests_properties(layout_registry_test PROPERTIES
        TIMEOUT 60
        PASS_REGULAR_EXPRESSION "PASS: layout_registry_test"
    )
    add_executable(model_io_atomic_pair_test
        tests/core/model_io_atomic_pair_test.c
        lib/core/model_io_atomic.c
    )
    target_include_directories(model_io_atomic_pair_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/lib/core
    )
    add_test(NAME model_io_atomic_pair_test COMMAND model_io_atomic_pair_test)
    set_tests_properties(model_io_atomic_pair_test PROPERTIES
        TIMEOUT 60
        PASS_REGULAR_EXPRESSION "PASS: model_io_atomic_pair_test"
    )
    add_executable(sharded_checkpoint_test
        tests/ml/sharded_checkpoint_test.cpp
        lib/ml/sharded_checkpoint.cpp
        lib/core/model_io_atomic.c
    )
    target_include_directories(sharded_checkpoint_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/inc
        ${CMAKE_CURRENT_SOURCE_DIR}/lib/core
    )
    add_test(NAME sharded_checkpoint_test COMMAND sharded_checkpoint_test)
    set_tests_properties(sharded_checkpoint_test PROPERTIES
        TIMEOUT 60
        PASS_REGULAR_EXPRESSION "PASS: sharded_checkpoint_test"
    )
    add_executable(escape_ledger_test
        tests/core/escape_ledger_test.c
        lib/core/escape_ledger.c
    )
    target_include_directories(escape_ledger_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/inc
    )
    add_test(NAME escape_ledger_test COMMAND escape_ledger_test)
    set_tests_properties(escape_ledger_test PROPERTIES
        TIMEOUT 60
        PASS_REGULAR_EXPRESSION "PASS: escape_ledger_test"
    )
    add_executable(residence_test
        tests/core/residence_test.c
        lib/core/residence.c
        lib/core/escape_ledger.c
        lib/core/layout_registry.c
    )
    target_include_directories(residence_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/inc
        ${CMAKE_CURRENT_BINARY_DIR}/inc
    )
    set_target_properties(residence_test PROPERTIES
        C_STANDARD 11
        C_STANDARD_REQUIRED ON
    )
    add_test(NAME residence_test COMMAND residence_test)
    set_tests_properties(residence_test PROPERTIES
        TIMEOUT 60
        PASS_REGULAR_EXPRESSION "PASS: residence_test"
    )
    add_executable(shape_specialization_cache_test
        tests/xla/shape_specialization_cache_test.cpp
        lib/backend/xla/shape_specialization_cache.cpp
    )
    target_include_directories(shape_specialization_cache_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/inc
    )
    add_test(NAME shape_specialization_cache_test COMMAND shape_specialization_cache_test)
    set_tests_properties(shape_specialization_cache_test PROPERTIES
        TIMEOUT 60
        PASS_REGULAR_EXPRESSION "PASS: shape_specialization_cache_test"
    )
    add_executable(qllm_conv2d_batchnorm_gradcheck_test
        tests/bridge/qllm_conv2d_batchnorm_gradcheck_test.cpp
    )
    add_test(NAME qllm_conv2d_batchnorm_gradcheck_test COMMAND qllm_conv2d_batchnorm_gradcheck_test)
    set_tests_properties(qllm_conv2d_batchnorm_gradcheck_test PROPERTIES
        TIMEOUT 60
        PASS_REGULAR_EXPRESSION "PASS: qllm_conv2d_batchnorm_gradcheck_test"
    )
    add_executable(ring_carrier_test
        tests/core/ring_carrier_test.c
        lib/core/ring_carrier.c
    )
    target_include_directories(ring_carrier_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/inc
    )
    add_test(NAME ring_carrier_test COMMAND ring_carrier_test)
    set_tests_properties(ring_carrier_test PROPERTIES
        TIMEOUT 60
        PASS_REGULAR_EXPRESSION "PASS: ring_carrier_test"
    )
    add_executable(ring_carrier_tagged_test
        tests/core/ring_carrier_tagged_test.cpp
        lib/core/ring_carrier_tagged.cpp
        lib/core/ring_carrier.c
        lib/core/layout_registry.c
    )
    target_include_directories(ring_carrier_tagged_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/inc
        ${CMAKE_CURRENT_BINARY_DIR}/inc
    )
    add_test(NAME ring_carrier_tagged_test COMMAND ring_carrier_tagged_test)
    set_tests_properties(ring_carrier_tagged_test PROPERTIES
        TIMEOUT 60
        PASS_REGULAR_EXPRESSION "PASS: ring_carrier_tagged_test"
    )
    add_executable(runtime_kernels_test
        tests/core/runtime_kernels_test.c
        lib/core/kernels/kernels_ml_ops.c
    )
    target_include_directories(runtime_kernels_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/inc
    )
    set_target_properties(runtime_kernels_test PROPERTIES
        C_STANDARD 11
        C_STANDARD_REQUIRED ON
    )
    if(UNIX AND NOT APPLE)
        target_link_libraries(runtime_kernels_test PRIVATE m)
    endif()
    add_test(NAME runtime_kernels_test COMMAND runtime_kernels_test)
    set_tests_properties(runtime_kernels_test PROPERTIES
        TIMEOUT 60
        PASS_REGULAR_EXPRESSION "PASS: runtime_kernels_test"
    )
    add_executable(hir_pipeline_test
        tests/hir/hir_pipeline_test.cpp
        lib/hir/flow_env.cpp
        lib/hir/hir_elaborator.cpp
        lib/hir/hir_verifier.cpp
        lib/hir/hir_eraser.cpp
        lib/hir/hir_printer.cpp
    )
    target_include_directories(hir_pipeline_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/inc
        ${CMAKE_CURRENT_BINARY_DIR}/inc
    )
    add_test(NAME hir_pipeline_test COMMAND hir_pipeline_test)
    set_tests_properties(hir_pipeline_test PROPERTIES
        TIMEOUT 60
        PASS_REGULAR_EXPRESSION "PASS: hir_pipeline_test"
    )
    if(TARGET eshkol-run)
        add_executable(hir_backend_parity_test
            tests/hir/hir_backend_parity_test.cpp
            lib/hir/flow_env.cpp
            lib/hir/hir_elaborator.cpp
            lib/hir/hir_verifier.cpp
            lib/hir/hir_eraser.cpp
            lib/hir/hir_lower_llvm.cpp
            lib/hir/hir_lower_vm.cpp
        )
        target_compile_definitions(hir_backend_parity_test PRIVATE ESHKOL_LLVM_BACKEND_ENABLED)
        target_include_directories(hir_backend_parity_test PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/inc
            ${CMAKE_CURRENT_BINARY_DIR}/inc
            ${LLVM_INCLUDE_DIRS}
        )
        target_link_libraries(hir_backend_parity_test PRIVATE ${LLVM_LDFLAGS_LIST} ${LLVM_LIBS_LIST} ${LLVM_SYSTEM_LIBS_LIST})
        add_test(NAME hir_backend_parity_test COMMAND hir_backend_parity_test)
        set_tests_properties(hir_backend_parity_test PROPERTIES
            TIMEOUT 60
            PASS_REGULAR_EXPRESSION "PASS: hir_backend_parity_test"
        )
        add_executable(hir_opt_test
            tests/hir/hir_opt_test.cpp
            lib/hir/flow_env.cpp
            lib/hir/hir_elaborator.cpp
            lib/hir/hir_verifier.cpp
            lib/hir/hir_eraser.cpp
            lib/hir/hir_opt.cpp
            lib/hir/hir_lower_llvm.cpp
            lib/hir/hir_lower_vm.cpp
        )
        target_compile_definitions(hir_opt_test PRIVATE ESHKOL_LLVM_BACKEND_ENABLED)
        target_include_directories(hir_opt_test PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/inc
            ${CMAKE_CURRENT_BINARY_DIR}/inc
            ${LLVM_INCLUDE_DIRS}
        )
        target_link_libraries(hir_opt_test PRIVATE ${LLVM_LDFLAGS_LIST} ${LLVM_LIBS_LIST} ${LLVM_SYSTEM_LIBS_LIST})
        add_test(NAME hir_opt_test COMMAND hir_opt_test)
        set_tests_properties(hir_opt_test PROPERTIES
            TIMEOUT 60
            PASS_REGULAR_EXPRESSION "PASS: hir_opt_test"
        )
        add_executable(hir_exec_differential_test
            tests/hir/hir_exec_differential_test.cpp
        )
        target_compile_definitions(hir_exec_differential_test PRIVATE ESHKOL_LLVM_BACKEND_ENABLED)
        target_include_directories(hir_exec_differential_test PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/inc
            ${CMAKE_CURRENT_BINARY_DIR}/inc
            ${LLVM_INCLUDE_DIRS}
        )
        if(TARGET eshkol-vm-static)
            target_compile_definitions(hir_exec_differential_test PRIVATE ESHKOL_HIR_TEST_HAS_PRODUCTION_VM=1)
            target_link_libraries(hir_exec_differential_test PRIVATE eshkol-static eshkol-vm-static ${LLVM_LDFLAGS_LIST} ${LLVM_LIBS_LIST} ${LLVM_SYSTEM_LIBS_LIST})
        else()
            target_link_libraries(hir_exec_differential_test PRIVATE eshkol-static ${LLVM_LDFLAGS_LIST} ${LLVM_LIBS_LIST} ${LLVM_SYSTEM_LIBS_LIST})
        endif()
        add_test(NAME hir_exec_differential_test COMMAND hir_exec_differential_test)
        set_tests_properties(hir_exec_differential_test PROPERTIES
            TIMEOUT 60
            PASS_REGULAR_EXPRESSION "PASS: hir_exec_differential_test"
        )
        if(TARGET eshkol-vm-static AND NOT WIN32)
            add_executable(mir_c11_differential_test
                tests/mir/mir_c11_differential_test.cpp
            )
            target_compile_definitions(mir_c11_differential_test PRIVATE
                ESHKOL_SOURCE_INC_DIR="${CMAKE_CURRENT_SOURCE_DIR}/inc"
            )
            target_include_directories(mir_c11_differential_test PRIVATE
                ${CMAKE_CURRENT_SOURCE_DIR}/inc
                ${CMAKE_CURRENT_BINARY_DIR}/inc
            )
            target_link_libraries(mir_c11_differential_test PRIVATE eshkol-static eshkol-vm-static ${LLVM_LDFLAGS_LIST} ${LLVM_LIBS_LIST} ${LLVM_SYSTEM_LIBS_LIST})
            add_test(NAME mir_c11_differential_test COMMAND mir_c11_differential_test)
            set_tests_properties(mir_c11_differential_test PROPERTIES
                TIMEOUT 120
                PASS_REGULAR_EXPRESSION "PASS: mir_c11_differential_test"
            )
        endif()
    endif()
    add_test(NAME zx_compact_extract_jit
        COMMAND $<TARGET_FILE:eshkol-run> -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/zx_compact_extract_test.esk"
                -L"${CMAKE_CURRENT_BINARY_DIR}")
    set_tests_properties(zx_compact_extract_jit PROPERTIES
        TIMEOUT 180
        ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_JIT_CACHE=0"
        PASS_REGULAR_EXPRESSION "PASS: zx_compact_extract_test"
        FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|error:|Unhandled exception|LLVM module verification failed|fatal signal")
    add_test(NAME groebner_triangular_jit
        COMMAND $<TARGET_FILE:eshkol-run> -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/groebner_triangular_test.esk"
                -L"${CMAKE_CURRENT_BINARY_DIR}")
    add_test(NAME groebner_triangular_aot COMMAND ${CMAKE_COMMAND}
        "-DESHKOL_RUN=$<TARGET_FILE:eshkol-run>"
        "-DESHKOL_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/groebner_triangular_test.esk"
        "-DESHKOL_BINARY=${CMAKE_CURRENT_BINARY_DIR}/groebner_triangular_aot${CMAKE_EXECUTABLE_SUFFIX}"
        "-DESHKOL_LINK_DIR=${CMAKE_CURRENT_BINARY_DIR}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_stdlib_aot.cmake")
    set_tests_properties(groebner_triangular_jit groebner_triangular_aot PROPERTIES
        TIMEOUT 180
        ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_JIT_CACHE=0"
        PASS_REGULAR_EXPRESSION "PASS: groebner_triangular_test"
        FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|error:|Unhandled exception|LLVM module verification failed|fatal signal")
    add_test(NAME blc_coupled_field_jit
        COMMAND $<TARGET_FILE:eshkol-run> -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/blc_coupled_field_test.esk"
                -L"${CMAKE_CURRENT_BINARY_DIR}")
    add_test(NAME blc_coupled_field_aot COMMAND ${CMAKE_COMMAND}
        "-DESHKOL_RUN=$<TARGET_FILE:eshkol-run>"
        "-DESHKOL_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/blc_coupled_field_test.esk"
        "-DESHKOL_BINARY=${CMAKE_CURRENT_BINARY_DIR}/blc_coupled_field_aot${CMAKE_EXECUTABLE_SUFFIX}"
        "-DESHKOL_LINK_DIR=${CMAKE_CURRENT_BINARY_DIR}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_stdlib_aot.cmake")
    set_tests_properties(blc_coupled_field_jit blc_coupled_field_aot PROPERTIES
        TIMEOUT 180
        ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_JIT_CACHE=0"
        PASS_REGULAR_EXPRESSION "RESULT: PASS"
        FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|error:|Unhandled exception|LLVM module verification failed|fatal signal")
    add_test(NAME fermion_transfer_jit
        COMMAND $<TARGET_FILE:eshkol-run> -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/fermion_transfer_test.esk"
                -L"${CMAKE_CURRENT_BINARY_DIR}")
    add_test(NAME fermion_transfer_aot COMMAND ${CMAKE_COMMAND}
        "-DESHKOL_RUN=$<TARGET_FILE:eshkol-run>"
        "-DESHKOL_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/fermion_transfer_test.esk"
        "-DESHKOL_BINARY=${CMAKE_CURRENT_BINARY_DIR}/fermion_transfer_aot${CMAKE_EXECUTABLE_SUFFIX}"
        "-DESHKOL_LINK_DIR=${CMAKE_CURRENT_BINARY_DIR}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_stdlib_aot.cmake")
    set_tests_properties(fermion_transfer_jit fermion_transfer_aot PROPERTIES
        TIMEOUT 180
        ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_JIT_CACHE=0"
        PASS_REGULAR_EXPRESSION "RESULT: PASS"
        FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|error:|Unhandled exception|LLVM module verification failed|fatal signal")
    add_test(NAME matrix_pi_jit
        COMMAND $<TARGET_FILE:eshkol-run> -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/matrix_pi_test.esk"
                -L"${CMAKE_CURRENT_BINARY_DIR}")
    add_test(NAME matrix_pi_aot COMMAND ${CMAKE_COMMAND}
        "-DESHKOL_RUN=$<TARGET_FILE:eshkol-run>"
        "-DESHKOL_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/matrix_pi_test.esk"
        "-DESHKOL_BINARY=${CMAKE_CURRENT_BINARY_DIR}/matrix_pi_aot${CMAKE_EXECUTABLE_SUFFIX}"
        "-DESHKOL_LINK_DIR=${CMAKE_CURRENT_BINARY_DIR}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_stdlib_aot.cmake")
    set_tests_properties(matrix_pi_jit matrix_pi_aot PROPERTIES
        TIMEOUT 180
        ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_JIT_CACHE=0"
        PASS_REGULAR_EXPRESSION "RESULT: PASS"
        FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|error:|Unhandled exception|LLVM module verification failed|fatal signal")
    add_test(NAME blc_futamura_residual_jit
        COMMAND $<TARGET_FILE:eshkol-run> -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/blc_futamura_residual_test.esk"
                -L"${CMAKE_CURRENT_BINARY_DIR}")
    add_test(NAME blc_futamura_residual_aot COMMAND ${CMAKE_COMMAND}
        "-DESHKOL_RUN=$<TARGET_FILE:eshkol-run>"
        "-DESHKOL_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/blc_futamura_residual_test.esk"
        "-DESHKOL_BINARY=${CMAKE_CURRENT_BINARY_DIR}/blc_futamura_residual_aot${CMAKE_EXECUTABLE_SUFFIX}"
        "-DESHKOL_LINK_DIR=${CMAKE_CURRENT_BINARY_DIR}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_stdlib_aot.cmake")
    set_tests_properties(blc_futamura_residual_jit blc_futamura_residual_aot PROPERTIES
        TIMEOUT 180
        ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_BLC_FIXTURE_DIR=${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/blc;ESHKOL_JIT_CACHE=0"
        PASS_REGULAR_EXPRESSION "RESULT: PASS"
        FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|error:|Unhandled exception|LLVM module verification failed|fatal signal")
    add_test(NAME eshkol_machine_jit
        COMMAND $<TARGET_FILE:eshkol-run> -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/machine/eshkol_machine_test.esk"
                -L"${CMAKE_CURRENT_BINARY_DIR}")
    add_test(NAME eshkol_machine_aot COMMAND ${CMAKE_COMMAND}
        "-DESHKOL_RUN=$<TARGET_FILE:eshkol-run>"
        "-DESHKOL_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/tests/machine/eshkol_machine_test.esk"
        "-DESHKOL_BINARY=${CMAKE_CURRENT_BINARY_DIR}/eshkol_machine_aot${CMAKE_EXECUTABLE_SUFFIX}"
        "-DESHKOL_LINK_DIR=${CMAKE_CURRENT_BINARY_DIR}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_stdlib_aot.cmake")
    set_tests_properties(eshkol_machine_jit eshkol_machine_aot PROPERTIES
        TIMEOUT 180
        ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_PLATFORM_DISPLAY=offscreen;ESHKOL_JIT_CACHE=0"
        PASS_REGULAR_EXPRESSION "RESULT: PASS"
        FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|error:|Unhandled exception|LLVM module verification failed|fatal signal")
    add_test(NAME media_audio_jit
        COMMAND $<TARGET_FILE:eshkol-run> -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/media/media_audio_test.esk"
                -L"${CMAKE_CURRENT_BINARY_DIR}")
    add_test(NAME media_audio_aot COMMAND ${CMAKE_COMMAND}
        "-DESHKOL_RUN=$<TARGET_FILE:eshkol-run>"
        "-DESHKOL_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/tests/media/media_audio_test.esk"
        "-DESHKOL_BINARY=${CMAKE_CURRENT_BINARY_DIR}/media_audio_aot${CMAKE_EXECUTABLE_SUFFIX}"
        "-DESHKOL_LINK_DIR=${CMAKE_CURRENT_BINARY_DIR}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_stdlib_aot.cmake")
    set_tests_properties(media_audio_jit media_audio_aot PROPERTIES
        TIMEOUT 180
        ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_PLATFORM_AUDIO=null;ESHKOL_PLATFORM_MIDI=loopback;ESHKOL_JIT_CACHE=0"
        PASS_REGULAR_EXPRESSION "RESULT: PASS"
        FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|error:|Unhandled exception|LLVM module verification failed|fatal signal")
    add_test(NAME eshkol_machine_interactive_jit
        COMMAND $<TARGET_FILE:eshkol-run> -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/machine/eshkol_machine_interactive_test.esk"
                -L"${CMAKE_CURRENT_BINARY_DIR}")
    add_test(NAME eshkol_machine_interactive_aot COMMAND ${CMAKE_COMMAND}
        "-DESHKOL_RUN=$<TARGET_FILE:eshkol-run>"
        "-DESHKOL_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/tests/machine/eshkol_machine_interactive_test.esk"
        "-DESHKOL_BINARY=${CMAKE_CURRENT_BINARY_DIR}/eshkol_machine_interactive_aot${CMAKE_EXECUTABLE_SUFFIX}"
        "-DESHKOL_LINK_DIR=${CMAKE_CURRENT_BINARY_DIR}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_stdlib_aot.cmake")
    set_tests_properties(eshkol_machine_interactive_jit eshkol_machine_interactive_aot PROPERTIES
        TIMEOUT 180
        ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_PLATFORM_DISPLAY=offscreen;ESHKOL_JIT_CACHE=0"
        PASS_REGULAR_EXPRESSION "RESULT: PASS"
        FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|error:|Unhandled exception|LLVM module verification failed|fatal signal")
    add_test(NAME eshkol_machine_shader_jit
        COMMAND $<TARGET_FILE:eshkol-run> -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/machine/eshkol_machine_shader_test.esk"
                -L"${CMAKE_CURRENT_BINARY_DIR}")
    add_test(NAME eshkol_machine_shader_aot COMMAND ${CMAKE_COMMAND}
        "-DESHKOL_RUN=$<TARGET_FILE:eshkol-run>"
        "-DESHKOL_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/tests/machine/eshkol_machine_shader_test.esk"
        "-DESHKOL_BINARY=${CMAKE_CURRENT_BINARY_DIR}/eshkol_machine_shader_aot${CMAKE_EXECUTABLE_SUFFIX}"
        "-DESHKOL_LINK_DIR=${CMAKE_CURRENT_BINARY_DIR}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_stdlib_aot.cmake")
    set_tests_properties(eshkol_machine_shader_jit eshkol_machine_shader_aot PROPERTIES
        TIMEOUT 180
        ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_PLATFORM_DISPLAY=offscreen;ESHKOL_JIT_CACHE=0"
        PASS_REGULAR_EXPRESSION "RESULT: PASS"
        FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|error:|Unhandled exception|LLVM module verification failed|fatal signal")
    add_test(NAME eshkol_machine_inspector_jit
        COMMAND $<TARGET_FILE:eshkol-run> -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/machine/eshkol_machine_inspector_test.esk"
                -L"${CMAKE_CURRENT_BINARY_DIR}")
    add_test(NAME eshkol_machine_inspector_aot COMMAND ${CMAKE_COMMAND}
        "-DESHKOL_RUN=$<TARGET_FILE:eshkol-run>"
        "-DESHKOL_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/tests/machine/eshkol_machine_inspector_test.esk"
        "-DESHKOL_BINARY=${CMAKE_CURRENT_BINARY_DIR}/eshkol_machine_inspector_aot${CMAKE_EXECUTABLE_SUFFIX}"
        "-DESHKOL_LINK_DIR=${CMAKE_CURRENT_BINARY_DIR}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_stdlib_aot.cmake")
    set_tests_properties(eshkol_machine_inspector_jit eshkol_machine_inspector_aot PROPERTIES
        TIMEOUT 180
        ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_PLATFORM_DISPLAY=offscreen;ESHKOL_JIT_CACHE=0"
        PASS_REGULAR_EXPRESSION "RESULT: PASS"
        FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|error:|Unhandled exception|LLVM module verification failed|fatal signal")
    if(TARGET eshkol-vm-standalone-test)
        add_test(NAME vm_nested_tensor_ad_vm
            COMMAND $<TARGET_FILE:eshkol-vm-standalone-test> "${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/vm_nested_tensor_ad_test.esk")
        set_tests_properties(vm_nested_tensor_ad_vm PROPERTIES
            TIMEOUT 120
            PASS_REGULAR_EXPRESSION "RESULT: PASS"
            FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|ERROR:|unhandled exception")
        add_test(NAME vm_portable_tail_transfer_vm
            COMMAND $<TARGET_FILE:eshkol-vm-standalone-test> "${CMAKE_CURRENT_SOURCE_DIR}/tests/vm/vm_portable_tail_transfer_test.esk")
        set_tests_properties(vm_portable_tail_transfer_vm PROPERTIES
            TIMEOUT 120
            PASS_REGULAR_EXPRESSION "RESULT: PASS"
            FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|ERROR:|unhandled exception")
    endif()
    if(NOT WIN32)
        add_test(NAME cold_embedding_sdk_install_test
            COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/cold_embedding_sdk_install_test.sh"
                         "${CMAKE_CURRENT_BINARY_DIR}")
        set_tests_properties(cold_embedding_sdk_install_test PROPERTIES
            TIMEOUT 180
            PASS_REGULAR_EXPRESSION "RESULT: PASS")
    endif()
    add_test(NAME ring_bridge_jit
        COMMAND $<TARGET_FILE:eshkol-run> -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/ring_bridge_test.esk"
                -L"${CMAKE_CURRENT_BINARY_DIR}")
    add_test(NAME ring_bridge_aot COMMAND ${CMAKE_COMMAND}
        "-DESHKOL_RUN=$<TARGET_FILE:eshkol-run>"
        "-DESHKOL_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/ring_bridge_test.esk"
        "-DESHKOL_BINARY=${CMAKE_CURRENT_BINARY_DIR}/ring_bridge_aot${CMAKE_EXECUTABLE_SUFFIX}"
        "-DESHKOL_LINK_DIR=${CMAKE_CURRENT_BINARY_DIR}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_stdlib_aot.cmake")
    set_tests_properties(ring_bridge_jit ring_bridge_aot PROPERTIES
        TIMEOUT 180
        ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_JIT_CACHE=0"
        PASS_REGULAR_EXPRESSION "RESULT: PASS"
        FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|error:|Unhandled exception|LLVM module verification failed|fatal signal")
    add_test(NAME python_cabi_interop_test
        COMMAND python3 "${CMAKE_CURRENT_SOURCE_DIR}/tests/interop/python_cabi_interop_test.py"
                --eshkol-run "$<TARGET_FILE:eshkol-run>"
                --build-dir "${CMAKE_CURRENT_BINARY_DIR}"
                --lib-dir "${CMAKE_CURRENT_SOURCE_DIR}/lib")
    set_tests_properties(python_cabi_interop_test PROPERTIES
        TIMEOUT 180
        PASS_REGULAR_EXPRESSION "RESULT: PASS"
        FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|Traceback")
    add_test(NAME validated_analysis_jit
        COMMAND $<TARGET_FILE:eshkol-run> -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/validated_analysis_test.esk"
                -L"${CMAKE_CURRENT_BINARY_DIR}")
    add_test(NAME validated_analysis_aot COMMAND ${CMAKE_COMMAND}
        "-DESHKOL_RUN=$<TARGET_FILE:eshkol-run>"
        "-DESHKOL_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/validated_analysis_test.esk"
        "-DESHKOL_BINARY=${CMAKE_CURRENT_BINARY_DIR}/validated_analysis_aot${CMAKE_EXECUTABLE_SUFFIX}"
        "-DESHKOL_LINK_DIR=${CMAKE_CURRENT_BINARY_DIR}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_stdlib_aot.cmake")
    set_tests_properties(validated_analysis_jit validated_analysis_aot PROPERTIES
        TIMEOUT 180
        ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_JIT_CACHE=0"
        PASS_REGULAR_EXPRESSION "RESULT: PASS"
        FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|error:|Unhandled exception|LLVM module verification failed|fatal signal")
    add_test(NAME zariski_scheme_jit
        COMMAND $<TARGET_FILE:eshkol-run> -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/zariski_scheme_test.esk"
                -L"${CMAKE_CURRENT_BINARY_DIR}")
    add_test(NAME zariski_scheme_aot COMMAND ${CMAKE_COMMAND}
        "-DESHKOL_RUN=$<TARGET_FILE:eshkol-run>"
        "-DESHKOL_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/zariski_scheme_test.esk"
        "-DESHKOL_BINARY=${CMAKE_CURRENT_BINARY_DIR}/zariski_scheme_aot${CMAKE_EXECUTABLE_SUFFIX}"
        "-DESHKOL_LINK_DIR=${CMAKE_CURRENT_BINARY_DIR}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_stdlib_aot.cmake")
    set_tests_properties(zariski_scheme_jit zariski_scheme_aot PROPERTIES
        TIMEOUT 180
        ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_JIT_CACHE=0"
        PASS_REGULAR_EXPRESSION "RESULT: PASS"
        FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|error:|Unhandled exception|LLVM module verification failed|fatal signal")
    add_test(NAME c_embedding_sdk_test
        COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/tests/interop/c_embedding_sdk_test.sh"
                "$<TARGET_FILE:eshkol-run>"
                "${CMAKE_CURRENT_BINARY_DIR}"
                "${CMAKE_CURRENT_SOURCE_DIR}")
    set_tests_properties(c_embedding_sdk_test PROPERTIES
        TIMEOUT 180
        PASS_REGULAR_EXPRESSION "RESULT: PASS"
        FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL")
    add_test(NAME core_uncovered_modules_jit
        COMMAND $<TARGET_FILE:eshkol-run> -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/core_uncovered_modules_test.esk"
                -L"${CMAKE_CURRENT_BINARY_DIR}")
    add_test(NAME core_uncovered_modules_aot COMMAND ${CMAKE_COMMAND}
        "-DESHKOL_RUN=$<TARGET_FILE:eshkol-run>"
        "-DESHKOL_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/core_uncovered_modules_test.esk"
        "-DESHKOL_BINARY=${CMAKE_CURRENT_BINARY_DIR}/core_uncovered_modules_aot${CMAKE_EXECUTABLE_SUFFIX}"
        "-DESHKOL_LINK_DIR=${CMAKE_CURRENT_BINARY_DIR}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_stdlib_aot.cmake")
    set_tests_properties(core_uncovered_modules_jit core_uncovered_modules_aot PROPERTIES
        TIMEOUT 180
        ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_JIT_CACHE=0"
        PASS_REGULAR_EXPRESSION "RESULT: PASS"
        FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|error:|Unhandled exception|LLVM module verification failed|fatal signal")
endif()

if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run)
    set(_unregistered_esk_tests
        "backprop_basic_jit:tests/autodiff/reverse/backprop_basic_test.esk"
        "closure_edge_jit:tests/closures/closure_edge_test.esk"
        "curried_chain_depth_jit:tests/closures/curried_chain_depth_test.esk"
        "shared_mutable_capture_jit:tests/closures/shared_mutable_capture_test.esk"
        "tco_loop_capture_jit:tests/closures/tco_loop_capture_test.esk"
        "hash_compound_key_jit:tests/collections/hash_compound_key_test.esk"
        "tensor_rank_length_jit:tests/collections/tensor_rank_length_test.esk"
        "load_relative_subdir_jit:tests/load/load_relative_subdir_test.esk"
        "nested_ellipsis_jit:tests/metaprog/nested_ellipsis_test.esk"
        "firstclass_predicate_jit:tests/predicates/firstclass_predicate_test.esk"
        "empty_string_ops_jit:tests/string/empty_string_ops_test.esk"
        "list_to_string_unicode_jit:tests/string/list_to_string_unicode_test.esk"
        "string_boundary_jit:tests/string/string_boundary_test.esk"
        "string_ops_jit:tests/string/string_ops_test.esk"
        "tensor_norm_jit:tests/v1_3_edge_cases/tensor_norm_test.esk"
        "with_region_reclaims_jit:tests/v1_3_edge_cases/with_region_reclaims_test.esk"
    )
    foreach(_entry IN LISTS _unregistered_esk_tests)
        string(REPLACE ":" ";" _parts "${_entry}")
        list(GET _parts 0 _tname)
        list(GET _parts 1 _trel)
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${_trel}")
            add_test(NAME ${_tname}
                COMMAND $<TARGET_FILE:eshkol-run> -r "${CMAKE_CURRENT_SOURCE_DIR}/${_trel}"
                        -L"${CMAKE_CURRENT_BINARY_DIR}")
            set_tests_properties(${_tname} PROPERTIES
                WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
                TIMEOUT 180
                ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_JIT_CACHE=0"
                FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|Unhandled exception|LLVM module verification failed|fatal signal")
        endif()
    endforeach()

    if(Python3_EXECUTABLE AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/codegen/known_proc_specialization_test.py")
        add_test(NAME known_proc_specialization_test
            COMMAND "${Python3_EXECUTABLE}"
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/codegen/known_proc_specialization_test.py"
                "$<TARGET_FILE:eshkol-run>")
        set_tests_properties(known_proc_specialization_test PROPERTIES
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
            TIMEOUT 180
            ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib")
    endif()

    if(Python3_EXECUTABLE AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/codegen/known_proc_forwarding_test.py")
        add_test(NAME known_proc_forwarding_test
            COMMAND "${Python3_EXECUTABLE}"
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/codegen/known_proc_forwarding_test.py"
                "$<TARGET_FILE:eshkol-run>")
        set_tests_properties(known_proc_forwarding_test PROPERTIES
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
            TIMEOUT 180
            ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib")
    endif()

    if(Python3_EXECUTABLE AND TARGET eshkol-vm-standalone-test AND
       EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/test_depfile_and_object_link.py")
        add_test(NAME depfile_and_object_link_test
            COMMAND "${Python3_EXECUTABLE}" -m unittest
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/test_depfile_and_object_link.py")
        set_tests_properties(depfile_and_object_link_test PROPERTIES
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
            TIMEOUT 180
            ENVIRONMENT "BUILD_DIR=${CMAKE_CURRENT_BINARY_DIR};ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib")
    endif()

    if(Python3_EXECUTABLE AND TARGET eshkol-vm-standalone-test AND
       EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/test_dtoa_engine_parity.py")
        add_test(NAME dtoa_engine_parity_test
            COMMAND "${Python3_EXECUTABLE}" -m unittest
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/test_dtoa_engine_parity.py")
        set_tests_properties(dtoa_engine_parity_test PROPERTIES
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
            TIMEOUT 180
            ENVIRONMENT "BUILD_DIR=${CMAKE_CURRENT_BINARY_DIR};ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib")
    endif()

    if(Python3_EXECUTABLE AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/xla/test_floor_builtin_plan.py")
        add_test(NAME xla_floor_builtin_plan_test
            COMMAND "${Python3_EXECUTABLE}" -m unittest
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/xla/test_floor_builtin_plan.py")
        set_tests_properties(xla_floor_builtin_plan_test PROPERTIES
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
            TIMEOUT 120)
    endif()

    if(NOT WIN32 AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/memory/heap_limit_fail_closed_test.sh")
        add_test(NAME heap_limit_fail_closed_test
            COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/tests/memory/heap_limit_fail_closed_test.sh")
        set_tests_properties(heap_limit_fail_closed_test PROPERTIES
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
            TIMEOUT 180
            ENVIRONMENT "BUILD_DIR=${CMAKE_CURRENT_BINARY_DIR};ESHKOL_RUN=$<TARGET_FILE:eshkol-run>;ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib")
    endif()

    if(NOT WIN32 AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/v1_3_edge_cases/source_span_type_error_test.sh")
        add_test(NAME source_span_type_error_test
            COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/tests/v1_3_edge_cases/source_span_type_error_test.sh")
        set_tests_properties(source_span_type_error_test PROPERTIES
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
            TIMEOUT 180
            ENVIRONMENT "BUILD_DIR=${CMAKE_CURRENT_BINARY_DIR};ESHKOL_RUN=$<TARGET_FILE:eshkol-run>;ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib")
    endif()
endif()

if(ESHKOL_BUILD_TESTS)
    add_test(NAME ctest_exit_contract
        COMMAND "${Python3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/ctest_exit/verify.py"
            "${CMAKE_COMMAND}" "${CMAKE_CTEST_COMMAND}"
            "${CMAKE_CURRENT_BINARY_DIR}/ctest-exit-fixture")
    eshkol_check_test_exits()
endif()
