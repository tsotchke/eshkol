# The managed-resource registry has no LLVM or arena dependency. Exercise its
# lifecycle and concurrency contract without linking the compiler aggregate.
if(ESHKOL_BUILD_TESTS AND UNIX)
    find_package(Threads REQUIRED)
    add_executable(eshkol-subprocess-stream-test
        tests/agent/subprocess_stream_test.c
        lib/agent/c/agent_subprocess.c
        lib/core/resource_lease.c
        lib/core/event_loop.c
        ${ESHKOL_EVENT_LOOP_SRC}
        lib/core/runtime_handle.cpp)
    target_compile_features(eshkol-subprocess-stream-test PRIVATE c_std_11 cxx_std_17)
    target_compile_definitions(eshkol-subprocess-stream-test PRIVATE _GNU_SOURCE)
    target_include_directories(eshkol-subprocess-stream-test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    target_link_libraries(eshkol-subprocess-stream-test PRIVATE Threads::Threads)
    if(APPLE)
        target_link_options(eshkol-subprocess-stream-test PRIVATE
            "-Wl,-U,_eshkol_capability_enforce"
            "-Wl,-U,_eshkol_capability_runtime_is_active")
    endif()
    add_test(NAME agent-subprocess-stream COMMAND eshkol-subprocess-stream-test)
    set_tests_properties(agent-subprocess-stream PROPERTIES
        TIMEOUT 60 LABELS "resource;subprocess;stream")

    add_executable(eshkol-subprocess-sandbox-test
        tests/agent/subprocess_sandbox_test.c
        lib/agent/c/agent_subprocess.c
        lib/core/capability_policy.cpp
        lib/core/resource_lease.c
        lib/core/event_loop.c
        ${ESHKOL_EVENT_LOOP_SRC}
        lib/core/runtime_handle.cpp)
    target_compile_features(eshkol-subprocess-sandbox-test PRIVATE c_std_11 cxx_std_17)
    target_compile_definitions(eshkol-subprocess-sandbox-test PRIVATE _GNU_SOURCE)
    target_include_directories(eshkol-subprocess-sandbox-test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    target_link_libraries(eshkol-subprocess-sandbox-test PRIVATE Threads::Threads)
    if(APPLE)
        target_link_options(eshkol-subprocess-sandbox-test PRIVATE "-Wl,-U,_eshkol_capability_enforce")
    endif()
    add_test(NAME agent-subprocess-sandbox COMMAND eshkol-subprocess-sandbox-test)
    set_tests_properties(agent-subprocess-sandbox PROPERTIES
        TIMEOUT 60 LABELS "resource;subprocess;security")
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        add_executable(eshkol-subprocess-stream-watch-failure-test
            tests/agent/subprocess_stream_watch_failure_test.c
            lib/agent/c/agent_subprocess.c lib/core/resource_lease.c
            lib/core/event_loop.c ${ESHKOL_EVENT_LOOP_SRC} lib/core/runtime_handle.cpp)
        target_compile_features(eshkol-subprocess-stream-watch-failure-test PRIVATE c_std_11 cxx_std_17)
        target_compile_definitions(eshkol-subprocess-stream-watch-failure-test PRIVATE _GNU_SOURCE)
        target_include_directories(eshkol-subprocess-stream-watch-failure-test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/inc)
        target_link_libraries(eshkol-subprocess-stream-watch-failure-test PRIVATE Threads::Threads)
        target_link_options(eshkol-subprocess-stream-watch-failure-test PRIVATE "-Wl,--wrap=eshkol_event_loop_remove")
        add_test(NAME agent-subprocess-stream-watch-failure COMMAND eshkol-subprocess-stream-watch-failure-test)
        set_tests_properties(agent-subprocess-stream-watch-failure PROPERTIES
            TIMEOUT 15 LABELS "resource;subprocess;stream;cleanup")
    endif()
endif()

# Shared explicit-loop ownership, cancellation and cleanup-completion contract.
if(ESHKOL_BUILD_TESTS AND UNIX)
    add_executable(resource_explicit_loop_test
        tests/core/resource_explicit_loop_test.c lib/core/resource_lease.c
        lib/core/event_loop.c ${ESHKOL_EVENT_LOOP_SRC} lib/core/runtime_handle.cpp)
    target_compile_features(resource_explicit_loop_test PRIVATE c_std_11 cxx_std_17)
    target_compile_definitions(resource_explicit_loop_test PRIVATE _GNU_SOURCE ESHKOL_RESOURCE_TESTING)
    target_include_directories(resource_explicit_loop_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    target_link_libraries(resource_explicit_loop_test PRIVATE Threads::Threads)
    add_test(NAME resource_explicit_loop_test COMMAND resource_explicit_loop_test)
    set_tests_properties(resource_explicit_loop_test PROPERTIES TIMEOUT 30 LABELS "resource;ipc")
endif()

# Unix-domain stream socket implementation acceptance. Native and public
# compiler cases run in the default suite against the production implementation.
if(ESHKOL_BUILD_TESTS AND UNIX)
    find_package(Threads REQUIRED)
    add_executable(eshkol-unix-stream-socket-stream-test
        tests/agent/unix_socket_stream_test.c
        lib/agent/c/agent_unix_socket_stream.c
        lib/core/resource_lease.c lib/core/runtime_handle.cpp
        lib/core/event_loop.c ${ESHKOL_EVENT_LOOP_SRC})
    target_compile_features(eshkol-unix-stream-socket-stream-test PRIVATE c_std_11 cxx_std_17)
    target_compile_definitions(eshkol-unix-stream-socket-stream-test PRIVATE _GNU_SOURCE)
    target_include_directories(eshkol-unix-stream-socket-stream-test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    target_link_libraries(eshkol-unix-stream-socket-stream-test PRIVATE Threads::Threads)

    # Observation DSO never interposes connect. Darwin's private-path pending
    # control is a separate DSO, loaded only by the three pending cases.
    add_library(eshkol-unix-socket-fixture SHARED tests/agent/unix_socket_stream_fixture_support.c)
    target_compile_features(eshkol-unix-socket-fixture PRIVATE c_std_11)
    target_link_libraries(eshkol-unix-socket-fixture PRIVATE ${CMAKE_DL_LIBS})
    if(APPLE)
        add_library(eshkol-unix-socket-pending-control SHARED
            tests/agent/unix_socket_stream_pending_control.c)
        target_compile_features(eshkol-unix-socket-pending-control PRIVATE c_std_11)
        set(ESHKOL_SOCKET_PENDING_CONTROL_ARGS --control-library
            $<TARGET_FILE:eshkol-unix-socket-pending-control>)
    endif()
    target_link_libraries(eshkol-unix-stream-socket-stream-test PRIVATE eshkol-unix-socket-fixture)
    find_program(ESHKOL_SOCKET_CHIBI_SCHEME NAMES chibi-scheme)
    if(ESHKOL_SOCKET_CHIBI_SCHEME)
        add_test(NAME agent-unix-stream-socket-wrapper-unit
            COMMAND ${ESHKOL_SOCKET_CHIBI_SCHEME} -q
                ${CMAKE_CURRENT_SOURCE_DIR}/tests/agent/unix_socket_stream_wrapper_contract_test.scm
                ${CMAKE_CURRENT_SOURCE_DIR})
        set_tests_properties(agent-unix-stream-socket-wrapper-unit PROPERTIES
            TIMEOUT 20 LABELS "resource;socket;wrapper-unit")
    endif()
    find_package(Python3 QUIET COMPONENTS Interpreter)
    if(Python3_Interpreter_FOUND)
        add_test(NAME agent-unix-stream-socket-host-refusal
            COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/tests/agent/test_unix_socket_unsupported.py
                --source-dir ${CMAKE_CURRENT_SOURCE_DIR}
                --cc ${CMAKE_C_COMPILER}
                --work-root ${CMAKE_CURRENT_BINARY_DIR}/qualification/socket-host-refusal)
        set_tests_properties(agent-unix-stream-socket-host-refusal PROPERTIES
            TIMEOUT 120 LABELS "resource;socket;source-contract")
        add_test(NAME agent-unix-stream-socket-runner-oracle
            COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/tests/agent/unix_socket_stream_runner_contract_test.py
                --source-dir ${CMAKE_CURRENT_SOURCE_DIR}
                --work-root ${CMAKE_CURRENT_BINARY_DIR}/qualification/socket-runner-oracle)
        set_tests_properties(agent-unix-stream-socket-runner-oracle PROPERTIES
            TIMEOUT 30 LABELS "resource;socket;metadata")
    endif()
    add_test(NAME agent-unix-stream-socket-peer-fixture
        COMMAND eshkol-unix-stream-socket-stream-test --peer-fixture-selftest)
    set_tests_properties(agent-unix-stream-socket-peer-fixture PROPERTIES
        TIMEOUT 10 LABELS "resource;socket;fixture")
    if(APPLE)
        set_tests_properties(agent-unix-stream-socket-peer-fixture PROPERTIES ENVIRONMENT
            "DYLD_INSERT_LIBRARIES=$<TARGET_FILE:eshkol-unix-socket-pending-control>")
    endif()
    set(ESHKOL_IPC_UNIX_CASES
        connect_accept partial_slow_peer peer_close_epipe deadline_accept
        deadline_connect cancellation nul_and_large_payload descriptor_count_check
        capability_denial path_lifecycle destination_errors connect_cancellation
        capability_revocation loop_lifetime zero_budget)
    foreach(case_name ${ESHKOL_IPC_UNIX_CASES})
        add_test(NAME ipc-unix-${case_name}
            COMMAND eshkol-unix-stream-socket-stream-test ${case_name}
                ${CMAKE_BINARY_DIR}/ipc-unix-scratch)
        set_tests_properties(ipc-unix-${case_name} PROPERTIES
            LABELS "resource;socket;native" TIMEOUT 150)
    endforeach()

    if(APPLE)
        foreach(case_name deadline_connect connect_cancellation zero_budget)
            set_tests_properties(ipc-unix-${case_name} PROPERTIES ENVIRONMENT
                "DYLD_INSERT_LIBRARIES=$<TARGET_FILE:eshkol-unix-socket-pending-control>")
        endforeach()
    endif()
    add_test(NAME ipc-unix-borrowed_close
        COMMAND eshkol-unix-stream-socket-stream-test borrowed_close)
    set_tests_properties(ipc-unix-borrowed_close PROPERTIES
        LABELS "resource;socket;native" TIMEOUT 150)

    add_executable(eshkol-unix-socket-cleanup-test
        tests/agent/unix_socket_cleanup_test.c lib/agent/c/agent_unix_socket_stream.c
        lib/core/resource_lease.c lib/core/runtime_handle.cpp
        lib/core/event_loop.c ${ESHKOL_EVENT_LOOP_SRC})
    target_compile_features(eshkol-unix-socket-cleanup-test PRIVATE c_std_11 cxx_std_17)
    target_compile_definitions(eshkol-unix-socket-cleanup-test PRIVATE _GNU_SOURCE)
    target_include_directories(eshkol-unix-socket-cleanup-test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    target_link_libraries(eshkol-unix-socket-cleanup-test PRIVATE Threads::Threads)
    add_test(NAME agent-unix-socket-cleanup COMMAND eshkol-unix-socket-cleanup-test)
    set_tests_properties(agent-unix-socket-cleanup PROPERTIES TIMEOUT 30 LABELS "resource;socket;cleanup")
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        add_executable(eshkol-unix-socket-regression-test
            tests/agent/unix_socket_stream_regression_test.c
            lib/agent/c/agent_unix_socket_stream.c lib/core/resource_lease.c
            lib/core/runtime_handle.cpp lib/core/event_loop.c ${ESHKOL_EVENT_LOOP_SRC})
        target_compile_features(eshkol-unix-socket-regression-test PRIVATE c_std_11 cxx_std_17)
        target_compile_definitions(eshkol-unix-socket-regression-test PRIVATE _GNU_SOURCE)
        target_include_directories(eshkol-unix-socket-regression-test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/inc)
        target_link_libraries(eshkol-unix-socket-regression-test PRIVATE Threads::Threads)
        target_link_options(eshkol-unix-socket-regression-test PRIVATE
            -Wl,--wrap=socket -Wl,--wrap=accept4 -Wl,--wrap=recv -Wl,--wrap=send
            -Wl,--wrap=fchmodat -Wl,--wrap=unlinkat -Wl,--wrap=connect -Wl,--wrap=close)
        add_test(NAME agent-unix-socket-regressions COMMAND eshkol-unix-socket-regression-test)
        set_tests_properties(agent-unix-socket-regressions PROPERTIES
            TIMEOUT 30 LABELS "resource;socket;regression")
    endif()

    add_executable(eshkol-unix-stream-socket-contract-test
        tests/agent/unix_socket_stream_contract_test.c
        lib/agent/c/agent_unix_socket_stream.c
        lib/core/resource_lease.c lib/core/runtime_handle.cpp
        lib/core/event_loop.c ${ESHKOL_EVENT_LOOP_SRC})
    target_compile_features(eshkol-unix-stream-socket-contract-test PRIVATE c_std_11 cxx_std_17)
    target_compile_definitions(eshkol-unix-stream-socket-contract-test PRIVATE _GNU_SOURCE)
    target_include_directories(eshkol-unix-stream-socket-contract-test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    target_link_libraries(eshkol-unix-stream-socket-contract-test PRIVATE Threads::Threads)
    add_test(NAME agent-unix-stream-socket-contract COMMAND eshkol-unix-stream-socket-contract-test)
    set_tests_properties(agent-unix-stream-socket-contract PROPERTIES
        TIMEOUT 30 LABELS "resource;socket;contract")
endif()

if(ESHKOL_BUILD_TESTS)
    find_package(Threads REQUIRED)
    add_executable(handle_lifecycle_test
        tests/core/handle_lifecycle_test.cpp
        lib/core/runtime_handle.cpp)
    target_compile_features(handle_lifecycle_test PRIVATE cxx_std_17)
    target_include_directories(handle_lifecycle_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    target_link_libraries(handle_lifecycle_test PRIVATE Threads::Threads)
    add_test(NAME handle_lifecycle_test COMMAND handle_lifecycle_test)
    set_tests_properties(handle_lifecycle_test PROPERTIES
        TIMEOUT 30 LABELS "resource;ownership;concurrency")
    # A C caller must link against the C++ hosted implementation unchanged.
    add_executable(handle_c_api_test
        tests/core/handle_c_api_test.c
        lib/core/runtime_handle.cpp)
    target_compile_features(handle_c_api_test PRIVATE c_std_11 cxx_std_17)
    target_include_directories(handle_c_api_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    target_link_libraries(handle_c_api_test PRIVATE Threads::Threads)
    add_test(NAME handle_c_api_test COMMAND handle_c_api_test)
    set_tests_properties(handle_c_api_test PROPERTIES
        TIMEOUT 30 LABELS "resource;ffi")
    # The shared protobuf wire primitives (ONNX export, PJRT compile options)
    # against hand-derived golden vectors from the encoding specification.
    add_executable(protobuf_wire_test tests/core/protobuf_wire_test.c)
    target_compile_features(protobuf_wire_test PRIVATE c_std_11)
    target_include_directories(protobuf_wire_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    add_test(NAME protobuf_wire_test COMMAND protobuf_wire_test)
    set_tests_properties(protobuf_wire_test PROPERTIES
        TIMEOUT 30 LABELS "protobuf;wire"
        PASS_REGULAR_EXPRESSION "PASS: protobuf wire golden vectors")
endif()

if(ESHKOL_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/frame_trace_test.cpp")
    add_executable(frame_trace_test tests/core/frame_trace_test.cpp lib/core/runtime_frame_trace.cpp)
    target_include_directories(frame_trace_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    add_test(NAME frame_trace_test COMMAND frame_trace_test)
endif()

if(ESHKOL_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/resource_limits_test.cpp")
    add_executable(resource_limits_test tests/core/resource_limits_test.cpp)
    target_compile_features(resource_limits_test PRIVATE cxx_std_17)
    target_include_directories(resource_limits_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    eshkol_target_llvm_includes(resource_limits_test)
    if(LLVM_LIBRARY_DIRS)
        target_link_directories(resource_limits_test PRIVATE ${LLVM_LIBRARY_DIRS})
    endif()
    target_link_libraries(resource_limits_test PRIVATE eshkol-static ${ESHKOL_EXTRA_LINK_LIBS} ${LLVM_LIBS_LIST} ${LLVM_SYSTEM_LIBS_LIST})
    add_test(NAME resource_limits_test COMMAND resource_limits_test)
endif()

# SW-10 end-to-end gate: the documented resource-limit environment variables
# actually bound a running program. resource_limits_test above covers the
# configuration layer in-process (parsing, tracking, the check predicates);
# this one drives real eshkol-run / bytecode-VM processes and asserts the
# documented exit status, the diagnostic, and — just as important — that a
# ceiling the program never reaches leaves it byte-for-byte unaffected.
if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/limits/resource_limits_enforcement_gate.sh")
    # `if(TARGET eshkol-vm-standalone-test)` would be evaluated here, before
    # the target's own add_executable() further down this file, and CMake
    # only recognizes a target "already... invoked" — so that check always
    # reads false regardless of platform, silently dropping the VM half of
    # this gate everywhere, not just on Windows. Mirror the exact condition
    # that governs the target's own definition (NOT WIN32) instead.
    if(NOT WIN32)
        set(ESHKOL_LIMITS_GATE_VM "$<TARGET_FILE:eshkol-vm-standalone-test>")
    else()
        set(ESHKOL_LIMITS_GATE_VM "none")
    endif()
    add_test(NAME resource_limits_enforcement_gate
        COMMAND bash
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/limits/resource_limits_enforcement_gate.sh"
            "$<TARGET_FILE:eshkol-run>"
            "${ESHKOL_LIMITS_GATE_VM}"
            "${CMAKE_CURRENT_BINARY_DIR}/resource-limits-gate")
    set_tests_properties(resource_limits_enforcement_gate PROPERTIES
        TIMEOUT 900
        PASS_REGULAR_EXPRESSION "PASS: resource limits enforced"
        FAIL_REGULAR_EXPRESSION "FAIL:")
endif()

# Reader nesting gate: nesting depth is bounded by memory, not by a number.
# A quoted datum nested 10^4, 10^5 and 10^6 levels deep reads, compares and
# prints in full on the JIT, ahead-of-time and the bytecode VM; the same
# nesting written as a code form is either compiled or refused in words; the
# documented input-size cap is honoured from both the environment variable and
# the command-line option; and reading a datum too big for the process's
# address space is a diagnostic. A signal, in any of those, fails this gate.
if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/limits/reader_nesting_depth_gate.sh")
    # See resource_limits_enforcement_gate above for why this mirrors the VM
    # target's own gating condition rather than probing `if(TARGET ...)`.
    if(NOT WIN32)
        set(ESHKOL_READER_NESTING_GATE_VM "$<TARGET_FILE:eshkol-vm-standalone-test>")
    else()
        set(ESHKOL_READER_NESTING_GATE_VM "none")
    endif()
    add_test(NAME reader_nesting_depth_gate
        COMMAND bash
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/limits/reader_nesting_depth_gate.sh"
            "$<TARGET_FILE:eshkol-run>"
            "${ESHKOL_READER_NESTING_GATE_VM}"
            "${CMAKE_CURRENT_BINARY_DIR}/reader-nesting-gate")
    set_tests_properties(reader_nesting_depth_gate PROPERTIES
        TIMEOUT 900
        RUN_SERIAL TRUE
        PASS_REGULAR_EXPRESSION "PASS: nesting depth is bounded by memory"
        FAIL_REGULAR_EXPRESSION "FAIL:")
endif()

# SW-45 gate: bytecode VM closure storage is sized to the procedure's actual
# capture count, so the former 32-entry boundary and the following top-level
# definition both execute without silent stack corruption.
if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/closures/closure_upvalue_capacity_overflow_gate.sh")
    # See the matching comment above resource_limits_enforcement_gate: an
    # `if(TARGET eshkol-vm-standalone-test)` probe here would run before that
    # target's add_executable() later in this file and always read false, on
    # every platform. Use the target's own gating condition instead.
    if(NOT WIN32)
        set(ESHKOL_UV_GATE_VM "$<TARGET_FILE:eshkol-vm-standalone-test>")
    else()
        set(ESHKOL_UV_GATE_VM "none")
    endif()
    add_test(NAME closure_upvalue_capacity_overflow_gate
        COMMAND bash
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/closures/closure_upvalue_capacity_overflow_gate.sh"
            "$<TARGET_FILE:eshkol-run>"
            "${ESHKOL_UV_GATE_VM}"
            "${CMAKE_CURRENT_BINARY_DIR}/closure-upvalue-capacity-gate")
    set_tests_properties(closure_upvalue_capacity_overflow_gate PROPERTIES
        TIMEOUT 300
        PASS_REGULAR_EXPRESSION "PASS: closure upvalue capacity enforced"
        FAIL_REGULAR_EXPRESSION "FAIL:")
endif()

if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run AND NOT WIN32)
    function(add_vm_transcript_test name source)
        add_test(NAME ${name}
            COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/vm_parity/check_program.py"
                "$<TARGET_FILE:eshkol-run>" "$<TARGET_FILE:eshkol-vm-standalone-test>"
                "${CMAKE_CURRENT_SOURCE_DIR}/${source}" "${CMAKE_CURRENT_BINARY_DIR}")
        set_tests_properties(${name} PROPERTIES WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}" TIMEOUT 600)
    endfunction()
    add_vm_transcript_test(vm_tensor_dot_shapes tests/vm_parity/corpus/tensor_dot_shapes.esk)
    add_vm_transcript_test(vm_match_bytecode_parity tests/vm_parity/corpus/match_patterns.esk)
    add_vm_transcript_test(vm_linear_type_spelling tests/typesystem/linear_type_spelling_test.esk)
    add_vm_transcript_test(vm_linear_type_spelling_valid tests/typesystem/linear_type_spelling_valid_test.esk)
    # Programs the generative JIT/AOT/VM sweep found the engines disagreeing
    # on, each pinned to its expected transcript on every engine path.
    add_test(NAME tensor_edge_cases_all_engines
        COMMAND "${Python3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/collections/check_tensor_edges.py"
            "$<TARGET_FILE:eshkol-run>" "$<TARGET_FILE:eshkol-vm-standalone-test>"
            "${CMAKE_CURRENT_BINARY_DIR}")
    set_tests_properties(tensor_edge_cases_all_engines PROPERTIES
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}" TIMEOUT 900
        ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_VM_NO_DISASM=1")
    add_test(NAME whole_lang_oracle_contract
        COMMAND "${Python3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/fuzz/test_whole_lang_fuzz_self.py"
            TestSuiteWiring.test_the_declared_oracle_set_is_the_documented_one
            TestComparison.test_default_chrome_request_does_not_trigger_explicit_minimum)
    if(UNIX)
        add_test(NAME thread_spawn_scope_reclaim
            COMMAND "${Python3_EXECUTABLE}"
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/memory/thread_spawn_scope_reclaim_test.py"
                "$<TARGET_FILE:eshkol-run>" "${CMAKE_CURRENT_BINARY_DIR}")
        set_tests_properties(thread_spawn_scope_reclaim PROPERTIES
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}" TIMEOUT 1350
            ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_MAX_HEAP=4G")
    endif()
    foreach(_agreement
            region_store_identity first_class_pair_mutators
            internal_define_binding_initializer letrec_nested_lambda_capture append_improper_tail
            closure_nesting_depth dynamic_extent_depth
            operand_evaluation_order procedure_print toplevel_define_reentry
            toplevel_continuation_reentry_cases closure_capture_out_of_scope
            operand_list_continuation_reentry
            continuation_reentry_after_defines continuation_reentry_dynamic_extents
            continuation_reentry_stored_continuation)
        add_vm_transcript_test(vm_engine_agreement_${_agreement}
            tests/vm_parity/engine_agreement/${_agreement}.esk)
    endforeach()
    foreach(_large long_operand_list long_operand_list_beyond_stack call_over_limit wide_arity
            continuation_reentry_later_defines)
        add_test(NAME vm_engine_agreement_${_large}
            COMMAND "${Python3_EXECUTABLE}"
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/vm_parity/large_programs_engine_agreement.py"
                "$<TARGET_FILE:eshkol-run>" "$<TARGET_FILE:eshkol-vm-standalone-test>"
                "${CMAKE_CURRENT_BINARY_DIR}" ${_large})
        set_tests_properties(vm_engine_agreement_${_large} PROPERTIES
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}" TIMEOUT 1800
            PASS_REGULAR_EXPRESSION "PASS: ${_large} agrees"
            FAIL_REGULAR_EXPRESSION "FAIL:")
    endforeach()
    add_test(NAME vm_engine_agreement_large_unit
        COMMAND "${Python3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/vm_parity/large_unit_engine_agreement.py"
            "$<TARGET_FILE:eshkol-run>" "$<TARGET_FILE:eshkol-vm-standalone-test>"
            "${CMAKE_CURRENT_BINARY_DIR}")
    set_tests_properties(vm_engine_agreement_large_unit PROPERTIES
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}" TIMEOUT 900
        PASS_REGULAR_EXPRESSION "PASS: large source unit agrees"
        FAIL_REGULAR_EXPRESSION "FAIL:")

    # One program, one expected answer per engine: JIT, AOT and the bytecode
    # VM (source and .eskb). `out:` is the whole standard output (\n for a
    # newline); `raise:` is a nonzero exit whose diagnostic contains the text.
    function(add_engine_answer_test name source jit aot vm)
        add_test(NAME ${name}
            COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/vm_parity/check_engine_answers.py"
                "$<TARGET_FILE:eshkol-run>" "$<TARGET_FILE:eshkol-vm-standalone-test>"
                "${CMAKE_CURRENT_SOURCE_DIR}/${source}" "${CMAKE_CURRENT_BINARY_DIR}/engine-answers"
                --jit "${jit}" --aot "${aot}" --vm "${vm}")
        # A program that calls a procedure of two hundred parameters makes the
        # compiler lay out one dispatch arm per arity it may enter, so the AOT
        # leg of the widest of these takes minutes.
        set_tests_properties(${name} PROPERTIES WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
            TIMEOUT 2400 PASS_REGULAR_EXPRESSION "PASS: every engine" FAIL_REGULAR_EXPRESSION "FAIL:")
    endfunction()
    set(_lambda_wide "out:16\\n30\\n31\\n32\\n63\\n99\\n254\\n(0 8 16)\\n38\\n119\\n19\\n(16 (17 18))\\n(16 (17 18))\\n(16 ())\\n")
    add_engine_answer_test(engine_lambda_wide_parameters
        tests/vm_parity/engine_answers/lambda_wide_parameters.esk
        "${_lambda_wide}" "${_lambda_wide}" "${_lambda_wide}")
    set(_letrec_tail "out:1\\n150001\\nb\\nc\\ndone\\n11\\n")
    add_engine_answer_test(engine_letrec_mutual_tail_calls
        tests/vm_parity/engine_answers/letrec_mutual_tail_calls.esk
        "${_letrec_tail}" "${_letrec_tail}" "${_letrec_tail}")
    set(_letrec_guard "out:(caught even)\\nodd\\ndone\\n")
    add_engine_answer_test(engine_letrec_tail_calls_with_guard
        tests/vm_parity/engine_answers/letrec_tail_calls_with_guard.esk
        "${_letrec_guard}" "${_letrec_guard}" "${_letrec_guard}")
    set(_nested_exact "out:12.0\\n12.0\\n12.0\\n0.0\\n6.0\\n")
    add_engine_answer_test(engine_nested_derivative_exact
        tests/vm_parity/engine_answers/nested_derivative_exact.esk
        "${_nested_exact}" "${_nested_exact}" "${_nested_exact}")
    set(_apply_raise "raise:apply: final argument must be a proper list")
    add_engine_answer_test(engine_apply_final_argument_not_list
        tests/vm_parity/engine_answers/apply_final_argument_not_list.esk
        "${_apply_raise}" "${_apply_raise}" "${_apply_raise}")
    set(_apply_checked "out:6\\n10\\n0\\n(1)\\nraised\\nraised\\nraised\\nraised\\n103\\n(1 2 3)\\n24.0\\n4.0\\n9\\n42\n14\nraised\nraised\n")
    add_engine_answer_test(engine_apply_final_argument_checked
        tests/vm_parity/engine_answers/apply_final_argument_checked.esk
        "${_apply_checked}" "${_apply_checked}" "${_apply_checked}")
    # Structural equality on facts: same predicate and arguments is #t, any
    # difference is #f, and eqv?/eq? stay identity-based.
    set(_fact_equal "out:#t\\n#f\\n#f\\n#t\\n#t\\n#t\\n#t\\n#f\\n#f\\n")
    add_engine_answer_test(engine_fact_structural_equality
        tests/vm_parity/engine_answers/fact_structural_equality.esk
        "${_fact_equal}" "${_fact_equal}" "${_fact_equal}")
    # Every engine refuses a non-list here; the VM's answers are the reference.
    set(_iter_non_list "out:raised\\nraised\\nraised\\nraised\\nraised\\nraised\\nraised\\nraised\\nraised\\n6\\n(2 4 6)\\n(11 22)\\n()\\n(2 4 6)\\n6\\n(1 3)\\n6\\n6\\n")
    add_engine_answer_test(engine_iteration_non_list_argument
        tests/vm_parity/engine_answers/iteration_non_list_argument.esk
        "${_iter_non_list}" "${_iter_non_list}" "${_iter_non_list}")
    set(_apply_wide "out:15\\n16\\n63\\n64\\n254\\n(0 1 298)\\n(0 1 298)\\nraised\\n254\\n(0 16 283)\\n(0 16 83)\\n")
    add_engine_answer_test(engine_apply_wide_parameter_counts
        tests/vm_parity/engine_answers/apply_wide_parameter_counts.esk
        "${_apply_wide}" "${_apply_wide}" "${_apply_wide}")
    # A list longer than the dispatch window, against procedures of 17, 64 and
    # 255 fixed parameters: the fixed values, then the rest list's length and
    # its first and last element, so no element may be dropped or duplicated.
    set(_apply_long "out:(0 16 238 17 254)\\n(0 16 239 17 255)\\n(0 16 240 17 256)\\n(0 16 283 17 299)\\n(0 16 4983 17 4999)\\n(0 63 191 64 254)\\n(0 63 192 64 255)\\n(0 63 193 64 256)\\n(0 63 236 64 299)\\n(0 63 4936 64 4999)\\n(0 254 0 none none)\\n(0 254 1 255 255)\\n(0 254 2 255 256)\\n(0 254 45 255 299)\\n(0 254 4745 255 4999)\\n")
    add_engine_answer_test(engine_apply_long_list_rest
        tests/vm_parity/engine_answers/apply_long_list_rest.esk
        "${_apply_long}" "${_apply_long}" "${_apply_long}")
    set(_wide_rest "out:16\\n65\\n100\\n255\\n256\\n1024\\n(1 5 299)\\n")
    add_engine_answer_test(engine_wide_variadic_rest_list
        tests/vm_parity/engine_answers/wide_variadic_rest_list.esk
        "${_wide_rest}" "${_wide_rest}" "${_wide_rest}")
    set(_wide_arity "out:19\\nraised\\nraised\\n(0 19 (20 21))\\nraised\\n")
    add_engine_answer_test(engine_wide_closure_arity_errors
        tests/vm_parity/engine_answers/wide_closure_arity_errors.esk
        "${_wide_arity}" "${_wide_arity}" "${_wide_arity}")
    # Both engines carry the whole declared count and answer alike: native in
    # its two closure arity bytes, the bytecode engine in the wide arity
    # encoding of its func-PC constant (inc/eshkol/backend/vm_func_arity.h).
    set(_at_limit "out:4095\\n")
    add_engine_answer_test(engine_parameters_at_limit
        tests/vm_parity/engine_answers/parameters_at_limit.esk
        "${_at_limit}" "${_at_limit}" "${_at_limit}")
    set_tests_properties(engine_parameters_at_limit PROPERTIES RUN_SERIAL TRUE)
    # One wording for every engine: a declaration wider than
    # ESHKOL_MAX_PARAMETERS is refused where it is written, naming the bound
    # and the count.
    set(_over_limit "raise:takes at most 4096 parameters")
    add_engine_answer_test(engine_parameters_over_limit
        tests/vm_parity/engine_answers/parameters_over_limit.esk
        "${_over_limit}" "${_over_limit}" "${_over_limit}")
    set(_bignum_text "out:301030\\n1606938044258990275541962092341162602522202993782792835301376\\n-100000000000000000000000000000000000000\\n10000000000000000001\\n1798465042647412146620280340569649349251249\\n")
    add_engine_answer_test(engine_bignum_number_to_string
        tests/vm_parity/engine_answers/bignum_number_to_string.esk
        "${_bignum_text}" "${_bignum_text}" "${_bignum_text}")
endif()

# BI-5 gate: the linear (no-cloning) rule is enforced on BOTH engines. The
# bytecode VM used to enforce nothing — it ran a qubit clone to completion with
# exit 0 and `--emit-eskb` wrote the bytecode for it — while the LLVM engine
# refused to compile the same program. That is an engine-parity defect on a
# type-system GUARANTEE, so it gets a gate rather than a note: the script pins
# rejection AND acceptance on both VM entry points, because a "fix" that
# refused every qubit program would otherwise pass.
if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/typesystem/qubit_linearity_engine_parity_gate.sh")
    # See the matching comment above resource_limits_enforcement_gate: an
    # `if(TARGET eshkol-vm-standalone-test)` probe here would run before that
    # target's add_executable() later in this file and always read false, on
    # every platform. Use the target's own gating condition instead.
    if(NOT WIN32)
        set(ESHKOL_LINEAR_PARITY_VM "$<TARGET_FILE:eshkol-vm-standalone-test>")
    else()
        set(ESHKOL_LINEAR_PARITY_VM "none")
    endif()
    add_test(NAME qubit_linearity_engine_parity_gate
        COMMAND bash
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/typesystem/qubit_linearity_engine_parity_gate.sh"
            "$<TARGET_FILE:eshkol-run>"
            "${ESHKOL_LINEAR_PARITY_VM}"
            "${CMAKE_CURRENT_BINARY_DIR}/qubit-linearity-engine-parity")
    set_tests_properties(qubit_linearity_engine_parity_gate PROPERTIES
        TIMEOUT 300
        PASS_REGULAR_EXPRESSION "PASS: qubit linearity engine parity"
        FAIL_REGULAR_EXPRESSION "FAIL:")
endif()

# Refinement types (ADR-0044). refinement_smt_test is the decision
# procedure's known-answer corpus (brute force, engine cross-checks, unbounded
# families); refinement_types_gate runs the language-level programs on the
# native and VM engines. With ESHKOL_REFINEMENT_Z3 and a z3 on this host the
# corpus is also compared query by query with z3.
if(ESHKOL_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/types/refinement_smt_test.cpp")
    add_executable(refinement_smt_test tests/types/refinement_smt_test.cpp)
    target_compile_features(refinement_smt_test PRIVATE cxx_std_20)
    target_include_directories(refinement_smt_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    eshkol_target_llvm_includes(refinement_smt_test)
    if(LLVM_LIBRARY_DIRS)
        target_link_directories(refinement_smt_test PRIVATE ${LLVM_LIBRARY_DIRS})
    endif()
    target_link_libraries(refinement_smt_test PRIVATE eshkol-static ${ESHKOL_EXTRA_LINK_LIBS} ${LLVM_LIBS_LIST} ${LLVM_SYSTEM_LIBS_LIST})
    add_test(NAME refinement_smt_test COMMAND refinement_smt_test)
    set_tests_properties(refinement_smt_test PROPERTIES
        TIMEOUT 600
        PASS_REGULAR_EXPRESSION "PASS: refinement decision procedure")
    if(ESHKOL_REFINEMENT_Z3 AND ESHKOL_Z3_EXECUTABLE)
        add_test(NAME refinement_smt_z3_agreement COMMAND refinement_smt_test --z3)
        set_tests_properties(refinement_smt_z3_agreement PROPERTIES
            TIMEOUT 1800
            PASS_REGULAR_EXPRESSION "z3 agreement: [0-9]+ queries"
            FAIL_REGULAR_EXPRESSION "FAIL")
    endif()
endif()

if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/types/refinement/refinement_gate.sh")
    if(NOT WIN32)
        set(ESHKOL_REFINEMENT_GATE_VM "$<TARGET_FILE:eshkol-vm-standalone-test>")
    else()
        set(ESHKOL_REFINEMENT_GATE_VM "none")
    endif()
    add_test(NAME refinement_types_gate
        COMMAND bash
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/types/refinement/refinement_gate.sh"
            "$<TARGET_FILE:eshkol-run>"
            "${ESHKOL_REFINEMENT_GATE_VM}"
            "${CMAKE_CURRENT_BINARY_DIR}/refinement-types-gate")
    set_tests_properties(refinement_types_gate PROPERTIES
        TIMEOUT 600
        PASS_REGULAR_EXPRESSION "PASS: refinement types on"
        FAIL_REGULAR_EXPRESSION "FAIL:")
endif()

# ADR-0046: structural types (row polymorphism, arbitrary rank, session types).
# The solver contract runs standalone; the gate runs every fixture under
# tests/types_ext on JIT, AOT and the bytecode VM.
if(ESHKOL_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/types/structural_types_test.cpp")
    add_executable(structural_types_test tests/types/structural_types_test.cpp
                   lib/types/structural_types.cpp)
    target_compile_features(structural_types_test PRIVATE cxx_std_20)
    target_include_directories(structural_types_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    add_test(NAME structural_types_test COMMAND structural_types_test)
    set_tests_properties(structural_types_test PROPERTIES
        PASS_REGULAR_EXPRESSION "PASS: structural type solver"
        FAIL_REGULAR_EXPRESSION "FAIL ")
endif()

if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/types_ext/types_ext_gate.sh")
    if(NOT WIN32)
        set(ESHKOL_TYPES_EXT_VM "$<TARGET_FILE:eshkol-vm-standalone-test>")
    else()
        set(ESHKOL_TYPES_EXT_VM "none")
    endif()
    add_test(NAME types_ext_gate
        COMMAND bash
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/types_ext/types_ext_gate.sh"
            "$<TARGET_FILE:eshkol-run>"
            "${ESHKOL_TYPES_EXT_VM}"
            "${CMAKE_CURRENT_BINARY_DIR}/types-ext-gate"
            "${CMAKE_CURRENT_BINARY_DIR}")
    set_tests_properties(types_ext_gate PROPERTIES
        TIMEOUT 900
        PASS_REGULAR_EXPRESSION "PASS: structural types gate"
        FAIL_REGULAR_EXPRESSION "FAIL:")
endif()

if(ESHKOL_BUILD_TESTS AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/typesystem/dependent_engine_parity_gate.sh")
    # ADR-0042: the VM refuses and runs the same dependent-typed programs as
    # the native engine. Same VM gating as the linearity parity gate above.
    add_test(NAME dependent_type_engine_parity_gate
        COMMAND bash
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/typesystem/dependent_engine_parity_gate.sh"
            "$<TARGET_FILE:eshkol-run>"
            "${ESHKOL_LINEAR_PARITY_VM}"
            "${CMAKE_CURRENT_BINARY_DIR}/dependent-type-engine-parity")
    set_tests_properties(dependent_type_engine_parity_gate PROPERTIES
        TIMEOUT 600
        PASS_REGULAR_EXPRESSION "PASS: dependent type engine parity"
        FAIL_REGULAR_EXPRESSION "FAIL:")
endif()

if(ESHKOL_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/linear_solve_hosted_control_test.cpp")
    add_executable(linear_solve_hosted_control_test
        tests/core/linear_solve_hosted_control_test.cpp)
    target_compile_features(linear_solve_hosted_control_test PRIVATE cxx_std_17)
    target_include_directories(linear_solve_hosted_control_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    eshkol_target_llvm_includes(linear_solve_hosted_control_test)
    if(LLVM_LIBRARY_DIRS)
        target_link_directories(linear_solve_hosted_control_test PRIVATE ${LLVM_LIBRARY_DIRS})
    endif()
    target_link_libraries(linear_solve_hosted_control_test PRIVATE
        eshkol-static ${ESHKOL_EXTRA_LINK_LIBS}
        ${LLVM_LIBS_LIST} ${LLVM_SYSTEM_LIBS_LIST})
    add_test(NAME linear_solve_hosted_control_unset
        COMMAND linear_solve_hosted_control_test unset)
    add_test(NAME linear_solve_hosted_control_zero
        COMMAND linear_solve_hosted_control_test zero)
    add_test(NAME linear_solve_hosted_control_one
        COMMAND linear_solve_hosted_control_test one)
    set_tests_properties(linear_solve_hosted_control_zero PROPERTIES
        ENVIRONMENT "ESHKOL_LINSOLVE_FORCE_DGESV=0")
    set_tests_properties(linear_solve_hosted_control_one PROPERTIES
        ENVIRONMENT "ESHKOL_LINSOLVE_FORCE_DGESV=1")
endif()

if(ESHKOL_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/linear_solve_portable_test.c")
    add_executable(linear_solve_portable_test
        tests/core/linear_solve_portable_test.c
        lib/core/linear_solve_portable.c)
    set_target_properties(linear_solve_portable_test PROPERTIES
        C_STANDARD 11 C_STANDARD_REQUIRED ON)
    target_include_directories(linear_solve_portable_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    if(NOT WIN32)
        target_link_libraries(linear_solve_portable_test PRIVATE m)
    endif()
    add_test(NAME linear_solve_portable_test COMMAND linear_solve_portable_test)
endif()

if(ESHKOL_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/runtime_signal_handlers_test.cpp")
    add_executable(runtime_signal_handlers_test tests/core/runtime_signal_handlers_test.cpp)
    target_compile_features(runtime_signal_handlers_test PRIVATE cxx_std_17)
    target_include_directories(runtime_signal_handlers_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    eshkol_target_llvm_includes(runtime_signal_handlers_test)
    if(LLVM_LIBRARY_DIRS)
        target_link_directories(runtime_signal_handlers_test PRIVATE ${LLVM_LIBRARY_DIRS})
    endif()
    target_link_libraries(runtime_signal_handlers_test PRIVATE eshkol-static ${ESHKOL_EXTRA_LINK_LIBS} ${LLVM_LIBS_LIST} ${LLVM_SYSTEM_LIBS_LIST})
    add_test(NAME runtime_signal_handlers_test COMMAND runtime_signal_handlers_test)
endif()

# ESH-0216: SIGTERM-during-shutdown teardown-ordering race — a shutdown hook
# frees shared arena state while the global thread pool is still busy. A
# single run is inherently racy; tests/core/run_shutdown_teardown_race_cycles.sh
# runs this binary 50x (the mandated repro-survival gate) and is invoked
# directly rather than through ctest, matching the other scripts/run_*.sh /
# tests/**/*.sh regression drivers in this repo.
if(ESHKOL_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/runtime_shutdown_teardown_race_test.cpp")
    add_executable(runtime_shutdown_teardown_race_test tests/core/runtime_shutdown_teardown_race_test.cpp)
    target_compile_features(runtime_shutdown_teardown_race_test PRIVATE cxx_std_17)
    target_include_directories(runtime_shutdown_teardown_race_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    eshkol_target_llvm_includes(runtime_shutdown_teardown_race_test)
    if(LLVM_LIBRARY_DIRS)
        target_link_directories(runtime_shutdown_teardown_race_test PRIVATE ${LLVM_LIBRARY_DIRS})
    endif()
    target_link_libraries(runtime_shutdown_teardown_race_test PRIVATE eshkol-static ${ESHKOL_EXTRA_LINK_LIBS} ${LLVM_LIBS_LIST} ${LLVM_SYSTEM_LIBS_LIST})
    add_test(NAME runtime_shutdown_teardown_race_test COMMAND runtime_shutdown_teardown_race_test)
endif()

if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run AND NOT WIN32)
    set(_shared_ffi "${CMAKE_CURRENT_SOURCE_DIR}/tests/ffi/shared_ownership.esk")
    add_test(NAME shared_ownership_jit
        COMMAND $<TARGET_FILE:eshkol-run> -r "${_shared_ffi}" -L${CMAKE_CURRENT_BINARY_DIR})
    add_test(NAME shared_ownership_aot COMMAND sh -c
        "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/shared_ownership' '${_shared_ffi}' -L'${CMAKE_CURRENT_BINARY_DIR}' && '${CMAKE_CURRENT_BINARY_DIR}/shared_ownership'")
    set_tests_properties(shared_ownership_jit shared_ownership_aot PROPERTIES
        TIMEOUT 120 PASS_REGULAR_EXPRESSION "PASS: shared ownership")
endif()

if(ESHKOL_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/runtime_shared_memory_test.cpp")
    add_executable(runtime_shared_memory_test tests/core/runtime_shared_memory_test.cpp)
    target_compile_features(runtime_shared_memory_test PRIVATE cxx_std_17)
    target_include_directories(runtime_shared_memory_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    eshkol_target_llvm_includes(runtime_shared_memory_test)
    if(LLVM_LIBRARY_DIRS)
        target_link_directories(runtime_shared_memory_test PRIVATE ${LLVM_LIBRARY_DIRS})
    endif()
    target_link_libraries(runtime_shared_memory_test PRIVATE eshkol-static ${ESHKOL_EXTRA_LINK_LIBS} ${LLVM_LIBS_LIST} ${LLVM_SYSTEM_LIBS_LIST})
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        target_compile_definitions(runtime_shared_memory_test PRIVATE ESHKOL_TEST_MALLOC_WRAP)
        target_link_options(runtime_shared_memory_test PRIVATE "-Wl,--wrap=malloc")
    endif()
    add_test(NAME runtime_shared_memory_test COMMAND runtime_shared_memory_test)
endif()

# #341: AD tape node-pointer array must grow from the tape's OWNING arena, not a
# pinned process arena. This gate creates a tape outside a region, grows it
# inside one, then reads it back after region_pop — the "grow from current arena"
# regression would dangle here. Run under ESHKOL_ARENA_POISON=1 so the freed
# region arena is 0xCB-stamped and a dangling read cannot pass by luck.
if(ESHKOL_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/ad_tape_region_growth_test.cpp")
    add_executable(ad_tape_region_growth_test tests/core/ad_tape_region_growth_test.cpp)
    target_compile_features(ad_tape_region_growth_test PRIVATE cxx_std_17)
    target_include_directories(ad_tape_region_growth_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    eshkol_target_llvm_includes(ad_tape_region_growth_test)
    if(LLVM_LIBRARY_DIRS)
        target_link_directories(ad_tape_region_growth_test PRIVATE ${LLVM_LIBRARY_DIRS})
    endif()
    target_link_libraries(ad_tape_region_growth_test PRIVATE eshkol-static ${ESHKOL_EXTRA_LINK_LIBS} ${LLVM_LIBS_LIST} ${LLVM_SYSTEM_LIBS_LIST})
    add_test(NAME ad_tape_region_growth_test COMMAND ad_tape_region_growth_test)
    set_tests_properties(ad_tape_region_growth_test PROPERTIES
        ENVIRONMENT "ESHKOL_ARENA_POISON=1")
    add_executable(ad_tape_escape_test tests/core/ad_tape_escape_test.cpp)
    target_compile_features(ad_tape_escape_test PRIVATE cxx_std_17)
    target_include_directories(ad_tape_escape_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    eshkol_target_llvm_includes(ad_tape_escape_test)
    if(LLVM_LIBRARY_DIRS)
        target_link_directories(ad_tape_escape_test PRIVATE ${LLVM_LIBRARY_DIRS})
    endif()
    target_link_libraries(ad_tape_escape_test PRIVATE eshkol-static ${ESHKOL_EXTRA_LINK_LIBS} ${LLVM_LIBS_LIST} ${LLVM_SYSTEM_LIBS_LIST})
    add_test(NAME ad_tape_escape_test COMMAND ad_tape_escape_test)
    set_tests_properties(ad_tape_escape_test PROPERTIES
        ENVIRONMENT "ESHKOL_ARENA_POISON=1"
        PASS_REGULAR_EXPRESSION "ad_tape_escape_test: PASS")
endif()

if(ESHKOL_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/ad_tagged_readback_canary_test.cpp")
    add_executable(ad_tagged_readback_canary_test tests/core/ad_tagged_readback_canary_test.cpp)
    target_compile_features(ad_tagged_readback_canary_test PRIVATE cxx_std_17)
    target_include_directories(ad_tagged_readback_canary_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    eshkol_target_llvm_includes(ad_tagged_readback_canary_test)
    if(LLVM_LIBRARY_DIRS)
        target_link_directories(ad_tagged_readback_canary_test PRIVATE ${LLVM_LIBRARY_DIRS})
    endif()
    target_link_libraries(ad_tagged_readback_canary_test PRIVATE eshkol-static ${ESHKOL_EXTRA_LINK_LIBS} ${LLVM_LIBS_LIST} ${LLVM_SYSTEM_LIBS_LIST})
    add_test(NAME ad_tagged_readback_canary_test COMMAND ad_tagged_readback_canary_test)
    set_tests_properties(ad_tagged_readback_canary_test PROPERTIES
        LABELS "ad;exactness;regression")
endif()

# ADR-0010 gap A12: the VM arena primitives (lib/backend/vm_arena.h) must honour
# ESHKOL_ARENA_POISON the way the native arena and the VM evacuator already do.
# Registered TWICE against the same binary because the environment lookup is
# cached per process: the armed run asserts 0xCB is stamped, the disarmed run
# asserts the bytes are left alone. Without the second entry an unconditional
# memset would satisfy the first, and the gate would not be measuring the switch.
# The header is self-contained, so this target links nothing.
if(ESHKOL_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/vm_arena_poison_test.cpp")
    add_executable(vm_arena_poison_test tests/core/vm_arena_poison_test.cpp)
    target_compile_features(vm_arena_poison_test PRIVATE cxx_std_17)
    target_include_directories(vm_arena_poison_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    add_test(NAME vm_arena_poison_test COMMAND vm_arena_poison_test)
    set_tests_properties(vm_arena_poison_test PROPERTIES
        ENVIRONMENT "ESHKOL_ARENA_POISON=1")
    add_test(NAME vm_arena_poison_off_test COMMAND vm_arena_poison_test expect-off)
    set_tests_properties(vm_arena_poison_off_test PROPERTIES
        ENVIRONMENT "ESHKOL_ARENA_POISON=")
endif()

if(ESHKOL_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/runtime_closure_alloc_test.cpp")
    add_executable(runtime_closure_alloc_test tests/core/runtime_closure_alloc_test.cpp)
    target_compile_features(runtime_closure_alloc_test PRIVATE cxx_std_17)
    target_include_directories(runtime_closure_alloc_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    eshkol_target_llvm_includes(runtime_closure_alloc_test)
    if(LLVM_LIBRARY_DIRS)
        target_link_directories(runtime_closure_alloc_test PRIVATE ${LLVM_LIBRARY_DIRS})
    endif()
    target_link_libraries(runtime_closure_alloc_test PRIVATE eshkol-static ${ESHKOL_EXTRA_LINK_LIBS} ${LLVM_LIBS_LIST} ${LLVM_SYSTEM_LIBS_LIST})
    add_test(NAME runtime_closure_alloc_test COMMAND runtime_closure_alloc_test)
endif()

# #713: region promotion is all-or-nothing. Injects allocation failure at every
# copy prefix of a shared/cyclic graph, in the range barrier, and on the
# ordinary backing-block path, and checks that nothing is published, a
# catchable allocation error is raised, and the destination is rewound. Runs
# under ASan in the sanitizer build (the test sets allocator_may_return_null).
if(ESHKOL_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/region_promotion_failure_test.cpp")
    # Links only the generated-program runtime, which is the code under test.
    find_package(Threads REQUIRED)
    add_executable(region_promotion_failure_test tests/core/region_promotion_failure_test.cpp)
    target_compile_features(region_promotion_failure_test PRIVATE cxx_std_17)
    target_include_directories(region_promotion_failure_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    target_link_libraries(region_promotion_failure_test PRIVATE eshkol-runtime ${ESHKOL_EXTRA_LINK_LIBS} Threads::Threads ${CMAKE_DL_LIBS})
    add_test(NAME region_promotion_failure_test COMMAND region_promotion_failure_test)
    set_tests_properties(region_promotion_failure_test PROPERTIES
        ENVIRONMENT "ESHKOL_ARENA_POISON=1"
        PASS_REGULAR_EXPRESSION "PASS: region promotion is all-or-nothing")
endif()

# REPL evaluation extents for native continuations hold at every nesting depth.
if(ESHKOL_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/continuation_host_extent_test.cpp")
    find_package(Threads REQUIRED)
    add_executable(continuation_host_extent_test tests/core/continuation_host_extent_test.cpp)
    target_compile_features(continuation_host_extent_test PRIVATE cxx_std_17)
    target_include_directories(continuation_host_extent_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    target_link_libraries(continuation_host_extent_test PRIVATE eshkol-runtime ${ESHKOL_EXTRA_LINK_LIBS} Threads::Threads ${CMAKE_DL_LIBS})
    add_test(NAME continuation_host_extent_test COMMAND continuation_host_extent_test)
    set_tests_properties(continuation_host_extent_test PROPERTIES
        TIMEOUT 120
        PASS_REGULAR_EXPRESSION "PASS: continuation host extents hold"
        FAIL_REGULAR_EXPRESSION "FAIL:")
endif()

# A dynamic-wind entry enters its thunks through the caller stored in it, and
# an entry holding a procedure cannot be created without one.
if(ESHKOL_BUILD_TESTS AND UNIX AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/dynamic_wind_thunk_caller_test.cpp")
    find_package(Threads REQUIRED)
    add_executable(dynamic_wind_thunk_caller_test tests/core/dynamic_wind_thunk_caller_test.cpp)
    target_compile_features(dynamic_wind_thunk_caller_test PRIVATE cxx_std_17)
    target_include_directories(dynamic_wind_thunk_caller_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    target_link_libraries(dynamic_wind_thunk_caller_test PRIVATE eshkol-runtime ${ESHKOL_EXTRA_LINK_LIBS} Threads::Threads ${CMAKE_DL_LIBS})
    add_test(NAME dynamic_wind_thunk_caller_test COMMAND dynamic_wind_thunk_caller_test)
    set_tests_properties(dynamic_wind_thunk_caller_test PROPERTIES
        TIMEOUT 120
        PASS_REGULAR_EXPRESSION "PASS: dynamic-wind entries enter their thunks"
        FAIL_REGULAR_EXPRESSION "FAIL:")
endif()

if(ESHKOL_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/runtime_regions_test.cpp")
    add_executable(runtime_regions_test tests/core/runtime_regions_test.cpp)
    target_compile_features(runtime_regions_test PRIVATE cxx_std_17)
    target_include_directories(runtime_regions_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    eshkol_target_llvm_includes(runtime_regions_test)
    if(LLVM_LIBRARY_DIRS)
        target_link_directories(runtime_regions_test PRIVATE ${LLVM_LIBRARY_DIRS})
    endif()
    target_link_libraries(runtime_regions_test PRIVATE eshkol-static ${ESHKOL_EXTRA_LINK_LIBS} ${LLVM_LIBS_LIST} ${LLVM_SYSTEM_LIBS_LIST})
    add_test(NAME runtime_regions_test COMMAND runtime_regions_test)
endif()

# Doc-truth ratchet. Phase 1 (v1.4.0) recomputes the ranking of docs/ claims
# by verification status into ${CMAKE_BINARY_DIR}/doc_truth and reports how
# each document compares with docs/reports/doc_truth/quota.json without
# failing. Phase 2 sets ESHKOL_DOC_TRUTH_ENFORCE=ON (release builds), which
# fails on any document above its quota or a host that cannot recompute.
option(ESHKOL_DOC_TRUTH_ENFORCE "Fail the doc-truth ratchet on quota excess (phase 2)" OFF)
if(ESHKOL_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/scripts/doc_truth_ratchet.py")
    find_package(Python3 COMPONENTS Interpreter QUIET)
    if(Python3_Interpreter_FOUND)
        set(_eshkol_doc_truth_args
            check --source "${CMAKE_CURRENT_SOURCE_DIR}"
                  --build-dir "${CMAKE_CURRENT_BINARY_DIR}"
                  --quota "${CMAKE_CURRENT_SOURCE_DIR}/docs/reports/doc_truth/quota.json")
        if(ESHKOL_DOC_TRUTH_ENFORCE)
            list(APPEND _eshkol_doc_truth_args --enforce)
        endif()
        add_test(NAME doc_truth_ratchet_phase1
                 COMMAND ${Python3_EXECUTABLE}
                         "${CMAKE_CURRENT_SOURCE_DIR}/scripts/doc_truth_ratchet.py"
                         ${_eshkol_doc_truth_args})
        set_tests_properties(doc_truth_ratchet_phase1 PROPERTIES
            TIMEOUT 3600
            LABELS "doc-truth"
            PASS_REGULAR_EXPRESSION "DOC-TRUTH (REPORT|NOT RECOMPUTED)"
            FAIL_REGULAR_EXPRESSION "FAIL: ")
        add_test(NAME doc_truth_ratchet_unit
                 COMMAND ${Python3_EXECUTABLE}
                         "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/test_doc_truth_ratchet.py"
                 WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
        set_tests_properties(doc_truth_ratchet_unit PROPERTIES LABELS "doc-truth" TIMEOUT 300)
    endif()
endif()

# Built-in image codecs: decode/encode goldens recorded from the platform
# codec libraries image I/O used before, round trips for every format and
# channel count, the zlib pair and a mutation pass.
if(ESHKOL_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/image_codecs_test.cpp")
    add_executable(image_codecs_test tests/core/image_codecs_test.cpp)
    target_compile_features(image_codecs_test PRIVATE cxx_std_17)
    target_include_directories(image_codecs_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    eshkol_target_llvm_includes(image_codecs_test)
    if(LLVM_LIBRARY_DIRS)
        target_link_directories(image_codecs_test PRIVATE ${LLVM_LIBRARY_DIRS})
    endif()
    target_link_libraries(image_codecs_test PRIVATE eshkol-static ${ESHKOL_EXTRA_LINK_LIBS} ${LLVM_LIBS_LIST} ${LLVM_SYSTEM_LIBS_LIST})
    file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/image_codecs_scratch")
    add_test(NAME image_codecs_test
             COMMAND image_codecs_test
                     "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/image_fixtures"
                     "${CMAKE_CURRENT_BINARY_DIR}/image_codecs_scratch")
    set_tests_properties(image_codecs_test PROPERTIES
        TIMEOUT 300
        PASS_REGULAR_EXPRESSION "PASS: image codecs"
        FAIL_REGULAR_EXPRESSION "FAIL:")
endif()

if(ESHKOL_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/parameter_region_barrier_test.cpp")
    add_executable(parameter_region_barrier_test tests/core/parameter_region_barrier_test.cpp)
    target_compile_features(parameter_region_barrier_test PRIVATE cxx_std_17)
    target_include_directories(parameter_region_barrier_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    eshkol_target_llvm_includes(parameter_region_barrier_test)
    if(LLVM_LIBRARY_DIRS)
        target_link_directories(parameter_region_barrier_test PRIVATE ${LLVM_LIBRARY_DIRS})
    endif()
    target_link_libraries(parameter_region_barrier_test PRIVATE eshkol-static ${ESHKOL_EXTRA_LINK_LIBS} ${LLVM_LIBS_LIST} ${LLVM_SYSTEM_LIBS_LIST})
    add_test(NAME parameter_region_barrier_test COMMAND parameter_region_barrier_test)
endif()

if(ESHKOL_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/runtime_deep_equal_test.cpp")
    add_executable(runtime_deep_equal_test tests/core/runtime_deep_equal_test.cpp)
    target_compile_features(runtime_deep_equal_test PRIVATE cxx_std_17)
    target_include_directories(runtime_deep_equal_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    eshkol_target_llvm_includes(runtime_deep_equal_test)
    if(LLVM_LIBRARY_DIRS)
        target_link_directories(runtime_deep_equal_test PRIVATE ${LLVM_LIBRARY_DIRS})
    endif()
    target_link_libraries(runtime_deep_equal_test PRIVATE eshkol-static ${ESHKOL_EXTRA_LINK_LIBS} ${LLVM_LIBS_LIST} ${LLVM_SYSTEM_LIBS_LIST})
    add_test(NAME runtime_deep_equal_test COMMAND runtime_deep_equal_test)
endif()

# Embedding-lookup backward (ESH-0230): exact indexed scatter-add against both a
# closed form and central finite differences, including the duplicate-index
# accumulation the pre-ESH-0230 stub got wrong, and the gradient-buffer lifetime
# across the dispatcher's arena scope.
if(ESHKOL_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/backend/tensor_embedding_backward_gradcheck_test.cpp")
    add_executable(tensor_embedding_backward_gradcheck_test
        tests/backend/tensor_embedding_backward_gradcheck_test.cpp)
    target_compile_features(tensor_embedding_backward_gradcheck_test PRIVATE cxx_std_17)
    target_include_directories(tensor_embedding_backward_gradcheck_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    eshkol_target_llvm_includes(tensor_embedding_backward_gradcheck_test)
    if(LLVM_LIBRARY_DIRS)
        target_link_directories(tensor_embedding_backward_gradcheck_test PRIVATE ${LLVM_LIBRARY_DIRS})
    endif()
    target_link_libraries(tensor_embedding_backward_gradcheck_test PRIVATE eshkol-static ${ESHKOL_EXTRA_LINK_LIBS} ${LLVM_LIBS_LIST} ${LLVM_SYSTEM_LIBS_LIST})
    add_test(NAME tensor_embedding_backward_gradcheck
             COMMAND tensor_embedding_backward_gradcheck_test)
    set_tests_properties(tensor_embedding_backward_gradcheck PROPERTIES
        PASS_REGULAR_EXPRESSION "0 failed")
endif()

# Frechet (Karcher) mean backward: the implicit derivative at the converged fixed
# point, against central finite differences of an independently written forward,
# plus the residual gate that refuses to report a derivative away from it.
if(ESHKOL_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/backend/frechet_mean_backward_gradcheck_test.cpp")
    add_executable(frechet_mean_backward_gradcheck_test
        tests/backend/frechet_mean_backward_gradcheck_test.cpp)
    target_compile_features(frechet_mean_backward_gradcheck_test PRIVATE cxx_std_17)
    target_include_directories(frechet_mean_backward_gradcheck_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    eshkol_target_llvm_includes(frechet_mean_backward_gradcheck_test)
    if(LLVM_LIBRARY_DIRS)
        target_link_directories(frechet_mean_backward_gradcheck_test PRIVATE ${LLVM_LIBRARY_DIRS})
    endif()
    target_link_libraries(frechet_mean_backward_gradcheck_test PRIVATE eshkol-static ${ESHKOL_EXTRA_LINK_LIBS} ${LLVM_LIBS_LIST} ${LLVM_SYSTEM_LIBS_LIST})
    add_test(NAME frechet_mean_backward_gradcheck
             COMMAND frechet_mean_backward_gradcheck_test)
    set_tests_properties(frechet_mean_backward_gradcheck PROPERTIES
        PASS_REGULAR_EXPRESSION "0 failed")
endif()

# SW-12: direct differential check between the two independent tensor-backward
# implementations (lib/backend/tensor_backward.cpp "native" raw-buffer kernels
# vs lib/bridge/tensor_backward.cpp "bridge" node-based rules) for matmul,
# layernorm, transpose, sum and attention on identical inputs, plus central
# finite differences as the tie-breaking oracle. Embedding's bridge-vs-native
# comparison lives in tensor_embedding_backward_gradcheck_test.cpp above.
# SW-70: the AD node registry is total and an UNREGISTERED node type refuses
# rather than returning a plausible zero. The compile-time half of this fix
# (-Werror=switch -Werror=switch-enum, see eshkol_require_exhaustive_dispatch
# above) cannot be observed from a test — a build that fails produces no test
# run at all — so this covers what remains: registry density, name and payload
# totality, table/disposition agreement, and the UNREGISTERED qLLM geometric
# node types actually refusing under a live upstream gradient.
if(ESHKOL_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/backend/exhaustive_dispatch_test.cpp")
    add_executable(exhaustive_dispatch_test tests/backend/exhaustive_dispatch_test.cpp)
    target_compile_features(exhaustive_dispatch_test PRIVATE cxx_std_17)
    target_include_directories(exhaustive_dispatch_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    eshkol_target_llvm_includes(exhaustive_dispatch_test)
    if(LLVM_LIBRARY_DIRS)
        target_link_directories(exhaustive_dispatch_test PRIVATE ${LLVM_LIBRARY_DIRS})
    endif()
    target_link_libraries(exhaustive_dispatch_test PRIVATE eshkol-static ${ESHKOL_EXTRA_LINK_LIBS} ${LLVM_LIBS_LIST} ${LLVM_SYSTEM_LIBS_LIST})
    add_test(NAME exhaustive_dispatch COMMAND exhaustive_dispatch_test)
    set_tests_properties(exhaustive_dispatch PROPERTIES
        PASS_REGULAR_EXPRESSION "0 failed")
endif()

# The source-derived half of the same invariant: no registered dispatch site
# may carry a `default:`, every enum member must be named, and the arming
# (CMake flag or ESHKOL_EXHAUSTIVE_SWITCH_BEGIN) must still be in place. This
# is what catches the enforcement being REMOVED, which the compiler by
# definition cannot.
find_program(ESHKOL_PYTHON3_EXECUTABLE NAMES python3 python)
if(ESHKOL_BUILD_TESTS AND ESHKOL_PYTHON3_EXECUTABLE AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/scripts/gate_exhaustive_dispatch.py")
    add_test(NAME exhaustive_dispatch_gate
             COMMAND "${ESHKOL_PYTHON3_EXECUTABLE}"
                     "${CMAKE_CURRENT_SOURCE_DIR}/scripts/gate_exhaustive_dispatch.py"
                     --trace-dir "${CMAKE_CURRENT_SOURCE_DIR}/scripts/icc_traces")
    set(ESHKOL_PUBLIC_API_LINK_SOURCE "${CMAKE_CURRENT_BINARY_DIR}/compiler_public_api_linkage.cpp")
    add_custom_command(OUTPUT "${ESHKOL_PUBLIC_API_LINK_SOURCE}"
        COMMAND "${ESHKOL_PYTHON3_EXECUTABLE}"
                "${CMAKE_CURRENT_SOURCE_DIR}/scripts/gate_public_api_linkage.py"
                --generate "${ESHKOL_PUBLIC_API_LINK_SOURCE}"
        DEPENDS scripts/gate_public_api_linkage.py scripts/gate_compiler_architecture.py
                inc/eshkol/eshkol.h
        VERBATIM)
    add_executable(compiler_public_api_linkage "${ESHKOL_PUBLIC_API_LINK_SOURCE}")
    target_compile_features(compiler_public_api_linkage PRIVATE cxx_std_20)
    target_link_libraries(compiler_public_api_linkage PRIVATE eshkol-static
        ${ESHKOL_EXTRA_LINK_LIBS} ${LLVM_LIBS_LIST} ${LLVM_SYSTEM_LIBS_LIST})
    if(LLVM_LIBRARY_DIRS)
        target_link_directories(compiler_public_api_linkage PRIVATE ${LLVM_LIBRARY_DIRS})
    endif()
    add_test(NAME compiler_public_api_linkage
        COMMAND "${ESHKOL_PYTHON3_EXECUTABLE}"
                "${CMAKE_CURRENT_SOURCE_DIR}/scripts/gate_public_api_linkage.py"
                --run $<TARGET_FILE:compiler_public_api_linkage>)
    add_test(NAME compiler_public_api_linkage_selftest
        COMMAND "${ESHKOL_PYTHON3_EXECUTABLE}"
                "${CMAKE_CURRENT_SOURCE_DIR}/scripts/gate_public_api_linkage.py" --self-test)
    add_test(NAME compiler_architecture_gate
        COMMAND "${ESHKOL_PYTHON3_EXECUTABLE}"
                "${CMAKE_CURRENT_SOURCE_DIR}/scripts/gate_compiler_architecture.py")
    if(BUILD_REPL)
        add_test(NAME ast_callable_routing
            COMMAND "${ESHKOL_PYTHON3_EXECUTABLE}"
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/backend/run_ast_callable_routing.py"
                    --build "${CMAKE_CURRENT_BINARY_DIR}")
        set_tests_properties(ast_callable_routing PROPERTIES TIMEOUT 400)
    endif()
    add_test(NAME ast_routing_compile_mutations
        COMMAND "${ESHKOL_PYTHON3_EXECUTABLE}"
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/backend/ast_routing_compile_mutations.py"
                --generated-include "${ESHKOL_GENERATED_INCLUDE_DIR}" --cxx "${CMAKE_CXX_COMPILER}")
    add_test(NAME compiler_architecture_gate_selftest
        COMMAND "${ESHKOL_PYTHON3_EXECUTABLE}"
                "${CMAKE_CURRENT_SOURCE_DIR}/scripts/gate_compiler_architecture.py" --self-test)
    add_test(NAME compiler_gate_sensitivity
             COMMAND "${ESHKOL_PYTHON3_EXECUTABLE}"
                     "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_compiler_assurance.py"
                     --output "${CMAKE_CURRENT_BINARY_DIR}/compiler-assurance-evidence")
    add_test(NAME compiler_gate_sensitivity_selftest
             COMMAND "${ESHKOL_PYTHON3_EXECUTABLE}"
                     "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_compiler_assurance.py" --self-test)
    if(TARGET eshkol-run)
        add_test(NAME compiler_runtime_capabilities
                 COMMAND "${ESHKOL_PYTHON3_EXECUTABLE}"
                         "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_compiler_assurance.py"
                         --runtime-only --binary $<TARGET_FILE:eshkol-run>
                         --output "${CMAKE_CURRENT_BINARY_DIR}/compiler-capability-evidence")
    endif()
    add_test(NAME exhaustive_dispatch_gate_selftest
             COMMAND "${ESHKOL_PYTHON3_EXECUTABLE}"
                     "${CMAKE_CURRENT_SOURCE_DIR}/scripts/gate_exhaustive_dispatch.py"
                     --self-test)

    # ADR-0002 / SW-48: compile and execute the dense tensor AD gradcheck in
    # both codegen lowerings, then compare the gradients byte-for-byte and
    # require the dense tape to be smaller.  This is intentionally a CTest
    # entry rather than a source-only assertion: an unexecuted dense node is
    # the defect this test exists to prevent.
    if(TARGET eshkol-run AND EXISTS
       "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_dense_tensor_ad_gate.sh")
        add_test(
            NAME dense_tensor_ad_gradcheck
            COMMAND ${CMAKE_COMMAND} -E env
                    "BUILD_DIR=${CMAKE_CURRENT_BINARY_DIR}"
                    bash "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_dense_tensor_ad_gate.sh")
        set_tests_properties(dense_tensor_ad_gradcheck PROPERTIES
            TIMEOUT 900
            PASS_REGULAR_EXPRESSION "dense tensor AD gate: PASS"
            FAIL_REGULAR_EXPRESSION "dense tensor AD gate: FAIL|fatal signal|LLVM module verification failed")
    endif()
endif()

# Issue #551: forward-mode dual values inside Scheme vectors must survive the
# tensor boundary used by transformer operations.  The test retains all three
# original reproducers, checks attention and layer-norm against independent
# central differences, and runs in both JIT and AOT modes.
if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/issue_551_tensor_transformer_dual_test.esk")
    add_test(
        NAME issue_551_tensor_transformer_dual_runtime_smoke
        COMMAND $<TARGET_FILE:eshkol-run>
                -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/issue_551_tensor_transformer_dual_test.esk"
                -L"${CMAKE_CURRENT_BINARY_DIR}"
    )
    set_tests_properties(issue_551_tensor_transformer_dual_runtime_smoke
        PROPERTIES
            TIMEOUT 300
            PASS_REGULAR_EXPRESSION "PASS: issue_551_tensor_transformer_dual_test"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    add_test(
        NAME issue_551_tensor_transformer_dual_aot_smoke
        COMMAND sh -c
            "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/issue_551_tensor_transformer_dual_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/issue_551_tensor_transformer_dual_test.esk' -L'${CMAKE_CURRENT_BINARY_DIR}' && '${CMAKE_CURRENT_BINARY_DIR}/issue_551_tensor_transformer_dual_aot'"
    )
    set_tests_properties(issue_551_tensor_transformer_dual_aot_smoke
        PROPERTIES
            TIMEOUT 300
            PASS_REGULAR_EXPRESSION "PASS: issue_551_tensor_transformer_dual_test"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
endif()

if(ESHKOL_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/backend/tensor_backward_dual_impl_gradcheck_test.cpp")
    add_executable(tensor_backward_dual_impl_gradcheck_test
        tests/backend/tensor_backward_dual_impl_gradcheck_test.cpp)
    target_compile_features(tensor_backward_dual_impl_gradcheck_test PRIVATE cxx_std_17)
    target_include_directories(tensor_backward_dual_impl_gradcheck_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    eshkol_target_llvm_includes(tensor_backward_dual_impl_gradcheck_test)
    if(LLVM_LIBRARY_DIRS)
        target_link_directories(tensor_backward_dual_impl_gradcheck_test PRIVATE ${LLVM_LIBRARY_DIRS})
    endif()
    target_link_libraries(tensor_backward_dual_impl_gradcheck_test PRIVATE eshkol-static ${ESHKOL_EXTRA_LINK_LIBS} ${LLVM_LIBS_LIST} ${LLVM_SYSTEM_LIBS_LIST})
    add_test(NAME tensor_backward_dual_impl_gradcheck
             COMMAND tensor_backward_dual_impl_gradcheck_test)
    set_tests_properties(tensor_backward_dual_impl_gradcheck PROPERTIES
        PASS_REGULAR_EXPRESSION "0 failed")
endif()

# Arena growth, dedicated large blocks, the pool bound at region exit and the
# indexed ownership test: block counts, bytes and index rebuilds, no timing.
if(ESHKOL_BUILD_TESTS)
    add_executable(runtime_arena_growth_test tests/core/runtime_arena_growth_test.cpp)
    target_compile_features(runtime_arena_growth_test PRIVATE cxx_std_17)
    target_include_directories(runtime_arena_growth_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    eshkol_target_llvm_includes(runtime_arena_growth_test)
    if(LLVM_LIBRARY_DIRS)
        target_link_directories(runtime_arena_growth_test PRIVATE ${LLVM_LIBRARY_DIRS})
    endif()
    target_link_libraries(runtime_arena_growth_test PRIVATE eshkol-static ${ESHKOL_EXTRA_LINK_LIBS} ${LLVM_LIBS_LIST} ${LLVM_SYSTEM_LIBS_LIST})
    add_test(NAME runtime_arena_growth_test COMMAND runtime_arena_growth_test)
    set_tests_properties(runtime_arena_growth_test PROPERTIES
        TIMEOUT 120 LABELS "memory;regions;regression"
        PASS_REGULAR_EXPRESSION "RESULT: PASS")
endif()

if(ESHKOL_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/runtime_arena_core_test.cpp")
    add_executable(runtime_arena_core_test tests/core/runtime_arena_core_test.cpp)
    target_compile_features(runtime_arena_core_test PRIVATE cxx_std_17)
    target_include_directories(runtime_arena_core_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    eshkol_target_llvm_includes(runtime_arena_core_test)
    if(LLVM_LIBRARY_DIRS)
        target_link_directories(runtime_arena_core_test PRIVATE ${LLVM_LIBRARY_DIRS})
    endif()
    target_link_libraries(runtime_arena_core_test PRIVATE eshkol-static ${ESHKOL_EXTRA_LINK_LIBS} ${LLVM_LIBS_LIST} ${LLVM_SYSTEM_LIBS_LIST})
    add_test(NAME runtime_arena_core_test COMMAND runtime_arena_core_test)
endif()

if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run AND UNIX AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/codegen/aot_module_cache_output_test.sh")
    add_test(NAME aot_module_cache_output_test
        COMMAND ${CMAKE_COMMAND} -E env
            "BUILD_DIR=${CMAKE_CURRENT_BINARY_DIR}"
            "ESHKOL_RUN=$<TARGET_FILE:eshkol-run>"
            "ESHKOL_TEST_TMP_ROOT=${CMAKE_CURRENT_SOURCE_DIR}/.scratch"
            bash "${CMAKE_CURRENT_SOURCE_DIR}/tests/codegen/aot_module_cache_output_test.sh")
    set_tests_properties(aot_module_cache_output_test PROPERTIES TIMEOUT 90)
endif()

if(ESHKOL_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/runtime_arena_cpp_test.cpp")
    add_executable(runtime_arena_cpp_test tests/core/runtime_arena_cpp_test.cpp)
    target_compile_features(runtime_arena_cpp_test PRIVATE cxx_std_17)
    target_include_directories(runtime_arena_cpp_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    eshkol_target_llvm_includes(runtime_arena_cpp_test)
    if(LLVM_LIBRARY_DIRS)
        target_link_directories(runtime_arena_cpp_test PRIVATE ${LLVM_LIBRARY_DIRS})
    endif()
    target_link_libraries(runtime_arena_cpp_test PRIVATE eshkol-static ${ESHKOL_EXTRA_LINK_LIBS} ${LLVM_LIBS_LIST} ${LLVM_SYSTEM_LIBS_LIST})
    add_test(NAME runtime_arena_cpp_test COMMAND runtime_arena_cpp_test)
endif()

if(ESHKOL_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/runtime_object_alloc_test.cpp")
    add_executable(runtime_object_alloc_test tests/core/runtime_object_alloc_test.cpp)
    target_compile_features(runtime_object_alloc_test PRIVATE cxx_std_17)
    target_include_directories(runtime_object_alloc_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    eshkol_target_llvm_includes(runtime_object_alloc_test)
    if(LLVM_LIBRARY_DIRS)
        target_link_directories(runtime_object_alloc_test PRIVATE ${LLVM_LIBRARY_DIRS})
    endif()
    target_link_libraries(runtime_object_alloc_test PRIVATE eshkol-static ${ESHKOL_EXTRA_LINK_LIBS} ${LLVM_LIBS_LIST} ${LLVM_SYSTEM_LIBS_LIST})
    add_test(NAME runtime_object_alloc_test COMMAND runtime_object_alloc_test)
endif()

if(ESHKOL_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/memory_abi_v2_test.cpp")
    add_executable(memory_abi_v2_test tests/core/memory_abi_v2_test.cpp)
    target_compile_features(memory_abi_v2_test PRIVATE cxx_std_17)
    target_include_directories(memory_abi_v2_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    eshkol_target_llvm_includes(memory_abi_v2_test)
    if(LLVM_LIBRARY_DIRS)
        target_link_directories(memory_abi_v2_test PRIVATE ${LLVM_LIBRARY_DIRS})
    endif()
    target_link_libraries(memory_abi_v2_test PRIVATE eshkol-static ${ESHKOL_EXTRA_LINK_LIBS} ${LLVM_LIBS_LIST} ${LLVM_SYSTEM_LIBS_LIST})
    add_test(NAME memory_abi_v2_test COMMAND memory_abi_v2_test)
endif()

# Pins the heap object ABI — header size, every field offset and width, payload
# alignment, and the link-time guard symbol. A change to the object layout has
# no runtime discriminator (see inc/eshkol/abi_fingerprint.h), so an accidental
# one produces wrong data rather than an error. This test is the tripwire.
if(ESHKOL_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/abi_layout_pin_test.cpp")
    add_executable(abi_layout_pin_test tests/core/abi_layout_pin_test.cpp)
    target_compile_features(abi_layout_pin_test PRIVATE cxx_std_17)
    target_include_directories(abi_layout_pin_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    eshkol_target_llvm_includes(abi_layout_pin_test)
    if(LLVM_LIBRARY_DIRS)
        target_link_directories(abi_layout_pin_test PRIVATE ${LLVM_LIBRARY_DIRS})
    endif()
    target_link_libraries(abi_layout_pin_test PRIVATE eshkol-static ${ESHKOL_EXTRA_LINK_LIBS} ${LLVM_LIBS_LIST} ${LLVM_SYSTEM_LIBS_LIST})
    add_test(NAME abi_layout_pin_test COMMAND abi_layout_pin_test)
endif()

# Native CE gradient values and loss refusal contracts on both tape lowerings.
if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run)
    find_package(Python3 COMPONENTS Interpreter QUIET)
    if(Python3_Interpreter_FOUND)
        add_test(NAME cross_entropy_gradient_harness_selftest
            COMMAND ${Python3_EXECUTABLE}
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/cross_entropy_gradient_test.py"
                --self-test)
        foreach(ce_mode jit aot)
            foreach(ce_dense 0 1)
                add_test(NAME cross_entropy_gradient_${ce_mode}_dense${ce_dense}
                    COMMAND ${Python3_EXECUTABLE}
                        "${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/cross_entropy_gradient_test.py"
                        --compiler $<TARGET_FILE:eshkol-run>
                        --build-dir "${CMAKE_CURRENT_BINARY_DIR}"
                        --mode ${ce_mode} --dense ${ce_dense})
                set_tests_properties(cross_entropy_gradient_${ce_mode}_dense${ce_dense}
                    PROPERTIES TIMEOUT 900)
            endforeach()
        endforeach()
    endif()
endif()

# The layout-dependence ratchet. Regenerable machine inventory of every site
# that depends on the current object header, baselined at .icc/abi-header-baseline.json;
# fails when a commit introduces a new one outside the accessor.
if(ESHKOL_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/scripts/abi_header_inventory.py")
    find_package(Python3 COMPONENTS Interpreter QUIET)
    if(Python3_Interpreter_FOUND)
    add_test(NAME abi_header_inventory_ratchet
             COMMAND ${Python3_EXECUTABLE}
                     ${CMAKE_CURRENT_SOURCE_DIR}/scripts/abi_header_inventory.py
                     check --repo ${CMAKE_CURRENT_SOURCE_DIR})
    # The lexical test above is portable. This test is authoritative: when
    # --clang was requested but libclang or a translation unit is unavailable,
    # the generator exits non-zero instead of treating the incomplete scan as
    # a green baseline check.
    add_test(NAME abi_header_inventory_semantic_ratchet
             COMMAND ${Python3_EXECUTABLE}
                     ${CMAKE_CURRENT_SOURCE_DIR}/scripts/abi_header_inventory.py
                     check --clang --repo ${CMAKE_CURRENT_SOURCE_DIR})
    add_test(NAME abi_header_inventory_selftest
             COMMAND ${Python3_EXECUTABLE}
                     ${CMAKE_CURRENT_SOURCE_DIR}/scripts/abi_header_inventory.py
                     selftest --repo ${CMAKE_CURRENT_SOURCE_DIR})
    # The negative control temporarily injects a source site. Quiesce other
    # tests so concurrent source readers cannot observe that deliberate edit.
    set_tests_properties(abi_header_inventory_selftest PROPERTIES RUN_SERIAL TRUE)
    # The inventory resolves the compile database and the compiler under
    # BUILD_DIR; name this build tree so the ratchet reads the database CMake
    # just wrote, wherever it was configured.
    set_tests_properties(abi_header_inventory_ratchet
                         abi_header_inventory_semantic_ratchet
                         abi_header_inventory_selftest
                         PROPERTIES ENVIRONMENT "BUILD_DIR=${CMAKE_CURRENT_BINARY_DIR}")
endif()
endif()


if(ESHKOL_BUILD_TESTS AND Python3_Interpreter_FOUND AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/wasm_geometry_guard_test.py")
    add_test(NAME wasm_geometry_guard_test
             COMMAND ${Python3_EXECUTABLE}
                     ${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/wasm_geometry_guard_test.py)
endif()

# The AOT harness's own controls: scripts/run_stdlib_aot.cmake must reject a
# zero-exit run with no verdict, a FAIL line beside a PASS verdict, a failed
# compile and a compiler diagnostic. docs/TESTING.md describes these controls,
# so CTest runs them.
if(ESHKOL_BUILD_TESTS AND Python3_Interpreter_FOUND AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/test_stdlib_aot_runner.py")
    add_test(NAME stdlib_aot_runner_controls
             COMMAND ${Python3_EXECUTABLE}
                     ${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/test_stdlib_aot_runner.py)
    set_tests_properties(stdlib_aot_runner_controls PROPERTIES TIMEOUT 300)
endif()

# Release-invariant contracts are source-level checks for the architecture
# model and the typed receipts emitted before the release architecture grade.
# Keep them in CTest so normal developer and CI test selections exercise the
# same contracts as the release workflow.
if(ESHKOL_BUILD_TESTS AND Python3_Interpreter_FOUND)
    add_test(NAME release_build_identity
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/release_build_identity.py"
                "$<TARGET_FILE:eshkol-run>" "${CMAKE_CURRENT_BINARY_DIR}")
    if(UNIX)
        add_test(NAME release_qubit_compile_contract
            COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/tests/typesystem/qubit_no_cloning_gate.sh"
                    "$<TARGET_FILE:eshkol-run>" "${CMAKE_CURRENT_BINARY_DIR}")
    endif()
    foreach(_release_invariant_test IN ITEMS
            test_release_invariant_contracts
            test_release_gate_inputs
            test_example_catalogue
            test_cuda_benchmark_metadata
            test_release_publication_contract
            test_release_readiness_guard
            test_release_automation_workflow
            test_release_autopilot
            test_v1_3_release_evidence_recipe
            test_release_probe_receipts
            test_icc_smoke_scope
            test_release_harness_paths
            test_repl_smoke
            test_native_image_io_contract
            test_surface_release_notes_scope)
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/${_release_invariant_test}.py")
            add_test(NAME ${_release_invariant_test}
                COMMAND ${Python3_EXECUTABLE}
                    ${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/${_release_invariant_test}.py)
            set_tests_properties(${_release_invariant_test} PROPERTIES
                LABELS "toolchain;release-invariants")
        endif()
    endforeach()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/wasm_flat_ad_import_test.py")
        # The runtime half needs Node.js; without it the test runs the
        # generator self-test and reports itself skipped (exit 77).
        find_program(NODE_EXECUTABLE node)
        set(_wasm_flat_ad_node_args)
        if(NODE_EXECUTABLE)
            set(_wasm_flat_ad_node_args --node ${NODE_EXECUTABLE})
        endif()
        add_test(NAME wasm_flat_ad_import_test
            COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/wasm_flat_ad_import_test.py
                ${_wasm_flat_ad_node_args})
        set_tests_properties(wasm_flat_ad_import_test PROPERTIES
            LABELS "toolchain;wasm;imports"
            SKIP_RETURN_CODE 77)
        find_program(ESHKOL_WASM_TEST_CLANG NAMES clang clang-21 clang-20
            HINTS "${ESHKOL_LLVM_ROOT}/bin" "${LLVM_TOOLS_BINARY_DIR}")
        set(_wasm_tensor_clang_args)
        if(ESHKOL_WASM_TEST_CLANG)
            set(_wasm_tensor_clang_args --clang ${ESHKOL_WASM_TEST_CLANG})
        endif()
        add_test(NAME wasm_tensor_jet_runtime_test
            COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/wasm_tensor_jet_runtime_test.py
                --compiler $<TARGET_FILE:eshkol-run>
                ${_wasm_flat_ad_node_args} ${_wasm_tensor_clang_args})
        set_tests_properties(wasm_tensor_jet_runtime_test PROPERTIES
            LABELS "toolchain;wasm;imports;autodiff"
            TIMEOUT 120 SKIP_RETURN_CODE 77)
        add_test(NAME wasm_string_split_runtime_test
            COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/wasm_string_split_runtime_test.py
                --compiler $<TARGET_FILE:eshkol-run> ${_wasm_flat_ad_node_args})
        set_tests_properties(wasm_string_split_runtime_test PROPERTIES
            LABELS "toolchain;wasm;imports;string" TIMEOUT 120 SKIP_RETURN_CODE 77)
        add_test(NAME wasm_closure_runtime_test
            COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/wasm_closure_runtime_test.py
                --compiler $<TARGET_FILE:eshkol-run> ${_wasm_flat_ad_node_args})
        set_tests_properties(wasm_closure_runtime_test PROPERTIES
            LABELS "toolchain;wasm;imports;closure" TIMEOUT 120 SKIP_RETURN_CODE 77)
    endif()
endif()

if(ESHKOL_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/wasm_geometry_guard_runtime_test.js")
    find_program(NODE_EXECUTABLE node)
    if(NODE_EXECUTABLE)
        add_test(NAME wasm_geometry_guard_runtime_test
                 COMMAND ${NODE_EXECUTABLE}
                         ${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/wasm_geometry_guard_runtime_test.js)
        set_tests_properties(wasm_geometry_guard_runtime_test PROPERTIES
            WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
        add_test(NAME wasm_broadcast_shape_test
                 COMMAND ${NODE_EXECUTABLE}
                         ${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/wasm_broadcast_shape_test.js)
        set_tests_properties(wasm_broadcast_shape_test PROPERTIES
            WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
    endif()
endif()

# WebGPU browser backend. The contract test needs only node; the live and
# differential gates drive Chrome through Playwright and need a WebGPU device,
# so they carry the `webgpu` label and are run by gpu-execution-gate.yml.
if(ESHKOL_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/webgpu/webgpu_regressions_test.mjs")
    find_program(NODE_EXECUTABLE node)
    if(NODE_EXECUTABLE)
        add_test(NAME webgpu_regressions_test
                 COMMAND ${NODE_EXECUTABLE}
                         ${CMAKE_CURRENT_SOURCE_DIR}/tests/webgpu/webgpu_regressions_test.mjs)
        set_tests_properties(webgpu_regressions_test PROPERTIES
            WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
        add_test(NAME webgpu_live_test
                 COMMAND ${NODE_EXECUTABLE}
                         ${CMAKE_CURRENT_SOURCE_DIR}/tests/webgpu/webgpu_live_test.mjs)
        add_test(NAME webgpu_diff_gate
                 COMMAND ${NODE_EXECUTABLE}
                         ${CMAKE_CURRENT_SOURCE_DIR}/scripts/lib/webgpu_diff_runner.mjs)
        add_test(NAME webgpu_vm_test
                 COMMAND ${NODE_EXECUTABLE}
                         ${CMAKE_CURRENT_SOURCE_DIR}/tests/webgpu/webgpu_vm_test.mjs)
        add_test(NAME webgpu_shared_backend_race_test
                 COMMAND ${NODE_EXECUTABLE}
                         ${CMAKE_CURRENT_SOURCE_DIR}/tests/webgpu/shared_backend_race_test.mjs)
        add_test(NAME webgpu_division_parity_test
                 COMMAND ${NODE_EXECUTABLE}
                         ${CMAKE_CURRENT_SOURCE_DIR}/tests/webgpu/division_parity_test.mjs)
        set_tests_properties(webgpu_live_test webgpu_diff_gate webgpu_vm_test
            webgpu_shared_backend_race_test webgpu_division_parity_test PROPERTIES
            WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
            LABELS webgpu)
    endif()
endif()

if(ESHKOL_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/numeric/tensor_division_parity_test.py")
    find_package(Python3 COMPONENTS Interpreter REQUIRED)
    add_test(NAME tensor_division_parity_test
             COMMAND ${Python3_EXECUTABLE}
                     ${CMAKE_CURRENT_SOURCE_DIR}/tests/numeric/tensor_division_parity_test.py
                     ${CMAKE_CURRENT_BINARY_DIR})
    set_tests_properties(tensor_division_parity_test PROPERTIES
        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
        TIMEOUT 300)
endif()

if(ESHKOL_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/runtime_tagged_cons_test.cpp")
    add_executable(runtime_tagged_cons_test tests/core/runtime_tagged_cons_test.cpp)
    target_compile_features(runtime_tagged_cons_test PRIVATE cxx_std_17)
    target_include_directories(runtime_tagged_cons_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    eshkol_target_llvm_includes(runtime_tagged_cons_test)
    if(LLVM_LIBRARY_DIRS)
        target_link_directories(runtime_tagged_cons_test PRIVATE ${LLVM_LIBRARY_DIRS})
    endif()
    target_link_libraries(runtime_tagged_cons_test PRIVATE eshkol-static ${ESHKOL_EXTRA_LINK_LIBS} ${LLVM_LIBS_LIST} ${LLVM_SYSTEM_LIBS_LIST})
    add_test(NAME runtime_tagged_cons_test COMMAND runtime_tagged_cons_test)
endif()

if(ESHKOL_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/execution_profile_test.cpp")
    add_executable(execution_profile_test tests/toolchain/execution_profile_test.cpp)
    target_compile_features(execution_profile_test PRIVATE cxx_std_17)
    target_include_directories(execution_profile_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/inc")
    eshkol_target_llvm_includes(execution_profile_test)
    if(LLVM_LIBRARY_DIRS)
        target_link_directories(execution_profile_test PRIVATE ${LLVM_LIBRARY_DIRS})
    endif()
    target_link_libraries(execution_profile_test PRIVATE
        eshkol-static
        ${ESHKOL_EXTRA_LINK_LIBS}
        ${LLVM_LIBS_LIST}
        ${LLVM_SYSTEM_LIBS_LIST}
    )
    add_test(NAME execution_profile_test COMMAND execution_profile_test)
endif()

if(ESHKOL_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/eshkol_run_profile_cli_test.cpp")
    add_executable(eshkol_run_profile_cli_test tests/toolchain/eshkol_run_profile_cli_test.cpp)
    target_compile_features(eshkol_run_profile_cli_test PRIVATE cxx_std_17)
    add_dependencies(eshkol_run_profile_cli_test eshkol-run)
    add_test(
        NAME eshkol_run_profile_cli_test
        COMMAND eshkol_run_profile_cli_test $<TARGET_FILE:eshkol-run>
    )
endif()

if(ESHKOL_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/compiler_input_extension_test.py")
    add_test(
        NAME compiler_input_extension_cli
        COMMAND ${Python3_EXECUTABLE}
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/compiler_input_extension_test.py"
                "$<TARGET_FILE:eshkol-run>")
    set_tests_properties(compiler_input_extension_cli PROPERTIES TIMEOUT 180)
endif()

if(NOT WIN32 AND ESHKOL_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/freestanding_object_smoke_test.cpp")
    get_filename_component(ESHKOL_LLVM_BIN_DIR "${LLVM_CONFIG_EXECUTABLE}" DIRECTORY)
    find_program(ESHKOL_LLVM_DIS_EXECUTABLE
        NAMES llvm-dis
        HINTS "${ESHKOL_LLVM_BIN_DIR}"
        NO_DEFAULT_PATH)
    if(NOT ESHKOL_LLVM_DIS_EXECUTABLE)
        find_program(ESHKOL_LLVM_DIS_EXECUTABLE NAMES llvm-dis)
    endif()

    add_executable(freestanding_object_smoke_test tests/toolchain/freestanding_object_smoke_test.cpp)
    target_compile_features(freestanding_object_smoke_test PRIVATE cxx_std_17)
    add_dependencies(freestanding_object_smoke_test eshkol-run)
    if(ESHKOL_LLVM_DIS_EXECUTABLE)
        add_test(
            NAME freestanding_object_smoke_test
            COMMAND freestanding_object_smoke_test $<TARGET_FILE:eshkol-run> "${ESHKOL_LLVM_DIS_EXECUTABLE}"
        )
    else()
        add_test(
            NAME freestanding_object_smoke_test
            COMMAND freestanding_object_smoke_test $<TARGET_FILE:eshkol-run>
        )
    endif()

    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/freestanding_lowlevel_object_test.cpp")
        add_executable(freestanding_lowlevel_object_test tests/toolchain/freestanding_lowlevel_object_test.cpp)
        target_compile_features(freestanding_lowlevel_object_test PRIVATE cxx_std_17)
        add_dependencies(freestanding_lowlevel_object_test eshkol-run)
        if(ESHKOL_LLVM_DIS_EXECUTABLE)
            add_test(
                NAME freestanding_lowlevel_object_test
                COMMAND freestanding_lowlevel_object_test $<TARGET_FILE:eshkol-run> "${ESHKOL_LLVM_DIS_EXECUTABLE}"
            )
        else()
            add_test(
                NAME freestanding_lowlevel_object_test
                COMMAND freestanding_lowlevel_object_test $<TARGET_FILE:eshkol-run>
            )
        endif()
    endif()

    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/os_u1_kernel_abi_test.cpp")
        add_executable(os_u1_kernel_abi_test tests/toolchain/os_u1_kernel_abi_test.cpp)
        target_compile_features(os_u1_kernel_abi_test PRIVATE cxx_std_17)
        add_dependencies(os_u1_kernel_abi_test eshkol-run)
        if(ESHKOL_LLVM_DIS_EXECUTABLE)
            add_test(
                NAME os_u1_kernel_abi_test
                COMMAND os_u1_kernel_abi_test $<TARGET_FILE:eshkol-run> "${ESHKOL_LLVM_DIS_EXECUTABLE}"
            )
        else()
            add_test(
                NAME os_u1_kernel_abi_test
                COMMAND os_u1_kernel_abi_test $<TARGET_FILE:eshkol-run>
            )
        endif()
    endif()

    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/os_u2_hardware_layouts_test.cpp")
        add_executable(os_u2_hardware_layouts_test tests/toolchain/os_u2_hardware_layouts_test.cpp)
        target_compile_features(os_u2_hardware_layouts_test PRIVATE cxx_std_17)
        add_dependencies(os_u2_hardware_layouts_test eshkol-run)
        if(ESHKOL_LLVM_DIS_EXECUTABLE)
            add_test(
                NAME os_u2_hardware_layouts_test
                COMMAND os_u2_hardware_layouts_test $<TARGET_FILE:eshkol-run> "${ESHKOL_LLVM_DIS_EXECUTABLE}"
            )
        else()
            add_test(
                NAME os_u2_hardware_layouts_test
                COMMAND os_u2_hardware_layouts_test $<TARGET_FILE:eshkol-run>
            )
        endif()
    endif()

    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/os_u3_stdlib_and_oalr_hooks_test.cpp")
        add_executable(os_u3_stdlib_and_oalr_hooks_test tests/toolchain/os_u3_stdlib_and_oalr_hooks_test.cpp)
        target_compile_features(os_u3_stdlib_and_oalr_hooks_test PRIVATE cxx_std_17)
        add_dependencies(os_u3_stdlib_and_oalr_hooks_test eshkol-run)
        if(ESHKOL_LLVM_DIS_EXECUTABLE)
            add_test(
                NAME os_u3_stdlib_and_oalr_hooks_test
                COMMAND os_u3_stdlib_and_oalr_hooks_test $<TARGET_FILE:eshkol-run> "${ESHKOL_LLVM_DIS_EXECUTABLE}"
            )
        else()
            add_test(
                NAME os_u3_stdlib_and_oalr_hooks_test
                COMMAND os_u3_stdlib_and_oalr_hooks_test $<TARGET_FILE:eshkol-run>
            )
        endif()
    endif()

    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/os_u3_oalr_page_hooks_test.cpp")
        add_executable(os_u3_oalr_page_hooks_test tests/toolchain/os_u3_oalr_page_hooks_test.cpp)
        target_compile_features(os_u3_oalr_page_hooks_test PRIVATE cxx_std_17)
        target_link_libraries(os_u3_oalr_page_hooks_test PRIVATE eshkol-runtime)
        add_test(
            NAME os_u3_oalr_page_hooks_test
            COMMAND os_u3_oalr_page_hooks_test
        )
    endif()

    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/os_u4_userspace_elf_test.cpp")
        add_executable(os_u4_userspace_elf_test tests/toolchain/os_u4_userspace_elf_test.cpp)
        target_compile_features(os_u4_userspace_elf_test PRIVATE cxx_std_17)
        add_dependencies(os_u4_userspace_elf_test eshkol-run)
        if(ESHKOL_LLVM_DIS_EXECUTABLE)
            add_test(
                NAME os_u4_userspace_elf_test
                COMMAND os_u4_userspace_elf_test $<TARGET_FILE:eshkol-run> "${ESHKOL_LLVM_DIS_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/inc"
            )
        else()
            add_test(
                NAME os_u4_userspace_elf_test
                COMMAND os_u4_userspace_elf_test $<TARGET_FILE:eshkol-run> "" "${CMAKE_CURRENT_SOURCE_DIR}/inc"
            )
        endif()
    endif()

    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/lib/core/os_vm_shell.c" AND
       EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/os_u5_in_os_vm_test.cpp")
        add_library(eshkol-os-vm-shell STATIC lib/core/os_vm_shell.c)
        target_include_directories(eshkol-os-vm-shell PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/inc")
        target_compile_features(eshkol-os-vm-shell PRIVATE c_std_11)
        if(CMAKE_C_COMPILER_ID MATCHES "Clang|GNU")
            target_compile_options(eshkol-os-vm-shell PRIVATE -ffreestanding -fno-builtin -fno-stack-protector -Wall -Wextra -Werror)
        endif()

        add_executable(os_u5_in_os_vm_test tests/toolchain/os_u5_in_os_vm_test.cpp)
        target_compile_features(os_u5_in_os_vm_test PRIVATE cxx_std_17)
        target_link_libraries(os_u5_in_os_vm_test PRIVATE eshkol-os-vm-shell)
        add_dependencies(os_u5_in_os_vm_test eshkol-run eshkol-os-vm-shell)
        if(ESHKOL_LLVM_DIS_EXECUTABLE)
            add_test(
                NAME os_u5_in_os_vm_test
                COMMAND os_u5_in_os_vm_test $<TARGET_FILE:eshkol-run> "${ESHKOL_LLVM_DIS_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}" $<TARGET_FILE:eshkol-os-vm-shell>
            )
        else()
            add_test(
                NAME os_u5_in_os_vm_test
                COMMAND os_u5_in_os_vm_test $<TARGET_FILE:eshkol-run> "" "${CMAKE_CURRENT_SOURCE_DIR}" $<TARGET_FILE:eshkol-os-vm-shell>
            )
        endif()
    endif()

    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/lib/core/os_self_host.c" AND
       EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/os_u6_native_self_host_test.cpp")
        add_library(eshkol-os-self-host STATIC
            lib/core/os_self_host.c
        )
        target_include_directories(eshkol-os-self-host PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/inc")
        target_compile_features(eshkol-os-self-host PRIVATE c_std_11)
        if(CMAKE_C_COMPILER_ID MATCHES "Clang|GNU")
            target_compile_options(eshkol-os-self-host PRIVATE -ffreestanding -fno-builtin -fno-stack-protector -Wall -Wextra -Werror)
        endif()

        add_executable(os_u6_native_self_host_test tests/toolchain/os_u6_native_self_host_test.cpp)
        target_compile_features(os_u6_native_self_host_test PRIVATE cxx_std_17)
        target_link_libraries(os_u6_native_self_host_test PRIVATE eshkol-os-self-host eshkol-os-vm-shell)
        add_dependencies(os_u6_native_self_host_test eshkol-os-self-host eshkol-os-vm-shell)
        if(ESHKOL_LLVM_DIS_EXECUTABLE)
            add_test(
                NAME os_u6_native_self_host_test
                COMMAND os_u6_native_self_host_test "${ESHKOL_LLVM_DIS_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}" $<TARGET_FILE:eshkol-os-self-host>
            )
        else()
            add_test(
                NAME os_u6_native_self_host_test
                COMMAND os_u6_native_self_host_test "" "${CMAKE_CURRENT_SOURCE_DIR}" $<TARGET_FILE:eshkol-os-self-host>
            )
        endif()
    endif()

    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/lib/core/os_drivers_vfs.c" AND
       EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/os_k4_drivers_vfs_test.cpp")
        add_library(eshkol-os-drivers-vfs STATIC lib/core/os_drivers_vfs.c)
        target_include_directories(eshkol-os-drivers-vfs PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/inc")
        target_compile_features(eshkol-os-drivers-vfs PRIVATE c_std_11)
        if(CMAKE_C_COMPILER_ID MATCHES "Clang|GNU")
            target_compile_options(eshkol-os-drivers-vfs PRIVATE -ffreestanding -fno-builtin -fno-stack-protector -Wall -Wextra -Werror)
        endif()

        add_executable(os_k4_drivers_vfs_test tests/toolchain/os_k4_drivers_vfs_test.cpp)
        target_compile_features(os_k4_drivers_vfs_test PRIVATE cxx_std_17)
        target_link_libraries(os_k4_drivers_vfs_test PRIVATE eshkol-os-drivers-vfs)
        add_dependencies(os_k4_drivers_vfs_test eshkol-os-drivers-vfs)
        if(ESHKOL_LLVM_DIS_EXECUTABLE)
            add_test(
                NAME os_k4_drivers_vfs_test
                COMMAND os_k4_drivers_vfs_test "${ESHKOL_LLVM_DIS_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}" $<TARGET_FILE:eshkol-os-drivers-vfs>
            )
        else()
            add_test(
                NAME os_k4_drivers_vfs_test
                COMMAND os_k4_drivers_vfs_test "" "${CMAKE_CURRENT_SOURCE_DIR}" $<TARGET_FILE:eshkol-os-drivers-vfs>
            )
        endif()
    endif()

    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/lib/core/os_k5_k6_services.c" AND
       EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/os_k5_k6_services_selfhost_test.cpp")
        add_library(eshkol-os-k5-k6-services STATIC lib/core/os_k5_k6_services.c)
        target_include_directories(eshkol-os-k5-k6-services PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/inc")
        target_compile_features(eshkol-os-k5-k6-services PRIVATE c_std_11)
        if(CMAKE_C_COMPILER_ID MATCHES "Clang|GNU")
            target_compile_options(eshkol-os-k5-k6-services PRIVATE -ffreestanding -fno-builtin -fno-stack-protector -Wall -Wextra -Werror)
        endif()

        add_executable(os_k5_k6_services_selfhost_test tests/toolchain/os_k5_k6_services_selfhost_test.cpp)
        target_compile_features(os_k5_k6_services_selfhost_test PRIVATE cxx_std_17)
        target_link_libraries(os_k5_k6_services_selfhost_test PRIVATE
            eshkol-os-k5-k6-services eshkol-os-drivers-vfs eshkol-os-self-host eshkol-os-vm-shell)
        add_dependencies(os_k5_k6_services_selfhost_test
            eshkol-os-k5-k6-services eshkol-os-drivers-vfs eshkol-os-self-host eshkol-os-vm-shell)
        if(ESHKOL_LLVM_DIS_EXECUTABLE)
            add_test(
                NAME os_k5_k6_services_selfhost_test
                COMMAND os_k5_k6_services_selfhost_test "${ESHKOL_LLVM_DIS_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}" $<TARGET_FILE:eshkol-os-k5-k6-services>
            )
        else()
            add_test(
                NAME os_k5_k6_services_selfhost_test
                COMMAND os_k5_k6_services_selfhost_test "" "${CMAKE_CURRENT_SOURCE_DIR}" $<TARGET_FILE:eshkol-os-k5-k6-services>
            )
        endif()
    endif()

    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/lib/kernel/k1_boot_traps.c" AND
       EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/kernel/k1_boot_traps_test.cpp")
        add_library(eshkol-kernel-k1 STATIC
            lib/kernel/k1_boot_traps.c
            lib/kernel/arch/k1_arch_x86_64.c
            lib/kernel/arch/k1_arch_aarch64.c
            lib/kernel/arch/k1_arch_riscv64.c
            lib/kernel/arch/k1_arch_riscv32.c
            lib/kernel/arch/k1_arch_cortex_m4.c
        )
        target_include_directories(eshkol-kernel-k1 PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/inc")
        target_compile_features(eshkol-kernel-k1 PRIVATE c_std_11)
        if(CMAKE_C_COMPILER_ID MATCHES "Clang|GNU")
            target_compile_options(eshkol-kernel-k1 PRIVATE -ffreestanding -fno-builtin -fno-stack-protector -Wall -Wextra -Werror)
        endif()

        add_executable(kernel_k1_boot_traps_test tests/kernel/k1_boot_traps_test.cpp)
        target_compile_features(kernel_k1_boot_traps_test PRIVATE cxx_std_20)
        target_link_libraries(kernel_k1_boot_traps_test PRIVATE eshkol-kernel-k1)
        add_test(
            NAME kernel_k1_boot_traps_test
            COMMAND kernel_k1_boot_traps_test
        )
    endif()

    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/lib/kernel/k2_mmu_frames.c" AND
       EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/kernel/k2_mmu_frames_test.cpp")
        add_library(eshkol-kernel-k2 STATIC
            lib/kernel/k2_mmu_frames.c
        )
        target_include_directories(eshkol-kernel-k2 PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/inc")
        target_compile_features(eshkol-kernel-k2 PRIVATE c_std_11)
        if(CMAKE_C_COMPILER_ID MATCHES "Clang|GNU")
            target_compile_options(eshkol-kernel-k2 PRIVATE -ffreestanding -fno-builtin -fno-stack-protector -fno-asynchronous-unwind-tables -Wall -Wextra -Werror)
        endif()

        add_executable(kernel_k2_mmu_frames_test tests/kernel/k2_mmu_frames_test.cpp)
        target_compile_features(kernel_k2_mmu_frames_test PRIVATE cxx_std_20)
        target_link_libraries(kernel_k2_mmu_frames_test PRIVATE eshkol-kernel-k2)
        add_test(
            NAME kernel_k2_mmu_frames_test
            COMMAND kernel_k2_mmu_frames_test
        )
    endif()

    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/lib/kernel/k3_smp_cap_ipc.c" AND
       EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/kernel/k3_smp_cap_ipc_test.cpp")
        add_library(eshkol-kernel-k3 STATIC
            lib/kernel/k3_smp_cap_ipc.c
        )
        target_include_directories(eshkol-kernel-k3 PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/inc")
        target_compile_features(eshkol-kernel-k3 PRIVATE c_std_11)
        if(CMAKE_C_COMPILER_ID MATCHES "Clang|GNU")
            target_compile_options(eshkol-kernel-k3 PRIVATE -ffreestanding -fno-builtin -fno-stack-protector -fno-asynchronous-unwind-tables -Wall -Wextra -Werror)
        endif()

        add_executable(kernel_k3_smp_cap_ipc_test tests/kernel/k3_smp_cap_ipc_test.cpp)
        target_compile_features(kernel_k3_smp_cap_ipc_test PRIVATE cxx_std_20)
        target_link_libraries(kernel_k3_smp_cap_ipc_test PRIVATE eshkol-kernel-k3)
        add_test(
            NAME kernel_k3_smp_cap_ipc_test
            COMMAND kernel_k3_smp_cap_ipc_test
        )
    endif()

    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/lib/kernel/k_kernel_policy.c" AND
       EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/kernel/k_convergence_policy_test.cpp")
        add_library(eshkol-kernel-policy STATIC
            lib/kernel/k_kernel_policy.c
        )
        target_include_directories(eshkol-kernel-policy PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/inc")
        target_compile_features(eshkol-kernel-policy PRIVATE c_std_11)
        if(CMAKE_C_COMPILER_ID MATCHES "Clang|GNU")
            target_compile_options(eshkol-kernel-policy PRIVATE -ffreestanding -fno-builtin -fno-stack-protector -fno-asynchronous-unwind-tables -Wall -Wextra -Werror)
        endif()

        add_executable(kernel_k_convergence_policy_test tests/kernel/k_convergence_policy_test.cpp)
        target_compile_features(kernel_k_convergence_policy_test PRIVATE cxx_std_20)
        target_link_libraries(kernel_k_convergence_policy_test PRIVATE
            eshkol-kernel-policy
            eshkol-kernel-k3
            eshkol-kernel-k2
            eshkol-kernel-k1
        )
        add_test(
            NAME kernel_k_convergence_policy_test
            COMMAND kernel_k_convergence_policy_test
        )
    endif()

    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/freestanding_elf_link_smoke_test.cpp")
        add_executable(freestanding_elf_link_smoke_test tests/toolchain/freestanding_elf_link_smoke_test.cpp)
        target_compile_features(freestanding_elf_link_smoke_test PRIVATE cxx_std_17)
        add_dependencies(freestanding_elf_link_smoke_test eshkol-run)
        add_test(
            NAME freestanding_elf_link_smoke_test
            COMMAND freestanding_elf_link_smoke_test $<TARGET_FILE:eshkol-run>
        )
    endif()

    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/freestanding_reject_hosted_builtin_test.cpp")
        add_executable(freestanding_reject_hosted_builtin_test tests/toolchain/freestanding_reject_hosted_builtin_test.cpp)
        target_compile_features(freestanding_reject_hosted_builtin_test PRIVATE cxx_std_17)
        add_dependencies(freestanding_reject_hosted_builtin_test eshkol-run)
        add_test(
            NAME freestanding_reject_hosted_builtin_test
            COMMAND freestanding_reject_hosted_builtin_test $<TARGET_FILE:eshkol-run>
        )
    endif()
endif()

