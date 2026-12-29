# ─────────────────────────────────────────────────────────────────────
# Embedded (bare-metal) targets: freestanding runtime subset + target matrix.
#
# lib/platform/embedded holds the freestanding runtime subset (memory
# primitives, C startup) and one board-support directory per reference
# board.  It is cross-compiled with the LLVM toolchain's clang for every
# reference target by tests/embedded/embedded_targets.sh: the
# `eshkol-embedded-runtime` target writes
# build/embedded/<target>/libeshkol_embedded.a plus the board link script.
# The CTests compile tests/embedded/fib_checksum.esk for thumbv7em (soft and
# hard float), aarch64, rv32imac and rv64gc, link and inspect each image
# (embedded_targets_objects), and boot each image under QEMU where a
# qemu-system-* emulator is installed (embedded_targets_qemu).  Both exit 77
# (skip) when the cross tools are absent.  See docs/platform/EMBEDDED_TARGETS.md.
# ─────────────────────────────────────────────────────────────────────
option(ESHKOL_BUILD_EMBEDDED_RUNTIME
    "Cross-compile the freestanding runtime subset for the reference bare-metal targets" ON)
if(NOT WIN32 AND ESHKOL_BUILD_EMBEDDED_RUNTIME)
    find_program(ESHKOL_EMBEDDED_CLANG NAMES clang
        HINTS "${ESHKOL_LLVM_ROOT}/bin" "${LLVM_TOOLS_BINARY_DIR}" NO_DEFAULT_PATH)
    find_program(ESHKOL_EMBEDDED_LLVM_AR NAMES llvm-ar
        HINTS "${ESHKOL_LLVM_ROOT}/bin" "${LLVM_TOOLS_BINARY_DIR}" NO_DEFAULT_PATH)
    find_program(ESHKOL_EMBEDDED_LLD NAMES ld.lld
        HINTS "${ESHKOL_LLVM_ROOT}/bin" "${LLVM_TOOLS_BINARY_DIR}" NO_DEFAULT_PATH)
    find_program(ESHKOL_EMBEDDED_BASH NAMES bash)
    if(ESHKOL_EMBEDDED_CLANG AND ESHKOL_EMBEDDED_LLVM_AR AND ESHKOL_EMBEDDED_LLD AND ESHKOL_EMBEDDED_BASH)
        get_filename_component(ESHKOL_EMBEDDED_LLVM_BIN "${ESHKOL_EMBEDDED_CLANG}" DIRECTORY)
        add_custom_target(eshkol-embedded-runtime
            COMMAND ${CMAKE_COMMAND} -E env "ESHKOL_EMBEDDED_LLVM_BIN=${ESHKOL_EMBEDDED_LLVM_BIN}"
                "${ESHKOL_EMBEDDED_BASH}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/embedded/embedded_targets.sh"
                runtime "${CMAKE_CURRENT_SOURCE_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/embedded"
            COMMENT "Cross-compiling the freestanding runtime subset for the reference bare-metal targets"
            VERBATIM)
        if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run)
            add_test(NAME embedded_targets_objects
                COMMAND ${CMAKE_COMMAND} -E env "ESHKOL_EMBEDDED_LLVM_BIN=${ESHKOL_EMBEDDED_LLVM_BIN}"
                    "${ESHKOL_EMBEDDED_BASH}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/embedded/embedded_targets.sh"
                    check $<TARGET_FILE:eshkol-run> "${CMAKE_CURRENT_SOURCE_DIR}"
                    "${CMAKE_CURRENT_BINARY_DIR}/embedded-check")
            set_tests_properties(embedded_targets_objects PROPERTIES
                LABELS "toolchain;embedded"
                SKIP_RETURN_CODE 77
                TIMEOUT 600)
            find_program(ESHKOL_EMBEDDED_QEMU NAMES qemu-system-arm qemu-system-aarch64 qemu-system-riscv64)
            if(ESHKOL_EMBEDDED_QEMU)
                add_test(NAME embedded_targets_qemu
                    COMMAND ${CMAKE_COMMAND} -E env "ESHKOL_EMBEDDED_LLVM_BIN=${ESHKOL_EMBEDDED_LLVM_BIN}"
                        "${ESHKOL_EMBEDDED_BASH}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/embedded/embedded_targets.sh"
                        check $<TARGET_FILE:eshkol-run> "${CMAKE_CURRENT_SOURCE_DIR}"
                        "${CMAKE_CURRENT_BINARY_DIR}/embedded-qemu" qemu)
                set_tests_properties(embedded_targets_qemu PROPERTIES
                    LABELS "toolchain;embedded"
                    SKIP_RETURN_CODE 77
                    TIMEOUT 600)
            endif()
        endif()
    else()
        message(STATUS "Embedded runtime: clang from the LLVM toolchain not found; bare-metal target tests skipped")
    endif()
endif()

if(NOT WIN32 AND ESHKOL_BUILD_TESTS AND TARGET eshkol-run AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_stack_overflow_diagnostic.sh")
    find_program(ESHKOL_BASH_EXECUTABLE NAMES bash)
    if(ESHKOL_BASH_EXECUTABLE)
        add_test(
            NAME stack_overflow_diagnostic_gate
            COMMAND "${ESHKOL_BASH_EXECUTABLE}"
                    "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_stack_overflow_diagnostic.sh"
        )
        # The harness resolves the compiler and VM under BUILD_DIR; name this
        # build tree so the gate runs from whatever directory CMake configured.
        set_tests_properties(stack_overflow_diagnostic_gate PROPERTIES
            TIMEOUT 900
            ENVIRONMENT "BUILD_DIR=${CMAKE_CURRENT_BINARY_DIR}")
    endif()
endif()

if(ESHKOL_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/machine_integer_types_test.cpp")
    add_executable(machine_integer_types_test tests/toolchain/machine_integer_types_test.cpp)
    target_compile_features(machine_integer_types_test PRIVATE cxx_std_17)
    target_include_directories(machine_integer_types_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    eshkol_target_llvm_includes(machine_integer_types_test)
    if(LLVM_LIBRARY_DIRS)
        target_link_directories(machine_integer_types_test PRIVATE ${LLVM_LIBRARY_DIRS})
    endif()
    target_link_libraries(machine_integer_types_test PRIVATE
        eshkol-static
        ${ESHKOL_EXTRA_LINK_LIBS}
        ${LLVM_LIBS_LIST}
        ${LLVM_SYSTEM_LIBS_LIST}
    )
    add_test(NAME machine_integer_types_test COMMAND machine_integer_types_test)
endif()

if(ESHKOL_BUILD_TESTS)
    find_program(ESHKOL_PYTHON3_EXECUTABLE NAMES python3 python)
    if(ESHKOL_PYTHON3_EXECUTABLE AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_generated_artifact_validator.py")
        add_test(
            NAME generated_artifact_validator_test
            COMMAND "${ESHKOL_PYTHON3_EXECUTABLE}"
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_generated_artifact_validator.py"
        )
        set_tests_properties(generated_artifact_validator_test PROPERTIES TIMEOUT 120)
    endif()
    foreach(_license_staging_test IN ITEMS
            stage_macos_openssl_runtime_test
            stage_third_party_licenses_test)
        set(_license_staging_test_path
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/${_license_staging_test}.py")
        if(ESHKOL_PYTHON3_EXECUTABLE AND EXISTS "${_license_staging_test_path}")
            add_test(
                NAME "${_license_staging_test}"
                COMMAND "${ESHKOL_PYTHON3_EXECUTABLE}"
                        "${_license_staging_test_path}"
            )
            set_tests_properties("${_license_staging_test}" PROPERTIES TIMEOUT 120)
        endif()
    endforeach()
    if(ESHKOL_PYTHON3_EXECUTABLE AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_windows_runtime_exports_validator.py")
        add_test(
            NAME windows_runtime_exports_validator_test
            COMMAND "${ESHKOL_PYTHON3_EXECUTABLE}"
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_windows_runtime_exports_validator.py"
        )
        set_tests_properties(windows_runtime_exports_validator_test PROPERTIES TIMEOUT 120)
    endif()
    # #606: the CUDA architecture policy, against mocked nvcc executables, so
    # it is verified on hosts without a CUDA toolkit.
    if(NOT WIN32)
        add_test(
            NAME cuda_architecture_policy_test
            COMMAND ${CMAKE_COMMAND}
                -DSOURCE_DIR=${CMAKE_CURRENT_SOURCE_DIR}
                -DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/cuda_architecture_policy_test
                -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/cmake/cuda_architectures_test.cmake)
        set_tests_properties(cuda_architecture_policy_test PROPERTIES
            PASS_REGULAR_EXPRESSION "PASS: CUDA architecture policy")
    endif()
    if(ESHKOL_PYTHON3_EXECUTABLE AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_verify_gpu_backend.py")
        add_test(
            NAME verify_gpu_backend_test
            COMMAND "${ESHKOL_PYTHON3_EXECUTABLE}"
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_verify_gpu_backend.py"
        )
        set_tests_properties(verify_gpu_backend_test PROPERTIES TIMEOUT 120)
    endif()
    # Native Windows builds intentionally omit the bytecode VM.  Do not
    # register a test whose generator expression names that absent target;
    # CMake evaluates TARGET_FILE expressions during generation and would
    # otherwise reject the entire Windows build before any test can run.
    # The VM target is declared later in this file, so TARGET cannot be used
    # as the configure-time guard here.
    if(ESHKOL_PYTHON3_EXECUTABLE AND NOT WIN32 AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/scripts/test_runtime_language_coverage.py")
        add_test(
            NAME runtime_language_coverage_test
            COMMAND "${ESHKOL_PYTHON3_EXECUTABLE}"
                    "${CMAKE_CURRENT_SOURCE_DIR}/scripts/test_runtime_language_coverage.py"
                    --eshkol-run $<TARGET_FILE:eshkol-run>
                    --eshkol-vm $<TARGET_FILE:eshkol-vm-standalone-test>
        )
    endif()
    # A coverage-instrumented site inside a loop must reach the runtime hook
    # once, not once per iteration (JIT, AOT and VM, plus an IR structure
    # check). Deterministic: compares hook-entry counts, never wall time.
    if(ESHKOL_PYTHON3_EXECUTABLE AND NOT WIN32 AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/scripts/test_language_coverage_hook_guard.py")
        add_test(
            NAME language_coverage_hook_guard_test
            COMMAND "${ESHKOL_PYTHON3_EXECUTABLE}"
                    "${CMAKE_CURRENT_SOURCE_DIR}/scripts/test_language_coverage_hook_guard.py"
                    --eshkol-run $<TARGET_FILE:eshkol-run>
                    --eshkol-vm $<TARGET_FILE:eshkol-vm-standalone-test>
                    --lib-dir "${CMAKE_BINARY_DIR}"
                    --work-dir "${CMAKE_BINARY_DIR}/test-work/language-coverage-hook-guard"
        )
        set_tests_properties(language_coverage_hook_guard_test PROPERTIES
            ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib"
            TIMEOUT 900)
    endif()
    # Coverage evidence must be reproducible: an instrumented desugaring corpus
    # compiled and run twice (JIT and AOT) must write identical record sets,
    # and every record must name a line and column inside its source file.
    if(ESHKOL_PYTHON3_EXECUTABLE AND NOT WIN32 AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/scripts/test_language_coverage_determinism.py")
        add_test(
            NAME language_coverage_determinism_test
            COMMAND "${ESHKOL_PYTHON3_EXECUTABLE}"
                    "${CMAKE_CURRENT_SOURCE_DIR}/scripts/test_language_coverage_determinism.py"
                    --eshkol-run $<TARGET_FILE:eshkol-run>
                    --lib-dir "${CMAKE_BINARY_DIR}"
                    --work-dir "${CMAKE_CURRENT_SOURCE_DIR}/.scratch/language-coverage-determinism"
        )
        set_tests_properties(language_coverage_determinism_test PROPERTIES
            ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib"
            TIMEOUT 900)
    endif()
    if(ESHKOL_PYTHON3_EXECUTABLE AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/escape_matrix/test_parity_backlog.py")
        add_test(
            NAME parity_backlog_build_free_test
            COMMAND "${ESHKOL_PYTHON3_EXECUTABLE}"
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/escape_matrix/test_parity_backlog.py"
        )
        set_tests_properties(parity_backlog_build_free_test PROPERTIES
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
            TIMEOUT 60)
    endif()

    # Assurance-wave-1 gates (v1.3.5): three ledger/oracle release gates that
    # used to live only as prose in a memory file or as a script nobody ran in
    # CI. Each gets two ctest entries: the gate run against the REAL committed
    # ledger/oracle file (must PASS today, and regress loudly the day either
    # file breaks), and its --self-test mode (must demonstrate the gate can
    # actually go red on deliberately-broken input — "a gate that cannot fail
    # is not a gate"). All three are pure Python over checked-out files; none
    # needs a compiled artifact, so they are guarded on ESHKOL_PYTHON3_EXECUTABLE
    # alone, same as the validators above.
    if(ESHKOL_PYTHON3_EXECUTABLE AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/scripts/gate_no_silent_wrong.py")
        add_test(
            NAME no_silent_wrong_gate
            COMMAND "${ESHKOL_PYTHON3_EXECUTABLE}"
                    "${CMAKE_CURRENT_SOURCE_DIR}/scripts/gate_no_silent_wrong.py"
                    --no-trace
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        )
        add_test(
            NAME no_silent_wrong_gate_selftest
            COMMAND "${ESHKOL_PYTHON3_EXECUTABLE}"
                    "${CMAKE_CURRENT_SOURCE_DIR}/scripts/gate_no_silent_wrong.py"
                    --self-test
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        )
        set_tests_properties(no_silent_wrong_gate no_silent_wrong_gate_selftest PROPERTIES TIMEOUT 60)
    endif()
    if(ESHKOL_PYTHON3_EXECUTABLE AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_ledger_integrity.py")
        add_test(
            NAME ledger_integrity_gate
            COMMAND "${ESHKOL_PYTHON3_EXECUTABLE}"
                    "${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_ledger_integrity.py"
                    --no-trace
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        )
        add_test(
            NAME ledger_integrity_gate_selftest
            COMMAND "${ESHKOL_PYTHON3_EXECUTABLE}"
                    "${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_ledger_integrity.py"
                    --self-test
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        )
        set_tests_properties(ledger_integrity_gate ledger_integrity_gate_selftest PROPERTIES TIMEOUT 60)
    endif()
    if(ESHKOL_PYTHON3_EXECUTABLE AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_oracle_schema.py")
        add_test(
            NAME oracle_schema_gate
            COMMAND "${ESHKOL_PYTHON3_EXECUTABLE}"
                    "${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_oracle_schema.py"
                    --no-trace
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        )
        add_test(
            NAME oracle_schema_gate_selftest
            COMMAND "${ESHKOL_PYTHON3_EXECUTABLE}"
                    "${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_oracle_schema.py"
                    --self-test
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        )
        set_tests_properties(oracle_schema_gate oracle_schema_gate_selftest PROPERTIES TIMEOUT 60)
    endif()
    # ADR-0021: AST string payloads have one owner. Fails on a raw
    # new char[] / strdup in an AST producer, or a consumer freeing one.
    if(ESHKOL_PYTHON3_EXECUTABLE AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_ast_string_owner.py")
        add_test(
            NAME ast_string_owner_gate
            COMMAND "${ESHKOL_PYTHON3_EXECUTABLE}"
                    "${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_ast_string_owner.py"
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        )
        add_test(
            NAME ast_string_owner_gate_selftest
            COMMAND "${ESHKOL_PYTHON3_EXECUTABLE}"
                    "${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_ast_string_owner.py"
                    --self-test
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        )
        set_tests_properties(ast_string_owner_gate ast_string_owner_gate_selftest PROPERTIES TIMEOUT 60)
    endif()
    # ADR-0021: no shipped artifact carries a build-host path.
    if(ESHKOL_PYTHON3_EXECUTABLE AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_artifact_paths.py")
        add_test(
            NAME artifact_host_path_gate
            COMMAND "${ESHKOL_PYTHON3_EXECUTABLE}"
                    "${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_artifact_paths.py"
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        )
        add_test(
            NAME artifact_host_path_gate_selftest
            COMMAND "${ESHKOL_PYTHON3_EXECUTABLE}"
                    "${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_artifact_paths.py"
                    --self-test
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        )
        set_tests_properties(artifact_host_path_gate artifact_host_path_gate_selftest PROPERTIES TIMEOUT 60)
    endif()
    # Every branch-protection required status context must be reportable on
    # every PR shape (docs-only included) — see the module docstring for the
    # PR #455 stub-drift incident this closes. --offline (no network/gh) so
    # the ctest lane never depends on GitHub reachability or credentials;
    # it grades the committed .icc/required-status-contexts.json snapshot,
    # same as any contributor without a token would get.
    if(ESHKOL_PYTHON3_EXECUTABLE AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_required_context_consistency.py")
        add_test(
            NAME required_context_consistency_gate
            COMMAND "${ESHKOL_PYTHON3_EXECUTABLE}"
                    "${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_required_context_consistency.py"
                    --offline --no-trace
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        )
        add_test(
            NAME required_context_consistency_gate_selftest
            COMMAND "${ESHKOL_PYTHON3_EXECUTABLE}"
                    "${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_required_context_consistency.py"
                    --self-test
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        )
        set_tests_properties(required_context_consistency_gate required_context_consistency_gate_selftest PROPERTIES TIMEOUT 60)
    endif()
    # The two halves of ci.yml's cost gating: which lanes a change actually
    # needs (derived from ci.yml's own matrix definitions), and whether a
    # head is content-identical to an already-verified commit. Both are
    # decisions that skip verification, so both must be able to fail —
    # ci_lane_plan's self-test asserts the required contexts stay reportable
    # on every impact class, and ci_equivalent_head's proves tree identity,
    # patch identity and a negative case against throwaway repositories.
    if(ESHKOL_PYTHON3_EXECUTABLE AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/scripts/ci_lane_plan.py")
        add_test(
            NAME ci_lane_plan_selftest
            COMMAND "${ESHKOL_PYTHON3_EXECUTABLE}"
                    "${CMAKE_CURRENT_SOURCE_DIR}/scripts/ci_lane_plan.py"
                    --self-test
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        )
        set_tests_properties(ci_lane_plan_selftest PROPERTIES TIMEOUT 60)
    endif()
    if(ESHKOL_PYTHON3_EXECUTABLE AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/scripts/ci_equivalent_head.py")
        add_test(
            NAME ci_equivalent_head_selftest
            COMMAND "${ESHKOL_PYTHON3_EXECUTABLE}"
                    "${CMAKE_CURRENT_SOURCE_DIR}/scripts/ci_equivalent_head.py"
                    --self-test
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        )
        set_tests_properties(ci_equivalent_head_selftest PROPERTIES TIMEOUT 120)
    endif()
    # scripts/ci_retry.sh is the single reusable definition of ci.yml's
    # network-retry policy (apt-get/wget in the Linux/CUDA setup steps).
    # Self-test proves it both retries a flaky command to success and gives
    # up with the wrapped command's own exit status after exactly N tries —
    # not a Windows shell script, so guarded the same way the other
    # bash-script ctest entries in this file are.
    if(NOT WIN32 AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/scripts/ci_retry.sh")
        add_test(
            NAME ci_retry_selftest
            COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/scripts/ci_retry.sh" --self-test
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        )
        set_tests_properties(ci_retry_selftest PROPERTIES TIMEOUT 60)
    endif()

    # Assurance-wave-2 gates (v1.3.5): a self-verdict scanner (a suite
    # printing its own FAIL line must not be gradeable PASS by any harness,
    # ctest included) and a build-fingerprint gate (a harness's recorded
    # evidence must still describe the binary now on disk, and that binary
    # must not predate the source tree it was built from). Same contract as
    # the wave-1 gates above: run against real state (must PASS today) plus
    # --self-test (must be able to go RED on deliberately-broken fixtures).
    #
    # check_self_verdicts_gate runs with no --junit/--manifest/--pair here —
    # ctest has not produced a JUnit file about itself yet at this point in
    # its own run, so there is nothing to scan and the gate PASSes on "no
    # input, nothing to contradict" (see its own module docstring). The real
    # check against THIS suite's own JUnit output lives in
    # scripts/run_ctest_gate.sh, which re-runs ctest with --output-junit and
    # feeds the result to this same script.
    if(ESHKOL_PYTHON3_EXECUTABLE AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_self_verdicts.py")
        add_test(NAME event_loop_receipt_contract
            COMMAND "${ESHKOL_PYTHON3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/scripts/test_event_loop_gate.py")
        add_test(NAME documentation_front_matter_controls
            COMMAND "${ESHKOL_PYTHON3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_doc_front_matter.py" --self-test)
        add_test(NAME nonlinear_observability_certificate_corpus
            COMMAND "${ESHKOL_PYTHON3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/repro/nonlinear-observability/self_test.py" --certificates)
        add_test(
            NAME self_verdict_gate
            COMMAND "${ESHKOL_PYTHON3_EXECUTABLE}"
                    "${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_self_verdicts.py"
                    --no-trace
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        )
        add_test(
            NAME self_verdict_gate_selftest
            COMMAND "${ESHKOL_PYTHON3_EXECUTABLE}"
                    "${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_self_verdicts.py"
                    --self-test
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        )
        add_test(
            NAME self_verdict_ctest_inventory
            COMMAND "${ESHKOL_PYTHON3_EXECUTABLE}"
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/test_self_verdict_ctest_inventory.py"
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        )
        set_tests_properties(self_verdict_gate self_verdict_gate_selftest
                            self_verdict_ctest_inventory PROPERTIES TIMEOUT 60)
    endif()
    if(ESHKOL_PYTHON3_EXECUTABLE AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_build_fingerprint.py")
        add_test(
            NAME build_fingerprint_gate
            COMMAND "${ESHKOL_PYTHON3_EXECUTABLE}"
                    "${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_build_fingerprint.py"
                    --no-trace
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        )
        add_test(
            NAME build_fingerprint_gate_selftest
            COMMAND "${ESHKOL_PYTHON3_EXECUTABLE}"
                    "${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_build_fingerprint.py"
                    --self-test
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        )
        set_tests_properties(build_fingerprint_gate build_fingerprint_gate_selftest PROPERTIES TIMEOUT 60)
    endif()

    # The VM builtin table's minimum argument count must agree with the
    # documented arity in tests/coverage/language_surface.json. The compiler
    # refuses an under-arity call to a raw builtin op, and it reads that
    # minimum from BUILTINS[]; a table entry that over-states its minimum
    # therefore rejects a documented-legal call at compile time (which is
    # exactly what a two-argument `hash-ref` hit before min_arity existed).
    if(ESHKOL_PYTHON3_EXECUTABLE AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_builtin_min_arity.py")
        add_test(
            NAME builtin_min_arity_surface_agreement
            COMMAND "${ESHKOL_PYTHON3_EXECUTABLE}"
                    "${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_builtin_min_arity.py"
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        )
        set_tests_properties(builtin_min_arity_surface_agreement PROPERTIES TIMEOUT 60)
    endif()

    # Readiness artifact probe (v1.3.5 assurance wave 2, closing the last
    # open v1.3.4 readiness gap): scripts/doc_audit/run_examples.py writes
    # results-<mode>.json with nothing validating it. This is that validator,
    # self-tested the same way as every other gate above. It takes no
    # positional path here — --self-test is all ctest can run without a
    # results file having been produced by an actual doc-example run first.
    if(ESHKOL_PYTHON3_EXECUTABLE AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/scripts/doc_audit/check_results_schema.py")
        add_test(
            NAME doc_examples_results_schema_gate_selftest
            COMMAND "${ESHKOL_PYTHON3_EXECUTABLE}"
                    "${CMAKE_CURRENT_SOURCE_DIR}/scripts/doc_audit/check_results_schema.py"
                    --self-test
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        )
        set_tests_properties(doc_examples_results_schema_gate_selftest PROPERTIES TIMEOUT 60)
    endif()

    # Documentation example gate. The self-test needs no build: it drives the
    # real extraction, instrumentation, execution and grading code against a
    # stand-in compiler and requires each planted fault (a raising example, a
    # wrong value, a hang, a malformed or stale marker, a skip above the
    # baseline) to fail. The gate itself runs every fenced example under
    # scripts/doc_audit/extract_examples.py's GATED_SCOPES on the JIT and as
    # an AOT binary, with a per-example time limit, and compares each `;; =>`
    # annotation and pasted output block with what the build printed.
    if(ESHKOL_PYTHON3_EXECUTABLE AND NOT WIN32 AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/scripts/doc_audit/check_doc_examples.py")
        add_test(
            NAME doc_example_gate_selftest
            COMMAND "${ESHKOL_PYTHON3_EXECUTABLE}"
                    "${CMAKE_CURRENT_SOURCE_DIR}/scripts/doc_audit/check_doc_examples.py"
                    --self-test
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        )
        set_tests_properties(doc_example_gate_selftest PROPERTIES TIMEOUT 300)
        add_test(
            NAME doc_example_gate_tutorials
            COMMAND "${ESHKOL_PYTHON3_EXECUTABLE}"
                    "${CMAKE_CURRENT_SOURCE_DIR}/scripts/doc_audit/check_doc_examples.py"
                    --scope tutorials
                    --eshkol-run $<TARGET_FILE:eshkol-run>
                    --work-dir "${CMAKE_BINARY_DIR}/test-work/doc-example-gate"
                    --no-trace
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        )
        set_tests_properties(doc_example_gate_tutorials PROPERTIES
            ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib"
            TIMEOUT 3600)
    endif()
endif()

if(ESHKOL_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/pointer_type_surface_test.cpp")
    add_executable(pointer_type_surface_test tests/toolchain/pointer_type_surface_test.cpp)
    target_compile_features(pointer_type_surface_test PRIVATE cxx_std_17)
    target_compile_definitions(pointer_type_surface_test PRIVATE ESHKOL_LLVM_BACKEND_ENABLED)
    target_include_directories(pointer_type_surface_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    eshkol_target_llvm_includes(pointer_type_surface_test)
    if(LLVM_LIBRARY_DIRS)
        target_link_directories(pointer_type_surface_test PRIVATE ${LLVM_LIBRARY_DIRS})
    endif()
    target_link_libraries(pointer_type_surface_test PRIVATE
        eshkol-static
        ${ESHKOL_EXTRA_LINK_LIBS}
        ${LLVM_LIBS_LIST}
        ${LLVM_SYSTEM_LIBS_LIST}
    )
    add_test(NAME pointer_type_surface_test COMMAND pointer_type_surface_test)
    if(TARGET eshkol-run)
        add_test(
            NAME pointer_conversion_direct_runtime_smoke
            COMMAND $<TARGET_FILE:eshkol-run> -e "(display (ptr->usize (usize->ptr 4096)))"
        )
        set_tests_properties(pointer_conversion_direct_runtime_smoke
            PROPERTIES PASS_REGULAR_EXPRESSION "4096")
        add_test(
            NAME pointer_conversion_define_runtime_smoke
            COMMAND $<TARGET_FILE:eshkol-run> -e "(begin (define p (usize->ptr 4096)) (display (ptr->usize p)))"
        )
        set_tests_properties(pointer_conversion_define_runtime_smoke
            PROPERTIES PASS_REGULAR_EXPRESSION "4096")
        add_test(
            NAME pointer_conversion_capture_runtime_smoke
            COMMAND $<TARGET_FILE:eshkol-run> -e "(display ((lambda (base) (let ((reader (lambda () (ptr->usize base)))) (reader))) (usize->ptr 4096)))"
        )
        set_tests_properties(pointer_conversion_capture_runtime_smoke
            PROPERTIES PASS_REGULAR_EXPRESSION "4096")
    endif()
endif()

if(ESHKOL_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/fence_ops_test.cpp")
    add_executable(fence_ops_test tests/toolchain/fence_ops_test.cpp)
    target_compile_features(fence_ops_test PRIVATE cxx_std_17)
    target_compile_definitions(fence_ops_test PRIVATE ESHKOL_LLVM_BACKEND_ENABLED)
    target_include_directories(fence_ops_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    eshkol_target_llvm_includes(fence_ops_test)
    if(LLVM_LIBRARY_DIRS)
        target_link_directories(fence_ops_test PRIVATE ${LLVM_LIBRARY_DIRS})
    endif()
    target_link_libraries(fence_ops_test PRIVATE
        eshkol-static
        ${ESHKOL_EXTRA_LINK_LIBS}
        ${LLVM_LIBS_LIST}
        ${LLVM_SYSTEM_LIBS_LIST}
    )
    add_test(NAME fence_ops_test COMMAND fence_ops_test)
endif()

if(ESHKOL_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/volatile_ops_test.cpp")
    add_executable(volatile_ops_test tests/toolchain/volatile_ops_test.cpp)
    target_compile_features(volatile_ops_test PRIVATE cxx_std_17)
    target_compile_definitions(volatile_ops_test PRIVATE ESHKOL_LLVM_BACKEND_ENABLED)
    target_include_directories(volatile_ops_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    eshkol_target_llvm_includes(volatile_ops_test)
    if(LLVM_LIBRARY_DIRS)
        target_link_directories(volatile_ops_test PRIVATE ${LLVM_LIBRARY_DIRS})
    endif()
    target_link_libraries(volatile_ops_test PRIVATE
        eshkol-static
        ${ESHKOL_EXTRA_LINK_LIBS}
        ${LLVM_LIBS_LIST}
        ${LLVM_SYSTEM_LIBS_LIST}
    )
    add_test(NAME volatile_ops_test COMMAND volatile_ops_test)
endif()

if(ESHKOL_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/atomic_ops_test.cpp")
    add_executable(atomic_ops_test tests/toolchain/atomic_ops_test.cpp)
    target_compile_features(atomic_ops_test PRIVATE cxx_std_17)
    target_compile_definitions(atomic_ops_test PRIVATE ESHKOL_LLVM_BACKEND_ENABLED)
    target_include_directories(atomic_ops_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    eshkol_target_llvm_includes(atomic_ops_test)
    if(LLVM_LIBRARY_DIRS)
        target_link_directories(atomic_ops_test PRIVATE ${LLVM_LIBRARY_DIRS})
    endif()
    target_link_libraries(atomic_ops_test PRIVATE
        eshkol-static
        ${ESHKOL_EXTRA_LINK_LIBS}
        ${LLVM_LIBS_LIST}
        ${LLVM_SYSTEM_LIBS_LIST}
    )
    add_test(NAME atomic_ops_test COMMAND atomic_ops_test)
endif()

if(ESHKOL_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/target_intrinsic_test.cpp")
    add_executable(target_intrinsic_test tests/toolchain/target_intrinsic_test.cpp)
    target_compile_features(target_intrinsic_test PRIVATE cxx_std_17)
    target_compile_definitions(target_intrinsic_test PRIVATE ESHKOL_LLVM_BACKEND_ENABLED)
    target_include_directories(target_intrinsic_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    eshkol_target_llvm_includes(target_intrinsic_test)
    if(LLVM_LIBRARY_DIRS)
        target_link_directories(target_intrinsic_test PRIVATE ${LLVM_LIBRARY_DIRS})
    endif()
    target_link_libraries(target_intrinsic_test PRIVATE
        eshkol-static
        ${ESHKOL_EXTRA_LINK_LIBS}
        ${LLVM_LIBS_LIST}
        ${LLVM_SYSTEM_LIBS_LIST}
    )
    add_test(NAME target_intrinsic_test COMMAND target_intrinsic_test)
endif()

if(ESHKOL_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/jit_aarch64_coff_target_config_test.cpp")
    add_executable(jit_aarch64_coff_target_config_test
        tests/toolchain/jit_aarch64_coff_target_config_test.cpp
        lib/repl/jit_coff_memory_manager.cpp)
    target_compile_features(jit_aarch64_coff_target_config_test PRIVATE cxx_std_17)
    if(LLVM_CXXFLAGS_LIST)
        target_compile_options(jit_aarch64_coff_target_config_test PRIVATE ${LLVM_CXXFLAGS_LIST})
    endif()
    target_include_directories(jit_aarch64_coff_target_config_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/lib/repl)
    eshkol_target_llvm_includes(jit_aarch64_coff_target_config_test)
    if(LLVM_LIBRARY_DIRS)
        target_link_directories(jit_aarch64_coff_target_config_test PRIVATE
            ${LLVM_LIBRARY_DIRS})
    endif()
    target_link_libraries(jit_aarch64_coff_target_config_test PRIVATE
        ${LLVM_LIBS_LIST}
        ${LLVM_SYSTEM_LIBS_LIST}
    )
    add_test(NAME jit_aarch64_coff_target_config_test
        COMMAND jit_aarch64_coff_target_config_test)
endif()

# ── Vulkan compute backend tests (ADR-0053) ─────────────────────────────
# gpu_vulkan_compute_crosscheck: every kernel on every reachable Vulkan f64
#   device against the CPU reference (bitwise), straight through gpu_vulkan.c.
# gpu_vulkan_dispatch: the ordinary eshkol_gpu_* API with
#   ESHKOL_GPU_BACKEND=vulkan, through the production backend objects.
# gpu_vulkan_abi_layout / gpu_vulkan_spirv_current: the self-declared Vulkan
#   ABI against the Khronos headers, and the embedded SPIR-V against the GLSL
#   sources; each needs a tool that is optional on build hosts.
# All four exit 77 (skipped) where the device or tool is absent.
if(ESHKOL_BUILD_TESTS AND ESHKOL_VULKAN_COMPUTE_ENABLED)
    find_package(Threads REQUIRED)
    add_executable(vulkan_compute_test
        tests/gpu/vulkan_compute_test.c
        lib/backend/gpu/gpu_vulkan.c
        # The loader consults the capability policy before it opens a library.
        lib/core/capability_policy.cpp)
    target_include_directories(vulkan_compute_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/inc
        ${CMAKE_CURRENT_SOURCE_DIR}/lib/backend/gpu)
    if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(vulkan_compute_test PRIVATE -ffp-contract=off)
    endif()
    target_link_libraries(vulkan_compute_test PRIVATE ${CMAKE_DL_LIBS} Threads::Threads m)
    add_test(NAME gpu_vulkan_compute_crosscheck COMMAND vulkan_compute_test)
    set_tests_properties(gpu_vulkan_compute_crosscheck PROPERTIES
        SKIP_RETURN_CODE 77 TIMEOUT 600)

    add_executable(vulkan_dispatch_test tests/gpu/vulkan_dispatch_test.cpp)
    target_compile_features(vulkan_dispatch_test PRIVATE cxx_std_17)
    target_include_directories(vulkan_dispatch_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/inc
        ${CMAKE_CURRENT_SOURCE_DIR}/lib/backend/gpu)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(vulkan_dispatch_test PRIVATE -ffp-contract=off)
    endif()
    target_link_libraries(vulkan_dispatch_test PRIVATE
        eshkol-runtime ${ESHKOL_EXTRA_LINK_LIBS} Threads::Threads ${CMAKE_DL_LIBS})
    add_test(NAME gpu_vulkan_dispatch COMMAND vulkan_dispatch_test)
    set_tests_properties(gpu_vulkan_dispatch PROPERTIES
        ENVIRONMENT "ESHKOL_GPU_BACKEND=vulkan"
        SKIP_RETURN_CODE 77 TIMEOUT 300)

    find_path(ESHKOL_VULKAN_HEADER vulkan/vulkan.h)
    if(ESHKOL_VULKAN_HEADER)
        add_test(NAME gpu_vulkan_abi_layout
            COMMAND ${CMAKE_COMMAND} -E env
                "CC=${CMAKE_C_COMPILER}"
                "ESHKOL_VK_ABI_WORKDIR=${CMAKE_CURRENT_BINARY_DIR}/vulkan-abi-check"
                ${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_vulkan_abi.sh)
        set_tests_properties(gpu_vulkan_abi_layout PROPERTIES
            SKIP_RETURN_CODE 77 TIMEOUT 120)
    endif()
    find_program(ESHKOL_GLSLC NAMES glslc glslangValidator)
    if(ESHKOL_GLSLC)
        add_test(NAME gpu_vulkan_spirv_current
            COMMAND ${CMAKE_COMMAND} -E env
                "ESHKOL_VK_SPIRV_WORKDIR=${CMAKE_CURRENT_BINARY_DIR}/vulkan-spirv-check"
                ${CMAKE_CURRENT_SOURCE_DIR}/scripts/gen_vulkan_spirv.sh --check)
        set_tests_properties(gpu_vulkan_spirv_current PROPERTIES
            SKIP_RETURN_CODE 77 TIMEOUT 120)
    endif()
endif()

if(ESHKOL_BUILD_TESTS)
    add_executable(jit_parallel_init_test tests/toolchain/jit_parallel_init_test.cpp)
    target_compile_features(jit_parallel_init_test PRIVATE cxx_std_17)
    target_include_directories(jit_parallel_init_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/lib/repl)
    eshkol_target_llvm_includes(jit_parallel_init_test)
    if(LLVM_LIBRARY_DIRS)
        target_link_directories(jit_parallel_init_test PRIVATE ${LLVM_LIBRARY_DIRS})
    endif()
    target_link_libraries(jit_parallel_init_test PRIVATE
        ${LLVM_LIBS_LIST} ${LLVM_SYSTEM_LIBS_LIST})
    add_test(NAME jit_parallel_init_test COMMAND jit_parallel_init_test)
endif()

if(ESHKOL_BUILD_TESTS AND WIN32 AND
   (CMAKE_SYSTEM_PROCESSOR MATCHES "^(AMD64|amd64|x86_64|X86_64)$" OR
    CMAKE_CXX_COMPILER_ARCHITECTURE_ID STREQUAL "x64" OR
    MSVC_CXX_ARCHITECTURE_ID STREQUAL "x64" OR
    CMAKE_VS_PLATFORM_NAME STREQUAL "x64"))
    add_executable(jit_windows_x64_unwind_test
        tests/toolchain/jit_windows_x64_unwind_test.cpp
        lib/repl/jit_windows_x64_memory_manager.cpp)
    target_compile_features(jit_windows_x64_unwind_test PRIVATE cxx_std_17)
    target_include_directories(jit_windows_x64_unwind_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/lib/repl)
    eshkol_target_llvm_includes(jit_windows_x64_unwind_test)
    if(LLVM_LIBRARY_DIRS)
        target_link_directories(jit_windows_x64_unwind_test PRIVATE ${LLVM_LIBRARY_DIRS})
    endif()
    target_link_libraries(jit_windows_x64_unwind_test PRIVATE
        ${LLVM_LIBS_LIST} ${LLVM_SYSTEM_LIBS_LIST})
    add_test(NAME jit_windows_x64_unwind_test COMMAND jit_windows_x64_unwind_test)
    set_tests_properties(jit_windows_x64_unwind_test PROPERTIES TIMEOUT 30)
    add_executable(windows_x64_continuation_restore_test
        tests/toolchain/windows_x64_continuation_restore_test.cpp)
    target_compile_features(windows_x64_continuation_restore_test PRIVATE cxx_std_17)
    target_include_directories(windows_x64_continuation_restore_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/lib/core)
    add_test(NAME windows_x64_continuation_restore_test
        COMMAND windows_x64_continuation_restore_test)
    set_tests_properties(windows_x64_continuation_restore_test PROPERTIES TIMEOUT 30)
endif()

if(ESHKOL_BUILD_TESTS AND ESHKOL_GPU_BACKEND STREQUAL "METAL")
    add_executable(metal_df64_precision_test tests/gpu/metal_df64_precision_test.cpp)
    target_compile_features(metal_df64_precision_test PRIVATE cxx_std_17)
    target_compile_options(metal_df64_precision_test PRIVATE -ffp-contract=off)
    if(LLVM_LIBRARY_DIRS)
        target_link_directories(metal_df64_precision_test PRIVATE ${LLVM_LIBRARY_DIRS})
    endif()
    target_link_libraries(metal_df64_precision_test PRIVATE eshkol-static ${LLVM_LIBS_LIST} ${LLVM_SYSTEM_LIBS_LIST})
    add_test(NAME metal_df64_precision
        COMMAND ${CMAKE_COMMAND} -DPROBE=$<TARGET_FILE:metal_df64_precision_test>
                -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/gpu/check_metal_df64.cmake)
    set_tests_properties(metal_df64_precision PROPERTIES LABELS "hardware;metal" TIMEOUT 120)
endif()

if(ESHKOL_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/backend/cuda_matmul_budget_test.cpp")
    add_executable(cuda_matmul_budget_test tests/backend/cuda_matmul_budget_test.cpp)
    target_compile_features(cuda_matmul_budget_test PRIVATE cxx_std_17)
    target_include_directories(cuda_matmul_budget_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/lib/backend/gpu
        ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    add_test(NAME cuda_matmul_budget_test COMMAND cuda_matmul_budget_test)
endif()

if((ESHKOL_BUILD_TESTS OR ESHKOL_GPU_BACKEND STREQUAL "CUDA") AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/cuda_runtime_link_args_test.cpp")
    add_executable(cuda_runtime_link_args_test
        tests/toolchain/cuda_runtime_link_args_test.cpp
        lib/core/platform_runtime.cpp
        lib/core/platform_runtime_exec.cpp
        lib/core/capability_policy.cpp)
    target_compile_features(cuda_runtime_link_args_test PRIVATE cxx_std_17)
    target_include_directories(cuda_runtime_link_args_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/inc
        ${ESHKOL_GENERATED_INCLUDE_DIR})
    add_test(NAME cuda_runtime_link_args_test
        COMMAND cuda_runtime_link_args_test)
endif()

if(ESHKOL_GPU_BACKEND STREQUAL "CUDA")
    # Real toolkit declarations type-check the fake exports and production
    # loader together. These tests need no device and must run on CUDA CI even
    # when the numerical GPU gates correctly report that hardware is absent.
    add_executable(cublas_lazy_loader_test
        tests/toolchain/cublas_lazy_loader_test.cpp
        lib/backend/gpu/cublas_loader.cpp
        # The loader consults the capability policy before it opens a library.
        lib/core/capability_policy.cpp)
    target_compile_features(cublas_lazy_loader_test PRIVATE cxx_std_17)
    target_compile_definitions(cublas_lazy_loader_test PRIVATE
        ESHKOL_CUBLAS_LOADER_TESTING=1)
    target_include_directories(cublas_lazy_loader_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/lib/backend/gpu)
    target_include_directories(cublas_lazy_loader_test SYSTEM PRIVATE
        ${CUDAToolkit_INCLUDE_DIRS})
    find_package(Threads REQUIRED)
    target_link_libraries(cublas_lazy_loader_test PRIVATE
        CUDA::cudart Threads::Threads ${CMAKE_DL_LIBS})
    foreach(_fake_variant complete incomplete wrong_major property_failure create_failure stream_failure)
        add_library(cublas_fake_${_fake_variant} SHARED
            tests/toolchain/cublas_lazy_loader_fake.cpp)
        target_compile_features(cublas_fake_${_fake_variant} PRIVATE cxx_std_17)
        target_include_directories(cublas_fake_${_fake_variant} SYSTEM PRIVATE
            ${CUDAToolkit_INCLUDE_DIRS})
        if(WIN32)
            set_target_properties(cublas_fake_${_fake_variant} PROPERTIES
                PREFIX "" OUTPUT_NAME "cublas64_${CUDAToolkit_VERSION_MAJOR}"
                # MS-compatible tools export definitions through a generated
                # .def file; CUDA's existing declarations stay unmodified.
                WINDOWS_EXPORT_ALL_SYMBOLS ON
                RUNTIME_OUTPUT_DIRECTORY
                    "${CMAKE_CURRENT_BINARY_DIR}/cublas-fake/${_fake_variant}/bin"
                ARCHIVE_OUTPUT_DIRECTORY
                    "${CMAKE_CURRENT_BINARY_DIR}/cublas-fake/${_fake_variant}/lib"
                PDB_OUTPUT_DIRECTORY
                    "${CMAKE_CURRENT_BINARY_DIR}/cublas-fake/${_fake_variant}/pdb"
                COMPILE_PDB_OUTPUT_DIRECTORY
                    "${CMAKE_CURRENT_BINARY_DIR}/cublas-fake/${_fake_variant}/compile-pdb")
        else()
            set_target_properties(cublas_fake_${_fake_variant} PROPERTIES
                OUTPUT_NAME cublas SUFFIX ".so.${CUDAToolkit_VERSION_MAJOR}"
                LIBRARY_OUTPUT_DIRECTORY
                    "${CMAKE_CURRENT_BINARY_DIR}/cublas-fake/${_fake_variant}/$<CONFIG>/lib64")
        endif()
    endforeach()
    target_compile_definitions(cublas_fake_incomplete PRIVATE FAKE_MISSING_SYMBOL=1)
    target_compile_definitions(cublas_fake_wrong_major PRIVATE
        "FAKE_RUNTIME_MAJOR=(CUBLAS_VER_MAJOR+1)")
    target_compile_definitions(cublas_fake_property_failure PRIVATE
        FAKE_PROPERTY_QUERY_FAILURE=1)
    target_compile_definitions(cublas_fake_create_failure PRIVATE
        FAKE_HANDLE_CREATE_FAILURE=1)
    target_compile_definitions(cublas_fake_stream_failure PRIVATE
        FAKE_STREAM_BIND_FAILURE=1)
    add_test(NAME cublas_lazy_loader_test
        COMMAND cublas_lazy_loader_test
            $<TARGET_FILE:cublas_fake_complete>
            $<TARGET_FILE:cublas_fake_incomplete>
            $<TARGET_FILE:cublas_fake_wrong_major>
            $<TARGET_FILE:cublas_fake_property_failure>
            $<TARGET_FILE:cublas_fake_create_failure>
            $<TARGET_FILE:cublas_fake_stream_failure>)
    set_tests_properties(cublas_lazy_loader_test PROPERTIES TIMEOUT 60)

    find_package(Python3 COMPONENTS Interpreter REQUIRED)
    find_program(ESHKOL_CUDA_IMPORT_READER
        NAMES llvm-readobj-${ESHKOL_REQUIRED_LLVM_MAJOR} llvm-readobj
        HINTS ${LLVM_TOOLS_BINARY_DIR})
    if(NOT ESHKOL_CUDA_IMPORT_READER)
        message(FATAL_ERROR "CUDA link-closure tests require llvm-readobj")
    endif()
    set(_cuda_cpu_vm_args "")
    # The standalone VM test host is only built on non-Windows platforms.
    if(NOT WIN32)
        list(APPEND _cuda_cpu_vm_args
            --vm-runner $<TARGET_FILE:eshkol-vm-standalone-test>)
    endif()
    add_test(NAME cuda_cpu_link_closure_test
        COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/cuda_cpu_link_closure_test.py
            --runner $<TARGET_FILE:eshkol-run>
            ${_cuda_cpu_vm_args}
            --readobj ${ESHKOL_CUDA_IMPORT_READER})
    set_tests_properties(cuda_cpu_link_closure_test PROPERTIES TIMEOUT 900)
endif()

if(ESHKOL_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/decl_attribute_test.cpp")
    add_executable(decl_attribute_test tests/toolchain/decl_attribute_test.cpp)
    target_compile_features(decl_attribute_test PRIVATE cxx_std_17)
    target_compile_definitions(decl_attribute_test PRIVATE ESHKOL_LLVM_BACKEND_ENABLED)
    target_include_directories(decl_attribute_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    eshkol_target_llvm_includes(decl_attribute_test)
    if(LLVM_LIBRARY_DIRS)
        target_link_directories(decl_attribute_test PRIVATE ${LLVM_LIBRARY_DIRS})
    endif()
    target_link_libraries(decl_attribute_test PRIVATE
        eshkol-static
        ${ESHKOL_EXTRA_LINK_LIBS}
        ${LLVM_LIBS_LIST}
        ${LLVM_SYSTEM_LIBS_LIST}
    )
    add_test(NAME decl_attribute_test COMMAND decl_attribute_test)
endif()

if(ESHKOL_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/runtime_core_boundary_test.cpp")
    add_executable(runtime_core_boundary_test tests/toolchain/runtime_core_boundary_test.cpp)
    target_compile_features(runtime_core_boundary_test PRIVATE cxx_std_17)
    add_test(
        NAME runtime_core_boundary_test
        COMMAND runtime_core_boundary_test "${CMAKE_CURRENT_SOURCE_DIR}"
    )
endif()

if(ESHKOL_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/vm_source_boundary_test.cpp")
    add_executable(vm_source_boundary_test tests/toolchain/vm_source_boundary_test.cpp)
    target_compile_features(vm_source_boundary_test PRIVATE cxx_std_17)
    add_test(
        NAME vm_source_boundary_test
        COMMAND vm_source_boundary_test "${CMAKE_CURRENT_SOURCE_DIR}"
    )
endif()

if(ESHKOL_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/vm_limits_surface_test.cpp")
    add_executable(vm_limits_surface_test tests/toolchain/vm_limits_surface_test.cpp)
    target_compile_features(vm_limits_surface_test PRIVATE cxx_std_17)
    add_test(
        NAME vm_limits_surface_test
        COMMAND vm_limits_surface_test "${CMAKE_CURRENT_SOURCE_DIR}"
    )
endif()

if(ESHKOL_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/vm_vector_limit_surface_test.cpp")
    add_executable(vm_vector_limit_surface_test
        tests/toolchain/vm_vector_limit_surface_test.cpp)
    target_compile_features(vm_vector_limit_surface_test PRIVATE cxx_std_17)
    target_include_directories(vm_vector_limit_surface_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    add_test(
        NAME vm_vector_limit_surface_test
        COMMAND vm_vector_limit_surface_test "${CMAKE_CURRENT_SOURCE_DIR}"
    )
endif()

if(ESHKOL_BUILD_TESTS AND ESHKOL_PYTHON3_EXECUTABLE AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/coverage/test_language_surface_production_sources.py")
    add_test(
        NAME language_surface_production_sources
        COMMAND "${ESHKOL_PYTHON3_EXECUTABLE}"
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/coverage/test_language_surface_production_sources.py"
    )
    set_tests_properties(language_surface_production_sources PROPERTIES TIMEOUT 60)
endif()

if(ESHKOL_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/forward_ref_scan_boundary_test.cpp")
    add_executable(forward_ref_scan_boundary_test
        tests/toolchain/forward_ref_scan_boundary_test.cpp)
    target_compile_features(forward_ref_scan_boundary_test PRIVATE cxx_std_17)
    target_include_directories(forward_ref_scan_boundary_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    eshkol_target_llvm_includes(forward_ref_scan_boundary_test)
    if(LLVM_LIBRARY_DIRS)
        target_link_directories(forward_ref_scan_boundary_test PRIVATE
            ${LLVM_LIBRARY_DIRS})
    endif()
    target_link_libraries(forward_ref_scan_boundary_test PRIVATE
        eshkol-static
        ${ESHKOL_EXTRA_LINK_LIBS}
        ${LLVM_LIBS_LIST}
        ${LLVM_SYSTEM_LIBS_LIST}
    )
    add_test(
        NAME forward_ref_scan_boundary_test
        COMMAND forward_ref_scan_boundary_test "${CMAKE_CURRENT_BINARY_DIR}"
    )
endif()

if(ESHKOL_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/repl/assoc_eval_test.cpp")
    add_executable(assoc_eval_test tests/repl/assoc_eval_test.cpp)
    target_compile_features(assoc_eval_test PRIVATE cxx_std_17)
    add_dependencies(assoc_eval_test stdlib)
    add_test(
        NAME assoc_eval_test
        COMMAND assoc_eval_test
                $<TARGET_FILE:eshkol-run>
                ${CMAKE_CURRENT_SOURCE_DIR}
                ${STDLIB_OUTPUT}
    )
endif()

if((ESHKOL_BUILD_TESTS OR ESHKOL_GPU_BACKEND STREQUAL "CUDA") AND NOT WIN32)
    add_executable(eshkol-vm-standalone-test lib/backend/eshkol_vm.c)
    target_include_directories(eshkol-vm-standalone-test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/inc
        ${CMAKE_CURRENT_BINARY_DIR}/generated)
    eshkol_apply_vm_limit_definitions(eshkol-vm-standalone-test)
    if(LLVM_LIBRARY_DIRS)
        target_link_directories(eshkol-vm-standalone-test PRIVATE ${LLVM_LIBRARY_DIRS})
    endif()
    target_link_libraries(eshkol-vm-standalone-test PRIVATE
        eshkol-static
        ${ESHKOL_EXTRA_LINK_LIBS}
        ${LLVM_LIBS_LIST}
        ${LLVM_SYSTEM_LIBS_LIST}
    )
    # The same VM with a 4096-slot operand stack: what a literal, a quoted
    # datum or a vector literal needs from the stack must not grow with its
    # length, so the long-source test runs on this build as well.
    if(ESHKOL_BUILD_TESTS)
        add_executable(eshkol-vm-small-stack-test lib/backend/eshkol_vm.c)
        target_include_directories(eshkol-vm-small-stack-test PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/inc
            ${CMAKE_CURRENT_BINARY_DIR}/generated)
        eshkol_apply_vm_limit_definitions(eshkol-vm-small-stack-test 4096)
        if(LLVM_LIBRARY_DIRS)
            target_link_directories(eshkol-vm-small-stack-test PRIVATE ${LLVM_LIBRARY_DIRS})
        endif()
        target_link_libraries(eshkol-vm-small-stack-test PRIVATE
            eshkol-static
            ${ESHKOL_EXTRA_LINK_LIBS}
            ${LLVM_LIBS_LIST}
            ${LLVM_SYSTEM_LIBS_LIST}
        )
    endif()
endif()

# Algebraic effects and handlers (ADR-0045): the semantics corpus on the
# native JIT, native AOT and the bytecode VM, and the effect-typing corpus
# under --strict-types, in one gate (scripts/run_effects_gate.py).
if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run AND NOT EMSCRIPTEN AND
   TARGET eshkol-vm-standalone-test AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_effects_gate.py")
    add_test(
        NAME v19_effects_gate
        COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_effects_gate.py"
                --runner $<TARGET_FILE:eshkol-run>
                --vm $<TARGET_FILE:eshkol-vm-standalone-test>
                --work "${CMAKE_CURRENT_BINARY_DIR}/test-work/effects-gate"
    )
    set_tests_properties(v19_effects_gate
        PROPERTIES
            TIMEOUT 900
            PASS_REGULAR_EXPRESSION "PASS: effects gate"
            FAIL_REGULAR_EXPRESSION "FAIL: effects gate|fatal signal")
endif()

if(ESHKOL_BUILD_TESTS AND TARGET eshkol-vm-standalone-test AND NOT WIN32)
    # Keep the switch interpreter available beside the compiler's threaded
    # dispatch so malformed-bytecode regressions exercise both implementations.
    add_executable(eshkol-vm-switch-dispatch-test lib/backend/eshkol_vm.c)
    target_include_directories(eshkol-vm-switch-dispatch-test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/inc
        ${CMAKE_CURRENT_BINARY_DIR}/generated)
    target_compile_definitions(eshkol-vm-switch-dispatch-test PRIVATE
        ESHKOL_VM_FORCE_SWITCH_DISPATCH=1)
    eshkol_apply_vm_limit_definitions(eshkol-vm-switch-dispatch-test)
    if(LLVM_LIBRARY_DIRS)
        target_link_directories(eshkol-vm-switch-dispatch-test PRIVATE ${LLVM_LIBRARY_DIRS})
    endif()
    target_link_libraries(eshkol-vm-switch-dispatch-test PRIVATE
        eshkol-static
        ${ESHKOL_EXTRA_LINK_LIBS}
        ${LLVM_LIBS_LIST}
        ${LLVM_SYSTEM_LIBS_LIST}
    )
    add_executable(vm_numeric_context_test tests/backend/vm_numeric_context_test.c)
    target_include_directories(vm_numeric_context_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/inc ${CMAKE_CURRENT_BINARY_DIR}/generated)
    eshkol_apply_vm_limit_definitions(vm_numeric_context_test)
    if(LLVM_LIBRARY_DIRS)
        target_link_directories(vm_numeric_context_test PRIVATE ${LLVM_LIBRARY_DIRS})
    endif()
    target_link_libraries(vm_numeric_context_test PRIVATE eshkol-static
        ${ESHKOL_EXTRA_LINK_LIBS} ${LLVM_LIBS_LIST} ${LLVM_SYSTEM_LIBS_LIST})
    foreach(case IN ITEMS rational_limits bignum_zero_condition diagnostic_contexts symbolic_variable_power)
        add_test(NAME vm_${case} COMMAND vm_numeric_context_test ${case})
    endforeach()
    function(add_vm_runtime_test name)
        add_executable(${name} tests/vm/${name}.c)
        target_include_directories(${name} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/inc ${CMAKE_CURRENT_BINARY_DIR}/generated)
        eshkol_apply_vm_limit_definitions(${name})
        if(LLVM_LIBRARY_DIRS)
            target_link_directories(${name} PRIVATE ${LLVM_LIBRARY_DIRS})
        endif()
        target_link_libraries(${name} PRIVATE eshkol-static
            ${ESHKOL_EXTRA_LINK_LIBS} ${LLVM_LIBS_LIST} ${LLVM_SYSTEM_LIBS_LIST})
        add_test(NAME ${name} COMMAND ${name})
    endfunction()
    add_executable(table_hash_vectors tests/core/table_hash_vectors.cpp lib/core/table_hash.cpp)
    target_include_directories(table_hash_vectors PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    add_test(NAME table_hash_vectors COMMAND table_hash_vectors)
    add_vm_runtime_test(vm_numeric_key_hash)
    add_test(NAME vm_process_hash_key COMMAND ${Python3_EXECUTABLE}
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/vm/process_hash_key.py $<TARGET_FILE:vm_numeric_key_hash>)
    add_vm_runtime_test(vm_standard_port_roots)
    # Leaving a with-region on the VM: exit work counted, never timed. The
    # second run takes the per-object verification path and must agree.
    add_vm_runtime_test(vm_region_exit_cost_test)
    # Host stores into heap objects while a region is open: a registered host
    # native, and an embedder store declared with eshkol_vm_host_note_mutation.
    add_vm_runtime_test(vm_region_host_mutation_test)
    set_tests_properties(vm_region_host_mutation_test PROPERTIES
        TIMEOUT 300 LABELS "vm;memory;regions;embed"
        PASS_REGULAR_EXPRESSION "RESULT: PASS" FAIL_REGULAR_EXPRESSION "FAIL:|AUDIT")
    add_test(NAME vm_region_exit_cost_verify COMMAND vm_region_exit_cost_test)
    # The shipping configuration (bulk release + remembered-set mark) with every
    # exit's remembered-set mark checked against a whole-heap mark.
    add_test(NAME vm_region_exit_cost_audit COMMAND vm_region_exit_cost_test)
    set_tests_properties(vm_region_exit_cost_test vm_region_exit_cost_verify
        vm_region_exit_cost_audit PROPERTIES
        TIMEOUT 300 LABELS "vm;memory;regions;regression"
        PASS_REGULAR_EXPRESSION "RESULT: PASS" FAIL_REGULAR_EXPRESSION "FAIL:|AUDIT")
    set_tests_properties(vm_region_exit_cost_audit PROPERTIES
        ENVIRONMENT "ESHKOL_VM_REGION_AUDIT_REMEMBERED=1")
    set_tests_properties(vm_region_exit_cost_verify PROPERTIES
        ENVIRONMENT "ESHKOL_VM_REGION_VERIFY=1;ESHKOL_VM_REGION_VERIFY_FATAL=1")
    add_vm_runtime_test(gensym_shared_sequence)
    foreach(_dispatch IN ITEMS threaded switch)
        set(_dispatch_target vm_invalid_opcode_${_dispatch}_test)
        add_executable(${_dispatch_target} tests/vm/vm_invalid_opcode_dispatch_test.c)
        target_include_directories(${_dispatch_target} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/inc ${CMAKE_CURRENT_BINARY_DIR}/generated)
        eshkol_apply_vm_limit_definitions(${_dispatch_target})
        if(_dispatch STREQUAL "switch")
            target_compile_definitions(${_dispatch_target} PRIVATE ESHKOL_VM_FORCE_SWITCH_DISPATCH=1)
        endif()
        if(LLVM_LIBRARY_DIRS)
            target_link_directories(${_dispatch_target} PRIVATE ${LLVM_LIBRARY_DIRS})
        endif()
        target_link_libraries(${_dispatch_target} PRIVATE eshkol-static
            ${ESHKOL_EXTRA_LINK_LIBS} ${LLVM_LIBS_LIST} ${LLVM_SYSTEM_LIBS_LIST})
        add_test(NAME vm_invalid_opcode_${_dispatch} COMMAND ${_dispatch_target})
        set_tests_properties(vm_invalid_opcode_${_dispatch} PROPERTIES TIMEOUT 30
            PASS_REGULAR_EXPRESSION "PASS: rejected" FAIL_REGULAR_EXPRESSION "FAIL:")
        foreach(_behavior IN ITEMS
                local_get_oob local_set_oob local_get_negative local_get_int32_max
                wind_overflow callcc_bad_state local_get_valid local_set_valid
                wind_valid callcc_valid)
            add_test(NAME vm_dispatch_${_behavior}_${_dispatch}
                COMMAND ${_dispatch_target} ${_behavior})
            set_tests_properties(vm_dispatch_${_behavior}_${_dispatch} PROPERTIES TIMEOUT 30
                PASS_REGULAR_EXPRESSION "PASS: ${_behavior}"
                FAIL_REGULAR_EXPRESSION "FAIL:")
        endforeach()
    endforeach()
    add_test(NAME standalone_eskb_admission COMMAND ${Python3_EXECUTABLE}
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/vm/standalone_eskb_admission_test.py
        $<TARGET_FILE:eshkol-vm-standalone-test>
        $<TARGET_FILE:eshkol-vm-switch-dispatch-test>)
    set_tests_properties(standalone_eskb_admission PROPERTIES TIMEOUT 20)
    add_test(NAME standalone_eskb_emit_roundtrip COMMAND ${Python3_EXECUTABLE}
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/vm_parity/standalone_emit_eskb_test.py
        $<TARGET_FILE:eshkol-vm-standalone-test>)
    set_tests_properties(standalone_eskb_emit_roundtrip PROPERTIES TIMEOUT 120)
    if(TARGET eshkol-run)
        add_test(NAME eskb_compiler_tensor_literal_admission
            COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/tests/vm/eskb_compiler_admission_test.py
                $<TARGET_FILE:eshkol-run>
                $<TARGET_FILE:eshkol-vm-standalone-test>
                $<TARGET_FILE:eshkol-vm-switch-dispatch-test>)
        set_tests_properties(eskb_compiler_tensor_literal_admission PROPERTIES
            TIMEOUT 240
            PASS_REGULAR_EXPRESSION "PASS: compiler-produced tensor-literal ESKB admission and invalid-opcode rejection"
            FAIL_REGULAR_EXPRESSION "FAIL:|Traceback|ERROR:|fatal signal")
    endif()
    if(TARGET eshkol-run AND TARGET eshkol-vm-standalone-test AND
       TARGET eshkol-vm-switch-dispatch-test)
        add_test(NAME vm_coverage_guarded_self_tail
            COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/tests/vm/coverage_guarded_self_tail_test.py
                $<TARGET_FILE:eshkol-run>
                $<TARGET_FILE:eshkol-vm-standalone-test>
                $<TARGET_FILE:eshkol-vm-switch-dispatch-test>
                ${CMAKE_CURRENT_SOURCE_DIR}/tests/vm/coverage_guarded_self_tail_regression.esk)
        set_tests_properties(vm_coverage_guarded_self_tail PROPERTIES
            TIMEOUT 120
            PASS_REGULAR_EXPRESSION "PASS: guarded self-tail marker admission and runtime coverage"
            FAIL_REGULAR_EXPRESSION "Traceback|FAIL:|invalid ESKB VM bytecode profile|fatal signal")
    endif()
endif()

if(ESHKOL_BUILD_TESTS)
    add_executable(eskb_reader_allocation_spy_test
        tests/vm/eskb_reader_allocation_spy_test.c)
    target_compile_features(eskb_reader_allocation_spy_test PRIVATE c_std_11)
    target_include_directories(eskb_reader_allocation_spy_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/inc
        ${CMAKE_CURRENT_SOURCE_DIR}/lib/backend)
    eshkol_apply_vm_limit_definitions(eskb_reader_allocation_spy_test)
    add_test(NAME eskb_reader_allocation_spy
        COMMAND eskb_reader_allocation_spy_test --expect-green)
    set_tests_properties(eskb_reader_allocation_spy PROPERTIES TIMEOUT 15)
endif()

if(ESHKOL_BUILD_TESTS AND TARGET eshkol-vm-standalone-test AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/vm/linear_solve_portable_surface_regression.esk")
    add_test(
        NAME linear_solve_portable_vm_regression
        COMMAND $<TARGET_FILE:eshkol-vm-standalone-test>
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/vm/linear_solve_portable_surface_regression.esk")
    set_tests_properties(linear_solve_portable_vm_regression PROPERTIES
        TIMEOUT 120
        PASS_REGULAR_EXPRESSION "PASS: portable VM linear-solve"
        FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal|Unhandled exception")
endif()

if(ESHKOL_BUILD_TESTS AND NOT WIN32)
    add_test(NAME eshkol_vm_standalone_smoke
        COMMAND eshkol-vm-standalone-test)
    set_tests_properties(eshkol_vm_standalone_smoke PROPERTIES
        ENVIRONMENT "ESHKOL_VM_NO_DISASM=1")

    # The compiler's name pool is swept by a precise collector over the
    # registries that can hold an interned name. With the sweep thresholds
    # forced to zero every section end sweeps, so a holder the collector does
    # not know about is read after it was freed on the very first compile
    # rather than only after a thousand names and a doubling. Same binary,
    # same suite -- only the threshold differs.
    add_test(NAME eshkol_vm_standalone_smoke_sweep_always
        COMMAND eshkol-vm-standalone-test)
    set_tests_properties(eshkol_vm_standalone_smoke_sweep_always PROPERTIES
        ENVIRONMENT "ESHKOL_VM_NO_DISASM=1;ESHKOL_VM_NAME_POOL_SWEEP_ALWAYS=1"
        TIMEOUT 900 LABELS "vm;compiler;regression")

    add_executable(parser-stack-test tests/toolchain/parser_stack_test.cpp)
    target_link_libraries(parser-stack-test PRIVATE eshkol-workspace)
    add_test(NAME parser_explicit_stack COMMAND parser-stack-test)
    set_tests_properties(parser_explicit_stack PROPERTIES TIMEOUT 180)
    add_test(NAME parser_stack_compile
        COMMAND ${ESHKOL_PYTHON3_EXECUTABLE}
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/perf/parser_stack_compile_test.py"
                "$<TARGET_FILE:eshkol-run>")
    set_tests_properties(parser_stack_compile PROPERTIES TIMEOUT 3600)

    # ESH-0103: the native LLVM codegen path must keep deeply nested
    # expressions approximately linear in compile time and peak RSS. The gate
    # measures both JIT and AOT on a 1k/4k/16k ladder; its self-test proves the
    # ratio checker rejects a quadratic fixture rather than only accepting a
    # green run. The VM parity corpus carries the same arithmetic shape on the
    # second engine.
    if(TARGET eshkol-run AND EXISTS
       "${CMAKE_CURRENT_SOURCE_DIR}/tests/perf/nested_expr_compile_time_test.sh")
        add_test(
            NAME nested_expr_compile_time_gate
            COMMAND bash
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/perf/nested_expr_compile_time_test.sh"
                    "$<TARGET_FILE:eshkol-run>"
        )
        add_test(
            NAME nested_expr_compile_time_gate_selftest
            COMMAND bash
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/perf/nested_expr_compile_time_test.sh"
                    --self-test
        )
        set_tests_properties(nested_expr_compile_time_gate
            PROPERTIES
                RUN_SERIAL TRUE
                TIMEOUT 900
                PASS_REGULAR_EXPRESSION "PASS: nested-expression compile-time/RSS scaling is approximately linear"
                FAIL_REGULAR_EXPRESSION "FAIL:")
        set_tests_properties(nested_expr_compile_time_gate_selftest
            PROPERTIES
                TIMEOUT 60
                PASS_REGULAR_EXPRESSION "PASS: nested-expression compile-time gate self-test"
                FAIL_REGULAR_EXPRESSION "FAIL:")
    endif()

    if(TARGET eshkol-run AND
       EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_eskm_v1_model_load_parity.sh")
        add_test(
            NAME eskm_v1_model_load_engine_parity
            COMMAND bash
                    "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_eskm_v1_model_load_parity.sh"
                    "$<TARGET_FILE:eshkol-run>"
                    "$<TARGET_FILE:eshkol-vm-standalone-test>"
        )
        set_tests_properties(eskm_v1_model_load_engine_parity
            PROPERTIES
                TIMEOUT 900
                PASS_REGULAR_EXPRESSION "PASS: ESKM v1 model-load parity"
                FAIL_REGULAR_EXPRESSION "FAIL:")

        add_test(
            NAME eskm_v1_model_load_engine_parity_selftest
            COMMAND bash
                    "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_eskm_v1_model_load_parity.sh"
                    --self-test
                    "$<TARGET_FILE:eshkol-run>"
                    "$<TARGET_FILE:eshkol-vm-standalone-test>"
        )
        set_tests_properties(eskm_v1_model_load_engine_parity_selftest
            PROPERTIES
                TIMEOUT 900
                PASS_REGULAR_EXPRESSION "PASS: ESKM v1 matrix negative controls"
                FAIL_REGULAR_EXPRESSION "FAIL:")
    endif()

    if(TARGET eshkol-run AND
       EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_atomic_checkpoint_save_tests.sh")
        add_test(
            NAME atomic_checkpoint_save_test
            COMMAND bash
                    "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_atomic_checkpoint_save_tests.sh"
                    "$<TARGET_FILE:eshkol-run>"
                    "$<TARGET_FILE:eshkol-vm-standalone-test>"
                    "$<TARGET_FILE_DIR:eshkol-run>"
        )
        set_tests_properties(atomic_checkpoint_save_test PROPERTIES
            TIMEOUT 900
            ENVIRONMENT "ESHKOL_CXX_COMPILER=${ESHKOL_HOST_CXX_COMPILER}")
    endif()

    if(TARGET eshkol-run AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/memory/memory_store_durability_test.sh")
        add_test(
            NAME memory_store_cross_engine_durability
            COMMAND bash
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/memory/memory_store_durability_test.sh"
                    "$<TARGET_FILE:eshkol-run>"
                    "$<TARGET_FILE:eshkol-vm-standalone-test>"
        )
        set_tests_properties(memory_store_cross_engine_durability
            PROPERTIES
                TIMEOUT 600
                PASS_REGULAR_EXPRESSION "memory_store_durability_test.sh: PASS"
                FAIL_REGULAR_EXPRESSION "FAIL:|ERROR:|LLVM module verification failed|fatal signal")

    if(TARGET eshkol-vm-standalone-test AND
       EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/vm_parity/frame_growth_test.py")
        add_test(
            NAME vm_frame_growth
            COMMAND python3
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/vm_parity/frame_growth_test.py"
                    $<TARGET_FILE:eshkol-vm-standalone-test>
                     "${CMAKE_CURRENT_SOURCE_DIR}/tests/vm_parity/corpus/95_growable_call_frames.esk")
        set_tests_properties(vm_frame_growth PROPERTIES TIMEOUT 120)
    endif()
    if(TARGET eshkol-vm-standalone-test AND
       EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/vm_parity/frame_ceiling_exit_status_test.py")
        add_test(NAME vm_frame_ceiling_exit_status
            COMMAND python3
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/vm_parity/frame_ceiling_exit_status_test.py"
                $<TARGET_FILE:eshkol-vm-standalone-test>
                "${ESHKOL_VM_MAX_FRAMES_CEILING}")
        set_tests_properties(vm_frame_ceiling_exit_status PROPERTIES TIMEOUT 120)
    endif()
    if(TARGET eshkol-vm-standalone-test)
        set(_vm_cohomology_fast_examples
            mathematics_cohomology_rings_nonabelian)
        foreach(_vm_cohomology_example IN ITEMS ${_vm_cohomology_fast_examples})
            add_test(NAME vm_${_vm_cohomology_example}
                COMMAND $<TARGET_FILE:eshkol-vm-standalone-test>
                    "${CMAKE_CURRENT_SOURCE_DIR}/examples/${_vm_cohomology_example}.esk")
            set_tests_properties(vm_${_vm_cohomology_example} PROPERTIES
                TIMEOUT 1800
                ENVIRONMENT "ESHKOL_VM_NO_DISASM=1;ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib"
                PASS_REGULAR_EXPRESSION "RESULT: ALL PASS"
                FAIL_REGULAR_EXPRESSION "FAIL:|FRAME OVERFLOW|ERROR:")
        endforeach()
        if(ESHKOL_ENABLE_HEAVY_NIGHTLY_TESTS)
            foreach(_vm_cohomology_example IN ITEMS
                mathematics_cohomology_rings_cup_products
                mathematics_group_cohomology_order_eight
                mathematics_two_groups_postnikov)
                add_test(NAME vm_${_vm_cohomology_example}
                    COMMAND $<TARGET_FILE:eshkol-vm-standalone-test>
                        "${CMAKE_CURRENT_SOURCE_DIR}/examples/${_vm_cohomology_example}.esk")
                set_tests_properties(vm_${_vm_cohomology_example} PROPERTIES
                    TIMEOUT 7200
                    LABELS "heavy_nightly;vm"
                    ENVIRONMENT "ESHKOL_VM_NO_DISASM=1;ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib"
                    PASS_REGULAR_EXPRESSION "RESULT: ALL PASS"
                    FAIL_REGULAR_EXPRESSION "FAIL:|FRAME OVERFLOW|ERROR:")
            endforeach()
        endif()
    endif()
    endif()
    # LE-20 VM lane: the same shape the native regression covers
    # (tests/regression/named_let_shadowed_parameter_scope_test.esk). The VM
    # already ran these programs before the native capture-analysis fix, so this
    # is the reference side of the cross-engine differential.
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/vm_parity/corpus/82_named_let_shadowed_parameter_scope.esk")
        add_test(
            NAME named_let_shadowed_parameter_scope_vm_source_smoke
            COMMAND $<TARGET_FILE:eshkol-vm-standalone-test>
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/vm_parity/corpus/82_named_let_shadowed_parameter_scope.esk"
        )
        set_tests_properties(named_let_shadowed_parameter_scope_vm_source_smoke
            PROPERTIES
                TIMEOUT 240
                ENVIRONMENT "ESHKOL_VM_NO_DISASM=1"
                PASS_REGULAR_EXPRESSION "PASS: named let shadowed parameter scope"
                FAIL_REGULAR_EXPRESSION "FAIL:|Undefined variable|fatal signal")
        add_test(
            NAME named_let_shadowed_parameter_scope_vm_eskb_smoke
            COMMAND sh -c
                "'$<TARGET_FILE:eshkol-run>' --profile hosted-vm --emit-eskb '${CMAKE_CURRENT_BINARY_DIR}/named_let_shadowed_parameter_scope.eskb' '${CMAKE_CURRENT_SOURCE_DIR}/tests/vm_parity/corpus/82_named_let_shadowed_parameter_scope.esk' && '$<TARGET_FILE:eshkol-vm-standalone-test>' '${CMAKE_CURRENT_BINARY_DIR}/named_let_shadowed_parameter_scope.eskb'"
        )
        set_tests_properties(named_let_shadowed_parameter_scope_vm_eskb_smoke
            PROPERTIES
                TIMEOUT 240
                ENVIRONMENT "ESHKOL_VM_NO_DISASM=1"
                PASS_REGULAR_EXPRESSION "PASS: named let shadowed parameter scope"
                FAIL_REGULAR_EXPRESSION "FAIL:|Undefined variable|fatal signal")
    endif()
    # LE-23 VM lane: the same shapes the native regression covers
    # (tests/regression/local_recursion_through_higher_order_test.esk). The VM
    # ran these programs correctly the whole time the native lanes diverged, so
    # it is the reference side of the cross-engine differential.
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/vm_parity/corpus/83_local_recursion_through_higher_order.esk")
        add_test(
            NAME local_recursion_through_higher_order_vm_source_smoke
            COMMAND $<TARGET_FILE:eshkol-vm-standalone-test>
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/vm_parity/corpus/83_local_recursion_through_higher_order.esk"
        )
        set_tests_properties(local_recursion_through_higher_order_vm_source_smoke
            PROPERTIES
                TIMEOUT 300
                ENVIRONMENT "ESHKOL_VM_NO_DISASM=1"
                PASS_REGULAR_EXPRESSION "PASS: local recursion through higher order"
                FAIL_REGULAR_EXPRESSION "FAIL:|recursion too deep|FRAME OVERFLOW|fatal signal")
        add_test(
            NAME local_recursion_through_higher_order_vm_eskb_smoke
            COMMAND sh -c
                "'$<TARGET_FILE:eshkol-run>' --profile hosted-vm --emit-eskb '${CMAKE_CURRENT_BINARY_DIR}/local_recursion_through_higher_order.eskb' '${CMAKE_CURRENT_SOURCE_DIR}/tests/vm_parity/corpus/83_local_recursion_through_higher_order.esk' && '$<TARGET_FILE:eshkol-vm-standalone-test>' '${CMAKE_CURRENT_BINARY_DIR}/local_recursion_through_higher_order.eskb'"
        )
        set_tests_properties(local_recursion_through_higher_order_vm_eskb_smoke
            PROPERTIES
                TIMEOUT 300
                ENVIRONMENT "ESHKOL_VM_NO_DISASM=1"
                PASS_REGULAR_EXPRESSION "PASS: local recursion through higher order"
                FAIL_REGULAR_EXPRESSION "FAIL:|recursion too deep|FRAME OVERFLOW|fatal signal")
    endif()
    # VM lane for the named-let procedure / built-in higher-order shapes
    # (tests/regression/named_let_procedure_to_builtin_test.esk).
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/vm_parity/corpus/named_let_procedure_to_builtin.esk")
        add_test(
            NAME named_let_procedure_to_builtin_vm_source_smoke
            COMMAND $<TARGET_FILE:eshkol-vm-standalone-test>
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/vm_parity/corpus/named_let_procedure_to_builtin.esk"
        )
        set_tests_properties(named_let_procedure_to_builtin_vm_source_smoke
            PROPERTIES
                TIMEOUT 300
                ENVIRONMENT "ESHKOL_VM_NO_DISASM=1"
                PASS_REGULAR_EXPRESSION "PASS: named-let procedures keep their free variables through built-in higher-order procedures"
                FAIL_REGULAR_EXPRESSION "FAIL:|FRAME OVERFLOW|fatal signal")
        add_test(
            NAME named_let_procedure_to_builtin_vm_eskb_smoke
            COMMAND sh -c
                "'$<TARGET_FILE:eshkol-run>' --profile hosted-vm --emit-eskb '${CMAKE_CURRENT_BINARY_DIR}/named_let_procedure_to_builtin.eskb' '${CMAKE_CURRENT_SOURCE_DIR}/tests/vm_parity/corpus/named_let_procedure_to_builtin.esk' && '$<TARGET_FILE:eshkol-vm-standalone-test>' '${CMAKE_CURRENT_BINARY_DIR}/named_let_procedure_to_builtin.eskb'"
        )
        set_tests_properties(named_let_procedure_to_builtin_vm_eskb_smoke
            PROPERTIES
                TIMEOUT 300
                ENVIRONMENT "ESHKOL_VM_NO_DISASM=1"
                PASS_REGULAR_EXPRESSION "PASS: named-let procedures keep their free variables through built-in higher-order procedures"
                FAIL_REGULAR_EXPRESSION "FAIL:|FRAME OVERFLOW|fatal signal")
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/vm_parity/corpus/named_let_procedure_escape_routes.esk")
        add_test(
            NAME named_let_procedure_escape_routes_vm_source_smoke
            COMMAND $<TARGET_FILE:eshkol-vm-standalone-test>
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/vm_parity/corpus/named_let_procedure_escape_routes.esk"
        )
        set_tests_properties(named_let_procedure_escape_routes_vm_source_smoke
            PROPERTIES
                TIMEOUT 300
                ENVIRONMENT "ESHKOL_VM_NO_DISASM=1"
                PASS_REGULAR_EXPRESSION "PASS: named-let procedures keep their free variables on every escape route"
                FAIL_REGULAR_EXPRESSION "FAIL:|FRAME OVERFLOW|fatal signal")
        add_test(
            NAME named_let_procedure_escape_routes_vm_eskb_smoke
            COMMAND sh -c
                "'$<TARGET_FILE:eshkol-run>' --profile hosted-vm --emit-eskb '${CMAKE_CURRENT_BINARY_DIR}/named_let_procedure_escape_routes.eskb' '${CMAKE_CURRENT_SOURCE_DIR}/tests/vm_parity/corpus/named_let_procedure_escape_routes.esk' && '$<TARGET_FILE:eshkol-vm-standalone-test>' '${CMAKE_CURRENT_BINARY_DIR}/named_let_procedure_escape_routes.eskb'"
        )
        set_tests_properties(named_let_procedure_escape_routes_vm_eskb_smoke
            PROPERTIES
                TIMEOUT 300
                ENVIRONMENT "ESHKOL_VM_NO_DISASM=1"
                PASS_REGULAR_EXPRESSION "PASS: named-let procedures keep their free variables on every escape route"
                FAIL_REGULAR_EXPRESSION "FAIL:|FRAME OVERFLOW|fatal signal")
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/vm_parity/corpus/closure_capture_lifetime.esk")
        add_test(
            NAME closure_capture_lifetime_vm_source_smoke
            COMMAND $<TARGET_FILE:eshkol-vm-standalone-test>
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/vm_parity/corpus/closure_capture_lifetime.esk"
        )
        set_tests_properties(closure_capture_lifetime_vm_source_smoke
            PROPERTIES
                TIMEOUT 300
                ENVIRONMENT "ESHKOL_VM_NO_DISASM=1"
                PASS_REGULAR_EXPRESSION "PASS: closures keep their captured variables past every scope exit"
                FAIL_REGULAR_EXPRESSION "FAIL:|FRAME OVERFLOW|fatal signal")
        add_test(
            NAME closure_capture_lifetime_vm_eskb_smoke
            COMMAND sh -c
                "'$<TARGET_FILE:eshkol-run>' --profile hosted-vm --emit-eskb '${CMAKE_CURRENT_BINARY_DIR}/closure_capture_lifetime.eskb' '${CMAKE_CURRENT_SOURCE_DIR}/tests/vm_parity/corpus/closure_capture_lifetime.esk' && '$<TARGET_FILE:eshkol-vm-standalone-test>' '${CMAKE_CURRENT_BINARY_DIR}/closure_capture_lifetime.eskb'"
        )
        set_tests_properties(closure_capture_lifetime_vm_eskb_smoke
            PROPERTIES
                TIMEOUT 300
                ENVIRONMENT "ESHKOL_VM_NO_DISASM=1"
                PASS_REGULAR_EXPRESSION "PASS: closures keep their captured variables past every scope exit"
                FAIL_REGULAR_EXPRESSION "FAIL:|FRAME OVERFLOW|fatal signal")
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/vm_parity/corpus/cond_expand_extern.esk")
        add_test(
            NAME cond_expand_extern_vm_source_smoke
            COMMAND $<TARGET_FILE:eshkol-vm-standalone-test>
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/vm_parity/corpus/cond_expand_extern.esk"
        )
        set_tests_properties(cond_expand_extern_vm_source_smoke
            PROPERTIES
                TIMEOUT 120
                ENVIRONMENT "ESHKOL_VM_NO_DISASM=1"
                PASS_REGULAR_EXPRESSION "PASS: top-level cond-expand extern forms compile on the bytecode VM"
                FAIL_REGULAR_EXPRESSION "FAIL:|ERROR:|FRAME OVERFLOW|fatal signal")
        add_test(
            NAME cond_expand_extern_vm_eskb_smoke
            COMMAND sh -c
                "'$<TARGET_FILE:eshkol-run>' --profile hosted-vm --emit-eskb '${CMAKE_CURRENT_BINARY_DIR}/cond_expand_extern.eskb' '${CMAKE_CURRENT_SOURCE_DIR}/tests/vm_parity/corpus/cond_expand_extern.esk' && '$<TARGET_FILE:eshkol-vm-standalone-test>' '${CMAKE_CURRENT_BINARY_DIR}/cond_expand_extern.eskb'"
        )
        set_tests_properties(cond_expand_extern_vm_eskb_smoke
            PROPERTIES
                TIMEOUT 120
                ENVIRONMENT "ESHKOL_VM_NO_DISASM=1"
                PASS_REGULAR_EXPRESSION "PASS: top-level cond-expand extern forms compile on the bytecode VM"
                FAIL_REGULAR_EXPRESSION "FAIL:|ERROR:|FRAME OVERFLOW|fatal signal")
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/vm_parity/corpus/named_let_vm_capture.esk")
        add_test(
            NAME named_let_vm_capture_vm_source_smoke
            COMMAND $<TARGET_FILE:eshkol-vm-standalone-test>
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/vm_parity/corpus/named_let_vm_capture.esk"
        )
        set_tests_properties(named_let_vm_capture_vm_source_smoke
            PROPERTIES
                TIMEOUT 300
                ENVIRONMENT "ESHKOL_VM_NO_DISASM=1"
                PASS_REGULAR_EXPRESSION "PASS: procedures made inside a named let read every enclosing variable"
                FAIL_REGULAR_EXPRESSION "FAIL:|FRAME OVERFLOW|fatal signal")
        add_test(
            NAME named_let_vm_capture_vm_eskb_smoke
            COMMAND sh -c
                "'$<TARGET_FILE:eshkol-run>' --profile hosted-vm --emit-eskb '${CMAKE_CURRENT_BINARY_DIR}/named_let_vm_capture.eskb' '${CMAKE_CURRENT_SOURCE_DIR}/tests/vm_parity/corpus/named_let_vm_capture.esk' && '$<TARGET_FILE:eshkol-vm-standalone-test>' '${CMAKE_CURRENT_BINARY_DIR}/named_let_vm_capture.eskb'"
        )
        set_tests_properties(named_let_vm_capture_vm_eskb_smoke
            PROPERTIES
                TIMEOUT 300
                ENVIRONMENT "ESHKOL_VM_NO_DISASM=1"
                PASS_REGULAR_EXPRESSION "PASS: procedures made inside a named let read every enclosing variable"
                FAIL_REGULAR_EXPRESSION "FAIL:|FRAME OVERFLOW|fatal signal")
    endif()
    add_test(
        NAME ad_jacobian_counterexample_vm_source_smoke
        COMMAND $<TARGET_FILE:eshkol-vm-standalone-test>
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/jacobian_counterexample_test.esk"
    )
    set_tests_properties(ad_jacobian_counterexample_vm_source_smoke
        PROPERTIES
            TIMEOUT 600
            ENVIRONMENT "ESHKOL_VM_NO_DISASM=1"
            PASS_REGULAR_EXPRESSION "PASS: Jacobian counterexample"
            FAIL_REGULAR_EXPRESSION "FAIL:|ERROR:|fatal signal")
    add_test(
        NAME ad_jacobian_counterexample_vm_eskb_smoke
        COMMAND sh -c
            "'$<TARGET_FILE:eshkol-run>' --profile hosted-vm --emit-eskb '${CMAKE_CURRENT_BINARY_DIR}/ad_jacobian_counterexample.eskb' '${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/jacobian_counterexample_test.esk' && '$<TARGET_FILE:eshkol-vm-standalone-test>' '${CMAKE_CURRENT_BINARY_DIR}/ad_jacobian_counterexample.eskb'"
    )
    set_tests_properties(ad_jacobian_counterexample_vm_eskb_smoke
        PROPERTIES
            TIMEOUT 600
            ENVIRONMENT "ESHKOL_VM_NO_DISASM=1"
            PASS_REGULAR_EXPRESSION "PASS: Jacobian counterexample"
            FAIL_REGULAR_EXPRESSION "FAIL:|ERROR:|fatal signal")
    # SW-80: run the same runtime-reader/frontend-datum agreement battery on
    # the VM's independent source and runtime readers. The native JIT and AOT
    # legs are registered above; this third leg closes the engine-parity gap.
    if(TARGET eshkol-run AND EXISTS
       "${CMAKE_CURRENT_SOURCE_DIR}/tests/v1_3_edge_cases/runtime_reader_quasiquote_test.esk")
        add_test(
            NAME v1_3_runtime_reader_quasiquote_vm_smoke
            COMMAND sh -c
                "cd '${CMAKE_CURRENT_SOURCE_DIR}' && '$<TARGET_FILE:eshkol-vm-standalone-test>' tests/v1_3_edge_cases/runtime_reader_quasiquote_test.esk"
        )
        set_tests_properties(v1_3_runtime_reader_quasiquote_vm_smoke
            PROPERTIES
                TIMEOUT 300
                ENVIRONMENT "ESHKOL_VM_NO_DISASM=1"
                PASS_REGULAR_EXPRESSION "PASS: runtime_reader_quasiquote_test"
                FAIL_REGULAR_EXPRESSION "FAIL:|undefined variable|fatal runtime error")
    endif()

    # The browser bootstrap and desktop VM must expose the same canonical
    # Scheme stdlib. This fixture exercises names that are absent from the
    # builtin-only prelude and therefore catches a missing stdlib closure.
    add_test(NAME vm_canonical_stdlib_surface_smoke
        COMMAND eshkol-vm-standalone-test
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/vm_parity/corpus/stdlib_surface.esk")
    set_tests_properties(vm_canonical_stdlib_surface_smoke PROPERTIES
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        TIMEOUT 300
        ENVIRONMENT "ESHKOL_VM_NO_DISASM=1"
        PASS_REGULAR_EXPRESSION "PASS: VM canonical stdlib surface"
        FAIL_REGULAR_EXPRESSION "FAIL:|undefined variable|fatal runtime error|unhandled native call")
    # SW-84: R7RS 6.11 requires a secondary exception when a handler returns
    # from a non-continuable raise. The enclosing guard must observe it; the
    # old lowering returned the handler value and exited successfully. Keep
    # native JIT/AOT and VM source execution as separate ctest axes; the VM
    # parity corpus adds the serialized ESKB route.
    if(TARGET eshkol-run AND
       EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/error_handling/sw84_noncontinuable_handler_test.esk")
        add_test(
            NAME sw84_noncontinuable_handler_jit_smoke
            COMMAND $<TARGET_FILE:eshkol-run> -r
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/error_handling/sw84_noncontinuable_handler_test.esk")
        set_tests_properties(sw84_noncontinuable_handler_jit_smoke PROPERTIES
            TIMEOUT 180
            PASS_REGULAR_EXPRESSION "PASS: SW-84 non-continuable handler return semantics"
            FAIL_REGULAR_EXPRESSION "FAIL:|Unhandled exception|LLVM module verification failed|fatal signal")
        add_test(
            NAME sw84_noncontinuable_handler_aot_o0_smoke
            COMMAND sh -c
                "'$<TARGET_FILE:eshkol-run>' -O0 '${CMAKE_CURRENT_SOURCE_DIR}/tests/error_handling/sw84_noncontinuable_handler_test.esk' -o '${CMAKE_CURRENT_BINARY_DIR}/sw84_noncontinuable_handler_o0' && '${CMAKE_CURRENT_BINARY_DIR}/sw84_noncontinuable_handler_o0'")
        set_tests_properties(sw84_noncontinuable_handler_aot_o0_smoke PROPERTIES
            TIMEOUT 180
            PASS_REGULAR_EXPRESSION "PASS: SW-84 non-continuable handler return semantics"
            FAIL_REGULAR_EXPRESSION "FAIL:|Unhandled exception|LLVM module verification failed|fatal signal")
        add_test(
            NAME sw84_noncontinuable_handler_aot_o2_smoke
            COMMAND sh -c
                "'$<TARGET_FILE:eshkol-run>' -O2 '${CMAKE_CURRENT_SOURCE_DIR}/tests/error_handling/sw84_noncontinuable_handler_test.esk' -o '${CMAKE_CURRENT_BINARY_DIR}/sw84_noncontinuable_handler_o2' && '${CMAKE_CURRENT_BINARY_DIR}/sw84_noncontinuable_handler_o2'")
        set_tests_properties(sw84_noncontinuable_handler_aot_o2_smoke PROPERTIES
            TIMEOUT 180
            PASS_REGULAR_EXPRESSION "PASS: SW-84 non-continuable handler return semantics"
            FAIL_REGULAR_EXPRESSION "FAIL:|Unhandled exception|LLVM module verification failed|fatal signal")
        add_test(
            NAME sw84_noncontinuable_handler_vm_src_smoke
            COMMAND sh -c
                "cd '${CMAKE_CURRENT_SOURCE_DIR}' && '$<TARGET_FILE:eshkol-vm-standalone-test>' tests/error_handling/sw84_noncontinuable_handler_test.esk")
        set_tests_properties(sw84_noncontinuable_handler_vm_src_smoke PROPERTIES
            TIMEOUT 180
            ENVIRONMENT "ESHKOL_VM_NO_DISASM=1"
            PASS_REGULAR_EXPRESSION "PASS: SW-84 non-continuable handler return semantics"
            FAIL_REGULAR_EXPRESSION "FAIL:|ERROR:|fatal runtime error")
    endif()

    # apply spreading a longer list into a fixed-arity procedure is an arity
    # error that guard catches as an error object, in operator position and
    # through apply as a value (native JIT and AOT).
    if(TARGET eshkol-run AND
       EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/error_handling/apply_surplus_arity_test.esk")
        add_test(
            NAME apply_surplus_arity_jit_smoke
            COMMAND $<TARGET_FILE:eshkol-run> -r
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/error_handling/apply_surplus_arity_test.esk")
        set_tests_properties(apply_surplus_arity_jit_smoke PROPERTIES
            TIMEOUT 180
            PASS_REGULAR_EXPRESSION "PASS: apply surplus arguments raise an arity error"
            FAIL_REGULAR_EXPRESSION "FAIL:|Unhandled exception|LLVM module verification failed|fatal signal")
        add_test(
            NAME apply_surplus_arity_aot_o0_smoke
            COMMAND sh -c
                "'$<TARGET_FILE:eshkol-run>' -O0 '${CMAKE_CURRENT_SOURCE_DIR}/tests/error_handling/apply_surplus_arity_test.esk' -o '${CMAKE_CURRENT_BINARY_DIR}/apply_surplus_arity_o0' && '${CMAKE_CURRENT_BINARY_DIR}/apply_surplus_arity_o0'")
        set_tests_properties(apply_surplus_arity_aot_o0_smoke PROPERTIES
            TIMEOUT 180
            PASS_REGULAR_EXPRESSION "PASS: apply surplus arguments raise an arity error"
            FAIL_REGULAR_EXPRESSION "FAIL:|Unhandled exception|LLVM module verification failed|fatal signal")
    endif()

    # A condition the runtime raises itself (car of a non-pair, an arithmetic
    # type error) reaches guard as an error object on every engine.
    if(TARGET eshkol-run AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/error_handling/runtime_condition_error_object_test.esk")
        add_test(
            NAME runtime_condition_error_object_jit_smoke
            COMMAND $<TARGET_FILE:eshkol-run> -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/error_handling/runtime_condition_error_object_test.esk")
        set_tests_properties(runtime_condition_error_object_jit_smoke PROPERTIES
            TIMEOUT 180
            PASS_REGULAR_EXPRESSION "PASS: runtime conditions are error objects"
            FAIL_REGULAR_EXPRESSION "FAIL:|Unhandled exception|LLVM module verification failed|fatal signal")
        add_test(
            NAME runtime_condition_error_object_aot_o0_smoke
            COMMAND sh -c
                "'$<TARGET_FILE:eshkol-run>' -O0 '${CMAKE_CURRENT_SOURCE_DIR}/tests/error_handling/runtime_condition_error_object_test.esk' -o '${CMAKE_CURRENT_BINARY_DIR}/runtime_condition_error_object_o0' && '${CMAKE_CURRENT_BINARY_DIR}/runtime_condition_error_object_o0'")
        set_tests_properties(runtime_condition_error_object_aot_o0_smoke PROPERTIES
            TIMEOUT 180
            PASS_REGULAR_EXPRESSION "PASS: runtime conditions are error objects"
            FAIL_REGULAR_EXPRESSION "FAIL:|Unhandled exception|LLVM module verification failed|fatal signal")
        add_test(
            NAME runtime_condition_error_object_vm_src_smoke
            COMMAND sh -c
                "cd '${CMAKE_CURRENT_SOURCE_DIR}' && '$<TARGET_FILE:eshkol-vm-standalone-test>' tests/error_handling/runtime_condition_error_object_test.esk")
        set_tests_properties(runtime_condition_error_object_vm_src_smoke PROPERTIES
            TIMEOUT 180
            ENVIRONMENT "ESHKOL_VM_NO_DISASM=1"
            PASS_REGULAR_EXPRESSION "PASS: runtime conditions are error objects"
            FAIL_REGULAR_EXPRESSION "FAIL:|ERROR:|fatal runtime error")
    endif()

    # SW-221: a container accessor applied to the wrong kind of container
    # raises a catchable error on native JIT, AOT and the bytecode VM.
    if(TARGET eshkol-run AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/error_handling/sw221_container_type_boundary_test.esk")
        add_test(
            NAME sw221_container_type_boundary_jit_smoke
            COMMAND $<TARGET_FILE:eshkol-run> -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/error_handling/sw221_container_type_boundary_test.esk")
        set_tests_properties(sw221_container_type_boundary_jit_smoke PROPERTIES
            TIMEOUT 180
            PASS_REGULAR_EXPRESSION "PASS: SW-221 container type boundary"
            FAIL_REGULAR_EXPRESSION "FAIL:|Unhandled exception|LLVM module verification failed|fatal signal")
        add_test(
            NAME sw221_container_type_boundary_aot_o0_smoke
            COMMAND sh -c
                "'$<TARGET_FILE:eshkol-run>' -O0 '${CMAKE_CURRENT_SOURCE_DIR}/tests/error_handling/sw221_container_type_boundary_test.esk' -o '${CMAKE_CURRENT_BINARY_DIR}/sw221_container_type_boundary_o0' && '${CMAKE_CURRENT_BINARY_DIR}/sw221_container_type_boundary_o0'")
        set_tests_properties(sw221_container_type_boundary_aot_o0_smoke PROPERTIES
            TIMEOUT 180
            PASS_REGULAR_EXPRESSION "PASS: SW-221 container type boundary"
            FAIL_REGULAR_EXPRESSION "FAIL:|Unhandled exception|LLVM module verification failed|fatal signal")
        add_test(
            NAME sw221_container_type_boundary_aot_o2_smoke
            COMMAND sh -c
                "'$<TARGET_FILE:eshkol-run>' -O2 '${CMAKE_CURRENT_SOURCE_DIR}/tests/error_handling/sw221_container_type_boundary_test.esk' -o '${CMAKE_CURRENT_BINARY_DIR}/sw221_container_type_boundary_o2' && '${CMAKE_CURRENT_BINARY_DIR}/sw221_container_type_boundary_o2'")
        set_tests_properties(sw221_container_type_boundary_aot_o2_smoke PROPERTIES
            TIMEOUT 180
            PASS_REGULAR_EXPRESSION "PASS: SW-221 container type boundary"
            FAIL_REGULAR_EXPRESSION "FAIL:|Unhandled exception|LLVM module verification failed|fatal signal")
        add_test(
            NAME sw221_container_type_boundary_vm_src_smoke
            COMMAND sh -c
                "cd '${CMAKE_CURRENT_SOURCE_DIR}' && '$<TARGET_FILE:eshkol-vm-standalone-test>' tests/error_handling/sw221_container_type_boundary_test.esk")
        set_tests_properties(sw221_container_type_boundary_vm_src_smoke PROPERTIES
            TIMEOUT 180
            ENVIRONMENT "ESHKOL_VM_NO_DISASM=1"
            PASS_REGULAR_EXPRESSION "PASS: SW-221 container type boundary"
            FAIL_REGULAR_EXPRESSION "FAIL:|ERROR: VM terminated|fatal runtime error")
    endif()

    # SW-223: R7RS number syntax, complex numbers included, is one grammar
    # (inc/eshkol/core/number_syntax.h) for source literals, read and
    # string->number, on native JIT, AOT and the bytecode VM.
    if(TARGET eshkol-run AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/complex/sw223_number_syntax_test.esk")
        add_test(
            NAME sw223_number_syntax_jit_smoke
            COMMAND $<TARGET_FILE:eshkol-run> -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/complex/sw223_number_syntax_test.esk")
        add_test(
            NAME sw223_number_syntax_aot_o0_smoke
            COMMAND sh -c
                "'$<TARGET_FILE:eshkol-run>' -O0 '${CMAKE_CURRENT_SOURCE_DIR}/tests/complex/sw223_number_syntax_test.esk' -o '${CMAKE_CURRENT_BINARY_DIR}/sw223_number_syntax_o0' && '${CMAKE_CURRENT_BINARY_DIR}/sw223_number_syntax_o0'")
        add_test(
            NAME sw223_number_syntax_aot_o2_smoke
            COMMAND sh -c
                "'$<TARGET_FILE:eshkol-run>' -O2 '${CMAKE_CURRENT_SOURCE_DIR}/tests/complex/sw223_number_syntax_test.esk' -o '${CMAKE_CURRENT_BINARY_DIR}/sw223_number_syntax_o2' && '${CMAKE_CURRENT_BINARY_DIR}/sw223_number_syntax_o2'")
        set_tests_properties(sw223_number_syntax_jit_smoke sw223_number_syntax_aot_o0_smoke
                             sw223_number_syntax_aot_o2_smoke PROPERTIES
            TIMEOUT 180
            PASS_REGULAR_EXPRESSION "PASS: SW-223 number syntax"
            FAIL_REGULAR_EXPRESSION "FAIL:|Unhandled exception|LLVM module verification failed|fatal signal")
        add_test(
            NAME sw223_number_syntax_vm_src_smoke
            COMMAND sh -c
                "cd '${CMAKE_CURRENT_SOURCE_DIR}' && '$<TARGET_FILE:eshkol-vm-standalone-test>' tests/complex/sw223_number_syntax_test.esk")
        set_tests_properties(sw223_number_syntax_vm_src_smoke PROPERTIES
            TIMEOUT 180
            ENVIRONMENT "ESHKOL_VM_NO_DISASM=1"
            PASS_REGULAR_EXPRESSION "PASS: SW-223 number syntax"
            FAIL_REGULAR_EXPRESSION "FAIL:|ERROR: VM terminated|fatal runtime error")
    endif()

    # Finite inexact real external forms must retain their exactness on readback.
    if(TARGET eshkol-run AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/numeric/inexact_roundtrip_test.esk")
        add_test(
            NAME inexact_roundtrip_jit_smoke
            COMMAND $<TARGET_FILE:eshkol-run> -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/numeric/inexact_roundtrip_test.esk")
        set_tests_properties(inexact_roundtrip_jit_smoke PROPERTIES
            TIMEOUT 180
            PASS_REGULAR_EXPRESSION "PASS: positive zero retains inexactness"
            FAIL_REGULAR_EXPRESSION "FAIL:|Unhandled exception|fatal signal")
        set_tests_properties(inexact_roundtrip_jit_smoke PROPERTIES
            ENVIRONMENT "${STDLIB_CODEGEN_ENV};ESHKOL_LIB_DIR=${CMAKE_CURRENT_BINARY_DIR};ESHKOL_JIT_CACHE=0"
            FIXTURES_REQUIRED exact_foundations_local_stdlib
            PASS_REGULAR_EXPRESSION "PASS: inexact_roundtrip_test 10/10")
        add_test(NAME inexact_roundtrip_aot
            COMMAND ${CMAKE_COMMAND}
                "-DESHKOL_RUN=$<TARGET_FILE:eshkol-run>"
                "-DESHKOL_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/tests/numeric/inexact_roundtrip_test.esk"
                "-DESHKOL_BINARY=${CMAKE_CURRENT_BINARY_DIR}/inexact_roundtrip_aot${CMAKE_EXECUTABLE_SUFFIX}"
                "-DESHKOL_LINK_DIR=${CMAKE_CURRENT_BINARY_DIR}"
                -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_stdlib_aot.cmake")
        set_tests_properties(inexact_roundtrip_aot PROPERTIES
            TIMEOUT 180 FIXTURES_REQUIRED exact_foundations_local_stdlib
            ENVIRONMENT "${STDLIB_CODEGEN_ENV};ESHKOL_LIB_DIR=${CMAKE_CURRENT_BINARY_DIR};ESHKOL_JIT_CACHE=0"
            PASS_REGULAR_EXPRESSION "PASS: inexact_roundtrip_test 10/10"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
        if(TARGET eshkol-vm-standalone-test)
            add_test(
                NAME inexact_roundtrip_vm_src_smoke
                COMMAND sh -c
                    "cd '${CMAKE_CURRENT_SOURCE_DIR}' && '$<TARGET_FILE:eshkol-vm-standalone-test>' tests/numeric/inexact_roundtrip_test.esk")
            set_tests_properties(inexact_roundtrip_vm_src_smoke PROPERTIES
                TIMEOUT 180
                ENVIRONMENT "ESHKOL_VM_NO_DISASM=1"
                PASS_REGULAR_EXPRESSION "PASS: inexact_roundtrip_test 10/10"
                FAIL_REGULAR_EXPRESSION "FAIL:|ERROR: VM terminated|fatal runtime error")
        endif()
    endif()

    # A caught condition writes nothing to stderr (native JIT, AOT and VM):
    # each wrapper fails when the program's stderr, less the tools' own
    # banner lines, is not empty.
    if(TARGET eshkol-run AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/error_handling/caught_condition_silent_test.esk")
        set(_esh_silent_filter "grep -v -e '^\\[REPL\\]' -e '^=== ' -e '^\\[ESKB\\]'")
        add_test(NAME caught_condition_silent_jit
            COMMAND sh -c "err=$('$<TARGET_FILE:eshkol-run>' -r '${CMAKE_CURRENT_SOURCE_DIR}/tests/error_handling/caught_condition_silent_test.esk' 2>&1 >/dev/null | ${_esh_silent_filter}); '$<TARGET_FILE:eshkol-run>' -r '${CMAKE_CURRENT_SOURCE_DIR}/tests/error_handling/caught_condition_silent_test.esk' 2>/dev/null; if [ -n \"$err\" ]; then echo \"FAIL: stderr: $err\"; fi")
        add_test(NAME caught_condition_silent_aot_o0
            COMMAND sh -c "'$<TARGET_FILE:eshkol-run>' -O0 '${CMAKE_CURRENT_SOURCE_DIR}/tests/error_handling/caught_condition_silent_test.esk' -o '${CMAKE_CURRENT_BINARY_DIR}/caught_condition_silent_o0' >/dev/null 2>&1 && err=$('${CMAKE_CURRENT_BINARY_DIR}/caught_condition_silent_o0' 2>&1 >/dev/null); '${CMAKE_CURRENT_BINARY_DIR}/caught_condition_silent_o0' 2>/dev/null; if [ -n \"$err\" ]; then echo \"FAIL: stderr: $err\"; fi")
        add_test(NAME caught_condition_silent_vm
            COMMAND sh -c "err=$(ESHKOL_VM_NO_DISASM=1 '$<TARGET_FILE:eshkol-vm-standalone-test>' '${CMAKE_CURRENT_SOURCE_DIR}/tests/error_handling/caught_condition_silent_test.esk' 2>&1 >/dev/null | ${_esh_silent_filter}); ESHKOL_VM_NO_DISASM=1 '$<TARGET_FILE:eshkol-vm-standalone-test>' '${CMAKE_CURRENT_SOURCE_DIR}/tests/error_handling/caught_condition_silent_test.esk' 2>/dev/null; if [ -n \"$err\" ]; then echo \"FAIL: stderr: $err\"; fi")
        set_tests_properties(caught_condition_silent_jit caught_condition_silent_aot_o0
                             caught_condition_silent_vm PROPERTIES
            TIMEOUT 180
            PASS_REGULAR_EXPRESSION "PASS: caught conditions are silent"
            FAIL_REGULAR_EXPRESSION "FAIL:|Unhandled exception|fatal signal|ERROR: VM terminated")
    endif()

    # SW-244: a top-level begin splices its definitions (R7RS 5.1); AOT axes.
    if(TARGET eshkol-run AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/bindings/toplevel_begin_splice_test.esk")
        foreach(_splice_opt O0 O2)
            add_test(NAME toplevel_begin_splice_aot_${_splice_opt}
                COMMAND sh -c "'$<TARGET_FILE:eshkol-run>' -${_splice_opt} '${CMAKE_CURRENT_SOURCE_DIR}/tests/bindings/toplevel_begin_splice_test.esk' -o '${CMAKE_CURRENT_BINARY_DIR}/toplevel_begin_splice_${_splice_opt}' && '${CMAKE_CURRENT_BINARY_DIR}/toplevel_begin_splice_${_splice_opt}'")
            set_tests_properties(toplevel_begin_splice_aot_${_splice_opt} PROPERTIES
                TIMEOUT 180
                PASS_REGULAR_EXPRESSION "PASS: top-level begin splice"
                FAIL_REGULAR_EXPRESSION "FAIL:|Unhandled exception|error:|fatal signal")
        endforeach()
    endif()

    # Continuation region-pin budget boundary: native JIT/AOT and the
    # standalone VM must reject a capture once the bounded cumulative pin
    # budget is reached, while the ordinary continuation fixtures retain
    # their shared-mutable-location semantics.
    if(TARGET eshkol-run AND
       EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/memory/continuation_pin_budget_boundary_test.sh")
        add_test(
            NAME continuation_pin_budget_boundary
            COMMAND bash
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/memory/continuation_pin_budget_boundary_test.sh"
        )
        set_tests_properties(continuation_pin_budget_boundary PROPERTIES
            TIMEOUT 600
            ENVIRONMENT "BUILD_DIR=${CMAKE_CURRENT_BINARY_DIR}"
            PASS_REGULAR_EXPRESSION "continuation_pin_budget_boundary_test.sh: PASS"
            FAIL_REGULAR_EXPRESSION "FAILED|FAIL:")
    endif()

    # The continuation transcript gate must fail closed when expected or
    # actual normalization fails; empty command-substitution output must
    # never compare equal and report a false pass.
    if(UNIX AND EXISTS
       "${CMAKE_CURRENT_SOURCE_DIR}/tests/continuations/normalizer_failure_test.sh")
        add_test(
            NAME continuation_normalizer_failure
            COMMAND bash
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/continuations/normalizer_failure_test.sh"
        )
        set_tests_properties(continuation_normalizer_failure PROPERTIES
            TIMEOUT 60
            PASS_REGULAR_EXPRESSION "normalizer_failure_test.sh: PASS"
            FAIL_REGULAR_EXPRESSION "unexpectedly passed|false PASSED")
    endif()

    # SW-113: the seeded drand48-compatible generator is one runtime contract,
    # so a fixed seed must produce identical scalar and tensor-random sequences
    # through native JIT, native AOT, and the bytecode VM. The test script also
    # covers reseeding, negative seeds, low-32-bit seed truncation, and the
    # filed reproducer in tests/vm_parity/corpus/58_rng_seed_parity.esk.
    if(TARGET eshkol-run AND
       EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/rng/seed_parity_test.sh")
        add_test(NAME rng_automatic_seed_cross_engine
            COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tests/rng/automatic_stream.py"
                $<TARGET_FILE:eshkol-run> $<TARGET_FILE:eshkol-vm-standalone-test>
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/rng/automatic_stream.esk")
        set_tests_properties(rng_automatic_seed_cross_engine PROPERTIES TIMEOUT 300)
        add_test(
            NAME rng_seed_parity_cross_engine
            COMMAND bash
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/rng/seed_parity_test.sh"
                    "$<TARGET_FILE:eshkol-run>"
                    "$<TARGET_FILE:eshkol-vm-standalone-test>"
                    "${CMAKE_CURRENT_SOURCE_DIR}"
        )
        set_tests_properties(rng_seed_parity_cross_engine PROPERTIES
            TIMEOUT 300
            PASS_REGULAR_EXPRESSION "PASS: SW-113 seeded PRNG sequence agrees across JIT, AOT, and VM"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    endif()

    if(TARGET eshkol-run AND EXISTS
       "${CMAKE_CURRENT_SOURCE_DIR}/tests/vm_parity/corpus/551_tensor_transformer_dual.esk")
        add_test(
            NAME issue_551_tensor_transformer_dual_vm_smoke
            COMMAND $<TARGET_FILE:eshkol-vm-standalone-test>
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/vm_parity/corpus/551_tensor_transformer_dual.esk"
        )
        set_tests_properties(issue_551_tensor_transformer_dual_vm_smoke
            PROPERTIES
                TIMEOUT 300
                PASS_REGULAR_EXPRESSION "PASS: issue_551_tensor_transformer_dual"
                FAIL_REGULAR_EXPRESSION "ERROR:|FAIL:|fatal signal")
    endif()

    # SW-113: the seeded drand48-compatible generator is one runtime contract,
    # so a fixed seed must produce identical scalar and tensor-random sequences
    # through native JIT, native AOT, and the bytecode VM. The test script also
    # covers reseeding, negative seeds, low-32-bit seed truncation, and the
    # filed reproducer in tests/vm_parity/corpus/58_rng_seed_parity.esk.

    # SW-46 gate: the bytecode VM's divergence and curl are EXACT, and cost zero
    # finite-difference evaluations. Both used to compute a central difference at
    # h = 1e-7, so `curl` of a gradient field — whose curl vanishes identically —
    # returned #(1.1102230246251565e-09 -3.3306690738754696e-09 0) with no
    # diagnostic and exit 0. The parity differential could not see it (op:CURL is
    # a `gap` row, so the two engines are never compared) and native curl crashes
    # on the same field (LE-12), so this gate compares against MATHEMATICS: every
    # field it uses has an exactly representable curl and divergence, and the
    # assertions are equality rather than tolerance. A tolerance is what let the
    # defect live.
    if(TARGET eshkol-run AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/ad_vm_exactness_gate.sh")
        add_test(NAME ad_vm_exactness_gate
            COMMAND bash
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/ad_vm_exactness_gate.sh"
                "$<TARGET_FILE:eshkol-run>"
                "$<TARGET_FILE:eshkol-vm-standalone-test>"
                "${CMAKE_CURRENT_BINARY_DIR}/ad-vm-exactness-gate")
        set_tests_properties(ad_vm_exactness_gate PROPERTIES
            TIMEOUT 300
            PASS_REGULAR_EXPRESSION "PASS: VM divergence and curl are exact"
            FAIL_REGULAR_EXPRESSION "FAIL:")
    endif()

    # ─────────────────────────────────────────────────────────────────────
    # SW-49: VM prelude bytecode cache generator + staleness gate.
    #
    # lib/backend/vm_prelude_cache.c generates lib/backend/vm_prelude_cache.h
    # (the WASM REPL's precompiled prelude — its only consumer, since it is
    # only #included where ESHKOL_VM_NO_DISASM is a MACRO, in
    # lib/backend/vm_wasm_repl.c). It does `#include "eshkol_vm.c"` under
    # ESHKOL_VM_LIBRARY_MODE so it can reach compile_expr/chunk_emit/
    # parse_sexp/emit_builtin_preamble — parser and compiler internals that
    # are `static` inside that one translation unit — which means this
    # target, exactly like eshkol-vm-standalone-test just above, compiles a
    # SECOND copy of eshkol_vm.c's externs (eshkol_vm_run, eshkol_vm_load_
    # chunk, ...) alongside the one already sealed into eshkol-static's
    # eshkol-vm-unity-obj member. That is not a link error: static-archive
    # members are pulled in lazily, only to resolve symbols the linker still
    # has undefined, so the archive's copy is simply never touched. It WOULD
    # be a link error against raw $<TARGET_OBJECTS:eshkol-vm-unity-obj> (objects
    # are never lazy) — which is exactly why this links against the
    # `eshkol-static` archive target, the same way eshkol-vm-standalone-test
    # does, and not against a hand-assembled object/library list.
    #
    # The recipe this replaces (recorded as a shell comment in
    # lib/backend/vm_prelude_source.h) is not CMake-driven, so it cannot
    # track what eshkol-runtime/eshkol-static actually need to link — a
    # BLAS/GPU/quantum/tensorcore configuration change silently invalidates
    # a hand-copied framework list. This target inherits the real, current
    # link requirements the normal way instead.
    add_executable(eshkol-vm-prelude-cache-gen lib/backend/vm_prelude_cache.c)
    target_compile_definitions(eshkol-vm-prelude-cache-gen PRIVATE
        GENERATE_PRELUDE_CACHE
        ESHKOL_VM_BUILDING_STDLIB_CACHE
        ESHKOL_VM_STDLIB_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
    target_include_directories(eshkol-vm-prelude-cache-gen PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/inc
        ${CMAKE_CURRENT_SOURCE_DIR}/lib
        ${CMAKE_CURRENT_BINARY_DIR}/generated)
    eshkol_apply_vm_limit_definitions(eshkol-vm-prelude-cache-gen)
    if(LLVM_LIBRARY_DIRS)
        target_link_directories(eshkol-vm-prelude-cache-gen PRIVATE ${LLVM_LIBRARY_DIRS})
    endif()
    target_link_libraries(eshkol-vm-prelude-cache-gen PRIVATE
        eshkol-static
        ${ESHKOL_EXTRA_LINK_LIBS}
        ${LLVM_LIBS_LIST}
        ${LLVM_SYSTEM_LIBS_LIST}
    )

    # `cmake --build <dir> --target regenerate_vm_prelude_cache` runs the
    # generator and overwrites the committed header in place — the one
    # command the SW-49 close_condition asked the recipe to boil down to.
    # Routed through the same script the ctest gate below uses (rather than
    # a raw `>` redirect, which a CMake COMMAND cannot do without an
    # explicit shell) so there is exactly one place that knows how to turn
    # the generator's stdout into the committed header.
    add_custom_target(regenerate_vm_prelude_cache
        COMMAND "${CMAKE_CURRENT_SOURCE_DIR}/scripts/regenerate_vm_prelude_cache.sh"
                --gen-exe "$<TARGET_FILE:eshkol-vm-prelude-cache-gen>"
        DEPENDS eshkol-vm-prelude-cache-gen
        COMMENT "Regenerating lib/backend/vm_prelude_cache.h from the current VM sources"
        VERBATIM)

    # The staleness gate itself: run the generator and diff its output
    # against the committed header, byte for byte. Kept as its own ctest
    # (rather than only the build-free BUILTINS[]-name subset check in
    # scripts/check_vm_prelude_cache_builtins.py) because this is the only
    # check that also catches a stale bytecode BODY behind an unchanged name
    # list — a compiler change that recompiles an existing builtin
    # differently without adding or removing one.
    add_test(NAME vm_prelude_cache_is_current
        COMMAND "${CMAKE_CURRENT_SOURCE_DIR}/scripts/regenerate_vm_prelude_cache.sh"
            --check
            --gen-exe "$<TARGET_FILE:eshkol-vm-prelude-cache-gen>")
    set_tests_properties(vm_prelude_cache_is_current PROPERTIES
        TIMEOUT 120
        PASS_REGULAR_EXPRESSION "PASS: committed vm_prelude_cache\\.h matches the generator"
        FAIL_REGULAR_EXPRESSION "FAIL:")
    # SW-85 / BI-30(d): exact scalar-point derivative, gradient, derivative-n
    # and taylor must be exercised by the VM itself. The divergence/curl gate
    # above does not cover this carrier because it intentionally tests a
    # different VM AD surface.
    if(TARGET eshkol-vm-standalone-test AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/vm/vm_exact_ad_test.esk")
        add_test(NAME vm_exact_ad_runtime_smoke
            COMMAND $<TARGET_FILE:eshkol-vm-standalone-test>
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/vm/vm_exact_ad_test.esk")
        set_tests_properties(vm_exact_ad_runtime_smoke PROPERTIES
            TIMEOUT 300
            PASS_REGULAR_EXPRESSION "PASS: exact AD at exact points"
            FAIL_REGULAR_EXPRESSION "FAIL:|ERROR: VM terminated")
    endif()
    if(TARGET eshkol-vm-standalone-test AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/exact_taylor_test.esk")
        add_test(
            NAME exact_taylor_vm_runtime_smoke
            COMMAND $<TARGET_FILE:eshkol-vm-standalone-test>
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/exact_taylor_test.esk"
        )
        set_tests_properties(exact_taylor_vm_runtime_smoke
            PROPERTIES
                TIMEOUT 600
                ENVIRONMENT "ESHKOL_VM_NO_DISASM=1;ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib"
                PASS_REGULAR_EXPRESSION "PASS: exact-coefficient Taylor tier"
                FAIL_REGULAR_EXPRESSION "FAIL:|ERROR: VM terminated|fatal signal")
    endif()

    if(TARGET eshkol-vm-standalone-test AND
       EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/nested_carrier_orderings_test.esk")
        add_test(
            NAME nested_carrier_orderings_vm_smoke
            COMMAND $<TARGET_FILE:eshkol-vm-standalone-test>
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/nested_carrier_orderings_test.esk"
        )
        set_tests_properties(nested_carrier_orderings_vm_smoke PROPERTIES
            TIMEOUT 600
            ENVIRONMENT "ESHKOL_VM_NO_DISASM=1;ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib"
            PASS_REGULAR_EXPRESSION "PASS: nested carrier orderings 6/6"
            FAIL_REGULAR_EXPRESSION "FAIL:|ERROR: VM terminated|fatal signal")
    endif()

    if(TARGET eshkol-vm-standalone-test AND
       EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/ad_epoch_projection_test.esk")
        add_test(
            NAME ad_epoch_projection_vm_smoke
            COMMAND $<TARGET_FILE:eshkol-vm-standalone-test>
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/ad_epoch_projection_test.esk"
        )
        set_tests_properties(ad_epoch_projection_vm_smoke PROPERTIES
            TIMEOUT 600
            ENVIRONMENT "ESHKOL_VM_NO_DISASM=1;ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib"
            PASS_REGULAR_EXPRESSION "PASS: AD epoch projection 6/6"
            FAIL_REGULAR_EXPRESSION "FAIL:|ERROR: VM terminated|fatal signal")
    endif()

    if(TARGET eshkol-vm-standalone-test AND
       EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/exact_remaining_compositions_test.esk")
        add_test(
            NAME exact_remaining_compositions_vm_smoke
            COMMAND $<TARGET_FILE:eshkol-vm-standalone-test>
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/exact_remaining_compositions_test.esk"
        )
        set_tests_properties(exact_remaining_compositions_vm_smoke PROPERTIES
            TIMEOUT 600
            ENVIRONMENT "ESHKOL_VM_NO_DISASM=1;ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib"
            PASS_REGULAR_EXPRESSION "PASS: exact remaining compositions 5/5"
            FAIL_REGULAR_EXPRESSION "FAIL:|ERROR: VM terminated|fatal signal")
    endif()

    # R7RS-small 5.6.1 same-unit library resolution, on the VM.  The VM
    # compiler has its own reader and its own module machinery, so the native
    # front end being fixed proves nothing here: `define-library`, `import`
    # and `export` were not forms it knew at all, and the file compiled to
    # bytecode that called an unbound name.  Both VM routes are gated — source
    # execution here, and the --emit-eskb route through the vm-parity corpus.
    add_test(
        NAME define_library_same_unit_vm_smoke
        COMMAND sh -c
            "cd '${CMAKE_CURRENT_SOURCE_DIR}' && '$<TARGET_FILE:eshkol-vm-standalone-test>' tests/modules/r7rs_define_library_same_unit_test.esk"
    )
    set_tests_properties(define_library_same_unit_vm_smoke
        PROPERTIES
            TIMEOUT 300
            ENVIRONMENT "ESHKOL_VM_NO_DISASM=1"
            PASS_REGULAR_EXPRESSION "PASS: r7rs define-library same-unit import"
            FAIL_REGULAR_EXPRESSION "FAIL:|undefined variable|fatal runtime error")

    # LE-01, VM side.  The VM reaches builtins through a native dispatch table,
    # so a builtin is a value there by construction and this defect class does
    # not exist on this engine.  Pin that, so the property is a tested fact
    # rather than an assumption about an implementation that may change.
    add_test(
        NAME first_class_builtins_vm_smoke
        COMMAND sh -c
            "cd '${CMAKE_CURRENT_SOURCE_DIR}' && '$<TARGET_FILE:eshkol-vm-standalone-test>' tests/integration/first_class_builtins_vm_test.esk"
    )
    set_tests_properties(first_class_builtins_vm_smoke
        PROPERTIES
            TIMEOUT 300
            ENVIRONMENT "ESHKOL_VM_NO_DISASM=1"
            PASS_REGULAR_EXPRESSION "PASS: first-class builtins on the VM — 0 failures"
            FAIL_REGULAR_EXPRESSION "FAIL:|undefined variable|fatal runtime error")

    # PR-02: the desktop VM establishes the same canonical stdlib namespace
    # before user source as the native compiler. The complete 323-name
    # execution-backed ratchet runs outside CTest; this deterministic fixture
    # keeps representative calls in the ordinary VM test graph.
    add_test(
        NAME vm_stdlib_surface_smoke
        COMMAND sh -c
            "cd '${CMAKE_CURRENT_SOURCE_DIR}' && '$<TARGET_FILE:eshkol-vm-standalone-test>' tests/vm_parity/corpus/stdlib_surface.esk"
    )
    set_tests_properties(vm_stdlib_surface_smoke
        PROPERTIES
            TIMEOUT 300
            ENVIRONMENT "ESHKOL_VM_NO_DISASM=1"
            PASS_REGULAR_EXPRESSION "PASS: VM canonical stdlib surface"
            FAIL_REGULAR_EXPRESSION "FAIL:|undefined variable|fatal runtime error|unhandled native call")
    # MS-05 / SW-167, VM lane: exact_roots_test.esk exercises no VM-missing
    # builtin (unlike exact_expt_test.esk / vector_literal_exactness_test.esk,
    # both native-only for unrelated pre-existing VM gaps -- see their own
    # comments), so it is fully green on the VM and gated here rather than
    # only via the vm-parity corpus differential.
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/exact_roots_test.esk")
        add_test(
            NAME exact_roots_vm_smoke
            COMMAND sh -c
                "cd '${CMAKE_CURRENT_SOURCE_DIR}' && '$<TARGET_FILE:eshkol-vm-standalone-test>' tests/core/exact_roots_test.esk"
        )
        set_tests_properties(exact_roots_vm_smoke
            PROPERTIES
                TIMEOUT 120
                ENVIRONMENT "ESHKOL_VM_NO_DISASM=1"
                PASS_REGULAR_EXPRESSION "Passed:"
                FAIL_REGULAR_EXPRESSION "FAIL:|undefined variable|fatal runtime error")
    endif()

    # SW-38/SW-39: VM builtin families must retain the same value semantics
    # when passed to a higher-order procedure or stored in a binding.
    add_test(
        NAME vm_first_class_builtin_families_smoke
        COMMAND sh -c
            "cd '${CMAKE_CURRENT_SOURCE_DIR}' && '$<TARGET_FILE:eshkol-vm-standalone-test>' tests/integration/vm_first_class_builtin_families_test.esk"
    )
    set_tests_properties(vm_first_class_builtin_families_smoke
        PROPERTIES
            TIMEOUT 300
            ENVIRONMENT "ESHKOL_VM_NO_DISASM=1"
            PASS_REGULAR_EXPRESSION "PASS: VM first-class builtin families"
            FAIL_REGULAR_EXPRESSION "FAIL:|undefined variable|fatal runtime error")

    add_test(
        NAME vm_first_class_builtin_arity_smoke
        COMMAND sh -c
            "cd '${CMAKE_CURRENT_SOURCE_DIR}' && tests/integration/vm_first_class_builtin_arity_test.sh"
    )
    set_tests_properties(vm_first_class_builtin_arity_smoke
        PROPERTIES
            TIMEOUT 300
            ENVIRONMENT "BUILD_DIR=${CMAKE_CURRENT_BINARY_DIR}"
            PASS_REGULAR_EXPRESSION "PASS: first-class builtin arity enforcement"
            FAIL_REGULAR_EXPRESSION "FAIL:")

    add_test(
        NAME vm_load_semantics_smoke
        COMMAND sh -c
            "cd '${CMAKE_CURRENT_SOURCE_DIR}' && '$<TARGET_FILE:eshkol-vm-standalone-test>' tests/integration/vm_load_semantics_test.esk"
    )
    set_tests_properties(vm_load_semantics_smoke
        PROPERTIES
            TIMEOUT 300
            ENVIRONMENT "ESHKOL_VM_NO_DISASM=1"
            PASS_REGULAR_EXPRESSION "PASS: VM load semantics"
            FAIL_REGULAR_EXPRESSION "FAIL:|undefined variable|fatal runtime error")

    # Compound accessors in call position must raise exactly like their plain
    # car/cdr composition when an intermediate value is not a pair. Run the
    # same differential-by-construction family test on both engines.
    add_test(
        NAME compound_accessor_raise_native_smoke
        COMMAND sh -c
            "cd '${CMAKE_CURRENT_SOURCE_DIR}' && '$<TARGET_FILE:eshkol-run>' -r tests/integration/compound_accessor_raise_test.esk -L'${CMAKE_CURRENT_BINARY_DIR}'"
    )
    set_tests_properties(compound_accessor_raise_native_smoke
        PROPERTIES
            TIMEOUT 300
            ENVIRONMENT "ESHKOL_JIT_CACHE=0"
            PASS_REGULAR_EXPRESSION "PASS: compound accessors raise like car/cdr composition"
            FAIL_REGULAR_EXPRESSION "FAIL:|Undefined variable|LLVM module verification failed|fatal signal")

    add_test(
        NAME compound_accessor_raise_vm_smoke
        COMMAND sh -c
            "cd '${CMAKE_CURRENT_SOURCE_DIR}' && '$<TARGET_FILE:eshkol-vm-standalone-test>' tests/integration/compound_accessor_raise_test.esk"
    )
    set_tests_properties(compound_accessor_raise_vm_smoke
        PROPERTIES
            TIMEOUT 300
            ENVIRONMENT "ESHKOL_VM_NO_DISASM=1"
            PASS_REGULAR_EXPRESSION "PASS: compound accessors raise like car/cdr composition"
            FAIL_REGULAR_EXPRESSION "FAIL:|undefined variable|fatal runtime error")

    # SW-27, VM side. The VM's closures carry their rest-arg shape natively, so
    # this defect class does not exist on this engine either. Pinned for the
    # same reason as the builtins case above.
    add_test(
        NAME first_class_variadics_vm_smoke
        COMMAND sh -c
            "cd '${CMAKE_CURRENT_SOURCE_DIR}' && '$<TARGET_FILE:eshkol-vm-standalone-test>' tests/integration/first_class_variadics_vm_test.esk"
    )
    set_tests_properties(first_class_variadics_vm_smoke
        PROPERTIES
            TIMEOUT 300
            ENVIRONMENT "ESHKOL_VM_NO_DISASM=1"
            PASS_REGULAR_EXPRESSION "PASS: first-class variadics on the VM — 0 failures"
            FAIL_REGULAR_EXPRESSION "FAIL:|undefined variable|fatal runtime error")
    # ESH-0070 class on the VM engine: the upvalue search in vm_compiler.c
    # walked the enclosing-scope chain OUTERMOST first, so a nested lambda
    # inside a function whose parameter shadowed a same-named top-level
    # define captured the top-level binding (top-level defines are
    # root-chunk slots). Companion to higher_order_shadowing_{jit,aot}_smoke
    # on the native lanes; the file is held to the VM's verified subset.
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/codegen/higher_order_shadowing_vm_test.esk")
        add_test(
            NAME higher_order_shadowing_vm_smoke
            COMMAND sh -c
                "cd '${CMAKE_CURRENT_SOURCE_DIR}' && '$<TARGET_FILE:eshkol-vm-standalone-test>' tests/codegen/higher_order_shadowing_vm_test.esk"
        )
        set_tests_properties(higher_order_shadowing_vm_smoke
            PROPERTIES
                TIMEOUT 300
                ENVIRONMENT "ESHKOL_VM_NO_DISASM=1"
                PASS_REGULAR_EXPRESSION "PASS: higher-order shadowing \\(vm\\)"
                FAIL_REGULAR_EXPRESSION "FAIL:|TOTAL FAILURES|undefined variable|fatal runtime error")

    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/codegen/runtime_multilist_iteration_test.esk")
        add_test(
            NAME runtime_multilist_iteration_vm_smoke
            COMMAND sh -c
                "cd '${CMAKE_CURRENT_SOURCE_DIR}' && '$<TARGET_FILE:eshkol-vm-standalone-test>' tests/codegen/runtime_multilist_iteration_test.esk"
        )
        set_tests_properties(runtime_multilist_iteration_vm_smoke PROPERTIES
            TIMEOUT 300
            ENVIRONMENT "ESHKOL_VM_NO_DISASM=1"
            PASS_REGULAR_EXPRESSION "SUMMARY:"
            FAIL_REGULAR_EXPRESSION "FAIL:|undefined variable|fatal runtime error")
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/vm_parity/corpus/66_map_closure_33_captures.esk")
        add_test(
            NAME map_closure_33_captures_vm_smoke
            COMMAND sh -c
                "cd '${CMAKE_CURRENT_SOURCE_DIR}' && '$<TARGET_FILE:eshkol-vm-standalone-test>' tests/vm_parity/corpus/66_map_closure_33_captures.esk"
        )
        set_tests_properties(map_closure_33_captures_vm_smoke PROPERTIES
            TIMEOUT 300
            ENVIRONMENT "ESHKOL_VM_NO_DISASM=1"
            PASS_REGULAR_EXPRESSION "\\(562"
            FAIL_REGULAR_EXPRESSION "FAIL:|ERROR:|fatal runtime error")
    endif()
    
    # SW-34: the ENTIRE predicate family first-class, on the VM. `complex?`
    # was a loud compile-time failure natively while the VM bound it fine, so
    # this file runs unchanged on both engines and the two gates below and
    # here are the same assertions on two implementations.
    add_test(
        NAME first_class_predicates_vm_smoke
        COMMAND sh -c
            "cd '${CMAKE_CURRENT_SOURCE_DIR}' && '$<TARGET_FILE:eshkol-vm-standalone-test>' tests/integration/first_class_predicates_test.esk"
    )
    set_tests_properties(first_class_predicates_vm_smoke
        PROPERTIES
            TIMEOUT 300
            ENVIRONMENT "ESHKOL_VM_NO_DISASM=1"
            PASS_REGULAR_EXPRESSION "PASS: first-class predicates — 0 failures"
            FAIL_REGULAR_EXPRESSION "FAIL:|undefined variable|fatal runtime error")
endif()
    # SW-24 isolated shape on the VM engine — the engine the defect lived on
    # ((+ 3 4) with a rebound + emitted OP_ADD and printed 7).
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/codegen/operator_rebinding_test.esk")
        add_test(
            NAME operator_rebinding_vm_smoke
            COMMAND sh -c
                "cd '${CMAKE_CURRENT_SOURCE_DIR}' && '$<TARGET_FILE:eshkol-vm-standalone-test>' tests/codegen/operator_rebinding_test.esk"
        )
        set_tests_properties(operator_rebinding_vm_smoke
            PROPERTIES
                TIMEOUT 300
                ENVIRONMENT "ESHKOL_VM_NO_DISASM=1"
                PASS_REGULAR_EXPRESSION "PASS: operator rebinding shadows builtin dispatch"
                FAIL_REGULAR_EXPRESSION "FAIL:|undefined variable|fatal runtime error")
    endif()

    # SW-155/SW-156/SW-157: the bytecode VM's OWN numeric literal reader
    # (lib/backend/vm_parser.c) and number->string printer (vm_native.c) —
    # separate from the native engine's, which already got a bignum
    # integer literal, a bignum-magnitude `/` rational literal, and
    # number->string of a runtime bignum-backed rational all exact. The
    # test file itself calls (exit 1) on any failed check, so a regression
    # fails this test on exit status alone as well as on the FAIL_REGULAR_
    # EXPRESSION below.
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/vm/bignum_rational_literals_test.esk")
        add_test(
            NAME bignum_rational_literals_vm_smoke
            COMMAND sh -c
                "cd '${CMAKE_CURRENT_SOURCE_DIR}' && '$<TARGET_FILE:eshkol-vm-standalone-test>' tests/vm/bignum_rational_literals_test.esk"
        )
        set_tests_properties(bignum_rational_literals_vm_smoke
            PROPERTIES
                TIMEOUT 300
                ENVIRONMENT "ESHKOL_VM_NO_DISASM=1"
                PASS_REGULAR_EXPRESSION "SUMMARY:"
                FAIL_REGULAR_EXPRESSION "FAIL:|undefined variable|fatal runtime error")
    endif()

    # SW-179 / ADR-0016, VM half: vector-set! on a tensor operand and both
    # tensor-set! forms obtain the slot's double from vm_tensor_slot_value().
    # A real number of any exactness converts (vector-set! used to store 0 for
    # an exact rational); a value with no real-number representation raises
    # instead of being stored as 0.
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/vm/tensor_slot_store_test.esk")
        add_test(
            NAME tensor_slot_store_vm_smoke
            COMMAND sh -c
                "cd '${CMAKE_CURRENT_SOURCE_DIR}' && '$<TARGET_FILE:eshkol-vm-standalone-test>' tests/vm/tensor_slot_store_test.esk"
        )
        set_tests_properties(tensor_slot_store_vm_smoke
            PROPERTIES
                TIMEOUT 300
                ENVIRONMENT "ESHKOL_VM_NO_DISASM=1"
                PASS_REGULAR_EXPRESSION "Failed: 0"
                FAIL_REGULAR_EXPRESSION "FAIL:|undefined variable|fatal runtime error")
    endif()

    # SW-168: compile_quote()'s missing case for the VM parser's OWN
    # rational-literal desugar (`(exact-rational num denom)`, generated for
    # `1/3` syntax — a different name than native's `make-rational`) and
    # compile_quasiquote()'s numeric-atom arm ignoring the is_bignum flag.
    # Both are VM-only (lib/backend/vm_parser.c / vm_compiler.c); native
    # already got the equivalent case right via SW-163 (#645). The test file
    # itself calls (exit 1) on any failed check, so a regression fails this
    # test on exit status alone as well as on the FAIL_REGULAR_EXPRESSION
    # below.
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/vm/quote_exact_literals_test.esk")
        add_test(
            NAME quote_exact_literals_vm_smoke
            COMMAND sh -c
                "cd '${CMAKE_CURRENT_SOURCE_DIR}' && '$<TARGET_FILE:eshkol-vm-standalone-test>' tests/vm/quote_exact_literals_test.esk"
        )
        set_tests_properties(quote_exact_literals_vm_smoke
            PROPERTIES
                TIMEOUT 300
                ENVIRONMENT "ESHKOL_VM_NO_DISASM=1"
                PASS_REGULAR_EXPRESSION "SUMMARY:"
                FAIL_REGULAR_EXPRESSION "FAIL:|undefined variable|fatal runtime error")
    endif()
endif()

if(ESHKOL_GPU_BACKEND STREQUAL "CUDA")
    # The Windows CUDA CI configuration deliberately disables the broad test
    # suite, but these three device-independent contracts remain mandatory.
    # Build only their executable/fake-library prerequisites for the selected
    # configuration; the non-Windows VM runner is part of the contract too.
    add_custom_target(cuda_runtime_contracts
        DEPENDS
            eshkol-run
            cuda_runtime_link_args_test
            cublas_lazy_loader_test
            cublas_fake_complete
            cublas_fake_incomplete
            cublas_fake_wrong_major
            cublas_fake_property_failure
            cublas_fake_create_failure
            cublas_fake_stream_failure)
    if(NOT WIN32)
        add_dependencies(cuda_runtime_contracts eshkol-vm-standalone-test)
    endif()
endif()

