# program exits nonzero on any failed check and the CTest entries pin the
# verdict line in JIT and AOT.
if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run)
    set(ESHKOL_AI_WITNESS_EXAMPLES
        alphatensor_rank47_gf2           mathematics_alphatensor_gf2
        alphatensor_rank23_gf2           mathematics_alphatensor_3x3_gf2
        funsearch_cap_set_512            mathematics_funsearch_cap_set
        jacobian_counterexample_fibers   mathematics_jacobian_counterexample)
    list(LENGTH ESHKOL_AI_WITNESS_EXAMPLES _aiw_len)
    math(EXPR _aiw_last "${_aiw_len} - 1")
    foreach(_aiw_i RANGE 0 ${_aiw_last} 2)
        math(EXPR _aiw_j "${_aiw_i} + 1")
        list(GET ESHKOL_AI_WITNESS_EXAMPLES ${_aiw_i} _aiw_name)
        list(GET ESHKOL_AI_WITNESS_EXAMPLES ${_aiw_j} _aiw_file)
        set(_aiw_src "${CMAKE_CURRENT_SOURCE_DIR}/examples/${_aiw_file}.esk")
        if(EXISTS "${_aiw_src}")
            add_test(NAME ${_aiw_name}_jit
                COMMAND $<TARGET_FILE:eshkol-run> -r "${_aiw_src}")
            set_tests_properties(${_aiw_name}_jit PROPERTIES
                TIMEOUT 240
                ENVIRONMENT "ESHKOL_JIT_CACHE_DIR=${CMAKE_CURRENT_BINARY_DIR}/ai-witness-jit-cache"
                PASS_REGULAR_EXPRESSION "RESULT: ALL PASS"
                FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAILURES DETECTED|LLVM module verification failed|fatal signal")
            add_test(NAME ${_aiw_name}_aot
                COMMAND sh -c
                    "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/${_aiw_name}_aot' '${_aiw_src}' && '${CMAKE_CURRENT_BINARY_DIR}/${_aiw_name}_aot'")
            set_tests_properties(${_aiw_name}_aot PROPERTIES
                TIMEOUT 300
                ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib"
                PASS_REGULAR_EXPRESSION "RESULT: ALL PASS"
                FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAILURES DETECTED|LLVM module verification failed|fatal signal")
        endif()
    endforeach()
endif()

# Mathematics acceptance tests (tests/math_acceptance/README.md).
#
# Each entry states what a mathematics example needs from the compiler and
# cannot get today, against an open ledger entry. WILL_FAIL keeps the suite
# green while the entry is open; when the fix lands the inversion fails and
# the WILL_FAIL line is removed in the change that closes the entry.
if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run)
    set(ESHKOL_MATH_ACCEPTANCE
        math_acceptance_exact_rational_memory   exact_rational_memory_test
        math_acceptance_nested_ad_exactness     nested_ad_exactness_test
        math_acceptance_exact_tensor_and_sqrt   exact_tensor_and_sqrt_test
        math_acceptance_nursery_cond_test_shape nursery_cond_test_shape_test
        math_acceptance_le17_chains_in_closure  le17_chains_in_closure_test
        math_acceptance_shadowed_named_let_scope shadowed_named_let_scope_test)
    list(LENGTH ESHKOL_MATH_ACCEPTANCE _ma_len)
    math(EXPR _ma_last "${_ma_len} - 1")
    foreach(_ma_i RANGE 0 ${_ma_last} 2)
        math(EXPR _ma_j "${_ma_i} + 1")
        list(GET ESHKOL_MATH_ACCEPTANCE ${_ma_i} _ma_name)
        list(GET ESHKOL_MATH_ACCEPTANCE ${_ma_j} _ma_file)
        set(_ma_src "${CMAKE_CURRENT_SOURCE_DIR}/tests/math_acceptance/${_ma_file}.esk")
        if(EXISTS "${_ma_src}")
            add_test(NAME ${_ma_name}
                COMMAND $<TARGET_FILE:eshkol-run> -r "${_ma_src}")
            set_tests_properties(${_ma_name} PROPERTIES
                TIMEOUT 120
                ENVIRONMENT "ESHKOL_JIT_CACHE_DIR=${CMAKE_CURRENT_BINARY_DIR}/math-acceptance-jit-cache"
                PASS_REGULAR_EXPRESSION "RESULT: ALL PASS"
                FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAILURES DETECTED|Heap limit exceeded|fatal signal")
            # The inversion is per entry, not per suite. One of the six
            # entries closed on the candidate between this suite being
            # written and it being merged here: the shadowed named-let
            # parameter scope, whose program now compiles, prints 176 and
            # reports RESULT: ALL PASS with nothing matching the failure
            # regex. Measured, not assumed -- run under -r against both this
            # build and the candidate's own build before the line was
            # dropped. The other five are still inverted; see
            # tests/math_acceptance/README.md for the measured state of each,
            # including the two whose arithmetic checks now pass but which
            # still emit the heap-limit diagnostic the entry is about.
            # 2026-09-11: two more closed with the exact-tower wave (SW-164,
            # SW-165: exact-rational temporaries are reclaimed like integers
            # and the heap limit is a fail-closed contract): both programs
            # now print RESULT: ALL PASS with no heap-limit diagnostic, on
            # the integrated build, measured the same way.
            if(NOT _ma_name STREQUAL "math_acceptance_shadowed_named_let_scope"
               AND NOT _ma_name STREQUAL "math_acceptance_exact_rational_memory"
               AND NOT _ma_name STREQUAL "math_acceptance_nursery_cond_test_shape")
                set_tests_properties(${_ma_name} PROPERTIES WILL_FAIL TRUE)
            endif()
        endif()
    endforeach()
endif()

if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run)
    # `(tensor ...)` builds an f64 tensor from integer literals: each element is
    # converted once at construction and prints as the inexact number it is,
    # with its decimal point.
    add_test(
        NAME tensor_integer_vector_literal_runtime_smoke
        COMMAND $<TARGET_FILE:eshkol-run> -e "(display (tensor 1 2 3))"
    )
    set_tests_properties(tensor_integer_vector_literal_runtime_smoke
        PROPERTIES PASS_REGULAR_EXPRESSION "#\\(1\\.0 2\\.0 3\\.0\\)")
    add_test(
        NAME tensor_integer_shaped_literal_runtime_smoke
        COMMAND $<TARGET_FILE:eshkol-run> -e "(display (tensor 2 2 1 2 3 4))"
    )
    set_tests_properties(tensor_integer_shaped_literal_runtime_smoke
        PROPERTIES PASS_REGULAR_EXPRESSION "#\\(\\(1\\.0 2\\.0\\) \\(3\\.0 4\\.0\\)\\)")
    # #309 regression guard: a matmul result read via tensor-ref/tensor-data
    # from INSIDE a defined function (captured global, argument, in-function
    # matmul, nested define, closure, with-region escape, and a large
    # GPU/BLAS-dispatched matmul) must return the SAME values as a top-level
    # read — never zeros. Verified on both -r (JIT) and AOT.
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/tensor/matmul_read_in_define_test.esk")
        add_test(
            NAME matmul_read_in_define_jit_smoke
            COMMAND $<TARGET_FILE:eshkol-run> -r
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/tensor/matmul_read_in_define_test.esk"
        )
        set_tests_properties(matmul_read_in_define_jit_smoke PROPERTIES
            TIMEOUT 120
            PASS_REGULAR_EXPRESSION "PASS: matmul tensor reads inside defined functions match top-level"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
        add_test(
            NAME matmul_read_in_define_aot_smoke
            COMMAND sh -c
                "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/matmul_read_in_define_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/tensor/matmul_read_in_define_test.esk' && '${CMAKE_CURRENT_BINARY_DIR}/matmul_read_in_define_aot'"
        )
        set_tests_properties(matmul_read_in_define_aot_smoke PROPERTIES
            TIMEOUT 180
            PASS_REGULAR_EXPRESSION "PASS: matmul tensor reads inside defined functions match top-level"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    endif()
    # v1.3.4 blocker guard: a re-viewing tensor op (reshape/tensor-reshape/
    # flatten/squeeze/unsqueeze/transpose/tensor-data) must carry its source
    # payload into its result, including when the result is bound by an internal
    # `define` written after the expressions that filled the source. The parser
    # used to hoist every internal define's initializer into the enclosing
    # letrec* head, so `(define t (reshape v n n))` ran before the loop that
    # filled `v` and snapshotted zeros — matmul then computed on zeros with no
    # error. Also pins the underlying evaluation-order contract directly.
    # Verified on both -r (JIT) and AOT.
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/tensor/reshape_payload_preserved_test.esk")
        add_test(
            NAME reshape_payload_preserved_jit_smoke
            COMMAND $<TARGET_FILE:eshkol-run> -r
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/tensor/reshape_payload_preserved_test.esk"
        )
        set_tests_properties(reshape_payload_preserved_jit_smoke PROPERTIES
            TIMEOUT 120
            PASS_REGULAR_EXPRESSION "PASS: reshape and the re-viewing tensor ops preserve their source payload"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
        add_test(
            NAME reshape_payload_preserved_aot_smoke
            COMMAND sh -c
                "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/reshape_payload_preserved_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/tensor/reshape_payload_preserved_test.esk' && '${CMAKE_CURRENT_BINARY_DIR}/reshape_payload_preserved_aot'"
        )
        set_tests_properties(reshape_payload_preserved_aot_smoke PROPERTIES
            TIMEOUT 180
            PASS_REGULAR_EXPRESSION "PASS: reshape and the re-viewing tensor ops preserve their source payload"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    endif()
    # Task #100 ("Bug A") guard: the logic-variable representation was split
    # three ways (KB matcher wanted a "?"-string, unify wanted a raw int id,
    # logic-var? wanted a heap object nothing built), and a quoted ?x compiles
    # to a SYMBOL — so the documented `(kb-query kb '(parent alice ?child))`
    # matched nothing on ANY substrate. This asserts query RESULTS (bindings
    # returned, multi-solution, no-match, nested patterns, occurs check), not
    # merely that the program runs. VM/WASM parity for the same contract is
    # carried by tests/vm_parity/corpus/54_logic_var_kb_query.esk.
    # Verified on both -r (JIT) and AOT — the AOT half also pins the
    # name<->id registry surviving the compile/run process boundary.
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/logic/logic_var_kb_query_test.esk")
        add_test(
            NAME logic_var_kb_query_jit_smoke
            COMMAND $<TARGET_FILE:eshkol-run> -r
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/logic/logic_var_kb_query_test.esk"
        )
        set_tests_properties(logic_var_kb_query_jit_smoke PROPERTIES
            TIMEOUT 120
            PASS_REGULAR_EXPRESSION "PASS: logic variables and kb-query hold one contract"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
        add_test(
            NAME logic_var_kb_query_aot_smoke
            COMMAND sh -c
                "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/logic_var_kb_query_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/logic/logic_var_kb_query_test.esk' && '${CMAKE_CURRENT_BINARY_DIR}/logic_var_kb_query_aot'"
        )
        set_tests_properties(logic_var_kb_query_aot_smoke PROPERTIES
            TIMEOUT 180
            PASS_REGULAR_EXPRESSION "PASS: logic variables and kb-query hold one contract"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    endif()
    # The internal-define ordering contract itself. tests/parser/ is otherwise
    # only run by scripts/run_parser_tests.sh, which judges a test by its exit
    # code — this file used to print its results and an unconditional pass
    # banner, so it reported success while printing 0 for the reshape case. It
    # now compares every value, and this entry gates on the comparison.
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/parser/letrec_star_regression_test.esk")
        add_test(
            NAME internal_define_order_jit_smoke
            COMMAND $<TARGET_FILE:eshkol-run> -r
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/parser/letrec_star_regression_test.esk"
        )
        set_tests_properties(internal_define_order_jit_smoke PROPERTIES
            TIMEOUT 120
            PASS_REGULAR_EXPRESSION "PASS: internal defines preserve source-order evaluation"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
        add_test(
            NAME internal_define_order_aot_smoke
            COMMAND sh -c
                "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/internal_define_order_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/parser/letrec_star_regression_test.esk' && '${CMAKE_CURRENT_BINARY_DIR}/internal_define_order_aot'"
        )
        set_tests_properties(internal_define_order_aot_smoke PROPERTIES
            TIMEOUT 180
            PASS_REGULAR_EXPRESSION "PASS: internal defines preserve source-order evaluation"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    endif()
    # ESH-0070 class: higher-order builtins must respect shadowing bindings.
    # Static procedure-operand resolution (resolveLambdaFunction, map's
    # compile-time closure detection, remove's predicate lookup) used to
    # consult function_table / unscoped <name>_func entries without checking
    # whether the name is rebound in the current function, so
    # `(define (apply-map fn lst) (map fn lst))` silently called a same-named
    # top-level fn. Gated on JIT + AOT (the wrong substitution was
    # compile-time, so both native lanes must agree) and, separately below,
    # on the VM whose manifestation was outermost-first upvalue capture.
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/codegen/higher_order_shadowing_test.esk")
        add_test(
            NAME higher_order_shadowing_jit_smoke
            COMMAND $<TARGET_FILE:eshkol-run> -r
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/codegen/higher_order_shadowing_test.esk"
                    -L"${CMAKE_CURRENT_BINARY_DIR}"
        )
        set_tests_properties(higher_order_shadowing_jit_smoke PROPERTIES
            TIMEOUT 120
            ENVIRONMENT "ESHKOL_JIT_CACHE=0"
            PASS_REGULAR_EXPRESSION "PASS: higher-order shadowing"
            FAIL_REGULAR_EXPRESSION "FAIL:|TOTAL FAILURES|LLVM module verification failed|fatal signal")
        add_test(
            NAME higher_order_shadowing_aot_smoke
            COMMAND sh -c
                "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/higher_order_shadowing_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/codegen/higher_order_shadowing_test.esk' && '${CMAKE_CURRENT_BINARY_DIR}/higher_order_shadowing_aot'"
        )
        set_tests_properties(higher_order_shadowing_aot_smoke PROPERTIES
            TIMEOUT 180
            PASS_REGULAR_EXPRESSION "PASS: higher-order shadowing"
            FAIL_REGULAR_EXPRESSION "FAIL:|TOTAL FAILURES|LLVM module verification failed|fatal signal")
    endif()
    # Runtime closure iteration must preserve every list/vector operand and
    # stop at the shortest input. The same reduction is run through native JIT
    # and AOT so the closure-dispatch root cannot diverge between engines.
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/codegen/runtime_multilist_iteration_test.esk")
        add_test(
            NAME runtime_multilist_iteration_jit_smoke
            COMMAND $<TARGET_FILE:eshkol-run> -r
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/codegen/runtime_multilist_iteration_test.esk"
                    -L"${CMAKE_CURRENT_BINARY_DIR}"
        )
        set_tests_properties(runtime_multilist_iteration_jit_smoke PROPERTIES
            TIMEOUT 180
            ENVIRONMENT "ESHKOL_JIT_CACHE=0"
            PASS_REGULAR_EXPRESSION "SUMMARY:"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
        add_test(
            NAME runtime_multilist_iteration_aot_smoke
            COMMAND sh -c
                "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/runtime_multilist_iteration_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/codegen/runtime_multilist_iteration_test.esk' && '${CMAKE_CURRENT_BINARY_DIR}/runtime_multilist_iteration_aot'"
        )
        set_tests_properties(runtime_multilist_iteration_aot_smoke PROPERTIES
            TIMEOUT 240
            PASS_REGULAR_EXPRESSION "SUMMARY:"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    endif()
    # LE-17: a for-each lambda inside a named-let loop that also writes an
    # outer vector-of-vectors, calling a recursive chain enumerator whose
    # result is discarded, crashed native compilation (JIT: SIGSEGV; AOT:
    # EXC_BAD_ACCESS) inside the compiled for-each lambda. Both native lanes.
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/regression/closure_chain_enumerator_in_loop_test.esk")
        add_test(
            NAME closure_chain_enumerator_in_loop_jit_smoke
            COMMAND $<TARGET_FILE:eshkol-run> -r
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/regression/closure_chain_enumerator_in_loop_test.esk"
                    -L"${CMAKE_CURRENT_BINARY_DIR}"
        )
        set_tests_properties(closure_chain_enumerator_in_loop_jit_smoke PROPERTIES
            TIMEOUT 180
            ENVIRONMENT "ESHKOL_JIT_CACHE=0"
            PASS_REGULAR_EXPRESSION "PASS: closure chain enumerator in for-each/named-let loop"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
        add_test(
            NAME closure_chain_enumerator_in_loop_aot_smoke
            COMMAND sh -c
                "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/closure_chain_enumerator_in_loop_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/regression/closure_chain_enumerator_in_loop_test.esk' -L'${CMAKE_CURRENT_BINARY_DIR}' && '${CMAKE_CURRENT_BINARY_DIR}/closure_chain_enumerator_in_loop_aot'"
        )
        set_tests_properties(closure_chain_enumerator_in_loop_aot_smoke PROPERTIES
            TIMEOUT 240
            PASS_REGULAR_EXPRESSION "PASS: closure chain enumerator in for-each/named-let loop"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    endif()
    # Same program, VM lane: tests/vm_parity/corpus/81_closure_chain_enumerator_in_loop.esk
    # mirrors the regression test above so the VM differential harness also
    # exercises this shape.
    if(NOT WIN32 AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/vm_parity/corpus/81_closure_chain_enumerator_in_loop.esk")
        add_test(
            NAME closure_chain_enumerator_in_loop_vm_smoke
            COMMAND sh -c
                "'$<TARGET_FILE:eshkol-run>' --profile hosted-vm --emit-eskb '${CMAKE_CURRENT_BINARY_DIR}/closure_chain_enumerator_in_loop.eskb' '${CMAKE_CURRENT_SOURCE_DIR}/tests/vm_parity/corpus/81_closure_chain_enumerator_in_loop.esk' -L'${CMAKE_CURRENT_BINARY_DIR}' && '$<TARGET_FILE:eshkol-vm-standalone-test>' '${CMAKE_CURRENT_BINARY_DIR}/closure_chain_enumerator_in_loop.eskb'"
        )
        set_tests_properties(closure_chain_enumerator_in_loop_vm_smoke PROPERTIES
            TIMEOUT 240
            ENVIRONMENT "ESHKOL_VM_NO_DISASM=1"
            PASS_REGULAR_EXPRESSION "PASS: closure chain enumerator in for-each/named-let loop"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    endif()
    # The precompiled stdlib and an in-process JIT user module both emit the
    # first-class `car` wrapper. Keep this regression separate from the larger
    # shadowing matrix so a duplicate wrapper symbol cannot hide in that suite.
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/codegen/builtin_wrapper_collision_test.esk")
        add_test(
            NAME builtin_wrapper_collision_jit_smoke
            COMMAND $<TARGET_FILE:eshkol-run> -r
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/codegen/builtin_wrapper_collision_test.esk"
                    -L"${CMAKE_CURRENT_BINARY_DIR}"
        )
        set_tests_properties(builtin_wrapper_collision_jit_smoke PROPERTIES
            TIMEOUT 180
            ENVIRONMENT "ESHKOL_JIT_CACHE=0"
            PASS_REGULAR_EXPRESSION "PASS: builtin wrapper collision"
            FAIL_REGULAR_EXPRESSION "FAIL:|duplicate symbol|LLVM module verification failed|fatal signal")
        add_test(
            NAME builtin_wrapper_collision_aot_smoke
            COMMAND sh -c
                "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/builtin_wrapper_collision_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/codegen/builtin_wrapper_collision_test.esk' && '${CMAKE_CURRENT_BINARY_DIR}/builtin_wrapper_collision_aot'"
        )
        set_tests_properties(builtin_wrapper_collision_aot_smoke PROPERTIES
            TIMEOUT 240
            PASS_REGULAR_EXPRESSION "PASS: builtin wrapper collision"
            FAIL_REGULAR_EXPRESSION "FAIL:|duplicate symbol|LLVM module verification failed|fatal signal")
    endif()
    # Closure captures used by map are sized to the closure's actual
    # free-variable count. Keep this regression on the native JIT and AOT
    # paths; the same source is also part of the VM parity corpus used by the
    # WASM lane.
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/vm_parity/corpus/66_map_closure_33_captures.esk")
        add_test(
            NAME map_closure_33_captures_jit_smoke
            COMMAND $<TARGET_FILE:eshkol-run> -r
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/vm_parity/corpus/66_map_closure_33_captures.esk"
                    -L"${CMAKE_CURRENT_BINARY_DIR}"
        )
        set_tests_properties(map_closure_33_captures_jit_smoke PROPERTIES
            TIMEOUT 180
            ENVIRONMENT "ESHKOL_JIT_CACHE=0"
            PASS_REGULAR_EXPRESSION "\\(562"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
        add_test(
            NAME map_closure_33_captures_aot_smoke
            COMMAND sh -c
                "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/map_closure_33_captures_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/vm_parity/corpus/66_map_closure_33_captures.esk' && '${CMAKE_CURRENT_BINARY_DIR}/map_closure_33_captures_aot'"
        )
        set_tests_properties(map_closure_33_captures_aot_smoke PROPERTIES
            TIMEOUT 240
            PASS_REGULAR_EXPRESSION "\\(562"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/parallel/parallel_closure_capture_boundaries.sh")
        add_test(
            NAME parallel_closure_capture_boundaries_native_aot
            COMMAND "${CMAKE_CURRENT_SOURCE_DIR}/tests/parallel/parallel_closure_capture_boundaries.sh"
                    "${CMAKE_CURRENT_BINARY_DIR}/parallel-closure-capture-boundaries"
        )
        set_tests_properties(parallel_closure_capture_boundaries_native_aot PROPERTIES
            TIMEOUT 1800
            ENVIRONMENT "BUILD_DIR=${CMAKE_CURRENT_BINARY_DIR}"
            PASS_REGULAR_EXPRESSION "PASS: parallel closure capture boundaries 31, 32, 33, 200, 4096"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    endif()
    # SW-24 (same ESH-0070 class, isolated shape): a user rebinding of an
    # arithmetic builtin must shadow the builtin dispatch. The VM lane for
    # this file is registered next to the standalone VM target.
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/codegen/operator_rebinding_test.esk")
        add_test(
            NAME operator_rebinding_jit_smoke
            COMMAND $<TARGET_FILE:eshkol-run> -r
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/codegen/operator_rebinding_test.esk"
                    -L"${CMAKE_CURRENT_BINARY_DIR}"
        )
        set_tests_properties(operator_rebinding_jit_smoke PROPERTIES
            TIMEOUT 120
            ENVIRONMENT "ESHKOL_JIT_CACHE=0"
            PASS_REGULAR_EXPRESSION "PASS: operator rebinding shadows builtin dispatch"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
        add_test(
            NAME operator_rebinding_aot_smoke
            COMMAND sh -c
                "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/operator_rebinding_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/codegen/operator_rebinding_test.esk' && '${CMAKE_CURRENT_BINARY_DIR}/operator_rebinding_aot'"
        )
        set_tests_properties(operator_rebinding_aot_smoke PROPERTIES
            TIMEOUT 180
            PASS_REGULAR_EXPRESSION "PASS: operator rebinding shadows builtin dispatch"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    endif()
    add_test(
        NAME autodiff_tensor_reductions_runtime_smoke
        COMMAND $<TARGET_FILE:eshkol-run>
                -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/autodiff_tensor_test.esk"
                -L"${CMAKE_CURRENT_BINARY_DIR}"
    )
    set_tests_properties(autodiff_tensor_reductions_runtime_smoke
        PROPERTIES
            PASS_REGULAR_EXPRESSION "PASS: scaled-dot-attention K/V gradients match closed forms"
            FAIL_REGULAR_EXPRESSION "FAIL:")
    add_test(
        NAME ad_structural_int_guard_runtime_smoke
        COMMAND $<TARGET_FILE:eshkol-run>
                -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/ad_structural_int_guard_test.esk"
                -L"${CMAKE_CURRENT_BINARY_DIR}"
    )
    set_tests_properties(ad_structural_int_guard_runtime_smoke
        PROPERTIES
            TIMEOUT 300
            PASS_REGULAR_EXPRESSION "PASS: AD dual tensor reduction axis raises catchable type error"
            FAIL_REGULAR_EXPRESSION "FAIL:|Attempted to get int64 from non-int-storage cell|LLVM module verification failed|fatal signal")
    add_test(
        NAME guw_multivariate_runtime_smoke
        COMMAND $<TARGET_FILE:eshkol-run>
                -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/guw_multivariate_test.esk"
                -L"${CMAKE_CURRENT_BINARY_DIR}"
    )
    set_tests_properties(guw_multivariate_runtime_smoke
        PROPERTIES
            TIMEOUT 300
            PASS_REGULAR_EXPRESSION "PASS: GUW multivariate"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    add_test(
        NAME ad_guw_order8_jit_smoke
        COMMAND $<TARGET_FILE:eshkol-run>
                -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/guw_order8_analytic_test.esk"
                -L${CMAKE_CURRENT_BINARY_DIR}
    )
    set_tests_properties(ad_guw_order8_jit_smoke
        PROPERTIES
            TIMEOUT 300
            ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_JIT_CACHE=0"
            PASS_REGULAR_EXPRESSION "PASS: GUW order-8 analytic oracle: 2/2 checks, D\\^\\(3,3,2\\)=72"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    add_test(
        NAME ad_guw_order8_aot_smoke
        COMMAND sh -c
            "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/ad_guw_order8_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/guw_order8_analytic_test.esk' -L'${CMAKE_CURRENT_BINARY_DIR}' && '${CMAKE_CURRENT_BINARY_DIR}/ad_guw_order8_aot'"
    )
    set_tests_properties(ad_guw_order8_aot_smoke
        PROPERTIES
            TIMEOUT 600
            ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib"
            PASS_REGULAR_EXPRESSION "PASS: GUW order-8 analytic oracle: 2/2 checks, D\\^\\(3,3,2\\)=72"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    add_test(
        NAME ad_exact_taylor_gate_selftest
        COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/scripts/test_ad_exact_taylor_gate.sh"
    )
    set_tests_properties(ad_exact_taylor_gate_selftest PROPERTIES
        TIMEOUT 60
        PASS_REGULAR_EXPRESSION "PASS: AD exact Taylor gate rejects zero-match, bad reports, timeout, and trace-write failures"
        FAIL_REGULAR_EXPRESSION "Traceback|AssertionError")
    # Task #114: AD capture reconstruction must resolve free variables with the
    # same local-then-global scope rule codegenLambda used, so an enclosing
    # function's parameter is never replaced by a same-named top-level global.
    # Run under BOTH engines: the run-cache-ON `-r` route (which compiles AOT in
    # a child process, where every top-level global is pre-registered before any
    # body is emitted) and the in-process JIT route. The defect was AOT-fatal
    # (SIGSEGV) and JIT-silent (wrong derivative), so one route alone is not a
    # gate — cf. PR #407's rule that cached and uncached must be identical.
    add_test(
        NAME ad_capture_global_shadow_cached
        COMMAND $<TARGET_FILE:eshkol-run>
                -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/ad_capture_global_shadow_test.esk"
                -L"${CMAKE_CURRENT_BINARY_DIR}"
    )
    set_tests_properties(ad_capture_global_shadow_cached
        PROPERTIES
            TIMEOUT 300
            PASS_REGULAR_EXPRESSION "PASS: ad_capture_global_shadow"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    add_test(
        NAME ad_capture_global_shadow_uncached
        COMMAND $<TARGET_FILE:eshkol-run>
                -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/ad_capture_global_shadow_test.esk"
                -L"${CMAKE_CURRENT_BINARY_DIR}"
    )
    set_tests_properties(ad_capture_global_shadow_uncached
        PROPERTIES
            TIMEOUT 300
            ENVIRONMENT "ESHKOL_JIT_CACHE=0"
            PASS_REGULAR_EXPRESSION "PASS: ad_capture_global_shadow"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    add_test(
        NAME sparse_tensors_runtime_smoke
        COMMAND $<TARGET_FILE:eshkol-run>
                -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/sparse_tensors_test.esk"
                -L"${CMAKE_CURRENT_BINARY_DIR}"
    )
    set_tests_properties(sparse_tensors_runtime_smoke
        PROPERTIES
            TIMEOUT 300
            PASS_REGULAR_EXPRESSION "PASS: sparse tensors"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    add_test(
        NAME reverse_over_taylor_runtime_smoke
        COMMAND $<TARGET_FILE:eshkol-run>
                -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/reverse_over_taylor_test.esk"
                -L"${CMAKE_CURRENT_BINARY_DIR}"
    )
    set_tests_properties(reverse_over_taylor_runtime_smoke
        PROPERTIES
            TIMEOUT 300
            ENVIRONMENT "${STDLIB_CODEGEN_ENV}"
            PASS_REGULAR_EXPRESSION "PASS: reverse-over-Taylor"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    # ESH-0190 (P5) in the AOT lane. P5 and P6 rewrote the SAME tower-extraction
    # point -- P5 to thread a seed tangent onto the reverse tape, P6 to keep
    # coefficients exact -- and the joint P5+P6 acceptance is that both suites
    # pass TOGETHER (see taylor_tower_exactness_gate in
    # scripts/run_ctest_gate.sh). A gate that ran only the JIT lane could not
    # make that claim: the AOT lane emits the extraction and the tape hook as
    # compiled IR rather than through the JIT's resident tower.
    add_test(
        NAME reverse_over_taylor_aot_smoke
        COMMAND sh -c
            "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/reverse_over_taylor_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/reverse_over_taylor_test.esk' -L'${CMAKE_CURRENT_BINARY_DIR}' && '${CMAKE_CURRENT_BINARY_DIR}/reverse_over_taylor_aot'"
    )
    set_tests_properties(reverse_over_taylor_aot_smoke
        PROPERTIES
            TIMEOUT 600
            ENVIRONMENT "${STDLIB_CODEGEN_ENV}"
            PASS_REGULAR_EXPRESSION "PASS: reverse-over-Taylor"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    add_test(
        NAME checkpointed_reverse_runtime_smoke
        COMMAND $<TARGET_FILE:eshkol-run>
                -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/checkpointed_reverse_test.esk"
                -L"${CMAKE_CURRENT_BINARY_DIR}"
    )
    set_tests_properties(checkpointed_reverse_runtime_smoke
        PROPERTIES
            TIMEOUT 300
            PASS_REGULAR_EXPRESSION "PASS: checkpointed_reverse_test"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    # SW-151: an inline differentiand must capture a named-let/do loop
    # variable (or an outer variable forwarded THROUGH one) by value, the same
    # way a runtime closure does. codegenDerivativeMonolith's manual capture
    # reconstruction (shared by derivative/derivative-n/taylor) recognized
    # only "captured_<var>" (a transitive capture through a nested
    # `derivative`) and not "<var>_cap" (a named-let/TCO loop's forward of an
    # enclosing-scope free variable, ESH-0070/#224), so it re-wrapped an
    # already-direct pointer in a second indirection layer and the
    # differentiand's single-load body read the pointer-marker's raw bits as
    # its captured double -- silent garbage, no error, no crash. Run under
    # BOTH the run-cache-ON `-r` route (AOT in a child process) and the
    # in-process JIT route, per the ad_capture_global_shadow precedent above:
    # the two engines are not guaranteed to share every code path.
    add_test(
        NAME inline_differentiand_loop_capture_cached
        COMMAND $<TARGET_FILE:eshkol-run>
                -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/inline_differentiand_loop_capture_test.esk"
                -L"${CMAKE_CURRENT_BINARY_DIR}"
    )
    set_tests_properties(inline_differentiand_loop_capture_cached
        PROPERTIES
            TIMEOUT 300
            PASS_REGULAR_EXPRESSION "PASS: inline_differentiand_loop_capture"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    add_test(
        NAME inline_differentiand_loop_capture_uncached
        COMMAND $<TARGET_FILE:eshkol-run>
                -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/inline_differentiand_loop_capture_test.esk"
                -L"${CMAKE_CURRENT_BINARY_DIR}"
    )
    set_tests_properties(inline_differentiand_loop_capture_uncached
        PROPERTIES
            TIMEOUT 300
            ENVIRONMENT "ESHKOL_JIT_CACHE=0"
            PASS_REGULAR_EXPRESSION "PASS: inline_differentiand_loop_capture"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    add_test(
        NAME inline_differentiand_loop_capture_aot_smoke
        COMMAND sh -c
            "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/inline_differentiand_loop_capture_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/inline_differentiand_loop_capture_test.esk' && '${CMAKE_CURRENT_BINARY_DIR}/inline_differentiand_loop_capture_aot'"
    )
    set_tests_properties(inline_differentiand_loop_capture_aot_smoke
        PROPERTIES
            TIMEOUT 300
            PASS_REGULAR_EXPRESSION "PASS: inline_differentiand_loop_capture"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    # A differentiand reached by NAME (a variable bound to a closure) is called
    # directly by the AD operators, which must pass the closure's captures. They
    # used to re-resolve each captured variable's name at the AD call site:
    # inside a separately compiled nested lambda that found the enclosing
    # function's argument (LLVM module verification failed), and under a
    # shadowing binding it found the wrong variable. The captures now come from
    # the closure object (appendDifferentiandCaptures). JIT with and without the
    # run cache, and AOT.
    add_test(
        NAME named_differentiand_closure_capture_cached
        COMMAND $<TARGET_FILE:eshkol-run>
                -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/named_differentiand_closure_capture_test.esk"
                -L"${CMAKE_CURRENT_BINARY_DIR}"
    )
    set_tests_properties(named_differentiand_closure_capture_cached
        PROPERTIES
            TIMEOUT 300
            PASS_REGULAR_EXPRESSION "PASS: named_differentiand_closure_capture"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    add_test(
        NAME named_differentiand_closure_capture_uncached
        COMMAND $<TARGET_FILE:eshkol-run>
                -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/named_differentiand_closure_capture_test.esk"
                -L"${CMAKE_CURRENT_BINARY_DIR}"
    )
    set_tests_properties(named_differentiand_closure_capture_uncached
        PROPERTIES
            TIMEOUT 300
            ENVIRONMENT "ESHKOL_JIT_CACHE=0"
            PASS_REGULAR_EXPRESSION "PASS: named_differentiand_closure_capture"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    add_test(
        NAME named_differentiand_closure_capture_aot_smoke
        COMMAND sh -c
            "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/named_differentiand_closure_capture_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/named_differentiand_closure_capture_test.esk' && '${CMAKE_CURRENT_BINARY_DIR}/named_differentiand_closure_capture_aot'"
    )
    set_tests_properties(named_differentiand_closure_capture_aot_smoke
        PROPERTIES
            TIMEOUT 300
            PASS_REGULAR_EXPRESSION "PASS: named_differentiand_closure_capture"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    # `(gradient f a b ...)` is sugar for the vector point `#(a b ...)`. The parser
    # built its own node for it, of a kind whose lowering stored 0 for any element
    # that was not a numeric literal, so a point given as variables was
    # differentiated at the origin with exit status 0 (SW-182). The form is now
    # parsed as the vector literal it stands for. Every operator's point is
    # exercised here. JIT with and without the run cache, and AOT.
    add_test(
        NAME gradient_scalar_point_arguments_cached
        COMMAND $<TARGET_FILE:eshkol-run>
                -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/gradient_scalar_point_arguments_test.esk"
                -L"${CMAKE_CURRENT_BINARY_DIR}"
    )
    set_tests_properties(gradient_scalar_point_arguments_cached
        PROPERTIES
            TIMEOUT 300
            PASS_REGULAR_EXPRESSION "PASS: gradient_scalar_point_arguments"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal|Invalid type for int64 storage|non-int-storage cell")
    add_test(
        NAME gradient_scalar_point_arguments_uncached
        COMMAND $<TARGET_FILE:eshkol-run>
                -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/gradient_scalar_point_arguments_test.esk"
                -L"${CMAKE_CURRENT_BINARY_DIR}"
    )
    set_tests_properties(gradient_scalar_point_arguments_uncached
        PROPERTIES
            TIMEOUT 300
            ENVIRONMENT "ESHKOL_JIT_CACHE=0"
            PASS_REGULAR_EXPRESSION "PASS: gradient_scalar_point_arguments"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal|Invalid type for int64 storage|non-int-storage cell")
    add_test(
        NAME gradient_scalar_point_arguments_aot_smoke
        COMMAND sh -c
            "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/gradient_scalar_point_arguments_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/gradient_scalar_point_arguments_test.esk' && '${CMAKE_CURRENT_BINARY_DIR}/gradient_scalar_point_arguments_aot'"
    )
    set_tests_properties(gradient_scalar_point_arguments_aot_smoke
        PROPERTIES
            TIMEOUT 300
            PASS_REGULAR_EXPRESSION "PASS: gradient_scalar_point_arguments"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal|Invalid type for int64 storage|non-int-storage cell")
    # A cons slot is a tagged value. Writing and reading one used to branch over
    # a closed list of representations that a forward-mode dual number was not
    # in, so a derivative through map, reduce, apply or a compound accessor with
    # a lambda capturing the differentiated variable was 0, with a diagnostic on
    # stderr and exit status 0 (SW-183). A slot is now moved whole
    # (TaggedValueCodegen::loadConsSlot / storeConsSlot). The diagnostics are
    # failure patterns because the old behaviour still exited 0.
    add_test(
        NAME differentiated_values_in_list_cells_cached
        COMMAND $<TARGET_FILE:eshkol-run>
                -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/differentiated_values_in_list_cells_test.esk"
                -L"${CMAKE_CURRENT_BINARY_DIR}"
    )
    set_tests_properties(differentiated_values_in_list_cells_cached
        PROPERTIES
            TIMEOUT 300
            PASS_REGULAR_EXPRESSION "PASS: differentiated_values_in_list_cells"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal|Invalid type for int64 storage|non-int-storage cell")
    add_test(
        NAME differentiated_values_in_list_cells_uncached
        COMMAND $<TARGET_FILE:eshkol-run>
                -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/differentiated_values_in_list_cells_test.esk"
                -L"${CMAKE_CURRENT_BINARY_DIR}"
    )
    set_tests_properties(differentiated_values_in_list_cells_uncached
        PROPERTIES
            TIMEOUT 300
            ENVIRONMENT "ESHKOL_JIT_CACHE=0"
            PASS_REGULAR_EXPRESSION "PASS: differentiated_values_in_list_cells"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal|Invalid type for int64 storage|non-int-storage cell")
    add_test(
        NAME differentiated_values_in_list_cells_aot_smoke
        COMMAND sh -c
            "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/differentiated_values_in_list_cells_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/differentiated_values_in_list_cells_test.esk' && '${CMAKE_CURRENT_BINARY_DIR}/differentiated_values_in_list_cells_aot'"
    )
    set_tests_properties(differentiated_values_in_list_cells_aot_smoke
        PROPERTIES
            TIMEOUT 300
            PASS_REGULAR_EXPRESSION "PASS: differentiated_values_in_list_cells"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal|Invalid type for int64 storage|non-int-storage cell")
    # The dense reverse path publishes matmul and elementwise results as one AD
    # node with an f64 buffer. Every consumer without a dense rule read it
    # through the tensor boundary or classified it by hand and had no case for
    # it: tensor-dot, reshape, relu, softmax raised a type error, tensor-ref
    # returned the node, vector-length misread it (SW-181). A dense node now
    # resolves in one place to a tensor of DENSE_ELEM projections (ADR-0023).
    # JIT with and without the run cache, and AOT.
    add_test(
        NAME dense_tensor_operand_boundary_cached
        COMMAND $<TARGET_FILE:eshkol-run>
                -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/dense_tensor_operand_boundary_test.esk"
                -L"${CMAKE_CURRENT_BINARY_DIR}"
    )
    set_tests_properties(dense_tensor_operand_boundary_cached
        PROPERTIES
            TIMEOUT 300
            PASS_REGULAR_EXPRESSION "PASS: dense_tensor_operand_boundary"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal|expected tensor, got ad-node")
    add_test(
        NAME dense_tensor_operand_boundary_uncached
        COMMAND $<TARGET_FILE:eshkol-run>
                -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/dense_tensor_operand_boundary_test.esk"
                -L"${CMAKE_CURRENT_BINARY_DIR}"
    )
    set_tests_properties(dense_tensor_operand_boundary_uncached
        PROPERTIES
            TIMEOUT 300
            ENVIRONMENT "ESHKOL_JIT_CACHE=0"
            PASS_REGULAR_EXPRESSION "PASS: dense_tensor_operand_boundary"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal|expected tensor, got ad-node")
    add_test(
        NAME dense_tensor_operand_boundary_aot_smoke
        COMMAND sh -c
            "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/dense_tensor_operand_boundary_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/dense_tensor_operand_boundary_test.esk' && '${CMAKE_CURRENT_BINARY_DIR}/dense_tensor_operand_boundary_aot'"
    )
    set_tests_properties(dense_tensor_operand_boundary_aot_smoke
        PROPERTIES
            TIMEOUT 300
            PASS_REGULAR_EXPRESSION "PASS: dense_tensor_operand_boundary"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal|expected tensor, got ad-node")
    # A derivative passes through complex values: make-rectangular and
    # make-polar dropped the tangent of their arguments, so every derivative
    # through a complex value was 0 (SW-180). Native keeps the components as
    # numeric-tower values; the VM's complex carries its dual's tangent
    # (ADR-0025). JIT with and without the run cache, and AOT.
    add_test(
        NAME complex_value_derivative_cached
        COMMAND $<TARGET_FILE:eshkol-run>
                -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/complex_value_derivative_test.esk"
                -L"${CMAKE_CURRENT_BINARY_DIR}"
    )
    set_tests_properties(complex_value_derivative_cached
        PROPERTIES
            TIMEOUT 300
            PASS_REGULAR_EXPRESSION "PASS: complex_value_derivative"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    add_test(
        NAME complex_value_derivative_uncached
        COMMAND $<TARGET_FILE:eshkol-run>
                -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/complex_value_derivative_test.esk"
                -L"${CMAKE_CURRENT_BINARY_DIR}"
    )
    set_tests_properties(complex_value_derivative_uncached
        PROPERTIES
            TIMEOUT 300
            ENVIRONMENT "ESHKOL_JIT_CACHE=0"
            PASS_REGULAR_EXPRESSION "PASS: complex_value_derivative"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    add_test(
        NAME complex_value_derivative_aot_smoke
        COMMAND sh -c
            "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/complex_value_derivative_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/complex_value_derivative_test.esk' && '${CMAKE_CURRENT_BINARY_DIR}/complex_value_derivative_aot'"
    )
    set_tests_properties(complex_value_derivative_aot_smoke
        PROPERTIES
            TIMEOUT 300
            PASS_REGULAR_EXPRESSION "PASS: complex_value_derivative"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    # Numeric builtins on derivative carriers. SW-210: the integral family
    # (asin acos atan asinh acosh atanh log2 log10 exp2 cbrt, the rounding
    # functions, atan2) on a Taylor tower or level answered its primal.
    # SW-211: complex expt/log/angle and the inverse functions lost the
    # derivative a complex value carries. SW-214: square, inexact and
    # magnitude of a real carrier did the same. SW-222: a derivative through a
    # simple pole of a quotient was NaN natively (division_pole also runs on
    # both VMs, in the ADR-0027 table). SW-229: forward AD state after a raise
    # or an escape. SW-230: every math builtin first-class. JIT and AOT.
    foreach(_carrier_test
            taylor_integral_family:tests/ad/taylor_integral_family_test.esk
            complex_carrier_math:tests/ad/complex_carrier_math_test.esk
            unary_numeric_builtin_carriers:tests/ad/unary_numeric_builtin_carriers_test.esk
            division_pole:tests/ad/division_pole_test.esk
            first_class_math_builtins:tests/ad/first_class_math_builtins_test.esk
            ad_state_after_raise:tests/ad/ad_state_after_raise_test.esk)
        string(REPLACE ":" ";" _carrier_parts "${_carrier_test}")
        list(GET _carrier_parts 0 _carrier_name)
        list(GET _carrier_parts 1 _carrier_src)
        add_test(
            NAME ${_carrier_name}_jit
            COMMAND $<TARGET_FILE:eshkol-run>
                    -r "${CMAKE_CURRENT_SOURCE_DIR}/${_carrier_src}"
                    -L"${CMAKE_CURRENT_BINARY_DIR}"
        )
        set_tests_properties(${_carrier_name}_jit
            PROPERTIES
                TIMEOUT 600
                ENVIRONMENT "${STDLIB_CODEGEN_ENV}"
                PASS_REGULAR_EXPRESSION "PASS: ${_carrier_name}"
                FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal|Unhandled exception")
        add_test(
            NAME ${_carrier_name}_aot
            COMMAND sh -c
                "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/${_carrier_name}_aot' '${CMAKE_CURRENT_SOURCE_DIR}/${_carrier_src}' -L'${CMAKE_CURRENT_BINARY_DIR}' && '${CMAKE_CURRENT_BINARY_DIR}/${_carrier_name}_aot'"
        )
        set_tests_properties(${_carrier_name}_aot
            PROPERTIES
                TIMEOUT 900
                PASS_REGULAR_EXPRESSION "PASS: ${_carrier_name}"
                FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal|Unhandled exception")
    endforeach()
    # SW-229: the VM's exact-division-by-zero program, natively (JIT, AOT).
    add_test(NAME vm_exact_division_by_zero_jit
        COMMAND $<TARGET_FILE:eshkol-run>
                -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/vm_exact_division_by_zero_test.esk"
                -L"${CMAKE_CURRENT_BINARY_DIR}")
    add_test(NAME vm_exact_division_by_zero_aot
        COMMAND sh -c
            "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/vm_exact_division_by_zero_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/vm_exact_division_by_zero_test.esk' -L'${CMAKE_CURRENT_BINARY_DIR}' && '${CMAKE_CURRENT_BINARY_DIR}/vm_exact_division_by_zero_aot'")
    set_tests_properties(vm_exact_division_by_zero_jit vm_exact_division_by_zero_aot
        PROPERTIES
            TIMEOUT 600
            ENVIRONMENT "${STDLIB_CODEGEN_ENV}"
            PASS_REGULAR_EXPRESSION "PASS: exact division by zero raises"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal|Unhandled exception")
    if(APPLE)
        add_test(NAME keychain_native_denial_jit
            COMMAND $<TARGET_FILE:eshkol-run> --run
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/agent/keychain_native_denial_test.esk"
                    "-L${CMAKE_CURRENT_BINARY_DIR}")
        add_test(NAME keychain_native_denial_aot
            COMMAND sh -c
                "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/keychain_native_denial_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/agent/keychain_native_denial_test.esk' -L'${CMAKE_CURRENT_BINARY_DIR}' && '${CMAKE_CURRENT_BINARY_DIR}/keychain_native_denial_aot'")
        set_tests_properties(keychain_native_denial_jit keychain_native_denial_aot
            PROPERTIES TIMEOUT 120 ENVIRONMENT "${STDLIB_CODEGEN_ENV}"
            PASS_REGULAR_EXPRESSION "PASS: production keychain raw helpers deny before OS access"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal|Unhandled exception")
    endif()
    find_package(Python3 COMPONENTS Interpreter QUIET)
    if(Python3_Interpreter_FOUND)
        if(APPLE AND TARGET eshkol-run)
            add_test(NAME keychain_scheme_boundary_test
                COMMAND ${Python3_EXECUTABLE}
                        ${CMAKE_CURRENT_SOURCE_DIR}/tests/agent/keychain_scheme_boundary_test.py
                        --eshkol-run $<TARGET_FILE:eshkol-run>
                        --source-root ${CMAKE_CURRENT_SOURCE_DIR})
            set_tests_properties(keychain_scheme_boundary_test PROPERTIES TIMEOUT 120)
        endif()
        # Every builtin the math dispatch lowers has a Taylor recurrence, and
        # every complex kernel a carrier formula; the selftest proves the gate
        # goes red on each shape it guards.
        add_test(NAME taylor_unary_route_guard
                 COMMAND ${Python3_EXECUTABLE}
                         ${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_taylor_unary_routes.py
                         check --repo ${CMAKE_CURRENT_SOURCE_DIR})
        add_test(NAME taylor_unary_route_guard_selftest
                 COMMAND ${Python3_EXECUTABLE}
                         ${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_taylor_unary_routes.py
                         selftest --repo ${CMAKE_CURRENT_SOURCE_DIR})
        set_tests_properties(taylor_unary_route_guard taylor_unary_route_guard_selftest
            PROPERTIES PASS_REGULAR_EXPRESSION "PASS: taylor unary route guard")
    endif()
    add_test(
        NAME complex_evaluation_point_cached
        COMMAND $<TARGET_FILE:eshkol-run>
                -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/complex_evaluation_point_test.esk"
                -L"${CMAKE_CURRENT_BINARY_DIR}"
    )
    set_tests_properties(complex_evaluation_point_cached PROPERTIES
        TIMEOUT 300 PASS_REGULAR_EXPRESSION "PASS: complex_evaluation_point"
        FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    add_test(
        NAME complex_evaluation_point_uncached
        COMMAND $<TARGET_FILE:eshkol-run>
                -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/complex_evaluation_point_test.esk"
                -L"${CMAKE_CURRENT_BINARY_DIR}"
    )
    set_tests_properties(complex_evaluation_point_uncached PROPERTIES
        TIMEOUT 300 ENVIRONMENT "ESHKOL_JIT_CACHE=0"
        PASS_REGULAR_EXPRESSION "PASS: complex_evaluation_point"
        FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    add_test(
        NAME complex_evaluation_point_aot_smoke
        COMMAND sh -c
            "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/complex_evaluation_point_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/complex_evaluation_point_test.esk' && '${CMAKE_CURRENT_BINARY_DIR}/complex_evaluation_point_aot'"
    )
    set_tests_properties(complex_evaluation_point_aot_smoke PROPERTIES
        TIMEOUT 300 PASS_REGULAR_EXPRESSION "PASS: complex_evaluation_point"
        FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    # SW-193 / ADR-0027: nested holomorphic derivatives keep every enclosing
    # level, including `derivative-n`/`taylor` levels and captured complex
    # variables.
    add_test(
        NAME complex_nested_carrier_runtime_smoke
        COMMAND $<TARGET_FILE:eshkol-run>
                -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/complex_nested_carrier_test.esk"
                -L"${CMAKE_CURRENT_BINARY_DIR}"
    )
    set_tests_properties(complex_nested_carrier_runtime_smoke PROPERTIES
        TIMEOUT 300 ENVIRONMENT "ESHKOL_JIT_CACHE=0"
        PASS_REGULAR_EXPRESSION "PASS: complex_nested_carrier"
        FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    add_test(
        NAME complex_nested_carrier_aot_smoke
        COMMAND sh -c
            "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/complex_nested_carrier_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/complex_nested_carrier_test.esk' -L'${CMAKE_CURRENT_BINARY_DIR}' && '${CMAKE_CURRENT_BINARY_DIR}/complex_nested_carrier_aot'"
    )
    set_tests_properties(complex_nested_carrier_aot_smoke PROPERTIES
        TIMEOUT 300 PASS_REGULAR_EXPRESSION "PASS: complex_nested_carrier"
        FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    # map and reduce call a statically known procedure directly. map re-resolved
    # a named closure's captures by name at the call site (cross-function IR
    # inside a nested lambda); reduce passed none. map now reads the closure's
    # environment and reduce dispatches on the closure value.
    add_test(
        NAME named_closure_static_call_capture_cached
        COMMAND $<TARGET_FILE:eshkol-run>
                -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/closures/named_closure_static_call_capture_test.esk"
                -L"${CMAKE_CURRENT_BINARY_DIR}"
    )
    set_tests_properties(named_closure_static_call_capture_cached
        PROPERTIES
            TIMEOUT 300
            PASS_REGULAR_EXPRESSION "PASS: named_closure_static_call_capture"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    add_test(
        NAME named_closure_static_call_capture_uncached
        COMMAND $<TARGET_FILE:eshkol-run>
                -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/closures/named_closure_static_call_capture_test.esk"
                -L"${CMAKE_CURRENT_BINARY_DIR}"
    )
    set_tests_properties(named_closure_static_call_capture_uncached
        PROPERTIES
            TIMEOUT 300
            ENVIRONMENT "ESHKOL_JIT_CACHE=0"
            PASS_REGULAR_EXPRESSION "PASS: named_closure_static_call_capture"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    add_test(
        NAME named_closure_static_call_capture_aot_smoke
        COMMAND sh -c
            "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/named_closure_static_call_capture_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/closures/named_closure_static_call_capture_test.esk' && '${CMAKE_CURRENT_BINARY_DIR}/named_closure_static_call_capture_aot'"
    )
    set_tests_properties(named_closure_static_call_capture_aot_smoke
        PROPERTIES
            TIMEOUT 300
            PASS_REGULAR_EXPRESSION "PASS: named_closure_static_call_capture"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    # Procedures the runtime enters on the program's behalf follow the same
    # closure-call protocol as an ordinary call. The fixtures (generated by
    # tests/control_flow/generate_capture_count_fixtures.py) call each such
    # site with closures capturing 0, 1, 4, 5, 8, 17, 64, 65 and 66 variables:
    # dynamic-wind thunks on normal return, continuation escape, raise and
    # re-entry; handlers, converters, value producers and consumers, list and
    # vector traversals, comparators and promises; thread, coroutine, parallel
    # and string-traversal entry procedures; and the arity check of the call
    # protocol for fixed-arity and variadic procedures.
    if(Python3_EXECUTABLE)
        add_test(
            NAME capture_count_fixtures_current
            COMMAND ${Python3_EXECUTABLE}
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/control_flow/generate_capture_count_fixtures.py" --check)
        set_tests_properties(capture_count_fixtures_current PROPERTIES TIMEOUT 60)
    endif()
    foreach(_capture_case
            "dynamic_wind_capture_counts|tests/control_flow/dynamic_wind_capture_counts.esk|dynamic-wind capture counts: ALL PASS|vm"
            "runtime_called_capture_counts|tests/closures/runtime_called_capture_counts.esk|runtime-called procedure capture counts: ALL PASS|vm"
            "native_entry_capture_counts|tests/parallel/native_entry_capture_counts.esk|native entry capture counts: ALL PASS|native"
            "call_protocol_capture_counts|tests/closures/call_protocol_capture_counts.esk|closure call protocol capture counts: ALL PASS|vm"
            # (move name) resolves the binding the name denotes in its scope.
            # Ownership forms are native-only.
            "typed_move_binding_resolution|tests/memory/typed_move_binding_resolution.esk|typed move binding resolution: ALL PASS|native")
        string(REPLACE "|" ";" _capture_fields "${_capture_case}")
        list(GET _capture_fields 0 _capture_name)
        list(GET _capture_fields 1 _capture_source)
        list(GET _capture_fields 2 _capture_pass)
        list(GET _capture_fields 3 _capture_engines)
        set(_capture_path "${CMAKE_CURRENT_SOURCE_DIR}/${_capture_source}")
        if(EXISTS "${_capture_path}")
            add_test(
                NAME ${_capture_name}_jit
                COMMAND $<TARGET_FILE:eshkol-run> -r "${_capture_path}" -L"${CMAKE_CURRENT_BINARY_DIR}")
            set_tests_properties(${_capture_name}_jit PROPERTIES
                TIMEOUT 600
                ENVIRONMENT "ESHKOL_JIT_CACHE=0"
                PASS_REGULAR_EXPRESSION "${_capture_pass}"
                FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
            add_test(
                NAME ${_capture_name}_aot
                COMMAND sh -c
                    "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/${_capture_name}_aot' '${_capture_path}' -L'${CMAKE_CURRENT_BINARY_DIR}' && '${CMAKE_CURRENT_BINARY_DIR}/${_capture_name}_aot'")
            set_tests_properties(${_capture_name}_aot PROPERTIES
                TIMEOUT 600
                PASS_REGULAR_EXPRESSION "${_capture_pass}"
                FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
            if(_capture_engines STREQUAL "vm" AND TARGET eshkol-vm-standalone-test)
                add_test(
                    NAME ${_capture_name}_vm
                    COMMAND $<TARGET_FILE:eshkol-vm-standalone-test> "${_capture_path}")
                set_tests_properties(${_capture_name}_vm PROPERTIES
                    TIMEOUT 600
                    ENVIRONMENT "ESHKOL_VM_NO_DISASM=1"
                    PASS_REGULAR_EXPRESSION "${_capture_pass}"
                    FAIL_REGULAR_EXPRESSION "FAIL:|fatal signal")
            endif()
        endif()
    endforeach()
    # (move name) with a name bound in no scope is reported as an unbound
    # variable at the operand; the case is graded by the diagnostic corpus
    # checker, which the connection gate also runs over the whole corpus.
    if(Python3_EXECUTABLE AND
       EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/diagnostics/move_unbound_operand/expected.json")
        add_test(
            NAME diagnostic_move_unbound_operand
            COMMAND ${Python3_EXECUTABLE}
                    "${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_diagnostic_corpus.py"
                    --corpus-dir "${CMAKE_CURRENT_SOURCE_DIR}/tests/diagnostics"
                    --build-dir "${CMAKE_CURRENT_BINARY_DIR}"
                    --case move_unbound_operand)
        set_tests_properties(diagnostic_move_unbound_operand PROPERTIES
            TIMEOUT 300
            FAIL_REGULAR_EXPRESSION "FAIL")
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/closures/reassigned_callee_ad_test.esk")
        add_test(
            NAME reassigned_callee_ad_subset_jit
            COMMAND $<TARGET_FILE:eshkol-run> -r
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/closures/reassigned_callee_ad_test.esk"
        )
        set_tests_properties(reassigned_callee_ad_subset_jit PROPERTIES
            TIMEOUT 180
            PASS_REGULAR_EXPRESSION "PASS: reassigned_callee_identity"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
        add_test(
            NAME reassigned_callee_ad_subset_aot
            COMMAND sh -c
                "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/reassigned_callee_ad_subset_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/closures/reassigned_callee_ad_test.esk' && '${CMAKE_CURRENT_BINARY_DIR}/reassigned_callee_ad_subset_aot'"
        )
        set_tests_properties(reassigned_callee_ad_subset_aot PROPERTIES
            TIMEOUT 240
            PASS_REGULAR_EXPRESSION "PASS: reassigned_callee_identity"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/closures/reassigned_callee_identity_test.esk")
        add_test(
            NAME reassigned_callee_identity_jit
            COMMAND $<TARGET_FILE:eshkol-run> -r
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/closures/reassigned_callee_identity_test.esk"
        )
        set_tests_properties(reassigned_callee_identity_jit PROPERTIES
            TIMEOUT 240
            PASS_REGULAR_EXPRESSION "PASS: reassigned_callee_identity"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
        add_test(
            NAME reassigned_callee_identity_aot
            COMMAND sh -c
                "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/reassigned_callee_identity_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/closures/reassigned_callee_identity_test.esk' && '${CMAKE_CURRENT_BINARY_DIR}/reassigned_callee_identity_aot'"
        )
        set_tests_properties(reassigned_callee_identity_aot PROPERTIES
            TIMEOUT 300
            PASS_REGULAR_EXPRESSION "PASS: reassigned_callee_identity"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/closures/reassigned_callee_hof_test.esk")
        add_test(
            NAME reassigned_callee_hof_jit
            COMMAND $<TARGET_FILE:eshkol-run> -r
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/closures/reassigned_callee_hof_test.esk"
        )
        set_tests_properties(reassigned_callee_hof_jit PROPERTIES
            TIMEOUT 180
            PASS_REGULAR_EXPRESSION "PASS: reassigned_callee_hof"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
        add_test(
            NAME reassigned_callee_hof_aot
            COMMAND sh -c
                "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/reassigned_callee_hof_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/closures/reassigned_callee_hof_test.esk' && '${CMAKE_CURRENT_BINARY_DIR}/reassigned_callee_hof_aot'"
        )
        set_tests_properties(reassigned_callee_hof_aot PROPERTIES
            TIMEOUT 240
            PASS_REGULAR_EXPRESSION "PASS: reassigned_callee_hof"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    endif()
    # LE-20: a named-let parameter was reported "Undefined variable" when it was
    # referenced inside a NESTED named let whose binding form contained a further
    # named let that rebound the same name. The capture analysis subtracted the
    # inner form's bound names from the WHOLE free-variable vector, deleting a
    # capture a sibling init had already recorded, so both native lanes (JIT and
    # AOT) refused legal code. The bytecode VM always ran these programs.
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/regression/named_let_shadowed_parameter_scope_test.esk")
        add_test(
            NAME named_let_shadowed_parameter_scope_jit
            COMMAND $<TARGET_FILE:eshkol-run> -r
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/regression/named_let_shadowed_parameter_scope_test.esk"
                    -L"${CMAKE_CURRENT_BINARY_DIR}"
        )
        set_tests_properties(named_let_shadowed_parameter_scope_jit PROPERTIES
            TIMEOUT 180
            ENVIRONMENT "ESHKOL_JIT_CACHE=0"
            PASS_REGULAR_EXPRESSION "PASS: named-let parameter survives a nested named let that rebinds it"
            FAIL_REGULAR_EXPRESSION "FAIL:|Undefined variable|LLVM module verification failed|fatal signal")
        add_test(
            NAME named_let_shadowed_parameter_scope_aot
            COMMAND sh -c
                "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/named_let_shadowed_parameter_scope_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/regression/named_let_shadowed_parameter_scope_test.esk' -L'${CMAKE_CURRENT_BINARY_DIR}' && '${CMAKE_CURRENT_BINARY_DIR}/named_let_shadowed_parameter_scope_aot'"
        )
        set_tests_properties(named_let_shadowed_parameter_scope_aot PROPERTIES
            TIMEOUT 240
            PASS_REGULAR_EXPRESSION "PASS: named-let parameter survives a nested named let that rebinds it"
            FAIL_REGULAR_EXPRESSION "FAIL:|Undefined variable|LLVM module verification failed|fatal signal")
    endif()
    # LE-23: a LOCAL recursive binding (a named let or a letrec inside a
    # procedure) diverged with "Stack overflow (recursion too deep)" whenever the
    # recursive call was made from a LAMBDA created in that binding's body -- the
    # shape a depth-first walk takes when it iterates with for-each or map.
    # Codegen resolved the recursive name by calling "the LLVM function being
    # emitted", which inside a nested lambda is the lambda, so the callback
    # called itself and the loop body never ran again. Both native lanes failed;
    # the bytecode VM always answered correctly. The FAIL regex names the exact
    # diagnostic, so the original divergence cannot come back green.
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/regression/local_recursion_through_higher_order_test.esk")
        add_test(
            NAME local_recursion_through_higher_order_jit
            COMMAND $<TARGET_FILE:eshkol-run> -r
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/regression/local_recursion_through_higher_order_test.esk"
                    -L"${CMAKE_CURRENT_BINARY_DIR}"
        )
        set_tests_properties(local_recursion_through_higher_order_jit PROPERTIES
            TIMEOUT 300
            ENVIRONMENT "ESHKOL_JIT_CACHE=0"
            PASS_REGULAR_EXPRESSION "PASS: local recursive binding re-entered from a nested lambda"
            FAIL_REGULAR_EXPRESSION "FAIL:|recursion too deep|Undefined variable|LLVM module verification failed|fatal signal")
        add_test(
            NAME local_recursion_through_higher_order_aot
            COMMAND sh -c
                "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/local_recursion_through_higher_order_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/regression/local_recursion_through_higher_order_test.esk' -L'${CMAKE_CURRENT_BINARY_DIR}' && '${CMAKE_CURRENT_BINARY_DIR}/local_recursion_through_higher_order_aot'"
        )
        set_tests_properties(local_recursion_through_higher_order_aot PROPERTIES
            TIMEOUT 360
            PASS_REGULAR_EXPRESSION "PASS: local recursive binding re-entered from a nested lambda"
            FAIL_REGULAR_EXPRESSION "FAIL:|recursion too deep|Undefined variable|LLVM module verification failed|fatal signal")
    endif()
    # A named-let procedure passed as a value to a built-in higher-order
    # procedure (map, for-each, vector-map, filter, fold, reduce, sort, apply,
    # ...) keeps every free variable of its body: a parameter of the enclosing
    # procedure, a top-level definition, an enclosing let binding, a parameter
    # of an enclosing named let. Built-ins call the procedure's closure over
    # the capture cells the named let's own calls pass; a capture that cannot
    # be reached is a compile error, never a null cell.
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/regression/named_let_procedure_to_builtin_test.esk")
        add_test(
            NAME named_let_procedure_to_builtin_jit
            COMMAND $<TARGET_FILE:eshkol-run> -r
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/regression/named_let_procedure_to_builtin_test.esk"
                    -L"${CMAKE_CURRENT_BINARY_DIR}"
        )
        set_tests_properties(named_let_procedure_to_builtin_jit PROPERTIES
            TIMEOUT 360
            ENVIRONMENT "ESHKOL_JIT_CACHE=0"
            PASS_REGULAR_EXPRESSION "PASS: named-let procedures keep their free variables through built-in higher-order procedures"
            FAIL_REGULAR_EXPRESSION "FAIL:|not reachable|using null pointer|LLVM module verification failed|fatal signal")
        add_test(
            NAME named_let_procedure_to_builtin_aot
            COMMAND sh -c
                "'$<TARGET_FILE:eshkol-run>' -O 1 -o '${CMAKE_CURRENT_BINARY_DIR}/named_let_procedure_to_builtin_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/regression/named_let_procedure_to_builtin_test.esk' -L'${CMAKE_CURRENT_BINARY_DIR}' 2>&1 && '${CMAKE_CURRENT_BINARY_DIR}/named_let_procedure_to_builtin_aot'"
        )
        set_tests_properties(named_let_procedure_to_builtin_aot PROPERTIES
            TIMEOUT 480
            PASS_REGULAR_EXPRESSION "PASS: named-let procedures keep their free variables through built-in higher-order procedures"
            FAIL_REGULAR_EXPRESSION "FAIL:|not reachable|using null pointer|LLVM module verification failed|fatal signal")
    endif()
    # Every escape route of a named-let procedure with free variables: built-ins
    # entered from a lambda in its body (let-bound, set!-mutated and
    # arena-moved captures), returned upward, stored in a vector, call/cc,
    # string-for-each and derivative. All routes take the capture cells from
    # the resolver the named let's own calls use.
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/regression/named_let_procedure_escape_routes_test.esk")
        add_test(
            NAME named_let_procedure_escape_routes_jit
            COMMAND $<TARGET_FILE:eshkol-run> -r
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/regression/named_let_procedure_escape_routes_test.esk"
                    -L"${CMAKE_CURRENT_BINARY_DIR}"
        )
        set_tests_properties(named_let_procedure_escape_routes_jit PROPERTIES
            TIMEOUT 360
            ENVIRONMENT "ESHKOL_JIT_CACHE=0"
            PASS_REGULAR_EXPRESSION "PASS: named-let procedures keep their free variables on every escape route"
            FAIL_REGULAR_EXPRESSION "FAIL:|not reachable|using null pointer|LLVM module verification failed|fatal signal")
        add_test(
            NAME named_let_procedure_escape_routes_aot
            COMMAND sh -c
                "'$<TARGET_FILE:eshkol-run>' -O 1 -o '${CMAKE_CURRENT_BINARY_DIR}/named_let_procedure_escape_routes_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/regression/named_let_procedure_escape_routes_test.esk' -L'${CMAKE_CURRENT_BINARY_DIR}' 2>&1 && '${CMAKE_CURRENT_BINARY_DIR}/named_let_procedure_escape_routes_aot'"
        )
        set_tests_properties(named_let_procedure_escape_routes_aot PROPERTIES
            TIMEOUT 480
            PASS_REGULAR_EXPRESSION "PASS: named-let procedures keep their free variables on every escape route"
            FAIL_REGULAR_EXPRESSION "FAIL:|not reachable|using null pointer|LLVM module verification failed|fatal signal")
    endif()
    # A closure keeps its captured variables past every scope exit: a retired
    # top-level scope, a raise that abandons frames, a tail call from an
    # exception handler, a dynamic-wind exit, a continuation resume, a parallel
    # worker, and the end of the program.
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/regression/closure_capture_lifetime_test.esk")
        add_test(
            NAME closure_capture_lifetime_jit
            COMMAND $<TARGET_FILE:eshkol-run> -r
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/regression/closure_capture_lifetime_test.esk"
                    -L"${CMAKE_CURRENT_BINARY_DIR}"
        )
        set_tests_properties(closure_capture_lifetime_jit PROPERTIES
            TIMEOUT 360
            ENVIRONMENT "ESHKOL_JIT_CACHE=0"
            PASS_REGULAR_EXPRESSION "PASS: closures keep their captured variables past every scope exit"
            FAIL_REGULAR_EXPRESSION "FAIL:|not reachable|using null pointer|LLVM module verification failed|fatal signal")
        add_test(
            NAME closure_capture_lifetime_aot
            COMMAND sh -c
                "'$<TARGET_FILE:eshkol-run>' -O 1 -o '${CMAKE_CURRENT_BINARY_DIR}/closure_capture_lifetime_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/regression/closure_capture_lifetime_test.esk' -L'${CMAKE_CURRENT_BINARY_DIR}' 2>&1 && '${CMAKE_CURRENT_BINARY_DIR}/closure_capture_lifetime_aot'"
        )
        set_tests_properties(closure_capture_lifetime_aot PROPERTIES
            TIMEOUT 480
            PASS_REGULAR_EXPRESSION "PASS: closures keep their captured variables past every scope exit"
            FAIL_REGULAR_EXPRESSION "FAIL:|not reachable|using null pointer|LLVM module verification failed|fatal signal")
    endif()
    # A `do` loop whose body builds a procedure per iteration stays within a
    # memory budget even when unreclaimed iteration cells would exceed it.
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_do_closure_memory_test.py")
        add_test(
            NAME do_closure_memory_budget
            COMMAND ${Python3_EXECUTABLE}
                    "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_do_closure_memory_test.py"
                    --runner $<TARGET_FILE:eshkol-run>
                    --work-dir "${CMAKE_CURRENT_BINARY_DIR}/do_closure_memory"
                    --library-dir "${CMAKE_CURRENT_BINARY_DIR}"
                    --iterations 10000000
                    --max-rss-mb 1280
        )
        set_tests_properties(do_closure_memory_budget PROPERTIES
            TIMEOUT 900
            PASS_REGULAR_EXPRESSION "PASS: do-loop closure memory within budget"
            FAIL_REGULAR_EXPRESSION "FAIL:|memory-cap|fatal signal")
    endif()
    # A procedure made inside a named let reads the parameters and locals of
    # the procedure around the named let and of enclosing named lets, after
    # those frames have returned, and sees every set! made to them; derivative,
    # gradient, jacobian and hessian accept a named-let procedure as they
    # accept its letrec spelling.
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/regression/named_let_vm_capture_test.esk")
        add_test(
            NAME named_let_vm_capture_jit
            COMMAND $<TARGET_FILE:eshkol-run> -r
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/regression/named_let_vm_capture_test.esk"
                    -L"${CMAKE_CURRENT_BINARY_DIR}"
        )
        set_tests_properties(named_let_vm_capture_jit PROPERTIES
            TIMEOUT 360
            ENVIRONMENT "ESHKOL_JIT_CACHE=0"
            PASS_REGULAR_EXPRESSION "PASS: procedures made inside a named let read every enclosing variable"
            FAIL_REGULAR_EXPRESSION "FAIL:|not reachable|using null pointer|LLVM module verification failed|fatal signal")
        add_test(
            NAME named_let_vm_capture_aot
            COMMAND sh -c
                "'$<TARGET_FILE:eshkol-run>' -O 1 -o '${CMAKE_CURRENT_BINARY_DIR}/named_let_vm_capture_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/regression/named_let_vm_capture_test.esk' -L'${CMAKE_CURRENT_BINARY_DIR}' 2>&1 && '${CMAKE_CURRENT_BINARY_DIR}/named_let_vm_capture_aot'"
        )
        set_tests_properties(named_let_vm_capture_aot PROPERTIES
            TIMEOUT 480
            PASS_REGULAR_EXPRESSION "PASS: procedures made inside a named let read every enclosing variable"
            FAIL_REGULAR_EXPRESSION "FAIL:|not reachable|using null pointer|LLVM module verification failed|fatal signal")
    endif()
    # ESH-0369: higher-order derivatives through a VARIABLE-BOUND derivative
    # closure. `(define df (derivative f))` then `(derivative df)` returned 0.0
    # (the emitted closure unpacked its argument to a raw double, destroying an
    # enclosing perturbation), and an UNNAMED differentiand — `(derivative
    # (derivative f))`, `(derivative (car fs))` — failed resolution outright.
    # Assert orders 1..3 at TWO points (x^4's 2nd and 3rd derivatives coincide
    # at x=2, so one point cannot distinguish a correct answer from an accident)
    # and assert that derivative-n, the nested-lambda form and both curried
    # forms all agree — a disagreement between two spellings of one operation is
    # itself the regression. Both the JIT and the AOT lane.
    add_test(
        NAME curried_higher_order_derivative_runtime_smoke
        COMMAND $<TARGET_FILE:eshkol-run>
                -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/curried_higher_order_derivative_test.esk"
                -L"${CMAKE_CURRENT_BINARY_DIR}"
    )
    set_tests_properties(curried_higher_order_derivative_runtime_smoke
        PROPERTIES
            TIMEOUT 300
            PASS_REGULAR_EXPRESSION "PASS: curried higher-order derivatives agree with derivative-n and the nested-lambda form"
            FAIL_REGULAR_EXPRESSION "FAIL:|Failed to resolve function for higher-order|LLVM module verification failed|fatal signal")
    add_test(
        NAME curried_higher_order_derivative_aot_smoke
        COMMAND sh -c
            "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/curried_higher_order_derivative_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/curried_higher_order_derivative_test.esk' -L'${CMAKE_CURRENT_BINARY_DIR}' && '${CMAKE_CURRENT_BINARY_DIR}/curried_higher_order_derivative_aot'"
    )
    set_tests_properties(curried_higher_order_derivative_aot_smoke
        PROPERTIES
            TIMEOUT 300
            PASS_REGULAR_EXPRESSION "PASS: curried higher-order derivatives agree with derivative-n and the nested-lambda form"
            FAIL_REGULAR_EXPRESSION "FAIL:|Failed to resolve function for higher-order|LLVM module verification failed|fatal signal")
    # ESH-0402 (ledger SW-03 + SW-04): the two forward carriers — the 8-jet
    # (`derivative`) and the heap Taylor tower (`derivative-n`/`taylor`) — did
    # not compose. Every crossing between them answered a SILENT ZERO, in both
    # directions and through a first-class derivative closure, while the
    # jet-over-jet spelling of the same mathematics was correct. The matrix is
    # asserted against EXACT analytic values (never a finite difference) so a
    # regression to zero cannot hide in a tolerance. Both lanes.
    add_test(
        NAME ad_carrier_nesting_runtime_smoke
        COMMAND $<TARGET_FILE:eshkol-run>
                -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/ad_carrier_nesting_test.esk"
                -L"${CMAKE_CURRENT_BINARY_DIR}"
    )
    set_tests_properties(ad_carrier_nesting_runtime_smoke
        PROPERTIES
            TIMEOUT 300
            ENVIRONMENT "ESHKOL_JIT_CACHE=0"
            PASS_REGULAR_EXPRESSION "PASS: cross-carrier AD composition"
            FAIL_REGULAR_EXPRESSION "FAIL:|TOTAL FAILURES|LLVM module verification failed|fatal signal")
    add_test(
        NAME ad_carrier_nesting_aot_smoke
        COMMAND sh -c
            "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/ad_carrier_nesting_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/ad_carrier_nesting_test.esk' -L'${CMAKE_CURRENT_BINARY_DIR}' && '${CMAKE_CURRENT_BINARY_DIR}/ad_carrier_nesting_aot'"
    )
    set_tests_properties(ad_carrier_nesting_aot_smoke
        PROPERTIES
            TIMEOUT 300
            PASS_REGULAR_EXPRESSION "PASS: cross-carrier AD composition"
            FAIL_REGULAR_EXPRESSION "FAIL:|TOTAL FAILURES|LLVM module verification failed|fatal signal")
    # ESH-0410 / ESH-0411 (ledger SW-148 + SW-149): a non-integer exact RATIONAL
    # reaching the differentiand made `derivative` answer a silent 0 -- the
    # scalar arithmetic dispatch tested the numeric-tower subtypes before the AD
    # carrier, so one exact operand stole the dispatch from a live jet and its
    # tangent was dropped -- while `derivative-n`/`taylor` on the SAME body were
    # correct, breaking the documented identity
    # `(derivative f x)` == `(derivative-n f x 1)`. Separately, a derivative that
    # VANISHES because the body never touches the seed came back INEXACT, which
    # silently demoted every exact assembly (divergence, Laplacian, residual)
    # that added it. Values are exact analytic; negative controls pin that
    # exactness stays R7RS contagion and that plain numeric-tower arithmetic is
    # untouched. Both lanes.
    add_test(
        NAME exact_rational_derivative_runtime_smoke
        COMMAND $<TARGET_FILE:eshkol-run>
                -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/exact_rational_derivative_test.esk"
                -L"${CMAKE_CURRENT_BINARY_DIR}"
    )
    set_tests_properties(exact_rational_derivative_runtime_smoke
        PROPERTIES
            TIMEOUT 300
            ENVIRONMENT "ESHKOL_JIT_CACHE=0"
            PASS_REGULAR_EXPRESSION "PASS: exact rationals reach the derivative carrier"
            FAIL_REGULAR_EXPRESSION "FAIL:|TOTAL FAILURES|LLVM module verification failed|fatal signal")
    add_test(
        NAME exact_rational_derivative_aot_smoke
        COMMAND sh -c
            "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/exact_rational_derivative_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/exact_rational_derivative_test.esk' -L'${CMAKE_CURRENT_BINARY_DIR}' && '${CMAKE_CURRENT_BINARY_DIR}/exact_rational_derivative_aot'"
    )
    set_tests_properties(exact_rational_derivative_aot_smoke
        PROPERTIES
            TIMEOUT 600
            PASS_REGULAR_EXPRESSION "PASS: exact rationals reach the derivative carrier"
            FAIL_REGULAR_EXPRESSION "FAIL:|TOTAL FAILURES|LLVM module verification failed|fatal signal")
    # ESH-0412 (ledger SW-150): the full 3x3 nesting matrix of `derivative`,
    # `derivative-n` and `taylor` as outer x inner, with the outer variable
    # reaching the inner pass through a CAPTURED variable rather than through
    # its evaluation point. Five of the nine cells answered a silent 0: the
    # nesting probe only ever inspected the inner POINT, so an enclosing tower
    # met the inner one as a foreign epoch inside the body and was lifted to its
    # constant, dropping the enclosing level's first-order dependence. Exact
    # analytic values at inexact AND exact seeds; the negative controls are the
    # Siskind-Pearlmutter perturbation-confusion cases, which must stay
    # independent. Both lanes.
    add_test(
        NAME nested_operator_matrix_runtime_smoke
        COMMAND $<TARGET_FILE:eshkol-run>
                -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/nested_operator_matrix_test.esk"
                -L"${CMAKE_CURRENT_BINARY_DIR}"
    )
    set_tests_properties(nested_operator_matrix_runtime_smoke
        PROPERTIES
            TIMEOUT 300
            ENVIRONMENT "ESHKOL_JIT_CACHE=0"
            PASS_REGULAR_EXPRESSION "PASS: nested operator matrix"
            FAIL_REGULAR_EXPRESSION "FAIL:|TOTAL FAILURES|LLVM module verification failed|fatal signal")
    add_test(
        NAME nested_operator_matrix_aot_smoke
        COMMAND sh -c
            "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/nested_operator_matrix_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/nested_operator_matrix_test.esk' -L'${CMAKE_CURRENT_BINARY_DIR}' && '${CMAKE_CURRENT_BINARY_DIR}/nested_operator_matrix_aot'"
    )
    set_tests_properties(nested_operator_matrix_aot_smoke
        PROPERTIES
            TIMEOUT 600
            PASS_REGULAR_EXPRESSION "PASS: nested operator matrix"
            FAIL_REGULAR_EXPRESSION "FAIL:|TOTAL FAILURES|LLVM module verification failed|fatal signal")
    # ESH-0394 runtime-property redesign (ledger SW-159, SW-160, SW-161,
    # SW-162): the exact tier used to run a static AST whitelist
    # (`towerSafeExpr`) over the differentiand's body AND its point
    # expression, and fell back to the always-inexact jet path -- discarding
    # an answer that WAS exact at run time -- the instant either one merely
    # looked unprovable: a composed call a few frames deep, a top-level
    # `define`d constant instead of an inline literal, a point built from
    # `(car …)`/`(vector-ref …)`/`(hash-ref …)`/a loop variable, or a
    # function-call/`(compose …)` differentiand (the last of which was a HARD
    # COMPILE FAILURE for `taylor`/`derivative-n`, not just a silent
    # demotion). Exactness is now decided by the point's carrier AT RUN TIME
    # (adExactTowerGate); the static check left in adExactTowerEligible is
    # purely structural (can the function be resolved at all, and can its
    # body be proved NOT to escape to a non-number, e.g. a vector -- the
    # tower has no representation for anything else). Both lanes.
    add_test(
        NAME exactness_runtime_property_runtime_smoke
        COMMAND $<TARGET_FILE:eshkol-run>
                -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/exactness_runtime_property_test.esk"
                -L"${CMAKE_CURRENT_BINARY_DIR}"
    )
    set_tests_properties(exactness_runtime_property_runtime_smoke
        PROPERTIES
            TIMEOUT 300
            ENVIRONMENT "ESHKOL_JIT_CACHE=0"
            PASS_REGULAR_EXPRESSION "PASS: exactness is decided by the carrier at run time"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    add_test(
        NAME exactness_runtime_property_aot_smoke
        COMMAND sh -c
            "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/exactness_runtime_property_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/exactness_runtime_property_test.esk' -L'${CMAKE_CURRENT_BINARY_DIR}' && '${CMAKE_CURRENT_BINARY_DIR}/exactness_runtime_property_aot'"
    )
    set_tests_properties(exactness_runtime_property_aot_smoke
        PROPERTIES
            TIMEOUT 600
            PASS_REGULAR_EXPRESSION "PASS: exactness is decided by the carrier at run time"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    # ESH-0413 (ledger SW-154): differentiation passes nest at any depth and any
    # order. A foreign level is represented as a coefficient of the active one,
    # preserving every enclosing level instead of flattening or refusing it.
    add_test(
        NAME nested_towers_matrix_runtime_smoke
        COMMAND $<TARGET_FILE:eshkol-run>
                -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/nested_towers_matrix_test.esk"
                -L"${CMAKE_CURRENT_BINARY_DIR}"
    )
    set_tests_properties(nested_towers_matrix_runtime_smoke
        PROPERTIES
            TIMEOUT 300
            ENVIRONMENT "ESHKOL_JIT_CACHE=0"
            PASS_REGULAR_EXPRESSION "PASS: nested towers matrix"
            FAIL_REGULAR_EXPRESSION "FAIL:|TOTAL FAILURES|LLVM module verification failed|fatal signal")
    add_test(
        NAME nested_towers_matrix_aot_smoke
        COMMAND sh -c
            "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/nested_towers_matrix_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/nested_towers_matrix_test.esk' -L'${CMAKE_CURRENT_BINARY_DIR}' && '${CMAKE_CURRENT_BINARY_DIR}/nested_towers_matrix_aot'"
    )
    set_tests_properties(nested_towers_matrix_aot_smoke
        PROPERTIES
            TIMEOUT 600
            PASS_REGULAR_EXPRESSION "PASS: nested towers matrix"
            FAIL_REGULAR_EXPRESSION "FAIL:|TOTAL FAILURES|LLVM module verification failed|fatal signal")
    # ADR-0027 (ledger SW-206..SW-209): hessian, jacobian, the exact scalar
    # gradient and a fourth `derivative` level nest like every other pass.
    add_test(
        NAME nested_operator_levels_runtime_smoke
        COMMAND $<TARGET_FILE:eshkol-run>
                -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/nested_operator_levels_test.esk"
                -L"${CMAKE_CURRENT_BINARY_DIR}"
    )
    set_tests_properties(nested_operator_levels_runtime_smoke
        PROPERTIES
            TIMEOUT 300
            ENVIRONMENT "ESHKOL_JIT_CACHE=0"
            PASS_REGULAR_EXPRESSION "PASS: nested operator levels"
            FAIL_REGULAR_EXPRESSION "FAIL:|TOTAL FAILURES|LLVM module verification failed|fatal signal")
    add_test(
        NAME nested_operator_levels_aot_smoke
        COMMAND sh -c
            "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/nested_operator_levels_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/nested_operator_levels_test.esk' -L'${CMAKE_CURRENT_BINARY_DIR}' && '${CMAKE_CURRENT_BINARY_DIR}/nested_operator_levels_aot'"
    )
    set_tests_properties(nested_operator_levels_aot_smoke
        PROPERTIES
            TIMEOUT 600
            PASS_REGULAR_EXPRESSION "PASS: nested operator levels"
            FAIL_REGULAR_EXPRESSION "FAIL:|TOTAL FAILURES|LLVM module verification failed|fatal signal")
    # ESH-0096 (ledger SW-05): differentiating a first-class `gradient` closure
    # again with an enclosing REVERSE pass. `(jacobian (gradient f) point)`
    # answered `#((0))` — silently — where `(hessian f point)` answers `#((12))`
    # on the same build, and SIGBUSed for other shapes: the runtime-closure
    # gradient bitcast its point components to raw doubles, so the outer pass's
    # `ad_node_t*` components became a subnormal. The vector arm now detects an
    # enclosing pass's tape nodes and evaluates the inner gradient FORWARD (the
    # forward-over-reverse composition the direct `hessian` performs), so the
    # curried route answers the Hessian exactly. This asserts every entry
    # against the direct `hessian` on the same build, and checks a point
    # COMPUTED from the outer variables and a point mixing a variable with a
    # value computed from it (ADR-0057).
    add_test(
        NAME ad_curried_gradient_nested_runtime_smoke
        COMMAND $<TARGET_FILE:eshkol-run>
                -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/ad_curried_gradient_nested_test.esk"
                -L"${CMAKE_CURRENT_BINARY_DIR}"
    )
    set_tests_properties(ad_curried_gradient_nested_runtime_smoke
        PROPERTIES
            TIMEOUT 300
            ENVIRONMENT "ESHKOL_JIT_CACHE=0"
            PASS_REGULAR_EXPRESSION "PASS: curried gradient-of-gradient is exact"
            FAIL_REGULAR_EXPRESSION "FAIL:|TOTAL FAILURES|LLVM module verification failed|fatal signal")
    add_test(
        NAME ad_curried_gradient_nested_aot_smoke
        COMMAND sh -c
            "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/ad_curried_gradient_nested_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/ad_curried_gradient_nested_test.esk' -L'${CMAKE_CURRENT_BINARY_DIR}' && '${CMAKE_CURRENT_BINARY_DIR}/ad_curried_gradient_nested_aot'"
    )
    set_tests_properties(ad_curried_gradient_nested_aot_smoke
        PROPERTIES
            TIMEOUT 300
            PASS_REGULAR_EXPRESSION "PASS: curried gradient-of-gradient is exact"
            FAIL_REGULAR_EXPRESSION "FAIL:|TOTAL FAILURES|LLVM module verification failed|fatal signal")
    add_test(
        NAME ad_forward_over_reverse_runtime_smoke
        COMMAND $<TARGET_FILE:eshkol-run>
                -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/forward_over_reverse_test.esk"
                -L"${CMAKE_CURRENT_BINARY_DIR}"
    )
    set_tests_properties(ad_forward_over_reverse_runtime_smoke
        PROPERTIES
            TIMEOUT 300
            ENVIRONMENT "ESHKOL_JIT_CACHE=0"
            PASS_REGULAR_EXPRESSION "Failed: 0"
            FAIL_REGULAR_EXPRESSION "FAIL|LLVM module verification failed|fatal signal")
    add_test(
        NAME ad_forward_over_reverse_aot_smoke
        COMMAND sh -c
            "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/ad_forward_over_reverse_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/forward_over_reverse_test.esk' -L'${CMAKE_CURRENT_BINARY_DIR}' && '${CMAKE_CURRENT_BINARY_DIR}/ad_forward_over_reverse_aot'"
    )
    set_tests_properties(ad_forward_over_reverse_aot_smoke
        PROPERTIES
            TIMEOUT 300
            PASS_REGULAR_EXPRESSION "Failed: 0"
            FAIL_REGULAR_EXPRESSION "FAIL|LLVM module verification failed|fatal signal")
    add_test(
        NAME tape_release_escape_runtime_smoke
        COMMAND $<TARGET_FILE:eshkol-run>
                -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/tape_release_escape_test.esk"
                -L"${CMAKE_CURRENT_BINARY_DIR}"
    )
    set_tests_properties(tape_release_escape_runtime_smoke
        PROPERTIES
            TIMEOUT 300
            ENVIRONMENT "ESHKOL_JIT_CACHE=0"
            PASS_REGULAR_EXPRESSION "PASS: tape release preserves escaped user values"
            FAIL_REGULAR_EXPRESSION "FAIL:|fatal signal")
    add_test(
        NAME tape_release_escape_aot_smoke
        COMMAND sh -c
            "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/tape_release_escape_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/tape_release_escape_test.esk' -L'${CMAKE_CURRENT_BINARY_DIR}' && '${CMAKE_CURRENT_BINARY_DIR}/tape_release_escape_aot'"
    )
    set_tests_properties(tape_release_escape_aot_smoke
        PROPERTIES
            TIMEOUT 300
            PASS_REGULAR_EXPRESSION "PASS: tape release preserves escaped user values"
            FAIL_REGULAR_EXPRESSION "FAIL:|fatal signal")

    # ledger SW-158: comparisons and branch selection inside a differentiand
    # (`<`/`>`/`<=`/`>=`/`=`, `min`/`max`/`abs`, and `if`/`cond`/`case`/
    # `when`/`unless`) must dispatch on the AD CARRIER's primal, no matter
    # what the OTHER operand's exactness is. A differentiand branching on a
    # comparison of the differentiation variable against an exact rational
    # literal answered a silent 0 from `derivative`, `derivative-n` and
    # `taylor` (even the value coefficient of `taylor`) because
    # ArithmeticCodegen::compare() tested bignum/rational BEFORE the AD
    # carrier — the opposite of the ESH-0410 order `+`/`-`/`*`/`/`/`expt`
    # already use. Covers all five comparison predicates on both operand
    # orders, min/max/abs kinks, every branching form, exact and inexact
    # seeds, derivative/derivative-n/taylor/gradient, and negative controls
    # pinning that a genuinely constant branch still differentiates to
    # EXACT 0. Both lanes.
    add_test(
        NAME conditional_differentiand_runtime_smoke
        COMMAND $<TARGET_FILE:eshkol-run>
                -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/conditional_differentiand_test.esk"
                -L"${CMAKE_CURRENT_BINARY_DIR}"
    )
    set_tests_properties(conditional_differentiand_runtime_smoke
        PROPERTIES
            TIMEOUT 300
            ENVIRONMENT "ESHKOL_JIT_CACHE=0"
            PASS_REGULAR_EXPRESSION "PASS: conditional differentiand"
            FAIL_REGULAR_EXPRESSION "FAIL:|TOTAL FAILURES|LLVM module verification failed|fatal signal")
    add_test(
        NAME conditional_differentiand_aot_smoke
        COMMAND sh -c
            "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/conditional_differentiand_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/conditional_differentiand_test.esk' -L'${CMAKE_CURRENT_BINARY_DIR}' && '${CMAKE_CURRENT_BINARY_DIR}/conditional_differentiand_aot'"
    )
    set_tests_properties(conditional_differentiand_aot_smoke
        PROPERTIES
            TIMEOUT 600
            PASS_REGULAR_EXPRESSION "PASS: conditional differentiand"
            FAIL_REGULAR_EXPRESSION "FAIL:|TOTAL FAILURES|LLVM module verification failed|fatal signal")
    # ESH-0360 (found by the P8 escape-closure binding-form generator): the
    # vector-field AD operators (jacobian/divergence/curl) SIGSEGV'd at a (list …)
    # point — the #343 cons→svec point normalization was applied to gradient/
    # hessian/laplacian but not to the field operators. Assert every field op at a
    # (list …) point equals its closed form AND the identical (vector …) point,
    # on both the JIT and the AOT lanes.
    add_test(
        NAME field_ops_list_point_runtime_smoke
        COMMAND $<TARGET_FILE:eshkol-run>
                -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/autodiff/field_ops_list_point_test.esk"
                -L"${CMAKE_CURRENT_BINARY_DIR}"
    )
    set_tests_properties(field_ops_list_point_runtime_smoke
        PROPERTIES
            TIMEOUT 300
            PASS_REGULAR_EXPRESSION "PASS: field ops at list point match closed forms and vector point"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    add_test(
        NAME field_ops_list_point_aot_smoke
        COMMAND sh -c
            "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/field_ops_list_point_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/autodiff/field_ops_list_point_test.esk' && '${CMAKE_CURRENT_BINARY_DIR}/field_ops_list_point_aot'"
    )
    set_tests_properties(field_ops_list_point_aot_smoke
        PROPERTIES
            TIMEOUT 300
            PASS_REGULAR_EXPRESSION "PASS: field ops at list point match closed forms and vector point"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    # LE-12 — `curl` over every documented FIELD shape (the companion to the
    # point-shape coverage above). The Jacobian's OUTPUT dispatch had the mirror
    # image of the #343 defect: a (list …) RETURN was a cons cell read as a
    # tensor, so the documented list-returning field SIGSEGV'd; the two engines
    # also disagreed on the field's arity, so an N-parameter field failed the
    # LLVM verifier here while the documented arity-1 field was uncallable on
    # the VM. Asserts closed-form agreement across vector/list returns, arity-1
    # and arity-N fields, every point spelling, the published doc examples, and
    # the n=2 2-form, on both the JIT and the AOT lanes. FAIL_REGULAR_EXPRESSION
    # carries "fatal signal" so the original crash cannot come back green.
    add_test(
        NAME curl_field_shapes_runtime_smoke
        COMMAND $<TARGET_FILE:eshkol-run>
                -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/autodiff/curl_field_shapes_test.esk"
                -L"${CMAKE_CURRENT_BINARY_DIR}"
    )
    set_tests_properties(curl_field_shapes_runtime_smoke
        PROPERTIES
            TIMEOUT 300
            PASS_REGULAR_EXPRESSION "PASS: curl matches its closed form on every documented field and point shape"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    add_test(
        NAME curl_field_shapes_aot_smoke
        COMMAND sh -c
            "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/curl_field_shapes_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/autodiff/curl_field_shapes_test.esk' && '${CMAKE_CURRENT_BINARY_DIR}/curl_field_shapes_aot'"
    )
    set_tests_properties(curl_field_shapes_aot_smoke
        PROPERTIES
            TIMEOUT 300
            PASS_REGULAR_EXPRESSION "PASS: curl matches its closed form on every documented field and point shape"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    # R7RS 5.3.1: a later top-level define wins. The regression covers, on both
    # the JIT and the AOT lane: value-then-procedure, procedure-then-value,
    # procedure-then-procedure at the same and at a different arity, a forward
    # reference from a body compiled before the redefinition (tail and non-tail),
    # a call written between the two definitions seeing the earlier one, and a
    # self-recursive redefinition. Before the fix the first case died with
    # "variable 'g' is not a procedure", the forward references froze on the
    # first definition, and the intervening call ran the later one.
    add_test(
        NAME toplevel_redefinition_runtime_smoke
        COMMAND $<TARGET_FILE:eshkol-run>
                -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/features/toplevel_redefinition_test.esk"
                -L"${CMAKE_CURRENT_BINARY_DIR}"
    )
    set_tests_properties(toplevel_redefinition_runtime_smoke
        PROPERTIES
            TIMEOUT 300
            PASS_REGULAR_EXPRESSION "PASS: r7rs-toplevel-redefinition"
            FAIL_REGULAR_EXPRESSION "FAIL:|Error: variable|LLVM module verification failed|fatal signal")
    add_test(
        NAME toplevel_redefinition_aot_smoke
        COMMAND sh -c
            "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/toplevel_redefinition_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/features/toplevel_redefinition_test.esk' && '${CMAKE_CURRENT_BINARY_DIR}/toplevel_redefinition_aot'"
    )
    set_tests_properties(toplevel_redefinition_aot_smoke
        PROPERTIES
            TIMEOUT 300
            PASS_REGULAR_EXPRESSION "PASS: r7rs-toplevel-redefinition"
            FAIL_REGULAR_EXPRESSION "FAIL:|Error: variable|LLVM module verification failed|fatal signal")

    # R7RS 5.3.1, the other direction: once a procedure name has been redefined
    # to a number, calling it must be REJECTED, not silently dispatched to the
    # stale procedure. Require both the diagnostic and exit status 1.
    add_test(
        NAME toplevel_redefinition_not_procedure_runtime_smoke
        COMMAND sh -c
            "'$<TARGET_FILE:eshkol-run>' -r '${CMAKE_CURRENT_SOURCE_DIR}/tests/backend/toplevel_redefinition_not_procedure_test.esk' -L'${CMAKE_CURRENT_BINARY_DIR}' 2>&1"
    )
    set_tests_properties(toplevel_redefinition_not_procedure_runtime_smoke
        PROPERTIES ESHKOL_EXPECTED_EXIT 1
            TIMEOUT 300
            PASS_REGULAR_EXPRESSION "Error: variable .redefined-to-a-number. is not a procedure"
            FAIL_REGULAR_EXPRESSION "UNREACHABLE|LLVM module verification failed|fatal signal")
    add_test(
        NAME toplevel_redefinition_not_procedure_aot_smoke
        COMMAND sh -c
            "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/toplevel_redefinition_not_procedure_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/backend/toplevel_redefinition_not_procedure_test.esk' && '${CMAKE_CURRENT_BINARY_DIR}/toplevel_redefinition_not_procedure_aot' 2>&1"
    )
    set_tests_properties(toplevel_redefinition_not_procedure_aot_smoke
        PROPERTIES ESHKOL_EXPECTED_EXIT 1
            TIMEOUT 300
            PASS_REGULAR_EXPRESSION "Error: variable .redefined-to-a-number. is not a procedure"
            FAIL_REGULAR_EXPRESSION "UNREACHABLE|LLVM module verification failed|fatal signal")

    # Tape-retained AD nodes vs. per-iteration reclamation.
    #
    # ESH-0214e runs an escape-analysed loop body inside a nursery region that is
    # arena_reset() at every TCO back edge. AD nodes created in the body were
    # allocated from that nursery while the tape recording them lived outside it,
    # so the reset recycled them and the next iteration reallocated at the same
    # addresses — every earlier node's parents resolved to the FINAL iteration's
    # subgraph. Reverse-mode gradients through a vector filled by vector-set! in
    # a loop therefore returned the row for the last element written, for every
    # element read, with exact primals and exit 0. Pins the minimal shape, a
    # composed vector field against its closed-form Jacobian, and row-index
    # sensitivity through a mutable selector, on both the JIT and AOT lanes.
    add_test(
        NAME tape_nursery_attribution_runtime_smoke
        COMMAND $<TARGET_FILE:eshkol-run>
                -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/autodiff/tape_nursery_attribution_test.esk"
                -L"${CMAKE_CURRENT_BINARY_DIR}"
    )
    set_tests_properties(tape_nursery_attribution_runtime_smoke
        PROPERTIES
            TIMEOUT 300
            PASS_REGULAR_EXPRESSION "PASS: tape-retained AD nodes survive per-iteration reclamation"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    add_test(
        NAME tape_nursery_attribution_aot_smoke
        COMMAND sh -c
            "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/tape_nursery_attribution_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/autodiff/tape_nursery_attribution_test.esk' -L'${CMAKE_CURRENT_BINARY_DIR}' && '${CMAKE_CURRENT_BINARY_DIR}/tape_nursery_attribution_aot'"
    )
    set_tests_properties(tape_nursery_attribution_aot_smoke
        PROPERTIES
            TIMEOUT 300
            PASS_REGULAR_EXPRESSION "PASS: tape-retained AD nodes survive per-iteration reclamation"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    # Runtime-closure gradient arity spread (the #398 retro-catch).
    #
    # The spread is emitted once per module, out of line; before that it was
    # inlined per gradient site and clamped at the closure dispatcher's static
    # argument arm count, so arity 17-32 reached through a wrapper was SIGSEGV /
    # a silent all-zero gradient / a type error -- every one of them inside the
    # declared ceiling of 32. The test was executed ONLY by
    # scripts/run_autodiff_tests.sh's glob, which emits no ICC trace and is
    # referenced by no oracle criterion, so the retro-catch had no gate teeth.
    # It is a CTest gate here, and scripts/run_ctest_gate.sh rolls it up into
    # the `runtime_closure_arity_spread_gate` event the release oracle reads.
    # The pre-fix build DIES at check 19 rather than printing a FAIL, which is
    # why the summary line -- not the absence of "FAIL:" -- is the pass anchor.
    add_test(
        NAME runtime_closure_arity_spread_runtime_smoke
        COMMAND $<TARGET_FILE:eshkol-run>
                -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/autodiff/runtime_closure_arity_spread_test.esk"
                -L"${CMAKE_CURRENT_BINARY_DIR}"
    )
    set_tests_properties(runtime_closure_arity_spread_runtime_smoke
        PROPERTIES
            TIMEOUT 600
            PASS_REGULAR_EXPRESSION "PASS: runtime-closure gradient arity spread"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    add_test(
        NAME runtime_closure_arity_spread_aot_smoke
        COMMAND sh -c
            "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/runtime_closure_arity_spread_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/autodiff/runtime_closure_arity_spread_test.esk' -L'${CMAKE_CURRENT_BINARY_DIR}' && '${CMAKE_CURRENT_BINARY_DIR}/runtime_closure_arity_spread_aot'"
    )
    set_tests_properties(runtime_closure_arity_spread_aot_smoke
        PROPERTIES
            TIMEOUT 900
            PASS_REGULAR_EXPRESSION "PASS: runtime-closure gradient arity spread"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    # Tensor-operand and checkpoint-resume hardening.
    #
    # (1) `embedding` reinterpreted its index/weight operands as tensors without
    #     looking at what they actually were, so a computed Scheme vector had its
    #     length read as the dimensions pointer -> SIGSEGV near a null address,
    #     while a `#(...)` literal "worked" only because that form parses to a
    #     tensor. Index range and weight rank were also unchecked/uncatchable.
    #     Covered directly AND through a loaded module, since a cross-module call
    #     resolves through a separately synthesized signature.
    #
    # (2) A tensor element slot holds either an f64 bit pattern or a reverse-mode
    #     tape-node pointer, and the read guessed which from the bits — a zero
    #     IEEE-754 exponent field meant "pointer". Every SUBNORMAL double has one,
    #     so resumed optimizer state (which decays through the subnormal range as
    #     a matter of course) was dereferenced as an address and faulted at its
    #     own value. Both lanes for every case: the fault only reproduced under
    #     optimized AOT for the reporter, and only after a checkpoint resume.
    add_test(
        NAME embedding_operand_matrix_runtime_smoke
        COMMAND $<TARGET_FILE:eshkol-run>
                -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/tensor/embedding_operand_matrix_test.esk"
                -L"${CMAKE_CURRENT_BINARY_DIR}"
    )
    set_tests_properties(embedding_operand_matrix_runtime_smoke
        PROPERTIES
            TIMEOUT 300
            PASS_REGULAR_EXPRESSION "PASS: embedding classifies index operands by runtime value"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    add_test(
        NAME embedding_operand_matrix_aot_smoke
        COMMAND sh -c
            "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/embedding_operand_matrix_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/tensor/embedding_operand_matrix_test.esk' && '${CMAKE_CURRENT_BINARY_DIR}/embedding_operand_matrix_aot'"
    )
    set_tests_properties(embedding_operand_matrix_aot_smoke
        PROPERTIES
            TIMEOUT 300
            PASS_REGULAR_EXPRESSION "PASS: embedding classifies index operands by runtime value"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    add_test(
        NAME embedding_operand_via_module_runtime_smoke
        COMMAND sh -c
            "cd '${CMAKE_CURRENT_SOURCE_DIR}' && '$<TARGET_FILE:eshkol-run>' -r tests/tensor/embedding_operand_via_module_test.esk -L'${CMAKE_CURRENT_BINARY_DIR}'"
    )
    set_tests_properties(embedding_operand_via_module_runtime_smoke
        PROPERTIES
            TIMEOUT 300
            PASS_REGULAR_EXPRESSION "PASS: cross-module embedding classifies index operands by runtime value"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    add_test(
        NAME embedding_operand_via_module_aot_smoke
        COMMAND sh -c
            "cd '${CMAKE_CURRENT_SOURCE_DIR}' && '$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/embedding_operand_via_module_aot' tests/tensor/embedding_operand_via_module_test.esk && '${CMAKE_CURRENT_BINARY_DIR}/embedding_operand_via_module_aot'"
    )
    set_tests_properties(embedding_operand_via_module_aot_smoke
        PROPERTIES
            TIMEOUT 300
            PASS_REGULAR_EXPRESSION "PASS: cross-module embedding classifies index operands by runtime value"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    add_test(
        NAME subnormal_tensor_element_runtime_smoke
        COMMAND sh -c
            "cd '${CMAKE_CURRENT_BINARY_DIR}' && '$<TARGET_FILE:eshkol-run>' -r '${CMAKE_CURRENT_SOURCE_DIR}/tests/tensor/subnormal_tensor_element_test.esk' -L'${CMAKE_CURRENT_BINARY_DIR}'"
    )
    set_tests_properties(subnormal_tensor_element_runtime_smoke
        PROPERTIES
            TIMEOUT 300
            PASS_REGULAR_EXPRESSION "PASS: subnormal tensor elements survive reads, checkpoints and AD"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    add_test(
        NAME subnormal_tensor_element_aot_smoke
        COMMAND sh -c
            "cd '${CMAKE_CURRENT_BINARY_DIR}' && '$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/subnormal_tensor_element_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/tensor/subnormal_tensor_element_test.esk' && '${CMAKE_CURRENT_BINARY_DIR}/subnormal_tensor_element_aot'"
    )
    set_tests_properties(subnormal_tensor_element_aot_smoke
        PROPERTIES
            TIMEOUT 300
            PASS_REGULAR_EXPRESSION "PASS: subnormal tensor elements survive reads, checkpoints and AD"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    add_test(
        NAME checkpoint_resume_training_runtime_smoke
        COMMAND sh -c
            "cd '${CMAKE_CURRENT_BINARY_DIR}' && '$<TARGET_FILE:eshkol-run>' -r '${CMAKE_CURRENT_SOURCE_DIR}/tests/tensor/checkpoint_resume_training_test.esk' -L'${CMAKE_CURRENT_BINARY_DIR}'"
    )
    set_tests_properties(checkpoint_resume_training_runtime_smoke
        PROPERTIES
            TIMEOUT 600
            PASS_REGULAR_EXPRESSION "PASS: resumed model takes another reverse-mode training step"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    add_test(
        NAME checkpoint_resume_training_aot_smoke
        COMMAND sh -c
            "cd '${CMAKE_CURRENT_BINARY_DIR}' && '$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/checkpoint_resume_training_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/tensor/checkpoint_resume_training_test.esk' && '${CMAKE_CURRENT_BINARY_DIR}/checkpoint_resume_training_aot'"
    )
    set_tests_properties(checkpoint_resume_training_aot_smoke
        PROPERTIES
            TIMEOUT 600
            PASS_REGULAR_EXPRESSION "PASS: resumed model takes another reverse-mode training step"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    add_test(
        NAME diff_control_flow_runtime_smoke
        COMMAND $<TARGET_FILE:eshkol-run>
                -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/diff_control_flow_test.esk"
                -L"${CMAKE_CURRENT_BINARY_DIR}"
    )
    set_tests_properties(diff_control_flow_runtime_smoke
        PROPERTIES
            TIMEOUT 300
            PASS_REGULAR_EXPRESSION "PASS: diff-control-flow"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    add_test(
        NAME tensor_tower_runtime_smoke
        COMMAND $<TARGET_FILE:eshkol-run>
                -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/tensor_tower_test.esk"
                -L"${CMAKE_CURRENT_BINARY_DIR}"
    )
    set_tests_properties(tensor_tower_runtime_smoke
        PROPERTIES
            TIMEOUT 300
            PASS_REGULAR_EXPRESSION "PASS: tensor_tower_test"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    add_test(
        NAME taylor_numerics_runtime_smoke
        COMMAND $<TARGET_FILE:eshkol-run>
                -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/taylor_numerics_test.esk"
                -L"${CMAKE_CURRENT_BINARY_DIR}"
    )
    set_tests_properties(taylor_numerics_runtime_smoke
        PROPERTIES
            TIMEOUT 300
            ENVIRONMENT "${STDLIB_CODEGEN_ENV}"
            PASS_REGULAR_EXPRESSION "PASS: tower user-numerics"
            FAIL_REGULAR_EXPRESSION "FAIL |LLVM module verification failed|fatal signal")
    # ESH-0196 (P11) in the AOT lane. The file's own header says "Runs
    # identically under -r (JIT) and AOT", but only the JIT lane was ever
    # registered -- and the AOT lane is the one that reaches codegen with the
    # exact point as a compiled literal rather than a JIT-resident value, which
    # is precisely the axis on which the exact tier can diverge (see the
    # exact_point_ad both-lanes note above, which found that class).
    add_test(
        NAME taylor_numerics_aot_smoke
        COMMAND sh -c
            "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/taylor_numerics_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/taylor_numerics_test.esk' -L'${CMAKE_CURRENT_BINARY_DIR}' && '${CMAKE_CURRENT_BINARY_DIR}/taylor_numerics_aot'"
    )
    set_tests_properties(taylor_numerics_aot_smoke
        PROPERTIES
            TIMEOUT 600
            ENVIRONMENT "${STDLIB_CODEGEN_ENV}"
            PASS_REGULAR_EXPRESSION "PASS: tower user-numerics"
            FAIL_REGULAR_EXPRESSION "FAIL |LLVM module verification failed|fatal signal")
    # ESH-0186 (P1) / ESH-0187 (P2): the BASE runtime Taylor tower and the
    # literal-K monomorphized tower that must stay bit-identical to it. Both
    # files existed since the P1/P2 waves and were run by NOTHING -- tests/ad/
    # is not globbed by scripts/run_autodiff_tests.sh (tests/autodiff/ only) --
    # so the substrate under the exact-coefficient tier (P6), the seed tangent
    # (P5) and the user numerics (P11) was the one layer with no gate. Both
    # lanes, for the same reason the exact tiers gate in both.
    add_test(
        NAME taylor_tower_runtime_smoke
        COMMAND $<TARGET_FILE:eshkol-run>
                -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/taylor_tower_test.esk"
                -L"${CMAKE_CURRENT_BINARY_DIR}"
    )
    set_tests_properties(taylor_tower_runtime_smoke
        PROPERTIES
            TIMEOUT 300
            ENVIRONMENT "${STDLIB_CODEGEN_ENV}"
            PASS_REGULAR_EXPRESSION "PASS: taylor tower "
            FAIL_REGULAR_EXPRESSION "FAIL |LLVM module verification failed|fatal signal")
    add_test(
        NAME taylor_tower_aot_smoke
        COMMAND sh -c
            "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/taylor_tower_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/taylor_tower_test.esk' -L'${CMAKE_CURRENT_BINARY_DIR}' && '${CMAKE_CURRENT_BINARY_DIR}/taylor_tower_aot'"
    )
    set_tests_properties(taylor_tower_aot_smoke
        PROPERTIES
            TIMEOUT 600
            ENVIRONMENT "${STDLIB_CODEGEN_ENV}"
            PASS_REGULAR_EXPRESSION "PASS: taylor tower "
            FAIL_REGULAR_EXPRESSION "FAIL |LLVM module verification failed|fatal signal")
    add_test(
        NAME taylor_tower_mono_runtime_smoke
        COMMAND $<TARGET_FILE:eshkol-run>
                -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/taylor_tower_mono_test.esk"
                -L"${CMAKE_CURRENT_BINARY_DIR}"
    )
    set_tests_properties(taylor_tower_mono_runtime_smoke
        PROPERTIES
            TIMEOUT 300
            ENVIRONMENT "${STDLIB_CODEGEN_ENV}"
            PASS_REGULAR_EXPRESSION "PASS: taylor tower mono==runtime"
            FAIL_REGULAR_EXPRESSION "FAIL |LLVM module verification failed|fatal signal")
    add_test(
        NAME taylor_tower_mono_aot_smoke
        COMMAND sh -c
            "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/taylor_tower_mono_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/taylor_tower_mono_test.esk' -L'${CMAKE_CURRENT_BINARY_DIR}' && '${CMAKE_CURRENT_BINARY_DIR}/taylor_tower_mono_aot'"
    )
    set_tests_properties(taylor_tower_mono_aot_smoke
        PROPERTIES
            TIMEOUT 600
            ENVIRONMENT "${STDLIB_CODEGEN_ENV}"
            PASS_REGULAR_EXPRESSION "PASS: taylor tower mono==runtime"
            FAIL_REGULAR_EXPRESSION "FAIL |LLVM module verification failed|fatal signal")
    add_test(
        NAME taylor_models_runtime_smoke
        COMMAND $<TARGET_FILE:eshkol-run>
                -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/taylor_models_test.esk"
                -L"${CMAKE_CURRENT_BINARY_DIR}"
    )
    set_tests_properties(taylor_models_runtime_smoke
        PROPERTIES
            TIMEOUT 300
            PASS_REGULAR_EXPRESSION "PASS: taylor_models_test"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    # ESH certified-enclosures: core.ad.rigorous_interval / core.ad.
    # rigorous_taylor_models (directed rounding + proof-backed remainders,
    # layered beneath the validated core.ad.interval / core.ad.
    # taylor_models this file also checks stay unchanged by default). JIT
    # and AOT here; tests/vm_parity/corpus/78_certified_enclosures.esk
    # carries the VM-parity leg (run_vm_parity.sh, not CTest).
    add_test(
        NAME certified_enclosures_runtime_smoke
        COMMAND $<TARGET_FILE:eshkol-run>
                -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/certified_enclosures_test.esk"
                -L"${CMAKE_CURRENT_BINARY_DIR}"
    )
    set_tests_properties(certified_enclosures_runtime_smoke
        PROPERTIES
            TIMEOUT 300
            PASS_REGULAR_EXPRESSION "PASS: certified_enclosures_test"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    add_test(
        NAME certified_enclosures_aot_smoke
        COMMAND sh -c
            "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/certified_enclosures_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/certified_enclosures_test.esk' -L'${CMAKE_CURRENT_BINARY_DIR}' && '${CMAKE_CURRENT_BINARY_DIR}/certified_enclosures_aot'"
    )
    set_tests_properties(certified_enclosures_aot_smoke
        PROPERTIES
            TIMEOUT 300
            PASS_REGULAR_EXPRESSION "PASS: certified_enclosures_test"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    # ADR-0050 rigorous numerics: directed rounding as the core.ad.interval
    # default, interval Taylor jets / gradients, certified sup/inf over
    # parameter boxes, torus fields with exact Haar means, interval and
    # Taylor-model element tensors, all against exact rational ground truth.
    # JIT and AOT here; tests/vm_parity/corpus/102_rigorous_numerics.esk
    # carries the VM-parity leg (run_vm_parity.sh).
    add_test(
        NAME rigorous_numerics_runtime_smoke
        COMMAND $<TARGET_FILE:eshkol-run>
                -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/rigorous_numerics_test.esk"
                -L"${CMAKE_CURRENT_BINARY_DIR}"
    )
    set_tests_properties(rigorous_numerics_runtime_smoke
        PROPERTIES
            TIMEOUT 600
            PASS_REGULAR_EXPRESSION "PASS: rigorous_numerics_test"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    add_test(
        NAME rigorous_numerics_aot_smoke
        COMMAND sh -c
            "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/rigorous_numerics_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/rigorous_numerics_test.esk' -L'${CMAKE_CURRENT_BINARY_DIR}' && '${CMAKE_CURRENT_BINARY_DIR}/rigorous_numerics_aot'"
    )
    set_tests_properties(rigorous_numerics_aot_smoke
        PROPERTIES
            TIMEOUT 600
            PASS_REGULAR_EXPRESSION "PASS: rigorous_numerics_test"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    # ADR-0050 v1.4.1 validated ODE enclosures & Moore-Skelboe global minimization
    add_test(
        NAME validated_ode_runtime_smoke
        COMMAND $<TARGET_FILE:eshkol-run>
                -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/validated_ode_test.esk"
                -L"${CMAKE_CURRENT_BINARY_DIR}"
    )
    set_tests_properties(validated_ode_runtime_smoke
        PROPERTIES
            TIMEOUT 300
            PASS_REGULAR_EXPRESSION "PASS: validated_ode_test"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    add_test(
        NAME validated_ode_aot_smoke
        COMMAND sh -c
            "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/validated_ode_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/validated_ode_test.esk' -L'${CMAKE_CURRENT_BINARY_DIR}' && '${CMAKE_CURRENT_BINARY_DIR}/validated_ode_aot'"
    )
    set_tests_properties(validated_ode_aot_smoke
        PROPERTIES
            TIMEOUT 300
            PASS_REGULAR_EXPRESSION "PASS: validated_ode_test"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    # Sparse signed rows -> tensor changes -> finite matrix-product updates.
    # Both legs import the module from this checkout, never the installed lib/.
    add_test(
        NAME dbsp_tensor_runtime_smoke
        COMMAND $<TARGET_FILE:eshkol-run>
                -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/dbsp_tensor_test.esk"
                -L"${CMAKE_CURRENT_BINARY_DIR}"
    )
    add_test(
        NAME dbsp_tensor_aot_smoke
        COMMAND sh -c
            "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/dbsp_tensor_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/dbsp_tensor_test.esk' -L'${CMAKE_CURRENT_BINARY_DIR}' && '${CMAKE_CURRENT_BINARY_DIR}/dbsp_tensor_aot'"
    )
    set_tests_properties(dbsp_tensor_runtime_smoke dbsp_tensor_aot_smoke
        PROPERTIES
            TIMEOUT 300
            ENVIRONMENT "${STDLIB_CODEGEN_ENV};ESHKOL_JIT_CACHE=0"
            PASS_REGULAR_EXPRESSION "PASS: dbsp_tensor_test"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    # ADR-0034 v1.4.1: core.dbsp.ring_zset + core.symbolic ring-carrier fields
    add_test(
        NAME dbsp_ring_zset_runtime_smoke
        COMMAND $<TARGET_FILE:eshkol-run>
                -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/dbsp_ring_zset_test.esk"
                -L"${CMAKE_CURRENT_BINARY_DIR}"
    )
    add_test(
        NAME dbsp_ring_zset_aot_smoke
        COMMAND sh -c
            "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/dbsp_ring_zset_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/dbsp_ring_zset_test.esk' -L'${CMAKE_CURRENT_BINARY_DIR}' && '${CMAKE_CURRENT_BINARY_DIR}/dbsp_ring_zset_aot'"
    )
    set_tests_properties(dbsp_ring_zset_runtime_smoke dbsp_ring_zset_aot_smoke
        PROPERTIES
            TIMEOUT 300
            ENVIRONMENT "${STDLIB_CODEGEN_ENV};ESHKOL_JIT_CACHE=0"
            PASS_REGULAR_EXPRESSION "PASS: dbsp_ring_zset_test"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    # These runtime tests import modules from the source-tree standard library.
    # `-L` is a native linker search path; it is not an Eshkol module path.
    # Keep the test environment explicit so CTest exercises the same modules as
    # direct source-tree invocations.
    set_tests_properties(
        autodiff_tensor_reductions_runtime_smoke
        ad_structural_int_guard_runtime_smoke
        guw_multivariate_runtime_smoke
        sparse_tensors_runtime_smoke
        reverse_over_taylor_runtime_smoke
        checkpointed_reverse_runtime_smoke
        diff_control_flow_runtime_smoke
        tensor_tower_runtime_smoke
        taylor_numerics_runtime_smoke
        taylor_models_runtime_smoke
        certified_enclosures_runtime_smoke
        PROPERTIES
            ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib")
    # Every tensor operand is classified by its runtime tag before the op reads
    # the struct: a 1-D data operand accepts a numeric vector/list and coerces,
    # an operand written in place and a matrix operand reject a collection, and
    # an axis that addresses no reducible dimension raises. Before this, each of
    # these was a SIGSEGV or a fabricated value — see the test header for the
    # measured before-values. Gated in both JIT and AOT.
    add_test(
        NAME tensor_operand_classification_runtime_smoke
        COMMAND $<TARGET_FILE:eshkol-run>
                -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/ml/tensor_operand_classification_test.esk"
                -L"${CMAKE_CURRENT_BINARY_DIR}"
    )
    set_tests_properties(tensor_operand_classification_runtime_smoke
        PROPERTIES
            TIMEOUT 300
            PASS_REGULAR_EXPRESSION "ALL TESTS PASSED"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    # Parameterised tensor/ML builtins must use the scalar the caller supplied.
    # Three measured silent-wrong defects on the v1.3.5 candidate: leaky-relu
    # discarded its alpha for the 0.01 default; focal-loss did not reduce to
    # cross-entropy at gamma = 0 (5.407818755714168 against 0.41703001627783376)
    # because its base term skipped the softmax; and an INTEGRAL scalar arriving
    # through a function parameter was bit-cast instead of converted, so
    # (define (w s) (linear-warmup-lr 0.001 s 1000)) (w 500) answered 0 where
    # the literal call answers 5e-04 -- the same class also hit elu, huber-loss,
    # linspace and exponential-decay-lr. Native-only: the bytecode VM implements
    # neither a two-argument leaky-relu nor focal-loss nor the LR schedulers
    # ("undefined variable"), so there is no VM leg to gate.
    add_test(
        NAME parameterised_scalar_arguments_runtime_smoke
        COMMAND $<TARGET_FILE:eshkol-run>
                -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/ml/parameterised_scalar_arguments_test.esk"
                -L"${CMAKE_CURRENT_BINARY_DIR}"
    )
    set_tests_properties(parameterised_scalar_arguments_runtime_smoke
        PROPERTIES
            TIMEOUT 300
            ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib"
            PASS_REGULAR_EXPRESSION "ALL TESTS PASSED"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    add_test(
        NAME parameterised_scalar_arguments_aot_smoke
        COMMAND sh -c
            "cd '${CMAKE_CURRENT_BINARY_DIR}' && '$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/parameterised_scalar_arguments_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/ml/parameterised_scalar_arguments_test.esk' -L'${CMAKE_CURRENT_BINARY_DIR}' && '${CMAKE_CURRENT_BINARY_DIR}/parameterised_scalar_arguments_aot'"
    )
    set_tests_properties(parameterised_scalar_arguments_aot_smoke
        PROPERTIES
            TIMEOUT 300
            ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib"
            PASS_REGULAR_EXPRESSION "ALL TESTS PASSED"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    # core.ml.diffopt (ADR-0031): blackbox solver, perturbed-optimizer,
    # Fenchel-Young, implicit-differentiation and sparsemax/softmax pullbacks,
    # each checked against an exact closed form, exact rationals or a central
    # difference. Seeded noise makes the Monte Carlo checks deterministic, so
    # the JIT and AOT legs see the same draws.
    add_test(
        NAME diffopt_runtime_smoke
        COMMAND $<TARGET_FILE:eshkol-run>
                -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/ml/diffopt_test.esk"
                -L"${CMAKE_CURRENT_BINARY_DIR}"
    )
    add_test(
        NAME diffopt_aot_smoke
        COMMAND sh -c
            "cd '${CMAKE_CURRENT_BINARY_DIR}' && '$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/diffopt_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/ml/diffopt_test.esk' -L'${CMAKE_CURRENT_BINARY_DIR}' && '${CMAKE_CURRENT_BINARY_DIR}/diffopt_aot'"
    )
    set_tests_properties(diffopt_runtime_smoke diffopt_aot_smoke
        PROPERTIES
            TIMEOUT 300
            ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib"
            PASS_REGULAR_EXPRESSION "ALL TESTS PASSED"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    # A libm math symbol must not bind to an unrelated symbol of the same name.
    # Measured on the v1.3.5 candidate: `(elu t 2)` followed by `(exp -2.0)` in
    # one program killed the COMPILER with SIGSEGV at address 0x10 -- a null
    # FunctionType inside llvm::CallInst::Create -- while each half alone was
    # correct. Six activation lowerings (elu/selu/celu/silu/mish/softplus)
    # materialised `exp` by bare module name, and `exp` was the one libm entry
    # BuiltinFactoryCodegen never pre-declared, so the shared function_table had
    # no row for it and operator[] inserted a null the scalar path then called.
    # The shadow file is the other half of the same hole: a user's own
    # `(define (exp x) ...)` was what the activation found and called through the
    # tagged-value ABI ("Call parameter type does not match function signature").
    # Native-only, in both JIT and AOT: the bytecode VM implements neither the
    # two-argument activations nor the LR schedulers used here.
    add_test(
        NAME math_symbol_collision_runtime_smoke
        COMMAND $<TARGET_FILE:eshkol-run>
                -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/ml/math_symbol_collision_test.esk"
                -L"${CMAKE_CURRENT_BINARY_DIR}"
    )
    set_tests_properties(math_symbol_collision_runtime_smoke
        PROPERTIES
            TIMEOUT 300
            ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib"
            PASS_REGULAR_EXPRESSION "ALL TESTS PASSED"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    add_test(
        NAME math_symbol_collision_aot_smoke
        COMMAND sh -c
            "cd '${CMAKE_CURRENT_BINARY_DIR}' && '$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/math_symbol_collision_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/ml/math_symbol_collision_test.esk' -L'${CMAKE_CURRENT_BINARY_DIR}' && '${CMAKE_CURRENT_BINARY_DIR}/math_symbol_collision_aot'"
    )
    set_tests_properties(math_symbol_collision_aot_smoke
        PROPERTIES
            TIMEOUT 300
            ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib"
            PASS_REGULAR_EXPRESSION "ALL TESTS PASSED"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    add_test(
        NAME math_symbol_user_shadow_runtime_smoke
        COMMAND $<TARGET_FILE:eshkol-run>
                -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/ml/math_symbol_user_shadow_test.esk"
                -L"${CMAKE_CURRENT_BINARY_DIR}"
    )
    set_tests_properties(math_symbol_user_shadow_runtime_smoke
        PROPERTIES
            TIMEOUT 300
            ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib"
            PASS_REGULAR_EXPRESSION "ALL TESTS PASSED"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    add_test(
        NAME math_symbol_user_shadow_aot_smoke
        COMMAND sh -c
            "cd '${CMAKE_CURRENT_BINARY_DIR}' && '$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/math_symbol_user_shadow_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/ml/math_symbol_user_shadow_test.esk' -L'${CMAKE_CURRENT_BINARY_DIR}' && '${CMAKE_CURRENT_BINARY_DIR}/math_symbol_user_shadow_aot'"
    )
    set_tests_properties(math_symbol_user_shadow_aot_smoke
        PROPERTIES
            TIMEOUT 300
            ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib"
            PASS_REGULAR_EXPRESSION "ALL TESTS PASSED"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    # v1.5.0 (ADR-0049): LSTM/GRU cells, stop-gradient and the gradient
    # estimators, reverse mode through loops that keep AD nodes only inside a
    # list, and the Noesis substrate modules (HNSW index, BPE tokenizer, CSR
    # sparse matrices). Each program checks reverse mode against forward
    # mode or a closed form, trains a small model, and asserts that no finite
    # differences ran. JIT and AOT.
    foreach(_ns_case
            "recurrent_cells|tests/ml/recurrent_test.esk"
            "gradient_estimators_native|tests/ml/gradient_estimators_native_test.esk"
            "loop_list_reverse_mode|tests/autodiff/loop_list_reverse_mode_test.esk"
            "hnsw_index|tests/ml/hnsw_test.esk"
            "bpe_tokenizer|tests/ml/bpe_test.esk"
            "sparse_csr|tests/ml/sparse_test.esk")
        string(REPLACE "|" ";" _ns_parts "${_ns_case}")
        list(GET _ns_parts 0 _ns_name)
        list(GET _ns_parts 1 _ns_file)
        add_test(
            NAME ${_ns_name}_runtime_smoke
            COMMAND $<TARGET_FILE:eshkol-run>
                    -r "${CMAKE_CURRENT_SOURCE_DIR}/${_ns_file}"
                    -L"${CMAKE_CURRENT_BINARY_DIR}"
        )
        add_test(
            NAME ${_ns_name}_aot_smoke
            COMMAND sh -c
                "cd '${CMAKE_CURRENT_BINARY_DIR}' && '$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/${_ns_name}_aot' '${CMAKE_CURRENT_SOURCE_DIR}/${_ns_file}' -L'${CMAKE_CURRENT_BINARY_DIR}' && '${CMAKE_CURRENT_BINARY_DIR}/${_ns_name}_aot'"
        )
        set_tests_properties(${_ns_name}_runtime_smoke ${_ns_name}_aot_smoke
            PROPERTIES
                TIMEOUT 600
                ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib"
                PASS_REGULAR_EXPRESSION "ALL TESTS PASSED"
                FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    endforeach()
    # tensor.utils' public surface. Eleven documented helpers were defined but
    # absent from the module's `provide` ("Unknown function: tensor-ndim" after
    # a successful require), the module warned "Unbound variable: unsqueeze" on
    # every load, and reshape-as answered a tensor whose leading DIMENSION was
    # its own operand's address -- displaying it did not terminate. The module
    # test runs on all three engines; the shape helpers reach `unsqueeze`,
    # `squeeze` and `slice`, which the bytecode VM does not implement, so that
    # file is native-only.
    add_test(
        NAME tensor_utils_module_runtime_smoke
        COMMAND $<TARGET_FILE:eshkol-run>
                -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/tensor/tensor_utils_module_test.esk"
                -L"${CMAKE_CURRENT_BINARY_DIR}"
    )
    set_tests_properties(tensor_utils_module_runtime_smoke
        PROPERTIES
            TIMEOUT 300
            ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib"
            PASS_REGULAR_EXPRESSION "ALL TESTS PASSED"
            FAIL_REGULAR_EXPRESSION "FAIL:|Unbound variable|Unknown function|LLVM module verification failed|fatal signal")
    add_test(
        NAME tensor_utils_module_aot_smoke
        COMMAND sh -c
            "cd '${CMAKE_CURRENT_BINARY_DIR}' && '$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/tensor_utils_module_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/tensor/tensor_utils_module_test.esk' -L'${CMAKE_CURRENT_BINARY_DIR}' && '${CMAKE_CURRENT_BINARY_DIR}/tensor_utils_module_aot'"
    )
    set_tests_properties(tensor_utils_module_aot_smoke
        PROPERTIES
            TIMEOUT 300
            ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib"
            PASS_REGULAR_EXPRESSION "ALL TESTS PASSED"
            FAIL_REGULAR_EXPRESSION "FAIL:|Unbound variable|Unknown function|LLVM module verification failed|fatal signal")
    if(NOT WIN32)
        add_test(
            NAME tensor_utils_module_vm_smoke
            COMMAND sh -c
                "cd '${CMAKE_CURRENT_SOURCE_DIR}' && '$<TARGET_FILE:eshkol-vm-standalone-test>' tests/tensor/tensor_utils_module_test.esk"
        )
        set_tests_properties(tensor_utils_module_vm_smoke
            PROPERTIES
                TIMEOUT 300
                ENVIRONMENT "ESHKOL_VM_NO_DISASM=1;ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib"
                PASS_REGULAR_EXPRESSION "ALL TESTS PASSED"
                # `undefined variable` is deliberately NOT a failure term on
                # this leg: compiling the module compiles ALL of it, and its
                # shape helpers name `concatenate`, `squeeze`, `unsqueeze` and
                # `slice`, which the bytecode VM does not implement. Those are
                # compile-time warnings about definitions this file never
                # calls; a name this file DOES call and the VM lacks aborts the
                # run with "fatal runtime error" and never reaches
                # "ALL TESTS PASSED", which is still required here.
                FAIL_REGULAR_EXPRESSION "FAIL:|fatal runtime error")
    endif()
    add_test(
        NAME tensor_utils_shape_helpers_runtime_smoke
        COMMAND $<TARGET_FILE:eshkol-run>
                -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/tensor/tensor_utils_shape_helpers_test.esk"
                -L"${CMAKE_CURRENT_BINARY_DIR}"
    )
    set_tests_properties(tensor_utils_shape_helpers_runtime_smoke
        PROPERTIES
            TIMEOUT 300
            ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib"
            PASS_REGULAR_EXPRESSION "ALL TESTS PASSED"
            FAIL_REGULAR_EXPRESSION "FAIL:|Unbound variable|Unknown function|LLVM module verification failed|fatal signal")
    add_test(
        NAME tensor_utils_shape_helpers_aot_smoke
        COMMAND sh -c
            "cd '${CMAKE_CURRENT_BINARY_DIR}' && '$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/tensor_utils_shape_helpers_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/tensor/tensor_utils_shape_helpers_test.esk' -L'${CMAKE_CURRENT_BINARY_DIR}' && '${CMAKE_CURRENT_BINARY_DIR}/tensor_utils_shape_helpers_aot'"
    )
    set_tests_properties(tensor_utils_shape_helpers_aot_smoke
        PROPERTIES
            TIMEOUT 300
            ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib"
            PASS_REGULAR_EXPRESSION "ALL TESTS PASSED"
            FAIL_REGULAR_EXPRESSION "FAIL:|Unbound variable|Unknown function|LLVM module verification failed|fatal signal")
    add_test(
        NAME cross_entropy_targets_jit_smoke
        COMMAND $<TARGET_FILE:eshkol-run>
                -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/vm_parity/corpus/73_cross_entropy_targets.esk"
                -L"${CMAKE_CURRENT_BINARY_DIR}"
    )
    set_tests_properties(cross_entropy_targets_jit_smoke
        PROPERTIES
            TIMEOUT 300
            ENVIRONMENT "ESHKOL_JIT_CACHE=0"
            PASS_REGULAR_EXPRESSION "PASS: indexed targets"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    add_test(
        NAME cross_entropy_targets_aot_smoke
        COMMAND sh -c
            "cd '${CMAKE_CURRENT_BINARY_DIR}' && '$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/cross_entropy_targets_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/vm_parity/corpus/73_cross_entropy_targets.esk' -L'${CMAKE_CURRENT_BINARY_DIR}' && '${CMAKE_CURRENT_BINARY_DIR}/cross_entropy_targets_aot'"
    )
    set_tests_properties(cross_entropy_targets_aot_smoke
        PROPERTIES
            TIMEOUT 300
            PASS_REGULAR_EXPRESSION "PASS: indexed targets"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    if(NOT WIN32)
        add_test(
            NAME cross_entropy_targets_vm_smoke
            COMMAND sh -c
                "cd '${CMAKE_CURRENT_SOURCE_DIR}' && '$<TARGET_FILE:eshkol-vm-standalone-test>' tests/vm_parity/corpus/73_cross_entropy_targets.esk"
        )
        set_tests_properties(cross_entropy_targets_vm_smoke
            PROPERTIES
                TIMEOUT 300
                ENVIRONMENT "ESHKOL_VM_NO_DISASM=1"
                PASS_REGULAR_EXPRESSION "PASS: indexed targets"
                FAIL_REGULAR_EXPRESSION "FAIL:|undefined variable|fatal runtime error")
    endif()
    # ESH-0393: EXACT evaluation points at the jet/tape AD entry points. The
    # boundary coercion used to reinterpret the tagged data field, so a
    # HEAP-tagged exact rational/bignum point was differentiated at its own
    # ADDRESS (heap-magnitude garbage), read as a ~5e-314 denormal, or
    # misclassified as a COLLECTION and dereferenced as [dims][rank][elems]
    # (`(gradient f 1/3)` => #(), `(hessian f 1/3)` => SIGSEGV). The gate is that
    # an exact seed never disagrees with the SAME operator at
    # (exact->inexact point) -- which no fabricated seed can satisfy, whatever
    # its magnitude -- while derivative-n/taylor keep the exact tier. BOTH lanes:
    # the JIT and AOT differ in how the point literal reaches codegen.
    add_test(
        NAME exact_point_ad_runtime_smoke
        COMMAND $<TARGET_FILE:eshkol-run>
                -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/exact_point_ad_test.esk"
                -L"${CMAKE_CURRENT_BINARY_DIR}"
    )
    set_tests_properties(exact_point_ad_runtime_smoke
        PROPERTIES
            TIMEOUT 300
            PASS_REGULAR_EXPRESSION "PASS: exact-seed AD entry points agree with the inexact seed"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    add_test(
        NAME exact_point_ad_aot_smoke
        COMMAND sh -c
            "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/exact_point_ad_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/exact_point_ad_test.esk' -L'${CMAKE_CURRENT_BINARY_DIR}' && '${CMAKE_CURRENT_BINARY_DIR}/exact_point_ad_aot'"
    )
    set_tests_properties(exact_point_ad_aot_smoke
        PROPERTIES
            TIMEOUT 600
            PASS_REGULAR_EXPRESSION "PASS: exact-seed AD entry points agree with the inexact seed"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    # Alpoge's Keller-map counterexample: the three exact rational points
    # (0,0,-1/4), (1,-3/2,13/2), and (-1,3/2,13/2) all map to (-1/4,0,0),
    # while det(J)=-2. The fixture checks named gradients and a closure factory
    # whose captured function is called inside the AD-traced lambda. Exact
    # rationals remain tagged values at every vector element boundary; they may
    # not be reinterpreted as heap addresses. Run the same self-check on native
    # JIT/AOT and both VM source/ESKB routes.
    add_test(
        NAME ad_jacobian_counterexample_runtime_smoke
        COMMAND $<TARGET_FILE:eshkol-run>
                -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/jacobian_counterexample_test.esk"
                -L"${CMAKE_CURRENT_BINARY_DIR}"
    )
    set_tests_properties(ad_jacobian_counterexample_runtime_smoke
        PROPERTIES
            TIMEOUT 600
            ENVIRONMENT "ESHKOL_JIT_CACHE=0"
            PASS_REGULAR_EXPRESSION "PASS: Jacobian counterexample"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    add_test(
        NAME ad_jacobian_counterexample_aot_smoke
        COMMAND sh -c
            "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/ad_jacobian_counterexample_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/jacobian_counterexample_test.esk' -L'${CMAKE_CURRENT_BINARY_DIR}' && '${CMAKE_CURRENT_BINARY_DIR}/ad_jacobian_counterexample_aot'"
    )
    set_tests_properties(ad_jacobian_counterexample_aot_smoke
        PROPERTIES
            TIMEOUT 900
            PASS_REGULAR_EXPRESSION "PASS: Jacobian counterexample"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    # SW-197: a derivative keeps its carrier -- and at an exact point its
    # exactness -- through list, vector and tensor intermediates (ADR-0020
    # amendment 2: a forward-mode carrier stored into a tensor makes it a jet
    # tensor and is read back whole). One self-checking matrix on all four
    # routes: native JIT, AOT, VM from source, VM from ESKB.
    add_test(
        NAME exact_collection_intermediates_runtime_smoke
        COMMAND $<TARGET_FILE:eshkol-run>
                -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/exact_collection_intermediates_test.esk"
                -L"${CMAKE_CURRENT_BINARY_DIR}"
    )
    add_test(
        NAME exact_collection_intermediates_aot_smoke
        COMMAND sh -c
            "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/exact_collection_intermediates_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/exact_collection_intermediates_test.esk' -L'${CMAKE_CURRENT_BINARY_DIR}' && '${CMAKE_CURRENT_BINARY_DIR}/exact_collection_intermediates_aot'"
    )
    if(TARGET eshkol-vm-standalone-test)
      add_test(
        NAME exact_collection_intermediates_vm_smoke
        COMMAND $<TARGET_FILE:eshkol-vm-standalone-test>
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/exact_collection_intermediates_test.esk"
    )
    add_test(
        NAME exact_collection_intermediates_vm_eskb_smoke
        COMMAND sh -c
            "'$<TARGET_FILE:eshkol-run>' --profile hosted-vm --emit-eskb '${CMAKE_CURRENT_BINARY_DIR}/exact_collection_intermediates.eskb' '${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/exact_collection_intermediates_test.esk' -L'${CMAKE_CURRENT_BINARY_DIR}' && '$<TARGET_FILE:eshkol-vm-standalone-test>' '${CMAKE_CURRENT_BINARY_DIR}/exact_collection_intermediates.eskb'"
    )
      set_tests_properties(
        exact_collection_intermediates_vm_smoke
        exact_collection_intermediates_vm_eskb_smoke
        PROPERTIES
            TIMEOUT 900
            PASS_REGULAR_EXPRESSION "PASS: exact derivative through collection intermediates"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal|fatal runtime error|Unhandled exception")
    endif()
    set_tests_properties(
        exact_collection_intermediates_runtime_smoke
        exact_collection_intermediates_aot_smoke
        PROPERTIES
            TIMEOUT 900
            PASS_REGULAR_EXPRESSION "PASS: exact derivative through collection intermediates"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal|fatal runtime error|Unhandled exception")
    # SW-212: a nested differentiation level's carrier (ADR-0027) survives a
    # tensor literal, tensor-ref and tensor-sum (ADR-0020 amendment 2), on the
    # native JIT, AOT, the VM from source and the VM from ESKB.
    add_test(
        NAME nested_level_through_tensor_runtime_smoke
        COMMAND $<TARGET_FILE:eshkol-run>
                -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/nested_level_through_tensor_test.esk"
                -L"${CMAKE_CURRENT_BINARY_DIR}"
    )
    add_test(
        NAME nested_level_through_tensor_aot_smoke
        COMMAND sh -c
            "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/nested_level_through_tensor_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/nested_level_through_tensor_test.esk' -L'${CMAKE_CURRENT_BINARY_DIR}' && '${CMAKE_CURRENT_BINARY_DIR}/nested_level_through_tensor_aot'"
    )
    if(TARGET eshkol-vm-standalone-test)
      add_test(
        NAME nested_level_through_tensor_vm_smoke
        COMMAND $<TARGET_FILE:eshkol-vm-standalone-test>
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/nested_level_through_tensor_test.esk"
    )
    add_test(
        NAME nested_level_through_tensor_vm_eskb_smoke
        COMMAND sh -c
            "'$<TARGET_FILE:eshkol-run>' --profile hosted-vm --emit-eskb '${CMAKE_CURRENT_BINARY_DIR}/nested_level_through_tensor.eskb' '${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/nested_level_through_tensor_test.esk' -L'${CMAKE_CURRENT_BINARY_DIR}' && '$<TARGET_FILE:eshkol-vm-standalone-test>' '${CMAKE_CURRENT_BINARY_DIR}/nested_level_through_tensor.eskb'"
    )
      set_tests_properties(
        nested_level_through_tensor_vm_smoke
        nested_level_through_tensor_vm_eskb_smoke
        PROPERTIES
            TIMEOUT 900
            PASS_REGULAR_EXPRESSION "PASS: nested level carrier through tensors"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal|fatal runtime error|Unhandled exception")
    endif()
    set_tests_properties(
        nested_level_through_tensor_runtime_smoke
        nested_level_through_tensor_aot_smoke
        PROPERTIES
            TIMEOUT 900
            PASS_REGULAR_EXPRESSION "PASS: nested level carrier through tensors"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal|fatal runtime error|Unhandled exception")
    # Reverse-over-forward nested AD regression. Keep both native engines in
    # CTest so the outer reverse tape is checked through the JIT and AOT paths.
    add_test(
        NAME nested_reverse_jet_runtime_smoke
        COMMAND $<TARGET_FILE:eshkol-run>
                -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/nested_reverse_jet_test.esk"
                -L"${CMAKE_CURRENT_BINARY_DIR}"
    )
    set_tests_properties(nested_reverse_jet_runtime_smoke
        PROPERTIES
            TIMEOUT 300
            ENVIRONMENT "${STDLIB_CODEGEN_ENV};ESHKOL_JIT_CACHE=0"
            PASS_REGULAR_EXPRESSION "Passed: 4"
            FAIL_REGULAR_EXPRESSION "FAIL:|Failed: [1-9][0-9]*|LLVM module verification failed|fatal signal|fatal runtime error|Unhandled exception")
    add_test(
        NAME nested_reverse_jet_aot_smoke
        COMMAND sh -c
            "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/nested_reverse_jet_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/nested_reverse_jet_test.esk' -L'${CMAKE_CURRENT_BINARY_DIR}' && '${CMAKE_CURRENT_BINARY_DIR}/nested_reverse_jet_aot'"
    )
    set_tests_properties(nested_reverse_jet_aot_smoke
        PROPERTIES
            TIMEOUT 600
            ENVIRONMENT "${STDLIB_CODEGEN_ENV}"
            PASS_REGULAR_EXPRESSION "Passed: 4"
            FAIL_REGULAR_EXPRESSION "FAIL:|Failed: [1-9][0-9]*|LLVM module verification failed|fatal signal|fatal runtime error|Unhandled exception")
    # ADR-0057: the three reverse-inside-reverse and forward-around-reverse
    # shapes at tensor points answer exactly on the native engine. The
    # outermost reverse pass retries its first primal as forward columns when
    # an inner pass defers, and a gradient inside a live pass is forward
    # columns itself. The VM's tensor carrier holds first-order tangents only
    # and refuses a higher-order level inside a tensor operation by name, so
    # these run on JIT and AOT.
    foreach(_nested_reverse IN ITEMS tensor_tensor svec_tensor derivative_tensor)
        string(REPLACE "_" "-" _nested_reverse_label "${_nested_reverse}")
        set(_nested_reverse_source "${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/nested_reverse_${_nested_reverse}_test.esk")
        add_test(
            NAME nested_reverse_${_nested_reverse}_jit
            COMMAND $<TARGET_FILE:eshkol-run> -r "${_nested_reverse_source}"
                    -L${CMAKE_CURRENT_BINARY_DIR}
        )
        add_test(
            NAME nested_reverse_${_nested_reverse}_aot
            COMMAND sh -c
                "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/nested_reverse_${_nested_reverse}_aot' '${_nested_reverse_source}' -L'${CMAKE_CURRENT_BINARY_DIR}' && '${CMAKE_CURRENT_BINARY_DIR}/nested_reverse_${_nested_reverse}_aot'"
        )
        set_tests_properties(nested_reverse_${_nested_reverse}_jit nested_reverse_${_nested_reverse}_aot
            PROPERTIES
                TIMEOUT 600
                ENVIRONMENT "${STDLIB_CODEGEN_ENV}"
                PASS_REGULAR_EXPRESSION "PASS: nested reverse ${_nested_reverse_label}"
                FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal|fatal runtime error|Unhandled exception")
    endforeach()
    add_test(
        NAME nested_reverse_refusal_harness_selftest
        COMMAND sh "${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/nested_reverse_refusal_harness_test.sh"
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/nested_reverse_refusal_test.sh"
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/nested_reverse_tensor_tensor_test.esk"
                "${CMAKE_CURRENT_BINARY_DIR}"
    )
    set_tests_properties(nested_reverse_refusal_harness_selftest
        PROPERTIES
            TIMEOUT 30
            PASS_REGULAR_EXPRESSION "PASS: refusal harness rejects zero-result, unrelated-failure, and signal controls"
            FAIL_REGULAR_EXPRESSION "FAIL:")
    # ESH-0394: the exact-coefficient Taylor tier is the ORACLE the exact tier
    # routes `derivative`/`gradient`/`hessian` to at an exact point, so a
    # regression in it is a regression in all three. It was unwired -- nothing in
    # CTest or any workflow ran it, and tests/ad/ is not globbed by
    # scripts/run_autodiff_tests.sh (which globs tests/autodiff/ only) -- so it
    # gates here now, in BOTH lanes.
    add_test(
        NAME exact_taylor_runtime_smoke
        COMMAND $<TARGET_FILE:eshkol-run>
                -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/exact_taylor_test.esk"
                -L${CMAKE_CURRENT_BINARY_DIR}
    )
    set_tests_properties(exact_taylor_runtime_smoke
        PROPERTIES
            TIMEOUT 300
            ENVIRONMENT "${STDLIB_CODEGEN_ENV}"
            PASS_REGULAR_EXPRESSION "PASS: exact-coefficient Taylor tier"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    add_test(
        NAME exact_taylor_aot_smoke
        COMMAND sh -c
            "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/exact_taylor_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/exact_taylor_test.esk' -L'${CMAKE_CURRENT_BINARY_DIR}' && '${CMAKE_CURRENT_BINARY_DIR}/exact_taylor_aot'"
    )
    set_tests_properties(exact_taylor_aot_smoke
        PROPERTIES
            TIMEOUT 600
            ENVIRONMENT "${STDLIB_CODEGEN_ENV}"
            PASS_REGULAR_EXPRESSION "PASS: exact-coefficient Taylor tier"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    # LE-06 / ESH-0072 / ESH-0097: a vector-parameter AD operator whose
    # differentiated lambda captures a LOCAL binding of the enclosing function.
    # The defect this gates was a COMPILE-TIME one -- "PtrToInt source must be
    # pointer (ptrtoint %eshkol_tagged_value %a to i64)", a module verification
    # failure that killed the whole translation unit on BOTH -r and AOT -- so
    # the FAIL_REGULAR_EXPRESSION names the verifier message directly and a
    # regression is reported as itself rather than as an absent PASS. The two
    # lanes are not redundant: the JIT and AOT reach the closure-environment
    # unpack through different paths, and the original defect was present in
    # both. The pre-existing regression (tests/ad/sweep_c_regressions_test.esk)
    # was never wired into CTest -- it is registered below -- and covers only
    # the `vector-ref` spelling with a captured SCALAR parameter; this file adds
    # the `vref` path, captured VECTOR locals, let-bound captures, inert
    # captures, capture reuse, and `curl`.
    add_test(
        NAME captured_local_vector_param_ad_runtime_smoke
        COMMAND $<TARGET_FILE:eshkol-run>
                -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/captured_local_vector_param_test.esk"
                -L"${CMAKE_CURRENT_BINARY_DIR}"
    )
    set_tests_properties(captured_local_vector_param_ad_runtime_smoke
        PROPERTIES
            TIMEOUT 300
            PASS_REGULAR_EXPRESSION "PASS: vector-parameter AD over captured locals"
            FAIL_REGULAR_EXPRESSION "\\[FAIL\\]|FAIL:|LLVM module verification failed|PtrToInt source must be pointer|fatal signal")
    add_test(
        NAME captured_local_vector_param_ad_aot_smoke
        COMMAND sh -c
            "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/captured_local_vector_param_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/captured_local_vector_param_test.esk' -L'${CMAKE_CURRENT_BINARY_DIR}' && '${CMAKE_CURRENT_BINARY_DIR}/captured_local_vector_param_aot'"
    )
    set_tests_properties(captured_local_vector_param_ad_aot_smoke
        PROPERTIES
            TIMEOUT 600
            PASS_REGULAR_EXPRESSION "PASS: vector-parameter AD over captured locals"
            FAIL_REGULAR_EXPRESSION "\\[FAIL\\]|FAIL:|LLVM module verification failed|PtrToInt source must be pointer|fatal signal")
    # The GROUP C release-blocking AD regressions (ESH-0078 nested named-inner
    # gradient, ESH-0096 vector-param gradient-of-gradient, ESH-0095
    # hessian/laplacian on tensor points, ESH-0072/0097 captured-local AD,
    # R->R^n vector-valued derivative) are the acceptance tests docs/KNOWN_ISSUES
    # cites as the evidence those five are fixed -- and nothing ran them. Same
    # unwired-acceptance-test defect as ESH-0394 above. Both lanes.
    add_test(
        NAME ad_sweep_c_regressions_runtime_smoke
        COMMAND $<TARGET_FILE:eshkol-run>
                -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/sweep_c_regressions_test.esk"
                -L"${CMAKE_CURRENT_BINARY_DIR}"
    )
    set_tests_properties(ad_sweep_c_regressions_runtime_smoke
        PROPERTIES
            TIMEOUT 300
            PASS_REGULAR_EXPRESSION "Failed: 0"
            FAIL_REGULAR_EXPRESSION "\\[FAIL\\]|LLVM module verification failed|PtrToInt source must be pointer|fatal signal")
    add_test(
        NAME ad_sweep_c_regressions_aot_smoke
        COMMAND sh -c
            "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/ad_sweep_c_regressions_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/sweep_c_regressions_test.esk' -L'${CMAKE_CURRENT_BINARY_DIR}' && '${CMAKE_CURRENT_BINARY_DIR}/ad_sweep_c_regressions_aot'"
    )
    set_tests_properties(ad_sweep_c_regressions_aot_smoke
        PROPERTIES
            TIMEOUT 600
            PASS_REGULAR_EXPRESSION "Failed: 0"
            FAIL_REGULAR_EXPRESSION "\\[FAIL\\]|LLVM module verification failed|PtrToInt source must be pointer|fatal signal")
    # SW-152: `expt` with an exact rational or bignum base (and a negative
    # exact integer exponent) silently overflowed to inexact 0 instead of
    # computing the exact repeated-squaring result on both engines. Both
    # lanes, matching the sibling ad_sweep_c_regressions_* pair above.
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/exact_expt_test.esk")
        add_test(
            NAME exact_expt_jit_smoke
            COMMAND $<TARGET_FILE:eshkol-run> -r
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/exact_expt_test.esk"
        )
        set_tests_properties(exact_expt_jit_smoke PROPERTIES
            TIMEOUT 120
            PASS_REGULAR_EXPRESSION "Failed: 0"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
        add_test(
            NAME exact_expt_aot_smoke
            COMMAND sh -c
                "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/exact_expt_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/core/exact_expt_test.esk' && '${CMAKE_CURRENT_BINARY_DIR}/exact_expt_aot'"
        )
        set_tests_properties(exact_expt_aot_smoke PROPERTIES
            TIMEOUT 180
            PASS_REGULAR_EXPRESSION "Failed: 0"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    endif()
    # SW-153: a numeric #(...) literal with an exact-rational, bignum, or
    # non-numeric element was silently promoted to an f64-backed tensor,
    # reinterpreting the element's heap payload as raw double bits (a
    # memory-unsafe read) instead of staying a genuine vector with elements
    # preserved exactly.
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/vector_literal_exactness_test.esk")
        add_test(
            NAME vector_literal_exactness_jit_smoke
            COMMAND $<TARGET_FILE:eshkol-run> -r
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/vector_literal_exactness_test.esk"
        )
        set_tests_properties(vector_literal_exactness_jit_smoke PROPERTIES
            TIMEOUT 120
            PASS_REGULAR_EXPRESSION "Failed: 0"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
        add_test(
            NAME vector_literal_exactness_aot_smoke
            COMMAND sh -c
                "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/vector_literal_exactness_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/core/vector_literal_exactness_test.esk' && '${CMAKE_CURRENT_BINARY_DIR}/vector_literal_exactness_aot'"
        )
        set_tests_properties(vector_literal_exactness_aot_smoke PROPERTIES
            TIMEOUT 180
            PASS_REGULAR_EXPRESSION "Failed: 0"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    endif()
    # SW-179 / ADR-0016: one store boundary for every container slot. A numeric
    # #(...) literal is a tensor; vector-set! wrote the payload bits of any
    # non-double into its f64 slot (99 displayed as 4.9e-322, and vector-ref of
    # such a slot crashed), vector-fill! had no tensor path, tensor-set! stored
    # 0 for a non-number and absorbed a Scheme-vector operand into a copy. The
    # sweep stores every value kind through every mutator on both
    # representations and asserts exact results. Three lanes: the cached run
    # path, the in-process JIT, and AOT.
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/container_slot_store_test.esk")
        add_test(
            NAME container_slot_store_runtime_smoke
            COMMAND $<TARGET_FILE:eshkol-run> -r
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/container_slot_store_test.esk"
        )
        set_tests_properties(container_slot_store_runtime_smoke PROPERTIES
            TIMEOUT 180
            PASS_REGULAR_EXPRESSION "Failed: 0"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
        add_test(
            NAME container_slot_store_jit_smoke
            COMMAND $<TARGET_FILE:eshkol-run> -r
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/container_slot_store_test.esk"
        )
        set_tests_properties(container_slot_store_jit_smoke PROPERTIES
            TIMEOUT 180
            ENVIRONMENT "ESHKOL_JIT_CACHE=0"
            PASS_REGULAR_EXPRESSION "Failed: 0"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
        add_test(
            NAME container_slot_store_aot_smoke
            COMMAND sh -c
                "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/container_slot_store_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/core/container_slot_store_test.esk' && '${CMAKE_CURRENT_BINARY_DIR}/container_slot_store_aot'"
        )
        set_tests_properties(container_slot_store_aot_smoke PROPERTIES
            TIMEOUT 240
            PASS_REGULAR_EXPRESSION "Failed: 0"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    endif()
    # SW-184: signal.fft's length-1 base case turned a complex element into 0,
    # so every transform of a complex input (ifft's second half, and therefore
    # fast-convolve) was all zeros on the engines that run the module: the VM,
    # the precompiled stdlib and an uncached -r. Four lanes, one per engine.
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/signal/fft_complex_input_test.esk")
        add_test(
            NAME fft_complex_input_runtime_smoke
            COMMAND $<TARGET_FILE:eshkol-run> -r
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/signal/fft_complex_input_test.esk"
        )
        set_tests_properties(fft_complex_input_runtime_smoke PROPERTIES
            TIMEOUT 180
            PASS_REGULAR_EXPRESSION "Failed: 0"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
        add_test(
            NAME fft_complex_input_jit_smoke
            COMMAND $<TARGET_FILE:eshkol-run> -r
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/signal/fft_complex_input_test.esk"
        )
        set_tests_properties(fft_complex_input_jit_smoke PROPERTIES
            TIMEOUT 180
            ENVIRONMENT "ESHKOL_JIT_CACHE=0"
            PASS_REGULAR_EXPRESSION "Failed: 0"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
        add_test(
            NAME fft_complex_input_aot_smoke
            COMMAND sh -c
                "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/fft_complex_input_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/signal/fft_complex_input_test.esk' && '${CMAKE_CURRENT_BINARY_DIR}/fft_complex_input_aot'"
        )
        set_tests_properties(fft_complex_input_aot_smoke PROPERTIES
            TIMEOUT 240
            PASS_REGULAR_EXPRESSION "Failed: 0"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
        if(NOT WIN32)
            add_test(
                NAME fft_complex_input_vm_smoke
                COMMAND sh -c
                    "cd '${CMAKE_CURRENT_SOURCE_DIR}' && '$<TARGET_FILE:eshkol-vm-standalone-test>' tests/signal/fft_complex_input_test.esk"
            )
            set_tests_properties(fft_complex_input_vm_smoke PROPERTIES
                TIMEOUT 300
                ENVIRONMENT "ESHKOL_VM_NO_DISASM=1"
                PASS_REGULAR_EXPRESSION "Failed: 0"
                FAIL_REGULAR_EXPRESSION "FAIL:|undefined variable|fatal runtime error")
        endif()
    endif()
    # kb-query returns one substitution per matching fact (API reference and
    # language specification); the quick reference said facts. Pins the
    # contract, including the quick reference's own example, on every engine.
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/logic/kb_query_substitutions_test.esk")
        add_test(
            NAME kb_query_substitutions_runtime_smoke
            COMMAND $<TARGET_FILE:eshkol-run> -r
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/logic/kb_query_substitutions_test.esk"
        )
        set_tests_properties(kb_query_substitutions_runtime_smoke PROPERTIES
            TIMEOUT 180
            PASS_REGULAR_EXPRESSION "Failed: 0"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
        add_test(
            NAME kb_query_substitutions_aot_smoke
            COMMAND sh -c
                "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/kb_query_substitutions_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/logic/kb_query_substitutions_test.esk' && '${CMAKE_CURRENT_BINARY_DIR}/kb_query_substitutions_aot'"
        )
        set_tests_properties(kb_query_substitutions_aot_smoke PROPERTIES
            TIMEOUT 240
            PASS_REGULAR_EXPRESSION "Failed: 0"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
        if(NOT WIN32)
            add_test(
                NAME kb_query_substitutions_vm_smoke
                COMMAND sh -c
                    "cd '${CMAKE_CURRENT_SOURCE_DIR}' && '$<TARGET_FILE:eshkol-vm-standalone-test>' tests/logic/kb_query_substitutions_test.esk"
            )
            set_tests_properties(kb_query_substitutions_vm_smoke PROPERTIES
                TIMEOUT 300
                ENVIRONMENT "ESHKOL_VM_NO_DISASM=1"
                PASS_REGULAR_EXPRESSION "Failed: 0"
                FAIL_REGULAR_EXPRESSION "FAIL:|undefined variable|fatal runtime error")
            add_test(
                NAME interned_term_representation_vm_smoke
                COMMAND sh -c
                    "cd '${CMAKE_CURRENT_SOURCE_DIR}' && '$<TARGET_FILE:eshkol-vm-standalone-test>' tests/logic/interned_term_representation_test.esk"
            )
            set_tests_properties(interned_term_representation_vm_smoke PROPERTIES
                TIMEOUT 300
                ENVIRONMENT "ESHKOL_VM_NO_DISASM=1"
                PASS_REGULAR_EXPRESSION "Failed: 0"
                FAIL_REGULAR_EXPRESSION "FAIL:|undefined variable|fatal runtime error")
            add_test(
                NAME interned_term_representation_vm_eskb_smoke
                COMMAND sh -c
                    "cd '${CMAKE_CURRENT_SOURCE_DIR}' && '$<TARGET_FILE:eshkol-run>' --profile hosted-vm --emit-eskb '${CMAKE_CURRENT_BINARY_DIR}/interned_term_representation.eskb' tests/logic/interned_term_representation_test.esk -L'${CMAKE_CURRENT_BINARY_DIR}' && '$<TARGET_FILE:eshkol-vm-standalone-test>' '${CMAKE_CURRENT_BINARY_DIR}/interned_term_representation.eskb'"
            )
            set_tests_properties(interned_term_representation_vm_eskb_smoke PROPERTIES
                TIMEOUT 300
                ENVIRONMENT "ESHKOL_VM_NO_DISASM=1"
                PASS_REGULAR_EXPRESSION "Failed: 0"
                FAIL_REGULAR_EXPRESSION "FAIL:|undefined variable|fatal runtime error")
        endif()
        add_test(
            NAME interned_term_representation_runtime_smoke
            COMMAND $<TARGET_FILE:eshkol-run> -r
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/logic/interned_term_representation_test.esk"
        )
        set_tests_properties(interned_term_representation_runtime_smoke PROPERTIES
            TIMEOUT 180
            PASS_REGULAR_EXPRESSION "Failed: 0"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
        add_test(
            NAME interned_term_representation_aot_smoke
            COMMAND sh -c
                "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/interned_term_representation_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/logic/interned_term_representation_test.esk' && '${CMAKE_CURRENT_BINARY_DIR}/interned_term_representation_aot'"
        )
        set_tests_properties(interned_term_representation_aot_smoke PROPERTIES
            TIMEOUT 240
            PASS_REGULAR_EXPRESSION "Failed: 0"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    endif()
    # Every ML activation takes a number or a tensor (docs/tutorials/01,
    # API reference). softplus, gelu, leaky-relu, silu, swish, elu, selu, mish,
    # hard-swish, hard-sigmoid and celu were tensor-only and raised on a number.
    # Checks the values, the optional parameter, agreement with the tensor
    # kernel elementwise, exactness, and derivatives in both modes.
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/ml/scalar_activations_test.esk")
        add_test(
            NAME scalar_activations_runtime_smoke
            COMMAND $<TARGET_FILE:eshkol-run> -r
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/ml/scalar_activations_test.esk"
        )
        set_tests_properties(scalar_activations_runtime_smoke PROPERTIES
            TIMEOUT 180
            PASS_REGULAR_EXPRESSION "Failed: 0"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
        add_test(
            NAME scalar_activations_jit_smoke
            COMMAND $<TARGET_FILE:eshkol-run> -r
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/ml/scalar_activations_test.esk"
        )
        set_tests_properties(scalar_activations_jit_smoke PROPERTIES
            TIMEOUT 180
            ENVIRONMENT "ESHKOL_JIT_CACHE=0"
            PASS_REGULAR_EXPRESSION "Failed: 0"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
        add_test(
            NAME scalar_activations_aot_smoke
            COMMAND sh -c
                "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/scalar_activations_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/ml/scalar_activations_test.esk' && '${CMAKE_CURRENT_BINARY_DIR}/scalar_activations_aot'"
        )
        set_tests_properties(scalar_activations_aot_smoke PROPERTIES
            TIMEOUT 240
            PASS_REGULAR_EXPRESSION "Failed: 0"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    endif()
    # ADR-0024: one unspecified value, distinct from '(), printed as nothing,
    # returned by every form R7RS leaves unspecified. Three native lanes; the
    # VM side is covered by the parity corpus program below.
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/unspecified_value_test.esk")
        add_test(
            NAME unspecified_value_runtime_smoke
            COMMAND $<TARGET_FILE:eshkol-run> -r
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/unspecified_value_test.esk"
        )
        set_tests_properties(unspecified_value_runtime_smoke PROPERTIES
            TIMEOUT 180
            PASS_REGULAR_EXPRESSION "Failed: 0"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
        add_test(
            NAME unspecified_value_jit_smoke
            COMMAND $<TARGET_FILE:eshkol-run> -r
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/unspecified_value_test.esk"
        )
        set_tests_properties(unspecified_value_jit_smoke PROPERTIES
            TIMEOUT 180
            ENVIRONMENT "ESHKOL_JIT_CACHE=0"
            PASS_REGULAR_EXPRESSION "Failed: 0"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
        add_test(
            NAME unspecified_value_aot_smoke
            COMMAND sh -c
                "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/unspecified_value_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/core/unspecified_value_test.esk' && '${CMAKE_CURRENT_BINARY_DIR}/unspecified_value_aot'"
        )
        set_tests_properties(unspecified_value_aot_smoke PROPERTIES
            TIMEOUT 240
            PASS_REGULAR_EXPRESSION "Failed: 0"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    endif()
    # SW-189 / SW-190 / ADR-0024 on the VM: a binder in operand position, a
    # closure escaping a top-level let, and the void value, run as one VM
    # program (the corpus differential runs it against native as well).
    if(NOT WIN32 AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/vm_parity/corpus/86_binder_in_operand_and_void.esk")
        add_test(
            NAME binder_in_operand_and_void_vm_smoke
            COMMAND sh -c
                "cd '${CMAKE_CURRENT_SOURCE_DIR}' && '$<TARGET_FILE:eshkol-vm-standalone-test>' tests/vm_parity/corpus/86_binder_in_operand_and_void.esk"
        )
        set_tests_properties(binder_in_operand_and_void_vm_smoke PROPERTIES
            TIMEOUT 300
            ENVIRONMENT "ESHKOL_VM_NO_DISASM=1"
            PASS_REGULAR_EXPRESSION "\\(counter 3\\)"
            FAIL_REGULAR_EXPRESSION "ERROR|fatal runtime error|<closure@")
    endif()
    # ADR-0024 in the piped REPL: nothing is echoed after an unspecified value.
    if(NOT WIN32 AND TARGET eshkol-repl AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/repl/piped_unspecified_echo_test.sh")
        add_test(
            NAME repl_piped_unspecified_echo_test
            COMMAND sh "${CMAKE_CURRENT_SOURCE_DIR}/tests/repl/piped_unspecified_echo_test.sh"
        )
        set_tests_properties(repl_piped_unspecified_echo_test PROPERTIES
            TIMEOUT 300
            ENVIRONMENT "BUILD_DIR=${CMAKE_CURRENT_BINARY_DIR}"
            PASS_REGULAR_EXPRESSION "PASS: piped REPL"
            FAIL_REGULAR_EXPRESSION "^FAIL:")
    endif()
    # Exercise ORC directly: the run-cache shortcut uses a different import path.
    add_test(
        NAME repl_import_modifiers_sequence_test
        COMMAND ${CMAKE_COMMAND} -E env
            "ESHKOL_JIT_CACHE=0"
            "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib"
            "ESHKOL_LIB_DIR=$<TARGET_FILE_DIR:eshkol-run>"
            $<TARGET_FILE:eshkol-run> -r
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/repl/import_modifiers_sequence_test.esk"
            "-L${CMAKE_CURRENT_BINARY_DIR}"
    )
    set_tests_properties(repl_import_modifiers_sequence_test PROPERTIES
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        TIMEOUT 120
        PASS_REGULAR_EXPRESSION "PASS: import modifiers in sequences"
        FAIL_REGULAR_EXPRESSION "Unhandled exception|FAIL:")
    add_test(
        NAME repl_import_alias_lexical_scope_test
        COMMAND ${CMAKE_COMMAND} -E env
            "ESHKOL_JIT_CACHE=0"
            "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib"
            "ESHKOL_LIB_DIR=$<TARGET_FILE_DIR:eshkol-run>"
            $<TARGET_FILE:eshkol-run> -r
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/repl/import_scope_alias_test.esk"
            "-L${CMAKE_CURRENT_BINARY_DIR}"
    )
    set_tests_properties(repl_import_alias_lexical_scope_test PROPERTIES
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        TIMEOUT 120
        PASS_REGULAR_EXPRESSION "PASS: import alias lexical scope"
        FAIL_REGULAR_EXPRESSION "Unhandled exception|FAIL:|undefined function")
    add_test(
        NAME repl_import_alias_lexical_scope_aot_test
        COMMAND sh "${CMAKE_CURRENT_SOURCE_DIR}/tests/repl/import_scope_alias_aot_test.sh"
    )
    set_tests_properties(repl_import_alias_lexical_scope_aot_test PROPERTIES
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        TIMEOUT 180
        ENVIRONMENT "BUILD_DIR=${CMAKE_CURRENT_BINARY_DIR}"
        PASS_REGULAR_EXPRESSION "PASS: import alias lexical scope"
        FAIL_REGULAR_EXPRESSION "Unhandled exception|FAIL:|undefined function")
    if(NOT WIN32 AND TARGET eshkol-repl)
        add_test(
            NAME repl_import_modifiers_interactive_test
            COMMAND sh -c "\"$1\" < \"$2\"" --
                $<TARGET_FILE:eshkol-repl>
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/repl/import_modifiers_sequence_test.esk"
        )
        set_tests_properties(repl_import_modifiers_interactive_test PROPERTIES
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
            TIMEOUT 120
            ENVIRONMENT "ESHKOL_JIT_CACHE=0;ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_LIB_DIR=$<TARGET_FILE_DIR:eshkol-run>"
            PASS_REGULAR_EXPRESSION "PASS: import modifiers in sequences"
            FAIL_REGULAR_EXPRESSION "Unhandled exception|FAIL:|undefined function")
        add_test(
            NAME repl_import_alias_lexical_scope_interactive_test
            COMMAND sh -c "\"$1\" < \"$2\"" --
                $<TARGET_FILE:eshkol-repl>
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/repl/import_scope_alias_test.esk"
        )
        set_tests_properties(repl_import_alias_lexical_scope_interactive_test PROPERTIES
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
            TIMEOUT 120
            ENVIRONMENT "ESHKOL_JIT_CACHE=0;ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_LIB_DIR=$<TARGET_FILE_DIR:eshkol-run>"
            PASS_REGULAR_EXPRESSION "PASS: import alias lexical scope"
            FAIL_REGULAR_EXPRESSION "Unhandled exception|FAIL:|undefined function")
    endif()

    # A continuation captured in one REPL evaluation and invoked from a later
    # one raises a catchable condition; the session continues.
    if(NOT WIN32 AND TARGET eshkol-repl AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/repl/continuation_finished_evaluation_test.sh")
        add_test(
            NAME repl_continuation_finished_evaluation_test
            COMMAND sh "${CMAKE_CURRENT_SOURCE_DIR}/tests/repl/continuation_finished_evaluation_test.sh"
        )
        set_tests_properties(repl_continuation_finished_evaluation_test PROPERTIES
            TIMEOUT 300
            ENVIRONMENT "BUILD_DIR=${CMAKE_CURRENT_BINARY_DIR}"
            PASS_REGULAR_EXPRESSION "PASS: REPL continuation"
            FAIL_REGULAR_EXPRESSION "^FAIL:")
    endif()
    # `:type` reports the type checker's inferred type.
    if(NOT WIN32 AND TARGET eshkol-repl AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/repl/type_command_inferred_type_test.sh")
        add_test(
            NAME repl_type_command_inferred_type_test
            COMMAND sh "${CMAKE_CURRENT_SOURCE_DIR}/tests/repl/type_command_inferred_type_test.sh"
        )
        set_tests_properties(repl_type_command_inferred_type_test PROPERTIES
            TIMEOUT 300
            ENVIRONMENT "BUILD_DIR=${CMAKE_CURRENT_BINARY_DIR}"
            PASS_REGULAR_EXPRESSION "PASS: :type"
            FAIL_REGULAR_EXPRESSION "^FAIL:")
    endif()
    # SW-163: a QUOTED bignum or bignum-rational literal must be the same
    # runtime value an evaluated one is. codegenQuotedAST() (lib/backend/
    # llvm_codegen.cpp) had no case for ESHKOL_BIGNUM_LITERAL and silently
    # returned a tagged null, so `(car '(123456789012345678901234567890 1))`
    # was `()`, `(exact? '123...)` was #f, and `(number->string '123...)`
    # printed "0". A related gap: the `n/d` -> `(make-rational n d)`
    # rational-literal desugar quoted as three-element LIST data instead of
    # the actual rational number.
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/quoted_bignum_literals_test.esk")
        add_test(
            NAME quoted_bignum_literals_jit_smoke
            COMMAND $<TARGET_FILE:eshkol-run> -r
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/quoted_bignum_literals_test.esk"
        )
        set_tests_properties(quoted_bignum_literals_jit_smoke PROPERTIES
            TIMEOUT 120
            PASS_REGULAR_EXPRESSION "Failed: 0"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
        add_test(
            NAME quoted_bignum_literals_aot_smoke
            COMMAND sh -c
                "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/quoted_bignum_literals_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/core/quoted_bignum_literals_test.esk' && '${CMAKE_CURRENT_BINARY_DIR}/quoted_bignum_literals_aot'"
        )
        set_tests_properties(quoted_bignum_literals_aot_smoke PROPERTIES
            TIMEOUT 180
            PASS_REGULAR_EXPRESSION "Failed: 0"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    endif()
    # MS-05 / SW-167: `sqrt` of an exact perfect square (integer or rational)
    # and `expt` with an exact rational exponent must stay exact when the
    # exact root exists (R7RS 6.2.6). See tests/core/exact_roots_test.esk;
    # its VM lane is exact_roots_vm_smoke, wired below once
    # eshkol-vm-standalone-test exists.
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/exact_roots_test.esk")
        add_test(
            NAME exact_roots_jit_smoke
            COMMAND $<TARGET_FILE:eshkol-run> -r
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/exact_roots_test.esk"
        )
        set_tests_properties(exact_roots_jit_smoke PROPERTIES
            TIMEOUT 120
            PASS_REGULAR_EXPRESSION "Failed: 0"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
        add_test(
            NAME exact_roots_aot_smoke
            COMMAND sh -c
                "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/exact_roots_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/core/exact_roots_test.esk' && '${CMAKE_CURRENT_BINARY_DIR}/exact_roots_aot'"
        )
        set_tests_properties(exact_roots_aot_smoke PROPERTIES
            TIMEOUT 180
            PASS_REGULAR_EXPRESSION "Failed: 0"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    endif()
    # MS-04 / SW-166: constructing an f64 tensor from an exact non-integer
    # (rational or bignum-magnitude) element must never silently store zero.
    # See tests/core/tensor_exact_elements_test.esk. Native-only (JIT+AOT):
    # one of its regression pins (`vector->tensor`) is not implemented on
    # the VM at all (pre-existing, unrelated gap); the VM-covered subset of
    # this fix is pinned instead by tests/vm_parity/corpus/
    # 81_tensor_exact_elements.esk (native-vs-VM differential).
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/tensor_exact_elements_test.esk")
        add_test(
            NAME tensor_exact_elements_jit_smoke
            COMMAND $<TARGET_FILE:eshkol-run> -r
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/tensor_exact_elements_test.esk"
        )
        set_tests_properties(tensor_exact_elements_jit_smoke PROPERTIES
            TIMEOUT 120
            PASS_REGULAR_EXPRESSION "Failed: 0"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
        add_test(
            NAME tensor_exact_elements_aot_smoke
            COMMAND sh -c
                "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/tensor_exact_elements_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/core/tensor_exact_elements_test.esk' && '${CMAKE_CURRENT_BINARY_DIR}/tensor_exact_elements_aot'"
        )
        set_tests_properties(tensor_exact_elements_aot_smoke PROPERTIES
            TIMEOUT 180
            PASS_REGULAR_EXPRESSION "Failed: 0"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    endif()
    # SW-66: HEAP_SUBTYPE_TAYLOR's exact (COEFF_RATIONAL) representation
    # carries interior bignum/rational HEAP_PTRs in its coefficient array that
    # evac_kind_for (lib/core/runtime_regions.cpp) dropped to a shallow leaf
    # copy on region escape -- the same defect class ESH-0214d closed for the
    # logic/workspace subtypes and the rational-bignum fix closed for
    # HEAP_SUBTYPE_RATIONAL. Run under ESHKOL_ARENA_POISON=1 so the freed
    # region arena is 0xCB-stamped and a missed interior pointer cannot pass
    # by luck (without poison the same defect is genuinely silent: the freed
    # bytes have not yet been overwritten).
    add_test(
        NAME region_evac_taylor_exact_runtime_smoke
        COMMAND $<TARGET_FILE:eshkol-run>
                -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/memory/region_evac_taylor_exact_test.esk"
                -L"${CMAKE_CURRENT_BINARY_DIR}"
    )
    set_tests_properties(region_evac_taylor_exact_runtime_smoke
        PROPERTIES
            TIMEOUT 300
            ENVIRONMENT "ESHKOL_ARENA_POISON=1;${STDLIB_CODEGEN_ENV}"
            PASS_REGULAR_EXPRESSION "PASS: region-evac exact-Taylor deep-walk"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    add_test(
        NAME region_evac_taylor_exact_aot_smoke
        COMMAND sh -c
            "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/region_evac_taylor_exact_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/memory/region_evac_taylor_exact_test.esk' -L'${CMAKE_CURRENT_BINARY_DIR}' && '${CMAKE_CURRENT_BINARY_DIR}/region_evac_taylor_exact_aot'"
    )
    set_tests_properties(region_evac_taylor_exact_aot_smoke
        PROPERTIES
            TIMEOUT 600
            ENVIRONMENT "ESHKOL_ARENA_POISON=1;${STDLIB_CODEGEN_ENV}"
            PASS_REGULAR_EXPRESSION "PASS: region-evac exact-Taylor deep-walk"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    # ESH-0214d: the native mixed-mode AD jet is an eight-double headerless
    # payload behind one DUAL_NUMBER tag. Its layout descriptor is shared by
    # packDualToTagged, the runtime allocators, and the region evacuator.
    # The poisoned JIT/AOT runs force the result to be read after region_pop.
    add_test(
        NAME region_evac_ad_jet_runtime_smoke
        COMMAND $<TARGET_FILE:eshkol-run>
                -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/memory/region_evac_ad_jet_test.esk"
                -L"${CMAKE_CURRENT_BINARY_DIR}"
    )
    set_tests_properties(region_evac_ad_jet_runtime_smoke
        PROPERTIES
            TIMEOUT 300
            ENVIRONMENT "ESHKOL_ARENA_POISON=1"
            PASS_REGULAR_EXPRESSION "PASS: region-evac mixed-mode AD jet"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    add_test(
        NAME region_evac_ad_jet_aot_smoke
        COMMAND sh -c
            "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/region_evac_ad_jet_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/memory/region_evac_ad_jet_test.esk' -L'${CMAKE_CURRENT_BINARY_DIR}' && '${CMAKE_CURRENT_BINARY_DIR}/region_evac_ad_jet_aot'"
    )
    set_tests_properties(region_evac_ad_jet_aot_smoke
        PROPERTIES
            TIMEOUT 600
            ENVIRONMENT "ESHKOL_ARENA_POISON=1"
            PASS_REGULAR_EXPRESSION "PASS: region-evac mixed-mode AD jet"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    # The standalone VM binary is only built under `NOT WIN32` (see the
    # `eshkol-vm-standalone-test` target below), so a `$<TARGET_FILE:...>` on it
    # here has no target to resolve on Windows and fails the whole configure.
    if(NOT WIN32)
        add_test(
            NAME region_evac_ad_jet_vm_smoke
            COMMAND sh -c
                "'$<TARGET_FILE:eshkol-run>' --profile hosted-vm --emit-eskb '${CMAKE_CURRENT_BINARY_DIR}/region_evac_ad_jet.eskb' '${CMAKE_CURRENT_SOURCE_DIR}/tests/memory/vm_region_evac_ad_test.esk' -L'${CMAKE_CURRENT_BINARY_DIR}' && '$<TARGET_FILE:eshkol-vm-standalone-test>' '${CMAKE_CURRENT_BINARY_DIR}/region_evac_ad_jet.eskb'"
        )
        set_tests_properties(region_evac_ad_jet_vm_smoke
            PROPERTIES
                TIMEOUT 600
                ENVIRONMENT "ESHKOL_ARENA_POISON=1;ESHKOL_VM_NO_DISASM=1"
                PASS_REGULAR_EXPRESSION "PASS: VM region-evac AD"
                FAIL_REGULAR_EXPRESSION "FAIL:|fatal signal")
    endif()

    # IF-08: parameters are arena objects whose current value, converter, and
    # malloc-owned dynamic-binding stack contain tagged values. The native
    # evacuator must walk those values before the parameter escapes its region.
    add_test(
        NAME region_evac_parameter_runtime_smoke
        COMMAND $<TARGET_FILE:eshkol-run>
                -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/memory/region_evac_parameter_test.esk"
                -L"${CMAKE_CURRENT_BINARY_DIR}"
    )
    set_tests_properties(region_evac_parameter_runtime_smoke
        PROPERTIES
            TIMEOUT 300
            ENVIRONMENT "ESHKOL_ARENA_POISON=1"
            PASS_REGULAR_EXPRESSION "PASS: parameter evacuation deep-walk"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    add_test(
        NAME region_evac_parameter_aot_smoke
        COMMAND sh -c
            "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/region_evac_parameter_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/memory/region_evac_parameter_test.esk' -L'${CMAKE_CURRENT_BINARY_DIR}' && ESHKOL_ARENA_POISON=1 '${CMAKE_CURRENT_BINARY_DIR}/region_evac_parameter_aot'"
    )
    set_tests_properties(region_evac_parameter_aot_smoke
        PROPERTIES
            TIMEOUT 600
            PASS_REGULAR_EXPRESSION "PASS: parameter evacuation deep-walk"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")

    # The reported with-region program: every variant (default blocks, a
    # 16 MiB size hint, no region) returns the same list on each engine. Body
    # and exit times are printed as a report and not asserted; the scaling
    # properties are checked by count in runtime_arena_growth_test and
    # vm_arena_growth.
    set(_region_exit_cost_source
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/memory/region_exit_cost_test.esk")
    add_test(NAME region_exit_cost_jit
        COMMAND $<TARGET_FILE:eshkol-run> -r "${_region_exit_cost_source}"
                -L"${CMAKE_CURRENT_BINARY_DIR}")
    add_test(NAME region_exit_cost_aot COMMAND ${CMAKE_COMMAND}
        "-DESHKOL_RUN=$<TARGET_FILE:eshkol-run>"
        "-DESHKOL_SOURCE=${_region_exit_cost_source}"
        "-DESHKOL_BINARY=${CMAKE_CURRENT_BINARY_DIR}/region_exit_cost_aot${CMAKE_EXECUTABLE_SUFFIX}"
        "-DESHKOL_LINK_DIR=${CMAKE_CURRENT_BINARY_DIR}"
        -DESHKOL_RUN_TIMEOUT=600
        -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_stdlib_aot.cmake")
    set(_region_exit_cost_tests region_exit_cost_jit region_exit_cost_aot)
    if(NOT WIN32)
        add_test(NAME region_exit_cost_vm COMMAND ${CMAKE_COMMAND}
            "-DESHKOL_RUN=$<TARGET_FILE:eshkol-run>"
            "-DESHKOL_VM=$<TARGET_FILE:eshkol-vm-standalone-test>"
            "-DESHKOL_SOURCE=${_region_exit_cost_source}"
            "-DESHKOL_BINARY=${CMAKE_CURRENT_BINARY_DIR}/region_exit_cost.eskb"
            "-DESHKOL_LINK_DIR=${CMAKE_CURRENT_BINARY_DIR}"
            -DESHKOL_RUN_TIMEOUT=600
            -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_stdlib_aot.cmake")
        list(APPEND _region_exit_cost_tests region_exit_cost_vm)
    endif()
    set_tests_properties(${_region_exit_cost_tests}
        PROPERTIES
            TIMEOUT 900
            LABELS "memory;regions;parity"
            ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_JIT_CACHE=0;ESHKOL_VM_NO_DISASM=1"
            PASS_REGULAR_EXPRESSION "RESULT: PASS"
            FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|LLVM module verification failed|fatal signal|refusing to compile|Source parsing failed|Compilation refused|CMake Error")

    # Routes by which region data can outlive its region (outer vector, hash
    # table, pair, closure, top-level set!, continuation, nested result), with
    # freed memory and indices reused before anything is read back. The VM also runs it with the
    # independent post-exit audit made fatal.
    set(_region_escape_routes_source
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/memory/region_escape_routes_test.esk")
    add_test(NAME region_escape_routes_jit
        COMMAND $<TARGET_FILE:eshkol-run> -r "${_region_escape_routes_source}"
                -L"${CMAKE_CURRENT_BINARY_DIR}")
    add_test(NAME region_escape_routes_aot COMMAND ${CMAKE_COMMAND}
        "-DESHKOL_RUN=$<TARGET_FILE:eshkol-run>"
        "-DESHKOL_SOURCE=${_region_escape_routes_source}"
        "-DESHKOL_BINARY=${CMAKE_CURRENT_BINARY_DIR}/region_escape_routes_aot${CMAKE_EXECUTABLE_SUFFIX}"
        "-DESHKOL_LINK_DIR=${CMAKE_CURRENT_BINARY_DIR}"
        -DESHKOL_RUN_TIMEOUT=600
        -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_stdlib_aot.cmake")
    # Promise memo, enclosing-local and captured-variable set! routes.
    set(_region_escape_mutable_source
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/memory/region_escape_mutable_state_test.esk")
    add_test(NAME region_escape_mutable_state_jit
        COMMAND $<TARGET_FILE:eshkol-run> -r "${_region_escape_mutable_source}"
                -L"${CMAKE_CURRENT_BINARY_DIR}")
    add_test(NAME region_escape_mutable_state_aot COMMAND ${CMAKE_COMMAND}
        "-DESHKOL_RUN=$<TARGET_FILE:eshkol-run>"
        "-DESHKOL_SOURCE=${_region_escape_mutable_source}"
        "-DESHKOL_BINARY=${CMAKE_CURRENT_BINARY_DIR}/region_escape_mutable_state_aot${CMAKE_EXECUTABLE_SUFFIX}"
        "-DESHKOL_LINK_DIR=${CMAKE_CURRENT_BINARY_DIR}"
        -DESHKOL_RUN_TIMEOUT=600
        -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_stdlib_aot.cmake")
    # Captures taken in a named let inside a region, read after the exit has
    # pruned the records of the closures it freed and the frame's slots are reused.
    set(_region_namedlet_prune_source
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/memory/region_namedlet_capture_prune_test.esk")
    add_test(NAME region_namedlet_capture_prune_jit
        COMMAND $<TARGET_FILE:eshkol-run> -r "${_region_namedlet_prune_source}"
                -L"${CMAKE_CURRENT_BINARY_DIR}")
    add_test(NAME region_namedlet_capture_prune_aot COMMAND ${CMAKE_COMMAND}
        "-DESHKOL_RUN=$<TARGET_FILE:eshkol-run>"
        "-DESHKOL_SOURCE=${_region_namedlet_prune_source}"
        "-DESHKOL_BINARY=${CMAKE_CURRENT_BINARY_DIR}/region_namedlet_capture_prune_aot${CMAKE_EXECUTABLE_SUFFIX}"
        "-DESHKOL_LINK_DIR=${CMAKE_CURRENT_BINARY_DIR}"
        -DESHKOL_RUN_TIMEOUT=600
        -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_stdlib_aot.cmake")
    # An assignment cell reached other than through a closure capture: value
    # stored into an outer vector, a continuation re-entering its scope, nested
    # region writes, and accessors returned past the binding procedure.
    set(_region_cell_routes_source
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/memory/region_assignment_cell_routes_test.esk")
    add_test(NAME region_assignment_cell_routes_jit
        COMMAND $<TARGET_FILE:eshkol-run> -r "${_region_cell_routes_source}"
                -L"${CMAKE_CURRENT_BINARY_DIR}")
    add_test(NAME region_assignment_cell_routes_aot COMMAND ${CMAKE_COMMAND}
        "-DESHKOL_RUN=$<TARGET_FILE:eshkol-run>"
        "-DESHKOL_SOURCE=${_region_cell_routes_source}"
        "-DESHKOL_BINARY=${CMAKE_CURRENT_BINARY_DIR}/region_assignment_cell_routes_aot${CMAKE_EXECUTABLE_SUFFIX}"
        "-DESHKOL_LINK_DIR=${CMAKE_CURRENT_BINARY_DIR}"
        -DESHKOL_RUN_TIMEOUT=600
        -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_stdlib_aot.cmake")
    set(_region_escape_routes_tests region_escape_routes_jit region_escape_routes_aot
        region_escape_mutable_state_jit region_escape_mutable_state_aot
        region_namedlet_capture_prune_jit region_namedlet_capture_prune_aot
        region_assignment_cell_routes_jit region_assignment_cell_routes_aot)
    if(NOT WIN32)
        add_test(NAME region_escape_routes_vm
            COMMAND $<TARGET_FILE:eshkol-vm-standalone-test> "${_region_escape_routes_source}")
        add_test(NAME region_escape_routes_vm_verify
            COMMAND $<TARGET_FILE:eshkol-vm-standalone-test> "${_region_escape_routes_source}")
        set_tests_properties(region_escape_routes_vm_verify PROPERTIES
            ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_VM_NO_DISASM=1;ESHKOL_VM_REGION_VERIFY=1;ESHKOL_VM_REGION_VERIFY_FATAL=1")
        add_test(NAME region_namedlet_capture_prune_vm
            COMMAND $<TARGET_FILE:eshkol-vm-standalone-test> "${_region_namedlet_prune_source}")
        add_test(NAME region_assignment_cell_routes_vm
            COMMAND $<TARGET_FILE:eshkol-vm-standalone-test> "${_region_cell_routes_source}")
        list(APPEND _region_escape_routes_tests region_escape_routes_vm
             region_escape_routes_vm_verify region_namedlet_capture_prune_vm
             region_assignment_cell_routes_vm)
    endif()
    set_tests_properties(${_region_escape_routes_tests}
        PROPERTIES
            TIMEOUT 600
            LABELS "memory;regions;parity"
            PASS_REGULAR_EXPRESSION "RESULT: PASS"
            FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|AUDIT|LLVM module verification failed|fatal signal|refusing to compile|Source parsing failed|Compilation refused|CMake Error")
    set_tests_properties(region_escape_routes_jit region_escape_routes_aot
        region_escape_mutable_state_jit region_escape_mutable_state_aot
        region_namedlet_capture_prune_jit region_namedlet_capture_prune_aot
        region_assignment_cell_routes_jit region_assignment_cell_routes_aot
        PROPERTIES ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_JIT_CACHE=0")
    if(NOT WIN32)
        set_tests_properties(region_escape_routes_vm region_namedlet_capture_prune_vm
            region_assignment_cell_routes_vm
            PROPERTIES
            ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_VM_NO_DISASM=1")
        add_test(NAME region_escape_mutable_state_vm
            COMMAND $<TARGET_FILE:eshkol-vm-standalone-test> "${_region_escape_mutable_source}")
        add_test(NAME region_escape_mutable_state_vm_verify
            COMMAND $<TARGET_FILE:eshkol-vm-standalone-test> "${_region_escape_mutable_source}")
        set_tests_properties(region_escape_mutable_state_vm region_escape_mutable_state_vm_verify
            PROPERTIES
                TIMEOUT 600
                LABELS "memory;regions;vm"
                PASS_REGULAR_EXPRESSION "RESULT: PASS"
                FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|AUDIT|fatal signal|refusing to compile|Source parsing failed|Compilation refused|CMake Error"
                ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_VM_NO_DISASM=1")
        set_tests_properties(region_escape_mutable_state_vm_verify PROPERTIES
            ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_VM_NO_DISASM=1;ESHKOL_VM_REGION_VERIFY=1;ESHKOL_VM_REGION_VERIFY_FATAL=1")
        # Same three region programs in the shipping configuration, with every
        # remembered-set mark checked against a whole-heap mark (fatal on a miss).
        foreach(_audit_case
                region_escape_routes:${_region_escape_routes_source}
                region_escape_mutable_state:${_region_escape_mutable_source}
                region_namedlet_capture_prune:${_region_namedlet_prune_source}
                region_assignment_cell_routes:${_region_cell_routes_source})
            string(REGEX REPLACE ":.*" "" _audit_name "${_audit_case}")
            string(REGEX REPLACE "^[^:]*:" "" _audit_src "${_audit_case}")
            add_test(NAME ${_audit_name}_vm_audit
                COMMAND $<TARGET_FILE:eshkol-vm-standalone-test> "${_audit_src}")
            # ESHKOL_VM_REGION_STATS makes the lane state how its exits were
            # marked, and "audited=0" fails it: an audit lane whose exits all
            # fell back to the whole-heap mark checked the remembered set on
            # nothing and must not report success.
            set_tests_properties(${_audit_name}_vm_audit PROPERTIES
                TIMEOUT 600
                LABELS "memory;regions;vm"
                PASS_REGULAR_EXPRESSION "RESULT: PASS"
                FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|AUDIT|fatal signal|refusing to compile|Source parsing failed|Compilation refused|CMake Error|audited=0 "
                ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_VM_NO_DISASM=1;ESHKOL_VM_REGION_AUDIT_REMEMBERED=1;ESHKOL_VM_REGION_STATS=1")
        endforeach()
    endif()

    # A build directory that was configured in another source tree keeps that
    # tree's absolute paths in its dependency records, so a header changed here
    # rebuilds none of its includers and the link picks up a stale object.
    add_test(NAME build_dep_identity COMMAND "${Python3_EXECUTABLE}"
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/build_dep_identity.py"
        "${CMAKE_CURRENT_SOURCE_DIR}" "${CMAKE_CURRENT_BINARY_DIR}")
    set_tests_properties(build_dep_identity PROPERTIES
        TIMEOUT 120 LABELS "toolchain;build"
        PASS_REGULAR_EXPRESSION "RESULT: PASS" FAIL_REGULAR_EXPRESSION "FAIL:")

    # A region object stored into a longer-lived container (vector-set!,
    # set-car!, set-cdr!) keeps its identity while the region is live: the
    # write barrier records the slot and promotes at the region's release
    # (region_flush_remembered), so updates through the held reference are seen
    # through the container before and after exit. Same program on JIT, AOT and
    # the bytecode VM, whose non-moving evacuator is the reference.
    add_test(
        NAME region_store_identity_jit
        COMMAND $<TARGET_FILE:eshkol-run> -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/memory/region_store_identity_test.esk" -L"${CMAKE_CURRENT_BINARY_DIR}")
    set_tests_properties(region_store_identity_jit
        PROPERTIES
            TIMEOUT 300
            ENVIRONMENT "ESHKOL_ARENA_POISON=1"
            PASS_REGULAR_EXPRESSION "region store identity: ALL PASS"
            FAIL_REGULAR_EXPRESSION "FAIL|LLVM module verification failed|fatal signal")
    add_test(
        NAME region_store_identity_aot
        COMMAND sh -c
            "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/region_store_identity_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/memory/region_store_identity_test.esk' -L'${CMAKE_CURRENT_BINARY_DIR}' && ESHKOL_ARENA_POISON=1 '${CMAKE_CURRENT_BINARY_DIR}/region_store_identity_aot'")
    set_tests_properties(region_store_identity_aot
        PROPERTIES
            TIMEOUT 600
            PASS_REGULAR_EXPRESSION "region store identity: ALL PASS"
            FAIL_REGULAR_EXPRESSION "FAIL|LLVM module verification failed|fatal signal")
    # Not `if(TARGET eshkol-vm-standalone-test)`: that target is defined further
    # down this file, so the probe would read false here and drop the VM route.
    # NOT WIN32 is the condition that governs the target's own definition.
    if(NOT WIN32)
        add_test(
            NAME region_store_identity_vm
            COMMAND sh -c
                "'$<TARGET_FILE:eshkol-run>' --profile hosted-vm --emit-eskb '${CMAKE_CURRENT_BINARY_DIR}/region_store_identity.eskb' '${CMAKE_CURRENT_SOURCE_DIR}/tests/memory/region_store_identity_test.esk' -L'${CMAKE_CURRENT_BINARY_DIR}' && '$<TARGET_FILE:eshkol-vm-standalone-test>' '${CMAKE_CURRENT_BINARY_DIR}/region_store_identity.eskb'")
        set_tests_properties(region_store_identity_vm
            PROPERTIES
                TIMEOUT 600
                PASS_REGULAR_EXPRESSION "region store identity: ALL PASS"
                FAIL_REGULAR_EXPRESSION "FAIL|fatal signal")
    endif()

    if(UNIX AND CMAKE_GENERATOR MATCHES "Ninja|Makefiles")
        add_test(NAME llvm_codegen_definition COMMAND "${Python3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/codegen/codegen_definition_test.py" "${CMAKE_CURRENT_BINARY_DIR}")
    endif()
    if(ESHKOL_XLA_ENABLED)
        foreach(_engine jit aot)
            add_test(NAME xla_dispatch_switches_${_engine} COMMAND "${Python3_EXECUTABLE}"
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/xla/dispatch_switches.py"
                $<TARGET_FILE:eshkol-run> "${CMAKE_CURRENT_BINARY_DIR}" "${_engine}")
            set_tests_properties(xla_dispatch_switches_${_engine} PROPERTIES
                ENVIRONMENT "${STDLIB_CODEGEN_ENV}" TIMEOUT 360)
        endforeach()
    endif()
    foreach(_fixture vm_parity/corpus/58_rationalize_r7rs stdlib/matrix_dimension_test signal/butterworth_response_test stdlib/test_condition_counts)
        get_filename_component(_name "${_fixture}" NAME)
        set(_src "${CMAKE_CURRENT_SOURCE_DIR}/tests/${_fixture}.esk")
        if(_name STREQUAL "test_condition_counts")
            set(_cc_wrap "import subprocess, sys; r = subprocess.run(sys.argv[1:], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True); ok = (r.returncode == 0 and 'PASS: condition counts' in r.stdout); print('PASS: condition counts' if ok else r.stdout); sys.exit(0 if ok else (r.returncode or 1))")
            add_test(NAME ${_name}_jit COMMAND "${Python3_EXECUTABLE}" -c "${_cc_wrap}" $<TARGET_FILE:eshkol-run> -r "${_src}" "-L${CMAKE_CURRENT_BINARY_DIR}")
            add_test(NAME ${_name}_aot COMMAND "${Python3_EXECUTABLE}" -c "${_cc_wrap}" sh -c
                "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/${_name}' '${_src}' -L'${CMAKE_CURRENT_BINARY_DIR}' && '${CMAKE_CURRENT_BINARY_DIR}/${_name}'")
            set(_engines ${_name}_jit ${_name}_aot)
            if(NOT WIN32)
                add_test(NAME ${_name}_vm COMMAND "${Python3_EXECUTABLE}" -c "${_cc_wrap}" $<TARGET_FILE:eshkol-vm-standalone-test> "${_src}")
                list(APPEND _engines ${_name}_vm)
            endif()
        else()
            add_test(NAME ${_name}_jit COMMAND $<TARGET_FILE:eshkol-run> -r "${_src}" "-L${CMAKE_CURRENT_BINARY_DIR}")
            add_test(NAME ${_name}_aot COMMAND sh -c
                "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/${_name}' '${_src}' -L'${CMAKE_CURRENT_BINARY_DIR}' && '${CMAKE_CURRENT_BINARY_DIR}/${_name}'")
            set(_engines ${_name}_jit ${_name}_aot)
            if(NOT WIN32)
                add_test(NAME ${_name}_vm COMMAND $<TARGET_FILE:eshkol-vm-standalone-test> "${_src}")
                list(APPEND _engines ${_name}_vm)
            endif()
        endif()
        set_tests_properties(${_engines} PROPERTIES PASS_REGULAR_EXPRESSION "PASS: (rational intervals|matrix dimensions|Butterworth response|condition counts)" TIMEOUT 300 WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
            ENVIRONMENT "${STDLIB_CODEGEN_ENV};ESHKOL_LIB_DIR=${CMAKE_CURRENT_BINARY_DIR};ESHKOL_JIT_CACHE=0;ESHKOL_VM_NO_DISASM=1")
    endforeach()
    # VM-semantics fixtures also run through the native JIT and AOT so the
    # shared contracts are checked in every execution lane, not only by the
    # VM differential harness.
    foreach(_vm_semantics_fixture
            72_load_path_literal
            73_vm_tail_position_forms
            74_mutual_recursion_interleaved)
        add_test(
            NAME ${_vm_semantics_fixture}_native_jit_smoke
            COMMAND $<TARGET_FILE:eshkol-run> -r
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/vm_parity/corpus/${_vm_semantics_fixture}.esk"
                    -L"${CMAKE_CURRENT_BINARY_DIR}"
        )
        set_tests_properties(${_vm_semantics_fixture}_native_jit_smoke
            PROPERTIES
                TIMEOUT 300
                PASS_REGULAR_EXPRESSION "PASS:"
                FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
        add_test(
            NAME ${_vm_semantics_fixture}_native_aot_smoke
            COMMAND sh -c
                "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/${_vm_semantics_fixture}_native_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/vm_parity/corpus/${_vm_semantics_fixture}.esk' -L'${CMAKE_CURRENT_BINARY_DIR}' && '${CMAKE_CURRENT_BINARY_DIR}/${_vm_semantics_fixture}_native_aot'"
        )
        set_tests_properties(${_vm_semantics_fixture}_native_aot_smoke
            PROPERTIES
                TIMEOUT 600
                PASS_REGULAR_EXPRESSION "PASS:"
                FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    endforeach()
    # `hessian` over a lambda that CAPTURES free variables. A capturing lambda
    # is lowered with one extra pointer parameter per capture; the scalar
    # Hessian arm called it with the seeded jet ALONE, so
    # `(define (hwrap q) (hessian (lambda (t) (* q t t t)) 2.0))` failed LLVM
    # module verification ("Incorrect number of arguments passed to called
    # function") on every route. BOTH lanes: the failure was a verifier abort
    # in the JIT and a compile failure in AOT, and `laplacian` delegates to
    # `hessian`, so both operators regress together.
    add_test(
        NAME hessian_capture_arity_runtime_smoke
        COMMAND $<TARGET_FILE:eshkol-run>
                -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/hessian_capture_arity_test.esk"
                -L"${CMAKE_CURRENT_BINARY_DIR}"
    )
    set_tests_properties(hessian_capture_arity_runtime_smoke
        PROPERTIES
            TIMEOUT 300
            PASS_REGULAR_EXPRESSION "PASS: hessian over parameter-capturing lambdas"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    add_test(
        NAME hessian_capture_arity_aot_smoke
        COMMAND sh -c
            "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/hessian_capture_arity_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/hessian_capture_arity_test.esk' -L'${CMAKE_CURRENT_BINARY_DIR}' && '${CMAKE_CURRENT_BINARY_DIR}/hessian_capture_arity_aot'"
    )
    set_tests_properties(hessian_capture_arity_aot_smoke
        PROPERTIES
            TIMEOUT 600
            PASS_REGULAR_EXPRESSION "PASS: hessian over parameter-capturing lambdas"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    if(NOT WIN32)
        add_test(NAME vm_hyperdual_dispatch_reference COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/hyperdual_dispatch_reference.py
            ${CMAKE_CURRENT_SOURCE_DIR}/lib/backend)
        add_test(NAME site_scalar_hessian_jit
            COMMAND ${CMAKE_COMMAND} -E env ESHKOL_JIT_CACHE=0
                $<TARGET_FILE:eshkol-run> -r
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/site_scalar_hessian_test.esk")
        add_test(NAME site_scalar_hessian_aot
            COMMAND sh -c
                "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/site_scalar_hessian_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/site_scalar_hessian_test.esk' -L'${CMAKE_CURRENT_BINARY_DIR}' && '${CMAKE_CURRENT_BINARY_DIR}/site_scalar_hessian_aot'")
        add_test(NAME site_scalar_hessian_vm
            COMMAND $<TARGET_FILE:eshkol-vm-standalone-test>
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/site_scalar_hessian_test.esk")
        set_tests_properties(site_scalar_hessian_jit site_scalar_hessian_aot site_scalar_hessian_vm
            PROPERTIES TIMEOUT 120
                PASS_REGULAR_EXPRESSION "site scalar Hessian PASS"
                FAIL_REGULAR_EXPRESSION "ERROR:|FAIL:|fatal signal")
        function(eshkol_add_numeric_test name source)
            foreach(engine IN LISTS ARGN)
                if(engine STREQUAL "vm")
                    add_test(NAME ${name}_vm COMMAND $<TARGET_FILE:eshkol-vm-standalone-test>
                        "${CMAKE_CURRENT_SOURCE_DIR}/${source}")
                elseif(engine STREQUAL "jit")
                    add_test(NAME ${name}_jit COMMAND $<TARGET_FILE:eshkol-run> -r
                        "${CMAKE_CURRENT_SOURCE_DIR}/${source}" -L${CMAKE_CURRENT_BINARY_DIR})
                elseif(engine STREQUAL "aot")
                    add_test(NAME ${name}_aot COMMAND sh -c
                        "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/${name}_aot' '${CMAKE_CURRENT_SOURCE_DIR}/${source}' -L'${CMAKE_CURRENT_BINARY_DIR}' && '${CMAKE_CURRENT_BINARY_DIR}/${name}_aot'")
                endif()
                set_tests_properties(${name}_${engine} PROPERTIES
                    ENVIRONMENT "ESHKOL_JIT_CACHE=0;ESHKOL_VM_NO_DISASM=1"
                    PASS_REGULAR_EXPRESSION "PASS ${name}"
                    FAIL_REGULAR_EXPRESSION "FAIL|LLVM module verification failed|fatal signal")
            endforeach()
        endfunction()
        eshkol_add_numeric_test(reverse_tape_operands tests/ad/reverse_tape_operands.esk vm)
        eshkol_add_numeric_test(bce_probability_bounds tests/ml/bce_probability_bounds.esk jit aot)
        eshkol_add_numeric_test(rigid_motion_maps tests/vm/rigid_motion_maps.esk vm)
        eshkol_add_numeric_test(rotation_log_cover tests/vm/rotation_log_cover.esk vm)
        eshkol_add_numeric_test(reduction_empty_axis tests/tensor/reduction_empty_axis.esk jit aot vm)
        eshkol_add_numeric_test(padding_mask_attention tests/ml/padding_mask_attention.esk jit aot)
        eshkol_add_numeric_test(seeded_tensor_reductions tests/xla/seeded_tensor_reductions.esk jit aot)
        eshkol_add_numeric_test(factor_graph_capacity tests/vm/factor_graph_capacity.esk jit aot vm)
        add_test(NAME ce0_bethe_and_kb_parity_jit
            COMMAND $<TARGET_FILE:eshkol-run> -r
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/logic/ce0_bethe_and_kb_parity_test.esk"
                -L${CMAKE_CURRENT_BINARY_DIR})
        add_test(NAME ce0_bethe_and_kb_parity_aot
            COMMAND sh -c
                "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/ce0_bethe_and_kb_parity_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/logic/ce0_bethe_and_kb_parity_test.esk' -L'${CMAKE_CURRENT_BINARY_DIR}' && '${CMAKE_CURRENT_BINARY_DIR}/ce0_bethe_and_kb_parity_aot'")
        add_test(NAME ce0_bethe_and_kb_parity_vm
            COMMAND $<TARGET_FILE:eshkol-vm-standalone-test>
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/logic/ce0_bethe_and_kb_parity_test.esk")
        set_tests_properties(ce0_bethe_and_kb_parity_jit PROPERTIES ENVIRONMENT "ESHKOL_JIT_CACHE=0")
        set_tests_properties(ce0_bethe_and_kb_parity_jit ce0_bethe_and_kb_parity_aot ce0_bethe_and_kb_parity_vm
            PROPERTIES TIMEOUT 120
                PASS_REGULAR_EXPRESSION "CE-0 PARITY RESULT: PASS"
                FAIL_REGULAR_EXPRESSION "FAIL:|ERROR:|LLVM module verification failed|fatal signal")
        eshkol_add_numeric_test(exact_integer_boundaries tests/ad/exact_integer_boundaries.esk jit aot vm)
        eshkol_add_numeric_test(exact_zero_quotients tests/ad/exact_zero_quotients.esk jit aot vm)
        eshkol_add_numeric_test(variable_power_slope tests/ad/variable_power_slope.esk jit aot vm)
        eshkol_add_numeric_test(reverse_rational_coefficient tests/ad/reverse_rational_coefficient.esk jit aot vm)
        eshkol_add_numeric_test(dual_constant_poles tests/ad/dual_constant_poles.esk jit aot vm)

        # ADR-0027 / ADR-0057: nested differentiation to depth 4 in every
        # mode (forward, reverse and mixed), confusion controls, exact Taylor
        # coefficients and more than 2^16 passes in one process, on the native
        # JIT, AOT and the bytecode VM.
        add_test(NAME nested_depth_matrix_jit
            COMMAND $<TARGET_FILE:eshkol-run> -r
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/nested_depth_matrix_test.esk"
                -L${CMAKE_CURRENT_BINARY_DIR})
        add_test(NAME nested_depth_matrix_aot
            COMMAND sh -c
                "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/nested_depth_matrix_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/nested_depth_matrix_test.esk' -L'${CMAKE_CURRENT_BINARY_DIR}' && '${CMAKE_CURRENT_BINARY_DIR}/nested_depth_matrix_aot'")
        add_test(NAME nested_depth_matrix_vm
            COMMAND $<TARGET_FILE:eshkol-vm-standalone-test>
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/nested_depth_matrix_test.esk")
        set_tests_properties(nested_depth_matrix_jit PROPERTIES ENVIRONMENT "ESHKOL_JIT_CACHE=0")
        set_tests_properties(nested_depth_matrix_jit nested_depth_matrix_aot nested_depth_matrix_vm
            PROPERTIES TIMEOUT 600
                PASS_REGULAR_EXPRESSION "PASS: nested depth matrix [0-9]+/[0-9]+ checks"
                FAIL_REGULAR_EXPRESSION "ERROR:|FAIL:|TOTAL FAILURES|LLVM module verification failed|fatal signal")
        add_test(
            NAME hessian_capture_scalar_vm_smoke
            COMMAND sh -c
                "'$<TARGET_FILE:eshkol-run>' --profile hosted-vm --emit-eskb '${CMAKE_CURRENT_BINARY_DIR}/hessian_capture_scalar.eskb' '${CMAKE_CURRENT_SOURCE_DIR}/tests/vm_parity/corpus/hessian_capture_scalar.esk' -L'${CMAKE_CURRENT_BINARY_DIR}' && '$<TARGET_FILE:eshkol-vm-standalone-test>' '${CMAKE_CURRENT_BINARY_DIR}/hessian_capture_scalar.eskb'"
        )
        set_tests_properties(hessian_capture_scalar_vm_smoke
            PROPERTIES
                TIMEOUT 300
                PASS_REGULAR_EXPRESSION "hessian_capture_scalar:.*PASS"
                FAIL_REGULAR_EXPRESSION "FAIL:|fatal signal")
        # ADR-0027 (docs/design/adr/0027-recursive-taylor-level-carrier.md):
        # the VM level carrier and the real/complex/tensor boundary it rides
        # through. Each program runs on the bytecode VM and on the browser VM
        # (site/static/eshkol-vm.js, the same sources compiled to WebAssembly,
        # driven by node); the ones whose native answers are already in force
        # also run on the native JIT. Ledger: SW-154 (the two matrices),
        # SW-193, SW-194, SW-199, SW-200, SW-202, SW-203, SW-218, SW-219, SW-220,
        # SW-222, SW-224, SW-225.
        find_program(ESHKOL_VM_CARRIER_NODE node)
        if(ESHKOL_VM_CARRIER_NODE)
            add_test(NAME wasm_repl_source_contract COMMAND ${ESHKOL_VM_CARRIER_NODE}
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/vm/wasm_repl_source_contract.js"
                "${CMAKE_CURRENT_SOURCE_DIR}/site/static/eshkol-vm.js")
        endif()
        add_test(NAME gensym_sequence_aot
            COMMAND sh -c
                "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/gensym_sequence' '${CMAKE_CURRENT_SOURCE_DIR}/tests/control_flow/gensym_test.esk' -L'${CMAKE_CURRENT_BINARY_DIR}' && '${CMAKE_CURRENT_BINARY_DIR}/gensym_sequence'")
        set_tests_properties(gensym_sequence_aot PROPERTIES
            PASS_REGULAR_EXPRESSION "RESULT: ALL PASS" FAIL_REGULAR_EXPRESSION "FAIL:")
        set(_esh_vm_carrier_tests
            "gensym_sequence|tests/control_flow/gensym_test.esk|RESULT: ALL PASS|all"
            "nested_towers_matrix|tests/ad/nested_towers_matrix_test.esk|PASS: nested towers matrix|vm"
            "nested_operator_matrix|tests/ad/nested_operator_matrix_test.esk|PASS: nested operator matrix|vm"
            "vm_nested_holomorphic|tests/ad/vm_nested_holomorphic_test.esk|PASS: VM nested holomorphic derivatives|all"
            "site_scalar_hessian|tests/ad/site_scalar_hessian_test.esk|site scalar Hessian PASS|browser"
            "complex_exact_parts|tests/complex/complex_exact_parts_test.esk|PASS: complex exact parts|all"
            "vm_complex_intermediate_taylor|tests/ad/vm_complex_intermediate_taylor_test.esk|PASS: complex intermediate Taylor|vm"
            "tensor_full_reduction|tests/tensor/tensor_full_reduction_test.esk|PASS: tensor full reductions|all"
            "complex_negate_abs|tests/complex/complex_negate_abs_test.esk|PASS: complex negate and abs|all"
            "vm_region_evac_level_carrier|tests/memory/vm_region_evac_level_carrier_test.esk|PASS: VM region-evac level carrier|vm"
            "nested_operator_levels|tests/ad/nested_operator_levels_test.esk|PASS: nested operator levels|vm"
            "vm_inverse_trig_orders|tests/ad/vm_inverse_trig_orders_test.esk|PASS: inverse trig orders|vm"
            "vm_exact_division_by_zero|tests/ad/vm_exact_division_by_zero_test.esk|PASS: exact division by zero raises|vm"
            "vm_math_first_class|tests/ad/vm_math_first_class_test.esk|PASS: VM first-class math|vm"
            "division_pole|tests/ad/division_pole_test.esk|PASS: division_pole|vm"
            "vm_no_leaked_carrier|tests/ad/vm_no_leaked_carrier_test.esk|PASS: no leaked carrier|vm"
            "taylor_integral_family|tests/ad/taylor_integral_family_test.esk|PASS: taylor_integral_family|vm"
            "complex_carrier_math|tests/ad/complex_carrier_math_test.esk|PASS: complex_carrier_math|vm"
            "unary_numeric_builtin_carriers|tests/ad/unary_numeric_builtin_carriers_test.esk|PASS: unary_numeric_builtin_carriers|vm"
            "with_region_internal_define|tests/memory/with_region_internal_define_test.esk|PASS: with-region internal define|all"
            "with_region_toplevel_define|tests/memory/with_region_toplevel_define_test.esk|PASS: with-region top-level define|all"
            "toplevel_begin_define|tests/vm/toplevel_begin_define_test.esk|PASS: top-level begin define|all"
            "toplevel_begin_splice|tests/bindings/toplevel_begin_splice_test.esk|PASS: top-level begin splice|all"
            # #550: malformed tensor shapes raise error objects everywhere.
            "malformed_shape_matrix|tests/tensor/malformed_shape_matrix_test.esk|PASS: malformed shape matrix|all")
        foreach(_esh_spec IN LISTS _esh_vm_carrier_tests)
            string(REPLACE "|" ";" _esh_parts "${_esh_spec}")
            list(GET _esh_parts 0 _esh_name)
            list(GET _esh_parts 1 _esh_file)
            list(GET _esh_parts 2 _esh_pass)
            list(GET _esh_parts 3 _esh_engines)
            set(_esh_fail "FAIL:|TOTAL FAILURES|ERROR: VM terminated|WASM-RUNNER-EXCEPTION|fatal signal")
            set(_esh_names "")
            if(NOT _esh_engines STREQUAL "browser")
                add_test(NAME ${_esh_name}_vm
                    COMMAND ${CMAKE_COMMAND} -E env ESHKOL_VM_NO_DISASM=1 ESHKOL_ARENA_POISON=1
                        $<TARGET_FILE:eshkol-vm-standalone-test>
                        "${CMAKE_CURRENT_SOURCE_DIR}/${_esh_file}")
                list(APPEND _esh_names ${_esh_name}_vm)
            endif()
            if(ESHKOL_VM_CARRIER_NODE)
                add_test(NAME ${_esh_name}_browser_vm
                    COMMAND ${ESHKOL_VM_CARRIER_NODE}
                        "${CMAKE_CURRENT_SOURCE_DIR}/scripts/lib/wasm_diff_runner.js"
                        "${CMAKE_CURRENT_SOURCE_DIR}/site/static/eshkol-vm.js"
                        "${CMAKE_CURRENT_SOURCE_DIR}/${_esh_file}")
                list(APPEND _esh_names ${_esh_name}_browser_vm)
            endif()
            if(_esh_engines STREQUAL "all")
                add_test(NAME ${_esh_name}_jit
                    COMMAND ${CMAKE_COMMAND} -E env ESHKOL_JIT_CACHE=0
                        $<TARGET_FILE:eshkol-run> -r
                        "${CMAKE_CURRENT_SOURCE_DIR}/${_esh_file}"
                        -L "${CMAKE_CURRENT_BINARY_DIR}")
                list(APPEND _esh_names ${_esh_name}_jit)
            endif()
            set_tests_properties(${_esh_names}
                PROPERTIES
                    TIMEOUT 600
                    PASS_REGULAR_EXPRESSION "${_esh_pass}"
                    FAIL_REGULAR_EXPRESSION "${_esh_fail}")
        endforeach()
    endif()
    # #550: the malformed-shape matrix on the AOT engine (the JIT, VM and
    # browser VM rows are registered with the engine matrix above).
    add_test(
        NAME malformed_shape_matrix_aot
        COMMAND sh -c
            "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/malformed_shape_matrix_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/tensor/malformed_shape_matrix_test.esk' -L'${CMAKE_CURRENT_BINARY_DIR}' && '${CMAKE_CURRENT_BINARY_DIR}/malformed_shape_matrix_aot'"
    )
    set_tests_properties(malformed_shape_matrix_aot
        PROPERTIES
            TIMEOUT 600
            PASS_REGULAR_EXPRESSION "PASS: malformed shape matrix"
            FAIL_REGULAR_EXPRESSION "FAIL:|TOTAL FAILURES|fatal signal")
    add_test(
        NAME i128_generic_runtime_smoke
        COMMAND $<TARGET_FILE:eshkol-run>
                -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/types/i128_test.esk"
                -L"${CMAKE_CURRENT_BINARY_DIR}"
    )
    set_tests_properties(i128_generic_runtime_smoke
        PROPERTIES
            TIMEOUT 300
            PASS_REGULAR_EXPRESSION "ALL i128 TESTS PASSED"
            FAIL_REGULAR_EXPRESSION ": FAIL|fatal signal")
    add_test(
        NAME i128_generic_aot_smoke
        COMMAND sh -c
            "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/i128_generic_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/types/i128_test.esk' -L'${CMAKE_CURRENT_BINARY_DIR}' && '${CMAKE_CURRENT_BINARY_DIR}/i128_generic_aot'"
    )
    set_tests_properties(i128_generic_aot_smoke
        PROPERTIES
            TIMEOUT 600
            PASS_REGULAR_EXPRESSION "ALL i128 TESTS PASSED"
            FAIL_REGULAR_EXPRESSION ": FAIL|fatal signal")
    if(NOT WIN32)
        add_test(
            NAME i128_generic_vm_smoke
            COMMAND sh -c
                "'$<TARGET_FILE:eshkol-run>' --profile hosted-vm --emit-eskb '${CMAKE_CURRENT_BINARY_DIR}/i128_generic.eskb' '${CMAKE_CURRENT_SOURCE_DIR}/tests/types/i128_test.esk' -L'${CMAKE_CURRENT_BINARY_DIR}' && '$<TARGET_FILE:eshkol-vm-standalone-test>' '${CMAKE_CURRENT_BINARY_DIR}/i128_generic.eskb'"
        )
        set_tests_properties(i128_generic_vm_smoke
            PROPERTIES
                TIMEOUT 600
                PASS_REGULAR_EXPRESSION "ALL i128 TESTS PASSED"
                FAIL_REGULAR_EXPRESSION ": FAIL|fatal signal")
    endif()
    add_test(
        NAME empty_collection_runtime_smoke
        COMMAND $<TARGET_FILE:eshkol-run>
                -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/collections/empty_collection_test.esk"
                -L"${CMAKE_CURRENT_BINARY_DIR}"
    )
    set_tests_properties(empty_collection_runtime_smoke
        PROPERTIES
            TIMEOUT 300
            PASS_REGULAR_EXPRESSION "TEST: Empty collection edge cases"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    # Runtime guards across the tensor/complex/AD surface must raise catchably
    # rather than being optimized away. Two of these cases were hard SIGSEGVs and
    # one returned a matrix fabricated from out-of-bounds reads, so the
    # `fatal signal` clause in FAIL_REGULAR_EXPRESSION is load-bearing here.
    add_test(
        NAME codegen_guard_raise_smoke
        COMMAND $<TARGET_FILE:eshkol-run>
                -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/features/codegen_guard_raise_test.esk"
                -L"${CMAKE_CURRENT_BINARY_DIR}"
    )
    set_tests_properties(codegen_guard_raise_smoke
        PROPERTIES
            TIMEOUT 300
            PASS_REGULAR_EXPRESSION "RESULT: PASS"
            FAIL_REGULAR_EXPRESSION "error:|LLVM module verification failed|fatal signal")
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/v1_3_edge_cases/v1_3_smoke_features_test.esk")
        add_test(
            NAME v1_3_smoke_features_runtime_smoke
            COMMAND $<TARGET_FILE:eshkol-run>
                    -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/v1_3_edge_cases/v1_3_smoke_features_test.esk"
                    -L"${CMAKE_CURRENT_BINARY_DIR}"
        )
        set_tests_properties(v1_3_smoke_features_runtime_smoke
            PROPERTIES
                TIMEOUT 300
                PASS_REGULAR_EXPRESSION "PASS: v1_3_smoke_features_test"
                FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    endif()
    # ESH-0003: the char-ci=? family and exact-integer-sqrt. The file was in
    # the tree without a CTest entry, and one of its checks asserted the
    # opposite of R7RS 6.6, so it could not have passed had it been run.
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/v1_3_edge_cases/r7rs_final_mile_test.esk")
        add_test(
            NAME r7rs_final_mile_jit
            COMMAND $<TARGET_FILE:eshkol-run>
                    -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/v1_3_edge_cases/r7rs_final_mile_test.esk"
                    -L"${CMAKE_CURRENT_BINARY_DIR}"
        )
        add_test(
            NAME r7rs_final_mile_aot
            COMMAND sh -c
                "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/r7rs_final_mile_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/v1_3_edge_cases/r7rs_final_mile_test.esk' -L'${CMAKE_CURRENT_BINARY_DIR}' && '${CMAKE_CURRENT_BINARY_DIR}/r7rs_final_mile_aot'"
        )
        set_tests_properties(r7rs_final_mile_jit r7rs_final_mile_aot
            PROPERTIES
                TIMEOUT 300
                PASS_REGULAR_EXPRESSION "PASS: r7rs_final_mile_test"
                FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/v1_3_edge_cases/ad_input2_test.esk")
        add_test(
            NAME v1_3_ad_input2_runtime_smoke
            COMMAND $<TARGET_FILE:eshkol-run>
                    -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/v1_3_edge_cases/ad_input2_test.esk"
                    -L"${CMAKE_CURRENT_BINARY_DIR}"
        )
        set_tests_properties(v1_3_ad_input2_runtime_smoke
            PROPERTIES
                TIMEOUT 300
                PASS_REGULAR_EXPRESSION "PASS: ad_input2_test"
                FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    endif()
    # SW-54/55/56: a quoted datum must keep its KIND. Guards the #229 residue
    # ((or x '#()) answering () for every input), quoted vectors on both
    # engines, and quoted char/inexact literals on the VM.
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/v1_3_edge_cases/quoted_datum_kinds_test.esk")
        add_test(
            NAME v1_3_quoted_datum_kinds_runtime_smoke
            COMMAND $<TARGET_FILE:eshkol-run>
                    -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/v1_3_edge_cases/quoted_datum_kinds_test.esk"
                    -L"${CMAKE_CURRENT_BINARY_DIR}"
        )
        set_tests_properties(v1_3_quoted_datum_kinds_runtime_smoke
            PROPERTIES
                TIMEOUT 300
                PASS_REGULAR_EXPRESSION "PASS: quoted_datum_kinds_test"
                FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    endif()
    # #244 fence: a no-return form terminates its basic block, so no caller may
    # keep emitting into it. Driven through every argument/operand position a
    # naive caller can create; a regression shows up as a verifier failure,
    # which the FAIL_REGULAR_EXPRESSION below catches directly.
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/v1_3_edge_cases/noreturn_terminator_test.esk")
        add_test(
            NAME v1_3_noreturn_terminator_runtime_smoke
            COMMAND $<TARGET_FILE:eshkol-run>
                    -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/v1_3_edge_cases/noreturn_terminator_test.esk"
                    -L"${CMAKE_CURRENT_BINARY_DIR}"
        )
        set_tests_properties(v1_3_noreturn_terminator_runtime_smoke
            PROPERTIES
                TIMEOUT 300
                PASS_REGULAR_EXPRESSION "PASS: noreturn_terminator_test"
                FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|Terminator found|fatal signal")
    endif()
    # `and` / `or` answer the same value for every operand kind (empty list,
    # empty vector, #f, calls, zero operands) and every position in a body, on
    # the native JIT, the native AOT build and the bytecode VM. The program
    # states each expected value, so the three engines are held to one answer.
    set(ESHKOL_AND_OR_OPERAND_KINDS
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/vm_parity/corpus/103_and_or_operand_kinds.esk")
    if(EXISTS "${ESHKOL_AND_OR_OPERAND_KINDS}")
        add_test(
            NAME and_or_operand_kinds_jit
            COMMAND $<TARGET_FILE:eshkol-run> -r "${ESHKOL_AND_OR_OPERAND_KINDS}"
                    -L"${CMAKE_CURRENT_BINARY_DIR}"
        )
        set(_and_or_tests and_or_operand_kinds_jit)
        if(NOT WIN32)
            add_test(
                NAME and_or_operand_kinds_aot
                COMMAND sh -c
                    "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/and_or_operand_kinds_aot' '${ESHKOL_AND_OR_OPERAND_KINDS}' -L'${CMAKE_CURRENT_BINARY_DIR}' && '${CMAKE_CURRENT_BINARY_DIR}/and_or_operand_kinds_aot'"
            )
            list(APPEND _and_or_tests and_or_operand_kinds_aot)
            # The standalone VM binary is defined further down, under the
            # same NOT WIN32 condition; the generator expression resolves it.
            add_test(
                NAME and_or_operand_kinds_vm
                COMMAND sh -c
                    "'$<TARGET_FILE:eshkol-run>' --profile hosted-vm --emit-eskb '${CMAKE_CURRENT_BINARY_DIR}/and_or_operand_kinds.eskb' '${ESHKOL_AND_OR_OPERAND_KINDS}' -L'${CMAKE_CURRENT_BINARY_DIR}' && '$<TARGET_FILE:eshkol-vm-standalone-test>' '${CMAKE_CURRENT_BINARY_DIR}/and_or_operand_kinds.eskb'"
            )
            list(APPEND _and_or_tests and_or_operand_kinds_vm)
        endif()
        set_tests_properties(${_and_or_tests}
            PROPERTIES
                TIMEOUT 300
                PASS_REGULAR_EXPRESSION "PASS: and_or_operand_kinds"
                FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal|ERROR:")
    endif()
    # A form that never returns (raise, error, exit, an operand whose static
    # type can never satisfy its operation) builds and behaves the same in
    # every position: each row of cases.tsv is run on the JIT, the AOT build,
    # the bytecode VM and the REPL against one expected transcript and status.
    if(NOT WIN32 AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/codegen/noreturn_position/noreturn_position_engine_test.sh")
        set(_noreturn_vm "$<TARGET_FILE:eshkol-vm-standalone-test>")
        set(_noreturn_repl "")
        if(TARGET eshkol-repl)
            set(_noreturn_repl "$<TARGET_FILE:eshkol-repl>")
        endif()
        add_test(
            NAME noreturn_position_engine_test
            COMMAND bash
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/codegen/noreturn_position/noreturn_position_engine_test.sh"
                    $<TARGET_FILE:eshkol-run>
                    "${_noreturn_vm}"
                    "${_noreturn_repl}"
                    "${CMAKE_CURRENT_BINARY_DIR}/noreturn_position_engine_test"
        )
        set_tests_properties(noreturn_position_engine_test
            PROPERTIES
                TIMEOUT 1800
                PASS_REGULAR_EXPRESSION "PASS: noreturn_position_engine_test"
                FAIL_REGULAR_EXPRESSION "FAIL:")
    endif()
    # SW-80: the RUNTIME reader (lib/core/runtime_reader_hosted.cpp,
    # `eshkol_read_sexpr` — backs `(read)` for native JIT, AOT, and the REPL)
    # had no dispatch case for `` ` ``, `,`, or `,@`. They fell through to the
    # symbol reader, so `(read (open-input-string "`(a ,b)"))` returned the
    # one-character symbol `` ` `` and left "(a ,b)" sitting unconsumed in the
    # stream — a silent wrong datum with no diagnostic that also corrupted the
    # next `(read)` on the same port. This is the runtime-`read` half of the
    # SW-54/55/56 family (#466), which fixed only the two COMPILE-TIME readers
    # (lib/frontend/parser.cpp, lib/backend/vm_parser.c). Registered on both
    # engines that actually share this code path (JIT and AOT both call the
    # same `eshkol_read_sexpr`); the standalone VM's own `(read)` builtin does
    # not implement R7RS `read` at all (it ignores its port argument and
    # returns one raw character) and is a separate, pre-existing gap outside
    # this fix.
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/v1_3_edge_cases/runtime_reader_quasiquote_test.esk")
        add_test(
            NAME v1_3_runtime_reader_quasiquote_runtime_smoke
            COMMAND $<TARGET_FILE:eshkol-run>
                    -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/v1_3_edge_cases/runtime_reader_quasiquote_test.esk"
                    -L"${CMAKE_CURRENT_BINARY_DIR}"
        )
        set_tests_properties(v1_3_runtime_reader_quasiquote_runtime_smoke
            PROPERTIES
                TIMEOUT 300
                PASS_REGULAR_EXPRESSION "PASS: runtime_reader_quasiquote_test"
                FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
        add_test(
            NAME v1_3_runtime_reader_quasiquote_aot_smoke
            COMMAND sh -c
                "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/runtime_reader_quasiquote_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/v1_3_edge_cases/runtime_reader_quasiquote_test.esk' -L'${CMAKE_CURRENT_BINARY_DIR}' && '${CMAKE_CURRENT_BINARY_DIR}/runtime_reader_quasiquote_aot'"
        )
        set_tests_properties(v1_3_runtime_reader_quasiquote_aot_smoke
            PROPERTIES
                TIMEOUT 300
                PASS_REGULAR_EXPRESSION "PASS: runtime_reader_quasiquote_test"
                FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    endif()
    # R7RS 6.2.6 integer-division SIGN pinning (PR #197's latent srem-vs-modulo
    # concern). The negative-DIVISOR rows are the load-bearing ones: a bare
    # `srem` passes every positive-divisor case.
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/numeric/integer_division_sign_test.esk")
        add_test(
            NAME numeric_integer_division_sign_smoke
            COMMAND $<TARGET_FILE:eshkol-run>
                    -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/numeric/integer_division_sign_test.esk"
                    -L"${CMAKE_CURRENT_BINARY_DIR}"
        )
        set_tests_properties(numeric_integer_division_sign_smoke
            PROPERTIES
                TIMEOUT 300
                PASS_REGULAR_EXPRESSION "PASS: integer_division_sign_test"
                FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    endif()
    # ESH-0011 portable event loop. Registered on EVERY platform, Windows
    # included: the IOCP backend must be exercised, not merely compiled, and
    # `make-pipe` now works there so the pipe round-trip is genuinely runnable.
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/v1_3_edge_cases/event_loop_test.esk")
        add_test(
            NAME v1_3_event_loop_runtime_smoke
            COMMAND $<TARGET_FILE:eshkol-run>
                    -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/v1_3_edge_cases/event_loop_test.esk"
                    -L"${CMAKE_CURRENT_BINARY_DIR}"
        )
        set_tests_properties(v1_3_event_loop_runtime_smoke
            PROPERTIES
                TIMEOUT 300
                PASS_REGULAR_EXPRESSION "PASS: event_loop_test"
                FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    endif()
    # Stackful coroutines and core.fibers: JIT and O1 AOT behaviour, the
    # 10,000-fiber stress program and the flat-memory comparison, all in one
    # gate (scripts/run_fibers_gate.py). Registered wherever coroutines run;
    # the browser build has none.
    if(NOT EMSCRIPTEN AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_fibers_gate.py")
        add_test(
            NAME v14_fibers_gate
            COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_fibers_gate.py"
                    --runner $<TARGET_FILE:eshkol-run>
        )
        set_tests_properties(v14_fibers_gate
            PROPERTIES
                TIMEOUT 900
                PASS_REGULAR_EXPRESSION "PASS: fibers gate"
                FAIL_REGULAR_EXPRESSION "FAIL:|fatal signal")
    endif()
    if(NOT WIN32 AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/v1_3_edge_cases/jit_cache_test.sh")
        add_test(
            NAME v1_3_jit_cache_runtime_smoke
            COMMAND bash
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/v1_3_edge_cases/jit_cache_test.sh"
                    $<TARGET_FILE:eshkol-run>
        )
        set_tests_properties(v1_3_jit_cache_runtime_smoke
            PROPERTIES
                TIMEOUT 120
                PASS_REGULAR_EXPRESSION "PASS: jit_cache_test"
                FAIL_REGULAR_EXPRESSION "FAIL:")
    endif()
    if(NOT WIN32 AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/codegen/run_cache_key_framing_test.sh")
        add_test(
            NAME run_cache_key_framing
            COMMAND bash
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/codegen/run_cache_key_framing_test.sh"
                    $<TARGET_FILE:eshkol-run>
        )
        set_tests_properties(run_cache_key_framing
            PROPERTIES
                TIMEOUT 900
                PASS_REGULAR_EXPRESSION "PASS: run_cache_key_framing_test"
                FAIL_REGULAR_EXPRESSION "FAIL:")
    endif()
    if(UNIX AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/aot_owned_temp_cleanup_test.sh")
        add_test(
            NAME aot_owned_temp_cleanup
            COMMAND bash
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/aot_owned_temp_cleanup_test.sh"
                    $<TARGET_FILE:eshkol-run>
                    "${STDLIB_OUTPUT}"
        )
        set_tests_properties(aot_owned_temp_cleanup PROPERTIES TIMEOUT 300)
    endif()
    if(UNIX AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/build_fingerprint_source_root_test.sh")
        add_test(
            NAME build_fingerprint_source_root_test
            COMMAND bash
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/build_fingerprint_source_root_test.sh"
        )
        set_tests_properties(build_fingerprint_source_root_test PROPERTIES
            TIMEOUT 30
            PASS_REGULAR_EXPRESSION "PASS: build fingerprint uses CMAKE_HOME_DIRECTORY"
            FAIL_REGULAR_EXPRESSION "FAIL:")
    endif()
    if(NOT WIN32 AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/transitive_ffi_link_test.sh")
        # Generated-program native-dependency discovery must walk the SAME
        # transitive source closure as compilation (load/import/require, at any
        # depth), and a link failure under -r must be fatal (never a fallback
        # that exits zero). See exe/eshkol-run.cpp transitiveClosureRequiresAgentFfi
        # and tryRunFromPersistentJitCache.
        add_test(
            NAME transitive_ffi_link_test
            COMMAND bash
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/transitive_ffi_link_test.sh"
                    $<TARGET_FILE:eshkol-run>
        )
        set_tests_properties(transitive_ffi_link_test
            PROPERTIES
                TIMEOUT 180
                PASS_REGULAR_EXPRESSION "PASS: transitive_ffi_link_test"
                FAIL_REGULAR_EXPRESSION "FAIL:")
    endif()
    if(NOT WIN32 AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/no_stdlib_aot_driver_test.sh")
        # A no-stdlib artifact still links libeshkol-runtime, whose C++ objects
        # require the configured host C++ driver and its runtime closure. This
        # reduced downstream counterexample once ran under JIT but failed at
        # the direct AOT link on Linux/AArch64. The negative control below
        # proves the driver-selection path is live rather than merely checking
        # that one ambient linker happens to work.
        add_test(
            NAME no_stdlib_aot_driver_test
            COMMAND bash
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/no_stdlib_aot_driver_test.sh"
                    $<TARGET_FILE:eshkol-run>
        )
        set_tests_properties(no_stdlib_aot_driver_test
            PROPERTIES
                TIMEOUT 180
                PASS_REGULAR_EXPRESSION "PASS: no_stdlib_aot_driver_test"
                FAIL_REGULAR_EXPRESSION "FAIL:")
    endif()
    if(NOT WIN32 AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/load_path_engine_parity_test.sh")
        # One command, one answer: the persistent JIT run cache, the in-process
        # JIT (every bypass switch), and the AOT lane must resolve a relative
        # (load …) identically — the requiring FILE's directory first, then the
        # working directory, per docs/reference/language/modules.md. The lanes
        # once carried separate copies of that order and disagreed, so the same
        # file printed different results depending only on whether the cache was
        # in play. See platform::resolve_module_source_path().
        add_test(
            NAME load_path_engine_parity_test
            COMMAND bash
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/load_path_engine_parity_test.sh"
                    $<TARGET_FILE:eshkol-run>
        )
        set_tests_properties(load_path_engine_parity_test
            PROPERTIES
                TIMEOUT 300
                PASS_REGULAR_EXPRESSION "PASS: load_path_engine_parity_test"
                FAIL_REGULAR_EXPRESSION "FAIL:")
    endif()
    if(NOT WIN32 AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/driver_fault_exit_code_test.sh")
        # ESH-0361 (found by the P8 escape-closure fault-injection matrix): the
        # driver must never MASK a fault with a zero exit. A missing/unreadable
        # entry file, a syntax error under -r, and an unresolved (require …) each
        # exit nonzero; the AOT forms write no binary. See exe/eshkol-run.cpp
        # (source-existence gate, -r parse-error gate, g_module_load_failed gate).
        add_test(
            NAME driver_fault_exit_code_test
            COMMAND bash
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/driver_fault_exit_code_test.sh"
                    $<TARGET_FILE:eshkol-run>
        )
        set_tests_properties(driver_fault_exit_code_test
            PROPERTIES
                TIMEOUT 180
                PASS_REGULAR_EXPRESSION "PASS: driver_fault_exit_code_test"
                FAIL_REGULAR_EXPRESSION "FAIL:")
    endif()
    if(NOT WIN32 AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/exit_status_regression_test.sh")
        # LE-21: `(exit <computed integer>)` failed LLVM module verification on
        # both the native JIT and AOT ("Call parameter type does not match
        # function signature! ... call void @exit(%eshkol_tagged_value %27)"),
        # while a literal `(exit 3)` worked — the typed-AST fast path only
        # produces a raw unboxed value for a compile-time-constant operand.
        # Asserts the exact process exit status, on the native JIT, native AOT,
        # and the standalone VM, for a literal integer, a computed integer, a
        # computed flonum, #t/#f (R7RS 6.11), and a non-numeric argument (must
        # raise, not silently pick a status). See
        # lib/backend/system_codegen.cpp (SystemCodegen::unpackExitCode) and
        # lib/backend/vm_native.c case 2097.
        add_test(
            NAME exit_status_regression_test
            COMMAND bash
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/exit_status_regression_test.sh"
                    $<TARGET_FILE:eshkol-run>
                    $<TARGET_FILE:eshkol-vm-standalone-test>
        )
        set_tests_properties(exit_status_regression_test
            PROPERTIES
                TIMEOUT 180
                PASS_REGULAR_EXPRESSION "PASS: exit_status_regression_test"
                FAIL_REGULAR_EXPRESSION "FAIL:")
    endif()
    if(NOT WIN32 AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/ffi_boundary_fail_open_test.sh")
        # ESH-0362 / ESH-0363 (found during FFI-boundary hardening): the two
        # fail-open cells at the interpreter and the FFI boundary must stay
        # closed on BOTH paths. An arity error is fatal under -r AND AOT (no
        # null binding, no binary written); a wrong-typed pointer argument
        # raises a catchable type error instead of being dereferenced; and the
        # correctly-called spawn family still runs a real child end to end.
        # See lib/backend/llvm_codegen.cpp (arity sites + emitFfiPointerArgGuard
        # + replSlotArityMismatch) and lib/agent/subprocess.esk.
        add_test(
            NAME ffi_boundary_fail_open_test
            COMMAND bash
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/ffi_boundary_fail_open_test.sh"
                    $<TARGET_FILE:eshkol-run>
        )
        set_tests_properties(ffi_boundary_fail_open_test
            PROPERTIES
                TIMEOUT 300
                PASS_REGULAR_EXPRESSION "PASS: ffi_boundary_fail_open_test"
                FAIL_REGULAR_EXPRESSION "FAIL:")
    endif()
    if(NOT WIN32 AND
       EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/debug_info_emission_test.sh")
        # `-g` builds must actually build. Every top-level define used to be
        # handed a definition DISubprogram at declaration time, so the bodyless
        # `:external` stdlib defines (@caadr, @cadar, @caddr, @cddr, ...) failed
        # LLVM's "function declaration may only have a unique !dbg attachment"
        # check and no output was ever produced. Asserts on artifacts and
        # behaviour -- compiles, links, runs correctly at every -O level, and the
        # emitted DWARF names user functions and carries source line rows -- so a
        # compiler that stops producing output cannot pass.
        add_test(
            NAME debug_info_emission_test
            COMMAND bash
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/debug_info_emission_test.sh"
                    $<TARGET_FILE:eshkol-run>
                    "${CMAKE_CURRENT_BINARY_DIR}"
        )
        set_tests_properties(debug_info_emission_test
            PROPERTIES
                TIMEOUT 900
                PASS_REGULAR_EXPRESSION "PASS: debug_info_emission_test"
                FAIL_REGULAR_EXPRESSION "FAIL:")
    endif()
    if(NOT WIN32 AND TARGET eshkol-run AND
       EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/dd10_surface_test.sh")
        add_test(
            NAME dd10_surface_test
            COMMAND bash
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/dd10_surface_test.sh"
                    $<TARGET_FILE:eshkol-run>
                    "${CMAKE_CURRENT_BINARY_DIR}"
        )
        set_tests_properties(dd10_surface_test
            PROPERTIES
                TIMEOUT 300
                WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
                PASS_REGULAR_EXPRESSION "PASS: dd10_surface_test"
                FAIL_REGULAR_EXPRESSION "FAIL:")
    endif()
    if(NOT WIN32 AND
       EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/shared_lib_abi_test.sh")
        # `--shared-lib` promises a library a C host can dlopen and call. Eshkol's
        # internal calling convention returns eshkol_tagged_value_t as an LLVM
        # first-class struct of five fields, which the backend flattens into one
        # register per field -- NOT the platform C ABI for the same 16-byte
        # struct. Every exported return value and every tagged argument was
        # therefore corrupted (a function returning 42 handed the caller the
        # flags byte, 16). Asserts the boundary through two independent
        # consumers -- a clang harness using the real public struct and python
        # ctypes -- at -O0 and -O2, in both the return and argument directions,
        # with a negative control that must observe the corruption on the
        # unwrapped internal-convention symbol.
        add_test(
            NAME shared_lib_abi_test
            COMMAND bash
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/shared_lib_abi_test.sh"
                    $<TARGET_FILE:eshkol-run>
                    "${CMAKE_CURRENT_BINARY_DIR}"
                    "${CMAKE_CURRENT_SOURCE_DIR}"
        )
        set_tests_properties(shared_lib_abi_test
            PROPERTIES
                TIMEOUT 600
                PASS_REGULAR_EXPRESSION "PASS: shared_lib_abi_test"
                FAIL_REGULAR_EXPRESSION "FAIL:")
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/test_python_cabi_bridge.py")
            add_test(
                NAME python_cabi_bridge_test
                COMMAND ${CMAKE_COMMAND} -E env "ESHKOL_RUN=$<TARGET_FILE:eshkol-run>"
                        python3 "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/test_python_cabi_bridge.py"
            )
            set_tests_properties(python_cabi_bridge_test
                PROPERTIES
                    TIMEOUT 300)
        endif()
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/test_precompile_core_cache.py")
            add_test(
                NAME precompile_core_cache_test
                COMMAND ${CMAKE_COMMAND} -E env "ESHKOL_RUN=$<TARGET_FILE:eshkol-run>"
                        python3 "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/test_precompile_core_cache.py"
            )
            set_tests_properties(precompile_core_cache_test
                PROPERTIES
                    TIMEOUT 300)
        endif()
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/test_lean4_cert_exchange.py")
            add_test(
                NAME lean4_cert_exchange_test
                COMMAND python3 "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/test_lean4_cert_exchange.py"
            )
            set_tests_properties(lean4_cert_exchange_test
                PROPERTIES
                    TIMEOUT 300)
        endif()
    endif()
    if(NOT WIN32 AND
       EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/runtime_archive_resolution_test.sh")
        # RC B3: a compiler must link its OWN runtime. The archive co-located
        # with the running eshkol-run (resolved through its real path) beats one
        # in a system prefix, $ESHKOL_LIB_DIR beats everything, the system
        # fallback still works when nothing is co-located, and a system or
        # version-mismatched archive is reported on stderr instead of being
        # resolved silently. Hermetic: $ESHKOL_SYSTEM_PREFIXES points the
        # system tier at a directory the test owns.
        add_test(
            NAME runtime_archive_resolution_test
            COMMAND bash
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/runtime_archive_resolution_test.sh"
                    $<TARGET_FILE:eshkol-run>
                    "${CMAKE_CURRENT_BINARY_DIR}"
        )
        set_tests_properties(runtime_archive_resolution_test
            PROPERTIES
                TIMEOUT 600
                PASS_REGULAR_EXPRESSION "PASS: runtime_archive_resolution_test"
                FAIL_REGULAR_EXPRESSION "FAIL:")
    endif()
    if(NOT WIN32 AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/static_link_getenv_capability_test.sh")
        add_test(
            NAME static_link_getenv_capability_test
            COMMAND bash
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/static_link_getenv_capability_test.sh"
                    $<TARGET_FILE:eshkol-run>
                    "${CMAKE_CURRENT_SOURCE_DIR}"
                    "${CMAKE_CURRENT_BINARY_DIR}"
                    $<TARGET_FILE:cuda_runtime_link_args_test>
        )
        set_tests_properties(static_link_getenv_capability_test
            PROPERTIES
                TIMEOUT 300
                PASS_REGULAR_EXPRESSION "PASS: static_link_getenv_capability_test"
                FAIL_REGULAR_EXPRESSION "FAIL:")
    endif()
    if(NOT APPLE AND NOT WIN32 AND
       EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/aot_elf_rpath_config_test.sh")
        add_test(
            NAME aot_elf_rpath_config_test
            COMMAND bash
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/aot_elf_rpath_config_test.sh"
                    "${CMAKE_CURRENT_BINARY_DIR}"
        )
        set_tests_properties(aot_elf_rpath_config_test
            PROPERTIES
                TIMEOUT 30
                PASS_REGULAR_EXPRESSION "PASS: aot_elf_rpath_config_test"
                FAIL_REGULAR_EXPRESSION "FAIL:")
    endif()
endif()

if(ESHKOL_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/runtime_shutdown_hooks_test.cpp")
    add_executable(runtime_shutdown_hooks_test tests/core/runtime_shutdown_hooks_test.cpp)
    target_compile_features(runtime_shutdown_hooks_test PRIVATE cxx_std_17)
    target_include_directories(runtime_shutdown_hooks_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    eshkol_target_llvm_includes(runtime_shutdown_hooks_test)
    if(LLVM_LIBRARY_DIRS)
        target_link_directories(runtime_shutdown_hooks_test PRIVATE ${LLVM_LIBRARY_DIRS})
    endif()
    target_link_libraries(runtime_shutdown_hooks_test PRIVATE eshkol-static ${ESHKOL_EXTRA_LINK_LIBS} ${LLVM_LIBS_LIST} ${LLVM_SYSTEM_LIBS_LIST})
    add_test(NAME runtime_shutdown_hooks_test COMMAND runtime_shutdown_hooks_test)
endif()

