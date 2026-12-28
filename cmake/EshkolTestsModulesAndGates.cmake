# R7RS-small 5.6.1: a `define-library` in the compilation unit being compiled
# defines a library the forms below it can import.  `define-library` used to
# discard its library name, so `import` had only the filesystem search left and
# reported a library written three lines above it as a missing module.  Gated
# on BOTH native lanes: the JIT resolves imports in ReplJITContext::execute()
# and the AOT lane in process_requires(), two separate call sites that have to
# agree.  The VM lane is gated next to the standalone VM target above.
if(ESHKOL_BUILD_TESTS AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/modules/r7rs_define_library_same_unit_test.esk")
    add_test(
        NAME define_library_same_unit_runtime_smoke
        COMMAND sh -c
            "cd '${CMAKE_CURRENT_SOURCE_DIR}' && '$<TARGET_FILE:eshkol-run>' -r tests/modules/r7rs_define_library_same_unit_test.esk -L'${CMAKE_CURRENT_BINARY_DIR}'"
    )
    set_tests_properties(define_library_same_unit_runtime_smoke
        PROPERTIES
            TIMEOUT 300
            PASS_REGULAR_EXPRESSION "PASS: r7rs define-library same-unit import"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    add_test(
        NAME define_library_same_unit_aot_smoke
        COMMAND sh -c
            "cd '${CMAKE_CURRENT_SOURCE_DIR}' && '$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/define_library_same_unit_aot' tests/modules/r7rs_define_library_same_unit_test.esk -L'${CMAKE_CURRENT_BINARY_DIR}' && '${CMAKE_CURRENT_BINARY_DIR}/define_library_same_unit_aot'"
    )
    set_tests_properties(define_library_same_unit_aot_smoke
        PROPERTIES
            TIMEOUT 600
            PASS_REGULAR_EXPRESSION "PASS: r7rs define-library same-unit import"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
endif()

if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/nested_carrier_orderings_test.esk")
    add_test(
        NAME nested_carrier_orderings_runtime_smoke
        COMMAND sh -c
            "cd '${CMAKE_CURRENT_SOURCE_DIR}' && '$<TARGET_FILE:eshkol-run>' -r tests/ad/nested_carrier_orderings_test.esk -L'${CMAKE_CURRENT_BINARY_DIR}'"
    )
    set_tests_properties(nested_carrier_orderings_runtime_smoke PROPERTIES
        TIMEOUT 600
        PASS_REGULAR_EXPRESSION "PASS: nested carrier orderings 6/6"
        FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    add_test(
        NAME nested_carrier_orderings_aot_smoke
        COMMAND sh -c
            "cd '${CMAKE_CURRENT_SOURCE_DIR}' && '$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/nested_carrier_orderings_aot' tests/ad/nested_carrier_orderings_test.esk -L'${CMAKE_CURRENT_BINARY_DIR}' && '${CMAKE_CURRENT_BINARY_DIR}/nested_carrier_orderings_aot'"
    )
    set_tests_properties(nested_carrier_orderings_aot_smoke PROPERTIES
        TIMEOUT 600
        PASS_REGULAR_EXPRESSION "PASS: nested carrier orderings 6/6"
        FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
endif()

if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/ad_epoch_projection_test.esk")
    add_test(
        NAME ad_epoch_projection_runtime_smoke
        COMMAND sh -c
            "cd '${CMAKE_CURRENT_SOURCE_DIR}' && '$<TARGET_FILE:eshkol-run>' -r tests/ad/ad_epoch_projection_test.esk -L'${CMAKE_CURRENT_BINARY_DIR}'"
    )
    set_tests_properties(ad_epoch_projection_runtime_smoke PROPERTIES
        TIMEOUT 600
        PASS_REGULAR_EXPRESSION "PASS: AD epoch projection 6/6"
        FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    add_test(
        NAME ad_epoch_projection_aot_smoke
        COMMAND sh -c
            "cd '${CMAKE_CURRENT_SOURCE_DIR}' && '$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/ad_epoch_projection_aot' tests/ad/ad_epoch_projection_test.esk -L'${CMAKE_CURRENT_BINARY_DIR}' && '${CMAKE_CURRENT_BINARY_DIR}/ad_epoch_projection_aot'"
    )
    set_tests_properties(ad_epoch_projection_aot_smoke PROPERTIES
        TIMEOUT 600
        PASS_REGULAR_EXPRESSION "PASS: AD epoch projection 6/6"
        FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
endif()

if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/exact_remaining_compositions_test.esk")
    add_test(
        NAME exact_remaining_compositions_runtime_smoke
        COMMAND sh -c
            "cd '${CMAKE_CURRENT_SOURCE_DIR}' && '$<TARGET_FILE:eshkol-run>' -r tests/ad/exact_remaining_compositions_test.esk -L'${CMAKE_CURRENT_BINARY_DIR}'"
    )
    set_tests_properties(exact_remaining_compositions_runtime_smoke PROPERTIES
        TIMEOUT 600
        PASS_REGULAR_EXPRESSION "PASS: exact remaining compositions 5/5"
        FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    add_test(
        NAME exact_remaining_compositions_aot_smoke
        COMMAND sh -c
            "cd '${CMAKE_CURRENT_SOURCE_DIR}' && '$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/exact_remaining_compositions_aot' tests/ad/exact_remaining_compositions_test.esk -L'${CMAKE_CURRENT_BINARY_DIR}' && '${CMAKE_CURRENT_BINARY_DIR}/exact_remaining_compositions_aot'"
    )
    set_tests_properties(exact_remaining_compositions_aot_smoke PROPERTIES
        TIMEOUT 600
        PASS_REGULAR_EXPRESSION "PASS: exact remaining compositions 5/5"
        FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
endif()

if(ESHKOL_BUILD_TESTS AND TARGET eshkol-vm-standalone-test AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/modules/vm_internal_module_helper_test.esk")
    add_test(
        NAME vm_internal_module_helper_smoke
        COMMAND sh -c
            "cd '${CMAKE_CURRENT_SOURCE_DIR}' && '$<TARGET_FILE:eshkol-vm-standalone-test>' tests/modules/vm_internal_module_helper_test.esk"
    )
    set_tests_properties(vm_internal_module_helper_smoke PROPERTIES
        TIMEOUT 300
        ENVIRONMENT "ESHKOL_VM_NO_DISASM=1;ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib"
        PASS_REGULAR_EXPRESSION "PASS: VM module-internal helper resolution"
        FAIL_REGULAR_EXPRESSION "FAIL:|ERROR: VM terminated|fatal runtime error")
endif()

if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run AND TARGET eshkol-vm-standalone-test AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/exact_taylor_transcript_parity.sh")
    add_test(
        NAME exact_taylor_transcript_parity
        COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/exact_taylor_transcript_parity.sh"
                "$<TARGET_FILE:eshkol-run>"
                "$<TARGET_FILE:eshkol-vm-standalone-test>"
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/ad/exact_taylor_test.esk"
                "${CMAKE_CURRENT_BINARY_DIR}/exact_taylor_transcript_parity"
    )
    set_tests_properties(exact_taylor_transcript_parity PROPERTIES
        TIMEOUT 600
        PASS_REGULAR_EXPRESSION "PASS: exact Taylor native/VM transcripts byte-identical"
        FAIL_REGULAR_EXPRESSION "FAIL:|fatal signal")
endif()

# LE-01: builtins as FIRST-CLASS VALUES.  Gated on every native execution axis,
# because this defect presented DIFFERENTLY on each one: `(sort xs string<?)`
# was "Undefined variable: string<?" + exit 1 under the run cache, SIGSEGV
# (exit 139) with the cache off, and exit 125 on both AOT levels.  One axis
# going green proves nothing about the others, so all four are gated here and
# the same program is in the differential corpus (37_sort.esk) where the axes
# are compared against each other.
if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/first_class_builtins_test.esk")
    add_test(
        NAME first_class_builtins_runtime_smoke
        COMMAND sh -c
            "cd '${CMAKE_CURRENT_SOURCE_DIR}' && '$<TARGET_FILE:eshkol-run>' -r tests/integration/first_class_builtins_test.esk -L'${CMAKE_CURRENT_BINARY_DIR}'"
    )
    set_tests_properties(first_class_builtins_runtime_smoke
        PROPERTIES
            TIMEOUT 300
            PASS_REGULAR_EXPRESSION "PASS: first-class builtins — 0 failures"
            FAIL_REGULAR_EXPRESSION "FAIL:|Undefined variable|LLVM module verification failed|fatal signal")

    # Cache off: the axis that answered SIGSEGV rather than a diagnostic.
    add_test(
        NAME first_class_builtins_nocache_smoke
        COMMAND sh -c
            "cd '${CMAKE_CURRENT_SOURCE_DIR}' && '$<TARGET_FILE:eshkol-run>' -r tests/integration/first_class_builtins_test.esk -L'${CMAKE_CURRENT_BINARY_DIR}'"
    )
    set_tests_properties(first_class_builtins_nocache_smoke
        PROPERTIES
            TIMEOUT 300
            ENVIRONMENT "ESHKOL_JIT_CACHE=0"
            PASS_REGULAR_EXPRESSION "PASS: first-class builtins — 0 failures"
            FAIL_REGULAR_EXPRESSION "FAIL:|Undefined variable|LLVM module verification failed|fatal signal")

    add_test(
        NAME first_class_builtins_aot_o0_smoke
        COMMAND sh -c
            "cd '${CMAKE_CURRENT_SOURCE_DIR}' && '$<TARGET_FILE:eshkol-run>' -O0 -o '${CMAKE_CURRENT_BINARY_DIR}/first_class_builtins_aot_o0' tests/integration/first_class_builtins_test.esk -L'${CMAKE_CURRENT_BINARY_DIR}' && '${CMAKE_CURRENT_BINARY_DIR}/first_class_builtins_aot_o0'"
    )
    set_tests_properties(first_class_builtins_aot_o0_smoke
        PROPERTIES
            TIMEOUT 600
            PASS_REGULAR_EXPRESSION "PASS: first-class builtins — 0 failures"
            FAIL_REGULAR_EXPRESSION "FAIL:|Undefined variable|LLVM module verification failed|fatal signal")

    add_test(
        NAME first_class_builtins_aot_o2_smoke
        COMMAND sh -c
            "cd '${CMAKE_CURRENT_SOURCE_DIR}' && '$<TARGET_FILE:eshkol-run>' -O2 -o '${CMAKE_CURRENT_BINARY_DIR}/first_class_builtins_aot_o2' tests/integration/first_class_builtins_test.esk -L'${CMAKE_CURRENT_BINARY_DIR}' && '${CMAKE_CURRENT_BINARY_DIR}/first_class_builtins_aot_o2'"
    )
    set_tests_properties(first_class_builtins_aot_o2_smoke
        PROPERTIES
            TIMEOUT 600
            PASS_REGULAR_EXPRESSION "PASS: first-class builtins — 0 failures"
            FAIL_REGULAR_EXPRESSION "FAIL:|Undefined variable|LLVM module verification failed|fatal signal")

    # The refusal path itself.  A program the compiler has ALREADY diagnosed
    # must exit 1 with the diagnostic on every axis — the in-process JIT used
    # to destroy the rejected module's LLVMContext before the Module, so
    # `llvm::Module::~Module` called `removeModule` through freed memory and
    # the compiler crashed while correctly rejecting the program.  That is why
    # a plain "Undefined variable" read as exit 139 and looked like a
    # memory-safety defect.  The fixture is expected to FAIL to compile; the
    # assertion is that it fails with status 1 rather than a signal.
    add_test(
        NAME undefined_variable_refusal_is_clean_nocache
        COMMAND sh -c
            "cd '${CMAKE_CURRENT_SOURCE_DIR}' && '$<TARGET_FILE:eshkol-run>' -r tests/integration/undefined_variable_refusal_test.esk -L'${CMAKE_CURRENT_BINARY_DIR}' ; status=$? ; echo \"refusal-exit-status=$status\" ; test $status -eq 1"
    )
    set_tests_properties(undefined_variable_refusal_is_clean_nocache
        PROPERTIES
            TIMEOUT 300
            ENVIRONMENT "ESHKOL_JIT_CACHE=0"
            PASS_REGULAR_EXPRESSION "refusal-exit-status=1"
            FAIL_REGULAR_EXPRESSION "fatal signal|SIGSEGV")

    add_test(
        NAME undefined_variable_refusal_is_clean_cached
        COMMAND sh -c
            "cd '${CMAKE_CURRENT_SOURCE_DIR}' && '$<TARGET_FILE:eshkol-run>' -r tests/integration/undefined_variable_refusal_test.esk -L'${CMAKE_CURRENT_BINARY_DIR}' ; status=$? ; echo \"refusal-exit-status=$status\" ; test $status -eq 1"
    )
    set_tests_properties(undefined_variable_refusal_is_clean_cached
        PROPERTIES
            TIMEOUT 300
            PASS_REGULAR_EXPRESSION "refusal-exit-status=1"
            FAIL_REGULAR_EXPRESSION "fatal signal|SIGSEGV")

    # LE-16: the MECHANICAL AUDIT over the whole builtin surface manifest.
    # tests/core/builtins_first_class_test_NN.esk are generated by
    # scripts/gen_builtins_first_class_test.py from
    # tests/coverage/language_surface.json +
    # tests/coverage/builtins_first_class_known_args.json; each chunk asserts
    # every non-special-form, non-gap builtin materializes as a value and
    # survives let / a user HOF / map / apply, plus (for every name this
    # audit could verify a real call for) that the value-position call
    # computes the same answer as call position. Split into several files
    # rather than one because a single module wrapping more than ~200
    # distinct builtins hits an unrelated, pre-existing extern-declaration
    # collision in the codegen (see the generator's module docstring) —
    # gated on JIT and both AOT levels for the same reason first_class_
    # builtins_*_smoke above is: LE-01 found this defect class fails
    # differently per axis.
    file(GLOB _le16_builtins_first_class_chunks
         "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/builtins_first_class_test_*.esk")
    list(SORT _le16_builtins_first_class_chunks)
    foreach(_le16_chunk ${_le16_builtins_first_class_chunks})
        get_filename_component(_le16_chunk_name "${_le16_chunk}" NAME_WE)
        add_test(
            NAME ${_le16_chunk_name}_runtime_smoke
            COMMAND sh -c
                "cd '${CMAKE_CURRENT_SOURCE_DIR}' && '$<TARGET_FILE:eshkol-run>' -r '${_le16_chunk}' -L'${CMAKE_CURRENT_BINARY_DIR}'"
        )
        set_tests_properties(${_le16_chunk_name}_runtime_smoke
            PROPERTIES
                TIMEOUT 300
                PASS_REGULAR_EXPRESSION "PASS: builtins first-class -- 0 failures|PASS: builtins first-class -- accounting consistent"
                FAIL_REGULAR_EXPRESSION "^FAIL |Undefined variable|LLVM module verification failed|fatal signal")

        add_test(
            NAME ${_le16_chunk_name}_aot_o0_smoke
            COMMAND sh -c
                "cd '${CMAKE_CURRENT_SOURCE_DIR}' && '$<TARGET_FILE:eshkol-run>' -O0 -o '${CMAKE_CURRENT_BINARY_DIR}/${_le16_chunk_name}_aot_o0' '${_le16_chunk}' -L'${CMAKE_CURRENT_BINARY_DIR}' && '${CMAKE_CURRENT_BINARY_DIR}/${_le16_chunk_name}_aot_o0'"
        )
        set_tests_properties(${_le16_chunk_name}_aot_o0_smoke
            PROPERTIES
                TIMEOUT 600
                PASS_REGULAR_EXPRESSION "PASS: builtins first-class -- 0 failures|PASS: builtins first-class -- accounting consistent"
                FAIL_REGULAR_EXPRESSION "^FAIL |Undefined variable|LLVM module verification failed|fatal signal|Undefined symbols")
    endforeach()

    # LE-16 negative control: special forms are not builtins, and referencing
    # one as a value must fail to COMPILE with a clean diagnostic (the same
    # shape as undefined_variable_refusal_test.esk above), never silently and
    # never as a crash.
    add_test(
        NAME special_form_value_refusal_is_clean_cached
        COMMAND sh -c
            "cd '${CMAKE_CURRENT_SOURCE_DIR}' && '$<TARGET_FILE:eshkol-run>' -r tests/core/special_form_value_refusal_test.esk -L'${CMAKE_CURRENT_BINARY_DIR}' ; status=$? ; echo \"refusal-exit-status=$status\" ; test $status -eq 1"
    )
    set_tests_properties(special_form_value_refusal_is_clean_cached
        PROPERTIES
            TIMEOUT 300
            PASS_REGULAR_EXPRESSION "refusal-exit-status=1"
            FAIL_REGULAR_EXPRESSION "fatal signal|SIGSEGV")

    add_test(
        NAME special_form_value_refusal_is_clean_nocache
        COMMAND sh -c
            "cd '${CMAKE_CURRENT_SOURCE_DIR}' && '$<TARGET_FILE:eshkol-run>' -r tests/core/special_form_value_refusal_test.esk -L'${CMAKE_CURRENT_BINARY_DIR}' ; status=$? ; echo \"refusal-exit-status=$status\" ; test $status -eq 1"
    )
    set_tests_properties(special_form_value_refusal_is_clean_nocache
        PROPERTIES
            TIMEOUT 300
            ENVIRONMENT "ESHKOL_JIT_CACHE=0"
            PASS_REGULAR_EXPRESSION "refusal-exit-status=1"
            FAIL_REGULAR_EXPRESSION "fatal signal|SIGSEGV")

    # SW-169: apply of a first-class BUILTIN operator (as opposed to a user
    # closure) is a separate value-position route from map/let/a user HOF and
    # had its own gap -- `(apply vector-copy (list v))` silently answered `()`.
    # Gated on JIT and AOT for the same reason the LE-16 chunks above are.
    add_test(
        NAME apply_first_class_builtin_runtime_smoke
        COMMAND sh -c
            "cd '${CMAKE_CURRENT_SOURCE_DIR}' && '$<TARGET_FILE:eshkol-run>' -r tests/core/apply_first_class_builtin_test.esk -L'${CMAKE_CURRENT_BINARY_DIR}'"
    )
    set_tests_properties(apply_first_class_builtin_runtime_smoke
        PROPERTIES
            TIMEOUT 300
            PASS_REGULAR_EXPRESSION "PASS: apply first-class builtins -- 0 failures"
            FAIL_REGULAR_EXPRESSION "^FAIL:|Undefined variable|LLVM module verification failed|fatal signal")

    add_test(
        NAME apply_first_class_builtin_aot_o0_smoke
        COMMAND sh -c
            "cd '${CMAKE_CURRENT_SOURCE_DIR}' && '$<TARGET_FILE:eshkol-run>' -O0 -o '${CMAKE_CURRENT_BINARY_DIR}/apply_first_class_builtin_aot_o0' tests/core/apply_first_class_builtin_test.esk -L'${CMAKE_CURRENT_BINARY_DIR}' && '${CMAKE_CURRENT_BINARY_DIR}/apply_first_class_builtin_aot_o0'"
    )
    set_tests_properties(apply_first_class_builtin_aot_o0_smoke
        PROPERTIES
            TIMEOUT 600
            PASS_REGULAR_EXPRESSION "PASS: apply first-class builtins -- 0 failures"
            FAIL_REGULAR_EXPRESSION "^FAIL:|Undefined variable|LLVM module verification failed|fatal signal")

    # SW-173: a VARIADIC builtin referenced as a first-class value must agree
    # with its call-position form AT THE CALLER'S ARITY. `(map list xs)` built
    # improper lists (a tagged integer 0 where nil belonged) and every other
    # variadic builtin was wrapped at a fixed arity, so `(map vector xs ys)`,
    # `(apply vector (list 1 2 3))` and `(define f string-append) (f "a" "b"
    # "c")` all silently dropped arguments. Gated on JIT and AOT because the
    # two routes are separate code (resolveLambdaFunction vs codegenVariable
    # + applyClosure), and on the VM because the VM's gap was the mirror
    # image: `list`/`vector` had no value binding at all.
    add_test(
        NAME variadic_builtins_first_class_runtime_smoke
        COMMAND sh -c
            "cd '${CMAKE_CURRENT_SOURCE_DIR}' && '$<TARGET_FILE:eshkol-run>' -r tests/core/variadic_builtins_first_class_test.esk -L'${CMAKE_CURRENT_BINARY_DIR}'"
    )
    set_tests_properties(variadic_builtins_first_class_runtime_smoke
        PROPERTIES
            TIMEOUT 300
            PASS_REGULAR_EXPRESSION "PASS: variadic first-class builtins -- 0 failures"
            FAIL_REGULAR_EXPRESSION "^FAIL:|Undefined variable|LLVM module verification failed|fatal signal"
            ENVIRONMENT "ESHKOL_JIT_CACHE=0;ESHKOL_JIT_CACHE_DIR=${CMAKE_CURRENT_BINARY_DIR}/variadic-builtins-jit-cache")

    add_test(
        NAME variadic_builtins_first_class_aot_o0_smoke
        COMMAND sh -c
            "cd '${CMAKE_CURRENT_SOURCE_DIR}' && '$<TARGET_FILE:eshkol-run>' -O0 -o '${CMAKE_CURRENT_BINARY_DIR}/variadic_builtins_first_class_aot_o0' tests/core/variadic_builtins_first_class_test.esk -L'${CMAKE_CURRENT_BINARY_DIR}' && '${CMAKE_CURRENT_BINARY_DIR}/variadic_builtins_first_class_aot_o0'"
    )
    set_tests_properties(variadic_builtins_first_class_aot_o0_smoke
        PROPERTIES
            TIMEOUT 600
            PASS_REGULAR_EXPRESSION "PASS: variadic first-class builtins -- 0 failures"
            FAIL_REGULAR_EXPRESSION "^FAIL:|Undefined variable|LLVM module verification failed|fatal signal")

    if(TARGET eshkol-vm-standalone-test)
        add_test(
            NAME variadic_builtins_first_class_vm_smoke
            COMMAND sh -c
                "cd '${CMAKE_CURRENT_SOURCE_DIR}' && ESHKOL_VM_NO_DISASM=1 '$<TARGET_FILE:eshkol-vm-standalone-test>' tests/core/variadic_builtins_first_class_test.esk"
        )
        set_tests_properties(variadic_builtins_first_class_vm_smoke
            PROPERTIES
                TIMEOUT 300
                PASS_REGULAR_EXPRESSION "PASS: variadic first-class builtins -- 0 failures"
                FAIL_REGULAR_EXPRESSION "^FAIL:|undefined variable|fatal runtime error")

        # Byte-identical native/VM output for the same calls
        # (tests/vm_parity/corpus/80_variadic_builtin_first_class.esk).
        add_test(
            NAME variadic_builtin_first_class_vm_parity
            COMMAND sh -c
                "cd '${CMAKE_CURRENT_SOURCE_DIR}' && '$<TARGET_FILE:eshkol-run>' -r tests/vm_parity/corpus/80_variadic_builtin_first_class.esk -L'${CMAKE_CURRENT_BINARY_DIR}' 2>/dev/null > '${CMAKE_CURRENT_BINARY_DIR}/vbfc_native.out' && ESHKOL_VM_NO_DISASM=1 '$<TARGET_FILE:eshkol-vm-standalone-test>' tests/vm_parity/corpus/80_variadic_builtin_first_class.esk 2>/dev/null | grep -v '^===' | grep -v '^$' > '${CMAKE_CURRENT_BINARY_DIR}/vbfc_vm.out' && diff '${CMAKE_CURRENT_BINARY_DIR}/vbfc_native.out' '${CMAKE_CURRENT_BINARY_DIR}/vbfc_vm.out' && echo 'PASS: native/VM byte-identical'"
        )
        set_tests_properties(variadic_builtin_first_class_vm_parity
            PROPERTIES
                TIMEOUT 300
                PASS_REGULAR_EXPRESSION "PASS: native/VM byte-identical"
                FAIL_REGULAR_EXPRESSION "^FAIL:|^<|^>"
                ENVIRONMENT "ESHKOL_JIT_CACHE=0;ESHKOL_JIT_CACHE_DIR=${CMAKE_CURRENT_BINARY_DIR}/variadic-builtins-jit-cache")

        if(TARGET eshkol-run AND
           EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/bindings/nested_shorthand_function_parity_test.sh")
            add_test(
                NAME nested_shorthand_function_vm_native_parity
                COMMAND bash
                        "${CMAKE_CURRENT_SOURCE_DIR}/tests/bindings/nested_shorthand_function_parity_test.sh"
                        "$<TARGET_FILE:eshkol-run>"
                        "$<TARGET_FILE:eshkol-vm-standalone-test>"
                        "${CMAKE_CURRENT_BINARY_DIR}"
            )
            set_tests_properties(nested_shorthand_function_vm_native_parity
                PROPERTIES
                    TIMEOUT 600
                    PASS_REGULAR_EXPRESSION "PASS: nested shorthand closures preserve native/VM parity and reject undefined set!"
                    FAIL_REGULAR_EXPRESSION "^FAIL:|ERROR:|fatal signal")
        endif()
    endif()

    # ── The capability policy at the non-file sinks ──────────────────────
    #
    # A program that installs no policy behaves exactly as it always has. Once
    # a policy is active, the shell, process-creation, socket and
    # shared-library sinks are refused unless the policy names the capability.
    # The matrix below runs each sink class with no policy, under a policy that
    # withholds the capability, and under one that grants it, on every engine
    # that carries the sink.
    if(NOT WIN32 AND TARGET eshkol-run AND TARGET eshkol-vm-standalone-test AND
       EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/capabilities/capability_sink_coverage_test.sh")
        add_test(
            NAME capability_sink_coverage_test
            COMMAND bash
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/capabilities/capability_sink_coverage_test.sh"
                    "$<TARGET_FILE:eshkol-run>"
                    "$<TARGET_FILE:eshkol-vm-standalone-test>"
                    "${CMAKE_CURRENT_BINARY_DIR}"
        )
        set_tests_properties(capability_sink_coverage_test
            PROPERTIES
                TIMEOUT 900
                PASS_REGULAR_EXPRESSION "PASS: capability_sink_coverage_test"
                FAIL_REGULAR_EXPRESSION "^FAIL:|fatal signal")
    endif()

    # (process-spawn-pty cmd) hands the program the pseudo-terminal master
    # descriptor along with the pid, on every engine, and repeated spawns stay
    # within the process's descriptor budget.
    if(NOT WIN32 AND TARGET eshkol-run AND TARGET eshkol-vm-standalone-test AND
       EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/capabilities/process_child_bookkeeping_test.sh")
        add_test(
            NAME process_child_bookkeeping_test
            COMMAND bash
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/capabilities/process_child_bookkeeping_test.sh"
                    "$<TARGET_FILE:eshkol-run>"
                    "$<TARGET_FILE:eshkol-vm-standalone-test>"
                    "${CMAKE_CURRENT_BINARY_DIR}"
        )
        set_tests_properties(process_child_bookkeeping_test
            PROPERTIES
                TIMEOUT 600
                PASS_REGULAR_EXPRESSION "PASS: process_child_bookkeeping_test"
                FAIL_REGULAR_EXPRESSION "^FAIL:|fatal signal")
    endif()

    # The ffi exemption belongs to Eshkol's own module tree and to nothing that
    # merely looks like it: a project's own library directory does not confer it.
    if(NOT WIN32 AND TARGET eshkol-run AND
       EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/capabilities/stdlib_exemption_test.sh")
        add_test(
            NAME stdlib_exemption_test
            COMMAND bash
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/capabilities/stdlib_exemption_test.sh"
                    "$<TARGET_FILE:eshkol-run>"
                    "${CMAKE_CURRENT_BINARY_DIR}"
        )
        set_tests_properties(stdlib_exemption_test
            PROPERTIES
                TIMEOUT 300
                PASS_REGULAR_EXPRESSION "PASS: stdlib_exemption_test"
                FAIL_REGULAR_EXPRESSION "^FAIL:|fatal signal")
    endif()

    # Every (extern ...) a module in the tree declares is exempt from the ffi
    # capability, so none of them may name a host sink symbol directly without
    # checking the capability for its class.
    if(ESHKOL_PYTHON3_EXECUTABLE AND
       EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/scripts/audit_stdlib_extern_sinks.py")
        add_test(
            NAME stdlib_extern_sink_audit
            COMMAND "${ESHKOL_PYTHON3_EXECUTABLE}"
                    "${CMAKE_CURRENT_SOURCE_DIR}/scripts/audit_stdlib_extern_sinks.py"
                    --check
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        )
        set_tests_properties(stdlib_extern_sink_audit
            PROPERTIES
                TIMEOUT 120
                PASS_REGULAR_EXPRESSION "PASS: every host sink a module names"
                FAIL_REGULAR_EXPRESSION "^FAIL:")
    endif()

    # With no policy in sight: a child started before the program ends keeps
    # running, and a child that ignores SIGTERM does not hold the program open.
    if(NOT WIN32 AND TARGET eshkol-run AND TARGET eshkol-vm-standalone-test AND
       EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/capabilities/process_exit_child_test.sh")
        add_test(
            NAME process_exit_child_test
            COMMAND bash
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/capabilities/process_exit_child_test.sh"
                    "$<TARGET_FILE:eshkol-run>"
                    "$<TARGET_FILE:eshkol-vm-standalone-test>"
                    "${CMAKE_CURRENT_BINARY_DIR}"
        )
        set_tests_properties(process_exit_child_test
            PROPERTIES
                TIMEOUT 600
                # It measures how long an exit takes, so it needs the machine to
                # itself: sharing one makes the measurement, not the behaviour,
                # decide the verdict.
                RUN_SERIAL TRUE
                PASS_REGULAR_EXPRESSION "PASS: process_exit_child_test"
                FAIL_REGULAR_EXPRESSION "^FAIL:|fatal signal")
    endif()

    # A child environment overlay belongs to the child: the child sees it and
    # the spawning program's own environment is unchanged. Registered on every
    # platform with a bash, because the Windows path builds an environment
    # block for CreateProcess while the POSIX path assigns inside the forked
    # child, and both must come out the same way.
    find_program(ESHKOL_BASH_EXECUTABLE NAMES bash)
    if(ESHKOL_BASH_EXECUTABLE AND TARGET eshkol-run AND
       EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/capabilities/process_child_env_test.sh")
        add_test(
            NAME process_child_env_test
            COMMAND "${ESHKOL_BASH_EXECUTABLE}"
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/capabilities/process_child_env_test.sh"
                    "$<TARGET_FILE:eshkol-run>"
                    "${CMAKE_CURRENT_BINARY_DIR}"
        )
        set_tests_properties(process_child_env_test
            PROPERTIES
                TIMEOUT 600
                PASS_REGULAR_EXPRESSION "PASS: process_child_env_test"
                FAIL_REGULAR_EXPRESSION "^FAIL:|fatal signal")
    endif()

    # make-string checks its length and fill and repeats a non-ASCII fill
    # whole, with the same catchable errors on every engine.
    add_test(
        NAME make_string_contract_runtime_smoke
        COMMAND sh -c
            "cd '${CMAKE_CURRENT_SOURCE_DIR}' && '$<TARGET_FILE:eshkol-run>' -r tests/core/make_string_contract_test.esk -L'${CMAKE_CURRENT_BINARY_DIR}'"
    )
    add_test(
        NAME make_string_contract_aot_o0_smoke
        COMMAND sh -c
            "cd '${CMAKE_CURRENT_SOURCE_DIR}' && '$<TARGET_FILE:eshkol-run>' -O0 -o '${CMAKE_CURRENT_BINARY_DIR}/make_string_contract_aot_o0' tests/core/make_string_contract_test.esk -L'${CMAKE_CURRENT_BINARY_DIR}' && '${CMAKE_CURRENT_BINARY_DIR}/make_string_contract_aot_o0'"
    )
    set_tests_properties(make_string_contract_runtime_smoke make_string_contract_aot_o0_smoke
        PROPERTIES
            TIMEOUT 600
            PASS_REGULAR_EXPRESSION "PASS: make-string contract -- 0 failures"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    if(TARGET eshkol-vm-standalone-test)
        add_test(
            NAME make_string_contract_vm_smoke
            COMMAND sh -c
                "cd '${CMAKE_CURRENT_SOURCE_DIR}' && ESHKOL_VM_NO_DISASM=1 '$<TARGET_FILE:eshkol-vm-standalone-test>' tests/core/make_string_contract_test.esk"
        )
        set_tests_properties(make_string_contract_vm_smoke
            PROPERTIES
                TIMEOUT 300
                PASS_REGULAR_EXPRESSION "PASS: make-string contract -- 0 failures"
                FAIL_REGULAR_EXPRESSION "FAIL:|undefined variable|fatal runtime error")
    endif()

    # SW-250: the standard ports are parameter objects on every engine;
    # parameterize rebinds them and port-less reads and writes follow.
    add_test(
        NAME standard_port_parameters_runtime_smoke
        COMMAND sh -c
            "cd '${CMAKE_CURRENT_SOURCE_DIR}' && '$<TARGET_FILE:eshkol-run>' -r tests/core/standard_port_parameters_test.esk -L'${CMAKE_CURRENT_BINARY_DIR}' </dev/null"
    )
    add_test(
        NAME standard_port_parameters_aot_o0_smoke
        COMMAND sh -c
            "cd '${CMAKE_CURRENT_SOURCE_DIR}' && '$<TARGET_FILE:eshkol-run>' -O0 -o '${CMAKE_CURRENT_BINARY_DIR}/standard_port_parameters_aot_o0' tests/core/standard_port_parameters_test.esk -L'${CMAKE_CURRENT_BINARY_DIR}' && '${CMAKE_CURRENT_BINARY_DIR}/standard_port_parameters_aot_o0' </dev/null"
    )
    set_tests_properties(standard_port_parameters_runtime_smoke
                         standard_port_parameters_aot_o0_smoke
        PROPERTIES
            TIMEOUT 600
            PASS_REGULAR_EXPRESSION "PASS: standard ports are parameters -- 0 failures"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    if(TARGET eshkol-vm-standalone-test)
        add_test(
            NAME standard_port_parameters_vm_smoke
            COMMAND sh -c
                "cd '${CMAKE_CURRENT_SOURCE_DIR}' && ESHKOL_VM_NO_DISASM=1 '$<TARGET_FILE:eshkol-vm-standalone-test>' tests/core/standard_port_parameters_test.esk </dev/null"
        )
        add_test(
            NAME standard_port_parameters_vm_eskb_smoke
            COMMAND sh -c
                "cd '${CMAKE_CURRENT_SOURCE_DIR}' && '$<TARGET_FILE:eshkol-run>' --profile hosted-vm --emit-eskb '${CMAKE_CURRENT_BINARY_DIR}/standard_port_parameters.eskb' tests/core/standard_port_parameters_test.esk && ESHKOL_VM_NO_DISASM=1 '$<TARGET_FILE:eshkol-vm-standalone-test>' '${CMAKE_CURRENT_BINARY_DIR}/standard_port_parameters.eskb' </dev/null"
        )
        set_tests_properties(standard_port_parameters_vm_smoke
                             standard_port_parameters_vm_eskb_smoke
            PROPERTIES
                TIMEOUT 300
                PASS_REGULAR_EXPRESSION "PASS: standard ports are parameters -- 0 failures"
                FAIL_REGULAR_EXPRESSION "FAIL:|undefined variable|fatal runtime error")
    endif()

    # SW-249: define-record-type predicates tell record types apart and
    # accessors/mutators check their operand, on every engine.
    add_test(
        NAME record_type_identity_runtime_smoke
        COMMAND sh -c
            "cd '${CMAKE_CURRENT_SOURCE_DIR}' && '$<TARGET_FILE:eshkol-run>' -r tests/core/record_type_identity_test.esk -L'${CMAKE_CURRENT_BINARY_DIR}'"
    )
    add_test(
        NAME record_type_identity_aot_o0_smoke
        COMMAND sh -c
            "cd '${CMAKE_CURRENT_SOURCE_DIR}' && '$<TARGET_FILE:eshkol-run>' -O0 -o '${CMAKE_CURRENT_BINARY_DIR}/record_type_identity_aot_o0' tests/core/record_type_identity_test.esk -L'${CMAKE_CURRENT_BINARY_DIR}' && '${CMAKE_CURRENT_BINARY_DIR}/record_type_identity_aot_o0'"
    )
    set_tests_properties(record_type_identity_runtime_smoke
                         record_type_identity_aot_o0_smoke
        PROPERTIES
            TIMEOUT 600
            PASS_REGULAR_EXPRESSION "PASS: record types are told apart -- 0 failures"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    if(TARGET eshkol-vm-standalone-test)
        add_test(
            NAME record_type_identity_vm_smoke
            COMMAND sh -c
                "cd '${CMAKE_CURRENT_SOURCE_DIR}' && ESHKOL_VM_NO_DISASM=1 '$<TARGET_FILE:eshkol-vm-standalone-test>' tests/core/record_type_identity_test.esk"
        )
        add_test(
            NAME record_type_identity_vm_eskb_smoke
            COMMAND sh -c
                "cd '${CMAKE_CURRENT_SOURCE_DIR}' && '$<TARGET_FILE:eshkol-run>' --profile hosted-vm --emit-eskb '${CMAKE_CURRENT_BINARY_DIR}/record_type_identity.eskb' tests/core/record_type_identity_test.esk && ESHKOL_VM_NO_DISASM=1 '$<TARGET_FILE:eshkol-vm-standalone-test>' '${CMAKE_CURRENT_BINARY_DIR}/record_type_identity.eskb'"
        )
        set_tests_properties(record_type_identity_vm_smoke
                             record_type_identity_vm_eskb_smoke
            PROPERTIES
                TIMEOUT 300
                PASS_REGULAR_EXPRESSION "PASS: record types are told apart -- 0 failures"
                FAIL_REGULAR_EXPRESSION "FAIL:|undefined variable|fatal runtime error")
    endif()

    # SW-247: make-hash-table finds keys by equal? and returns the stored
    # value unchanged, on every engine. The VM table keyed on a Value's raw
    # payload and returned every value as an integer.
    add_test(
        NAME hash_table_equal_keys_runtime_smoke
        COMMAND sh -c
            "cd '${CMAKE_CURRENT_SOURCE_DIR}' && '$<TARGET_FILE:eshkol-run>' -r tests/core/hash_table_equal_keys_test.esk -L'${CMAKE_CURRENT_BINARY_DIR}'"
    )
    add_test(
        NAME hash_table_equal_keys_aot_o0_smoke
        COMMAND sh -c
            "cd '${CMAKE_CURRENT_SOURCE_DIR}' && '$<TARGET_FILE:eshkol-run>' -O0 -o '${CMAKE_CURRENT_BINARY_DIR}/hash_table_equal_keys_aot_o0' tests/core/hash_table_equal_keys_test.esk -L'${CMAKE_CURRENT_BINARY_DIR}' && '${CMAKE_CURRENT_BINARY_DIR}/hash_table_equal_keys_aot_o0'"
    )
    set_tests_properties(hash_table_equal_keys_runtime_smoke
                         hash_table_equal_keys_aot_o0_smoke
        PROPERTIES
            TIMEOUT 600
            PASS_REGULAR_EXPRESSION "PASS: hash tables compare keys by equal\\? -- 0 failures"
            FAIL_REGULAR_EXPRESSION "FAIL:|LLVM module verification failed|fatal signal")
    if(TARGET eshkol-vm-standalone-test)
        add_test(
            NAME hash_table_equal_keys_vm_smoke
            COMMAND sh -c
                "cd '${CMAKE_CURRENT_SOURCE_DIR}' && ESHKOL_VM_NO_DISASM=1 '$<TARGET_FILE:eshkol-vm-standalone-test>' tests/core/hash_table_equal_keys_test.esk"
        )
        add_test(
            NAME hash_table_equal_keys_vm_eskb_smoke
            COMMAND sh -c
                "cd '${CMAKE_CURRENT_SOURCE_DIR}' && '$<TARGET_FILE:eshkol-run>' --profile hosted-vm --emit-eskb '${CMAKE_CURRENT_BINARY_DIR}/hash_table_equal_keys.eskb' tests/core/hash_table_equal_keys_test.esk && ESHKOL_VM_NO_DISASM=1 '$<TARGET_FILE:eshkol-vm-standalone-test>' '${CMAKE_CURRENT_BINARY_DIR}/hash_table_equal_keys.eskb'"
        )
        set_tests_properties(hash_table_equal_keys_vm_smoke
                             hash_table_equal_keys_vm_eskb_smoke
            PROPERTIES
                TIMEOUT 300
                PASS_REGULAR_EXPRESSION "PASS: hash tables compare keys by equal\\? -- 0 failures"
                FAIL_REGULAR_EXPRESSION "FAIL:|undefined variable|fatal runtime error")
    endif()

    # A builtin used as a value accepts exactly what its call-position form
    # accepts: variadic `+ - * /` through a list `apply` (and the unary
    # inverses), `display`/`write`/`newline` with their optional port and a
    # catchable error for a non-port, a local binding shadowing a builtin the
    # parser lowers to an operation, and re-entry of a top-level
    # `(define r (call/cc ...))`. Gated on the JIT, AOT, the VM from source
    # and the VM from ESKB: each is a separate route to the same contract.
    add_test(
        NAME first_class_builtin_arity_runtime_smoke
        COMMAND sh -c
            "cd '${CMAKE_CURRENT_SOURCE_DIR}' && '$<TARGET_FILE:eshkol-run>' -r tests/core/first_class_builtin_arity_test.esk -L'${CMAKE_CURRENT_BINARY_DIR}'"
    )
    add_test(
        NAME first_class_builtin_arity_aot_o0_smoke
        COMMAND sh -c
            "cd '${CMAKE_CURRENT_SOURCE_DIR}' && '$<TARGET_FILE:eshkol-run>' -O0 -o '${CMAKE_CURRENT_BINARY_DIR}/first_class_builtin_arity_aot_o0' tests/core/first_class_builtin_arity_test.esk -L'${CMAKE_CURRENT_BINARY_DIR}' && '${CMAKE_CURRENT_BINARY_DIR}/first_class_builtin_arity_aot_o0'"
    )
    set_tests_properties(first_class_builtin_arity_runtime_smoke
                         first_class_builtin_arity_aot_o0_smoke
        PROPERTIES
            TIMEOUT 600
            PASS_REGULAR_EXPRESSION "PASS: first-class builtin arity -- 0 failures"
            FAIL_REGULAR_EXPRESSION "FAIL:|Undefined variable|LLVM module verification failed|fatal signal")
    if(TARGET eshkol-vm-standalone-test)
        add_test(
            NAME first_class_builtin_arity_vm_smoke
            COMMAND sh -c
                "cd '${CMAKE_CURRENT_SOURCE_DIR}' && ESHKOL_VM_NO_DISASM=1 '$<TARGET_FILE:eshkol-vm-standalone-test>' tests/core/first_class_builtin_arity_test.esk"
        )
        add_test(
            NAME first_class_builtin_arity_vm_eskb_smoke
            COMMAND sh -c
                "cd '${CMAKE_CURRENT_SOURCE_DIR}' && '$<TARGET_FILE:eshkol-run>' --profile hosted-vm --emit-eskb '${CMAKE_CURRENT_BINARY_DIR}/first_class_builtin_arity.eskb' tests/core/first_class_builtin_arity_test.esk && ESHKOL_VM_NO_DISASM=1 '$<TARGET_FILE:eshkol-vm-standalone-test>' '${CMAKE_CURRENT_BINARY_DIR}/first_class_builtin_arity.eskb'"
        )
        set_tests_properties(first_class_builtin_arity_vm_smoke
                             first_class_builtin_arity_vm_eskb_smoke
            PROPERTIES
                TIMEOUT 300
                PASS_REGULAR_EXPRESSION "PASS: first-class builtin arity -- 0 failures"
                FAIL_REGULAR_EXPRESSION "FAIL:|undefined variable|fatal runtime error")
    endif()

    # ADR-0026 renames every lexical binder to a fresh implementation
    # spelling. Nothing a user reads may show it: the source form of a
    # procedure, and every checker diagnostic, name identifiers as written.
    add_test(
        NAME renamed_binder_source_form_smoke
        COMMAND sh -c
            "cd '${CMAKE_CURRENT_SOURCE_DIR}' && '$<TARGET_FILE:eshkol-run>' -r tests/frontend/renamed_binder_source_spelling_test.esk -L'${CMAKE_CURRENT_BINARY_DIR}'"
    )
    set_tests_properties(renamed_binder_source_form_smoke
        PROPERTIES
            TIMEOUT 300
            PASS_REGULAR_EXPRESSION "PASS: renamed binders keep their source spelling -- 0 failures"
            FAIL_REGULAR_EXPRESSION "FAIL:|fatal signal")
    add_test(
        NAME renamed_binder_diagnostic_spelling
        COMMAND sh -c
            "cd '${CMAKE_CURRENT_SOURCE_DIR}' && '$<TARGET_FILE:eshkol-run>' tests/typesystem/named_let_numeric_accumulator_string_reject_test.esk -o '${CMAKE_CURRENT_BINARY_DIR}/renamed_binder_diag.out' -L'${CMAKE_CURRENT_BINARY_DIR}' 2>&1; '$<TARGET_FILE:eshkol-run>' tests/typesystem/qubit_clone_via_alias_chain_test.esk -o '${CMAKE_CURRENT_BINARY_DIR}/renamed_binder_diag2.out' -L'${CMAKE_CURRENT_BINARY_DIR}' 2>&1; true"
    )
    set_tests_properties(renamed_binder_diagnostic_spelling
        PROPERTIES
            TIMEOUT 300
            PASS_REGULAR_EXPRESSION "argument 2 of 'loop': expected Int64, got String.*linear variable 'b' was consumed more than once"
            FAIL_REGULAR_EXPRESSION "_v[0-9]+\\.")

    # SW-27: REST-ARG procedures as first-class values. Gated on the JIT and
    # both AOT levels because the failure mode differed by axis and by
    # procedure: silent wrong answer (`(h append '(1) '(2))` -> 1), a raised
    # error (`(h make-list 3 7)` -> "cdr: argument is not a pair"), and a
    # SIGSEGV under AOT (`(h string-copy "abc")`). A silent wrong answer is the
    # reason this one is gated on every axis rather than trusted to crash
    # somewhere.
    add_test(
        NAME first_class_variadics_runtime_smoke
        COMMAND sh -c
            "cd '${CMAKE_CURRENT_SOURCE_DIR}' && '$<TARGET_FILE:eshkol-run>' -r tests/integration/first_class_variadics_test.esk -L'${CMAKE_CURRENT_BINARY_DIR}'"
    )
    set_tests_properties(first_class_variadics_runtime_smoke
        PROPERTIES
            TIMEOUT 300
            PASS_REGULAR_EXPRESSION "PASS: first-class variadics — 0 failures"
            FAIL_REGULAR_EXPRESSION "FAIL:|Undefined variable|LLVM module verification failed|fatal signal")

    add_test(
        NAME first_class_variadics_nocache_smoke
        COMMAND sh -c
            "cd '${CMAKE_CURRENT_SOURCE_DIR}' && '$<TARGET_FILE:eshkol-run>' -r tests/integration/first_class_variadics_test.esk -L'${CMAKE_CURRENT_BINARY_DIR}'"
    )
    set_tests_properties(first_class_variadics_nocache_smoke
        PROPERTIES
            TIMEOUT 300
            ENVIRONMENT "ESHKOL_JIT_CACHE=0"
            PASS_REGULAR_EXPRESSION "PASS: first-class variadics — 0 failures"
            FAIL_REGULAR_EXPRESSION "FAIL:|Undefined variable|LLVM module verification failed|fatal signal")

    add_test(
        NAME first_class_variadics_aot_o0_smoke
        COMMAND sh -c
            "cd '${CMAKE_CURRENT_SOURCE_DIR}' && '$<TARGET_FILE:eshkol-run>' -O0 -o '${CMAKE_CURRENT_BINARY_DIR}/first_class_variadics_aot_o0' tests/integration/first_class_variadics_test.esk -L'${CMAKE_CURRENT_BINARY_DIR}' && '${CMAKE_CURRENT_BINARY_DIR}/first_class_variadics_aot_o0'"
    )
    set_tests_properties(first_class_variadics_aot_o0_smoke
        PROPERTIES
            TIMEOUT 600
            PASS_REGULAR_EXPRESSION "PASS: first-class variadics — 0 failures"
            FAIL_REGULAR_EXPRESSION "FAIL:|Undefined variable|LLVM module verification failed|fatal signal")

    add_test(
        NAME first_class_variadics_aot_o2_smoke
        COMMAND sh -c
            "cd '${CMAKE_CURRENT_SOURCE_DIR}' && '$<TARGET_FILE:eshkol-run>' -O2 -o '${CMAKE_CURRENT_BINARY_DIR}/first_class_variadics_aot_o2' tests/integration/first_class_variadics_test.esk -L'${CMAKE_CURRENT_BINARY_DIR}' && '${CMAKE_CURRENT_BINARY_DIR}/first_class_variadics_aot_o2'"
    )
    set_tests_properties(first_class_variadics_aot_o2_smoke
        PROPERTIES
            TIMEOUT 600
            PASS_REGULAR_EXPRESSION "PASS: first-class variadics — 0 failures"
            FAIL_REGULAR_EXPRESSION "FAIL:|Undefined variable|LLVM module verification failed|fatal signal")

    # SW-33 / LE-09: capture of a REST parameter and of a `do` loop variable.
    # Gated on all four native axes because the two defects failed differently
    # and at different times: SW-33 was a SILENT wrong answer on every axis
    # (`(f 1 2 3)` -> 1 instead of 99, exit 0), while LE-09 was an infinite loop
    # that exhausted the arena (SIGKILL, exit 137) under the JIT and, for the
    # let-bound-closure shape, IR that failed LLVM verification with
    # "Instruction does not dominate all uses" under AOT. A TIMEOUT alone would
    # not catch the silent half and the PASS regex alone would not catch the
    # runaway, so both are set.
    add_test(
        NAME rest_capture_and_do_closure_smoke
        COMMAND sh -c
            "cd '${CMAKE_CURRENT_SOURCE_DIR}' && '$<TARGET_FILE:eshkol-run>' -r tests/integration/rest_capture_and_do_closure_test.esk -L'${CMAKE_CURRENT_BINARY_DIR}'"
    )
    set_tests_properties(rest_capture_and_do_closure_smoke
        PROPERTIES
            TIMEOUT 300
            PASS_REGULAR_EXPRESSION "PASS: rest capture and do closure - 0 failures"
            FAIL_REGULAR_EXPRESSION "FAIL:|not mutable|LLVM module verification failed|fatal signal")

    add_test(
        NAME rest_capture_and_do_closure_nocache_smoke
        COMMAND sh -c
            "cd '${CMAKE_CURRENT_SOURCE_DIR}' && '$<TARGET_FILE:eshkol-run>' -r tests/integration/rest_capture_and_do_closure_test.esk -L'${CMAKE_CURRENT_BINARY_DIR}'"
    )
    set_tests_properties(rest_capture_and_do_closure_nocache_smoke
        PROPERTIES
            TIMEOUT 300
            ENVIRONMENT "ESHKOL_JIT_CACHE=0"
            PASS_REGULAR_EXPRESSION "PASS: rest capture and do closure - 0 failures"
            FAIL_REGULAR_EXPRESSION "FAIL:|not mutable|LLVM module verification failed|fatal signal")

    add_test(
        NAME rest_capture_and_do_closure_aot_o0_smoke
        COMMAND sh -c
            "cd '${CMAKE_CURRENT_SOURCE_DIR}' && '$<TARGET_FILE:eshkol-run>' -O0 -o '${CMAKE_CURRENT_BINARY_DIR}/rest_capture_and_do_closure_aot_o0' tests/integration/rest_capture_and_do_closure_test.esk -L'${CMAKE_CURRENT_BINARY_DIR}' && '${CMAKE_CURRENT_BINARY_DIR}/rest_capture_and_do_closure_aot_o0'"
    )
    set_tests_properties(rest_capture_and_do_closure_aot_o0_smoke
        PROPERTIES
            TIMEOUT 600
            PASS_REGULAR_EXPRESSION "PASS: rest capture and do closure - 0 failures"
            FAIL_REGULAR_EXPRESSION "FAIL:|not mutable|LLVM module verification failed|fatal signal")

    add_test(
        NAME rest_capture_and_do_closure_aot_o2_smoke
        COMMAND sh -c
            "cd '${CMAKE_CURRENT_SOURCE_DIR}' && '$<TARGET_FILE:eshkol-run>' -O2 -o '${CMAKE_CURRENT_BINARY_DIR}/rest_capture_and_do_closure_aot_o2' tests/integration/rest_capture_and_do_closure_test.esk -L'${CMAKE_CURRENT_BINARY_DIR}' && '${CMAKE_CURRENT_BINARY_DIR}/rest_capture_and_do_closure_aot_o2'"
    )
    set_tests_properties(rest_capture_and_do_closure_aot_o2_smoke
        PROPERTIES
            TIMEOUT 600
            PASS_REGULAR_EXPRESSION "PASS: rest capture and do closure - 0 failures"
            FAIL_REGULAR_EXPRESSION "FAIL:|not mutable|LLVM module verification failed|fatal signal")
    # SW-34: the ENTIRE R7RS predicate family as first-class values, on both
    # native axes. `complex?` was a LOUD compile-time "Undefined variable" the
    # moment the bare name was read as a value, while call position answered
    # correctly. The file also exercises both value-position ROUTES — a user
    # higher-order procedure (codegenVariable) and `map`
    # (resolveLambdaFunction) — because those are separate codegen sites that
    # have disagreed before.
    add_test(
        NAME first_class_predicates_runtime_smoke
        COMMAND sh -c
            "cd '${CMAKE_CURRENT_SOURCE_DIR}' && '$<TARGET_FILE:eshkol-run>' -r tests/integration/first_class_predicates_test.esk -L'${CMAKE_CURRENT_BINARY_DIR}'"
    )
    set_tests_properties(first_class_predicates_runtime_smoke
        PROPERTIES
            TIMEOUT 300
            PASS_REGULAR_EXPRESSION "PASS: first-class predicates — 0 failures"
            FAIL_REGULAR_EXPRESSION "FAIL:|Undefined variable|LLVM module verification failed|fatal signal")

    add_test(
        NAME first_class_predicates_aot_smoke
        COMMAND sh -c
            "cd '${CMAKE_CURRENT_SOURCE_DIR}' && '$<TARGET_FILE:eshkol-run>' -O2 -o '${CMAKE_CURRENT_BINARY_DIR}/first_class_predicates_aot' tests/integration/first_class_predicates_test.esk -L'${CMAKE_CURRENT_BINARY_DIR}' && '${CMAKE_CURRENT_BINARY_DIR}/first_class_predicates_aot'"
    )
    set_tests_properties(first_class_predicates_aot_smoke
        PROPERTIES
            TIMEOUT 600
            PASS_REGULAR_EXPRESSION "PASS: first-class predicates — 0 failures"
            FAIL_REGULAR_EXPRESSION "FAIL:|Undefined variable|LLVM module verification failed|fatal signal")

    # SW-35: the exactness-aware rounding builtins reached as VALUES through
    # BOTH routes. The whole-tower probe is the one that showed heap addresses
    # where numbers belonged.
    add_test(
        NAME first_class_rounding_runtime_smoke
        COMMAND sh -c
            "cd '${CMAKE_CURRENT_SOURCE_DIR}' && '$<TARGET_FILE:eshkol-run>' -r tests/integration/first_class_rounding_test.esk -L'${CMAKE_CURRENT_BINARY_DIR}'"
    )
    set_tests_properties(first_class_rounding_runtime_smoke
        PROPERTIES
            TIMEOUT 300
            PASS_REGULAR_EXPRESSION "PASS: first-class rounding — 0 failures"
            FAIL_REGULAR_EXPRESSION "FAIL:|Undefined variable|LLVM module verification failed|fatal signal")

    add_test(
        NAME first_class_rounding_aot_smoke
        COMMAND sh -c
            "cd '${CMAKE_CURRENT_SOURCE_DIR}' && '$<TARGET_FILE:eshkol-run>' -O2 -o '${CMAKE_CURRENT_BINARY_DIR}/first_class_rounding_aot' tests/integration/first_class_rounding_test.esk -L'${CMAKE_CURRENT_BINARY_DIR}' && '${CMAKE_CURRENT_BINARY_DIR}/first_class_rounding_aot'"
    )
    set_tests_properties(first_class_rounding_aot_smoke
        PROPERTIES
            TIMEOUT 600
            PASS_REGULAR_EXPRESSION "PASS: first-class rounding — 0 failures"
            FAIL_REGULAR_EXPRESSION "FAIL:|Undefined variable|LLVM module verification failed|fatal signal")

    # THE VALUE-POSITION AXIS itself, as a ctest lane.
    #
    # The four gates above pin four specific families. This one pins the
    # PROPERTY over the whole builtin table the manifest can type: no builtin
    # may answer differently as a value than it does in call position. It is
    # the gate that makes the next SW-27/SW-31/SW-34/SW-35 fail here on the
    # day it is introduced instead of being found by hand months later.
    add_test(
        NAME value_position_axis_sweep
        COMMAND sh -c
            "cd '${CMAKE_CURRENT_SOURCE_DIR}' && BUILD_DIR='${CMAKE_CURRENT_BINARY_DIR}' python3 scripts/run_value_position_sweep.py --quiet"
    )
    # The release runner measured about 9.8 seconds per builtin in the full
    # 239-name sweep (40 minutes); 30 minutes truncated it at name 184.
    # This is a correctness inventory, not the separate ESH-0103 timing gate.
    # Keep every case and its 90-second subprocess budget; allow the complete
    # serial sweep to finish on the supported release runner.
    set_tests_properties(value_position_axis_sweep
        PROPERTIES
            TIMEOUT 3600
            PASS_REGULAR_EXPRESSION "value-position sweep: OK"
            FAIL_REGULAR_EXPRESSION "value-position discrepancy")
endif()

if(ESHKOL_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/vm/test_vm_c_api.cpp")
    add_executable(test_vm_c_api tests/vm/test_vm_c_api.cpp)
    target_compile_features(test_vm_c_api PRIVATE cxx_std_17)
    target_include_directories(test_vm_c_api PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/inc
        ${CMAKE_CURRENT_SOURCE_DIR}/lib/backend)
    eshkol_apply_vm_limit_definitions(test_vm_c_api)
    if(LLVM_LIBRARY_DIRS)
        target_link_directories(test_vm_c_api PRIVATE ${LLVM_LIBRARY_DIRS})
    endif()
    target_link_libraries(test_vm_c_api PRIVATE
        eshkol-static
        ${ESHKOL_EXTRA_LINK_LIBS}
        ${LLVM_LIBS_LIST}
        ${LLVM_SYSTEM_LIBS_LIST}
    )
    add_test(NAME test_vm_c_api COMMAND test_vm_c_api)
endif()

# Direct C++ test of ReplJITContext::executeTagged value-capture path.
# Regression for the 2026-05-08 qLLM-bridge bug where
# eshkol_eval_string("42") returned {type=INT64, int_val=0} because the
# JIT-emitted main always emitted `ret i32 0`. Test links the full
# eshkol-static + eshkol-repl-lib stack so eshkol_eval_string and the
# JIT bridge resolve at link time.
if(ESHKOL_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/repl/test_repl_jit_executetagged.cpp")
    add_executable(test_repl_jit_executetagged
        tests/repl/test_repl_jit_executetagged.cpp)
    target_compile_features(test_repl_jit_executetagged PRIVATE cxx_std_17)
    target_include_directories(test_repl_jit_executetagged PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    if(LLVM_LIBRARY_DIRS)
        target_link_directories(test_repl_jit_executetagged PRIVATE
            ${LLVM_LIBRARY_DIRS})
    endif()
    target_link_libraries(test_repl_jit_executetagged PRIVATE
        eshkol-repl-lib eshkol-static ${ESHKOL_EXTRA_LINK_LIBS}
        ${LLVM_LIBS_LIST} ${LLVM_SYSTEM_LIBS_LIST})
    if(APPLE)
        # Force-load eshkol-static + eshkol-repl-lib so the strong
        # eval-bridge implementation in eval_bridge_impl.cpp wins over
        # the weak default in eshkol-static (matches eshkol-run linkage
        # at line ~1330 above).
        # -undefined dynamic_lookup lets unresolved weak agent-FFI
        # qllm_process_* refs (declared __attribute__((weak_import))
        # in repl_jit.cpp) fall through to a runtime dlsym, since the
        # test does not link the eshkol-agent-ffi archive.
        target_link_options(test_repl_jit_executetagged PRIVATE
            "-Wl,-force_load,$<TARGET_FILE:eshkol-static>"
            "-Wl,-force_load,$<TARGET_FILE:eshkol-repl-lib>"
            "-Wl,-export_dynamic"
            "-Wl,-undefined,dynamic_lookup")
    elseif(UNIX)
        target_link_options(test_repl_jit_executetagged PRIVATE
            "-Wl,--whole-archive"
            "$<TARGET_FILE:eshkol-static>"
            "$<TARGET_FILE:eshkol-repl-lib>"
            "-Wl,--no-whole-archive"
            "-Wl,--export-dynamic"
            "-Wl,--unresolved-symbols=ignore-in-object-files")
    endif()
    add_test(NAME test_repl_jit_executetagged
             COMMAND test_repl_jit_executetagged)
endif()

if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/repl/repl_stdlib_shadow_test.esk")
    add_test(
        NAME repl_stdlib_shadow_test
        COMMAND $<TARGET_FILE:eshkol-run>
                -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/repl/repl_stdlib_shadow_test.esk"
                -L"${CMAKE_CURRENT_BINARY_DIR}"
    )
    set_tests_properties(repl_stdlib_shadow_test PROPERTIES
        TIMEOUT 300
        PASS_REGULAR_EXPRESSION "PASS: repl stdlib/math shadow")
endif()

if(ESHKOL_BUILD_TESTS AND TARGET eshkol-repl AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/repl/apply_forward_ref_redefinition_test.esk")
    add_test(
        NAME repl_apply_forward_ref_redefinition
        COMMAND sh -c
            "cd '${CMAKE_CURRENT_SOURCE_DIR}' && ESHKOL_JIT_CACHE_DIR='${CMAKE_CURRENT_BINARY_DIR}/apply-forward-ref-jit-cache' '$<TARGET_FILE:eshkol-repl>' --stdlib < tests/repl/apply_forward_ref_redefinition_test.esk"
    )
    set_tests_properties(repl_apply_forward_ref_redefinition PROPERTIES
        TIMEOUT 300
        PASS_REGULAR_EXPRESSION "PASS: apply forward reference and redefinition"
        FAIL_REGULAR_EXPRESSION "FAIL:|called a forward-referenced function")
endif()

# EREPL v1 machine-mode protocol self-test, run through the reference
# Python driver (tools/erepl_client.py --self-test). This is the versioned
# JSON request/response contract on top of eshkol-repl --machine
# (docs/reference/runtime/eshkol-repl.md, "Machine mode (EREPL protocol)"),
# distinct from the legacy bare-form framing repl_machine_mode_protocol_test
# (tests/v1_2_edge_cases/, run via scripts/run_v1_2_edge_cases_tests.sh
# rather than ctest) checks. --binary points the driver at THIS build's
# eshkol-repl directly via a generator expression, matching the
# ESHKOL_PYTHON_MODULE_DIR pattern used for python_bindings_capsule_lifetime
# above rather than guessing a relative build directory.
if(ESHKOL_BUILD_TESTS AND TARGET eshkol-repl AND ESHKOL_PYTHON3_EXECUTABLE AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tools/erepl_client.py")
    add_test(NAME erepl_v1_protocol_self_test
             COMMAND "${ESHKOL_PYTHON3_EXECUTABLE}"
                     "${CMAKE_CURRENT_SOURCE_DIR}/tools/erepl_client.py"
                     --self-test
                     --binary "$<TARGET_FILE:eshkol-repl>")
    set_tests_properties(erepl_v1_protocol_self_test PROPERTIES
        TIMEOUT 300
        PASS_REGULAR_EXPRESSION "PASS: EREPL v1 self-test"
        FAIL_REGULAR_EXPRESSION "^FAIL:")
endif()

# Naming, liveness, claim and publication rules for the files the driver keeps
# beside a native output. Header-only subject, no compiler: every platform.
if(ESHKOL_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/driver_output_ownership_test.cpp")
    add_executable(driver_output_ownership_test tests/toolchain/driver_output_ownership_test.cpp)
    target_compile_features(driver_output_ownership_test PRIVATE cxx_std_17)
    target_include_directories(driver_output_ownership_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    add_test(
        NAME driver_output_ownership_test
        COMMAND driver_output_ownership_test "${CMAKE_CURRENT_BINARY_DIR}"
    )
    set_tests_properties(driver_output_ownership_test PROPERTIES
        TIMEOUT 60 PASS_REGULAR_EXPRESSION "PASS: driver output ownership")
endif()

if(ESHKOL_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/windows_suite_surface_test.cpp")
    add_executable(windows_suite_surface_test tests/toolchain/windows_suite_surface_test.cpp)
    target_compile_features(windows_suite_surface_test PRIVATE cxx_std_17)
    add_test(
        NAME windows_suite_surface_test
        COMMAND windows_suite_surface_test "${CMAKE_CURRENT_SOURCE_DIR}"
    )
endif()

if(ESHKOL_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/remote_windows_verify_surface_test.cpp")
    add_executable(remote_windows_verify_surface_test
        tests/toolchain/remote_windows_verify_surface_test.cpp)
    target_compile_features(remote_windows_verify_surface_test PRIVATE cxx_std_17)
    add_test(
        NAME remote_windows_verify_surface_test
        COMMAND remote_windows_verify_surface_test "${CMAKE_CURRENT_SOURCE_DIR}"
    )
endif()

if(ESHKOL_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/aggregate_shell_suite_surface_test.cpp")
    add_executable(aggregate_shell_suite_surface_test
        tests/toolchain/aggregate_shell_suite_surface_test.cpp)
    target_compile_features(aggregate_shell_suite_surface_test PRIVATE cxx_std_17)
    add_test(
        NAME aggregate_shell_suite_surface_test
        COMMAND aggregate_shell_suite_surface_test "${CMAKE_CURRENT_SOURCE_DIR}"
    )
endif()

if(ESHKOL_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/debian_package_surface_test.cpp")
    add_executable(debian_package_surface_test
        tests/toolchain/debian_package_surface_test.cpp)
    target_compile_features(debian_package_surface_test PRIVATE cxx_std_17)
    add_test(
        NAME debian_package_surface_test
        COMMAND debian_package_surface_test "${CMAKE_CURRENT_SOURCE_DIR}"
    )
endif()

if(ESHKOL_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/docker_build_surface_test.cpp")
    add_executable(docker_build_surface_test
        tests/toolchain/docker_build_surface_test.cpp)
    target_compile_features(docker_build_surface_test PRIVATE cxx_std_17)
    add_test(
        NAME docker_build_surface_test
        COMMAND docker_build_surface_test "${CMAKE_CURRENT_SOURCE_DIR}"
    )
endif()

if(ESHKOL_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/eshkol_server_security_surface_test.cpp")
    add_executable(eshkol_server_security_surface_test
        tests/toolchain/eshkol_server_security_surface_test.cpp)
    target_compile_features(eshkol_server_security_surface_test PRIVATE cxx_std_17)
    add_test(
        NAME eshkol_server_security_surface_test
        COMMAND eshkol_server_security_surface_test "${CMAKE_CURRENT_SOURCE_DIR}"
    )
endif()

# ── Protocol validation: the request grammar, the WebSocket handshake and the
# server's request handling. Each is a self-contained binary over the headers
# that carry the rules, so the rules are exercised on every platform that
# builds the tests, with no compiler or network dependency beyond loopback.
if(ESHKOL_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/http_protocol_syntax_test.cpp")
    add_executable(http_protocol_syntax_test
        tests/toolchain/http_protocol_syntax_test.cpp)
    target_compile_features(http_protocol_syntax_test PRIVATE cxx_std_17)
    target_include_directories(http_protocol_syntax_test PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/inc")
    add_test(NAME http_protocol_syntax_test COMMAND http_protocol_syntax_test)
endif()

if(ESHKOL_BUILD_TESTS AND NOT WIN32 AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/websocket_handshake_test.cpp")
    add_executable(websocket_handshake_test
        tests/toolchain/websocket_handshake_test.cpp)
    target_compile_features(websocket_handshake_test PRIVATE cxx_std_17)
    find_package(Threads REQUIRED)
    target_include_directories(websocket_handshake_test PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/inc")
    # eshkol_random_bytes: the platform cryptographic source.
    target_link_libraries(websocket_handshake_test PRIVATE
        eshkol-runtime Threads::Threads)
    add_test(NAME websocket_handshake_test COMMAND websocket_handshake_test)
    set_tests_properties(websocket_handshake_test PROPERTIES TIMEOUT 120)
endif()

# The shipped server binary answering real connections, so handle_client's
# own read loop, refusal branches and budgets are what answer rather than a
# reimplementation of them.
if(ESHKOL_BUILD_TESTS AND NOT WIN32 AND TARGET eshkol-server AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/eshkol_server_handle_client_test.cpp")
    add_test(NAME eshkol_server_compile_worker COMMAND ${Python3_EXECUTABLE}
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/server_compile_worker.py
        $<TARGET_FILE:eshkol-server>)
    set_tests_properties(eshkol_server_compile_worker PROPERTIES TIMEOUT 120)
    add_executable(eshkol_server_handle_client_test
        tests/toolchain/eshkol_server_handle_client_test.cpp)
    target_compile_features(eshkol_server_handle_client_test PRIVATE cxx_std_17)
    add_test(
        NAME eshkol_server_handle_client_test
        COMMAND eshkol_server_handle_client_test "$<TARGET_FILE:eshkol-server>")
    set_tests_properties(eshkol_server_handle_client_test PROPERTIES TIMEOUT 300)
endif()

if(ESHKOL_BUILD_TESTS AND NOT WIN32 AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/eshkol_server_request_handling_test.cpp")
    add_executable(eshkol_server_request_handling_test
        tests/toolchain/eshkol_server_request_handling_test.cpp)
    target_compile_features(eshkol_server_request_handling_test PRIVATE cxx_std_17)
    find_package(Threads REQUIRED)
    target_include_directories(eshkol_server_request_handling_test PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/inc")
    target_link_libraries(eshkol_server_request_handling_test PRIVATE
        Threads::Threads)
    add_test(NAME eshkol_server_request_handling_test
             COMMAND eshkol_server_request_handling_test)
    set_tests_properties(eshkol_server_request_handling_test PROPERTIES TIMEOUT 180)
endif()

if(ESHKOL_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/macos_build_surface_test.cpp")
    add_executable(macos_build_surface_test
        tests/toolchain/macos_build_surface_test.cpp)
    target_compile_features(macos_build_surface_test PRIVATE cxx_std_17)
    add_test(
        NAME macos_build_surface_test
        COMMAND macos_build_surface_test "${CMAKE_CURRENT_SOURCE_DIR}"
    )
endif()

if(ESHKOL_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/release_workflow_surface_test.cpp")
    add_executable(release_workflow_surface_test
        tests/toolchain/release_workflow_surface_test.cpp)
    target_compile_features(release_workflow_surface_test PRIVATE cxx_std_17)
    add_test(
        NAME release_workflow_surface_test
        COMMAND release_workflow_surface_test "${CMAKE_CURRENT_SOURCE_DIR}"
    )
endif()

if(ESHKOL_BUILD_TESTS AND UNIX AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/sanitizer_build_dir_contract_test.sh")
    find_program(ESHKOL_BASH_EXECUTABLE bash)
    if(ESHKOL_BASH_EXECUTABLE)
        add_test(
            NAME sanitizer_build_dir_contract_test
            COMMAND "${ESHKOL_BASH_EXECUTABLE}"
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/sanitizer_build_dir_contract_test.sh"
                    "${CMAKE_CURRENT_SOURCE_DIR}"
        )
    endif()
endif()

# Scoped sdnc-holes consumer.
include("${CMAKE_CURRENT_SOURCE_DIR}/repro/sdnc-holes/CTest.cmake")

# Nested includes must expose dependencies before the JIT batches user forms.
if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run)
    foreach(lane IN ITEMS file load import)
        add_test(NAME jit_${lane}_include_dependency
            COMMAND $<TARGET_FILE:eshkol-run> -r
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/modules/ch15_${lane}_include_test.esk")
        set_tests_properties(jit_${lane}_include_dependency PROPERTIES
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
            TIMEOUT 120
            ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_JIT_CACHE=0"
            PASS_REGULAR_EXPRESSION "PASS: ${lane} include dependency"
            FAIL_REGULAR_EXPRESSION "undefined function|wrong coefficient vector|JIT dependency load failed")
    endforeach()
endif()
