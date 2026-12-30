# ===== HTTP Request Utility Tests =====
if(ESHKOL_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/web/content_length_parse_test.cpp")
    add_executable(content_length_parse_test tests/web/content_length_parse_test.cpp)
    target_compile_features(content_length_parse_test PRIVATE cxx_std_17)
    target_include_directories(content_length_parse_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    add_test(NAME content_length_parse_test COMMAND content_length_parse_test)
endif()

# Shared C/C++ contract tests for the native and VM binary64 formatter.
if(ESHKOL_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/dtoa_shortest_test.c")
    add_executable(dtoa_shortest_c_test tests/core/dtoa_shortest_test.c)
    target_include_directories(dtoa_shortest_c_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    add_test(NAME dtoa_shortest_c_test COMMAND dtoa_shortest_c_test)
endif()
if(ESHKOL_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/dtoa_shortest_test.cpp")
    add_executable(dtoa_shortest_cpp_test tests/core/dtoa_shortest_test.cpp)
    target_compile_features(dtoa_shortest_cpp_test PRIVATE cxx_std_17)
    target_include_directories(dtoa_shortest_cpp_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    add_test(NAME dtoa_shortest_cpp_test COMMAND dtoa_shortest_cpp_test)
endif()

# ===== ADR-0066 Phase 1: Binary module interface (.eski) codec & ABI guard =====
if(ESHKOL_BUILD_TESTS)
    add_executable(module_interface_test
        tests/frontend/module_interface_test.cpp
        lib/frontend/module_interface.cpp
    )
    target_include_directories(module_interface_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/inc
        ${ESHKOL_GENERATED_INCLUDE_DIR}
    )
    target_compile_features(module_interface_test PRIVATE cxx_std_20)
    eshkol_apply_common_compile_settings(module_interface_test)
    add_test(NAME module_interface_test COMMAND module_interface_test)
    set_tests_properties(module_interface_test PROPERTIES
        PASS_REGULAR_EXPRESSION "RESULT: PASS"
        FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL")

    add_executable(post_cubical_qtt_2ltt_test
        tests/hir/post_cubical_qtt_2ltt_test.cpp
        lib/hir/hir_verifier.cpp
        lib/hir/hir_eraser.cpp
        lib/hir/hir_printer.cpp
    )
    target_include_directories(post_cubical_qtt_2ltt_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/inc
        ${ESHKOL_GENERATED_INCLUDE_DIR}
    )
    target_compile_features(post_cubical_qtt_2ltt_test PRIVATE cxx_std_20)
    eshkol_apply_common_compile_settings(post_cubical_qtt_2ltt_test)
    add_test(NAME post_cubical_qtt_2ltt_test COMMAND post_cubical_qtt_2ltt_test)
    set_tests_properties(post_cubical_qtt_2ltt_test PROPERTIES
        PASS_REGULAR_EXPRESSION "RESULT: PASS"
        FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL")

    if(LLVM_LIBS)
        add_executable(hir_fortran_parity_ir_test
            tests/hir/hir_fortran_parity_ir_test.cpp
            lib/hir/hir_verifier.cpp
            lib/hir/hir_eraser.cpp
            lib/hir/hir_opt.cpp
            lib/hir/hir_lower_llvm.cpp
        )
        target_compile_definitions(hir_fortran_parity_ir_test PRIVATE ESHKOL_LLVM_BACKEND_ENABLED)
        target_include_directories(hir_fortran_parity_ir_test PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/inc
            ${ESHKOL_GENERATED_INCLUDE_DIR}
            ${LLVM_INCLUDE_DIRS}
        )
        target_compile_features(hir_fortran_parity_ir_test PRIVATE cxx_std_20)
        eshkol_apply_common_compile_settings(hir_fortran_parity_ir_test)
        target_link_directories(hir_fortran_parity_ir_test PRIVATE ${LLVM_LIBRARY_DIRS})
        target_link_libraries(hir_fortran_parity_ir_test PRIVATE ${LLVM_LIBS})
        add_test(NAME hir_fortran_parity_ir_test COMMAND hir_fortran_parity_ir_test)
        set_tests_properties(hir_fortran_parity_ir_test PROPERTIES
            PASS_REGULAR_EXPRESSION "RESULT: PASS"
            FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL")
    endif()

    add_executable(dill_diff_net_test
        tests/hir/dill_diff_net_test.cpp
        lib/hir/hir_diff_net.cpp
        lib/hir/hir_opt.cpp
    )
    target_include_directories(dill_diff_net_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/inc
        ${ESHKOL_GENERATED_INCLUDE_DIR}
    )
    target_compile_features(dill_diff_net_test PRIVATE cxx_std_20)
    eshkol_apply_common_compile_settings(dill_diff_net_test)
    add_test(NAME dill_diff_net_test COMMAND dill_diff_net_test)
    set_tests_properties(dill_diff_net_test PROPERTIES
        PASS_REGULAR_EXPRESSION "RESULT: PASS"
        FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL")

    add_executable(tensor_view_interop_test
        tests/core/tensor_view_interop_test.cpp
        lib/core/tensor_view.c
    )
    target_include_directories(tensor_view_interop_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/inc
        ${ESHKOL_GENERATED_INCLUDE_DIR}
    )
    target_compile_features(tensor_view_interop_test PRIVATE cxx_std_20)
    eshkol_apply_common_compile_settings(tensor_view_interop_test)
    add_test(NAME tensor_view_interop_test COMMAND tensor_view_interop_test)
    set_tests_properties(tensor_view_interop_test PROPERTIES
        PASS_REGULAR_EXPRESSION "RESULT: PASS"
        FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL")

    if(TARGET eshkol-run)
        add_test(NAME apl_array_test_jit
            COMMAND $<TARGET_FILE:eshkol-run> -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/apl_array_test.esk")
        set_tests_properties(apl_array_test_jit PROPERTIES
            TIMEOUT 120
            ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib"
            PASS_REGULAR_EXPRESSION "RESULT: PASS"
            FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|error:|Unhandled exception")

        add_test(NAME sequent_dill_test_jit
            COMMAND $<TARGET_FILE:eshkol-run> -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/sequent_dill_test.esk")
        set_tests_properties(sequent_dill_test_jit PROPERTIES
            TIMEOUT 120
            ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib"
            PASS_REGULAR_EXPRESSION "RESULT: PASS"
            FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|error:|Unhandled exception")
    endif()

    add_executable(witness_reflection_test
        tests/types/witness_reflection_test.cpp
        lib/types/witness_reflection.cpp
    )
    target_include_directories(witness_reflection_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/inc
        ${ESHKOL_GENERATED_INCLUDE_DIR}
    )
    target_compile_features(witness_reflection_test PRIVATE cxx_std_20)
    eshkol_apply_common_compile_settings(witness_reflection_test)
    add_test(NAME witness_reflection_test COMMAND witness_reflection_test)
    set_tests_properties(witness_reflection_test PROPERTIES
        PASS_REGULAR_EXPRESSION "RESULT: PASS"
        FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL")

    add_executable(interop_emit_test
        tests/frontend/interop_emit_test.cpp
        lib/frontend/interop_emit.cpp
        lib/frontend/module_interface.cpp
    )
    target_include_directories(interop_emit_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/inc
        ${ESHKOL_GENERATED_INCLUDE_DIR}
    )
    target_compile_features(interop_emit_test PRIVATE cxx_std_20)
    eshkol_apply_common_compile_settings(interop_emit_test)
    add_test(NAME interop_emit_test COMMAND interop_emit_test)
    set_tests_properties(interop_emit_test PROPERTIES
        PASS_REGULAR_EXPRESSION "RESULT: PASS"
        FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL")

    add_executable(cubical_post_hott_test
        tests/types/cubical_post_hott_test.cpp
        lib/types/cubical/post_cubical.cpp
    )
    target_include_directories(cubical_post_hott_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/inc
        ${ESHKOL_GENERATED_INCLUDE_DIR}
    )
    target_compile_features(cubical_post_hott_test PRIVATE cxx_std_20)
    eshkol_apply_common_compile_settings(cubical_post_hott_test)
    add_test(NAME cubical_post_hott_test COMMAND cubical_post_hott_test)
    set_tests_properties(cubical_post_hott_test PROPERTIES
        PASS_REGULAR_EXPRESSION "RESULT: PASS"
        FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL")

    add_executable(type_checker_eshkol_core_wiring_test
        tests/types/type_checker_eshkol_core_wiring_test.cpp
    )
    target_include_directories(type_checker_eshkol_core_wiring_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/inc
        ${ESHKOL_GENERATED_INCLUDE_DIR}
    )
    target_compile_features(type_checker_eshkol_core_wiring_test PRIVATE cxx_std_20)
    if(LLVM_LIBRARY_DIRS)
        target_link_directories(type_checker_eshkol_core_wiring_test PRIVATE ${LLVM_LIBRARY_DIRS})
    endif()
    target_link_libraries(type_checker_eshkol_core_wiring_test PRIVATE eshkol-static ${ESHKOL_EXTRA_LINK_LIBS} ${LLVM_LIBS_LIST} ${LLVM_SYSTEM_LIBS_LIST})
    eshkol_apply_common_compile_settings(type_checker_eshkol_core_wiring_test)
    add_test(NAME type_checker_eshkol_core_wiring_test COMMAND type_checker_eshkol_core_wiring_test)
    set_tests_properties(type_checker_eshkol_core_wiring_test PROPERTIES
        PASS_REGULAR_EXPRESSION "RESULT: PASS"
        FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL")

    if(TARGET eshkol-run)
        add_test(NAME cli_eski_interop_test
            COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/cli_eski_interop_test.sh"
                    "$<TARGET_FILE:eshkol-run>"
                    "${CMAKE_CURRENT_SOURCE_DIR}")
        set_tests_properties(cli_eski_interop_test PROPERTIES
            TIMEOUT 120
            PASS_REGULAR_EXPRESSION "RESULT: PASS"
            FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL")
    endif()
endif()

# ===== ADR-0000 Stage 1: frontend node-identity substrate =====
if(ESHKOL_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/frontend/node_identity_test.cpp")
    add_executable(node_identity_test tests/frontend/node_identity_test.cpp)
    target_compile_features(node_identity_test PRIVATE cxx_std_20)
    target_include_directories(node_identity_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    eshkol_target_llvm_includes(node_identity_test)
    if(LLVM_LIBRARY_DIRS)
        target_link_directories(node_identity_test PRIVATE ${LLVM_LIBRARY_DIRS})
    endif()
    target_link_libraries(node_identity_test PRIVATE eshkol-static ${ESHKOL_EXTRA_LINK_LIBS} ${LLVM_LIBS_LIST} ${LLVM_SYSTEM_LIBS_LIST})
    add_test(NAME node_identity_test COMMAND node_identity_test)
    set_tests_properties(node_identity_test PROPERTIES
        PASS_REGULAR_EXPRESSION "PASS: node identity substrate")
endif()

# ADR-0042: the core term language of dependent types.
if(ESHKOL_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/types/type_term_test.cpp")
    add_executable(type_term_test tests/types/type_term_test.cpp)
    target_compile_features(type_term_test PRIVATE cxx_std_20)
    target_include_directories(type_term_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    eshkol_target_llvm_includes(type_term_test)
    if(LLVM_LIBRARY_DIRS)
        target_link_directories(type_term_test PRIVATE ${LLVM_LIBRARY_DIRS})
    endif()
    target_link_libraries(type_term_test PRIVATE eshkol-static ${ESHKOL_EXTRA_LINK_LIBS} ${LLVM_LIBS_LIST} ${LLVM_SYSTEM_LIBS_LIST})
    add_test(NAME type_term_test COMMAND type_term_test)
    set_tests_properties(type_term_test PROPERTIES
        PASS_REGULAR_EXPRESSION "PASS: dependent type terms")
endif()

# ADR-0042: the dependent-type and bidirectional-checking corpus of the type
# system suite -- every positive fixture compiles and every negative fixture
# is refused with its diagnostic.
if(ESHKOL_BUILD_TESTS)
    add_test(NAME typesystem_dependent_corpus
             COMMAND ${CMAKE_COMMAND} -E env BUILD_DIR=${CMAKE_CURRENT_BINARY_DIR}
                     ESHKOL_TYPESYSTEM_GLOB=tests/typesystem/dep_*.esk:tests/typesystem/bidir_*.esk
                     bash ${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_typesystem_tests.sh
             WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
    set_tests_properties(typesystem_dependent_corpus PROPERTIES TIMEOUT 900)
endif()

# ADR-0021: the one owner of AST string payloads.
if(ESHKOL_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/frontend/ast_strings_test.cpp")
    add_executable(ast_strings_test tests/frontend/ast_strings_test.cpp)
    target_compile_features(ast_strings_test PRIVATE cxx_std_20)
    target_include_directories(ast_strings_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    eshkol_target_llvm_includes(ast_strings_test)
    if(LLVM_LIBRARY_DIRS)
        target_link_directories(ast_strings_test PRIVATE ${LLVM_LIBRARY_DIRS})
    endif()
    target_link_libraries(ast_strings_test PRIVATE eshkol-static ${ESHKOL_EXTRA_LINK_LIBS} ${LLVM_LIBS_LIST} ${LLVM_SYSTEM_LIBS_LIST})
    add_test(NAME ast_strings_test COMMAND ast_strings_test)
    set_tests_properties(ast_strings_test PROPERTIES
        PASS_REGULAR_EXPRESSION "PASS: AST string owner")
endif()

# ADR-0026: the one syntax-rules engine, compiled as plain C exactly as the
# bytecode VM compiles it, against hand-computed expansions.
if(ESHKOL_BUILD_TESTS)
    add_executable(syntax_rules_core_test tests/frontend/syntax_rules_core_test.c)
    set_target_properties(syntax_rules_core_test PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED ON)
    target_include_directories(syntax_rules_core_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    add_test(NAME syntax_rules_core_test COMMAND syntax_rules_core_test)
    set_tests_properties(syntax_rules_core_test PROPERTIES
        LABELS "macros;regression"
        PASS_REGULAR_EXPRESSION "syntax-rules core: PASS")
endif()

# ADR-0021: a recorded source path is never the absolute host path.
if(ESHKOL_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/frontend/source_paths_test.cpp")
    add_executable(source_paths_test tests/frontend/source_paths_test.cpp)
    target_compile_features(source_paths_test PRIVATE cxx_std_20)
    target_include_directories(source_paths_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    eshkol_target_llvm_includes(source_paths_test)
    if(LLVM_LIBRARY_DIRS)
        target_link_directories(source_paths_test PRIVATE ${LLVM_LIBRARY_DIRS})
    endif()
    target_link_libraries(source_paths_test PRIVATE eshkol-static ${ESHKOL_EXTRA_LINK_LIBS} ${LLVM_LIBS_LIST} ${LLVM_SYSTEM_LIBS_LIST})
    add_test(NAME source_paths_test COMMAND source_paths_test)
    set_tests_properties(source_paths_test PROPERTIES
        PASS_REGULAR_EXPRESSION "PASS: source path normalization"
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
endif()

if(ESHKOL_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/frontend/semantic_identity_test.cpp")
    add_executable(semantic_identity_test tests/frontend/semantic_identity_test.cpp)
    target_compile_features(semantic_identity_test PRIVATE cxx_std_20)
    target_include_directories(semantic_identity_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    eshkol_target_llvm_includes(semantic_identity_test)
    if(LLVM_LIBRARY_DIRS)
        target_link_directories(semantic_identity_test PRIVATE ${LLVM_LIBRARY_DIRS})
    endif()
    target_link_libraries(semantic_identity_test PRIVATE eshkol-static ${ESHKOL_EXTRA_LINK_LIBS} ${LLVM_LIBS_LIST} ${LLVM_SYSTEM_LIBS_LIST})
    add_test(NAME semantic_identity_test COMMAND semantic_identity_test)
    set_tests_properties(semantic_identity_test PROPERTIES
        PASS_REGULAR_EXPRESSION "PASS: semantic identity and Diagnostic v1")
endif()

if(ESHKOL_BUILD_TESTS AND TARGET eshkol-workspace AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/frontend/workspace_resolver_test.cpp")
    add_executable(workspace_resolver_test
        tests/frontend/workspace_resolver_test.cpp)
    target_compile_features(workspace_resolver_test PRIVATE cxx_std_20)
    target_include_directories(workspace_resolver_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    target_link_libraries(workspace_resolver_test PRIVATE eshkol-workspace)
    add_test(NAME workspace_resolver_test
             COMMAND workspace_resolver_test
                     "${CMAKE_CURRENT_SOURCE_DIR}/tests/modules/visibility_test.esk")
endif()

if(ESHKOL_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/model_io_test.cpp")
    add_executable(model_io_test tests/core/model_io_test.cpp)
    target_compile_features(model_io_test PRIVATE cxx_std_20)
    target_include_directories(model_io_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    eshkol_target_llvm_includes(model_io_test)
    if(LLVM_LIBRARY_DIRS)
        target_link_directories(model_io_test PRIVATE ${LLVM_LIBRARY_DIRS})
    endif()
    target_link_libraries(model_io_test PRIVATE eshkol-static ${ESHKOL_EXTRA_LINK_LIBS} ${LLVM_LIBS_LIST} ${LLVM_SYSTEM_LIBS_LIST})
    add_test(NAME model_io_test COMMAND model_io_test)
endif()

if(ESHKOL_BUILD_TESTS AND APPLE)
    add_executable(keychain_native_mock_test
        lib/core/keychain_native.c
        tests/core/keychain_native_mock_test.c)
    target_include_directories(keychain_native_mock_test PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/lib/core")
    target_link_libraries(keychain_native_mock_test PRIVATE
        "-framework CoreFoundation")
    add_test(NAME keychain_native_mock_test COMMAND keychain_native_mock_test)
endif()

if(ESHKOL_BUILD_TESTS AND NOT WIN32 AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/backend/vm_model_io_fail_closed_test.c")
    add_executable(vm_model_io_fail_closed_test
        tests/backend/vm_model_io_fail_closed_test.c)
    target_include_directories(vm_model_io_fail_closed_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/inc
        ${CMAKE_CURRENT_BINARY_DIR}/generated)
    eshkol_apply_vm_limit_definitions(vm_model_io_fail_closed_test)
    if(LLVM_LIBRARY_DIRS)
        target_link_directories(vm_model_io_fail_closed_test PRIVATE ${LLVM_LIBRARY_DIRS})
    endif()
    target_link_libraries(vm_model_io_fail_closed_test PRIVATE
        eshkol-static
        ${ESHKOL_EXTRA_LINK_LIBS}
        ${LLVM_LIBS_LIST}
        ${LLVM_SYSTEM_LIBS_LIST})
    add_test(NAME vm_model_io_fail_closed_test COMMAND vm_model_io_fail_closed_test)
    set_tests_properties(vm_model_io_fail_closed_test PROPERTIES
        PASS_REGULAR_EXPRESSION "PASS: VM ESKM fail-closed preflight")
endif()

if(ESHKOL_BUILD_TESTS AND NOT WIN32 AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/stress/stress_time_portability_test.sh")
    add_test(
        NAME stress_time_portability
        COMMAND bash
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/stress/stress_time_portability_test.sh"
                "${CMAKE_CURRENT_SOURCE_DIR}/scripts/lib/guarded_exec.pl"
                "${CMAKE_CURRENT_BINARY_DIR}/stress-time-portability-scratch"
    )
    set_tests_properties(stress_time_portability PROPERTIES
        TIMEOUT 30
        PASS_REGULAR_EXPRESSION "PASS: stress time portability and failure preservation"
        FAIL_REGULAR_EXPRESSION "FAIL:")
endif()

if(ESHKOL_BUILD_TESTS AND NOT WIN32 AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/payload_validation_test.sh" AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/v1_3_edge_cases/payload_validation_test.esk")
    add_test(
        NAME payload_validation_engine_parity
        COMMAND bash
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/payload_validation_test.sh"
                $<TARGET_FILE:eshkol-run>
                $<TARGET_FILE:eshkol-vm-standalone-test>
    )
    set_tests_properties(payload_validation_engine_parity
        PROPERTIES
            TIMEOUT 300
            PASS_REGULAR_EXPRESSION "PASS: payload_validation_test"
            FAIL_REGULAR_EXPRESSION "FAIL:")
endif()

if(ESHKOL_BUILD_TESTS)
    add_executable(eval_datum_graph tests/core/eval_datum_graph.cpp)
    target_compile_features(eval_datum_graph PRIVATE cxx_std_17)
    target_include_directories(eval_datum_graph PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    target_link_libraries(eval_datum_graph PRIVATE eshkol-runtime)
    add_test(NAME eval_datum_graph COMMAND eval_datum_graph)

    add_executable(ffi_tensor_shape_roundtrip_test tests/ffi/tensor_shape_roundtrip.cpp)
    target_compile_features(ffi_tensor_shape_roundtrip_test PRIVATE cxx_std_20)
    target_include_directories(ffi_tensor_shape_roundtrip_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    if(LLVM_LIBRARY_DIRS)
        target_link_directories(ffi_tensor_shape_roundtrip_test PRIVATE ${LLVM_LIBRARY_DIRS})
    endif()
    target_link_libraries(ffi_tensor_shape_roundtrip_test PRIVATE
        eshkol-static ${ESHKOL_EXTRA_LINK_LIBS} ${LLVM_LIBS_LIST} ${LLVM_SYSTEM_LIBS_LIST})
    add_test(NAME ffi_tensor_shape_roundtrip_test COMMAND ffi_tensor_shape_roundtrip_test)
endif()

if(ESHKOL_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/tensor_validation_test.cpp")
    add_executable(tensor_validation_test tests/core/tensor_validation_test.cpp)
    target_compile_features(tensor_validation_test PRIVATE cxx_std_17)
    target_include_directories(tensor_validation_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    target_link_libraries(tensor_validation_test PRIVATE eshkol-runtime)
    add_test(NAME tensor_validation_test COMMAND tensor_validation_test)
endif()

if(ESHKOL_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/gpu/ozaki_scheme_test.cpp")
    add_executable(ozaki_scheme_test
        tests/gpu/ozaki_scheme_test.cpp
        lib/backend/gpu/ozaki_scheme.c)
    target_compile_features(ozaki_scheme_test PRIVATE c_std_11 cxx_std_17)
    target_include_directories(ozaki_scheme_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    if(UNIX AND NOT APPLE)
        target_link_libraries(ozaki_scheme_test PRIVATE m)
    endif()
    add_test(NAME ozaki_scheme_test COMMAND ozaki_scheme_test)
    set_tests_properties(ozaki_scheme_test PROPERTIES LABELS "gpu;ozaki;numerics" TIMEOUT 60)
endif()

if(ESHKOL_BUILD_TESTS AND TARGET eshkol-runtime AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/string_to_list_runtime_test.cpp")
    add_executable(string_to_list_runtime_test
        tests/core/string_to_list_runtime_test.cpp)
    target_compile_features(string_to_list_runtime_test PRIVATE cxx_std_17)
    target_include_directories(string_to_list_runtime_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    target_link_libraries(string_to_list_runtime_test PRIVATE eshkol-runtime)
    add_test(NAME string_to_list_runtime_test COMMAND string_to_list_runtime_test)
    set_tests_properties(string_to_list_runtime_test PROPERTIES TIMEOUT 30)
endif()

if(ESHKOL_BUILD_TESTS AND TARGET eshkol-runtime AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/unicode_casefold_test.cpp")
    add_executable(unicode_casefold_test tests/core/unicode_casefold_test.cpp)
    target_compile_features(unicode_casefold_test PRIVATE cxx_std_17)
    target_include_directories(unicode_casefold_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    target_link_libraries(unicode_casefold_test PRIVATE eshkol-runtime)
    add_test(NAME unicode_casefold_test COMMAND unicode_casefold_test)
    set_tests_properties(unicode_casefold_test PROPERTIES TIMEOUT 30)
endif()

if(ESHKOL_BUILD_TESTS AND TARGET eshkol-runtime AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/logic/ce0_substrate_scale_and_bethe_test.cpp")
    add_executable(ce0_substrate_scale_and_bethe_test
        tests/logic/ce0_substrate_scale_and_bethe_test.cpp)
    target_compile_features(ce0_substrate_scale_and_bethe_test PRIVATE cxx_std_17)
    target_include_directories(ce0_substrate_scale_and_bethe_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    target_link_libraries(ce0_substrate_scale_and_bethe_test PRIVATE eshkol-runtime)
    add_test(NAME ce0_substrate_scale_and_bethe_test COMMAND ce0_substrate_scale_and_bethe_test)
    set_tests_properties(ce0_substrate_scale_and_bethe_test PROPERTIES TIMEOUT 60)
endif()

if(ESHKOL_BUILD_TESTS AND TARGET eshkol-runtime AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/logic/ce1_logic_cdcl_slg_test.cpp")
    add_executable(ce1_logic_cdcl_slg_test
        tests/logic/ce1_logic_cdcl_slg_test.cpp)
    target_compile_features(ce1_logic_cdcl_slg_test PRIVATE cxx_std_17)
    target_include_directories(ce1_logic_cdcl_slg_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    target_link_libraries(ce1_logic_cdcl_slg_test PRIVATE eshkol-runtime)
    add_test(NAME ce1_logic_cdcl_slg_test COMMAND ce1_logic_cdcl_slg_test)
    set_tests_properties(ce1_logic_cdcl_slg_test PROPERTIES TIMEOUT 60)
endif()

if(ESHKOL_BUILD_TESTS AND TARGET eshkol-runtime AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/logic/ce2_forney_fg_causal_test.cpp")
    add_executable(ce2_forney_fg_causal_test
        tests/logic/ce2_forney_fg_causal_test.cpp)
    target_compile_features(ce2_forney_fg_causal_test PRIVATE cxx_std_17)
    target_include_directories(ce2_forney_fg_causal_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    target_link_libraries(ce2_forney_fg_causal_test PRIVATE eshkol-runtime)
    add_test(NAME ce2_forney_fg_causal_test COMMAND ce2_forney_fg_causal_test)
    set_tests_properties(ce2_forney_fg_causal_test PROPERTIES TIMEOUT 60)
endif()

if(ESHKOL_BUILD_TESTS AND TARGET eshkol-runtime AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/logic/ce3_asp_egglog_persist_test.cpp")
    add_executable(ce3_asp_egglog_persist_test
        tests/logic/ce3_asp_egglog_persist_test.cpp)
    target_compile_features(ce3_asp_egglog_persist_test PRIVATE cxx_std_17)
    target_include_directories(ce3_asp_egglog_persist_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    target_link_libraries(ce3_asp_egglog_persist_test PRIVATE eshkol-runtime)
    add_test(NAME ce3_asp_egglog_persist_test COMMAND ce3_asp_egglog_persist_test)
    set_tests_properties(ce3_asp_egglog_persist_test PROPERTIES TIMEOUT 60)
endif()

if(ESHKOL_BUILD_TESTS AND TARGET eshkol-runtime AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/logic/ce4_5_vsa_sheaf_gflownet_test.cpp")
    add_executable(ce4_5_vsa_sheaf_gflownet_test
        tests/logic/ce4_5_vsa_sheaf_gflownet_test.cpp)
    target_compile_features(ce4_5_vsa_sheaf_gflownet_test PRIVATE cxx_std_17)
    target_include_directories(ce4_5_vsa_sheaf_gflownet_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    target_link_libraries(ce4_5_vsa_sheaf_gflownet_test PRIVATE eshkol-runtime)
    add_test(NAME ce4_5_vsa_sheaf_gflownet_test COMMAND ce4_5_vsa_sheaf_gflownet_test)
    set_tests_properties(ce4_5_vsa_sheaf_gflownet_test PROPERTIES TIMEOUT 60)
endif()

if(ESHKOL_BUILD_TESTS AND TARGET eshkol-runtime AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/logic/ce7_resident_hep_wfr_test.cpp")
    add_executable(ce7_resident_hep_wfr_test
        tests/logic/ce7_resident_hep_wfr_test.cpp)
    target_compile_features(ce7_resident_hep_wfr_test PRIVATE cxx_std_17)
    target_include_directories(ce7_resident_hep_wfr_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    target_link_libraries(ce7_resident_hep_wfr_test PRIVATE eshkol-runtime)
    add_test(NAME ce7_resident_hep_wfr_test COMMAND ce7_resident_hep_wfr_test)
    set_tests_properties(ce7_resident_hep_wfr_test PROPERTIES TIMEOUT 120)
endif()

if(ESHKOL_BUILD_TESTS AND TARGET eshkol-runtime AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/logic/ce8_staged_dbsp_taylor_test.cpp")
    add_executable(ce8_staged_dbsp_taylor_test
        tests/logic/ce8_staged_dbsp_taylor_test.cpp)
    target_compile_features(ce8_staged_dbsp_taylor_test PRIVATE cxx_std_17)
    target_include_directories(ce8_staged_dbsp_taylor_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    target_link_libraries(ce8_staged_dbsp_taylor_test PRIVATE eshkol-runtime)
    add_test(NAME ce8_staged_dbsp_taylor_test COMMAND ce8_staged_dbsp_taylor_test)
    set_tests_properties(ce8_staged_dbsp_taylor_test PROPERTIES TIMEOUT 120)
endif()

if(ESHKOL_BUILD_TESTS AND TARGET eshkol-runtime AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/logic/ce9_pcc_ivm_capsule_test.cpp")
    add_executable(ce9_pcc_ivm_capsule_test
        tests/logic/ce9_pcc_ivm_capsule_test.cpp)
    target_compile_features(ce9_pcc_ivm_capsule_test PRIVATE cxx_std_17)
    target_include_directories(ce9_pcc_ivm_capsule_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    target_link_libraries(ce9_pcc_ivm_capsule_test PRIVATE eshkol-runtime)
    add_test(NAME ce9_pcc_ivm_capsule_test COMMAND ce9_pcc_ivm_capsule_test)
    set_tests_properties(ce9_pcc_ivm_capsule_test PROPERTIES TIMEOUT 120)
endif()

if(ESHKOL_BUILD_TESTS AND TARGET eshkol-runtime AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/logic/ce10_cls_stl_fenced_ckpt_test.cpp")
    add_executable(ce10_cls_stl_fenced_ckpt_test
        tests/logic/ce10_cls_stl_fenced_ckpt_test.cpp)
    target_compile_features(ce10_cls_stl_fenced_ckpt_test PRIVATE cxx_std_17)
    target_include_directories(ce10_cls_stl_fenced_ckpt_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    target_link_libraries(ce10_cls_stl_fenced_ckpt_test PRIVATE eshkol-runtime)
    add_test(NAME ce10_cls_stl_fenced_ckpt_test COMMAND ce10_cls_stl_fenced_ckpt_test)
    set_tests_properties(ce10_cls_stl_fenced_ckpt_test PROPERTIES TIMEOUT 120)
endif()

if(ESHKOL_BUILD_TESTS AND TARGET eshkol-runtime AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/logic/ce11_qtt_incremental_psi_test.cpp")
    add_executable(ce11_qtt_incremental_psi_test
        tests/logic/ce11_qtt_incremental_psi_test.cpp)
    target_compile_features(ce11_qtt_incremental_psi_test PRIVATE cxx_std_17)
    target_include_directories(ce11_qtt_incremental_psi_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    target_link_libraries(ce11_qtt_incremental_psi_test PRIVATE eshkol-runtime)
    add_test(NAME ce11_qtt_incremental_psi_test COMMAND ce11_qtt_incremental_psi_test)
    set_tests_properties(ce11_qtt_incremental_psi_test PROPERTIES TIMEOUT 120)
endif()

if(ESHKOL_BUILD_TESTS AND TARGET eshkol-runtime AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/logic/ce12_starlight_diff_zx_lean4_test.cpp")
    add_executable(ce12_starlight_diff_zx_lean4_test
        tests/logic/ce12_starlight_diff_zx_lean4_test.cpp)
    target_compile_features(ce12_starlight_diff_zx_lean4_test PRIVATE cxx_std_17)
    target_include_directories(ce12_starlight_diff_zx_lean4_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    target_link_libraries(ce12_starlight_diff_zx_lean4_test PRIVATE eshkol-runtime)
    add_test(NAME ce12_starlight_diff_zx_lean4_test COMMAND ce12_starlight_diff_zx_lean4_test)
    set_tests_properties(ce12_starlight_diff_zx_lean4_test PROPERTIES TIMEOUT 120)
endif()

if(ESHKOL_BUILD_TESTS AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/logic/ce12_solver_evidence_test.cpp")
    add_executable(ce12_solver_evidence_test
        tests/logic/ce12_solver_evidence_test.cpp
        lib/core/cdcl_sat.cpp
        lib/core/asp_solver.cpp
        lib/core/nars_truth.cpp)
    target_compile_features(ce12_solver_evidence_test PRIVATE cxx_std_17)
    target_compile_definitions(ce12_solver_evidence_test PRIVATE ESHKOL_CDCL_TEST_ALLOCATIONS)
    target_include_directories(ce12_solver_evidence_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    add_test(NAME ce12_solver_evidence_test COMMAND ce12_solver_evidence_test)
    set_tests_properties(ce12_solver_evidence_test PROPERTIES TIMEOUT 60)
endif()

if(ESHKOL_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/ad_tape_zero_gradients_test.cpp")
    add_executable(ad_tape_zero_gradients_test tests/core/ad_tape_zero_gradients_test.cpp)
    target_compile_features(ad_tape_zero_gradients_test PRIVATE cxx_std_20)
    target_include_directories(ad_tape_zero_gradients_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    eshkol_target_llvm_includes(ad_tape_zero_gradients_test)
    if(LLVM_LIBRARY_DIRS)
        target_link_directories(ad_tape_zero_gradients_test PRIVATE ${LLVM_LIBRARY_DIRS})
    endif()
    target_link_libraries(ad_tape_zero_gradients_test PRIVATE eshkol-static ${ESHKOL_EXTRA_LINK_LIBS} ${LLVM_LIBS_LIST} ${LLVM_SYSTEM_LIBS_LIST})
    add_test(NAME ad_tape_zero_gradients_test COMMAND ad_tape_zero_gradients_test)
    set_tests_properties(ad_tape_zero_gradients_test PROPERTIES
        PASS_REGULAR_EXPRESSION "PASS: tape zeroes scalar and tensor gradients")
    endif()

if(ESHKOL_BUILD_TESTS AND UNIX AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/atomic_checkpoint_file_test.cpp")
    find_package(Threads REQUIRED)
    add_executable(atomic_checkpoint_file_test
        tests/core/atomic_checkpoint_file_test.cpp
        lib/core/model_io_atomic.c)
    target_compile_features(atomic_checkpoint_file_test PRIVATE cxx_std_20)
    target_compile_definitions(atomic_checkpoint_file_test PRIVATE
        ESHKOL_MODEL_IO_TEST_HOOKS=1)
    if(ESHKOL_HAVE_MKOSTEMP)
        target_compile_definitions(atomic_checkpoint_file_test PRIVATE
            ESHKOL_HAVE_MKOSTEMP=1)
    endif()
    target_link_libraries(atomic_checkpoint_file_test PRIVATE Threads::Threads)
    add_test(NAME atomic_checkpoint_file_test COMMAND atomic_checkpoint_file_test)

    add_test(
        NAME model_io_production_archive_test
        COMMAND bash
                "${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_model_io_production_archives.sh"
                "$<TARGET_FILE:eshkol-runtime>"
                "$<TARGET_FILE:eshkol-static>")
endif()
if(ESHKOL_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/backend/tensorcore_adapter_test.cpp")
    add_executable(tensorcore_adapter_test tests/backend/tensorcore_adapter_test.cpp)
    target_compile_features(tensorcore_adapter_test PRIVATE cxx_std_20)
    target_link_libraries(tensorcore_adapter_test PRIVATE eshkol-runtime)
    add_test(NAME tensorcore_adapter_test COMMAND tensorcore_adapter_test)
    set_tests_properties(tensorcore_adapter_test PROPERTIES
        PASS_REGULAR_EXPRESSION "PASS: TensorCore adapter")
endif()

if(ESHKOL_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/backend/tensorcore_codegen_test.cpp")
    add_executable(tensorcore_codegen_test tests/backend/tensorcore_codegen_test.cpp)
    target_compile_features(tensorcore_codegen_test PRIVATE cxx_std_20)
    target_compile_definitions(tensorcore_codegen_test PRIVATE ESHKOL_LLVM_BACKEND_ENABLED)
    eshkol_target_llvm_includes(tensorcore_codegen_test)
    if(LLVM_LIBRARY_DIRS)
        target_link_directories(tensorcore_codegen_test PRIVATE ${LLVM_LIBRARY_DIRS})
    endif()
    target_link_libraries(tensorcore_codegen_test PRIVATE
        eshkol-static ${LLVM_LIBS_LIST} ${LLVM_SYSTEM_LIBS_LIST})
    add_test(NAME tensorcore_codegen_test COMMAND tensorcore_codegen_test)
    set_tests_properties(tensorcore_codegen_test PROPERTIES
        PASS_REGULAR_EXPRESSION "PASS: TensorCore canonical codegen")
endif()

if(ESHKOL_BUILD_TESTS)
    add_executable(ir_builder_continuation_test tests/backend/ir_builder_continuation_test.cpp)
    target_compile_features(ir_builder_continuation_test PRIVATE cxx_std_20)
    target_include_directories(ir_builder_continuation_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/inc")
    eshkol_target_llvm_includes(ir_builder_continuation_test)
    if(LLVM_LIBRARY_DIRS)
        target_link_directories(ir_builder_continuation_test PRIVATE ${LLVM_LIBRARY_DIRS})
    endif()
    target_link_libraries(ir_builder_continuation_test PRIVATE ${LLVM_LIBS_LIST} ${LLVM_SYSTEM_LIBS_LIST})
    add_test(NAME ir_builder_continuation COMMAND ir_builder_continuation_test)
endif()

# The block boundary after a no-return emission: continueAfterNoReturn() seats
# the builder on a fresh predecessor-less block, and blocksPastUnreachable()
# names every block an emitter left with instructions behind `unreachable`.
if(ESHKOL_BUILD_TESTS)
    add_executable(noreturn_blocks_test tests/backend/noreturn_blocks_test.cpp)
    target_compile_features(noreturn_blocks_test PRIVATE cxx_std_20)
    target_include_directories(noreturn_blocks_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/inc")
    eshkol_target_llvm_includes(noreturn_blocks_test)
    if(LLVM_LIBRARY_DIRS)
        target_link_directories(noreturn_blocks_test PRIVATE ${LLVM_LIBRARY_DIRS})
    endif()
    target_link_libraries(noreturn_blocks_test PRIVATE ${LLVM_LIBS_LIST} ${LLVM_SYSTEM_LIBS_LIST})
    add_test(NAME noreturn_blocks COMMAND noreturn_blocks_test)
    set_tests_properties(noreturn_blocks PROPERTIES
        PASS_REGULAR_EXPRESSION "PASS: no-return block continuation"
        FAIL_REGULAR_EXPRESSION "FAIL:")
endif()

if(ESHKOL_BUILD_TESTS AND ESHKOL_TENSORCORE_ENABLED AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/backend/tensorcore_compatibility_test.cpp")
    add_executable(tensorcore_compatibility_test
        tests/backend/tensorcore_compatibility_test.cpp)
    target_compile_features(tensorcore_compatibility_test PRIVATE cxx_std_20)
    target_link_libraries(tensorcore_compatibility_test PRIVATE eshkol-runtime)
    add_test(NAME tensorcore_compatibility_test COMMAND tensorcore_compatibility_test)
    set_tests_properties(tensorcore_compatibility_test PROPERTIES
        PASS_REGULAR_EXPRESSION "PASS: TensorCore compatibility-window parity")
endif()

if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/backend/tensorcore_language_smoke.esk")
    add_test(NAME tensorcore_language_aot_smoke
        COMMAND $<TARGET_FILE:eshkol-run> -r
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/backend/tensorcore_language_smoke.esk")
    set_tests_properties(tensorcore_language_aot_smoke PROPERTIES
        ENVIRONMENT
            "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_JIT_CACHE_DIR=${CMAKE_CURRENT_BINARY_DIR}/tensorcore-jit-cache"
        FAIL_REGULAR_EXPRESSION "ERROR:|LLVM module verification failed|fatal signal")
    if(ESHKOL_TENSORCORE_ENABLED)
        set_tests_properties(tensorcore_language_aot_smoke PROPERTIES
            PASS_REGULAR_EXPRESSION "#t")
    else()
        set_tests_properties(tensorcore_language_aot_smoke PROPERTIES
            PASS_REGULAR_EXPRESSION "#f")
    endif()
endif()

# Navier-Stokes residual mechanization examples.
#
# scripts/run_examples_tests.sh discovers examples/*.esk and is a compile-and-run
# smoke gate: it fails a program that crashes, not one that prints a failing
# verdict. The programs registered below exit nonzero on any failed check, and the CTest
# entries below additionally pin the verdict line, in JIT (-r) and AOT, so a
# regression in the AD surface they exercise cannot pass silently. The test
# names are the criterion ids used by the mechanization design document.
if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run)
    set(ESHKOL_NS_EXAMPLES
        ns_viscosity_scaling_exact       mathematics_navier_stokes_viscosity_scaling
        ns_similarity_exponents_solved   mathematics_navier_stokes_similarity_scales
        ns_leading_profile_balance       mathematics_navier_stokes_first_principles
        ns_covariance_two_family_solve   mathematics_navier_stokes_pulse_stress
        ns_five_moment_vandermonde       mathematics_navier_stokes_mean_corrections
        ns_residual_exponent_ladder      mathematics_navier_stokes_residual_ladder
        ns_localization_smooth_extension mathematics_navier_stokes_localization
        ns_energy_dissipation_bounds     mathematics_navier_stokes_localization
        ns_torus_corollary_scaling       mathematics_navier_stokes_localization
        ns_cone_condition_equivalence    mathematics_navier_stokes_stress_cone
        ns_residual_order_n_vanishes     mathematics_navier_stokes_residual_order_n
        ns_heat_exterior_exact           mathematics_navier_stokes_heat_exterior
        ns_oscillatory_zero_mode         mathematics_navier_stokes_oscillatory_realization
        ns_pulse_growth_crossover        mathematics_navier_stokes_pulse_growth)
    list(LENGTH ESHKOL_NS_EXAMPLES _ns_len)
    math(EXPR _ns_last "${_ns_len} - 1")
    foreach(_ns_i RANGE 0 ${_ns_last} 2)
        math(EXPR _ns_j "${_ns_i} + 1")
        list(GET ESHKOL_NS_EXAMPLES ${_ns_i} _ns_name)
        list(GET ESHKOL_NS_EXAMPLES ${_ns_j} _ns_file)
        set(_ns_src "${CMAKE_CURRENT_SOURCE_DIR}/examples/${_ns_file}.esk")
        if(EXISTS "${_ns_src}")
            add_test(NAME ${_ns_name}_jit
                COMMAND $<TARGET_FILE:eshkol-run> -r "${_ns_src}")
            set_tests_properties(${_ns_name}_jit PROPERTIES
                TIMEOUT 180
                ENVIRONMENT "ESHKOL_JIT_CACHE_DIR=${CMAKE_CURRENT_BINARY_DIR}/ns-jit-cache"
                PASS_REGULAR_EXPRESSION "RESULT: ALL PASS"
                FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAILURES DETECTED|LLVM module verification failed|fatal signal")
            add_test(NAME ${_ns_name}_aot
                COMMAND sh -c
                    "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/${_ns_name}_aot' '${_ns_src}' && '${CMAKE_CURRENT_BINARY_DIR}/${_ns_name}_aot'")
            set_tests_properties(${_ns_name}_aot PROPERTIES
                TIMEOUT 240
                ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib"
                PASS_REGULAR_EXPRESSION "RESULT: ALL PASS"
                FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAILURES DETECTED|LLVM module verification failed|fatal signal")
        endif()
    endforeach()
endif()

# Shape-bound regressions use public language calls through both native front doors.
if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/features/tensor_shape_bounds_test.esk")
    set(_tensor_shape_bounds_source
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/features/tensor_shape_bounds_test.esk")
    add_test(NAME tensor_shape_bounds_jit
        COMMAND $<TARGET_FILE:eshkol-run> -r "${_tensor_shape_bounds_source}")
    set_tests_properties(tensor_shape_bounds_jit PROPERTIES
        TIMEOUT 180
        ENVIRONMENT "ESHKOL_JIT_CACHE_DIR=${CMAKE_CURRENT_BINARY_DIR}/tensor-shape-bounds-jit-cache"
        PASS_REGULAR_EXPRESSION "RESULT: PASS"
        FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|LLVM module verification failed|fatal signal")
    add_test(NAME tensor_shape_bounds_aot COMMAND ${CMAKE_COMMAND}
        "-DESHKOL_RUN=$<TARGET_FILE:eshkol-run>"
        "-DESHKOL_SOURCE=${_tensor_shape_bounds_source}"
        "-DESHKOL_BINARY=${CMAKE_CURRENT_BINARY_DIR}/tensor_shape_bounds_aot${CMAKE_EXECUTABLE_SUFFIX}"
        "-DESHKOL_LINK_DIR=${CMAKE_CURRENT_BINARY_DIR}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_stdlib_aot.cmake")
    set_tests_properties(tensor_shape_bounds_aot PROPERTIES
        TIMEOUT 240
        ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib"
        PASS_REGULAR_EXPRESSION "RESULT: PASS"
        FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|LLVM module verification failed|fatal signal")
endif()

# Independent exact closed-form oracle and strict-boundary example coverage.
if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run)
    set(_certified_linear_example "${CMAKE_CURRENT_SOURCE_DIR}/examples/mathematics_certified_linear_solve.esk")
    add_test(NAME certified_linear_solve_example_jit COMMAND $<TARGET_FILE:eshkol-run> -r
        "${_certified_linear_example}" "-L${CMAKE_CURRENT_BINARY_DIR}")
    add_test(NAME certified_linear_solve_example_aot COMMAND ${CMAKE_COMMAND}
        "-DESHKOL_RUN=$<TARGET_FILE:eshkol-run>"
        "-DESHKOL_SOURCE=${_certified_linear_example}"
        "-DESHKOL_BINARY=${CMAKE_CURRENT_BINARY_DIR}/certified_linear_solve_example_aot${CMAKE_EXECUTABLE_SUFFIX}"
        "-DESHKOL_LINK_DIR=${CMAKE_CURRENT_BINARY_DIR}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_stdlib_aot.cmake")
    set(_certified_linear_example_tests certified_linear_solve_example_jit certified_linear_solve_example_aot)
    if(TARGET eshkol-vm-standalone-test)
        add_test(NAME vm_mathematics_certified_linear_solve COMMAND ${CMAKE_COMMAND}
            "-DESHKOL_RUN=$<TARGET_FILE:eshkol-run>"
            "-DESHKOL_VM=$<TARGET_FILE:eshkol-vm-standalone-test>"
            "-DESHKOL_SOURCE=${_certified_linear_example}"
            "-DESHKOL_BINARY=${CMAKE_CURRENT_BINARY_DIR}/mathematics_certified_linear_solve.eskb"
            "-DESHKOL_LINK_DIR=${CMAKE_CURRENT_BINARY_DIR}"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_stdlib_aot.cmake")
        list(APPEND _certified_linear_example_tests vm_mathematics_certified_linear_solve)
    endif()
    set_tests_properties(${_certified_linear_example_tests} PROPERTIES TIMEOUT 900
        LABELS "examples;certified;parity"
        ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_JIT_CACHE=0"
        PASS_REGULAR_EXPRESSION "RESULT: PASS"
        FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|LLVM module verification failed|fatal signal")
endif()

# Scoped sblc-cost-sensitivities consumer.
include("${CMAKE_CURRENT_SOURCE_DIR}/repro/sblc-cost-sensitivities/CTest.cmake")

# Shared exact cyclotomic arithmetic; the two consumers remain gated below.
if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run)
    add_test(NAME cyclotomic_jit
        COMMAND $<TARGET_FILE:eshkol-run> -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/cyclotomic_test.esk")
    add_test(NAME cyclotomic_aot
        COMMAND sh -c
            "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/cyclotomic_aot' '${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/cyclotomic_test.esk' && '${CMAKE_CURRENT_BINARY_DIR}/cyclotomic_aot'")
    set_tests_properties(cyclotomic_jit cyclotomic_aot PROPERTIES
        TIMEOUT 240
        ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_JIT_CACHE=0"
        PASS_REGULAR_EXPRESSION "PASS: cyclotomic_test"
        FAIL_REGULAR_EXPRESSION "FAIL:|error:|Unhandled exception|LLVM module verification failed|fatal signal")
endif()

# Scoped hawkes-forecast consumer.
include("${CMAKE_CURRENT_SOURCE_DIR}/repro/hawkes-forecast/CTest.cmake")

# core.sheaf: finite sites, sieves, presheaves, gluing, sheafification and
# cohomology (ADR-0033), with core.integer_linalg. The suite cross-checks
# against core.exact_linalg and between independent cohomology paths; the
# finite-site and finite-space sheaf examples below consume the library.
if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run)
    add_test(NAME sheaf_jit
        COMMAND $<TARGET_FILE:eshkol-run> -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/sheaf_test.esk")
    add_test(NAME sheaf_aot COMMAND ${CMAKE_COMMAND}
        "-DESHKOL_RUN=$<TARGET_FILE:eshkol-run>"
        "-DESHKOL_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/sheaf_test.esk"
        "-DESHKOL_BINARY=${CMAKE_CURRENT_BINARY_DIR}/sheaf_aot${CMAKE_EXECUTABLE_SUFFIX}"
        "-DESHKOL_LINK_DIR=${CMAKE_CURRENT_BINARY_DIR}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_stdlib_aot.cmake")
    set_tests_properties(sheaf_jit sheaf_aot PROPERTIES
        TIMEOUT 600
        ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_JIT_CACHE=0"
        PASS_REGULAR_EXPRESSION "PASS: sheaf_test"
        FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|error:|Unhandled exception|LLVM module verification failed|fatal signal")
endif()

# core.effective (ADR-0038): reductions and the perturbation lemma, discrete
# vector fields, Eilenberg-Zilber, twisted products, classifying spaces and
# K(pi, n) with effective homology (effective_test); homotopy groups of
# spheres through the Whitehead tower (effective_homotopy_test). Hypercovers
# and descent for 2-types and 3-types, stage S6.3 (effective_hypercover_test),
# run about 30 GB and are not CTest entries: scripts/run_effective_gate.sh
# invokes effective_hypercover_jit/aot directly, the same way it already runs
# the long-run effective_pi6_s3_test and effective_hypercover_3type_test.
if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run)
    foreach(_eff_suite effective_test effective_homotopy_test)
        string(REPLACE "_test" "" _eff_name ${_eff_suite})
        add_test(NAME ${_eff_name}_jit
            COMMAND $<TARGET_FILE:eshkol-run> -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/${_eff_suite}.esk")
        add_test(NAME ${_eff_name}_aot COMMAND ${CMAKE_COMMAND}
            "-DESHKOL_RUN=$<TARGET_FILE:eshkol-run>"
            "-DESHKOL_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/${_eff_suite}.esk"
            "-DESHKOL_BINARY=${CMAKE_CURRENT_BINARY_DIR}/${_eff_name}_aot${CMAKE_EXECUTABLE_SUFFIX}"
            "-DESHKOL_LINK_DIR=${CMAKE_CURRENT_BINARY_DIR}"
            "-DESHKOL_COMPILE_TIMEOUT=1500"
            "-DESHKOL_RUN_TIMEOUT=1500"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_stdlib_aot.cmake")
        set_tests_properties(${_eff_name}_jit ${_eff_name}_aot PROPERTIES
            TIMEOUT 3000
            ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_JIT_CACHE=0"
            PASS_REGULAR_EXPRESSION "PASS: ${_eff_suite}"
            FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|error:|Unhandled exception|LLVM module verification failed|fatal signal")
    endforeach()
endif()

# core.simplicial and core.homological (ADR-0037): simplicial sets, nerves,
# Kan complexes, mapping spaces; complexes over ring carriers, homology with
# torsion, cones, Ext/Tor, spectral sequences, cup and cup-i products,
# Steenrod squares, group cohomology. Each suite cross-checks against closed
# forms and independent computations.
if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run)
    foreach(_sh_suite simplicial_test homological_test)
        string(REPLACE "_test" "" _sh_name ${_sh_suite})
        add_test(NAME ${_sh_name}_jit
            COMMAND $<TARGET_FILE:eshkol-run> -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/${_sh_suite}.esk")
        add_test(NAME ${_sh_name}_aot COMMAND ${CMAKE_COMMAND}
            "-DESHKOL_RUN=$<TARGET_FILE:eshkol-run>"
            "-DESHKOL_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/${_sh_suite}.esk"
            "-DESHKOL_BINARY=${CMAKE_CURRENT_BINARY_DIR}/${_sh_name}_aot${CMAKE_EXECUTABLE_SUFFIX}"
            "-DESHKOL_LINK_DIR=${CMAKE_CURRENT_BINARY_DIR}"
            "-DESHKOL_COMPILE_TIMEOUT=1500"
            "-DESHKOL_RUN_TIMEOUT=900"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_stdlib_aot.cmake")
        set_tests_properties(${_sh_name}_jit ${_sh_name}_aot PROPERTIES
            TIMEOUT 2400
            ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_JIT_CACHE=0"
            PASS_REGULAR_EXPRESSION "PASS: ${_sh_suite}"
            FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|error:|Unhandled exception|LLVM module verification failed|fatal signal")
    endforeach()
endif()

# core.topos: the internal language of the topos of a finite site, with
# Kripke-Joyal forcing cross-checked against the Omega-valued interpretation,
# the Kripke and Beth reductions, soundness of intuitionistic higher-order
# logic, and the internally local structure sheaf of Spec(Z/n) (ADR-0035).
if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run)
    foreach(_topos_suite topos_test topos_corpus_test topos_corpus_sheaf_test topos_reductions_test topos_jtranslation_test topos_local_ring_test)
        add_test(NAME ${_topos_suite}_jit
            COMMAND $<TARGET_FILE:eshkol-run> -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/${_topos_suite}.esk")
        add_test(NAME ${_topos_suite}_aot COMMAND ${CMAKE_COMMAND}
            "-DESHKOL_RUN=$<TARGET_FILE:eshkol-run>"
            "-DESHKOL_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/${_topos_suite}.esk"
            "-DESHKOL_BINARY=${CMAKE_CURRENT_BINARY_DIR}/${_topos_suite}_aot${CMAKE_EXECUTABLE_SUFFIX}"
            "-DESHKOL_LINK_DIR=${CMAKE_CURRENT_BINARY_DIR}"
            "-DESHKOL_RUN_TIMEOUT=540"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_stdlib_aot.cmake")
        set_tests_properties(${_topos_suite}_jit ${_topos_suite}_aot PROPERTIES
            TIMEOUT 900
            ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_JIT_CACHE=0"
            PASS_REGULAR_EXPRESSION "PASS: ${_topos_suite}"
            FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|error:|Unhandled exception|LLVM module verification failed|fatal signal")
    endforeach()
endif()

# core.theory (ADR-0039): algebraic theories as data. The suite checks the
# laws exhaustively on finite models (every group of order <= 8, Z/n through
# core.ring, matrix rings, modules, lattices, Heyting and Boolean algebras),
# on seeded samples on infinite ones, the word problem of every catalogue
# theory against evaluation in finite models, and the Lawvere theory; the
# topos suite checks Omega_J(c) of core.topos toposes as Heyting algebras.
if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run)
    foreach(_theory_suite theory theory_topos)
        add_test(NAME ${_theory_suite}_jit
            COMMAND $<TARGET_FILE:eshkol-run> -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/${_theory_suite}_test.esk")
        add_test(NAME ${_theory_suite}_aot COMMAND ${CMAKE_COMMAND}
            "-DESHKOL_RUN=$<TARGET_FILE:eshkol-run>"
            "-DESHKOL_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/${_theory_suite}_test.esk"
            "-DESHKOL_BINARY=${CMAKE_CURRENT_BINARY_DIR}/${_theory_suite}_aot${CMAKE_EXECUTABLE_SUFFIX}"
            "-DESHKOL_LINK_DIR=${CMAKE_CURRENT_BINARY_DIR}"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_stdlib_aot.cmake")
        set_tests_properties(${_theory_suite}_jit ${_theory_suite}_aot PROPERTIES
            TIMEOUT 900
            ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_JIT_CACHE=0"
            PASS_REGULAR_EXPRESSION "PASS: ${_theory_suite}_test"
            FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|error:|Unhandled exception|LLVM module verification failed|fatal signal")
    endforeach()
endif()

# core.ring and core.multimodular (ADR-0034, library rung): the ring-law gate
# (exhaustive on small lawful carriers, seeded on infinite ones, refusals,
# coercion lattice, ring maps), the IEEE tier against its per-operation
# specification with a pinned digest of the binary64 results, and the
# multimodular determinant, solve and polynomial gcd against the exact paths.
if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run)
    foreach(_ring_suite ring ring_ieee multimodular)
        add_test(NAME ${_ring_suite}_jit
            COMMAND $<TARGET_FILE:eshkol-run> -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/${_ring_suite}_test.esk")
        add_test(NAME ${_ring_suite}_aot COMMAND ${CMAKE_COMMAND}
            "-DESHKOL_RUN=$<TARGET_FILE:eshkol-run>"
            "-DESHKOL_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/${_ring_suite}_test.esk"
            "-DESHKOL_BINARY=${CMAKE_CURRENT_BINARY_DIR}/${_ring_suite}_aot${CMAKE_EXECUTABLE_SUFFIX}"
            "-DESHKOL_LINK_DIR=${CMAKE_CURRENT_BINARY_DIR}"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_stdlib_aot.cmake")
        set_tests_properties(${_ring_suite}_jit ${_ring_suite}_aot PROPERTIES
            TIMEOUT 900
            ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_JIT_CACHE=0"
            PASS_REGULAR_EXPRESSION "PASS: ${_ring_suite}_test"
            FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|error:|Unhandled exception|LLVM module verification failed|fatal signal")
    endforeach()
endif()

# nLab conformance: claims quoted from nLab pages, each decided exactly on the
# libraries (core.sheaf, core.topos, core.ring, core.multimodular, core.category,
# core.simplicial, core.homological, core.integer_linalg). One PASS/FAIL line
# per claim; the page-by-page coverage is
# docs/reports/NLAB_CONFORMANCE.md and scripts/run_nlab_conformance.sh
# counts the claims.
if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run)
    foreach(_nlab_suite nlab_topos nlab_space nlab_ring nlab_category nlab_simplicial)
        add_test(NAME ${_nlab_suite}_jit
            COMMAND $<TARGET_FILE:eshkol-run> -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/nlab/${_nlab_suite}_test.esk")
        add_test(NAME ${_nlab_suite}_aot COMMAND ${CMAKE_COMMAND}
            "-DESHKOL_RUN=$<TARGET_FILE:eshkol-run>"
            "-DESHKOL_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/tests/nlab/${_nlab_suite}_test.esk"
            "-DESHKOL_BINARY=${CMAKE_CURRENT_BINARY_DIR}/${_nlab_suite}_aot${CMAKE_EXECUTABLE_SUFFIX}"
            "-DESHKOL_LINK_DIR=${CMAKE_CURRENT_BINARY_DIR}"
            "-DESHKOL_RUN_TIMEOUT=540"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_stdlib_aot.cmake")
        set_tests_properties(${_nlab_suite}_jit ${_nlab_suite}_aot PROPERTIES
            TIMEOUT 900
            ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_JIT_CACHE=0"
            PASS_REGULAR_EXPRESSION "PASS: ${_nlab_suite}_test"
            FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|error:|Unhandled exception|LLVM module verification failed|fatal signal")
    endforeach()
endif()

# core.category: finite category theory on core.sheaf.site's representation
# (ADR-0036): functors, natural transformations, (co)limits, ends, coends,
# Yoneda, Kan extensions, adjunctions, monads, derived limits, and descent and
# sheafification as category theory. category_s62_test is the S6.2 acceptance
# suite (descent as a Kan extension, sheafification as a reflector).
if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run)
    foreach(_category_suite category_test category_s62_test)
        add_test(NAME ${_category_suite}_jit
            COMMAND $<TARGET_FILE:eshkol-run> -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/${_category_suite}.esk")
        add_test(NAME ${_category_suite}_aot COMMAND ${CMAKE_COMMAND}
            "-DESHKOL_RUN=$<TARGET_FILE:eshkol-run>"
            "-DESHKOL_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/${_category_suite}.esk"
            "-DESHKOL_BINARY=${CMAKE_CURRENT_BINARY_DIR}/${_category_suite}_aot${CMAKE_EXECUTABLE_SUFFIX}"
            "-DESHKOL_LINK_DIR=${CMAKE_CURRENT_BINARY_DIR}"
            "-DESHKOL_RUN_TIMEOUT=1500"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_stdlib_aot.cmake")
        set_tests_properties(${_category_suite}_jit ${_category_suite}_aot PROPERTIES
            TIMEOUT 1800
            ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_JIT_CACHE=0"
            PASS_REGULAR_EXPRESSION "PASS: ${_category_suite}"
            FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|error:|Unhandled exception|LLVM module verification failed|fatal signal")
    endforeach()
endif()

# core.transcript: content-addressed transcripts of certified mathematical
# quantities (determinant, Smith normal form, rank mod p, polynomial gcd),
# fnv1a-64-hashed (core.merkle) and independently cross-checked by
# scripts/math_crosscheck/replay_check.py. transcript_replay_check needs only
# python3 (pure stdlib; no Eshkol build) against the committed fixtures.
if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run)
    add_test(NAME transcript_jit
        COMMAND $<TARGET_FILE:eshkol-run> -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/transcript_test.esk")
    add_test(NAME transcript_aot COMMAND ${CMAKE_COMMAND}
        "-DESHKOL_RUN=$<TARGET_FILE:eshkol-run>"
        "-DESHKOL_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/transcript_test.esk"
        "-DESHKOL_BINARY=${CMAKE_CURRENT_BINARY_DIR}/transcript_aot${CMAKE_EXECUTABLE_SUFFIX}"
        "-DESHKOL_LINK_DIR=${CMAKE_CURRENT_BINARY_DIR}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_stdlib_aot.cmake")
    set_tests_properties(transcript_jit transcript_aot PROPERTIES
        TIMEOUT 600
        ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_JIT_CACHE=0"
        PASS_REGULAR_EXPRESSION "PASS: transcript_test"
        FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|error:|Unhandled exception|LLVM module verification failed|fatal signal")
    find_package(Python3 COMPONENTS Interpreter QUIET)
    if(Python3_Interpreter_FOUND)
        add_test(NAME transcript_replay_check
            COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/scripts/math_crosscheck/replay_check.py"
                --dir "${CMAKE_CURRENT_SOURCE_DIR}/scripts/math_crosscheck/fixtures")
        set_tests_properties(transcript_replay_check PROPERTIES
            TIMEOUT 120
            PASS_REGULAR_EXPRESSION "RESULT: ALL PASS"
            FAIL_REGULAR_EXPRESSION "RESULT: FAILURES DETECTED|Traceback")
    endif()
endif()

# core.monoidal: monoidal, braided, symmetric, compact closed and dagger
# structure with every coherence law a check, FinVect over exact carriers,
# string diagrams with a normal form, and the ZX-calculus with exact rule
# soundness over Q(zeta_8) and Clifford+T circuits (ADR-0041).
if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run)
    foreach(_monoidal_suite monoidal_test zx_test)
        add_test(NAME ${_monoidal_suite}_jit
            COMMAND $<TARGET_FILE:eshkol-run> -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/${_monoidal_suite}.esk")
        add_test(NAME ${_monoidal_suite}_aot COMMAND ${CMAKE_COMMAND}
            "-DESHKOL_RUN=$<TARGET_FILE:eshkol-run>"
            "-DESHKOL_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/${_monoidal_suite}.esk"
            "-DESHKOL_BINARY=${CMAKE_CURRENT_BINARY_DIR}/${_monoidal_suite}_aot${CMAKE_EXECUTABLE_SUFFIX}"
            "-DESHKOL_LINK_DIR=${CMAKE_CURRENT_BINARY_DIR}"
            "-DESHKOL_RUN_TIMEOUT=1200"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_stdlib_aot.cmake")
        set_tests_properties(${_monoidal_suite}_jit ${_monoidal_suite}_aot PROPERTIES
            TIMEOUT 1500
            ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_JIT_CACHE=0"
            PASS_REGULAR_EXPRESSION "PASS: ${_monoidal_suite}"
            FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|error:|Unhandled exception|LLVM module verification failed|fatal signal")
    endforeach()
    # ZX evaluation against Moonlab's state-vector simulator: only in builds
    # that link Moonlab (agent.quantum).
    if(ESHKOL_QUANTUM_ENABLED)
        add_test(NAME zx_moonlab_crosscheck
            COMMAND $<TARGET_FILE:eshkol-run> -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/quantum/zx_moonlab_crosscheck_test.esk"
                    "-L${CMAKE_CURRENT_BINARY_DIR}")
        set_tests_properties(zx_moonlab_crosscheck PROPERTIES
            TIMEOUT 1500
            ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_JIT_CACHE=0"
            PASS_REGULAR_EXPRESSION "zx_moonlab_crosscheck_test: PASS"
            FAIL_REGULAR_EXPRESSION "FAIL|error:|Unhandled exception|fatal signal")
    endif()
endif()

# core.quantum (ADR-0048): quantum register types qreg<n> with compile-time
# dimensions, quantum regions, the circuit IR with its optimiser (soundness
# checked exactly over Q(zeta_m) and by ZX-calculus certificates), SABRE
# routing, and QAOA with exact AD gradients, in native JIT and AOT; the
# compile-time corpus (tests/typesystem/qreg_*.esk) on the native and the
# bytecode engines; and, in Moonlab builds, QAOA expectations and gradients
# through Moonlab's exact adjoint against the exact state vector.
if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run)
    foreach(_quantum_suite quantum_circuit_test quantum_optimize_test quantum_route_test qaoa_test quantum_register_test)
        add_test(NAME ${_quantum_suite}_jit
            COMMAND $<TARGET_FILE:eshkol-run> -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/${_quantum_suite}.esk")
        add_test(NAME ${_quantum_suite}_aot COMMAND ${CMAKE_COMMAND}
            "-DESHKOL_RUN=$<TARGET_FILE:eshkol-run>"
            "-DESHKOL_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/${_quantum_suite}.esk"
            "-DESHKOL_BINARY=${CMAKE_CURRENT_BINARY_DIR}/${_quantum_suite}_aot${CMAKE_EXECUTABLE_SUFFIX}"
            "-DESHKOL_LINK_DIR=${CMAKE_CURRENT_BINARY_DIR}"
            "-DESHKOL_RUN_TIMEOUT=1200"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_stdlib_aot.cmake")
        set_tests_properties(${_quantum_suite}_jit ${_quantum_suite}_aot PROPERTIES
            TIMEOUT 1500
            ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_JIT_CACHE=0"
            PASS_REGULAR_EXPRESSION "PASS: ${_quantum_suite}"
            FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|error:|Unhandled exception|LLVM module verification failed|fatal signal")
    endforeach()
    if(NOT WIN32)
        set(ESHKOL_QREG_CORPUS_VM "$<TARGET_FILE:eshkol-vm-standalone-test>")
    else()
        set(ESHKOL_QREG_CORPUS_VM "none")
    endif()
    add_test(NAME quantum_types_corpus
        COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/tests/typesystem/qreg_corpus_gate.sh"
            "$<TARGET_FILE:eshkol-run>" "${ESHKOL_QREG_CORPUS_VM}"
            "${CMAKE_CURRENT_BINARY_DIR}/qreg-corpus")
    set_tests_properties(quantum_types_corpus PROPERTIES
        TIMEOUT 1800
        ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_JIT_CACHE=0"
        PASS_REGULAR_EXPRESSION "PASS: quantum types corpus"
        FAIL_REGULAR_EXPRESSION "FAIL:")
    if(ESHKOL_QUANTUM_ENABLED)
        add_test(NAME qaoa_moonlab_crosscheck
            COMMAND $<TARGET_FILE:eshkol-run> -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/quantum/qaoa_moonlab_crosscheck_test.esk"
                    "-L${CMAKE_CURRENT_BINARY_DIR}")
        set_tests_properties(qaoa_moonlab_crosscheck PROPERTIES
            TIMEOUT 1500
            ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_JIT_CACHE=0"
            PASS_REGULAR_EXPRESSION "qaoa_moonlab_crosscheck_test: PASS"
            FAIL_REGULAR_EXPRESSION "FAIL|error:|Unhandled exception|fatal signal")
    endif()
endif()

# core.groebner (ADR-0040): K[x1..xn] carriers of core.ring, Buchberger with the
# Gebauer-Moeller criteria, the multimodular method over Q, ideal operations,
# Hilbert polynomials and zero-dimensional solving (groebner_jit/aot), and the
# SymPy cross-check: 180 reduced bases against the bases SymPy recorded in
# tests/sympy_oracle/groebner_expected.json, on JIT and AOT (SymPy itself is
# not needed to run it).
if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run)
    add_test(NAME groebner_jit
        COMMAND $<TARGET_FILE:eshkol-run> -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/groebner_test.esk")
    add_test(NAME groebner_aot COMMAND ${CMAKE_COMMAND}
        "-DESHKOL_RUN=$<TARGET_FILE:eshkol-run>"
        "-DESHKOL_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/groebner_test.esk"
        "-DESHKOL_BINARY=${CMAKE_CURRENT_BINARY_DIR}/groebner_aot${CMAKE_EXECUTABLE_SUFFIX}"
        "-DESHKOL_LINK_DIR=${CMAKE_CURRENT_BINARY_DIR}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_stdlib_aot.cmake")
    set_tests_properties(groebner_jit groebner_aot PROPERTIES
        TIMEOUT 900
        ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_JIT_CACHE=0"
        PASS_REGULAR_EXPRESSION "PASS: groebner_test"
        FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|error:|Unhandled exception|LLVM module verification failed|fatal signal")
    add_test(NAME groebner_fglm_jit
        COMMAND $<TARGET_FILE:eshkol-run> -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/groebner_fglm_test.esk")
    add_test(NAME groebner_fglm_aot COMMAND ${CMAKE_COMMAND}
        "-DESHKOL_RUN=$<TARGET_FILE:eshkol-run>"
        "-DESHKOL_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/groebner_fglm_test.esk"
        "-DESHKOL_BINARY=${CMAKE_CURRENT_BINARY_DIR}/groebner_fglm_aot${CMAKE_EXECUTABLE_SUFFIX}"
        "-DESHKOL_LINK_DIR=${CMAKE_CURRENT_BINARY_DIR}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_stdlib_aot.cmake")
    set_tests_properties(groebner_fglm_jit groebner_fglm_aot PROPERTIES
        TIMEOUT 300
        ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_JIT_CACHE=0"
        PASS_REGULAR_EXPRESSION "PASS: groebner_fglm_test"
        FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|error:|Unhandled exception|LLVM module verification failed|fatal signal")
    add_test(NAME groebner_schemes_jit
        COMMAND $<TARGET_FILE:eshkol-run> -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/groebner_schemes_test.esk")
    add_test(NAME groebner_schemes_aot COMMAND ${CMAKE_COMMAND}
        "-DESHKOL_RUN=$<TARGET_FILE:eshkol-run>"
        "-DESHKOL_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/groebner_schemes_test.esk"
        "-DESHKOL_BINARY=${CMAKE_CURRENT_BINARY_DIR}/groebner_schemes_aot${CMAKE_EXECUTABLE_SUFFIX}"
        "-DESHKOL_LINK_DIR=${CMAKE_CURRENT_BINARY_DIR}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_stdlib_aot.cmake")
    set_tests_properties(groebner_schemes_jit groebner_schemes_aot PROPERTIES
        TIMEOUT 300
        ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_JIT_CACHE=0"
        PASS_REGULAR_EXPRESSION "PASS: groebner_schemes_test"
        FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|error:|Unhandled exception|LLVM module verification failed|fatal signal")
    add_test(NAME groebner_f4_cohomology_jit
        COMMAND $<TARGET_FILE:eshkol-run> -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/groebner_f4_cohomology_test.esk"
                -L"${CMAKE_CURRENT_BINARY_DIR}")
    add_test(NAME groebner_f4_cohomology_aot COMMAND ${CMAKE_COMMAND}
        "-DESHKOL_RUN=$<TARGET_FILE:eshkol-run>"
        "-DESHKOL_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/groebner_f4_cohomology_test.esk"
        "-DESHKOL_BINARY=${CMAKE_CURRENT_BINARY_DIR}/groebner_f4_cohomology_aot${CMAKE_EXECUTABLE_SUFFIX}"
        "-DESHKOL_LINK_DIR=${CMAKE_CURRENT_BINARY_DIR}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_stdlib_aot.cmake")
    set_tests_properties(groebner_f4_cohomology_jit groebner_f4_cohomology_aot PROPERTIES
        TIMEOUT 300
        ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_JIT_CACHE=0"
        PASS_REGULAR_EXPRESSION "PASS: groebner_f4_cohomology_test"
        FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|error:|Unhandled exception|LLVM module verification failed|fatal signal")
    add_test(NAME core_utility_modules_jit
        COMMAND $<TARGET_FILE:eshkol-run> -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/core_utility_modules_test.esk"
                -L"${CMAKE_CURRENT_BINARY_DIR}")
    add_test(NAME core_utility_modules_aot COMMAND ${CMAKE_COMMAND}
        "-DESHKOL_RUN=$<TARGET_FILE:eshkol-run>"
        "-DESHKOL_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/core_utility_modules_test.esk"
        "-DESHKOL_BINARY=${CMAKE_CURRENT_BINARY_DIR}/core_utility_modules_aot${CMAKE_EXECUTABLE_SUFFIX}"
        "-DESHKOL_LINK_DIR=${CMAKE_CURRENT_BINARY_DIR}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_stdlib_aot.cmake")
    set_tests_properties(core_utility_modules_jit core_utility_modules_aot PROPERTIES
        TIMEOUT 180
        ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_JIT_CACHE=0"
        PASS_REGULAR_EXPRESSION "PASS: core_utility_modules_test"
        FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|error:|Unhandled exception|LLVM module verification failed|fatal signal")
    find_package(Python3 COMPONENTS Interpreter QUIET)
    if(Python3_Interpreter_FOUND)
        add_test(NAME core_module_coverage
            COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/test_core_module_coverage.py")
        set_tests_properties(core_module_coverage PROPERTIES TIMEOUT 60)
        add_test(NAME shell_hardening_wave1
            COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/test_shell_hardening.py")
        set_tests_properties(shell_hardening_wave1 PROPERTIES TIMEOUT 60)
        add_test(NAME python_cabi_exactness_bridge
            COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tests/toolchain/test_python_cabi_bridge.py")
        set_tests_properties(python_cabi_exactness_bridge PROPERTIES
            TIMEOUT 120
            ENVIRONMENT "ESHKOL_RUN=$<TARGET_FILE:eshkol-run>;ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib")
        add_test(NAME groebner_sympy_crosscheck
            COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/scripts/groebner_sympy_crosscheck.py" compare
                --eshkol-run $<TARGET_FILE:eshkol-run> --engines jit,aot
                --work-dir "${CMAKE_CURRENT_BINARY_DIR}/test-work/groebner-crosscheck"
                --receipt "${CMAKE_CURRENT_BINARY_DIR}/test-work/groebner-crosscheck/receipt.json")
        set_tests_properties(groebner_sympy_crosscheck PROPERTIES
            TIMEOUT 1800
            ENVIRONMENT "ESHKOL_JIT_CACHE=0"
            PASS_REGULAR_EXPRESSION "receipt: PASS")
    endif()
endif()

# Effective and finitely presented categories (ADR-0054): Knuth-Bendix
# completion, Delta, FinOrd, FinSet, Mat_R, Kan extensions with finite comma
# categories, skeleta and coskeleta; and the nLab claims about infinite
# categories (listed in tests/nlab/claims.tsv and checked by
# scripts/run_nlab_conformance.sh). The AOT compile of the four modules and
# core.ring takes about ten minutes on the build node, so these entries get
# the compile allowance of the simplicial suites.
if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run)
    foreach(_ce_entry "category_effective|stdlib|category_effective_test" "nlab_category_effective|nlab|nlab_category_effective_test" "scheme_grothendieck|stdlib|scheme_grothendieck_test")
        string(REPLACE "|" ";" _ce_parts "${_ce_entry}")
        list(GET _ce_parts 0 _ce_name)
        list(GET _ce_parts 1 _ce_dir)
        list(GET _ce_parts 2 _ce_file)
        add_test(NAME ${_ce_name}_jit
            COMMAND $<TARGET_FILE:eshkol-run> -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/${_ce_dir}/${_ce_file}.esk")
        add_test(NAME ${_ce_name}_aot COMMAND ${CMAKE_COMMAND}
            "-DESHKOL_RUN=$<TARGET_FILE:eshkol-run>"
            "-DESHKOL_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/tests/${_ce_dir}/${_ce_file}.esk"
            "-DESHKOL_BINARY=${CMAKE_CURRENT_BINARY_DIR}/${_ce_name}_aot${CMAKE_EXECUTABLE_SUFFIX}"
            "-DESHKOL_LINK_DIR=${CMAKE_CURRENT_BINARY_DIR}"
            "-DESHKOL_COMPILE_TIMEOUT=1500"
            "-DESHKOL_RUN_TIMEOUT=900"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_stdlib_aot.cmake")
        set_tests_properties(${_ce_name}_jit ${_ce_name}_aot PROPERTIES
            TIMEOUT 2400
            ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_JIT_CACHE=0"
            PASS_REGULAR_EXPRESSION "PASS: ${_ce_file}"
            FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|error:|Unhandled exception|LLVM module verification failed|fatal signal")
    endforeach()
endif()

# v1.7.0 synthesis (ADR-0052): example-based synthesis (core.synthesis), graph
# neural networks with exact reverse-mode gradients (ml.autograd, ml.gnn), and
# compiler completion of `??` synthesis holes, each under JIT and AOT.
if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run)
    foreach(_syn_suite stdlib/synthesis_test ml/gnn_test types/synthesis_holes_test)
        get_filename_component(_syn_name "${_syn_suite}" NAME)
        add_test(NAME ${_syn_name}_jit
            COMMAND $<TARGET_FILE:eshkol-run> -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/${_syn_suite}.esk")
        add_test(NAME ${_syn_name}_aot COMMAND ${CMAKE_COMMAND}
            "-DESHKOL_RUN=$<TARGET_FILE:eshkol-run>"
            "-DESHKOL_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/tests/${_syn_suite}.esk"
            "-DESHKOL_BINARY=${CMAKE_CURRENT_BINARY_DIR}/${_syn_name}_aot${CMAKE_EXECUTABLE_SUFFIX}"
            "-DESHKOL_LINK_DIR=${CMAKE_CURRENT_BINARY_DIR}"
            "-DESHKOL_RUN_TIMEOUT=600"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_stdlib_aot.cmake")
        set_tests_properties(${_syn_name}_jit ${_syn_name}_aot PROPERTIES
            TIMEOUT 900
            ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_JIT_CACHE=0"
            PASS_REGULAR_EXPRESSION "PASS: ${_syn_name}"
            FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|error:|Unhandled exception|LLVM module verification failed|fatal signal")
    endforeach()
    # The compiler names each hole with its expected type, completion and the
    # other candidates.
    add_test(NAME synthesis_hole_diagnostics
        COMMAND $<TARGET_FILE:eshkol-run> -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/types/synthesis_holes_test.esk")
    set_tests_properties(synthesis_hole_diagnostics PROPERTIES
        TIMEOUT 600
        ENVIRONMENT "ESHKOL_JIT_CACHE=0"
        PASS_REGULAR_EXPRESSION "synthesis hole \\?\\? in 'add2' : [A-Za-z0-9]+ filled with \\(\\+ x y\\); other candidates: ")
    # Under --strict-types, ambiguous synthesis holes fail closed with an error
    # naming the competing candidates (ADR-0052 / fa88341a9).
    add_test(NAME synthesis_holes_strict_types
        COMMAND $<TARGET_FILE:eshkol-run> --strict-types -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/types/synthesis_holes_test.esk")
    set_tests_properties(synthesis_holes_strict_types PROPERTIES ESHKOL_EXPECTED_EXIT 1
        TIMEOUT 600
        ENVIRONMENT "ESHKOL_JIT_CACHE=0"
        PASS_REGULAR_EXPRESSION "synthesis hole \\?\\? in 'add2' : [A-Za-z0-9]+ is ambiguous"
        FAIL_REGULAR_EXPRESSION "fatal signal")
    # A hole with no well-typed completion stops compilation (JIT and AOT).
    add_test(NAME synthesis_hole_refusal_jit
        COMMAND $<TARGET_FILE:eshkol-run> -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/types/synthesis_hole_unfillable.esk")
    set_tests_properties(synthesis_hole_refusal_jit PROPERTIES ESHKOL_EXPECTED_EXIT 1
        TIMEOUT 600
        ENVIRONMENT "ESHKOL_JIT_CACHE=0"
        PASS_REGULAR_EXPRESSION "synthesis hole \\?\\? in 'f': no well-typed completion of type"
        FAIL_REGULAR_EXPRESSION "fatal signal")
    # The bytecode compiler has no type checker; it names an unbound hole.
    add_test(NAME synthesis_hole_vm_named
        COMMAND $<TARGET_FILE:eshkol-run> --profile hosted-vm --emit-eskb
                "${CMAKE_CURRENT_BINARY_DIR}/synthesis_hole_unfillable.eskb"
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/types/synthesis_hole_unfillable.esk")
    set_tests_properties(synthesis_hole_vm_named PROPERTIES ESHKOL_EXPECTED_EXIT 1
        TIMEOUT 600
        PASS_REGULAR_EXPRESSION "synthesis hole \\?\\? is completed by the native compiler"
        FAIL_REGULAR_EXPRESSION "fatal signal")
    add_test(NAME synthesis_hole_refusal_aot COMMAND ${CMAKE_COMMAND}
        "-DESHKOL_RUN=$<TARGET_FILE:eshkol-run>"
        "-DESHKOL_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/tests/types/synthesis_hole_unfillable.esk"
        "-DESHKOL_BINARY=${CMAKE_CURRENT_BINARY_DIR}/synthesis_hole_unfillable${CMAKE_EXECUTABLE_SUFFIX}"
        "-DESHKOL_LINK_DIR=${CMAKE_CURRENT_BINARY_DIR}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_synthesis_hole_refusal.cmake")
    set_tests_properties(synthesis_hole_refusal_aot PROPERTIES TIMEOUT 900
        PASS_REGULAR_EXPRESSION "PASS: synthesis_hole_refusal")
endif()

# core.certificate (ADR-0047): certificates for certified steps, an
# independent checker outside the compiler (tools/certcheck, Python standard
# library only), a tamper suite and a Lean 4 export of the decidable facts.
# certificate_roundtrip_* run the suite with certificate emission on, check
# every emitted claim with eshkol_certcheck.py, require every altered claim to
# be rejected and export the Lean theorems. The fixture and Lean-currency
# tests need only python3. Lean itself is not a build dependency: the
# exported files are checked with `lean` where it is installed
# (scripts/run_certificate_gate.sh, docs/reports/CERTIFICATE_LEAN_CHECK.md).
if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run)
    add_test(NAME certificate_jit
        COMMAND $<TARGET_FILE:eshkol-run> -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/certificate_test.esk")
    add_test(NAME certificate_aot COMMAND ${CMAKE_COMMAND}
        "-DESHKOL_RUN=$<TARGET_FILE:eshkol-run>"
        "-DESHKOL_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/certificate_test.esk"
        "-DESHKOL_BINARY=${CMAKE_CURRENT_BINARY_DIR}/certificate_aot${CMAKE_EXECUTABLE_SUFFIX}"
        "-DESHKOL_LINK_DIR=${CMAKE_CURRENT_BINARY_DIR}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_stdlib_aot.cmake")
    set_tests_properties(certificate_jit certificate_aot PROPERTIES
        TIMEOUT 900
        ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_JIT_CACHE=0"
        PASS_REGULAR_EXPRESSION "PASS: certificate_test"
        FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|error:|Unhandled exception|LLVM module verification failed|fatal signal")
    add_test(NAME certify_form_jit
        COMMAND $<TARGET_FILE:eshkol-run> -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/certify_form_test.esk")
    add_test(NAME certify_form_aot COMMAND ${CMAKE_COMMAND}
        "-DESHKOL_RUN=$<TARGET_FILE:eshkol-run>"
        "-DESHKOL_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/certify_form_test.esk"
        "-DESHKOL_BINARY=${CMAKE_CURRENT_BINARY_DIR}/certify_form_aot${CMAKE_EXECUTABLE_SUFFIX}"
        "-DESHKOL_LINK_DIR=${CMAKE_CURRENT_BINARY_DIR}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_stdlib_aot.cmake")
    set_tests_properties(certify_form_jit certify_form_aot PROPERTIES
        TIMEOUT 600
        ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_LIB_DIR=${CMAKE_CURRENT_BINARY_DIR};ESHKOL_JIT_CACHE=0"
        PASS_REGULAR_EXPRESSION "PASS: certify_form_test"
        FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|error:|Unhandled exception|LLVM module verification failed|fatal signal")
    find_package(Python3 COMPONENTS Interpreter QUIET)
    if(Python3_Interpreter_FOUND)
        add_test(NAME certificate_roundtrip_jit
            COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tests/certificates/run_certificate_roundtrip.py"
                $<TARGET_FILE:eshkol-run> "${CMAKE_CURRENT_BINARY_DIR}/test-work/certificate-roundtrip-jit")
        add_test(NAME certificate_roundtrip_aot
            COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tests/certificates/run_certificate_roundtrip.py"
                $<TARGET_FILE:eshkol-run> "${CMAKE_CURRENT_BINARY_DIR}/test-work/certificate-roundtrip-aot"
                --aot "${CMAKE_CURRENT_BINARY_DIR}/test-work/certificate-roundtrip-aot/certificate_test${CMAKE_EXECUTABLE_SUFFIX}"
                "${CMAKE_CURRENT_BINARY_DIR}")
        set_tests_properties(certificate_roundtrip_jit certificate_roundtrip_aot PROPERTIES
            TIMEOUT 1500
            PASS_REGULAR_EXPRESSION "RESULT: ALL PASS"
            FAIL_REGULAR_EXPRESSION "RESULT: FAIL|Traceback")
        add_test(NAME certificate_check_fixtures
            COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tools/certcheck/eshkol_certcheck.py"
                --dir "${CMAKE_CURRENT_SOURCE_DIR}/tests/certificates/fixtures")
        add_test(NAME certificate_tamper_fixtures
            COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tools/certcheck/tamper_suite.py"
                --dir "${CMAKE_CURRENT_SOURCE_DIR}/tests/certificates/fixtures")
        add_test(NAME certificate_lean_export_current
            COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tools/certcheck/lean_export.py"
                --check --dir "${CMAKE_CURRENT_SOURCE_DIR}/tests/certificates/fixtures"
                --out-dir "${CMAKE_CURRENT_SOURCE_DIR}/tests/certificates/lean")
        set_tests_properties(certificate_check_fixtures PROPERTIES TIMEOUT 120
            PASS_REGULAR_EXPRESSION "RESULT: ALL ACCEPTED" FAIL_REGULAR_EXPRESSION "RESULT: REJECTED|Traceback")
        set_tests_properties(certificate_tamper_fixtures PROPERTIES TIMEOUT 120
            PASS_REGULAR_EXPRESSION "RESULT: ALL REJECTED" FAIL_REGULAR_EXPRESSION "RESULT: TAMPER ACCEPTED|Traceback")
        set_tests_properties(certificate_lean_export_current PROPERTIES TIMEOUT 120
            PASS_REGULAR_EXPRESSION "RESULT: LEAN EXPORT CURRENT" FAIL_REGULAR_EXPRESSION "OUT OF DATE|Traceback")
    endif()
endif()

# core.ideal_invariance: the claim kind ideal_invariance, that a
# polynomial vector field maps a polynomial ideal into itself, with cofactors
# as the witness. ideal_invariance_jit/_aot run the producer's tests.
# ideal_invariance_roundtrip_* produce the document, check it with
# eshkol_certcheck.py, and require a true claim about a substituted subject to
# be refused under --expect-subject. ideal_invariance_corpus replays the stored
# cases whose verdicts an independent oracle decided; it needs only python3.
# ideal_invariance_qualification recomputes those verdicts with sympy and adds
# the limit, accounting, subject and exit-status cases; sympy is required by
# that one test only, which is reported as skipped where sympy is absent.
if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run)
    add_test(NAME ideal_invariance_jit
        COMMAND $<TARGET_FILE:eshkol-run> -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/ideal_invariance_test.esk")
    add_test(NAME ideal_invariance_aot COMMAND ${CMAKE_COMMAND}
        "-DESHKOL_RUN=$<TARGET_FILE:eshkol-run>"
        "-DESHKOL_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/ideal_invariance_test.esk"
        "-DESHKOL_BINARY=${CMAKE_CURRENT_BINARY_DIR}/ideal_invariance_aot${CMAKE_EXECUTABLE_SUFFIX}"
        "-DESHKOL_LINK_DIR=${CMAKE_CURRENT_BINARY_DIR}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_stdlib_aot.cmake")
    set_tests_properties(ideal_invariance_jit ideal_invariance_aot PROPERTIES
        TIMEOUT 900
        ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_JIT_CACHE=0"
        PASS_REGULAR_EXPRESSION "PASS: ideal_invariance_test"
        FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|error:|Unhandled exception|LLVM module verification failed|fatal signal")
    find_package(Python3 COMPONENTS Interpreter QUIET)
    if(Python3_Interpreter_FOUND)
        add_test(NAME ideal_invariance_roundtrip_jit
            COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tests/certificates/run_ideal_invariance_roundtrip.py"
                $<TARGET_FILE:eshkol-run> "${CMAKE_CURRENT_BINARY_DIR}/test-work/ideal-invariance-roundtrip-jit")
        add_test(NAME ideal_invariance_roundtrip_aot
            COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tests/certificates/run_ideal_invariance_roundtrip.py"
                $<TARGET_FILE:eshkol-run> "${CMAKE_CURRENT_BINARY_DIR}/test-work/ideal-invariance-roundtrip-aot"
                --aot "${CMAKE_CURRENT_BINARY_DIR}/test-work/ideal-invariance-roundtrip-aot/ideal_invariance_test${CMAKE_EXECUTABLE_SUFFIX}"
                "${CMAKE_CURRENT_BINARY_DIR}")
        set_tests_properties(ideal_invariance_roundtrip_jit ideal_invariance_roundtrip_aot PROPERTIES
            TIMEOUT 1500
            PASS_REGULAR_EXPRESSION "RESULT: ALL PASS"
            FAIL_REGULAR_EXPRESSION "RESULT: FAIL|Traceback")
    endif()
endif()
if(ESHKOL_BUILD_TESTS)
    find_package(Python3 COMPONENTS Interpreter QUIET)
    if(Python3_Interpreter_FOUND)
        add_test(NAME ideal_invariance_corpus
            COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tests/certificates/run_ideal_invariance_corpus.py")
        set_tests_properties(ideal_invariance_corpus PROPERTIES TIMEOUT 300
            PASS_REGULAR_EXPRESSION "RESULT: ALL PASS" FAIL_REGULAR_EXPRESSION "RESULT: FAILED|Traceback")
        add_test(NAME ideal_invariance_qualification
            COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tests/certificates/run_ideal_invariance_qualification.py")
        set_tests_properties(ideal_invariance_qualification PROPERTIES TIMEOUT 1800
            SKIP_RETURN_CODE 77 FAIL_REGULAR_EXPRESSION "RESULT: FAILED|Traceback")
        # Wrong checkers of ideal_invariance: each is one altered passage of
        # tools/certcheck/eshkol_certcheck.py that the qualification must refuse.
        # A control whose passage no longer occurs exactly once fails as STALE.
        add_test(NAME ideal_invariance_negative_controls
            COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tests/certificates/run_negative_controls.py" ideal_invariance)
        set_tests_properties(ideal_invariance_negative_controls PROPERTIES TIMEOUT 3600
            SKIP_RETURN_CODE 77 FAIL_REGULAR_EXPRESSION "RESULT: FAILED|Traceback")
    endif()
endif()

# core.polynomial_map_invariance: the claim kind
# polynomial_map_invariance, that a polynomial map leaves each of an ordered
# list of polynomial observables unchanged. The claim has an empty witness; the
# checker forms the compositions itself. The six entries mirror those of
# ideal_invariance above; polynomial_map_invariance_qualification needs sympy
# and is reported as skipped where it is absent.
if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run)
    add_test(NAME polynomial_map_invariance_jit
        COMMAND $<TARGET_FILE:eshkol-run> -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/polynomial_map_invariance_test.esk")
    add_test(NAME polynomial_map_invariance_aot COMMAND ${CMAKE_COMMAND}
        "-DESHKOL_RUN=$<TARGET_FILE:eshkol-run>"
        "-DESHKOL_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/polynomial_map_invariance_test.esk"
        "-DESHKOL_BINARY=${CMAKE_CURRENT_BINARY_DIR}/polynomial_map_invariance_aot${CMAKE_EXECUTABLE_SUFFIX}"
        "-DESHKOL_LINK_DIR=${CMAKE_CURRENT_BINARY_DIR}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_stdlib_aot.cmake")
    set_tests_properties(polynomial_map_invariance_jit polynomial_map_invariance_aot PROPERTIES
        TIMEOUT 900
        ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_JIT_CACHE=0"
        PASS_REGULAR_EXPRESSION "PASS: polynomial_map_invariance_test"
        FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|error:|Unhandled exception|LLVM module verification failed|fatal signal")
    find_package(Python3 COMPONENTS Interpreter QUIET)
    if(Python3_Interpreter_FOUND)
        add_test(NAME polynomial_map_invariance_roundtrip_jit
            COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tests/certificates/run_polynomial_map_invariance_roundtrip.py"
                $<TARGET_FILE:eshkol-run> "${CMAKE_CURRENT_BINARY_DIR}/test-work/polynomial-map-invariance-roundtrip-jit")
        add_test(NAME polynomial_map_invariance_roundtrip_aot
            COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tests/certificates/run_polynomial_map_invariance_roundtrip.py"
                $<TARGET_FILE:eshkol-run> "${CMAKE_CURRENT_BINARY_DIR}/test-work/polynomial-map-invariance-roundtrip-aot"
                --aot "${CMAKE_CURRENT_BINARY_DIR}/test-work/polynomial-map-invariance-roundtrip-aot/polynomial_map_invariance_test${CMAKE_EXECUTABLE_SUFFIX}"
                "${CMAKE_CURRENT_BINARY_DIR}")
        set_tests_properties(polynomial_map_invariance_roundtrip_jit polynomial_map_invariance_roundtrip_aot PROPERTIES
            TIMEOUT 1500
            PASS_REGULAR_EXPRESSION "RESULT: ALL PASS"
            FAIL_REGULAR_EXPRESSION "RESULT: FAIL|Traceback")
    endif()
endif()
if(ESHKOL_BUILD_TESTS)
    find_package(Python3 COMPONENTS Interpreter QUIET)
    if(Python3_Interpreter_FOUND)
        add_test(NAME polynomial_map_invariance_corpus
            COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tests/certificates/run_polynomial_map_invariance_corpus.py")
        set_tests_properties(polynomial_map_invariance_corpus PROPERTIES TIMEOUT 300
            PASS_REGULAR_EXPRESSION "RESULT: ALL PASS" FAIL_REGULAR_EXPRESSION "RESULT: FAILED|Traceback")
        add_test(NAME polynomial_map_invariance_qualification
            COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tests/certificates/run_polynomial_map_invariance_qualification.py")
        set_tests_properties(polynomial_map_invariance_qualification PROPERTIES TIMEOUT 1800
            SKIP_RETURN_CODE 77 FAIL_REGULAR_EXPRESSION "RESULT: FAILED|Traceback")
        # Wrong checkers of polynomial_map_invariance: each is one altered passage of
        # tools/certcheck/eshkol_certcheck.py that the qualification must refuse.
        # A control whose passage no longer occurs exactly once fails as STALE.
        add_test(NAME polynomial_map_invariance_negative_controls
            COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tests/certificates/run_negative_controls.py" polynomial_map_invariance)
        set_tests_properties(polynomial_map_invariance_negative_controls PROPERTIES TIMEOUT 3600
            SKIP_RETURN_CODE 77 FAIL_REGULAR_EXPRESSION "RESULT: FAILED|Traceback")
    endif()
endif()

# core.parametric_map_invariance: the kinds parametric_map_invariance
# (a family of polynomial maps leaves observables unchanged wherever stated
# parameter equalities hold) and polynomial_map_invariance_instance (one member,
# by reference to a parent the same checker run accepted). An instance and a
# direct polynomial_map_invariance claim about the same proposition have one
# subject identifier. The six entries mirror those above.
if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run)
    add_test(NAME parametric_map_invariance_jit
        COMMAND $<TARGET_FILE:eshkol-run> -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/parametric_map_invariance_test.esk")
    add_test(NAME parametric_map_invariance_aot COMMAND ${CMAKE_COMMAND}
        "-DESHKOL_RUN=$<TARGET_FILE:eshkol-run>"
        "-DESHKOL_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/parametric_map_invariance_test.esk"
        "-DESHKOL_BINARY=${CMAKE_CURRENT_BINARY_DIR}/parametric_map_invariance_aot${CMAKE_EXECUTABLE_SUFFIX}"
        "-DESHKOL_LINK_DIR=${CMAKE_CURRENT_BINARY_DIR}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_stdlib_aot.cmake")
    set_tests_properties(parametric_map_invariance_jit parametric_map_invariance_aot PROPERTIES
        TIMEOUT 900
        ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_JIT_CACHE=0"
        PASS_REGULAR_EXPRESSION "PASS: parametric_map_invariance_test"
        FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|error:|Unhandled exception|LLVM module verification failed|fatal signal")
    find_package(Python3 COMPONENTS Interpreter QUIET)
    if(Python3_Interpreter_FOUND)
        add_test(NAME parametric_map_invariance_roundtrip_jit
            COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tests/certificates/run_parametric_map_invariance_roundtrip.py"
                $<TARGET_FILE:eshkol-run> "${CMAKE_CURRENT_BINARY_DIR}/test-work/parametric-map-invariance-roundtrip-jit")
        add_test(NAME parametric_map_invariance_roundtrip_aot
            COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tests/certificates/run_parametric_map_invariance_roundtrip.py"
                $<TARGET_FILE:eshkol-run> "${CMAKE_CURRENT_BINARY_DIR}/test-work/parametric-map-invariance-roundtrip-aot"
                --aot "${CMAKE_CURRENT_BINARY_DIR}/test-work/parametric-map-invariance-roundtrip-aot/parametric_map_invariance_test${CMAKE_EXECUTABLE_SUFFIX}"
                "${CMAKE_CURRENT_BINARY_DIR}")
        set_tests_properties(parametric_map_invariance_roundtrip_jit parametric_map_invariance_roundtrip_aot PROPERTIES
            TIMEOUT 1500
            PASS_REGULAR_EXPRESSION "RESULT: ALL PASS"
            FAIL_REGULAR_EXPRESSION "RESULT: FAIL|Traceback")
    endif()
endif()
if(ESHKOL_BUILD_TESTS)
    find_package(Python3 COMPONENTS Interpreter QUIET)
    if(Python3_Interpreter_FOUND)
        add_test(NAME parametric_map_invariance_corpus
            COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tests/certificates/run_parametric_map_invariance_corpus.py")
        set_tests_properties(parametric_map_invariance_corpus PROPERTIES TIMEOUT 300
            PASS_REGULAR_EXPRESSION "RESULT: ALL PASS" FAIL_REGULAR_EXPRESSION "RESULT: FAILED|Traceback")
        add_test(NAME parametric_map_invariance_qualification
            COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tests/certificates/run_parametric_map_invariance_qualification.py")
        set_tests_properties(parametric_map_invariance_qualification PROPERTIES TIMEOUT 1800
            SKIP_RETURN_CODE 77 FAIL_REGULAR_EXPRESSION "RESULT: FAILED|Traceback")
        # Wrong checkers of parametric_map_invariance: each is one altered passage of
        # tools/certcheck/eshkol_certcheck.py that the qualification must refuse.
        # A control whose passage no longer occurs exactly once fails as STALE.
        add_test(NAME parametric_map_invariance_negative_controls
            COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tests/certificates/run_negative_controls.py" parametric_map_invariance)
        set_tests_properties(parametric_map_invariance_negative_controls PROPERTIES TIMEOUT 3600
            SKIP_RETURN_CODE 77 FAIL_REGULAR_EXPRESSION "RESULT: FAILED|Traceback")
    endif()
endif()

# core.map_invariance_composition: the kind
# polynomial_map_invariance_composition (two maps that leave the same
# observables unchanged compose to one that does; the checker reads both
# premises from its own record of the document and forms the composite
# itself). The six entries mirror those above; the corpus is replayed by the
# parametric corpus runner, which checks each case as one document.
if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run)
    add_test(NAME map_invariance_composition_jit
        COMMAND $<TARGET_FILE:eshkol-run> -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/map_invariance_composition_test.esk")
    add_test(NAME map_invariance_composition_aot COMMAND ${CMAKE_COMMAND}
        "-DESHKOL_RUN=$<TARGET_FILE:eshkol-run>"
        "-DESHKOL_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/map_invariance_composition_test.esk"
        "-DESHKOL_BINARY=${CMAKE_CURRENT_BINARY_DIR}/map_invariance_composition_aot${CMAKE_EXECUTABLE_SUFFIX}"
        "-DESHKOL_LINK_DIR=${CMAKE_CURRENT_BINARY_DIR}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_stdlib_aot.cmake")
    set_tests_properties(map_invariance_composition_jit map_invariance_composition_aot PROPERTIES
        TIMEOUT 900
        ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_JIT_CACHE=0"
        PASS_REGULAR_EXPRESSION "PASS: map_invariance_composition_test"
        FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|error:|Unhandled exception|LLVM module verification failed|fatal signal")
    find_package(Python3 COMPONENTS Interpreter QUIET)
    if(Python3_Interpreter_FOUND)
        add_test(NAME map_invariance_composition_roundtrip_jit
            COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tests/certificates/run_map_invariance_composition_roundtrip.py"
                $<TARGET_FILE:eshkol-run> "${CMAKE_CURRENT_BINARY_DIR}/test-work/map-invariance-composition-roundtrip-jit")
        add_test(NAME map_invariance_composition_roundtrip_aot
            COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tests/certificates/run_map_invariance_composition_roundtrip.py"
                $<TARGET_FILE:eshkol-run> "${CMAKE_CURRENT_BINARY_DIR}/test-work/map-invariance-composition-roundtrip-aot"
                --aot "${CMAKE_CURRENT_BINARY_DIR}/test-work/map-invariance-composition-roundtrip-aot/map_invariance_composition_test${CMAKE_EXECUTABLE_SUFFIX}"
                "${CMAKE_CURRENT_BINARY_DIR}")
        set_tests_properties(map_invariance_composition_roundtrip_jit map_invariance_composition_roundtrip_aot PROPERTIES
            TIMEOUT 1500
            PASS_REGULAR_EXPRESSION "RESULT: ALL PASS"
            FAIL_REGULAR_EXPRESSION "RESULT: FAIL|Traceback")
    endif()
endif()
if(ESHKOL_BUILD_TESTS)
    find_package(Python3 COMPONENTS Interpreter QUIET)
    if(Python3_Interpreter_FOUND)
        add_test(NAME map_invariance_composition_corpus
            COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tests/certificates/run_parametric_map_invariance_corpus.py"
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/certificates/map_invariance_composition/corpus.json")
        set_tests_properties(map_invariance_composition_corpus PROPERTIES TIMEOUT 300
            PASS_REGULAR_EXPRESSION "RESULT: ALL PASS" FAIL_REGULAR_EXPRESSION "RESULT: FAILED|Traceback")
        add_test(NAME map_invariance_composition_qualification
            COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tests/certificates/run_map_invariance_composition_qualification.py")
        set_tests_properties(map_invariance_composition_qualification PROPERTIES TIMEOUT 1800
            SKIP_RETURN_CODE 77 FAIL_REGULAR_EXPRESSION "RESULT: FAILED|Traceback")
        # Wrong checkers of map_invariance_composition: each is one altered passage of
        # tools/certcheck/eshkol_certcheck.py that the qualification must refuse.
        # A control whose passage no longer occurs exactly once fails as STALE.
        add_test(NAME map_invariance_composition_negative_controls
            COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tests/certificates/run_negative_controls.py" map_invariance_composition)
        set_tests_properties(map_invariance_composition_negative_controls PROPERTIES TIMEOUT 3600
            SKIP_RETURN_CODE 77 FAIL_REGULAR_EXPRESSION "RESULT: FAILED|Traceback")
    endif()
endif()

# Static admission never executes submitted lambda programs.
if(ESHKOL_BUILD_TESTS)
    find_package(Python3 COMPONENTS Interpreter QUIET)
    if(Python3_Interpreter_FOUND)
        add_test(NAME blc_corpus_review
            COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/examples/blc-corpus/review.py" check)
        add_test(NAME blc_corpus_review_controls
            COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/examples/blc-corpus/review_self_test.py")
        set_tests_properties(blc_corpus_review blc_corpus_review_controls PROPERTIES
            TIMEOUT 30 LABELS "blc;admission;security")
    endif()
endif()

# Classical BLC finite byte observation, with explicit collector/resource gates.
option(ESHKOL_BLC_CORPUS_TESTS "Register the slow seven-program BLC transfer gate" OFF)
if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run)
    add_test(NAME blc_bytes_gate
        COMMAND ${CMAKE_COMMAND} -E env "BUILD_DIR=${CMAKE_CURRENT_BINARY_DIR}"
            bash "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_blc_bytes_gate.sh")
    set_tests_properties(blc_bytes_gate PROPERTIES TIMEOUT 600
        LABELS "stdlib;blc;parity" PASS_REGULAR_EXPRESSION "BLC-BYTES GATE: PASS")
    if(ESHKOL_BLC_CORPUS_TESTS)
        add_test(NAME blc_bytes_corpus_gate
            COMMAND ${CMAKE_COMMAND} -E env "BUILD_DIR=${CMAKE_CURRENT_BINARY_DIR}"
                bash "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_blc_bytes_gate.sh" --corpus)
        set_tests_properties(blc_bytes_corpus_gate PROPERTIES TIMEOUT 7200
            LABELS "stdlib;blc;parity;slow" PASS_REGULAR_EXPRESSION "BLC-BYTES CORPUS: PASS")
    endif()
endif()

# Packed BLC terms and closed-term linking, checked against rows generated by
# the Lean definitions in verification/blc-link.
if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run)
    add_test(NAME blc_link_gate
        COMMAND ${CMAKE_COMMAND} -E env "BUILD_DIR=${CMAKE_CURRENT_BINARY_DIR}"
            bash "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_blc_link_gate.sh")
    set_tests_properties(blc_link_gate PROPERTIES TIMEOUT 900
        LABELS "stdlib;blc;parity" PASS_REGULAR_EXPRESSION "BLC-LINK GATE: PASS")
endif()

# Native stream filters: the sources of the packed files in
# verification/blc-stream, evaluated on JIT and AOT against the replies of
# their Lean specification.
if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run)
    add_test(NAME blc_stream_native_gate
        COMMAND ${CMAKE_COMMAND} -E env "BUILD_DIR=${CMAKE_CURRENT_BINARY_DIR}"
            bash "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_blc_stream_native_gate.sh")
    set_tests_properties(blc_stream_native_gate PROPERTIES TIMEOUT 900
        LABELS "stdlib;blc;parity" PASS_REGULAR_EXPRESSION "BLC-STREAM-NATIVE GATE: PASS")
endif()

# Higher-order stream realizers: the packed constructors of
# verification/blc-stream applied to separately supplied callbacks, run on
# the bounded evaluator of core.blc_bytes on JIT and AOT.
if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run)
    add_test(NAME blc_stream_realizers_gate
        COMMAND ${CMAKE_COMMAND} -E env "BUILD_DIR=${CMAKE_CURRENT_BINARY_DIR}"
            bash "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_blc_stream_realizers_gate.sh")
    set_tests_properties(blc_stream_realizers_gate PROPERTIES TIMEOUT 1800
        LABELS "stdlib;blc;parity" PASS_REGULAR_EXPRESSION "BLC-STREAM-REALIZERS GATE: PASS")
endif()

# One Eshkol plan evaluated to a free word and to packed BLC terms that the
# bounded evaluator runs, on JIT and AOT (verification/blc-stream, Plan.lean).
if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run)
    add_test(NAME blc_stream_plan_gate
        COMMAND ${CMAKE_COMMAND} -E env "BUILD_DIR=${CMAKE_CURRENT_BINARY_DIR}"
            bash "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_blc_stream_plan_gate.sh")
    set_tests_properties(blc_stream_plan_gate PROPERTIES TIMEOUT 1800
        LABELS "stdlib;blc;parity" PASS_REGULAR_EXPRESSION "BLC-STREAM-PLAN GATE: PASS")
endif()

# Word substitution by one packed BLC combinator: Scheme replacement, the
# normal form and the spelled bytes agree with the Lean rows, on JIT and AOT
# (verification/blc-stream, Substitution.lean).
if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run)
    add_test(NAME blc_stream_substitution_gate
        COMMAND ${CMAKE_COMMAND} -E env "BUILD_DIR=${CMAKE_CURRENT_BINARY_DIR}"
            bash "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_blc_stream_substitution_gate.sh")
    set_tests_properties(blc_stream_substitution_gate PROPERTIES TIMEOUT 1800
        LABELS "stdlib;blc;parity" PASS_REGULAR_EXPRESSION "BLC-STREAM-SUBSTITUTION GATE: PASS")
endif()

# CRC-32 checkpoint: a receiver resumed from an eight-bit checkpoint, run on
# the bounded evaluator of core.blc_bytes on JIT and AOT against the EOF
# answers of the Lean model in verification/crc-checkpoint.
if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run)
    add_test(NAME crc_checkpoint_gate
        COMMAND ${CMAKE_COMMAND} -E env "BUILD_DIR=${CMAKE_CURRENT_BINARY_DIR}"
            bash "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_crc_checkpoint_gate.sh")
    set_tests_properties(crc_checkpoint_gate PROPERTIES TIMEOUT 3600
        LABELS "stdlib;blc;parity" PASS_REGULAR_EXPRESSION "CRC-CHECKPOINT GATE: PASS")
endif()

# Stochastic Binary Lambda Calculus (ADR-0017): the gate runs the core.sblc
# suite on JIT and AOT, requires every oracle on both engines and
# byte-identical output (fixed-seed parity), and writes its ICC trace into
# the build tree.
if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run)
    add_test(NAME sblc_gate
        COMMAND ${CMAKE_COMMAND} -E env
            "BUILD_DIR=${CMAKE_CURRENT_BINARY_DIR}"
            "TRACE_DIR=${CMAKE_CURRENT_BINARY_DIR}/sblc-gate-traces"
            bash "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_sblc_gate.sh")
    set_tests_properties(sblc_gate PROPERTIES
        TIMEOUT 600
        LABELS "stdlib;sblc;parity"
        PASS_REGULAR_EXPRESSION "SBLC GATE: PASS"
        FAIL_REGULAR_EXPRESSION "SBLC GATE: FAIL|LLVM module verification failed|fatal signal")
    if(UNIX)
        add_test(NAME sblc_resume_gate
            COMMAND ${CMAKE_COMMAND} -E env
                "ESHKOL_BIN=$<TARGET_FILE:eshkol-run>"
                bash "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_sblc_resume_gate.sh")
        set_tests_properties(sblc_resume_gate PROPERTIES
            TIMEOUT 600 LABELS "stdlib;sblc;parity")
        add_test(NAME sblc_checkpoint_gate
            COMMAND ${CMAKE_COMMAND} -E env "ESHKOL_BIN=$<TARGET_FILE:eshkol-run>"
                bash "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_sblc_checkpoint_gate.sh")
        set_tests_properties(sblc_checkpoint_gate PROPERTIES
            TIMEOUT 1800 LABELS "stdlib;sblc;parity")
        add_test(NAME sblc_update_gate
            COMMAND ${CMAKE_COMMAND} -E env "ESHKOL_BIN=$<TARGET_FILE:eshkol-run>"
                bash "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_sblc_update_gate.sh")
        set_tests_properties(sblc_update_gate PROPERTIES
            TIMEOUT 1800 LABELS "stdlib;sblc;dbsp;parity")
        add_test(NAME sblc_relax_gate
            COMMAND ${CMAKE_COMMAND} -E env "ESHKOL_BIN=$<TARGET_FILE:eshkol-run>"
                bash "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_sblc_relax_gate.sh")
        set_tests_properties(sblc_relax_gate PROPERTIES
            TIMEOUT 600
            LABELS "stdlib;sblc;ad;parity"
            PASS_REGULAR_EXPRESSION "SBLC RELAX GATE: PASS"
            FAIL_REGULAR_EXPRESSION "SBLC RELAX RESULT: FAIL|LLVM module verification failed|fatal signal")
    endif()
endif()

# Mathematics examples with exact verdicts: the incompressible porous media
# local velocity expansion, and classifying spaces / Dijkgraaf-Witten state sums.
#
# Same shape as the Navier-Stokes block above: each program exits nonzero on
# any failed check and the CTest entries pin the verdict line in JIT and AOT.
# The test names are the criterion ids used by the ipm-local-expansion and
# dw-classifying-space oracles in .icc/completion-oracles.yaml.
if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run)
    set(ESHKOL_IPM_EXAMPLES
        ipm_velocity_expansion_closes    mathematics_ipm_velocity_expansion
        dw_classifying_space_state_sums  mathematics_classifying_space_dijkgraaf_witten
        dw_group_cohomology_order_eight  mathematics_group_cohomology_order_eight
        dw_cohomology_rings_cup_products mathematics_cohomology_rings_cup_products
        dw_cohomology_rings_nonabelian   mathematics_cohomology_rings_nonabelian
        sheaf_finite_spaces_cech_descent mathematics_finite_spaces_sheaf_cohomology
        sheaf_finite_site_sheafification mathematics_finite_site_sheafification
        dw_finite_model_three_torus      mathematics_finite_model_three_torus_gauge_theory
        hocolim_grothendieck_borel       mathematics_homotopy_colimits_grothendieck
        sheaf_descent_hypercohomology    mathematics_descent_hypercohomology
        hocolim_two_groups_postnikov     mathematics_two_groups_postnikov
        hocolim_kan_complexes_horns      mathematics_kan_complexes_horns
        stacks_nonabelian_descent        mathematics_stacks_nonabelian_descent
        yetter_two_group_invariants      mathematics_yetter_two_group_invariants
        yetter_lens_spaces               mathematics_lens_spaces_yetter
        yetter_three_torus_finite_model  mathematics_yetter_three_torus_finite_model
        torsion_lens_spaces_reidemeister mathematics_lens_spaces_reidemeister_torsion
        tv_turaev_viro_cyclotomic        mathematics_turaev_viro_cyclotomic
        descent_two_descent_cech_nerves  mathematics_two_descent_cech_nerves
        postnikov_four_manifolds_second_k mathematics_four_manifolds_second_k_invariant
        postnikov_cp2_connected_sums     mathematics_cp2_symmetric_square_connected_sums
        hodge_fermat_quartic_fourfold    mathematics_hodge_classes_fermat_quartic_fourfold
        hodge_fermat_sweep_default       mathematics_fermat_hodge_classes_sweep
        cat_finite_categories_kan        mathematics_finite_categories_kan_extensions
        cat_presheaf_topos_internal_logic mathematics_presheaf_topos_internal_logic
        cat_sheafification_descent_kan   mathematics_sheafification_descent_kan
        cat_abelian_sheaves_finite_site  mathematics_abelian_sheaves_finite_site
        hodge_aoki_cycles_fermat_sextic  mathematics_aoki_cycles_fermat_sextic
        hodge_aoki_surface_sweep_default mathematics_aoki_cycles_fermat_surfaces_sweep
        rings_functor_of_points          mathematics_functor_of_points)
    list(LENGTH ESHKOL_IPM_EXAMPLES _ipm_len)
    math(EXPR _ipm_last "${_ipm_len} - 1")
    foreach(_ipm_i RANGE 0 ${_ipm_last} 2)
        math(EXPR _ipm_j "${_ipm_i} + 1")
        list(GET ESHKOL_IPM_EXAMPLES ${_ipm_i} _ipm_name)
        list(GET ESHKOL_IPM_EXAMPLES ${_ipm_j} _ipm_file)
        set(_ipm_src "${CMAKE_CURRENT_SOURCE_DIR}/examples/${_ipm_file}.esk")
        if(EXISTS "${_ipm_src}")
            add_test(NAME ${_ipm_name}_jit
                COMMAND $<TARGET_FILE:eshkol-run> -r "${_ipm_src}")
            set_tests_properties(${_ipm_name}_jit PROPERTIES
                TIMEOUT 180
                ENVIRONMENT "ESHKOL_JIT_CACHE_DIR=${CMAKE_CURRENT_BINARY_DIR}/ipm-jit-cache"
                PASS_REGULAR_EXPRESSION "RESULT: ALL PASS"
                FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAILURES DETECTED|LLVM module verification failed|fatal signal")
            add_test(NAME ${_ipm_name}_aot
                COMMAND sh -c
                    "'$<TARGET_FILE:eshkol-run>' -o '${CMAKE_CURRENT_BINARY_DIR}/${_ipm_name}_aot' '${_ipm_src}' && '${CMAKE_CURRENT_BINARY_DIR}/${_ipm_name}_aot'")
            set_tests_properties(${_ipm_name}_aot PROPERTIES
                TIMEOUT 600
                ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib"
                PASS_REGULAR_EXPRESSION "RESULT: ALL PASS"
                FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAILURES DETECTED|LLVM module verification failed|fatal signal")
        endif()
    endforeach()
    # These consumers now require the shared field module from this checkout.
    set_property(TEST torsion_lens_spaces_reidemeister_jit tv_turaev_viro_cyclotomic_jit
                      sheaf_finite_spaces_cech_descent_jit sheaf_finite_site_sheafification_jit
                      cat_presheaf_topos_internal_logic_jit cat_finite_categories_kan_jit
                      cat_sheafification_descent_kan_jit hocolim_grothendieck_borel_jit
        APPEND PROPERTY ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib")
    # The functor-of-points example runs on core.ring and core.multimodular.
    set_property(TEST rings_functor_of_points_jit
        APPEND PROPERTY ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib")
    # The finite-categories, sheafification and homotopy-colimit programs load
    # core.category; compiling the library is most of their time.
    foreach(_category_example cat_finite_categories_kan cat_sheafification_descent_kan hocolim_grothendieck_borel)
        if(TEST ${_category_example}_jit)
            set_tests_properties(${_category_example}_jit ${_category_example}_aot PROPERTIES TIMEOUT 600)
        endif()
    endforeach()
    # The order-eight program eliminates five 343 x 2401 integer matrices;
    # about 90 s on an arm64 laptop, so it gets its own budget.
    if(TEST dw_group_cohomology_order_eight_jit)
        set_tests_properties(dw_group_cohomology_order_eight_jit PROPERTIES TIMEOUT 900)
        set_tests_properties(dw_group_cohomology_order_eight_aot PROPERTIES TIMEOUT 900)
    endif()
    if(TEST hocolim_two_groups_postnikov_jit)
        set_tests_properties(hocolim_two_groups_postnikov_jit PROPERTIES TIMEOUT 900)
        set_tests_properties(hocolim_two_groups_postnikov_aot PROPERTIES TIMEOUT 900)
    endif()
    if(TEST dw_finite_model_three_torus_jit)
        set_tests_properties(dw_finite_model_three_torus_jit PROPERTIES TIMEOUT 900)
        set_tests_properties(dw_finite_model_three_torus_aot PROPERTIES TIMEOUT 900)
    endif()
    if(TEST dw_cohomology_rings_nonabelian_jit)
        set_tests_properties(dw_cohomology_rings_nonabelian_jit PROPERTIES TIMEOUT 900)
        set_tests_properties(dw_cohomology_rings_nonabelian_aot PROPERTIES TIMEOUT 900)
    endif()
    if(TEST postnikov_cp2_connected_sums_jit)
        set_tests_properties(postnikov_cp2_connected_sums_jit PROPERTIES TIMEOUT 1800)
        set_tests_properties(postnikov_cp2_connected_sums_aot PROPERTIES TIMEOUT 1800)
    endif()
    if(TEST descent_two_descent_cech_nerves_jit)
        set_tests_properties(descent_two_descent_cech_nerves_jit PROPERTIES TIMEOUT 900)
        set_tests_properties(descent_two_descent_cech_nerves_aot PROPERTIES TIMEOUT 900)
    endif()
    if(TEST yetter_three_torus_finite_model_jit)
        set_tests_properties(yetter_three_torus_finite_model_jit PROPERTIES TIMEOUT 900)
        set_tests_properties(yetter_three_torus_finite_model_aot PROPERTIES TIMEOUT 900)
    endif()
    # The algebraic-topology examples written on core.simplicial and
    # core.homological (ADR-0037) compile those libraries with the program,
    # so each gets the budget of a library suite.
    set(ESHKOL_SIMPLICIAL_EXAMPLES hocolim_kan_complexes_horns hocolim_two_groups_postnikov
        dw_cohomology_rings_cup_products dw_cohomology_rings_nonabelian dw_group_cohomology_order_eight
        postnikov_four_manifolds_second_k sheaf_descent_hypercohomology)
    foreach(_sx ${ESHKOL_SIMPLICIAL_EXAMPLES})
        if(TEST ${_sx}_jit)
            set_property(TEST ${_sx}_jit APPEND PROPERTY ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib")
            set_tests_properties(${_sx}_jit ${_sx}_aot PROPERTIES TIMEOUT 1200)
        endif()
    endforeach()
endif()

# Scoped hawkes-live consumer.
include("${CMAKE_CURRENT_SOURCE_DIR}/repro/hawkes-live/CTest.cmake")

# Maintained named-axis DBSP tensor examples, with exact verdicts in JIT/AOT.
if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run)
    set(ESHKOL_DBSP_EXAMPLES
        dbsp_tensor_circuit_example mathematics_dbsp_tensor_circuit
        dbsp_checkpoint_restart_example dbsp_checkpoint_restart)
    list(LENGTH ESHKOL_DBSP_EXAMPLES _dbsp_len)
    math(EXPR _dbsp_last "${_dbsp_len} - 1")
    foreach(_dbsp_i RANGE 0 ${_dbsp_last} 2)
        math(EXPR _dbsp_j "${_dbsp_i} + 1")
        list(GET ESHKOL_DBSP_EXAMPLES ${_dbsp_i} _dbsp_name)
        list(GET ESHKOL_DBSP_EXAMPLES ${_dbsp_j} _dbsp_file)
        set(_dbsp_src "${CMAKE_CURRENT_SOURCE_DIR}/examples/${_dbsp_file}.esk")
        if(EXISTS "${_dbsp_src}")
            add_test(NAME ${_dbsp_name}_jit COMMAND $<TARGET_FILE:eshkol-run> -r "${_dbsp_src}"
                "-L${CMAKE_CURRENT_BINARY_DIR}")
            set_tests_properties(${_dbsp_name}_jit PROPERTIES
                TIMEOUT 180
                ENVIRONMENT "${STDLIB_CODEGEN_ENV};ESHKOL_JIT_CACHE=0;ESHKOL_JIT_CACHE_DIR=${CMAKE_CURRENT_BINARY_DIR}/dbsp-jit-cache"
                PASS_REGULAR_EXPRESSION "RESULT: ALL PASS"
                FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|ERROR:|JIT session error:|LLVM module verification failed|fatal signal")
            add_test(NAME ${_dbsp_name}_aot
                COMMAND ${CMAKE_COMMAND}
                    "-DESHKOL_RUN=$<TARGET_FILE:eshkol-run>"
                    "-DESHKOL_SOURCE=${_dbsp_src}"
                    "-DESHKOL_BINARY=${CMAKE_CURRENT_BINARY_DIR}/${_dbsp_name}_aot${CMAKE_EXECUTABLE_SUFFIX}"
                    "-DESHKOL_LINK_DIR=${CMAKE_CURRENT_BINARY_DIR}"
                    "-DESHKOL_VERDICT=ALL PASS"
                    -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_stdlib_aot.cmake")
            set_tests_properties(${_dbsp_name}_aot PROPERTIES
                TIMEOUT 240
                ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib"
                PASS_REGULAR_EXPRESSION "RESULT: ALL PASS"
                FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|ERROR:|JIT session error:|LLVM module verification failed|fatal signal")
        endif()
    endforeach()
endif()

# core.reasoning (ADR-0051): goal-directed proof search with tabling, stratified
# Datalog on DBSP circuits, finite-domain constraints, CDCL SAT with DRAT
# proofs, the triple store, knowledge-graph embeddings, incremental ansatz
# search, and the cross-engine soundness suite; JIT and AOT.
if(ESHKOL_BUILD_TESTS AND TARGET eshkol-run)
    foreach(_reasoning_suite reasoning_prolog_test reasoning_datalog_test reasoning_fd_test
            reasoning_sat_test reasoning_kg_test reasoning_kge_test reasoning_ansatz_test
            reasoning_soundness_test)
        add_test(NAME ${_reasoning_suite}_jit
            COMMAND $<TARGET_FILE:eshkol-run> -r "${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/${_reasoning_suite}.esk")
        add_test(NAME ${_reasoning_suite}_aot COMMAND ${CMAKE_COMMAND}
            "-DESHKOL_RUN=$<TARGET_FILE:eshkol-run>"
            "-DESHKOL_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/tests/stdlib/${_reasoning_suite}.esk"
            "-DESHKOL_BINARY=${CMAKE_CURRENT_BINARY_DIR}/${_reasoning_suite}_aot${CMAKE_EXECUTABLE_SUFFIX}"
            "-DESHKOL_LINK_DIR=${CMAKE_CURRENT_BINARY_DIR}"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_stdlib_aot.cmake")
        set_tests_properties(${_reasoning_suite}_jit ${_reasoning_suite}_aot PROPERTIES
            TIMEOUT 600
            ENVIRONMENT "ESHKOL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/lib;ESHKOL_JIT_CACHE=0"
            PASS_REGULAR_EXPRESSION "PASS: ${_reasoning_suite}"
            FAIL_REGULAR_EXPRESSION "FAIL:|RESULT: FAIL|error:|Unhandled exception|LLVM module verification failed|fatal signal")
    endforeach()
endif()

# AI-discovered-algorithm witness examples: each program is a compile-and-run
# exact-verdict check reproducing a published machine-discovered construction
# (AlphaTensor rank-47/rank-23 F2 matrix multiplication, a FunSearch cap-set
# lower bound, and a Jacobian-conjecture counterexample's fiber geometry).
# Same shape as the Navier-Stokes and mathematics-examples blocks above: each
