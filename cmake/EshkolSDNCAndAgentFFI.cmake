# ===== SDNC Paper Artifact: weight_matrices ============================# The paper "The Self-Differentiating Neural Computer: Computable Transformers
# via Analytical Weight Construction" (tsotchke 2026) reports a 2.8M-parameter
# transformer (d_model=128, n_layers=6, FFN=1024) whose weights ARE the Eshkol
# VM's microcode. The verification suite runs the same programs three
# ways (reference C interpreter / simulated transformer / matrix forward pass)
# and asserts bit-identical agreement.
#
# `lib/backend/weight_matrices.c` is a standalone program with its own main();
# it is NOT compiled into libeshkol-static (see the `lib/backend/[^/]*\\.c$`
# exclude regex above). Build it as a dedicated executable so
# `scripts/paper/export_weights.sh` and `scripts/paper/run_paper_suite.sh`
# can invoke it without out-of-band compile commands.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/lib/backend/weight_matrices.c")
    add_executable(weight_matrices lib/backend/weight_matrices.c)
    target_include_directories(weight_matrices PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/inc
        ${CMAKE_CURRENT_SOURCE_DIR}/lib/backend
        ${CMAKE_CURRENT_SOURCE_DIR}/lib/core
    )
    # The standalone interpreter includes VM units directly, while its arena
    # hooks come from the normal runtime archive. Permit the intentional
    # overlap so ELF linkers do not reject the paper artifact executable.
    target_link_libraries(weight_matrices PRIVATE eshkol-static m)
    if(APPLE)
        target_link_options(weight_matrices PRIVATE "-Wl,-multiply_defined,suppress")
    elseif(UNIX)
        target_link_options(weight_matrices PRIVATE "-Wl,--allow-multiple-definition")
    endif()
    if(UNIX AND NOT APPLE)
        target_link_libraries(weight_matrices PRIVATE pthread)
    endif()
    set_target_properties(weight_matrices PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/tools
    )
    if(ESHKOL_BUILD_TESTS)
        add_test(
            NAME sdnc_paper_weight_tests
            COMMAND $<TARGET_FILE:weight_matrices>
        )
        # The suite count grows as VM-as-transformer coverage expands.
        set_tests_properties(sdnc_paper_weight_tests PROPERTIES
            PASS_REGULAR_EXPRESSION "Results: [0-9]+ passed, 0 failed"
        )

        # Exact-forward control fine-tuning (ADR 0032): record every
        # transition of the verifier battery, switch off the ADD dispatch,
        # show that the exact control derivative is identically zero, repair
        # with smoothed-backward-ranked / exact-forward-accepted threshold
        # moves, then require the full battery and every recorded transition
        # byte for byte. Writes the weights and transitions the core.sdnc
        # surface test loads. The 11 checks are pinned so a check that stops
        # running cannot stay green.
        set(ESHKOL_SDNC_FINETUNE_ARTIFACTS ${CMAKE_CURRENT_BINARY_DIR}/sdnc_finetune)
        file(MAKE_DIRECTORY ${ESHKOL_SDNC_FINETUNE_ARTIFACTS})
        add_test(
            NAME sdnc_control_finetune
            COMMAND $<TARGET_FILE:weight_matrices> --control-finetune
                    --artifacts ${ESHKOL_SDNC_FINETUNE_ARTIFACTS}
        )
        set_tests_properties(sdnc_control_finetune PROPERTIES
            PASS_REGULAR_EXPRESSION "Control fine-tune: 11 passed, 0 failed"
            FIXTURES_SETUP sdnc_finetune_artifacts
            TIMEOUT 1800
        )
    endif()
endif()

# Unit checks of the fine-tuning facility: shared logistic/softmax VJP rule
# against central differences, beta = 1 bit-identity, saturation, tied gates,
# SDTR/QLMW round trips and a synthetic repair.
if(ESHKOL_BUILD_TESTS AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/sdnc/sdnc_finetune_unit_test.c")
    add_executable(sdnc_finetune_unit_test
        tests/sdnc/sdnc_finetune_unit_test.c
        lib/core/sdnc_finetune.c)
    target_include_directories(sdnc_finetune_unit_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/inc
        ${CMAKE_CURRENT_SOURCE_DIR}/lib/core)
    if(NOT ESHKOL_USING_MSVC)
        target_link_libraries(sdnc_finetune_unit_test PRIVATE m)
    endif()
    set(ESHKOL_SDNC_FINETUNE_UNIT_DIR ${CMAKE_CURRENT_BINARY_DIR}/sdnc_finetune_unit)
    file(MAKE_DIRECTORY ${ESHKOL_SDNC_FINETUNE_UNIT_DIR})
    add_test(NAME sdnc_finetune_unit
             COMMAND sdnc_finetune_unit_test ${ESHKOL_SDNC_FINETUNE_UNIT_DIR})
    set_tests_properties(sdnc_finetune_unit PROPERTIES
        PASS_REGULAR_EXPRESSION "Results: 21 passed, 0 failed")
endif()

# core.sdnc surface of the same repair (sdnc-load-weights!, sdnc-mismatches,
# sdnc-repair!, smoothed sdnc-weight-grad) on the artifacts written above.
if(ESHKOL_BUILD_TESTS AND TARGET weight_matrices AND TARGET eshkol-run AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/sdnc/sdnc_finetune_test.esk")
    add_test(NAME sdnc_finetune_surface_jit
             COMMAND $<TARGET_FILE:eshkol-run> -r
                     "${CMAKE_CURRENT_SOURCE_DIR}/tests/sdnc/sdnc_finetune_test.esk"
                     "-L${CMAKE_CURRENT_BINARY_DIR}")
    set_tests_properties(sdnc_finetune_surface_jit PROPERTIES
        ENVIRONMENT "ESHKOL_SDNC_ARTIFACTS=${CMAKE_CURRENT_BINARY_DIR}/sdnc_finetune"
        FIXTURES_REQUIRED sdnc_finetune_artifacts
        PASS_REGULAR_EXPRESSION "Results: 16 passed, 0 failed"
        TIMEOUT 1200)
endif()

# Scoped hawkes-staging consumer.
include("${CMAKE_CURRENT_SOURCE_DIR}/repro/hawkes-staging/CTest.cmake")

# ===== SDNC training-mode module: weight-matrix backward pass ==========# `lib/backend/qllm_backward.c` is the reverse-mode (backward) companion to the
# analytical forward constructor in weight_matrices.c: it differentiates the
# same six-layer computable-transformer weight matrices so they become
# trainable. The math is precision-generic (`qllm_real`, default float => the
# QLMW/InterpreterWeights layout is byte-identical). Build it as a small static
# library so the backward surface is compiled by the normal build rather than
# living as source-only dead code.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/lib/backend/qllm_backward.c")
    add_library(eshkol-qllm-backward STATIC lib/backend/qllm_backward.c)
    target_include_directories(eshkol-qllm-backward PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/inc
    )
    if(NOT ESHKOL_USING_MSVC)
        target_link_libraries(eshkol-qllm-backward PUBLIC m)
    endif()

    # Gradient-check test: numerical (central finite difference) vs. analytical
    # gradient through the FFN backward passes. Compiled in double precision so
    # the finite-difference floor drops far below the documented 1e-6 bar; the
    # backward source is recompiled here with QLLM_REAL=double (the production
    # library above stays float).
    if(ESHKOL_BUILD_TESTS AND
       EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/backend/qllm_backward_gradcheck_test.c")
        add_executable(qllm_attention_weights_test tests/backend/qllm_attention_weights_test.c)
        target_include_directories(qllm_attention_weights_test PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/inc ${CMAKE_CURRENT_SOURCE_DIR}/lib/backend
            ${CMAKE_CURRENT_SOURCE_DIR}/lib/core)
        target_link_libraries(qllm_attention_weights_test PRIVATE eshkol-qllm-backward eshkol-static m)
        if(UNIX AND NOT APPLE)
            target_link_options(qllm_attention_weights_test PRIVATE "-Wl,--allow-multiple-definition")
        elseif(APPLE)
            target_link_options(qllm_attention_weights_test PRIVATE "-Wl,-multiply_defined,suppress")
        endif()
        add_test(NAME qllm_attention_weights COMMAND qllm_attention_weights_test)
        add_executable(qllm_backward_gradcheck_test
            tests/backend/qllm_backward_gradcheck_test.c
            lib/backend/qllm_backward.c)
        target_compile_definitions(qllm_backward_gradcheck_test PRIVATE QLLM_REAL=double)
        target_include_directories(qllm_backward_gradcheck_test PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/inc
        )
        if(NOT ESHKOL_USING_MSVC)
            target_link_libraries(qllm_backward_gradcheck_test PRIVATE m)
        endif()
        add_test(
            NAME qllm_backward_gradcheck
            COMMAND $<TARGET_FILE:qllm_backward_gradcheck_test>
        )
        set_tests_properties(qllm_backward_gradcheck PROPERTIES
            PASS_REGULAR_EXPRESSION "Results: 2 passed, 0 failed"
        )
    endif()
endif()

# ===== qLLM bridge end-to-end gate ====================================# Proves the bridge is wired in the only way that counts: a real computation
# runs through the forward entry points in lib/bridge/qllm_bridge.cpp, is
# backpropagated through the backward rules in lib/bridge/tensor_backward.cpp
# (which shipped compiled but unreachable, because nothing created an
# AD_NODE_TENSOR_* node for them), and the gradients are checked against
# central finite differences of the same forward. Also covers the float32
# interop round-trip and the bridge lifecycle.
if(ESHKOL_BUILD_TESTS AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/bridge/qllm_bridge_gradcheck_test.cpp")
    add_executable(qllm_bridge_gradcheck_test
        tests/bridge/qllm_bridge_gradcheck_test.cpp)
    target_compile_features(qllm_bridge_gradcheck_test PRIVATE cxx_std_20)
    target_include_directories(qllm_bridge_gradcheck_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    eshkol_target_llvm_includes(qllm_bridge_gradcheck_test)
    if(LLVM_LIBRARY_DIRS)
        target_link_directories(qllm_bridge_gradcheck_test PRIVATE ${LLVM_LIBRARY_DIRS})
    endif()
    target_link_libraries(qllm_bridge_gradcheck_test PRIVATE
        eshkol-static ${ESHKOL_EXTRA_LINK_LIBS} ${LLVM_LIBS_LIST} ${LLVM_SYSTEM_LIBS_LIST})
    add_test(NAME qllm_bridge_gradcheck COMMAND qllm_bridge_gradcheck_test)
    set_tests_properties(qllm_bridge_gradcheck PROPERTIES
        # 7 pipeline gradchecks + indexed cross-entropy + conversion + lifecycle.
        # The count is pinned deliberately: "0 failed" would stay
        # green if a check silently stopped running.
        PASS_REGULAR_EXPRESSION "Results: 10 passed, 0 failed"
    )
endif()

# ===== Bridge AD-node producer gradchecks =============================# ad_tensor_embedding and ad_frechet_mean are the forward halves that were
# missing for AD_NODE_TENSOR_EMBEDDING and AD_NODE_FRECHET_MEAN: both backward
# rules shipped and were gradchecked, but only against nodes the tests
# assembled by hand, which cannot detect a producer that fills the contract
# wrongly. Every check here records its node through the real forward entry
# point. Each gradient is checked against an EXACT analytic reference (the
# scatter-add adjoint; the closed-form Euclidean mean; the coincident-point
# limit in the hyperbolic regime) and, where no closed form exists, against
# central finite differences of the same forward.
if(ESHKOL_BUILD_TESTS AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/bridge/qllm_bridge_producer_gradcheck_test.cpp")
    add_executable(qllm_bridge_producer_gradcheck_test
        tests/bridge/qllm_bridge_producer_gradcheck_test.cpp)
    target_compile_features(qllm_bridge_producer_gradcheck_test PRIVATE cxx_std_20)
    target_include_directories(qllm_bridge_producer_gradcheck_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    eshkol_target_llvm_includes(qllm_bridge_producer_gradcheck_test)
    if(LLVM_LIBRARY_DIRS)
        target_link_directories(qllm_bridge_producer_gradcheck_test PRIVATE ${LLVM_LIBRARY_DIRS})
    endif()
    target_link_libraries(qllm_bridge_producer_gradcheck_test PRIVATE
        eshkol-static ${ESHKOL_EXTRA_LINK_LIBS} ${LLVM_LIBS_LIST} ${LLVM_SYSTEM_LIBS_LIST})
    add_test(NAME qllm_bridge_producer_gradcheck
             COMMAND qllm_bridge_producer_gradcheck_test)
    set_tests_properties(qllm_bridge_producer_gradcheck PROPERTIES
        # 5 embedding checks + 4 Frechet checks. Pinned deliberately: a bare
        # "0 failed" would stay green if a check silently stopped running.
        PASS_REGULAR_EXPRESSION "Results: 9 passed, 0 failed"
    )
endif()

# ===== Geometric bridge backwards (SW-65) =============================# ad_hyperbolic_distance / ad_poincare_exp_map / ad_poincare_log_map /
# ad_geodesic_attention record tensor-valued AD nodes whose type numbers sit in
# the band the dispatcher treated as scalar-only, so their absent backwards were
# SILENT: every input gradient came back 0.0 with no diagnostic. This gate
# checks the four new rules against the committed qllm_oracle golden Jacobians,
# the conformal-factor identity, the exp/log inverse-Jacobian identity and
# finite differences, and red-proofs the registry's UNREGISTERED refusal that
# stops a fifth op joining the family.
if(ESHKOL_BUILD_TESTS AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/bridge/qllm_bridge_geometric_gradcheck_test.cpp")
    add_executable(qllm_bridge_geometric_gradcheck_test
        tests/bridge/qllm_bridge_geometric_gradcheck_test.cpp)
    target_compile_features(qllm_bridge_geometric_gradcheck_test PRIVATE cxx_std_20)
    target_include_directories(qllm_bridge_geometric_gradcheck_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    eshkol_target_llvm_includes(qllm_bridge_geometric_gradcheck_test)
    if(LLVM_LIBRARY_DIRS)
        target_link_directories(qllm_bridge_geometric_gradcheck_test PRIVATE ${LLVM_LIBRARY_DIRS})
    endif()
    target_link_libraries(qllm_bridge_geometric_gradcheck_test PRIVATE
        eshkol-static ${ESHKOL_EXTRA_LINK_LIBS} ${LLVM_LIBS_LIST} ${LLVM_SYSTEM_LIBS_LIST})
    add_test(NAME qllm_bridge_geometric_gradcheck
             COMMAND qllm_bridge_geometric_gradcheck_test)
    set_tests_properties(qllm_bridge_geometric_gradcheck PROPERTIES
        # 3 distance + 5 exp/log + 3 geodesic + 2 structural, then 25 for the
        # SW-76 contract. Boundary (19): 4 near-boundary exactness (distance
        # identity, distance FD, exp/log inverse, artanh-near-1) + 1
        # stable near-antipodal log + 8 on/outside-boundary refusals + 3 NaN
        # refusals + 3 geodesic slice. Curvature sign and branches: 3
        # Poincare-only ops refusing K >= 0 and NaN + 1 K=0-was-hyperbolic + 1
        # all-keys-off-manifold. Euclidean/spherical attention gradchecks and
        # the VM/bridge agreement add 4 checks: adversarial reverse, stable
        # close-distance reverse, VM softmax, and attention domain/shape cases.
        # Pinned: a bare "0 failed" would stay green if a check silently
        # stopped running.
        PASS_REGULAR_EXPRESSION "Results: 44 passed, 0 failed"
    )
endif()

if(ESHKOL_BUILD_TESTS AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/bridge/qllm_bridge_geometric_scaled_gradcheck_test.cpp")
    add_executable(qllm_bridge_geometric_scaled_gradcheck_test
        tests/bridge/qllm_bridge_geometric_scaled_gradcheck_test.cpp)
    target_compile_features(qllm_bridge_geometric_scaled_gradcheck_test PRIVATE cxx_std_20)
    target_include_directories(qllm_bridge_geometric_scaled_gradcheck_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    eshkol_target_llvm_includes(qllm_bridge_geometric_scaled_gradcheck_test)
    if(LLVM_LIBRARY_DIRS)
        target_link_directories(qllm_bridge_geometric_scaled_gradcheck_test PRIVATE ${LLVM_LIBRARY_DIRS})
    endif()
    target_link_libraries(qllm_bridge_geometric_scaled_gradcheck_test PRIVATE
        eshkol-static ${ESHKOL_EXTRA_LINK_LIBS} ${LLVM_LIBS_LIST} ${LLVM_SYSTEM_LIBS_LIST})
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        find_library(ESHKOL_QUADMATH_LIBRARY quadmath)
        if(ESHKOL_QUADMATH_LIBRARY)
            target_link_libraries(qllm_bridge_geometric_scaled_gradcheck_test PRIVATE
                ${ESHKOL_QUADMATH_LIBRARY})
        else()
            target_compile_definitions(qllm_bridge_geometric_scaled_gradcheck_test PRIVATE
                ESHKOL_DISABLE_BINARY128=1)
        endif()
    endif()
    add_test(NAME qllm_bridge_geometric_scaled_gradcheck
             COMMAND qllm_bridge_geometric_scaled_gradcheck_test)
    set_tests_properties(qllm_bridge_geometric_scaled_gradcheck PROPERTIES
        # Existing 136 scaled cases plus the n=1..64 boundary sweep, the
        # K=-2^404 curvature-Hessian regression, and the small-q binary128
        # witness/sweep.
        PASS_REGULAR_EXPRESSION "Results: 139 passed, 0 failed")
endif()

if(ESHKOL_BUILD_TESTS AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/bridge/riemannian_core_adversarial_regression_test.cpp")
    add_executable(riemannian_core_adversarial_regression_test
        tests/bridge/riemannian_core_adversarial_regression_test.cpp)
    target_compile_features(riemannian_core_adversarial_regression_test PRIVATE cxx_std_20)
    target_include_directories(riemannian_core_adversarial_regression_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    add_test(NAME riemannian_core_adversarial_regression
             COMMAND riemannian_core_adversarial_regression_test)
    set_tests_properties(riemannian_core_adversarial_regression PROPERTIES
        PASS_REGULAR_EXPRESSION "Results: 8 passed, 0 failed")
endif()

# ADR-0018 reference-grid gate: the f64 signed-curvature chart against an
# independent binary128 reference at every finite binade of K, both signs.
# Header-only. With binary128 (GCC/Clang + libquadmath) it runs the full grid
# and re-derives the committed golden subset bit for bit; elsewhere it checks
# the core against that golden subset.
if(ESHKOL_BUILD_TESTS AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/bridge/signed_curvature_reference_grid_test.cpp")
    add_executable(signed_curvature_reference_grid_test
        tests/bridge/signed_curvature_reference_grid_test.cpp)
    target_compile_features(signed_curvature_reference_grid_test PRIVATE cxx_std_20)
    target_include_directories(signed_curvature_reference_grid_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/inc ${CMAKE_CURRENT_SOURCE_DIR}/tests/bridge)
    # The toolchain's own libquadmath (GCC ships it beside its runtime, outside
    # the default library search path): probe by linking, not by find_library.
    include(CheckCXXSourceCompiles)
    set(_eshkol_saved_required_libraries "${CMAKE_REQUIRED_LIBRARIES}")
    set(CMAKE_REQUIRED_LIBRARIES quadmath)
    check_cxx_source_compiles(
        "#include <quadmath.h>\nint main() { __float128 x = 2; return (int)sqrtq(x); }"
        ESHKOL_HAVE_LIBQUADMATH)
    set(CMAKE_REQUIRED_LIBRARIES "${_eshkol_saved_required_libraries}")
    if(ESHKOL_HAVE_LIBQUADMATH)
        target_link_libraries(signed_curvature_reference_grid_test PRIVATE quadmath)
    else()
        target_compile_definitions(signed_curvature_reference_grid_test PRIVATE
            ESHKOL_DISABLE_BINARY128=1)
    endif()
    add_test(NAME signed_curvature_reference_grid
             COMMAND signed_curvature_reference_grid_test)
    set_tests_properties(signed_curvature_reference_grid PROPERTIES
        TIMEOUT 600
        PASS_REGULAR_EXPRESSION "Results: [0-9]+ passed, 0 failed"
        FAIL_REGULAR_EXPRESSION "FAIL:")
endif()

if(ESHKOL_BUILD_TESTS AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/bridge/qllm_bridge_geometry_surface_regression_test.cpp")
    add_executable(qllm_bridge_geometry_surface_regression_test
        tests/bridge/qllm_bridge_geometry_surface_regression_test.cpp)
    target_compile_features(qllm_bridge_geometry_surface_regression_test PRIVATE cxx_std_20)
    target_include_directories(qllm_bridge_geometry_surface_regression_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    eshkol_target_llvm_includes(qllm_bridge_geometry_surface_regression_test)
    if(LLVM_LIBRARY_DIRS)
        target_link_directories(qllm_bridge_geometry_surface_regression_test PRIVATE ${LLVM_LIBRARY_DIRS})
    endif()
    target_link_libraries(qllm_bridge_geometry_surface_regression_test PRIVATE
        eshkol-static ${ESHKOL_EXTRA_LINK_LIBS} ${LLVM_LIBS_LIST} ${LLVM_SYSTEM_LIBS_LIST})
    add_test(NAME qllm_bridge_geometry_surface_regression
             COMMAND qllm_bridge_geometry_surface_regression_test)
    set_tests_properties(qllm_bridge_geometry_surface_regression PROPERTIES
        PASS_REGULAR_EXPRESSION "Results: 4 passed, 0 failed")
endif()

# ===== Squared geodesic distance (SW-68) ==============================# The closed-form log-map rule is checked through the real producer and
# reverse sweep. Exact diagonal cases, independent identities, audit numeric
# counterexamples, qLLM golden vectors, boundary refusals, and finite
# differences cover the native bridge.
if(ESHKOL_BUILD_TESTS AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/bridge/squared_distance_gradcheck_test.cpp")
    add_executable(squared_distance_gradcheck_test
        tests/bridge/squared_distance_gradcheck_test.cpp)
    target_compile_features(squared_distance_gradcheck_test PRIVATE cxx_std_20)
    target_include_directories(squared_distance_gradcheck_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/inc)
    eshkol_target_llvm_includes(squared_distance_gradcheck_test)
    if(LLVM_LIBRARY_DIRS)
        target_link_directories(squared_distance_gradcheck_test PRIVATE ${LLVM_LIBRARY_DIRS})
    endif()
    target_link_libraries(squared_distance_gradcheck_test PRIVATE
        eshkol-static ${ESHKOL_EXTRA_LINK_LIBS} ${LLVM_LIBS_LIST} ${LLVM_SYSTEM_LIBS_LIST})
    add_test(NAME squared_distance_gradcheck
             COMMAND squared_distance_gradcheck_test)
    set_tests_properties(squared_distance_gradcheck PROPERTIES
        PASS_REGULAR_EXPRESSION "Results: 50 passed, 0 failed")
endif()

# ===== SDNC runtime tool: execute programs through the weight matrices =# `lib/backend/qllm_interpreter.c` loads a QLMW v3 weight file (produced by the
# weight_matrices tool) and executes Eshkol bytecode by running the transformer
# forward pass — the weights ARE the interpreter. Standalone main(); the
# default build uses the portable C reference matmul (no external qLLM dep).
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/lib/backend/qllm_interpreter.c")
    add_executable(eshkol-qllm-run lib/backend/qllm_interpreter.c)
    target_include_directories(eshkol-qllm-run PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/inc
        ${CMAKE_CURRENT_SOURCE_DIR}/lib/backend
    )
    if(NOT ESHKOL_USING_MSVC)
        target_link_libraries(eshkol-qllm-run PRIVATE m)
    endif()
    set_target_properties(eshkol-qllm-run PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/tools
    )

    # Optional accelerated path. docs/SDNC.md §13: "The default build uses the
    # portable C reference matmul (no external dependency); `-DUSE_QLLM`
    # additionally links the qLLM NEON/Metal tensor backend for an accelerated
    # benchmark." So OFF by default is what the documentation promises — the
    # accelerated path is an opt-in, not a regression when absent.
    #
    # Before this option existed, USE_QLLM was guarded code that no target and
    # no script could ever define: four #ifdef sites reachable only by editing
    # the source or hand-driving the compiler. The option is what makes the
    # documented `-DUSE_QLLM` build actually selectable.
    if(ESHKOL_QLLM_ENABLED)
        target_compile_definitions(eshkol-qllm-run PRIVATE USE_QLLM)
        target_link_libraries(eshkol-qllm-run PRIVATE eshkol-qllm-abi)
        if(APPLE)
            # The qLLM backend dispatches to Metal on Apple platforms.
            target_link_libraries(eshkol-qllm-run PRIVATE
                "-framework Metal" "-framework Foundation")
        endif()
        message(STATUS "  qLLM:      ENABLED (USE_QLLM; ${ESHKOL_QLLM_LIBRARY})")
    else()
        message(STATUS "  qLLM:      DISABLED (portable C reference matmul; "
                       "-DESHKOL_QLLM_ENABLED=ON to link the qLLM tensor backend)")
    endif()
endif()

# ===== SDNC de-risking experiment: differentiable external memory head =# Standalone prototype (its own main()) for a differentiable NTM/DNC-style
# external memory addressing head — the keystone primitive that will later let
# the SDNC lift its bounded 16-cell in-state arena to unbounded external memory
# while staying differentiable. Not compiled into libeshkol-static.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/lib/backend/diff_memory_prototype.c")
    add_executable(diff_memory_prototype lib/backend/diff_memory_prototype.c)
    target_link_libraries(diff_memory_prototype PRIVATE m)
    set_target_properties(diff_memory_prototype PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/tools
    )
endif()

# ===== XLA Integration Tests =====
if(ESHKOL_XLA_ENABLED AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/xla/xla_codegen_test.cpp")
    message(STATUS "Building XLA integration tests")

    add_executable(xla_codegen_test tests/xla/xla_codegen_test.cpp)

    target_include_directories(xla_codegen_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/inc
    )

    target_compile_options(xla_codegen_test PRIVATE ${LLVM_CXXFLAGS_LIST})

    eshkol_target_llvm_includes(xla_codegen_test)

    if(LLVM_LIBRARY_DIRS)
        target_link_directories(xla_codegen_test PRIVATE ${LLVM_LIBRARY_DIRS})
    endif()

    # Link against the static library (includes XLA runtime)
    target_link_libraries(xla_codegen_test PRIVATE
        eshkol-static
        ${ESHKOL_EXTRA_LINK_LIBS}
        ${LLVM_LIBS_LIST}
        ${LLVM_SYSTEM_LIBS_LIST}
    )

    # Link MLIR/StableHLO if available
    if(MLIR_AVAILABLE AND MLIR_LIBRARIES)
        target_link_libraries(xla_codegen_test PRIVATE ${MLIR_LIBRARIES})
    endif()
    if(STABLEHLO_LIBRARIES)
        target_link_libraries(xla_codegen_test PRIVATE ${STABLEHLO_LIBRARIES})
    endif()

    # Platform-specific link options
    if(APPLE)
        target_link_options(xla_codegen_test PRIVATE "-Wl,-export_dynamic")
        target_link_libraries(xla_codegen_test PRIVATE "-framework Accelerate")
    else()
        target_link_options(xla_codegen_test PRIVATE "-Wl,--export-dynamic")
    endif()
endif()

# ===== PJRT Smoke Test =====
# Mirrors the xla_codegen_test target above exactly (same library, same
# LLVM/MLIR/StableHLO linkage, same platform-specific options): it links
# against eshkol-static to reach the PJRT client and needs libdl for the
# plugin loader's dlopen/dlsym. It is configured only when
# tests/xla/pjrt_smoke_test.cpp exists; that device smoke test is not present
# in this source tree.
if(ESHKOL_XLA_ENABLED AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/xla/pjrt_smoke_test.cpp")
    message(STATUS "Building PJRT smoke test")

    add_executable(pjrt_smoke_test tests/xla/pjrt_smoke_test.cpp)

    target_include_directories(pjrt_smoke_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/inc
    )

    target_compile_options(pjrt_smoke_test PRIVATE ${LLVM_CXXFLAGS_LIST})

    eshkol_target_llvm_includes(pjrt_smoke_test)

    if(LLVM_LIBRARY_DIRS)
        target_link_directories(pjrt_smoke_test PRIVATE ${LLVM_LIBRARY_DIRS})
    endif()

    # Link against the static library (includes the PJRT client) plus libdl
    # for dlopen/dlsym/dlclose (a no-op on macOS, where they live in libSystem).
    target_link_libraries(pjrt_smoke_test PRIVATE
        eshkol-static
        ${ESHKOL_EXTRA_LINK_LIBS}
        ${LLVM_LIBS_LIST}
        ${LLVM_SYSTEM_LIBS_LIST}
        ${CMAKE_DL_LIBS}
    )

    # Link MLIR/StableHLO if available
    if(MLIR_AVAILABLE AND MLIR_LIBRARIES)
        target_link_libraries(pjrt_smoke_test PRIVATE ${MLIR_LIBRARIES})
    endif()
    if(STABLEHLO_LIBRARIES)
        target_link_libraries(pjrt_smoke_test PRIVATE ${STABLEHLO_LIBRARIES})
    endif()

    # Platform-specific link options
    if(APPLE)
        target_link_options(pjrt_smoke_test PRIVATE "-Wl,-export_dynamic")
        target_link_libraries(pjrt_smoke_test PRIVATE "-framework Accelerate")
    else()
        target_link_options(pjrt_smoke_test PRIVATE "-Wl,--export-dynamic")
    endif()
endif()

# ===== Fixed-Point / i128 / Exact-Accumulation Engine =====
# The standalone shared library is the delivery surface for portable-reference
# consumers; it deliberately has no LLVM/eshkol-static dependency.
set(_ESHKOL_FIXED_POINT_ENGINE_DEFAULT ON)
if(ESHKOL_USING_MSVC)
    # MSVC and ClangCL do not expose the GCC/Clang __int128 ABI used by this
    # engine. Keep that unsupported path honest and default-off.
    set(_ESHKOL_FIXED_POINT_ENGINE_DEFAULT OFF)
endif()
option(ESHKOL_FIXED_POINT_ENGINE
    "Build the standalone libeshkol-fixedpoint exact-arithmetic engine"
    ${_ESHKOL_FIXED_POINT_ENGINE_DEFAULT})
unset(_ESHKOL_FIXED_POINT_ENGINE_DEFAULT)

if(ESHKOL_FIXED_POINT_ENGINE AND ESHKOL_USING_MSVC)
    message(FATAL_ERROR
        "ESHKOL_FIXED_POINT_ENGINE requires a compiler with the GCC/Clang __int128 ABI; "
        "MSVC/ClangCL is not supported yet")
endif()

if(ESHKOL_FIXED_POINT_ENGINE AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/lib/math/fixed_point/eshkol_fixed_point.c")
    add_library(eshkol-fixedpoint SHARED
        lib/math/fixed_point/eshkol_fixed_point.c)
    set_target_properties(eshkol-fixedpoint PROPERTIES
        C_STANDARD 11
        C_STANDARD_REQUIRED YES
        OUTPUT_NAME "eshkol-fixedpoint"
        VERSION "${PROJECT_VERSION}"
        SOVERSION "${PROJECT_VERSION_MAJOR}"
        PUBLIC_HEADER "${CMAKE_CURRENT_SOURCE_DIR}/lib/math/fixed_point/eshkol_fixed_point.h")
    target_include_directories(eshkol-fixedpoint PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/lib/math/fixed_point>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/eshkol>)
    target_link_libraries(eshkol-fixedpoint PRIVATE m)
    install(TARGETS eshkol-fixedpoint
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR} COMPONENT FixedPoint
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR} COMPONENT FixedPoint
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR} COMPONENT FixedPoint
        PUBLIC_HEADER DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/eshkol COMPONENT FixedPoint)
endif()

# --- Fixed-point / i128 / exact-accumulation suite (additive; self-contained C,
#     no LLVM/eshkol-static dependency — it only compiles the new engine module). ---
if(ESHKOL_BUILD_TESTS AND NOT ESHKOL_USING_MSVC AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/lib/math/fixed_point/eshkol_fixed_point.c")
    foreach(fp_test test_i128 test_fixed test_dot_exact)
        add_executable(fixedpoint_${fp_test}
            tests/fixed_point/${fp_test}.c
            lib/math/fixed_point/eshkol_fixed_point.c)
        set_target_properties(fixedpoint_${fp_test} PROPERTIES
            C_STANDARD 11 C_STANDARD_REQUIRED YES)
        target_include_directories(fixedpoint_${fp_test} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/lib/math/fixed_point
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/fixed_point)
        target_link_libraries(fixedpoint_${fp_test} PRIVATE m)
        add_test(NAME fixedpoint_${fp_test} COMMAND fixedpoint_${fp_test})
    endforeach()
    if(UNIX AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/fixed_point/test_runner_failures.sh")
        add_test(NAME fixedpoint_runner_failures
            COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/tests/fixed_point/test_runner_failures.sh")
    endif()
    if(TARGET eshkol-fixedpoint AND
       EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/fixed_point/test_shared_abi.c")
        add_executable(fixedpoint_test_shared_abi
            tests/fixed_point/test_shared_abi.c)
        set_target_properties(fixedpoint_test_shared_abi PROPERTIES
            C_STANDARD 11 C_STANDARD_REQUIRED YES)
        target_include_directories(fixedpoint_test_shared_abi PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/fixed_point)
        target_link_libraries(fixedpoint_test_shared_abi PRIVATE eshkol-fixedpoint)
        add_test(NAME fixedpoint_test_shared_abi COMMAND fixedpoint_test_shared_abi)
    endif()
endif()

# ===== Agent FFI Modules =====
# C bridge libraries for the Eshkol agent (terminal, regex, sqlite, crypto).
# The agent runtime is a supported release component on every host. POSIX uses
# termios/poll/posix_spawn/kqueue-or-inotify/libcurl; Windows uses the Console
# API, CreateProcessW + inherited pipes, ReadDirectoryChangesW, Winsock, and
# WinHTTP. Keep the option for embedders that intentionally want a smaller
# runtime, but never silently disable or reduce it merely because of the host.
option(ESHKOL_BUILD_AGENT_FFI "Build agent FFI modules" ON)

# ──────────────────────────────────────────────────────────────────────────
# Packaged / system-dependency resolution for the bundled agent-FFI native
# dependencies (PCRE2, SQLite, zlib, tree-sitter + grammars, Yoga, curl).
#
# The default developer/release build downloads each dependency at pinned,
# reproducible revisions via FetchContent (the block much further below).  That
# is incompatible with sandboxed packaging environments such as Homebrew, which
# inject a CMake dependency provider that refuses ALL FetchContent population
# ("Refusing to populate dependency '<dep>' with FetchContent while building in
# Homebrew, please use a formula dependency or add a resource to the formula").
#
# Two orthogonal, CMake-native escape hatches make a packaged build succeed
# without a single network fetch, while leaving the default build byte-for-byte
# unchanged:
#
#   * ESHKOL_USE_SYSTEM_PCRE2 links an installed PCRE2 (e.g. the Homebrew
#     `pcre2` formula) under the same target name the bundled build defines,
#     instead of fetching and compiling the pinned source.
#
#   * FETCHCONTENT_SOURCE_DIR_<UPPERCASE_NAME> points each remaining
#     FetchContent dependency at a pre-staged source tree (a Homebrew
#     `resource`).  CMake honors this natively: when set, the source-dir
#     override "overrides everything else" — FetchContent_MakeAvailable() skips
#     the dependency provider (so the Homebrew trap never fires) and performs no
#     download (see the stock FetchContent.cmake).
#
# ESHKOL_HOMEBREW_BUILD is an umbrella that turns the packaging contract on: it
# defaults ESHKOL_USE_SYSTEM_PCRE2 to ON and enables FETCHCONTENT_FULLY_
# DISCONNECTED so any dependency the packager forgot to stage fails fast rather
# than silently reaching the network.
option(ESHKOL_HOMEBREW_BUILD
    "Resolve bundled agent-FFI dependencies from system packages / staged resources (no FetchContent downloads)"
    OFF)
if(ESHKOL_HOMEBREW_BUILD)
    set(_eshkol_use_system_pcre2_default ON)
    if(NOT DEFINED FETCHCONTENT_FULLY_DISCONNECTED)
        set(FETCHCONTENT_FULLY_DISCONNECTED ON)
    endif()
else()
    set(_eshkol_use_system_pcre2_default OFF)
endif()
option(ESHKOL_USE_SYSTEM_PCRE2
    "Link the system-provided PCRE2 (8-bit) instead of building the pinned source"
    ${_eshkol_use_system_pcre2_default})

if(ESHKOL_BUILD_AGENT_FFI)
    set(AGENT_FFI_DIR "${CMAKE_SOURCE_DIR}/lib/agent/c")

    if(EXISTS "${AGENT_FFI_DIR}")
        # NOTE: agent_crypto.c (HMAC-SHA256/SHA256/secure-random) moved to
        # lib/core/crypto_primitives.c — it is now always compiled into the
        # core eshkol-runtime archive rather than the optional agent-FFI
        # bundle. See the ESHKOL_RUNTIME_SUPPORT_SRC crypto-libs block below
        # for why (Noesis bug report #2, 2026-07-04: an AOT link that only
        # pulled these symbols in via the separately-rebuilt
        # libeshkol-agent-ffi.a could race a concurrent rebuild of that
        # archive and fail with spurious "undefined symbols" errors).
        set(AGENT_FFI_SOURCES
            ${AGENT_FFI_DIR}/agent_terminal.c
            ${AGENT_FFI_DIR}/agent_subprocess.c
            ${AGENT_FFI_DIR}/agent_subprocess_stream_binding.c
            ${AGENT_FFI_DIR}/agent_sse.c
            ${AGENT_FFI_DIR}/agent_unix_socket_binding.c
            ${AGENT_FFI_DIR}/agent_unix_socket_stream.c
        )

        # HTTP server / WebSocket / local-socket primitives.  The C source
        # selects Winsock/AF_UNIX or POSIX sockets at compile time.
        if(EXISTS "${AGENT_FFI_DIR}/agent_http_server.c")
            list(APPEND AGENT_FFI_SOURCES ${AGENT_FFI_DIR}/agent_http_server.c
                ${AGENT_FFI_DIR}/agent_http_sse_stream.c)
        endif()

        # Additional agent FFI primitives.  Each source owns its platform
        # implementation; Windows is not a reduced/stub build.
        #
        # NOTE: agent_concurrency.c is intentionally OMITTED — it duplicates
        # eshkol_mutex_* / eshkol_condvar_* / etc. already defined by
        # core.threads (lib/core/threads.c, exposed via core.threads.esk).
        # If we ever need handle-based mutex/channel/timer primitives we
        # should rename them with an explicit suffix (e.g. _h) before
        # re-enabling.  See agent's own eshkol-side wrappers — they use
        # the core.threads primitives directly.
        foreach(_agent_extra_src
                agent_compression.c     # bundled zlib / gzip
                agent_eagle_training.c  # native EAGLE linear-head train step
                agent_kb_io.c           # KB JSON persistence
                agent_platform.c        # filesystem, time, mmap, glob, base64url, uuid
                agent_poll.c            # IO multiplexing (poll/select)
                agent_signal.c          # SIGINT/SIGTERM/SIGHUP + atexit
                agent_system_builtins.c # tagged adapters for real zlib/tree-sitter/Yoga builtins
                agent_tensor_io.c       # tensor save/load
                agent_treesitter.c      # bundled tree-sitter + ten grammars
                agent_watch.c           # kqueue/inotify file watch
                agent_yoga.c            # bundled Facebook Yoga flexbox
        )
            if(EXISTS "${AGENT_FFI_DIR}/${_agent_extra_src}")
                list(APPEND AGENT_FFI_SOURCES "${AGENT_FFI_DIR}/${_agent_extra_src}")
            endif()
        endforeach()

        # The release archive must be dependency-closed and reproducible. Do
        # not inherit PCRE2/SQLite/curl paths or feature sets from Homebrew,
        # MSYS, vcpkg, a distro pkg-config database, or the release runner.
        # Build immutable upstream revisions on every host and package the
        # resulting static archives next to eshkol-agent-ffi.
        #
        # Exception: sandboxed packagers (see ESHKOL_HOMEBREW_BUILD /
        # ESHKOL_USE_SYSTEM_PCRE2 / FETCHCONTENT_SOURCE_DIR_<name> above) may
        # opt into resolving these from a system package or a pre-staged
        # resource of the SAME pinned revision.  The default build below is
        # unaffected.
        include(FetchContent)
        set(_eshkol_saved_build_shared_libs "${BUILD_SHARED_LIBS}")
        set(_eshkol_saved_build_testing "${BUILD_TESTING}")
        set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
        set(BUILD_TESTING OFF CACHE BOOL "" FORCE)

        # Every pinned dependency below is fetched by commit sha at depth 1
        # through cmake/EshkolFetchPinnedCommit.cmake, so a configure
        # downloads one commit per dependency and no upstream history. The
        # pinned commit sha is itself the integrity check: the helper fails
        # configure unless `git rev-parse HEAD` reports exactly the pinned
        # revision after the checkout. GIT_REPOSITORY and GIT_TAG stay in each
        # FetchContent_Declare() call so the pinned repository and revision
        # remain visible to anything reading this file; DOWNLOAD_COMMAND
        # performs the fetch.
        function(eshkol_pinned_git_download_command out_var repository revision submodules)
            set(${out_var}
                "${CMAKE_COMMAND}"
                "-DREPOSITORY=${repository}"
                "-DREVISION=${revision}"
                "-DSOURCE_DIR=<SOURCE_DIR>"
                "-DSUBMODULES=${submodules}"
                -P "${CMAKE_SOURCE_DIR}/cmake/EshkolFetchPinnedCommit.cmake"
                PARENT_SCOPE)
        endfunction()

        if(ESHKOL_USE_SYSTEM_PCRE2)
            # Resolve PCRE2 from an installed package (e.g. the Homebrew
            # `pcre2` formula).  Import its static 8-bit archive under the exact
            # target name the bundled build defines (pcre2-8-static) so every
            # downstream link / packaging copy / AOT-link reference below is
            # identical and needs no change.
            find_package(PkgConfig QUIET)
            if(PkgConfig_FOUND)
                pkg_check_modules(ESHKOL_SYS_PCRE2 QUIET libpcre2-8)
            endif()
            find_path(ESHKOL_SYS_PCRE2_INCLUDE_DIR
                NAMES pcre2.h
                HINTS ${ESHKOL_SYS_PCRE2_INCLUDE_DIRS} ${ESHKOL_SYS_PCRE2_INCLUDEDIR})
            # Prefer the static archive so the packaged agent closure stays
            # self-contained, matching the bundled-build contract.
            set(_eshkol_saved_lib_suffixes "${CMAKE_FIND_LIBRARY_SUFFIXES}")
            set(CMAKE_FIND_LIBRARY_SUFFIXES "${CMAKE_STATIC_LIBRARY_SUFFIX}")
            find_library(ESHKOL_SYS_PCRE2_LIBRARY
                NAMES pcre2-8
                HINTS ${ESHKOL_SYS_PCRE2_LIBRARY_DIRS} ${ESHKOL_SYS_PCRE2_LIBDIR})
            set(CMAKE_FIND_LIBRARY_SUFFIXES "${_eshkol_saved_lib_suffixes}")
            if(NOT ESHKOL_SYS_PCRE2_LIBRARY OR NOT ESHKOL_SYS_PCRE2_INCLUDE_DIR)
                message(FATAL_ERROR
                    "ESHKOL_USE_SYSTEM_PCRE2=ON but a static libpcre2-8 archive and "
                    "pcre2.h could not be located. Install the PCRE2 development "
                    "package (Homebrew: `brew install pcre2`).")
            endif()
            add_library(pcre2-8-static STATIC IMPORTED GLOBAL)
            set_target_properties(pcre2-8-static PROPERTIES
                IMPORTED_LOCATION "${ESHKOL_SYS_PCRE2_LIBRARY}"
                INTERFACE_INCLUDE_DIRECTORIES "${ESHKOL_SYS_PCRE2_INCLUDE_DIR}"
                INTERFACE_COMPILE_DEFINITIONS "PCRE2_CODE_UNIT_WIDTH=8;PCRE2_STATIC=1")
            message(STATUS "Agent FFI: system PCRE2 (${ESHKOL_SYS_PCRE2_LIBRARY})")
        else()
            set(PCRE2_BUILD_PCRE2_8 ON CACHE BOOL "" FORCE)
            set(PCRE2_BUILD_PCRE2_16 OFF CACHE BOOL "" FORCE)
            set(PCRE2_BUILD_PCRE2_32 OFF CACHE BOOL "" FORCE)
            set(PCRE2_BUILD_TESTS OFF CACHE BOOL "" FORCE)
            set(PCRE2_BUILD_PCRE2GREP OFF CACHE BOOL "" FORCE)
            set(PCRE2_BUILD_PCRE2TEST OFF CACHE BOOL "" FORCE)
            set(PCRE2_SUPPORT_JIT ON CACHE BOOL "" FORCE)
            set(PCRE2_STATIC_PIC ON CACHE BOOL "" FORCE)
            set(PCRE2_INSTALL OFF CACHE BOOL "" FORCE)
            # PCRE2 carries a `.gitmodules` (sljit) at this pinned commit, so
            # it is fetched with SUBMODULES: a plain source archive would be
            # missing that submodule's content.
            eshkol_pinned_git_download_command(_eshkol_pcre2_dl
                https://github.com/PCRE2Project/pcre2.git
                f454e231fe5006dd7ff8f4693fd2b8eb94333429
                ON)
            FetchContent_Declare(eshkol_pcre2
                GIT_REPOSITORY https://github.com/PCRE2Project/pcre2.git
                GIT_TAG f454e231fe5006dd7ff8f4693fd2b8eb94333429
                DOWNLOAD_COMMAND ${_eshkol_pcre2_dl}
                UPDATE_COMMAND ""
                PATCH_COMMAND ""
            )
            FetchContent_MakeAvailable(eshkol_pcre2)
            if(NOT TARGET pcre2-8-static)
                message(FATAL_ERROR "Pinned PCRE2 did not define pcre2-8-static")
            endif()
        endif()

        if(CMAKE_VERSION VERSION_GREATER_EQUAL "3.24")
            set(_sqlite_extract DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
        else()
            set(_sqlite_extract)
        endif()
        FetchContent_Declare(eshkol_sqlite_amalgamation
            URL https://www.sqlite.org/2026/sqlite-amalgamation-3530300.zip
            URL_HASH SHA3_256=d45c688a8cb23f68611a894a756a12d7eb6ab6e9e2468ca70adbeab3808b5ab9
            ${_sqlite_extract}
        )
        FetchContent_MakeAvailable(eshkol_sqlite_amalgamation)
        add_library(eshkol-agent-sqlite3 STATIC
            "${eshkol_sqlite_amalgamation_SOURCE_DIR}/sqlite3.c")
        set_target_properties(eshkol-agent-sqlite3 PROPERTIES
            POSITION_INDEPENDENT_CODE ON)
        target_include_directories(eshkol-agent-sqlite3 PUBLIC
            "${eshkol_sqlite_amalgamation_SOURCE_DIR}")
        target_compile_definitions(eshkol-agent-sqlite3 PRIVATE
            SQLITE_THREADSAFE=1
            SQLITE_DEFAULT_MEMSTATUS=0
            SQLITE_DQS=0
            SQLITE_OMIT_LOAD_EXTENSION=1
            SQLITE_ENABLE_FTS5=1)

        # Compression is a declared language surface, not an optional hint.
        # Build the immutable upstream zlib release and fail configuration if
        # its static target is unavailable.  The shared target exists in
        # zlib's upstream CMake project but is excluded from the default build;
        # Eshkol ships and links only the static archive.
        set(ZLIB_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
        # zlib is a PRIVATE build dependency: only its static archive is
        # copied into eshkol-agent-zlib.a (agent FFI compression support,
        # below) -- eshkol-runtime, the archive find_package(Eshkol)/
        # eshkol.pc expose to consumers, never links zlib at all -- so it
        # must never appear in Eshkol's OWN install manifest. zlib's own
        # CMakeLists.txt guards every install() call (library archives,
        # public headers, the man page, its .pc file) behind
        # `if(NOT SKIP_INSTALL_<X> AND NOT SKIP_INSTALL_ALL)`; without this,
        # `cmake --install <build> --prefix X` walks into that subdirectory
        # and installs zlib too -- and (root-caused against this exact
        # pinned revision) its four install() destinations are computed from
        # CMAKE_INSTALL_PREFIX as it stood at THIS project's own configure
        # time, not from a later `--prefix` override, so they silently land
        # in the *default* prefix (e.g. /usr/local) instead of the packaged
        # one. Scoped to just this FetchContent call so every other
        # vendored dependency's own install behavior (pcre2, sqlite,
        # tree-sitter, Yoga) is unaffected.
        set(SKIP_INSTALL_ALL ON)
        eshkol_pinned_git_download_command(_eshkol_zlib_dl
            https://github.com/madler/zlib.git
            51b7f2abdade71cd9bb0e7a373ef2610ec6f9daf
            OFF)
        FetchContent_Declare(eshkol_zlib
            GIT_REPOSITORY https://github.com/madler/zlib.git
            GIT_TAG 51b7f2abdade71cd9bb0e7a373ef2610ec6f9daf
            DOWNLOAD_COMMAND ${_eshkol_zlib_dl}
            UPDATE_COMMAND ""
            PATCH_COMMAND ""
        )
        FetchContent_MakeAvailable(eshkol_zlib)
        unset(SKIP_INSTALL_ALL)
        if(NOT TARGET zlibstatic)
            message(FATAL_ERROR "Pinned zlib did not define zlibstatic")
        endif()
        if(TARGET zlib)
            set_target_properties(zlib PROPERTIES EXCLUDE_FROM_ALL TRUE)
        endif()

        # Tree-sitter is likewise a production agent capability.  Build the
        # immutable runtime and aggregate the generated C parsers for every
        # language advertised by agent_treesitter.c.  Grammar projects are
        # populated as source only: their upstream CMake files depend on a
        # separately installed tree-sitter CLI to regenerate already-checked-
        # in parser.c files, which would make release builds host-dependent.
        set(TREE_SITTER_FEATURE_WASM OFF CACHE BOOL "" FORCE)
        set(AMALGAMATED ON CACHE BOOL "" FORCE)
        eshkol_pinned_git_download_command(_eshkol_tree_sitter_dl
            https://github.com/tree-sitter/tree-sitter.git
            cd5b087cd9f45ca6d93ab1954f6b7c8534f324d2
            OFF)
        FetchContent_Declare(eshkol_tree_sitter
            GIT_REPOSITORY https://github.com/tree-sitter/tree-sitter.git
            GIT_TAG cd5b087cd9f45ca6d93ab1954f6b7c8534f324d2
            DOWNLOAD_COMMAND ${_eshkol_tree_sitter_dl}
            UPDATE_COMMAND ""
            PATCH_COMMAND ""
        )
        FetchContent_MakeAvailable(eshkol_tree_sitter)
        if(NOT TARGET tree-sitter)
            message(FATAL_ERROR "Pinned tree-sitter did not define tree-sitter")
        endif()

        function(eshkol_fetch_tree_sitter_grammar dependency repository revision)
            eshkol_pinned_git_download_command(_eshkol_grammar_dl "${repository}" "${revision}" OFF)
            if(CMAKE_VERSION VERSION_GREATER_EQUAL "3.18")
                FetchContent_Declare(${dependency}
                    GIT_REPOSITORY "${repository}"
                    GIT_TAG "${revision}"
                    DOWNLOAD_COMMAND ${_eshkol_grammar_dl}
                    UPDATE_COMMAND ""
                    PATCH_COMMAND ""
                    SOURCE_SUBDIR "eshkol-source-only-no-cmakelists"
                )
                FetchContent_MakeAvailable(${dependency})
            else()
                # CMake 3.14-3.17 predates SOURCE_SUBDIR. Populate is the
                # supported source-only API in those releases.
                FetchContent_Declare(${dependency}
                    GIT_REPOSITORY "${repository}"
                    GIT_TAG "${revision}"
                    DOWNLOAD_COMMAND ${_eshkol_grammar_dl}
                    UPDATE_COMMAND ""
                    PATCH_COMMAND ""
                )
                FetchContent_GetProperties(${dependency})
                if(NOT ${dependency}_POPULATED)
                    FetchContent_Populate(${dependency})
                endif()
            endif()
            set(${dependency}_SOURCE_DIR "${${dependency}_SOURCE_DIR}" PARENT_SCOPE)
        endfunction()

        eshkol_fetch_tree_sitter_grammar(eshkol_ts_javascript
            https://github.com/tree-sitter/tree-sitter-javascript.git
            58404d8cf191d69f2674a8fd507bd5776f46cb11)
        eshkol_fetch_tree_sitter_grammar(eshkol_ts_typescript
            https://github.com/tree-sitter/tree-sitter-typescript.git
            75b3874edb2dc714fb1fd77a32013d0f8699989f)
        eshkol_fetch_tree_sitter_grammar(eshkol_ts_python
            https://github.com/tree-sitter/tree-sitter-python.git
            26855eabccb19c6abf499fbc5b8dc7cc9ab8bc64)
        eshkol_fetch_tree_sitter_grammar(eshkol_ts_rust
            https://github.com/tree-sitter/tree-sitter-rust.git
            77a3747266f4d621d0757825e6b11edcbf991ca5)
        eshkol_fetch_tree_sitter_grammar(eshkol_ts_go
            https://github.com/tree-sitter/tree-sitter-go.git
            2346a3ab1bb3857b48b29d779a1ef9799a248cd7)
        eshkol_fetch_tree_sitter_grammar(eshkol_ts_c
            https://github.com/tree-sitter/tree-sitter-c.git
            b780e47fc780ddc8da13afa35a3f4ed5c157823d)
        eshkol_fetch_tree_sitter_grammar(eshkol_ts_cpp
            https://github.com/tree-sitter/tree-sitter-cpp.git
            8b5b49eb196bec7040441bee33b2c9a4838d6967)
        eshkol_fetch_tree_sitter_grammar(eshkol_ts_java
            https://github.com/tree-sitter/tree-sitter-java.git
            e10607b45ff745f5f876bfa3e94fbcc6b44bdc11)
        eshkol_fetch_tree_sitter_grammar(eshkol_ts_ruby
            https://github.com/tree-sitter/tree-sitter-ruby.git
            ad907a69da0c8a4f7a943a7fe012712208da6dee)
        eshkol_fetch_tree_sitter_grammar(eshkol_ts_bash
            https://github.com/tree-sitter/tree-sitter-bash.git
            a06c2e4415e9bc0346c6b86d401879ffb44058f7)

        set(ESHKOL_TREE_SITTER_GRAMMAR_SOURCES "")
        function(eshkol_append_tree_sitter_parser source_root parser_subdir)
            set(_parser_dir "${source_root}/${parser_subdir}/src")
            if(NOT EXISTS "${_parser_dir}/parser.c")
                message(FATAL_ERROR "Pinned tree-sitter grammar lacks ${_parser_dir}/parser.c")
            endif()
            list(APPEND ESHKOL_TREE_SITTER_GRAMMAR_SOURCES "${_parser_dir}/parser.c")
            if(EXISTS "${_parser_dir}/scanner.c")
                list(APPEND ESHKOL_TREE_SITTER_GRAMMAR_SOURCES "${_parser_dir}/scanner.c")
            endif()
            if(EXISTS "${_parser_dir}/scanner.cc")
                list(APPEND ESHKOL_TREE_SITTER_GRAMMAR_SOURCES "${_parser_dir}/scanner.cc")
            endif()
            set(ESHKOL_TREE_SITTER_GRAMMAR_SOURCES
                "${ESHKOL_TREE_SITTER_GRAMMAR_SOURCES}" PARENT_SCOPE)
        endfunction()

        eshkol_append_tree_sitter_parser("${eshkol_ts_javascript_SOURCE_DIR}" ".")
        eshkol_append_tree_sitter_parser("${eshkol_ts_typescript_SOURCE_DIR}" "typescript")
        eshkol_append_tree_sitter_parser("${eshkol_ts_typescript_SOURCE_DIR}" "tsx")
        eshkol_append_tree_sitter_parser("${eshkol_ts_python_SOURCE_DIR}" ".")
        eshkol_append_tree_sitter_parser("${eshkol_ts_rust_SOURCE_DIR}" ".")
        eshkol_append_tree_sitter_parser("${eshkol_ts_go_SOURCE_DIR}" ".")
        eshkol_append_tree_sitter_parser("${eshkol_ts_c_SOURCE_DIR}" ".")
        eshkol_append_tree_sitter_parser("${eshkol_ts_cpp_SOURCE_DIR}" ".")
        eshkol_append_tree_sitter_parser("${eshkol_ts_java_SOURCE_DIR}" ".")
        eshkol_append_tree_sitter_parser("${eshkol_ts_ruby_SOURCE_DIR}" ".")
        eshkol_append_tree_sitter_parser("${eshkol_ts_bash_SOURCE_DIR}" ".")
        add_library(eshkol-agent-tree-sitter-grammars STATIC
            ${ESHKOL_TREE_SITTER_GRAMMAR_SOURCES})
        target_include_directories(eshkol-agent-tree-sitter-grammars PRIVATE
            "${eshkol_ts_typescript_SOURCE_DIR}/typescript/src"
            "${eshkol_ts_typescript_SOURCE_DIR}/tsx/src")
        set_target_properties(eshkol-agent-tree-sitter-grammars PROPERTIES
            C_STANDARD 11
            C_STANDARD_REQUIRED ON
            POSITION_INDEPENDENT_CODE ON)

        # Build only Yoga's production core (not its upstream tests/tools).
        # v3.2.1 requires C++20 and exposes a stable C ABI through Yoga.h.
        eshkol_pinned_git_download_command(_eshkol_yoga_dl
            https://github.com/facebook/yoga.git
            042f5013152eb81c1552dec945b88f7b95ca350f
            OFF)
        if(CMAKE_VERSION VERSION_GREATER_EQUAL "3.18")
            FetchContent_Declare(eshkol_yoga
                GIT_REPOSITORY https://github.com/facebook/yoga.git
                GIT_TAG 042f5013152eb81c1552dec945b88f7b95ca350f
                DOWNLOAD_COMMAND ${_eshkol_yoga_dl}
                UPDATE_COMMAND ""
                PATCH_COMMAND ""
                SOURCE_SUBDIR "eshkol-source-only-no-cmakelists"
            )
            FetchContent_MakeAvailable(eshkol_yoga)
        else()
            FetchContent_Declare(eshkol_yoga
                GIT_REPOSITORY https://github.com/facebook/yoga.git
                GIT_TAG 042f5013152eb81c1552dec945b88f7b95ca350f
                DOWNLOAD_COMMAND ${_eshkol_yoga_dl}
                UPDATE_COMMAND ""
                PATCH_COMMAND ""
            )
            FetchContent_GetProperties(eshkol_yoga)
            if(NOT eshkol_yoga_POPULATED)
                FetchContent_Populate(eshkol_yoga)
            endif()
        endif()
        add_subdirectory("${eshkol_yoga_SOURCE_DIR}/yoga"
            "${eshkol_yoga_BINARY_DIR}/yoga" EXCLUDE_FROM_ALL)
        if(NOT TARGET yogacore)
            message(FATAL_ERROR "Pinned Yoga did not define yogacore")
        endif()
        # Yoga disables C++ RTTI upstream. That is not ABI-safe when its static
        # archive is force-loaded into Eshkol's exception-using C++ host on
        # Mach-O: libc++ inline throwing helpers in Yoga then emit private
        # std::exception typeinfo (for example std::out_of_range). Those private
        # definitions can bind the host parser's catch sites while libc++ throws
        # the canonical dylib type, so a matching catch aborts instead. Keep
        # Yoga's hidden implementation visibility, but require canonical RTTI
        # references throughout the process. The public integration remains the
        # stable Yoga C ABI.
        if(MSVC)
            target_compile_options(yogacore PRIVATE /GR)
        else()
            target_compile_options(yogacore PRIVATE -frtti)
        endif()

        set(PCRE2_AGENT_FOUND TRUE)
        set(SQLITE3_AGENT_FOUND TRUE)
        list(APPEND AGENT_FFI_SOURCES
            ${AGENT_FFI_DIR}/agent_regex.c
            ${AGENT_FFI_DIR}/agent_sqlite.c)

        if(WIN32)
            set(LIBCURL_AGENT_FOUND FALSE)
            list(APPEND AGENT_FFI_SOURCES
                ${AGENT_FFI_DIR}/agent_http_client_winhttp.c)
        elseif(APPLE)
            # NSURLSession gives macOS the same native trust-store, proxy,
            # redirect, timeout, and streaming behavior that WinHTTP provides
            # on Windows; no Homebrew TLS/curl dependency enters the package.
            enable_language(OBJC)
            set(LIBCURL_AGENT_FOUND FALSE)
            list(APPEND AGENT_FFI_SOURCES
                ${AGENT_FFI_DIR}/agent_http_client_apple.m)
        else()
            # Static, HTTP(S)-only curl. Compression, alternate application
            # protocols, and optional IDN/PSL/SSH dependencies are disabled so
            # the packaged archive has a small, auditable closure. TLS remains
            # native: SecureTransport on macOS, OpenSSL on Linux.
            set(BUILD_CURL_EXE OFF CACHE BOOL "" FORCE)
            set(BUILD_LIBCURL_DOCS OFF CACHE BOOL "" FORCE)
            set(BUILD_MISC_DOCS OFF CACHE BOOL "" FORCE)
            set(BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
            set(ENABLE_CURL_MANUAL OFF CACHE BOOL "" FORCE)
            set(CURL_ENABLE_EXPORT_TARGET OFF CACHE BOOL "" FORCE)
            set(CURL_ZLIB OFF CACHE STRING "" FORCE)
            set(CURL_BROTLI OFF CACHE STRING "" FORCE)
            set(CURL_ZSTD OFF CACHE STRING "" FORCE)
            set(CURL_USE_LIBPSL OFF CACHE BOOL "" FORCE)
            set(USE_LIBIDN2 OFF CACHE BOOL "" FORCE)
            set(CURL_USE_LIBSSH2 OFF CACHE BOOL "" FORCE)
            set(CURL_USE_GSSAPI OFF CACHE BOOL "" FORCE)
            foreach(_curl_protocol DICT FILE FTP GOPHER GOPHERS IMAP IMAPS
                                   LDAP LDAPS MQTT POP3 POP3S RTSP SCP SFTP
                                   SMB SMBS SMTP SMTPS TELNET TFTP)
                set(CURL_DISABLE_${_curl_protocol} ON CACHE BOOL "" FORCE)
            endforeach()
            set(USE_NGHTTP2 OFF CACHE BOOL "" FORCE)
            find_package(OpenSSL REQUIRED)
            set(CURL_USE_OPENSSL ON CACHE BOOL "" FORCE)
            eshkol_pinned_git_download_command(_eshkol_curl_dl
                https://github.com/curl/curl.git
                a05f34973e6c4bb629d018f7cb51487be1c904d8
                OFF)
            FetchContent_Declare(eshkol_curl
                GIT_REPOSITORY https://github.com/curl/curl.git
                GIT_TAG a05f34973e6c4bb629d018f7cb51487be1c904d8
                DOWNLOAD_COMMAND ${_eshkol_curl_dl}
                UPDATE_COMMAND ""
                PATCH_COMMAND ""
            )
            FetchContent_MakeAvailable(eshkol_curl)
            if(TARGET libcurl_static)
                set(ESHKOL_AGENT_CURL_TARGET libcurl_static)
            elseif(TARGET CURL::libcurl)
                set(ESHKOL_AGENT_CURL_TARGET CURL::libcurl)
            else()
                message(FATAL_ERROR "Pinned curl did not define a static library target")
            endif()
            set(LIBCURL_AGENT_FOUND TRUE)
            list(APPEND AGENT_FFI_SOURCES ${AGENT_FFI_DIR}/agent_http_client.c)
        endif()

        set(BUILD_SHARED_LIBS "${_eshkol_saved_build_shared_libs}" CACHE BOOL "" FORCE)
        set(BUILD_TESTING "${_eshkol_saved_build_testing}" CACHE BOOL "" FORCE)

        # Moonlab quantum state-vector core (Stage S1,
        # docs/design/MOONLAB_INTEGRATION.md). Unlike the pkg-config-optional
        # modules above, this file is ALWAYS compiled (like agent_treesitter.c
        # / agent_yoga.c) so the JIT weak-symbol table in lib/repl/repl_jit.cpp
        # always has a real definition to bind against -- there is no shared
        # system library that could plausibly provide these `eshkol_quantum_*`
        # symbols if we skipped compiling the file, so omitting it entirely
        # would leave `(require agent.quantum)` a dangling reference (and
        # break the AOT/JIT link) rather than a graceful "not enabled" error.
        # ESHKOL_HAVE_MOONLAB (set below only when ESHKOL_QUANTUM_ENABLED=ON
        # and Moonlab's FetchContent produced the `quantumsim` target) picks
        # the real Moonlab-backed implementation vs. honest stubs inside the
        # file's own #ifdef.
        if(EXISTS "${AGENT_FFI_DIR}/agent_quantum.c")
            list(APPEND AGENT_FFI_SOURCES ${AGENT_FFI_DIR}/agent_quantum.c)
        endif()

        # Moonlab ML-KEM (Stage S4) follows the same opt-in contract as the
        # state-vector/VQE bridge above.  Compile the shim unconditionally so
        # its honest "not enabled" stubs remain available in default builds;
        # ESHKOL_HAVE_MOONLAB selects the real FIPS 203 implementation only
        # when ESHKOL_QUANTUM_ENABLED fetched and linked quantumsim.
        if(EXISTS "${AGENT_FFI_DIR}/agent_pqc.c")
            list(APPEND AGENT_FFI_SOURCES ${AGENT_FFI_DIR}/agent_pqc.c)
        endif()

        add_library(eshkol-agent-ffi STATIC ${AGENT_FFI_SOURCES})

        # `repl_jit.cpp` records optional agent FFI symbols in the JIT
        # namespace only when this archive is part of the configured host.
        # With FFI disabled, omit those optional weak-import references so
        # small embedded builds do not require the production agent archive.
        if(TARGET eshkol-repl-lib)
            target_compile_definitions(eshkol-repl-lib PRIVATE ESHKOL_AGENT_FFI_LINKED=1)
        endif()

        # A program that requires an agent module links this archive alongside
        # libeshkol-runtime.a, including when the output is a `--shared-lib`
        # shared object — so it needs the same position independence, for the
        # same ELF reason.  Its bundled third-party dependencies
        # (eshkol-agent-sqlite3, eshkol-agent-tree-sitter-grammars, Yoga) already
        # set this; the Eshkol-owned half was the gap.
        set_target_properties(eshkol-agent-ffi PROPERTIES
            POSITION_INDEPENDENT_CODE ON)

        if(APPLE)
            target_compile_options(eshkol-agent-ffi PRIVATE
                "$<$<COMPILE_LANGUAGE:OBJC>:-fobjc-arc>"
                "$<$<COMPILE_LANGUAGE:OBJC>:-fblocks>")
        endif()

        target_include_directories(eshkol-agent-ffi PRIVATE
            ${CMAKE_SOURCE_DIR}/inc
            ${CMAKE_SOURCE_DIR}/include
        )

        # NOTE: The following dependencies are declared PUBLIC rather
        # than PRIVATE so they propagate transitively to any target
        # that links eshkol-agent-ffi (most importantly eshkol-run).
        # When eshkol-run uses -force_load / --whole-archive to keep
        # agent FFI symbols alive for JIT dlsym, the linker also
        # needs sqlite3 / pcre2 / Security framework / OpenSSL to
        # resolve the symbols those agent objects reference
        # internally — otherwise we get "Undefined symbols for
        # architecture arm64: _sqlite3_exec, _SecRandomCopyBytes,
        # etc." at eshkol-run's link step.

        # Terminal uses only the Console API on Windows and termios/ANSI on
        # POSIX; it intentionally has no ncurses runtime dependency.

        target_compile_definitions(eshkol-agent-ffi PRIVATE
            ESHKOL_AGENT_BUILD=1
            PCRE2_CODE_UNIT_WIDTH=8
            PCRE2_STATIC=1)
        target_link_libraries(eshkol-agent-ffi PUBLIC
            pcre2-8-static
            eshkol-agent-sqlite3
            zlibstatic
            eshkol-agent-tree-sitter-grammars
            tree-sitter
            yogacore
            # Core helpers follow the force-loaded agent archive for ELF linkers.
            # The base reuses runtime objects and excludes compiler-generated
            # incremental runtime output, keeping the seed dependency acyclic.
            eshkol-runtime-base)

        if(WIN32)
            target_compile_definitions(eshkol-agent-ffi PRIVATE
                ESHKOL_HAVE_WINHTTP=1)
            target_link_libraries(eshkol-agent-ffi PUBLIC
                winhttp
                ws2_32
                bcrypt
                shell32
                ole32
                advapi32)

        elseif(NOT APPLE)
            target_compile_definitions(eshkol-agent-ffi PRIVATE ESHKOL_HAVE_LIBCURL=1)
            target_link_libraries(eshkol-agent-ffi PUBLIC ${ESHKOL_AGENT_CURL_TARGET})
        endif()

        # Give packaged dependencies stable names independent of upstream
        # target naming. eshkol-run resolves these relative to the packaged
        # agent archive; no build-runner path is replayed at AOT link time.
        add_custom_command(TARGET eshkol-agent-ffi POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "$<TARGET_FILE:pcre2-8-static>"
                "$<TARGET_FILE_DIR:eshkol-agent-ffi>/eshkol-agent-pcre2${CMAKE_STATIC_LIBRARY_SUFFIX}"
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "$<TARGET_FILE:eshkol-agent-sqlite3>"
                "$<TARGET_FILE_DIR:eshkol-agent-ffi>/eshkol-agent-sqlite3${CMAKE_STATIC_LIBRARY_SUFFIX}"
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "$<TARGET_FILE:zlibstatic>"
                "$<TARGET_FILE_DIR:eshkol-agent-ffi>/eshkol-agent-zlib${CMAKE_STATIC_LIBRARY_SUFFIX}"
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "$<TARGET_FILE:eshkol-agent-tree-sitter-grammars>"
                "$<TARGET_FILE_DIR:eshkol-agent-ffi>/eshkol-agent-tree-sitter-grammars${CMAKE_STATIC_LIBRARY_SUFFIX}"
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "$<TARGET_FILE:tree-sitter>"
                "$<TARGET_FILE_DIR:eshkol-agent-ffi>/eshkol-agent-tree-sitter${CMAKE_STATIC_LIBRARY_SUFFIX}"
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "$<TARGET_FILE:yogacore>"
                "$<TARGET_FILE_DIR:eshkol-agent-ffi>/eshkol-agent-yoga${CMAKE_STATIC_LIBRARY_SUFFIX}"
            VERBATIM)
        if(NOT WIN32 AND NOT APPLE)
            add_custom_command(TARGET eshkol-agent-ffi POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    "$<TARGET_FILE:${ESHKOL_AGENT_CURL_TARGET}>"
                    "$<TARGET_FILE_DIR:eshkol-agent-ffi>/eshkol-agent-curl${CMAKE_STATIC_LIBRARY_SUFFIX}"
                VERBATIM)
        endif()

        # Moonlab quantum state-vector core (agent_quantum.c above). quantumsim's
        # own PUBLIC target_include_directories already exposes Moonlab's src/
        # headers (quantum/state.h, quantum/gates.h, ...) to anything that
        # links this target, so no extra include-dir wiring is needed here.
        # ESHKOL_HAVE_MOONLAB selects agent_quantum.c's real-implementation
        # branch instead of its graceful stubs (see the comment above its
        # add_library entry).
        if(ESHKOL_QUANTUM_ENABLED AND TARGET quantumsim)
            target_compile_definitions(eshkol-agent-ffi PRIVATE ESHKOL_HAVE_MOONLAB=1)
            target_link_libraries(eshkol-agent-ffi PUBLIC quantumsim)
        endif()

        # Platform trust/TLS closure used by the native HTTP backend.
        if(APPLE)
            target_link_libraries(eshkol-agent-ffi PUBLIC
                "-framework Foundation"
                "-framework Security"
                "-framework CoreFoundation"
                "-framework SystemConfiguration"
            )
        elseif(NOT WIN32)
            find_package(OpenSSL)
            if(OpenSSL_FOUND)
                target_link_libraries(eshkol-agent-ffi PUBLIC OpenSSL::SSL OpenSSL::Crypto)
            endif()
        endif()

        message(STATUS "Agent FFI modules: ENABLED")
        message(STATUS "  Terminal:  YES")
        # (Crypto — SHA256/HMAC/secure random — is unconditional now, see
        # lib/core/crypto_primitives.c / eshkol-runtime, not gated by this flag.)
        message(STATUS "  Regex:     ${PCRE2_AGENT_FOUND}")
        message(STATUS "  SQLite:    ${SQLITE3_AGENT_FOUND}")
        message(STATUS "  Compress:  bundled zlib 1.3.1")
        message(STATUS "  Parse:     bundled tree-sitter 0.26.8 + 10 grammars")
        message(STATUS "  Layout:    bundled Yoga 3.2.1")
        if(WIN32)
            message(STATUS "  HTTP:      WinHTTP")
        elseif(APPLE)
            message(STATUS "  HTTP:      NSURLSession")
        else()
            message(STATUS "  HTTP:      pinned libcurl (${LIBCURL_AGENT_FOUND})")
        endif()
        if(ESHKOL_QUANTUM_ENABLED AND TARGET quantumsim)
            message(STATUS "  Quantum:   ENABLED (agent.quantum -> Moonlab quantumsim)")
        else()
            message(STATUS "  Quantum:   DISABLED (agent.quantum unavailable; -DESHKOL_QUANTUM_ENABLED=ON to enable)")
        endif()

        # ─────────────────────────────────────────────────────────────
        # Build the link-arg string AOT-compiled user binaries need so
        # symbols from agent_http_client.c / agent_subprocess.c / etc.
        # resolve. Writes to ESHKOL_HOST_AGENT_FFI_LINK_ARGS, which the
        # final configure_file at the end of this CMakeLists splices
        # into build_config.h. eshkol-run.cpp reads it from there at
        # the AOT link step (only when the user's source contains
        # `(require agent.…)`, otherwise we don't pull in libcurl/etc.
        # for programs that don't need them).
        #
        # eshkol-run locates the packaged agent archive beside the packaged
        # runtime archive and adds it explicitly. This configured list contains
        # only its dependency closure, using package-relative markers rather
        # than build-directory paths.
        list(APPEND ESHKOL_HOST_AGENT_FFI_LINK_ARGS
            "@agent-lib@/eshkol-agent-pcre2${CMAKE_STATIC_LIBRARY_SUFFIX}"
            "@agent-lib@/eshkol-agent-sqlite3${CMAKE_STATIC_LIBRARY_SUFFIX}"
            "@agent-lib@/eshkol-agent-zlib${CMAKE_STATIC_LIBRARY_SUFFIX}"
            "@agent-lib@/eshkol-agent-tree-sitter-grammars${CMAKE_STATIC_LIBRARY_SUFFIX}"
            "@agent-lib@/eshkol-agent-tree-sitter${CMAKE_STATIC_LIBRARY_SUFFIX}"
            "@agent-lib@/eshkol-agent-yoga${CMAKE_STATIC_LIBRARY_SUFFIX}")

        if(WIN32)
            list(APPEND ESHKOL_HOST_AGENT_FFI_LINK_ARGS
                "winhttp.lib"
                "ws2_32.lib"
                "bcrypt.lib"
                "shell32.lib"
                "ole32.lib"
                "advapi32.lib")
        elseif(NOT APPLE)
            list(APPEND ESHKOL_HOST_AGENT_FFI_LINK_ARGS
                "@agent-lib@/eshkol-agent-curl${CMAKE_STATIC_LIBRARY_SUFFIX}")
        endif()
        if(APPLE)
            list(APPEND ESHKOL_HOST_AGENT_FFI_LINK_ARGS
                "-framework" "Security"
                "-framework" "CoreFoundation"
                "-framework" "SystemConfiguration")
        elseif(NOT WIN32)
            list(APPEND ESHKOL_HOST_AGENT_FFI_LINK_ARGS
                "-lssl" "-lcrypto" "-pthread" "-ldl")
        endif()

        eshkol_append_elf_runtime_search_paths(ESHKOL_HOST_AGENT_FFI_LINK_ARGS)

        # The CMake variable carries semicolons as list separators; for
        # build_config.h.in's @VAR@ substitution we want the args
        # whitespace-separated. Convert here. Items that themselves
        # contain spaces (cmake's $<TARGET_FILE:…> generator expressions
        # don't, framework arg pairs are split into two tokens above)
        # are safe; user paths with spaces would not be — but the
        # agent-FFI deps are all system libraries from pkg-config, not
        # user-provided.
        string(REPLACE ";" " " ESHKOL_HOST_AGENT_FFI_LINK_ARGS
                       "${ESHKOL_HOST_AGENT_FFI_LINK_ARGS}")

        # Force-load eshkol-agent-ffi into eshkol-run so the (extern …
        # :real eshkol_*) declarations in lib/agent/*.esk can be
        # resolved by the JIT at runtime. The agent FFI symbols are
        # never referenced from eshkol-run's own C++ code — they exist
        # purely to satisfy Scheme-side FFI lookups via
        # dlsym(RTLD_DEFAULT). Without force_load, the whole archive
        # gets dead-stripped and every (load "lib/agent/regex.esk")
        # under -e JIT dies with "Symbols not found".
        #
        # Must happen here, not in the eshkol-run target section above,
        # because the eshkol-agent-ffi target doesn't exist yet at that
        # point (CMake evaluates if(TARGET…) at configure time).
        #
        # Audit reference: 2026-04-18 v2 BUG 3 ("all lib/agent/*.esk
        # FFI modules fail under JIT").
        if(TARGET eshkol-run)
            # Link eshkol-agent-ffi + its transitive PUBLIC deps
            # (bundled SQLite/PCRE2, native platform HTTP/TLS frameworks,
            # and pinned libcurl/OpenSSL on Linux).
            # into eshkol-run. MUST happen here, not in the eshkol-run
            # config block above, because agent-ffi is defined here.
            if(APPLE)
                target_link_libraries(eshkol-run PRIVATE eshkol-agent-ffi)
                target_link_options(eshkol-run PRIVATE
                    "-Wl,-force_load,$<TARGET_FILE:eshkol-agent-ffi>")
            elseif(NOT WIN32)
                # Keep the whole-archive group in the ordered library list.
                # CMake de-duplicates LINK_OPTIONS and can otherwise split this
                # group away from other --whole-archive uses in sanitizer builds.
                target_link_libraries(eshkol-run PRIVATE
                    "-Wl,--whole-archive" eshkol-agent-ffi "-Wl,--no-whole-archive")
            else()
                if(MSVC)
                    target_link_libraries(eshkol-run PRIVATE eshkol-agent-ffi)
                    target_link_options(eshkol-run PRIVATE
                        "/WHOLEARCHIVE:$<TARGET_FILE:eshkol-agent-ffi>")
                else()
                    target_link_libraries(eshkol-run PRIVATE
                        "-Wl,--whole-archive" eshkol-agent-ffi "-Wl,--no-whole-archive")
                endif()
            endif()
        endif()

        if(TARGET eshkol-repl)
            # Keep the long-lived REPL's JIT resolver on the same footing
            # as eshkol-run -r: agent FFI externs loaded from .esk files
            # should be available in persistent control sessions too.
            if(APPLE)
                target_link_libraries(eshkol-repl PRIVATE eshkol-agent-ffi)
                target_link_options(eshkol-repl PRIVATE
                    "-Wl,-force_load,$<TARGET_FILE:eshkol-agent-ffi>")
            elseif(NOT WIN32)
                target_link_libraries(eshkol-repl PRIVATE
                    "-Wl,--whole-archive" eshkol-agent-ffi "-Wl,--no-whole-archive")
            else()
                if(MSVC)
                    target_link_libraries(eshkol-repl PRIVATE eshkol-agent-ffi)
                    target_link_options(eshkol-repl PRIVATE
                        "/WHOLEARCHIVE:$<TARGET_FILE:eshkol-agent-ffi>")
                else()
                    target_link_libraries(eshkol-repl PRIVATE
                        "-Wl,--whole-archive" eshkol-agent-ffi "-Wl,--no-whole-archive")
                endif()
            endif()
        endif()

        # The standalone hosted-VM executables resolve optional native
        # capabilities through the same process-wide symbol lookup used by
        # eshkol-run.  Force-load the production agent archive here as well;
        # otherwise compression, Tree-sitter, and Yoga silently disappear
        # from VM execution even though LLVM/JIT and AOT have them.
        foreach(_eshkol_vm_host_target IN ITEMS
                eshkol-vm-standalone-test test_vm_c_api eshkol-bootstrap)
            if(TARGET ${_eshkol_vm_host_target})
                if(APPLE)
                    target_link_libraries(${_eshkol_vm_host_target} PRIVATE eshkol-agent-ffi)
                    target_link_options(${_eshkol_vm_host_target} PRIVATE
                        "-Wl,-force_load,$<TARGET_FILE:eshkol-agent-ffi>")
                elseif(NOT WIN32)
                    target_link_libraries(${_eshkol_vm_host_target} PRIVATE
                        "-Wl,--whole-archive" eshkol-agent-ffi "-Wl,--no-whole-archive")
                elseif(MSVC)
                    target_link_libraries(${_eshkol_vm_host_target} PRIVATE eshkol-agent-ffi)
                    target_link_options(${_eshkol_vm_host_target} PRIVATE
                        "/WHOLEARCHIVE:$<TARGET_FILE:eshkol-agent-ffi>")
                else()
                    target_link_libraries(${_eshkol_vm_host_target} PRIVATE
                        "-Wl,--whole-archive" eshkol-agent-ffi "-Wl,--no-whole-archive")
                endif()
                if(NOT _eshkol_vm_host_target STREQUAL "eshkol-bootstrap")
                    eshkol_export_host_agent_api(${_eshkol_vm_host_target})
                endif()
            endif()
        endforeach()

        if(WIN32)
            add_executable(eshkol-windows-agent-test
                tests/agent/windows_native_agent_test.c)
            target_link_libraries(eshkol-windows-agent-test PRIVATE
                eshkol-agent-ffi)
            if(BUILD_TESTING)
                add_test(NAME windows-native-agent
                         COMMAND eshkol-windows-agent-test)
                set_tests_properties(windows-native-agent PROPERTIES
                    TIMEOUT 90)
            endif()
        endif()

        add_executable(eshkol-agent-http-test
            tests/agent/agent_http_contract_test.c)
        target_include_directories(eshkol-agent-http-test PRIVATE
            ${CMAKE_SOURCE_DIR}/inc)
        target_link_libraries(eshkol-agent-http-test PRIVATE eshkol-agent-ffi)
        if(BUILD_TESTING)
            add_test(NAME agent-http-contract COMMAND eshkol-agent-http-test)
            set_tests_properties(agent-http-contract PROPERTIES TIMEOUT 90)
        endif()

        if(UNIX AND TARGET eshkol-subprocess-stream-test)
            find_package(Python3 COMPONENTS Interpreter REQUIRED)
            add_test(NAME agent-subprocess-stream-public
                COMMAND ${Python3_EXECUTABLE}
                    ${CMAKE_SOURCE_DIR}/scripts/test_subprocess_stream_public.py
                    --runner $<TARGET_FILE:eshkol-run>
                    --child $<TARGET_FILE:eshkol-subprocess-stream-test>
                    --source ${CMAKE_SOURCE_DIR}
                    --build-dir ${CMAKE_BINARY_DIR})
            set_tests_properties(agent-subprocess-stream-public PROPERTIES
                TIMEOUT 300 LABELS "resource;subprocess;jit;aot")
        endif()

        # Public Unix-socket JIT/AOT acceptance and explicit VM refusal.
        # These use the production agent archive and run in the default suite.
        if(UNIX AND TARGET eshkol-run AND DEFINED ESHKOL_IPC_UNIX_CASES)
            foreach(case_name ${ESHKOL_IPC_UNIX_CASES})
                foreach(mode jit aot)
                    add_test(NAME ipc-unix-${case_name}-${mode}
                        COMMAND ${Python3_EXECUTABLE}
                            ${CMAKE_SOURCE_DIR}/tests/agent/run_unix_socket_stream_pending.py
                            --runner $<TARGET_FILE:eshkol-run> --mode ${mode} --scenario ${case_name}
                            --work-root ${CMAKE_BINARY_DIR}/ipc-unix-scratch
                            --source ${CMAKE_SOURCE_DIR}/tests/agent/unix_socket_stream_pending.esk
                            --peer $<TARGET_FILE:eshkol-unix-stream-socket-stream-test>
                            --fixture-library $<TARGET_FILE:eshkol-unix-socket-fixture>
                            ${ESHKOL_SOCKET_PENDING_CONTROL_ARGS}
                            --build-dir ${CMAKE_BINARY_DIR})
                    set_tests_properties(ipc-unix-${case_name}-${mode} PROPERTIES
                        LABELS "resource;socket;${mode}" TIMEOUT 300)
                endforeach()
            endforeach()
            foreach(mode jit aot)
                add_test(NAME ipc-unix-lifecycle-${mode}
                    COMMAND ${Python3_EXECUTABLE}
                        ${CMAKE_SOURCE_DIR}/tests/agent/run_unix_socket_stream_pending.py
                        --runner $<TARGET_FILE:eshkol-run> --mode ${mode} --scenario lifecycle
                        --work-root ${CMAKE_BINARY_DIR}/ipc-unix-scratch
                        --source ${CMAKE_SOURCE_DIR}/tests/agent/unix_socket_stream_lifecycle.esk
                        --peer $<TARGET_FILE:eshkol-unix-stream-socket-stream-test>
                        --fixture-library $<TARGET_FILE:eshkol-unix-socket-fixture>
                        ${ESHKOL_SOCKET_PENDING_CONTROL_ARGS}
                        --build-dir ${CMAKE_BINARY_DIR})
                set_tests_properties(ipc-unix-lifecycle-${mode} PROPERTIES
                    LABELS "resource;socket;${mode}" TIMEOUT 300)
            endforeach()
            add_test(NAME ipc-unix-vm-unsupported
                COMMAND ${Python3_EXECUTABLE}
                    ${CMAKE_SOURCE_DIR}/tests/agent/run_unix_socket_stream_pending.py
                    --runner $<TARGET_FILE:eshkol-run> --mode vm --scenario vm-unsupported
                    --work-root ${CMAKE_BINARY_DIR}/ipc-unix-scratch
                    --source ${CMAKE_SOURCE_DIR}/tests/agent/unix_socket_stream_vm_unsupported.esk)
            set_tests_properties(ipc-unix-vm-unsupported PROPERTIES
                LABELS "resource;socket;vm" TIMEOUT 30)
        endif()

        if(UNIX)
            find_package(Threads REQUIRED)
            add_executable(eshkol-agent-websocket-server-test
                tests/agent/websocket_server_contract_test.c)
            target_link_libraries(eshkol-agent-websocket-server-test PRIVATE
                eshkol-agent-ffi Threads::Threads)
            if(BUILD_TESTING)
                add_test(NAME agent-websocket-server-contract
                    COMMAND eshkol-agent-websocket-server-test)
                set_tests_properties(agent-websocket-server-contract PROPERTIES
                    TIMEOUT 30)
            endif()
        endif()

        if(UNIX AND TARGET eshkol-run)
            find_package(Python3 COMPONENTS Interpreter REQUIRED)
            add_test(NAME agent-websocket-server-public-roundtrip
                COMMAND ${Python3_EXECUTABLE}
                    ${CMAKE_SOURCE_DIR}/scripts/test_websocket_server_public.py
                    --eshkol-run $<TARGET_FILE:eshkol-run>
                    --source ${CMAKE_SOURCE_DIR}
                    --build-dir ${CMAKE_BINARY_DIR})
            set_tests_properties(agent-websocket-server-public-roundtrip
                PROPERTIES TIMEOUT 90)
        endif()

        add_executable(eshkol-agent-terminal-status-test
            tests/agent/agent_terminal_status_test.c)
        target_link_libraries(eshkol-agent-terminal-status-test PRIVATE
            eshkol-agent-ffi)
        if(BUILD_TESTING)
            add_test(NAME agent-terminal-status
                COMMAND eshkol-agent-terminal-status-test)
            set_tests_properties(agent-terminal-status PROPERTIES TIMEOUT 30)
        endif()

        add_executable(eshkol-agent-sse-test
            tests/agent/agent_sse_parser_test.c)
        target_include_directories(eshkol-agent-sse-test PRIVATE
            ${CMAKE_SOURCE_DIR}/inc
            ${AGENT_FFI_DIR})
        target_link_libraries(eshkol-agent-sse-test PRIVATE eshkol-agent-ffi)
        if(BUILD_TESTING)
            add_test(NAME agent-sse-parser COMMAND eshkol-agent-sse-test)
            set_tests_properties(agent-sse-parser PROPERTIES TIMEOUT 30)
        endif()

        add_executable(eshkol-agent-capabilities-test
            tests/agent/agent_capabilities_test.c)
        target_link_libraries(eshkol-agent-capabilities-test PRIVATE
            eshkol-agent-ffi)
        if(NOT WIN32)
            target_link_libraries(eshkol-agent-capabilities-test PRIVATE m)
        endif()
        if(BUILD_TESTING)
            add_test(NAME agent-production-capabilities
                COMMAND eshkol-agent-capabilities-test)
            set_tests_properties(agent-production-capabilities PROPERTIES
                TIMEOUT 90)
        endif()

        # A force-loaded C++ static dependency must not emit private copies of
        # libc++ exception RTTI.  Yoga disables RTTI upstream; Eshkol overrides
        # that above so parser catches and library throws share the canonical
        # std::exception typeinfo on Mach-O.  This executable deliberately
        # references Yoga before exercising the exact out_of_range path that
        # regressed numeric parsing, making the ABI contract observable in CI.
        add_executable(eshkol-agent-cxx-exception-abi-test
            tests/agent/agent_cpp_exception_abi_test.cpp)
        target_include_directories(eshkol-agent-cxx-exception-abi-test PRIVATE
            ${CMAKE_SOURCE_DIR}/inc)
        target_link_libraries(eshkol-agent-cxx-exception-abi-test PRIVATE
            eshkol-agent-ffi)
        if(BUILD_TESTING)
            add_test(NAME agent-cxx-exception-abi
                COMMAND eshkol-agent-cxx-exception-abi-test)
            set_tests_properties(agent-cxx-exception-abi PROPERTIES
                TIMEOUT 30)
        endif()
    else()
        message(STATUS "Agent FFI modules: lib/agent/c/ not found, skipping")
    endif()
endif()

# One bounded export table per native JIT host, with or without optional FFI,
# for both Windows driver families. Registered once, after the optional agent
# archive is known; the seed omits generated runtime output.
if(WIN32)
    foreach(_eshkol_export_host IN ITEMS eshkol-run eshkol-repl eshkol-bootstrap)
        if(TARGET ${_eshkol_export_host})
            eshkol_windows_export_runtime(${_eshkol_export_host})
        endif()
    endforeach()
endif()

# SQLite's byte-preserving column contract is tested against the same agent
# archive consumed by AOT programs. Keep this test beside the archive wiring so
# it cannot silently become a standalone system-SQLite test.
if(ESHKOL_BUILD_TESTS AND TARGET eshkol-agent-ffi AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/ffi/sqlite_column_roundtrip_test.c")
    add_executable(eshkol-agent-sqlite-column-roundtrip
        tests/ffi/sqlite_column_roundtrip_test.c)
    target_include_directories(eshkol-agent-sqlite-column-roundtrip PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/inc")
    target_compile_definitions(eshkol-agent-sqlite-column-roundtrip PRIVATE
        ESHKOL_SQLITE_TEST_USE_RUNTIME=1)
    target_link_libraries(eshkol-agent-sqlite-column-roundtrip PRIVATE
        eshkol-agent-ffi)
    add_test(NAME agent-sqlite-column-roundtrip
        COMMAND eshkol-agent-sqlite-column-roundtrip)
    set_tests_properties(agent-sqlite-column-roundtrip PROPERTIES TIMEOUT 30)
endif()

# Re-emit build_config.h after the agent-FFI block so
# ESHKOL_HOST_AGENT_FFI_LINK_ARGS gets baked in. The earlier
# configure_file (line ~917) ran before the agent block was processed,
# so without this re-emit the macro would always be empty in the
# header. Generator expressions like $<TARGET_FILE:eshkol-agent-ffi>
# are evaluated at build time, so the resulting string carries the
# unresolved expression; eshkol-run.cpp resolves it at link step by
# string-replacing against the build directory.
if(DEFINED ESHKOL_GENERATED_INCLUDE_DIR AND TARGET eshkol-agent-ffi)
    configure_file(
      "${CMAKE_CURRENT_SOURCE_DIR}/cmake/build_config.h.in"
      "${ESHKOL_GENERATED_INCLUDE_DIR}/eshkol/build_config.h"
      @ONLY
    )
endif()

# Record the producer's exact LLVM/platform + agent-FFI link closure for
# Eshkol::ffi after all FetchContent/agent targets are defined (v1.4.1 SDK).
set(_eshkol_sdk_dep_archives "")
foreach(_dep_tgt IN ITEMS
    eshkol-agent-ffi
    eshkol-agent-sqlite3
    eshkol-agent-tree-sitter-grammars
    pcre2-8-static
    zlibstatic
    tree-sitter
    yogacore)
  if(TARGET ${_dep_tgt})
    install(FILES "$<TARGET_FILE:${_dep_tgt}>"
            DESTINATION "${CMAKE_INSTALL_LIBDIR}/eshkol/sdk-deps")
    list(APPEND _eshkol_sdk_dep_archives "$<TARGET_FILE_NAME:${_dep_tgt}>")
  endif()
endforeach()

set(_eshkol_ffi_tls_libs "")
if(ESHKOL_TLS_OPENSSL_FOUND AND OPENSSL_SSL_LIBRARY AND OPENSSL_CRYPTO_LIBRARY)
  list(APPEND _eshkol_ffi_tls_libs "${OPENSSL_SSL_LIBRARY}" "${OPENSSL_CRYPTO_LIBRARY}")
endif()
set(_eshkol_ffi_apple_frameworks "")
if(APPLE)
  list(APPEND _eshkol_ffi_apple_frameworks
       "-framework CoreGraphics" "-framework SystemConfiguration")
endif()

set(_eshkol_ffi_abi_defs "")
if(ESHKOL_MEMORY_ABI_V2)
  set(_eshkol_ffi_abi_defs "ESHKOL_MEMORY_ABI_V2_ENABLED=1")
endif()

set(_eshkol_ffi_cuda_libs "")
if(ESHKOL_GPU_BACKEND STREQUAL "CUDA" AND NOT WIN32)
  if(CUDAToolkit_LIBRARY_DIR)
    list(APPEND _eshkol_ffi_cuda_libs "-L${CUDAToolkit_LIBRARY_DIR}" "-Wl,-rpath,${CUDAToolkit_LIBRARY_DIR}")
  endif()
  list(APPEND _eshkol_ffi_cuda_libs "-lcudart")
endif()
set(_eshkol_ffi_blas_libs "")
if(NOT APPLE AND NOT WIN32 AND ESHKOL_HOST_BLAS_LINK_ARGS)
  list(APPEND _eshkol_ffi_blas_libs ${ESHKOL_HOST_BLAS_LINK_ARGS})
endif()

set(_eshkol_ffi_link_file "${CMAKE_CURRENT_BINARY_DIR}/EshkolFfiLink-$<CONFIG>.cmake")
set(_eshkol_ffi_link_content "# Auto-generated by Eshkol build — LLVM/platform link contract for Eshkol::ffi\nset(_eshkol_ffi_llvm_link_dirs \"${LLVM_LIBRARY_DIRS}\")\nset(_eshkol_ffi_llvm_libs \"${LLVM_LIBS_LIST};${LLVM_SYSTEM_LIBS_LIST}\")\nset(_eshkol_ffi_extra_libs \"${ESHKOL_EXTRA_LINK_LIBS};${_eshkol_ffi_cuda_libs};${_eshkol_ffi_blas_libs}\")\nset(_eshkol_ffi_tls_libs \"${_eshkol_ffi_tls_libs}\")\nset(_eshkol_ffi_apple_frameworks \"${_eshkol_ffi_apple_frameworks}\")\nset(_eshkol_ffi_sdk_dep_archives \"${_eshkol_sdk_dep_archives}\")\nset(_eshkol_ffi_abi_defs \"${_eshkol_ffi_abi_defs}\")\n")
file(GENERATE OUTPUT "${_eshkol_ffi_link_file}"
     CONTENT "${_eshkol_ffi_link_content}")
install(FILES "${_eshkol_ffi_link_file}"
        RENAME EshkolFfiLink.cmake
        DESTINATION ${CMAKE_INSTALL_DATADIR}/eshkol/cmake)

