# Eshkol API Reference

Generated from the Doxygen `/** ... */` comment blocks in the public headers under `inc/eshkol/**/*.h`. Do not edit files under `docs/api/` by hand — regenerate with:

```sh
python3 scripts/gen_api_docs.py
```

**Coverage:** 3565/9167 public symbols documented (38.9%), 5602 undocumented.

See also [INDEX.md](INDEX.md) for an alphabetical symbol table.

The reviewed DD-11 consumer-facing subset is tracked in [public_surface.md](public_surface.md); the coverage gate verifies every entry has a source, page anchor, and index link.

## Subsystems

### (root headers)

503/1115 symbols documented.

| Header | Symbols | Documented |
|---|---:|---:|
| [`abi_fingerprint.h`](abi_fingerprint.md) | 46 | 14 |
| [`agent_capabilities.h`](agent_capabilities.md) | 59 | 46 |
| [`agent_http.h`](agent_http.md) | 27 | 0 |
| [`agent_http_sse_adapter.h`](agent_http_sse_adapter.md) | 19 | 5 |
| [`agent_platform.h`](agent_platform.md) | 2 | 0 |
| [`builtin_libraries.h`](builtin_libraries.md) | 4 | 1 |
| [`driver_output_ownership.h`](driver_output_ownership.md) | 37 | 21 |
| [`eshkol.h`](eshkol.md) | 393 | 222 |
| [`eshkol_ffi.h`](eshkol_ffi.md) | 45 | 33 |
| [`exhaustive_dispatch.h`](exhaustive_dispatch.md) | 2 | 0 |
| [`http_request_utils.h`](http_request_utils.md) | 42 | 16 |
| [`llvm_backend.h`](llvm_backend.md) | 89 | 6 |
| [`logger.h`](logger.md) | 42 | 26 |
| [`memory_abi_v2.h`](memory_abi_v2.md) | 30 | 25 |
| [`model_io.h`](model_io.md) | 8 | 5 |
| [`module_resolver.h`](module_resolver.md) | 8 | 0 |
| [`module_visibility.h`](module_visibility.md) | 1 | 0 |
| [`phase_time.h`](phase_time.md) | 3 | 0 |
| [`platform_runtime.h`](platform_runtime.md) | 56 | 42 |
| [`runtime_exports.h`](runtime_exports.md) | 57 | 36 |
| [`runtime_kernels.h`](runtime_kernels.md) | 41 | 0 |
| [`stdlib_identity.h`](stdlib_identity.md) | 5 | 4 |
| [`strict_resource_contracts.h`](strict_resource_contracts.md) | 51 | 1 |
| [`strict_source_identity.h`](strict_source_identity.md) | 2 | 0 |
| [`tensor_cross_entropy.h`](tensor_cross_entropy.md) | 5 | 0 |
| [`tensor_validation.h`](tensor_validation.md) | 4 | 0 |
| [`tensorcore_adapter.h`](tensorcore_adapter.md) | 37 | 0 |

### `backend/`

1387/3482 symbols documented.

| Header | Symbols | Documented |
|---|---:|---:|
| [`backend/arithmetic_codegen.h`](backend/arithmetic_codegen.md) | 62 | 53 |
| [`backend/autodiff_codegen.h`](backend/autodiff_codegen.md) | 212 | 129 |
| [`backend/binding_codegen.h`](backend/binding_codegen.md) | 79 | 25 |
| [`backend/blas_backend.h`](backend/blas_backend.md) | 23 | 23 |
| [`backend/builder_specialize.h`](backend/builder_specialize.md) | 24 | 0 |
| [`backend/builtin_declarations.h`](backend/builtin_declarations.md) | 16 | 6 |
| [`backend/call_apply_codegen.h`](backend/call_apply_codegen.md) | 67 | 24 |
| [`backend/cblas_compat.h`](backend/cblas_compat.md) | 7 | 0 |
| [`backend/closure_capture_scope.h`](backend/closure_capture_scope.md) | 8 | 8 |
| [`backend/codegen_context.h`](backend/codegen_context.md) | 202 | 55 |
| [`backend/collection_codegen.h`](backend/collection_codegen.md) | 35 | 21 |
| [`backend/complex_codegen.h`](backend/complex_codegen.md) | 37 | 26 |
| [`backend/control_flow_codegen.h`](backend/control_flow_codegen.md) | 32 | 12 |
| [`backend/cpu_features.h`](backend/cpu_features.md) | 49 | 22 |
| [`backend/debug_artifact.h`](backend/debug_artifact.md) | 2 | 0 |
| [`backend/differential_form_core.h`](backend/differential_form_core.md) | 17 | 12 |
| [`backend/frechet_mean_core.h`](backend/frechet_mean_core.md) | 8 | 4 |
| [`backend/function_cache.h`](backend/function_cache.md) | 30 | 11 |
| [`backend/function_codegen.h`](backend/function_codegen.md) | 19 | 7 |
| [`backend/hash_codegen.h`](backend/hash_codegen.md) | 39 | 9 |
| [`backend/homoiconic_codegen.h`](backend/homoiconic_codegen.md) | 16 | 11 |
| [`backend/ir_builder.h`](backend/ir_builder.md) | 10 | 0 |
| [`backend/libm_codegen.h`](backend/libm_codegen.md) | 5 | 5 |
| [`backend/link_probe.h`](backend/link_probe.md) | 1 | 1 |
| [`backend/llvm_codegen.h`](backend/llvm_codegen.md) | 1015 | 35 |
| [`backend/llvm_compat.h`](backend/llvm_compat.md) | 4 | 0 |
| [`backend/logic_workspace_codegen.h`](backend/logic_workspace_codegen.md) | 43 | 25 |
| [`backend/map_codegen.h`](backend/map_codegen.md) | 55 | 24 |
| [`backend/memory_codegen.h`](backend/memory_codegen.md) | 94 | 41 |
| [`backend/mutation_observation.h`](backend/mutation_observation.md) | 8 | 0 |
| [`backend/noreturn_blocks.h`](backend/noreturn_blocks.md) | 6 | 0 |
| [`backend/parallel_codegen.h`](backend/parallel_codegen.md) | 62 | 19 |
| [`backend/qllm_backward.h`](backend/qllm_backward.md) | 10 | 0 |
| [`backend/riemannian_core.h`](backend/riemannian_core.md) | 115 | 50 |
| [`backend/static_callee_binding.h`](backend/static_callee_binding.md) | 13 | 7 |
| [`backend/string_io_codegen.h`](backend/string_io_codegen.md) | 76 | 57 |
| [`backend/system_codegen.h`](backend/system_codegen.md) | 290 | 275 |
| [`backend/tagged_value_codegen.h`](backend/tagged_value_codegen.md) | 57 | 49 |
| [`backend/tail_call_codegen.h`](backend/tail_call_codegen.md) | 30 | 16 |
| [`backend/tensor_backward.h`](backend/tensor_backward.md) | 22 | 22 |
| [`backend/tensor_codegen.h`](backend/tensor_codegen.md) | 222 | 193 |
| [`backend/tensor_shape_guard.h`](backend/tensor_shape_guard.md) | 2 | 0 |
| [`backend/tensorcore_codegen.h`](backend/tensorcore_codegen.md) | 7 | 0 |
| [`backend/thread_pool.h`](backend/thread_pool.md) | 61 | 48 |
| [`backend/type_system.h`](backend/type_system.md) | 77 | 21 |
| [`backend/vm.h`](backend/vm.md) | 75 | 2 |
| [`backend/vm_func_arity.h`](backend/vm_func_arity.md) | 8 | 2 |
| [`backend/vm_host_ops.h`](backend/vm_host_ops.md) | 25 | 0 |
| [`backend/vm_limits.h`](backend/vm_limits.md) | 29 | 0 |
| [`backend/work_stealing_deque.h`](backend/work_stealing_deque.md) | 76 | 37 |

### `backend/gpu/`

59/79 symbols documented.

| Header | Symbols | Documented |
|---|---:|---:|
| [`backend/gpu/gpu_memory.h`](backend/gpu/gpu_memory.md) | 61 | 51 |
| [`backend/gpu/matmul_range_guard.h`](backend/gpu/matmul_range_guard.md) | 1 | 1 |
| [`backend/gpu/ozaki_scheme.h`](backend/gpu/ozaki_scheme.md) | 17 | 7 |

### `backend/xla/`

287/486 symbols documented.

| Header | Symbols | Documented |
|---|---:|---:|
| [`backend/xla/device_lowering.h`](backend/xla/device_lowering.md) | 31 | 22 |
| [`backend/xla/device_op_emission.h`](backend/xla/device_op_emission.md) | 3 | 3 |
| [`backend/xla/geometric_lowering.h`](backend/xla/geometric_lowering.md) | 8 | 8 |
| [`backend/xla/pjrt_client.h`](backend/xla/pjrt_client.md) | 57 | 22 |
| [`backend/xla/region_execution.h`](backend/xla/region_execution.md) | 19 | 10 |
| [`backend/xla/region_formation.h`](backend/xla/region_formation.md) | 62 | 33 |
| [`backend/xla/shape_specialization_cache.h`](backend/xla/shape_specialization_cache.md) | 26 | 0 |
| [`backend/xla/stablehlo_emitter.h`](backend/xla/stablehlo_emitter.md) | 87 | 62 |
| [`backend/xla/training_step_lowering.h`](backend/xla/training_step_lowering.md) | 23 | 17 |
| [`backend/xla/xla_codegen.h`](backend/xla/xla_codegen.md) | 41 | 30 |
| [`backend/xla/xla_compiler.h`](backend/xla/xla_compiler.md) | 29 | 12 |
| [`backend/xla/xla_memory.h`](backend/xla/xla_memory.md) | 25 | 16 |
| [`backend/xla/xla_runtime.h`](backend/xla/xla_runtime.md) | 39 | 25 |
| [`backend/xla/xla_types.h`](backend/xla/xla_types.md) | 36 | 27 |

### `bridge/`

37/37 symbols documented.

| Header | Symbols | Documented |
|---|---:|---:|
| [`bridge/qllm_bridge.h`](bridge/qllm_bridge.md) | 28 | 28 |
| [`bridge/space_form.h`](bridge/space_form.md) | 9 | 9 |

### `core/`

622/1658 symbols documented.

| Header | Symbols | Documented |
|---|---:|---:|
| [`core/arity_contract.h`](core/arity_contract.md) | 3 | 3 |
| [`core/asp_solver.h`](core/asp_solver.md) | 15 | 0 |
| [`core/ast_routing.h`](core/ast_routing.md) | 3 | 0 |
| [`core/bignum.h`](core/bignum.md) | 45 | 27 |
| [`core/cdcl_sat.h`](core/cdcl_sat.md) | 20 | 0 |
| [`core/ce_persist.h`](core/ce_persist.md) | 11 | 0 |
| [`core/cert_chain_v2.h`](core/cert_chain_v2.md) | 16 | 0 |
| [`core/cls_zset_memory.h`](core/cls_zset_memory.md) | 10 | 0 |
| [`core/collectives.h`](core/collectives.md) | 12 | 12 |
| [`core/complex_math.h`](core/complex_math.md) | 33 | 30 |
| [`core/config.h`](core/config.md) | 63 | 19 |
| [`core/coroutine.h`](core/coroutine.md) | 33 | 11 |
| [`core/curvature_runtime.h`](core/curvature_runtime.md) | 24 | 4 |
| [`core/dbsp_zset_kg.h`](core/dbsp_zset_kg.md) | 22 | 0 |
| [`core/diff_egglog.h`](core/diff_egglog.md) | 18 | 0 |
| [`core/doc_query.h`](core/doc_query.md) | 5 | 5 |
| [`core/dtoa_shortest.h`](core/dtoa_shortest.md) | 2 | 2 |
| [`core/embedded_doc_pack.h`](core/embedded_doc_pack.md) | 11 | 0 |
| [`core/escape_ledger.h`](core/escape_ledger.md) | 14 | 0 |
| [`core/eval_bridge.h`](core/eval_bridge.md) | 9 | 4 |
| [`core/event_loop.h`](core/event_loop.md) | 33 | 24 |
| [`core/execution_profile.h`](core/execution_profile.md) | 47 | 11 |
| [`core/fenced_cognitive_ckpt.h`](core/fenced_cognitive_ckpt.md) | 12 | 0 |
| [`core/forney_fg.h`](core/forney_fg.md) | 25 | 0 |
| [`core/gensym_sequence.h`](core/gensym_sequence.md) | 1 | 0 |
| [`core/gflownet_ebm.h`](core/gflownet_ebm.md) | 20 | 0 |
| [`core/handle.h`](core/handle.md) | 21 | 14 |
| [`core/holomorphic_wfr.h`](core/holomorphic_wfr.md) | 12 | 0 |
| [`core/http_event_server.h`](core/http_event_server.md) | 15 | 0 |
| [`core/http_syntax.h`](core/http_syntax.md) | 25 | 21 |
| [`core/i128.h`](core/i128.md) | 18 | 0 |
| [`core/i128_runtime.h`](core/i128_runtime.md) | 12 | 0 |
| [`core/image_io.h`](core/image_io.md) | 4 | 4 |
| [`core/inference.h`](core/inference.md) | 21 | 8 |
| [`core/interval_taylor_enclosure.h`](core/interval_taylor_enclosure.md) | 12 | 0 |
| [`core/introspection.h`](core/introspection.md) | 32 | 31 |
| [`core/linear_solve.h`](core/linear_solve.md) | 9 | 4 |
| [`core/linear_solve_portable.h`](core/linear_solve_portable.md) | 1 | 1 |
| [`core/logic.h`](core/logic.md) | 43 | 11 |
| [`core/nars_truth.h`](core/nars_truth.md) | 20 | 0 |
| [`core/net.h`](core/net.md) | 20 | 16 |
| [`core/number_syntax.h`](core/number_syntax.md) | 21 | 2 |
| [`core/object_limits.h`](core/object_limits.md) | 4 | 0 |
| [`core/onnx_export.h`](core/onnx_export.md) | 1 | 0 |
| [`core/os_drivers_vfs.h`](core/os_drivers_vfs.md) | 66 | 66 |
| [`core/os_k5_k6_services.h`](core/os_k5_k6_services.md) | 44 | 44 |
| [`core/os_page_hooks.h`](core/os_page_hooks.md) | 13 | 0 |
| [`core/os_self_host.h`](core/os_self_host.md) | 12 | 12 |
| [`core/os_syscall_abi.h`](core/os_syscall_abi.md) | 25 | 9 |
| [`core/os_vm_shell.h`](core/os_vm_shell.md) | 18 | 18 |
| [`core/prng_state.h`](core/prng_state.md) | 3 | 0 |
| [`core/program_capsule.h`](core/program_capsule.md) | 17 | 0 |
| [`core/protobuf_wire.h`](core/protobuf_wire.md) | 22 | 9 |
| [`core/qtt_incremental_psi.h`](core/qtt_incremental_psi.md) | 23 | 0 |
| [`core/rational.h`](core/rational.md) | 38 | 10 |
| [`core/rationalize_impl.h`](core/rationalize_impl.md) | 1 | 0 |
| [`core/reader_limits.h`](core/reader_limits.md) | 9 | 7 |
| [`core/recursive_ivm.h`](core/recursive_ivm.md) | 19 | 0 |
| [`core/residence.h`](core/residence.md) | 25 | 0 |
| [`core/resident_cognition.h`](core/resident_cognition.md) | 9 | 0 |
| [`core/resource_lease.h`](core/resource_lease.md) | 51 | 24 |
| [`core/resource_limits.h`](core/resource_limits.md) | 67 | 40 |
| [`core/ring_carrier.h`](core/ring_carrier.md) | 18 | 0 |
| [`core/ring_carrier_tagged.h`](core/ring_carrier_tagged.md) | 5 | 3 |
| [`core/runtime.h`](core/runtime.md) | 73 | 56 |
| [`core/saturating_vjp.h`](core/saturating_vjp.md) | 2 | 1 |
| [`core/scalar_adjoint.h`](core/scalar_adjoint.md) | 2 | 0 |
| [`core/seed_entropy.h`](core/seed_entropy.md) | 2 | 0 |
| [`core/sexp_to_ast.h`](core/sexp_to_ast.md) | 8 | 8 |
| [`core/sheaf_workspace.h`](core/sheaf_workspace.md) | 14 | 0 |
| [`core/slg_table.h`](core/slg_table.md) | 15 | 0 |
| [`core/soft_unify_semiring.h`](core/soft_unify_semiring.md) | 38 | 0 |
| [`core/stack_guard.h`](core/stack_guard.md) | 4 | 1 |
| [`core/staged_value_grad.h`](core/staged_value_grad.md) | 21 | 0 |
| [`core/starlight_unified_diff_zx.h`](core/starlight_unified_diff_zx.md) | 12 | 0 |
| [`core/stdlib_partition.h`](core/stdlib_partition.md) | 5 | 0 |
| [`core/stl_control_loop.h`](core/stl_control_loop.md) | 10 | 0 |
| [`core/string_escape.h`](core/string_escape.md) | 3 | 0 |
| [`core/subprocess_stream.h`](core/subprocess_stream.md) | 11 | 0 |
| [`core/symbol_syntax.h`](core/symbol_syntax.md) | 16 | 4 |
| [`core/table_hash.h`](core/table_hash.md) | 2 | 0 |
| [`core/tensor_inverse_checked.h`](core/tensor_inverse_checked.md) | 3 | 0 |
| [`core/tensor_view.h`](core/tensor_view.md) | 22 | 0 |
| [`core/tls.h`](core/tls.md) | 20 | 17 |
| [`core/unicode.h`](core/unicode.md) | 12 | 7 |
| [`core/unix_socket_stream.h`](core/unix_socket_stream.md) | 16 | 0 |
| [`core/vsa_hdc.h`](core/vsa_hdc.md) | 20 | 0 |
| [`core/websocket_handshake.h`](core/websocket_handshake.md) | 29 | 18 |
| [`core/workspace.h`](core/workspace.md) | 15 | 4 |

### `frontend/`

99/488 symbols documented.

| Header | Symbols | Documented |
|---|---:|---:|
| [`frontend/ast_strings.h`](frontend/ast_strings.md) | 15 | 11 |
| [`frontend/binding_forms.h`](frontend/binding_forms.md) | 3 | 0 |
| [`frontend/diagnostic.h`](frontend/diagnostic.md) | 8 | 0 |
| [`frontend/differentiation_graph.h`](frontend/differentiation_graph.md) | 37 | 0 |
| [`frontend/effect_syntax_core.h`](frontend/effect_syntax_core.md) | 35 | 8 |
| [`frontend/feature_identifiers.h`](frontend/feature_identifiers.md) | 1 | 0 |
| [`frontend/incrementalize.h`](frontend/incrementalize.md) | 12 | 0 |
| [`frontend/interop_emit.h`](frontend/interop_emit.md) | 2 | 2 |
| [`frontend/macro_expander.h`](frontend/macro_expander.md) | 50 | 21 |
| [`frontend/module_graph.h`](frontend/module_graph.md) | 15 | 0 |
| [`frontend/module_interface.h`](frontend/module_interface.md) | 47 | 0 |
| [`frontend/node_identity.h`](frontend/node_identity.md) | 14 | 14 |
| [`frontend/ownership.h`](frontend/ownership.md) | 33 | 0 |
| [`frontend/scalar_lowering.h`](frontend/scalar_lowering.md) | 16 | 0 |
| [`frontend/semantic_identity.h`](frontend/semantic_identity.md) | 75 | 0 |
| [`frontend/shadowable_ops.h`](frontend/shadowable_ops.md) | 1 | 0 |
| [`frontend/source_paths.h`](frontend/source_paths.md) | 2 | 2 |
| [`frontend/syntax_color.h`](frontend/syntax_color.md) | 19 | 17 |
| [`frontend/syntax_datum.h`](frontend/syntax_datum.md) | 43 | 18 |
| [`frontend/syntax_rules.h`](frontend/syntax_rules.md) | 2 | 2 |
| [`frontend/syntax_rules_core.h`](frontend/syntax_rules_core.md) | 37 | 4 |
| [`frontend/workspace.h`](frontend/workspace.md) | 21 | 0 |

### `graphics/`

20/43 symbols documented.

| Header | Symbols | Documented |
|---|---:|---:|
| [`graphics/os_k5_scene_bridge.h`](graphics/os_k5_scene_bridge.md) | 1 | 1 |
| [`graphics/scene_v1.h`](graphics/scene_v1.md) | 42 | 19 |

### `hir/`

24/152 symbols documented.

| Header | Symbols | Documented |
|---|---:|---:|
| [`hir/flow_env.h`](hir/flow_env.md) | 21 | 9 |
| [`hir/hir.h`](hir/hir.md) | 47 | 7 |
| [`hir/hir_diff_net.h`](hir/hir_diff_net.md) | 15 | 6 |
| [`hir/hir_lower_llvm.h`](hir/hir_lower_llvm.md) | 6 | 0 |
| [`hir/hir_lower_vm.h`](hir/hir_lower_vm.md) | 5 | 0 |
| [`hir/hir_opt.h`](hir/hir_opt.md) | 3 | 0 |
| [`hir/hir_types.h`](hir/hir_types.md) | 55 | 2 |

### `kernel/`

0/240 symbols documented.

| Header | Symbols | Documented |
|---|---:|---:|
| [`kernel/k1_boot_traps.h`](kernel/k1_boot_traps.md) | 79 | 0 |
| [`kernel/k2_mmu_frames.h`](kernel/k2_mmu_frames.md) | 80 | 0 |
| [`kernel/k3_smp_cap_ipc.h`](kernel/k3_smp_cap_ipc.md) | 54 | 0 |
| [`kernel/k_kernel_policy.h`](kernel/k_kernel_policy.md) | 27 | 0 |

### `mir/`

4/140 symbols documented.

| Header | Symbols | Documented |
|---|---:|---:|
| [`mir/hir_lower_mir.h`](mir/hir_lower_mir.md) | 5 | 0 |
| [`mir/mir.h`](mir/mir.md) | 47 | 4 |
| [`mir/mir_abi.h`](mir/mir_abi.md) | 39 | 0 |
| [`mir/mir_interactive.h`](mir/mir_interactive.md) | 37 | 0 |
| [`mir/mir_lower_c11.h`](mir/mir_lower_c11.md) | 7 | 0 |
| [`mir/mir_lower_eskb.h`](mir/mir_lower_eskb.md) | 5 | 0 |

### `ml/`

22/28 symbols documented.

| Header | Symbols | Documented |
|---|---:|---:|
| [`ml/mixed_curvature_step.h`](ml/mixed_curvature_step.md) | 15 | 12 |
| [`ml/sharded_checkpoint.h`](ml/sharded_checkpoint.md) | 6 | 3 |
| [`ml/training_checkpoint.h`](ml/training_checkpoint.md) | 7 | 7 |

### `pkg/`

5/5 symbols documented.

| Header | Symbols | Documented |
|---|---:|---:|
| [`pkg/subprocess.h`](pkg/subprocess.md) | 5 | 5 |

### `platform/`

58/148 symbols documented.

| Header | Symbols | Documented |
|---|---:|---:|
| [`platform/audio.h`](platform/audio.md) | 28 | 12 |
| [`platform/event.h`](platform/event.md) | 35 | 0 |
| [`platform/midi.h`](platform/midi.md) | 26 | 13 |
| [`platform/platform.h`](platform/platform.md) | 16 | 15 |
| [`platform/window.h`](platform/window.md) | 43 | 18 |

### `types/`

438/1062 symbols documented.

| Header | Symbols | Documented |
|---|---:|---:|
| [`types/dependent.h`](types/dependent.md) | 63 | 29 |
| [`types/effect_check.h`](types/effect_check.md) | 2 | 1 |
| [`types/hole_synthesis.h`](types/hole_synthesis.md) | 19 | 4 |
| [`types/hott_cubical.h`](types/hott_cubical.md) | 32 | 8 |
| [`types/hott_forms.h`](types/hott_forms.md) | 9 | 3 |
| [`types/hott_types.h`](types/hott_types.md) | 149 | 85 |
| [`types/post_cubical.h`](types/post_cubical.md) | 28 | 4 |
| [`types/quantum_types.h`](types/quantum_types.md) | 59 | 23 |
| [`types/refinement.h`](types/refinement.md) | 15 | 4 |
| [`types/smt.h`](types/smt.md) | 165 | 30 |
| [`types/structural_checker.h`](types/structural_checker.md) | 10 | 3 |
| [`types/structural_types.h`](types/structural_types.md) | 95 | 27 |
| [`types/type_checker.h`](types/type_checker.md) | 309 | 172 |
| [`types/type_relation.h`](types/type_relation.md) | 32 | 16 |
| [`types/type_term.h`](types/type_term.md) | 64 | 24 |
| [`types/witness_reflection.h`](types/witness_reflection.md) | 11 | 5 |

### `util/`

0/4 symbols documented.

| Header | Symbols | Documented |
|---|---:|---:|
| [`util/continuation_task.h`](util/continuation_task.md) | 4 | 0 |
