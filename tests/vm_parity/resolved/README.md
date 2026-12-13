# Reclassified VM parity reproducers

These programs were formerly filed under `tests/vm_parity/found/`. The
execution-backed parity gate reran each on native LLVM and the standalone VM;
their normalized outputs now agree, so they are kept here as resolved records
rather than active divergence claims. Their source comments preserve the original report and
the measured expected values.

The reclassified set is:

- `ad_gradient_wrong.esk`
- `char_type_collapsed.esk`
- `error_object_irritants_empty.esk`
- `tensor_shape_empty_native_is_right.esk`
- `tensor_shape_empty_vector.esk`
- `vm_tail_let_locals_no_tco.esk`
- `when_tail_call_no_tco.esk`
- `builtin_shadow_ignored_by_opcode_dispatch.esk`
- `consecutive_do_state_leak.esk`
- `define_after_do_corrupted.esk`
- `do_composition_broken.esk`
- `dynamic_wind_after_twice.esk`
- `equal_eq_structural_false.esk`
- `exact_division_lost.esk`
- `expt_bignum_to_float.esk`
- `float_display_1e10.esk`
- `force_returns_promise.esk`
- `iota_returns_empty.esk`
- `macro_set_top_level.esk`
- `map_two_lists_eskb_route.esk`
- `modulo_inexact_collapsed_vm.esk`
- `recursive_macro_zero.esk`
- `splice_middle_order.esk`
- `symbol_string_unhandled_fid.esk`
- `tensor_nested_collection_native.esk`
- `tensor_ref_component_oob_native.esk`
- `tensor_set_oob_silent_native.esk`
- `write_does_not_quote.esk`
- `sqrt_exact_negative.esk`
- `weh_handler_return_swallows_condition.esk`
- `internal_define_let_initializer.esk`
- `closure_nesting_32_levels.esk`
- `dynamic_wind_nesting_33_levels.esk`
- `append_improper_tail.esk`
- `argument_evaluation_order.esk`
- `lambda_more_than_16_parameters.esk`
- `letrec_mutual_tail_calls.esk`
- `nested_derivative_through_exact.esk`
- `apply_non_list_argument.esk`
- `apply_procedure_more_than_16_parameters.esk`
- `fact_equal_structural_native.esk`
- `for_each_non_list_argument.esk`
- `continuation_reentry_after_later_define.esk`
- `do_loop_closure_binding.esk`
