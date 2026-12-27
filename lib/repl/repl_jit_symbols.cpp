//
// Copyright (C) tsotchke
//
// SPDX-License-Identifier: MIT
//
// Runtime symbol registration for ReplJITContext (extracted from repl_jit.cpp).
//

#include <eshkol/core/scalar_adjoint.h>
#include "repl_jit_internal.h"
#include <eshkol/core/introspection.h>
#include <eshkol/eshkol.h>
#include <eshkol/abi_fingerprint.h>
#include <eshkol/llvm_backend.h>
#include <eshkol/platform_runtime.h>
#include <eshkol/runtime_exports.h>
#include "../core/keychain_native.h"
#include "eshkol/core/curvature_runtime.h"
#include <eshkol/model_io.h>
#include <eshkol/core/bignum.h>
#include <eshkol/core/i128_runtime.h>
#include <eshkol/core/linear_solve.h>
#include <eshkol/core/rational.h>
#include <eshkol/core/runtime.h>
#include <eshkol/core/resource_limits.h>
#include <eshkol/core/reader_limits.h>
#include <eshkol/types/hott_types.h>
#include "eshkol/core/net.h"
#include "eshkol/core/tls.h"
#if defined(ESHKOL_PLATFORM_LAYER)
#include <eshkol/platform/audio.h>
#include <eshkol/platform/midi.h>
#include <eshkol/platform/window.h>
#endif
#include "../core/arena_memory.h"
#include <eshkol/backend/blas_backend.h>
#include "jit_parallel_init.h"

#include <llvm/ExecutionEngine/Orc/LLJIT.h>
#include <llvm/ExecutionEngine/Orc/Core.h>
#include <llvm/Support/raw_ostream.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>

using namespace llvm;
using namespace llvm::orc;

// These are defined in runtime.cpp with extern "C" linkage
extern "C" {
    void eshkol_type_error(const char* proc_name, const char* expected_type);
    void eshkol_type_error_with_value(const char* proc_name, const char* expected_type,
                                       const char* actual_type);
    void eshkol_set_error_location(const char* file, uint32_t line, uint32_t column);
    void eshkol_shape_error(const char* proc_name,
                            const int64_t* a_dims, int64_t a_ndim,
                            const int64_t* b_dims, int64_t b_ndim);
    void eshkol_ffi_pointer_arg_type_error(const char* extern_name,
                                           const char* real_symbol,
                                           int32_t arg_position,
                                           const char* declared_type,
                                           uint8_t observed_type,
                                           uint64_t observed_bits);
    int64_t eshkol_shapes_equal(const int64_t* shape_a, const int64_t* shape_b, int64_t rank);
    void eshkol_batch_matmul_f64(const double* a, const double* b, double* c,
                                  int64_t batch, int64_t M, int64_t K, int64_t N);
    int64_t eshkol_broadcast_elementwise_f64(
        int64_t op, const double* a_data, const int64_t* a_shape, int64_t a_rank,
        const double* b_data, const int64_t* b_shape, int64_t b_rank,
        double* out_data, int64_t* out_dims,
        int64_t* out_ndim, int64_t* out_total);
    int64_t eshkol_check_recursion_depth(void);
    void eshkol_decrement_recursion_depth(void);
    int64_t eshkol_utf8_strlen(const char* s);
    int64_t eshkol_utf8_byte_offset(const char* s, int64_t index);
    int32_t eshkol_utf8_copy_bang(char* to, int64_t at, const char* from,
                                  int64_t start, int32_t has_end, int64_t end);
    int64_t eshkol_string_byte_length(const char* s);
    int64_t eshkol_utf8_ref(const char* s, int64_t k);
    void* eshkol_runtime_string_to_list(void* arena, const char* s);
    char* eshkol_utf8_substring(const char* s, int64_t start, int64_t end, void* arena);
    int32_t eshkol_utf8_is_valid(const uint8_t* bytes, int64_t len);
    int64_t eshkol_unwrap_list_index(const eshkol_tagged_value_t* tv);
    int64_t eshkol_tensor_linear_from_index_arg(const eshkol_tagged_value_t* tv,
                                                const int64_t* dims, int64_t ndim);
    int64_t eshkol_tensor_slice_offset_from_index_arg(const eshkol_tagged_value_t* tv,
                                                     const int64_t* dims, int64_t ndim);
    int64_t eshkol_tensor_index_arg_count(const eshkol_tagged_value_t* tv);
    int64_t eshkol_vref_unwrap_index(const eshkol_tagged_value_t* vec_tv,
                                     const eshkol_tagged_value_t* idx_tv);
    void eshkol_tensor_rect_fill(const eshkol_tagged_value_t* t_tv,
                                 int64_t row0, int64_t col0,
                                 int64_t row1, int64_t col1,
                                 const double* channels, int64_t num_channels);
    void eshkol_tensor_disk_fill(const eshkol_tagged_value_t* t_tv,
                                 int64_t cy, int64_t cx, int64_t radius,
                                 const double* channels, int64_t num_channels);
    void* eshkol_repl_forward_ref_stub_addr(void);
    int64_t eshkol_repl_variadic_fixed_params(const char* name);
#ifdef _WIN32
    double drand48(void);
#ifndef __MINGW32__
    int clock_gettime(int clock_id, void* ts_raw);
#endif
#endif
}

// ===== PARALLEL EXECUTION RUNTIME (parallel_codegen.cpp) =====
// eshkol_tagged_value_t and arena_t are already declared via eshkol.h included above
extern "C" {
    void eshkol_parallel_map(eshkol_tagged_value_t fn,
                              eshkol_tagged_value_t list,
                              arena_t* arena,
                              eshkol_tagged_value_t* out_result);
    void eshkol_parallel_fold(eshkol_tagged_value_t fn,
                               eshkol_tagged_value_t init,
                               eshkol_tagged_value_t list,
                               arena_t* arena,
                               eshkol_tagged_value_t* out_result);
    void eshkol_parallel_filter(eshkol_tagged_value_t pred,
                                 eshkol_tagged_value_t list,
                                 arena_t* arena,
                                 eshkol_tagged_value_t* out_result);
    void eshkol_parallel_for_each(eshkol_tagged_value_t fn,
                                   eshkol_tagged_value_t list,
                                   arena_t* arena);
    int64_t eshkol_thread_pool_num_threads(void);
    void eshkol_thread_pool_print_stats(void);

    // Worker registration function (called by LLVM-generated module initializer)
    void __eshkol_register_parallel_workers(void* map_worker, void* fold_worker,
                                            void* filter_worker, void* unary_dispatcher,
                                            void* binary_dispatcher);
    bool eshkol_parallel_workers_registered(void);

#if !defined(_WIN32)
#if defined(__APPLE__)
#define ESHKOL_OPTIONAL_AGENT_FFI __attribute__((weak_import))
#else
#define ESHKOL_OPTIONAL_AGENT_FFI __attribute__((weak))
#endif

    int eshkol_term_init(void) ESHKOL_OPTIONAL_AGENT_FFI;
    void eshkol_term_shutdown(void) ESHKOL_OPTIONAL_AGENT_FFI;
    void eshkol_term_raw_mode(void) ESHKOL_OPTIONAL_AGENT_FFI;
    void eshkol_term_cooked_mode(void) ESHKOL_OPTIONAL_AGENT_FFI;
    int eshkol_term_width(void) ESHKOL_OPTIONAL_AGENT_FFI;
    int eshkol_term_height(void) ESHKOL_OPTIONAL_AGENT_FFI;
    int eshkol_term_resized(void) ESHKOL_OPTIONAL_AGENT_FFI;
    int eshkol_term_read_key(void) ESHKOL_OPTIONAL_AGENT_FFI;
    int eshkol_term_read_key_timeout(int timeout_ms) ESHKOL_OPTIONAL_AGENT_FFI;
    void eshkol_term_clear(void) ESHKOL_OPTIONAL_AGENT_FFI;
    void eshkol_term_move_to(int row, int col) ESHKOL_OPTIONAL_AGENT_FFI;
    int eshkol_term_cursor_row(void) ESHKOL_OPTIONAL_AGENT_FFI;
    int eshkol_term_cursor_col(void) ESHKOL_OPTIONAL_AGENT_FFI;
    void eshkol_term_show_cursor(void) ESHKOL_OPTIONAL_AGENT_FFI;
    void eshkol_term_hide_cursor(void) ESHKOL_OPTIONAL_AGENT_FFI;
    void eshkol_term_write(const char* str) ESHKOL_OPTIONAL_AGENT_FFI;
    void eshkol_term_flush(void) ESHKOL_OPTIONAL_AGENT_FFI;
    void eshkol_term_set_title(const char* title) ESHKOL_OPTIONAL_AGENT_FFI;

    int eshkol_hmac_sha256(const char* key, size_t key_len, const char* data,
                           size_t data_len, char* out_hex, size_t out_size)
        ESHKOL_OPTIONAL_AGENT_FFI;
    int eshkol_sha256(const char* data, size_t data_len, char* out_hex,
                      size_t out_size) ESHKOL_OPTIONAL_AGENT_FFI;
    int eshkol_random_bytes(char* buf, size_t len) ESHKOL_OPTIONAL_AGENT_FFI;
    int eshkol_random_hex(char* buf, size_t hex_len) ESHKOL_OPTIONAL_AGENT_FFI;

    int64_t eshkol_regex_compile(const char* pattern, int flags)
        ESHKOL_OPTIONAL_AGENT_FFI;
    int eshkol_regex_match(int64_t handle, const char* subject, char* out,
                           size_t out_size) ESHKOL_OPTIONAL_AGENT_FFI;
    int eshkol_regex_match_all(int64_t handle, const char* subject, char* out,
                               size_t out_size, int include_groups)
        ESHKOL_OPTIONAL_AGENT_FFI;
    int eshkol_regex_replace(int64_t handle, const char* subject,
                             const char* replacement, char* out,
                             size_t out_size) ESHKOL_OPTIONAL_AGENT_FFI;
    void eshkol_regex_free(int64_t handle) ESHKOL_OPTIONAL_AGENT_FFI;
    int eshkol_regex_match_groups(int64_t handle, const char* subject,
                                  char* out, size_t out_size)
        ESHKOL_OPTIONAL_AGENT_FFI;
    int eshkol_regex_match_groups_count(int64_t handle, const char* subject)
        ESHKOL_OPTIONAL_AGENT_FFI;
    int eshkol_regex_named_group_number(int64_t handle, const char* name)
        ESHKOL_OPTIONAL_AGENT_FFI;

    int64_t eshkol_sqlite_open(const char* path) ESHKOL_OPTIONAL_AGENT_FFI;
    void eshkol_sqlite_close(int64_t handle) ESHKOL_OPTIONAL_AGENT_FFI;
    int eshkol_sqlite_exec(int64_t handle, const char* sql)
        ESHKOL_OPTIONAL_AGENT_FFI;
    int64_t eshkol_sqlite_prepare(int64_t db_handle, const char* sql)
        ESHKOL_OPTIONAL_AGENT_FFI;
    int eshkol_sqlite_step(int64_t stmt_handle) ESHKOL_OPTIONAL_AGENT_FFI;
    int eshkol_sqlite_reset(int64_t stmt_handle) ESHKOL_OPTIONAL_AGENT_FFI;
    void eshkol_sqlite_finalize(int64_t stmt_handle) ESHKOL_OPTIONAL_AGENT_FFI;
    int eshkol_sqlite_bind_text(int64_t stmt_handle, int index,
                                const char* text) ESHKOL_OPTIONAL_AGENT_FFI;
    int eshkol_sqlite_bind_int(int64_t stmt_handle, int index, int64_t value)
        ESHKOL_OPTIONAL_AGENT_FFI;
    int eshkol_sqlite_bind_double(int64_t stmt_handle, int index, double value)
        ESHKOL_OPTIONAL_AGENT_FFI;
    int eshkol_sqlite_bind_null(int64_t stmt_handle, int index)
        ESHKOL_OPTIONAL_AGENT_FFI;
    int eshkol_sqlite_column_text(int64_t stmt_handle, int index, char* out,
                                  int64_t out_size) ESHKOL_OPTIONAL_AGENT_FFI;
    int64_t eshkol_sqlite_column_int(int64_t stmt_handle, int index)
        ESHKOL_OPTIONAL_AGENT_FFI;
    double eshkol_sqlite_column_double(int64_t stmt_handle, int index)
        ESHKOL_OPTIONAL_AGENT_FFI;
    int eshkol_sqlite_column_count(int64_t stmt_handle)
        ESHKOL_OPTIONAL_AGENT_FFI;
    int eshkol_sqlite_column_name(int64_t stmt_handle, int index, char* out,
                                  int64_t out_size) ESHKOL_OPTIONAL_AGENT_FFI;
    int eshkol_sqlite_column_type(int64_t stmt_handle, int index)
        ESHKOL_OPTIONAL_AGENT_FFI;
    int eshkol_sqlite_last_error(int64_t db_handle, char* out,
                                 size_t out_size) ESHKOL_OPTIONAL_AGENT_FFI;
    int64_t eshkol_sqlite_last_insert_rowid(int64_t db_handle)
        ESHKOL_OPTIONAL_AGENT_FFI;
    int eshkol_sqlite_changes(int64_t db_handle) ESHKOL_OPTIONAL_AGENT_FFI;

    // Moonlab quantum state-vector core (agent.quantum, Stage S1). Weak like
    // the rest of this table: only defined when the build was configured
    // with -DESHKOL_QUANTUM_ENABLED=ON and Moonlab linked successfully
    // (see CMakeLists.txt's Agent FFI block and
    // docs/design/MOONLAB_INTEGRATION.md). Symbol names verified against
    // lib/agent/c/agent_quantum.c.
    int64_t eshkol_quantum_state_create(int32_t num_qubits) ESHKOL_OPTIONAL_AGENT_FFI;
    void eshkol_quantum_state_destroy(int64_t handle) ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t eshkol_quantum_num_qubits(int64_t handle) ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t eshkol_quantum_gate_hadamard(int64_t handle, int32_t qubit)
        ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t eshkol_quantum_gate_pauli_x(int64_t handle, int32_t qubit)
        ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t eshkol_quantum_gate_pauli_y(int64_t handle, int32_t qubit)
        ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t eshkol_quantum_gate_pauli_z(int64_t handle, int32_t qubit)
        ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t eshkol_quantum_gate_cnot(int64_t handle, int32_t control, int32_t target)
        ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t eshkol_quantum_gate_rx(int64_t handle, int32_t qubit, double theta)
        ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t eshkol_quantum_gate_ry(int64_t handle, int32_t qubit, double theta)
        ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t eshkol_quantum_gate_rz(int64_t handle, int32_t qubit, double theta)
        ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t eshkol_quantum_measure(int64_t handle, int32_t qubit)
        ESHKOL_OPTIONAL_AGENT_FFI;
    double eshkol_quantum_expectation_z(int64_t handle, int32_t qubit)
        ESHKOL_OPTIONAL_AGENT_FFI;
    double eshkol_quantum_bell_chsh(int32_t num_trials) ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t eshkol_quantum_last_error(char* buf, int64_t buf_size)
        ESHKOL_OPTIONAL_AGENT_FFI;

    // Moonlab VQE (agent.quantum, Stage S2).  The C shim owns all Moonlab
    // structs behind integer handles; see lib/agent/c/agent_quantum.c.
    int64_t eshkol_vqe_make_h2_hamiltonian(double bond_distance)
        ESHKOL_OPTIONAL_AGENT_FFI;
    int64_t eshkol_vqe_make_lih_hamiltonian(double bond_distance)
        ESHKOL_OPTIONAL_AGENT_FFI;
    int64_t eshkol_vqe_make_h2o_hamiltonian(void) ESHKOL_OPTIONAL_AGENT_FFI;
    void eshkol_vqe_hamiltonian_destroy(int64_t handle) ESHKOL_OPTIONAL_AGENT_FFI;
    double eshkol_vqe_hamiltonian_exact_ground_energy(int64_t handle)
        ESHKOL_OPTIONAL_AGENT_FFI;
    double eshkol_vqe_optimize(int64_t handle, int32_t iterations)
        ESHKOL_OPTIONAL_AGENT_FFI;
    double eshkol_vqe_energy_from_tagged(int64_t handle, const void* params)
        ESHKOL_OPTIONAL_AGENT_FFI;
    int64_t eshkol_qexpect_create(int32_t num_qubits) ESHKOL_OPTIONAL_AGENT_FFI;
    void eshkol_qexpect_destroy(int64_t handle) ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t eshkol_qexpect_add_gate(int64_t handle, int32_t kind, int32_t q0, int32_t q1,
                                    int32_t param, double coef) ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t eshkol_qexpect_add_term(int64_t handle, double coef, const char* paulis)
        ESHKOL_OPTIONAL_AGENT_FFI;
    int64_t eshkol_qexpect_parameter_count(int64_t handle) ESHKOL_OPTIONAL_AGENT_FFI;
    void* eshkol_vqe_ad_prepare(int64_t handle, const void* params)
        ESHKOL_OPTIONAL_AGENT_FFI;
    double eshkol_vqe_ad_prepared_energy(const void* prepared)
        ESHKOL_OPTIONAL_AGENT_FFI;
    void* eshkol_vqe_ad_prepared_inputs(void* prepared)
        ESHKOL_OPTIONAL_AGENT_FFI;
    int64_t eshkol_vqe_ad_prepared_input_count(const void* prepared)
        ESHKOL_OPTIONAL_AGENT_FFI;
    void* eshkol_vqe_ad_prepared_vjp(void* prepared)
        ESHKOL_OPTIONAL_AGENT_FFI;
    int64_t eshkol_vqe_gradient_context_create(int64_t handle)
        ESHKOL_OPTIONAL_AGENT_FFI;
    void eshkol_vqe_gradient_context_destroy(int64_t handle)
        ESHKOL_OPTIONAL_AGENT_FFI;
    int64_t eshkol_vqe_gradient_parameter_count(int64_t handle)
        ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t eshkol_vqe_gradient_set_parameter(int64_t handle, int32_t index,
                                               double value) ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t eshkol_vqe_gradient_compute(int64_t handle) ESHKOL_OPTIONAL_AGENT_FFI;
    double eshkol_vqe_gradient_get(int64_t handle, int32_t index)
        ESHKOL_OPTIONAL_AGENT_FFI;

    // Moonlab ML-KEM (agent.pqc, Stage S4).  Bytevectors are passed as their
    // arena payload pointers; agent_pqc.c validates their subtype and exact
    // FIPS 203 length before calling Moonlab.
    int32_t eshkol_mlkem_keygen(int32_t level, void* public_key,
                                void* secret_key) ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t eshkol_mlkem_encaps(int32_t level, void* ciphertext,
                                void* shared_secret,
                                const void* public_key) ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t eshkol_mlkem_decaps(int32_t level, void* shared_secret,
                                const void* ciphertext,
                                const void* secret_key) ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t eshkol_mlkem_last_error(char* buf, int64_t buf_size)
        ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t eshkol_mlkem_nist_kat(int32_t level) ESHKOL_OPTIONAL_AGENT_FFI;

    void* qllm_process_spawn(const char* command, const char* cwd_arg,
                             const char* env_arg, int64_t flags)
        ESHKOL_OPTIONAL_AGENT_FFI;
    void* qllm_process_spawn_shell(const char* command, const char* cwd_arg,
                                   int64_t flags)
        ESHKOL_OPTIONAL_AGENT_FFI;
    void* qllm_process_spawn_argv(const char* tab_packed_argv,
                                  const char* cwd_arg)
        ESHKOL_OPTIONAL_AGENT_FFI;
    void* qllm_process_spawn_argv_flags(const char* tab_packed_argv,
                                        const char* cwd_arg, int64_t flags)
        ESHKOL_OPTIONAL_AGENT_FFI;
    int64_t qllm_process_write_stdin(void* proc, const char* data, int64_t len)
        ESHKOL_OPTIONAL_AGENT_FFI;
    void qllm_process_close_stdin(void* proc) ESHKOL_OPTIONAL_AGENT_FFI;
    int64_t qllm_process_read_stdout(void* proc, char* buf, int64_t buf_size)
        ESHKOL_OPTIONAL_AGENT_FFI;
    int64_t qllm_process_read_stderr(void* proc, char* buf, int64_t buf_size)
        ESHKOL_OPTIONAL_AGENT_FFI;
    char* qllm_process_read_all_stdout(void* proc, int64_t max_size,
                                       int64_t* out_len)
        ESHKOL_OPTIONAL_AGENT_FFI;
    char* qllm_process_read_all_stderr(void* proc, int64_t max_size,
                                       int64_t* out_len)
        ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t qllm_process_wait(void* proc, int32_t timeout_ms)
        ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t qllm_process_running(void* proc) ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t qllm_process_exit_code(void* proc) ESHKOL_OPTIONAL_AGENT_FFI;
    void qllm_process_kill(void* proc, int32_t signal) ESHKOL_OPTIONAL_AGENT_FFI;
    void qllm_process_destroy(void* proc) ESHKOL_OPTIONAL_AGENT_FFI;
    void qllm_process_free_buffer(char* buf) ESHKOL_OPTIONAL_AGENT_FFI;

    int64_t eshkol_process_stream_open(int64_t, const char*, const char*, const char*) ESHKOL_OPTIONAL_AGENT_FFI;
    int64_t eshkol_process_stream_read_bytevector(int64_t, int32_t, void*, int64_t, int64_t) ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t eshkol_process_stream_poll(int64_t, int32_t) ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t eshkol_process_stream_exit_code(int64_t) ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t eshkol_process_stream_cancel(int64_t, int32_t) ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t eshkol_process_stream_close(int64_t, int32_t, int32_t) ESHKOL_OPTIONAL_AGENT_FFI;
    int64_t eshkol_process_cleanup_next(int64_t) ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t eshkol_process_cleanup_status(int64_t) ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t eshkol_process_cleanup_drain(int64_t, int32_t) ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t eshkol_process_cleanup_consume(int64_t) ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t eshkol_process_stream_runtime_shutdown(void) ESHKOL_OPTIONAL_AGENT_FFI;

    /* Optional Unix-domain stream socket bridge, implemented by the native
     * agent FFI socket and bytevector bindings. */
    int64_t eshkol_unix_stream_socket_listen(int64_t, const char*) ESHKOL_OPTIONAL_AGENT_FFI;
    int64_t eshkol_unix_stream_socket_accept(int64_t, int32_t) ESHKOL_OPTIONAL_AGENT_FFI;
    int64_t eshkol_unix_stream_socket_connect_begin(int64_t, const char*, int32_t) ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t eshkol_unix_stream_socket_connect_finish(int64_t) ESHKOL_OPTIONAL_AGENT_FFI;
    int64_t eshkol_unix_stream_socket_read_bytevector(int64_t, void*, int64_t, int64_t) ESHKOL_OPTIONAL_AGENT_FFI;
    int64_t eshkol_unix_stream_socket_write_bytevector(int64_t, void*, int64_t, int64_t) ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t eshkol_unix_stream_socket_poll(int64_t, int32_t, int32_t) ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t eshkol_unix_stream_socket_cancel(int64_t) ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t eshkol_unix_stream_socket_close(int64_t) ESHKOL_OPTIONAL_AGENT_FFI;
    int64_t eshkol_unix_stream_socket_close_request(int64_t) ESHKOL_OPTIONAL_AGENT_FFI;
    int64_t eshkol_unix_stream_socket_cleanup_result_packed(int64_t) ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t eshkol_unix_stream_socket_cleanup_retry(int64_t) ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t eshkol_unix_stream_socket_cleanup_release(int64_t) ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t eshkol_unix_stream_socket_cleanup_detach(int64_t) ESHKOL_OPTIONAL_AGENT_FFI;
    int64_t eshkol_unix_stream_socket_cleanup_ticket(int64_t) ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t eshkol_unix_stream_socket_last_os_error(void) ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t eshkol_unix_stream_socket_last_path_error(void) ESHKOL_OPTIONAL_AGENT_FFI;

    void* qllm_ffi_linear_create(int64_t in_dim, int64_t out_dim)
        ESHKOL_OPTIONAL_AGENT_FFI;
    void qllm_ffi_linear_destroy(void* handle) ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t qllm_ffi_linear_set_weight(void* handle, int64_t out, int64_t in,
                                       double value) ESHKOL_OPTIONAL_AGENT_FFI;
    double qllm_ffi_linear_get_weight(void* handle, int64_t out, int64_t in)
        ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t qllm_ffi_linear_set_input(void* handle, int64_t in, double value)
        ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t qllm_ffi_linear_set_target(void* handle, int64_t out, double value)
        ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t qllm_ffi_linear_forward(void* handle) ESHKOL_OPTIONAL_AGENT_FFI;
    double qllm_ffi_linear_pred(void* handle, int64_t out) ESHKOL_OPTIONAL_AGENT_FFI;
    double qllm_ffi_linear_loss(void* handle) ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t qllm_ffi_linear_backward(void* handle) ESHKOL_OPTIONAL_AGENT_FFI;
    double qllm_ffi_linear_grad(void* handle, int64_t out, int64_t in)
        ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t qllm_ffi_linear_sgd_step(void* handle, double lr)
        ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t qllm_ffi_linear_train_step(void* handle, double lr)
        ESHKOL_OPTIONAL_AGENT_FFI;

    int64_t eshkol_http_server_create(int32_t port) ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t eshkol_http_server_port(int64_t handle) ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t eshkol_http_server_accept(int64_t handle, char* buf, int32_t buf_size,
                                       int32_t timeout_ms) ESHKOL_OPTIONAL_AGENT_FFI;
    void eshkol_http_server_respond(int64_t handle, int32_t status,
                                     const char* content_type, const char* body)
        ESHKOL_OPTIONAL_AGENT_FFI;
    void eshkol_http_server_close(int64_t handle) ESHKOL_OPTIONAL_AGENT_FFI;
    struct HttpSseStream;
    HttpSseStream* eshkol_http_sse_scope_begin(int64_t, int64_t, int64_t)
        ESHKOL_OPTIONAL_AGENT_FFI;
    int64_t eshkol_http_sse_scope_id(const HttpSseStream*) ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t eshkol_http_sse_scope_close(HttpSseStream*) ESHKOL_OPTIONAL_AGENT_FFI;
    int64_t eshkol_http_sse_scope_cleanup_ticket(int64_t) ESHKOL_OPTIONAL_AGENT_FFI;
    int eshkol_http_sse_stream_send(HttpSseStream*, const char*, const char*, const char*)
        ESHKOL_OPTIONAL_AGENT_FFI;
    int eshkol_http_sse_stream_send_bytes(HttpSseStream*, const char*, int64_t,
                                         const char*, int64_t, const char*, int64_t)
        ESHKOL_OPTIONAL_AGENT_FFI;
    int eshkol_http_sse_stream_finish(HttpSseStream*) ESHKOL_OPTIONAL_AGENT_FFI;
    int eshkol_http_sse_stream_progress(HttpSseStream*) ESHKOL_OPTIONAL_AGENT_FFI;
    int64_t eshkol_http_sse_stream_deadline(const HttpSseStream*) ESHKOL_OPTIONAL_AGENT_FFI;
    int64_t eshkol_unix_socket_connect(const char* path) ESHKOL_OPTIONAL_AGENT_FFI;
    int64_t eshkol_ws_wrap_fd(int32_t fd) ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t eshkol_ws_send_text(int64_t handle, const char* data, int32_t len)
        ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t eshkol_ws_send_binary(int64_t handle, const char* data, int32_t len)
        ESHKOL_OPTIONAL_AGENT_FFI;
    int32_t eshkol_ws_receive(int64_t handle, char* buf, int32_t buf_size,
                               int32_t* frame_type, int32_t timeout_ms)
        ESHKOL_OPTIONAL_AGENT_FFI;
    void eshkol_ws_close(int64_t handle) ESHKOL_OPTIONAL_AGENT_FFI;

    // ── Bulk agent FFI symbols (compression, concurrency, kb-io, platform,
    // poll, signal, tensor-io, treesitter, watch, yoga).  Declared with
    // void* / void(void) signatures because the JIT only needs the address
    // — actual call types come from each user `(extern …)` declaration.
    // We use opaque `void` parameters so the linker pulls the symbol from
    // libeshkol-agent-ffi.a without dragging in C++ type cruft here.
    #define ESHKOL_AGENT_FFI_SYMBOL(name) void name() ESHKOL_OPTIONAL_AGENT_FFI;
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_compression_available)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_deflate)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_inflate_data)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_gzip)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_gunzip)

    // (agent_concurrency.c — intentionally omitted; collides with core.threads.)

    ESHKOL_AGENT_FFI_SYMBOL(eshkol_kb_save_json)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_kb_load_json)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_kb_fact_count)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_kb_fact_clear)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_kb_fact_add)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_kb_fact_get_field)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_kb_fact_get_value)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_kb_fact_has_value)

    ESHKOL_AGENT_FFI_SYMBOL(eshkol_mkdir_recursive)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_rmdir_recursive)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_directory_walk)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_file_copy)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_file_chmod)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_file_stat_fields)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_file_stat_fields_v2)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_file_lock)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_file_unlock)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_file_mmap)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_file_munmap)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_mmap_read)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_mmap_length)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_symlink_create)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_symlink_read)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_realpath_resolve)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_glob_match)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_glob_expand)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_temp_directory)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_mkstemp_path)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_mkdtemp_path)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_executable_exists)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_executable_path)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_home_directory)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_hostname)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_username)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_os_type)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_os_arch)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_getpid_val)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_process_pid)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_process_stdout_fd)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_process_stderr_fd)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_process_kill_tree)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_current_time_ms)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_monotonic_time_ms)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_sleep_ms)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_format_iso8601)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_parse_iso8601)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_format_relative)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_local_timezone_offset)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_uuid_v4)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_base64url_encode)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_base64url_decode)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_constant_time_equal)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_sha256_file)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_shell_quote)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_shell_split)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_string_display_width)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_string_truncate_display)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_eprint)

    ESHKOL_AGENT_FFI_SYMBOL(eshkol_poll)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_poll_read)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_fd_set_nonblocking)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_fd_set_blocking)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_fd_read_available)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_fd_write_available)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_make_pipe)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_line_reader_create)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_line_reader_close)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_line_reader_next)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_line_reader_eof)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_line_reader_buffered)

    ESHKOL_AGENT_FFI_SYMBOL(eshkol_signal_handler_install)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_signal_handler_reset)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_signal_ignore)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_signal_check)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_signal_total_count)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_atexit_init)

    ESHKOL_AGENT_FFI_SYMBOL(eshkol_tensor_save)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_tensor_load)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_tensor_file_info)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_tensor_free_loaded)

    ESHKOL_AGENT_FFI_SYMBOL(eshkol_ts_available)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_ts_parser_new)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_ts_parser_free)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_ts_parse)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_ts_tree_root)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_ts_tree_sexp)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_ts_tree_free)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_ts_node_text)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_ts_node_children)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_ts_query_new)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_ts_query_free)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_ts_query_matches)

    ESHKOL_AGENT_FFI_SYMBOL(eshkol_watch_start)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_watch_stop)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_watch_poll)

    ESHKOL_AGENT_FFI_SYMBOL(eshkol_yoga_available)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_yoga_node_create)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_yoga_node_free)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_yoga_node_set_int)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_yoga_node_set_float)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_yoga_node_add_child)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_yoga_node_calculate)
    ESHKOL_AGENT_FFI_SYMBOL(eshkol_yoga_node_get_computed)

    #undef ESHKOL_AGENT_FFI_SYMBOL

#undef ESHKOL_OPTIONAL_AGENT_FFI
#endif
}

namespace eshkol {

/**
 * @brief Manually registers every eshkol-static runtime function/global the JIT needs, since dlsym-based discovery is unreliable on some platforms.
 *
 * Builds an orc::SymbolMap of process-local addresses (arena allocation,
 * exception handling, platform runtime exports, optional agent-FFI hooks,
 * type-error reporting, automatic differentiation, closure/tensor/hash-table/
 * region/ref-counted memory management, BLAS acceleration, bignum/rational
 * numerics, global data symbols, and the parallel-execution runtime) using
 * the ADD_SYMBOL / ADD_DATA_SYMBOL / ADD_TLS_SYMBOL helper macros, then
 * defines them all in the JIT's main JITDylib via orc::absoluteSymbols().
 * This is required because macOS does not export symbols from statically
 * linked libraries through the normal dynamic-library search path, so
 * DynamicLibrarySearchGenerator alone cannot resolve them. Exits the process
 * if defining the symbols in the dylib fails.
 */
void ReplJITContext::registerRuntimeSymbols() {
    // Build a symbol map with addresses of runtime functions
    // These are all from eshkol-static which is statically linked
    orc::SymbolMap symbols;
    auto& ES = jit_->getExecutionSession();
    auto& DL = jit_->getDataLayout();

    // Helper macro to add a callable symbol
    #define ADD_SYMBOL(name) \
        symbols[ES.intern(#name)] = { \
            orc::ExecutorAddr::fromPtr((void*)&name), \
            JITSymbolFlags::Callable | JITSymbolFlags::Exported \
        }

#if !defined(_WIN32)
    #define ADD_OPTIONAL_AGENT_FFI_SYMBOL(name) \
        do { \
            if (reinterpret_cast<void*>(&name) != nullptr) { \
                symbols[ES.intern(#name)] = { \
                    orc::ExecutorAddr::fromPtr((void*)&name), \
                    JITSymbolFlags::Callable | JITSymbolFlags::Exported \
                }; \
            } \
        } while (0)
#endif

    // Helper macro to add a data symbol (global variable)
    // NOTE: Regular (non-TLS) globals are found by DynamicLibrarySearchGenerator via dlsym,
    // so the unmangled ES.intern name works (the generator handles the mangling internally).
    #define ADD_DATA_SYMBOL(name) \
        symbols[ES.intern(#name)] = { \
            orc::ExecutorAddr::fromPtr((void*)&name), \
            JITSymbolFlags::Exported \
        }

    // Helper macro for thread_local data symbols.
    // DynamicLibrarySearchGenerator cannot find TLS symbols via dlsym, so we MUST register
    // them here with the MANGLED name (MangleAndInterner adds the platform prefix, e.g. '_'
    // on macOS, so @__foo in IR → "_" + "__foo" = "___foo" which matches the JIT lookup).
    orc::MangleAndInterner Mangle(ES, DL);
    #define ADD_TLS_SYMBOL(name) \
        symbols[Mangle(#name)] = { \
            orc::ExecutorAddr::fromPtr((void*)&name), \
            JITSymbolFlags::Exported \
        }

    // ===== ARENA MEMORY MANAGEMENT =====
    ADD_SYMBOL(arena_create);
    ADD_SYMBOL(arena_destroy);
    ADD_SYMBOL(arena_allocate);
    ADD_SYMBOL(arena_allocate_aligned);
    ADD_SYMBOL(arena_allocate_zeroed);
    ADD_SYMBOL(arena_push_scope);
    ADD_SYMBOL(arena_pop_scope);
    ADD_SYMBOL(arena_commit_scope);
    ADD_SYMBOL(eshkol_arena_iter_scope_end);
    // ESH-0214e nursery lowering emits both helpers.  Static Windows hosts do
    // not make them discoverable through the process symbol generator, so keep
    // this explicit resolver closure in lockstep with the code generator.
    ADD_SYMBOL(region_escape_tagged_value_into);
    ADD_SYMBOL(eshkol_region_resolve_payload);
    ADD_SYMBOL(eshkol_iter_nursery_recycle);
    ADD_SYMBOL(arena_reset);
    ADD_SYMBOL(arena_get_used_memory);
    ADD_SYMBOL(arena_get_total_memory);
    ADD_SYMBOL(arena_get_block_count);

    // Header-aware allocation (for consolidated HEAP_PTR/CALLABLE types)
    ADD_SYMBOL(arena_allocate_with_header);
    ADD_SYMBOL(arena_allocate_with_header_zeroed);
    ADD_SYMBOL(arena_allocate_multi_value);

    // Cons cell allocation
    ADD_SYMBOL(arena_allocate_cons_cell);
    ADD_SYMBOL(arena_allocate_tagged_cons_cell);
    ADD_SYMBOL(arena_allocate_tagged_cons_batch);
    ADD_SYMBOL(arena_allocate_cons_with_header);
    ADD_SYMBOL(eshkol_build_quoted_datum_sret);

    // String allocation
    ADD_SYMBOL(arena_allocate_string_with_header);

    // Vector allocation
    ADD_SYMBOL(arena_allocate_vector_with_header);

    // Tagged cons cell accessors
    ADD_SYMBOL(arena_tagged_cons_get_int64);
    ADD_SYMBOL(arena_tagged_cons_get_double);
    ADD_SYMBOL(arena_tagged_cons_get_ptr);
    ADD_SYMBOL(arena_tagged_cons_set_int64);
    ADD_SYMBOL(arena_tagged_cons_set_double);
    ADD_SYMBOL(arena_tagged_cons_set_ptr);
    ADD_SYMBOL(arena_tagged_cons_set_null);
    ADD_SYMBOL(arena_tagged_cons_get_type);
    ADD_SYMBOL(arena_tagged_cons_get_flags);
    ADD_SYMBOL(arena_tagged_cons_is_type);
    ADD_SYMBOL(arena_tagged_cons_set_tagged_value);
    ADD_SYMBOL(arena_tagged_cons_get_tagged_value);

    // Tagged cons constructors
    ADD_SYMBOL(arena_create_int64_cons);
    ADD_SYMBOL(arena_create_mixed_cons);

    // Deep equality
    ADD_SYMBOL(eshkol_deep_equal);
    ADD_SYMBOL(eshkol_format_double);
    ADD_SYMBOL(eshkol_fprint_double);
    ADD_SYMBOL(eshkol_display_value);
    ADD_SYMBOL(eshkol_lambda_registry_init);
    ADD_SYMBOL(eshkol_lambda_registry_destroy);
    ADD_SYMBOL(eshkol_lambda_registry_add);
    ADD_SYMBOL(eshkol_lambda_registry_lookup);
    ADD_SYMBOL(eshkol_init_stack_size);
    ADD_SYMBOL(eshkol_intern_symbol_lookup);
    ADD_SYMBOL(eshkol_runtime_current_output_fp);
    ADD_SYMBOL(eshkol_runtime_current_input_fp);
    ADD_SYMBOL(eshkol_runtime_current_error_fp);
    ADD_SYMBOL(eshkol_runtime_set_current_output_fp);
    ADD_SYMBOL(eshkol_runtime_set_current_input_fp);
    ADD_SYMBOL(eshkol_runtime_set_current_error_fp);
    ADD_SYMBOL(eshkol_language_coverage_exec_op);
    ADD_SYMBOL(eshkol_language_coverage_exec_call);
    ADD_SYMBOL(eshkol_language_coverage_flush);
    ADD_SYMBOL(eshkol_check_forward_ref);
    ADD_SYMBOL(eshkol_repl_forward_ref_stub_addr);
    ADD_SYMBOL(eshkol_repl_variadic_fixed_params);
    ADD_SYMBOL(eshkol_raise_not_pair);
    ADD_DATA_SYMBOL(g_lambda_registry);

    // ===== EXCEPTION HANDLING =====
    ADD_SYMBOL(eshkol_raise);
    ADD_SYMBOL(eshkol_raise_secondary_exception);
    ADD_SYMBOL(eshkol_make_exception);
    ADD_SYMBOL(eshkol_make_exception_with_header);
    ADD_SYMBOL(eshkol_value_has_type_tag);
    ADD_SYMBOL(eshkol_push_exception_handler);
    ADD_SYMBOL(eshkol_raise_allocation_failure);
    ADD_SYMBOL(eshkol_pop_exception_handler);
    ADD_SYMBOL(eshkol_exception_handler_depth);          // SW-58
    ADD_SYMBOL(eshkol_exception_handlers_unwind_to);     // SW-58
    ADD_SYMBOL(eshkol_guard_replay_snapshot);            // SW-58
    ADD_SYMBOL(eshkol_guard_replay_restore);             // SW-58
    ADD_SYMBOL(eshkol_exception_type_matches);
    ADD_SYMBOL(eshkol_unwind_dynamic_wind);
    ADD_SYMBOL(eshkol_reroot_dynamic_wind);
    ADD_SYMBOL(eshkol_continuation_capture_stack);
    ADD_SYMBOL(eshkol_continuation_resume);
    ADD_SYMBOL(eshkol_set_stack_base_hook);
    ADD_SYMBOL(get_global_arena_shared);
    ADD_SYMBOL(eshkol_check_recursion_depth);
    ADD_SYMBOL(eshkol_decrement_recursion_depth);
    // ESH-0101: emitted at the entry of every user function body, so `-r`
    // fails to link any program at all if the JIT cannot resolve it.
    ADD_SYMBOL(eshkol_stack_guard_check);
    // SW-10: emitted on every tail-call loop back-edge, so the JIT must be able
    // to resolve it or `-r` fails to link any program containing a TCO loop.
    ADD_SYMBOL(eshkol_limit_poll_interrupt);
    ADD_SYMBOL(eshkol_enforce_tensor_elements);
    ADD_DATA_SYMBOL(g_current_exception);
    ADD_DATA_SYMBOL(g_exception_handler_stack);

    // ===== PLATFORM RUNTIME EXPORTS =====
    ADD_SYMBOL(eshkol_stdout_stream);
    ADD_SYMBOL(eshkol_drand48);
    ADD_SYMBOL(eshkol_lrand48);
    ADD_SYMBOL(eshkol_srand48);
#ifdef _WIN32
    ADD_SYMBOL(drand48);
    ADD_SYMBOL(clock_gettime);
#endif
    ADD_SYMBOL(eshkol_getenv);
    ADD_SYMBOL(eshkol_setenv);
    ADD_SYMBOL(eshkol_unsetenv);
    ADD_SYMBOL(eshkol_usleep);
    ADD_SYMBOL(eshkol_fopen);
    ADD_SYMBOL(eshkol_fputs);
    ADD_SYMBOL(eshkol_access);
    ADD_SYMBOL(eshkol_remove);
    ADD_SYMBOL(eshkol_rename);
    ADD_SYMBOL(eshkol_capability_runtime_clear);
    ADD_SYMBOL(eshkol_capability_runtime_host_reset);
    ADD_SYMBOL(eshkol_capability_runtime_begin_install);
    ADD_SYMBOL(eshkol_capability_runtime_end_install);
    ADD_SYMBOL(eshkol_capability_runtime_install);
    ADD_SYMBOL(eshkol_capability_runtime_allow);
    // core.curvature: the ADR-0018 signed-curvature chart (lib/core/curvature_runtime.c)
    ADD_SYMBOL(eshkol_curvature_last_error);
    ADD_SYMBOL(eshkol_curvature_convention_id);
    ADD_SYMBOL(eshkol_curvature_alpha);
    ADD_SYMBOL(eshkol_curvature_check_header);
    ADD_SYMBOL(eshkol_curvature_distance);
    ADD_SYMBOL(eshkol_curvature_sq_distance);
    ADD_SYMBOL(eshkol_curvature_conformal_factor);
    ADD_SYMBOL(eshkol_curvature_distance_jet);
    ADD_SYMBOL(eshkol_curvature_sq_distance_jet);
    ADD_SYMBOL(eshkol_curvature_sq_distance_grad);
    ADD_SYMBOL(eshkol_curvature_exp_map);
    ADD_SYMBOL(eshkol_curvature_log_map);
    ADD_SYMBOL(eshkol_curvature_transport);
    ADD_SYMBOL(eshkol_curvature_mobius_add);
    ADD_SYMBOL(eshkol_curvature_mobius_scalar);
    ADD_SYMBOL(eshkol_curvature_project);
    ADD_SYMBOL(eshkol_curvature_riemannian_grad);
    ADD_SYMBOL(eshkol_curvature_attention);
    ADD_SYMBOL(eshkol_curvature_sphere_to_chart);
    ADD_SYMBOL(eshkol_curvature_chart_to_sphere);
    ADD_SYMBOL(eshkol_curvature_migrate_point);
    ADD_SYMBOL(eshkol_curvature_migrate_tangent);
    ADD_SYMBOL(eshkol_curvature_migrate_temperature);
    ADD_SYMBOL(eshkol_keychain_size);
    ADD_SYMBOL(eshkol_keychain_get_into);
    ADD_SYMBOL(eshkol_keychain_set);
    ADD_SYMBOL(eshkol_keychain_delete);
    ADD_SYMBOL(eshkol_keychain_has);
    ADD_SYMBOL(eshkol_capability_runtime_is_active);
    ADD_SYMBOL(eshkol_capability_runtime_allows);
    ADD_SYMBOL(eshkol_capability_runtime_allows_file_mode);
    ADD_SYMBOL(eshkol_capability_runtime_file_mode_missing);
    ADD_SYMBOL(eshkol_capability_runtime_deny);
    ADD_SYMBOL(eshkol_capability_require);
    ADD_SYMBOL(eshkol_capability_enforce);
    ADD_SYMBOL(eshkol_shell_command);
    ADD_SYMBOL(eshkol_mkdir);
    ADD_SYMBOL(eshkol_rmdir);
    ADD_SYMBOL(eshkol_chdir);
    ADD_SYMBOL(eshkol_stat);
    ADD_SYMBOL(eshkol_opendir);
    symbols[ES.intern("snprintf")] = {
        orc::ExecutorAddr::fromPtr((void*)&::snprintf),
        JITSymbolFlags::Callable | JITSymbolFlags::Exported
    };

#ifdef _WIN32
    // LLVM's optimizer can fuse adjacent sin()/cos() calls in JIT-compiled
    // stdlib bitcode into a single `sincos` libcall. On UCRT `sincos` lives in
    // libucrt but is not pulled into the host exe (no host C++ code calls it),
    // so it is absent from the PE export table and GetForCurrentProcess cannot
    // find it — JIT fails with "Symbols not found: [ sincos ]". Register the
    // CRT implementation directly so the JIT resolves it.
    {
        // Provide `sincos` ourselves rather than depending on the platform CRT
        // exporting it: `sincos` is a nonstandard GNU/BSD extension that UCRT64
        // (MSYS2/clang) declares in <math.h> but MSVC / windows-arm64 does NOT
        // (`&::sincos` failed to compile there — no global `sincos`). A local
        // shim resolves the JIT's fused sin+cos libcall on every Windows
        // toolchain without relying on a nonstandard CRT symbol.
        static void (*const jit_sincos)(double, double*, double*) =
            [](double x, double* s, double* c) { *s = std::sin(x); *c = std::cos(x); };
        symbols[ES.intern("sincos")] = {
            orc::ExecutorAddr::fromPtr(reinterpret_cast<void*>(jit_sincos)),
            JITSymbolFlags::Callable | JITSymbolFlags::Exported
        };
    }
#endif

#if !defined(_WIN32) && defined(ESHKOL_AGENT_FFI_LINKED)
    // ===== OPTIONAL AGENT FFI EXPORTS =====
    // Agent FFI modules are optional at configure time and their symbols
    // are not referenced by C++ code. When linked into eshkol-run/repl,
    // register them explicitly so JIT extern declarations do not depend on
    // platform-specific executable dynamic-symbol export behavior.
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_term_init);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_term_shutdown);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_term_raw_mode);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_term_cooked_mode);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_term_width);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_term_height);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_term_resized);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_term_read_key);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_term_read_key_timeout);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_term_clear);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_term_move_to);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_term_cursor_row);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_term_cursor_col);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_term_show_cursor);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_term_hide_cursor);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_term_write);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_term_flush);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_term_set_title);

    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_hmac_sha256);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_sha256);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_random_bytes);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_random_hex);

    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_regex_compile);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_regex_match);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_regex_match_all);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_regex_replace);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_regex_free);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_regex_match_groups);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_regex_match_groups_count);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_regex_named_group_number);

    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_sqlite_open);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_sqlite_close);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_sqlite_exec);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_sqlite_prepare);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_sqlite_step);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_sqlite_reset);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_sqlite_finalize);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_sqlite_bind_text);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_sqlite_bind_int);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_sqlite_bind_double);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_sqlite_bind_null);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_sqlite_column_text);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_sqlite_column_int);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_sqlite_column_double);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_sqlite_column_count);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_sqlite_column_name);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_sqlite_column_type);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_sqlite_last_error);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_sqlite_last_insert_rowid);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_sqlite_changes);

    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_quantum_state_create);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_quantum_state_destroy);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_quantum_num_qubits);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_quantum_gate_hadamard);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_quantum_gate_pauli_x);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_quantum_gate_pauli_y);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_quantum_gate_pauli_z);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_quantum_gate_cnot);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_quantum_gate_rx);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_quantum_gate_ry);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_quantum_gate_rz);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_quantum_measure);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_quantum_expectation_z);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_quantum_bell_chsh);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_quantum_last_error);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_vqe_make_h2_hamiltonian);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_vqe_make_lih_hamiltonian);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_vqe_make_h2o_hamiltonian);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_vqe_hamiltonian_destroy);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_vqe_hamiltonian_exact_ground_energy);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_vqe_optimize);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_vqe_energy_from_tagged);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_qexpect_create);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_qexpect_destroy);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_qexpect_add_gate);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_qexpect_add_term);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_qexpect_parameter_count);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_vqe_ad_prepare);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_vqe_ad_prepared_energy);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_vqe_ad_prepared_inputs);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_vqe_ad_prepared_input_count);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_vqe_ad_prepared_vjp);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_vqe_gradient_context_create);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_vqe_gradient_context_destroy);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_vqe_gradient_parameter_count);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_vqe_gradient_set_parameter);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_vqe_gradient_compute);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_vqe_gradient_get);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_mlkem_keygen);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_mlkem_encaps);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_mlkem_decaps);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_mlkem_last_error);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_mlkem_nist_kat);

    ADD_OPTIONAL_AGENT_FFI_SYMBOL(qllm_process_spawn);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(qllm_process_spawn_shell);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(qllm_process_spawn_argv);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(qllm_process_spawn_argv_flags);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(qllm_process_write_stdin);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(qllm_process_close_stdin);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(qllm_process_read_stdout);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(qllm_process_read_stderr);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(qllm_process_read_all_stdout);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(qllm_process_read_all_stderr);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(qllm_process_wait);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(qllm_process_running);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(qllm_process_exit_code);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(qllm_process_kill);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(qllm_process_destroy);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(qllm_process_free_buffer);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_process_stream_open);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_process_stream_read_bytevector);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_process_stream_poll);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_process_stream_exit_code);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_process_stream_cancel);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_process_stream_close);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_process_cleanup_next);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_process_cleanup_status);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_process_cleanup_drain);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_process_cleanup_consume);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_process_stream_runtime_shutdown);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_unix_stream_socket_listen);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_unix_stream_socket_accept);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_unix_stream_socket_connect_begin);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_unix_stream_socket_connect_finish);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_unix_stream_socket_read_bytevector);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_unix_stream_socket_write_bytevector);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_unix_stream_socket_poll);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_unix_stream_socket_cancel);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_unix_stream_socket_close);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_unix_stream_socket_close_request);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_unix_stream_socket_cleanup_result_packed);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_unix_stream_socket_cleanup_retry);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_unix_stream_socket_cleanup_release);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_unix_stream_socket_cleanup_detach);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_unix_stream_socket_cleanup_ticket);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_unix_stream_socket_last_os_error);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_unix_stream_socket_last_path_error);

    ADD_OPTIONAL_AGENT_FFI_SYMBOL(qllm_ffi_linear_create);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(qllm_ffi_linear_destroy);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(qllm_ffi_linear_set_weight);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(qllm_ffi_linear_get_weight);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(qllm_ffi_linear_set_input);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(qllm_ffi_linear_set_target);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(qllm_ffi_linear_forward);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(qllm_ffi_linear_pred);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(qllm_ffi_linear_loss);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(qllm_ffi_linear_backward);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(qllm_ffi_linear_grad);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(qllm_ffi_linear_sgd_step);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(qllm_ffi_linear_train_step);

    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_http_server_create);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_http_server_port);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_http_server_accept);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_http_server_respond);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_http_server_close);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_http_sse_scope_begin);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_http_sse_scope_id);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_http_sse_scope_close);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_http_sse_scope_cleanup_ticket);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_http_sse_stream_send);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_http_sse_stream_send_bytes);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_http_sse_stream_finish);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_http_sse_stream_progress);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_http_sse_stream_deadline);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_unix_socket_connect);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_ws_wrap_fd);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_ws_send_text);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_ws_send_binary);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_ws_receive);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_ws_close);

    // Bulk agent FFI symbols (compression, concurrency, kb-io, platform,
    // poll, signal, tensor-io, treesitter, watch, yoga).  See bulk
    // declaration block above for naming convention.
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_compression_available);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_deflate);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_inflate_data);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_gzip);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_gunzip);

    // (agent_concurrency.c symbols intentionally omitted — see decl block.)

    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_kb_save_json);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_kb_load_json);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_kb_fact_count);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_kb_fact_clear);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_kb_fact_add);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_kb_fact_get_field);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_kb_fact_get_value);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_kb_fact_has_value);

    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_mkdir_recursive);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_rmdir_recursive);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_directory_walk);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_file_copy);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_file_chmod);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_file_stat_fields);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_file_stat_fields_v2);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_file_lock);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_file_unlock);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_file_mmap);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_file_munmap);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_mmap_read);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_mmap_length);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_symlink_create);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_symlink_read);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_realpath_resolve);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_glob_match);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_glob_expand);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_temp_directory);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_mkstemp_path);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_mkdtemp_path);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_executable_exists);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_executable_path);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_home_directory);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_hostname);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_username);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_os_type);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_os_arch);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_getpid_val);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_process_pid);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_process_stdout_fd);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_process_stderr_fd);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_process_kill_tree);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_current_time_ms);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_monotonic_time_ms);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_sleep_ms);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_format_iso8601);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_parse_iso8601);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_format_relative);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_local_timezone_offset);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_uuid_v4);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_base64url_encode);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_base64url_decode);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_constant_time_equal);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_sha256_file);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_shell_quote);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_shell_split);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_string_display_width);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_string_truncate_display);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_eprint);

    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_poll);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_poll_read);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_fd_set_nonblocking);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_fd_set_blocking);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_fd_read_available);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_fd_write_available);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_make_pipe);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_line_reader_create);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_line_reader_close);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_line_reader_next);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_line_reader_eof);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_line_reader_buffered);

    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_signal_handler_install);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_signal_handler_reset);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_signal_ignore);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_signal_check);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_signal_total_count);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_atexit_init);

    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_tensor_save);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_tensor_load);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_tensor_file_info);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_tensor_free_loaded);

    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_ts_available);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_ts_parser_new);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_ts_parser_free);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_ts_parse);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_ts_tree_root);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_ts_tree_sexp);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_ts_tree_free);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_ts_node_text);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_ts_node_children);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_ts_query_new);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_ts_query_free);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_ts_query_matches);

    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_watch_start);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_watch_stop);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_watch_poll);

    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_yoga_available);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_yoga_node_create);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_yoga_node_free);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_yoga_node_set_int);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_yoga_node_set_float);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_yoga_node_add_child);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_yoga_node_calculate);
    ADD_OPTIONAL_AGENT_FFI_SYMBOL(eshkol_yoga_node_get_computed);
#endif

    // ===== TYPE ERRORS (R7RS Compliance) =====
    // Use global scope since these are declared extern "C" in global namespace
    symbols[ES.intern("eshkol_type_error")] = {
        orc::ExecutorAddr::fromPtr((void*)&::eshkol_type_error),
        JITSymbolFlags::Callable | JITSymbolFlags::Exported
    };
    symbols[ES.intern("eshkol_type_error_with_value")] = {
        orc::ExecutorAddr::fromPtr((void*)&::eshkol_type_error_with_value),
        JITSymbolFlags::Callable | JITSymbolFlags::Exported
    };
    // Source-span error location (v1.3): set right before a type error is
    // raised so the formatter can prefix "file:line:col:".
    symbols[ES.intern("eshkol_set_error_location")] = {
        orc::ExecutorAddr::fromPtr((void*)&::eshkol_set_error_location),
        JITSymbolFlags::Callable | JITSymbolFlags::Exported
    };
    // Element-wise shape refusal: the JIT must resolve this or an `-r` run of
    // any program whose arithmetic can reach the broadcast path fails to link
    // that path's error branch.
    symbols[ES.intern("eshkol_shape_error")] = {
        orc::ExecutorAddr::fromPtr((void*)&::eshkol_shape_error),
        JITSymbolFlags::Callable | JITSymbolFlags::Exported
    };
    // FFI pointer-argument guard (ESH-0363): the JIT must resolve this or an
    // `-r` run of any program that calls an extern with a `ptr` parameter fails
    // to link the guard branch.
    symbols[ES.intern("eshkol_ffi_pointer_arg_type_error")] = {
        orc::ExecutorAddr::fromPtr((void*)&::eshkol_ffi_pointer_arg_type_error),
        JITSymbolFlags::Callable | JITSymbolFlags::Exported
    };

    // ===== AUTOMATIC DIFFERENTIATION =====
    ADD_SYMBOL(arena_allocate_dual_number);
    ADD_SYMBOL(arena_allocate_dual_batch);
    ADD_SYMBOL(arena_allocate_ad_node);
    ADD_SYMBOL(arena_allocate_ad_node_with_header);
    ADD_SYMBOL(arena_allocate_ad_batch);
    ADD_SYMBOL(arena_allocate_tape);
    ADD_SYMBOL(arena_tape_add_node);
    ADD_SYMBOL(arena_tape_reset);
    ADD_SYMBOL(arena_tape_release);
    ADD_SYMBOL(arena_tape_get_node);
    ADD_SYMBOL(arena_tape_get_node_count);
    // ESH-0093: mixed-mode AD (reverse tape over inner forward derivative)
    ADD_SYMBOL(eshkol_ad_divisor_pullback);
    ADD_SYMBOL(eshkol_ad_seed_swap);
    ADD_SYMBOL(eshkol_ad_seed_flag);
    ADD_SYMBOL(eshkol_ad_mixed_record);
    ADD_SYMBOL(debug_print_ad_mode);
    ADD_SYMBOL(debug_print_ptr);

    // ===== CLOSURE MEMORY MANAGEMENT =====
    ADD_SYMBOL(arena_allocate_closure_env);
    ADD_SYMBOL(arena_allocate_closure);
    ADD_SYMBOL(arena_allocate_closure_with_header);

    // ===== TENSOR MEMORY MANAGEMENT =====
    ADD_SYMBOL(arena_allocate_tensor_with_header);
    ADD_SYMBOL(arena_allocate_tensor_full);
    ADD_SYMBOL(eshkol_tensor_save_tagged);
    ADD_SYMBOL(eshkol_tensor_load_tagged);
    ADD_SYMBOL(eshkol_model_save_tagged);
    ADD_SYMBOL(eshkol_model_load_tagged);
    ADD_SYMBOL(eshkol_tensor_normalize_apply);
    ADD_SYMBOL(eshkol_tensor_pow_scalar);
    ADD_SYMBOL(eshkol_tensor_map_libm);
    ADD_SYMBOL(eshkol_tensor_inverse_checked_abi);
    // Keep native solver ABI reachable independently of the portable VM path.
    ADD_SYMBOL(eshkol_linear_solve);
    ADD_SYMBOL(eshkol_linear_solve_with_options);
    ADD_SYMBOL(eshkol_linear_solve_raise);
    ADD_SYMBOL(eshkol_linear_solve_query_options);
    ADD_SYMBOL(eshkol_shapes_equal);
    ADD_SYMBOL(eshkol_broadcast_elementwise_f64);
    ADD_SYMBOL(eshkol_batch_matmul_f64);

    // ===== BIGNUM / RATIONAL NUMERICS =====
    ADD_SYMBOL(eshkol_bignum_from_overflow);
    ADD_SYMBOL(eshkol_bignum_from_int64);
    ADD_SYMBOL(eshkol_is_bignum_tagged);
    ADD_SYMBOL(eshkol_bignum_binary_tagged);
    ADD_SYMBOL(eshkol_bignum_neg);
    ADD_SYMBOL(eshkol_bignum_pow_tagged);
    ADD_SYMBOL(eshkol_bignum_to_double);
    ADD_SYMBOL(eshkol_bignum_to_string);
    ADD_SYMBOL(eshkol_bignum_is_zero);
    ADD_SYMBOL(eshkol_bignum_is_even);
    ADD_SYMBOL(eshkol_bignum_is_odd);

    // ===== NATIVE 128-BIT INTEGER (i128) =====
    ADD_SYMBOL(eshkol_i128_from_int_tagged);
    ADD_SYMBOL(eshkol_i128_from_string_tagged);
    ADD_SYMBOL(eshkol_i128_predicate_tagged);
    ADD_SYMBOL(eshkol_is_i128_tagged);
    ADD_SYMBOL(eshkol_i128_binary_tagged);
    ADD_SYMBOL(eshkol_i128_neg_tagged);
    ADD_SYMBOL(eshkol_i128_shift_tagged);
    ADD_SYMBOL(eshkol_i128_compare_tagged);
    ADD_SYMBOL(eshkol_i128_to_string_tagged);
    ADD_SYMBOL(eshkol_i128_to_int_tagged);
    ADD_SYMBOL(eshkol_i128_display);
    ADD_SYMBOL(eshkol_string_to_number_tagged);
    ADD_SYMBOL(eshkol_string_to_number_radix_tagged);
    ADD_SYMBOL(eshkol_rational_create);
    ADD_SYMBOL(eshkol_rational_to_double);
    ADD_SYMBOL(eshkol_rational_to_string);
    ADD_SYMBOL(eshkol_is_rational_tagged_ptr);
    ADD_SYMBOL(eshkol_rational_binary_tagged_ptr);
    ADD_SYMBOL(eshkol_rational_compare_tagged_ptr);
    ADD_SYMBOL(eshkol_bignum_compare_tagged);
    // Bounded numeric-address networking, shared by FFI and native AOT.
    ADD_SYMBOL(eshkol_net_open);
    ADD_SYMBOL(eshkol_net_accept);
    ADD_SYMBOL(eshkol_net_read);
    ADD_SYMBOL(eshkol_net_write);
    ADD_SYMBOL(eshkol_net_sendto);
    ADD_SYMBOL(eshkol_net_recvfrom);
    ADD_SYMBOL(eshkol_net_address);
    ADD_SYMBOL(eshkol_net_port);
    ADD_SYMBOL(eshkol_net_nonblocking);
    ADD_SYMBOL(eshkol_net_close);
#if defined(ESHKOL_PLATFORM_LAYER)
    // Platform layer bridge used by lib/platform/*.esk (ADR-0053).
    ADD_SYMBOL(eshkol_plat_backend);
    ADD_SYMBOL(eshkol_plat_backend_name);
    ADD_SYMBOL(eshkol_plat_select_backend);
    ADD_SYMBOL(eshkol_plat_window_open);
    ADD_SYMBOL(eshkol_plat_window_close);
    ADD_SYMBOL(eshkol_plat_window_query);
    ADD_SYMBOL(eshkol_plat_window_set);
    ADD_SYMBOL(eshkol_plat_window_set_title);
    ADD_SYMBOL(eshkol_plat_window_fill_rect);
    ADD_SYMBOL(eshkol_plat_window_get_pixel);
    ADD_SYMBOL(eshkol_plat_window_present);
    ADD_SYMBOL(eshkol_plat_window_read_presented);
    ADD_SYMBOL(eshkol_plat_window_next_event);
    ADD_SYMBOL(eshkol_plat_window_event_field);
    ADD_SYMBOL(eshkol_plat_window_event_real);
    ADD_SYMBOL(eshkol_plat_window_push_event);
    ADD_SYMBOL(eshkol_plat_audio_open);
    ADD_SYMBOL(eshkol_plat_audio_close);
    ADD_SYMBOL(eshkol_plat_audio_control);
    ADD_SYMBOL(eshkol_plat_audio_write);
    ADD_SYMBOL(eshkol_plat_audio_commit);
    ADD_SYMBOL(eshkol_plat_audio_available);
    ADD_SYMBOL(eshkol_plat_audio_read);
    ADD_SYMBOL(eshkol_plat_audio_stat);
    ADD_SYMBOL(eshkol_plat_midi_open);
    ADD_SYMBOL(eshkol_plat_midi_close);
    ADD_SYMBOL(eshkol_plat_midi_stage);
    ADD_SYMBOL(eshkol_plat_midi_send_staged);
    ADD_SYMBOL(eshkol_plat_midi_receive);
    ADD_SYMBOL(eshkol_plat_midi_byte);
    ADD_SYMBOL(eshkol_plat_midi_timestamp);
    ADD_SYMBOL(eshkol_plat_midi_stat);
    ADD_SYMBOL(eshkol_plat_midi_source_count);
    ADD_SYMBOL(eshkol_plat_midi_source_name);
#endif
    // Optional native TLS context construction.
    ADD_SYMBOL(eshkol_tls_available);
    ADD_SYMBOL(eshkol_tls_client_context);
    ADD_SYMBOL(eshkol_tls_server_context);
    ADD_SYMBOL(eshkol_tls_context_close);
    ADD_SYMBOL(eshkol_tls_listen);
    ADD_SYMBOL(eshkol_tls_accept);
    ADD_SYMBOL(eshkol_tls_connect);
    ADD_SYMBOL(eshkol_tls_listener_port);
    ADD_SYMBOL(eshkol_tls_read);
    ADD_SYMBOL(eshkol_tls_write);
    ADD_SYMBOL(eshkol_tls_session_close);
    ADD_SYMBOL(eshkol_tls_listener_close);
    ADD_SYMBOL(eshkol_resident_open);
    ADD_SYMBOL(eshkol_resident_close);
    ADD_SYMBOL(eshkol_resident_enter);
    ADD_SYMBOL(eshkol_resident_leave);
    ADD_SYMBOL(eshkol_resident_hold);
    ADD_SYMBOL(eshkol_resident_get);
    ADD_SYMBOL(eshkol_resident_export);
    ADD_SYMBOL(eshkol_resident_release);
    ADD_SYMBOL(eshkol_resident_compact);
    ADD_SYMBOL(eshkol_resident_stat);
    ADD_SYMBOL(eshkol_utf8_strlen);
    ADD_SYMBOL(eshkol_utf8_byte_offset);
    ADD_SYMBOL(eshkol_utf8_copy_bang);
    ADD_SYMBOL(eshkol_string_byte_length);
    ADD_SYMBOL(eshkol_utf8_ref);
    ADD_SYMBOL(eshkol_runtime_string_to_list);
    ADD_SYMBOL(eshkol_utf8_substring);
    ADD_SYMBOL(eshkol_utf8_is_valid);
    ADD_SYMBOL(eshkol_unwrap_list_index);
    ADD_SYMBOL(eshkol_tensor_linear_from_index_arg);
    ADD_SYMBOL(eshkol_tensor_slice_offset_from_index_arg);
    ADD_SYMBOL(eshkol_tensor_index_arg_count);
    ADD_SYMBOL(eshkol_vref_unwrap_index);
    ADD_SYMBOL(eshkol_tensor_rect_fill);
    ADD_SYMBOL(eshkol_tensor_disk_fill);

    // ===== BLAS ACCELERATION =====
    // Runtime matmul with automatic BLAS/scalar dispatch
    ADD_SYMBOL(eshkol_matmul_f64);
    ADD_SYMBOL(eshkol_blas_available);
    ADD_SYMBOL(eshkol_blas_get_threshold);
    ADD_SYMBOL(eshkol_blas_set_threshold);

    // ===== HASH TABLE MEMORY MANAGEMENT =====
    ADD_SYMBOL(arena_allocate_hash_table);
    ADD_SYMBOL(arena_hash_table_create);
    ADD_SYMBOL(arena_hash_table_create_with_header);
    ADD_SYMBOL(hash_table_set);
    ADD_SYMBOL(hash_table_get);
    ADD_SYMBOL(hash_table_has_key);
    ADD_SYMBOL(hash_table_remove);
    ADD_SYMBOL(hash_table_clear);
    ADD_SYMBOL(hash_table_count);
    ADD_SYMBOL(hash_table_keys);
    ADD_SYMBOL(hash_table_values);
    ADD_SYMBOL(hash_tagged_value);
    ADD_SYMBOL(hash_keys_equal);

    // ===== REGION (OALR) MEMORY MANAGEMENT =====
    ADD_SYMBOL(region_create);
    ADD_SYMBOL(region_destroy);
    ADD_SYMBOL(region_push);
    ADD_SYMBOL(region_pop);
    ADD_SYMBOL(region_current);
    ADD_SYMBOL(eshkol_region_enter);   // thread-safe with-region arena routing
    ADD_SYMBOL(eshkol_region_leave);
    ADD_SYMBOL(eshkol_current_arena);  // OALR Phase A allocation accessor
    ADD_SYMBOL(eshkol_memctx_current); // OALR Phase A thread memory context
    ADD_SYMBOL(region_allocate);
    ADD_SYMBOL(region_allocate_aligned);
    ADD_SYMBOL(region_allocate_zeroed);
    ADD_SYMBOL(region_allocate_tagged_cons_cell);
    ADD_SYMBOL(region_get_used_memory);
    ADD_SYMBOL(region_get_total_memory);
    ADD_SYMBOL(region_get_name);
    ADD_SYMBOL(region_get_depth);

    // ===== SHARED (REF-COUNTED) MEMORY MANAGEMENT =====
    ADD_SYMBOL(shared_allocate);
    ADD_SYMBOL(shared_allocate_typed);
    ADD_SYMBOL(shared_retain);
    ADD_SYMBOL(shared_release);
    ADD_SYMBOL(shared_ref_count);
    ADD_SYMBOL(shared_get_header);
    ADD_SYMBOL(weak_ref_create);
    ADD_SYMBOL(weak_ref_upgrade);
    ADD_SYMBOL(weak_ref_release);
    ADD_SYMBOL(weak_ref_is_alive);

    // Standard library functions (printf, malloc, etc.)
    // Need to explicitly cast math functions to resolve overloading
    typedef double (*MathFunc1)(double);
    typedef double (*MathFunc2)(double, double);

    symbols[ES.intern("printf")] = {
        orc::ExecutorAddr::fromPtr((void*)&printf),
        JITSymbolFlags::Callable | JITSymbolFlags::Exported
    };
    symbols[ES.intern("malloc")] = {
        orc::ExecutorAddr::fromPtr((void*)&malloc),
        JITSymbolFlags::Callable | JITSymbolFlags::Exported
    };
    symbols[ES.intern("sin")] = {
        orc::ExecutorAddr::fromPtr((void*)(MathFunc1)&std::sin),
        JITSymbolFlags::Callable | JITSymbolFlags::Exported
    };
    symbols[ES.intern("cos")] = {
        orc::ExecutorAddr::fromPtr((void*)(MathFunc1)&std::cos),
        JITSymbolFlags::Callable | JITSymbolFlags::Exported
    };
    symbols[ES.intern("sqrt")] = {
        orc::ExecutorAddr::fromPtr((void*)(MathFunc1)&std::sqrt),
        JITSymbolFlags::Callable | JITSymbolFlags::Exported
    };
    symbols[ES.intern("pow")] = {
        orc::ExecutorAddr::fromPtr((void*)(MathFunc2)&std::pow),
        JITSymbolFlags::Callable | JITSymbolFlags::Exported
    };

    // ===== GLOBAL DATA SYMBOLS =====
    // These are shared across all JIT modules

    // AD tape pointer (for gradient/jacobian operations)
    ADD_DATA_SYMBOL(__current_ad_tape);

    // AD mode flag (shared so lambdas see AD mode set by other modules)
    ADD_DATA_SYMBOL(__ad_mode_active);

    // Taylor-tower differentiation context. Windows PE hosts do not expose
    // arbitrary executable data symbols to DynamicLibrarySearchGenerator, so
    // register these explicitly just like the tape/mode globals above.
    ADD_DATA_SYMBOL(__ad_tower_active);
    ADD_DATA_SYMBOL(__ad_tower_order);

    // Double-backward / higher-order AD globals (tape stack, outer AD state)
    // These are thread_local — must use ADD_TLS_SYMBOL (mangled name) so the JIT can resolve them.
    ADD_TLS_SYMBOL(__ad_tape_stack);
    ADD_TLS_SYMBOL(__ad_tape_depth);
    ADD_TLS_SYMBOL(__ad_pert_level);  // ESH-0070 forward-mode perturbation level
    ADD_TLS_SYMBOL(__outer_ad_node_storage);
    ADD_TLS_SYMBOL(__outer_ad_node_to_inner);
    ADD_TLS_SYMBOL(__outer_grad_accumulator);
    ADD_TLS_SYMBOL(__inner_var_node_ptr);
    ADD_TLS_SYMBOL(__gradient_x_degree);
    ADD_TLS_SYMBOL(__outer_ad_node_stack);
    ADD_TLS_SYMBOL(__outer_ad_node_depth);

    // Shared arena pointer (persistent across REPL evaluations)
    ADD_DATA_SYMBOL(__repl_shared_arena);

    // Region stack (for OALR memory management)
    ADD_DATA_SYMBOL(__region_stack);
    ADD_DATA_SYMBOL(__region_stack_depth);

    // Command-line arguments (for (command-line) procedure)
    ADD_DATA_SYMBOL(__eshkol_argc);
    ADD_DATA_SYMBOL(__eshkol_argv);

    // Global arena (default allocation target)
    ADD_DATA_SYMBOL(__global_arena);

    // ===== PARALLEL EXECUTION RUNTIME =====
    ADD_SYMBOL(eshkol_parallel_map);
    ADD_SYMBOL(eshkol_parallel_fold);
    ADD_SYMBOL(eshkol_parallel_filter);
    ADD_SYMBOL(eshkol_parallel_for_each);
    ADD_SYMBOL(eshkol_thread_pool_num_threads);
    ADD_SYMBOL(eshkol_thread_pool_print_stats);
    ADD_SYMBOL(__eshkol_register_parallel_workers);
    ADD_SYMBOL(eshkol_parallel_workers_registered);

    #undef ADD_SYMBOL
#if !defined(_WIN32)
    #undef ADD_OPTIONAL_AGENT_FFI_SYMBOL
#endif
    #undef ADD_DATA_SYMBOL
    #undef ADD_TLS_SYMBOL

    // Add all symbols to the main dylib
    auto& main_dylib = jit_->getMainJITDylib();
    auto err = main_dylib.define(orc::absoluteSymbols(symbols));
    if (err) {
        std::string err_msg;
        raw_string_ostream err_stream(err_msg);
        err_stream << err;
        std::cerr << "Failed to register runtime symbols: " << err_msg << std::endl;
        std::exit(1);
    }

    // Debug output disabled for cleaner REPL experience
    // std::cout << "Registered " << symbols.size() << " runtime symbols" << std::endl;
}

} // namespace eshkol
