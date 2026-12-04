# shellcheck shell=bash
# Source list shared by the product browser VM and differential build.
# Link every reachable runtime primitive. Both links reject undefined symbols.
#
# Requires: REPO_ROOT set by the caller.

: "${REPO_ROOT:?wasm_vm_sources.sh: REPO_ROOT must be set before sourcing}"

ESHKOL_WASM_VM_SOURCES=(
    "$REPO_ROOT/lib/backend/vm_wasm_repl.c"
    "$REPO_ROOT/lib/quantum/quantum_rng.c"
    "$REPO_ROOT/lib/quantum/quantum_rng_wrapper.c"
    "$REPO_ROOT/lib/core/gensym_sequence.cpp"
    "$REPO_ROOT/lib/core/table_hash.cpp"
    "$REPO_ROOT/lib/core/unicode.cpp"
    "$REPO_ROOT/lib/core/platform_runtime.cpp"
    "$REPO_ROOT/lib/core/model_io_atomic.c"
    "$REPO_ROOT/lib/core/onnx_export.c"
    "$REPO_ROOT/lib/core/tensor_validation.cpp"
    "$REPO_ROOT/lib/core/linear_solve_portable.c"
    "$REPO_ROOT/lib/core/tensor_cross_entropy.c"
    # The GPU seam for the wasm target (ADR-0029): the VM's tensor natives
    # reach eshkol_gpu_* exactly as on native; in the browser the WebGPU
    # bridge serves them, and without it every call takes the CPU path.
    "$REPO_ROOT/lib/backend/gpu/gpu_memory_webgpu.cpp"
    # eshkol_printf, which the GPU backend reports allocation failures through.
    "$REPO_ROOT/lib/core/logger.cpp"
    # The capability policy store. The browser bundle links the same store as
    # the native runtime, so a policy a program installs holds on every engine
    # rather than only where the store happened to be compiled in.
    "$REPO_ROOT/lib/core/capability_policy.cpp"
    # Shared reader input-size cap and compiler traversal-depth budget.
    "$REPO_ROOT/lib/core/reader_limits.c"
)

# Compile/link flags every WASM VM build uses (both consumers above).
#   -fwasm-exceptions -sSUPPORT_LONGJMP=wasm: the VM's error recovery uses
#     setjmp/longjmp. Emscripten's default lowers that to invoke_* calls that
#     round-trip through JavaScript, and JSPI cannot suspend across a JS frame,
#     so a GPU readback inside a guarded evaluation would trap. Native wasm
#     exception handling keeps the whole evaluation in wasm frames (ADR-0029).
ESHKOL_WASM_VM_FLAGS=(
    -DESHKOL_VM_WASM
    -DESHKOL_VM_NO_DISASM
    -DESHKOL_GPU_ENABLED
    -fwasm-exceptions
    -sSUPPORT_LONGJMP=wasm
)
