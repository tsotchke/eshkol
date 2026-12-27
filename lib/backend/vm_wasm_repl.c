/**
 * @file vm_wasm_repl.c
 * @brief WASM entry point for the Eshkol browser REPL.
 *
 * Uses ReplSession for persistent state — definitions carry across evals.
 *
 * Copyright (C) Tsotchke Corporation. MIT License.
 */

#define ESHKOL_VM_LIBRARY_MODE 1
#define ESHKOL_VM_NO_DISASM 1

#include "eshkol_vm.c"

#include <emscripten/emscripten.h>

static ReplSession* g_session = NULL;

/* Lightweight standalone WASM linear-type hook: allows non-linear type
 * annotations (`define-type`, `:`, `the`, `owned`/`move`/`borrow`/`shared`/`weak-ref`)
 * to run in the browser VM while rejecting explicit unverified `linear`
 * annotations unless a full checker is linked. */
static int vm_wasm_linear_check(const char* source, const char* source_name) {
    (void)source_name;
    if (!source) return 0;
    /* Check only genuine linear/quantum types & forms (allow plain non-linear
     * `(define-type MyInt integer)` such as 98_zero_waivers_closure.esk). */
    static const char* const kLinearTypes[] = { "Qubit", "Handle", "Stream", "qreg", "qregion" };
    static const char* const kQuantumForms[] = {
        "qalloc", "define-quantum-region", "with-quantum-region", "call-with-quantum-region"
    };
    for (const char* p = source; *p; ++p) {
        const char* code = vm_skip_inert_text(p);
        if (code != p) {
            if (!*code) break;
            p = code - 1;
            continue;
        }
        if (p == source || !vm_word_char(p[-1])) {
            for (size_t i = 0; i < sizeof(kQuantumForms) / sizeof(kQuantumForms[0]); ++i) {
                size_t len = strlen(kQuantumForms[i]);
                if (strncmp(p, kQuantumForms[i], len) == 0 && !vm_word_char(p[len])) {
                    fprintf(stderr, "ERROR: linear (no-cloning) annotations require the hosted type checker\n");
                    return 1;
                }
            }
            for (size_t i = 0; i < sizeof(kLinearTypes) / sizeof(kLinearTypes[0]); ++i) {
                size_t len = strlen(kLinearTypes[i]);
                if (strncmp(p, kLinearTypes[i], len) == 0 && !vm_word_char(p[len])) {
                    fprintf(stderr, "ERROR: linear (no-cloning) annotations require the hosted type checker\n");
                    return 1;
                }
            }
        }
    }
    return 0;
}

static void vm_wasm_install_hooks(void) {
    static int installed = 0;
    if (!installed) {
        eshkol_vm_install_linear_check(vm_wasm_linear_check);
        installed = 1;
    }
}

/** @brief WASM-exported: lazily create the persistent global REPL session. */
EMSCRIPTEN_KEEPALIVE
void repl_init(void) {
    vm_wasm_install_hooks();
    if (!g_session) {
        g_session = repl_session_create();
    }
}

/** @brief WASM-exported: destroy and recreate the global REPL session,
 *         discarding all prior definitions. */
EMSCRIPTEN_KEEPALIVE
void repl_reset(void) {
    if (g_session) {
        repl_session_destroy(g_session);
        g_session = NULL;
    }
    repl_init();
}

/** @brief WASM-exported: evaluate @p source in the persistent global REPL
 *         session (initializing it on first use), printing output via the
 *         session's own output plumbing.
 * @return An empty string on success, or an error message on failure.
 */
EMSCRIPTEN_KEEPALIVE
const char* repl_eval(const char* source) {
    if (!source) return "ERROR: source is required";
    if (!g_session) repl_init();
    if (!g_session) return "ERROR: VM init failed";
    return repl_session_eval(g_session, source, 1) == 0 ? "" : "ERROR: evaluation failed";
}

/** @brief WASM-exported: run @p source as a whole program in BATCH mode,
 *         i.e. exactly as `eshkol-vm-standalone <file.esk>` / `eshkol-run -r`
 *         run it — compile the prelude + the program into a fresh chunk and
 *         execute, WITHOUT the REPL's trailing auto-print of the last
 *         expression's value.  Output is emitted only by explicit
 *         display/write/newline, matching the native `-r` batch surface.
 *
 *         This is the entry point the WASM execute-and-diff lane drives
 *         (scripts/run_wasm_differential.sh): the VM's C display code is what
 *         gets compiled to WASM here, so the captured stdout is a genuine
 *         product of WASM execution — not a JS re-implementation of Eshkol
 *         formatting.  Each program should run in a freshly instantiated
 *         module so global VM state does not leak between programs.
 *
 *         BATCH CONTRACT: no value is auto-printed — not even the last
 *         expression's.  Only explicit display/write/newline produce output,
 *         exactly as `eshkol-run -r` behaves.  (compile_and_run() used to
 *         auto-print the final expression when built with
 *         ESHKOL_VM_NO_DISASM, which this file defines; that
 *         verbosity-macro coupling was removed at the root in eshkol_vm.c.)
 */
EMSCRIPTEN_KEEPALIVE
int run_program_at(const char* source, const char* path) {
    if (!source) return 1;
    vm_wasm_install_hooks();
    const char* previous = g_source_file_path;
    g_source_file_path = path && *path ? path : "<browser>";
    int status = compile_and_run(source);
    g_source_file_path = previous;
    return status;
}

EMSCRIPTEN_KEEPALIVE
int run_program(const char* source) {
    return run_program_at(source, NULL);
}
