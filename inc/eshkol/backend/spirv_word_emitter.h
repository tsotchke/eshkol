/**
 * @file spirv_word_emitter.h
 * @brief Zero-dependency C99 direct SPIR-V 1.3 binary word emitter for Eshkol
 *        constitutive-law ASTs and Vulkan compute kernels (`gpu_vulkan.c`).
 *
 * Emits valid SPIR-V 1.3 (`0x00010300`) binary `uint32_t[]` compute shader
 * modules directly in memory with ZERO external `glslc`/`shaderc`/LLVM
 * dependency:
 *   - Capabilities: `Shader`, `Float64`
 *   - MemoryModel: `Logical GLSL450`
 *   - EntryPoint: `GLCompute %main "main" %gl_GlobalInvocationID`
 *   - ExecutionMode: `LocalSize 256 1 1`
 *   - Storage bindings: `set=0, binding=0 (InA)`, `binding=1 (InB)`,
 *     `binding=2 (Out)` with `ArrayStride 8` (`double[]`)
 *   - PushConstant block (24 bytes) matching `gpu_vulkan.c` `PushElementwise`:
 *     `{ double ident; uint32_t n; uint32_t op; uint32_t has_b; uint32_t pad; }`
 *   - Pure native IEEE-754 `Float64` arithmetic and transcendentals (ZERO f32 downcasts).
 */

#ifndef ESHKOL_BACKEND_SPIRV_WORD_EMITTER_H
#define ESHKOL_BACKEND_SPIRV_WORD_EMITTER_H

#include "eshkol/backend/wgsl_emitter.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Canonical symbolic law AST node alias. */
typedef EshkolSymNode EshkolSymExpr;

/**
 * Lower an arbitrary parsed Eshkol constitutive-law AST (`+`, `-`, `*`, `/`,
 * `neg`, `abs`, `sqrt`, `exp`, `log`, `sin`, `cos`, `pow`, `min`, `max`,
 * `var`/`param`, `const`) directly into a valid binary SPIR-V 1.3 `uint32_t[]`
 * pure-`Float64` compute shader module.
 *
 * Parameter mapping is strictly positional via `var_names[0..var_count-1]`:
 *   - `var_names[0]` -> `InA[idx]`
 *   - `var_names[1]` -> `InB[idx]` (or `p.ident` when `has_b == 0`)
 *   - `var_names[2]` -> `p.ident`
 * (When `var_names == NULL && var_count == 0`, variables bind in discovery order.)
 *
 * Rejects forbidden non-GPU ops (`ESYM_CLOSURE`, `ESYM_HEAP_ALLOC`,
 * `ESYM_RECURSE`), non-finite constants, and undeclared variables fail-closed.
 * Caller frees `*out_words` via `eshkol_spirv_free()` (or `free()`).
 */
ESHKOL_WGSL_API EshkolWgslStatus eshkol_spirv_emit_law_kernel_f64(
    const EshkolSymExpr* expr,
    const char* const* var_names,
    size_t var_count,
    uint32_t** out_words,
    size_t* out_word_count
);

/**
 * Emit a binary SPIR-V 1.3 `uint32_t[]` pure-`Float64` elementwise compute shader
 * directly compatible with `gpu_vulkan.c`'s `vk_create_pipeline(PIPE_ELEMENTWISE,
 * words, word_count * sizeof(uint32_t))` and `PushElementwise` ABI.
 * Caller frees `*out_words` via `eshkol_spirv_free()` (or `free()`).
 */
ESHKOL_WGSL_API EshkolWgslStatus eshkol_spirv_emit_elementwise_f64(
    uint32_t** out_words,
    size_t* out_word_count
);

/**
 * Free a SPIR-V word buffer allocated by `eshkol_spirv_emit_*`.
 */
ESHKOL_WGSL_API void eshkol_spirv_free(uint32_t* words);

/**
 * Structural, CFG, dominance & semantic SPIR-V 1.3 binary validator: verifies
 * magic number, version, header bound, exact per-opcode minimum word counts,
 * full NUL-terminated literal strings (`"GLSL.std.450"`, `"main"`), strict
 * logical section ordering, unique SSA result IDs `< bound`, definition and
 * block-dominance of every referenced ID, `OpSwitch` pair parity, `OpPhi`
 * predecessor validity, basic-block label/terminator well-formedness, valid
 * `GLSL.std.450` extended instruction numbers, storage buffer bindings `0, 1, 2`
 * with `ArrayStride 8`, and 24-byte `PushConstant` block layout.
 *
 * Returns 1 if valid, 0 if invalid (with human-readable reason in `err_buf`).
 */
ESHKOL_WGSL_API int eshkol_spirv_validate_words(
    const uint32_t* words,
    size_t word_count,
    char* err_buf,
    size_t err_cap
);

#ifdef __cplusplus
}
#endif

#endif /* ESHKOL_BACKEND_SPIRV_WORD_EMITTER_H */
