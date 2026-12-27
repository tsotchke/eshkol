/*
 * Copyright (C) tsotchke
 *
 * SPDX-License-Identifier: MIT
 *
 * CodegenContext - Shared state for LLVM code generation modules
 *
 * This class provides a centralized access point for all shared state
 * needed by code generation modules. It does not own the resources;
 * it provides references to them for clean dependency injection.
 *
 * Usage:
 *   // In EshkolLLVMCodeGen constructor:
 *   ctx_ = std::make_unique<CodegenContext>(*context, *module, *builder,
 *                                            *types, *funcs, *mem);
 *
 *   // Pass to other modules:
 *   tagged_ = std::make_unique<TaggedValueCodegen>(*ctx_);
 */
#ifndef ESHKOL_BACKEND_CODEGEN_CONTEXT_H
#define ESHKOL_BACKEND_CODEGEN_CONTEXT_H

#ifdef ESHKOL_LLVM_BACKEND_ENABLED

#include <eshkol/backend/type_system.h>
#include <eshkol/backend/function_cache.h>
#include <eshkol/backend/memory_codegen.h>
#include <eshkol/types/hott_types.h>
#include <eshkol/logger.h>
#include <llvm/ADT/ArrayRef.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/GlobalVariable.h>
#include <unordered_map>
#include <string>
#include <vector>
#include <stack>

namespace eshkol {

/**
 * CodegenContext centralizes shared state for code generation.
 *
 * This class is the bridge between the main EshkolLLVMCodeGen class
 * and extracted modules like TaggedValueCodegen, ArithmeticCodegen, etc.
 *
 * Key responsibilities:
 * - Provide access to LLVM infrastructure (context, module, builder)
 * - Provide access to type system and function caches
 * - Manage symbol tables and scoping
 * - Track current function context
 * - Manage global variables (arena, AD state)
 */
class CodegenContext {
public:
    // Maximum nesting depth for gradient operations
    static constexpr size_t MAX_TAPE_DEPTH = 32;

    /**
     * Construct CodegenContext with references to LLVM infrastructure.
     * Does not take ownership of any resources.
     */
    CodegenContext(llvm::LLVMContext& llvm_ctx,
                   llvm::Module& llvm_mod,
                   llvm::IRBuilder<>& ir_builder,
                   TypeSystem& type_sys,
                   FunctionCache& func_cache,
                   MemoryCodegen& mem_codegen);

    // === LLVM Infrastructure ===
    llvm::LLVMContext& context() { return context_; }
    llvm::Module& module() { return module_; }
    llvm::IRBuilder<>& builder() { return builder_; }

    // === Type System & Caches ===
    TypeSystem& types() { return types_; }
    FunctionCache& funcs() { return funcs_; }
    MemoryCodegen& memory() { return memory_; }

    // === HoTT Type System ===
    hott::TypeEnvironment& hottTypes() { return hott_types_; }
    const hott::TypeEnvironment& hottTypes() const { return hott_types_; }

    // === Commonly Used Types (convenience accessors) ===
    llvm::IntegerType* int64Type() { return types_.getInt64Type(); }
    llvm::IntegerType* int32Type() { return types_.getInt32Type(); }
    llvm::IntegerType* int16Type() { return types_.getInt16Type(); }
    llvm::IntegerType* int8Type() { return types_.getInt8Type(); }
    llvm::IntegerType* int1Type() { return types_.getInt1Type(); }
    llvm::Type* doubleType() { return types_.getDoubleType(); }
    llvm::Type* voidType() { return types_.getVoidType(); }
    llvm::PointerType* ptrType() { return types_.getPtrType(); }
    llvm::StructType* taggedValueType() { return types_.getTaggedValueType(); }
    llvm::StructType* dualNumberType() { return types_.getDualNumberType(); }
    llvm::StructType* complexNumberType() { return types_.getComplexNumberType(); }
    llvm::StructType* adNodeType() { return types_.getAdNodeType(); }
    llvm::StructType* tensorType() { return types_.getTensorType(); }

    // === Target-Dependent Types ===
    llvm::IntegerType* sizeType() { return types_.getSizeType(); }      // C size_t: i32 on wasm32, i64 on native
    llvm::IntegerType* intPtrType() { return types_.getIntPtrType(); }  // C intptr_t: i32 on wasm32, i64 on native
    bool isWasm32() const { return types_.isWasm32(); }

    // === SIMD Vector Types (for tensor operations) ===
    llvm::VectorType* double2Type() { return types_.getDouble2Type(); }  // SSE: 2 x double
    llvm::VectorType* double4Type() { return types_.getDouble4Type(); }  // AVX: 4 x double
    llvm::VectorType* double8Type() { return types_.getDouble8Type(); }  // AVX-512: 8 x double

    // === Symbol Table Management ===

    /** Push a new local scope */
    void pushScope();

    /** Pop the current local scope */
    void popScope();

    /** Look up a symbol in local then global scope */
    llvm::Value* lookupSymbol(const std::string& name);

    /** Define a symbol in the current scope */
    void defineSymbol(const std::string& name, llvm::Value* value);

    /** Define a symbol in global scope */
    void defineGlobalSymbol(const std::string& name, llvm::Value* value);

    /** Look up a symbol in global scope only */
    llvm::Value* lookupGlobalSymbol(const std::string& name);

    // === Function Table ===

    /** Look up a function by name */
    llvm::Function* lookupFunction(const std::string& name);

    /** Register a function */
    void defineFunction(const std::string& name, llvm::Function* func);

    /** Check if a function exists */
    bool hasFunction(const std::string& name) const;

    // === Current Function Context ===

    /** Get the current function being generated */
    llvm::Function* currentFunction() { return current_function_; }

    /** Set the current function */
    void setCurrentFunction(llvm::Function* func) { current_function_ = func; }

    /** Get the main entry block */
    llvm::BasicBlock* mainEntry() { return main_entry_; }

    /** Set the main entry block */
    void setMainEntry(llvm::BasicBlock* block) { main_entry_ = block; }

    // === Variadic Function Info ===

    /** Register a variadic function */
    void registerVariadicFunction(const std::string& name,
                                   uint64_t fixedParams,
                                   bool isVariadic);

    /** Get variadic info for a function (returns {0, false} if not found) */
    std::pair<uint64_t, bool> getVariadicInfo(const std::string& name) const;

    // === String Interning ===

    /** Get or create an interned string global (legacy, no header) */
    llvm::GlobalVariable* internString(const std::string& str);

    /** Get or create an interned C string pointer (legacy, no header) */
    llvm::Value* internCString(const std::string& str);

    /** Check if a string is already interned */
    llvm::GlobalVariable* lookupInternedString(const std::string& str);

    /** Get or create an interned string with object header prepended.
     *  Returns pointer to string data (after header).
     *  For use with HEAP_PTR type - the header is accessible via ESHKOL_GET_HEADER macro.
     */
    llvm::Value* internStringWithHeader(const std::string& str, uint8_t subtype);

    // === Nested Function Captures ===

    /** Set captures for a nested function */
    void setFunctionCaptures(const std::string& funcName,
                             const std::vector<std::string>& captures);

    /** Get captures for a nested function */
    const std::vector<std::string>* getFunctionCaptures(const std::string& funcName) const;

    // === Lambda Return Tracking ===

    /** Register that a function returns a specific lambda */
    void setFunctionReturnsLambda(const std::string& funcName,
                                   const std::string& lambdaName);

    /** Get the lambda name a function returns (or empty string) */
    std::string getFunctionReturnsLambda(const std::string& funcName) const;

    // === Container Slot Store Boundary (ADR-0020) ===
    //
    // Invariant: a value stored into a container slot is a value of the slot's
    // declared representation. These three emitters are the only way compiled
    // code stores into a tensor slot, and the way every sequence mutator
    // reaches an operand whose representation it has not proven. The runtime
    // side is lib/core/runtime_vector_mutation.cpp.

    /**
     * Store @p tagged_value at linear @p index of the vector-or-tensor operand
     * @p sequence_tagged, raising a catchable error named after @p who when the
     * operand is not a sequence, the index is out of range, or the value has
     * no representation in the slot. Leaves the insert point on the success
     * path.
     */
    void emitSequenceSlotStore(llvm::Value* sequence_tagged, llvm::Value* index,
                               llvm::Value* tagged_value, const char* who);

    /**
     * Tensor slot layout predicates over a dtype value (field 4 of a tensor).
     * The one IR spelling of eshkol_tensor_dtype_is_tagged /
     * eshkol_tensor_dtype_is_tagged_numeric (lib/core/arena_memory.h), so every
     * site that chooses a slot width or a kernel agrees with the runtime.
     *  - HasTaggedSlots: `elements` holds 16-byte tagged values (a jet tensor,
     *    a boxed carrier or an exact tensor, ADR-0020 / ADR-0058).
     *  - IsTaggedNumeric: a numeric tensor whose slots are tagged, so it takes
     *    the generic-scalar kernels (a jet tensor or an exact tensor).
     */
    llvm::Value* emitDtypeHasTaggedSlots(llvm::Value* dtype);
    llvm::Value* emitDtypeIsTaggedNumeric(llvm::Value* dtype);
    /** Load field 4 of @p tensor_ptr and apply the predicate above. */
    llvm::Value* emitTensorHasTaggedSlots(llvm::Value* tensor_ptr);
    llvm::Value* emitTensorIsTaggedNumeric(llvm::Value* tensor_ptr);

    /**
     * Store @p tagged_value at linear @p index of the tensor @p tensor_ptr
     * (payload pointer; the index is NOT bounds-checked inline because tensor
     * callers have already checked it per dimension). A DOUBLE into an f64
     * tensor is stored inline; every other combination goes through the
     * runtime encoder.
     */
    void emitTensorSlotStore(llvm::Value* tensor_ptr, llvm::Value* index,
                             llvm::Value* tagged_value, const char* who,
                             bool promote_on_non_numeric = false);

    /**
     * Construction fill (`make-tensor shape fill`): store @p tagged_value into
     * every slot of the tensor @p tensor_ptr (payload pointer) through the
     * runtime encoder. A forward-mode derivative carrier widens the tensor to
     * a jet tensor; a value that is not a number raises, named after @p who.
     */
    void emitTensorFill(llvm::Value* tensor_ptr, llvm::Value* tagged_value, const char* who);

    /**
     * Branch on an eshkol_slot_store_status_t returned by a runtime half of
     * the boundary: continue on OK, otherwise raise the one diagnostic for that
     * status, named after @p who. Leaves the insert point on the success path.
     */
    void emitSlotStoreStatusCheck(llvm::Value* status, const char* who);

    /** Store @p tagged_value into every slot of @p sequence_tagged. */
    void emitSequenceFill(llvm::Value* sequence_tagged, llvm::Value* tagged_value,
                          const char* who);

    // === Object Header Field Offsets (ADR-0012 Stage 3 Funnel) ===
    //
    // Single source of truth for negative byte offsets from a heap payload
    // pointer back into the preceding object header. Under ABI v1 (8-byte
    // header), returns -8/-7/-6/-4 (byte-identical IR). Under ABI v2 (32-byte
    // header), returns the statically pinned offsets from memory_abi_v2.h.
    enum class ObjectHeaderField {
        Subtype,
        Flags,
        RefCount,
        Size,
        LayoutId,
        ObjectId,
        Home,
        Aux
    };

    static constexpr int64_t headerFieldOffset(ObjectHeaderField field) {
#if ESHKOL_MEMORY_ABI_ACTIVE == ESHKOL_MEMORY_ABI_V2
        constexpr int64_t hdr_size = static_cast<int64_t>(sizeof(eshkol_object_header_v2_t));
        switch (field) {
            case ObjectHeaderField::Size:     return static_cast<int64_t>(offsetof(eshkol_object_header_v2_t, payload_size)) - hdr_size;
            case ObjectHeaderField::LayoutId: return static_cast<int64_t>(offsetof(eshkol_object_header_v2_t, layout_id)) - hdr_size;
            case ObjectHeaderField::Subtype:  return static_cast<int64_t>(offsetof(eshkol_object_header_v2_t, subtype)) - hdr_size;
            case ObjectHeaderField::Flags:    return static_cast<int64_t>(offsetof(eshkol_object_header_v2_t, flags)) - hdr_size;
            case ObjectHeaderField::ObjectId: return static_cast<int64_t>(offsetof(eshkol_object_header_v2_t, object_id)) - hdr_size;
            case ObjectHeaderField::Home:     return static_cast<int64_t>(offsetof(eshkol_object_header_v2_t, home)) - hdr_size;
            case ObjectHeaderField::Aux:      return static_cast<int64_t>(offsetof(eshkol_object_header_v2_t, aux)) - hdr_size;
            case ObjectHeaderField::RefCount: return static_cast<int64_t>(offsetof(eshkol_object_header_v2_t, aux)) - hdr_size;
        }
#else
        constexpr int64_t hdr_size = static_cast<int64_t>(sizeof(eshkol_object_header_t));
        switch (field) {
            case ObjectHeaderField::Subtype:  return static_cast<int64_t>(offsetof(eshkol_object_header_t, subtype)) - hdr_size;
            case ObjectHeaderField::Flags:    return static_cast<int64_t>(offsetof(eshkol_object_header_t, flags)) - hdr_size;
            case ObjectHeaderField::RefCount: return static_cast<int64_t>(offsetof(eshkol_object_header_t, ref_count)) - hdr_size;
            case ObjectHeaderField::Size:     return static_cast<int64_t>(offsetof(eshkol_object_header_t, size)) - hdr_size;
            case ObjectHeaderField::LayoutId:
            case ObjectHeaderField::ObjectId:
            case ObjectHeaderField::Home:
            case ObjectHeaderField::Aux:      return -hdr_size;
        }
#endif
        return -8;
    }

    // === Region Write Barrier (ESH-0214c) ===

    /**
     * Emit a region write barrier for a value about to be stored into a
     * longer-lived destination (vector-set!/set-car!/set-cdr!/hash-table-set!/
     * global set!). Returns the (possibly deep-promoted) tagged value to store.
     *
     * The value is spilled to an entry-block alloca and routed through the
     * runtime helper eshkol_region_write_barrier_into, whose fast path (no
     * active region) is a single thread-local load + branch. If a region is
     * active and @p tagged_value points into a region strictly inner than the
     * one owning @p dst_ptr, its reachable in-region subgraph is evacuated into
     * the surviving arena so it does not dangle after region_pop.
     *
     * @param dst_ptr      Address of the container/slot being written (used only
     *                     to locate the destination's owning region).
     * @param tagged_value The value being stored (must be taggedValueType()).
     * @return             The value to store (barriered when necessary).
     */
    llvm::Value* emitRegionWriteBarrier(llvm::Value* dst_ptr,
                                        llvm::Value* tagged_value,
                                        const char* runtime_fn =
                                            "eshkol_region_write_barrier_into");

    /**
     * Slot form of emitRegionWriteBarrier for a store whose exact destination
     * slot is known (vector-set! on a Scheme vector, set-car!, set-cdr!).
     * Calls eshkol_region_write_barrier_slot_into, which defers promotion of a
     * region object to the release of its region, so the stored object keeps
     * its identity while the region is live.
     *
     * @param dst_ptr      Data pointer of the container.
     * @param slot_ptr     Address of the tagged slot the result is stored into.
     * @param tagged_value The value being stored (must be taggedValueType()).
     * @return             The value to store into @p slot_ptr.
     */
    llvm::Value* emitRegionWriteBarrierSlot(llvm::Value* dst_ptr,
                                            llvm::Value* slot_ptr,
                                            llvm::Value* tagged_value);

    // === Runtime Guard Failure (catchable raise) ===

    /**
     * Emit a catchable runtime error and terminate the current basic block.
     *
     * This is the ONLY sanctioned way to close a guard's failure block.
     *
     * A guard must never end in a bare `unreachable`, and must never make its
     * diagnostic conditional on a function lookup that can fail. The historic
     * idiom in this backend was
     *
     *     llvm::Function* pf = ctx_.lookupFunction("printf");
     *     llvm::Function* ef = ctx_.lookupFunction("exit");
     *     if (pf && ef) { ...print...; call exit(1); }
     *     builder.CreateUnreachable();
     *
     * `printf` and `exit` are never registered in this class's function table
     * (defineFunction is only ever called for eshkol_* runtime helpers,
     * hash-table, parallel and tensorcore symbols), so both lookups always
     * returned nullptr, the failure block compiled to a bare `unreachable`, and
     * LLVM correctly concluded the guarded condition was impossible and DELETED
     * THE BRANCH. Guards written that way exist in the source and not in the
     * binary — several were protecting out-of-bounds accesses.
     *
     * Raising through the runtime instead keeps the failure block live (the call
     * has side effects, so the branch cannot be folded away), reports through
     * the same channel as every other runtime error, and is catchable by
     * `guard`.
     *
     * Leaves the insert point on the (now terminated) failure block; the caller
     * is responsible for setting the insert point to its success block, exactly
     * as with the old idiom.
     *
     * @param message Diagnostic text. Copied by the runtime.
     */
    void emitRaise(const char* message);

    /**
     * Continue after an unconditional no-return emission.
     *
     * emitRaise() closes the failure block of a guard, and its caller seats
     * the builder on the guard's success block. A no-return emission with no
     * success block (raise, error, exit, an operand that can never satisfy
     * its operation) is the other shape: the caller that asked for the form
     * still lowers the rest of the enclosing expression. This seats the
     * builder on a fresh block of the current function with no predecessors
     * and returns it, so that IR is unreachable and well formed. It is the
     * only sanctioned way to return to a caller after such an emission; see
     * eshkol/backend/noreturn_blocks.h.
     */
    llvm::BasicBlock* continueAfterNoReturn(const char* name = "post_noreturn_dead");

    /**
     * printf-style variant of emitRaise() for diagnostics that need to report a
     * runtime value (an actual tensor rank, a mismatched dimension, ...).
     *
     * The message is rendered with snprintf into a fixed-size entry-block
     * buffer and then raised, so the formatted text is as informative as the
     * printf the old dead idiom intended to emit, while still being catchable.
     *
     * @param format printf format string (keep the rendering under 256 bytes;
     *               longer output is truncated, never overflowed).
     * @param args   Format arguments, already in C-variadic-compatible LLVM
     *               types (i64 for %lld, i32 for %d, ptr for %s).
     */
    void emitRaiseFmt(const char* format, llvm::ArrayRef<llvm::Value*> args);

    /** Raise the reserved allocation condition before initializing a null result. */
    void emitConstructorAllocationCheck(llvm::Value* pointer);

    // === Global Variables (Arena, AD State) ===

    /** Get/set the global arena variable */
    llvm::GlobalVariable* globalArena() { return global_arena_; }
    void setGlobalArena(llvm::GlobalVariable* arena) { global_arena_ = arena; }

    // Allocation sites must query the calling thread. Returning the old
    // process-global slot here would make a nested region on one worker
    // visible to another worker.
    llvm::Value* currentArena() {
        llvm::FunctionType* type = llvm::FunctionType::get(ptrType(), {}, false);
        llvm::FunctionCallee accessor = module_.getOrInsertFunction(
            "eshkol_current_arena", type);
        return builder_.CreateCall(accessor, {}, "arena");
    }

    /**
     * Single accessor for "the arena that allocations should currently target".
     *
     * Every allocating codegen site is expected to read the live arena pointer
     * through this slot rather than baking in __global_arena directly. Today the
     * slot IS the __global_arena GlobalVariable: (with-region ...) and parallel
     * workers temporarily overwrite its stored value with a region / per-thread
     * sub-arena so that all ~200 arena_allocate* sites transparently retarget,
     * and restore it on exit. Funneling through one accessor keeps any future
     * allocating op from re-baking the region / thread bypass (ESH-0039).
     */
    llvm::GlobalVariable* currentArenaPtr() { return global_arena_; }

    /** Get/set arena scope depth */
    size_t arenaScopeDepth() const { return arena_scope_depth_; }
    void setArenaScopeDepth(size_t depth) { arena_scope_depth_ = depth; }
    void incrementArenaScopeDepth() { ++arena_scope_depth_; }
    void decrementArenaScopeDepth() { if (arena_scope_depth_ > 0) --arena_scope_depth_; }

    // === AD (Automatic Differentiation) State ===

    /** Get/set the global i1 flag that is true while forward- or reverse-mode
     *  AD instrumentation is active, so numeric ops know to record onto the tape. */
    llvm::GlobalVariable* adModeActive() { return ad_mode_active_; }
    void setAdModeActive(llvm::GlobalVariable* var) { ad_mode_active_ = var; }

    /** Get/set the global pointer to the AD tape currently being recorded to
     *  (reverse-mode). Saved/restored around nested gradient/derivative calls. */
    llvm::GlobalVariable* currentAdTape() { return current_ad_tape_; }
    void setCurrentAdTape(llvm::GlobalVariable* var) { current_ad_tape_ = var; }

    /** Get/set the global stack of saved AD tapes used to restore
     *  currentAdTape() when a nested differentiation call returns. */
    llvm::GlobalVariable* adTapeStack() { return ad_tape_stack_; }
    void setAdTapeStack(llvm::GlobalVariable* var) { ad_tape_stack_ = var; }

    /** Get/set the global counter tracking how many tapes are pushed on
     *  adTapeStack(), i.e. the current AD nesting depth. */
    llvm::GlobalVariable* adTapeDepth() { return ad_tape_depth_; }
    void setAdTapeDepth(llvm::GlobalVariable* var) { ad_tape_depth_ = var; }

    // ESH-0070: runtime forward-mode perturbation level. Counts the number of
    // forward-mode derivative/gradient operations currently live on the call
    // stack so that a nested derivative — whether lexically nested OR reached
    // through a function call / named-let TCO loop — seeds a DISTINCT
    // perturbation slot (e1 at level 0, e2 at level 1). Pushed/popped at
    // runtime around each forward-mode call, so it is invariant under TCO.
    llvm::GlobalVariable* adPertLevel() { return ad_pert_level_; }
    void setAdPertLevel(llvm::GlobalVariable* var) { ad_pert_level_ = var; }
    // ESH-0190 P5: Taylor-tower differentiation context globals.
    llvm::GlobalVariable* adTowerActive() { return ad_tower_active_; }
    void setAdTowerActive(llvm::GlobalVariable* var) { ad_tower_active_ = var; }
    llvm::GlobalVariable* adTowerOrder() { return ad_tower_order_; }
    void setAdTowerOrder(llvm::GlobalVariable* var) { ad_tower_order_ = var; }

    // Double backward support
    llvm::GlobalVariable* outerAdNodeStorage() { return outer_ad_node_storage_; }
    void setOuterAdNodeStorage(llvm::GlobalVariable* var) { outer_ad_node_storage_ = var; }

    llvm::GlobalVariable* outerAdNodeToInner() { return outer_ad_node_to_inner_; }
    void setOuterAdNodeToInner(llvm::GlobalVariable* var) { outer_ad_node_to_inner_ = var; }

    llvm::GlobalVariable* outerGradAccumulator() { return outer_grad_accumulator_; }
    void setOuterGradAccumulator(llvm::GlobalVariable* var) { outer_grad_accumulator_ = var; }

    llvm::GlobalVariable* innerVarNodePtr() { return inner_var_node_ptr_; }
    void setInnerVarNodePtr(llvm::GlobalVariable* var) { inner_var_node_ptr_ = var; }

    llvm::GlobalVariable* gradientXDegree() { return gradient_x_degree_; }
    void setGradientXDegree(llvm::GlobalVariable* var) { gradient_x_degree_ = var; }

    // N-dimensional derivatives
    llvm::GlobalVariable* outerAdNodeStack() { return outer_ad_node_stack_; }
    void setOuterAdNodeStack(llvm::GlobalVariable* var) { outer_ad_node_stack_ = var; }

    llvm::GlobalVariable* outerAdNodeDepth() { return outer_ad_node_depth_; }
    void setOuterAdNodeDepth(llvm::GlobalVariable* var) { outer_ad_node_depth_ = var; }

    // === Current Source Location (for runtime error prefixes, v1.3) ===
    // The main codegen keeps these in sync with the AST node it is lowering
    // (file path + the failing expression's line/column). Sub-codegens such
    // as ArithmeticCodegen read them to emit a runtime error-location call
    // so type errors carry a "file:line:col:" prefix.
    const std::string& currentSourceFile() const { return current_source_file_; }
    uint32_t currentSourceLine() const { return current_source_line_; }
    uint32_t currentSourceColumn() const { return current_source_column_; }
    void setCurrentSourceLocation(const std::string& file, uint32_t line, uint32_t column) {
        current_source_file_ = file;
        current_source_line_ = line;
        current_source_column_ = column;
        eshkol_set_diagnostic_source_location(current_source_file_.c_str(),
                                               current_source_line_,
                                               current_source_column_);
    }

    // === Runtime-valued source-location override (LE-19) ===
    // The location above is a COMPILE-TIME constant, which is correct only
    // while the code being emitted belongs to exactly one source position.
    // It is wrong inside a helper that is emitted ONCE per module and called
    // from every site of an operator -- the out-lined numeric-tower dispatch
    // `__eshkol_arith_{add,sub,mul,div}` (ESH-0103) is exactly that. Baking a
    // constant location into its error branches makes every arithmetic type
    // error in the program report whichever site happened to emit the helper
    // first, so a failure at one call site was reported at another (typically
    // the body of the first function that used the operator).
    //
    // While such a helper's body is being emitted, the helper's own
    // file/line/column PARAMETERS are installed here, and the error-location
    // emitters use them instead of constants. `owner` is the function those
    // Values belong to: an emitter must never reference an Argument of another
    // function, so the override is consulted only while emitting into `owner`.
    struct SourceLocationOverride {
        llvm::Value* file = nullptr;
        llvm::Value* line = nullptr;
        llvm::Value* column = nullptr;
        llvm::Function* owner = nullptr;
    };
    void setSourceLocationOverride(llvm::Value* file, llvm::Value* line,
                                   llvm::Value* column, llvm::Function* owner) {
        source_location_override_ = {file, line, column, owner};
    }
    void clearSourceLocationOverride() { source_location_override_ = {}; }
    const SourceLocationOverride& sourceLocationOverride() const {
        return source_location_override_;
    }
    /** True when an override is installed AND the builder is currently
     *  emitting into the function that owns its Values. */
    bool sourceLocationOverrideUsable() const {
        if (!source_location_override_.owner) return false;
        llvm::BasicBlock* bb = builder_.GetInsertBlock();
        return bb && bb->getParent() == source_location_override_.owner;
    }

    // A sub-codegen can discover a fatal source error while lowering an
    // operation.  Keep that state in the shared context so the owning
    // compiler rejects the module even when the operation was synthesized
    // after parsing and therefore never passed through the frontend check.
    void markFatalCodegenError() { fatal_codegen_error_ = true; }
    bool hasFatalCodegenError() const { return fatal_codegen_error_; }

    // === Mode Flags ===

    /** Get/set whether the module is being compiled as a library (no
     *  standalone entry point; exported symbols keep external linkage). */
    bool isLibraryMode() const { return library_mode_; }
    void setLibraryMode(bool mode) { library_mode_ = mode; }

    /** Get/set whether code is being generated for incremental REPL
     *  evaluation, which affects global storage naming/linkage decisions. */
    bool isReplMode() const { return repl_mode_; }
    void setReplMode(bool mode) { repl_mode_ = mode; }

    /** Get/set the name-mangling prefix applied to this module's globals,
     *  used to disambiguate symbols across separately loaded modules. */
    const std::string& modulePrefix() const { return module_prefix_; }
    void setModulePrefix(const std::string& prefix) { module_prefix_ = prefix; }

    // === Builtin Function Declarations ===
    // These are set during initialization and used throughout codegen

    /** Get/set the declaration for `eshkol_deep_equal`, the runtime helper
     *  implementing structural (deep) equality over tagged values. */
    llvm::Function* deepEqualFunc() { return deep_equal_func_; }
    void setDeepEqualFunc(llvm::Function* func) { deep_equal_func_ = func; }

    /** Get/set the declaration for `eshkol_display_value`, the runtime
     *  helper that prints a tagged value (used by display/write). */
    llvm::Function* displayValueFunc() { return display_value_func_; }
    void setDisplayValueFunc(llvm::Function* func) { display_value_func_ = func; }

    /** Get/set the declaration for `eshkol_lambda_registry_init`, which
     *  initializes the runtime registry mapping lambda function pointers to
     *  their originating s-expression (used for eq?/display on closures). */
    llvm::Function* lambdaRegistryInitFunc() { return lambda_registry_init_func_; }
    void setLambdaRegistryInitFunc(llvm::Function* func) { lambda_registry_init_func_ = func; }

    /** Get/set the declaration for `eshkol_lambda_registry_add`, which
     *  registers a (function pointer, s-expression pointer, name) entry. */
    llvm::Function* lambdaRegistryAddFunc() { return lambda_registry_add_func_; }
    void setLambdaRegistryAddFunc(llvm::Function* func) { lambda_registry_add_func_ = func; }

    /** Get/set the declaration for `eshkol_lambda_registry_lookup`, which
     *  resolves a function pointer back to its registered s-expression
     *  pointer (or 0 if not found). */
    llvm::Function* lambdaRegistryLookupFunc() { return lambda_registry_lookup_func_; }
    void setLambdaRegistryLookupFunc(llvm::Function* func) { lambda_registry_lookup_func_ = func; }

    // List operation helpers
    llvm::Function* lengthImplFunc() { return length_impl_func_; }
    void setLengthImplFunc(llvm::Function* func) { length_impl_func_ = func; }

    llvm::Function* appendImplFunc() { return append_impl_func_; }
    void setAppendImplFunc(llvm::Function* func) { append_impl_func_ = func; }

    llvm::Function* reverseImplFunc() { return reverse_impl_func_; }
    void setReverseImplFunc(llvm::Function* func) { reverse_impl_func_ = func; }

    llvm::Function* listRefImplFunc() { return list_ref_impl_func_; }
    void setListRefImplFunc(llvm::Function* func) { list_ref_impl_func_ = func; }

    llvm::Function* listTailImplFunc() { return list_tail_impl_func_; }
    void setListTailImplFunc(llvm::Function* func) { list_tail_impl_func_ = func; }

    llvm::Function* displayTensorRecursiveFunc() { return display_tensor_recursive_func_; }
    void setDisplayTensorRecursiveFunc(llvm::Function* func) { display_tensor_recursive_func_ = func; }

private:
    /**
     * Shared tail of emitRaise()/emitRaiseFmt(): build an exception carrying
     * @p message_ptr, raise it, and terminate the block.
     */
    void emitRaiseWithMessagePtr(llvm::Value* message_ptr);

    /** Spill a tagged value to an entry-block slot and return its address. */
    llvm::Value* spillTaggedToEntrySlot(llvm::Value* tagged_value, const char* name);

    // LLVM infrastructure (references, not owned)
    llvm::LLVMContext& context_;
    llvm::Module& module_;
    llvm::IRBuilder<>& builder_;

    // Our modules (references, not owned)
    TypeSystem& types_;
    FunctionCache& funcs_;
    MemoryCodegen& memory_;

    // HoTT type environment (owned)
    hott::TypeEnvironment hott_types_;

    // Symbol tables
    std::vector<std::unordered_map<std::string, llvm::Value*>> scope_stack_;
    std::unordered_map<std::string, llvm::Value*> global_symbols_;
    std::unordered_map<std::string, llvm::Function*> function_table_;

    // Function metadata
    std::unordered_map<std::string, std::pair<uint64_t, bool>> variadic_info_;
    std::unordered_map<std::string, std::vector<std::string>> function_captures_;
    std::unordered_map<std::string, std::string> functions_returning_lambda_;

    // String interning
    std::unordered_map<std::string, llvm::GlobalVariable*> interned_strings_;
    std::unordered_map<std::string, llvm::Value*> headered_strings_;  // Strings with headers

    // Current function context
    llvm::Function* current_function_ = nullptr;
    llvm::BasicBlock* main_entry_ = nullptr;

    // Global variables
    llvm::GlobalVariable* global_arena_ = nullptr;
    size_t arena_scope_depth_ = 0;

    // AD state
    llvm::GlobalVariable* ad_mode_active_ = nullptr;
    llvm::GlobalVariable* current_ad_tape_ = nullptr;
    llvm::GlobalVariable* ad_tape_stack_ = nullptr;
    llvm::GlobalVariable* ad_tape_depth_ = nullptr;
    llvm::GlobalVariable* ad_pert_level_ = nullptr;  // ESH-0070 forward-mode perturbation level
    llvm::GlobalVariable* ad_tower_active_ = nullptr; // ESH-0190 P5: Taylor-tower diff depth
    llvm::GlobalVariable* ad_tower_order_ = nullptr;  // ESH-0190 P5: current tower order
    llvm::GlobalVariable* outer_ad_node_storage_ = nullptr;
    llvm::GlobalVariable* outer_ad_node_to_inner_ = nullptr;
    llvm::GlobalVariable* outer_grad_accumulator_ = nullptr;
    llvm::GlobalVariable* inner_var_node_ptr_ = nullptr;
    llvm::GlobalVariable* gradient_x_degree_ = nullptr;
    llvm::GlobalVariable* outer_ad_node_stack_ = nullptr;
    llvm::GlobalVariable* outer_ad_node_depth_ = nullptr;

    // Current source location (for runtime error "file:line:col:" prefixes)
    std::string current_source_file_;
    uint32_t current_source_line_ = 0;
    uint32_t current_source_column_ = 0;
    SourceLocationOverride source_location_override_;
    bool fatal_codegen_error_ = false;

    // Mode flags
    bool library_mode_ = false;
    bool repl_mode_ = false;
    std::string module_prefix_;

    // Builtin function declarations
    llvm::Function* deep_equal_func_ = nullptr;
    llvm::Function* display_value_func_ = nullptr;
    llvm::Function* lambda_registry_init_func_ = nullptr;
    llvm::Function* lambda_registry_add_func_ = nullptr;
    llvm::Function* lambda_registry_lookup_func_ = nullptr;
    llvm::Function* length_impl_func_ = nullptr;
    llvm::Function* append_impl_func_ = nullptr;
    llvm::Function* reverse_impl_func_ = nullptr;
    llvm::Function* list_ref_impl_func_ = nullptr;
    llvm::Function* list_tail_impl_func_ = nullptr;
    llvm::Function* display_tensor_recursive_func_ = nullptr;
};

} // namespace eshkol

#endif // ESHKOL_LLVM_BACKEND_ENABLED
#endif // ESHKOL_BACKEND_CODEGEN_CONTEXT_H
