// Copyright (C) tsotchke
// SPDX-License-Identifier: MIT
#include "llvm_codegen_tu_prelude.h"
#include <llvm/IR/MDBuilder.h>
#include <eshkol/core/runtime.h>
#define g_repl_mode_enabled (::eshkol::llvm_codegen_detail::replModeEnabled())
#define g_repl_mutex (::eshkol::llvm_codegen_detail::replMutex())
#define g_repl_function_addresses (::eshkol::llvm_codegen_detail::replFunctionAddresses())
#define g_repl_function_arities (::eshkol::llvm_codegen_detail::replFunctionArities())
#define g_repl_lambda_names (::eshkol::llvm_codegen_detail::replLambdaNames())
#define g_repl_private_symbols (::eshkol::llvm_codegen_detail::replPrivateSymbols())
#define g_repl_native_c_functions (::eshkol::llvm_codegen_detail::replNativeCFunctions())
#define g_repl_lambda_captures (::eshkol::llvm_codegen_detail::replLambdaCaptures())
#define g_repl_symbol_addresses (::eshkol::llvm_codegen_detail::replSymbolAddresses())
#define g_repl_variadic_functions (::eshkol::llvm_codegen_detail::replVariadicFunctions())
#define g_repl_user_variable_names (::eshkol::llvm_codegen_detail::replUserVariableNames())
#define g_repl_user_function_names (::eshkol::llvm_codegen_detail::replUserFunctionNames())
#define replVarStorageSymbolName ::eshkol::llvm_codegen_detail::replGlobalStorageSymbolNameLocked
using eshkol::llvm_codegen_detail::replGlobalStorageSymbolNameLocked;

#ifdef ESHKOL_LLVM_BACKEND_ENABLED
using namespace llvm;
using namespace eshkol;
namespace {
using eshkol::llvm_codegen_detail::coerceCallArgIntegerTypes;
using eshkol::llvm_codegen_detail::coerceIntegerBinaryOperandTypes;
using eshkol::llvm_codegen_detail::normalizeDebugLocations;
using eshkol::llvm_codegen_detail::isLambdaName;
using eshkol::llvm_codegen_detail::publicDefinitionLinkage;
using eshkol::llvm_codegen_detail::mangleSchemeFunctionLinkerName;
using eshkol::llvm_codegen_detail::sexprGlobalLinkage;
using eshkol::llvm_codegen_detail::optimizeModule;
using eshkol::llvm_codegen_detail::deadStripWasmModule;
using eshkol::llvm_codegen_detail::getCodeGenOptLevel;
}
#define g_debug_source_filename (::eshkol::llvm_codegen_detail::debugSourceFilename())
#define g_debug_source_directory (::eshkol::llvm_codegen_detail::debugSourceDirectory())
#define g_source_filepath (::eshkol::llvm_codegen_detail::sourceFilepath())
#define g_source_text (::eshkol::llvm_codegen_detail::sourceText())
#define g_source_hostpath (::eshkol::llvm_codegen_detail::sourceHostpath())
#define g_emit_debug_info (::eshkol::llvm_codegen_detail::emitDebugInfo())
#define g_uses_stdlib (::eshkol::llvm_codegen_detail::usesStdlib())
#define g_optimization_level (::eshkol::llvm_codegen_detail::optimizationLevel())
#define pending_lambda_sexprs (::eshkol::llvm_codegen_detail::pendingLambdaSExprs())
#define lambda_sexpr_map (::eshkol::llvm_codegen_detail::lambdaSExprMap())
#define lambda_ast_to_name (::eshkol::llvm_codegen_detail::lambdaAstToName())
#define codegen_error_at ::eshkol::llvm_codegen_detail::codegenErrorAt
#define getModuleTargetTriple eshkolGetModuleTargetTriple

static EshkolTagSet ascriptionTags(const hott_type_expr_t* type) {
    if (!type) return 0;
    switch (type->kind) {
        case HOTT_TYPE_SUM:
            return ascriptionTags(type->sum.left) | ascriptionTags(type->sum.right);
        case HOTT_TYPE_NUMBER: return eshkol_ground_type_tags("number");
        case HOTT_TYPE_ARROW:
        case HOTT_TYPE_DEPENDENT: return eshkol_ground_type_tags("procedure");
        case HOTT_TYPE_PRODUCT:
        case HOTT_TYPE_SIGMA:
        case HOTT_TYPE_PAIR: return eshkol_ground_type_tags("pair");
        case HOTT_TYPE_LIST: return eshkol_ground_type_tags("list");
        case HOTT_TYPE_VECTOR: return eshkol_ground_type_tags("vector");
        case HOTT_TYPE_TENSOR: return eshkol_ground_type_tags("tensor");
        case HOTT_TYPE_FORALL: return ascriptionTags(type->forall.body);
        case HOTT_TYPE_REFINE: return ascriptionTags(type->refine.base);
        case HOTT_TYPE_APP: return eshkol_ground_type_tags(type->app.head);
        default: return eshkol_ground_type_tags(hott_type_to_string(type));
    }
}

Value* EshkolLLVMCodeGen::languageCoverageString(const std::string& value) {
        auto it = coverage_string_cache_.find(value);
        if (it != coverage_string_cache_.end()) {
            return it->second;
        }
        Value* ptr = eshkol::llvm_compat::createGlobalString(*builder,
            value, "eshkol_language_coverage_string");
        coverage_string_cache_.emplace(value, ptr);
        return ptr;
    }

bool EshkolLLVMCodeGen::canEmitCoverageHooks(Function* function) const {
        return language_coverage_enabled_ && !freestanding_codegen_ &&
               !freestanding_kernel_codegen_ && function &&
               !no_alloc_functions_.count(function) &&
               !interrupt_functions_.count(function);
    }

void EshkolLLVMCodeGen::emitLanguageCoverage(const eshkol_ast_t* ast) {
        if (!language_coverage_enabled_ || !ast || ast->type != ESHKOL_OP) {
            return;
        }

        const char* source_path =
            g_source_filepath.empty() ? "<unknown>" : g_source_filepath.c_str();
        eshkol_language_coverage_codegen(
            source_path,
            ast->line,
            ast->column,
            static_cast<uint32_t>(ast->operation.op));

        BasicBlock* site_block = builder->GetInsertBlock();
        if (!site_block || !site_block->getParent() ||
            eshkol::llvm_compat::terminatorOrNull(site_block)) {
            return;
        }
        Function* site_function = site_block->getParent();
        if (!canEmitCoverageHooks(site_function)) return;
        Module& site_module = *site_function->getParent();

        Type* void_type = Type::getVoidTy(*context);
        Type* ptr_type = PointerType::getUnqual(*context);
        Type* i8_type = Type::getInt8Ty(*context);
        Type* i32_type = Type::getInt32Ty(*context);
        Value* source = languageCoverageString(source_path);
        Value* line = ConstantInt::get(i32_type, ast->line);
        Value* column = ConstantInt::get(i32_type, ast->column);
        Value* operation = ConstantInt::get(
            i32_type, static_cast<uint32_t>(ast->operation.op));

        // First-execution guard (the SanitizerCoverage guard pattern).
        //
        // The runtime writes a record only the first time a site executes,
        // so every later call into it is pure overhead; in a hot loop that
        // was one call per iteration. Each emitted site therefore owns a
        // private i8 guard in the module that holds the site. Private
        // linkage keeps guards from ever colliding across AOT objects, JIT
        // and REPL modules, or --shared-lib builds. After the first
        // execution a site costs one load and one predicted branch.
        //
        // The load/store pair is deliberately unsynchronised: two threads
        // can both observe 0 and both enter the hooks. That race is benign,
        // because the runtime still deduplicates every record, so it can
        // only cost a redundant hook call, never a lost or duplicated record.
        //
        // The builder ends in a fresh, unterminated continuation block, so
        // the node's own codegen proceeds as it did when the hooks were
        // emitted inline. Callers read GetInsertBlock() after codegen for
        // PHI incoming edges, and allocas go through entry-block builders.
        auto* guard = new GlobalVariable(
            site_module, i8_type, /*isConstant=*/false,
            GlobalValue::PrivateLinkage, ConstantInt::get(i8_type, 0),
            "eshkol_language_coverage_guard");
        Value* seen = builder->CreateLoad(i8_type, guard, "coverage_seen");
        Value* first_execution = builder->CreateICmpEQ(
            seen, ConstantInt::get(i8_type, 0), "coverage_first");
        BasicBlock* record_block =
            BasicBlock::Create(*context, "coverage_record", site_function);
        BasicBlock* resume_block =
            BasicBlock::Create(*context, "coverage_resume", site_function);
        builder->CreateCondBr(
            first_execution, record_block, resume_block,
            MDBuilder(*context).createBranchWeights(1, (1U << 20) - 1));

        builder->SetInsertPoint(record_block);
        builder->CreateStore(ConstantInt::get(i8_type, 1), guard);

        FunctionCallee op_hook = site_module.getOrInsertFunction(
            "eshkol_language_coverage_exec_op",
            FunctionType::get(void_type,
                              {ptr_type, i32_type, i32_type, i32_type},
                              false));
        builder->CreateCall(op_hook, {source, line, column, operation});

        if (ast->operation.op == ESHKOL_CALL_OP &&
            ast->operation.call_op.func &&
            ast->operation.call_op.func->type == ESHKOL_VAR &&
            ast->operation.call_op.func->variable.id &&
            *ast->operation.call_op.func->variable.id) {
            Value* name = languageCoverageString(
                ast->operation.call_op.func->variable.id);
            FunctionCallee call_hook = site_module.getOrInsertFunction(
                "eshkol_language_coverage_exec_call",
                FunctionType::get(void_type,
                                  {ptr_type, i32_type, i32_type, ptr_type},
                                  false));
            builder->CreateCall(call_hook, {source, line, column, name});
        }

        builder->CreateBr(resume_block);
        builder->SetInsertPoint(resume_block);
    }

Value* EshkolLLVMCodeGen::codegenAST(const eshkol_ast_t* ast) {
        // Code generation rides on heap continuation frames, so nesting costs
        // no native stack — except where a caller re-enters it synchronously,
        // as the call-result and quoted-data paths do. A CODE form nests as
        // deeply as the reader could read it, and reading has no depth limit,
        // so this driver asks for stack headroom and refuses in words rather
        // than descending past its bound. Quoted DATA does not reach here
        // deeply: its spine is flattened before anything is emitted.
        if (!eshkol_stack_headroom_ok()) {
            char message[320];
            eshkol_reader_depth_message("generating code for a nested expression",
                                        eshkol_reader_max_pass_depth(),
                                        message, sizeof(message));
            codegen_error_at(ast, "expression nesting too deep: %s", message);
            return nullptr;
        }
        return codegenASTTask(ast).run();
    }

// Resolve a held reference at use time. The runtime only consults maps for
// pointer-bearing tags while a region is active. Keep scalar payloads and
// the remaining tag fields intact, including exactness and AD metadata.
namespace eshkol::llvm_codegen_detail {
Value* resolveRegionAlias(IRBuilder<>& b, Module& module, Type* tagged, Value* value) {
    if (!value || value->getType() != tagged || isa<Constant>(value) ||
        eshkol::llvm_compat::terminatorOrNull(b.GetInsertBlock())) return value;
    auto resolve = module.getOrInsertFunction("eshkol_region_resolve_payload",
        FunctionType::get(b.getInt64Ty(), {b.getInt64Ty(), b.getInt32Ty()}, false));
    Value* tag = b.CreateZExt(b.CreateExtractValue(value, {0}), b.getInt32Ty());
    Value* data = b.CreateExtractValue(value, {4});
    Value* current = b.CreateCall(resolve, {data, tag}, "region_alias");
    return b.CreateInsertValue(value, current, {4});
}

} // namespace eshkol::llvm_codegen_detail
using eshkol::llvm_codegen_detail::resolveRegionAlias;

ContinuationTask<Value*> EshkolLLVMCodeGen::codegenASTTask(const eshkol_ast_t* ast) {
        if (!ast || codegen_depth_exceeded_) co_return nullptr;

        const bool new_depth_level = (ast != codegen_depth_ast_);
        const size_t pass_depth_budget = eshkol_reader_max_pass_depth();
        if (new_depth_level && pass_depth_budget != 0 &&
            codegen_ast_depth_ >= pass_depth_budget) {
            codegen_depth_exceeded_ = true;
            char message[320];
            eshkol_reader_depth_message("generating code for a nested expression",
                                        pass_depth_budget, message, sizeof(message));
            eshkol_error("expression nesting too deep: %s", message);
            markFatalCodegenError();
            co_return nullptr;
        }
        struct ScopedAstDepth {
            size_t& depth;
            const eshkol_ast_t*& current;
            const eshkol_ast_t* prev;
            bool counted;
            ScopedAstDepth(size_t& d, const eshkol_ast_t*& c, const eshkol_ast_t* n, bool b)
                : depth(d), current(c), prev(c), counted(b) {
                if (counted) ++depth;
                current = n;
            }
            ~ScopedAstDepth() {
                current = prev;
                if (counted) --depth;
            }
        } ast_depth_guard(codegen_ast_depth_, codegen_depth_ast_, ast, new_depth_level);

        // ADR-0000 Stage 1: resolve this node's location through the
        // NodeId -> SourceSpan substrate rather than by reading location
        // fields off the node.
        //
        // This is the first consumer moved onto the substrate, and it is the
        // diagnostics path on purpose: it is where a location is either right
        // or actively misleading, and it is the path ESH-0364 and ESH-0365
        // both landed on. What changes is WHERE the answer comes from. What
        // does not change is the answer: the span was recorded by the parser
        // from the same token that set `line`/`column`, so every location this
        // emits is identical to the one it emitted before — the substrate is
        // additive, and this consumer proves it is real by depending on it.
        //
        // The difference the substrate makes is structural. Today a node's
        // FILE is knowable only for top-level forms (`source_file_id` is
        // stamped there and nowhere else) and every inner node borrows the
        // ambient context of whatever traversal reached it. In the span table
        // every node the parser stamped carries its own file, so the answer
        // stops depending on the traversal. The fallback below keeps the
        // ambient-inheritance behaviour exactly for nodes the substrate does
        // not know — a node synthesized after parsing, or one carrying a
        // garbage id the tag check rejected.
        eshkol_source_span_t span;
        const bool span_ok = eshkol_node_span_lookup(ast->node_id, &span);
        if (eshkol_node_identity_stats_enabled()) {
            eshkol_node_identity_record_lookup(
                span_ok,
                span_ok && span.start_line > 0,
                span_ok && span.has_extent);
        }

        // ESH-0364: adopt this form's originating file as the source context, so
        // `line`/`column` are reported against the file they were measured in.
        // Placed here rather than in the callers because generateLLVMIR walks the
        // top-level array from several loops (externs, function defines, global
        // defines) and createMainWrapper/createLibraryInitFunction walk it again
        // — one scope at the single entry point covers every one of them, and
        // any future walk, for free.
        ScopedAstProvenance provenance(
            (span_ok && span.file_id != 0) ? span.file_id : ast->source_file_id);

        // Update source location for error context
        const uint32_t src_line =
            (span_ok && span.start_line > 0) ? span.start_line : ast->line;
        const uint32_t src_column =
            (span_ok && span.start_line > 0) ? span.start_column : ast->column;
        if (src_line > 0) {
            current_source_line = src_line;
            current_source_column = src_column;
            // Mirror into CodegenContext so sub-codegens (e.g. ArithmeticCodegen)
            // can emit a "file:line:col:" prefix on runtime type errors.
            if (ctx_) {
                ctx_->setCurrentSourceLocation(g_source_filepath,
                                               src_line, src_column);
            }
        }

        // AST nodes built by hand while generating this node (desugarings
        // performed during codegen) are born with this node's location, or
        // with the nearest enclosing located node's when it has none.
        EshkolAstBirthLocationScope birth_location(src_line, src_column);

        // DWARF DEBUG INFO: Set source location on builder for subsequent
        // instructions. Always re-anchored to the function being emitted into --
        // a node with no line of its own must still not leave a location scoped
        // to a previously emitted function in place. See anchorDebugLocation.
        anchorDebugLocation(ast->line > 0 ? ast->line : 0,
                            ast->line > 0 ? ast->column : 0);

        emitLanguageCoverage(ast);

        switch (ast->type) {
            case ESHKOL_INVALID:
                // Invalid AST node - treat as null (empty list, etc.)
                eshkol_debug("codegenAST: ESHKOL_INVALID node, treating as null");
                co_return packNullToTaggedValue();

            case ESHKOL_UINT8:
            case ESHKOL_UINT16:
            case ESHKOL_UINT32:
            case ESHKOL_UINT64:
                // Handle unsigned integers - type 0 (UINT8) with value 0 often represents null
                if (ast->type == ESHKOL_UINT8 && ast->int64_val == 0) {
                    co_return packNullToTaggedValue();
                }
                co_return ConstantInt::get(int64_type, ast->int64_val);

            case ESHKOL_INT8:
            case ESHKOL_INT16:
            case ESHKOL_INT32:
            case ESHKOL_INT64:
                co_return ConstantInt::get(int64_type, ast->int64_val);
                
            case ESHKOL_DOUBLE:
                co_return ConstantFP::get(double_type, ast->double_val);
                
            case ESHKOL_STRING: {
                // String literals use internStringWithHeader to create globals with headers.
                // This allows consistent use of HEAP_PTR for all heap/string types.
                //
                // NUL PRESERVATION (#247): construct std::string with explicit
                // (ptr, len) so embedded NULs from `\0` / `\x00;` escapes
                // survive. Passing the raw `char*` would implicitly call
                // std::string(const char*) which uses strlen and truncates at
                // the first NUL — `(string-length "\0")` then returned 0
                // even though make-string preserved NULs correctly. The AST's
                // str_val.size includes a trailing NUL byte (parser.cpp:759),
                // so the actual payload length is size - 1.
                size_t payload_len = ast->str_val.size > 0 ? ast->str_val.size - 1 : 0;
                std::string str_data(ast->str_val.ptr, payload_len);
                Value* str_ptr = ctx_->internStringWithHeader(str_data, HEAP_SUBTYPE_STRING);
                co_return packPtrToTaggedValue(str_ptr, ESHKOL_VALUE_HEAP_PTR);
            }
                
            case ESHKOL_VAR: {
                Value* value = codegenVariable(ast);
                if (!freestanding_codegen_ && !wasm_codegen_)
                    value = resolveRegionAlias(*builder, *module, tagged_value_type, value);
                co_return value;
            }
                
            case ESHKOL_OP: {
                if (ast->operation.op == ESHKOL_DEFINE_OP) {
                    co_return codegenDefine(ast);
                }
                Value* result = co_await codegenOperationTask(&ast->operation);
                // A value loaded from a pair, vector or another procedure
                // may be an alias that predates a cross-region store.
                if (!freestanding_codegen_ && !wasm_codegen_ && ast->operation.op == ESHKOL_CALL_OP)
                    result = resolveRegionAlias(*builder, *module, tagged_value_type, result);
                co_return result;
            }
                
            case ESHKOL_CONS:
                co_return codegenConsCell(ast);
                
            case ESHKOL_TENSOR:
                co_return codegenTensor(ast);

            case ESHKOL_CHAR:
                co_return packCharToTaggedValue(
                    ConstantInt::get(int64_type, ast->int64_val));

            case ESHKOL_BOOL:
                // Boolean literals #t and #f - pack as ESHKOL_VALUE_BOOL
                co_return packBoolToTaggedValue(
                    ast->int64_val ? ConstantInt::getTrue(*context) : ConstantInt::getFalse(*context));

            case ESHKOL_NULL:
                co_return packNullToTaggedValue(); // null as properly tagged value

            case ESHKOL_SYMBOL:
                co_return packPtrToTaggedValue(
                    ctx_->internStringWithHeader(ast->str_val.ptr, HEAP_SUBTYPE_SYMBOL),
                    ESHKOL_VALUE_HEAP_PTR);

            case ESHKOL_BIGNUM_LITERAL: {
                // Integer literal too large for int64 — construct bignum at runtime
                Value* arena_ptr = getArenaPtr();
                Value* str_ptr = builder->CreateGlobalString(ast->str_val.ptr, "bignum_lit_str");
                Value* str_len = ConstantInt::get(int64_type, strlen(ast->str_val.ptr));

                // Declare eshkol_bignum_from_string if needed
                auto* fn_type = FunctionType::get(
                    PointerType::getUnqual(*context),       // returns eshkol_bignum_t*
                    {PointerType::getUnqual(*context),      // arena_t*
                     PointerType::getUnqual(*context),      // const char*
                     int64_type},                            // size_t len
                    false);
                auto* fn = module->getOrInsertFunction("eshkol_bignum_from_string", fn_type).getCallee();

                Value* bignum_ptr = builder->CreateCall(
                    fn_type, fn,
                    {arena_ptr, str_ptr, str_len},
                    "bignum_from_lit");
                co_return packPtrToTaggedValue(bignum_ptr, ESHKOL_VALUE_HEAP_PTR);
            }

            default:
                eshkol_warn("Unhandled AST node type: %d", ast->type);
                co_return nullptr;
        }
    }

Value* EshkolLLVMCodeGen::codegenString(const char* str) {
        return strio_->createString(str);
    }

Value* EshkolLLVMCodeGen::emitUseAfterMoveCheck(Value* loaded_val, const std::string& var_name) {
        (void)var_name;
        return loaded_val;
    }

Value* EshkolLLVMCodeGen::emitBorrowMutationCheck(Value* var_val, const std::string& var_name) {
        if (!var_val || var_val->getType() != tagged_value_type) return nullptr; // null = no error

        Function* func = builder->GetInsertBlock()->getParent();
        if (!func) return nullptr;

        Value* type_tag = getTaggedValueType(var_val);
        Value* base_type = getBaseType(type_tag);
        Value* is_heap = builder->CreateICmpEQ(base_type, ConstantInt::get(int8_type, ESHKOL_VALUE_HEAP_PTR));
        Value* is_callable = builder->CreateICmpEQ(base_type, ConstantInt::get(int8_type, ESHKOL_VALUE_CALLABLE));
        Value* has_header = builder->CreateOr(is_heap, is_callable);

        BasicBlock* check_bb = BasicBlock::Create(*context, "check_borrow", func);
        BasicBlock* continue_bb = BasicBlock::Create(*context, "set_ok", func);
        builder->CreateCondBr(has_header, check_bb, continue_bb);

        builder->SetInsertPoint(check_bb);
        Value* ptr_int = unpackInt64FromTaggedValue(var_val);
        // Guard: if pointer is null, skip the header check
        Value* borrow_ptr_null = builder->CreateICmpEQ(ptr_int, ConstantInt::get(int64_type, 0));
        BasicBlock* borrow_nonnull_bb = BasicBlock::Create(*context, "borrow_nonnull", func);
        builder->CreateCondBr(borrow_ptr_null, continue_bb, borrow_nonnull_bb);

        builder->SetInsertPoint(borrow_nonnull_bb);
        Value* ptr = builder->CreateIntToPtr(ptr_int, builder->getPtrTy());
        Value* flags_ptr = builder->CreateGEP(int8_type, ptr, ConstantInt::get(int64_type, eshkol::CodegenContext::headerFieldOffset(eshkol::CodegenContext::ObjectHeaderField::Flags)));
        Value* flags = builder->CreateLoad(int8_type, flags_ptr, "borrow_flags");
        Value* borrowed = builder->CreateAnd(flags, ConstantInt::get(int8_type, ESHKOL_OBJ_FLAG_BORROWED));
        Value* is_borrowed = builder->CreateICmpNE(borrowed, ConstantInt::get(int8_type, 0));

        BasicBlock* error_bb = BasicBlock::Create(*context, "borrow_violation", func);
        builder->CreateCondBr(is_borrowed, error_bb, continue_bb);

        builder->SetInsertPoint(error_bb);
        {
            Function* raise_func = module->getFunction("eshkol_raise");
            if (!raise_func) {
                FunctionType* raise_type = FunctionType::get(builder->getVoidTy(), {builder->getPtrTy()}, false);
                raise_func = Function::Create(raise_type, Function::ExternalLinkage, "eshkol_raise", module.get());
                raise_func->setDoesNotReturn();
            }
            Function* make_exc_func = module->getFunction("eshkol_make_exception_with_header");
            if (!make_exc_func) {
                FunctionType* make_type = FunctionType::get(builder->getPtrTy(),
                    {builder->getInt32Ty(), builder->getPtrTy()}, false);
                make_exc_func = Function::Create(make_type, Function::ExternalLinkage,
                    "eshkol_make_exception_with_header", module.get());
            }
            std::string msg = "mutation of borrowed value: variable '" + var_name + "' is currently borrowed";
            Value* error_msg = codegenString(msg.c_str());
            Value* exc_type = ConstantInt::get(builder->getInt32Ty(), ESHKOL_EXCEPTION_ERROR);
            Value* exception = builder->CreateCall(make_exc_func, {exc_type, error_msg});
            builder->CreateCall(raise_func, {exception});
        }
        builder->CreateUnreachable();

        builder->SetInsertPoint(continue_bb);
        return nullptr; // success
    }

Value* EshkolLLVMCodeGen::codegenVariable(const eshkol_ast_t* ast) {
        if (!ast->variable.id) return nullptr;

        std::string var_name = ast->variable.id;
        auto lookupTrackedHottType = [&](const std::string& name) -> eshkol::hott::TypeId {
            auto local_it = symbol_hott_types.find(name);
            if (local_it != symbol_hott_types.end()) {
                return local_it->second;
            }
            auto global_it = global_symbol_hott_types.find(name);
            if (global_it != global_symbol_hott_types.end()) {
                return global_it->second;
            }
            return eshkol::hott::BuiltinTypes::Value;
        };
        const eshkol::hott::TypeId tracked_hott_type = lookupTrackedHottType(var_name);

        auto loadTrackedValue = [&](Value* storage) -> Value* {
            Type* storage_type = nullptr;
            if (AllocaInst* alloca = dyn_cast<AllocaInst>(storage)) {
                storage_type = alloca->getAllocatedType();
            } else if (GlobalVariable* global = dyn_cast<GlobalVariable>(storage)) {
                storage_type = global->getValueType();
            }

            if (!storage_type) {
                return nullptr;
            }
            if (tracked_hott_type == eshkol::hott::BuiltinTypes::Pointer &&
                storage_type->isPointerTy() &&
                storage_type != tagged_value_type) {
                return builder->CreateLoad(storage_type, storage, var_name + ".ptr");
            }

            Value* loaded = builder->CreateLoad(storage_type, storage, var_name + ".load");
            if (storage_type == tagged_value_type) {
                return emitUseAfterMoveCheck(loaded, var_name);
            }
            return loaded;
        };

        auto loadFromCurrentFunctionCapture = [&](bool capture_is_storage_ptr) -> Value* {
            Function* active_function = builder->GetInsertBlock()
                ? builder->GetInsertBlock()->getParent()
                : current_function;
            if (!active_function) {
                return nullptr;
            }

            const std::string named_let_capture_name = var_name + "_cap";
            for (auto& arg : active_function->args()) {
                if (arg.getName() == named_let_capture_name && arg.getType()->isPointerTy()) {
                    Value* loaded = builder->CreateLoad(tagged_value_type, &arg, var_name + ".named_let_cap");
                    return emitUseAfterMoveCheck(loaded, var_name);
                }
            }

            const std::string closure_capture_name = "captured_" + var_name;
            for (auto& arg : active_function->args()) {
                if (arg.getName() != closure_capture_name) {
                    continue;
                }
                if (!arg.getType()->isPointerTy()) {
                    return &arg;
                }

                Value* slot_value = builder->CreateLoad(tagged_value_type, &arg, var_name + ".captured_slot");
                if (!capture_is_storage_ptr) {
                    return emitUseAfterMoveCheck(slot_value, var_name);
                }

                Value* storage_int = unpackInt64FromTaggedValue(slot_value);
                Value* storage = builder->CreateIntToPtr(
                    storage_int, PointerType::getUnqual(*context), var_name + ".captured_storage");
                Value* loaded = builder->CreateLoad(tagged_value_type, storage, var_name + ".captured_load");
                return emitUseAfterMoveCheck(loaded, var_name);
            }

            return nullptr;
        };

        // TCO FIX: Check symbol_table FIRST for parameters that might be overridden with allocas
        // This is essential for TCO where we need to load from allocas, not use the original arguments
        auto sym_it = symbol_table.find(var_name);
        if (sym_it != symbol_table.end() && sym_it->second) {
            Value* sym_val = sym_it->second;
            bool sym_val_is_stale_instruction = false;
            if (Instruction* inst = dyn_cast<Instruction>(sym_val)) {
                Function* owner = inst->getFunction();
                Function* active_function = builder->GetInsertBlock()
                    ? builder->GetInsertBlock()->getParent()
                    : current_function;
                if (active_function && owner && owner != active_function) {
                    sym_val_is_stale_instruction = true;
                    if (Value* captured = loadFromCurrentFunctionCapture(true)) {
                        eshkol_debug("codegenVariable: resolved stale instruction for %s through current captures",
                                     var_name.c_str());
                        return captured;
                    }
                    eshkol_debug("codegenVariable: skipping stale instruction for %s from function %s (current: %s)",
                                 var_name.c_str(),
                                 owner->getName().str().c_str(),
                                 active_function->getName().str().c_str());
                    // Fall through to current function args and global lookups.
                } else {
                    // If it's an alloca (TCO parameter), load from it
                    if (isa<AllocaInst>(sym_val)) {
                        return loadTrackedValue(sym_val);
                    }
                    // MUTABLE CAPTURE FIX: If it's any other pointer (e.g., IntToPtr
                    // result from unpacking an alloca pointer stored in closure env),
                    // load from it.
                    if (sym_val->getType()->isPointerTy()) {
                        Value* loaded = builder->CreateLoad(tagged_value_type, sym_val, var_name + ".load");
                        return emitUseAfterMoveCheck(loaded, var_name);
                    }
                }
            } else {
            // If it's an alloca (TCO parameter), load from it
            if (isa<AllocaInst>(sym_val)) {
                return loadTrackedValue(sym_val);
            }
            // If it's a GlobalVariable, load from it
            if (isa<GlobalVariable>(sym_val)) {
                return loadTrackedValue(sym_val);
            }
            // MUTABLE CAPTURE FIX: If it's an Argument with pointer type (closure capture storage),
            // load the value from the pointed-to storage
            if (isa<Argument>(sym_val) && sym_val->getType()->isPointerTy()) {
                Value* loaded = builder->CreateLoad(tagged_value_type, sym_val, var_name + ".load");
                return emitUseAfterMoveCheck(loaded, var_name);
            }
            // MUTABLE CAPTURE FIX: If it's any other pointer (e.g., IntToPtr result from
            // unpacking an alloca pointer stored in closure env), load from it
            if (sym_val->getType()->isPointerTy()) {
                Value* loaded = builder->CreateLoad(tagged_value_type, sym_val, var_name + ".load");
                return emitUseAfterMoveCheck(loaded, var_name);
            }
            }
            // CROSS-FUNCTION ARGUMENT FIX: If sym_val is an Argument, verify it belongs to the current function
            // Stale symbol_table entries from previous function compilations could reference Arguments
            // from other functions, which causes LLVM verification errors
            if (isa<Argument>(sym_val)) {
                Argument* arg = cast<Argument>(sym_val);
                Function* arg_parent = arg->getParent();
                Function* active_function = builder->GetInsertBlock()
                    ? builder->GetInsertBlock()->getParent()
                    : current_function;
                if (active_function && arg_parent != active_function) {
                    // Stale Argument from another function - skip it and fall through to other lookups
                    eshkol_debug("codegenVariable: skipping stale Argument %s from function %s (current: %s)",
                               var_name.c_str(), arg_parent->getName().str().c_str(), active_function->getName().str().c_str());
                    // Fall through to check current_function->args() instead
                } else {
                    // Argument belongs to current function - safe to return
                    return sym_val;
                }
            } else {
                // Otherwise return the value directly
                if (!sym_val_is_stale_instruction) {
                    return sym_val;
                }
            }
        }

        Function* active_function = builder->GetInsertBlock()
            ? builder->GetInsertBlock()->getParent()
            : current_function;
        if (active_function) {
            for (auto& arg : active_function->args()) {
                if (arg.getName() == var_name) {
                    return &arg;
                }
            }
            // CLOSURE CAPTURE FIX: Check for captured arguments (prefixed with "captured_")
            // Nested lambdas receive captured variables as arguments with this naming convention
            std::string captured_name = "captured_" + var_name;
            for (auto& arg : active_function->args()) {
                if (arg.getName() == captured_name) {
                    // If it's a pointer type, load the value from the capture storage
                    if (arg.getType()->isPointerTy()) {
                        return builder->CreateLoad(tagged_value_type, &arg, var_name + ".captured");
                    }
                    return &arg;
                }
            }
        }

        // REPL HOT RELOAD: user variables live in a separate namespace from
        // functions and builtins. Check that namespace before wrapping bare
        // builtin names as first-class procedures so `(define log2 "...")`
        // shadows the host math function when read as a value.
        if (g_repl_mode_enabled) {
            bool is_repl_user_var = false;
            bool is_private = false;
            {
                std::lock_guard<std::mutex> lock(g_repl_mutex);
                is_repl_user_var =
                    g_repl_user_variable_names.count(var_name) > 0;
                is_private = g_repl_private_symbols.count(var_name) > 0;
            }
            if (is_private) {
                eshkol_error("Variable '%s' is private (not exported from its module)", var_name.c_str());
                markFatalCodegenError();
                return nullptr;
            }
            if (is_repl_user_var) {
                std::string storage_name = replVarStorageSymbolName(var_name);
                GlobalVariable* global_var = module->getGlobalVariable(storage_name);
                if (!global_var) {
                    global_var = new GlobalVariable(
                        *module,
                        tagged_value_type,
                        false,
                        GlobalValue::ExternalLinkage,
                        nullptr,
                        storage_name
                    );
                }
                Value* loaded = builder->CreateLoad(global_var->getValueType(), global_var);
                return emitUseAfterMoveCheck(loaded, var_name);
            }
        }

        // SW-230: every math builtin is first-class through ONE route. The
        // names are the math dispatch's own (the Taylor recurrence table,
        // whose route guard already requires every lowered math builtin to
        // have a row), and each is materialised from its first-class table
        // row by the generic wrapper that re-enters the call-position
        // lowering -- so value and call position cannot disagree. This runs
        // before the function_table lookup below, which holds the raw libm
        // declarations: handing one of those back as a closure called it
        // through the tagged ABI (`(define f atan2) (f 1.0 2.0)` crashed).
        // Two hand-kept name sets used to stand here; `atan2` was in neither,
        // and `atan`'s value dropped a second argument. `round` and `atan`
        // accept 1 or 2 arguments, and their rows say so (VariadicRest::ByCount).
        if (isFirstClassMathBuiltin(var_name)) {
            const InlineBuiltinSpec* math_spec = lookupInlineBuiltin(var_name);
            if (Value* variadic_value = makeVariadicBuiltinClosureValue(var_name, *math_spec)) {
                return variadic_value;
            }
            if (Value* first_class = codegenInlineBuiltinAsValue(var_name)) {
                return first_class;
            }
        }

        // I/O BUILTIN FIRST-CLASS (Quirk 11). `display`, `write`, `newline`
        // as bare values: `(for-each display xs)`, `(define printer display)`.
        // Each is wrapped as a closure over the runtime eshkol_display_value /
        // eshkol_write_value / eshkol_newline helper. Unary (or nullary for
        // newline) with tagged_value → tagged_value ABI.
        if (var_name == "display" || var_name == "write" || var_name == "newline") {
            // The value is the builtin as the table describes it: an
            // optional trailing port, each count lowered by codegenCall
            // (VariadicRest::ByCount). A hand-built wrapper here carried
            // arity 0 and ignored a port argument.
            if (const InlineBuiltinSpec* io_spec = lookupInlineBuiltin(var_name)) {
                if (Value* io_value = makeVariadicBuiltinClosureValue(var_name, *io_spec))
                    return io_value;
            }
        }

        // ESCAPED NAMED-LET LOOP PROCEDURE used as a VALUE.  This must precede
        // the generic function_table path below: a loop function's signature
        // carries one capture POINTER per captured free variable, so handing
        // back the bare Function* (or wrapping it in a capture-less closure)
        // leaves those parameters to be filled with whatever the closure
        // dispatcher happens to pass — dereferenced as a capture cell on the
        // first read of a captured variable, which is a wild-pointer SIGSEGV
        // rather than a wrong answer.  Build a genuine closure over the shared
        // capture cells instead, so a leaked loop procedure keeps seeing the
        // same storage the loop itself wrote through (the cells are arena-moved
        // by codegenNamedLet when the body set!s them, so they outlive the
        // enclosing frame).
        {
            auto escape_it = named_let_escapes.find(var_name);
            if (escape_it != named_let_escapes.end() && escape_it->second.loop_func) {
                // Either a real closure over the loop's capture cells, or a
                // compile error already reported: never the bare loop
                // function, whose capture parameters nothing would fill.
                Value* escaped = codegenNamedLetEscapeClosure(var_name, escape_it->second);
                return escaped ? escaped : packNullToTaggedValue();
            }
        }

        // Check function_table for function names being used as values (first-class functions)
        // NOTE: Math builtins are handled above to avoid returning raw C functions
        auto func_it = function_table.find(var_name);
        if (func_it != function_table.end() && func_it->second) {
            Function* func = func_it->second;

            // FUNCTION-AS-VALUE FIX: Wrap user-defined functions in closures when referenced as values
            // This ensures they can be stored in variables (via set!) and called later
            auto arity_it = function_arity_table.find(var_name);
            if (arity_it != function_arity_table.end()) {
                // User-defined function with known arity - wrap in closure
                // SW-27: resolve the REST-ARG shape here rather than packing a
                // plain arity. `(define (append . lists) …)` referenced as a
                // value used to be handed to the dispatcher as fixed-arity,
                // so its rest parameter received a bare argument instead of a
                // list — `(h append '(1) '(2))` answered `1`, silently.
                uint64_t num_params = arity_it->second;
                eshkol_debug("Wrapped user function '%s' (arity=%llu) in closure for first-class use",
                            var_name.c_str(), (unsigned long long)num_params);
                return emitNamedFunctionAsCallableValue(func, var_name, num_params);
            }

            // LE-01: a bare Function* is NOT an Eshkol value. Handing one back
            // makes the closure dispatcher call a foreign-ABI symbol with the
            // closure calling convention — `(h remainder 7 3)` SIGSEGV'd. If
            // the name is a builtin we
            // can wrap with the closure ABI, do that instead; the raw pointer
            // stays only as the last resort for symbols we have no spec for.
            if (Value* first_class = codegenInlineBuiltinAsValue(var_name)) {
                return first_class;
            }

            // Fallback: return raw function pointer (for C functions, builtins, etc.)
            return func;
        }

        // Handle builtin operators as first-class functions
        // Comparison operators - wrap in closure for proper first-class function use
        if (var_name == "<" || var_name == ">" || var_name == "<=" ||
            var_name == ">=" || var_name == "=" ||
            var_name == "+" || var_name == "-" || var_name == "*" || var_name == "/") {
            if (Value* v = makeVariadicOperatorClosureValue(var_name)) return v;
        }

        // Faculty-level builtins (AD tape ops, hash tables, etc.) — wrap any
        // entry in the sret-builtin registry in a closure so it becomes a
        // first-class value. See createBuiltinSretWrapper + lookupSretBuiltin
        // for the registry. This unblocks (apply-op ad-mul …),
        // (map + (list …)) for faculty-level combinators, etc.
        if (const auto* sret_info = lookupSretBuiltin(var_name)) {
            Function* builtin_func = createBuiltinSretWrapper(
                sret_info->first, sret_info->second);
            if (builtin_func) {
                Value* func_ptr_int = builder->CreatePtrToInt(builtin_func, intptr_type);
                Value* arena_ptr = getArenaPtr();
                uint64_t arity = sret_info->second;
                uint64_t packed_info = (arity & 0xFFFF) << 32;
                Value* packed_info_val = ConstantInt::get(int64_type, packed_info);
                Value* sexpr_ptr = intPtrConst(0);
                uint64_t return_type_info_val =
                    ESHKOL_CLOSURE_RETURN_TYPE_INFO(CLOSURE_RETURN_UNKNOWN, arity, 0);
                Value* return_type_info = intPtrConst(return_type_info_val);
                Value* closure_name =
                    ConstantPointerNull::get(PointerType::getUnqual(*context));
                Value* closure_ptr = builder->CreateCall(
                    getArenaAllocateClosureWithHeaderFunc(),
                    {arena_ptr, func_ptr_int, packed_info_val, sexpr_ptr,
                     return_type_info, closure_name});
                ctx_->emitConstructorAllocationCheck(closure_ptr);
                return packPtrToTaggedValue(closure_ptr, ESHKOL_VALUE_CALLABLE);
            }
        }

        // Predicates as first-class functions - wrap in closure
        if (var_name == "even?" || var_name == "odd?" || var_name == "zero?" ||
            var_name == "positive?" || var_name == "negative?" || var_name == "null?" ||
            var_name == "pair?" || var_name == "nan?" || var_name == "infinite?" ||
            var_name == "finite?") {
            Function* builtin_func = createBuiltinPredicateFunction(var_name);
            if (builtin_func) {
                // Create closure for the predicate function
                Value* func_ptr_int = builder->CreatePtrToInt(builtin_func, intptr_type);
                Value* arena_ptr = getArenaPtr();
                // Pack info: no captures, arity=1 (predicates are unary)
                uint64_t packed_info = 0 | (1ULL << 32);  // arity in bits 32-47
                Value* packed_info_val = ConstantInt::get(int64_type, packed_info);
                Value* sexpr_ptr = intPtrConst(0);
                // Predicates return booleans
                uint64_t return_type_info_val =
                    ESHKOL_CLOSURE_RETURN_TYPE_INFO(CLOSURE_RETURN_SCALAR, 1, 0);
                Value* return_type_info = intPtrConst(return_type_info_val);
                Value* closure_name = ConstantPointerNull::get(PointerType::getUnqual(*context));
                // Use with_header allocator for consolidated CALLABLE type
                Value* closure_ptr = builder->CreateCall(getArenaAllocateClosureWithHeaderFunc(),
                                                         {arena_ptr, func_ptr_int, packed_info_val, sexpr_ptr, return_type_info, closure_name});
                ctx_->emitConstructorAllocationCheck(closure_ptr);
                // Pack as CALLABLE (subtype CLOSURE is in header)
                return packPtrToTaggedValue(closure_ptr, ESHKOL_VALUE_CALLABLE);
            }
        }

        // Identity/equality predicates as first-class functions - wrap in closure.
        // eq? / eqv? / equal? are normally codegen-inline (codegenEq/Eqv/Equal),
        // so the bare symbol had no callable closure: `(car (list eq?))` and
        // `(apply eq? …)` failed. Wrap each as an arity-2 boolean-returning closure.
        if (var_name == "eq?" || var_name == "eqv?" || var_name == "equal?") {
            Function* builtin_func = createBuiltinEqualityFunction(var_name);
            if (builtin_func) {
                Value* func_ptr_int = builder->CreatePtrToInt(builtin_func, intptr_type);
                Value* arena_ptr = getArenaPtr();
                uint64_t packed_info = 0 | (2ULL << 32);  // no captures, arity=2
                Value* packed_info_val = ConstantInt::get(int64_type, packed_info);
                Value* sexpr_ptr = intPtrConst(0);
                uint64_t return_type_info_val =
                    ESHKOL_CLOSURE_RETURN_TYPE_INFO(CLOSURE_RETURN_SCALAR, 2, 0);
                Value* return_type_info = intPtrConst(return_type_info_val);
                Value* closure_name = ConstantPointerNull::get(PointerType::getUnqual(*context));
                Value* closure_ptr = builder->CreateCall(getArenaAllocateClosureWithHeaderFunc(),
                                                         {arena_ptr, func_ptr_int, packed_info_val, sexpr_ptr, return_type_info, closure_name});
                ctx_->emitConstructorAllocationCheck(closure_ptr);
                return packPtrToTaggedValue(closure_ptr, ESHKOL_VALUE_CALLABLE);
            }
        }

        // NOTE: abs and other unary math functions are now handled at the top of this function
        // with proper closure wrapping (before function_table check)

        // Character case-conversion builtins as first-class functions.
        // char-upcase / char-downcase / char-foldcase are normally inlined at
        // the call site (codegenAST dispatch), so the bare symbol failed to
        // resolve with "Undefined variable: char-upcase" when passed as a
        // value — e.g. (string-map char-upcase "abc") or (map char-downcase …).
        // Wrap each in a tagged_value -> tagged_value closure (arity 1).
        if (var_name == "char-upcase" || var_name == "char-downcase" ||
            var_name == "char-foldcase") {
            Function* builtin_func = createBuiltinCharFunction(var_name);
            if (builtin_func) {
                Value* func_ptr_int = builder->CreatePtrToInt(builtin_func, intptr_type);
                Value* arena_ptr = getArenaPtr();
                uint64_t packed_info = 0 | (1ULL << 32);  // no captures, arity=1
                Value* packed_info_val = ConstantInt::get(int64_type, packed_info);
                Value* sexpr_ptr = intPtrConst(0);
                uint64_t return_type_info_val =
                    ESHKOL_CLOSURE_RETURN_TYPE_INFO(CLOSURE_RETURN_SCALAR, 1, 0);
                Value* return_type_info = intPtrConst(return_type_info_val);
                Value* closure_name = ConstantPointerNull::get(PointerType::getUnqual(*context));
                Value* closure_ptr = builder->CreateCall(getArenaAllocateClosureWithHeaderFunc(),
                                                         {arena_ptr, func_ptr_int, packed_info_val, sexpr_ptr, return_type_info, closure_name});
                ctx_->emitConstructorAllocationCheck(closure_ptr);
                return packPtrToTaggedValue(closure_ptr, ESHKOL_VALUE_CALLABLE);
            }
        }

        // eval as a first-class function (for (map eval sexps), etc.)
        // Generates a thunk that forwards to eshkol_eval_sret and wraps it in a closure.
        if (var_name == "eval") {
            std::string thunk_name = "builtin_eval_1arg";
            Function* eval_thunk = module->getFunction(thunk_name);
            if (!eval_thunk) {
                FunctionType* thunk_ft = FunctionType::get(
                    tagged_value_type, {tagged_value_type}, false);
                eval_thunk = Function::Create(thunk_ft,
#ifdef _WIN32
                    Function::InternalLinkage,
#else
                    Function::LinkOnceODRLinkage,
#endif
                    thunk_name, module.get());

                IRBuilderBase::InsertPoint saved = builder->saveIP();
                BasicBlock* entry = BasicBlock::Create(*context, "entry", eval_thunk);
                builder->SetInsertPoint(entry);

                Function* sret_func = module->getFunction("eshkol_eval_sret");
                if (!sret_func) {
                    FunctionType* sret_ft = FunctionType::get(builder->getVoidTy(),
                        {builder->getPtrTy(), builder->getPtrTy(), builder->getPtrTy()},
                        false);
                    sret_func = Function::Create(sret_ft, Function::ExternalLinkage,
                        "eshkol_eval_sret", module.get());
                }

                Value* sexp_alloca = builder->CreateAlloca(tagged_value_type, nullptr, "thunk_sexp");
                builder->CreateStore(&*eval_thunk->arg_begin(), sexp_alloca);
                Value* result_alloca = builder->CreateAlloca(tagged_value_type, nullptr, "thunk_result");
                Value* arena_ptr = getArenaPtr();
                builder->CreateCall(sret_func, {result_alloca, sexp_alloca, arena_ptr});
                Value* result = builder->CreateLoad(tagged_value_type, result_alloca);
                builder->CreateRet(result);

                if (saved.isSet()) builder->restoreIP(saved);
            }

            Value* func_ptr_int = builder->CreatePtrToInt(eval_thunk, intptr_type);
            Value* arena_ptr = builder->CreateLoad(
                PointerType::getUnqual(*context), global_arena);
            uint64_t packed_info = 0 | (1ULL << 32); // no captures, arity=1
            Value* packed_info_val = ConstantInt::get(int64_type, packed_info);
            Value* sexpr_ptr = intPtrConst(0);
            uint64_t return_type_info_val =
                ESHKOL_CLOSURE_RETURN_TYPE_INFO(CLOSURE_RETURN_UNKNOWN, 1, 0);
            Value* return_type_info = intPtrConst(return_type_info_val);
            Value* closure_name = ConstantPointerNull::get(PointerType::getUnqual(*context));
            Value* closure_ptr = builder->CreateCall(getArenaAllocateClosureWithHeaderFunc(),
                {arena_ptr, func_ptr_int, packed_info_val, sexpr_ptr,
                 return_type_info, closure_name});
            ctx_->emitConstructorAllocationCheck(closure_ptr);
            return packPtrToTaggedValue(closure_ptr, ESHKOL_VALUE_CALLABLE);
        }

        // List operations as first-class functions (for fold-right, map, etc.)
        // Note: cadr is handled by stdlib (lib/core/list/compound.esk), not as a builtin
        if (var_name == "cons" || var_name == "car" || var_name == "cdr") {
            // Use resolveLambdaFunction with appropriate arity
            eshkol_ast_t var_ast;
            var_ast.type = ESHKOL_VAR;
            var_ast.variable.id = eshkol_ast_string_copy(var_name);
            size_t arity = (var_name == "cons") ? 2 : 1;
            Value* builtin_func = resolveLambdaFunction(&var_ast, arity);
            if (builtin_func && isa<Function>(builtin_func)) {
                // Wrap in closure for proper first-class function use
                Function* func = cast<Function>(builtin_func);
                Value* func_ptr_int = builder->CreatePtrToInt(func, intptr_type);
                Value* arena_ptr = getArenaPtr();
                // Pack info: no captures, arity
                uint64_t packed_info = 0 | (arity << 32);  // arity in bits 32-47
                Value* packed_info_val = ConstantInt::get(int64_type, packed_info);
                Value* sexpr_ptr = intPtrConst(0);
                // cons returns a list (pair), car/cdr return unknown
                uint64_t return_type = (var_name == "cons") ? CLOSURE_RETURN_LIST : CLOSURE_RETURN_UNKNOWN;
                uint64_t return_type_info_val =
                    ESHKOL_CLOSURE_RETURN_TYPE_INFO(return_type, arity, 0);
                Value* return_type_info = intPtrConst(return_type_info_val);
                Value* closure_name = ConstantPointerNull::get(PointerType::getUnqual(*context));
                // Use with_header allocator for consolidated CALLABLE type
                Value* closure_ptr = builder->CreateCall(getArenaAllocateClosureWithHeaderFunc(),
                                                         {arena_ptr, func_ptr_int, packed_info_val, sexpr_ptr, return_type_info, closure_name});
                ctx_->emitConstructorAllocationCheck(closure_ptr);
                // Pack as CALLABLE (subtype CLOSURE is in header)
                return packPtrToTaggedValue(closure_ptr, ESHKOL_VALUE_CALLABLE);
            }
        }

        // Check symbol table
        auto it = symbol_table.find(var_name);
        if (it != symbol_table.end()) {
            Value* var_ptr = it->second;

            // If it's an AllocaInst (local variable), load its value
            if (isa<AllocaInst>(var_ptr)) {
                AllocaInst* alloca = dyn_cast<AllocaInst>(var_ptr);
                return builder->CreateLoad(alloca->getAllocatedType(), var_ptr);
            }
            // If it's a GlobalVariable, load its value
            else if (isa<GlobalVariable>(var_ptr)) {
                GlobalVariable* global = dyn_cast<GlobalVariable>(var_ptr);
                return builder->CreateLoad(global->getValueType(), var_ptr);
            }
            // MUTABLE CAPTURE FIX: If it's an Argument with pointer type (closure capture storage),
            // load the value from the pointed-to storage
            else if (isa<Argument>(var_ptr) && var_ptr->getType()->isPointerTy()) {
                // CROSS-FUNCTION ARGUMENT FIX: Validate Argument belongs to current function
                Argument* arg = cast<Argument>(var_ptr);
                Function* arg_parent = arg->getParent();
                if (current_function && arg_parent != current_function) {
                    // Stale entry from another function - don't use it
                    // Fall through to error handling below
                } else {
                    // This is a closure capture pointer - load the tagged_value from it
                    return builder->CreateLoad(tagged_value_type, var_ptr);
                }
            }
            // Otherwise return as-is (for function arguments with value type, etc.)
            else if (isa<Argument>(var_ptr)) {
                // CROSS-FUNCTION ARGUMENT FIX: Validate Argument belongs to current function
                Argument* arg = cast<Argument>(var_ptr);
                Function* arg_parent = arg->getParent();
                if (current_function && arg_parent != current_function) {
                    // Stale entry from another function - don't use it
                    // Fall through to error handling below
                } else {
                    return var_ptr;
                }
            }
            // IntToPtrInst: pointer unpacked from closure capture (GlobalVariable or arena storage)
            else if (isa<IntToPtrInst>(var_ptr)) {
                return builder->CreateLoad(tagged_value_type, var_ptr);
            }
            // CallInst pointer: arena-allocated storage
            else if (isa<CallInst>(var_ptr) && var_ptr->getType()->isPointerTy()) {
                return builder->CreateLoad(tagged_value_type, var_ptr);
            }
            else {
                return var_ptr;
            }
        }

        // A module-private variable is still present in global_symbol_table so
        // its defining module can read it. Apply the visibility check before
        // consulting that table for an importing compilation unit.
        if (g_repl_mode_enabled) {
            std::lock_guard<std::mutex> lock(g_repl_mutex);
            if (g_repl_private_symbols.count(var_name) > 0) {
                eshkol_error("Variable '%s' is private (not exported from its module)",
                             var_name.c_str());
                markFatalCodegenError();
                return nullptr;
            }
        }

        // GLOBAL SYMBOL TABLE FIX: Check global_symbol_table for top-level defines
        // Top-level defines (constants, functions) are stored in global_symbol_table
        // but may not be in local symbol_table inside nested lambdas
        auto global_it = global_symbol_table.find(var_name);
        if (global_it != global_symbol_table.end()) {
            Value* var_ptr = global_it->second;

            // If it's a GlobalVariable, load its value
            if (isa<GlobalVariable>(var_ptr)) {
                return loadTrackedValue(var_ptr);
            }
            // If it's a Function, return it directly (for first-class functions)
            else if (isa<Function>(var_ptr)) {
                return var_ptr;
            }
            // Otherwise return as-is
            else {
                return var_ptr;
            }
        }

        // REPL MODE: Check if variable exists in REPL registries
        // Variables from previous REPL evaluations are stored here
        if (g_repl_mode_enabled) {
            // REPL HOT RELOAD: if `var_name` was last bound as a user variable
            // (via (define x ...) or (define f (lambda ...))) — even if there
            // was an earlier function binding by the same name — prefer the
            // variable storage. The function namespace is mutually exclusive
            // with the variable namespace; the latest definition wins.
            bool prefer_variable;
            {
                std::lock_guard<std::mutex> lock(g_repl_mutex);
                prefer_variable = g_repl_user_variable_names.count(var_name) > 0;
            }

            // First check if it's a lambda function (stored in g_repl_function_addresses)
            // Don't hold lock while calling tryResolveReplFunction (it acquires its own lock)
            Function* repl_func = prefer_variable ? nullptr : tryResolveReplFunction(var_name);
            if (repl_func) {
                // FIRST-CLASS FUNCTION FIX: Wrap REPL functions in closures like other user functions
                // This ensures they work correctly when passed as arguments to other functions
                // Get the arity from the REPL registry
                size_t num_params = 0;
                bool is_repl_user_func;
                {
                    std::lock_guard<std::mutex> lock(g_repl_mutex);
                    auto arity_it = g_repl_function_arities.find(var_name);
                    if (arity_it != g_repl_function_arities.end()) {
                        num_params = arity_it->second;
                    } else {
                        // Try with _func suffix
                        arity_it = g_repl_function_arities.find(var_name + "_func");
                        if (arity_it != g_repl_function_arities.end()) {
                            num_params = arity_it->second;
                        }
                    }
                    is_repl_user_func = g_repl_user_function_names.count(var_name) > 0;
                }

                // REPL HOT RELOAD: For top-level user functions, load the
                // function pointer DYNAMICALLY from the __repl_fwd_<name> slot
                // every time we wrap a closure value. This is what makes
                //   (define (sq x) (* x x))
                //   (define old-map (lambda (lst) (map sq lst)))
                //   (define (sq x) (+ x 100))
                //   (old-map ...)         ; sees the new sq — R7RS-correct
                // work: every invocation of old-map allocates a fresh closure
                // whose function pointer reflects the current sq binding,
                // because the IR loads from the slot rather than baking in a
                // particular `sq__rv<N>`. For non-REPL-user functions (e.g.
                // stdlib) we keep the baked-in pointer for efficiency.
                Value* func_ptr_int;
                if (is_repl_user_func) {
                    std::string slot_name = "__repl_fwd_" + var_name;
                    GlobalVariable* slot = module->getNamedGlobal(slot_name);
                    if (!slot) {
                        slot = new GlobalVariable(
                            *module,
                            ptr_type,
                            false,                              // not constant
                            GlobalValue::ExternalLinkage,
                            nullptr,                            // external — slot owned by host
                            slot_name
                        );
                    }
                    Value* loaded_fp = builder->CreateLoad(ptr_type, slot, var_name + "_dyn_fp");
                    func_ptr_int = builder->CreatePtrToInt(loaded_fp, intptr_type);
                } else {
                    func_ptr_int = builder->CreatePtrToInt(repl_func, intptr_type);
                }
                Value* arena_ptr = getArenaPtr();

                // SW-27: the REPL/`-e` lane needs the rest-arg shape too. It
                // cannot share emitFunctionAsCallableValue because the hot-
                // reload path substitutes a dynamically LOADED function
                // pointer for the baked-in one, so the packing is repeated
                // here — but it must agree with that helper exactly, including
                // the rule that a variadic closure's arity field carries the
                // FIXED parameter count rather than the total.
                uint64_t repl_fixed_params = 0;
                bool repl_is_variadic =
                    lookupVariadicProcedure(var_name, &repl_fixed_params) ||
                    lookupVariadicProcedure(repl_func->getName().str(),
                                            &repl_fixed_params);
                uint64_t arity_field =
                    repl_is_variadic ? repl_fixed_params : (uint64_t)num_params;

                // Pack closure info: no captures, arity in bits 32-47,
                // variadic in bit 63
                uint64_t packed_info = 0;
                packed_info |= (arity_field & 0xFFFF) << 32;
                if (repl_is_variadic) packed_info |= (uint64_t)1 << 63;
                Value* packed_info_val = ConstantInt::get(int64_type, packed_info);

                // No S-expression for now
                Value* sexpr_ptr = intPtrConst(0);

                // Return type unknown
                uint64_t return_type_info_val =
                    ESHKOL_CLOSURE_RETURN_TYPE_INFO(CLOSURE_RETURN_UNKNOWN, arity_field, 0);
                Value* return_type_info = intPtrConst(return_type_info_val);
                Value* closure_name = ConstantPointerNull::get(PointerType::getUnqual(*context));

                // Use with_header allocator for consolidated CALLABLE type
                Value* closure_ptr = builder->CreateCall(getArenaAllocateClosureWithHeaderFunc(),
                                                         {arena_ptr, func_ptr_int, packed_info_val, sexpr_ptr, return_type_info, closure_name});
                ctx_->emitConstructorAllocationCheck(closure_ptr);
                eshkol_debug("Wrapped REPL function '%s' (arity=%zu) in closure for first-class use",
                            var_name.c_str(), num_params);
                // Pack as CALLABLE (subtype CLOSURE is in header)
                return packPtrToTaggedValue(closure_ptr, ESHKOL_VALUE_CALLABLE);
            }

            // Then check if it's a regular variable (stored in g_repl_symbol_addresses)
            std::lock_guard<std::mutex> lock(g_repl_mutex);

            // MODULE VISIBILITY: Check if symbol is private (not exported from its module)
            if (g_repl_private_symbols.find(var_name) != g_repl_private_symbols.end()) {
                eshkol_error("Variable '%s' is private (not exported from its module)", var_name.c_str());
                markFatalCodegenError();
                return nullptr;
            } else {

            auto repl_it = g_repl_symbol_addresses.find(var_name);
            if (repl_it != g_repl_symbol_addresses.end() ||
                g_repl_user_variable_names.count(var_name) > 0) {
                // Variable exists in REPL context - create external global declaration
                std::string storage_name = replGlobalStorageSymbolNameLocked(var_name);
                GlobalVariable* global_var = module->getGlobalVariable(storage_name);
                if (!global_var) {
                    // Create external declaration for this global variable
                    // Use tagged_value type to preserve type information across modules
                    global_var = new GlobalVariable(
                        *module,
                        tagged_value_type,
                        false,  // not constant
                        GlobalValue::ExternalLinkage,
                        nullptr,  // no initializer for external declaration
                        storage_name
                    );
                }

                // Load and return the value
                return builder->CreateLoad(global_var->getValueType(), global_var);
            }
            } // end else (not private symbol)
        }

        // NOTE: math_builtins are now handled at the top of this function
        // (before function_table check) with proper closure wrapping

        // FIRST-CLASS VARIADIC BUILTINS. `list`, `vector`, `string`,
        // `string-append`, `max`, … are lowered inline at the call site, and
        // that lowering covers the call position only. When a user writes
        // `(map list lst)`, `(call-with-values thunk list)` or
        // `(define f string-append)` the bare symbol has to resolve to an
        // honest value — without this, the call-with-values consumer codegen
        // died with "Undefined variable: list" (Noesis residual audit
        // 2026-04-18 v2 BUG 1).
        //
        // The ABI a variadic reference must satisfy is fixed: the closure
        // dispatcher conses the call's arguments into a REST LIST and passes
        // that one list, so the closure has to be a genuine variadic closure
        // whose body computes the builtin's answer from a list. Which pair of
        // names got that treatment used to be hard-coded here (`list` and
        // `values`); every other variadic builtin silently materialised at a
        // FIXED arity and dropped the surplus arguments —
        // `(apply vector (list 1 2 3))` answered `#(1)` and
        // `(define f string-append) (f "a" "b" "c")` answered `"ab"`. The
        // table now carries the rest form for each variadic row and this
        // site just asks it (SW-173).
        if (const InlineBuiltinSpec* var_spec = lookupInlineBuiltin(var_name)) {
            if (Value* variadic_value =
                    makeVariadicBuiltinClosureValue(var_name, *var_spec)) {
                return variadic_value;
            }
        }

        // LE-01: the general case. Every builtin that codegenCall lowers
        // inline reaches this point as a bare name with nothing behind it —
        // that is what produced "Undefined variable: string<?" for
        // `(sort xs string<?)`, a program with no undefined variable in it.
        // Synthesize the closure-ABI wrapper from the call-site lowering.
        // Reached only after every binding lookup above has declined, so a
        // user definition of the same name still wins.
        if (Value* first_class = codegenInlineBuiltinAsValue(var_name)) {
            return first_class;
        }

        codegen_error_at(ast, "Undefined variable: %s", var_name.c_str());
        return nullptr;
    }

// Variadic/by-count builtin closure wrappers moved to lib/backend/llvm_codegen_variadic_wrappers.cpp

Value* EshkolLLVMCodeGen::codegenOperation(const eshkol_operations_t* op) {
        return codegenOperationTask(op).run();
    }

ContinuationTask<Value*> EshkolLLVMCodeGen::codegenOperationTask(const eshkol_operations_t* op) {
        /* Bug G (v2, 2026-04-20): dispatch user-shadowable builtins
         * to the user's define when one is in scope. R7RS §5.3.1
         * requires top-level bindings be overridable.
         *
         * The parser maps a fixed set of consciousness-engine /
         * workspace names (see userShadowableOps) to dedicated OP
         * tags. When the user defines a function with the same
         * name, we must route calls to the user's version instead.
         *
         * Two-path decision:
         *   1. Top-level user define → function_table[name] —
         *      we emit a direct CreateCall to that Function. Can't
         *      re-route through codegenCall because its shadow
         *      cascade deliberately skips function_table (to
         *      preserve polymorphic dispatch for math stubs like
         *      sin/cos). That skip is correct for generic calls
         *      but wrong for this shadowable-OP subset, which
         *      never collides with the math stubs.
         *   2. Inner define visible from here → route through
         *      codegenCall via a synthesised CALL_OP/VAR so its
         *      scoped-key cascade does the resolution. */
        {
            auto& shadowable = userShadowableOps();
            auto shadow_it = shadowable.find(op->op);
            if (shadow_it != shadowable.end() && hasUserShadow(shadow_it->second)) {
                const char* user_name = shadow_it->second;

                /* Bridge into codegenCall's cascade.  codegenCall's
                 * user-shadow detection deliberately skips
                 * function_table (to preserve polymorphic dispatch
                 * for sin/cos/…), so a top-level `(define (make-kb)
                 * …)` — which only populates function_table — would
                 * be missed. Temporarily publish the Function into
                 * symbol_table's _func key so the cascade finds it,
                 * then restore. For inner defines (case where
                 * hasUserShadow returns true via the scoped key),
                 * the existing cascade already works without any
                 * bridging. */
                std::string func_key = std::string(user_name) + "_func";
                bool installed_bridge = false;
                llvm::Value* prev_value = nullptr;
                bool had_prev = false;
                auto ft_it = function_table.find(user_name);
                if (ft_it != function_table.end() && ft_it->second) {
                    auto existing = symbol_table.find(func_key);
                    if (existing != symbol_table.end()) {
                        had_prev = true;
                        prev_value = existing->second;
                    }
                    symbol_table[func_key] = ft_it->second;
                    installed_bridge = true;
                }

                eshkol_ast_t func_ast{};
                func_ast.type = ESHKOL_VAR;
                func_ast.variable.id = (char*)user_name;

                eshkol_operations_t call_op;
                memset(&call_op, 0, sizeof(call_op));
                call_op.op = ESHKOL_CALL_OP;
                call_op.call_op.func = &func_ast;
                call_op.call_op.variables = op->call_op.variables;
                call_op.call_op.num_vars = op->call_op.num_vars;

                Value* result = (co_await codegenCallTask(&call_op));

                /* Restore symbol_table to avoid the bridge leaking
                 * into unrelated subsequent codegen. */
                if (installed_bridge) {
                    if (had_prev) symbol_table[func_key] = prev_value;
                    else          symbol_table.erase(func_key);
                }
                co_return result;
            }
        }

        {
            enum class AstRoute {
                Invalid, Define, Call, Sequence, Extern, ExternVar,
                Lambda, Let, LetStar, Letrec, LetrecStar, If,
                And, Or, Cond, Case, Do, When,
                Unless, Guard, Raise, CallCc, DynamicWind, CaseLambda,
                Parameterize, MakeParameter, Quote, Quasiquote, Unquote, UnquoteSplicing,
                Set, DefineType, Hott, Tensor, Diff, Derivative, Taylor,
                DerivativeN, Gradient, Jacobian, Hessian, Divergence, Curl,
                Laplacian, DirectionalDeriv, WithRegion, Owned, Move, Borrow,
                Shared, WeakRef, Import, TypeAnnotation, The, Values,
                CallWithValues, LetValues, Match, LogicVar, Unify, MakeSubst,
                Walk, MakeFact, MakeKb, KbAssert, KbQuery, KbQueryPrefix,
                LogicVarPred, SubstitutionPred, KbPred, MakeFactorGraph, FgAddFactor, FgInfer,
                FreeEnergy, ExpectedFreeEnergy, FgUpdateCpt, FgObserve, MakeWorkspace, WsRegister,
                WsStep, DncMake, DncContentAddr, DncLocAddr, DncRead, DncWrite,
                DncAllocWeights, DncReadGrad, DncPred, SdncProgram, SdncRun, SdncWeightGrad,
                SdncParams, SdncSetParams, SdncImprove, SdncPred, FactPred, FactorGraphPred,
                WorkspacePred, OtherOperations
            };
            switch (eshkol::routeAstOperation(op->op,
                eshkol::AstRouteGroup<AstRoute::Invalid, ESHKOL_INVALID_OP>{},
                eshkol::AstRouteGroup<AstRoute::Define, ESHKOL_DEFINE_OP>{},
                eshkol::AstRouteGroup<AstRoute::Call, ESHKOL_CALL_OP>{},
                eshkol::AstRouteGroup<AstRoute::Sequence, ESHKOL_SEQUENCE_OP>{},
                eshkol::AstRouteGroup<AstRoute::Extern, ESHKOL_EXTERN_OP>{},
                eshkol::AstRouteGroup<AstRoute::ExternVar, ESHKOL_EXTERN_VAR_OP>{},
                eshkol::AstRouteGroup<AstRoute::Lambda, ESHKOL_LAMBDA_OP>{},
                eshkol::AstRouteGroup<AstRoute::Let, ESHKOL_LET_OP>{},
                eshkol::AstRouteGroup<AstRoute::LetStar, ESHKOL_LET_STAR_OP>{},
                eshkol::AstRouteGroup<AstRoute::Letrec, ESHKOL_LETREC_OP>{},
                eshkol::AstRouteGroup<AstRoute::LetrecStar, ESHKOL_LETREC_STAR_OP>{},
                eshkol::AstRouteGroup<AstRoute::If, ESHKOL_IF_OP>{},
                eshkol::AstRouteGroup<AstRoute::And, ESHKOL_AND_OP>{},
                eshkol::AstRouteGroup<AstRoute::Or, ESHKOL_OR_OP>{},
                eshkol::AstRouteGroup<AstRoute::Cond, ESHKOL_COND_OP>{},
                eshkol::AstRouteGroup<AstRoute::Case, ESHKOL_CASE_OP>{},
                eshkol::AstRouteGroup<AstRoute::Do, ESHKOL_DO_OP>{},
                eshkol::AstRouteGroup<AstRoute::When, ESHKOL_WHEN_OP>{},
                eshkol::AstRouteGroup<AstRoute::Unless, ESHKOL_UNLESS_OP>{},
                eshkol::AstRouteGroup<AstRoute::Guard, ESHKOL_GUARD_OP>{},
                eshkol::AstRouteGroup<AstRoute::Raise, ESHKOL_RAISE_OP>{},
                eshkol::AstRouteGroup<AstRoute::CallCc, ESHKOL_CALL_CC_OP>{},
                eshkol::AstRouteGroup<AstRoute::DynamicWind, ESHKOL_DYNAMIC_WIND_OP>{},
                eshkol::AstRouteGroup<AstRoute::CaseLambda, ESHKOL_CASE_LAMBDA_OP>{},
                eshkol::AstRouteGroup<AstRoute::Parameterize, ESHKOL_PARAMETERIZE_OP>{},
                eshkol::AstRouteGroup<AstRoute::MakeParameter, ESHKOL_MAKE_PARAMETER_OP>{},
                eshkol::AstRouteGroup<AstRoute::Quote, ESHKOL_QUOTE_OP>{},
                eshkol::AstRouteGroup<AstRoute::Quasiquote, ESHKOL_QUASIQUOTE_OP>{},
                eshkol::AstRouteGroup<AstRoute::Unquote, ESHKOL_UNQUOTE_OP>{},
                eshkol::AstRouteGroup<AstRoute::UnquoteSplicing, ESHKOL_UNQUOTE_SPLICING_OP>{},
                eshkol::AstRouteGroup<AstRoute::Set, ESHKOL_SET_OP>{},
                eshkol::AstRouteGroup<AstRoute::DefineType, ESHKOL_DEFINE_TYPE_OP>{},
                eshkol::AstRouteGroup<AstRoute::Hott, ESHKOL_HOTT_OP>{},
                eshkol::AstRouteGroup<AstRoute::Tensor, ESHKOL_TENSOR_OP>{},
                eshkol::AstRouteGroup<AstRoute::Diff, ESHKOL_DIFF_OP>{},
                eshkol::AstRouteGroup<AstRoute::Derivative, ESHKOL_DERIVATIVE_OP>{},
                eshkol::AstRouteGroup<AstRoute::Taylor, ESHKOL_TAYLOR_OP>{},
                eshkol::AstRouteGroup<AstRoute::DerivativeN, ESHKOL_DERIVATIVE_N_OP>{},
                eshkol::AstRouteGroup<AstRoute::Gradient, ESHKOL_GRADIENT_OP>{},
                eshkol::AstRouteGroup<AstRoute::Jacobian, ESHKOL_JACOBIAN_OP>{},
                eshkol::AstRouteGroup<AstRoute::Hessian, ESHKOL_HESSIAN_OP>{},
                eshkol::AstRouteGroup<AstRoute::Divergence, ESHKOL_DIVERGENCE_OP>{},
                eshkol::AstRouteGroup<AstRoute::Curl, ESHKOL_CURL_OP>{},
                eshkol::AstRouteGroup<AstRoute::Laplacian, ESHKOL_LAPLACIAN_OP>{},
                eshkol::AstRouteGroup<AstRoute::DirectionalDeriv, ESHKOL_DIRECTIONAL_DERIV_OP>{},
                eshkol::AstRouteGroup<AstRoute::WithRegion, ESHKOL_WITH_REGION_OP>{},
                eshkol::AstRouteGroup<AstRoute::Owned, ESHKOL_OWNED_OP>{},
                eshkol::AstRouteGroup<AstRoute::Move, ESHKOL_MOVE_OP>{},
                eshkol::AstRouteGroup<AstRoute::Borrow, ESHKOL_BORROW_OP>{},
                eshkol::AstRouteGroup<AstRoute::Shared, ESHKOL_SHARED_OP>{},
                eshkol::AstRouteGroup<AstRoute::WeakRef, ESHKOL_WEAK_REF_OP>{},
                eshkol::AstRouteGroup<AstRoute::Import,
                    ESHKOL_IMPORT_OP, ESHKOL_REQUIRE_OP, ESHKOL_PROVIDE_OP
                >{},
                eshkol::AstRouteGroup<AstRoute::TypeAnnotation,
                    ESHKOL_TYPE_ANNOTATION_OP, ESHKOL_FORALL_OP
                >{},
                eshkol::AstRouteGroup<AstRoute::The, ESHKOL_THE_OP>{},
                eshkol::AstRouteGroup<AstRoute::Values, ESHKOL_VALUES_OP>{},
                eshkol::AstRouteGroup<AstRoute::CallWithValues, ESHKOL_CALL_WITH_VALUES_OP>{},
                eshkol::AstRouteGroup<AstRoute::LetValues,
                    ESHKOL_LET_VALUES_OP, ESHKOL_LET_STAR_VALUES_OP
                >{},
                eshkol::AstRouteGroup<AstRoute::Match, ESHKOL_MATCH_OP>{},
                eshkol::AstRouteGroup<AstRoute::LogicVar, ESHKOL_LOGIC_VAR_OP>{},
                eshkol::AstRouteGroup<AstRoute::Unify, ESHKOL_UNIFY_OP>{},
                eshkol::AstRouteGroup<AstRoute::MakeSubst, ESHKOL_MAKE_SUBST_OP>{},
                eshkol::AstRouteGroup<AstRoute::Walk, ESHKOL_WALK_OP>{},
                eshkol::AstRouteGroup<AstRoute::MakeFact, ESHKOL_MAKE_FACT_OP>{},
                eshkol::AstRouteGroup<AstRoute::MakeKb, ESHKOL_MAKE_KB_OP>{},
                eshkol::AstRouteGroup<AstRoute::KbAssert, ESHKOL_KB_ASSERT_OP>{},
                eshkol::AstRouteGroup<AstRoute::KbQuery, ESHKOL_KB_QUERY_OP>{},
                eshkol::AstRouteGroup<AstRoute::KbQueryPrefix, ESHKOL_KB_QUERY_PREFIX_OP>{},
                eshkol::AstRouteGroup<AstRoute::LogicVarPred, ESHKOL_LOGIC_VAR_PRED_OP>{},
                eshkol::AstRouteGroup<AstRoute::SubstitutionPred, ESHKOL_SUBSTITUTION_PRED_OP>{},
                eshkol::AstRouteGroup<AstRoute::KbPred, ESHKOL_KB_PRED_OP>{},
                eshkol::AstRouteGroup<AstRoute::MakeFactorGraph, ESHKOL_MAKE_FACTOR_GRAPH_OP>{},
                eshkol::AstRouteGroup<AstRoute::FgAddFactor, ESHKOL_FG_ADD_FACTOR_OP>{},
                eshkol::AstRouteGroup<AstRoute::FgInfer, ESHKOL_FG_INFER_OP>{},
                eshkol::AstRouteGroup<AstRoute::FreeEnergy, ESHKOL_FREE_ENERGY_OP>{},
                eshkol::AstRouteGroup<AstRoute::ExpectedFreeEnergy, ESHKOL_EXPECTED_FREE_ENERGY_OP>{},
                eshkol::AstRouteGroup<AstRoute::FgUpdateCpt, ESHKOL_FG_UPDATE_CPT_OP>{},
                eshkol::AstRouteGroup<AstRoute::FgObserve, ESHKOL_FG_OBSERVE_OP>{},
                eshkol::AstRouteGroup<AstRoute::MakeWorkspace, ESHKOL_MAKE_WORKSPACE_OP>{},
                eshkol::AstRouteGroup<AstRoute::WsRegister, ESHKOL_WS_REGISTER_OP>{},
                eshkol::AstRouteGroup<AstRoute::WsStep, ESHKOL_WS_STEP_OP>{},
                eshkol::AstRouteGroup<AstRoute::DncMake, ESHKOL_DNC_MAKE_OP>{},
                eshkol::AstRouteGroup<AstRoute::DncContentAddr, ESHKOL_DNC_CONTENT_ADDR_OP>{},
                eshkol::AstRouteGroup<AstRoute::DncLocAddr, ESHKOL_DNC_LOC_ADDR_OP>{},
                eshkol::AstRouteGroup<AstRoute::DncRead, ESHKOL_DNC_READ_OP>{},
                eshkol::AstRouteGroup<AstRoute::DncWrite, ESHKOL_DNC_WRITE_OP>{},
                eshkol::AstRouteGroup<AstRoute::DncAllocWeights, ESHKOL_DNC_ALLOC_WEIGHTS_OP>{},
                eshkol::AstRouteGroup<AstRoute::DncReadGrad, ESHKOL_DNC_READ_GRAD_OP>{},
                eshkol::AstRouteGroup<AstRoute::DncPred, ESHKOL_DNC_PRED_OP>{},
                eshkol::AstRouteGroup<AstRoute::SdncProgram, ESHKOL_SDNC_PROGRAM_OP>{},
                eshkol::AstRouteGroup<AstRoute::SdncRun, ESHKOL_SDNC_RUN_OP>{},
                eshkol::AstRouteGroup<AstRoute::SdncWeightGrad, ESHKOL_SDNC_WEIGHT_GRAD_OP>{},
                eshkol::AstRouteGroup<AstRoute::SdncParams, ESHKOL_SDNC_PARAMS_OP>{},
                eshkol::AstRouteGroup<AstRoute::SdncSetParams, ESHKOL_SDNC_SET_PARAMS_OP>{},
                eshkol::AstRouteGroup<AstRoute::SdncImprove, ESHKOL_SDNC_IMPROVE_OP>{},
                eshkol::AstRouteGroup<AstRoute::SdncPred, ESHKOL_SDNC_PRED_OP>{},
                eshkol::AstRouteGroup<AstRoute::FactPred, ESHKOL_FACT_PRED_OP>{},
                eshkol::AstRouteGroup<AstRoute::FactorGraphPred, ESHKOL_FACTOR_GRAPH_PRED_OP>{},
                eshkol::AstRouteGroup<AstRoute::WorkspacePred, ESHKOL_WORKSPACE_PRED_OP>{},
                eshkol::AstRouteGroup<AstRoute::OtherOperations,
                    ESHKOL_COMPOSE_OP, ESHKOL_ADD_OP, ESHKOL_SUB_OP, ESHKOL_MUL_OP,
                    ESHKOL_DIV_OP, ESHKOL_DEFINE_SYNTAX_OP, ESHKOL_LET_SYNTAX_OP, ESHKOL_LETREC_SYNTAX_OP,
                    ESHKOL_DEFINE_RECORD_TYPE_OP, ESHKOL_COND_EXPAND_OP, ESHKOL_INCLUDE_OP, ESHKOL_SYNTAX_ERROR_OP
                >{}
            )) {
            case AstRoute::Invalid:
                // Invalid/empty operation - return null
                co_return packNullToTaggedValue();

            case AstRoute::Define:
                co_return codegenDefine(op);
                
            case AstRoute::Call:
                co_return (co_await codegenCallTask(op));
                
            case AstRoute::Sequence:
                co_return codegenSequence(op);
                
            case AstRoute::Extern:
                co_return codegenExtern(op);

            case AstRoute::ExternVar:
                co_return codegenExternVar(op);

            case AstRoute::Lambda:
                co_return codegenLambda(op);
                
            case AstRoute::Let:
                // Handle named let: (let loop ((var init) ...) body)
                // Named let needs special handling that codegenNamedLet provides
                if (op->let_op.name != nullptr) {
                    co_return codegenNamedLet(op);
                }
                // REFACTOR: Delegate regular let to BindingCodegen
                co_return binding_->let(op);

            case AstRoute::LetStar:
                // REFACTOR: Delegate to BindingCodegen (let* has sequential semantics)
                co_return binding_->letStar(op);

            case AstRoute::Letrec:
                // REFACTOR: Delegate to BindingCodegen (letrec has recursive semantics)
                co_return binding_->letrec(op);

            case AstRoute::LetrecStar:
                // REFACTOR: Delegate to BindingCodegen (letrec* has sequential recursive semantics)
                co_return binding_->letrecStar(op);

            case AstRoute::If:
                co_return flow_->codegenIf(op);

            case AstRoute::And:
                co_return codegenAnd(op);

            case AstRoute::Or:
                co_return codegenOr(op);

            case AstRoute::Cond:
                co_return codegenCond(op);

            case AstRoute::Case:
                co_return codegenCase(op);

            case AstRoute::Do:
                co_return codegenDo(op);

            case AstRoute::When:
                co_return codegenWhen(op);

            case AstRoute::Unless:
                co_return codegenUnless(op);

            case AstRoute::Guard:
                co_return codegenGuard(op);

            case AstRoute::Raise:
                co_return codegenRaise(op);

            case AstRoute::CallCc:
                co_return codegenCallCC(op);

            case AstRoute::DynamicWind:
                co_return codegenDynamicWind(op);

            case AstRoute::CaseLambda:
                // Transformed at parse time into variadic lambda — should never reach codegen
                eshkol_error("case-lambda should have been transformed at parse time");
                co_return nullptr;

            case AstRoute::Parameterize:
                // Transformed at parse time into let/call — should never reach codegen
                eshkol_error("parameterize should have been transformed at parse time");
                co_return nullptr;

            case AstRoute::MakeParameter:
                co_return codegenMakeParameter(op);

            case AstRoute::Quote:
                // Quote returns the AST as literal data
                if (op->call_op.num_vars > 0) {
                    co_return codegenQuotedAST(&op->call_op.variables[0]);
                }
                co_return packNullToTaggedValue();

            case AstRoute::Quasiquote:
                // Quasiquote is like quote but processes unquotes inside
                // For now, delegate to a helper that handles unquote processing
                if (op->call_op.num_vars > 0) {
                    co_return codegenQuasiquote(&op->call_op.variables[0]);
                }
                co_return packNullToTaggedValue();

            case AstRoute::Unquote:
                // Unquote at top level is an error - should only appear inside quasiquote
                // But if we encounter it during quasiquote processing, evaluate it
                if (op->call_op.num_vars > 0) {
                    co_return (co_await codegenASTTask(&op->call_op.variables[0]));
                }
                co_return packNullToTaggedValue();

            case AstRoute::UnquoteSplicing:
                // Unquote-splicing at top level is an error
                // For now, treat like unquote - proper splicing needs list context
                if (op->call_op.num_vars > 0) {
                    co_return (co_await codegenASTTask(&op->call_op.variables[0]));
                }
                co_return packNullToTaggedValue();

            case AstRoute::Set:
                co_return codegenSet(op);

            case AstRoute::DefineType:
                // Type alias definition - compile-time only, no runtime code
                // The type alias is stored in the AST for use by the type checker
                co_return packNullToTaggedValue();

            case AstRoute::Hott:
                // (hott decl...) is compile-time only. (hott-eval term) was
                // replaced by its normal form when the type checker ran; one
                // still here means it was never elaborated.
                if (op->hott_op.is_eval) {
                    eshkol_error("a hott-eval form was not elaborated by the HoTT kernel");
                    fatal_codegen_error_ = true;
                }
                co_return packNullToTaggedValue();

            case AstRoute::Tensor:
                co_return tensor_->tensorOperation(op);
                
            case AstRoute::Diff:
                co_return codegenDiff(op);
                
            case AstRoute::Derivative:
                co_return autodiff_->derivative(op);
            case AstRoute::Taylor:
                co_return autodiff_->taylorSeries(op);
            case AstRoute::DerivativeN:
                co_return autodiff_->derivativeN(op);
            case AstRoute::Gradient:
                co_return autodiff_->gradient(op);
            case AstRoute::Jacobian:
                co_return autodiff_->jacobian(op);
            case AstRoute::Hessian:
                co_return autodiff_->hessian(op);
            case AstRoute::Divergence:
                co_return autodiff_->divergence(op);
            case AstRoute::Curl:
                co_return autodiff_->curl(op);
            case AstRoute::Laplacian:
                co_return autodiff_->laplacian(op);
            case AstRoute::DirectionalDeriv:
                co_return autodiff_->directionalDerivative(op);

            // Memory management operations (OALR)
            case AstRoute::WithRegion:
                co_return codegenWithRegion(op);

            case AstRoute::Owned:
                co_return codegenOwned(op);

            case AstRoute::Move:
                co_return codegenMove(op);

            case AstRoute::Borrow:
                co_return codegenBorrow(op);

            case AstRoute::Shared:
                co_return codegenShared(op);

            case AstRoute::WeakRef:
                co_return codegenWeakRef(op);

            // Module system operations (compile-time only, no runtime code)
            case AstRoute::Import:
                // These are handled at parse/load time, return nil at runtime
                co_return packNullToTaggedValue();

            // HoTT Type System operations (compile-time only, no runtime code)
            case AstRoute::TypeAnnotation:
                // Type annotations are compile-time only - they affect type checking
                // but generate no runtime code (proof erasure)
                co_return packNullToTaggedValue();

            case AstRoute::The: {
                auto inner = co_await codegenTypedASTTask(op->the_op.expr);
                if (!inner.llvm_value) co_return nullptr;
                Value* value = typedValueToTaggedValue(inner);
                auto check = module->getOrInsertFunction("eshkol_value_has_type_tag",
                    FunctionType::get(int32_type, {builder->getPtrTy(), int64_type}, false));
                Function* current = builder->GetInsertBlock()->getParent();
                IRBuilder<> entry(&current->getEntryBlock(), current->getEntryBlock().begin());
                auto* slot = entry.CreateAlloca(tagged_value_type, nullptr, "ascription");
                builder->CreateStore(value, slot);
                auto* matches = builder->CreateCall(check, {slot,
                    ConstantInt::get(int64_type, ascriptionTags(op->the_op.type_expr))});
                BasicBlock* pass = BasicBlock::Create(*context, "ascription.pass", current);
                BasicBlock* fail = BasicBlock::Create(*context, "ascription.raise", current);
                builder->CreateCondBr(builder->CreateIsNotNull(matches), pass, fail);
                builder->SetInsertPoint(fail);
                arith_->emitTypeError("the: value does not satisfy the ascribed type");
                builder->SetInsertPoint(pass);
                co_return value;
            }

            // Multiple Return Values operations
            case AstRoute::Values:
                co_return codegenValues(op);

            case AstRoute::CallWithValues:
                co_return codegenCallWithValues(op);

            case AstRoute::LetValues:
                co_return codegenLetValues(op);

            // Pattern matching operation
            case AstRoute::Match:
                co_return codegenMatch(op);

            // ===== NEURO-SYMBOLIC CONSCIOUSNESS ENGINE =====
            // Type predicates (codegenLogicVarPred / codegenSubstPred / codegenKBPred /
            // codegenFactPred / codegenFactorGraphPred / codegenWorkspacePred) stay in
            // this file — they belong to the predicate cluster (cluster #6 in the v1.2
            // audit). All other consciousness-engine handlers extracted into
            // LogicWorkspaceCodegen.
            case AstRoute::LogicVar:
                co_return logic_workspace_->codegenLogicVar(op);
            case AstRoute::Unify:
                co_return logic_workspace_->codegenUnify(op);
            case AstRoute::MakeSubst:
                co_return logic_workspace_->codegenMakeSubst(op);
            case AstRoute::Walk:
                co_return logic_workspace_->codegenWalk(op);
            case AstRoute::MakeFact:
                co_return logic_workspace_->codegenMakeFact(op);
            case AstRoute::MakeKb:
                co_return logic_workspace_->codegenMakeKB(op);
            case AstRoute::KbAssert:
                co_return logic_workspace_->codegenKBAssert(op);
            case AstRoute::KbQuery:
                co_return logic_workspace_->codegenKBQuery(op);
            case AstRoute::KbQueryPrefix:
                co_return logic_workspace_->codegenKBQueryPrefix(op);
            case AstRoute::LogicVarPred:
                co_return codegenLogicVarPred(op);
            case AstRoute::SubstitutionPred:
                co_return codegenSubstPred(op);
            case AstRoute::KbPred:
                co_return codegenKBPred(op);
            case AstRoute::MakeFactorGraph:
                co_return logic_workspace_->codegenMakeFactorGraph(op);
            case AstRoute::FgAddFactor:
                co_return logic_workspace_->codegenFGAddFactor(op);
            case AstRoute::FgInfer:
                co_return logic_workspace_->codegenFGInfer(op);
            case AstRoute::FreeEnergy:
                co_return logic_workspace_->codegenFreeEnergy(op);
            case AstRoute::ExpectedFreeEnergy:
                co_return logic_workspace_->codegenEFE(op);
            case AstRoute::FgUpdateCpt:
                co_return logic_workspace_->codegenFGUpdateCPT(op);
            case AstRoute::FgObserve:
                co_return logic_workspace_->codegenFGObserve(op);
            case AstRoute::MakeWorkspace:
                co_return logic_workspace_->codegenMakeWorkspace(op);
            case AstRoute::WsRegister:
                co_return logic_workspace_->codegenWSRegister(op);
            case AstRoute::WsStep:
                co_return logic_workspace_->codegenWSStep(op);
            case AstRoute::DncMake:
                co_return system_->dncMakeBuiltin(op);
            case AstRoute::DncContentAddr:
                co_return system_->dncContentAddressBuiltin(op);
            case AstRoute::DncLocAddr:
                co_return system_->dncLocAddressBuiltin(op);
            case AstRoute::DncRead:
                co_return system_->dncReadBuiltin(op);
            case AstRoute::DncWrite:
                co_return system_->dncWriteBuiltin(op);
            case AstRoute::DncAllocWeights:
                co_return system_->dncAllocWeightsBuiltin(op);
            case AstRoute::DncReadGrad:
                co_return system_->dncReadGradBuiltin(op);
            case AstRoute::DncPred:
                co_return system_->dncPredBuiltin(op);
            case AstRoute::SdncProgram:
                co_return system_->sdncProgramBuiltin(op);
            case AstRoute::SdncRun:
                co_return system_->sdncRunBuiltin(op);
            case AstRoute::SdncWeightGrad:
                co_return system_->sdncWeightGradBuiltin(op);
            case AstRoute::SdncParams:
                co_return system_->sdncParamsBuiltin(op);
            case AstRoute::SdncSetParams:
                co_return system_->sdncSetParamsBuiltin(op);
            case AstRoute::SdncImprove:
                co_return system_->sdncImproveBuiltin(op);
            case AstRoute::SdncPred:
                co_return system_->sdncPredBuiltin(op);
            case AstRoute::FactPred:
                co_return codegenFactPred(op);
            case AstRoute::FactorGraphPred:
                co_return codegenFactorGraphPred(op);
            case AstRoute::WorkspacePred:
                co_return codegenWorkspacePred(op);

            case AstRoute::OtherOperations:
                eshkol_warn("Unhandled operation type: %d", op->op);
                co_return nullptr;
        }
        }
    }

Value* EshkolLLVMCodeGen::codegenDefine(const eshkol_ast_t* ast) {
        if (!ast || ast->type != ESHKOL_OP || ast->operation.op != ESHKOL_DEFINE_OP) {
            return nullptr;
        }

        const eshkol_operations_t* op = &ast->operation;
        const char* name = op->define_op.name;
        if (!name) return nullptr;

        if (op->define_op.is_function) {
            return codegenFunctionDefinition(ast);
        } else {
            // EXTERNAL VARIABLE FIX: For external variables from pre-compiled modules,
            // just create an external GlobalVariable declaration - don't evaluate/store
            if (op->define_op.is_external) {
                // Create external GlobalVariable declaration if it doesn't exist
                GlobalVariable* gv = module->getNamedGlobal(name);
                if (!gv) {
                    gv = new GlobalVariable(
                        *module,
                        tagged_value_type,
                        false,  // not constant
                        GlobalValue::ExternalLinkage,
                        nullptr,  // no initializer (external)
                        name
                    );
                    gv->setAlignment(Align(16));
                    eshkol_debug("External variable declaration: %s", name);
                }
                // Register in symbol tables so lookups find it
                symbol_table[name] = gv;
                global_symbol_table[name] = gv;
                applyDefineObjectAttributes(op->define_op, gv);
                return packNullToTaggedValue();
            }
            // REFACTOR: Use new BindingCodegen for variable definitions
            // This fixes the issue with ports and other tagged values
            Value* result = binding_->define(op);
            applyDefineVariableAttributes(op->define_op);
            return result;
        }
    }

Value* EshkolLLVMCodeGen::codegenDefine(const eshkol_operations_t* op) {
        if (!op) {
            return nullptr;
        }

        const char* name = op->define_op.name;
        if (!name) return nullptr;

        if (op->define_op.is_function) {
            eshkol_error("Function definition '%s' requires AST-context codegen", name);
            return nullptr;
        }

        if (op->define_op.is_external) {
            GlobalVariable* gv = module->getNamedGlobal(name);
            if (!gv) {
                gv = new GlobalVariable(
                    *module,
                    tagged_value_type,
                    false,
                    GlobalValue::ExternalLinkage,
                    nullptr,
                    name
                );
                gv->setAlignment(Align(16));
                eshkol_debug("External variable declaration: %s", name);
            }
            symbol_table[name] = gv;
            global_symbol_table[name] = gv;
            applyDefineObjectAttributes(op->define_op, gv);
            return packNullToTaggedValue();
        }

        Value* result = binding_->define(op);
        applyDefineVariableAttributes(op->define_op);
        return result;
    }

// Function definitions, nested closures, set!, and FFI guards moved to lib/backend/llvm_codegen_functions.cpp


#endif // ESHKOL_LLVM_BACKEND_ENABLED
