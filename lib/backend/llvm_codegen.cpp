/*
 * Copyright (C) tsotchke
 *
 * SPDX-License-Identifier: MIT
 *
 */
#include "clause_body.h"
#include "match_pattern_scope.h"
#include <eshkol/frontend/ownership.h>
#include "../core/ascription_tags.h"
#include <functional>
#include <eshkol/core/ast_routing.h>
#include <eshkol/module_resolver.h>
#include <eshkol/core/execution_profile.h>
#include <eshkol/backend/ir_builder.h>
#include <eshkol/backend/noreturn_blocks.h>
#include <eshkol/backend/debug_artifact.h>
#include "eshkol/eshkol.h"
#include <eshkol/llvm_backend.h>
#include <eshkol/abi_fingerprint.h>
#include <eshkol/frontend/ast_strings.h>
#include <eshkol/frontend/syntax_datum.h>
#include <eshkol/frontend/source_paths.h>
#include <eshkol/frontend/node_identity.h>
#include <eshkol/frontend/semantic_identity.h>
#include <eshkol/frontend/differentiation_graph.h>
#include <eshkol/frontend/incrementalize.h>
#include <eshkol/frontend/diagnostic.h>
#include <eshkol/frontend/shadowable_ops.h>
#include <eshkol/frontend/syntax_color.h>
#include <eshkol/backend/type_system.h>
#include <eshkol/backend/llvm_compat.h>
#include <eshkol/backend/libm_codegen.h>
#include <eshkol/backend/link_probe.h>
#include <eshkol/backend/closure_capture_scope.h>
#include <eshkol/backend/static_callee_binding.h>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <system_error>
#include <eshkol/backend/function_cache.h>
#include <eshkol/backend/memory_codegen.h>
#include <eshkol/backend/codegen_context.h>
#include <eshkol/backend/tagged_value_codegen.h>
#include <eshkol/backend/builtin_declarations.h>
#include <eshkol/backend/arithmetic_codegen.h>
#include <eshkol/backend/control_flow_codegen.h>
#include <eshkol/backend/string_io_codegen.h>
#include <eshkol/backend/binding_codegen.h>
#include <eshkol/backend/collection_codegen.h>
#include <eshkol/backend/function_codegen.h>
#include <eshkol/backend/tensor_codegen.h>
#include <eshkol/backend/autodiff_codegen.h>
#include <eshkol/backend/homoiconic_codegen.h>
#include <eshkol/backend/call_apply_codegen.h>
#include <eshkol/backend/map_codegen.h>
#include <eshkol/backend/tail_call_codegen.h>
#include <eshkol/backend/system_codegen.h>
#include <eshkol/backend/hash_codegen.h>
#include <eshkol/backend/logic_workspace_codegen.h>
#include <eshkol/backend/parallel_codegen.h>
#include <eshkol/backend/tensorcore_codegen.h>
#include <eshkol/types/type_checker.h>
#include <eshkol/types/refinement.h>
#include <eshkol/types/hott_forms.h>
#include <eshkol/types/hole_synthesis.h>
#include <eshkol/types/effect_check.h>
#include <eshkol/frontend/macro_expander.h>
#include <eshkol/build_config.h>
#include <eshkol/logger.h>
#include <eshkol/core/arity_contract.h>
#include <eshkol/platform_runtime.h>
#include <eshkol/runtime_exports.h>
#include <eshkol/core/runtime.h>
#include <eshkol/core/unicode.h>
#include <eshkol/pkg/subprocess.h>
#include "../core/arena_memory.h"
static_assert(eshkol::TensorCodegen::TENSOR_DTYPE_EXACT == ESHKOL_TENSOR_DTYPE_EXACT &&
                  eshkol::TensorCodegen::TENSOR_DTYPE_DUAL == ESHKOL_TENSOR_DTYPE_DUAL,
              "TensorCodegen dtype mirrors must match lib/core/arena_memory.h");
#include <sstream>
#include <cstdlib>

// AArch64 Linux links through LLVM's lld when it is present (GNU ld 2.38
// mishandles large user binaries; see lib/backend/llvm_codegen.cpp). A host
// without lld must still link: passing -fuse-ld=lld there fails every link
// with "invalid linker name", so probe the PATH once and fall back to the
// default linker with a warning instead.
bool eshkol_lld_on_path() {
    static int cached = -1;
    if (cached >= 0) return cached == 1;
    cached = 0;
    const char* path = std::getenv("PATH");
    if (path) {
        std::string dirs(path);
        size_t start = 0;
        while (start <= dirs.size()) {
            size_t end = dirs.find(':', start);
            if (end == std::string::npos) end = dirs.size();
            std::string dir = dirs.substr(start, end - start);
            if (!dir.empty()) {
                std::error_code ec;
                if (std::filesystem::is_regular_file(std::filesystem::path(dir) / "ld.lld", ec)) {
                    cached = 1;
                    break;
                }
            }
            start = end + 1;
        }
    }
    if (cached == 0) {
        std::fprintf(stderr, "[eshkol-run] warning: ld.lld not found on PATH; linking with the "
                             "default linker (large AArch64 binaries may need lld)\n");
    }
    return cached == 1;
}

#ifdef ESHKOL_LLVM_BACKEND_ENABLED

#include "llvm_codegen_opt_and_link.inc"

namespace eshkol::llvm_codegen_detail {
bool& replModeEnabled() { return g_repl_mode_enabled; }
std::mutex& replMutex() { return g_repl_mutex; }
std::unordered_map<std::string, uint64_t>& replFunctionAddresses() {
    return g_repl_function_addresses;
}
std::unordered_map<std::string, size_t>& replFunctionArities() {
    return g_repl_function_arities;
}
std::unordered_map<std::string, std::string>& replLambdaNames() {
    return g_repl_lambda_names;
}
std::unordered_set<std::string>& replPrivateSymbols() {
    return g_repl_private_symbols;
}
std::unordered_set<std::string>& replNativeCFunctions() {
    return g_repl_native_c_functions;
}
std::unordered_map<std::string, std::vector<std::string>>& replLambdaCaptures() {
    return g_repl_lambda_captures;
}
std::unordered_map<std::string, uint64_t>& replSymbolAddresses() {
    return g_repl_symbol_addresses;
}
std::unordered_map<std::string, std::pair<size_t, bool>>& replVariadicFunctions() {
    return g_repl_variadic_functions;
}
std::unordered_set<std::string>& replUserVariableNames() {
    return g_repl_user_variable_names;
}
std::unordered_set<std::string>& replUserFunctionNames() {
    return g_repl_user_function_names;
}
std::string replGlobalStorageSymbolNameLocked(const std::string& var_name) {
    return ::replGlobalStorageSymbolNameLocked(var_name);
}
std::string& sourceFilepath() { return g_source_filepath; }
std::string& sourceText() { return g_source_text; }
std::string& lastGeneratedLambdaName() { return last_generated_lambda_name; }
std::vector<LambdaSExprMetadata>& pendingLambdaSExprs() {
    return pending_lambda_sexprs;
}
void codegenErrorAt(const eshkol_ast_t* ast, const char* msg, ...) {
    va_list args;
    va_start(args, msg);
    char buf[1024];
    std::vsnprintf(buf, sizeof(buf), msg, args);
    va_end(args);
    codegen_error_at(ast, "%s", buf);
}
std::unordered_map<llvm::Function*, std::string>& lambdaSExprMap() { return lambda_sexpr_map; }
std::unordered_map<const eshkol_operations_t*, std::string>& lambdaAstToName() { return lambda_ast_to_name; }
bool& outliningMetadataCons() { return outlining_metadata_cons; }
uint32_t& sourceFileIdActive() { return g_source_file_id_active; }
bool& usesStdlib() { return g_uses_stdlib; }
bool& emitDebugInfo() { return g_emit_debug_info; }
}

// Helper function to check if a function name is a lambda name
// Handles both old format "lambda_N" and new format "prefix_lambda_N"
static bool isLambdaName(const std::string& name) {
    // Check for "_lambda_" anywhere (new format with module prefix)
    if (name.find("_lambda_") != std::string::npos) return true;
    // Check for "lambda_" at start (old format, still supported)
    if (name.find("lambda_") == 0) return true;
    return false;
}

static GlobalValue::LinkageTypes publicDefinitionLinkage(bool library_mode) {
    // REPL mode: use ExternalLinkage so the ResourceTracker-based hot-reload
    // path in ReplJITContext::addModule can actually replace definitions on
    // redefine. linkonce_odr would cause LLVM ORC to silently keep the first
    // definition (the "one definition rule" semantics), which defeats hot
    // reload — redefined functions would still point to the old code.
    if (g_repl_mode_enabled) {
        return GlobalValue::ExternalLinkage;
    }
    return library_mode
        ? GlobalValue::LinkOnceODRLinkage
        : GlobalValue::ExternalLinkage;
}

// Scheme allows top-level definitions with ordinary names such as `stat`,
// `open`, `close`, `time`, `free`, or `signal`. Emitting those as unmangled
// global linker symbols shadows libc/POSIX routines invoked by libeshkol and
// system libraries in the same process. Mangle colliding C/POSIX linker names
// uniformly across defining modules and imported declarations while leaving
// explicit C ABI exports (`:export` / `:export-name`) untouched.
static bool isReservedCLinkerSymbol(const std::string& name) {
    static const std::unordered_set<std::string> kReserved = {
        "stat", "lstat", "fstat", "fstatat", "stat64", "lstat64", "fstat64",
        "open", "openat", "creat", "close", "read", "write", "pread", "pwrite",
        "lseek", "pipe", "pipe2", "dup", "dup2", "fcntl", "ioctl", "poll", "ppoll",
        "select", "pselect", "kqueue", "kevent", "epoll_create", "epoll_ctl", "epoll_wait",
        "socket", "socketpair", "bind", "listen", "accept", "accept4", "connect",
        "send", "sendto", "sendmsg", "recv", "recvfrom", "recvmsg", "shutdown",
        "getsockopt", "setsockopt", "getsockname", "getpeername",
        "fork", "vfork", "execve", "execvp", "execv", "execl", "execlp",
        "wait", "waitpid", "kill", "killpg", "raise", "signal", "sigaction",
        "sigprocmask", "alarm", "pause", "exit", "_exit", "_Exit", "abort", "atexit",
        "mkdir", "mkdirat", "rmdir", "unlink", "unlinkat", "rename", "renameat",
        "link", "symlink", "readlink", "realpath", "chmod", "fchmod", "chown", "fchown",
        "access", "faccessat", "truncate", "ftruncate", "chdir", "fchdir", "getcwd",
        "umask", "chroot", "sync", "fsync", "fdatasync", "isatty", "ttyname",
        "opendir", "readdir", "closedir", "mkstemp", "mkdtemp",
        "mmap", "munmap", "mprotect", "msync", "madvise",
        "getpid", "getppid", "getuid", "geteuid", "getgid", "getegid",
        "setuid", "setgid", "setsid", "setpgid", "getpgid",
        "malloc", "calloc", "realloc", "free", "aligned_alloc", "posix_memalign",
        "memcpy", "memmove", "memset", "memcmp", "memchr",
        "strlen", "strnlen", "strcmp", "strncmp", "strcpy", "strncpy", "strcat", "strncat",
        "strchr", "strrchr", "strstr", "strtok", "strdup", "strndup", "strerror", "perror",
        "printf", "fprintf", "sprintf", "snprintf", "vprintf", "vfprintf", "vsprintf", "vsnprintf",
        "scanf", "fscanf", "sscanf", "puts", "fputs", "putchar", "getchar", "fgets", "fgetc", "fputc",
        "fopen", "fdopen", "freopen", "fclose", "fread", "fwrite", "fseek", "ftell", "rewind", "fflush",
        "remove", "tmpfile", "tmpnam", "setvbuf", "fileno", "feof", "ferror", "clearerr",
        "time", "clock", "clock_gettime", "gettimeofday", "difftime", "mktime",
        "localtime", "localtime_r", "gmtime", "gmtime_r", "strftime",
        "nanosleep", "sleep", "usleep",
        "getenv", "setenv", "unsetenv", "putenv", "system", "popen", "pclose",
        "dlopen", "dlsym", "dlclose", "dlerror",
        "sin", "cos", "tan", "asin", "acos", "atan", "atan2",
        "sinh", "cosh", "tanh", "asinh", "acosh", "atanh",
        "exp", "exp2", "expm1", "log", "log10", "log2", "log1p",
        "pow", "sqrt", "cbrt", "hypot", "ceil", "floor", "round", "trunc", "fabs", "fmod", "remainder",
        "erf", "erfc", "tgamma", "lgamma", "sinf", "cosf", "expf", "logf", "sqrtf", "powf",
        "rand", "srand", "random", "srandom", "drand48", "srand48",
        "qsort", "bsearch", "atoi", "atol", "atoll", "atof", "strtol", "strtoll", "strtoul", "strtod",
        "isalpha", "isdigit", "isalnum", "isspace", "isupper", "islower", "tolower", "toupper",
        "abs", "labs", "llabs", "div", "ldiv", "lldiv", "index", "rindex",
        "setjmp", "longjmp", "_setjmp", "_longjmp", "sigsetjmp", "siglongjmp"
    };
    return kReserved.find(name) != kReserved.end();
}

static std::string mangleSchemeFunctionLinkerName(const std::string& name) {
    if (isReservedCLinkerSymbol(name)) {
        return "__eshkol_fn_" + name;
    }
    return name;
}

static GlobalValue::LinkageTypes sexprGlobalLinkage(
    bool library_mode,
    GlobalValue::LinkageTypes local_non_windows = GlobalValue::LinkOnceODRLinkage
) {
#ifdef _WIN32
    if (library_mode || g_repl_mode_enabled) {
        return GlobalValue::WeakAnyLinkage;
    }
    return GlobalValue::InternalLinkage;
#else
    return (library_mode || g_repl_mode_enabled)
        ? GlobalValue::LinkOnceODRLinkage
        : local_non_windows;
#endif
}

bool EshkolLLVMCodeGen::ffiPointerArgGuardEnabled() const {
        return !freestanding_codegen_ && !wasm_codegen_;
    }

Value* EshkolLLVMCodeGen::sizeConst(uint64_t n) {
        return ConstantInt::get(size_type, n);
    }

Value* EshkolLLVMCodeGen::intPtrConst(uint64_t n) {
        return ConstantInt::get(intptr_type, n);
    }

Value* EshkolLLVMCodeGen::toIntPtr(Value* v) {
        if (v->getType() == intptr_type) return v;
        if (v->getType()->isIntegerTy()) {
            return builder->CreateIntCast(v, intptr_type, false);
        }
        return v;
    }

void EshkolLLVMCodeGen::markGlobalValueUsed(GlobalValue* value) {
        if (!value) return;
        SmallVector<GlobalValue*, 1> used_values;
        used_values.push_back(value);
        appendToUsed(*module, used_values);
    }

bool EshkolLLVMCodeGen::applyExportedSymbolName(const char* export_name,
                                 const char* source_name,
                                 GlobalValue* value) {
        if (!value || !export_name || g_repl_mode_enabled) {
            return true;
        }

        if (value->getName() == export_name) {
            return true;
        }

        if (GlobalValue* existing = module->getNamedValue(export_name)) {
            if (existing != value) {
                eshkol_error("exported symbol name '%s' for '%s' conflicts with an existing definition",
                             export_name, source_name ? source_name : value->getName().str().c_str());
                markFatalCodegenError();
                return false;
            }
        }

        value->setName(export_name);
        return true;
    }

void EshkolLLVMCodeGen::applyDefineObjectAttributes(const decltype(((eshkol_operations_t*)nullptr)->define_op)& def,
                                     GlobalObject* object) {
        if (!object) return;

        if (def.is_weak) {
            object->setLinkage(GlobalValue::WeakAnyLinkage);
        } else if (def.export_symbol && !g_repl_mode_enabled) {
            object->setLinkage(GlobalValue::ExternalLinkage);
            object->setVisibility(GlobalValue::DefaultVisibility);
            object->setDSOLocal(false);
        }

        if (def.link_section) {
            object->setSection(def.link_section);
        }

        applyExportedSymbolName(def.export_name, def.name, object);

        if (def.has_alignment) {
            if (auto* global = dyn_cast<GlobalVariable>(object)) {
                global->setAlignment(Align(def.alignment));
            } else if (auto* function = dyn_cast<Function>(object)) {
                function->setAlignment(Align(def.alignment));
            }
        }

        if (def.is_used) {
            markGlobalValueUsed(object);
        }
    }

void EshkolLLVMCodeGen::applyDefineVariableAttributes(const decltype(((eshkol_operations_t*)nullptr)->define_op)& def) {
        if (!def.name) return;

        Value* value = nullptr;
        auto global_it = global_symbol_table.find(def.name);
        if (global_it != global_symbol_table.end()) {
            value = global_it->second;
        } else {
            auto local_it = symbol_table.find(def.name);
            if (local_it != symbol_table.end()) {
                value = local_it->second;
            }
        }

        if (auto* object = dyn_cast_or_null<GlobalObject>(value)) {
            applyDefineObjectAttributes(def, object);
        }
    }

void EshkolLLVMCodeGen::applyDefineFunctionAttributes(const decltype(((eshkol_operations_t*)nullptr)->define_op)& def,
                                       Function* function) {
        if (!function) return;
        applyDefineObjectAttributes(def, function);
        if (def.is_no_return) {
            function->addFnAttr(Attribute::NoReturn);
        }
        if (def.is_naked) {
            function->addFnAttr(Attribute::Naked);
            naked_functions_.insert(function);
        }
        if (def.is_interrupt) {
            function->addFnAttr(Attribute::NoRedZone);
            function->addFnAttr(Attribute::NoImplicitFloat);
            function->addFnAttr("eshkol.interrupt", "true");
            interrupt_functions_.insert(function);
            no_alloc_functions_.insert(function);
        }
        if (def.is_no_alloc) {
            function->addFnAttr("eshkol.no-alloc", "true");
            no_alloc_functions_.insert(function);
        }
        if (def.is_arch_hal) {
            function->addFnAttr("eshkol.arch-hal", "true");
            arch_hal_functions_.insert(function);
        }
        if (def.is_fpu_safe) {
            function->addFnAttr("eshkol.fpu-safe", "true");
            fpu_safe_functions_.insert(function);
        }
    }

void EshkolLLVMCodeGen::applyExternFunctionAttributes(const decltype(((eshkol_operations_t*)nullptr)->extern_op)& ext,
                                       Function* function) {
        if (!function) return;
        if (ext.is_weak) {
            function->setLinkage(GlobalValue::ExternalWeakLinkage);
        }
        if (ext.is_no_return) {
            function->addFnAttr(Attribute::NoReturn);
        }
        if (ext.is_no_alloc) {
            function->addFnAttr("eshkol.no-alloc", "true");
            no_alloc_functions_.insert(function);
        }
    }

bool EshkolLLVMCodeGen::homoiconicRegistryEnabled() const {
        return !freestanding_codegen_ && !wasm_codegen_;
    }

bool EshkolLLVMCodeGen::timeoutInterruptPollEnabled() const {
        return !freestanding_codegen_ && !wasm_codegen_;
    }

void EshkolLLVMCodeGen::markFatalCodegenError() {
        fatal_codegen_error_ = true;
    }

EshkolLLVMCodeGen::EshkolLLVMCodeGen(const char* module_name, bool is_library_mode,
                       const char* target_triple,
                       bool is_freestanding_codegen,
                       bool is_freestanding_kernel_codegen) {
        // Determine target BEFORE any type initialization
        bool is_wasm32 = target_triple &&
                          std::string(target_triple).find("wasm32") != std::string::npos;
        library_mode = is_library_mode;
        freestanding_codegen_ = is_freestanding_codegen;
        freestanding_kernel_codegen_ = is_freestanding_kernel_codegen;
        shared_library_exports_ = is_library_mode && g_shared_library_exports;
        wasm_codegen_ = is_wasm32;
        fatal_codegen_error_ = false;
        // Create a sanitized module prefix for lambda naming
        module_prefix = module_name;
        // Replace non-alphanumeric chars with underscore
        for (char& c : module_prefix) {
            if (!std::isalnum(c)) c = '_';
        }
        context = std::make_unique<LLVMContext>();
        module = std::make_unique<Module>(module_name, *context);
        builder = std::make_unique<eshkol::CodegenIRBuilder>(*context);

        // Initialize type system with target awareness
        // wasm32: size_t = i32, native: size_t = i64
        types = std::make_unique<eshkol::TypeSystem>(*context, is_wasm32);

        // Target triple will be set after LLVM target initialization below.
        // The is_wasm32 flag already ensures TypeSystem uses correct size types.

        // Set local type pointers from TypeSystem for backward compatibility
        int64_type = types->getInt64Type();
        int32_type = types->getInt32Type();
        int16_type = types->getInt16Type();
        int8_type = types->getInt8Type();
        int1_type = types->getInt1Type();
        double_type = types->getDoubleType();
        void_type = types->getVoidType();
        ptr_type = types->getPtrType();
        tagged_value_type = types->getTaggedValueType();
        size_type = types->getSizeType();      // i32 on wasm32, i64 on native
        intptr_type = types->getIntPtrType();  // i32 on wasm32, i64 on native

        // Initialize function cache (lazy-loaded C library functions)
        funcs = std::make_unique<eshkol::FunctionCache>(*module, *types);

        current_function = nullptr;
        global_arena = nullptr; // Will be created in generateIR()
        arena_scope_depth = 0; // Initialize arena scope tracking
        ad_mode_active = nullptr; // Will be created in generateIR()
        ad_tape_stack = nullptr; // Will be created in generateIR()
        ad_tape_depth = nullptr; // Will be created in generateIR()

        // Initialize LLVM targets first (required before creating target machine)
        InitializeAllTargetInfos();
        InitializeAllTargets();
        InitializeAllTargetMCs();
        InitializeAllAsmParsers();
        InitializeAllAsmPrinters();

        // Set target triple (use WASM triple if target_triple param is set).
        // A bare-metal --target resolves through the embedded target table
        // to its canonical LLVM triple and machine description.
        const eshkol::profile::EmbeddedTarget* embedded_target =
            target_triple ? eshkol::profile::find_embedded_target(target_triple) : nullptr;
        std::string target_triple_str = embedded_target
            ? std::string(embedded_target->llvm_triple)
            : (target_triple ? std::string(target_triple) : sys::getDefaultTargetTriple());
#if LLVM_VERSION_MAJOR >= 21
        Triple target_triple_obj(target_triple_str);
        module->setTargetTriple(target_triple_obj);
#else
        Triple target_triple_obj(target_triple_str);
        module->setTargetTriple(target_triple_str);
#endif
        if (freestanding_kernel_codegen_) {
            module->addModuleFlag(Module::Error, kFreestandingKernelModuleFlag, 1u);
        }
        if (embedded_target) {
            module->addModuleFlag(Module::Error, kEmbeddedTargetModuleFlag,
                                  MDString::get(*context, embedded_target->name));
            if (target_triple_obj.isRISCV() && embedded_target->abi[0] != '\0') {
                // The RISC-V backend checks this flag against the
                // TargetMachine's ABI name, exactly as for clang -mabi=.
                module->addModuleFlag(Module::Error, "target-abi",
                                      MDString::get(*context, embedded_target->abi));
            }
        }

        // CRITICAL: Set DataLayout early so getTypeAllocSize returns correct values
        // This must be done before any allocations that depend on struct sizes
        // Use the process target configuration for the module's data layout.
        // This is host-specialized by default; the isolated stdlib compiler
        // process can request a baseline CPU for redistributable artifacts.
        initializeCachedTargetInfo();

        std::string error;
#if LLVM_VERSION_MAJOR >= 21
        const Target* target = TargetRegistry::lookupTarget(target_triple_obj, error);
#else
        const Target* target = TargetRegistry::lookupTarget(target_triple_str, error);
#endif
        if (target && !is_wasm32) {
            // Only set data layout for native targets — WASM data layout is set in compile step.
            // Host CPU/features describe only the host triple; any other
            // triple uses its embedded description or the generic baseline,
            // the same rule the object emitter applies.
            TargetOptions options;
            std::string cpu_name = "generic";
            std::string feature_string;
            if (embedded_target) {
                cpu_name = embedded_target->cpu;
                feature_string = effectiveEmbeddedTargetFeatures(*embedded_target, freestanding_kernel_codegen_);
                applyEmbeddedTargetOptions(*embedded_target, options, freestanding_kernel_codegen_);
            } else if (target_triple_str == g_cached_target_triple) {
                cpu_name = g_cached_cpu_name;
                feature_string = g_cached_features;
            }
            std::unique_ptr<TargetMachine> target_machine(
#if LLVM_VERSION_MAJOR >= 21
                target->createTargetMachine(target_triple_obj, cpu_name, feature_string,
                                           options, Reloc::PIC_));
#else
                target->createTargetMachine(target_triple_str, cpu_name, feature_string,
                                           options, Reloc::PIC_));
#endif
            if (target_machine) {
                module->setDataLayout(target_machine->createDataLayout());
                eshkol_debug("Set data layout for target: %s (cpu: %s)",
                            target_triple_str.c_str(), cpu_name.c_str());
            }
        }

        // Register HoTT return types for builtin functions
        registerBuiltinReturnTypes();
    }

#include "llvm_codegen_generate_ir.inc"
#include "llvm_codegen_declarations_exports.inc"
#include "llvm_codegen_ast_dispatch.inc"

namespace eshkol::llvm_codegen_detail {
llvm::GlobalValue::LinkageTypes sexprGlobalLinkage(
    bool library_mode, llvm::GlobalValue::LinkageTypes local_non_windows) {
    return ::sexprGlobalLinkage(library_mode, local_non_windows);
}
llvm::Value* resolveRegionAlias(llvm::IRBuilder<>& b, llvm::Module& module,
                                llvm::Type* tagged, llvm::Value* value) {
    return ::resolveRegionAlias(b, module, tagged, value);
}
} // namespace eshkol::llvm_codegen_detail


#include "llvm_codegen_c_api.inc"

#endif // ESHKOL_LLVM_BACKEND_ENABLED
