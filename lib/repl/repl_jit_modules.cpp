//
// Copyright (C) tsotchke
//
// SPDX-License-Identifier: MIT
//
// Stdlib/module loading, ABI verification, and macro persistence for ReplJITContext
// (extracted from repl_jit.cpp).
//

#include "repl_jit_internal.h"
#if defined(_WIN32) && (defined(_M_ARM64) || defined(__aarch64__))
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif
#include <eshkol/eshkol.h>
#include <eshkol/abi_fingerprint.h>
#include <eshkol/frontend/ast_strings.h>
#include <eshkol/frontend/source_paths.h>
#include <eshkol/llvm_backend.h>
#include <eshkol/module_visibility.h>
#include <eshkol/platform_runtime.h>
#include <eshkol/module_resolver.h>
#include <eshkol/stdlib_identity.h>
#include <eshkol/core/reader_limits.h>
#include "../frontend/library_registry.h"

#include "jit_target_config.h"
#include "jit_parallel_init.h"
#include <llvm/Support/Errc.h>
#include <llvm/TargetParser/Host.h>
#include <llvm/ExecutionEngine/Orc/LLJIT.h>
#include <llvm/ExecutionEngine/Orc/Core.h>
#include <llvm/ExecutionEngine/Orc/ThreadSafeModule.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/Bitcode/BitcodeReader.h>
#include <llvm/Support/MemoryBuffer.h>
#include <llvm/Support/FileSystem.h>
#include <llvm/Support/xxhash.h>
#include <llvm/Support/raw_ostream.h>
#include <llvm/ADT/StringExtras.h>
#include <llvm/ADT/SmallString.h>
#include <llvm/IR/LegacyPassManager.h>
#include <llvm/Object/ObjectFile.h>

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <set>
#include <sstream>
#include <vector>

using namespace llvm;
using namespace llvm::orc;

namespace eshkol {

using repl_detail::configure_jit_target_machine_builder;
using repl_detail::strip_repl_version_suffix;
using repl_detail::parseAllAstsFromString;
using repl_detail::resolveModulePath;

/**
 * @brief Locates the precompiled stdlib.o object file.
 *
 * Resolution goes through the shared, location-major install roots
 * (platform::install_library_roots): $ESHKOL_LIB_DIR, then the directory
 * holding this executable's real path and its ../lib{,/eshkol}, then the
 * working directory's build trees, then the system prefixes. The driver's
 * run-cache key fingerprints the same resolution (eshkol-run.cpp
 * findBuildArtifact), so the cache can never be keyed on a different copy
 * than the one loaded here.
 *
 * @return The resolved path, or an empty string if no root carries it.
 */
static std::string findStdlibObject() {
    return eshkol::stdlib_identity::resolve_artifact(
        platform::install_library_roots(), "stdlib.o").path;
}

/**
 * @brief Checks that a precompiled object was built against this object ABI.
 *
 * The link-time guard in inc/eshkol/abi_fingerprint.h catches a mixed *link*.
 * It cannot catch a mixed *load*: an object added to a running JIT that already
 * defines the runtime's guard symbol resolves against whatever is in the
 * process, and ORC materialises lazily, so an object built against the other
 * header layout can sit in the dylib and only misbehave later — or, worse,
 * never fail loudly at all, because the sites that read a header do not consult
 * a symbol. Reading the object's own symbol table is the one check available
 * before any of its code runs.
 *
 * Every module the compiler emits carries a reference to the guard symbol,
 * whose name spells the layout it was built for. So the object states its ABI,
 * and disagreement is decidable here rather than being discovered as wrong
 * arithmetic somewhere downstream.
 *
 * @param buffer The object file's bytes.
 * @param foreign Set to the guard symbol the object actually names, when it
 *        names one that is not ours.
 * @return true if the object may be loaded by the ABI check: it either names
 *         this build's guard symbol or names none. The stdlib identity check
 *         runs separately and rejects unstamped stdlib objects before load.
 */
static bool objectMatchesRunningAbi(llvm::MemoryBufferRef buffer,
                                    std::string& foreign) {
    static constexpr llvm::StringRef kGuardPrefix = "eshkol_object_abi_v";
    const llvm::StringRef expected(static_cast<const char*>(ESHKOL_ABI_FINGERPRINT_NAME));

    auto obj_or_err = llvm::object::ObjectFile::createObjectFile(buffer);
    if (!obj_or_err) {
        // Not a readable object; the loader below will report its own error.
        consumeError(obj_or_err.takeError());
        return true;
    }

    for (const llvm::object::SymbolRef& sym : (*obj_or_err)->symbols()) {
        auto name_or_err = sym.getName();
        if (!name_or_err) {
            consumeError(name_or_err.takeError());
            continue;
        }
        llvm::StringRef name = *name_or_err;
        // Mach-O prefixes global symbols with an underscore; compare on the
        // payload rather than requiring the caller to know the platform.
        name.consume_front("_");
        if (!name.starts_with(kGuardPrefix)) {
            continue;
        }
        if (name == expected) {
            return true;
        }
        foreign = name.str();
        return false;
    }
    return true;
}

/**
 * @brief Locates the precompiled stdlib.bc bitcode file.
 *
 * Same shared, location-major roots as findStdlibObject() — the JIT must load
 * the bitcode belonging to the install whose compiler is running, not a copy
 * left in a system prefix by an older one.
 *
 * @return The resolved path, or an empty string if no root carries it.
 */
static std::string findStdlibBitcode() {
    return eshkol::stdlib_identity::resolve_artifact(
        platform::install_library_roots(), "stdlib.bc").path;
}

// Discover and register stdlib symbols dynamically from .bc metadata.
// No hardcoded function lists — iterates the bitcode module's IR to find
// all exported functions (names + arities) and _sexpr globals.
/**
 * @brief Discovers all stdlib functions and data globals by parsing stdlib.bc's IR, and registers them with the REPL's compiler-visible symbol tables.
 *
 * When stdlib.bc is available, iterates every non-declaration,
 * non-internal-linkage function to register
 * its name/arity (via eshkol_repl_register_function() and
 * defined_lambdas_/registered_lambdas_), reading back the `eshkol-variadic`
 * function attribute where present so REPL callers know how many trailing
 * arguments to cons into a rest list. It also registers `_sexpr` metadata
 * globals and externally linked `eshkol_tagged_value`-typed data globals
 * (top-level `(define name expr)` bindings) so codegen does not attempt to
 * redefine them and so closures capturing those names can resolve them. Uses
 * bitcode (not the precompiled object) specifically because it preserves
 * original (unscalarized) IR types, giving accurate arities. Falls back to a
 * warning if stdlib.bc is unavailable, in which case stdlib symbol discovery
 * is disabled.
 */
namespace {

struct StdlibSymbolManifest {
    std::vector<std::pair<std::string, size_t>> functions;
    std::vector<std::pair<std::string, size_t>> variadics;
    std::vector<std::string> globals;
};

static std::filesystem::path stdlibJitCacheBasePath(
    const std::string& bc_path, uint64_t content_hash) {
    std::string triple = llvm::sys::getProcessTriple();
    for (char& c : triple) {
        if (c == '/' || c == '\\' || c == ':') c = '_';
    }
    std::filesystem::path bc_fs(bc_path);
    return bc_fs.parent_path() /
           ("stdlib-jit-v5-" + llvm::utohexstr(content_hash) + "-" +
            triple + "-" + ESHKOL_OBJECT_ABI_CACHE_TAG);
}

static bool readStdlibSymbolManifest(const std::filesystem::path& cache_path,
                                     StdlibSymbolManifest& out) {
    std::ifstream in(cache_path);
    if (!in.is_open()) return false;

    std::string header;
    if (!std::getline(in, header)) return false;
    const std::string expected_header =
        std::string("ESHKOL_STDLIB_SYMS_V1 ") + ESHKOL_STDLIB_IDENTITY_SYMBOL;
    if (header != expected_header) return false;

    out.functions.clear();
    out.variadics.clear();
    out.globals.clear();

    bool saw_end = false;
    size_t expected_funcs = 0, expected_globals = 0, expected_variadics = 0;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        if (line.size() > 2 && line[0] == 'F' && line[1] == ' ') {
            size_t sp = line.find(' ', 2);
            if (sp == std::string::npos || sp + 1 >= line.size()) return false;
            try {
                size_t arity = std::stoull(line.substr(2, sp - 2));
                out.functions.emplace_back(line.substr(sp + 1), arity);
            } catch (...) {
                return false;
            }
        } else if (line.size() > 2 && line[0] == 'V' && line[1] == ' ') {
            size_t sp = line.find(' ', 2);
            if (sp == std::string::npos || sp + 1 >= line.size()) return false;
            try {
                size_t fixed_params = std::stoull(line.substr(2, sp - 2));
                out.variadics.emplace_back(line.substr(sp + 1), fixed_params);
            } catch (...) {
                return false;
            }
        } else if (line.size() > 2 && line[0] == 'G' && line[1] == ' ') {
            out.globals.push_back(line.substr(2));
        } else if (line.rfind("END ", 0) == 0) {
            std::istringstream iss(line.substr(4));
            if (!(iss >> expected_funcs >> expected_globals >> expected_variadics)) {
                return false;
            }
            saw_end = true;
            break;
        } else {
            return false;
        }
    }

    return saw_end &&
           out.functions.size() == expected_funcs &&
           out.globals.size() == expected_globals &&
           out.variadics.size() == expected_variadics;
}

static void writeStdlibSymbolManifest(const std::filesystem::path& cache_path,
                                      const StdlibSymbolManifest& manifest) {
    SmallString<256> tmp_path;
    int tmp_fd = -1;
    if (sys::fs::createUniqueFile(cache_path.string() + ".%%%%%%.tmp", tmp_fd, tmp_path)) {
        return;
    }
    {
        raw_fd_ostream os(tmp_fd, true);
        os << "ESHKOL_STDLIB_SYMS_V1 " << ESHKOL_STDLIB_IDENTITY_SYMBOL << "\n";
        for (const auto& [name, arity] : manifest.functions) {
            os << "F " << arity << " " << name << "\n";
        }
        for (const auto& [name, fixed_params] : manifest.variadics) {
            os << "V " << fixed_params << " " << name << "\n";
        }
        for (const auto& name : manifest.globals) {
            os << "G " << name << "\n";
        }
        os << "END " << manifest.functions.size() << " "
           << manifest.globals.size() << " " << manifest.variadics.size() << "\n";
        os.flush();
        if (!os.has_error()) {
            os.close();
            std::error_code ec;
            std::filesystem::rename(tmp_path.c_str(), cache_path, ec);
        } else {
            os.clear_error();
            os.close();
        }
    }
    sys::fs::remove(tmp_path);
}

} // namespace

void ReplJITContext::registerStdlibSymbols() {
    auto apply_manifest = [this](const StdlibSymbolManifest& manifest) {
        for (const auto& [name, arity] : manifest.functions) {
            eshkol_repl_register_function(name.c_str(), 0, arity);
            defined_lambdas_[name] = {name, arity};
            registered_lambdas_.insert(name);
        }
        for (const auto& [name, fixed_params] : manifest.variadics) {
            eshkol_repl_register_variadic_function(name.c_str(), fixed_params, true);
        }
        for (const auto& name : manifest.globals) {
            eshkol_repl_register_symbol(name.c_str(), 0);
            defined_globals_.insert(name);
        }
    };

    // Dynamic discovery: use sidecar symbol-manifest cache keyed by stdlib.bc
    // content hash + target triple + ABI tag so cached JIT startups skip
    // parsing stdlib.bc completely. On cache miss, lazily parse stdlib.bc
    // (headers/declarations/globals only — no function body materialization)
    // and populate the sidecar manifest atomically.
    std::string bc_path = findStdlibBitcode();
    if (!bc_path.empty()) {
        auto buf_or_err = MemoryBuffer::getFile(bc_path);
        if (buf_or_err) {
            const uint64_t content_hash = llvm::xxh3_64bits((*buf_or_err)->getBuffer());
            std::filesystem::path syms_cache =
                stdlibJitCacheBasePath(bc_path, content_hash).string() + "-syms.cache";

            StdlibSymbolManifest manifest;
            std::error_code ec;
            if (std::filesystem::exists(syms_cache, ec) &&
                readStdlibSymbolManifest(syms_cache, manifest)) {
                apply_manifest(manifest);
                std::cerr << "[REPL] Discovered " << manifest.functions.size()
                          << " functions, " << manifest.globals.size()
                          << " globals, " << manifest.variadics.size()
                          << " variadic entries from stdlib symbol cache"
                          << std::endl;
                return;
            }

            auto ctx = std::make_unique<LLVMContext>();
            auto mod_or_err = getLazyBitcodeModule(
                buf_or_err->get()->getMemBufferRef(), *ctx,
                /*ShouldLazyLoadMetadata=*/true);
            if (mod_or_err) {
                Module& mod = **mod_or_err;

                for (auto& F : mod) {
                    if (F.isDeclaration()) continue;
                    if (F.hasInternalLinkage()) continue;
                    std::string name = F.getName().str();
                    // Skip internal compiler-generated names
                    if (name.rfind("__eshkol_", 0) == 0) continue;
                    if (name.rfind("lambda_", 0) == 0) continue;
                    if (name == "main") continue;

                    size_t arity = F.arg_size();
                    manifest.functions.emplace_back(name, arity);

                    // Scheme-level variadic signature is erased from the IR
                    // (make-list, partial, log-info, etc. all lower to a single
                    // tagged_value arg — indistinguishable from a 1-arg fixed
                    // function at the bitcode level). The compiler writes
                    // fixed-param count into the "eshkol-variadic" string
                    // attribute when the define lowers; read it back here so a
                    // REPL caller crossing from user code into precompiled
                    // stdlib knows to cons surplus args into a rest list. Skip
                    // this step and e.g. `(make-list 3 'x)` silently packs the
                    // second arg as the whole args list and `(cdr args)` in
                    // the stdlib body reads garbage.
                    if (F.hasFnAttribute("eshkol-variadic")) {
                        auto attr = F.getFnAttribute("eshkol-variadic");
                        size_t fixed_params = 0;
                        try {
                            fixed_params = std::stoul(attr.getValueAsString().str());
                        } catch (...) {
                            fixed_params = 0;
                        }
                        manifest.variadics.emplace_back(name, fixed_params);
                    }
                }

                for (auto& G : mod.globals()) {
                    std::string name = G.getName().str();
                    if (name.empty()) continue;

                    // _sexpr globals: int64 alias to S-expression metadata.
                    // Registered so codegen doesn't redefine them.
                    if (name.size() > 6 && name.compare(name.size() - 6, 6, "_sexpr") == 0) {
                        manifest.globals.push_back(name);
                        continue;
                    }

                    // Tagged-value data globals: top-level `(define name expr)`
                    // where `expr` is a value (not a lambda) lowers to a
                    // GlobalVariable of type `eshkol_tagged_value`. Without
                    // this registration, references to such names from inside
                    // a `delay`-generated lambda or any free-var-captured
                    // closure body fall through to the "Undefined variable"
                    // error in lib/backend/llvm_codegen.cpp:7518 — the codegen
                    // path that emits an external GlobalVariable load (~7480)
                    // is gated on g_repl_symbol_addresses containing the name.
                    //
                    // Discovered while implementing SRFI 41 streams (#174):
                    // `stream-null` is the empty stream, defined as a plain
                    // value at module top level. `(stream-cons head (delay
                    // stream-null))` failed because `stream-null` inside the
                    // delay's lambda was not findable.
                    if (G.hasInternalLinkage() || G.hasPrivateLinkage()) continue;
                    if (name.rfind("__eshkol_", 0) == 0) continue;
                    if (name.rfind("llvm.", 0) == 0) continue;

                    llvm::Type* gt = G.getValueType();
                    if (gt && gt->isStructTy()) {
                        auto* st = llvm::cast<llvm::StructType>(gt);
                        if (st->hasName() && st->getName() == "eshkol_tagged_value") {
                            manifest.globals.push_back(name);
                        }
                    }
                }

                apply_manifest(manifest);
                writeStdlibSymbolManifest(syms_cache, manifest);

                std::cerr << "[REPL] Discovered " << manifest.functions.size() << " functions, "
                          << manifest.globals.size() << " globals, "
                          << manifest.variadics.size() << " variadic entries "
                          << "from stdlib.bc" << std::endl;
                return;
            } else {
                consumeError(mod_or_err.takeError());
            }
        }
    }

    // Fallback: if .bc not available, we can't discover symbols dynamically.
    // This means tryResolveReplFunction won't find stdlib symbols.
    std::cerr << "Warning: stdlib.bc not found — stdlib symbol discovery unavailable" << std::endl;
}

/**
 * @brief Loads the Eshkol standard library into the JIT session, trying progressively slower fallback paths until one succeeds.
 *
 * Idempotent (returns true immediately if already loaded). Tries, in order:
 * (1) a cached, JIT-ABI-matched stdlib object file keyed on a content hash of
 * stdlib.bc plus the target triple — emitted once with the exact
 * TargetMachine configuration (host CPU, PIC, platform-correct code model,
 * CodeGenOptLevel::None, and per-function/data sections where Branch26 range
 * extension requires them) the JIT itself uses, then added via addObjectFile() on every
 * subsequent run to skip SelectionDAG entirely; (2) parsing stdlib.bc
 * directly and adding it as an ORC IR module, keeping stdlib in the same
 * compilation pipeline as REPL-compiled code so aggregate tagged-value
 * arguments use a consistent ABI; (3) the legacy precompiled stdlib.o via
 * addObjectFile() for installations that have not shipped stdlib.bc; and
 * (4) JIT-compiling the stdlib from source via loadModule() only when no
 * precompiled artifact was found. A found incompatible or unreadable artifact
 * returns an LLVM error instead of falling through to source. On success,
 * registers stdlib symbols
 * (registerStdlibSymbols()) and explicitly invokes
 * `__eshkol_lib_init__`/`__eshkol_init_parallel_workers` since ORC does not
 * reliably run Eshkol's library/global-ctor initializers for REPL preloads.
 * @return success if loaded (or already loaded); an LLVM error for an
 *         incompatible/unreadable artifact or failed source fallback.
 */
llvm::Error ReplJITContext::loadStdlib() {
    if (stdlib_loaded_) {
        return llvm::Error::success();  // Already loaded — idempotent.
    }

    if (!jit_) {
        initializeJIT();
    }

    auto run_stdlib_initializers = [this](const std::string& source_path) {
        // Run the stdlib module-level initializer. Compiled binaries call
        // __eshkol_lib_init__(arena) from main() to populate every module-local
        // define (e.g. core.data.base64's base64-chars alphabet, core.json's
        // JSON_SPACE, core.testing's counters). ORC does not call this Eshkol
        // library initializer for REPL preloads, so invoke it explicitly with
        // the shared REPL arena.
        if (auto lib_init = jit_->lookup("__eshkol_lib_init__")) {
            using LibInitFn = void (*)(void*);
            auto fn = reinterpret_cast<LibInitFn>(lib_init->getValue());
#if defined(_WIN32) && (defined(_M_ARM64) || defined(__aarch64__))
            static std::vector<std::pair<uintptr_t, std::string>> g_win_arm64_syms;
            g_win_arm64_syms.clear();
            auto record_sym = [this](const std::string& name) {
                if (auto sym = jit_->lookup(name)) {
                    g_win_arm64_syms.emplace_back(static_cast<uintptr_t>(sym->getValue()), name);
                } else {
                    consumeError(sym.takeError());
                }
            };
            record_sym("__eshkol_lib_init__");
            for (const auto& kv : defined_lambdas_) {
                record_sym(kv.first);
            }
            std::sort(g_win_arm64_syms.begin(), g_win_arm64_syms.end());
            auto veh = [](PEXCEPTION_POINTERS ep) -> LONG {
                if (ep && ep->ExceptionRecord && ep->ExceptionRecord->ExceptionCode == EXCEPTION_ACCESS_VIOLATION) {
                    auto* er = ep->ExceptionRecord;
                    auto* cr = ep->ContextRecord;
                    uintptr_t pc = reinterpret_cast<uintptr_t>(er->ExceptionAddress);
                    uintptr_t lr = cr ? static_cast<uintptr_t>(cr->Lr) : 0;
                    auto fmt_sym = [](uintptr_t addr) -> std::string {
                        auto it = std::upper_bound(
                            g_win_arm64_syms.begin(), g_win_arm64_syms.end(),
                            std::make_pair(addr, std::string("\xff")));
                        if (it == g_win_arm64_syms.begin()) return "<?>";
                        --it;
                        std::ostringstream oss;
                        oss << it->second << "+0x" << std::hex << (addr - it->first);
                        return oss.str();
                    };
                    std::cerr << "[REPL-WIN-ARM64] AV pc=" << er->ExceptionAddress
                              << " (" << fmt_sym(pc) << ")"
                              << " lr=" << reinterpret_cast<void*>(lr)
                              << " (" << fmt_sym(lr) << ")"
                              << " sp=" << reinterpret_cast<void*>(cr ? cr->Sp : 0)
                              << " fp=" << reinterpret_cast<void*>(cr ? cr->Fp : 0)
                              << " op=" << (er->NumberParameters > 0 ? er->ExceptionInformation[0] : 99)
                              << " addr=" << reinterpret_cast<void*>(er->NumberParameters > 1 ? er->ExceptionInformation[1] : 0)
                              << std::endl;
                    if (cr) {
                        std::cerr << "[REPL-WIN-ARM64] regs" << std::hex;
                        for (int r = 0; r <= 10; ++r) {
                            std::cerr << " x" << std::dec << r << "=0x" << std::hex << cr->X[r];
                        }
                        std::cerr << std::dec << std::endl;
                    }
                    if (pc >= 16) {
                        const auto* insns = reinterpret_cast<const uint32_t*>(pc - 8);
                        std::cerr << "[REPL-WIN-ARM64] insns@pc-8:" << std::hex
                                  << " " << insns[0] << " " << insns[1]
                                  << " [" << insns[2] << "] " << insns[3]
                                  << std::dec << std::endl;
                    }
                }
                return EXCEPTION_CONTINUE_SEARCH;
            };
            PVOID veh_handle = AddVectoredExceptionHandler(1, veh);
            std::cerr << "[REPL-WIN-ARM64] calling __eshkol_lib_init__@" << reinterpret_cast<void*>(fn)
                      << " arena=" << shared_arena_ << " syms=" << g_win_arm64_syms.size() << std::endl;
            fn(shared_arena_);
            if (veh_handle) RemoveVectoredExceptionHandler(veh_handle);
            std::cerr << "[REPL-WIN-ARM64] __eshkol_lib_init__ returned" << std::endl;
#else
            fn(shared_arena_);
#endif
        } else {
            consumeError(lib_init.takeError());
            std::cerr << "[REPL] Warning: stdlib loaded from " << source_path
                      << " but __eshkol_lib_init__ was not found — module "
                         "constants remain zero-initialised."
                      << std::endl;
        }

        // __eshkol_init_parallel_workers is emitted into llvm.global_ctors,
        // but REPL stdlib loading has historically not relied on ORC ctor
        // execution. Call it explicitly so the parallel runtime sees the same
        // worker registrations regardless of whether stdlib came from bitcode,
        // an object file, or a future loader path.
        auto pw_init = jit_->lookup(eshkol::kJitStdlibParallelInitializer);
        if (!pw_init) {
            consumeError(pw_init.takeError());
            // Legacy AOT objects on ELF/Mach-O expose the original name.
            pw_init = jit_->lookup("__eshkol_init_parallel_workers");
        }
        if (pw_init) {
            using PWInitFn = void (*)(void);
            auto fn = reinterpret_cast<PWInitFn>(pw_init->getValue());
            fn();
        } else {
            consumeError(pw_init.takeError());
        }
    };

    // === Fast path #0: cached, JIT-ABI-matched stdlib OBJECT ===
    // SelectionDAG codegen of the ~55 MB stdlib IR dominates every COLD `-r` run
    // (~58 s, profiler-confirmed) and is repeated whenever the per-program
    // run-cache is forfeited — e.g. any program that `(require ...)`s an edited
    // user module. We emit the stdlib object ONCE (keyed on stdlib.bc content +
    // target triple) and `addObjectFile` it on every later run: no IR parse, no
    // cross-context clone, no SelectionDAG.
    //
    // Why this is ABI-safe where the legacy AOT stdlib.o was not: we emit with
    // the EXACT TargetMachine config the JIT uses for user code (host CPU, PIC,
    // the platform-correct code model, and CodeGenOptLevel::None). The historic 3-arg corruption
    // came from an OptLevel/scalarization mismatch vs the JIT — matching it here
    // removes that boundary. And addObjectFile -> JITLink inserts AArch64
    // Branch26 range-extension stubs, the cross-platform fix (Mach-O/ELF/COFF)
    // for "relocation target out of range" once stdlib outgrows ±128 MB.
    {
        std::string bc_path = findStdlibBitcode();
        if (!bc_path.empty()) {
            if (auto bc_buf = MemoryBuffer::getFile(bc_path)) {
                // A cache entry is derived from this bitcode, so reject foreign
                // bitcode before either creating or reusing its object cache.
                // Use lazy bitcode loading: the identity global lives at module
                // level, so no function bodies need to be materialized.
                auto identity_ctx = std::make_unique<LLVMContext>();
                auto identity_mod = getLazyBitcodeModule(
                    (*bc_buf)->getMemBufferRef(), *identity_ctx,
                    /*ShouldLazyLoadMetadata=*/true);
                std::string bc_identity;
                const bool bc_identity_ok = identity_mod &&
                    eshkol::stdlib_identity::matches_module(
                        **identity_mod, bc_identity);
                if (!bc_identity_ok) {
                    std::string reason = bc_identity;
                    if (!identity_mod) reason = toString(identity_mod.takeError());
                    return llvm::createStringError(
                        llvm::errc::invalid_argument,
                        "rejecting stdlib.bc %s: %s; expected %s",
                        bc_path.c_str(),
                        reason.empty() ? "unreadable bitcode" : reason.c_str(),
                        static_cast<const char*>(ESHKOL_STDLIB_IDENTITY_SYMBOL));
                } else {
                    uint64_t content_hash = llvm::xxh3_64bits((*bc_buf)->getBuffer());
                    std::string triple = llvm::sys::getProcessTriple();
                    for (char& c : triple)
                        if (c == '/' || c == '\\' || c == ':') c = '_';
                    std::filesystem::path bc_fs(bc_path);
                    // Bump the version tag whenever the emit config below changes
                    // (code model, sections, opt level, or external-data import
                    // lowering) so an existing cached object built with a different
                    // contract is not reused.
                    //
                    // The object ABI is part of that contract and is named
                    // explicitly. It is tempting to argue it is already covered:
                    // flipping the layout rebuilds stdlib.bc, whose content hash is
                    // in the key. But that only holds where stdlib.bc is rebuilt.
                    // An installation that ships a prebuilt stdlib.bc and changes
                    // only the runtime keeps the same content hash and the same
                    // triple, and would be handed back an object compiled for the
                    // other header layout — which links, runs, and reads the wrong
                    // bytes. The tag comes from the same four numbers as the link
                    // guard, so it renames itself when the layout moves.
                    // v5 exports the JIT worker initializer; a v4 Windows object
                    // cannot satisfy LLJIT's explicit registration lookup.
                    std::filesystem::path cache_o =
                        bc_fs.parent_path() /
                        ("stdlib-jit-v5-" + llvm::utohexstr(content_hash) + "-" +
                         triple + "-" + ESHKOL_OBJECT_ABI_CACHE_TAG + ".o");

                    std::error_code ec;
                    bool have_obj = std::filesystem::exists(cache_o, ec);
                    if (!have_obj) {
#if defined(_WIN32) && (defined(_M_ARM64) || defined(__aarch64__))
                        std::cerr << "[REPL-WIN-ARM64] emitting cached stdlib object: " << cache_o.string() << std::endl;
#endif
                        auto emit_ctx = std::make_unique<LLVMContext>();
                        auto emit_mod =
                            parseBitcodeFile((*bc_buf)->getMemBufferRef(), *emit_ctx);
                        if (emit_mod) {
                            auto emit_jtmb = orc::JITTargetMachineBuilder::detectHost();
                            if (emit_jtmb) {
                                configure_jit_target_machine_builder(*emit_jtmb);
                                if (auto emit_tm = emit_jtmb->createTargetMachine()) {
                                    (*emit_mod)->setDataLayout(
                                        (*emit_tm)->createDataLayout());
                                    (*emit_mod)->setTargetTriple(
                                        (*emit_tm)->getTargetTriple());
                                    eshkol::prepare_jit_module_for_target(
                                        **emit_mod, (*emit_tm)->getTargetTriple());
                                    eshkol::expose_jit_parallel_initializer(
                                        **emit_mod,
                                        eshkol::kJitStdlibParallelInitializer);
                                    // Each process owns its temporary inode. A shared
                                    // .tmp lets another writer truncate a published object.
                                    SmallString<256> tmp_o;
                                    int tmp_fd = -1;
                                    std::error_code wec = sys::fs::createUniqueFile(
                                        cache_o.string() + ".%%%%%%.tmp", tmp_fd, tmp_o);
                                    if (!wec) {
                                        raw_fd_ostream os(tmp_fd, true);
                                        legacy::PassManager pm;
                                        bool emitted = !(*emit_tm)->addPassesToEmitFile(
                                                pm, os, nullptr,
                                                CodeGenFileType::ObjectFile);
                                        if (emitted) {
                                            pm.run(**emit_mod);
                                            os.flush();
                                        }
                                        os.close();
                                        if (emitted && !os.has_error()) {
                                                std::filesystem::rename(
                                                    tmp_o.c_str(), cache_o, ec);
                                                // Another process may have published first.
                                                have_obj = std::filesystem::exists(cache_o, ec);
                                        } else if (os.has_error()) {
                                            os.clear_error();
                                        }
                                        sys::fs::remove(tmp_o);
                                    }
                                } else {
                                    consumeError(emit_tm.takeError());
                                }
                            } else {
                                consumeError(emit_jtmb.takeError());
                            }
                        } else {
                            consumeError(emit_mod.takeError());
                        }
                    }

                    if (have_obj) {
                        auto obj_buf = MemoryBuffer::getFile(cache_o.string());
                        if (!obj_buf) {
                            return llvm::createStringError(
                                obj_buf.getError(),
                                "rejecting cached stdlib object %s: could not read object",
                                cache_o.string().c_str());
                        }
                        {
                            // Belt to the key's braces. The tag above keeps a
                            // foreign-ABI object from being *named*; this keeps one
                            // from being *loaded* if it is reached by any other
                            // route (a hand-copied cache dir, a partially upgraded
                            // install). Cheap, and the failure it prevents is
                            // silent.
                            std::string foreign;
                            std::string cached_identity;
                            const bool identity_ok =
                                eshkol::stdlib_identity::matches_object(
                                    (*obj_buf)->getMemBufferRef(), cached_identity);
                            if (!identity_ok) {
                                return llvm::createStringError(
                                    llvm::errc::invalid_argument,
                                    "rejecting cached stdlib object %s: %s; expected %s",
                                    cache_o.string().c_str(), cached_identity.c_str(),
                                    static_cast<const char*>(ESHKOL_STDLIB_IDENTITY_SYMBOL));
                            }
                            if (!objectMatchesRunningAbi(
                                    (*obj_buf)->getMemBufferRef(), foreign)) {
                                return llvm::createStringError(
                                    llvm::errc::invalid_argument,
                                    "rejecting cached stdlib object %s built for a different object ABI (%s, this build is %s)",
                                    cache_o.string().c_str(), foreign.c_str(),
                                    static_cast<const char*>(ESHKOL_ABI_FINGERPRINT_NAME));
                            }
                        }
                        {
                            auto& dylib = jit_->getMainJITDylib();
#if defined(_WIN32) && (defined(_M_ARM64) || defined(__aarch64__))
                            std::cerr << "[REPL-WIN-ARM64] addObjectFile (" << (*obj_buf)->getBufferSize() << " B)" << std::endl;
#endif
                            if (auto err =
                                    jit_->addObjectFile(dylib, std::move(*obj_buf))) {
                                consumeError(std::move(err));  // fall through to IR path
                            } else {
#if defined(_WIN32) && (defined(_M_ARM64) || defined(__aarch64__))
                                std::cerr << "[REPL-WIN-ARM64] registerStdlibSymbols + run_stdlib_initializers" << std::endl;
#endif
                                registerStdlibSymbols();
                                run_stdlib_initializers(cache_o.string());
                                std::cerr << "[REPL] Loaded stdlib from cached object: "
                                          << cache_o.string() << std::endl;
                                stdlib_loaded_ = true;
                                return llvm::Error::success();
                            }
                        }
                    }
                }
            }
        }
    }

    // Preferred fast path: load precompiled stdlib.bc as an ORC IR module.
    // Eshkol's internal function ABI passes tagged values by LLVM aggregate
    // value. Keeping stdlib in the same ORC IR compilation pipeline as later
    // REPL batches avoids the object-file ABI boundary that corrupts 3-arg
    // stdlib calls such as `(fold + 0 xs)` on arm64.
    std::string stdlib_bc_path = findStdlibBitcode();
    if (!stdlib_bc_path.empty()) {
        auto buffer_or_err = MemoryBuffer::getFile(stdlib_bc_path);
        if (!buffer_or_err) {
            return llvm::createStringError(
                buffer_or_err.getError(), "cannot read stdlib.bc %s",
                stdlib_bc_path.c_str());
        }
        {
            auto module_context = std::make_unique<LLVMContext>();
            auto mod_or_err = parseBitcodeFile(
                buffer_or_err->get()->getMemBufferRef(), *module_context);
            if (!mod_or_err) {
                return llvm::createStringError(
                    llvm::errc::invalid_argument, "cannot parse stdlib.bc %s: %s",
                    stdlib_bc_path.c_str(), toString(mod_or_err.takeError()).c_str());
            }
            {
                std::unique_ptr<Module> stdlib_module = std::move(*mod_or_err);
                std::string found_identity;
                if (!eshkol::stdlib_identity::matches_module(
                        *stdlib_module, found_identity)) {
                    return llvm::createStringError(
                        llvm::errc::invalid_argument,
                        "rejecting stdlib.bc %s: %s; expected %s",
                        stdlib_bc_path.c_str(), found_identity.c_str(),
                        static_cast<const char*>(ESHKOL_STDLIB_IDENTITY_SYMBOL));
                } else {
                    if (stdlib_module->getDataLayout().isDefault()) {
                        stdlib_module->setDataLayout(jit_->getDataLayout());
                    }
                    eshkol::prepare_jit_module_for_target(
                        *stdlib_module, jit_->getTargetTriple());
                    eshkol::expose_jit_parallel_initializer(
                        *stdlib_module, eshkol::kJitStdlibParallelInitializer);

                    auto ts_ctx = orc::ThreadSafeContext(std::move(module_context));
                    auto tsm = ThreadSafeModule(std::move(stdlib_module), ts_ctx);
                    if (auto err = jit_->addIRModule(std::move(tsm))) {
                        std::string err_msg;
                        raw_string_ostream err_stream(err_msg);
                        err_stream << err;
                        std::cerr << "Warning: Failed to load stdlib.bc (" << err_msg
                                  << "), falling back to stdlib.o" << std::endl;
                    } else {
                        registerStdlibSymbols();
                        run_stdlib_initializers(stdlib_bc_path);
                        std::cerr << "[REPL] Loaded stdlib bitcode from: "
                                  << stdlib_bc_path << std::endl;
                        stdlib_loaded_ = true;
                        return llvm::Error::success();
                    }
                }
            }
        }
    }

    // Object fallback: load a matching precompiled stdlib.o when a package
    // carries the identity marker but omits stdlib.bc. A found incompatible or
    // unreadable object is fatal; source compilation is used only when no
    // precompiled artifact exists.
    std::string stdlib_obj_path = findStdlibObject();
    if (!stdlib_obj_path.empty()) {
        auto buffer_or_err = MemoryBuffer::getFile(stdlib_obj_path);
        if (!buffer_or_err) {
            return llvm::createStringError(
                buffer_or_err.getError(), "cannot read stdlib.o %s",
                stdlib_obj_path.c_str());
        }
        // This path has no cache key to carry the ABI: it loads whatever
        // stdlib.o the install roots resolve to. That is precisely the
        // arrangement in which a stale artifact survives an ABI change — the
        // file name says nothing about the layout it was compiled for, and
        // nothing else on this path checks. So the object is asked directly,
        // and a mismatch returns an error before loading.
        std::string foreign;
        std::string found_identity;
        if (!eshkol::stdlib_identity::matches_object(
                (*buffer_or_err)->getMemBufferRef(), found_identity)) {
            return llvm::createStringError(
                llvm::errc::invalid_argument,
                "rejecting stdlib.o %s: %s; expected %s",
                stdlib_obj_path.c_str(), found_identity.c_str(),
                static_cast<const char*>(ESHKOL_STDLIB_IDENTITY_SYMBOL));
        }
        if (!objectMatchesRunningAbi((*buffer_or_err)->getMemBufferRef(), foreign)) {
            return llvm::createStringError(
                llvm::errc::invalid_argument,
                "rejecting stdlib.o %s built for a different object ABI (%s, this build is %s)",
                stdlib_obj_path.c_str(), foreign.c_str(),
                static_cast<const char*>(ESHKOL_ABI_FINGERPRINT_NAME));
        }
        {
            auto& main_dylib = jit_->getMainJITDylib();
            auto err = jit_->addObjectFile(main_dylib, std::move(*buffer_or_err));
            if (!err) {
                registerStdlibSymbols();
                run_stdlib_initializers(stdlib_obj_path);
                std::cerr << "[REPL] Loaded stdlib from: " << stdlib_obj_path << std::endl;
                stdlib_loaded_ = true;
                return llvm::Error::success();
            } else consumeError(std::move(err));
        }
    }

    // Fallback: JIT compile from source (slowest but always correct)
    const bool was_loading_stdlib_from_source = loading_stdlib_from_source_;
    loading_stdlib_from_source_ = true;
    const bool loaded = loadModule("stdlib", false);
    loading_stdlib_from_source_ = was_loading_stdlib_from_source;
    if (loaded) {
        stdlib_loaded_ = true;
    }
    if (!loaded) {
        return llvm::createStringError(llvm::errc::invalid_argument,
                                       "could not load stdlib from source");
    }
    return llvm::Error::success();
}

/**
 * @brief Loads @p module_name (a stdlib module or a user `(require ...)`-resolved file), preferring precompiled stdlib when available.
 *
 * Convenience overload equivalent to loadModule(module_name, true).
 */
bool ReplJITContext::loadModule(const std::string& module_name) {
    return loadModule(module_name, true);
}

/**
 * @brief Loads @p module_name into the REPL, parsing and batch-compiling its source unless it can be satisfied from the precompiled stdlib.
 *
 * If @p allow_precompiled_stdlib is set, the build manifest determines
 * which requests the precompiled image satisfies. Import modifiers recover
 * the provider's exports from its verified source. For a source module,
 * the resolver selects its canonical path and the loader reads and parses
 * it into ASTs, and processes it in two passes: `(provide ...)` and
 * `(define ...)` forms determine each module's exported vs. private symbol
 * surface (recorded into module_exports_) and qualifies private names in the
 * module AST before compilation so intra-module forward references remain
 * valid without a process-wide private-name registry; then
 * `(require/import ...)` dependency forms are executed immediately
 * (continuing past a failed dependency with a warning rather than aborting
 * the whole module), while all remaining top-level forms are collected and
 * compiled together in one executeBatch() call so later definitions can
 * forward-reference earlier ones. The loaded_modules set tracks canonical paths.
 * @return true on success; false if the module cannot be found/opened.
 */
bool ReplJITContext::loadModule(const std::string& module_name,
                               bool allow_precompiled_stdlib,
                               bool enforce_visibility, bool need_exports) {
    bool precompiled = false;
    if (allow_precompiled_stdlib && !loading_stdlib_from_source_ &&
        eshkol_stdlib_module_path(module_name.c_str())) {
        if (llvm::Error error = loadStdlib()) {
            throw std::runtime_error(toString(std::move(error)));
        }
        precompiled = eshkol_module_is_precompiled(module_name.c_str());
        if (precompiled && !need_exports) return true;
    }

    std::string module_path = resolveModulePath(module_name);

    if (module_path.empty()) {
        std::cerr << "Module not found: " << module_name << std::endl;
        return false;
    }

    // Check if already loaded by PATH
    if (repl_detail::loaded_modules().count(module_path)) {
        auto known = module_exports_.find(module_path);
        if (known != module_exports_.end()) module_exports_[module_name] = known->second;
        return true;
    }
    repl_detail::loaded_modules().insert(module_path);

    // Read the module file
    std::ifstream module_file(module_path);
    if (!module_file.is_open()) {
        std::cerr << "Cannot open module: " << module_path << std::endl;
        return false;
    }

    std::stringstream buffer;
    buffer << module_file.rdbuf();
    std::string content = buffer.str();
    module_file.close();

    // Attribute parser, codegen, diagnostics, and opt-in runtime coverage to
    // the module itself. The guard restores the requiring file, including
    // across recursive dependency loads.
    ScopedSourceContext source_context(module_path, content);

    // Parse all ASTs from the module
    std::vector<eshkol_ast_t> module_asts = parseAllAstsFromString(content);

    // MODULE VISIBILITY: First pass - collect exported symbols from provide statements
    std::unordered_set<std::string> exported_symbols;
    std::unordered_set<std::string> defined_symbols;
    bool has_provide = false;

    for (auto& ast_item : module_asts) {
        // A module file may itself contain `define-library` forms. Splicing the
        // file into this compilation unit brings those libraries with it, so
        // record them — the AOT lane does the same when process_requires()
        // recurses into a required module, and the two lanes have to agree on
        // what an `import` can resolve to.
        eshkol::library_registry::defineFromForm(ast_item);

        if (ast_item.type == ESHKOL_OP) {
            // Collect exported symbols from provide
            if (ast_item.operation.op == ESHKOL_PROVIDE_OP) {
                has_provide = true;
                for (size_t i = 0; i < ast_item.operation.provide_op.num_exports; i++) {
                    if (ast_item.operation.provide_op.export_names[i]) {
                        exported_symbols.insert(ast_item.operation.provide_op.export_names[i]);
                    }
                }
            }
            // Collect defined symbols (functions and variables)
            else if (ast_item.operation.op == ESHKOL_DEFINE_OP) {
                if (ast_item.operation.define_op.name) {
                    defined_symbols.insert(ast_item.operation.define_op.name);
                }
            }
        }
    }

    // Store the importable surface for deferred R7RS prefix aliases.
    // Modules without provide keep historical REPL visibility: defined
    // symbols are importable.
    module_exports_[module_name] = has_provide ? exported_symbols : defined_symbols;
    module_exports_[module_path] = module_exports_[module_name];
    if (precompiled) {
        for (auto& form : module_asts) eshkol_ast_clean(&form);
        return true;
    }

    // Establish the module boundary in the module's own AST before it is
    // compiled. Private names become module-qualified, while lexical binders
    // and quoted data remain untouched. This keeps each module's private
    // namespace separate without a process-wide spelling registry.
    if (enforce_visibility && has_provide) {
        const std::set<std::string> exported_for_rename(
            exported_symbols.begin(), exported_symbols.end());
        eshkol::rename_private_symbols(module_asts, module_name,
                                       exported_for_rename);
    }

    // SINGLE-PASS MODULE LOADING with deferred batch compilation:
    // - Process require/import immediately (load dependencies)
    // - Collect other ASTs for batch compilation (allows forward references)
    std::vector<eshkol_ast_t> batch_asts;
    batch_asts.reserve(module_asts.size());  // Pre-allocate for efficiency

    for (auto& ast_item : module_asts) {
        if (ast_item.type == ESHKOL_OP) {
            if (ast_item.operation.op == ESHKOL_REQUIRE_OP ||
                ast_item.operation.op == ESHKOL_IMPORT_OP) {
                // Process dependencies immediately.  Continue past failures
                // so a single bad require doesn't take down the whole
                // module load — but WARN so users see why later symbol
                // lookups are failing.  Pre-fix this was silent and
                // produced confusing "undefined function" errors at
                // unrelated call sites.
                try {
                    execute(&ast_item);
                } catch (const OwnershipRefusal&) {
                    throw;
                } catch (const std::exception& e) {
                    std::cerr << "[WARN] dependency load failed during module init: "
                              << e.what()
                              << " (downstream lookups for symbols from this "
                                 "dependency will fail)" << std::endl;
                }
                continue;
            }
            if (ast_item.operation.op == ESHKOL_PROVIDE_OP) {
                // Already processed above, skip
                continue;
            }
        }
        batch_asts.push_back(ast_item);
    }

    // Batch-compile all definitions together (allows forward references)
    if (!batch_asts.empty()) {
        try {
            // Caller-owned heap result; this load path has no use for it.
            delete static_cast<int64_t*>(
                executeBatch(batch_asts, true, module_path, content));
        } catch (const OwnershipRefusal&) {
            for (auto& ast_item : module_asts) eshkol_ast_clean(&ast_item);
            throw;
        } catch (const std::exception& e) {
            std::cerr << "     error: " << e.what() << std::endl;
        }
    }

    // Clean up ASTs
    for (auto& ast_item : module_asts) {
        eshkol_ast_clean(&ast_item);
    }

    return true;
}

/**
 * @brief Adds external declarations to @p module for every previously REPL-defined lambda and global variable it does not already contain.
 *
 * For each entry in defined_lambdas_ with a resolved (non-pending) name,
 * declares an external function of the standard all-tagged-value signature
 * matching its recorded arity if @p module does not already define/declare
 * it. For each name in defined_globals_, declares an external i64 global if
 * not already present. This lets newly compiled REPL code call/reference
 * symbols that were defined in earlier evaluations without needing to
 * recompile them.
 */
void ReplJITContext::injectPreviousSymbols(Module* module) {
    // Inject external function declarations for all previously defined lambdas
    // This allows new code to reference functions defined in previous REPL evaluations

    for (const auto& [var_name, lambda_info] : defined_lambdas_) {
        const auto& [lambda_name, arity] = lambda_info;
        // Skip pending (empty) lambda names
        if (lambda_name.empty()) {
            continue;
        }

        // Check if this function already exists in the module
        Function* lambda_func = module->getFunction(lambda_name);
        if (!lambda_func) {
            // Create external declaration for the lambda function
            // All lambdas have signature: eshkol_tagged_value(*)(eshkol_tagged_value, eshkol_tagged_value, ...)
            Type* tagged_value_type = StructType::getTypeByName(module->getContext(), "eshkol_tagged_value");
            if (!tagged_value_type) {
                // Reported through the logger rather than straight to cerr so
                // it reaches the error tally and the gate in addModule() below
                // refuses the module. This is the same fail-open shape the gate
                // exists to remove: skipping the injection leaves the batch
                // referring to a lambda it never declared, and "ERROR" followed
                // by a module that still executes is how a diagnosed program
                // ends up returning a wrong answer.
                eshkol_error("eshkol_tagged_value type not found; cannot declare "
                             "lambda '%s' for JIT module '%s'",
                             lambda_name.c_str(), module->getName().str().c_str());
                continue;
            }

            // Create parameter types based on arity (all parameters are tagged_value)
            std::vector<Type*> param_types(arity, tagged_value_type);
            FunctionType* func_type = FunctionType::get(
                tagged_value_type,
                param_types,
                false  // NOT varargs - use exact arity
            );

            lambda_func = Function::Create(
                func_type,
                Function::ExternalLinkage,
                lambda_name,
                module
            );
        }
    }

    // Inject external global variable declarations for all previously defined globals
    // This allows new code to reference variables defined in previous REPL evaluations
    for (const auto& global_name : defined_globals_) {
        // Check if this global already exists in the module
        GlobalVariable* existing = module->getGlobalVariable(global_name);
        if (!existing) {
            // Create external declaration for the global variable
            // Use i64 as the default type (we can refine this later if needed)
            Type* global_type = Type::getInt64Ty(module->getContext());

            GlobalVariable* global_var = new GlobalVariable(
                *module,
                global_type,
                false,  // not constant
                GlobalValue::ExternalLinkage,
                nullptr,  // no initializer for external declaration
                global_name
            );
        }
    }
}

/**
 * @brief Records every `(define-syntax ...)` form in @p asts into persistent_macro_asts_ so later MacroExpander instances can still see them, replacing any prior definition of the same macro name.
 *
 * Non-macro ASTs in @p asts are ignored. Only a shallow copy of each macro
 * AST is stored, which is safe because the parser allocates macro
 * definitions for the process lifetime and eshkol_ast_clean() does not free
 * them.
 */
void ReplJITContext::rememberPersistentMacros(const std::vector<eshkol_ast_t>& asts) {
    for (const auto& ast_item : asts) {
        if (ast_item.type != ESHKOL_OP ||
            ast_item.operation.op != ESHKOL_DEFINE_SYNTAX_OP ||
            !ast_item.operation.define_syntax_op.macro ||
            !ast_item.operation.define_syntax_op.macro->name) {
            continue;
        }

        const std::string macro_name = ast_item.operation.define_syntax_op.macro->name;
        persistent_macro_asts_.erase(
            std::remove_if(persistent_macro_asts_.begin(), persistent_macro_asts_.end(),
                [&](const eshkol_ast_t& existing) {
                    return existing.type == ESHKOL_OP &&
                           existing.operation.op == ESHKOL_DEFINE_SYNTAX_OP &&
                           existing.operation.define_syntax_op.macro &&
                           existing.operation.define_syntax_op.macro->name &&
                           macro_name == existing.operation.define_syntax_op.macro->name;
                }),
            persistent_macro_asts_.end());

        // eshkol_ast_clean does not free macro definitions; the parser allocates
        // them for process lifetime. A shallow AST copy is enough to keep the
        // macro pointer available for future MacroExpander instances.
        persistent_macro_asts_.push_back(ast_item);
    }
}

std::set<std::string> ReplJITContext::persistentMacroNames() const {
    std::set<std::string> names;
    for (const auto& ast_item : persistent_macro_asts_) {
        if (ast_item.type == ESHKOL_OP &&
            ast_item.operation.op == ESHKOL_DEFINE_SYNTAX_OP &&
            ast_item.operation.define_syntax_op.macro &&
            ast_item.operation.define_syntax_op.macro->name) {
            names.insert(ast_item.operation.define_syntax_op.macro->name);
        }
    }
    return names;
}

void ReplJITContext::seedParserMacroNames(std::istream& stream) const {
    eshkol_parser_seed_macro_names(stream, persistentMacroNames());
}

/**
 * @brief Parses every top-level form in @p content into a vector of ASTs, skipping blank lines and `;`-comments.
 *
 * Resets the parser's cumulative line counter first so the first form in
 * @p content is reported as starting at line 1. Stops at end of stream or on
 * the first ESHKOL_INVALID parse result.
 */
// Helper to parse all ASTs from a string content
// Returns a vector of parsed ASTs
// Note: Uses ::eshkol_parse_next_ast_from_stream from global namespace (declared in eshkol.h)
namespace repl_detail {
std::vector<eshkol_ast_t> parseAllAstsFromString(const std::string& content) {
    std::vector<eshkol_ast_t> results;
    std::istringstream stream(content);

    // Fresh parse session — reset cumulative line counter so the first
    // form starts at line 1 within `content`.
    ::eshkol_reset_parse_line_counter();

    while (stream.good() && !stream.eof()) {
        // Skip whitespace and comments
        while (stream.good()) {
            int c = stream.peek();
            if (c == EOF) break;
            if (std::isspace(c)) {
                stream.get();
            } else if (c == ';') {
                // Skip comment line
                std::string discarded_line;
                std::getline(stream, discarded_line);
            } else {
                break;
            }
        }

        if (stream.eof() || stream.peek() == EOF) break;

        // Use global namespace function (declared in eshkol.h)
        eshkol_ast_t ast = ::eshkol_parse_next_ast_from_stream(stream);
        if (ast.type == ESHKOL_INVALID) break;
        results.push_back(ast);
    }

    return results;
}

/**
 * @brief Resolves a `(require ...)` module name (or a literal `(load ...)` /
 *        `(import "...")` path) to a canonical, existing `.esk` file path.
 *
 * Delegates in full to platform::resolve_module_source_path(), the resolver
 * the AOT driver also uses; see its declaration for the search order. @p
 * base_dir defaults to the directory of the file currently being compiled
 * (platform::current_requiring_directory()), which every ScopedSourceContext
 * establishes.
 * @return The canonicalized absolute path of the first match, or "" if the
 * module is not on any tier of the search path.
 */
std::string resolveModulePath(const std::string& module_name, const std::string& base_dir) {
    return platform::resolve_module_source_path(module_name, base_dir);
}

/**
 * @brief Compiles and runs a batch of top-level forms as a single LLVM module, allowing forward references between them.
 *
 * Pre-registers every top-level lambda `(define ...)` in @p asts via
 * registerLambdaVar() (clearing any stale hot-reload registration first),
 * then generates one LLVM module for the whole batch (prepending any
 * persistent macro definitions collected via rememberPersistentMacros()) by
 * calling eshkol_generate_llvm_ir(). Injects declarations for previously
 * defined REPL symbols (injectPreviousSymbols()), scans the generated
 * functions to update defined_lambdas_ arities, locates the batch's entry
 * function (exactly named "main" or "__top_level" — matched by whole name,
 * not substring, per historical Bug U — falling back to the first
 * non-internal, non-locally-linked function), and renames it to a unique
 * `__repl_batch_eval_<N>` symbol before handing the module to addModule()
 * for JIT linking. After linking, resolves and registers every exported
 * function's address and arity with the REPL's function registry (including
 * the unversioned user-visible name for hot-reloaded `__rv<N>` symbols) and
 * every top-level global variable's address, then invokes the entry
 * function (if one was found) with empty argv.
 * @param asts Top-level forms to compile together; if empty, this is a no-op.
 * @param silent If true, suppresses diagnostic stderr output on internal
 * codegen anomalies (used for module loading).
 * @return A heap-allocated int64_t holding the entry function's return value
 * (caller-owned), or nullptr if there was no entry function (define-only
 * batch).
 */
} // namespace repl_detail

} // namespace eshkol
