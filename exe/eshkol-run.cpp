#include <iostream>
#include <cstdio>
#include <new>
/*
 * Copyright (C) tsotchke
 *
 * SPDX-License-Identifier: MIT
 *
 */
#ifdef ESHKOL_SELF_HOSTED_INCREMENTAL
#include <eshkol/frontend/incrementalize.h>
#endif
#ifdef ESHKOL_SELF_HOSTED_SCALAR_LOWERING
#include <eshkol/frontend/scalar_lowering.h>
#endif
#include <eshkol/eshkol.h>
#include <eshkol/abi_fingerprint.h>
#include <eshkol/logger.h>
#include <eshkol/core/runtime.h>
#include <eshkol/core/resource_limits.h>
#include <eshkol/core/reader_limits.h>
#include <eshkol/core/stack_guard.h>
#include <eshkol/core/execution_profile.h>
#include <eshkol/core/stdlib_partition.h>
#include <eshkol/backend/vm.h>
#include <eshkol/build_config.h>
#include <eshkol/platform_runtime.h>
#include <eshkol/module_resolver.h>
#include <eshkol/backend/debug_artifact.h>
#include <eshkol/stdlib_identity.h>
#include <eshkol/strict_source_identity.h>
#include <eshkol/frontend/ownership.h>
#include <eshkol/frontend/macro_expander.h>
#include <eshkol/core/doc_query.h>
#include "escape_analyzer.h"
#include <eshkol/frontend/module_graph.h>
#include <eshkol/frontend/module_interface.h>
#include <eshkol/frontend/interop_emit.h>
#include <eshkol/hir/hir.h>
#include <eshkol/hir/hir_lower_llvm.h>
#include <eshkol/hir/hir_lower_vm.h>
#include <eshkol/hir/hir_opt.h>
#include <eshkol/hir/hir_diff_net.h>
#include <eshkol/pkg/subprocess.h>

#include <eshkol/llvm_backend.h>
#include <eshkol/module_visibility.h>
#include <eshkol/frontend/ast_strings.h>
#include <eshkol/frontend/syntax_datum.h>
#include "../lib/repl/repl_jit.h"
#include "../lib/frontend/library_registry.h"

#include <llvm/Config/llvm-config.h>
#include <llvm/BinaryFormat/Magic.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/Object/SymbolicFile.h>
#include <llvm/Support/MemoryBuffer.h>
#include <llvm/Support/raw_ostream.h>
#include <llvm/Support/Errc.h>
#include <llvm/Support/ErrorHandling.h>
#include <llvm/Support/SHA256.h>
#include <llvm-c/Core.h>
#include <eshkol/backend/builder_specialize.h>

#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#ifndef _WIN32
#include <getopt.h>
#endif
#include <errno.h>
#include <filesystem>
#include <eshkol/backend/link_probe.h>
#include <eshkol/driver_output_ownership.h>

#include <fstream>
#include <iterator>
#include <string>
#include <vector>
#include <set>
#include <map>
#if defined(__APPLE__)
#include <mach-o/dyld.h>  // _dyld_image_count/_dyld_get_image_name — child lib search path
#endif
#include <algorithm>
#include <sstream>
#include <cstring>
#include <cstdlib>
#include <cctype>
#include <deque>
#include <array>
#include <atomic>
#include <chrono>
#include <charconv>
#include <eshkol/phase_time.h>
#include <thread>
#include <optional>
#ifdef _WIN32
#include <process.h>
#else
#include <signal.h>
#include <unistd.h>
#endif

static constexpr char eshkol_path_separator =
#ifdef _WIN32
    ';';
#else
    ':';
#endif

#include "eshkol_run_link_cache.inc"
#ifdef _WIN32
enum {
    no_argument = 0,
    required_argument = 1,
    optional_argument = 2
};

struct option {
    const char* name;
    int has_arg;
    int* flag;
    int val;
};

char* optarg = nullptr;
int optind = 1;
int opterr = 1;
int optopt = 0;

static const char* g_short_option_cursor = nullptr;
static int g_non_option_count = 0;

static int getopt_long(int argc, char** argv, const char* shortopts,
                       const struct option* longopts, int* longindex) {
    optarg = nullptr;

    if (optind <= 1 && !g_short_option_cursor) {
        g_non_option_count = 0;
    }

    if (g_short_option_cursor && *g_short_option_cursor == '\0') {
        g_short_option_cursor = nullptr;
    }

    while (!g_short_option_cursor) {
        if (optind >= argc - g_non_option_count) {
            return -1;
        }

        const char* current = argv[optind];
        if (std::strcmp(current, "--") == 0) {
            ++optind;
            return -1;
        }

        if (current[0] != '-' || current[1] == '\0') {
            char* positional = argv[optind];
            for (int i = optind; i < argc - 1; ++i) {
                argv[i] = argv[i + 1];
            }
            argv[argc - 1] = positional;
            ++g_non_option_count;
            continue;
        }

        if (current[1] == '-') {
            const char* option_name = current + 2;
            const char* option_value = std::strchr(option_name, '=');
            std::string name = option_value
                ? std::string(option_name, option_value - option_name)
                : std::string(option_name);

            for (int i = 0; longopts[i].name; ++i) {
                if (name == longopts[i].name) {
                    if (longindex) {
                        *longindex = i;
                    }

                    if (longopts[i].has_arg == required_argument) {
                        if (option_value) {
                            optarg = const_cast<char*>(option_value + 1);
                        } else if (optind + 1 < argc) {
                            optarg = argv[++optind];
                        } else {
                            if (opterr) {
                                std::fprintf(stderr, "Option '--%s' requires an argument\n", name.c_str());
                            }
                            ++optind;
                            return '?';
                        }
                    } else if (longopts[i].has_arg == optional_argument) {
                        optarg = option_value ? const_cast<char*>(option_value + 1) : nullptr;
                    } else if (option_value) {
                        if (opterr) {
                            std::fprintf(stderr, "Option '--%s' does not take an argument\n", name.c_str());
                        }
                        ++optind;
                        return '?';
                    }

                    ++optind;
                    if (longopts[i].flag) {
                        *longopts[i].flag = longopts[i].val;
                        return 0;
                    }
                    return longopts[i].val;
                }
            }

            if (opterr) {
                std::fprintf(stderr, "Unknown option: --%s\n", name.c_str());
            }
            ++optind;
            return '?';
        }

        g_short_option_cursor = current + 1;
    }

    const char opt = *g_short_option_cursor++;
    const char* spec = std::strchr(shortopts, opt);
    if (!spec) {
        optopt = opt;
        if (*g_short_option_cursor == '\0') {
            g_short_option_cursor = nullptr;
            ++optind;
        }
        if (opterr) {
            std::fprintf(stderr, "Unknown option: -%c\n", opt);
        }
        return '?';
    }

    if (spec[1] == ':') {
        if (*g_short_option_cursor != '\0') {
            optarg = const_cast<char*>(g_short_option_cursor);
        } else if (optind + 1 < argc) {
            optarg = argv[++optind];
        } else {
            optopt = opt;
            if (opterr) {
                std::fprintf(stderr, "Option '-%c' requires an argument\n", opt);
            }
            g_short_option_cursor = nullptr;
            ++optind;
            return '?';
        }

        g_short_option_cursor = nullptr;
        ++optind;
        return opt;
    }

    if (*g_short_option_cursor == '\0') {
        g_short_option_cursor = nullptr;
        ++optind;
    }

    return opt;
}
#endif

static struct option long_options[] = {
    {"help", no_argument, nullptr, 'h'},
    {"debug", no_argument, nullptr, 'd'},
    {"dump-ast", no_argument, nullptr, 'a'},
    {"dump-ir", no_argument, nullptr, 'i'},
    {"output", required_argument, nullptr, 'o'},
    {"compile-only", no_argument, nullptr, 'c'},
    {"emit-object", no_argument, nullptr, 259},
    {"emit-depfile", required_argument, nullptr, 265},
    {"shared-lib", no_argument, nullptr, 's'},
    {"wasm", no_argument, nullptr, 'w'},
    {"lib", required_argument, nullptr, 'l'},
    {"lib-path", required_argument, nullptr, 'L'},
    {"no-stdlib", no_argument, nullptr, 'n'},
    {"eval", required_argument, nullptr, 'e'},
    {"run", no_argument, nullptr, 'r'},
    {"time-phases", optional_argument, nullptr, 290},
    {"backend", required_argument, nullptr, 291},
    {"compile-timeout", required_argument, nullptr, 292},
    {"strict-types", no_argument, nullptr, 256},
    {"unsafe", no_argument, nullptr, 257},
    {"version", no_argument, nullptr, 258},
    {"debug-info", no_argument, nullptr, 'g'},
    {"optimize", required_argument, nullptr, 'O'},
    {"emit-eskb", required_argument, nullptr, 'B'},
    {"profile", required_argument, nullptr, 260},
    {"target", required_argument, nullptr, 261},
    {"require-vm-entry", required_argument, nullptr, 262},
    {"require-vm-entry-zero-arg", required_argument, nullptr, 263},
    {"features", no_argument, nullptr, 264},
    {"abi-fingerprint", no_argument, nullptr, 266},
    {"embed-stdlib-identity", required_argument, nullptr, 267},
    {"strict-resources", no_argument, nullptr, 268},
    {"types", required_argument, nullptr, 269},
    /* The one documented input-size cap and the code-nesting budget, shared
     * with the bytecode VM and both readers (inc/eshkol/core/reader_limits.h).
     * Data nesting has no limit and none is configurable. */
    {"max-source-bytes", required_argument, nullptr, 270},
    {"specialize-known-procs", no_argument, nullptr, 272},
    {"lto", optional_argument, nullptr, 273},
    {"dump-hir", no_argument, nullptr, 274},
    {"hir-verify", no_argument, nullptr, 275},
    {"hir-lower-ll", required_argument, nullptr, 276},
    {"hir-lower-eskb", required_argument, nullptr, 277},
    {"hir-opt", no_argument, nullptr, 278},
    {"emit-interface", required_argument, nullptr, 279},
    {"emit-c-header", required_argument, nullptr, 280},
    {"emit-fortran-mod", required_argument, nullptr, 281},
    {"use-interface", required_argument, nullptr, 282},
    {"no-hir", no_argument, nullptr, 283},
    {"doc", required_argument, nullptr, 284},
    {"doc-search", required_argument, nullptr, 285},
    {"spec", required_argument, nullptr, 286},
    {"describe", no_argument, nullptr, 287},
    {"doc-pack-hash", no_argument, nullptr, 288},
    {"json", no_argument, nullptr, 289},
    {"max-pass-depth", required_argument, nullptr, 271},
    {0, 0, 0, 0}
};

// Set to track imported files (prevent circular imports)
static std::set<std::string> imported_files;

// Set to track pre-compiled modules (when linking with .o files like stdlib.o)
// When a module is in this set, process_requires() will skip loading it
static bool using_precompiled_stdlib = false;

// ===== MODULE DEPENDENCY RESOLVER =====
// Provides cycle detection and topological sorting for module loading

static ModuleDependencyResolver g_module_resolver;

// Set of modules currently being loaded (for cycle detection during recursive require)
static std::set<std::string> g_loading_modules;

// ===== END MODULE DEPENDENCY RESOLVER =====

// ===== MODULE SYMBOL TABLE =====
// Tracks symbol visibility (exports) per module

static ModuleSymbolTable g_symbol_table;

// ===== END MODULE SYMBOL TABLE =====

// A resource contract is trusted only for the exact stock SDK module source
// reviewed for it (inc/eshkol/strict_resource_contracts.h). Export names alone
// are not a contract: an edited module could keep its surface while changing
// acquisition/close behavior.
namespace sr = eshkol::strict_resources;
static eshkol::ResourceContracts g_resource_contracts;
static std::map<std::string, const sr::ModuleContract*> g_verified_resource_modules;
static bool g_verified_stdlib_artifact_identity = false;
// Identity-verified stdlib definitions of operations that have a builtin
// handle contract (for-each, map, ...): the stdlib body is the reviewed one.
#include "eshkol_run_imports_artifacts.inc"


/* The compiler's own body; main() below gives it an allocation boundary. */
static int eshkol_run_main(int argc, char **argv);

/**
 * @brief Entry point.
 *
 * Reading has no depth limit, so a datum nests until memory runs out; when it
 * does, that is reported as an ordinary error with a nonzero exit status
 * rather than ending the process abruptly. The reader has its own boundary
 * (eshkol_parse_next_ast_from_stream); this one covers every later pass, so
 * the compiler always leaves a diagnostic behind.
 */
int main(int argc, char **argv)
{
    // LLVM reports an allocation it cannot satisfy through its own fatal-error
    // path, which ends the process rather than raising. Routing it here makes
    // running out of memory inside code generation the same ordinary,
    // positioned diagnostic it is inside the reader.
    llvm::install_bad_alloc_error_handler(
        [](void*, const char* reason, bool) {
            eshkol_error("out of memory generating code (%s): this program "
                         "needs more memory than this process has. Nesting "
                         "depth is bounded by memory, not by a limit; the "
                         "input-size cap is configurable with "
                         "ESHKOL_MAX_SOURCE_BYTES or --max-source-bytes=N",
                         reason ? reason : "allocation failed");
            std::exit(1);
        },
        nullptr);
    llvm::install_fatal_error_handler(
        [](void*, const char* reason, bool) {
            eshkol_error("code generation could not continue: %s",
                         reason ? reason : "no reason given");
            std::exit(1);
        },
        nullptr);

    try {
        return eshkol_run_main(argc, argv);
    } catch (const std::bad_alloc&) {
        eshkol_error("out of memory: this program needs more memory than this "
                     "process has. Nesting depth is bounded by memory, not by "
                     "a limit; the input-size cap is configurable with "
                     "ESHKOL_MAX_SOURCE_BYTES or --max-source-bytes=N");
        return 1;
    }
}

static int eshkol_run_main(int argc, char **argv)
{
    g_verified_resource_modules.clear();
    g_resource_contracts.untrusted_modules.clear();
    g_resource_contracts.definitions.clear();
    g_verified_stdlib_artifact_identity = false;
    g_resource_contracts.scalar_primitives.clear();
    g_resource_contracts.stdlib_contracts.clear();
    g_strict_source_identities.clear();
    g_strict_source_identity_conflict = false;
    g_capture_strict_source_identity = false;
#ifdef ESHKOL_SELF_HOSTED_INCREMENTAL
    eshkol::frontend::enable_self_hosted_incremental();
#endif
#ifdef ESHKOL_SELF_HOSTED_SCALAR_LOWERING
    eshkol::frontend::enable_self_hosted_scalar_lowering();
#endif
    // First local, so it is destroyed last: every AST consumer in main() has
    // finished before the AST string owner is released (ADR-0021).
    eshkol::frontend::AstStringsTeardownOnReturn ast_strings_teardown;

    __eshkol_argc = (int32_t)argc;
    __eshkol_argv = argv;

    // Engine parity for the linear (no-cloning) rule. The `--emit-eskb` route
    // hands source to the bytecode VM's own compiler, which has an independent
    // reader and never builds a TypeChecker — so it used to write bytecode for
    // a qubit clone this same binary refuses to compile natively. Installing
    // the real judgment here means both routes out of this driver enforce ONE
    // rule; see inc/eshkol/backend/vm.h for why the VM takes it as a hook.
    eshkol_vm_install_linear_check(eshkol_linear_check_source);
    // Refinement types (ADR-0044) take the same route to the VM.
    eshkol_vm_install_refinement_check(eshkol_refinement_check_source);
    // The same cubical kernel for HoTT forms on the VM route (ADR-0043).
    eshkol_vm_install_hott_form(eshkol_hott_form_source);
    eshkol_vm_install_dependent_check(eshkol_dependent_check_source);

    // Baseline for the artifact-emission gate below. Sampled before anything
    // can report a diagnostic, so the gate covers every compilation stage —
    // option handling, module resolution, parsing, type checking and codegen
    // alike — rather than only the stage it happens to sit next to.
    const unsigned long diagnostics_at_startup = eshkol_diagnostic_error_count();

    // Let the shared module resolver explain a skipped search-path entry under
    // -d. The resolver cannot call the logger itself — it has to keep linking
    // standalone (see set_module_search_diagnostic) — so the driver, which is
    // what owns -d in the first place, supplies the sink.
    eshkol::platform::set_module_search_diagnostic(
        [](const char* message, const char* detail) {
            eshkol_debug("%s: %s", message, detail);
        });

    int ch = 0;

    uint8_t debug_mode = 0;
    uint8_t dump_ast = 0;
    uint8_t dump_hir = 0;
    uint8_t hir_verify = 0;
    uint8_t hir_opt_explicit = 0;
    uint8_t no_hir = 0;
    const char* hir_lower_ll_path = nullptr;
    const char* hir_lower_eskb_path = nullptr;
    const char* emit_interface_path = nullptr;
    const char* emit_c_header_path = nullptr;
    const char* emit_fortran_mod_path = nullptr;
    std::vector<std::string> use_interface_paths;
    uint8_t dump_ir = 0;
    uint8_t compile_only = 0;
    uint8_t shared_lib = 0;
    // True only when the user asked for a relocatable OBJECT explicitly
    // (-c/--compile-only/--emit-object).  --shared-lib also raises
    // compile_only (library codegen has always routed through the object
    // emitter), so compile_only alone can no longer tell "the user wants an
    // object" from "the user wants a shared library".  Keep the user's real
    // request separate — it selects the artifact --shared-lib produces.
    uint8_t object_output_requested = 0;
    uint8_t wasm_output = 0;
    uint8_t no_stdlib = 0;
    uint8_t strict_types = 0;
    uint8_t strict_resources = 0;
    uint8_t unsafe_mode = 0;
    uint8_t debug_info = 0;  // -g flag: emit DWARF debug info for lldb/gdb
    int opt_level = 0;       // -O flag: LLVM optimization level (0-3)
    bool opt_level_explicit = false;  // true once the user passes an explicit -O

    std::vector<char*> source_files;
    std::vector<char*> compiled_files;
    OwnedLinkTemporaryObjects owned_link_temp_objects;
    std::vector<char*> linked_libs;
    std::vector<char*> lib_paths;
    std::vector<char*> include_paths;
    std::vector<std::string> compile_defines;

    std::vector<eshkol_ast_t> asts;

    char *output = nullptr;
    char *eval_expr = nullptr;  // For -e/--eval flag
    bool specialize_known_procs = false;
    std::string lto_mode;       // --lto[=thin|full] whole-program optimization
    uint8_t run_mode = 0;       // For -r/--run flag (JIT run file)
    const char* profile_name = nullptr;
    const char* target_triple = nullptr;
    bool freestanding_native_profile = false;
    bool vm_only_profile = false;
    bool embedded_vm_profile = false;
    std::vector<std::string> required_vm_entries;
    std::vector<std::string> required_zero_arg_vm_entries;
    const char* depfile_path = nullptr;  // --emit-depfile PATH (ESH-0215)
    const char* stdlib_identity_symbol = nullptr;
    const char* cli_doc_name = nullptr;
    const char* cli_doc_search = nullptr;
    const char* cli_spec_topic = nullptr;
    bool cli_doc_describe = false;
    bool cli_doc_pack_hash = false;
    bool cli_doc_json = false;

    if (argc == 1) print_help(1);

    const char* eskb_output_path = nullptr;
    std::optional<Backend> backend;
    std::optional<unsigned> compile_timeout;
    while ((ch = getopt_long(argc, argv, "hdaio:cswl:L:ne:rgO:B:f:I:D:", long_options, nullptr)) != -1) {
        switch (ch) {
        case 'h':
            print_help(0);
            break;
        case 290:
            if (optarg && std::strcmp(optarg, "json") != 0) {
                std::fprintf(stderr, "--time-phases accepts only =json\n");
                return 1;
            }
            timing::format = optarg ? timing::Format::json : timing::Format::text;
            break;
        case 291:
            if (std::strcmp(optarg, "auto") == 0) backend = Backend::automatic;
            else if (std::strcmp(optarg, "native") == 0) backend = Backend::native;
            else if (std::strcmp(optarg, "jit") == 0) backend = Backend::jit;
            else {
                std::fprintf(stderr, "--backend expects auto, native or jit\n");
                return 1;
            }
            break;
        case 292: {
            unsigned seconds;
            const char* end = optarg + std::strlen(optarg);
            const auto parsed = std::from_chars(optarg, end, seconds);
            if (parsed.ec != std::errc{} || parsed.ptr != end) {
                std::fprintf(stderr, "--compile-timeout expects unsigned seconds\n");
                return 1;
            }
            compile_timeout = seconds;
            break;
        }
        case 272:
            specialize_known_procs = true;
            break;
        case 273: {
            std::string mode = (optarg && *optarg) ? std::string(optarg) : "thin";
            if (mode != "thin" && mode != "full") {
                eshkol_error("--lto expects 'thin' or 'full' (got '%s')", mode.c_str());
                return 1;
            }
            lto_mode = mode;
            break;
        }
        case 274:
            dump_hir = 1;
            break;
        case 275:
            hir_verify = 1;
            break;
        case 276:
            hir_lower_ll_path = optarg;
            hir_verify = 1;
            break;
        case 277:
            hir_lower_eskb_path = optarg;
            hir_verify = 1;
            break;
        case 278:
            hir_opt_explicit = 1;
            hir_verify = 1;
            break;
        case 279:
            emit_interface_path = optarg;
            break;
        case 280:
            emit_c_header_path = optarg;
            break;
        case 281:
            emit_fortran_mod_path = optarg;
            break;
        case 282:
            if (optarg && *optarg) use_interface_paths.emplace_back(optarg);
            break;
        case 283:
            no_hir = 1;
            break;
        case 'd':
            debug_mode = 1;
            eshkol_set_logger_level(ESHKOL_DEBUG);
            break;
        case 'a':
            dump_ast = 1;
            break;
        case 'i':
            dump_ir = 1;
            break;
        case 'o':
            output = optarg;
            break;
        case 'c':
            compile_only = 1;
            object_output_requested = 1;
            break;
        case 's':
            shared_lib = 1;
            // Library-mode codegen is emitted through the object writer; the
            // shared-library link (when one is requested) consumes that
            // object.  See the emit_shared_library resolution below.
            compile_only = 1;
            break;
        case 'w':
            wasm_output = 1;
            break;
        case 'l':
            linked_libs.push_back(optarg);
            break;
        case 'L':
            lib_paths.push_back(optarg);
            break;
        case 'I':
            include_paths.push_back(optarg);
            break;
        case 'D':
            if (!optarg || !*optarg) {
                fprintf(stderr, "-D requires NAME or NAME=VALUE\n");
                return 1;
            }
            {
                std::string define(optarg);
                const size_t equals = define.find('=');
                const std::string name = define.substr(0, equals);
                if (name.empty()) {
                    fprintf(stderr, "-D requires a non-empty feature name\n");
                    return 1;
                }
                for (unsigned char c : name) {
                    if (std::isspace(c) || c == ',') {
                        fprintf(stderr, "invalid -D feature name: %s\n", name.c_str());
                        return 1;
                    }
                }
                compile_defines.push_back(name);
            }
            break;
        case 'n':
            no_stdlib = 1;
            break;
        case 'e':
            eval_expr = optarg;
            break;
        case 'r':
            run_mode = 1;
            break;
        case 'g':
            debug_info = 1;
            break;
        case 'O':
            opt_level = atoi(optarg);
            if (opt_level < 0 || opt_level > 3) {
                fprintf(stderr, "Invalid optimization level: %s (must be 0-3)\n", optarg);
                return 1;
            }
            opt_level_explicit = true;
            break;
        case 256:
            strict_types = 1;
            break;
        case 269:
            // --types=gradual|strict (ADR-0042). gradual is the default:
            // nominal type mismatches warn and compilation continues; strict
            // makes every type error fatal (the same as --strict-types). In
            // both, a failed dependent-type obligation and a linearity
            // violation are fatal.
            if (optarg && std::string(optarg) == "strict") {
                strict_types = 1;
            } else if (optarg && std::string(optarg) == "gradual") {
                strict_types = 0;
            } else {
                eshkol_error("--types takes gradual or strict, got '%s'", optarg ? optarg : "");
                return 1;
            }
            break;
        case 270: {
            size_t bytes = 0;
            if (!optarg || !eshkol_reader_parse_size(optarg, &bytes)) {
                eshkol_error("--max-source-bytes takes a byte count "
                             "(N, NK, NM, NG); 0 removes the cap");
                return 1;
            }
            eshkol_reader_set_max_source_bytes(bytes);
            break;
        }
        case 271: {
            size_t depth = 0;
            if (!optarg || !eshkol_reader_parse_size(optarg, &depth)) {
                eshkol_error("--max-pass-depth takes a level count; "
                             "0 removes the count");
                return 1;
            }
            eshkol_reader_set_max_pass_depth(depth);
            break;
        }
        case 257:
            unsafe_mode = 1;
            break;
        case 268:
            strict_resources = 1;
            break;
        case 258:
            printf("Eshkol Compiler v%s\n", ESHKOL_VER);
            return 0;
        case 264: {
            /* Authoritative capability introspection (GPU-LLM brief §5).
             * Machine-parseable KEY=VALUE lines so a mesh deploy can assert
             * a build has the capabilities a workload needs BEFORE scheduling
             * it — the version-drift failure (a mesh node shipped a build
             * without gpu-matmul) becomes a one-line precondition check:
             *   eshkol-run --features | grep -q '^gpu=on'
             * Values are compile-time facts about THIS binary. */
            printf("version=%s\n", ESHKOL_VER);
#if defined(ESHKOL_LLVM_BACKEND_ENABLED)
            printf("llvm-backend=on\n");
#else
            printf("llvm-backend=off\n");
#endif
#if defined(ESHKOL_GPU_ENABLED)
            printf("gpu=on\n");
#else
            printf("gpu=off\n");
#endif
#if defined(ESHKOL_GPU_METAL_ENABLED)
            printf("gpu-metal=on\n");
#else
            printf("gpu-metal=off\n");
#endif
#if defined(ESHKOL_GPU_CUDA_ENABLED) || defined(ESHKOL_GPU_CUDA)
            printf("gpu-cuda=on\n");
#else
            printf("gpu-cuda=off\n");
#endif
#if defined(ESHKOL_BLAS_ENABLED)
            printf("blas=on\n");
#else
            printf("blas=off\n");
#endif
#if defined(ESHKOL_XLA_ENABLED)
            printf("xla=on\n");
#else
            printf("xla=off\n");
#endif
#if defined(ESHKOL_LTO_ENABLED)
            printf("lto=on\n");
#else
            printf("lto=off\n");
#endif
            /* Tensor element dtypes this build supports (brief §1, ESH-0020).
             * Storage is f64 bit patterns; dtype records logical precision and
             * tensor-cast applies precision reduction. Deploys can gate on
             * e.g. 'tensor-dtypes=.*f16'. */
            printf("tensor-dtypes=f64,f32,f16,bf16,i8\n");
            return 0;
        }
        case 259:
            compile_only = 1;
            object_output_requested = 1;
            break;
        case 266: {
            /* ADR-0012: the object-ABI fingerprint (inc/eshkol/abi_fingerprint.h)
             * was previously readable only via `nm` on a built binary or the two
             * C accessors it exposes. Surface it on the CLI so a deploy/mesh
             * check can compare two binaries without a debugger. */
            printf("symbol=%s\n", eshkol_abi_fingerprint_name());
            printf("version=%d\n", ESHKOL_OBJECT_ABI_VERSION);
            printf("header_size=%d\n", ESHKOL_OBJECT_ABI_HEADER_SIZE);
            printf("subtype_offset=%d\n", ESHKOL_OBJECT_ABI_SUBTYPE_OFF);
            printf("payload_align=%d\n", ESHKOL_OBJECT_ABI_PAYLOAD_ALIGN);
            printf("runtime_header_size=%zu\n", eshkol_abi_runtime_header_size());
            return 0;
        }
        case 267:
            stdlib_identity_symbol = optarg;
            break;
        case 'f':
            /* Native AOT object emission is configured with Reloc::PIC_. */
            break;
        case 'B':
            eskb_output_path = optarg;
            break;
        case 260:
            profile_name = optarg;
            break;
        case 261:
            target_triple = optarg;
            break;
        case 262:
            if (!optarg || !*optarg) {
                fprintf(stderr, "--require-vm-entry requires a non-empty name\n");
                return 1;
            }
            required_vm_entries.emplace_back(optarg);
            break;
        case 263:
            if (!optarg || !*optarg) {
                fprintf(stderr, "--require-vm-entry-zero-arg requires a non-empty name\n");
                return 1;
            }
            required_zero_arg_vm_entries.emplace_back(optarg);
            break;
        case 265:
            if (!optarg || !*optarg) {
                fprintf(stderr, "--emit-depfile requires a non-empty path\n");
                return 1;
            }
            depfile_path = optarg;
            break;
        case 284:
            cli_doc_name = optarg;
            break;
        case 285:
            cli_doc_search = optarg;
            break;
        case 286:
            cli_spec_topic = optarg;
            break;
        case 287:
            cli_doc_describe = true;
            break;
        case 288:
            cli_doc_pack_hash = true;
            break;
        case 289:
            cli_doc_json = true;
            break;
        default:
            print_help(1);
        }
    }

    // Embedded zero-drift language documentation queries (offline, no LLVM init)
    if (cli_doc_pack_hash) {
        printf("%s\n", eshkol_cli_doc_pack_hash());
        return 0;
    }
    if (cli_doc_describe) {
        return eshkol_cli_doc_describe(cli_doc_json);
    }
    if (cli_doc_name) {
        return eshkol_cli_doc_lookup(cli_doc_name, cli_doc_json);
    }
    if (cli_doc_search) {
        return eshkol_cli_doc_search(cli_doc_search, nullptr, cli_doc_json);
    }
    if (cli_spec_topic) {
        return eshkol_cli_doc_spec(cli_spec_topic, cli_doc_json);
    }

    if (!run_mode && (backend || compile_timeout)) {
        std::fprintf(stderr, "--backend and --compile-timeout require --run\n");
        return 1;
    }

    // Default optimization level for GENERATED code.
    //
    // A CMake Release build of the compiler does NOT imply optimized *emitted*
    // Eshkol code: the backend optimization plane is independent of how the
    // compiler itself was built (ADR 0007, "Generated code has an independent
    // optimization plane"). Historically this defaulted to O0, so even
    // `eshkol-run file.esk -o bin` produced unoptimized artifacts.
    //
    // Optimize the paths that PRODUCE a persisted artifact (-o AOT binary,
    // -c object, --shared-lib), where the user is building something to keep
    // and run repeatedly, so the "sleeper" O0 default no longer ships
    // unoptimized binaries. Leave the ephemeral/interactive paths (plain run,
    // -r JIT, -e eval, REPL) and debug builds (-g) at O0 for fast turnaround:
    // for those, whole-module optimization (which folds in referenced stdlib)
    // costs far more compile time than a single ephemeral execution saves.
    // An explicit -O<n> always wins on every path, including -O0 to opt out
    // and -O3 for a performance artifact.
    //
    // AD/gradient correctness is unaffected: the default pipeline enables no
    // fast-math or reassociation; only inlining/DCE/vectorization change.
    if (!opt_level_explicit) {
        const bool builds_artifact =
            (output != nullptr) || compile_only || shared_lib;
        bool is_windows_arm64_target = false;
        if (target_triple) {
            std::string triple_str(target_triple);
            std::transform(triple_str.begin(), triple_str.end(), triple_str.begin(),
                           [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            is_windows_arm64_target =
                (triple_str.find("aarch64") != std::string::npos ||
                 triple_str.find("arm64") != std::string::npos) &&
                triple_str.find("windows") != std::string::npos;
        } else {
#if defined(_WIN32) && (defined(_M_ARM64) || defined(__aarch64__))
            is_windows_arm64_target = true;
#endif
        }
        // Windows ARM64 skips even the O0 cleanup pipeline in llvm_codegen.cpp
        // to stay within compile budgets on stdlib-heavy modules; keep default
        // AOT compiles at -O0 there unless the caller explicitly passes -O<n>.
        opt_level = (builds_artifact && !debug_info && !is_windows_arm64_target) ? 2 : 0;
    }

    {
        eshkol::profile::Selection selection;

        if (profile_name) {
            const auto* profile = eshkol::profile::find(profile_name);
            if (!profile) {
                fprintf(stderr,
                        "Unknown execution profile: %s\nSupported profiles: %s\n",
                        profile_name,
                        eshkol::profile::supported_names().c_str());
                return 1;
            }
            selection.requested = profile->id;
            selection.explicit_request = true;
        } else if (wasm_output) {
            selection.requested = eshkol::profile::ExecutionProfile::HostedWasm;
        }

        selection.explicit_target_triple = target_triple;
        selection.compile_only = compile_only != 0;
        selection.shared_lib = shared_lib != 0;
        selection.wasm_flag = wasm_output != 0;
        selection.no_stdlib = no_stdlib != 0;
        selection.eval_mode = eval_expr != nullptr;
        selection.run_mode = run_mode != 0;
        selection.has_eskb_output = eskb_output_path != nullptr;
        selection.has_linked_libs = !linked_libs.empty();

        const auto resolved = eshkol::profile::resolve(selection);
        if (!resolved.error.empty()) {
            fprintf(stderr, "%s\n", resolved.error.c_str());
            return 1;
        }

        compile_only = resolved.compile_only ? 1 : 0;
        no_stdlib = resolved.no_stdlib ? 1 : 0;
        wasm_output = resolved.wasm_output ? 1 : 0;
        freestanding_native_profile =
            resolved.profile &&
            resolved.profile->freestanding &&
            resolved.profile->backend == eshkol::profile::Backend::Native;
        vm_only_profile = resolved.vm_only;
        embedded_vm_profile = resolved.embedded_vm;
        const bool freestanding_kernel_profile =
            resolved.profile &&
            resolved.profile->id == eshkol::profile::ExecutionProfile::FreestandingKernelNative;
        if (resolved.profile) {
            g_active_execution_profile = resolved.profile->id;
        }
        eshkol_set_target(resolved.target_triple);
        eshkol_set_freestanding_codegen(freestanding_native_profile ? 1 : 0);
        eshkol_set_freestanding_kernel_codegen(freestanding_kernel_profile ? 1 : 0);
    }

    // ─── --shared-lib: which artifact? ─────────────────────────────────────
    //
    // `--shared-lib` used to raise compile_only and stop there, so the flag
    // that documents itself as "Compile as shared library" wrote a `.o`/`.bc`
    // pair and exited 0 with no library anywhere — a silent non-delivery of a
    // documented capability.  Resolve the request explicitly:
    //
    //   --shared-lib -c / --emit-object / -o <name>.o  → library-mode OBJECT
    //                                                    (precompiled stdlib,
    //                                                     EshkolCompile.cmake)
    //   --shared-lib (anything else)                   → linked SHARED LIBRARY
    //
    // `--shared-lib --wasm` is the contradiction the profile resolver already
    // rejects for `--profile hosted-wasm`; reject the bare flag pair the same
    // way instead of quietly emitting one of the two.
    bool emit_shared_library = false;
    std::string shared_library_path;
    if (shared_lib) {
        if (wasm_output) {
            fprintf(stderr, "--shared-lib cannot be combined with --wasm\n");
            return 1;
        }
        emit_shared_library =
            !shared_lib_object_flavour_requested(object_output_requested != 0, output);
        if (emit_shared_library) {
            // The module is still emitted through the object writer; the link
            // step below turns that object into the shared library, so the
            // object-only short circuit must not fire.
            compile_only = 0;

            // A LINKED shared library is called by a C host across the real
            // platform ABI, so its exported functions need the platform C
            // calling convention for `eshkol_tagged_value_t` rather than
            // Eshkol's internal first-class-struct convention — the two are
            // not the same and the difference silently corrupted every return
            // value and every tagged argument. See
            // eshkol_set_shared_library_exports().
            //
            // Deliberately NOT set for the relocatable object flavour: those
            // objects are linked into other Eshkol modules that call with the
            // internal convention (the precompiled stdlib, and
            // cmake/EshkolCompile.cmake consumers).
            eshkol_set_shared_library_exports(1);
        }
    }

    // Validate every positional input before opening sources or reserving any
    // output artifact. Silently skipping an unknown suffix can otherwise turn
    // `eshkol-run bad.eskb -o app` into a successful empty executable.
    for (int i = optind; i < argc; ++i) {
        const std::filesystem::path input(argv[i]);
        const std::string ext = input.extension().string();
        const bool source_input = ext == ".esk";
        const bool object_input = ext == ".o";
        if (!source_input && !object_input) {
            eshkol_error("Unsupported input file type '%s' (expected .esk source%s)",
                         argv[i], run_mode ? "" : " or .o object");
            return 1;
        }
        if (run_mode && object_input) {
            eshkol_error("--run accepts .esk source files; object input '%s' is not runnable", argv[i]);
            return 1;
        }
    }

    // -g on a JIT path has no artifact to carry DWARF: `-r`/`-e`/the REPL
    // execute in memory and eshkol_enable_debug_info() is only reached on the
    // AOT codegen path.  Say so instead of accepting the flag and doing
    // nothing — a silently-ignored debug flag is indistinguishable from a
    // debugger that cannot find the source.  JIT DWARF (ORC
    // registerJITEventListener / GDBRegistrationListener) is tracked as a
    // build item; it is not implemented here.
    if (debug_info && (run_mode || eval_expr)) {
        eshkol_warn(
            "-g/--debug-info has no effect under %s: the JIT executes in "
            "memory and emits no DWARF. Build an artifact instead "
            "(`eshkol-run -g -o <out> <file.esk>`) and debug that with "
            "lldb/gdb.",
            run_mode ? "-r/--run" : "-e/--eval");
    }

    if (specialize_known_procs && (run_mode || eval_expr || !output || optind == argc ||
            vm_only_profile || eskb_output_path || shared_lib || wasm_output ||
            compile_only || freestanding_native_profile)) {
        eshkol_error("--specialize-known-procs requires native executable AOT compilation");
        return 1;
    }

    if (!required_vm_entries.empty() && !vm_only_profile) {
        fprintf(stderr, "--require-vm-entry requires a VM profile with --emit-eskb\n");
        return 1;
    }
    if (!required_zero_arg_vm_entries.empty() && !vm_only_profile) {
        fprintf(stderr, "--require-vm-entry-zero-arg requires a VM profile with --emit-eskb\n");
        return 1;
    }
    if (strict_resources && vm_only_profile) {
        eshkol_error("--strict-resources is currently supported only by native compilation "
                     "(JIT -r and AOT); the bytecode VM profile is refused rather than run unchecked");
        return 1;
    }
    if (strict_resources && eval_expr) {
        eshkol_error("--strict-resources cannot certify dynamic --eval expressions");
        return 1;
    }
    if (strict_resources && wasm_output) {
        eshkol_error("--strict-resources currently supports native CPU artifacts only");
        return 1;
    }
    if (strict_resources && !linked_libs.empty()) {
        eshkol_error("Strict resource error: opaque -l libraries are unsupported with --strict-resources");
        return 1;
    }
    // Every unit this driver compiles under --strict-resources passes the
    // strict verdict first; code generation applies no second verdict.
    if (strict_resources) eshkol::setStrictVerdictApplied(true);

    if (!include_paths.empty()) {
        std::string merged;
        const char* existing_path = std::getenv("ESHKOL_PATH");
        if (existing_path && *existing_path) {
            merged = existing_path;
        }
        for (char* path : include_paths) {
            if (!path || !*path) continue;
            if (!merged.empty()) merged.push_back(eshkol_path_separator);
            merged += path;
        }
#ifdef _WIN32
        _putenv_s("ESHKOL_PATH", merged.c_str());
#else
        setenv("ESHKOL_PATH", merged.c_str(), 1);
#endif
    }

    /* Expose command-line feature presence to both frontends, including the
     * AOT child used by a cold persistent-JIT cache build. Values are accepted
     * by the CLI but cond-expand observes the symbol's presence. */
    {
        std::string encoded;
        for (const auto& name : compile_defines) {
            if (!encoded.empty()) encoded.push_back(',');
            encoded += name;
        }
#ifdef _WIN32
        _putenv_s("ESHKOL_COMMAND_DEFINES", encoded.c_str());
#else
        if (encoded.empty()) unsetenv("ESHKOL_COMMAND_DEFINES");
        else setenv("ESHKOL_COMMAND_DEFINES", encoded.c_str(), 1);
#endif
    }

    // Apply the type-system flags to the global config for EVERY mode.
    //
    // This used to live in the AOT branch alone, which the -r and -e branches
    // return before ever reaching, so --strict-types was silently ignored
    // whenever compilation happened in-process: the type checker stayed in
    // gradual mode and reported warnings, the JIT gate below therefore saw no
    // error, and the program the user asked to have strictly checked ran
    // anyway. The flags describe how to compile, not which output mode to
    // produce, so they are applied here, once, ahead of the mode dispatch.
    if (strict_types || unsafe_mode) {
        eshkol_config_t cfg = *eshkol_config_get();
        cfg.strict_types = strict_types;
        cfg.unsafe_mode = unsafe_mode;
        eshkol_config_set(&cfg);
    }

    // If we have an eval expression, use JIT mode
    if (eval_expr) {
        // Initialize runtime system
        if (eshkol_runtime_init() != 0) {
            eshkol_error("Failed to initialize runtime system");
            return 1;
        }
        eshkol_init_limits_from_env();

        // Plumb -O<n> into JIT codegen (defaults to -O0 for fast interactive eval)
        eshkol_set_optimization_level(opt_level);

        // Create JIT context
        eshkol::ReplJITContext jit_ctx;

        // Load stdlib for eval mode
        if (!no_stdlib) {
            if (llvm::Error error = jit_ctx.loadStdlib()) {
                std::cerr << llvm::toString(std::move(error)) << std::endl;
                eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_ERROR);
                return 1;
            }
        }

        // Parse the expression using istringstream (no temp file needed)
        std::string eval_input = std::string(eval_expr) + "\n";
        std::istringstream eval_stream(eval_input);

        // Parse and execute ALL expressions from the input (not just one)
        eshkol_ast_t ast = eshkol_parse_next_ast_from_stream(eval_stream);
        bool parsed_any = false;

        while (ast.type != ESHKOL_INVALID) {
            parsed_any = true;

            if (debug_mode) {
                printf("=== AST ===\n");
                eshkol_ast_pretty_print(&ast, 0);
                printf("===========\n");
            }

            // Execute the AST (definitions don't print, expressions do via display)
            bool is_define = (ast.type == ESHKOL_OP &&
                (ast.operation.op == ESHKOL_DEFINE_OP ||
                 ast.operation.op == ESHKOL_REQUIRE_OP ||
                 ast.operation.op == ESHKOL_IMPORT_OP));

            // Check if it's a display/print call (don't wrap these)
            bool is_output_call = false;
            if (ast.type == ESHKOL_OP && ast.operation.op == ESHKOL_CALL_OP &&
                ast.operation.call_op.func && ast.operation.call_op.func->type == ESHKOL_VAR) {
                const char* name = ast.operation.call_op.func->variable.id;
                if (name && (strcmp(name, "display") == 0 || strcmp(name, "newline") == 0 ||
                             strcmp(name, "print") == 0 || strcmp(name, "write") == 0)) {
                    is_output_call = true;
                }
            }

            // Execute directly (don't auto-wrap with display - let user control output)
            //
            // execute() throws when the form cannot be compiled, or when the
            // JIT gate refuses it because compiling it reported an error. That
            // has to become an ordinary non-zero exit: an uncaught exception
            // here reached std::terminate, so a diagnosed compile failure under
            // -e looked to the shell like a crash of the compiler rather than a
            // rejection of the program.
            try {
                /* execute() returns the form's result as a heap-allocated
                 * int64_t and the contract is caller-owns (every eshkol-repl
                 * call site deletes it). These two driver call sites dropped
                 * it on the floor instead, leaking 8 bytes per top-level form
                 * evaluated -- measured at exactly n+1 allocations for n
                 * definitions under `-e`, so it grew with program length. */
                delete static_cast<int64_t*>(jit_ctx.execute(&ast));
            } catch (const std::exception& e) {
                eshkol_error("Evaluation failed: %s", e.what());
                eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_ERROR);
                return 1;
            }

            // Parse next expression
            ast = eshkol_parse_next_ast_from_stream(eval_stream);
        }

        if (!parsed_any) {
            eshkol_error("Failed to parse expression: %s", eval_expr);
            eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_ERROR);
            return 1;
        }

        eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_NONE);
        return 0;
    }

    // If run mode, JIT execute all expressions from file(s)
    if (run_mode) {
        if (optind == argc) {
            eshkol_error("No input file specified for --run mode");
            print_help(1);
        }

        const char* language_coverage_trace_dir =
            std::getenv("ESHKOL_LANGUAGE_COVERAGE_TRACE_DIR");
        const bool language_coverage_tracing =
            language_coverage_trace_dir && *language_coverage_trace_dir;
        if (!no_stdlib) {
            if (llvm::Error error = validate_resolved_stdlib_artifacts(lib_paths)) {
                std::cerr << llvm::toString(std::move(error)) << std::endl;
                return 1;
            }
        }
        const auto attempt = timing::Clock::now();
        const char* bypass_reason = "source-unavailable";
        if (backend == Backend::jit) {
            jitCacheTrace("bypass", "explicit-jit");
        } else if (argc - optind == 1 && !strict_resources && !debug_mode && !dump_ast && !dump_ir &&
            !language_coverage_tracing && compile_defines.empty()) {
            if (auto cached_status = tryRunFromPersistentJitCache(
                    bypass_reason, compile_timeout.value_or(link_subprocess_timeout_seconds()),
                    argv[0], argv[optind], no_stdlib, strict_types, unsafe_mode,
                    opt_level, target_triple, linked_libs, lib_paths, include_paths)) {
                return *cached_status;
            }
        } else {
            bypass_reason = language_coverage_tracing ? "language-coverage-tracing"
                                                     : "incompatible-options-or-inputs";
            jitCacheTrace("bypass", language_coverage_tracing ? bypass_reason : "multi-file-or-debug");
        }
        if (backend != Backend::jit) {
            const bool refuse = backend == Backend::native;
            const auto now = timing::Clock::now();
            if (timing::format != timing::Format::off)
                timing::report(refuse ? "native-unavailable" : "fallback-jit",
                               attempt, now, bypass_reason);
            else if (backend || compile_timeout)
                std::fprintf(stderr, "-r: %s after %.3f ms (%s)\n",
                             refuse ? "native unavailable" : "falling back to JIT",
                             std::chrono::duration<double, std::milli>(now - attempt).count(),
                             bypass_reason);
            if (refuse) return 1;
        }
        const auto jit_start = timing::Clock::now();

        // Initialize runtime system
        if (eshkol_runtime_init() != 0) {
            eshkol_error("Failed to initialize runtime system");
            return 1;
        }
        eshkol_init_limits_from_env();

        // Plumb -O<n> into JIT codegen (defaults to -O0 for fast turnaround)
        eshkol_set_optimization_level(opt_level);

        // Create JIT context
        eshkol::ReplJITContext jit_ctx;

        // Load stdlib for run mode
        if (!no_stdlib) {
            if (llvm::Error error = jit_ctx.loadStdlib()) {
                std::cerr << llvm::toString(std::move(error)) << std::endl;
                eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_ERROR);
                return 1;
            }
        }

        const auto jit_ready = timing::Clock::now();
        timing::report("jit-init", jit_start, jit_ready);
        // Process each input file
        for (int i = optind; i < argc; i++) {
            std::string filepath = argv[i];

            if (!std::filesystem::exists(filepath)) {
                // A missing input under -r must be fatal: `continue`-ing past it
                // and returning 0 at the end of the loop reported a failed run
                // as success (same masked-failure class as the link fallback).
                eshkol_error("File not found: %s", filepath.c_str());
                eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_ERROR);
                return 1;
            }

            std::ifstream file(filepath);
            if (!file.is_open()) {
                eshkol_error("Failed to open file: %s", filepath.c_str());
                eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_ERROR);
                return 1;
            }
            const std::string file_source_bytes = readFileBytes(filepath);

            if (debug_mode) {
                eshkol_info("JIT running: %s", filepath.c_str());
            }

            // Tier 1 of the module search path for everything this file
            // loads. Without it the in-process JIT resolved a relative
            // `(load "sib.esk")` against the process's working directory
            // while the AOT lane (and therefore the persistent -r run cache)
            // resolved it beside the source file — the same command giving
            // two answers depending only on whether the cache was in play.
            eshkol::platform::ScopedRequiringFile requiring_file(filepath);

            // Runtime diagnostics and both strict-analysis parses share the
            // same source bytes, so a file edit cannot change the checked AST.
            eshkol_set_source_context(filepath.c_str(), file_source_bytes.c_str());

            // Architectural fix for the per-form JIT module boundary class:
            //
            // Previously this loop compiled and executed each top-level form
            // as its own LLVM module, matching REPL interactive semantics.
            // That forced cross-module references for every define-then-use
            // pattern (e.g. (define hw ...) then (parallel-map hw ...)),
            // which tripped thread-pool/closure-capture state issues and
            // hung benches that work cleanly in compiled mode.
            //
            // For file execution the right architectural choice is a single
            // module containing every top-level form — identical to what
            // compiled mode does — then one executeBatch call. require/
            // import forms are still processed inline by the batch path
            // (they load submodules synchronously).
            std::vector<eshkol_ast_t> file_asts;
            file_asts.reserve(64);
            eshkol_reset_parse_errors();
            {
                std::istringstream parse_stream(file_source_bytes);
                eshkol_ast_t ast = eshkol_parse_next_ast_from_stream(parse_stream);
                while (ast.type != ESHKOL_INVALID) {
                    if (debug_mode) {
                        printf("=== AST ===\n");
                        eshkol_ast_pretty_print(&ast, 0);
                        printf("===========\n");
                    }
                    file_asts.push_back(ast);
                    ast = eshkol_parse_next_ast_from_stream(parse_stream);
                }
            }
            // ESH-0361: a hard parse error (e.g. an unbalanced paren →
            // "unexpected end of input in list") stops the parse loop at the
            // ESHKOL_INVALID sentinel — which is ALSO the EOF marker — so without
            // consulting the parser's error flag the -r path ran whatever prefix
            // parsed and exited 0, masking the syntax error from any build step
            // that trusts $?. Mirror the AOT path's post-load parse-error check
            // and make it fatal after the diagnostic. Found by the P8
            // escape-closure fault-injection matrix.
            if (eshkol_parse_had_error()) {
                eshkol_error("Source parsing failed; refusing to run a truncated program");
                file.close();
                eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_ERROR);
                return 1;
            }

            std::vector<eshkol_ast_t> strict_checked_user_asts;
            if (strict_resources) {
                if (argc - optind != 1) {
                    eshkol_error("--strict-resources currently requires one source file in --run mode");
                    file.close();
                    eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_ERROR);
                    return 1;
                }
                std::string base_dir = std::filesystem::path(filepath).parent_path().string();
                if (base_dir.empty()) base_dir = ".";
                g_strict_source_identities.clear();
                g_capture_strict_source_identity = true;
                recordStrictSourceIdentityBytes(filepath, file_source_bytes);
                // Analyze a fresh parse copy so the normal in-process JIT
                // still executes its established per-module require path.
                // process_requires rewrites AST bindings while flattening
                // modules, so sharing the original AST here would make the
                // subsequent JIT import execute a different program.
                std::vector<eshkol_ast_t> strict_asts;
                eshkol_reset_parse_line_counter();
                eshkol_reset_parse_errors();
                {
                    std::istringstream strict_parse_stream(file_source_bytes);
                    eshkol_ast_t strict_ast = eshkol_parse_next_ast_from_stream(strict_parse_stream);
                    while (strict_ast.type != ESHKOL_INVALID) {
                        strict_asts.push_back(strict_ast);
                        strict_ast = eshkol_parse_next_ast_from_stream(strict_parse_stream);
                    }
                }
                if (eshkol_parse_had_error()) {
                    eshkol_error("Strict resource analysis parse failed; refusing to run");
                    file.close();
                    eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_ERROR);
                    return 1;
                }
                g_module_load_failed = false;
                const bool saved_precompiled_stdlib = using_precompiled_stdlib;
                using_precompiled_stdlib = !no_stdlib;
                process_requires(strict_asts, base_dir, debug_mode);
                using_precompiled_stdlib = saved_precompiled_stdlib;
                process_imports(strict_asts, base_dir, debug_mode);
                if (g_module_load_failed) {
                    eshkol_error("Unresolved module dependency; refusing strict resource analysis");
                    file.close();
                    eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_ERROR);
                    return 1;
                }
                if (!checkStrictOwnership(strict_asts)) {
                    file.close();
                    eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_ERROR);
                    return 1;
                }
                std::string changed_source;
                if (!strictSourceIdentitiesUnchanged(&changed_source)) {
                    eshkol_error("A source module changed after strict resource analysis; refusing to run: %s",
                                 changed_source.c_str());
                    file.close();
                    eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_ERROR);
                    return 1;
                }
                g_capture_strict_source_identity = false;
                const size_t module_prefix = std::min(g_module_ast_prefix_count,
                                                       strict_asts.size());
                strict_checked_user_asts.insert(strict_checked_user_asts.end(),
                    strict_asts.begin() + static_cast<std::ptrdiff_t>(module_prefix),
                    strict_asts.end());
                // The resource pass used the AOT resolver on an isolated AST
                // parse. Restore the JIT compilation-unit registry before the
                // original ASTs enter their normal module-load path.
                eshkol::library_registry::reset();
                g_module_load_failed = false;
            }

            // Multi-form include, include-ci and top-level begin parse as
            // sequences. Expose their dependencies before planning this unit,
            // as process_requires does for AOT. Keep all other forms in one
            // batch so included definitions can still refer forward.
            flatten_top_level_sequences(file_asts);

            // Process require/import up front so their module contents are
            // available as externally-resolvable symbols before batch codegen.
            // Everything else gets batched into a single module.
            std::vector<eshkol_ast_t> batch;
            batch.reserve(file_asts.size());

            // The requires are hoisted out of the batch, but *resolving* them
            // is a compile-time decision that has to follow the order the forms
            // were written in — otherwise a `define-library` could not be
            // established before the `import` below it. So the walk registers
            // this unit's libraries and settles each import against them here,
            // in textual order, and only what is left over is handed to the JIT
            // module loader. Same rule as the AOT lane in process_requires().
            eshkol::library_registry::planUnit(file_asts);

            for (auto& ast : file_asts) {
                resolve_unit_libraries_in_form(ast);

                bool is_load = (ast.type == ESHKOL_OP &&
                    (ast.operation.op == ESHKOL_REQUIRE_OP ||
                     ast.operation.op == ESHKOL_IMPORT_OP));

                // Fully satisfied by this compilation unit: the library's
                // bindings are already among the batched forms above. Import
                // modifiers are binding metadata, not generated definitions.
                if (is_load && ast.operation.op == ESHKOL_REQUIRE_OP &&
                    ast.operation.require_op.num_modules == 0) {
                    continue;
                }

                if (is_load) {
                    try {
                        /* Caller-owns; see the -e call site above. */
                        delete static_cast<int64_t*>(jit_ctx.execute(&ast));
                    } catch (const std::exception& e) {
                        eshkol_error("JIT dependency load failed: %s", e.what());
                        file.close();
                        eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_ERROR);
                        return 1;
                    }
                } else {
                    if (!strict_resources) {
                        update_ast_references(&ast, g_import_bindings);
                        batch.push_back(ast);
                    }
                }
            }

            if (strict_resources) {
                // Execute the exact expanded user forms that the analyzer
                // checked, after the ordinary JIT require path has loaded the
                // source modules into this JIT context.
                batch = std::move(strict_checked_user_asts);
            }

            if (!batch.empty()) {
                try {
                    /* Caller-owns; see the -e call site above. */
                    delete static_cast<int64_t*>(
                        jit_ctx.executeBatch(batch, /*silent=*/false));
                } catch (const std::exception& e) {
                    eshkol_error("JIT batch execution failed: %s", e.what());
                    // Quirk #6 (2026-04-23): surface the failure in the
                    // exit status. The -r path used to return 0 even
                    // when batch codegen failed (LLVM verification
                    // error, module unwrap, etc.), which made compile
                    // failures look like "program ran but printed
                    // nothing" to the user. executeBatch now throws
                    // on codegen failure; signal the caller via non-
                    // zero exit so CI / bench / scripts see it.
                    file.close();
                    eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_NONE);
                    return 1;
                }
            }

            file.close();
        }

        timing::report("jit-compile-and-run", jit_ready);
        eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_NONE);
        return 0;
    }

#include "eshkol_run_compile_pipeline.inc"
}
