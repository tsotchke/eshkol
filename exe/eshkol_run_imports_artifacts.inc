static const std::set<std::string> kStrictStdlibScalarPrimitives = {
    "inexact->exact", "make-rational"
};
static size_t g_module_ast_prefix_count = 0;
static bool g_capture_strict_source_identity = false;
static std::map<std::string, std::string> g_strict_source_identities;
static bool g_strict_source_identity_conflict = false;

static std::string strictSourceDigest(const std::string& bytes) {
    llvm::SHA256 hash;
    hash.update(llvm::StringRef(bytes.data(), bytes.size()));
    return sha256Hex(hash);
}

static void recordStrictSourceIdentity(const std::filesystem::path& path) {
    if (!g_capture_strict_source_identity) return;
    std::error_code ec;
    const std::string canonical = std::filesystem::weakly_canonical(path, ec).string();
    const std::string key = canonical.empty() ? path.string() : canonical;
    const std::string bytes = readFileBytes(path);
    const std::string digest = strictSourceDigest(bytes);
    if (!eshkol::strict_source_identity::remember(g_strict_source_identities, key, digest))
        g_strict_source_identity_conflict = true;
}

static void recordStrictSourceIdentityBytes(const std::filesystem::path& path,
                                            const std::string& bytes) {
    if (!g_capture_strict_source_identity) return;
    std::error_code ec;
    const std::string canonical = std::filesystem::weakly_canonical(path, ec).string();
    const std::string key = canonical.empty() ? path.string() : canonical;
    const std::string digest = strictSourceDigest(bytes);
    if (!eshkol::strict_source_identity::remember(g_strict_source_identities, key, digest))
        g_strict_source_identity_conflict = true;
}

static bool strictSourceIdentitiesUnchanged(std::string* changed_path = nullptr) {
    if (g_strict_source_identity_conflict) {
        if (changed_path) *changed_path = "source parsed with multiple contents";
        return false;
    }
    return eshkol::strict_source_identity::unchanged(g_strict_source_identities,
        [](const std::string& path) { return strictSourceDigest(readFileBytes(path)); },
        changed_path);
}

static bool hasVerifiedResourceModuleIdentity(const sr::ModuleContract& contract,
                                              const std::string& module_path,
                                              const std::set<std::string>& exports) {
    std::set<std::string> names;
    for (size_t i = 0; i < contract.count; ++i) names.insert(contract.contracts[i].name);
    if (exports != names) return false;
    if (g_capture_strict_source_identity) {
        std::error_code ec;
        const std::string canonical = std::filesystem::weakly_canonical(module_path, ec).string();
        const std::string key = canonical.empty() ? module_path : canonical;
        auto parsed_source = g_strict_source_identities.find(key);
        return parsed_source != g_strict_source_identities.end() &&
               parsed_source->second == contract.sha256;
    }
    const std::string bytes = readFileBytes(module_path);
    if (bytes.empty()) return false;
    llvm::SHA256 hash;
    hash.update(llvm::StringRef(bytes.data(), bytes.size()));
    return sha256Hex(hash) == contract.sha256;
}

// Returns the module's contract when its source matches the reviewed pin.
// A module that has a contract but does not match is recorded as untrusted;
// the strict profile then refuses the program instead of guessing.
static const sr::ModuleContract* recordResourceModuleIdentity(const std::string& module_name,
                                                              const std::string& module_path,
                                                              const std::set<std::string>& exports) {
    const sr::ModuleContract* contract = sr::findModuleContract(module_name.c_str());
    if (!contract) return nullptr;
    if (hasVerifiedResourceModuleIdentity(*contract, module_path, exports)) {
        g_verified_resource_modules[module_name] = contract;
        g_resource_contracts.untrusted_modules.erase(module_name);
        return contract;
    }
    g_verified_resource_modules.erase(module_name);
    g_resource_contracts.untrusted_modules.insert(module_name);
    return nullptr;
}

// A precompiled object can execute a body different from the parsed
// declarations, so source identity cannot authenticate its runtime effects.
static void recordOpaqueResourceModule(const std::string& module_name) {
    if (!sr::findModuleContract(module_name.c_str())) return;
    g_verified_resource_modules.erase(module_name);
    g_resource_contracts.untrusted_modules.insert(module_name);
}

static void recordTrustedResourceDefinitions(const std::vector<eshkol_ast_t>& module_asts,
                                             const sr::ModuleContract& contract) {
    for (const auto& ast : module_asts) {
        if (ast.type != ESHKOL_OP || ast.operation.op != ESHKOL_DEFINE_OP ||
            !ast.operation.define_op.name) continue;
        const sr::Contract* entry = sr::findContract(contract.contracts, contract.count,
                                                     ast.operation.define_op.name);
        if (entry) g_resource_contracts.definitions[ast.operation.define_op.name] = entry;
    }
}

static void recordVerifiedStdlibScalarPrimitives(
    const std::vector<eshkol_ast_t>& module_asts) {
    if (!g_verified_stdlib_artifact_identity) return;
    for (const auto& ast : module_asts) {
        if (ast.type != ESHKOL_OP) continue;
        const char* name = nullptr;
        if (ast.operation.op == ESHKOL_DEFINE_OP)
            name = ast.operation.define_op.name;
        else if (ast.operation.op == ESHKOL_EXTERN_OP)
            name = ast.operation.extern_op.name;
        if (name && kStrictStdlibScalarPrimitives.count(name))
            g_resource_contracts.scalar_primitives.insert(name);
        if (const sr::Contract* contract = sr::findBuiltinContract(name))
            g_resource_contracts.stdlib_contracts[name] = contract;
    }
}

static bool checkStrictOwnership(const std::vector<eshkol_ast_t>& forms) {
    auto errors = eshkol::checkOwnership(forms, &g_resource_contracts);
    if (!errors.empty()) eshkol_error("Ownership analysis failed:");
    for (const auto& error : errors) eshkol_error("%s", error.c_str());
    return errors.empty();
}

// ===== ESCAPE ANALYSIS =====
// Compile-time tracking of value flow for allocation decisions

static EscapeAnalyzer g_escape_analyzer;

// ===== END ESCAPE ANALYSIS =====

// Forward declarations
static void process_imports(std::vector<eshkol_ast_t>& asts, const std::string& base_dir, bool debug_mode);
static void process_requires(std::vector<eshkol_ast_t>& asts, const std::string& base_dir, bool debug_mode);
static void load_file_asts(const std::string& filepath, std::vector<eshkol_ast_t>& asts, bool debug_mode);
static bool g_source_parse_failed = false;
// ESH-0361: a required module that does not resolve on ANY search path is a hard
// dependency failure. process_requires() prints "Module '…' not found" and used
// to `continue`, so the AOT driver compiled the program WITHOUT the module and
// exited 0 — masking the failure (and, for `eshkol-run bad.esk -o out`, writing
// a binary that silently dropped the dependency). Set here, checked before any
// codegen so a genuinely missing require is fatal and nothing is written. Found
// by the P8 escape-closure fault-injection matrix.
static bool g_module_load_failed = false;
static eshkol::profile::ExecutionProfile g_active_execution_profile =
    eshkol::profile::ExecutionProfile::HostedNative;
/* Import aliases are semantic bindings, not generated Scheme definitions. */
static std::map<std::string, std::string> g_import_bindings;

static void print_help(int x = 0)
{
    printf(
        "Usage: eshkol-run [options] <input.esk|input.o> [input.esk|input.o]\n"
        "       eshkol-run -e '<expression>'   (JIT evaluate expression)\n"
        "       eshkol-run -r <file.esk>       (JIT run file)\n\n"
        "\t--help:[-h] = Print this help message.\n"
        "\t--debug:[-d] = Debugging information added inside the program.\n"
        "\t--dump-ast:[-a] = Dumps the AST into a .ast file.\n"
        "\t--dump-hir = Elaborates, verifies, and dumps ADR-0004 Typed HIR.\n"
        "\t--hir-verify = Run ADR-0004 Typed HIR verification as a hard gate before lowering.\n"
        "\t--hir-lower-ll PATH = Directly lower verified Erased HIR to LLVM IR at PATH.\n"
        "\t--hir-lower-eskb PATH = Directly lower verified Erased HIR to ESKB v2 bytecode at PATH.\n"
        "\t--hir-opt = Run ADR-0004 Typed HIR optimization passes (also enabled by -O1+).\n"
        "\t--emit-interface PATH = Emit versioned binary .eski module interface to PATH.\n"
        "\t--emit-c-header PATH = Emit C11 interop header (.h) for exported symbols to PATH.\n"
        "\t--emit-fortran-mod PATH = Emit Fortran 2008 ISO_C_BINDING module (.f90) to PATH.\n"
        "\t--use-interface PATH = Load and ABI-validate a precompiled .eski module interface.\n"
        "\t--no-hir = Disable the default Eshkol-Core HIR elaboration/verification/optimization pass.\n"
        "\t--dump-ir:[-i] = Dumps the IR into a .ll file.\n"
        "\t--output:[-o] = Set the output path. The artifact kind follows the\n"
        "\t    other flags: a native binary by default, a relocatable object\n"
        "\t    with -c/--compile-only, a shared library with --shared-lib, or\n"
        "\t    a WebAssembly module with --wasm.\n"
        "\t--compile-only:[-c] = Compiles into an intermediate object file.\n"
        "\t--emit-object = Alias for --compile-only.\n"
        "\t--emit-depfile PATH = With -o/--emit-object, write a Makefile-format\n"
        "\t    depfile listing the entry source plus every file transitively\n"
        "\t    reached via (load …)/(import …)/(require …), so a build system\n"
        "\t    (e.g. ninja DEPFILE) recompiles the object when any of them change.\n"
        "\t--specialize-known-procs = Specialize known capture-free procedure calls in a native executable.\n"
        "\t--shared-lib:[-s] = Links a loadable shared library (.dylib/.so/.dll)\n"
        "\t    with no `main` and LinkOnceODR linkage on every definition. Its\n"
        "\t    exported functions use the platform C ABI for tagged values, so a\n"
        "\t    host can dlopen it, call `__eshkol_lib_init__(arena)` once, then\n"
        "\t    call them as declared in <eshkol/eshkol.h>. Add -c (or name a\n"
        "\t    `-o <path>.o`) to stop at the library-mode object instead, which\n"
        "\t    is what a build system linking Eshkol objects wants; that object\n"
        "\t    keeps Eshkol's internal convention and is not C-callable.\n"
        "\t-fPIC = Emit position-independent native AOT object code; redundant\n"
        "\t    for WebAssembly and artifactless -r/-e paths.\n"
        "\t-I DIR = Add a source/module search path.\n"
        "\t-D NAME[=VALUE] = Define a compile-time feature visible to cond-expand.\n"
        "\t--wasm:[-w] = Compiles to WebAssembly (.wasm) format.\n"
        "\t--profile NAME = Use an execution profile.\n"
        "\t    Profiles: hosted-native, hosted-wasm, hosted-vm, freestanding-kernel-native,\n"
        "\t              freestanding-mcu-native, eshkol-os-user, freestanding-vm, embedded-vm.\n"
        "\t--target TRIPLE = Set the LLVM target triple.\n"
        "\t--emit-eskb:[-B] PATH = Emit a bytecode-VM ESKB module to PATH\n"
        "\t    instead of a native artifact.\n"
        "\t--require-vm-entry NAME = Require a named VM entry in emitted ESKB.\n"
        "\t--require-vm-entry-zero-arg NAME = Require a named zero-argument VM entry in emitted ESKB.\n"
        "\t--lib:[-l] = Links a shared library to the resulting executable.\n"
        "\t--lib-path:[-L] = Adds a directory to the library search path.\n"
        "\t--no-stdlib:[-n] = Do not auto-load the standard library.\n"
        "\t--eval:[-e] = JIT evaluate an expression; output is shown via (display ...).\n"
        "\t--run:[-r] = JIT-compile and run a file in memory (no artifact is\n"
        "\t    written). Takes the input file as a plain positional argument,\n"
        "\t    not an option value: `-r file.esk`, not `--run=file.esk`.\n"
        "\t--time-phases[=json] = Completed phase timings to stderr (JSON Lines with =json).\n"
        "\t--backend auto|native|jit = -r only. Default auto permits JIT fallback.\n"
        "\t--compile-timeout SEC = -r cache build deadline (0 disables, defaults to link timeout).\n"
        "\t--version = Print version information.\n"
        "\t--features = Print this build's compile-time capabilities as\n"
        "\t    machine-parseable KEY=VALUE lines, then exit.\n"
        "\t--abi-fingerprint = Print the object-ABI fingerprint (ADR-0012)\n"
        "\t    this build was compiled against, as KEY=VALUE lines, then exit.\n"
        "\t--debug-info:[-g] = Emit DWARF debug info (enables lldb/gdb source-level debugging).\n"
        "\t--optimize:[-O] N = Set LLVM optimization level (0=none, 1=basic, 2=full, 3=aggressive).\n"
        "\t--types=gradual|strict = Type-checking mode (default gradual: type mismatches warn).\n"
        "\t                 strict makes every type error fatal. Dependent-type obligations\n"
        "\t                 and linearity violations are fatal in both modes.\n"
        "\t--strict-types = Same as --types=strict.\n"
        "\t--max-source-bytes=N = Largest source text accepted, in bytes (N, NK,\n"
        "\t                 NM, NG; default 64M, 0 removes the cap). Also\n"
        "\t                 ESHKOL_MAX_SOURCE_BYTES. Nesting DEPTH has no limit:\n"
        "\t                 both readers carry nesting on their own heap stack.\n"
        "\t--max-pass-depth=N = Levels of CODE nesting the compiler will descend\n"
        "\t                 (default 1000, 0 removes the count). Also\n"
        "\t                 ESHKOL_MAX_PASS_DEPTH. Quoted DATA is unaffected.\n"
        "\t--strict-resources = Check core.net resource ownership in the supported native fragment.\n"
        "\t--unsafe = Skip static type and ownership checks for legacy programs.\n\n"
        "Eshkol Compiler v%s\n",
        ESHKOL_VER
    );
    exit(x);
}

// Load ASTs from a file
static void load_file_asts(const std::string& filepath, std::vector<eshkol_ast_t>& asts, bool debug_mode)
{
    // Check file exists first (required before calling canonical)
    if (!std::filesystem::exists(filepath)) {
        eshkol_error("File not found: %s", filepath.c_str());
        g_module_load_failed = true;
        return;
    }
    // Normalize path to prevent duplicate imports
    std::string normalized_path = std::filesystem::canonical(filepath).string();

    // Skip if already imported
    if (imported_files.count(normalized_path)) {
        if (debug_mode) {
            eshkol_debug("Skipping already imported file: %s", normalized_path.c_str());
        }
        return;
    }
    imported_files.insert(normalized_path);

    std::ifstream read_file(filepath, std::ios::binary);
    if (!read_file.is_open()) {
        eshkol_error("Failed to open file: %s", filepath.c_str());
        g_module_load_failed = true;
        return;
    }
    const std::string source_bytes(
        (std::istreambuf_iterator<char>(read_file)), std::istreambuf_iterator<char>());
    recordStrictSourceIdentityBytes(filepath, source_bytes);

    if (debug_mode) {
        eshkol_info("Loading file: %s", filepath.c_str());
    }

    // Reset cumulative line/column counter so this file's first AST is at
    // line 1.  Without this, a file loaded after some other file would
    // start counting at the previous file's last line.
    eshkol_set_parse_source_context(filepath.c_str());
    eshkol_reset_parse_line_counter();

    std::istringstream parse_stream(source_bytes);
    eshkol_ast_t ast = eshkol_parse_next_ast_from_stream(parse_stream);
    while (ast.type != ESHKOL_INVALID) {
        if (debug_mode) {
            printf("\n=== AST Debug Output ===\n");
            eshkol_ast_pretty_print(&ast, 0);
            printf("========================\n\n");
        }
        asts.push_back(ast);
        ast = eshkol_parse_next_ast_from_stream(parse_stream);
    }
    /* ESHKOL_INVALID is also the parser's EOF sentinel.  If the stream has
     * not reached EOF, however, the invalid node is a reported syntax error
     * and compilation must not silently truncate the file and return success
     * (notably for the R7RS `syntax-error` form). */
    if (!parse_stream.eof()) g_source_parse_failed = true;

    read_file.close();
}

static void flatten_top_level_sequences(std::vector<eshkol_ast_t>& asts)
{
    eshkol::splice_toplevel_forms(asts);   // R7RS 5.1, one rule (syntax_datum.h)
}

// Process import statements in ASTs and load referenced files
static void process_imports(std::vector<eshkol_ast_t>& asts, const std::string& base_dir, bool debug_mode)
{
    flatten_top_level_sequences(asts);

    std::vector<eshkol_ast_t> new_asts;
    std::vector<eshkol_ast_t> imported_asts;

    for (auto& ast : asts) {
        if (ast.type == ESHKOL_OP && ast.operation.op == ESHKOL_IMPORT_OP) {
            // This is an import statement
            std::string import_path = ast.operation.import_op.path;

            // Same search order as `require`/`load` — a path-form `import`
            // is the same question asked with different syntax, so it goes
            // through the same resolver rather than a private base_dir-only
            // rule that answered differently from every other lane.
            std::string resolved = eshkol::platform::resolve_module_source_path(
                import_path, base_dir);
            if (resolved.empty()) {
                eshkol_error("Import file not found: %s", import_path.c_str());
                g_module_load_failed = true;
                continue;
            }
            std::filesystem::path resolved_path(resolved);

            // Load the imported file
            std::vector<eshkol_ast_t> file_asts;
            load_file_asts(resolved_path.string(), file_asts, debug_mode);

            // Recursively process requires and imports in the loaded file
            // (included files inside an imported file may contain require forms).
            std::string import_dir = resolved_path.parent_path().string();
            process_requires(file_asts, import_dir, debug_mode);
            process_imports(file_asts, import_dir, debug_mode);

            // Add imported ASTs (definitions from the imported file)
            for (auto& imported_ast : file_asts) {
                imported_asts.push_back(imported_ast);
            }

            // Don't add the import statement itself to new_asts
        } else {
            // Not an import, keep the AST
            new_asts.push_back(ast);
        }
    }

    // Prepend imported ASTs before the current file's ASTs
    asts.clear();
    for (auto& ast : imported_asts) {
        asts.push_back(ast);
    }
    for (auto& ast : new_asts) {
        asts.push_back(ast);
    }
}

// The `-L<dir>` directories, in command-line order, as search roots.
static std::vector<std::string> explicit_library_dirs(const std::vector<char*>& lib_paths)
{
    std::vector<std::string> dirs;
    dirs.reserve(lib_paths.size());
    for (const auto* lib_path : lib_paths) {
        if (!lib_path || lib_path[0] == '\0') {
            continue;
        }
        dirs.emplace_back(lib_path);
    }
    return dirs;
}

// Print a resolution note when the artifact did not come from this compiler's
// own install, or when its embedded build stamp disagrees with this build. A
// version disagreement is the dangerous case — the archive can satisfy every
// symbol and still have been built against a different tagged-value/arena
// layout — so it is a warning, not a note.
static void report_artifact_resolution(
    std::string_view label,
    const eshkol::platform::ResolvedInstallArtifact& artifact,
    bool verify_version = true)
{
    const auto note = eshkol::platform::describe_install_artifact(
        label, artifact, verify_version);
    if (note.text.empty()) {
        return;
    }
    // Resolution runs from several call sites (module tree lookups in
    // particular); the user needs the note once, not once per lookup.
    static std::set<std::string> already_reported;
    if (!already_reported.insert(note.text).second) {
        return;
    }
    if (note.severe) {
        eshkol_warn("%s", note.text.c_str());
    } else {
        eshkol_notice("%s", note.text.c_str());
    }
}

// Find the pre-compiled stdlib.o file
static llvm::Error validate_stdlib_object_file(const std::string& path)
{
    auto buffer = llvm::MemoryBuffer::getFile(path);
    if (!buffer) {
        return llvm::createStringError(
            llvm::errc::io_error,
            "rejecting precompiled stdlib object %s: could not read object (%s)",
            path.c_str(), buffer.getError().message().c_str());
    }
    std::string found_identity;
    if (!eshkol::stdlib_identity::matches_object(
            (*buffer)->getMemBufferRef(), found_identity)) {
        return llvm::createStringError(
            llvm::errc::invalid_argument,
            "rejecting precompiled stdlib object %s: %s; expected %s. Rebuild or reinstall the matching Eshkol package",
            path.c_str(), found_identity.c_str(),
            static_cast<const char*>(ESHKOL_STDLIB_IDENTITY_SYMBOL));
    }
    g_verified_stdlib_artifact_identity = true;
    return llvm::Error::success();
}

static llvm::Expected<std::string> find_stdlib_object(
    const std::vector<char*>& lib_paths)
{
    const auto resolved = eshkol::stdlib_identity::resolve_artifact(
        eshkol::platform::install_library_roots(explicit_library_dirs(lib_paths)),
        "stdlib.o");
    if (resolved.found()) {
        if (llvm::Error error = validate_stdlib_object_file(resolved.path))
            return error;
    }
    // Origin is still useful after identity validation; foreign artifacts are
    // rejected above before they can enter the link command.
    report_artifact_resolution("precompiled stdlib object", resolved,
                               /*verify_version=*/false);
    return resolved.path;
}

static llvm::Error validate_stdlib_bitcode_file(const std::string& path)
{
    auto buffer = llvm::MemoryBuffer::getFile(path);
    if (!buffer) {
        return llvm::createStringError(
            buffer.getError(), "rejecting precompiled stdlib bitcode %s: cannot read",
            path.c_str());
    }
    llvm::LLVMContext context;
    auto module = llvm::getLazyBitcodeModule(
        (*buffer)->getMemBufferRef(), context, /*ShouldLazyLoadMetadata=*/true);
    if (!module) {
        return llvm::createStringError(
            llvm::errc::invalid_argument,
            "rejecting precompiled stdlib bitcode %s: cannot parse (%s)",
            path.c_str(), llvm::toString(module.takeError()).c_str());
    }
    std::string found_identity;
    if (!eshkol::stdlib_identity::matches_module(**module, found_identity)) {
        return llvm::createStringError(
            llvm::errc::invalid_argument,
            "rejecting precompiled stdlib bitcode %s: %s; expected %s",
            path.c_str(), found_identity.c_str(), static_cast<const char*>(ESHKOL_STDLIB_IDENTITY_SYMBOL));
    }
    g_verified_stdlib_artifact_identity = true;
    return llvm::Error::success();
}

static llvm::Error validate_resolved_stdlib_artifacts(
    const std::vector<char*>& lib_paths)
{
    const auto roots = eshkol::platform::install_library_roots(
        explicit_library_dirs(lib_paths));
    const auto bitcode = eshkol::stdlib_identity::resolve_artifact(
        roots, "stdlib.bc");
    if (bitcode.found()) {
        if (llvm::Error error = validate_stdlib_bitcode_file(bitcode.path))
            return error;
    }
    const auto object = eshkol::stdlib_identity::resolve_artifact(
        roots, "stdlib.o");
    if (object.found()) {
        if (llvm::Error error = validate_stdlib_object_file(object.path))
            return error;
    }
    return llvm::Error::success();
}

// Find the runtime library. Prefer the split runtime archive; fall back to the
// historical aggregate archive for older build/install layouts.
//
// Location-major (see platform_runtime.h): BOTH names are tried in a root
// before the next root is opened, so `libeshkol-static.a` sitting beside the
// compiler outranks a `libeshkol-runtime.a` in /usr/local/lib. The reverse
// order — every location for `eshkol-runtime` first — is what let a stale
// system archive win over the compiler's own (RC B3): an install that ships
// only the legacy aggregate name silently linked someone else's runtime.
/* Object inputs include cached compiler output and user-supplied .o files.
 * An undefined evaluator entry requires the same runtime as the JIT host. */
static llvm::Expected<bool> aot_requires_evaluator(const std::vector<char*>& objects) {
    llvm::LLVMContext context;
    for (const char* path : objects) {
        auto buffer = llvm::MemoryBuffer::getFile(path);
        if (!buffer) return llvm::errorCodeToError(buffer.getError());
        auto symbols = llvm::object::SymbolicFile::createSymbolicFile(
            (*buffer)->getMemBufferRef(), llvm::file_magic::unknown, &context);
        if (!symbols) {
            // The platform linker also accepts native formats LLVM cannot inspect.
            llvm::consumeError(symbols.takeError());
            continue;
        }
        for (const auto& symbol : (*symbols)->symbols()) {
            auto flags = symbol.getFlags();
            if (!flags) return flags.takeError();
            if (!(*flags & llvm::object::BasicSymbolRef::SF_Undefined)) continue;
            std::string spelling;
            llvm::raw_string_ostream writer(spelling);
            if (auto error = symbol.printName(writer)) return error;
            llvm::StringRef name(spelling);
            name.consume_front("__imp_");
            name.consume_front("_");
            if (name == "eshkol_eval" || name.starts_with("eshkol_eval_") ||
                name == "eshkol_compile" || name == "eshkol_compile_with_env" ||
                name == "eshkol_compile_sret")
                return true;
        }
    }
    return false;
}

static bool append_aot_evaluator_archives(std::vector<std::string>& args,
                                          const std::filesystem::path& directory) {
    using eshkol::platform::static_library_name;
    auto compiler = directory / static_library_name("eshkol-evaluator-compiler");
    if (!std::filesystem::is_regular_file(compiler))
        compiler = directory / static_library_name("eshkol-static");
    const auto repl = directory / static_library_name("eshkol-repl-lib");
    if (!std::filesystem::is_regular_file(compiler) || !std::filesystem::is_regular_file(repl)) {
        eshkol_error("Runtime eval requires the matching evaluator compiler and REPL archives in %s",
                     directory.string().c_str());
        return false;
    }
#ifdef _WIN32
    auto exports = directory / "eshkol-evaluator-runtime.def";
    if (!std::filesystem::is_regular_file(exports))
        exports = directory / "eshkol-run_runtime_exports.def";
    if (!std::filesystem::is_regular_file(exports))
        exports = directory.parent_path() / "eshkol-run_runtime_exports.def";
    if (!std::filesystem::is_regular_file(exports)) {
        eshkol_error("Runtime eval requires the matching Windows runtime export definition");
        return false;
    }
#endif
#ifdef __APPLE__
    args.insert(args.end(), {"-Xlinker", "-force_load", "-Xlinker", compiler.string(),
                             "-Xlinker", "-force_load", "-Xlinker", repl.string(),
                             "-Xlinker", "-export_dynamic"});
#elif defined(_WIN32) && defined(_MSC_VER)
    // The same bounded PE exports used by the compiler retain the runtime.
    args.insert(args.end(), {compiler.string(), repl.string(), "-Xlinker", "/DEF:" + exports.string(),
                             "-Xlinker", "/INCLUDE:eshkol_eval_bridge_linked"});
#else
    args.insert(args.end(), {"-Wl,--whole-archive", compiler.string(), repl.string(),
                             "-Wl,--no-whole-archive"});
#ifdef _WIN32
    args.push_back(exports.string());
#else
    args.push_back("-Wl,--export-dynamic");
#endif
#endif
    return true;
}

static eshkol::platform::ResolvedInstallArtifact resolve_runtime_archive(
    const std::vector<char*>& lib_paths)
{
    return eshkol::platform::resolve_install_artifact(
        eshkol::platform::install_library_roots(explicit_library_dirs(lib_paths)),
        {
            eshkol::platform::static_library_name("eshkol-runtime"),
            eshkol::platform::static_library_name("eshkol-static"),
        });
}

// ─── --shared-lib artifact naming ──────────────────────────────────────────
//
// `--shared-lib` promises a shared library (docs/API_REFERENCE.md: "Compile as
// shared library (LinkOnceODR linkage)").  Historically it only ever raised
// `compile_only`, so the driver wrote `<name>.o` + `<name>.bc` and exited 0 —
// a documented capability that silently produced no library at all.  The flag
// now links a real, loadable shared library; the relocatable-object flavour
// (which the precompiled-stdlib build and cmake/EshkolCompile.cmake want) is
// selected by ALSO passing -c/--compile-only/--emit-object, or by naming an
// output that already ends in `.o`.
//
// Returns true when the request is for the object flavour.
static bool shared_lib_object_flavour_requested(bool object_output_requested,
                                                const char* requested_output)
{
    if (object_output_requested) {
        return true;
    }
    if (requested_output && *requested_output) {
        const std::filesystem::path path(requested_output);
        if (path.extension() == ".o" || path.extension() == ".obj") {
            return true;
        }
    }
    return false;
}

// Build the platform-native shared-library path for a --shared-lib build.
// `libfns.dylib` / `libfns.so` / `fns.dll` from `-o fns`; an output that
// already carries the platform suffix is honoured verbatim so callers can
// name the artifact exactly.
static std::string shared_library_output_path(const char* requested_output,
                                              const std::string& module_name)
{
    const std::string prefix = ESHKOL_HOST_SHARED_LIBRARY_PREFIX;
    const std::string suffix = ESHKOL_HOST_SHARED_LIBRARY_SUFFIX;

    std::filesystem::path path = (requested_output && *requested_output)
                                     ? std::filesystem::path(requested_output)
                                     : std::filesystem::path(module_name);

    std::string name = path.filename().string();
    if (name.empty()) {
        name = module_name;
    }

    const bool already_suffixed =
        !suffix.empty() && name.size() > suffix.size() &&
        name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0;
    if (!already_suffixed) {
        if (!prefix.empty() && name.rfind(prefix, 0) != 0) {
            name = prefix + name;
        }
        name += suffix;
    }

    const auto parent = path.parent_path();
    return parent.empty() ? name : (parent / name).generic_string();
}

// An explicitly required installed module can itself require the precompiled
// stdlib. Make the object available to that module's dependencies.
static bool requires_stdlib(const std::vector<eshkol_ast_t>& asts)
{
    for (const auto& ast : asts) {
        if (ast.type == ESHKOL_OP && ast.operation.op == ESHKOL_REQUIRE_OP) {
            for (uint64_t i = 0; i < ast.operation.require_op.num_modules; i++) {
                std::string module_name = ast.operation.require_op.module_names[i];
                if (eshkol_stdlib_module_path(module_name.c_str())) {
                    return true;
                }
            }
        }
    }
    return false;
}

// ESH-0220: Check if any AST contains an EXPLICIT `(require stdlib)` —
// as opposed to requires_stdlib() above, which also matches any dotted
// `core.*` require. This narrower check gates whether we still need to
// synthesize a top-of-module `(require stdlib)`.
//
// stdlib.esk itself defines top-level helpers (__keyword-arg,
// __keyword-args-validate, __keyword-member? — the desugaring targets
// for keyword-formal parameters, see parser.cpp wrap_keyword_formal_body)
// that are NOT re-exported by any individual core.* submodule. Loading
// a core.* module directly (e.g. `(require core.list.search)`) only
// pulls in THAT module's own provided declarations — it does not pull
// in stdlib.esk's own top-level definitions. Previously the synthetic
// `(require stdlib)` insertion was gated on requires_stdlib(asts), so
// any file that explicitly required a dotted core.* module (without
// ALSO explicitly requiring "stdlib") skipped the synthetic require
// entirely, silently losing __keyword-arg/__keyword-args-validate (and
// any other stdlib.esk-local helper) for the rest of the compilation
// unit — surfacing as "Unknown function: __keyword-arg" only when a
// keyword-arg-formal function happened to be defined in the same file.
static bool requires_stdlib_module_explicitly(const std::vector<eshkol_ast_t>& asts)
{
    for (const auto& ast : asts) {
        if (ast.type == ESHKOL_OP && ast.operation.op == ESHKOL_REQUIRE_OP) {
            for (uint64_t i = 0; i < ast.operation.require_op.num_modules; i++) {
                const char* path = eshkol_stdlib_module_path(ast.operation.require_op.module_names[i]);
                if (path && std::string_view(path) == "stdlib.esk") {
                    return true;
                }
            }
        }
    }
    return false;
}

// Agent-FFI native-link discovery (#248 / transitive-load fix).
//
// When a program (transitively) needs an agent.* module, the AOT link step
// splices ESHKOL_HOST_AGENT_FFI_LINK_ARGS into the link command so symbols like
// qllm_http_get / eshkol_sqlite_* / qllm_process_* resolve in the produced
// binary; programs that don't touch agent.* don't pay the libcurl/sqlite/pcre2
// link cost.
//
// The requirement is discovered by walking the SAME canonical transitive source
// closure the compiler splices at build time — (load "path"), (import "path"),
// and (require module), nested, at any depth — via collectTransitiveSources().
// See transitiveClosureRequiresAgentFfi() (defined just below that walker).
// The single-traversal design closes the class of bug where a helper reached
// only through (load ...)/(import ...) — not a top-level (require agent.*) —
// silently dropped its agent-FFI link requirement, producing an executable with
// unresolved qllm_process_* / eshkol_sqlite_* symbols.

// Resolve a module name / path literal to a source file.
//
// Thin forwarder onto platform::resolve_module_source_path(), which is the
// single authority shared with the in-process JIT. The AOT lane and the JIT
// lane used to carry separate copies of the search order and disagreed about
// what a relative `(load "…")` means — see the header for the full contract.
static std::string resolve_module_path(const std::string& module_name, const std::string& base_dir)
{
    return eshkol::platform::resolve_module_source_path(module_name, base_dir);
}

// Is `module_name` an agent.* module whose native symbols actually live in
// the optional eshkol-agent-ffi archive (and its libcurl/sqlite3/pcre2/
// ncurses deps)? `agent.crypto` is a deliberate exception (2026-07,
// Noesis bug report #2): its four native symbols (eshkol_sha256/
// eshkol_hmac_sha256/eshkol_random_bytes/eshkol_random_hex) were moved to
// lib/core/crypto_primitives.c, part of the always-linked core eshkol-runtime
// archive, precisely so they no longer need this splice at all. If
// `(require agent.crypto)` still forced ESHKOL_HOST_AGENT_FFI_LINK_ARGS in
// (in particular the `-Wl,-force_load,libeshkol-agent-ffi.a` / whole-archive
// clause), a program that ONLY uses agent.crypto — directly or transitively
// via e.g. core.memory — would still race a concurrent rebuild of that much
// larger, more-frequently-rebuilt archive despite crypto no longer needing
// anything from it. Excluding it here closes that gap for real, rather than
// just moving where the race can happen.
static bool agent_module_needs_ffi_archive(const std::string& module_name)
{
    return module_name.rfind("agent.", 0) == 0 && module_name != "agent.crypto";
}

static bool agent_runtime_identifier_char(char c)
{
    const unsigned char u = static_cast<unsigned char>(c);
    return std::isalnum(u) || c == '-' || c == '_' || c == '!' || c == '?' ||
           c == '*' || c == '+' || c == '/' || c == '<' || c == '>' ||
           c == '=' || c == ':';
}

/* These language-level builtins are implemented by the production agent
 * archive even when no `(require agent.*)` form appears in the source.  AOT
 * must therefore splice the same immutable dependency closure as an agent
 * module.  The scan is deliberately conservative: a name in a comment or
 * string only adds harmless libraries; missing one would create an unresolved
 * or, worse, reduced runtime. */
static bool source_mentions_agent_runtime_builtin(const std::string& text)
{
    static const char* names[] = {
        "compression-available", "deflate", "inflate", "gzip", "gunzip",
        "yoga-node-create", "yoga-node-set!", "yoga-node-add-child!",
        "yoga-node-calculate!", "yoga-node-get-computed", "yoga-node-free!",
        "ts-parser-new", "ts-parser-free", "ts-parse", "ts-tree-free",
        "ts-node-type", "ts-node-text", "ts-node-children", "ts-query-new",
        "ts-query-matches", "ts-query-free", "ts-available", "ts-tree-root",
    };
    for (const char* name : names) {
        const size_t length = std::strlen(name);
        size_t pos = 0;
        while ((pos = text.find(name, pos)) != std::string::npos) {
            const bool left_ok = pos == 0 || !agent_runtime_identifier_char(text[pos - 1]);
            const size_t end = pos + length;
            const bool right_ok = end == text.size() || !agent_runtime_identifier_char(text[end]);
            if (left_ok && right_ok) return true;
            pos = end;
        }
    }
    return false;
}

// A path-style `(load "lib/agent/subprocess.esk")` / `(import "…")` does not
// carry the dotted `agent.subprocess` name that agent_module_needs_ffi_archive()
// matches. Recognise a resolved source PATH that lives in an `agent/` module
// directory (the archive's module home), excluding `agent/crypto.esk` whose
// native symbols now ship in the always-linked core runtime (see
// agent_module_needs_ffi_archive()). A false positive merely links a few extra
// libs; a false negative would leave qllm_process_* unresolved.
static bool agent_module_path_needs_ffi_archive(const std::string& resolved_path)
{
    std::error_code ec;
    std::filesystem::path p = std::filesystem::weakly_canonical(resolved_path, ec);
    if (p.empty()) p = std::filesystem::path(resolved_path);
    if (p.parent_path().filename() != "agent") return false;
    return p.stem() != "crypto";
}

// Per-file agent-FFI predicate (NON-recursive). The transitive recursion is
// owned by collectTransitiveSources(), which already walks the full
// load/import/require closure; this only answers "does THIS one file, on its
// own, pull the agent-FFI archive in?" — via a bare agent-runtime builtin, a
// `(require agent.*)` clause, or a path-style `(load "…/agent/…")`. It is
// invoked once per file in the collected closure by
// transitiveClosureRequiresAgentFfi(), so no per-file recursion (the old
// "third scanner") is needed. A false positive merely links a few extra libs;
// correctness is preserved.
static bool fileTextRequiresAgentFfi(const std::string& text,
                                     const std::string& path)
{
    if (text.empty()) return false;
    if (source_mentions_agent_runtime_builtin(text)) return true;
    std::string base_dir = std::filesystem::path(path).parent_path().string();
    if (base_dir.empty()) base_dir = ".";

    // Same source-pulling forms collectTransitiveSources() follows.
    static const char* kForms[] = {"(load", "(import", "(require"};
    for (const char* form : kForms) {
        const size_t form_len = std::strlen(form);
        size_t pos = 0;
        while ((pos = text.find(form, pos)) != std::string::npos) {
            pos += form_len;
            size_t close = text.find(')', pos);
            if (close == std::string::npos) break;
            std::string clause = text.substr(pos, close - pos);
            pos = close;
            // Tokenise the clause on whitespace; strip stray quote/paren chars.
            std::stringstream ts(clause);
            std::string tok;
            while (ts >> tok) {
                while (!tok.empty() && (tok.front() == '(' || tok.front() == '\'' ||
                                        tok.front() == '"'))
                    tok.erase(tok.begin());
                while (!tok.empty() && (tok.back() == ')' || tok.back() == '"'))
                    tok.pop_back();
                if (tok.empty()) continue;
                if (agent_module_needs_ffi_archive(tok)) return true;
                std::string mp = resolve_module_path(tok, base_dir);
                if (!mp.empty() && agent_module_path_needs_ffi_archive(mp))
                    return true;
            }
        }
    }
    return false;
}

// ESH-0183: recursively collect the content of every source file the compile
// will read, so the persistent run-cache key invalidates on ANY source edit —
// not merely an edit to the entry file.  Reachability follows the same three
// forms the compiler splices at build time: (load "path"), (import "path"),
// and (require module).  The scan is intentionally GENEROUS: over-collection
// only forfeits a cache hit (a re-compile), whereas under-collection would
// resurrect the stale-output bug.  Results are keyed by canonical path in a
// std::map so the eventual digest is order-independent.
static void collectTransitiveSources(
    const std::filesystem::path& path,
    const std::vector<char*>& include_paths,
    std::map<std::string, std::string>& out)
{
    std::error_code ec;
    std::string canon = std::filesystem::weakly_canonical(path, ec).string();
    if (canon.empty()) canon = path.string();
    if (!out.emplace(canon, std::string()).second) {
        return;  // already visited
    }

    std::string text = readFileBytes(path);
    out[canon] = text;  // record bytes (empty string keeps "seen" marker)
    if (text.empty()) return;

    std::string base_dir = path.parent_path().string();
    if (base_dir.empty()) base_dir = ".";

    static const char* kForms[] = {"(load", "(import", "(require"};
    for (const char* form : kForms) {
        const size_t flen = std::strlen(form);
        size_t pos = 0;
        while ((pos = text.find(form, pos)) != std::string::npos) {
            pos += flen;
            const size_t close = text.find(')', pos);
            if (close == std::string::npos) break;
            std::string clause = text.substr(pos, close - pos);
            pos = close;
            // Tokenise; strip stray quote/paren/quasiquote chars (mirrors the
            // require scan used by file_requires_agent_ffi).
            std::stringstream ts(clause);
            std::string tok;
            while (ts >> tok) {
                while (!tok.empty() && (tok.front() == '(' || tok.front() == '\'' ||
                                        tok.front() == '"'))
                    tok.erase(tok.begin());
                while (!tok.empty() && (tok.back() == ')' || tok.back() == '"'))
                    tok.pop_back();
                if (tok.empty()) continue;
                std::string mp = resolve_module_path(tok, base_dir);
                if (!mp.empty())
                    collectTransitiveSources(mp, include_paths, out);
            }
        }
    }
}

static std::string transitiveSourceDigest(
    const std::filesystem::path& entry_source,
    const std::vector<char*>& include_paths)
{
    std::map<std::string, std::string> sources;  // canonical path -> bytes
    collectTransitiveSources(entry_source, include_paths, sources);
    llvm::SHA256 hash;
    for (const auto& entry : sources) {
        hashUpdate(hash, "dep-path", entry.first);
        hashUpdate(hash, "dep-bytes", entry.second);
    }
    return sha256Hex(hash);
}

// Native-link requirement discovery, unified with source collection (#248 /
// transitive-load FFI fix). Walk the SAME canonical transitive source closure
// as compilation — collectTransitiveSources() already follows (load "path"),
// (import "path"), and (require module) at every depth — and report whether ANY
// file in that closure pulls in the agent-FFI archive. Because the one
// traversal produces both the source list (the map it fills) and the
// requirement (derived here from that same closure), a dependency reachable
// only through (load ...)/(import ...) can no longer be seen by the compiler
// yet missed by the linker-flag discovery. Over-collection only forfeits a few
// harmless link libraries; under-collection would leave qllm_process_* /
// eshkol_sqlite_* unresolved in the produced binary.
static bool transitiveClosureRequiresAgentFfi(
    const std::filesystem::path& entry_source,
    const std::vector<char*>& include_paths)
{
    std::map<std::string, std::string> sources;  // canonical path -> bytes
    collectTransitiveSources(entry_source, include_paths, sources);
    for (const auto& entry : sources) {
        if (fileTextRequiresAgentFfi(entry.second, entry.first)) return true;
    }
    return false;
}

// ESH-0215: collect the canonical path of the entry file plus every source
// file reachable from it via (load "…") / (import "…") / (require module),
// for --emit-depfile. This walks the SAME graph — through the same
// resolve_module_path search order (referring dir, -I include paths, cwd,
// lib dir, $ESHKOL_PATH) — as transitiveSourceDigest() (fix/aot-stale-output,
// ESH-0183) uses to invalidate the `-r` run-cache; the two exist for
// different consumers (a build-system depfile vs. a persistent-cache key) so
// only the path is retained here, not the file bytes. The scan is
// deliberately generous: over-collection only adds a harmless extra
// prerequisite, whereas under-collection would resurrect the stale-object
// bug (Noesis BUGS-2026-07-04 #3/#5).
static void collectTransitiveSourcePaths(
    const std::filesystem::path& path,
    const std::vector<char*>& include_paths,
    std::vector<std::string>& order,
    std::set<std::string>& seen)
{
    std::error_code ec;
    std::string canon = std::filesystem::weakly_canonical(path, ec).string();
    if (canon.empty()) canon = path.string();
    if (!seen.insert(canon).second) {
        return;  // already visited
    }
    order.push_back(canon);

    std::string text = readFileBytes(path);
    if (text.empty()) return;

    std::string base_dir = path.parent_path().string();
    if (base_dir.empty()) base_dir = ".";

    static const char* kForms[] = {"(load", "(import", "(require"};
    for (const char* form : kForms) {
        const size_t flen = std::strlen(form);
        size_t pos = 0;
        while ((pos = text.find(form, pos)) != std::string::npos) {
            pos += flen;
            const size_t close = text.find(')', pos);
            if (close == std::string::npos) break;
            std::string clause = text.substr(pos, close - pos);
            pos = close;
            // Tokenise; strip stray quote/paren/quasiquote chars (mirrors the
            // require scan used by file_requires_agent_ffi / transitiveSourceDigest).
            std::stringstream ts(clause);
            std::string tok;
            while (ts >> tok) {
                while (!tok.empty() && (tok.front() == '(' || tok.front() == '\'' ||
                                        tok.front() == '"'))
                    tok.erase(tok.begin());
                while (!tok.empty() && (tok.back() == ')' || tok.back() == '"'))
                    tok.pop_back();
                if (tok.empty()) continue;
                std::string mp = resolve_module_path(tok, base_dir);
                if (!mp.empty())
                    collectTransitiveSourcePaths(mp, include_paths, order, seen);
            }
        }
    }
}

// Escape a path for a Makefile-format depfile: Make treats a bare space as a
// prerequisite separator and '#' as a comment start, so both must be
// backslash-escaped; '$' begins a variable reference, so it is doubled.
static std::string escapeDepfilePath(const std::string& path) {
    std::string out;
    out.reserve(path.size());
    for (char c : path) {
        switch (c) {
        case ' ':
        case '#':
            out.push_back('\\');
            out.push_back(c);
            break;
        case '$':
            out.push_back('$');
            out.push_back('$');
            break;
        default:
            out.push_back(c);
        }
    }
    return out;
}

// ESH-0215: write a Makefile-format depfile (`target: prereq1 prereq2 …`,
// consumable via ninja's `DEPFILE` build-edge attribute or `make`'s
// `-include foo.d`) so a build system recompiles the emitted object when the
// entry source OR any file it transitively (load …)s / (import …)s /
// (require …)s changes. Without this, editing a (load …)ed dependency left
// the object's only tracked prerequisite (the entry file) unchanged, so
// ninja treated the object as up to date — the exact staleness Noesis
// BUGS-2026-07-04 items #3/#5 reported ("must rm the object and run ninja
// 2-3x, or silently ship a stale binary").
static bool writeDepfile(const std::string& depfile_path,
                         const std::string& target_path,
                         const std::string& entry_source,
                         const std::vector<char*>& include_paths) {
    std::vector<std::string> order;
    std::set<std::string> seen;
    collectTransitiveSourcePaths(entry_source, include_paths, order, seen);

    std::ofstream out(depfile_path, std::ios::binary | std::ios::trunc);
    if (!out.is_open()) {
        eshkol_error("Failed to write depfile: %s", depfile_path.c_str());
        return false;
    }

    // The left-hand target spelling is conventional (ninja documents that it
    // ignores the depfile's own target field and attaches the listed
    // prerequisites to the OUTPUT of the owning build edge instead), so the
    // caller-provided path is used verbatim rather than canonicalized.
    out << escapeDepfilePath(target_path) << ":";
    for (const auto& dep : order) {
        out << " \\\n  " << escapeDepfilePath(dep);
    }
    out << "\n";
    if (!out.good()) {
        eshkol_error("Failed to write depfile: %s", depfile_path.c_str());
        return false;
    }
    return true;
}

#include "symbol_visibility_helpers.h"

// Process require statements (new module system)
static void process_requires(std::vector<eshkol_ast_t>& asts, const std::string& base_dir, bool debug_mode)
{

    flatten_top_level_sequences(asts);

    // Note every library this unit is going to define but has not defined yet,
    // so an import that precedes its `define-library` can be reported as the
    // forward reference it is instead of as a missing file.
    eshkol::library_registry::planUnit(asts);

    std::vector<eshkol_ast_t> new_asts;
    std::vector<eshkol_ast_t> required_asts;

    for (auto& ast : asts) {
        if (ast.type == ESHKOL_OP && ast.operation.op == ESHKOL_REQUIRE_OP) {
            // Resolution order, step 1: libraries this compilation unit defines
            // itself (R7RS-small 5.6.1). Entries satisfied here are removed from
            // the node, so the loop below only ever sees modules that genuinely
            // have to come from the precompiled set or the search path. Their
            // prefix aliases land in `new_asts`, i.e. at the import's own
            // position, which is below the library body they name.
            resolve_unit_libraries_in_require(ast);

            // Process each required module
            for (uint64_t i = 0; i < ast.operation.require_op.num_modules; i++) {
                std::string module_name = ast.operation.require_op.module_names[i];

                // Eshkol OS Phase U3: enforce three-tier stdlib partition
                // admission before any module is resolved or loaded. Under
                // freestanding profiles, only freestanding-pure stdlib modules
                // and user modules are admitted; os-userspace-oalr and
                // hosted-os modules are rejected fail-closed.
                const auto partition =
                    eshkol::stdlib_partition::classify_stdlib_module(module_name);
                if (!eshkol::stdlib_partition::partition_allowed_for_profile(
                        partition, g_active_execution_profile)) {
                    const char* admission_hint =
                        (g_active_execution_profile ==
                         eshkol::profile::ExecutionProfile::EshkolOsUser)
                            ? "profile 'eshkol-os-user' admits 'freestanding-pure', 'os-userspace-oalr', and user modules"
                            : "freestanding profiles admit only 'freestanding-pure' and user modules";
                    eshkol_error(
                        "Module '%s' belongs to stdlib partition '%s', which is forbidden under execution profile '%s' (%s)",
                        module_name.c_str(),
                        eshkol::stdlib_partition::partition_name(partition),
                        eshkol::profile::get(g_active_execution_profile).name,
                        admission_hint);
                    g_module_load_failed = true;
                    continue;
                }

                // Check if this module is pre-compiled (e.g., from stdlib.o)
                bool is_precompiled = using_precompiled_stdlib &&
                                      eshkol_module_is_precompiled(module_name.c_str());

                if (is_precompiled) {
                    // For pre-compiled modules, we parse to get function declarations
                    // but strip the bodies. The actual code comes from the .o file.
                    std::string module_path = resolve_module_path(module_name, base_dir);
                    if (module_path.empty()) {
                        if (debug_mode) {
                            eshkol_info("Using precompiled module %s without source declarations",
                                        module_name.c_str());
                        }
                        continue;
                    }
                    recordStrictSourceIdentity(module_path);

                    if (debug_mode) {
                        eshkol_info("Module %s is pre-compiled - loading declarations from %s", module_name.c_str(), module_path.c_str());
                    }

                    // Load the module to get function declarations
                    std::vector<eshkol_ast_t> module_asts;
                    load_file_asts(module_path, module_asts, debug_mode);

                    if (module_asts.empty()) {
                        continue;
                    }

                    // These name pointers originate in declarations belonging
                    // to the identity-validated precompiled stdlib closure.
                    // Only the closed scalar-primitive allowlist may use this
                    // provenance to avoid a false UNKNOWN effect summary.
                    recordVerifiedStdlibScalarPrimitives(module_asts);

                    // Collect module exports BEFORE processing requires (process_requires may modify ASTs)
                    std::set<std::string> module_exports = collect_module_exports(module_asts);
                    // A precompiled object can execute a body different from
                    // the parsed declarations, so source identity cannot
                    // authenticate its runtime effects.
                    recordOpaqueResourceModule(module_name);
                    std::set<std::string> module_defined_symbols = collect_defined_symbols(module_asts);
                    std::set<std::string> r7rs_alias_sources =
                        module_exports.empty() ? module_defined_symbols : module_exports;
                    // Register the importable surface for later duplicate import sets.
                    g_symbol_table.registerModuleExports(module_name, r7rs_alias_sources);
                    if (debug_mode) {
                        std::string exp_str;
                        for (const auto& e : module_exports) {
                            if (!exp_str.empty()) exp_str += ", ";
                            exp_str += e;
                        }
                        eshkol_debug("Module provides: %s (count=%zu)", exp_str.c_str(), module_exports.size());
                    }

                    // Recursively process requires in the module (they're also pre-compiled)
                    std::string module_dir = std::filesystem::path(module_path).parent_path().string();
                    process_requires(module_asts, module_dir, debug_mode);

                    // Extract function/variable definitions for external linkage
                    // After process_requires, module_asts contains:
                    //   - ASTs from sub-required modules (already marked external)
                    //   - This module's ASTs (need to check against module_exports)
                    // The actual code/data will come from stdlib.o at link time
                    for (auto& module_ast : module_asts) {
                        if (module_ast.type == ESHKOL_OP &&
                            module_ast.operation.op == ESHKOL_DEFINE_OP) {
                            const char* sym_name = module_ast.operation.define_op.name;
                            if (!sym_name) continue;

                            // Only export if symbol is public (in provides list) OR already external
                            // Already-external symbols come from sub-required modules
                            // Private symbols have been/will be renamed with module prefix
                            bool already_external = module_ast.operation.define_op.is_external;
                            bool is_public = already_external || module_exports.empty() || module_exports.count(sym_name) > 0;
                            if (debug_mode) {
                                eshkol_debug("  Check symbol %s: exports_empty=%d, in_exports=%d, is_public=%d",
                                            sym_name, (int)module_exports.empty(),
                                            (int)(module_exports.count(sym_name) > 0), (int)is_public);
                            }
                            if (!is_public) {
                                if (debug_mode) {
                                    eshkol_debug("  Skipping private symbol: %s", sym_name);
                                }
                                continue;
                            }

                            if (module_ast.operation.define_op.is_function) {
                                // Mark as external function (body will come from .o file)
                                module_ast.operation.define_op.is_external = 1;
                                required_asts.push_back(module_ast);
                                if (debug_mode) {
                                    eshkol_info("  External function: %s", sym_name);
                                }
                            } else {
                                // Export PUBLIC variable as external
                                // Only public variables (in provides) need external declarations
                                module_ast.operation.define_op.is_external = 1;
                                required_asts.push_back(module_ast);
                                if (debug_mode) {
                                    eshkol_info("  External variable: %s", sym_name);
                                }
                            }
                        }
                    }
                    register_r7rs_import_bindings(ast, i, r7rs_alias_sources);
                    continue;
                }

                std::string module_path = resolve_module_path(module_name, base_dir);

                if (module_path.empty()) {
                    uint32_t defined_at = 0;
                    if (eshkol::library_registry::plannedLater(module_name, &defined_at)) {
                        // The library exists in this unit but below the import.
                        // R7RS-small 5.6.1 defines a library by its
                        // `define-library` form, so nothing is defined until
                        // that form has been read: importing it earlier is a
                        // forward reference, not a search-path problem.
                        eshkol_error("Module '%s' not found: its define-library form is at "
                                     "line %u, below this import", module_name.c_str(),
                                     defined_at);
                        eshkol_error("  A library must be defined before it is imported "
                                     "(R7RS-small 5.6.1); move the define-library above "
                                     "the import, or put the library in its own file.");
                        g_module_load_failed = true;
                        continue;
                    }
                    eshkol_error("Module '%s' not found", module_name.c_str());
                    eshkol_error("  Referring directory: %s", base_dir.c_str());
                    // ESH-0361: record the unresolved dependency so the driver can
                    // refuse to emit a program that silently dropped it. Keep the
                    // `continue` so every missing module is listed, not just the
                    // first.
                    g_module_load_failed = true;
                    continue;
                }
                recordStrictSourceIdentity(module_path);

                if (debug_mode) {
                    eshkol_info("Requiring module '%s' from: %s", module_name.c_str(), module_path.c_str());
                }

                // Normalize path for cycle detection
                std::string norm_path = std::filesystem::canonical(module_path).string();

                // Circular dependency detection: if this module is currently being loaded
                // higher up the call stack AND hasn't been fully loaded yet, we have a cycle.
                // If it's already in imported_files, it's fully loaded — not a cycle.
                if (g_loading_modules.count(norm_path) && !imported_files.count(norm_path)) {
                    eshkol_error("Circular dependency detected: module '%s' requires itself (directly or indirectly)",
                                module_name.c_str());
                    continue;
                }
                g_loading_modules.insert(norm_path);

                // Load the module file
                std::vector<eshkol_ast_t> module_asts;
                load_file_asts(module_path, module_asts, debug_mode);

                // Skip if module was already loaded (detected by load_file_asts)
                if (module_asts.empty()) {
                    register_r7rs_import_bindings(
                        ast, i, g_symbol_table.exportsFor(module_name));
                    g_loading_modules.erase(norm_path);
                    continue;
                }

                // Collect exports from this module BEFORE processing sub-modules
                std::set<std::string> exports = collect_module_exports(module_asts);
                if (const sr::ModuleContract* resource_contract =
                        recordResourceModuleIdentity(module_name, module_path, exports))
                    recordTrustedResourceDefinitions(module_asts, *resource_contract);
                std::set<std::string> defined_symbols = collect_defined_symbols(module_asts);
                const bool inline_load = ast.operation.require_op.is_load;
                std::set<std::string> r7rs_alias_sources =
                    inline_load ? defined_symbols
                                : (exports.empty() ? defined_symbols : exports);

                // Register the importable surface for later duplicate import sets.
                g_symbol_table.registerModuleExports(module_name, r7rs_alias_sources);

                if (debug_mode && !exports.empty()) {
                    std::string exp_str;
                    for (const auto& e : exports) {
                        if (!exp_str.empty()) exp_str += ", ";
                        exp_str += e;
                    }
                    eshkol_info("Module '%s' exports: [%s]", module_name.c_str(), exp_str.c_str());
                }

                // Establish the documented module boundary before recursively
                // loading dependencies. The module's own references are then
                // rewritten while they are still separate from dependency ASTs.
                if (!inline_load && !exports.empty()) {
                    eshkol::rename_private_symbols(module_asts, module_name,
                                                   exports);
                }

                // Recursively process requires in the loaded module
                std::string module_dir = std::filesystem::path(module_path).parent_path().string();
                process_requires(module_asts, module_dir, debug_mode);

                // Also process legacy imports
                process_imports(module_asts, module_dir, debug_mode);

                // Add module ASTs
                for (auto& module_ast : module_asts) {
                    required_asts.push_back(module_ast);
                }
                register_r7rs_import_bindings(ast, i, r7rs_alias_sources);

                // Remove from loading stack (module fully processed)
                g_loading_modules.erase(norm_path);
            }
            // Don't add the require statement itself to new_asts
        } else if (ast.type == ESHKOL_OP && ast.operation.op == ESHKOL_PROVIDE_OP) {
            // A lowered `define-library` ends in a marker provide carrying the
            // library's name: reaching it here is what establishes the library
            // for every import processed after this point. A plain
            // `(provide ...)` carries no name and registers nothing.
            eshkol::library_registry::define(ast);

            // For now, we just skip provide statements
            // Full symbol visibility will be implemented later
            if (debug_mode) {
                std::string exports;
                for (uint64_t i = 0; i < ast.operation.provide_op.num_exports; i++) {
                    if (i > 0) exports += ", ";
                    exports += ast.operation.provide_op.export_names[i];
                }
                eshkol_debug("Module provides: %s", exports.c_str());
            }
            // Don't add provide to final ASTs
        } else {
            update_ast_references(&ast, g_import_bindings);
            new_asts.push_back(ast);
        }
    }

    // Prepend required modules before the current file's ASTs
    asts.clear();
    for (auto& ast : required_asts) {
        asts.push_back(ast);
    }
    g_module_ast_prefix_count = required_asts.size();
    for (auto& ast : new_asts) {
        asts.push_back(ast);
    }
}

/* `(command-line)` reads these globals from libeshkol-static.
 * They default to zero/null (weak linkage in arena_memory.cpp) since
 * the runtime supports being embedded with no real main. eshkol-run
 * is a real main, so we publish argc/argv here at startup so user
 * scripts under `-e`, `-r`, or compile-and-link see the actual
 * command line instead of an empty list. The full argv is published
 * (including argv[0] = the eshkol-run binary path); user-script args
 * begin at argv[optind+1] after argument parsing. */
extern "C" {
    extern int32_t __eshkol_argc;
    extern char**  __eshkol_argv;
}

/* LeakSanitizer policy for eshkol-run.
 *
 * eshkol-run is a one-shot batch compiler: parse → typecheck → codegen
 * → emit object → exit. AST node arrays (every `new eshkol_ast_t[N]` in
 * lib/frontend/parser.cpp) are owned by the AST tree and intentionally
 * never freed — process exit reaps them, the convention clang, rustc and
 * gcc use for their internal IRs. AST *string payloads* are different:
 * they have one owner, the rooted arena in inc/eshkol/frontend/ast_strings.h
 * (ADR-0021), which main() tears down on return, so none of them is a leak
 * or needs a suppression.
 *
 * This hook USED TO return "exitcode=0", which made LeakSanitizer print
 * exit-time leaks without failing on them. The intent was to keep the
 * known AST retention above from turning the ASan lane red. The effect
 * was that NO leak could ever turn it red: measured on this branch, a
 * hello-world `eshkol-run hello.esk -o hello` reported 248 387 bytes
 * leaked in 28 748 allocations and still exited 0. Arming detect_leaks=1
 * in CI (ADR-0010 gap A12) did not change that by itself — the detector
 * ran, printed, and was overruled here, inside the binary, where no CI
 * configuration could see it. A gate that cannot fail is not a gate.
 *
 * exitcode is therefore no longer overridden: a leak now fails the
 * process, and the known-acceptable retention is named site-by-site,
 * with a reason per entry, in .icc/lsan-suppressions.txt. Adding a new
 * unfreed allocation outside those named sites now turns the lane red,
 * which is the whole purpose of running the detector.
 *
 * report_objects is likewise no longer forced on: it expanded a single
 * hello-world report from ~2 800 lines to 148 231, which is what a CI
 * log has to carry before anyone can read the one stack that matters.
 *
 * The remaining suppression entries retire when the AST gains a proper
 * destructor (epic #182 / the arena-backed AST refactor). */
/* clang exposes __has_feature; gcc does not (and using it as
 * `defined(__has_feature)` works on clang but mis-parses on gcc).
 * Detect each compiler's sanitizer macro independently. */
#ifndef ESHKOL_HAS_ASAN
# if defined(__SANITIZE_ADDRESS__)
#  define ESHKOL_HAS_ASAN 1
# elif defined(__clang__)
#  if defined(__has_feature)
#   if __has_feature(address_sanitizer) || __has_feature(leak_sanitizer)
#    define ESHKOL_HAS_ASAN 1
#   endif
#  endif
# endif
#endif

#ifdef ESHKOL_HAS_ASAN
/**
 * LeakSanitizer options hook, picked up automatically by the LSan runtime.
 *
 * Quiets suppression-list echoing only. It deliberately does NOT set
 * `exitcode` (a leak must fail the process) and does NOT set
 * `report_objects` (the per-object address dump is unreadable in CI logs);
 * see the block comment above for the measurements behind both. Anything
 * set here is still overridable by LSAN_OPTIONS in the environment.
 */
extern "C" const char* __lsan_default_options(void) {
    return "print_suppressions=0";
}
#endif

/* ---------------------------------------------------------------------------
 * Driver-lifetime string storage.
 *
 * `compiled_files` and `output` hold `char*` of MIXED ownership: some entries
 * are `argv[]`/`optarg` slices the driver must not free, others were
 * `strdup()`ed here. That mix is why nothing ever freed them — you cannot free
 * a vector half of whose elements belong to the C runtime — so every
 * driver-synthesised path string leaked, unreachable, for the process lifetime.
 *
 * These strings genuinely ARE needed until the driver exits (they name the
 * objects handed to the linker at the very end of main). The fix is therefore
 * not to free them earlier but to give them a real owner: a function-local
 * static deque. `std::deque` is required rather than `std::vector` because
 * push_back on a vector may reallocate and move its elements, and a short
 * std::string keeps its bytes INSIDE the string object (SSO) — so a vector
 * regrow would dangle every `c_str()` already handed out. deque::push_back
 * never invalidates references to existing elements.
 *
 * The store is reachable from a static root, so this retention is visible to
 * LeakSanitizer as live memory rather than as a leak. That is the point: the
 * memory is intentionally process-lifetime, and it should be *rooted*, not
 * *suppressed*. No suppression entry is needed for any of these sites.
 * ------------------------------------------------------------------------- */
static const char* intern_driver_string(const std::string& s) {
    static std::deque<std::string> storage;
    storage.push_back(s);
    return storage.back().c_str();
}

/* Same idea for the one `char**` the driver synthesises: the implicit
 * `(require stdlib)` AST node needs a stable array-of-one module name. */
static char** intern_driver_module_name_array(const std::string& name) {
    static std::deque<std::vector<char*>> storage;
    // The element is an AST string payload, so its text comes from the AST
    // string owner like every other name on a node; only the array is here.
    storage.push_back({eshkol_ast_string_copy(name)});
    return storage.back().data();
}

// Whether a native artifact is linked in a staging directory and renamed onto
// its output. A Windows debug build is linked in place: its debug database is
// named and located from the link's own output path.
static bool native_output_uses_staging(bool debug_info) {
#ifdef _WIN32
    return !debug_info;
#else
    (void)debug_info;
    return true;
#endif
}

// Own only the files this driver creates for a native build: the scratch
// object it compiles before the link and the staging directory the linker
// writes into. Entries in compiled_files may be caller-owned object files.
// Naming, liveness and reclaim rules live in driver_output_ownership.h.
struct OwnedLinkTemporaryObjects {
    std::vector<std::string> paths;
    eshkol::driver::OutputClaim claim;
    eshkol::driver::StagedOutput staged;

    // False once a build is known to have no claim and no staging: the output
    // is a device or other non-regular file, written in place.
    bool owns_output = true;

    // How long a compile waits for another live compile of the same output.
    // ESHKOL_OUTPUT_CLAIM_WAIT_SECONDS overrides the bound; 0 does not wait.
    static unsigned claim_wait_seconds() {
        if (const char* text = std::getenv("ESHKOL_OUTPUT_CLAIM_WAIT_SECONDS")) {
            char* end = nullptr;
            const unsigned long value = std::strtoul(text, &end, 10);
            if (end != text && *end == '\0' && value <= 86400ul) {
                return static_cast<unsigned>(value);
            }
        }
        return 30;
    }

    // Take ownership of @p output for this build and clear what a driver that
    // no longer exists left beside it. Another live compile of the same output
    // is waited for, up to the bound; answers false, with the reason logged,
    // when it still owns the output after that.
    bool claim_output(const std::string& output) {
        using Result = eshkol::driver::OutputClaim::Result;
        if (!eshkol::driver::output_admits_ownership(output)) {
            owns_output = false;
            return true;
        }
        const auto deadline = std::chrono::steady_clock::now() +
                              std::chrono::seconds(claim_wait_seconds());
        Result result = claim.acquire(output);
        bool announced = false;
        while ((result == Result::HeldElsewhere || result == Result::TryAgain) &&
               std::chrono::steady_clock::now() < deadline) {
            if (!announced && result == Result::HeldElsewhere) {
                eshkol_info("Waiting for another compile that is producing %s", output.c_str());
                announced = true;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            result = claim.acquire(output);
        }
        if (result == Result::HeldElsewhere) {
            eshkol_error("Another compile is producing %s; it owns that output until it finishes",
                         output.c_str());
            return false;
        }
        if (result == Result::TryAgain) {
            eshkol_error("Cannot claim output %s: the system had no file lock to give within the wait",
                         output.c_str());
            return false;
        }
        if (result == Result::NotSupported) {
            // Staging and the single rename still apply: the artifact is whole.
            eshkol_info("No file lock is available beside %s; compiling without an output claim",
                        output.c_str());
            eshkol::driver::reclaim_abandoned(output);
            return true;
        }
        if (result == Result::Unavailable) {
            eshkol_error("Cannot claim output %s: its directory does not admit a new file",
                         output.c_str());
            return false;
        }
        eshkol::driver::reclaim_abandoned(output);
        return true;
    }

    // Create this process's scratch object for @p output. Answers its path,
    // or an empty string when the directory does not admit a new file.
    std::string reserve_for(const std::string& output) {
        const std::filesystem::path out(output);
        for (int attempt = 0; attempt < 16; ++attempt) {
            std::filesystem::path candidate = out;
            candidate.replace_filename(eshkol::driver::scratch_object_name(
                out.filename().string(), eshkol::driver::current_process_id(),
                eshkol::driver::detail::next_sequence()));
            const std::string path = candidate.generic_string();
            // Exclusive creation: an existing file of this name is not ours.
            FILE* file = std::fopen(path.c_str(), "wbx");
            if (file) {
                paths.push_back(path);
                std::fclose(file);
                return path;
            }
            if (errno != EEXIST) break;
        }
        return {};
    }

    // Where the linker should write so that @p output appears in one step.
    // Answers @p output itself when staging is not used for this build.
    std::string stage_for(const std::string& output, bool use_staging) {
        if (!use_staging || !owns_output) return output;
        staged = eshkol::driver::stage_output(output);
        if (!staged.valid()) return {};
        paths.push_back(staged.directory.generic_string());
        return staged.artifact.generic_string();
    }

    // Move the staged artifact onto its output. True when nothing was staged.
    bool publish() {
        if (!staged.valid()) return true;
        const bool ok = eshkol::driver::publish_staged_output(staged);
        staged = {};
        return ok;
    }

    // Remove the scratch files. The claim stays until the driver is done with
    // the output; the destructor gives it up on every return path.
    void cleanup() {
        for (const auto& path : paths) {
            std::error_code ec;
            std::filesystem::remove_all(path, ec);
        }
        paths.clear();
        staged = {};
    }

    ~OwnedLinkTemporaryObjects() { cleanup(); }
};

