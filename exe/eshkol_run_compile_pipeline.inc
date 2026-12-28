    if (optind == argc) print_help(1);

    // Initialize runtime system (signal handlers, shutdown hooks)
    if (eshkol_runtime_init() != 0) {
        eshkol_error("Failed to initialize runtime system");
        return 1;
    }

    // Initialize resource limits from environment variables
    // Supported: ESHKOL_MAX_HEAP, ESHKOL_TIMEOUT_MS, ESHKOL_MAX_STACK, etc.
    eshkol_init_limits_from_env();

    // Helper function to check string suffix (C++17 compatible)
    auto ends_with = [](const std::string& str, const std::string& suffix) {
        if (suffix.size() > str.size()) return false;
        return str.compare(str.size() - suffix.size(), suffix.size(), suffix) == 0;
    };

    for (; optind < argc; ++optind) {
        std::string tmp = (const char*) argv[optind];
        if (ends_with(tmp, ".esk"))
            source_files.push_back(argv[optind]);
        else if (ends_with(tmp, ".o"))
            compiled_files.push_back(argv[optind]);
    }

    if (strict_resources && !compiled_files.empty()) {
        eshkol_error("Strict resource error: opaque .o inputs cannot be certified by --strict-resources");
        eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_ERROR);
        return 1;
    }

    if (vm_only_profile) {
        if (source_files.empty()) {
            eshkol_error("VM profile requires an input .esk source file");
            eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_ERROR);
            return 1;
        }
        if (source_files.size() != 1 || !compiled_files.empty()) {
            eshkol_error("VM profiles currently support exactly one .esk source file and no .o inputs");
            eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_ERROR);
            return 1;
        }

        std::ifstream eskb_src(source_files[0]);
        if (!eskb_src.is_open()) {
            eshkol_error("Failed to open file: %s", source_files[0]);
            eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_ERROR);
            return 1;
        }

        std::string eskb_source((std::istreambuf_iterator<char>(eskb_src)),
                                std::istreambuf_iterator<char>());
        int eskb_result = embedded_vm_profile
                              ? eshkol_emit_eskb_embedded_with_source_path(
                                  eskb_source.c_str(), eskb_output_path, source_files[0])
                              : eshkol_emit_eskb_with_source_path(
                                  eskb_source.c_str(), eskb_output_path, source_files[0]);
        if (eskb_result != 0) {
            eshkol_error("ESKB emission failed for profile %s",
                         profile_name ? profile_name : "hosted-vm");
            eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_ERROR);
            return 1;
        }

        const bool require_vm_admission =
            !required_vm_entries.empty() || !required_zero_arg_vm_entries.empty();
        if (require_vm_admission) {
            std::ifstream emitted_eskb(eskb_output_path, std::ios::binary);
            if (!emitted_eskb.is_open()) {
                eshkol_error("Failed to open emitted ESKB for admission: %s",
                             eskb_output_path);
                std::error_code remove_ec;
                std::filesystem::remove(eskb_output_path, remove_ec);
                eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_ERROR);
                return 1;
            }

            std::vector<uint8_t> emitted_bytes(
                (std::istreambuf_iterator<char>(emitted_eskb)),
                std::istreambuf_iterator<char>());
            if (emitted_bytes.empty()) {
                eshkol_error("ESKB admission failed: emitted bytecode is empty");
                std::error_code remove_ec;
                std::filesystem::remove(eskb_output_path, remove_ec);
                eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_ERROR);
                return 1;
            }

            EshkolVmLoadOptions admission_options;
            if (eshkol_vm_default_load_options(&admission_options) != 0) {
                eshkol_error("ESKB admission failed: could not initialize VM load options");
                std::error_code remove_ec;
                std::filesystem::remove(eskb_output_path, remove_ec);
                eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_ERROR);
                return 1;
            }
            if (embedded_vm_profile) {
                admission_options.native_policy = ESHKOL_VM_NATIVE_POLICY_HOST_ONLY;
                admission_options.reject_string_constants = 1;
                admission_options.reject_desktop_native_calls = 1;
            }

            std::vector<EshkolVmFunctionRequirement> required_zero_arg_entries;
            required_zero_arg_entries.reserve(required_zero_arg_vm_entries.size());
            for (const std::string& entry : required_zero_arg_vm_entries) {
                EshkolVmFunctionRequirement requirement;
                requirement.name = entry.c_str();
                requirement.n_params = 0;
                requirement.max_locals = -1;
                requirement.max_code_len = -1;
                requirement.require_no_upvalues = 1;
                required_zero_arg_entries.push_back(requirement);
            }
            if (!required_zero_arg_entries.empty()) {
                admission_options.required_function_metadata =
                    required_zero_arg_entries.data();
                admission_options.required_function_metadata_count =
                    static_cast<int>(required_zero_arg_entries.size());
            }

            EshkolVmHandle* admission_vm =
                eshkol_vm_load_chunk_with_options(emitted_bytes.data(),
                                                  emitted_bytes.size(),
                                                  &admission_options);
            if (!admission_vm) {
                eshkol_error("ESKB admission failed for profile %s",
                             profile_name ? profile_name : "hosted-vm");
                std::error_code remove_ec;
                std::filesystem::remove(eskb_output_path, remove_ec);
                eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_ERROR);
                return 1;
            }

            for (const std::string& entry : required_vm_entries) {
                if (eshkol_vm_has_function(admission_vm, entry.c_str()) != 1) {
                    eshkol_error("ESKB admission failed: missing required VM entry '%s'",
                                 entry.c_str());
                    eshkol_vm_destroy(admission_vm);
                    std::error_code remove_ec;
                    std::filesystem::remove(eskb_output_path, remove_ec);
                    eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_ERROR);
                    return 1;
                }
            }
            eshkol_vm_destroy(admission_vm);
        }

        printf("[ESKB] Emitted bytecode to %s\n", eskb_output_path);
        eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_NONE);
        return 0;
    }

    // First pass: Load source files to check for stdlib requirements
    // (We'll process requires after potentially adding stdlib.o)
    //
    // ESH-0361: verify every entry source exists and is readable BEFORE loading
    // or compiling anything. load_file_asts() only prints "File not found" and
    // returns void, so the AOT path then compiled the resulting EMPTY program to
    // a ~5MB stdlib-only binary and exited 0 — shipping an executable that never
    // contained the user program (the most harmful masked-failure cell). A
    // missing/unreadable entry file is fatal here and nothing is written,
    // symmetric with the -r path's top-level existence check. Found by the P8
    // escape-closure fault-injection matrix.
    if (strict_resources) {
        g_strict_source_identities.clear();
        g_strict_source_identity_conflict = false;
        g_capture_strict_source_identity = true;
    }
    for (const auto &source_file : source_files) {
        if (!std::filesystem::exists(source_file)) {
            eshkol_error("File not found: %s", source_file);
            eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_ERROR);
            return 1;
        }
        std::ifstream probe(source_file);
        if (!probe.is_open()) {
            eshkol_error("Failed to open file: %s", source_file);
            eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_ERROR);
            return 1;
        }
    }
    const auto parse_start = timing::Clock::now();
    eshkol_reset_parse_errors();
    eshkol::macro_reset_errors();
    for (const auto &source_file : source_files) {
        load_file_asts(source_file, asts, debug_mode);
    }
    const auto parsed = timing::Clock::now();
    timing::report("parse", parse_start, parsed);
    if (g_source_parse_failed || eshkol_parse_had_error() || eshkol::macro_had_error()) {
        eshkol_error("Source parsing or macro expansion failed; refusing to compile a truncated program");
        eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_ERROR);
        return 1;
    }

    if (strict_resources) {
        std::string changed_source;
        if (!strictSourceIdentitiesUnchanged(&changed_source)) {
            eshkol_error("A source module changed during strict resource compilation; refusing to compile: %s",
                         changed_source.c_str());
            eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_ERROR);
            return 1;
        }
    }

    // Bug Y (Noesis 2026-04-30): stdlib auto-loading was previously
    // gated on `(require stdlib)` appearing in the source.  JIT mode
    // (`eshkol-run -r`) auto-loads stdlib regardless — the REPL JIT
    // discovers symbols from `stdlib.bc` at startup — so the same
    // file would print correct output under JIT and fail with
    // "Unknown function: length / reverse / append / assoc / filter
    // / for-each / …" under AOT.  Anyone running plain
    // `eshkol-run foo.esk` was getting the worst-of-both-worlds
    // surprise: JIT-flavoured semantics in the docs, AOT-flavoured
    // brittleness on the command line.
    //
    // Restore the documented behaviour: `--no-stdlib` opts OUT of
    // auto-load; the default IS auto-load.  `(require stdlib)`
    // remains valid (and idempotent — has_stdlib check below).
    //
    // ESH-0220: this gate MUST use requires_stdlib_module_explicitly(),
    // not requires_stdlib(). The latter also matches any dotted
    // `(require core.*)`, which meant a file that required a core.*
    // submodule directly (without ALSO explicitly requiring "stdlib")
    // never got the synthetic `(require stdlib)` below — silently
    // losing stdlib.esk's own top-level definitions (__keyword-arg,
    // __keyword-args-validate, __keyword-member?, …) for the rest of
    // the compilation unit. See requires_stdlib_module_explicitly()'s
    // doc comment for the full story.
    bool need_stdlib = !no_stdlib && (!shared_lib);
    if (need_stdlib && !source_files.empty() && !requires_stdlib_module_explicitly(asts)) {
        // The source didn't `(require stdlib)` explicitly, but the
        // user expects stdlib to be available.  Synthesize a top-of-
        // module require so process_requires() handles it
        // identically to a user-written `(require stdlib)`.
        eshkol_ast_t req_ast = {};
        req_ast.type = ESHKOL_OP;
        req_ast.operation.op = ESHKOL_REQUIRE_OP;
        req_ast.operation.require_op.num_modules = 1;
        req_ast.operation.require_op.module_names =
            intern_driver_module_name_array("stdlib");
        req_ast.operation.require_op.import_prefixes = nullptr;
        req_ast.operation.require_op.import_except_names = nullptr;
        req_ast.operation.require_op.num_import_except_names = nullptr;
        req_ast.operation.require_op.import_only_names = nullptr;
        req_ast.operation.require_op.num_import_only_names = nullptr;
        req_ast.operation.require_op.import_rename_from = nullptr;
        req_ast.operation.require_op.import_rename_to = nullptr;
        req_ast.operation.require_op.num_import_renames = nullptr;
        req_ast.line = 0;
        req_ast.column = 0;
        asts.insert(asts.begin(), req_ast);
    }

    // Auto-link stdlib.o if the source requires stdlib (or we are linking
    // precompiled object files into an executable without --no-stdlib) and
    // we're not in library mode.
    //
    // WASM: never auto-link the native stdlib.o. It is a wasm-incompatible
    // native object, and treating it as "pre-compiled" turns every stdlib
    // function into an `env.*` import that no JS glue can satisfy — the module
    // then fails to instantiate the moment the program actually uses a stdlib
    // function. For wasm we instead inline the stdlib source (below) and let
    // the wasm dead-strip (internalize + globalDCE in the emit path) drop
    // whatever the program does not reach, yielding a small self-contained module.
    const bool object_link_needs_stdlib =
        source_files.empty() && !compiled_files.empty() && !no_stdlib && !compile_only;
    if (!shared_lib && !wasm_output && (requires_stdlib(asts) || object_link_needs_stdlib)) {
        // Check if stdlib.o is already in compiled_files
        bool has_stdlib = false;
        for (const auto& obj_file : compiled_files) {
            std::string filename = std::filesystem::path(obj_file).filename().string();
            if (filename == "stdlib.o" || filename == "libstdlib.o") {
                has_stdlib = true;
                break;
            }
        }

        if (!has_stdlib) {
            // Try to find stdlib.o automatically
            auto stdlib_path = find_stdlib_object(lib_paths);
            if (!stdlib_path) {
                std::cerr << llvm::toString(stdlib_path.takeError()) << std::endl;
                eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_ERROR);
                return 1;
            }
            if (!stdlib_path->empty()) {
                eshkol_info("Auto-linking pre-compiled stdlib: %s",
                            stdlib_path->c_str());
                compiled_files.push_back(
                    const_cast<char*>(intern_driver_string(*stdlib_path)));
            }
        }
    }

    // Explicitly named stdlib objects bypass automatic artifact resolution, so
    // validate them at the same admission boundary before any output is emitted.
    for (const auto& obj_file : compiled_files) {
        const std::string filename = std::filesystem::path(obj_file).filename().string();
        if (filename != "stdlib.o" && filename != "libstdlib.o") continue;
        if (llvm::Error error = validate_stdlib_object_file(obj_file)) {
            std::cerr << llvm::toString(std::move(error)) << std::endl;
            eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_ERROR);
            return 1;
        }
    }

    // Detect pre-compiled libraries and discover ALL their sub-modules.
    // Every module recursively required by a pre-compiled library is also pre-compiled.
    // Skipped for wasm: see the auto-link comment above — wasm inlines stdlib
    // from source and dead-strips it rather than importing a native .o.
    for (const auto& obj_file : compiled_files) {
        if (wasm_output) break;
        std::string filename = std::filesystem::path(obj_file).filename().string();
        if (filename == "stdlib.o" || filename == "libstdlib.o") {
            eshkol_info("Detected pre-compiled stdlib: %s", obj_file);
            using_precompiled_stdlib = true;
            // Tell codegen that stdlib is being used (for homoiconic display support)
            eshkol_set_uses_stdlib(1);
        }
        // Future: detect other pre-compiled libraries by naming convention
    }

    // Second pass: Process require statements now that we know about precompiled modules
    // #248 / transitive-load FFI fix: decide whether the produced binary needs
    // the agent-FFI archive by walking the SAME transitive source closure the
    // compiler splices — (load "path"), (import "path"), (require module),
    // nested at any depth — rather than inspecting only the post-parse top-level
    // ASTs. Driving detection from the source files (not `asts`) is what lets a
    // helper reached solely through (load ...)/(import ...) still propagate its
    // qllm_process_* / eshkol_sqlite_* link requirement. This runs BEFORE
    // process_requires() inlines the module ASTs, but the walk reads the source
    // files directly so it is independent of that expansion state.
    bool needs_agent_ffi = false;
    for (const auto& source_file : source_files) {
        if (transitiveClosureRequiresAgentFfi(source_file, include_paths)) {
            needs_agent_ffi = true;
            break;
        }
    }

    for (const auto &source_file : source_files) {
        std::filesystem::path source_path(source_file);
        std::string base_dir = source_path.parent_path().string();
        if (base_dir.empty()) base_dir = ".";

        // Process require statements (new module system)
        process_requires(asts, base_dir, debug_mode);

        // Process imports in the loaded ASTs (legacy)
        process_imports(asts, base_dir, debug_mode);
    }

    // ESH-0361: a required module that did not resolve is a hard dependency
    // failure — refuse to emit a program that silently dropped it (process_requires
    // already named every missing module). Fatal BEFORE any codegen, so no binary
    // is written; symmetric with the missing-source and parse-error gates above.
    if (g_module_load_failed || g_source_parse_failed || eshkol_parse_had_error() || eshkol::macro_had_error()) {
        eshkol_error("Unresolved module dependency or parse/macro failure in required module; refusing to compile an incomplete program");
        eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_ERROR);
        return 1;
    }

    // Handle AST dumping if requested
    if (dump_ast && !source_files.empty()) {
        std::string ast_filename;
        if (output) {
            ast_filename = std::string(output) + ".ast";
        } else {
            std::string first_source = source_files[0];
            size_t last_slash = first_source.find_last_of("/\\");
            size_t last_dot = first_source.find_last_of('.');
            std::string base_name;
            if (last_slash != std::string::npos) {
                if (last_dot != std::string::npos && last_dot > last_slash) {
                    base_name = first_source.substr(last_slash + 1, last_dot - last_slash - 1);
                } else {
                    base_name = first_source.substr(last_slash + 1);
                }
            } else {
                if (last_dot != std::string::npos) {
                    base_name = first_source.substr(0, last_dot);
                } else {
                    base_name = first_source;
                }
            }
            ast_filename = base_name + ".ast";
        }

        std::ofstream ast_file(ast_filename);
        if (ast_file.is_open()) {
            for (const auto& ast : asts) {
                ast_file << "=== AST Node ===\n";
                eshkol_ast_pretty_print(&ast, 0);
                ast_file << "=================\n\n";
            }
            ast_file.close();
            eshkol_info("AST dumped to: %s", ast_filename.c_str());
        } else {
            eshkol_error("Failed to open AST file: %s", ast_filename.c_str());
        }
    }

    timing::report("resolve-ast", parsed);
    // Keep legacy ESH-0103 output unchanged unless the CLI selects a format.
    const bool esh0103_phase_time = (std::getenv("ESHKOL_PHASE_TIME") != nullptr);
    auto esh0103_now = []() { return std::chrono::steady_clock::now(); };
    auto esh0103_report = [&](const char* name, std::chrono::steady_clock::time_point a,
                              std::chrono::steady_clock::time_point b) {
        if (timing::format != timing::Format::off) {
            timing::report(name, a, b);
        } else if (esh0103_phase_time) {
            double ms = std::chrono::duration_cast<std::chrono::duration<double, std::milli>>(b - a).count();
            fprintf(stderr, "[PHASE] %-22s %10.2f ms\n", name, ms);
        }
    };
    auto esh0103_t_own0 = esh0103_now();

    if (strict_resources && !checkStrictOwnership(asts)) return 1;

    if (strict_resources) {
        std::string changed_source;
        if (!strictSourceIdentitiesUnchanged(&changed_source)) {
            eshkol_error("A source module changed after strict resource analysis; refusing code generation: %s",
                         changed_source.c_str());
            eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_ERROR);
            return 1;
        }
        g_capture_strict_source_identity = false;
    }

    auto esh0103_t_own1 = esh0103_now();
    esh0103_report("ownership", esh0103_t_own0, esh0103_t_own1);

    // Run escape analysis for allocation decisions
    if (!asts.empty()) {
        eshkol_info("Running escape analysis...");
        g_escape_analyzer.analyze(asts);
        if (debug_mode) {
            g_escape_analyzer.printAnalysis();
        }
    }
    auto esh0103_t_escape1 = esh0103_now();
    esh0103_report("escape", esh0103_t_own1, esh0103_t_escape1);

    // ADR-0066: Optional .eski binary interface, C11 header, and Fortran ISO_C_BINDING emission
    if (!asts.empty() && (emit_interface_path || emit_c_header_path || emit_fortran_mod_path)) {
        eshkol::frontend::ModuleInterface iface;
        iface.abi = eshkol::frontend::EskiAbiTag::current();
        if (!source_files.empty()) {
            iface.source_path = source_files[0];
            iface.module_name = std::filesystem::path(source_files[0]).stem().string();
        } else {
            iface.module_name = "eshkol_module";
        }
        std::set<std::string> provided;
        for (const auto& form : asts) {
            if (form.type == ESHKOL_OP && form.operation.op == ESHKOL_PROVIDE_OP) {
                for (uint64_t i = 0; i < form.operation.provide_op.num_exports; ++i) {
                    if (form.operation.provide_op.export_names[i]) {
                        provided.insert(form.operation.provide_op.export_names[i]);
                    }
                }
            }
        }
        for (const auto& form : asts) {
            if (form.type == ESHKOL_OP && form.operation.op == ESHKOL_DEFINE_OP &&
                form.operation.define_op.name) {
                std::string sname = form.operation.define_op.name;
                if (!provided.empty() && !provided.count(sname)) continue;
                eshkol::frontend::EskiExportSymbol sym;
                sym.name = sname;
                sym.physical_name = sname;
                sym.arity = form.operation.define_op.is_function
                                ? static_cast<int32_t>(form.operation.define_op.num_params)
                                : 0;
                sym.is_variadic = form.operation.define_op.is_variadic ? 1 : 0;
                iface.exports.push_back(std::move(sym));
            }
        }
        if (emit_interface_path) {
            std::string err;
            if (!eshkol::frontend::writeModuleInterfaceFile(emit_interface_path, iface, &err)) {
                eshkol_error("Failed to emit .eski interface to %s: %s", emit_interface_path, err.c_str());
                return 1;
            }
        }
        if (emit_c_header_path) {
            std::ofstream ofs(emit_c_header_path, std::ios::trunc);
            if (!ofs) {
                eshkol_error("Failed to open C header output %s", emit_c_header_path);
                return 1;
            }
            ofs << eshkol::frontend::emitCHeaderFromInterface(iface);
        }
        if (emit_fortran_mod_path) {
            std::ofstream ofs(emit_fortran_mod_path, std::ios::trunc);
            if (!ofs) {
                eshkol_error("Failed to open Fortran module output %s", emit_fortran_mod_path);
                return 1;
            }
            ofs << eshkol::frontend::emitFortranModuleFromInterface(iface);
        }
    }

    // ADR-0066: Validate and consume any explicitly supplied .eski interfaces
    // (fail-closed on cross-ABI mismatch or corrupted FNV-1a checksum).
    for (const auto& ipath : use_interface_paths) {
        auto ires = eshkol::frontend::readModuleInterfaceFile(ipath, /*require_current_abi=*/true);
        if (!ires.ok) {
            eshkol_error("Failed to load .eski interface '%s': %s", ipath.c_str(), ires.error.c_str());
            eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_ERROR);
            return 1;
        }
        eshkol_debug("Loaded verified .eski interface '%s' (module=%s, abi=v%u, exports=%zu)",
                     ipath.c_str(), ires.iface.module_name.c_str(),
                     static_cast<unsigned>(ires.iface.abi.abi_version),
                     ires.iface.exports.size());
    }

    // ADR-0004 / ADR-0066: Eshkol-Core Typed HIR elaboration, verification,
    // Danos-Regnier proof-net check, representation-preserving erasure, and
    // cut-elimination/algebraic optimization. Runs whenever any HIR or strict
    // verification flag is requested (avoiding pure discard overhead on legacy
    // AST->LLVM builds until HirLowerLLVM covers the full Scheme runtime).
    const bool run_hir_pipeline =
        !asts.empty() && !no_hir &&
        (dump_hir || hir_verify || hir_opt_explicit || hir_lower_ll_path ||
         hir_lower_eskb_path || strict_resources || strict_types);
    if (run_hir_pipeline) {
        auto t_hir0 = esh0103_now();
        eshkol::hir::HirElaborator hir_elab;
        eshkol::hir::HirModule typed_hir = hir_elab.elaborate(asts);
        typed_hir.set_strict_types(strict_types != 0);
        eshkol::hir::HirVerifier hir_verifier;
        eshkol::hir::VerificationResult hir_res = hir_verifier.verify(typed_hir);
        {
            eshkol::hir::DillProofNet net;
            std::unordered_map<eshkol::hir::HirNodeId, uint32_t> hir_to_pn;
            for (const auto& hn : typed_hir.all_nodes()) {
                if (hn.kind == eshkol::hir::HirKind::CoDerelict ||
                    hn.kind == eshkol::hir::HirKind::CoContract ||
                    hn.kind == eshkol::hir::HirKind::CoWeaken) {
                    uint32_t pn_id = static_cast<uint32_t>(net.nodes.size());
                    hir_to_pn[hn.id] = pn_id;
                    eshkol::hir::ProofNetNode pn;
                    pn.id = pn_id;
                    pn.kind = (hn.kind == eshkol::hir::HirKind::CoDerelict)
                                  ? eshkol::hir::ProofNetLinkKind::CoDerelict
                              : (hn.kind == eshkol::hir::HirKind::CoContract)
                                  ? eshkol::hir::ProofNetLinkKind::CoContract
                                  : eshkol::hir::ProofNetLinkKind::CoWeaken;
                    net.nodes.push_back(std::move(pn));
                }
            }
            for (const auto& hn : typed_hir.all_nodes()) {
                auto it = hir_to_pn.find(hn.id);
                if (it == hir_to_pn.end()) continue;
                for (eshkol::hir::HirNodeId cid : hn.children) {
                    auto cit = hir_to_pn.find(cid);
                    if (cit != hir_to_pn.end()) {
                        net.nodes[it->second].premises.push_back(cit->second);
                    }
                }
            }
            if (!net.nodes.empty()) {
                auto dr = eshkol::hir::verify_danos_regnier(net);
                if (!dr.valid) {
                    eshkol_error("DiLL proof-net Danos-Regnier verification failed: %s",
                                 dr.reason.c_str());
                    eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_ERROR);
                    return 1;
                }
            }
        }
        eshkol::hir::HirEraser hir_eraser;
        eshkol::hir::HirModule erased_hir = hir_eraser.erase(typed_hir);
        eshkol::hir::HirOptStats hstats{};
        bool hir_optimized = false;
        if (opt_level > 0 || hir_opt_explicit) {
            eshkol::hir::HirOptimizer hir_opt;
            erased_hir = hir_opt.optimize(erased_hir, &hstats);
            hir_optimized = true;
            eshkol_debug("HIR opt: nodes %zu->%zu (folded=%zu, alg=%zu, copy=%zu, inline=%zu, br=%zu, reg=%zu, dce=%zu)",
                         hstats.nodes_before, hstats.nodes_after,
                         hstats.constants_folded, hstats.algebraic_simplifications,
                         hstats.copies_propagated, hstats.functions_inlined,
                         hstats.branches_eliminated, hstats.regions_elided,
                         hstats.dead_stmts_eliminated);
        }
        if (dump_hir) {
            std::string hir_text;
            if (hir_opt_explicit && hir_optimized) {
                char hdr[256];
                std::snprintf(hdr, sizeof(hdr),
                              ";; HIR opt: nodes %zu->%zu (folded=%zu, alg=%zu, copy=%zu, inline=%zu, br=%zu, reg=%zu, dce=%zu)\n",
                              hstats.nodes_before, hstats.nodes_after,
                              hstats.constants_folded, hstats.algebraic_simplifications,
                              hstats.copies_propagated, hstats.functions_inlined,
                              hstats.branches_eliminated, hstats.regions_elided,
                              hstats.dead_stmts_eliminated);
                hir_text = std::string(hdr) + eshkol::hir::print_hir_module(erased_hir);
            } else {
                hir_text = eshkol::hir::print_hir_module(typed_hir);
            }
            if (!source_files.empty()) {
                std::string hir_path = output ? (std::string(output) + ".hir") : (std::string(source_files[0]) + ".hir");
                std::ofstream hf(hir_path);
                if (hf.is_open()) {
                    hf << hir_text;
                    hf.close();
                    eshkol_info("Typed HIR dumped to: %s", hir_path.c_str());
                }
            } else {
                std::fwrite(hir_text.data(), 1, hir_text.size(), stdout);
            }
        }
        if (!hir_res.ok && (hir_verify || strict_types || strict_resources)) {
            eshkol_error("Typed HIR verification failed (%zu error(s)):", hir_res.errors.size());
            for (const auto& d : hir_res.errors) {
                eshkol_error("  [HIR] %s", d.message.c_str());
            }
            eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_ERROR);
            return 1;
        }
        if (hir_lower_ll_path) {
            eshkol::hir::HirLowerLLVM ll_lower;
            eshkol::hir::HirLowerLLVMResult lres = ll_lower.lower_to_ir(erased_hir, "eshkol_hir_unit");
            if (!lres.ok) {
                eshkol_error("HIR -> LLVM lowering failed: %s", lres.error.c_str());
                eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_ERROR);
                return 1;
            }
            std::ofstream lf(hir_lower_ll_path);
            if (!lf.is_open()) {
                eshkol_error("Failed to open --hir-lower-ll output: %s", hir_lower_ll_path);
                eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_ERROR);
                return 1;
            }
            lf << lres.ir_text;
            lf.close();
            eshkol_info("HIR lowered directly to verified LLVM IR: %s (%zu insts)",
                        hir_lower_ll_path, lres.instructions_emitted);
        }
        if (hir_lower_eskb_path) {
            eshkol::hir::HirLowerVM vm_lower;
            eshkol::hir::HirLowerVMResult vres = vm_lower.lower_to_eskb(erased_hir);
            if (!vres.ok) {
                eshkol_error("HIR -> ESKB lowering failed: %s", vres.error.c_str());
                eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_ERROR);
                return 1;
            }
            std::ofstream vf(hir_lower_eskb_path, std::ios::binary);
            if (!vf.is_open()) {
                eshkol_error("Failed to open --hir-lower-eskb output: %s", hir_lower_eskb_path);
                eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_ERROR);
                return 1;
            }
            vf.write(reinterpret_cast<const char*>(vres.eskb_bytes.data()),
                     static_cast<std::streamsize>(vres.eskb_bytes.size()));
            vf.close();
            eshkol_info("HIR lowered directly to ESKB v2 bytecode: %s (%zu bytes, crc=0x%08x)",
                        hir_lower_eskb_path, vres.eskb_bytes.size(), vres.crc32);
        }
        auto t_hir1 = esh0103_now();
        esh0103_report("typed_hir", t_hir0, t_hir1);
    }

    // Generate LLVM IR if we have ASTs and need compilation or IR output
    // Default behavior is to compile to executable unless only AST dump is requested
    if (!asts.empty()) {
        // Determine module name from first source file or use default
        std::string module_name = "eshkol_module";
        if (!source_files.empty()) {
            std::string source_file = source_files[0];
            size_t last_slash = source_file.find_last_of("/\\");
            size_t last_dot = source_file.find_last_of('.');
            if (last_slash != std::string::npos) {
                if (last_dot != std::string::npos && last_dot > last_slash) {
                    module_name = source_file.substr(last_slash + 1, last_dot - last_slash - 1);
                } else {
                    module_name = source_file.substr(last_slash + 1);
                }
            } else {
                if (last_dot != std::string::npos) {
                    module_name = source_file.substr(0, last_dot);
                } else {
                    module_name = source_file;
                }
            }
        }
        
        // (Type-system flags were applied ahead of the mode dispatch, so that
        // -r and -e honor them too.)

        eshkol_info("Generating LLVM IR for module: %s", module_name.c_str());

        // LLVM OPTIMIZATION: Set optimization level before compilation
        if (opt_level > 0) {
            eshkol_set_optimization_level(opt_level);
        }

        // DWARF DEBUG INFO: Enable debug info before IR generation if -g flag was set
        if (debug_info && !source_files.empty()) {
            // Resolve the source file to an absolute path for DWARF
            std::filesystem::path abs_source = std::filesystem::absolute(source_files[0]);
            eshkol_enable_debug_info(abs_source.string().c_str());
        }

        // Set source context for structured error messages
        if (!source_files.empty()) {
            std::ifstream src_stream(source_files[0]);
            if (src_stream.is_open()) {
                std::string src_text((std::istreambuf_iterator<char>(src_stream)),
                                     std::istreambuf_iterator<char>());
                eshkol_set_source_context(source_files[0], src_text.c_str());
            }
        }

        // Generate LLVM IR (use library mode if --shared-lib flag is set)
        auto esh0103_t_irgen0 = esh0103_now();
        LLVMModuleRef llvm_module;
        const bool library_codegen = shared_lib || freestanding_native_profile;
        if (library_codegen) {
            eshkol_info("Using library mode (no main function)");
            llvm_module = eshkol_generate_llvm_ir_library(
                asts.data(),
                asts.size(),
                module_name.c_str()
            );
        } else {
            llvm_module = eshkol_generate_llvm_ir(
                asts.data(),
                asts.size(),
                module_name.c_str()
            );
        }
        
        auto esh0103_t_irgen1 = esh0103_now();
        esh0103_report("irgen", esh0103_t_irgen0, esh0103_t_irgen1);

        if (!llvm_module) {
            eshkol_error("Failed to generate LLVM IR");
            return 1;
        }

        // THE ARTIFACT-EMISSION GATE.
        //
        // Everything below this point writes something a later build step or a
        // user will trust: an object file, a static/shared library, a WASM
        // module, ESKB bytecode, an .ll dump, or a linked executable. None of
        // that may be produced once any stage has reported an error, because a
        // compiler that prints "ERROR:" and still emits a runnable artifact
        // turns every diagnostic into a silent wrong answer at run time — the
        // reported program computes something, just not what its source says.
        //
        // Individual stages cannot be relied on to enforce this themselves.
        // Reporting an error is a single eshkol_error() call at any of several
        // hundred sites; propagating one is a return path through every
        // enclosing frame, and the codegen frames in particular routinely
        // recover by substituting a placeholder value and carrying on. So the
        // authority is the diagnostic tally rather than a returned status:
        // if the count grew while we were compiling, there is no artifact.
        //
        // One gate, sited above every output mode, is the point: each new
        // emission path inherits it instead of having to remember it.
        if (eshkol_diagnostic_error_count() != diagnostics_at_startup) {
            eshkol_error("compilation reported %lu error(s); no artifact was written",
                         eshkol_diagnostic_error_count() - diagnostics_at_startup);
            eshkol_dispose_llvm_module(llvm_module);
            eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_ERROR);
            // Tell a `-r` parent that this is a verdict about the source, so it
            // does not fall back to the in-process JIT and run the program we
            // just refused; see kCacheBuildDiagnosticRejectExit.
            return running_as_cache_build_child() ? kCacheBuildDiagnosticRejectExit : 1;
        }

        if (specialize_known_procs && !running_as_cache_build_child())
            eshkol::builder_specialize::run(*llvm::unwrap(llvm_module));

        if (stdlib_identity_symbol) {
            const bool stdlib_source = source_files.size() == 1 &&
                std::filesystem::path(source_files[0]).filename() == "stdlib.esk";
            if (!library_codegen || !compile_only || wasm_output || !stdlib_source ||
                eshkol_add_stdlib_identity(llvm_module, stdlib_identity_symbol) != 0) {
                eshkol_error("--embed-stdlib-identity is valid only while compiling the standard library object");
                eshkol_dispose_llvm_module(llvm_module);
                return 1;
            }
        }

        // Handle different output modes
        if (dump_ir) {
            // Dump IR to file
            std::string ir_filename;
            if (output) {
                ir_filename = std::string(output) + ".ll";
            } else {
                ir_filename = module_name + ".ll";
            }
            
            eshkol_info("Dumping LLVM IR to: %s", ir_filename.c_str());
            if (eshkol_dump_llvm_ir_to_file(llvm_module, ir_filename.c_str()) != 0) {
                eshkol_error("Failed to dump LLVM IR to file");
                eshkol_dispose_llvm_module(llvm_module);
                return 1;
            }
        }
        
        if (debug_mode) {
            eshkol_info("Generated LLVM IR:");
            eshkol_print_llvm_ir(llvm_module);
        }
        
        /* Emit ESKB bytecode if requested */
        if (eskb_output_path) {
            /* Read source file for bytecode compilation */
            FILE* eskb_src_f = source_files.empty() ? NULL : fopen(source_files[0], "r");
            if (eskb_src_f) {
                fseek(eskb_src_f, 0, SEEK_END);
                long eskb_len = ftell(eskb_src_f);
                fseek(eskb_src_f, 0, SEEK_SET);
                /* P1: ftell returns -1 on a pipe/FIFO/error; malloc(-1+1)=malloc(0)
                   then fread(.., (size_t)-1, ..) is a massive heap overflow. Guard
                   the length and NUL-terminate at the actual bytes read. */
                if (eskb_len < 0) { fclose(eskb_src_f); eskb_src_f = NULL; }
                char* eskb_source = eskb_src_f ? (char*)malloc((size_t)eskb_len + 1) : NULL;
                if (eskb_source) {
                    size_t eskb_nread = fread(eskb_source, 1, (size_t)eskb_len, eskb_src_f);
                    eskb_source[eskb_nread] = 0;
                    fclose(eskb_src_f);
                    int eskb_result = eshkol_emit_eskb_with_source_path(
                        eskb_source, eskb_output_path, source_files[0]);
                    if (eskb_result == 0) {
                        printf("[ESKB] Emitted bytecode to %s\n", eskb_output_path);
                    } else {
                        fprintf(stderr, "WARNING: ESKB emission failed\n");
                    }
                    free(eskb_source);
                } else {
                    fclose(eskb_src_f);
                }
            }
        }

        if (compile_only) {
            // Compile to object file
            std::string obj_filename;
            if (output) {
                obj_filename = std::string(output);
                if (obj_filename.size() < 2 ||
                    obj_filename.substr(obj_filename.size() - 2) != ".o") {
                    obj_filename += ".o";
                }
            } else {
                obj_filename = module_name + ".o";
            }
            const std::string bc_filename = output
                ? std::string(output) + ".bc"
                : module_name + ".bc";

            const bool module_cache_enabled =
                !debug_mode && !debug_info && !dump_ir && !dump_ast;
            const auto module_cache_root = module_cache_enabled
                ? aotModuleCacheRoot() : std::filesystem::path();
            const auto module_cache_key = module_cache_enabled && source_files.size() == 1
                ? aotModuleCacheKey(
                    std::filesystem::path(source_files[0]),
                    resolveSelfPath(argv[0]), no_stdlib, strict_types,
                    unsafe_mode, opt_level, target_triple, linked_libs,
                    lib_paths, include_paths, llvm_module)
                : std::string();
            const auto cached_object = module_cache_root.empty() ||
                                       module_cache_key.empty()
                ? std::filesystem::path()
                : module_cache_root / ("module-" + module_cache_key + ".o");
            const auto cached_bitcode = module_cache_root.empty() ||
                                        module_cache_key.empty()
                ? std::filesystem::path()
                : module_cache_root / ("module-" + module_cache_key + ".bc");
            std::error_code cache_ec;
            const bool cached_object_ready =
                !cached_object.empty() && !cached_bitcode.empty() &&
                std::filesystem::is_regular_file(cached_object, cache_ec) &&
                std::filesystem::file_size(cached_object, cache_ec) > 0 &&
                !cache_ec;
            cache_ec.clear();
            const bool cached_bitcode_ready = cached_object_ready &&
                std::filesystem::is_regular_file(cached_bitcode, cache_ec) &&
                std::filesystem::file_size(cached_bitcode, cache_ec) > 0 &&
                !cache_ec;
            if (cached_bitcode_ready &&
                copyNonEmptyFileAtomically(cached_object, obj_filename) &&
                copyNonEmptyFileAtomically(cached_bitcode, bc_filename)) {
                aotModuleCacheTrace("hit", module_cache_key);
                eshkol_info("AOT module cache hit: %s", module_cache_key.c_str());
                if (depfile_path && !source_files.empty() &&
                    !writeDepfile(depfile_path, obj_filename, source_files[0],
                                  include_paths)) {
                    eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_ERROR);
                    return 1;
                }
                eshkol_dispose_llvm_module(llvm_module);
                eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_NONE);
                return 0;
            }
            aotModuleCacheTrace("miss", module_cache_key);

            eshkol_info("Compiling to object file: %s", obj_filename.c_str());
            auto esh0103_t_obj0 = esh0103_now();
            if (eshkol_compile_llvm_ir_to_object(llvm_module, obj_filename.c_str()) != 0) {
                eshkol_error("Object file compilation failed");
                eshkol_dispose_llvm_module(llvm_module);
                return 1;
            }
            esh0103_report("emit-object", esh0103_t_obj0, esh0103_now());

            // Also emit bitcode for REPL JIT loading (avoids ABI mismatch with addObjectFile)
            if (eshkol_compile_llvm_ir_to_bitcode(llvm_module, bc_filename.c_str()) != 0) {
                eshkol_error("Bitcode file compilation failed");
                eshkol_dispose_llvm_module(llvm_module);
                eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_ERROR);
                return 1;
            }

            if (!cached_object.empty() && !cached_bitcode.empty()) {
                copyNonEmptyFileAtomically(obj_filename, cached_object);
                copyNonEmptyFileAtomically(bc_filename, cached_bitcode);
            }

            // ESH-0215: --emit-depfile PATH — write a Makefile-format depfile
            // so a build system (ninja DEPFILE, make -include) recompiles this
            // object when the entry file or any transitively load/import/
            // require-reached dependency changes (Noesis BUGS-2026-07-04 #3/#5).
            if (depfile_path) {
                if (source_files.empty()) {
                    eshkol_error("--emit-depfile requires a source file");
                    eshkol_dispose_llvm_module(llvm_module);
                    return 1;
                }
                if (!writeDepfile(depfile_path, obj_filename, source_files[0], include_paths)) {
                    eshkol_dispose_llvm_module(llvm_module);
                    return 1;
                }
                eshkol_info("Wrote depfile: %s", depfile_path);
            }
        } else if (wasm_output) {
            // Compile to WebAssembly
            std::string wasm_filename;
            if (output) {
                wasm_filename = std::string(output);
                // Add .wasm extension if not present
                if (wasm_filename.size() < 5 || wasm_filename.substr(wasm_filename.size() - 5) != ".wasm") {
                    wasm_filename += ".wasm";
                }
            } else {
                wasm_filename = module_name + ".wasm";
            }

            eshkol_info("Compiling to WebAssembly: %s", wasm_filename.c_str());
            if (eshkol_compile_llvm_ir_to_wasm_file(llvm_module, wasm_filename.c_str()) != 0) {
                eshkol_error("WebAssembly compilation failed");
                eshkol_dispose_llvm_module(llvm_module);
                return 1;
            }
        } else if (emit_shared_library) {
            // --shared-lib: emit the library-mode module to a relocatable
            // object, then hand it to the shared link below.  The library is
            // self-contained (it carries the Eshkol runtime archive) so a host
            // can dlopen()/LoadLibrary() it with no further link arguments:
            // dlsym `__eshkol_lib_init__`, call it with an arena
            // (`get_global_arena()` is exported by the library itself), then
            // call the exported Eshkol functions.
            const std::string library_path =
                shared_library_output_path(output, module_name);
            shared_library_path = library_path;
            if (!owned_link_temp_objects.claim_output(library_path)) {
                return 1;
            }
            const std::string temp_obj = owned_link_temp_objects.reserve_for(library_path);
            if (temp_obj.empty()) {
                eshkol_error("Cannot create a temporary object beside %s", library_path.c_str());
                return 1;
            }

            eshkol_info("Compiling shared-library object: %s", temp_obj.c_str());
            auto esh0103_t_shared0 = esh0103_now();
            if (eshkol_compile_llvm_ir_to_object(llvm_module, temp_obj.c_str()) != 0) {
                eshkol_error("Shared library object compilation failed");
                eshkol_dispose_llvm_module(llvm_module);
                return 1;
            }
            esh0103_report("emit-object", esh0103_t_shared0, esh0103_now());
            compiled_files.push_back(
                const_cast<char*>(intern_driver_string(temp_obj)));
            output = const_cast<char*>(intern_driver_string(library_path));

            // ESH-0215 parity with the object path: a build system driving
            // `--shared-lib --emit-depfile` needs the same prerequisite list.
            if (depfile_path) {
                if (source_files.empty()) {
                    eshkol_error("--emit-depfile requires a source file");
                    eshkol_dispose_llvm_module(llvm_module);
                    return 1;
                }
                if (!writeDepfile(depfile_path, library_path, source_files[0],
                                  include_paths)) {
                    eshkol_dispose_llvm_module(llvm_module);
                    return 1;
                }
                eshkol_info("Wrote depfile: %s", depfile_path);
            }
        } else if (!compile_only) {
            // Default behavior: compile to executable
            // If we have object files to link (like stdlib.o), compile to temp .o first
            // then link everything together
            std::string exe_name = eshkol::platform::with_executable_suffix(
                output ? std::filesystem::path(output) : std::filesystem::path("a.out")
            ).generic_string();

            if (!owned_link_temp_objects.claim_output(exe_name)) {
                return 1;
            }

            if (!compiled_files.empty()) {
                // Compile main program to temp .o, then link with stdlib.o etc.
                std::string temp_obj = owned_link_temp_objects.reserve_for(exe_name);
                if (temp_obj.empty()) {
                    eshkol_error("Cannot create a temporary object beside %s", exe_name.c_str());
                    return 1;
                }
                eshkol_info("Compiling to temp object: %s", temp_obj.c_str());
                if (eshkol_compile_llvm_ir_to_object(llvm_module, temp_obj.c_str()) != 0) {
                    eshkol_error("Object file compilation failed");
                    eshkol_dispose_llvm_module(llvm_module);
                    return 1;
                }
                compiled_files.push_back(
                    const_cast<char*>(intern_driver_string(temp_obj)));
                // Normalize the final output path now so the later link step
                // uses the platform executable suffix on Windows as well.
                output = const_cast<char*>(intern_driver_string(exe_name));
            } else {
                // No object files to link, compile directly to executable
                eshkol_info("Compiling to executable: %s", exe_name.c_str());

                // Prepare C-style arrays for library paths and libraries
                const char** lib_path_ptrs = nullptr;
                const char** linked_lib_ptrs = nullptr;

                if (!lib_paths.empty()) {
                    lib_path_ptrs = const_cast<const char**>(lib_paths.data());
                }
                if (!linked_libs.empty()) {
                    linked_lib_ptrs = const_cast<const char**>(linked_libs.data());
                }

                // Build in this process's staging directory and move the
                // finished executable onto its name in one step.
                // A debug build is linked in place: this backend writes the
                // debug companion beside the path it links.
                const std::string staged_exe = owned_link_temp_objects.stage_for(
                    exe_name, !debug_info && native_output_uses_staging(debug_info));
                if (staged_exe.empty()) {
                    eshkol_error("Cannot create a staging directory beside %s", exe_name.c_str());
                    eshkol_dispose_llvm_module(llvm_module);
                    return 1;
                }
                const int exe_rc = eshkol_compile_llvm_ir_to_executable(
                    llvm_module, staged_exe.c_str(),
                    lib_path_ptrs, lib_paths.size(),
                    linked_lib_ptrs, linked_libs.size());
                if (exe_rc != 0) {
                    eshkol_error("Executable compilation failed");
                    eshkol_dispose_llvm_module(llvm_module);
                    // Preserve link-stage failure sentinel when running as the
                    // `-r` cache-build child so linker errors are fatal rather
                    // than silently masked by an in-process JIT fallback (#1029).
                    if (exe_rc == -2 && running_as_cache_build_child()) {
                        return kCacheBuildLinkFailureExit;
                    }
                    return 1;
                }
                if (!owned_link_temp_objects.publish()) {
                    eshkol_error("Cannot move the finished executable onto %s", exe_name.c_str());
                    eshkol_dispose_llvm_module(llvm_module);
                    return 1;
                }
                owned_link_temp_objects.cleanup();

                if (depfile_path) {
                    if (source_files.empty()) {
                        eshkol_error("--emit-depfile requires a source file");
                        eshkol_dispose_llvm_module(llvm_module);
                        return 1;
                    }
                    if (!writeDepfile(depfile_path, exe_name, source_files[0], include_paths)) {
                        eshkol_dispose_llvm_module(llvm_module);
                        return 1;
                    }
                    eshkol_info("Wrote depfile: %s", depfile_path);
                }

                // Bug X (Noesis 2026-04-30): the link-branch path below
                // already prints "[eshkol-run] compiled to a.out — run
                // it (./a.out) or use eshkol-run -r" so users with the
                // Lisp-shebang expectation aren't silently confused.
                // The single-file LLVM-direct path here used to skip
                // that notice entirely, which made `eshkol-run foo.esk`
                // look like it had silently produced no output.  Print
                // the same notice here when no -o was given.
                if (!output) {
                    const char* basename_of_exe = std::strrchr(exe_name.c_str(), '/');
                    basename_of_exe = basename_of_exe ? basename_of_exe + 1 : exe_name.c_str();
                    bool default_output_name = (std::strcmp(basename_of_exe, "a.out") == 0
#ifdef _WIN32
                                                || std::strcmp(basename_of_exe, "a.exe") == 0
#endif
                                                );
                    if (default_output_name) {
                        fprintf(stderr,
                                "[eshkol-run] compiled to '%s'. Run it (./%s) or use "
                                "`eshkol-run -r %s` to JIT-execute without producing "
                                "a binary.\n",
                                exe_name.c_str(), exe_name.c_str(),
                                source_files.empty() ? "<file>" : source_files[0]);
                    }
                }
            }
        }
        
        // Clean up
        eshkol_dispose_llvm_module(llvm_module);
    }

    // Process compiled object files if we have them and an output target.
    // Don't link in compile-only mode (-c flag) - user can link manually.
    // Don't link in --wasm mode either: the wasm_output branch above has
    // already produced the .wasm file via the LLVM in-memory codegen path
    // (the WebAssembly target emits a self-contained module).  Falling
    // through to native clang++ link would try to relink stdlib.o (an
    // arm64 / x86_64 native object auto-added at line ~2780) into the
    // wasm output, which fails with "_main … referenced from initial
    // undefines" because (a) the user's --wasm test files are typically
    // module-style libraries with no scheme_main, and (b) the host
    // platform linker can't consume native objects when targeting wasm.
    // Reproducer: tests/web/web_canvas_test.esk and web_extern_test.esk
    // succeeded in eshkol_compile_llvm_ir_to_wasm_file() but the run was
    // marked FAIL because the redundant native link below crashed.
    if (!compiled_files.empty() && output && !compile_only && !wasm_output) {
        std::vector<std::string> link_args;
        link_args.push_back(eshkol::platform::cxx_compiler());
        if (emit_shared_library) {
            // A shared library is position-independent and has no entry point,
            // so -fPIE (and the main-executable-only flags further down) do not
            // apply.  Object emission already uses Reloc::PIC_.
#ifndef _WIN32
            link_args.emplace_back("-fPIC");
#endif
#ifdef __APPLE__
            link_args.emplace_back("-dynamiclib");
#else
            link_args.emplace_back("-shared");
#endif
        } else {
#ifndef _WIN32
            link_args.emplace_back("-fPIE");
#endif
        }
        if (!lto_mode.empty()) {
            link_args.emplace_back("-flto=" + lto_mode);
#ifdef __APPLE__
            link_args.emplace_back("-Wl,-dead_strip");
#elif !defined(_WIN32)
            link_args.emplace_back("-Wl,--gc-sections");
#endif
        }

        // Add all object files
        for (const auto &compiled_file : compiled_files) {
            link_args.emplace_back(compiled_file);
        }

        // Add library search paths
        for (const auto &lib_path : lib_paths) {
            link_args.emplace_back("-L" + std::string(lib_path));
        }

        // Locate libeshkol-runtime.a (or legacy libeshkol-static.a).  Append it
        // after the optional agent archive below: agent capability objects call
        // core runtime helpers, and ELF static archives are resolved in a
        // single left-to-right pass.  The old runtime-before-agent order was
        // accepted by Apple/MSVC but left those helper references unresolved
        // in Linux AOT executables.
        const auto runtime_archive = resolve_runtime_archive(lib_paths);
        std::string runtime_lib = runtime_archive.path;
        if (runtime_lib.empty()) {
            eshkol_error("Could not find libeshkol-runtime.a or legacy libeshkol-static.a");
            eshkol_error("Searched, in order: $ESHKOL_LIB_DIR, every -L directory, "
                         "the directory holding this compiler (and its ../lib, "
                         "../lib/eshkol), the working directory's build trees, then "
                         "the system prefixes");
            eshkol_error("Please install Eshkol properly or build from source");
            return 1;
        }
        report_artifact_resolution("runtime archive", runtime_archive);

        auto evaluator = aot_requires_evaluator(compiled_files);
        if (!evaluator) {
            eshkol_error("Cannot inspect AOT input symbols: %s", llvm::toString(evaluator.takeError()).c_str());
            return 1;
        }
        const bool needs_evaluator = *evaluator;
        if (needs_evaluator &&
            !append_aot_evaluator_archives(link_args, std::filesystem::path(runtime_lib).parent_path()))
            return 1;

        if (needs_agent_ffi || needs_evaluator) {
            const auto agent_ffi_path =
                std::filesystem::path(runtime_lib).parent_path() /
                eshkol::platform::static_library_name("eshkol-agent-ffi");
            if (!std::filesystem::is_regular_file(agent_ffi_path)) {
                eshkol_error("Agent module requires %s, but the archive is missing",
                             agent_ffi_path.string().c_str());
                eshkol_error("Reinstall Eshkol with its complete lib directory");
                return 1;
            }
            link_args.emplace_back(agent_ffi_path.generic_string());
            append_host_agent_ffi_dependency_link_args(
                link_args, agent_ffi_path.parent_path());
        }

        // Core runtime is a dependency of both the generated object(s) and
        // eshkol-agent-ffi.  Keeping it after the agent dependency closure is
        // the portable static-link order; no archive repetition or linker-
        // specific rescan group is required.
        if (!needs_evaluator) link_args.emplace_back(runtime_lib);

        // Add linked libraries
        for (const auto &linked_lib : linked_libs) {
            link_args.emplace_back("-l" + std::string(linked_lib));
        }

        // Add BLAS framework/library (required for libeshkol-static.a BLAS functions)
#ifdef __APPLE__
        // Link with Accelerate framework for BLAS (Apple Silicon optimized)
        link_args.emplace_back("-framework");
        link_args.emplace_back("Accelerate");
#endif

        // Add GPU frameworks/libraries (for GPU-accelerated tensor operations)
        // Metal: System framework on macOS, always safe to link (like Accelerate)
        // CUDA: Added from build-config metadata captured by CMake.
#ifdef __APPLE__
        // Metal and MetalPerformanceShaders for GPU on macOS
        link_args.emplace_back("-framework");
        link_args.emplace_back("Metal");
        link_args.emplace_back("-framework");
        link_args.emplace_back("MetalPerformanceShaders");
        link_args.emplace_back("-framework");
        link_args.emplace_back("Foundation");
        link_args.emplace_back("-framework");
        link_args.emplace_back("CoreFoundation");
        link_args.emplace_back("-framework");
        link_args.emplace_back("CoreGraphics");
        // Add the macOS SDK lib dir so `-lobjc` resolves portably (libobjc.tbd
        // lives in <sdk>/usr/lib). Resolved at runtime, never hardcoded, so a
        // freshly-built binary links on any mac regardless of the builder host.
        {
            const std::string sdk_lib = eshkol::platform::macos_sdk_lib_dir();
            if (!sdk_lib.empty()) {
                link_args.emplace_back("-L" + sdk_lib);
            }
        }
        link_args.emplace_back("-lobjc");  // Objective-C runtime

        // Security framework: required by lib/core/crypto_primitives.c's
        // SecRandomCopyBytes() (eshkol_random_bytes/eshkol_random_hex).
        // CommonCrypto's HMAC/SHA256 calls (eshkol_hmac_sha256/eshkol_sha256)
        // resolve via libSystem with no extra framework needed. This is
        // always linked (not gated behind `(require agent.…)` detection)
        // because crypto_primitives.c is part of the always-linked
        // eshkol-runtime archive now — see Noesis bug report #2 (2026-07-04):
        // previously these symbols lived in the separate, optional
        // eshkol-agent-ffi archive and were only pulled in for programs that
        // required agent.*, which meant a link racing a concurrent rebuild of
        // that (much larger, more frequently rebuilt) archive could see a
        // partial/inconsistent .a and fail with spurious undefined-symbol
        // errors.
        link_args.emplace_back("-framework");
        link_args.emplace_back("Security");
#endif

        if (!append_host_runtime_link_args(link_args)) {
            return 1;
        }
        append_space_separated_link_args(ESHKOL_HOST_TENSORCORE_LINK_ARGS, link_args);

        // libeshkol-runtime is a generated-program-only archive and has no
        // LLVM dependencies. Replaying the compiler process's LLVM closure
        // here pins installed packages to the builder's SDK paths. Only the
        // legacy monolithic eshkol-static fallback needs those libraries.
        const bool uses_legacy_compiler_archive =
            std::filesystem::path(runtime_lib).filename() ==
            eshkol::platform::static_library_name("eshkol-static");
        if (uses_legacy_compiler_archive || needs_evaluator) {
            append_host_llvm_link_args(link_args);
        }

// Set 512 MB main-thread stack so deeply recursive Scheme code
// (e.g. nested letrec / non-tail-recursive helpers in
// tests/tco/nested_tco_test.esk) doesn't overflow the default 8 MB
// macOS / Linux thread stack.  Without this the binary's LC_MAIN
// shows `stacksize 0` (i.e. linker default) on Darwin and the
// recursion-depth check itself segfaults on its own frame push
// once the user stack is exhausted.  llvm_codegen.cpp's parallel
// link path already does this; the path here for pre-compiled
// .o inputs (the common `eshkol-run file.esk -o exe` flow) was
// missing the Darwin branch.
        // -stack_size / /STACK / -z stack-size configure a MAIN EXECUTABLE's
        // thread-0 stack; ld warns and ignores them for a dylib/so, so the
        // shared-library link skips them.  A host that dlopen()s the library
        // owns its own stack sizing.
        if (!emit_shared_library) {
#ifdef _WIN32
        link_args.emplace_back("-fuse-ld=lld");
#ifdef __MINGW32__
        link_args.emplace_back("-Wl,--stack,536870912");
#else
        link_args.emplace_back("-Xlinker");
        link_args.emplace_back("/STACK:536870912");
#endif
#elif defined(__APPLE__)
        link_args.emplace_back("-Wl,-stack_size,0x20000000");
#elif defined(__linux__)
        link_args.emplace_back("-Wl,-z,stack-size=536870912");
        // --export-dynamic: see lib/backend/llvm_codegen.cpp — required
        // for parallel-worker dlsym() fallback.
        link_args.emplace_back("-Wl,--export-dynamic");
        // AArch64 Linux: see lib/backend/llvm_codegen.cpp for rationale —
        // GNU ld 2.38 has bugs handling large user binaries; switch to
        // LLVM's lld which has no such limits. Keep in sync with the
        // JIT link path.
#  if defined(__aarch64__) || defined(__arm64__)
        if (eshkol_lld_on_path()) link_args.emplace_back("-fuse-ld=lld");
#  endif
#endif
        } else {
#ifdef _WIN32
            link_args.emplace_back("-fuse-ld=lld");
#elif defined(__APPLE__)
            // Record the library's own leaf name so a consumer can relocate it
            // beside its host and resolve it through @rpath; dlopen() by path
            // works regardless.
            link_args.emplace_back(
                "-Wl,-install_name,@rpath/" +
                std::filesystem::path(shared_library_path).filename().string());
#elif defined(__linux__)
            link_args.emplace_back(
                "-Wl,-soname," +
                std::filesystem::path(shared_library_path).filename().string());
#  if defined(__aarch64__) || defined(__arm64__)
            if (eshkol_lld_on_path()) link_args.emplace_back("-fuse-ld=lld");
#  endif
#endif
        }

        // Add output. The linker writes into this process's staging
        // directory; the artifact is moved onto its name after the link.
        const std::string link_target = owned_link_temp_objects.stage_for(
            output, native_output_uses_staging(debug_info));
        if (link_target.empty()) {
            eshkol_error("Cannot create a staging directory beside %s", output);
            eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_ERROR);
            return 1;
        }
        link_args.emplace_back("-o");
        link_args.emplace_back(link_target);
#if !defined(_WIN32) && !defined(__APPLE__)
        link_args.emplace_back("-lm");
        // libdl: see lib/backend/llvm_codegen.cpp for rationale
        // (dlsym fallback for parallel-worker registration on
        // platforms where the global ctor doesn't fire).
        link_args.emplace_back("-ldl");
#endif

        std::string link_cmd;
        for (const auto& arg : link_args) {
            if (!link_cmd.empty()) {
                link_cmd.push_back(' ');
            }
            link_cmd += eshkol::platform::shell_quote(arg);
        }

        eshkol_info("Linking object files: %s", link_cmd.c_str());
        // Use the shell-free, killable subprocess launcher with a bounded wait.
        // A hung linker (e.g. an unresolved -L search path on a non-builder
        // host) would otherwise block forever via std::system(); the timeout
        // turns that into a reported link failure instead of an infinite hang.
        const auto link_start = eshkol::timing::Clock::now();
        int result = eshkol::pkg::run_subprocess(
            link_args, nullptr, link_subprocess_timeout_seconds());
        eshkol::timing::report("link", link_start);

        // When this process is the AOT-build child of a `-r` cache miss, report
        // a LINK-stage failure with a distinct sentinel so the parent treats it
        // as fatal (never masks it with a reduced in-process run) while a
        // CODEGEN failure — which returns 1 earlier — falls back to the JIT for
        // its richer diagnostic. Direct users keep exit code 1. See
        // kCacheBuildLinkFailureExit.
        const int link_failure_exit =
            running_as_cache_build_child() ? kCacheBuildLinkFailureExit : 1;
        if (result == eshkol::pkg::SUBPROCESS_TIMEOUT) {
            eshkol_error("Linking timed out after %u seconds and was aborted "
                         "(set ESHKOL_LINK_TIMEOUT_SECONDS to adjust)",
                         link_subprocess_timeout_seconds());
            eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_ERROR);
            return link_failure_exit;
        }
        if (result != 0) {
            eshkol_error("Linking failed with exit code %d", result);
            // #212(b): distinguish "the library is genuinely missing a
            // symbol" from "the library is mid-rebuild" when the evidence
            // supports it — see warn_if_link_archive_recently_modified().
            warn_if_link_archive_recently_modified(link_args);
            eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_ERROR);
            return link_failure_exit;
        }

        // A zero exit status from the linker is not proof of delivery: report
        // the artifact only after it is on disk, and treat "linker said OK but
        // wrote nothing" as the failure it is rather than exiting 0 with no
        // output.  This is the shape of failure --shared-lib itself used to
        // have.
        {
            std::error_code artifact_ec;
            if (!std::filesystem::is_regular_file(link_target, artifact_ec)) {
                eshkol_error("Link reported success but no artifact was written "
                             "at '%s'", output);
                eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_ERROR);
                return link_failure_exit;
            }
            if (!owned_link_temp_objects.publish()) {
                eshkol_error("Cannot move the linked artifact onto '%s'", output);
                eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_ERROR);
                return link_failure_exit;
            }
        }

        if (debug_info) {
            const int debug_status = eshkol::backend::finishNativeDebugArtifact(
                output, link_subprocess_timeout_seconds());
            if (debug_status != 0) {
                eshkol_error("Debug symbol generation failed with exit code %d "
                             "(macOS requires dsymutil; ESHKOL_DSYMUTIL can select it)",
                             debug_status);
                eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_ERROR);
                return 1;
            }
        }

        // Remove only scratch objects this driver created, after debug-map
        // collection. The lifetime guard also cleans them on every error path.
        owned_link_temp_objects.cleanup();

        if (emit_shared_library) {
            eshkol_info("Successfully created shared library: %s", output);
            fprintf(stderr,
                    "[eshkol-run] created shared library '%s'. Load it "
                    "(dlopen/LoadLibrary), call `__eshkol_lib_init__(arena)` "
                    "once, then call its exported functions.\n",
                    output);
            eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_NONE);
            return 0;
        }

        eshkol_info("Successfully created executable: %s", output);
        if (depfile_path) {
            if (source_files.empty()) {
                eshkol_error("--emit-depfile requires a source file");
                eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_ERROR);
                return 1;
            }
            if (!writeDepfile(depfile_path, output, source_files[0], include_paths)) {
                eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_ERROR);
                return 1;
            }
            eshkol_info("Wrote depfile: %s", depfile_path);
        }
        // BUG B (Noesis residual audit v3): bare `eshkol-run file.esk`
        // was silently producing a.out with no indication it had
        // compiled (rather than run) the script. Anyone expecting Lisp
        // shebang semantics — `(display …)` to actually display —
        // saw nothing. Print a one-line stderr notice in the default-
        // output case so the surprise is at most one help message
        // long. Skipped when -o was explicitly given (the user knows
        // exactly what they want) and silently absent in -e/-r/
        // --compile paths since they never reach this branch.
        const char* basename_of_output = std::strrchr(output, '/');
        basename_of_output = basename_of_output ? basename_of_output + 1 : output;
        bool default_output_name = (std::strcmp(basename_of_output, "a.out") == 0
#ifdef _WIN32
                                    || std::strcmp(basename_of_output, "a.exe") == 0
#endif
                                    );
        if (default_output_name) {
            fprintf(stderr,
                    "[eshkol-run] compiled to '%s'. Run it (./%s) or use "
                    "`eshkol-run -r %s` to JIT-execute without producing "
                    "a binary.\n",
                    output, output,
                    source_files.empty() ? "<file>" : source_files[0]);
        }
    } else if (!compiled_files.empty() && !compile_only && !wasm_output) {
        // Only warn about unused object files if we're not in
        // compile-only mode and we weren't asked for WASM (the WASM
        // path emits a self-contained module via LLVM in-memory codegen
        // and intentionally bypasses the native link step that would
        // otherwise consume those .o files).
        eshkol_warn("Object files provided but no output specified. Use -o to specify output executable.");
        eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_ERROR);
        return 1;
    }

    // Graceful shutdown - calls all registered shutdown hooks
    eshkol_runtime_shutdown(ESHKOL_SHUTDOWN_NONE);
    return 0;
