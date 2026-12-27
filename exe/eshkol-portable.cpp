/*
 * eshkol-portable.cpp — ADR-0067 Phase 1 genuinely LLVM-free portable CLI.
 *
 * Supports:
 *   --describe [--json]
 *   --doc <name> [--json]
 *   --doc-search <query> [--json]
 *   --spec <topic|list> [--json]
 *   --doc-pack-hash
 *   --hir-lower-eskb <out.eskb> <in.esk>
 *   -e <expr>  (parse -> Typed HIR -> HirOptimizer -> HirEraser -> ESKB -> production VM)
 *
 * Copyright (C) tsotchke
 * SPDX-License-Identifier: MIT
 */

#include <eshkol/eshkol.h>
#include <eshkol/backend/vm.h>
#include <eshkol/core/doc_query.h>
#include <eshkol/hir/hir.h>
#include <eshkol/hir/hir_opt.h>
#include <eshkol/hir/hir_lower_vm.h>
#include <eshkol/mir/mir.h>
#include <eshkol/mir/hir_lower_mir.h>
#include <eshkol/mir/mir_lower_c11.h>

#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace eshkol::hir;

static std::vector<eshkol_ast_t> parse_source_text(const std::string& src) {
    std::istringstream iss(src);
    std::vector<eshkol_ast_t> forms;
    while (true) {
        eshkol_ast_t ast = eshkol_parse_next_ast_from_stream(iss);
        if (ast.type == ESHKOL_INVALID) break;
        forms.push_back(ast);
    }
    return forms;
}

static bool lower_source_to_eskb(const std::string& src, std::vector<uint8_t>& out_bytes, std::string& err) {
    auto forms = parse_source_text(src);
    if (forms.empty()) {
        err = "no valid Eshkol forms parsed";
        return false;
    }
    HirElaborator elab;
    HirModule mod = elab.elaborate(forms);
    HirVerifier verifier;
    auto vr = verifier.verify(mod);
    if (!vr.ok) {
        err = "HIR verification failed";
        return false;
    }
    HirOptimizer opt;
    mod = opt.optimize(mod);
    HirEraser eraser;
    mod = eraser.erase(mod);
    HirLowerVM lowerer;
    auto res = lowerer.lower_to_eskb(mod);
    if (!res.ok) {
        err = res.error;
        return false;
    }
    out_bytes = std::move(res.eskb_bytes);
    return true;
}

int main(int argc, char** argv) {
    bool json_mode = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--json") == 0) json_mode = true;
    }

    for (int i = 1; i < argc; ++i) {
        const char* arg = argv[i];
        if (std::strcmp(arg, "--describe") == 0) {
            return eshkol_cli_doc_describe(json_mode);
        }
        if (std::strcmp(arg, "--doc-pack-hash") == 0) {
            std::cout << eshkol_cli_doc_pack_hash() << "\n";
            return 0;
        }
        if (std::strcmp(arg, "--doc") == 0 && i + 1 < argc) {
            return eshkol_cli_doc_lookup(argv[++i], json_mode);
        }
        if (std::strcmp(arg, "--doc-search") == 0 && i + 1 < argc) {
            return eshkol_cli_doc_search(argv[++i], nullptr, json_mode);
        }
        if (std::strcmp(arg, "--spec") == 0 && i + 1 < argc) {
            return eshkol_cli_doc_spec(argv[++i], json_mode);
        }
        if (std::strcmp(arg, "-e") == 0 && i + 1 < argc) {
            std::vector<uint8_t> eskb;
            std::string err;
            if (!lower_source_to_eskb(argv[++i], eskb, err)) {
                std::cerr << "eshkol-portable error: " << err << "\n";
                return 1;
            }
            EshkolVmHandle* h = eshkol_vm_load_chunk(eskb.data(), eskb.size());
            if (!h || eshkol_vm_run(h) != 0) {
                std::cerr << "eshkol-portable VM execution failed\n";
                if (h) eshkol_vm_release_chunk(h);
                return 1;
            }
            int64_t iv = 0;
            if (eshkol_vm_top_int64(h, &iv) == 0) {
                std::cout << iv << "\n";
            }
            eshkol_vm_release_chunk(h);
            return 0;
        }
        if (std::strcmp(arg, "--emit-mir") == 0 && i + 1 < argc) {
            const char* in_path = argv[++i];
            std::ifstream ifs(in_path);
            if (!ifs) {
                std::cerr << "eshkol-portable: cannot open " << in_path << "\n";
                return 1;
            }
            std::ostringstream oss;
            oss << ifs.rdbuf();
            auto forms = parse_source_text(oss.str());
            HirElaborator elab;
            HirModule mod = elab.elaborate(forms);
            HirVerifier hv;
            if (!hv.verify(mod).ok) {
                std::cerr << "eshkol-portable: HIR verification failed\n";
                return 1;
            }
            HirEraser eraser;
            mod = eraser.erase(mod);
            eshkol::mir::HirLowerMIR ml;
            auto mres = ml.lower(mod);
            if (!mres.ok) {
                std::cerr << "eshkol-portable MIR error: " << mres.error << "\n";
                return 1;
            }
            std::cout << eshkol::mir::print_mir_module(mres.module);
            return 0;
        }
        if (std::strcmp(arg, "--compile-c11") == 0 && i + 2 < argc) {
            const char* out_bin = argv[++i];
            const char* in_path = argv[++i];
            std::ifstream ifs(in_path);
            if (!ifs) {
                std::cerr << "eshkol-portable: cannot open " << in_path << "\n";
                return 1;
            }
            std::ostringstream oss;
            oss << ifs.rdbuf();
            auto forms = parse_source_text(oss.str());
            HirElaborator elab;
            HirModule mod = elab.elaborate(forms);
            HirVerifier hv;
            if (!hv.verify(mod).ok) {
                std::cerr << "eshkol-portable: HIR verification failed\n";
                return 1;
            }
            HirEraser eraser;
            mod = eraser.erase(mod);
            eshkol::mir::HirLowerMIR ml;
            auto mres = ml.lower(mod);
            if (!mres.ok) {
                std::cerr << "eshkol-portable MIR error: " << mres.error << "\n";
                return 1;
            }
            eshkol::mir::MirLowerC11 c11;
            eshkol::mir::MirC11EmitOptions c11_opts;
            c11_opts.emit_main = true;
            c11_opts.print_entry_result = false;
            auto cres = c11.emit(mres.module, c11_opts);
            if (!cres.ok) {
                std::cerr << "eshkol-portable C11 error: " << cres.error << "\n";
                return 1;
            }
            std::string tmp_c = std::string(out_bin) + ".mir.c";
            {
                std::ofstream ofs(tmp_c);
                ofs << cres.c_source;
            }
            std::string inc_flag =
#ifdef ESHKOL_SOURCE_INC_DIR
                std::string("-I\"") + ESHKOL_SOURCE_INC_DIR + "\" ";
#else
                std::string("-Iinc ");
#endif
            std::string cmd = "cc -std=c11 -O2 " + inc_flag + "\"" + tmp_c + "\" -o \"" + out_bin + "\" -lm";
            int rc = std::system(cmd.c_str());
            std::remove(tmp_c.c_str());
            return rc == 0 ? 0 : 1;
        }
        if (std::strcmp(arg, "--emit-c11") == 0 && i + 1 < argc) {
            const char* in_path = argv[++i];
            std::ifstream ifs(in_path);
            if (!ifs) {
                std::cerr << "eshkol-portable: cannot open " << in_path << "\n";
                return 1;
            }
            std::ostringstream oss;
            oss << ifs.rdbuf();
            auto forms = parse_source_text(oss.str());
            HirElaborator elab;
            HirModule mod = elab.elaborate(forms);
            HirVerifier hv;
            if (!hv.verify(mod).ok) {
                std::cerr << "eshkol-portable: HIR verification failed\n";
                return 1;
            }
            HirEraser eraser;
            mod = eraser.erase(mod);
            eshkol::mir::HirLowerMIR ml;
            auto mres = ml.lower(mod);
            if (!mres.ok) {
                std::cerr << "eshkol-portable MIR error: " << mres.error << "\n";
                return 1;
            }
            eshkol::mir::MirLowerC11 c11;
            eshkol::mir::MirC11EmitOptions c11_opts;
            c11_opts.emit_main = true;
            c11_opts.print_entry_result = false;
            auto cres = c11.emit(mres.module, c11_opts);
            if (!cres.ok) {
                std::cerr << "eshkol-portable C11 error: " << cres.error << "\n";
                return 1;
            }
            std::cout << cres.c_source;
            return 0;
        }
        if (std::strcmp(arg, "--hir-lower-eskb") == 0 && i + 2 < argc) {
            const char* out_path = argv[++i];
            const char* in_path = argv[++i];
            std::ifstream ifs(in_path);
            if (!ifs) {
                std::cerr << "eshkol-portable: cannot open " << in_path << "\n";
                return 1;
            }
            std::ostringstream oss;
            oss << ifs.rdbuf();
            std::vector<uint8_t> eskb;
            std::string err;
            if (!lower_source_to_eskb(oss.str(), eskb, err)) {
                std::cerr << "eshkol-portable error: " << err << "\n";
                return 1;
            }
            std::ofstream ofs(out_path, std::ios::binary);
            ofs.write(reinterpret_cast<const char*>(eskb.data()), static_cast<std::streamsize>(eskb.size()));
            return ofs.good() ? 0 : 1;
        }
    }

    std::cout << "eshkol-portable (LLVM-free ADR-0067 Phase 1 build)\n"
              << "Usage: eshkol-portable [--describe|--doc NAME|--doc-search Q|--spec TOPIC|--doc-pack-hash] [--json]\n"
              << "       eshkol-portable -e '<expr>'\n"
              << "       eshkol-portable --hir-lower-eskb <out.eskb> <in.esk>\n";
    return 0;
}
