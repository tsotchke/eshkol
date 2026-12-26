//
// Copyright (C) tsotchke
//
// SPDX-License-Identifier: MIT
//
// Internal shared declarations for lib/repl/repl_jit*.cpp translation units.
//

#ifndef ESHKOL_REPL_JIT_INTERNAL_H
#define ESHKOL_REPL_JIT_INTERNAL_H

#include "repl_jit.h"
#include <eshkol/eshkol.h>
#include <eshkol/llvm_backend.h>
#include <eshkol/platform_runtime.h>
#include <llvm/ExecutionEngine/Orc/JITTargetMachineBuilder.h>
#include <set>
#include <string>
#include <vector>

extern "C" void eshkol_build_quoted_datum_sret(
    eshkol_tagged_value_t* out, arena_t* arena, const uint8_t* data, uint64_t len);

extern "C" void eshkol_repl_register_sexpr(const char* name, uint64_t sexpr_ptr);

namespace eshkol {
namespace repl_detail {

void configure_jit_target_machine_builder(
    llvm::orc::JITTargetMachineBuilder& builder, int opt_level = 0);

std::set<std::string>& loaded_modules();

std::string strip_repl_version_suffix(const std::string& vname);

std::vector<eshkol_ast_t> parseAllAstsFromString(const std::string& content);

std::string resolveModulePath(
    const std::string& module_name,
    const std::string& base_dir = platform::current_requiring_directory());

} // namespace repl_detail

class ScopedSourceContext {
public:
    ScopedSourceContext(const std::string& path, const std::string& text)
        : previous_path_(eshkol_get_source_context_path())
        , previous_text_(eshkol_get_source_context_text())
        , previous_parse_path_(eshkol_get_parse_source_context())
        , requiring_file_(path)
    {
        eshkol_set_source_context(path.c_str(), text.c_str());
    }

    ~ScopedSourceContext() {
        eshkol_set_source_context(previous_path_.c_str(), previous_text_.c_str());
        eshkol_set_parse_source_context(previous_parse_path_.c_str());
    }

    ScopedSourceContext(const ScopedSourceContext&) = delete;
    ScopedSourceContext& operator=(const ScopedSourceContext&) = delete;

private:
    std::string previous_path_;
    std::string previous_text_;
    std::string previous_parse_path_;
    platform::ScopedRequiringFile requiring_file_;
};

} // namespace eshkol

#endif // ESHKOL_REPL_JIT_INTERNAL_H
