/*
 * interop_emit_test.cpp — Verifies C11 header & Fortran 2008 ISO_C_BINDING
 * module emission from `.eski` ModuleInterface (ADR-0066 Phase 6).
 */
#include <eshkol/frontend/interop_emit.h>

#include <cstdio>
#include <string>

using namespace eshkol::frontend;

namespace {

int g_passed = 0;
int g_failed = 0;

void check(bool cond, const char* name) {
    if (cond) {
        std::printf("PASS: %s\n", name);
        ++g_passed;
    } else {
        std::printf("FAIL: %s\n", name);
        ++g_failed;
    }
}

}  // namespace

int main() {
    ModuleInterface iface;
    iface.module_name = "core.numerics.daxpy";
    EskiExportSymbol sym;
    sym.name = "daxpy-kernel";
    sym.physical_name = "eshkol_daxpy_kernel";
    sym.worker_name = "eshkol_daxpy_kernel_f64";
    sym.arity = 2;
    sym.type_signature = "(-> Float64 Float64 Float64)";
    iface.exports.push_back(sym);

    const std::string c_hdr = emitCHeaderFromInterface(iface);
    check(c_hdr.find("#ifndef ESHKOL_MOD_CORE_NUMERICS_DAXPY_H") != std::string::npos,
          "c-header-include-guard");
    check(c_hdr.find("#include <eshkol/core/tensor_view.h>") != std::string::npos,
          "c-header-includes-tensor-view");
    check(c_hdr.find("eshkol_tagged_value_t eshkol_daxpy_kernel(eshkol_tagged_value_t arg0, eshkol_tagged_value_t arg1);") != std::string::npos,
          "c-header-declares-exported-fn");

    const std::string f90 = emitFortranModuleFromInterface(iface);
    check(f90.find("module eshkol_core_numerics_daxpy") != std::string::npos,
          "fortran-module-name");
    check(f90.find("use, intrinsic :: iso_c_binding") != std::string::npos,
          "fortran-uses-iso-c-binding");
    check(f90.find("type, bind(C) :: eshkol_tensor_view_c") != std::string::npos,
          "fortran-declares-tensor-view-c");
    check(f90.find("bind(C, name=\"eshkol_daxpy_kernel_f64\")") != std::string::npos,
          "fortran-binds-unboxed-worker-symbol");

    std::printf("Results: %d passed, %d failed\n", g_passed, g_failed);
    if (g_failed == 0) {
        std::printf("RESULT: PASS\n");
        return 0;
    }
    std::printf("RESULT: FAIL\n");
    return 1;
}
