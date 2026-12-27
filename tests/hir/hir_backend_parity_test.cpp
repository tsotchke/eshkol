/*
 * hir_backend_parity_test.cpp — Verifies ADR-0004 dual-backend HIR lowering:
 *   Surface AST -> HirElaborator -> HirVerifier -> HirEraser
 *     ├── HirLowerLLVM (llvm::verifyModule verified LLVM 21 IR)
 *     └── HirLowerVM   (ESKB v2 container with valid magic/version/flags/CRC-32)
 *
 * Copyright (C) tsotchke
 * SPDX-License-Identifier: MIT
 */

#include <eshkol/hir/hir.h>
#include <eshkol/hir/hir_lower_llvm.h>
#include <eshkol/hir/hir_lower_vm.h>
#include "../../lib/backend/eskb_format.h"

#include <cstdio>
#include <cstring>

using namespace eshkol::hir;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* msg) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s\n", msg);
    }
}

uint32_t read_u32_le(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

uint32_t crc32_ieee(const uint8_t* data, size_t len) {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        crc ^= data[i];
        for (int b = 0; b < 8; ++b) {
            crc = (crc >> 1) ^ (0xEDB88320u & (0u - (crc & 1u)));
        }
    }
    return ~crc;
}

}  // namespace

int main() {
    /* Build AST for: (let ((x (owned 7))) (if (< (move x) 10) (+ 40 2) 0)) */
    eshkol_ast_t lit7{};   lit7.type = ESHKOL_INT64; lit7.int64_val = 7;  lit7.node_id = 0xE5000101u;
    eshkol_ast_t lit10{};  lit10.type = ESHKOL_INT64; lit10.int64_val = 10; lit10.node_id = 0xE5000102u;
    eshkol_ast_t lit40{};  lit40.type = ESHKOL_INT64; lit40.int64_val = 40; lit40.node_id = 0xE5000103u;
    eshkol_ast_t lit2{};   lit2.type = ESHKOL_INT64; lit2.int64_val = 2;  lit2.node_id = 0xE5000104u;
    eshkol_ast_t lit0{};   lit0.type = ESHKOL_INT64; lit0.int64_val = 0;  lit0.node_id = 0xE5000105u;

    eshkol_ast_t owned7{};
    owned7.type = ESHKOL_OP;
    owned7.node_id = 0xE5000106u;
    owned7.operation.op = ESHKOL_OWNED_OP;
    owned7.operation.owned_op.value = &lit7;

    eshkol_ast_t x_var{}; x_var.type = ESHKOL_VAR; x_var.variable.id = const_cast<char*>("x"); x_var.node_id = 0xE5000107u;
    eshkol_ast_t bind_x{}; bind_x.type = ESHKOL_CONS; bind_x.cons_cell.car = &x_var; bind_x.cons_cell.cdr = &owned7; bind_x.node_id = 0xE5000108u;

    eshkol_ast_t move_x{};
    move_x.type = ESHKOL_OP;
    move_x.node_id = 0xE5000109u;
    move_x.operation.op = ESHKOL_MOVE_OP;
    move_x.operation.move_op.value = &x_var;

    eshkol_ast_t lt_fn{}; lt_fn.type = ESHKOL_VAR; lt_fn.variable.id = const_cast<char*>("<");
    eshkol_ast_t lt_args[2] = {move_x, lit10};
    eshkol_ast_t lt_call{};
    lt_call.type = ESHKOL_OP;
    lt_call.node_id = 0xE500010Au;
    lt_call.operation.op = ESHKOL_CALL_OP;
    lt_call.operation.call_op.func = &lt_fn;
    lt_call.operation.call_op.variables = lt_args;
    lt_call.operation.call_op.num_vars = 2;

    eshkol_ast_t add_fn{}; add_fn.type = ESHKOL_VAR; add_fn.variable.id = const_cast<char*>("+");
    eshkol_ast_t add_args[2] = {lit40, lit2};
    eshkol_ast_t add_call{};
    add_call.type = ESHKOL_OP;
    add_call.node_id = 0xE500010Bu;
    add_call.operation.op = ESHKOL_CALL_OP;
    add_call.operation.call_op.func = &add_fn;
    add_call.operation.call_op.variables = add_args;
    add_call.operation.call_op.num_vars = 2;

    eshkol_ast_t if_args[3] = {lt_call, add_call, lit0};
    eshkol_ast_t if_node{};
    if_node.type = ESHKOL_OP;
    if_node.node_id = 0xE500010Cu;
    if_node.operation.op = ESHKOL_IF_OP;
    if_node.operation.call_op.variables = if_args;
    if_node.operation.call_op.num_vars = 3;

    eshkol_ast_t let_node{};
    let_node.type = ESHKOL_OP;
    let_node.node_id = 0xE500010Du;
    let_node.operation.op = ESHKOL_LET_OP;
    let_node.operation.let_op.bindings = &bind_x;
    let_node.operation.let_op.num_bindings = 1;
    let_node.operation.let_op.body = &if_node;

    /* Elaborate -> Verify -> Erase */
    HirElaborator elab;
    HirModule typed = elab.elaborate({let_node});
    HirVerifier verifier;
    check(verifier.verify(typed).ok, "typed HIR verifies cleanly");

    /* Both lowerers must refuse unerased HIR */
    HirLowerLLVM llvm_lower;
    HirLowerVM vm_lower;
    check(!llvm_lower.lower_to_ir(typed).ok, "HirLowerLLVM refuses unerased HIR");
    check(!vm_lower.lower_to_eskb(typed).ok, "HirLowerVM refuses unerased HIR");

    HirEraser eraser;
    HirModule erased = eraser.erase(typed);

    /* Backend 1: Direct LLVM 21 IR lowering + llvm::verifyModule */
    HirLowerLLVMResult lres = llvm_lower.lower_to_ir(erased, "hir_parity_mod");
    check(lres.ok, "HirLowerLLVM succeeds and passes llvm::verifyModule");
    check(lres.functions_emitted == 1, "emits eshkol_hir_main function");
    check(lres.ir_text.find("define i64 @eshkol_hir_main()") != std::string::npos,
          "LLVM IR defines eshkol_hir_main()");
    check(lres.ir_text.find("icmp slt i64") != std::string::npos, "LLVM IR lowers < to icmp slt");
    check(lres.ir_text.find("phi i64") != std::string::npos, "LLVM IR lowers if to SSA phi");

    /* Backend 2: Direct ESKB v2 VM bytecode lowering */
    HirLowerVMResult vres = vm_lower.lower_to_eskb(erased);
    check(vres.ok, "HirLowerVM succeeds");
    check(vres.eskb_bytes.size() > 16u, "ESKB output larger than 16-byte header");
    check(read_u32_le(vres.eskb_bytes.data() + 0) == ESKB_MAGIC, "ESKB magic == ESKB");
    check(read_u32_le(vres.eskb_bytes.data() + 4) == ESKB_VERSION, "ESKB version == 2");
    check(eskb_flags_valid(read_u32_le(vres.eskb_bytes.data() + 8)) != 0, "ESKB flags valid");
    const uint32_t expected_crc = crc32_ieee(vres.eskb_bytes.data() + 16, vres.eskb_bytes.size() - 16);
    check(read_u32_le(vres.eskb_bytes.data() + 12) == expected_crc, "ESKB CRC-32 verified");
    check(vres.constant_count >= 4u && vres.instruction_count >= 10u,
          "ESKB contains lowered constants and bytecode instructions");

    /* Test 2: User-defined function + direct call: (define (square n) (* n n)) (square 6) */
    {
        eshkol_ast_t param_n{}; param_n.type = ESHKOL_VAR; param_n.variable.id = const_cast<char*>("n"); param_n.node_id = 0xE5000201u;
        eshkol_ast_t mul_fn{};  mul_fn.type = ESHKOL_VAR;  mul_fn.variable.id = const_cast<char*>("*");
        eshkol_ast_t mul_args[2] = {param_n, param_n};
        eshkol_ast_t mul_call{};
        mul_call.type = ESHKOL_OP;
        mul_call.node_id = 0xE5000202u;
        mul_call.operation.op = ESHKOL_CALL_OP;
        mul_call.operation.call_op.func = &mul_fn;
        mul_call.operation.call_op.variables = mul_args;
        mul_call.operation.call_op.num_vars = 2;

        eshkol_ast_t def_sq{};
        def_sq.type = ESHKOL_OP;
        def_sq.node_id = 0xE5000203u;
        def_sq.operation.op = ESHKOL_DEFINE_OP;
        def_sq.operation.define_op.name = const_cast<char*>("square");
        def_sq.operation.define_op.is_function = 1;
        def_sq.operation.define_op.parameters = &param_n;
        def_sq.operation.define_op.num_params = 1;
        def_sq.operation.define_op.value = &mul_call;

        eshkol_ast_t sq_fn{}; sq_fn.type = ESHKOL_VAR; sq_fn.variable.id = const_cast<char*>("square");
        eshkol_ast_t lit6{};  lit6.type = ESHKOL_INT64; lit6.int64_val = 6; lit6.node_id = 0xE5000204u;
        eshkol_ast_t call_sq{};
        call_sq.type = ESHKOL_OP;
        call_sq.node_id = 0xE5000205u;
        call_sq.operation.op = ESHKOL_CALL_OP;
        call_sq.operation.call_op.func = &sq_fn;
        call_sq.operation.call_op.variables = &lit6;
        call_sq.operation.call_op.num_vars = 1;

        HirElaborator elab2;
        HirModule m2 = elab2.elaborate({def_sq, call_sq});
        check(verifier.verify(m2).ok, "function define + call HIR verifies");
        HirModule e2 = eraser.erase(m2);
        HirLowerLLVMResult l2 = llvm_lower.lower_to_ir(e2, "hir_fn_mod");
        check(l2.ok && l2.functions_emitted == 2, "HirLowerLLVM emits both @square and @eshkol_hir_main");
        check(l2.ir_text.find("define internal i64 @square(i64 %n)") != std::string::npos,
              "LLVM IR defines @square(i64 %n)");
        check(l2.ir_text.find("call i64 @square(i64 6)") != std::string::npos,
              "LLVM IR emits direct call i64 @square(i64 6)");
        HirLowerVMResult v2 = vm_lower.lower_to_eskb(e2);
        check(v2.ok && read_u32_le(v2.eskb_bytes.data()) == ESKB_MAGIC,
              "HirLowerVM lowers function define + call to valid ESKB v2");
    }

    std::printf("%s: hir_backend_parity_test (passed=%d failed=%d)\n",
                g_fail == 0 ? "PASS" : "FAIL", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
