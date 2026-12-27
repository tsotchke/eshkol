// Extracted modular LLVM codegen translation unit (zero behavior change).
#include "llvm_codegen_tu_prelude.h"

#ifdef ESHKOL_LLVM_BACKEND_ENABLED

eshkol_ast_t* EshkolLLVMCodeGen::differentiateOperationSymbolic(const eshkol_operations_t* op, const char* var) {
        if (!op) return eshkol_make_int_ast(0);

        // Handle lambda: differentiate the body expression
        if (op->op == ESHKOL_LAMBDA_OP && op->lambda_op.body) {
            return buildSymbolicDerivative(op->lambda_op.body, var);
        }

        if (op->op != ESHKOL_CALL_OP) {
            return eshkol_make_int_ast(0);
        }
        
        if (!op->call_op.func || op->call_op.func->type != ESHKOL_VAR ||
            !op->call_op.func->variable.id) {
            return eshkol_make_int_ast(0);
        }
        
        const char* func_name = op->call_op.func->variable.id;
        
        // ADDITION RULE: d/dx(f + g) = f' + g'
        if (strcmp(func_name, "+") == 0 && op->call_op.num_vars >= 2) {
            eshkol_ast_t* result = buildSymbolicDerivative(&op->call_op.variables[0], var);
            
            for (uint64_t i = 1; i < op->call_op.num_vars; i++) {
                eshkol_ast_t* term = buildSymbolicDerivative(&op->call_op.variables[i], var);
                
                // Simplification: skip adding 0
                if (isConstantZero(term)) {
                    continue;
                } else if (isConstantZero(result)) {
                    result = term;
                } else {
                    result = eshkol_make_binary_op_ast("+", result, term);
                }
            }
            return result;
        }
        
        // SUBTRACTION RULE: d/dx(f - g) = f' - g'
        if (strcmp(func_name, "-") == 0 && op->call_op.num_vars == 2) {
            eshkol_ast_t* f_prime = buildSymbolicDerivative(&op->call_op.variables[0], var);
            eshkol_ast_t* g_prime = buildSymbolicDerivative(&op->call_op.variables[1], var);
            
            // Simplification: f' - 0 = f'
            if (isConstantZero(g_prime)) return f_prime;
            // Simplification: 0 - g' = -g' (would need negation)
            if (isConstantZero(f_prime)) {
                return eshkol_make_unary_call_ast("-", g_prime);
            }
            
            return eshkol_make_binary_op_ast("-", f_prime, g_prime);
        }
        
        // PRODUCT RULE: d/dx(f * g) = f'*g + f*g'
        if (strcmp(func_name, "*") == 0 && op->call_op.num_vars == 2) {
            const eshkol_ast_t* f = &op->call_op.variables[0];
            const eshkol_ast_t* g = &op->call_op.variables[1];
            
            // SPECIAL CASE: d/dx(c * x) = c (constant * variable)
            if (isConstant(f) && isVariable(g, var)) {
                return eshkol_copy_ast(f);
            }
            if (isVariable(f, var) && isConstant(g)) {
                return eshkol_copy_ast(g);
            }
            
            // SPECIAL CASE: d/dx(x * x) = 2*x (simplified)
            if (isVariable(f, var) && isVariable(g, var)) {
                // Return '(* 2 x) as S-expression
                return eshkol_make_binary_op_ast("*",
                    eshkol_make_int_ast(2),
                    eshkol_make_var_ast(var));
            }
            
            // GENERAL CASE: f'*g + f*g'
            eshkol_ast_t* f_prime = buildSymbolicDerivative(f, var);
            eshkol_ast_t* g_prime = buildSymbolicDerivative(g, var);
            
            // Simplification: 0*g + f*0 = 0
            if (isConstantZero(f_prime) && isConstantZero(g_prime)) {
                return eshkol_make_int_ast(0);
            }
            // Simplification: 0*g + f*g' = f*g'
            if (isConstantZero(f_prime)) {
                return eshkol_make_binary_op_ast("*", eshkol_copy_ast(f), g_prime);
            }
            // Simplification: f'*g + f*0 = f'*g
            if (isConstantZero(g_prime)) {
                return eshkol_make_binary_op_ast("*", f_prime, eshkol_copy_ast(g));
            }
            
            eshkol_ast_t* term1 = eshkol_make_binary_op_ast("*", f_prime, eshkol_copy_ast(g));
            eshkol_ast_t* term2 = eshkol_make_binary_op_ast("*", eshkol_copy_ast(f), g_prime);
            return eshkol_make_binary_op_ast("+", term1, term2);
        }

        // N-ARY PRODUCT RULE: differentiate a balanced product tree.  The
        // parser accepts variadic `*`; do not let valid empty, unary, or
        // 3+-factor products fall through to the default zero derivative.
        if (strcmp(func_name, "*") == 0) {
            const uint64_t count = op->call_op.num_vars;
            if (count == 0) return eshkol_make_int_ast(0); // d/dx(1)
            if (count == 1) return buildSymbolicDerivative(
                &op->call_op.variables[0], var);
            const auto& factors = op->call_op.variables;
            std::function<eshkol_ast_t*(uint64_t, uint64_t)> product =
                [&](uint64_t start, uint64_t length) -> eshkol_ast_t* {
                    if (length == 1) return eshkol_copy_ast(&factors[start]);
                    uint64_t left_length = length / 2;
                    eshkol_ast_t* left = product(start, left_length);
                    eshkol_ast_t* right = product(start + left_length,
                                                  length - left_length);
                    return eshkol_make_binary_op_ast("*", left, right);
                };
            // The temporary balanced tree is arena-owned. Reuse the existing
            // binary product rule recursively so its simplifications and
            // lifetime behavior remain identical to the binary path.
            return buildSymbolicDerivative(product(0, count), var);
        }
        
        // QUOTIENT RULE: d/dx(f / g) = (f'*g - f*g') / g²
        if (strcmp(func_name, "/") == 0 && op->call_op.num_vars == 2) {
            const eshkol_ast_t* f = &op->call_op.variables[0];
            const eshkol_ast_t* g = &op->call_op.variables[1];
            
            eshkol_ast_t* f_prime = buildSymbolicDerivative(f, var);
            eshkol_ast_t* g_prime = buildSymbolicDerivative(g, var);
            
            // Build: (f'*g - f*g') / g²
            eshkol_ast_t* f_prime_g = eshkol_make_binary_op_ast("*", f_prime, eshkol_copy_ast(g));
            eshkol_ast_t* f_g_prime = eshkol_make_binary_op_ast("*", eshkol_copy_ast(f), g_prime);
            eshkol_ast_t* numerator = eshkol_make_binary_op_ast("-", f_prime_g, f_g_prime);
            eshkol_ast_t* g_squared = eshkol_make_binary_op_ast("*", eshkol_copy_ast(g), eshkol_copy_ast(g));
            
            return eshkol_make_binary_op_ast("/", numerator, g_squared);
        }
        
        // CHAIN RULE: d/dx(sin(f)) = cos(f) * f'
        if (strcmp(func_name, "sin") == 0 && op->call_op.num_vars == 1) {
            const eshkol_ast_t* f = &op->call_op.variables[0];
            eshkol_ast_t* f_prime = buildSymbolicDerivative(f, var);
            eshkol_ast_t* cos_f = eshkol_make_unary_call_ast("cos", eshkol_copy_ast(f));
            
            // Special case: d/dx(sin(x)) = cos(x) (not cos(x)*1)
            if (isConstantOne(f_prime)) {
                return cos_f;
            }
            
            return eshkol_make_binary_op_ast("*", cos_f, f_prime);
        }
        
        // CHAIN RULE: d/dx(cos(f)) = -sin(f) * f'
        if (strcmp(func_name, "cos") == 0 && op->call_op.num_vars == 1) {
            const eshkol_ast_t* f = &op->call_op.variables[0];
            eshkol_ast_t* f_prime = buildSymbolicDerivative(f, var);
            eshkol_ast_t* sin_f = eshkol_make_unary_call_ast("sin", eshkol_copy_ast(f));
            eshkol_ast_t* neg_sin_f = eshkol_make_unary_call_ast("-", sin_f);
            
            // Special case: d/dx(cos(x)) = -sin(x) (not -sin(x)*1)
            if (isConstantOne(f_prime)) {
                return neg_sin_f;
            }
            
            return eshkol_make_binary_op_ast("*", neg_sin_f, f_prime);
        }
        
        // CHAIN RULE: d/dx(exp(f)) = exp(f) * f'
        if (strcmp(func_name, "exp") == 0 && op->call_op.num_vars == 1) {
            const eshkol_ast_t* f = &op->call_op.variables[0];
            eshkol_ast_t* f_prime = buildSymbolicDerivative(f, var);
            eshkol_ast_t* exp_f = eshkol_make_unary_call_ast("exp", eshkol_copy_ast(f));
            
            // Special case: d/dx(exp(x)) = exp(x)
            if (isConstantOne(f_prime)) {
                return exp_f;
            }
            
            return eshkol_make_binary_op_ast("*", exp_f, f_prime);
        }
        
        // CHAIN RULE: d/dx(log(f)) = f' / f
        if (strcmp(func_name, "log") == 0 && op->call_op.num_vars == 1) {
            const eshkol_ast_t* f = &op->call_op.variables[0];
            eshkol_ast_t* f_prime = buildSymbolicDerivative(f, var);
            
            // Special case: d/dx(log(x)) = 1/x
            if (isConstantOne(f_prime)) {
                return eshkol_make_binary_op_ast("/", eshkol_make_int_ast(1), eshkol_copy_ast(f));
            }
            
            return eshkol_make_binary_op_ast("/", f_prime, eshkol_copy_ast(f));
        }
        
        // POWER RULE: d/dx(f^n) = n * f^(n-1) * f' (constant exponent)
        if ((strcmp(func_name, "pow") == 0 || strcmp(func_name, "expt") == 0) && op->call_op.num_vars == 2) {
            const eshkol_ast_t* f = &op->call_op.variables[0];
            const eshkol_ast_t* n = &op->call_op.variables[1];
            
            // Only handle constant exponents
            if (isConstant(n)) {
                eshkol_ast_t* f_prime = buildSymbolicDerivative(f, var);
                
                // Build: n * f^(n-1) * f'
                eshkol_ast_t* n_minus_1 = nullptr;
                if (n->type == ESHKOL_INT64) {
                    n_minus_1 = eshkol_make_int_ast(n->int64_val - 1);
                } else {
                    n_minus_1 = eshkol_make_double_ast(n->double_val - 1.0);
                }
                
                eshkol_ast_t* f_power = eshkol_make_binary_op_ast("pow", eshkol_copy_ast(f), n_minus_1);
                eshkol_ast_t* n_times_power = eshkol_make_binary_op_ast("*", eshkol_copy_ast(n), f_power);
                
                // Special case: f'=1, simplify to n * f^(n-1)
                if (isConstantOne(f_prime)) {
                    return n_times_power;
                }
                
                return eshkol_make_binary_op_ast("*", n_times_power, f_prime);
            }
        }
        
        // SQRT RULE: d/dx(sqrt(f)) = f' / (2*sqrt(f))
        if (strcmp(func_name, "sqrt") == 0 && op->call_op.num_vars == 1) {
            const eshkol_ast_t* f = &op->call_op.variables[0];
            eshkol_ast_t* f_prime = buildSymbolicDerivative(f, var);
            
            // Build: f' / (2*sqrt(f))
            eshkol_ast_t* sqrt_f = eshkol_make_unary_call_ast("sqrt", eshkol_copy_ast(f));
            eshkol_ast_t* two_sqrt_f = eshkol_make_binary_op_ast("*", eshkol_make_int_ast(2), sqrt_f);
            
            // Special case: f'=1, simplify to 1 / (2*sqrt(f))
            if (isConstantOne(f_prime)) {
                return eshkol_make_binary_op_ast("/", eshkol_make_int_ast(1), two_sqrt_f);
            }
            
            return eshkol_make_binary_op_ast("/", f_prime, two_sqrt_f);
        }
        
        // TAN RULE: d/dx(tan(f)) = f' / cos²(f)  = f' * (1 + tan²(f))
        if (strcmp(func_name, "tan") == 0 && op->call_op.num_vars == 1) {
            const eshkol_ast_t* f = &op->call_op.variables[0];
            eshkol_ast_t* f_prime = buildSymbolicDerivative(f, var);

            // Build: f' * (1 + tan²(f))  ≡  f' / cos²(f)
            eshkol_ast_t* cos_f = eshkol_make_unary_call_ast("cos", eshkol_copy_ast(f));
            eshkol_ast_t* cos_sq = eshkol_make_binary_op_ast("*", cos_f, eshkol_make_unary_call_ast("cos", eshkol_copy_ast(f)));

            if (isConstantOne(f_prime)) {
                return eshkol_make_binary_op_ast("/", eshkol_make_int_ast(1), cos_sq);
            }
            return eshkol_make_binary_op_ast("/", f_prime, cos_sq);
        }

        // ASIN RULE: d/dx(asin(f)) = f' / sqrt(1 - f²)
        if (strcmp(func_name, "asin") == 0 && op->call_op.num_vars == 1) {
            const eshkol_ast_t* f = &op->call_op.variables[0];
            eshkol_ast_t* f_prime = buildSymbolicDerivative(f, var);

            // Build: f' / sqrt(1 - f²)
            eshkol_ast_t* f_sq = eshkol_make_binary_op_ast("*", eshkol_copy_ast(f), eshkol_copy_ast(f));
            eshkol_ast_t* one_minus_f_sq = eshkol_make_binary_op_ast("-", eshkol_make_int_ast(1), f_sq);
            eshkol_ast_t* denom = eshkol_make_unary_call_ast("sqrt", one_minus_f_sq);

            if (isConstantOne(f_prime)) {
                return eshkol_make_binary_op_ast("/", eshkol_make_int_ast(1), denom);
            }
            return eshkol_make_binary_op_ast("/", f_prime, denom);
        }

        // ACOS RULE: d/dx(acos(f)) = -f' / sqrt(1 - f²)
        if (strcmp(func_name, "acos") == 0 && op->call_op.num_vars == 1) {
            const eshkol_ast_t* f = &op->call_op.variables[0];
            eshkol_ast_t* f_prime = buildSymbolicDerivative(f, var);

            // Build: -f' / sqrt(1 - f²)
            eshkol_ast_t* f_sq = eshkol_make_binary_op_ast("*", eshkol_copy_ast(f), eshkol_copy_ast(f));
            eshkol_ast_t* one_minus_f_sq = eshkol_make_binary_op_ast("-", eshkol_make_int_ast(1), f_sq);
            eshkol_ast_t* denom = eshkol_make_unary_call_ast("sqrt", one_minus_f_sq);
            eshkol_ast_t* neg_f_prime = eshkol_make_binary_op_ast("-", eshkol_make_int_ast(0), f_prime);

            if (isConstantOne(f_prime)) {
                return eshkol_make_binary_op_ast("/", eshkol_make_int_ast(-1), denom);
            }
            return eshkol_make_binary_op_ast("/", neg_f_prime, denom);
        }

        // ATAN RULE: d/dx(atan(f)) = f' / (1 + f²)
        if (strcmp(func_name, "atan") == 0 && op->call_op.num_vars == 1) {
            const eshkol_ast_t* f = &op->call_op.variables[0];
            eshkol_ast_t* f_prime = buildSymbolicDerivative(f, var);

            // Build: f' / (1 + f²)
            eshkol_ast_t* f_sq = eshkol_make_binary_op_ast("*", eshkol_copy_ast(f), eshkol_copy_ast(f));
            eshkol_ast_t* one_plus_f_sq = eshkol_make_binary_op_ast("+", eshkol_make_int_ast(1), f_sq);

            if (isConstantOne(f_prime)) {
                return eshkol_make_binary_op_ast("/", eshkol_make_int_ast(1), one_plus_f_sq);
            }
            return eshkol_make_binary_op_ast("/", f_prime, one_plus_f_sq);
        }

        // SINH RULE: d/dx(sinh(f)) = f' * cosh(f)
        if (strcmp(func_name, "sinh") == 0 && op->call_op.num_vars == 1) {
            const eshkol_ast_t* f = &op->call_op.variables[0];
            eshkol_ast_t* f_prime = buildSymbolicDerivative(f, var);

            eshkol_ast_t* cosh_f = eshkol_make_unary_call_ast("cosh", eshkol_copy_ast(f));

            if (isConstantOne(f_prime)) {
                return cosh_f;
            }
            return eshkol_make_binary_op_ast("*", cosh_f, f_prime);
        }

        // COSH RULE: d/dx(cosh(f)) = f' * sinh(f)
        if (strcmp(func_name, "cosh") == 0 && op->call_op.num_vars == 1) {
            const eshkol_ast_t* f = &op->call_op.variables[0];
            eshkol_ast_t* f_prime = buildSymbolicDerivative(f, var);

            eshkol_ast_t* sinh_f = eshkol_make_unary_call_ast("sinh", eshkol_copy_ast(f));

            if (isConstantOne(f_prime)) {
                return sinh_f;
            }
            return eshkol_make_binary_op_ast("*", sinh_f, f_prime);
        }

        // TANH RULE: d/dx(tanh(f)) = f' * (1 - tanh²(f))  ≡  f' / cosh²(f)
        if (strcmp(func_name, "tanh") == 0 && op->call_op.num_vars == 1) {
            const eshkol_ast_t* f = &op->call_op.variables[0];
            eshkol_ast_t* f_prime = buildSymbolicDerivative(f, var);

            // Build: f' / cosh²(f)
            eshkol_ast_t* cosh_f = eshkol_make_unary_call_ast("cosh", eshkol_copy_ast(f));
            eshkol_ast_t* cosh_sq = eshkol_make_binary_op_ast("*", cosh_f, eshkol_make_unary_call_ast("cosh", eshkol_copy_ast(f)));

            if (isConstantOne(f_prime)) {
                return eshkol_make_binary_op_ast("/", eshkol_make_int_ast(1), cosh_sq);
            }
            return eshkol_make_binary_op_ast("/", f_prime, cosh_sq);
        }

        // ABS RULE: d/dx(abs(f)) = f' * f / abs(f)  (i.e., f' * sign(f))
        if (strcmp(func_name, "abs") == 0 && op->call_op.num_vars == 1) {
            const eshkol_ast_t* f = &op->call_op.variables[0];
            eshkol_ast_t* f_prime = buildSymbolicDerivative(f, var);

            // Build: f' * f / abs(f)  (signum via f/|f|)
            eshkol_ast_t* abs_f = eshkol_make_unary_call_ast("abs", eshkol_copy_ast(f));
            eshkol_ast_t* sign_f = eshkol_make_binary_op_ast("/", eshkol_copy_ast(f), abs_f);

            if (isConstantOne(f_prime)) {
                return sign_f;
            }
            return eshkol_make_binary_op_ast("*", f_prime, sign_f);
        }

        // ERF RULE: d/dx(erf(f)) = f' * (2/sqrt(pi)) * exp(-f²)
        if (strcmp(func_name, "erf") == 0 && op->call_op.num_vars == 1) {
            const eshkol_ast_t* f = &op->call_op.variables[0];
            eshkol_ast_t* f_prime = buildSymbolicDerivative(f, var);

            // Build: f' * (2/sqrt(pi)) * exp(-f²)
            // 2/sqrt(pi) ≈ 1.1283791670955126
            eshkol_ast_t* f_sq = eshkol_make_binary_op_ast("*", eshkol_copy_ast(f), eshkol_copy_ast(f));
            eshkol_ast_t* neg_f_sq = eshkol_make_binary_op_ast("-", eshkol_make_int_ast(0), f_sq);
            eshkol_ast_t* exp_neg_f_sq = eshkol_make_unary_call_ast("exp", neg_f_sq);
            eshkol_ast_t* two_over_sqrt_pi = eshkol_make_double_ast(1.1283791670955126);
            eshkol_ast_t* coeff_times_exp = eshkol_make_binary_op_ast("*", two_over_sqrt_pi, exp_neg_f_sq);

            if (isConstantOne(f_prime)) {
                return coeff_times_exp;
            }
            return eshkol_make_binary_op_ast("*", f_prime, coeff_times_exp);
        }

        // Unknown operation - return 0
        return eshkol_make_int_ast(0);
    }

bool EshkolLLVMCodeGen::tryEncodeQuotedDatum(const eshkol_ast_t* root,
                                             std::vector<uint8_t>& out) const {
        if (!root) return false;
        out.clear();

        auto push_u32 = [&](uint32_t v) {
            out.push_back(static_cast<uint8_t>(v & 0xFFu));
            out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
            out.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
            out.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
        };
        auto push_u64 = [&](uint64_t v) {
            push_u32(static_cast<uint32_t>(v & 0xFFFFFFFFu));
            push_u32(static_cast<uint32_t>((v >> 32) & 0xFFFFFFFFu));
        };
        auto emit_symbol = [&](const std::string& name) -> bool {
            const size_t len = name.size();
            if (len > UINT32_MAX - 1) return false;
            out.push_back(0x07);  // QD_SYMBOL
            push_u32(static_cast<uint32_t>(len));
            out.insert(out.end(),
                       reinterpret_cast<const uint8_t*>(name.c_str()),
                       reinterpret_cast<const uint8_t*>(name.c_str()) + len + 1);
            return true;
        };

        enum class WorkKind : uint8_t { Node, Op, Symbol };
        struct WorkItem {
            WorkKind kind;
            uint8_t op;
            const eshkol_ast_t* node;
            const char* sym;
        };
        std::vector<WorkItem> work;
        work.push_back({WorkKind::Node, 0, root, nullptr});

        while (!work.empty()) {
            const WorkItem item = work.back();
            work.pop_back();

            if (item.kind == WorkKind::Op) {
                out.push_back(item.op);
                continue;
            }
            if (item.kind == WorkKind::Symbol) {
                if (!item.sym || !emit_symbol(eshkol_syntax_source_name(item.sym))) return false;
                continue;
            }

            const eshkol_ast_t* ast = item.node;
            if (!ast) {
                out.push_back(0x00);  // QD_NULL
                continue;
            }
            switch (ast->type) {
                case ESHKOL_NULL:
                    out.push_back(0x00);  // QD_NULL
                    break;
                case ESHKOL_BOOL:
                    out.push_back(ast->int64_val ? 0x02 : 0x01);  // QD_BOOL_T / QD_BOOL_F
                    break;
                case ESHKOL_INT64:
                    out.push_back(0x03);  // QD_INT64
                    push_u64(static_cast<uint64_t>(ast->int64_val));
                    break;
                case ESHKOL_UINT64:
                    if (ast->int64_val == 0) {
                        out.push_back(0x00);  // QD_NULL
                    } else {
                        out.push_back(0x03);  // QD_INT64
                        push_u64(static_cast<uint64_t>(ast->int64_val));
                    }
                    break;
                case ESHKOL_DOUBLE: {
                    uint64_t bits = 0;
                    static_assert(sizeof(bits) == sizeof(ast->double_val));
                    std::memcpy(&bits, &ast->double_val, sizeof(bits));
                    out.push_back(0x04);  // QD_DOUBLE
                    push_u64(bits);
                    break;
                }
                case ESHKOL_CHAR:
                    out.push_back(0x05);  // QD_CHAR
                    push_u64(static_cast<uint64_t>(ast->int64_val));
                    break;
                case ESHKOL_STRING: {
                    const size_t slen = ast->str_val.size > 0 ? ast->str_val.size - 1 : 0;
                    if (slen > UINT32_MAX || (slen > 0 && !ast->str_val.ptr)) return false;
                    out.push_back(0x06);  // QD_STRING
                    push_u32(static_cast<uint32_t>(slen));
                    if (slen > 0) {
                        out.insert(out.end(),
                                   reinterpret_cast<const uint8_t*>(ast->str_val.ptr),
                                   reinterpret_cast<const uint8_t*>(ast->str_val.ptr) + slen);
                    }
                    break;
                }
                case ESHKOL_VAR:
                    if (!ast->variable.id) return false;
                    if (!emit_symbol(eshkol_syntax_source_name(ast->variable.id))) return false;
                    break;
                case ESHKOL_SYMBOL:
                    if (!ast->str_val.ptr) return false;
                    if (!emit_symbol(ast->str_val.ptr)) return false;
                    break;
                case ESHKOL_BIGNUM_LITERAL: {
                    if (!ast->str_val.ptr) return false;
                    const size_t slen = std::strlen(ast->str_val.ptr);
                    if (slen > UINT32_MAX) return false;
                    out.push_back(0x08);  // QD_BIGNUM
                    push_u32(static_cast<uint32_t>(slen));
                    out.insert(out.end(),
                               reinterpret_cast<const uint8_t*>(ast->str_val.ptr),
                               reinterpret_cast<const uint8_t*>(ast->str_val.ptr) + slen);
                    break;
                }
                case ESHKOL_OP: {
                    const eshkol_operations_t* op = &ast->operation;
                    if (op->op != ESHKOL_CALL_OP) return false;
                    if (isQuotedRationalLiteralDesugar(op) || isQuotedComplexLiteralDesugar(op))
                        return false;
                    if (op->call_op.func && op->call_op.func->type != ESHKOL_VAR)
                        return false;

                    const char* func_name =
                        (op->call_op.func && op->call_op.func->variable.id)
                            ? op->call_op.func->variable.id
                            : nullptr;
                    // Dotted pair: (cons car cdr)
                    if (func_name && std::strcmp(func_name, "cons") == 0 &&
                        op->call_op.num_vars == 2) {
                        work.push_back({WorkKind::Op, 0x0A, nullptr, nullptr});  // QD_PREPEND
                        work.push_back({WorkKind::Node, 0, &op->call_op.variables[0], nullptr});
                        work.push_back({WorkKind::Node, 0, &op->call_op.variables[1], nullptr});
                        break;
                    }

                    const bool has_head_sym =
                        func_name != nullptr && std::strcmp(func_name, "list") != 0;
                    const uint64_t total = op->call_op.num_vars + (has_head_sym ? 1u : 0u);
                    if (total == 0) {
                        out.push_back(0x00);  // QD_NULL
                        break;
                    }
                    if (total == 1) {
                        work.push_back({WorkKind::Op, 0x09, nullptr, nullptr});  // QD_CONS_NIL
                        if (has_head_sym) {
                            work.push_back({WorkKind::Symbol, 0, nullptr, func_name});
                        } else {
                            work.push_back({WorkKind::Node, 0, &op->call_op.variables[0], nullptr});
                        }
                        break;
                    }

                    // Multi-element list: emit QD_NULL, then elements right-to-left
                    // paired with QD_PREPEND so runtime stack depth stays O(1).
                    if (has_head_sym) {
                        work.push_back({WorkKind::Op, 0x0A, nullptr, nullptr});  // QD_PREPEND
                        work.push_back({WorkKind::Symbol, 0, nullptr, func_name});
                    }
                    for (uint64_t i = 0; i < op->call_op.num_vars; ++i) {
                        work.push_back({WorkKind::Op, 0x0A, nullptr, nullptr});  // QD_PREPEND
                        work.push_back({WorkKind::Node, 0, &op->call_op.variables[i], nullptr});
                    }
                    work.push_back({WorkKind::Op, 0x00, nullptr, nullptr});  // QD_NULL
                    break;
                }
                default:
                    return false;
            }
        }
        return !out.empty();
    }

Value* EshkolLLVMCodeGen::codegenQuotedDatumFromBytes(const std::vector<uint8_t>& bytes) {
        Value* arena_ptr = getArenaPtr();
        if (!arena_ptr) {
            eshkol_error("Arena not initialized for quoted datum construction");
            return packNullToTaggedValue();
        }
        Constant* byte_array = ConstantDataArray::get(
            *context, ArrayRef<uint8_t>(bytes.data(), bytes.size()));
        auto* data_global = new GlobalVariable(
            *module,
            byte_array->getType(),
            /*isConstant=*/true,
            GlobalValue::PrivateLinkage,
            byte_array,
            ".eshkol.quoted_datum");
        data_global->setUnnamedAddr(GlobalValue::UnnamedAddr::Global);
        data_global->setAlignment(Align(1));

        Type* ptr_ty = PointerType::getUnqual(*context);
        FunctionCallee build_fn = module->getOrInsertFunction(
            "eshkol_build_quoted_datum_sret",
            FunctionType::get(Type::getVoidTy(*context),
                              {ptr_ty, ptr_ty, ptr_ty, int64_type},
                              false));

        // Hoist the single SRET slot to the function entry block.
        Value* out_alloca = nullptr;
        {
            IRBuilderBase::InsertPoint saved = builder->saveIP();
            Function* fn = builder->GetInsertBlock()->getParent();
            if (fn && !fn->empty()) {
                BasicBlock& entry = fn->getEntryBlock();
                builder->SetInsertPoint(&entry, entry.begin());
            }
            out_alloca = builder->CreateAlloca(tagged_value_type, nullptr, "quoted_datum_out");
            builder->restoreIP(saved);
        }
        Value* data_ptr = builder->CreateBitCast(data_global, ptr_ty);
        builder->CreateCall(
            build_fn,
            {out_alloca, arena_ptr, data_ptr,
             ConstantInt::get(int64_type, static_cast<uint64_t>(bytes.size()))});
        return builder->CreateLoad(tagged_value_type, out_alloca, "quoted_datum_val");
    }

Value* EshkolLLVMCodeGen::codegenQuotedAST(const eshkol_ast_t* ast) {
        if (!ast) return packNullToTaggedValue();

        auto built = quoted_built_.find(ast);
        if (built != quoted_built_.end()) return built->second;

        if (quoted_flattening_ || !isQuotedListNode(ast))
            return codegenQuotedASTNode(ast);

        // Pre-order walk of the nested-list spine; reversing it puts every
        // node after all of its descendants.
        std::vector<const eshkol_ast_t*> order;
        std::vector<const eshkol_ast_t*> pending{ast};
        uint64_t total_elems = 0;
        while (!pending.empty()) {
            const eshkol_ast_t* node = pending.back();
            pending.pop_back();
            order.push_back(node);
            const eshkol_operations_t* op = &node->operation;
            total_elems += op->call_op.num_vars;
            for (int64_t i = (int64_t)op->call_op.num_vars - 1; i >= 0; --i) {
                const eshkol_ast_t* child = &op->call_op.variables[i];
                if (isQuotedListNode(child)) pending.push_back(child);
            }
        }

        // Large quoted data trees are materialized from a compact read-only
        // bytecode descriptor instead of emitting inline per-cons-cell IR.
        // WASM modules do not import eshkol_build_quoted_datum_sret from JS,
        // so fall back to inline cons-cell materialization for WASM targets.
        constexpr size_t kCompactQuotedDatumThreshold = 64;
        if (!wasm_codegen_ && !module->getTargetTriple().isWasm() &&
            (order.size() >= kCompactQuotedDatumThreshold ||
             total_elems >= kCompactQuotedDatumThreshold)) {
            std::vector<uint8_t> encoded;
            if (tryEncodeQuotedDatum(ast, encoded)) {
                return codegenQuotedDatumFromBytes(encoded);
            }
        }

        quoted_flattening_ = true;
        for (size_t i = order.size(); i-- > 0;)
            quoted_built_[order[i]] = codegenQuotedASTNode(order[i]);
        quoted_flattening_ = false;

        Value* result = quoted_built_[ast];
        quoted_built_.clear();
        return result;
    }

Value* EshkolLLVMCodeGen::codegenQuotedASTNode(const eshkol_ast_t* ast) {
        if (!ast) return packNullToTaggedValue();

        switch (ast->type) {
            case ESHKOL_INT64:
                // Return integer directly (not as list)
                return packInt64ToTaggedValue(
                    ConstantInt::get(int64_type, ast->int64_val),
                    true);

            case ESHKOL_DOUBLE:
                // Return double directly (not as list)
                return packDoubleToTaggedValue(
                    ConstantFP::get(double_type, ast->double_val));

            case ESHKOL_VAR:
                // Return symbol with HEAP_SUBTYPE_SYMBOL (distinct from strings)
                return packPtrToTaggedValue(
                    ctx_->internStringWithHeader(eshkol_syntax_source_name(ast->variable.id), HEAP_SUBTYPE_SYMBOL),
                    ESHKOL_VALUE_HEAP_PTR);

            case ESHKOL_BOOL:
                // Return boolean as proper BOOL type (NOT as string symbol!)
                // This ensures equal? works correctly when comparing quoted lists
                // containing booleans with computed lists containing booleans
                return packBoolToTaggedValue(
                    ConstantInt::get(int1_type, ast->int64_val ? 1 : 0));

            case ESHKOL_STRING:
                // Return string literal with header for HEAP_PTR
                return packPtrToTaggedValue(
                    ctx_->internStringWithHeader(
                        std::string(ast->str_val.ptr,
                                    ast->str_val.size > 0 ? ast->str_val.size - 1 : 0),
                        HEAP_SUBTYPE_STRING),
                    ESHKOL_VALUE_HEAP_PTR);

            case ESHKOL_CHAR:
                // Return character as proper ESHKOL_VALUE_CHAR
                // This is needed for list->string to work correctly on quoted char lists
                return packCharToTaggedValue(
                    ConstantInt::get(int64_type, ast->int64_val));

            case ESHKOL_OP:
                return codegenQuotedOperation(&ast->operation);

            case ESHKOL_NULL:
                // Empty list / null - return properly tagged NULL value
                return packNullToTaggedValue();

            case ESHKOL_SYMBOL:
                return packPtrToTaggedValue(
                    ctx_->internStringWithHeader(ast->str_val.ptr, HEAP_SUBTYPE_SYMBOL),
                    ESHKOL_VALUE_HEAP_PTR);

            case ESHKOL_UINT64:
                // Type 0 often represents empty/null in quoted data
                if (ast->int64_val == 0) {
                    return packNullToTaggedValue();
                }
                return packInt64ToTaggedValue(
                    ConstantInt::get(int64_type, ast->int64_val), true);

            case ESHKOL_BIGNUM_LITERAL: {
                // Integer literal too large for int64_t (parser.cpp stores the
                // decimal digits as a string). This arm was previously missing
                // entirely, so a quoted bignum fell into `default` below and
                // silently became null: `(car '(123456789012345678901234567890
                // 1))` returned `()` instead of the bignum, `(exact? '123...)`
                // returned #f, `(number->string '123...)` printed "0" (SW-163).
                //
                // Construct the SAME bignum heap object the evaluated path
                // builds for this literal (see the ESHKOL_BIGNUM_LITERAL case
                // in codegenAST/codegenTypedAST above) so a quoted bignum and
                // an evaluated bignum with identical digits are the same
                // runtime value, not merely equal-looking output.
                Value* arena_ptr = builder->CreateLoad(
                    PointerType::getUnqual(*context), global_arena,
                    "arena_for_quoted_bignum");
                Value* str_ptr = builder->CreateGlobalString(
                    ast->str_val.ptr, "quoted_bignum_lit_str");
                Value* str_len = ConstantInt::get(int64_type, strlen(ast->str_val.ptr));

                llvm::FunctionCallee bignum_fn = module->getOrInsertFunction(
                    "eshkol_bignum_from_string",
                    FunctionType::get(
                        PointerType::getUnqual(*context),
                        {PointerType::getUnqual(*context),   // arena_t*
                         PointerType::getUnqual(*context),   // const char*
                         int64_type},                        // size_t len
                        false));
                Value* bignum_ptr = builder->CreateCall(
                    bignum_fn, {arena_ptr, str_ptr, str_len}, "quoted_bignum_from_lit");
                return packPtrToTaggedValue(bignum_ptr, ESHKOL_VALUE_HEAP_PTR);
            }

            default:
                // Unknown type - return as symbol with type name
                eshkol_debug("codegenQuotedAST: unhandled type %d", ast->type);
                return packNullToTaggedValue();
        }
    }

Value* EshkolLLVMCodeGen::codegenQuotedOperation(const eshkol_operations_t* op) {
        if (!op) return packNullToTaggedValue();

        {
            enum class AstRoute {
                Call, LogicVar, Lambda, If, And, Or,
                Cond, Sequence, Let, Define, Quote, Tensor,
                Quasiquote, OtherOperations
            };
            switch (eshkol::routeAstOperation(op->op,
                eshkol::AstRouteGroup<AstRoute::Call, ESHKOL_CALL_OP>{},
                eshkol::AstRouteGroup<AstRoute::LogicVar, ESHKOL_LOGIC_VAR_OP>{},
                eshkol::AstRouteGroup<AstRoute::Lambda, ESHKOL_LAMBDA_OP>{},
                eshkol::AstRouteGroup<AstRoute::If, ESHKOL_IF_OP>{},
                eshkol::AstRouteGroup<AstRoute::And, ESHKOL_AND_OP>{},
                eshkol::AstRouteGroup<AstRoute::Or, ESHKOL_OR_OP>{},
                eshkol::AstRouteGroup<AstRoute::Cond, ESHKOL_COND_OP>{},
                eshkol::AstRouteGroup<AstRoute::Sequence, ESHKOL_SEQUENCE_OP>{},
                eshkol::AstRouteGroup<AstRoute::Let,
                    ESHKOL_LET_OP, ESHKOL_LET_STAR_OP, ESHKOL_LETREC_OP, ESHKOL_LETREC_STAR_OP
                >{},
                eshkol::AstRouteGroup<AstRoute::Define, ESHKOL_DEFINE_OP>{},
                eshkol::AstRouteGroup<AstRoute::Quote, ESHKOL_QUOTE_OP>{},
                eshkol::AstRouteGroup<AstRoute::Tensor, ESHKOL_TENSOR_OP>{},
                eshkol::AstRouteGroup<AstRoute::Quasiquote,
                    ESHKOL_QUASIQUOTE_OP, ESHKOL_UNQUOTE_OP, ESHKOL_UNQUOTE_SPLICING_OP
                >{},
                eshkol::AstRouteGroup<AstRoute::OtherOperations,
                    ESHKOL_INVALID_OP, ESHKOL_COMPOSE_OP, ESHKOL_ADD_OP, ESHKOL_SUB_OP,
                    ESHKOL_MUL_OP, ESHKOL_DIV_OP, ESHKOL_EXTERN_OP, ESHKOL_EXTERN_VAR_OP,
                    ESHKOL_CASE_OP, ESHKOL_MATCH_OP, ESHKOL_DO_OP, ESHKOL_WHEN_OP,
                    ESHKOL_UNLESS_OP, ESHKOL_SET_OP, ESHKOL_DEFINE_TYPE_OP, ESHKOL_HOTT_OP, ESHKOL_IMPORT_OP,
                    ESHKOL_REQUIRE_OP, ESHKOL_PROVIDE_OP, ESHKOL_WITH_REGION_OP, ESHKOL_OWNED_OP,
                    ESHKOL_MOVE_OP, ESHKOL_BORROW_OP, ESHKOL_SHARED_OP, ESHKOL_WEAK_REF_OP,
                    ESHKOL_DIFF_OP, ESHKOL_DERIVATIVE_OP, ESHKOL_GRADIENT_OP, ESHKOL_JACOBIAN_OP,
                    ESHKOL_HESSIAN_OP, ESHKOL_DIVERGENCE_OP, ESHKOL_CURL_OP, ESHKOL_LAPLACIAN_OP,
                    ESHKOL_DIRECTIONAL_DERIV_OP, ESHKOL_TAYLOR_OP, ESHKOL_DERIVATIVE_N_OP, ESHKOL_TYPE_ANNOTATION_OP,
                    ESHKOL_FORALL_OP, ESHKOL_GUARD_OP, ESHKOL_RAISE_OP, ESHKOL_LET_VALUES_OP,
                    ESHKOL_LET_STAR_VALUES_OP, ESHKOL_VALUES_OP, ESHKOL_CALL_WITH_VALUES_OP, ESHKOL_DEFINE_SYNTAX_OP,
                    ESHKOL_LET_SYNTAX_OP, ESHKOL_LETREC_SYNTAX_OP, ESHKOL_CALL_CC_OP, ESHKOL_DYNAMIC_WIND_OP,
                    ESHKOL_UNIFY_OP, ESHKOL_MAKE_SUBST_OP, ESHKOL_WALK_OP, ESHKOL_MAKE_FACT_OP,
                    ESHKOL_MAKE_KB_OP, ESHKOL_KB_ASSERT_OP, ESHKOL_KB_QUERY_OP, ESHKOL_MAKE_FACTOR_GRAPH_OP,
                    ESHKOL_FG_ADD_FACTOR_OP, ESHKOL_FG_INFER_OP, ESHKOL_FREE_ENERGY_OP, ESHKOL_EXPECTED_FREE_ENERGY_OP,
                    ESHKOL_MAKE_WORKSPACE_OP, ESHKOL_WS_REGISTER_OP, ESHKOL_WS_STEP_OP, ESHKOL_FG_UPDATE_CPT_OP,
                    ESHKOL_FG_OBSERVE_OP, ESHKOL_LOGIC_VAR_PRED_OP, ESHKOL_SUBSTITUTION_PRED_OP, ESHKOL_KB_PRED_OP,
                    ESHKOL_FACT_PRED_OP, ESHKOL_FACTOR_GRAPH_PRED_OP, ESHKOL_WORKSPACE_PRED_OP, ESHKOL_CASE_LAMBDA_OP,
                    ESHKOL_DEFINE_RECORD_TYPE_OP, ESHKOL_PARAMETERIZE_OP, ESHKOL_MAKE_PARAMETER_OP, ESHKOL_COND_EXPAND_OP,
                    ESHKOL_INCLUDE_OP, ESHKOL_SYNTAX_ERROR_OP, ESHKOL_KB_QUERY_PREFIX_OP, ESHKOL_DNC_MAKE_OP,
                    ESHKOL_DNC_CONTENT_ADDR_OP, ESHKOL_DNC_LOC_ADDR_OP, ESHKOL_DNC_READ_OP, ESHKOL_DNC_WRITE_OP,
                    ESHKOL_DNC_ALLOC_WEIGHTS_OP, ESHKOL_DNC_READ_GRAD_OP, ESHKOL_DNC_PRED_OP, ESHKOL_SDNC_PROGRAM_OP,
                    ESHKOL_SDNC_RUN_OP, ESHKOL_SDNC_WEIGHT_GRAD_OP, ESHKOL_SDNC_PARAMS_OP, ESHKOL_SDNC_SET_PARAMS_OP,
                    ESHKOL_SDNC_IMPROVE_OP, ESHKOL_SDNC_PRED_OP, ESHKOL_THE_OP
                >{}
            )) {
            case AstRoute::Call: {
                // `n/d` (including bignum-magnitude `n` or `d`) desugars at
                // parse time to a `(make-rational n d)` CALL_OP (parser.cpp) —
                // the exact same AST shape a literally-written
                // `(make-rational n d)` call would have. Recognize that shape
                // here and construct the real rational VALUE, rather than
                // quoting the desugared call as three-element list data: a
                // quoted rational literal must evaluate to the same number
                // the unquoted literal does (SW-163), not to
                // `(make-rational n d)`.
                if (isQuotedRationalLiteralDesugar(op)) {
                    return codegenQuotedRationalLiteral(op);
                }
                // Likewise a complex literal (`1+2i` -> `(make-rectangular
                // 1.0 2.0)`, parser.cpp): quoted, it is the complex number.
                if (isQuotedComplexLiteralDesugar(op)) {
                    return codegenMakeRectangular(op);
                }
                // Build list: (op arg1 arg2 ...) and wrap as tagged_value
                Value* list_ptr = codegenQuotedList(op);
                if (list_ptr == ConstantInt::get(int64_type, 0)) {
                    return packNullToTaggedValue();
                }
                // M1 Migration: Use consolidated HEAP_PTR (subtype in header)
                return packPtrToTaggedValue(
                    builder->CreateIntToPtr(list_ptr, builder->getPtrTy()),
                    ESHKOL_VALUE_HEAP_PTR);
            }

            case AstRoute::LogicVar:
                // A ?-prefixed token is a logic variable wherever it appears,
                // INCLUDING inside a quoted datum: `'?x` and `'(parent alice
                // ?child)` carry the same variable that a bare `?x` does.
                // Falling through to the default arm used to make quoted logic
                // variables evaluate to `()`, which is why the documented
                // `(kb-query kb '(parent alice ?child))` never matched.
                return logic_workspace_->codegenLogicVar(op);

            case AstRoute::Lambda: {
                // MEMOIZATION FIX: Check if this lambda was already compiled and has an S-expression global
                // This prevents exponential IR generation for deeply nested lambdas
                auto memo_it = eshkol::llvm_codegen_detail::lambdaAstToName().find(op);
                if (memo_it != eshkol::llvm_codegen_detail::lambdaAstToName().end()) {
                    // Lambda already compiled - load from existing sexpr global instead of regenerating
                    std::string sexpr_key = memo_it->second + "_sexpr";
                    GlobalVariable* sexpr_global = module->getNamedGlobal(sexpr_key);
                    if (sexpr_global) {
                        Value* loaded_sexpr = builder->CreateLoad(int64_type, sexpr_global);
                        // M1 Migration: Use consolidated HEAP_PTR
                        return packPtrToTaggedValue(
                            builder->CreateIntToPtr(loaded_sexpr, builder->getPtrTy()),
                            ESHKOL_VALUE_HEAP_PTR);
                    }
                }

                // Handle nested lambdas in S-expression generation
                Value* nested_sexpr = codegenLambdaToSExpr(op);
                if (nested_sexpr == ConstantInt::get(int64_type, 0)) {
                    return packNullToTaggedValue();
                }
                // M1 Migration: Use consolidated HEAP_PTR
                return packPtrToTaggedValue(
                    builder->CreateIntToPtr(nested_sexpr, builder->getPtrTy()),
                    ESHKOL_VALUE_HEAP_PTR);
            }

            case AstRoute::If: {
                // Build (if test then else)
                // IF_OP uses call_op structure: variables[0]=condition, variables[1]=then, variables[2]=else
                Value* if_sym = packPtrToTaggedValue(ctx_->internStringWithHeader("if", HEAP_SUBTYPE_SYMBOL), ESHKOL_VALUE_HEAP_PTR);

                // Build from right to left: else -> then -> test -> if
                Value* result = packNullToTaggedValue();

                // Add else branch if present (variables[2])
                if (op->call_op.num_vars >= 3) {
                    Value* else_branch = codegenQuotedAST(&op->call_op.variables[2]);
                    result = codegenTaggedArenaConsCellFromTaggedValue(else_branch, result);
                    result = packPtrToTaggedValue(builder->CreateIntToPtr(result, builder->getPtrTy()), ESHKOL_VALUE_HEAP_PTR);
                }

                // Add then branch (variables[1])
                if (op->call_op.num_vars >= 2) {
                    Value* then_branch = codegenQuotedAST(&op->call_op.variables[1]);
                    result = codegenTaggedArenaConsCellFromTaggedValue(then_branch, result);
                    result = packPtrToTaggedValue(builder->CreateIntToPtr(result, builder->getPtrTy()), ESHKOL_VALUE_HEAP_PTR);
                }

                // Add condition (variables[0])
                if (op->call_op.num_vars >= 1) {
                    Value* test = codegenQuotedAST(&op->call_op.variables[0]);
                    result = codegenTaggedArenaConsCellFromTaggedValue(test, result);
                    result = packPtrToTaggedValue(builder->CreateIntToPtr(result, builder->getPtrTy()), ESHKOL_VALUE_HEAP_PTR);
                }

                result = codegenTaggedArenaConsCellFromTaggedValue(if_sym, result);
                return packPtrToTaggedValue(builder->CreateIntToPtr(result, builder->getPtrTy()), ESHKOL_VALUE_HEAP_PTR);
            }

            case AstRoute::And: {
                // Build (and expr1 expr2 ...)
                // AND_OP uses sequence_op structure
                return codegenQuotedNaryOp("and", op->sequence_op.expressions, op->sequence_op.num_expressions);
            }

            case AstRoute::Or: {
                // Build (or expr1 expr2 ...)
                // OR_OP uses sequence_op structure
                return codegenQuotedNaryOp("or", op->sequence_op.expressions, op->sequence_op.num_expressions);
            }

            case AstRoute::Cond: {
                // Build (cond (test1 expr1) (test2 expr2) ...)
                // COND_OP uses call_op structure where each variable is a clause
                Value* cond_sym = packPtrToTaggedValue(ctx_->internStringWithHeader("cond", HEAP_SUBTYPE_SYMBOL), ESHKOL_VALUE_HEAP_PTR);
                Value* result = packNullToTaggedValue();

                // Build clauses from right to left
                for (int64_t i = op->call_op.num_vars - 1; i >= 0; i--) {
                    const eshkol_ast_t* clause_ast = &op->call_op.variables[i];
                    // Each clause is itself a CALL_OP with test as func and body as first var
                    Value* clause;
                    if (clause_ast->type == ESHKOL_OP && clause_ast->operation.op == ESHKOL_CALL_OP) {
                        Value* test = codegenQuotedAST(clause_ast->operation.call_op.func);
                        // Build (test expr1 expr2 ...) clause
                        clause = packNullToTaggedValue();
                        for (int64_t j = clause_ast->operation.call_op.num_vars - 1; j >= 0; j--) {
                            Value* expr = codegenQuotedAST(&clause_ast->operation.call_op.variables[j]);
                            clause = codegenTaggedArenaConsCellFromTaggedValue(expr, clause);
                            clause = packPtrToTaggedValue(builder->CreateIntToPtr(clause, builder->getPtrTy()), ESHKOL_VALUE_HEAP_PTR);
                        }
                        clause = codegenTaggedArenaConsCellFromTaggedValue(test, clause);
                        clause = packPtrToTaggedValue(builder->CreateIntToPtr(clause, builder->getPtrTy()), ESHKOL_VALUE_HEAP_PTR);
                    } else {
                        // Fallback: just quote the clause directly
                        clause = codegenQuotedAST(clause_ast);
                    }

                    result = codegenTaggedArenaConsCellFromTaggedValue(clause, result);
                    result = packPtrToTaggedValue(builder->CreateIntToPtr(result, builder->getPtrTy()), ESHKOL_VALUE_HEAP_PTR);
                }

                result = codegenTaggedArenaConsCellFromTaggedValue(cond_sym, result);
                return packPtrToTaggedValue(builder->CreateIntToPtr(result, builder->getPtrTy()), ESHKOL_VALUE_HEAP_PTR);
            }

            case AstRoute::Sequence: {
                // Build (begin expr1 expr2 ...)
                return codegenQuotedNaryOp("begin", op->sequence_op.expressions, op->sequence_op.num_expressions);
            }

            case AstRoute::Let: {
                // Build (let/let*/letrec/letrec* ((var1 val1) ...) body)
                // let_op has bindings (array of cons cells), num_bindings, and body
                const char* let_name = op->op == ESHKOL_LET_OP ? "let" :
                                       op->op == ESHKOL_LET_STAR_OP ? "let*" :
                                       op->op == ESHKOL_LETREC_OP ? "letrec" : "letrec*";
                Value* let_sym = packPtrToTaggedValue(ctx_->internStringWithHeader(let_name, HEAP_SUBTYPE_SYMBOL), ESHKOL_VALUE_HEAP_PTR);

                // Build bindings list
                Value* bindings = packNullToTaggedValue();
                for (int64_t i = op->let_op.num_bindings - 1; i >= 0; i--) {
                    const eshkol_ast_t* binding_cons = &op->let_op.bindings[i];
                    // Each binding is a cons cell: (variable . value)
                    Value* binding;
                    if (binding_cons->type == ESHKOL_CONS && binding_cons->cons_cell.car) {
                        // Get variable name from car
                        const eshkol_ast_t* var_ast = binding_cons->cons_cell.car;
                        Value* var;
                        if (var_ast->type == ESHKOL_VAR && var_ast->variable.id) {
                            var = packPtrToTaggedValue(ctx_->internStringWithHeader(eshkol_syntax_source_name(var_ast->variable.id), HEAP_SUBTYPE_SYMBOL), ESHKOL_VALUE_HEAP_PTR);
                        } else {
                            var = codegenQuotedAST(var_ast);
                        }
                        // Get value from cdr
                        Value* val = codegenQuotedAST(binding_cons->cons_cell.cdr);

                        // Build (var val) binding
                        binding = packNullToTaggedValue();
                        binding = codegenTaggedArenaConsCellFromTaggedValue(val, binding);
                        binding = packPtrToTaggedValue(builder->CreateIntToPtr(binding, builder->getPtrTy()), ESHKOL_VALUE_HEAP_PTR);
                        binding = codegenTaggedArenaConsCellFromTaggedValue(var, binding);
                        binding = packPtrToTaggedValue(builder->CreateIntToPtr(binding, builder->getPtrTy()), ESHKOL_VALUE_HEAP_PTR);
                    } else {
                        // Fallback: quote the binding directly
                        binding = codegenQuotedAST(binding_cons);
                    }

                    bindings = codegenTaggedArenaConsCellFromTaggedValue(binding, bindings);
                    bindings = packPtrToTaggedValue(builder->CreateIntToPtr(bindings, builder->getPtrTy()), ESHKOL_VALUE_HEAP_PTR);
                }

                // Build body
                Value* body = codegenQuotedAST(op->let_op.body);

                // Combine: (let bindings body)
                Value* result = packNullToTaggedValue();
                result = codegenTaggedArenaConsCellFromTaggedValue(body, result);
                result = packPtrToTaggedValue(builder->CreateIntToPtr(result, builder->getPtrTy()), ESHKOL_VALUE_HEAP_PTR);
                result = codegenTaggedArenaConsCellFromTaggedValue(bindings, result);
                result = packPtrToTaggedValue(builder->CreateIntToPtr(result, builder->getPtrTy()), ESHKOL_VALUE_HEAP_PTR);
                result = codegenTaggedArenaConsCellFromTaggedValue(let_sym, result);
                return packPtrToTaggedValue(builder->CreateIntToPtr(result, builder->getPtrTy()), ESHKOL_VALUE_HEAP_PTR);
            }

            case AstRoute::Define: {
                // Build (define name value) or (define (name params) body)
                Value* define_sym = packPtrToTaggedValue(ctx_->internStringWithHeader("define", HEAP_SUBTYPE_SYMBOL), ESHKOL_VALUE_HEAP_PTR);
                Value* name = packPtrToTaggedValue(ctx_->internStringWithHeader(eshkol_syntax_source_name(op->define_op.name), HEAP_SUBTYPE_SYMBOL), ESHKOL_VALUE_HEAP_PTR);

                if (op->define_op.is_function) {
                    // Build (define (name params...) body)
                    // First build the name+params list
                    Value* name_params = packNullToTaggedValue();
                    for (int64_t i = op->define_op.num_params - 1; i >= 0; i--) {
                        Value* param = packPtrToTaggedValue(
                            ctx_->internStringWithHeader(eshkol_syntax_source_name(op->define_op.parameters[i].variable.id), HEAP_SUBTYPE_SYMBOL),
                            ESHKOL_VALUE_HEAP_PTR);
                        name_params = codegenTaggedArenaConsCellFromTaggedValue(param, name_params);
                        name_params = packPtrToTaggedValue(builder->CreateIntToPtr(name_params, builder->getPtrTy()), ESHKOL_VALUE_HEAP_PTR);
                    }
                    name_params = codegenTaggedArenaConsCellFromTaggedValue(name, name_params);
                    name_params = packPtrToTaggedValue(builder->CreateIntToPtr(name_params, builder->getPtrTy()), ESHKOL_VALUE_HEAP_PTR);

                    Value* body = codegenQuotedAST(op->define_op.value);

                    Value* result = packNullToTaggedValue();
                    result = codegenTaggedArenaConsCellFromTaggedValue(body, result);
                    result = packPtrToTaggedValue(builder->CreateIntToPtr(result, builder->getPtrTy()), ESHKOL_VALUE_HEAP_PTR);
                    result = codegenTaggedArenaConsCellFromTaggedValue(name_params, result);
                    result = packPtrToTaggedValue(builder->CreateIntToPtr(result, builder->getPtrTy()), ESHKOL_VALUE_HEAP_PTR);
                    result = codegenTaggedArenaConsCellFromTaggedValue(define_sym, result);
                    return packPtrToTaggedValue(builder->CreateIntToPtr(result, builder->getPtrTy()), ESHKOL_VALUE_HEAP_PTR);
                } else {
                    // Build (define name value)
                    Value* value = codegenQuotedAST(op->define_op.value);
                    Value* result = packNullToTaggedValue();
                    result = codegenTaggedArenaConsCellFromTaggedValue(value, result);
                    result = packPtrToTaggedValue(builder->CreateIntToPtr(result, builder->getPtrTy()), ESHKOL_VALUE_HEAP_PTR);
                    result = codegenTaggedArenaConsCellFromTaggedValue(name, result);
                    result = packPtrToTaggedValue(builder->CreateIntToPtr(result, builder->getPtrTy()), ESHKOL_VALUE_HEAP_PTR);
                    result = codegenTaggedArenaConsCellFromTaggedValue(define_sym, result);
                    return packPtrToTaggedValue(builder->CreateIntToPtr(result, builder->getPtrTy()), ESHKOL_VALUE_HEAP_PTR);
                }
            }

            case AstRoute::Quote: {
                // Build (quote expr) - homoiconic representation of nested quote
                // This handles ''x -> (quote x) correctly
                Value* quote_sym = packPtrToTaggedValue(
                    ctx_->internStringWithHeader("quote", HEAP_SUBTYPE_SYMBOL),
                    ESHKOL_VALUE_HEAP_PTR);

                // Get the quoted expression
                Value* quoted_expr = packNullToTaggedValue();
                if (op->call_op.num_vars > 0) {
                    quoted_expr = codegenQuotedAST(&op->call_op.variables[0]);
                }

                // Build (quote expr) as a cons list
                Value* result = packNullToTaggedValue();
                result = codegenTaggedArenaConsCellFromTaggedValue(quoted_expr, result);
                result = packPtrToTaggedValue(
                    builder->CreateIntToPtr(result, builder->getPtrTy()),
                    ESHKOL_VALUE_HEAP_PTR);
                result = codegenTaggedArenaConsCellFromTaggedValue(quote_sym, result);
                return packPtrToTaggedValue(
                    builder->CreateIntToPtr(result, builder->getPtrTy()),
                    ESHKOL_VALUE_HEAP_PTR);
            }

            case AstRoute::Tensor: {
                // Quoted vector literal '#(…). The reader emits a 1-D
                // TENSOR_OP whose elements are quoted data. Materialise the
                // elements as a list — reusing the same cons machinery every
                // other quoted-data path uses, so symbols/chars/nested vectors
                // all render identically — then vectorise it via
                // eshkol_list_to_vector_sret, exactly as codegenQuasiquote's
                // vector-template arm does. The result is a heterogeneous
                // Scheme vector, per R7RS 6.8.
                //
                // Without this arm the default case returned null, so a quoted
                // vector would silently become () — the same wrong-answer shape
                // the reader fix removed one layer up.
                uint64_t n = op->tensor_op.total_elements;
                const eshkol_ast_t* elems = op->tensor_op.elements;
                Value* acc = packNullToTaggedValue();
                for (int64_t i = (int64_t)n - 1; i >= 0; --i) {
                    Value* elem_val = codegenQuotedAST(&elems[i]);
                    Value* cons_int = codegenTaggedArenaConsCellFromTaggedValue(
                        ensureTaggedValue(elem_val), ensureTaggedValue(acc));
                    acc = packPtrToTaggedValue(
                        builder->CreateIntToPtr(cons_int, builder->getPtrTy()),
                        ESHKOL_VALUE_HEAP_PTR);
                }
                Value* list_slot = builder->CreateAlloca(tagged_value_type);
                Value* vec_slot = builder->CreateAlloca(tagged_value_type);
                builder->CreateStore(ensureTaggedValue(acc), list_slot);
                llvm::FunctionCallee l2v_fn =
                    module->getOrInsertFunction("eshkol_list_to_vector_sret",
                        FunctionType::get(Type::getVoidTy(*context),
                            {PointerType::getUnqual(*context),
                             PointerType::getUnqual(*context)}, false));
                builder->CreateCall(l2v_fn, {vec_slot, list_slot});
                return builder->CreateLoad(tagged_value_type, vec_slot);
            }

            case AstRoute::Quasiquote: {
                // Homoiconic representation of a nested (quasiquote e) /
                // (unquote e) / (unquote-splicing e) that appears as literal
                // data inside an enclosing quote or quasiquote. Renders
                // (<tag> <expr-as-data>). Without this arm the default case
                // returned null, so nested quasiquote collapsed to ()
                // (ESH-0094 / EM-4): `(a `(b ,(+ 1 1))) yielded (a ()) instead
                // of (a (quasiquote (b (unquote (+ 1 1))))).
                const char* tag = op->op == ESHKOL_QUASIQUOTE_OP ? "quasiquote" :
                                  op->op == ESHKOL_UNQUOTE_OP ? "unquote" :
                                  "unquote-splicing";
                Value* tag_sym = packPtrToTaggedValue(
                    ctx_->internStringWithHeader(tag, HEAP_SUBTYPE_SYMBOL),
                    ESHKOL_VALUE_HEAP_PTR);

                Value* inner = packNullToTaggedValue();
                if (op->call_op.num_vars > 0) {
                    inner = codegenQuotedAST(&op->call_op.variables[0]);
                }

                Value* result = packNullToTaggedValue();
                result = codegenTaggedArenaConsCellFromTaggedValue(inner, result);
                result = packPtrToTaggedValue(
                    builder->CreateIntToPtr(result, builder->getPtrTy()),
                    ESHKOL_VALUE_HEAP_PTR);
                result = codegenTaggedArenaConsCellFromTaggedValue(tag_sym, result);
                return packPtrToTaggedValue(
                    builder->CreateIntToPtr(result, builder->getPtrTy()),
                    ESHKOL_VALUE_HEAP_PTR);
            }

            case AstRoute::OtherOperations:
                eshkol_debug("codegenQuotedOperation: unhandled op type %d", op->op);
                return packNullToTaggedValue();
        }
        }
    }

Value* EshkolLLVMCodeGen::codegenQuotedNaryOp(const char* op_name, const eshkol_ast_t* args, uint64_t num_args) {
        Value* op_sym = packPtrToTaggedValue(ctx_->internStringWithHeader(op_name, HEAP_SUBTYPE_SYMBOL), ESHKOL_VALUE_HEAP_PTR);
        Value* result = packNullToTaggedValue();

        // Build args from right to left
        for (int64_t i = num_args - 1; i >= 0; i--) {
            Value* arg = codegenQuotedAST(&args[i]);
            result = codegenTaggedArenaConsCellFromTaggedValue(arg, result);
            result = packPtrToTaggedValue(builder->CreateIntToPtr(result, builder->getPtrTy()), ESHKOL_VALUE_HEAP_PTR);
        }

        result = codegenTaggedArenaConsCellFromTaggedValue(op_sym, result);
        return packPtrToTaggedValue(builder->CreateIntToPtr(result, builder->getPtrTy()), ESHKOL_VALUE_HEAP_PTR);
    }

bool EshkolLLVMCodeGen::isQuotedRationalLiteralDesugar(const eshkol_operations_t* op) {
        if (!op || op->op != ESHKOL_CALL_OP) return false;
        const auto& call = op->call_op;
        if (!call.func || call.func->type != ESHKOL_VAR || !call.func->variable.id) return false;
        if (std::string(call.func->variable.id) != "make-rational") return false;
        if (call.num_vars != 2 || !call.variables) return false;
        for (uint64_t i = 0; i < 2; i++) {
            eshkol_type_t t = call.variables[i].type;
            if (t != ESHKOL_INT64 && t != ESHKOL_BIGNUM_LITERAL) return false;
        }
        return true;
    }

bool EshkolLLVMCodeGen::isQuotedComplexLiteralDesugar(const eshkol_operations_t* op) {
        if (!op || op->op != ESHKOL_CALL_OP) return false;
        const auto& call = op->call_op;
        if (!call.func || call.func->type != ESHKOL_VAR || !call.func->variable.id) return false;
        if (std::string(call.func->variable.id) != "make-rectangular") return false;
        if (call.num_vars != 2 || !call.variables) return false;
        return call.variables[0].type == ESHKOL_DOUBLE && call.variables[1].type == ESHKOL_DOUBLE;
    }

Value* EshkolLLVMCodeGen::codegenQuotedRationalLiteral(const eshkol_operations_t* op) {
        Value* num_tagged = codegenQuotedAST(&op->call_op.variables[0]);
        Value* den_tagged = codegenQuotedAST(&op->call_op.variables[1]);

        Value* num_alloca = builder->CreateAlloca(tagged_value_type, nullptr, "quoted_mkrat_num");
        Value* den_alloca = builder->CreateAlloca(tagged_value_type, nullptr, "quoted_mkrat_den");
        Value* result_alloca = builder->CreateAlloca(tagged_value_type, nullptr, "quoted_mkrat_res");
        builder->CreateStore(num_tagged, num_alloca);
        builder->CreateStore(den_tagged, den_alloca);

        llvm::FunctionCallee mk_fn = module->getOrInsertFunction(
            "eshkol_rational_make_tagged",
            FunctionType::get(Type::getVoidTy(*context),
                {PointerType::getUnqual(*context), PointerType::getUnqual(*context),
                 PointerType::getUnqual(*context), PointerType::getUnqual(*context)}, false));
        Value* arena_ptr = builder->CreateLoad(PointerType::getUnqual(*context), global_arena);
        builder->CreateCall(mk_fn, {arena_ptr, num_alloca, den_alloca, result_alloca});
        return builder->CreateLoad(tagged_value_type, result_alloca, "quoted_make_rational_result");
    }

Value* EshkolLLVMCodeGen::codegenQuotedList(const eshkol_operations_t* op) {
        if (!op || op->op != ESHKOL_CALL_OP) {
            return packInt64ToTaggedValue(ConstantInt::get(int64_type, 0), true);
        }

        // Special case: (cons car cdr) in quoted data builds a real cons pair,
        // not a 3-element s-expression list starting with the symbol 'cons'.
        // This is what the reader produces for '(a . b) after the parser fix.
        if (op->call_op.func && op->call_op.func->type == ESHKOL_VAR &&
            op->call_op.func->variable.id &&
            std::string(op->call_op.func->variable.id) == "cons" &&
            op->call_op.num_vars == 2) {
            Value* car_tagged = codegenQuotedAST(&op->call_op.variables[0]);
            Value* cdr_tagged = codegenQuotedAST(&op->call_op.variables[1]);
            return codegenTaggedArenaConsCellFromTaggedValue(car_tagged, cdr_tagged);
        }

        // Build list from right to left: (op arg1 arg2 ...)
        // Start with empty list (null)
        Value* result_int = ConstantInt::get(int64_type, 0);
        
        // Add arguments in reverse
        for (int64_t i = op->call_op.num_vars - 1; i >= 0; i--) {
            Value* elem_tagged = codegenQuotedAST(&op->call_op.variables[i]);
            
            // Convert result_int to tagged value
            Value* result_tagged;
            if (result_int == ConstantInt::get(int64_type, 0)) {
                result_tagged = packNullToTaggedValue();
            } else {
                // M1 Migration: Use consolidated HEAP_PTR
                result_tagged = packPtrToTaggedValue(
                    builder->CreateIntToPtr(result_int, builder->getPtrTy()),
                    ESHKOL_VALUE_HEAP_PTR);
            }

            // Create cons cell from two tagged values
            Value* cons_cell = codegenTaggedArenaConsCellFromTaggedValue(elem_tagged, result_tagged);
            result_int = cons_cell;
        }

        // Add operator symbol at front
        // CRITICAL: Must check func->type is ESHKOL_VAR before accessing variable.id
        // func could be any AST type (lambda call, nested call, etc.)
        // EXCEPTION: Skip adding "list" operator for quoted data lists - they should just be (1 2 3), not (list 1 2 3)
        if (op->call_op.func && op->call_op.func->type == ESHKOL_VAR && op->call_op.func->variable.id) {
            std::string func_name = op->call_op.func->variable.id;

            // For "list" function (used to represent quoted data), just return the list without the operator
            if (func_name == "list") {
                // Return result_int as a tagged value
                if (result_int == ConstantInt::get(int64_type, 0)) {
                    return ConstantInt::get(int64_type, 0);
                }
                return result_int;
            }

            Value* op_string = ctx_->internStringWithHeader(eshkol_syntax_source_name(op->call_op.func->variable.id), HEAP_SUBTYPE_SYMBOL);
            TypedValue op_symbol(op_string, ESHKOL_VALUE_HEAP_PTR, true);
            Value* op_tagged = typedValueToTaggedValue(op_symbol);

            Value* result_tagged;
            if (result_int == ConstantInt::get(int64_type, 0)) {
                result_tagged = packNullToTaggedValue();
            } else {
                // M1 Migration: Use consolidated HEAP_PTR
                result_tagged = packPtrToTaggedValue(
                    builder->CreateIntToPtr(result_int, builder->getPtrTy()),
                    ESHKOL_VALUE_HEAP_PTR);
            }

            Value* final_list = codegenTaggedArenaConsCellFromTaggedValue(op_tagged, result_tagged);
            // SYMBOLIC DIFF FIX: Return int64 pointer, not tagged (for consistency with codegenQuotedAST caller)
            return final_list;
        }
        
        // SYMBOLIC DIFF FIX: Return int64 pointer, not tagged (for consistency with codegenQuotedAST caller)
        return result_int;
    }

Value* EshkolLLVMCodeGen::buildParameterList(const eshkol_ast_t* params, uint64_t num_params) {
        if (num_params == 0) {
            return ConstantInt::get(int64_type, 0); // Empty list
        }
        
        Value* result = ConstantInt::get(int64_type, 0); // Start with null
        
        // Build list backwards for proper cons chain
        for (int64_t i = num_params - 1; i >= 0; i--) {
            if (params[i].type != ESHKOL_VAR || !params[i].variable.id) continue;
            
            // Create parameter symbol string with header for HEAP_PTR
            Value* param_name = ctx_->internStringWithHeader(eshkol_syntax_source_name(params[i].variable.id), HEAP_SUBTYPE_SYMBOL);
            Value* param_tagged = packPtrToTaggedValue(param_name, ESHKOL_VALUE_HEAP_PTR);
            
            // Get rest of list as tagged value
            Value* rest_tagged;
            if (result == ConstantInt::get(int64_type, 0)) {
                rest_tagged = packNullToTaggedValue();
            } else {
                // M1 Migration: Use consolidated HEAP_PTR
                rest_tagged = packPtrToTaggedValue(
                    builder->CreateIntToPtr(result, builder->getPtrTy()),
                    ESHKOL_VALUE_HEAP_PTR);
            }

            // Cons parameter onto rest
            result = codegenTaggedArenaConsCellFromTaggedValue(param_tagged, rest_tagged);
        }
        
        return result;
    }

Value* EshkolLLVMCodeGen::codegenLambdaToSExpr(const eshkol_operations_t* op) {
        struct MetadataConsScope {
            bool& flag;
            bool previous;
            explicit MetadataConsScope(bool& value) : flag(value), previous(value) { flag = true; }
            ~MetadataConsScope() { flag = previous; }
        } metadata_cons_scope(eshkol::llvm_codegen_detail::outliningMetadataCons());
        if (!op) {
            eshkol_error("codegenLambdaToSExpr: null operation");
            return ConstantInt::get(int64_type, 0);
        }

        // Extract parameters and body based on operation type
        const eshkol_ast_t* params = nullptr;
        uint64_t num_params = 0;
        const eshkol_ast_t* body = nullptr;

        if (op->op == ESHKOL_LAMBDA_OP) {
            params = op->lambda_op.parameters;
            num_params = op->lambda_op.num_params;
            body = op->lambda_op.body;
        } else if (op->op == ESHKOL_DEFINE_OP && op->define_op.is_function) {
            params = op->define_op.parameters;
            num_params = op->define_op.num_params;
            body = op->define_op.value;
        } else {
            eshkol_error("codegenLambdaToSExpr: not a lambda or function definition");
            return ConstantInt::get(int64_type, 0);
        }

        // Step 1: Build parameter list - (param1 param2 ...)
        Value* param_list = buildParameterList(params, num_params);

        // Step 2: Convert body AST to quoted S-expression
        // NOTE: codegenQuotedAST returns a tagged_value, which we should use directly
        Value* body_tagged = packNullToTaggedValue();
        if (body) {
            body_tagged = codegenQuotedAST(body);
            // Ensure it's a tagged value
            if (!body_tagged || body_tagged->getType() != tagged_value_type) {
                body_tagged = packNullToTaggedValue();
            }
        }
        
        // Step 3: Build complete structure: (lambda (params) body)
        
        // 3a: Create "lambda" symbol string with header for HEAP_PTR
        Value* lambda_symbol = ctx_->internStringWithHeader("lambda", HEAP_SUBTYPE_SYMBOL);
        Value* lambda_tagged = packPtrToTaggedValue(lambda_symbol, ESHKOL_VALUE_HEAP_PTR);
        
        // 3b: Pack param_list as tagged value
        Value* param_list_tagged;
        if (param_list == ConstantInt::get(int64_type, 0)) {
            param_list_tagged = packNullToTaggedValue();
        } else {
            // M1 Migration: Use consolidated HEAP_PTR
            param_list_tagged = packPtrToTaggedValue(
                builder->CreateIntToPtr(param_list, builder->getPtrTy()),
                ESHKOL_VALUE_HEAP_PTR);
        }

        // 3c: body_tagged is already a tagged_value from step 2 (no re-packing needed)

        // 3d: Build ((params) . (body . null))
        Value* body_null_tagged = packNullToTaggedValue();
        Value* body_cons = codegenTaggedArenaConsCellFromTaggedValue(body_tagged, body_null_tagged);
        // M1 Migration: Use consolidated HEAP_PTR
        Value* body_cons_tagged = packPtrToTaggedValue(
            builder->CreateIntToPtr(body_cons, builder->getPtrTy()),
            ESHKOL_VALUE_HEAP_PTR);

        Value* params_body = codegenTaggedArenaConsCellFromTaggedValue(
            param_list_tagged, body_cons_tagged);

        // 3e: Build (lambda . (params body))
        // M1 Migration: Use consolidated HEAP_PTR
        Value* params_body_tagged = packPtrToTaggedValue(
            builder->CreateIntToPtr(params_body, builder->getPtrTy()),
            ESHKOL_VALUE_HEAP_PTR);
        
        Value* result = codegenTaggedArenaConsCellFromTaggedValue(
            lambda_tagged, params_body_tagged);
        
        eshkol_debug("Generated lambda S-expression with %llu parameters",
                    (unsigned long long)num_params);
        
        return result;
    }

Value* EshkolLLVMCodeGen::packDualNumber(Value* value, Value* derivative) {
        return autodiff_->createDualNumber(value, derivative);
    }

std::pair<Value*, Value*> EshkolLLVMCodeGen::unpackDualNumber(Value* dual) {
        if (!dual) return {nullptr, nullptr};
        return {autodiff_->getDualPrimal(dual), autodiff_->getDualTangent(dual)};
    }

Value* EshkolLLVMCodeGen::packDualToTaggedValue(Value* dual) {
        return autodiff_->packDualToTagged(dual);
    }

Value* EshkolLLVMCodeGen::unpackDualFromTaggedValue(Value* tagged) {
        return autodiff_->unpackDualFromTagged(tagged);
    }

Value* EshkolLLVMCodeGen::dualAdd(Value* dual_a, Value* dual_b) {
        return autodiff_->dualAdd(dual_a, dual_b);
    }

Value* EshkolLLVMCodeGen::dualSub(Value* dual_a, Value* dual_b) {
        return autodiff_->dualSub(dual_a, dual_b);
    }

Value* EshkolLLVMCodeGen::dualMul(Value* dual_a, Value* dual_b) {
        return autodiff_->dualMul(dual_a, dual_b);
    }

Value* EshkolLLVMCodeGen::dualDiv(Value* dual_a, Value* dual_b) {
        return autodiff_->dualDiv(dual_a, dual_b);
    }

Value* EshkolLLVMCodeGen::dualSin(Value* dual_a) {
        return autodiff_->dualSin(dual_a);
    }

Value* EshkolLLVMCodeGen::dualCos(Value* dual_a) {
        return autodiff_->dualCos(dual_a);
    }

Value* EshkolLLVMCodeGen::dualExp(Value* dual_a) {
        return autodiff_->dualExp(dual_a);
    }

Value* EshkolLLVMCodeGen::dualLog(Value* dual_a) {
        return autodiff_->dualLog(dual_a);
    }

Value* EshkolLLVMCodeGen::dualTan(Value* dual_a) {
        return autodiff_->dualTan(dual_a);
    }

Value* EshkolLLVMCodeGen::dualSinh(Value* dual_a) {
        return autodiff_->dualSinh(dual_a);
    }

Value* EshkolLLVMCodeGen::dualCosh(Value* dual_a) {
        return autodiff_->dualCosh(dual_a);
    }

Value* EshkolLLVMCodeGen::dualTanh(Value* dual_a) {
        return autodiff_->dualTanh(dual_a);
    }

Value* EshkolLLVMCodeGen::dualAbs(Value* dual_a) {
        return autodiff_->dualAbs(dual_a);
    }

Value* EshkolLLVMCodeGen::dualSqrt(Value* dual_a) {
        return autodiff_->dualSqrt(dual_a);
    }

Value* EshkolLLVMCodeGen::dualPow(Value* dual_a, Value* dual_b) {
        return autodiff_->dualPow(dual_a, dual_b);
    }

Value* EshkolLLVMCodeGen::dualNeg(Value* dual_a) {
        return autodiff_->dualNeg(dual_a);
    }

Value* EshkolLLVMCodeGen::dualAsin(Value* dual_a) {
        return autodiff_->dualAsin(dual_a);
    }

Value* EshkolLLVMCodeGen::dualAcos(Value* dual_a) {
        return autodiff_->dualAcos(dual_a);
    }

Value* EshkolLLVMCodeGen::dualAtan(Value* dual_a) {
        return autodiff_->dualAtan(dual_a);
    }

Value* EshkolLLVMCodeGen::dualAsinh(Value* dual_a) {
        return autodiff_->dualAsinh(dual_a);
    }

Value* EshkolLLVMCodeGen::dualAcosh(Value* dual_a) {
        return autodiff_->dualAcosh(dual_a);
    }

Value* EshkolLLVMCodeGen::dualAtanh(Value* dual_a) {
        return autodiff_->dualAtanh(dual_a);
    }

Value* EshkolLLVMCodeGen::dualLog10(Value* dual_a) {
        return autodiff_->dualLog10(dual_a);
    }

Value* EshkolLLVMCodeGen::dualLog2(Value* dual_a) {
        return autodiff_->dualLog2(dual_a);
    }

Value* EshkolLLVMCodeGen::dualExp2(Value* dual_a) {
        return autodiff_->dualExp2(dual_a);
    }

Value* EshkolLLVMCodeGen::dualCbrt(Value* dual_a) {
        return autodiff_->dualCbrt(dual_a);
    }

void EshkolLLVMCodeGen::pushTapeContext(Value* new_tape) {
        autodiff_->pushTapeContext(new_tape);
    }

void EshkolLLVMCodeGen::popTapeContext() {
        autodiff_->popTapeContext();
    }

Value* EshkolLLVMCodeGen::getOuterTape() {
        return autodiff_->getOuterTape();
    }

Value* EshkolLLVMCodeGen::isNested() {
        return autodiff_->isNested();
    }

Value* EshkolLLVMCodeGen::createADConstantOnTape(Value* tape_ptr, Value* value) {
        return autodiff_->createADConstantOnTape(tape_ptr, value);
    }

Value* EshkolLLVMCodeGen::recordADNodeBinaryOnTape(Value* tape_ptr, uint32_t op_type, Value* left_node, Value* right_node) {
        return autodiff_->recordADNodeBinaryOnTape(tape_ptr, op_type, left_node, right_node);
    }

Value* EshkolLLVMCodeGen::createADConstant(Value* value) {
        return autodiff_->createADConstant(value);
    }

Value* EshkolLLVMCodeGen::createADVariable(Value* value, size_t var_index) {
        return autodiff_->createADVariable(value, var_index);
    }

Value* EshkolLLVMCodeGen::recordADNodeBinary(uint32_t op_type, Value* left_node, Value* right_node) {
        return autodiff_->recordADNodeBinary(op_type, left_node, right_node);
    }

Value* EshkolLLVMCodeGen::recordADNodeUnary(uint32_t op_type, Value* input_node) {
        return autodiff_->recordADNodeUnary(op_type, input_node);
    }

Value* EshkolLLVMCodeGen::loadNodeValue(Value* node_ptr) {
        return autodiff_->loadNodeValue(node_ptr);
    }

Value* EshkolLLVMCodeGen::loadNodeGradient(Value* node_ptr) {
        return autodiff_->loadNodeGradient(node_ptr);
    }

void EshkolLLVMCodeGen::storeNodeGradient(Value* node_ptr, Value* gradient) {
        autodiff_->storeNodeGradient(node_ptr, gradient);
    }

void EshkolLLVMCodeGen::accumulateGradient(Value* node_ptr, Value* gradient_to_add) {
        autodiff_->accumulateGradient(node_ptr, gradient_to_add);
    }

Value* EshkolLLVMCodeGen::loadNodeInput1(Value* node_ptr) {
        return autodiff_->loadNodeInput1(node_ptr);
    }

Value* EshkolLLVMCodeGen::loadNodeInput2(Value* node_ptr) {
        return autodiff_->loadNodeInput2(node_ptr);
    }

Value* EshkolLLVMCodeGen::codegenWithRegion(const eshkol_operations_t* op) {
        if (!op || !op->with_region_op.body || op->with_region_op.num_body_exprs == 0) {
            eshkol_error("Invalid with-region: missing body");
            return packNullToTaggedValue();
        }

        eshkol_debug("Generating with-region (name: %s, size_hint: %zu, body exprs: %llu)",
                    op->with_region_op.name ? op->with_region_op.name : "(anonymous)",
                    op->with_region_op.size_hint,
                    (unsigned long long)op->with_region_op.num_body_exprs);

        // Get/declare the region runtime functions
        FunctionType* region_create_type = FunctionType::get(
            PointerType::get(*context, 0),  // Returns eshkol_region_t*
            {PointerType::get(*context, 0), // const char* name
             int64_type},   // size_t size_hint
            false);
        FunctionCallee region_create_fn = module->getOrInsertFunction("region_create", region_create_type);

        FunctionType* region_push_type = FunctionType::get(
            void_type,
            {PointerType::get(*context, 0)},  // eshkol_region_t*
            false);
        FunctionCallee region_push_fn = module->getOrInsertFunction("region_push", region_push_type);

        // #341: one teardown path. Instead of escape-result + region_pop +
        // region_leave open-coded here, exit goes through the SAME
        // eshkol_region_unwind_to() that region-close and the raise/continuation
        // unwind paths use: promote the kept value one level out, restore the
        // allocation slot, pop. Identical steps in the balanced case (so
        // with-region's semantics are unchanged), but it also (a) cannot drift
        // from the unstructured surface's promotion/ordering rules, and (b) tears
        // down by MARK rather than by "pop the innermost", so a body that leaked
        // an open region handle no longer causes this pop to destroy the wrong
        // region — the leaked inner region is cascade-closed instead.
        FunctionType* region_unwind_type = FunctionType::get(
            void_type,
            {int64_type, PointerType::getUnqual(*context), int64_type},
            false);
        FunctionCallee region_unwind_fn =
            module->getOrInsertFunction("eshkol_region_unwind_to", region_unwind_type);
        FunctionType* region_mark_type = FunctionType::get(int64_type, {}, false);
        FunctionCallee region_mark_fn =
            module->getOrInsertFunction("eshkol_region_mark", region_mark_type);

        // Thread-safe region allocation-scope routing (see runtime_regions.cpp).
        // eshkol_region_enter(region) -> arena_t* saved; eshkol_region_leave(saved).
        FunctionType* region_enter_type = FunctionType::get(
            PointerType::get(*context, 0),      // returns arena_t* (displaced or sentinel)
            {PointerType::get(*context, 0)},    // eshkol_region_t*
            false);
        FunctionCallee region_enter_fn =
            module->getOrInsertFunction("eshkol_region_enter", region_enter_type);
        FunctionType* region_leave_type = FunctionType::get(
            void_type,
            {PointerType::get(*context, 0)},    // arena_t* saved
            false);
        FunctionCallee region_leave_fn =
            module->getOrInsertFunction("eshkol_region_leave", region_leave_type);

        // Create the region name string (or null)
        Value* name_ptr;
        if (op->with_region_op.name) {
            name_ptr = builder->CreateGlobalString(op->with_region_op.name, "region_name");
        } else {
            name_ptr = ConstantPointerNull::get(PointerType::get(*context, 0));
        }

        // Create the size hint value
        Value* size_hint = ConstantInt::get(int64_type, op->with_region_op.size_hint);

        // #341: capture the region-stack depth BEFORE pushing, so exit can unwind
        // back to exactly this shape no matter what the body left open.
        Value* region_mark = builder->CreateCall(region_mark_fn, {}, "region_mark");

        // Call region_create
        Value* region = builder->CreateCall(region_create_fn, {name_ptr, size_hint}, "region");

        // Call region_push to make this the current region
        builder->CreateCall(region_push_fn, {region});

        // ESH-0039: Route ALL body allocations into the region's arena.
        //
        // Every allocating codegen site loads the live arena pointer from the
        // single currentArenaPtr() slot (the __global_arena GlobalVariable). The
        // runtime's region machinery (region_create / region_pop ->
        // region_destroy) is correct, but codegen never pointed allocations at
        // the region arena, so body cons / make-vector / etc. landed in the
        // global arena and region_pop freed an empty region -> unbounded RSS
        // growth (Noesis OOM, exit 137).
        //
        // Fix: temporarily redirect the current-arena slot to region->arena for
        // the duration of the body, then restore afterwards. This redirect is NOT
        // done inline here (that raced across worker threads sharing the single
        // __global_arena pointer — parallel-map + with-region SIGSEGV); it is
        // delegated to eshkol_region_enter/eshkol_region_leave, which perform it
        // only when thread-safe (single-threaded, non-parallel context) and skip
        // it on worker threads / inside a work-stealing construct. Body
        // allocations there stay in the thread-safe shared arena and escape
        // promotion still copies out anything region-resident. See
        // runtime_regions.cpp.
        Value* saved_arena =
            builder->CreateCall(region_enter_fn, {region}, "region_saved_arena");

        // Evaluate body expressions - last one is the result
        Value* result = nullptr;
        for (uint64_t i = 0; i < op->with_region_op.num_body_exprs; i++) {
            result = codegenAST(&op->with_region_op.body[i]);
        }

        // Escape the result value before popping the region
        // This copies heap-allocated return values to the parent region/global arena
        if (result) {
            // ESH-0214: hoist these allocas to the function's ENTRY block instead
            // of creating them at the current (possibly in-loop) insertion point.
            // `alloca` is a dynamic stack-pointer adjustment: an alloca placed in
            // a loop body block re-executes -- and re-adjusts the stack pointer --
            // on every dynamic pass through that block, and that space is only
            // reclaimed when the *function* returns, not when the loop iterates.
            // Named-let/do loops with a self-tail call compile to an in-function
            // branch back to a loop header (no per-iteration call frame), so a
            // `with-region` anywhere in such a loop's body was leaking one
            // tagged_value_type's worth of native stack per iteration, without
            // bound, crashing as a spurious "stack overflow" long before the
            // loop's actual iteration count. Hoisting to the entry block (the
            // established fix used elsewhere in this file and by
            // TaggedValueCodegen::createEntryAlloca) makes each alloca execute
            // exactly once per function activation, matching normal C stack
            // behavior for locals declared once per call.
            Function* with_region_func = builder->GetInsertBlock()->getParent();
            IRBuilderBase::InsertPoint with_region_saved_ip = builder->saveIP();
            if (with_region_func && !with_region_func->empty()) {
                BasicBlock& with_region_entry = with_region_func->getEntryBlock();
                builder->SetInsertPoint(&with_region_entry, with_region_entry.begin());
            }
            AllocaInst* result_alloca = builder->CreateAlloca(tagged_value_type, nullptr, "region_result_slot");
            builder->restoreIP(with_region_saved_ip);

            // codegenAST returns a RAW i64/double for a primitive literal and a
            // tagged struct for everything else. Storing the raw form into a
            // tagged_value_type slot writes the payload and leaves the TYPE TAG
            // uninitialised, which was visible as `(with-region 41)` displaying
            // `#<unknown>` and `(with-region 4.5)` displaying `()` — the VM
            // (correctly) printed 41 and 4.5. It is also a memory-safety hazard
            // rather than a display quirk: eshkol_region_unwind_to() promotes
            // this slot by DISPATCHING ON THAT TAG, so a garbage tag that
            // happens to read as a heap pointer sends the evacuator deep-walking
            // an arbitrary address. Pack first, exactly as every other caller
            // that hands a codegen result to the tagged-value runtime does.
            result = ensureTaggedValue(result);
            builder->CreateStore(result, result_alloca);

            // #341: promote the result out AND tear the region down in one call.
            // eshkol_region_unwind_to promotes in place (so the slot holds the
            // surviving value afterwards), restores the allocation slot, then
            // pops — the same three steps, in the same order, that region-close
            // and the raise/continuation unwind paths perform.
            builder->CreateCall(region_unwind_fn,
                                {region_mark, result_alloca,
                                 ConstantInt::get(int64_type, 1)});
            result = builder->CreateLoad(tagged_value_type, result_alloca, "escaped_result");
        } else {
            // No result to promote, but the region must still come down.
            builder->CreateCall(region_unwind_fn,
                                {region_mark,
                                 ConstantPointerNull::get(PointerType::getUnqual(*context)),
                                 ConstantInt::get(int64_type, 0)});
        }

        // ESH-0039: Restore the previous arena slot now that the region is gone.
        // Allocations after the region must NOT target the (now-freed) region
        // arena. The unwind above already promoted the result into the parent /
        // global arena, so it survives.
        // eshkol_region_leave is the counterpart to eshkol_region_enter and is a
        // no-op when enter declined to hijack (parallel/worker context).
        //
        // #341: eshkol_region_unwind_to already restored the slot from the
        // region's recorded entry token, so in the normal path this is an
        // idempotent re-store of the same pointer. It is retained deliberately as
        // the belt-and-braces case for a region_push that DECLINED (stack
        // overflow): the depth never changed, so the mark-based unwind is a no-op
        // and this is the only thing that puts the slot back.
        builder->CreateCall(region_leave_fn, {saved_arena});

        if (!result) {
            result = packNullToTaggedValue();
        }

        return result;
    }

Value* EshkolLLVMCodeGen::codegenOwned(const eshkol_operations_t* op) {
        if (!op || !op->owned_op.value) {
            eshkol_error("Invalid owned expression: missing value");
            return packNullToTaggedValue();
        }

        eshkol_debug("Generating owned expression");

        Value* value = codegenAST(op->owned_op.value);
        if (!value) return packNullToTaggedValue();
        return codegenOwnedValue(value);
    }

Value* EshkolLLVMCodeGen::codegenOwnedValue(Value* value) {
        if (!value) return packNullToTaggedValue();

        // Only set LINEAR flag for heap-allocated values that have a writable arena object header
        Value* type = getTaggedValueType(value);
        Value* base_type = getBaseType(type);
        Value* is_heap = builder->CreateICmpEQ(base_type, ConstantInt::get(int8_type, ESHKOL_VALUE_HEAP_PTR));
        Value* is_callable = builder->CreateICmpEQ(base_type, ConstantInt::get(int8_type, ESHKOL_VALUE_CALLABLE));
        Value* has_header = builder->CreateOr(is_heap, is_callable);

        Function* func = builder->GetInsertBlock()->getParent();
        BasicBlock* check_writable_bb = BasicBlock::Create(*context, "owned_check_writable", func);
        BasicBlock* set_linear_bb = BasicBlock::Create(*context, "owned_set_linear", func);
        BasicBlock* done_bb = BasicBlock::Create(*context, "owned_done", func);
        builder->CreateCondBr(has_header, check_writable_bb, done_bb);

        builder->SetInsertPoint(check_writable_bb);
        Value* ptr_int = unpackInt64FromTaggedValue(value);
        Value* ptr = builder->CreateIntToPtr(ptr_int, builder->getPtrTy());
        if (!wasm_codegen_ && !freestanding_codegen_ && !module->getTargetTriple().isWasm()) {
            FunctionCallee has_writable_fn = module->getOrInsertFunction(
                "eshkol_object_has_writable_header",
                FunctionType::get(int8_type, {builder->getPtrTy()}, false));
            Value* writable = builder->CreateICmpNE(
                builder->CreateCall(has_writable_fn, {ptr}),
                ConstantInt::get(int8_type, 0));
            builder->CreateCondBr(writable, set_linear_bb, done_bb);
        } else {
            builder->CreateBr(set_linear_bb);
        }

        // Set LINEAR flag on object header
        builder->SetInsertPoint(set_linear_bb);
        // Object header: [subtype(1)][flags(1)][ref_count(2)][size(4)]
        // Flags byte is at data_ptr - 7
        Value* flags_ptr = builder->CreateGEP(int8_type, ptr, ConstantInt::get(int64_type, eshkol::CodegenContext::headerFieldOffset(eshkol::CodegenContext::ObjectHeaderField::Flags)));
        Value* old_flags = builder->CreateLoad(int8_type, flags_ptr, "owned_flags");
        Value* new_flags = builder->CreateOr(old_flags, ConstantInt::get(int8_type, ESHKOL_OBJ_FLAG_LINEAR));
        builder->CreateStore(new_flags, flags_ptr);
        builder->CreateBr(done_bb);

        builder->SetInsertPoint(done_bb);
        return value;
    }

// Codegen for (move value) - transfers ownership, unless `move` is shadowed
// by a user-defined function or lexical/global binding in scope.
Value* EshkolLLVMCodeGen::codegenMove(const eshkol_operations_t* op) {
        if (!op || !op->move_op.value) {
            eshkol_error("Invalid move expression: missing value");
            return packNullToTaggedValue();
        }

        const bool move_shadowed =
            symbol_table.count("move") || global_symbol_table.count("move") ||
            function_table.count("move") ||
            (eshkol::llvm_codegen_detail::replModeEnabled() &&
             (eshkol::llvm_codegen_detail::replFunctionAddresses().count("move") ||
              eshkol::llvm_codegen_detail::replSymbolAddresses().count("move")));
        if (move_shadowed) {
            eshkol_ast_t func_ast = {};
            func_ast.type = ESHKOL_VAR;
            func_ast.variable.id = const_cast<char*>("move");
            eshkol_ast_t arg_ast = *op->move_op.value;
            eshkol_operations_t call_op = {};
            call_op.op = ESHKOL_CALL_OP;
            call_op.call_op.func = &func_ast;
            call_op.call_op.num_vars = 1;
            call_op.call_op.variables = &arg_ast;
            return codegenCall(&call_op);
        }

        eshkol_debug("Generating move expression");

        Value* value = codegenAST(op->move_op.value);
        if (!value) return packNullToTaggedValue();
        return codegenMoveValue(op, value);
    }

Value* EshkolLLVMCodeGen::codegenMoveValue(const eshkol_operations_t* op, Value* value) {
        if (!op || !op->move_op.value || !value) return packNullToTaggedValue();

        const eshkol_ast_t* source = op->move_op.value;
        if (source->type != ESHKOL_VAR || !source->variable.id) return value;
        Value* storage = nullptr;
        auto local = symbol_table.find(source->variable.id);
        if (local != symbol_table.end()) {
            storage = local->second;
        } else {
            auto global = global_symbol_table.find(source->variable.id);
            if (global != global_symbol_table.end()) storage = global->second;
        }
        // Ownership belongs to a binding. Clear only mutable tagged slots.
        if (auto* slot = dyn_cast_or_null<AllocaInst>(storage)) {
            if (slot->getAllocatedType() == tagged_value_type)
                builder->CreateStore(packNullToTaggedValue(), slot);
        } else if (auto* global = dyn_cast_or_null<GlobalVariable>(storage)) {
            if (!global->isConstant() && global->getValueType() == tagged_value_type)
                builder->CreateStore(packNullToTaggedValue(), global);
        }
        return value;
    }

Value* EshkolLLVMCodeGen::codegenBorrow(const eshkol_operations_t* op) {
        if (!op || !op->borrow_op.value || !op->borrow_op.body) {
            eshkol_error("Invalid borrow expression: missing value or body");
            return packNullToTaggedValue();
        }

        eshkol_debug("Generating borrow expression with %llu body expressions",
                    (unsigned long long)op->borrow_op.num_body_exprs);

        Value* borrowed_value = codegenAST(op->borrow_op.value);
        if (!borrowed_value) return packNullToTaggedValue();

        // Alloca to save the flags pointer (null if not writable arena object)
        Value* flags_ptr_alloca = builder->CreateAlloca(builder->getPtrTy(), nullptr, "borrow_fptr");
        builder->CreateStore(ConstantPointerNull::get(PointerType::get(*context, 0)), flags_ptr_alloca);

        // Check if heap-allocated (has writable object header)
        Value* type = getTaggedValueType(borrowed_value);
        Value* base_type = getBaseType(type);
        Value* is_heap = builder->CreateICmpEQ(base_type, ConstantInt::get(int8_type, ESHKOL_VALUE_HEAP_PTR));
        Value* is_callable = builder->CreateICmpEQ(base_type, ConstantInt::get(int8_type, ESHKOL_VALUE_CALLABLE));
        Value* has_header = builder->CreateOr(is_heap, is_callable);

        // Track whether THIS borrow scope acquired the BORROWED bit (nest-safe)
        Value* acquired_borrow_alloca = builder->CreateAlloca(int1_type, nullptr, "borrow_acquired");
        builder->CreateStore(ConstantInt::getFalse(*context), acquired_borrow_alloca);

        Function* func = builder->GetInsertBlock()->getParent();
        BasicBlock* check_writable_bb = BasicBlock::Create(*context, "borrow_check_writable", func);
        BasicBlock* set_borrow_bb = BasicBlock::Create(*context, "borrow_set", func);
        BasicBlock* body_bb = BasicBlock::Create(*context, "borrow_body", func);
        builder->CreateCondBr(has_header, check_writable_bb, body_bb);

        builder->SetInsertPoint(check_writable_bb);
        Value* ptr_int = unpackInt64FromTaggedValue(borrowed_value);
        Value* ptr = builder->CreateIntToPtr(ptr_int, builder->getPtrTy());
        if (!wasm_codegen_ && !freestanding_codegen_ && !module->getTargetTriple().isWasm()) {
            FunctionCallee has_writable_fn = module->getOrInsertFunction(
                "eshkol_object_has_writable_header",
                FunctionType::get(int8_type, {builder->getPtrTy()}, false));
            Value* writable = builder->CreateICmpNE(
                builder->CreateCall(has_writable_fn, {ptr}),
                ConstantInt::get(int8_type, 0));
            builder->CreateCondBr(writable, set_borrow_bb, body_bb);
        } else {
            builder->CreateBr(set_borrow_bb);
        }

        // Set BORROWED flag (only clear on exit if it was not already set)
        builder->SetInsertPoint(set_borrow_bb);
        Value* flags_ptr = builder->CreateGEP(int8_type, ptr, ConstantInt::get(int64_type, eshkol::CodegenContext::headerFieldOffset(eshkol::CodegenContext::ObjectHeaderField::Flags)));
        Value* old_flags = builder->CreateLoad(int8_type, flags_ptr, "borrow_flags");
        Value* already_borrowed = builder->CreateICmpNE(
            builder->CreateAnd(old_flags, ConstantInt::get(int8_type, ESHKOL_OBJ_FLAG_BORROWED)),
            ConstantInt::get(int8_type, 0));
        Value* newly_acquired = builder->CreateNot(already_borrowed);
        Value* new_flags = builder->CreateOr(old_flags, ConstantInt::get(int8_type, ESHKOL_OBJ_FLAG_BORROWED));
        builder->CreateStore(new_flags, flags_ptr);
        builder->CreateStore(flags_ptr, flags_ptr_alloca);  // Save for cleanup
        builder->CreateStore(newly_acquired, acquired_borrow_alloca);
        builder->CreateBr(body_bb);

        // Execute body expressions
        builder->SetInsertPoint(body_bb);
        Value* result = nullptr;
        for (uint64_t i = 0; i < op->borrow_op.num_body_exprs; i++) {
            result = codegenAST(&op->borrow_op.body[i]);
        }

        // Clear BORROWED flag only if this scope set it
        BasicBlock* clear_borrow_bb = BasicBlock::Create(*context, "borrow_clear", func);
        BasicBlock* done_bb = BasicBlock::Create(*context, "borrow_done", func);
        Value* should_clear = builder->CreateLoad(int1_type, acquired_borrow_alloca);
        builder->CreateCondBr(should_clear, clear_borrow_bb, done_bb);

        builder->SetInsertPoint(clear_borrow_bb);
        Value* saved_flags_ptr = builder->CreateLoad(builder->getPtrTy(), flags_ptr_alloca);
        Value* current_flags = builder->CreateLoad(int8_type, saved_flags_ptr, "borrow_cur_flags");
        Value* cleared_flags = builder->CreateAnd(current_flags,
            ConstantInt::get(int8_type, static_cast<uint8_t>(~ESHKOL_OBJ_FLAG_BORROWED)));
        builder->CreateStore(cleared_flags, saved_flags_ptr);
        builder->CreateBr(done_bb);

        builder->SetInsertPoint(done_bb);
        return result ? result : packNullToTaggedValue();
    }

Value* EshkolLLVMCodeGen::codegenShared(const eshkol_operations_t* op) {
        if (!op || !op->shared_op.value) {
            eshkol_error("Invalid shared expression: missing value");
            return packNullToTaggedValue();
        }

        eshkol_debug("Generating shared expression");

        Value* value = codegenAST(op->shared_op.value);
        if (!value) return packNullToTaggedValue();
        return codegenSharedValue(value);
    }

Value* EshkolLLVMCodeGen::codegenSharedValue(Value* value) {
        if (!value) return packNullToTaggedValue();

        // Only set SHARED flag for heap-allocated values
        Value* type = getTaggedValueType(value);
        Value* base_type = getBaseType(type);
        Value* is_heap = builder->CreateICmpEQ(base_type, ConstantInt::get(int8_type, ESHKOL_VALUE_HEAP_PTR));
        Value* is_callable = builder->CreateICmpEQ(base_type, ConstantInt::get(int8_type, ESHKOL_VALUE_CALLABLE));
        Value* has_header = builder->CreateOr(is_heap, is_callable);

        Function* func = builder->GetInsertBlock()->getParent();
        BasicBlock* check_writable_bb = BasicBlock::Create(*context, "shared_check_writable", func);
        BasicBlock* set_shared_bb = BasicBlock::Create(*context, "shared_set", func);
        BasicBlock* done_bb = BasicBlock::Create(*context, "shared_done", func);
        builder->CreateCondBr(has_header, check_writable_bb, done_bb);

        builder->SetInsertPoint(check_writable_bb);
        Value* ptr_int = unpackInt64FromTaggedValue(value);
        Value* ptr = builder->CreateIntToPtr(ptr_int, builder->getPtrTy());
        if (!wasm_codegen_ && !freestanding_codegen_ && !module->getTargetTriple().isWasm()) {
            FunctionCallee has_writable_fn = module->getOrInsertFunction(
                "eshkol_object_has_writable_header",
                FunctionType::get(int8_type, {builder->getPtrTy()}, false));
            Value* writable = builder->CreateICmpNE(
                builder->CreateCall(has_writable_fn, {ptr}),
                ConstantInt::get(int8_type, 0));
            builder->CreateCondBr(writable, set_shared_bb, done_bb);
        } else {
            builder->CreateBr(set_shared_bb);
        }

        // Set SHARED flag and initialize ref_count to 1
        builder->SetInsertPoint(set_shared_bb);
        // Object header: [subtype(1)][flags(1)][ref_count(2)][size(4)]
        // flags at data_ptr - 7, ref_count at data_ptr - 6
        Value* flags_ptr = builder->CreateGEP(int8_type, ptr, ConstantInt::get(int64_type, eshkol::CodegenContext::headerFieldOffset(eshkol::CodegenContext::ObjectHeaderField::Flags)));
        Value* old_flags = builder->CreateLoad(int8_type, flags_ptr, "shared_flags");
        // Set SHARED, clear LINEAR (shared and owned are mutually exclusive)
        Value* cleared_linear = builder->CreateAnd(old_flags,
            ConstantInt::get(int8_type, static_cast<uint8_t>(~ESHKOL_OBJ_FLAG_LINEAR)));
        Value* new_flags = builder->CreateOr(cleared_linear, ConstantInt::get(int8_type, ESHKOL_OBJ_FLAG_SHARED));
        builder->CreateStore(new_flags, flags_ptr);

#if ESHKOL_MEMORY_ABI_VERSION < 2
        // ABI v1 only: ref_count is i16 at data_ptr - 6.
        // ABI v2 reserves `aux` (must remain 0) and has no header refcount field.
        Value* refcount_ptr = builder->CreateGEP(int8_type, ptr, ConstantInt::get(int64_type, eshkol::CodegenContext::headerFieldOffset(eshkol::CodegenContext::ObjectHeaderField::RefCount)));
        Value* refcount_typed = builder->CreatePointerCast(refcount_ptr, builder->getPtrTy());
        builder->CreateStore(ConstantInt::get(int16_type, 1), refcount_typed);
#endif
        builder->CreateBr(done_bb);

        builder->SetInsertPoint(done_bb);
        return value;
    }

Value* EshkolLLVMCodeGen::codegenWeakRef(const eshkol_operations_t* op) {
        if (!op || !op->weak_ref_op.value) {
            eshkol_error("Invalid weak-ref expression: missing value");
            return packNullToTaggedValue();
        }

        eshkol_debug("Generating weak-ref expression");

        Value* value = codegenAST(op->weak_ref_op.value);
        if (!value) return packNullToTaggedValue();

        // Only set WEAK flag for heap-allocated values
        Value* type = getTaggedValueType(value);
        Value* base_type = getBaseType(type);
        Value* is_heap = builder->CreateICmpEQ(base_type, ConstantInt::get(int8_type, ESHKOL_VALUE_HEAP_PTR));
        Value* is_callable = builder->CreateICmpEQ(base_type, ConstantInt::get(int8_type, ESHKOL_VALUE_CALLABLE));
        Value* has_header = builder->CreateOr(is_heap, is_callable);

        Function* func = builder->GetInsertBlock()->getParent();
        BasicBlock* check_writable_bb = BasicBlock::Create(*context, "weak_check_writable", func);
        BasicBlock* set_weak_bb = BasicBlock::Create(*context, "weak_set", func);
        BasicBlock* done_bb = BasicBlock::Create(*context, "weak_done", func);
        builder->CreateCondBr(has_header, check_writable_bb, done_bb);

        builder->SetInsertPoint(check_writable_bb);
        Value* ptr_int = unpackInt64FromTaggedValue(value);
        Value* ptr = builder->CreateIntToPtr(ptr_int, builder->getPtrTy());
        if (!wasm_codegen_ && !freestanding_codegen_ && !module->getTargetTriple().isWasm()) {
            FunctionCallee has_writable_fn = module->getOrInsertFunction(
                "eshkol_object_has_writable_header",
                FunctionType::get(int8_type, {builder->getPtrTy()}, false));
            Value* writable = builder->CreateICmpNE(
                builder->CreateCall(has_writable_fn, {ptr}),
                ConstantInt::get(int8_type, 0));
            builder->CreateCondBr(writable, set_weak_bb, done_bb);
        } else {
            builder->CreateBr(set_weak_bb);
        }

        // Set WEAK flag (does NOT increment ref_count — weak refs don't prevent collection)
        builder->SetInsertPoint(set_weak_bb);
        Value* flags_ptr = builder->CreateGEP(int8_type, ptr, ConstantInt::get(int64_type, eshkol::CodegenContext::headerFieldOffset(eshkol::CodegenContext::ObjectHeaderField::Flags)));
        Value* old_flags = builder->CreateLoad(int8_type, flags_ptr, "weak_flags");
        Value* new_flags = builder->CreateOr(old_flags, ConstantInt::get(int8_type, ESHKOL_OBJ_FLAG_WEAK));
        builder->CreateStore(new_flags, flags_ptr);
        builder->CreateBr(done_bb);

        builder->SetInsertPoint(done_bb);
        return value;
    }

Value* EshkolLLVMCodeGen::differentiate(const eshkol_ast_t* expr, const char* var) {
        if (!expr || !var) return nullptr;
        
        // Variable should already be in symbol table from lambda parameter
        // No need to create placeholder - we're building symbolic expressions!
        
        Value* result = nullptr;
        
        switch (expr->type) {
            case ESHKOL_INT64:
                // Derivative of integer constant is 0 (int64)
                result = ConstantInt::get(int64_type, 0);
                break;
                
            case ESHKOL_DOUBLE:
                // Derivative of double constant is 0.0 (double)
                result = ConstantFP::get(double_type, 0.0);
                break;
                
            case ESHKOL_VAR:
                // Derivative of variable
                if (expr->variable.id && strcmp(expr->variable.id, var) == 0) {
                    // d/dx(x) = 1
                    // Use int64 by default - type-aware ops will convert if needed
                    result = ConstantInt::get(int64_type, 1);
                } else {
                    // d/dx(y) = 0 (where y != x)
                    // Use int64 by default - type-aware ops will convert if needed
                    result = ConstantInt::get(int64_type, 0);
                }
                break;
                
            case ESHKOL_OP:
                result = differentiateOperation(&expr->operation, var);
                break;
                
            default:
                // Unsupported expression type - return 0
                result = ConstantInt::get(int64_type, 0);
                break;
        }
        
        // No symbol table restoration needed - variable stays from lambda context
        return result;
    }

Value* EshkolLLVMCodeGen::differentiateOperation(const eshkol_operations_t* op, const char* var) {
        if (!op) return ConstantInt::get(int64_type, 0);
        
        if (op->op == ESHKOL_CALL_OP && op->call_op.func &&
            op->call_op.func->type == ESHKOL_VAR && op->call_op.func->variable.id) {
            
            std::string func_name = op->call_op.func->variable.id;

            // Addition rule: d/dx(f + g) = f' + g'
            if (func_name == "+" && op->call_op.num_vars >= 2) {
                Value* result = differentiate(&op->call_op.variables[0], var);
                for (uint64_t i = 1; i < op->call_op.num_vars; i++) {
                    Value* term_derivative = differentiate(&op->call_op.variables[i], var);
                    // Type-aware addition
                    result = createTypedAdd(result, term_derivative, &op->call_op.variables[0]);
                }
                return result;
            }
            
            // Subtraction rule: d/dx(f - g) = f' - g'
            else if (func_name == "-" && op->call_op.num_vars == 2) {
                Value* f_prime = differentiate(&op->call_op.variables[0], var);
                Value* g_prime = differentiate(&op->call_op.variables[1], var);
                return createTypedSub(f_prime, g_prime, &op->call_op.variables[0]);
            }
            
            // Product rule: d/dx(f * g) = f' * g + f * g'
            // PHASE 0 FIX: Complete product rule implementation with type handling
            else if (func_name == "*" && op->call_op.num_vars == 2) {
                // Compute derivatives
                Value* f_prime = differentiate(&op->call_op.variables[0], var);
                Value* g_prime = differentiate(&op->call_op.variables[1], var);
                
                // Generate f and g values
                Value* f = codegenAST(&op->call_op.variables[0]);
                Value* g = codegenAST(&op->call_op.variables[1]);
                
                // FIX 2a: Unpack tagged_value if needed (codegenAST now returns tagged_value)
                if (f && f->getType() == tagged_value_type) f = safeExtractInt64(f);
                if (g && g->getType() == tagged_value_type) g = safeExtractInt64(g);
                
                if (!f || !g || !f_prime || !g_prime) {
                    return ConstantInt::get(int64_type, 0);
                }
                
                // General product rule: f' * g + f * g'
                // Handles all cases including x*x -> 1*x + x*1 = 2x
                Value* term1 = createTypedMul(f_prime, g, &op->call_op.variables[0]);
                Value* term2 = createTypedMul(f, g_prime, &op->call_op.variables[0]);
                return createTypedAdd(term1, term2, &op->call_op.variables[0]);
            }
            
            // Division rule: d/dx(f/g) = (f'g - fg')/g²
            // PHASE 0: NEW - Division rule implementation
            else if (func_name == "/" && op->call_op.num_vars == 2) {
                Value* f = codegenAST(&op->call_op.variables[0]);
                Value* g = codegenAST(&op->call_op.variables[1]);
                
                // FIX 2b: Unpack tagged_value if needed
                if (f && f->getType() == tagged_value_type) f = safeExtractInt64(f);
                if (g && g->getType() == tagged_value_type) g = safeExtractInt64(g);
                
                Value* f_prime = differentiate(&op->call_op.variables[0], var);
                Value* g_prime = differentiate(&op->call_op.variables[1], var);
                
                if (!f || !g || !f_prime || !g_prime) {
                    return ConstantFP::get(double_type, 0.0);
                }
                
                // (f'*g - f*g') / g²
                Value* f_prime_g = createTypedMul(f_prime, g, &op->call_op.variables[0]);
                Value* f_g_prime = createTypedMul(f, g_prime, &op->call_op.variables[0]);
                Value* numerator = createTypedSub(f_prime_g, f_g_prime, &op->call_op.variables[0]);
                Value* g_squared = createTypedMul(g, g, &op->call_op.variables[0]);
                
                // Division always returns double
                return createTypedDiv(numerator, g_squared, &op->call_op.variables[0]);
            }
            
            // Sin: d/dx(sin(f)) = cos(f) * f'
            // PHASE 0 FIX: Proper chain rule with cos(f) multiplication
            else if (func_name == "sin" && op->call_op.num_vars == 1) {
                Value* f = codegenAST(&op->call_op.variables[0]);
                
                // FIX 2c: Unpack tagged_value if needed
                if (f && f->getType() == tagged_value_type) f = safeExtractInt64(f);
                
                Value* f_prime = differentiate(&op->call_op.variables[0], var);
                
                if (!f || !f_prime) {
                    return ConstantFP::get(double_type, 0.0);
                }
                
                // Convert f to double for trig functions
                if (f->getType()->isIntegerTy()) {
                    f = builder->CreateSIToFP(f, double_type);
                }
                
                // cos(f) * f'
                Value* cos_f = builder->CreateCall(mathFunc("cos"), {f});
                return createTypedMul(cos_f, f_prime, &op->call_op.variables[0]);
            }
            
            // Cos: d/dx(cos(f)) = -sin(f) * f'
            // PHASE 0 FIX: Proper chain rule with -sin(f) multiplication
            else if (func_name == "cos" && op->call_op.num_vars == 1) {
                Value* f = codegenAST(&op->call_op.variables[0]);
                
                // FIX 2d: Unpack tagged_value if needed
                if (f && f->getType() == tagged_value_type) f = safeExtractInt64(f);
                
                Value* f_prime = differentiate(&op->call_op.variables[0], var);
                
                if (!f || !f_prime) {
                    return ConstantFP::get(double_type, 0.0);
                }
                
                // Convert f to double for trig functions
                if (f->getType()->isIntegerTy()) {
                    f = builder->CreateSIToFP(f, double_type);
                }
                
                // -sin(f) * f'
                Value* sin_f = builder->CreateCall(mathFunc("sin"), {f});
                Value* neg_sin_f = builder->CreateFNeg(sin_f);
                return createTypedMul(neg_sin_f, f_prime, &op->call_op.variables[0]);
            }
            
            // Exponential: d/dx(exp(f)) = exp(f) * f'
            // PHASE 0: NEW - Exponential rule
            else if (func_name == "exp" && op->call_op.num_vars == 1) {
                Value* f = codegenAST(&op->call_op.variables[0]);
                
                // FIX 2e: Unpack tagged_value if needed
                if (f && f->getType() == tagged_value_type) f = safeExtractInt64(f);
                
                Value* f_prime = differentiate(&op->call_op.variables[0], var);
                
                if (!f || !f_prime) {
                    return ConstantFP::get(double_type, 0.0);
                }
                
                // Convert f to double for exp
                if (f->getType()->isIntegerTy()) {
                    f = builder->CreateSIToFP(f, double_type);
                }
                
                // exp(f) * f'
                Value* exp_f = builder->CreateCall(mathFunc("exp"), {f});
                return createTypedMul(exp_f, f_prime, &op->call_op.variables[0]);
            }
            
            // Natural log: d/dx(log(f)) = f' / f
            // PHASE 0: NEW - Logarithm rule
            else if (func_name == "log" && op->call_op.num_vars == 1) {
                Value* f = codegenAST(&op->call_op.variables[0]);
                
                // FIX 2f: Unpack tagged_value if needed
                if (f && f->getType() == tagged_value_type) f = safeExtractInt64(f);
                
                Value* f_prime = differentiate(&op->call_op.variables[0], var);
                
                if (!f || !f_prime) {
                    return ConstantFP::get(double_type, 0.0);
                }
                
                // Convert f to double for log
                if (f->getType()->isIntegerTy()) {
                    f = builder->CreateSIToFP(f, double_type);
                }
                
                // f' / f (division always returns double)
                return createTypedDiv(f_prime, f, &op->call_op.variables[0]);
            }
            
            // Power rule: d/dx(f^n) = n * f^(n-1) * f' (constant exponent)
            // Generalized: d/dx[f^g] = f^g * (g' * ln(f) + g * f'/f) (variable exponent)
            else if ((func_name == "pow" || func_name == "expt") && op->call_op.num_vars == 2) {
                // Check if exponent is constant
                if (op->call_op.variables[1].type == ESHKOL_INT64 ||
                    op->call_op.variables[1].type == ESHKOL_DOUBLE) {
                    
                    Value* f = codegenAST(&op->call_op.variables[0]);
                    Value* n = codegenAST(&op->call_op.variables[1]);
                    
                    // FIX 2g: Unpack tagged_value if needed
                    if (f && f->getType() == tagged_value_type) f = safeExtractInt64(f);
                    if (n && n->getType() == tagged_value_type) n = safeExtractInt64(n);
                    
                    Value* f_prime = differentiate(&op->call_op.variables[0], var);
                    
                    if (!f || !n || !f_prime) {
                        return ConstantFP::get(double_type, 0.0);
                    }
                    
                    // Convert to double for pow
                    if (f->getType()->isIntegerTy()) {
                        f = builder->CreateSIToFP(f, double_type);
                    }
                    if (n->getType()->isIntegerTy()) {
                        n = builder->CreateSIToFP(n, double_type);
                    }
                    
                    // n * f^(n-1) * f'
                    Value* one = ConstantFP::get(double_type, 1.0);
                    Value* n_minus_1 = builder->CreateFSub(n, one);
                    Value* f_power = builder->CreateCall(mathFunc("pow"), {f, n_minus_1});
                    Value* n_times_power = builder->CreateFMul(n, f_power);
                    
                    // Result is always double for pow
                    if (f_prime->getType()->isIntegerTy()) {
                        f_prime = builder->CreateSIToFP(f_prime, double_type);
                    }
                    return builder->CreateFMul(n_times_power, f_prime);
                }
                // Non-constant exponent: d/dx[f^g] = f^g * (g' * ln(f) + g * f'/f)
                else {
                    Value* f = codegenAST(&op->call_op.variables[0]);
                    Value* g = codegenAST(&op->call_op.variables[1]);

                    if (f && f->getType() == tagged_value_type) f = safeExtractInt64(f);
                    if (g && g->getType() == tagged_value_type) g = safeExtractInt64(g);

                    Value* f_prime = differentiate(&op->call_op.variables[0], var);
                    Value* g_prime = differentiate(&op->call_op.variables[1], var);

                    if (!f || !g || !f_prime || !g_prime) {
                        eshkol_error("derivative: null operand in power rule with variable exponent");
                        return ConstantFP::get(double_type, 0.0);
                    }

                    if (f->getType()->isIntegerTy()) f = builder->CreateSIToFP(f, double_type);
                    if (g->getType()->isIntegerTy()) g = builder->CreateSIToFP(g, double_type);
                    if (f_prime->getType()->isIntegerTy()) f_prime = builder->CreateSIToFP(f_prime, double_type);
                    if (g_prime->getType()->isIntegerTy()) g_prime = builder->CreateSIToFP(g_prime, double_type);

                    // f^g
                    Value* f_to_g = builder->CreateCall(mathFunc("pow"), {f, g}, "f_to_g");
                    // ln(f)
                    Value* ln_f = builder->CreateCall(mathFunc("log"), {f}, "ln_f");
                    // g' * ln(f)
                    Value* term1 = builder->CreateFMul(g_prime, ln_f, "gp_ln_f");
                    // f'/f
                    Value* fp_over_f = builder->CreateFDiv(f_prime, f, "fp_over_f");
                    // g * f'/f
                    Value* term2 = builder->CreateFMul(g, fp_over_f, "g_fp_f");
                    // g' * ln(f) + g * f'/f
                    Value* sum = builder->CreateFAdd(term1, term2, "deriv_sum");
                    // f^g * (g' * ln(f) + g * f'/f)
                    return builder->CreateFMul(f_to_g, sum, "pow_deriv");
                }
            }
            
            // Square root: d/dx(sqrt(f)) = f' / (2*sqrt(f))
            // PHASE 0: BONUS - Sqrt rule
            else if (func_name == "sqrt" && op->call_op.num_vars == 1) {
                Value* f = codegenAST(&op->call_op.variables[0]);
                
                // FIX 2h: Unpack tagged_value if needed
                if (f && f->getType() == tagged_value_type) f = safeExtractInt64(f);
                
                Value* f_prime = differentiate(&op->call_op.variables[0], var);
                
                if (!f || !f_prime) {
                    return ConstantFP::get(double_type, 0.0);
                }
                
                // Convert to double for sqrt
                if (f->getType()->isIntegerTy()) {
                    f = builder->CreateSIToFP(f, double_type);
                }
                
                // f' / (2*sqrt(f))
                Value* sqrt_f = builder->CreateCall(mathFunc("sqrt"), {f});
                Value* two = ConstantFP::get(double_type, 2.0);
                Value* two_sqrt_f = builder->CreateFMul(two, sqrt_f);
                
                if (f_prime->getType()->isIntegerTy()) {
                    f_prime = builder->CreateSIToFP(f_prime, double_type);
                }
                return builder->CreateFDiv(f_prime, two_sqrt_f);
            }
        }
        
        // Unknown operation - return 0
        return ConstantInt::get(int64_type, 0);
    }

Value* EshkolLLVMCodeGen::codegenVectorToString(const eshkol_operations_t* op) {
        // vector-to-string: (vector-to-string vector)
        // Converts a vector to a string representation like "[1, 2, 3]"
        if (op->call_op.num_vars != 1) {
            eshkol_arity_error_current("vector-to-string requires exactly 1 argument: vector");
            return nullptr;
        }

        Value* tensor_val = codegenAST(&op->call_op.variables[0]);
        if (!tensor_val) return nullptr;

        // Extract the tensor pointer from tagged value or load from pointer
        Value* tensor_ptr_int;
        if (tensor_val->getType() == tagged_value_type) {
            // It's a tagged value - extract the pointer directly
            tensor_ptr_int = unpackInt64FromTaggedValue(tensor_val);
        } else if (tensor_val->getType()->isPointerTy()) {
            // It's a pointer to tagged value - load it
            Value* loaded = builder->CreateLoad(tagged_value_type, tensor_val);
            tensor_ptr_int = unpackInt64FromTaggedValue(loaded);
        } else {
            // Assume it's already an int64 pointer value
            tensor_ptr_int = tensor_val;
        }

        // Use class member tensor_type (shared by all tensor operations)
        
        Value* tensor_ptr = builder->CreateIntToPtr(tensor_ptr_int, builder->getPtrTy());
        
        // Get tensor properties
        Value* elements_field_ptr = builder->CreateStructGEP(tensor_type, tensor_ptr, 2);
        Value* elements_ptr = builder->CreateLoad(PointerType::getUnqual(*context), elements_field_ptr);
        Value* typed_elements_ptr = builder->CreatePointerCast(elements_ptr, builder->getPtrTy());
        
        Value* total_elements_field_ptr = builder->CreateStructGEP(tensor_type, tensor_ptr, 3);
        Value* total_elements = builder->CreateLoad(int64_type, total_elements_field_ptr);
        
        // M1 CONSOLIDATION: Use arena allocation for temporary string buffers (OALR compliant)
        // Dynamic buffer: each element needs ~24 chars ("%g") + 2 (", ") = 26 bytes
        // Plus brackets and null terminator. Cap at 65536 to prevent excessive allocation.
        Value* per_elem = ConstantInt::get(int64_type, 26);
        Value* raw_size = builder->CreateMul(total_elements, per_elem);
        Value* raw_size_plus = builder->CreateAdd(raw_size, ConstantInt::get(int64_type, 16));
        // Clamp: max(256, min(65536, raw_size_plus))
        Value* clamped_max = builder->CreateSelect(
            builder->CreateICmpUGT(raw_size_plus, ConstantInt::get(int64_type, 65536)),
            ConstantInt::get(int64_type, 65536), raw_size_plus);
        Value* buffer_size = builder->CreateSelect(
            builder->CreateICmpULT(clamped_max, ConstantInt::get(int64_type, 256)),
            ConstantInt::get(int64_type, 256), clamped_max);
        // Compute max elements that fit safely: (buffer_size - 16) / 26
        Value* safe_max = builder->CreateUDiv(
            builder->CreateSub(buffer_size, ConstantInt::get(int64_type, 16)), per_elem);
        Value* arena_ptr = getArenaPtr();
        Value* string_buffer = builder->CreateCall(mem->getArenaAllocate(), {arena_ptr, buffer_size});
        Value* typed_string_buffer = builder->CreatePointerCast(string_buffer, builder->getPtrTy());
        
        // Start with opening bracket "["
        Value* bracket_str = codegenString("[");
        Function* strcpy_func = function_table["strcpy"];
        if (!strcpy_func) {
            // Create strcpy declaration if it doesn't exist
            Type* char_ptr_type = PointerType::getUnqual(*context);
            FunctionType* strcpy_type = FunctionType::get(char_ptr_type, {char_ptr_type, char_ptr_type}, false);
            strcpy_func = Function::Create(strcpy_type, Function::ExternalLinkage, "strcpy", module.get());
            function_table["strcpy"] = strcpy_func;
        }
        Function* strcat_func = function_table["strcat"];
        if (!strcat_func) {
            // Create strcat declaration if it doesn't exist
            Type* char_ptr_type = PointerType::getUnqual(*context);
            FunctionType* strcat_type = FunctionType::get(char_ptr_type, {char_ptr_type, char_ptr_type}, false);
            strcat_func = Function::Create(strcat_type, Function::ExternalLinkage, "strcat", module.get());
            function_table["strcat"] = strcat_func;
        }
        Function* snprintf_func = function_table["snprintf"];
        if (!snprintf_func) {
            // Create snprintf declaration if it doesn't exist
            Type* char_ptr_type = PointerType::getUnqual(*context);
            Type* int_type = int32_type;
            FunctionType* snprintf_type = FunctionType::get(int_type, {char_ptr_type, int64_type, char_ptr_type}, true);
            snprintf_func = Function::Create(snprintf_type, Function::ExternalLinkage, "snprintf", module.get());
            function_table["snprintf"] = snprintf_func;
        }
        
        // Copy opening bracket to buffer
        builder->CreateCall(strcpy_func, {typed_string_buffer, bracket_str});
        
        // Create loop to add each element
        Function* current_func = builder->GetInsertBlock()->getParent();
        BasicBlock* loop_condition = BasicBlock::Create(*context, "vec_str_loop_cond", current_func);
        BasicBlock* loop_body = BasicBlock::Create(*context, "vec_str_loop_body", current_func);
        BasicBlock* loop_exit = BasicBlock::Create(*context, "vec_str_loop_exit", current_func);
        
        // Initialize loop counter
        Value* loop_counter = builder->CreateAlloca(int64_type, nullptr, "vec_str_counter");
        builder->CreateStore(ConstantInt::get(int64_type, 0), loop_counter);
        
        // Jump to loop condition
        builder->CreateBr(loop_condition);
        
        // Loop condition: check if counter < total_elements AND counter < safe_max
        builder->SetInsertPoint(loop_condition);
        Value* current_index = builder->CreateLoad(int64_type, loop_counter);
        Value* below_total = builder->CreateICmpULT(current_index, total_elements);
        Value* below_safe = builder->CreateICmpULT(current_index, safe_max);
        Value* loop_cmp = builder->CreateAnd(below_total, below_safe);
        builder->CreateCondBr(loop_cmp, loop_body, loop_exit);
        
        // Loop body: append current element to string
        builder->SetInsertPoint(loop_body);
        
        // Load current element
        Value* elem_ptr = builder->CreateGEP(int64_type, typed_elements_ptr, current_index);
        Value* current_elem = builder->CreateLoad(int64_type, elem_ptr);
        
        // Check if this is not the first element (add comma and space)
        Value* is_first = builder->CreateICmpEQ(current_index, ConstantInt::get(int64_type, 0));
        BasicBlock* add_comma = BasicBlock::Create(*context, "add_comma", current_func);
        BasicBlock* skip_comma = BasicBlock::Create(*context, "skip_comma", current_func);
        BasicBlock* add_number = BasicBlock::Create(*context, "add_number", current_func);
        
        builder->CreateCondBr(is_first, skip_comma, add_comma);
        
        // Add comma and space for non-first elements
        builder->SetInsertPoint(add_comma);
        Value* comma_str = codegenString(", ");
        builder->CreateCall(strcat_func, {typed_string_buffer, comma_str});
        builder->CreateBr(add_number);
        
        // Skip comma for first element
        builder->SetInsertPoint(skip_comma);
        builder->CreateBr(add_number);
        
        // Add the number
        builder->SetInsertPoint(add_number);

        // M1 CONSOLIDATION: Use arena allocation for temporary number buffer (OALR compliant)
        Value* num_buffer_size = ConstantInt::get(int64_type, 32);
        Value* num_arena_ptr = getArenaPtr();
        Value* num_buffer = builder->CreateCall(mem->getArenaAllocate(), {num_arena_ptr, num_buffer_size});
        Value* typed_num_buffer = builder->CreatePointerCast(num_buffer, builder->getPtrTy());

        // Tensor elements are stored as i64 bits of doubles - bitcast to double for formatting
        Value* elem_double = builder->CreateBitCast(current_elem, Type::getDoubleTy(*context));

        // Format number as string using snprintf with %g format for doubles
        Value* format_str = codegenString("%g");
        builder->CreateCall(snprintf_func, {typed_num_buffer, num_buffer_size, format_str, elem_double});
        
        // Concatenate number to result string
        builder->CreateCall(strcat_func, {typed_string_buffer, typed_num_buffer});
        
        // Increment loop counter
        Value* next_index = builder->CreateAdd(current_index, ConstantInt::get(int64_type, 1));
        builder->CreateStore(next_index, loop_counter);
        
        // Jump back to condition check
        builder->CreateBr(loop_condition);
        
        // Loop exit: add truncation marker if needed, then closing bracket
        builder->SetInsertPoint(loop_exit);
        Value* exit_index = builder->CreateLoad(int64_type, loop_counter);
        Value* was_truncated = builder->CreateICmpULT(exit_index, total_elements);
        Function* exit_func = builder->GetInsertBlock()->getParent();
        BasicBlock* trunc_bb = BasicBlock::Create(*context, "trunc_marker", exit_func);
        BasicBlock* close_bb = BasicBlock::Create(*context, "close_bracket", exit_func);
        builder->CreateCondBr(was_truncated, trunc_bb, close_bb);

        builder->SetInsertPoint(trunc_bb);
        Value* trunc_str = codegenString(", ...");
        builder->CreateCall(strcat_func, {typed_string_buffer, trunc_str});
        builder->CreateBr(close_bb);

        builder->SetInsertPoint(close_bb);
        Value* close_bracket_str = codegenString("]");
        builder->CreateCall(strcat_func, {typed_string_buffer, close_bracket_str});
        
        // Copy the temporary formatting buffer into a canonical header-tagged
        // string. A raw arena allocation has no HEAP_SUBTYPE_STRING header and
        // was previously rendered as (#<unknown>).
        FunctionCallee copy_string = module->getOrInsertFunction(
            "eshkol_runtime_copy_string",
            FunctionType::get(PointerType::getUnqual(*context),
                {PointerType::getUnqual(*context), PointerType::getUnqual(*context)}, false));
        Value* result_string = builder->CreateCall(copy_string, {arena_ptr, typed_string_buffer});
        return packPtrToTaggedValue(result_string, ESHKOL_VALUE_HEAP_PTR);
    }

Value* EshkolLLVMCodeGen::codegenMatrixToString(const eshkol_operations_t* op) {
        // matrix-to-string: (matrix-to-string matrix)
        // Converts a matrix to a string representation like "[[1, 2], [3, 4]]"
        if (op->call_op.num_vars != 1) {
            eshkol_arity_error_current("matrix-to-string requires exactly 1 argument: matrix");
            return nullptr;
        }

        Value* tensor_val = codegenAST(&op->call_op.variables[0]);
        if (!tensor_val) return nullptr;

        // Extract the tensor pointer from tagged value or load from pointer
        Value* tensor_ptr_int;
        if (tensor_val->getType() == tagged_value_type) {
            // It's a tagged value - extract the pointer directly
            tensor_ptr_int = unpackInt64FromTaggedValue(tensor_val);
        } else if (tensor_val->getType()->isPointerTy()) {
            // It's a pointer to tagged value - load it
            Value* loaded = builder->CreateLoad(tagged_value_type, tensor_val);
            tensor_ptr_int = unpackInt64FromTaggedValue(loaded);
        } else {
            // Assume it's already an int64 pointer value
            tensor_ptr_int = tensor_val;
        }

        // Use class member tensor_type (shared by all tensor operations)
        Value* tensor_ptr = builder->CreateIntToPtr(tensor_ptr_int, builder->getPtrTy());
        
        // Get tensor properties
        Value* dims_field_ptr = builder->CreateStructGEP(tensor_type, tensor_ptr, 0);
        Value* dims_ptr = builder->CreateLoad(PointerType::getUnqual(*context), dims_field_ptr);
        Value* typed_dims_ptr = builder->CreatePointerCast(dims_ptr, builder->getPtrTy());

        Value* elements_field_ptr = builder->CreateStructGEP(tensor_type, tensor_ptr, 2);
        Value* elements_ptr = builder->CreateLoad(PointerType::getUnqual(*context), elements_field_ptr);
        Value* typed_elements_ptr = builder->CreatePointerCast(elements_ptr, builder->getPtrTy());

        // Get dimensions (assuming 2D matrix)
        Value* rows_ptr = builder->CreateGEP(int64_type, typed_dims_ptr,
                                            ConstantInt::get(int64_type, 0));
        Value* rows = builder->CreateLoad(int64_type, rows_ptr);

        Value* cols_ptr = builder->CreateGEP(int64_type, typed_dims_ptr,
                                            ConstantInt::get(int64_type, 1));
        Value* cols = builder->CreateLoad(int64_type, cols_ptr);
        
        // M1 CONSOLIDATION: Use arena allocation for temporary string buffer (OALR compliant)
        Value* buffer_size = ConstantInt::get(int64_type, 2048);
        Value* arena_ptr = getArenaPtr();
        Value* string_buffer = builder->CreateCall(mem->getArenaAllocate(), {arena_ptr, buffer_size});
        Value* typed_string_buffer = builder->CreatePointerCast(string_buffer, builder->getPtrTy());
        
        // Get string functions - create declarations if they don't exist
        Function* strcpy_func = function_table["strcpy"];
        if (!strcpy_func) {
            Type* char_ptr_type = PointerType::getUnqual(*context);
            FunctionType* strcpy_type = FunctionType::get(char_ptr_type, {char_ptr_type, char_ptr_type}, false);
            strcpy_func = Function::Create(strcpy_type, Function::ExternalLinkage, "strcpy", module.get());
            function_table["strcpy"] = strcpy_func;
        }
        
        Function* strcat_func = function_table["strcat"];
        if (!strcat_func) {
            Type* char_ptr_type = PointerType::getUnqual(*context);
            FunctionType* strcat_type = FunctionType::get(char_ptr_type, {char_ptr_type, char_ptr_type}, false);
            strcat_func = Function::Create(strcat_type, Function::ExternalLinkage, "strcat", module.get());
            function_table["strcat"] = strcat_func;
        }
        
        Function* sprintf_func = function_table["sprintf"];
        if (!sprintf_func) {
            Type* char_ptr_type = PointerType::getUnqual(*context);
            Type* int_type = int32_type;
            FunctionType* sprintf_type = FunctionType::get(int_type, {char_ptr_type, char_ptr_type}, true);
            sprintf_func = Function::Create(sprintf_type, Function::ExternalLinkage, "sprintf", module.get());
            function_table["sprintf"] = sprintf_func;
        }
        
        // Start with opening bracket "["
        Value* open_bracket_str = codegenString("[");
        builder->CreateCall(strcpy_func, {typed_string_buffer, open_bracket_str});
        
        // Create nested loops for rows and columns
        Function* current_func = builder->GetInsertBlock()->getParent();
        BasicBlock* outer_loop_cond = BasicBlock::Create(*context, "matrix_outer_cond", current_func);
        BasicBlock* outer_loop_body = BasicBlock::Create(*context, "matrix_outer_body", current_func);
        BasicBlock* inner_loop_cond = BasicBlock::Create(*context, "matrix_inner_cond", current_func);
        BasicBlock* inner_loop_body = BasicBlock::Create(*context, "matrix_inner_body", current_func);
        BasicBlock* inner_loop_exit = BasicBlock::Create(*context, "matrix_inner_exit", current_func);
        BasicBlock* outer_loop_exit = BasicBlock::Create(*context, "matrix_outer_exit", current_func);
        
        // Initialize row counter
        Value* row_counter = builder->CreateAlloca(int64_type, nullptr, "row_counter");
        builder->CreateStore(ConstantInt::get(int64_type, 0), row_counter);
        
        // Jump to outer loop condition
        builder->CreateBr(outer_loop_cond);
        
        // Outer loop condition: check if row < rows
        builder->SetInsertPoint(outer_loop_cond);
        Value* current_row = builder->CreateLoad(int64_type, row_counter);
        Value* outer_cmp = builder->CreateICmpULT(current_row, rows);
        builder->CreateCondBr(outer_cmp, outer_loop_body, outer_loop_exit);
        
        // Outer loop body: process each row
        builder->SetInsertPoint(outer_loop_body);
        
        // Add comma for non-first rows
        Value* is_first_row = builder->CreateICmpEQ(current_row, ConstantInt::get(int64_type, 0));
        BasicBlock* add_row_comma = BasicBlock::Create(*context, "add_row_comma", current_func);
        BasicBlock* skip_row_comma = BasicBlock::Create(*context, "skip_row_comma", current_func);
        
        builder->CreateCondBr(is_first_row, skip_row_comma, add_row_comma);
        
        builder->SetInsertPoint(add_row_comma);
        Value* row_comma_str = codegenString(", ");
        builder->CreateCall(strcat_func, {typed_string_buffer, row_comma_str});
        builder->CreateBr(skip_row_comma);
        
        builder->SetInsertPoint(skip_row_comma);
        
        // Add opening bracket for row
        Value* row_open_str = codegenString("[");
        builder->CreateCall(strcat_func, {typed_string_buffer, row_open_str});
        
        // Initialize column counter
        Value* col_counter = builder->CreateAlloca(int64_type, nullptr, "col_counter");
        builder->CreateStore(ConstantInt::get(int64_type, 0), col_counter);
        
        // Jump to inner loop
        builder->CreateBr(inner_loop_cond);
        
        // Inner loop condition: check if col < cols
        builder->SetInsertPoint(inner_loop_cond);
        Value* current_col = builder->CreateLoad(int64_type, col_counter);
        Value* inner_cmp = builder->CreateICmpULT(current_col, cols);
        builder->CreateCondBr(inner_cmp, inner_loop_body, inner_loop_exit);
        
        // Inner loop body: process each element
        builder->SetInsertPoint(inner_loop_body);
        
        // Add comma for non-first columns
        Value* is_first_col = builder->CreateICmpEQ(current_col, ConstantInt::get(int64_type, 0));
        BasicBlock* add_col_comma = BasicBlock::Create(*context, "add_col_comma", current_func);
        BasicBlock* skip_col_comma = BasicBlock::Create(*context, "skip_col_comma", current_func);
        BasicBlock* add_element = BasicBlock::Create(*context, "add_element", current_func);
        
        builder->CreateCondBr(is_first_col, skip_col_comma, add_col_comma);
        
        builder->SetInsertPoint(add_col_comma);
        Value* col_comma_str = codegenString(", ");
        builder->CreateCall(strcat_func, {typed_string_buffer, col_comma_str});
        builder->CreateBr(add_element);
        
        builder->SetInsertPoint(skip_col_comma);
        builder->CreateBr(add_element);
        
        builder->SetInsertPoint(add_element);
        
        // Calculate linear index: row * cols + col
        Value* linear_index = builder->CreateMul(current_row, cols);
        linear_index = builder->CreateAdd(linear_index, current_col);
        
        // Load element
        Value* elem_ptr = builder->CreateGEP(int64_type, typed_elements_ptr, linear_index);
        Value* current_elem = builder->CreateLoad(int64_type, elem_ptr);
        
        // M1 CONSOLIDATION: Use arena allocation for temporary number buffer (OALR compliant)
        Value* num_buffer_size = ConstantInt::get(int64_type, 32);
        Value* num_arena_ptr = getArenaPtr();
        Value* num_buffer = builder->CreateCall(mem->getArenaAllocate(), {num_arena_ptr, num_buffer_size});
        Value* typed_num_buffer = builder->CreatePointerCast(num_buffer, builder->getPtrTy());

        // Tensor elements are stored as i64 bits of doubles - bitcast to double for formatting
        Value* elem_double = builder->CreateBitCast(current_elem, Type::getDoubleTy(*context));

        Value* format_str = codegenString("%g");
        builder->CreateCall(sprintf_func, {typed_num_buffer, format_str, elem_double});

        // Add element to result
        builder->CreateCall(strcat_func, {typed_string_buffer, typed_num_buffer});
        
        // Increment column counter
        Value* next_col = builder->CreateAdd(current_col, ConstantInt::get(int64_type, 1));
        builder->CreateStore(next_col, col_counter);
        
        // Jump back to inner condition
        builder->CreateBr(inner_loop_cond);
        
        // Inner loop exit: close row bracket
        builder->SetInsertPoint(inner_loop_exit);
        Value* row_close_str = codegenString("]");
        builder->CreateCall(strcat_func, {typed_string_buffer, row_close_str});
        
        // Increment row counter
        Value* next_row = builder->CreateAdd(current_row, ConstantInt::get(int64_type, 1));
        builder->CreateStore(next_row, row_counter);
        
        // Jump back to outer condition
        builder->CreateBr(outer_loop_cond);
        
        // Outer loop exit: close matrix bracket
        builder->SetInsertPoint(outer_loop_exit);
        Value* close_bracket_str = codegenString("]");
        builder->CreateCall(strcat_func, {typed_string_buffer, close_bracket_str});
        
        FunctionCallee copy_string = module->getOrInsertFunction(
            "eshkol_runtime_copy_string",
            FunctionType::get(PointerType::getUnqual(*context),
                {PointerType::getUnqual(*context), PointerType::getUnqual(*context)}, false));
        Value* result_string = builder->CreateCall(copy_string, {arena_ptr, typed_string_buffer});
        return packPtrToTaggedValue(result_string, ESHKOL_VALUE_HEAP_PTR);
    }

Value* EshkolLLVMCodeGen::codegenCompoundCarCdr(const eshkol_operations_t* op, const std::string& pattern) {
        if (op->call_op.num_vars != 1) {
            eshkol_arity_error_current("compound car/cdr requires exactly 1 argument");
            return nullptr;
        }

        Value* current = codegenAST(&op->call_op.variables[0]);
        if (!current) return nullptr;
        current = ensureTaggedValue(current);

        Function* current_func = builder->GetInsertBlock()->getParent();

        // Compound accessors are specified as ordinary right-to-left car/cdr
        // composition. Guard every intermediate with the same pair contract
        // instead of treating a null/non-pair as a value and continuing.
        auto emitIsPair = [&](Value* value) -> Value* {
            Value* base_type = getBaseType(getTaggedValueType(value));
            Value* is_legacy_type = builder->CreateICmpEQ(base_type,
                ConstantInt::get(int8_type, ESHKOL_VALUE_CONS_PTR));
            Value* ptr_int = safeExtractInt64(value);
            Value* is_nonnull = builder->CreateICmpNE(ptr_int,
                ConstantInt::get(int64_type, 0));
            Value* is_legacy_pair = builder->CreateAnd(is_legacy_type, is_nonnull);
            Value* is_heap_pair = tagged_->isCons(value);
            return builder->CreateOr(is_legacy_pair, is_heap_pair);
        };

        auto emitNotPairRaise = [&](char step, const std::string& prefix) {
            FunctionCallee raise_not_pair = module->getOrInsertFunction(
                "eshkol_raise_not_pair",
                FunctionType::get(void_type, {builder->getPtrTy()}, false));
            const char* message = step == 'a'
                ? "car: argument is not a pair"
                : "cdr: argument is not a pair";
            Value* error_message = eshkol::llvm_compat::createGlobalString(*builder,
                message, prefix + "_not_pair");
            builder->CreateCall(raise_not_pair, {error_message});
            builder->CreateUnreachable();
        };

        // VECTOR/TENSOR OPTIMIZATION: For flat vectors, compound accessors can directly index
        // Pattern like "ad" (cadr) = element 1, "add" (caddr) = element 2, etc.
        // Only works for patterns that end with 'a' (returning an element, not a sublist)
        if (current->getType() == tagged_value_type) {
            // Count 'd' operations to get the element index
            // For "ad": index = 1, for "add": index = 2, etc.
            int d_count = 0;
            bool ends_with_a = false;
            for (int i = pattern.length() - 1; i >= 0; i--) {
                if (pattern[i] == 'd') d_count++;
                else if (i == 0 && pattern[i] == 'a') ends_with_a = true;
            }

            // Only optimize simple patterns like cadr, caddr that access flat vectors
            // With consolidated types, CONS/VECTOR/TENSOR all use HEAP_PTR - must check subtype in header
            if (ends_with_a && d_count > 0 && d_count == (int)pattern.length() - 1) {
                Value* input_type = getTaggedValueType(current);
                Value* input_base_type = getBaseType(input_type);

                // First check if it's a HEAP_PTR type
                Value* is_heap_ptr = builder->CreateICmpEQ(input_base_type,
                    ConstantInt::get(int8_type, ESHKOL_VALUE_HEAP_PTR));

                BasicBlock* subtype_probe = BasicBlock::Create(*context,
                    "compound_subtype_probe", current_func);
                BasicBlock* vector_opt = BasicBlock::Create(*context,
                    "compound_vector_opt", current_func);
                BasicBlock* list_fallback = BasicBlock::Create(*context,
                    "compound_list_fallback", current_func);
                BasicBlock* compound_final = BasicBlock::Create(*context,
                    "compound_final", current_func);

                // Reading ptr-8 is only valid for a HEAP_PTR. Non-heap values
                // take the checked list path and raise there.
                builder->CreateCondBr(is_heap_ptr, subtype_probe, list_fallback);
                builder->SetInsertPoint(subtype_probe);

                // If HEAP_PTR, read the subtype from the object header to distinguish cons/vector/tensor
                Value* obj_ptr_int = unpackInt64FromTaggedValue(current);
                Value* obj_ptr = builder->CreateIntToPtr(obj_ptr_int, builder->getPtrTy());
                Value* header_ptr = builder->CreateGEP(int8_type, obj_ptr,
                    ConstantInt::get(int64_type, eshkol::CodegenContext::headerFieldOffset(eshkol::CodegenContext::ObjectHeaderField::Subtype)));
                Value* subtype = builder->CreateLoad(int8_type, header_ptr, "subtype");

                // Check subtypes - HEAP_SUBTYPE_VECTOR=2, HEAP_SUBTYPE_TENSOR=3
                Value* is_vector_subtype = builder->CreateICmpEQ(subtype,
                    ConstantInt::get(int8_type, HEAP_SUBTYPE_VECTOR));
                Value* is_tensor_subtype = builder->CreateICmpEQ(subtype,
                    ConstantInt::get(int8_type, HEAP_SUBTYPE_TENSOR));

                // It's a vector/tensor type when its heap subtype says so.
                Value* is_vector_or_tensor = builder->CreateOr(is_vector_subtype, is_tensor_subtype);
                builder->CreateCondBr(is_vector_or_tensor, vector_opt, list_fallback);

                // VECTOR OPTIMIZATION: Directly return element at index d_count
                builder->SetInsertPoint(vector_opt);

                BasicBlock* scheme_vec_opt = BasicBlock::Create(*context, "compound_scheme_vec", current_func);
                BasicBlock* tensor_opt = BasicBlock::Create(*context, "compound_tensor", current_func);
                BasicBlock* vector_merge = BasicBlock::Create(*context, "compound_vector_merge", current_func);

                builder->CreateCondBr(is_vector_subtype, scheme_vec_opt, tensor_opt);

                // Scheme vector: element at d_count
                // Layout: [length (8 bytes)][elem0 (16 bytes)][elem1 (16 bytes)]...
                builder->SetInsertPoint(scheme_vec_opt);
                Value* vec_ptr_int = unpackInt64FromTaggedValue(current);
                Value* vec_ptr = builder->CreateIntToPtr(vec_ptr_int, builder->getPtrTy());
                // Skip 8-byte length field to get to elements base
                Value* elem_base = builder->CreateGEP(int8_type, vec_ptr,
                    ConstantInt::get(int64_type, 8));
                Value* elem_offset = ConstantInt::get(int64_type, d_count);
                Value* elem_ptr = builder->CreateGEP(tagged_value_type, elem_base, elem_offset);
                Value* scheme_result = builder->CreateLoad(tagged_value_type, elem_ptr);
                builder->CreateBr(vector_merge);
                BasicBlock* scheme_exit = builder->GetInsertBlock();

                // Tensor: element at d_count with AD-awareness
                builder->SetInsertPoint(tensor_opt);
                Value* tensor_ptr_int = unpackInt64FromTaggedValue(current);
                Value* tensor_ptr = builder->CreateIntToPtr(tensor_ptr_int, builder->getPtrTy());
                Value* elems_ptr_ptr = builder->CreateStructGEP(tensor_type, tensor_ptr, 2);
                Value* elems_ptr = builder->CreateLoad(builder->getPtrTy(), elems_ptr_ptr);

                Value* idx_const = ConstantInt::get(int64_type, d_count);
                Value* tensor_elem_ptr = builder->CreateGEP(int64_type, elems_ptr, idx_const);
                Value* elem_as_int64 = builder->CreateLoad(int64_type, tensor_elem_ptr);

                // AD-aware: check if double or AD node
                Value* in_ad_mode = builder->CreateLoad(int1_type, ad_mode_active);

                BasicBlock* tensor_ad = BasicBlock::Create(*context, "compound_tensor_ad", current_func);
                BasicBlock* tensor_normal = BasicBlock::Create(*context, "compound_tensor_normal", current_func);
                BasicBlock* tensor_merge = BasicBlock::Create(*context, "compound_tensor_merge", current_func);

                builder->CreateCondBr(in_ad_mode, tensor_ad, tensor_normal);

                // AD mode
                builder->SetInsertPoint(tensor_ad);
                Value* ad_exp_mask = ConstantInt::get(int64_type, 0x7FF0000000000000ULL);
                Value* ad_exp_bits = builder->CreateAnd(elem_as_int64, ad_exp_mask);
                Value* ad_has_exp = builder->CreateICmpNE(ad_exp_bits,
                    ConstantInt::get(int64_type, 0));
                // Also require the candidate below the pointer ceiling: a zero
                // exponent field alone admits every subnormal double, so real
                // data was read back as a tape-node address.
                Value* ad_below_ceiling = builder->CreateICmpULT(elem_as_int64,
                    ConstantInt::get(int64_type, 0x0001000000000000ULL));
                Value* ad_double_like = builder->CreateOr(ad_has_exp,
                    builder->CreateNot(ad_below_ceiling));

                BasicBlock* ad_double = BasicBlock::Create(*context, "compound_ad_double", current_func);
                BasicBlock* ad_node = BasicBlock::Create(*context, "compound_ad_node", current_func);

                builder->CreateCondBr(ad_double_like, ad_double, ad_node);

                builder->SetInsertPoint(ad_double);
                Value* ad_d = builder->CreateBitCast(elem_as_int64, double_type);
                Value* ad_double_tagged = packDoubleToTaggedValue(ad_d);
                builder->CreateBr(tensor_merge);
                BasicBlock* ad_double_exit = builder->GetInsertBlock();

                builder->SetInsertPoint(ad_node);
                Value* ad_ptr = builder->CreateIntToPtr(elem_as_int64, PointerType::getUnqual(*context));
                Value* ad_node_tagged = packPtrToTaggedValue(ad_ptr, ESHKOL_VALUE_CALLABLE);
                builder->CreateBr(tensor_merge);
                BasicBlock* ad_node_exit = builder->GetInsertBlock();

                // Normal mode
                builder->SetInsertPoint(tensor_normal);
                Value* normal_d = builder->CreateBitCast(elem_as_int64, double_type);
                Value* normal_double_tagged = packDoubleToTaggedValue(normal_d);
                builder->CreateBr(tensor_merge);
                BasicBlock* normal_exit = builder->GetInsertBlock();

                // Tensor merge
                builder->SetInsertPoint(tensor_merge);
                PHINode* tensor_phi = builder->CreatePHI(tagged_value_type, 3);
                tensor_phi->addIncoming(ad_double_tagged, ad_double_exit);
                tensor_phi->addIncoming(ad_node_tagged, ad_node_exit);
                tensor_phi->addIncoming(normal_double_tagged, normal_exit);
                builder->CreateBr(vector_merge);
                BasicBlock* tensor_exit = builder->GetInsertBlock();

                // Vector merge
                builder->SetInsertPoint(vector_merge);
                PHINode* vector_phi = builder->CreatePHI(tagged_value_type, 2);
                vector_phi->addIncoming(scheme_result, scheme_exit);
                vector_phi->addIncoming(tensor_phi, tensor_exit);
                builder->CreateBr(compound_final);
                BasicBlock* vector_merge_exit = builder->GetInsertBlock();

                // List fallback: use the original loop-based approach
                builder->SetInsertPoint(list_fallback);

                // We need to continue with the list-based approach here
                // Store the entry point for the list fallback
                Value* list_result = current;

                // Apply each operation in reverse order (right-to-left)
                for (int i = pattern.length() - 1; i >= 0; i--) {
                    char c = pattern[i];

                    Value* is_pair = emitIsPair(list_result);
                    Value* ptr_int = safeExtractInt64(list_result);

                    BasicBlock* null_block = BasicBlock::Create(*context,
                        std::string("fb_") + c + "_not_pair", current_func);
                    BasicBlock* valid_block = BasicBlock::Create(*context,
                        std::string("fb_") + c + "_valid", current_func);
                    BasicBlock* continue_block = BasicBlock::Create(*context,
                        std::string("fb_") + c + "_continue", current_func);

                    builder->CreateCondBr(is_pair, valid_block, null_block);

                    builder->SetInsertPoint(null_block);
                    emitNotPairRaise(c, std::string("fb_") + c);

                    builder->SetInsertPoint(valid_block);
                    Value* cons_ptr = builder->CreateIntToPtr(ptr_int, builder->getPtrTy());

                    // The slot is loaded whole (SW-183); see TaggedValueCodegen::loadConsSlot.
                    Value* extract_phi = tagged_->loadConsSlot(cons_ptr, c != 'a');
                    BasicBlock* extract_exit = builder->GetInsertBlock();
                    builder->CreateBr(continue_block);

                    builder->SetInsertPoint(continue_block);
                    PHINode* result_phi = builder->CreatePHI(tagged_value_type, 1);
                    result_phi->addIncoming(extract_phi, extract_exit);

                    list_result = result_phi;
                }

                builder->CreateBr(compound_final);
                BasicBlock* list_exit = builder->GetInsertBlock();

                // Final merge
                builder->SetInsertPoint(compound_final);
                PHINode* final_phi = builder->CreatePHI(tagged_value_type, 2);
                final_phi->addIncoming(vector_phi, vector_merge_exit);
                final_phi->addIncoming(list_result, list_exit);

                return final_phi;
            }
        }

        // Apply each operation in reverse order (right-to-left)
        // For cadr: apply 'd' (cdr) first, then 'a' (car)
        for (int i = pattern.length() - 1; i >= 0; i--) {
            char c = pattern[i];
            
            Value* is_pair = emitIsPair(current);

            // CRITICAL FIX: Safely extract i64 from possibly-tagged value
            Value* ptr_int = safeExtractInt64(current);
            
            BasicBlock* null_block = BasicBlock::Create(*context,
                std::string("compound_") + c + "_not_pair", current_func);
            BasicBlock* valid_block = BasicBlock::Create(*context,
                std::string("compound_") + c + "_valid", current_func);
            BasicBlock* continue_block = BasicBlock::Create(*context,
                std::string("compound_") + c + "_continue", current_func);
            
            builder->CreateCondBr(is_pair, valid_block, null_block);
            
            // A failed intermediate car/cdr raises; it is never a value.
            builder->SetInsertPoint(null_block);
            emitNotPairRaise(c, std::string("compound_") + c);
            
            // VALID: extract car or cdr using tagged cons cell helpers
            builder->SetInsertPoint(valid_block);
            Value* cons_ptr = builder->CreateIntToPtr(ptr_int, builder->getPtrTy());
            
            // The slot is loaded whole (SW-183); see TaggedValueCodegen::loadConsSlot.
            Value* extract_phi = tagged_->loadConsSlot(cons_ptr, c != 'a');
            BasicBlock* extract_exit = builder->GetInsertBlock();
            builder->CreateBr(continue_block);
            
            // Continue with the successfully extracted result.
            builder->SetInsertPoint(continue_block);
            PHINode* result_phi = builder->CreatePHI(tagged_value_type, 1);
            result_phi->addIncoming(extract_phi, extract_exit);
            
            current = result_phi;
        }
        
        return current;
    }

// Random number generation: (random) returns double in [0.0, 1.0)

#endif // ESHKOL_LLVM_BACKEND_ENABLED
