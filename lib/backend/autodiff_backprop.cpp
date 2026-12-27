// Extracted modular AutodiffCodegen translation unit (zero behavior change).
#include "autodiff_codegen_internal.h"

#ifdef ESHKOL_LLVM_BACKEND_ENABLED

namespace eshkol {

llvm::Value* AutodiffCodegen::createTape() {
    llvm::Value* arena_ptr = getArenaPtr();
    if (!arena_ptr) return llvm::ConstantPointerNull::get(ctx_.ptrType());

    llvm::Function* alloc_tape = mem_.getArenaAllocateTape();
    if (!alloc_tape) return llvm::ConstantPointerNull::get(ctx_.ptrType());

    return ctx_.builder().CreateCall(alloc_tape, {arena_ptr});
}

/**
 * @brief Emit the reverse-mode backward pass over a recorded AD tape.
 *
 * Seeds the output node's gradient to 1.0 (and, for tensor outputs, an all-ones
 * tensor gradient via the runtime), then walks the tape's nodes in reverse
 * recording order (which is topological for a forward-built graph), calling
 * propagateGradient on each non-null node to distribute gradients to its inputs
 * by the chain rule. Null tape or output pointers are guarded at runtime.
 *
 * @param tape The AD tape recorded during the forward pass.
 * @param output_node The node whose gradient is seeded to 1.0 (the loss/output).
 */
void AutodiffCodegen::backpropagate(llvm::Value* tape, llvm::Value* output_node) {
    // CRITICAL: Add runtime null checks for placeholder functions
    llvm::Function* current_func = ctx_.builder().GetInsertBlock()->getParent();
    if (!current_func) {
        eshkol_error("Backward pass requires active function context");
        return;
    }

    // Create safety check blocks
    llvm::BasicBlock* check_validity = llvm::BasicBlock::Create(ctx_.context(), "backward_check_valid", current_func);
    llvm::BasicBlock* backward_valid = llvm::BasicBlock::Create(ctx_.context(), "backward_valid", current_func);
    llvm::BasicBlock* backward_skip = llvm::BasicBlock::Create(ctx_.context(), "backward_skip", current_func);

    ctx_.builder().CreateBr(check_validity);

    // Check if output node and tape are valid (not null)
    ctx_.builder().SetInsertPoint(check_validity);
    llvm::Value* output_int = ctx_.builder().CreatePtrToInt(output_node, ctx_.int64Type());
    llvm::Value* tape_int = ctx_.builder().CreatePtrToInt(tape, ctx_.int64Type());

    llvm::Value* output_valid = ctx_.builder().CreateICmpNE(output_int, llvm::ConstantInt::get(ctx_.int64Type(), 0));
    llvm::Value* tape_valid = ctx_.builder().CreateICmpNE(tape_int, llvm::ConstantInt::get(ctx_.int64Type(), 0));
    llvm::Value* both_valid = ctx_.builder().CreateAnd(output_valid, tape_valid);

    ctx_.builder().CreateCondBr(both_valid, backward_valid, backward_skip);

    ctx_.builder().SetInsertPoint(backward_valid);

    // AD Phase A counter: one reverse sweep is about to execute.
    ctx_.builder().CreateCall(ctx_.module().getOrInsertFunction(
        "eshkol_ad_count_reverse",
        llvm::FunctionType::get(ctx_.voidType(), {}, false)), {});
    llvm::Value* begin_ok = ctx_.builder().CreateCall(ctx_.module().getOrInsertFunction(
        "arena_tape_begin_backward",
        llvm::FunctionType::get(ctx_.int32Type(), {ctx_.ptrType()}, false)), {tape});
    llvm::BasicBlock* backward_started = llvm::BasicBlock::Create(
        ctx_.context(), "backward_started", current_func);
    ctx_.builder().CreateCondBr(
        ctx_.builder().CreateICmpNE(begin_ok, llvm::ConstantInt::get(ctx_.int32Type(), 0)),
        backward_started, backward_skip);
    ctx_.builder().SetInsertPoint(backward_started);

    // Initialize output gradient = 1.0 (seed for backpropagation)
    storeNodeGradient(output_node, llvm::ConstantFP::get(ctx_.doubleType(), 1.0));

    // Seed tensor gradient: if the output node has tensor_value set,
    // allocate an all-ones tensor gradient (dL/dL = 1 for every element).
    // This is a no-op for scalar nodes (tensor_value == NULL).
    {
        llvm::FunctionType* seed_type = llvm::FunctionType::get(
            ctx_.voidType(), {ctx_.ptrType()}, false);
        llvm::FunctionCallee seed_fn = ctx_.module().getOrInsertFunction(
            "eshkol_seed_tensor_gradient", seed_type);
        ctx_.builder().CreateCall(seed_fn, {output_node});
    }

    // Get number of nodes in tape (runtime value, not compile-time constant)
    llvm::Function* get_count_func = mem_.getArenaTapeGetNodeCount();
    if (!get_count_func) {
        eshkol_error("Backward pass: arena_tape_get_node_count not available");
        ctx_.builder().CreateBr(backward_skip);
        ctx_.builder().SetInsertPoint(backward_skip);
        return;
    }
    llvm::Value* num_nodes = ctx_.builder().CreateCall(get_count_func, {tape});

    // Allocate loop counter for backward traversal (MUST iterate in reverse order)
    llvm::Value* counter = ctx_.builder().CreateAlloca(ctx_.int64Type(), nullptr, "backward_counter");
    if (!counter) {
        eshkol_error("Failed to allocate backward pass counter");
        ctx_.builder().CreateBr(backward_skip);
        ctx_.builder().SetInsertPoint(backward_skip);
        return;
    }

    // Initialize counter = num_nodes (start at end, decrement to 0)
    ctx_.builder().CreateStore(num_nodes, counter);

    // Create loop basic blocks (REQUIRED for LLVM IR structure)
    llvm::BasicBlock* loop_cond = llvm::BasicBlock::Create(ctx_.context(), "backward_loop_cond", current_func);
    llvm::BasicBlock* loop_body = llvm::BasicBlock::Create(ctx_.context(), "backward_loop_body", current_func);
    llvm::BasicBlock* check_node = llvm::BasicBlock::Create(ctx_.context(), "backward_check_node", current_func);
    llvm::BasicBlock* propagate_block = llvm::BasicBlock::Create(ctx_.context(), "backward_propagate", current_func);
    llvm::BasicBlock* skip_node = llvm::BasicBlock::Create(ctx_.context(), "backward_skip_node", current_func);
    llvm::BasicBlock* loop_exit = llvm::BasicBlock::Create(ctx_.context(), "backward_loop_exit", current_func);

    // Jump to loop condition
    ctx_.builder().CreateBr(loop_cond);

    // Loop condition: while (counter > 0)
    ctx_.builder().SetInsertPoint(loop_cond);
    llvm::Value* counter_val = ctx_.builder().CreateLoad(ctx_.int64Type(), counter);
    llvm::Value* counter_gt_zero = ctx_.builder().CreateICmpUGT(counter_val,
        llvm::ConstantInt::get(ctx_.int64Type(), 0));
    ctx_.builder().CreateCondBr(counter_gt_zero, loop_body, loop_exit);

    // Loop body: Process node at index (counter - 1)
    ctx_.builder().SetInsertPoint(loop_body);

    // Decrement counter FIRST to get 0-based index
    llvm::Value* counter_minus_1 = ctx_.builder().CreateSub(counter_val,
        llvm::ConstantInt::get(ctx_.int64Type(), 1));
    ctx_.builder().CreateStore(counter_minus_1, counter);

    // Get node at index using arena_tape_get_node (may return nullptr)
    llvm::Function* get_node_func = mem_.getArenaTapeGetNode();
    llvm::Value* node_ptr = ctx_.builder().CreateCall(get_node_func,
        {tape, counter_minus_1});

    // Null check before propagation (defensive programming)
    ctx_.builder().CreateBr(check_node);

    ctx_.builder().SetInsertPoint(check_node);
    llvm::Value* node_is_null = ctx_.builder().CreateICmpEQ(node_ptr,
        llvm::ConstantPointerNull::get(llvm::PointerType::getUnqual(ctx_.context())));
    ctx_.builder().CreateCondBr(node_is_null, skip_node, propagate_block);

    // Propagate gradient for this node
    ctx_.builder().SetInsertPoint(propagate_block);
    propagateGradient(node_ptr);
    ctx_.builder().CreateBr(skip_node);

    // Skip or continue to next iteration
    ctx_.builder().SetInsertPoint(skip_node);
    ctx_.builder().CreateBr(loop_cond);

    // Loop exit: backward pass complete
    ctx_.builder().SetInsertPoint(loop_exit);
    ctx_.builder().CreateCall(ctx_.module().getOrInsertFunction(
        "arena_tape_end_backward",
        llvm::FunctionType::get(ctx_.voidType(), {ctx_.ptrType()}, false)), {tape});
    ctx_.builder().CreateBr(backward_skip);

    // Skip block: exit point for null/invalid inputs
    ctx_.builder().SetInsertPoint(backward_skip);

    // Run the exact sidecar sweep after the established double sweep.  It is
    // sparse and inert for ordinary nodes, but keeps a bignum/rational mixed
    // Taylor tangent exact all the way to the outer seed node.
    ctx_.builder().CreateCall(ctx_.module().getOrInsertFunction(
        "eshkol_ad_exact_backward",
        llvm::FunctionType::get(ctx_.voidType(),
            {ctx_.ptrType(), ctx_.ptrType()}, false)), {tape, output_node});

    eshkol_debug("Completed backward pass through computational graph");
}

/**
 * @brief Apply the local chain rule for one AD node, pushing gradient into its inputs.
 *
 * Loads the node's accumulated gradient and operation type. Nodes carrying a
 * tensor gradient take a fast path that calls the C runtime tensor backward
 * dispatcher; scalar nodes branch on op type and accumulate the appropriate
 * partial-derivative-weighted gradient into input1 and input2 (e.g. add passes
 * the gradient through unchanged; mul weights each input by the other's value;
 * sin/cos/... apply their derivative). Leaf nodes (constant, variable) have no
 * inputs and are skipped. Called once per node by backpropagate.
 *
 * @param node_ptr The AD node currently being processed in the backward pass.
 */
void AutodiffCodegen::propagateGradient(llvm::Value* node_ptr) {
    if (!node_ptr) return;

    llvm::StructType* ad_node_type = ctx_.adNodeType();

    // Load node type
    llvm::Value* type_ptr = ctx_.builder().CreateStructGEP(ad_node_type, node_ptr, 0);
    llvm::Value* node_type = ctx_.builder().CreateLoad(ctx_.int32Type(), type_ptr);

    // Load node gradient
    llvm::Value* node_grad = loadNodeGradient(node_ptr);

    // Load input pointers
    llvm::Value* input1 = loadNodeInput1(node_ptr);
    llvm::Value* input2 = loadNodeInput2(node_ptr);

    // Branch on operation type to apply correct gradient rules
    llvm::Function* current_func = ctx_.builder().GetInsertBlock()->getParent();

    // Create done block first (referenced by tensor dispatch path below)
    llvm::BasicBlock* done_block = llvm::BasicBlock::Create(ctx_.context(), "grad_done", current_func);

    // === TENSOR NODE FAST PATH ===
    // Select the C runtime tensor backward for any node that IS a tensor node.
    //
    // The discriminator is `tensor_value` (field 6) OR `tensor_gradient`
    // (field 7).  It used to be field 7 alone, and that was one of the three
    // defects that kept the dense tensor AD path unreachable (SW-48):
    // recordADNodeTensor leaves field 7 null, because a node's gradient is not
    // known until the reverse pass reaches it -- so a tensor node that no
    // consumer had reached yet failed the test, fell into the SCALAR dispatch
    // below, and dereferenced the input1/input2 a tensor node legitimately
    // leaves null.  That is the SIGSEGV the ledger records.
    //
    // Field 6 is the honest discriminator: ad_node_t documents it as null for
    // scalar nodes, every tensor producer sets it at record time, and the
    // allocator zeroes it, so no scalar node can pass.  Field 7 stays in the
    // test because the qLLM bridge's C entry points seed it directly on nodes
    // they did not build here.  eshkol_tensor_backward_dispatch bridges a
    // scalar-seeded one-element node into its tensor gradient and returns
    // without touching anything when a larger node has no upstream gradient.
    {
        llvm::Value* tv_field_ptr = ctx_.builder().CreateStructGEP(
            ad_node_type, node_ptr, TypeSystem::AD_NODE_TENSOR_VALUE_IDX);
        llvm::Value* tv_val = ctx_.builder().CreateLoad(ctx_.ptrType(), tv_field_ptr);
        llvm::Value* tg_field_ptr = ctx_.builder().CreateStructGEP(
            ad_node_type, node_ptr, TypeSystem::AD_NODE_TENSOR_GRADIENT_IDX);
        llvm::Value* tg_val = ctx_.builder().CreateLoad(ctx_.ptrType(), tg_field_ptr);
        llvm::Value* null_p =
            llvm::ConstantPointerNull::get(llvm::PointerType::getUnqual(ctx_.context()));
        llvm::Value* has_tensor = ctx_.builder().CreateOr(
            ctx_.builder().CreateICmpNE(tv_val, null_p),
            ctx_.builder().CreateICmpNE(tg_val, null_p));

        llvm::BasicBlock* tensor_dispatch_bb = llvm::BasicBlock::Create(
            ctx_.context(), "tensor_backward_dispatch", current_func);
        llvm::BasicBlock* scalar_dispatch_bb = llvm::BasicBlock::Create(
            ctx_.context(), "scalar_backward_dispatch", current_func);

        ctx_.builder().CreateCondBr(has_tensor, tensor_dispatch_bb, scalar_dispatch_bb);

        // Tensor path: call runtime dispatcher that handles all tensor ops
        ctx_.builder().SetInsertPoint(tensor_dispatch_bb);
        llvm::FunctionType* dispatch_type = llvm::FunctionType::get(
            ctx_.voidType(), {ctx_.ptrType()}, false);
        llvm::FunctionCallee dispatch_fn = ctx_.module().getOrInsertFunction(
            "eshkol_tensor_backward_dispatch", dispatch_type);
        ctx_.builder().CreateCall(dispatch_fn, {node_ptr});
        ctx_.builder().CreateBr(done_block);

        // Continue with scalar dispatch for nodes without tensor gradients
        ctx_.builder().SetInsertPoint(scalar_dispatch_bb);
    }

    // Create blocks for each scalar operation type
    llvm::BasicBlock* add_block = llvm::BasicBlock::Create(ctx_.context(), "grad_add", current_func);
    llvm::BasicBlock* sub_block = llvm::BasicBlock::Create(ctx_.context(), "grad_sub", current_func);
    llvm::BasicBlock* mul_block = llvm::BasicBlock::Create(ctx_.context(), "grad_mul", current_func);
    llvm::BasicBlock* div_block = llvm::BasicBlock::Create(ctx_.context(), "grad_div", current_func);
    llvm::BasicBlock* sin_block = llvm::BasicBlock::Create(ctx_.context(), "grad_sin", current_func);
    llvm::BasicBlock* cos_block = llvm::BasicBlock::Create(ctx_.context(), "grad_cos", current_func);

    // === LEAF NODES (types 0, 1): constants and variables have no inputs to propagate to ===
    llvm::Value* is_constant = ctx_.builder().CreateICmpEQ(node_type, llvm::ConstantInt::get(ctx_.int32Type(), 0));
    llvm::Value* is_variable = ctx_.builder().CreateICmpEQ(node_type, llvm::ConstantInt::get(ctx_.int32Type(), 1));
    llvm::Value* is_leaf = ctx_.builder().CreateOr(is_constant, is_variable);
    llvm::BasicBlock* check_ops = llvm::BasicBlock::Create(ctx_.context(), "check_ops", current_func);
    ctx_.builder().CreateCondBr(is_leaf, done_block, check_ops);

    ctx_.builder().SetInsertPoint(check_ops);

    // Switch on node type (scalar backward passes)
    // For ADD (type=2): gradient flows equally to both inputs
    llvm::Value* is_add = ctx_.builder().CreateICmpEQ(node_type, llvm::ConstantInt::get(ctx_.int32Type(), 2));

    llvm::BasicBlock* check_sub = llvm::BasicBlock::Create(ctx_.context(), "check_sub", current_func);
    ctx_.builder().CreateCondBr(is_add, add_block, check_sub);

    // ADD: dL/dx = dL/dz * 1, dL/dy = dL/dz * 1
    ctx_.builder().SetInsertPoint(add_block);
    if (input1) accumulateGradient(input1, node_grad);
    if (input2) accumulateGradient(input2, node_grad);
    ctx_.builder().CreateBr(done_block);

    // Check for SUB
    ctx_.builder().SetInsertPoint(check_sub);
    llvm::Value* is_sub = ctx_.builder().CreateICmpEQ(node_type, llvm::ConstantInt::get(ctx_.int32Type(), 3));
    llvm::BasicBlock* check_mul = llvm::BasicBlock::Create(ctx_.context(), "check_mul", current_func);
    ctx_.builder().CreateCondBr(is_sub, sub_block, check_mul);

    // SUB: dL/dx = dL/dz * 1, dL/dy = dL/dz * (-1)
    ctx_.builder().SetInsertPoint(sub_block);
    if (input1) accumulateGradient(input1, node_grad);
    if (input2) {
        llvm::Value* neg_grad = ctx_.builder().CreateFNeg(node_grad);
        accumulateGradient(input2, neg_grad);
    }
    ctx_.builder().CreateBr(done_block);

    // Check for MUL
    ctx_.builder().SetInsertPoint(check_mul);
    llvm::Value* is_mul = ctx_.builder().CreateICmpEQ(node_type, llvm::ConstantInt::get(ctx_.int32Type(), 4));
    llvm::BasicBlock* check_div = llvm::BasicBlock::Create(ctx_.context(), "check_div", current_func);
    ctx_.builder().CreateCondBr(is_mul, mul_block, check_div);

    // MUL: dL/dx = dL/dz * y, dL/dy = dL/dz * x
    ctx_.builder().SetInsertPoint(mul_block);
    if (input1 && input2) {
        llvm::Value* input1_val = loadNodeValue(input1);
        llvm::Value* input2_val = loadNodeValue(input2);

        llvm::Value* grad_input1 = ctx_.builder().CreateFMul(node_grad, input2_val);
        llvm::Value* grad_input2 = ctx_.builder().CreateFMul(node_grad, input1_val);

        // DOUBLE BACKWARD: Track degree when multiplying by variable value
        llvm::GlobalVariable* inner_var_node_ptr = ctx_.innerVarNodePtr();
        llvm::GlobalVariable* gradient_x_degree = ctx_.gradientXDegree();

        if (inner_var_node_ptr && gradient_x_degree) {
            // Load stored variable node and its value for comparison
            llvm::Value* stored_var_node = ctx_.builder().CreateLoad(llvm::PointerType::getUnqual(ctx_.context()), inner_var_node_ptr);
            llvm::Value* stored_var_is_valid = ctx_.builder().CreateICmpNE(stored_var_node,
                llvm::ConstantPointerNull::get(llvm::PointerType::getUnqual(ctx_.context())));

            // Only track degree if we have a stored variable node
            llvm::BasicBlock* track_degree_bb = llvm::BasicBlock::Create(ctx_.context(), "track_degree", current_func);
            llvm::BasicBlock* skip_degree_bb = llvm::BasicBlock::Create(ctx_.context(), "skip_degree", current_func);
            llvm::BasicBlock* after_degree_bb = llvm::BasicBlock::Create(ctx_.context(), "after_degree", current_func);

            ctx_.builder().CreateCondBr(stored_var_is_valid, track_degree_bb, skip_degree_bb);

            ctx_.builder().SetInsertPoint(track_degree_bb);
            llvm::Value* var_val = loadNodeValue(stored_var_node);

            // Check node TYPE as well as value to avoid false positives
            llvm::Value* input1_type_ptr = ctx_.builder().CreateStructGEP(ad_node_type, input1, 0);
            llvm::Value* input1_type = ctx_.builder().CreateLoad(ctx_.int32Type(), input1_type_ptr);
            llvm::Value* input1_is_var_type = ctx_.builder().CreateICmpEQ(input1_type, llvm::ConstantInt::get(ctx_.int32Type(), 1));

            llvm::Value* input2_type_ptr = ctx_.builder().CreateStructGEP(ad_node_type, input2, 0);
            llvm::Value* input2_type = ctx_.builder().CreateLoad(ctx_.int32Type(), input2_type_ptr);
            llvm::Value* input2_is_var_type = ctx_.builder().CreateICmpEQ(input2_type, llvm::ConstantInt::get(ctx_.int32Type(), 1));

            // Check if input2 is the variable (by value comparison with tolerance AND type check)
            llvm::Value* diff2 = ctx_.builder().CreateFSub(input2_val, var_val);
            llvm::Function* fabs_intrinsic = ESHKOL_GET_INTRINSIC(&ctx_.module(), llvm::Intrinsic::fabs, {ctx_.doubleType()});
            llvm::Value* abs_diff2 = ctx_.builder().CreateCall(fabs_intrinsic, {diff2});
            llvm::Value* val_matches_2 = ctx_.builder().CreateFCmpOLT(abs_diff2, llvm::ConstantFP::get(ctx_.doubleType(), 1e-10));
            llvm::Value* is_var2 = ctx_.builder().CreateAnd(val_matches_2, input2_is_var_type);

            // Check if input1 is the variable
            llvm::Value* diff1 = ctx_.builder().CreateFSub(input1_val, var_val);
            llvm::Value* abs_diff1 = ctx_.builder().CreateCall(fabs_intrinsic, {diff1});
            llvm::Value* val_matches_1 = ctx_.builder().CreateFCmpOLT(abs_diff1, llvm::ConstantFP::get(ctx_.doubleType(), 1e-10));
            llvm::Value* is_var1 = ctx_.builder().CreateAnd(val_matches_1, input1_is_var_type);

            // Count how many times we multiply by variable value
            llvm::Value* current_degree = ctx_.builder().CreateLoad(ctx_.int64Type(), gradient_x_degree);
            llvm::Value* inc2 = ctx_.builder().CreateSelect(is_var2,
                llvm::ConstantInt::get(ctx_.int64Type(), 1),
                llvm::ConstantInt::get(ctx_.int64Type(), 0));
            llvm::Value* inc1 = ctx_.builder().CreateSelect(is_var1,
                llvm::ConstantInt::get(ctx_.int64Type(), 1),
                llvm::ConstantInt::get(ctx_.int64Type(), 0));
            llvm::Value* total_inc = ctx_.builder().CreateAdd(inc1, inc2);
            llvm::Value* new_degree = ctx_.builder().CreateAdd(current_degree, total_inc);
            ctx_.builder().CreateStore(new_degree, gradient_x_degree);
            ctx_.builder().CreateBr(after_degree_bb);

            ctx_.builder().SetInsertPoint(skip_degree_bb);
            ctx_.builder().CreateBr(after_degree_bb);

            ctx_.builder().SetInsertPoint(after_degree_bb);
        }

        accumulateGradient(input1, grad_input1);
        accumulateGradient(input2, grad_input2);
    }
    ctx_.builder().CreateBr(done_block);

    // Check for DIV
    ctx_.builder().SetInsertPoint(check_div);
    llvm::Value* is_div = ctx_.builder().CreateICmpEQ(node_type, llvm::ConstantInt::get(ctx_.int32Type(), 5));
    llvm::BasicBlock* check_sin = llvm::BasicBlock::Create(ctx_.context(), "check_sin", current_func);
    ctx_.builder().CreateCondBr(is_div, div_block, check_sin);

    // DIV: dL/dx = dL/dz / y, dL/dy = dL/dz * (-x/y²)
    ctx_.builder().SetInsertPoint(div_block);
    if (input1 && input2) {
        llvm::Value* input1_val = loadNodeValue(input1);
        llvm::Value* input2_val = loadNodeValue(input2);

        llvm::Value* grad_input1 = ctx_.builder().CreateFDiv(node_grad, input2_val);

        llvm::Type* scalar = node_grad->getType();
        llvm::FunctionCallee divisor_pullback = ctx_.module().getOrInsertFunction(
            "eshkol_ad_divisor_pullback", llvm::FunctionType::get(scalar, {scalar, scalar, scalar}, false));
        llvm::Value* grad_input2 = ctx_.builder().CreateCall(
            divisor_pullback, {node_grad, input1_val, input2_val});

        accumulateGradient(input1, grad_input1);
        accumulateGradient(input2, grad_input2);
    }
    ctx_.builder().CreateBr(done_block);

    // Check for SIN
    ctx_.builder().SetInsertPoint(check_sin);
    llvm::Value* is_sin = ctx_.builder().CreateICmpEQ(node_type, llvm::ConstantInt::get(ctx_.int32Type(), 6));
    llvm::BasicBlock* check_cos = llvm::BasicBlock::Create(ctx_.context(), "check_cos", current_func);
    ctx_.builder().CreateCondBr(is_sin, sin_block, check_cos);

    // SIN: dL/dx = dL/dz * cos(x)
    ctx_.builder().SetInsertPoint(sin_block);
    if (input1) {
        llvm::Value* input_val = loadNodeValue(input1);
        llvm::Function* cos_func = getMathFunc("cos");
        if (cos_func) {
            llvm::Value* cos_val = ctx_.builder().CreateCall(cos_func, {input_val});
            llvm::Value* grad_input = ctx_.builder().CreateFMul(node_grad, cos_val);
            accumulateGradient(input1, grad_input);
        }
    }
    ctx_.builder().CreateBr(done_block);

    // Check for COS
    ctx_.builder().SetInsertPoint(check_cos);
    llvm::Value* is_cos = ctx_.builder().CreateICmpEQ(node_type, llvm::ConstantInt::get(ctx_.int32Type(), 7));
    llvm::BasicBlock* check_exp = llvm::BasicBlock::Create(ctx_.context(), "check_exp", current_func);
    ctx_.builder().CreateCondBr(is_cos, cos_block, check_exp);

    // COS: dL/dx = dL/dz * (-sin(x))
    ctx_.builder().SetInsertPoint(cos_block);
    if (input1) {
        llvm::Value* input_val = loadNodeValue(input1);
        llvm::Function* sin_func = getMathFunc("sin");
        if (sin_func) {
            llvm::Value* sin_val = ctx_.builder().CreateCall(sin_func, {input_val});
            llvm::Value* neg_sin = ctx_.builder().CreateFNeg(sin_val);
            llvm::Value* grad_input = ctx_.builder().CreateFMul(node_grad, neg_sin);
            accumulateGradient(input1, grad_input);
        }
    }
    ctx_.builder().CreateBr(done_block);

    // Create blocks for additional operations
    llvm::BasicBlock* exp_block = llvm::BasicBlock::Create(ctx_.context(), "grad_exp", current_func);
    llvm::BasicBlock* log_block = llvm::BasicBlock::Create(ctx_.context(), "grad_log", current_func);
    llvm::BasicBlock* pow_block = llvm::BasicBlock::Create(ctx_.context(), "grad_pow", current_func);
    llvm::BasicBlock* neg_block = llvm::BasicBlock::Create(ctx_.context(), "grad_neg", current_func);
    llvm::BasicBlock* relu_block = llvm::BasicBlock::Create(ctx_.context(), "grad_relu", current_func);
    llvm::BasicBlock* sigmoid_block = llvm::BasicBlock::Create(ctx_.context(), "grad_sigmoid", current_func);
    llvm::BasicBlock* softmax_block = llvm::BasicBlock::Create(ctx_.context(), "grad_softmax", current_func);
    llvm::BasicBlock* tanh_block = llvm::BasicBlock::Create(ctx_.context(), "grad_tanh", current_func);
    llvm::BasicBlock* gelu_block = llvm::BasicBlock::Create(ctx_.context(), "grad_gelu", current_func);
    llvm::BasicBlock* leaky_relu_block = llvm::BasicBlock::Create(ctx_.context(), "grad_leaky_relu", current_func);
    llvm::BasicBlock* silu_block = llvm::BasicBlock::Create(ctx_.context(), "grad_silu", current_func);
    llvm::BasicBlock* matmul_block = llvm::BasicBlock::Create(ctx_.context(), "grad_matmul", current_func);
    llvm::BasicBlock* sum_block = llvm::BasicBlock::Create(ctx_.context(), "grad_sum", current_func);
    llvm::BasicBlock* mean_block = llvm::BasicBlock::Create(ctx_.context(), "grad_mean", current_func);
    llvm::BasicBlock* sqrt_block = llvm::BasicBlock::Create(ctx_.context(), "grad_sqrt", current_func);
    llvm::BasicBlock* abs_block = llvm::BasicBlock::Create(ctx_.context(), "grad_abs", current_func);
    llvm::BasicBlock* square_block = llvm::BasicBlock::Create(ctx_.context(), "grad_square", current_func);
    llvm::BasicBlock* max_block = llvm::BasicBlock::Create(ctx_.context(), "grad_max", current_func);
    llvm::BasicBlock* min_block = llvm::BasicBlock::Create(ctx_.context(), "grad_min", current_func);
    llvm::BasicBlock* elu_block = llvm::BasicBlock::Create(ctx_.context(), "grad_elu", current_func);
    llvm::BasicBlock* selu_block = llvm::BasicBlock::Create(ctx_.context(), "grad_selu", current_func);
    llvm::BasicBlock* mish_block = llvm::BasicBlock::Create(ctx_.context(), "grad_mish", current_func);
    llvm::BasicBlock* hardswish_block = llvm::BasicBlock::Create(ctx_.context(), "grad_hardswish", current_func);
    llvm::BasicBlock* hardsigmoid_block = llvm::BasicBlock::Create(ctx_.context(), "grad_hardsigmoid", current_func);
    llvm::BasicBlock* softplus_block = llvm::BasicBlock::Create(ctx_.context(), "grad_softplus", current_func);
    llvm::BasicBlock* celu_block = llvm::BasicBlock::Create(ctx_.context(), "grad_celu", current_func);

    // Check for EXP (type=8)
    ctx_.builder().SetInsertPoint(check_exp);
    llvm::Value* is_exp = ctx_.builder().CreateICmpEQ(node_type, llvm::ConstantInt::get(ctx_.int32Type(), 8));
    llvm::BasicBlock* check_log = llvm::BasicBlock::Create(ctx_.context(), "check_log", current_func);
    ctx_.builder().CreateCondBr(is_exp, exp_block, check_log);

    // EXP: dL/dx = dL/dz * exp(x)
    ctx_.builder().SetInsertPoint(exp_block);
    if (input1) {
        llvm::Value* input_val = loadNodeValue(input1);
        llvm::Function* exp_func = getMathFunc("exp");
        if (exp_func) {
            llvm::Value* exp_val = ctx_.builder().CreateCall(exp_func, {input_val});
            llvm::Value* grad_input = ctx_.builder().CreateFMul(node_grad, exp_val);
            accumulateGradient(input1, grad_input);
        }
    }
    ctx_.builder().CreateBr(done_block);

    // Check for LOG (type=9)
    ctx_.builder().SetInsertPoint(check_log);
    llvm::Value* is_log = ctx_.builder().CreateICmpEQ(node_type, llvm::ConstantInt::get(ctx_.int32Type(), 9));
    llvm::BasicBlock* check_pow = llvm::BasicBlock::Create(ctx_.context(), "check_pow", current_func);
    ctx_.builder().CreateCondBr(is_log, log_block, check_pow);

    // LOG: dL/dx = dL/dz / x
    ctx_.builder().SetInsertPoint(log_block);
    if (input1) {
        llvm::Value* input_val = loadNodeValue(input1);
        llvm::Value* grad_input = ctx_.builder().CreateFDiv(node_grad, input_val);
        accumulateGradient(input1, grad_input);
    }
    ctx_.builder().CreateBr(done_block);

    // Check for POW (type=10)
    ctx_.builder().SetInsertPoint(check_pow);
    llvm::Value* is_pow = ctx_.builder().CreateICmpEQ(node_type, llvm::ConstantInt::get(ctx_.int32Type(), 10));
    llvm::BasicBlock* check_neg = llvm::BasicBlock::Create(ctx_.context(), "check_neg", current_func);
    ctx_.builder().CreateCondBr(is_pow, pow_block, check_neg);

    // POW: dL/dx = dL/dz * y * x^(y-1), dL/dy = dL/dz * x^y * ln(x)
    ctx_.builder().SetInsertPoint(pow_block);
    if (input1 && input2) {
        llvm::Value* base_val = loadNodeValue(input1);
        llvm::Value* exp_val = loadNodeValue(input2);

        llvm::Function* pow_func = getMathFunc("pow");
        llvm::Function* log_func = getMathFunc("log");

        if (pow_func && log_func) {
            // Gradient w.r.t. base: y * x^(y-1) = y * x^y / x
            llvm::Value* one = llvm::ConstantFP::get(ctx_.doubleType(), 1.0);
            llvm::Value* exp_minus_1 = ctx_.builder().CreateFSub(exp_val, one);
            llvm::Value* pow_val = ctx_.builder().CreateCall(pow_func, {base_val, exp_minus_1});
            llvm::Value* base_deriv = ctx_.builder().CreateFMul(exp_val, pow_val);
            llvm::Value* grad_base = ctx_.builder().CreateFMul(node_grad, base_deriv);
            accumulateGradient(input1, grad_base);

            // Gradient w.r.t. exponent: x^y * ln(x)
            llvm::Value* pow_full = ctx_.builder().CreateCall(pow_func, {base_val, exp_val});
            llvm::Value* log_base = ctx_.builder().CreateCall(log_func, {base_val});
            llvm::Value* exp_deriv = ctx_.builder().CreateFMul(pow_full, log_base);
            llvm::Value* grad_exp = ctx_.builder().CreateFMul(node_grad, exp_deriv);
            accumulateGradient(input2, grad_exp);
        }
    }
    ctx_.builder().CreateBr(done_block);

    // Check for NEG (type=11)
    ctx_.builder().SetInsertPoint(check_neg);
    llvm::Value* is_neg = ctx_.builder().CreateICmpEQ(node_type, llvm::ConstantInt::get(ctx_.int32Type(), 11));
    llvm::BasicBlock* check_relu = llvm::BasicBlock::Create(ctx_.context(), "check_relu", current_func);
    ctx_.builder().CreateCondBr(is_neg, neg_block, check_relu);

    // NEG: dL/dx = -dL/dz
    ctx_.builder().SetInsertPoint(neg_block);
    if (input1) {
        llvm::Value* neg_grad = ctx_.builder().CreateFNeg(node_grad);
        accumulateGradient(input1, neg_grad);
    }
    ctx_.builder().CreateBr(done_block);

    // === ML ACTIVATION GRADIENTS ===

    // Check for RELU (type=12)
    ctx_.builder().SetInsertPoint(check_relu);
    llvm::Value* is_relu = ctx_.builder().CreateICmpEQ(node_type, llvm::ConstantInt::get(ctx_.int32Type(), 12));
    llvm::BasicBlock* check_sigmoid = llvm::BasicBlock::Create(ctx_.context(), "check_sigmoid", current_func);
    ctx_.builder().CreateCondBr(is_relu, relu_block, check_sigmoid);

    // RELU: dL/dx = dL/dz * (x > 0 ? 1 : 0)
    ctx_.builder().SetInsertPoint(relu_block);
    if (input1) {
        llvm::Value* input_val = loadNodeValue(input1);
        llvm::Value* zero = llvm::ConstantFP::get(ctx_.doubleType(), 0.0);
        llvm::Value* one = llvm::ConstantFP::get(ctx_.doubleType(), 1.0);
        llvm::Value* is_positive = ctx_.builder().CreateFCmpOGT(input_val, zero);
        llvm::Value* local_grad = ctx_.builder().CreateSelect(is_positive, one, zero);
        llvm::Value* grad_input = ctx_.builder().CreateFMul(node_grad, local_grad);
        accumulateGradient(input1, grad_input);
    }
    ctx_.builder().CreateBr(done_block);

    // Check for SIGMOID (type=13)
    ctx_.builder().SetInsertPoint(check_sigmoid);
    llvm::Value* is_sigmoid = ctx_.builder().CreateICmpEQ(node_type, llvm::ConstantInt::get(ctx_.int32Type(), 13));
    llvm::BasicBlock* check_softmax = llvm::BasicBlock::Create(ctx_.context(), "check_softmax", current_func);
    ctx_.builder().CreateCondBr(is_sigmoid, sigmoid_block, check_softmax);

    // SIGMOID: dL/dx = dL/dz * σ(x) * (1 - σ(x))
    // Note: We can use the node's output value which is σ(x)
    ctx_.builder().SetInsertPoint(sigmoid_block);
    if (input1) {
        llvm::Value* node_val_ptr = ctx_.builder().CreateStructGEP(ad_node_type, node_ptr, 1);
        llvm::Value* sigma_x = ctx_.builder().CreateLoad(ctx_.doubleType(), node_val_ptr);
        llvm::Value* one = llvm::ConstantFP::get(ctx_.doubleType(), 1.0);
        llvm::Value* one_minus_sigma = ctx_.builder().CreateFSub(one, sigma_x);
        llvm::Value* sigma_deriv = ctx_.builder().CreateFMul(sigma_x, one_minus_sigma);
        llvm::Value* grad_input = ctx_.builder().CreateFMul(node_grad, sigma_deriv);
        accumulateGradient(input1, grad_input);
    }
    ctx_.builder().CreateBr(done_block);

    // Check for SOFTMAX (type=14) - Softmax Jacobian: diag(s) - s*s^T
    // Backward: grad_input = s * (grad - dot(grad, s))
    ctx_.builder().SetInsertPoint(check_softmax);
    llvm::Value* is_softmax = ctx_.builder().CreateICmpEQ(node_type, llvm::ConstantInt::get(ctx_.int32Type(), 14));
    llvm::BasicBlock* check_tanh = llvm::BasicBlock::Create(ctx_.context(), "check_tanh", current_func);
    ctx_.builder().CreateCondBr(is_softmax, softmax_block, check_tanh);

    // SOFTMAX backward: grad_input = s * (grad - dot(grad, s))
    // where s = softmax(x) is the forward output stored in the node value.
    // Derivation: Jacobian of softmax is diag(s) - s*s^T,
    // so grad_input_i = sum_j (s_i * delta_ij - s_i * s_j) * grad_j
    //                 = s_i * grad_i - s_i * sum_j(s_j * grad_j)
    //                 = s_i * (grad_i - dot(grad, s))
    ctx_.builder().SetInsertPoint(softmax_block);
    if (input1) {
        llvm::Value* node_val_ptr = ctx_.builder().CreateStructGEP(ad_node_type, node_ptr, 1);
        llvm::Value* s = ctx_.builder().CreateLoad(ctx_.doubleType(), node_val_ptr);
        // dot(grad, s) - for scalar case this is just grad * s
        llvm::Value* dot_grad_s = ctx_.builder().CreateFMul(node_grad, s);
        // grad - dot(grad, s)
        llvm::Value* grad_minus_dot = ctx_.builder().CreateFSub(node_grad, dot_grad_s);
        // s * (grad - dot(grad, s))
        llvm::Value* grad_input = ctx_.builder().CreateFMul(s, grad_minus_dot);
        accumulateGradient(input1, grad_input);
    }
    ctx_.builder().CreateBr(done_block);

    // Check for TANH (type=15)
    ctx_.builder().SetInsertPoint(check_tanh);
    llvm::Value* is_tanh = ctx_.builder().CreateICmpEQ(node_type, llvm::ConstantInt::get(ctx_.int32Type(), 15));
    llvm::BasicBlock* check_gelu = llvm::BasicBlock::Create(ctx_.context(), "check_gelu", current_func);
    ctx_.builder().CreateCondBr(is_tanh, tanh_block, check_gelu);

    // TANH: dL/dx = dL/dz * (1 - tanh²(x))
    ctx_.builder().SetInsertPoint(tanh_block);
    if (input1) {
        llvm::Value* node_val_ptr = ctx_.builder().CreateStructGEP(ad_node_type, node_ptr, 1);
        llvm::Value* tanh_x = ctx_.builder().CreateLoad(ctx_.doubleType(), node_val_ptr);
        llvm::Value* tanh_sq = ctx_.builder().CreateFMul(tanh_x, tanh_x);
        llvm::Value* one = llvm::ConstantFP::get(ctx_.doubleType(), 1.0);
        llvm::Value* tanh_deriv = ctx_.builder().CreateFSub(one, tanh_sq);
        llvm::Value* grad_input = ctx_.builder().CreateFMul(node_grad, tanh_deriv);
        accumulateGradient(input1, grad_input);
    }
    ctx_.builder().CreateBr(done_block);

    // Check for GELU (type=16)
    ctx_.builder().SetInsertPoint(check_gelu);
    llvm::Value* is_gelu = ctx_.builder().CreateICmpEQ(node_type, llvm::ConstantInt::get(ctx_.int32Type(), 16));
    llvm::BasicBlock* check_leaky_relu = llvm::BasicBlock::Create(ctx_.context(), "check_leaky_relu", current_func);
    ctx_.builder().CreateCondBr(is_gelu, gelu_block, check_leaky_relu);

    // GELU: derivative of the tanh approximation used by the forward path.
    // gelu(x) = 0.5*x*(1+tanh(u)), u = sqrt(2/pi)*(x + 0.044715*x^3)
    // gelu'(x) = 0.5*(1+tanh(u)) + 0.5*x*(1-tanh(u)^2)*u'
    ctx_.builder().SetInsertPoint(gelu_block);
    if (input1) {
        llvm::Value* input_val = loadNodeValue(input1);
        llvm::Function* exp_func = getMathFunc("exp");
        if (exp_func) {
            llvm::Value* half = llvm::ConstantFP::get(ctx_.doubleType(), 0.5);
            llvm::Value* one = llvm::ConstantFP::get(ctx_.doubleType(), 1.0);
            llvm::Value* two = llvm::ConstantFP::get(ctx_.doubleType(), 2.0);
            llvm::Value* three = llvm::ConstantFP::get(ctx_.doubleType(), 3.0);
            llvm::Value* sqrt_2_pi = llvm::ConstantFP::get(ctx_.doubleType(), 0.7978845608028654);
            llvm::Value* coeff = llvm::ConstantFP::get(ctx_.doubleType(), 0.044715);

            llvm::Value* x_sq = ctx_.builder().CreateFMul(input_val, input_val);
            llvm::Value* x_cubed = ctx_.builder().CreateFMul(x_sq, input_val);
            llvm::Value* inner = ctx_.builder().CreateFAdd(
                input_val, ctx_.builder().CreateFMul(coeff, x_cubed));
            llvm::Value* u = ctx_.builder().CreateFMul(sqrt_2_pi, inner);
            llvm::Value* exp_2u = ctx_.builder().CreateCall(
                exp_func, {ctx_.builder().CreateFMul(two, u)});
            llvm::Value* tanh_u = ctx_.builder().CreateFDiv(
                ctx_.builder().CreateFSub(exp_2u, one),
                ctx_.builder().CreateFAdd(exp_2u, one));
            llvm::Value* tanh_sq = ctx_.builder().CreateFMul(tanh_u, tanh_u);
            llvm::Value* sech_sq = ctx_.builder().CreateFSub(one, tanh_sq);
            llvm::Value* inner_prime = ctx_.builder().CreateFAdd(
                one, ctx_.builder().CreateFMul(three, ctx_.builder().CreateFMul(coeff, x_sq)));
            llvm::Value* u_prime = ctx_.builder().CreateFMul(sqrt_2_pi, inner_prime);
            llvm::Value* first = ctx_.builder().CreateFMul(
                half, ctx_.builder().CreateFAdd(one, tanh_u));
            llvm::Value* second = ctx_.builder().CreateFMul(
                half, ctx_.builder().CreateFMul(
                    input_val, ctx_.builder().CreateFMul(sech_sq, u_prime)));
            llvm::Value* gelu_deriv = ctx_.builder().CreateFAdd(first, second);
            llvm::Value* grad_input = ctx_.builder().CreateFMul(node_grad, gelu_deriv);
            accumulateGradient(input1, grad_input);
        }
    }
    ctx_.builder().CreateBr(done_block);

    // Check for LEAKY_RELU (type=17)
    ctx_.builder().SetInsertPoint(check_leaky_relu);
    llvm::Value* is_leaky_relu = ctx_.builder().CreateICmpEQ(node_type, llvm::ConstantInt::get(ctx_.int32Type(), 17));
    llvm::BasicBlock* check_silu = llvm::BasicBlock::Create(ctx_.context(), "check_silu", current_func);
    ctx_.builder().CreateCondBr(is_leaky_relu, leaky_relu_block, check_silu);

    // LEAKY_RELU: dL/dx = dL/dz * (x > 0 ? 1 : α)
    // Default α = 0.01
    ctx_.builder().SetInsertPoint(leaky_relu_block);
    if (input1) {
        llvm::Value* input_val = loadNodeValue(input1);
        llvm::Value* zero = llvm::ConstantFP::get(ctx_.doubleType(), 0.0);
        llvm::Value* one = llvm::ConstantFP::get(ctx_.doubleType(), 1.0);
        llvm::Value* alpha = llvm::ConstantFP::get(ctx_.doubleType(), 0.01);
        llvm::Value* is_positive = ctx_.builder().CreateFCmpOGT(input_val, zero);
        llvm::Value* local_grad = ctx_.builder().CreateSelect(is_positive, one, alpha);
        llvm::Value* grad_input = ctx_.builder().CreateFMul(node_grad, local_grad);
        accumulateGradient(input1, grad_input);
    }
    ctx_.builder().CreateBr(done_block);

    // Check for SILU (type=18)
    ctx_.builder().SetInsertPoint(check_silu);
    llvm::Value* is_silu = ctx_.builder().CreateICmpEQ(node_type, llvm::ConstantInt::get(ctx_.int32Type(), 18));
    llvm::BasicBlock* check_matmul = llvm::BasicBlock::Create(ctx_.context(), "check_matmul", current_func);
    ctx_.builder().CreateCondBr(is_silu, silu_block, check_matmul);

    // SILU (Swish): dL/dx = dL/dz * σ(x) * (1 + x * (1 - σ(x)))
    ctx_.builder().SetInsertPoint(silu_block);
    if (input1) {
        llvm::Value* input_val = loadNodeValue(input1);
        llvm::Function* exp_func = getMathFunc("exp");
        if (exp_func) {
            llvm::Value* one = llvm::ConstantFP::get(ctx_.doubleType(), 1.0);
            llvm::Value* neg_x = ctx_.builder().CreateFNeg(input_val);
            llvm::Value* exp_neg = ctx_.builder().CreateCall(exp_func, {neg_x});
            llvm::Value* denom = ctx_.builder().CreateFAdd(one, exp_neg);
            llvm::Value* sigma = ctx_.builder().CreateFDiv(one, denom);

            llvm::Value* one_minus_sigma = ctx_.builder().CreateFSub(one, sigma);
            llvm::Value* x_times_one_minus = ctx_.builder().CreateFMul(input_val, one_minus_sigma);
            llvm::Value* one_plus_term = ctx_.builder().CreateFAdd(one, x_times_one_minus);
            llvm::Value* silu_deriv = ctx_.builder().CreateFMul(sigma, one_plus_term);
            llvm::Value* grad_input = ctx_.builder().CreateFMul(node_grad, silu_deriv);
            accumulateGradient(input1, grad_input);
        }
    }
    ctx_.builder().CreateBr(done_block);

    // Check for MATMUL (type=24) - Tensor operation gradients are more complex
    // For now, we'll add a placeholder that can be extended for tensor autodiff
    ctx_.builder().SetInsertPoint(check_matmul);
    llvm::Value* is_matmul = ctx_.builder().CreateICmpEQ(node_type, llvm::ConstantInt::get(ctx_.int32Type(), 24));
    llvm::BasicBlock* check_sum = llvm::BasicBlock::Create(ctx_.context(), "check_sum", current_func);
    ctx_.builder().CreateCondBr(is_matmul, matmul_block, check_sum);

    // MATMUL: For scalar case, acts like MUL
    // Full tensor matmul: dL/dA = dL/dC @ B^T, dL/dB = A^T @ dL/dC
    // Placeholder for tensor autodiff integration
    ctx_.builder().SetInsertPoint(matmul_block);
    if (input1 && input2) {
        // Scalar approximation: treat as multiply
        llvm::Value* input1_val = loadNodeValue(input1);
        llvm::Value* input2_val = loadNodeValue(input2);
        llvm::Value* grad_input1 = ctx_.builder().CreateFMul(node_grad, input2_val);
        llvm::Value* grad_input2 = ctx_.builder().CreateFMul(node_grad, input1_val);
        accumulateGradient(input1, grad_input1);
        accumulateGradient(input2, grad_input2);
    }
    ctx_.builder().CreateBr(done_block);

    // Check for SUM (type=27)
    ctx_.builder().SetInsertPoint(check_sum);
    llvm::Value* is_sum = ctx_.builder().CreateICmpEQ(node_type, llvm::ConstantInt::get(ctx_.int32Type(), 27));
    llvm::BasicBlock* check_mean = llvm::BasicBlock::Create(ctx_.context(), "check_mean", current_func);
    ctx_.builder().CreateCondBr(is_sum, sum_block, check_mean);

    // SUM: dL/dx_i = dL/dz for all i (gradient broadcasts to all elements)
    ctx_.builder().SetInsertPoint(sum_block);
    if (input1) {
        // For scalar, gradient passes through unchanged
        accumulateGradient(input1, node_grad);
    }
    ctx_.builder().CreateBr(done_block);

    // Check for MEAN (type=28)
    ctx_.builder().SetInsertPoint(check_mean);
    llvm::Value* is_mean = ctx_.builder().CreateICmpEQ(node_type, llvm::ConstantInt::get(ctx_.int32Type(), 28));
    llvm::BasicBlock* check_sqrt = llvm::BasicBlock::Create(ctx_.context(), "check_sqrt", current_func);
    ctx_.builder().CreateCondBr(is_mean, mean_block, check_sqrt);

    // MEAN: dL/dx_i = dL/dz / n for all i
    // For scalar, gradient passes through unchanged (n=1)
    ctx_.builder().SetInsertPoint(mean_block);
    if (input1) {
        accumulateGradient(input1, node_grad);
    }
    ctx_.builder().CreateBr(done_block);

    // Check for SQRT (type=41)
    ctx_.builder().SetInsertPoint(check_sqrt);
    llvm::Value* is_sqrt = ctx_.builder().CreateICmpEQ(node_type, llvm::ConstantInt::get(ctx_.int32Type(), 41));
    llvm::BasicBlock* check_abs = llvm::BasicBlock::Create(ctx_.context(), "check_abs", current_func);
    ctx_.builder().CreateCondBr(is_sqrt, sqrt_block, check_abs);

    // SQRT: dL/dx = dL/dz * 0.5 / sqrt(x)
    // Note: We can use the node's output value which is sqrt(x)
    ctx_.builder().SetInsertPoint(sqrt_block);
    if (input1) {
        llvm::Value* node_val_ptr = ctx_.builder().CreateStructGEP(ad_node_type, node_ptr, 1);
        llvm::Value* sqrt_x = ctx_.builder().CreateLoad(ctx_.doubleType(), node_val_ptr);
        llvm::Value* half = llvm::ConstantFP::get(ctx_.doubleType(), 0.5);
        llvm::Value* sqrt_deriv = ctx_.builder().CreateFDiv(half, sqrt_x);
        llvm::Value* grad_input = ctx_.builder().CreateFMul(node_grad, sqrt_deriv);
        accumulateGradient(input1, grad_input);
    }
    ctx_.builder().CreateBr(done_block);

    // Check for ABS (type=42)
    ctx_.builder().SetInsertPoint(check_abs);
    llvm::Value* is_abs = ctx_.builder().CreateICmpEQ(node_type, llvm::ConstantInt::get(ctx_.int32Type(), 42));
    llvm::BasicBlock* check_square = llvm::BasicBlock::Create(ctx_.context(), "check_square", current_func);
    ctx_.builder().CreateCondBr(is_abs, abs_block, check_square);

    // ABS: dL/dx = dL/dz * sign(x)
    // sign(x) = 1 if x > 0, -1 if x < 0, 0 if x == 0
    ctx_.builder().SetInsertPoint(abs_block);
    if (input1) {
        llvm::Value* input_val = loadNodeValue(input1);
        llvm::Value* zero = llvm::ConstantFP::get(ctx_.doubleType(), 0.0);
        llvm::Value* pos_one = llvm::ConstantFP::get(ctx_.doubleType(), 1.0);
        llvm::Value* neg_one = llvm::ConstantFP::get(ctx_.doubleType(), -1.0);
        llvm::Value* is_positive = ctx_.builder().CreateFCmpOGT(input_val, zero);
        llvm::Value* is_negative = ctx_.builder().CreateFCmpOLT(input_val, zero);
        // sign = is_positive ? 1.0 : (is_negative ? -1.0 : 0.0)
        llvm::Value* neg_or_zero = ctx_.builder().CreateSelect(is_negative, neg_one, zero);
        llvm::Value* sign_val = ctx_.builder().CreateSelect(is_positive, pos_one, neg_or_zero);
        llvm::Value* grad_input = ctx_.builder().CreateFMul(node_grad, sign_val);
        accumulateGradient(input1, grad_input);
    }
    ctx_.builder().CreateBr(done_block);

    // Check for SQUARE (type=43)
    ctx_.builder().SetInsertPoint(check_square);
    llvm::Value* is_square = ctx_.builder().CreateICmpEQ(node_type, llvm::ConstantInt::get(ctx_.int32Type(), 43));
    llvm::BasicBlock* check_max = llvm::BasicBlock::Create(ctx_.context(), "check_max", current_func);
    ctx_.builder().CreateCondBr(is_square, square_block, check_max);

    // SQUARE: dL/dx = dL/dz * 2x
    ctx_.builder().SetInsertPoint(square_block);
    if (input1) {
        llvm::Value* input_val = loadNodeValue(input1);
        llvm::Value* two = llvm::ConstantFP::get(ctx_.doubleType(), 2.0);
        llvm::Value* two_x = ctx_.builder().CreateFMul(two, input_val);
        llvm::Value* grad_input = ctx_.builder().CreateFMul(node_grad, two_x);
        accumulateGradient(input1, grad_input);
    }
    ctx_.builder().CreateBr(done_block);

    // Check for MAX (type=44)
    ctx_.builder().SetInsertPoint(check_max);
    llvm::Value* is_max = ctx_.builder().CreateICmpEQ(node_type, llvm::ConstantInt::get(ctx_.int32Type(), 44));
    llvm::BasicBlock* check_min = llvm::BasicBlock::Create(ctx_.context(), "check_min", current_func);
    ctx_.builder().CreateCondBr(is_max, max_block, check_min);

    // MAX: dL/dx = dL/dz if x > y, dL/dy = dL/dz if y >= x
    // Gradient goes entirely to the larger input
    ctx_.builder().SetInsertPoint(max_block);
    if (input1 && input2) {
        llvm::Value* input1_val = loadNodeValue(input1);
        llvm::Value* input2_val = loadNodeValue(input2);
        llvm::Value* zero = llvm::ConstantFP::get(ctx_.doubleType(), 0.0);
        llvm::Value* cmp = ctx_.builder().CreateFCmpOGT(input1_val, input2_val);
        llvm::Value* grad_input1 = ctx_.builder().CreateSelect(cmp, node_grad, zero);
        llvm::Value* grad_input2 = ctx_.builder().CreateSelect(cmp, zero, node_grad);
        accumulateGradient(input1, grad_input1);
        accumulateGradient(input2, grad_input2);
    }
    ctx_.builder().CreateBr(done_block);

    // Check for MIN (type=45)
    ctx_.builder().SetInsertPoint(check_min);
    llvm::Value* is_min = ctx_.builder().CreateICmpEQ(node_type, llvm::ConstantInt::get(ctx_.int32Type(), 45));
    llvm::BasicBlock* check_elu = llvm::BasicBlock::Create(ctx_.context(), "check_elu", current_func);
    ctx_.builder().CreateCondBr(is_min, min_block, check_elu);

    // MIN: dL/dx = dL/dz if x < y, dL/dy = dL/dz if y <= x
    ctx_.builder().SetInsertPoint(min_block);
    if (input1 && input2) {
        llvm::Value* input1_val = loadNodeValue(input1);
        llvm::Value* input2_val = loadNodeValue(input2);
        llvm::Value* zero = llvm::ConstantFP::get(ctx_.doubleType(), 0.0);
        llvm::Value* cmp = ctx_.builder().CreateFCmpOLT(input1_val, input2_val);
        llvm::Value* grad_input1 = ctx_.builder().CreateSelect(cmp, node_grad, zero);
        llvm::Value* grad_input2 = ctx_.builder().CreateSelect(cmp, zero, node_grad);
        accumulateGradient(input1, grad_input1);
        accumulateGradient(input2, grad_input2);
    }
    ctx_.builder().CreateBr(done_block);

    // ===== PHASE 4 ACTIVATION BACKWARD PASSES (types 46-53) =====

    // ELU/CELU default alpha: dL/dx = dL/dz * (x > 0 ? 1 : exp(x))
    auto emit_elu_like_grad = [&](llvm::BasicBlock* block) {
        ctx_.builder().SetInsertPoint(block);
        if (input1) {
            llvm::Value* input_val = loadNodeValue(input1);
            llvm::Function* exp_func = getMathFunc("exp");
            if (exp_func) {
                llvm::Value* zero = llvm::ConstantFP::get(ctx_.doubleType(), 0.0);
                llvm::Value* one = llvm::ConstantFP::get(ctx_.doubleType(), 1.0);
                llvm::Value* exp_val = ctx_.builder().CreateCall(exp_func, {input_val});
                llvm::Value* is_positive = ctx_.builder().CreateFCmpOGT(input_val, zero);
                llvm::Value* local_grad = ctx_.builder().CreateSelect(is_positive, one, exp_val);
                llvm::Value* grad_input = ctx_.builder().CreateFMul(node_grad, local_grad);
                accumulateGradient(input1, grad_input);
            }
        }
        ctx_.builder().CreateBr(done_block);
    };

    ctx_.builder().SetInsertPoint(check_elu);
    llvm::Value* is_elu = ctx_.builder().CreateICmpEQ(node_type, llvm::ConstantInt::get(ctx_.int32Type(), 46));
    llvm::BasicBlock* check_selu = llvm::BasicBlock::Create(ctx_.context(), "check_selu", current_func);
    ctx_.builder().CreateCondBr(is_elu, elu_block, check_selu);
    emit_elu_like_grad(elu_block);

    ctx_.builder().SetInsertPoint(check_selu);
    llvm::Value* is_selu = ctx_.builder().CreateICmpEQ(node_type, llvm::ConstantInt::get(ctx_.int32Type(), 47));
    llvm::BasicBlock* check_mish = llvm::BasicBlock::Create(ctx_.context(), "check_mish", current_func);
    ctx_.builder().CreateCondBr(is_selu, selu_block, check_mish);

    ctx_.builder().SetInsertPoint(selu_block);
    if (input1) {
        llvm::Value* input_val = loadNodeValue(input1);
        llvm::Function* exp_func = getMathFunc("exp");
        if (exp_func) {
            llvm::Value* zero = llvm::ConstantFP::get(ctx_.doubleType(), 0.0);
            llvm::Value* selu_lambda = llvm::ConstantFP::get(ctx_.doubleType(), 1.0507009873554804934193349852946);
            llvm::Value* selu_alpha = llvm::ConstantFP::get(ctx_.doubleType(), 1.6732632423543772848170429916717);
            llvm::Value* neg_grad = ctx_.builder().CreateFMul(selu_lambda,
                ctx_.builder().CreateFMul(selu_alpha, ctx_.builder().CreateCall(exp_func, {input_val})));
            llvm::Value* is_positive = ctx_.builder().CreateFCmpOGT(input_val, zero);
            llvm::Value* local_grad = ctx_.builder().CreateSelect(is_positive, selu_lambda, neg_grad);
            llvm::Value* grad_input = ctx_.builder().CreateFMul(node_grad, local_grad);
            accumulateGradient(input1, grad_input);
        }
    }
    ctx_.builder().CreateBr(done_block);

    ctx_.builder().SetInsertPoint(check_mish);
    llvm::Value* is_mish = ctx_.builder().CreateICmpEQ(node_type, llvm::ConstantInt::get(ctx_.int32Type(), 48));
    llvm::BasicBlock* check_hardswish = llvm::BasicBlock::Create(ctx_.context(), "check_hardswish", current_func);
    ctx_.builder().CreateCondBr(is_mish, mish_block, check_hardswish);

    ctx_.builder().SetInsertPoint(mish_block);
    if (input1) {
        llvm::Value* input_val = loadNodeValue(input1);
        llvm::Function* exp_func = getMathFunc("exp");
        llvm::Function* log_func = getMathFunc("log");
        llvm::Function* tanh_func = getMathFunc("tanh");
        if (exp_func && log_func && tanh_func) {
            llvm::Value* one = llvm::ConstantFP::get(ctx_.doubleType(), 1.0);
            llvm::Value* neg_x = ctx_.builder().CreateFNeg(input_val);
            llvm::Value* exp_neg = ctx_.builder().CreateCall(exp_func, {neg_x});
            llvm::Value* sigma = ctx_.builder().CreateFDiv(one,
                ctx_.builder().CreateFAdd(one, exp_neg));
            llvm::Value* exp_x = ctx_.builder().CreateCall(exp_func, {input_val});
            llvm::Value* softplus = ctx_.builder().CreateCall(log_func,
                {ctx_.builder().CreateFAdd(one, exp_x)});
            llvm::Value* tanh_sp = ctx_.builder().CreateCall(tanh_func, {softplus});
            llvm::Value* tanh_sq = ctx_.builder().CreateFMul(tanh_sp, tanh_sp);
            llvm::Value* sech_sq = ctx_.builder().CreateFSub(one, tanh_sq);
            llvm::Value* x_sigma_sech = ctx_.builder().CreateFMul(input_val,
                ctx_.builder().CreateFMul(sigma, sech_sq));
            llvm::Value* mish_deriv = ctx_.builder().CreateFAdd(tanh_sp, x_sigma_sech);
            llvm::Value* grad_input = ctx_.builder().CreateFMul(node_grad, mish_deriv);
            accumulateGradient(input1, grad_input);
        }
    }
    ctx_.builder().CreateBr(done_block);

    ctx_.builder().SetInsertPoint(check_hardswish);
    llvm::Value* is_hardswish = ctx_.builder().CreateICmpEQ(node_type, llvm::ConstantInt::get(ctx_.int32Type(), 49));
    llvm::BasicBlock* check_hardsigmoid = llvm::BasicBlock::Create(ctx_.context(), "check_hardsigmoid", current_func);
    ctx_.builder().CreateCondBr(is_hardswish, hardswish_block, check_hardsigmoid);

    ctx_.builder().SetInsertPoint(hardswish_block);
    if (input1) {
        llvm::Value* input_val = loadNodeValue(input1);
        llvm::Value* zero = llvm::ConstantFP::get(ctx_.doubleType(), 0.0);
        llvm::Value* one = llvm::ConstantFP::get(ctx_.doubleType(), 1.0);
        llvm::Value* neg_three = llvm::ConstantFP::get(ctx_.doubleType(), -3.0);
        llvm::Value* three = llvm::ConstantFP::get(ctx_.doubleType(), 3.0);
        llvm::Value* half = llvm::ConstantFP::get(ctx_.doubleType(), 0.5);
        llvm::Value* third = llvm::ConstantFP::get(ctx_.doubleType(), 1.0 / 3.0);
        llvm::Value* middle_grad = ctx_.builder().CreateFAdd(half,
            ctx_.builder().CreateFMul(input_val, third));
        llvm::Value* above = ctx_.builder().CreateFCmpOGE(input_val, three);
        llvm::Value* below = ctx_.builder().CreateFCmpOLE(input_val, neg_three);
        llvm::Value* not_above = ctx_.builder().CreateSelect(above, one, middle_grad);
        llvm::Value* local_grad = ctx_.builder().CreateSelect(below, zero, not_above);
        llvm::Value* grad_input = ctx_.builder().CreateFMul(node_grad, local_grad);
        accumulateGradient(input1, grad_input);
    }
    ctx_.builder().CreateBr(done_block);

    ctx_.builder().SetInsertPoint(check_hardsigmoid);
    llvm::Value* is_hardsigmoid = ctx_.builder().CreateICmpEQ(node_type, llvm::ConstantInt::get(ctx_.int32Type(), 50));
    llvm::BasicBlock* check_softplus = llvm::BasicBlock::Create(ctx_.context(), "check_softplus", current_func);
    ctx_.builder().CreateCondBr(is_hardsigmoid, hardsigmoid_block, check_softplus);

    ctx_.builder().SetInsertPoint(hardsigmoid_block);
    if (input1) {
        llvm::Value* input_val = loadNodeValue(input1);
        llvm::Value* neg_three = llvm::ConstantFP::get(ctx_.doubleType(), -3.0);
        llvm::Value* three = llvm::ConstantFP::get(ctx_.doubleType(), 3.0);
        llvm::Value* sixth = llvm::ConstantFP::get(ctx_.doubleType(), 1.0 / 6.0);
        llvm::Value* zero = llvm::ConstantFP::get(ctx_.doubleType(), 0.0);
        llvm::Value* above_low = ctx_.builder().CreateFCmpOGT(input_val, neg_three);
        llvm::Value* below_high = ctx_.builder().CreateFCmpOLT(input_val, three);
        llvm::Value* in_linear = ctx_.builder().CreateAnd(above_low, below_high);
        llvm::Value* local_grad = ctx_.builder().CreateSelect(in_linear, sixth, zero);
        llvm::Value* grad_input = ctx_.builder().CreateFMul(node_grad, local_grad);
        accumulateGradient(input1, grad_input);
    }
    ctx_.builder().CreateBr(done_block);

    ctx_.builder().SetInsertPoint(check_softplus);
    llvm::Value* is_softplus = ctx_.builder().CreateICmpEQ(node_type, llvm::ConstantInt::get(ctx_.int32Type(), 51));
    llvm::BasicBlock* check_celu = llvm::BasicBlock::Create(ctx_.context(), "check_celu", current_func);
    ctx_.builder().CreateCondBr(is_softplus, softplus_block, check_celu);

    ctx_.builder().SetInsertPoint(softplus_block);
    if (input1) {
        llvm::Value* input_val = loadNodeValue(input1);
        llvm::Function* exp_func = getMathFunc("exp");
        if (exp_func) {
            llvm::Value* one = llvm::ConstantFP::get(ctx_.doubleType(), 1.0);
            llvm::Value* exp_neg = ctx_.builder().CreateCall(exp_func, {ctx_.builder().CreateFNeg(input_val)});
            llvm::Value* sigma = ctx_.builder().CreateFDiv(one,
                ctx_.builder().CreateFAdd(one, exp_neg));
            llvm::Value* grad_input = ctx_.builder().CreateFMul(node_grad, sigma);
            accumulateGradient(input1, grad_input);
        }
    }
    ctx_.builder().CreateBr(done_block);

    ctx_.builder().SetInsertPoint(check_celu);
    llvm::Value* is_celu = ctx_.builder().CreateICmpEQ(node_type, llvm::ConstantInt::get(ctx_.int32Type(), 53));
    llvm::BasicBlock* check_tan = llvm::BasicBlock::Create(ctx_.context(), "check_tan", current_func);
    ctx_.builder().CreateCondBr(is_celu, celu_block, check_tan);
    emit_elu_like_grad(celu_block);

    // ===== COMPLETE MATH FUNCTION BACKWARD PASSES (types 54-66) =====
    // All standard math functions with proper derivative computation

    // Create blocks for all math function backward passes
    llvm::BasicBlock* tan_block = llvm::BasicBlock::Create(ctx_.context(), "grad_tan", current_func);
    llvm::BasicBlock* asin_block2 = llvm::BasicBlock::Create(ctx_.context(), "grad_asin", current_func);
    llvm::BasicBlock* acos_block2 = llvm::BasicBlock::Create(ctx_.context(), "grad_acos", current_func);
    llvm::BasicBlock* atan_block = llvm::BasicBlock::Create(ctx_.context(), "grad_atan", current_func);
    llvm::BasicBlock* sinh_block2 = llvm::BasicBlock::Create(ctx_.context(), "grad_sinh", current_func);
    llvm::BasicBlock* cosh_block2 = llvm::BasicBlock::Create(ctx_.context(), "grad_cosh", current_func);
    llvm::BasicBlock* asinh_block = llvm::BasicBlock::Create(ctx_.context(), "grad_asinh", current_func);
    llvm::BasicBlock* acosh_block = llvm::BasicBlock::Create(ctx_.context(), "grad_acosh", current_func);
    llvm::BasicBlock* atanh_block = llvm::BasicBlock::Create(ctx_.context(), "grad_atanh", current_func);
    llvm::BasicBlock* log10_block = llvm::BasicBlock::Create(ctx_.context(), "grad_log10", current_func);
    llvm::BasicBlock* log2_block = llvm::BasicBlock::Create(ctx_.context(), "grad_log2", current_func);
    llvm::BasicBlock* exp2_block = llvm::BasicBlock::Create(ctx_.context(), "grad_exp2", current_func);
    llvm::BasicBlock* cbrt_block = llvm::BasicBlock::Create(ctx_.context(), "grad_cbrt", current_func);
    llvm::BasicBlock* atan2_block = llvm::BasicBlock::Create(ctx_.context(), "grad_atan2", current_func);

    // --- TAN (type=54): dL/dx = dL/dz * (1 + tan²(x)) = dL/dz / cos²(x) ---
    ctx_.builder().SetInsertPoint(check_tan);
    llvm::Value* is_tan = ctx_.builder().CreateICmpEQ(node_type, llvm::ConstantInt::get(ctx_.int32Type(), 54));
    llvm::BasicBlock* check_asin = llvm::BasicBlock::Create(ctx_.context(), "check_asin", current_func);
    ctx_.builder().CreateCondBr(is_tan, tan_block, check_asin);

    ctx_.builder().SetInsertPoint(tan_block);
    if (input1) {
        llvm::Value* node_val_ptr = ctx_.builder().CreateStructGEP(ad_node_type, node_ptr, 1);
        llvm::Value* tan_x = ctx_.builder().CreateLoad(ctx_.doubleType(), node_val_ptr);
        llvm::Value* one = llvm::ConstantFP::get(ctx_.doubleType(), 1.0);
        llvm::Value* tan_sq = ctx_.builder().CreateFMul(tan_x, tan_x);
        llvm::Value* sec_sq = ctx_.builder().CreateFAdd(one, tan_sq);
        llvm::Value* grad_input = ctx_.builder().CreateFMul(node_grad, sec_sq);
        accumulateGradient(input1, grad_input);
    }
    ctx_.builder().CreateBr(done_block);

    // --- ASIN (type=55): dL/dx = dL/dz / sqrt(1 - x²) ---
    ctx_.builder().SetInsertPoint(check_asin);
    llvm::Value* is_asin = ctx_.builder().CreateICmpEQ(node_type, llvm::ConstantInt::get(ctx_.int32Type(), 55));
    llvm::BasicBlock* check_acos = llvm::BasicBlock::Create(ctx_.context(), "check_acos", current_func);
    ctx_.builder().CreateCondBr(is_asin, asin_block2, check_acos);

    ctx_.builder().SetInsertPoint(asin_block2);
    if (input1) {
        llvm::Value* input_val = loadNodeValue(input1);
        llvm::Value* one = llvm::ConstantFP::get(ctx_.doubleType(), 1.0);
        llvm::Value* x_sq = ctx_.builder().CreateFMul(input_val, input_val);
        llvm::Value* under = ctx_.builder().CreateFSub(one, x_sq);
        llvm::Function* sqrt_func = getMathFunc("sqrt");
        if (sqrt_func) {
            llvm::Value* sqrt_under = ctx_.builder().CreateCall(sqrt_func, {under});
            llvm::Value* grad_input = ctx_.builder().CreateFDiv(node_grad, sqrt_under);
            accumulateGradient(input1, grad_input);
        }
    }
    ctx_.builder().CreateBr(done_block);

    // --- ACOS (type=56): dL/dx = -dL/dz / sqrt(1 - x²) ---
    ctx_.builder().SetInsertPoint(check_acos);
    llvm::Value* is_acos = ctx_.builder().CreateICmpEQ(node_type, llvm::ConstantInt::get(ctx_.int32Type(), 56));
    llvm::BasicBlock* check_atan = llvm::BasicBlock::Create(ctx_.context(), "check_atan", current_func);
    ctx_.builder().CreateCondBr(is_acos, acos_block2, check_atan);

    ctx_.builder().SetInsertPoint(acos_block2);
    if (input1) {
        llvm::Value* input_val = loadNodeValue(input1);
        llvm::Value* one = llvm::ConstantFP::get(ctx_.doubleType(), 1.0);
        llvm::Value* x_sq = ctx_.builder().CreateFMul(input_val, input_val);
        llvm::Value* under = ctx_.builder().CreateFSub(one, x_sq);
        llvm::Function* sqrt_func = getMathFunc("sqrt");
        if (sqrt_func) {
            llvm::Value* sqrt_under = ctx_.builder().CreateCall(sqrt_func, {under});
            llvm::Value* neg_grad = ctx_.builder().CreateFNeg(node_grad);
            llvm::Value* grad_input = ctx_.builder().CreateFDiv(neg_grad, sqrt_under);
            accumulateGradient(input1, grad_input);
        }
    }
    ctx_.builder().CreateBr(done_block);

    // --- ATAN (type=57): dL/dx = dL/dz / (1 + x²) ---
    ctx_.builder().SetInsertPoint(check_atan);
    llvm::Value* is_atan = ctx_.builder().CreateICmpEQ(node_type, llvm::ConstantInt::get(ctx_.int32Type(), 57));
    llvm::BasicBlock* check_sinh = llvm::BasicBlock::Create(ctx_.context(), "check_sinh", current_func);
    ctx_.builder().CreateCondBr(is_atan, atan_block, check_sinh);

    ctx_.builder().SetInsertPoint(atan_block);
    if (input1) {
        llvm::Value* input_val = loadNodeValue(input1);
        llvm::Value* one = llvm::ConstantFP::get(ctx_.doubleType(), 1.0);
        llvm::Value* x_sq = ctx_.builder().CreateFMul(input_val, input_val);
        llvm::Value* denom = ctx_.builder().CreateFAdd(one, x_sq);
        llvm::Value* grad_input = ctx_.builder().CreateFDiv(node_grad, denom);
        accumulateGradient(input1, grad_input);
    }
    ctx_.builder().CreateBr(done_block);

    // --- SINH (type=58): dL/dx = dL/dz * cosh(x) ---
    ctx_.builder().SetInsertPoint(check_sinh);
    llvm::Value* is_sinh = ctx_.builder().CreateICmpEQ(node_type, llvm::ConstantInt::get(ctx_.int32Type(), 58));
    llvm::BasicBlock* check_cosh = llvm::BasicBlock::Create(ctx_.context(), "check_cosh", current_func);
    ctx_.builder().CreateCondBr(is_sinh, sinh_block2, check_cosh);

    ctx_.builder().SetInsertPoint(sinh_block2);
    if (input1) {
        llvm::Value* input_val = loadNodeValue(input1);
        llvm::Function* cosh_func = getMathFunc("cosh");
        if (cosh_func) {
            llvm::Value* cosh_val = ctx_.builder().CreateCall(cosh_func, {input_val});
            llvm::Value* grad_input = ctx_.builder().CreateFMul(node_grad, cosh_val);
            accumulateGradient(input1, grad_input);
        }
    }
    ctx_.builder().CreateBr(done_block);

    // --- COSH (type=59): dL/dx = dL/dz * sinh(x) ---
    ctx_.builder().SetInsertPoint(check_cosh);
    llvm::Value* is_cosh = ctx_.builder().CreateICmpEQ(node_type, llvm::ConstantInt::get(ctx_.int32Type(), 59));
    llvm::BasicBlock* check_asinh = llvm::BasicBlock::Create(ctx_.context(), "check_asinh", current_func);
    ctx_.builder().CreateCondBr(is_cosh, cosh_block2, check_asinh);

    ctx_.builder().SetInsertPoint(cosh_block2);
    if (input1) {
        llvm::Value* input_val = loadNodeValue(input1);
        llvm::Function* sinh_func = getMathFunc("sinh");
        if (sinh_func) {
            llvm::Value* sinh_val = ctx_.builder().CreateCall(sinh_func, {input_val});
            llvm::Value* grad_input = ctx_.builder().CreateFMul(node_grad, sinh_val);
            accumulateGradient(input1, grad_input);
        }
    }
    ctx_.builder().CreateBr(done_block);

    // --- ASINH (type=60): dL/dx = dL/dz / sqrt(1 + x²) ---
    ctx_.builder().SetInsertPoint(check_asinh);
    llvm::Value* is_asinh = ctx_.builder().CreateICmpEQ(node_type, llvm::ConstantInt::get(ctx_.int32Type(), 60));
    llvm::BasicBlock* check_acosh = llvm::BasicBlock::Create(ctx_.context(), "check_acosh", current_func);
    ctx_.builder().CreateCondBr(is_asinh, asinh_block, check_acosh);

    ctx_.builder().SetInsertPoint(asinh_block);
    if (input1) {
        llvm::Value* input_val = loadNodeValue(input1);
        llvm::Value* one = llvm::ConstantFP::get(ctx_.doubleType(), 1.0);
        llvm::Value* x_sq = ctx_.builder().CreateFMul(input_val, input_val);
        llvm::Value* under = ctx_.builder().CreateFAdd(one, x_sq);
        llvm::Function* sqrt_func = getMathFunc("sqrt");
        if (sqrt_func) {
            llvm::Value* sqrt_under = ctx_.builder().CreateCall(sqrt_func, {under});
            llvm::Value* grad_input = ctx_.builder().CreateFDiv(node_grad, sqrt_under);
            accumulateGradient(input1, grad_input);
        }
    }
    ctx_.builder().CreateBr(done_block);

    // --- ACOSH (type=61): dL/dx = dL/dz / sqrt(x² - 1) ---
    ctx_.builder().SetInsertPoint(check_acosh);
    llvm::Value* is_acosh = ctx_.builder().CreateICmpEQ(node_type, llvm::ConstantInt::get(ctx_.int32Type(), 61));
    llvm::BasicBlock* check_atanh = llvm::BasicBlock::Create(ctx_.context(), "check_atanh", current_func);
    ctx_.builder().CreateCondBr(is_acosh, acosh_block, check_atanh);

    ctx_.builder().SetInsertPoint(acosh_block);
    if (input1) {
        llvm::Value* input_val = loadNodeValue(input1);
        llvm::Value* one = llvm::ConstantFP::get(ctx_.doubleType(), 1.0);
        llvm::Value* x_sq = ctx_.builder().CreateFMul(input_val, input_val);
        llvm::Value* under = ctx_.builder().CreateFSub(x_sq, one);
        llvm::Function* sqrt_func = getMathFunc("sqrt");
        if (sqrt_func) {
            llvm::Value* sqrt_under = ctx_.builder().CreateCall(sqrt_func, {under});
            llvm::Value* grad_input = ctx_.builder().CreateFDiv(node_grad, sqrt_under);
            accumulateGradient(input1, grad_input);
        }
    }
    ctx_.builder().CreateBr(done_block);

    // --- ATANH (type=62): dL/dx = dL/dz / (1 - x²) ---
    ctx_.builder().SetInsertPoint(check_atanh);
    llvm::Value* is_atanh = ctx_.builder().CreateICmpEQ(node_type, llvm::ConstantInt::get(ctx_.int32Type(), 62));
    llvm::BasicBlock* check_log10 = llvm::BasicBlock::Create(ctx_.context(), "check_log10", current_func);
    ctx_.builder().CreateCondBr(is_atanh, atanh_block, check_log10);

    ctx_.builder().SetInsertPoint(atanh_block);
    if (input1) {
        llvm::Value* input_val = loadNodeValue(input1);
        llvm::Value* one = llvm::ConstantFP::get(ctx_.doubleType(), 1.0);
        llvm::Value* x_sq = ctx_.builder().CreateFMul(input_val, input_val);
        llvm::Value* denom = ctx_.builder().CreateFSub(one, x_sq);
        llvm::Value* grad_input = ctx_.builder().CreateFDiv(node_grad, denom);
        accumulateGradient(input1, grad_input);
    }
    ctx_.builder().CreateBr(done_block);

    // --- LOG10 (type=63): dL/dx = dL/dz / (x * ln(10)) ---
    ctx_.builder().SetInsertPoint(check_log10);
    llvm::Value* is_log10 = ctx_.builder().CreateICmpEQ(node_type, llvm::ConstantInt::get(ctx_.int32Type(), 63));
    llvm::BasicBlock* check_log2 = llvm::BasicBlock::Create(ctx_.context(), "check_log2", current_func);
    ctx_.builder().CreateCondBr(is_log10, log10_block, check_log2);

    ctx_.builder().SetInsertPoint(log10_block);
    if (input1) {
        llvm::Value* input_val = loadNodeValue(input1);
        llvm::Value* ln10 = llvm::ConstantFP::get(ctx_.doubleType(), 2.302585092994046);
        llvm::Value* denom = ctx_.builder().CreateFMul(input_val, ln10);
        llvm::Value* grad_input = ctx_.builder().CreateFDiv(node_grad, denom);
        accumulateGradient(input1, grad_input);
    }
    ctx_.builder().CreateBr(done_block);

    // --- LOG2 (type=64): dL/dx = dL/dz / (x * ln(2)) ---
    ctx_.builder().SetInsertPoint(check_log2);
    llvm::Value* is_log2 = ctx_.builder().CreateICmpEQ(node_type, llvm::ConstantInt::get(ctx_.int32Type(), 64));
    llvm::BasicBlock* check_exp2 = llvm::BasicBlock::Create(ctx_.context(), "check_exp2", current_func);
    ctx_.builder().CreateCondBr(is_log2, log2_block, check_exp2);

    ctx_.builder().SetInsertPoint(log2_block);
    if (input1) {
        llvm::Value* input_val = loadNodeValue(input1);
        llvm::Value* ln2 = llvm::ConstantFP::get(ctx_.doubleType(), 0.6931471805599453);
        llvm::Value* denom = ctx_.builder().CreateFMul(input_val, ln2);
        llvm::Value* grad_input = ctx_.builder().CreateFDiv(node_grad, denom);
        accumulateGradient(input1, grad_input);
    }
    ctx_.builder().CreateBr(done_block);

    // --- EXP2 (type=65): dL/dx = dL/dz * 2^x * ln(2) ---
    ctx_.builder().SetInsertPoint(check_exp2);
    llvm::Value* is_exp2 = ctx_.builder().CreateICmpEQ(node_type, llvm::ConstantInt::get(ctx_.int32Type(), 65));
    llvm::BasicBlock* check_cbrt = llvm::BasicBlock::Create(ctx_.context(), "check_cbrt", current_func);
    ctx_.builder().CreateCondBr(is_exp2, exp2_block, check_cbrt);

    ctx_.builder().SetInsertPoint(exp2_block);
    if (input1) {
        // node value = 2^x (stored during forward pass)
        llvm::Value* node_val_ptr = ctx_.builder().CreateStructGEP(ad_node_type, node_ptr, 1);
        llvm::Value* exp2_x = ctx_.builder().CreateLoad(ctx_.doubleType(), node_val_ptr);
        llvm::Value* ln2 = llvm::ConstantFP::get(ctx_.doubleType(), 0.6931471805599453);
        llvm::Value* exp2_times_ln2 = ctx_.builder().CreateFMul(exp2_x, ln2);
        llvm::Value* grad_input = ctx_.builder().CreateFMul(node_grad, exp2_times_ln2);
        accumulateGradient(input1, grad_input);
    }
    ctx_.builder().CreateBr(done_block);

    // --- CBRT (type=66): dL/dx = dL/dz / (3 * cbrt(x)²) ---
    ctx_.builder().SetInsertPoint(check_cbrt);
    llvm::Value* is_cbrt = ctx_.builder().CreateICmpEQ(node_type, llvm::ConstantInt::get(ctx_.int32Type(), 66));
    llvm::BasicBlock* check_atan2 = llvm::BasicBlock::Create(ctx_.context(), "check_atan2", current_func);
    ctx_.builder().CreateCondBr(is_cbrt, cbrt_block, check_atan2);

    ctx_.builder().SetInsertPoint(cbrt_block);
    if (input1) {
        // node value = cbrt(x) (stored during forward pass)
        llvm::Value* node_val_ptr = ctx_.builder().CreateStructGEP(ad_node_type, node_ptr, 1);
        llvm::Value* cbrt_x = ctx_.builder().CreateLoad(ctx_.doubleType(), node_val_ptr);
        llvm::Value* three = llvm::ConstantFP::get(ctx_.doubleType(), 3.0);
        llvm::Value* cbrt_sq = ctx_.builder().CreateFMul(cbrt_x, cbrt_x);
        llvm::Value* denom = ctx_.builder().CreateFMul(three, cbrt_sq);
        llvm::Value* grad_input = ctx_.builder().CreateFDiv(node_grad, denom);
        accumulateGradient(input1, grad_input);
    }
    ctx_.builder().CreateBr(done_block);

    // --- ATAN2 (binary): atan2(y, x)
    // d/dy = x / (x² + y²), d/dx = -y / (x² + y²)
    ctx_.builder().SetInsertPoint(check_atan2);
    llvm::Value* is_atan2 = ctx_.builder().CreateICmpEQ(
        node_type, llvm::ConstantInt::get(ctx_.int32Type(), AD_NODE_ATAN2));
    llvm::BasicBlock* check_custom = llvm::BasicBlock::Create(ctx_.context(), "check_custom", current_func);
    ctx_.builder().CreateCondBr(is_atan2, atan2_block, check_custom);

    ctx_.builder().SetInsertPoint(atan2_block);
    if (input1 && input2) {
        llvm::Value* y_val = loadNodeValue(input1);
        llvm::Value* x_val = loadNodeValue(input2);
        llvm::Value* x_sq = ctx_.builder().CreateFMul(x_val, x_val);
        llvm::Value* y_sq = ctx_.builder().CreateFMul(y_val, y_val);
        llvm::Value* denom = ctx_.builder().CreateFAdd(x_sq, y_sq);
        llvm::Value* grad_y = ctx_.builder().CreateFMul(
            node_grad, ctx_.builder().CreateFDiv(x_val, denom));
        llvm::Value* neg_y = ctx_.builder().CreateFNeg(y_val);
        llvm::Value* grad_x = ctx_.builder().CreateFMul(
            node_grad, ctx_.builder().CreateFDiv(neg_y, denom));
        accumulateGradient(input1, grad_y);
        accumulateGradient(input2, grad_x);
    }
    ctx_.builder().CreateBr(done_block);

    // Tensor-only NN and geometric AD_NODE types (19-40, 67-80) are handled by
    // eshkol_tensor_backward_dispatch() when tensor_gradient != NULL, or fail
    // closed when UNREGISTERED. If any such node ever reaches the scalar reverse
    // sweep (tensor_gradient == NULL), it must fall through to unknown_type_block
    // and abort rather than fabricating identity/approximate scalar gradients.
    llvm::BasicBlock* custom_block = llvm::BasicBlock::Create(ctx_.context(), "grad_custom", current_func);

    // --- CUSTOM (external vector-Jacobian product) ---
    // AD_NODE_CUSTOM is intentionally compared through the C enum, never a
    // stale literal: it is appended after AD_NODE_ATAN2 and may move again.
    ctx_.builder().SetInsertPoint(check_custom);
    llvm::Value* is_custom = ctx_.builder().CreateICmpEQ(
        node_type,
        llvm::ConstantInt::get(ctx_.int32Type(), static_cast<int>(AD_NODE_CUSTOM)));
    llvm::BasicBlock* unknown_type_block = llvm::BasicBlock::Create(ctx_.context(), "grad_unknown_type", current_func);
    ctx_.builder().CreateCondBr(is_custom, custom_block, unknown_type_block);

    ctx_.builder().SetInsertPoint(custom_block);
    {
        llvm::FunctionType* custom_backward_type = llvm::FunctionType::get(
            ctx_.voidType(), {ctx_.ptrType()}, false);
        llvm::FunctionCallee custom_backward = ctx_.module().getOrInsertFunction(
            "eshkol_ad_node_custom_backward", custom_backward_type);
        ctx_.builder().CreateCall(custom_backward, {node_ptr});
    }
    ctx_.builder().CreateBr(done_block);

    // Unknown type: emit runtime error and abort for unhandled AD_NODE types
    // This prevents silently producing zero gradients for unrecognized operations
    ctx_.builder().SetInsertPoint(unknown_type_block);
    {
        // Print diagnostic to stderr
        llvm::FunctionType* fprintf_type = llvm::FunctionType::get(
            ctx_.int32Type(), {ctx_.ptrType(), ctx_.ptrType()}, true);
        llvm::FunctionCallee fprintf_fn = ctx_.module().getOrInsertFunction("fprintf", fprintf_type);

        // Get stderr via platform-safe runtime wrapper on Windows.
#ifdef _WIN32
        llvm::FunctionType* stream_type = llvm::FunctionType::get(ctx_.ptrType(), {}, false);
        llvm::FunctionCallee stderr_fn = ctx_.module().getOrInsertFunction(
            runtime::stderr_stream_symbol, stream_type);
        llvm::Value* stderr_val = ctx_.builder().CreateCall(stderr_fn, {});
#else
        // Get stderr via platform-appropriate global name
#ifdef __APPLE__
        const char* stderr_name = "__stderrp";
#else
        const char* stderr_name = "stderr";
#endif
        llvm::GlobalVariable* stderr_var = ctx_.module().getGlobalVariable(stderr_name);
        if (!stderr_var) {
            stderr_var = new llvm::GlobalVariable(ctx_.module(), ctx_.ptrType(), false,
                llvm::GlobalValue::ExternalLinkage, nullptr, stderr_name);
        }
        llvm::Value* stderr_val = ctx_.builder().CreateLoad(ctx_.ptrType(), stderr_var);
#endif

        llvm::Value* fmt_str = ctx_.builder().CreateGlobalString(
            "Error: Unknown AD node type %d in backward pass — cannot compute gradient\n");
        ctx_.builder().CreateCall(fprintf_fn, {stderr_val, fmt_str, node_type});

        // Abort: unknown types must not silently produce zero gradients
        llvm::FunctionType* abort_type = llvm::FunctionType::get(ctx_.voidType(), {}, false);
        llvm::FunctionCallee abort_fn = ctx_.module().getOrInsertFunction("abort", abort_type);
        ctx_.builder().CreateCall(abort_fn, {});
        ctx_.builder().CreateUnreachable();
    }

    // Done
    ctx_.builder().SetInsertPoint(done_block);
}

// ===== TAPE MANAGEMENT (Nested Gradient Support) =====
// These functions enable arbitrary-depth nested gradient computations
// by saving/restoring the tape context on a stack.

/**
 * @brief Push the current AD tape onto the tape stack and activate a new tape (nested gradients).
 *
 * Saves the current tape into stack[depth], increments the depth counter (aborting
 * the program if depth would reach MAX_TAPE_DEPTH), installs new_tape as the
 * current tape, and marks AD mode active. Paired with popTapeContext to support
 * arbitrary-depth nested differentiation.
 *
 * @param new_tape The tape to make current for the inner gradient (no-op if null).
 */
void AutodiffCodegen::pushTapeContext(llvm::Value* new_tape) {
    if (!new_tape) return;

    llvm::GlobalVariable* ad_tape_depth = ctx_.adTapeDepth();
    llvm::GlobalVariable* ad_tape_stack = ctx_.adTapeStack();
    llvm::GlobalVariable* current_ad_tape_var = ctx_.currentAdTape();
    llvm::GlobalVariable* ad_mode_active = ctx_.adModeActive();

    if (!ad_tape_depth || !ad_tape_stack || !current_ad_tape_var || !ad_mode_active) {
        eshkol_warn("pushTapeContext: AD globals not initialized");
        return;
    }

    // Load current depth
    llvm::Value* depth = ctx_.builder().CreateLoad(ctx_.int64Type(), ad_tape_depth);

    // Overflow check: abort if depth >= MAX_TAPE_DEPTH
    {
        llvm::Function* current_func = ctx_.builder().GetInsertBlock()->getParent();
        llvm::BasicBlock* overflow_bb = llvm::BasicBlock::Create(ctx_.context(), "tape_overflow", current_func);
        llvm::BasicBlock* safe_bb = llvm::BasicBlock::Create(ctx_.context(), "tape_safe", current_func);
        llvm::Value* is_overflow = ctx_.builder().CreateICmpUGE(depth,
            llvm::ConstantInt::get(ctx_.int64Type(), CodegenContext::MAX_TAPE_DEPTH));
        ctx_.builder().CreateCondBr(is_overflow, overflow_bb, safe_bb);

        ctx_.builder().SetInsertPoint(overflow_bb);
        // Print error message to stderr and abort
        llvm::FunctionType* fprintf_type = llvm::FunctionType::get(ctx_.int32Type(),
            {ctx_.ptrType(), ctx_.ptrType()}, true);
        llvm::FunctionCallee fprintf_func = ctx_.module().getOrInsertFunction("fprintf", fprintf_type);
        // Get stderr via the runtime wrapper on Windows; the MSVC CRT does
        // not export a plain `stderr` data symbol for user-program links.
#ifdef _WIN32
        llvm::FunctionType* stream_type = llvm::FunctionType::get(ctx_.ptrType(), {}, false);
        llvm::FunctionCallee stderr_fn = ctx_.module().getOrInsertFunction(
            runtime::stderr_stream_symbol, stream_type);
        llvm::Value* stderr_ptr = ctx_.builder().CreateCall(stderr_fn, {});
#else
        // On Unix this check fires at eshkol-run build time, so a Linux
        // build emits `stderr` and a macOS build emits `__stderrp`.
#ifdef __APPLE__
        const char* stderr_sym = "__stderrp";
#else
        const char* stderr_sym = "stderr";
#endif
        llvm::GlobalVariable* stderr_var = ctx_.module().getGlobalVariable(stderr_sym);
        if (!stderr_var) {
            stderr_var = new llvm::GlobalVariable(ctx_.module(), ctx_.ptrType(), false,
                llvm::GlobalValue::ExternalLinkage, nullptr, stderr_sym);
        }
        llvm::Value* stderr_ptr = ctx_.builder().CreateLoad(ctx_.ptrType(), stderr_var);
#endif
        llvm::Value* err_msg = eshkol::llvm_compat::createGlobalString(ctx_.builder(),
            "AD tape stack overflow: nesting depth exceeds 32\n");
        ctx_.builder().CreateCall(fprintf_func, {stderr_ptr, err_msg});
        llvm::FunctionCallee abort_func = ctx_.module().getOrInsertFunction("abort",
            llvm::FunctionType::get(ctx_.voidType(), false));
        ctx_.builder().CreateCall(abort_func);
        ctx_.builder().CreateUnreachable();

        ctx_.builder().SetInsertPoint(safe_bb);
    }

    // Save current tape to stack[depth]
    llvm::Value* current_tape = ctx_.builder().CreateLoad(ctx_.ptrType(), ctx_.currentAdTape());
    llvm::ArrayType* stack_type = llvm::ArrayType::get(ctx_.ptrType(), CodegenContext::MAX_TAPE_DEPTH);
    llvm::Value* slot_ptr = ctx_.builder().CreateGEP(stack_type, ad_tape_stack,
        {llvm::ConstantInt::get(ctx_.int64Type(), 0), depth});
    ctx_.builder().CreateStore(current_tape, slot_ptr);

    // Increment depth
    llvm::Value* new_depth = ctx_.builder().CreateAdd(depth, llvm::ConstantInt::get(ctx_.int64Type(), 1));
    ctx_.builder().CreateStore(new_depth, ad_tape_depth);

    // Set new tape as current
    ctx_.builder().CreateStore(new_tape, ctx_.currentAdTape());

    // Set AD mode active
    ctx_.builder().CreateStore(llvm::ConstantInt::get(ctx_.int1Type(), 1), ad_mode_active);
}

/**
 * @brief Pop the AD tape stack, restoring the enclosing tape (nested gradients).
 *
 * Decrements the depth counter, restores the tape saved at stack[new_depth] as
 * the current tape, and keeps AD mode active only while depth remains greater
 * than zero (i.e. deactivates it when leaving the outermost gradient). Paired
 * with pushTapeContext.
 */
void AutodiffCodegen::popTapeContext() {
    llvm::GlobalVariable* ad_tape_depth = ctx_.adTapeDepth();
    llvm::GlobalVariable* ad_tape_stack = ctx_.adTapeStack();
    llvm::GlobalVariable* current_ad_tape_var = ctx_.currentAdTape();
    llvm::GlobalVariable* ad_mode_active = ctx_.adModeActive();

    if (!ad_tape_depth || !ad_tape_stack || !current_ad_tape_var || !ad_mode_active) {
        eshkol_warn("popTapeContext: AD globals not initialized");
        return;
    }

    // Load current depth
    llvm::Value* depth = ctx_.builder().CreateLoad(ctx_.int64Type(), ad_tape_depth);

    // Decrement depth
    llvm::Value* new_depth = ctx_.builder().CreateSub(depth, llvm::ConstantInt::get(ctx_.int64Type(), 1));
    ctx_.builder().CreateStore(new_depth, ad_tape_depth);

    // Restore tape from stack[new_depth]
    llvm::ArrayType* stack_type = llvm::ArrayType::get(ctx_.ptrType(), CodegenContext::MAX_TAPE_DEPTH);
    llvm::Value* slot_ptr = ctx_.builder().CreateGEP(stack_type, ad_tape_stack,
        {llvm::ConstantInt::get(ctx_.int64Type(), 0), new_depth});
    llvm::Value* saved_tape = ctx_.builder().CreateLoad(ctx_.ptrType(), slot_ptr);

    // Set restored tape as current
    ctx_.builder().CreateStore(saved_tape, ctx_.currentAdTape());

    // Set AD mode based on whether we still have active tapes
    // If new_depth == 0, we're exiting the outermost gradient
    llvm::Value* still_active = ctx_.builder().CreateICmpNE(new_depth,
        llvm::ConstantInt::get(ctx_.int64Type(), 0));
    ctx_.builder().CreateStore(still_active, ad_mode_active);
}

/**
 * @brief Return the enclosing (parent) AD tape for a nested gradient, or null if not nested.
 *
 * When the tape depth is greater than zero this returns stack[depth-1] (the tape
 * of the outer differentiation), otherwise a null pointer. Used to record
 * operations on the outer tape for double-backward.
 *
 * @return Pointer to the outer tape, or a null pointer when at the top level.
 */
llvm::Value* AutodiffCodegen::getOuterTape() {
    llvm::GlobalVariable* ad_tape_depth = ctx_.adTapeDepth();
    llvm::GlobalVariable* ad_tape_stack = ctx_.adTapeStack();

    if (!ad_tape_depth || !ad_tape_stack) {
        return llvm::ConstantPointerNull::get(ctx_.ptrType());
    }

    llvm::Value* depth = ctx_.builder().CreateLoad(ctx_.int64Type(), ad_tape_depth);

    // Check if nested (depth > 0)
    llvm::Function* current_func = ctx_.builder().GetInsertBlock()->getParent();
    llvm::BasicBlock* nested_bb = llvm::BasicBlock::Create(ctx_.context(), "outer_tape_nested", current_func);
    llvm::BasicBlock* not_nested_bb = llvm::BasicBlock::Create(ctx_.context(), "outer_tape_not_nested", current_func);
    llvm::BasicBlock* merge_bb = llvm::BasicBlock::Create(ctx_.context(), "outer_tape_merge", current_func);

    llvm::Value* is_nested = ctx_.builder().CreateICmpUGT(depth, llvm::ConstantInt::get(ctx_.int64Type(), 0));
    ctx_.builder().CreateCondBr(is_nested, nested_bb, not_nested_bb);

    // Nested: get tape from stack[depth-1]
    ctx_.builder().SetInsertPoint(nested_bb);
    llvm::Value* outer_idx = ctx_.builder().CreateSub(depth, llvm::ConstantInt::get(ctx_.int64Type(), 1));
    llvm::ArrayType* stack_type = llvm::ArrayType::get(ctx_.ptrType(), CodegenContext::MAX_TAPE_DEPTH);
    llvm::Value* outer_slot = ctx_.builder().CreateGEP(stack_type, ad_tape_stack,
        {llvm::ConstantInt::get(ctx_.int64Type(), 0), outer_idx});
    llvm::Value* outer_tape = ctx_.builder().CreateLoad(ctx_.ptrType(), outer_slot);
    ctx_.builder().CreateBr(merge_bb);
    llvm::BasicBlock* nested_exit = ctx_.builder().GetInsertBlock();

    // Not nested: return null
    ctx_.builder().SetInsertPoint(not_nested_bb);
    llvm::Value* null_tape = llvm::ConstantPointerNull::get(ctx_.ptrType());
    ctx_.builder().CreateBr(merge_bb);
    llvm::BasicBlock* not_nested_exit = ctx_.builder().GetInsertBlock();

    // Merge
    ctx_.builder().SetInsertPoint(merge_bb);
    llvm::PHINode* result = ctx_.builder().CreatePHI(ctx_.ptrType(), 2, "outer_tape_result");
    result->addIncoming(outer_tape, nested_exit);
    result->addIncoming(null_tape, not_nested_exit);

    return result;
}

/** @brief Return an i1 that is true when the AD tape depth is greater than zero (inside a nested gradient). */
llvm::Value* AutodiffCodegen::isNested() {
    llvm::GlobalVariable* ad_tape_depth = ctx_.adTapeDepth();
    if (!ad_tape_depth) {
        return llvm::ConstantInt::get(ctx_.int1Type(), 0);
    }

    llvm::Value* depth = ctx_.builder().CreateLoad(ctx_.int64Type(), ad_tape_depth);
    return ctx_.builder().CreateICmpUGT(depth, llvm::ConstantInt::get(ctx_.int64Type(), 0));
}

// ===== TAPE-SPECIFIC AD NODE OPERATIONS =====
// Used for double backward - record operations on outer tape

/**
 * @brief Allocate an AD constant/leaf node holding a value and append it to a specific tape.
 *
 * Creates a node of type constant (0) with the given value (converted to double
 * if integral), zero-initialized gradient, null inputs and a fresh node id, then
 * registers it on tape_ptr. Used when recording operations on the outer tape for
 * double-backward.
 *
 * @param tape_ptr The tape to record the node on.
 * @param value The primal value to store.
 * @return The new node pointer, or nullptr on error.
 */
llvm::Value* AutodiffCodegen::createADConstantOnTape(llvm::Value* tape_ptr, llvm::Value* value) {
    if (!tape_ptr || !value) return nullptr;

    // Convert value to double if needed
    if (value->getType()->isIntegerTy()) {
        value = ctx_.builder().CreateSIToFP(value, ctx_.doubleType());
    }

    // Allocate AD node
    llvm::Value* arena_ptr = getArenaPtr();
    if (!arena_ptr) return nullptr;

    llvm::Function* alloc_func = mem_.getArenaAllocateAdNodeWithHeader();
    if (!alloc_func) return nullptr;

    llvm::Value* node_ptr = ctx_.builder().CreateCall(alloc_func, {arena_ptr});

    llvm::StructType* ad_type = ctx_.adNodeType();

    // Set type = AD_NODE_CONSTANT (0)
    llvm::Value* type_ptr = ctx_.builder().CreateStructGEP(ad_type, node_ptr, 0);
    ctx_.builder().CreateStore(llvm::ConstantInt::get(ctx_.int32Type(), 0), type_ptr);

    // Set value
    llvm::Value* value_ptr = ctx_.builder().CreateStructGEP(ad_type, node_ptr, 1);
    ctx_.builder().CreateStore(value, value_ptr);

    // Initialize gradient = 0.0
    llvm::Value* grad_ptr = ctx_.builder().CreateStructGEP(ad_type, node_ptr, 2);
    ctx_.builder().CreateStore(llvm::ConstantFP::get(ctx_.doubleType(), 0.0), grad_ptr);

    // Set input pointers to null (constant has no inputs)
    llvm::Value* input1_ptr = ctx_.builder().CreateStructGEP(ad_type, node_ptr, 3);
    ctx_.builder().CreateStore(llvm::ConstantPointerNull::get(ctx_.ptrType()), input1_ptr);

    llvm::Value* input2_ptr = ctx_.builder().CreateStructGEP(ad_type, node_ptr, 4);
    ctx_.builder().CreateStore(llvm::ConstantPointerNull::get(ctx_.ptrType()), input2_ptr);

    // Set node ID
    llvm::Value* id_ptr = ctx_.builder().CreateStructGEP(ad_type, node_ptr, 5);
    ctx_.builder().CreateStore(llvm::ConstantInt::get(ctx_.int64Type(), next_node_id_++), id_ptr);

    // Add to specified tape
    llvm::Function* add_node_func = mem_.getArenaTapeAddNode();
    if (add_node_func) {
        ctx_.builder().CreateCall(add_node_func, {tape_ptr, node_ptr});
    }

    return node_ptr;
}

/**
 * @brief Record a binary AD operation node on a specific tape (double-backward support).
 *
 * Reads the primal values of the two input nodes, computes the forward result for
 * op_type (add, sub, mul, div, pow, max, min, atan2), then allocates a new node
 * of that type storing the result, zero gradient, links to both input nodes and a
 * fresh id, and appends it to tape_ptr.
 *
 * @param tape_ptr The tape to record the node on.
 * @param op_type The binary AD op code (2 add, 3 sub, 4 mul, 5 div, 10 pow, 44 max, 45 min, plus atan2).
 * @param left_node First operand node.
 * @param right_node Second operand node.
 * @return The new node pointer, or nullptr on unknown op or error.
 */
llvm::Value* AutodiffCodegen::recordADNodeBinaryOnTape(llvm::Value* tape_ptr, uint32_t op_type,
                                                        llvm::Value* left_node, llvm::Value* right_node) {
    if (!tape_ptr || !left_node || !right_node) return nullptr;

    // Load values from input nodes
    llvm::Value* left_value = loadNodeValue(left_node);
    llvm::Value* right_value = loadNodeValue(right_node);

    if (!left_value || !right_value) return nullptr;

    // Compute result value based on operation
    llvm::Value* result_value = nullptr;
    switch (op_type) {
        case 2: // AD_NODE_ADD
            result_value = ctx_.builder().CreateFAdd(left_value, right_value);
            break;
        case 3: // AD_NODE_SUB
            result_value = ctx_.builder().CreateFSub(left_value, right_value);
            break;
        case 4: // AD_NODE_MUL
            result_value = ctx_.builder().CreateFMul(left_value, right_value);
            break;
        case 5: // AD_NODE_DIV
            result_value = ctx_.builder().CreateFDiv(left_value, right_value);
            break;
        case 10: // AD_NODE_POW
            {
                llvm::Function* pow_func = getMathFunc("pow");
                if (!pow_func) return nullptr;
                result_value = ctx_.builder().CreateCall(pow_func, {left_value, right_value});
            }
            break;
        case 44: // AD_NODE_MAX
            {
                // max(a, b) = a if a > b else b
                llvm::Value* cmp = ctx_.builder().CreateFCmpOGT(left_value, right_value);
                result_value = ctx_.builder().CreateSelect(cmp, left_value, right_value);
            }
            break;
        case 45: // AD_NODE_MIN
            {
                // min(a, b) = a if a < b else b
                llvm::Value* cmp = ctx_.builder().CreateFCmpOLT(left_value, right_value);
                result_value = ctx_.builder().CreateSelect(cmp, left_value, right_value);
            }
            break;
        case AD_NODE_ATAN2:
            {
                llvm::Function* atan2_func = getMathFunc("atan2");
                if (!atan2_func) return nullptr;
                result_value = ctx_.builder().CreateCall(atan2_func, {left_value, right_value});
            }
            break;
        default:
            eshkol_warn("Unknown binary AD operation type: %u", op_type);
            return nullptr;
    }

    // Allocate new AD node
    llvm::Value* arena_ptr = getArenaPtr();
    if (!arena_ptr) return nullptr;

    llvm::Function* alloc_func = mem_.getArenaAllocateAdNodeWithHeader();
    if (!alloc_func) return nullptr;

    llvm::Value* node_ptr = ctx_.builder().CreateCall(alloc_func, {arena_ptr});

    llvm::StructType* ad_type = ctx_.adNodeType();

    // Set operation type
    llvm::Value* type_ptr = ctx_.builder().CreateStructGEP(ad_type, node_ptr, 0);
    ctx_.builder().CreateStore(llvm::ConstantInt::get(ctx_.int32Type(), op_type), type_ptr);

    // Set computed value
    llvm::Value* value_ptr = ctx_.builder().CreateStructGEP(ad_type, node_ptr, 1);
    ctx_.builder().CreateStore(result_value, value_ptr);

    // Initialize gradient = 0.0
    llvm::Value* grad_ptr = ctx_.builder().CreateStructGEP(ad_type, node_ptr, 2);
    ctx_.builder().CreateStore(llvm::ConstantFP::get(ctx_.doubleType(), 0.0), grad_ptr);

    // Set input pointers
    llvm::Value* input1_ptr = ctx_.builder().CreateStructGEP(ad_type, node_ptr, 3);
    ctx_.builder().CreateStore(left_node, input1_ptr);

    llvm::Value* input2_ptr = ctx_.builder().CreateStructGEP(ad_type, node_ptr, 4);
    ctx_.builder().CreateStore(right_node, input2_ptr);

    // Set node ID
    llvm::Value* id_ptr = ctx_.builder().CreateStructGEP(ad_type, node_ptr, 5);
    ctx_.builder().CreateStore(llvm::ConstantInt::get(ctx_.int64Type(), next_node_id_++), id_ptr);

    // Add to specified tape
    llvm::Function* add_node_func = mem_.getArenaTapeAddNode();
    if (add_node_func) {
        ctx_.builder().CreateCall(add_node_func, {tape_ptr, node_ptr});
    }

    return node_ptr;
}

// ===== AD NODE HELPERS =====
// Access fields of AD nodes

/** @brief Load the primal value (field 1) of an AD node as a double; nullptr if node_ptr is null. */
llvm::Value* AutodiffCodegen::loadNodeValue(llvm::Value* node_ptr) {
    if (!node_ptr) return nullptr;
    llvm::StructType* ad_type = ctx_.adNodeType();
    llvm::Value* value_ptr = ctx_.builder().CreateStructGEP(ad_type, node_ptr, 1);
    return ctx_.builder().CreateLoad(ctx_.doubleType(), value_ptr);
}

/** @brief Load the accumulated gradient (field 2) of an AD node as a double; nullptr if node_ptr is null. */
llvm::Value* AutodiffCodegen::loadNodeGradient(llvm::Value* node_ptr) {
    if (!node_ptr) return nullptr;
    llvm::StructType* ad_type = ctx_.adNodeType();
    llvm::Value* grad_ptr = ctx_.builder().CreateStructGEP(ad_type, node_ptr, 2);
    return ctx_.builder().CreateLoad(ctx_.doubleType(), grad_ptr);
}

llvm::Value* AutodiffCodegen::loadNodeGradientTagged(llvm::Value* node_ptr) {
    if (!node_ptr) return tagged_.packDouble(
        llvm::ConstantFP::get(ctx_.doubleType(), 0.0));
    llvm::Function* current_func = ctx_.builder().GetInsertBlock()->getParent();
    llvm::AllocaInst* out = nullptr;
    {
        llvm::IRBuilder<> entry_builder(&current_func->getEntryBlock(),
                                        current_func->getEntryBlock().begin());
        out = entry_builder.CreateAlloca(ctx_.taggedValueType(), nullptr,
                                         "node_gradient_tagged");
    }
    ctx_.builder().CreateCall(ctx_.module().getOrInsertFunction(
        "eshkol_ad_node_gradient_tagged",
        llvm::FunctionType::get(ctx_.voidType(),
            {ctx_.ptrType(), ctx_.ptrType(), ctx_.ptrType()}, false)),
        {getArenaPtr(), node_ptr, out});
    return ctx_.builder().CreateLoad(ctx_.taggedValueType(), out);
}

/** @brief Overwrite an AD node's gradient field (field 2) with the given value; no-op on null args. */
void AutodiffCodegen::storeNodeGradient(llvm::Value* node_ptr, llvm::Value* gradient) {
    if (!node_ptr || !gradient) return;
    llvm::StructType* ad_type = ctx_.adNodeType();
    llvm::Value* grad_ptr = ctx_.builder().CreateStructGEP(ad_type, node_ptr, 2);
    ctx_.builder().CreateStore(gradient, grad_ptr);
}

/**
 * @brief Add a gradient contribution into an AD node's gradient field (chain-rule accumulation).
 *
 * Emits a runtime null check on node_ptr (leaf inputs may be null) and, when
 * non-null, performs grad = grad + gradient_to_add. This is the accumulation
 * primitive used by propagateGradient during the backward pass.
 *
 * @param node_ptr The input node whose gradient is being accumulated (may be null at runtime).
 * @param gradient_to_add The gradient contribution to add.
 */
void AutodiffCodegen::accumulateGradient(llvm::Value* node_ptr, llvm::Value* gradient_to_add) {
    if (!node_ptr || !gradient_to_add) return;  // Compile-time check

    // RUNTIME NULL CHECK: Generate LLVM IR to check if node_ptr is null at runtime
    // This is critical because AD constant/variable nodes have null input pointers
    llvm::Function* current_func = ctx_.builder().GetInsertBlock()->getParent();

    llvm::BasicBlock* accumulate_block = llvm::BasicBlock::Create(ctx_.context(), "accumulate_grad", current_func);
    llvm::BasicBlock* skip_accumulate = llvm::BasicBlock::Create(ctx_.context(), "skip_accumulate", current_func);
    llvm::BasicBlock* merge_accumulate = llvm::BasicBlock::Create(ctx_.context(), "merge_accumulate", current_func);

    // Check if node_ptr is null at runtime
    llvm::Value* is_null = ctx_.builder().CreateICmpEQ(node_ptr,
        llvm::ConstantPointerNull::get(ctx_.ptrType()));
    ctx_.builder().CreateCondBr(is_null, skip_accumulate, accumulate_block);

    // Non-null path: perform gradient accumulation
    ctx_.builder().SetInsertPoint(accumulate_block);
    llvm::StructType* ad_type = ctx_.adNodeType();
    llvm::Value* grad_ptr = ctx_.builder().CreateStructGEP(ad_type, node_ptr, 2);
    llvm::Value* current_grad = ctx_.builder().CreateLoad(ctx_.doubleType(), grad_ptr);
    llvm::Value* new_grad = ctx_.builder().CreateFAdd(current_grad, gradient_to_add);
    ctx_.builder().CreateStore(new_grad, grad_ptr);
    ctx_.builder().CreateBr(merge_accumulate);

    // Null path: skip accumulation
    ctx_.builder().SetInsertPoint(skip_accumulate);
    ctx_.builder().CreateBr(merge_accumulate);

    // Merge point: continue from here
    ctx_.builder().SetInsertPoint(merge_accumulate);
}

// ===== ML ACTIVATION FUNCTION DUAL NUMBER OPERATIONS =====
// These implement chain rule for ML activation functions

/**
 * @brief Forward-mode dual ReLU: value max(0, a), tangent a' when a > 0 else 0.
 *
 * @param dual Input dual number (primal a, tangent a').
 * @return New dual number carrying relu(a) and its subgradient-scaled tangent.
 */
llvm::Value* AutodiffCodegen::dualRelu(llvm::Value* dual) {
    if (!dual) return nullptr;

    llvm::Value* a = getDualPrimal(dual);
    llvm::Value* a_prime = getDualTangent(dual);

    llvm::Value* zero = llvm::ConstantFP::get(ctx_.doubleType(), 0.0);

    // Value: max(0, a)
    llvm::Value* is_positive = ctx_.builder().CreateFCmpOGT(a, zero);
    llvm::Value* value = ctx_.builder().CreateSelect(is_positive, a, zero);

    // Derivative: a > 0 ? a' : 0
    llvm::Value* deriv = ctx_.builder().CreateSelect(is_positive, a_prime, zero);

    return createDualNumber(value, deriv);
}

/**
 * @brief Forward-mode dual sigmoid s(a) = 1 / (1 + exp(-a)).
 *
 * Computes the primal s(a), first derivative s(1-s) and second derivative
 * s(1-s)(1-2s), then applies them via dualUnaryChain so higher-order tangents
 * (double-forward) propagate correctly.
 *
 * @param dual Input dual number.
 * @return New dual number for the sigmoid activation.
 */
llvm::Value* AutodiffCodegen::dualSigmoid(llvm::Value* dual) {
    if (!dual) return nullptr;
    llvm::Value* a = dualField(ctx_, dual, 0);
    llvm::Function* exp_func = getMathFunc("exp");
    if (!exp_func) return nullptr;
    auto& b = ctx_.builder();
    // σ(a) = 1 / (1 + exp(-a))
    llvm::Value* exp_neg_a = b.CreateCall(exp_func, {b.CreateFNeg(a)});
    llvm::Value* one = llvm::ConstantFP::get(ctx_.doubleType(), 1.0);
    llvm::Value* sigma_a = b.CreateFDiv(one, b.CreateFAdd(one, exp_neg_a));
    // g'  = σ(1-σ);  g'' = σ(1-σ)(1-2σ)
    llvm::Value* oms = b.CreateFSub(one, sigma_a);
    llvm::Value* fpa = b.CreateFMul(sigma_a, oms);
    llvm::Value* two = llvm::ConstantFP::get(ctx_.doubleType(), 2.0);
    llvm::Value* one_minus_2s = b.CreateFSub(one, b.CreateFMul(two, sigma_a));
    llvm::Value* fppa = b.CreateFMul(fpa, one_minus_2s);
    // g''' = g' * ((1 - 2*sigma)^2 - 2*g')
    llvm::Value* fpppa = b.CreateFMul(
        fpa,
        b.CreateFSub(b.CreateFMul(one_minus_2s, one_minus_2s),
                     b.CreateFMul(two, fpa)));
    return dualUnaryChain(ctx_, dual, sigma_a, fpa, fppa, fpppa);
}

/**
 * @brief Forward-mode dual GELU using the tanh approximation (matching tensorGelu).
 *
 * Primal is 0.5 * a * (1 + tanh(u)) with u = sqrt(2/pi) * (a + 0.044715 * a^3);
 * the tangent multiplies a' by the exact derivative of that expression
 * (via sech^2(u) times u').
 *
 * @param dual Input dual number.
 * @return New dual number for the GELU activation.
 */
llvm::Value* AutodiffCodegen::dualGelu(llvm::Value* dual) {
    if (!dual) return nullptr;

    llvm::Value* a = getDualPrimal(dual);
    llvm::Value* a_prime = getDualTangent(dual);

    llvm::Function* exp_func = getMathFunc("exp");
    if (!exp_func) return nullptr;

    llvm::Value* half = llvm::ConstantFP::get(ctx_.doubleType(), 0.5);
    llvm::Value* one = llvm::ConstantFP::get(ctx_.doubleType(), 1.0);
    llvm::Value* two = llvm::ConstantFP::get(ctx_.doubleType(), 2.0);
    llvm::Value* three = llvm::ConstantFP::get(ctx_.doubleType(), 3.0);
    llvm::Value* sqrt_2_pi = llvm::ConstantFP::get(ctx_.doubleType(), 0.7978845608028654);
    llvm::Value* coeff = llvm::ConstantFP::get(ctx_.doubleType(), 0.044715);

    llvm::Value* a_sq = ctx_.builder().CreateFMul(a, a);
    llvm::Value* a_cubed = ctx_.builder().CreateFMul(a_sq, a);
    llvm::Value* inner = ctx_.builder().CreateFAdd(
        a, ctx_.builder().CreateFMul(coeff, a_cubed));
    llvm::Value* u = ctx_.builder().CreateFMul(sqrt_2_pi, inner);
    llvm::Value* exp_2u = ctx_.builder().CreateCall(
        exp_func, {ctx_.builder().CreateFMul(two, u)});
    llvm::Value* tanh_u = ctx_.builder().CreateFDiv(
        ctx_.builder().CreateFSub(exp_2u, one),
        ctx_.builder().CreateFAdd(exp_2u, one));

    llvm::Value* value = ctx_.builder().CreateFMul(
        half, ctx_.builder().CreateFMul(a, ctx_.builder().CreateFAdd(one, tanh_u)));

    llvm::Value* tanh_sq = ctx_.builder().CreateFMul(tanh_u, tanh_u);
    llvm::Value* sech_sq = ctx_.builder().CreateFSub(one, tanh_sq);
    llvm::Value* inner_prime = ctx_.builder().CreateFAdd(
        one, ctx_.builder().CreateFMul(three, ctx_.builder().CreateFMul(coeff, a_sq)));
    llvm::Value* u_prime = ctx_.builder().CreateFMul(sqrt_2_pi, inner_prime);
    llvm::Value* first = ctx_.builder().CreateFMul(
        half, ctx_.builder().CreateFAdd(one, tanh_u));
    llvm::Value* second = ctx_.builder().CreateFMul(
        half, ctx_.builder().CreateFMul(a, ctx_.builder().CreateFMul(sech_sq, u_prime)));
    llvm::Value* total_deriv = ctx_.builder().CreateFAdd(first, second);
    llvm::Value* deriv = ctx_.builder().CreateFMul(a_prime, total_deriv);

    return createDualNumber(value, deriv);
}

/**
 * @brief Forward-mode dual Leaky ReLU: value a when a > 0 else alpha*a; tangent a' or alpha*a'.
 *
 * @param dual Input dual number.
 * @param alpha Negative-slope coefficient applied when a <= 0.
 * @return New dual number for the leaky-ReLU activation.
 */
llvm::Value* AutodiffCodegen::dualLeakyRelu(llvm::Value* dual, double alpha) {
    if (!dual) return nullptr;

    llvm::Value* a = getDualPrimal(dual);
    llvm::Value* a_prime = getDualTangent(dual);

    llvm::Value* zero = llvm::ConstantFP::get(ctx_.doubleType(), 0.0);
    llvm::Value* alpha_val = llvm::ConstantFP::get(ctx_.doubleType(), alpha);

    // Value: a > 0 ? a : α * a
    llvm::Value* is_positive = ctx_.builder().CreateFCmpOGT(a, zero);
    llvm::Value* alpha_a = ctx_.builder().CreateFMul(alpha_val, a);
    llvm::Value* value = ctx_.builder().CreateSelect(is_positive, a, alpha_a);

    // Derivative: a > 0 ? a' : α * a'
    llvm::Value* alpha_a_prime = ctx_.builder().CreateFMul(alpha_val, a_prime);
    llvm::Value* deriv = ctx_.builder().CreateSelect(is_positive, a_prime, alpha_a_prime);

    return createDualNumber(value, deriv);
}

/**
 * @brief Forward-mode dual SiLU/Swish: value a * s(a) with s the sigmoid.
 *
 * Tangent is a' * s(a) * (1 + a * (1 - s(a))), the chain-rule derivative of
 * a * s(a).
 *
 * @param dual Input dual number.
 * @return New dual number for the SiLU activation.
 */
llvm::Value* AutodiffCodegen::dualSilu(llvm::Value* dual) {
    if (!dual) return nullptr;

    llvm::Value* a = getDualPrimal(dual);
    llvm::Value* a_prime = getDualTangent(dual);

    llvm::Function* exp_func = getMathFunc("exp");
    if (!exp_func) return nullptr;

    llvm::Value* one = llvm::ConstantFP::get(ctx_.doubleType(), 1.0);

    // σ(a) = 1 / (1 + exp(-a))
    llvm::Value* neg_a = ctx_.builder().CreateFNeg(a);
    llvm::Value* exp_neg_a = ctx_.builder().CreateCall(exp_func, {neg_a});
    llvm::Value* denom = ctx_.builder().CreateFAdd(one, exp_neg_a);
    llvm::Value* sigma_a = ctx_.builder().CreateFDiv(one, denom);

    // Value: a * σ(a)
    llvm::Value* value = ctx_.builder().CreateFMul(a, sigma_a);

    // Derivative: a' * σ(a) * (1 + a * (1 - σ(a)))
    llvm::Value* one_minus_sigma = ctx_.builder().CreateFSub(one, sigma_a);
    llvm::Value* a_times_one_minus = ctx_.builder().CreateFMul(a, one_minus_sigma);
    llvm::Value* one_plus_term = ctx_.builder().CreateFAdd(one, a_times_one_minus);
    llvm::Value* sigma_times_term = ctx_.builder().CreateFMul(sigma_a, one_plus_term);
    llvm::Value* deriv = ctx_.builder().CreateFMul(a_prime, sigma_times_term);

    return createDualNumber(value, deriv);
}

/**
 * @brief Forward-mode dual square: value a^2, tangent 2 * a * a'.
 *
 * @param dual Input dual number.
 * @return New dual number for the square operation.
 */
llvm::Value* AutodiffCodegen::dualSquare(llvm::Value* dual) {
    if (!dual) return nullptr;

    llvm::Value* a = getDualPrimal(dual);
    llvm::Value* a_prime = getDualTangent(dual);

    llvm::Value* two = llvm::ConstantFP::get(ctx_.doubleType(), 2.0);

    // Value: a²
    llvm::Value* value = ctx_.builder().CreateFMul(a, a);

    // Derivative: 2 * a * a'
    llvm::Value* two_a = ctx_.builder().CreateFMul(two, a);
    llvm::Value* deriv = ctx_.builder().CreateFMul(two_a, a_prime);

    return createDualNumber(value, deriv);
}

/**
 * @brief Forward-mode dual max: value max(a, b); tangent a' when a > b else b'.
 *
 * At the non-differentiable tie a == b the b' branch is taken (the select uses a
 * strict a > b comparison), an arbitrary but consistent subgradient choice.
 *
 * @param dual_a First input dual number.
 * @param dual_b Second input dual number.
 * @return New dual number for the max operation.
 */
llvm::Value* AutodiffCodegen::dualMax(llvm::Value* dual_a, llvm::Value* dual_b) {
    if (!dual_a || !dual_b) return nullptr;

    llvm::Value* a = getDualPrimal(dual_a);
    llvm::Value* a_prime = getDualTangent(dual_a);
    llvm::Value* b = getDualPrimal(dual_b);
    llvm::Value* b_prime = getDualTangent(dual_b);

    // Value: max(a, b)
    llvm::Value* a_gt_b = ctx_.builder().CreateFCmpOGT(a, b);
    llvm::Value* value = ctx_.builder().CreateSelect(a_gt_b, a, b);

    // Derivative: a > b ? a' : b'
    llvm::Value* deriv = ctx_.builder().CreateSelect(a_gt_b, a_prime, b_prime);

    return createDualNumber(value, deriv);
}

/**
 * @brief Forward-mode dual min: value min(a, b); tangent a' when a < b else b'.
 *
 * At the non-differentiable tie a == b the b' branch is taken (the select uses a
 * strict a < b comparison), an arbitrary but consistent subgradient choice.
 *
 * @param dual_a First input dual number.
 * @param dual_b Second input dual number.
 * @return New dual number for the min operation.
 */
llvm::Value* AutodiffCodegen::dualMin(llvm::Value* dual_a, llvm::Value* dual_b) {
    if (!dual_a || !dual_b) return nullptr;

    llvm::Value* a = getDualPrimal(dual_a);
    llvm::Value* a_prime = getDualTangent(dual_a);
    llvm::Value* b = getDualPrimal(dual_b);
    llvm::Value* b_prime = getDualTangent(dual_b);

    // Value: min(a, b)
    llvm::Value* a_lt_b = ctx_.builder().CreateFCmpOLT(a, b);
    llvm::Value* value = ctx_.builder().CreateSelect(a_lt_b, a, b);

    // Derivative: a < b ? a' : b'
    llvm::Value* deriv = ctx_.builder().CreateSelect(a_lt_b, a_prime, b_prime);

    return createDualNumber(value, deriv);
}


} // namespace eshkol

#endif // ESHKOL_LLVM_BACKEND_ENABLED
