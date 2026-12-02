// Experimental native-AOT specialization for compiler-produced closure literals.
#pragma once
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Module.h>
#include <llvm/Transforms/Utils/BasicBlockUtils.h>
#include <llvm/Transforms/Utils/Cloning.h>
#include <map>
#include <tuple>

namespace eshkol::builder_specialize {
using namespace llvm;

// Inspect the value actually supplied at the call site. A source name, an
// integer with the same bits, or a captured/mutable binding is insufficient.
// Named procedures use the statically allocated descriptor emitted by
// emitNamedFunctionAsCallableValue. Only use its initializer as a prediction:
// the generated code checks the live code pointer and environment at each call.
inline Function* namedTarget(ConstantStruct& value) {
    if (value.getNumOperands() != 5) return nullptr;
    auto* tag = dyn_cast<ConstantInt>(value.getOperand(0));
    auto* bits = dyn_cast<ConstantExpr>(value.getOperand(4));
    if (!tag || !tag->equalsInt(ESHKOL_VALUE_CALLABLE) ||
        !bits || bits->getOpcode() != Instruction::PtrToInt) return nullptr;

    auto* payload = dyn_cast<GEPOperator>(bits->getOperand(0));
    if (!payload || payload->getNumIndices() != 2) return nullptr;
    auto* first = dyn_cast<ConstantInt>(payload->getOperand(1));
    auto* field = dyn_cast<ConstantInt>(payload->getOperand(2));
    auto* object = dyn_cast<GlobalVariable>(payload->getPointerOperand());
    if (!first || !first->isZero() || !field || !field->equalsInt(1) ||
        !object || !object->hasLocalLinkage() || !object->hasInitializer() ||
        object->getValueType() != payload->getSourceElementType()) return nullptr;

    auto* wrapper = dyn_cast<ConstantStruct>(object->getInitializer());
    if (!wrapper || wrapper->getNumOperands() != 2) return nullptr;
    auto* desc = dyn_cast<ConstantStruct>(wrapper->getOperand(1));
    if (!desc || desc->getNumOperands() != 9) return nullptr;
    auto* addr = dyn_cast<ConstantExpr>(desc->getOperand(0));
    auto* low = dyn_cast<ConstantInt>(desc->getOperand(5));
    auto* high = dyn_cast<ConstantInt>(desc->getOperand(8));
    if (!addr || addr->getOpcode() != Instruction::PtrToInt ||
        !isa<ConstantPointerNull>(desc->getOperand(1)) ||
        !desc->getOperand(6)->isNullValue() || !low || !high ||
        low->getBitWidth() != 8 || high->getBitWidth() != 32) return nullptr;
    auto* fn = dyn_cast<Function>(addr->getOperand(0));
    if (!fn || !fn->hasLocalLinkage() || fn->isDeclaration() ||
        fn->isVarArg() || fn->getCallingConv() != CallingConv::C ||
        fn->arg_size() != (low->getZExtValue() | (high->getZExtValue() << 8)))
        return nullptr;
    return fn;
}

inline Function* literalTarget(Value* value) {
    if (auto* object = dyn_cast<ConstantStruct>(value)) return namedTarget(*object);
    auto* insert = dyn_cast<InsertValueInst>(value);
    if (!insert || insert->getNumIndices()!=1 || insert->getIndices()[0]!=4) return nullptr;
    auto* prefix = dyn_cast<Constant>(insert->getAggregateOperand());
    auto* tag = prefix ? dyn_cast_or_null<ConstantInt>(prefix->getAggregateElement(0u)) : nullptr;
    auto* bits = dyn_cast<PtrToIntInst>(insert->getInsertedValueOperand());
    auto* alloc = bits ? dyn_cast<CallInst>(bits->getPointerOperand()) : nullptr;
    if (!tag || tag->getZExtValue()!=ESHKOL_VALUE_CALLABLE || !alloc ||
        !alloc->getCalledFunction() || alloc->getCalledFunction()->getName()!="arena_allocate_closure_with_header" ||
        alloc->arg_size()!=6) return nullptr;
    auto* addr = dyn_cast<ConstantExpr>(alloc->getArgOperand(1));
    auto* layout = dyn_cast<ConstantInt>(alloc->getArgOperand(2));
    if (!addr || addr->getOpcode()!=Instruction::PtrToInt || !layout) return nullptr;
    auto* f = dyn_cast<Function>(addr->getOperand(0));
    if (!f || !f->hasLocalLinkage() || f->isVarArg() || f->isDeclaration() ||
        f->getCallingConv()!=CallingConv::C ||
        layout->getZExtValue()!=(uint64_t(f->arg_size())<<32)) return nullptr;
    return f;
}

// The unoptimized native emitter spills formals into a TCO slot. Only
// self-forwarding through that slot establishes the same callback on reentry.
inline bool sameFormal(Value* value, Argument* formal) {
    if (value==formal) return true;
    auto* load = dyn_cast<LoadInst>(value);
    auto* slot = load ? dyn_cast<AllocaInst>(load->getPointerOperand()) : nullptr;
    if (!slot) return false;
    bool initialized = false;
    for (auto* use : slot->users()) {
        if (auto* read=dyn_cast<LoadInst>(use)) {
            if (!read->isSimple()) return false;
            continue;
        }
        auto* write=dyn_cast<StoreInst>(use);
        if (!write || !write->isSimple() || write->getPointerOperand()!=slot) return false;
        if (write->getValueOperand()==formal) {
            initialized |= write->getParent()==&formal->getParent()->getEntryBlock();
        } else {
            auto* forwarded=dyn_cast<LoadInst>(write->getValueOperand());
            if (!forwarded || forwarded->getPointerOperand()!=slot) return false;
        }
    }
    return initialized;
}

// Identify the compiler-owned thunk through its metadata. A Scheme function
// may have the same spelling. The payload must be the actual closure operand.
inline Value* dispatchedValue(CallInst& call) {
    auto* thunk=call.getCalledFunction();
    if (!thunk || !thunk->hasInternalLinkage() || call.arg_size()<2) return nullptr;
    auto* meta=call.getModule()->getNamedMetadata(
        "eshkol.native.closure.call."+std::to_string(call.arg_size()-2));
    if (!meta || !meta->getNumOperands() ||
        mdconst::extract<Function>(meta->getOperand(0)->getOperand(0))!=thunk) return nullptr;
    auto* address=dyn_cast<IntToPtrInst>(call.getArgOperand(0));
    auto* code=address ? dyn_cast<LoadInst>(address->getOperand(0)) : nullptr;
    auto* object=code ? dyn_cast<IntToPtrInst>(code->getPointerOperand()) : nullptr;
    auto* payload=object ? dyn_cast<ExtractValueInst>(object->getOperand(0)) : nullptr;
    if (!payload || payload->getNumIndices()!=1 || payload->getIndices()[0]!=4) return nullptr;
    return payload->getAggregateOperand();
}

inline Value* captureEnvironment(CallInst& call) {
    // The emitter passes the address of the first capture slot, one word
    // beyond the environment header. Test its base, not the slot address.
    auto* slots=dyn_cast<GetElementPtrInst>(call.getArgOperand(1));
    if (!slots || !slots->getSourceElementType()->isIntegerTy(8) || slots->getNumIndices()!=1)
        return nullptr;
    auto* offset=dyn_cast<ConstantInt>(slots->getOperand(1));
    return offset && offset->equalsInt(8) ? slots->getPointerOperand() : nullptr;
}

inline bool compatible(CallInst& call, Function& target) {
    if (call.arg_size()!=target.arg_size()+2 || call.getType()!=target.getReturnType() ||
        !captureEnvironment(call)) return false;
    for (unsigned i=0;i<target.arg_size();++i)
        if (call.getArgOperand(i+2)->getType()!=target.getArg(i)->getType()) return false;
    return true;
}

inline void promote(CallInst* old, Function& target) {
    IRBuilder<> ir(old);
    Value* code=ir.CreateICmpEQ(old->getArgOperand(0),&target);
    Value* match=ir.CreateAnd(code,ir.CreateIsNull(captureEnvironment(*old)),"known.callback");
    Instruction *yes, *no;
    SplitBlockAndInsertIfThenElse(match,old,&yes,&no);
    old->moveBefore(no->getIterator());
    ir.SetInsertPoint(yes);
    // The slow edge retains the original ABI. The fast edge uses the exact
    // capture-free signature. Both see the same evaluated arguments.
    SmallVector<Value*> args;
    for (unsigned i=2;i<old->arg_size();++i) args.push_back(old->getArgOperand(i));
    auto* direct=ir.CreateCall(&target,args);
    auto* tail=cast<BranchInst>(no)->getSuccessor(0);
    auto* result=PHINode::Create(old->getType(),2,"callback.result",tail->begin());
    old->replaceAllUsesWith(result);
    result->addIncoming(direct,yes->getParent());
    result->addIncoming(old,no->getParent());
}

inline void run(Module& module) {
    struct Site {CallInst* outer; Function* builder; unsigned parameter; Function* target;};
    SmallVector<Site> sites;
    for (auto& caller:module) for (auto& bb:caller) for (auto& inst:bb) {
        auto* outer=dyn_cast<CallInst>(&inst);
        auto* builder=outer ? outer->getCalledFunction() : nullptr;
        if (!builder || !builder->hasLocalLinkage() || builder->isDeclaration() || builder->isVarArg())
            continue;
        for (unsigned i=0;i<builder->arg_size();++i)
            if (auto* target=literalTarget(outer->getArgOperand(i))) {
                sites.push_back({outer,builder,i,target});
            }
    }
    std::map<std::tuple<Function*,unsigned,Function*>,Function*> variants;
    std::map<Function*,unsigned> counts;
    size_t clonedInstructions = 0;
    for (auto [outer,builder,parameter,target]:sites) {
        if (outer->getCalledFunction()!=builder) continue;
        const auto key = std::make_tuple(builder, parameter, target);
        auto previous = variants.find(key);
        if (previous != variants.end()) {
            outer->setCalledFunction(previous->second);
            continue;
        }
        const size_t cost = builder->getInstructionCount();
        if (counts[builder] >= 8 || variants.size() >= 64 ||
            cost > 131072 - clonedInstructions) continue;
        Function* clone = nullptr;
        {
            SmallVector<CallInst*> calls;
            for (auto& bb:*builder) for (auto& inst:bb)
                if (auto* call=dyn_cast<CallInst>(&inst))
                    if (auto* value = dispatchedValue(*call))
                        if (compatible(*call, *target) && sameFormal(value, builder->getArg(parameter)))
                            calls.push_back(call);
            if (calls.empty()) continue;
            ValueToValueMapTy map;
            clone=CloneFunction(builder,map);
            clone->setLinkage(GlobalValue::InternalLinkage);
            clone->setName(builder->getName()+".callback."+target->getName());
            for (auto* call:calls) promote(cast<CallInst>(map[call]),*target);
            variants.emplace(key, clone);
            clonedInstructions += cost;
            ++counts[builder];
        }
        outer->setCalledFunction(clone);
    }
}
} // namespace eshkol::builder_specialize
