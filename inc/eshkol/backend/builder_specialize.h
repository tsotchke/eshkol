// Experimental native-AOT specialization for compiler-produced closure literals.
#pragma once
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/InstIterator.h>
#include <llvm/Transforms/Utils/BasicBlockUtils.h>
#include <llvm/Transforms/Utils/Cloning.h>
#include <map>
#include <set>
#include <vector>
#include <memory>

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

// OALR ABI v2 wraps forwarded tagged arguments in an insertvalue whose payload
// slot comes from @eshkol_region_resolve_payload(extract(v, 4), zext(extract(v, 0))).
// For capture-free named procedures (static descriptors) this preserves the value,
// and the leaf dispatch guard still checks the live code pointer and null env.
inline Value* unwrapRegionResolve(Value* value) {
    while (auto* ins = dyn_cast<InsertValueInst>(value)) {
        if (ins->getNumIndices() != 1 || ins->getIndices()[0] != 4) break;
        auto* base = ins->getAggregateOperand();
        auto* call = dyn_cast<CallInst>(ins->getInsertedValueOperand());
        if (!call || !call->getCalledFunction() ||
            call->getCalledFunction()->getName() != "eshkol_region_resolve_payload" ||
            call->arg_size() != 2) break;
        auto* p_ext = dyn_cast<ExtractValueInst>(call->getArgOperand(0));
        auto* t_zext = dyn_cast<ZExtInst>(call->getArgOperand(1));
        auto* t_ext = t_zext ? dyn_cast<ExtractValueInst>(t_zext->getOperand(0)) : nullptr;
        if (!p_ext || p_ext->getNumIndices() != 1 || p_ext->getIndices()[0] != 4 ||
            p_ext->getAggregateOperand() != base ||
            !t_ext || t_ext->getNumIndices() != 1 || t_ext->getIndices()[0] != 0 ||
            t_ext->getAggregateOperand() != base) break;
        value = base;
    }
    return value;
}

// The unoptimized native emitter spills formals into a TCO slot. Only
// self-forwarding through that slot establishes the same callback on reentry.
inline bool sameFormal(Value* value, Argument* formal) {
    value = unwrapRegionResolve(value);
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

// Only capture-free literal targets enter a context. Other formals retain
// their ordinary runtime value and continue through generic closure dispatch.
using KnownTargets = std::map<unsigned, Function*>;
using Formal = std::pair<Function*, unsigned>;

struct Supply {
    unsigned position;
    Function* literal;
    Argument* forwarded;
};

struct CallEdge {
    CallInst* call;
    Function* callee;
    SmallVector<Supply, 4> supplies;
};

struct HelperBody {
    SmallVector<CallEdge, 4> edges;
    SmallVector<std::pair<CallInst*, unsigned>, 4> dispatches;
};

inline Argument* originalFormal(Value* value, Function& caller) {
    for (auto& arg : caller.args()) {
        if (arg.getType() == value->getType() && sameFormal(value, &arg)) return &arg;
    }
    return nullptr;
}

inline void run(Module& module) {
    std::map<Function*, HelperBody> bodies;
    std::map<Formal, SmallVector<Formal, 2>> predecessors;
    std::set<Formal> relevant;
    std::vector<Formal> pending;
    std::vector<Function*> originals;

    for (auto& caller : module) {
        originals.push_back(&caller);
        for (auto& inst : instructions(caller)) {
            auto* call = dyn_cast<CallInst>(&inst);
            if (!call) continue;
            if (auto* value = dispatchedValue(*call)) {
                if (auto* formal = originalFormal(value, caller)) {
                    bodies[&caller].dispatches.emplace_back(call, formal->getArgNo());
                    Formal position{&caller, formal->getArgNo()};
                    if (relevant.insert(position).second) pending.push_back(position);
                }
                continue;
            }

            auto* callee = call->getCalledFunction();
            if (!callee || !callee->hasLocalLinkage() || callee->isDeclaration() ||
                callee->isVarArg() || callee->getFunctionType() != call->getFunctionType()) continue;

            CallEdge edge{call, callee, {}};
            for (auto& arg : callee->args()) {
                if (!arg.getType()->isStructTy()) continue;
                unsigned position = arg.getArgNo();
                auto* value = call->getArgOperand(position);
                Function* literal = literalTarget(value);
                Argument* forwarded = literal ? nullptr : originalFormal(value, caller);
                if (literal || forwarded) edge.supplies.push_back({position, literal, forwarded});
                if (forwarded) predecessors[{callee, position}].push_back({&caller, forwarded->getArgNo()});
            }
            // Cloning a recursive body can redirect a self-call to the clone.
            // Retain unknown self-edges so we can restore the generic call.
            if (!edge.supplies.empty() || callee == &caller) bodies[&caller].edges.push_back(std::move(edge));
        }
    }

    // Propagate relevance backwards from actual applications. Receiving or
    // storing a callback alone does not justify cloning a helper.
    for (size_t i = 0; i < pending.size(); ++i) {
        for (auto position : predecessors[pending[i]]) {
            if (relevant.insert(position).second) pending.push_back(position);
        }
    }

    struct Variant {
        Function* source;
        KnownTargets known;
        ValueToValueMapTy values;
    };
    std::map<std::pair<Function*, KnownTargets>, Function*> variants;
    std::map<Function*, unsigned> counts;
    std::vector<std::unique_ptr<Variant>> work;
    size_t clonedInstructions = 0;
    auto selectCallee = [&](const CallEdge& edge, const KnownTargets& parent) -> Function* {
        auto* helper = edge.callee;
        KnownTargets known;
        for (const auto& supply : edge.supplies) {
            if (!relevant.count({helper, supply.position})) continue;
            Function* target = supply.literal;
            if (supply.forwarded) {
                auto found = parent.find(supply.forwarded->getArgNo());
                if (found != parent.end()) target = found->second;
            }
            if (target) known.emplace(supply.position, target);
        }
        if (known.empty()) return helper;
        auto key = std::make_pair(helper, known);
        auto previous = variants.find(key);
        if (previous != variants.end()) return previous->second;
        size_t cost = helper->getInstructionCount();
        if (counts[helper] >= 8 || variants.size() >= 64 || cost > 131072 - clonedInstructions)
            return helper;

        auto instance = std::make_unique<Variant>();
        instance->source = helper;
        instance->known = std::move(known);
        Function* clone = CloneFunction(helper, instance->values);
        clone->setLinkage(GlobalValue::InternalLinkage);
        std::string name = helper->getName().str() + ".callback";
        for (const auto& binding : instance->known) name += "." + binding.second->getName().str();
        clone->setName(name);
        variants.emplace(std::move(key), clone);
        ++counts[helper];
        clonedInstructions += cost;
        work.push_back(std::move(instance));
        return clone;
    };

    // Defer edits to the originals so each variant clones pristine generic IR.
    SmallVector<std::pair<CallInst*, Function*>> roots;
    for (auto* helper : originals) {
        for (const auto& edge : bodies[helper].edges) {
            auto* chosen = selectCallee(edge, {});
            if (chosen != edge.callee) roots.emplace_back(edge.call, chosen);
        }
    }
    for (size_t i = 0; i < work.size(); ++i) {
        Variant& instance = *work[i];
        const HelperBody& body = bodies[instance.source];
        for (const auto& edge : body.edges) {
            auto* call = cast<CallInst>(instance.values.lookup(edge.call));
            call->setCalledFunction(selectCallee(edge, instance.known));
        }
        for (auto [site, position] : body.dispatches) {
            auto target = instance.known.find(position);
            if (target != instance.known.end() && compatible(*site, *target->second)) {
                auto* call = cast<CallInst>(instance.values.lookup(site));
                promote(call, *target->second);
            }
        }
    }
    for (auto [call, target] : roots) call->setCalledFunction(target);
}
} // namespace eshkol::builder_specialize
