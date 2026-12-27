/*
 * mir_interactive.cpp — ADR-0067 Phase 5 Interactive Runtime Primitives.
 *
 * Implements:
 *   - Versioned BindingId dispatch table (Interactive hot redefinition vs Sealed)
 *   - Non-unwinding Conditions & Restarts (`signal`, `find_restart`, `invoke_restart`)
 *   - Logical Activation Record stack capture (`capture_logical_stack`)
 *
 * Copyright (C) tsotchke
 * SPDX-License-Identifier: MIT
 */

#include <eshkol/mir/mir_interactive.h>

namespace eshkol::mir {

BindingId MirBindingTable::define(const std::string& name,
                                  eshkol_mir_val_t val,
                                  BindingMode mode,
                                  eshkol_mir_invoke_fn fn) {
    auto it = name_to_id_.find(name);
    if (it != name_to_id_.end()) {
        BindingId existing = it->second;
        std::string ignored;
        redefine(existing, val, fn, &ignored);
        return existing;
    }
    BindingId id = static_cast<BindingId>(cells_.size() + 1u);
    BindingCell cell;
    cell.id = id;
    cell.name = name;
    cell.mode = mode;
    cell.version = 1;
    cell.value = val;
    cell.invoke_fn = fn;
    cells_.push_back(std::move(cell));
    name_to_id_[name] = id;
    ++epoch_;
    return id;
}

bool MirBindingTable::redefine(BindingId id,
                               eshkol_mir_val_t new_val,
                               eshkol_mir_invoke_fn new_fn,
                               std::string* err_out) {
    if (id == kInvalidBindingId || id > cells_.size()) {
        if (err_out) *err_out = "invalid BindingId";
        return false;
    }
    BindingCell& cell = cells_[id - 1u];
    if (cell.mode == BindingMode::Sealed) {
        if (err_out) {
            *err_out = "cannot hot-redefine sealed binding '" + cell.name + "'";
        }
        return false;
    }
    cell.value = new_val;
    cell.invoke_fn = new_fn;
    ++cell.version;
    ++epoch_;
    return true;
}

const BindingCell* MirBindingTable::get(BindingId id) const noexcept {
    if (id == kInvalidBindingId || id > cells_.size()) return nullptr;
    return &cells_[id - 1u];
}

BindingId MirBindingTable::lookup(const std::string& name) const noexcept {
    auto it = name_to_id_.find(name);
    return it == name_to_id_.end() ? kInvalidBindingId : it->second;
}

void MirConditionSystem::push_restart(MirRestart r) {
    restarts_.push_back(std::move(r));
}

void MirConditionSystem::pop_restart() {
    if (!restarts_.empty()) restarts_.pop_back();
}

void MirConditionSystem::push_handler(const std::string& condition_type, HandlerFn fn) {
    handlers_.push_back(HandlerEntry{condition_type, std::move(fn)});
}

void MirConditionSystem::pop_handler() {
    if (!handlers_.empty()) handlers_.pop_back();
}

const MirRestart* MirConditionSystem::find_restart(const std::string& name) const noexcept {
    for (auto it = restarts_.rbegin(); it != restarts_.rend(); ++it) {
        if (it->name == name) return &(*it);
    }
    return nullptr;
}

std::vector<std::string> MirConditionSystem::active_restart_names() const {
    std::vector<std::string> out;
    out.reserve(restarts_.size());
    for (auto it = restarts_.rbegin(); it != restarts_.rend(); ++it) {
        out.push_back(it->name);
    }
    return out;
}

bool MirConditionSystem::invoke_restart(const std::string& name,
                                        eshkol_mir_val_t arg,
                                        MirSignalResult& out) {
    const MirRestart* r = find_restart(name);
    if (!r || !r->action) return false;
    out.handled = true;
    out.invoked_restart = r->name;
    out.value = r->action(arg);
    return true;
}

MirSignalResult MirConditionSystem::signal(const MirCondition& cond) {
    MirSignalResult res;
    /* Search handlers innermost-first WITHOUT unwinding the stack */
    for (size_t i = handlers_.size(); i > 0; --i) {
        const HandlerEntry& h = handlers_[i - 1u];
        if (h.condition_type == "*" || h.condition_type == cond.type_name) {
            if (h.fn && h.fn(cond, *this, res) && res.handled) {
                return res;
            }
        }
    }
    return res;
}

std::vector<MirFrameSnapshot> capture_logical_stack(const eshkol_mir_ctx_t* ctx) {
    std::vector<MirFrameSnapshot> frames;
    if (!ctx) return frames;
    const eshkol_mir_frame_t* cur = ctx->top_frame;
    while (cur) {
        MirFrameSnapshot snap;
        snap.function_id = cur->function_id;
        snap.code_generation = cur->code_generation;
        snap.resume_pc = cur->resume_pc;
        snap.handler_depth = cur->handler_depth;
        snap.region_depth = cur->region_depth;
        snap.no_gc = (cur->no_gc != 0);
        snap.function_name = cur->function_name ? cur->function_name : "<anonymous>";
        frames.push_back(std::move(snap));
        cur = cur->parent;
    }
    return frames;
}

}  // namespace eshkol::mir
