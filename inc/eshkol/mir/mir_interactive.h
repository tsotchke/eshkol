/*
 * mir_interactive.h — ADR-0067 Phase 5 Interactive Runtime Primitives:
 *   1. Versioned BindingId dispatch table (Interactive hot redefinition vs Sealed mode)
 *   2. Non-unwinding Conditions & Restarts (signal / handler-bind / restart-case / invoke-restart)
 *   3. Logical Activation Record stack capture for debuggers & quiescent snapshots
 *
 * Serves Noesis resident sessions, #lang cl Conditions & Restarts, and shared
 * LSP/SWANK/nREPL tooling. Zero LLVM dependencies.
 *
 * Copyright (C) tsotchke
 * SPDX-License-Identifier: MIT
 */

#ifndef ESHKOL_MIR_INTERACTIVE_H
#define ESHKOL_MIR_INTERACTIVE_H

#include <eshkol/mir/mir_abi.h>

#include <cstdint>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

namespace eshkol::mir {

using BindingId = uint32_t;
static constexpr BindingId kInvalidBindingId = 0u;

enum class BindingMode : uint8_t {
    Interactive = 0, /**< Hot-redefinable; bumps binding_epoch & invalidates specializations */
    Sealed = 1       /**< Closed-world immutable binding; refuses hot redefinition */
};

struct BindingCell {
    BindingId id{kInvalidBindingId};
    std::string name;
    BindingMode mode{BindingMode::Interactive};
    uint32_t version{1};
    eshkol_mir_val_t value{eshkol_mir_make_unit()};
    eshkol_mir_invoke_fn invoke_fn{nullptr};
};

class MirBindingTable {
public:
    BindingId define(const std::string& name,
                     eshkol_mir_val_t val,
                     BindingMode mode = BindingMode::Interactive,
                     eshkol_mir_invoke_fn fn = nullptr);

    bool redefine(BindingId id,
                  eshkol_mir_val_t new_val,
                  eshkol_mir_invoke_fn new_fn = nullptr,
                  std::string* err_out = nullptr);

    const BindingCell* get(BindingId id) const noexcept;
    BindingId lookup(const std::string& name) const noexcept;

    uint32_t epoch() const noexcept { return epoch_; }
    size_t size() const noexcept { return cells_.size(); }

private:
    std::vector<BindingCell> cells_;
    std::unordered_map<std::string, BindingId> name_to_id_;
    uint32_t epoch_{1};
};

/*
 * Non-unwinding Conditions & Restarts (ADR-0067 Section 4.3 / Common Lisp).
 * Handlers run in the dynamic extent of `signal` WITHOUT unwinding the stack,
 * and may inspect/invoke any active restart or decline to delegate outward.
 */
struct MirCondition {
    std::string type_name;
    std::string message;
    eshkol_mir_val_t payload{eshkol_mir_make_unit()};
};

struct MirRestart {
    std::string name;
    std::string description;
    std::function<eshkol_mir_val_t(eshkol_mir_val_t)> action;
};

struct MirSignalResult {
    bool handled{false};
    std::string invoked_restart;
    eshkol_mir_val_t value{eshkol_mir_make_unit()};
};

class MirConditionSystem {
public:
    using HandlerFn = std::function<bool(const MirCondition&, MirConditionSystem&, MirSignalResult&)>;

    void push_restart(MirRestart r);
    void pop_restart();

    void push_handler(const std::string& condition_type, HandlerFn fn);
    void pop_handler();

    const MirRestart* find_restart(const std::string& name) const noexcept;
    std::vector<std::string> active_restart_names() const;

    /* Invoke a named restart from inside a non-unwinding handler */
    bool invoke_restart(const std::string& name,
                        eshkol_mir_val_t arg,
                        MirSignalResult& out);

    /* Signal a condition without unwinding; searches handlers innermost-first */
    MirSignalResult signal(const MirCondition& cond);

private:
    struct HandlerEntry {
        std::string condition_type; /* "*" matches all condition types */
        HandlerFn fn;
    };
    std::vector<MirRestart> restarts_;
    std::vector<HandlerEntry> handlers_;
};

/* Logical Activation Record stack snapshot (ADR-0067 Section 4.3) */
struct MirFrameSnapshot {
    uint32_t function_id{0};
    uint32_t code_generation{0};
    uint32_t resume_pc{0};
    uint32_t handler_depth{0};
    uint32_t region_depth{0};
    bool no_gc{true};
    std::string function_name;
};

std::vector<MirFrameSnapshot> capture_logical_stack(const eshkol_mir_ctx_t* ctx);

}  // namespace eshkol::mir

#endif  // ESHKOL_MIR_INTERACTIVE_H
