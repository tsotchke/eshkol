/*
 * Copyright (C) tsotchke
 *
 * SPDX-License-Identifier: MIT
 *
 * Eshkol Resource Limits Implementation
 *
 * Provides memory tracking, stack depth monitoring, execution timeout,
 * and configurable limits for production deployments.
 */

#include <eshkol/core/resource_limits.h>
#include <eshkol/core/runtime.h>
#include <eshkol/logger.h>
#include <eshkol/core/coroutine.h>

#include <atomic>
#include <mutex>
#include <chrono>
#include <cerrno>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <limits>
#include <thread>

namespace {

// ============================================================================
// Global State
// ============================================================================

/** Build an @ref eshkol_resource_limits_t populated with the compiled-in
 *  ESHKOL_DEFAULT_* constants (heap, timeout, stack, tensor, string caps),
 *  with hard-limit enforcement and warnings enabled. */
eshkol_resource_limits_t make_default_limits() {
    eshkol_resource_limits_t limits{};
    limits.max_heap_bytes = ESHKOL_DEFAULT_MAX_HEAP_BYTES;
    limits.heap_soft_limit_bytes =
        (ESHKOL_DEFAULT_MAX_HEAP_BYTES * ESHKOL_HEAP_SOFT_LIMIT_PERCENT) / 100;
    limits.max_execution_time_ms = ESHKOL_DEFAULT_TIMEOUT_MS;
    limits.max_stack_depth = ESHKOL_DEFAULT_MAX_STACK_DEPTH;
    limits.max_tensor_elements = ESHKOL_DEFAULT_MAX_TENSOR_ELEMENTS;
    limits.max_string_length = ESHKOL_DEFAULT_MAX_STRING_LENGTH;
    limits.max_vm_instructions = ESHKOL_DEFAULT_MAX_VM_INSTRUCTIONS;
    limits.enforce_hard_limits = true;
    limits.enable_warnings = true;
    // No ceiling is active until something asks for one. See the header.
    limits.active_limits = 0;
    return limits;
}

// Active resource limits
eshkol_resource_limits_t g_limits = make_default_limits();
std::mutex g_limits_mutex;

// Memory tracking
std::atomic<size_t> g_heap_usage{0};
std::atomic<size_t> g_peak_heap_usage{0};
std::atomic<bool> g_soft_limit_warned{false};

// Stack tracking (thread-local)
thread_local size_t t_stack_depth = 0;

// Timer state
std::atomic<bool> g_timer_active{false};
std::chrono::steady_clock::time_point g_timer_start;
std::atomic<uint64_t> g_timer_timeout_ms{0};
std::atomic<uint64_t> g_timer_generation{0};

// Last error
std::atomic<eshkol_limit_error_t> g_last_error{ESHKOL_LIMIT_OK};

// ============================================================================
// Helper Functions
// ============================================================================

/** Advance @p cursor past any leading whitespace characters.
 *  @return Pointer to the first non-space character, or to the terminating
 *          NUL; null if @p cursor is null. */
const char* skip_space(const char* cursor) {
    while (cursor && *cursor &&
           std::isspace(static_cast<unsigned char>(*cursor))) {
        ++cursor;
    }
    return cursor;
}

// Parse size with optional K/M/G suffix. Invalid values keep the caller's
// fallback so malformed hosted env vars cannot silently disable limits.
// The actual parsing lives in the public eshkol_parse_size() below, shared
// by every reader of an ESHKOL_* size variable.
size_t parse_size_or_default(const char* str, size_t fallback) {
    size_t out = 0;
    return eshkol_parse_size(str, &out) ? out : fallback;
}

/* SW-165: a malformed size in the environment is a configuration error, and
 * falling back to the default in SILENCE meant `ESHKOL_MAX_HEAP=512MBB` ran
 * with the default ceiling and said nothing — the operator believes a bound is
 * in force that is not. Say so, naming the variable, the value and the accepted
 * grammar, then fall back.
 *
 * Reporting rather than refusing is deliberate. It is what ESHKOL_STACK_SIZE
 * already does (runtime_stack_hosted.cpp), and the three non-size limit
 * variables in this family fall back on a bad value too; making four of the
 * seven fatal would leave the family answering the same mistake three different
 * ways. The operator's actual need — knowing the bound they set is not in
 * force — is met by the diagnostic. */
static size_t parse_size_or_report(const char* var, const char* str,
                                   size_t fallback) {
    size_t out = 0;
    if (eshkol_parse_size(str, &out)) return out;
    fflush(stdout);
    fprintf(stderr,
            "eshkol: %s=\"%s\" is not a valid size and was ignored; "
            "using the default.\n"
            "  Expected a byte count with an optional K/M/G (or KiB/MiB/GiB) "
            "suffix, e.g. %s=512M.\n",
            var, str, var);
    fflush(stderr);
    return fallback;
}

/** Parse @p str as an unsigned 64-bit decimal integer.
 *  @param str Candidate string (may be null).
 *  @param fallback Value returned if @p str is null, empty, negative,
 *         out of range, or has trailing non-space characters.
 *  @return Parsed value, or @p fallback on any parse failure. */
uint64_t parse_u64_or_default(const char* str, uint64_t fallback) {
    if (!str) return fallback;

    const char* start = skip_space(str);
    if (!*start || *start == '-') return fallback;

    errno = 0;
    char* end = nullptr;
    unsigned long long value = strtoull(start, &end, 10);
    if (end == start || errno == ERANGE) {
        return fallback;
    }

    end = const_cast<char*>(skip_space(end));
    if (*end) {
        return fallback;
    }

    return static_cast<uint64_t>(value);
}

/** Parse @p str as a boolean flag, accepting "true"/"TRUE"/"1"/"yes"/"YES"
 *  and "false"/"FALSE"/"0"/"no"/"NO" (case as shown); any other value,
 *  including null, yields @p fallback. */
bool parse_bool_or_default(const char* str, bool fallback) {
    if (!str) return fallback;
    if (strcmp(str, "true") == 0 ||
        strcmp(str, "TRUE") == 0 ||
        strcmp(str, "1") == 0 ||
        strcmp(str, "yes") == 0 ||
        strcmp(str, "YES") == 0) {
        return true;
    }
    if (strcmp(str, "false") == 0 ||
        strcmp(str, "FALSE") == 0 ||
        strcmp(str, "0") == 0 ||
        strcmp(str, "no") == 0 ||
        strcmp(str, "NO") == 0) {
        return false;
    }
    return fallback;
}

// Update peak usage
void update_peak(size_t current) {
    size_t peak = g_peak_heap_usage.load(std::memory_order_relaxed);
    while (current > peak) {
        if (g_peak_heap_usage.compare_exchange_weak(peak, current,
                                                     std::memory_order_relaxed)) {
            break;
        }
    }
}

} // anonymous namespace

// ============================================================================
// C API Implementation
// ============================================================================

extern "C" {

// ----------------------------------------------------------------------------
// Initialization
// ----------------------------------------------------------------------------

/** Return the compiled-in default resource limits. */
eshkol_resource_limits_t eshkol_get_default_limits(void) {
    return make_default_limits();
}

/** @brief Build resource limits from defaults, overridden by environment
 *  variables where present.
 *
 * Reads ESHKOL_MAX_HEAP, ESHKOL_TIMEOUT_MS, ESHKOL_MAX_STACK,
 * ESHKOL_MAX_TENSOR_ELEMS, ESHKOL_MAX_STRING_LEN, ESHKOL_ENFORCE_LIMITS,
 * and ESHKOL_LIMIT_WARNINGS, applies the parsed values on top of
 * eshkol_get_default_limits(), installs the result as the active limits
 * via eshkol_set_limits(), and returns it.
 * @return The resulting active resource limits. */
eshkol_resource_limits_t eshkol_init_limits_from_env(void) {
    eshkol_resource_limits_t limits = eshkol_get_default_limits();

    // ESHKOL_MAX_HEAP
    const char* max_heap = std::getenv("ESHKOL_MAX_HEAP");
    if (max_heap) {
        limits.max_heap_bytes = parse_size_or_report("ESHKOL_MAX_HEAP", max_heap, limits.max_heap_bytes);
        limits.heap_soft_limit_bytes = (limits.max_heap_bytes * ESHKOL_HEAP_SOFT_LIMIT_PERCENT) / 100;
        limits.active_limits |= ESHKOL_LIMIT_ACTIVE_HEAP;
        eshkol_debug("Max heap from env: %zu bytes", limits.max_heap_bytes);
    }

    // ESHKOL_TIMEOUT_MS
    const char* timeout = std::getenv("ESHKOL_TIMEOUT_MS");
    if (timeout) {
        limits.max_execution_time_ms = parse_u64_or_default(timeout, limits.max_execution_time_ms);
        limits.active_limits |= ESHKOL_LIMIT_ACTIVE_TIMEOUT;
        eshkol_debug("Timeout from env: %llu ms", (unsigned long long)limits.max_execution_time_ms);
    }

    // ESHKOL_MAX_STACK
    const char* max_stack = std::getenv("ESHKOL_MAX_STACK");
    if (max_stack) {
        limits.max_stack_depth = parse_size_or_report("ESHKOL_MAX_STACK", max_stack, limits.max_stack_depth);
        limits.active_limits |= ESHKOL_LIMIT_ACTIVE_STACK;
        eshkol_debug("Max stack from env: %zu", limits.max_stack_depth);
    }

    // ESHKOL_MAX_TENSOR_ELEMS
    const char* max_tensor = std::getenv("ESHKOL_MAX_TENSOR_ELEMS");
    if (max_tensor) {
        limits.max_tensor_elements = parse_size_or_report("ESHKOL_MAX_TENSOR_ELEMS", max_tensor, limits.max_tensor_elements);
        limits.active_limits |= ESHKOL_LIMIT_ACTIVE_TENSOR;
        eshkol_debug("Max tensor elements from env: %zu", limits.max_tensor_elements);
    }

    // ESHKOL_MAX_STRING_LEN
    const char* max_string = std::getenv("ESHKOL_MAX_STRING_LEN");
    if (max_string) {
        limits.max_string_length = parse_size_or_report("ESHKOL_MAX_STRING_LEN", max_string, limits.max_string_length);
        limits.active_limits |= ESHKOL_LIMIT_ACTIVE_STRING;
        eshkol_debug("Max string length from env: %zu", limits.max_string_length);
    }

    // ESHKOL_VM_MAX_INSN. Parsed here with its six siblings so the bytecode VM
    // — a freestanding-safe source family that may not call getenv() — receives
    // it through eshkol_get_limits() like every other ceiling it obeys.
    const char* max_vm_insn = std::getenv("ESHKOL_VM_MAX_INSN");
    if (max_vm_insn) {
        limits.max_vm_instructions =
            parse_u64_or_default(max_vm_insn, limits.max_vm_instructions);
        limits.active_limits |= ESHKOL_LIMIT_ACTIVE_VM_INSN;
        eshkol_debug("Max VM instructions from env: %llu",
                     (unsigned long long)limits.max_vm_instructions);
    }

    // ESHKOL_ENFORCE_LIMITS
    const char* enforce = std::getenv("ESHKOL_ENFORCE_LIMITS");
    if (enforce) {
        limits.enforce_hard_limits = parse_bool_or_default(enforce, limits.enforce_hard_limits);
        eshkol_debug("Enforce limits from env: %s", limits.enforce_hard_limits ? "true" : "false");
    }

    // ESHKOL_LIMIT_WARNINGS
    const char* warnings = std::getenv("ESHKOL_LIMIT_WARNINGS");
    if (warnings) {
        limits.enable_warnings = parse_bool_or_default(warnings, limits.enable_warnings);
        eshkol_debug("Limit warnings from env: %s", limits.enable_warnings ? "true" : "false");
    }

    eshkol_set_limits(&limits);
    return limits;
}

/** @brief Install @p limits as the active global resource limits.
 *
 * Ignored if @p limits is null. Derives heap_soft_limit_bytes from
 * max_heap_bytes when the caller left it at zero, resets the
 * soft-limit-warned flag, and logs the new configuration.
 * @param limits New limits to copy into the global state. */
void eshkol_set_limits(const eshkol_resource_limits_t* limits) {
    if (!limits) return;

    std::lock_guard<std::mutex> lock(g_limits_mutex);
    g_limits = *limits;
    if (g_limits.max_heap_bytes > 0 && g_limits.heap_soft_limit_bytes == 0) {
        g_limits.heap_soft_limit_bytes =
            (g_limits.max_heap_bytes * ESHKOL_HEAP_SOFT_LIMIT_PERCENT) / 100;
    }
    g_soft_limit_warned.store(false, std::memory_order_relaxed);

    /* SW-165: bytes, not integer MB — a sub-megabyte ceiling reported as
     * "0MB" is a diagnostic that hides the very value it is reporting. */
    eshkol_info("Resource limits configured: heap=%zu bytes, timeout=%llums, stack=%zu",
                g_limits.max_heap_bytes,
                (unsigned long long)g_limits.max_execution_time_ms,
                g_limits.max_stack_depth);
}

/** Whether a given ceiling was asked for and should be enforced. */
bool eshkol_limit_is_active(uint32_t which) {
    return (g_limits.active_limits & which) != 0;
}

/** Return a pointer to the currently active resource limits. */
const eshkol_resource_limits_t* eshkol_get_limits(void) {
    return &g_limits;
}

/** Parse a byte-size string with an optional K/M/G (or KiB/MiB/GiB) suffix.
 *  See the declaration in resource_limits.h for the accepted grammar. This
 *  is the one parser shared by every `ESHKOL_*` size environment variable,
 *  including ESHKOL_STACK_SIZE (read outside this file, in
 *  runtime_stack_hosted.cpp). */
bool eshkol_parse_size(const char* str, size_t* out_bytes) {
    if (!str || !out_bytes) return false;

    const char* start = skip_space(str);
    if (!*start) return false;

    errno = 0;
    char* end = nullptr;
    double value = strtod(start, &end);
    if (end == start || errno == ERANGE || !std::isfinite(value) || value < 0.0) {
        return false;
    }

    end = const_cast<char*>(skip_space(end));

    double multiplier = 1.0;
    if (*end) {
        switch (*end) {
            case 'K': case 'k':
                multiplier = 1024.0;
                break;
            case 'M': case 'm':
                multiplier = 1024.0 * 1024.0;
                break;
            case 'G': case 'g':
                multiplier = 1024.0 * 1024.0 * 1024.0;
                break;
            default:
                return false;
        }
        ++end;
        // Binary-unit spelling: "KiB"/"MiB"/"GiB" (the 'i' is optional and
        // does not change the multiplier — it is already the binary one).
        if (*end == 'i' || *end == 'I') {
            ++end;
        }
        if (*end == 'B' || *end == 'b') {
            ++end;
        }
        end = const_cast<char*>(skip_space(end));
    }

    if (*end) {
        // Trailing garbage after the number (and optional suffix).
        return false;
    }

    const double bytes = value * multiplier;
    if (!std::isfinite(bytes) ||
        bytes > static_cast<double>(std::numeric_limits<size_t>::max())) {
        return false;
    }

    *out_bytes = static_cast<size_t>(bytes);
    return true;
}

// ----------------------------------------------------------------------------
// Memory Tracking
// ----------------------------------------------------------------------------

/** @brief Record a heap allocation of @p bytes against the tracked usage.
 *
 * SW-165: this function ACCOUNTS. It does not diagnose and it does not stop
 * the process.
 *
 * It used to do both, and could do neither correctly. It is called for every
 * arena block, so its diagnostic repeated for as long as the run continued —
 * and it printed on the DEFAULT ceiling, which no user asked for. The
 * interrupt it requested named ESHKOL_SHUTDOWN_MEMORY, but the only reader of
 * that flag (eshkol_limit_poll_interrupt) acts on ESHKOL_SHUTDOWN_TIMEOUT and
 * returns for every other reason, so nothing ever acted on it: the process
 * printed the breach millions of times and then exited 0. A ceiling that is
 * loud but does not bind is worse than either a silent one or an enforced
 * one, because it trains a reader to ignore it.
 *
 * Enforcement now lives at the ONE site that can carry it out —
 * create_arena_block() in runtime_arena_core.cpp, the single place the arena
 * asks the OS for memory — which calls eshkol_limit_enforce() to report the
 * breach once, in bytes, and exit with a nonzero status. This function's job
 * is to keep the counter and the last-error code accurate for that decision
 * and for diagnostics.
 *
 * The direct API checks every numeric ceiling. Arenas pass a breach flag so
 * the caller can separately decide how to report a requested limit. A block
 * which the arena will still hand out in advisory mode must stay charged
 * until its matching release. Never commit an unrepresentable reservation.
 *
 * @param bytes Number of bytes being allocated (0 is a no-op success).
 * @return true if this call charged the full reservation. */
static bool track_heap_charge(size_t bytes, bool* arena_breach) {
    if (arena_breach) *arena_breach = false;
    if (bytes == 0) return true;

    const bool active = (g_limits.active_limits & ESHKOL_LIMIT_ACTIVE_HEAP) != 0;
    const bool check_ceiling = !arena_breach || active;
    bool exceeded = false;
    size_t previous = g_heap_usage.load(std::memory_order_relaxed);
    size_t current = 0;

    for (;;) {
        if (bytes > SIZE_MAX - previous) {
            if (arena_breach) *arena_breach = active;
            g_last_error.store(ESHKOL_LIMIT_HEAP_HARD, std::memory_order_relaxed);
            return false;
        }

        current = previous + bytes;
        exceeded = check_ceiling && g_limits.max_heap_bytes > 0 &&
                   current > g_limits.max_heap_bytes;
        if (exceeded && (!arena_breach || g_limits.enforce_hard_limits)) {
            if (arena_breach) *arena_breach = true;
            g_last_error.store(ESHKOL_LIMIT_HEAP_HARD, std::memory_order_relaxed);
            return false;
        }

        if (g_heap_usage.compare_exchange_weak(previous, current,
                                               std::memory_order_relaxed)) {
            break;
        }
    }

    update_peak(current);
    if (exceeded) {
        // Only a committed advisory charge reaches this point. The arena
        // will report the breach once for this charge, with its own context.
        *arena_breach = true;
        return true;
    }

    // Check soft limit. SW-165: only a run that ASKED for a heap ceiling gets
    // this warning. The default ceiling is an accounting reference, not a
    // budget the user chose, and warning about it told a legitimate large
    // computation it was doing something wrong. Reported in bytes: integer MB
    // division rendered every sub-megabyte ceiling as "0MB".
    if (g_limits.enable_warnings &&
        (g_limits.active_limits & ESHKOL_LIMIT_ACTIVE_HEAP) != 0 &&
        g_limits.max_heap_bytes > 0 &&
        current >= g_limits.heap_soft_limit_bytes &&
        !g_soft_limit_warned.exchange(true, std::memory_order_relaxed)) {
        eshkol_warn("Heap usage at %zu%% of the ESHKOL_MAX_HEAP ceiling "
                    "(%zu of %zu bytes)",
                    (current * 100) / g_limits.max_heap_bytes,
                    current, g_limits.max_heap_bytes);
        g_last_error.store(ESHKOL_LIMIT_HEAP_SOFT, std::memory_order_relaxed);
    }

    return true;
}

bool eshkol_track_allocation(size_t bytes) {
    return track_heap_charge(bytes, nullptr);
}

// Internal arena interface. A true return requires a matching release.
bool eshkol_track_arena_allocation(size_t bytes, bool* breach) {
    return track_heap_charge(bytes, breach);
}

/** @brief Record a heap deallocation of @p bytes, decrementing tracked usage.
 *
 * Clamps at zero rather than underflowing if @p bytes exceeds the
 * currently tracked usage. @param bytes Number of bytes being freed. */
void eshkol_track_deallocation(size_t bytes) {
    if (bytes == 0) return;

    size_t current = g_heap_usage.load(std::memory_order_relaxed);
    for (;;) {
        size_t next = (bytes >= current) ? 0 : (current - bytes);
        if (g_heap_usage.compare_exchange_weak(current, next,
                                               std::memory_order_relaxed)) {
            return;
        }
    }
}

/** Return the current tracked heap usage in bytes. */
size_t eshkol_get_heap_usage(void) {
    return g_heap_usage.load(std::memory_order_relaxed);
}

/** Return the highest tracked heap usage observed in bytes. */
size_t eshkol_get_peak_heap_usage(void) {
    return g_peak_heap_usage.load(std::memory_order_relaxed);
}

/** @brief Check whether heap usage is at or above 90% of max_heap_bytes.
 *  @return false if no heap limit is configured (max_heap_bytes == 0),
 *          otherwise whether current usage has crossed the 90% threshold. */
bool eshkol_is_near_memory_limit(void) {
    size_t current = g_heap_usage.load(std::memory_order_relaxed);
    if (g_limits.max_heap_bytes == 0) {
        return false;
    }
    size_t threshold = (g_limits.max_heap_bytes * 90) / 100;  // 90% of limit
    return current >= threshold;
}

// ----------------------------------------------------------------------------
// Stack Tracking
// ----------------------------------------------------------------------------

/** @brief Increment the thread-local recursion-depth counter and check it
 *  against max_stack_depth.
 *
 * On exceeding the limit, records ESHKOL_LIMIT_STACK_OVERFLOW, logs an
 * error if hard limits are enforced, and rolls back the increment.
 * @return true if the push is within the stack depth limit, false if it
 *         would exceed it (in which case the depth is not incremented). */
bool eshkol_stack_push(void) {
    t_stack_depth++;

    if (t_stack_depth > g_limits.max_stack_depth) {
        g_last_error.store(ESHKOL_LIMIT_STACK_OVERFLOW, std::memory_order_relaxed);

        if (g_limits.enforce_hard_limits) {
            eshkol_error("Stack overflow: depth %zu > limit %zu",
                         t_stack_depth, g_limits.max_stack_depth);
        }
        t_stack_depth--;
        return false;
    }

    return true;
}

/** Decrement the thread-local recursion-depth counter, if non-zero. */
void eshkol_stack_pop(void) {
    if (t_stack_depth > 0) {
        t_stack_depth--;
    }
}

/** Return the current thread's tracked recursion depth. */
size_t eshkol_get_stack_depth(void) {
    return t_stack_depth;
}

/* The recursion depth counts frames on the running stack, so each coroutine
 * (one stack each) keeps its own count (inc/eshkol/core/coroutine.h). */
extern "C" void eshkol_resource_limits_context_save(eshkol_exec_context_t* ctx) {
    ctx->limit_stack_depth = (uint64_t)t_stack_depth;
}

extern "C" void eshkol_resource_limits_context_load(const eshkol_exec_context_t* ctx) {
    t_stack_depth = (size_t)ctx->limit_stack_depth;
}

// ----------------------------------------------------------------------------
// Timeout Watchdog
// ----------------------------------------------------------------------------

/** @brief Start (or restart) the execution timeout watchdog.
 *
 * Bumps the timer generation, records the start time and effective
 * timeout (using @p timeout_ms if non-zero, else max_execution_time_ms),
 * and marks the timer active. If hard-limit enforcement is on and the
 * effective timeout is non-zero, spawns a detached watchdog thread that
 * sleeps for the timeout and then, if the timer generation is unchanged
 * and still active, records ESHKOL_LIMIT_TIMEOUT and requests a runtime
 * interrupt (ESHKOL_SHUTDOWN_TIMEOUT). The generation counter lets a
 * subsequent eshkol_start_timer()/eshkol_stop_timer() call invalidate a
 * stale watchdog thread.
 * @param timeout_ms Timeout in milliseconds, or 0 to use the configured
 *        default (max_execution_time_ms). */
void eshkol_start_timer(uint64_t timeout_ms) {
    const uint64_t generation =
        g_timer_generation.fetch_add(1, std::memory_order_acq_rel) + 1;
    const uint64_t effective_timeout =
        timeout_ms > 0 ? timeout_ms : g_limits.max_execution_time_ms;

    g_timer_start = std::chrono::steady_clock::now();
    g_timer_timeout_ms.store(effective_timeout, std::memory_order_release);
    g_timer_active.store(true, std::memory_order_release);
    eshkol_debug("Execution timer started: %llu ms",
                 (unsigned long long)g_timer_timeout_ms.load());

    if (effective_timeout > 0 && g_limits.enforce_hard_limits) {
        std::thread([generation, effective_timeout]() {
            std::this_thread::sleep_for(
                std::chrono::milliseconds(effective_timeout));

            if (g_timer_generation.load(std::memory_order_acquire) != generation ||
                !g_timer_active.load(std::memory_order_acquire)) {
                return;
            }

            g_last_error.store(ESHKOL_LIMIT_TIMEOUT, std::memory_order_relaxed);
            g_timer_active.store(false, std::memory_order_release);
            eshkol_error("Execution timeout: %llums limit exceeded",
                         (unsigned long long)effective_timeout);
            eshkol_runtime_request_interrupt(ESHKOL_SHUTDOWN_TIMEOUT);
        }).detach();
    }
}

/** Deactivate the execution timeout watchdog and bump its generation so
 *  any in-flight watchdog thread becomes a no-op when it wakes. */
void eshkol_stop_timer(void) {
    g_timer_active.store(false, std::memory_order_release);
    g_timer_generation.fetch_add(1, std::memory_order_acq_rel);
    eshkol_debug("Execution timer stopped");
}

/** @brief Poll whether the active execution timer has expired.
 *
 * Returns false if no timer is active or no timeout is configured.
 * Otherwise compares elapsed time since eshkol_start_timer() against the
 * configured timeout; on expiry records ESHKOL_LIMIT_TIMEOUT and, if hard
 * limits are enforced, deactivates the timer and requests a runtime
 * interrupt (ESHKOL_SHUTDOWN_TIMEOUT).
 * @return true if the timeout has been reached. */
bool eshkol_is_timed_out(void) {
    if (!g_timer_active.load(std::memory_order_acquire)) {
        return false;
    }

    uint64_t timeout = g_timer_timeout_ms.load(std::memory_order_acquire);
    if (timeout == 0) {
        return false;  // No timeout set
    }

    auto now = std::chrono::steady_clock::now();
    auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(now - g_timer_start).count();

    if (static_cast<uint64_t>(elapsed) >= timeout) {
        g_last_error.store(ESHKOL_LIMIT_TIMEOUT, std::memory_order_relaxed);

        if (g_limits.enforce_hard_limits) {
            eshkol_error("Execution timeout: %lld ms >= %llu ms limit",
                         (long long)elapsed, (unsigned long long)timeout);
            g_timer_active.store(false, std::memory_order_release);
            eshkol_runtime_request_interrupt(ESHKOL_SHUTDOWN_TIMEOUT);
        }
        return true;
    }

    return false;
}

/** @brief Compute time remaining before the active timer expires.
 *  @return 0 if the timer is inactive or has already expired; UINT64_MAX
 *          if the timer is active but has no configured timeout;
 *          otherwise the remaining milliseconds. */
uint64_t eshkol_get_remaining_time_ms(void) {
    if (!g_timer_active.load(std::memory_order_acquire)) {
        return 0;
    }

    uint64_t timeout = g_timer_timeout_ms.load(std::memory_order_acquire);
    if (timeout == 0) {
        return UINT64_MAX;  // No timeout = unlimited
    }

    auto now = std::chrono::steady_clock::now();
    auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(now - g_timer_start).count();

    if (static_cast<uint64_t>(elapsed) >= timeout) {
        return 0;
    }

    return timeout - static_cast<uint64_t>(elapsed);
}

// ----------------------------------------------------------------------------
// Validation Functions
// ----------------------------------------------------------------------------

/** @brief Validate a tensor's element count against max_tensor_elements.
 *
 * Records ESHKOL_LIMIT_TENSOR_SIZE and logs an error (if hard limits are
 * enforced) when @p num_elements exceeds the configured limit.
 * @return true if within limits, false otherwise. */
bool eshkol_check_tensor_size(size_t num_elements) {
    if (num_elements <= g_limits.max_tensor_elements) {
        return true;
    }

    g_last_error.store(ESHKOL_LIMIT_TENSOR_SIZE, std::memory_order_relaxed);

    if (g_limits.enforce_hard_limits) {
        eshkol_error("Tensor size limit exceeded: %zu > %zu elements",
                     num_elements, g_limits.max_tensor_elements);
    }

    return false;
}

/** @brief Validate a string's byte length against max_string_length.
 *
 * Records ESHKOL_LIMIT_STRING_LENGTH and logs an error (if hard limits are
 * enforced) when @p length exceeds the configured limit.
 * @return true if within limits, false otherwise. */
bool eshkol_check_string_length(size_t length) {
    if (length <= g_limits.max_string_length) {
        return true;
    }

    g_last_error.store(ESHKOL_LIMIT_STRING_LENGTH, std::memory_order_relaxed);

    if (g_limits.enforce_hard_limits) {
        eshkol_error("String length limit exceeded: %zu > %zu bytes",
                     length, g_limits.max_string_length);
    }

    return false;
}

// ----------------------------------------------------------------------------
// Error Reporting
// ----------------------------------------------------------------------------

/** Return the most recently recorded resource-limit error code. */
eshkol_limit_error_t eshkol_get_last_limit_error(void) {
    return g_last_error.load(std::memory_order_relaxed);
}

/** Return a human-readable description for a resource-limit error code. */
const char* eshkol_limit_error_message(eshkol_limit_error_t error) {
    switch (error) {
        case ESHKOL_LIMIT_OK:
            return "No error";
        case ESHKOL_LIMIT_HEAP_SOFT:
            return "Heap soft limit reached (warning)";
        case ESHKOL_LIMIT_HEAP_HARD:
            return "Heap hard limit exceeded";
        case ESHKOL_LIMIT_TIMEOUT:
            return "Execution timeout exceeded";
        case ESHKOL_LIMIT_STACK_OVERFLOW:
            return "Stack overflow (recursion too deep)";
        case ESHKOL_LIMIT_TENSOR_SIZE:
            return "Tensor size limit exceeded";
        case ESHKOL_LIMIT_STRING_LENGTH:
            return "String length limit exceeded";
        default:
            return "Unknown limit error";
    }
}

// ----------------------------------------------------------------------------
// Enforcement
// ----------------------------------------------------------------------------

/** Map a limit condition to its documented process exit status. */
int eshkol_limit_exit_code(eshkol_limit_error_t error) {
    switch (error) {
        case ESHKOL_LIMIT_HEAP_HARD:      return ESHKOL_EXIT_LIMIT_HEAP;
        case ESHKOL_LIMIT_STACK_OVERFLOW: return ESHKOL_EXIT_LIMIT_STACK;
        case ESHKOL_LIMIT_TENSOR_SIZE:    return ESHKOL_EXIT_LIMIT_TENSOR;
        case ESHKOL_LIMIT_STRING_LENGTH:  return ESHKOL_EXIT_LIMIT_STRING;
        case ESHKOL_LIMIT_TIMEOUT:        return ESHKOL_EXIT_LIMIT_TIMEOUT;
        case ESHKOL_LIMIT_OK:
        case ESHKOL_LIMIT_HEAP_SOFT:
        default:                          return ESHKOL_EXIT_LIMIT_HEAP;
    }
}

/** The environment variable that configures each limit, for the diagnostic. */
static const char* limit_env_var(eshkol_limit_error_t error) {
    switch (error) {
        case ESHKOL_LIMIT_OK:
            return "ESHKOL_ENFORCE_LIMITS";
        case ESHKOL_LIMIT_HEAP_HARD:
        case ESHKOL_LIMIT_HEAP_SOFT:      return "ESHKOL_MAX_HEAP";
        case ESHKOL_LIMIT_STACK_OVERFLOW: return "ESHKOL_MAX_STACK";
        case ESHKOL_LIMIT_TENSOR_SIZE:    return "ESHKOL_MAX_TENSOR_ELEMS";
        case ESHKOL_LIMIT_STRING_LENGTH:  return "ESHKOL_MAX_STRING_LEN";
        case ESHKOL_LIMIT_TIMEOUT:        return "ESHKOL_TIMEOUT_MS";
        default:                          return "ESHKOL_ENFORCE_LIMITS";
    }
}

/** The configured ceiling for each limit, rendered for the diagnostic. */
static void format_u64_with_suffix(uint64_t value, const char* suffix,
                                   char* out, size_t out_size) {
    if (!out || out_size == 0) return;
    char digits[24];
    size_t n = 0;
    do {
        digits[n++] = static_cast<char>('0' + (value % 10u));
        value /= 10u;
    } while (value != 0u && n < sizeof(digits));
    size_t pos = 0;
    while (n > 0 && pos + 1 < out_size) {
        out[pos++] = digits[--n];
    }
    if (suffix) {
        while (*suffix && pos + 1 < out_size) {
            out[pos++] = *suffix++;
        }
    }
    out[pos] = '\0';
}

static void format_literal(const char* text, char* out, size_t out_size) {
    if (!out || out_size == 0) return;
    size_t pos = 0;
    if (text) {
        while (*text && pos + 1 < out_size) {
            out[pos++] = *text++;
        }
    }
    out[pos] = '\0';
}

static const char* format_limit_ceiling(eshkol_limit_error_t error, char (&out)[64]) {
    switch (error) {
        case ESHKOL_LIMIT_OK:
            format_literal("n/a", out, sizeof(out));
            break;
        case ESHKOL_LIMIT_HEAP_HARD:
        case ESHKOL_LIMIT_HEAP_SOFT:
            format_u64_with_suffix(static_cast<uint64_t>(g_limits.max_heap_bytes),
                                   " bytes", out, sizeof(out));
            break;
        case ESHKOL_LIMIT_STACK_OVERFLOW:
            format_u64_with_suffix(static_cast<uint64_t>(g_limits.max_stack_depth),
                                   " frames", out, sizeof(out));
            break;
        case ESHKOL_LIMIT_TENSOR_SIZE:
            format_u64_with_suffix(static_cast<uint64_t>(g_limits.max_tensor_elements),
                                   " elements", out, sizeof(out));
            break;
        case ESHKOL_LIMIT_STRING_LENGTH:
            format_u64_with_suffix(static_cast<uint64_t>(g_limits.max_string_length),
                                   " bytes", out, sizeof(out));
            break;
        case ESHKOL_LIMIT_TIMEOUT: {
            // Write from the end so the decimal digits need no reversal or copy.
            // A uint64_t has at most digits10 + 1 decimal digits.
            static_assert(sizeof(out) >= std::numeric_limits<uint64_t>::digits10 + 1 + sizeof("ms"));
            char* digit = out + sizeof(out);
            *--digit = '\0';
            *--digit = 's';
            *--digit = 'm';
            uint64_t remaining = g_limits.max_execution_time_ms;
            do {
                *--digit = static_cast<char>('0' + remaining % 10);
                remaining /= 10;
            } while (remaining);
            return digit;
        }
        default:
            format_literal("n/a", out, sizeof(out));
            break;
    }
    return out;
}

/** @brief Terminate (or merely record) a hard-limit violation.
 *
 * See the header for the contract. The terminating branch deliberately uses
 * `_Exit()` rather than `exit()`: every caller is either inside the allocator
 * or on a hot execution path, and running atexit handlers plus static
 * destructors from there re-enters the very machinery that just failed. The
 * streams are flushed by hand first so the program's own output, and this
 * diagnostic, are never lost to that shortcut. */
void eshkol_limit_enforce(eshkol_limit_error_t error, const char* detail) {
    g_last_error.store(error, std::memory_order_relaxed);

    char buffer[64];
    const char* ceiling = format_limit_ceiling(error, buffer);

    if (!g_limits.enforce_hard_limits) {
        // Advisory mode: ESHKOL_ENFORCE_LIMITS=false documents that errors are
        // returned rather than fatal, so the caller fails just this operation.
        if (g_limits.enable_warnings) {
            eshkol_warn("%s (limit %s, set by %s)%s%s",
                        eshkol_limit_error_message(error), ceiling,
                        limit_env_var(error),
                        detail ? ": " : "", detail ? detail : "");
        }
        return;
    }

    fflush(stdout);
    fprintf(stderr,
            "eshkol: fatal: %s (limit %s, set by %s)%s%s\n",
            eshkol_limit_error_message(error), ceiling, limit_env_var(error),
            detail ? ": " : "", detail ? detail : "");
    fflush(stderr);

    // Let any other thread see the shutdown before this one leaves.
    eshkol_runtime_request_interrupt(error == ESHKOL_LIMIT_TIMEOUT
                                         ? ESHKOL_SHUTDOWN_TIMEOUT
                                         : ESHKOL_SHUTDOWN_MEMORY);

    _Exit(eshkol_limit_exit_code(error));
}

/** @brief Apply the tensor-element ceiling to a count computed by generated code. */
void eshkol_enforce_tensor_elements(int64_t num_elements) {
    if (num_elements <= 0) return;
    if (!eshkol_limit_is_active(ESHKOL_LIMIT_ACTIVE_TENSOR)) return;
    if (eshkol_check_tensor_size((size_t)num_elements)) return;

    char detail[64];
    snprintf(detail, sizeof(detail), "requested %lld elements",
             (long long)num_elements);
    eshkol_limit_enforce(ESHKOL_LIMIT_TENSOR_SIZE, detail);
}

/** @brief Notice an interrupt requested by the timeout watchdog (or a signal).
 *
 * Deliberately trivial in the common case — one relaxed read of the interrupt
 * flag — because this sits on loop back-edges and in the VM dispatch loop. */
void eshkol_limit_poll_interrupt(void) {
    if (!g_eshkol_interrupt_flag) return;

    // A timeout is the one interrupt this layer owns; anything else (a signal,
    // an explicit shutdown request) belongs to the runtime's own handlers, so
    // leave the flag set for them and return.
    if (eshkol_runtime_get_shutdown_reason() != ESHKOL_SHUTDOWN_TIMEOUT) return;

    eshkol_limit_enforce(ESHKOL_LIMIT_TIMEOUT, nullptr);
}

// ----------------------------------------------------------------------------
// Diagnostics
// ----------------------------------------------------------------------------

/** Log a snapshot of current resource usage (heap, stack, timer, and the
 *  last recorded limit error) via the eshkol_info logger. */
void eshkol_print_resource_stats(void) {
    eshkol_info("=== Resource Usage Statistics ===");
    eshkol_info("Heap: current=%zu bytes, peak=%zu bytes, limit=%zu bytes",
                g_heap_usage.load(),
                g_peak_heap_usage.load(),
                g_limits.max_heap_bytes);
    eshkol_info("Stack: current=%zu, limit=%zu", t_stack_depth, g_limits.max_stack_depth);

    if (g_timer_active.load()) {
        uint64_t remaining = eshkol_get_remaining_time_ms();
        eshkol_info("Timer: %llums remaining of %llums",
                    (unsigned long long)remaining,
                    (unsigned long long)g_timer_timeout_ms.load());
    } else {
        eshkol_info("Timer: inactive");
    }

    eshkol_limit_error_t last_error = g_last_error.load();
    if (last_error != ESHKOL_LIMIT_OK) {
        eshkol_info("Last limit error: %s", eshkol_limit_error_message(last_error));
    }
}

/** Reset all resource tracking state to its initial values: heap usage,
 *  peak usage, soft-limit-warned flag, stack depth, timer, and last
 *  error. Does not change the configured limits themselves. */
void eshkol_reset_resource_tracking(void) {
    g_heap_usage.store(0, std::memory_order_relaxed);
    g_peak_heap_usage.store(0, std::memory_order_relaxed);
    g_soft_limit_warned.store(false, std::memory_order_relaxed);
    t_stack_depth = 0;
    g_timer_active.store(false, std::memory_order_relaxed);
    g_timer_generation.fetch_add(1, std::memory_order_acq_rel);
    g_last_error.store(ESHKOL_LIMIT_OK, std::memory_order_relaxed);
    eshkol_debug("Resource tracking reset");
}

} // extern "C"
