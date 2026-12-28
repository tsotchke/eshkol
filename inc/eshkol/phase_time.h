// SPDX-License-Identifier: MIT
#pragma once
#include <chrono>
#include <cstdio>

namespace eshkol::timing {
using Clock = std::chrono::steady_clock;
enum class Format { off, text, json };
inline thread_local Format format = Format::off;

// Only fixed internal labels are accepted here. Never interpolate paths,
// cache keys, program output or user-supplied diagnostic strings.
inline void report(const char* phase, Clock::time_point start,
                   Clock::time_point end = Clock::now(), const char* reason = "") {
    if (format == Format::off) return;
    const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    if (format == Format::json)
        std::fprintf(stderr, "{\"phase\":\"%s\",\"elapsed_ns\":%lld,\"reason\":\"%s\"}\n",
                     phase, static_cast<long long>(ns), reason);
    else
        std::fprintf(stderr, "[PHASE] %-22s %10.2f ms%s%s\n", phase, ns / 1e6,
                     *reason ? " " : "", reason);
}
} // namespace eshkol::timing
