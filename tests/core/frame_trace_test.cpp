#include <eshkol/core/runtime.h>

#include <cstdio>
#include <cstdlib>
#include <string>

static void check(bool passed, const char* message) {
    if (!passed) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        std::exit(1);
    }
}

static std::string trace() {
    FILE* file = std::tmpfile();
    check(file != nullptr, "create trace output");
    eshkol_frame_print_trace(file);
    std::rewind(file);
    std::string text;
    char line[256];
    while (std::fgets(line, sizeof(line), file)) text += line;
    check(!std::ferror(file), "read trace output");
    std::fclose(file);
    return text;
}

int main() {
    constexpr unsigned cap = 256;
    eshkol_frame_pop();
    check(eshkol_frame_stack_depth() == 0 && trace().empty(), "empty pop");

    for (unsigned line = 1; line <= cap; ++line)
        eshkol_frame_push("kept", "frame.esk", line, 0);
    const auto full = trace();
    check(full.find("line 256, in (kept)") != std::string::npos, "last stored frame");
    check(full.find("truncated") == std::string::npos, "exact capacity");

    eshkol_frame_push("omitted", nullptr, 0, 0);
    const auto truncated = trace();
    check(truncated.find("stack truncated") != std::string::npos, "overflow marker");
    check(truncated.find("omitted") == std::string::npos, "overflow frame was stored");
    eshkol_frame_push("omitted", nullptr, 0, 0);
    eshkol_frame_pop();
    check(eshkol_frame_stack_depth() == cap, "first overflow pop lost a stored frame");
    check(trace() == truncated, "one omitted frame still active");
    eshkol_frame_pop();
    check(trace() == full, "exact original frames and no marker after overflow");
    eshkol_frame_pop();
    check(eshkol_frame_stack_depth() == cap - 1, "first stored pop");

    eshkol_frame_push("replacement", "frame.esk", 999, 0);
    check(trace().find("line 999, in (replacement)") != std::string::npos, "reused slot");
    eshkol_frame_push("omitted", nullptr, 0, 0);
    eshkol_frame_stack_reset();
    check(trace().empty(), "reset while truncated");
    eshkol_frame_push("fresh", nullptr, 0, 0);
    eshkol_frame_pop();
    check(eshkol_frame_stack_depth() == 0 && trace().empty(), "balanced calls after reset");
    return 0;
}
