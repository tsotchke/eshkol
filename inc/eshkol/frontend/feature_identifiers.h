#ifndef ESHKOL_FRONTEND_FEATURE_IDENTIFIERS_H
#define ESHKOL_FRONTEND_FEATURE_IDENTIFIERS_H

/* Compile-time feature identifiers shared by native source and the C VM. */
static const char* const eshkol_cond_expand_features[] = {
    "r7rs", "eshkol", "eshkol-1.1", "ieee-float", "ratios", "exact-complex",
#if defined(__EMSCRIPTEN__) || defined(ESHKOL_VM_WASM)
    "wasm32",
#else
#if defined(__APPLE__)
    "macosx", "darwin", "unix", "posix",
#elif defined(__linux__)
    "linux", "unix", "posix",
#elif defined(_WIN32)
    "windows",
#endif
#if defined(__x86_64__) || defined(_M_X64)
    "x86-64",
#elif defined(__aarch64__) || defined(_M_ARM64)
    "aarch64",
#endif
#endif
    0
};

#endif
