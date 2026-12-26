#!/usr/bin/env bash

# Eshkol Memory Test Suite
# Runs all memory tests and reports results
# Supports two negative-test contracts, both declared in the fixture itself:
#   ";;; Expected: Error"                  — must FAIL TO COMPILE.
#   ";;; Expected: Runtime Error: <text>"  — must compile, must exit
#                                            NON-ZERO, and must print
#                                            <text>.
# The second contract exists because a runtime that fails closed on a
# bounded resource (the continuation region-pin budget) is CORRECT when it
# exits non-zero with its diagnostic, and this runner previously had no way
# to say so: every non-compile-error fixture was assumed to exit 0, so a
# deliberate refusal read as a RUNTIME FAIL. Note that it checks the
# diagnostic too — "exited non-zero" alone would pass for a segfault.

set -e

# Per-run, per-repo-root isolation for temp files and build artifacts.
# Two suites (two worktrees, two agents, CI plus a local run) must never share
# a scratch path or a build artifact — see scripts/lib/test_isolation.sh.
# Sourcing must be checked *before* the fact: bash 3.2 (macOS) exits the
# shell when `source` cannot find its file, so a trailing `|| {...}` never
# runs there. A suite with no prelude has no failure detection and no
# scratch isolation, and must refuse to run rather than report a PASS.
ESHKOL_TEST_LIB="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib/test_isolation.sh"
if [ ! -r "$ESHKOL_TEST_LIB" ]; then
    echo "FATAL: cannot read $ESHKOL_TEST_LIB" >&2
    echo "       (the shared test isolation and failure-detection prelude)." >&2
    echo "       Refusing to run: without it this suite would report a" >&2
    echo "       meaningless PASS." >&2
    exit 2
fi
source "$ESHKOL_TEST_LIB"
# shellcheck source=lib/checked_write.sh
. "$(dirname "$ESHKOL_TEST_LIB")/checked_write.sh"
# shellcheck source=lib/memory_compile_refusal.sh
. "$(dirname "$ESHKOL_TEST_LIB")/memory_compile_refusal.sh"
eshkol_test_isolation_init "memory"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Counters
PASS=0
FAIL=0
COMPILE_FAIL=0

# Results array
declare -a FAILED_TESTS
declare -a RUNTIME_ERRORS

echo "========================================="
echo "  Eshkol Memory Test Suite"
echo "========================================="
echo ""

# Honour $BUILD_DIR (CI passes it via the matrix); fall back to "build" for plain local runs.
BUILD_DIR="${BUILD_DIR:-build}"

# Ensure build directory exists
if [ ! -d "$BUILD_DIR" ]; then
    echo -e "${RED}Error: build directory not found. Run cmake first.${NC}"
    exit 1
fi

# Check if compiler exists
if [ ! -f "$BUILD_DIR/eshkol-run" ]; then
    echo -e "${RED}Error: eshkol-run not found. Run make first.${NC}"
    exit 1
fi

echo "Testing all files in tests/memory/ directory..."
echo ""

# Run each test
for test_file in tests/memory/*.esk; do
    test_name=$(basename "$test_file")
    printf "Testing %-50s " "$test_name"

    # Clean up stale temp files before each test
    eshkol_test_reset_bin

    # ";;; Expected: Runtime Error: <substring>" — the fixture must compile and
    # must then refuse to run, loudly: non-zero exit AND that substring on
    # stdout/stderr. Checked before the compile-error contract because the two
    # markers are distinct strings and this one is the more specific.
    expected_runtime_error=$(sed -n 's/^;;; Expected: Runtime Error:[[:space:]]*//p' "$test_file" | head -1)

    if [ -n "$expected_runtime_error" ]; then
        if ./$BUILD_DIR/eshkol-run -L./$BUILD_DIR "$test_file" -o "$ESHKOL_TEST_BIN" > /dev/null 2>&1; then
            eshkol_require_output_file_path "$ESHKOL_TEST_OUT"
            if "$ESHKOL_TEST_BIN" > "$ESHKOL_TEST_OUT" 2>&1; then
                echo -e "${RED}❌ SHOULD HAVE FAILED${NC}"
                FAILED_TESTS+=("$test_name (expected a runtime error; exited 0)")
                ((FAIL++)) || true
            elif grep -qF "$expected_runtime_error" "$ESHKOL_TEST_OUT"; then
                echo -e "${GREEN}✅ PASS (expected runtime error)${NC}"
                ((PASS++)) || true
            else
                echo -e "${RED}❌ WRONG DIAGNOSTIC${NC}"
                FAILED_TESTS+=("$test_name (failed without saying \"$expected_runtime_error\")")
                RUNTIME_ERRORS+=("$test_name")
                ((FAIL++)) || true
            fi
        else
            echo -e "${RED}❌ COMPILE FAIL${NC}"
            FAILED_TESTS+=("$test_name")
            ((COMPILE_FAIL++)) || true
            ((FAIL++)) || true
        fi
    # Check if this is a negative test (expected to fail)
    elif expected_compile_error=$(memory_expected_compile_error "$test_file"); [ -n "$expected_compile_error" ]; then
        # A declared compile refusal passes only for the intended diagnostic,
        # the compiler's ordinary error exit, and no emitted executable.
        if ./$BUILD_DIR/eshkol-run -L./$BUILD_DIR "$test_file" -o "$ESHKOL_TEST_BIN" > "${ESHKOL_TEST_COMPILE_LOG:?}" 2>&1; then
            # Compilation succeeded but should have failed
            echo -e "${RED}❌ SHOULD HAVE FAILED${NC}"
            FAILED_TESTS+=("$test_name (expected compile error)")
            ((FAIL++)) || true
        else
            compile_rc=$?
            if memory_compile_refusal_matches "$compile_rc" "$expected_compile_error" "$ESHKOL_TEST_COMPILE_LOG" "$ESHKOL_TEST_BIN"; then
                echo -e "${GREEN}✅ PASS (expected compile error)${NC}"
                ((PASS++)) || true
            else
                echo -e "${RED}❌ WRONG COMPILE REFUSAL${NC}"
                FAILED_TESTS+=("$test_name (compile refusal did not match expected diagnostic/status/artifact contract)")
                ((COMPILE_FAIL++)) || true
                ((FAIL++)) || true
            fi
        fi
    else
        # Normal test - should compile and run successfully
        if ./$BUILD_DIR/eshkol-run -L./$BUILD_DIR "$test_file" -o "$ESHKOL_TEST_BIN" > /dev/null 2>&1; then
            # Compilation succeeded, try to run
            eshkol_require_output_file_path "$ESHKOL_TEST_OUT"
            if "$ESHKOL_TEST_BIN" > "$ESHKOL_TEST_OUT" 2>&1; then
                # Check if there were any errors in output
                # `error:` alone is a compiler diagnostic, not a verdict: these
                # programs print their own FAIL lines and exit 0, so scan for
                # failure markers too — anywhere on the line, not just column 0.
                if eshkol_test_output_has_failure "$ESHKOL_TEST_OUT" 'error:'; then
                    echo -e "${YELLOW}⚠ RUNTIME ERROR${NC}"
                    RUNTIME_ERRORS+=("$test_name")
                    ((FAIL++)) || true
                else
                    echo -e "${GREEN}✅ PASS${NC}"
                    ((PASS++)) || true
                fi
            else
                echo -e "${RED}❌ RUNTIME FAIL${NC}"
                FAILED_TESTS+=("$test_name")
                ((FAIL++)) || true
            fi
        else
            echo -e "${RED}❌ COMPILE FAIL${NC}"
            FAILED_TESTS+=("$test_name")
            ((COMPILE_FAIL++)) || true
            ((FAIL++)) || true
        fi
    fi
done

echo ""
echo "========================================="
echo "  Test Results Summary"
echo "========================================="
echo -e "Total Tests:    $(( PASS + FAIL ))"
echo -e "${GREEN}Passed:         $PASS${NC}"
echo -e "${RED}Failed:         $FAIL${NC}"
echo -e "  Compile Failures: $COMPILE_FAIL"
echo -e "  Runtime Errors:   ${#RUNTIME_ERRORS[@]}"
echo ""

if [ $FAIL -gt 0 ]; then
    echo "Failed Tests:"
    for test in "${FAILED_TESTS[@]}"; do
        echo "  - $test"
    done
    echo ""

    if [ ${#RUNTIME_ERRORS[@]} -gt 0 ]; then
        echo "Runtime Errors:"
        for test in "${RUNTIME_ERRORS[@]}"; do
            echo "  - $test"
        done
        echo ""
    fi
fi

# Calculate pass rate
TOTAL=$(( PASS + FAIL ))
if [ $TOTAL -gt 0 ]; then
    PASS_RATE=$(( PASS * 100 / TOTAL ))
    echo "Pass Rate: ${PASS_RATE}%"
fi

echo ""

# Clean up
eshkol_checked_rm "$ESHKOL_TEST_OUT" "$ESHKOL_TEST_BIN"

# Exit with appropriate code
if [ $FAIL -eq 0 ]; then
    exit 0
else
    exit 1
fi
