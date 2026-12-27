#!/usr/bin/env bash

# Eshkol Parser Test Suite
# Runs all parser tests and reports results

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
eshkol_test_isolation_init "parser"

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
echo "  Eshkol Parser Test Suite"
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

echo "Testing all files in tests/parser/ directory..."
echo ""

# Run tests in parser directory
for test_file in tests/parser/*.esk; do
    test_name=$(basename "$test_file")
    printf "Testing %-50s " "$test_name"

    # Clean up stale temp files before each test
    eshkol_test_reset_bin
    # Check if this test expects an error
    EXPECTS_ERROR=0
    if grep -q ";;; Expected: Error" "$test_file"; then
        EXPECTS_ERROR=1
    fi

    # Hosted runtime (eval ...) fixtures require the JIT compiler (same contract
    # as CMakeLists.txt eval_*_jit entries) and carry committed .expected outputs.
    case "$test_name" in
        eval_conditions.esk|eval_input_cap.esk|eval_pattern_syntax.esk)
            expected_file="${test_file%.esk}.expected"
            eshkol_require_output_file_path "$ESHKOL_TEST_OUT"
            eval_rc=0
            : "${ESHKOL_TEST_OUT:?}"
            if [ "$test_name" = "eval_input_cap.esk" ]; then
                ESHKOL_MAX_SOURCE_BYTES=65536 ./$BUILD_DIR/eshkol-run -r "$test_file" > "${ESHKOL_TEST_OUT:?}" 2>/dev/null || eval_rc=$?
            else
                ./$BUILD_DIR/eshkol-run -r "$test_file" > "${ESHKOL_TEST_OUT:?}" 2>/dev/null || eval_rc=$?
            fi
            if [ "$eval_rc" -eq 0 ] && [ -f "$expected_file" ] && cmp -s "$expected_file" "$ESHKOL_TEST_OUT"; then
                echo -e "${GREEN}✅ PASS (JIT)${NC}"
                ((PASS++)) || true
            else
                echo -e "${RED}❌ RUNTIME FAIL${NC}"
                FAILED_TESTS+=("$test_name")
                ((FAIL++)) || true
            fi
            continue
            ;;
    esac

    # Try to compile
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
            # Runtime failed
            if [ $EXPECTS_ERROR -eq 1 ]; then
                # Expected to fail - this is a pass
                echo -e "${GREEN}✅ PASS (expected error)${NC}"
                ((PASS++)) || true
            else
                echo -e "${RED}❌ RUNTIME FAIL${NC}"
                FAILED_TESTS+=("$test_name")
                ((FAIL++)) || true
            fi
        fi
    else
        # Compilation failed
        if [ $EXPECTS_ERROR -eq 1 ]; then
            # Expected to fail - this is a pass
            echo -e "${GREEN}✅ PASS (expected error)${NC}"
            ((PASS++)) || true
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
