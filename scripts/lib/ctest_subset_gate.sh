# Shared fail-closed CTest subset runner for domain acceptance gates.
#
# Usage (sourced by scripts/run_*_gate.sh):
#   . "$REPO_ROOT/scripts/lib/ctest_subset_gate.sh"
#   eshkol_run_ctest_subset "$BUILD_DIR_PATH" "$TRACE_DIR" "$TESTS" "$EXPECTED" "$ctest_log" "$REPO_ROOT"
#
# Sets: ctest_status, ran, passed, summary.
#
# When ESHKOL_REUSE_CTEST_RECEIPT=1 and "$TRACE_DIR/ctest_gate.jsonl" exists
# (set by run_v1_3_readiness.sh after baseline ctest_gate + cohort verification),
# verifies the exact subset from the bound ctest_gate.jsonl receipt (fail-closed
# on git HEAD mismatch, missing test, or failure) without re-executing overlapping
# CTests or racing on shared build/*_aot paths.
#
# Standalone invocations run `ctest -R "$TESTS"` directly with
# `-j "${JOBS:-${CTEST_PARALLEL_LEVEL:-4}}"`.

eshkol_run_ctest_subset() {
    local build_dir="$1"
    local trace_dir="$2"
    local tests_regex="$3"
    local expected_count="$4"
    local log_file="$5"
    local repo_root="$6"
    local extra_flags="${7:-}"

    if [ "${ESHKOL_REUSE_CTEST_RECEIPT:-0}" = "1" ] && [ -f "$trace_dir/ctest_gate.jsonl" ]; then
        local out=""
        if out="$(python3 "$repo_root/scripts/lib/ctest_subset_verify.py" \
            --trace "$trace_dir/ctest_gate.jsonl" \
            --pattern "$tests_regex" \
            --expected "$expected_count" \
            --repo-root "$repo_root" \
            --log "$log_file")"; then
            read -r ran passed ctest_status <<< "$out"
            summary="ctest ${passed}/${expected_count} passed (ran ${ran}, verified from ctest_gate receipt, exit ${ctest_status})"
            return 0
        else
            read -r ran passed ctest_status <<< "${out:-0 0 1}"
            ctest_status="${ctest_status:-1}"
            summary="ctest ${passed:-0}/${expected_count} passed (ran ${ran:-0}, ctest_gate receipt verify failed, exit ${ctest_status})"
            return 0
        fi
    fi

    local jobs="${JOBS:-${CTEST_PARALLEL_LEVEL:-4}}"
    if [ -n "$extra_flags" ]; then
        (cd "$build_dir" && ctest -R "$tests_regex" $extra_flags -j "$jobs") > "$log_file" 2>&1
    else
        (cd "$build_dir" && ctest -R "$tests_regex" --output-on-failure -j "$jobs") > "$log_file" 2>&1
    fi
    ctest_status=$?
    ran=$(grep -cE '^ *[0-9]+/[0-9]+ Test +#[0-9]+: ' "$log_file" || true)
    passed=$(grep -cE '^ *[0-9]+/[0-9]+ Test +#[0-9]+: .* Passed' "$log_file" || true)
    summary="ctest ${passed}/${expected_count} passed (ran ${ran}, exit ${ctest_status})"
}
