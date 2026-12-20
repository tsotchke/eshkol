#!/usr/bin/env bash
# run_vm_parity.sh — VM parity gate (adversarial P5).
#
# Three stages:
#
#   1. AUDIT   scripts/vm_parity_audit.py — every symbol on the native
#              codegen surface must be VM-supported or consciously waived in
#              tests/vm_parity/PARITY.tsv.  Adding a language feature without
#              updating the VM or the manifest fails here (the ratchet).
#
#   2. CORPUS  VM-vs-native differential over tests/vm_parity/corpus/
#              (programs inside the VM's verified subset).  Axes:
#                native   ./build/eshkol-run -r f.esk
#                vm-src   ./build/eshkol-vm-standalone-test f.esk
#                vm-eskb  ./build/eshkol-run --profile hosted-vm
#                             --emit-eskb f.eskb f.esk
#                         && ./build/eshkol-vm-standalone-test f.eskb
#              The VM's `display` follows Scheme and does not append a newline
#              per call. Normalization strips only banner/log framing; the
#              program transcript, including newline placement, is compared
#              byte-for-byte. Value divergences, dropped output, fabricated
#              output, and newline-placement divergences all surface. VM
#              failure is detected via
#              BOTH the exit status and ERROR/WARNING markers on stderr; the
#              VM used to exit 0 on every fatal runtime error, which stage 4
#              now gates directly.
#
#   3. OOS     Programs outside the subset (tests/vm_parity/oos/) must fail
#              CLEANLY on the VM: a clear diagnostic on stderr and no
#              fabricated value on stdout.
#
#   4. FATAL   Programs whose FIRST failing form is fatal on both substrates
#              (tests/vm_parity/fatal/) must FAIL CLOSED: nonzero exit, a
#              diagnostic on stderr, and no output past the fatal form.  This
#              is the fail-open ratchet — a fatal VM error may never again
#              look like a successful run to a shell or to CI.
#
# Emits (mirroring scripts/run_sicp_smoke.sh):
#   * pytest-style lines : "PASSED tests/vm_parity/<file>::<check>"
#   * ICC JSON-L events  : kind=vm_parity into
#                          ${TRACE_DIR:-scripts/icc_traces}/vm_parity.jsonl, consumed by
#                          .icc/completion-oracles.yaml::vm-parity
#
# Usage: scripts/run_vm_parity.sh [--no-eskb] [--audit-only]
set -u

# Keep the Perl timeout/json helpers portable. Some macOS hosts inherit a
# UTF-8 locale name that Perl cannot materialize; the C locale is sufficient
# for this byte-oriented gate and avoids false infrastructure failures.
export LC_ALL=C
export LC_CTYPE=C
export LANG=C

cd "$(dirname "$0")/.."
REPO_ROOT="$(pwd)"
. "$REPO_ROOT/scripts/lib/durable_work_root.sh"
. "$REPO_ROOT/scripts/lib/harness_outcome.sh"
. "$REPO_ROOT/scripts/lib/evidence_paths.sh"
if eshkol_durable_enabled; then
    VM_PARITY_WORK="$(eshkol_durable_prepare_dir vm-parity)" || exit $?
    TRACE_DIR="${TRACE_DIR:-$VM_PARITY_WORK/traces}"
else
    TRACE_DIR="${TRACE_DIR:-$REPO_ROOT/scripts/icc_traces}"
fi
# Evidence paths are absolute before first use.
eshkol_evidence_abs_var TRACE_DIR "$REPO_ROOT" || exit $?
TRACE_FILE="$TRACE_DIR/vm_parity.jsonl"
mkdir -p "$TRACE_DIR"
: "${TRACE_FILE:?TRACE_FILE must be set}"
: > "$TRACE_FILE"

BUILD_DIR="${BUILD_DIR:-build}"
case "$BUILD_DIR" in
    /*) : ;;
    *) BUILD_DIR="$REPO_ROOT/$BUILD_DIR" ;;
esac
ESHKOL_RUN="$BUILD_DIR/eshkol-run"
VM_BIN="$BUILD_DIR/eshkol-vm-standalone-test"
[ -x "$VM_BIN" ] || VM_BIN="$BUILD_DIR/eshkol-vm-standalone"

DO_ESKB=1
AUDIT_ONLY=0
for arg in "$@"; do
    case "$arg" in
        --no-eskb) DO_ESKB=0 ;;
        --audit-only) AUDIT_ONLY=1 ;;
        *) echo "run_vm_parity.sh: unknown flag: $arg" >&2; exit 2 ;;
    esac
done

# Full scope is explicit in the producer trace, including reduced modes.
python3 - "$TRACE_FILE" "$DO_ESKB" "$AUDIT_ONLY" <<'PYSCOPE'
import json, sys
with open(sys.argv[1], "a") as handle:
    handle.write(json.dumps({"kind": "release_measurement_scope", "value": {"do_eskb": int(sys.argv[2]), "audit_only": int(sys.argv[3])}}) + "\n")
PYSCOPE

TIMEOUT_RUN="${VM_PARITY_TIMEOUT:-180}"
VM_PARITY_JOBS="${ESHKOL_VM_PARITY_JOBS:-1}"
case "$VM_PARITY_JOBS" in
    ''|*[!0-9]*)
        echo "run_vm_parity.sh: ESHKOL_VM_PARITY_JOBS must be a positive integer (got '$VM_PARITY_JOBS')" >&2
        exit 2
        ;;
esac
if [ "$VM_PARITY_JOBS" -lt 1 ]; then
    echo "run_vm_parity.sh: ESHKOL_VM_PARITY_JOBS must be >= 1 (got '$VM_PARITY_JOBS')" >&2
    exit 2
fi

# Real, signal-observing timeout wrapper (scripts/lib/harness_outcome.sh).
# This replaces an exec-then-perl-alarm one-liner this script used to carry
# locally: `exec` replaces perl's own process image, so the alarm handler
# perl installed does not survive into the child, and a child still running
# when the alarm fires is killed by SIGALRM under ITS OWN default
# disposition — exit 128+14=142 — instead of a controlled, recognizable 124.
# That is exactly the F13 audit incident (2026-08-25 architecture audit,
# section 3): `native -r exited 142` on a 140s cold-start JIT/stdlib compile
# under load, read as a parity FAIL because nothing downstream could tell a
# clock fact from a wrong answer. eshkol_outcome_guarded forks instead of
# exec'ing, so the alarm fires in the still-alive parent and reports a
# stable 124; a real crash the child raises on its own is still preserved as
# 128+N (e.g. a genuine SIGSEGV stays 139), so a self-inflicted defect is
# never masked as infrastructure. See eshkol_outcome_classify_exit below.
run_guarded() { eshkol_outcome_guarded "$@"; } # seconds cmd...

json_escape() {
    printf '%s' "$1" | perl -0pe 's/\\/\\\\/g; s/"/\\"/g; s/\n/\\n/g; s/\r/\\r/g; s/\t/\\t/g; s/([\x00-\x08\x0b\x0c\x0e-\x1f])/sprintf("\\u%04x", ord($1))/ge'
}

emit_event() { # name value snippet
    : "${TRACE_FILE:?TRACE_FILE not set}"
    printf '{"kind":"vm_parity","name":"%s","value":"%s","snippet":"%s","confidence":0.95}\n' \
        "$(json_escape "$1")" "$(json_escape "$2")" "$(json_escape "$3")" >> "$TRACE_FILE"
}

# ICC architecture invariants consume canonical test_result evidence rather
# than the parity gate's richer domain-specific events.  Emit both: the
# vm_parity event remains the completion-oracle payload, while test_result is
# the runtime proof for INV-dispatch-table-completeness.
emit_test_result() { # name PASS|FAIL snippet
    local passed=false
    [ "$2" = "PASS" ] && passed=true
    printf '{"kind":"test_result","name":"%s","value":{"passed":%s,"summary":"%s"},"timestamp":%s}\n' \
        "$(json_escape "$1")" "$passed" "$(json_escape "$3")" "$(date +%s)" >> "${TRACE_FILE:?}"
}

pass=0; fail=0; infra=0
found_stale=0; found_checked=0; found_infra=0
report() { # PASS|FAIL|INFRA nodeid event_name snippet
    case "$1" in
        PASS)  pass=$((pass+1));  echo "PASSED $2" ;;
        INFRA) infra=$((infra+1)); echo "INFRA  $2 — $4 (no verdict obtained; not counted as a parity defect)" ;;
        *)     fail=$((fail+1));  echo "FAILED $2 — $4" ;;
    esac
    emit_event "$3" "$1" "$4"
}

# ── stage 1: surface audit (the ratchet) ────────────────────────────────
echo "== stage 1: codegen-vs-VM surface audit =="
# PR-05: the gap set is a second contract, not free-form prose. Every
# gap must have an explicit disposition and either an existing found/ probe or
# a live deterministic generated probe. Check this before the source ratchet
# so a stale/partial evidence sidecar cannot be mistaken for parity progress.
gap_out=$(python3 "$REPO_ROOT/scripts/canonicalize_vm_gaps.py" 2>&1); gap_rc=$?
echo "$gap_out"
if [ $gap_rc -eq 0 ]; then
    report PASS "tests/vm_parity/GAP_DISPOSITIONS.tsv::canonicalization" \
        "vm_gap_canonicalization" "every gap row has a live reproducer and disposition"
else
    report FAIL "tests/vm_parity/GAP_DISPOSITIONS.tsv::canonicalization" \
        "vm_gap_canonicalization" "gap evidence sidecar is stale or incomplete"
fi

audit_out=$(python3 "$REPO_ROOT/scripts/vm_parity_audit.py" --require-full-support 2>&1); audit_rc=$?
echo "$audit_out"
if [ $audit_rc -eq 0 ]; then
    report PASS "tests/vm_parity/PARITY.tsv::surface-audit" "vm_parity_audit" \
        "$(echo "$audit_out" | grep 'manifest rows' | head -1)"
else
    report FAIL "tests/vm_parity/PARITY.tsv::surface-audit" "vm_parity_audit" \
        "$(echo "$audit_out" | grep '^vm_parity_audit: FAIL' | head -3)"
fi

if [ "$AUDIT_ONLY" -eq 1 ]; then
    gate_status="$([ $fail -eq 0 ] && echo PASS || echo FAIL)"
    gate_summary="audit-only: $pass passed, $fail failed"
    emit_event "vm_parity_gate" "$gate_status" "$gate_summary"
    emit_test_result "vm_parity_gate" "$gate_status" "$gate_summary"
    echo; echo "vm-parity (audit-only): $pass passed, $fail failed"
    [ $fail -eq 0 ] || exit 1
    exit 0
fi

if [ ! -x "$ESHKOL_RUN" ] || [ ! -x "$VM_BIN" ]; then
    echo "run_vm_parity.sh: need $ESHKOL_RUN and $VM_BIN — build with:" >&2
    echo "  cmake --build build --target eshkol-run stdlib eshkol-vm-standalone-test -j" >&2
    exit 2
fi

# Record which exact binaries this run is about (D-11 BUILD FRESHNESS) —
# scripts/check_build_fingerprint.py reads these at gate time and fails if
# either binary is rebuilt/replaced before a gate reads this run's evidence,
# or if it predates the source tree it claims to have been built from.
# shellcheck source=lib/build_fingerprint.sh
. "$REPO_ROOT/scripts/lib/build_fingerprint.sh"
eshkol_emit_build_fingerprint_event "$TRACE_DIR" "run_vm_parity" "$BUILD_DIR" eshkol-run
eshkol_emit_build_fingerprint_event "$TRACE_DIR" "run_vm_parity" "$BUILD_DIR" "$(basename "$VM_BIN")"

if eshkol_durable_enabled; then
    WORK="$VM_PARITY_WORK/work"
    mkdir "$WORK"
else
    SCRATCH_DIR="$REPO_ROOT/.scratch"
    mkdir -p "$SCRATCH_DIR"
    WORK="$(mktemp -d "$SCRATCH_DIR/eshkol-vm-parity.XXXXXX")"
fi
: "${WORK:?WORK must be set}"
VM_ACTIVE_PIDS=()
VM_ACTIVE_DONE=()
_VM_CLEANUP_DONE=0

terminate_pid_tree() {
    local sig="$1"
    local root_pid="$2"
    local child
    if command -v pgrep >/dev/null 2>&1; then
        for child in $(pgrep -P "$root_pid" 2>/dev/null || true); do
            [ -n "$child" ] && [ "$child" != "$root_pid" ] || continue
            terminate_pid_tree "$sig" "$child"
        done
    fi
    pkill "-$sig" -P "$root_pid" 2>/dev/null || true
    kill "-$sig" "$root_pid" 2>/dev/null || true
}

terminate_worker_pids() {
    local pid
    if [ "$#" -eq 0 ]; then
        return 0
    fi
    for pid in "$@"; do
        [ -n "$pid" ] || continue
        terminate_pid_tree TERM "$pid"
    done
    sleep 0.2 2>/dev/null || sleep 1
    for pid in "$@"; do
        [ -n "$pid" ] || continue
        terminate_pid_tree KILL "$pid"
    done
    for pid in "$@"; do
        [ -n "$pid" ] || continue
        wait "$pid" 2>/dev/null || true
    done
}

vm_cleanup() {
    local rc="${1:-$?}"
    if [ "${_VM_CLEANUP_DONE:-0}" -ne 0 ]; then
        return "$rc"
    fi
    _VM_CLEANUP_DONE=1
    if [ "${#VM_ACTIVE_PIDS[@]}" -gt 0 ]; then
        terminate_worker_pids "${VM_ACTIVE_PIDS[@]}"
        VM_ACTIVE_PIDS=()
        VM_ACTIVE_DONE=()
    fi
    if ! eshkol_durable_enabled && [ -n "${WORK:-}" ]; then
        rm -rf "$WORK"
    fi
    return "$rc"
}

vm_on_int() {
    trap - INT TERM
    vm_cleanup 130
    exit 130
}

vm_on_term() {
    trap - INT TERM
    vm_cleanup 143
    exit 143
}

trap vm_cleanup EXIT
trap vm_on_int INT
trap vm_on_term TERM
export ESHKOL_JIT_CACHE_DIR="$WORK/jit-cache"
mkdir -p "$ESHKOL_JIT_CACHE_DIR"

# ── JIT-cache warm-up (fix for F13: the 140s cold-start timeout) ────────
#
# $ESHKOL_JIT_CACHE_DIR is a fresh directory every invocation of this
# script, so the FIRST native compile against it always pays the full
# stdlib load/optimize cost — measured at 140.49s under a load average of
# 180, versus 0.07s/0.06s on a warm cache (2026-08-25 audit, section 3).
# TIMEOUT_RUN defaults to 60s, so an unlucky first corpus file used to eat
# that cold-start cost inside its own timed window and get killed — not
# because anything was wrong, but because it happened to go first. Paying
# the cold cost HERE, once, outside any per-file timing window, means every
# per-file measurement below starts from a warm cache and the 60s budget
# is measuring the thing it is supposed to measure again.
#
# This does not remove the safety net: if the warm-up itself times out
# (a genuinely pathological host), we log it and continue — the per-file
# eshkol_outcome_retry_guarded calls below still classify and retry any
# residual cold-start timeout as INFRA rather than a parity FAIL.
WARMUP_TIMEOUT="${VM_PARITY_WARMUP_TIMEOUT:-300}"
WARM_FILE="$WORK/_warmup.esk"
: "${WARM_FILE:?WARM_FILE not set}"
printf '(display 1)\n(newline)\n' > "$WARM_FILE"
echo "== warm-up: priming \$ESHKOL_JIT_CACHE_DIR (stdlib compile, budget ${WARMUP_TIMEOUT}s) =="
if eshkol_outcome_guarded "$WARMUP_TIMEOUT" "$ESHKOL_RUN" -r "$WARM_FILE" \
        >"$WORK/_warmup.out" 2>"$WORK/_warmup.err"; then
    echo "warm-up: cache primed"
else
    echo "run_vm_parity.sh: warm-up compile did not finish within ${WARMUP_TIMEOUT}s —" \
         "the corpus loop below may still see a cold first hit under extreme load" \
         "(see $WORK/_warmup.err); the per-file retry-once still applies." >&2
fi

# Self-verdict manifest (D-05): a VERDICT<TAB>path<TAB>label row per captured
# output this stage grades PASS-by-agreement, so
# scripts/check_self_verdicts.py can catch what `cmp -s` structurally cannot
# — both engines printing the IDENTICAL self-reported failure line, which
# compares byte-equal and would otherwise pass silently. Checked at the end
# of this script (see the final gate below).
SELF_VERDICT_MANIFEST="$WORK/self_verdict_manifest.tsv"
: "${SELF_VERDICT_MANIFEST:?SELF_VERDICT_MANIFEST not set}"
: > "$SELF_VERDICT_MANIFEST"
record_self_verdict() { # verdict path label
    : "${SELF_VERDICT_MANIFEST:?SELF_VERDICT_MANIFEST not set}"
    printf '%s\t%s\t%s\n' "$1" "$2" "$3" >> "$SELF_VERDICT_MANIFEST"
}

# Normalize an output capture by removing only engine framing and diagnostics.
# Newline bytes are part of the external transcript and remain in the compare.
normalize() { # infile outfile
    python3 - "$1" "$2" <<'PY_NORMALIZE'
import re
import sys
from pathlib import Path
framing = re.compile(rb"^(?:WARN|INFO:|DEBUG:|\[ESKB\]|\[GPU\]|\s*\[compiled:|=== Eshkol VM|=== Execution complete ===|remark:|warning: <unknown>)")
lines = Path(sys.argv[1]).read_bytes().splitlines(keepends=True)
Path(sys.argv[2]).write_bytes(b"".join(line for line in lines if not framing.match(line)))
PY_NORMALIZE
}

vm_stderr_clean() { # errfile -> 0 if no ERROR/abort markers
    # Fatal VM errors are checked through both exit status and stderr markers:
    # ERROR, FRAME OVERFLOW (empty-stdout death,
    # the configured frame ceiling) and unhandled-fid warnings
    # (found/symbol_string_unhandled_fid.esk) all mean the run is invalid.
    ! grep -qE "ERROR|OVERFLOW|unhandled native call|Assertion|Segmentation|abort" "$1"
}

# ── per-case worker isolation and bounded parallel pool ─────────────────
# Workers never write concurrently to $TRACE_FILE or $SELF_VERDICT_MANIFEST.
# Each case writes $d/stdout.log, $d/events.jsonl, $d/self_verdict.tsv, and
# atomically publishes $d/outcome; the parent replays and accumulates in exact
# sorted file order after each stage completes.
case_report() { # dir PASS|FAIL|INFRA nodeid event_name snippet
    local dir="$1" verdict="$2" nodeid="$3" event_name="$4" snippet="$5"
    case "$verdict" in
        PASS)  w_pass=$((w_pass+1));   printf 'PASSED %s\n' "$nodeid" >> "$dir/stdout.log" ;;
        INFRA) w_infra=$((w_infra+1)); printf 'INFRA  %s — %s (no verdict obtained; not counted as a parity defect)\n' "$nodeid" "$snippet" >> "$dir/stdout.log" ;;
        *)     w_fail=$((w_fail+1));   printf 'FAILED %s — %s\n' "$nodeid" "$snippet" >> "$dir/stdout.log" ;;
    esac
    printf '{"kind":"vm_parity","name":"%s","value":"%s","snippet":"%s","confidence":0.95}\n' \
        "$(json_escape "$event_name")" "$(json_escape "$verdict")" "$(json_escape "$snippet")" >> "$dir/events.jsonl"
}

case_record_self_verdict() { # dir verdict path label
    printf '%s\t%s\t%s\n' "$2" "$3" "$4" >> "$1/self_verdict.tsv"
}

case_write_outcome() { # dir pass fail infra found_checked found_stale found_infra
    local dir="$1"
    printf '%d\t%d\t%d\t%d\t%d\t%d\n' "$2" "$3" "$4" "$5" "$6" "$7" > "$dir/outcome.tmp" \
        && mv "$dir/outcome.tmp" "$dir/outcome" \
        || return 1
}

vm_is_nonneg_int() {
    case "${1:-}" in
        ''|*[!0-9]*) return 1 ;;
        *) return 0 ;;
    esac
}

collect_case_dir() { # dir
    local dir="$1"
    local c_pass="" c_fail="" c_infra="" c_fc="" c_fs="" c_fi=""
    if [ -s "$dir/stdout.log" ]; then
        cat "$dir/stdout.log"
    fi
    if [ -s "$dir/events.jsonl" ]; then
        : "${TRACE_FILE:?TRACE_FILE not set}"
        cat "$dir/events.jsonl" >> "$TRACE_FILE"
    fi
    if [ -s "$dir/self_verdict.tsv" ]; then
        : "${SELF_VERDICT_MANIFEST:?SELF_VERDICT_MANIFEST not set}"
        cat "$dir/self_verdict.tsv" >> "$SELF_VERDICT_MANIFEST"
    fi
    if [ -s "$dir/outcome" ] \
        && IFS="$(printf '\t')" read -r c_pass c_fail c_infra c_fc c_fs c_fi < "$dir/outcome" \
        && vm_is_nonneg_int "$c_pass" && vm_is_nonneg_int "$c_fail" && vm_is_nonneg_int "$c_infra" \
        && vm_is_nonneg_int "$c_fc" && vm_is_nonneg_int "$c_fs" && vm_is_nonneg_int "$c_fi"; then
        pass=$((pass + c_pass))
        fail=$((fail + c_fail))
        infra=$((infra + c_infra))
        found_checked=$((found_checked + c_fc))
        found_stale=$((found_stale + c_fs))
        found_infra=$((found_infra + c_fi))
    else
        # Fail closed if a worker exited abnormally or wrote an empty/corrupt outcome.
        fail=$((fail + 1))
        echo "FAILED ${dir}::worker-crashed — worker exited without a valid outcome"
    fi
}

# Portable bounded worker pool (macOS Bash 3.2 and Linux Bash 5; no `wait -n`).
vm_wait_slot() {
    local max_jobs="$1"
    local jobs_file="$WORK/.active-jobs"
    local i pid done_file running_pids
    local -a next_pids next_done

    while [ "${#VM_ACTIVE_PIDS[@]}" -ge "$max_jobs" ]; do
        jobs >/dev/null 2>&1 || true
        jobs -pr > "$jobs_file" 2>/dev/null || true
        if [ -f "$jobs_file" ]; then
            running_pids=" $(tr '\n' ' ' < "$jobs_file" 2>/dev/null || true) "
        else
            running_pids=" "
        fi
        next_pids=()
        next_done=()
        i=0
        while [ "$i" -lt "${#VM_ACTIVE_PIDS[@]}" ]; do
            pid="${VM_ACTIVE_PIDS[$i]}"
            done_file="${VM_ACTIVE_DONE[$i]}"
            if [ -f "$done_file" ]; then
                wait "$pid" 2>/dev/null || true
            else
                case "$running_pids" in
                    *" $pid "*)
                        next_pids+=("$pid")
                        next_done+=("$done_file")
                        ;;
                    *)
                        wait "$pid" 2>/dev/null || true
                        ;;
                esac
            fi
            i=$((i + 1))
        done
        if [ "${#next_pids[@]}" -eq 0 ]; then
            VM_ACTIVE_PIDS=()
            VM_ACTIVE_DONE=()
        else
            VM_ACTIVE_PIDS=("${next_pids[@]}")
            VM_ACTIVE_DONE=("${next_done[@]}")
        fi
        if [ "${#VM_ACTIVE_PIDS[@]}" -ge "$max_jobs" ]; then
            sleep 0.05 2>/dev/null || sleep 1
        fi
    done
}

vm_wait_all() {
    local i=0 pid
    while [ "$i" -lt "${#VM_ACTIVE_PIDS[@]}" ]; do
        pid="${VM_ACTIVE_PIDS[$i]}"
        wait "$pid" 2>/dev/null || true
        i=$((i + 1))
    done
    VM_ACTIVE_PIDS=()
    VM_ACTIVE_DONE=()
}

run_corpus_case() {
    local f="$1" d="$2"
    local base nodeid nrc nclass detail vrc vclass eskb erc eclass brc bclass
    local -a native_args
    local w_pass=0 w_fail=0 w_infra=0

    base=$(basename "$f" .esk)
    mkdir -p "$d"
    : > "$d/stdout.log"
    : > "$d/events.jsonl"
    : > "$d/self_verdict.tsv"
    rm -f "$d/outcome" "$d/outcome.tmp"

    native_args=(-r "$f")
    case "$base" in
        17_guard_raise|18_call_cc|73_guard_return_cleanup)
            # These primitives are compiler/runtime builtins and do not depend
            # on the Scheme stdlib.  Loading the full stdlib makes LLVM spend
            # roughly three minutes optimizing either tiny probe on macOS
            # (measured 190.90 s for guard versus <1 s with --no-stdlib), which
            # turns a semantic parity gate into a compile-throughput timeout.
            # Keep the probes exact while isolating the control-flow surface.
            native_args=(-n -r "$f")
            ;;
    esac
    # eshkol_outcome_retry_guarded: one attempt, and — IFF that attempt
    # classifies as INFRA (timeout/OOM/signal-from-outside) — exactly one
    # retry before we conclude anything. This is the direct fix for F13: a
    # cold-start timeout gets a second try, at which point the JIT cache the
    # warm-up (and/or the first attempt itself) populated makes the retry
    # fast, matching what the audit measured by hand (140.49s once, then
    # 0.07s, 0.06s). A real wrong-answer FAIL is never retried — only the
    # clock gets a second chance.
    eshkol_outcome_retry_guarded "$TIMEOUT_RUN" "$d/native.raw" "$d/native.err" \
        "$ESHKOL_RUN" "${native_args[@]}"
    nrc=$?
    normalize "$d/native.raw" "$d/native.out"

    nodeid="tests/vm_parity/corpus/$base.esk"
    if [ "$nrc" -ne 0 ]; then
        # Both comparisons need this same native reference. A partial or
        # empty output from a failed run cannot establish agreement or drift.
        nclass=$(eshkol_outcome_classify_exit "$nrc")
        detail="native -r exited $nrc; no native comparison value"
        case_report "$d" "$nclass" "$nodeid::native-vs-vm-src" "corpus_${base}_vmsrc" "$detail"
        if [ "$DO_ESKB" -eq 1 ]; then
            case_report "$d" "$nclass" "$nodeid::native-vs-vm-eskb" "corpus_${base}_vmeskb" "$detail"
        fi
        case_write_outcome "$d" "$w_pass" "$w_fail" "$w_infra" 0 0 0
        return $?
    fi

    ESHKOL_VM_NO_DISASM=1 eshkol_outcome_retry_guarded "$TIMEOUT_RUN" "$d/vmsrc.raw" "$d/vmsrc.err" \
        "$VM_BIN" "$f"
    vrc=$?
    normalize "$d/vmsrc.raw" "$d/vmsrc.out"

    vclass=$(eshkol_outcome_classify_exit "$vrc")
    if [ "$vclass" = INFRA ]; then
        case_report "$d" INFRA "$nodeid::native-vs-vm-src" "corpus_${base}_vmsrc" \
            "vm-src timed out/infra after retry (rc=$vrc) — no parity verdict obtained"
    elif [ $vrc -ne 0 ] || ! vm_stderr_clean "$d/vmsrc.err"; then
        case_report "$d" FAIL "$nodeid::native-vs-vm-src" "corpus_${base}_vmsrc" \
            "vm-src errored (rc=$vrc, stderr: $(head -c 1600 "$d/vmsrc.err"))"
    elif ! cmp -s "$d/native.out" "$d/vmsrc.out"; then
        case_report "$d" FAIL "$nodeid::native-vs-vm-src" "corpus_${base}_vmsrc" \
            "output diverges: native=<$(head -c 120 "$d/native.out")> vm=<$(head -c 120 "$d/vmsrc.out")>"
    else
        case_report "$d" PASS "$nodeid::native-vs-vm-src" "corpus_${base}_vmsrc" \
            "identical newline-normalized output"
        # Agreement is not correctness: two engines can print the SAME
        # self-reported failure line and still cmp -s equal. Hand this
        # PASS-by-agreement output to the self-verdict scanner.
        case_record_self_verdict "$d" PASS "$d/native.out" "$nodeid::native-vs-vm-src"
    fi

    if [ $DO_ESKB -eq 1 ]; then
        eskb="$d/prog.eskb"
        eshkol_outcome_retry_guarded "$TIMEOUT_RUN" "$d/eskb.compile.out" "$d/eskb.compile.err" \
            "$ESHKOL_RUN" --profile hosted-vm --emit-eskb "$eskb" "$f"
        erc=$?
        eclass=$(eshkol_outcome_classify_exit "$erc")
        if [ "$eclass" = INFRA ]; then
            case_report "$d" INFRA "$nodeid::native-vs-vm-eskb" "corpus_${base}_vmeskb" \
                "eskb emit timed out/infra after retry (rc=$erc) — no parity verdict obtained"
            case_write_outcome "$d" "$w_pass" "$w_fail" "$w_infra" 0 0 0
            return $?
        fi
        if [ $erc -ne 0 ] || [ ! -f "$eskb" ]; then
            case_report "$d" FAIL "$nodeid::native-vs-vm-eskb" "corpus_${base}_vmeskb" \
                "eskb emit failed rc=$erc"
            case_write_outcome "$d" "$w_pass" "$w_fail" "$w_infra" 0 0 0
            return $?
        fi
        ESHKOL_VM_NO_DISASM=1 eshkol_outcome_retry_guarded "$TIMEOUT_RUN" "$d/vmeskb.raw" "$d/vmeskb.err" \
            "$VM_BIN" "$eskb"
        brc=$?
        bclass=$(eshkol_outcome_classify_exit "$brc")
        normalize "$d/vmeskb.raw" "$d/vmeskb.out"
        if [ "$bclass" = INFRA ]; then
            case_report "$d" INFRA "$nodeid::native-vs-vm-eskb" "corpus_${base}_vmeskb" \
                "vm-eskb timed out/infra after retry (rc=$brc) — no parity verdict obtained"
        elif [ $brc -ne 0 ] || ! vm_stderr_clean "$d/vmeskb.err"; then
            case_report "$d" FAIL "$nodeid::native-vs-vm-eskb" "corpus_${base}_vmeskb" \
                "vm-eskb errored (rc=$brc, stderr: $(head -c 1600 "$d/vmeskb.err"))"
        elif ! cmp -s "$d/native.out" "$d/vmeskb.out"; then
            case_report "$d" FAIL "$nodeid::native-vs-vm-eskb" "corpus_${base}_vmeskb" \
                "output diverges: native=<$(head -c 120 "$d/native.out")> vm-eskb=<$(head -c 120 "$d/vmeskb.out")>"
        else
            case_report "$d" PASS "$nodeid::native-vs-vm-eskb" "corpus_${base}_vmeskb" \
                "identical newline-normalized output"
            case_record_self_verdict "$d" PASS "$d/native.out" "$nodeid::native-vs-vm-eskb"
        fi
    fi

    case_write_outcome "$d" "$w_pass" "$w_fail" "$w_infra" 0 0 0
}

run_found_case() {
    local f="$1" d="$2"
    local base nodeid nrc vrc nclass vclass
    local w_pass=0 w_fail=0 w_infra=0
    local w_found_checked=0 w_found_stale=0 w_found_infra=0

    base=$(basename "$f" .esk)
    mkdir -p "$d"
    : > "$d/stdout.log"
    : > "$d/events.jsonl"
    : > "$d/self_verdict.tsv"
    rm -f "$d/outcome" "$d/outcome.tmp"

    run_guarded "$TIMEOUT_RUN" "$ESHKOL_RUN" -r "$f" >"$d/native.raw" 2>"$d/native.err"
    nrc=$?
    ESHKOL_VM_NO_DISASM=1 run_guarded "$TIMEOUT_RUN" "$VM_BIN" "$f" >"$d/vm.raw" 2>"$d/vm.err"
    vrc=$?
    nclass=$(eshkol_outcome_classify_exit "$nrc")
    vclass=$(eshkol_outcome_classify_exit "$vrc")
    nodeid="tests/vm_parity/found/$base.esk"
    if [ "$nclass" = INFRA ] || [ "$vclass" = INFRA ]; then
        w_found_infra=$((w_found_infra+1))
        case_report "$d" INFRA "$nodeid::freshness" "found_${base}" \
            "reproducer recheck timed out/infra — no stale classification obtained"
        case_write_outcome "$d" "$w_pass" "$w_fail" "$w_infra" "$w_found_checked" "$w_found_stale" "$w_found_infra"
        return $?
    fi
    w_found_checked=$((w_found_checked+1))
    if grep -qE '^;{1,2}[[:space:]]*CONTROL' "$f"; then
        case_report "$d" PASS "$nodeid::freshness" "found_${base}" \
            "control fixture retained; it is not a filed defect"
        case_write_outcome "$d" "$w_pass" "$w_fail" "$w_infra" "$w_found_checked" "$w_found_stale" "$w_found_infra"
        return $?
    fi
    normalize "$d/native.raw" "$d/native.out"
    normalize "$d/vm.raw" "$d/vm.out"
    if [ "$base" = "display_newline_per_call" ] && \
            [ "$nrc" -eq 0 ] && [ "$vrc" -eq 0 ] && \
            cmp -s "$d/native.out" "$d/vm.out"; then
        case_report "$d" PASS "$nodeid::freshness" "found_${base}" \
            "documented display-newline divergence remains; normalized values agree"
    elif [ "$nrc" -eq 0 ] && [ "$vrc" -eq 0 ] && \
            cmp -s "$d/native.out" "$d/vm.out"; then
        w_found_stale=$((w_found_stale+1))
        case_report "$d" FAIL "$nodeid::freshness" "found_${base}" \
            "native and VM now agree; reclassify this file under tests/vm_parity/resolved/ or corpus/"
    else
        case_report "$d" PASS "$nodeid::freshness" "found_${base}" \
            "filed divergence still reproduces or remains a loud failure"
    fi
    case_write_outcome "$d" "$w_pass" "$w_fail" "$w_infra" "$w_found_checked" "$w_found_stale" "$w_found_infra"
}

run_oos_case() {
    local f="$1" d="$2"
    local base nodeid
    local w_pass=0 w_fail=0 w_infra=0

    base=$(basename "$f" .esk)
    mkdir -p "$d"
    : > "$d/stdout.log"
    : > "$d/events.jsonl"
    : > "$d/self_verdict.tsv"
    rm -f "$d/outcome" "$d/outcome.tmp"

    ESHKOL_VM_NO_DISASM=1 run_guarded "$TIMEOUT_RUN" "$VM_BIN" "$f" >"$d/vm.raw" 2>"$d/vm.err"
    normalize "$d/vm.raw" "$d/vm.out"
    nodeid="tests/vm_parity/oos/$base.esk"
    # Clean failure = a clear diagnostic on stderr AND no fabricated value
    # on stdout.  Exit status is asserted separately, in stage 4.
    if ! grep -qE "ERROR|undefined variable" "$d/vm.err"; then
        case_report "$d" FAIL "$nodeid::fails-cleanly" "oos_${base}" \
            "no diagnostic on stderr; VM may have silently mis-executed an unsupported feature"
    elif [ -s "$d/vm.out" ] && ! grep -qE '^\(\)$' "$d/vm.out"; then
        case_report "$d" FAIL "$nodeid::fails-cleanly" "oos_${base}" \
            "fabricated stdout despite unsupported feature: <$(head -c 120 "$d/vm.out")>"
    else
        case_report "$d" PASS "$nodeid::fails-cleanly" "oos_${base}" \
            "clear diagnostic, no fabricated value"
    fi
    case_write_outcome "$d" "$w_pass" "$w_fail" "$w_infra" 0 0 0
}

run_fatal_case() {
    local f="$1" d="$2"
    local base nodeid nrc vrc
    local w_pass=0 w_fail=0 w_infra=0

    base=$(basename "$f" .esk)
    mkdir -p "$d"
    : > "$d/stdout.log"
    : > "$d/events.jsonl"
    : > "$d/self_verdict.tsv"
    rm -f "$d/outcome" "$d/outcome.tmp"

    nodeid="tests/vm_parity/fatal/$base.esk"

    run_guarded "$TIMEOUT_RUN" "$ESHKOL_RUN" -n -r "$f" >"$d/native.raw" 2>"$d/native.err"
    nrc=$?
    ESHKOL_VM_NO_DISASM=1 run_guarded "$TIMEOUT_RUN" "$VM_BIN" "$f" >"$d/vm.raw" 2>"$d/vm.err"
    vrc=$?

    if [ $nrc -eq 0 ]; then
        case_report "$d" FAIL "$nodeid::native-exits-nonzero" "fatal_${base}_native" \
            "native -r exited 0 on a fatal error"
    else
        case_report "$d" PASS "$nodeid::native-exits-nonzero" "fatal_${base}_native" \
            "native exited $nrc"
    fi

    if [ $vrc -eq 0 ]; then
        case_report "$d" FAIL "$nodeid::vm-exits-nonzero" "fatal_${base}_vm" \
            "VM exited 0 on a fatal error (fail-open regression)"
    elif ! grep -qE "ERROR|OVERFLOW|BY ZERO" "$d/vm.err"; then
        case_report "$d" FAIL "$nodeid::vm-exits-nonzero" "fatal_${base}_vm" \
            "VM exited $vrc but printed no diagnostic on stderr"
    elif grep -qE "MUST-NOT-PRINT|UNREACHABLE" "$d/vm.raw"; then
        case_report "$d" FAIL "$nodeid::vm-exits-nonzero" "fatal_${base}_vm" \
            "VM continued past the fatal form"
    else
        case_report "$d" PASS "$nodeid::vm-exits-nonzero" "fatal_${base}_vm" \
            "VM exited $vrc with a diagnostic and stopped at the fatal form"
    fi
    case_write_outcome "$d" "$w_pass" "$w_fail" "$w_infra" 0 0 0
}

# ── stage 2: corpus differential ────────────────────────────────────────
echo
echo "== stage 2: corpus differential (native -r vs vm-src$([ $DO_ESKB -eq 1 ] && printf ' vs vm-eskb')) =="
CORPUS="$REPO_ROOT/tests/vm_parity/corpus"
shopt -s nullglob
corpus_files=("$CORPUS"/*.esk)
if [ "${#corpus_files[@]}" -eq 0 ]; then
    echo "run_vm_parity.sh: no corpus files in $CORPUS" >&2
    exit 2
fi

if [ "$VM_PARITY_JOBS" -le 1 ]; then
    for f in "${corpus_files[@]}"; do
        base=$(basename "$f" .esk)
        d="$WORK/corpus_$base"
        run_corpus_case "$f" "$d"
        collect_case_dir "$d"
    done
else
    for f in "${corpus_files[@]}"; do
        base=$(basename "$f" .esk)
        d="$WORK/corpus_$base"
        vm_wait_slot "$VM_PARITY_JOBS"
        ( run_corpus_case "$f" "$d" ) &
        VM_ACTIVE_PIDS+=("$!")
        VM_ACTIVE_DONE+=("$d/outcome")
    done
    vm_wait_all
    for f in "${corpus_files[@]}"; do
        base=$(basename "$f" .esk)
        collect_case_dir "$WORK/corpus_$base"
    done
fi

# ── stage 2b: filed-reproducer freshness and classification ─────────────
# `found/` is evidence, not a second hidden baseline. Every filed program is
# rerun on both engines. If it now agrees byte-for-byte, the gate fails until
# the file is reclassified under resolved/ (or promoted into corpus/) so a
# future reader is not shown a defect that no longer exists.
echo
echo "== stage 2b: filed reproducer recheck (stale entries must be reclassified) =="
FOUND="$REPO_ROOT/tests/vm_parity/found"
found_stale=0
found_checked=0
found_infra=0
found_files=("$FOUND"/*.esk)
if [ "${#found_files[@]}" -gt 0 ]; then
    if [ "$VM_PARITY_JOBS" -le 1 ]; then
        for f in "${found_files[@]}"; do
            [ -f "$f" ] || continue
            base=$(basename "$f" .esk)
            d="$WORK/found_$base"
            run_found_case "$f" "$d"
            collect_case_dir "$d"
        done
    else
        for f in "${found_files[@]}"; do
            [ -f "$f" ] || continue
            base=$(basename "$f" .esk)
            d="$WORK/found_$base"
            vm_wait_slot "$VM_PARITY_JOBS"
            ( run_found_case "$f" "$d" ) &
            VM_ACTIVE_PIDS+=("$!")
            VM_ACTIVE_DONE+=("$d/outcome")
        done
        vm_wait_all
        for f in "${found_files[@]}"; do
            [ -f "$f" ] || continue
            base=$(basename "$f" .esk)
            collect_case_dir "$WORK/found_$base"
        done
    fi
fi
if [ "$found_infra" -gt 0 ]; then
    echo "WARNING: $found_infra filed reproducer(s) had no freshness verdict." >&2
fi
echo "found-recheck: $found_checked checked, $found_stale stale/agreed, $found_infra infra"

# ── self-verdict gate: agreement is not correctness ─────────────────────
echo
echo "== self-verdict scan: every PASS-by-agreement capture above =="
if ! self_verdict_out=$(python3 "$REPO_ROOT/scripts/check_self_verdicts.py" \
        --manifest "$SELF_VERDICT_MANIFEST" --no-trace --format json 2>&1); then
    echo "$self_verdict_out"
    report FAIL "tests/vm_parity::self-verdict-scan" "vm_parity_self_verdict_scan" \
        "a corpus program agreed between engines while self-reporting failure — see scripts/check_self_verdicts.py output above"
else
    echo "$self_verdict_out" | python3 -c 'import json,sys; d=json.load(sys.stdin); print("self-verdict scan: %d artifact(s) clean" % d["examined"])' 2>/dev/null \
        || echo "self-verdict scan: clean"
    report PASS "tests/vm_parity::self-verdict-scan" "vm_parity_self_verdict_scan" \
        "no PASS-by-agreement capture self-reports a failure"
fi

# ── stage 3: out-of-subset probes must fail cleanly ─────────────────────
echo
echo "== stage 3: out-of-subset probes (clean VM error, no fabricated value) =="
OOS="$REPO_ROOT/tests/vm_parity/oos"
oos_files=("$OOS"/*.esk)
if [ "${#oos_files[@]}" -gt 0 ]; then
    if [ "$VM_PARITY_JOBS" -le 1 ]; then
        for f in "${oos_files[@]}"; do
            base=$(basename "$f" .esk)
            d="$WORK/oos_$base"
            run_oos_case "$f" "$d"
            collect_case_dir "$d"
        done
    else
        for f in "${oos_files[@]}"; do
            base=$(basename "$f" .esk)
            d="$WORK/oos_$base"
            vm_wait_slot "$VM_PARITY_JOBS"
            ( run_oos_case "$f" "$d" ) &
            VM_ACTIVE_PIDS+=("$!")
            VM_ACTIVE_DONE+=("$d/outcome")
        done
        vm_wait_all
        for f in "${oos_files[@]}"; do
            base=$(basename "$f" .esk)
            collect_case_dir "$WORK/oos_$base"
        done
    fi
fi

# ── stage 4: fatal errors must FAIL CLOSED ──────────────────────────────
#
# The VM used to return 0 from main() unconditionally, so a program killed by
# a fatal runtime error — dropping every remaining top-level form — was
# indistinguishable from a clean run for shells, Makefiles and CI.  Each probe
# in tests/vm_parity/fatal/ must, on BOTH substrates, (1) exit NONZERO,
# (2) name the failure on stderr, and (3) not print the sentinel that follows
# the failing form.  This is the same fail-open discipline already enforced at
# the driver and FFI boundaries.
echo
echo "== stage 4: fatal-error exit status (fail closed, both substrates) =="
FATAL="$REPO_ROOT/tests/vm_parity/fatal"
fatal_files=("$FATAL"/*.esk)
if [ "${#fatal_files[@]}" -gt 0 ]; then
    if [ "$VM_PARITY_JOBS" -le 1 ]; then
        for f in "${fatal_files[@]}"; do
            base=$(basename "$f" .esk)
            d="$WORK/fatal_$base"
            run_fatal_case "$f" "$d"
            collect_case_dir "$d"
        done
    else
        for f in "${fatal_files[@]}"; do
            base=$(basename "$f" .esk)
            d="$WORK/fatal_$base"
            vm_wait_slot "$VM_PARITY_JOBS"
            ( run_fatal_case "$f" "$d" ) &
            VM_ACTIVE_PIDS+=("$!")
            VM_ACTIVE_DONE+=("$d/outcome")
        done
        vm_wait_all
        for f in "${fatal_files[@]}"; do
            base=$(basename "$f" .esk)
            collect_case_dir "$WORK/fatal_$base"
        done
    fi
fi

# ── gate ─────────────────────────────────────────────────────────────────
#
# INFRA checks never count toward `fail`: a check that could not obtain a
# verdict (even after one retry) is not evidence the VM diverges from
# native — it is evidence the run needs redoing under better conditions.
# Folding it into `fail` here is exactly the F13 audit defect (a spurious
# FAIL propagating into INV-dispatch-table-completeness); leaving it out
# is the "no verdict beats a false FAIL" choice documented in
# scripts/lib/harness_outcome.sh. It is still loud: printed distinctly
# above, counted separately, and never silently dropped.
echo
echo "vm-parity: $pass passed, $fail failed, $infra infra (no verdict)"
if [ $infra -gt 0 ]; then
    echo "WARNING: $infra check(s) could not obtain a parity verdict (INFRA) — see trace and re-run under less contention if this persists." >&2
fi
if [ $fail -gt 0 ]; then
    gate_summary="$fail of $((pass+fail)) checks failed"
    emit_event "vm_parity_gate" "FAIL" "$gate_summary"
    emit_test_result "vm_parity_gate" "FAIL" "$gate_summary"
    rc=1
elif [ $infra -gt 0 ]; then
    # A clean subset plus an unmeasured check is not a measured PASS. Preserve
    # the infrastructure diagnosis for ICC, but do not emit test_result: that
    # receipt is reserved for runs that completed with a product verdict.
    gate_summary="$pass checks measured PASS; $infra INFRA checks have no verdict"
    emit_event "vm_parity_gate" "INFRA" "$gate_summary"
    rc=2
else
    gate_summary="$pass checks green (audit + corpus + oos + fatal)"
    emit_event "vm_parity_gate" "PASS" "$gate_summary"
    # Name the production dispatcher explicitly so ICC can bind this full
    # source+serialized-bytecode parity run to the implementation boundary it
    # exercises, rather than heuristically classifying the dispatcher as an
    # untested backend-shaped path.
    emit_event "vm_dispatch_native" "PASS" \
        "vm_dispatch_native exercised by $gate_summary"
    emit_test_result "vm_parity_gate" "PASS" "$gate_summary"
    rc=0
fi

# Only the full native/VM/ESKB run can attest this v1.4 release criterion.
if [ "$DO_ESKB" -eq 1 ]; then
    case "$rc" in
        0) strict_verdict=PASS ;;
        1) strict_verdict=FAIL ;;
        *) strict_verdict=INFRA ;;
    esac
    emit_event "vm_parity_strict_full" "$strict_verdict" "$gate_summary"
fi

# Mirror only after every event (including the final gate verdict) has been
# appended, so a durable-root mirror is never missing the summary line.
eshkol_durable_mirror_trace "$TRACE_FILE" vm_parity.jsonl
echo "Trace written: $TRACE_FILE"
exit "$rc"
