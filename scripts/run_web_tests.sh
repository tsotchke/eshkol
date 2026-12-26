#!/usr/bin/env bash

# Eshkol Web/WASM Test Suite
# Tests WASM compilation and server functionality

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
eshkol_test_isolation_init "web"

# Honour $BUILD_DIR (CI passes it via the matrix); fall back to "build" for plain local runs.
BUILD_DIR="${BUILD_DIR:-build}"


SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
SERVER_BIN="$PROJECT_DIR/$BUILD_DIR/eshkol-server"
ESHKOL_RUN="$PROJECT_DIR/$BUILD_DIR/eshkol-run"
PORT="${ESHKOL_WEB_TEST_PORT:-}"
SERVER_PID=""
SERVER_LOG_TMP="$ESHKOL_TEST_TMPDIR/eshkol_server.log"

# Colors
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

# Counters
PASS=0
FAIL=0

cleanup() {
    if [ -n "$SERVER_PID" ] && kill -0 "$SERVER_PID" 2>/dev/null; then
        kill "$SERVER_PID" 2>/dev/null || true
        wait "$SERVER_PID" 2>/dev/null || true
    fi
    # Scoped to this run only. The old `rm -f /tmp/eshkol_web_test_*.tmp` glob
    # matched every concurrent run's scratch files, not just our own.
    rm -f -- "${ESHKOL_TEST_TMPDIR}"/*.tmp "$SERVER_LOG_TMP"
    eshkol_test_isolation_cleanup
}

trap cleanup EXIT

log_pass() {
    echo -e "${GREEN}✅ PASS${NC}: $1"
    ((PASS++)) || true
}

log_fail() {
    echo -e "${RED}❌ FAIL${NC}: $1"
    ((FAIL++)) || true
}

log_info() {
    echo -e "${YELLOW}INFO${NC}: $1"
}

wasm_file_is_valid() {
    local wasm_path="$1"

    if [ ! -f "$wasm_path" ]; then
        return 1
    fi

    if command -v file >/dev/null 2>&1; then
        if file "$wasm_path" | grep -q "WebAssembly"; then
            return 0
        fi
    fi

    local magic
    magic=$(od -An -tx1 -N4 "$wasm_path" 2>/dev/null)
    magic="${magic//[[:space:]]/}"
    [ "$magic" = "0061736d" ]
}

http_get() {
    local url="$1"

    if command -v curl >/dev/null 2>&1; then
        curl -s "$url"
        return
    fi

    if command -v python3 >/dev/null 2>&1; then
        python3 - "$url" <<'PY'
import sys
import urllib.error
import urllib.request

url = sys.argv[1]
req = urllib.request.Request(url, method="GET")
try:
    with urllib.request.urlopen(req) as resp:
        sys.stdout.write(resp.read().decode("utf-8", errors="replace"))
except urllib.error.HTTPError as exc:
    sys.stdout.write(exc.read().decode("utf-8", errors="replace"))
PY
        return
    fi

    if command -v wget >/dev/null 2>&1; then
        wget -qO- "$url"
        return
    fi

    return 127
}

http_post_json() {
    local url="$1"
    local json_body="$2"

    if command -v curl >/dev/null 2>&1; then
        curl -s -X POST "$url" \
            -H "Content-Type: application/json" \
            -d "$json_body"
        return
    fi

    if command -v python3 >/dev/null 2>&1; then
        python3 - "$url" "$json_body" <<'PY'
import sys
import urllib.error
import urllib.request

url = sys.argv[1]
payload = sys.argv[2].encode("utf-8")
req = urllib.request.Request(
    url,
    data=payload,
    headers={"Content-Type": "application/json"},
    method="POST",
)
try:
    with urllib.request.urlopen(req) as resp:
        sys.stdout.write(resp.read().decode("utf-8", errors="replace"))
except urllib.error.HTTPError as exc:
    sys.stdout.write(exc.read().decode("utf-8", errors="replace"))
PY
        return
    fi

    if command -v wget >/dev/null 2>&1; then
        wget -qO- \
            --header="Content-Type: application/json" \
            --post-data="$json_body" \
            "$url"
        return
    fi

    return 127
}

http_raw_request() {
    local host="$1"
    local port="$2"
    local request="$3"

    if command -v python3 >/dev/null 2>&1; then
        python3 - "$host" "$port" "$request" <<'PY'
import socket
import sys

host = sys.argv[1]
port = int(sys.argv[2])
request = sys.argv[3].encode("utf-8")

with socket.create_connection((host, port), timeout=5) as sock:
    sock.sendall(request)
    sock.shutdown(socket.SHUT_WR)
    chunks = []
    while True:
        data = sock.recv(4096)
        if not data:
            break
        chunks.append(data)

sys.stdout.write(b"".join(chunks).decode("utf-8", errors="replace"))
PY
        return
    fi

    return 127
}

candidate_port() {
    local attempt="$1"
    echo $((20000 + (($$ + attempt * 97) % 20000)))
}

start_server_on_port() {
    local port="$1"
    : > "$SERVER_LOG_TMP"
    "$SERVER_BIN" --port "$port" > "$SERVER_LOG_TMP" 2>&1 &
    SERVER_PID=$!
    sleep 2

    if kill -0 "$SERVER_PID" 2>/dev/null; then
        PORT="$port"
        return 0
    fi

    wait "$SERVER_PID" 2>/dev/null || true
    SERVER_PID=""
    return 1
}

server_bind_failed() {
    grep -qi "Failed to bind\\|Address already in use\\|Operation not permitted" "$SERVER_LOG_TMP" 2>/dev/null
}

start_server_with_retries() {
    local attempts=10
    local i port

    if [ -n "$PORT" ]; then
        start_server_on_port "$PORT"
        return $?
    fi

    for ((i = 0; i < attempts; i++)); do
        port="$(candidate_port "$i")"
        if start_server_on_port "$port"; then
            return 0
        fi
        if ! server_bind_failed; then
            return 1
        fi
    done

    return 2
}

echo "========================================="
echo "  Eshkol Web/WASM Test Suite"
echo "========================================="
echo ""

cd "$PROJECT_DIR"

# Check for required binaries
if [ ! -f "$ESHKOL_RUN" ]; then
    echo -e "${RED}Error: eshkol-run not found. Run cmake --build "$BUILD_DIR" first.${NC}"
    exit 1
fi

if [ ! -f "$SERVER_BIN" ]; then
    echo -e "${RED}Error: eshkol-server not found. Run cmake --build "$BUILD_DIR" first.${NC}"
    exit 1
fi

# ============================================
# Part 1: WASM Compilation Tests (.esk files)
# ============================================
echo "--- Part 1: WASM Compilation Tests ---"
echo ""

for test_file in "$PROJECT_DIR"/tests/web/*.esk; do
    if [ ! -f "$test_file" ]; then
        continue
    fi

    test_name=$(basename "$test_file")
    printf "Testing %-45s " "$test_name"

    # Compile to WASM
    output_wasm="$ESHKOL_TEST_TMPDIR/eshkol_web_test.wasm"
    if "$ESHKOL_RUN" "$test_file" --wasm -o "$output_wasm" 2>/dev/null; then
        # Check if WASM file was created and is valid
        if wasm_file_is_valid "$output_wasm"; then
            log_pass "WASM compilation"
        else
            log_fail "WASM file invalid"
        fi
        rm -f "$output_wasm"
    else
        log_fail "compilation failed"
    fi
done

echo ""

# ============================================
# Part 2: Server Tests
# ============================================
echo "--- Part 2: Server Tests ---"
echo ""

# Start server
if [ -n "$PORT" ]; then
    log_info "Starting eshkol-server on requested port $PORT..."
else
    log_info "Starting eshkol-server on an isolated high port..."
fi
set +e
start_server_with_retries
START_RC=$?
set -e
if [ "$START_RC" -eq 2 ]; then
    log_info "SKIP: eshkol-server bind unavailable in this environment"
    echo ""
    echo "========================================="
    echo "  Test Results Summary"
    echo "========================================="
    TOTAL=$((PASS + FAIL))
    echo -e "Total Tests:    $TOTAL"
    echo -e "${GREEN}Passed:         $PASS${NC}"
    echo -e "${RED}Failed:         $FAIL${NC}"
    echo ""
    # The skip path must not launder failures already recorded by Part 1. The
    # unconditional `exit 0` here reported success even when $FAIL was nonzero.
    if [ "$FAIL" -ne 0 ]; then
        echo -e "${RED}Server tests were skipped, but $FAIL earlier test(s) failed.${NC}"
        exit 1
    fi
    echo -e "${GREEN}WASM tests passed; server bind unavailable, server tests skipped.${NC}"
    exit 0
fi
if [ "$START_RC" -ne 0 ]; then
    log_fail "Server failed to start"
    cat "$SERVER_LOG_TMP" 2>/dev/null || true
    exit 1
fi

log_info "Server running (PID: $SERVER_PID)"
echo ""

# Test: Health Check
printf "Testing %-45s " "health endpoint"
HEALTH=$(http_get "http://localhost:$PORT/health" 2>/dev/null || echo "")
if grep -q '"status":"ok"' <<< "$HEALTH"; then
    log_pass "health check"
else
    log_fail "health check: $HEALTH"
fi

# Test: malformed Content-Length should return 400 without crashing the server
printf "Testing %-45s " "invalid Content-Length handling"
RAW_REQUEST=$'POST /compile HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: abc\r\n\r\n{"code":"(define x 1)"}'
RESULT=$(http_raw_request "127.0.0.1" "$PORT" "$RAW_REQUEST" 2>/dev/null || echo "")
if grep -q "400 Bad Request" <<< "$RESULT" && kill -0 "$SERVER_PID" 2>/dev/null; then
    log_pass "invalid Content-Length"
else
    log_fail "invalid Content-Length: $RESULT"
fi

# Test: Compile simple function
printf "Testing %-45s " "compile simple function"
RESULT=$(http_post_json "http://localhost:$PORT/compile" \
    '{"code":"(define (square x) (* x x))","session_id":"test1"}' 2>/dev/null || echo "")
if grep -q '"success":true' <<< "$RESULT"; then
    log_pass "simple compile"
else
    log_fail "simple compile: $RESULT"
fi

# Test: Compile with web externals
printf "Testing %-45s " "compile with web externals"
RESULT=$(http_post_json "http://localhost:$PORT/compile" \
    '{"code":"(extern i32 web-get-body :real web_get_body)\n(define (test) (web-get-body))","session_id":"test2"}' 2>/dev/null || echo "")
if grep -q '"success":true' <<< "$RESULT"; then
    log_pass "web externals"
else
    log_fail "web externals: $RESULT"
fi

# Test: Compile math functions
printf "Testing %-45s " "compile math functions"
RESULT=$(http_post_json "http://localhost:$PORT/compile" \
    '{"code":"(define (circle-area r) (* 3.14159 (* r r)))","session_id":"test3"}' 2>/dev/null || echo "")
if grep -q '"success":true' <<< "$RESULT"; then
    log_pass "math functions"
else
    log_fail "math functions: $RESULT"
fi

# Test: Invalid code error handling
printf "Testing %-45s " "error handling"
RESULT=$(http_post_json "http://localhost:$PORT/compile" \
    '{"code":"(define incomplete","session_id":"test4"}' 2>/dev/null || echo "")
if grep -q '"success":false' <<< "$RESULT"; then
    log_pass "error handling"
else
    log_fail "expected error for invalid code"
fi

# Test: Static file serving - index.html
printf "Testing %-45s " "static: index.html"
RESULT=$(http_get "http://localhost:$PORT/" 2>/dev/null || echo "")
if grep -q "Eshkol REPL" <<< "$RESULT"; then
    log_pass "index.html"
else
    log_fail "index.html not served"
fi

# Test: Static file serving - style.css
printf "Testing %-45s " "static: style.css"
RESULT=$(http_get "http://localhost:$PORT/style.css" 2>/dev/null || echo "")
if grep -q "Eshkol REPL Styles" <<< "$RESULT"; then
    log_pass "style.css"
else
    log_fail "style.css not served"
fi

# Test: Static file serving - eshkol-repl.js
printf "Testing %-45s " "static: eshkol-repl.js"
RESULT=$(http_get "http://localhost:$PORT/eshkol-repl.js" 2>/dev/null || echo "")
if grep -q "class EshkolRepl" <<< "$RESULT"; then
    log_pass "eshkol-repl.js"
else
    log_fail "eshkol-repl.js not served"
fi

# Test: WASM binary in response
printf "Testing %-45s " "WASM binary response"
RESULT=$(http_post_json "http://localhost:$PORT/compile" \
    '{"code":"(define x 42)","session_id":"test5"}' 2>/dev/null || echo "")
if grep -q '"wasm":"AGFzbQ' <<< "$RESULT"; then
    log_pass "WASM binary (base64)"
else
    log_fail "no valid WASM in response"
fi

# Test: Multiple definitions
printf "Testing %-45s " "multiple definitions"
RESULT=$(http_post_json "http://localhost:$PORT/compile" \
    '{"code":"(define a 1)\n(define b 2)\n(define (add x y) (+ x y))","session_id":"test6"}' 2>/dev/null || echo "")
if grep -q '"success":true' <<< "$RESULT"; then
    log_pass "multiple definitions"
else
    log_fail "multiple definitions: $RESULT"
fi

# Test: 404 handling
printf "Testing %-45s " "404 handling"
RESULT=$(http_get "http://localhost:$PORT/nonexistent" 2>/dev/null || echo "")
if grep -qi "not found\|404" <<< "$RESULT"; then
    log_pass "404 handling"
else
    log_fail "404 not handled correctly"
fi

# Test: Session ID returned
printf "Testing %-45s " "session ID in response"
RESULT=$(http_post_json "http://localhost:$PORT/compile" \
    '{"code":"(define y 0)","session_id":"mysession"}' 2>/dev/null || echo "")
if grep -q '"session_id":"mysession"' <<< "$RESULT"; then
    log_pass "session ID"
else
    log_fail "session ID not returned"
fi

echo ""

# ============================================
# Summary
# ============================================
echo "========================================="
echo "  Test Results Summary"
echo "========================================="
TOTAL=$((PASS + FAIL))
echo -e "Total Tests:    $TOTAL"
echo -e "${GREEN}Passed:         $PASS${NC}"
echo -e "${RED}Failed:         $FAIL${NC}"

if [ $TOTAL -gt 0 ]; then
    PASS_RATE=$((PASS * 100 / TOTAL))
    echo "Pass Rate:      ${PASS_RATE}%"
fi

echo ""

if [ $FAIL -eq 0 ]; then
    echo -e "${GREEN}All tests passed!${NC}"
    exit 0
else
    echo -e "${RED}Some tests failed${NC}"
    exit 1
fi
