#!/usr/bin/env python3
"""Run a CMake configure command, retrying only on transient network failures.

Configure populates FetchContent git dependencies (tree-sitter and its
grammars, zlib, PCRE2, curl, yoga, Moonlab). Most of these are fetched at
depth 1 by pinned commit sha through cmake/EshkolFetchPinnedCommit.cmake
rather than a full-history clone; either way, a fetch that drops mid-transfer
fails the whole configure, and on a release run that costs a full matrix leg.
ExternalProject's own git step retries three times back to back, which does
not survive a short network outage.

This wrapper:
  * sets GIT_HTTP_LOW_SPEED_LIMIT / GIT_HTTP_LOW_SPEED_TIME (unless already
    set) so a stalled transfer aborts instead of hanging until the job
    timeout, and GIT_TERMINAL_PROMPT=0 so git never waits for input;
  * streams the command's output unchanged;
  * on a nonzero exit, retries with a growing delay ONLY when the output
    carries a known network-failure signature. Any other configure failure
    is returned at once with its own exit code.

A failed FetchContent clone leaves no completion stamp, and the git clone
step clears its source directory before cloning, so re-running configure in
the same build tree resumes from the failed dependency.

Usage
    python3 scripts/cmake_configure_retry.py [--attempts N] [--delay S] -- cmake -S . -B build ...
    python3 scripts/cmake_configure_retry.py --self-test

Copyright (C) tsotchke
SPDX-License-Identifier: MIT
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tempfile
import time
from collections import deque

NETWORK_SIGNATURES = tuple(re.compile(p, re.I) for p in (
    r"RPC failed",
    r"early EOF",
    r"unexpected disconnect while reading sideband packet",
    r"the remote end hung up unexpectedly",
    r"fetch-pack: invalid index-pack output",
    r"index-pack failed",
    r"Could not resolve host",
    r"Could not resolve proxy",
    r"Failed to connect to",
    r"Couldn't connect to server",
    r"Connection (?:timed out|reset by peer|refused)",
    r"Operation (?:too slow|timed out)",
    r"transfer closed with outstanding read data remaining",
    r"gnutls_handshake\(\) failed",
    r"GnuTLS recv error",
    r"OpenSSL SSL_(?:read|connect)",
    r"schannel: failed to receive handshake",
    r"HTTP/2 stream \d+ was not closed cleanly",
    r"The requested URL returned error: (?:429|5\d\d)",
    r"curl \d+ transfer closed",
    r"error: \d+ bytes of body are still expected",
    r"Temporary failure in name resolution",
    r"Network is unreachable",
))

GIT_ENV_DEFAULTS = {
    "GIT_HTTP_LOW_SPEED_LIMIT": "1000",  # bytes/s
    "GIT_HTTP_LOW_SPEED_TIME": "60",     # seconds below the limit before abort
    "GIT_TERMINAL_PROMPT": "0",
}

TAIL_LINES = 4000


def network_signature(text: str) -> str | None:
    for pattern in NETWORK_SIGNATURES:
        match = pattern.search(text)
        if match:
            return match.group(0)
    return None


def run_once(cmd: list[str], env: dict[str, str]) -> tuple[int, str]:
    tail: deque[str] = deque(maxlen=TAIL_LINES)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            env=env, text=True, errors="replace", bufsize=1)
    assert proc.stdout is not None
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        tail.append(line)
    return proc.wait(), "".join(tail)


def run_with_retry(cmd: list[str], attempts: int, delay: float) -> int:
    env = dict(os.environ)
    for key, value in GIT_ENV_DEFAULTS.items():
        env.setdefault(key, value)
    rc = 1
    for attempt in range(1, attempts + 1):
        rc, output = run_once(cmd, env)
        if rc == 0:
            if attempt > 1:
                print(f"cmake_configure_retry: configure succeeded on attempt {attempt}/{attempts}")
            return 0
        signature = network_signature(output)
        if signature is None:
            print(f"cmake_configure_retry: configure failed (rc={rc}) with no network-failure "
                  "signature; not retrying", file=sys.stderr)
            return rc
        if attempt == attempts:
            print(f"cmake_configure_retry: network failure persisted after {attempts} attempts "
                  f"(last signature: {signature!r})", file=sys.stderr)
            return rc
        wait = delay * attempt
        print(f"::warning::cmake configure hit a transient network failure ({signature!r}); "
              f"retrying in {wait:.0f}s (attempt {attempt + 1}/{attempts})", file=sys.stderr)
        time.sleep(wait)
    return rc


def self_test() -> bool:
    """Red/green fixtures: transient network error, persistent one, real error."""
    ok = True
    with tempfile.TemporaryDirectory(prefix="cmake-configure-retry-") as tmp:
        counter = os.path.join(tmp, "count")

        def fake(fail_times: int, message: str) -> list[str]:
            code = (
                "import sys\n"
                f"p = {counter!r}\n"
                "n = int(open(p).read()) + 1\n"
                "open(p, 'w').write(str(n))\n"
                f"if n <= {fail_times}:\n"
                f"    print({message!r}); sys.exit(1)\n"
                "print('-- Configuring done')\n"
            )
            return [sys.executable, "-c", code]

        def calls() -> int:
            with open(counter, encoding="utf-8") as handle:
                return int(handle.read())

        cases = (
            ("transient clone drop recovers",
             fake(1, "error: RPC failed; curl 92 HTTP/2 stream 5 was not closed cleanly\n"
                     "fatal: early EOF\nCMake Error: Failed to clone repository"), 0, 2),
            ("persistent network failure gives up after N attempts",
             fake(99, "fatal: unable to access 'https://github.com/x.git/': "
                      "Could not resolve host: github.com"), 1, 3),
            ("real configure failure is not retried",
             fake(99, "CMake Error at CMakeLists.txt:10 (message):\n  LLVM 21 not found"), 1, 1),
            # cmake/EshkolFetchPinnedCommit.cmake's depth-1 `git fetch` wraps
            # a dropped transfer in a CMake FATAL_ERROR; the network
            # signature must still be found inside that wrapper text.
            ("depth-1 pinned-commit fetch drop recovers",
             fake(1, "CMake Error at cmake/EshkolFetchPinnedCommit.cmake:120 (message):\n"
                     "  EshkolFetchPinnedCommit: git fetch of\n"
                     "  cd5b087cd9f45ca6d93ab1954f6b7c8534f324d2 from\n"
                     "  https://github.com/tree-sitter/tree-sitter.git failed:\n\n"
                     "  error: RPC failed; curl 28 Operation too slow. Less than 1000 bytes/sec "
                     "transferred for over 60 seconds\n  fatal: early EOF\n"
                     "  fatal: fetch-pack: invalid index-pack output"), 0, 2),
            # A hash/identity mismatch is a real error (the pinned sha did
            # not materialize), not a transient network symptom -- it must
            # be reported once, with no retry.
            ("checked-out HEAD mismatch is not retried",
             fake(99, "CMake Error at cmake/EshkolFetchPinnedCommit.cmake:150 (message):\n"
                      "  EshkolFetchPinnedCommit: checked-out HEAD 'deadbeef' does not match the "
                      "pinned revision 'cd5b087cd9f45ca6d93ab1954f6b7c8534f324d2' for "
                      "https://github.com/tree-sitter/tree-sitter.git -- refusing to use this "
                      "checkout"), 1, 1),
        )
        for label, cmd, want_rc, want_calls in cases:
            with open(counter, "w", encoding="utf-8") as handle:
                handle.write("0")
            rc = run_with_retry(cmd, attempts=3, delay=0)
            got = calls()
            passed = (rc == 0) == (want_rc == 0) and got == want_calls
            print(f"self-test: {'PASS' if passed else 'FAIL'} - {label} (rc={rc}, attempts={got})")
            ok = ok and passed
        env_probe = [sys.executable, "-c",
                     "import os,sys; sys.exit(0 if os.environ.get('GIT_HTTP_LOW_SPEED_TIME') else 1)"]
        passed = run_with_retry(env_probe, attempts=1, delay=0) == 0
        print(f"self-test: {'PASS' if passed else 'FAIL'} - git low-speed abort is configured")
        ok = ok and passed
    return ok


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    cmd: list[str] = []
    if "--" in argv:
        split = argv.index("--")
        argv, cmd = argv[:split], argv[split + 1:]
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--attempts", type=int, default=int(os.environ.get("ESHKOL_CONFIGURE_ATTEMPTS", "4")))
    parser.add_argument("--delay", type=float, default=float(os.environ.get("ESHKOL_CONFIGURE_RETRY_DELAY", "30")))
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)
    if args.self_test:
        return 0 if self_test() else 1
    if not cmd:
        parser.error("give the configure command after --")
    if args.attempts < 1:
        parser.error("--attempts must be at least 1")
    return run_with_retry(cmd, args.attempts, args.delay)


if __name__ == "__main__":
    raise SystemExit(main())
