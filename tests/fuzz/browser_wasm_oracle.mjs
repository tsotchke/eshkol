#!/usr/bin/env node
/*
 * browser_wasm_oracle.mjs — reusable WebAssembly execution oracle for the
 * whole-language differential suite.
 *
 * Two execution modes, one output contract:
 *
 *   node mode (default)
 *     Loads the Emscripten factory in `site/static/eshkol-vm.js` inside this
 *     Node process and drives its `run_program` export once per program. The
 *     bytes captured are produced by the bytecode VM's own C `display`/`write`
 *     code compiled to WebAssembly, so they are a genuine product of WASM
 *     execution rather than a JavaScript re-implementation of Eshkol's
 *     formatting.
 *
 *   chrome mode (--chrome)
 *     Serves the directory holding `eshkol-vm.js` + `eshkol-vm.wasm` over an
 *     ephemeral loopback HTTP server and executes every program inside real
 *     headless Google Chrome, driven by Playwright. Playwright is available on
 *     this host through its Python binding, so chrome mode shells out to a
 *     small embedded Python driver (written to a caller-owned temporary
 *     directory, never a shared scratch location) and reads back the same
 *     JSON-Lines records this script emits natively. That keeps a single oracle
 *     entry point for both the fast Node lane and the real-browser lane.
 *
 * Usage:
 *   browser_wasm_oracle.mjs --wasm <eshkol-vm.js> [options] PROGRAM.esk...
 *
 * Options:
 *   --wasm PATH       Emscripten loader JS (its sibling .wasm is used).
 *   --chrome          Execute in real headless Google Chrome via Playwright.
 *   --browser ENGINE  Execute in Chrome, Firefox or WebKit (chrome|firefox|webkit).
 *   --project PATH    JSON map of virtual file paths to source text for this invocation.
 *   --chrome-binary P Chrome executable (default: the macOS app bundle path,
 *                     overridable with ESHKOL_CHROME_BINARY).
 *   --python P        Python interpreter that can import playwright.
 *   --timeout MS      Per-program wall clock budget (default 60000).
 *   --jsonl           Emit one JSON record per program (default when more than
 *                     one program is given, or with --jsonl).
 *   --quiet           Suppress the program's stderr passthrough in single mode.
 *
 * Single-program, non-jsonl mode mirrors a plain interpreter invocation: the
 * program's stdout goes to stdout, its diagnostics to stderr, and the exit
 * status is the program's own `(exit N)` status (0 for a normal fall-off-the-
 * end run), or 1 when the WASM run genuinely trapped.
 *
 * Record schema (one JSON object per line, --jsonl):
 *   {"file": str, "mode": "node"|"chrome"|"firefox"|"webkit", "stdout": str, "stderr": str,
 *    "exit": int, "trapped": bool, "elapsed_ms": int}
 *
 * Copyright (C) Tsotchke Corporation. MIT License.
 */
'use strict';

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import process from 'node:process';
import { createRequire } from 'node:module';
import { spawnSync } from 'node:child_process';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(HERE, '..', '..');

const DEFAULT_TIMEOUT_MS = 60000;
const DEFAULT_CHROME =
  process.env.ESHKOL_CHROME_BINARY ||
  '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';

function usage(message) {
  if (message) process.stderr.write(`WASM-ORACLE-USAGE: ${message}\n`);
  process.stderr.write(
    'usage: browser_wasm_oracle.mjs --wasm <eshkol-vm.js> [--chrome] ' +
      '[--chrome-binary P] [--python P] [--timeout MS] [--jsonl] PROGRAM.esk...\n');
  process.exit(2);
}

function parseArgs(argv) {
  const opts = {
    wasm: null,
    browser: null,
    project: null,
    chromeBinary: DEFAULT_CHROME,
    python: process.env.ESHKOL_PYTHON || 'python3',
    timeout: DEFAULT_TIMEOUT_MS,
    jsonl: false,
    quiet: false,
    programs: [],
  };
  for (let i = 0; i < argv.length; i += 1) {
    const a = argv[i];
    const need = (name) => {
      i += 1;
      if (i >= argv.length) usage(`${name} needs a value`);
      return argv[i];
    };
    if (a === '--wasm') opts.wasm = need('--wasm');
    else if (a === '--project') opts.project = need('--project');
    else if (a === '--chrome') opts.browser = 'chrome';
    else if (a === '--browser') {
      opts.browser = need('--browser');
      if (!['chrome', 'firefox', 'webkit'].includes(opts.browser)) usage('unknown browser ' + opts.browser);
    }
    else if (a === '--chrome-binary') opts.chromeBinary = need('--chrome-binary');
    else if (a === '--python') opts.python = need('--python');
    else if (a === '--timeout') opts.timeout = parseInt(need('--timeout'), 10);
    else if (a === '--jsonl') opts.jsonl = true;
    else if (a === '--quiet') opts.quiet = true;
    else if (a === '--help' || a === '-h') usage(null);
    else if (a.startsWith('--')) usage(`unknown option ${a}`);
    else opts.programs.push(a);
  }
  if (!opts.wasm) usage('--wasm is required');
  if (!opts.programs.length) usage('at least one program is required');
  if (!Number.isFinite(opts.timeout) || opts.timeout <= 0) usage('--timeout must be positive');
  if (opts.project) {
    opts.project = JSON.parse(fs.readFileSync(opts.project, 'utf8'));
    if (opts.project === null || Array.isArray(opts.project) || typeof opts.project !== 'object' ||
        !Object.values(opts.project).every((source) => typeof source === 'string')) {
      usage('--project must name a JSON object mapping paths to source strings');
    }
  }
  return opts;
}

function guestEntryName(file) {
  const relative = path.relative(REPO_ROOT, file);
  const entry = relative.startsWith('..' + path.sep) ? path.basename(file) : relative;
  return entry.split(path.sep).join('/');
}

// ───────────────────────────── node lane ─────────────────────────────

const require_ = createRequire(import.meta.url);

function loadFactory(modulePath) {
  const resolved = path.resolve(modulePath);
  if (!fs.existsSync(resolved)) {
    throw new Error(`WASM loader not present: ${path.basename(resolved)}`);
  }
  const factory = require_(resolved);
  return { factory, dir: path.dirname(resolved) };
}

/*
 * One fresh module instance per program: the VM keeps global state (interned
 * symbols, the heap, parameter objects), so reusing an instance would let one
 * program's state leak into the next and silently weaken every comparison the
 * differential suite makes. The factory itself is loaded once and reused,
 * which is where nearly all of the load cost sits.
 */
async function runOneNode(factory, dir, file, timeoutMs, project) {
  const source = fs.readFileSync(file, 'utf8');
  const bytes = [];
  const lines = [];
  const diagnostics = [];
  let trapped = false;
  const started = Date.now();

  const moduleArgs = {
    eshkolFiles: project || {},
    print: (s) => lines.push(s),
    printErr: (s) => diagnostics.push(s),
    // Emscripten line-buffers `print`; Eshkol's `display` may leave a line
    // unterminated, so the raw FS byte stream is preferred when present.
    stdout: (byte) => { if (byte !== undefined && byte !== null) bytes.push(byte); },
    locateFile: (p) => path.join(dir, p),
    noExitRuntime: true,
    onAbort: (what) => { trapped = true; diagnostics.push(`WASM-ORACLE-ABORT: ${String(what)}`); },
    quit: (_code, toThrow) => { if (toThrow) throw toThrow; },
  };

  let mod;
  try {
    mod = await withTimeout(factory(moduleArgs), timeoutMs, 'instantiation');
  } catch (e) {
    return {
      file, mode: 'node', stdout: '', stderr: `WASM-ORACLE-LOAD: ${describe(e)}`,
      exit: 1, trapped: true, elapsed_ms: Date.now() - started,
    };
  }

  let exit = 0;
  try {
    const status = mod._run_program_at
      ? mod.ccall('run_program_at', 'number', ['string', 'string'], [source, guestEntryName(file)])
      : mod.ccall('run_program', 'number', ['string'], [source]);
    if (Number.isInteger(status)) exit = status;
  } catch (e) {
    // libc exit() unwinds into JS as ExitStatus; that is Emscripten's normal
    // clean-exit mechanism, exit 0 included, and is not a trap.
    if (e && e.name === 'ExitStatus' && typeof e.status === 'number') exit = e.status;
    else { trapped = true; diagnostics.push(`WASM-ORACLE-EXCEPTION: ${describe(e)}`); }
  }
  try { mod.ccall('fflush', 'number', ['number'], [0]); } catch (_) { /* optional */ }

  const stdout = bytes.length
    ? Buffer.from(bytes).toString('utf8')
    : (lines.length ? `${lines.join('\n')}\n` : '');
  return {
    file,
    mode: 'node',
    stdout,
    stderr: diagnostics.join('\n'),
    exit: trapped ? 1 : exit,
    trapped,
    elapsed_ms: Date.now() - started,
  };
}

function describe(e) {
  if (!e) return String(e);
  if (e.message) return String(e.message);
  return String(e);
}

function withTimeout(promise, ms, label) {
  let timer = null;
  const guard = new Promise((_, reject) => {
    timer = setTimeout(() => reject(new Error(`timed out after ${ms}ms during ${label}`)), ms);
  });
  return Promise.race([promise, guard]).finally(() => { if (timer) clearTimeout(timer); });
}

// ──────────────────────────── chrome lane ────────────────────────────

const BROWSER_DRIVER_PY = String.raw`
"""Headless Chrome WASM driver for the Eshkol whole-language oracle.

Reads one JSON request object from stdin:
  {"asset_dir": str, "loader": str, "programs": [str, ...],
   "timeout_ms": int, "chrome_binary": str}
Writes one JSON-Lines record per program to stdout, matching the schema the
JavaScript oracle emits, then exits 0. Any set-up failure is reported as a
single JSON object with an "oracle_error" key and a non-zero exit status.
"""
import functools
import http.server
import json
import os
import sys
import threading


def main():
    request = json.loads(sys.stdin.read())
    asset_dir = request["asset_dir"]
    loader = request["loader"]
    programs = request["programs"]
    project = request.get("project") or {}
    timeout_ms = int(request.get("timeout_ms", 60000))
    chrome_binary = request.get("chrome_binary")
    engine = request["browser"]

    try:
        from playwright.sync_api import sync_playwright
    except Exception as exc:  # pragma: no cover - environment dependent
        json.dump({"oracle_error": "playwright import failed: %s" % exc}, sys.stdout)
        sys.stdout.write("\n")
        return 3

    handler = functools.partial(QuietHandler, directory=asset_dir)
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    base = "http://127.0.0.1:%d/" % port

    try:
        with sync_playwright() as pw:
            launch = {"headless": True}
            browser_type = {"chrome": pw.chromium, "firefox": pw.firefox, "webkit": pw.webkit}[engine]
            if engine == "chrome":
                launch["chromium_sandbox"] = True
                if chrome_binary and os.path.exists(chrome_binary):
                    launch["executable_path"] = chrome_binary
                else:
                    launch["channel"] = "chrome"
            browser = browser_type.launch(**launch)
            try:
                for program, entry in programs:
                    record = run_one(browser, base, loader, program, entry, project, timeout_ms, engine)
                    sys.stdout.write(json.dumps(record) + "\n")
                    sys.stdout.flush()
            finally:
                browser.close()
    except Exception as exc:
        json.dump({"oracle_error": "%s lane unavailable: %s" % (engine, exc)}, sys.stdout)
        sys.stdout.write("\n")
        return 4
    finally:
        httpd.shutdown()
        httpd.server_close()
    return 0


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    # Emscripten's streaming instantiation path requires the exact media type;
    # without it the browser falls back to buffering the whole image, which
    # still works but is slower and noisier. Declaring the type here (rather
    # than appending a second header later) is what the browser actually reads.
    extensions_map = dict(
        http.server.SimpleHTTPRequestHandler.extensions_map,
        **{".wasm": "application/wasm", ".js": "text/javascript"})

    def log_message(self, fmt, *args):
        return

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()


PAGE = """<!doctype html><meta charset="utf-8"><title>oracle</title>
<script src="eshkol-vm-modules.js"></script>
<script src="%s"></script>
<script>
window.__eshkolRun = async function (request) {
  const bytes = [], lines = [], diagnostics = [];
  let trapped = false, exit = 0;
  const mod = await EshkolVM({
    eshkolFiles: request.files,
    print: function (s) { lines.push(s); },
    printErr: function (s) { diagnostics.push(s); },
    stdout: function (b) { if (b !== undefined && b !== null) bytes.push(b); },
    noExitRuntime: true,
    onAbort: function (w) { trapped = true; diagnostics.push('WASM-ORACLE-ABORT: ' + String(w)); },
    quit: function (c, t) { if (t) throw t; }
  });
  try {
    const status = mod._run_program_at
      ? mod.ccall('run_program_at', 'number', ['string', 'string'], [request.source, request.entry])
      : mod.ccall('run_program', 'number', ['string'], [request.source]);
    if (Number.isInteger(status)) exit = status;
  } catch (e) {
    if (e && e.name === 'ExitStatus' && typeof e.status === 'number') exit = e.status;
    else { trapped = true; diagnostics.push('WASM-ORACLE-EXCEPTION: ' + (e && e.message ? e.message : String(e))); }
  }
  try { mod.ccall('fflush', 'number', ['number'], [0]); } catch (e) { }
  let out = '';
  if (bytes.length) out = new TextDecoder('utf-8').decode(new Uint8Array(bytes));
  else if (lines.length) out = lines.join('\\n') + '\\n';
  return { stdout: out, stderr: diagnostics.join('\\n'), exit: trapped ? 1 : exit, trapped: trapped };
};
</script>
"""


def run_one(browser, base, loader, program, entry, project, timeout_ms, engine):
    import time
    with open(program, "r", encoding="utf-8") as handle:
        source = handle.read()
    started = time.time()
    page = browser.new_page()
    try:
        page.set_default_timeout(timeout_ms)
        page.route(
            "**/__oracle__",
            lambda route: route.fulfill(
                status=200, content_type="text/html", body=PAGE % loader),
        )
        page.goto(base + "__oracle__", wait_until="load")
        page.wait_for_function("typeof window.__eshkolRun === 'function'")
        result = page.evaluate("request => window.__eshkolRun(request)",
                               {"source": source, "entry": entry, "files": project})
    except Exception as exc:
        result = {"stdout": "", "stderr": "WASM-ORACLE-%s: %s" % (engine.upper(), exc),
                  "exit": 1, "trapped": True}
    finally:
        page.close()
    result["file"] = program
    result["mode"] = engine
    result["elapsed_ms"] = int((time.time() - started) * 1000)
    return result


if __name__ == "__main__":
    sys.exit(main())
`;

function runBrowser(opts) {
  const loaderPath = path.resolve(opts.wasm);
  const assetDir = path.dirname(loaderPath);
  // Deliberately NOT a system temporary directory: this host wipes those on
  // every boot, so every intermediate this suite writes lives under the
  // repository's ignored scratch root instead.
  const scratchRoot = process.env.ESHKOL_WASM_ORACLE_SCRATCH ||
    path.join(REPO_ROOT, '.scratch', 'wasm-oracle');
  fs.mkdirSync(scratchRoot, { recursive: true });
  const tmp = fs.mkdtempSync(path.join(scratchRoot, 'run-'));
  const driver = path.join(tmp, 'chrome_wasm_driver.py');
  fs.writeFileSync(driver, BROWSER_DRIVER_PY, 'utf8');
  const request = JSON.stringify({
    asset_dir: assetDir,
    loader: path.basename(loaderPath),
    programs: opts.programs.map((p) => [path.resolve(p), guestEntryName(path.resolve(p))]),
    project: opts.project,
    timeout_ms: opts.timeout,
    chrome_binary: opts.chromeBinary,
    browser: opts.browser,
  });
  // `-I` keeps the interpreter from importing anything out of the driver's own
  // directory; the driver is the only file there and takes its input on stdin.
  const proc = spawnSync(opts.python, ['-I', driver], {
    input: request,
    encoding: 'utf8',
    maxBuffer: 256 * 1024 * 1024,
    timeout: opts.timeout * (opts.programs.length + 2) + 120000,
  });
  fs.rmSync(tmp, { recursive: true, force: true });
  const records = [];
  let oracleError = null;
  for (const line of (proc.stdout || '').split('\n')) {
    const t = line.trim();
    if (!t) continue;
    let obj;
    try { obj = JSON.parse(t); } catch (_) { continue; }
    if (obj.oracle_error) oracleError = obj.oracle_error;
    else records.push(obj);
  }
  const detail = oracleError || (proc.stderr || '').trim().split('\\n').slice(-3).join(' ') ||
    (proc.error && proc.error.message) || 'missing or duplicate browser record';
  const byFile = new Map();
  for (const record of records) {
    if (record.mode !== opts.browser || typeof record.file !== 'string') continue;
    const key = path.resolve(record.file);
    byFile.set(key, byFile.has(key) ? null : record);
  }
  return opts.programs.map((p) => {
    const file = path.resolve(p);
    return byFile.get(file) || {
      file, mode: opts.browser, stdout: '',
      stderr: 'WASM-ORACLE-' + opts.browser.toUpperCase() + '-UNAVAILABLE: ' + detail,
      exit: 1, trapped: true, unavailable: true, elapsed_ms: 0,
    };
  });
}

// ───────────────────────────── entry point ─────────────────────────────

async function main() {
  const opts = parseArgs(process.argv.slice(2));
  const jsonl = opts.jsonl || opts.programs.length > 1;
  let records;

  if (opts.browser) {
    records = runBrowser(opts);
  } else {
    let loaded;
    try {
      loaded = loadFactory(opts.wasm);
    } catch (e) {
      const stderr = `WASM-ORACLE-LOAD: ${describe(e)}`;
      records = opts.programs.map((p) => ({
        file: path.resolve(p), mode: 'node', stdout: '', stderr,
        exit: 1, trapped: true, unavailable: true, elapsed_ms: 0,
      }));
      emit(records, jsonl, opts);
      process.exit(jsonl ? 0 : 1);
      return;
    }
    records = [];
    for (const p of opts.programs) {
      records.push(await runOneNode(loaded.factory, loaded.dir, path.resolve(p), opts.timeout, opts.project));
    }
  }

  emit(records, jsonl, opts);
  if (jsonl) process.exit(0);
  process.exit(records[0] ? records[0].exit : 1);
}

function emit(records, jsonl, opts) {
  if (jsonl) {
    for (const r of records) process.stdout.write(`${JSON.stringify(r)}\n`);
    return;
  }
  const r = records[0];
  if (r.stdout) process.stdout.write(r.stdout);
  if (r.stderr && !opts.quiet) process.stderr.write(`${r.stderr}\n`);
}

main().catch((e) => {
  process.stderr.write(`WASM-ORACLE-FATAL: ${describe(e)}\n`);
  process.exit(1);
});
