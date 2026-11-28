"""Browser WASM driver for the Eshkol whole-language oracle.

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


def main(request=None, handler_class=None):
    if request is None:
        request = json.loads(sys.stdin.read())
    asset_dir = request["asset_dir"]
    loader = request["loader"]
    programs = request["programs"]
    project = request.get("project") or {}
    raw_bytes = bool(request.get("raw_bytes"))
    timeout_ms = int(request.get("timeout_ms", 60000))
    chrome_binary = request.get("chrome_binary")
    engine = request["browser"]

    handler = functools.partial(handler_class or QuietHandler, directory=asset_dir)
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    httpd.loader = loader
    httpd.native_reference_b64 = request.get("native_reference_b64")
    httpd.product = bool(request.get("product"))
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    base = "http://127.0.0.1:%d/" % port

    try:
        driver_override = {"edge": "ESHKOL_EDGE_WEBDRIVER", "firefox": "ESHKOL_FIREFOX_WEBDRIVER"}.get(engine)
        if engine == "safari" or (driver_override and os.getenv(driver_override)):
            run_webdriver(engine, base, programs, project, timeout_ms, raw_bytes,
                          int(request.get("launch_timeout_ms", 180000)))
            return 0
        from playwright.sync_api import sync_playwright
        with sync_playwright() as pw:
            launch = {"headless": True, "timeout": int(request.get("launch_timeout_ms", 180000))}
            browser_type = {"chrome": pw.chromium, "edge": pw.chromium, "firefox": pw.firefox, "webkit": pw.webkit}[engine]
            if engine == "chrome":
                launch["chromium_sandbox"] = True
                if chrome_binary and os.path.exists(chrome_binary):
                    launch["executable_path"] = chrome_binary
                else:
                    launch["channel"] = "chrome"
            if engine == "edge":
                binary = os.environ.get("ESHKOL_EDGE_BINARY")
                if binary:
                    launch["executable_path"] = binary
                else:
                    launch["channel"] = "msedge"
                launch["chromium_sandbox"] = True
            browser = browser_type.launch(**launch)
            context = browser.new_context()
            try:
                for program, entry in programs:
                    page = context.new_page()
                    try:
                        page.set_default_timeout(timeout_ms)
                        page.goto(base + "__oracle__", wait_until="load")
                        record = run_one(page, program, entry, project, timeout_ms, engine, raw_bytes)
                    except Exception as exc:
                        record = {"file": program, "mode": engine, "stdout": "", "stderr": str(exc),
                                  "exit": 1, "trapped": True, "unavailable": True, "elapsed_ms": None}
                    finally:
                        page.close()
                    record["browser_version"] = browser.version
                    print(json.dumps(record), flush=True)
            finally:
                context.close()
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

    def do_GET(self):
        if self.path != "/__oracle__":
            super().do_GET()
            return
        import html
        loader = html.escape(self.server.loader, quote=True)
        helper = '<script src="eshkol-webgpu.js"></script>' if self.server.product else ''
        data = (PAGE % (helper, loader, json.dumps(self.server.product), json.dumps(self.server.loader))).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, fmt, *args):
        return

    def end_headers(self):
        self.send_header("Cache-Control", "no-store" if self.path == "/__oracle__" else "private, max-age=3600, immutable")
        super().end_headers()


PAGE = """<!doctype html><meta charset="utf-8"><title>oracle</title>
%s<script src="%s"></script>
<script>
window.__eshkolRun = async function (request) {
  const bytes = [], lines = [], diagnostics = [];
  let trapped = false, exit = 0;
  const product = %s;\n  const loader = %s;\n  const options = {
    eshkolFiles: request.files,
    print: function (s) { lines.push(s); },
    printErr: function (s) { diagnostics.push(s); },
    stdout: function (b) { if (b !== undefined && b !== null) bytes.push(b); },
    noExitRuntime: true,
    onAbort: function (w) { trapped = true; diagnostics.push('WASM-ORACLE-ABORT: ' + String(w)); },
    quit: function (c, t) { if (t) throw t; }
  };
  const mod = product
      ? await EshkolWebGPU.openVm(options, null, {loader: loader})
      : await EshkolVM(options);
  try {
    const status = product
      ? await EshkolWebGPU.vmCall(mod, 'run_program_at', request.source, request.entry)
      : mod._run_program_at
      ? mod.ccall('run_program_at', 'number', ['string', 'string'], [request.source, request.entry])
      : mod.ccall('run_program', 'number', ['string'], [request.source]);
    if (!Number.isInteger(status)) throw new Error('missing guest exit status');
    exit = status;
  } catch (e) {
    if (e && e.name === 'ExitStatus' && typeof e.status === 'number') exit = e.status;
    else { trapped = true; diagnostics.push('WASM-ORACLE-EXCEPTION: ' + (e && e.message ? e.message : String(e))); }
  }
  try { mod.ccall('fflush', 'number', ['number'], [0]); } catch (e) { }
  let out = '';
  if (bytes.length) out = new TextDecoder('utf-8').decode(new Uint8Array(bytes));
  else if (lines.length) out = lines.join('\\n') + '\\n';
  const result = { invocation: product ? (mod.__eshkolAsyncify ? 'asyncify' : 'jspi') : 'raw',
                   stdout: out, stderr: diagnostics.join('\\n'), exit: trapped ? 1 : exit, trapped: trapped };
  if (request.raw_bytes) {
    const raw = Uint8Array.from(bytes);
    var binary = '';
    for (var i = 0; i < raw.length; i += 8192) {
      binary += String.fromCharCode.apply(null, raw.subarray(i, i + 8192));
    }
    result.stdout_b64 = btoa(binary);
    result.stdout_exact = bytes.length > 0 || lines.length === 0;
  }
  return result;
};
</script>
"""


def run_one(page, program, entry, project, timeout_ms, engine, raw_bytes):
    import time
    with open(program, "r", encoding="utf-8") as handle:
        source = handle.read()
    started = time.time()
    try:
        page.wait_for_function("typeof window.__eshkolRun === 'function'")
        page.evaluate("""request => {
          delete window.__eshkolResult;
          setTimeout(() => window.__eshkolRun(request).then(
            value => { window.__eshkolResult = value; },
            error => { window.__eshkolResult = {stdout:'', stderr:String(error), exit:1, trapped:true}; }
          ), 0);
        }""", {"source": source, "entry": entry, "files": project, "raw_bytes": raw_bytes})
        result = page.wait_for_function("window.__eshkolResult", timeout=timeout_ms).json_value()
    except Exception as exc:
        result = {"stdout": "", "stderr": "WASM-ORACLE-%s: %s" % (engine.upper(), exc),
                  "exit": 1, "trapped": True}
    result["file"] = program
    result["mode"] = engine
    result["elapsed_ms"] = int((time.time() - started) * 1000)
    return result


def run_webdriver(engine, base, programs, project, timeout_ms, raw_bytes, launch_timeout_ms):
    """Exercise the system browser through its local W3C automation endpoint."""
    import http.client
    import shutil
    import socket
    import subprocess
    import time

    from pathlib import Path
    if engine == "safari":
        executable = shutil.which("safaridriver")
        capabilities = {"browserName": "Safari"}
    elif engine == "edge":
        executable = os.environ["ESHKOL_EDGE_WEBDRIVER"]
        options = {"args": ["--headless=new", "--no-first-run"]}
        if os.environ.get("ESHKOL_EDGE_BINARY"):
            options["binary"] = os.environ["ESHKOL_EDGE_BINARY"]
        capabilities = {"browserName": "MicrosoftEdge", "ms:edgeOptions": options}
    else:
        executable = os.environ["ESHKOL_FIREFOX_WEBDRIVER"]
        options = {"args": ["-headless"]}
        if os.environ.get("ESHKOL_FIREFOX_BINARY"):
            options["binary"] = os.environ["ESHKOL_FIREFOX_BINARY"]
        capabilities = {"browserName": "firefox", "moz:firefoxOptions": options}
    if not executable or not Path(executable).is_file():
        raise RuntimeError(engine + " WebDriver executable is unavailable")
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]

    def request(method, path, body=None, timeout=60):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
        try:
            conn.request(method, path, body=None if body is None else json.dumps(body).encode(),
                         headers={"Content-Type": "application/json"})
            response = conn.getresponse()
            value = json.loads(response.read()).get("value")
            if response.status >= 400:
                detail = value.get("message", value) if isinstance(value, dict) else value
                raise RuntimeError(engine + " WebDriver: " + str(detail))
            return value
        finally:
            conn.close()

    session = None
    if engine == "safari":
        driver_args = [executable, "-p", str(port)]
    elif engine == "edge":
        driver_args = [executable, "--port=" + str(port)]
    else:
        driver_args = [executable, "--host", "127.0.0.1", "--port", str(port)]
    if engine == "firefox" and os.environ.get("ESHKOL_WASM_ORACLE_SCRATCH"):
        driver_args += ["--profile-root", os.environ["ESHKOL_WASM_ORACLE_SCRATCH"]]
    scratch = os.environ.get("ESHKOL_WASM_ORACLE_SCRATCH")
    if scratch:
        import tempfile
        with tempfile.NamedTemporaryFile(prefix=engine + "-webdriver-", suffix=".log",
                                         dir=scratch, delete=False) as log:
            if engine == "firefox" and os.environ.get("ESHKOL_WEBDRIVER_DEBUG") == "1":
                driver_args += ["--log", "debug"]
            driver = subprocess.Popen(driver_args, stdout=log, stderr=subprocess.STDOUT)
    else:
        driver = subprocess.Popen(driver_args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        deadline = time.monotonic() + launch_timeout_ms / 1000
        while True:
            try:
                request("GET", "/status", timeout=1)
                break
            except OSError:
                if driver.poll() is not None or time.monotonic() >= deadline:
                    raise RuntimeError(engine + " WebDriver did not start")
                time.sleep(0.25)
        created = request("POST", "/session", {"capabilities": {"alwaysMatch": capabilities}},
                          timeout=launch_timeout_ms / 1000 + 5)
        session = "/session/" + created["sessionId"]
        version = created["capabilities"].get("browserVersion")
        request("POST", session + "/timeouts", {"script": timeout_ms, "pageLoad": timeout_ms})
        budget = timeout_ms / 1000 + 10
        for program, entry in programs:
            started = time.monotonic()
            try:
                with open(program, encoding="utf-8") as stream:
                    source = stream.read()
                request("POST", session + "/url", {"url": base + "__oracle__"}, timeout=budget)
                script = (
                    "const req=arguments[0], done=arguments[arguments.length-1];"
                    "window.__eshkolRun(req).then(done, e=>done({stdout:'',stderr:String(e),"
                    "exit:1,trapped:true}));"
                )
                record = request("POST", session + "/execute/async",
                                 {"script": script, "args": [{"source": source, "entry": entry, "files": project, "raw_bytes": raw_bytes}]},
                                 timeout=budget)
                if not isinstance(record, dict) or not isinstance(record.get("exit"), int):
                    raise RuntimeError(engine + " returned an incomplete program result")
            except Exception as exc:
                record = {"stdout": "", "stderr": "WASM-ORACLE-" + engine.upper() + ": " + str(exc),
                          "exit": 1, "trapped": True}
            record.update(mode=engine, file=program, browser_version=version,
                          elapsed_ms=round((time.monotonic() - started) * 1000))
            print(json.dumps(record), flush=True)
    finally:
        if session:
            try:
                request("DELETE", session, timeout=15)
            except (OSError, RuntimeError):
                pass
        if driver.poll() is None:
            driver.terminate()
            try:
                driver.wait(timeout=15)
            except subprocess.TimeoutExpired:
                driver.kill()
                driver.wait(timeout=5)


if __name__ == "__main__":
    sys.exit(main())
