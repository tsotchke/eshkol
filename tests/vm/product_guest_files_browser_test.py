"""Check the public browser VM's private files against an actual native ONNX export."""
import argparse
import base64
import contextlib
import html
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests/fuzz"))
import browser_wasm_driver as driver

CONTRACT = Path(__file__).with_name("product_guest_files_contract.js")


class GuestFilesPage(driver.QuietHandler):
    def do_GET(self):
        if self.path == "/__guest_files__.js":
            body, mime = CONTRACT.read_bytes(), "text/javascript"
        elif self.path == "/__oracle__":
            loader = html.escape(self.server.loader, quote=True)
            ref = json.dumps(self.server.native_reference_b64)
            body = f"""<!doctype html><script src="eshkol-webgpu.js"></script>
<script src="{loader}"></script><script src="__guest_files__.js"></script>
<script>
window.__eshkolRun = async () => {{
  const reference = Uint8Array.from(atob({ref}), c => c.charCodeAt(0));
  const open = options => EshkolWebGPU.openVm({{print() {{}}, printErr() {{}}, ...options}}, null,
                                               {{loader: {json.dumps(self.server.loader)}}});
  const stdout = await checkProductGuestFiles(open, EshkolWebGPU.vmCall, reference, true);
  return {{stdout, stderr: '', exit: 0, trapped: false}};
}};
</script>""".encode("utf-8")
            mime = "text/html; charset=utf-8"
        else:
            return super().do_GET()
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", required=True, type=Path)
    parser.add_argument("--wasm", required=True, type=Path)
    parser.add_argument("--evidence-dir", required=True, type=Path)
    parser.add_argument("--browser", required=True, action="append", choices=("chrome", "edge", "firefox", "safari", "webkit"))
    args = parser.parse_args()
    args.evidence_dir.mkdir(parents=True, exist_ok=True)
    evidence = Path(tempfile.mkdtemp(prefix="browser-guest-files-", dir=args.evidence_dir.resolve()))
    loader = args.wasm.resolve()
    source = evidence / "reference.esk"
    source.write_text('(begin (define row (make-tensor (list 2 2) 1.25)) '
                      '(if (onnx-export-tensor "model.onnx" row) (display "exported") (error "native export failed")))\n')
    with (evidence / "native.log").open("wb") as log:
        subprocess.run([str(args.native.resolve()), "-r", str(source)], cwd=evidence,
                       stdout=log, stderr=subprocess.STDOUT, timeout=180, check=True)
    reference = (evidence / "model.onnx").read_bytes()
    if not reference:
        raise ValueError("native serializer produced no bytes")
    results = []
    for engine in args.browser:
        path = evidence / (engine + ".jsonl")
        request = {"asset_dir": str(loader.parent), "loader": loader.name,
                   "programs": [[str(CONTRACT), CONTRACT.name]], "product": True,
                   "browser": engine, "timeout_ms": 120000,
                   "native_reference_b64": base64.b64encode(reference).decode("ascii")}
        with path.open("w", encoding="utf-8") as log, contextlib.redirect_stdout(log):
            code = driver.main(request, GuestFilesPage)
        records = [json.loads(line) for line in path.read_text().splitlines()]
        ok = code == 0 and len(records) == 1 and records[0].get("exit") == 0 and (
            records[0].get("stdout") == "PASS: guest text, binary, port, late imports, workspace lifetime and native ONNX bytes")
        results.append({"browser": engine, "passed": ok, "details": str(path)})
    print(json.dumps(results), flush=True)
    return 0 if all(item["passed"] for item in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
