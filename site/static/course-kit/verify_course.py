#!/usr/bin/env python3
"""
Shared Eshkol Course Backbone — Parameterized Playwright WASM CI Verifier.
Verifies any Eshkol course built on the standard data/runs/*.json contract:
  1. Full reference pass sweep (all exercises)
  2. Real-student sweep (strips (answer ...) self-tests from focus)
  3. Full bare-literal anti-spoof sweep (submits 999999 to every exercise; 0 leaks allowed)

Example:
  python3 verify_course.py --site-dir /path/to/site --runs-dir /path/to/site/data/runs --limit 40
"""
import argparse
import http.server
import json
import os
import pathlib
import socketserver
import threading
import time
from playwright.sync_api import sync_playwright


def strip_answer_forms(src: str) -> str:
    forms, i, n = [], 0, len(src)
    while i < n:
        while i < n and src[i] in " \t\r\n":
            i += 1
        if i >= n:
            break
        if src[i] == ";":
            while i < n and src[i] != "\n":
                i += 1
            continue
        if src[i] == "(":
            start, depth, in_str = i, 0, False
            while i < n:
                ch = src[i]
                if in_str:
                    if ch == "\\":
                        i += 2
                        continue
                    if ch == '"':
                        in_str = False
                else:
                    if ch == '"':
                        in_str = True
                    elif ch == ";":
                        while i < n and src[i] != "\n":
                            i += 1
                        continue
                    elif ch == "(":
                        depth += 1
                    elif ch == ")":
                        depth -= 1
                        if depth == 0:
                            i += 1
                            form = src[start:i]
                            if not form.lstrip().startswith("(answer "):
                                forms.append(form)
                            break
                i += 1
        else:
            start = i
            while i < n and src[i] not in " \t\r\n()":
                i += 1
            forms.append(src[start:i])
    return "\n".join(forms) + "\n"


def parse_num(s: str) -> float:
    s = s.strip()
    if "/" in s and not s.startswith("("):
        a, b = s.split("/", 1)
        return float(a) / float(b)
    return float(s)


def matches(exp: str, obs: str) -> bool:
    exp, obs = exp.strip(), obs.strip()
    if exp.startswith("~"):
        g, r = exp[1:].split("/", 1)
        try:
            return abs(parse_num(obs) - float(g)) <= float(r)
        except Exception:
            return False
    return obs == exp or (exp.isdigit() and obs == exp + ".0")


def run_batch(pg, cases, worker_path: str, concurrency: int):
    return pg.evaluate(
        """async ({cases, workerPath, concurrency}) => {
            const out = new Array(cases.length);
            let idx = 0;
            async function one(c) {
                return await new Promise((resolve) => {
                    const w = new Worker(workerPath);
                    const t = setTimeout(() => { w.terminate(); resolve({id:c.id, status:-1, obs:'TIMEOUT', err:'', exp:c.exp}); }, 12000);
                    w.onmessage = (e) => {
                        clearTimeout(t); w.terminate();
                        const raw = e.data.out || '';
                        const obs = raw.includes('SICP observation\\n') ? raw.split('SICP observation\\n').pop().trim() : raw.trim();
                        resolve({id:c.id, status:e.data.status, obs, err:(e.data.err||'').slice(0,120), exp:c.exp});
                    };
                    w.postMessage({source: c.payload, maxBytes: 262144});
                });
            }
            async function loop() { while (idx < cases.length) { const i = idx++; out[i] = await one(cases[i]); } }
            await Promise.all(Array.from({length: concurrency}, loop));
            return out;
        }""",
        {"cases": cases, "workerPath": worker_path, "concurrency": concurrency},
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Shared Eshkol Course Backbone WASM CI verifier")
    ap.add_argument("--site-dir", required=True, help="Root directory served over HTTP")
    ap.add_argument("--runs-dir", required=True, help="Directory containing exercise *.json files")
    ap.add_argument("--worker", default="/vm-worker.js", help="Worker URL path under --site-dir")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="Optional max exercises to check (0 = all)")
    args = ap.parse_args()

    site_dir = pathlib.Path(args.site_dir).resolve()
    runs_dir = pathlib.Path(args.runs_dir).resolve()
    files = sorted(runs_dir.glob("*.json"))
    if args.limit > 0:
        files = files[: args.limit]

    class Handler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *a, **kw):
            super().__init__(*a, directory=str(site_dir), **kw)
        def guess_type(self, path):
            return "application/wasm" if path.endswith(".wasm") else super().guess_type(path)
        def log_message(self, *a):
            pass

    socketserver.ThreadingTCPServer.allow_reuse_address = True
    srv = socketserver.ThreadingTCPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    ref_cases, stu_cases, spoof_cases = [], [], []
    for p in files:
        d = json.loads(p.read_text(encoding="utf-8"))
        exp = (d.get("expected") or "").strip()
        base = (
            ";;__ESHKOL_CHECK__\n"
            ";;__BEFORE__\n" + (d.get("before") or "") + "\n"
            ";;__AFTER__\n" + (d.get("after") or "") + "\n"
            ";;__PROBE__\n" + (d.get("probe") or "") + "\n"
            ";;__USER__\n"
        )
        ref_cases.append({"id": p.stem, "exp": exp, "payload": base + (d.get("focus") or "") + "\n"})
        stu = strip_answer_forms(d.get("focus") or "").strip()
        if stu:
            stu_cases.append({"id": p.stem, "exp": exp, "payload": base + stu + "\n"})
        spoof_cases.append({"id": p.stem, "exp": exp, "payload": base + "999999\n"})

    t0 = time.time()
    channel = os.environ.get("PLAYWRIGHT_CHANNEL") or None
    launch_kw = {"headless": True}
    if channel:
        launch_kw["channel"] = channel

    with sync_playwright() as p:
        b = p.chromium.launch(**launch_kw)
        pg = b.new_page()
        pg.goto(f"http://127.0.0.1:{port}/robots.txt", wait_until="domcontentloaded")
        ref_res = run_batch(pg, ref_cases, args.worker, args.concurrency)
        stu_res = run_batch(pg, stu_cases, args.worker, args.concurrency)
        spoof_res = run_batch(pg, spoof_cases, args.worker, args.concurrency)
        b.close()

    ref_fails = [r for r in ref_res if not (r["status"] == 0 and matches(r["exp"], r["obs"]))]
    stu_fails = [r for r in stu_res if not (r["status"] == 0 and matches(r["exp"], r["obs"]))]
    spoof_leaks = [r for r in spoof_res if r["status"] == 0 and matches(r["exp"], r["obs"])]

    print(
        f"ESHKOL COURSE BACKBONE GATE ({time.time() - t0:.1f}s): "
        f"ref={len(ref_res) - len(ref_fails)}/{len(ref_res)} | "
        f"student={len(stu_res) - len(stu_fails)}/{len(stu_res)} | "
        f"anti-spoof={len(spoof_res) - len(spoof_leaks)}/{len(spoof_res)} rejected"
    )
    for label, arr in [("REF_FAIL", ref_fails), ("STU_FAIL", stu_fails), ("SPOOF_LEAK", spoof_leaks)]:
        for x in arr[:10]:
            print(f"  {label} {x['id']}: st={x['status']} obs={x['obs'][:40]!r} exp={x['exp'][:30]!r}")
    return 0 if (not ref_fails and not stu_fails and not spoof_leaks) else 1


if __name__ == "__main__":
    os._exit(main())
