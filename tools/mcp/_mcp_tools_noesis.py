"""Modular mixin extracted from tools/mcp/eshkol_mcp_server.py."""

from __future__ import annotations

from ._mcp_runtime import *  # noqa: F401,F403
from ._mcp_runtime import (
    _attach_error_code,
    _binary_not_found_error,
    _clamp_timeout,
    _decode_bounded,
    _default_repo_root,
    _extract_esk_symbols,
    _make_sandbox_preexec,
    _normalize_newlines,
    _run_subprocess,
    _run_subprocess_raw,
    _split_top_level_forms,
    _strip_scheme_line_comment,
    _validate_json_schema,
)

class _McpToolsNoesisMixin:
    def _resolve_allowed_mesh_hosts(self) -> List[str]:
        """Resolve allowlisted computer_mesh hosts without hardcoding private hostnames."""
        hosts: List[str] = list(DEFAULT_MESH_HOSTS)
        env_hosts = self.env.get("ESHKOL_MESH_HOSTS", "")
        if env_hosts.strip():
            for raw in env_hosts.split(","):
                name = raw.strip()
                if name and _RE_SAFE_HOST.match(name) and name not in hosts:
                    hosts.append(name)
            return hosts

        # Optional live discovery from `mesh nodes --json` if available on PATH.
        mesh_bin = shutil.which("mesh", path=self.env.get("PATH", ""))
        if mesh_bin:
            res = _run_subprocess(
                [mesh_bin, "nodes", "--json"],
                timeout_sec=3.0,
                cwd=self.repo_root,
                env=self.env,
            )
            if not res["timed_out"] and res["exit_code"] == 0 and res["stdout"].strip():
                try:
                    data = json.loads(res["stdout"])
                    items = data.get("nodes", data) if isinstance(data, dict) else data
                    if isinstance(items, list):
                        for item in items:
                            name = (
                                item.get("name") or item.get("id")
                                if isinstance(item, dict)
                                else (item if isinstance(item, str) else "")
                            )
                            if isinstance(name, str) and _RE_SAFE_HOST.match(name) and name not in hosts:
                                hosts.append(name)
                except ValueError:
                    pass
        return hosts

    def tool_eshkol_mesh_exec(self, args: Dict[str, Any]) -> Dict[str, Any]:
        host = args.get("host")
        allowed_hosts = self._resolve_allowed_mesh_hosts()
        if not isinstance(host, str) or not _RE_SAFE_HOST.match(host) or host not in allowed_hosts:
            return {
                "ok": False,
                "error": "invalid_argument",
                "error_code": E_INVALID_ARGS,
                "message": (
                    f"Host '{host}' is not allowlisted. Allowed hosts: {', '.join(allowed_hosts)}. "
                    "Configure additional enrolled hosts via ESHKOL_MESH_HOSTS or `mesh nodes`."
                ),
            }
        action = args.get("action")
        if action not in ALLOWED_MESH_ACTIONS:
            return {
                "ok": False,
                "error": "invalid_argument",
                "error_code": E_INVALID_ARGS,
                "message": f"Action '{action}' is not allowlisted. Allowed actions: {', '.join(ALLOWED_MESH_ACTIONS)}.",
            }

        timeout_s = _clamp_timeout(args.get("timeout_s"))
        try:
            max_memory_mb = int(args.get("max_memory_mb", DEFAULT_MESH_MEMORY_MB))
        except (TypeError, ValueError):
            return {
                "ok": False,
                "error": "invalid_argument",
                "error_code": E_INVALID_ARGS,
                "message": f"'max_memory_mb' must be an integer between {MIN_MESH_MEMORY_MB} and {MAX_MESH_MEMORY_MB}.",
            }
        max_memory_mb = max(MIN_MESH_MEMORY_MB, min(MAX_MESH_MEMORY_MB, max_memory_mb))
        dry_run = bool(args.get("dry_run", False))

        source = args.get("source")
        if action in ("eval", "vm_parity", "gpu_emit", "benchmark"):
            if not isinstance(source, str) or not source.strip():
                return {
                    "ok": False,
                    "error": "invalid_argument",
                    "error_code": E_INVALID_ARGS,
                    "message": f"'source' must be a non-empty string for action='{action}'.",
                }

        engine = str(args.get("engine") or "jit")
        if engine not in ("jit", "aot", "vm"):
            return {
                "ok": False,
                "error": "invalid_argument",
                "error_code": E_INVALID_ARGS,
                "message": f"Unsupported engine '{engine}'. Expected jit, aot, or vm.",
            }
        backend = str(args.get("backend") or "wgsl")
        if backend not in GPU_BACKEND_FLAGS:
            return {
                "ok": False,
                "error": "invalid_argument",
                "error_code": E_INVALID_ARGS,
                "message": f"Unsupported GPU backend '{backend}'.",
            }
        try:
            iterations = int(args.get("iterations", 3))
        except (TypeError, ValueError):
            return {
                "ok": False,
                "error": "invalid_argument",
                "error_code": E_INVALID_ARGS,
                "message": "'iterations' must be an integer.",
            }
        iterations = max(1, min(MAX_BENCHMARK_ITERATIONS, iterations))

        remote_repo_dir = str(args.get("remote_repo_dir") or "eshkol").strip()
        if not _RE_SAFE_REMOTE_PATH.match(remote_repo_dir) or ".." in remote_repo_dir:
            return {
                "ok": False,
                "error": "invalid_argument",
                "error_code": E_INVALID_ARGS,
                "message": "'remote_repo_dir' contains disallowed characters.",
            }

        timestamp_utc = datetime.now(timezone.utc).isoformat()
        limits = {"timeout_s": timeout_s, "max_memory_mb": max_memory_mb}

        # Build strict allowlisted command representation (never arbitrary user shell strings).
        if host == "local":
            planned_cmd: List[str] = ["local-dispatch", action]
            transport = "local"
        else:
            b64_src = base64.b64encode((source or "").encode("utf-8")).decode("ascii")
            if action == "probe":
                remote_argv = [
                    "uname -srm && command -v eshkol-run eshkol-vm-standalone eshkol-gpu-emit python3 || true"
                ]
            elif action == "compiler_version":
                remote_argv = ["eshkol-run --version"]
            elif action == "eval":
                if engine == "vm":
                    remote_argv = [
                        f"python3 -c 'import base64,os,subprocess,tempfile; "
                        f"f=tempfile.NamedTemporaryFile(suffix=\".esk\",delete=False); "
                        f"f.write(base64.b64decode(\"{b64_src}\")); f.close(); "
                        f"e=dict(os.environ, ESHKOL_VM_NO_DISASM=\"1\"); "
                        f"raise SystemExit(subprocess.call([\"eshkol-vm-standalone\", f.name], env=e))'"
                    ]
                else:
                    remote_argv = [
                        f"python3 -c 'import base64,subprocess,tempfile; "
                        f"f=tempfile.NamedTemporaryFile(suffix=\".esk\",delete=False); "
                        f"f.write(base64.b64decode(\"{b64_src}\")); f.close(); "
                        f"raise SystemExit(subprocess.call([\"eshkol-run\", \"-r\", f.name]))'"
                    ]
            elif action == "vm_parity":
                remote_argv = [
                    f"python3 -c 'import base64,json,os,subprocess,tempfile; "
                    f"f=tempfile.NamedTemporaryFile(suffix=\".esk\",delete=False); "
                    f"f.write(base64.b64decode(\"{b64_src}\")); f.close(); "
                    f"a=subprocess.run([\"eshkol-run\",\"-r\",f.name],capture_output=True,text=True); "
                    f"e=dict(os.environ, ESHKOL_VM_NO_DISASM=\"1\"); "
                    f"b=subprocess.run([\"eshkol-vm-standalone\",f.name],capture_output=True,text=True,env=e); "
                    f"print(json.dumps({{\"parity\": a.stdout==b.stdout and a.returncode==b.returncode, "
                    f"\"native_rc\": a.returncode, \"vm_rc\": b.returncode}}))'"
                ]
            elif action == "gpu_emit":
                cli_flag, _, _ = GPU_BACKEND_FLAGS[backend]
                remote_argv = [
                    f"python3 -c 'import base64,subprocess,tempfile; "
                    f"f=tempfile.NamedTemporaryFile(suffix=\".esk\",delete=False); "
                    f"f.write(base64.b64decode(\"{b64_src}\")); f.close(); "
                    f"raise SystemExit(subprocess.call([\"eshkol-gpu-emit\", \"{cli_flag}\", f.name]))'"
                ]
            else:  # benchmark
                remote_argv = [
                    f"python3 -c 'import base64,json,subprocess,tempfile,time; "
                    f"f=tempfile.NamedTemporaryFile(suffix=\".esk\",delete=False); "
                    f"f.write(base64.b64decode(\"{b64_src}\")); f.close(); "
                    f"ts=[]; "
                    f"[ts.append((lambda t0:(subprocess.run([\"eshkol-run\",\"-r\",f.name],capture_output=True),round((time.monotonic()-t0)*1000,2))[1])(time.monotonic())) for _ in range({iterations})]; "
                    f"print(json.dumps({{\"iterations\": {iterations}, \"timings_ms\": ts}}))'"
                ]
            planned_cmd = [
                "ssh",
                "-o",
                "BatchMode=yes",
                "-o",
                "ConnectTimeout=5",
                host,
                *remote_argv,
            ]
            transport = "ssh"

        provenance: Dict[str, Any] = {
            "host": host,
            "local_hostname": socket.gethostname(),
            "local_platform": platform.platform(),
            "transport": transport,
            "timestamp_utc": timestamp_utc,
            "limits": limits,
            "remote_repo_dir": remote_repo_dir if host != "local" else str(self.repo_root),
        }

        if dry_run:
            return {
                "ok": True,
                "dry_run": True,
                "host": host,
                "action": action,
                "planned_command": planned_cmd,
                "provenance": provenance,
            }

        start = time.monotonic()
        if host == "local":
            if action == "probe":
                info = self.tool_eshkol_toolchain_info({})
                mesh_cli = shutil.which("mesh", path=self.env.get("PATH", ""))
                result_data: Dict[str, Any] = {
                    "ok": True,
                    "hostname": socket.gethostname(),
                    "platform": platform.platform(),
                    "machine": platform.machine(),
                    "cpu_count": os.cpu_count(),
                    "python_version": platform.python_version(),
                    "mesh_cli": mesh_cli,
                    "binaries": info.get("binaries", {}),
                }
            elif action == "compiler_version":
                run_bin, searched = self.discovery.find_eshkol_run()
                if run_bin is None:
                    err = _binary_not_found_error("eshkol-run", searched)
                    err["provenance"] = provenance
                    return err
                res = _run_subprocess(
                    [str(run_bin), "--version"],
                    timeout_sec=timeout_s,
                    cwd=self.repo_root,
                    env=self.env,
                    sandbox=True,
                    max_memory_mb=max_memory_mb,
                )
                ok = (not res["timed_out"]) and (res["exit_code"] == 0)
                result_data = {
                    "ok": ok,
                    "binary": str(run_bin),
                    "version": (res["stdout"] or res["stderr"]).strip(),
                    **res,
                }
            elif action == "eval":
                result_data = self.tool_eshkol_eval({
                    "source": source,
                    "mode": engine,
                    "timeout_sec": timeout_s,
                })
            elif action == "vm_parity":
                result_data = self.tool_eshkol_vm_parity({
                    "source": source,
                    "timeout_sec": timeout_s,
                })
            elif action == "gpu_emit":
                result_data = self.tool_eshkol_gpu_emit({
                    "source": source,
                    "backend": backend,
                    "timeout_sec": timeout_s,
                })
            else:  # benchmark
                result_data = self.tool_eshkol_benchmark({
                    "source": source,
                    "iterations": iterations,
                    "timeout_sec": timeout_s,
                })

            out_ok = bool(result_data.get("ok", False))
            payload: Dict[str, Any] = {
                "ok": out_ok,
                "dry_run": False,
                "host": host,
                "action": action,
                "provenance": provenance,
                "result": result_data,
                "elapsed_ms": round((time.monotonic() - start) * 1000.0, 2),
            }
            if not out_ok:
                payload["error"] = result_data.get("error") or "mesh_exec_failed"
                if result_data.get("error_code"):
                    payload["error_code"] = result_data["error_code"]
            return payload

        # Remote host execution over allowlisted SSH command.
        ssh_bin = shutil.which("ssh", path=self.env.get("PATH", ""))
        if not ssh_bin:
            err = _binary_not_found_error("ssh", ["PATH:ssh"])
            err["host"] = host
            err["action"] = action
            err["provenance"] = provenance
            return err

        planned_cmd[0] = ssh_bin
        res = _run_subprocess(
            planned_cmd,
            timeout_sec=timeout_s,
            cwd=self.repo_root,
            env=self.env,
        )
        ok = (not res["timed_out"]) and (res["exit_code"] == 0)
        payload = {
            "ok": ok,
            "dry_run": False,
            "host": host,
            "action": action,
            "planned_command": planned_cmd,
            "provenance": provenance,
            "result": res,
            "elapsed_ms": round((time.monotonic() - start) * 1000.0, 2),
        }
        if not ok:
            payload["error"] = "timeout" if res["timed_out"] else "remote_exec_failed"
            payload["error_code"] = E_TIMEOUT if res["timed_out"] else E_ORACLE_FAILURE
        return payload

    def _analyze_backend_pass(self, pass_path: Path) -> Dict[str, Any]:
        text = pass_path.read_text(encoding="utf-8", errors="replace")
        lines = text.splitlines()
        case_tokens = re.findall(r"\bcase\s+([A-Z][A-Z0-9_]{2,})\s*:", text)
        fn_names = re.findall(
            r"(?:llvm::Value\s*\*|void|bool|int|double|size_t)\s+([A-Za-z_][A-Za-z0-9_:]{2,})\s*\(",
            text,
        )
        branch_count = len(re.findall(r"\b(?:if|switch|case)\b", text))

        lower_name = pass_path.name.lower()
        lower_text = text.lower()
        scores: Dict[str, int] = {
            "ad_higher_order": (
                (5 if "autodiff" in lower_name else 0)
                + lower_text.count("dual")
                + lower_text.count("tape")
                + lower_text.count("derivative")
                + lower_text.count("gradient")
            ),
            "oalr_closures": (
                (5 if ("memory" in lower_name or "function" in lower_name or "binding" in lower_name) else 0)
                + lower_text.count("arena")
                + lower_text.count("closure")
                + lower_text.count("escape")
                + lower_text.count("capture")
            ),
            "r7rs_continuations": (
                (5 if "control_flow" in lower_name else 0)
                + lower_text.count("call/cc")
                + lower_text.count("continuation")
                + lower_text.count("dynamic-wind")
                + lower_text.count("guard")
            ),
            "tensor_broadcast": (
                (5 if ("tensor" in lower_name or "blas" in lower_name or "gpu" in lower_name) else 0)
                + lower_text.count("tensor")
                + lower_text.count("broadcast")
                + lower_text.count("matmul")
                + lower_text.count("stride")
            ),
            "sf64_numerics": (
                (5 if ("arithmetic" in lower_name or "complex" in lower_name) else 0)
                + lower_text.count("rational")
                + lower_text.count("bignum")
                + lower_text.count("complex")
                + lower_text.count("exact")
            ),
            "vm_tail_calls": (
                (5 if ("vm" in lower_name or "call_apply" in lower_name) else 0)
                + lower_text.count("tail")
                + lower_text.count("op_call")
                + lower_text.count("bytecode")
                + lower_text.count("stack")
            ),
        }
        inferred = max(scores.items(), key=lambda kv: (kv[1], kv[0]))[0]
        if scores[inferred] == 0:
            inferred = "vm_tail_calls"

        # Deduplicated top trigger patterns.
        triggers: List[str] = []
        for tok in case_tokens + fn_names:
            if tok not in triggers:
                triggers.append(tok)
            if len(triggers) >= 24:
                break

        return {
            "pass_file": str(pass_path.relative_to(self.repo_root).as_posix()),
            "line_count": len(lines),
            "branch_count": branch_count,
            "case_label_count": len(case_tokens),
            "extracted_triggers": triggers,
            "domain_scores": scores,
            "inferred_domain": inferred,
        }

    def _synthesize_frontier_candidates(
        self,
        domain: str,
        count: int,
        seed: int,
        triggers: List[str],
    ) -> List[Dict[str, Any]]:
        rng = random.Random(seed)
        candidates: List[Dict[str, Any]] = []
        trig_subset = triggers[:4]

        for idx in range(count):
            a = rng.randint(2, 9)
            b = rng.randint(1, 7)
            c = rng.randint(2, 5)
            x0 = round(rng.uniform(0.5, 2.5), 2)

            if domain == "ad_higher_order":
                templates = [
                    (
                        "nested_derivative_composition",
                        f"(define (f x) (+ (* {a} x x x) (* {b} x x) (* {c} x) 1))\n"
                        f"(define df (derivative f))\n"
                        f"(define d2f (derivative df))\n"
                        f"(display (list (f {x0}) (df {x0}) (d2f {x0})))\n(newline)\n",
                    ),
                    (
                        "closure_captured_ad",
                        f"(define (make-poly k) (lambda (x) (+ (* k x x) (* {b} x) {c})))\n"
                        f"(define g (make-poly {a}))\n"
                        f"(define dg (derivative g))\n"
                        f"(display (+ (g {x0}) (dg {x0})))\n(newline)\n",
                    ),
                    (
                        "branching_ad_piecewise",
                        f"(define (h x) (if (> x 0.0) (* {a} x x) (* (- {b}) x x x)))\n"
                        f"(display (list ((derivative h) {x0}) ((derivative h) (- {x0}))))\n(newline)\n",
                    ),
                    (
                        "product_chain_ad",
                        f"(define (p x) (* (+ (* {a} x) {b}) (+ (* x x) {c})))\n"
                        f"(display ((derivative p) {x0}))\n(newline)\n",
                    ),
                ]
            elif domain == "oalr_closures":
                templates = [
                    (
                        "escaping_closure_chain",
                        f"(define (make-adder k) (lambda (y) (+ k y)))\n"
                        f"(define (compose f g) (lambda (x) (f (g x))))\n"
                        f"(define h (compose (make-adder {a}) (make-adder {b})))\n"
                        f"(display (h {c}))\n(newline)\n",
                    ),
                    (
                        "arena_list_closure_capture",
                        f"(define (build-closures n acc)\n"
                        f"  (if (= n 0) acc\n"
                        f"      (build-closures (- n 1) (cons (lambda (x) (+ x n {a})) acc))))\n"
                        f"(define fs (build-closures {c + 2} '()))\n"
                        f"(display (map (lambda (f) (f {b})) fs))\n(newline)\n",
                    ),
                    (
                        "mutable_capture_counter",
                        f"(define (make-counter start step)\n"
                        f"  (let ((v start))\n"
                        f"    (lambda () (set! v (+ v step)) v)))\n"
                        f"(define ctr (make-counter {a} {b}))\n"
                        f"(display (list (ctr) (ctr) (ctr)))\n(newline)\n",
                    ),
                    (
                        "nested_letrec_escape",
                        f"(define (make-pair-ops k)\n"
                        f"  (letrec ((inc (lambda (x) (+ x k)))\n"
                        f"           (dbl (lambda (x) (inc (inc x)))))\n"
                        f"    (cons inc dbl)))\n"
                        f"(define ops (make-pair-ops {a}))\n"
                        f"(display (+ ((car ops) {b}) ((cdr ops) {c})))\n(newline)\n",
                    ),
                ]
            elif domain == "r7rs_continuations":
                templates = [
                    (
                        "callcc_early_exit",
                        f"(define (search-sum xs limit)\n"
                        f"  (call/cc (lambda (exit)\n"
                        f"    (let loop ((rest xs) (acc 0))\n"
                        f"      (cond ((null? rest) acc)\n"
                        f"            ((> (+ acc (car rest)) limit) (exit (- acc)))\n"
                        f"            (else (loop (cdr rest) (+ acc (car rest)))))))))\n"
                        f"(display (search-sum (list {a} {b} {c} 20 30) {a + b + 1}))\n(newline)\n",
                    ),
                    (
                        "nested_callcc_compose",
                        f"(define res (+ {a} (call/cc (lambda (k1)\n"
                        f"  (* {b} (call/cc (lambda (k2) (k1 (+ {c} (k2 {a}))))))))))\n"
                        f"(display res)\n(newline)\n",
                    ),
                    (
                        "dynamic_wind_unwind",
                        f"(define log '())\n"
                        f"(define v (call/cc (lambda (esc)\n"
                        f"  (dynamic-wind\n"
                        f"    (lambda () (set! log (cons 'in log)))\n"
                        f"    (lambda () (esc (+ {a} {b})))\n"
                        f"    (lambda () (set! log (cons 'out log)))))))\n"
                        f"(display (list v (length log)))\n(newline)\n",
                    ),
                    (
                        "exception_guard_recovery",
                        f"(define r (guard (exn ((number? exn) (+ exn {a})) (else -1))\n"
                        f"  (if (> {a} 0) (raise {b}) {c})))\n"
                        f"(display r)\n(newline)\n",
                    ),
                ]
            elif domain == "tensor_broadcast":
                templates = [
                    (
                        "vector_dot_and_scale",
                        f"(define v1 (vector {a}.0 {b}.0 {c}.0))\n"
                        f"(define v2 (vector {b}.0 {c}.0 {a}.0))\n"
                        f"(define (dot u w)\n"
                        f"  (let loop ((i 0) (acc 0.0))\n"
                        f"    (if (= i (vector-length u)) acc\n"
                        f"        (loop (+ i 1) (+ acc (* (vector-ref u i) (vector-ref w i)))))))\n"
                        f"(display (dot v1 v2))\n(newline)\n",
                    ),
                    (
                        "matrix_row_broadcast_sum",
                        f"(define rows (list (vector {a} {b} {c}) (vector {b} {c} {a})))\n"
                        f"(define bias (vector 1 2 3))\n"
                        f"(define (add-row r b)\n"
                        f"  (let ((n (vector-length r)) (out (make-vector (vector-length r) 0)))\n"
                        f"    (let loop ((i 0))\n"
                        f"      (if (= i n) out\n"
                        f"          (begin (vector-set! out i (+ (vector-ref r i) (vector-ref b i))) (loop (+ i 1)))))))\n"
                        f"(display (map (lambda (r) (vector-ref (add-row r bias) 1)) rows))\n(newline)\n",
                    ),
                    (
                        "prefix_scan_vector",
                        f"(define v (vector {a} {b} {c} {a + b}))\n"
                        f"(let loop ((i 1))\n"
                        f"  (when (< i (vector-length v))\n"
                        f"    (vector-set! v i (+ (vector-ref v (- i 1)) (vector-ref v i)))\n"
                        f"    (loop (+ i 1))))\n"
                        f"(display (vector-ref v 3))\n(newline)\n",
                    ),
                    (
                        "tensor_reshape_reduce",
                        f"(define data (list {a} {b} {c} (+ {a} 1) (+ {b} 1) (+ {c} 1)))\n"
                        f"(define (sum-sq xs) (apply + (map (lambda (z) (* z z)) xs)))\n"
                        f"(display (sum-sq data))\n(newline)\n",
                    ),
                ]
            elif domain == "sf64_numerics":
                templates = [
                    (
                        "exact_rational_cancellation",
                        f"(define r (+ (/ {a} {b + 1}) (/ {c} {a + 2}) (- (/ {a} {b + 1}))))\n"
                        f"(display r)\n(newline)\n",
                    ),
                    (
                        "mixed_exact_inexact_tower",
                        f"(define e (+ (* {a} {b}) (/ {c} 2)))\n"
                        f"(define f (+ e 0.25))\n"
                        f"(display (list (exact? e) (inexact? f) f))\n(newline)\n",
                    ),
                    (
                        "compensated_horner_eval",
                        f"(define (horner coeffs x)\n"
                        f"  (let loop ((cs coeffs) (acc 0.0))\n"
                        f"    (if (null? cs) acc (loop (cdr cs) (+ (* acc x) (car cs))))))\n"
                        f"(display (horner (list {a}.0 (- {b}.0) {c}.0 1.0) {x0}))\n(newline)\n",
                    ),
                    (
                        "integer_overflow_boundary",
                        f"(define (pow-int base exp)\n"
                        f"  (let loop ((e exp) (acc 1))\n"
                        f"    (if (= e 0) acc (loop (- e 1) (* acc base)))))\n"
                        f"(display (pow-int {a + 1} {c + 4}))\n(newline)\n",
                    ),
                ]
            else:  # vm_tail_calls
                templates = [
                    (
                        "mutual_tco_even_odd",
                        f"(define (my-even? n) (if (= n 0) #t (my-odd? (- n 1))))\n"
                        f"(define (my-odd? n) (if (= n 0) #f (my-even? (- n 1))))\n"
                        f"(display (list (my-even? {a * 100}) (my-odd? {b * 100 + 1})))\n(newline)\n",
                    ),
                    (
                        "deep_accumulator_tco",
                        f"(define (sum-down n acc)\n"
                        f"  (if (= n 0) acc (sum-down (- n 1) (+ acc n))))\n"
                        f"(display (sum-down {a * 200} {b}))\n(newline)\n",
                    ),
                    (
                        "higher_order_tail_dispatch",
                        f"(define (trampoline f n x)\n"
                        f"  (if (= n 0) x (trampoline f (- n 1) (f x))))\n"
                        f"(display (trampoline (lambda (v) (+ v {c})) {a * 50} {b}))\n(newline)\n",
                    ),
                    (
                        "varargs_tail_apply",
                        f"(define (foldl-tail fn init xs)\n"
                        f"  (if (null? xs) init (foldl-tail fn (fn init (car xs)) (cdr xs))))\n"
                        f"(display (foldl-tail + 0 (list {a} {b} {c} {a + b} {b + c})))\n(newline)\n",
                    ),
                ]

            strat, src = templates[idx % len(templates)]
            cand_sha = hashlib.sha256(src.encode("utf-8")).hexdigest()
            candidates.append({
                "id": f"{domain}_{seed}_{idx}",
                "domain": domain,
                "strategy": strat,
                "triggers_targeted": trig_subset,
                "source": src,
                "sha256": cand_sha,
            })
        return candidates

    def tool_eshkol_frontier_propose(self, args: Dict[str, Any]) -> Dict[str, Any]:
        pass_file_arg = args.get("pass_file")
        domain_arg = args.get("domain")
        if domain_arg is not None and domain_arg not in ALLOWED_FRONTIER_DOMAINS:
            return {
                "ok": False,
                "error": "invalid_argument",
                "error_code": E_INVALID_ARGS,
                "message": f"Unsupported domain '{domain_arg}'. Allowed: {', '.join(ALLOWED_FRONTIER_DOMAINS)}.",
            }
        try:
            count = int(args.get("count", 4))
        except (TypeError, ValueError):
            return {
                "ok": False,
                "error": "invalid_argument",
                "error_code": E_INVALID_ARGS,
                "message": f"'count' must be an integer 1..{MAX_FRONTIER_CANDIDATES}.",
            }
        if count < 1 or count > MAX_FRONTIER_CANDIDATES:
            return {
                "ok": False,
                "error": "invalid_argument",
                "error_code": E_INVALID_ARGS,
                "message": f"'count' must be between 1 and {MAX_FRONTIER_CANDIDATES}.",
            }
        try:
            seed = int(args.get("seed", 42))
        except (TypeError, ValueError):
            return {
                "ok": False,
                "error": "invalid_argument",
                "error_code": E_INVALID_ARGS,
                "message": "'seed' must be an integer.",
            }
        run_emi = bool(args.get("run_emi", False))
        verify_mode = str(args.get("verify") or "none")
        if verify_mode not in ("none", "eval", "vm_parity"):
            return {
                "ok": False,
                "error": "invalid_argument",
                "error_code": E_INVALID_ARGS,
                "message": "'verify' must be one of none, eval, vm_parity.",
            }
        timeout_sec = _clamp_timeout(args.get("timeout_sec"))

        pass_analysis: Optional[Dict[str, Any]] = None
        extracted_triggers: List[str] = []
        if pass_file_arg is not None:
            if not isinstance(pass_file_arg, str) or not pass_file_arg.strip():
                return {
                    "ok": False,
                    "error": "invalid_argument",
                    "error_code": E_INVALID_ARGS,
                    "message": "'pass_file' must be a non-empty path string.",
                }
            cand_path = Path(pass_file_arg.strip()).expanduser()
            resolved = cand_path.resolve() if cand_path.is_absolute() else (self.repo_root / cand_path).resolve()
            backend_root = (self.repo_root / "lib" / "backend").resolve()
            if not str(resolved).startswith(str(backend_root) + os.sep):
                return {
                    "ok": False,
                    "error": "path_not_allowed",
                    "error_code": E_INVALID_ARGS,
                    "message": "'pass_file' must resolve inside lib/backend/.",
                }
            if not resolved.is_file():
                return {
                    "ok": False,
                    "error": "file_not_found",
                    "error_code": E_INVALID_ARGS,
                    "message": f"Compiler pass file not found: {resolved}",
                }
            pass_analysis = self._analyze_backend_pass(resolved)
            extracted_triggers = list(pass_analysis["extracted_triggers"])

        domain = str(domain_arg or (pass_analysis["inferred_domain"] if pass_analysis else "ad_higher_order"))
        candidates = self._synthesize_frontier_candidates(domain, count, seed, extracted_triggers)

        emi_mutators = (
            ("orion", mutate_orion),
            ("athena", mutate_athena),
            ("hermes", mutate_hermes),
        )
        verified_count = 0
        divergences_found = 0
        for idx, cand in enumerate(candidates):
            if run_emi:
                m_name, m_fn = emi_mutators[idx % len(emi_mutators)]
                try:
                    m_res = m_fn(cand["source"], seed=seed + idx)
                    cand["emi_variant"] = {
                        "strategy": m_name,
                        "mutated_source": m_res.mutated_source,
                        "mutations_applied": m_res.mutations_applied,
                    }
                except Exception as exc:
                    cand["emi_variant"] = {
                        "strategy": m_name,
                        "error": str(exc),
                    }

            if verify_mode == "eval":
                v_res = self.tool_eshkol_eval({
                    "source": cand["source"],
                    "mode": "jit",
                    "timeout_sec": timeout_sec,
                })
                cand["verification"] = v_res
                verified_count += 1
                if not v_res.get("ok", False):
                    divergences_found += 1
            elif verify_mode == "vm_parity":
                v_res = self.tool_eshkol_vm_parity({
                    "source": cand["source"],
                    "timeout_sec": timeout_sec,
                })
                cand["verification"] = v_res
                verified_count += 1
                if not v_res.get("parity", False):
                    divergences_found += 1

        return {
            "ok": True,
            "domain": domain,
            "seed": seed,
            "pass_analysis": pass_analysis,
            "candidates": candidates,
            "summary": {
                "total_candidates": len(candidates),
                "emi_enabled": run_emi,
                "verify_mode": verify_mode,
                "verified_count": verified_count,
                "divergences_found": divergences_found,
            },
        }

    # ------------------------------------------------------------------
    # v2.3 Predictive Compiler World-Model & Active-Inference Tools
    # ------------------------------------------------------------------

    def _world_model_calibrator(
        self,
        args: Dict[str, Any],
        *,
        alpha: float = 0.1,
    ) -> WorldModelCalibrator:
        custom = args.get("world_model_path")
        if isinstance(custom, str) and custom.strip():
            path = Path(custom.strip()).expanduser()
        else:
            path = self.repo_root / ".icc" / "ratchet" / "world_model_predictions.jsonl"
        return WorldModelCalibrator(path, alpha=alpha)

    def tool_eshkol_predict_impact(self, args: Dict[str, Any]) -> Dict[str, Any]:
        changed = args.get("changed_paths")
        if not isinstance(changed, list):
            return {
                "ok": False,
                "error": "invalid_args",
                "error_code": E_INVALID_ARGS,
                "message": "changed_paths must be a list of repository-relative file paths.",
            }
        query_icc = bool(args.get("query_icc", False))
        log_pred = bool(args.get("log_prediction", True))
        icc_bin: Optional[str] = None
        if query_icc:
            found_icc, _ = self.locator.find_icc()
            icc_bin = str(found_icc) if found_icc is not None else None
        calibrator = self._world_model_calibrator(args) if log_pred else None
        return predict_impact(
            [str(p) for p in changed],
            repo_root=self.repo_root,
            icc_bin=icc_bin,
            query_icc=query_icc,
            calibrator=calibrator,
        )

    def tool_eshkol_predict_abstract(self, args: Dict[str, Any]) -> Dict[str, Any]:
        source = args.get("source")
        if not isinstance(source, str) or not source.strip():
            return {
                "ok": False,
                "error": "invalid_args",
                "error_code": E_INVALID_ARGS,
                "message": "source must be a non-empty Eshkol S-expression string.",
            }
        raw_bounds = args.get("env_bounds")
        env_bounds: Optional[Dict[str, Tuple[float, float]]] = None
        if isinstance(raw_bounds, dict):
            env_bounds = {}
            for k, v in raw_bounds.items():
                if isinstance(v, (list, tuple)) and len(v) == 2:
                    env_bounds[str(k)] = (float(v[0]), float(v[1]))
                elif isinstance(v, (int, float)):
                    env_bounds[str(k)] = (float(v), float(v))
        max_depth = int(args.get("max_call_depth", 12))
        return abstract_interpret(source, env_bounds=env_bounds, max_call_depth=max_depth)

    def tool_eshkol_predict_perf(self, args: Dict[str, Any]) -> Dict[str, Any]:
        probes = args.get("probes")
        target_ns = args.get("target_ns")
        if not isinstance(probes, list) or not isinstance(target_ns, list):
            return {
                "ok": False,
                "error": "invalid_args",
                "error_code": E_INVALID_ARGS,
                "message": "probes and target_ns must both be arrays.",
            }
        alpha = float(args.get("alpha", 0.1))
        if not (0.0 < alpha < 1.0):
            return {
                "ok": False,
                "error": "invalid_args",
                "error_code": E_INVALID_ARGS,
                "message": f"alpha must be in (0, 1), got {alpha}",
            }
        log_pred = bool(args.get("log_prediction", True))
        calibrator = self._world_model_calibrator(args, alpha=alpha) if log_pred else None
        res = predict_perf(
            probes,
            [float(n) for n in target_ns],
            alpha=alpha,
            delta_mean=float(args["delta_mean"]) if args.get("delta_mean") is not None else None,
            elo_delta=float(args["elo_delta"]) if args.get("elo_delta") is not None else None,
            variance=float(args.get("variance", 0.04)),
            gate_alpha=float(args.get("gate_alpha", 0.01)),
            calibrator=calibrator,
        )
        if not res.get("ok"):
            res["error_code"] = E_INVALID_ARGS
        return res

    def tool_eshkol_predict_sensitivity(self, args: Dict[str, Any]) -> Dict[str, Any]:
        params = args.get("params")
        if not isinstance(params, dict) or not params:
            return {
                "ok": False,
                "error": "invalid_args",
                "error_code": E_INVALID_ARGS,
                "message": "params must be a non-empty object of numeric parameters.",
            }
        bounds_raw = args.get("bounds")
        bounds: Optional[Dict[str, Tuple[float, float]]] = None
        if isinstance(bounds_raw, dict):
            bounds = {}
            for k, v in bounds_raw.items():
                if isinstance(v, (list, tuple)) and len(v) == 2:
                    bounds[str(k)] = (float(v[0]), float(v[1]))
        weights_raw = args.get("weights")
        weights = {str(k): float(v) for k, v in weights_raw.items()} if isinstance(weights_raw, dict) else None
        trust_radius = float(args.get("trust_radius", 0.25))
        return predict_sensitivity(
            {str(k): float(v) for k, v in params.items()},
            bounds=bounds,
            weights=weights,
            trust_radius=trust_radius,
        )

    def tool_eshkol_predict_counterfactual(self, args: Dict[str, Any]) -> Dict[str, Any]:
        kind = args.get("intervention_kind")
        if not isinstance(kind, str) or not kind.strip():
            return {
                "ok": False,
                "error": "invalid_args",
                "error_code": E_INVALID_ARGS,
                "message": "intervention_kind is required.",
            }
        log_pred = bool(args.get("log_prediction", True))
        calibrator = self._world_model_calibrator(args) if log_pred else None
        res = predict_counterfactual(
            kind,
            baseline_paths=[str(p) for p in (args.get("baseline_paths") or [])],
            intervention_paths=[str(p) for p in (args.get("intervention_paths") or [])],
            baseline_metrics=args.get("baseline_metrics") if isinstance(args.get("baseline_metrics"), dict) else None,
            historical_nogood_count=int(args.get("historical_nogood_count", 0)),
            repo_root=self.repo_root,
            calibrator=calibrator,
        )
        if not res.get("ok"):
            res["error_code"] = E_INVALID_ARGS
        return res

    def tool_eshkol_predict_next_experiment(self, args: Dict[str, Any]) -> Dict[str, Any]:
        candidates = args.get("candidates")
        metric_history = args.get("metric_history")
        if not candidates and not metric_history and not args.get("ledger_path"):
            return {
                "ok": False,
                "error": "invalid_args",
                "error_code": E_INVALID_ARGS,
                "message": "Provide 'candidates' for EIG experiment ranking and/or 'metric_history'/'ledger_path' for trajectory forecasting.",
            }

        archive_path_raw = args.get("archive_path")
        archive_path = (
            Path(str(archive_path_raw)).expanduser()
            if isinstance(archive_path_raw, str) and archive_path_raw.strip()
            else (self.repo_root / ".icc" / "ratchet" / "cma_mae_archive.json")
        )
        archive = CMAMAEArchive.load(archive_path) if archive_path.is_file() else CMAMAEArchive()
        calibrator = self._world_model_calibrator(args)

        out: Dict[str, Any] = {"ok": True}
        if isinstance(candidates, list) and candidates:
            exp_res = predict_next_experiment(
                candidates,
                archive=archive,
                calibrator=calibrator,
                weakness_scores=args.get("weakness_scores") if isinstance(args.get("weakness_scores"), dict) else None,
                nogood_subsystems=[str(s) for s in (args.get("nogood_subsystems") or [])],
            )
            if not exp_res.get("ok"):
                exp_res["error_code"] = E_INVALID_ARGS
                return exp_res
            out["experiment_plan"] = exp_res

        ledger_path_raw = args.get("ledger_path")
        ledger_path = (
            Path(str(ledger_path_raw)).expanduser()
            if isinstance(ledger_path_raw, str) and ledger_path_raw.strip()
            else (self.repo_root / ".icc" / "ratchet" / "continuity_ledger.jsonl")
        )
        if isinstance(metric_history, dict) or ledger_path.is_file():
            out["trajectory_forecast"] = predict_trajectory(
                metric_history if isinstance(metric_history, dict) else None,
                ledger_path=ledger_path if ledger_path.is_file() else None,
                horizon=int(args.get("horizon", 5)),
                thresholds=args.get("thresholds") if isinstance(args.get("thresholds"), dict) else None,
            )

        return out

    def tool_eshkol_world_model(self, args: Dict[str, Any]) -> Dict[str, Any]:
        action = str(args.get("action") or "status").strip().lower()
        alpha = float(args.get("alpha", 0.1))
        calibrator = self._world_model_calibrator(args, alpha=alpha)

        if action == "status":
            return calibrator.calibration_summary()

        if action == "log_prediction":
            predictor = str(args.get("predictor") or "custom").strip()
            pid = calibrator.log_prediction(
                predictor=predictor,
                predicted_point=args.get("predicted_point"),
                predicted_lo=args.get("predicted_lo"),
                predicted_hi=args.get("predicted_hi"),
                predicted_prob=args.get("predicted_prob"),
                alpha=alpha,
            )
            return {
                "ok": True,
                "action": "log_prediction",
                "prediction_id": pid,
                "calibration": calibrator.calibration_summary(),
            }

        if action == "record_outcome":
            pid = args.get("prediction_id")
            if not isinstance(pid, str) or not pid.strip():
                return {
                    "ok": False,
                    "error": "invalid_args",
                    "error_code": E_INVALID_ARGS,
                    "message": "prediction_id is required for action='record_outcome'.",
                }
            res = calibrator.record_outcome(
                pid.strip(),
                observed_value=args.get("observed_value"),
                observed_event=args.get("observed_event"),
                notes=str(args.get("notes") or ""),
            )
            if not res.get("ok"):
                res["error_code"] = E_INVALID_ARGS
            return res

        return {
            "ok": False,
            "error": "invalid_args",
            "error_code": E_INVALID_ARGS,
            "message": f"Unsupported action={action!r}. Must be 'status', 'log_prediction', or 'record_outcome'.",
        }

    def tool_eshkol_compile_intent(self, args: Dict[str, Any]) -> Dict[str, Any]:
        intent_payload: Dict[str, Any] = {
            "goal": args.get("goal"),
            "domain": args.get("domain"),
            "effect_caps": args.get("effect_caps"),
            "linearity": args.get("linearity", "affine"),
            "budget": args.get("budget"),
        }
        for opt_key in ("code", "touched_files", "pre_conditions", "post_conditions"):
            if opt_key in args and args[opt_key] is not None:
                intent_payload[opt_key] = args[opt_key]

        dry_run = bool(args.get("dry_run", True))
        bypass_cache = bool(args.get("bypass_cache", False))
        require_pinned_tcb = bool(args.get("require_pinned_tcb", False))
        check_icc_doctor = bool(args.get("check_icc_doctor", False))
        timeout_s = float(args.get("timeout_s", 15.0))

        result = compile_intent(
            intent_payload,
            repo_root=self.repo_root,
            tcb_manifest_path=args.get("tcb_manifest_path"),
            require_pinned_tcb=require_pinned_tcb,
            ledger_path=args.get("ledger_path"),
            merkle_cache_path=args.get("merkle_cache_path"),
            feedback_path=args.get("feedback_path"),
            check_icc_doctor=check_icc_doctor,
            allowed_effect_caps=args.get("allowed_effect_caps"),
            bypass_cache=bypass_cache,
            timeout_s=timeout_s,
        )
        result["dry_run"] = dry_run

        # Optional post-compilation execution when caller sets dry_run=False and code is present
        if (
            result.get("ok")
            and not dry_run
            and isinstance(args.get("code"), str)
            and args["code"].strip()
            and result.get("strategy") in ("execute_sandbox", "execute_native")
        ):
            budget_timeout = float((result.get("ir") or {}).get("budget", {}).get("timeout_s", 30.0))
            if args.get("domain") == "compile":
                result["execution_result"] = self.tool_eshkol_compile(
                    {"source": args["code"], "timeout_sec": budget_timeout}
                )
            elif args.get("domain") == "eval":
                result["execution_result"] = self.tool_eshkol_eval(
                    {"source": args["code"], "timeout_sec": budget_timeout}
                )

        return result

    def tool_eshkol_noesis_arbitrate(self, args: Dict[str, Any]) -> Dict[str, Any]:
        mode = str(args.get("mode") or "mode_decision").strip().lower()
        timeout_s = float(args.get("timeout_s", 15.0))
        frame = args.get("frame")
        semantic_state = args.get("semantic_state")
        mode_policy = args.get("mode_policy")

        try:
            if mode == "mode_decision":
                res = run_noesis_mode_decision(
                    frame=frame,
                    semantic_state=semantic_state,
                    mode_policy=mode_policy,
                    timeout_s=timeout_s,
                    repo_root=self.repo_root,
                )
            elif mode == "autonomy_plan":
                res = run_noesis_autonomy_plan(
                    frame=frame,
                    semantic_state=semantic_state,
                    mode_policy=mode_policy,
                    job=args.get("job"),
                    autonomy_policy=args.get("autonomy_policy"),
                    timeout_s=timeout_s,
                    repo_root=self.repo_root,
                )
            else:
                return {
                    "ok": False,
                    "error": "invalid_args",
                    "error_code": E_INVALID_ARGS,
                    "message": f"Unsupported mode={mode!r}. Must be 'mode_decision' or 'autonomy_plan'.",
                }
        except (ValueError, TypeError) as exc:
            return {
                "ok": False,
                "error": "invalid_noesis_request",
                "error_code": E_INVALID_ARGS,
                "message": str(exc),
                "may_execute": False,
                "authoritative": False,
            }

        res["mode"] = mode
        res["may_execute"] = False
        res["authoritative"] = False
        return res

    def tool_eshkol_honesty_gate(self, args: Dict[str, Any]) -> Dict[str, Any]:
        honesty = check_honesty_ledger(
            repo_root=self.repo_root,
            tcb_manifest_path=args.get("tcb_manifest_path"),
            require_pinned_tcb=bool(args.get("require_pinned_tcb", False)),
            ledger_path=args.get("ledger_path"),
            check_icc_doctor=bool(args.get("check_icc_doctor", False)),
            timeout_s=float(args.get("timeout_s", 5.0)),
        )
        weights = get_failure_feedback_weights(
            feedback_path=args.get("feedback_path"),
            repo_root=self.repo_root,
        )
        return {
            "ok": honesty["honest"],
            "honest": honesty["honest"],
            "error_code": honesty["error_code"],
            "verdict": honesty["verdict"],
            "honesty_ledger": honesty,
            "meta_optimizer_weights": weights,
            "noesis_bridge": honesty.get("noesis_bridge") or discover_noesis_binaries(repo_root=self.repo_root),
        }

    def tool_eshkol_noesis_certify(self, args: Dict[str, Any]) -> Dict[str, Any]:
        noesis_carrier = args.get("noesis_carrier")
        envelope = args.get("envelope")
        expected_ir_digest = args.get("expected_ir_digest")
        if noesis_carrier is None or envelope is None or not isinstance(expected_ir_digest, str) or not expected_ir_digest.strip():
            return {
                "ok": False,
                "schema": NOESIS_CERT_RECEIPT_SCHEMA,
                "verdict": "REJECTED",
                "error": "invalid_args",
                "error_code": E_INVALID_ARGS,
                "message": "noesis_carrier, envelope, and non-empty expected_ir_digest are required.",
                "may_execute": False,
                "authoritative": False,
            }

        receipt = certify_noesis_envelope(
            noesis_carrier=noesis_carrier,
            envelope=envelope,
            expected_ir_digest=expected_ir_digest.strip(),
            expected_context_id=args.get("expected_context_id"),
            ledger_path=args.get("ledger_path"),
            expected_ledger_head=args.get("expected_ledger_head"),
            seal_to_ledger=bool(args.get("seal_to_ledger", False)),
            allow_fallback=bool(args.get("allow_fallback", False)),
            ce9_receipt_digest=args.get("ce9_receipt_digest"),
            ce9_chain=args.get("ce9_chain"),
            program=str(args.get("program") or "noesis-cert-adapter"),
            repo_root=self.repo_root,
            timeout_s=float(args.get("timeout_s", 15.0)),
        )
        receipt["may_execute"] = False
        receipt["authoritative"] = False
        return receipt

    # ------------------------------------------------------------------
    # JSON-RPC 2.0 dispatch
    # ------------------------------------------------------------------

