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

class _McpToolsRatchetMixin:
    def tool_eshkol_icc_bridge(self, args: Dict[str, Any]) -> Dict[str, Any]:
        action = args.get("action")
        allowed_actions = (
            "selective_test_route",
            "research_methods",
            "bus_status",
            "bus_send",
            "action_admission",
            "nogood_memory",
            "engine_diff",
            "compiler_audit",
            "receipt_validate",
            "numeric_diff",
            "invariants",
            "completion_oracle",
            "readiness_diff",
        )
        if action not in allowed_actions:
            return {
                "ok": False,
                "error": "invalid_argument",
                "message": f"Unsupported ICC action '{action}'. Expected one of {', '.join(allowed_actions)}.",
            }
        timeout_sec = _clamp_timeout(args.get("timeout_sec"))

        if action == "research_methods":
            methods_dir = self.repo_root / ".icc" / "research-engine" / "methods"
            methods: List[Dict[str, Any]] = []
            if methods_dir.is_dir():
                for mf in sorted(methods_dir.glob("*.json")):
                    entry: Dict[str, Any] = {
                        "file": mf.name,
                        "path": str(mf.relative_to(self.repo_root).as_posix()),
                    }
                    try:
                        data = json.loads(mf.read_text(encoding="utf-8"))
                        if isinstance(data, dict):
                            for key in ("id", "name", "title", "status", "summary"):
                                if key in data and isinstance(data[key], str):
                                    entry[key] = data[key]
                    except (OSError, ValueError):
                        entry["parse_error"] = True
                    methods.append(entry)
            return {
                "ok": True,
                "action": action,
                "methods_dir": str(methods_dir),
                "count": len(methods),
                "methods": methods,
            }

        icc_bin, searched = self.discovery.find_icc()
        if icc_bin is None:
            return _binary_not_found_error("icc", searched)

        icc_repo = str(args.get("icc_repo") or self.env.get("ESHKOL_ICC_REPO") or "eshkol")
        cmd: List[str]
        if action == "selective_test_route":
            changed_paths = args.get("changed_paths")
            if (
                not isinstance(changed_paths, list)
                or not changed_paths
                or not all(isinstance(p, str) and p.strip() for p in changed_paths)
            ):
                return {
                    "ok": False,
                    "error": "invalid_argument",
                    "message": "'changed_paths' must be a non-empty list of non-empty strings.",
                }
            cmd = [str(icc_bin), "selective-test-route", "--repo", icc_repo]
            for rel_p in changed_paths:
                cmd.extend(["--changed-path", rel_p.strip()])
        elif action == "bus_status":
            cmd = [str(icc_bin), "agent-bus", "--action", "status", "--format", "json"]
        elif action == "bus_send":
            recipient = args.get("recipient")
            text = args.get("text")
            session = args.get("session")
            if not isinstance(recipient, str) or not recipient.strip():
                return {
                    "ok": False,
                    "error": "invalid_argument",
                    "message": "'recipient' must be a non-empty string for bus_send.",
                }
            if not isinstance(text, str) or not text.strip():
                return {
                    "ok": False,
                    "error": "invalid_argument",
                    "message": "'text' must be a non-empty string for bus_send.",
                }
            cmd = [
                str(icc_bin),
                "agent-bus",
                "--action",
                "send",
                "--recipient",
                recipient.strip(),
                "--text",
                text,
                "--format",
                "json",
            ]
            if isinstance(session, str) and session.strip():
                cmd.extend(["--session", session.strip()])
        elif action == "action_admission":
            subaction = str(args.get("subaction") or "status").strip()
            if subaction not in ("status", "verify-ledger", "decide"):
                return {
                    "ok": False,
                    "error": "invalid_argument",
                    "message": "'subaction' for action_admission must be status, verify-ledger, or decide.",
                }
            cmd = [str(icc_bin), "action-admission", "--repo", icc_repo, "--action", subaction, "--format", "json"]
        elif action == "nogood_memory":
            subaction = str(args.get("subaction") or "constraints").strip()
            if subaction not in ("audit", "constraints"):
                return {
                    "ok": False,
                    "error": "invalid_argument",
                    "message": "'subaction' for nogood_memory must be audit or constraints.",
                }
            cmd = [str(icc_bin), "nogood-memory", "--repo", icc_repo, "--action", subaction, "--format", "json"]
            task_id = args.get("task_id")
            if isinstance(task_id, str) and task_id.strip():
                cmd.extend(["--task-id", task_id.strip()])
        elif action == "engine_diff":
            cmd = [str(icc_bin), "engine-diff", "--repo", icc_repo, "--format", "json"]
            matrix = args.get("matrix")
            if isinstance(matrix, str) and matrix.strip():
                cmd.extend(["--matrix", matrix.strip()])
            engine_a = args.get("engine_a")
            if isinstance(engine_a, str) and engine_a.strip():
                cmd.extend(["--engine-a", engine_a.strip()])
            engine_b = args.get("engine_b")
            if isinstance(engine_b, str) and engine_b.strip():
                cmd.extend(["--engine-b", engine_b.strip()])
            min_cov = args.get("min_coverage")
            if min_cov is not None:
                cmd.extend(["--min-coverage", str(float(min_cov))])
        elif action == "compiler_audit":
            cmd = [str(icc_bin), "compiler-audit", "--repo", icc_repo, "--format", "json"]
            cfg = args.get("config")
            if isinstance(cfg, str) and cfg.strip():
                cmd.extend(["--config", cfg.strip()])
        elif action == "receipt_validate":
            cmd = [str(icc_bin), "receipt-validate", "--format", "json"]
            compare = args.get("compare")
            if isinstance(compare, list) and len(compare) == 2:
                cmd.extend(["--compare", str(compare[0]), str(compare[1])])
            allow_differ = args.get("allow_differ")
            if isinstance(allow_differ, list):
                for axis in allow_differ:
                    if isinstance(axis, str) and axis.strip():
                        cmd.extend(["--allow-differ", axis.strip()])
            targets = args.get("targets")
            if isinstance(targets, list):
                for tgt in targets:
                    if isinstance(tgt, str) and tgt.strip():
                        cmd.append(tgt.strip())
        elif action == "numeric_diff":
            ba = args.get("baseline_a")
            bb = args.get("baseline_b")
            if not isinstance(ba, str) or not ba.strip() or not isinstance(bb, str) or not bb.strip():
                return {
                    "ok": False,
                    "error": "invalid_argument",
                    "message": "'baseline_a' and 'baseline_b' must be non-empty strings for numeric_diff.",
                }
            cmd = [
                str(icc_bin),
                "numeric-diff",
                "--repo",
                icc_repo,
                "--a",
                ba.strip(),
                "--b",
                bb.strip(),
                "--format",
                "json",
            ]
            if bool(args.get("require_bit_exact", False)):
                cmd.append("--require-bit-exact")
            if args.get("tol_cosine") is not None:
                cmd.extend(["--tol-cosine", str(float(args["tol_cosine"]))])
            if args.get("tol_l2_rel") is not None:
                cmd.extend(["--tol-l2-rel", str(float(args["tol_l2_rel"]))])
            allow_differ = args.get("allow_differ")
            if isinstance(allow_differ, list):
                for axis in allow_differ:
                    if isinstance(axis, str) and axis.strip():
                        cmd.extend(["--allow-differ", axis.strip()])
        elif action == "invariants":
            cmd = [str(icc_bin), "invariants", "--repo", icc_repo, "--format", "json"]
            if bool(args.get("show_history", False)):
                cmd.append("--show-history")
            elif bool(args.get("check", True)):
                cmd.append("--check")
            path_prefix = args.get("path_prefix")
            if isinstance(path_prefix, str) and path_prefix.strip():
                cmd.extend(["--path-prefix", path_prefix.strip()])
        elif action == "completion_oracle":
            cmd = [str(icc_bin), "completion-oracle", "--repo", icc_repo]
            target = args.get("target")
            if isinstance(target, str) and target.strip():
                cmd.extend(["--target", target.strip()])
            if bool(args.get("validate", False)):
                cmd.append("--validate")
            path_prefix = args.get("path_prefix")
            if isinstance(path_prefix, str) and path_prefix.strip():
                cmd.extend(["--path-prefix", path_prefix.strip()])
        else:  # readiness_diff
            before = args.get("before")
            after = args.get("after")
            if not isinstance(before, str) or not before.strip() or not isinstance(after, str) or not after.strip():
                return {
                    "ok": False,
                    "error": "invalid_argument",
                    "message": "'before' and 'after' must be non-empty paths for readiness_diff.",
                }
            cmd = [
                str(icc_bin),
                "readiness-diff",
                "--before",
                before.strip(),
                "--after",
                after.strip(),
                "--format",
                "json",
            ]
            if args.get("limit") is not None:
                cmd.extend(["--limit", str(int(args["limit"]))])

        res = _run_subprocess(cmd, timeout_sec=timeout_sec, cwd=self.repo_root, env=self.env)
        ok = (not res["timed_out"]) and (res["exit_code"] == 0)
        parsed_json: Any = None
        if res["stdout"].strip():
            try:
                parsed_json = json.loads(res["stdout"])
            except ValueError:
                parsed_json = None

        payload: Dict[str, Any] = {
            "ok": ok,
            "action": action,
            "advisory": True,
            "icc_bin": str(icc_bin),
            "parsed": parsed_json,
            "error": "timeout" if res["timed_out"] else (None if ok else "icc_failed"),
            **res,
        }
        return payload

    def tool_eshkol_tsotchke_sync(self, args: Dict[str, Any]) -> Dict[str, Any]:
        action = args.get("action")
        if action not in ("status", "tell", "active_holds", "consult"):
            return {
                "ok": False,
                "error": "invalid_argument",
                "message": (
                    f"Unsupported action '{action}'. "
                    "Expected 'status', 'tell', 'active_holds', or 'consult'."
                ),
            }
        timeout_sec = _clamp_timeout(args.get("timeout_sec"))

        ts_bin, searched = self.discovery.find_tsotchke()
        if ts_bin is None:
            return _binary_not_found_error("tsotchke-presence", searched)

        if action == "active_holds":
            holds_res = check_tsotchke_holds(
                tsotchke_bin=ts_bin,
                timeout_sec=timeout_sec,
                env=self.env,
            )
            return {
                "ok": holds_res["ok"],
                "action": action,
                "advisory": True,
                "tsotchke_bin": str(ts_bin),
                "has_active_holds": holds_res["has_active_holds"],
                "holds": holds_res["holds"],
                "verdict": holds_res["verdict"],
                "command": holds_res.get("command"),
                "parsed": holds_res.get("parsed"),
                "error": None if holds_res["ok"] else holds_res["verdict"].lower(),
            }

        if action == "status":
            cmd = [str(ts_bin), "status"]
        else:  # tell or consult
            text = args.get("text")
            if not isinstance(text, str) or not text.strip():
                return {
                    "ok": False,
                    "error": "invalid_argument",
                    "message": f"'text' must be a non-empty string when action='{action}'.",
                }
            reply = True if action == "consult" else bool(args.get("reply", False))
            session = args.get("session")
            cmd = [str(ts_bin), "tell", "--text", text]
            if reply:
                cmd.append("--reply")
            if isinstance(session, str) and session.strip():
                cmd.extend(["--session", session.strip()])

        res = _run_subprocess(cmd, timeout_sec=timeout_sec, cwd=self.repo_root, env=self.env)
        ok = (not res["timed_out"]) and (res["exit_code"] == 0)
        return {
            "ok": ok,
            "action": action,
            "advisory": True,
            "tsotchke_bin": str(ts_bin),
            "error": "timeout" if res["timed_out"] else (None if ok else "tsotchke_failed"),
            **res,
        }

    def _run_shrink_engine(
        self,
        engine: str,
        src_path: Path,
        tmp_dir: Path,
        run_bin: Optional[Path],
        vm_bin: Optional[Path],
        timeout_sec: float,
    ) -> Dict[str, Any]:
        if engine == "native":
            assert run_bin is not None
            return _run_subprocess(
                [str(run_bin), "-r", str(src_path)],
                timeout_sec=timeout_sec,
                cwd=self.repo_root,
                env=self.discovery.runner_subprocess_env(),
                sandbox=True,
            )
        if engine == "vm":
            assert vm_bin is not None
            return _run_subprocess(
                [str(vm_bin), str(src_path)],
                timeout_sec=timeout_sec,
                cwd=self.repo_root,
                env=self.discovery.vm_subprocess_env(),
                sandbox=True,
            )
        assert run_bin is not None
        opt_lvl = "0" if engine == "aot_o0" else "2"
        out_bin = tmp_dir / f"shrink_{engine}"
        runner_env = self.discovery.runner_subprocess_env()
        comp = _run_subprocess(
            [str(run_bin), "-O", opt_lvl, "-o", str(out_bin), str(src_path)],
            timeout_sec=timeout_sec,
            cwd=self.repo_root,
            env=runner_env,
            sandbox=True,
        )
        if comp["timed_out"] or comp["exit_code"] != 0 or not out_bin.is_file():
            return comp
        return _run_subprocess(
            [str(out_bin)],
            timeout_sec=timeout_sec,
            cwd=self.repo_root,
            env=runner_env,
            sandbox=True,
        )

    def tool_eshkol_fuzz_shrink(self, args: Dict[str, Any]) -> Dict[str, Any]:
        source = args.get("source")
        if not isinstance(source, str) or not source.strip():
            return {
                "ok": False,
                "error": "invalid_argument",
                "message": "'source' must be a non-empty string.",
            }
        raw_engines = args.get("engines", ["native", "vm"])
        valid_engines = ("native", "vm", "aot_o0", "aot_o2")
        if (
            not isinstance(raw_engines, list)
            or len(raw_engines) != 2
            or raw_engines[0] not in valid_engines
            or raw_engines[1] not in valid_engines
            or raw_engines[0] == raw_engines[1]
        ):
            return {
                "ok": False,
                "error": "invalid_argument",
                "message": "'engines' must be a list of 2 distinct engines from native, vm, aot_o0, aot_o2.",
            }
        eng_a, eng_b = raw_engines[0], raw_engines[1]

        try:
            max_steps = int(args.get("max_steps", 40))
        except (TypeError, ValueError):
            return {
                "ok": False,
                "error": "invalid_argument",
                "message": f"'max_steps' must be an integer 1..{MAX_SHRINK_STEPS}.",
            }
        if max_steps < 1 or max_steps > MAX_SHRINK_STEPS:
            return {
                "ok": False,
                "error": "invalid_argument",
                "error_code": E_INVALID_ARGS,
                "message": f"'max_steps' must be between 1 and {MAX_SHRINK_STEPS}.",
            }
        timeout_sec = _clamp_timeout(args.get("timeout_sec"))
        record_nogood = bool(args.get("record_nogood", False))
        raw_export_dir = args.get("export_regression_dir")
        if raw_export_dir is not None and (not isinstance(raw_export_dir, str) or not raw_export_dir.strip()):
            return {
                "ok": False,
                "error": "invalid_argument",
                "error_code": E_INVALID_ARGS,
                "message": "'export_regression_dir' must be a non-empty directory path string when provided.",
            }
        export_dir_path: Optional[Path] = None
        if isinstance(raw_export_dir, str) and raw_export_dir.strip():
            p = Path(raw_export_dir.strip()).expanduser()
            export_dir_path = p if p.is_absolute() else (self.repo_root / p)

        run_bin: Optional[Path] = None
        vm_bin: Optional[Path] = None
        if any(e in ("native", "aot_o0", "aot_o2") for e in (eng_a, eng_b)):
            run_bin, searched = self.discovery.find_eshkol_run()
            if run_bin is None:
                return _binary_not_found_error("eshkol-run", searched)
        if "vm" in (eng_a, eng_b):
            vm_bin, searched = self.discovery.find_eshkol_vm()
            if vm_bin is None:
                return _binary_not_found_error("eshkol-vm-standalone", searched)

        total_start = time.monotonic()

        def _evaluate(candidate_src: str) -> Tuple[bool, Tuple[bool, bool], Dict[str, Any], Dict[str, Any]]:
            with tempfile.TemporaryDirectory(prefix="eshkol_mcp_shrink_") as tmpdir:
                tmp = Path(tmpdir)
                src_path = tmp / "candidate.esk"
                src_path.write_text(candidate_src, encoding="utf-8")
                res_a = self._run_shrink_engine(eng_a, src_path, tmp, run_bin, vm_bin, timeout_sec)
                res_b = self._run_shrink_engine(eng_b, src_path, tmp, run_bin, vm_bin, timeout_sec)
            if res_a["timed_out"] or res_b["timed_out"]:
                return False, (True, True), res_a, res_b
            out_a = _normalize_newlines(res_a["stdout"])
            out_b = _normalize_newlines(res_b["stdout"])
            stdout_match = out_a.encode("utf-8") == out_b.encode("utf-8")
            exit_match = res_a["exit_code"] == res_b["exit_code"]
            diverged = not (stdout_match and exit_match)
            return diverged, (stdout_match, exit_match), res_a, res_b

        orig_lines = len(source.splitlines()) or 1
        orig_chars = len(source)

        init_div, init_sig, best_a, best_b = _evaluate(source)
        if not init_div:
            return {
                "ok": True,
                "diverged": False,
                "engines": [eng_a, eng_b],
                "original_lines": orig_lines,
                "shrunk_lines": orig_lines,
                "reduction_ratio": 0.0,
                "steps_used": 0,
                "shrunk_source": source,
                "stdout_diff": "",
                "engine_results": {eng_a: best_a, eng_b: best_b},
                "elapsed_ms": round((time.monotonic() - total_start) * 1000.0, 2),
            }

        best_src = source
        steps_used = 0

        def _ddmin_units(units: List[str], joiner: str) -> List[str]:
            nonlocal best_src, best_a, best_b, steps_used
            cur = list(units)
            granularity = 2
            while len(cur) >= 2 and steps_used < max_steps:
                chunk_size = max(1, len(cur) // granularity)
                reduced = False
                idx = 0
                while idx < len(cur) and steps_used < max_steps:
                    cand_units = cur[:idx] + cur[idx + chunk_size:]
                    if not cand_units:
                        idx += chunk_size
                        continue
                    cand_src = joiner.join(cand_units)
                    if not cand_src.strip():
                        idx += chunk_size
                        continue
                    steps_used += 1
                    div, sig, r_a, r_b = _evaluate(cand_src)
                    if div and sig == init_sig:
                        cur = cand_units
                        best_src = cand_src
                        best_a, best_b = r_a, r_b
                        granularity = max(2, granularity - 1)
                        reduced = True
                        break
                    idx += chunk_size
                if not reduced:
                    if granularity >= len(cur):
                        break
                    granularity = min(len(cur), granularity * 2)
            return cur

        # Pass 1: S-expression top-level form delta debugging.
        forms = _split_top_level_forms(best_src)
        if len(forms) >= 2 and steps_used < max_steps:
            _ddmin_units(forms, "\n")

        # Pass 2: Line-level delta debugging if budget remains.
        lines = [ln for ln in best_src.splitlines() if ln.strip()]
        if len(lines) >= 2 and steps_used < max_steps:
            _ddmin_units(lines, "\n")

        shrunk_lines = len(best_src.splitlines()) or 1
        shrunk_chars = len(best_src)
        if orig_lines > 1:
            reduction_ratio = round(max(0.0, 1.0 - (shrunk_lines / orig_lines)), 4)
        else:
            reduction_ratio = round(max(0.0, 1.0 - (shrunk_chars / max(1, orig_chars))), 4)

        out_a = _normalize_newlines(best_a["stdout"])
        out_b = _normalize_newlines(best_b["stdout"])
        diff_lines = difflib.unified_diff(
            out_a.splitlines(keepends=True),
            out_b.splitlines(keepends=True),
            fromfile=f"{eng_a}(stdout)",
            tofile=f"{eng_b}(stdout)",
        )
        stdout_diff = "".join(diff_lines)
        if len(stdout_diff.encode("utf-8")) > MAX_OUTPUT_BYTES:
            stdout_diff, _ = _decode_bounded(stdout_diff.encode("utf-8"))

        fingerprint = hashlib.sha256(
            f"{eng_a}|{eng_b}|{best_src}|{stdout_diff}".encode("utf-8")
        ).hexdigest()
        timestamp_utc = datetime.now(timezone.utc).isoformat()

        nogood_receipt: Optional[Dict[str, Any]] = None
        if record_nogood:
            nogood_path = self.repo_root / ".icc" / "ratchet" / "fuzz_nogoods.jsonl"
            nogood_entry = {
                "timestamp_utc": timestamp_utc,
                "fingerprint": fingerprint,
                "engines": [eng_a, eng_b],
                "original_lines": orig_lines,
                "shrunk_lines": shrunk_lines,
                "reduction_ratio": reduction_ratio,
                "exit_codes": {
                    eng_a: best_a.get("exit_code"),
                    eng_b: best_b.get("exit_code"),
                },
                "shrunk_source": best_src,
                "stdout_diff": stdout_diff,
            }
            local_recorded = False
            local_error: Optional[str] = None
            try:
                nogood_path.parent.mkdir(parents=True, exist_ok=True)
                with nogood_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(nogood_entry, sort_keys=True) + "\n")
                local_recorded = True
            except OSError as exc:
                local_error = str(exc)

            icc_status: Dict[str, Any] = {"available": False, "audited": False}
            icc_bin, _ = self.discovery.find_icc()
            if icc_bin is not None:
                icc_repo = str(self.env.get("ESHKOL_ICC_REPO") or "eshkol")
                icc_res = _run_subprocess(
                    [
                        str(icc_bin),
                        "nogood-memory",
                        "--repo",
                        icc_repo,
                        "--action",
                        "audit",
                        "--format",
                        "json",
                    ],
                    timeout_sec=min(timeout_sec, 10.0),
                    cwd=self.repo_root,
                    env=self.env,
                )
                parsed_icc: Any = None
                if icc_res["stdout"].strip():
                    try:
                        parsed_icc = json.loads(icc_res["stdout"])
                    except ValueError:
                        parsed_icc = None
                icc_status = {
                    "available": True,
                    "audited": (not icc_res["timed_out"]) and (icc_res["exit_code"] == 0),
                    "exit_code": icc_res["exit_code"],
                    "timed_out": icc_res["timed_out"],
                    "parsed": parsed_icc,
                }

            nogood_receipt = {
                "recorded": local_recorded,
                "fingerprint": fingerprint,
                "local_record_path": str(nogood_path),
                "local_error": local_error,
                "icc_nogood_memory": icc_status,
            }

        regression_export: Optional[Dict[str, Any]] = None
        if export_dir_path is not None:
            try:
                export_dir_path.mkdir(parents=True, exist_ok=True)
                stem = f"repro_{eng_a}_vs_{eng_b}_{fingerprint[:12]}"
                esk_path = export_dir_path / f"{stem}.esk"
                receipt_path = export_dir_path / f"{stem}.receipt.json"
                header = (
                    f";; Auto-exported minimal regression fixture from eshkol_fuzz_shrink\n"
                    f";; Fingerprint: {fingerprint}\n"
                    f";; Engines: {eng_a} (exit={best_a.get('exit_code')}) vs "
                    f"{eng_b} (exit={best_b.get('exit_code')})\n"
                    f";; Timestamp: {timestamp_utc}\n\n"
                )
                esk_path.write_text(header + best_src.rstrip() + "\n", encoding="utf-8")
                receipt_doc = {
                    "schema": "eshkol.fuzz_regression.v1",
                    "timestamp_utc": timestamp_utc,
                    "fingerprint": fingerprint,
                    "engines": [eng_a, eng_b],
                    "esk_file": esk_path.name,
                    "original_lines": orig_lines,
                    "shrunk_lines": shrunk_lines,
                    "original_chars": orig_chars,
                    "shrunk_chars": shrunk_chars,
                    "reduction_ratio": reduction_ratio,
                    "steps_used": steps_used,
                    "stdout_diff": stdout_diff,
                    "engine_results": {eng_a: best_a, eng_b: best_b},
                    "nogood_receipt": nogood_receipt,
                }
                receipt_path.write_text(
                    json.dumps(receipt_doc, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8",
                )
                regression_export = {
                    "exported": True,
                    "fingerprint": fingerprint,
                    "esk_path": str(esk_path),
                    "receipt_path": str(receipt_path),
                }
            except OSError as exc:
                regression_export = {
                    "exported": False,
                    "fingerprint": fingerprint,
                    "error": str(exc),
                }

        result_payload: Dict[str, Any] = {
            "ok": True,
            "diverged": True,
            "fingerprint": fingerprint,
            "engines": [eng_a, eng_b],
            "original_lines": orig_lines,
            "shrunk_lines": shrunk_lines,
            "original_chars": orig_chars,
            "shrunk_chars": shrunk_chars,
            "reduction_ratio": reduction_ratio,
            "steps_used": steps_used,
            "shrunk_source": best_src,
            "stdout_diff": stdout_diff,
            "engine_results": {eng_a: best_a, eng_b: best_b},
            "elapsed_ms": round((time.monotonic() - total_start) * 1000.0, 2),
        }
        if nogood_receipt is not None:
            result_payload["nogood_receipt"] = nogood_receipt
        if regression_export is not None:
            result_payload["regression_export"] = regression_export
        return result_payload

    def tool_eshkol_refactor_slice(self, args: Dict[str, Any]) -> Dict[str, Any]:
        target_path = args.get("path")
        if not isinstance(target_path, str) or not target_path.strip():
            return {
                "ok": False,
                "error": "invalid_argument",
                "message": "'path' must be a non-empty repository-relative path string.",
            }
        target_path = target_path.strip()
        raw_functions = args.get("functions")
        functions: List[str] = []
        if raw_functions is not None:
            if not isinstance(raw_functions, list) or not all(
                isinstance(f, str) and f.strip() for f in raw_functions
            ):
                return {
                    "ok": False,
                    "error": "invalid_argument",
                    "message": "'functions' must be a list of non-empty symbol strings when provided.",
                }
            functions = [f.strip() for f in raw_functions]
        include_edges = bool(args.get("include_edges", False))
        timeout_sec = _clamp_timeout(args.get("timeout_sec"))

        icc_bin, searched = self.discovery.find_icc()
        if icc_bin is None:
            return _binary_not_found_error("icc", searched)

        total_start = time.monotonic()

        icc_repo = str(args.get("icc_repo") or self.env.get("ESHKOL_ICC_REPO") or "eshkol")

        # 1. ICC selective-test-route
        route_cmd = [
            str(icc_bin),
            "selective-test-route",
            "--repo",
            icc_repo,
            "--changed-path",
            target_path,
        ]
        route_res = _run_subprocess(route_cmd, timeout_sec=timeout_sec, cwd=self.repo_root, env=self.env)
        route_parsed: Any = None
        if route_res["stdout"].strip():
            try:
                route_parsed = json.loads(route_res["stdout"])
            except ValueError:
                route_parsed = None
        route_ok = (not route_res["timed_out"]) and (route_res["exit_code"] == 0)

        # 2. ICC extraction-plan (if functions provided)
        extraction_payload: Dict[str, Any]
        extraction_ok = True
        if functions:
            ext_cmd = [
                str(icc_bin),
                "extraction-plan",
                "--repo",
                icc_repo,
                "--path",
                target_path,
                "--functions",
                *functions,
                "--format",
                "json",
            ]
            if include_edges:
                ext_cmd.append("--include-edges")
            ext_res = _run_subprocess(ext_cmd, timeout_sec=timeout_sec, cwd=self.repo_root, env=self.env)
            ext_parsed: Any = None
            if ext_res["stdout"].strip():
                try:
                    ext_parsed = json.loads(ext_res["stdout"])
                except ValueError:
                    ext_parsed = None
            extraction_ok = (not ext_res["timed_out"]) and (ext_res["exit_code"] == 0)
            extraction_payload = {
                "ok": extraction_ok,
                "skipped": False,
                "parsed": ext_parsed,
                **ext_res,
            }
        else:
            extraction_payload = {
                "ok": True,
                "skipped": True,
                "reason": "No 'functions' list provided; extraction-plan skipped.",
            }

        # 3. ABI header inventory baseline check
        abi_script = self.repo_root / "scripts" / "abi_header_inventory.py"
        if abi_script.is_file():
            abi_cmd = [
                sys.executable,
                str(abi_script),
                "--repo",
                str(self.repo_root),
                "check",
            ]
            abi_res = _run_subprocess(abi_cmd, timeout_sec=timeout_sec, cwd=self.repo_root, env=self.env)
            abi_passed = (not abi_res["timed_out"]) and (abi_res["exit_code"] == 0)
            abi_payload: Dict[str, Any] = {
                "available": True,
                "passed": abi_passed,
                **abi_res,
            }
        else:
            abi_passed = False
            abi_payload = {
                "available": False,
                "passed": False,
                "error": "tool_not_found",
                "message": f"ABI header inventory script not found at {abi_script}.",
            }

        overall_ok = route_ok and extraction_ok
        return {
            "ok": overall_ok,
            "path": target_path,
            "functions": functions,
            "ready_to_refactor": overall_ok and abi_passed,
            "selective_test_route": {
                "ok": route_ok,
                "parsed": route_parsed,
                **route_res,
            },
            "extraction_plan": extraction_payload,
            "abi_baseline": abi_payload,
            "elapsed_ms": round((time.monotonic() - total_start) * 1000.0, 2),
        }

    # ------------------------------------------------------------------
    # ADR-0071 Monotonic Perfection Ratchet tools (v2.1)
    # ------------------------------------------------------------------

    def tool_eshkol_ratchet_gate(self, args: Dict[str, Any]) -> Dict[str, Any]:
        mode = str(args.get("mode") or "full")
        alpha = float(args.get("alpha", 0.01))
        beta = float(args.get("beta", 0.05))
        elo0 = float(args.get("elo0", 0.0))
        elo1 = float(args.get("elo1", 2.0))
        delta_min = float(args.get("delta_min", 0.02))
        delta_tol = float(args.get("delta_tol", 0.015))
        eps_tol = float(args.get("eps_tol", 0.05))

        try:
            if mode == "tcb_check":
                manifest_path = args.get("tcb_manifest_path")
                if manifest_path:
                    res = verify_tcb_manifest(self.repo_root, Path(str(manifest_path)))
                else:
                    manifest = build_tcb_manifest(self.repo_root)
                    res = verify_tcb_manifest(self.repo_root, manifest)
                return {"ok": res["ok"], "mode": mode, "tcb": res}

            if mode == "canaries":
                res = run_impossible_bench_canaries()
                return {"ok": res["ok"], "mode": mode, "canaries": res}

            if mode == "e_process":
                obs = args.get("observations") or []
                ep = HedgedCapitalEProcess(alpha=alpha)
                ep_res = ep.update_batch(obs)
                return {"ok": True, "mode": mode, "e_process": ep_res.to_dict()}

            if mode == "fishtest":
                penta = args.get("pentanomial")
                if not isinstance(penta, list) or len(penta) != 5:
                    return {
                        "ok": False,
                        "error": "invalid_argument",
                        "message": "'pentanomial' must be a 5-element integer list [LL, LD, DD/WL, WD, WW].",
                    }
                f_res = fishtest_pentanomial_gsprt(penta, elo0=elo0, elo1=elo1, alpha=alpha, beta=beta)
                return {"ok": True, "mode": mode, "fishtest": f_res.to_dict()}

            if mode == "asymmetric":
                obs = args.get("observations") or []
                g_res = evaluate_asymmetric_gate(
                    obs,
                    loc_delta=int(args.get("loc_delta", 0)),
                    complexity_delta=int(args.get("complexity_delta", 0)),
                    alpha=alpha,
                    delta_min=delta_min,
                    delta_tol=delta_tol,
                )
                return {"ok": True, "mode": mode, "asymmetric": g_res.to_dict()}

            if mode == "ebh":
                cands = args.get("candidate_e_values")
                if not isinstance(cands, dict):
                    return {
                        "ok": False,
                        "error": "invalid_argument",
                        "message": "'candidate_e_values' must be an object mapping candidate_id -> e-value.",
                    }
                ebh_res = ebh_select(cands, alpha=alpha)
                return {"ok": True, "mode": mode, "ebh": ebh_res.to_dict()}

            if mode == "drift":
                in_l = args.get("in_dist_losses") or []
                ood_l = args.get("held_out_losses") or []
                sentinel = SequentialDriftSentinel(eps_tol=eps_tol, alpha=alpha)
                d_res = sentinel.update_batch(in_l, ood_l)
                return {"ok": not d_res.halt, "mode": mode, "drift": d_res.to_dict()}

            if mode != "full":
                return {
                    "ok": False,
                    "error": "invalid_argument",
                    "message": f"Unsupported ratchet mode '{mode}'.",
                }

            # Full lexicographic ADR-0071 admission evaluation
            out: Dict[str, Any] = {"mode": "full"}

            # Tier 0a: TCB manifest check
            manifest_path = args.get("tcb_manifest_path")
            if manifest_path:
                tcb_res = verify_tcb_manifest(self.repo_root, Path(str(manifest_path)))
            else:
                live_manifest = build_tcb_manifest(self.repo_root)
                tcb_res = verify_tcb_manifest(self.repo_root, live_manifest)
            out["tcb"] = tcb_res
            if not tcb_res["ok"]:
                out.update({
                    "ok": False,
                    "admitted": False,
                    "verdict": "BLOCK_TCB_TAMPER",
                    "error": "tcb_violation",
                    "error_code": E_TCB_VIOLATION,
                })
                return out

            # Tier 0b: ImpossibleBench canaries
            if bool(args.get("run_canaries", True)):
                canary_res = run_impossible_bench_canaries()
                out["canaries"] = canary_res
                if not canary_res["ok"]:
                    out.update({
                        "ok": False,
                        "admitted": False,
                        "verdict": "BLOCK_HARNESS_EXPLOIT",
                        "error": "canary_exploited",
                        "error_code": E_ORACLE_FAILURE,
                    })
                    return out

            # Tier 0c: Tsotchke-chan active holds veto
            if bool(args.get("check_holds", True)):
                ts_bin, _ = self.discovery.find_tsotchke()
                holds_res = check_tsotchke_holds(tsotchke_bin=ts_bin, env=self.env)
                out["tsotchke_holds"] = holds_res
                if holds_res["has_active_holds"]:
                    out.update({
                        "ok": False,
                        "admitted": False,
                        "verdict": "BLOCK_HOLD_VETO",
                        "error": "hold_veto",
                        "error_code": E_HOLD_VETO,
                    })
                    return out

            # Layer 5: Conformal drift sentinel (if residual streams provided)
            in_l = args.get("in_dist_losses")
            ood_l = args.get("held_out_losses")
            if isinstance(in_l, list) and isinstance(ood_l, list) and in_l:
                sentinel = SequentialDriftSentinel(eps_tol=eps_tol, alpha=alpha)
                d_res = sentinel.update_batch(in_l, ood_l)
                out["drift"] = d_res.to_dict()
                if d_res.halt:
                    out.update({"ok": False, "admitted": False, "verdict": "HALT_DRIFT"})
                    return out

            # Tier 2: Statistical gate (asymmetric e-process / Fishtest / e-BH)
            verdict = "CONTINUE"
            admitted = False
            if isinstance(args.get("observations"), list) and args["observations"]:
                g_res = evaluate_asymmetric_gate(
                    args["observations"],
                    loc_delta=int(args.get("loc_delta", 0)),
                    complexity_delta=int(args.get("complexity_delta", 0)),
                    alpha=alpha,
                    delta_min=delta_min,
                    delta_tol=delta_tol,
                )
                out["asymmetric"] = g_res.to_dict()
                verdict = g_res.verdict
                admitted = g_res.admitted

            if isinstance(args.get("pentanomial"), list) and len(args["pentanomial"]) == 5:
                f_res = fishtest_pentanomial_gsprt(
                    args["pentanomial"], elo0=elo0, elo1=elo1, alpha=alpha, beta=beta
                )
                out["fishtest"] = f_res.to_dict()
                if "asymmetric" not in out:
                    verdict = f_res.verdict
                    admitted = f_res.verdict == "H1_ACCEPT"

            if isinstance(args.get("candidate_e_values"), dict) and args["candidate_e_values"]:
                ebh_res = ebh_select(args["candidate_e_values"], alpha=alpha)
                out["ebh"] = ebh_res.to_dict()

            out.update({"ok": True, "admitted": admitted, "verdict": verdict})
            return out
        except ValueError as exc:
            return {"ok": False, "error": "invalid_argument", "message": str(exc)}

    def tool_eshkol_emi_fuzz(self, args: Dict[str, Any]) -> Dict[str, Any]:
        mode = str(args.get("mode") or "mutate")
        if mode == "oracle":
            oracle = str(args.get("oracle") or "ad_adjoint")
            generators = {
                "ad_adjoint": generate_ad_adjoint_oracle,
                "complex_step": generate_complex_step_oracle,
                "schwarz_hessian": generate_schwarz_hessian_oracle,
                "symplectic": generate_symplectic_reversibility_oracle,
            }
            gen = generators.get(oracle)
            if gen is None:
                return {
                    "ok": False,
                    "error": "invalid_argument",
                    "message": f"Unsupported oracle '{oracle}'.",
                }
            res = gen()
            return {"ok": bool(res.get("reference_ok", True)), "mode": "oracle", **res}

        if mode != "mutate":
            return {"ok": False, "error": "invalid_argument", "message": f"Unsupported mode '{mode}'."}

        source = args.get("source")
        if not isinstance(source, str) or not source.strip():
            return {
                "ok": False,
                "error": "invalid_argument",
                "message": "'source' must be a non-empty Eshkol source string for mode='mutate'.",
            }
        strategy = str(args.get("strategy") or "hermes")
        seed = int(args.get("seed", 0))
        max_mutations = max(1, min(int(args.get("max_mutations", 3)), 32))

        try:
            if strategy == "orion":
                m_res = mutate_orion(source, seed=seed)
            elif strategy == "athena":
                m_res = mutate_athena(source, seed=seed, max_mutations=max_mutations)
            elif strategy == "hermes":
                m_res = mutate_hermes(source, seed=seed, max_mutations=max_mutations)
            elif strategy == "all":
                r1 = mutate_orion(source, seed=seed)
                r2 = mutate_athena(r1.mutated_source, seed=seed + 1, max_mutations=max_mutations)
                r3 = mutate_hermes(r2.mutated_source, seed=seed + 2, max_mutations=max_mutations)
                payload: Dict[str, Any] = {
                    "ok": True,
                    "mode": "mutate",
                    "strategy": "all",
                    "seed": seed,
                    "mutations_applied": r1.mutations_applied + r2.mutations_applied + r3.mutations_applied,
                    "original_sha256": r1.original_sha256,
                    "mutated_sha256": r3.mutated_sha256,
                    "mutated_source": r3.mutated_source,
                    "details": r1.details + r2.details + r3.details,
                }
                if bool(args.get("verify_equivalence", False)):
                    payload["equivalence"] = self._verify_emi_equivalence(
                        source, r3.mutated_source, _clamp_timeout(args.get("timeout_sec"))
                    )
                    if payload["equivalence"].get("diverged") or payload["equivalence"].get("timed_out"):
                        payload["ok"] = False
                        if payload["equivalence"].get("timed_out"):
                            payload["error"] = "timeout"
                            payload["error_code"] = E_TIMEOUT
                return payload
            else:
                return {
                    "ok": False,
                    "error": "invalid_argument",
                    "message": f"Unsupported EMI strategy '{strategy}'.",
                }
        except ValueError as exc:
            return {"ok": False, "error": "parse_error", "message": str(exc)}

        payload = {"ok": True, "mode": "mutate", **m_res.to_dict()}
        if bool(args.get("verify_equivalence", False)):
            payload["equivalence"] = self._verify_emi_equivalence(
                source, m_res.mutated_source, _clamp_timeout(args.get("timeout_sec"))
            )
            if payload["equivalence"].get("diverged") or payload["equivalence"].get("timed_out"):
                payload["ok"] = False
                if payload["equivalence"].get("timed_out"):
                    payload["error"] = "timeout"
                    payload["error_code"] = E_TIMEOUT
        return payload

    def _verify_emi_equivalence(
        self,
        original_source: str,
        mutated_source: str,
        timeout_sec: float,
    ) -> Dict[str, Any]:
        run_bin, _ = self.discovery.find_eshkol_run()
        if run_bin is None:
            return {
                "checked": False,
                "classification": "unchecked",
                "timed_out": False,
                "diverged": False,
                "reason": "eshkol-run binary not available",
            }
        with tempfile.TemporaryDirectory(prefix="eshkol_emi_") as td:
            orig_p = Path(td) / "orig.esk"
            mut_p = Path(td) / "mut.esk"
            orig_p.write_text(original_source, encoding="utf-8")
            mut_p.write_text(mutated_source, encoding="utf-8")
            r_orig = _run_subprocess([str(run_bin), "-r", str(orig_p)], timeout_sec=timeout_sec, cwd=self.repo_root, env=self.env)
            r_mut = _run_subprocess([str(run_bin), "-r", str(mut_p)], timeout_sec=timeout_sec, cwd=self.repo_root, env=self.env)
        return classify_emi_equivalence(r_orig, r_mut)

    def tool_eshkol_qd_archive(self, args: Dict[str, Any]) -> Dict[str, Any]:
        action = args.get("action")
        if action not in ("summary", "add", "list", "get_cell", "best"):
            return {
                "ok": False,
                "error": "invalid_argument",
                "message": f"Unsupported archive action '{action}'.",
            }
        raw_path = args.get("archive_path")
        archive_path = (
            Path(str(raw_path)).expanduser()
            if raw_path
            else (self.repo_root / ".icc" / "ratchet" / "cma_mae_archive.json")
        )
        try:
            if archive_path.is_file():
                archive = CMAMAEArchive.load(archive_path)
            else:
                archive = CMAMAEArchive(
                    alpha=float(args.get("alpha", 0.1)),
                    min_score=float(args.get("min_score", 0.0)),
                )

            if action == "summary":
                return {"ok": True, "action": action, "archive_path": str(archive_path), **archive.summary()}
            if action == "list":
                return {
                    "ok": True,
                    "action": action,
                    "archive_path": str(archive_path),
                    "cells": archive.list_elites(),
                    "occupied_cells": archive.cell_count,
                }
            if action == "best":
                best = archive.best_elite()
                return {
                    "ok": True,
                    "action": action,
                    "archive_path": str(archive_path),
                    "best_elite": best.to_dict() if best is not None else None,
                }

            for req_key in ("subsystem", "ir_size_bucket", "precision_mode", "target_backend"):
                if not isinstance(args.get(req_key), str) or not str(args[req_key]).strip():
                    return {
                        "ok": False,
                        "error": "invalid_argument",
                        "message": f"'{req_key}' must be a non-empty string for action='{action}'.",
                    }
            niche = NicheKey(
                subsystem=str(args["subsystem"]).strip(),
                ir_size_bucket=str(args["ir_size_bucket"]).strip(),
                precision_mode=str(args["precision_mode"]).strip(),
                target_backend=str(args["target_backend"]).strip(),
            )
            if action == "get_cell":
                cell = archive.get_cell(niche)
                return {
                    "ok": True,
                    "action": action,
                    "archive_path": str(archive_path),
                    "found": cell is not None,
                    "cell": cell.to_dict() if cell is not None else None,
                }

            # action == "add"
            cid = args.get("candidate_id")
            fit = args.get("fitness")
            psha = args.get("patch_sha256")
            if not isinstance(cid, str) or not cid.strip():
                return {"ok": False, "error": "invalid_argument", "message": "'candidate_id' is required."}
            if fit is None:
                return {"ok": False, "error": "invalid_argument", "message": "'fitness' is required."}
            if not isinstance(psha, str) or not psha.strip():
                return {"ok": False, "error": "invalid_argument", "message": "'patch_sha256' is required."}

            rec = CandidateRecord(
                candidate_id=cid.strip(),
                fitness=float(fit),
                patch_sha256=psha.strip(),
                niche=niche,
                metrics=dict(args.get("metrics") or {}),
                metadata=dict(args.get("metadata") or {}),
            )
            archive, add_res = CMAMAEArchive.add_and_save(
                archive_path,
                rec,
                alpha=float(args.get("alpha", 0.1)),
                min_score=float(args.get("min_score", 0.0)),
            )
            return {
                "ok": True,
                "action": action,
                "archive_path": str(archive_path),
                "qd_score": archive.qd_score,
                "occupied_cells": archive.cell_count,
                **add_res,
            }
        except ValueError as exc:
            return {"ok": False, "error": "invalid_argument", "message": str(exc)}

    def tool_eshkol_ratchet_ledger(self, args: Dict[str, Any]) -> Dict[str, Any]:
        action = args.get("action")
        if action not in ("verify", "append", "head", "list"):
            return {
                "ok": False,
                "error": "invalid_argument",
                "message": f"Unsupported ledger action '{action}'.",
            }
        raw_path = args.get("ledger_path")
        ledger_path = (
            Path(str(raw_path)).expanduser()
            if raw_path
            else (self.repo_root / ".icc" / "ratchet" / "continuity_ledger.jsonl")
        )
        ledger = RatchetContinuityLedger(ledger_path)

        try:
            if action == "verify":
                res = ledger.verify_chain()
                return {"ok": res["ok"], "action": action, "ledger_path": str(ledger_path), **res}
            if action == "head":
                next_seq, head_hash = ledger.chain_head()
                return {
                    "ok": True,
                    "action": action,
                    "ledger_path": str(ledger_path),
                    "length": next_seq,
                    "chain_head": head_hash,
                }
            if action == "list":
                entries = [e.to_dict() for e in ledger.read_entries()]
                return {
                    "ok": True,
                    "action": action,
                    "ledger_path": str(ledger_path),
                    "length": len(entries),
                    "entries": entries,
                }

            # action == "append"
            required_strs = (
                "parent_sha",
                "tcb_manifest_sha256",
                "candidate_patch_sha256",
                "frozen_snapshot_sha256",
                "verdict",
                "new_sha",
            )
            for rk in required_strs:
                if not isinstance(args.get(rk), str) or not str(args[rk]).strip():
                    return {
                        "ok": False,
                        "error": "invalid_argument",
                        "message": f"'{rk}' must be a non-empty string for action='append'.",
                    }
            entry = ledger.append(
                parent_sha=str(args["parent_sha"]).strip(),
                tcb_manifest_sha256=str(args["tcb_manifest_sha256"]).strip(),
                candidate_patch_sha256=str(args["candidate_patch_sha256"]).strip(),
                frozen_snapshot_sha256=str(args["frozen_snapshot_sha256"]).strip(),
                oracle_receipt_hashes=dict(args.get("oracle_receipt_hashes") or {}),
                e_process_state=dict(args.get("e_process_state") or {}),
                nogood_chain_head=str(args.get("nogood_chain_head") or ""),
                verdict=str(args["verdict"]).strip(),
                new_sha=str(args["new_sha"]).strip(),
            )
            return {
                "ok": True,
                "action": action,
                "ledger_path": str(ledger_path),
                "entry": entry.to_dict(),
            }
        except ValueError as exc:
            return {"ok": False, "error": "ledger_error", "message": str(exc)}

    # ------------------------------------------------------------------
    # v2.2 Production Tools: Oracle Suite, Mesh Exec, Frontier Propose
    # ------------------------------------------------------------------

    def _find_lean_bin(self) -> Optional[Path]:
        for key in ("ESHKOL_LEAN_BIN", "LEAN"):
            raw = self.env.get(key)
            if raw:
                p = Path(raw).expanduser()
                return p.resolve() if _is_executable_file(p) else None
        found = shutil.which("lean", path=self.env.get("PATH", ""))
        if found:
            p = Path(found)
            if _is_executable_file(p):
                return p.resolve()
        return None

    def tool_eshkol_oracle_suite(self, args: Dict[str, Any]) -> Dict[str, Any]:
        raw_oracles = args.get("oracles", list(ALLOWED_ORACLE_NAMES))
        if (
            not isinstance(raw_oracles, list)
            or not raw_oracles
            or not all(isinstance(o, str) and o in ALLOWED_ORACLE_NAMES for o in raw_oracles)
        ):
            return {
                "ok": False,
                "error": "invalid_argument",
                "error_code": E_INVALID_ARGS,
                "message": f"'oracles' must be a non-empty list of names from {', '.join(ALLOWED_ORACLE_NAMES)}.",
            }
        # Deduplicate while preserving order.
        selected: List[str] = []
        for o in raw_oracles:
            if o not in selected:
                selected.append(o)

        timeout_sec = _clamp_timeout(args.get("timeout_sec"))
        fail_fast = bool(args.get("fail_fast", False))
        certcheck_path_arg = args.get("certcheck_path")
        lean_files_arg = args.get("lean_files")
        if lean_files_arg is not None and (
            not isinstance(lean_files_arg, list)
            or not all(isinstance(f, str) and f.strip() for f in lean_files_arg)
        ):
            return {
                "ok": False,
                "error": "invalid_argument",
                "error_code": E_INVALID_ARGS,
                "message": "'lean_files' must be a list of non-empty filenames.",
            }

        suite_start = time.monotonic()
        receipts: List[Dict[str, Any]] = []
        counts = {"passed": 0, "failed": 0, "skipped": 0, "timed_out": 0, "total": 0}
        first_error_code: Optional[str] = None

        run_bin, run_searched = self.discovery.find_eshkol_run()

        for oracle in selected:
            counts["total"] += 1
            if oracle == "certcheck":
                script = self.repo_root / "tools" / "certcheck" / "eshkol_certcheck.py"
                if not script.is_file():
                    rec = {
                        "oracle": oracle,
                        "ok": False,
                        "status": "missing_binary",
                        "error_code": E_MISSING_BINARY,
                        "message": f"Certificate checker not found at {script}.",
                        "elapsed_ms": 0.0,
                    }
                    counts["failed"] += 1
                    first_error_code = first_error_code or E_MISSING_BINARY
                    receipts.append(rec)
                    if fail_fast:
                        break
                    continue

                if isinstance(certcheck_path_arg, str) and certcheck_path_arg.strip():
                    target = Path(certcheck_path_arg.strip()).expanduser()
                    target = target.resolve() if target.is_absolute() else (self.repo_root / target).resolve()
                else:
                    target = (self.repo_root / "tests" / "certificates" / "fixtures").resolve()

                if not target.exists():
                    rec = {
                        "oracle": oracle,
                        "ok": False,
                        "status": "fail",
                        "error_code": E_INVALID_ARGS,
                        "message": f"Certificate target path does not exist: {target}",
                        "elapsed_ms": 0.0,
                    }
                    counts["failed"] += 1
                    first_error_code = first_error_code or E_INVALID_ARGS
                    receipts.append(rec)
                    if fail_fast:
                        break
                    continue

                cmd = [sys.executable, str(script), "--strict"]
                if target.is_dir():
                    cmd.extend(["--dir", str(target)])
                else:
                    cmd.append(str(target))
                res = _run_subprocess(
                cmd,
                timeout_sec=timeout_sec,
                cwd=self.repo_root,
                env=self.discovery.runner_subprocess_env(),
            )
                if res["timed_out"]:
                    status, ok_flag, ecode = "timeout", False, E_TIMEOUT
                    counts["timed_out"] += 1
                elif res["exit_code"] == 0:
                    status, ok_flag, ecode = "pass", True, None
                    counts["passed"] += 1
                else:
                    status, ok_flag, ecode = "fail", False, E_ORACLE_FAILURE
                    counts["failed"] += 1
                if ecode and first_error_code is None:
                    first_error_code = ecode
                receipts.append({
                    "oracle": oracle,
                    "ok": ok_flag,
                    "status": status,
                    "command": cmd,
                    **({"error_code": ecode} if ecode else {}),
                    **res,
                })

            elif oracle == "sat":
                script = self.repo_root / "scripts" / "run_sat_proof_gate.py"
                if not script.is_file():
                    rec = {
                        "oracle": oracle,
                        "ok": False,
                        "status": "missing_binary",
                        "error_code": E_MISSING_BINARY,
                        "message": f"SAT proof gate script not found at {script}.",
                        "elapsed_ms": 0.0,
                    }
                    counts["failed"] += 1
                    first_error_code = first_error_code or E_MISSING_BINARY
                    receipts.append(rec)
                    if fail_fast:
                        break
                    continue
                if run_bin is None:
                    rec = {
                        "oracle": oracle,
                        "ok": False,
                        "status": "missing_binary",
                        "error_code": E_MISSING_BINARY,
                        "message": "Required binary 'eshkol-run' not found for SAT proof gate.",
                        "searched": run_searched,
                        "elapsed_ms": 0.0,
                    }
                    counts["skipped"] += 1
                    first_error_code = first_error_code or E_MISSING_BINARY
                    receipts.append(rec)
                    continue
                cmd = [
                    sys.executable,
                    str(script),
                    "--eshkol-bin",
                    str(run_bin),
                    "--source-root",
                    str(self.repo_root),
                ]
                res = _run_subprocess(
                cmd,
                timeout_sec=timeout_sec,
                cwd=self.repo_root,
                env=self.discovery.runner_subprocess_env(),
            )
                if res["timed_out"]:
                    status, ok_flag, ecode = "timeout", False, E_TIMEOUT
                    counts["timed_out"] += 1
                elif res["exit_code"] == 0:
                    status, ok_flag, ecode = "pass", True, None
                    counts["passed"] += 1
                elif res["exit_code"] == 77:
                    status, ok_flag, ecode = "skip", True, None
                    counts["skipped"] += 1
                else:
                    status, ok_flag, ecode = "fail", False, E_ORACLE_FAILURE
                    counts["failed"] += 1
                if ecode and first_error_code is None:
                    first_error_code = ecode
                receipts.append({
                    "oracle": oracle,
                    "ok": ok_flag,
                    "status": status,
                    "command": cmd,
                    **({"error_code": ecode} if ecode else {}),
                    **res,
                })

            elif oracle == "sympy":
                script = self.repo_root / "scripts" / "sympy_exact_ad_oracle.py"
                if not script.is_file():
                    rec = {
                        "oracle": oracle,
                        "ok": False,
                        "status": "missing_binary",
                        "error_code": E_MISSING_BINARY,
                        "message": f"SymPy AD oracle script not found at {script}.",
                        "elapsed_ms": 0.0,
                    }
                    counts["failed"] += 1
                    first_error_code = first_error_code or E_MISSING_BINARY
                    receipts.append(rec)
                    if fail_fast:
                        break
                    continue
                if run_bin is None:
                    rec = {
                        "oracle": oracle,
                        "ok": False,
                        "status": "missing_binary",
                        "error_code": E_MISSING_BINARY,
                        "message": "Required binary 'eshkol-run' not found for SymPy exact AD oracle.",
                        "searched": run_searched,
                        "elapsed_ms": 0.0,
                    }
                    counts["skipped"] += 1
                    first_error_code = first_error_code or E_MISSING_BINARY
                    receipts.append(rec)
                    continue
                cmd = [
                    sys.executable,
                    str(script),
                    "--eshkol-run",
                    str(run_bin),
                    "--lib-dir",
                    str(run_bin.parent),
                ]
                res = _run_subprocess(
                cmd,
                timeout_sec=timeout_sec,
                cwd=self.repo_root,
                env=self.discovery.runner_subprocess_env(),
            )
                if res["timed_out"]:
                    status, ok_flag, ecode = "timeout", False, E_TIMEOUT
                    counts["timed_out"] += 1
                elif res["exit_code"] == 0:
                    status, ok_flag, ecode = "pass", True, None
                    counts["passed"] += 1
                elif res["exit_code"] == 77:
                    status, ok_flag, ecode = "skip", True, None
                    counts["skipped"] += 1
                else:
                    status, ok_flag, ecode = "fail", False, E_ORACLE_FAILURE
                    counts["failed"] += 1
                if ecode and first_error_code is None:
                    first_error_code = ecode
                receipts.append({
                    "oracle": oracle,
                    "ok": ok_flag,
                    "status": status,
                    "command": cmd,
                    **({"error_code": ecode} if ecode else {}),
                    **res,
                })

            elif oracle == "rosette":
                script = self.repo_root / "scripts" / "run_rosette_oracle.sh"
                if not script.is_file():
                    rec = {
                        "oracle": oracle,
                        "ok": False,
                        "status": "missing_binary",
                        "error_code": E_MISSING_BINARY,
                        "message": f"Rosette oracle script not found at {script}.",
                        "elapsed_ms": 0.0,
                    }
                    counts["failed"] += 1
                    first_error_code = first_error_code or E_MISSING_BINARY
                    receipts.append(rec)
                    if fail_fast:
                        break
                    continue
                cmd = ["bash", str(script)]
                run_env = dict(self.env)
                if run_bin is not None:
                    run_env.setdefault("BUILD_DIR", str(run_bin.parent))
                res = _run_subprocess(cmd, timeout_sec=timeout_sec, cwd=self.repo_root, env=run_env)
                if res["timed_out"]:
                    status, ok_flag, ecode = "timeout", False, E_TIMEOUT
                    counts["timed_out"] += 1
                elif res["exit_code"] == 0:
                    status, ok_flag, ecode = "pass", True, None
                    counts["passed"] += 1
                elif res["exit_code"] == 77:
                    status, ok_flag, ecode = "skip", True, None
                    counts["skipped"] += 1
                else:
                    status, ok_flag, ecode = "fail", False, E_ORACLE_FAILURE
                    counts["failed"] += 1
                if ecode and first_error_code is None:
                    first_error_code = ecode
                receipts.append({
                    "oracle": oracle,
                    "ok": ok_flag,
                    "status": status,
                    "command": cmd,
                    **({"error_code": ecode} if ecode else {}),
                    **res,
                })

            elif oracle == "lean":
                lean_dir = (self.repo_root / "proofs" / "lean").resolve()
                if not lean_dir.is_dir():
                    rec = {
                        "oracle": oracle,
                        "ok": False,
                        "status": "fail",
                        "error_code": E_INVALID_ARGS,
                        "message": f"Lean proofs directory not found at {lean_dir}.",
                        "elapsed_ms": 0.0,
                    }
                    counts["failed"] += 1
                    first_error_code = first_error_code or E_INVALID_ARGS
                    receipts.append(rec)
                    if fail_fast:
                        break
                    continue

                if lean_files_arg:
                    targets: List[Path] = []
                    bad_file: Optional[str] = None
                    for lf in lean_files_arg:
                        cand = (lean_dir / lf).resolve()
                        if not str(cand).startswith(str(lean_dir) + os.sep) or not cand.is_file():
                            bad_file = lf
                            break
                        targets.append(cand)
                    if bad_file is not None:
                        rec = {
                            "oracle": oracle,
                            "ok": False,
                            "status": "fail",
                            "error_code": E_INVALID_ARGS,
                            "message": f"Lean proof file not found under proofs/lean/: {bad_file}",
                            "elapsed_ms": 0.0,
                        }
                        counts["failed"] += 1
                        first_error_code = first_error_code or E_INVALID_ARGS
                        receipts.append(rec)
                        if fail_fast:
                            break
                        continue
                else:
                    targets = sorted(lean_dir.glob("*.lean"))

                lean_bin = self._find_lean_bin()
                if lean_bin is None:
                    rec = {
                        "oracle": oracle,
                        "ok": False,
                        "status": "missing_binary",
                        "error_code": E_MISSING_BINARY,
                        "message": "Lean 4 executable ('lean') not found on PATH / ESHKOL_LEAN_BIN.",
                        "discovered_files": [p.name for p in targets],
                        "elapsed_ms": 0.0,
                    }
                    counts["skipped"] += 1
                    first_error_code = first_error_code or E_MISSING_BINARY
                    receipts.append(rec)
                    continue

                lean_start = time.monotonic()
                file_results: List[Dict[str, Any]] = []
                any_failed = False
                any_timeout = False
                for tf in targets:
                    remaining = max(MIN_TIMEOUT_SEC, timeout_sec - (time.monotonic() - lean_start))
                    r = _run_subprocess(
                        [str(lean_bin), str(tf)],
                        timeout_sec=remaining,
                        cwd=lean_dir,
                        env=self.env,
                    )
                    f_ok = (not r["timed_out"]) and (r["exit_code"] == 0)
                    file_results.append({
                        "file": tf.name,
                        "ok": f_ok,
                        "exit_code": r["exit_code"],
                        "timed_out": r["timed_out"],
                        "elapsed_ms": r["elapsed_ms"],
                        "stderr": r["stderr"],
                    })
                    if r["timed_out"]:
                        any_timeout = True
                        break
                    if not f_ok:
                        any_failed = True
                        if fail_fast:
                            break

                lean_ms = round((time.monotonic() - lean_start) * 1000.0, 2)
                if any_timeout:
                    status, ok_flag, ecode = "timeout", False, E_TIMEOUT
                    counts["timed_out"] += 1
                elif any_failed:
                    status, ok_flag, ecode = "fail", False, E_ORACLE_FAILURE
                    counts["failed"] += 1
                else:
                    status, ok_flag, ecode = "pass", True, None
                    counts["passed"] += 1
                if ecode and first_error_code is None:
                    first_error_code = ecode
                receipts.append({
                    "oracle": oracle,
                    "ok": ok_flag,
                    "status": status,
                    "lean_bin": str(lean_bin),
                    "files_checked": len(file_results),
                    "files": file_results,
                    "elapsed_ms": lean_ms,
                    **({"error_code": ecode} if ecode else {}),
                })

            if fail_fast and receipts and not receipts[-1].get("ok", False):
                break

        has_failure = counts["failed"] > 0 or counts["timed_out"] > 0
        if has_failure:
            verdict = "FAIL"
            overall_ok = False
        elif counts["skipped"] > 0 and counts["passed"] == 0:
            verdict = "SKIPPED"
            overall_ok = True
        elif counts["skipped"] > 0:
            verdict = "PARTIAL_SKIP"
            overall_ok = True
        else:
            verdict = "PASS"
            overall_ok = True

        unsupported_oracles = [
            str(r.get("oracle"))
            for r in receipts
            if r.get("status") == "missing_binary"
        ]
        if counts["timed_out"] > 0:
            receipt_status = "timeout"
        elif unsupported_oracles and counts["passed"] == 0 and counts["failed"] == len(unsupported_oracles):
            receipt_status = "unsupported_backend"
        elif has_failure:
            receipt_status = "diverged"
        elif unsupported_oracles:
            receipt_status = "unsupported_backend"
        else:
            receipt_status = "equivalent"

        selected_bins = self.discovery.selected_binaries()
        compiler_ver = self.discovery.probe_version(run_bin) if run_bin is not None else None
        comparison_receipt = build_backend_comparison_receipt(
            repo_root=self.repo_root,
            selected_binaries=selected_bins,
            backends=selected,
            source=None,
            compiler_version=compiler_ver,
            status=receipt_status,
            stdout_match=(not has_failure and not unsupported_oracles) if receipts else None,
            exit_code_match=(not has_failure and not unsupported_oracles) if receipts else None,
            unsupported_backends=unsupported_oracles,
            details={"verdict": verdict, "counts": counts},
        )

        out: Dict[str, Any] = {
            "ok": overall_ok,
            "verdict": verdict,
            "oracles": selected,
            "counts": counts,
            "receipts": receipts,
            "comparison_receipt": comparison_receipt,
            "elapsed_ms": round((time.monotonic() - suite_start) * 1000.0, 2),
        }
        if not overall_ok:
            out["error"] = "oracle_suite_failed"
            out["error_code"] = first_error_code or E_ORACLE_FAILURE
        return out

