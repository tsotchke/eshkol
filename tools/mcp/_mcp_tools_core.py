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

class _McpToolsCoreMixin:
    def tool_eshkol_eval(self, args: Dict[str, Any]) -> Dict[str, Any]:
        source = args.get("source")
        if not isinstance(source, str) or not source.strip():
            return {
                "ok": False,
                "error": "invalid_argument",
                "message": "'source' must be a non-empty string.",
            }
        mode = args.get("mode", "jit")
        if mode not in ("jit", "aot", "vm"):
            return {
                "ok": False,
                "error": "invalid_argument",
                "message": f"Unsupported mode '{mode}'. Expected 'jit', 'aot', or 'vm'.",
            }
        timeout_sec = _clamp_timeout(args.get("timeout_sec"))
        no_stdlib = bool(args.get("no_stdlib", False))
        strict_types = bool(args.get("strict_types", False))

        with tempfile.TemporaryDirectory(prefix="eshkol_mcp_eval_") as tmpdir:
            tmp = Path(tmpdir)
            src_path = tmp / "program.esk"
            src_path.write_text(source, encoding="utf-8")

            if mode == "vm":
                vm_bin, searched = self.discovery.find_eshkol_vm()
                if vm_bin is None:
                    return _binary_not_found_error("eshkol-vm-standalone", searched)
                stdlib_dir, _, _ = self.discovery.find_stdlib_dir()
                vm_env = self.discovery.vm_subprocess_env()
                cmd = [str(vm_bin), str(src_path)]
                res = _run_subprocess(
                    cmd,
                    timeout_sec=timeout_sec,
                    cwd=self.repo_root,
                    env=vm_env,
                    sandbox=True,
                )
                diag = classify_vm_diagnostic(
                    exit_code=res["exit_code"],
                    timed_out=res["timed_out"],
                    stdout=res["stdout"],
                    stderr=res["stderr"],
                    stdlib_dir=stdlib_dir,
                )
                ok = diag is None
                return {
                    "ok": ok,
                    "mode": mode,
                    "error": diag,
                    "diagnostic": diag,
                    **({"error_code": E_TIMEOUT} if res["timed_out"] else {}),
                    **res,
                }

            run_bin, searched = self.discovery.find_eshkol_run()
            if run_bin is None:
                return _binary_not_found_error("eshkol-run", searched)

            runner_env = self.discovery.runner_subprocess_env()
            flags: List[str] = []
            if no_stdlib:
                flags.append("-n")
            if strict_types:
                flags.append("--types=strict")

            if mode == "jit":
                cmd = [str(run_bin), *flags, "-r", str(src_path)]
                res = _run_subprocess(
                    cmd,
                    timeout_sec=timeout_sec,
                    cwd=self.repo_root,
                    env=runner_env,
                    sandbox=True,
                )
                stdlib_missing = is_stdlib_missing_output(res["stdout"], res["stderr"])
                ok = (not res["timed_out"]) and (res["exit_code"] == 0) and (not stdlib_missing)
                err = (
                    "timeout"
                    if res["timed_out"]
                    else ("stdlib_not_found" if stdlib_missing else (None if ok else "execution_failed"))
                )
                return {
                    "ok": ok,
                    "mode": mode,
                    "error": err,
                    "diagnostic": err,
                    **({"error_code": E_TIMEOUT} if res["timed_out"] else {}),
                    **res,
                }

            # mode == "aot"
            out_bin = tmp / "program_aot"
            compile_cmd = [str(run_bin), *flags, "-o", str(out_bin), str(src_path)]
            compile_res = _run_subprocess(
                compile_cmd,
                timeout_sec=timeout_sec,
                cwd=self.repo_root,
                env=runner_env,
                sandbox=True,
            )
            if compile_res["timed_out"] or compile_res["exit_code"] != 0:
                stdlib_missing = is_stdlib_missing_output(compile_res["stdout"], compile_res["stderr"])
                err = (
                    "timeout"
                    if compile_res["timed_out"]
                    else ("stdlib_not_found" if stdlib_missing else "compile_failed")
                )
                return {
                    "ok": False,
                    "mode": mode,
                    "stage": "compile",
                    "error": err,
                    "diagnostic": err,
                    **({"error_code": E_TIMEOUT} if compile_res["timed_out"] else {}),
                    **compile_res,
                }
            remaining = max(MIN_TIMEOUT_SEC, timeout_sec - (compile_res["elapsed_ms"] / 1000.0))
            run_res = _run_subprocess(
                [str(out_bin)],
                timeout_sec=remaining,
                cwd=self.repo_root,
                env=runner_env,
                sandbox=True,
            )
            total_ms = round(compile_res["elapsed_ms"] + run_res["elapsed_ms"], 2)
            ok = (not run_res["timed_out"]) and (run_res["exit_code"] == 0)
            return {
                "ok": ok,
                "mode": mode,
                "stage": "run",
                "error": "timeout" if run_res["timed_out"] else (None if ok else "execution_failed"),
                **({"error_code": E_TIMEOUT} if run_res["timed_out"] else {}),
                "exit_code": run_res["exit_code"],
                "stdout": run_res["stdout"],
                "stderr": run_res["stderr"],
                "stdout_truncated": run_res["stdout_truncated"],
                "stderr_truncated": run_res["stderr_truncated"],
                "timed_out": run_res["timed_out"],
                "elapsed_ms": total_ms,
                "compile_elapsed_ms": compile_res["elapsed_ms"],
                "run_elapsed_ms": run_res["elapsed_ms"],
            }

    def tool_eshkol_compile(self, args: Dict[str, Any]) -> Dict[str, Any]:
        source = args.get("source")
        if not isinstance(source, str) or not source.strip():
            return {
                "ok": False,
                "error": "invalid_argument",
                "message": "'source' must be a non-empty string.",
            }
        target = args.get("target", "native")
        if target not in ("native", "llvm-ir", "eskb"):
            return {
                "ok": False,
                "error": "invalid_argument",
                "message": f"Unsupported target '{target}'. Expected 'native', 'llvm-ir', or 'eskb'.",
            }
        timeout_sec = _clamp_timeout(args.get("timeout_sec"))
        output_path_arg = args.get("output_path")
        opt_level = args.get("opt_level")
        profile = args.get("profile")
        no_stdlib = bool(args.get("no_stdlib", False))
        strict_types = bool(args.get("strict_types", False))

        run_bin, searched = self.discovery.find_eshkol_run()
        if run_bin is None:
            return _binary_not_found_error("eshkol-run", searched)

        with tempfile.TemporaryDirectory(prefix="eshkol_mcp_compile_") as tmpdir:
            tmp = Path(tmpdir)
            src_path = tmp / "input.esk"
            src_path.write_text(source, encoding="utf-8")

            flags: List[str] = []
            if no_stdlib:
                flags.append("-n")
            if strict_types:
                flags.append("--types=strict")
            if opt_level is not None:
                try:
                    lvl = int(opt_level)
                except (TypeError, ValueError):
                    return {
                        "ok": False,
                        "error": "invalid_argument",
                        "message": "'opt_level' must be an integer 0..3.",
                    }
                if lvl < 0 or lvl > 3:
                    return {
                        "ok": False,
                        "error": "invalid_argument",
                        "message": "'opt_level' must be between 0 and 3.",
                    }
                flags.extend(["-O", str(lvl)])

            if target == "native":
                if profile:
                    flags.extend(["--profile", str(profile)])
                out_file = Path(output_path_arg).resolve() if output_path_arg else (tmp / "out_bin")
                if output_path_arg:
                    out_file.parent.mkdir(parents=True, exist_ok=True)
                cmd = [str(run_bin), *flags, "-o", str(out_file), str(src_path)]
                produced_path = out_file
            elif target == "llvm-ir":
                if profile:
                    flags.extend(["--profile", str(profile)])
                # Verified in exe/eshkol-run.cpp: dump_ir writes `<output>.ll`.
                prefix = tmp / "module_ir"
                cmd = [str(run_bin), *flags, "-i", "-o", str(prefix), str(src_path)]
                produced_path = Path(f"{prefix}.ll")
            else:  # target == "eskb"
                vm_profile = str(profile) if profile else "hosted-vm"
                out_file = Path(output_path_arg).resolve() if output_path_arg else (tmp / "module.eskb")
                if output_path_arg:
                    out_file.parent.mkdir(parents=True, exist_ok=True)
                cmd = [
                    str(run_bin),
                    "--profile",
                    vm_profile,
                    "--emit-eskb",
                    str(out_file),
                    *flags,
                    str(src_path),
                ]
                produced_path = out_file

            res = _run_subprocess(
                cmd,
                timeout_sec=timeout_sec,
                cwd=self.repo_root,
                env=self.discovery.runner_subprocess_env(),
            )
            ok = (not res["timed_out"]) and (res["exit_code"] == 0) and produced_path.is_file()

            payload: Dict[str, Any] = {
                "ok": ok,
                "target": target,
                "error": (
                    "timeout"
                    if res["timed_out"]
                    else (None if ok else ("artifact_missing" if res["exit_code"] == 0 else "compile_failed"))
                ),
                **res,
            }

            if produced_path.is_file():
                raw_bytes = produced_path.read_bytes()
                payload["artifact_bytes"] = len(raw_bytes)
                payload["artifact_sha256"] = hashlib.sha256(raw_bytes).hexdigest()
                if target == "llvm-ir":
                    if output_path_arg:
                        dest = Path(output_path_arg).resolve()
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        dest.write_bytes(raw_bytes)
                        payload["artifact_path"] = str(dest)
                    ir_text, ir_trunc = _decode_bounded(raw_bytes)
                    payload["ir"] = ir_text
                    payload["ir_truncated"] = ir_trunc
                elif output_path_arg:
                    payload["artifact_path"] = str(produced_path)

            return payload

    def tool_eshkol_vm_parity(self, args: Dict[str, Any]) -> Dict[str, Any]:
        source = args.get("source")
        if not isinstance(source, str) or not source.strip():
            return {
                "ok": False,
                "error": "invalid_argument",
                "message": "'source' must be a non-empty string.",
            }
        via_eskb = bool(args.get("via_eskb", True))
        timeout_sec = _clamp_timeout(args.get("timeout_sec"))

        run_bin, run_searched = self.discovery.find_eshkol_run()
        vm_bin, vm_searched = self.discovery.find_eshkol_vm()
        selected_bins = {
            "eshkol-run": str(run_bin) if run_bin is not None else None,
            "eshkol-vm": str(vm_bin) if vm_bin is not None else None,
        }
        compiler_ver = self.discovery.probe_version(run_bin) if run_bin is not None else None

        if run_bin is None:
            err = _binary_not_found_error("eshkol-run", run_searched)
            err["comparison_receipt"] = build_backend_comparison_receipt(
                repo_root=self.repo_root,
                selected_binaries=selected_bins,
                backends=["native", "vm"],
                source=source,
                compiler_version=compiler_ver,
                status="unsupported_backend",
                unsupported_backends=["native"] + (["vm"] if vm_bin is None else []),
                details={"via_eskb": via_eskb, "reason": "eshkol-run binary not found"},
            )
            return err

        if vm_bin is None:
            err = _binary_not_found_error("eshkol-vm-standalone", vm_searched)
            err["comparison_receipt"] = build_backend_comparison_receipt(
                repo_root=self.repo_root,
                selected_binaries=selected_bins,
                backends=["native", "vm"],
                source=source,
                compiler_version=compiler_ver,
                status="unsupported_backend",
                unsupported_backends=["vm"],
                details={"via_eskb": via_eskb, "reason": "eshkol-vm-standalone binary not found"},
            )
            return err

        total_start = time.monotonic()
        runner_env = self.discovery.runner_subprocess_env()
        vm_env = self.discovery.vm_subprocess_env()
        stdlib_dir, _, _ = self.discovery.find_stdlib_dir()
        with tempfile.TemporaryDirectory(prefix="eshkol_mcp_parity_") as tmpdir:
            tmp = Path(tmpdir)
            src_path = tmp / "parity.esk"
            src_path.write_text(source, encoding="utf-8")

            native_res = _run_subprocess(
                [str(run_bin), "-r", str(src_path)],
                timeout_sec=timeout_sec,
                cwd=self.repo_root,
                env=runner_env,
                sandbox=True,
            )

            eskb_emit_res: Optional[Dict[str, Any]] = None
            if via_eskb:
                eskb_path = tmp / "parity.eskb"
                eskb_emit_res = _run_subprocess(
                    [
                        str(run_bin),
                        "--profile",
                        "hosted-vm",
                        "--emit-eskb",
                        str(eskb_path),
                        str(src_path),
                    ],
                    timeout_sec=timeout_sec,
                    cwd=self.repo_root,
                    env=runner_env,
                    sandbox=True,
                )
                if eskb_emit_res["timed_out"] or eskb_emit_res["exit_code"] != 0 or not eskb_path.is_file():
                    total_ms = round((time.monotonic() - total_start) * 1000.0, 2)
                    receipt_status = "timeout" if eskb_emit_res["timed_out"] else "error"
                    stdlib_missing = is_stdlib_missing_output(
                        eskb_emit_res["stdout"], eskb_emit_res["stderr"]
                    )
                    err_diag = (
                        "timeout"
                        if eskb_emit_res["timed_out"]
                        else ("stdlib_not_found" if stdlib_missing else "eskb_emit_failed")
                    )
                    return {
                        "ok": False,
                        "parity": False,
                        "error": err_diag,
                        "diagnostic": err_diag,
                        "error_code": E_TIMEOUT if eskb_emit_res["timed_out"] else E_ORACLE_FAILURE,
                        "via_eskb": True,
                        "native": native_res,
                        "eskb_emit": eskb_emit_res,
                        "vm": None,
                        "elapsed_ms": total_ms,
                        "comparison_receipt": build_backend_comparison_receipt(
                            repo_root=self.repo_root,
                            selected_binaries=selected_bins,
                            backends=["native", "vm"],
                            source=source,
                            compiler_version=compiler_ver,
                            status=receipt_status,
                            details={"via_eskb": True, "stage": "eskb_emit", "diagnostic": err_diag},
                        ),
                    }
                vm_res = _run_subprocess(
                    [str(vm_bin), str(eskb_path)],
                    timeout_sec=timeout_sec,
                    cwd=self.repo_root,
                    env=vm_env,
                    sandbox=True,
                )
            else:
                vm_res = _run_subprocess(
                    [str(vm_bin), str(src_path)],
                    timeout_sec=timeout_sec,
                    cwd=self.repo_root,
                    env=vm_env,
                    sandbox=True,
                )

            total_ms = round((time.monotonic() - total_start) * 1000.0, 2)
            if native_res["timed_out"] or vm_res["timed_out"]:
                return {
                    "ok": False,
                    "parity": False,
                    "error": "timeout",
                    "diagnostic": "timeout",
                    "error_code": E_TIMEOUT,
                    "via_eskb": via_eskb,
                    "native": native_res,
                    "eskb_emit": eskb_emit_res,
                    "vm": vm_res,
                    "elapsed_ms": total_ms,
                    "comparison_receipt": build_backend_comparison_receipt(
                        repo_root=self.repo_root,
                        selected_binaries=selected_bins,
                        backends=["native", "vm"],
                        source=source,
                        compiler_version=compiler_ver,
                        status="timeout",
                        details={
                            "via_eskb": via_eskb,
                            "native_timed_out": native_res["timed_out"],
                            "vm_timed_out": vm_res["timed_out"],
                        },
                    ),
                }

            native_norm = _normalize_newlines(native_res["stdout"])
            vm_norm = _normalize_newlines(vm_res["stdout"])
            stdout_match = native_norm.encode("utf-8") == vm_norm.encode("utf-8")
            exit_code_match = native_res["exit_code"] == vm_res["exit_code"]

            stdout_diff = ""
            if not stdout_match:
                diff_lines = difflib.unified_diff(
                    native_norm.splitlines(keepends=True),
                    vm_norm.splitlines(keepends=True),
                    fromfile="native(stdout)",
                    tofile="vm(stdout)",
                )
                stdout_diff = "".join(diff_lines)
                if len(stdout_diff.encode("utf-8")) > MAX_OUTPUT_BYTES:
                    stdout_diff, _ = _decode_bounded(stdout_diff.encode("utf-8"))

            # Fail closed on VM execution failure or missing stdlib: NEVER report ok=True!
            vm_diag = classify_vm_diagnostic(
                exit_code=vm_res["exit_code"],
                timed_out=vm_res["timed_out"],
                stdout=vm_res["stdout"],
                stderr=vm_res["stderr"],
                stdlib_dir=stdlib_dir,
            )
            native_stdlib_missing = is_stdlib_missing_output(
                native_res["stdout"], native_res["stderr"]
            )
            if vm_diag is not None:
                return {
                    "ok": False,
                    "parity": False,
                    "error": vm_diag,
                    "diagnostic": vm_diag,
                    "error_code": E_ORACLE_FAILURE,
                    "stdout_match": stdout_match,
                    "exit_code_match": exit_code_match,
                    "stdout_diff": stdout_diff,
                    "via_eskb": via_eskb,
                    "native": native_res,
                    "eskb_emit": eskb_emit_res,
                    "vm": vm_res,
                    "elapsed_ms": total_ms,
                    "comparison_receipt": build_backend_comparison_receipt(
                        repo_root=self.repo_root,
                        selected_binaries=selected_bins,
                        backends=["native", "vm"],
                        source=source,
                        compiler_version=compiler_ver,
                        status="error",
                        stdout_match=stdout_match,
                        exit_code_match=exit_code_match,
                        details={"via_eskb": via_eskb, "diagnostic": vm_diag},
                    ),
                }
            if native_stdlib_missing or native_res["exit_code"] != 0:
                nat_diag = "stdlib_not_found" if native_stdlib_missing else "native_execution_failed"
                return {
                    "ok": False,
                    "parity": False,
                    "error": nat_diag,
                    "diagnostic": nat_diag,
                    "error_code": E_ORACLE_FAILURE,
                    "stdout_match": stdout_match,
                    "exit_code_match": exit_code_match,
                    "stdout_diff": stdout_diff,
                    "via_eskb": via_eskb,
                    "native": native_res,
                    "eskb_emit": eskb_emit_res,
                    "vm": vm_res,
                    "elapsed_ms": total_ms,
                    "comparison_receipt": build_backend_comparison_receipt(
                        repo_root=self.repo_root,
                        selected_binaries=selected_bins,
                        backends=["native", "vm"],
                        source=source,
                        compiler_version=compiler_ver,
                        status="error",
                        stdout_match=stdout_match,
                        exit_code_match=exit_code_match,
                        details={"via_eskb": via_eskb, "diagnostic": nat_diag},
                    ),
                }

            parity = stdout_match and exit_code_match
            diagnostic = None if parity else "result_mismatch"

            return {
                "ok": True,
                "parity": parity,
                "diagnostic": diagnostic,
                "stdout_match": stdout_match,
                "exit_code_match": exit_code_match,
                "stdout_diff": stdout_diff,
                "via_eskb": via_eskb,
                "native": native_res,
                "eskb_emit": eskb_emit_res,
                "vm": vm_res,
                "elapsed_ms": total_ms,
                "comparison_receipt": build_backend_comparison_receipt(
                    repo_root=self.repo_root,
                    selected_binaries=selected_bins,
                    backends=["native", "vm"],
                    source=source,
                    compiler_version=compiler_ver,
                    status="equivalent" if parity else "diverged",
                    stdout_match=stdout_match,
                    exit_code_match=exit_code_match,
                    details={"via_eskb": via_eskb, "diagnostic": diagnostic},
                ),
            }

    def tool_eshkol_gpu_emit(self, args: Dict[str, Any]) -> Dict[str, Any]:
        source = args.get("source")
        if not isinstance(source, str) or not source.strip():
            return {
                "ok": False,
                "error": "invalid_argument",
                "message": "'source' must be a non-empty string.",
            }
        backend = args.get("backend")
        if backend not in GPU_BACKEND_FLAGS:
            return {
                "ok": False,
                "error": "invalid_argument",
                "message": (
                    f"Unsupported backend '{backend}'. "
                    f"Expected one of: {', '.join(GPU_BACKEND_FLAGS.keys())}."
                ),
            }
        sf64 = bool(args.get("sf64", False))
        output_path_arg = args.get("output_path")
        timeout_sec = _clamp_timeout(args.get("timeout_sec"))

        gpu_bin, searched = self.discovery.find_eshkol_gpu_emit()
        if gpu_bin is None:
            return _binary_not_found_error("eshkol-gpu-emit", searched)

        cli_flag, ext, is_binary = GPU_BACKEND_FLAGS[backend]

        with tempfile.TemporaryDirectory(prefix="eshkol_mcp_gpu_") as tmpdir:
            tmp = Path(tmpdir)
            src_path = tmp / "law.esk"
            src_path.write_text(source, encoding="utf-8")
            out_path = Path(output_path_arg).resolve() if output_path_arg else (tmp / f"kernel{ext}")
            if output_path_arg:
                out_path.parent.mkdir(parents=True, exist_ok=True)

            cmd: List[str] = [str(gpu_bin)]
            if sf64:
                cmd.append("--gpu-sf64")
            cmd.extend([cli_flag, str(out_path), str(src_path)])

            res = _run_subprocess(
                cmd,
                timeout_sec=timeout_sec,
                cwd=self.repo_root,
                env=self.discovery.runner_subprocess_env(),
            )
            ok = (not res["timed_out"]) and (res["exit_code"] == 0) and out_path.is_file()

            payload: Dict[str, Any] = {
                "ok": ok,
                "backend": backend,
                "sf64": sf64,
                "cli_flag": cli_flag,
                "error": (
                    "timeout"
                    if res["timed_out"]
                    else (None if ok else ("artifact_missing" if res["exit_code"] == 0 else "emit_failed"))
                ),
                **res,
            }
            if output_path_arg and out_path.is_file():
                payload["artifact_path"] = str(out_path)

            if out_path.is_file():
                raw = out_path.read_bytes()
                payload["artifact_bytes"] = len(raw)
                payload["artifact_sha256"] = hashlib.sha256(raw).hexdigest()
                if is_binary:
                    payload["spirv_word_count"] = len(raw) // 4
                    capped = raw[:MAX_OUTPUT_BYTES]
                    payload["spirv_base64"] = base64.b64encode(capped).decode("ascii")
                    payload["spirv_truncated"] = len(raw) > MAX_OUTPUT_BYTES
                else:
                    code_text, code_trunc = _decode_bounded(raw)
                    payload["code"] = code_text
                    payload["code_truncated"] = code_trunc

            return payload

    def tool_eshkol_stdlib_search(self, args: Dict[str, Any]) -> Dict[str, Any]:
        query = args.get("query")
        if not isinstance(query, str) or not query.strip():
            return {
                "ok": False,
                "error": "invalid_argument",
                "message": "'query' must be a non-empty string.",
            }
        kind = args.get("kind", "all")
        if kind not in ("all", "define", "define-syntax", "provide"):
            return {
                "ok": False,
                "error": "invalid_argument",
                "message": f"Unsupported kind '{kind}'. Expected all, define, define-syntax, or provide.",
            }
        use_regex = bool(args.get("regex", False))
        raw_limit = args.get("limit", 50)
        try:
            limit = max(1, min(MAX_SEARCH_LIMIT, int(raw_limit)))
        except (TypeError, ValueError):
            limit = 50

        pattern: Optional[re.Pattern[str]] = None
        if use_regex:
            try:
                pattern = re.compile(query, re.IGNORECASE)
            except re.error as exc:
                return {
                    "ok": False,
                    "error": "invalid_regex",
                    "message": f"Invalid regex pattern: {exc}",
                }
        query_lower = query.lower()

        stdlib_root = self.repo_root / "lib" / "core"
        if not stdlib_root.is_dir():
            return {
                "ok": False,
                "error": "stdlib_not_found",
                "message": f"Standard library directory not found: {stdlib_root}",
            }

        matches: List[Dict[str, Any]] = []
        total_matches = 0
        files_scanned = 0

        for esk_file in sorted(stdlib_root.rglob("*.esk")):
            files_scanned += 1
            rel_path = esk_file.relative_to(self.repo_root).as_posix()
            for entry in _extract_esk_symbols(esk_file, rel_path):
                if kind != "all" and entry["kind"] != kind:
                    continue
                sym = entry["symbol"]
                matched = bool(pattern.search(sym)) if pattern is not None else (query_lower in sym.lower())
                if matched:
                    total_matches += 1
                    if len(matches) < limit:
                        matches.append(entry)

        return {
            "ok": True,
            "query": query,
            "kind": kind,
            "regex": use_regex,
            "files_scanned": files_scanned,
            "total_matches": total_matches,
            "truncated": total_matches > len(matches),
            "matches": matches,
        }

    def tool_eshkol_toolchain_info(self, _args: Dict[str, Any]) -> Dict[str, Any]:
        tc = self.discovery.describe_toolchain()
        exes = tc["executables"]
        stdlib_meta = tc["stdlib"]
        sdk_meta = tc["sdk"]
        readiness = self.discovery.probe_readiness(timeout_sec=2.0, toolchain=tc)

        run_bin = Path(exes["eshkol-run"]["path"]) if exes["eshkol-run"]["path"] else None
        vm_bin = Path(exes["eshkol-vm-standalone"]["path"]) if exes["eshkol-vm-standalone"]["path"] else None
        gpu_bin = Path(exes["eshkol-gpu-emit"]["path"]) if exes["eshkol-gpu-emit"]["path"] else None
        repl_bin = Path(exes["eshkol-repl"]["path"]) if exes["eshkol-repl"]["path"] else None
        icc_bin, _ = self.discovery.find_icc()
        tsotchke_bin, _ = self.discovery.find_tsotchke()
        certcheck_script = self.repo_root / "tools" / "certcheck" / "eshkol_certcheck.py"

        stdlib_root = (
            Path(stdlib_meta["core_dir"])
            if stdlib_meta.get("core_dir")
            else (self.repo_root / "lib" / "core")
        )
        stdlib_count = int(stdlib_meta.get("file_count", 0))

        version_text: Optional[str] = exes["eshkol-run"].get("version")
        features: Dict[str, str] = {}
        if run_bin is not None:
            feat_res = _run_subprocess(
                [str(run_bin), "--features"],
                timeout_sec=5.0,
                cwd=self.repo_root,
                env=self.discovery.runner_subprocess_env(),
            )
            if not feat_res["timed_out"] and feat_res["exit_code"] == 0:
                for line in feat_res["stdout"].splitlines():
                    if "=" in line:
                        k, v = line.split("=", 1)
                        features[k.strip()] = v.strip()

        available_backends: List[str] = []
        if run_bin is not None:
            available_backends.extend(["native-jit", "native-aot", "llvm-ir", "eskb-emit"])
        if vm_bin is not None:
            available_backends.append("vm")
        if run_bin is not None and vm_bin is not None:
            available_backends.append("vm-parity")
        if repl_bin is not None:
            available_backends.append("repl")
        if gpu_bin is not None:
            available_backends.extend([f"gpu:{name}" for name in GPU_BACKEND_FLAGS])

        return {
            "ok": True,
            "server": {"name": SERVER_NAME, "version": SERVER_VERSION},
            "repo_root": str(self.repo_root),
            "stdlib_dir": str(stdlib_root),
            "stdlib_file_count": stdlib_count,
            "stdlib": stdlib_meta,
            "sdk": sdk_meta,
            "executables": exes,
            "mixed_build": tc["mixed_build"],
            "mixed_build_details": tc["mixed_build_details"],
            "readiness": readiness,
            "binaries": {
                "eshkol_run": str(run_bin) if run_bin is not None else None,
                "eshkol_vm_standalone": str(vm_bin) if vm_bin is not None else None,
                "eshkol_gpu_emit": str(gpu_bin) if gpu_bin is not None else None,
                "eshkol_repl": str(repl_bin) if repl_bin is not None else None,
                "icc": str(icc_bin) if icc_bin is not None else None,
                "tsotchke_presence": str(tsotchke_bin) if tsotchke_bin is not None else None,
            },
            "bridges": {
                "icc": icc_bin is not None,
                "tsotchke_presence": tsotchke_bin is not None,
                "certcheck": certcheck_script.is_file(),
            },
            "eshkol_run_version": version_text,
            "eshkol_run_features": features,
            "available_backends": available_backends,
        }

    def tool_eshkol_repl_session(self, args: Dict[str, Any]) -> Dict[str, Any]:
        action = args.get("action", "eval")
        if action not in ("eval", "reset", "close", "list"):
            return {
                "ok": False,
                "error": "invalid_argument",
                "message": f"Unsupported action '{action}'. Expected eval, reset, close, or list.",
            }
        if action == "list":
            return self.repl_sessions.list_sessions()

        session_id = args.get("session_id", "default")
        if not isinstance(session_id, str) or not session_id.strip() or len(session_id) > 64:
            return {
                "ok": False,
                "error": "invalid_argument",
                "message": "'session_id' must be a non-empty string up to 64 characters.",
            }
        session_id = session_id.strip()

        if action == "close":
            return self.repl_sessions.close_session(session_id)
        if action == "reset":
            return self.repl_sessions.reset_session(session_id)

        source = args.get("source")
        if not isinstance(source, str) or not source.strip():
            return {
                "ok": False,
                "error": "invalid_argument",
                "message": "'source' must be a non-empty string when action='eval'.",
            }
        timeout_sec = _clamp_timeout(args.get("timeout_sec"))
        return self.repl_sessions.eval_in_session(session_id, source, timeout_sec)

    def tool_eshkol_ad_gradcheck(self, args: Dict[str, Any]) -> Dict[str, Any]:
        source = args.get("source")
        if not isinstance(source, str) or not source.strip():
            return {
                "ok": False,
                "error": "invalid_argument",
                "message": "'source' must be a non-empty string.",
            }
        fn_name = args.get("fn_name")
        if not isinstance(fn_name, str) or not _RE_SAFE_ESHKOL_IDENT.match(fn_name):
            return {
                "ok": False,
                "error": "invalid_argument",
                "message": "'fn_name' must be a valid Eshkol identifier without whitespace or delimiters.",
            }
        points = args.get("points")
        if not isinstance(points, list) or not points or len(points) > MAX_GRADCHECK_POINTS:
            return {
                "ok": False,
                "error": "invalid_argument",
                "message": f"'points' must be a non-empty list of 1..{MAX_GRADCHECK_POINTS} numbers or number vectors.",
            }
        try:
            eps = float(args.get("eps", 1e-6))
            tol = float(args.get("tol", 1e-5))
        except (TypeError, ValueError):
            return {
                "ok": False,
                "error": "invalid_argument",
                "message": "'eps' and 'tol' must be finite numbers.",
            }
        if not (math.isfinite(eps) and eps > 0.0) or not (math.isfinite(tol) and tol >= 0.0):
            return {
                "ok": False,
                "error": "invalid_argument",
                "message": "'eps' must be finite > 0 and 'tol' must be finite >= 0.",
            }
        timeout_sec = _clamp_timeout(args.get("timeout_sec"))

        normalized_points: List[Tuple[bool, Any]] = []
        expected_keys: List[Tuple[int, int]] = []
        for idx, pt in enumerate(points):
            if isinstance(pt, (int, float)) and not isinstance(pt, bool):
                val = float(pt)
                if not math.isfinite(val):
                    return {
                        "ok": False,
                        "error": "invalid_argument",
                        "message": f"Point at index {idx} is not finite.",
                    }
                normalized_points.append((False, val))
                expected_keys.append((idx, 0))
            elif isinstance(pt, list) and pt:
                vec: List[float] = []
                for d_idx, elem in enumerate(pt):
                    if not isinstance(elem, (int, float)) or isinstance(elem, bool):
                        return {
                            "ok": False,
                            "error": "invalid_argument",
                            "message": f"Vector element [{idx}][{d_idx}] must be a number.",
                        }
                    fval = float(elem)
                    if not math.isfinite(fval):
                        return {
                            "ok": False,
                            "error": "invalid_argument",
                            "message": f"Vector element [{idx}][{d_idx}] is not finite.",
                        }
                    vec.append(fval)
                    expected_keys.append((idx, d_idx))
                normalized_points.append((True, vec))
            else:
                return {
                    "ok": False,
                    "error": "invalid_argument",
                    "message": f"Point at index {idx} must be a float or non-empty list of floats.",
                }

        run_bin, searched = self.discovery.find_eshkol_run()
        if run_bin is None:
            return _binary_not_found_error("eshkol-run", searched)

        harness_lines: List[str] = [source.rstrip(), ""]
        eps_lit = repr(eps)
        for pidx, (is_vec, pt_val) in enumerate(normalized_points):
            if not is_vec:
                x_lit = repr(pt_val)
                harness_lines.append(
                    f"(let ((__ad (derivative {fn_name} {x_lit})) "
                    f"(__fd (/ (- ({fn_name} (+ {x_lit} {eps_lit})) "
                    f"({fn_name} (- {x_lit} {eps_lit}))) (* 2.0 {eps_lit})))) "
                    f'(display "__GRADCHECK__ ") (display {pidx}) (display " 0 ") '
                    f'(display __ad) (display " ") (display __fd) (newline))'
                )
            else:
                vec_lits = [repr(v) for v in pt_val]
                vec_expr = "#(" + " ".join(vec_lits) + ")"
                harness_lines.append(f"(let ((__g (gradient {fn_name} {vec_expr})))")
                for didx, v in enumerate(pt_val):
                    plus_lits = list(vec_lits)
                    minus_lits = list(vec_lits)
                    plus_lits[didx] = repr(v + eps)
                    minus_lits[didx] = repr(v - eps)
                    plus_expr = "#(" + " ".join(plus_lits) + ")"
                    minus_expr = "#(" + " ".join(minus_lits) + ")"
                    harness_lines.append(
                        f"  (let ((__ad (vref __g {didx})) "
                        f"(__fd (/ (- ({fn_name} {plus_expr}) ({fn_name} {minus_expr})) (* 2.0 {eps_lit})))) "
                        f'(display "__GRADCHECK__ ") (display {pidx}) (display " {didx} ") '
                        f'(display __ad) (display " ") (display __fd) (newline))'
                    )
                harness_lines.append(")")

        harness_src = "\n".join(harness_lines) + "\n"

        with tempfile.TemporaryDirectory(prefix="eshkol_mcp_gradcheck_") as tmpdir:
            src_path = Path(tmpdir) / "gradcheck.esk"
            src_path.write_text(harness_src, encoding="utf-8")
            res = _run_subprocess(
                [str(run_bin), "-r", str(src_path)],
                timeout_sec=timeout_sec,
                cwd=self.repo_root,
                env=self.env,
            )

        if res["timed_out"] or res["exit_code"] != 0:
            return {
                "ok": False,
                "passed": False,
                "fn_name": fn_name,
                "error": "timeout" if res["timed_out"] else "execution_failed",
                **res,
            }

        parsed: Dict[Tuple[int, int], Tuple[float, float]] = {}
        for line in res["stdout"].splitlines():
            stripped = line.strip()
            if not stripped.startswith("__GRADCHECK__ "):
                continue
            parts = stripped.split()
            if len(parts) != 5:
                continue
            try:
                pidx = int(parts[1])
                didx = int(parts[2])
                ad_val = float(parts[3])
                fd_val = float(parts[4])
            except ValueError:
                continue
            if not (math.isfinite(ad_val) and math.isfinite(fd_val)):
                return {
                    "ok": False,
                    "passed": False,
                    "fn_name": fn_name,
                    "error": "non_finite_gradient",
                    "message": f"Non-finite gradient value at point {pidx}, dim {didx}.",
                    **res,
                }
            parsed[(pidx, didx)] = (ad_val, fd_val)

        missing = [k for k in expected_keys if k not in parsed]
        if missing:
            return {
                "ok": False,
                "passed": False,
                "fn_name": fn_name,
                "error": "parse_failed",
                "message": f"Missing gradcheck output for entries: {missing[:8]}",
                **res,
            }

        max_abs_err = 0.0
        max_rel_err = 0.0
        all_passed = True
        breakdown: List[Dict[str, Any]] = []

        for pidx, (is_vec, pt_val) in enumerate(normalized_points):
            if not is_vec:
                ad_val, fd_val = parsed[(pidx, 0)]
                abs_err = abs(ad_val - fd_val)
                denom = max(1e-12, abs(ad_val), abs(fd_val))
                rel_err = abs_err / denom
                pt_ok = math.isclose(ad_val, fd_val, rel_tol=tol, abs_tol=tol)
                max_abs_err = max(max_abs_err, abs_err)
                max_rel_err = max(max_rel_err, rel_err)
                all_passed = all_passed and pt_ok
                breakdown.append({
                    "point_index": pidx,
                    "point": pt_val,
                    "ad": ad_val,
                    "fd": fd_val,
                    "abs_err": abs_err,
                    "rel_err": rel_err,
                    "passed": pt_ok,
                })
            else:
                ad_vec: List[float] = []
                fd_vec: List[float] = []
                abs_errs: List[float] = []
                rel_errs: List[float] = []
                pt_ok = True
                for didx in range(len(pt_val)):
                    ad_val, fd_val = parsed[(pidx, didx)]
                    abs_err = abs(ad_val - fd_val)
                    denom = max(1e-12, abs(ad_val), abs(fd_val))
                    rel_err = abs_err / denom
                    comp_ok = math.isclose(ad_val, fd_val, rel_tol=tol, abs_tol=tol)
                    ad_vec.append(ad_val)
                    fd_vec.append(fd_val)
                    abs_errs.append(abs_err)
                    rel_errs.append(rel_err)
                    max_abs_err = max(max_abs_err, abs_err)
                    max_rel_err = max(max_rel_err, rel_err)
                    pt_ok = pt_ok and comp_ok
                all_passed = all_passed and pt_ok
                breakdown.append({
                    "point_index": pidx,
                    "point": pt_val,
                    "ad": ad_vec,
                    "fd": fd_vec,
                    "abs_err": max(abs_errs),
                    "rel_err": max(rel_errs),
                    "component_abs_errs": abs_errs,
                    "component_rel_errs": rel_errs,
                    "passed": pt_ok,
                })

        return {
            "ok": True,
            "passed": all_passed,
            "fn_name": fn_name,
            "eps": eps,
            "tol": tol,
            "max_abs_err": max_abs_err,
            "max_rel_err": max_rel_err,
            "points": breakdown,
            "elapsed_ms": res["elapsed_ms"],
            "stdout": res["stdout"],
            "stderr": res["stderr"],
        }

    def tool_eshkol_proof_check(self, args: Dict[str, Any]) -> Dict[str, Any]:
        mode = args.get("mode")
        if mode not in ("types_strict", "certcheck"):
            return {
                "ok": False,
                "verified": False,
                "error": "invalid_argument",
                "message": f"Unsupported mode '{mode}'. Expected 'types_strict' or 'certcheck'.",
            }
        timeout_sec = _clamp_timeout(args.get("timeout_sec"))

        if mode == "types_strict":
            source = args.get("source")
            if not isinstance(source, str) or not source.strip():
                return {
                    "ok": False,
                    "verified": False,
                    "error": "invalid_argument",
                    "message": "'source' must be a non-empty string when mode='types_strict'.",
                }
            no_stdlib = bool(args.get("no_stdlib", False))
            run_bin, searched = self.discovery.find_eshkol_run()
            if run_bin is None:
                err = _binary_not_found_error("eshkol-run", searched)
                err["verified"] = False
                return err

            with tempfile.TemporaryDirectory(prefix="eshkol_mcp_proof_") as tmpdir:
                tmp = Path(tmpdir)
                src_path = tmp / "proof_check.esk"
                out_bin = tmp / "proof_check_bin"
                src_path.write_text(source, encoding="utf-8")
                cmd = [str(run_bin), "--types=strict"]
                if no_stdlib:
                    cmd.append("-n")
                cmd.extend(["-o", str(out_bin), str(src_path)])
                res = _run_subprocess(
                cmd,
                timeout_sec=timeout_sec,
                cwd=self.repo_root,
                env=self.discovery.runner_subprocess_env(),
            )

            if res["timed_out"]:
                return {
                    "ok": False,
                    "verified": False,
                    "mode": mode,
                    "error": "timeout",
                    "diagnostics": [],
                    **res,
                }
            verified = res["exit_code"] == 0
            diagnostics = [
                line.strip()
                for line in (res["stderr"] + "\n" + res["stdout"]).splitlines()
                if line.strip()
            ]
            return {
                "ok": True,
                "verified": verified,
                "mode": mode,
                "diagnostics": diagnostics,
                **res,
            }

        # mode == "certcheck"
        cert_path_raw = args.get("cert_path")
        if not isinstance(cert_path_raw, str) or not cert_path_raw.strip():
            return {
                "ok": False,
                "verified": False,
                "error": "invalid_argument",
                "message": "'cert_path' must be a non-empty path when mode='certcheck'.",
            }
        strict_certs = bool(args.get("strict_certs", False))
        certcheck_script = self.repo_root / "tools" / "certcheck" / "eshkol_certcheck.py"
        if not certcheck_script.is_file():
            return {
                "ok": False,
                "verified": False,
                "mode": mode,
                "error": "tool_not_found",
                "message": f"Certificate checker not found at {certcheck_script}.",
            }
        cert_p = Path(cert_path_raw).expanduser()
        if not cert_p.is_absolute():
            cert_p = (self.repo_root / cert_p).resolve()
        else:
            cert_p = cert_p.resolve()
        if not cert_p.exists():
            return {
                "ok": False,
                "verified": False,
                "mode": mode,
                "error": "file_not_found",
                "message": f"Certificate path does not exist: {cert_p}",
            }

        cmd = [sys.executable, str(certcheck_script)]
        if strict_certs:
            cmd.append("--strict")
        if cert_p.is_dir():
            cmd.extend(["--dir", str(cert_p)])
        else:
            cmd.append(str(cert_p))

        res = _run_subprocess(cmd, timeout_sec=timeout_sec, cwd=self.repo_root, env=self.env)
        if res["timed_out"]:
            return {
                "ok": False,
                "verified": False,
                "mode": mode,
                "cert_path": str(cert_p),
                "strict_certs": strict_certs,
                "error": "timeout",
                "claims": [],
                "diagnostics": [],
                **res,
            }

        claims: List[Dict[str, str]] = []
        diagnostics: List[str] = []
        for raw_line in res["stdout"].splitlines():
            stripped = raw_line.strip()
            if not stripped:
                continue
            diagnostics.append(stripped)
            for verdict in ("ACCEPTED", "CONDITIONAL", "REJECTED"):
                if stripped.startswith(verdict + " "):
                    claims.append({"verdict": verdict, "detail": stripped[len(verdict):].strip()})
                    break
        for raw_line in res["stderr"].splitlines():
            stripped = raw_line.strip()
            if stripped:
                diagnostics.append(stripped)

        verified = (res["exit_code"] == 0) and ("RESULT: ALL ACCEPTED" in res["stdout"])
        return {
            "ok": True,
            "verified": verified,
            "mode": mode,
            "cert_path": str(cert_p),
            "strict_certs": strict_certs,
            "claims": claims,
            "diagnostics": diagnostics,
            **res,
        }

    def _allowed_render_roots(self) -> List[Path]:
        roots = [self.repo_root.resolve(), Path(tempfile.gettempdir()).resolve()]
        extra = self.env.get("ESHKOL_RENDER_DIR")
        if extra:
            roots.append(Path(extra).expanduser().resolve())
        return roots

    def _is_within_allowed_render_dir(self, target: Path) -> bool:
        resolved = target.resolve()
        for root in self._allowed_render_roots():
            try:
                resolved.relative_to(root)
                return True
            except ValueError:
                continue
        return False

    def tool_eshkol_render_visual(self, args: Dict[str, Any]) -> Dict[str, Any]:
        source = args.get("source")
        if not isinstance(source, str) or not source.strip():
            return {
                "ok": False,
                "error": "invalid_argument",
                "message": "'source' must be a non-empty string.",
            }
        expected_fmt = args.get("format", "auto")
        if expected_fmt not in ("auto", "svg", "ppm"):
            return {
                "ok": False,
                "error": "invalid_argument",
                "message": f"Unsupported format '{expected_fmt}'. Expected auto, svg, or ppm.",
            }
        no_stdlib = bool(args.get("no_stdlib", False))
        timeout_sec = _clamp_timeout(args.get("timeout_sec"))
        output_path_arg = args.get("output_path")

        dest_path: Optional[Path] = None
        if output_path_arg is not None:
            if not isinstance(output_path_arg, str) or not output_path_arg.strip():
                return {
                    "ok": False,
                    "error": "invalid_argument",
                    "message": "'output_path' must be a non-empty string if provided.",
                }
            candidate = Path(output_path_arg).expanduser()
            if not candidate.is_absolute():
                candidate = (self.repo_root / candidate).resolve()
            else:
                candidate = candidate.resolve()
            if not self._is_within_allowed_render_dir(candidate):
                return {
                    "ok": False,
                    "error": "invalid_output_path",
                    "message": (
                        f"output_path '{candidate}' is outside allowed render directories "
                        "(repo root, system temp dir, or ESHKOL_RENDER_DIR)."
                    ),
                }
            dest_path = candidate

        run_bin, searched = self.discovery.find_eshkol_run()
        if run_bin is None:
            return _binary_not_found_error("eshkol-run", searched)

        with tempfile.TemporaryDirectory(prefix="eshkol_mcp_render_") as tmpdir:
            src_path = Path(tmpdir) / "render.esk"
            src_path.write_text(source, encoding="utf-8")
            cmd = [str(run_bin)]
            if no_stdlib:
                cmd.append("-n")
            cmd.extend(["-r", str(src_path)])
            raw_res = _run_subprocess_raw(cmd, timeout_sec=timeout_sec, cwd=self.repo_root, env=self.env)

        stderr_text, stderr_trunc = _decode_bounded(raw_res["stderr_bytes"])
        if raw_res["timed_out"] or raw_res["exit_code"] != 0:
            return {
                "ok": False,
                "error": "timeout" if raw_res["timed_out"] else "execution_failed",
                "exit_code": raw_res["exit_code"],
                "timed_out": raw_res["timed_out"],
                "stderr": stderr_text,
                "stderr_truncated": stderr_trunc,
                "elapsed_ms": raw_res["elapsed_ms"],
            }

        raw_out = raw_res["stdout_bytes"]
        if not raw_out or not raw_out.strip():
            return {
                "ok": False,
                "error": "empty_output",
                "message": "Program produced empty visual output.",
                "elapsed_ms": raw_res["elapsed_ms"],
                "stderr": stderr_text,
            }

        detected_fmt: Optional[str] = None
        trimmed_bytes = raw_out.lstrip()
        if len(trimmed_bytes) >= 3 and trimmed_bytes[:2] in (b"P3", b"P6") and trimmed_bytes[2:3] in (b" ", b"\t", b"\r", b"\n"):
            detected_fmt = "ppm"
        else:
            try:
                text_out = trimmed_bytes.decode("utf-8")
            except UnicodeDecodeError:
                text_out = ""
            if text_out and (text_out.startswith("<svg") or (text_out.startswith("<?xml") and "<svg" in text_out)) and "</svg>" in text_out:
                detected_fmt = "svg"

        if detected_fmt is None:
            return {
                "ok": False,
                "error": "invalid_visual_format",
                "message": "Output did not contain a valid SVG (<svg...</svg>) or PPM (P3/P6) header.",
                "elapsed_ms": raw_res["elapsed_ms"],
                "stderr": stderr_text,
            }
        if expected_fmt != "auto" and detected_fmt != expected_fmt:
            return {
                "ok": False,
                "error": "invalid_visual_format",
                "message": f"Expected '{expected_fmt}' visual output, but detected '{detected_fmt}'.",
                "detected_format": detected_fmt,
                "elapsed_ms": raw_res["elapsed_ms"],
            }

        if dest_path is None:
            render_dir = Path(tempfile.gettempdir()).resolve() / "eshkol_mcp_renders"
            render_dir.mkdir(parents=True, exist_ok=True)
            ext = "svg" if detected_fmt == "svg" else "ppm"
            dest_path = render_dir / f"render_{secrets.token_hex(6)}.{ext}"
        else:
            dest_path.parent.mkdir(parents=True, exist_ok=True)

        dest_path.write_bytes(raw_out)
        return {
            "ok": True,
            "format": detected_fmt,
            "output_path": str(dest_path),
            "bytes": len(raw_out),
            "sha256": hashlib.sha256(raw_out).hexdigest(),
            "elapsed_ms": raw_res["elapsed_ms"],
            "stderr": stderr_text,
        }

    def tool_eshkol_ir_inspect(self, args: Dict[str, Any]) -> Dict[str, Any]:
        stage = args.get("stage")
        if stage not in ("llvm_ir", "eskb_info", "features"):
            return {
                "ok": False,
                "error": "invalid_argument",
                "message": f"Unsupported stage '{stage}'. Expected llvm_ir, eskb_info, or features.",
            }
        timeout_sec = _clamp_timeout(args.get("timeout_sec"))
        run_bin, searched = self.discovery.find_eshkol_run()
        if run_bin is None:
            return _binary_not_found_error("eshkol-run", searched)

        if stage == "features":
            res = _run_subprocess(
                [str(run_bin), "--features"],
                timeout_sec=timeout_sec,
                cwd=self.repo_root,
                env=self.env,
            )
            ok = (not res["timed_out"]) and (res["exit_code"] == 0)
            features: Dict[str, str] = {}
            if ok:
                for line in res["stdout"].splitlines():
                    if "=" in line:
                        k, v = line.split("=", 1)
                        features[k.strip()] = v.strip()
            return {
                "ok": ok,
                "stage": stage,
                "features": features,
                "error": "timeout" if res["timed_out"] else (None if ok else "inspect_failed"),
                **res,
            }

        source = args.get("source")
        if not isinstance(source, str) or not source.strip():
            return {
                "ok": False,
                "error": "invalid_argument",
                "message": f"'source' must be a non-empty string when stage='{stage}'.",
            }
        no_stdlib = bool(args.get("no_stdlib", False))
        opt_level = args.get("opt_level")

        flags: List[str] = []
        if no_stdlib:
            flags.append("-n")
        if opt_level is not None:
            try:
                lvl = int(opt_level)
            except (TypeError, ValueError):
                return {
                    "ok": False,
                    "error": "invalid_argument",
                    "message": "'opt_level' must be an integer 0..3.",
                }
            if lvl < 0 or lvl > 3:
                return {
                    "ok": False,
                    "error": "invalid_argument",
                    "message": "'opt_level' must be between 0 and 3.",
                }
            flags.extend(["-O", str(lvl)])

        with tempfile.TemporaryDirectory(prefix="eshkol_mcp_ir_") as tmpdir:
            tmp = Path(tmpdir)
            src_path = tmp / "inspect.esk"
            src_path.write_text(source, encoding="utf-8")

            if stage == "llvm_ir":
                prefix = tmp / "inspect_ir"
                cmd = [str(run_bin), *flags, "-i", "-o", str(prefix), str(src_path)]
                res = _run_subprocess(
                cmd,
                timeout_sec=timeout_sec,
                cwd=self.repo_root,
                env=self.discovery.runner_subprocess_env(),
            )
                ir_path = Path(f"{prefix}.ll")
                ok = (not res["timed_out"]) and (res["exit_code"] == 0) and ir_path.is_file()
                payload: Dict[str, Any] = {
                    "ok": ok,
                    "stage": stage,
                    "error": (
                        "timeout"
                        if res["timed_out"]
                        else (None if ok else ("artifact_missing" if res["exit_code"] == 0 else "inspect_failed"))
                    ),
                    **res,
                }
                if ir_path.is_file():
                    raw = ir_path.read_bytes()
                    ir_text, ir_trunc = _decode_bounded(raw)
                    full_text = raw.decode("utf-8", errors="replace")
                    payload["ir"] = ir_text
                    payload["ir_truncated"] = ir_trunc
                    payload["ir_bytes"] = len(raw)
                    payload["ir_lines"] = len(full_text.splitlines())
                    payload["ir_sha256"] = hashlib.sha256(raw).hexdigest()
                    payload["defined_functions"] = _RE_LLVM_DEFINE_FN.findall(full_text)[:100]
                return payload

            # stage == "eskb_info"
            eskb_path = tmp / "inspect.eskb"
            cmd = [
                str(run_bin),
                "--profile",
                "hosted-vm",
                "--emit-eskb",
                str(eskb_path),
                *flags,
                str(src_path),
            ]
            res = _run_subprocess(
                cmd,
                timeout_sec=timeout_sec,
                cwd=self.repo_root,
                env=self.discovery.runner_subprocess_env(),
            )
            ok = (not res["timed_out"]) and (res["exit_code"] == 0) and eskb_path.is_file()
            payload = {
                "ok": ok,
                "stage": stage,
                "error": (
                    "timeout"
                    if res["timed_out"]
                    else (None if ok else ("artifact_missing" if res["exit_code"] == 0 else "inspect_failed"))
                ),
                **res,
            }
            if eskb_path.is_file():
                raw = eskb_path.read_bytes()
                head = raw[:8]
                payload["bytes"] = len(raw)
                payload["magic_hex"] = head.hex()
                payload["magic_ascii"] = "".join(chr(b) if 32 <= b <= 126 else "." for b in head)
                payload["sha256"] = hashlib.sha256(raw).hexdigest()
            return payload

    def tool_eshkol_benchmark(self, args: Dict[str, Any]) -> Dict[str, Any]:
        source = args.get("source")
        if not isinstance(source, str) or not source.strip():
            return {
                "ok": False,
                "error": "invalid_argument",
                "message": "'source' must be a non-empty string.",
            }
        raw_engines = args.get("engines", ["jit", "aot_o2"])
        valid_engines = ("jit", "aot_o0", "aot_o2", "vm")
        if not isinstance(raw_engines, list) or not raw_engines:
            return {
                "ok": False,
                "error": "invalid_argument",
                "message": "'engines' must be a non-empty list of engine names.",
            }
        engines: List[str] = []
        for eng in raw_engines:
            if eng not in valid_engines:
                return {
                    "ok": False,
                    "error": "invalid_argument",
                    "message": f"Unsupported engine '{eng}'. Expected one of: {', '.join(valid_engines)}.",
                }
            if eng not in engines:
                engines.append(eng)

        raw_iters = args.get("iterations", 3)
        try:
            iterations = int(raw_iters)
        except (TypeError, ValueError):
            return {
                "ok": False,
                "error": "invalid_argument",
                "message": f"'iterations' must be an integer 1..{MAX_BENCHMARK_ITERATIONS}.",
            }
        if iterations < 1 or iterations > MAX_BENCHMARK_ITERATIONS:
            return {
                "ok": False,
                "error": "invalid_argument",
                "message": f"'iterations' must be between 1 and {MAX_BENCHMARK_ITERATIONS}.",
            }
        no_stdlib = bool(args.get("no_stdlib", False))
        timeout_sec = _clamp_timeout(args.get("timeout_sec"))

        run_bin: Optional[Path] = None
        vm_bin: Optional[Path] = None
        if any(e in ("jit", "aot_o0", "aot_o2") for e in engines):
            run_bin, searched = self.discovery.find_eshkol_run()
            if run_bin is None:
                return _binary_not_found_error("eshkol-run", searched)
        if "vm" in engines:
            vm_bin, searched = self.discovery.find_eshkol_vm()
            if vm_bin is None:
                return _binary_not_found_error("eshkol-vm-standalone", searched)

        total_start = time.monotonic()
        results: Dict[str, Any] = {}
        observed_stdouts: List[str] = []
        all_ok = True

        with tempfile.TemporaryDirectory(prefix="eshkol_mcp_bench_") as tmpdir:
            tmp = Path(tmpdir)
            src_path = tmp / "bench.esk"
            src_path.write_text(source, encoding="utf-8")
            flags = ["-n"] if no_stdlib else []

            runner_env = self.discovery.runner_subprocess_env()
            vm_env = self.discovery.vm_subprocess_env()
            for eng in engines:
                compile_ms = 0.0
                if eng == "jit":
                    assert run_bin is not None
                    exec_cmd = [str(run_bin), *flags, "-r", str(src_path)]
                    exec_env = runner_env
                elif eng in ("aot_o0", "aot_o2"):
                    assert run_bin is not None
                    opt_lvl = "0" if eng == "aot_o0" else "2"
                    out_bin = tmp / f"bench_{eng}"
                    comp_res = _run_subprocess(
                        [str(run_bin), *flags, "-O", opt_lvl, "-o", str(out_bin), str(src_path)],
                        timeout_sec=timeout_sec,
                        cwd=self.repo_root,
                        env=runner_env,
                    )
                    compile_ms = comp_res["elapsed_ms"]
                    if comp_res["timed_out"] or comp_res["exit_code"] != 0 or not out_bin.is_file():
                        all_ok = False
                        results[eng] = {
                            "ok": False,
                            "error": "timeout" if comp_res["timed_out"] else "compile_failed",
                            "compile_ms": compile_ms,
                            "stderr": comp_res["stderr"],
                            "exit_code": comp_res["exit_code"],
                        }
                        continue
                    exec_cmd = [str(out_bin)]
                    exec_env = runner_env
                else:  # vm
                    assert vm_bin is not None
                    exec_cmd = [str(vm_bin), str(src_path)]
                    exec_env = vm_env

                run_times: List[float] = []
                rss_samples: List[float] = []
                exit_codes: List[Optional[int]] = []
                eng_stdouts: List[str] = []
                eng_ok = True
                last_stderr = ""
                timed_out = False

                for _ in range(iterations):
                    r = _run_subprocess_raw(
                        exec_cmd,
                        timeout_sec=timeout_sec,
                        cwd=self.repo_root,
                        env=exec_env,
                        measure_rss=True,
                    )
                    run_times.append(r["elapsed_ms"])
                    exit_codes.append(r["exit_code"])
                    if r["max_rss_kb"] is not None:
                        rss_samples.append(r["max_rss_kb"])
                    out_txt, _ = _decode_bounded(r["stdout_bytes"])
                    err_txt, _ = _decode_bounded(r["stderr_bytes"])
                    if err_txt:
                        last_stderr = err_txt
                    if r["timed_out"] or r["exit_code"] != 0:
                        eng_ok = False
                        if r["timed_out"]:
                            timed_out = True
                        break
                    eng_stdouts.append(_normalize_newlines(out_txt))

                if not eng_ok:
                    all_ok = False
                elif eng_stdouts:
                    observed_stdouts.extend(eng_stdouts)

                results[eng] = {
                    "ok": eng_ok,
                    "error": "timeout" if timed_out else (None if eng_ok else "execution_failed"),
                    "compile_ms": compile_ms,
                    "iterations_completed": len(run_times),
                    "run_ms_min": round(min(run_times), 2) if run_times else None,
                    "run_ms_median": round(statistics.median(run_times), 2) if run_times else None,
                    "run_ms_max": round(max(run_times), 2) if run_times else None,
                    "max_rss_kb": max(rss_samples) if rss_samples else None,
                    "exit_codes": exit_codes,
                    "stderr": last_stderr,
                }

        stdout_consistent = len(set(observed_stdouts)) <= 1 if observed_stdouts else False
        return {
            "ok": all_ok,
            "iterations": iterations,
            "engines": results,
            "stdout_consistent": stdout_consistent,
            "elapsed_ms": round((time.monotonic() - total_start) * 1000.0, 2),
        }

