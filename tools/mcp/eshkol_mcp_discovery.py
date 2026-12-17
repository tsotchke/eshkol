#!/usr/bin/env python3
"""Shared cross-platform binary discovery & backend comparison receipt helpers.

Used by both ``eshkol_mcp_server.py`` and ``eshkol_mcp_hook.py`` so binary
selection, Windows PATHEXT resolution, multi-config build folder probing
(Release/, RelWithDebInfo/, Debug/), version reporting, and reproducible
backend comparison receipts stay strictly consistent.

Copyright (C) tsotchke
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import tempfile
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple


DEFAULT_ICC_BIN_PATH = Path("/Users/tyr/Desktop/infinite_context_coder/bin/icc")
BACKEND_COMPARISON_RECEIPT_SCHEMA = "eshkol.backend_comparison_receipt.v1"

MULTI_CONFIG_BUILD_SUBDIRS: Tuple[str, ...] = (
    "build",
    os.path.join("build", "Release"),
    os.path.join("build", "RelWithDebInfo"),
    os.path.join("build", "Debug"),
    os.path.join("build", "bin"),
    os.path.join("build", "bin", "Release"),
    os.path.join("build", "bin", "RelWithDebInfo"),
    os.path.join("build", "bin", "Debug"),
)

_BIN_DIR_SUBDIRS: Tuple[str, ...] = ("", "Release", "RelWithDebInfo", "Debug")

_SDK_BIN_SUBDIRS: Tuple[str, ...] = (
    "bin",
    os.path.join("bin", "Release"),
    os.path.join("bin", "RelWithDebInfo"),
    os.path.join("bin", "Debug"),
    "build",
    os.path.join("build", "Release"),
    os.path.join("build", "RelWithDebInfo"),
    os.path.join("build", "Debug"),
    os.path.join("build", "bin"),
    os.path.join("build", "bin", "Release"),
    os.path.join("build", "bin", "RelWithDebInfo"),
    os.path.join("build", "bin", "Debug"),
    "",
)

_RE_VERSION_TOKEN = re.compile(
    r"(?:v|version\s+)?(\d+\.\d+\.\d+(?:[-+][A-Za-z0-9._-]+)?)",
    re.IGNORECASE,
)

_STDLIB_MISSING_MARKERS: Tuple[str, ...] = (
    "module source not found",
    "cannot find stdlib",
    "stdlib.esk: no such file",
    "unable to open stdlib",
    "failed to load stdlib",
)


def extract_version_tag(version_text: Optional[str]) -> Optional[str]:
    """Extract a normalized semver-like tag (e.g. '1.3.6-evolve') from --version output."""
    if not version_text:
        return None
    m = _RE_VERSION_TOKEN.search(version_text)
    if m:
        return m.group(1)
    return version_text.strip() or None


def is_stdlib_missing_output(stdout: str, stderr: str) -> bool:
    """Return True when compiler/VM output indicates a missing stdlib module."""
    combined = f"{stderr}\n{stdout}".lower()
    return any(marker in combined for marker in _STDLIB_MISSING_MARKERS)


def classify_vm_diagnostic(
    *,
    exit_code: Optional[int],
    timed_out: bool,
    stdout: str,
    stderr: str,
    stdlib_dir: Optional[Path] = None,
) -> Optional[str]:
    """Classify a VM execution outcome into a distinct diagnostic code or None on success."""
    if timed_out:
        return "timeout"
    if is_stdlib_missing_output(stdout, stderr):
        return "stdlib_not_found"
    if exit_code != 0:
        combined = f"{stderr}\n{stdout}".lower()
        if stdlib_dir is None and ("stdlib" in combined or "module" in combined):
            return "stdlib_not_found"
        return "vm_execution_failed"
    return None


def default_repo_root(anchor: Optional[Path] = None) -> Path:
    env_root = os.environ.get("ESHKOL_REPO_ROOT")
    if env_root:
        p = Path(env_root).expanduser().resolve()
        if p.is_dir():
            return p
    base = (anchor or Path(__file__)).resolve()
    return base.parent.parent.parent


def is_executable_file(path: Path) -> bool:
    try:
        return path.is_file() and os.access(path, os.X_OK)
    except OSError:
        return False


def pathext_suffixes(
    env: Optional[Mapping[str, str]] = None,
    is_windows: Optional[bool] = None,
) -> Tuple[str, ...]:
    """Return candidate executable suffixes including Windows PATHEXT extensions."""
    env_map = os.environ if env is None else env
    win = (os.name == "nt") if is_windows is None else bool(is_windows)
    raw_pathext = env_map.get("PATHEXT")
    if not win and not raw_pathext:
        return ("",)
    exts_raw = raw_pathext if raw_pathext else ".EXE;.CMD;.BAT;.COM"
    suffixes: List[str] = [""]
    seen = {""}
    for part in exts_raw.split(";"):
        ext = part.strip()
        if not ext:
            continue
        if not ext.startswith("."):
            ext = "." + ext
        for variant in (ext.lower(), ext.upper()):
            if variant not in seen:
                seen.add(variant)
                suffixes.append(variant)
    return tuple(suffixes)


def _expand_candidate_names(
    names: Sequence[str],
    suffixes: Sequence[str],
) -> List[str]:
    out: List[str] = []
    seen = set()
    for name in names:
        has_ext = "." in Path(name).name
        for suf in suffixes:
            if has_ext and suf:
                continue
            cand = name + suf
            if cand not in seen:
                seen.add(cand)
                out.append(cand)
    return out


class ToolchainDiscovery:
    """Fail-closed cross-platform binary discovery for Eshkol CLI executables."""

    def __init__(
        self,
        repo_root: Optional[Path] = None,
        env: Optional[Mapping[str, str]] = None,
        is_windows: Optional[bool] = None,
    ) -> None:
        self.repo_root = (repo_root or default_repo_root()).resolve()
        self.env = dict(os.environ if env is None else env)
        self.is_windows = (os.name == "nt") if is_windows is None else bool(is_windows)

    def _suffixes(self) -> Tuple[str, ...]:
        return pathext_suffixes(self.env, is_windows=self.is_windows)

    def _probe_dir(
        self,
        base: Path,
        candidate_names: Sequence[str],
        searched: List[str],
    ) -> Optional[Path]:
        expanded = _expand_candidate_names(candidate_names, self._suffixes())
        for name in expanded:
            p = base / name
            searched.append(str(p))
            if is_executable_file(p):
                return p.resolve()
        return None

    def resolve_sdk_root(self) -> Tuple[Optional[Path], Optional[str]]:
        """Resolve an explicitly selected or inferred SDK root directory."""
        for key in ("ESHKOL_SDK_ROOT", "ESHKOL_HOME"):
            raw = self.env.get(key, "").strip()
            if raw:
                return Path(raw).expanduser().resolve(), key

        bin_dir = self.env.get("ESHKOL_BIN_DIR", "").strip()
        if bin_dir:
            base = Path(bin_dir).expanduser().resolve()
            if (base / "manifest.json").is_file() or (base / "lib" / "stdlib.esk").is_file():
                return base, "ESHKOL_BIN_DIR"
            parent = base.parent
            if (parent / "manifest.json").is_file() or (parent / "lib" / "stdlib.esk").is_file():
                return parent, "ESHKOL_BIN_DIR"

        if (self.repo_root / "manifest.json").is_file():
            return self.repo_root, "repo_root"
        return None, None

    def read_sdk_manifest(self) -> Dict[str, Any]:
        """Read SDK manifest.json (if present) and compute its SHA-256 digest and revision."""
        sdk_root, selection_env = self.resolve_sdk_root()
        manifest_path: Optional[Path] = None
        manifest_sha256: Optional[str] = None
        revision: Optional[str] = None
        version: Optional[str] = None

        if sdk_root is not None:
            cand = sdk_root / "manifest.json"
            if cand.is_file():
                manifest_path = cand.resolve()
                try:
                    raw_bytes = manifest_path.read_bytes()
                    manifest_sha256 = hashlib.sha256(raw_bytes).hexdigest()
                    data = json.loads(raw_bytes.decode("utf-8", errors="replace"))
                    if isinstance(data, dict):
                        for key in ("revision", "git_revision", "commit", "git_sha", "sha"):
                            val = data.get(key)
                            if isinstance(val, str) and val.strip():
                                revision = val.strip()
                                break
                        ver_val = data.get("version")
                        if isinstance(ver_val, str) and ver_val.strip():
                            version = ver_val.strip()
                except (OSError, ValueError):
                    pass

        return {
            "root": str(sdk_root) if sdk_root is not None else None,
            "selection_env": selection_env,
            "manifest_path": str(manifest_path) if manifest_path is not None else None,
            "revision": revision,
            "version": version,
            "manifest_sha256": manifest_sha256,
            "how_to_select": (
                "Set ESHKOL_SDK_ROOT=/path/to/sdk (or ESHKOL_HOME / ESHKOL_BIN_DIR, "
                "and optionally ESHKOL_PATH=/path/to/sdk/lib) in the client or shell "
                "environment without editing MCP server or hook configs."
            ),
        }

    def _resolve_binary_with_provenance(
        self,
        canonical_name: str,
        env_keys: Tuple[str, ...],
        candidate_names: Tuple[str, ...],
    ) -> Tuple[Optional[Path], str, List[str]]:
        searched: List[str] = []
        suffixes = self._suffixes()

        # 1. Explicit per-binary environment variable override (fail closed if set).
        for key in env_keys:
            raw = self.env.get(key)
            if raw:
                p = Path(raw).expanduser()
                searched.append(f"env:{key}={p}")
                if is_executable_file(p):
                    return p.resolve(), "env_override", searched
                for suf in suffixes:
                    if suf:
                        p_ext = Path(str(p) + suf)
                        searched.append(f"env:{key}={p_ext}")
                        if is_executable_file(p_ext):
                            return p_ext.resolve(), "env_override", searched
                return None, "env_override_missing", searched

        # 2. Explicit SDK root (ESHKOL_SDK_ROOT / ESHKOL_HOME).
        for sdk_key in ("ESHKOL_SDK_ROOT", "ESHKOL_HOME"):
            sdk_raw = self.env.get(sdk_key, "").strip()
            if sdk_raw:
                sdk_base = Path(sdk_raw).expanduser()
                for sub in _SDK_BIN_SUBDIRS:
                    target_dir = sdk_base / sub if sub else sdk_base
                    found = self._probe_dir(target_dir, candidate_names, searched)
                    if found is not None:
                        return found, "sdk_root", searched

        # 3. Explicit ESHKOL_BIN_DIR directory (including multi-config subdirs).
        bin_dir = self.env.get("ESHKOL_BIN_DIR")
        if bin_dir:
            base = Path(bin_dir).expanduser()
            for sub in _BIN_DIR_SUBDIRS:
                target_dir = base / sub if sub else base
                found = self._probe_dir(target_dir, candidate_names, searched)
                if found is not None:
                    return found, "bin_dir", searched

        # 4. $PATH lookup (with PATHEXT expansion).
        path_env = self.env.get("PATH", "")
        if path_env:
            for name in _expand_candidate_names(candidate_names, suffixes):
                found_str = shutil.which(name, path=path_env)
                searched.append(f"PATH:{name}")
                if found_str:
                    p = Path(found_str)
                    if is_executable_file(p):
                        return p.resolve(), "system_path", searched

        # 5. Repository multi-config build directory fallback.
        for rel_dir in MULTI_CONFIG_BUILD_SUBDIRS:
            base = self.repo_root / rel_dir
            found = self._probe_dir(base, candidate_names, searched)
            if found is not None:
                return found, "repo_build", searched

        return None, "missing", searched

    def _resolve_binary(
        self,
        canonical_name: str,
        env_keys: Tuple[str, ...],
        candidate_names: Tuple[str, ...],
    ) -> Tuple[Optional[Path], List[str]]:
        path, _prov, searched = self._resolve_binary_with_provenance(
            canonical_name, env_keys, candidate_names
        )
        return path, searched

    def find_eshkol_run_info(self) -> Tuple[Optional[Path], str, List[str]]:
        return self._resolve_binary_with_provenance(
            "eshkol-run",
            ("ESHKOL_RUN",),
            ("eshkol-run",),
        )

    def find_eshkol_vm_info(self) -> Tuple[Optional[Path], str, List[str]]:
        return self._resolve_binary_with_provenance(
            "eshkol-vm-standalone",
            ("ESHKOL_VM", "ESHKOL_VM_STANDALONE"),
            ("eshkol-vm-standalone", "eshkol-vm-standalone-test"),
        )

    def find_eshkol_gpu_emit_info(self) -> Tuple[Optional[Path], str, List[str]]:
        return self._resolve_binary_with_provenance(
            "eshkol-gpu-emit",
            ("ESHKOL_GPU_EMIT",),
            ("eshkol-gpu-emit",),
        )

    def find_eshkol_repl_info(self) -> Tuple[Optional[Path], str, List[str]]:
        return self._resolve_binary_with_provenance(
            "eshkol-repl",
            ("ESHKOL_REPL",),
            ("eshkol-repl",),
        )

    def find_eshkol_run(self) -> Tuple[Optional[Path], List[str]]:
        path, _, searched = self.find_eshkol_run_info()
        return path, searched

    def find_eshkol_vm(self) -> Tuple[Optional[Path], List[str]]:
        path, _, searched = self.find_eshkol_vm_info()
        return path, searched

    def find_eshkol_gpu_emit(self) -> Tuple[Optional[Path], List[str]]:
        path, _, searched = self.find_eshkol_gpu_emit_info()
        return path, searched

    def find_eshkol_repl(self) -> Tuple[Optional[Path], List[str]]:
        path, _, searched = self.find_eshkol_repl_info()
        return path, searched

    def find_stdlib_dir(self) -> Tuple[Optional[Path], str, List[str]]:
        """Resolve the Eshkol stdlib lib/ directory containing stdlib.esk."""
        searched: List[str] = []

        # 1. Explicit ESHKOL_PATH override (fail closed if explicitly set).
        if "ESHKOL_PATH" in self.env:
            raw = self.env.get("ESHKOL_PATH", "").strip()
            searched.append(f"env:ESHKOL_PATH={raw}")
            if not raw:
                return None, "env_override_empty", searched
            for part in raw.split(os.pathsep):
                part = part.strip()
                if not part:
                    continue
                p = Path(part).expanduser()
                searched.append(str(p / "stdlib.esk"))
                if (p / "stdlib.esk").is_file():
                    return p.resolve(), "env_override", searched
            return None, "env_override_missing", searched

        # 2. Explicit SDK root (ESHKOL_SDK_ROOT / ESHKOL_HOME).
        for sdk_key in ("ESHKOL_SDK_ROOT", "ESHKOL_HOME"):
            sdk_raw = self.env.get(sdk_key, "").strip()
            if sdk_raw:
                sdk_base = Path(sdk_raw).expanduser()
                for rel in ("lib", os.path.join("share", "eshkol", "lib")):
                    cand = sdk_base / rel
                    searched.append(str(cand / "stdlib.esk"))
                    if (cand / "stdlib.esk").is_file():
                        return cand.resolve(), "sdk_root", searched

        # 3. Sibling lib/ next to ESHKOL_BIN_DIR.
        bin_dir = self.env.get("ESHKOL_BIN_DIR", "").strip()
        if bin_dir:
            base = Path(bin_dir).expanduser().resolve()
            for cand in (base / "lib", base.parent / "lib", base.parent / "share" / "eshkol" / "lib"):
                searched.append(str(cand / "stdlib.esk"))
                if (cand / "stdlib.esk").is_file():
                    return cand.resolve(), "bin_dir_sibling", searched

        # 4. Repository root lib/.
        repo_lib = self.repo_root / "lib"
        searched.append(str(repo_lib / "stdlib.esk"))
        if (repo_lib / "stdlib.esk").is_file():
            return repo_lib.resolve(), "repo_lib", searched

        # 5. Sibling lib/ relative to discovered VM or runner binary.
        for finder in (self.find_eshkol_vm, self.find_eshkol_run):
            bin_path, _ = finder()
            if bin_path is not None:
                for cand in (
                    bin_path.parent / "lib",
                    bin_path.parent.parent / "lib",
                    bin_path.parent.parent / "share" / "eshkol" / "lib",
                ):
                    searched.append(str(cand / "stdlib.esk"))
                    if (cand / "stdlib.esk").is_file():
                        return cand.resolve(), "binary_sibling", searched

        return None, "missing", searched

    def runner_subprocess_env(self) -> Dict[str, str]:
        """Subprocess env for eshkol-run / eshkol-repl / eshkol-gpu-emit with ESHKOL_PATH."""
        env = dict(self.env)
        if "ESHKOL_PATH" not in env:
            stdlib_dir, _, _ = self.find_stdlib_dir()
            if stdlib_dir is not None:
                env["ESHKOL_PATH"] = str(stdlib_dir)
        return env

    def vm_subprocess_env(self) -> Dict[str, str]:
        """Subprocess env for eshkol-vm-standalone* with ESHKOL_VM_NO_DISASM=1 and ESHKOL_PATH."""
        env = self.runner_subprocess_env()
        env["ESHKOL_VM_NO_DISASM"] = "1"
        return env

    def find_icc(self) -> Tuple[Optional[Path], List[str]]:
        searched: List[str] = []
        if "ESHKOL_ICC_BIN" in self.env:
            raw = self.env.get("ESHKOL_ICC_BIN", "")
            searched.append(f"env:ESHKOL_ICC_BIN={raw}")
            if raw:
                p = Path(raw).expanduser()
                if is_executable_file(p):
                    return p.resolve(), searched
            return None, searched

        searched.append(str(DEFAULT_ICC_BIN_PATH))
        if is_executable_file(DEFAULT_ICC_BIN_PATH):
            return DEFAULT_ICC_BIN_PATH.resolve(), searched

        path_env = self.env.get("PATH", "")
        if path_env:
            for name in _expand_candidate_names(("icc",), self._suffixes()):
                found = shutil.which(name, path=path_env)
                searched.append(f"PATH:{name}")
                if found:
                    p = Path(found)
                    if is_executable_file(p):
                        return p.resolve(), searched

        return None, searched

    def find_tsotchke(self) -> Tuple[Optional[Path], List[str]]:
        searched: List[str] = []
        if "ESHKOL_TSOTCHKE_BIN" in self.env:
            raw = self.env.get("ESHKOL_TSOTCHKE_BIN", "")
            searched.append(f"env:ESHKOL_TSOTCHKE_BIN={raw}")
            if raw:
                p = Path(raw).expanduser()
                if is_executable_file(p):
                    return p.resolve(), searched
            return None, searched

        home_raw = self.env.get("HOME")
        home_dir = Path(home_raw).expanduser() if home_raw else Path.home()
        default_bin = home_dir / ".tsotchke" / "bin" / "tsotchke-presence"
        searched.append(str(default_bin))
        if is_executable_file(default_bin):
            return default_bin.resolve(), searched

        path_env = self.env.get("PATH", "")
        if path_env:
            for name in _expand_candidate_names(("tsotchke-presence",), self._suffixes()):
                found = shutil.which(name, path=path_env)
                searched.append(f"PATH:{name}")
                if found:
                    p = Path(found)
                    if is_executable_file(p):
                        return p.resolve(), searched

        return None, searched

    def find_noesis(self) -> Tuple[Optional[Path], List[str]]:
        searched: List[str] = []
        if "ESHKOL_NOESIS_BIN" in self.env:
            raw = self.env.get("ESHKOL_NOESIS_BIN", "").strip()
            searched.append(f"env:ESHKOL_NOESIS_BIN={raw}")
            if raw:
                p = Path(raw).expanduser()
                if is_executable_file(p):
                    return p.resolve(), searched
            return None, searched

        env_root = self.env.get("ESHKOL_NOESIS_ROOT", "").strip()
        if env_root:
            found = self._probe_dir(Path(env_root).expanduser().resolve() / "bin", ("noesis",), searched)
            if found is not None:
                return found, searched

        candidates = [self.repo_root.parent / "noesis" / "bin"]
        if self.repo_root.parent.name == ".worktrees" and len(self.repo_root.parents) >= 3:
            candidates.append(self.repo_root.parents[2] / "noesis" / "bin")
        for cand_dir in candidates:
            found = self._probe_dir(cand_dir, ("noesis",), searched)
            if found is not None:
                return found, searched

        path_env = self.env.get("PATH", "")
        if path_env:
            for name in _expand_candidate_names(("noesis",), self._suffixes()):
                found_str = shutil.which(name, path=path_env)
                searched.append(f"PATH:{name}")
                if found_str:
                    p = Path(found_str)
                    if is_executable_file(p):
                        return p.resolve(), searched
        return None, searched

    def probe_version(self, binary: Optional[Path], timeout_sec: float = 2.0) -> Optional[str]:
        """Run ``<binary> --version`` safely with stdin=DEVNULL and return first non-empty line."""
        if binary is None or not is_executable_file(binary):
            return None
        try:
            proc = subprocess.run(
                [str(binary), "--version"],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                cwd=str(self.repo_root),
                env=self.vm_subprocess_env(),
                check=False,
            )
            if proc.returncode == 0:
                text = proc.stdout.strip() or proc.stderr.strip()
                if text:
                    return text.splitlines()[0].strip()
        except (OSError, subprocess.SubprocessError):
            pass
        return None

    def selected_binaries(self) -> Dict[str, Optional[str]]:
        run_bin, _ = self.find_eshkol_run()
        vm_bin, _ = self.find_eshkol_vm()
        gpu_bin, _ = self.find_eshkol_gpu_emit()
        repl_bin, _ = self.find_eshkol_repl()
        return {
            "eshkol-run": str(run_bin) if run_bin is not None else None,
            "eshkol-vm": str(vm_bin) if vm_bin is not None else None,
            "eshkol-gpu-emit": str(gpu_bin) if gpu_bin is not None else None,
            "eshkol-repl": str(repl_bin) if repl_bin is not None else None,
        }

    def detect_mixed_build(
        self,
        executables: Mapping[str, Mapping[str, Any]],
        stdlib_info: Mapping[str, Any],
        sdk_info: Optional[Mapping[str, Any]] = None,
    ) -> Tuple[bool, List[str]]:
        """Detect mixed toolchain builds (mismatched versions, installation roots, or provenances)."""
        details: List[str] = []
        present = {
            name: info
            for name, info in executables.items()
            if info.get("path") is not None
        }
        if not present:
            return False, details

        # 1. Version tag mismatches across present binaries.
        version_map: Dict[str, str] = {}
        for name, info in present.items():
            tag = info.get("version_tag") or extract_version_tag(info.get("version"))
            if tag:
                version_map[name] = tag
        if len(set(version_map.values())) > 1:
            summary = ", ".join(f"{k}={v}" for k, v in version_map.items())
            details.append(f"version_mismatch: {summary}")

        # 2. Installation root / provenance mismatches across present binaries.
        sdk_root = (sdk_info or {}).get("root")
        root_map: Dict[str, str] = {}
        prov_map: Dict[str, str] = {}
        for name, info in present.items():
            prov = str(info.get("provenance") or "unknown")
            prov_map[name] = prov
            path_obj = Path(str(info["path"]))
            if prov == "repo_build":
                root_map[name] = str((self.repo_root / "build").resolve())
            elif prov == "sdk_root" and sdk_root:
                root_map[name] = str(Path(str(sdk_root)).resolve())
            else:
                root_map[name] = str(path_obj.parent.resolve())

        if len(set(root_map.values())) > 1:
            summary = ", ".join(
                f"{k}@{root_map[k]} ({prov_map[k]})" for k in present
            )
            details.append(f"root_mismatch: {summary}")
        elif len(set(prov_map.values())) > 1:
            # Distinct provenances even if pointing into the same dir only matter when
            # mixing system_path with local/sdk overrides.
            non_override = {p for p in prov_map.values() if p != "env_override"}
            if len(non_override) > 1:
                summary = ", ".join(f"{k}={prov_map[k]}" for k in present)
                details.append(f"provenance_mismatch: {summary}")

        # 3. System-installed binary paired with repository-checkout stdlib.
        stdlib_prov = str(stdlib_info.get("provenance") or "missing")
        stdlib_path = stdlib_info.get("path")
        if stdlib_path is not None and stdlib_prov == "repo_lib":
            sys_bins = [k for k, p in prov_map.items() if p == "system_path"]
            if sys_bins:
                details.append(
                    f"stdlib_mismatch: {', '.join(sys_bins)} from system_path paired with repo_lib stdlib ({stdlib_path})"
                )

        # 4. SDK manifest version vs binary version mismatch when both are known.
        sdk_ver = extract_version_tag((sdk_info or {}).get("version"))
        if sdk_ver and version_map:
            mismatched_vs_sdk = [
                f"{k}={v}" for k, v in version_map.items() if v != sdk_ver
            ]
            if mismatched_vs_sdk:
                details.append(
                    f"sdk_manifest_version_mismatch: manifest={sdk_ver}, binaries={', '.join(mismatched_vs_sdk)}"
                )

        return bool(details), details

    def describe_toolchain(self) -> Dict[str, Any]:
        """Return full provenance, version, stdlib, SDK manifest, and mixed-build diagnostics."""
        specs = (
            ("eshkol-run", self.find_eshkol_run_info),
            ("eshkol-repl", self.find_eshkol_repl_info),
            ("eshkol-vm-standalone", self.find_eshkol_vm_info),
            ("eshkol-gpu-emit", self.find_eshkol_gpu_emit_info),
        )
        executables: Dict[str, Dict[str, Any]] = {}
        for name, finder in specs:
            bin_path, prov, searched = finder()
            ver = self.probe_version(bin_path) if bin_path is not None else None
            executables[name] = {
                "path": str(bin_path) if bin_path is not None else None,
                "version": ver,
                "version_tag": extract_version_tag(ver),
                "provenance": prov,
                "searched": searched,
            }

        stdlib_dir, stdlib_prov, stdlib_searched = self.find_stdlib_dir()
        stdlib_core = (stdlib_dir / "core") if stdlib_dir is not None else (self.repo_root / "lib" / "core")
        stdlib_count = len(list(stdlib_core.rglob("*.esk"))) if stdlib_core.is_dir() else 0
        stdlib_info: Dict[str, Any] = {
            "path": str(stdlib_dir) if stdlib_dir is not None else None,
            "core_dir": str(stdlib_core) if stdlib_core.is_dir() else None,
            "stdlib_esk": str(stdlib_dir / "stdlib.esk") if (stdlib_dir is not None and (stdlib_dir / "stdlib.esk").is_file()) else None,
            "provenance": stdlib_prov,
            "file_count": stdlib_count,
            "searched": stdlib_searched,
        }

        sdk_info = self.read_sdk_manifest()
        mixed_build, mixed_build_details = self.detect_mixed_build(
            executables, stdlib_info, sdk_info
        )

        return {
            "executables": executables,
            "stdlib": stdlib_info,
            "sdk": sdk_info,
            "mixed_build": mixed_build,
            "mixed_build_details": mixed_build_details,
        }

    def probe_readiness(
        self,
        *,
        timeout_sec: float = 2.0,
        toolchain: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Run a bounded fail-closed execution probe distinguishing discovery from tested readiness."""
        info = toolchain if toolchain is not None else self.describe_toolchain()
        exes = info["executables"]
        stdlib_path_str = info["stdlib"].get("path")
        stdlib_dir = Path(stdlib_path_str) if stdlib_path_str else None

        discovered = [name for name, meta in exes.items() if meta.get("path") is not None]
        missing = [name for name, meta in exes.items() if meta.get("path") is None]

        probes: Dict[str, Dict[str, Any]] = {}
        reasons: List[str] = []

        probe_source = "(display 42)\n"
        with tempfile.TemporaryDirectory(prefix="eshkol_mcp_probe_") as tmpdir:
            src_path = Path(tmpdir) / "probe.esk"
            src_path.write_text(probe_source, encoding="utf-8")

            # 1. Native runner probe
            run_path = exes["eshkol-run"].get("path")
            if run_path is None:
                probes["native"] = {
                    "discovered": False,
                    "tested": False,
                    "ok": False,
                    "diagnostic": "binary_not_found",
                    "exit_code": None,
                    "elapsed_ms": 0.0,
                    "stderr_snippet": "",
                }
            else:
                t0 = time.monotonic()
                try:
                    proc = subprocess.run(
                        [run_path, "-r", str(src_path)],
                        stdin=subprocess.DEVNULL,
                        capture_output=True,
                        text=True,
                        timeout=timeout_sec,
                        cwd=str(self.repo_root),
                        env=self.runner_subprocess_env(),
                        check=False,
                    )
                    elapsed_ms = round((time.monotonic() - t0) * 1000.0, 2)
                    out, err = proc.stdout or "", proc.stderr or ""
                    if is_stdlib_missing_output(out, err):
                        ok, diag = False, "stdlib_not_found"
                    elif proc.returncode != 0:
                        ok, diag = False, "native_execution_failed"
                    elif "42" not in out:
                        ok, diag = False, "unexpected_probe_output"
                    else:
                        ok, diag = True, None
                    probes["native"] = {
                        "discovered": True,
                        "tested": True,
                        "ok": ok,
                        "diagnostic": diag,
                        "exit_code": proc.returncode,
                        "elapsed_ms": elapsed_ms,
                        "stderr_snippet": err.strip()[:240],
                    }
                except subprocess.TimeoutExpired:
                    probes["native"] = {
                        "discovered": True,
                        "tested": True,
                        "ok": False,
                        "diagnostic": "timeout",
                        "exit_code": None,
                        "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 2),
                        "stderr_snippet": "",
                    }
                except OSError as exc:
                    probes["native"] = {
                        "discovered": True,
                        "tested": True,
                        "ok": False,
                        "diagnostic": "native_execution_failed",
                        "exit_code": None,
                        "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 2),
                        "stderr_snippet": str(exc)[:240],
                    }

            # 2. Standalone VM probe (always with ESHKOL_VM_NO_DISASM=1 and resolved ESHKOL_PATH)
            vm_path = exes["eshkol-vm-standalone"].get("path")
            if vm_path is None:
                probes["vm"] = {
                    "discovered": False,
                    "tested": False,
                    "ok": False,
                    "diagnostic": "binary_not_found",
                    "exit_code": None,
                    "elapsed_ms": 0.0,
                    "stderr_snippet": "",
                }
            else:
                t0 = time.monotonic()
                try:
                    proc = subprocess.run(
                        [vm_path, str(src_path)],
                        stdin=subprocess.DEVNULL,
                        capture_output=True,
                        text=True,
                        timeout=timeout_sec,
                        cwd=str(self.repo_root),
                        env=self.vm_subprocess_env(),
                        check=False,
                    )
                    elapsed_ms = round((time.monotonic() - t0) * 1000.0, 2)
                    out, err = proc.stdout or "", proc.stderr or ""
                    diag = classify_vm_diagnostic(
                        exit_code=proc.returncode,
                        timed_out=False,
                        stdout=out,
                        stderr=err,
                        stdlib_dir=stdlib_dir,
                    )
                    if diag is not None:
                        ok = False
                    elif "42" not in out:
                        ok, diag = False, "unexpected_probe_output"
                    else:
                        ok, diag = True, None
                    probes["vm"] = {
                        "discovered": True,
                        "tested": True,
                        "ok": ok,
                        "diagnostic": diag,
                        "exit_code": proc.returncode,
                        "elapsed_ms": elapsed_ms,
                        "stderr_snippet": err.strip()[:240],
                    }
                except subprocess.TimeoutExpired:
                    probes["vm"] = {
                        "discovered": True,
                        "tested": True,
                        "ok": False,
                        "diagnostic": "timeout",
                        "exit_code": None,
                        "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 2),
                        "stderr_snippet": "",
                    }
                except OSError as exc:
                    probes["vm"] = {
                        "discovered": True,
                        "tested": True,
                        "ok": False,
                        "diagnostic": "vm_execution_failed",
                        "exit_code": None,
                        "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 2),
                        "stderr_snippet": str(exc)[:240],
                    }

        failed_probes = [
            (name, p["diagnostic"])
            for name, p in probes.items()
            if p["discovered"] and not p["ok"]
        ]
        passed_probes = [
            name for name, p in probes.items() if p["discovered"] and p["ok"]
        ]

        for name, diag in failed_probes:
            reasons.append(f"{name}:{diag}")
        if missing:
            reasons.append("missing:" + ",".join(missing))
        if info["mixed_build"]:
            reasons.append("mixed_build")

        if not discovered:
            status = "stdlib-only"
        elif failed_probes and not passed_probes:
            status = "broken"
        elif failed_probes or missing or info["mixed_build"]:
            status = "degraded"
        else:
            status = "ready"

        return {
            "status": status,
            "tested_ready": status == "ready",
            "discovered": discovered,
            "missing": missing,
            "probes": probes,
            "reasons": reasons,
        }


def get_compiler_revision(repo_root: Path) -> str:
    """Return git HEAD SHA for repo_root, or 'unknown' if unavailable."""
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=2.0,
            cwd=str(repo_root),
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return "unknown"


def build_backend_comparison_receipt(
    *,
    repo_root: Path,
    selected_binaries: Mapping[str, Optional[str]],
    backends: Sequence[str],
    source: Optional[str] = None,
    compiler_version: Optional[str] = None,
    status: str = "equivalent",
    stdout_match: Optional[bool] = None,
    exit_code_match: Optional[bool] = None,
    unsupported_backends: Sequence[str] = (),
    details: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Construct a reproducible cross-host backend comparison receipt.

    Status values:
      - ``"equivalent"``: all compared backends produced matching output and exit code
      - ``"diverged"``: compared backends produced differing output or exit code
      - ``"timeout"``: at least one backend timed out
      - ``"unsupported_backend"``: one or more requested backends are unavailable/unsupported
      - ``"error"``: backend execution failed before comparison
    """
    source_sha = (
        hashlib.sha256(source.encode("utf-8")).hexdigest()
        if isinstance(source, str)
        else None
    )
    equiv_flag: Optional[bool]
    if status == "equivalent":
        equiv_flag = True
    elif status == "diverged":
        equiv_flag = False
    else:
        equiv_flag = None

    return {
        "schema": BACKEND_COMPARISON_RECEIPT_SCHEMA,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "compiler_revision": get_compiler_revision(repo_root),
        "compiler_version": compiler_version,
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "python": platform.python_version(),
        },
        "selected_binaries": {str(k): (str(v) if v is not None else None) for k, v in selected_binaries.items()},
        "source_sha256": source_sha,
        "backends": list(backends),
        "status": status,
        "output_equivalence": {
            "equivalent": equiv_flag,
            "stdout_match": stdout_match,
            "exit_code_match": exit_code_match,
            "unsupported_backends": list(unsupported_backends),
        },
        "details": dict(details or {}),
    }
