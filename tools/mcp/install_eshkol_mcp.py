#!/usr/bin/env python3
"""Idempotent installer for the Eshkol MCP server and SessionStart hook.

Supports Claude Code (~/.claude.json + ~/.claude/settings.json),
Antigravity (~/.gemini/antigravity-cli/mcp_config.json),
Cursor (~/.cursor/mcp.json), and Codex (~/.codex/config.toml).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tomllib
from pathlib import Path
from typing import Any, Dict, List, Optional


def _default_server_path() -> Path:
    return (Path(__file__).resolve().parent / "eshkol_mcp_server.py").resolve()


def _default_hook_path() -> Path:
    return (Path(__file__).resolve().parent / "eshkol_mcp_hook.py").resolve()


def _make_mcp_entry(server_path: Path, bin_dir: Optional[str]) -> Dict[str, Any]:
    entry: Dict[str, Any] = {
        "command": "python3",
        "args": [str(server_path)],
    }
    if bin_dir:
        entry["env"] = {"ESHKOL_BIN_DIR": bin_dir}
    return entry


def _update_json_mcp(
    config_path: Path,
    entry: Dict[str, Any],
    dry_run: bool,
) -> str:
    data: Dict[str, Any] = {}
    if config_path.exists():
        raw = config_path.read_text(encoding="utf-8").strip()
        if raw:
            data = json.loads(raw)
            if not isinstance(data, dict):
                raise ValueError(f"{config_path} root must be a JSON object")
    servers = data.setdefault("mcpServers", {})
    if not isinstance(servers, dict):
        raise ValueError(f"{config_path}: mcpServers must be a JSON object")
    if servers.get("eshkol") == entry:
        return f"UNCHANGED {config_path}"
    servers["eshkol"] = entry
    if dry_run:
        return f"WOULD_UPDATE {config_path}"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    if config_path.exists():
        shutil.copy2(config_path, config_path.with_suffix(config_path.suffix + ".bak"))
    config_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return f"UPDATED {config_path}"


def _update_claude_hook(
    settings_path: Path,
    hook_path: Path,
    dry_run: bool,
) -> str:
    hook_cmd = f"python3 {hook_path} --format claude-hook-json --event SessionStart"
    data: Dict[str, Any] = {}
    if settings_path.exists():
        raw = settings_path.read_text(encoding="utf-8").strip()
        if raw:
            data = json.loads(raw)
            if not isinstance(data, dict):
                raise ValueError(f"{settings_path} root must be a JSON object")
    hooks = data.setdefault("hooks", {})
    if not isinstance(hooks, dict):
        raise ValueError(f"{settings_path}: hooks must be a JSON object")
    session_hooks = hooks.setdefault("SessionStart", [])
    if not isinstance(session_hooks, list):
        raise ValueError(f"{settings_path}: hooks.SessionStart must be a JSON array")

    for item in session_hooks:
        if isinstance(item, dict):
            for sub in item.get("hooks", []):
                if isinstance(sub, dict) and str(sub.get("command", "")).strip() == hook_cmd:
                    return f"UNCHANGED {settings_path} (hook)"

    session_hooks.append(
        {
            "matcher": "",
            "hooks": [
                {
                    "type": "command",
                    "command": hook_cmd,
                }
            ],
        }
    )
    if dry_run:
        return f"WOULD_UPDATE {settings_path} (hook)"
    settings_path.parent.mkdir(parents=True, exist_ok=True)
    if settings_path.exists():
        shutil.copy2(settings_path, settings_path.with_suffix(settings_path.suffix + ".bak"))
    settings_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return f"UPDATED {settings_path} (hook)"


def inspect_codex_toml_drift(
    config_path: Path,
    server_path: Path,
    bin_dir: Optional[str],
) -> Dict[str, Any]:
    """Parse Codex config.toml with tomllib and compare effective [mcp_servers.eshkol]."""
    if not config_path.exists():
        return {"present": False, "drifted": False, "diffs": [], "effective": None}

    raw = config_path.read_text(encoding="utf-8")
    if not raw.strip():
        return {"present": False, "drifted": False, "diffs": [], "effective": None}

    try:
        parsed = tomllib.loads(raw)
    except tomllib.TOMLDecodeError as exc:
        raise ValueError(f"Invalid TOML in {config_path}: {exc}") from exc

    mcp_servers = parsed.get("mcp_servers")
    if not isinstance(mcp_servers, dict) or "eshkol" not in mcp_servers:
        return {"present": False, "drifted": False, "diffs": [], "effective": None}

    effective = mcp_servers["eshkol"]
    if not isinstance(effective, dict):
        return {
            "present": True,
            "drifted": True,
            "diffs": ["[mcp_servers.eshkol] is not a TOML table"],
            "effective": effective,
        }

    diffs: List[str] = []
    expected_cmd = "python3"
    expected_args = [str(server_path)]
    actual_cmd = effective.get("command")
    actual_args = effective.get("args")
    actual_env = effective.get("env") if isinstance(effective.get("env"), dict) else {}

    if actual_cmd != expected_cmd:
        diffs.append(f"command: expected {expected_cmd!r}, found {actual_cmd!r}")
    if actual_args != expected_args:
        diffs.append(f"args: expected {expected_args!r}, found {actual_args!r}")

    actual_bin_dir = actual_env.get("ESHKOL_BIN_DIR")
    if bin_dir is not None:
        if actual_bin_dir != bin_dir:
            diffs.append(f"env.ESHKOL_BIN_DIR: expected {bin_dir!r}, found {actual_bin_dir!r}")
    elif actual_bin_dir is not None:
        diffs.append(f"env.ESHKOL_BIN_DIR: expected unset, found {actual_bin_dir!r}")

    return {
        "present": True,
        "drifted": len(diffs) > 0,
        "diffs": diffs,
        "effective": effective,
    }


def _update_codex_toml(
    config_path: Path,
    server_path: Path,
    bin_dir: Optional[str],
    dry_run: bool,
) -> str:
    drift = inspect_codex_toml_drift(config_path, server_path, bin_dir)
    if drift["present"]:
        if not drift["drifted"]:
            return f"UNCHANGED {config_path} ([mcp_servers.eshkol] matches)"
        detail = "; ".join(drift["diffs"])
        return (
            f"DRIFT {config_path} ([mcp_servers.eshkol] differs: {detail}; "
            "preserving custom settings — update manually or remove stale entry)"
        )
    lines = [
        "",
        "[mcp_servers.eshkol]",
        'command = "python3"',
        f'args = [{json.dumps(str(server_path))}]',
    ]
    if bin_dir:
        lines.append(f'env = {{ ESHKOL_BIN_DIR = {json.dumps(bin_dir)} }}')
    block = "\n".join(lines) + "\n"
    if dry_run:
        return f"WOULD_APPEND {config_path}"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    if config_path.exists():
        shutil.copy2(config_path, config_path.with_suffix(config_path.suffix + ".bak"))
    with config_path.open("a", encoding="utf-8") as fh:
        fh.write(block)
    return f"UPDATED {config_path}"


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Install the Eshkol MCP server and SessionStart hook")
    parser.add_argument(
        "--target",
        choices=("claude", "codex", "antigravity", "cursor", "all"),
        default="all",
        help="Which agent client(s) to configure (default: all)",
    )
    parser.add_argument("--server-path", type=Path, default=_default_server_path())
    parser.add_argument("--hook-path", type=Path, default=_default_hook_path())
    parser.add_argument("--bin-dir", default=os.environ.get("ESHKOL_BIN_DIR") or None)
    parser.add_argument("--with-hook", action="store_true", help="Also install Claude Code SessionStart hook")
    parser.add_argument("--dry-run", action="store_true", help="Report changes without writing files")
    parser.add_argument("--home", type=Path, default=Path.home(), help="Override home directory (for testing)")
    args = parser.parse_args(argv)

    server_path = args.server_path.expanduser().resolve()
    hook_path = args.hook_path.expanduser().resolve()
    if not server_path.is_file():
        print(f"ERROR: MCP server not found: {server_path}", file=sys.stderr)
        return 1
    if args.with_hook and not hook_path.is_file():
        print(f"ERROR: MCP hook not found: {hook_path}", file=sys.stderr)
        return 1

    home = args.home.expanduser().resolve()
    entry = _make_mcp_entry(server_path, args.bin_dir)
    targets = ["claude", "codex", "antigravity", "cursor"] if args.target == "all" else [args.target]

    results: List[str] = []
    for target in targets:
        if target == "claude":
            results.append(_update_json_mcp(home / ".claude.json", entry, args.dry_run))
            if args.with_hook:
                results.append(_update_claude_hook(home / ".claude" / "settings.json", hook_path, args.dry_run))
        elif target == "antigravity":
            results.append(
                _update_json_mcp(home / ".gemini" / "antigravity-cli" / "mcp_config.json", entry, args.dry_run)
            )
        elif target == "cursor":
            results.append(_update_json_mcp(home / ".cursor" / "mcp.json", entry, args.dry_run))
        elif target == "codex":
            results.append(_update_codex_toml(home / ".codex" / "config.toml", server_path, args.bin_dir, args.dry_run))

    for line in results:
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
