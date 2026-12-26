#!/usr/bin/env python3
"""Eshkol MCP server entrypoint (modularized across tools/mcp/_mcp_*.py)."""

from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):
    _repo_root = str(Path(__file__).resolve().parents[2])
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)
    from tools.mcp._mcp_runtime import *  # noqa: F401,F403
    from tools.mcp._mcp_runtime import (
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
    from tools.mcp._mcp_tool_schemas import _McpToolSchemasMixin
    from tools.mcp._mcp_tools_core import _McpToolsCoreMixin
    from tools.mcp._mcp_tools_ratchet import _McpToolsRatchetMixin
    from tools.mcp._mcp_tools_noesis import _McpToolsNoesisMixin
else:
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
    from ._mcp_tool_schemas import _McpToolSchemasMixin
    from ._mcp_tools_core import _McpToolsCoreMixin
    from ._mcp_tools_ratchet import _McpToolsRatchetMixin
    from ._mcp_tools_noesis import _McpToolsNoesisMixin


class EshkolMCPServer(
    _McpToolSchemasMixin,
    _McpToolsCoreMixin,
    _McpToolsRatchetMixin,
    _McpToolsNoesisMixin,
):
    """Stateful MCP JSON-RPC 2.0 server for the Eshkol toolchain."""

    def __init__(
        self,
        repo_root: Optional[Path] = None,
        env: Optional[Dict[str, str]] = None,
    ) -> None:
        self.repo_root = (repo_root or _default_repo_root()).resolve()
        self.server_name = SERVER_NAME
        self.server_version = SERVER_VERSION
        self.discovery = ToolchainDiscovery(repo_root=self.repo_root, env=env)
        self.env = self.discovery.env
        self.repl_sessions = ReplSessionManager(
            discovery=self.discovery,
            repo_root=self.repo_root,
            env=self.env,
        )
        self._initialized = False
        self._cancel_lock = threading.Lock()
        self._cancelled_ids: set[Any] = set()
        self._active_cancel_events: Dict[Any, threading.Event] = {}
        self._tool_schemas_cache: Optional[Dict[str, Dict[str, Any]]] = None

    def _tool_schema_map(self) -> Dict[str, Dict[str, Any]]:
        if self._tool_schemas_cache is None:
            self._tool_schemas_cache = {
                str(defn["name"]): defn.get("inputSchema", {})
                for defn in self.tool_definitions()
                if isinstance(defn, dict) and isinstance(defn.get("name"), str)
            }
        return self._tool_schemas_cache

    def register_request(self, req_id: Any) -> threading.Event:
        """Register an in-flight request ID and return its cancellation Event."""
        with self._cancel_lock:
            ev = threading.Event()
            if req_id in self._cancelled_ids:
                ev.set()
            self._active_cancel_events[req_id] = ev
            return ev

    def cancel_request(self, req_id: Any) -> bool:
        """Mark a request ID as cancelled and signal its active Event if running."""
        with self._cancel_lock:
            self._cancelled_ids.add(req_id)
            ev = self._active_cancel_events.get(req_id)
            if ev is not None:
                ev.set()
                return True
            return False

    def is_cancelled(self, req_id: Any) -> bool:
        with self._cancel_lock:
            return req_id in self._cancelled_ids

    def finish_request(self, req_id: Any) -> None:
        with self._cancel_lock:
            self._active_cancel_events.pop(req_id, None)
            self._cancelled_ids.discard(req_id)

    def close(self) -> None:
        """Cleanly terminate any persistent background subprocesses."""
        self.repl_sessions.close_all()


    def dispatch_tool(self, name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        handlers = {
            "eshkol_eval": self.tool_eshkol_eval,
            "eshkol_compile": self.tool_eshkol_compile,
            "eshkol_vm_parity": self.tool_eshkol_vm_parity,
            "eshkol_gpu_emit": self.tool_eshkol_gpu_emit,
            "eshkol_stdlib_search": self.tool_eshkol_stdlib_search,
            "eshkol_toolchain_info": self.tool_eshkol_toolchain_info,
            "eshkol_repl_session": self.tool_eshkol_repl_session,
            "eshkol_ad_gradcheck": self.tool_eshkol_ad_gradcheck,
            "eshkol_proof_check": self.tool_eshkol_proof_check,
            "eshkol_render_visual": self.tool_eshkol_render_visual,
            "eshkol_ir_inspect": self.tool_eshkol_ir_inspect,
            "eshkol_benchmark": self.tool_eshkol_benchmark,
            "eshkol_icc_bridge": self.tool_eshkol_icc_bridge,
            "eshkol_tsotchke_sync": self.tool_eshkol_tsotchke_sync,
            "eshkol_fuzz_shrink": self.tool_eshkol_fuzz_shrink,
            "eshkol_refactor_slice": self.tool_eshkol_refactor_slice,
            "eshkol_ratchet_gate": self.tool_eshkol_ratchet_gate,
            "eshkol_emi_fuzz": self.tool_eshkol_emi_fuzz,
            "eshkol_qd_archive": self.tool_eshkol_qd_archive,
            "eshkol_ratchet_ledger": self.tool_eshkol_ratchet_ledger,
            "eshkol_oracle_suite": self.tool_eshkol_oracle_suite,
            "eshkol_mesh_exec": self.tool_eshkol_mesh_exec,
            "eshkol_frontier_propose": self.tool_eshkol_frontier_propose,
            "eshkol_predict_impact": self.tool_eshkol_predict_impact,
            "eshkol_predict_abstract": self.tool_eshkol_predict_abstract,
            "eshkol_predict_perf": self.tool_eshkol_predict_perf,
            "eshkol_predict_sensitivity": self.tool_eshkol_predict_sensitivity,
            "eshkol_predict_counterfactual": self.tool_eshkol_predict_counterfactual,
            "eshkol_predict_next_experiment": self.tool_eshkol_predict_next_experiment,
            "eshkol_world_model": self.tool_eshkol_world_model,
            "eshkol_compile_intent": self.tool_eshkol_compile_intent,
            "eshkol_noesis_arbitrate": self.tool_eshkol_noesis_arbitrate,
            "eshkol_honesty_gate": self.tool_eshkol_honesty_gate,
            "eshkol_noesis_certify": self.tool_eshkol_noesis_certify,
        }
        handler = handlers.get(name)
        if handler is None:
            return {
                "ok": False,
                "error": "unknown_tool",
                "error_code": E_INVALID_ARGS,
                "message": f"Unknown tool: {name}",
            }
        return _attach_error_code(handler(arguments))

    def handle_message(self, msg: Any) -> Optional[Dict[str, Any]]:
        if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0":
            return {
                "jsonrpc": "2.0",
                "id": msg.get("id") if isinstance(msg, dict) else None,
                "error": {"code": -32600, "message": "Invalid Request"},
            }

        has_id = "id" in msg
        req_id = msg.get("id")
        method = msg.get("method")
        has_params = "params" in msg
        params = msg.get("params")

        # Validate id type per JSON-RPC 2.0 (string, number, or null; never bool/list/dict)
        if has_id and (isinstance(req_id, bool) or not isinstance(req_id, (str, int, type(None)))):
            return {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32600, "message": "Invalid Request: invalid id type"},
            }

        if not isinstance(method, str) or not method:
            return {
                "jsonrpc": "2.0",
                "id": req_id if has_id else None,
                "error": {"code": -32600, "message": "Invalid Request: missing or invalid method"},
            }

        if has_params and params is not None and not isinstance(params, (dict, list)):
            if not has_id:
                return None
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32600, "message": "Invalid Request: params must be an object or array"},
            }

        # Suppress replies for ALL ID-less JSON-RPC notifications before dispatch.
        if not has_id:
            if method == "notifications/initialized":
                self._initialized = True
            elif method == "notifications/cancelled":
                if isinstance(params, dict) and "requestId" in params:
                    self.cancel_request(params["requestId"])
            return None

        # Notifications sent with an explicit id are still non-responding or invalid; handle safely.
        if method == "notifications/initialized":
            self._initialized = True
            return None
        if method == "notifications/cancelled":
            if isinstance(params, dict) and "requestId" in params:
                self.cancel_request(params["requestId"])
            return None
        if method.startswith("notifications/"):
            return None

        if method == "initialize":
            req_ver = None
            if isinstance(params, dict):
                req_ver = params.get("protocolVersion")
            negotiated = (
                req_ver
                if isinstance(req_ver, str) and req_ver in SUPPORTED_PROTOCOL_VERSIONS
                else DEFAULT_PROTOCOL_VERSION
            )
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": negotiated,
                    "capabilities": {
                        "tools": {"listChanged": False},
                        "resources": {"subscribe": False, "listChanged": False},
                        "prompts": {"listChanged": False},
                    },
                    "serverInfo": {
                        "name": SERVER_NAME,
                        "version": SERVER_VERSION,
                    },
                },
            }

        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}

        if method == "tools/list":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"tools": self.tool_definitions()},
            }

        if method == "resources/list":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"resources": _list_mcp_resources()},
            }

        if method == "resources/read":
            if not isinstance(params, dict) or not isinstance(params.get("uri"), str) or not params["uri"].strip():
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32602, "message": "Invalid params: expected uri (non-empty string)"},
                }
            uri = params["uri"].strip()
            content = _read_mcp_resource(self, uri)
            if content is None:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32602, "message": f"Unknown resource URI: {uri}"},
                }
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"contents": [content]},
            }

        if method == "prompts/list":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"prompts": _list_mcp_prompts()},
            }

        if method == "prompts/get":
            if not isinstance(params, dict) or not isinstance(params.get("name"), str) or not params["name"].strip():
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32602, "message": "Invalid params: expected name (non-empty string)"},
                }
            prompt_name = params["name"].strip()
            prompt_args = params.get("arguments", {})
            if prompt_args is not None and not isinstance(prompt_args, dict):
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32602, "message": "Invalid params: arguments must be an object"},
                }
            rendered = _get_mcp_prompt(prompt_name, prompt_args)
            if rendered is None:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32602, "message": f"Unknown prompt: {prompt_name}"},
                }
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": rendered,
            }

        if method == "tools/call":
            if not isinstance(params, dict):
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32602, "message": "Invalid params: expected object"},
                }
            tool_name = params.get("name")
            tool_args = params.get("arguments", {})
            if not isinstance(tool_name, str) or not isinstance(tool_args, dict):
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32602, "message": "Invalid params: expected name (string) and arguments (object)"},
                }
            schema_map = self._tool_schema_map()
            if tool_name not in schema_map:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32602, "message": f"Unknown tool: {tool_name}"},
                }
            schema_err = _validate_json_schema(tool_args, schema_map[tool_name])
            if schema_err is not None:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32602, "message": f"Invalid params for {tool_name}: {schema_err}"},
                }
            result = self.dispatch_tool(tool_name, tool_args)
            if result.get("error") == "unknown_tool":
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32602, "message": result["message"]},
                }
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [
                        {
                            "type": "text",
                            "text": json.dumps(result, indent=2, sort_keys=True),
                        }
                    ],
                    "structuredContent": result,
                    "isError": not bool(result.get("ok", False)),
                },
            }

        if not has_id:
            return None
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }


# ----------------------------------------------------------------------
# Dual-framing stdio transport (Content-Length and newline-delimited JSON)
# ----------------------------------------------------------------------


def read_framed_message(stream: BinaryIO) -> Tuple[Optional[bytes], str]:
    """Read one JSON-RPC message from a binary stream.

    Supports both `Content-Length: N\\r\\n\\r\\n<body>` framing and
    newline-delimited JSON. Returns `(payload_bytes, framing_mode)` where
    `framing_mode` is `"content-length"` or `"jsonl"`, or `(None, "")` on EOF.
    """
    while True:
        first_line = stream.readline()
        if not first_line:
            return None, ""
        stripped = first_line.strip()
        if not stripped:
            continue

        lower = stripped.lower()
        if lower.startswith(b"content-length:") or b":" in stripped and not stripped.startswith((b"{", b"[")):
            headers: Dict[str, str] = {}
            line = first_line
            while line and line.strip():
                decoded = line.decode("ascii", errors="replace")
                if ":" in decoded:
                    k, v = decoded.split(":", 1)
                    headers[k.strip().lower()] = v.strip()
                line = stream.readline()
            raw_len = headers.get("content-length")
            if raw_len is None:
                return b"", "content-length"
            try:
                content_len = int(raw_len)
            except ValueError:
                return b"", "content-length"
            if content_len < 0:
                return b"", "content-length"
            body = stream.read(content_len)
            if len(body) < content_len:
                return None, ""
            return body, "content-length"

        return stripped, "jsonl"


def write_framed_message(stream: BinaryIO, response: Dict[str, Any], framing: str) -> None:
    encoded = json.dumps(response, separators=(",", ":")).encode("utf-8")
    if framing == "content-length":
        header = f"Content-Length: {len(encoded)}\r\n\r\n".encode("ascii")
        stream.write(header)
        stream.write(encoded)
    else:
        stream.write(encoded + b"\n")
    stream.flush()


_FAST_CONTROL_METHODS = frozenset(
    {
        "initialize",
        "ping",
        "tools/list",
        "resources/list",
        "prompts/list",
    }
)


def serve_stdio(
    server: EshkolMCPServer,
    in_stream: Optional[BinaryIO] = None,
    out_stream: Optional[BinaryIO] = None,
    max_workers: int = 4,
) -> int:
    reader = in_stream if in_stream is not None else sys.stdin.buffer
    writer = out_stream if out_stream is not None else sys.stdout.buffer
    writer_lock = threading.Lock()

    def _safe_write(payload: Dict[str, Any], framing_mode: str) -> None:
        with writer_lock:
            write_framed_message(writer, payload, framing_mode)

    def _run_worker_request(msg: Dict[str, Any], framing_mode: str, req_id: Any, cancel_ev: threading.Event) -> None:
        try:
            if cancel_ev.is_set():
                return
            response = server.handle_message(msg)
            if response is not None and not cancel_ev.is_set():
                _safe_write(response, framing_mode)
        finally:
            server.finish_request(req_id)

    with ThreadPoolExecutor(max_workers=max(1, int(max_workers)), thread_name_prefix="eshkol-mcp-worker") as pool:
        while True:
            raw_payload, framing = read_framed_message(reader)
            if raw_payload is None:
                # Clean EOF: wait for in-flight workers to drain via context manager exit.
                return 0
            if not raw_payload:
                err = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": "Parse error: empty message"},
                }
                _safe_write(err, framing or "jsonl")
                continue

            try:
                msg = json.loads(raw_payload.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                err = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": f"Parse error: {exc}"},
                }
                _safe_write(err, framing)
                continue

            # Invalid requests, ID-less notifications (including notifications/cancelled),
            # and lightweight control methods execute immediately on the reader thread so
            # long-running tool calls never block ping or cancellation.
            if (
                not isinstance(msg, dict)
                or msg.get("jsonrpc") != "2.0"
                or "id" not in msg
                or not isinstance(msg.get("method"), str)
                or msg.get("method") in _FAST_CONTROL_METHODS
                or str(msg.get("method", "")).startswith("notifications/")
            ):
                response = server.handle_message(msg)
                if response is not None:
                    _safe_write(response, framing)
                continue

            req_id = msg.get("id")
            if isinstance(req_id, bool) or not isinstance(req_id, (str, int, type(None))):
                response = server.handle_message(msg)
                if response is not None:
                    _safe_write(response, framing)
                continue

            cancel_ev = server.register_request(req_id)
            pool.submit(_run_worker_request, msg, framing, req_id, cancel_ev)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Eshkol MCP JSON-RPC 2.0 stdio server."
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=None,
        help="Path to the Eshkol repository root (defaults to auto-detected repo root).",
    )
    args = parser.parse_args(argv)
    server = EshkolMCPServer(repo_root=args.repo_root)
    return serve_stdio(server)


if __name__ == "__main__":
    raise SystemExit(main())
