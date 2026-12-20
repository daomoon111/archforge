"""archforge v0.4 pure-stdlib JSON-RPC 2.0 stdio MCP Server."""

from __future__ import annotations

import contextlib, json, sys, time
from pathlib import Path
from typing import Any, BinaryIO

from .compiler import compile_gene
from .schema import parse_design_gene
from .spatial_query import run_spatial_queries
from .state import gene_path, load_raw_gene
from .studio import (
    SCHEMA_CHEATSHEET,
    STUDIO_SYSTEM_PROMPT,
    RelayBackend,
    StudioController,
    pack_selection_context,
)

_PROTOCOL_VERSION = "2024-11-05"
_SERVER_INFO = {"name": "archforge", "version": "0.4.0"}


def _tool_def(name: str, desc: str, props: dict[str, Any], required: list[str] | None = None) -> dict[str, Any]:
    schema: dict[str, Any] = {"type": "object", "properties": props, "additionalProperties": False}
    if required:
        schema["required"] = required
    return {"name": name, "description": desc, "inputSchema": schema}


_TOOLS: list[dict[str, Any]] = [
    _tool_def("archforge_get_schema", "Return compact DesignGene / PatchSpec schema cheat-sheet and B-Rep physics rules.", {}),
    _tool_def("archforge_get_selection", "Return 3D viewport selection IDs, Z-up bounding boxes, source element JSON, and any pending edit.", {}),
    _tool_def("archforge_get_pending_edit", "Fetch the latest browser-queued edit instruction with anchored 3D selection context (optional short poll wait_sec <= 25).", {
        "wait_sec": {"type": "number", "minimum": 0, "maximum": 25, "default": 0},
    }),
    _tool_def("archforge_inspect", "Compile the project and return summary, metrics, or compiled element list.", {
        "section": {"type": "string", "enum": ["summary", "elements", "metrics"], "default": "summary"},
    }),
    _tool_def("archforge_query_physics", "Run deterministic B-Rep collision, sightline, and stair headroom queries.", {
        "collisions_only": {"type": "boolean", "default": True}, "spec": {"type": "object"},
    }),
    _tool_def("archforge_apply_patch", "Validate and atomically apply a PatchSpec or DesignGene via the Studio B-Rep physical court.", {
        "patch": {"type": "object"}, "instruction": {"type": "string"},
    }, required=["patch"]),
    _tool_def("archforge_undo", "Undo the last committed model change by restoring the previous snapshot.", {}),
]


class ArchforgeMCPServer:
    """Pure-stdlib JSON-RPC 2.0 MCP server backed by archforge StudioController."""

    def __init__(self, project_dir: Path) -> None:
        self.project_dir = Path(project_dir).resolve()
        self._ctrl = StudioController(self.project_dir, backend=RelayBackend())

    def _compile_current(self) -> tuple[dict[str, Any], Any]:
        raw = load_raw_gene(self.project_dir)
        model = compile_gene(parse_design_gene(raw), base_dir=gene_path(self.project_dir).parent)
        return raw, model

    def _dispatch_tool(self, name: str, args: dict[str, Any]) -> tuple[dict[str, Any], bool]:
        if name == "archforge_get_schema":
            return {"schema_guide": SCHEMA_CHEATSHEET, "system_rules": STUDIO_SYSTEM_PROMPT}, False
        if name == "archforge_get_pending_edit":
            wait_sec = min(25.0, max(0.0, float(args.get("wait_sec") or 0.0)))
            deadline = time.monotonic() + wait_sec
            while True:
                pending = self._ctrl.get_pending_edit(include_context=True)
                if pending.get("has_pending") or time.monotonic() >= deadline:
                    return pending, False
                time.sleep(min(0.25, max(0.02, deadline - time.monotonic())))
        if name == "archforge_get_selection":
            sel = self._ctrl.get_selection()
            ids = sel.get("selected_ids", [])
            ctx = pack_selection_context(self.project_dir, ids)
            return {
                "selected_ids": ids, "updated_at": sel.get("updated_at", 0.0), "details": sel.get("details", []),
                "selected_instances": ctx.get("selected_instances", []),
                "selected_source_elements": ctx.get("selected_source_elements", []), "context": ctx,
                "pending_edit": self._ctrl.get_pending_edit(include_context=False).get("pending_edit"),
            }, False
        if name == "archforge_inspect":
            section = str(args.get("section") or "summary").strip().lower()
            if section not in ("summary", "elements", "metrics"):
                return {"error": f"Invalid section '{section}' (use summary|elements|metrics)"}, True
            raw, model = self._compile_current()
            if section == "metrics":
                return {"name": raw.get("name", ""), "metrics": model.metrics, "errors": model.errors}, False
            if section == "elements":
                elems = [{
                    "id": e.id, "source_id": e.source_id, "kind": e.kind, "category": e.category,
                    "level": e.level, "material": e.material,
                    "volume_m3": round(float(getattr(e, "volume", getattr(e, "volume_m3", 0.0))), 6), "bbox": e.bbox,
                } for e in model.elements]
                return {"name": raw.get("name", ""), "element_count": len(elems), "elements": elems, "errors": model.errors}, False
            return {
                "name": raw.get("name", ""), "description": raw.get("description", ""),
                "params": raw.get("params", {}), "levels": raw.get("levels", []),
                "element_count": len(model.elements), "metrics": model.metrics, "errors": model.errors,
            }, False
        if name == "archforge_query_physics":
            spec = args.get("spec")
            if spec is not None and not isinstance(spec, dict):
                return {"error": "'spec' must be a JSON object"}, True
            _, model = self._compile_current()
            collisions_only = bool(args["collisions_only"]) if "collisions_only" in args else (spec is None)
            return run_spatial_queries(model, spec=spec, collisions_only=collisions_only), False
        if name == "archforge_apply_patch":
            patch = args.get("patch")
            if not isinstance(patch, (dict, str)) or (isinstance(patch, str) and not patch.strip()):
                return {"error": "'patch' (PatchSpec or DesignGene) is required"}, True
            res = self._ctrl.edit(instruction=str(args.get("instruction") or "MCP apply_patch"), manual_json=patch)
            return res, not bool(res.get("committed", False))
        if name == "archforge_undo":
            res = self._ctrl.undo()
            return res, res.get("status") == "error"
        return {"error": f"Unknown tool: {name}"}, True

    def handle_message(self, msg: dict[str, Any]) -> dict[str, Any] | None:
        method = str(msg.get("method", ""))
        if "id" not in msg or msg.get("id") is None or method == "notifications/initialized":
            return None
        msg_id = msg["id"]
        if method == "initialize":
            result: dict[str, Any] = {"protocolVersion": _PROTOCOL_VERSION, "capabilities": {"tools": {}}, "serverInfo": _SERVER_INFO}
        elif method == "ping":
            result = {}
        elif method == "tools/list":
            result = {"tools": _TOOLS}
        elif method == "tools/call":
            params = msg.get("params") if isinstance(msg.get("params"), dict) else {}
            tool_name = str(params.get("name", ""))
            tool_args = params.get("arguments") if isinstance(params.get("arguments"), dict) else {}
            try:
                with contextlib.redirect_stdout(sys.stderr):
                    payload, is_err = self._dispatch_tool(tool_name, tool_args)
            except Exception as exc:
                print(f"[archforge-mcp] tool '{tool_name}' error: {exc}", file=sys.stderr, flush=True)
                payload, is_err = {"error": f"{type(exc).__name__}: {exc}"}, True
            result = {"content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False)}], "isError": is_err}
        else:
            return {"jsonrpc": "2.0", "id": msg_id, "error": {"code": -32601, "message": f"Method not found: {method}"}}
        return {"jsonrpc": "2.0", "id": msg_id, "result": result}


def _write_frame(out: BinaryIO, resp: dict[str, Any], use_lsp: bool) -> None:
    body = json.dumps(resp, ensure_ascii=False).encode("utf-8")
    out.write(f"Content-Length: {len(body)}\r\n\r\n".encode("ascii") + body if use_lsp else body + b"\n")
    out.flush()


def run_stdio_server(project_dir: Path) -> None:
    """Run the MCP server over stdin/stdout supporting both NDJSON and Content-Length framing."""
    server = ArchforgeMCPServer(project_dir)
    inp, out = sys.stdin.buffer, sys.stdout.buffer
    while True:
        line = inp.readline()
        if not line:
            break
        stripped = line.strip()
        if not stripped:
            continue
        use_lsp = not stripped.startswith(b"{")
        if use_lsp:
            length: int | None = None
            cur = line
            while cur and cur.strip():
                low = cur.decode("ascii", errors="ignore").lower()
                if low.startswith("content-length:"):
                    length = int(low.split(":", 1)[1].strip())
                cur = inp.readline()
            if length is None:
                continue
            raw = inp.read(length)
            if not raw:
                break
        else:
            raw = stripped
        try:
            msg = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            print(f"[archforge-mcp] parse error: {exc}", file=sys.stderr, flush=True)
            _write_frame(out, {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {exc}"}}, use_lsp)
            continue
        if not isinstance(msg, dict):
            _write_frame(out, {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid Request"}}, use_lsp)
            continue
        resp = server.handle_message(msg)
        if resp is not None:
            _write_frame(out, resp, use_lsp)
