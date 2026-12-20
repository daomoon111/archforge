"""Interactive Three.js 3D architectural sandbox exporter, live SSE hot-reload server, and multi-scheme comparer."""

from __future__ import annotations

import hashlib
import http.server
import json
import queue
import socketserver
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

from .compiler import CompiledElement, CompiledModel, compile_gene
from .schema import parse_design_gene

ASSETS_DIR = Path(__file__).parent / "assets"

MATERIAL_PALETTE: dict[str, dict[str, Any]] = {
    "warm_stone": {"color": "#d8cdb8", "roughness": 0.82, "metalness": 0.04, "opacity": 1.0},
    "travertine": {"color": "#e5dccb", "roughness": 0.72, "metalness": 0.05, "opacity": 1.0},
    "dark_wood": {"color": "#5c3d28", "roughness": 0.62, "metalness": 0.06, "opacity": 1.0},
    "oak_wood": {"color": "#9c734b", "roughness": 0.68, "metalness": 0.05, "opacity": 1.0},
    "concrete": {"color": "#b9bcc0", "roughness": 0.88, "metalness": 0.05, "opacity": 1.0},
    "plaster": {"color": "#efeae0", "roughness": 0.90, "metalness": 0.02, "opacity": 1.0},
    "dark_steel": {"color": "#2f3740", "roughness": 0.42, "metalness": 0.62, "opacity": 1.0},
    "bronze": {"color": "#8c6d46", "roughness": 0.36, "metalness": 0.72, "opacity": 1.0},
    "glass": {"color": "#a8d4e8", "roughness": 0.12, "metalness": 0.15, "opacity": 0.34},
    "marble": {"color": "#ebe6dd", "roughness": 0.45, "metalness": 0.08, "opacity": 1.0},
    "figure_accent": {"color": "#d95b43", "roughness": 0.55, "metalness": 0.05, "opacity": 1.0},
    "site_contour": {"color": "#cfc6b8", "roughness": 0.92, "metalness": 0.01, "opacity": 1.0},
    "water": {"color": "#8fb3be", "roughness": 0.16, "metalness": 0.08, "opacity": 0.44},
}


_TESS_CACHE_MAX = 512
_TESS_CACHE: "OrderedDict[tuple[str, str, float], dict[str, Any]]" = OrderedDict()
_TESS_CACHE_LOCK = threading.Lock()


def clear_tess_cache() -> None:
    """Clear the in-memory mesh tessellation cache."""
    with _TESS_CACHE_LOCK:
        _TESS_CACHE.clear()


def _tessellate_to_threejs(el: CompiledElement, tolerance: float = 0.06) -> dict[str, Any]:
    """Tessellate build123d solid and convert Z-up (x,y,z) -> Three.js Y-up (x,z,-y) with LRU cache."""
    tol = 0.04 if el.category in ("figure", "railing") else tolerance
    cache_id = (el.cache_key, el.id, round(tol, 5)) if el.cache_key else None
    if cache_id is not None:
        with _TESS_CACHE_LOCK:
            cached = _TESS_CACHE.get(cache_id)
            if cached is not None:
                _TESS_CACHE.move_to_end(cache_id)
                return dict(cached)

    verts, tris = el.shape.tessellate(tol)
    flat_pos: list[float] = []
    for v in verts:
        # Z-up -> Three.js Y-up: (x, y, z) -> (x, z, -y)
        flat_pos.append(round(float(v.X), 4))
        flat_pos.append(round(float(v.Z), 4))
        flat_pos.append(round(float(-v.Y), 4))

    flat_idx: list[int] = []
    for t in tris:
        flat_idx.extend([int(t[0]), int(t[1]), int(t[2])])

    bmin = el.bbox["min"]
    bmax = el.bbox["max"]
    arch_center_zup = [
        round(0.5 * (bmin[0] + bmax[0]), 2),
        round(0.5 * (bmin[1] + bmax[1]), 2),
        round(0.5 * (bmin[2] + bmax[2]), 2),
    ]
    arch_size_zup = [
        round(bmax[0] - bmin[0], 2),
        round(bmax[1] - bmin[1], 2),
        round(bmax[2] - bmin[2], 2),
    ]

    result = {
        "id": el.id,
        "source_id": el.source_id,
        "kind": el.kind,
        "category": el.category,
        "level": el.level,
        "material": el.material,
        "visible": el.visible,
        "volume_m3": el.volume,
        "area_xy_m2": el.area_xy,
        "bbox": el.bbox,
        "arch_center_zup": arch_center_zup,
        "arch_size_zup": arch_size_zup,
        "meta": el.meta,
        "positions": flat_pos,
        "indices": flat_idx,
        "vertex_count": len(verts),
        "triangle_count": len(tris),
    }
    if cache_id is not None:
        with _TESS_CACHE_LOCK:
            _TESS_CACHE[cache_id] = result
            _TESS_CACHE.move_to_end(cache_id)
            while len(_TESS_CACHE) > _TESS_CACHE_MAX:
                _TESS_CACHE.popitem(last=False)
    return dict(result)


def _default_camera_presets(model: CompiledModel) -> list[dict[str, Any]]:
    """Compute intuitive architectural camera presets in Three.js Y-up coordinates."""
    bb = model.metrics["bbox"]
    mn = bb["min"]
    mx = bb["max"]
    cx = 0.5 * (mn[0] + mx[0])
    cy = 0.5 * (mn[1] + mx[1])
    cz = 0.5 * (mn[2] + mx[2])
    sx = max(4.0, mx[0] - mn[0])
    sy = max(4.0, mx[1] - mn[1])
    sz = max(4.0, mx[2] - mn[2])
    diag = max(sx, sy, sz)

    def to_y_up(p: tuple[float, float, float]) -> list[float]:
        return [round(p[0], 2), round(p[2], 2), round(-p[1], 2)]

    presets: list[dict[str, Any]] = []
    if model.gene.camera_presets:
        for cp in model.gene.camera_presets:
            presets.append(
                {
                    "name": cp.name,
                    "pos": to_y_up(cp.position),
                    "target": to_y_up(cp.target),
                }
            )
    else:
        presets.extend(
            [
                {
                    "name": "鸟瞰全景",
                    "pos": to_y_up((cx + diag * 0.95, cy - diag * 1.05, mn[2] + sz * 1.15)),
                    "target": to_y_up((cx, cy, cz * 0.8)),
                },
                {
                    "name": "中庭人视点 (1.7m)",
                    "pos": to_y_up((cx, mn[1] + sy * 0.16, mn[2] + 1.7)),
                    "target": to_y_up((cx, cy + sy * 0.15, mn[2] + sz * 0.42)),
                },
                {
                    "name": "二层环廊俯瞰",
                    "pos": to_y_up((cx - sx * 0.34, cy - sy * 0.28, mn[2] + min(sz * 0.45, 6.2))),
                    "target": to_y_up((cx + sx * 0.08, cy + sy * 0.12, mn[2] + 2.2)),
                },
                {
                    "name": "正剖面视图",
                    "pos": to_y_up((cx + diag * 1.35, cy, cz)),
                    "target": to_y_up((cx, cy, cz)),
                },
            ]
        )
    return presets


def _load_three_bundle() -> tuple[str, str]:
    three_js = (ASSETS_DIR / "three.min.js").read_text(encoding="utf-8")
    orbit_js = (ASSETS_DIR / "OrbitControls.js").read_text(encoding="utf-8")
    return three_js, orbit_js


def _build_variant_payload(
    model: CompiledModel,
    label: str | None = None,
    tolerance: float = 0.06,
) -> dict[str, Any]:
    """Build a serializable scene variant payload from a CompiledModel."""
    meshes = [_tessellate_to_threejs(el, tolerance=tolerance) for el in model.elements]
    total_tris = sum(m["triangle_count"] for m in meshes)
    total_verts = sum(m["vertex_count"] for m in meshes)
    return {
        "label": label or model.gene.name,
        "name": model.gene.name,
        "description": model.gene.description,
        "levels": [lv.model_dump() for lv in model.gene.levels],
        "metrics": {
            **model.metrics,
            "mesh_count": len(meshes),
            "triangle_count": total_tris,
            "vertex_count": total_verts,
        },
        "camera_presets": _default_camera_presets(model),
        "meshes": meshes,
    }


def _load_studio_ui_snippet() -> str:
    """Load optional Studio Mode lightweight UI/JS snippet (only used when studio_mode=True)."""
    try:
        from .studio_ui import render_studio_ui_snippet

        return render_studio_ui_snippet()
    except ImportError:
        return ""


def _render_html_from_variants(
    variants: list[dict[str, Any]],
    watch_mode: bool = False,
    version: int = 1,
    studio_mode: bool = False,
) -> tuple[str, dict[str, Any]]:
    if not variants:
        raise ValueError("At least one compiled variant is required to build sandbox HTML")

    primary = variants[0]
    scene_payload: dict[str, Any] = {
        "name": primary["name"],
        "description": primary["description"],
        "levels": primary["levels"],
        "metrics": primary["metrics"],
        "materials": MATERIAL_PALETTE,
        "camera_presets": primary["camera_presets"],
        "meshes": primary["meshes"],
        "variants": variants,
        "watch_mode": watch_mode,
        "version": version,
    }
    if studio_mode:
        scene_payload["studio_mode"] = True

    three_js, orbit_js = _load_three_bundle()
    payload_json = json.dumps(scene_payload, ensure_ascii=False, separators=(",", ":")).replace(
        "</script>", "<\\/script>"
    )

    title = (
        " vs ".join(v["label"] for v in variants)
        if len(variants) > 1
        else primary["name"]
    )
    studio_inject = _load_studio_ui_snippet() if studio_mode else ""
    html = _HTML_TEMPLATE.replace("__THREE_JS__", three_js)
    html = html.replace("__ORBIT_JS__", orbit_js)
    html = html.replace("__SCENE_DATA__", payload_json)
    html = html.replace("__TITLE__", title)
    html = html.replace("<!-- __STUDIO_INJECT__ -->", studio_inject)

    total_meshes = sum(v["metrics"]["mesh_count"] for v in variants)
    total_tris = sum(v["metrics"]["triangle_count"] for v in variants)
    total_verts = sum(v["metrics"]["vertex_count"] for v in variants)
    stats = {
        "variant_count": len(variants),
        "mesh_count": primary["metrics"]["mesh_count"] if len(variants) == 1 else total_meshes,
        "triangle_count": primary["metrics"]["triangle_count"] if len(variants) == 1 else total_tris,
        "vertex_count": primary["metrics"]["vertex_count"] if len(variants) == 1 else total_verts,
        "html_bytes": len(html.encode("utf-8")),
    }
    return html, stats


def build_sandbox_html(
    model: CompiledModel,
    tolerance: float = 0.06,
    watch_mode: bool = False,
    version: int = 1,
) -> tuple[str, dict[str, Any]]:
    """Generate the complete self-contained single-file offline HTML 3D sandbox."""
    variant = _build_variant_payload(model, tolerance=tolerance)
    return _render_html_from_variants([variant], watch_mode=watch_mode, version=version)


def build_compare_sandbox_html(
    models: list[CompiledModel],
    labels: list[str] | None = None,
    tolerance: float = 0.06,
    watch_mode: bool = False,
    version: int = 1,
) -> tuple[str, dict[str, Any]]:
    """Generate a single-file offline HTML 3D sandbox containing 2-3 switchable variants."""
    if not models:
        raise ValueError("build_compare_sandbox_html requires at least 1 model")
    default_tags = ["方案 A", "方案 B", "方案 C"]
    variants: list[dict[str, Any]] = []
    for idx, m in enumerate(models):
        lbl = (
            labels[idx]
            if labels and idx < len(labels) and labels[idx]
            else (m.gene.name or (default_tags[idx] if idx < len(default_tags) else f"方案 {idx + 1}"))
        )
        variants.append(_build_variant_payload(m, label=lbl, tolerance=tolerance))
    return _render_html_from_variants(variants, watch_mode=watch_mode, version=version)


def export_sandbox_html(model: CompiledModel, out_path: Path, tolerance: float = 0.06) -> dict[str, Any]:
    """Write the offline 3D sandbox HTML to disk and return summary stats."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    html, stats = build_sandbox_html(model, tolerance=tolerance)
    out_path.write_text(html, encoding="utf-8")
    return {"status": "ok", "out_path": str(out_path), **stats}


def export_compare_sandbox_html(
    models: list[CompiledModel],
    out_path: Path,
    labels: list[str] | None = None,
    tolerance: float = 0.06,
) -> dict[str, Any]:
    """Write a multi-scheme comparison offline 3D sandbox HTML to disk."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    html, stats = build_compare_sandbox_html(models, labels=labels, tolerance=tolerance)
    out_path.write_text(html, encoding="utf-8")
    return {"status": "ok", "out_path": str(out_path), **stats}


def serve_sandbox(model: CompiledModel, port: int = 8765) -> None:
    """Serve the 3D sandbox locally over HTTP (static snapshot)."""
    html, _ = build_sandbox_html(model)
    encoded = html.encode("utf-8")

    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, format: str, *args: Any) -> None:
            return

    socketserver.TCPServer.allow_reuse_address = True
    with socketserver.TCPServer(("127.0.0.1", port), _Handler) as httpd:
        print(f"archforge 3D sandbox running at http://127.0.0.1:{port}/ (Ctrl+C to stop)")
        httpd.serve_forever()


# ---------------------------------------------------------------------------
# Real-time Hot-Reload HTTP + SSE Server (`archforge preview --watch`)
# ---------------------------------------------------------------------------


class _ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def _file_digest(path: Path) -> tuple[int, str]:
    raw = path.read_bytes()
    st = path.stat()
    return st.st_mtime_ns, hashlib.sha256(raw).hexdigest()


def _compile_gene_file(path: Path, label: str | None = None, tolerance: float = 0.06) -> dict[str, Any]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    gene = parse_design_gene(raw)
    model = compile_gene(gene, base_dir=path.parent)
    return _build_variant_payload(model, label=label, tolerance=tolerance)


class SandboxWatchServer:
    """Local HTTP + SSE server watching 1..3 Design Gene JSON files with 250ms debounce."""

    def __init__(
        self,
        gene_paths: list[Path],
        labels: list[str] | None = None,
        port: int = 8765,
        debounce_sec: float = 0.25,
        poll_interval_sec: float = 0.05,
        tolerance: float = 0.06,
        studio_controller: Any | None = None,
    ) -> None:
        if not gene_paths:
            raise ValueError("SandboxWatchServer requires at least one design gene JSON file")
        self.gene_paths = [Path(p).resolve() for p in gene_paths]
        self.labels = labels
        self.debounce_sec = debounce_sec
        self.poll_interval_sec = poll_interval_sec
        self.tolerance = tolerance
        self.studio_controller = studio_controller

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._subscribers: list[queue.Queue[tuple[str, dict[str, Any]]]] = []

        self.version = 1
        self.last_error: str | None = None
        self.variants: list[dict[str, Any]] = []
        self._file_states: list[tuple[int, str]] = []

        for idx, gp in enumerate(self.gene_paths):
            lbl = self._label_for(idx)
            self.variants.append(_compile_gene_file(gp, label=lbl, tolerance=self.tolerance))
            self._file_states.append(_file_digest(gp))

        self._httpd = _ThreadingHTTPServer(("127.0.0.1", port), self._make_handler())
        self.port = int(self._httpd.server_address[1])
        self._watcher_thread = threading.Thread(target=self._watch_loop, daemon=True)
        self._server_thread: threading.Thread | None = None

    def _label_for(self, idx: int) -> str | None:
        if self.labels and idx < len(self.labels):
            return self.labels[idx]
        return None

    def _broadcast(self, event_name: str, payload: dict[str, Any]) -> None:
        with self._lock:
            subs = list(self._subscribers)
        for q in subs:
            try:
                q.put_nowait((event_name, payload))
            except queue.Full:
                pass

    def refresh_now(self, idx: int = 0) -> int:
        """Immediately recompile and broadcast a modified gene file (avoids watcher debounce lag)."""
        gp = self.gene_paths[idx]
        variant = _compile_gene_file(gp, label=self._label_for(idx), tolerance=self.tolerance)
        digest = _file_digest(gp)
        with self._lock:
            self._file_states[idx] = digest
            self.variants[idx] = variant
            self.version += 1
            self.last_error = None
            ver = self.version
            variants_snapshot = list(self.variants)
        self._broadcast(
            "model_update",
            {
                "version": ver,
                "updated_index": idx,
                "variants": variants_snapshot,
            },
        )
        return ver

    def _watch_loop(self) -> None:
        pending_indices: set[int] = set()
        last_change_ts = 0.0

        while not self._stop_event.is_set():
            now = time.monotonic()
            for idx, gp in enumerate(self.gene_paths):
                try:
                    digest = _file_digest(gp)
                except OSError:
                    continue
                if digest != self._file_states[idx]:
                    self._file_states[idx] = digest
                    pending_indices.add(idx)
                    last_change_ts = now

            if pending_indices and (now - last_change_ts) >= self.debounce_sec:
                to_compile = sorted(pending_indices)
                pending_indices.clear()
                for idx in to_compile:
                    gp = self.gene_paths[idx]
                    try:
                        variant = _compile_gene_file(
                            gp, label=self._label_for(idx), tolerance=self.tolerance
                        )
                        with self._lock:
                            self.variants[idx] = variant
                            self.version += 1
                            self.last_error = None
                            ver = self.version
                            variants_snapshot = list(self.variants)
                        self._broadcast(
                            "model_update",
                            {
                                "version": ver,
                                "updated_index": idx,
                                "variants": variants_snapshot,
                            },
                        )
                    except Exception as exc:
                        err_msg = f"{type(exc).__name__}: {exc}"
                        with self._lock:
                            self.last_error = err_msg
                            ver = self.version
                        self._broadcast(
                            "compile_error",
                            {
                                "version": ver,
                                "failed_index": idx,
                                "file": gp.name,
                                "error": err_msg,
                            },
                        )

            self._stop_event.wait(self.poll_interval_sec)

    def _make_handler(self) -> type[http.server.BaseHTTPRequestHandler]:
        watch_srv = self

        class _WatchHandler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def _send_json(self, code: int, payload: dict[str, Any]) -> None:
                encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

            def _read_json_body(self) -> dict[str, Any]:
                length = int(self.headers.get("Content-Length", "0") or 0)
                if length <= 0:
                    return {}
                raw_bytes = self.rfile.read(min(length, 2_000_000))
                parsed = json.loads(raw_bytes.decode("utf-8"))
                return parsed if isinstance(parsed, dict) else {}

            def do_GET(self) -> None:
                path = self.path.split("?", 1)[0]
                if path == "/events":
                    self._handle_sse()
                elif path == "/api/state":
                    self._handle_state()
                elif path == "/api/studio/status" and watch_srv.studio_controller is not None:
                    self._send_json(200, watch_srv.studio_controller.status())
                elif path == "/api/studio/selection" and watch_srv.studio_controller is not None:
                    self._send_json(200, watch_srv.studio_controller.get_selection())
                elif path == "/api/studio/inbox" and watch_srv.studio_controller is not None:
                    self._send_json(200, watch_srv.studio_controller.get_pending_edit(include_context=False))
                elif path == "/api/studio/export" and watch_srv.studio_controller is not None:
                    self._handle_studio_export()
                else:
                    self._handle_index()

            def _handle_studio_export(self) -> None:
                from urllib.parse import parse_qs, urlparse

                ctrl = watch_srv.studio_controller
                assert ctrl is not None
                qs = parse_qs(urlparse(self.path).query)
                fmt = (qs.get("format") or ["html"])[0]
                try:
                    data, content_type, filename = ctrl.export_bytes(fmt)
                except ValueError as exc:
                    self._send_json(400, {"status": "error", "error": str(exc)})
                    return
                except Exception as exc:
                    self._send_json(500, {"status": "error", "error": f"{type(exc).__name__}: {exc}"})
                    return
                self.send_response(200)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_POST(self) -> None:
                path = self.path.split("?", 1)[0]
                ctrl = watch_srv.studio_controller
                if ctrl is None:
                    self._send_json(404, {"status": "error", "error": "Studio Mode is not enabled"})
                    return
                try:
                    body = self._read_json_body()
                except Exception as exc:
                    self._send_json(400, {"status": "error", "error": f"Invalid JSON body: {exc}"})
                    return

                try:
                    if path == "/api/studio/selection":
                        sel = body.get("selected_ids") or []
                        res = ctrl.set_selection(sel if isinstance(sel, list) else [])
                        self._send_json(200, {"status": "ok", **res})
                    elif path == "/api/studio/edit":
                        instr = str(body.get("instruction") or "").strip()
                        manual_json = body.get("manual_json")
                        if not instr and manual_json is None:
                            self._send_json(400, {"status": "error", "error": "instruction is required"})
                            return
                        sel = body.get("selected_ids")
                        res = ctrl.edit(
                            instruction=instr or "Apply provided JSON patch",
                            selected_ids=sel if isinstance(sel, list) else None,
                            manual_json=manual_json,
                            status_cb=lambda ev: watch_srv._broadcast("studio_status", ev),
                        )
                        if res.get("committed"):
                            res["version"] = watch_srv.refresh_now(0)
                        self._send_json(200, res)
                    elif path == "/api/studio/undo":
                        res = ctrl.undo()
                        if res.get("status") == "undone":
                            res["version"] = watch_srv.refresh_now(0)
                        self._send_json(200, res)
                    elif path == "/api/studio/clear":
                        res = ctrl.clear_model()
                        if res.get("status") == "cleared":
                            res["version"] = watch_srv.refresh_now(0)
                            watch_srv._broadcast("studio_status", {"stage": "idle", "message": "Canvas cleared (Undo to restore)", "attempt": 0})
                        self._send_json(200, res)
                    elif path == "/api/studio/config":
                        try:
                            res = ctrl.configure_backend(
                                provider=str(body.get("provider") or ""),
                                api_key=body.get("api_key"),
                                base_url=body.get("base_url"),
                                model=body.get("model"),
                                cli_name=body.get("cli_name"),
                            )
                        except ValueError as exc:
                            self._send_json(400, {"status": "error", "error": str(exc)})
                            return
                        watch_srv._broadcast("studio_status", {"stage": res.get("stage", "idle"), "message": res.get("message", "Ready"), "attempt": 0})
                        self._send_json(200, res)
                    elif path == "/api/studio/inbox":
                        instr = str(body.get("instruction") or "").strip()
                        if not instr:
                            self._send_json(400, {"status": "error", "error": "instruction is required"})
                            return
                        sel = body.get("selected_ids")
                        res = ctrl.queue_pending_edit(
                            instruction=instr,
                            selected_ids=sel if isinstance(sel, list) else None,
                        )
                        watch_srv._broadcast("studio_status", {"stage": "queued", "message": "Queued for MCP Agent", "attempt": 0})
                        self._send_json(200, res)
                    elif path == "/api/studio/inbox/clear":
                        res = ctrl.clear_pending_edit()
                        watch_srv._broadcast("studio_status", {"stage": "idle", "message": "Ready", "attempt": 0})
                        self._send_json(200, res)
                    else:
                        self._send_json(404, {"status": "error", "error": f"Unknown endpoint: {path}"})
                except Exception as exc:
                    self._send_json(500, {"status": "error", "error": f"{type(exc).__name__}: {exc}"})

            def _handle_index(self) -> None:
                with watch_srv._lock:
                    variants_snapshot = list(watch_srv.variants)
                    ver = watch_srv.version
                html, _ = _render_html_from_variants(
                    variants_snapshot,
                    watch_mode=True,
                    version=ver,
                    studio_mode=(watch_srv.studio_controller is not None),
                )
                encoded = html.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

            def _handle_state(self) -> None:
                with watch_srv._lock:
                    payload = {
                        "version": watch_srv.version,
                        "last_error": watch_srv.last_error,
                        "variants": list(watch_srv.variants),
                    }
                encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

            def _handle_sse(self) -> None:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "keep-alive")
                self.end_headers()

                q: queue.Queue[tuple[str, dict[str, Any]]] = queue.Queue(maxsize=32)
                with watch_srv._lock:
                    watch_srv._subscribers.append(q)
                    init_ver = watch_srv.version
                    init_err = watch_srv.last_error

                try:
                    init_msg = (
                        f"event: connected\n"
                        f"data: {json.dumps({'version': init_ver, 'last_error': init_err}, ensure_ascii=False)}\n\n"
                    )
                    self.wfile.write(init_msg.encode("utf-8"))
                    self.wfile.flush()

                    while not watch_srv._stop_event.is_set():
                        try:
                            ev_name, data = q.get(timeout=0.5)
                        except queue.Empty:
                            continue
                        chunk = (
                            f"event: {ev_name}\n"
                            f"data: {json.dumps(data, ensure_ascii=False, separators=(',', ':'))}\n\n"
                        )
                        self.wfile.write(chunk.encode("utf-8"))
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
                finally:
                    with watch_srv._lock:
                        if q in watch_srv._subscribers:
                            watch_srv._subscribers.remove(q)

            def log_message(self, format: str, *args: Any) -> None:
                return

        return _WatchHandler

    def start_background(self) -> None:
        """Start watcher and HTTP server in background threads (for programmatic/test use)."""
        self._watcher_thread.start()
        self._server_thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._server_thread.start()

    def serve_forever(self) -> None:
        """Start watcher and block serving HTTP + SSE until interrupted."""
        self._watcher_thread.start()
        watched = ", ".join(str(p) for p in self.gene_paths)
        print(
            f"archforge live sandbox running at http://127.0.0.1:{self.port}/ "
            f"(watching: {watched}; Ctrl+C to stop)"
        )
        try:
            self._httpd.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            self.shutdown()

    def shutdown(self) -> None:
        self._stop_event.set()
        self._httpd.shutdown()
        self._httpd.server_close()
        if self._watcher_thread.is_alive():
            self._watcher_thread.join(timeout=2.0)
        if self._server_thread and self._server_thread.is_alive():
            self._server_thread.join(timeout=2.0)


def serve_sandbox_watch(
    gene_paths: list[Path],
    labels: list[str] | None = None,
    port: int = 8765,
    debounce_sec: float = 0.25,
    tolerance: float = 0.06,
) -> None:
    """CLI entrypoint for `archforge preview --watch`."""
    srv = SandboxWatchServer(
        gene_paths=gene_paths,
        labels=labels,
        port=port,
        debounce_sec=debounce_sec,
        tolerance=tolerance,
    )
    srv.serve_forever()


def serve_studio(
    gene_file: Path,
    controller: Any,
    port: int = 8765,
    debounce_sec: float = 0.25,
    tolerance: float = 0.06,
) -> None:
    """CLI entrypoint for `archforge studio`."""
    srv = SandboxWatchServer(
        gene_paths=[gene_file],
        port=port,
        debounce_sec=debounce_sec,
        tolerance=tolerance,
        studio_controller=controller,
    )
    srv.serve_forever()


_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>__TITLE__ — archforge 3D 建筑沙盘</title>
<style>
  :root {
    --bg: #14171c;
    --panel: rgba(20, 23, 29, 0.86);
    --border: rgba(255, 255, 255, 0.12);
    --text: #eef1f5;
    --muted: #98a2b3;
    --accent: #e09f52;
    --accent-soft: rgba(224, 159, 82, 0.20);
    --ok: #34d399;
    --err: #f87171;
  }
  *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
  html, body {
    width: 100%; height: 100%; overflow: hidden;
    background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "PingFang SC", "Microsoft YaHei", sans-serif;
    font-size: 12px;
  }
  #viewport { position: fixed; inset: 0; }

  /* Minimalist Top Control Bar */
  .topbar {
    position: fixed; top: 10px; left: 50%; transform: translateX(-50%);
    display: flex; align-items: center; gap: 10px; flex-wrap: nowrap;
    background: var(--panel); backdrop-filter: blur(12px);
    border: 1px solid var(--border); border-radius: 12px;
    padding: 6px 12px; z-index: 25; box-shadow: 0 10px 30px rgba(0,0,0,0.35);
    max-width: calc(100vw - 24px); overflow-x: auto; scrollbar-width: thin;
  }
  .brand { font-weight: 700; letter-spacing: 0.4px; color: var(--accent); white-space: nowrap; flex-shrink: 0; }
  .sep { width: 1px; height: 16px; background: var(--border); flex-shrink: 0; }
  .ctrl { display: flex; align-items: center; gap: 5px; white-space: nowrap; flex-shrink: 0; }
  .ctrl label { color: var(--muted); font-size: 11px; }
  .ctrl input[type="range"] { width: 84px; accent-color: var(--accent); cursor: pointer; }
  .val { font-variant-numeric: tabular-nums; min-width: 36px; text-align: right; color: var(--text); font-weight: 600; flex-shrink: 0; }

  .btn {
    background: rgba(255,255,255,0.06); color: var(--text); border: 1px solid var(--border);
    border-radius: 7px; padding: 4px 9px; font-size: 11px; cursor: pointer;
    transition: background 0.15s, border-color 0.15s; white-space: nowrap; flex-shrink: 0;
  }
  .btn:hover { background: rgba(255,255,255,0.13); border-color: rgba(255,255,255,0.25); }
  .btn.active { background: var(--accent-soft); border-color: var(--accent); color: #ffdca8; }
  .btn-icon { padding: 2px 7px; font-size: 12px; line-height: 1.3; }

  /* Variant Switcher Tabs */
  #variant-tabs { display: none; align-items: center; gap: 4px; flex-shrink: 0; }
  #variant-tabs.visible { display: flex; }
  .vtab {
    background: rgba(255,255,255,0.05); color: var(--muted); border: 1px solid var(--border);
    border-radius: 7px; padding: 4px 9px; font-size: 11px; font-weight: 600; cursor: pointer;
    transition: all 0.14s; white-space: nowrap; flex-shrink: 0;
  }
  .vtab:hover { color: var(--text); background: rgba(255,255,255,0.11); }
  .vtab.active { background: var(--accent-soft); border-color: var(--accent); color: #ffdca8; }
  .vtab .kbd {
    display: inline-block; font-size: 9px; opacity: 0.7; margin-right: 4px;
    padding: 0 3px; border-radius: 3px; border: 1px solid rgba(255,255,255,0.22);
  }

  /* Live SSE Badge */
  #live-badge {
    display: none; align-items: center; gap: 5px; font-size: 10px; font-weight: 600;
    color: var(--ok); padding: 2px 7px; border-radius: 999px;
    background: rgba(52, 211, 153, 0.12); border: 1px solid rgba(52, 211, 153, 0.35);
    white-space: nowrap; flex-shrink: 0;
  }
  #live-badge.visible { display: inline-flex; }
  #live-badge.error { color: var(--err); background: rgba(248, 113, 113, 0.14); border-color: rgba(248, 113, 113, 0.4); }
  .dot { width: 6px; height: 6px; border-radius: 50%; background: currentColor; }

  /* Translucent Top-Right Compare Delta Capsule */
  #compare-capsule {
    position: fixed; top: 58px; right: 12px; z-index: 20;
    display: none; align-items: center; gap: 10px;
    background: rgba(20, 23, 29, 0.72); backdrop-filter: blur(10px);
    border: 1px solid var(--border); border-radius: 999px;
    padding: 6px 13px; box-shadow: 0 8px 24px rgba(0,0,0,0.28);
    font-size: 11px; font-variant-numeric: tabular-nums;
  }
  #compare-capsule.visible { display: flex; }
  .cap-item { display: flex; align-items: center; gap: 4px; white-space: nowrap; }
  .cap-k { color: var(--muted); font-size: 10px; }
  .cap-v { font-weight: 700; color: var(--text); }
  .cap-v.pos { color: #34d399; }
  .cap-v.neg { color: #fb923c; }

  /* Non-Intrusive Toast Notification */
  #toast {
    position: fixed; bottom: 60px; left: 50%; transform: translateX(-50%) translateY(12px);
    z-index: 40; max-width: min(560px, calc(100vw - 32px));
    padding: 9px 14px; border-radius: 10px; font-size: 12px; line-height: 1.45;
    background: rgba(24, 28, 36, 0.94); backdrop-filter: blur(12px);
    border: 1px solid var(--border); box-shadow: 0 12px 32px rgba(0,0,0,0.45);
    opacity: 0; pointer-events: none; transition: opacity 0.2s ease, transform 0.2s ease;
    display: flex; align-items: center; gap: 10px;
  }
  #toast.show { opacity: 1; transform: translateX(-50%) translateY(0); pointer-events: auto; }
  #toast.error { border-color: rgba(248, 113, 113, 0.65); background: rgba(58, 18, 22, 0.94); color: #fecaca; }
  #toast.ok { border-color: rgba(52, 211, 153, 0.55); background: rgba(16, 46, 38, 0.92); color: #a7f3d0; }
  #toast-close {
    background: transparent; border: none; color: inherit; opacity: 0.75;
    cursor: pointer; font-size: 14px; padding: 0 2px; flex-shrink: 0;
  }

  /* Responsive Side Panels (Collapsed by Default for 90% Viewport Focus) */
  .panel {
    position: fixed; top: 60px; bottom: 58px;
    background: var(--panel); backdrop-filter: blur(12px);
    border: 1px solid var(--border); border-radius: 12px;
    display: flex; flex-direction: column; overflow: hidden; z-index: 18;
    box-shadow: 0 10px 30px rgba(0,0,0,0.35);
    transition: transform 0.22s ease, opacity 0.2s ease;
  }
  #left-panel {
    left: 12px; width: 252px; max-width: min(252px, calc(46vw - 16px));
  }
  #right-panel {
    right: 12px; width: 282px; max-width: min(282px, calc(46vw - 16px));
  }
  #left-panel.collapsed { transform: translateX(calc(-100% - 20px)); opacity: 0; pointer-events: none; }
  #right-panel.collapsed { transform: translateX(calc(100% + 20px)); opacity: 0; pointer-events: none; }

  /* Reopen Edge Tabs (Visible by Default) */
  .panel-reopen {
    position: fixed; top: 64px; z-index: 19;
    background: var(--panel); backdrop-filter: blur(12px);
    border: 1px solid var(--border); color: var(--text);
    padding: 6px 10px; font-size: 11px; font-weight: 600;
    cursor: pointer; box-shadow: 0 6px 20px rgba(0,0,0,0.35);
    display: none; align-items: center; gap: 5px;
    transition: background 0.15s, border-color 0.15s;
  }
  .panel-reopen:hover { background: rgba(40, 46, 58, 0.95); border-color: var(--accent); color: #ffdca8; }
  #reopen-left { left: 12px; border-radius: 9px; }
  #reopen-right { right: 12px; border-radius: 9px; }
  #reopen-right.with-capsule { top: 98px; }
  .panel-reopen.visible { display: flex; }

  .panel-header {
    padding: 9px 10px; border-bottom: 1px solid var(--border);
    font-weight: 600; font-size: 12px;
    display: flex; justify-content: space-between; align-items: center; gap: 6px;
    min-width: 0; flex-shrink: 0;
  }
  .panel-title { min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; flex: 1; }
  .panel-actions { display: flex; align-items: center; gap: 5px; flex-shrink: 0; }
  .panel-body {
    padding: 10px 10px; overflow-y: auto; overflow-x: hidden; flex: 1; min-width: 0;
    scrollbar-width: thin;
  }
  #tree-body { overflow-x: auto; }

  /* Element Tree */
  .tree-group { margin-bottom: 10px; min-width: 0; }
  .tree-level {
    display: flex; align-items: center; justify-content: flex-start; gap: 6px;
    padding: 4px 7px; border-radius: 6px; background: rgba(255,255,255,0.05);
    font-weight: 600; margin-bottom: 4px; cursor: pointer; min-width: 0;
  }
  .tree-level input[type="checkbox"] { flex-shrink: 0; cursor: pointer; }
  .tree-level span { min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .tree-item {
    display: flex; align-items: center; gap: 6px; padding: 3px 6px 3px 10px;
    border-radius: 5px; cursor: pointer; color: #d0d5dd; min-width: 0; width: 100%;
  }
  .tree-item:hover { background: rgba(255,255,255,0.07); }
  .tree-item.selected { background: var(--accent-soft); color: #ffdca8; }
  .tree-item input[type="checkbox"] { flex-shrink: 0; cursor: pointer; }
  .swatch { width: 9px; height: 9px; border-radius: 2px; flex-shrink: 0; border: 1px solid rgba(255,255,255,0.25); }
  .tree-label { min-width: 0; flex: 1; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }

  /* Metrics & Clipping */
  .metric-grid {
    display: grid; grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 6px; margin-bottom: 10px; width: 100%;
  }
  .metric-card {
    background: rgba(255,255,255,0.04); border: 1px solid var(--border);
    border-radius: 8px; padding: 7px 8px; min-width: 0; overflow: hidden;
  }
  .metric-card .k { font-size: 10px; color: var(--muted); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .metric-card .v {
    font-size: 13px; font-weight: 700; margin-top: 2px; color: var(--text);
    font-variant-numeric: tabular-nums; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
  }
  .section-title {
    font-size: 11px; color: var(--accent); font-weight: 600;
    margin: 10px 0 6px; text-transform: uppercase; letter-spacing: 0.4px;
  }
  .kv-row {
    display: flex; justify-content: space-between; align-items: center; gap: 8px;
    padding: 4px 0; border-bottom: 1px dashed rgba(255,255,255,0.08);
    font-size: 11px; width: 100%; min-width: 0;
  }
  .kv-row .k { color: var(--muted); min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .kv-row .kv-val {
    flex-shrink: 0; font-variant-numeric: tabular-nums; text-align: right;
    max-width: 62%; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
  }
  .clip-row {
    display: flex; align-items: center; gap: 6px; margin-bottom: 8px;
    width: 100%; min-width: 0;
  }
  .clip-row label { width: 16px; flex-shrink: 0; font-weight: 700; color: var(--accent); text-align: center; }
  .clip-row input[type="range"] { flex: 1 1 0%; min-width: 0; width: 100%; accent-color: var(--accent); cursor: pointer; }
  .clip-row .val { width: 46px; min-width: 46px; flex-shrink: 0; font-size: 11px; text-align: right; }

  /* Click-to-Inspect AI Context Capsule */
  #pick-capsule {
    position: fixed; bottom: 56px; left: 50%; transform: translateX(-50%) translateY(8px);
    z-index: 30; display: flex; align-items: center; gap: 10px;
    background: rgba(20, 23, 29, 0.90); backdrop-filter: blur(12px);
    border: 1px solid rgba(224, 159, 82, 0.45); border-radius: 999px;
    padding: 6px 12px 6px 14px; box-shadow: 0 10px 28px rgba(0,0,0,0.42);
    opacity: 0; pointer-events: none; transition: opacity 0.16s ease, transform 0.16s ease;
    max-width: calc(100vw - 28px); white-space: nowrap;
  }
  #pick-capsule.visible { opacity: 1; transform: translateX(-50%) translateY(0); pointer-events: auto; }
  .pick-id { font-weight: 700; color: #ffdca8; font-size: 12px; }
  .pick-meta { color: var(--muted); font-size: 11px; font-variant-numeric: tabular-nums; }
  #btn-copy-ai {
    background: var(--accent-soft); border: 1px solid var(--accent); color: #ffdca8;
    border-radius: 999px; padding: 4px 11px; font-size: 11px; font-weight: 600;
    cursor: pointer; transition: all 0.14s;
  }
  #btn-copy-ai:hover { background: rgba(224, 159, 82, 0.34); }
  #btn-copy-ai.copied { background: rgba(52, 211, 153, 0.22); border-color: var(--ok); color: #a7f3d0; }
  #btn-close-pick {
    background: transparent; border: none; color: var(--muted); cursor: pointer;
    font-size: 14px; padding: 0 3px; line-height: 1;
  }
  #btn-close-pick:hover { color: var(--text); }

  /* 1.7m Walkthrough Level Bar */
  #walk-bar {
    position: fixed; bottom: 56px; left: 50%; transform: translateX(-50%);
    z-index: 26; display: none; align-items: center; gap: 6px;
    background: rgba(20, 23, 29, 0.86); backdrop-filter: blur(12px);
    border: 1px solid rgba(52, 211, 153, 0.40); border-radius: 999px;
    padding: 5px 12px; box-shadow: 0 8px 24px rgba(0,0,0,0.35);
    max-width: calc(100vw - 24px); overflow-x: auto; scrollbar-width: thin;
  }
  #walk-bar.visible { display: flex; }
  #walk-bar.shifted { bottom: 100px; }
  .walk-tag { color: var(--ok); font-weight: 700; font-size: 11px; white-space: nowrap; }
  .walk-lv-btn {
    background: rgba(255,255,255,0.06); color: var(--text); border: 1px solid var(--border);
    border-radius: 999px; padding: 3px 9px; font-size: 11px; cursor: pointer; white-space: nowrap;
  }
  .walk-lv-btn:hover { border-color: var(--ok); color: #a7f3d0; }

  /* Bottom Camera Bar */
  .bottombar {
    position: fixed; bottom: 10px; left: 50%; transform: translateX(-50%);
    display: flex; align-items: center; gap: 8px;
    background: var(--panel); backdrop-filter: blur(12px);
    border: 1px solid var(--border); border-radius: 12px;
    padding: 6px 12px; z-index: 25; box-shadow: 0 10px 30px rgba(0,0,0,0.35);
    max-width: calc(100vw - 24px); overflow-x: auto; scrollbar-width: thin;
  }
  .hint { color: var(--muted); font-size: 10px; margin-left: 4px; white-space: nowrap; flex-shrink: 0; }

  @media (max-width: 780px) {
    #left-panel, #right-panel { width: calc(48vw - 16px); max-width: 240px; }
    .hint { display: none; }
  }
</style>
</head>
<body>
<div id="viewport"></div>

<div class="topbar">
  <span class="brand">archforge</span>
  <span id="project-title" style="font-weight:600;white-space:nowrap;flex-shrink:0;"></span>
  <div id="variant-tabs"></div>
  <span id="live-badge"><span class="dot"></span><span id="live-badge-txt">LIVE v1</span></span>
  <div class="sep"></div>
  <div class="ctrl">
    <label>太阳</label>
    <input id="sun-time" type="range" min="6" max="19" step="0.1" value="10.2" />
    <span id="sun-time-val" class="val">10:12</span>
  </div>
  <div class="ctrl">
    <label>方位</label>
    <input id="sun-az" type="range" min="-180" max="180" step="1" value="35" />
    <span id="sun-az-val" class="val">35°</span>
  </div>
  <div class="sep"></div>
  <button id="btn-clay" class="btn">白模</button>
  <button id="btn-edges" class="btn active">边线</button>
  <button id="btn-grid" class="btn active">底板</button>
  <div class="sep"></div>
  <button id="btn-walk" class="btn" title="快捷键 V 切换轨道 / 1.7m 第一人称漫游">轨道 / 漫游</button>
</div>

<div id="compare-capsule"></div>

<button id="reopen-left" class="panel-reopen visible" title="展开楼层与构件树">» 构件树</button>
<button id="reopen-right" class="panel-reopen visible" title="展开建筑指标与剖切">指标 &amp; 剖切 «</button>

<div id="left-panel" class="panel collapsed">
  <div class="panel-header">
    <span class="panel-title">楼层与构件树</span>
    <div class="panel-actions">
      <button id="btn-show-all" class="btn" style="padding:2px 7px;">全显</button>
      <button id="btn-collapse-left" class="btn btn-icon" title="折叠左侧边栏">«</button>
    </div>
  </div>
  <div id="tree-body" class="panel-body"></div>
</div>

<div id="right-panel" class="panel collapsed">
  <div class="panel-header">
    <span class="panel-title">建筑指标 &amp; 三向剖切</span>
    <div class="panel-actions">
      <button id="btn-reset-clip" class="btn" style="padding:2px 7px;">重置</button>
      <button id="btn-collapse-right" class="btn btn-icon" title="折叠右侧边栏">»</button>
    </div>
  </div>
  <div class="panel-body">
    <div id="metrics-grid" class="metric-grid"></div>
    <div class="section-title">各层净面积 (m²)</div>
    <div id="level-areas"></div>

    <div class="section-title">X / Y / Z 实时剖切刀</div>
    <div class="clip-row"><label>Z</label><input id="clip-z" type="range" step="0.1" /><span id="clip-z-val" class="val">OFF</span></div>
    <div class="clip-row"><label>X</label><input id="clip-x" type="range" step="0.1" /><span id="clip-x-val" class="val">OFF</span></div>
    <div class="clip-row"><label>Y</label><input id="clip-y" type="range" step="0.1" /><span id="clip-y-val" class="val">OFF</span></div>

    <div class="section-title">点选构件参数</div>
    <div id="inspector-box" style="color:var(--muted);font-size:11px;">点击 3D 模型中任意构件查看参数</div>
  </div>
</div>

<div id="toast"><span id="toast-msg"></span><button id="toast-close" title="关闭">×</button></div>

<div id="walk-bar"><span class="walk-tag">1.7m 漫游</span><div id="walk-levels" style="display:flex;gap:5px;flex-shrink:0;"></div><span class="hint">WASD 移动 · Shift 加速 · Q/E 升降 · 拖拽/点击环顾 · V 退出</span></div>

<div id="pick-capsule"><span id="pick-id" class="pick-id"></span><span id="pick-meta" class="pick-meta"></span><button id="btn-copy-ai" type="button">复制给 AI</button><button id="btn-close-pick" type="button" title="关闭 (Esc)">×</button></div>

<div id="bottombar" class="bottombar">
  <span style="color:var(--muted);font-size:11px;font-weight:600;white-space:nowrap;flex-shrink:0;">镜头:</span>
  <div id="preset-btns" style="display:flex;gap:6px;flex-shrink:0;"></div>
  <span class="hint">左键旋转 · 右键平移 · 滚轮缩放</span>
</div>

<script>__THREE_JS__</script>
<script>__ORBIT_JS__</script>
<script>
const SCENE_DATA = __SCENE_DATA__;
let variants = Array.isArray(SCENE_DATA.variants) && SCENE_DATA.variants.length > 0
  ? SCENE_DATA.variants
  : [{
      label: SCENE_DATA.name,
      name: SCENE_DATA.name,
      description: SCENE_DATA.description,
      levels: SCENE_DATA.levels,
      metrics: SCENE_DATA.metrics,
      camera_presets: SCENE_DATA.camera_presets,
      meshes: SCENE_DATA.meshes
    }];
let activeVariantIdx = 0;

// Sidebar Collapse / Expand Controls (both collapsed by default)
const leftPanel = document.getElementById("left-panel");
const rightPanel = document.getElementById("right-panel");
const reopenLeft = document.getElementById("reopen-left");
const reopenRight = document.getElementById("reopen-right");

function setPanelCollapsed(side, collapsed) {
  if (side === "left") {
    leftPanel.classList.toggle("collapsed", collapsed);
    reopenLeft.classList.toggle("visible", collapsed);
  } else {
    rightPanel.classList.toggle("collapsed", collapsed);
    reopenRight.classList.toggle("visible", collapsed);
  }
}
document.getElementById("btn-collapse-left").addEventListener("click", () => setPanelCollapsed("left", true));
reopenLeft.addEventListener("click", () => setPanelCollapsed("left", false));
document.getElementById("btn-collapse-right").addEventListener("click", () => setPanelCollapsed("right", true));
reopenRight.addEventListener("click", () => setPanelCollapsed("right", false));

// Toast Helper
const toastEl = document.getElementById("toast");
const toastMsg = document.getElementById("toast-msg");
let toastTimer = null;
function showToast(msg, kind = "ok", persist = false) {
  if (toastTimer) { clearTimeout(toastTimer); toastTimer = null; }
  toastEl.className = "show " + kind;
  toastMsg.textContent = msg;
  if (!persist) {
    toastTimer = setTimeout(() => { toastEl.classList.remove("show"); }, 2600);
  }
}
function hideToast() {
  if (toastTimer) { clearTimeout(toastTimer); toastTimer = null; }
  toastEl.classList.remove("show");
}
document.getElementById("toast-close").addEventListener("click", hideToast);

// Renderer
const container = document.getElementById("viewport");
const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: "high-performance" });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.localClippingEnabled = true;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.08;
if ("outputColorSpace" in renderer && THREE.SRGBColorSpace) {
  renderer.outputColorSpace = THREE.SRGBColorSpace;
} else if ("sRGBEncoding" in THREE) {
  renderer.outputEncoding = THREE.sRGBEncoding;
}
container.appendChild(renderer.domElement);

// Scene & Camera (never reset on SSE hot-reload or variant switch)
const scene = new THREE.Scene();
scene.background = new THREE.Color(0xdbe4ee);
scene.fog = new THREE.FogExp2(0xe2e8f0, 0.0032);

const camera = new THREE.PerspectiveCamera(48, window.innerWidth / window.innerHeight, 0.15, 600);
const controls = new THREE.OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.07;
controls.maxPolarAngle = Math.PI * 0.495;

// Union Bounds across all variants for stable ground/shadows/clipping range
function computeUnionBounds(vList) {
  let mn = [Infinity, Infinity, Infinity];
  let mx = [-Infinity, -Infinity, -Infinity];
  vList.forEach((v) => {
    const b = v.metrics && v.metrics.bbox;
    if (!b) return;
    for (let i = 0; i < 3; i++) {
      mn[i] = Math.min(mn[i], b.min[i]);
      mx[i] = Math.max(mx[i], b.max[i]);
    }
  });
  if (!isFinite(mn[0])) { mn = [-10, -10, 0]; mx = [10, 10, 10]; }
  return { min: mn, max: mx };
}

let unionBB = computeUnionBounds(variants);
let bbMin = unionBB.min;
let bbMax = unionBB.max;
let cx = (bbMin[0] + bbMax[0]) * 0.5;
let cyZup = (bbMin[1] + bbMax[1]) * 0.5;
let spanMax = Math.max(bbMax[0] - bbMin[0], bbMax[1] - bbMin[1], bbMax[2] - bbMin[2], 12);

// Clipping planes (Three.js Y-up: X=x, Y=z_arch, Z=-y_arch)
const clipPlaneZ = new THREE.Plane(new THREE.Vector3(0, -1, 0), 1000);
const clipPlaneX = new THREE.Plane(new THREE.Vector3(-1, 0, 0), 1000);
const clipPlaneY = new THREE.Plane(new THREE.Vector3(0, 0, 1), 1000);
const activeClips = [clipPlaneZ, clipPlaneX, clipPlaneY];

// Lighting (Studio Architectural Portfolio Balance: Warm Sun + Cool Sky Bounce)
const hemiLight = new THREE.HemisphereLight(0xeef3fa, 0x8c857c, 0.62);
scene.add(hemiLight);

const sunLight = new THREE.DirectionalLight(0xfff2dc, 1.48);
sunLight.castShadow = true;
sunLight.shadow.mapSize.width = 2048;
sunLight.shadow.mapSize.height = 2048;
sunLight.shadow.bias = -0.0004;
sunLight.shadow.normalBias = 0.04;
sunLight.target.position.set(cx, 0, -cyZup);
scene.add(sunLight);
scene.add(sunLight.target);

// Dynamically fit directional shadow frustum to actual architectural massing (prevents blurry/acne shadows)
let shadowTargetX = cx;
let shadowTargetZ = -cyZup;
let shadowSpan = spanMax;
function updateShadowFrustum(variant) {
  const meshes = (variant && variant.meshes) || [];
  const archMeshes = meshes.filter((m) => m.category !== "site");
  const src = archMeshes.length > 0 ? archMeshes : meshes;
  let mn = [Infinity, Infinity, Infinity];
  let mx = [-Infinity, -Infinity, -Infinity];
  src.forEach((m) => {
    if (!m.bbox) return;
    for (let i = 0; i < 3; i++) {
      mn[i] = Math.min(mn[i], m.bbox.min[i]);
      mx[i] = Math.max(mx[i], m.bbox.max[i]);
    }
  });
  if (!isFinite(mn[0])) { mn = bbMin; mx = bbMax; }
  shadowTargetX = (mn[0] + mx[0]) * 0.5;
  const archCyZup = (mn[1] + mx[1]) * 0.5;
  const archCzZup = (mn[2] + mx[2]) * 0.5;
  shadowTargetZ = -archCyZup;
  const dx = mx[0] - mn[0], dy = mx[1] - mn[1], dz = mx[2] - mn[2];
  shadowSpan = Math.max(dx, dy, dz, 10);
  const shadowR = Math.max(shadowSpan * 0.78, 8.0);
  sunLight.shadow.camera.left = -shadowR;
  sunLight.shadow.camera.right = shadowR;
  sunLight.shadow.camera.top = shadowR;
  sunLight.shadow.camera.bottom = -shadowR;
  sunLight.shadow.camera.near = 1.0;
  sunLight.shadow.camera.far = shadowSpan * 5.0;
  sunLight.shadow.camera.updateProjectionMatrix();
  sunLight.target.position.set(shadowTargetX, Math.max(0, archCzZup * 0.35), shadowTargetZ);
  sunLight.target.updateMatrixWorld();
}
updateShadowFrustum(variants[0]);

const fillLight = new THREE.DirectionalLight(0xd6e2f0, 0.26);
fillLight.position.set(cx - spanMax, spanMax * 0.85, -cyZup + spanMax);
scene.add(fillLight);

// Architectural Plinth & Ground Grid
const baseGroup = new THREE.Group();
const groundGeo = new THREE.PlaneGeometry(spanMax * 5, spanMax * 5);
const groundMat = new THREE.MeshStandardMaterial({ color: 0xe6e2da, roughness: 0.94, metalness: 0.0 });
const ground = new THREE.Mesh(groundGeo, groundMat);
ground.rotation.x = -Math.PI / 2;
ground.position.set(cx, bbMin[2] - 0.03, -cyZup);
ground.receiveShadow = true;
baseGroup.add(ground);

const gridHelper = new THREE.GridHelper(Math.ceil(spanMax * 2.4), Math.ceil(spanMax * 2.4 / 2), 0xb7b0a2, 0xd4cfc5);
gridHelper.position.set(cx, bbMin[2] - 0.02, -cyZup);
baseGroup.add(gridHelper);
scene.add(baseGroup);

// Shared State (Preserved 100% Across Hot-Reload & Scheme Switch)
const modelGroup = new THREE.Group();
scene.add(modelGroup);

let meshRecords = [];
const hiddenIds = new Set();
let isClay = false;
let showEdges = true;
let showGrid = true;
let selectedRec = null;

const clayMatOpaque = new THREE.MeshStandardMaterial({
  color: 0xf2efe9, roughness: 0.86, metalness: 0.02, side: THREE.DoubleSide, clippingPlanes: activeClips
});
const clayMatGlass = new THREE.MeshPhysicalMaterial({
  color: 0xdcebf2, roughness: 0.15, metalness: 0.05, transparent: true, opacity: 0.28, side: THREE.DoubleSide, clippingPlanes: activeClips
});
const clayMatSite = new THREE.MeshStandardMaterial({
  color: 0xddd6c9, roughness: 0.92, metalness: 0.01, side: THREE.DoubleSide, clippingPlanes: activeClips
});
const clayMatWater = new THREE.MeshPhysicalMaterial({
  color: 0xc2d8e0, roughness: 0.18, metalness: 0.05, transparent: true, opacity: 0.42, depthWrite: false, side: THREE.DoubleSide, clippingPlanes: activeClips
});
function getClayMat(rec) {
  if (rec.data && rec.data.material === "water") return clayMatWater;
  if (rec.data && (rec.data.category === "site" || rec.data.material === "site_contour")) return clayMatSite;
  return rec.isGlass ? clayMatGlass : clayMatOpaque;
}
const edgeMat = new THREE.LineBasicMaterial({
  color: 0x383d46, transparent: true, opacity: 0.26, clippingPlanes: activeClips
});

// Solar Position Update
function updateSun() {
  const hour = parseFloat(document.getElementById("sun-time").value);
  const azDeg = parseFloat(document.getElementById("sun-az").value);
  const hh = Math.floor(hour);
  const mm = Math.round((hour - hh) * 60);
  document.getElementById("sun-time-val").textContent = `${String(hh).padStart(2, "0")}:${String(mm).padStart(2, "0")}`;
  document.getElementById("sun-az-val").textContent = `${azDeg}°`;

  const dayFrac = (hour - 6) / 13;
  const elevRad = Math.max(0.10, Math.sin(dayFrac * Math.PI) * 1.18);
  const azRad = ((dayFrac - 0.5) * Math.PI * 0.95) + (azDeg * Math.PI / 180);
  const dist = Math.max(shadowSpan * 2.1, 24);

  const sx = shadowTargetX + dist * Math.cos(elevRad) * Math.sin(azRad);
  const sy = dist * Math.sin(elevRad);
  const sz = shadowTargetZ + dist * Math.cos(elevRad) * Math.cos(azRad);
  sunLight.position.set(sx, sy, sz);

  const warm = Math.max(0, 1 - elevRad / 0.75);
  sunLight.color.setRGB(1.0, 0.96 - warm * 0.22, 0.88 - warm * 0.42);
  sunLight.intensity = 1.15 + Math.sin(dayFrac * Math.PI) * 0.55;
  const skyColor = new THREE.Color().setRGB(
    0.85 - warm * 0.08,
    0.89 - warm * 0.14,
    0.94 - warm * 0.22
  );
  scene.background = skyColor;
  scene.fog.color = skyColor;
}
document.getElementById("sun-time").addEventListener("input", updateSun);
document.getElementById("sun-az").addEventListener("input", updateSun);
updateSun();

// Clay / Edges / Grid Toggles
document.getElementById("btn-clay").addEventListener("click", (e) => {
  isClay = !isClay;
  e.target.classList.toggle("active", isClay);
  meshRecords.forEach((r) => {
    r.mesh.material = isClay ? getClayMat(r) : r.origMat;
  });
});
document.getElementById("btn-edges").addEventListener("click", (e) => {
  showEdges = !showEdges;
  e.target.classList.toggle("active", showEdges);
  meshRecords.forEach((r) => { r.edges.visible = showEdges && !r.isGlass; });
});
document.getElementById("btn-grid").addEventListener("click", (e) => {
  showGrid = !showGrid;
  e.target.classList.toggle("active", showGrid);
  baseGroup.visible = showGrid;
});

// 3-Axis Clipping Sliders (state preserved on reload/switch)
const clipZ = document.getElementById("clip-z");
const clipX = document.getElementById("clip-x");
const clipY = document.getElementById("clip-y");
const clipState = { zOff: true, xOff: true, yOff: true };

function initClips() {
  clipZ.min = (bbMin[2] - 0.5).toFixed(1); clipZ.max = (bbMax[2] + 1.0).toFixed(1); clipZ.value = clipZ.max;
  clipX.min = (bbMin[0] - 0.5).toFixed(1); clipX.max = (bbMax[0] + 1.0).toFixed(1); clipX.value = clipX.max;
  clipY.min = (bbMin[1] - 0.5).toFixed(1); clipY.max = (bbMax[1] + 1.0).toFixed(1); clipY.value = clipY.max;
  applyClips();
}
function expandClipRangePreservingState() {
  const curZ = parseFloat(clipZ.value);
  const curX = parseFloat(clipX.value);
  const curY = parseFloat(clipY.value);
  const newZMin = Math.min(parseFloat(clipZ.min), bbMin[2] - 0.5);
  const newZMax = Math.max(parseFloat(clipZ.max), bbMax[2] + 1.0);
  const newXMin = Math.min(parseFloat(clipX.min), bbMin[0] - 0.5);
  const newXMax = Math.max(parseFloat(clipX.max), bbMax[0] + 1.0);
  const newYMin = Math.min(parseFloat(clipY.min), bbMin[1] - 0.5);
  const newYMax = Math.max(parseFloat(clipY.max), bbMax[1] + 1.0);
  clipZ.min = newZMin.toFixed(1); clipZ.max = newZMax.toFixed(1);
  clipX.min = newXMin.toFixed(1); clipX.max = newXMax.toFixed(1);
  clipY.min = newYMin.toFixed(1); clipY.max = newYMax.toFixed(1);
  clipZ.value = clipState.zOff ? clipZ.max : String(curZ);
  clipX.value = clipState.xOff ? clipX.max : String(curX);
  clipY.value = clipState.yOff ? clipY.max : String(curY);
  applyClips();
}
function applyClips() {
  const vz = parseFloat(clipZ.value), mz = parseFloat(clipZ.max);
  const vx = parseFloat(clipX.value), mx = parseFloat(clipX.max);
  const vy = parseFloat(clipY.value), my = parseFloat(clipY.max);
  clipState.zOff = vz >= mz - 0.05;
  clipState.xOff = vx >= mx - 0.05;
  clipState.yOff = vy >= my - 0.05;
  clipPlaneZ.constant = clipState.zOff ? 1000 : vz;
  clipPlaneX.constant = clipState.xOff ? 1000 : vx;
  clipPlaneY.normal.set(0, 0, 1);
  clipPlaneY.constant = clipState.yOff ? 1000 : vy;
  document.getElementById("clip-z-val").textContent = clipState.zOff ? "OFF" : `${vz.toFixed(1)}m`;
  document.getElementById("clip-x-val").textContent = clipState.xOff ? "OFF" : `${vx.toFixed(1)}m`;
  document.getElementById("clip-y-val").textContent = clipState.yOff ? "OFF" : `${vy.toFixed(1)}m`;
}
[clipZ, clipX, clipY].forEach((el) => el.addEventListener("input", applyClips));
document.getElementById("btn-reset-clip").addEventListener("click", initClips);
initClips();

// Selection Inspector
function selectRecord(rec) {
  if (selectedRec && selectedRec.row) selectedRec.row.classList.remove("selected");
  selectedRec = rec;
  if (!rec) return;
  if (rec.row) rec.row.classList.add("selected");
  const d = rec.data;
  const metaRows = Object.entries(d.meta || {})
    .map(([k, v]) => `<div class="kv-row"><span class="k" title="${k}">${k}</span><span class="kv-val" title="${v}">${v}</span></div>`).join("");
  document.getElementById("inspector-box").innerHTML = `
    <div class="kv-row"><span class="k">ID</span><span class="kv-val" style="color:var(--accent);font-weight:600;" title="${d.id}">${d.id}</span></div>
    <div class="kv-row"><span class="k">类型</span><span class="kv-val">${d.kind} / ${d.category}</span></div>
    <div class="kv-row"><span class="k">楼层 / 材质</span><span class="kv-val">${d.level} / ${d.material}</span></div>
    <div class="kv-row"><span class="k">体积</span><span class="kv-val">${d.volume_m3} m³</span></div>
    ${d.area_xy_m2 ? `<div class="kv-row"><span class="k">平面面积</span><span class="kv-val">${d.area_xy_m2} m²</span></div>` : ""}
    ${metaRows}
  `;
}

// Compare Delta Capsule
function fmtDelta(val, unit) {
  const r = Math.round(val * 100) / 100;
  if (Math.abs(r) < 0.01) return { txt: `0 ${unit}`, cls: "" };
  return { txt: `${r > 0 ? "+" : ""}${r.toFixed(1)} ${unit}`, cls: r > 0 ? "pos" : "neg" };
}
function renderCompareCapsule() {
  const cap = document.getElementById("compare-capsule");
  if (variants.length <= 1) {
    cap.classList.remove("visible");
    reopenRight.classList.remove("with-capsule");
    return;
  }
  cap.classList.add("visible");
  reopenRight.classList.add("with-capsule");
  const baseM = variants[0].metrics;
  const curM = variants[activeVariantIdx].metrics;
  if (activeVariantIdx === 0) {
    cap.innerHTML = `
      <span class="cap-item"><span class="cap-k">基准方案</span></span>
      <span class="cap-item"><span class="cap-k">面积</span><span class="cap-v">${curM.gross_floor_area_m2} m²</span></span>
      <span class="cap-item"><span class="cap-k">净高</span><span class="cap-v">${curM.clear_height_m} m</span></span>
      <span class="cap-item"><span class="cap-k">体积</span><span class="cap-v">${curM.total_solid_volume_m3} m³</span></span>
    `;
  } else {
    const dA = fmtDelta(curM.gross_floor_area_m2 - baseM.gross_floor_area_m2, "m²");
    const dH = fmtDelta(curM.clear_height_m - baseM.clear_height_m, "m");
    const dV = fmtDelta(curM.total_solid_volume_m3 - baseM.total_solid_volume_m3, "m³");
    cap.innerHTML = `
      <span class="cap-item"><span class="cap-k">对比基准</span></span>
      <span class="cap-item"><span class="cap-k">Δ面积</span><span class="cap-v ${dA.cls}">${dA.txt}</span></span>
      <span class="cap-item"><span class="cap-k">Δ净高</span><span class="cap-v ${dH.cls}">${dH.txt}</span></span>
      <span class="cap-item"><span class="cap-k">Δ体积</span><span class="cap-v ${dV.cls}">${dV.txt}</span></span>
    `;
  }
}

// Variant Switcher Tabs
function renderVariantTabs() {
  const box = document.getElementById("variant-tabs");
  if (variants.length <= 1) {
    box.classList.remove("visible");
    box.innerHTML = "";
    return;
  }
  box.classList.add("visible");
  box.innerHTML = "";
  variants.forEach((v, idx) => {
    const btn = document.createElement("button");
    btn.className = "vtab" + (idx === activeVariantIdx ? " active" : "");
    btn.innerHTML = `<span class="kbd">${idx + 1}</span>${v.label || ("方案 " + (idx + 1))}`;
    btn.addEventListener("click", () => switchVariant(idx));
    box.appendChild(btn);
  });
}

// In-Place Mesh Group Replacement (Zero State Reset Law)
function renderActiveVariant(preserveState = true) {
  const v = variants[activeVariantIdx];
  document.getElementById("project-title").textContent = variants.length > 1 ? "" : v.name;
  if (v && v.name) document.title = v.name + " — archforge 3D 建筑沙盘";

  // Dispose previous geometries & per-mesh materials cleanly
  meshRecords.forEach((r) => {
    if (r.edges) { r.edges.geometry.dispose(); }
    r.mesh.geometry.dispose();
    if (r.origMat) r.origMat.dispose();
    modelGroup.remove(r.mesh);
  });
  meshRecords = [];
  selectedRec = null;

  // Build new meshes with current clay/edges/clipping/hiddenIds state applied immediately
  v.meshes.forEach((m) => {
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.Float32BufferAttribute(m.positions, 3));
    geo.setIndex(m.indices);
    geo.computeVertexNormals();

    const pal = SCENE_DATA.materials[m.material] || SCENE_DATA.materials.warm_stone;
    const isGlass = m.material === "glass" || pal.opacity < 0.99;

    const origMat = isGlass
      ? new THREE.MeshPhysicalMaterial({
          color: new THREE.Color(pal.color),
          roughness: pal.roughness,
          metalness: pal.metalness,
          transparent: true,
          opacity: pal.opacity,
          depthWrite: false,
          side: THREE.DoubleSide,
          clippingPlanes: activeClips
        })
      : new THREE.MeshStandardMaterial({
          color: new THREE.Color(pal.color),
          roughness: pal.roughness,
          metalness: pal.metalness,
          side: THREE.DoubleSide,
          clippingPlanes: activeClips
        });

    const activeMat = isClay ? getClayMat({ data: m, isGlass }) : origMat;
    const mesh = new THREE.Mesh(geo, activeMat);
    mesh.castShadow = !isGlass;
    mesh.receiveShadow = true;
    const isVisible = hiddenIds.has(m.id) ? false : Boolean(m.visible);
    mesh.visible = isVisible;
    mesh.userData = { recordId: m.id, data: m };

    const edgesGeo = new THREE.EdgesGeometry(geo, 24);
    const edges = new THREE.LineSegments(edgesGeo, edgeMat);
    edges.visible = showEdges && !isGlass;
    mesh.add(edges);

    modelGroup.add(mesh);
    meshRecords.push({ data: m, mesh, edges, origMat, isGlass });
  });

  // Update Metrics Panel
  const m = v.metrics;
  document.getElementById("metrics-grid").innerHTML = `
    <div class="metric-card"><div class="k">总建筑面积</div><div class="v" title="${m.gross_floor_area_m2} m²">${m.gross_floor_area_m2} m²</div></div>
    <div class="metric-card"><div class="k">空间净高</div><div class="v" title="${m.clear_height_m} m">${m.clear_height_m} m</div></div>
    <div class="metric-card"><div class="k">实体总体积</div><div class="v" title="${m.total_solid_volume_m3} m³">${m.total_solid_volume_m3} m³</div></div>
    <div class="metric-card"><div class="k">网格 / 三角面</div><div class="v" title="${m.mesh_count} / ${(m.triangle_count/1000).toFixed(1)}k">${m.mesh_count} / ${(m.triangle_count/1000).toFixed(1)}k</div></div>
  `;
  const laBox = document.getElementById("level-areas");
  const laEntries = Object.entries(m.floor_areas_by_level_m2 || {});
  laBox.innerHTML = laEntries.length
    ? laEntries.map(([lv, a]) => `<div class="kv-row"><span class="k">${lv}</span><span class="kv-val">${a} m²</span></div>`).join("")
    : `<div style="color:var(--muted);font-size:11px;">无楼板面积记录</div>`;

  // Rebuild Element Tree (respecting hiddenIds)
  const treeBody = document.getElementById("tree-body");
  treeBody.innerHTML = "";
  const byLevel = {};
  meshRecords.forEach((r) => {
    const lv = r.data.level || "L1";
    (byLevel[lv] = byLevel[lv] || []).push(r);
  });
  Object.entries(byLevel).forEach(([lv, recs]) => {
    const grp = document.createElement("div");
    grp.className = "tree-group";
    const hdr = document.createElement("div");
    hdr.className = "tree-level";
    const lvChk = document.createElement("input");
    lvChk.type = "checkbox";
    lvChk.checked = recs.every((r) => r.mesh.visible);
    lvChk.addEventListener("change", () => {
      recs.forEach((r) => {
        r.mesh.visible = lvChk.checked;
        if (lvChk.checked) hiddenIds.delete(r.data.id); else hiddenIds.add(r.data.id);
        if (r.chk) r.chk.checked = lvChk.checked;
      });
    });
    const hdrTxt = document.createElement("span");
    hdrTxt.textContent = `${lv} (${recs.length})`;
    hdr.append(lvChk, hdrTxt);
    grp.appendChild(hdr);

    recs.forEach((r) => {
      const row = document.createElement("div");
      row.className = "tree-item";
      const chk = document.createElement("input");
      chk.type = "checkbox"; chk.checked = r.mesh.visible;
      chk.addEventListener("click", (ev) => ev.stopPropagation());
      chk.addEventListener("change", () => {
        r.mesh.visible = chk.checked;
        if (chk.checked) hiddenIds.delete(r.data.id); else hiddenIds.add(r.data.id);
      });
      r.chk = chk;
      r.row = row;

      const pal = SCENE_DATA.materials[r.data.material] || SCENE_DATA.materials.warm_stone;
      const sw = document.createElement("span");
      sw.className = "swatch"; sw.style.background = pal.color;
      const lbl = document.createElement("span");
      lbl.className = "tree-label";
      lbl.textContent = r.data.id;
      lbl.title = r.data.id;
      row.append(chk, sw, lbl);
      row.addEventListener("click", () => selectRecord(r));
      grp.appendChild(row);
    });
    treeBody.appendChild(grp);
  });

  renderVariantTabs();
  renderCompareCapsule();
  updateShadowFrustum(v);
  updateSun();
  if (typeof renderWalkLevels === "function") renderWalkLevels();
  if (preserveState) {
    unionBB = computeUnionBounds(variants);
    bbMin = unionBB.min; bbMax = unionBB.max;
    expandClipRangePreservingState();
  }
}

function switchVariant(idx) {
  if (idx < 0 || idx >= variants.length || idx === activeVariantIdx) return;
  activeVariantIdx = idx;
  renderActiveVariant(true);
}

// Keyboard 1/2/3 Quick Switch
window.addEventListener("keydown", (e) => {
  if (e.target && (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA")) return;
  if (variants.length <= 1) return;
  if (e.key === "1" || e.key === "2" || e.key === "3") {
    const idx = parseInt(e.key, 10) - 1;
    if (idx < variants.length) switchVariant(idx);
  }
});

document.getElementById("btn-show-all").addEventListener("click", () => {
  hiddenIds.clear();
  meshRecords.forEach((r) => { r.mesh.visible = true; if (r.chk) r.chk.checked = true; });
  document.getElementById("tree-body").querySelectorAll('input[type="checkbox"]').forEach((c) => c.checked = true);
});

// Offline-Safe Clipboard Copy Helper (navigator.clipboard + textarea/execCommand fallback)
function copyTextSafe(text) {
  if (navigator.clipboard && window.isSecureContext) {
    return navigator.clipboard.writeText(text).catch(() => fallbackCopyText(text));
  }
  return Promise.resolve(fallbackCopyText(text));
}
function fallbackCopyText(text) {
  const ta = document.createElement("textarea");
  ta.value = text;
  ta.setAttribute("readonly", "");
  ta.style.position = "fixed";
  ta.style.left = "-9999px";
  ta.style.top = "0";
  document.body.appendChild(ta);
  ta.focus();
  ta.select();
  let ok = false;
  try { ok = document.execCommand("copy"); } catch (_) { ok = false; }
  document.body.removeChild(ta);
  return ok;
}

// Click-to-Inspect AI Context Capsule (strictly Z-up architectural coordinates in meters)
const pickCapsule = document.getElementById("pick-capsule");
const pickIdEl = document.getElementById("pick-id");
const pickMetaEl = document.getElementById("pick-meta");
const btnCopyAi = document.getElementById("btn-copy-ai");
const walkBarEl = document.getElementById("walk-bar");
let pickedRec = null;
let copyResetTimer = null;

function formatAiElementRef(d) {
  const c = d.arch_center_zup || [
    (d.bbox.min[0] + d.bbox.max[0]) * 0.5,
    (d.bbox.min[1] + d.bbox.max[1]) * 0.5,
    (d.bbox.min[2] + d.bbox.max[2]) * 0.5
  ];
  const s = d.arch_size_zup || [
    d.bbox.max[0] - d.bbox.min[0],
    d.bbox.max[1] - d.bbox.min[1],
    d.bbox.max[2] - d.bbox.min[2]
  ];
  return `[构件引用] id=${d.id} | type=${d.kind} | level=${d.level} | center=(${c[0].toFixed(2)}, ${c[1].toFixed(2)}, ${c[2].toFixed(2)})m | size=${s[0].toFixed(2)}×${s[1].toFixed(2)}×${s[2].toFixed(2)}m | material=${d.material}`;
}

function showPickCapsule(rec) {
  pickedRec = rec;
  const d = rec.data;
  const s = d.arch_size_zup || [
    d.bbox.max[0] - d.bbox.min[0],
    d.bbox.max[1] - d.bbox.min[1],
    d.bbox.max[2] - d.bbox.min[2]
  ];
  pickIdEl.textContent = d.id;
  pickMetaEl.textContent = `${d.kind} · ${d.level} · ${s[0].toFixed(1)}×${s[1].toFixed(1)}×${s[2].toFixed(1)}m`;
  btnCopyAi.textContent = "复制给 AI";
  btnCopyAi.classList.remove("copied");
  pickCapsule.classList.add("visible");
  walkBarEl.classList.add("shifted");
}

function hidePickCapsule() {
  pickedRec = null;
  pickCapsule.classList.remove("visible");
  walkBarEl.classList.remove("shifted");
}

btnCopyAi.addEventListener("click", (e) => {
  e.stopPropagation();
  if (!pickedRec) return;
  const refText = formatAiElementRef(pickedRec.data);
  copyTextSafe(refText).then(() => {
    btnCopyAi.textContent = "已复制 ✓";
    btnCopyAi.classList.add("copied");
    if (copyResetTimer) clearTimeout(copyResetTimer);
    copyResetTimer = setTimeout(() => {
      btnCopyAi.textContent = "复制给 AI";
      btnCopyAi.classList.remove("copied");
    }, 1600);
  });
});
document.getElementById("btn-close-pick").addEventListener("click", (e) => {
  e.stopPropagation();
  hidePickCapsule();
});

// 1.7m First-Person Walkthrough Mode (State Preserved 100% Across Hot-Reload & Scheme Switch)
let isWalkMode = false;
let walkYaw = 0;
let walkPitch = 0;
let walkDragActive = false;
let walkLastMouse = { x: 0, y: 0 };
const walkKeys = new Set();
const btnWalk = document.getElementById("btn-walk");
const walkLevelsBox = document.getElementById("walk-levels");

function renderWalkLevels() {
  const v = variants[activeVariantIdx];
  const levels = ((v && v.levels) || []).slice().sort((a, b) => a.elevation - b.elevation);
  walkLevelsBox.innerHTML = "";
  const archLevels = levels.filter((lv) => lv.elevation >= -0.5);
  const shown = archLevels.length > 0 ? archLevels : levels;
  shown.forEach((lv) => {
    const b = document.createElement("button");
    b.className = "walk-lv-btn";
    b.textContent = `${lv.id} (${lv.elevation.toFixed(1)}m)`;
    b.title = `传送到 ${lv.name || lv.id} 地面 +1.7m 标高`;
    b.addEventListener("click", (ev) => {
      ev.stopPropagation();
      camera.position.y = lv.elevation + 1.7;
      showToast(`已落脚 ${lv.id}（人眼标高 ${(lv.elevation + 1.7).toFixed(2)}m）`, "ok", false);
    });
    walkLevelsBox.appendChild(b);
  });
}

function syncWalkAnglesFromCamera() {
  const dir = new THREE.Vector3();
  camera.getWorldDirection(dir);
  walkYaw = Math.atan2(-dir.x, -dir.z);
  walkPitch = Math.asin(Math.max(-0.98, Math.min(0.98, dir.y)));
}

function applyWalkCameraRotation() {
  camera.rotation.order = "YXZ";
  camera.rotation.y = walkYaw;
  camera.rotation.x = walkPitch;
  camera.rotation.z = 0;
}

function setWalkMode(enabled) {
  if (enabled === isWalkMode) return;
  isWalkMode = enabled;
  btnWalk.classList.toggle("active", isWalkMode);
  btnWalk.textContent = isWalkMode ? "漫游 1.7m" : "轨道 / 漫游";
  walkBarEl.classList.toggle("visible", isWalkMode);
  camAnim = null;

  if (isWalkMode) {
    controls.enabled = false;
    renderWalkLevels();
    const v = variants[activeVariantIdx];
    const levels = ((v && v.levels) || []).filter((lv) => lv.elevation >= -0.5).sort((a, b) => a.elevation - b.elevation);
    const groundZ = levels.length > 0 ? levels[0].elevation : 0.0;
    const distToCenter = Math.hypot(camera.position.x - shadowTargetX, camera.position.z - shadowTargetZ);
    if (distToCenter > shadowSpan * 0.9 || camera.position.y > groundZ + 9.0) {
      // Smoothly bring viewer to an inviting 1.7m human eye-level entry point
      camera.position.set(shadowTargetX, groundZ + 1.7, shadowTargetZ + Math.min(shadowSpan * 0.36, 9.5));
      camera.lookAt(shadowTargetX, groundZ + 2.4, shadowTargetZ);
    } else {
      camera.position.y = groundZ + 1.7;
    }
    syncWalkAnglesFromCamera();
    applyWalkCameraRotation();
  } else {
    walkKeys.clear();
    walkDragActive = false;
    if (document.pointerLockElement === renderer.domElement && document.exitPointerLock) {
      document.exitPointerLock();
    }
    const fwd = new THREE.Vector3();
    camera.getWorldDirection(fwd);
    controls.target.copy(camera.position).addScaledVector(fwd, Math.max(5.0, shadowSpan * 0.3));
    controls.enabled = true;
    controls.update();
  }
}

btnWalk.addEventListener("click", () => setWalkMode(!isWalkMode));

window.addEventListener("keydown", (e) => {
  if (e.target && (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA")) return;
  if (e.key === "Escape") {
    hidePickCapsule();
    return;
  }
  if (e.key === "v" || e.key === "V") {
    setWalkMode(!isWalkMode);
    return;
  }
  if (isWalkMode) {
    walkKeys.add(e.code);
  }
});
window.addEventListener("keyup", (e) => {
  walkKeys.delete(e.code);
});

// Pointer Lock + Mouse-Drag Fallback for Look-Around in Walkthrough Mode
renderer.domElement.addEventListener("mousemove", (e) => {
  if (!isWalkMode) return;
  const locked = document.pointerLockElement === renderer.domElement;
  if (!locked && !walkDragActive) return;
  const dx = locked ? e.movementX : (e.clientX - walkLastMouse.x);
  const dy = locked ? e.movementY : (e.clientY - walkLastMouse.y);
  walkLastMouse = { x: e.clientX, y: e.clientY };
  const sens = 0.0024;
  walkYaw -= dx * sens;
  walkPitch = Math.max(-Math.PI * 0.44, Math.min(Math.PI * 0.44, walkPitch - dy * sens));
  applyWalkCameraRotation();
});
window.addEventListener("mouseup", () => { walkDragActive = false; });

function updateWalkMovement(dt) {
  if (!isWalkMode || walkKeys.size === 0) return;
  const speed = (walkKeys.has("ShiftLeft") || walkKeys.has("ShiftRight") ? 9.5 : 4.2) * dt;
  const fwd = new THREE.Vector3(-Math.sin(walkYaw), 0, -Math.cos(walkYaw));
  const right = new THREE.Vector3(Math.cos(walkYaw), 0, -Math.sin(walkYaw));
  if (walkKeys.has("KeyW") || walkKeys.has("ArrowUp")) camera.position.addScaledVector(fwd, speed);
  if (walkKeys.has("KeyS") || walkKeys.has("ArrowDown")) camera.position.addScaledVector(fwd, -speed);
  if (walkKeys.has("KeyD") || walkKeys.has("ArrowRight")) camera.position.addScaledVector(right, speed);
  if (walkKeys.has("KeyA") || walkKeys.has("ArrowLeft")) camera.position.addScaledVector(right, -speed);
  if (walkKeys.has("KeyE")) camera.position.y += speed * 0.75;
  if (walkKeys.has("KeyQ")) camera.position.y -= speed * 0.75;
}

// Raycasting (Building Elements Only -> Pops AI Copy Capsule; Empty Space Dismisses)
const raycaster = new THREE.Raycaster();
const pointer = new THREE.Vector2();
let downPos = { x: 0, y: 0 };
renderer.domElement.addEventListener("pointerdown", (e) => {
  downPos = { x: e.clientX, y: e.clientY };
  if (isWalkMode && e.button === 0) {
    walkDragActive = true;
    walkLastMouse = { x: e.clientX, y: e.clientY };
  }
});
renderer.domElement.addEventListener("pointerup", (e) => {
  walkDragActive = false;
  if (Math.hypot(e.clientX - downPos.x, e.clientY - downPos.y) > 5) return;
  if (isWalkMode && document.pointerLockElement !== renderer.domElement && renderer.domElement.requestPointerLock) {
    try { renderer.domElement.requestPointerLock(); } catch (_) {}
  }
  pointer.x = (e.clientX / window.innerWidth) * 2 - 1;
  pointer.y = -(e.clientY / window.innerHeight) * 2 + 1;
  raycaster.setFromCamera(pointer, camera);
  // Exclude site terrain/water from AI element picking
  const pickableMeshes = meshRecords
    .filter((r) => r.mesh.visible && r.data.category !== "site")
    .map((r) => r.mesh);
  const hits = raycaster.intersectObjects(pickableMeshes, false);
  if (hits.length > 0) {
    const rec = meshRecords.find((r) => r.mesh === hits[0].object);
    if (rec) {
      selectRecord(rec);
      const pickEv = new CustomEvent("archforge:pick", { detail: { rec, shiftKey: Boolean(e.shiftKey) }, cancelable: true });
      if (window.dispatchEvent(pickEv)) showPickCapsule(rec);
      return;
    }
  }
  hidePickCapsule();
  window.dispatchEvent(new CustomEvent("archforge:pick", { detail: { rec: null, shiftKey: Boolean(e.shiftKey) }, cancelable: true }));
});

// Camera Presets with Smooth Lerp (initialized once from primary variant)
let camAnim = null;
function goToPreset(p) {
  camAnim = {
    startPos: camera.position.clone(),
    endPos: new THREE.Vector3(...p.pos),
    startTgt: controls.target.clone(),
    endTgt: new THREE.Vector3(...p.target),
    t: 0
  };
}
const presetBox = document.getElementById("preset-btns");
const initPresets = variants[0].camera_presets || [];
initPresets.forEach((p, idx) => {
  const b = document.createElement("button");
  b.className = "btn" + (idx === 0 ? " active" : "");
  b.textContent = p.name;
  b.addEventListener("click", () => {
    presetBox.querySelectorAll(".btn").forEach((x) => x.classList.remove("active"));
    b.classList.add("active");
    if (isWalkMode) setWalkMode(false);
    goToPreset(p);
  });
  presetBox.appendChild(b);
});
if (initPresets.length > 0) {
  const p0 = initPresets[0];
  camera.position.set(...p0.pos);
  controls.target.set(...p0.target);
  controls.update();
}

// Initial Render
renderActiveVariant(false);

// Live SSE Hot-Reload Client (`archforge preview --watch` / `archforge studio`)
let liveEventSource = null;
if (SCENE_DATA.watch_mode) {
  const badge = document.getElementById("live-badge");
  const badgeTxt = document.getElementById("live-badge-txt");
  badge.classList.add("visible");
  badgeTxt.textContent = `LIVE v${SCENE_DATA.version || 1}`;

  const es = new EventSource("/events");
  liveEventSource = es;
  window.__archforge_sse = es;
  es.addEventListener("connected", (ev) => {
    try {
      const d = JSON.parse(ev.data);
      badge.classList.remove("error");
      badgeTxt.textContent = `LIVE v${d.version}`;
    } catch (_) {}
  });
  es.addEventListener("model_update", (ev) => {
    try {
      const d = JSON.parse(ev.data);
      const prevCount = (variants[activeVariantIdx] && variants[activeVariantIdx].meshes || []).length;
      variants = d.variants;
      if (activeVariantIdx >= variants.length) activeVariantIdx = 0;
      renderActiveVariant(true);
      badge.classList.remove("error");
      badgeTxt.textContent = `LIVE v${d.version}`;
      showToast(`模型已热更新 (v${d.version})`, "ok", false);
      window.dispatchEvent(new CustomEvent("archforge:model_update", { detail: { ...d, prevMeshCount: prevCount } }));
    } catch (err) {
      showToast("前端更新解析失败: " + err.message, "error", true);
    }
  });
  es.addEventListener("compile_error", (ev) => {
    try {
      const d = JSON.parse(ev.data);
      badge.classList.add("error");
      showToast(`编译/校验失败（保留上一版模型）：${d.error}`, "error", true);
    } catch (_) {}
  });
  es.onerror = () => {
    badge.classList.add("error");
    badgeTxt.textContent = "RECONNECTING...";
  };
}

// Programmatic Headless Snapshot Hook (`archforge snapshot`)
window.__archforge_view_ready = false;
window.__archforge_render_view = function(opts) {
  opts = opts || {};
  camAnim = null;
  if (isWalkMode) setWalkMode(false);
  if (typeof opts.clayMode === "boolean") {
    isClay = opts.clayMode;
    const btnClay = document.getElementById("btn-clay");
    if (btnClay) btnClay.classList.toggle("active", isClay);
    meshRecords.forEach((r) => {
      r.mesh.material = isClay ? getClayMat(r) : r.origMat;
    });
  }
  if (typeof opts.cutZ === "number" && isFinite(opts.cutZ)) {
    clipState.zOff = false;
    clipPlaneZ.constant = opts.cutZ;
  } else if (opts.cutZ === null || opts.cutZ === undefined) {
    clipState.zOff = true;
    clipPlaneZ.constant = 1000;
  }
  clipState.xOff = true; clipPlaneX.constant = 1000;
  clipState.yOff = true; clipPlaneY.constant = 1000;

  if (typeof opts.fov === "number" && opts.fov > 5 && opts.fov < 140) {
    camera.fov = opts.fov;
    camera.updateProjectionMatrix();
  }
  if (Array.isArray(opts.eye) && opts.eye.length === 3) {
    // Convert archforge Z-up [x,y,z] -> Three.js Y-up [x,z,-y]
    camera.position.set(Number(opts.eye[0]), Number(opts.eye[2]), -Number(opts.eye[1]));
  }
  if (Array.isArray(opts.target) && opts.target.length === 3) {
    controls.target.set(Number(opts.target[0]), Number(opts.target[2]), -Number(opts.target[1]));
  }
  camera.lookAt(controls.target);
  controls.update();

  if (opts.hideUI !== false) {
    document.querySelectorAll(
      ".topbar, .bottombar, .panel, .panel-reopen, #topbar, #bottombar, #left-panel, #right-panel, #reopen-left, #reopen-right, #compare-capsule, #pick-capsule, #walk-bar, #toast-box, .studio-ui"
    ).forEach((el) => {
      el.style.display = "none";
    });
  }
  renderer.render(scene, camera);
  renderer.render(scene, camera);
  window.__archforge_view_ready = true;
  return true;
};

// Auto-apply view from URL query `?render_view=...` (used by system headless Chromium)
try {
  const sp = new URLSearchParams(window.location.search);
  const rv = sp.get("render_view");
  if (rv) {
    window.__archforge_render_view(JSON.parse(rv));
  }
} catch (_) {}

// Resize & Render Loop
window.addEventListener("resize", () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
});
let lastFrameTs = performance.now();
function animate() {
  requestAnimationFrame(animate);
  const now = performance.now();
  const dt = Math.min(0.05, (now - lastFrameTs) / 1000);
  lastFrameTs = now;
  if (isWalkMode) {
    updateWalkMovement(dt);
  } else {
    if (camAnim) {
      camAnim.t = Math.min(1, camAnim.t + 0.06);
      const e = 1 - Math.pow(1 - camAnim.t, 3);
      camera.position.lerpVectors(camAnim.startPos, camAnim.endPos, e);
      controls.target.lerpVectors(camAnim.startTgt, camAnim.endTgt, e);
      if (camAnim.t >= 1) camAnim = null;
    }
    controls.update();
  }
  renderer.render(scene, camera);
}
animate();
</script>
<!-- __STUDIO_INJECT__ -->
</body>
</html>
"""
