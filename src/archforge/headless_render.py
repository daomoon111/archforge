"""Headless multi-view architectural snapshot renderer (`archforge snapshot`).

Primary backend (`browser`):
  Renders the real Three.js sandbox HTML using Playwright or system headless Chrome/Chromium/Edge
  via `window.__archforge_render_view({eye, target, fov, cutZ, clayMode})`.
Fallback backend (`software_fallback`):
  Pure Python numpy + Pillow z-buffered diffuse-shaded offscreen rasterizer (zero GPU/browser deps).
"""

from __future__ import annotations

import functools
import http.server
import json
import math
import os
import shutil
import socketserver
import subprocess
import tempfile
import threading
import urllib.parse
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .compiler import CompiledModel
from .sandbox_3d import MATERIAL_PALETTE, export_sandbox_html


def _arch_bbox(model: CompiledModel) -> tuple[list[float], list[float]]:
    arch = [e for e in model.elements if e.visible and e.category != "site"]
    target = arch if arch else [e for e in model.elements if e.visible]
    if not target:
        return [0.0, 0.0, 0.0], [10.0, 10.0, 6.0]
    mn = [
        min(e.bbox["min"][0] for e in target),
        min(e.bbox["min"][1] for e in target),
        min(e.bbox["min"][2] for e in target),
    ]
    mx = [
        max(e.bbox["max"][0] for e in target),
        max(e.bbox["max"][1] for e in target),
        max(e.bbox["max"][2] for e in target),
    ]
    return mn, mx


def compute_default_views(model: CompiledModel) -> list[dict[str, Any]]:
    """Compute the 5 standard architectural views in Z-up meters from the building bbox."""
    mn, mx = _arch_bbox(model)
    cx = 0.5 * (mn[0] + mx[0])
    cy = 0.5 * (mn[1] + mx[1])
    cz = 0.5 * (mn[2] + mx[2])
    sx = max(4.0, mx[0] - mn[0])
    sy = max(4.0, mx[1] - mn[1])
    sz = max(3.0, mx[2] - mn[2])
    diag = math.hypot(sx, sy)

    # Determine primary ground elevation from levels (>= -0.5m) or bbox min Z
    ground_levels = sorted(lv.elevation for lv in model.gene.levels if lv.elevation >= -0.5)
    ground_z = ground_levels[0] if ground_levels else mn[2]
    cut_z = round(mn[2] + sz * 0.45, 2)

    def r3(v: tuple[float, float, float]) -> list[float]:
        return [round(float(v[0]), 3), round(float(v[1]), 3), round(float(v[2]), 3)]

    return [
        {
            "name": "iso_sw",
            "eye": r3((cx - diag * 0.85, cy - diag * 0.90, mn[2] + sz * 0.95 + diag * 0.30)),
            "target": r3((cx, cy, cz)),
            "fov": 42,
            "cutZ": None,
            "clayMode": False,
        },
        {
            "name": "iso_ne",
            "eye": r3((cx + diag * 0.85, cy + diag * 0.90, mn[2] + sz * 0.95 + diag * 0.30)),
            "target": r3((cx, cy, cz)),
            "fov": 42,
            "cutZ": None,
            "clayMode": False,
        },
        {
            "name": "eye_entry",
            "eye": r3((cx, mn[1] - max(6.0, sy * 0.72), ground_z + 1.7)),
            "target": r3((cx, cy, ground_z + min(sz * 0.45, 3.8))),
            "fov": 48,
            "cutZ": None,
            "clayMode": False,
        },
        {
            "name": "eye_interior",
            "eye": r3((cx - sx * 0.16, mn[1] + sy * 0.22, ground_z + 1.7)),
            "target": r3((cx + sx * 0.12, cy + sy * 0.18, ground_z + min(sz * 0.42, 3.2))),
            "fov": 56,
            "cutZ": None,
            "clayMode": False,
        },
        {
            "name": "plan_cut",
            "eye": r3((cx, cy - 0.05, mx[2] + max(12.0, max(sx, sy) * 1.45))),
            "target": r3((cx, cy, mn[2] + sz * 0.25)),
            "fov": 40,
            "cutZ": cut_z,
            "clayMode": False,
        },
    ]


def _find_browser_binary() -> str | None:
    env_bin = os.environ.get("ARCHFORGE_BROWSER")
    if env_bin and Path(env_bin).is_file():
        return env_bin
    for name in (
        "chromium",
        "chromium-browser",
        "google-chrome",
        "google-chrome-stable",
        "chrome",
        "msedge",
        "microsoft-edge",
    ):
        found = shutil.which(name)
        if found:
            return found
    # Standard Windows / macOS install locations not typically on PATH
    local_app = os.environ.get("LOCALAPPDATA", "")
    candidates = [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
    ]
    if local_app:
        candidates.insert(2, str(Path(local_app) / "Google" / "Chrome" / "Application" / "chrome.exe"))
        candidates.insert(5, str(Path(local_app) / "Microsoft" / "Edge" / "Application" / "msedge.exe"))
    for path_str in candidates:
        if Path(path_str).is_file():
            return path_str
    return None


def _is_valid_rendered_png(path: Path) -> bool:
    if not path.exists() or path.stat().st_size < 2048:
        return False
    try:
        with Image.open(path) as im:
            arr = np.asarray(im.convert("RGB"), dtype=np.float32)
            # Check non-uniform image (not pure black/white blank frame)
            return float(np.std(arr)) > 2.5
    except Exception:
        return False


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        return


def _render_with_playwright(
    html_path: Path,
    views: list[dict[str, Any]],
    out_dir: Path,
    width: int,
    height: int,
) -> list[Path] | None:
    try:
        from playwright.sync_api import sync_playwright
    except Exception:
        return None

    handler = functools.partial(_QuietHandler, directory=str(html_path.parent))
    httpd = socketserver.TCPServer(("127.0.0.1", 0), handler)
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()

    out_files: list[Path] = []
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(
                headless=True,
                args=[
                    "--no-sandbox",
                    "--use-gl=angle",
                    "--use-angle=swiftshader",
                    "--enable-webgl",
                    "--ignore-gpu-blocklist",
                ],
            )
            page = browser.new_page(viewport={"width": width, "height": height})
            page.goto(f"http://127.0.0.1:{port}/{html_path.name}", wait_until="load", timeout=20000)
            page.wait_for_function("() => typeof window.__archforge_render_view === 'function'", timeout=10000)
            for v in views:
                page.evaluate("opts => window.__archforge_render_view(opts)", v)
                out_png = out_dir / f"{v['name']}.png"
                page.screenshot(path=str(out_png), type="png")
                if not _is_valid_rendered_png(out_png):
                    browser.close()
                    return None
                out_files.append(out_png)
            browser.close()
        return out_files
    except Exception:
        return None
    finally:
        httpd.shutdown()
        httpd.server_close()


def _render_with_system_chromium(
    browser_bin: str,
    html_path: Path,
    views: list[dict[str, Any]],
    out_dir: Path,
    width: int,
    height: int,
) -> list[Path] | None:
    handler = functools.partial(_QuietHandler, directory=str(html_path.parent))
    httpd = socketserver.TCPServer(("127.0.0.1", 0), handler)
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()

    out_files: list[Path] = []
    try:
        for v in views:
            out_png = out_dir / f"{v['name']}.png"
            q = urllib.parse.urlencode({"render_view": json.dumps(v, separators=(",", ":"))})
            url = f"http://127.0.0.1:{port}/{html_path.name}?{q}"
            cmd = [
                browser_bin,
                "--headless",
                "--no-sandbox",
                "--disable-gpu-sandbox",
                "--disable-dev-shm-usage",
                "--use-gl=angle",
                "--use-angle=swiftshader",
                "--enable-webgl",
                "--ignore-gpu-blocklist",
                f"--window-size={width},{height}",
                "--hide-scrollbars",
                "--virtual-time-budget=2000",
                f"--screenshot={out_png}",
                url,
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=25, check=False)
            if proc.returncode != 0 or not _is_valid_rendered_png(out_png):
                return None
            out_files.append(out_png)
        return out_files
    except Exception:
        return None
    finally:
        httpd.shutdown()
        httpd.server_close()


# ---------------------------------------------------------------------------
# Pure Python Software Fallback Renderer (numpy + Pillow z-buffered rasterizer)
# ---------------------------------------------------------------------------


def _hex_to_rgb(hex_color: str) -> np.ndarray:
    h = hex_color.lstrip("#")
    return np.array([int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)], dtype=np.float32)


def _extract_scene_triangles(
    model: CompiledModel,
    tess_tolerance: float = 0.08,
) -> list[dict[str, Any]]:
    """Tessellate visible solids in Z-up meters for software rasterization."""
    batches: list[dict[str, Any]] = []
    for el in model.elements:
        if not el.visible:
            continue
        verts, tris = el.shape.tessellate(tess_tolerance)
        if not verts or not tris:
            continue
        pts = np.array([[float(v.X), float(v.Y), float(v.Z)] for v in verts], dtype=np.float32)
        idx = np.array(tris, dtype=np.int32)
        pal = MATERIAL_PALETTE.get(el.material, MATERIAL_PALETTE["warm_stone"])
        rgb = _hex_to_rgb(pal["color"])
        alpha = float(pal.get("opacity", 1.0))
        batches.append(
            {
                "id": el.id,
                "category": el.category,
                "pts": pts,
                "idx": idx,
                "rgb": rgb,
                "alpha": alpha,
            }
        )
    return batches


def _rasterize_view_software(
    batches: list[dict[str, Any]],
    view: dict[str, Any],
    width: int,
    height: int,
) -> Image.Image:
    """Vectorized numpy z-buffered diffuse rasterizer in Z-up meters."""
    # Sky gradient background
    ys = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None, None]
    top_col = np.array([204.0, 219.0, 234.0], dtype=np.float32)
    bot_col = np.array([238.0, 236.0, 230.0], dtype=np.float32)
    fb = (top_col * (1.0 - ys) + bot_col * ys).repeat(width, axis=1)
    zbuf = np.full((height, width), np.inf, dtype=np.float32)

    eye = np.array(view["eye"], dtype=np.float32)
    target = np.array(view["target"], dtype=np.float32)
    fov_deg = float(view.get("fov", 45.0))
    cut_z = view.get("cutZ", None)
    clay_mode = bool(view.get("clayMode", False))

    fwd = target - eye
    fwd_n = float(np.linalg.norm(fwd))
    if fwd_n < 1e-6:
        fwd = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    else:
        fwd = fwd / fwd_n

    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    if abs(float(np.dot(fwd, world_up))) > 0.995:
        world_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)

    right = np.cross(fwd, world_up)
    right = right / max(1e-6, float(np.linalg.norm(right)))
    up = np.cross(right, fwd)

    f_scale = 0.5 * height / math.tan(math.radians(fov_deg) * 0.5)
    cx_img = 0.5 * width
    cy_img = 0.5 * height

    sun_dir = np.array([0.45, -0.55, 0.70], dtype=np.float32)
    sun_dir /= float(np.linalg.norm(sun_dir))
    fill_dir = np.array([-0.50, 0.40, 0.35], dtype=np.float32)
    fill_dir /= float(np.linalg.norm(fill_dir))

    # Draw opaque batches first, then translucent batches
    ordered = sorted(batches, key=lambda b: 0 if b["alpha"] >= 0.99 else 1)

    for b in ordered:
        pts = b["pts"]
        idx = b["idx"]
        v0 = pts[idx[:, 0]]
        v1 = pts[idx[:, 1]]
        v2 = pts[idx[:, 2]]

        if cut_z is not None:
            cz_f = float(cut_z)
            # Keep triangles whose centroid is below cut_z
            cent_z = (v0[:, 2] + v1[:, 2] + v2[:, 2]) / 3.0
            keep = cent_z <= cz_f
            if not np.any(keep):
                continue
            v0, v1, v2 = v0[keep], v1[keep], v2[keep]

        # Transform to camera space (x=right, y=up, z=depth along fwd)
        p0 = v0 - eye
        p1 = v1 - eye
        p2 = v2 - eye

        z0 = p0 @ fwd
        z1 = p1 @ fwd
        z2 = p2 @ fwd
        in_front = (z0 > 0.15) & (z1 > 0.15) & (z2 > 0.15)
        if not np.any(in_front):
            continue

        v0, v1, v2 = v0[in_front], v1[in_front], v2[in_front]
        p0, p1, p2 = p0[in_front], p1[in_front], p2[in_front]
        z0, z1, z2 = z0[in_front], z1[in_front], z2[in_front]

        # Project to screen coordinates
        sx0 = cx_img + (p0 @ right) * (f_scale / z0)
        sy0 = cy_img - (p0 @ up) * (f_scale / z0)
        sx1 = cx_img + (p1 @ right) * (f_scale / z1)
        sy1 = cy_img - (p1 @ up) * (f_scale / z1)
        sx2 = cx_img + (p2 @ right) * (f_scale / z2)
        sy2 = cy_img - (p2 @ up) * (f_scale / z2)

        # Compute flat triangle normals & shading
        normals = np.cross(v1 - v0, v2 - v0)
        n_len = np.linalg.norm(normals, axis=1, keepdims=True)
        valid_n = (n_len[:, 0] > 1e-8)
        if not np.any(valid_n):
            continue
        normals = normals[valid_n] / n_len[valid_n]
        sx0, sy0, z0 = sx0[valid_n], sy0[valid_n], z0[valid_n]
        sx1, sy1, z1 = sx1[valid_n], sy1[valid_n], z1[valid_n]
        sx2, sy2, z2 = sx2[valid_n], sy2[valid_n], z2[valid_n]

        ndotl = np.abs(normals @ sun_dir)
        fill = np.abs(normals @ fill_dir)
        hemi = 0.5 + 0.5 * normals[:, 2]
        shade = np.clip(0.28 + 0.55 * ndotl + 0.16 * fill + 0.12 * hemi, 0.18, 1.05)

        base_rgb = np.array([232.0, 228.0, 220.0], dtype=np.float32) if clay_mode else b["rgb"]
        alpha = b["alpha"]

        # Screen-space bounding boxes
        min_x = np.maximum(0, np.floor(np.minimum(np.minimum(sx0, sx1), sx2)).astype(np.int32))
        max_x = np.minimum(width - 1, np.ceil(np.maximum(np.maximum(sx0, sx1), sx2)).astype(np.int32))
        min_y = np.maximum(0, np.floor(np.minimum(np.minimum(sy0, sy1), sy2)).astype(np.int32))
        max_y = np.minimum(height - 1, np.ceil(np.maximum(np.maximum(sy0, sy1), sy2)).astype(np.int32))

        on_screen = (min_x <= max_x) & (min_y <= max_y)
        idxs = np.nonzero(on_screen)[0]

        for k in idxs:
            x0, y0 = sx0[k], sy0[k]
            x1, y1 = sx1[k], sy1[k]
            x2, y2 = sx2[k], sy2[k]
            denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
            if abs(denom) < 1e-4:
                continue
            inv_den = 1.0 / denom
            gx = np.arange(min_x[k], max_x[k] + 1, dtype=np.float32)[None, :] + 0.5
            gy = np.arange(min_y[k], max_y[k] + 1, dtype=np.float32)[:, None] + 0.5

            w0 = ((y1 - y2) * (gx - x2) + (x2 - x1) * (gy - y2)) * inv_den
            w1 = ((y2 - y0) * (gx - x2) + (x0 - x2) * (gy - y2)) * inv_den
            w2 = 1.0 - w0 - w1
            inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
            if not np.any(inside):
                continue

            depth = w0 * z0[k] + w1 * z1[k] + w2 * z2[k]
            z_slice = zbuf[min_y[k] : max_y[k] + 1, min_x[k] : max_x[k] + 1]
            mask = inside & (depth < z_slice)
            if not np.any(mask):
                continue

            col = np.clip(base_rgb * shade[k], 0.0, 255.0)
            fb_slice = fb[min_y[k] : max_y[k] + 1, min_x[k] : max_x[k] + 1]
            if alpha >= 0.99:
                z_slice[mask] = depth[mask]
                fb_slice[mask] = col
            else:
                fb_slice[mask] = fb_slice[mask] * (1.0 - alpha) + col * alpha

    return Image.fromarray(np.clip(fb, 0, 255).astype(np.uint8), mode="RGB")


def render_snapshots(
    model: CompiledModel,
    out_dir: Path,
    views: list[dict[str, Any]] | None = None,
    width: int = 1280,
    height: int = 800,
    force_backend: str | None = None,
    clay_mode: bool | None = None,
) -> dict[str, Any]:
    """Render multi-view PNG snapshots + manifest.json for a CompiledModel.

    Args:
        model: Compiled architectural model.
        out_dir: Output directory for PNGs and manifest.json.
        views: Optional custom views list [{name, eye, target, fov?, cutZ?, clayMode?}].
               Defaults to the 5 standard views (iso_sw, iso_ne, eye_entry, eye_interior, plan_cut).
        width: Output image width in pixels.
        height: Output image height in pixels.
        force_backend: Optional override ("browser" or "software_fallback") for testing.
        clay_mode: Optional global override for clayMode on all views (e.g. True for fair A/B judging).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    view_list = views if views else compute_default_views(model)

    # Normalize view dicts
    normalized_views: list[dict[str, Any]] = []
    for i, v in enumerate(view_list):
        normalized_views.append(
            {
                "name": str(v.get("name") or f"view_{i}"),
                "eye": [float(x) for x in v["eye"]],
                "target": [float(x) for x in v["target"]],
                "fov": float(v.get("fov", 45.0)),
                "cutZ": None if v.get("cutZ") is None else float(v["cutZ"]),
                "clayMode": bool(clay_mode) if clay_mode is not None else bool(v.get("clayMode", False)),
            }
        )

    backend = "software_fallback"
    browser_bin: str | None = None
    rendered_paths: list[Path] | None = None

    if force_backend != "software_fallback":
        with tempfile.TemporaryDirectory(prefix="archforge_snap_") as tmpdir:
            html_path = Path(tmpdir) / "sandbox.html"
            export_sandbox_html(model=model, out_path=html_path)

            # 1. Try Playwright first
            rendered_paths = _render_with_playwright(html_path, normalized_views, out_dir, width, height)
            if rendered_paths is not None:
                backend = "browser"
                browser_bin = "playwright-chromium"
            else:
                # 2. Try system Chrome / Chromium / Edge
                browser_bin = _find_browser_binary()
                if browser_bin:
                    rendered_paths = _render_with_system_chromium(
                        browser_bin, html_path, normalized_views, out_dir, width, height
                    )
                    if rendered_paths is not None:
                        backend = "browser"

    if rendered_paths is None:
        if force_backend == "browser":
            raise RuntimeError("Requested browser backend failed or no headless browser available")
        backend = "software_fallback"
        browser_bin = None
        batches = _extract_scene_triangles(model)
        rendered_paths = []
        for v in normalized_views:
            img = _rasterize_view_software(batches, v, width=width, height=height)
            out_png = out_dir / f"{v['name']}.png"
            img.save(out_png, format="PNG")
            rendered_paths.append(out_png)

    manifest_views: list[dict[str, Any]] = []
    for v, fp in zip(normalized_views, rendered_paths):
        manifest_views.append(
            {
                "name": v["name"],
                "file": fp.name,
                "path": str(fp),
                "size_bytes": fp.stat().st_size,
                "eye": v["eye"],
                "target": v["target"],
                "fov": v["fov"],
                "cutZ": v["cutZ"],
                "clayMode": v["clayMode"],
            }
        )

    manifest = {
        "status": "ok",
        "model": model.gene.name,
        "backend": backend,
        "browser_binary": browser_bin,
        "width": width,
        "height": height,
        "units": "m (Z-up)",
        "view_count": len(manifest_views),
        "views": manifest_views,
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    manifest["manifest_path"] = str(manifest_path)
    return manifest
