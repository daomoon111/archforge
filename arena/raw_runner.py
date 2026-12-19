"""Physically isolated Group A (raw build123d) execution harness.

Red Line #4 guarantees:
- Runs user script in a subprocess whose `cwd` is strictly outside the git repo (`../arena_raw_ws/<task_id>/`).
- Strips `PYTHONPATH` and filters any repo/src path out of `sys.path`, so `import archforge` fails with ImportError.
- Exports resulting build123d Shape(s) as lossless `.brep` solids, then loads them in the parent process
  into a standard `CompiledModel` so Group A and Group B share 100% identical `SpatialScene` queries
  and Three.js Chrome WebGL clay-mode rendering.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from build123d import Compound, Shape, Solid, import_brep

from archforge.compiler import CompiledElement, CompiledModel
from archforge.schema import DesignGene, LevelSpec

from .config import DEFAULT_RAW_WS, REPO_ROOT


_ISOLATED_WORKER_CODE = r'''
import json, os, sys, traceback
from pathlib import Path

repo_root = Path(sys.argv[1]).resolve()
script_path = Path(sys.argv[2]).resolve()
out_dir = Path(sys.argv[3]).resolve()

# Hard isolation: strip archforge repo & src paths (while preserving .venv site-packages!)
venv_root = (repo_root / ".venv").resolve()
src_root = (repo_root / "src").resolve()
arena_root = (repo_root / "arena").resolve()
clean_path = []
for p in sys.path:
    if not p:
        continue
    try:
        rp = Path(p).resolve()
        if rp == venv_root or venv_root in rp.parents:
            clean_path.append(p)
            continue
        if rp in (repo_root, src_root, arena_root) or src_root in rp.parents or arena_root in rp.parents:
            continue
    except Exception:
        pass
    clean_path.append(p)
sys.path[:] = clean_path

# Also block editable .pth / site-packages archforge & arena imports
import importlib.abc
class _BlockArchforge(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname in ("archforge", "arena") or fullname.startswith(("archforge.", "arena.")):
            raise ImportError("Isolation guard: raw build123d runner cannot import 'archforge' or 'arena'")
        return None
sys.meta_path.insert(0, _BlockArchforge())

try:
    import build123d as bd
    from build123d import Shape, Solid, Compound, export_brep

    ns = {"__name__": "__main__", "__file__": str(script_path)}
    source = script_path.read_text(encoding="utf-8-sig")
    exec(compile(source, str(script_path), "exec"), ns)

    raw_out = None
    if callable(ns.get("build")):
        raw_out = ns["build"]()
    elif "result" in ns:
        raw_out = ns["result"]
    elif "model" in ns:
        raw_out = ns["model"]
    else:
        raise ValueError("Script must define `def build():` returning a build123d Shape or dict[str, Shape] (or assign `result`)")

    # Unwrap BuildPart/BuildSketch if someone returned a builder context
    def _unwrap(obj):
        if hasattr(obj, "part") and isinstance(getattr(obj, "part"), Shape):
            return obj.part
        return obj

    named_shapes = []
    if isinstance(raw_out, dict):
        for k, v in raw_out.items():
            v = _unwrap(v)
            if isinstance(v, Shape):
                named_shapes.append((str(k), v))
    elif isinstance(raw_out, (list, tuple)):
        for i, item in enumerate(raw_out):
            if isinstance(item, (list, tuple)) and len(item) == 2 and isinstance(item[0], str):
                v = _unwrap(item[1])
                if isinstance(v, Shape):
                    named_shapes.append((item[0], v))
            else:
                v = _unwrap(item)
                if isinstance(v, Shape):
                    named_shapes.append((f"part_{i+1:03d}", v))
    else:
        v = _unwrap(raw_out)
        if isinstance(v, Shape):
            named_shapes.append(("model", v))

    if not named_shapes:
        raise TypeError("build() returned no valid build123d Shape objects")

    # Expand Compounds into individual solids for fair element-level collision checking
    out_dir.mkdir(parents=True, exist_ok=True)
    exported = []
    idx = 0
    for base_name, shp in named_shapes:
        solids = list(shp.solids()) if hasattr(shp, "solids") else []
        if not solids:
            solids = [shp]
        for s_i, s in enumerate(solids):
            try:
                vol = float(s.volume)
            except Exception:
                vol = 0.0
            if vol <= 1e-6:
                continue
            idx += 1
            part_id = base_name if len(solids) == 1 else f"{base_name}_{s_i+1:02d}"
            brep_file = out_dir / f"{idx:03d}.brep"
            export_brep(s, str(brep_file))
            exported.append({
                "id": part_id,
                "source_id": base_name,
                "brep": brep_file.name,
                "volume": round(vol, 6),
            })

    if not exported:
        raise ValueError("build() produced zero positive-volume solids")

    (out_dir / "parts.json").write_text(json.dumps({"parts": exported}, indent=2), encoding="utf-8")
    print(json.dumps({"status": "ok", "part_count": len(exported)}))
except Exception as exc:
    tb = traceback.format_exc()
    print(json.dumps({
        "status": "error",
        "error_type": type(exc).__name__,
        "message": str(exc),
        "traceback": tb[-2500:],
    }))
    sys.exit(0)
'''


@dataclass
class RawRunResult:
    ok: bool
    compile_time_sec: float
    model: CompiledModel | None
    error_type: str | None = None
    error_message: str | None = None
    traceback_text: str | None = None
    workspace_dir: Path | None = None


def _infer_category_material(name: str) -> tuple[str, str]:
    low = name.lower()
    if any(k in low for k in ("site", "terrain", "ground_base", "contour")):
        return "site", "site_contour"
    if any(k in low for k in ("glass", "glaz", "window", "curtain", "skylight_glass")):
        return "curtain_wall", "glass"
    if any(k in low for k in ("stair", "step", "tread")):
        return "stair", "warm_stone"
    if any(k in low for k in ("figure", "human", "person", "scale")):
        return "figure", "figure_accent"
    if any(k in low for k in ("rail", "balustrade", "parapet")):
        return "railing", "dark_steel"
    if any(k in low for k in ("slab", "floor", "deck", "plinth")):
        return "slab", "concrete"
    if any(k in low for k in ("roof", "shell", "vault", "canopy")):
        return "roof", "warm_stone"
    return "mass", "warm_stone"


def _bbox_dict(shape: Shape) -> dict[str, list[float]]:
    bb = shape.bounding_box()
    return {
        "min": [round(float(bb.min.X), 4), round(float(bb.min.Y), 4), round(float(bb.min.Z), 4)],
        "max": [round(float(bb.max.X), 4), round(float(bb.max.Y), 4), round(float(bb.max.Z), 4)],
    }


def run_raw_solution(
    task_id: str,
    script_path: Path,
    raw_ws_root: Path = DEFAULT_RAW_WS,
    timeout_sec: float = 45.0,
) -> RawRunResult:
    """Compile a raw build123d Python script in a physically isolated workspace outside the repo."""
    script_path = Path(script_path).resolve()
    if not script_path.exists():
        return RawRunResult(
            ok=False,
            compile_time_sec=0.0,
            model=None,
            error_type="FileNotFoundError",
            error_message=f"Raw script not found: {script_path}",
        )

    task_ws = Path(raw_ws_root).resolve() / task_id
    if task_ws.exists():
        shutil.rmtree(task_ws, ignore_errors=True)
    task_ws.mkdir(parents=True, exist_ok=True)

    # Copy script into isolated workspace so relative file ops never touch repo
    isolated_script = task_ws / "solution.py"
    shutil.copy2(script_path, isolated_script)
    worker_script = task_ws / "_raw_worker.py"
    worker_script.write_text(_ISOLATED_WORKER_CODE, encoding="utf-8")
    out_breps = task_ws / "out_breps"

    env = os.environ.copy()
    env.pop("PYTHONPATH", None)

    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            [sys.executable, str(worker_script), str(REPO_ROOT), str(isolated_script), str(out_breps)],
            cwd=str(task_ws),
            env=env,
            capture_output=True,
            text=True,
            timeout=float(timeout_sec),
            check=False,
        )
    except subprocess.TimeoutExpired:
        dt = round(time.perf_counter() - t0, 3)
        return RawRunResult(
            ok=False,
            compile_time_sec=dt,
            model=None,
            error_type="TimeoutExpired",
            error_message=f"Raw build123d script timed out after {timeout_sec:.1f}s",
            workspace_dir=task_ws,
        )
    dt = round(time.perf_counter() - t0, 3)

    stdout_lines = [ln.strip() for ln in (proc.stdout or "").splitlines() if ln.strip()]
    if not stdout_lines:
        return RawRunResult(
            ok=False,
            compile_time_sec=dt,
            model=None,
            error_type="SubprocessCrash",
            error_message=(proc.stderr or "Worker exited with empty output")[-1000:],
            workspace_dir=task_ws,
        )

    try:
        res = json.loads(stdout_lines[-1])
    except json.JSONDecodeError:
        return RawRunResult(
            ok=False,
            compile_time_sec=dt,
            model=None,
            error_type="WorkerProtocolError",
            error_message=f"Non-JSON worker output: {stdout_lines[-1][:300]}",
            traceback_text=(proc.stderr or "")[-1500:],
            workspace_dir=task_ws,
        )

    if res.get("status") != "ok":
        return RawRunResult(
            ok=False,
            compile_time_sec=dt,
            model=None,
            error_type=str(res.get("error_type", "RuntimeError")),
            error_message=str(res.get("message", "Unknown error")),
            traceback_text=str(res.get("traceback", "")),
            workspace_dir=task_ws,
        )

    parts_meta = json.loads((out_breps / "parts.json").read_text(encoding="utf-8"))["parts"]
    elements: list[CompiledElement] = []
    total_vol = 0.0
    used_ids: set[str] = set()

    for p in parts_meta:
        brep_fp = out_breps / p["brep"]
        shape = import_brep(str(brep_fp))
        pid = str(p["id"])
        if pid in used_ids:
            suffix = 2
            while f"{pid}_{suffix}" in used_ids:
                suffix += 1
            pid = f"{pid}_{suffix}"
        used_ids.add(pid)
        cat, mat = _infer_category_material(p["source_id"])
        vol = round(float(p["volume"]), 4)
        bb = _bbox_dict(shape)
        area_xy = round(
            max(0.0, (bb["max"][0] - bb["min"][0]) * (bb["max"][1] - bb["min"][1])),
            4,
        )
        if cat != "site":
            total_vol += vol
        elements.append(
            CompiledElement(
                id=pid,
                source_id=str(p["source_id"]),
                kind="raw_b123d",
                category=cat,
                level="L1",
                material=mat,
                shape=shape,
                volume=vol,
                area_xy=area_xy,
                bbox=bb,
                visible=True,
                exclude_from_metrics=(cat == "site"),
                meta={},
            )
        )

    if elements:
        min_x = min(c.bbox["min"][0] for c in elements)
        min_y = min(c.bbox["min"][1] for c in elements)
        min_z = min(c.bbox["min"][2] for c in elements)
        max_x = max(c.bbox["max"][0] for c in elements)
        max_y = max(c.bbox["max"][1] for c in elements)
        max_z = max(c.bbox["max"][2] for c in elements)
    else:
        min_x = min_y = min_z = max_x = max_y = max_z = 0.0

    arch_els = [c for c in elements if c.category != "site" and not c.exclude_from_metrics]
    if arch_els:
        arch_clear_h = round(
            max(c.bbox["max"][2] for c in arch_els) - min(c.bbox["min"][2] for c in arch_els),
            2,
        )
    else:
        arch_clear_h = round(max_z - min_z, 2)

    floor_area = round(sum(c.area_xy for c in arch_els if c.category == "slab"), 2)
    footprint_area = round((max_x - min_x) * (max_y - min_y), 2)

    gene = DesignGene(
        name=f"Candidate ({task_id})",
        description="Isolated raw build123d candidate",
        levels=[LevelSpec(id="L1", name="Ground", elevation=0.0, floor_to_floor=4.0)],
        elements=[],
    )
    model = CompiledModel(
        gene=gene,
        elements=elements,
        metrics={
            "element_count": len(elements),
            "gross_floor_area_m2": floor_area,
            "floor_areas_by_level_m2": {"L1": floor_area} if floor_area > 0 else {},
            "footprint_bbox_m2": footprint_area,
            "total_solid_volume_m3": round(total_vol, 3),
            "clear_height_m": arch_clear_h,
            "cache_hits": 0,
            "cache_misses": len(elements),
            "bbox": {
                "min": [round(min_x, 3), round(min_y, 3), round(min_z, 3)],
                "max": [round(max_x, 3), round(max_y, 3), round(max_z, 3)],
                "size": [
                    round(max_x - min_x, 3),
                    round(max_y - min_y, 3),
                    round(max_z - min_z, 3),
                ],
            },
            "warnings": [],
            "errors": [],
        },
        errors=[],
    )
    return RawRunResult(
        ok=True,
        compile_time_sec=dt,
        model=model,
        workspace_dir=task_ws,
    )
