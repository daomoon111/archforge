"""Atomic project state, undo snapshot stack, and --dry-run diff engine."""

from __future__ import annotations

import copy
import json
import os
import tempfile
from pathlib import Path
from typing import Any

from .compiler import compile_gene
from .schema import DesignGene, PatchSpec, parse_design_gene

GENE_FILENAME = "design_gene.json"
HISTORY_DIRNAME = ".archforge/history"


class PatchValidationError(ValueError):
    """Candidate diagnostics for callers that need per-element failures."""

    def __init__(self, errors: list[dict[str, Any]]) -> None:
        self.errors = errors
        details = "; ".join(f"{e['id']} ({e['error_type']}): {e['message']}" for e in errors)
        super().__init__(f"Patch rejected: {details}")


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        os.replace(tmp_path, path)
    except Exception:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise


def gene_path(project_dir: Path) -> Path:
    primary = project_dir / GENE_FILENAME
    if primary.exists():
        return primary
    alt = project_dir / "gene.json"
    if alt.exists():
        return alt
    return primary


def history_dir(project_dir: Path) -> Path:
    return project_dir / HISTORY_DIRNAME


def init_project(name: str, project_dir: Path, description: str = "") -> dict[str, Any]:
    """Initialize a new archforge project directory with an empty valid Design Gene."""
    project_dir.mkdir(parents=True, exist_ok=True)
    history_dir(project_dir).mkdir(parents=True, exist_ok=True)

    starter: dict[str, Any] = {
        "name": name,
        "description": description or f"{name} architectural concept",
        "units": "m",
        "params": {},
        "levels": [
            {"id": "L1", "name": "Ground Floor", "elevation": 0.0, "floor_to_floor": 4.5}
        ],
        "camera_presets": [],
        "elements": [],
    }
    _atomic_write_json(gene_path(project_dir), starter)
    return {"status": "ok", "project_dir": str(project_dir), "gene_file": str(gene_path(project_dir))}


def load_raw_gene(project_dir: Path) -> dict[str, Any]:
    p = gene_path(project_dir)
    if not p.exists():
        raise FileNotFoundError(f"Design gene not found at {p}. Run `archforge init` first.")
    with p.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_gene(project_dir: Path) -> DesignGene:
    return parse_design_gene(load_raw_gene(project_dir))


def _push_snapshot(project_dir: Path, raw: dict[str, Any]) -> Path:
    hdir = history_dir(project_dir)
    hdir.mkdir(parents=True, exist_ok=True)
    existing = sorted(hdir.glob("snapshot_*.json"))
    next_idx = len(existing) + 1
    snap = hdir / f"snapshot_{next_idx:04d}.json"
    _atomic_write_json(snap, raw)
    return snap


def _apply_patch_to_raw(raw: dict[str, Any], patch: PatchSpec) -> tuple[dict[str, Any], dict[str, Any]]:
    updated = copy.deepcopy(raw)
    changes: dict[str, Any] = {
        "params_changed": {},
        "elements_added": [],
        "elements_updated": [],
        "elements_removed": [],
        "levels_updated": [],
    }

    # Meta updates
    for k, v in patch.set_meta.items():
        if k in ("name", "description"):
            updated[k] = v

    # Params updates
    params = updated.setdefault("params", {})
    for k, v in patch.set_params.items():
        old = params.get(k)
        params[k] = float(v)
        changes["params_changed"][k] = {"old": old, "new": float(v)}

    # Camera presets
    if patch.set_camera_presets is not None:
        updated["camera_presets"] = patch.set_camera_presets

    # Levels
    levels: list[dict[str, Any]] = updated.setdefault("levels", [])
    if patch.remove_levels:
        rm_set = set(patch.remove_levels)
        levels[:] = [lv for lv in levels if lv.get("id") not in rm_set]
    for lv_patch in patch.upsert_levels:
        lid = lv_patch.get("id")
        idx = next((i for i, lv in enumerate(levels) if lv.get("id") == lid), None)
        if idx is not None:
            levels[idx] = lv_patch
        else:
            levels.append(lv_patch)
        changes["levels_updated"].append(lid)

    # Elements
    elements: list[dict[str, Any]] = updated.setdefault("elements", [])
    if patch.remove_elements:
        rm_set = set(patch.remove_elements)
        kept = []
        for el in elements:
            if el.get("id") in rm_set:
                changes["elements_removed"].append(el.get("id"))
            else:
                kept.append(el)
        elements[:] = kept

    for el_patch in patch.upsert_elements:
        eid = el_patch.get("id")
        idx = next((i for i, el in enumerate(elements) if el.get("id") == eid), None)
        if idx is not None:
            elements[idx] = el_patch
            changes["elements_updated"].append(eid)
        else:
            elements.append(el_patch)
            changes["elements_added"].append(eid)

    return updated, changes


def apply_patch(
    project_dir: Path,
    patch: PatchSpec,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Validate, compile-check, and atomically apply a PatchSpec (with rollback on error)."""
    before_raw = load_raw_gene(project_dir)
    before_gene = parse_design_gene(before_raw)
    base_dir = gene_path(project_dir).parent
    before_compiled = compile_gene(before_gene, base_dir=base_dir) if before_gene.elements else None

    candidate_raw, changes = _apply_patch_to_raw(before_raw, patch)

    # Full schema + 3D OpenCASCADE geometry verification before committing
    candidate_gene = parse_design_gene(candidate_raw)
    candidate_compiled = compile_gene(candidate_gene, base_dir=base_dir)
    # Partial models are useful for preview. Only the candidate must be complete
    # so a patch can also repair an existing broken project.
    if candidate_compiled.errors:
        raise PatchValidationError(candidate_compiled.errors)

    before_metrics = before_compiled.metrics if before_compiled else {}
    after_metrics = candidate_compiled.metrics

    delta = {
        "element_count": after_metrics["element_count"] - before_metrics.get("element_count", 0),
        "gross_floor_area_m2": round(
            after_metrics["gross_floor_area_m2"] - before_metrics.get("gross_floor_area_m2", 0.0), 2
        ),
        "total_solid_volume_m3": round(
            after_metrics["total_solid_volume_m3"] - before_metrics.get("total_solid_volume_m3", 0.0), 2
        ),
    }

    if dry_run:
        return {
            "status": "dry_run_ok",
            "committed": False,
            "changes": changes,
            "metrics_delta": delta,
            "metrics_after": after_metrics,
        }

    # Commit atomically with snapshot pushed to history
    snap = _push_snapshot(project_dir, before_raw)
    _atomic_write_json(gene_path(project_dir), candidate_raw)
    return {
        "status": "applied",
        "committed": True,
        "snapshot": snap.name,
        "changes": changes,
        "metrics_delta": delta,
        "metrics_after": after_metrics,
    }


def undo_last(project_dir: Path) -> dict[str, Any]:
    """Restore the most recent snapshot from the undo stack."""
    hdir = history_dir(project_dir)
    snapshots = sorted(hdir.glob("snapshot_*.json")) if hdir.exists() else []
    if not snapshots:
        return {"status": "noop", "message": "No snapshots available to undo"}

    latest = snapshots[-1]
    with latest.open("r", encoding="utf-8") as f:
        restored_raw = json.load(f)
    _atomic_write_json(gene_path(project_dir), restored_raw)
    latest.unlink()

    restored_gene = parse_design_gene(restored_raw)
    compiled = compile_gene(restored_gene, base_dir=gene_path(project_dir).parent)
    return {
        "status": "undone",
        "restored_from": latest.name,
        "remaining_snapshots": len(snapshots) - 1,
        "metrics": compiled.metrics,
    }
