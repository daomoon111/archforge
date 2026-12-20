"""v0.4 full offline regression and end-to-end pytest suite for archforge Studio & MCP.

Covers:
A. Step 1 spatial physical court fixes & geometric regressions (tests 1-5)
B. Step 2 Studio engine, tiered physics gate, HTTP/SSE, Relay & offline HTML purity (tests 6-10)
C. Step 3 ArchforgeMCPServer JSON-RPC 2.0 protocol & 5-tool integration (test 11)

All tests run 100% offline with real OpenCASCADE / build123d B-Rep geometry (zero network,
zero API keys, no mocking of compile_gene or SpatialScene, no pytest.skip/xfail).
"""

from __future__ import annotations

import http.client
import json
import socket
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from archforge.compiler import clear_compile_cache, compile_gene
from archforge.mcp_server import ArchforgeMCPServer
from archforge.sandbox_3d import SandboxWatchServer, build_sandbox_html
from archforge.schema import PatchSpec, parse_design_gene
from archforge.spatial_query import SpatialScene, run_spatial_queries
from archforge.state import (
    _atomic_write_json,
    apply_patch,
    gene_path,
    history_dir,
    init_project,
    load_raw_gene,
    undo_last,
)
from archforge.studio import (
    DELTA_OVERLAP_HARD_LIMIT,
    SELECTION_REL_PATH,
    STAIR_CLEARANCE_MIN_M,
    STUDIO_SYSTEM_PROMPT,
    TOUCHED_PAIR_HARD_LIMIT,
    CliAgentBackend,
    GeminiBackend,
    MockBackend,
    OpenAICompatibleBackend,
    RelayBackend,
    StudioController,
    auto_select_backend,
    evaluate_physics_gate,
    pack_selection_context,
)


# ---------------------------------------------------------------------------
# Shared Helpers
# ---------------------------------------------------------------------------


def _rect_box(
    eid: str,
    *,
    cx: float = 0.0,
    cy: float = 0.0,
    width: float = 2.0,
    depth: float = 2.0,
    z_base: float = 0.0,
    height: float = 2.0,
    category: str = "mass",
    level: str = "L1",
    material: str = "concrete",
    repeat: dict[str, Any] | None = None,
) -> dict[str, Any]:
    el: dict[str, Any] = {
        "id": eid,
        "kind": "extrude",
        "category": category,
        "level": level,
        "material": material,
        "z_base": z_base,
        "height": height,
        "profile": {
            "kind": "rectangle",
            "width": width,
            "depth": depth,
            "center": [cx, cy],
        },
    }
    if repeat is not None:
        el["repeat"] = repeat
    return el


def _gene_dict(
    elements: list[dict[str, Any]],
    *,
    name: str = "Test Project",
    levels: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "name": name,
        "description": f"{name} offline test rig",
        "units": "m",
        "params": {},
        "levels": levels
        if levels is not None
        else [{"id": "L1", "name": "Ground", "elevation": 0.0, "floor_to_floor": 4.0}],
        "elements": elements,
    }


def _compile_raw(raw: dict[str, Any], base_dir: Path | None = None):
    clear_compile_cache()
    return compile_gene(parse_design_gene(raw), use_cache=False, base_dir=base_dir)


def _write_project(project_dir: Path, raw: dict[str, Any]) -> Path:
    init_project(name=raw.get("name", "Studio Test"), project_dir=project_dir)
    path = gene_path(project_dir)
    _atomic_write_json(path, raw)
    return path


def _http_json(
    port: int,
    method: str,
    path: str,
    payload: dict[str, Any] | None = None,
    timeout: float = 15.0,
) -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=data,
        headers=headers,
        method=method,
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def _http_text(port: int, path: str, timeout: float = 10.0) -> tuple[int, str]:
    with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=timeout) as resp:
        return resp.status, resp.read().decode("utf-8")


# ---------------------------------------------------------------------------
# A. Step 1 Physical Court Fixes & Geometric Regressions (1 - 5)
# ---------------------------------------------------------------------------


def test_repeat_array_independent_collisions_sightline_and_composite_no_self_clash() -> None:
    """1. Repeat array instances collide/occlude independently; non-array composites do not self-clash."""
    # 1a. Overlapping linear repeat: width=1.0, step=0.6 -> X overlap 0.4 * 1.0 * 3.0 = 1.2 m3
    overlap_raw = _gene_dict(
        [
            _rect_box(
                "col",
                cx=0.0,
                cy=0.0,
                width=1.0,
                depth=1.0,
                z_base=0.0,
                height=3.0,
                category="column",
                repeat={"kind": "linear", "count": 2, "step": [0.6, 0.0, 0.0]},
            )
        ],
        name="Repeat Overlap Rig",
    )
    overlap_model = _compile_raw(overlap_raw)
    assert overlap_model.errors == []
    assert len(overlap_model.elements) == 2
    assert overlap_model.elements[0].instance_id != overlap_model.elements[1].instance_id

    overlap_scene = SpatialScene(overlap_model)
    cols = overlap_scene.collisions()
    assert len(cols) == 1
    assert {cols[0]["id_a"], cols[0]["id_b"]} == {"col_r00", "col_r01"}
    assert abs(cols[0]["overlap_volume_m3"] - 1.2) < 1e-3

    # 1b. Non-overlapping linear repeat: col_r01 occludes sightline aimed at target_id="col_r00"
    occlude_raw = _gene_dict(
        [
            _rect_box(
                "col",
                cx=0.0,
                cy=0.0,
                width=1.0,
                depth=1.0,
                z_base=0.0,
                height=3.0,
                category="column",
                repeat={"kind": "linear", "count": 2, "step": [3.0, 0.0, 0.0]},
            )
        ],
        name="Repeat Sightline Rig",
    )
    occlude_model = _compile_raw(occlude_raw)
    occlude_scene = SpatialScene(occlude_model)
    assert occlude_scene.collisions() == []
    sl = occlude_scene.sightline(origin=[6.0, 0.0, 1.5], target_id="col_r00")
    assert sl["visible"] is False
    assert sl["hit_id"] == "col_r01"
    assert abs(sl["hit_distance_m"] - 2.5) < 0.05

    # 1c. Same-source non-array composite (ribbed_skylight ribs + glass) shares instance_id, no self-clash
    composite_raw = _gene_dict(
        [
            {
                "id": "atrium_sky",
                "kind": "ribbed_skylight",
                "category": "skylight",
                "level": "L1",
                "material": "dark_steel",
                "glass_material": "glass",
                "style": "barrel_vault",
                "center_xy": [0.0, 0.0],
                "span_x": 6.0,
                "span_y": 8.0,
                "z_base": 4.0,
                "rise": 1.5,
                "rib_count": 3,
                "purlin_count": 3,
            }
        ],
        name="Composite Skylight Rig",
    )
    composite_model = _compile_raw(composite_raw)
    assert composite_model.errors == []
    assert len(composite_model.elements) >= 2
    assert {e.source_id for e in composite_model.elements} == {"atrium_sky"}
    assert len({e.instance_id for e in composite_model.elements}) == 1
    assert SpatialScene(composite_model).collisions() == []


def test_ray_origin_inside_solid_returns_zero_and_surface_not_false_positive() -> None:
    """2. Probe strictly inside solid returns 0.0m; probe flush on slab top measures real headroom."""
    raw = _gene_dict(
        [
            _rect_box(
                "floor_slab",
                cx=0.0,
                cy=0.0,
                width=10.0,
                depth=10.0,
                z_base=0.0,
                height=0.4,
                category="slab",
            ),
            _rect_box(
                "solid_core",
                cx=0.0,
                cy=0.0,
                width=2.0,
                depth=2.0,
                z_base=0.4,
                height=3.0,
                category="mass",
            ),
            _rect_box(
                "ceiling_slab",
                cx=0.0,
                cy=0.0,
                width=10.0,
                depth=10.0,
                z_base=3.4,
                height=0.3,
                category="slab",
            ),
        ],
        name="Inside Solid Probe Rig",
    )
    model = _compile_raw(raw)
    assert model.errors == []
    scene = SpatialScene(model)

    # Probe strictly inside solid_core -> clearance 0.0m, sightline visible=False & hit_distance_m=0.0
    clr_in = scene.clearance(points=[[0.0, 0.0, 1.5]], threshold_m=2.2)
    assert clr_in["min_clearance_m"] == 0.0
    assert clr_in["passes_threshold"] is False
    assert clr_in["overhead_id"] == "solid_core"

    sl_in = scene.sightline(origin=[0.0, 0.0, 1.5], target=[4.0, 0.0, 1.5])
    assert sl_in["visible"] is False
    assert sl_in["hit_distance_m"] == 0.0
    assert sl_in["hit_id"] == "solid_core"

    # Probe flush on top surface of floor_slab (z == 0.4) -> must NOT trigger inside-solid false positive
    clr_surface = scene.clearance(points=[[3.0, 0.0, 0.4]], threshold_m=2.2)
    assert clr_surface["passes_threshold"] is True
    assert clr_surface["overhead_id"] == "ceiling_slab"
    assert abs(clr_surface["min_clearance_m"] - 3.0) < 0.05


def test_thin_2mm_overlap_detection_and_high_precision_fsum() -> None:
    """3. Thin 2 mm overlap (0.008 m3) is detected accurately with 1e-4 m AABB tolerance and fsum."""
    raw = _gene_dict(
        [
            _rect_box("wall_a", cx=0.0, cy=0.0, width=2.0, depth=2.0, z_base=0.0, height=2.0, category="wall"),
            _rect_box("wall_b", cx=1.998, cy=0.0, width=2.0, depth=2.0, z_base=0.0, height=2.0, category="wall"),
        ],
        name="Thin 2mm Overlap Rig",
    )
    model = _compile_raw(raw)
    assert model.errors == []

    res = run_spatial_queries(model, collisions_only=True)
    assert res["collision_count"] == 1
    assert abs(res["total_overlap_volume_m3"] - 0.008) < 1e-4
    assert abs(res["collisions"][0]["overlap_volume_m3"] - 0.008) < 1e-4


def test_stair_real_tread_top_surface_clearance_sampling() -> None:
    """4. Straight stair samples real tread top surfaces (z=0.20m), catching 2.15m < 2.2m headroom."""
    raw = _gene_dict(
        [
            {
                "id": "stair_main",
                "kind": "stair",
                "category": "stair",
                "level": "L1",
                "material": "concrete",
                "style": "straight",
                "origin": [0.0, 0.0, 0.0],
                "direction_deg": 0.0,
                "total_rise": 2.0,
                "target_riser": 0.2,
                "tread_depth": 0.3,
                "width": 1.6,
            },
            # Positioned over step 0 (x=0.15, tread top z=0.20): soffit at z=2.35 -> 2.15m headroom
            _rect_box(
                "low_beam",
                cx=0.15,
                cy=0.0,
                width=0.4,
                depth=2.4,
                z_base=2.35,
                height=0.3,
                category="mass",
            ),
        ],
        name="Stair Real Tread Headroom Rig",
    )
    model = _compile_raw(raw)
    assert model.errors == []
    scene = SpatialScene(model)

    pts = scene.sample_stair_centerline("stair_main", sample_count=12)
    assert len(pts) == 10
    assert abs(pts[0][2] - 0.20) < 1e-4

    clr = scene.clearance(stair_id="stair_main", threshold_m=STAIR_CLEARANCE_MIN_M)
    assert clr["passes_threshold"] is False
    assert clr["overhead_id"] == "low_beam"
    assert abs(clr["min_clearance_m"] - 2.15) < 0.03


def test_off_origin_polygon_no_drift_and_undo_last_relative_code_file(tmp_path: Path) -> None:
    """5. Off-origin Polygon(..., align=None) stays pinned to world coords; undo_last resolves relative code_file."""
    # 5a. Off-origin polygon extrude
    poly_raw = _gene_dict(
        [
            {
                "id": "offset_pad",
                "kind": "extrude",
                "category": "slab",
                "level": "L1",
                "material": "warm_stone",
                "z_base": 0.0,
                "height": 1.5,
                "profile": {
                    "kind": "polygon",
                    "points": [[10.0, 10.0], [14.0, 10.0], [14.0, 12.0], [10.0, 12.0]],
                },
            }
        ],
        name="Off-Origin Polygon Rig",
    )
    poly_model = _compile_raw(poly_raw)
    assert poly_model.errors == []
    bb = poly_model.elements[0].bbox
    assert abs(bb["min"][0] - 10.0) < 1e-3
    assert abs(bb["max"][0] - 14.0) < 1e-3
    assert abs(bb["min"][1] - 10.0) < 1e-3
    assert abs(bb["max"][1] - 12.0) < 1e-3
    assert abs(bb["min"][2] - 0.0) < 1e-3
    assert abs(bb["max"][2] - 1.5) < 1e-3

    # 5b. undo_last with relative code_file
    proj = tmp_path / "undo_code_proj"
    parts_dir = proj / "parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    (parts_dir / "custom_pillar.py").write_text(
        "def build(params, bd):\n"
        "    return bd.Box(1.5, 1.5, 3.0).move(bd.Pos(0.0, 0.0, 1.5))\n",
        encoding="utf-8",
    )
    initial_raw = _gene_dict(
        [
            {
                "id": "custom_pillar",
                "kind": "custom_b123d",
                "category": "column",
                "level": "L1",
                "material": "concrete",
                "code_file": "parts/custom_pillar.py",
                "params": {},
            }
        ],
        name="Undo Relative Code File",
    )
    _write_project(proj, initial_raw)

    patch = PatchSpec(
        description="Add adjacent mass",
        upsert_elements=[_rect_box("side_mass", cx=5.0, cy=0.0, width=2.0, depth=2.0, height=2.0)],
    )
    applied = apply_patch(proj, patch)
    assert applied["status"] == "applied"
    assert len(load_raw_gene(proj)["elements"]) == 2

    undone = undo_last(proj)
    assert undone["status"] == "undone"
    restored_raw = load_raw_gene(proj)
    assert [e["id"] for e in restored_raw["elements"]] == ["custom_pillar"]
    restored_model = _compile_raw(restored_raw, base_dir=proj)
    assert restored_model.errors == []


# ---------------------------------------------------------------------------
# B. Step 2 Studio Engine, Physics Gate, HTTP/SSE & Relay (6 - 10)
# ---------------------------------------------------------------------------


def test_selection_grounding_and_system_prompt_contract(tmp_path: Path) -> None:
    """6. Selection grounding packs exact repeated-instance bbox, deduped source JSON, and neighbors."""
    proj = tmp_path / "selection_proj"
    raw = _gene_dict(
        [
            _rect_box(
                "col",
                cx=0.0,
                cy=0.0,
                width=0.6,
                depth=0.6,
                z_base=0.0,
                height=3.0,
                category="column",
                level="L1",
                repeat={"kind": "linear", "count": 2, "step": [4.0, 0.0, 0.0]},
            ),
            _rect_box(
                "near_wall",
                cx=5.0,
                cy=0.0,
                width=0.4,
                depth=3.0,
                z_base=0.0,
                height=3.0,
                category="wall",
                level="L1",
            ),
            _rect_box(
                "far_roof",
                cx=30.0,
                cy=30.0,
                width=4.0,
                depth=4.0,
                z_base=10.0,
                height=0.5,
                category="roof",
                level="L2",
            ),
        ],
        name="Selection Grounding Rig",
        levels=[
            {"id": "L1", "name": "Ground", "elevation": 0.0, "floor_to_floor": 4.0},
            {"id": "L2", "name": "Upper", "elevation": 10.0, "floor_to_floor": 4.0},
        ],
    )
    _write_project(proj, raw)

    ctx = pack_selection_context(proj, ["col_r01"])
    assert ctx["mode"] == "patch_existing"
    assert len(ctx["selected_instances"]) == 1
    inst = ctx["selected_instances"][0]
    assert inst["id"] == "col_r01"
    assert inst["source_id"] == "col"
    assert abs(inst["bbox"]["min"][0] - 3.7) < 1e-3
    assert abs(inst["bbox"]["max"][0] - 4.3) < 1e-3

    assert len(ctx["selected_source_elements"]) == 1
    src_el = ctx["selected_source_elements"][0]
    assert src_el["id"] == "col"
    assert src_el["repeat"]["kind"] == "linear"

    neighbor_ids = {n["id"] for n in ctx["neighbor_elements"]}
    assert "near_wall" in neighbor_ids
    assert "col_r00" not in neighbor_ids
    assert "col_r01" not in neighbor_ids
    assert "far_roof" not in neighbor_ids

    assert "Face.make_surface" in STUDIO_SYSTEM_PROMPT
    assert "Roger Maitland" in STUDIO_SYSTEM_PROMPT
    assert "ProfileSpec" in STUDIO_SYSTEM_PROMPT
    assert "VoidSpec" in STUDIO_SYSTEM_PROMPT


def test_evaluate_physics_gate_four_tiers() -> None:
    """7. Tiered physics gate covers minor soft warning, delta > 0.02, touched pair > 0.05, and stair < 2.2m."""
    # Tier 1: Minor seam overlap (0.008 m3 <= 0.02 m3) -> passed=True + soft_warnings non-empty
    seam_model = _compile_raw(
        _gene_dict(
            [
                _rect_box("w1", cx=0.0, cy=0.0, width=2.0, depth=2.0, height=2.0, category="wall"),
                _rect_box("w2", cx=1.998, cy=0.0, width=2.0, depth=2.0, height=2.0, category="wall"),
            ]
        )
    )
    gate_seam = evaluate_physics_gate(None, seam_model)
    assert gate_seam["passed"] is True
    assert gate_seam["hard_failures"] == []
    assert len(gate_seam["soft_warnings"]) > 0
    assert abs(gate_seam["total_overlap_volume_m3"] - 0.008) < 1e-4

    # Tier 2: Incremental overlap delta > 0.02 m3 (0.04 m3 added over clean baseline) -> passed=False
    before_clean = _compile_raw(
        _gene_dict([_rect_box("w1", cx=0.0, cy=0.0, width=2.0, depth=2.0, height=2.0, category="wall")])
    )
    after_delta = _compile_raw(
        _gene_dict(
            [
                _rect_box("w1", cx=0.0, cy=0.0, width=2.0, depth=2.0, height=2.0, category="wall"),
                # 0.01 m * 2.0 m * 2.0 m = 0.04 m3 (> 0.02, <= 0.05)
                _rect_box("w2", cx=1.99, cy=0.0, width=2.0, depth=2.0, height=2.0, category="wall"),
            ]
        )
    )
    gate_delta = evaluate_physics_gate(before_clean, after_delta, touched_source_ids={"w2"})
    assert gate_delta["passed"] is False
    assert gate_delta["delta_overlap_volume_m3"] > DELTA_OVERLAP_HARD_LIMIT

    # Tier 3: Touched pair > 0.05 m3 even with delta == 0.0 and total <= 0.12 -> passed=False
    # 0.02 m * 2.0 m * 2.0 m = 0.08 m3 (> 0.05, <= 0.12)
    existing_pair_raw = _gene_dict(
        [
            _rect_box("p1", cx=0.0, cy=0.0, width=2.0, depth=2.0, height=2.0),
            _rect_box("p2", cx=1.98, cy=0.0, width=2.0, depth=2.0, height=2.0),
        ]
    )
    before_pair = _compile_raw(existing_pair_raw)
    after_pair = _compile_raw(existing_pair_raw)
    gate_pair = evaluate_physics_gate(before_pair, after_pair, touched_source_ids={"p2"})
    assert gate_pair["passed"] is False
    assert gate_pair["delta_overlap_volume_m3"] == 0.0
    assert gate_pair["total_overlap_volume_m3"] > TOUCHED_PAIR_HARD_LIMIT

    # Tier 4: Stair headroom < 2.2 m (zero collisions) -> passed=False
    low_stair_model = _compile_raw(
        _gene_dict(
            [
                {
                    "id": "st_low",
                    "kind": "stair",
                    "category": "stair",
                    "level": "L1",
                    "material": "concrete",
                    "style": "straight",
                    "origin": [0.0, 0.0, 0.0],
                    "direction_deg": 0.0,
                    "total_rise": 2.0,
                    "target_riser": 0.2,
                    "tread_depth": 0.3,
                    "width": 1.6,
                },
                _rect_box("soffit", cx=0.15, cy=0.0, width=0.4, depth=2.4, z_base=2.35, height=0.3),
            ]
        )
    )
    gate_stair = evaluate_physics_gate(None, low_stair_model)
    assert gate_stair["passed"] is False
    assert gate_stair["collision_count"] == 0
    assert any("headroom" in msg for msg in gate_stair["hard_failures"])


def test_studio_controller_mock_silent_self_repair_and_exhaustion_preserves_disk(tmp_path: Path) -> None:
    """8. Empty project 0->N succeeds after 1 silent repair; exhausted retries leave disk byte-identical."""
    proj = tmp_path / "studio_repair_proj"
    init_project(name="Empty Studio", project_dir=proj)

    bad_full_gene = _gene_dict(
        [
            _rect_box("pav_a", cx=0.0, cy=0.0, width=2.0, depth=2.0, height=3.0),
            # Overlaps pav_a by 1.0 * 2.0 * 3.0 = 6.0 m3
            _rect_box("pav_b", cx=1.0, cy=0.0, width=2.0, depth=2.0, height=3.0),
        ],
        name="Empty Studio",
    )
    good_full_gene = _gene_dict(
        [
            _rect_box("pav_a", cx=0.0, cy=0.0, width=2.0, depth=2.0, height=3.0),
            _rect_box("pav_b", cx=4.0, cy=0.0, width=2.0, depth=2.0, height=3.0),
        ],
        name="Empty Studio",
    )

    def _repair_responder(_sys_p: str, usr_p: str) -> dict[str, Any]:
        if "Collision gate failed" in usr_p:
            assert "pav_a" in usr_p and "pav_b" in usr_p
            assert "Your Previous Candidate JSON" in usr_p
            assert '"center":[1.0,0.0]' in usr_p or '"center": [1.0, 0.0]' in usr_p
            return good_full_gene
        return bad_full_gene

    backend_ok = MockBackend(_repair_responder)
    ctrl_ok = StudioController(proj, backend=backend_ok, max_repairs=2)
    res_ok = ctrl_ok.edit("Generate two non-overlapping pavilions")

    assert res_ok["status"] == "applied"
    assert res_ok["committed"] is True
    assert res_ok["repairs_used"] == 1
    assert res_ok["attempts"] == 2
    assert len(backend_ok.calls) == 2
    assert len(list(history_dir(proj).glob("snapshot_*.json"))) == 1
    saved_ids = [e["id"] for e in load_raw_gene(proj)["elements"]]
    assert saved_ids == ["pav_a", "pav_b"]

    # Scenario 2: Exhaust all 3 rounds (initial + 2 repairs) with bad JSON / colliding patches
    before_bytes = gene_path(proj).read_bytes()
    bad_patch = {
        "description": "Invalid colliding wing",
        "upsert_elements": [_rect_box("bad_wing", cx=0.5, cy=0.0, width=2.0, depth=2.0, height=3.0)],
    }
    backend_fail = MockBackend(["not valid json at all", bad_patch, bad_patch])
    ctrl_fail = StudioController(proj, backend=backend_fail, max_repairs=2)
    res_fail = ctrl_fail.edit("Add colliding wing")

    assert res_fail["status"] == "failed"
    assert res_fail["committed"] is False
    assert res_fail["attempts"] == 3
    assert len(res_fail["failures"]) > 0
    assert gene_path(proj).read_bytes() == before_bytes


def test_auto_select_backend_priority_and_relay_roundtrip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """9. auto_select_backend env priority & RelayBackend prompt/needs_repair/applied closed loop."""
    # 9a. Env & CLI priority (100% offline, never invokes external network/CLI)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("ARCHFORGE_CLI", raising=False)
    monkeypatch.setattr("archforge.studio.shutil.which", lambda _name: None)
    assert isinstance(auto_select_backend(), RelayBackend)

    monkeypatch.setattr("archforge.studio.shutil.which", lambda name: "/usr/bin/agy" if name == "agy" else None)
    cli_auto = auto_select_backend()
    assert isinstance(cli_auto, CliAgentBackend)
    assert cli_auto.cli_name == "agy"

    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:11434/v1")
    local_oai = auto_select_backend()
    assert isinstance(local_oai, OpenAICompatibleBackend)

    monkeypatch.setenv("GEMINI_API_KEY", "offline-test-gemini-key")
    gem = auto_select_backend()
    assert isinstance(gem, GeminiBackend)

    # 9b. RelayBackend roundtrip
    proj = tmp_path / "relay_proj"
    relay_dir = tmp_path / "relay_out"
    _write_project(proj, _gene_dict([_rect_box("core", cx=0.0, cy=0.0, width=2.0, depth=2.0, height=3.0)]))

    ctrl = StudioController(proj, backend=RelayBackend(), relay_dir=relay_dir)
    r_prompt = ctrl.edit("Add an annex to the east", selected_ids=["core"])
    assert r_prompt["status"] == "relay_prompt"
    assert r_prompt["relay_file"] is not None
    prompt_file = Path(r_prompt["relay_file"])
    assert prompt_file.exists()
    assert prompt_file.name == "studio_prompt.md"
    assert "Add an annex to the east" in prompt_file.read_text(encoding="utf-8")

    before_bytes = gene_path(proj).read_bytes()
    colliding_manual = {
        "description": "Colliding annex",
        "upsert_elements": [_rect_box("annex", cx=0.5, cy=0.0, width=2.0, depth=2.0, height=3.0)],
    }
    r_bad = ctrl.edit("Add an annex to the east", manual_json=colliding_manual)
    assert r_bad["status"] == "needs_repair"
    assert r_bad["committed"] is False
    assert "repair_prompt" in r_bad and "Collision gate failed" in r_bad["repair_prompt"]
    assert gene_path(proj).read_bytes() == before_bytes

    valid_manual = {
        "description": "Valid east annex",
        "upsert_elements": [_rect_box("annex", cx=4.0, cy=0.0, width=2.0, depth=2.0, height=3.0)],
    }
    r_good = ctrl.edit("Add an annex to the east", manual_json=valid_manual)
    assert r_good["status"] == "applied"
    assert r_good["committed"] is True
    assert [e["id"] for e in load_raw_gene(proj)["elements"]] == ["core", "annex"]


def test_studio_http_sse_undo_and_offline_html_purity(tmp_path: Path) -> None:
    """10. SandboxWatchServer Studio HTTP/SSE + Undo closed loop and 100% pure offline HTML export."""
    proj = tmp_path / "http_studio_proj"
    gpath = _write_project(
        proj,
        _gene_dict([_rect_box("base_box", cx=0.0, cy=0.0, width=2.0, depth=2.0, height=3.0)]),
    )

    bad_patch = {
        "description": "Colliding wing",
        "upsert_elements": [_rect_box("wing", cx=0.5, cy=0.0, width=2.0, depth=2.0, height=3.0)],
    }
    good_patch = {
        "description": "Clean wing",
        "upsert_elements": [_rect_box("wing", cx=4.5, cy=0.0, width=2.0, depth=2.0, height=3.0)],
    }
    ctrl = StudioController(proj, backend=MockBackend([bad_patch, good_patch]), max_repairs=2)

    srv = SandboxWatchServer(
        [gpath],
        port=0,
        debounce_sec=0.05,
        poll_interval_sec=0.02,
        studio_controller=ctrl,
    )
    srv.start_background()

    sse_events: list[tuple[str, dict[str, Any]]] = []
    sse_lock = threading.Lock()
    sse_connected = threading.Event()
    sse_stop = threading.Event()
    sse_conn = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=0.5)

    def _sse_reader() -> None:
        try:
            sse_conn.request("GET", "/events")
            resp = sse_conn.getresponse()
            ev_name = "message"
            while not sse_stop.is_set():
                try:
                    raw_line = resp.fp.readline()
                except socket.timeout:
                    continue
                except OSError:
                    break
                if not raw_line:
                    break
                line = raw_line.decode("utf-8", errors="replace").strip()
                if line.startswith("event:"):
                    ev_name = line.split(":", 1)[1].strip()
                elif line.startswith("data:"):
                    payload_str = line.split(":", 1)[1].strip()
                    try:
                        payload = json.loads(payload_str)
                    except json.JSONDecodeError:
                        payload = {"raw": payload_str}
                    with sse_lock:
                        sse_events.append((ev_name, payload))
                    if ev_name == "connected":
                        sse_connected.set()
        except Exception:
            pass

    reader_thread = threading.Thread(target=_sse_reader, daemon=True)
    reader_thread.start()

    try:
        assert sse_connected.wait(timeout=5.0), "SSE client failed to connect"

        # GET /api/studio/status
        code, st = _http_json(srv.port, "GET", "/api/studio/status")
        assert code == 200
        assert st["status"] == "ok"
        assert st["provider"] == "mock"

        # POST /api/studio/selection -> persisted to .archforge/studio_selection.json
        code, sel = _http_json(srv.port, "POST", "/api/studio/selection", {"selected_ids": ["base_box"]})
        assert code == 200
        assert sel["selected_ids"] == ["base_box"]
        sel_file = proj / SELECTION_REL_PATH
        assert sel_file.exists()
        assert json.loads(sel_file.read_text(encoding="utf-8"))["selected_ids"] == ["base_box"]

        # POST /api/studio/edit -> triggers silent repair & SSE studio_status + model_update
        code, edit_res = _http_json(
            srv.port,
            "POST",
            "/api/studio/edit",
            {"instruction": "Add an east wing", "selected_ids": ["base_box"]},
        )
        assert code == 200
        assert edit_res["status"] == "applied"
        assert edit_res["committed"] is True
        assert edit_res["repairs_used"] == 1

        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            with sse_lock:
                has_update = any(ev == "model_update" for ev, _ in sse_events)
                stages = {d.get("stage") for ev, d in sse_events if ev == "studio_status"}
            if has_update and {"generating", "repairing", "applied"}.issubset(stages):
                break
            time.sleep(0.05)

        with sse_lock:
            stages = {d.get("stage") for ev, d in sse_events if ev == "studio_status"}
            update_versions_before_undo = [
                int(d.get("version", 0)) for ev, d in sse_events if ev == "model_update"
            ]
        assert {"generating", "repairing", "applied"}.issubset(stages)
        assert len(update_versions_before_undo) >= 1
        max_ver_before_undo = max(update_versions_before_undo)

        # POST /api/studio/undo -> restores previous snapshot & pushes newer model_update
        code, undo_res = _http_json(srv.port, "POST", "/api/studio/undo", {})
        assert code == 200
        assert undo_res["status"] == "undone"
        assert [e["id"] for e in load_raw_gene(proj)["elements"]] == ["base_box"]

        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            with sse_lock:
                newer = [
                    int(d.get("version", 0))
                    for ev, d in sse_events
                    if ev == "model_update" and int(d.get("version", 0)) > max_ver_before_undo
                ]
            if newer:
                break
            time.sleep(0.05)
        assert newer, "Expected SSE model_update with incremented version after /api/studio/undo"

        # GET / in Studio mode contains Studio UI dock & API endpoint
        code, studio_html = _http_text(srv.port, "/")
        assert code == 200
        assert "studio-dock" in studio_html
        assert "/api/studio/edit" in studio_html
    finally:
        sse_stop.set()
        try:
            sse_conn.close()
        except Exception:
            pass
        srv.shutdown()
        reader_thread.join(timeout=2.0)

    # Static offline HTML export must be 100% pure (zero Studio contamination)
    offline_model = _compile_raw(load_raw_gene(proj), base_dir=proj)
    offline_html, _ = build_sandbox_html(offline_model)
    for forbidden in ("/api/studio/", "studio-dock", "studio_mode", "__STUDIO_INJECT__"):
        assert forbidden not in offline_html, f"Offline HTML leaked Studio marker: {forbidden}"


# ---------------------------------------------------------------------------
# C. Step 3 ArchforgeMCPServer JSON-RPC 2.0 Integration (11)
# ---------------------------------------------------------------------------


def test_mcp_server_jsonrpc_all_five_tools(tmp_path: Path) -> None:
    """11. ArchforgeMCPServer JSON-RPC 2.0 handshake, tools/list, and all 5 tools with physics court."""
    proj = tmp_path / "mcp_proj"
    _write_project(proj, _gene_dict([_rect_box("base_box", cx=0.0, cy=0.0, width=2.0, depth=2.0, height=3.0)]))

    # Persist real-time Studio selection on disk for cross-process MCP read
    StudioController(proj, backend=RelayBackend()).set_selection(["base_box"])

    mcp = ArchforgeMCPServer(proj)

    # 1. initialize
    init_resp = mcp.handle_message({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init_resp is not None
    assert init_resp["jsonrpc"] == "2.0"
    assert init_resp["id"] == 1
    assert "protocolVersion" in init_resp["result"]
    assert "tools" in init_resp["result"]["capabilities"]
    assert init_resp["result"]["serverInfo"]["name"] == "archforge"

    # 2. notifications/initialized -> None (no response)
    notif_resp = mcp.handle_message({"jsonrpc": "2.0", "method": "notifications/initialized"})
    assert notif_resp is None

    # 3. tools/list -> exact 7 tools (including schema + pending-edit inbox)
    list_resp = mcp.handle_message({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
    assert list_resp is not None
    tool_names = {t["name"] for t in list_resp["result"]["tools"]}
    assert tool_names == {
        "archforge_get_schema",
        "archforge_get_selection",
        "archforge_get_pending_edit",
        "archforge_inspect",
        "archforge_query_physics",
        "archforge_apply_patch",
        "archforge_undo",
    }

    def _call_tool(req_id: int, name: str, arguments: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
        resp = mcp.handle_message(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "method": "tools/call",
                "params": {"name": name, "arguments": arguments},
            }
        )
        assert resp is not None
        result = resp["result"]
        assert isinstance(result["content"], list) and result["content"][0]["type"] == "text"
        return bool(result["isError"]), json.loads(result["content"][0]["text"])

    # 3b. archforge_get_schema -> returns compact schema cheat-sheet & B-Rep rules
    is_err, schema_data = _call_tool(20, "archforge_get_schema", {})
    assert is_err is False
    assert "ProfileSpec" in schema_data["schema_guide"]
    assert "custom_b123d" in schema_data["schema_guide"]
    assert "Face.make_surface" in schema_data["system_rules"]

    # 4. archforge_get_selection
    is_err, sel_data = _call_tool(3, "archforge_get_selection", {})
    assert is_err is False
    selected_ids = (
        sel_data.get("selected_ids")
        or sel_data.get("selection", {}).get("selected_ids")
        or [el.get("id") for el in sel_data.get("selected_instances", [])]
    )
    assert "base_box" in selected_ids

    # 5. archforge_inspect
    is_err, inspect_data = _call_tool(4, "archforge_inspect", {"section": "elements"})
    assert is_err is False
    elements = inspect_data.get("elements") or []
    assert any(el.get("id") == "base_box" for el in elements)

    # 6. archforge_query_physics
    is_err, phys_data = _call_tool(5, "archforge_query_physics", {"collisions_only": True})
    assert is_err is False
    assert phys_data["collision_count"] == 0
    assert phys_data["total_overlap_volume_m3"] == 0.0
    assert "stair_clearances" in phys_data

    # 7. archforge_apply_patch (colliding -> isError=True, disk untouched)
    before_bytes = gene_path(proj).read_bytes()
    bad_patch = {
        "description": "Colliding block",
        "upsert_elements": [_rect_box("bad_block", cx=0.5, cy=0.0, width=2.0, depth=2.0, height=3.0)],
    }
    is_err, bad_res = _call_tool(6, "archforge_apply_patch", {"patch": bad_patch, "instruction": "Add block"})
    assert is_err is True
    assert bad_res.get("committed") is False
    assert gene_path(proj).read_bytes() == before_bytes

    # 8. archforge_apply_patch (valid -> isError=False, atomic write)
    good_patch = {
        "description": "Clean block",
        "upsert_elements": [_rect_box("good_block", cx=5.0, cy=0.0, width=2.0, depth=2.0, height=3.0)],
    }
    is_err, good_res = _call_tool(7, "archforge_apply_patch", {"patch": good_patch, "instruction": "Add block"})
    assert is_err is False
    assert good_res.get("committed") is True
    assert [e["id"] for e in load_raw_gene(proj)["elements"]] == ["base_box", "good_block"]

    # 9. archforge_undo -> restores previous snapshot
    is_err, undo_data = _call_tool(8, "archforge_undo", {})
    assert is_err is False
    assert undo_data.get("status") == "undone"
    assert [e["id"] for e in load_raw_gene(proj)["elements"]] == ["base_box"]


def test_studio_in_memory_config_and_mcp_inbox_flow(tmp_path: Path) -> None:
    """12. In-memory /api/studio/config never persists keys; browser inbox -> MCP apply auto-resolves."""
    proj = tmp_path / "mcp_inbox_proj"
    gpath = _write_project(
        proj,
        _gene_dict([_rect_box("base_box", cx=0.0, cy=0.0, width=2.0, depth=2.0, height=3.0)]),
    )
    ctrl = StudioController(proj, backend=RelayBackend())
    srv = SandboxWatchServer([gpath], port=0, debounce_sec=0.05, poll_interval_sec=0.02, studio_controller=ctrl)
    srv.start_background()
    secret_key = "SUPER-SECRET-IN-MEMORY-ONLY-KEY"
    try:
        # Initial keyless state is MCP Companion Mode with ready-to-copy mcp_config
        code, st0 = _http_json(srv.port, "GET", "/api/studio/status")
        assert code == 200
        assert st0["direct_connected"] is False
        assert "archforge" in st0["mcp_config"]["mcpServers"]

        # Switch to Gemini in-memory via POST /api/studio/config -> secret NEVER persisted or returned
        code, st1 = _http_json(
            srv.port,
            "POST",
            "/api/studio/config",
            {"provider": "gemini", "api_key": secret_key, "model": "gemini-2.5-flash"},
        )
        assert code == 200
        assert st1["direct_connected"] is True
        assert st1["provider"] == "gemini"
        assert secret_key not in json.dumps(st1)
        for fp in proj.rglob("*"):
            if fp.is_file():
                assert secret_key not in fp.read_text(encoding="utf-8", errors="ignore")

        # Switch to keyless localhost Ollama works without API key
        code, st_ollama = _http_json(
            srv.port,
            "POST",
            "/api/studio/config",
            {"provider": "openai", "base_url": "http://localhost:11434/v1", "model": "qwen2.5-coder"},
        )
        assert code == 200
        assert st_ollama["direct_connected"] is True
        assert st_ollama["provider"] == "openai"

        # Switch back to MCP mode
        code, st2 = _http_json(srv.port, "POST", "/api/studio/config", {"provider": "mcp"})
        assert code == 200
        assert st2["direct_connected"] is False

        # Queue an edit from the browser into .archforge/studio_inbox.json
        code, q_res = _http_json(
            srv.port,
            "POST",
            "/api/studio/inbox",
            {"instruction": "Add an east pavilion 5m away", "selected_ids": ["base_box"]},
        )
        assert code == 200
        assert q_res["status"] == "queued"
        assert q_res["pending_edit"]["instruction"] == "Add an east pavilion 5m away"

        # External MCP server picks up pending edit + packed context + schema guide
        mcp = ArchforgeMCPServer(proj)
        resp = mcp.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 101,
                "method": "tools/call",
                "params": {"name": "archforge_get_pending_edit", "arguments": {"wait_sec": 0}},
            }
        )
        assert resp is not None and resp["result"]["isError"] is False
        pending_payload = json.loads(resp["result"]["content"][0]["text"])
        assert pending_payload["has_pending"] is True
        assert pending_payload["pending_edit"]["selected_ids"] == ["base_box"]
        assert pending_payload["context"]["selected_source_elements"][0]["id"] == "base_box"
        assert "ProfileSpec" in pending_payload["schema_guide"]

        # External MCP server applies valid patch -> auto-resolves inbox
        good_patch = {
            "description": "Add east pavilion",
            "upsert_elements": [_rect_box("east_pav", cx=5.0, cy=0.0, width=2.0, depth=2.0, height=3.0)],
        }
        apply_resp = mcp.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 102,
                "method": "tools/call",
                "params": {"name": "archforge_apply_patch", "arguments": {"patch": good_patch}},
            }
        )
        assert apply_resp is not None and apply_resp["result"]["isError"] is False

        # Studio HTTP status immediately reflects resolved inbox
        code, st_after = _http_json(srv.port, "GET", "/api/studio/status")
        assert code == 200
        assert st_after["pending_edit"] is None
        assert st_after["stage"] == "idle"
    finally:
        srv.shutdown()


def test_cli_agent_backend_allowlist_and_mock_subprocess(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """13. CliAgentBackend enforces strict CLI allowlist and drives StudioController via mocked subprocess."""
    import subprocess

    for bad_cli in ("bash", "powershell", "cmd", "python", "agy && whoami"):
        with pytest.raises(ValueError, match="Unsupported CLI"):
            CliAgentBackend(cli_name=bad_cli)

    monkeypatch.setattr(
        "archforge.studio.shutil.which",
        lambda name: f"/fake/bin/{name}" if name in ("agy", "claude", "gemini", "codex") else None,
    )
    captured: list[dict[str, Any]] = []
    good_patch = {
        "description": "Add east pavilion via CLI",
        "upsert_elements": [_rect_box("cli_pav", cx=5.0, cy=0.0, width=2.0, depth=2.0, height=3.0)],
    }

    def _fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        captured.append({"cmd": cmd, "input": kwargs.get("input"), "shell": kwargs.get("shell")})
        return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(good_patch), stderr="")

    monkeypatch.setattr("archforge.studio.subprocess.run", _fake_run)

    proj = tmp_path / "cli_studio_proj"
    _write_project(proj, _gene_dict([_rect_box("base_box", cx=0.0, cy=0.0, width=2.0, depth=2.0, height=3.0)]))

    # Verify agy uses -p prompt argument (stdin=DEVNULL) + --disable-slash-commands + shell=False
    agy_backend = CliAgentBackend(cli_name="agy", model="gemini-4-neon-low")
    ctrl = StudioController(proj, backend=agy_backend, max_repairs=1)
    res = ctrl.edit("Add east pavilion", selected_ids=["base_box"])
    assert res["status"] == "applied"
    assert res["committed"] is True
    assert [e["id"] for e in load_raw_gene(proj)["elements"]] == ["base_box", "cli_pav"]
    assert captured[-1]["shell"] is False
    assert captured[-1]["input"] is None
    assert "--disable-slash-commands" in captured[-1]["cmd"]
    assert "--effort" in captured[-1]["cmd"] and "low" in captured[-1]["cmd"]
    assert "--model" in captured[-1]["cmd"] and "gemini-4-neon-low" in captured[-1]["cmd"]

    # Verify repair prompts escalate agy --effort to medium
    agy_backend.generate("SYS", "## Deterministic B-Rep Physics Verification FAILED\nCollision")
    assert "--effort" in captured[-1]["cmd"] and "medium" in captured[-1]["cmd"]

    # Verify CLI timeout fails fast in 1 attempt instead of burning max_repairs retries
    timeout_calls = 0

    def _timeout_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        nonlocal timeout_calls
        timeout_calls += 1
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=240)

    monkeypatch.setattr("archforge.studio.subprocess.run", _timeout_run)
    ctrl_to = StudioController(proj, backend=CliAgentBackend(cli_name="agy"), max_repairs=2)
    res_to = ctrl_to.edit("Trigger timeout")
    assert res_to["status"] == "failed"
    assert res_to["attempts"] == 1
    assert timeout_calls == 1
    assert "timed out after 240s" in res_to["error"]
    monkeypatch.setattr("archforge.studio.subprocess.run", _fake_run)

    # Verify claude disables tools and passes prompt via stdin
    claude_backend = CliAgentBackend(cli_name="claude")
    out_claude = claude_backend.generate("SYS", "USR")
    assert "cli_pav" in out_claude
    assert "--tools" in captured[-1]["cmd"] and "" in captured[-1]["cmd"]
    assert captured[-1]["input"] is not None and "USR" in captured[-1]["input"]

    # Verify HTTP /api/studio/config rejects non-allowlisted CLI with HTTP 400
    import urllib.error

    gpath = gene_path(proj)
    srv = SandboxWatchServer([gpath], port=0, debounce_sec=0.05, poll_interval_sec=0.02, studio_controller=ctrl)
    srv.start_background()
    try:
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            _http_json(srv.port, "POST", "/api/studio/config", {"provider": "cli", "cli_name": "powershell"})
        assert exc_info.value.code == 400
        code_ok, st_ok = _http_json(srv.port, "POST", "/api/studio/config", {"provider": "cli", "cli_name": "agy"})
        assert code_ok == 200
        assert st_ok["provider"] == "cli"
        assert st_ok["cli_name"] == "agy"
        assert st_ok["direct_connected"] is True
    finally:
        srv.shutdown()


def test_studio_export_html_step_glb_and_clear_undo(tmp_path: Path) -> None:
    """14. Browser /api/studio/export returns pure HTML, valid STEP, and GLB; /api/studio/clear saves Undo snapshot."""
    import urllib.error

    proj = tmp_path / "export_clear_proj"
    gpath = _write_project(
        proj,
        _gene_dict([_rect_box("pav_core", cx=0.0, cy=0.0, width=3.0, depth=2.5, height=3.2)], name="Export Demo"),
    )
    ctrl = StudioController(proj, backend=RelayBackend())
    srv = SandboxWatchServer([gpath], port=0, debounce_sec=0.05, poll_interval_sec=0.02, studio_controller=ctrl)
    srv.start_background()
    try:
        # 1. Offline pure HTML export (zero Studio contamination)
        with urllib.request.urlopen(f"http://127.0.0.1:{srv.port}/api/studio/export?format=html", timeout=15) as resp:
            assert resp.status == 200
            assert "attachment;" in (resp.headers.get("Content-Disposition") or "")
            html_txt = resp.read().decode("utf-8")
        for forbidden in ("/api/studio/", "studio-dock", "studio_mode", "__STUDIO_INJECT__", "Connect AI"):
            assert forbidden not in html_txt

        # 2. Lossless ISO-10303-21 STEP B-Rep CAD export
        with urllib.request.urlopen(f"http://127.0.0.1:{srv.port}/api/studio/export?format=step", timeout=15) as resp:
            assert resp.status == 200
            step_bytes = resp.read()
        assert step_bytes.startswith(b"ISO-10303-21;")
        assert b"END-ISO-10303-21;" in step_bytes

        # 3. Universal glTF 2.0 binary (.glb) export
        with urllib.request.urlopen(f"http://127.0.0.1:{srv.port}/api/studio/export?format=glb", timeout=15) as resp:
            assert resp.status == 200
            glb_bytes = resp.read()
        assert glb_bytes[:4] == b"glTF"

        # 4. Clear canvas -> empties model cleanly & saves Undo snapshot
        code_clr, clr_res = _http_json(srv.port, "POST", "/api/studio/clear", {})
        assert code_clr == 200
        assert clr_res["status"] == "cleared"
        assert load_raw_gene(proj)["elements"] == []

        # Exporting empty canvas returns HTTP 400
        with pytest.raises(urllib.error.HTTPError) as exc_empty:
            urllib.request.urlopen(f"http://127.0.0.1:{srv.port}/api/studio/export?format=step", timeout=10)
        assert exc_empty.value.code == 400

        # 5. Undo restores the cleared model cleanly
        code_undo, undo_res = _http_json(srv.port, "POST", "/api/studio/undo", {})
        assert code_undo == 200
        assert undo_res["status"] == "undone"
        assert [e["id"] for e in load_raw_gene(proj)["elements"]] == ["pav_core"]
    finally:
        srv.shutdown()
