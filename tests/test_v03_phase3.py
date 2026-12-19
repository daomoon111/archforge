"""Regression and feature tests for v0.3 Phase 3 friction-elimination upgrades."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from archforge.compiler import clear_compile_cache, compile_gene
from archforge.schema import parse_design_gene
from archforge.spatial_query import run_spatial_queries


def test_schema_friction_fixes_round1_traps() -> None:
    """All 3 Round 1 Group B zero-shot Pydantic traps must parse and compile cleanly."""
    raw = {
        "name": "phase3_schema_traps",
        "units": "m",
        "levels": [
            {"id": "L1", "name": "Ground", "elevation": 0.0, "floor_to_floor": 4.0},
            {"id": "ROOF", "name": "Roof", "elevation": 4.0, "floor_to_floor": 0.0},
        ],
        "elements": [
            {
                "id": "sliced_plates",
                "kind": "floor_slicer",
                "category": "slab",
                "level": "L1",
                "material": "concrete",
                "outer_mass": {
                    "kind": "loft",
                    "sections": [
                        {
                            "z": 0.0,
                            "profile": {
                                "kind": "rounded_rectangle",
                                "width": 10.0,
                                "depth": 10.0,
                                "corner_radius": 1.5,
                            },
                            "twist_deg": 0.0,
                        },
                        {
                            "z": 8.0,
                            "profile": {
                                "kind": "rounded_rectangle",
                                "width": 8.0,
                                "depth": 8.0,
                                "radius": 1.2,
                            },
                            "twist_deg": 30.0,
                        },
                    ],
                },
                "void_masses": [
                    {
                        "kind": "extrude",
                        "profile": {"kind": "circle", "radius": 1.5, "center": [0.0, 0.0, 0.0]},
                        "z_base": -0.5,
                        "height": 9.0,
                    }
                ],
                "elevations": [0.0, 4.0],
                "slab_thickness": 0.3,
            },
            {
                "id": "curved_screen_3d_pts",
                "kind": "light_screen",
                "category": "wall",
                "level": "L1",
                "material": "oak_wood",
                "mount": "curved",
                "pattern": "vertical_louvers",
                "path_points": [[-2.0, 6.0, 0.0], [0.0, 6.5, 0.0], [2.0, 6.0, 0.0]],
                "z_base": 0.0,
                "height": 2.4,
                "spacing": 0.4,
                "gradient_mode": "none",
            },
        ],
    }

    gene = parse_design_gene(raw)
    assert gene.levels[1].floor_to_floor == 0.0
    clear_compile_cache()
    model = compile_gene(gene, use_cache=False)
    assert len(model.errors) == 0
    assert len(model.elements) >= 3
    assert all(e.volume > 0 for e in model.elements)


def test_repeat_linear_grid_polar_and_cache() -> None:
    """Universal `repeat` expands linear, grid (with exclude), and polar arrays and hits cache."""
    raw = {
        "name": "phase3_repeat_arrays",
        "units": "m",
        "levels": [{"id": "L1", "name": "Ground", "elevation": 0.0, "floor_to_floor": 4.0}],
        "elements": [
            {
                "id": "col_grid",
                "kind": "extrude",
                "category": "column",
                "level": "L1",
                "material": "warm_stone",
                "profile": {"kind": "rectangle", "width": 0.4, "depth": 0.4, "center": [0.0, 0.0]},
                "z_base": 0.0,
                "height": 3.5,
                "repeat": {
                    "kind": "grid",
                    "xs": [-4.0, 0.0, 4.0],
                    "ys": [-4.0, 4.0],
                    "exclude": [[0.0, -4.0]],
                },
            },
            {
                "id": "fin_polar",
                "kind": "extrude",
                "category": "mass",
                "level": "L1",
                "material": "bronze",
                "profile": {"kind": "rectangle", "width": 0.15, "depth": 0.35, "center": [6.0, 0.0]},
                "z_base": 0.0,
                "height": 3.5,
                "repeat": {"kind": "polar", "count": 4, "center_xy": [0.0, 0.0]},
            },
            {
                "id": "baffle_linear",
                "kind": "extrude",
                "category": "mass",
                "level": "L1",
                "material": "oak_wood",
                "profile": {"kind": "rectangle", "width": 0.1, "depth": 1.0, "center": [-1.0, 0.0]},
                "z_base": 3.0,
                "height": 0.4,
                "repeat": {"kind": "linear", "count": 3, "step": [1.0, 0.0, 0.0]},
            },
        ],
    }

    gene = parse_design_gene(raw)
    clear_compile_cache()
    m1 = compile_gene(gene, use_cache=True)
    assert len(m1.errors) == 0
    # 5 grid cols (6 - 1 excluded) + 4 polar fins + 3 linear baffles = 12 compiled elements
    assert len(m1.elements) == 12
    assert m1.metrics["cache_misses"] == 3
    assert m1.metrics["cache_hits"] == 0

    # Verify excluded south-center column (0, -4) is absent
    col_centers = [
        (round(0.5 * (e.bbox["min"][0] + e.bbox["max"][0]), 2), round(0.5 * (e.bbox["min"][1] + e.bbox["max"][1]), 2))
        for e in m1.elements
        if e.source_id == "col_grid"
    ]
    assert (0.0, -4.0) not in col_centers
    assert (0.0, 4.0) in col_centers

    # Second compile hits element-level LRU cache for all 3 source elements
    m2 = compile_gene(gene, use_cache=True)
    assert len(m2.elements) == 12
    assert m2.metrics["cache_hits"] == 3
    assert m2.metrics["cache_misses"] == 0


def test_escape_hatch_persistent_worker_list_return_and_timeout_isolation() -> None:
    """Persistent worker handles list[Shape] return, isolates timeout crash, and stays fast across multiple nodes."""
    raw = {
        "name": "phase3_escape_hatch",
        "units": "m",
        "levels": [{"id": "L1", "name": "Ground", "elevation": 0.0, "floor_to_floor": 4.0}],
        "elements": [
            {
                "id": "custom_list_solids",
                "kind": "custom_b123d",
                "category": "mass",
                "level": "L1",
                "material": "concrete",
                "timeout_sec": 10.0,
                "code": (
                    "def build(params, bd):\n"
                    "    a = bd.Box(1.0, 1.0, 1.0).translate((-2.0, 0.0, 0.5))\n"
                    "    b = bd.Box(1.0, 1.0, 1.0).translate((2.0, 0.0, 0.5))\n"
                    "    return [a, b]\n"
                ),
            },
            {
                "id": "custom_timeout",
                "kind": "custom_b123d",
                "category": "mass",
                "level": "L1",
                "material": "concrete",
                "timeout_sec": 0.6,
                "code": "def build(params, bd):\n    while True:\n        pass\n",
            },
            {
                "id": "custom_after_timeout",
                "kind": "custom_b123d",
                "category": "mass",
                "level": "L1",
                "material": "oak_wood",
                "timeout_sec": 10.0,
                "code": "def build(params, bd):\n    return bd.Cylinder(0.5, 2.0).translate((0.0, 3.0, 1.0))\n",
            },
        ],
    }

    gene = parse_design_gene(raw)
    clear_compile_cache()
    t0 = time.perf_counter()
    model = compile_gene(gene, use_cache=False)
    elapsed = time.perf_counter() - t0

    assert len(model.errors) == 1
    assert model.errors[0]["id"] == "custom_timeout"
    assert model.errors[0]["error_type"] == "timeout"
    ok_ids = {e.id for e in model.elements}
    assert "custom_list_solids" in ok_ids
    assert "custom_after_timeout" in ok_ids
    assert elapsed < 25.0


def test_spatial_query_ignores_scale_figures_by_default() -> None:
    """Scale figures standing on stage/axis must not block sightlines or headroom clearance."""
    raw = {
        "name": "phase3_figure_exclusion",
        "units": "m",
        "levels": [{"id": "L1", "name": "Ground", "elevation": 0.0, "floor_to_floor": 5.0}],
        "elements": [
            {
                "id": "floor",
                "kind": "extrude",
                "category": "slab",
                "level": "L1",
                "material": "travertine",
                "profile": {"kind": "rectangle", "width": 12.0, "depth": 12.0, "center": [0.0, 0.0]},
                "z_base": -0.3,
                "height": 0.3,
            },
            {
                "id": "roof",
                "kind": "extrude",
                "category": "roof",
                "level": "L1",
                "material": "concrete",
                "profile": {"kind": "rectangle", "width": 12.0, "depth": 12.0, "center": [0.0, 0.0]},
                "z_base": 4.5,
                "height": 0.3,
            },
            {
                "id": "performer",
                "kind": "scale_figure",
                "category": "figure",
                "level": "L1",
                "material": "figure_accent",
                "position": [0.0, 2.0, 0.0],
                "yaw_deg": 270.0,
                "height": 1.75,
            },
            {
                "id": "stair_main",
                "kind": "stair",
                "category": "stair",
                "level": "L1",
                "material": "oak_wood",
                "style": "straight",
                "origin": [3.5, -2.0, 0.0],
                "direction_deg": 90.0,
                "total_rise": 2.0,
                "width": 1.2,
                "has_handrails": False,
            },
        ],
    }

    gene = parse_design_gene(raw)
    clear_compile_cache()
    model = compile_gene(gene, use_cache=False)

    res_default = run_spatial_queries(
        model,
        spec={
            "sightlines": [{"origin": [0.0, -4.0, 1.5], "target": [0.0, 4.0, 1.5]}],
            "clearances": [{"points": [[0.0, 2.0, 0.1]], "threshold_m": 3.5}],
            "collisions": True,
            "stair_clearances": True,
        },
        collisions_only=False,
    )
    assert res_default["sightlines"][0]["visible"] is True
    assert res_default["clearances"][0]["passes_threshold"] is True
    assert res_default["clearances"][0]["overhead_id"] == "roof"
    assert len(res_default["stair_clearances"]) == 1
    assert res_default["stair_clearances"][0]["passes_threshold"] is True

    # Opting out of figure exclusion still detects the figure
    res_strict = run_spatial_queries(
        model,
        spec={
            "sightlines": [{"origin": [0.0, -4.0, 1.5], "target": [0.0, 4.0, 1.5], "ignore_figures": False}],
        },
        collisions_only=False,
    )
    assert res_strict["sightlines"][0]["visible"] is False
    assert res_strict["sightlines"][0]["hit_id"] == "performer"


def test_evaluate_records_compact_char_count(tmp_path: Path) -> None:
    """arena.evaluate records compact_char_count smaller than pretty-printed JSON char_count."""
    from arena.evaluate import evaluate_submission

    sub_json = tmp_path / "T01_cliff_pavilion.json"
    sample = {
        "name": "compact_test",
        "units": "m",
        "levels": [{"id": "L1", "name": "Ground", "elevation": 0.0, "floor_to_floor": 4.0}],
        "elements": [
            {
                "id": "slab",
                "kind": "extrude",
                "category": "slab",
                "level": "L1",
                "material": "concrete",
                "profile": {"kind": "rectangle", "width": 10.0, "depth": 10.0, "center": [0.0, 0.0]},
                "z_base": -0.3,
                "height": 0.3,
            }
        ],
    }
    sub_json.write_text(json.dumps(sample, indent=4), encoding="utf-8")

    res = evaluate_submission(
        task_id="T01_cliff_pavilion",
        group="b",
        submission_path=sub_json,
        exchange_dir=tmp_path / "ex",
        runs_dir=tmp_path / "runs",
        render=False,
    )
    assert res["compile_ok"] is True
    assert res["compact_char_count"] < res["char_count"]
    assert res["compact_approx_tokens"] <= res["approx_tokens"]
