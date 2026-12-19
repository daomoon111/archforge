"""Phase 1 real OpenCASCADE (build123d) tests: twisted tower, classical hall, undo & dry-run."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from archforge.cli import app
from archforge.compiler import compile_gene
from archforge.schema import PatchSpec, parse_design_gene
from archforge.state import apply_patch, init_project, load_gene, undo_last

runner = CliRunner()


def test_modern_twisted_loft_tower_with_circular_atrium_floor_slicing() -> None:
    """Modern freeform test: 4-story twisted/stepped loft tower with boolean circular atrium."""
    raw = {
        "name": "Twisted Atrium Tower",
        "description": "Freeform twisted loft tower with 4 auto-sliced irregular slabs and circular void",
        "units": "m",
        "params": {"atrium_r": 2.8},
        "levels": [
            {"id": "L1", "name": "Level 1", "elevation": 0.0, "floor_to_floor": 4.0},
            {"id": "L2", "name": "Level 2", "elevation": 4.0, "floor_to_floor": 4.0},
            {"id": "L3", "name": "Level 3", "elevation": 8.0, "floor_to_floor": 4.0},
            {"id": "L4", "name": "Level 4", "elevation": 12.0, "floor_to_floor": 4.0},
        ],
        "elements": [
            {
                "id": "tower_slabs",
                "kind": "floor_slicer",
                "category": "slab",
                "material": "concrete",
                "slab_thickness": 0.30,
                "elevations": [0.0, 4.0, 8.0, 12.0],
                "level_ids": ["L1", "L2", "L3", "L4"],
                "outer_mass": {
                    "id": "tower_envelope",
                    "kind": "loft",
                    "sections": [
                        {
                            "z": 0.0,
                            "profile": {"kind": "rectangle", "width": 16.0, "depth": 14.0},
                            "scale": 1.0,
                            "twist_deg": 0.0,
                        },
                        {
                            "z": 6.0,
                            "profile": {"kind": "rectangle", "width": 15.0, "depth": 13.0},
                            "scale": 0.94,
                            "offset_xy": [0.6, 0.0],
                            "twist_deg": 18.0,
                        },
                        {
                            "z": 12.5,
                            "profile": {"kind": "rectangle", "width": 14.0, "depth": 12.0},
                            "scale": 0.85,
                            "offset_xy": [1.2, 0.4],
                            "twist_deg": 38.0,
                        },
                    ],
                },
                "void_masses": [
                    {
                        "id": "circular_atrium",
                        "kind": "extrude",
                        "profile": {"kind": "circle", "radius": "$atrium_r"},
                        "z_base": -0.5,
                        "height": 15.0,
                    }
                ],
            },
            {
                "id": "spiral_stair_core",
                "kind": "stair",
                "style": "spiral",
                "level": "L1",
                "material": "dark_steel",
                "origin": [4.5, 0.0, 0.0],
                "total_rise": 4.0,
                "inner_radius": 0.35,
                "outer_radius": 1.6,
                "total_angle_deg": 270.0,
            },
            {
                "id": "wave_roof",
                "kind": "ribbed_skylight",
                "style": "wave_shell",
                "level": "L4",
                "center_xy": [1.0, 0.2],
                "span_x": 11.0,
                "span_y": 10.0,
                "z_base": 15.5,
                "rise": 2.2,
                "rib_spacing": 2.5,
                "wave_amplitude": 0.9,
                "wave_frequency": 1.5,
            },
            {
                "id": "visitor_1",
                "kind": "scale_figure",
                "level": "L1",
                "position": [0.0, -5.0, 0.3],
            },
        ],
    }
    gene = parse_design_gene(raw)
    model = compile_gene(gene)

    slab_elements = [e for e in model.elements if e.category == "slab"]
    assert len(slab_elements) == 4
    for s in slab_elements:
        assert s.volume > 0
        assert s.area_xy > 80.0
    # Upper floors taper so L4 area < L1 area
    assert model.metrics["floor_areas_by_level_m2"]["L4"] < model.metrics["floor_areas_by_level_m2"]["L1"]
    assert model.metrics["gross_floor_area_m2"] > 450.0
    for el in model.elements:
        assert el.volume > 0


def test_classical_hall_arcade_and_ribbed_barrel_vault() -> None:
    """Classical test: semicircular arcade + ribbed barrel vault skylight + spline extrusion + balustrade."""
    raw = {
        "name": "Classical Vaulted Hall",
        "units": "m",
        "params": {"span": 14.0},
        "levels": [{"id": "L1", "name": "Hall", "elevation": 0.0, "floor_to_floor": 8.0}],
        "elements": [
            {
                "id": "hall_floor",
                "kind": "extrude",
                "category": "slab",
                "material": "travertine",
                "profile": {"kind": "rectangle", "width": 16.0, "depth": 18.0},
                "z_base": -0.3,
                "height": 0.3,
                "voids": [
                    {
                        "kind": "box",
                        "center_xy": [0.0, 0.0],
                        "z_base": -0.4,
                        "size": [2.2, 2.2, 0.6],
                    }
                ],
            },
            {
                "id": "west_arcade",
                "kind": "arcade",
                "level": "L1",
                "material": "warm_stone",
                "start": [-6.5, -7.0],
                "end": [-6.5, 7.0],
                "z_base": 0.0,
                "target_bay_width": 3.5,
                "column_height": 3.4,
                "arch_rise": 1.3,
                "arch_style": "semicircular",
            },
            {
                "id": "grand_stair",
                "kind": "stair",
                "style": "grand_split",
                "level": "L1",
                "material": "warm_stone",
                "origin": [0.0, -4.0, 0.0],
                "direction_deg": 90.0,
                "total_rise": 4.5,
                "width": 3.2,
            },
            {
                "id": "gallery_rail",
                "kind": "balustrade",
                "level": "L1",
                "material": "dark_wood",
                "points": [[-6.0, -6.0], [-6.0, 6.0], [6.0, 6.0]],
                "z_base": 4.5,
                "style": "classical",
            },
            {
                "id": "vault_skylight",
                "kind": "ribbed_skylight",
                "style": "barrel_vault",
                "level": "L1",
                "center_xy": [0.0, 0.0],
                "span_x": "$span",
                "span_y": 16.0,
                "z_base": 9.0,
                "rise": 3.2,
                "rib_spacing": 3.2,
            },
            {
                "id": "organic_plinth",
                "kind": "extrude",
                "category": "monument",
                "material": "marble",
                "profile": {
                    "kind": "spline",
                    "points": [[0.0, 1.5], [1.4, 0.4], [0.9, -1.2], [-0.9, -1.2], [-1.4, 0.4]],
                },
                "z_base": 0.0,
                "height": 1.4,
            },
        ],
    }
    gene = parse_design_gene(raw)
    model = compile_gene(gene)

    arcade_el = next(e for e in model.elements if e.id == "west_arcade")
    assert arcade_el.meta["arch_count"] == 4
    assert arcade_el.volume > 0

    ribs = next(e for e in model.elements if e.id == "vault_skylight_ribs")
    glass = next(e for e in model.elements if e.id == "vault_skylight_glass")
    assert ribs.volume > 0 and glass.volume > 0
    assert ribs.meta["rib_count"] >= 5


def test_state_dry_run_apply_rollback_and_undo(tmp_path: Path) -> None:
    """Verify CLI init, --dry-run, atomic apply, auto-rollback on invalid geometry, and undo."""
    pdir = tmp_path / "proj"
    res_init = runner.invoke(app, ["init", "TestPavilion", "--dir", str(pdir)])
    assert res_init.exit_code == 0
    assert json.loads(res_init.stdout)["status"] == "ok"

    # Patch 1: add parametric slab + arcade
    patch1 = {
        "set_params": {"len": 12.0},
        "upsert_elements": [
            {
                "id": "base_slab",
                "kind": "extrude",
                "category": "slab",
                "profile": {"kind": "rectangle", "width": "$len", "depth": 8.0},
                "z_base": 0.0,
                "height": 0.3,
            },
            {
                "id": "south_arcade",
                "kind": "arcade",
                "start": ["-$len / 2", -4.0],
                "end": ["$len / 2", -4.0],
                "target_bay_width": 3.0,
                "column_height": 3.0,
                "arch_rise": 1.1,
            },
        ],
    }
    p1_file = tmp_path / "p1.json"
    p1_file.write_text(json.dumps(patch1), encoding="utf-8")

    # --dry-run should validate without committing
    res_dry = runner.invoke(app, ["apply", str(p1_file), "--dir", str(pdir), "--dry-run"])
    assert res_dry.exit_code == 0
    dry_data = json.loads(res_dry.stdout)
    assert dry_data["status"] == "dry_run_ok"
    assert dry_data["committed"] is False
    assert len(load_gene(pdir).elements) == 0

    # Real apply commits
    res_app = runner.invoke(app, ["apply", str(p1_file), "--dir", str(pdir)])
    assert res_app.exit_code == 0
    assert len(load_gene(pdir).elements) == 2

    # Patch 2: widen len 12m -> 18m -> arcade auto-recomputes from 4 bays to 6 bays!
    p2_file = tmp_path / "p2.json"
    p2_file.write_text(json.dumps({"set_params": {"len": 18.0}}), encoding="utf-8")
    res_app2 = runner.invoke(app, ["apply", str(p2_file), "--dir", str(pdir)])
    assert res_app2.exit_code == 0

    res_insp = runner.invoke(app, ["inspect", "--dir", str(pdir), "--section", "elements"])
    elems = json.loads(res_insp.stdout)["elements"]
    arc = next(e for e in elems if e["id"] == "south_arcade")
    assert arc["meta"]["arch_count"] == 6

    # Invalid patch (void destroys entire slab -> volume <= 0) must fail & keep state intact
    bad_patch = {
        "upsert_elements": [
            {
                "id": "base_slab",
                "kind": "extrude",
                "category": "slab",
                "profile": {"kind": "rectangle", "width": 2.0, "depth": 2.0},
                "z_base": 0.0,
                "height": 0.3,
                "voids": [{"kind": "box", "center": [0.0, 0.0, 0.15], "size": [10.0, 10.0, 10.0]}],
            }
        ]
    }
    bad_file = tmp_path / "bad.json"
    bad_file.write_text(json.dumps(bad_patch), encoding="utf-8")
    res_bad = runner.invoke(app, ["apply", str(bad_file), "--dir", str(pdir)])
    assert res_bad.exit_code != 0
    assert load_gene(pdir).params["len"] == 18.0

    # Undo restores len back to 12.0
    res_undo = runner.invoke(app, ["undo", "--dir", str(pdir)])
    assert res_undo.exit_code == 0
    assert load_gene(pdir).params["len"] == 12.0
