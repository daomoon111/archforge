"""v0.3 Phase 1 tests: custom_b123d escape hatch, spatial physical queries, and headless snapshots.

All tests execute real OpenCASCADE / build123d geometry (no mocking).
"""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image
from typer.testing import CliRunner

from archforge.cli import app
from archforge.compiler import clear_compile_cache, compile_gene
from archforge.headless_render import render_snapshots
from archforge.sandbox_3d import export_sandbox_html
from archforge.schema import parse_design_gene
from archforge.spatial_query import SpatialScene, run_spatial_queries

runner = CliRunner()
DEMO_GENE = Path(__file__).resolve().parents[1] / "projects" / "escape_hatch_demo" / "gene.json"


# ---------------------------------------------------------------------------
# Module 1: custom_b123d Escape Hatch
# ---------------------------------------------------------------------------


def test_custom_b123d_normal_compile_and_cache_hit(tmp_path: Path) -> None:
    clear_compile_cache()
    code_file = tmp_path / "arch_box.py"
    code_file.write_text(
        "import math\n"
        "def build(params, bd):\n"
        "    w = float(params.get('w', 2.0))\n"
        "    d = float(params.get('d', 3.0))\n"
        "    h = float(params.get('h', 4.0))\n"
        "    return bd.Box(w, d, h).move(bd.Pos(0, 0, h / 2.0))\n",
        encoding="utf-8",
    )
    raw = {
        "name": "Custom Box Test",
        "levels": [{"id": "L1", "name": "Ground", "elevation": 0.0}],
        "elements": [
            {
                "id": "custom_inline",
                "type": "custom_b123d",
                "category": "mass",
                "level": "L1",
                "material": "concrete",
                "params": {"r": 1.0, "h": 3.0},
                "code": (
                    "import math\n"
                    "def build(params, bd):\n"
                    "    return bd.Cylinder(float(params['r']), float(params['h'])).move(bd.Pos(5, 0, 1.5))\n"
                ),
            },
            {
                "id": "custom_from_file",
                "kind": "custom_b123d",
                "category": "mass",
                "level": "L1",
                "material": "warm_stone",
                "exclude_from_metrics": True,
                "code_file": "arch_box.py",
                "params": {"w": 2.0, "d": 3.0, "h": 4.0},
            },
        ],
    }

    gene = parse_design_gene(raw)
    m1 = compile_gene(gene, use_cache=True, base_dir=tmp_path)
    assert m1.errors == []
    assert len(m1.elements) == 2
    by_id = {e.id: e for e in m1.elements}
    assert abs(by_id["custom_from_file"].volume - 24.0) < 1e-3
    assert abs(by_id["custom_inline"].volume - 9.4248) < 0.02
    # exclude_from_metrics should exclude custom_from_file (24 m3) from total_solid_volume_m3
    assert abs(m1.metrics["total_solid_volume_m3"] - by_id["custom_inline"].volume) < 0.05
    assert m1.metrics["cache_misses"] == 2
    assert m1.metrics["cache_hits"] == 0

    # Second compile with identical code & params must hit LRU cache
    m2 = compile_gene(gene, use_cache=True, base_dir=tmp_path)
    assert m2.metrics["cache_hits"] == 2
    assert m2.metrics["cache_misses"] == 0

    # Modifying params on one element invalidates only that element
    raw["elements"][0]["params"]["h"] = 5.0
    m3 = compile_gene(parse_design_gene(raw), use_cache=True, base_dir=tmp_path)
    assert m3.metrics["cache_hits"] == 1
    assert m3.metrics["cache_misses"] == 1


def test_custom_b123d_ast_security_blocks_malicious_code() -> None:
    clear_compile_cache()
    malicious_snippets = [
        ("bad_import_os", "import os\ndef build(params, bd):\n    return bd.Box(1,1,1)\n"),
        ("bad_from_sub", "from subprocess import run\ndef build(params, bd):\n    return bd.Box(1,1,1)\n"),
        ("bad_open", "def build(params, bd):\n    open('/etc/passwd')\n    return bd.Box(1,1,1)\n"),
        ("bad_eval", "def build(params, bd):\n    eval('1+1')\n    return bd.Box(1,1,1)\n"),
        ("bad_dunder", "def build(params, bd):\n    x = ().__class__.__bases__\n    return bd.Box(1,1,1)\n"),
    ]
    elements = [
        {
            "id": "valid_slab",
            "kind": "extrude",
            "category": "slab",
            "level": "L1",
            "z_base": 0.0,
            "height": 0.3,
            "profile": {"kind": "rectangle", "width": 6.0, "depth": 6.0},
        }
    ]
    for eid, code in malicious_snippets:
        elements.append({"id": eid, "type": "custom_b123d", "code": code})

    gene = parse_design_gene({"name": "Security Test", "elements": elements})
    model = compile_gene(gene, use_cache=False)

    # Valid element still compiles without crashing the whole model
    assert [e.id for e in model.elements] == ["valid_slab"]
    assert len(model.errors) == len(malicious_snippets)
    err_by_id = {e["id"]: e for e in model.errors}
    for eid, _ in malicious_snippets:
        assert err_by_id[eid]["error_type"] == "security_violation"
        assert err_by_id[eid]["line"] is not None


def test_custom_b123d_timeout_and_invalid_return_and_syntax() -> None:
    clear_compile_cache()
    raw = {
        "name": "Fault Isolation Test",
        "elements": [
            {
                "id": "good_box",
                "kind": "extrude",
                "category": "mass",
                "z_base": 0.0,
                "height": 2.0,
                "profile": {"kind": "rectangle", "width": 2.0, "depth": 2.0},
            },
            {
                "id": "infinite_loop",
                "type": "custom_b123d",
                "timeout_sec": 0.6,
                "code": "def build(params, bd):\n    while True:\n        pass\n",
            },
            {
                "id": "bad_return",
                "type": "custom_b123d",
                "code": "def build(params, bd):\n    return 12345\n",
            },
            {
                "id": "bad_syntax",
                "type": "custom_b123d",
                "code": "def build(params, bd):\n    return bd.Box(1, 1, \n",
            },
        ],
    }
    model = compile_gene(parse_design_gene(raw), use_cache=False)
    assert [e.id for e in model.elements] == ["good_box"]
    err_by_id = {e["id"]: e for e in model.errors}
    assert err_by_id["infinite_loop"]["error_type"] == "timeout"
    assert err_by_id["bad_return"]["error_type"] == "invalid_return"
    assert err_by_id["bad_syntax"]["error_type"] == "syntax_error"
    assert err_by_id["bad_syntax"]["line"] is not None


# ---------------------------------------------------------------------------
# Module 2: Spatial Physical Ground-Truth Queries
# ---------------------------------------------------------------------------


def test_spatial_query_sightline_clearance_and_collisions() -> None:
    raw = {
        "name": "Spatial Query Rig",
        "elements": [
            {
                "id": "site_base_0",
                "kind": "site_base",
                "contours": [{"z": -0.5, "thickness": 0.5, "polygon": [[-10, -10], [10, -10], [10, 10], [-10, 10]]}],
            },
            {
                "id": "opaque_wall",
                "kind": "extrude",
                "category": "wall",
                "material": "concrete",
                "z_base": 0.0,
                "height": 4.0,
                "profile": {"kind": "rectangle", "width": 6.0, "depth": 0.4, "center": [0.0, 0.0]},
            },
            {
                "id": "glass_screen",
                "kind": "extrude",
                "category": "curtain_wall",
                "material": "glass",
                "z_base": 0.0,
                "height": 4.0,
                "profile": {"kind": "rectangle", "width": 6.0, "depth": 0.1, "center": [0.0, 4.0]},
            },
            {
                "id": "ceiling_high",
                "kind": "extrude",
                "category": "slab",
                "material": "concrete",
                "z_base": 3.2,
                "height": 0.3,
                "profile": {"kind": "rectangle", "width": 4.0, "depth": 4.0, "center": [-5.0, -5.0]},
            },
            {
                "id": "low_soffit",
                "kind": "extrude",
                "category": "slab",
                "material": "concrete",
                "z_base": 1.8,
                "height": 0.3,
                "profile": {"kind": "rectangle", "width": 4.0, "depth": 4.0, "center": [5.0, -5.0]},
            },
            {
                "id": "clash_box_a",
                "kind": "extrude",
                "category": "mass",
                "material": "warm_stone",
                "z_base": 0.0,
                "height": 2.0,
                "profile": {"kind": "rectangle", "width": 2.0, "depth": 2.0, "center": [6.0, 6.0]},
            },
            {
                "id": "clash_box_b",
                "kind": "extrude",
                "category": "mass",
                "material": "warm_stone",
                "z_base": 0.0,
                "height": 2.0,
                "profile": {"kind": "rectangle", "width": 2.0, "depth": 2.0, "center": [7.0, 6.0]},
            },
        ],
    }
    model = compile_gene(parse_design_gene(raw), use_cache=False)
    scene = SpatialScene(model)

    # 1. Sightline blocked by opaque_wall at y=-0.2
    sl_blocked = scene.sightline(origin=[0.0, -3.0, 1.7], target=[0.0, 2.0, 1.7])
    assert sl_blocked["visible"] is False
    assert sl_blocked["hit_id"] == "opaque_wall"
    assert abs(sl_blocked["hit_distance_m"] - 2.8) < 0.05
    assert abs(sl_blocked["hit_point"][1] - (-0.2)) < 0.05

    # 2. Sightline passes through glass_screen by default
    sl_glass_pass = scene.sightline(origin=[0.0, 2.0, 1.7], target=[0.0, 6.0, 1.7], pass_through_glass=True)
    assert sl_glass_pass["visible"] is True
    assert sl_glass_pass["hit_id"] is None

    # 3. Sightline blocked by glass_screen when pass_through_glass=False
    sl_glass_hit = scene.sightline(origin=[0.0, 2.0, 1.7], target=[0.0, 6.0, 1.7], pass_through_glass=False)
    assert sl_glass_hit["visible"] is False
    assert sl_glass_hit["hit_id"] == "glass_screen"

    # 4. Clearance: high ceiling passes (3.2m >= 2.2m), low soffit fails (1.8m < 2.2m)
    clr_ok = scene.clearance(points=[[-5.0, -5.0, 0.0]], threshold_m=2.2)
    assert clr_ok["passes_threshold"] is True
    assert abs(clr_ok["min_clearance_m"] - 3.2) < 0.05
    assert clr_ok["overhead_id"] == "ceiling_high"

    clr_fail = scene.clearance(points=[[5.0, -5.0, 0.0]], threshold_m=2.2)
    assert clr_fail["passes_threshold"] is False
    assert abs(clr_fail["min_clearance_m"] - 1.8) < 0.05
    assert clr_fail["overhead_id"] == "low_soffit"

    # 5. Exact B-Rep collision: overlap is 1m x 2m x 2m = 4.0 m³ centered at [6.5, 6.0, 1.0]
    cols = scene.collisions()
    pair = [c for c in cols if {c["id_a"], c["id_b"]} == {"clash_box_a", "clash_box_b"}]
    assert len(pair) == 1
    assert abs(pair[0]["overlap_volume_m3"] - 4.0) < 1e-3
    assert abs(pair[0]["overlap_center"][0] - 6.5) < 1e-3
    assert abs(pair[0]["overlap_center"][1] - 6.0) < 1e-3
    assert abs(pair[0]["overlap_center"][2] - 1.0) < 1e-3
    # site_base must never appear in collisions
    assert all("site_base_0" not in (c["id_a"], c["id_b"]) for c in cols)


def test_escape_hatch_demo_end_to_end_cli_query_and_snapshot(tmp_path: Path) -> None:
    assert DEMO_GENE.exists()

    # 1. CLI `archforge query --collisions-only`
    res_q = runner.invoke(app, ["query", str(DEMO_GENE), "--collisions-only"])
    assert res_q.exit_code == 0, res_q.output
    q_data = json.loads(res_q.output)
    assert q_data["status"] == "ok"
    assert len(q_data["stair_clearances"]) == 1
    assert q_data["stair_clearances"][0]["stair_id"] == "atrium_stair"
    assert q_data["stair_clearances"][0]["passes_threshold"] is True
    assert q_data["stair_clearances"][0]["min_clearance_m"] >= 2.2

    # 2. Verify sandbox HTML exposes window.__archforge_render_view hook
    gene = parse_design_gene(json.loads(DEMO_GENE.read_text(encoding="utf-8")))
    model = compile_gene(gene, base_dir=DEMO_GENE.parent)
    assert model.errors == []
    html_out = tmp_path / "demo_preview.html"
    export_sandbox_html(model, html_out)
    html_txt = html_out.read_text(encoding="utf-8")
    assert "window.__archforge_render_view" in html_txt

    # 3. Headless snapshot (5 standard views + manifest.json)
    snap_dir = tmp_path / "snaps"
    manifest = render_snapshots(model, out_dir=snap_dir, width=640, height=400, force_backend="software_fallback")
    assert manifest["status"] == "ok"
    assert manifest["backend"] == "software_fallback"
    assert manifest["view_count"] == 5
    manifest_file = snap_dir / "manifest.json"
    assert manifest_file.exists()

    expected_names = ["iso_sw", "iso_ne", "eye_entry", "eye_interior", "plan_cut"]
    for name in expected_names:
        png = snap_dir / f"{name}.png"
        assert png.exists() and png.stat().st_size > 2000
        with Image.open(png) as im:
            assert im.size == (640, 400)

    # 4. CLI `archforge snapshot` with custom --views JSON
    custom_views_file = tmp_path / "views.json"
    custom_views_file.write_text(
        json.dumps([{"name": "custom_hero", "eye": [-14, -14, 10], "target": [0, 0, 3.5], "fov": 45}]),
        encoding="utf-8",
    )
    snap_cli_dir = tmp_path / "cli_snaps"
    res_s = runner.invoke(
        app,
        [
            "snapshot",
            str(DEMO_GENE),
            "-o",
            str(snap_cli_dir),
            "--views",
            str(custom_views_file),
            "--width",
            "480",
            "--height",
            "300",
        ],
    )
    assert res_s.exit_code == 0, res_s.output
    s_data = json.loads(res_s.output)
    assert s_data["status"] == "ok"
    assert s_data["backend"] in ("browser", "software_fallback")
    assert (snap_cli_dir / "custom_hero.png").exists()
    assert (snap_cli_dir / "manifest.json").exists()
