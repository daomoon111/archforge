"""Phase 2 real output tests: 3D sandbox HTML, 2D OpenCASCADE section PNGs, and IFC4 export."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from typer.testing import CliRunner

from archforge.cli import app

runner = CliRunner()


def _create_sample_project(tmp_path: Path) -> Path:
    pdir = tmp_path / "sample_hall"
    assert runner.invoke(app, ["init", "SampleGallery", "--dir", str(pdir)]).exit_code == 0

    patch = {
        "upsert_levels": [
            {"id": "L1", "name": "Ground Floor", "elevation": 0.0, "floor_to_floor": 4.8},
            {"id": "L2", "name": "Gallery Floor", "elevation": 4.8, "floor_to_floor": 4.8},
        ],
        "upsert_elements": [
            {
                "id": "slab_l1",
                "kind": "extrude",
                "category": "slab",
                "level": "L1",
                "material": "travertine",
                "profile": {"kind": "rectangle", "width": 14.0, "depth": 16.0},
                "z_base": -0.3,
                "height": 0.3,
            },
            {
                "id": "arcade_l1",
                "kind": "arcade",
                "level": "L1",
                "material": "warm_stone",
                "start": [-5.5, -6.5],
                "end": [-5.5, 6.5],
                "z_base": 0.0,
                "target_bay_width": 3.25,
                "column_height": 3.0,
                "arch_rise": 1.2,
            },
            {
                "id": "stair_main",
                "kind": "stair",
                "style": "straight",
                "level": "L1",
                "material": "warm_stone",
                "origin": [0.0, -3.5, 0.0],
                "direction_deg": 90.0,
                "total_rise": 4.8,
                "width": 2.6,
            },
            {
                "id": "rail_l2",
                "kind": "balustrade",
                "level": "L2",
                "material": "dark_wood",
                "points": [[-5.0, -5.0], [-5.0, 5.0], [5.0, 5.0]],
                "z_base": 4.8,
            },
            {
                "id": "skylight_top",
                "kind": "ribbed_skylight",
                "style": "barrel_vault",
                "level": "L2",
                "center_xy": [0.0, 0.0],
                "span_x": 12.0,
                "span_y": 14.0,
                "z_base": 9.6,
                "rise": 2.8,
                "rib_spacing": 3.5,
            },
            {
                "id": "scale_person",
                "kind": "scale_figure",
                "level": "L1",
                "position": [1.5, -5.0, 0.0],
            },
        ],
    }
    pfile = tmp_path / "patch.json"
    pfile.write_text(json.dumps(patch), encoding="utf-8")
    res = runner.invoke(app, ["apply", str(pfile), "--dir", str(pdir)])
    assert res.exit_code == 0, res.stdout
    return pdir


def test_sandbox_3d_html_export(tmp_path: Path) -> None:
    pdir = _create_sample_project(tmp_path)
    out_html = tmp_path / "sandbox.html"
    res = runner.invoke(app, ["preview", "--dir", str(pdir), "--export-html", str(out_html)])
    assert res.exit_code == 0, res.stdout
    data = json.loads(res.stdout)
    assert data["status"] == "ok"
    assert data["mesh_count"] >= 7
    assert data["triangle_count"] > 200

    html = out_html.read_text(encoding="utf-8")
    assert len(html) > 500_000  # Includes inlined offline Three.js + OrbitControls + mesh data
    assert "__THREE_JS__" not in html
    assert "__SCENE_DATA__" not in html
    assert "PCFSoftShadowMap" in html
    assert "sun-time" in html
    assert "clip-z" in html

    # Extract embedded SCENE_DATA JSON and verify validity
    m = re.search(r"const SCENE_DATA = (\{.*?\});", html, flags=re.S)
    assert m is not None
    scene_json = json.loads(m.group(1))
    assert scene_json["name"] == "SampleGallery"
    assert len(scene_json["meshes"]) == data["mesh_count"]
    assert len(scene_json["camera_presets"]) >= 4


def test_section_2d_plan_and_vertical_section(tmp_path: Path) -> None:
    pdir = _create_sample_project(tmp_path)
    plan_png = tmp_path / "plan_1f.png"
    sec_png = tmp_path / "section_x.png"

    res_z = runner.invoke(
        app, ["render-section", "--dir", str(pdir), "--axis", "z", "--pos", "1.2", "-o", str(plan_png)]
    )
    assert res_z.exit_code == 0, res_z.stdout
    dz = json.loads(res_z.stdout)
    assert dz["cut_elements"] >= 2
    assert dz["cut_edges"] > 0
    assert plan_png.read_bytes()[:4] == b"\x89PNG"

    res_x = runner.invoke(
        app, ["render-section", "--dir", str(pdir), "--axis", "x", "--pos", "0.0", "-o", str(sec_png)]
    )
    assert res_x.exit_code == 0, res_x.stdout
    dx = json.loads(res_x.stdout)
    assert dx["cut_elements"] >= 3
    assert sec_png.read_bytes()[:4] == b"\x89PNG"


def test_optional_ifc4_export_and_readback(tmp_path: Path) -> None:
    ifcopenshell = pytest.importorskip("ifcopenshell")
    pdir = _create_sample_project(tmp_path)
    out_ifc = tmp_path / "sample.ifc"
    res = runner.invoke(app, ["export-ifc", "--dir", str(pdir), "-o", str(out_ifc)])
    assert res.exit_code == 0, res.stdout
    info = json.loads(res.stdout)
    assert info["status"] == "ok"
    assert info["schema"] == "IFC4"

    # Real ifcopenshell.open() verification
    ifc = ifcopenshell.open(str(out_ifc))
    assert ifc.schema == "IFC4"
    assert len(ifc.by_type("IfcBuildingStorey")) == 2
    assert len(ifc.by_type("IfcSlab")) >= 1
    assert len(ifc.by_type("IfcWall")) >= 1
    assert len(ifc.by_type("IfcStair")) >= 1
    assert len(ifc.by_type("IfcRoof")) >= 1
    assert len(ifc.by_type("IfcCurtainWall")) >= 1
    assert len(ifc.by_type("IfcRailing")) >= 1
