"""v0.2 Phase 1 real integration tests: 3 geometry guards, UI lean-down, SSE --watch, --compare, and .glb export."""

from __future__ import annotations

import json
import re
import struct
import threading
import time
import urllib.request
from pathlib import Path

import pytest
from typer.testing import CliRunner

from archforge.cli import app
from archforge.compiler import GeometryGuardError, compile_gene
from archforge.sandbox_3d import SandboxWatchServer
from archforge.schema import parse_design_gene
from archforge.state import load_gene

runner = CliRunner()


def _base_gene_dict(name: str = "GuardTest", slab_h: float = 0.3, height: float = 4.0) -> dict:
    return {
        "name": name,
        "description": "v0.2 Phase 1 test scheme",
        "units": "m",
        "params": {"h": height},
        "levels": [
            {"id": "L1", "name": "Ground", "elevation": 0.0, "floor_to_floor": 4.0},
            {"id": "L2", "name": "Upper", "elevation": 4.0, "floor_to_floor": 4.0},
        ],
        "camera_presets": [],
        "elements": [
            {
                "id": "slab_l1",
                "kind": "extrude",
                "category": "slab",
                "level": "L1",
                "material": "travertine",
                "profile": {"kind": "rectangle", "width": 12.0, "depth": 12.0},
                "z_base": -slab_h,
                "height": slab_h,
            },
            {
                "id": "wall_south",
                "kind": "extrude",
                "category": "wall",
                "level": "L1",
                "material": "warm_stone",
                "profile": {"kind": "rectangle", "width": 12.0, "depth": 0.5, "center": [0.0, -5.75]},
                "z_base": 0.0,
                "height": "$h",
                "voids": [
                    {
                        "kind": "arch_opening",
                        "center_xy": [0.0, -5.75],
                        "z_base": 0.0,
                        "width": 2.4,
                        "spring_height": 2.2,
                        "arch_rise": 0.8,
                        "depth": 0.8,
                        "rotation_deg": 0.0,
                    }
                ],
            },
            {
                "id": "skylight_glass",
                "kind": "ribbed_skylight",
                "style": "barrel_vault",
                "level": "L2",
                "center_xy": [0.0, 0.0],
                "span_x": 8.0,
                "span_y": 8.0,
                "z_base": 4.0,
                "rise": 1.8,
                "rib_spacing": 4.0,
            },
        ],
    }


def test_geometry_guard_zero_volume_blocked() -> None:
    raw = _base_gene_dict("ZeroVol")
    raw["elements"].append(
        {
            "id": "erased_block",
            "kind": "extrude",
            "category": "mass",
            "level": "L1",
            "material": "concrete",
            "profile": {"kind": "rectangle", "width": 2.0, "depth": 2.0, "center": [3.0, 3.0]},
            "z_base": 0.0,
            "height": 2.0,
            "voids": [
                {"kind": "box", "center": [3.0, 3.0, 1.0], "size": [4.0, 4.0, 4.0]}
            ],
        }
    )
    gene = parse_design_gene(raw)
    with pytest.raises(GeometryGuardError, match="zero-volume|non-positive volume"):
        compile_gene(gene)


def test_geometry_guard_column_blocking_door_or_arch() -> None:
    # Column dead-center in arch_opening -> blocked
    raw_bad = _base_gene_dict("BlockedArch")
    raw_bad["elements"].append(
        {
            "id": "col_blocker",
            "kind": "extrude",
            "category": "column",
            "level": "L1",
            "material": "concrete",
            "profile": {"kind": "circle", "radius": 0.28, "center": [0.0, -5.75]},
            "z_base": 0.0,
            "height": 3.5,
        }
    )
    with pytest.raises(GeometryGuardError, match="blocks the clear opening"):
        compile_gene(parse_design_gene(raw_bad))

    # Column shifted cleanly outside the arch opening -> passes
    raw_ok = _base_gene_dict("ClearArch")
    raw_ok["elements"].append(
        {
            "id": "col_clear",
            "kind": "extrude",
            "category": "column",
            "level": "L1",
            "material": "concrete",
            "profile": {"kind": "circle", "radius": 0.28, "center": [2.2, -5.75]},
            "z_base": 0.0,
            "height": 3.5,
        }
    )
    model = compile_gene(parse_design_gene(raw_ok))
    assert any(e.id == "col_clear" for e in model.elements)


def test_geometry_guard_stair_punching_solid_slab() -> None:
    raw = _base_gene_dict("StairClash")
    # Unperforated solid L2 slab right across the stair flight
    raw["elements"].append(
        {
            "id": "slab_l2_solid",
            "kind": "extrude",
            "category": "slab",
            "level": "L2",
            "material": "concrete",
            "profile": {"kind": "rectangle", "width": 12.0, "depth": 12.0},
            "z_base": 2.2,
            "height": 0.35,
        }
    )
    raw["elements"].append(
        {
            "id": "stair_clashing",
            "kind": "stair",
            "style": "straight",
            "level": "L1",
            "material": "warm_stone",
            "origin": [0.0, -3.0, 0.0],
            "direction_deg": 90.0,
            "total_rise": 4.0,
            "width": 2.0,
        }
    )
    with pytest.raises(GeometryGuardError, match="punches through solid slab"):
        compile_gene(parse_design_gene(raw))

    # Cut a stairwell void into slab_l2_solid -> passes cleanly
    raw["elements"][-2]["voids"] = [
        {"kind": "box", "center": [0.0, 1.0, 2.35], "size": [3.2, 9.0, 1.0]}
    ]
    model = compile_gene(parse_design_gene(raw))
    assert any(e.id == "stair_clashing" for e in model.elements)


def test_rpd_hall_backward_compatible_with_v02_guards() -> None:
    rpd_dir = Path(__file__).resolve().parent.parent / "projects" / "rpd_hall"
    if not (rpd_dir / "design_gene.json").exists():
        pytest.skip("projects/rpd_hall not present")
    gene = load_gene(rpd_dir)
    model = compile_gene(gene)
    assert model.metrics["element_count"] >= 40


def test_watch_sse_hot_reload_and_fault_tolerance(tmp_path: Path) -> None:
    gene_file = tmp_path / "design_gene.json"
    gene_file.write_text(json.dumps(_base_gene_dict("WatchModel", height=4.0)), encoding="utf-8")

    srv = SandboxWatchServer(
        gene_paths=[gene_file],
        port=0,
        debounce_sec=0.25,
        poll_interval_sec=0.04,
    )
    srv.start_background()
    received_events: list[tuple[str, dict]] = []
    stop_reader = threading.Event()

    def _sse_reader() -> None:
        req = urllib.request.Request(f"http://127.0.0.1:{srv.port}/events")
        with urllib.request.urlopen(req, timeout=10) as resp:
            ev_name = ""
            for raw_line in resp:
                if stop_reader.is_set():
                    break
                line = raw_line.decode("utf-8").strip()
                if line.startswith("event:"):
                    ev_name = line.split(":", 1)[1].strip()
                elif line.startswith("data:"):
                    data = json.loads(line.split(":", 1)[1].strip())
                    received_events.append((ev_name, data))
                    if ev_name == "model_update" and data.get("version", 0) >= 3:
                        break

    reader = threading.Thread(target=_sse_reader, daemon=True)
    reader.start()
    try:
        # Wait for initial 'connected' event
        deadline = time.monotonic() + 4.0
        while time.monotonic() < deadline and not any(e[0] == "connected" for e in received_events):
            time.sleep(0.05)
        assert any(e[0] == "connected" and e[1]["version"] == 1 for e in received_events)

        # 1) Valid edit -> triggers debounced SSE model_update v2
        updated = _base_gene_dict("WatchModel", height=5.2)
        gene_file.write_text(json.dumps(updated), encoding="utf-8")

        deadline = time.monotonic() + 6.0
        while time.monotonic() < deadline and not any(
            e[0] == "model_update" and e[1].get("version") == 2 for e in received_events
        ):
            time.sleep(0.05)
        updates_v2 = [e[1] for e in received_events if e[0] == "model_update" and e[1].get("version") == 2]
        assert len(updates_v2) == 1
        assert updates_v2[0]["variants"][0]["metrics"]["element_count"] >= 4

        # 2) Invalid edit (column blocking arch) -> backend stays up, emits compile_error, keeps v2
        broken = _base_gene_dict("WatchModel", height=5.2)
        broken["elements"].append(
            {
                "id": "bad_col",
                "kind": "extrude",
                "category": "column",
                "level": "L1",
                "material": "concrete",
                "profile": {"kind": "circle", "radius": 0.3, "center": [0.0, -5.75]},
                "z_base": 0.0,
                "height": 3.5,
            }
        )
        gene_file.write_text(json.dumps(broken), encoding="utf-8")

        deadline = time.monotonic() + 6.0
        while time.monotonic() < deadline and not any(e[0] == "compile_error" for e in received_events):
            time.sleep(0.05)
        errs = [e[1] for e in received_events if e[0] == "compile_error"]
        assert len(errs) >= 1
        assert "blocks the clear opening" in errs[-1]["error"]
        assert srv.version == 2  # Previous valid version preserved

        # 3) Fix JSON -> recovers and emits model_update v3
        recovered = _base_gene_dict("WatchModel", height=6.0)
        gene_file.write_text(json.dumps(recovered), encoding="utf-8")

        deadline = time.monotonic() + 6.0
        while time.monotonic() < deadline and not any(
            e[0] == "model_update" and e[1].get("version") == 3 for e in received_events
        ):
            time.sleep(0.05)
        assert any(e[0] == "model_update" and e[1].get("version") == 3 for e in received_events)

        # Verify index HTML serves watch_mode=True and sidebars collapsed by default
        with urllib.request.urlopen(f"http://127.0.0.1:{srv.port}/", timeout=5) as idx_resp:
            html = idx_resp.read().decode("utf-8")
        assert 'id="left-panel" class="panel collapsed"' in html
        assert 'id="right-panel" class="panel collapsed"' in html
        assert '"watch_mode":true' in html
    finally:
        stop_reader.set()
        srv.shutdown()
        reader.join(timeout=2.0)


def test_compare_export_html_multi_variant(tmp_path: Path) -> None:
    ga = tmp_path / "scheme_a.json"
    gb = tmp_path / "scheme_b.json"
    gc = tmp_path / "scheme_c.json"
    ga.write_text(json.dumps(_base_gene_dict("方案 A 古典", height=4.0)), encoding="utf-8")
    gb.write_text(json.dumps(_base_gene_dict("方案 B 挑高", height=6.0)), encoding="utf-8")
    gc.write_text(json.dumps(_base_gene_dict("方案 C 宏阔", height=7.5)), encoding="utf-8")

    out_html = tmp_path / "compare.html"
    res = runner.invoke(
        app,
        ["preview", "--compare", str(ga), str(gb), str(gc), "--export-html", str(out_html)],
    )
    assert res.exit_code == 0, res.stdout
    info = json.loads(res.stdout)
    assert info["status"] == "ok"
    assert info["variant_count"] == 3

    html = out_html.read_text(encoding="utf-8")
    assert 'id="left-panel" class="panel collapsed"' in html
    assert 'id="right-panel" class="panel collapsed"' in html
    assert 'id="variant-tabs"' in html
    assert 'id="compare-capsule"' in html

    m = re.search(r"const SCENE_DATA = (\{.*?\});", html, flags=re.S)
    assert m is not None
    scene_json = json.loads(m.group(1))
    assert len(scene_json["variants"]) == 3
    names = [v["name"] for v in scene_json["variants"]]
    assert names == ["方案 A 古典", "方案 B 挑高", "方案 C 宏阔"]
    # Scheme B and C have larger solid volume than A
    vols = [v["metrics"]["total_solid_volume_m3"] for v in scene_json["variants"]]
    assert vols[2] > vols[1] > vols[0]


def test_export_glb_binary_header_nodes_vertices_and_materials(tmp_path: Path) -> None:
    pdir = tmp_path / "glb_proj"
    pdir.mkdir()
    raw = _base_gene_dict("GlbPavilion", height=4.5)
    (pdir / "design_gene.json").write_text(json.dumps(raw), encoding="utf-8")

    out_glb = tmp_path / "pavilion.glb"
    res = runner.invoke(app, ["export-glb", "--dir", str(pdir), "-o", str(out_glb)])
    assert res.exit_code == 0, res.stdout
    info = json.loads(res.stdout)
    assert info["status"] == "ok"
    assert info["format"] == "glb"
    assert info["version"] == 2

    data = out_glb.read_bytes()
    magic, version, total_len = struct.unpack_from("<III", data, 0)
    assert magic == 0x46546C67  # "glTF"
    assert version == 2
    assert total_len == len(data)

    # Chunk 0: JSON
    json_len, json_type = struct.unpack_from("<II", data, 12)
    assert json_type == 0x4E4F534A  # "JSON"
    gltf = json.loads(data[20 : 20 + json_len].decode("utf-8"))

    # Chunk 1: BIN
    bin_offset = 20 + json_len
    bin_len, bin_type = struct.unpack_from("<II", data, bin_offset)
    assert bin_type == 0x004E4942  # "BIN\0"
    assert bin_len == gltf["buffers"][0]["byteLength"]

    # Verify nodes, vertices, and materials match compiled model
    compiled = compile_gene(parse_design_gene(raw))
    expected_ids = [e.id for e in compiled.elements]
    glb_node_names = [n["name"] for n in gltf["nodes"]]
    assert glb_node_names == expected_ids
    assert info["node_count"] == len(expected_ids)

    pos_vert_sum = sum(
        gltf["accessors"][m["primitives"][0]["attributes"]["POSITION"]]["count"]
        for m in gltf["meshes"]
    )
    assert pos_vert_sum == info["vertex_count"]
    assert pos_vert_sum > 100

    # Verify glass has BLEND alphaMode and opaque materials have OPAQUE
    mats_by_name = {m["name"]: m for m in gltf["materials"]}
    assert "glass" in mats_by_name
    assert mats_by_name["glass"]["alphaMode"] == "BLEND"
    assert mats_by_name["glass"]["pbrMetallicRoughness"]["baseColorFactor"][3] < 0.99
    assert mats_by_name["warm_stone"]["alphaMode"] == "OPAQUE"
