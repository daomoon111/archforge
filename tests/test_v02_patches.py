"""v0.2 Patch tests: Element-level LRU hash cache (anti-dirty-cache) and stepped contour `site_base`."""

from __future__ import annotations

import copy
import json
import struct
from pathlib import Path

from archforge.compiler import clear_compile_cache, compile_gene
from archforge.export_glb import build_glb_bytes
from archforge.sandbox_3d import _tessellate_to_threejs, clear_tess_cache
from archforge.schema import parse_design_gene
from archforge.state import load_gene


def _sample_gene_raw() -> dict:
    return {
        "name": "CacheAndSiteTest",
        "units": "m",
        "params": {"wall_h": 4.2},
        "levels": [
            {"id": "L1", "name": "Ground", "elevation": 0.0, "floor_to_floor": 4.2},
            {"id": "L2", "name": "Upper", "elevation": 4.2, "floor_to_floor": 4.0},
        ],
        "elements": [
            {
                "id": "slab_l1",
                "kind": "extrude",
                "category": "slab",
                "level": "L1",
                "material": "travertine",
                "profile": {"kind": "rectangle", "width": 12.0, "depth": 10.0},
                "z_base": -0.3,
                "height": 0.3,
            },
            {
                "id": "wall_north",
                "kind": "extrude",
                "category": "wall",
                "level": "L1",
                "material": "warm_stone",
                "profile": {"kind": "rectangle", "width": 12.0, "depth": 0.4, "center": [0.0, 4.8]},
                "z_base": 0.0,
                "height": "$wall_h",
                "voids": [
                    {"kind": "box", "center": [0.0, 4.8, 1.5], "size": [2.0, 0.8, 2.2]}
                ],
            },
            {
                "id": "screen_west",
                "kind": "light_screen",
                "level": "L1",
                "material": "oak_wood",
                "mount": "linear",
                "pattern": "vertical_louvers",
                "start": [-5.8, -4.5],
                "end": [-5.8, 4.5],
                "z_base": 0.0,
                "height": 4.0,
                "spacing": 0.75,
            },
            {
                "id": "helix_stair",
                "kind": "helical_stair",
                "level": "L1",
                "material": "oak_wood",
                "center_xy": [2.0, 0.0],
                "z_base": 0.0,
                "total_rise": 4.2,
                "inner_radius": 0.7,
                "outer_radius": 1.8,
                "total_angle_deg": 240.0,
            },
            {
                "id": "fig_1",
                "kind": "scale_figure",
                "level": "L2",
                "position": [-2.0, 0.0, 4.2],
            },
        ],
    }


def test_element_hash_cache_hits_and_matches_cold_compile() -> None:
    clear_compile_cache()
    clear_tess_cache()

    raw_v1 = _sample_gene_raw()
    m1 = compile_gene(parse_design_gene(raw_v1))
    assert m1.metrics["cache_hits"] == 0
    assert m1.metrics["cache_misses"] == 5

    # Populate tessellation cache for v1
    for el in m1.elements:
        _tessellate_to_threejs(el)

    # Modify ONLY 1 element (wall_north height via param) -> 4 hits, 1 miss
    raw_v2 = copy.deepcopy(raw_v1)
    raw_v2["params"]["wall_h"] = 5.4
    m2_cached = compile_gene(parse_design_gene(raw_v2), use_cache=True)
    assert m2_cached.metrics["cache_hits"] == 4
    assert m2_cached.metrics["cache_misses"] == 1

    # Compare cached compile against full cold compile -> geometry & metrics 100% identical
    m2_cold = compile_gene(parse_design_gene(raw_v2), use_cache=False)
    assert m2_cached.metrics["total_solid_volume_m3"] == m2_cold.metrics["total_solid_volume_m3"]
    assert m2_cached.metrics["gross_floor_area_m2"] == m2_cold.metrics["gross_floor_area_m2"]
    assert len(m2_cached.elements) == len(m2_cold.elements)
    for ec, er in zip(m2_cached.elements, m2_cold.elements):
        assert ec.id == er.id
        assert ec.volume == er.volume
        assert ec.bbox == er.bbox
        tc = _tessellate_to_threejs(ec)
        tr = _tessellate_to_threejs(er)
        assert tc["vertex_count"] == tr["vertex_count"]
        assert tc["triangle_count"] == tr["triangle_count"]


def test_element_cache_invalidates_on_void_and_level_changes() -> None:
    clear_compile_cache()
    raw = _sample_gene_raw()
    compile_gene(parse_design_gene(raw))

    # 1) Change boolean void on wall_north -> exactly wall_north misses, other 4 hit
    raw_void = copy.deepcopy(raw)
    raw_void["elements"][1]["voids"][0]["size"] = [3.0, 0.8, 2.2]
    mv = compile_gene(parse_design_gene(raw_void))
    assert mv.metrics["cache_hits"] == 4
    assert mv.metrics["cache_misses"] == 1

    # 2) Change L2 elevation globally -> fig_1 (on L2) MUST miss, 4 elements on L1 hit
    raw_lv = copy.deepcopy(raw_void)
    raw_lv["levels"][1]["elevation"] = 4.6
    ml = compile_gene(parse_design_gene(raw_lv))
    assert ml.metrics["cache_hits"] == 4
    assert ml.metrics["cache_misses"] == 1


def test_site_base_metric_isolation_and_glb_water_blend() -> None:
    raw_no_site = _sample_gene_raw()
    m_base = compile_gene(parse_design_gene(raw_no_site), use_cache=False)

    raw_with_site = copy.deepcopy(raw_no_site)
    raw_with_site["elements"].append(
        {
            "id": "stepped_cliff",
            "kind": "site_base",
            "level": "L1",
            "material": "site_contour",
            "water_material": "water",
            "contours": [
                {"z": -0.3, "thickness": 0.9, "polygon": [[-10, -8], [10, -8], [10, 8], [-10, 8]]},
                {"z": -1.2, "thickness": 0.9, "polygon": [[-13, -10], [13, -10], [13, 10], [-13, 10]]},
                {"z": -2.1, "thickness": 0.9, "polygon": [[-16, -14], [16, -14], [16, 12], [-16, 12]]},
            ],
            "water_plane": {
                "z": -1.8,
                "thickness": 0.25,
                "polygon": [[-16, -14], [16, -14], [16, -7], [-16, -7]],
            },
        }
    )
    m_site = compile_gene(parse_design_gene(raw_with_site), use_cache=False)

    # Site adds 2 renderable elements (contours + water), both valid B-Rep
    assert len(m_site.elements) == len(m_base.elements) + 2
    site_els = [e for e in m_site.elements if e.category == "site"]
    assert len(site_els) == 2
    assert all(e.shape.is_valid and e.volume > 10.0 for e in site_els)

    # Strict architectural metric isolation: GFA, floor areas, building volume, and clear height unchanged!
    assert m_site.metrics["gross_floor_area_m2"] == m_base.metrics["gross_floor_area_m2"]
    assert m_site.metrics["floor_areas_by_level_m2"] == m_base.metrics["floor_areas_by_level_m2"]
    assert m_site.metrics["total_solid_volume_m3"] == m_base.metrics["total_solid_volume_m3"]
    assert m_site.metrics["clear_height_m"] == m_base.metrics["clear_height_m"]

    # Verify GLB includes site_contour (OPAQUE) and water (BLEND)
    glb_bytes, stats = build_glb_bytes(m_site)
    jlen, _ = struct.unpack_from("<II", glb_bytes, 12)
    gltf = json.loads(glb_bytes[20 : 20 + jlen].decode("utf-8"))
    mats = {m["name"]: m for m in gltf["materials"]}
    assert mats["site_contour"]["alphaMode"] == "OPAQUE"
    assert mats["water"]["alphaMode"] == "BLEND"
    assert mats["water"]["pbrMetallicRoughness"]["baseColorFactor"][3] < 0.99
    assert stats["node_count"] == len(m_site.elements)


def test_cliff_library_both_schemes_share_site_base() -> None:
    root = Path(__file__).resolve().parent.parent / "projects" / "cliff_library"
    ga = load_gene(root / "scheme_a")
    gb = load_gene(root / "scheme_b")
    ma = compile_gene(ga)
    mb = compile_gene(gb)
    assert any(e.id == "cliff_site_contours" and e.category == "site" for e in ma.elements)
    assert any(e.id == "cliff_site_contours_water" and e.category == "site" for e in ma.elements)
    assert any(e.id == "cliff_site_contours" and e.category == "site" for e in mb.elements)
    assert any(e.id == "cliff_site_contours_water" and e.category == "site" for e in mb.elements)
    # Second compile of scheme_b hits cache on shared site_base + all elements
    mb2 = compile_gene(gb)
    assert mb2.metrics["cache_hits"] == len(gb.elements)
    assert mb2.metrics["cache_misses"] == 0
