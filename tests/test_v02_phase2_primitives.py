"""v0.2 Phase 2 real build123d unit tests for the 4 high-taste architectural primitive families."""

from __future__ import annotations

import pytest

from archforge.compiler import GeometryGuardError, compile_gene
from archforge.schema import parse_design_gene


def _compile_single(el_dict: dict) -> list:
    raw = {
        "name": f"Test_{el_dict['id']}",
        "units": "m",
        "params": {},
        "levels": [{"id": "L1", "name": "Ground", "elevation": 0.0, "floor_to_floor": 4.5}],
        "elements": [el_dict],
    }
    model = compile_gene(parse_design_gene(raw))
    assert len(model.elements) >= 1
    for ce in model.elements:
        assert ce.shape.is_valid
        assert ce.volume > 0.0
    return model.elements


@pytest.mark.parametrize("pointedness,bay_count", [(0.25, 3), (0.65, 5), (1.1, None)])
def test_pointed_arcade_parametric_stability(pointedness: float, bay_count: int | None) -> None:
    el = {
        "id": "gothic_arcade",
        "kind": "pointed_arcade",
        "level": "L1",
        "material": "warm_stone",
        "start": [-8.0, 0.0],
        "end": [8.0, 0.0],
        "z_base": 0.0,
        "bay_count": bay_count,
        "target_bay_width": 3.5,
        "column_height": 4.0,
        "arch_rise": 2.3,
        "pointedness": pointedness,
        "pier_taper": 0.16,
        "include_archivolt": True,
    }
    compiled = _compile_single(el)
    assert compiled[0].meta["bay_count"] >= 3
    assert compiled[0].volume > 10.0


def test_pointed_arcade_column_guard_integration() -> None:
    raw = {
        "name": "PointedGuard",
        "units": "m",
        "elements": [
            {
                "id": "pa_1",
                "kind": "pointed_arcade",
                "level": "L1",
                "start": [-6.0, 0.0],
                "end": [6.0, 0.0],
                "bay_count": 3,
                "column_height": 3.8,
                "arch_rise": 2.0,
            },
            {
                "id": "col_in_middle_arch",
                "kind": "extrude",
                "category": "column",
                "level": "L1",
                "profile": {"kind": "circle", "radius": 0.25, "center": [0.0, 0.0]},
                "z_base": 0.0,
                "height": 3.5,
            },
        ],
    }
    with pytest.raises(GeometryGuardError, match="blocks the clear opening"):
        compile_gene(parse_design_gene(raw))


@pytest.mark.parametrize("bx,by,include_web", [(1, 2, True), (2, 3, False)])
def test_ribbed_vault_parametric_stability(bx: int, by: int, include_web: bool) -> None:
    el = {
        "id": "vault_main",
        "kind": "ribbed_vault",
        "level": "L1",
        "material": "warm_stone",
        "web_material": "plaster",
        "center_xy": [0.0, 0.0],
        "span_x": 10.0,
        "span_y": 15.0,
        "z_base": 6.0,
        "rise": 3.4,
        "bay_count_x": bx,
        "bay_count_y": by,
        "pointedness": 0.6,
        "include_web": include_web,
        "include_boss": True,
    }
    compiled = _compile_single(el)
    assert len(compiled) == (2 if include_web else 1)


@pytest.mark.parametrize("angle,r_in,r_out", [(270.0, 0.9, 2.3), (-360.0, 0.45, 1.85)])
def test_helical_stair_parametric_stability(angle: float, r_in: float, r_out: float) -> None:
    el = {
        "id": "helix_1",
        "kind": "helical_stair",
        "level": "L1",
        "material": "oak_wood",
        "center_xy": [0.0, 0.0],
        "z_base": 0.0,
        "total_rise": 4.2,
        "inner_radius": r_in,
        "outer_radius": r_out,
        "total_angle_deg": angle,
        "include_stringers": True,
        "include_handrails": True,
    }
    compiled = _compile_single(el)
    assert compiled[0].meta["step_count"] >= 20


@pytest.mark.parametrize("support_mode,embed_side", [("central_spine", "left"), ("wall_embedded", "right")])
def test_cantilever_stair_parametric_stability(support_mode: str, embed_side: str) -> None:
    el = {
        "id": "cant_1",
        "kind": "cantilever_stair",
        "level": "L1",
        "material": "travertine",
        "origin": [0.0, 0.0, 0.0],
        "direction_deg": 45.0,
        "total_rise": 3.8,
        "width": 1.6,
        "support_mode": support_mode,
        "embed_side": embed_side,
        "include_handrail": True,
        "handrail_side": "both",
    }
    compiled = _compile_single(el)
    assert compiled[0].meta["support_mode"] == support_mode


@pytest.mark.parametrize(
    "mount,pattern,gradient_mode",
    [
        ("linear", "vertical_louvers", "sine_wave"),
        ("curved", "gradient_perforated", "center_open"),
        ("canopy", "angled_louvers", "linear"),
        ("linear", "diamond_lattice", "uniform"),
    ],
)
def test_light_screen_all_mounts_and_patterns(mount: str, pattern: str, gradient_mode: str) -> None:
    el = {
        "id": f"screen_{mount}_{pattern}",
        "kind": "light_screen",
        "level": "L1",
        "material": "oak_wood",
        "mount": mount,
        "pattern": pattern,
        "start": [-6.0, 0.0],
        "end": [6.0, 0.0],
        "path_points": [[-6.0, 0.0], [-2.0, 2.2], [2.5, 2.4], [6.5, -0.5]],
        "center_xy": [0.0, 0.0],
        "span_x": 10.0,
        "span_y": 12.0,
        "z_base": 0.0,
        "height": 4.2,
        "spacing": 0.75,
        "gradient_mode": gradient_mode,
        "rows": 4,
    }
    compiled = _compile_single(el)
    assert compiled[0].volume > 0.1


def test_terraced_mass_with_void_and_shell() -> None:
    el = {
        "id": "terrace_body",
        "kind": "terraced_mass",
        "level": "L1",
        "material": "concrete",
        "shell_material": "travertine",
        "include_core_shell": True,
        "tiers": [
            {
                "level": "L1",
                "z": 0.0,
                "profile": {
                    "kind": "spline",
                    "points": [[-8, -5], [8, -6], [9, 5], [-7, 6]],
                },
                "offset_xy": [0.0, 0.0],
                "scale": 1.0,
                "eave_overhang": 0.9,
                "parapet_height": 0.9,
                "void_profile": {"kind": "circle", "radius": 2.4, "center": [0.0, 0.0]},
            },
            {
                "level": "L2",
                "z": 4.2,
                "profile": {
                    "kind": "spline",
                    "points": [[-8, -5], [8, -6], [9, 5], [-7, 6]],
                },
                "offset_xy": [1.8, -1.2],
                "scale": 0.88,
                "rotation_deg": 8.0,
                "eave_overhang": 1.2,
                "parapet_height": 1.0,
                "void_profile": {"kind": "circle", "radius": 2.6, "center": [0.4, -0.3]},
            },
            {
                "level": "L3",
                "z": 8.4,
                "profile": {
                    "kind": "spline",
                    "points": [[-8, -5], [8, -6], [9, 5], [-7, 6]],
                },
                "offset_xy": [3.4, -2.0],
                "scale": 0.74,
                "rotation_deg": 16.0,
                "eave_overhang": 1.4,
                "parapet_height": 1.0,
            },
        ],
    }
    compiled = _compile_single(el)
    # 3 floor slabs + 1 recessed core shell
    assert len(compiled) == 4
    slabs = [c for c in compiled if c.category == "slab"]
    assert len(slabs) == 3
    assert all(s.area_xy > 30.0 for s in slabs)


@pytest.mark.parametrize("railing_style,arch_rise", [("glass", 0.9), ("steel_bars", 0.0), ("solid_parapet", 0.6)])
def test_skybridge_all_styles(railing_style: str, arch_rise: float) -> None:
    el = {
        "id": f"bridge_{railing_style}",
        "kind": "skybridge",
        "level": "L1",
        "material": "dark_steel",
        "glass_material": "glass",
        "start": [-5.0, 0.0, 4.5],
        "end": [5.0, 1.5, 4.5],
        "width": 2.4,
        "arch_soffit_rise": arch_rise,
        "railing_height": 1.1,
        "railing_style": railing_style,
    }
    compiled = _compile_single(el)
    if railing_style == "glass":
        assert len(compiled) == 2
        assert any(c.material == "glass" for c in compiled)
    else:
        assert len(compiled) == 1
