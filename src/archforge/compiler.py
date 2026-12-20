"""Design Gene compiler: compiles parametric DesignGene into OpenCASCADE B-Rep solids & metrics."""

from __future__ import annotations

import hashlib
import json
import math
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from build123d import Axis, Shape

from .primitives import (
    build_arcade,
    build_balustrade,
    build_extrude,
    build_loft,
    build_scale_figure,
    build_stair,
    build_sweep,
    generate_ribbed_skylight,
    slice_floors_from_mass,
)
from .primitives_v02 import (
    build_cantilever_stair,
    build_helical_stair,
    build_light_screen,
    build_pointed_arcade,
    build_ribbed_vault,
    build_site_base,
    build_skybridge,
    build_terraced_mass,
)
from .escape_hatch import (
    EscapeHatchError,
    PersistentEscapeHatchSession,
    execute_custom_b123d,
    resolve_custom_code,
)
from .schema import (
    CustomB123dElement,
    RepeatSpec,
    ArcadeElement,
    CantileverStairElement,
    HelicalStairElement,
    LightScreenElement,
    PointedArcadeElement,
    RibbedVaultElement,
    SiteBaseElement,
    SkybridgeElement,
    TerracedMassElement,
    BalustradeElement,
    DesignGene,
    ExtrudeElement,
    FloorSlicerElement,
    LoftElement,
    RibbedSkylightElement,
    ScaleFigureElement,
    StairElement,
    SweepElement,
)


class GeometryGuardError(ValueError):
    """Raised when one of the 3 baseline geometric integrity guards is violated."""


@dataclass
class CompiledElement:
    id: str
    source_id: str
    kind: str
    category: str
    level: str
    material: str
    visible: bool
    shape: Shape
    volume: float
    bbox: dict[str, list[float]]
    area_xy: float = 0.0
    meta: dict[str, Any] = field(default_factory=dict)
    cache_key: str = ""
    exclude_from_metrics: bool = False
    instance_id: str = ""
    repeat_transform: tuple[tuple[float, float, float], float, tuple[float, float]] | None = None

    def __post_init__(self) -> None:
        if not self.instance_id:
            self.instance_id = self.source_id


@dataclass
class CompiledModel:
    gene: DesignGene
    elements: list[CompiledElement]
    metrics: dict[str, Any]
    warnings: list[str] = field(default_factory=list)
    errors: list[dict[str, Any]] = field(default_factory=list)



# ---------------------------------------------------------------------------
# Element-level LRU Hash Cache (keeps `--watch` hot-reload sub-second)
# ---------------------------------------------------------------------------

_ELEMENT_CACHE_MAX = 256
_ELEMENT_CACHE: "OrderedDict[str, tuple[list[CompiledElement], list[str]]]" = OrderedDict()
_ELEMENT_CACHE_LOCK = threading.Lock()


def clear_compile_cache() -> None:
    """Clear the in-memory B-Rep element compilation cache."""
    with _ELEMENT_CACHE_LOCK:
        _ELEMENT_CACHE.clear()


def _element_cache_key(el: Any, gene: DesignGene, base_dir: Path | None = None) -> str:
    """Compute a stable SHA-256 key from resolved element spec + dependent level elevations."""
    levels_by_id = {
        lv.id: {"elevation": lv.elevation, "floor_to_floor": lv.floor_to_floor}
        for lv in gene.levels
    }
    if isinstance(el, (FloorSlicerElement, TerracedMassElement)):
        level_ctx: Any = sorted(levels_by_id.items())
    else:
        level_ctx = levels_by_id.get(getattr(el, "level", ""), None)

    payload: dict[str, Any] = {
        "element": el.model_dump(mode="json"),
        "level_ctx": level_ctx,
    }
    if isinstance(el, CustomB123dElement):
        try:
            code_txt = resolve_custom_code(el.code, el.code_file, base_dir=base_dir)
            payload["resolved_code_sha256"] = hashlib.sha256(code_txt.encode("utf-8")).hexdigest()
        except EscapeHatchError:
            payload["resolved_code_sha256"] = None
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _cache_get(key: str) -> tuple[list[CompiledElement], list[str]] | None:
    with _ELEMENT_CACHE_LOCK:
        hit = _ELEMENT_CACHE.get(key)
        if hit is not None:
            _ELEMENT_CACHE.move_to_end(key)
        return hit


def _cache_put(key: str, items: list[CompiledElement], warns: list[str]) -> None:
    with _ELEMENT_CACHE_LOCK:
        _ELEMENT_CACHE[key] = (items, warns)
        _ELEMENT_CACHE.move_to_end(key)
        while len(_ELEMENT_CACHE) > _ELEMENT_CACHE_MAX:
            _ELEMENT_CACHE.popitem(last=False)


def _bbox_dict(shape: Shape) -> dict[str, list[float]]:
    bb = shape.bounding_box()
    return {
        "min": [round(bb.min.X, 4), round(bb.min.Y, 4), round(bb.min.Z, 4)],
        "max": [round(bb.max.X, 4), round(bb.max.Y, 4), round(bb.max.Z, 4)],
    }


def _estimate_horizontal_area(shape: Shape) -> float:
    """Estimate top horizontal area of a slab-like solid (faces with normal ~ +Z)."""
    area = 0.0
    for f in shape.faces():
        try:
            n = f.normal_at()
            if n.Z > 0.92:
                area += f.area
        except Exception:
            continue
    return round(area, 3)


def _validate_solid(el_id: str, shape: Shape) -> float:
    """Guard 1: Verify B-Rep solid validity and strictly positive finite volume."""
    if shape is None:
        raise GeometryGuardError(f"Element '{el_id}' produced null B-Rep shape")
    if not bool(shape.is_valid):
        raise GeometryGuardError(f"Element '{el_id}' produced invalid B-Rep topology")
    vol = float(shape.volume)
    if not math.isfinite(vol) or vol <= 1e-9:
        raise GeometryGuardError(
            f"Element '{el_id}' produced non-positive volume ({vol:.6g} m³)"
        )
    return vol


def _bboxes_overlap_3d(a: dict[str, list[float]], b: dict[str, list[float]], tol: float = 0.01) -> bool:
    return (
        a["min"][0] < b["max"][0] - tol
        and a["max"][0] > b["min"][0] + tol
        and a["min"][1] < b["max"][1] - tol
        and a["max"][1] > b["min"][1] + tol
        and a["min"][2] < b["max"][2] - tol
        and a["max"][2] > b["min"][2] + tol
    )


def _check_stairs_vs_slabs(compiled: list[CompiledElement]) -> None:
    """Guard 2: Stairs must not illegally punch through unperforated solid floor slabs."""
    stairs = [e for e in compiled if e.category == "stair"]
    slabs = [e for e in compiled if e.category == "slab"]
    if not stairs or not slabs:
        return

    for st in stairs:
        st_z_min = st.bbox["min"][2]
        st_z_max = st.bbox["max"][2]
        st_width_est = max(
            0.6,
            min(st.bbox["max"][0] - st.bbox["min"][0], st.bbox["max"][1] - st.bbox["min"][1]),
        )
        # Allow minor flush landing/handrail seam contact (<= 0.20 m³), flag true penetration
        vol_threshold = min(0.20, 0.12 * st_width_est)

        for sl in slabs:
            sl_z_min = sl.bbox["min"][2]
            sl_z_max = sl.bbox["max"][2]
            # Skip the supporting base slab that the stair starts from
            if sl_z_max <= st_z_min + 0.35:
                continue
            # Skip slabs above the stair envelope
            if sl_z_min >= st_z_max - 0.10:
                continue
            if not _bboxes_overlap_3d(st.bbox, sl.bbox, tol=0.02):
                continue
            try:
                inter = st.shape & sl.shape
                inter_vol = float(inter.volume)
            except Exception as exc:
                raise GeometryGuardError(
                    f"Boolean collision check failed between stair '{st.id}' and slab '{sl.id}': {exc}"
                ) from exc

            if inter_vol > vol_threshold:
                raise GeometryGuardError(
                    f"Stair '{st.id}' illegally punches through solid slab '{sl.id}' "
                    f"(intersection volume {inter_vol:.3f} m³ > {vol_threshold:.3f} m³)"
                )


def _collect_clear_openings(gene: DesignGene) -> list[dict[str, Any]]:
    """Collect doorway and arch clear opening zones from walls and arcades."""
    openings: list[dict[str, Any]] = []
    for el in gene.elements:
        if isinstance(el, (ExtrudeElement, LoftElement)) and el.category in ("wall", "arcade"):
            for idx, v in enumerate(el.voids):
                if v.kind == "arch_opening" and v.width and v.spring_height and v.arch_rise and v.depth:
                    openings.append(
                        {
                            "label": f"{el.id} arch_opening[{idx}]",
                            "cx": float(v.center_xy[0]),
                            "cy": float(v.center_xy[1]),
                            "z_min": float(v.z_base),
                            "z_max": float(v.z_base + v.spring_height + v.arch_rise),
                            "width": float(v.width),
                            "depth": float(v.depth),
                            "rot_deg": float(v.rotation_deg),
                        }
                    )
                elif v.kind == "box" and v.center and v.size:
                    sx, sy, sz = float(v.size[0]), float(v.size[1]), float(v.size[2])
                    if sx >= sy:
                        width, depth, rot_deg = sx, sy, 0.0
                    else:
                        width, depth, rot_deg = sy, sx, 90.0
                    openings.append(
                        {
                            "label": f"{el.id} door_opening[{idx}]",
                            "cx": float(v.center[0]),
                            "cy": float(v.center[1]),
                            "z_min": float(v.center[2] - sz / 2.0),
                            "z_max": float(v.center[2] + sz / 2.0),
                            "width": width,
                            "depth": depth,
                            "rot_deg": rot_deg,
                        }
                    )
        elif isinstance(el, PointedArcadeElement):
            dx = el.end[0] - el.start[0]
            dy = el.end[1] - el.start[1]
            span = math.hypot(dx, dy)
            if span < 1.0:
                continue
            angle_deg = math.degrees(math.atan2(dy, dx))
            n_bays = el.bay_count or max(1, int(round(span / el.target_bay_width)))
            bay_width = span / n_bays
            pier_w = min(el.pier_width, bay_width * 0.42)
            open_w = max(0.45, bay_width - pier_w)
            ux, uy = dx / span, dy / span
            for i in range(n_bays):
                dist = (i + 0.5) * bay_width
                openings.append(
                    {
                        "label": f"{el.id} pointed_bay[{i}]",
                        "cx": float(el.start[0] + ux * dist),
                        "cy": float(el.start[1] + uy * dist),
                        "z_min": float(el.z_base),
                        "z_max": float(el.z_base + el.column_height + el.arch_rise),
                        "width": float(open_w),
                        "depth": float(el.wall_thickness),
                        "rot_deg": angle_deg,
                    }
                )
        elif isinstance(el, ArcadeElement):
            dx = el.end[0] - el.start[0]
            dy = el.end[1] - el.start[1]
            span = math.hypot(dx, dy)
            if span < 0.8:
                continue
            angle_deg = math.degrees(math.atan2(dy, dx))
            n_arches = el.arch_count or max(1, int(round(span / el.target_bay_width)))
            bay_width = span / n_arches
            pier_w = min(el.pier_width, bay_width * 0.42)
            open_w = bay_width - pier_w
            ux, uy = dx / span, dy / span
            for i in range(n_arches):
                dist = (i + 0.5) * bay_width
                openings.append(
                    {
                        "label": f"{el.id} arch_bay[{i}]",
                        "cx": float(el.start[0] + ux * dist),
                        "cy": float(el.start[1] + uy * dist),
                        "z_min": float(el.z_base),
                        "z_max": float(el.z_base + el.column_height + el.arch_rise),
                        "width": float(open_w),
                        "depth": float(el.wall_thickness),
                        "rot_deg": angle_deg,
                    }
                )
    return openings


def _check_columns_vs_openings(gene: DesignGene, compiled: list[CompiledElement]) -> None:
    """Guard 3: Structural columns must not block the center of doorways or arch openings."""
    columns = [e for e in compiled if e.category == "column"]
    if not columns:
        return
    openings = _collect_clear_openings(gene)
    if not openings:
        return

    for col in columns:
        cmin = col.bbox["min"]
        cmax = col.bbox["max"]
        corners = [
            (cmin[0], cmin[1]),
            (cmax[0], cmin[1]),
            (cmax[0], cmax[1]),
            (cmin[0], cmax[1]),
        ]
        for op in openings:
            if cmax[2] <= op["z_min"] + 0.05 or cmin[2] >= op["z_max"] - 0.05:
                continue
            rad = math.radians(-op["rot_deg"])
            cos_a = math.cos(rad)
            sin_a = math.sin(rad)
            us: list[float] = []
            vs: list[float] = []
            for px, py in corners:
                rx = px - op["cx"]
                ry = py - op["cy"]
                us.append(rx * cos_a - ry * sin_a)
                vs.append(rx * sin_a + ry * cos_a)
            u_min, u_max = min(us), max(us)
            v_min, v_max = min(vs), max(vs)

            core_half_u = op["width"] * 0.25
            core_half_v = max(op["depth"], 0.35) * 0.55
            if u_min < core_half_u and u_max > -core_half_u and v_min < core_half_v and v_max > -core_half_v:
                raise GeometryGuardError(
                    f"Column '{col.id}' blocks the clear opening center of {op['label']}"
                )


def _run_geometry_guards(gene: DesignGene, compiled: list[CompiledElement]) -> None:
    """Run the 3 baseline geometric integrity guards (restrained to preserve design freedom)."""
    _check_stairs_vs_slabs(compiled)
    _check_columns_vs_openings(gene, compiled)


def _expand_repeat(items: list[CompiledElement], repeat: RepeatSpec | None) -> list[CompiledElement]:
    """Expand compiled base element(s) according to a declarative RepeatSpec using rigid B-Rep transforms."""
    if repeat is None or not items:
        return items

    transforms: list[tuple[tuple[float, float, float], float, tuple[float, float]]] = []
    # Each entry: (translate_xyz, rot_deg, rot_center_xy)
    if repeat.kind == "linear":
        sx, sy, sz = repeat.step
        for i in range(repeat.count):
            transforms.append(((sx * i, sy * i, sz * i), 0.0, (0.0, 0.0)))
    elif repeat.kind == "grid":
        for x in repeat.xs:
            for y in repeat.ys:
                if any(math.hypot(x - ex, y - ey) <= 0.05 for ex, ey in repeat.exclude):
                    continue
                for z in repeat.zs:
                    transforms.append(((float(x), float(y), float(z)), 0.0, (0.0, 0.0)))
    elif repeat.kind == "polar":
        step_ang = float(repeat.step_angle_deg if repeat.step_angle_deg is not None else 360.0 / repeat.count)
        cx, cy = float(repeat.center_xy[0]), float(repeat.center_xy[1])
        for i in range(repeat.count):
            ang = float(repeat.start_angle_deg) + step_ang * i
            dz = float(repeat.z_step) * i
            transforms.append(((0.0, 0.0, dz), ang, (cx, cy)))

    if not transforms:
        return []

    expanded: list[CompiledElement] = []
    multi = len(transforms) > 1
    for idx, ((dx, dy, dz), rot_deg, (cx, cy)) in enumerate(transforms):
        for item in items:
            shp = item.shape
            if abs(rot_deg) > 1e-9:
                shp = shp.rotate(Axis((cx, cy, 0.0), (0.0, 0.0, 1.0)), rot_deg)
            if abs(dx) > 1e-9 or abs(dy) > 1e-9 or abs(dz) > 1e-9:
                shp = shp.translate((dx, dy, dz))
            new_id = f"{item.id}_r{idx:02d}" if multi else item.id
            inst_id = f"{item.source_id}#r{idx:02d}" if multi else (item.instance_id or item.source_id)
            expanded.append(
                CompiledElement(
                    id=new_id,
                    source_id=item.source_id,
                    kind=item.kind,
                    category=item.category,
                    level=item.level,
                    material=item.material,
                    visible=item.visible,
                    shape=shp,
                    volume=item.volume,
                    bbox=_bbox_dict(shp),
                    area_xy=item.area_xy,
                    meta=dict(item.meta),
                    cache_key=item.cache_key,
                    exclude_from_metrics=item.exclude_from_metrics,
                    instance_id=inst_id,
                    repeat_transform=((dx, dy, dz), rot_deg, (cx, cy)),
                )
            )
    return expanded


def _compile_element(
    el: Any,
    compiled: list[CompiledElement],
    warnings: list[str],
    base_dir: Path | None = None,
    escape_session: PersistentEscapeHatchSession | None = None,
) -> None:
    if isinstance(el, ExtrudeElement):
        shape = build_extrude(el)
        vol = _validate_solid(el.id, shape)
        area_xy = _estimate_horizontal_area(shape) if el.category == "slab" else 0.0
        compiled.append(
            CompiledElement(
                id=el.id,
                source_id=el.id,
                kind=el.kind,
                category=el.category,
                level=el.level,
                material=el.material,
                visible=el.visible,
                shape=shape,
                volume=round(vol, 4),
                bbox=_bbox_dict(shape),
                area_xy=area_xy,
            )
        )
    elif isinstance(el, LoftElement):
        shape = build_loft(el)
        vol = _validate_solid(el.id, shape)
        compiled.append(
            CompiledElement(
                id=el.id,
                source_id=el.id,
                kind=el.kind,
                category=el.category,
                level=el.level,
                material=el.material,
                visible=el.visible,
                shape=shape,
                volume=round(vol, 4),
                bbox=_bbox_dict(shape),
            )
        )
    elif isinstance(el, SweepElement):
        shape = build_sweep(el)
        vol = _validate_solid(el.id, shape)
        compiled.append(
            CompiledElement(
                id=el.id,
                source_id=el.id,
                kind=el.kind,
                category=el.category,
                level=el.level,
                material=el.material,
                visible=el.visible,
                shape=shape,
                volume=round(vol, 4),
                bbox=_bbox_dict(shape),
            )
        )
    elif isinstance(el, FloorSlicerElement):
        sliced = slice_floors_from_mass(el)
        for s_item in sliced:
            shape = s_item["shape"]
            vol = _validate_solid(s_item["id"], shape)
            compiled.append(
                CompiledElement(
                    id=s_item["id"],
                    source_id=el.id,
                    kind="floor_slicer",
                    category="slab",
                    level=s_item["level"],
                    material=el.material,
                    visible=el.visible,
                    shape=shape,
                    volume=round(vol, 4),
                    bbox=_bbox_dict(shape),
                    area_xy=s_item["net_area"],
                    meta={"elevation": s_item["elevation"], "net_area_m2": s_item["net_area"]},
                )
            )
    elif isinstance(el, RibbedSkylightElement):
        res = generate_ribbed_skylight(el)
        for sub_key, cat, mat in (
            ("ribs", "roof", el.material),
            ("glass", "curtain_wall", el.glass_material),
        ):
            shape = res[sub_key]
            vol = _validate_solid(f"{el.id}_{sub_key}", shape)
            compiled.append(
                CompiledElement(
                    id=f"{el.id}_{sub_key}",
                    source_id=el.id,
                    kind=el.kind,
                    category=cat,
                    level=el.level,
                    material=mat,
                    visible=el.visible,
                    shape=shape,
                    volume=round(vol, 4),
                    bbox=_bbox_dict(shape),
                    meta=res["meta"],
                )
            )
    elif isinstance(el, ArcadeElement):
        res = build_arcade(el)
        shape = res["shape"]
        vol = _validate_solid(el.id, shape)
        compiled.append(
            CompiledElement(
                id=el.id,
                source_id=el.id,
                kind=el.kind,
                category=el.category,
                level=el.level,
                material=el.material,
                visible=el.visible,
                shape=shape,
                volume=round(vol, 4),
                bbox=_bbox_dict(shape),
                meta=res["meta"],
            )
        )
    elif isinstance(el, StairElement):
        res = build_stair(el)
        warnings.extend(res["warnings"])
        shape = res["shape"]
        vol = _validate_solid(el.id, shape)
        compiled.append(
            CompiledElement(
                id=el.id,
                source_id=el.id,
                kind=el.kind,
                category=el.category,
                level=el.level,
                material=el.material,
                visible=el.visible,
                shape=shape,
                volume=round(vol, 4),
                bbox=_bbox_dict(shape),
                meta=res["meta"],
            )
        )
    elif isinstance(el, BalustradeElement):
        shape = build_balustrade(el)
        vol = _validate_solid(el.id, shape)
        compiled.append(
            CompiledElement(
                id=el.id,
                source_id=el.id,
                kind=el.kind,
                category=el.category,
                level=el.level,
                material=el.material,
                visible=el.visible,
                shape=shape,
                volume=round(vol, 4),
                bbox=_bbox_dict(shape),
            )
        )
    elif isinstance(el, ScaleFigureElement):
        shape = build_scale_figure(el)
        vol = _validate_solid(el.id, shape)
        compiled.append(
            CompiledElement(
                id=el.id,
                source_id=el.id,
                kind=el.kind,
                category="figure",
                level=el.level,
                material=el.material,
                visible=el.visible,
                shape=shape,
                volume=round(vol, 4),
                bbox=_bbox_dict(shape),
                meta={"height_m": el.height},
            )
        )
    elif isinstance(el, PointedArcadeElement):
        res = build_pointed_arcade(el)
        shape = res["shape"]
        vol = _validate_solid(el.id, shape)
        compiled.append(
            CompiledElement(
                id=el.id,
                source_id=el.id,
                kind=el.kind,
                category=el.category,
                level=el.level,
                material=el.material,
                visible=el.visible,
                shape=shape,
                volume=round(vol, 4),
                bbox=_bbox_dict(shape),
                meta=res["meta"],
            )
        )
    elif isinstance(el, RibbedVaultElement):
        res = build_ribbed_vault(el)
        ribs_shape = res["ribs"]
        vol_r = _validate_solid(f"{el.id}_ribs", ribs_shape)
        compiled.append(
            CompiledElement(
                id=f"{el.id}_ribs" if res["web"] is not None else el.id,
                source_id=el.id,
                kind=el.kind,
                category="roof",
                level=el.level,
                material=el.material,
                visible=el.visible,
                shape=ribs_shape,
                volume=round(vol_r, 4),
                bbox=_bbox_dict(ribs_shape),
                meta=res["meta"],
            )
        )
        if res["web"] is not None:
            web_shape = res["web"]
            vol_w = _validate_solid(f"{el.id}_web", web_shape)
            compiled.append(
                CompiledElement(
                    id=f"{el.id}_web",
                    source_id=el.id,
                    kind=el.kind,
                    category="roof",
                    level=el.level,
                    material=el.web_material or el.material,
                    visible=el.visible,
                    shape=web_shape,
                    volume=round(vol_w, 4),
                    bbox=_bbox_dict(web_shape),
                    meta=res["meta"],
                )
            )
    elif isinstance(el, HelicalStairElement):
        res = build_helical_stair(el)
        shape = res["shape"]
        vol = _validate_solid(el.id, shape)
        compiled.append(
            CompiledElement(
                id=el.id,
                source_id=el.id,
                kind=el.kind,
                category=el.category,
                level=el.level,
                material=el.material,
                visible=el.visible,
                shape=shape,
                volume=round(vol, 4),
                bbox=_bbox_dict(shape),
                meta=res["meta"],
            )
        )
    elif isinstance(el, CantileverStairElement):
        res = build_cantilever_stair(el)
        shape = res["shape"]
        vol = _validate_solid(el.id, shape)
        compiled.append(
            CompiledElement(
                id=el.id,
                source_id=el.id,
                kind=el.kind,
                category=el.category,
                level=el.level,
                material=el.material,
                visible=el.visible,
                shape=shape,
                volume=round(vol, 4),
                bbox=_bbox_dict(shape),
                meta=res["meta"],
            )
        )
    elif isinstance(el, LightScreenElement):
        res = build_light_screen(el)
        shape = res["shape"]
        vol = _validate_solid(el.id, shape)
        compiled.append(
            CompiledElement(
                id=el.id,
                source_id=el.id,
                kind=el.kind,
                category=el.category,
                level=el.level,
                material=el.material,
                visible=el.visible,
                shape=shape,
                volume=round(vol, 4),
                bbox=_bbox_dict(shape),
                meta=res["meta"],
            )
        )
    elif isinstance(el, TerracedMassElement):
        res = build_terraced_mass(el)
        for s_item in res["slabs"]:
            shape = s_item["shape"]
            vol = _validate_solid(s_item["id"], shape)
            compiled.append(
                CompiledElement(
                    id=s_item["id"],
                    source_id=el.id,
                    kind=el.kind,
                    category="slab",
                    level=s_item["level"],
                    material=el.material,
                    visible=el.visible,
                    shape=shape,
                    volume=round(vol, 4),
                    bbox=_bbox_dict(shape),
                    area_xy=s_item["net_area"],
                    meta={"elevation": s_item["elevation"], "net_area_m2": s_item["net_area"]},
                )
            )
        if res["shell"] is not None:
            shell_shape = res["shell"]
            vol_sh = _validate_solid(f"{el.id}_shell", shell_shape)
            compiled.append(
                CompiledElement(
                    id=f"{el.id}_shell",
                    source_id=el.id,
                    kind=el.kind,
                    category="wall",
                    level=el.level,
                    material=el.shell_material,
                    visible=el.visible,
                    shape=shell_shape,
                    volume=round(vol_sh, 4),
                    bbox=_bbox_dict(shell_shape),
                    meta=res["meta"],
                )
            )
    elif isinstance(el, SkybridgeElement):
        res = build_skybridge(el)
        s_shape = res["structure"]
        vol_s = _validate_solid(el.id, s_shape)
        compiled.append(
            CompiledElement(
                id=el.id,
                source_id=el.id,
                kind=el.kind,
                category=el.category,
                level=el.level,
                material=el.material,
                visible=el.visible,
                shape=s_shape,
                volume=round(vol_s, 4),
                bbox=_bbox_dict(s_shape),
                area_xy=res["area_xy"],
                meta=res["meta"],
            )
        )
        if res["glass"] is not None:
            g_shape = res["glass"]
            vol_g = _validate_solid(f"{el.id}_glass", g_shape)
            compiled.append(
                CompiledElement(
                    id=f"{el.id}_glass",
                    source_id=el.id,
                    kind=el.kind,
                    category="curtain_wall",
                    level=el.level,
                    material=el.glass_material,
                    visible=el.visible,
                    shape=g_shape,
                    volume=round(vol_g, 4),
                    bbox=_bbox_dict(g_shape),
                    meta=res["meta"],
                )
            )
    elif isinstance(el, SiteBaseElement):
        res = build_site_base(el)
        c_shape = res["contours"]
        vol_c = _validate_solid(el.id, c_shape)
        compiled.append(
            CompiledElement(
                id=el.id,
                source_id=el.id,
                kind=el.kind,
                category="site",
                level=el.level,
                material=el.material,
                visible=el.visible,
                shape=c_shape,
                volume=round(vol_c, 4),
                bbox=_bbox_dict(c_shape),
                area_xy=0.0,
                meta=res["meta"],
            )
        )
        if res["water"] is not None:
            w_shape = res["water"]
            vol_w = _validate_solid(f"{el.id}_water", w_shape)
            compiled.append(
                CompiledElement(
                    id=f"{el.id}_water",
                    source_id=el.id,
                    kind=el.kind,
                    category="site",
                    level=el.level,
                    material=el.water_material,
                    visible=el.visible,
                    shape=w_shape,
                    volume=round(vol_w, 4),
                    bbox=_bbox_dict(w_shape),
                    area_xy=0.0,
                    meta=res["meta"],
                )
            )
    elif isinstance(el, CustomB123dElement):
        code_txt = resolve_custom_code(el.code, el.code_file, base_dir=base_dir)
        shape = execute_custom_b123d(
            code=code_txt,
            params=el.params,
            timeout_sec=el.timeout_sec,
            session=escape_session,
        )
        vol = _validate_solid(el.id, shape)
        area_xy = _estimate_horizontal_area(shape) if el.category == "slab" else 0.0
        compiled.append(
            CompiledElement(
                id=el.id,
                source_id=el.id,
                kind=el.kind,
                category=el.category,
                level=el.level,
                material=el.material,
                visible=el.visible,
                shape=shape,
                volume=round(vol, 4),
                bbox=_bbox_dict(shape),
                area_xy=area_xy,
                meta={"custom_b123d": True, "code_file": el.code_file},
                exclude_from_metrics=bool(el.exclude_from_metrics),
            )
        )
    else:
        raise ValueError(f"Unsupported element type: {type(el)}")


def compile_gene(
    gene: DesignGene,
    use_cache: bool = True,
    base_dir: Path | None = None,
) -> CompiledModel:
    """Compile every element in DesignGene to OpenCASCADE 3D solids and compute architectural metrics."""
    compiled: list[CompiledElement] = []
    warnings: list[str] = []
    errors: list[dict[str, Any]] = []
    cache_hits = 0
    cache_misses = 0

    with PersistentEscapeHatchSession() as escape_session:
        for el in gene.elements:
            ckey = _element_cache_key(el, gene, base_dir=base_dir)
            cached = _cache_get(ckey) if use_cache else None
            if cached is not None:
                cached_items, cached_warns = cached
                compiled.extend(cached_items)
                warnings.extend(cached_warns)
                cache_hits += 1
                continue

            el_items: list[CompiledElement] = []
            el_warns: list[str] = []
            try:
                _compile_element(el, el_items, el_warns, base_dir=base_dir, escape_session=escape_session)
                el_items = _expand_repeat(el_items, getattr(el, "repeat", None))
            except EscapeHatchError as err:
                # Fault-tolerant isolation: record structured error without crashing whole compilation
                errors.append(err.to_dict(el.id))
                warnings.append(f"[{el.id}] {err.error_type}: {err.message}")
                cache_misses += 1
                continue
            except GeometryGuardError:
                raise
            except Exception as exc:
                raise GeometryGuardError(
                    f"Element '{el.id}' failed B-Rep/boolean compilation: {exc}"
                ) from exc

            for item in el_items:
                item.cache_key = ckey
                if getattr(el, "exclude_from_metrics", False):
                    item.exclude_from_metrics = True
            if use_cache:
                _cache_put(ckey, el_items, el_warns)
            compiled.extend(el_items)
            warnings.extend(el_warns)
            cache_misses += 1

    # Run restrained 3-rule baseline geometry guards
    _run_geometry_guards(gene, compiled)

    # Overall scene bounding box (includes site_base for shadows/camera/clipping)
    if compiled:
        min_x = min(c.bbox["min"][0] for c in compiled)
        min_y = min(c.bbox["min"][1] for c in compiled)
        min_z = min(c.bbox["min"][2] for c in compiled)
        max_x = max(c.bbox["max"][0] for c in compiled)
        max_y = max(c.bbox["max"][1] for c in compiled)
        max_z = max(c.bbox["max"][2] for c in compiled)
    else:
        min_x = min_y = min_z = max_x = max_y = max_z = 0.0

    # Strictly isolate `site` context elements from architectural metrics
    arch_elements = [c for c in compiled if c.category != "site" and not c.exclude_from_metrics]
    if arch_elements:
        arch_min_z = min(c.bbox["min"][2] for c in arch_elements)
        arch_max_z = max(c.bbox["max"][2] for c in arch_elements)
        arch_clear_h = round(arch_max_z - arch_min_z, 2)
    else:
        arch_clear_h = round(max_z - min_z, 2)

    floor_areas: dict[str, float] = {}
    for c in arch_elements:
        if c.category == "slab" and c.area_xy > 0:
            floor_areas[c.level] = round(floor_areas.get(c.level, 0.0) + c.area_xy, 2)

    gross_floor_area = round(sum(floor_areas.values()), 2)
    footprint_area = round((max_x - min_x) * (max_y - min_y), 2)
    total_volume = round(sum(c.volume for c in arch_elements), 2)

    metrics = {
        "element_count": len(compiled),
        "gross_floor_area_m2": gross_floor_area,
        "floor_areas_by_level_m2": floor_areas,
        "footprint_bbox_m2": footprint_area,
        "total_solid_volume_m3": total_volume,
        "clear_height_m": arch_clear_h,
        "cache_hits": cache_hits,
        "cache_misses": cache_misses,
        "bbox": {
            "min": [round(min_x, 3), round(min_y, 3), round(min_z, 3)],
            "max": [round(max_x, 3), round(max_y, 3), round(max_z, 3)],
            "size": [
                round(max_x - min_x, 3),
                round(max_y - min_y, 3),
                round(max_z - min_z, 3),
            ],
        },
        "warnings": warnings,
        "errors": errors,
    }

    return CompiledModel(
        gene=gene,
        elements=compiled,
        metrics=metrics,
        warnings=warnings,
        errors=errors,
    )
