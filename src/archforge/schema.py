"""Design Gene data models and safe parametric expression resolver for archforge."""

from __future__ import annotations

import ast
import math
import operator
import re
from typing import Annotated, Any, Literal, Union

from pydantic import BaseModel, BeforeValidator, Field, field_validator, model_validator


def _coerce_point_2d(v: Any) -> Any:
    """Accept 2D [x, y] or 3D [x, y, z] coordinates for 2D XY point fields."""
    if isinstance(v, (list, tuple)) and len(v) == 3:
        return (float(v[0]), float(v[1]))
    return v


Point2D = Annotated[tuple[float, float], BeforeValidator(_coerce_point_2d)]

# ---------------------------------------------------------------------------
# Safe parametric expression resolution ($param)
# ---------------------------------------------------------------------------

_VAR_PATTERN = re.compile(r"\$([A-Za-z_][A-Za-z0-9_]*)")

_SAFE_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
}
_SAFE_UNARYOPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
_SAFE_FUNCS = {
    "min": min,
    "max": max,
    "abs": abs,
    "round": round,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "sqrt": math.sqrt,
    "floor": math.floor,
    "ceil": math.ceil,
}
_SAFE_CONSTS = {"pi": math.pi}


def _eval_ast(node: ast.AST, env: dict[str, float]) -> float:
    if isinstance(node, ast.Expression):
        return _eval_ast(node.body, env)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.Name):
        if node.id in env:
            return float(env[node.id])
        if node.id in _SAFE_CONSTS:
            return float(_SAFE_CONSTS[node.id])
        raise ValueError(f"Unknown parameter '{node.id}' in expression")
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_BINOPS:
        return float(
            _SAFE_BINOPS[type(node.op)](_eval_ast(node.left, env), _eval_ast(node.right, env))
        )
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_UNARYOPS:
        return float(_SAFE_UNARYOPS[type(node.op)](_eval_ast(node.operand, env)))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _SAFE_FUNCS:
        args = [_eval_ast(a, env) for a in node.args]
        return float(_SAFE_FUNCS[node.func.id](*args))
    raise ValueError(f"Unsupported expression construct: {ast.dump(node)}")


def eval_param_expr(expr: str, params: dict[str, float]) -> float:
    """Evaluate an arithmetic string containing $var references."""
    py_expr = _VAR_PATTERN.sub(r"\1", expr.strip())
    tree = ast.parse(py_expr, mode="eval")
    return _eval_ast(tree, params)


def resolve_params_in_data(data: Any, params: dict[str, float]) -> Any:
    """Recursively resolve any string containing `$var` into a float."""
    if isinstance(data, dict):
        out: dict[str, Any] = {}
        for k, v in data.items():
            if k in ("name", "description", "id", "level", "category", "material", "kind", "type", "code", "code_file"):
                out[k] = v
            else:
                out[k] = resolve_params_in_data(v, params)
        return out
    if isinstance(data, list):
        return [resolve_params_in_data(item, params) for item in data]
    if isinstance(data, str) and "$" in data and _VAR_PATTERN.search(data):
        return eval_param_expr(data, params)
    return data


# ---------------------------------------------------------------------------
# Shared geometry & architectural vocabulary
# ---------------------------------------------------------------------------

CategoryType = Literal[
    "slab",
    "wall",
    "column",
    "arcade",
    "stair",
    "roof",
    "skylight",
    "curtain_wall",
    "railing",
    "monument",
    "mass",
    "figure",
    "site",
]

MaterialType = Literal[
    "warm_stone",
    "travertine",
    "dark_wood",
    "oak_wood",
    "concrete",
    "plaster",
    "dark_steel",
    "bronze",
    "glass",
    "marble",
    "figure_accent",
    "site_contour",
    "water",
]


class ProfileSpec(BaseModel):
    """2D closed profile in XY plane (meters)."""

    kind: Literal["polygon", "spline", "rectangle", "rounded_rectangle", "circle"]
    points: list[Point2D] | None = None
    width: float | None = Field(default=None, gt=0)
    depth: float | None = Field(default=None, gt=0)
    radius: float | None = Field(default=None, gt=0)
    corner_radius: float | None = Field(default=None, gt=0)
    center: Point2D = (0.0, 0.0)
    rotation_deg: float = 0.0

    @model_validator(mode="after")
    def _validate_profile(self) -> "ProfileSpec":
        if self.kind in ("polygon", "spline"):
            if not self.points or len(self.points) < 3:
                raise ValueError(f"Profile '{self.kind}' requires at least 3 points")
        elif self.kind == "rectangle":
            if self.width is None or self.depth is None:
                raise ValueError("Profile 'rectangle' requires 'width' and 'depth'")
        elif self.kind == "rounded_rectangle":
            if self.width is None or self.depth is None:
                raise ValueError("Profile 'rounded_rectangle' requires 'width' and 'depth'")
            cr = self.corner_radius if self.corner_radius is not None else self.radius
            if cr is None:
                cr = min(self.width, self.depth) * 0.15
            self.corner_radius = cr
        elif self.kind == "circle":
            if self.radius is None:
                raise ValueError("Profile 'circle' requires 'radius'")
        return self


class VoidSpec(BaseModel):
    """Boolean cutout volume subtracted from a solid element."""

    kind: Literal["box", "cylinder", "extrude", "arch_opening"]
    # box
    center: tuple[float, float, float] | None = None
    size: tuple[float, float, float] | None = None
    # cylinder / extrude / arch_opening
    center_xy: Point2D = (0.0, 0.0)
    z_base: float = 0.0
    height: float | None = Field(default=None, gt=0)
    radius: float | None = Field(default=None, gt=0)
    profile: ProfileSpec | None = None
    # arch_opening
    width: float | None = Field(default=None, gt=0)
    spring_height: float | None = Field(default=None, gt=0)
    arch_rise: float | None = Field(default=None, gt=0)
    depth: float | None = Field(default=None, gt=0)
    rotation_deg: float = 0.0
    arch_style: Literal["semicircular", "pointed"] = "semicircular"


class LoftSectionSpec(BaseModel):
    """Single horizontal cross-section of a multi-section loft."""

    z: float
    profile: ProfileSpec
    scale: float = Field(default=1.0, gt=0)
    offset_xy: Point2D = (0.0, 0.0)
    twist_deg: float = 0.0


class RepeatSpec(BaseModel):
    """Lightweight declarative array repetition for any architectural element."""

    kind: Literal["linear", "grid", "polar"]
    # linear
    count: int = Field(default=1, ge=1, le=200)
    step: tuple[float, float, float] = (0.0, 0.0, 0.0)
    # grid (translation offsets relative to the base element)
    xs: list[float] = Field(default_factory=list)
    ys: list[float] = Field(default_factory=list)
    zs: list[float] = Field(default_factory=lambda: [0.0])
    exclude: list[Point2D] = Field(default_factory=list)
    # polar (Z-axis rotation around center_xy)
    center_xy: Point2D = (0.0, 0.0)
    start_angle_deg: float = 0.0
    step_angle_deg: float | None = None
    z_step: float = 0.0

    @model_validator(mode="after")
    def _validate_repeat(self) -> "RepeatSpec":
        if self.kind == "grid":
            if not self.xs or not self.ys or not self.zs:
                raise ValueError("RepeatSpec 'grid' requires non-empty 'xs', 'ys', and 'zs'")
            if len(self.xs) * len(self.ys) * len(self.zs) > 400:
                raise ValueError("RepeatSpec 'grid' exceeds max 400 instances")
        elif self.kind == "polar":
            if self.step_angle_deg is None:
                self.step_angle_deg = 360.0 / float(self.count)
        return self


# ---------------------------------------------------------------------------
# Typed Architectural Elements
# ---------------------------------------------------------------------------


class BaseElement(BaseModel):
    id: str = Field(..., min_length=1)
    category: CategoryType = "mass"
    level: str = "L1"
    material: MaterialType = "warm_stone"
    visible: bool = True
    exclude_from_metrics: bool = False
    tags: list[str] = Field(default_factory=list)
    repeat: RepeatSpec | None = None


class ExtrudeElement(BaseElement):
    kind: Literal["extrude"] = "extrude"
    profile: ProfileSpec
    z_base: float = 0.0
    height: float = Field(..., gt=0)
    voids: list[VoidSpec] = Field(default_factory=list)


class LoftElement(BaseElement):
    kind: Literal["loft"] = "loft"
    sections: list[LoftSectionSpec] = Field(..., min_length=2)
    ruled: bool = False
    voids: list[VoidSpec] = Field(default_factory=list)


class SweepElement(BaseElement):
    kind: Literal["sweep"] = "sweep"
    profile: ProfileSpec
    path_points: list[tuple[float, float, float]] = Field(..., min_length=2)
    smooth: bool = True


class FloorSlicerElement(BaseElement):
    """Slices an arbitrary 3D mass (minus void masses) at multiple elevations into floor slabs."""

    kind: Literal["floor_slicer"] = "floor_slicer"
    category: CategoryType = "slab"
    outer_mass: Union[ExtrudeElement, LoftElement]
    void_masses: list[Union[ExtrudeElement, LoftElement]] = Field(default_factory=list)
    elevations: list[float] = Field(..., min_length=1)
    level_ids: list[str] | None = None
    slab_thickness: float = Field(default=0.30, gt=0)

    @model_validator(mode="before")
    @classmethod
    def _default_inline_mass_ids(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        d = dict(data)
        parent_id = str(d.get("id") or "floor_slicer")
        outer = d.get("outer_mass")
        if isinstance(outer, dict) and not outer.get("id"):
            d["outer_mass"] = {**outer, "id": f"{parent_id}_outer_mass"}
        voids = d.get("void_masses")
        if isinstance(voids, list):
            fixed_voids = []
            for idx, vm in enumerate(voids):
                if isinstance(vm, dict) and not vm.get("id"):
                    fixed_voids.append({**vm, "id": f"{parent_id}_void_{idx}"})
                else:
                    fixed_voids.append(vm)
            d["void_masses"] = fixed_voids
        return d


class RibbedSkylightElement(BaseElement):
    """Parametric ribbed skylight: barrel_vault, dome, or freeform wave_shell."""

    kind: Literal["ribbed_skylight"] = "ribbed_skylight"
    category: CategoryType = "skylight"
    material: MaterialType = "dark_steel"
    glass_material: MaterialType = "glass"
    style: Literal["barrel_vault", "dome", "wave_shell"] = "barrel_vault"
    center_xy: Point2D = (0.0, 0.0)
    span_x: float = Field(..., gt=0)
    span_y: float = Field(..., gt=0)
    z_base: float = 0.0
    rise: float = Field(..., gt=0)
    orientation: Literal["x", "y"] = "y"
    rib_spacing: float = Field(default=3.0, gt=0.3)
    rib_count: int | None = Field(default=None, ge=2)
    rib_width: float = Field(default=0.22, gt=0.02)
    rib_depth: float = Field(default=0.35, gt=0.02)
    purlin_count: int = Field(default=5, ge=2)
    glass_thickness: float = Field(default=0.05, gt=0.005)
    wave_amplitude: float = Field(default=1.2, ge=0.0)
    wave_frequency: float = Field(default=1.5, gt=0.0)


class ArcadeElement(BaseElement):
    """Continuous arched colonnade / facade wall along a 2D line segment."""

    kind: Literal["arcade"] = "arcade"
    category: CategoryType = "arcade"
    start: Point2D
    end: Point2D
    z_base: float = 0.0
    arch_count: int | None = Field(default=None, ge=1)
    target_bay_width: float = Field(default=3.4, gt=0.6)
    column_height: float = Field(default=3.2, gt=0.5)
    arch_rise: float = Field(default=1.4, gt=0.2)
    spandrel_height: float = Field(default=0.6, ge=0.0)
    wall_thickness: float = Field(default=0.55, gt=0.1)
    pier_width: float = Field(default=0.65, gt=0.15)
    arch_style: Literal["semicircular", "pointed", "flat"] = "semicircular"
    include_base_and_capital: bool = True


class StairElement(BaseElement):
    """Parametric stair: straight, grand_split, dogleg, or spiral."""

    kind: Literal["stair"] = "stair"
    category: CategoryType = "stair"
    style: Literal["straight", "grand_split", "dogleg", "spiral"] = "straight"
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0)
    direction_deg: float = 90.0  # 0=+X, 90=+Y
    total_rise: float = Field(..., gt=0.3)
    width: float = Field(default=2.0, gt=0.6)
    target_riser: float = Field(default=0.165, gt=0.10, lt=0.25)
    tread_depth: float = Field(default=0.30, gt=0.18, lt=0.50)
    waist_thickness: float = Field(default=0.28, gt=0.08)
    has_stringers: bool = True
    has_handrails: bool = True
    # grand_split / dogleg specific
    landing_ratio: float = Field(default=0.55, gt=0.2, lt=0.85)
    landing_depth: float = Field(default=2.2, gt=0.8)
    upper_wing_width: float | None = Field(default=None, gt=0.6)
    # spiral specific
    inner_radius: float = Field(default=0.35, gt=0.05)
    outer_radius: float = Field(default=1.8, gt=0.6)
    total_angle_deg: float = Field(default=300.0)


class BalustradeElement(BaseElement):
    """Continuous railing / balustrade or solid parapet along a 2D polyline."""

    kind: Literal["balustrade"] = "balustrade"
    category: CategoryType = "railing"
    material: MaterialType = "dark_wood"
    points: list[Point2D] = Field(..., min_length=2)
    z_base: float = 0.0
    height: float = Field(default=1.05, gt=0.3)
    style: Literal["classical", "modern", "parapet"] = "classical"
    post_spacing: float = Field(default=0.65, gt=0.15)
    thickness: float = Field(default=0.16, gt=0.03)
    closed: bool = False


class ScaleFigureElement(BaseElement):
    """1.75 m architectural scale human figure."""

    kind: Literal["scale_figure"] = "scale_figure"
    category: CategoryType = "figure"
    material: MaterialType = "figure_accent"
    position: tuple[float, float, float] = (0.0, 0.0, 0.0)
    yaw_deg: float = 0.0
    height: float = Field(default=1.75, gt=0.5, lt=2.5)




class PointedArcadeElement(BaseElement):
    """Gothic pointed-arch colonnade with tapered molded piers and archivolt ribs."""

    kind: Literal["pointed_arcade"] = "pointed_arcade"
    category: CategoryType = "arcade"
    start: Point2D
    end: Point2D
    z_base: float = 0.0
    bay_count: int | None = Field(default=None, ge=1)
    target_bay_width: float = Field(default=3.6, gt=0.8)
    column_height: float = Field(default=4.2, gt=0.6)
    arch_rise: float = Field(default=2.4, gt=0.3)
    pointedness: float = Field(default=0.55, ge=0.15, le=1.2)
    spandrel_height: float = Field(default=0.75, ge=0.0)
    wall_thickness: float = Field(default=0.65, gt=0.12)
    pier_width: float = Field(default=0.75, gt=0.18)
    pier_taper: float = Field(default=0.14, ge=0.0, le=0.35)
    include_archivolt: bool = True


class RibbedVaultElement(BaseElement):
    """Gothic quadripartite cross-ribbed vault with diagonal groin ribs, bosses, and vaulted web."""

    kind: Literal["ribbed_vault"] = "ribbed_vault"
    category: CategoryType = "roof"
    center_xy: Point2D = (0.0, 0.0)
    span_x: float = Field(..., gt=1.0)
    span_y: float = Field(..., gt=1.0)
    z_base: float = 0.0
    rise: float = Field(default=3.2, gt=0.4)
    bay_count_x: int = Field(default=1, ge=1, le=8)
    bay_count_y: int = Field(default=3, ge=1, le=12)
    pointedness: float = Field(default=0.55, ge=0.15, le=1.2)
    rib_width: float = Field(default=0.24, gt=0.04)
    rib_depth: float = Field(default=0.34, gt=0.06)
    shell_thickness: float = Field(default=0.14, gt=0.03)
    include_web: bool = True
    include_boss: bool = True
    web_material: MaterialType | None = None


class HelicalStairElement(BaseElement):
    """Sculptural open-well helical stair with curved stringers, treads, and swept handrails."""

    kind: Literal["helical_stair"] = "helical_stair"
    category: CategoryType = "stair"
    center_xy: Point2D = (0.0, 0.0)
    z_base: float = 0.0
    total_rise: float = Field(..., gt=0.5)
    inner_radius: float = Field(default=0.9, ge=0.15)
    outer_radius: float = Field(default=2.3, gt=0.7)
    start_angle_deg: float = 0.0
    total_angle_deg: float = 270.0
    tread_thickness: float = Field(default=0.08, gt=0.02, lt=0.25)
    target_riser: float = Field(default=0.165, gt=0.10, lt=0.24)
    include_stringers: bool = True
    include_handrails: bool = True
    handrail_height: float = Field(default=0.98, gt=0.5, lt=1.4)

    @model_validator(mode="after")
    def _check_radii(self) -> "HelicalStairElement":
        if self.outer_radius <= self.inner_radius + 0.35:
            raise ValueError("HelicalStair outer_radius must exceed inner_radius by at least 0.35m")
        if abs(self.total_angle_deg) < 30.0:
            raise ValueError("HelicalStair |total_angle_deg| must be at least 30 degrees")
        return self


class CantileverStairElement(BaseElement):
    """Floating cantilevered stair (wall-embedded shadow-gap or central tapered spine)."""

    kind: Literal["cantilever_stair"] = "cantilever_stair"
    category: CategoryType = "stair"
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0)
    direction_deg: float = 90.0
    total_rise: float = Field(..., gt=0.4)
    width: float = Field(default=1.6, gt=0.6)
    tread_depth: float = Field(default=0.31, gt=0.18, lt=0.50)
    tread_thickness: float = Field(default=0.075, gt=0.025, lt=0.20)
    target_riser: float = Field(default=0.165, gt=0.10, lt=0.24)
    support_mode: Literal["wall_embedded", "central_spine"] = "central_spine"
    embed_side: Literal["left", "right"] = "left"
    include_handrail: bool = True
    handrail_side: Literal["left", "right", "both"] = "right"
    handrail_height: float = Field(default=0.96, gt=0.5, lt=1.4)


class LightScreenElement(BaseElement):
    """Parametric light-and-shadow louver screen or gradient perforated facade/canopy."""

    kind: Literal["light_screen"] = "light_screen"
    category: CategoryType = "curtain_wall"
    material: MaterialType = "oak_wood"
    mount: Literal["linear", "curved", "canopy"] = "linear"
    pattern: Literal["vertical_louvers", "angled_louvers", "diamond_lattice", "gradient_perforated"] = "vertical_louvers"
    # linear mount
    start: Point2D = (-5.0, 0.0)
    end: Point2D = (5.0, 0.0)
    # curved mount
    path_points: list[Point2D] | None = None
    # canopy mount
    center_xy: Point2D = (0.0, 0.0)
    span_x: float = Field(default=10.0, gt=0.5)
    span_y: float = Field(default=10.0, gt=0.5)
    # vertical / blade sizing
    z_base: float = 0.0
    height: float = Field(default=4.5, gt=0.2)
    blade_count: int | None = Field(default=None, ge=2, le=120)
    spacing: float = Field(default=0.45, gt=0.08)
    blade_depth: float = Field(default=0.28, gt=0.03)
    blade_thickness: float = Field(default=0.055, gt=0.01)
    blade_angle_deg: float = 25.0
    gradient_mode: Literal["uniform", "linear", "sine_wave", "center_open"] = "sine_wave"
    gradient_twist_deg: float = 35.0
    rows: int = Field(default=6, ge=2, le=24)

    @field_validator("gradient_mode", mode="before")
    @classmethod
    def _coerce_gradient_mode(cls, v: Any) -> Any:
        if v is None or (isinstance(v, str) and v.strip().lower() in ("none", "flat", "constant", "")):
            return "uniform"
        return v


class TerraceTierSpec(BaseModel):
    """Single terraced floor tier for TerracedMassElement."""

    level: str = "L1"
    z: float
    profile: ProfileSpec
    offset_xy: Point2D = (0.0, 0.0)
    scale: float = Field(default=1.0, gt=0.1)
    rotation_deg: float = 0.0
    eave_overhang: float = Field(default=0.85, ge=0.0, le=5.0)
    slab_thickness: float = Field(default=0.34, gt=0.08)
    parapet_height: float = Field(default=0.95, ge=0.0, le=2.5)
    void_profile: ProfileSpec | None = None


class TerracedMassElement(BaseElement):
    """Freeform eccentric terraced massing with cantilevered overhanging floor slabs and core shell."""

    kind: Literal["terraced_mass"] = "terraced_mass"
    category: CategoryType = "slab"
    material: MaterialType = "concrete"
    shell_material: MaterialType = "travertine"
    tiers: list[TerraceTierSpec] = Field(..., min_length=2)
    include_core_shell: bool = True
    shell_inset_scale: float = Field(default=0.86, gt=0.3, le=1.0)


class SkybridgeElement(BaseElement):
    """Lightweight elevated skybridge with optional arched soffit and glass/steel balustrades."""

    kind: Literal["skybridge"] = "skybridge"
    category: CategoryType = "slab"
    material: MaterialType = "dark_steel"
    glass_material: MaterialType = "glass"
    start: tuple[float, float, float]
    end: tuple[float, float, float]
    width: float = Field(default=2.4, gt=0.8)
    deck_thickness: float = Field(default=0.28, gt=0.08)
    arch_soffit_rise: float = Field(default=0.85, ge=0.0, le=4.0)
    railing_height: float = Field(default=1.10, ge=0.0, le=2.0)
    railing_style: Literal["glass", "steel_bars", "solid_parapet"] = "glass"




class SiteContourLayer(BaseModel):
    """Single stepped contour board layer (extruded from z - thickness up to z)."""

    z: float
    thickness: float = Field(default=0.8, gt=0.02)
    polygon: list[Point2D] = Field(..., min_length=3)


class WaterPlaneSpec(BaseModel):
    """Optional translucent water plane at a specified elevation."""

    z: float
    thickness: float = Field(default=0.25, gt=0.01)
    polygon: list[Point2D] | None = None
    center: Point2D = (0.0, 0.0)
    width: float | None = Field(default=None, gt=0.5)
    depth: float | None = Field(default=None, gt=0.5)

    @model_validator(mode="after")
    def _validate_water(self) -> "WaterPlaneSpec":
        if self.polygon is None and (self.width is None or self.depth is None):
            raise ValueError("WaterPlaneSpec requires either 'polygon' or both 'width' and 'depth'")
        if self.polygon is not None and len(self.polygon) < 3:
            raise ValueError("WaterPlaneSpec 'polygon' requires at least 3 points")
        return self


class SiteBaseElement(BaseElement):
    """Architectural model-grade stepped contour terrain base with optional translucent water plane."""

    kind: Literal["site_base"] = "site_base"
    category: CategoryType = "site"
    material: MaterialType = "site_contour"
    water_material: MaterialType = "water"
    contours: list[SiteContourLayer] = Field(..., min_length=1)
    water_plane: WaterPlaneSpec | None = None



class CustomB123dElement(BaseElement):
    """Protected custom build123d geometry escape hatch (AST-checked + subprocess-isolated)."""

    kind: Literal["custom_b123d"] = "custom_b123d"
    category: CategoryType = "mass"
    code: str | None = None
    code_file: str | None = None
    params: dict[str, Any] = Field(default_factory=dict)
    timeout_sec: float = Field(default=5.0, gt=0.1, le=60.0)

    @model_validator(mode="after")
    def _validate_code_source(self) -> "CustomB123dElement":
        has_inline = bool(self.code and self.code.strip())
        has_file = bool(self.code_file and self.code_file.strip())
        if not has_inline and not has_file:
            raise ValueError("CustomB123dElement requires either 'code' or 'code_file'")
        return self


ElementSpec = Annotated[
    Union[
        ExtrudeElement,
        LoftElement,
        SweepElement,
        FloorSlicerElement,
        RibbedSkylightElement,
        ArcadeElement,
        StairElement,
        BalustradeElement,
        ScaleFigureElement,
        PointedArcadeElement,
        RibbedVaultElement,
        HelicalStairElement,
        CantileverStairElement,
        LightScreenElement,
        TerracedMassElement,
        SkybridgeElement,
        SiteBaseElement,
        CustomB123dElement,
    ],
    Field(discriminator="kind"),
]


class LevelSpec(BaseModel):
    id: str = Field(..., min_length=1)
    name: str
    elevation: float
    floor_to_floor: float = Field(default=4.0, ge=0)


class CameraPreset(BaseModel):
    name: str
    position: tuple[float, float, float]  # Z-up meters
    target: tuple[float, float, float]  # Z-up meters


class DesignGene(BaseModel):
    """Root parametric architectural Design Gene."""

    name: str = Field(..., min_length=1)
    description: str = ""
    units: Literal["m"] = "m"
    params: dict[str, float] = Field(default_factory=dict)
    levels: list[LevelSpec] = Field(default_factory=list)
    camera_presets: list[CameraPreset] = Field(default_factory=list)
    elements: list[ElementSpec] = Field(default_factory=list)

    @field_validator("levels")
    @classmethod
    def _unique_level_ids(cls, v: list[LevelSpec]) -> list[LevelSpec]:
        ids = [lvl.id for lvl in v]
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate level IDs in DesignGene")
        return v

    @field_validator("elements")
    @classmethod
    def _unique_element_ids(cls, v: list[ElementSpec]) -> list[ElementSpec]:
        ids = [el.id for el in v]
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate element IDs in DesignGene")
        return v


def _normalize_element_types(obj: Any) -> Any:
    """Allow `type` as an alias for `kind` on element dicts (e.g. type: 'custom_b123d')."""
    if isinstance(obj, list):
        return [_normalize_element_types(item) for item in obj]
    if isinstance(obj, dict):
        d = {k: _normalize_element_types(v) for k, v in obj.items()}
        if "kind" not in d and "type" in d and isinstance(d["type"], str):
            d["kind"] = d.pop("type")
        return d
    return obj


def parse_design_gene(raw: dict[str, Any]) -> DesignGene:
    """Resolve `$param` expressions in raw JSON dict and validate into DesignGene."""
    params = {k: float(v) for k, v in raw.get("params", {}).items()}
    normalized = _normalize_element_types(raw)
    resolved = resolve_params_in_data(normalized, params)
    resolved["params"] = params
    return DesignGene.model_validate(resolved)


# ---------------------------------------------------------------------------
# Patch Specification for `archforge apply`
# ---------------------------------------------------------------------------


class PatchSpec(BaseModel):
    """Declarative patch applied atomically to a Design Gene JSON file."""

    description: str = ""
    set_meta: dict[str, Any] = Field(default_factory=dict)
    set_params: dict[str, float] = Field(default_factory=dict)
    upsert_levels: list[dict[str, Any]] = Field(default_factory=list)
    remove_levels: list[str] = Field(default_factory=list)
    upsert_elements: list[dict[str, Any]] = Field(default_factory=list)
    remove_elements: list[str] = Field(default_factory=list)
    set_camera_presets: list[dict[str, Any]] | None = None
