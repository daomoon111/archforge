"""Universal 3D architectural geometry & tectonic primitives built on build123d (OpenCASCADE)."""

from __future__ import annotations

import math
from typing import Any

from build123d import (
    Axis,
    Box,
    Circle,
    Compound,
    Cylinder,
    Edge,
    Face,
    Location,
    Plane,
    Polygon,
    Polyline,
    Rectangle,
    RectangleRounded,
    Shape,
    Solid,
    Sphere,
    Spline,
    ThreePointArc,
    Vector,
    Wire,
    extrude,
    loft,
    make_face,
    sweep,
)

from .schema import (
    ArcadeElement,
    BalustradeElement,
    ExtrudeElement,
    FloorSlicerElement,
    LoftElement,
    ProfileSpec,
    RibbedSkylightElement,
    ScaleFigureElement,
    StairElement,
    SweepElement,
    VoidSpec,
)

# ---------------------------------------------------------------------------
# Helpers: 2D profiles & boolean voids
# ---------------------------------------------------------------------------


def _dedup_polygon_points(pts: list[tuple[float, float]]) -> list[tuple[float, float]]:
    cleaned: list[tuple[float, float]] = []
    for p in pts:
        if not cleaned or math.hypot(p[0] - cleaned[-1][0], p[1] - cleaned[-1][1]) > 1e-6:
            cleaned.append((float(p[0]), float(p[1])))
    if len(cleaned) > 1 and math.hypot(cleaned[0][0] - cleaned[-1][0], cleaned[0][1] - cleaned[-1][1]) <= 1e-6:
        cleaned.pop()
    return cleaned


def make_profile_face(spec: ProfileSpec, scale: float = 1.0) -> Face:
    """Build a 2D Face in the XY plane from a ProfileSpec."""
    cx, cy = spec.center
    if spec.kind == "rectangle":
        assert spec.width is not None and spec.depth is not None
        face = make_face(Rectangle(spec.width * scale, spec.depth * scale).wire())
    elif spec.kind == "rounded_rectangle":
        assert spec.width is not None and spec.depth is not None
        w = spec.width * scale
        d = spec.depth * scale
        cr = (spec.corner_radius if spec.corner_radius is not None else min(spec.width, spec.depth) * 0.15) * scale
        cr = max(1e-3, min(cr, 0.495 * min(w, d)))
        face = make_face(RectangleRounded(w, d, cr).wire())
    elif spec.kind == "circle":
        assert spec.radius is not None
        face = make_face(Circle(spec.radius * scale).wire())
    elif spec.kind == "polygon":
        assert spec.points is not None
        pts = _dedup_polygon_points(spec.points)
        if scale != 1.0:
            mx = sum(p[0] for p in pts) / len(pts)
            my = sum(p[1] for p in pts) / len(pts)
            pts = [(mx + (p[0] - mx) * scale, my + (p[1] - my) * scale) for p in pts]
        face = make_face(Polygon(*pts, align=None).wire())
    elif spec.kind == "spline":
        assert spec.points is not None
        pts = _dedup_polygon_points(spec.points)
        if scale != 1.0:
            mx = sum(p[0] for p in pts) / len(pts)
            my = sum(p[1] for p in pts) / len(pts)
            pts = [(mx + (p[0] - mx) * scale, my + (p[1] - my) * scale) for p in pts]
        sp = Spline(pts, periodic=True)
        face = make_face(Wire([sp]))
    else:
        raise ValueError(f"Unsupported profile kind: {spec.kind}")

    if abs(spec.rotation_deg) > 1e-9:
        face = face.rotate(Axis.Z, spec.rotation_deg)
    if abs(cx) > 1e-9 or abs(cy) > 1e-9:
        face = face.translate((cx, cy, 0.0))
    return face


def _make_arch_face_xz(
    width: float,
    spring_height: float,
    arch_rise: float,
    arch_style: str = "semicircular",
    z_margin_below: float = 0.02,
) -> Face:
    """Build a 2D arch opening Face on the XZ plane centered at X=0, base at Z=-z_margin_below."""
    hw = width / 2.0
    z0 = -z_margin_below
    zs = spring_height
    zt = spring_height + arch_rise

    p_bl = Vector(-hw, 0.0, z0)
    p_br = Vector(hw, 0.0, z0)
    p_sl = Vector(-hw, 0.0, zs)
    p_sr = Vector(hw, 0.0, zs)
    p_top = Vector(0.0, 0.0, zt)

    e_bottom = Edge.make_line(p_bl, p_br)
    e_right = Edge.make_line(p_br, p_sr)
    e_left = Edge.make_line(p_sl, p_bl)

    if arch_style == "flat":
        e_top = Edge.make_line(p_sr, p_sl)
        wire = Wire([e_bottom, e_right, e_top, e_left])
    elif arch_style == "pointed":
        # Two smooth curved ribs meeting at apex
        mid_r = Vector(hw * 0.42, 0.0, zs + arch_rise * 0.62)
        mid_l = Vector(-hw * 0.42, 0.0, zs + arch_rise * 0.62)
        e_ar = ThreePointArc(p_sr, mid_r, p_top)
        e_al = ThreePointArc(p_top, mid_l, p_sl)
        wire = Wire([e_bottom, e_right, e_ar, e_al, e_left])
    else:
        # Semicircular or elliptical arch via 5-point smooth spline or 3-point arc
        if abs(arch_rise - hw) < 1e-3:
            e_arch = ThreePointArc(p_sr, p_top, p_sl)
            wire = Wire([e_bottom, e_right, e_arch, e_left])
        else:
            # Elliptical arch sampled cleanly into a spline
            pts = [
                Vector(
                    hw * math.cos(theta),
                    0.0,
                    zs + arch_rise * math.sin(theta),
                )
                for theta in [math.pi * i / 12.0 for i in range(13)]
            ]
            e_arch = Spline(pts)
            wire = Wire([e_bottom, e_right, e_arch, e_left])

    return make_face(wire)


def build_void_solid(void: VoidSpec) -> Shape:
    """Build a 3D cutter solid from a VoidSpec."""
    if void.kind == "box":
        assert void.size is not None
        dx, dy, dz = void.size
        box = Box(dx, dy, dz)
        if void.center is not None:
            return box.translate(void.center)
        cx, cy = void.center_xy
        return box.translate((cx, cy, void.z_base + dz / 2.0))

    if void.kind == "cylinder":
        assert void.radius is not None and void.height is not None
        cx, cy = void.center_xy
        return Cylinder(void.radius, void.height).translate((cx, cy, void.z_base + void.height / 2.0))

    if void.kind == "extrude":
        assert void.profile is not None and void.height is not None
        face = make_profile_face(void.profile)
        return extrude(face, amount=void.height).translate((0.0, 0.0, void.z_base))

    if void.kind == "arch_opening":
        assert (
            void.width is not None
            and void.spring_height is not None
            and void.arch_rise is not None
            and void.depth is not None
        )
        face_xz = _make_arch_face_xz(void.width, void.spring_height, void.arch_rise, void.arch_style)
        solid = extrude(face_xz, amount=void.depth, dir=(0, 1, 0)).translate((0.0, -void.depth / 2.0, 0.0))
        if abs(void.rotation_deg) > 1e-9:
            solid = solid.rotate(Axis.Z, void.rotation_deg)
        cx, cy = void.center_xy
        return solid.translate((cx, cy, void.z_base))

    raise ValueError(f"Unsupported void kind: {void.kind}")


def apply_voids(shape: Shape, voids: list[VoidSpec]) -> Shape:
    """Apply sequential boolean Cut operations to a shape."""
    result = shape
    for v in voids:
        cutter = build_void_solid(v)
        result = result - cutter
    if result.volume <= 1e-9:
        raise ValueError("Boolean cut resulted in empty or zero-volume geometry")
    return result


# ---------------------------------------------------------------------------
# Freeform Massing Primitives: Extrude, Loft, Sweep
# ---------------------------------------------------------------------------


def build_extrude(spec: ExtrudeElement) -> Shape:
    """Extrude an arbitrary closed 2D profile with optional boolean voids."""
    face = make_profile_face(spec.profile)
    solid = extrude(face, amount=spec.height).translate((0.0, 0.0, spec.z_base))
    if spec.voids:
        solid = apply_voids(solid, spec.voids)
    return solid


def build_loft(spec: LoftElement) -> Shape:
    """Multi-section loft supporting per-section scale, XY offset, and twist."""
    faces: list[Face] = []
    for sec in spec.sections:
        f = make_profile_face(sec.profile, scale=sec.scale)
        if abs(sec.twist_deg) > 1e-9:
            f = f.rotate(Axis.Z, sec.twist_deg)
        f = f.translate((sec.offset_xy[0], sec.offset_xy[1], sec.z))
        faces.append(f)
    solid = loft(faces, ruled=spec.ruled)
    if spec.voids:
        solid = apply_voids(solid, spec.voids)
    return solid


def build_sweep(spec: SweepElement) -> Shape:
    """Sweep a 2D profile along an arbitrary 3D path (smooth spline or polyline)."""
    pts = [Vector(p[0], p[1], p[2]) for p in spec.path_points]
    if spec.smooth and len(pts) >= 3:
        path = Wire([Spline(pts)])
    else:
        path = Wire([Polyline(pts)])

    start_pt = path.position_at(0.0)
    tangent = path.tangent_at(0.0)
    plane = Plane(origin=start_pt, z_dir=tangent)

    local_face = make_profile_face(spec.profile)
    # Transform local XY face onto the Frenet-like start plane
    oriented_face = plane.from_local_coords(local_face)
    return sweep(oriented_face, path=path)


# ---------------------------------------------------------------------------
# Automated Tectonic Slicing: Floor Slicer
# ---------------------------------------------------------------------------


def slice_floors_from_mass(spec: FloorSlicerElement) -> list[dict[str, Any]]:
    """Slice an arbitrary 3D mass (minus void masses) at elevations into exact thickened slabs."""
    outer = (
        build_extrude(spec.outer_mass)
        if isinstance(spec.outer_mass, ExtrudeElement)
        else build_loft(spec.outer_mass)
    )
    mass = outer
    for vm in spec.void_masses:
        v_solid = build_extrude(vm) if isinstance(vm, ExtrudeElement) else build_loft(vm)
        mass = mass - v_solid

    bbox = mass.bounding_box()
    results: list[dict[str, Any]] = []

    for idx, elev in enumerate(spec.elevations):
        # Tiny interior nudge avoids coplanar degeneracy at exact z_min / z_max
        probe_z = elev
        if abs(probe_z - bbox.min.Z) < 0.015:
            probe_z = bbox.min.Z + 0.015
        elif abs(probe_z - bbox.max.Z) < 0.015:
            probe_z = bbox.max.Z - 0.015

        plane = Plane.XY.offset(probe_z)
        section = mass.intersect(plane)
        faces = list(section.faces())
        if not faces:
            continue

        slabs: list[Shape] = []
        net_area = 0.0
        for f in faces:
            net_area += f.area
            # Extrude downward from top-of-slab (or upward from elev) cleanly
            s = extrude(f, amount=spec.slab_thickness).translate((0.0, 0.0, elev - probe_z))
            slabs.append(s)

        level_id = (
            spec.level_ids[idx]
            if spec.level_ids and idx < len(spec.level_ids)
            else f"L{idx + 1}"
        )
        shape = slabs[0] if len(slabs) == 1 else Compound(children=slabs)
        results.append(
            {
                "id": f"{spec.id}_{level_id}",
                "level": level_id,
                "elevation": elev,
                "net_area": round(net_area, 3),
                "shape": shape,
            }
        )

    if not results:
        raise ValueError(f"FloorSlicer '{spec.id}' produced no valid floor slabs")
    return results


# ---------------------------------------------------------------------------
# Ribbed Skylight: Barrel Vault, Dome, Freeform Wave Shell
# ---------------------------------------------------------------------------


def _make_curved_band_solid(
    curve_pts: list[Vector],
    thickness: float,
    width: float,
    extrude_dir: tuple[float, float, float],
    offset_normal_z: float = 0.0,
) -> Shape:
    """Create a thick arched/wavy band by offsetting along local in-plane curve normals and extruding."""
    # curve_pts lie in XZ (extrude along Y) or YZ (extrude along X)
    ed = Vector(*extrude_dir).normalized()
    mid_idx = len(curve_pts) // 2
    mid_tang = (curve_pts[min(len(curve_pts) - 1, mid_idx + 1)] - curve_pts[max(0, mid_idx - 1)]).normalized()
    sign = 1.0 if mid_tang.cross(ed).Z >= 0 else -1.0

    upper: list[Vector] = []
    lower: list[Vector] = []
    n = len(curve_pts)
    for i, p in enumerate(curve_pts):
        p_prev = curve_pts[max(0, i - 1)]
        p_next = curve_pts[min(n - 1, i + 1)]
        tang = (p_next - p_prev).normalized()
        nrm = tang.cross(ed) * sign
        if nrm.length < 1e-9:
            nrm = Vector(0.0, 0.0, 1.0)
        else:
            nrm = nrm.normalized()
        upper.append(p + nrm * (offset_normal_z + thickness))
        lower.append(p + nrm * offset_normal_z)

    lower_rev = list(reversed(lower))
    e_top = Spline(upper)
    e_r = Edge.make_line(upper[-1], lower_rev[0])
    e_bot = Spline(lower_rev)
    e_l = Edge.make_line(lower_rev[-1], upper[0])
    face = make_face(Wire([e_top, e_r, e_bot, e_l]))
    half = width / 2.0
    dx, dy, dz = extrude_dir
    return extrude(face, amount=width, dir=extrude_dir).translate((-dx * half, -dy * half, -dz * half))


def generate_ribbed_skylight(spec: RibbedSkylightElement) -> dict[str, Any]:
    """Generate structural ribs + translucent glass panels for barrel_vault, dome, or wave_shell."""
    cx, cy = spec.center_xy
    ribs: list[Shape] = []
    glass_parts: list[Shape] = []

    if spec.style == "barrel_vault":
        # Arch runs across transverse span; vault extends along longitudinal length
        if spec.orientation == "y":
            span = spec.span_x
            length = spec.span_y
            extrude_axis = (0.0, 1.0, 0.0)
        else:
            span = spec.span_y
            length = spec.span_x
            extrude_axis = (1.0, 0.0, 0.0)

        half_span = span / 2.0
        n_ribs = spec.rib_count or max(3, int(round(length / spec.rib_spacing)) + 1)
        bay_spacing = length / (n_ribs - 1)

        # Sample smooth arch curve
        n_seg = 24
        arch_pts: list[Vector] = []
        for i in range(n_seg + 1):
            theta = math.pi * i / n_seg
            t_coord = -half_span * math.cos(theta)
            z_coord = spec.z_base + spec.rise * math.sin(theta)
            if spec.orientation == "y":
                arch_pts.append(Vector(t_coord, 0.0, z_coord))
            else:
                arch_pts.append(Vector(0.0, t_coord, z_coord))

        # Primary transverse ribs
        for idx in range(n_ribs):
            pos = -length / 2.0 + idx * bay_spacing
            rib = _make_curved_band_solid(
                arch_pts,
                thickness=spec.rib_depth,
                width=spec.rib_width,
                extrude_dir=extrude_axis,
                offset_normal_z=-spec.rib_depth,
            )
            if spec.orientation == "y":
                rib = rib.translate((cx, cy + pos, 0.0))
            else:
                rib = rib.translate((cx + pos, cy, 0.0))
            ribs.append(rib)

        # Longitudinal purlins along the vault arc
        p_w = spec.rib_width * 0.65
        p_d = spec.rib_depth * 0.60
        for p_idx in range(spec.purlin_count):
            frac = p_idx / (spec.purlin_count - 1)
            theta = math.pi * (0.06 + 0.88 * frac)
            t_coord = -half_span * math.cos(theta)
            z_coord = spec.z_base + spec.rise * math.sin(theta) - p_d * 0.5
            if spec.orientation == "y":
                purlin = Box(p_w, length, p_d).translate((cx + t_coord, cy, z_coord))
            else:
                purlin = Box(length, p_w, p_d).translate((cx, cy + t_coord, z_coord))
            ribs.append(purlin)

        # Continuous curved glass shell resting cleanly on top of ribs
        glass_shell = _make_curved_band_solid(
            arch_pts,
            thickness=spec.glass_thickness,
            width=length,
            extrude_dir=extrude_axis,
            offset_normal_z=0.0,
        ).translate((cx, cy, 0.0))
        glass_parts.append(glass_shell)

        return {
            "ribs": Compound(children=ribs),
            "glass": Compound(children=glass_parts),
            "meta": {
                "style": spec.style,
                "rib_count": n_ribs,
                "bay_spacing": round(bay_spacing, 3),
                "purlin_count": spec.purlin_count,
            },
        }

    if spec.style == "dome":
        rx = spec.span_x / 2.0
        ry = spec.span_y / 2.0
        avg_r = 0.5 * (rx + ry)
        n_ribs = spec.rib_count or max(8, int(round(2 * math.pi * avg_r / spec.rib_spacing)))
        if n_ribs % 2 == 1:
            n_ribs += 1

        # Build meridian ribs as thin curved slices rotated around Z
        n_seg = 14
        for i in range(n_ribs):
            ang = 2.0 * math.pi * i / n_ribs
            pts = [
                Vector(
                    rx * math.cos(phi) * math.cos(ang),
                    ry * math.cos(phi) * math.sin(ang),
                    spec.z_base + spec.rise * math.sin(phi),
                )
                for phi in [0.5 * math.pi * k / n_seg for k in range(n_seg + 1)]
            ]
            # Sweep rectangular rib profile along meridian spline
            path = Wire([Spline(pts)])
            p0 = path.position_at(0.0)
            t0 = path.tangent_at(0.0)
            pl = Plane(origin=p0, z_dir=t0)
            prof = pl.from_local_coords(make_face(Rectangle(spec.rib_width, spec.rib_depth).wire()))
            ribs.append(sweep(prof, path=path).translate((cx, cy, 0.0)))

        # Horizontal tension rings + glass dome via lofted horizontal elliptical rings
        n_rings = max(4, spec.purlin_count)
        ring_faces_outer: list[Face] = []
        for r_idx in range(n_rings + 1):
            phi = 0.5 * math.pi * (r_idx / n_rings) * 0.94
            z_ring = spec.z_base + spec.rise * math.sin(phi)
            cur_rx = max(0.25, rx * math.cos(phi))
            cur_ry = max(0.25, ry * math.cos(phi))
            ring_pts = [
                (cur_rx * math.cos(2 * math.pi * k / 24), cur_ry * math.sin(2 * math.pi * k / 24))
                for k in range(24)
            ]
            w_ring = Wire([Spline([(p[0], p[1], z_ring) for p in ring_pts], periodic=True)])
            ring_faces_outer.append(make_face(w_ring))
            if 0 < r_idx < n_rings:
                pl_r = Plane(origin=w_ring.position_at(0.0), z_dir=w_ring.tangent_at(0.0))
                rp = pl_r.from_local_coords(
                    make_face(Rectangle(spec.rib_width * 0.6, spec.rib_depth * 0.6).wire())
                )
                ribs.append(sweep(rp, path=w_ring).translate((cx, cy, 0.0)))

        # Outer & inner dome loft difference -> thin glass shell
        dome_outer = loft(ring_faces_outer)
        ring_faces_inner = [
            f.translate((0.0, 0.0, -spec.glass_thickness * 2.0)) for f in ring_faces_outer
        ]
        # Approximate clean shell by extruding thin rings or lofting scaled inner
        dome_inner = dome_outer.scale(0.97).translate((0.0, 0.0, -0.05))
        glass_dome = (dome_outer - dome_inner).translate((cx, cy, 0.0))
        glass_parts.append(glass_dome)

        return {
            "ribs": Compound(children=ribs),
            "glass": Compound(children=glass_parts),
            "meta": {"style": spec.style, "rib_count": n_ribs, "ring_count": n_rings},
        }

    # style == "wave_shell": Freeform parametric undulating architectural glass canopy
    if spec.orientation == "y":
        span = spec.span_x
        length = spec.span_y
    else:
        span = spec.span_y
        length = spec.span_x

    n_ribs = spec.rib_count or max(5, int(round(length / spec.rib_spacing)) + 1)
    bay_spacing = length / (n_ribs - 1)
    n_u = 18

    def _wave_point(u: float, v: float) -> Vector:
        # u in [0, 1] across span, v in [0, 1] along length
        t_pos = (u - 0.5) * span
        l_pos = (v - 0.5) * length
        arch_z = spec.rise * math.sin(math.pi * u)
        wave_z = (
            spec.wave_amplitude
            * math.sin(2.0 * math.pi * spec.wave_frequency * v)
            * (0.35 + 0.65 * math.sin(math.pi * u))
        )
        # Subtle asymmetric twist ripple across u
        ripple_z = 0.25 * spec.wave_amplitude * math.cos(math.pi * u) * math.cos(
            2.0 * math.pi * spec.wave_frequency * v
        )
        z = spec.z_base + max(0.15, arch_z + wave_z + ripple_z)
        if spec.orientation == "y":
            return Vector(cx + t_pos, cy + l_pos, z)
        return Vector(cx + l_pos, cy + t_pos, z)

    # Transverse structural wave ribs & section wires for lofting the continuous glass canopy
    rib_top_profiles: list[Face] = []
    for idx in range(n_ribs):
        v = idx / (n_ribs - 1)
        pts = [_wave_point(i / n_u, v) for i in range(n_u + 1)]
        # Rib band extruded cleanly along local longitudinal axis
        e_axis = (0.0, 1.0, 0.0) if spec.orientation == "y" else (1.0, 0.0, 0.0)
        rib = _make_curved_band_solid(
            pts,
            thickness=spec.rib_depth,
            width=spec.rib_width,
            extrude_dir=e_axis,
            offset_normal_z=-spec.rib_depth,
        )
        ribs.append(rib)

        # Build thin closed glass cross-section face at station v for continuous NURBS loft
        g_up = [Vector(p.X, p.Y, p.Z + spec.glass_thickness) for p in pts]
        g_lo = [Vector(p.X, p.Y, p.Z) for p in reversed(pts)]
        g_wire = Wire(
            [
                Spline(g_up),
                Edge.make_line(g_up[-1], g_lo[0]),
                Spline(g_lo),
                Edge.make_line(g_lo[-1], g_up[0]),
            ]
        )
        rib_top_profiles.append(make_face(g_wire))

    # Continuous NURBS lofted wave glass canopy!
    glass_canopy = loft(rib_top_profiles)
    glass_parts.append(glass_canopy)

    # Longitudinal undulating purlins swept along the wave surface
    n_v_samples = max(16, n_ribs * 3)
    for p_idx in range(spec.purlin_count):
        u = 0.08 + 0.84 * (p_idx / (spec.purlin_count - 1))
        p_pts = [_wave_point(u, k / n_v_samples) for k in range(n_v_samples + 1)]
        p_pts = [Vector(p.X, p.Y, p.Z - spec.rib_depth * 0.45) for p in p_pts]
        path = Wire([Spline(p_pts)])
        pl = Plane(origin=path.position_at(0.0), z_dir=path.tangent_at(0.0))
        prof = pl.from_local_coords(
            make_face(Rectangle(spec.rib_width * 0.6, spec.rib_depth * 0.55).wire())
        )
        ribs.append(sweep(prof, path=path))

    return {
        "ribs": Compound(children=ribs),
        "glass": Compound(children=glass_parts),
        "meta": {
            "style": spec.style,
            "rib_count": n_ribs,
            "bay_spacing": round(bay_spacing, 3),
            "wave_amplitude": spec.wave_amplitude,
            "wave_frequency": spec.wave_frequency,
        },
    }


# ---------------------------------------------------------------------------
# Classical / Contemporary Continuous Arcade
# ---------------------------------------------------------------------------


def build_arcade(spec: ArcadeElement) -> dict[str, Any]:
    """Build a continuous arched colonnade/facade from start to end with auto bay spacing."""
    dx = spec.end[0] - spec.start[0]
    dy = spec.end[1] - spec.start[1]
    span = math.hypot(dx, dy)
    if span < 0.8:
        raise ValueError(f"Arcade '{spec.id}' span ({span:.2f}m) is too short")

    angle_deg = math.degrees(math.atan2(dy, dx))
    n_arches = spec.arch_count or max(1, int(round(span / spec.target_bay_width)))
    bay_width = span / n_arches
    pier_w = min(spec.pier_width, bay_width * 0.42)
    open_w = bay_width - pier_w

    total_h = spec.column_height + spec.arch_rise + spec.spandrel_height
    t = spec.wall_thickness

    # Continuous masonry wall body in local coordinates X in [0, span], Y in [-t/2, t/2], Z in [0, total_h]
    wall = Box(span, t, total_h).translate((span / 2.0, 0.0, total_h / 2.0))

    # Subtract arched openings
    for i in range(n_arches):
        cx_local = (i + 0.5) * bay_width
        arch_face = _make_arch_face_xz(
            width=open_w,
            spring_height=spec.column_height,
            arch_rise=spec.arch_rise,
            arch_style=spec.arch_style,
            z_margin_below=0.05,
        )
        cutter = extrude(arch_face, amount=t + 0.2, dir=(0, 1, 0)).translate(
            (cx_local, -(t + 0.2) / 2.0, 0.0)
        )
        wall = wall - cutter

    parts: list[Shape] = [wall]

    if spec.include_base_and_capital:
        plinth_h = min(0.42, spec.column_height * 0.14)
        cap_h = min(0.28, spec.column_height * 0.10)
        overhang = 0.10
        # Pier bases & capitals at each bay boundary
        for i in range(n_arches + 1):
            px = i * bay_width
            pw = pier_w if 0 < i < n_arches else pier_w * 0.5
            x_center = px if 0 < i < n_arches else (pw / 2.0 if i == 0 else span - pw / 2.0)
            base_box = Box(pw + overhang, t + overhang * 1.4, plinth_h).translate(
                (x_center, 0.0, plinth_h / 2.0)
            )
            cap_box = Box(pw + overhang * 1.3, t + overhang * 1.6, cap_h).translate(
                (x_center, 0.0, spec.column_height - cap_h / 2.0)
            )
            parts.extend([base_box, cap_box])

        # Continuous entablature / cornice band at top
        cornice_h = min(0.24, max(0.14, spec.spandrel_height * 0.4))
        cornice = Box(span + 0.12, t + 0.22, cornice_h).translate(
            (span / 2.0, 0.0, total_h - cornice_h / 2.0)
        )
        parts.append(cornice)

    compound = Compound(children=parts)
    if abs(angle_deg) > 1e-9:
        compound = compound.rotate(Axis.Z, angle_deg)
    compound = compound.translate((spec.start[0], spec.start[1], spec.z_base))

    return {
        "shape": compound,
        "meta": {
            "arch_count": n_arches,
            "bay_width": round(bay_width, 3),
            "clear_opening_width": round(open_w, 3),
            "span": round(span, 3),
            "total_height": round(total_h, 3),
        },
    }


# ---------------------------------------------------------------------------
# Parametric Stairs: Straight, Grand Split, Dogleg, Spiral
# ---------------------------------------------------------------------------


def _build_straight_flight(
    n_steps: int,
    riser: float,
    tread: float,
    width: float,
    has_stringers: bool,
    has_handrails: bool,
) -> list[Shape]:
    """Build a straight stair flight along +X from X=0, Z=0 (centered on Y=0)."""
    parts: list[Shape] = []
    # Build stepped solid profile in XZ plane and extrude along Y -> super clean single solid!
    pts: list[tuple[float, float]] = [(0.0, 0.0)]
    for i in range(n_steps):
        pts.append((i * tread, (i + 1) * riser))
        pts.append(((i + 1) * tread, (i + 1) * riser))
    total_run = n_steps * tread
    total_rise = n_steps * riser
    # Solid waist underside
    pts.append((total_run, max(0.0, total_rise - riser * 2.2)))
    pts.append((min(total_run, tread * 1.5), 0.0))

    # Build face in XZ plane
    vecs = [Vector(x, 0.0, z) for x, z in pts]
    edges = [Edge.make_line(vecs[i], vecs[(i + 1) % len(vecs)]) for i in range(len(vecs))]
    flight_face = make_face(Wire(edges))
    flight_solid = extrude(flight_face, amount=width, dir=(0, 1, 0)).translate((0.0, -width / 2.0, 0.0))
    parts.append(flight_solid)

    if has_stringers or has_handrails:
        curb_w = 0.22
        rail_h = 0.95
        for side in (-1.0, 1.0):
            y_pos = side * (width / 2.0 + curb_w / 2.0 - 0.04)
            # Sloped cheek/balustrade wall
            s_pts = [
                Vector(0.0, 0.0, 0.0),
                Vector(0.0, 0.0, rail_h),
                Vector(total_run, 0.0, total_rise + rail_h),
                Vector(total_run, 0.0, max(0.0, total_rise - riser * 2.0)),
                Vector(min(total_run, tread * 1.5), 0.0, 0.0),
            ]
            s_edges = [Edge.make_line(s_pts[i], s_pts[(i + 1) % len(s_pts)]) for i in range(len(s_pts))]
            s_face = make_face(Wire(s_edges))
            curb = extrude(s_face, amount=curb_w, dir=(0, 1, 0)).translate((0.0, y_pos - curb_w / 2.0, 0.0))
            parts.append(curb)

            # Newel post at bottom
            newel = Box(0.32, 0.32, rail_h + 0.18).translate((0.0, y_pos, (rail_h + 0.18) / 2.0))
            parts.append(newel)

    return parts


def build_stair(spec: StairElement) -> dict[str, Any]:
    """Build straight, grand_split, dogleg, or spiral stair with ergonomic checks."""
    n_steps = max(2, int(round(spec.total_rise / spec.target_riser)))
    riser = spec.total_rise / n_steps
    tread = spec.tread_depth
    blondel = 2.0 * riser + tread

    warnings: list[str] = []
    if not (0.14 <= riser <= 0.20):
        warnings.append(f"Stair '{spec.id}' riser {riser:.3f}m outside recommended 0.14-0.20m")
    if not (0.24 <= tread <= 0.36):
        warnings.append(f"Stair '{spec.id}' tread {tread:.3f}m outside recommended 0.24-0.36m")
    if not (0.55 <= blondel <= 0.70):
        warnings.append(f"Stair '{spec.id}' 2h+b={blondel:.3f}m outside Blondel 0.55-0.70m")

    parts: list[Shape] = []

    if spec.style == "straight":
        parts = _build_straight_flight(
            n_steps, riser, tread, spec.width, spec.has_stringers, spec.has_handrails
        )

    elif spec.style == "grand_split":
        n_lower = max(2, int(round(n_steps * spec.landing_ratio)))
        n_upper = max(2, n_steps - n_lower)
        lower_rise = n_lower * riser
        lower_run = n_lower * tread
        wing_w = spec.upper_wing_width or max(1.4, spec.width * 0.56)

        # Lower central ceremonial flight along +X
        parts.extend(
            _build_straight_flight(
                n_lower, riser, tread, spec.width, spec.has_stringers, spec.has_handrails
            )
        )

        # Intermediate landing platform
        land_w = spec.width + 0.6
        land_d = spec.landing_depth
        land_thick = max(0.35, riser * 2.2)
        landing = Box(land_d, land_w, land_thick).translate(
            (lower_run + land_d / 2.0, 0.0, lower_rise - land_thick / 2.0)
        )
        parts.append(landing)
        # Back balustrade wall on landing
        if spec.has_handrails:
            back_rail = Box(0.24, land_w, 1.05).translate(
                (lower_run + land_d - 0.12, 0.0, lower_rise + 0.525)
            )
            parts.append(back_rail)

        # Two symmetric upper flights branching to -Y (Right) and +Y (Left)
        for side, rot in ((1.0, 90.0), (-1.0, -90.0)):
            wing_parts = _build_straight_flight(
                n_upper, riser, tread, wing_w, spec.has_stringers, spec.has_handrails
            )
            wing_comp = Compound(children=wing_parts).rotate(Axis.Z, rot).translate(
                (lower_run + land_d / 2.0, side * (land_w / 2.0), lower_rise)
            )
            parts.append(wing_comp)

    elif spec.style == "dogleg":
        n_lower = max(2, n_steps // 2)
        n_upper = max(2, n_steps - n_lower)
        lower_rise = n_lower * riser
        lower_run = n_lower * tread
        gap = 0.25

        # Lower flight along +X offset to -Y
        lower_parts = _build_straight_flight(
            n_lower, riser, tread, spec.width, spec.has_stringers, spec.has_handrails
        )
        parts.append(Compound(children=lower_parts).translate((0.0, -(spec.width + gap) / 2.0, 0.0)))

        # Mid landing
        land_w = spec.width * 2.0 + gap + 0.4
        land_d = spec.landing_depth
        landing = Box(land_d, land_w, 0.35).translate(
            (lower_run + land_d / 2.0, 0.0, lower_rise - 0.175)
        )
        parts.append(landing)

        # Upper flight returning along -X offset to +Y
        upper_parts = _build_straight_flight(
            n_upper, riser, tread, spec.width, spec.has_stringers, spec.has_handrails
        )
        parts.append(
            Compound(children=upper_parts)
            .rotate(Axis.Z, 180.0)
            .translate((lower_run, (spec.width + gap) / 2.0, lower_rise))
        )

    elif spec.style == "spiral":
        # Helical architectural stair
        r_in = spec.inner_radius
        r_out = spec.outer_radius
        total_rad = math.radians(spec.total_angle_deg)
        d_theta = total_rad / n_steps

        # Central structural column
        core = Cylinder(r_in, spec.total_rise + 1.0).translate((0.0, 0.0, (spec.total_rise + 1.0) / 2.0))
        parts.append(core)

        # Radial wedge treads with slight overlap for visual solidity
        step_thick = max(0.08, riser * 0.55)
        for i in range(n_steps):
            a0 = i * d_theta
            a1 = (i + 1.12) * d_theta
            a_mid = 0.5 * (a0 + a1)
            pts = [
                (r_in * math.cos(a0), r_in * math.sin(a0)),
                (r_out * math.cos(a0), r_out * math.sin(a0)),
                (r_out * math.cos(a_mid), r_out * math.sin(a_mid)),
                (r_out * math.cos(a1), r_out * math.sin(a1)),
                (r_in * math.cos(a1), r_in * math.sin(a1)),
            ]
            tread_face = make_face(Polygon(*pts, align=None).wire())
            z_top = (i + 1) * riser
            tread_solid = extrude(tread_face, amount=step_thick).translate((0.0, 0.0, z_top - step_thick))
            parts.append(tread_solid)

            # Outer vertical baluster post every 2 steps
            if spec.has_handrails and (i % 2 == 0 or i == n_steps - 1):
                px = (r_out - 0.06) * math.cos(a_mid)
                py = (r_out - 0.06) * math.sin(a_mid)
                post = Cylinder(0.025, 1.0).translate((px, py, z_top + 0.5))
                parts.append(post)

        # Smooth 3D helical outer handrail via sweep!
        if spec.has_handrails:
            n_h = max(16, n_steps * 2)
            rail_pts = [
                Vector(
                    (r_out - 0.06) * math.cos(total_rad * k / n_h),
                    (r_out - 0.06) * math.sin(total_rad * k / n_h),
                    spec.total_rise * (k / n_h) + 1.0,
                )
                for k in range(n_h + 1)
            ]
            rail_path = Wire([Spline(rail_pts)])
            pl = Plane(origin=rail_path.position_at(0.0), z_dir=rail_path.tangent_at(0.0))
            prof = pl.from_local_coords(make_face(Circle(0.045).wire()))
            parts.append(sweep(prof, path=rail_path))

    comp = Compound(children=parts)
    if spec.style != "spiral" and abs(spec.direction_deg) > 1e-9:
        comp = comp.rotate(Axis.Z, spec.direction_deg)
    comp = comp.translate(spec.origin)

    return {
        "shape": comp,
        "warnings": warnings,
        "meta": {
            "style": spec.style,
            "step_count": n_steps,
            "riser_m": round(riser, 4),
            "tread_m": round(tread, 4),
            "blondel_2h_b": round(blondel, 4),
        },
    }


# ---------------------------------------------------------------------------
# Continuous Balustrade / Parapet
# ---------------------------------------------------------------------------


def build_balustrade(spec: BalustradeElement) -> Shape:
    """Build classical/modern balustrade or solid parapet along a 2D polyline."""
    pts = list(spec.points)
    if spec.closed and len(pts) >= 3:
        pts.append(pts[0])

    parts: list[Shape] = []
    t = spec.thickness
    h = spec.height

    for i in range(len(pts) - 1):
        p0, p1 = pts[i], pts[i + 1]
        dx = p1[0] - p0[0]
        dy = p1[1] - p0[1]
        seg_len = math.hypot(dx, dy)
        if seg_len < 0.05:
            continue
        ang = math.degrees(math.atan2(dy, dx))
        mx = (p0[0] + p1[0]) / 2.0
        my = (p0[1] + p1[1]) / 2.0

        if spec.style == "parapet":
            wall = (
                Box(seg_len + t * 0.5, t, h)
                .rotate(Axis.Z, ang)
                .translate((mx, my, spec.z_base + h / 2.0))
            )
            parts.append(wall)
        else:
            plinth_h = 0.14
            cap_h = 0.10
            # Bottom curb & top handrail
            plinth = (
                Box(seg_len + t * 0.4, t * 1.15, plinth_h)
                .rotate(Axis.Z, ang)
                .translate((mx, my, spec.z_base + plinth_h / 2.0))
            )
            cap = (
                Box(seg_len + t * 0.6, t * 1.35, cap_h)
                .rotate(Axis.Z, ang)
                .translate((mx, my, spec.z_base + h - cap_h / 2.0))
            )
            parts.extend([plinth, cap])

            # Balusters
            n_posts = max(2, int(round(seg_len / spec.post_spacing)) + 1)
            bal_h = h - plinth_h - cap_h
            bal_z = spec.z_base + plinth_h + bal_h / 2.0
            for k in range(n_posts):
                frac = k / (n_posts - 1)
                bx = p0[0] + dx * frac
                by = p0[1] + dy * frac
                is_end = k == 0 or k == n_posts - 1
                if is_end:
                    post = Box(t * 1.3, t * 1.3, h).translate((bx, by, spec.z_base + h / 2.0))
                elif spec.style == "classical":
                    post = Cylinder(t * 0.34, bal_h).translate((bx, by, bal_z))
                else:
                    post = Box(t * 0.45, t * 0.45, bal_h).rotate(Axis.Z, ang).translate((bx, by, bal_z))
                parts.append(post)

    if not parts:
        raise ValueError(f"Balustrade '{spec.id}' has no valid segments")
    return Compound(children=parts)


# ---------------------------------------------------------------------------
# Architectural 1.75 m Scale Human Figure
# ---------------------------------------------------------------------------


def build_scale_figure(spec: ScaleFigureElement) -> Shape:
    """Build a crisp architectural model scale human figure (default 1.75 m)."""
    s = spec.height / 1.75
    parts: list[Shape] = [
        # Subtle base disc
        Cylinder(0.20 * s, 0.02 * s).translate((0.0, 0.0, 0.01 * s)),
        # Left & right legs
        Cylinder(0.065 * s, 0.84 * s).translate((-0.095 * s, 0.0, 0.44 * s)),
        Cylinder(0.065 * s, 0.84 * s).translate((0.095 * s, 0.0, 0.44 * s)),
        # Torso & shoulders
        Box(0.36 * s, 0.19 * s, 0.58 * s).translate((0.0, 0.0, 1.15 * s)),
        # Arms
        Cylinder(0.045 * s, 0.52 * s).translate((-0.22 * s, 0.0, 1.12 * s)),
        Cylinder(0.045 * s, 0.52 * s).translate((0.22 * s, 0.0, 1.12 * s)),
        # Neck & Head
        Cylinder(0.048 * s, 0.09 * s).translate((0.0, 0.0, 1.48 * s)),
        Sphere(0.115 * s).translate((0.0, 0.0, 1.635 * s)),
    ]
    fig = Compound(children=parts)
    if abs(spec.yaw_deg) > 1e-9:
        fig = fig.rotate(Axis.Z, spec.yaw_deg)
    return fig.translate(spec.position)
