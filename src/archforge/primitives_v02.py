"""High-craft v0.2 architectural primitives built on build123d (OpenCASCADE B-Rep)."""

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
    Plane,
    Polygon,
    Rectangle,
    Shape,
    Spline,
    ThreePointArc,
    Vector,
    Wire,
    extrude,
    loft,
    make_face,
    sweep,
)

from .primitives import _dedup_polygon_points, make_profile_face
from .schema import (
    CantileverStairElement,
    HelicalStairElement,
    LightScreenElement,
    PointedArcadeElement,
    RibbedVaultElement,
    SiteBaseElement,
    SkybridgeElement,
    TerracedMassElement,
)


def _pointed_arch_point(u: float, half_span: float, rise: float, pointedness: float) -> tuple[float, float]:
    """Sample a graceful Gothic pointed-arch curve for u in [-1, 1] -> (x, z_above_spring)."""
    s = abs(u)  # 0 at apex, 1 at springing
    # Sharper lancet curve as pointedness increases (0.15..1.2)
    exp = 1.45 + 0.75 * pointedness
    x = math.copysign(half_span * s, u)
    # Smooth tangent at springing, crisp pointed apex at u=0
    z = rise * max(0.0, 1.0 - (s ** exp))
    return x, z


def _make_pointed_arch_face_xz(
    width: float,
    spring_height: float,
    arch_rise: float,
    pointedness: float = 0.55,
    z_margin_below: float = 0.05,
) -> Face:
    """Build a 2D Gothic pointed arch opening Face on XZ plane centered at X=0."""
    hw = width / 2.0
    z0 = -z_margin_below
    zs = spring_height
    zt = spring_height + arch_rise

    p_bl = Vector(-hw, 0.0, z0)
    p_br = Vector(hw, 0.0, z0)
    p_sl = Vector(-hw, 0.0, zs)
    p_sr = Vector(hw, 0.0, zs)
    p_top = Vector(0.0, 0.0, zt)

    # Mid-arc control points tuned by pointedness
    mid_x, mid_dz = _pointed_arch_point(0.52, hw, arch_rise, pointedness)
    p_mid_r = Vector(mid_x, 0.0, zs + mid_dz)
    p_mid_l = Vector(-mid_x, 0.0, zs + mid_dz)

    e_bottom = Edge.make_line(p_bl, p_br)
    e_right = Edge.make_line(p_br, p_sr)
    e_arc_r = ThreePointArc(p_sr, p_mid_r, p_top)
    e_arc_l = ThreePointArc(p_top, p_mid_l, p_sl)
    e_left = Edge.make_line(p_sl, p_bl)

    return make_face(Wire([e_bottom, e_right, e_arc_r, e_arc_l, e_left]))


def _loft_arch_rib(
    p_start: Vector,
    p_end: Vector,
    rise: float,
    pointedness: float,
    rib_width: float,
    rib_depth: float,
    samples_per_half: int = 6,
) -> Shape:
    """Build a watertight B-Rep Gothic pointed-arch rib via multi-section loft along two halves."""
    dx = p_end.X - p_start.X
    dy = p_end.Y - p_start.Y
    span = math.hypot(dx, dy)
    if span < 0.2:
        raise ValueError("Vault rib span too small")
    ux, uy = dx / span, dy / span
    nx, ny = -uy, ux  # horizontal perpendicular to rib plane
    mx = 0.5 * (p_start.X + p_end.X)
    my = 0.5 * (p_start.Y + p_end.Y)
    z0 = p_start.Z

    half_solids: list[Shape] = []
    for side in (-1.0, 1.0):
        sections: list[Face] = []
        pts: list[Vector] = []
        for k in range(samples_per_half + 1):
            frac = k / samples_per_half  # 0 at springing, 1 at apex
            u = side * (1.0 - frac)
            lx, dz = _pointed_arch_point(u, span / 2.0, rise, pointedness)
            pts.append(Vector(mx + ux * lx, my + uy * lx, z0 + dz))

        for k, pt in enumerate(pts):
            if k == 0:
                tang = pts[1] - pts[0]
            elif k == len(pts) - 1:
                tang = pts[-1] - pts[-2]
            else:
                tang = pts[k + 1] - pts[k - 1]
            tang = tang.normalized()
            x_dir = Vector(nx, ny, 0.0)
            y_dir = tang.cross(x_dir).normalized()
            pl = Plane(origin=pt, x_dir=x_dir, z_dir=tang)
            rect = make_face(Rectangle(rib_width, rib_depth).wire())
            sections.append(pl.from_local_coords(rect))
        half_solids.append(loft(sections, ruled=True))

    return Compound(children=half_solids)


# ---------------------------------------------------------------------------
# 1. Gothic Pointed Arcade & Cross-Ribbed Vault
# ---------------------------------------------------------------------------


def build_pointed_arcade(spec: PointedArcadeElement) -> dict[str, Any]:
    """Build a Gothic pointed-arch colonnade with tapered molded piers and archivolt ribs."""
    dx = spec.end[0] - spec.start[0]
    dy = spec.end[1] - spec.start[1]
    span = math.hypot(dx, dy)
    if span < 1.0:
        raise ValueError(f"PointedArcade '{spec.id}' span ({span:.2f}m) is too short")

    angle_deg = math.degrees(math.atan2(dy, dx))
    n_bays = spec.bay_count or max(1, int(round(span / spec.target_bay_width)))
    bay_w = span / n_bays
    pier_w = min(spec.pier_width, bay_w * 0.42)
    open_w = max(0.45, bay_w - pier_w)
    t = spec.wall_thickness
    total_h = spec.column_height + spec.arch_rise + spec.spandrel_height

    # Continuous wall mass with pointed arch openings cut out
    wall = Box(span, t, total_h).translate((span / 2.0, 0.0, total_h / 2.0))
    for i in range(n_bays):
        cx = (i + 0.5) * bay_w
        arch_face = _make_pointed_arch_face_xz(
            width=open_w,
            spring_height=spec.column_height,
            arch_rise=spec.arch_rise,
            pointedness=spec.pointedness,
            z_margin_below=0.05,
        )
        cutter = extrude(arch_face, amount=t + 0.3, dir=(0, 1, 0)).translate(
            (cx, -(t + 0.3) / 2.0, 0.0)
        )
        wall = wall - cutter

    parts: list[Shape] = [wall]

    # Tapered molded piers with plinth, engaged colonnettes, and capital
    plinth_h = min(0.46, spec.column_height * 0.13)
    cap_h = min(0.32, spec.column_height * 0.09)
    shaft_h = max(0.3, spec.column_height - plinth_h - cap_h)
    overhang = 0.11

    for i in range(n_bays + 1):
        px = i * bay_w
        pw = pier_w if 0 < i < n_bays else pier_w * 0.55
        xc = px if 0 < i < n_bays else (pw / 2.0 if i == 0 else span - pw / 2.0)

        # Two-stepped Gothic plinth base
        parts.append(
            Box(pw + overhang * 2.2, t + overhang * 2.2, plinth_h * 0.55).translate(
                (xc, 0.0, plinth_h * 0.275)
            )
        )
        parts.append(
            Box(pw + overhang * 1.2, t + overhang * 1.2, plinth_h * 0.45).translate(
                (xc, 0.0, plinth_h * 0.775)
            )
        )

        # Tapered pier shaft via loft
        top_scale = max(0.65, 1.0 - spec.pier_taper)
        f_bot = make_face(Rectangle(pw + 0.06, t + 0.08).wire()).translate((xc, 0.0, plinth_h))
        f_top = make_face(
            Rectangle((pw + 0.06) * top_scale, (t + 0.08) * top_scale).wire()
        ).translate((xc, 0.0, plinth_h + shaft_h))
        parts.append(loft([f_bot, f_top], ruled=True))

        # Engaged slender colonnette ribs on both faces for crisp vertical shadow lines
        col_r = min(0.11, pw * 0.18)
        for sy in (-1.0, 1.0):
            parts.append(
                Cylinder(col_r, shaft_h).translate(
                    (xc, sy * (t * 0.5 + col_r * 0.45), plinth_h + shaft_h / 2.0)
                )
            )

        # Flared Gothic capital + abacus
        cap_bot = make_face(
            Rectangle((pw + 0.06) * top_scale, (t + 0.08) * top_scale).wire()
        ).translate((xc, 0.0, spec.column_height - cap_h))
        cap_top = make_face(
            Rectangle(pw + overhang * 2.0, t + overhang * 2.0).wire()
        ).translate((xc, 0.0, spec.column_height))
        parts.append(loft([cap_bot, cap_top], ruled=True))

    # Protruding archivolt ribs framing each pointed arch
    if spec.include_archivolt:
        rib_w = min(0.16, pier_w * 0.25)
        rib_protrusion = t + 0.14
        for i in range(n_bays):
            cx = (i + 0.5) * bay_w
            p_l = Vector(cx - open_w / 2.0 - rib_w * 0.35, 0.0, spec.column_height)
            p_r = Vector(cx + open_w / 2.0 + rib_w * 0.35, 0.0, spec.column_height)
            parts.append(
                _loft_arch_rib(
                    p_l,
                    p_r,
                    rise=spec.arch_rise + rib_w * 0.35,
                    pointedness=spec.pointedness,
                    rib_width=rib_protrusion,
                    rib_depth=rib_w,
                    samples_per_half=5,
                )
            )

    # Top stringcourse cornice
    cornice_h = 0.22
    parts.append(
        Box(span + 0.16, t + 0.24, cornice_h).translate((span / 2.0, 0.0, total_h - cornice_h / 2.0))
    )

    comp = Compound(children=parts)
    if abs(angle_deg) > 1e-9:
        comp = comp.rotate(Axis.Z, angle_deg)
    comp = comp.translate((spec.start[0], spec.start[1], spec.z_base))

    return {
        "shape": comp,
        "meta": {
            "bay_count": n_bays,
            "bay_width_m": round(bay_w, 3),
            "clear_opening_m": round(open_w, 3),
            "pointedness": spec.pointedness,
            "total_height_m": round(total_h, 3),
        },
    }


def build_ribbed_vault(spec: RibbedVaultElement) -> dict[str, Any]:
    """Build a Gothic quadripartite cross-ribbed vault with diagonal ribs, bosses, and vaulted webs."""
    cx0, cy0 = spec.center_xy
    bx = spec.span_x / spec.bay_count_x
    by = spec.span_y / spec.bay_count_y
    x_origin = cx0 - spec.span_x / 2.0
    y_origin = cy0 - spec.span_y / 2.0
    z0 = spec.z_base

    rib_parts: list[Shape] = []
    web_parts: list[Shape] = []

    # Transverse ribs along X (for each Y grid line)
    for iy in range(spec.bay_count_y + 1):
        y = y_origin + iy * by
        for ix in range(spec.bay_count_x):
            x0 = x_origin + ix * bx
            x1 = x0 + bx
            rib_parts.append(
                _loft_arch_rib(
                    Vector(x0, y, z0),
                    Vector(x1, y, z0),
                    rise=spec.rise * 0.92,
                    pointedness=spec.pointedness,
                    rib_width=spec.rib_width,
                    rib_depth=spec.rib_depth,
                    samples_per_half=5,
                )
            )

    # Transverse ribs along Y (for each X grid line)
    for ix in range(spec.bay_count_x + 1):
        x = x_origin + ix * bx
        for iy in range(spec.bay_count_y):
            y0 = y_origin + iy * by
            y1 = y0 + by
            rib_parts.append(
                _loft_arch_rib(
                    Vector(x, y0, z0),
                    Vector(x, y1, z0),
                    rise=spec.rise * 0.92,
                    pointedness=spec.pointedness,
                    rib_width=spec.rib_width,
                    rib_depth=spec.rib_depth,
                    samples_per_half=5,
                )
            )

    # Diagonal groin ribs, keystone bosses, and vaulted web shells per bay
    for ix in range(spec.bay_count_x):
        x0 = x_origin + ix * bx
        x1 = x0 + bx
        mx = 0.5 * (x0 + x1)
        for iy in range(spec.bay_count_y):
            y0 = y_origin + iy * by
            y1 = y0 + by
            my = 0.5 * (y0 + y1)

            # Two intersecting diagonal ribs
            rib_parts.append(
                _loft_arch_rib(
                    Vector(x0, y0, z0),
                    Vector(x1, y1, z0),
                    rise=spec.rise,
                    pointedness=spec.pointedness,
                    rib_width=spec.rib_width * 0.9,
                    rib_depth=spec.rib_depth * 0.95,
                    samples_per_half=6,
                )
            )
            rib_parts.append(
                _loft_arch_rib(
                    Vector(x1, y0, z0),
                    Vector(x0, y1, z0),
                    rise=spec.rise,
                    pointedness=spec.pointedness,
                    rib_width=spec.rib_width * 0.9,
                    rib_depth=spec.rib_depth * 0.95,
                    samples_per_half=6,
                )
            )

            if spec.include_boss:
                boss_r = max(spec.rib_width * 1.15, 0.24)
                rib_parts.append(
                    Cylinder(boss_r, spec.rib_depth * 1.15).translate(
                        (mx, my, z0 + spec.rise - spec.rib_depth * 0.1)
                    )
                )

            if spec.include_web:
                # Build domical pointed vault web shell via horizontal rectangular ring slices
                # Lofting thin shell layers from springing to crown gives crisp curved vaulting
                n_slices = 6
                t_web = spec.shell_thickness
                z_crown = z0 + spec.rise + spec.rib_depth * 0.35
                # Create 4 curved web severy strips lofted across X and Y arches
                web_sections_x: list[Face] = []
                for k in range(n_slices + 1):
                    u = -1.0 + 2.0 * (k / n_slices)
                    lx, dz_x = _pointed_arch_point(u, bx / 2.0, spec.rise * 0.96, spec.pointedness)
                    x_pos = mx + lx
                    # Crown height along Y at this x slice
                    h_mid = z0 + dz_x + (1.0 - abs(u)) * (spec.rise * 0.08) + spec.rib_depth * 0.3
                    h_edge = z0 + dz_x * 0.92 + spec.rib_depth * 0.25
                    pts_yz = [
                        Vector(x_pos, y0, h_edge),
                        Vector(x_pos, my, h_mid),
                        Vector(x_pos, y1, h_edge),
                        Vector(x_pos, y1, h_edge + t_web),
                        Vector(x_pos, my, h_mid + t_web),
                        Vector(x_pos, y0, h_edge + t_web),
                    ]
                    edges_s = [
                        Edge.make_line(pts_yz[j], pts_yz[(j + 1) % len(pts_yz)])
                        for j in range(len(pts_yz))
                    ]
                    web_sections_x.append(make_face(Wire(edges_s)))
                web_parts.append(loft(web_sections_x, ruled=True))

    return {
        "ribs": Compound(children=rib_parts),
        "web": Compound(children=web_parts) if web_parts else None,
        "meta": {
            "bays": f"{spec.bay_count_x}x{spec.bay_count_y}",
            "bay_size_m": [round(bx, 2), round(by, 2)],
            "rise_m": spec.rise,
            "pointedness": spec.pointedness,
        },
    }


# ---------------------------------------------------------------------------
# 2. Helical Stair & Cantilevered Floating Stair
# ---------------------------------------------------------------------------


def build_helical_stair(spec: HelicalStairElement) -> dict[str, Any]:
    """Build a sculptural open-well helical stair with curved stringers, treads, and handrails."""
    n_steps = max(4, int(round(spec.total_rise / spec.target_riser)))
    riser = spec.total_rise / n_steps
    r_in = spec.inner_radius
    r_out = spec.outer_radius
    start_rad = math.radians(spec.start_angle_deg)
    total_rad = math.radians(spec.total_angle_deg)
    dtheta = total_rad / n_steps
    t_thick = spec.tread_thickness

    parts: list[Shape] = []

    # Sculpted sector treads
    for i in range(n_steps):
        a0 = start_rad + i * dtheta
        a1 = a0 + dtheta * 1.14  # gentle tread nosing overlap
        am = 0.5 * (a0 + a1)
        p1 = Vector(r_in * math.cos(a0), r_in * math.sin(a0), 0.0)
        p2 = Vector(r_out * math.cos(a0), r_out * math.sin(a0), 0.0)
        p2m = Vector(r_out * math.cos(am), r_out * math.sin(am), 0.0)
        p3 = Vector(r_out * math.cos(a1), r_out * math.sin(a1), 0.0)
        p4 = Vector(r_in * math.cos(a1), r_in * math.sin(a1), 0.0)
        p4m = Vector(r_in * math.cos(am), r_in * math.sin(am), 0.0)

        w = Wire(
            [
                Edge.make_line(p1, p2),
                ThreePointArc(p2, p2m, p3),
                Edge.make_line(p3, p4),
                ThreePointArc(p4, p4m, p1),
            ]
        )
        z_bot = (i + 1) * riser - t_thick
        tread = extrude(make_face(w), amount=t_thick).translate((0.0, 0.0, z_bot))
        parts.append(tread)

    # Continuous curved inner & outer helical stringer ribbons via loft
    if spec.include_stringers:
        n_seg = max(12, min(32, n_steps))
        for r_str, str_w, str_h in ((r_in, 0.08, 0.24), (r_out, 0.09, 0.26)):
            secs: list[Face] = []
            for k in range(n_seg + 1):
                frac = k / n_seg
                ang = start_rad + total_rad * frac
                z_mid = spec.total_rise * frac - str_h * 0.35
                px = r_str * math.cos(ang)
                py = r_str * math.sin(ang)
                radial = Vector(math.cos(ang), math.sin(ang), 0.0)
                tang_xy = Vector(-math.sin(ang), math.cos(ang), 0.0) * (1.0 if total_rad >= 0 else -1.0)
                pl = Plane(origin=Vector(px, py, z_mid), x_dir=radial, z_dir=tang_xy)
                secs.append(pl.from_local_coords(make_face(Rectangle(str_w, str_h).wire())))
            parts.append(loft(secs, ruled=True))

    # Continuous swept helical handrails + slender balusters
    if spec.include_handrails:
        n_h = max(16, min(36, n_steps + 2))
        rail_radii = [r_out - 0.04]
        if r_in >= 0.40:
            rail_radii.append(r_in + 0.04)

        for rr in rail_radii:
            rail_pts = [
                Vector(
                    rr * math.cos(start_rad + total_rad * (k / n_h)),
                    rr * math.sin(start_rad + total_rad * (k / n_h)),
                    spec.total_rise * (k / n_h) + spec.handrail_height,
                )
                for k in range(n_h + 1)
            ]
            rail_path = Wire([Spline(rail_pts)])
            pl = Plane(origin=rail_path.position_at(0.0), z_dir=rail_path.tangent_at(0.0))
            prof = pl.from_local_coords(make_face(Circle(0.032).wire()))
            parts.append(sweep(prof, path=rail_path))

            # Vertical slender balusters every 2 steps
            step_stride = max(1, n_steps // 14)
            for i in range(0, n_steps, step_stride):
                ang = start_rad + (i + 0.5) * dtheta
                z_base_bal = (i + 1) * riser - t_thick * 0.5
                bal_h = spec.handrail_height + t_thick * 0.5
                parts.append(
                    Cylinder(0.018, bal_h).translate(
                        (rr * math.cos(ang), rr * math.sin(ang), z_base_bal + bal_h / 2.0)
                    )
                )

    comp = Compound(children=parts).translate((spec.center_xy[0], spec.center_xy[1], spec.z_base))
    return {
        "shape": comp,
        "meta": {
            "step_count": n_steps,
            "riser_m": round(riser, 4),
            "inner_radius_m": r_in,
            "outer_radius_m": r_out,
            "total_angle_deg": spec.total_angle_deg,
        },
    }


def build_cantilever_stair(spec: CantileverStairElement) -> dict[str, Any]:
    """Build a floating cantilevered stair (wall-embedded or central tapered spine)."""
    n_steps = max(3, int(round(spec.total_rise / spec.target_riser)))
    riser = spec.total_rise / n_steps
    tread = spec.tread_depth
    w = spec.width
    t_thick = spec.tread_thickness
    run = n_steps * tread

    parts: list[Shape] = []

    # Floating cantilevered treads (aligned along +X in local coords, centered in Y)
    for i in range(n_steps):
        x_mid = (i + 0.5) * tread
        z_mid = (i + 1) * riser - t_thick / 2.0
        parts.append(Box(tread * 1.06, w, t_thick).translate((x_mid, 0.0, z_mid)))

    if spec.support_mode == "wall_embedded":
        # Recessed shadow-gap structural anchor beam on embed_side
        y_embed = (-w / 2.0 - 0.04) if spec.embed_side == "left" else (w / 2.0 + 0.04)
        s0 = make_face(Rectangle(0.09, 0.34).wire())
        p_bot = Vector(0.0, y_embed, riser * 0.5)
        p_top = Vector(run, y_embed, spec.total_rise)
        tang = (p_top - p_bot).normalized()
        pl0 = Plane(origin=p_bot, x_dir=Vector(0, 1, 0), z_dir=tang)
        pl1 = Plane(origin=p_top, x_dir=Vector(0, 1, 0), z_dir=tang)
        parts.append(loft([pl0.from_local_coords(s0), pl1.from_local_coords(s0)], ruled=True))
    else:
        # Sleek central tapered steel/concrete spine beam + saddle brackets
        p_bot = Vector(tread * 0.3, 0.0, max(0.08, riser - t_thick - 0.14))
        p_top = Vector(run - tread * 0.3, 0.0, spec.total_rise - t_thick - 0.14)
        tang = (p_top - p_bot).normalized()
        spine_w = min(0.24, w * 0.18)
        spine_h = 0.26
        sec_bot = Plane(origin=p_bot, x_dir=Vector(0, 1, 0), z_dir=tang).from_local_coords(
            make_face(Rectangle(spine_w, spine_h).wire())
        )
        sec_top = Plane(origin=p_top, x_dir=Vector(0, 1, 0), z_dir=tang).from_local_coords(
            make_face(Rectangle(spine_w * 0.85, spine_h * 0.85).wire())
        )
        parts.append(loft([sec_bot, sec_top], ruled=True))

        # Slim saddle connectors under each tread
        for i in range(n_steps):
            x_mid = (i + 0.5) * tread
            z_tread_bot = (i + 1) * riser - t_thick
            parts.append(
                Box(tread * 0.45, spine_w * 1.15, 0.12).translate((x_mid, 0.0, z_tread_bot - 0.06))
            )

    # Minimalist floating handrail(s)
    if spec.include_handrail:
        sides: list[float] = []
        if spec.handrail_side in ("left", "both"):
            sides.append(-w / 2.0 + 0.05)
        if spec.handrail_side in ("right", "both"):
            sides.append(w / 2.0 - 0.05)
        for sy in sides:
            p0 = Vector(tread * 0.4, sy, riser + spec.handrail_height)
            p1 = Vector(run - tread * 0.3, sy, spec.total_rise + spec.handrail_height)
            rail_dir = (p1 - p0).normalized()
            r_sec0 = Plane(origin=p0, z_dir=rail_dir).from_local_coords(make_face(Circle(0.026).wire()))
            r_sec1 = Plane(origin=p1, z_dir=rail_dir).from_local_coords(make_face(Circle(0.026).wire()))
            parts.append(loft([r_sec0, r_sec1], ruled=True))

            stride = max(1, n_steps // 8)
            for i in range(0, n_steps, stride):
                xm = (i + 0.5) * tread
                zb = (i + 1) * riser
                parts.append(
                    Cylinder(0.016, spec.handrail_height).translate((xm, sy, zb + spec.handrail_height / 2.0))
                )
            # Final post at top step
            parts.append(
                Cylinder(0.016, spec.handrail_height).translate(
                    (run - tread * 0.4, sy, spec.total_rise + spec.handrail_height / 2.0)
                )
            )

    comp = Compound(children=parts)
    if abs(spec.direction_deg) > 1e-9:
        comp = comp.rotate(Axis.Z, spec.direction_deg)
    comp = comp.translate(spec.origin)

    return {
        "shape": comp,
        "meta": {
            "support_mode": spec.support_mode,
            "step_count": n_steps,
            "riser_m": round(riser, 4),
            "run_m": round(run, 3),
        },
    }


# ---------------------------------------------------------------------------
# 3. Parametric Light-and-Shadow Screen / Perforated Facade
# ---------------------------------------------------------------------------


def _gradient_val(u: float, mode: str) -> float:
    if mode == "uniform":
        return 0.5
    if mode == "linear":
        return u
    if mode == "center_open":
        return 1.0 - abs(2.0 * u - 1.0)
    # sine_wave
    return 0.5 + 0.5 * math.sin(u * math.pi * 2.0)


def _sample_screen_path(spec: LightScreenElement) -> tuple[list[tuple[float, float, float]], float]:
    """Return list of (x, y, tangent_deg) samples and total length for linear/curved screen."""
    if spec.mount == "curved":
        pts = spec.path_points or [spec.start, spec.end]
        if len(pts) < 2:
            raise ValueError(f"Curved LightScreen '{spec.id}' requires at least 2 path_points")
        if len(pts) == 2:
            edge = Edge.make_line(Vector(pts[0][0], pts[0][1], 0.0), Vector(pts[1][0], pts[1][1], 0.0))
        else:
            edge = Spline([Vector(p[0], p[1], 0.0) for p in pts])
        length = float(edge.length)
        n = spec.blade_count or max(3, min(90, int(round(length / spec.spacing)) + 1))
        samples: list[tuple[float, float, float]] = []
        for i in range(n):
            u = i / max(1, n - 1)
            pos = edge.position_at(u)
            tan = edge.tangent_at(u)
            ang = math.degrees(math.atan2(tan.Y, tan.X))
            samples.append((float(pos.X), float(pos.Y), ang))
        return samples, length

    # linear
    dx = spec.end[0] - spec.start[0]
    dy = spec.end[1] - spec.start[1]
    length = math.hypot(dx, dy)
    if length < 0.3:
        raise ValueError(f"LightScreen '{spec.id}' length ({length:.2f}m) is too short")
    ang = math.degrees(math.atan2(dy, dx))
    n = spec.blade_count or max(3, min(90, int(round(length / spec.spacing)) + 1))
    samples = [
        (
            spec.start[0] + dx * (i / max(1, n - 1)),
            spec.start[1] + dy * (i / max(1, n - 1)),
            ang,
        )
        for i in range(n)
    ]
    return samples, length


def build_light_screen(spec: LightScreenElement) -> dict[str, Any]:
    """Build parametric light-and-shadow louvers, diamond lattice, or gradient perforated skin."""
    parts: list[Shape] = []

    if spec.mount == "canopy":
        cx, cy = spec.center_xy
        sx, sy = spec.span_x, spec.span_y
        n = spec.blade_count or max(3, min(80, int(round(sy / spec.spacing))))
        bd = spec.blade_depth
        bt = spec.blade_thickness

        # Perimeter frame beams
        parts.append(Box(sx, bt * 2.2, bd * 1.15).translate((cx, cy - sy / 2.0, spec.z_base)))
        parts.append(Box(sx, bt * 2.2, bd * 1.15).translate((cx, cy + sy / 2.0, spec.z_base)))
        parts.append(Box(bt * 2.2, sy, bd * 1.15).translate((cx - sx / 2.0, cy, spec.z_base)))
        parts.append(Box(bt * 2.2, sy, bd * 1.15).translate((cx + sx / 2.0, cy, spec.z_base)))

        for i in range(n):
            u = (i + 0.5) / n
            gf = _gradient_val(u, spec.gradient_mode)
            y = cy - sy / 2.0 + u * sy
            tilt = spec.blade_angle_deg + (gf - 0.5) * spec.gradient_twist_deg
            blade = Box(sx - bt * 2.0, bt, bd).rotate(Axis.X, tilt).translate((cx, y, spec.z_base))
            parts.append(blade)

        if spec.pattern == "diamond_lattice":
            nx = max(3, min(40, int(round(sx / (spec.spacing * 1.5)))))
            for j in range(nx):
                v = (j + 0.5) / nx
                x = cx - sx / 2.0 + v * sx
                parts.append(Box(bt, sy - bt * 2.0, bd * 0.85).translate((x, cy, spec.z_base)))

        return {
            "shape": Compound(children=parts),
            "meta": {"mount": "canopy", "pattern": spec.pattern, "blade_count": n},
        }

    # Vertical facade/screen (linear or curved)
    samples, total_len = _sample_screen_path(spec)
    n = len(samples)
    h = spec.height
    z_mid = spec.z_base + h / 2.0
    bd = spec.blade_depth
    bt = spec.blade_thickness

    if spec.pattern in ("vertical_louvers", "angled_louvers"):
        for i, (px, py, tan_deg) in enumerate(samples):
            u = i / max(1, n - 1)
            gf = _gradient_val(u, spec.gradient_mode)
            yaw = tan_deg + 90.0 + spec.blade_angle_deg + (gf - 0.5) * spec.gradient_twist_deg
            blade = Box(bd, bt, h)
            if spec.pattern == "angled_louvers":
                blade = blade.rotate(Axis.X, 12.0 * (gf - 0.5))
            blade = blade.rotate(Axis.Z, yaw).translate((px, py, z_mid))
            parts.append(blade)

        # Slim top & bottom tie rails connecting the louvers along the path
        for i in range(n - 1):
            x0, y0, _ = samples[i]
            x1, y1, _ = samples[i + 1]
            seg = math.hypot(x1 - x0, y1 - y0)
            if seg < 0.02:
                continue
            ang = math.degrees(math.atan2(y1 - y0, x1 - x0))
            mx, my = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
            parts.append(
                Box(seg + bt, bt * 1.5, bt * 1.8).rotate(Axis.Z, ang).translate((mx, my, spec.z_base + bt))
            )
            parts.append(
                Box(seg + bt, bt * 1.5, bt * 1.8)
                .rotate(Axis.Z, ang)
                .translate((mx, my, spec.z_base + h - bt))
            )

    elif spec.pattern == "diamond_lattice":
        # Intersecting diagonal lattice fins in each bay
        for i in range(n - 1):
            x0, y0, _ = samples[i]
            x1, y1, _ = samples[i + 1]
            seg = math.hypot(x1 - x0, y1 - y0)
            if seg < 0.05:
                continue
            ang = math.degrees(math.atan2(y1 - y0, x1 - x0))
            mx, my = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
            diag_h = h / spec.rows
            diag_len = math.hypot(seg, diag_h)
            slope_deg = math.degrees(math.atan2(diag_h, seg))
            for r in range(spec.rows):
                zc = spec.z_base + (r + 0.5) * diag_h
                b1 = Box(diag_len, bd, bt).rotate(Axis.Y, slope_deg).rotate(Axis.Z, ang).translate((mx, my, zc))
                b2 = Box(diag_len, bd, bt).rotate(Axis.Y, -slope_deg).rotate(Axis.Z, ang).translate((mx, my, zc))
                parts.extend([b1, b2])

    else:
        # gradient_perforated: modular skin cells with gradient-sized apertures (zero fragile booleans)
        cell_h = h / spec.rows
        for i in range(n - 1):
            x0, y0, _ = samples[i]
            x1, y1, _ = samples[i + 1]
            seg = math.hypot(x1 - x0, y1 - y0)
            if seg < 0.05:
                continue
            ang = math.degrees(math.atan2(y1 - y0, x1 - x0))
            mx, my = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
            u = (i + 0.5) / max(1, n - 1)
            for r in range(spec.rows):
                v = (r + 0.5) / spec.rows
                # Combine horizontal gradient and vertical opening modulation
                open_ratio = 0.22 + 0.58 * _gradient_val(u, spec.gradient_mode) * (0.65 + 0.35 * math.sin(v * math.pi))
                open_ratio = max(0.15, min(0.84, open_ratio))
                bar_w = max(0.03, seg * (1.0 - open_ratio) * 0.5)
                bar_h = max(0.03, cell_h * (1.0 - open_ratio) * 0.5)
                zc = spec.z_base + (r + 0.5) * cell_h
                # Top & bottom spandrel bars of the aperture cell
                parts.append(
                    Box(seg + 0.005, bd, bar_h)
                    .rotate(Axis.Z, ang)
                    .translate((mx, my, zc + cell_h / 2.0 - bar_h / 2.0))
                )
                parts.append(
                    Box(seg + 0.005, bd, bar_h)
                    .rotate(Axis.Z, ang)
                    .translate((mx, my, zc - cell_h / 2.0 + bar_h / 2.0))
                )
                # Left & right jamb mullions of the aperture cell
                ux = (x1 - x0) / seg
                uy = (y1 - y0) / seg
                parts.append(
                    Box(bar_w, bd, cell_h - 2.0 * bar_h + 0.01)
                    .rotate(Axis.Z, ang)
                    .translate((x0 + ux * bar_w / 2.0, y0 + uy * bar_w / 2.0, zc))
                )
                parts.append(
                    Box(bar_w, bd, cell_h - 2.0 * bar_h + 0.01)
                    .rotate(Axis.Z, ang)
                    .translate((x1 - ux * bar_w / 2.0, y1 - uy * bar_w / 2.0, zc))
                )

    if not parts:
        raise ValueError(f"LightScreen '{spec.id}' produced no geometry")

    return {
        "shape": Compound(children=parts),
        "meta": {
            "mount": spec.mount,
            "pattern": spec.pattern,
            "length_m": round(total_len, 2),
            "module_count": n,
            "gradient_mode": spec.gradient_mode,
        },
    }


# ---------------------------------------------------------------------------
# 4. Freeform Terraced Massing & Elevated Skybridge
# ---------------------------------------------------------------------------


def _build_tier_face(tier: Any, extra_scale: float = 1.0) -> Face:
    face = make_profile_face(tier.profile, scale=tier.scale * extra_scale)
    if abs(tier.rotation_deg) > 1e-9:
        face = face.rotate(Axis.Z, tier.rotation_deg)
    if abs(tier.offset_xy[0]) > 1e-9 or abs(tier.offset_xy[1]) > 1e-9:
        face = face.translate((tier.offset_xy[0], tier.offset_xy[1], 0.0))
    return face


def build_terraced_mass(spec: TerracedMassElement) -> dict[str, Any]:
    """Build multi-level eccentric terraced floor slabs with overhanging eaves and recessed core shell."""
    tiers = sorted(spec.tiers, key=lambda t: t.z)
    slab_items: list[dict[str, Any]] = []
    shell_parts: list[Shape] = []
    inset_faces: list[Face] = []

    for idx, tier in enumerate(tiers):
        base_face = _build_tier_face(tier, extra_scale=1.0)
        bb = base_face.bounding_box()
        approx_r = max(1.0, 0.25 * ((bb.max.X - bb.min.X) + (bb.max.Y - bb.min.Y)))
        eave_scale = 1.0 + (tier.eave_overhang / approx_r) if tier.eave_overhang > 0 else 1.0
        slab_face = _build_tier_face(tier, extra_scale=eave_scale)

        slab_solid = extrude(slab_face, amount=tier.slab_thickness).translate(
            (0.0, 0.0, tier.z - tier.slab_thickness)
        )
        net_area = float(slab_face.area)

        if tier.void_profile is not None:
            v_face = make_profile_face(tier.void_profile)
            v_cut = extrude(v_face, amount=tier.slab_thickness + 1.0).translate(
                (0.0, 0.0, tier.z - tier.slab_thickness - 0.5)
            )
            slab_solid = slab_solid - v_cut
            net_area = max(0.0, net_area - float(v_face.area))

        slab_parts: list[Shape] = [slab_solid]

        # Optional cantilevered terrace parapet rim
        if tier.parapet_height > 0.05:
            inner_rim_scale = max(0.70, eave_scale - (0.20 / approx_r))
            inner_rim_face = _build_tier_face(tier, extra_scale=inner_rim_scale)
            outer_para = extrude(slab_face, amount=tier.parapet_height).translate((0.0, 0.0, tier.z))
            inner_para = extrude(inner_rim_face, amount=tier.parapet_height + 0.4).translate(
                (0.0, 0.0, tier.z - 0.2)
            )
            parapet = outer_para - inner_para
            if float(parapet.volume) > 1e-6:
                slab_parts.append(parapet)

        slab_shape = Compound(children=slab_parts) if len(slab_parts) > 1 else slab_solid
        slab_items.append(
            {
                "id": f"{spec.id}_{tier.level.lower()}_{idx + 1}",
                "level": tier.level,
                "elevation": tier.z,
                "net_area": round(net_area, 2),
                "shape": slab_shape,
            }
        )

        # Prepare recessed core shell section for lofting between tiers
        if spec.include_core_shell:
            core_f = _build_tier_face(tier, extra_scale=spec.shell_inset_scale).translate(
                (0.0, 0.0, tier.z)
            )
            inset_faces.append(core_f)

    if spec.include_core_shell and len(inset_faces) >= 2:
        for i in range(len(inset_faces) - 1):
            t_low, t_high = tiers[i], tiers[i + 1]
            if t_high.z - t_low.z < 0.25:
                continue
            # Hollow recessed core shell between consecutive tiers
            outer_seg = loft([inset_faces[i], inset_faces[i + 1]], ruled=True)
            # Carve out interior so the terraced shell forms usable perimeter enclosure
            wall_scale = max(0.60, spec.shell_inset_scale - 0.08)
            in_low = _build_tier_face(t_low, extra_scale=wall_scale).translate((0.0, 0.0, t_low.z - 0.1))
            in_high = _build_tier_face(t_high, extra_scale=wall_scale).translate((0.0, 0.0, t_high.z + 0.1))
            inner_void = loft([in_low, in_high], ruled=True)
            shell_seg = outer_seg - inner_void
            if float(shell_seg.volume) > 1e-5:
                shell_parts.append(shell_seg)

    return {
        "slabs": slab_items,
        "shell": Compound(children=shell_parts) if shell_parts else None,
        "meta": {"tier_count": len(tiers)},
    }


def build_skybridge(spec: SkybridgeElement) -> dict[str, Any]:
    """Build a lightweight elevated skybridge with optional arched soffit and glass/steel railings."""
    sx, sy, sz = spec.start
    ex, ey, ez = spec.end
    dx, dy, dz = ex - sx, ey - sy, ez - sz
    span = math.hypot(dx, dy)
    if span < 1.0:
        raise ValueError(f"Skybridge '{spec.id}' horizontal span ({span:.2f}m) is too short")

    ang_deg = math.degrees(math.atan2(dy, dx))
    w = spec.width
    dt = spec.deck_thickness
    arch_r = min(spec.arch_soffit_rise, span * 0.35)

    # Longitudinal XZ deck profile (top walking surface from z=0 to dz, optional arched soffit below)
    p_tl = Vector(0.0, 0.0, 0.0)
    p_tr = Vector(span, 0.0, dz)
    p_br = Vector(span, 0.0, dz - dt - arch_r)
    p_bl = Vector(0.0, 0.0, -dt - arch_r)

    if arch_r > 0.05:
        p_mid_bot = Vector(span / 2.0, 0.0, dz * 0.5 - dt)
        soffit_edge = ThreePointArc(p_br, p_mid_bot, p_bl)
    else:
        soffit_edge = Edge.make_line(p_br, p_bl)

    deck_face = make_face(
        Wire(
            [
                Edge.make_line(p_tl, p_tr),
                Edge.make_line(p_tr, p_br),
                soffit_edge,
                Edge.make_line(p_bl, p_tl),
            ]
        )
    )
    deck_solid = extrude(deck_face, amount=w, dir=(0, 1, 0)).translate((0.0, -w / 2.0, 0.0))

    struct_parts: list[Shape] = [deck_solid]
    glass_parts: list[Shape] = []

    if spec.railing_height > 0.1:
        rh = spec.railing_height
        for side_y in (-w / 2.0 + 0.04, w / 2.0 - 0.04):
            if spec.railing_style == "solid_parapet":
                pf = make_face(
                    Wire(
                        [
                            Edge.make_line(Vector(0.0, 0.0, 0.0), Vector(span, 0.0, dz)),
                            Edge.make_line(Vector(span, 0.0, dz), Vector(span, 0.0, dz + rh)),
                            Edge.make_line(Vector(span, 0.0, dz + rh), Vector(0.0, 0.0, rh)),
                            Edge.make_line(Vector(0.0, 0.0, rh), Vector(0.0, 0.0, 0.0)),
                        ]
                    )
                )
                struct_parts.append(
                    extrude(pf, amount=0.12, dir=(0, 1, 0)).translate((0.0, side_y - 0.06, 0.0))
                )
            else:
                # Top handrail + bottom shoe
                for z_off, bar_h in ((0.03, 0.06), (rh - 0.03, 0.05)):
                    p0 = Vector(0.0, side_y, z_off)
                    p1 = Vector(span, side_y, dz + z_off)
                    tang = (p1 - p0).normalized()
                    s0 = Plane(origin=p0, x_dir=Vector(0, 1, 0), z_dir=tang).from_local_coords(
                        make_face(Rectangle(0.06, bar_h).wire())
                    )
                    s1 = Plane(origin=p1, x_dir=Vector(0, 1, 0), z_dir=tang).from_local_coords(
                        make_face(Rectangle(0.06, bar_h).wire())
                    )
                    struct_parts.append(loft([s0, s1], ruled=True))

                if spec.railing_style == "glass":
                    gf = make_face(
                        Wire(
                            [
                                Edge.make_line(Vector(0.04, 0.0, 0.06), Vector(span - 0.04, 0.0, dz + 0.06)),
                                Edge.make_line(Vector(span - 0.04, 0.0, dz + 0.06), Vector(span - 0.04, 0.0, dz + rh - 0.05)),
                                Edge.make_line(Vector(span - 0.04, 0.0, dz + rh - 0.05), Vector(0.04, 0.0, rh - 0.05)),
                                Edge.make_line(Vector(0.04, 0.0, rh - 0.05), Vector(0.04, 0.0, 0.06)),
                            ]
                        )
                    )
                    glass_parts.append(
                        extrude(gf, amount=0.025, dir=(0, 1, 0)).translate((0.0, side_y - 0.0125, 0.0))
                    )
                    # Slender stanchions every ~2.2m
                    n_posts = max(2, int(round(span / 2.2)) + 1)
                    for k in range(n_posts):
                        frac = k / (n_posts - 1)
                        px = span * frac
                        pz = dz * frac
                        struct_parts.append(
                            Box(0.04, 0.05, rh).translate((px, side_y, pz + rh / 2.0))
                        )
                else:
                    # steel_bars
                    n_posts = max(4, int(round(span / 0.45)) + 1)
                    for k in range(n_posts):
                        frac = k / (n_posts - 1)
                        px = span * frac
                        pz = dz * frac
                        struct_parts.append(
                            Cylinder(0.018, rh).translate((px, side_y, pz + rh / 2.0))
                        )

    struct_comp = Compound(children=struct_parts)
    if abs(ang_deg) > 1e-9:
        struct_comp = struct_comp.rotate(Axis.Z, ang_deg)
    struct_comp = struct_comp.translate((sx, sy, sz))

    glass_comp = None
    if glass_parts:
        glass_comp = Compound(children=glass_parts)
        if abs(ang_deg) > 1e-9:
            glass_comp = glass_comp.rotate(Axis.Z, ang_deg)
        glass_comp = glass_comp.translate((sx, sy, sz))

    return {
        "structure": struct_comp,
        "glass": glass_comp,
        "area_xy": round(span * w, 2),
        "meta": {
            "span_m": round(span, 2),
            "width_m": w,
            "arch_soffit_rise_m": arch_r,
            "railing_style": spec.railing_style,
        },
    }


# ---------------------------------------------------------------------------
# 5. Architectural Model-Grade Stepped Contour Site Base (`site_base`)
# ---------------------------------------------------------------------------


def build_site_base(spec: SiteBaseElement) -> dict[str, Any]:
    """Build stepped basswood/cardboard-style contour terrain layers and optional water plane."""
    contour_parts: list[Shape] = []
    for idx, layer in enumerate(spec.contours):
        pts = _dedup_polygon_points(layer.polygon)
        if len(pts) < 3:
            raise ValueError(f"SiteBase '{spec.id}' contour[{idx}] requires at least 3 distinct points")
        face = make_face(Polygon(*pts, align=None).wire())
        solid = extrude(face, amount=layer.thickness).translate((0.0, 0.0, layer.z - layer.thickness))
        contour_parts.append(solid)

    water_shape: Shape | None = None
    if spec.water_plane is not None:
        wp = spec.water_plane
        if wp.polygon is not None:
            wpts = _dedup_polygon_points(wp.polygon)
            wface = make_face(Polygon(*wpts, align=None).wire())
        else:
            assert wp.width is not None and wp.depth is not None
            wface = make_face(Rectangle(wp.width, wp.depth).wire()).translate((wp.center[0], wp.center[1], 0.0))
        water_shape = extrude(wface, amount=wp.thickness).translate((0.0, 0.0, wp.z - wp.thickness))

    return {
        "contours": Compound(children=contour_parts),
        "water": water_shape,
        "meta": {
            "contour_layers": len(spec.contours),
            "has_water_plane": water_shape is not None,
        },
    }
