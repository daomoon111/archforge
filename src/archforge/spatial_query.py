"""Spatial physical ground-truth query engine for archforge (strictly Z-up meters).

Provides three deterministic geometric queries for AI agents:
- `sightline`: vectorized numpy Möller–Trumbore ray-triangle occlusion check
- `clearance`: upward +Z headroom check (arbitrary points or auto-sampled stair centerline)
- `collisions`: AABB broad-phase + exact OpenCASCADE B-Rep boolean intersection
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from .compiler import CompiledElement, CompiledModel
from .schema import (
    CantileverStairElement,
    HelicalStairElement,
    StairElement,
)


@dataclass
class _ElementMeshZUp:
    id: str
    source_id: str
    instance_id: str
    category: str
    material: str
    shape: Any
    bmin: np.ndarray  # (3,)
    bmax: np.ndarray  # (3,)
    v0: np.ndarray  # (T, 3)
    v1: np.ndarray  # (T, 3)
    v2: np.ndarray  # (T, 3)
    e1: np.ndarray  # (T, 3)
    e2: np.ndarray  # (T, 3)


def _shape_exact_volume(shape: Any) -> float:
    """High-precision volume sum across constituent solids of a B-Rep intersection."""
    try:
        solids = list(shape.solids()) if hasattr(shape, "solids") else []
    except Exception:
        solids = []
    if solids:
        vols = [float(s.volume) for s in solids]
        return math.fsum(v for v in vols if math.isfinite(v) and v > 0.0)
    try:
        vol = float(shape.volume)
        return vol if (math.isfinite(vol) and vol > 0.0) else 0.0
    except Exception:
        return 0.0


def _sample_tread_indices(steps: int, sample_count: int) -> list[int]:
    """Select representative 0-based tread indices guaranteed to include bottom and top steps."""
    if steps <= 0:
        return []
    n = max(2, int(sample_count))
    if steps <= n:
        return list(range(steps))
    return sorted({min(steps - 1, int(round(i * (steps - 1) / (n - 1)))) for i in range(n)})


def _apply_repeat_transform_to_pts(
    pts: list[list[float]],
    transform: tuple[tuple[float, float, float], float, tuple[float, float]] | None,
) -> list[list[float]]:
    if transform is None:
        return pts
    (dx, dy, dz), rot_deg, (cx, cy) = transform
    if abs(rot_deg) <= 1e-9 and abs(dx) <= 1e-9 and abs(dy) <= 1e-9 and abs(dz) <= 1e-9:
        return pts
    rad = math.radians(rot_deg)
    cos_a = math.cos(rad)
    sin_a = math.sin(rad)
    out: list[list[float]] = []
    for px, py, pz in pts:
        rx, ry = px - cx, py - cy
        nx = cx + rx * cos_a - ry * sin_a + dx
        ny = cy + rx * sin_a + ry * cos_a + dy
        nz = pz + dz
        out.append([round(nx, 4), round(ny, 4), round(nz, 4)])
    return out


class SpatialScene:
    """Compiled scene indexed in architectural Z-up meters for fast ray & collision queries."""

    def __init__(self, model: CompiledModel, tess_tolerance: float = 0.06) -> None:
        self.model = model
        self.tess_tolerance = tess_tolerance
        self._meshes: list[_ElementMeshZUp] = []
        self._by_id: dict[str, CompiledElement] = {}
        self._build_index()

    def _build_index(self) -> None:
        for el in self.model.elements:
            self._by_id[el.id] = el
            if not el.visible:
                continue
            tol = 0.04 if el.category in ("figure", "railing") else self.tess_tolerance
            verts, tris = el.shape.tessellate(tol)
            if not verts or not tris:
                continue
            pts = np.array([[float(v.X), float(v.Y), float(v.Z)] for v in verts], dtype=np.float64)
            idx = np.array(tris, dtype=np.int64)
            v0 = pts[idx[:, 0]]
            v1 = pts[idx[:, 1]]
            v2 = pts[idx[:, 2]]
            bmin = np.array(el.bbox["min"], dtype=np.float64)
            bmax = np.array(el.bbox["max"], dtype=np.float64)
            self._meshes.append(
                _ElementMeshZUp(
                    id=el.id,
                    source_id=el.source_id,
                    instance_id=el.instance_id or el.source_id,
                    category=el.category,
                    material=el.material,
                    shape=el.shape,
                    bmin=bmin,
                    bmax=bmax,
                    v0=v0,
                    v1=v1,
                    v2=v2,
                    e1=v1 - v0,
                    e2=v2 - v0,
                )
            )

    def _expand_ignore_filters(
        self,
        ignore_ids: set[str] | None,
        ignore_instance_ids: set[str] | None = None,
    ) -> tuple[set[str], set[str]]:
        """Separate exact element/instance ignores from whole-source ignores."""
        raw_ignore = set(ignore_ids or set())
        inst_ignore = set(ignore_instance_ids or set())
        source_or_id_ignore: set[str] = set()
        for tok in raw_ignore:
            comp = self._by_id.get(tok)
            if comp is not None and comp.id != comp.source_id:
                # Specific repeated instance (e.g. col_r00): ignore only this instance, not siblings
                source_or_id_ignore.add(comp.id)
                inst_ignore.add(comp.instance_id or comp.source_id)
            else:
                source_or_id_ignore.add(tok)
                if comp is not None:
                    inst_ignore.add(comp.instance_id or comp.source_id)
        return source_or_id_ignore, inst_ignore

    def _find_containing_element(
        self,
        origin: np.ndarray,
        ignore_ids: set[str] | None = None,
        ignore_instance_ids: set[str] | None = None,
        ignore_categories: set[str] | None = None,
        pass_through_glass: bool = True,
        margin: float = 1e-3,
    ) -> str | None:
        """Return element ID if `origin` lies strictly inside an obstacle solid (not flush on surface)."""
        ignore, ignore_inst = self._expand_ignore_filters(ignore_ids, ignore_instance_ids)
        ignore_cats = ignore_categories or set()
        pt = (float(origin[0]), float(origin[1]), float(origin[2]))

        for m in self._meshes:
            if m.id in ignore or m.source_id in ignore or m.instance_id in ignore_inst:
                continue
            if m.category in ignore_cats:
                continue
            if pass_through_glass and m.material == "glass":
                continue
            if (
                pt[0] < m.bmin[0] + margin
                or pt[0] > m.bmax[0] - margin
                or pt[1] < m.bmin[1] + margin
                or pt[1] > m.bmax[1] - margin
                or pt[2] < m.bmin[2] + margin
                or pt[2] > m.bmax[2] - margin
            ):
                continue
            try:
                solids = list(m.shape.solids()) if hasattr(m.shape, "solids") else [m.shape]
            except Exception:
                solids = []
            for s in solids:
                try:
                    if hasattr(s, "is_inside") and bool(s.is_inside(pt, tolerance=-margin)):
                        return m.id
                except Exception:
                    continue
        return None

    @staticmethod
    def _ray_aabb_hit(
        origin: np.ndarray,
        inv_dir: np.ndarray,
        bmin: np.ndarray,
        bmax: np.ndarray,
        t_min: float,
        t_max: float,
    ) -> bool:
        t1 = (bmin - origin) * inv_dir
        t2 = (bmax - origin) * inv_dir
        tmin_v = np.minimum(t1, t2)
        tmax_v = np.maximum(t1, t2)
        t_enter = max(t_min, float(np.max(tmin_v)))
        t_exit = min(t_max, float(np.min(tmax_v)))
        return t_exit >= t_enter

    def cast_ray(
        self,
        origin: np.ndarray,
        direction: np.ndarray,
        t_min: float = 1e-4,
        t_max: float = 1e5,
        ignore_ids: set[str] | None = None,
        ignore_instance_ids: set[str] | None = None,
        ignore_categories: set[str] | None = None,
        pass_through_glass: bool = True,
    ) -> tuple[float, np.ndarray, str] | None:
        """Vectorized Möller–Trumbore ray-triangle intersection across the Z-up scene."""
        ignore, ignore_inst = self._expand_ignore_filters(ignore_ids, ignore_instance_ids)
        ignore_cats = ignore_categories or set()
        d_norm = float(np.linalg.norm(direction))
        if d_norm < 1e-12:
            return None
        d = direction / d_norm
        with np.errstate(divide="ignore", invalid="ignore"):
            inv_d = np.where(np.abs(d) > 1e-12, 1.0 / d, np.where(d >= 0, 1e18, -1e18))

        best_t = t_max
        best_id: str | None = None
        eps = 1e-8

        for m in self._meshes:
            if m.id in ignore or m.source_id in ignore or m.instance_id in ignore_inst:
                continue
            if m.category in ignore_cats:
                continue
            if pass_through_glass and m.material == "glass":
                continue
            if not self._ray_aabb_hit(origin, inv_d, m.bmin, m.bmax, t_min, best_t):
                continue

            # Vectorized Möller–Trumbore
            h = np.cross(d, m.e2)  # (T, 3)
            a = np.einsum("ij,ij->i", m.e1, h)  # (T,)
            valid = np.abs(a) > eps
            if not np.any(valid):
                continue

            f = np.zeros_like(a)
            f[valid] = 1.0 / a[valid]
            s = origin - m.v0  # (T, 3)
            u = f * np.einsum("ij,ij->i", s, h)
            valid &= (u >= -1e-6) & (u <= 1.0 + 1e-6)
            if not np.any(valid):
                continue

            q = np.cross(s[valid], m.e1[valid])
            v = f[valid] * np.einsum("ij,j->i", q, d)
            u_v = u[valid]
            ok_v = (v >= -1e-6) & (u_v + v <= 1.0 + 1e-6)
            if not np.any(ok_v):
                continue

            t_vals = f[valid][ok_v] * np.einsum("ij,ij->i", m.e2[valid][ok_v], q[ok_v])
            ok_t = (t_vals >= t_min) & (t_vals < best_t)
            if np.any(ok_t):
                min_t = float(np.min(t_vals[ok_t]))
                if min_t < best_t:
                    best_t = min_t
                    best_id = m.id

        if best_id is None:
            return None
        hit_pt = origin + d * best_t
        return best_t, hit_pt, best_id

    def sightline(
        self,
        origin: list[float] | tuple[float, float, float],
        target: list[float] | tuple[float, float, float] | None = None,
        target_id: str | None = None,
        ignore_ids: list[str] | None = None,
        pass_through_glass: bool = True,
        ignore_figures: bool = True,
    ) -> dict[str, Any]:
        """Check whether a line of sight from `origin` to `target` (or `target_id`) is unobstructed."""
        orig = np.array([float(origin[0]), float(origin[1]), float(origin[2])], dtype=np.float64)
        ignore = set(ignore_ids or [])
        ignore_inst: set[str] = set()

        if target is None and target_id is not None:
            el = self._by_id.get(target_id)
            if el is None:
                raise ValueError(f"target_id '{target_id}' not found in compiled model")
            bmin, bmax = el.bbox["min"], el.bbox["max"]
            tgt = np.array(
                [0.5 * (bmin[0] + bmax[0]), 0.5 * (bmin[1] + bmax[1]), 0.5 * (bmin[2] + bmax[2])],
                dtype=np.float64,
            )
            ignore.add(el.id)
            ignore_inst.add(el.instance_id or el.source_id)
        elif target is not None:
            tgt = np.array([float(target[0]), float(target[1]), float(target[2])], dtype=np.float64)
            if target_id:
                el = self._by_id.get(target_id)
                if el is not None:
                    ignore.add(el.id)
                    ignore_inst.add(el.instance_id or el.source_id)
                else:
                    ignore.add(target_id)
        else:
            raise ValueError("sightline requires either 'target' [x,y,z] or 'target_id'")

        ignore_cats = {"figure"} if ignore_figures else None
        vec = tgt - orig
        dist = float(np.linalg.norm(vec))

        # Check whether the viewpoint itself is trapped strictly inside an opaque obstacle solid
        contained_id = self._find_containing_element(
            origin=orig,
            ignore_ids=ignore,
            ignore_instance_ids=ignore_inst,
            ignore_categories=ignore_cats,
            pass_through_glass=pass_through_glass,
        )
        if contained_id is not None:
            return {
                "origin": [round(float(x), 4) for x in orig],
                "target": [round(float(x), 4) for x in tgt],
                "target_id": target_id,
                "visible": False,
                "distance_m": round(dist, 4),
                "hit_id": contained_id,
                "hit_point": [round(float(x), 4) for x in orig],
                "hit_distance_m": 0.0,
            }

        if dist < 1e-6:
            return {
                "origin": [round(float(x), 4) for x in orig],
                "target": [round(float(x), 4) for x in tgt],
                "target_id": target_id,
                "visible": True,
                "distance_m": 0.0,
                "hit_id": None,
                "hit_point": None,
                "hit_distance_m": None,
            }

        hit = self.cast_ray(
            origin=orig,
            direction=vec / dist,
            t_min=1e-3,
            t_max=max(1e-3, dist - 1e-3),
            ignore_ids=ignore,
            ignore_instance_ids=ignore_inst,
            ignore_categories=ignore_cats,
            pass_through_glass=pass_through_glass,
        )
        if hit is None:
            return {
                "origin": [round(float(x), 4) for x in orig],
                "target": [round(float(x), 4) for x in tgt],
                "target_id": target_id,
                "visible": True,
                "distance_m": round(dist, 4),
                "hit_id": None,
                "hit_point": None,
                "hit_distance_m": None,
            }

        hit_t, hit_pt, hit_id = hit
        return {
            "origin": [round(float(x), 4) for x in orig],
            "target": [round(float(x), 4) for x in tgt],
            "target_id": target_id,
            "visible": False,
            "distance_m": round(dist, 4),
            "hit_id": hit_id,
            "hit_point": [round(float(x), 4) for x in hit_pt],
            "hit_distance_m": round(hit_t, 4),
        }

    def sample_stair_centerline(self, stair_id: str, sample_count: int = 12) -> list[list[float]]:
        """Auto-sample 3D Z-up points along a stair's real tread top surfaces."""
        n = max(3, int(sample_count))
        comp = self._by_id.get(stair_id)
        lookup_source_id = comp.source_id if comp is not None else stair_id
        repeat_tf = comp.repeat_transform if comp is not None else None

        spec = None
        for el in self.model.gene.elements:
            if el.id == lookup_source_id:
                spec = el
                break

        pts: list[list[float]] = []

        if isinstance(spec, HelicalStairElement):
            r_mid = 0.5 * (spec.inner_radius + spec.outer_radius)
            for i in range(n):
                frac = (i + 0.5) / n
                ang = math.radians(spec.start_angle_deg + frac * spec.total_angle_deg)
                x = spec.center_xy[0] + r_mid * math.cos(ang)
                y = spec.center_xy[1] + r_mid * math.sin(ang)
                z = spec.z_base + frac * spec.total_rise
                pts.append([round(x, 4), round(y, 4), round(z, 4)])
            return _apply_repeat_transform_to_pts(pts, repeat_tf)

        if isinstance(spec, CantileverStairElement):
            steps = max(2, int(round(spec.total_rise / spec.target_riser)))
            riser = spec.total_rise / steps
            rad = math.radians(spec.direction_deg)
            ux, uy = math.cos(rad), math.sin(rad)
            ox, oy, oz = spec.origin
            for step_idx in _sample_tread_indices(steps, n):
                dist = (step_idx + 0.5) * spec.tread_depth
                z_top = oz + (step_idx + 1) * riser
                pts.append(
                    [
                        round(ox + ux * dist, 4),
                        round(oy + uy * dist, 4),
                        round(z_top, 4),
                    ]
                )
            return _apply_repeat_transform_to_pts(pts, repeat_tf)

        if isinstance(spec, StairElement):
            ox, oy, oz = spec.origin
            steps = max(2, int(round(spec.total_rise / spec.target_riser)))
            riser = spec.total_rise / steps
            rad = math.radians(spec.direction_deg)
            ux, uy = math.cos(rad), math.sin(rad)
            if spec.style == "spiral":
                r_mid = 0.5 * (spec.inner_radius + spec.outer_radius)
                for step_idx in _sample_tread_indices(steps, n):
                    ang = rad + math.radians(((step_idx + 0.5) / steps) * spec.total_angle_deg)
                    z_top = oz + (step_idx + 1) * riser
                    pts.append(
                        [
                            round(ox + r_mid * math.cos(ang), 4),
                            round(oy + r_mid * math.sin(ang), 4),
                            round(z_top, 4),
                        ]
                    )
                return _apply_repeat_transform_to_pts(pts, repeat_tf)
            if spec.style == "straight":
                for step_idx in _sample_tread_indices(steps, n):
                    dist = (step_idx + 0.5) * spec.tread_depth
                    z_top = oz + (step_idx + 1) * riser
                    pts.append(
                        [
                            round(ox + ux * dist, 4),
                            round(oy + uy * dist, 4),
                            round(z_top, 4),
                        ]
                    )
                return _apply_repeat_transform_to_pts(pts, repeat_tf)
            if spec.style == "dogleg":
                rx, ry = uy, -ux
                lower_steps = max(2, steps // 2)
                upper_steps = max(2, steps - lower_steps)
                lower_run = lower_steps * spec.tread_depth
                mid_z = oz + lower_steps * riser
                gap = 0.25
                half_offset = 0.5 * (spec.width + gap)
                n1 = max(2, n // 2)
                n2 = max(2, n - n1)
                for step_idx in _sample_tread_indices(lower_steps, n1):
                    dist = (step_idx + 0.5) * spec.tread_depth
                    z_top = oz + (step_idx + 1) * riser
                    pts.append(
                        [
                            round(ox + ux * dist + rx * half_offset, 4),
                            round(oy + uy * dist + ry * half_offset, 4),
                            round(z_top, 4),
                        ]
                    )
                for step_idx in _sample_tread_indices(upper_steps, n2):
                    d_back = lower_run - (step_idx + 0.5) * spec.tread_depth
                    z_top = mid_z + (step_idx + 1) * riser
                    pts.append(
                        [
                            round(ox + ux * d_back - rx * half_offset, 4),
                            round(oy + uy * d_back - ry * half_offset, 4),
                            round(z_top, 4),
                        ]
                    )
                return _apply_repeat_transform_to_pts(pts, repeat_tf)
            if spec.style == "grand_split":
                lower_steps = max(2, int(round(steps * spec.landing_ratio)))
                for step_idx in _sample_tread_indices(lower_steps, n):
                    dist = (step_idx + 0.5) * spec.tread_depth
                    z_top = oz + (step_idx + 1) * riser
                    pts.append(
                        [
                            round(ox + ux * dist, 4),
                            round(oy + uy * dist, 4),
                            round(z_top, 4),
                        ]
                    )
                return _apply_repeat_transform_to_pts(pts, repeat_tf)

        # Generic fallback: sample along compiled bbox centerline
        if comp is None:
            raise ValueError(f"Stair element '{stair_id}' not found in model")
        bmin, bmax = comp.bbox["min"], comp.bbox["max"]
        for i in range(n):
            frac = (i + 0.5) / n
            pts.append(
                [
                    round(bmin[0] + frac * (bmax[0] - bmin[0]), 4),
                    round(0.5 * (bmin[1] + bmax[1]), 4),
                    round(bmin[2] + frac * (bmax[2] - bmin[2]), 4),
                ]
            )
        return pts

    def clearance(
        self,
        points: list[list[float]] | None = None,
        stair_id: str | None = None,
        threshold_m: float = 2.2,
        sample_count: int = 12,
        ignore_ids: list[str] | None = None,
        ignore_figures: bool = True,
    ) -> dict[str, Any]:
        """Cast +Z upward rays to measure vertical headroom clearance."""
        ignore = set(ignore_ids or [])
        ignore_inst: set[str] = set()
        if points is None and stair_id is not None:
            pts = self.sample_stair_centerline(stair_id, sample_count=sample_count)
            comp = self._by_id.get(stair_id)
            if comp is not None:
                ignore.add(comp.id)
                ignore_inst.add(comp.instance_id or comp.source_id)
            else:
                ignore.add(stair_id)
        elif points is not None and len(points) > 0:
            pts = [[float(p[0]), float(p[1]), float(p[2])] for p in points]
            if stair_id:
                comp = self._by_id.get(stair_id)
                if comp is not None:
                    ignore.add(comp.id)
                    ignore_inst.add(comp.instance_id or comp.source_id)
                else:
                    ignore.add(stair_id)
        else:
            raise ValueError("clearance requires either 'points' or 'stair_id'")

        up_dir = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        ignore_cats = {"figure"} if ignore_figures else None
        samples: list[dict[str, Any]] = []
        min_clr: float | None = None
        worst_pt: list[float] | None = None
        overhead_id: str | None = None

        for p in pts:
            orig = np.array([p[0], p[1], p[2]], dtype=np.float64)
            pt_rounded = [round(p[0], 4), round(p[1], 4), round(p[2], 4)]

            # If probe origin itself lies strictly inside an obstacle solid, headroom is 0.0m
            contained_id = self._find_containing_element(
                origin=orig,
                ignore_ids=ignore,
                ignore_instance_ids=ignore_inst,
                ignore_categories=ignore_cats,
                pass_through_glass=False,
            )
            if contained_id is not None:
                samples.append(
                    {
                        "point": pt_rounded,
                        "clearance_m": 0.0,
                        "overhead_id": contained_id,
                        "open_sky": False,
                        "passes": 0.0 >= threshold_m,
                    }
                )
                if min_clr is None or 0.0 < min_clr:
                    min_clr = 0.0
                    worst_pt = pt_rounded
                    overhead_id = contained_id
                continue

            # Start ray slightly above floor/tread surface (t_min=0.02m) to avoid coplanar floor hit
            hit = self.cast_ray(
                origin=orig,
                direction=up_dir,
                t_min=0.02,
                t_max=100.0,
                ignore_ids=ignore,
                ignore_instance_ids=ignore_inst,
                ignore_categories=ignore_cats,
                pass_through_glass=False,
            )
            if hit is None:
                samples.append(
                    {
                        "point": pt_rounded,
                        "clearance_m": None,
                        "overhead_id": None,
                        "open_sky": True,
                        "passes": True,
                    }
                )
            else:
                t_val, _, hid = hit
                clr = round(t_val, 4)
                samples.append(
                    {
                        "point": pt_rounded,
                        "clearance_m": clr,
                        "overhead_id": hid,
                        "open_sky": False,
                        "passes": clr >= threshold_m,
                    }
                )
                if min_clr is None or clr < min_clr:
                    min_clr = clr
                    worst_pt = pt_rounded
                    overhead_id = hid

        passes_all = True if min_clr is None else (min_clr >= threshold_m)
        return {
            "stair_id": stair_id,
            "threshold_m": round(float(threshold_m), 3),
            "min_clearance_m": min_clr,
            "worst_point": worst_pt,
            "overhead_id": overhead_id,
            "passes_threshold": passes_all,
            "sample_count": len(samples),
            "samples": samples,
        }

    def collisions_with_total(
        self,
        min_volume_m3: float = 1e-4,
        ignore_ids: list[str] | None = None,
    ) -> tuple[list[dict[str, Any]], float]:
        """AABB broad-phase + exact OpenCASCADE B-Rep boolean intersection with exact fsum total."""
        ignore, ignore_inst = self._expand_ignore_filters(set(ignore_ids or []))
        candidates = [
            el
            for el in self.model.elements
            if el.visible
            and el.category not in ("site", "figure")
            and el.id not in ignore
            and el.source_id not in ignore
            and (el.instance_id or el.source_id) not in ignore_inst
        ]

        raw_entries: list[tuple[float, dict[str, Any]]] = []
        n = len(candidates)
        tol = 1e-4  # 0.1 mm broad-phase tolerance so 2 mm thin overlaps are never missed

        for i in range(n):
            a = candidates[i]
            a_inst = a.instance_id or a.source_id
            amin, amax = a.bbox["min"], a.bbox["max"]
            for j in range(i + 1, n):
                b = candidates[j]
                b_inst = b.instance_id or b.source_id
                # Skip only sub-parts generated from the same composite primitive instance
                if a_inst == b_inst:
                    continue
                bmin, bmax = b.bbox["min"], b.bbox["max"]
                if not (
                    amin[0] < bmax[0] - tol
                    and amax[0] > bmin[0] + tol
                    and amin[1] < bmax[1] - tol
                    and amax[1] > bmin[1] + tol
                    and amin[2] < bmax[2] - tol
                    and amax[2] > bmin[2] + tol
                ):
                    continue

                try:
                    inter = a.shape & b.shape
                    vol = _shape_exact_volume(inter)
                except Exception:
                    continue

                if not math.isfinite(vol) or vol <= min_volume_m3:
                    continue

                bb = inter.bounding_box()
                cx = round(0.5 * (bb.min.X + bb.max.X), 4)
                cy = round(0.5 * (bb.min.Y + bb.max.Y), 4)
                cz = round(0.5 * (bb.min.Z + bb.max.Z), 4)
                sx = round(bb.max.X - bb.min.X, 4)
                sy = round(bb.max.Y - bb.min.Y, 4)
                sz = round(bb.max.Z - bb.min.Z, 4)
                raw_entries.append(
                    (
                        vol,
                        {
                            "id_a": a.id,
                            "id_b": b.id,
                            "source_a": a.source_id,
                            "source_b": b.source_id,
                            "overlap_volume_m3": round(vol, 6),
                            "overlap_center": [cx, cy, cz],
                            "overlap_size": [sx, sy, sz],
                        },
                    )
                )

        raw_entries.sort(key=lambda pair: pair[0], reverse=True)
        total_raw = math.fsum(pair[0] for pair in raw_entries)
        return [pair[1] for pair in raw_entries], total_raw

    def collisions(
        self,
        min_volume_m3: float = 1e-4,
        ignore_ids: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """AABB broad-phase + exact OpenCASCADE B-Rep boolean intersection for solid collisions."""
        results, _ = self.collisions_with_total(min_volume_m3=min_volume_m3, ignore_ids=ignore_ids)
        return results


def _collect_stair_clearances(scene: SpatialScene, model: CompiledModel) -> list[dict[str, Any]]:
    stair_checks: list[dict[str, Any]] = []
    seen_instances: set[str] = set()
    for el in model.elements:
        if el.category != "stair":
            continue
        inst = el.instance_id or el.source_id
        if inst in seen_instances:
            continue
        seen_instances.add(inst)
        stair_checks.append(scene.clearance(stair_id=el.id))
    return stair_checks


def run_spatial_queries(
    model: CompiledModel,
    spec: dict[str, Any] | None = None,
    collisions_only: bool = False,
) -> dict[str, Any]:
    """Execute a structured spatial query spec (or full collisions + stair clearance health check)."""
    scene = SpatialScene(model)

    if collisions_only or spec is None:
        cols, total_raw = scene.collisions_with_total()
        stair_checks = _collect_stair_clearances(scene, model)
        return {
            "status": "ok",
            "model": model.gene.name,
            "units": "m (Z-up)",
            "collision_count": len(cols),
            "total_overlap_volume_m3": round(total_raw, 6),
            "collisions": cols,
            "stair_clearances": stair_checks,
        }

    out: dict[str, Any] = {
        "status": "ok",
        "model": model.gene.name,
        "units": "m (Z-up)",
    }

    if "sightlines" in spec or "sightline" in spec:
        sl_list = spec.get("sightlines")
        if sl_list is None:
            single = spec["sightline"]
            sl_list = single if isinstance(single, list) else [single]
        out["sightlines"] = [
            scene.sightline(
                origin=item["origin"],
                target=item.get("target"),
                target_id=item.get("target_id"),
                ignore_ids=item.get("ignore_ids"),
                pass_through_glass=bool(item.get("pass_through_glass", True)),
                ignore_figures=bool(item.get("ignore_figures", True)),
            )
            for item in sl_list
        ]

    if "clearances" in spec or "clearance" in spec:
        cl_list = spec.get("clearances")
        if cl_list is None:
            single = spec["clearance"]
            cl_list = single if isinstance(single, list) else [single]
        out["clearances"] = [
            scene.clearance(
                points=item.get("points"),
                stair_id=item.get("stair_id") or item.get("element_id"),
                threshold_m=float(item.get("threshold_m", 2.2)),
                sample_count=int(item.get("sample_count", 12)),
                ignore_ids=item.get("ignore_ids"),
                ignore_figures=bool(item.get("ignore_figures", True)),
            )
            for item in cl_list
        ]

    if spec.get("stair_clearances", False):
        out["stair_clearances"] = _collect_stair_clearances(scene, model)

    if spec.get("collisions", False):
        cfg = spec["collisions"] if isinstance(spec["collisions"], dict) else {}
        cols, total_raw = scene.collisions_with_total(
            min_volume_m3=float(cfg.get("min_volume_m3", 1e-4)),
            ignore_ids=cfg.get("ignore_ids"),
        )
        out["collision_count"] = len(cols)
        out["total_overlap_volume_m3"] = round(total_raw, 6)
        out["collisions"] = cols

    return out
