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
    category: str
    material: str
    bmin: np.ndarray  # (3,)
    bmax: np.ndarray  # (3,)
    v0: np.ndarray  # (T, 3)
    v1: np.ndarray  # (T, 3)
    v2: np.ndarray  # (T, 3)
    e1: np.ndarray  # (T, 3)
    e2: np.ndarray  # (T, 3)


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
                    category=el.category,
                    material=el.material,
                    bmin=bmin,
                    bmax=bmax,
                    v0=v0,
                    v1=v1,
                    v2=v2,
                    e1=v1 - v0,
                    e2=v2 - v0,
                )
            )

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
        ignore_categories: set[str] | None = None,
        pass_through_glass: bool = True,
    ) -> tuple[float, np.ndarray, str] | None:
        """Vectorized Möller–Trumbore ray-triangle intersection across the Z-up scene."""
        ignore = ignore_ids or set()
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
            if m.id in ignore or m.source_id in ignore:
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
            ignore.add(el.source_id)
        elif target is not None:
            tgt = np.array([float(target[0]), float(target[1]), float(target[2])], dtype=np.float64)
            if target_id:
                ignore.add(target_id)
        else:
            raise ValueError("sightline requires either 'target' [x,y,z] or 'target_id'")

        vec = tgt - orig
        dist = float(np.linalg.norm(vec))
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
            ignore_categories={"figure"} if ignore_figures else None,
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
        """Auto-sample uniform 3D Z-up points along a stair's tread centerline."""
        n = max(3, int(sample_count))
        spec = None
        for el in self.model.gene.elements:
            if el.id == stair_id:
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
            return pts

        if isinstance(spec, CantileverStairElement):
            steps = max(2, int(round(spec.total_rise / spec.target_riser)))
            total_run = steps * spec.tread_depth
            rad = math.radians(spec.direction_deg)
            ux, uy = math.cos(rad), math.sin(rad)
            ox, oy, oz = spec.origin
            for i in range(n):
                frac = (i + 0.5) / n
                pts.append(
                    [
                        round(ox + ux * frac * total_run, 4),
                        round(oy + uy * frac * total_run, 4),
                        round(oz + frac * spec.total_rise, 4),
                    ]
                )
            return pts

        if isinstance(spec, StairElement):
            ox, oy, oz = spec.origin
            steps = max(2, int(round(spec.total_rise / spec.target_riser)))
            rad = math.radians(spec.direction_deg)
            ux, uy = math.cos(rad), math.sin(rad)
            if spec.style == "spiral":
                r_mid = 0.5 * (spec.inner_radius + spec.outer_radius)
                for i in range(n):
                    frac = (i + 0.5) / n
                    ang = rad + math.radians(frac * spec.total_angle_deg)
                    pts.append(
                        [
                            round(ox + r_mid * math.cos(ang), 4),
                            round(oy + r_mid * math.sin(ang), 4),
                            round(oz + frac * spec.total_rise, 4),
                        ]
                    )
                return pts
            if spec.style == "straight":
                total_run = steps * spec.tread_depth
                for i in range(n):
                    frac = (i + 0.5) / n
                    pts.append(
                        [
                            round(ox + ux * frac * total_run, 4),
                            round(oy + uy * frac * total_run, 4),
                            round(oz + frac * spec.total_rise, 4),
                        ]
                    )
                return pts
            if spec.style == "dogleg":
                rx, ry = uy, -ux
                lower_steps = max(2, int(round(steps * spec.landing_ratio)))
                upper_steps = max(2, steps - lower_steps)
                lower_run = lower_steps * spec.tread_depth
                upper_run = upper_steps * spec.tread_depth
                mid_z = oz + spec.total_rise * (lower_steps / steps)
                n1 = max(2, n // 2)
                n2 = max(2, n - n1)
                for i in range(n1):
                    frac = (i + 0.5) / n1
                    pts.append(
                        [
                            round(ox + ux * frac * lower_run, 4),
                            round(oy + uy * frac * lower_run, 4),
                            round(oz + frac * (mid_z - oz), 4),
                        ]
                    )
                offset_side = spec.width + 0.25
                for i in range(n2):
                    frac = (i + 0.5) / n2
                    d_back = lower_run - frac * upper_run
                    pts.append(
                        [
                            round(ox + ux * d_back + rx * offset_side, 4),
                            round(oy + uy * d_back + ry * offset_side, 4),
                            round(mid_z + frac * (oz + spec.total_rise - mid_z), 4),
                        ]
                    )
                return pts
            if spec.style == "grand_split":
                lower_steps = max(2, int(round(steps * spec.landing_ratio)))
                lower_run = lower_steps * spec.tread_depth
                mid_z = oz + spec.total_rise * (lower_steps / steps)
                for i in range(n):
                    frac = (i + 0.5) / n
                    pts.append(
                        [
                            round(ox + ux * frac * lower_run, 4),
                            round(oy + uy * frac * lower_run, 4),
                            round(oz + frac * (mid_z - oz), 4),
                        ]
                    )
                return pts

        # Generic fallback: sample along compiled bbox centerline
        comp = self._by_id.get(stair_id)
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
        if points is None and stair_id is not None:
            pts = self.sample_stair_centerline(stair_id, sample_count=sample_count)
            ignore.add(stair_id)
        elif points is not None and len(points) > 0:
            pts = [[float(p[0]), float(p[1]), float(p[2])] for p in points]
            if stair_id:
                ignore.add(stair_id)
        else:
            raise ValueError("clearance requires either 'points' or 'stair_id'")

        up_dir = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        samples: list[dict[str, Any]] = []
        min_clr: float | None = None
        worst_pt: list[float] | None = None
        overhead_id: str | None = None

        for p in pts:
            orig = np.array([p[0], p[1], p[2]], dtype=np.float64)
            # Start ray slightly above floor/tread surface (t_min=0.15m) to avoid self-hit on floor slab
            hit = self.cast_ray(
                origin=orig,
                direction=up_dir,
                t_min=0.15,
                t_max=100.0,
                ignore_ids=ignore,
                ignore_categories={"figure"} if ignore_figures else None,
                pass_through_glass=False,
            )
            if hit is None:
                samples.append(
                    {
                        "point": [round(p[0], 4), round(p[1], 4), round(p[2], 4)],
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
                        "point": [round(p[0], 4), round(p[1], 4), round(p[2], 4)],
                        "clearance_m": clr,
                        "overhead_id": hid,
                        "open_sky": False,
                        "passes": clr >= threshold_m,
                    }
                )
                if min_clr is None or clr < min_clr:
                    min_clr = clr
                    worst_pt = [round(p[0], 4), round(p[1], 4), round(p[2], 4)]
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

    def collisions(
        self,
        min_volume_m3: float = 1e-4,
        ignore_ids: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """AABB broad-phase + exact OpenCASCADE B-Rep boolean intersection for solid collisions."""
        ignore = set(ignore_ids or [])
        candidates = [
            el
            for el in self.model.elements
            if el.visible
            and el.category not in ("site", "figure")
            and el.id not in ignore
            and el.source_id not in ignore
        ]

        results: list[dict[str, Any]] = []
        n = len(candidates)
        tol = 0.005

        for i in range(n):
            a = candidates[i]
            amin, amax = a.bbox["min"], a.bbox["max"]
            for j in range(i + 1, n):
                b = candidates[j]
                # Skip sub-parts generated from the same composite primitive
                if a.source_id == b.source_id:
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
                    vol = float(inter.volume)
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
                results.append(
                    {
                        "id_a": a.id,
                        "id_b": b.id,
                        "overlap_volume_m3": round(vol, 5),
                        "overlap_center": [cx, cy, cz],
                        "overlap_size": [sx, sy, sz],
                    }
                )

        results.sort(key=lambda r: r["overlap_volume_m3"], reverse=True)
        return results


def run_spatial_queries(
    model: CompiledModel,
    spec: dict[str, Any] | None = None,
    collisions_only: bool = False,
) -> dict[str, Any]:
    """Execute a structured spatial query spec (or full collisions + stair clearance health check)."""
    scene = SpatialScene(model)

    if collisions_only or spec is None:
        cols = scene.collisions()
        stair_checks: list[dict[str, Any]] = []
        seen_stairs: set[str] = set()
        for el in model.elements:
            if el.category == "stair" and el.source_id not in seen_stairs:
                seen_stairs.add(el.source_id)
                stair_checks.append(scene.clearance(stair_id=el.source_id))
        return {
            "status": "ok",
            "model": model.gene.name,
            "units": "m (Z-up)",
            "collision_count": len(cols),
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
        stair_checks: list[dict[str, Any]] = []
        seen_stairs: set[str] = set()
        for el in model.elements:
            if el.category == "stair" and el.source_id not in seen_stairs:
                seen_stairs.add(el.source_id)
                stair_checks.append(scene.clearance(stair_id=el.source_id))
        out["stair_clearances"] = stair_checks

    if spec.get("collisions", False):
        cfg = spec["collisions"] if isinstance(spec["collisions"], dict) else {}
        cols = scene.collisions(
            min_volume_m3=float(cfg.get("min_volume_m3", 1e-4)),
            ignore_ids=cfg.get("ignore_ids"),
        )
        out["collision_count"] = len(cols)
        out["collisions"] = cols

    return out
