"""Real 3D OpenCASCADE plane-section slicer & architectural 2D plan/section PNG renderer."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from build123d import Plane

from .compiler import CompiledModel

CATEGORY_FILL: dict[str, str] = {
    "slab": "#d4cab8",
    "wall": "#3d3a36",
    "arcade": "#4c463f",
    "column": "#2e2b27",
    "stair": "#9e8569",
    "roof": "#3a4552",
    "skylight": "#3a4552",
    "curtain_wall": "#79b8d1",
    "railing": "#6e4e35",
    "monument": "#8e8270",
    "mass": "#b5ada0",
    "figure": "#d95b43",
}


def _project_pt(v: Any, axis: Literal["z", "x", "y"]) -> tuple[float, float]:
    if axis == "z":
        return (float(v.X), float(v.Y))
    if axis == "x":
        return (float(v.Y), float(v.Z))
    return (float(v.X), float(v.Z))


def _sample_edge_2d(edge: Any, axis: Literal["z", "x", "y"], samples: int = 16) -> tuple[list[float], list[float]]:
    xs: list[float] = []
    ys: list[float] = []
    n = 2 if edge.geom_type == "LINE" else samples
    for i in range(n + 1):
        pt = edge.position_at(i / n)
        px, py = _project_pt(pt, axis)
        xs.append(px)
        ys.append(py)
    return xs, ys


def render_section_png(
    model: CompiledModel,
    axis: Literal["z", "x", "y"],
    pos: float,
    out_path: Path,
    title: str | None = None,
) -> dict[str, Any]:
    """Intersect every 3D B-Rep solid with a real plane and render a clean architectural PNG."""
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if axis == "z":
        plane = Plane.XY.offset(pos)
        xlabel, ylabel = "X (m)", "Y (m)"
        default_title = f"{model.gene.name} — Plan Cut @ Z = {pos:.2f} m"
    elif axis == "x":
        plane = Plane.YZ.offset(pos)
        xlabel, ylabel = "Y (m)", "Z (m)"
        default_title = f"{model.gene.name} — Section Cut @ X = {pos:.2f} m"
    else:
        plane = Plane.XZ.offset(pos)
        xlabel, ylabel = "X (m)", "Z (m)"
        default_title = f"{model.gene.name} — Section Cut @ Y = {pos:.2f} m"

    fig, ax = plt.subplots(figsize=(11, 8.5), dpi=160)
    fig.patch.set_facecolor("#faf8f4")
    ax.set_facecolor("#faf8f4")

    cut_elements = 0
    total_edges = 0

    for el in model.elements:
        if not el.visible:
            continue
        bb = el.bbox
        axis_idx = {"x": 0, "y": 1, "z": 2}[axis]
        if pos < bb["min"][axis_idx] - 1e-4 or pos > bb["max"][axis_idx] + 1e-4:
            continue

        try:
            sec = el.shape.intersect(plane)
        except Exception:
            continue

        faces = list(sec.faces())
        edges = list(sec.edges())
        if not faces and not edges:
            continue

        cut_elements += 1
        fill_col = CATEGORY_FILL.get(el.category, "#888888")

        # Fill closed outer wires for architectural poché
        for f in faces:
            try:
                ow = f.outer_wire()
                poly_x: list[float] = []
                poly_y: list[float] = []
                for e in ow.edges():
                    ex, ey = _sample_edge_2d(e, axis, samples=12)
                    poly_x.extend(ex)
                    poly_y.extend(ey)
                if len(poly_x) >= 3:
                    ax.fill(poly_x, poly_y, facecolor=fill_col, alpha=0.55, edgecolor="none", zorder=2)
            except Exception:
                continue

        # Draw crisp dark section cut outlines
        for e in edges:
            try:
                ex, ey = _sample_edge_2d(e, axis, samples=14)
                ax.plot(ex, ey, color="#1d2026", linewidth=1.15, zorder=3)
                total_edges += 1
            except Exception:
                continue

    # Set clean architectural framing from overall model bbox
    bb = model.metrics["bbox"]
    if axis == "z":
        ax.set_xlim(bb["min"][0] - 2.0, bb["max"][0] + 2.0)
        ax.set_ylim(bb["min"][1] - 2.0, bb["max"][1] + 2.0)
    elif axis == "x":
        ax.set_xlim(bb["min"][1] - 2.0, bb["max"][1] + 2.0)
        ax.set_ylim(bb["min"][2] - 1.5, bb["max"][2] + 2.0)
    else:
        ax.set_xlim(bb["min"][0] - 2.0, bb["max"][0] + 2.0)
        ax.set_ylim(bb["min"][2] - 1.5, bb["max"][2] + 2.0)

    # Subtle level datum lines on vertical sections
    if axis in ("x", "y"):
        for lv in model.gene.levels:
            ax.axhline(lv.elevation, color="#9e8569", linestyle="--", linewidth=0.75, alpha=0.65, zorder=1)
            ax.text(
                ax.get_xlim()[0] + 0.4,
                lv.elevation + 0.18,
                f"{lv.id} (+{lv.elevation:.2f}m)",
                fontsize=8,
                color="#735d45",
                zorder=4,
            )

    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, linestyle=":", linewidth=0.5, color="#cbc4b8", zorder=0)
    ax.set_xlabel(xlabel, fontsize=9, color="#444")
    ax.set_ylabel(ylabel, fontsize=9, color="#444")
    ax.set_title(title or default_title, fontsize=12, fontweight="bold", color="#1e2229", pad=12)

    for spine in ax.spines.values():
        spine.set_color("#b8b0a3")

    plt.tight_layout()
    fig.savefig(out_path, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)

    return {
        "status": "ok",
        "out_path": str(out_path),
        "axis": axis,
        "pos_m": pos,
        "cut_elements": cut_elements,
        "cut_edges": total_edges,
    }
