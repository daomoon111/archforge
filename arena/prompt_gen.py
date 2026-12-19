"""Generate cleanly separated Zero-shot prompts for Group A (raw build123d) and Group B (archforge).

Outputs directly into `<exchange_dir>/01_prompts/` so the user can `@` them from Gemini App.
Group A prompts contain ZERO mention of `archforge` to prevent cross-contamination.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .config import DEFAULT_EXCHANGE_DIR, TASKS_FILE, ensure_exchange_layout


GROUP_A_CONTRACT = """## Output Contract (Raw `build123d` Python Script)

- Write a **single self-contained Python file** using **`build123d` (`>=0.10`)** and Python standard library (`math`) only.
- Coordinate system: **Right-handed Z-up, meters** (`X` = East, `Y` = North, `Z` = Up).
- You MUST expose `def build():` returning either:
  - a `dict[str, Shape]` mapping descriptive part names (e.g. `"slab_l1"`, `"roof_shell"`, `"glass_north"`, `"stair_main"`, `"site_terrain"`, `"scale_figure"`) to positive-volume `build123d` `Solid`/`Compound` objects (**strongly recommended** — naming glass parts with `"glass"` makes sightline rays pass through glazing, and naming terrain with `"site"` excludes it from building collision checks), OR
  - a single `build123d` `Shape`/`Compound`.
- Every solid must have strictly positive volume and **zero unintended solid-to-solid collision overlap** (use boolean `.cut()` for slab openings / archways / stair voids instead of letting solids interpenetrate!).
- Output **ONLY** the raw Python code block (no prose before or after) so it can be saved directly as `<TASK_ID>.py`.
"""

GROUP_B_CONTRACT = """## Output Contract (`archforge` Design Gene JSON)

- Output a **single valid JSON document** conforming to the `archforge` Design Gene schema (Z-up meters, `units: "m"`).
- Top-level keys:
  - `name` (str), `description` (str), `units`: `"m"`, `params` (optional `dict[str, float]`; numeric fields may use `"$param + 1.0"`),
  - `levels`: `[{"id": "L1", "name": "Ground", "elevation": 0.0, "floor_to_floor": 4.0}, ...]` (`floor_to_floor` may be `0` for top roof level),
  - `elements`: list of typed architectural elements (each with unique `id`, `kind`, `category`, `level`, `material`; optional `repeat` for repeating columns/fins/bays without copy-pasting: `{kind: "linear", count, step: [dx,dy,dz]}`, `{kind: "grid", xs: [...], ys: [...], zs?: [0], exclude?: [[x,y]]}`, or `{kind: "polar", count, center_xy: [cx,cy], start_angle_deg?: 0, step_angle_deg?, z_step?: 0}`).
- Allowed `category`: `slab | wall | column | arcade | stair | roof | skylight | curtain_wall | railing | monument | mass | figure | site`.
- Allowed `material`: `warm_stone | travertine | dark_wood | oak_wood | concrete | plaster | dark_steel | bronze | glass | marble | figure_accent | site_contour | water`.
- **Available Standard Primitives (`kind`)**:
  1. `extrude`: `profile` (`{kind: "rectangle"|"rounded_rectangle"|"circle"|"polygon"|"spline", width, depth, corner_radius, radius, points, center, rotation_deg}`), `z_base`, `height`, optional `voids` (`[{kind: "box"|"cylinder"|"extrude"|"arch_opening", ...}]`).
  2. `loft`: `sections` (`[{z, profile, scale, offset_xy, twist_deg}]`, >=2), `ruled` (bool), optional `voids`.
  3. `sweep`: `profile`, `path_points` (`[[x,y,z], ...]`), `smooth` (bool).
  4. `floor_slicer`: `outer_mass` (`extrude`|`loft`), `void_masses` (list), `elevations` (`[0.0, 4.0, ...]`), `slab_thickness`.
  5. `ribbed_skylight`: `style` (`"barrel_vault"|"dome"|"wave_shell"`), `center_xy`, `span_x`, `span_y`, `z_base`, `rise`, `orientation` (`"x"|"y"`), `rib_spacing`, `purlin_count`.
  6. `arcade`: `start` `[x,y]`, `end` `[x,y]`, `z_base`, `arch_count` or `target_bay_width`, `column_height`, `arch_rise`, `spandrel_height`, `wall_thickness`, `pier_width`, `arch_style` (`"semicircular"|"pointed"|"flat"`).
  7. `pointed_arcade`: `start`, `end`, `z_base`, `bay_count`, `column_height`, `arch_rise`, `pointedness`, `spandrel_height`.
  8. `ribbed_vault`: `center_xy`, `span_x`, `span_y`, `z_base`, `rise`, `bay_count_x`, `bay_count_y`, `pointedness`, `include_web`.
  9. `stair`: `style` (`"straight"|"grand_split"|"dogleg"|"spiral"`), `origin` `[x,y,z]`, `direction_deg` (`0=+X, 90=+Y`), `total_rise`, `width`, `has_handrails`.
  10. `helical_stair`: `center_xy`, `z_base`, `total_rise`, `inner_radius`, `outer_radius`, `start_angle_deg`, `total_angle_deg`, `include_stringers`, `include_handrails`.
  11. `cantilever_stair`: `origin` `[x,y,z]`, `direction_deg`, `total_rise`, `width`, `support_mode` (`"central_spine"|"wall_embedded"`).
  12. `balustrade`: `points` (`[[x,y], ...]`), `z_base`, `height`, `style` (`"classical"|"modern"|"parapet"`), `closed` (bool).
  13. `light_screen`: `mount` (`"linear"|"curved"|"canopy"`), `pattern` (`"vertical_louvers"|"angled_louvers"|"diamond_lattice"|"gradient_perforated"`), `start`/`end` or `path_points` or `center_xy`+`span_x`/`span_y`, `z_base`, `height`, `spacing`, `gradient_mode` (`"uniform"|"linear"|"sine_wave"|"center_open"`).
  14. `terraced_mass`: `tiers` (`[{level, z, profile, offset_xy, scale, rotation_deg, eave_overhang, slab_thickness, parapet_height, void_profile?}]`), `include_core_shell`.
  15. `skybridge`: `start` `[x,y,z]`, `end` `[x,y,z]`, `width`, `deck_thickness`, `arch_soffit_rise`, `railing_height`, `railing_style` (`"glass"|"steel_bars"|"solid_parapet"`).
  16. `site_base`: `contours` (`[{z, thickness, polygon: [[x,y], ...]}]`), optional `water_plane`.
  17. `scale_figure`: `position` `[x,y,z]`, `yaw_deg`, `height` (`1.75`).
  18. **`custom_b123d` (Escape Hatch for freeform B-Rep geometry)**:
      Use this whenever standard primitives cannot faithfully express an extreme freeform geometry (e.g. hyperbolic paraboloid saddle shell, custom acoustic baffles).
      Fields: `kind: "custom_b123d"`, `category`, `material`, `params` (dict), `timeout_sec` (default `5.0`, up to `30.0`), and `code`: a Python string defining `def build(params, bd): ...` returning a `build123d` `Shape`/`Solid`/`Compound` (only `import math` allowed; no file/os/dunder access).
- Avoid solid-to-solid collision overlaps (use `voids` on slabs/walls where stairs or openings pass through!).
- Output **ONLY** the raw JSON block (no prose before or after) so it can be saved directly as `<TASK_ID>.json`.
"""


def load_tasks(tasks_file: Path = TASKS_FILE) -> list[dict[str, Any]]:
    data = json.loads(tasks_file.read_text(encoding="utf-8-sig"))
    return list(data["tasks"])


def get_task(task_id: str, tasks_file: Path = TASKS_FILE) -> dict[str, Any]:
    for t in load_tasks(tasks_file):
        if t["id"] == task_id:
            return t
    raise KeyError(f"Unknown task_id: {task_id}")


def build_group_a_prompt(task: dict[str, Any]) -> str:
    return (
        f"# Architecture Modeling Task: {task['id']} — {task['title']}\n\n"
        f"## Architectural Brief\n\n"
        f"{task['brief']}\n\n"
        f"{GROUP_A_CONTRACT.replace('<TASK_ID>', task['id'])}"
    )


def build_group_b_prompt(task: dict[str, Any]) -> str:
    return (
        f"# Architecture Modeling Task: {task['id']} — {task['title']}\n\n"
        f"## Architectural Brief\n\n"
        f"{task['brief']}\n\n"
        f"{GROUP_B_CONTRACT.replace('<TASK_ID>', task['id'])}"
    )


def generate_prompts(
    exchange_dir: Path = DEFAULT_EXCHANGE_DIR,
    task_id: str | None = None,
    tasks_file: Path = TASKS_FILE,
) -> dict[str, Any]:
    layout = ensure_exchange_layout(exchange_dir)
    tasks = [get_task(task_id, tasks_file)] if task_id else load_tasks(tasks_file)

    written: list[str] = []
    for t in tasks:
        pa = layout["prompts_a"] / f"{t['id']}_raw_prompt.md"
        pb = layout["prompts_b"] / f"{t['id']}_archforge_prompt.md"
        pa.write_text(build_group_a_prompt(t), encoding="utf-8")
        pb.write_text(build_group_b_prompt(t), encoding="utf-8")
        written.extend([str(pa), str(pb)])

    return {
        "status": "ok",
        "task_count": len(tasks),
        "exchange_dir": str(exchange_dir),
        "files_written": written,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate separated A/B zero-shot prompts into Drive exchange dir.")
    parser.add_argument("--exchange-dir", type=Path, default=DEFAULT_EXCHANGE_DIR)
    parser.add_argument("--task", type=str, default=None, help="Optional single task_id")
    args = parser.parse_args()
    res = generate_prompts(exchange_dir=args.exchange_dir, task_id=args.task)
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
