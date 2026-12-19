"""Blind-Judge Contact Sheet Packer & Unblinding Scorer (`python -m arena.blind_judge`).

Red Line #4 guarantees:
- Stitches each candidate's 5 clay-mode views into a single crisp 2x3 Contact Sheet (`2400x1000`):
  `Candidate_1_sheet.png` and `Candidate_2_sheet.png` (neutral labels only, zero tool/group leaks).
- Writes ONLY anonymized sheets + neutral `judge_prompt.md` into `<exchange_dir>/03_blind_judge/<task_id>/`.
- Writes `reveal_key.json` STRICTLY into local non-synced `../arena_secrets/<task_id>/reveal_key.json`
  and raises ValueError if `secrets_dir` ever overlaps `exchange_dir`.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from .config import (
    DEFAULT_EXCHANGE_DIR,
    DEFAULT_RUNS_DIR,
    DEFAULT_SECRETS_DIR,
    TASKS_FILE,
    assert_isolated_secrets,
    ensure_exchange_layout,
)
from .prompt_gen import get_task, load_tasks


VIEW_ORDER = [
    ("iso_sw", "1. SW Overview"),
    ("iso_ne", "2. NE Overview"),
    ("eye_entry", "3. Entry Eye (1.7m)"),
    ("eye_interior", "4. Interior Eye (1.7m)"),
    ("plan_cut", "5. Plan Section Cut"),
]


def _load_font(size: int) -> ImageFont.ImageFont:
    for name in ("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except Exception:
            continue
    return ImageFont.load_default()


def build_contact_sheet(
    snapshot_dir: Path,
    out_path: Path,
    candidate_label: str,
    task_id: str,
    task_title: str,
    tile_w: int = 800,
    tile_h: int = 500,
) -> Path:
    """Stitch 5 standard views + 1 neutral legend tile into a 2x3 PNG (2400x1000)."""
    canvas_w = tile_w * 3
    canvas_h = tile_h * 2
    sheet = Image.new("RGB", (canvas_w, canvas_h), (24, 27, 33))
    draw = ImageDraw.Draw(sheet)

    font_badge = _load_font(20)
    font_title = _load_font(28)
    font_body = _load_font(18)

    for idx, (view_name, badge_text) in enumerate(VIEW_ORDER):
        col = idx % 3
        row = idx // 3
        x0 = col * tile_w
        y0 = row * tile_h

        png_path = snapshot_dir / f"{view_name}.png"
        if png_path.exists():
            with Image.open(png_path) as im:
                tile = im.convert("RGB").resize((tile_w, tile_h), Image.Resampling.LANCZOS)
        else:
            tile = Image.new("RGB", (tile_w, tile_h), (42, 46, 54))
            td = ImageDraw.Draw(tile)
            td.text((24, tile_h // 2 - 10), f"Missing view: {view_name}", fill=(220, 120, 120), font=font_badge)

        sheet.paste(tile, (x0, y0))

        # Subtle tile border
        draw.rectangle([x0, y0, x0 + tile_w - 1, y0 + tile_h - 1], outline=(58, 64, 76), width=2)

        # Clean high-contrast top-left corner badge (strictly neutral)
        pad_x, pad_y = 12, 8
        bbox = draw.textbbox((0, 0), badge_text, font=font_badge)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        bx0, by0 = x0 + 12, y0 + 12
        bx1, by1 = bx0 + tw + pad_x * 2, by0 + th + pad_y * 2
        draw.rectangle([bx0, by0, bx1, by1], fill=(20, 23, 29), outline=(90, 98, 114), width=1)
        draw.text((bx0 + pad_x, by0 + pad_y - 2), badge_text, fill=(242, 244, 248), font=font_badge)

    # Tile 6 (bottom-right): Neutral Legend & Scale Card (ZERO source-identifying text)
    lx0, ly0 = 2 * tile_w, tile_h
    draw.rectangle([lx0, ly0, lx0 + tile_w - 1, ly0 + tile_h - 1], fill=(24, 27, 33), outline=(58, 64, 76), width=2)
    y_cursor = ly0 + 44
    draw.text((lx0 + 40, y_cursor), f"{candidate_label}", fill=(240, 186, 108), font=font_title)
    y_cursor += 50
    draw.text((lx0 + 40, y_cursor), f"Task: {task_id}", fill=(235, 238, 244), font=font_body)
    y_cursor += 34
    draw.text((lx0 + 40, y_cursor), task_title[:48], fill=(165, 174, 190), font=font_body)
    y_cursor += 52

    legend_lines = [
        "Unified White-Clay Blind Comparison Sheet",
        "Coordinate System: Z-up Meters | Equal Camera Views",
        "",
        "Panel Layout (2 x 3):",
        "  [1] SW Overview       [2] NE Overview       [3] Entry Eye (1.7m)",
        "  [4] Interior Eye      [5] Plan Cut          [6] Legend",
        "",
        "Evaluate architectural form, spatial clarity,",
        "structural plausibility, circulation, and brief fidelity.",
    ]
    for ln in legend_lines:
        draw.text((lx0 + 40, y_cursor), ln, fill=(195, 202, 214), font=font_body)
        y_cursor += 28

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, format="PNG")
    return out_path


def _build_neutral_judge_prompt(task: dict[str, Any]) -> str:
    return (
        f"# Blind Architectural Evaluation — {task['id']}: {task['title']}\n\n"
        f"You are an independent senior architectural critic conducting a **strictly blind visual comparison**.\n"
        f"Attached are two 2×3 multi-view white-clay contact sheets (`Candidate_1_sheet.png` and `Candidate_2_sheet.png`) "
        f"rendered from identical cameras and lighting for the brief below.\n\n"
        f"## Architectural Brief\n\n"
        f"{task['brief']}\n\n"
        f"## Scoring Rubric (1 to 10 per criterion)\n\n"
        f"1. **Brief Fidelity (`brief_fidelity`)**: Did the design faithfully deliver every requested spatial element, level, and opening?\n"
        f"2. **Spatial & Architectural Quality (`spatial_quality`)**: Proportions, sightlines, drama, scale, light/shadow articulation.\n"
        f"3. **Structural & Geometric Integrity (`geometric_integrity`)**: Clean joints, plausible support, no floating parts, no obvious stair/slab clipping or broken surfaces.\n\n"
        f"## Required Output Format\n\n"
        f"Return **ONLY** a valid JSON object (save as `02_submissions/blind_judge/{task['id']}.json`):\n\n"
        f"```json\n"
        f"{{\n"
        f"  \"task_id\": \"{task['id']}\",\n"
        f"  \"Candidate_1\": {{\"brief_fidelity\": 0, \"spatial_quality\": 0, \"geometric_integrity\": 0, \"total\": 0, \"notes\": \"\"}},\n"
        f"  \"Candidate_2\": {{\"brief_fidelity\": 0, \"spatial_quality\": 0, \"geometric_integrity\": 0, \"total\": 0, \"notes\": \"\"}},\n"
        f"  \"winner\": \"Candidate_1 | Candidate_2 | tie\",\n"
        f"  \"decisive_reason\": \"One concise sentence explaining why the winner won.\"\n"
        f"}}\n"
        f"```\n"
    )


def pack_blind_judge(
    task_id: str,
    exchange_dir: Path = DEFAULT_EXCHANGE_DIR,
    runs_dir: Path = DEFAULT_RUNS_DIR,
    secrets_dir: Path = DEFAULT_SECRETS_DIR,
    tasks_file: Path = TASKS_FILE,
    seed: int | None = None,
) -> dict[str, Any]:
    """Pack anonymized 2x3 contact sheets into Drive exchange dir and keep reveal_key strictly local."""
    assert_isolated_secrets(secrets_dir, exchange_dir)
    task = get_task(task_id, tasks_file)
    layout = ensure_exchange_layout(exchange_dir)

    snap_a = Path(runs_dir) / task_id / "group_a" / "snapshots"
    snap_b = Path(runs_dir) / task_id / "group_b" / "snapshots"
    if not snap_a.exists() or not snap_b.exists():
        raise FileNotFoundError(
            f"Both Group A ({snap_a}) and Group B ({snap_b}) snapshots must be evaluated before packing."
        )

    rng = random.Random(seed)
    order = ["group_a", "group_b"]
    rng.shuffle(order)
    mapping = {"Candidate_1": order[0], "Candidate_2": order[1]}

    judge_out = layout["blind_judge"] / task_id
    judge_out.mkdir(parents=True, exist_ok=True)

    sheets: dict[str, str] = {}
    for cand_label, grp in mapping.items():
        s_dir = snap_a if grp == "group_a" else snap_b
        out_png = judge_out / f"{cand_label}_sheet.png"
        build_contact_sheet(
            snapshot_dir=s_dir,
            out_path=out_png,
            candidate_label=cand_label,
            task_id=task_id,
            task_title=task["title"],
        )
        sheets[cand_label] = str(out_png)

    prompt_path = judge_out / "judge_prompt.md"
    prompt_path.write_text(_build_neutral_judge_prompt(task), encoding="utf-8")

    # Local-only secret mapping (NEVER inside exchange_dir)
    secret_task_dir = Path(secrets_dir) / task_id
    secret_task_dir.mkdir(parents=True, exist_ok=True)
    key_path = secret_task_dir / "reveal_key.json"
    key_path.write_text(
        json.dumps({"task_id": task_id, "mapping": mapping}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    return {
        "status": "ok",
        "task_id": task_id,
        "judge_dir": str(judge_out),
        "sheets": sheets,
        "judge_prompt": str(prompt_path),
        "reveal_key_local_only": str(key_path),
    }


def compile_report(
    exchange_dir: Path = DEFAULT_EXCHANGE_DIR,
    runs_dir: Path = DEFAULT_RUNS_DIR,
    secrets_dir: Path = DEFAULT_SECRETS_DIR,
    tasks_file: Path = TASKS_FILE,
) -> dict[str, Any]:
    """Unblind all available judge results & metrics, writing REPORT.md + friction.md to 04_reports/."""
    assert_isolated_secrets(secrets_dir, exchange_dir)
    layout = ensure_exchange_layout(exchange_dir)
    tasks = load_tasks(tasks_file)

    rows: list[str] = []
    friction_lines: list[str] = [
        "# archforge Arena Friction Log\n",
        "Auto-aggregated compile errors, collision hotspots, and headroom/sightline failures.\n",
    ]
    wins = {"group_a": 0, "group_b": 0, "tie": 0, "pending": 0}

    for t in tasks:
        tid = t["id"]
        ma_path = Path(runs_dir) / tid / "group_a" / "metrics.json"
        mb_path = Path(runs_dir) / tid / "group_b" / "metrics.json"
        ma = json.loads(ma_path.read_text(encoding="utf-8-sig")) if ma_path.exists() else None
        mb = json.loads(mb_path.read_text(encoding="utf-8-sig")) if mb_path.exists() else None

        # Unblind judge score if present
        judge_file = layout["sub_judge"] / f"{tid}.json"
        key_file = Path(secrets_dir) / tid / "reveal_key.json"
        a_score, b_score, winner_grp = "-", "-", "pending"
        decisive = ""
        if judge_file.exists() and key_file.exists():
            raw_j = judge_file.read_text(encoding="utf-8-sig").strip()
            if raw_j.startswith("```"):
                raw_j = "\n".join(raw_j.splitlines()[1:-1])
            jdata = json.loads(raw_j)
            mapping = json.loads(key_file.read_text(encoding="utf-8-sig"))["mapping"]
            inv = {v: k for k, v in mapping.items()}
            c_a = jdata.get(inv["group_a"], {})
            c_b = jdata.get(inv["group_b"], {})
            a_score = str(c_a.get("total", "-"))
            b_score = str(c_b.get("total", "-"))
            raw_w = str(jdata.get("winner", "tie")).strip()
            if raw_w in mapping:
                winner_grp = mapping[raw_w]
            elif raw_w == "tie":
                winner_grp = "tie"
            decisive = str(jdata.get("decisive_reason", ""))
        wins[winner_grp] = wins.get(winner_grp, 0) + 1

        def _fmt_m(m: dict[str, Any] | None) -> str:
            if not m:
                return "—"
            ok = "PASS" if m["overall_geometry_pass"] else ("COMP" if m["compile_ok"] else "FAIL")
            return f"{ok} | {m['approx_tokens']}tok | ov={m['total_overlap_volume_m3']:.2f}m³"

        rows.append(
            f"| `{tid}` | {_fmt_m(ma)} | {_fmt_m(mb)} | A:{a_score} vs B:{b_score} | **{winner_grp}** | {decisive} |"
        )

        # Friction log collection (focus on Group B failures or regressions)
        for label, m in (("Group A (raw)", ma), ("Group B (archforge)", mb)):
            if m and not m["overall_geometry_pass"]:
                friction_lines.append(f"## {tid} — {label}\n")
                if m.get("error_summary"):
                    friction_lines.append(f"- Error: `{m['error_summary']}`")
                if m.get("total_overlap_volume_m3", 0) > m.get("max_allowed_overlap_m3", 0.08):
                    friction_lines.append(f"- Overlap: `{m['total_overlap_volume_m3']} m³` ({m['collision_count']} pairs)")
                for s in m.get("sightlines", []):
                    if not s.get("passed"):
                        friction_lines.append(f"- Sightline `{s['name']}` blocked by `{s.get('hit_id')}` at `{s.get('hit_point')}`")
                for c in m.get("clearances", []):
                    if not c.get("passes_threshold"):
                        friction_lines.append(f"- Clearance `{c.get('name')}` = `{c.get('min_clearance_m')} m` (< `{c.get('threshold_m')} m`)")
                friction_lines.append("")

    report_md = (
        "# archforge A/B Arena Scoreboard (`raw build123d` vs `archforge`)\n\n"
        f"- **Summary Wins**: Group B (`archforge`) = **{wins['group_b']}** | Group A (`raw`) = **{wins['group_a']}** | Tie = **{wins['tie']}** | Pending = **{wins['pending']}**\n\n"
        "| Task | Group A (Raw build123d) | Group B (archforge) | Blind Score | Winner | Decisive Reason |\n"
        "| :--- | :--- | :--- | :--- | :--- | :--- |\n"
        + "\n".join(rows)
        + "\n"
    )

    report_path = layout["reports"] / "REPORT.md"
    friction_path = layout["reports"] / "friction.md"
    report_path.write_text(report_md, encoding="utf-8")
    friction_path.write_text("\n".join(friction_lines), encoding="utf-8")

    return {
        "status": "ok",
        "wins": wins,
        "report_path": str(report_path),
        "friction_path": str(friction_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Blind-judge contact sheet packer and unblinding scorer.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_pack = sub.add_parser("pack", help="Pack 2x3 anonymized contact sheets for a task")
    p_pack.add_argument("task_id", type=str)
    p_pack.add_argument("--seed", type=int, default=None)
    p_pack.add_argument("--exchange-dir", type=Path, default=DEFAULT_EXCHANGE_DIR)
    p_pack.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    p_pack.add_argument("--secrets-dir", type=Path, default=DEFAULT_SECRETS_DIR)

    p_score = sub.add_parser("score", help="Unblind blind-judge JSONs and compile REPORT.md")
    p_score.add_argument("--exchange-dir", type=Path, default=DEFAULT_EXCHANGE_DIR)
    p_score.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    p_score.add_argument("--secrets-dir", type=Path, default=DEFAULT_SECRETS_DIR)

    args = parser.parse_args()
    if args.cmd == "pack":
        res = pack_blind_judge(
            task_id=args.task_id,
            exchange_dir=args.exchange_dir,
            runs_dir=args.runs_dir,
            secrets_dir=args.secrets_dir,
            seed=args.seed,
        )
    else:
        res = compile_report(
            exchange_dir=args.exchange_dir,
            runs_dir=args.runs_dir,
            secrets_dir=args.secrets_dir,
        )
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
