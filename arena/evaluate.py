"""Unified A/B evaluator for archforge Arena (`python -m arena.evaluate`).

Evaluates either:
- Group A (`a`): raw `build123d` Python script executed in isolated `../arena_raw_ws/`
- Group B (`b`): `archforge` Design Gene JSON compiled with `compile_gene()`

Both groups run through the EXACT same `SpatialScene` physical checks and Three.js Chrome WebGL
clay-mode 5-view renderer (`800x500` by default) to guarantee apples-to-apples fairness.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from archforge.compiler import clear_compile_cache, compile_gene
from archforge.headless_render import compute_default_views, render_snapshots
from archforge.schema import parse_design_gene
from archforge.spatial_query import run_spatial_queries

from .config import (
    DEFAULT_EXCHANGE_DIR,
    DEFAULT_RAW_WS,
    DEFAULT_RUNS_DIR,
    TASKS_FILE,
    ensure_exchange_layout,
)
from .prompt_gen import get_task
from .raw_runner import run_raw_solution


def strip_markdown_fences(text: str) -> str:
    """Strip outer ```python / ```json fences if Gemini output was pasted verbatim."""
    s = text.strip()
    m = re.match(r"^```[a-zA-Z0-9_-]*\s*\r?\n(.*?)\r?\n```\s*$", s, flags=re.DOTALL)
    return m.group(1) if m else s


def copy_to_clipboard(text: str) -> bool:
    """Copy UTF-8 text safely to OS clipboard (UTF-16LE on Windows to prevent Chinese mojibake)."""
    try:
        if sys.platform == "win32":
            # PowerShell Set-Clipboard handles Unicode cleanly without BOM quirks
            proc = subprocess.run(
                ["powershell", "-NoProfile", "-Command", "$input | Set-Clipboard"],
                input=text.encode("utf-8"),
                capture_output=True,
                timeout=8,
                check=False,
            )
            if proc.returncode == 0:
                return True
            proc2 = subprocess.run(
                ["clip"],
                input=text.encode("utf-16le"),
                capture_output=True,
                timeout=5,
                check=False,
            )
            return proc2.returncode == 0
        if sys.platform == "darwin":
            proc = subprocess.run(["pbcopy"], input=text.encode("utf-8"), timeout=5, check=False)
            return proc.returncode == 0
        return False
    except Exception:
        return False


def build_repair_prompt(
    task: dict[str, Any],
    group: str,
    metrics: dict[str, Any],
    source_text: str,
) -> str:
    """Build a focused, deterministic repair prompt with exact coordinates/errors."""
    is_raw = group == "a"
    header = (
        f"# Repair Request — {task['id']} ({'Raw build123d Python' if is_raw else 'archforge Design Gene JSON'})\n\n"
        f"Your previous submission failed automated deterministic verification. Fix ONLY the issues below and return the complete corrected "
        f"{'Python file' if is_raw else 'JSON document'} (raw code block only, no prose).\n\n"
    )

    issues: list[str] = []
    if not metrics["compile_ok"]:
        issues.append(f"- **Compile Error**: `{metrics.get('error_summary')}`")
        if metrics.get("traceback"):
            issues.append(f"```\n{metrics['traceback'][-1500:]}\n```")

    if metrics.get("element_errors"):
        for err in metrics["element_errors"][:8]:
            issues.append(f"- **Element Error (`{err.get('id')}`)**: {err.get('error_type')} (line {err.get('line')}): {err.get('message')}")

    if metrics["compile_ok"] and metrics["total_solid_volume_m3"] < task["spatial_spec"].get("min_total_volume_m3", 1.0):
        issues.append(
            f"- **Volume Too Small**: total solid volume is `{metrics['total_solid_volume_m3']:.2f} m³`, "
            f"expected >= `{task['spatial_spec'].get('min_total_volume_m3', 1.0):.1f} m³`."
        )

    max_ov = float(task["spatial_spec"].get("max_overlap_volume_m3", 0.08))
    if metrics["total_overlap_volume_m3"] > max_ov:
        issues.append(
            f"- **Solid Collisions Exceed Threshold**: total overlap `{metrics['total_overlap_volume_m3']:.4f} m³` > `{max_ov:.3f} m³`:"
        )
        for c in metrics.get("collisions", [])[:8]:
            issues.append(
                f"  - `{c['id_a']}` <-> `{c['id_b']}`: overlap `{c['overlap_volume_m3']:.4f} m³` at Z-up `{c['overlap_center']}`"
            )

    for sl in metrics.get("sightlines", []):
        if sl.get("passed") is False:
            issues.append(
                f"- **Sightline Blocked (`{sl['name']}`)**: ray `{sl['origin']}` -> `{sl['target']}` "
                f"hit `{sl.get('hit_id')}` at `{sl.get('hit_point')}` (dist `{sl.get('hit_distance_m')} m`)."
            )

    for cl in metrics.get("clearances", []):
        if cl.get("passes_threshold") is False:
            issues.append(
                f"- **Insufficient Headroom (`{cl.get('name', 'clearance')}`)**: min headroom `{cl.get('min_clearance_m')} m` "
                f"< required `{cl.get('threshold_m')} m`, blocked overhead by `{cl.get('overhead_id')}` at `{cl.get('worst_point')}`."
            )

    for st in metrics.get("stair_clearances", []):
        if st.get("passes_threshold") is False:
            issues.append(
                f"- **Stair Headroom Violation (`{st.get('stair_id')}`)**: min headroom `{st.get('min_clearance_m')} m` "
                f"< `{st.get('threshold_m')} m`, hit `{st.get('overhead_id')}` at `{st.get('worst_point')}`."
            )

    if not issues:
        issues.append("- Geometry passed automated checks; refine architectural proportions per brief.")

    lang = "python" if is_raw else "json"
    return (
        header
        + "## Exact Failures Detected\n\n"
        + "\n".join(issues)
        + "\n\n## Previous Submission\n\n"
        + f"```{lang}\n{source_text.strip()}\n```\n"
    )


def resolve_submission_path(
    task_id: str,
    group: str,
    submission_path: Path | None,
    exchange_dir: Path,
) -> Path:
    if submission_path is not None:
        return Path(submission_path)
    layout = ensure_exchange_layout(exchange_dir)
    if group == "a":
        candidates = [
            layout["sub_a"] / f"{task_id}.py",
            layout["sub_a"] / f"{task_id}_raw.py",
        ]
    else:
        candidates = [
            layout["sub_b"] / f"{task_id}.json",
            layout["sub_b"] / f"{task_id}_gene.json",
        ]
    for c in candidates:
        if c.exists():
            return c
    return candidates[0]


def evaluate_submission(
    task_id: str,
    group: str,
    submission_path: Path | None = None,
    exchange_dir: Path = DEFAULT_EXCHANGE_DIR,
    runs_dir: Path = DEFAULT_RUNS_DIR,
    raw_ws_dir: Path = DEFAULT_RAW_WS,
    tasks_file: Path = TASKS_FILE,
    render: bool = True,
    width: int = 800,
    height: int = 500,
    force_backend: str | None = None,
    copy_prompt: bool = False,
) -> dict[str, Any]:
    """Compile, spatially verify, and clay-render a Group A or Group B submission."""
    group = group.lower().strip()
    if group not in ("a", "b"):
        raise ValueError("group must be 'a' (raw build123d) or 'b' (archforge)")

    task = get_task(task_id, tasks_file)
    layout = ensure_exchange_layout(exchange_dir)
    sub_path = resolve_submission_path(task_id, group, submission_path, exchange_dir)

    out_dir = Path(runs_dir) / task_id / f"group_{group}"
    out_dir.mkdir(parents=True, exist_ok=True)
    snap_dir = out_dir / "snapshots"

    raw_text = sub_path.read_text(encoding="utf-8-sig") if sub_path.exists() else ""
    cleaned_text = strip_markdown_fences(raw_text)
    char_count = len(cleaned_text)
    line_count = len(cleaned_text.splitlines()) if cleaned_text else 0
    approx_tokens = max(0, round(char_count / 3.5))
    compact_char_count = char_count
    if group == "b" and cleaned_text:
        try:
            compact_char_count = len(json.dumps(json.loads(cleaned_text), separators=(",", ":"), ensure_ascii=False))
        except Exception:
            compact_char_count = char_count
    compact_approx_tokens = max(0, round(compact_char_count / 3.5))

    compile_ok = False
    compile_time = 0.0
    error_summary: str | None = None
    traceback_text: str | None = None
    element_errors: list[dict[str, Any]] = []
    model = None

    if not sub_path.exists():
        error_summary = f"Submission file not found: {sub_path}"
    elif group == "a":
        cleaned_script = out_dir / "cleaned_solution.py"
        cleaned_script.write_text(cleaned_text, encoding="utf-8")
        res = run_raw_solution(task_id=task_id, script_path=cleaned_script, raw_ws_root=raw_ws_dir)
        compile_ok = res.ok
        compile_time = res.compile_time_sec
        model = res.model
        if not res.ok:
            error_summary = f"{res.error_type}: {res.error_message}"
            traceback_text = res.traceback_text
    else:
        t0 = time.perf_counter()
        try:
            clear_compile_cache()
            raw_json = json.loads(cleaned_text)
            gene = parse_design_gene(raw_json)
            model = compile_gene(gene, use_cache=False, base_dir=sub_path.parent)
            compile_time = round(time.perf_counter() - t0, 3)
            element_errors = list(model.errors)
            compile_ok = len(model.elements) > 0 and len(element_errors) == 0
            if not compile_ok:
                if element_errors:
                    error_summary = f"{len(element_errors)} element error(s): {element_errors[0].get('message')}"
                else:
                    error_summary = "Design gene compiled zero elements"
        except Exception as exc:
            compile_time = round(time.perf_counter() - t0, 3)
            error_summary = f"{type(exc).__name__}: {exc}"

    spatial_spec = task.get("spatial_spec", {})
    collisions: list[dict[str, Any]] = []
    total_overlap_vol = 0.0
    sightline_results: list[dict[str, Any]] = []
    clearance_results: list[dict[str, Any]] = []
    stair_clearances: list[dict[str, Any]] = []
    total_solid_vol = 0.0
    element_count = 0
    render_backend: str | None = None
    snapshot_manifest: str | None = None

    if model is not None and len(model.elements) > 0:
        element_count = len(model.elements)
        total_solid_vol = float(model.metrics.get("total_solid_volume_m3", 0.0))

        query_spec = {
            "sightlines": spatial_spec.get("sightlines", []),
            "clearances": spatial_spec.get("clearances", []),
            "collisions": True,
            "stair_clearances": True,
        }
        q_res = run_spatial_queries(model=model, spec=query_spec, collisions_only=False)
        collisions = q_res.get("collisions", [])
        total_overlap_vol = round(sum(float(c.get("overlap_volume_m3", 0.0)) for c in collisions), 4)
        stair_clearances = q_res.get("stair_clearances", [])

        # Annotate sightlines against expected visibility
        raw_sls = q_res.get("sightlines", [])
        for spec_sl, got_sl in zip(spatial_spec.get("sightlines", []), raw_sls):
            expect_vis = bool(spec_sl.get("expect_visible", True))
            entry = dict(got_sl)
            entry["name"] = spec_sl.get("name", "sightline")
            entry["expect_visible"] = expect_vis
            entry["passed"] = (bool(got_sl.get("visible")) == expect_vis)
            sightline_results.append(entry)

        # Annotate clearances with spec names
        raw_cls = q_res.get("clearances", [])
        for spec_cl, got_cl in zip(spatial_spec.get("clearances", []), raw_cls):
            entry = dict(got_cl)
            entry["name"] = spec_cl.get("name", "clearance")
            clearance_results.append(entry)

        if render:
            views = task.get("views") or compute_default_views(model)
            snap_res = render_snapshots(
                model=model,
                out_dir=snap_dir,
                views=views,
                width=width,
                height=height,
                force_backend=force_backend,
                clay_mode=True,
            )
            render_backend = snap_res.get("backend")
            snapshot_manifest = snap_res.get("manifest_path")

    sl_pass_rate = (
        round(sum(1 for s in sightline_results if s["passed"]) / len(sightline_results), 3)
        if sightline_results
        else 1.0
    )
    cl_pass_rate = (
        round(sum(1 for c in clearance_results if c.get("passes_threshold")) / len(clearance_results), 3)
        if clearance_results
        else 1.0
    )
    st_pass_rate = (
        round(sum(1 for s in stair_clearances if s.get("passes_threshold")) / len(stair_clearances), 3)
        if stair_clearances
        else None
    )

    max_ov = float(spatial_spec.get("max_overlap_volume_m3", 0.08))
    min_vol = float(spatial_spec.get("min_total_volume_m3", 1.0))
    overall_pass = (
        compile_ok
        and total_solid_vol >= min_vol
        and total_overlap_vol <= max_ov
        and sl_pass_rate == 1.0
        and cl_pass_rate == 1.0
        and (st_pass_rate is None or st_pass_rate == 1.0)
    )

    metrics: dict[str, Any] = {
        "task_id": task_id,
        "group": f"group_{group}",
        "submission_path": str(sub_path),
        "compile_ok": compile_ok,
        "compile_time_sec": compile_time,
        "overall_geometry_pass": overall_pass,
        "char_count": char_count,
        "compact_char_count": compact_char_count,
        "line_count": line_count,
        "approx_tokens": approx_tokens,
        "compact_approx_tokens": compact_approx_tokens,
        "element_count": element_count,
        "total_solid_volume_m3": round(total_solid_vol, 3),
        "collision_count": len(collisions),
        "total_overlap_volume_m3": total_overlap_vol,
        "max_allowed_overlap_m3": max_ov,
        "sightline_pass_rate": sl_pass_rate,
        "clearance_pass_rate": cl_pass_rate,
        "stair_clearance_pass_rate": st_pass_rate,
        "render_backend": render_backend,
        "snapshot_manifest": snapshot_manifest,
        "error_summary": error_summary,
        "element_errors": element_errors,
        "collisions": collisions,
        "sightlines": sightline_results,
        "clearances": clearance_results,
        "stair_clearances": stair_clearances,
    }
    if traceback_text:
        metrics["traceback"] = traceback_text

    metrics_path = out_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    metrics["metrics_path"] = str(metrics_path)

    # Always write repair prompt to Drive exchange dir on failure (or when --copy-prompt is requested)
    if (not overall_pass) or copy_prompt:
        repair_md = build_repair_prompt(task, group, metrics, cleaned_text)
        repair_file = layout["prompts_repairs"] / f"{task_id}_group_{group}_repair.md"
        repair_file.write_text(repair_md, encoding="utf-8")
        metrics["repair_prompt_path"] = str(repair_file)
        if copy_prompt:
            metrics["copied_to_clipboard"] = copy_to_clipboard(repair_md)

    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a Group A (raw) or Group B (archforge) arena submission.")
    parser.add_argument("task_id", type=str, help="Task ID from arena/tasks.json (e.g. T01_cliff_pavilion)")
    parser.add_argument("group", choices=["a", "b"], help="a = raw build123d, b = archforge")
    parser.add_argument("submission", type=Path, nargs="?", default=None, help="Optional explicit path to .py/.json")
    parser.add_argument("--exchange-dir", type=Path, default=DEFAULT_EXCHANGE_DIR)
    parser.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    parser.add_argument("--raw-ws-dir", type=Path, default=DEFAULT_RAW_WS)
    parser.add_argument("--width", type=int, default=800)
    parser.add_argument("--height", type=int, default=500)
    parser.add_argument("--no-render", action="store_true")
    parser.add_argument("--copy-prompt", action="store_true", help="Copy repair prompt to clipboard (UTF-16LE)")
    args = parser.parse_args()

    res = evaluate_submission(
        task_id=args.task_id,
        group=args.group,
        submission_path=args.submission,
        exchange_dir=args.exchange_dir,
        runs_dir=args.runs_dir,
        raw_ws_dir=args.raw_ws_dir,
        render=not args.no_render,
        width=args.width,
        height=args.height,
        copy_prompt=args.copy_prompt,
    )
    summary = {k: v for k, v in res.items() if k not in ("traceback",)}
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
