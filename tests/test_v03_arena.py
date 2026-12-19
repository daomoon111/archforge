"""v0.3 Phase 2 tests: Arena isolation, A/B evaluation, blind-judge 2x3 packing, and browser clay snapshots.

All geometry tests execute real OpenCASCADE / build123d solids (no mocking).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from arena.blind_judge import compile_report, pack_blind_judge
from arena.config import assert_isolated_secrets, ensure_exchange_layout
from arena.evaluate import evaluate_submission, strip_markdown_fences
from arena.prompt_gen import generate_prompts, load_tasks
from arena.raw_runner import run_raw_solution
from archforge.compiler import compile_gene
from archforge.headless_render import _find_browser_binary, render_snapshots
from archforge.sandbox_3d import export_sandbox_html
from archforge.schema import parse_design_gene


def test_prompts_isolation_and_task_count(tmp_path: Path) -> None:
    tasks = load_tasks()
    assert len(tasks) == 6
    ex = tmp_path / "exchange"
    res = generate_prompts(exchange_dir=ex)
    assert res["status"] == "ok"
    assert res["task_count"] == 6

    # Red Line #4: Group A prompts must NEVER mention archforge
    for p in (ex / "01_prompts" / "group_a_raw").glob("*.md"):
        txt = p.read_text(encoding="utf-8")
        assert "archforge" not in txt.lower(), f"Leak found in {p.name}"
        assert "build123d" in txt

    for p in (ex / "01_prompts" / "group_b_archforge").glob("*.md"):
        txt = p.read_text(encoding="utf-8")
        assert "custom_b123d" in txt


def test_raw_runner_blocks_archforge_import(tmp_path: Path) -> None:
    cheat_script = tmp_path / "cheat.py"
    cheat_script.write_text(
        "import archforge\n"
        "import build123d as bd\n"
        "def build():\n"
        "    return bd.Box(2, 2, 2)\n",
        encoding="utf-8",
    )
    res = run_raw_solution(
        task_id="T_ISOLATION",
        script_path=cheat_script,
        raw_ws_root=tmp_path / "ext_raw_ws",
    )
    assert res.ok is False
    assert res.error_type in ("ImportError", "ModuleNotFoundError")
    assert "archforge" in (res.error_message or "").lower()


def test_browser_snapshot_autodetect_and_hud_hiding(tmp_path: Path) -> None:
    browser = _find_browser_binary()
    if browser is None:
        pytest.skip("No system Chrome/Edge installed on this host")

    demo_gene = REPO_ROOT / "projects" / "escape_hatch_demo" / "gene.json"
    gene = parse_design_gene(json.loads(demo_gene.read_text(encoding="utf-8")))
    model = compile_gene(gene, base_dir=demo_gene.parent)

    html_out = tmp_path / "check_hud.html"
    export_sandbox_html(model, html_out)
    html_txt = html_out.read_text(encoding="utf-8")
    assert ".topbar, .bottombar" in html_txt

    snap_dir = tmp_path / "browser_snaps"
    manifest = render_snapshots(
        model=model,
        out_dir=snap_dir,
        views=[{"name": "iso_sw", "eye": [-18, -19, 15], "target": [0, 0, 4.5], "fov": 42}],
        width=800,
        height=500,
        force_backend="browser",
        clay_mode=True,
    )
    assert manifest["backend"] == "browser"
    assert manifest["views"][0]["clayMode"] is True
    png = snap_dir / "iso_sw.png"
    assert png.exists() and png.stat().st_size > 10000
    with Image.open(png) as im:
        assert im.size == (800, 500)


def test_end_to_end_arena_eval_repair_pack_and_unblind(tmp_path: Path) -> None:
    ex = tmp_path / "exchange"
    runs = tmp_path / "runs"
    raw_ws = tmp_path / "raw_ws"
    secrets = tmp_path / "secrets"
    layout = ensure_exchange_layout(ex)

    # Secrets inside exchange_dir MUST be rejected
    with pytest.raises(ValueError, match="Isolation violation"):
        assert_isolated_secrets(ex / "03_blind_judge" / "secrets", ex)

    # Markdown fence stripping helper
    assert strip_markdown_fences("```python\nx = 1\n```") == "x = 1"
    assert strip_markdown_fences("```json\n{\"a\": 1}\n```") == '{"a": 1}'

    # Group A submission (raw build123d, deliberately wrapped in ```python fences to test auto-clean)
    sub_a = layout["sub_a"] / "T01_cliff_pavilion.py"
    sub_a.write_text(
        "```python\n"
        "import build123d as bd\n"
        "def build():\n"
        "    return {\n"
        "        'slab_lower': bd.Box(16, 10, 0.4).move(bd.Pos(0, -3, -0.2)),\n"
        "        'slab_upper': bd.Box(10, 10, 0.4).move(bd.Pos(0, 2, 3.4)),\n"
        "        'pier_w': bd.Box(0.8, 0.8, 3.2).move(bd.Pos(-4.2, 2, 1.6)),\n"
        "        'pier_e': bd.Box(0.8, 0.8, 3.2).move(bd.Pos(4.2, 2, 1.6)),\n"
        "        'roof_canopy': bd.Box(10, 10, 0.3).move(bd.Pos(0, 2, 7.15)),\n"
        "        'glass_north': bd.Box(8, 0.1, 3.0).move(bd.Pos(0, 6.8, 5.1)),\n"
        "    }\n"
        "```\n",
        encoding="utf-8",
    )

    # Group B submission (archforge Design Gene JSON)
    sub_b = layout["sub_b"] / "T01_cliff_pavilion.json"
    gene_b = {
        "name": "Cliff Pavilion B",
        "units": "m",
        "levels": [
            {"id": "L1", "name": "Lower", "elevation": 0.0, "floor_to_floor": 3.6},
            {"id": "L2", "name": "Upper", "elevation": 3.6, "floor_to_floor": 3.6},
        ],
        "elements": [
            {
                "id": "slab_lower",
                "kind": "extrude",
                "category": "slab",
                "level": "L1",
                "material": "concrete",
                "z_base": -0.4,
                "height": 0.4,
                "profile": {"kind": "rectangle", "width": 16.0, "depth": 10.0, "center": [0.0, -3.0]},
            },
            {
                "id": "slab_upper",
                "kind": "extrude",
                "category": "slab",
                "level": "L2",
                "material": "concrete",
                "z_base": 3.2,
                "height": 0.4,
                "profile": {"kind": "rectangle", "width": 10.0, "depth": 10.0, "center": [0.0, 2.0]},
            },
            {
                "id": "pier_w",
                "kind": "extrude",
                "category": "column",
                "level": "L1",
                "material": "warm_stone",
                "z_base": 0.0,
                "height": 3.2,
                "profile": {"kind": "rectangle", "width": 0.8, "depth": 0.8, "center": [-4.2, 2.0]},
            },
            {
                "id": "pier_e",
                "kind": "extrude",
                "category": "column",
                "level": "L1",
                "material": "warm_stone",
                "z_base": 0.0,
                "height": 3.2,
                "profile": {"kind": "rectangle", "width": 0.8, "depth": 0.8, "center": [4.2, 2.0]},
            },
            {
                "id": "roof_canopy",
                "kind": "extrude",
                "category": "roof",
                "level": "L2",
                "material": "warm_stone",
                "z_base": 7.0,
                "height": 0.3,
                "profile": {"kind": "rectangle", "width": 10.0, "depth": 10.0, "center": [0.0, 2.0]},
            },
            {
                "id": "fig_1",
                "kind": "scale_figure",
                "position": [2.0, 2.0, 3.6],
            },
        ],
    }
    sub_b.write_text(json.dumps(gene_b, indent=2), encoding="utf-8")

    # Evaluate both using fast software_fallback in unit test
    ma = evaluate_submission(
        "T01_cliff_pavilion",
        "a",
        exchange_dir=ex,
        runs_dir=runs,
        raw_ws_dir=raw_ws,
        force_backend="software_fallback",
    )
    mb = evaluate_submission(
        "T01_cliff_pavilion",
        "b",
        exchange_dir=ex,
        runs_dir=runs,
        raw_ws_dir=raw_ws,
        force_backend="software_fallback",
    )
    assert ma["compile_ok"] is True
    assert mb["compile_ok"] is True
    assert ma["overall_geometry_pass"] is True
    assert mb["overall_geometry_pass"] is True
    assert ma["sightline_pass_rate"] == 1.0
    assert mb["sightline_pass_rate"] == 1.0

    # Pack anonymized 2x3 blind judge sheets
    pack_res = pack_blind_judge(
        "T01_cliff_pavilion",
        exchange_dir=ex,
        runs_dir=runs,
        secrets_dir=secrets,
        seed=42,
    )
    judge_dir = Path(pack_res["judge_dir"])
    for cand in ("Candidate_1", "Candidate_2"):
        sheet = judge_dir / f"{cand}_sheet.png"
        assert sheet.exists()
        with Image.open(sheet) as im:
            assert im.size == (2400, 1000)

    # Zero identity leaks inside 03_blind_judge
    assert not (judge_dir / "reveal_key.json").exists()
    prompt_txt = (judge_dir / "judge_prompt.md").read_text(encoding="utf-8").lower()
    assert "archforge" not in prompt_txt
    assert "build123d" not in prompt_txt
    assert "group_a" not in prompt_txt
    assert "group_b" not in prompt_txt

    # Reveal key exists strictly in local secrets dir
    key_file = secrets / "T01_cliff_pavilion" / "reveal_key.json"
    assert key_file.exists()

    # Simulate blind judge output from Gemini App and compile REPORT.md
    judge_submission = layout["sub_judge"] / "T01_cliff_pavilion.json"
    judge_submission.write_text(
        json.dumps(
            {
                "task_id": "T01_cliff_pavilion",
                "Candidate_1": {"brief_fidelity": 8, "spatial_quality": 8, "geometric_integrity": 9, "total": 25, "notes": "Clean"},
                "Candidate_2": {"brief_fidelity": 7, "spatial_quality": 7, "geometric_integrity": 8, "total": 22, "notes": "Basic"},
                "winner": "Candidate_1",
                "decisive_reason": "Cleaner articulation and proportion.",
            }
        ),
        encoding="utf-8",
    )
    rep = compile_report(exchange_dir=ex, runs_dir=runs, secrets_dir=secrets)
    assert rep["status"] == "ok"
    assert Path(rep["report_path"]).exists()
    assert Path(rep["friction_path"]).exists()
    rep_txt = Path(rep["report_path"]).read_text(encoding="utf-8")
    assert "T01_cliff_pavilion" in rep_txt
    assert "A:" in rep_txt and "B:" in rep_txt


def test_repair_prompt_includes_exact_collision_coordinates(tmp_path: Path) -> None:
    ex = tmp_path / "exchange"
    runs = tmp_path / "runs"
    raw_ws = tmp_path / "raw_ws"
    layout = ensure_exchange_layout(ex)

    # Deliberately colliding Group A solids (overlap 1x2x2 = 4.0 m³ at [0.5, 0, 1])
    bad_a = layout["sub_a"] / "T01_cliff_pavilion.py"
    bad_a.write_text(
        "import build123d as bd\n"
        "def build():\n"
        "    return {\n"
        "        'block_a': bd.Box(2, 2, 2).move(bd.Pos(0, 0, 1)),\n"
        "        'block_b': bd.Box(2, 2, 2).move(bd.Pos(1, 0, 1)),\n"
        "    }\n",
        encoding="utf-8",
    )
    m = evaluate_submission(
        "T01_cliff_pavilion",
        "a",
        exchange_dir=ex,
        runs_dir=runs,
        raw_ws_dir=raw_ws,
        render=False,
    )
    assert m["compile_ok"] is True
    assert m["overall_geometry_pass"] is False
    assert m["total_overlap_volume_m3"] >= 3.9
    repair_path = Path(m["repair_prompt_path"])
    assert repair_path.exists()
    rtxt = repair_path.read_text(encoding="utf-8")
    assert "block_a" in rtxt and "block_b" in rtxt
    assert "0.5" in rtxt
