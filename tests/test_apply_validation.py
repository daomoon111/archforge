"""CLI regressions for partial models and project-relative custom geometry."""

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from archforge.cli import app

runner = CliRunner()

BOX = {
    "id": "valid_box", "kind": "extrude", "height": 1,
    "profile": {"kind": "rectangle", "width": 2, "depth": 3},
}
MISSING = {"id": "missing", "kind": "custom_b123d", "code_file": "missing.py"}


@pytest.mark.parametrize("flags", [[], ["--dry-run"]])
def test_partial_candidate_rejected_without_writes(tmp_path: Path, flags: list[str]) -> None:
    gene = tmp_path / "design_gene.json"
    gene.write_text(json.dumps({"name": "Original", "elements": [BOX]}))
    history = tmp_path / ".archforge/history"
    history.mkdir(parents=True)
    snapshot = history / "snapshot_0001.json"
    snapshot.write_text('{"name": "Previous"}')
    before = gene.read_bytes(), snapshot.read_bytes()
    patch = tmp_path / "add.json"
    broken = {"id": "broken", "kind": "custom_b123d", "code": "def build("}
    patch.write_text(json.dumps({"upsert_elements": [MISSING, broken]}))

    result = runner.invoke(app, ["apply", str(patch), "-d", str(tmp_path), *flags])
    assert result.exit_code == 1, result.output
    data = json.loads(result.output)
    assert data["status"] == "error" and data["committed"] is False
    assert [(e["id"], e["error_type"]) for e in data["errors"]] == [
        ("missing", "code_file_not_found"), ("broken", "syntax_error")
    ]
    assert (gene.read_bytes(), snapshot.read_bytes()) == before
    assert list(history.iterdir()) == [snapshot]


def test_apply_resolves_code_relative_to_gene_for_both_models(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    project = tmp_path / "project"
    project.mkdir()
    (project / "box.py").write_text("def build(params, bd):\n    return bd.Box(2, 3, 4)\n")
    custom = {"id": "custom", "kind": "custom_b123d", "code_file": "box.py"}
    (project / "gene.json").write_text(json.dumps({"name": "Box", "elements": [custom]}))
    patch = tmp_path / "add.json"
    patch.write_text(json.dumps({"upsert_elements": [BOX]}))

    for flags, status in [(["--dry-run"], "dry_run_ok"), ([], "applied")]:
        result = runner.invoke(app, ["apply", "add.json", "-d", "project", *flags])
        assert result.exit_code == 0, result.output
        data = json.loads(result.output)
        assert data["status"] == status
        assert data["metrics_after"]["total_solid_volume_m3"] == 30
        assert data["metrics_delta"]["total_solid_volume_m3"] == 6


def test_partial_project_still_previews_and_can_be_repaired(tmp_path: Path) -> None:
    gene = tmp_path / "gene.json"
    gene.write_text(json.dumps({"name": "Partial", "elements": [BOX, MISSING]}))
    out = tmp_path / "preview.html"
    preview = runner.invoke(app, ["preview", "-d", str(tmp_path), "-o", str(out)])
    assert preview.exit_code == 0, preview.output
    assert json.loads(preview.output)["mesh_count"] == 1
    assert "valid_box" in out.read_text()

    patch = tmp_path / "repair.json"
    patch.write_text(json.dumps({"remove_elements": ["missing"]}))
    repaired = runner.invoke(app, ["apply", str(patch), "-d", str(tmp_path)])
    assert repaired.exit_code == 0, repaired.output
    assert json.loads(gene.read_text())["elements"] == [BOX]
