"""AI-native compact JSON CLI protocol for archforge."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal, Optional

import typer

from .compiler import compile_gene
from .schema import DesignGene, PatchSpec, parse_design_gene
from .state import PatchValidationError, apply_patch, gene_path, init_project, load_gene, undo_last

app = typer.Typer(
    name="archforge",
    help="AI-native freeform architectural design engine (OpenCASCADE / build123d).",
    add_completion=False,
)


def _emit(payload: dict) -> None:
    typer.echo(json.dumps(payload, ensure_ascii=False, separators=(",", ":")))


def _fail(msg: str, code: int = 1) -> None:
    _emit({"status": "error", "error": msg})
    raise typer.Exit(code=code)


def _load_gene_from_file(path: Path) -> DesignGene:
    if not path.exists():
        raise FileNotFoundError(f"Design gene file not found: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    return parse_design_gene(raw)


@app.command("init")
def cmd_init(
    name: str = typer.Argument(..., help="Project name"),
    project_dir: Path = typer.Option(..., "--dir", "-d", help="Target project directory"),
    description: str = typer.Option("", "--description", help="Short architectural concept"),
) -> None:
    """Initialize a new archforge project."""
    try:
        res = init_project(name=name, project_dir=project_dir, description=description)
        _emit(res)
    except Exception as exc:
        _fail(str(exc))


@app.command("inspect")
def cmd_inspect(
    project_dir: Path = typer.Option(Path("."), "--dir", "-d", help="Project directory"),
    section: Literal["summary", "elements", "metrics"] = typer.Option(
        "summary", "--section", "-s", help="Section to inspect"
    ),
) -> None:
    """Inspect compiled 3D architectural model, elements, and metrics."""
    try:
        gene = load_gene(project_dir)
        model = compile_gene(gene, base_dir=project_dir)
        if section == "metrics":
            _emit({"status": "ok", "name": gene.name, "metrics": model.metrics})
        elif section == "elements":
            elems = [
                {
                    "id": e.id,
                    "source_id": e.source_id,
                    "kind": e.kind,
                    "category": e.category,
                    "level": e.level,
                    "material": e.material,
                    "volume_m3": e.volume,
                    "area_xy_m2": e.area_xy,
                    "bbox": e.bbox,
                    "meta": e.meta,
                }
                for e in model.elements
            ]
            _emit({"status": "ok", "name": gene.name, "elements": elems})
        else:
            _emit(
                {
                    "status": "ok",
                    "name": gene.name,
                    "description": gene.description,
                    "units": gene.units,
                    "params": gene.params,
                    "levels": [lv.model_dump() for lv in gene.levels],
                    "metrics": model.metrics,
                }
            )
    except Exception as exc:
        _fail(str(exc))


@app.command("apply")
def cmd_apply(
    patch_file: Path = typer.Argument(..., help="Path to patch JSON file"),
    project_dir: Path = typer.Option(Path("."), "--dir", "-d", help="Project directory"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Validate and preview diff without committing"),
) -> None:
    """Validate, compile-check, and atomically apply a patch JSON to the Design Gene."""
    try:
        if not patch_file.exists():
            _fail(f"Patch file not found: {patch_file}")
        with patch_file.open("r", encoding="utf-8") as f:
            raw_patch = json.load(f)
        patch = PatchSpec.model_validate(raw_patch)
        res = apply_patch(project_dir=project_dir, patch=patch, dry_run=dry_run)
        _emit(res)
    except PatchValidationError as exc:
        _emit({"status": "error", "committed": False, "error": str(exc), "errors": exc.errors})
        raise typer.Exit(code=1) from exc
    except Exception as exc:
        _fail(str(exc))


@app.command("undo")
def cmd_undo(
    project_dir: Path = typer.Option(Path("."), "--dir", "-d", help="Project directory"),
) -> None:
    """Undo the last committed patch from the snapshot stack."""
    try:
        res = undo_last(project_dir=project_dir)
        _emit(res)
    except Exception as exc:
        _fail(str(exc))


@app.command("render-section")
def cmd_render_section(
    project_dir: Path = typer.Option(Path("."), "--dir", "-d", help="Project directory"),
    axis: Literal["z", "x", "y"] = typer.Option("z", "--axis", help="Cut plane normal axis (z=plan, x/y=section)"),
    pos: float = typer.Option(1.2, "--pos", help="Cut plane position in meters"),
    out: Path = typer.Option(..., "-o", "--out", help="Output PNG path"),
    title: Optional[str] = typer.Option(None, "--title", help="Optional custom drawing title"),
) -> None:
    """Slice real 3D OpenCASCADE solids with a plane and render a 2D plan/section PNG."""
    try:
        from .section_2d import render_section_png

        gene = load_gene(project_dir)
        model = compile_gene(gene, base_dir=project_dir)
        res = render_section_png(model=model, axis=axis, pos=pos, out_path=out, title=title)
        _emit(res)
    except Exception as exc:
        _fail(str(exc))


@app.command("preview")
def cmd_preview(
    compare_files: Optional[list[Path]] = typer.Argument(
        None, help="2-3 Design Gene JSON files when using --compare"
    ),
    project_dir: Path = typer.Option(Path("."), "--dir", "-d", help="Project directory"),
    compare: bool = typer.Option(
        False, "--compare", help="Compare 2-3 Design Gene JSON files in-place"
    ),
    watch: bool = typer.Option(
        False, "--watch", "-w", help="Watch Design Gene JSON changes and live hot-reload via SSE"
    ),
    port: int = typer.Option(8765, "--port", help="Local HTTP server port when serving"),
    export_html: Optional[Path] = typer.Option(
        None, "--export-html", "-o", help="Export single-file offline 3D sandbox HTML"
    ),
) -> None:
    """Export, serve, live-watch, or multi-scheme compare in the Three.js 3D sandbox."""
    try:
        from .sandbox_3d import (
            export_compare_sandbox_html,
            export_sandbox_html,
            serve_sandbox,
            serve_sandbox_watch,
        )

        is_compare = compare or (compare_files is not None and len(compare_files) >= 2)
        if is_compare:
            files = compare_files or []
            if len(files) < 2 or len(files) > 3:
                _fail("--compare requires 2 to 3 Design Gene JSON files")
            for fp in files:
                if not fp.exists():
                    _fail(f"Design gene file not found: {fp}")

            if export_html is not None:
                models = [compile_gene(_load_gene_from_file(fp), base_dir=fp.parent) for fp in files]
                res = export_compare_sandbox_html(models=models, out_path=export_html)
                _emit(res)
            elif watch:
                serve_sandbox_watch(gene_paths=files, port=port)
            else:
                # Serve static multi-scheme compare via watch server or static HTML
                serve_sandbox_watch(gene_paths=files, port=port)
            return

        if watch:
            gp = gene_path(project_dir)
            if not gp.exists():
                _fail(f"Design gene not found at {gp}. Run `archforge init` first.")
            serve_sandbox_watch(gene_paths=[gp], port=port)
            return

        gene = load_gene(project_dir)
        model = compile_gene(gene, base_dir=project_dir)
        if export_html is not None:
            res = export_sandbox_html(model=model, out_path=export_html)
            _emit(res)
        else:
            serve_sandbox(model=model, port=port)
    except typer.Exit:
        raise
    except Exception as exc:
        _fail(str(exc))


@app.command("export-glb")
def cmd_export_glb(
    out: Path = typer.Option(..., "-o", "--out", help="Output glTF 2.0 binary (.glb) file path"),
    project_dir: Path = typer.Option(Path("."), "--dir", "-d", help="Project directory"),
    gene_file: Optional[Path] = typer.Option(
        None, "--gene", "-g", help="Optional direct path to a Design Gene JSON file"
    ),
) -> None:
    """Export compiled 3D model to universal glTF 2.0 binary (.glb) (Y-up, meters, PBR + glass BLEND)."""
    try:
        from .export_glb import export_glb

        gene = _load_gene_from_file(gene_file) if gene_file is not None else load_gene(project_dir)
        base_dir = gene_file.parent if gene_file is not None else project_dir
        model = compile_gene(gene, base_dir=base_dir)
        res = export_glb(model=model, out_path=out)
        _emit(res)
    except Exception as exc:
        _fail(str(exc))


@app.command("export-ifc")
def cmd_export_ifc(
    project_dir: Path = typer.Option(Path("."), "--dir", "-d", help="Project directory"),
    out: Path = typer.Option(..., "-o", "--out", help="Output IFC4 file path"),
) -> None:
    """Optional Revit bridge (frozen): export compiled 3D model to standard IFC4 (meters)."""
    try:
        from .bridge_ifc import export_ifc4

        gene = load_gene(project_dir)
        model = compile_gene(gene, base_dir=project_dir)
        res = export_ifc4(model=model, out_path=out)
        _emit(res)
    except Exception as exc:
        _fail(str(exc))



@app.command("query")
def cmd_query(
    gene_file: Path = typer.Argument(..., help="Path to Design Gene JSON file (or project directory)"),
    spec_file: Optional[Path] = typer.Option(
        None, "--spec", "-s", help="Path to spatial query JSON specification"
    ),
    collisions_only: bool = typer.Option(
        False, "--collisions-only", help="Run full solid collisions + stair clearance health check"
    ),
) -> None:
    """Run deterministic spatial ground-truth queries (sightline, clearance, collisions) in Z-up meters."""
    try:
        from .spatial_query import run_spatial_queries

        gp = gene_path(gene_file) if gene_file.is_dir() else gene_file
        gene = _load_gene_from_file(gp)
        model = compile_gene(gene, base_dir=gp.parent)
        spec_data = None
        if spec_file is not None:
            if not spec_file.exists():
                _fail(f"Query spec file not found: {spec_file}")
            spec_data = json.loads(spec_file.read_text(encoding="utf-8"))
        res = run_spatial_queries(
            model=model,
            spec=spec_data,
            collisions_only=collisions_only or (spec_data is None),
        )
        _emit(res)
    except typer.Exit:
        raise
    except Exception as exc:
        _fail(str(exc))


@app.command("snapshot")
def cmd_snapshot(
    gene_file: Path = typer.Argument(..., help="Path to Design Gene JSON file (or project directory)"),
    out_dir: Path = typer.Option(..., "-o", "--out", help="Output directory for PNG snapshots and manifest.json"),
    views_file: Optional[Path] = typer.Option(
        None, "--views", help="Optional JSON file with custom views [{name, eye, target, fov?, cutZ?, clayMode?}]"
    ),
    width: int = typer.Option(1280, "--width", help="Snapshot image width in pixels"),
    height: int = typer.Option(800, "--height", help="Snapshot image height in pixels"),
    clay: bool = typer.Option(False, "--clay", help="Force neutral clay shading for all views"),
) -> None:
    """Render headless multi-view PNG snapshots + manifest.json (browser primary, software fallback)."""
    try:
        from .headless_render import render_snapshots

        gp = gene_path(gene_file) if gene_file.is_dir() else gene_file
        gene = _load_gene_from_file(gp)
        model = compile_gene(gene, base_dir=gp.parent)
        custom_views = None
        if views_file is not None:
            if not views_file.exists():
                _fail(f"Views JSON file not found: {views_file}")
            raw_v = json.loads(views_file.read_text(encoding="utf-8"))
            custom_views = raw_v["views"] if isinstance(raw_v, dict) and "views" in raw_v else raw_v
        res = render_snapshots(
            model=model,
            out_dir=out_dir,
            views=custom_views,
            width=width,
            height=height,
            clay_mode=True if clay else None,
        )
        _emit(res)
    except typer.Exit:
        raise
    except Exception as exc:
        _fail(str(exc))

@app.command("studio")
def cmd_studio(
    project_dir: Path = typer.Option(Path("."), "--dir", "-d", help="Project directory (auto-initializes if empty)"),
    port: int = typer.Option(8765, "--port", help="Local HTTP server port"),
    model: Optional[str] = typer.Option(None, "--model", "-m", help="Override LLM model name"),
    provider: Literal["auto", "gemini", "openai", "cli", "relay"] = typer.Option(
        "auto", "--provider", help="LLM provider: auto (API/Ollama -> Local CLI -> MCP), gemini, openai, cli, or relay"
    ),
    max_repairs: int = typer.Option(2, "--max-repairs", help="Maximum silent B-Rep self-repair rounds"),
    relay_dir: Optional[Path] = typer.Option(
        None, "--relay-dir", help="Optional directory to write studio_prompt.md in relay mode"
    ),
) -> None:
    """Launch v0.4 Studio Mode: interactive 3D picking + natural language + silent B-Rep self-repair."""
    try:
        from .sandbox_3d import serve_studio
        from .studio import StudioController, auto_select_backend

        backend = auto_select_backend(provider=provider, model=model)
        controller = StudioController(
            project_dir=project_dir,
            backend=backend,
            max_repairs=max_repairs,
            relay_dir=relay_dir,
        )
        serve_studio(gene_file=gene_path(project_dir), controller=controller, port=port)
    except typer.Exit:
        raise
    except Exception as exc:
        _fail(str(exc))


@app.command("mcp")
def cmd_mcp(
    project_dir: Path = typer.Option(Path("."), "--dir", "-d", help="Project directory for MCP tools"),
) -> None:
    """Run zero-dependency JSON-RPC 2.0 stdio MCP server for external AI hosts."""
    try:
        from .mcp_server import run_stdio_server

        run_stdio_server(project_dir=project_dir)
    except typer.Exit:
        raise
    except Exception as exc:
        _fail(str(exc))


if __name__ == "__main__":
    app()
