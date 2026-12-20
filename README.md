# archforge

**An AI-Native Spatial Runtime bridging probabilistic LLMs and deterministic OpenCASCADE (`build123d`) B-Rep geometry.**

> **Live Interactive 3D Benchmark Showcase (no install required):**
> **[https://archforge.mbsd1123.workers.dev/](https://archforge.mbsd1123.workers.dev/)**
> *(Orbit, 1.7 m eye-level walkthrough, white-clay / PBR toggle, Z-up coordinate picker, and side-by-side A/B 3D sandboxes for all 6 benchmark tasks.)*

![T03 Vaulted Arcade Hall — Raw build123d vs archforge v0.3](showcase/assets/T03_compare_banner.png)

> **Status (`v0.4` Studio Preview on `feat/v04-studio`):** Adds interactive **Studio Mode** (3D click-to-anchor + natural language + silent B-Rep self-repair + browser Export/Clear/Undo), zero-key **Local CLI** (`agy` / `claude` / `gemini` / `codex`) & in-memory API/Ollama support, plus a pure-stdlib **stdio MCP Server** (7 tools) for external AI agents. Core `v0.3` primitives and double-blind benchmarks remain preserved and regression-tested.

---

## Why archforge?

When asking LLMs to generate deterministic CAD / B-Rep geometry directly in Python (`build123d` / `CadQuery`), you usually hit an awkward trade-off:

- **Raw Python code** has unlimited geometric expressiveness, but LLMs burn tokens on boilerplate, incur slow cold rebuilds, and suffer silent local-frame / axis errors (such as extruding a horizontal barrel vault vertically into a tower in `T03`).
- **Rigid high-level templates** reduce simple mistakes, but run straight into the *Bitter Lesson* wall as soon as a brief requires twisted floor plates or double-curved shells.

`archforge` resolves this with a **One Kernel + Escape Hatch** architecture:

1. **Declarative `Design Gene` JSON** (`src/archforge/schema.py`, `primitives.py`): raises the reliability floor and cuts token cost for structural/spatial primitives (`extrude`, `loft`, `floor_slicer`, `helical_stair`, `ribbed_skylight`, `light_screen`, `balustrade`, `site_base`, plus universal `repeat` arrays).
2. **Sandboxed `custom_b123d` Escape Hatch** (`src/archforge/escape_hatch.py`, `_b123d_worker.py`): lifts the ceiling for arbitrary freeform B-Rep solids (e.g., hyperbolic paraboloid shells) inside an isolated persistent subprocess worker with per-node timeouts, `ShapeFix` recovery, and closed-solid guards.
3. **Deterministic Spatial Ground Truth & Headless Vision** (`spatial_query.py`, `headless_render.py`, `sandbox_3d.py`): gives LLMs deterministic "calipers and eyes" — exact boolean overlap volume, sightline raycasts, headroom/stair clearance checks, element-level hash caching, and headless 5-view WebGL white-clay snapshots.

---

## Double-Blind A/B Benchmark (`Raw build123d` vs `archforge v0.3`)

To test whether the runtime actually helps LLMs—rather than getting in their way—`arena/` runs a physically isolated A/B evaluation across 6 orthogonal architectural tasks:

- **Group A (`Raw build123d`)**: runs in an external directory outside this repository with `src/` stripped from `sys.path` and `archforge` imports blocked via `sys.meta_path`.
- **Group B (`archforge v0.3`)**: receives the exact same brief and outputs a `Design Gene` JSON (using `custom_b123d` where needed).
- **Double-Blind Judging**: both groups export lossless OpenCASCADE `.brep` solids rendered through the identical Chrome WebGL white-clay pipeline under identical fixed 5-camera views, stitched into anonymized 2×3 contact sheets (`Candidate_1` / `Candidate_2`) and scored by an external multimodal judge on a 30-point rubric (`brief_fidelity`, `spatial_quality`, `geometric_integrity`).

### Round 2 Headline Results (after eliminating Round 1 friction points)

| Metric | Group A (`Raw build123d`) | Group B (`archforge v0.3`) | Delta |
| --- | ---: | ---: | ---: |
| **Double-Blind Wins** | 1 | **5** | **5 : 1** |
| **Blind Judge Total (6 tasks, /180)** | 118 (avg 19.67) | **147 (avg 24.50)** | **+29 pts** |
| **Mean Cold Compile Time** | 5.11 s | **1.33 s** | **3.8× faster** (6/6) |
| **Mean Compact Output Size** | 14,006 chars | **11,346 chars** | **-19.0% tokens** |
| **Total Overlap Volume** | 0.493 m³ | **0.339 m³** | **-31.2%** |
| **Sightline & Clearance Pass Rate** | 83% | **100%** | **+17 pts** |

### Per-Task Breakdown

| Task | Description | Compile (A / B) | Compact Chars (A / B) | Overlap m³ (A / B) | Blind Score /30 (A / B) | Winner |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `T01` | Cliffside Cantilevered Pavilion | 3.43s / **0.29s** | 12,020 / **9,664** | 0.000 / 0.004 | 23 / **27** | **archforge (+4)** |
| `T02` | Cultural Atrium & Helical Stair | 5.39s / **1.27s** | 21,627 / **12,444** | 0.000 / 0.007 | 25 / **26** | **archforge (+1)** |
| `T03` | Ribbed Barrel-Vaulted Arcade Hall | 2.93s / **0.55s** | 13,460 / **5,893** | 0.281 / **0.124** | 8 / **27** | **archforge (+19)** |
| `T04` | Twin Galleries & Louvered Skybridge | 5.53s / **0.31s** | 14,603 / **14,532** | 0.000 / 0.204 | 23 / **27** | **archforge (+4)** |
| `T05` | Twisted Atrium Tower (45° Loft + Slicer) | 5.15s / **2.15s** | 9,839 / 14,891 | 0.212 / **0.000** | 18 / **21** | **archforge (+3)** |
| `T06` | Hypar Acoustic Shell (Escape Hatch) | 8.25s / **3.40s** | 12,490 / **10,650** | 0.000 / 0.000 | **21** / 19 | **Raw build123d (+2)** |

> **Honest note on `T06`:** Using `custom_b123d` for the double-curved hypar shell beat raw Python by **2.4× in compile speed**, **-15% in tokens**, and **0.000 m³ overlap**, but lost by 2 blind visual points because Group B omitted a central entry aisle in the curved seating. We deliberately did **not** add a bespoke `hypar_shell` template—the escape hatch already handles freeform geometry cleanly.

Full report & methodology: [showcase/BENCHMARK_REPORT.md](showcase/BENCHMARK_REPORT.md).

---

## Quick Start

Requires Python 3.10+ (tested on Python 3.13 with `build123d 0.15.0`).

```bash
pip install -e .
pip install pytest
```

### Run the test suite

```bash
# Core kernel, escape hatch, spatial queries, 2D/3D outputs, arena harness, and Phase 3 tests
# (The optional frozen IFC4 test automatically skips if ifcopenshell is not installed)
pytest
```

### Launch v0.4 Studio Mode (Interactive 3D Co-Creation)

Click any 3D part in the browser (golden `BoxHelper` anchor, `Shift` multi-select), describe your change in natural language, and let the deterministic OpenCASCADE B-Rep physical court silently validate & auto-repair collisions or headroom violations before live hot-reloading the viewport:

```bash
# Launch interactive Studio (auto-initializes empty projects)
# Auto-connects: GEMINI_API_KEY -> OPENAI_API_KEY / local Ollama -> Local CLI (agy/claude/gemini/codex) -> MCP Companion
archforge studio --dir ./my_studio_project --port 8765

# Or pin a specific backend explicitly
archforge studio --dir ./my_studio_project --provider cli --model agy
archforge studio --dir ./my_studio_project --provider openai --model qwen2.5-coder
```

Inside the browser dock (`http://127.0.0.1:8765/`):
- **Connect AI**: switch in-memory between allowlisted Local CLIs (`agy`, `claude`, `gemini`, `codex` — zero API key), Gemini API, OpenAI-compatible / localhost Ollama, or keyless MCP mode (keys are never written to disk).
- **MCP**: copy ready-to-paste `mcpServers` JSON for Claude Code / Cursor / Antigravity, or queue 3D-anchored edits straight to `.archforge/studio_inbox.json`.
- **Export & Clear**: download a 100% pure offline 3D `.html` sandbox, lossless CAD `.step` B-Rep, or `.glb` mesh directly from the browser, or clear the canvas safely (auto-saves an `Undo` snapshot).

### Run as a Zero-Dependency MCP Server

```bash
archforge mcp --dir ./my_studio_project
```

Exposes 7 pure-stdlib JSON-RPC 2.0 stdio tools (supports both NDJSON and `Content-Length` framing): `archforge_get_schema`, `archforge_get_selection`, `archforge_get_pending_edit`, `archforge_inspect`, `archforge_query_physics`, `archforge_apply_patch`, and `archforge_undo`.

### Compile, query, preview, and snapshot a Design Gene

```bash
# Inspect project metrics & compiled elements
archforge inspect --dir projects/rpd_hall

# Run deterministic spatial ground-truth collision & clearance checks on an escape-hatch model
archforge query projects/escape_hatch_demo/gene.json --collisions-only

# Export an interactive single-file Three.js 3D sandbox (orbit, 1.7m walkthrough, clay/PBR, Z-up picker)
archforge preview --dir projects/rpd_hall --export-html preview.html

# Compare two schemes side-by-side in one offline 3D HTML viewer
archforge preview --compare projects/cliff_library/scheme_a/design_gene.json projects/cliff_library/scheme_b/design_gene.json --export-html compare.html

# Capture 5-view headless WebGL white-clay snapshots (Chrome/Edge primary, software fallback)
archforge snapshot projects/escape_hatch_demo/gene.json --out ./snapshots --clay
```

### Reproduce the A/B Arena

```bash
# Generate isolated Group A & Group B prompts into ../arena_exchange (or set ARCHFORGE_EXCHANGE_DIR)
python -m arena.prompt_gen

# Evaluate a Group A (.py) or Group B (.json) submission and emit metrics, collisions, sightlines, and 5-view clay snapshots
python -m arena.evaluate T01_cliff_pavilion b path/to/gene.json
```

---

## Repository Layout

```text
src/archforge/
  schema.py          # Pydantic v2 Design Gene schema (primitives + universal repeat)
  primitives.py      # Declarative OpenCASCADE / build123d solid builders
  compiler.py        # Element-level hash cache + compilation pipeline
  escape_hatch.py    # Sandboxed persistent subprocess runner for custom_b123d nodes
  spatial_query.py   # Deterministic sightline, headroom/stair clearance, & overlap checks
  headless_render.py # Headless Chrome WebGL 5-view snapshot capture
  sandbox_3d.py      # Self-contained Three.js viewer (--watch / --compare / 1.7m walkthrough / Studio HTTP+SSE)
  studio.py          # v0.4 Studio core: selection grounding, silent B-Rep self-repair, API/Ollama/Local CLI backends
  studio_ui.py       # Lightweight zero-dependency Studio dock injection (excluded from offline HTML exports)
  mcp_server.py      # Pure-stdlib JSON-RPC 2.0 stdio MCP server (7 tools)
  cli.py             # Typer CLI entrypoints (`studio`, `mcp`, `preview`, `query`, `snapshot`, `export-*`)
arena/
  tasks.json         # 6 orthogonal architectural benchmark specs & spatial ground-truth queries
  raw_runner.py      # Physically isolated Group A executor (blocks archforge imports)
  evaluate.py        # Unified A/B evaluator & --copy-prompt repair loop
  blind_judge.py     # Anonymized 2x3 white-clay contact sheet packer & unblinder
  build_showcase.py  # Static HTML gallery & offline 3D compare bundle builder
showcase/            # Published Round 2 benchmark report, JSON metrics, and white-clay assets
tests/               # Unit & integration test suite
```

---

## Try to Break It (Benchmark v2)

Core engine development is intentionally **paused** after `v0.3` to gather real external signal before deciding the `v0.4` roadmap:

1. **Submit a Challenge Brief (`T07–T12`)**: Open an Issue with a 3-sentence spatial/architectural brief you think will break this `JSON primitives + custom_b123d escape hatch` split.
2. **Tell us how you'd actually use it**: Would you want `archforge` wrapped as an **MCP Server** (giving Claude Code / Cursor / Antigravity deterministic collision & sightline feedback + live 3D preview), or is a standalone CLI / Python library enough?

## License

[MIT](LICENSE)
