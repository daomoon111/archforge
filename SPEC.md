# archforge v0.4 — AI-Native Spatial Runtime & Studio Specification

## 1. Core Philosophy ("One Kernel, Multiple Lenses")

`archforge` is an AI-native spatial runtime bridging probabilistic LLMs and deterministic OpenCASCADE (`build123d`) B-Rep geometry.

- **Bitter Lesson Hygiene**: Declarative JSON primitives (`primitives.py`, `primitives_v02.py`) guarantee a reliable floor and cut token overhead, while the sandboxed `custom_b123d` escape hatch (`escape_hatch.py`) lifts the ceiling for arbitrary freeform B-Rep solids without locking the schema into brittle templates.
- **Spatial Ground-Truth Loop**: Deterministic B-Rep queries (`sightline`, `clearance`, `collisions`) and headless 5-view WebGL white-clay snapshots (`snapshot`) give LLMs exact geometric feedback instead of blind code generation.
- **Interactive 3D Sandbox First**: Single-file offline Three.js HTML sandboxes with ACES lighting, solar shadow controls, X/Y/Z clipping planes, 1.7 m eye-level walkthrough, clay/PBR toggle, Z-up coordinate picker, `--watch` SSE hot reload, and `--compare` multi-scheme split view.
- **Optional Frozen IFC4 Bridge**: `bridge_ifc.py` (`archforge export-ifc`) remains decoupled and frozen.
- **Zero Hardcoded Projects**: `src/archforge/` contains exclusively generic runtime primitives, compiler/cache, queries, renderers, and exporters. Concrete buildings live under `projects/`.

## 2. Coordinate System & Units

- **Global Units**: Meters (`m`) everywhere in Design Gene, `build123d` B-Rep solids, spatial queries, 2D section plots, 3D sandbox, and glTF/IFC exports.
- **Kernel Coordinates**: Right-handed Z-up (`X` East/Right, `Y` North/Depth, `Z` Up/Elevation).
- **3D Sandbox / glTF Coordinates**: Automatically mapped to right-handed Y-up via `(x, y, z) -> (x, z, -y)`.

## 3. Design Gene Specification (`schema.py`)

A `DesignGene` JSON document contains:

- `name`: Project name.
- `description`: Short architectural intent summary.
- `units`: `"m"` (fixed).
- `params`: Optional `dict[str, float]` of parametric variables. Numeric fields and coordinate entries in `levels` or `elements` may use safe arithmetic string expressions referencing `$param_name` (e.g. `"- $hall_width / 2"`, `"$level2_z + 0.3"`).
- `levels`: List of `LevelSpec` (`id`, `name`, `elevation`, `floor_to_floor >= 0`).
- `camera_presets`: Optional custom viewpoints (`name`, `position`, `target`).
- `elements`: List of typed architectural elements (`id`, `kind`, `category`, `level`, `material`, `visible`, optional universal `repeat`, plus kind-specific parameters).

### Profiles & Universal Instancing (`repeat`)

- **2D Profiles (`ProfileSpec`)**: `rectangle`, `rounded_rectangle` (`corner_radius`), `circle`, `polygon`, `spline`.
- **Universal `repeat` (`RepeatSpec`)**: Any element supports declarative rigid-transform arrays (`linear`, `grid` with optional `exclude`, and `polar`), reusing element-level B-Rep hash caching.

### Supported Semantic Categories & Materials

- **Categories**: `site`, `slab`, `wall`, `column`, `arcade`, `stair`, `roof`, `skylight`, `curtain_wall`, `railing`, `monument`, `mass`, `figure`.
- **Materials**: `warm_stone`, `travertine`, `dark_wood`, `oak_wood`, `concrete`, `plaster`, `dark_steel`, `bronze`, `glass`, `marble`, `figure_accent`, `site_contour`.

## 4. Primitives & Escape Hatch (`primitives.py`, `primitives_v02.py`, `escape_hatch.py`)

| Kind | Module | Description |
| :--- | :--- | :--- |
| `extrude` | `primitives.py` | Extrudes `rectangle`, `rounded_rectangle`, `circle`, `polygon`, or `spline` profiles with optional boolean `voids`. |
| `loft` | `primitives.py` | Multi-section loft with per-section elevation, profile, scale, XY offset, and `twist_deg`, plus optional `voids`. |
| `sweep` | `primitives.py` | Sweeps a 2D profile along a 3D polyline or smooth spline path. |
| `floor_slicer` | `primitives.py` | Intersects an arbitrary 3D `outer_mass` (minus optional `void_masses`) at each elevation into exact thickened floor slabs. |
| `ribbed_skylight` | `primitives.py` | Generates `barrel_vault`, `dome`, or `wave_shell` structural ribs, purlins, and glass panels using normal-offset curved bands. |
| `arcade` | `primitives.py` | Continuous colonnade & arched facade (`semicircular`, `pointed`, `flat`) with bases, shafts, capitals, and spandrel wall. |
| `stair` | `primitives.py` | Generates `straight`, `grand_split`, `dogleg`, or `spiral` stairs with stringers/handrails and riser/tread checks. |
| `helical_stair` | `primitives_v02.py` | Sculptural open-well helical stair with inner/outer radii, angular sweep, continuous stringers, and handrails. |
| `balustrade` | `primitives.py` | Sweeps handrail, plinth, and evenly spaced balusters (or solid `parapet`) along any open/closed 2D path. |
| `light_screen` | `primitives_v02.py` | Parametric louver / fin screen along a line or curve with `uniform`, `linear`, `sine_wave`, or `center_open` blade-angle gradients. |
| `site_base` | `primitives_v02.py` | Stepped topographic contour massing from elevation-tagged 2D polygons. |
| `scale_figure` | `primitives.py` | Places a 1.75 m architectural scale figure at `[x, y, z]` (ignored by default in sightline/clearance checks). |
| `custom_b123d` | `escape_hatch.py` | Sandboxed persistent subprocess escape hatch executing `def build(params, bd): ...` with per-node timeouts, `ShapeFix` recovery, and closed-solid guards. |

## 5. CLI Protocol (`cli.py`)

All commands return compact JSON to stdout:

- `archforge init <name> --dir <path>`
- `archforge inspect --dir <path> [--section summary|elements|metrics]`
- `archforge apply <patch.json> --dir <path> [--dry-run]`
- `archforge undo --dir <path>`
- `archforge query <gene.json|project_dir> [--spec <spec.json>] [--collisions-only]`
- `archforge snapshot <gene.json|project_dir> -o <out_dir> [--views <views.json>] [--clay]`
- `archforge render-section --dir <path> --axis z|x|y --pos <meters> -o <out.png>`
- `archforge preview --dir <path> [--port 8765] [--watch] [--export-html <out.html>]`
- `archforge preview --compare <gene_a.json> <gene_b.json> [--export-html <out.html>]`
- `archforge export-glb --dir <path> [--gene <gene.json>] -o <out.glb>`
- `archforge export-ifc --dir <path> -o <out.ifc>` *(optional frozen Revit bridge)*
- `archforge studio --dir <path> [--port 8765] [--provider auto|gemini|openai|cli|relay] [--model <name>] [--max-repairs 2]`
- `archforge mcp --dir <path>` *(zero-dependency JSON-RPC 2.0 stdio MCP server)*

## 6. v0.4 Studio Mode, Physical Court Calibration & MCP (`studio.py`, `studio_ui.py`, `mcp_server.py`)

- **Calibrated B-Rep Physical Court (`compiler.py`, `spatial_query.py`)**:
  - Expanded `repeat` instances receive distinct `instance_id`s so sibling copies collide and occlude independently while composite sub-parts remain grouped.
  - Interior ray origin checks (`tolerance=-1e-3`) return `0.0 m` clearance / `hit_distance_m=0.0` without false-triggering on flush floor surfaces.
  - AABB broad-phase tolerance tightened to `1e-4 m` with `math.fsum` exact overlap aggregation (`total_overlap_volume_m3`), catching 2 mm thin overlaps.
  - Stair headroom auto-sampling probes real tread top surfaces (`oz + (step_idx + 1) * riser`) with repeat transforms applied.
- **Interactive 3D Studio Loop (`studio.py`, `studio_ui.py`, `sandbox_3d.py`)**:
  - Clicking 3D parts highlights via non-invasive `THREE.BoxHelper`, syncs selection to `.archforge/studio_selection.json`, and packs selected source JSON, Z-up bboxes, neighbors, and compact `SCHEMA_CHEATSHEET`.
  - Tiered incremental physics gate silently auto-repairs failures (passing the previous failed candidate JSON back to eliminate repair amnesia) up to `max_repairs` rounds; transport/CLI timeouts fail fast (`BackendFatalError`).
  - Supports in-memory backend switching (`POST /api/studio/config`, zero disk key persistence) across `GeminiBackend`, `OpenAICompatibleBackend` (including keyless localhost Ollama), allowlisted `CliAgentBackend` (`agy`, `claude`, `gemini`, `codex`), and keyless MCP Companion Mode (`POST /api/studio/inbox`).
  - Browser `Export` (`GET /api/studio/export?format=html|step|glb`) emits 100% pure offline HTML (zero Studio injection), ISO-10303-21 STEP, or GLB; `Clear` (`POST /api/studio/clear`) saves an atomic Undo snapshot before resetting the canvas.
- **Stdlib MCP Server (`mcp_server.py`)**:
  - 7 tools over NDJSON or `Content-Length` stdio framing with stdout strictly redirected during tool execution: `archforge_get_schema`, `archforge_get_selection`, `archforge_get_pending_edit`, `archforge_inspect`, `archforge_query_physics`, `archforge_apply_patch`, `archforge_undo`.

## 7. A/B Benchmark Arena (`arena/`)

- `python -m arena.prompt_gen`: emits isolated Group A (raw `build123d`) and Group B (`archforge`) prompts for all 6 tasks in `arena/tasks.json`.
- `python -m arena.evaluate <task_id> <a|b> [submission]`: executes Group A in an external repo-isolated directory or Group B through `archforge`, computes metrics/collisions/sightlines/clearances, and captures 5-view white-clay snapshots.
- `python -m arena.blind_judge pack|score|report`: packs anonymized 2×3 white-clay contact sheets and unblinds external judge scores into `REPORT.md`.
- `python -m arena.build_showcase`: generates the static `showcase/` gallery and offline A/B 3D comparison sandboxes.
