# archforge v0.1 — AI-Native Freeform Architectural Design Engine

## 1. Core Philosophy

`archforge` is a general-purpose, parametric, freeform 3D architectural design engine built on top of OpenCASCADE (`build123d`).

- **No orthogonal grid lock-in**: Supports arbitrary polygons, closed periodic splines, multi-section twisted/tapered lofts, 3D path sweeps, boolean unions/cuts, classical arcades, ribbed barrel vaults, domes, and wave-shell skylights.
- **Form-Driven Tectonics**: Human architectural intent is encoded as a compact **Design Gene (`design_gene.json`)** with optional parametric variables (`params`) and `$var` expressions. Modifying a dimension or swapping a roof form automatically recomputes floor slabs, bay counts, rib spacing, stairs, and floor-area metrics with zero mesh distortion.
- **Interactive 3D Architectural Sandbox First**: Primary deliverable is a single-file offline HTML 3D sandbox with solar time/azimuth shadow controls, X/Y/Z real-time clipping planes, 1.75 m scale figures, camera presets, element tree, and live metrics.
- **Optional Revit / IFC4 Bridge**: IFC4 export (`archforge export-ifc`) is decoupled as an optional downstream bridge.
- **Zero Hardcoded Projects**: `src/archforge/` contains exclusively generic architectural primitives, compilers, renderers, and exporters. Concrete buildings live strictly under `projects/`.

## 2. Coordinate System & Units

- **Global Units**: Meters (`m`) everywhere in Design Gene, `build123d` B-Rep solids, 2D section plots, 3D sandbox, and IFC4 export (`SIUNIT` metre).
- **Kernel Coordinates**: Right-handed Z-up (`X` East/Right, `Y` North/Depth, `Z` Up/Elevation).
- **3D Sandbox Coordinates**: Automatically converted to Three.js right-handed Y-up via `(x, y, z) -> (x, z, -y)`.

## 3. Design Gene Specification (`schema.py`)

A `DesignGene` JSON document contains:

- `name`: Project name.
- `description`: Short architectural intent summary.
- `units`: `"m"` (fixed).
- `params`: Optional `dict[str, float]` of parametric variables. Any numeric field or coordinate entry in `levels` or `elements` may be a safe arithmetic string expression referencing `$param_name` (e.g. `"- $hall_width / 2"`, `"$level2_z + 0.3"`).
- `levels`: List of `LevelSpec` (`id`, `name`, `elevation`, `floor_to_floor`).
- `camera_presets`: Optional custom viewpoints (`name`, `position`, `target`).
- `elements`: List of typed architectural elements (`id`, `kind`, `category`, `level`, `material`, `visible`, plus kind-specific parameters).

### Supported Semantic Categories & Materials

- **Categories**: `slab`, `wall`, `column`, `arcade`, `stair`, `roof`, `skylight`, `curtain_wall`, `railing`, `monument`, `mass`, `figure`.
- **Materials**: `warm_stone`, `travertine`, `dark_wood`, `oak_wood`, `concrete`, `plaster`, `dark_steel`, `bronze`, `glass`, `marble`, `figure_accent`.

## 4. Universal Architectural Primitives (`primitives.py`)

| Kind | Function | Description |
| :--- | :--- | :--- |
| `extrude` | `build_extrude` | Extrudes arbitrary polygon, periodic spline, rectangle, or circle profile with optional boolean `voids` (box, cylinder, arch opening, polygon cutout). |
| `loft` | `build_loft` | Multi-section loft with per-section elevation, profile, scale, XY offset, and twist angle (`twist_deg`), plus optional `voids`. |
| `sweep` | `build_sweep` | Sweeps a 2D profile along a 3D polyline or smooth spline path. |
| `floor_slicer` | `slice_floors_from_mass` | Intersects an arbitrary 3D outer mass (minus optional void masses) at each elevation to produce exact thickened 3D floor slabs and net floor areas. |
| `ribbed_skylight` | `generate_ribbed_skylight` | Generates `barrel_vault`, `dome`, or freeform `wave_shell` structural ribs, purlins, and translucent glass panels that auto-recompute bay spacing on span changes. |
| `arcade` | `build_arcade` | Generates a continuous colonnade & arched facade (`semicircular`, `pointed`, `flat`) with bases, shafts, capitals, and spandrel wall; auto-computes arch count from `target_bay_width`. |
| `stair` | `build_stair` | Generates `straight`, `grand_split`, `dogleg`, or `spiral` stairs with stringers/handrails and automatic ergonomic riser/tread validation. |
| `balustrade` | `build_balustrade` | Sweeps handrail, plinth, and evenly spaced balusters (or solid `parapet`) along any open/closed 2D path. |
| `scale_figure` | `build_scale_figure` | Places a clean 1.75 m architectural scale human figure at `[x, y, z]`. |

## 5. CLI Protocol (`cli.py`)

All commands return compact JSON to stdout:

- `archforge init <name> --dir <path>`
- `archforge inspect --dir <path> [--section summary|elements|metrics]`
- `archforge apply <patch.json> --dir <path> [--dry-run]`
- `archforge undo --dir <path>`
- `archforge render-section --dir <path> --axis z|x|y --pos <meters> -o <out.png>`
- `archforge preview --dir <path> [--port 8765] [--export-html <out.html>]`
- `archforge export-ifc --dir <path> -o <out.ifc>`
