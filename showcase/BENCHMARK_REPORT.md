# archforge v0.3 — A/B Benchmark Report (archforge vs Raw `build123d`)

> **Positioning**: `archforge` is an **AI-Native Spatial Runtime** sitting between probabilistic LLMs and deterministic OpenCASCADE (`build123d`) B-Rep geometry. Declarative JSON primitives protect the floor and save tokens; a sandboxed `custom_b123d` escape hatch breaks the ceiling; deterministic spatial rays (`sightline`, `clearance`, exact B-Rep `collisions`) and headless multi-camera clay snapshots give code-writing AIs real eyes and calipers.

## Headline Results (6 Orthogonal Architectural Tasks, Physically Isolated + Double-Blind White-Clay Judge)

| Metric | Raw `build123d` (Group A) | `archforge` v0.3 (Group B) | Delta |
| :--- | :---: | :---: | :--- |
| **Blind Visual Wins** | 1 / 6 | **5 / 6** | **archforge wins 5 : 1** |
| **Blind Visual Score (Total / Avg)** | 118 / 180 (19.67) | **147 / 180 (24.50)** | **+29 pts (+4.83/task)** |
| **Mean Cold Compile Time** | 5.11s | **1.33s** | **3.8x faster** (faster on 6/6 tasks) |
| **Mean Output Length (Compact)** | 14,006 chars | **11,346 chars** | **19.0% fewer tokens** |
| **Total B-Rep Overlap Volume** | 0.4928 m³ | **0.3388 m³** | **31.2% less solid collision** |
| **Sightline / Clearance Pass Rate** | 83% / 100% | **100% / 100%** | **Zero orientation failures** |

## Per-Task Breakdown

| Task | Compile Time (A / B) | Compact Chars (A / B) | Overlap m³ (A / B) | Sightline (A / B) | Blind Judge (/30) A / B | Winner | Interactive 3D |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **T01_cliff_pavilion** (Cantilevered Cliffside Overlook Pavilion) | 3.43s / **0.29s** | 12,020 / 9,664 | 0.0000 / 0.0040 | 100% / 100% | 23 / **27** | **archforge** | [3D Compare](demos/T01_cliff_pavilion_compare.html) |
| **T02_atrium_spiral_stair** (Double-Height Atrium with Sculptural Helical Stair) | 5.39s / **1.27s** | 21,627 / 12,444 | 0.0000 / 0.0070 | 100% / 100% | 25 / **26** | **archforge** | [3D Compare](demos/T02_atrium_spiral_stair_compare.html) |
| **T03_vaulted_arcade_hall** (Classical Arched Colonnade & Ribbed Barrel-Vault Gallery) | 2.93s / **0.55s** | 13,460 / 5,893 | 0.2813 / 0.1241 | 0% / 100% | 8 / **27** | **archforge** | [3D Compare](demos/T03_vaulted_arcade_hall_compare.html) |
| **T04_louvered_skybridge** (Curved Light-Screen Promenade & Elevated Skybridge) | 5.53s / **0.31s** | 14,603 / 14,532 | 0.0000 / 0.2037 | 100% / 100% | 23 / **27** | **archforge** | [3D Compare](demos/T04_louvered_skybridge_compare.html) |
| **T05_twisted_atrium_tower** (Twisted Sculptural Tower with Full-Height Void & Sliced Floor Plates) | 5.15s / **2.15s** | 9,839 / 14,891 | 0.2115 / 0.0000 | 100% / 100% | 18 / **21** | **archforge** | [3D Compare](demos/T05_twisted_atrium_tower_compare.html) |
| **T06_hypar_acoustic_shell** (Double-Curved Hyperbolic Paraboloid Acoustic Music Pavilion) | 8.25s / **3.40s** | 12,490 / 10,650 | 0.0000 / 0.0000 | 100% / 100% | 21 / **19** | Raw `build123d` | [3D Compare](demos/T06_hypar_acoustic_shell_compare.html) |

## Empirical Evolution: Round 1 → Phase 3 Friction Fixes → Round 2

We kept Round 1 failures 100% transparent and drove kernel changes strictly from measured friction:

| Stage | Blind Wins (B:A) | Blind Score (B vs A) | Mean Compile (B) | What Changed |
| :--- | :---: | :---: | :---: | :--- |
| **Round 1 (v0.3-phase2)** | 4 : 2 | 138 vs 116 (+22) | 3.74s | Caught 3 strict Pydantic schema traps (`floor_to_floor=0`, anonymous `floor_slicer` masses, 3D `path_points`), missing `rounded_rectangle` & `repeat` arrays (caused T05 20:21 loss), and 6x cold subprocess overhead on T06 (`18.35s`). |
| **Round 2 (v0.3-phase3)** | **5 : 1** | **147 vs 118 (+29)** | **1.33s** | Eliminated schema friction, added `rounded_rectangle` + universal `repeat` (`linear`/`grid`/`polar`), persistent escape-hatch worker + `ShapeFix`, figure ray exclusion, and normal-offset skylight ribs. Flipped T05 `20:21 → 21:18`, dropped T06 compile `18.35s → 3.40s` (5.4x faster), bumped T04 `20 → 27`. |

## Fair-Play Isolation Protocol

- **Physical Workspace Isolation**: Group A (`Raw build123d`) executes in an external workspace outside the repository with `src/` and `arena/` stripped from `sys.path` and `archforge` imports blocked via `sys.meta_path`.
- **Identical Verification & Rendering**: Both groups export lossless OpenCASCADE `.brep` solids into the exact same B-Rep collision checker, Z-up raytracer, and headless Chrome Three.js ACES white-clay renderer under identical fixed camera views.
- **Double-Blind Judging**: Candidate labels (`Candidate_1` / `Candidate_2`) are randomly permuted per task; the judge only sees 2×3 white-clay Contact Sheets (`2400×1000`) with zero HUD, zero source code, and zero metadata.

## Help Us Build Benchmark v2 (`T07`–`T12`)

Open [`index.html`](index.html) to inspect all 6 A/B models interactively in 3D (orbit, 1.7m eye-level walkthrough, white-clay / material toggle). Have a real architectural brief or extreme spatial constraint that you think will break `archforge`? Send us your brief — Benchmark v2 will be built strictly from real external user challenges.
