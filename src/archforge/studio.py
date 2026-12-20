"""archforge v0.4 Studio Mode: Selection Grounding, Silent B-Rep Self-Repair, and Pluggable LLM Backends."""

from __future__ import annotations

import copy, json, os, re, shutil, subprocess, sys, tempfile, threading, time, urllib.error, urllib.parse, urllib.request
from pathlib import Path
from typing import Any, Callable, Protocol

from .compiler import CompiledElement, CompiledModel, compile_gene
from .schema import PatchSpec, parse_design_gene
from .spatial_query import run_spatial_queries
from .state import _apply_patch_to_raw, _atomic_write_json, _push_snapshot, gene_path, history_dir, init_project, load_raw_gene, undo_last

SELECTION_REL_PATH = ".archforge/studio_selection.json"
INBOX_REL_PATH = ".archforge/studio_inbox.json"
SUPPORTED_CLI_AGENTS: tuple[str, ...] = ("agy", "claude", "gemini", "codex")
DELTA_OVERLAP_HARD_LIMIT = 0.02
TOUCHED_PAIR_HARD_LIMIT = 0.05
TOTAL_OVERLAP_HARD_LIMIT = 0.12
STAIR_CLEARANCE_MIN_M = 2.2

SCHEMA_CHEATSHEET = """Compact DesignGene / PatchSpec Schema (Z-up meters, units="m"):
- Full DesignGene (empty project): {"name":"...","description":"...","units":"m","params":{},"levels":[{"id":"L1","name":"Ground","elevation":0.0,"floor_to_floor":4.0}],"elements":[...]}
- Minimal PatchSpec (existing project): {"description":"...","set_meta":{},"set_params":{},"upsert_levels":[],"remove_levels":[],"upsert_elements":[],"remove_elements":[]}
- Every element: {"id":"unique_id","kind":"...","category":"slab|wall|column|arcade|stair|roof|skylight|curtain_wall|railing|monument|mass|figure|site","level":"L1","material":"warm_stone|travertine|dark_wood|oak_wood|concrete|plaster|dark_steel|bronze|glass|marble|figure_accent|site_contour|water", ...}
- Optional `repeat` on any element: {"kind":"linear","count":4,"step":[3,0,0]} | {"kind":"grid","xs":[-3,3],"ys":[-3,3],"zs":[0]} | {"kind":"polar","count":6,"center_xy":[0,0],"start_angle_deg":0}
- `profile` (ProfileSpec): {"kind":"rectangle","center":[x,y],"width":w,"depth":d,"rotation_deg":0} | {"kind":"rounded_rectangle","center":[x,y],"width":w,"depth":d,"corner_radius":r} | {"kind":"circle","center":[x,y],"radius":r} | {"kind":"polygon"|"spline","points":[[x,y],...]}
- `voids` items (VoidSpec): {"kind":"box","center":[x,y,z],"size":[sx,sy,sz]} | {"kind":"cylinder","center_xy":[x,y],"z_base":z,"height":h,"radius":r} | {"kind":"extrude","profile":{...},"z_base":z,"height":h} | {"kind":"arch_opening","center_xy":[x,y],"z_base":z,"width":w,"spring_height":sh,"arch_rise":ar,"depth":d,"rotation_deg":0}
- Element kinds & required fields:
  * `extrude`: profile, z_base, height, voids?
  * `loft`: sections:[{"z":z,"profile":{...},"scale":1,"offset_xy":[0,0],"twist_deg":0},...], ruled?, voids?
  * `sweep`: profile, path_points:[[x,y,z],...], smooth?
  * `stair`: style:"straight"|"dogleg"|"spiral"|"grand_split", origin:[x,y,z], direction_deg, total_rise, width, tread_depth, target_riser
  * `helical_stair`: center_xy:[x,y], z_base, total_rise, inner_radius, outer_radius, start_angle_deg, total_angle_deg
  * `cantilever_stair`: origin:[x,y,z], direction_deg, total_rise, width, tread_depth, support_mode:"central_spine"|"wall_embedded"
  * `balustrade`: points:[[x,y],...], z_base, height, style:"modern"|"classical"|"parapet", post_spacing, thickness, closed?
  * `light_screen`: mount:"linear"|"curved"|"canopy", pattern:"vertical_louvers"|"angled_louvers"|"diamond_lattice"|"gradient_perforated", start/end or center_xy/span_x/span_y, z_base, height, spacing
  * `arcade` / `pointed_arcade`: start:[x,y], end:[x,y], z_base, column_height, arch_rise, wall_thickness, pier_width
  * `ribbed_vault`: center_xy:[x,y], span_x, span_y, z_base, rise, bay_count_x, bay_count_y
  * `ribbed_skylight`: center_xy:[x,y], span_x, span_y, z_base, arch_rise, rib_count
  * `scale_figure`: position:[x,y,z], yaw_deg, height (1.75)
  * `custom_b123d`: code (or code_file) defining `def build(params, bd): ...` returning a closed Solid/Compound (only `import math`; no os/open/dunders), params:{}"""

STUDIO_SYSTEM_PROMPT = f"""You are the AI architectural geometry engine inside archforge Studio (Z-up meters, units="m").
Return ONLY a single valid JSON object (no prose outside JSON).
{SCHEMA_CHEATSHEET}
Architectural craft: prefer expressive built-in primitives (`pointed_arcade`, `ribbed_vault`, `ribbed_skylight`, `helical_stair`, `cantilever_stair`, `balustrade`, `light_screen`, `arch_opening` voids, and `custom_b123d` for bespoke roofs/shells) over plain stacked cylinders/boxes; for a major full-scene redesign on an existing project you may return a complete DesignGene JSON.
Non-planar closed spline tip (Roger Maitland / gumyr): when lofting non-planar closed spline Wires (e.g. offset hyperbolic shells), do NOT call `Solid.loft(wires, ruled=False)` directly (open ends / invalid solid); build curved faces first via `bd.Face.make_surface(wire)` then `bd.loft([faces[0], faces[-1]])`.
Physics rules: positive volume, valid B-Rep topology, cut `voids` to avoid collisions, stairs must NOT intersect solid slabs/walkways (> 0.20 m³ — cut a matching stairwell void or keep stair runs clear of slabs), stair headroom >= 2.2m; upsert full element JSON with the same `id`."""


class LLMBackend(Protocol):
    provider_name: str
    model_name: str
    def generate(self, system_prompt: str, user_prompt: str) -> str: ...


class BackendFatalError(RuntimeError):
    """Non-retryable LLM transport/timeout/CLI execution error (fail fast, skip physics retries)."""


def _post_json(url: str, body: dict[str, Any], headers: dict[str, str], timeout_sec: float, label: str) -> dict[str, Any]:
    req = urllib.request.Request(url, data=json.dumps(body, ensure_ascii=False).encode("utf-8"), headers={"Content-Type": "application/json", **headers}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise BackendFatalError(f"{label} HTTP {exc.code}: {exc.read().decode('utf-8', errors='replace')[:400]}") from exc
    except (urllib.error.URLError, TimeoutError) as exc:
        raise BackendFatalError(f"{label} connection error: {exc}") from exc


class GeminiBackend:
    provider_name = "gemini"

    def __init__(self, api_key: str | None = None, model: str | None = None, timeout_sec: float = 90.0) -> None:
        self.api_key = (api_key or os.environ.get("GEMINI_API_KEY", "")).strip()
        if not self.api_key:
            raise ValueError("GEMINI_API_KEY is required for GeminiBackend")
        self.model_name = (model or os.environ.get("ARCHFORGE_MODEL") or "gemini-2.5-flash").strip()
        self.timeout_sec = timeout_sec

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{urllib.parse.quote(self.model_name, safe='')}:generateContent?key={urllib.parse.quote(self.api_key, safe='')}"
        body = {"systemInstruction": {"parts": [{"text": system_prompt}]}, "contents": [{"role": "user", "parts": [{"text": user_prompt}]}], "generationConfig": {"temperature": 0.2, "responseMimeType": "application/json"}}
        data = _post_json(url, body, {}, self.timeout_sec, "Gemini API")
        cands = data.get("candidates") or []
        if not cands:
            raise RuntimeError(f"Gemini API returned no candidates: {str(data)[:300]}")
        return "\n".join(str(p.get("text", "")) for p in (cands[0].get("content", {}).get("parts") or []) if "text" in p).strip()


class OpenAICompatibleBackend:
    provider_name = "openai"

    def __init__(self, api_key: str | None = None, base_url: str | None = None, model: str | None = None, timeout_sec: float = 90.0) -> None:
        self.api_key = (api_key if api_key is not None else os.environ.get("OPENAI_API_KEY", "")).strip()
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        self.model_name = (model or os.environ.get("ARCHFORGE_MODEL") or "gpt-4o-mini").strip()
        self.timeout_sec = timeout_sec
        if not self.api_key and not _is_local_url(self.base_url):
            raise ValueError("OPENAI_API_KEY is required for non-local OpenAI-compatible endpoints")

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        body = {"model": self.model_name, "temperature": 0.2, "messages": [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]}
        data = _post_json(f"{self.base_url}/chat/completions", body, headers, self.timeout_sec, "OpenAI API")
        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError(f"OpenAI API returned no choices: {str(data)[:300]}")
        return str(choices[0].get("message", {}).get("content", "")).strip()


def detect_installed_clis() -> list[str]:
    """Return allowlisted local AI CLIs currently available on PATH."""
    return [name for name in SUPPORTED_CLI_AGENTS if shutil.which(name)]


class CliAgentBackend:
    """Zero-API-key backend invoking an allowlisted local AI CLI (agy|claude|gemini|codex)."""

    provider_name = "cli"

    def __init__(self, cli_name: str | None = None, model: str | None = None, timeout_sec: float = 240.0) -> None:
        raw_cli = (cli_name or "").strip().lower()
        raw_model = (model or "").strip() or None
        if ":" in raw_cli and not raw_model:
            raw_cli, raw_model = raw_cli.split(":", 1)
            raw_model = raw_model.strip() or None
        if not raw_cli:
            if raw_model and raw_model.lower() in SUPPORTED_CLI_AGENTS:
                raw_cli, raw_model = raw_model.lower(), None
            else:
                avail = detect_installed_clis()
                if not avail:
                    raise ValueError(f"No supported local AI CLI found on PATH ({', '.join(SUPPORTED_CLI_AGENTS)})")
                raw_cli = avail[0]
        if raw_cli not in SUPPORTED_CLI_AGENTS:
            raise ValueError(f"Unsupported CLI '{raw_cli}' (allowed: {', '.join(SUPPORTED_CLI_AGENTS)})")
        exe = shutil.which(raw_cli)
        if not exe:
            raise ValueError(f"Local CLI '{raw_cli}' is not installed on PATH")
        self.cli_name = raw_cli
        self.executable = exe
        self.cli_model = raw_model if (raw_model and raw_model.lower() != raw_cli) else None
        self.model_name = f"{raw_cli}:{self.cli_model}" if self.cli_model else raw_cli
        self.timeout_sec = timeout_sec

    def _build_command(self, combined_prompt: str, effort: str = "low") -> tuple[list[str], str | None]:
        if self.cli_name == "agy":
            cmd = [self.executable, "--disable-slash-commands", "--output-format", "text", "--effort", effort]
            if self.cli_model:
                cmd.extend(["--model", self.cli_model])
            cmd.extend(["-p", combined_prompt])
            return cmd, None
        if self.cli_name == "claude":
            cmd = [self.executable, "-p", "--tools", "", "--output-format", "text"]
            if self.cli_model:
                cmd.extend(["--model", self.cli_model])
            return cmd, combined_prompt
        if self.cli_name == "gemini":
            cmd = [self.executable, "-p", ""]
            if self.cli_model:
                cmd.extend(["-m", self.cli_model])
            return cmd, combined_prompt
        cmd = [self.executable, "exec", "--skip-git-repo-check"]
        if self.cli_model:
            cmd.extend(["-m", self.cli_model])
        cmd.append("-")
        return cmd, combined_prompt

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        is_repair = "Deterministic B-Rep Physics Verification FAILED" in user_prompt
        effort = "medium" if is_repair else "low"
        combined = (
            "Do NOT call any tools or read/write files. Return ONLY a single valid JSON object.\n\n"
            f"{system_prompt}\n\n---\n\n{user_prompt}\n"
        )
        if self.cli_name == "agy" and len(combined) > 26000:
            marker = "## Deterministic B-Rep Physics Verification FAILED"
            idx = user_prompt.find(marker)
            if idx != -1:
                tail = user_prompt[idx:]
                budget = max(2000, 25000 - len(system_prompt) - len(tail))
                trimmed = user_prompt[:budget] + "\n...[context truncated for CLI limit]...\n\n" + tail
            else:
                trimmed = user_prompt[: max(4000, 25500 - len(system_prompt))]
            combined = (
                "Do NOT call any tools or read/write files. Return ONLY a single valid JSON object.\n\n"
                f"{system_prompt}\n\n---\n\n{trimmed}\n"
            )
        cmd, stdin_txt = self._build_command(combined, effort=effort)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            try:
                proc = subprocess.run(
                    cmd,
                    input=stdin_txt,
                    stdin=subprocess.DEVNULL if stdin_txt is None else None,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    cwd=td,
                    timeout=self.timeout_sec,
                    shell=False,
                )
            except subprocess.TimeoutExpired as exc:
                raise BackendFatalError(f"Local CLI '{self.cli_name}' timed out after {int(self.timeout_sec)}s") from exc
        out = (proc.stdout or "").strip()
        if proc.returncode != 0:
            err = (proc.stderr or out or "").strip()[:320]
            raise BackendFatalError(f"Local CLI '{self.cli_name}' exited {proc.returncode}: {err}")
        if not out:
            err = (proc.stderr or "").strip()[:320]
            raise BackendFatalError(f"Local CLI '{self.cli_name}' returned empty output{(': ' + err) if err else ''}")
        return out


class RelayBackend:
    provider_name = "relay"
    model_name = "manual-relay"

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        raise RuntimeError("RelayBackend requires manual JSON paste or external relay response")


class MockBackend:
    provider_name = "mock"

    def __init__(self, responses: list[str | dict[str, Any]] | Callable[[str, str], str | dict[str, Any]], model_name: str = "mock-v04") -> None:
        self._responses, self._idx, self.model_name = responses, 0, model_name
        self.calls: list[dict[str, str]] = []

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        self.calls.append({"system_prompt": system_prompt, "user_prompt": user_prompt})
        if callable(self._responses):
            out = self._responses(system_prompt, user_prompt)
        else:
            if self._idx >= len(self._responses):
                raise RuntimeError("MockBackend exhausted all configured responses")
            out = self._responses[self._idx]
            self._idx += 1
        return out if isinstance(out, str) else json.dumps(out, ensure_ascii=False)


def _is_local_url(url: str) -> bool:
    return (urllib.parse.urlparse(url).hostname or "").lower() in ("localhost", "127.0.0.1", "::1")


def auto_select_backend(provider: str = "auto", model: str | None = None) -> LLMBackend:
    p = (provider or "auto").strip().lower()
    if p == "gemini": return GeminiBackend(model=model)
    if p == "openai": return OpenAICompatibleBackend(model=model)
    if p == "cli": return CliAgentBackend(cli_name=os.environ.get("ARCHFORGE_CLI") or None, model=model)
    if p in ("relay", "mcp"): return RelayBackend()
    if p != "auto": raise ValueError(f"Unsupported Studio provider '{provider}' (use auto|gemini|openai|cli|relay)")
    if os.environ.get("GEMINI_API_KEY", "").strip(): return GeminiBackend(model=model)
    oai_url = os.environ.get("OPENAI_BASE_URL", "").strip()
    if os.environ.get("OPENAI_API_KEY", "").strip() or (oai_url and _is_local_url(oai_url)):
        return OpenAICompatibleBackend(model=model)
    env_cli = os.environ.get("ARCHFORGE_CLI", "").strip()
    if env_cli:
        return CliAgentBackend(cli_name=env_cli, model=model)
    if detect_installed_clis():
        return CliAgentBackend(model=model)
    return RelayBackend()


def extract_json_payload(text: str) -> dict[str, Any]:
    s = text.strip()
    m = re.search(r"```(?:json)?\s*\r?\n(.*?)\r?\n```", s, flags=re.DOTALL | re.IGNORECASE)
    if m:
        s = m.group(1).strip()
    try:
        parsed = json.loads(s)
    except json.JSONDecodeError:
        start, end = s.find("{"), s.rfind("}")
        if start == -1 or end <= start:
            raise ValueError("LLM response did not contain a valid JSON object")
        parsed = json.loads(s[start : end + 1])
    if not isinstance(parsed, dict):
        raise ValueError("Expected top-level JSON object (PatchSpec or DesignGene)")
    return parsed


def _elem_summary(el: CompiledElement) -> dict[str, Any]:
    return {"id": el.id, "source_id": el.source_id, "kind": el.kind, "category": el.category, "level": el.level, "material": el.material, "bbox": el.bbox}


def _bbox_gap(a: dict[str, list[float]], b: dict[str, list[float]]) -> float:
    return max(max(0.0, a["min"][i] - b["max"][i], b["min"][i] - a["max"][i]) for i in range(3))


def pack_selection_context(project_dir: Path, selected_ids: list[str] | None = None) -> dict[str, Any]:
    """Pack Selection Grounding context: selected source JSON, clicked instance Z-up bboxes, and neighbors."""
    raw = load_raw_gene(project_dir)
    raw_elements = raw.get("elements") or []
    is_empty = len(raw_elements) == 0
    compiled = compile_gene(parse_design_gene(raw), base_dir=gene_path(project_dir).parent) if not is_empty else None
    raw_by_id = {str(e.get("id")): e for e in raw_elements if isinstance(e, dict) and e.get("id")}

    sel_instances, sel_source_ids, sel_bboxes, sel_levels = [], [], [], set()
    if compiled is not None:
        for tok in [s for s in (selected_ids or []) if isinstance(s, str) and s.strip()]:
            matched = [e for e in compiled.elements if e.id == tok] or [e for e in compiled.elements if e.source_id == tok]
            for el in matched:
                sel_instances.append(_elem_summary(el))
                sel_bboxes.append(el.bbox)
                sel_levels.add(el.level)
                if el.source_id not in sel_source_ids:
                    sel_source_ids.append(el.source_id)

    neighbors: list[dict[str, Any]] = []
    if compiled is not None:
        sel_src_set = set(sel_source_ids)
        for el in compiled.elements:
            if el.source_id in sel_src_set:
                continue
            if not sel_bboxes or el.level in sel_levels or any(_bbox_gap(el.bbox, sb) <= 1.5 for sb in sel_bboxes):
                neighbors.append(_elem_summary(el))
            if len(neighbors) >= 24:
                break

    ctx: dict[str, Any] = {
        "mode": "create_from_scratch" if is_empty else "patch_existing",
        "project": {"name": raw.get("name", "Untitled"), "description": raw.get("description", ""), "params": raw.get("params", {}), "levels": raw.get("levels", []), "element_count": len(raw_elements)},
        "selected_instances": sel_instances,
        "selected_source_elements": [raw_by_id[sid] for sid in sel_source_ids if sid in raw_by_id],
        "neighbor_elements": neighbors,
    }
    if not sel_source_ids and 0 < len(raw_elements) <= 10:
        ctx["all_elements_raw"] = raw_elements
    return ctx


def _format_failed_candidate(payload: dict[str, Any], repair_feedback: str, max_chars: int = 12000) -> str:
    """Serialize previous failed JSON compactly, focusing on offending elements if over budget."""
    compact = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    if len(compact) <= max_chars:
        return compact
    elems = payload.get("elements") if isinstance(payload.get("elements"), list) else payload.get("upsert_elements")
    if isinstance(elems, list):
        offending = [e for e in elems if isinstance(e, dict) and e.get("id") and str(e["id"]) in repair_feedback]
        summary = [
            {"id": e.get("id"), "kind": e.get("kind"), "category": e.get("category"), "level": e.get("level")}
            for e in elems if isinstance(e, dict)
        ]
        focused = {
            "note": "Previous candidate truncated to budget; full JSON of offending elements shown below.",
            "offending_elements_full": offending[:8],
            "all_candidate_element_ids": summary,
        }
        return json.dumps(focused, ensure_ascii=False, separators=(",", ":"))[:max_chars]
    return compact[:max_chars]


def build_edit_prompts(
    context: dict[str, Any],
    instruction: str,
    repair_feedback: str | None = None,
    previous_candidate: dict[str, Any] | None = None,
) -> tuple[str, str]:
    ctx_json = (
        json.dumps(context, ensure_ascii=False, separators=(",", ":"))
        if previous_candidate is not None
        else json.dumps(context, ensure_ascii=False, indent=2)
    )
    parts = [f"## User Request\n{instruction.strip()}", "## Anchored Spatial Context (Z-up meters)\n" + ctx_json]
    if previous_candidate is not None and repair_feedback:
        parts.append(
            "## Your Previous Candidate JSON (Fix the exact failing elements below and return the complete corrected JSON)\n"
            + _format_failed_candidate(previous_candidate, repair_feedback)
        )
    if repair_feedback:
        parts.append("## Deterministic B-Rep Physics Verification FAILED — Fix These Exact Issues\n" + repair_feedback + "\nReturn ONLY the corrected JSON.")
    return STUDIO_SYSTEM_PROMPT, "\n\n".join(parts)


def evaluate_physics_gate(before_model: CompiledModel | None, after_model: CompiledModel, touched_source_ids: set[str] | None = None) -> dict[str, Any]:
    """Tiered incremental B-Rep physical court for Studio Mode."""
    hard_failures = [f"Element '{e.get('id')}' {e.get('error_type')} (line {e.get('line')}): {e.get('message')}" for e in after_model.errors]
    soft_warnings: list[str] = []
    if not after_model.elements:
        hard_failures.append("Compiled model contains 0 solid elements.")

    after_q = run_spatial_queries(after_model, collisions_only=True) if after_model.elements else {"collisions": [], "total_overlap_volume_m3": 0.0, "stair_clearances": []}
    before_total = float(run_spatial_queries(before_model, collisions_only=True).get("total_overlap_volume_m3", 0.0)) if (before_model and before_model.elements) else 0.0

    for st in after_q.get("stair_clearances", []):
        if not st.get("passes_threshold", True):
            hard_failures.append(f"Stair '{st.get('stair_id')}' headroom {st.get('min_clearance_m')} m < {STAIR_CLEARANCE_MIN_M} m (blocked by '{st.get('overhead_id')}' at {st.get('worst_point')})")

    cols = after_q.get("collisions", [])
    after_total = float(after_q.get("total_overlap_volume_m3", 0.0))
    delta_total = max(0.0, after_total - before_total)
    touched = set(touched_source_ids or set())
    relevant = [c for c in cols if not touched or c.get("source_a") in touched or c.get("source_b") in touched]
    worst_touched = max((float(c.get("overlap_volume_m3", 0.0)) for c in relevant), default=0.0)

    if delta_total > DELTA_OVERLAP_HARD_LIMIT or worst_touched > TOUCHED_PAIR_HARD_LIMIT or after_total > TOTAL_OVERLAP_HARD_LIMIT:
        lines = [f"Collision gate failed (total={after_total:.4f} m³, delta=+{delta_total:.4f} m³, worst_touched={worst_touched:.4f} m³):"]
        for c in (relevant or cols)[:6]:
            lines.append(f"  - {c['id_a']} <-> {c['id_b']}: {c['overlap_volume_m3']:.4f} m³ at Z-up {c['overlap_center']} size {c['overlap_size']}")
        hard_failures.append("\n".join(lines))
    elif after_total > 0.0:
        soft_warnings.append(f"Minor seam overlap ({after_total:.4f} m³) within Studio tolerance.")

    return {
        "passed": not hard_failures, "hard_failures": hard_failures, "soft_warnings": soft_warnings,
        "collision_count": len(cols), "total_overlap_volume_m3": round(after_total, 6),
        "delta_overlap_volume_m3": round(delta_total, 6), "collisions": cols[:12], "stair_clearances": after_q.get("stair_clearances", []),
    }


def build_mcp_config(project_dir: Path) -> dict[str, Any]:
    """Build ready-to-paste MCP server config for Claude Code / Cursor / Antigravity."""
    return {
        "mcpServers": {
            "archforge": {
                "command": sys.executable,
                "args": ["-m", "archforge.cli", "mcp", "--dir", str(Path(project_dir).resolve())],
            }
        }
    }


def _is_full_gene_payload(payload: dict[str, Any]) -> bool:
    patch_keys = {"upsert_elements", "remove_elements", "set_params", "upsert_levels", "remove_levels", "set_meta"}
    return isinstance(payload.get("elements"), list) and not (patch_keys & set(payload.keys()))


class StudioController:
    """Stateful orchestrator for Studio Mode selection sync, LLM self-repair loop, and atomic Undo."""

    def __init__(self, project_dir: Path, backend: LLMBackend | None = None, max_repairs: int = 2, relay_dir: Path | None = None) -> None:
        self.project_dir = Path(project_dir).resolve()
        if not gene_path(self.project_dir).exists():
            init_project(name=self.project_dir.name or "Studio Project", project_dir=self.project_dir)
        self.backend: LLMBackend = backend if backend is not None else auto_select_backend()
        self.max_repairs = max(0, int(max_repairs))
        self.relay_dir = Path(relay_dir).resolve() if relay_dir is not None else None
        self._lock = threading.Lock()
        self._state: dict[str, Any] = {"busy": False, "stage": "idle", "message": "Ready", "attempt": 0}
        self._selection: dict[str, Any] = self._load_selection_file()

    def _selection_file(self) -> Path: return self.project_dir / SELECTION_REL_PATH
    def _inbox_file(self) -> Path: return self.project_dir / INBOX_REL_PATH

    def _load_selection_file(self) -> dict[str, Any]:
        p = self._selection_file()
        try:
            data = json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
            if isinstance(data, dict) and isinstance(data.get("selected_ids"), list):
                return data
        except Exception:
            pass
        return {"selected_ids": [], "updated_at": 0.0, "details": []}

    def _load_inbox_file(self) -> dict[str, Any] | None:
        p = self._inbox_file()
        try:
            data = json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
            if isinstance(data, dict) and data.get("status") == "pending" and data.get("instruction"):
                return data
        except Exception:
            pass
        return None

    def _resolve_inbox_locked(self, status: str = "resolved") -> None:
        p = self._inbox_file()
        if not p.exists():
            return
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("status") == "pending":
                data["status"] = status
                data["resolved_at"] = round(time.time(), 3)
                _atomic_write_json(p, data)
        except Exception:
            pass

    def set_selection(self, selected_ids: list[str]) -> dict[str, Any]:
        clean = list(dict.fromkeys(str(s).strip() for s in selected_ids if str(s).strip()))
        ctx = pack_selection_context(self.project_dir, clean) if clean else {"selected_instances": []}
        rec = {"selected_ids": clean, "updated_at": round(time.time(), 3), "details": ctx["selected_instances"]}
        with self._lock:
            self._selection = rec
            _atomic_write_json(self._selection_file(), rec)
        return dict(rec)

    def get_selection(self) -> dict[str, Any]:
        self._selection = self._load_selection_file()
        return dict(self._selection)

    def configure_backend(
        self,
        provider: str,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        cli_name: str | None = None,
    ) -> dict[str, Any]:
        """Switch LLM backend strictly in-memory (API keys are never persisted to disk)."""
        p = (provider or "").strip().lower()
        key = (api_key or "").strip() or None
        url = (base_url or "").strip() or None
        mdl = (model or "").strip() or None
        cli_n = (cli_name or "").strip() or None
        if p == "gemini":
            new_backend: LLMBackend = GeminiBackend(api_key=key, model=mdl)
        elif p == "openai":
            new_backend = OpenAICompatibleBackend(api_key=key or "", base_url=url, model=mdl)
        elif p == "cli":
            new_backend = CliAgentBackend(cli_name=cli_n, model=mdl)
        elif p in ("mcp", "relay"):
            new_backend = RelayBackend()
        else:
            raise ValueError(f"Unsupported provider '{provider}' (use cli|gemini|openai|mcp)")
        with self._lock:
            self.backend = new_backend
            label = "MCP Companion Mode" if isinstance(new_backend, RelayBackend) else f"Connected to {new_backend.provider_name} ({new_backend.model_name})"
            self._state = {"busy": False, "stage": "idle", "message": label, "attempt": 0}
        return self.status()

    def queue_pending_edit(self, instruction: str, selected_ids: list[str] | None = None) -> dict[str, Any]:
        """Queue an edit intent + 3D selection in .archforge/studio_inbox.json for MCP Agents."""
        text = instruction.strip()
        if not text:
            raise ValueError("instruction is required")
        if selected_ids is not None:
            self.set_selection(selected_ids)
        active_sel = self.get_selection()["selected_ids"]
        rec = {
            "id": f"req_{int(time.time() * 1000)}",
            "status": "pending",
            "instruction": text,
            "selected_ids": active_sel,
            "created_at": round(time.time(), 3),
        }
        with self._lock:
            _atomic_write_json(self._inbox_file(), rec)
            self._state = {"busy": False, "stage": "queued", "message": "Queued for MCP Agent", "attempt": 0}
        return {"status": "queued", "pending_edit": rec, "selection": self.get_selection()}

    def get_pending_edit(self, include_context: bool = True) -> dict[str, Any]:
        """Read pending browser edit intent (with optional packed spatial context & schema guide)."""
        rec = self._load_inbox_file()
        if rec is None:
            return {"has_pending": False, "pending_edit": None}
        out: dict[str, Any] = {"has_pending": True, "pending_edit": rec}
        if include_context:
            out["context"] = pack_selection_context(self.project_dir, rec.get("selected_ids") or [])
            out["schema_guide"] = SCHEMA_CHEATSHEET
        return out

    def clear_pending_edit(self, status: str = "cleared") -> dict[str, Any]:
        with self._lock:
            self._resolve_inbox_locked(status=status)
            if self._state.get("stage") == "queued":
                self._state = {"busy": False, "stage": "idle", "message": "Ready", "attempt": 0}
        return {"status": status, "has_pending": False}

    def status(self) -> dict[str, Any]:
        hdir = history_dir(self.project_dir)
        depth = len(list(hdir.glob("snapshot_*.json"))) if hdir.exists() else 0
        pending = self._load_inbox_file()
        state = dict(self._state)
        if state.get("stage") == "queued" and pending is None:
            state = {"busy": False, "stage": "idle", "message": "Applied by MCP Agent", "attempt": 0}
            self._state = state
        return {
            "status": "ok",
            "project_dir": str(self.project_dir),
            "provider": self.backend.provider_name,
            "model": self.backend.model_name,
            "cli_name": getattr(self.backend, "cli_name", None),
            "available_clis": detect_installed_clis(),
            "base_url": getattr(self.backend, "base_url", None),
            "direct_connected": not isinstance(self.backend, RelayBackend),
            "relay_mode": isinstance(self.backend, RelayBackend),
            "max_repairs": self.max_repairs,
            "history_depth": depth,
            "selection": self.get_selection(),
            "pending_edit": pending,
            "mcp_config": build_mcp_config(self.project_dir),
            **state,
        }

    def _evaluate_candidate(self, payload: dict[str, Any], before_raw: dict[str, Any], before_model: CompiledModel | None) -> tuple[dict[str, Any], CompiledModel, dict[str, Any], dict[str, Any]]:
        if _is_full_gene_payload(payload):
            candidate_raw = copy.deepcopy(payload)
            candidate_raw.setdefault("name", before_raw.get("name", "Studio Project"))
            candidate_raw.setdefault("units", "m")
            changes, touched = {"full_replace": True, "element_count": len(candidate_raw.get("elements", []))}, None
        else:
            candidate_raw, changes = _apply_patch_to_raw(before_raw, PatchSpec.model_validate(payload))
            touched_ids = set(changes["elements_added"]) | set(changes["elements_updated"])
            touched = touched_ids if (touched_ids and not changes["params_changed"] and not changes["levels_updated"]) else None
        candidate_model = compile_gene(parse_design_gene(candidate_raw), base_dir=gene_path(self.project_dir).parent)
        return candidate_raw, candidate_model, evaluate_physics_gate(before_model, candidate_model, touched_source_ids=touched), changes

    def edit(self, instruction: str, selected_ids: list[str] | None = None, manual_json: str | dict[str, Any] | None = None, status_cb: Callable[[dict[str, Any]], None] | None = None) -> dict[str, Any]:
        if selected_ids is not None:
            self.set_selection(selected_ids)
        active_sel = self.get_selection()["selected_ids"]

        def emit(stage: str, message: str, attempt: int = 0) -> None:
            self._state = {"busy": stage not in ("idle", "applied", "failed", "relay_prompt"), "stage": stage, "message": message, "attempt": attempt}
            if status_cb is not None:
                status_cb({"stage": stage, "message": message, "attempt": attempt, "max_repairs": self.max_repairs})

        with self._lock:
            before_raw = load_raw_gene(self.project_dir)
            before_gene = parse_design_gene(before_raw)
            before_model = compile_gene(before_gene, base_dir=gene_path(self.project_dir).parent) if before_gene.elements else None
            ctx = pack_selection_context(self.project_dir, active_sel)

            if manual_json is None and isinstance(self.backend, RelayBackend):
                sys_p, usr_p = build_edit_prompts(ctx, instruction)
                combined = f"{sys_p}\n\n---\n\n{usr_p}\n"
                relay_file = None
                if self.relay_dir is not None:
                    self.relay_dir.mkdir(parents=True, exist_ok=True)
                    rf = self.relay_dir / "studio_prompt.md"
                    rf.write_text(combined, encoding="utf-8")
                    relay_file = str(rf)
                emit("relay_prompt", "Prompt ready for external AI relay")
                return {"status": "relay_prompt", "prompt": combined, "system_prompt": sys_p, "user_prompt": usr_p, "relay_file": relay_file, "selected_ids": active_sel}

            repair_feedback: str | None = None
            last_payload: dict[str, Any] | None = None
            max_rounds = 1 if manual_json is not None else (1 + self.max_repairs)
            last_failures: list[str] = []

            for attempt in range(max_rounds):
                try:
                    if manual_json is not None:
                        emit("verifying", "Verifying B-Rep physics...", attempt)
                        payload = manual_json if isinstance(manual_json, dict) else extract_json_payload(manual_json)
                    else:
                        emit("generating" if attempt == 0 else "repairing", f"Generating via {self.backend.provider_name}..." if attempt == 0 else f"Auto-repairing physics ({attempt}/{self.max_repairs})...", attempt)
                        sys_p, usr_p = build_edit_prompts(ctx, instruction, repair_feedback=repair_feedback, previous_candidate=last_payload)
                        raw_text = self.backend.generate(sys_p, usr_p)
                        emit("verifying", "Verifying B-Rep physics...", attempt)
                        payload = extract_json_payload(raw_text)
                    last_payload = payload
                    candidate_raw, candidate_model, gate, changes = self._evaluate_candidate(payload, before_raw, before_model)
                except BackendFatalError as exc:
                    msg = str(exc)
                    emit("failed", msg, attempt + 1)
                    return {"status": "failed", "committed": False, "attempts": attempt + 1, "error": msg, "failures": [msg]}
                except Exception as exc:
                    last_failures = [f"{type(exc).__name__}: {exc}"]
                    repair_feedback = "\n".join(last_failures)
                    continue

                if gate["passed"]:
                    snap = _push_snapshot(self.project_dir, before_raw)
                    _atomic_write_json(gene_path(self.project_dir), candidate_raw)
                    self._resolve_inbox_locked(status="resolved")
                    emit("applied", f"Applied cleanly (repairs: {attempt})", attempt)
                    return {
                        "status": "applied", "committed": True, "attempts": attempt + 1, "repairs_used": attempt,
                        "snapshot": snap.name, "changes": changes, "physics": gate, "warnings": gate["soft_warnings"], "metrics": candidate_model.metrics,
                    }
                last_failures = gate["hard_failures"]
                repair_feedback = "\n".join(last_failures)

            emit("failed", "Physical verification failed; previous model preserved.", max_rounds)
            res: dict[str, Any] = {"status": "needs_repair" if manual_json is not None else "failed", "committed": False, "attempts": max_rounds, "error": "; ".join(last_failures) or "Failed to generate a physically valid update.", "failures": last_failures}
            if manual_json is not None:
                sys_p, usr_p = build_edit_prompts(ctx, instruction, repair_feedback=repair_feedback, previous_candidate=last_payload)
                res["repair_prompt"] = f"{sys_p}\n\n---\n\n{usr_p}\n"
            return res

    def clear_model(self) -> dict[str, Any]:
        """Clear all elements to an empty canvas after saving an atomic Undo snapshot."""
        with self._lock:
            before_raw = load_raw_gene(self.project_dir)
            if not (before_raw.get("elements") or []):
                return {"status": "noop", "message": "Canvas is already empty"}
            snap = _push_snapshot(self.project_dir, before_raw)
            empty_raw = {
                "name": self.project_dir.name or "Untitled Studio",
                "description": "Empty architectural canvas",
                "units": "m",
                "params": {},
                "levels": [{"id": "L1", "name": "Ground Floor", "elevation": 0.0, "floor_to_floor": 4.0}],
                "elements": [],
            }
            _atomic_write_json(gene_path(self.project_dir), empty_raw)
            self._selection = {"selected_ids": [], "updated_at": round(time.time(), 3), "details": []}
            _atomic_write_json(self._selection_file(), self._selection)
            self._resolve_inbox_locked(status="cleared")
            self._state = {"busy": False, "stage": "idle", "message": "Canvas cleared (Undo to restore)", "attempt": 0}
            return {"status": "cleared", "snapshot": snap.name}

    def export_bytes(self, fmt: str) -> tuple[bytes, str, str]:
        """Export current compiled model to offline pure HTML, lossless STEP B-Rep, or GLB."""
        kind = (fmt or "html").strip().lower()
        if kind not in ("html", "step", "glb"):
            raise ValueError(f"Unsupported export format '{fmt}' (use html|step|glb)")
        raw = load_raw_gene(self.project_dir)
        gene = parse_design_gene(raw)
        if not gene.elements:
            raise ValueError("Canvas is empty — generate a model before exporting")
        model = compile_gene(gene, base_dir=gene_path(self.project_dir).parent)
        if not model.elements:
            raise ValueError("Model compiled to 0 solid elements")
        slug = re.sub(r"[^A-Za-z0-9_-]+", "_", (gene.name or "archforge_model").strip()).strip("_") or "archforge_model"
        if kind == "html":
            from .sandbox_3d import build_sandbox_html

            html, _ = build_sandbox_html(model)
            return html.encode("utf-8"), "text/html; charset=utf-8", f"{slug}.html"
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            out_path = Path(td) / f"{slug}.{kind}"
            if kind == "glb":
                from .export_glb import export_glb

                export_glb(model=model, out_path=out_path)
                return out_path.read_bytes(), "model/gltf-binary", f"{slug}.glb"
            import build123d as bd

            shapes = [e.shape for e in model.elements if e.visible]
            comp = bd.Compound(children=shapes) if len(shapes) > 1 else shapes[0]
            bd.export_step(comp, str(out_path))
            return out_path.read_bytes(), "application/step", f"{slug}.step"

    def undo(self) -> dict[str, Any]:
        with self._lock:
            res = undo_last(self.project_dir)
            self._state = {"busy": False, "stage": "idle", "message": f"Undo: {res.get('status')}", "attempt": 0}
            return res
