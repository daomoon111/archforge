"""archforge v0.4 Studio Mode: Selection Grounding, Silent B-Rep Self-Repair, and Pluggable LLM Backends."""

from __future__ import annotations

import copy, json, os, re, threading, time, urllib.error, urllib.parse, urllib.request
from pathlib import Path
from typing import Any, Callable, Protocol

from .compiler import CompiledElement, CompiledModel, compile_gene
from .schema import PatchSpec, parse_design_gene
from .spatial_query import run_spatial_queries
from .state import _apply_patch_to_raw, _atomic_write_json, _push_snapshot, gene_path, history_dir, init_project, load_raw_gene, undo_last

SELECTION_REL_PATH = ".archforge/studio_selection.json"
DELTA_OVERLAP_HARD_LIMIT = 0.02
TOUCHED_PAIR_HARD_LIMIT = 0.05
TOTAL_OVERLAP_HARD_LIMIT = 0.12
STAIR_CLEARANCE_MIN_M = 2.2

STUDIO_SYSTEM_PROMPT = """You are the AI architectural geometry engine inside archforge Studio (Z-up meters, units="m").
Return ONLY a single valid JSON object (no prose outside JSON).
- EMPTY project (0 elements) -> return full DesignGene JSON:
  {"name":"...","description":"...","units":"m","params":{},"levels":[{"id":"L1","name":"Ground","elevation":0.0,"floor_to_floor":4.0}],"elements":[...]}
- EXISTING project -> return minimal PatchSpec JSON:
  {"description":"...","set_meta":{},"set_params":{},"upsert_levels":[],"remove_levels":[],"upsert_elements":[],"remove_elements":[]}
Categories: slab|wall|column|arcade|stair|roof|skylight|curtain_wall|railing|monument|mass|figure|site.
Materials: warm_stone|travertine|dark_wood|oak_wood|concrete|plaster|dark_steel|bronze|glass|marble|figure_accent|site_contour|water.
Kinds: extrude, loft, sweep, floor_slicer, ribbed_skylight, arcade, pointed_arcade, ribbed_vault, stair, helical_stair, cantilever_stair, balustrade, light_screen, terraced_mass, skybridge, site_base, scale_figure, custom_b123d (optional universal `repeat`: linear/grid/polar).
Escape hatch (`custom_b123d`): define `def build(params, bd): ...` returning a valid closed Solid/Compound (only `import math` allowed; no os/open/dunders).
Non-planar closed spline tip (Roger Maitland / gumyr): when lofting non-planar closed spline Wires (e.g. offset hyperbolic shells), do NOT call `Solid.loft(wires, ruled=False)` directly (open ends / invalid solid); build curved faces first via `bd.Face.make_surface(wire)` then `bd.loft([faces[0], faces[-1]])`.
Physics rules: positive volume, valid B-Rep topology, cut `voids` to avoid collisions, stair headroom >= 2.2m; upsert full element JSON with the same `id`."""


class LLMBackend(Protocol):
    provider_name: str
    model_name: str
    def generate(self, system_prompt: str, user_prompt: str) -> str: ...


def _post_json(url: str, body: dict[str, Any], headers: dict[str, str], timeout_sec: float, label: str) -> dict[str, Any]:
    req = urllib.request.Request(url, data=json.dumps(body, ensure_ascii=False).encode("utf-8"), headers={"Content-Type": "application/json", **headers}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"{label} HTTP {exc.code}: {exc.read().decode('utf-8', errors='replace')[:400]}") from exc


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
    if p == "relay": return RelayBackend()
    if p != "auto": raise ValueError(f"Unsupported Studio provider '{provider}' (use auto|gemini|openai|relay)")
    if os.environ.get("GEMINI_API_KEY", "").strip(): return GeminiBackend(model=model)
    oai_url = os.environ.get("OPENAI_BASE_URL", "").strip()
    if os.environ.get("OPENAI_API_KEY", "").strip() or (oai_url and _is_local_url(oai_url)):
        return OpenAICompatibleBackend(model=model)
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


def build_edit_prompts(context: dict[str, Any], instruction: str, repair_feedback: str | None = None) -> tuple[str, str]:
    parts = [f"## User Request\n{instruction.strip()}", "## Anchored Spatial Context (Z-up meters)\n" + json.dumps(context, ensure_ascii=False, indent=2)]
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

    def _load_selection_file(self) -> dict[str, Any]:
        p = self._selection_file()
        try:
            data = json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
            if isinstance(data, dict) and isinstance(data.get("selected_ids"), list):
                return data
        except Exception:
            pass
        return {"selected_ids": [], "updated_at": 0.0, "details": []}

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

    def status(self) -> dict[str, Any]:
        hdir = history_dir(self.project_dir)
        depth = len(list(hdir.glob("snapshot_*.json"))) if hdir.exists() else 0
        return {"status": "ok", "project_dir": str(self.project_dir), "provider": self.backend.provider_name, "model": self.backend.model_name, "relay_mode": isinstance(self.backend, RelayBackend), "max_repairs": self.max_repairs, "history_depth": depth, "selection": self.get_selection(), **self._state}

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
            max_rounds = 1 if manual_json is not None else (1 + self.max_repairs)
            last_failures: list[str] = []

            for attempt in range(max_rounds):
                try:
                    if manual_json is not None:
                        emit("verifying", "Verifying B-Rep physics...", attempt)
                        payload = manual_json if isinstance(manual_json, dict) else extract_json_payload(manual_json)
                    else:
                        emit("generating" if attempt == 0 else "repairing", f"Generating via {self.backend.provider_name}..." if attempt == 0 else f"Auto-repairing physics ({attempt}/{self.max_repairs})...", attempt)
                        sys_p, usr_p = build_edit_prompts(ctx, instruction, repair_feedback=repair_feedback)
                        raw_text = self.backend.generate(sys_p, usr_p)
                        emit("verifying", "Verifying B-Rep physics...", attempt)
                        payload = extract_json_payload(raw_text)
                    candidate_raw, candidate_model, gate, changes = self._evaluate_candidate(payload, before_raw, before_model)
                except Exception as exc:
                    last_failures = [f"{type(exc).__name__}: {exc}"]
                    repair_feedback = "\n".join(last_failures)
                    continue

                if gate["passed"]:
                    snap = _push_snapshot(self.project_dir, before_raw)
                    _atomic_write_json(gene_path(self.project_dir), candidate_raw)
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
                sys_p, usr_p = build_edit_prompts(ctx, instruction, repair_feedback=repair_feedback)
                res["repair_prompt"] = f"{sys_p}\n\n---\n\n{usr_p}\n"
            return res

    def undo(self) -> dict[str, Any]:
        with self._lock:
            res = undo_last(self.project_dir)
            self._state = {"busy": False, "stage": "idle", "message": f"Undo: {res.get('status')}", "attempt": 0}
            return res
