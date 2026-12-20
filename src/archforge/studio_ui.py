"""archforge v0.4 Studio Mode lightweight 3D viewport UI/JS injection snippet."""

from __future__ import annotations

_STUDIO_UI_SNIPPET = r"""<style>
#studio-dock{position:fixed;left:50%;bottom:54px;transform:translateX(-50%);z-index:45;width:min(760px,calc(100vw - 24px));background:var(--panel,rgba(18,20,24,.92));border:1px solid var(--border,rgba(255,255,255,.14));border-radius:12px;padding:8px 10px;color:var(--text,#f3f4f6);font:12px/1.4 system-ui,-apple-system,sans-serif;box-shadow:0 10px 28px rgba(0,0,0,.45);backdrop-filter:blur(10px);box-sizing:border-box}
#studio-pills{display:flex;flex-wrap:wrap;align-items:center;gap:5px;margin-bottom:6px;min-height:22px;max-height:66px;overflow-y:auto} .st-hint{color:var(--muted,#9ca3af);font-size:11px}
.st-pill{display:inline-flex;align-items:center;gap:5px;padding:2px 7px;border-radius:999px;background:var(--accent-soft,rgba(224,159,82,.16));border:1px solid var(--accent,#e09f52);color:var(--text,#f3f4f6);font-size:11px;max-width:100%} .st-pill b{color:var(--accent,#e09f52);font-weight:600} .st-pill button{background:none;border:none;color:var(--muted,#9ca3af);cursor:pointer;padding:0 2px;font-size:13px;line-height:1} .st-pill button:hover{color:var(--err,#f87171)}
.st-row{display:flex;gap:6px;align-items:center} #studio-input{flex:1;min-width:0;background:var(--bg,#0f1115);color:var(--text,#f3f4f6);border:1px solid var(--border,rgba(255,255,255,.16));border-radius:8px;padding:7px 10px;font-size:12px;outline:none} #studio-input:focus{border-color:var(--accent,#e09f52)}
.st-btn{background:var(--bg,#161920);color:var(--text,#f3f4f6);border:1px solid var(--border,rgba(255,255,255,.18));border-radius:8px;padding:7px 11px;font-size:12px;cursor:pointer;white-space:nowrap} .st-btn.pri{background:var(--accent,#e09f52);color:#111;border-color:var(--accent,#e09f52);font-weight:600} .st-btn:disabled{opacity:.48;cursor:not-allowed}
#studio-status{margin-top:5px;font-size:11px;color:var(--muted,#9ca3af);display:flex;justify-content:space-between;gap:8px;align-items:center} #studio-status.ok{color:var(--ok,#34d399)} #studio-status.err{color:var(--err,#f87171)} #studio-status.busy{color:var(--accent,#e09f52)}
#studio-relay{display:none;margin-top:7px;padding-top:7px;border-top:1px solid var(--border,rgba(255,255,255,.12))} #studio-relay.open{display:block} #studio-relay-bar{display:flex;justify-content:space-between;align-items:center;gap:6px;margin-bottom:5px;font-size:11px;color:var(--muted,#9ca3af)}
#studio-relay-json{width:100%;box-sizing:border-box;min-height:64px;max-height:140px;resize:vertical;background:var(--bg,#0f1115);color:var(--text,#f3f4f6);border:1px solid var(--border,rgba(255,255,255,.16));border-radius:7px;padding:6px 8px;font:11px/1.35 ui-monospace,Consolas,monospace} #studio-relay-err{margin-top:4px;font-size:11px;color:var(--err,#f87171);white-space:pre-wrap;display:none}
</style>
<div id="studio-dock" class="studio-ui">
  <div id="studio-pills"><span class="st-hint">Global / Empty-Project Mode · Click 3D part (Shift multi-select)</span></div>
  <div class="st-row"><input id="studio-input" type="text" placeholder="Describe architectural change... (Enter to send)" autocomplete="off" /><button id="studio-send" class="st-btn pri" type="button">Send</button><button id="studio-undo" class="st-btn" type="button">Undo</button></div>
  <div id="studio-status"><span id="studio-status-txt">Ready</span><span id="studio-provider"></span></div>
  <div id="studio-relay">
    <div id="studio-relay-bar"><span>Relay Mode · Copy prompt to external AI, then paste JSON below</span><span class="st-row"><button id="studio-copy-prompt" class="st-btn" type="button">Copy Prompt</button><button id="studio-relay-apply" class="st-btn pri" type="button">Apply JSON</button></span></div>
    <textarea id="studio-relay-json" placeholder="Paste DesignGene or PatchSpec JSON returned by external AI..."></textarea>
    <div id="studio-relay-err"></div>
  </div>
</div>
<script>
(function(){
  const $ = (id) => document.getElementById(id);
  const pillsEl = $("studio-pills"), inputEl = $("studio-input"), sendBtn = $("studio-send"), undoBtn = $("studio-undo");
  const statusEl = $("studio-status"), statusTxt = $("studio-status-txt"), provEl = $("studio-provider");
  const relayEl = $("studio-relay"), relayJsonEl = $("studio-relay-json"), relayErrEl = $("studio-relay-err");
  const copyPromptBtn = $("studio-copy-prompt"), applyJsonBtn = $("studio-relay-apply");
  let selectedIds = [], boxHelpers = [], busy = false, relayMode = false, currentPrompt = "", lastInstruction = "";
  const fmtZ = (v) => Number.isFinite(v) ? String(Math.round(v * 100) / 100) : "?";
  const toast = (msg, kind) => { if (typeof showToast === "function") showToast(msg, kind === "err" ? "error" : (kind || "ok"), false); };
  const findRec = (id) => (typeof meshRecords !== "undefined" && Array.isArray(meshRecords)) ? meshRecords.find((r) => r && r.data && r.data.id === id) || null : null;
  const setStatus = (msg, cls) => { statusTxt.textContent = msg || "Ready"; statusEl.className = cls || ""; };
  const setBusy = (flag) => { busy = !!flag; sendBtn.disabled = undoBtn.disabled = applyJsonBtn.disabled = busy; };
  const setRelayErr = (text) => { relayErrEl.textContent = text || ""; relayErrEl.style.display = text ? "block" : "none"; };
  function clearHelpers() {
    for (const h of boxHelpers) {
      if (typeof scene !== "undefined" && scene) scene.remove(h);
      if (typeof h.dispose === "function") h.dispose(); else { if (h.geometry) h.geometry.dispose(); if (h.material) h.material.dispose(); }
    }
    boxHelpers = [];
  }
  function refreshHighlights() {
    clearHelpers(); if (typeof THREE === "undefined" || typeof scene === "undefined" || !scene) return;
    for (const id of selectedIds) {
      const rec = findRec(id); if (!rec || !rec.mesh) continue;
      const helper = new THREE.BoxHelper(rec.mesh, 0xe09f52);
      helper.userData = { studioHelper: true }; scene.add(helper); boxHelpers.push(helper);
    }
  }
  function renderPills() {
    pillsEl.textContent = "";
    if (!selectedIds.length) { const sp = document.createElement("span"); sp.className = "st-hint"; sp.textContent = "Global / Empty-Project Mode · Click 3D part (Shift multi-select)"; pillsEl.appendChild(sp); return; }
    for (const id of selectedIds) {
      const rec = findRec(id), d = rec && rec.data ? rec.data : null;
      const pill = document.createElement("span"), lbl = document.createElement("b"), rm = document.createElement("button");
      pill.className = "st-pill"; lbl.textContent = (d && d.source_id && d.source_id !== id) ? `${id} (${d.source_id})` : id; pill.appendChild(lbl);
      if (d) {
        const meta = document.createElement("span"), zTxt = (d.bbox && d.bbox.min && d.bbox.max) ? `, Z ${fmtZ(d.bbox.min[2])}..${fmtZ(d.bbox.max[2])}m` : "";
        meta.textContent = `[${d.category || "part"}${zTxt}]`; pill.appendChild(meta);
      }
      rm.type = "button"; rm.textContent = "×"; rm.title = "Remove from selection";
      rm.onclick = () => updateSelection(selectedIds.filter((x) => x !== id), true);
      pill.appendChild(rm); pillsEl.appendChild(pill);
    }
  }
  async function api(path, body) {
    const opt = body === undefined ? { method: "GET" } : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
    const r = await fetch(path, opt), data = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(data.error || data.message || `HTTP ${r.status}`);
    return data;
  }
  function updateSelection(nextIds, syncServer) {
    selectedIds = Array.from(new Set((nextIds || []).filter(Boolean))); renderPills(); refreshHighlights();
    if (syncServer) api("/api/studio/selection", { selected_ids: selectedIds }).catch((e) => setStatus(`Selection sync failed: ${e.message}`, "err"));
  }
  function formatFailures(res) {
    const parts = []; if (res.error) parts.push(res.error);
    if (Array.isArray(res.failures) && res.failures.length) parts.push(res.failures.map((f) => typeof f === "string" ? f : (f.message || JSON.stringify(f))).join("; "));
    return parts.join(" | ") || "Edit rejected by physics court";
  }
  async function submitEdit(manualJson) {
    if (busy) return;
    const instruction = inputEl.value.trim() || (manualJson ? (lastInstruction || "Apply manual JSON") : "");
    if (!instruction) { toast("Enter an architectural instruction first", "err"); return; }
    lastInstruction = instruction; setBusy(true); setRelayErr(""); setStatus(manualJson ? "Verifying pasted JSON..." : "Generating...", "busy");
    try {
      const res = await api("/api/studio/edit", { instruction, selected_ids: selectedIds, manual_json: manualJson || null });
      if (res.status === "applied") {
        inputEl.value = ""; if (manualJson) relayJsonEl.value = "";
        const wn = Array.isArray(res.warnings) ? res.warnings.length : 0;
        setStatus(`Applied v${res.version ?? ""} (repairs: ${res.repairs_used ?? 0}${wn ? `, warnings: ${wn}` : ""})`, "ok"); toast(`Applied v${res.version ?? ""}`, "ok");
      } else if (res.status === "relay_prompt") {
        relayMode = true; currentPrompt = res.prompt || ""; relayEl.classList.add("open");
        setStatus("Relay prompt ready — copy prompt to external AI & paste JSON", "busy"); toast("Relay prompt ready", "info");
      } else if (res.status === "needs_repair") {
        relayMode = true; if (res.repair_prompt || res.prompt) currentPrompt = res.repair_prompt || res.prompt;
        relayEl.classList.add("open"); const reason = formatFailures(res);
        setRelayErr(reason); setStatus(`Physics rejected: ${reason}`, "err"); toast("Physics court rejected — copy repair prompt", "err");
      } else { const reason = formatFailures(res); setStatus(`Failed: ${reason}`, "err"); toast(reason, "err"); }
    } catch (e) { setStatus(`Error: ${e.message}`, "err"); toast(e.message, "err"); } finally { setBusy(false); }
  }
  window.addEventListener("archforge:pick", (ev) => {
    ev.preventDefault(); if (typeof hidePickCapsule === "function") hidePickCapsule();
    const d = ev.detail || {}, rec = d.rec || null;
    if (!rec || !rec.data || !rec.data.id) { updateSelection([], true); return; }
    const id = rec.data.id;
    updateSelection(d.shiftKey ? (selectedIds.includes(id) ? selectedIds.filter((x) => x !== id) : selectedIds.concat(id)) : [id], true);
  });
  window.addEventListener("archforge:model_update", (ev) => {
    const d = ev.detail || {}, v0 = d.variants && d.variants[0];
    if (d.prevMeshCount === 0 && v0 && v0.meshes && v0.meshes.length > 0 && v0.camera_presets && v0.camera_presets[0] && typeof goToPreset === "function") goToPreset(v0.camera_presets[0]);
    const alive = selectedIds.filter((id) => !!findRec(id)); updateSelection(alive, alive.length !== selectedIds.length);
  });
  if (window.__archforge_sse) {
    window.__archforge_sse.addEventListener("studio_status", (ev) => {
      try {
        const s = JSON.parse(ev.data || "{}"), st = s.stage || "", att = s.attempt ? ` (${s.attempt}/${s.max_repairs || 2})` : "";
        setStatus(s.message || (st === "repairing" ? `Auto-repairing${att}` : st), st === "failed" ? "err" : (st === "applied" ? "ok" : "busy"));
      } catch (_) {}
    });
  }
  sendBtn.onclick = () => submitEdit(null);
  inputEl.addEventListener("keydown", (ev) => { if (ev.key === "Enter" && !ev.isComposing) { ev.preventDefault(); submitEdit(null); } });
  undoBtn.onclick = async () => {
    if (busy) return; setBusy(true);
    try {
      const res = await api("/api/studio/undo", {});
      if (res.status === "undone") { setStatus(`Undone to v${res.version ?? ""} (remaining: ${res.remaining_snapshots ?? 0})`, "ok"); toast("Undone last edit", "ok"); }
      else { setStatus(res.message || "Nothing to undo", ""); toast(res.message || "Nothing to undo", "info"); }
    } catch (e) { setStatus(`Undo error: ${e.message}`, "err"); toast(e.message, "err"); } finally { setBusy(false); }
  };
  copyPromptBtn.onclick = () => {
    if (!currentPrompt) { toast("Submit an instruction first to build a prompt", "info"); return; }
    if (typeof copyTextSafe === "function") copyTextSafe(currentPrompt); else if (navigator.clipboard) navigator.clipboard.writeText(currentPrompt).catch(() => {});
    toast("Prompt copied", "ok");
  };
  applyJsonBtn.onclick = () => { const txt = relayJsonEl.value.trim(); if (!txt) { toast("Paste JSON first", "err"); return; } return submitEdit(txt); };
  api("/api/studio/status").then((st) => {
    relayMode = !!st.relay_mode; provEl.textContent = st.provider ? `${st.provider}${st.model ? " · " + st.model : ""}` : "";
    if (relayMode) relayEl.classList.add("open"); if (st.message) setStatus(st.message, st.stage === "failed" ? "err" : (st.busy ? "busy" : ""));
    if (st.selection && Array.isArray(st.selection.selected_ids) && st.selection.selected_ids.length) updateSelection(st.selection.selected_ids, false);
  }).catch(() => {});
})();
</script>"""


def render_studio_ui_snippet() -> str:
    """Return the self-contained Studio Mode HTML/CSS/JS snippet (<= 150 lines)."""
    return _STUDIO_UI_SNIPPET
