"""archforge v0.4 Studio Mode lightweight 3D viewport UI/JS injection snippet."""

from __future__ import annotations

_STUDIO_UI_SNIPPET = r"""<style>
#studio-dock{position:fixed;left:50%;bottom:54px;transform:translateX(-50%);z-index:45;width:min(780px,calc(100vw - 24px));background:var(--panel,rgba(18,20,24,.94));border:1px solid var(--border,rgba(255,255,255,.14));border-radius:12px;padding:8px 10px;color:var(--text,#f3f4f6);font:12px/1.4 system-ui,-apple-system,sans-serif;box-shadow:0 10px 28px rgba(0,0,0,.45);backdrop-filter:blur(10px);box-sizing:border-box}
.st-top{display:flex;justify-content:space-between;align-items:flex-start;gap:8px;margin-bottom:6px}
#studio-pills{display:flex;flex-wrap:wrap;align-items:center;gap:5px;min-height:22px;max-height:56px;overflow-y:auto;flex:1;min-width:0}
.st-tools{display:flex;gap:5px;flex-shrink:0}
.st-hint{color:var(--muted,#9ca3af);font-size:11px}
.st-pill{display:inline-flex;align-items:center;gap:5px;padding:2px 7px;border-radius:999px;background:var(--accent-soft,rgba(224,159,82,.16));border:1px solid var(--accent,#e09f52);color:var(--text,#f3f4f6);font-size:11px;max-width:100%}
.st-pill b{color:var(--accent,#e09f52);font-weight:600}
.st-pill button{background:none;border:none;color:var(--muted,#9ca3af);cursor:pointer;padding:0 2px;font-size:13px;line-height:1}
.st-pill button:hover{color:var(--err,#f87171)}
.st-row{display:flex;gap:6px;align-items:center}
#studio-input,.st-field{flex:1;min-width:0;background:var(--bg,#0f1115);color:var(--text,#f3f4f6);border:1px solid var(--border,rgba(255,255,255,.16));border-radius:8px;padding:7px 10px;font-size:12px;outline:none;box-sizing:border-box}
select.st-field{padding:6px 8px;height:32px;line-height:1.2}
#studio-input:focus,.st-field:focus{border-color:var(--accent,#e09f52)}
.st-btn{background:var(--bg,#161920);color:var(--text,#f3f4f6);border:1px solid var(--border,rgba(255,255,255,.18));border-radius:8px;padding:7px 11px;font-size:12px;cursor:pointer;white-space:nowrap}
.st-btn.sm{padding:3px 8px;font-size:11px;border-radius:6px}
.st-btn.pri{background:var(--accent,#e09f52);color:#111;border-color:var(--accent,#e09f52);font-weight:600}
.st-btn.on{border-color:var(--ok,#34d399);color:var(--ok,#34d399)}
.st-btn.active{border-color:var(--accent,#e09f52);color:var(--accent,#e09f52)}
.st-btn:disabled{opacity:.48;cursor:not-allowed}
#studio-status{margin-top:5px;font-size:11px;color:var(--muted,#9ca3af);display:flex;justify-content:space-between;gap:10px;align-items:flex-start}
#studio-status>span:first-child{min-width:0;flex:1;max-height:46px;overflow-y:auto;word-break:break-word}
#studio-provider{white-space:nowrap;flex-shrink:0}
#studio-status.ok{color:var(--ok,#34d399)} #studio-status.err{color:var(--err,#f87171)} #studio-status.busy{color:var(--accent,#e09f52)}
.st-link{background:none;border:none;color:var(--accent,#e09f52);cursor:pointer;font-size:11px;padding:0 4px;text-decoration:underline}
.st-drawer{display:none;margin-top:7px;padding-top:7px;border-top:1px solid var(--border,rgba(255,255,255,.12))}
.st-drawer.open{display:block}
.st-grid{display:grid;grid-template-columns:165px 1fr 1fr;gap:6px;margin-bottom:6px}
#studio-mcp-json{margin:5px 0;padding:7px 8px;background:var(--bg,#0f1115);border:1px solid var(--border,rgba(255,255,255,.14));border-radius:7px;font:11px/1.35 ui-monospace,Consolas,monospace;overflow-x:auto;max-height:92px;color:#d1d5db}
#studio-manual-box{display:none;margin-top:6px} #studio-manual-box.open{display:block}
#studio-manual-json{width:100%;box-sizing:border-box;min-height:58px;max-height:130px;resize:vertical;background:var(--bg,#0f1115);color:var(--text,#f3f4f6);border:1px solid var(--border,rgba(255,255,255,.16));border-radius:7px;padding:6px 8px;font:11px/1.35 ui-monospace,Consolas,monospace}
#studio-manual-err{margin-top:4px;font-size:11px;color:var(--err,#f87171);white-space:pre-wrap;display:none}
</style>
<div id="studio-dock" class="studio-ui">
  <div class="st-top">
    <div id="studio-pills"><span class="st-hint">Click any 3D part to anchor · Shift multi-select</span></div>
    <div class="st-tools">
      <button id="studio-cfg-btn" class="st-btn sm" type="button">Connect AI</button>
      <button id="studio-mcp-btn" class="st-btn sm" type="button">MCP</button>
      <button id="studio-exp-btn" class="st-btn sm" type="button">Export</button>
    </div>
  </div>
  <div class="st-row">
    <input id="studio-input" type="text" placeholder="Anchor a 3D part &amp; queue an edit for your MCP Agent... (or Connect AI)" autocomplete="off" />
    <button id="studio-send" class="st-btn pri" type="button">Queue for Agent</button>
    <button id="studio-undo" class="st-btn" type="button">Undo</button>
  </div>
  <div id="studio-status">
    <span><span id="studio-status-txt">Ready</span><button id="studio-cancel-q" class="st-link" type="button" style="display:none">Cancel</button></span>
    <span id="studio-provider" class="notranslate" translate="no"></span>
  </div>
  <div id="studio-cfg" class="st-drawer">
    <div class="st-grid">
      <select id="studio-cfg-prov" class="st-field">
        <option value="cli">Local CLI (No API Key)</option>
        <option value="gemini">Gemini API</option>
        <option value="openai">OpenAI / Ollama</option>
        <option value="mcp">MCP Only (No Key)</option>
      </select>
      <select id="studio-cfg-cli" class="st-field notranslate" translate="no"></select>
      <input id="studio-cfg-model" class="st-field notranslate" translate="no" type="text" placeholder="Optional model override" />
      <input id="studio-cfg-key" class="st-field" type="password" placeholder="API Key (optional for localhost Ollama)" autocomplete="off" />
    </div>
    <div class="st-row">
      <input id="studio-cfg-url" class="st-field notranslate" translate="no" type="text" placeholder="Base URL (e.g. https://api.openai.com/v1 or http://localhost:11434/v1)" style="display:none" />
      <span id="studio-cfg-note" class="st-hint" style="flex:1">Uses your local logged-in CLI — zero API key.</span>
      <button id="studio-cfg-save" class="st-btn sm pri" type="button">Save &amp; Connect</button>
    </div>
  </div>
  <div id="studio-mcp" class="st-drawer">
    <div class="st-row" style="justify-content:space-between">
      <span class="st-hint">Add to Claude Code / Cursor / Antigravity MCP config — zero copy-paste edits.</span>
      <span class="st-row">
        <button id="studio-copy-mcp" class="st-btn sm pri" type="button">Copy MCP Config</button>
        <button id="studio-toggle-manual" class="st-btn sm" type="button">Manual JSON</button>
      </span>
    </div>
    <pre id="studio-mcp-json" class="notranslate" translate="no">{}</pre>
    <div id="studio-manual-box">
      <textarea id="studio-manual-json" class="notranslate" translate="no" placeholder="Optional: paste a JSON patch or full model here to apply directly..."></textarea>
      <div class="st-row" style="justify-content:flex-end;margin-top:4px">
        <button id="studio-manual-apply" class="st-btn sm pri" type="button">Apply JSON</button>
      </div>
      <div id="studio-manual-err"></div>
    </div>
  </div>
  <div id="studio-exp" class="st-drawer">
    <div class="st-row" style="justify-content:space-between;flex-wrap:wrap">
      <span class="st-row">
        <span class="st-hint">Download:</span>
        <button id="studio-exp-html" class="st-btn sm pri" type="button">Offline 3D (.html)</button>
        <button id="studio-exp-step" class="st-btn sm" type="button">CAD B-Rep (.step)</button>
        <button id="studio-exp-glb" class="st-btn sm" type="button">Mesh (.glb)</button>
      </span>
      <button id="studio-clear-btn" class="st-btn sm" type="button" title="Clears canvas after saving an Undo snapshot">Clear Canvas</button>
    </div>
  </div>
</div>
<script>
(function(){
  const $ = (id) => document.getElementById(id);
  const pillsEl = $("studio-pills"), inputEl = $("studio-input"), sendBtn = $("studio-send"), undoBtn = $("studio-undo");
  const statusEl = $("studio-status"), statusTxt = $("studio-status-txt"), provEl = $("studio-provider"), cancelQBtn = $("studio-cancel-q");
  const cfgBtn = $("studio-cfg-btn"), mcpBtn = $("studio-mcp-btn"), expBtn = $("studio-exp-btn"), cfgDrw = $("studio-cfg"), mcpDrw = $("studio-mcp"), expDrw = $("studio-exp");
  const expHtmlBtn = $("studio-exp-html"), expStepBtn = $("studio-exp-step"), expGlbBtn = $("studio-exp-glb"), clearBtn = $("studio-clear-btn");
  const cfgProv = $("studio-cfg-prov"), cfgCli = $("studio-cfg-cli"), cfgModel = $("studio-cfg-model"), cfgKey = $("studio-cfg-key"), cfgUrl = $("studio-cfg-url"), cfgNote = $("studio-cfg-note"), cfgSave = $("studio-cfg-save");
  const mcpJsonEl = $("studio-mcp-json"), copyMcpBtn = $("studio-copy-mcp"), toggleManualBtn = $("studio-toggle-manual");
  const manualBox = $("studio-manual-box"), manualJsonEl = $("studio-manual-json"), manualApplyBtn = $("studio-manual-apply"), manualErrEl = $("studio-manual-err");
  let selectedIds = [], boxHelpers = [], busy = false, directConnected = false, mcpConfigText = "", cfgInitialized = false, busyTimer = null, busyStart = 0, busyBaseMsg = "";
  const ALL_CLIS = ["agy", "claude", "gemini", "codex"];
  const fmtZ = (v) => Number.isFinite(v) ? String(Math.round(v * 100) / 100) : "?";
  const toast = (msg, kind) => { if (typeof showToast === "function") showToast(msg, kind === "err" ? "error" : (kind || "ok"), false); };
  const findRec = (id) => (typeof meshRecords !== "undefined" && Array.isArray(meshRecords)) ? meshRecords.find((r) => r && r.data && r.data.id === id) || null : null;
  function stopTimer() { if (busyTimer) { clearInterval(busyTimer); busyTimer = null; } }
  function startTimer() {
    stopTimer(); busyStart = Date.now();
    busyTimer = setInterval(() => {
      if (!busy) { stopTimer(); return; }
      const sec = Math.max(1, Math.floor((Date.now() - busyStart) / 1000));
      statusTxt.textContent = `${busyBaseMsg || "Working..."} (${sec}s)`;
    }, 1000);
  }
  const setStatus = (msg, cls, showCancel) => {
    const txt = msg || "Ready";
    if (cls === "busy" && busy) {
      busyBaseMsg = txt;
      const sec = busyStart ? Math.floor((Date.now() - busyStart) / 1000) : 0;
      statusTxt.textContent = sec > 0 ? `${txt} (${sec}s)` : txt;
    } else { statusTxt.textContent = txt; }
    statusEl.className = cls || ""; cancelQBtn.style.display = showCancel ? "inline" : "none";
  };
  const setBusy = (flag) => {
    busy = !!flag; sendBtn.disabled = undoBtn.disabled = manualApplyBtn.disabled = cfgSave.disabled = busy;
    if (busy) startTimer(); else stopTimer();
  };
  const setManualErr = (text) => { manualErrEl.textContent = text || ""; manualErrEl.style.display = text ? "block" : "none"; };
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
    if (!selectedIds.length) { const sp = document.createElement("span"); sp.className = "st-hint"; sp.textContent = "Click any 3D part to anchor · Shift multi-select"; pillsEl.appendChild(sp); return; }
    for (const id of selectedIds) {
      const rec = findRec(id), d = rec && rec.data ? rec.data : null;
      const pill = document.createElement("span"), lbl = document.createElement("b"), rm = document.createElement("button");
      pill.className = "st-pill notranslate"; pill.setAttribute("translate", "no"); lbl.textContent = (d && d.source_id && d.source_id !== id) ? `${id} (${d.source_id})` : id; pill.appendChild(lbl);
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
    if (syncServer) api("/api/studio/selection", { selected_ids: selectedIds }).catch((e) => setStatus(`Selection sync failed: ${e.message}`, "err", false));
  }
  function populateClis(avail, activeCli) {
    const list = Array.isArray(avail) ? avail : [];
    const cur = activeCli || cfgCli.value || list[0] || ALL_CLIS[0];
    cfgCli.textContent = "";
    for (const c of ALL_CLIS) {
      const opt = document.createElement("option");
      const found = list.includes(c);
      opt.value = c; opt.textContent = found ? `${c} (detected)` : `${c} (not on PATH)`;
      cfgCli.appendChild(opt);
    }
    if (ALL_CLIS.includes(cur)) cfgCli.value = cur;
  }
  function syncCfgInputs() {
    const p = cfgProv.value;
    cfgCli.style.display = p === "cli" ? "block" : "none";
    cfgUrl.style.display = p === "openai" ? "block" : "none";
    cfgModel.style.display = p === "mcp" ? "none" : "block";
    cfgKey.style.display = (p === "gemini" || p === "openai") ? "block" : "none";
    cfgModel.placeholder = p === "cli" ? "Optional model override (blank = default)" : (p === "gemini" ? "Model (default: gemini-2.5-flash)" : "Model (e.g. gpt-4o-mini / qwen2.5-coder)");
    cfgNote.textContent = p === "cli" ? "Runs your local CLI (agy/claude/gemini/codex) — zero API key." : (p === "mcp" ? "Keyless MCP Companion Mode — drive 3D via your external Agent." : "In-memory only — keys are never written to disk.");
  }
  function applyStatus(st) {
    directConnected = !!st.direct_connected;
    populateClis(st.available_clis, st.cli_name);
    if (!cfgInitialized) {
      cfgInitialized = true;
      cfgProv.value = st.provider === "cli" ? "cli" : (st.provider === "gemini" || st.provider === "openai" ? st.provider : ((st.available_clis && st.available_clis.length) ? "cli" : "gemini"));
      syncCfgInputs();
    }
    sendBtn.textContent = directConnected ? "Send" : "Queue for Agent";
    inputEl.placeholder = directConnected ? "Describe your edit... (Enter to generate & auto-verify)" : "Anchor a 3D part & queue an edit for your MCP Agent... (or Connect AI)";
    cfgBtn.className = "st-btn sm notranslate" + (directConnected ? " on" : "") + (cfgDrw.classList.contains("open") ? " active" : "");
    cfgBtn.setAttribute("translate", "no");
    cfgBtn.textContent = directConnected ? (st.provider === "cli" ? `CLI: ${st.model || st.cli_name}` : `AI: ${st.model || st.provider}`) : "Connect AI";
    mcpBtn.className = "st-btn sm" + (!directConnected ? " on" : "") + (mcpDrw.classList.contains("open") ? " active" : "");
    provEl.textContent = directConnected ? (st.provider === "cli" ? `Local CLI · ${st.model || st.cli_name}` : `Direct AI · ${st.provider}`) : "MCP Companion · Selection synced";
    if (st.mcp_config) { mcpConfigText = JSON.stringify(st.mcp_config, null, 2); mcpJsonEl.textContent = mcpConfigText; }
    if (st.pending_edit && st.pending_edit.instruction) {
      const q = st.pending_edit.instruction;
      setStatus(`Queued for MCP Agent: "${q.length > 48 ? q.slice(0, 48) + "…" : q}"`, "busy", true);
    } else if (st.message) {
      setStatus(st.message, st.stage === "failed" ? "err" : (st.busy ? "busy" : (st.stage === "applied" ? "ok" : "")), false);
    }
    if (st.selection && Array.isArray(st.selection.selected_ids) && st.selection.selected_ids.length) updateSelection(st.selection.selected_ids, false);
  }
  function refreshStatus() { return api("/api/studio/status").then(applyStatus).catch(() => {}); }
  function openDrawer(which) {
    const oCfg = which === "cfg" && !cfgDrw.classList.contains("open");
    const oMcp = which === "mcp" && !mcpDrw.classList.contains("open");
    const oExp = which === "exp" && !expDrw.classList.contains("open");
    cfgDrw.classList.toggle("open", oCfg); mcpDrw.classList.toggle("open", oMcp); expDrw.classList.toggle("open", oExp);
    cfgBtn.classList.toggle("active", oCfg); mcpBtn.classList.toggle("active", oMcp); expBtn.classList.toggle("active", oExp);
  }
  async function downloadExport(fmt) {
    if (busy) return;
    setStatus(`Exporting ${fmt.toUpperCase()}...`, "busy", false);
    try {
      const r = await fetch(`/api/studio/export?format=${encodeURIComponent(fmt)}`);
      if (!r.ok) { const d = await r.json().catch(() => ({})); throw new Error(d.error || `HTTP ${r.status}`); }
      const blob = await r.blob();
      const cd = r.headers.get("Content-Disposition") || "";
      const m = cd.match(/filename="([^"]+)"/i);
      const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = m ? m[1] : `archforge_model.${fmt}`;
      document.body.appendChild(a); a.click(); a.remove(); setTimeout(() => URL.revokeObjectURL(a.href), 2000);
      setStatus(`Exported ${a.download}`, "ok", false); toast(`Exported ${a.download}`, "ok");
    } catch (e) { setStatus(`Export failed: ${e.message}`, "err", false); toast(e.message, "err"); }
  }
  function formatFailures(res) {
    if (res.error && typeof res.error === "string" && res.error.trim()) return res.error.trim();
    if (Array.isArray(res.failures) && res.failures.length) return res.failures.map((f) => typeof f === "string" ? f : (f.message || JSON.stringify(f))).join("; ");
    return "Edit rejected by physics court";
  }
  async function submitAction(manualJson) {
    if (busy) return;
    const instruction = inputEl.value.trim() || (manualJson ? "Apply manual JSON" : "");
    if (!instruction) { toast("Enter an edit instruction first", "err"); return; }
    setBusy(true); setManualErr("");
    try {
      if (!manualJson && !directConnected) {
        await api("/api/studio/inbox", { instruction, selected_ids: selectedIds });
        inputEl.value = "";
        setStatus(`Queued for MCP Agent: "${instruction.length > 48 ? instruction.slice(0, 48) + "…" : instruction}"`, "busy", true);
        toast("Queued for MCP Agent (no copy-paste needed)", "ok");
        return;
      }
      setStatus(manualJson ? "Verifying B-Rep physics..." : "Generating...", "busy", false);
      const res = await api("/api/studio/edit", { instruction, selected_ids: selectedIds, manual_json: manualJson || null });
      if (res.status === "applied") {
        inputEl.value = ""; if (manualJson) manualJsonEl.value = "";
        const wn = Array.isArray(res.warnings) ? res.warnings.length : 0;
        setStatus(`Applied v${res.version ?? ""} (repairs: ${res.repairs_used ?? 0}${wn ? `, warnings: ${wn}` : ""})`, "ok", false);
        toast(`Applied v${res.version ?? ""}`, "ok");
      } else {
        const reason = formatFailures(res);
        if (manualJson) setManualErr(reason);
        setStatus(`Rejected: ${reason}`, "err", false); toast(reason, "err");
      }
    } catch (e) { setStatus(`Error: ${e.message}`, "err", false); toast(e.message, "err"); } finally { setBusy(false); }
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
    refreshStatus();
  });
  if (window.__archforge_sse) {
    window.__archforge_sse.addEventListener("studio_status", (ev) => {
      try {
        const s = JSON.parse(ev.data || "{}"), st = s.stage || "", att = s.attempt ? ` (${s.attempt}/${s.max_repairs || 2})` : "";
        setStatus(s.message || (st === "repairing" ? `Auto-repairing${att}` : st), st === "failed" ? "err" : (st === "applied" ? "ok" : "busy"), st === "queued");
      } catch (_) {}
    });
  }
  cfgBtn.onclick = () => openDrawer("cfg"); mcpBtn.onclick = () => openDrawer("mcp"); expBtn.onclick = () => openDrawer("exp");
  expHtmlBtn.onclick = () => downloadExport("html"); expStepBtn.onclick = () => downloadExport("step"); expGlbBtn.onclick = () => downloadExport("glb");
  clearBtn.onclick = async () => {
    if (busy) return; setBusy(true);
    try {
      const res = await api("/api/studio/clear", {});
      expDrw.classList.remove("open"); expBtn.classList.remove("active");
      if (res.status === "cleared") { updateSelection([], false); setStatus("Canvas cleared (Undo to restore)", "ok", false); toast("Canvas cleared (Undo to restore)", "ok"); }
      else { setStatus(res.message || "Canvas is already empty", "", false); toast(res.message || "Canvas is already empty", "info"); }
    } catch (e) { setStatus(`Clear failed: ${e.message}`, "err", false); toast(e.message, "err"); } finally { setBusy(false); }
  };
  cfgProv.onchange = syncCfgInputs; syncCfgInputs();
  cfgSave.onclick = async () => {
    if (busy) return; setBusy(true);
    try {
      const st = await api("/api/studio/config", { provider: cfgProv.value, cli_name: cfgProv.value === "cli" ? cfgCli.value : null, model: cfgModel.value.trim() || null, api_key: cfgKey.value.trim() || null, base_url: cfgUrl.value.trim() || null });
      cfgKey.value = ""; cfgDrw.classList.remove("open"); applyStatus(st);
      toast(st.direct_connected ? `Connected to ${st.model}` : "Switched to MCP Mode", "ok");
    } catch (e) { toast(e.message, "err"); setStatus(`Config error: ${e.message}`, "err", false); } finally { setBusy(false); }
  };
  copyMcpBtn.onclick = () => {
    if (!mcpConfigText) return;
    if (typeof copyTextSafe === "function") copyTextSafe(mcpConfigText); else if (navigator.clipboard) navigator.clipboard.writeText(mcpConfigText).catch(() => {});
    toast("MCP config copied", "ok");
  };
  toggleManualBtn.onclick = () => manualBox.classList.toggle("open");
  manualApplyBtn.onclick = () => { const txt = manualJsonEl.value.trim(); if (!txt) { toast("Paste JSON first", "err"); return; } return submitAction(txt); };
  cancelQBtn.onclick = () => api("/api/studio/inbox/clear", {}).then(() => { setStatus("Ready", "", false); toast("Cleared queued edit", "info"); }).catch(() => {});
  sendBtn.onclick = () => submitAction(null);
  inputEl.addEventListener("keydown", (ev) => { if (ev.key === "Enter" && !ev.isComposing) { ev.preventDefault(); submitAction(null); } });
  undoBtn.onclick = async () => {
    if (busy) return; setBusy(true);
    try {
      const res = await api("/api/studio/undo", {});
      if (res.status === "undone") { setStatus(`Undone to v${res.version ?? ""} (remaining: ${res.remaining_snapshots ?? 0})`, "ok", false); toast("Undone last edit", "ok"); }
      else { setStatus(res.message || "Nothing to undo", "", false); toast(res.message || "Nothing to undo", "info"); }
    } catch (e) { setStatus(`Undo error: ${e.message}`, "err", false); toast(e.message, "err"); } finally { setBusy(false); }
  };
  refreshStatus();
})();
</script>"""


def render_studio_ui_snippet() -> str:
    """Return the self-contained Studio Mode HTML/CSS/JS snippet."""
    return _STUDIO_UI_SNIPPET
