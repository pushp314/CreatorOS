/* CreatorOS Studio v3.0 — Dynamic Minimalist Frontend */

let currentProject = null;
let selectedEngine = "story_cut";
let selectedRefPath = "";
let selectedCharPath = "";
let webResults = [];
let activeEditJobId = null;
let modalProjectName = "";
let activePackaging = null;
let activeEcoProfileId = "balanced_6gb";
let uploadTargetDataset = "";

/* ---- Toast ---- */
function toast(msg) {
  const el = document.getElementById("toast");
  el.textContent = msg;
  el.style.display = "block";
  clearTimeout(window._t);
  window._t = setTimeout(() => (el.style.display = "none"), 3000);
}

/* ---- Navigation ---- */
function goView(name) {
  document.querySelectorAll(".nav-link").forEach(b => b.classList.toggle("active", b.dataset.view === name));
  document.querySelectorAll(".view").forEach(v => v.classList.toggle("active", v.id === "view-" + name));
  window.scrollTo({ top: 0, behavior: "smooth" });
  if (name === "home") loadHome();
  if (name === "library") loadLibrary();
  if (name === "characters") loadCharacters();
  if (name === "system") loadSystem();
}
document.querySelectorAll(".nav-link").forEach(b => b.addEventListener("click", () => goView(b.dataset.view)));

/* ---- Segmented Sub-View Switchers ---- */
function bindSeg(segId, onSwitch) {
  const seg = document.getElementById(segId);
  if (!seg) return;
  seg.querySelectorAll(".seg-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      seg.querySelectorAll(".seg-btn").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      onSwitch(btn);
    });
  });
}

bindSeg("homeEngineSeg", b => {
  selectedEngine = b.dataset.val;
  syncEngineSegs();
});
bindSeg("createEngineSeg", b => {
  selectedEngine = b.dataset.val;
  syncEngineSegs();
});
bindSeg("libSeg", b => {
  document.querySelectorAll("#view-library .subview").forEach(v => v.classList.remove("active"));
  document.getElementById("sub-" + b.dataset.sub).classList.add("active");
});
bindSeg("sysSeg", b => {
  document.querySelectorAll("#view-system .subview").forEach(v => v.classList.remove("active"));
  document.getElementById("sub-" + b.dataset.sub).classList.add("active");
});

function syncEngineSegs() {
  ["homeEngineSeg", "createEngineSeg"].forEach(id => {
    document.querySelectorAll(`#${id} .seg-btn`).forEach(b => b.classList.toggle("active", b.dataset.val === selectedEngine));
  });
  document.getElementById("voiceSel").value = selectedEngine === "cartoon_fable" ? "fable_female" : "storyteller";
}

/* ---- Settings Drawer ---- */
document.getElementById("toggleSettingsBtn").addEventListener("click", () => {
  document.getElementById("settingsDrawer").classList.toggle("open");
});

/* ---- Sparklines ---- */
function drawSpark(id, pts, stroke) {
  const svg = document.getElementById(id);
  if (!svg || !pts?.length) return;
  const w = 260, h = 56, pad = 5;
  const coords = pts.map((v, i) => {
    const x = pts.length === 1 ? w : (i / (pts.length - 1)) * w;
    const y = h - pad - (Math.max(0, Math.min(100, v)) / 100) * (h - pad * 2);
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  });
  svg.innerHTML = `
    <polygon points="0,${h} ${coords.join(" ")} ${w},${h}" fill="${stroke}" fill-opacity="0.09"/>
    <polyline points="${coords.join(" ")}" fill="none" stroke="${stroke}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>`;
}

function drawStorageBar(barId, legId, st) {
  const bar = document.getElementById(barId);
  const leg = document.getElementById(legId);
  if (!bar || !st) return;
  const total = Math.max(1, st.total_gb);
  const palette = ["#fafafa", "#a1a1aa", "#52525b", "#3f3f46"];
  const segs = st.creatoros.map((c, i) => ({ ...c, color: palette[i % palette.length], pct: (c.gb / total) * 100 }));
  const other = Math.max(0, st.used_gb - st.creatoros.reduce((a, b) => a + b.gb, 0));
  bar.innerHTML =
    segs.map(s => `<div class="storage-seg" style="width:${Math.max(0.7, s.pct).toFixed(2)}%;background:${s.color}" title="${s.label}: ${s.gb} GB"></div>`).join("") +
    `<div class="storage-seg" style="width:${((other / total) * 100).toFixed(2)}%;background:#27272a" title="Other: ${other.toFixed(1)} GB"></div>`;
  leg.innerHTML =
    segs.map(s => `<span class="legend-i"><span class="legend-sq" style="background:${s.color}"></span>${s.label} <b style="color:var(--ink)">${s.gb} GB</b></span>`).join("") +
    `<span class="legend-i"><span class="legend-sq" style="background:#27272a"></span>macOS &amp; Other ${other.toFixed(1)} GB</span>` +
    `<span class="legend-i"><span class="legend-sq" style="background:transparent;border:1px solid var(--line-strong)"></span>Free <b style="color:var(--good)">${st.free_gb} GB</b></span>`;
}

/* ---- Live Stats ---- */
async function refreshStats() {
  try {
    const [d, ov] = await Promise.all([
      fetch("/api/stats").then(r => r.json()),
      fetch("/api/overview").then(r => r.json()),
    ]);
    const m = d.mac;
    const dot = document.getElementById("railDot");
    dot.className = "status-dot " + (m.thermal_status === "cool" ? "" : m.thermal_status) + (d.active_jobs > 0 ? " pulse" : "");
    document.getElementById("railStatus").textContent = d.active_jobs > 0
      ? `${d.active_jobs} running · ${m.thermal_status}`
      : `M4 ${m.thermal_status[0].toUpperCase() + m.thermal_status.slice(1)} · ${m.ram_used_gb} GB`;

    const tDot = document.getElementById("topDot");
    tDot.className = "status-dot " + (m.thermal_status === "cool" ? "" : m.thermal_status) + (d.active_jobs > 0 ? " pulse" : "");
    document.getElementById("stVids").textContent = ov.video_count;
    document.getElementById("stLib").textContent = ov.library_count;
    document.getElementById("stDisk").textContent = `${ov.storage.free_gb} GB`;
    document.getElementById("stTherm").textContent = m.thermal_status[0].toUpperCase() + m.thermal_status.slice(1);
    document.getElementById("topRamMini").textContent = `RAM ${m.ram_used_gb}/${m.ram_total_gb} GB · CPU ${m.cpu_pct_est}%`;
    if (d.eco?.active) {
      activeEcoProfileId = d.eco.active.id;
      const pill = document.getElementById("topEcoPill");
      if (pill) {
        pill.textContent = `${d.eco.active.label} · ${d.eco.active.e_cores_only ? "E-core" : "All-core"}`;
        pill.className = "tag " + (d.eco.active.id === "eco_4gb" ? "good" : (d.eco.active.id === "fast_8gb" ? "warn" : ""));
      }
    }

    const qt = document.getElementById("queueTag");
    qt.className = d.active_jobs > 0 ? "tag warn" : "tag";
    qt.textContent = d.active_jobs > 0 ? `${d.active_jobs} Active` : "Idle";

    if (d.history?.length) {
      drawSpark("spCpu", d.history.map(x => x.cpu), "#fafafa");
      drawSpark("spRam", d.history.map(x => x.ram), "#a1a1aa");
      document.getElementById("spCpuVal").textContent = `${m.cpu_pct_est}%`;
      document.getElementById("spRamVal").textContent = `${m.ram_used_pct}%`;
    }
  } catch (e) {}
}

/* ---- Reel Card Builder (Silent Hover-to-Play!) ---- */
function reelCardHtml(v) {
  const mode = v.license_mode === "non_commercial" ? "NC Only" : "Commercial";
  const safeSrt = (v.srt_url || "").replace(/'/g, "");
  return `
    <div class="reel-card" onclick="openVideoModal('${v.project_name}','${v.video_url}','${safeSrt}')"
         onmouseenter="const vid=this.querySelector('video');if(vid){vid.play().catch(()=>{});}"
         onmouseleave="const vid=this.querySelector('video');if(vid){vid.pause();vid.currentTime=0;}">
      <img src="${v.thumb_url}" loading="lazy" alt="${v.title}" />
      <video src="${v.video_url}" muted loop playsinline preload="none"></video>
      <div class="reel-top-tag">${mode}</div>
      <div class="reel-overlay">
        <div class="reel-title">${v.title}</div>
        <div class="reel-meta"><span>${v.duration_s || "?"}s · ${v.size_mb} MB</span><span>${v.qa_passed ? "11/11 QA" : "Check"}</span></div>
      </div>
    </div>`;
}

/* ---- HOME ---- */
async function loadHome() {
  const [ov, vids] = await Promise.all([
    fetch("/api/overview").then(r => r.json()),
    fetch("/api/videos").then(r => r.json()),
  ]);
  document.getElementById("stVids").textContent = ov.video_count;
  document.getElementById("stLib").textContent = ov.library_count;
  document.getElementById("stDisk").textContent = `${ov.storage.free_gb} GB`;
  document.getElementById("stTherm").textContent = ov.mac.thermal_status[0].toUpperCase() + ov.mac.thermal_status.slice(1);
  document.getElementById("homeReels").innerHTML = vids.videos.slice(0, 4).map(reelCardHtml).join("") ||
    `<div class="empty-state">No Shorts yet. Write a prompt above to make your first one.</div>`;
}

document.getElementById("homeGoBtn").addEventListener("click", () => {
  const idea = document.getElementById("homePrompt").value.trim();
  if (idea) document.getElementById("topicInput").value = idea;
  goView("create");
  if (idea) document.getElementById("genBtn").click();
});

/* ---- CREATE STUDIO ---- */
function updateCreateLic() {
  const m = document.getElementById("mlxModelSel").value;
  const el = document.getElementById("createLicTag");
  if (m === "anima-turbo") {
    el.className = "tag warn"; el.textContent = "Non-Commercial Only";
  } else {
    el.className = "tag good"; el.textContent = "Commercial Safe";
  }
}
document.getElementById("mlxModelSel").addEventListener("change", updateCreateLic);
document.getElementById("refStrength").addEventListener("input", e => (document.getElementById("refStrVal").textContent = e.target.value));

function setActiveRef(rel, label) {
  selectedRefPath = rel || "";
  document.getElementById("activeRefText").innerHTML = selectedRefPath
    ? `Selected: <b style="color:var(--ink)">${label || rel}</b> · <a href="#" onclick="setActiveRef('','');return false" style="color:var(--bad)">remove</a>`
    : "No reference image selected";
}

const dz = document.getElementById("refDropzone");
const ru = document.getElementById("refUpload");
dz.addEventListener("click", () => ru.click());
dz.addEventListener("dragover", e => { e.preventDefault(); dz.classList.add("drag"); });
dz.addEventListener("dragleave", () => dz.classList.remove("drag"));
dz.addEventListener("drop", e => { e.preventDefault(); dz.classList.remove("drag"); if (e.dataTransfer.files?.[0]) uploadRef(e.dataTransfer.files[0]); });
ru.addEventListener("change", e => { if (e.target.files?.[0]) uploadRef(e.target.files[0]); });

function uploadRef(file) {
  const r = new FileReader();
  r.onload = async () => {
    const res = await fetch("/api/references/upload", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ filename: file.name, data_url: r.result })
    });
    const d = await res.json();
    if (!res.ok) return toast("Upload failed: " + (d.detail || ""));
    setActiveRef(d.reference.rel_path, d.reference.title);
    toast("Reference uploaded");
  };
  r.readAsDataURL(file);
}

async function initSelects() {
  try {
    const md = await (await fetch("/api/ollama-models")).json();
    if (md.models?.length) {
      const sel = document.getElementById("modelSel");
      sel.innerHTML = md.models.map(m => `<option value="${m}">${m}</option>`).join("");
      sel.value = md.models.find(m => m.includes("qwen2.5-coder")) || md.models[0];
    }
  } catch (e) {}
  await refreshProjectsList();
}

async function refreshProjectsList() {
  const pd = await (await fetch("/api/projects")).json();
  document.getElementById("loadProjSel").innerHTML =
    `<option value="">Choose project...</option>` +
    pd.projects.map(p => `<option value="${p.project_name}">${p.project_name} (${p.shots} shots)</option>`).join("");
}

document.getElementById("loadProjSel").addEventListener("change", async e => {
  if (!e.target.value) return;
  const d = await (await fetch(`/api/projects/${e.target.value}`)).json();
  currentProject = d.project;
  selectedEngine = (currentProject.engine === "cartoon_fable" || currentProject.backgrounds) ? "cartoon_fable" : "story_cut";
  syncEngineSegs();
  renderEditor();
  toast(`Loaded ${currentProject.project_name}`);
});

document.getElementById("genBtn").addEventListener("click", async () => {
  const topic = document.getElementById("topicInput").value.trim();
  if (!topic) return toast("Write a story idea first");
  const btn = document.getElementById("genBtn");
  const tDraft = Date.now();
  btn.disabled = true; btn.textContent = "Drafting (0s)...";
  const draftTimer = setInterval(() => {
    btn.textContent = `Drafting (${Math.round((Date.now() - tDraft) / 1000)}s)...`;
  }, 1000);
  try {
    const res = await fetch("/api/storyboard/generate", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        topic,
        engine: selectedEngine,
        model: document.getElementById("modelSel").value,
        voice_profile: document.getElementById("voiceSel").value,
        fast_mode: document.getElementById("fastMode").checked,
        reuse_library: document.getElementById("reuseLib").checked,
      })
    });
    const d = await res.json();
    if (!res.ok) throw new Error(d.detail || "Generation failed");
    currentProject = d.project;
    renderEditor();
    await refreshProjectsList();
    toast("Storyboard ready");
  } catch (err) { toast(err.message); }
  finally { clearInterval(draftTimer); btn.disabled = false; btn.textContent = "Draft Storyboard"; }
});

document.getElementById("importBtn").addEventListener("click", async () => {
  const raw_json = document.getElementById("pasteJson").value.trim();
  if (!raw_json) return toast("Paste JSON first");
  const res = await fetch("/api/storyboard/import", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      raw_json, engine: selectedEngine,
      project_name: document.getElementById("pasteName").value.trim() || "imported-short",
      voice_profile: document.getElementById("voiceSel").value,
    })
  });
  const d = await res.json();
  if (!res.ok) return toast(d.detail || "Invalid JSON");
  currentProject = d.project;
  renderEditor();
  await refreshProjectsList();
  toast("Imported storyboard");
});

function renderEditor() {
  if (!currentProject) return;
  document.getElementById("editorCard").style.display = "block";
  document.getElementById("projTitleLbl").textContent = currentProject.title;
  document.getElementById("projMetaLbl").textContent = `${currentProject.project_name} · ${currentProject.scenes.length} scenes`;
  const isFable = currentProject.engine === "cartoon_fable" || !!currentProject.backgrounds;
  const wrap = document.getElementById("shotsList");
  wrap.innerHTML = currentProject.scenes.map((sc, i) => {
    const kindLbl = isFable ? `${sc.bg} · ${sc.pose}` : (sc.kind === "ui_scene" ? `UI · ${sc.ui_kind}` : `MLX · ${sc.motion}`);
    const pField = (!isFable && sc.kind === "mlx_image")
      ? `<textarea class="input" data-idx="${i}" data-field="prompt" rows="2" placeholder="Visual prompt">${sc.prompt || ""}</textarea>` : "";
    const rr = (!isFable && sc.kind === "mlx_image")
      ? `<button class="btn btn-soft btn-sm" onclick="rerollShot('${sc.id}', ${i})">Re-roll</button>` : "";
    return `
      <div class="shot-row">
        <div class="shot-meta">
          <div style="display:flex;align-items:center;gap:10px"><span class="shot-num">${String(i + 1).padStart(2, "0")}</span><span class="tag">${kindLbl}</span></div>
          ${rr}
        </div>
        <input class="input" data-idx="${i}" data-field="narration" value="${(sc.narration || "").replace(/"/g, "&quot;")}" />
        ${pField}
      </div>`;
  }).join("");
  wrap.querySelectorAll("input, textarea").forEach(el => {
    el.addEventListener("input", () => { currentProject.scenes[Number(el.dataset.idx)][el.dataset.field] = el.value; });
  });
}

document.getElementById("saveProjBtn").addEventListener("click", async () => {
  if (!currentProject) return;
  await fetch(`/api/projects/${currentProject.project_name}`, {
    method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ project: currentProject })
  });
  toast("Saved");
});

document.getElementById("renderBtn").addEventListener("click", async () => {
  if (!currentProject) return;
  currentProject.mlx_model = document.getElementById("mlxModelSel").value;
  currentProject.parallax = document.getElementById("parallaxMode").checked;
  currentProject.ambience = document.getElementById("ambienceSel").value;
  currentProject.sfx_engine = document.getElementById("sfxEngineSel").value;
  if (selectedRefPath) {
    currentProject.reference_image = selectedRefPath;
    currentProject.reference_strength = parseFloat(document.getElementById("refStrength").value);
  }
  await fetch(`/api/projects/${currentProject.project_name}`, {
    method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ project: currentProject })
  });
  const res = await fetch("/api/render", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      project_name: currentProject.project_name,
      auto_clean: document.getElementById("autoClean").checked,
      promote_library: true,
      archive_to_sandbox: Boolean(document.getElementById("archiveSandbox")?.checked),
    })
  });
  if (res.ok) { toast("Queued for rendering"); refreshJobs(); }
});

async function rerollShot(shotId, idx) {
  if (!currentProject) return;
  const sc = currentProject.scenes[idx];
  const res = await fetch("/api/reroll-shot", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      project_name: currentProject.project_name,
      shot_id: shotId, prompt: sc.prompt, narration: sc.narration,
      auto_clean: document.getElementById("autoClean").checked,
    })
  });
  if (res.ok) { toast(`Re-rolling ${shotId}`); refreshJobs(); }
}

/* ---- JOBS ---- */
function jobProgressPct(j) {
  if (j.status === "done") return 100;
  if (j.status === "failed") return 100;
  const map = { queued: 8, prep: 16, thermal: 24, tts: 34, download: 55, generate: 58, subtitles: 68, render: 80, qa: 92 };
  return map[j.stage] || 18;
}

async function refreshJobs() {
  try {
    const d = await (await fetch("/api/jobs")).json();
    const el = document.getElementById("jobsList");
    if (!d.jobs.length) {
      el.innerHTML = `<div class="tiny subtle" style="padding:18px 0">No jobs yet. Your queue will appear here.</div>`;
    } else {
      el.innerHTML = d.jobs.slice(0, 8).map(j => {
        const cls = j.status === "done" ? "good" : (j.status === "failed" ? "bad" : (j.status === "running" ? "warn" : ""));
        const logs = (j.logs || []).slice(-5).join("\n");
        const act = j.result?.video_url
          ? `<a class="btn btn-soft btn-sm" href="${j.result.video_url}" target="_blank" style="margin-top:8px">Watch (${j.result.duration_s}s)</a>` : "";
        const stopBtn = (j.job_type === "eco_lora_train" && (j.status === "running" || j.status === "queued"))
          ? `<button class="btn btn-danger btn-sm" style="margin-top:8px" onclick="stopEcoJob('${j.job_id}')">Stop &amp; Save Checkpoint</button>` : "";
        return `
          <div class="job-item">
            <div style="display:flex;justify-content:space-between;align-items:center;gap:8px">
              <b style="font-size:13.5px">${j.project_name}</b>
              <span class="tag ${cls}">${j.status}</span>
            </div>
            <div class="progress-track"><div class="progress-fill" style="width:${jobProgressPct(j)}%"></div></div>
            <div class="tiny subtle">${j.message || ""}</div>
            <details style="margin-top:6px"><summary class="tiny subtle" style="cursor:pointer">Logs</summary><div class="console">${logs}</div></details>
            <div class="btn-row">${act}${stopBtn}</div>
          </div>`;
      }).join("");
    }

    if (activeEditJobId) {
      const ej = d.jobs.find(x => x.job_id === activeEditJobId);
      if (ej) {
        document.getElementById("editJobStatus").textContent = ej.message || ej.status;
        if (ej.status === "done" && ej.result?.output_url) {
          document.getElementById("baBefore").src = ej.result.source_url;
          document.getElementById("baAfter").src = ej.result.output_url + "?t=" + Date.now();
          document.getElementById("baContainer").style.display = "block";
          setSliderPct(50);
          activeEditJobId = null;
          toast(`Done in ${ej.result.elapsed_s}s`);
        } else if (ej.status === "failed") {
          activeEditJobId = null;
          toast("Edit failed");
        }
      }
    }
  } catch (e) {}
}

/* ---- LIBRARY ---- */
async function loadLibrary() {
  const [vids, lib, refs] = await Promise.all([
    fetch("/api/videos").then(r => r.json()),
    fetch("/api/library").then(r => r.json()),
    fetch("/api/references").then(r => r.json()),
  ]);
  document.getElementById("vidGrid").innerHTML = vids.videos.map(reelCardHtml).join("") || `<div class="empty-state">No rendered Shorts yet.</div>`;

  document.getElementById("savedScenesGrid").innerHTML = (lib.assets || []).map(a => `
    <div class="thumb-card" onclick="setActiveRef('${a.rel_path}','${a.name}');goView('create');toast('Set as reference')">
      <img src="${a.url}" loading="lazy" alt="${a.name}" />
      <div class="thumb-cap">${a.name}</div>
    </div>`).join("") || `<div class="empty-state">No saved scenes yet.</div>`;

  document.getElementById("savedRefsGrid").innerHTML = (refs.references || []).map(r => `
    <div class="thumb-card" onclick="setActiveRef('${r.rel_path}','${(r.title || r.filename).replace(/'/g, "")}');goView('create');toast('Set as reference')">
      <img src="${r.url}" loading="lazy" alt="${r.title || r.filename}" />
      <div class="thumb-cap">${r.title || r.filename}</div>
    </div>`).join("") || `<div class="tiny subtle">No uploaded references yet.</div>`;
}

document.getElementById("webSearchBtn").addEventListener("click", async () => {
  const q = document.getElementById("webQuery").value.trim();
  if (!q) return toast("Enter search keywords");
  const btn = document.getElementById("webSearchBtn");
  btn.disabled = true; btn.textContent = "Searching...";
  try {
    const res = await fetch("/api/web-images/search", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query: q, source: document.getElementById("webSource").value, limit: 8 })
    });
    const d = await res.json();
    webResults = d.results || [];
    document.getElementById("webResults").innerHTML = webResults.length
      ? webResults.map((it, i) => `
        <div class="thumb-card" onclick="saveWebRef(${i})">
          <img src="${it.thumb_url}" loading="lazy" />
          <div class="thumb-cap">${it.license} · ${it.title}</div>
        </div>`).join("")
      : `<div class="empty-state">No open-license matches found.</div>`;
  } finally { btn.disabled = false; btn.textContent = "Search"; }
});

async function saveWebRef(i) {
  const item = webResults[i];
  if (!item) return;
  const res = await fetch("/api/web-images/download", {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ item })
  });
  const d = await res.json();
  if (!res.ok) return toast(d.detail || "Download failed");
  setActiveRef(d.reference.rel_path, d.reference.title);
  loadLibrary();
  toast("Saved with attribution");
}

/* ---- CHARACTERS LAB & DRAGGABLE SLIDER ---- */
async function loadCharacters() {
  const [lib, refs, ds] = await Promise.all([
    fetch("/api/library").then(r => r.json()),
    fetch("/api/references").then(r => r.json()),
    fetch("/api/training/datasets").then(r => r.json()),
  ]);
  const all = [
    ...(lib.assets || []).map(a => ({ rel: a.rel_path, url: a.url, label: a.name })),
    ...(refs.references || []).map(r => ({ rel: r.rel_path, url: r.url, label: r.title || r.filename })),
  ];
  if (!selectedCharPath && all.length) selectedCharPath = all[0].rel;
  document.getElementById("charPicker").innerHTML = all.length
    ? all.map(x => `
      <div class="thumb-card ${x.rel === selectedCharPath ? "active" : ""}" onclick="pickChar('${x.rel}', this)">
        <img src="${x.url}" loading="lazy" />
        <div class="thumb-cap">${x.label}</div>
      </div>`).join("")
    : `<div class="tiny subtle">No reference images yet. Render a Short or upload an image first.</div>`;

  document.getElementById("datasetsList").innerHTML = (ds.datasets || []).map(x => {
    const miss = (x.missing_captions || []).length;
    const ckpt = x.latest_checkpoint;
    const statusTag = x.ready_for_dry_run
      ? `<span class="tag good">${x.image_count} captioned</span>`
      : `<span class="tag warn">${x.image_count} img${miss ? ` · ${miss} need .txt` : ""}</span>`;
    const resumeBtn = ckpt
      ? `<button class="btn btn-soft btn-sm" onclick="startEcoTrain('${x.name}','${ckpt.abs_path.replace(/'/g, "")}')">Resume</button>` : "";
    return `
      <div class="list-line" style="flex-wrap:wrap;gap:10px">
        <div><b>${x.name}</b> <span class="tiny subtle" style="margin-left:8px">${x.trigger_word} · ${x.base_model}</span> ${statusTag}</div>
        <div class="btn-row" style="flex-wrap:wrap;gap:6px">
          <button class="btn btn-soft btn-sm" onclick="pickDatasetUpload('${x.name}')">+ Image</button>
          <button class="btn btn-soft btn-sm" onclick="dryRunDataset('${x.name}')">Dry Run</button>
          <button class="btn btn-primary btn-sm" onclick="startEcoTrain('${x.name}','')">Train (Eco-Cap)</button>
          ${resumeBtn}
        </div>
      </div>`;
  }).join("") || `<div class="tiny subtle">No LoRA datasets yet.</div>`;

  fetch("/api/training/loras").then(r => r.json()).then(lr => {
    const el = document.getElementById("lorasSummary");
    if (!el) return;
    el.textContent = `Trained LoRAs: ${(lr.loras || []).length} · Resumable Checkpoints: ${(lr.checkpoints || []).length}`;
  }).catch(() => {});
}

function pickDatasetUpload(dsName) {
  uploadTargetDataset = dsName;
  document.getElementById("dsImgUpload").click();
}
document.getElementById("dsImgUpload").addEventListener("change", e => {
  const f = e.target.files?.[0];
  if (!f || !uploadTargetDataset) return;
  const caption = prompt("Caption for this image (include trigger word):", `${uploadTargetDataset} character portrait`) || "";
  const r = new FileReader();
  r.onload = async () => {
    const res = await fetch(`/api/training/datasets/${uploadTargetDataset}/add-image`, {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ filename: f.name, data_url: r.result, caption })
    });
    toast(res.ok ? `Added ${f.name} to ${uploadTargetDataset}` : "Upload failed");
    e.target.value = "";
    loadCharacters();
  };
  r.readAsDataURL(f);
});

async function dryRunDataset(name) {
  const res = await fetch(`/api/training/datasets/${name}/dry-run`, { method: "POST" });
  const d = await res.json();
  if (!res.ok) return toast(d.detail || "Dry-run failed");
  const s = d.summary || {};
  toast(`Dry-run OK: ${s.profile} · cap ${s.memory_limit_gb} GB · ${s.data_items} imgs · ${s.lora_targets} LoRA targets`);
}

async function startEcoTrain(name, resumePath) {
  if (!confirm(`Start Eco-Cap LoRA ${resumePath ? "resume" : "training"} for "${name}"? (Uses active Eco profile: ${activeEcoProfileId})`)) return;
  const res = await fetch(`/api/training/datasets/${name}/train`, {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ profile_id: activeEcoProfileId, resume_path: resumePath || null })
  });
  const d = await res.json();
  if (!res.ok) return toast(d.detail || "Could not start training");
  toast("Queued Eco-Cap LoRA training");
  goView("create");
  refreshJobs();
}

async function stopEcoJob(jobId) {
  const res = await fetch(`/api/jobs/${jobId}/stop`, { method: "POST" });
  toast(res.ok ? "Stopping safely after current step..." : "Stop failed");
  refreshJobs();
}

function pickChar(rel, el) {
  selectedCharPath = rel;
  document.querySelectorAll("#charPicker .thumb-card").forEach(c => c.classList.remove("active"));
  el.classList.add("active");
}

document.getElementById("runEditBtn").addEventListener("click", async () => {
  const prompt = document.getElementById("editPrompt").value.trim();
  if (!selectedCharPath || !prompt) return toast("Pick an image and describe the new scene");
  const res = await fetch("/api/character/edit-preview", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ image_rel_paths: [selectedCharPath], prompt, seed: Number(document.getElementById("editSeed").value) || 777 })
  });
  const d = await res.json();
  if (!res.ok) return toast(d.detail || "Failed");
  activeEditJobId = d.job.job_id;
  document.getElementById("editJobStatus").textContent = "Queued FLUX.2 Klein Edit (~41s)...";
  toast("Generating consistent scene");
  refreshJobs();
});

document.getElementById("createDsBtn").addEventListener("click", async () => {
  const name = document.getElementById("dsName").value.trim();
  if (!name) return toast("Enter a dataset name");
  await fetch("/api/training/datasets", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      name,
      trigger_word: document.getElementById("dsTrigger").value.trim(),
      base_model: document.getElementById("dsBaseModel").value,
    })
  });
  document.getElementById("dsName").value = "";
  document.getElementById("dsTrigger").value = "";
  toast(`Created dataset ${name}`);
  loadCharacters();
});

/* Draggable Before/After Handle */
const baWrap = document.getElementById("baWrap");
function setSliderPct(pct) {
  const p = Math.max(0, Math.min(100, pct));
  document.getElementById("baAfter").style.clipPath = `inset(0 0 0 ${p}%)`;
  document.getElementById("baLine").style.left = p + "%";
  document.getElementById("baKnob").style.left = p + "%";
}
let dragging = false;
baWrap.addEventListener("pointerdown", e => { dragging = true; baWrap.setPointerCapture(e.pointerId); });
baWrap.addEventListener("pointermove", e => {
  if (!dragging) return;
  const rect = baWrap.getBoundingClientRect();
  setSliderPct(((e.clientX - rect.left) / rect.width) * 100);
});
baWrap.addEventListener("pointerup", () => (dragging = false));

/* ---- SYSTEM ---- */
async function loadSystem() {
  const [md, ov, cl, eco] = await Promise.all([
    fetch("/api/models").then(r => r.json()),
    fetch("/api/overview").then(r => r.json()),
    fetch("/api/cleanup/scan").then(r => r.json()),
    fetch("/api/eco").then(r => r.json()),
  ]);
  renderEcoPanel(eco);

  document.getElementById("modelsList").innerHTML = md.models.map(m => `
    <div class="list-line">
      <div>
        <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap">
          <b style="font-size:14.5px">${m.name}</b>
          <span class="tag ${m.license_mode === "commercial" ? "good" : "warn"}">${m.license}</span>
          ${m.installed ? `<span class="tag">Installed · ${m.disk_gb} GB</span>` : ""}
        </div>
        <div class="tiny subtle" style="margin-top:4px">${m.role} · ${m.speed_m4} · Peak RAM ${m.ram_peak}</div>
      </div>
      <div class="btn-row">
        ${!m.installed ? `<button class="btn btn-primary btn-sm" onclick="dlModel('${m.id}')">Download (${m.download_gb} GB)</button>` : ""}
        ${m.installed && m.deletable ? `<button class="btn btn-soft btn-sm" onclick="delModel('${m.id}','${m.name}')">Remove</button>` : ""}
      </div>
    </div>`).join("");

  document.getElementById("ollamaList").innerHTML = md.ollama_models.length
    ? md.ollama_models.map(x => `<span class="tag">${x}</span>`).join("")
    : `<span class="tiny subtle">Ollama offline</span>`;

  drawStorageBar("stBar", "stLegend", ov.storage);

  document.getElementById("projLeftovers").innerHTML = cl.project_leftovers.length
    ? cl.project_leftovers.map(p => `
      <div class="list-line">
        <div><b>${p.project_name}</b> <span class="tiny subtle" style="margin-left:8px">${p.items.join(", ")}</span></div>
        <div class="btn-row"><span class="tag warn">${p.reclaim_mb} MB</span><button class="btn btn-soft btn-sm" onclick="cleanOne('${p.project_name}')">Clean</button></div>
      </div>`).join("")
    : `<div class="tiny subtle">All project folders are clean.</div>`;

  document.getElementById("deadLeftovers").innerHTML = cl.dead_experiments.length
    ? cl.dead_experiments.map(x => `
      <div class="list-line">
        <label style="display:flex;align-items:center;gap:10px;cursor:pointer;font-size:13.5px"><input type="checkbox" class="deadChk" value="${x.key}" checked style="width:auto;accent-color:var(--ink)" /><b>${x.key}</b> <span class="tiny subtle">${x.label}</span></label>
        <span class="tag bad">${x.reclaim_mb} MB</span>
      </div>`).join("")
    : "";
  document.getElementById("deadCleanRow").style.display = cl.dead_experiments.length ? "flex" : "none";

  document.getElementById("levelsList").innerHTML = ov.levels.map(l => `
    <div class="list-line">
      <div><b>${l.id} · ${l.name}</b><div class="tiny subtle" style="margin-top:3px">${l.desc}</div></div>
      <span class="tag ${l.ready ? "good" : "warn"}">${l.ready ? "Ready" : "Optional"}</span>
    </div>`).join("");
}

function renderEcoPanel(eco) {
  if (!eco?.active) return;
  const a = eco.active;
  activeEcoProfileId = a.id;
  document.querySelectorAll("#ecoSeg .seg-btn").forEach(b => b.classList.toggle("active", b.dataset.eco === a.id));
  document.getElementById("ecoMemVal").textContent = `${a.memory_limit_gb} GB hard cap`;
  document.getElementById("ecoCacheVal").textContent = `${a.cache_limit_gb} GB pool`;
  document.getElementById("ecoCpuVal").textContent = `${a.cpu_threads} thr · ${a.e_cores_only ? "E-cores" : "All"} · nice ${a.nice_level}`;
  const b = eco.battery || {};
  document.getElementById("ecoDutyVal").textContent = `${a.duty_sleep_s}s / ${b.percent ?? "?"}% ${b.on_ac ? "AC" : "Batt"}`;
  document.getElementById("ecoMemInput").value = a.memory_limit_gb;
  document.getElementById("ecoMemInpLbl").textContent = a.memory_limit_gb;
  document.getElementById("ecoSleepInput").value = a.duty_sleep_s;
  document.getElementById("ecoSleepInpLbl").textContent = a.duty_sleep_s;
  document.getElementById("ecoThrInput").value = a.cpu_threads;
  document.getElementById("ecoThrInpLbl").textContent = a.cpu_threads;
  document.getElementById("ecoBattInput").value = a.battery_stop_pct;
  document.getElementById("ecoBattInpLbl").textContent = a.battery_stop_pct;
  document.getElementById("ecoEcoreChk").checked = !!a.e_cores_only;
  document.getElementById("ecoNote").textContent = eco.hard_limits_note || "";
}

document.querySelectorAll("#ecoSeg .seg-btn").forEach(btn => {
  btn.addEventListener("click", async () => {
    const res = await fetch("/api/eco", {
      method: "PUT", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ profile_id: btn.dataset.eco })
    });
    if (res.ok) { renderEcoPanel(await res.json()); refreshStats(); toast(`Eco-Cap set to ${btn.textContent}`); }
  });
});
[["ecoMemInput", "ecoMemInpLbl"], ["ecoSleepInput", "ecoSleepInpLbl"], ["ecoThrInput", "ecoThrInpLbl"], ["ecoBattInput", "ecoBattInpLbl"]].forEach(([i, l]) => {
  document.getElementById(i)?.addEventListener("input", e => (document.getElementById(l).textContent = e.target.value));
});
document.getElementById("ecoSaveBtn")?.addEventListener("click", async () => {
  const res = await fetch("/api/eco", {
    method: "PUT", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      profile_id: activeEcoProfileId,
      overrides: {
        memory_limit_gb: Number(document.getElementById("ecoMemInput").value),
        duty_sleep_s: Number(document.getElementById("ecoSleepInput").value),
        cpu_threads: Number(document.getElementById("ecoThrInput").value),
        battery_stop_pct: Number(document.getElementById("ecoBattInput").value),
        e_cores_only: document.getElementById("ecoEcoreChk").checked,
      }
    })
  });
  if (res.ok) { renderEcoPanel(await res.json()); refreshStats(); toast("Applied custom Eco-Cap limits"); }
});

async function dlModel(id) {
  const res = await fetch("/api/models/download", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ model_id: id }) });
  if (res.ok) { toast(`Downloading ${id}`); goView("create"); refreshJobs(); }
}

async function delModel(id, name) {
  if (!confirm(`Remove ${name} from your Mac cache?`)) return;
  const res = await fetch("/api/models/delete", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ model_id: id }) });
  const d = await res.json();
  toast(d.deleted ? `Removed ${name} (${d.freed_gb} GB freed)` : "Already removed");
  loadSystem();
}

async function cleanOne(name) {
  const res = await fetch(`/api/cleanup/project/${name}`, { method: "POST" });
  const d = await res.json();
  toast(`Freed ${d.freed_mb} MB · saved ${d.promoted} visuals`);
  loadSystem();
}

document.getElementById("cleanAllDeadBtn").addEventListener("click", async () => {
  const keys = Array.from(document.querySelectorAll(".deadChk:checked")).map(c => c.value);
  if (!keys.length || !confirm(`Delete ${keys.length} selected cache folder(s)?`)) return;
  const res = await fetch("/api/cleanup/dead", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ keys }) });
  const d = await res.json();
  toast(`Freed ${d.freed_mb} MB`);
  loadSystem();
});

document.getElementById("sfxTestBtn").addEventListener("click", async () => {
  const cue = document.getElementById("sfxPreviewCue").value;
  const eng = document.getElementById("sfxEngineSel").value;
  const res = await fetch("/api/sfx/preview", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ kind: cue, mode: "cue", sfx_engine: eng })
  });
  const d = await res.json();
  if (!res.ok) return toast(d.detail || "SFX failed");
  const aud = document.getElementById("sfxAudio");
  aud.src = d.audio_url + "?t=" + Date.now();
  aud.style.display = "block";
  aud.play().catch(() => {});
  toast(`Playing ${cue} (${d.info.backend})`);
});

document.getElementById("ambTestBtn").addEventListener("click", async () => {
  const amb = document.getElementById("ambienceSel").value;
  const res = await fetch("/api/sfx/preview", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ kind: amb, mode: "ambience" })
  });
  const d = await res.json();
  if (!res.ok) return toast(d.detail || "Ambience failed");
  const aud = document.getElementById("sfxAudio");
  aud.src = d.audio_url + "?t=" + Date.now();
  aud.style.display = "block";
  aud.play().catch(() => {});
  toast(`Playing ambience: ${amb}`);
});

document.getElementById("runCutoutBtn").addEventListener("click", async () => {
  if (!selectedCharPath) return toast("Pick a reference image above first");
  const title_behind = document.getElementById("cutoutTitle").value.trim() || "3:04 AM";
  const title_color = document.getElementById("cutoutColor").value || "#38bdf8";
  const btn = document.getElementById("runCutoutBtn");
  btn.disabled = true; btn.textContent = "Isolating...";
  document.getElementById("cutoutStatusText").textContent = "Running BiRefNet-lite ONNX locally...";
  try {
    const res = await fetch("/api/cutout/preview", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image_rel_path: selectedCharPath, title_behind, title_color })
    });
    const d = await res.json();
    if (!res.ok) throw new Error(d.detail || "Cutout failed");
    document.getElementById("cutoutCompImg").src = d.composite_url;
    document.getElementById("cutoutPngImg").src = d.cutout_url;
    document.getElementById("cutoutResultWrap").style.display = "flex";
    document.getElementById("cutoutStatusText").textContent = `Done · ${d.license}`;
    toast("Cutout & title composite ready");
  } catch (err) {
    document.getElementById("cutoutStatusText").textContent = err.message;
    toast(err.message);
  } finally {
    btn.disabled = false; btn.textContent = "Preview Cutout + Title";
  }
});

function renderPackagingBox(pack) {
  activePackaging = pack;
  const lb = document.getElementById("mLoopBox");
  const pb = document.getElementById("mPackBox");
  if (!pack) { lb.innerHTML = ""; pb.style.display = "none"; return; }
  const lp = pack.loop_check || {};
  const cls = lp.verdict === "SEAMLESS" ? "good" : (lp.verdict === "GOOD" ? "warn" : "bad");
  lb.innerHTML = `<span class="tag ${cls}">Loop ${lp.score ?? "?"}/100 · ${lp.verdict || "?"}</span> <span style="margin-left:8px">Audio gap ${lp.audio_gap_db ?? "?"} dB · Visual sim ${lp.visual_similarity ?? "?"}</span><div class="tiny subtle" style="margin-top:4px">${(lp.tips || [])[0] || ""}</div>`;
  document.getElementById("mPackTitle").textContent = (pack.titles || [pack.title])[0] || "";
  document.getElementById("mPackTags").textContent = (pack.hashtags || []).join(" ");
  const ci = document.getElementById("mCoverImg");
  const dlC = document.getElementById("mDlCover");
  if (pack.cover_url) {
    ci.src = pack.cover_url + "?t=" + Date.now();
    ci.style.display = "block";
    dlC.href = pack.cover_url;
    dlC.style.display = "inline-flex";
  } else {
    ci.style.display = "none";
    dlC.style.display = "none";
  }
  pb.style.display = "block";
}

function copyText(txt, label) {
  navigator.clipboard?.writeText(txt).then(() => toast(`Copied ${label}`)).catch(() => toast("Clipboard unavailable"));
}
document.getElementById("copyYtBtn").addEventListener("click", () => {
  if (!activePackaging) return;
  copyText(`${(activePackaging.titles || [""])[0]}\n\n${activePackaging.youtube_description || ""}`, "YouTube copy");
});
document.getElementById("copyReelsBtn").addEventListener("click", () => {
  if (!activePackaging) return;
  copyText(activePackaging.reels_caption || "", "Reels caption");
});
document.getElementById("copyTagsBtn").addEventListener("click", () => {
  if (!activePackaging) return;
  copyText((activePackaging.hashtags || []).join(" "), "hashtags");
});
document.getElementById("regenPackBtn").addEventListener("click", async () => {
  if (!modalProjectName) return;
  const btn = document.getElementById("regenPackBtn");
  btn.disabled = true; btn.textContent = "Generating...";
  try {
    const res = await fetch(`/api/packaging/${modalProjectName}`, {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ use_llm: true })
    });
    const d = await res.json();
    if (res.ok) { renderPackagingBox(d.packaging); toast(`Updated (${d.packaging.source})`); }
  } finally { btn.disabled = false; btn.textContent = "Refresh (AI)"; }
});

/* ---- VIDEO MODAL ---- */
async function openVideoModal(name, vUrl, sUrl) {
  modalProjectName = name;
  const d = await (await fetch(`/api/videos/${name}/detail`)).json();
  const qa = d.meta.qa || {};
  document.getElementById("mTitle").textContent = d.meta.title || name;
  document.getElementById("mMeta").textContent = `${name} · ${qa.resolution || "?"} · ${qa.fps || "?"} FPS · ${qa.format_duration_s || "?"}s · ${qa.integrated_lufs ?? "?"} LUFS`;
  document.getElementById("mVideo").src = vUrl;
  document.getElementById("mDlMp4").href = vUrl;
  const sb = document.getElementById("mDlSrt");
  sb.style.display = sUrl ? "inline-flex" : "none";
  sb.href = sUrl || "#";
  document.getElementById("mBadges").innerHTML = `
    <span class="tag ${d.meta.license_mode === "non_commercial" ? "warn" : "good"}">${d.meta.license_label || "Commercial Safe"}</span>
    <span class="tag ${qa.passed ? "good" : "warn"}">${qa.passed ? "11/11 QA Pass" : "Check QA"}</span>
    <span class="tag">${d.meta.mlx_model || "Procedural"}</span>`;
  document.getElementById("mQa").innerHTML = Object.entries(qa.checks || {}).map(([k, v]) =>
    `<div class="qa-row"><span>${k.replace(/_/g, " ")}</span><b style="color:${v ? "var(--good)" : "var(--bad)"}">${v ? "PASS" : "FAIL"}</b></div>`
  ).join("");
  document.getElementById("mScript").textContent = d.script || "No script recorded.";
  renderPackagingBox(null);
  fetch(`/api/packaging/${name}`).then(r => r.ok ? r.json() : null).then(p => { if (p?.packaging && modalProjectName === name) renderPackagingBox(p.packaging); }).catch(() => {});
  document.getElementById("vidModal").classList.add("open");
}

function closeModal() {
  document.getElementById("mVideo").pause();
  document.getElementById("vidModal").classList.remove("open");
}
document.getElementById("vidModal").addEventListener("click", e => { if (e.target.id === "vidModal") closeModal(); });
document.getElementById("mCleanBtn").addEventListener("click", () => { if (modalProjectName) cleanOne(modalProjectName); });

/* ---- ⌘K COMMAND PALETTE ---- */
const COMMANDS = [
  { label: "New Short in Create Studio", hint: "Create", run: () => goView("create") },
  { label: "Go to Home Gallery", hint: "Home", run: () => goView("home") },
  { label: "Browse Shorts & Assets", hint: "Library", run: () => goView("library") },
  { label: "Open Character Consistency Lab", hint: "Characters", run: () => goView("characters") },
  { label: "Manage AI Models & Licenses", hint: "System", run: () => goView("system") },
  { label: "Open Story Settings Drawer", hint: "Create", run: () => { goView("create"); document.getElementById("settingsDrawer").classList.add("open"); } },
];

function openCmd() {
  document.getElementById("cmdModal").classList.add("open");
  const inp = document.getElementById("cmdInput");
  inp.value = "";
  renderCmds("");
  setTimeout(() => inp.focus(), 40);
}
function closeCmd() { document.getElementById("cmdModal").classList.remove("open"); }
function renderCmds(q) {
  const f = COMMANDS.filter(c => c.label.toLowerCase().includes(q.toLowerCase()));
  document.getElementById("cmdList").innerHTML = f.map((c, i) =>
    `<button class="cmd-item" onclick="runCmd(${COMMANDS.indexOf(c)})"><span>${c.label}</span><span class="subtle tiny">${c.hint}</span></button>`
  ).join("");
}
function runCmd(idx) { closeCmd(); COMMANDS[idx]?.run(); }

document.getElementById("openCmdBtn").addEventListener("click", openCmd);
document.getElementById("cmdInput").addEventListener("input", e => renderCmds(e.target.value));
document.getElementById("cmdModal").addEventListener("click", e => { if (e.target.id === "cmdModal") closeCmd(); });
document.addEventListener("keydown", e => {
  if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") { e.preventDefault(); openCmd(); }
  if (e.key === "Escape") { closeCmd(); closeModal(); }
});

/* ---- BOOT ---- */
loadHome();
initSelects();
refreshStats();
refreshJobs();
setInterval(refreshStats, 4000);
setInterval(refreshJobs, 3000);
