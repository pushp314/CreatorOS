/* CreatorOS Local Studio v2.0 — Clean Zero-Dependency Frontend */

const VIEW_META = {
  overview: ["Overview", "Your MacBook Air M4 local AI studio, storage & training hub"],
  create: ["Create Studio", "Prompt → editable storyboard → thermal-safe render"],
  videos: ["Videos & QA", "Preview rendered Shorts, audit 11/11 QA & verify licenses"],
  lab: ["Character & LoRA Lab", "Zero-training FLUX.2 Klein consistency + local dataset builder"],
  models: ["Models & Levels", "Manage local AI weights, disk size & commercial licenses"],
  assets: ["Library & Web Refs", "Reuse generated backgrounds or fetch CC0/CC-BY references"],
  storage: ["Storage & Cleanup", "Inspect Mac SSD usage & safely remove disposable leftovers"],
};

let currentProject = null;
let selectedRefPath = "";
let webResultItems = [];
let activeEditJobId = null;

function toast(msg) {
  const el = document.getElementById("toast");
  el.textContent = msg;
  el.style.display = "block";
  clearTimeout(window._tt);
  window._tt = setTimeout(() => (el.style.display = "none"), 3400);
}

function goView(name) {
  document.querySelectorAll(".nav-item").forEach(b => b.classList.toggle("active", b.dataset.view === name));
  document.querySelectorAll(".view").forEach(v => v.classList.toggle("active", v.id === "view-" + name));
  const meta = VIEW_META[name] || ["CreatorOS", ""];
  document.getElementById("pageTitle").textContent = meta[0];
  document.getElementById("pageSub").textContent = meta[1];
  if (name === "overview") loadOverview();
  if (name === "videos") loadVideos();
  if (name === "lab") loadLab();
  if (name === "models") loadModels();
  if (name === "assets") loadAssets();
  if (name === "storage") loadStorage();
}

document.querySelectorAll(".nav-item").forEach(btn => {
  btn.addEventListener("click", () => goView(btn.dataset.view));
});

function renderSpark(svgId, points, color) {
  const svg = document.getElementById(svgId);
  if (!svg || !points.length) return;
  const w = 240, h = 48, pad = 4;
  const coords = points.map((v, i) => {
    const x = points.length === 1 ? w : (i / (points.length - 1)) * w;
    const y = h - pad - (Math.max(0, Math.min(100, v)) / 100) * (h - pad * 2);
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  });
  const area = `0,${h} ${coords.join(" ")} ${w},${h}`;
  svg.innerHTML = `
    <polygon points="${area}" fill="${color}" fill-opacity="0.14"/>
    <polyline points="${coords.join(" ")}" fill="none" stroke="${color}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>`;
}

function renderStorageBar(barId, legendId, st) {
  const bar = document.getElementById(barId);
  const leg = document.getElementById(legendId);
  if (!bar || !st) return;
  const total = Math.max(1, st.total_gb);
  const segs = st.creatoros.map(c => ({ ...c, pct: (c.gb / total) * 100 }));
  const otherGb = Math.max(0, st.used_gb - st.creatoros.reduce((a, b) => a + b.gb, 0));
  bar.innerHTML =
    segs.map(s => `<div class="storage-seg" style="width:${Math.max(0.8, s.pct).toFixed(2)}%;background:${s.color}" title="${s.label}: ${s.gb} GB"></div>`).join("") +
    `<div class="storage-seg" style="width:${((otherGb / total) * 100).toFixed(2)}%;background:#334155" title="macOS & Other: ${otherGb.toFixed(1)} GB"></div>`;
  leg.innerHTML =
    segs.map(s => `<span class="legend-item"><span class="legend-dot" style="background:${s.color}"></span>${s.label} <b style="color:var(--text)">${s.gb} GB</b></span>`).join("") +
    `<span class="legend-item"><span class="legend-dot" style="background:#334155"></span>Other <b>${otherGb.toFixed(1)} GB</b></span>` +
    `<span class="legend-item"><span class="legend-dot" style="background:var(--panel-3);border:1px solid var(--border-hi)"></span>Free <b style="color:var(--good)">${st.free_gb} GB</b></span>`;
}

function updateHealthUI(m, hist, activeJobs) {
  const dot = document.getElementById("sDot");
  dot.className = "dot " + (m.thermal_status === "cool" ? "" : m.thermal_status);
  document.getElementById("sTherm").textContent = m.thermal_status.toUpperCase();
  document.getElementById("sSpeed").textContent = `${m.cpu_speed_limit}%`;
  document.getElementById("sRam").textContent = `${m.ram_used_gb} / ${m.ram_total_gb} GB`;
  document.getElementById("sRamBar").style.width = `${m.ram_used_pct}%`;
  document.getElementById("sCpu").textContent = `${m.cpu_pct_est}%`;
  document.getElementById("sSwap").textContent = `${Math.round(m.swap_used_mb)} MB`;
  document.getElementById("sDisk").textContent = `${m.disk_free_gb} GB`;

  const tc = document.getElementById("topJobChip");
  if (activeJobs > 0) { tc.className = "chip warn"; tc.textContent = `${activeJobs} Running`; }
  else { tc.className = "chip"; tc.textContent = "Idle · Ready"; }

  if (hist?.length) {
    renderSpark("spCpu", hist.map(x => x.cpu), "#22d3ee");
    renderSpark("spRam", hist.map(x => x.ram), "#a78bfa");
    document.getElementById("spCpuVal").textContent = `${m.cpu_pct_est}%`;
    document.getElementById("spRamVal").textContent = `${m.ram_used_pct}%`;
  }
}

async function refreshStats() {
  try {
    const d = await (await fetch("/api/stats")).json();
    updateHealthUI(d.mac, d.history, d.active_jobs);
  } catch (e) {}
}

async function loadOverview() {
  const d = await (await fetch("/api/overview")).json();
  updateHealthUI(d.mac, d.history, d.active_jobs);
  document.getElementById("kVideos").textContent = d.video_count;
  document.getElementById("navVidCount").textContent = d.video_count;
  document.getElementById("kLib").textContent = d.library_count;
  document.getElementById("kDisk").textContent = `${d.storage.free_gb} GB`;
  document.getElementById("kDiskSub").textContent = `of ${d.storage.total_gb} GB SSD`;
  document.getElementById("kTherm").textContent = d.mac.thermal_status.toUpperCase();
  document.getElementById("kThermSub").textContent = `Pressure: ${d.mac.memory_pressure}`;
  renderStorageBar("ovStorageBar", "ovStorageLegend", d.storage);

  document.getElementById("ovLevels").innerHTML = d.levels.map(l => `
    <div class="list-row" style="padding:8px 12px">
      <div><span class="level-id">${l.id}</span> <b style="margin-left:6px">${l.name}</b><div class="small muted">${l.desc}</div></div>
      <span class="badge ${l.ready ? 'ok' : (l.optional ? 'warn' : 'bad')}">${l.ready ? 'READY' : (l.optional ? 'OPT' : 'SETUP')}</span>
    </div>`).join("");

  renderJobsInto("ovJobs", d.recent_jobs);
}

function renderPipelineStepper(job) {
  const steps = job.job_type === "model_download"
    ? [["queued", "Queued"], ["download", "Downloading"], ["done", "Cached"]]
    : job.job_type === "flux2_edit"
      ? [["queued", "Queued"], ["prep", "Prep"], ["generate", "FLUX.2 Edit"], ["done", "Done"]]
      : [["queued", "Queued"], ["prep", "RAM"], ["thermal", "Thermal"], ["render", "Render"], ["qa", "QA"], ["done", "Done"]];
  const idx = steps.findIndex(s => s[0] === job.stage);
  return `<div class="stepper">${steps.map((s, i) => {
    let cls = "step-pill";
    if (job.status === "failed" && i === Math.max(0, idx)) cls += " fail";
    else if (job.status === "done" || i < idx) cls += " done";
    else if (i === idx) cls += " active";
    return `<span class="${cls}">${s[1]}</span>`;
  }).join("")}</div>`;
}

function renderJobsInto(elId, jobs) {
  const el = document.getElementById(elId);
  if (!el) return;
  if (!jobs?.length) {
    el.innerHTML = `<div class="small muted">No background jobs yet. Start a render or model edit anytime!</div>`;
    return;
  }
  el.innerHTML = jobs.map(j => {
    const cls = j.status === "done" ? "ok" : (j.status === "failed" ? "bad" : (j.status === "running" ? "warn" : ""));
    const logs = (j.logs || []).slice(-6).join("\n");
    let action = "";
    if (j.result?.video_url) action = `<a class="btn btn-good btn-sm" href="${j.result.video_url}" target="_blank">Open MP4 (${j.result.duration_s}s)</a>`;
    if (j.result?.output_url) action = `<span class="badge ok">Edit Ready (${j.result.elapsed_s}s)</span>`;
    return `
      <div class="shot-card">
        <div class="shot-head">
          <div><b>${j.project_name}</b> <span class="badge ${cls}">${j.status.toUpperCase()}</span></div>
          ${action}
        </div>
        ${renderPipelineStepper(j)}
        <div class="logs">${logs}</div>
      </div>`;
  }).join("");
}

async function refreshJobs() {
  try {
    const d = await (await fetch("/api/jobs")).json();
    renderJobsInto("jobsList", d.jobs);
    if (document.getElementById("view-overview").classList.contains("active")) {
      renderJobsInto("ovJobs", d.jobs.slice(0, 5));
    }
    if (activeEditJobId) {
      const ej = d.jobs.find(x => x.job_id === activeEditJobId);
      if (ej) {
        const st = document.getElementById("editJobStatus");
        st.textContent = `[${ej.status.toUpperCase()}] ${ej.message}`;
        if (ej.status === "done" && ej.result?.output_url) {
          document.getElementById("editCompare").style.display = "grid";
          document.getElementById("editBeforeImg").src = ej.result.source_url;
          document.getElementById("editAfterImg").src = ej.result.output_url + "?t=" + Date.now();
          activeEditJobId = null;
          toast(`Character edit finished in ${ej.result.elapsed_s}s!`);
        } else if (ej.status === "failed") {
          activeEditJobId = null;
          toast("Edit failed: " + (ej.error || "check logs"));
        }
      }
    }
  } catch (e) {}
}

/* --- CREATE STUDIO --- */
function updateLicenseBadge() {
  const m = document.getElementById("mlxModelSel").value;
  const el = document.getElementById("createLicBadge");
  if (m === "anima-turbo") {
    el.className = "badge warn";
    el.textContent = "NON-COMMERCIAL ONLY · Personal Lab";
  } else {
    el.className = "badge ok";
    el.textContent = "COMMERCIAL SAFE · Apache-2.0";
  }
}
document.getElementById("mlxModelSel").addEventListener("change", updateLicenseBadge);
document.getElementById("refStrength").addEventListener("input", e => (document.getElementById("refStrVal").textContent = e.target.value));

function setActiveRef(relPath, label) {
  selectedRefPath = relPath || "";
  document.getElementById("activeRefChip").innerHTML = selectedRefPath
    ? `Active: <b style="color:var(--cyan)">${label || selectedRefPath}</b> · <a href="#" onclick="setActiveRef('','');return false" style="color:var(--bad)">clear</a>`
    : "No reference image selected";
}

const dz = document.getElementById("refDropzone");
const ru = document.getElementById("refUpload");
dz.addEventListener("click", () => ru.click());
dz.addEventListener("dragover", e => { e.preventDefault(); dz.classList.add("drag"); });
dz.addEventListener("dragleave", () => dz.classList.remove("drag"));
dz.addEventListener("drop", e => {
  e.preventDefault(); dz.classList.remove("drag");
  if (e.dataTransfer.files?.[0]) uploadRefFile(e.dataTransfer.files[0]);
});
ru.addEventListener("change", e => { if (e.target.files?.[0]) uploadRefFile(e.target.files[0]); });

function uploadRefFile(file) {
  const reader = new FileReader();
  reader.onload = async () => {
    try {
      const res = await fetch("/api/references/upload", {
        method: "POST", headers: {"Content-Type": "application/json"},
        body: JSON.stringify({ filename: file.name, data_url: reader.result })
      });
      const d = await res.json();
      if (!res.ok) throw new Error(d.detail || "Upload failed");
      setActiveRef(d.reference.rel_path, d.reference.title);
      toast("Reference uploaded! Ready for img2img.");
    } catch (err) { toast("Upload error: " + err.message); }
  };
  reader.readAsDataURL(file);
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
    `<option value="">Load existing project...</option>` +
    pd.projects.map(p => `<option value="${p.project_name}">${p.project_name} (${p.engine}, ${p.shots} shots)</option>`).join("");
}

document.getElementById("loadProjSel").addEventListener("change", async e => {
  if (!e.target.value) return;
  const d = await (await fetch(`/api/projects/${e.target.value}`)).json();
  currentProject = d.project;
  document.getElementById("engineSel").value = currentProject.engine === "cartoon_fable" || currentProject.backgrounds ? "cartoon_fable" : "story_cut";
  renderEditor();
});

document.getElementById("genBtn").addEventListener("click", async () => {
  const topic = document.getElementById("topicInput").value.trim();
  if (!topic) return toast("Enter a story idea first!");
  const btn = document.getElementById("genBtn");
  btn.disabled = true; btn.textContent = "Generating via local Ollama...";
  try {
    const res = await fetch("/api/storyboard/generate", {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({
        topic,
        engine: document.getElementById("engineSel").value,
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
    toast("Storyboard ready! Ollama unloaded from RAM.");
  } catch (err) { toast("Error: " + err.message); }
  finally { btn.disabled = false; btn.textContent = "Generate Storyboard (Ollama)"; }
});

document.getElementById("importBtn").addEventListener("click", async () => {
  const raw_json = document.getElementById("pasteJson").value.trim();
  if (!raw_json) return toast("Paste valid JSON first!");
  try {
    const res = await fetch("/api/storyboard/import", {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({
        raw_json,
        engine: document.getElementById("engineSel").value,
        project_name: document.getElementById("pasteName").value.trim() || "imported-short",
        voice_profile: document.getElementById("voiceSel").value,
      })
    });
    const d = await res.json();
    if (!res.ok) throw new Error(d.detail || "Import failed");
    currentProject = d.project;
    renderEditor();
    await refreshProjectsList();
    toast("Imported storyboard!");
  } catch (err) { toast("Import error: " + err.message); }
});

function renderEditor() {
  if (!currentProject) return;
  document.getElementById("editorCard").style.display = "block";
  document.getElementById("projTitleLbl").textContent = `${currentProject.project_name} · ${currentProject.title}`;
  const isFable = currentProject.engine === "cartoon_fable" || !!currentProject.backgrounds;
  const wrap = document.getElementById("shotsList");
  wrap.innerHTML = currentProject.scenes.map((sc, i) => {
    const lbl = isFable ? `${sc.bg} · ${sc.pose} (stage ${sc.stage ?? 0})` : (sc.kind === "ui_scene" ? `UI: ${sc.ui_kind}` : `MLX (${sc.motion})`);
    const bCls = (!isFable && sc.kind === "ui_scene") ? "badge ui" : "badge";
    const pBlock = (!isFable && sc.kind === "mlx_image")
      ? `<label style="margin-top:8px">Image Prompt</label><textarea data-idx="${i}" data-field="prompt" rows="2">${sc.prompt || ""}</textarea>` : "";
    const rr = (!isFable && sc.kind === "mlx_image")
      ? `<button class="btn btn-cyan btn-sm" onclick="rerollShot('${sc.id}', ${i})">Re-roll Shot</button>` : "";
    return `
      <div class="shot-card">
        <div class="shot-head"><div><b>${sc.id}</b> <span class="${bCls}">${lbl}</span></div>${rr}</div>
        <label>Narration</label>
        <input data-idx="${i}" data-field="narration" value="${(sc.narration || "").replace(/"/g, '&quot;')}" />
        ${pBlock}
      </div>`;
  }).join("");
  wrap.querySelectorAll("input, textarea").forEach(el => {
    el.addEventListener("input", () => { currentProject.scenes[Number(el.dataset.idx)][el.dataset.field] = el.value; });
  });
}

document.getElementById("saveProjBtn").addEventListener("click", async () => {
  if (!currentProject) return;
  await fetch(`/api/projects/${currentProject.project_name}`, {
    method: "PUT", headers: {"Content-Type": "application/json"}, body: JSON.stringify({ project: currentProject })
  });
  toast("Saved project changes!");
});

document.getElementById("renderBtn").addEventListener("click", async () => {
  if (!currentProject) return;
  currentProject.mlx_model = document.getElementById("mlxModelSel").value;
  if (selectedRefPath) {
    currentProject.reference_image = selectedRefPath;
    currentProject.reference_strength = parseFloat(document.getElementById("refStrength").value);
  }
  await fetch(`/api/projects/${currentProject.project_name}`, {
    method: "PUT", headers: {"Content-Type": "application/json"}, body: JSON.stringify({ project: currentProject })
  });
  const res = await fetch("/api/render", {
    method: "POST", headers: {"Content-Type": "application/json"},
    body: JSON.stringify({
      project_name: currentProject.project_name,
      auto_clean: document.getElementById("autoClean").checked,
      promote_library: true,
    })
  });
  if (res.ok) { toast("Render queued! Watch progress on the right."); refreshJobs(); }
});

async function rerollShot(shotId, idx) {
  if (!currentProject) return;
  const sc = currentProject.scenes[idx];
  const res = await fetch("/api/reroll-shot", {
    method: "POST", headers: {"Content-Type": "application/json"},
    body: JSON.stringify({
      project_name: currentProject.project_name,
      shot_id: shotId, prompt: sc.prompt, narration: sc.narration,
      auto_clean: document.getElementById("autoClean").checked,
    })
  });
  if (res.ok) { toast(`Re-rolling ${shotId} (all other shots cached!)`); refreshJobs(); }
}

/* --- VIDEOS & MODAL --- */
async function loadVideos() {
  const d = await (await fetch("/api/videos")).json();
  document.getElementById("navVidCount").textContent = d.videos.length;
  document.getElementById("vidGrid").innerHTML = d.videos.map(v => `
    <div class="vid-card">
      <img class="vid-poster" src="${v.thumb_url}" onclick="openVideoModal('${v.project_name}', '${v.video_url}', '${v.srt_url}')" />
      <div class="vid-body">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;flex-wrap:wrap">
          <b>${v.project_name}</b>
          <span class="badge ${v.license_mode === 'commercial' ? 'ok' : 'warn'}">${v.license_mode === 'commercial' ? 'COMMERCIAL' : 'NON-COMM'}</span>
        </div>
        <div class="muted">${v.title}</div>
        <div class="small muted">${v.duration_s || '?'}s · ${v.size_mb} MB · ${v.lufs ?? '?'} LUFS · ${v.qa_passed ? 'QA PASS' : 'CHECK'}</div>
        <div class="btn-row" style="margin-top:auto">
          <button class="btn btn-primary btn-sm" onclick="openVideoModal('${v.project_name}', '${v.video_url}', '${v.srt_url}')">Watch &amp; QA</button>
          <a class="btn btn-ghost btn-sm" href="${v.video_url}" download>MP4</a>
          <button class="btn btn-cyan btn-sm" onclick="cleanOne('${v.project_name}')">Clean</button>
        </div>
      </div>
    </div>`).join("") || `<div class="muted">No videos rendered yet.</div>`;
}

async function openVideoModal(name, vUrl, sUrl) {
  const d = await (await fetch(`/api/videos/${name}/detail`)).json();
  const qa = d.meta.qa || {};
  document.getElementById("mTitle").textContent = d.meta.title || name;
  document.getElementById("mMeta").textContent = `${name} · ${qa.resolution || '?'} · ${qa.fps || '?'} FPS · ${qa.format_duration_s || '?'}s · ${qa.integrated_lufs ?? '?'} LUFS`;
  const mv = document.getElementById("mVideo");
  mv.src = vUrl;
  document.getElementById("mDlMp4").href = vUrl;
  const srtBtn = document.getElementById("mDlSrt");
  srtBtn.style.display = sUrl ? "inline-flex" : "none";
  srtBtn.href = sUrl || "#";
  document.getElementById("mBadges").innerHTML = `
    <span class="badge ${d.meta.license_mode === 'non_commercial' ? 'warn' : 'ok'}">${d.meta.license_label || 'COMMERCIAL SAFE'}</span>
    <span class="badge ${qa.passed ? 'ok' : 'warn'}">${qa.passed ? 'QA PASSED' : 'QA CHECK'}</span>
    <span class="badge ui">${d.meta.mlx_model || 'procedural'}</span>`;
  const checks = qa.checks || {};
  document.getElementById("mQa").innerHTML = Object.entries(checks).map(([k, v]) =>
    `<div class="qa-item"><span>${k.replace(/_/g, " ")}</span><b style="color:${v ? 'var(--good)' : 'var(--bad)'}">${v ? 'PASS' : 'FAIL'}</b></div>`
  ).join("") || `<div class="small muted">No QA checks recorded.</div>`;
  document.getElementById("mScript").textContent = d.script || "No script found.";
  document.getElementById("vidModal").classList.add("open");
}

function closeModal() {
  document.getElementById("mVideo").pause();
  document.getElementById("vidModal").classList.remove("open");
}
document.getElementById("vidModal").addEventListener("click", e => { if (e.target.id === "vidModal") closeModal(); });

/* --- CHARACTER & LORA LAB --- */
async function loadLab() {
  const [lib, refs, ds] = await Promise.all([
    fetch("/api/library").then(r => r.json()),
    fetch("/api/references").then(r => r.json()),
    fetch("/api/training/datasets").then(r => r.json()),
  ]);
  const opts = [
    ...(lib.assets || []).map(a => ({ rel: a.rel_path, label: `[Library] ${a.name}` })),
    ...(refs.references || []).map(r => ({ rel: r.rel_path, label: `[Ref] ${r.title || r.filename}` })),
  ];
  document.getElementById("editRefSelect").innerHTML = opts.length
    ? opts.map(o => `<option value="${o.rel}">${o.label}</option>`).join("")
    : `<option value="">Upload a reference image first</option>`;

  document.getElementById("datasetsList").innerHTML = (ds.datasets || []).map(x => `
    <div class="list-row">
      <div><b>${x.name}</b> <span class="badge">${x.trigger_word}</span><div class="small muted">${x.image_count} image(s) · ${x.base_model} · ${x.size_mb} MB</div></div>
      <span class="badge ok">${x.has_config ? 'CONFIG READY' : 'EMPTY'}</span>
    </div>`).join("") || `<div class="small muted">No training datasets yet. Create one above to organize character images.</div>`;
}

document.getElementById("runEditBtn").addEventListener("click", async () => {
  const rel = document.getElementById("editRefSelect").value;
  const prompt = document.getElementById("editPrompt").value.trim();
  if (!rel || !prompt) return toast("Choose a reference image and write an edit prompt!");
  const res = await fetch("/api/character/edit-preview", {
    method: "POST", headers: {"Content-Type": "application/json"},
    body: JSON.stringify({ image_rel_paths: [rel], prompt, seed: Number(document.getElementById("editSeed").value) || 777 })
  });
  const d = await res.json();
  if (!res.ok) return toast("Error: " + (d.detail || "failed"));
  activeEditJobId = d.job.job_id;
  document.getElementById("editJobStatus").textContent = "Queued FLUX.2 Klein 4B Edit (~41s)...";
  toast("Character edit queued!");
  refreshJobs();
});

document.getElementById("createDsBtn").addEventListener("click", async () => {
  const name = document.getElementById("dsName").value.trim();
  if (!name) return toast("Enter a dataset name!");
  await fetch("/api/training/datasets", {
    method: "POST", headers: {"Content-Type": "application/json"},
    body: JSON.stringify({ name, trigger_word: document.getElementById("dsTrigger").value.trim() })
  });
  document.getElementById("dsName").value = "";
  document.getElementById("dsTrigger").value = "";
  toast(`Created training dataset '${name}'!`);
  loadLab();
});

/* --- MODELS & LEVELS --- */
async function loadModels() {
  const [md, ov] = await Promise.all([
    fetch("/api/models").then(r => r.json()),
    fetch("/api/overview").then(r => r.json()),
  ]);
  document.getElementById("modelsGrid").innerHTML = md.models.map(m => `
    <div class="model-card">
      <div class="level-top">
        <b>${m.name}</b>
        <span class="badge ${m.installed ? 'ok' : ''}">${m.installed ? 'CACHED' : 'ABSENT'}</span>
      </div>
      <div class="small muted">${m.role}</div>
      <div class="small">Speed: <b>${m.speed_m4}</b> · RAM: <b>${m.ram_peak}</b></div>
      <div class="small">Size: <b>${m.installed ? m.disk_gb : m.download_gb} GB</b> · <span class="badge ${m.license_mode === 'commercial' ? 'ok' : 'warn'}">${m.license}</span></div>
      <div class="btn-row" style="margin-top:auto">
        ${!m.installed ? `<button class="btn btn-primary btn-sm" onclick="dlModel('${m.id}')">Download (${m.download_gb} GB)</button>` : ''}
        ${m.installed && m.deletable ? `<button class="btn btn-danger btn-sm" onclick="delModel('${m.id}','${m.name}')">Remove</button>` : ''}
      </div>
    </div>`).join("");

  document.getElementById("levelsGrid").innerHTML = ov.levels.map(l => `
    <div class="level-card">
      <div class="level-top"><span class="level-id">${l.id}</span><span class="badge ${l.ready ? 'ok' : (l.optional ? 'warn' : 'bad')}">${l.ready ? 'READY' : (l.optional ? 'OPT' : 'SETUP')}</span></div>
      <b>${l.name}</b>
      <div class="small muted">${l.desc}</div>
    </div>`).join("");

  document.getElementById("ollamaList").innerHTML = md.ollama_models.length
    ? md.ollama_models.map(x => `<span class="badge" style="margin:3px">${x}</span>`).join(" ")
    : "Ollama offline (you can still paste JSON in Create Studio).";
}

async function dlModel(id) {
  const res = await fetch("/api/models/download", { method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({ model_id: id }) });
  if (res.ok) { toast(`Queued download for ${id}. Watch Render Queue!`); goView("create"); refreshJobs(); }
}

async function delModel(id, name) {
  if (!confirm(`Delete local model '${name}' from your Mac cache?`)) return;
  const res = await fetch("/api/models/delete", { method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({ model_id: id }) });
  const d = await res.json();
  toast(d.deleted ? `Removed ${name} (freed ${d.freed_gb} GB)` : "Already absent");
  loadModels();
}

/* --- ASSETS & WEB REFS --- */
async function loadAssets() {
  const [lib, refs] = await Promise.all([
    fetch("/api/library").then(r => r.json()),
    fetch("/api/references").then(r => r.json()),
  ]);
  document.getElementById("libGrid").innerHTML = (lib.assets || []).map(a => `
    <div class="lib-card">
      <img src="${a.url}" loading="lazy" />
      <div class="lib-body">
        <b style="color:var(--text)">${a.name}</b>
        <span>${a.kind} · ${a.size_kb} KB</span>
        <button class="btn btn-ghost btn-sm" style="margin-top:auto" onclick="setActiveRef('${a.rel_path}','${a.name}');toast('Set as active reference!');goView('create')">Use in Studio</button>
      </div>
    </div>`).join("") || `<div class="muted small">No saved library assets yet.</div>`;

  document.getElementById("refsGrid").innerHTML = (refs.references || []).map(r => `
    <div class="lib-card">
      <img src="${r.url}" loading="lazy" />
      <div class="lib-body">
        <b style="color:var(--text)">${(r.title || r.filename).slice(0, 26)}</b>
        <span>${r.license || r.origin} · ${r.size_kb} KB</span>
        <button class="btn btn-ghost btn-sm" style="margin-top:auto" onclick="setActiveRef('${r.rel_path}','${(r.title || r.filename).replace(/'/g, '')}');toast('Set as active reference!');goView('create')">Use in Studio</button>
      </div>
    </div>`).join("") || `<div class="muted small">No saved references yet. Upload in Create or search CC images above!</div>`;
}

document.getElementById("webSearchBtn").addEventListener("click", async () => {
  const q = document.getElementById("webQuery").value.trim();
  if (!q) return toast("Enter a search query!");
  const btn = document.getElementById("webSearchBtn");
  btn.disabled = true; btn.textContent = "Searching...";
  try {
    const res = await fetch("/api/web-images/search", {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({ query: q, source: document.getElementById("webSource").value, limit: 8 })
    });
    const d = await res.json();
    webResultItems = d.results || [];
    document.getElementById("webResults").innerHTML = webResultItems.length
      ? webResultItems.map((it, i) => `
        <div class="lib-card">
          <img src="${it.thumb_url}" loading="lazy" />
          <div class="lib-body">
            <b style="color:var(--text)">${it.title.slice(0, 30)}</b>
            <span>${it.source} · ${it.license}</span>
            <button class="btn btn-cyan btn-sm" style="margin-top:auto" onclick="saveWebRef(${i})">Save &amp; Use</button>
          </div>
        </div>`).join("")
      : `<div class="small muted">No matches found. Try broader keywords.</div>`;
  } catch (err) { toast("Search error: " + err.message); }
  finally { btn.disabled = false; btn.textContent = "Search CC Images"; }
});

async function saveWebRef(idx) {
  const item = webResultItems[idx];
  if (!item) return;
  const res = await fetch("/api/web-images/download", {
    method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({ item })
  });
  const d = await res.json();
  if (!res.ok) return toast("Error: " + (d.detail || "download failed"));
  setActiveRef(d.reference.rel_path, d.reference.title);
  loadAssets();
  toast("Saved with attribution & set as active reference!");
}

/* --- STORAGE & CLEANUP --- */
async function loadStorage() {
  const [ov, d] = await Promise.all([
    fetch("/api/overview").then(r => r.json()),
    fetch("/api/cleanup/scan").then(r => r.json()),
  ]);
  renderStorageBar("stBar", "stLegend", ov.storage);
  document.getElementById("projLeftovers").innerHTML = d.project_leftovers.length
    ? d.project_leftovers.map(p => `
      <div class="list-row">
        <div><b>${p.project_name}</b> <span class="muted">(${p.items.join(", ")})</span></div>
        <div style="display:flex;align-items:center;gap:10px">
          <span class="badge warn">${p.reclaim_mb} MB</span>
          <button class="btn btn-cyan btn-sm" onclick="cleanOne('${p.project_name}')">Save Visuals &amp; Clean</button>
        </div>
      </div>`).join("")
    : `<div class="small muted">All project folders are spotless!</div>`;

  document.getElementById("deadLeftovers").innerHTML = d.dead_experiments.length
    ? d.dead_experiments.map(x => `
      <div class="list-row">
        <label style="display:flex;align-items:center;gap:8px;margin:0;color:var(--text);cursor:pointer">
          <input type="checkbox" class="deadChk" value="${x.key}" style="width:auto" checked />
          <span><b>${x.key}</b> <span class="muted">— ${x.label}</span></span>
        </label>
        <span class="badge bad">${x.reclaim_mb} MB</span>
      </div>`).join("")
    : `<div class="small muted">No abandoned experiment caches left!</div>`;
  document.getElementById("deadCleanRow").style.display = d.dead_experiments.length ? "flex" : "none";
}

async function cleanOne(name) {
  const res = await fetch(`/api/cleanup/project/${name}`, { method: "POST" });
  const d = await res.json();
  toast(`Saved ${d.promoted} reusable visuals & freed ${d.freed_mb} MB from ${name}`);
  if (document.getElementById("view-storage").classList.contains("active")) loadStorage();
  if (document.getElementById("view-videos").classList.contains("active")) loadVideos();
}

document.getElementById("cleanAllDeadBtn").addEventListener("click", async () => {
  const keys = Array.from(document.querySelectorAll(".deadChk:checked")).map(c => c.value);
  if (!keys.length) return;
  if (!confirm(`Delete ${keys.length} unused cache(s)? Active models & videos stay safe.`)) return;
  const res = await fetch("/api/cleanup/dead", {
    method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({ keys })
  });
  const d = await res.json();
  toast(`Freed ${d.freed_mb} MB!`);
  loadStorage(); refreshStats();
});

/* --- BOOT --- */
loadOverview();
initSelects();
refreshJobs();
setInterval(refreshStats, 4000);
setInterval(refreshJobs, 3000);
