import { AnnotationCanvas, resolveClassColor } from "/static/canvas.js";
import { initAdmin } from "/static/admin.js";

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

const state = {
  user: null,
  dataset: "",
  jobs: [],
  activeJob: null,
  samples: [],
  filter: "all",
  activeSampleIdx: 0,
  classes: [],
  activeClass: "",
  canvasMode: "annotate", // "annotate" | "inspect"
  adminTab: "jobs", // "jobs" | "sessions" | "users" | "schema"
  adminScreeningSchema: [],
  adminModelEntities: { bbox: [], segm: [] },
  adminTreeSamples: [],
  adminSelectedIds: new Set(),
  adminExpandedFolders: new Set(["."]),
  editingJobId: null,
  adminLockedSampleIds: new Set(),
  adminLockedEntityIds: new Set(),
  screeningSchema: [],
  screeningValues: {},
  reviewMode: false,
  reviewItems: [],
  reviewReasons: { instance: [], image: [] },
  currentReviewDraft: { image_tags: [], comment: "", instance_issues: {} },
  activeAnnotatorReview: null,
};

async function api(path, opts = {}) {
  const res = await fetch(path, {
    headers: { "Content-Type": "application/json", ...(opts.headers || {}) },
    ...opts,
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data.detail || `Request failed (${res.status})`);
  }
  return data;
}

function toast(msg, kind = "info") {
  const el = $("#toast");
  el.textContent = msg;
  el.className = `toast ${kind}`;
  clearTimeout(toast._t);
  toast._t = setTimeout(() => el.classList.add("hidden"), 2800);
}

function showView(name) {
  ["login", "jobs", "admin", "workspace"].forEach((v) => {
    $(`#view-${v}`).classList.toggle("hidden", v !== name);
  });
  $("#topbar").classList.toggle("hidden", name === "login");
  $$("#nav-tabs .nav-btn").forEach((b) =>
    b.classList.toggle("active", b.dataset.nav === name)
  );
}

const canvas = new AnnotationCanvas($("#ann-canvas"), $("#review-popover"), {
  onChange: async (items) => {
    const sample = getFilteredSamples()[state.activeSampleIdx];
    if (!sample || !state.activeJob) return;
    renderInstancesPanel();
    $("#ws-save-status").textContent = "Saving...";
    try {
      await api(`/api/jobs/${state.activeJob.job_id}/samples/${sample.id}/annotations`, {
        method: "PUT",
        body: JSON.stringify({ items }),
      });
      sample.label_count = items.length;
      sample.unverified_count = items.filter((i) => i.status === "auto_unverified").length;
      $("#btn-delete-unverified").disabled = sample.unverified_count === 0;
      $("#ws-save-status").textContent = "Saved ✓";
      renderGallery();
    } catch (err) {
      $("#ws-save-status").textContent = "";
      toast(err.message, "error");
    }
  },
  onSelectChange: (idx) => {
    if (state.reviewMode) {
      renderReviewInstancesList();
      return;
    }
    $("#btn-delete-selected").classList.toggle("hidden", idx === null);
    renderInstancesPanel();
  },
  onZoomChange: (z) => {
    $("#btn-zoom-reset").textContent = `${z.toFixed(1)}×`;
  },
  onMessage: (msg) => {
    toast(msg);
  },
  onHistoryChange: (depth) => {
    $("#btn-undo").disabled = depth === 0;
  },
});

// --- Auth ---
async function initAuth() {
  try {
    const data = await api("/api/auth/me");
    onAuthenticated(data.user, data.dataset);
  } catch {
    showView("login");
  }
}

function onAuthenticated(user, dataset) {
  state.user = user;
  state.dataset = dataset || state.dataset;
  $("#dataset-badge").textContent = state.dataset;
  $("#user-badge").textContent = `${user.username} (${user.role})`;
  $("#nav-admin").classList.toggle("hidden", user.role !== "admin");
  openJobsView();
}

$("#login-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  $("#login-error").classList.add("hidden");
  try {
    const data = await api("/api/auth/login", {
      method: "POST",
      body: JSON.stringify({
        username: $("#login-user").value.trim(),
        password: $("#login-pass").value,
      }),
    });
    const me = await api("/api/auth/me");
    onAuthenticated(data.user, me.dataset);
  } catch (err) {
    $("#login-error").textContent = err.message;
    $("#login-error").classList.remove("hidden");
  }
});

$("#btn-logout").onclick = async () => {
  await api("/api/auth/logout", { method: "POST" });
  state.user = null;
  showView("login");
};

$$("#nav-tabs .nav-btn").forEach((btn) => {
  btn.onclick = () => {
    if (btn.dataset.nav === "jobs") openJobsView();
    if (btn.dataset.nav === "admin") openAdminView();
  };
});

// --- My Jobs & Review Jobs ---
async function openJobsView() {
  state.reviewMode = false;
  canvas.setReadOnly(false);
  showView("jobs");
  const [data, revData] = await Promise.all([
    api("/api/jobs"),
    api("/api/reviews/jobs"),
  ]);
  state.jobs = data.jobs || [];
  const grid = $("#jobs-grid");
  if (!state.jobs.length) {
    grid.innerHTML = `<div class="card muted">No jobs assigned to <strong>${state.user.username}</strong> yet.</div>`;
  } else {
    grid.innerHTML = state.jobs
      .map((j) => {
        const done = j.my_completed || 0;
        const total = j.total_samples || 0;
        const pct = total ? Math.round((done / total) * 100) : 0;
        const sess = j.session_id ? `<span class="badge">Session ${j.session_id}</span>` : "";
        return `
          <div class="card job-card">
            <div class="job-card-top">
              <strong>${j.name}</strong>
              <span class="badge badge-${j.task_type}">${j.task_type.toUpperCase()}</span>
            </div>
            <div class="muted">${done} / ${total} completed (${pct}%) ${sess}</div>
            <div class="progress-bar"><div class="progress-fill" style="width:${pct}%"></div></div>
            <button class="btn btn-primary" data-open-job="${j.job_id}">
              ${done > 0 && done < total ? "Continue" : "Open Job"}
            </button>
          </div>`;
      })
      .join("");

    grid.querySelectorAll("[data-open-job]").forEach((btn) => {
      btn.onclick = () => openJobWorkspace(btn.dataset.openJob);
    });
  }

  const revJobs = revData.jobs || [];
  const revSection = $("#review-jobs-section");
  const revGrid = $("#review-jobs-grid");
  revSection.classList.toggle("hidden", revJobs.length === 0);
  if (revJobs.length) {
    revGrid.innerHTML = revJobs
      .map((j) => {
        const st = j.review_stats || {};
        return `
          <div class="card job-card">
            <div class="job-card-top">
              <strong>${j.name}</strong>
              <span class="badge badge-${j.task_type}">${j.task_type.toUpperCase()}</span>
            </div>
            <div class="muted">
              Pending review: <strong>${st.pending_review || 0}</strong> ·
              Approved: <strong>${st.approved || 0}</strong> ·
              Rejected: <strong>${st.rejected || 0}</strong>
            </div>
            <button class="btn btn-secondary" data-open-review="${j.job_id}">Open Review</button>
          </div>`;
      })
      .join("");
    revGrid.querySelectorAll("[data-open-review]").forEach((btn) => {
      btn.onclick = () => openReviewWorkspace(btn.dataset.openReview);
    });
  }
}

$("#btn-refresh-jobs").onclick = openJobsView;

// --- Admin View (delegated to admin.js) ---
const { openAdminView } = initAdmin({ state, $, $$, api, toast, showView });

// --- Workspace (Screening OR BBox OR Segm OR Super-Annotator Review) ---
function getFilteredSamples() {
  if (state.reviewMode) {
    if (state.filter === "pending") return state.reviewItems.filter((r) => r.review_status !== "approved");
    if (state.filter === "done") return state.reviewItems.filter((r) => r.review_status === "approved");
    return state.reviewItems;
  }
  if (state.filter === "pending") return state.samples.filter((s) => !s.completed);
  if (state.filter === "done") return state.samples.filter((s) => s.completed);
  return state.samples;
}

async function openJobWorkspace(jobId) {
  state.reviewMode = false;
  state.activeAnnotatorReview = null;
  canvas.setReadOnly(false);
  const data = await api(`/api/jobs/${jobId}/samples`);
  state.activeJob = data.job;
  state.samples = data.samples;
  state.screeningSchema = data.screening_schema || [];
  state.classes = data.classes?.length ? data.classes : ["object"];
  state.classColors = data.class_colors || {};
  state.activeClass = state.classes[0];
  state.filter = "all";
  state.activeSampleIdx = 0;

  showView("workspace");
  $("#ws-job-title").textContent = state.activeJob.name;
  $("#ws-review-banner").classList.add("hidden");
  $("#review-pane").classList.add("hidden");

  const isScreening = state.activeJob.task_type === "screening";
  const isSegm = state.activeJob.task_type === "segm";

  $("#screening-pane").classList.toggle("hidden", !isScreening);
  $("#instances-pane").classList.toggle("hidden", isScreening);
  $("#ann-canvas").classList.remove("hidden");
  $("#ws-active-class").classList.toggle("hidden", isScreening);
  $("#ws-mode-toggle").classList.toggle("hidden", isScreening);
  $("#ws-meta-bar").classList.remove("hidden");
  $("#ws-legend").classList.toggle("hidden", isScreening);
  const availModels = !isScreening ? state.activeJob.autolabel_models || [] : [];
  const alWrap = $("#ws-autolabel-wrap");
  alWrap.classList.toggle("hidden", availModels.length === 0);
  if (availModels.length > 0) {
    const alSel = $("#ws-autolabel-model");
    alSel.innerHTML = availModels
      .map((m) => `<option value="${m}">${m}</option>`)
      .join("");
    alSel.classList.toggle("hidden", availModels.length === 1);
  }
  $("#btn-undo").classList.toggle("hidden", isScreening);
  $("#btn-delete-unverified").classList.toggle("hidden", isScreening);
  $("#btn-finish-poly").classList.toggle("hidden", !isSegm);
  $("#btn-delete-selected").classList.add("hidden");
  $("#btn-complete").classList.toggle("hidden", isScreening);
  $("#btn-zoom-in").classList.remove("hidden");
  $("#btn-zoom-out").classList.remove("hidden");
  $("#btn-zoom-reset").classList.remove("hidden");

  if (isScreening) {
    state.canvasMode = "inspect";
    canvas.setTask("bbox", "", []);
    canvas.setMode("inspect");
    updateWorkspaceHint();
  } else {
    state.canvasMode = "annotate";
    canvas.setTask(state.activeJob.task_type, state.activeClass, state.classes, state.classColors);
    canvas.setMode(state.canvasMode);
    renderActiveClassSelect();
    renderWorkspaceLegend();
    updateModeToggleUI();
    updateWorkspaceHint();
  }
  renderGallery();
  loadCurrentSample();
}

async function openReviewWorkspace(jobId) {
  state.reviewMode = true;
  state.activeAnnotatorReview = null;
  const data = await api(`/api/reviews/jobs/${jobId}/items`);
  state.activeJob = data.job;
  state.reviewItems = data.items || [];
  state.classColors = data.class_colors || {};
  state.reviewReasons = data.review_reasons || { instance: [], image: [] };
  state.filter = "all";
  state.activeSampleIdx = 0;

  showView("workspace");
  $("#ws-job-title").textContent = `Review: ${state.activeJob.name}`;
  $("#ws-review-banner").classList.add("hidden");
  $("#screening-pane").classList.add("hidden");
  $("#instances-pane").classList.add("hidden");
  $("#review-pane").classList.remove("hidden");
  $("#ann-canvas").classList.remove("hidden");
  $("#ws-active-class").classList.add("hidden");
  $("#ws-mode-toggle").classList.add("hidden");
  $("#ws-meta-bar").classList.remove("hidden");
  $("#ws-legend").classList.toggle("hidden", state.activeJob.task_type === "screening");
  $("#ws-autolabel-wrap").classList.add("hidden");
  $("#btn-undo").classList.add("hidden");
  $("#btn-delete-unverified").classList.add("hidden");
  $("#btn-finish-poly").classList.add("hidden");
  $("#btn-delete-selected").classList.add("hidden");
  $("#btn-complete").classList.add("hidden");
  $("#btn-zoom-in").classList.remove("hidden");
  $("#btn-zoom-out").classList.remove("hidden");
  $("#btn-zoom-reset").classList.remove("hidden");

  const canvasTask = state.activeJob.task_type === "segm" ? "segm" : "bbox";
  const jobClasses = state.activeJob.classes?.length ? state.activeJob.classes : state.classes || [];
  canvas.setTask(canvasTask, "", jobClasses, state.classColors);
  canvas.setReadOnly(true);
  renderWorkspaceLegend(jobClasses);
  $("#ws-hint").textContent =
    "Review Mode (Read-Only): Drag to pan • Wheel: zoom • Double-click: reset 100% • Click shape: highlight & flag issue";
  renderGallery();
  loadCurrentSample();
}

function updateWorkspaceHint() {
  if (!state.activeJob) return;
  if (state.activeJob.task_type === "screening") {
    $("#ws-hint").textContent =
      "Drag to pan • Wheel: zoom • Double-click: reset 100% • Enter: Save & Next";
    return;
  }
  const isSegm = state.activeJob.task_type === "segm";
  if (state.canvasMode === "inspect") {
    $("#ws-hint").textContent = isSegm
      ? "Select / Edit Mode: Click shape to reclassify/delete • Drag dot to move • Click edge to insert • Right-click dot to remove • Middle-drag or Space+drag: pan • Wheel: zoom • I: Annotate"
      : "Select / Edit Mode: Click box to reclassify/delete • Middle-drag or Space+drag: pan • Wheel: zoom • Double-click: reset 100% • I: Annotate";
    return;
  }
  $("#ws-hint").textContent = isSegm
    ? "Annotate Mode: Click to add points (green closes, overlaps OK) • Right-click: undo point • Middle-drag or Space+drag: pan • Wheel: zoom • I: Select / Edit"
    : "Annotate Mode: Drag to draw box (overlaps OK) • Middle-drag or Space+drag: pan • Wheel: zoom • I: Select / Edit • Del: delete";
}

function updateModeToggleUI() {
  $$("#ws-mode-toggle .mode-btn").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.mode === state.canvasMode);
  });
}

function setCanvasMode(mode) {
  state.canvasMode = mode === "inspect" ? "inspect" : "annotate";
  canvas.setMode(state.canvasMode);
  updateModeToggleUI();
  updateWorkspaceHint();
}

function renderActiveClassSelect() {
  const sel = $("#ws-active-class");
  sel.innerHTML = state.classes
    .map(
      (c) => `<option value="${c}" ${c === state.activeClass ? "selected" : ""}>${c}</option>`
    )
    .join("");
}

function renderGallery() {
  const list = getFilteredSamples();
  const el = $("#gallery-list");
  if (!list.length) {
    el.innerHTML = `<div class="muted">No samples match filter.</div>`;
    return;
  }
  el.innerHTML = list
    .map((s, idx) => {
      if (state.reviewMode) {
        const badge =
          s.review_status === "approved"
            ? `<span class="status-dot status-done">✓</span>`
            : s.review_status === "rejected"
              ? `<span class="status-dot status-rejected">✕</span>`
              : `<span class="muted">●</span>`;
        return `<div class="gallery-item ${idx === state.activeSampleIdx ? "active" : ""}" data-idx="${idx}">
          <span class="gallery-item-name">${s.filename} · <strong>${s.entity_id}</strong></span>
          ${badge}
        </div>`;
      }
      const badge = s.review_status === "rejected"
        ? `<span class="status-dot status-rejected" title="Rework requested by reviewer">⚠</span>`
        : s.unverified_count
          ? `<span class="status-dot status-unverified">(${s.unverified_count}?)</span>`
          : s.completed
            ? `<span class="status-dot status-done">✓</span>`
            : `<span class="muted">${s.label_count || ""}</span>`;
      return `<div class="gallery-item ${idx === state.activeSampleIdx ? "active" : ""}" data-idx="${idx}">
        <span class="gallery-item-name">${s.filename}</span>
        ${badge}
      </div>`;
    })
    .join("");

  el.querySelectorAll("[data-idx]").forEach((row) => {
    row.onclick = () => {
      state.activeSampleIdx = Number(row.dataset.idx);
      renderGallery();
      loadCurrentSample();
    };
  });
}

const STATUS_BADGE_META = {
  human: { label: "Human", color: "#22c55e" },
  auto_accepted: { label: "Accepted", color: "#14b8a6" },
  auto_edited: { label: "Edited", color: "#f97316" },
  auto_unverified: { label: "Unverified", color: "#ef4444" },
};

function renderWorkspaceLegend(classesList = null) {
  const legendEl = $("#ws-legend");
  if (!legendEl) return;
  const cls = classesList || state.classes || [];
  const classItems = cls
    .map((c) => {
      const col = resolveClassColor(c, cls, state.classColors);
      return `<span class="legend-item"><span class="legend-swatch" style="background:${col}"></span>${c}</span>`;
    })
    .join("");
  legendEl.innerHTML =
    classItems +
    `<span class="legend-item" title="Unverified model suggestion"><span class="legend-swatch" style="background:transparent;border:2px dashed #94a3b8;"></span>Unverified</span>`;
}

function renderInstancesPanel() {
  if (!state.activeJob || state.activeJob.task_type === "screening") return;
  const items = canvas.items || [];
  $("#ws-instances-title").textContent = `Instances (${items.length})`;
  const listEl = $("#instances-list");
  if (!items.length) {
    listEl.innerHTML = `<div class="muted">No instances annotated yet.</div>`;
    return;
  }

  listEl.innerHTML = items
    .map((it, idx) => {
      const meta = STATUS_BADGE_META[it.status] || STATUS_BADGE_META.human;
      const clsColor = resolveClassColor(it.label, state.classes, state.classColors);
      const isSelected = idx === canvas.selectedIdx;
      const isUnverified = it.status === "auto_unverified";
      const confStr = it.confidence != null ? ` · ${Math.round(it.confidence * 100)}%` : "";
      const classOpts = state.classes.includes(it.label)
        ? state.classes
        : [it.label, ...state.classes];
      const issue = state.activeAnnotatorReview?.instance_issues?.[it.id];
      const issueHtml = issue
        ? `<div class="review-issue-box">⚠ ${(issue.tags || []).join(", ")}${issue.comment ? ` — ${issue.comment}` : ""}</div>`
        : "";
      return `
        <div class="instance-card ${isSelected ? "active" : ""}" data-inst-idx="${idx}" style="border-left: 4px solid ${clsColor};">
          <div class="instance-card-top">
            <span class="pop-status-badge" style="border-color:${meta.color};color:${meta.color}">
              #${idx + 1} ${meta.label}${confStr}
            </span>
            <div class="instance-card-actions">
              ${isUnverified ? `<button type="button" class="btn btn-success btn-icon" data-inst-accept="${idx}" title="Accept">✓</button>` : ""}
              <button type="button" class="btn btn-danger btn-icon" data-inst-del="${idx}" title="Delete">×</button>
            </div>
          </div>
          ${issueHtml}
          <select class="instance-class-select" data-inst-cls="${idx}">
            ${classOpts
              .map(
                (c) => `<option value="${c}" ${c === it.label ? "selected" : ""}>${c}</option>`
              )
              .join("")}
          </select>
        </div>
      `;
    })
    .join("");

  listEl.querySelectorAll("[data-inst-idx]").forEach((card) => {
    card.onclick = () => {
      canvas.selectItem(Number(card.dataset.instIdx));
    };
  });
  listEl.querySelectorAll("[data-inst-cls]").forEach((sel) => {
    sel.onclick = (e) => e.stopPropagation();
    sel.onchange = (e) => {
      e.stopPropagation();
      canvas.setItemClass(Number(sel.dataset.instCls), sel.value);
    };
  });
  listEl.querySelectorAll("[data-inst-accept]").forEach((btn) => {
    btn.onclick = (e) => {
      e.stopPropagation();
      canvas.acceptItem(Number(btn.dataset.instAccept));
    };
  });
  listEl.querySelectorAll("[data-inst-del]").forEach((btn) => {
    btn.onclick = (e) => {
      e.stopPropagation();
      canvas.deleteItem(Number(btn.dataset.instDel));
    };
  });
}

function renderReviewImageChips() {
  const box = $("#review-image-chips");
  const cur = new Set(state.currentReviewDraft.image_tags || []);
  box.innerHTML = (state.reviewReasons.image || [])
    .map(
      (r) =>
        `<button type="button" class="choice-btn ${cur.has(r) ? "active" : ""}" data-rev-img-tag="${r}">${r}</button>`
    )
    .join("");
  box.querySelectorAll("[data-rev-img-tag]").forEach((btn) => {
    btn.onclick = () => {
      const tag = btn.dataset.revImgTag;
      const next = new Set(state.currentReviewDraft.image_tags || []);
      if (next.has(tag)) next.delete(tag);
      else next.add(tag);
      state.currentReviewDraft.image_tags = Array.from(next);
      renderReviewImageChips();
    };
  });
}

function renderReviewInstancesList() {
  const listEl = $("#review-instances-list");
  const items = canvas.items || [];
  if (!items.length) {
    listEl.innerHTML = `<div class="muted">No instances annotated.</div>`;
    return;
  }
  const instReasons = state.reviewReasons.instance || [];
  listEl.innerHTML = items
    .map((it, idx) => {
      const meta = STATUS_BADGE_META[it.status] || STATUS_BADGE_META.human;
      const isSelected = idx === canvas.selectedIdx;
      const issue = state.currentReviewDraft.instance_issues?.[it.id] || { tags: [], comment: "" };
      const hasIssue = (issue.tags && issue.tags.length > 0) || Boolean(issue.comment);
      const tagSet = new Set(issue.tags || []);
      return `
        <div class="instance-card ${isSelected ? "active" : ""}" data-rev-inst-idx="${idx}">
          <div class="instance-card-top">
            <span class="pop-status-badge" style="border-color:${meta.color};color:${meta.color}">
              #${idx + 1} ${it.label}
            </span>
            ${hasIssue ? `<span class="status-dot status-rejected">⚠ Flagged</span>` : `<span class="muted">OK</span>`}
          </div>
          <div class="choice-row">
            ${instReasons
              .map(
                (r) =>
                  `<button type="button" class="choice-btn ${tagSet.has(r) ? "active" : ""}" data-rev-inst-id="${it.id}" data-rev-inst-tag="${r}">${r}</button>`
              )
              .join("")}
          </div>
          <input type="text" data-rev-inst-note="${it.id}" placeholder="Instance note (optional)" value="${(issue.comment || "").replace(/"/g, "&quot;")}" />
        </div>`;
    })
    .join("");

  listEl.querySelectorAll("[data-rev-inst-idx]").forEach((card) => {
    card.onclick = () => canvas.selectItem(Number(card.dataset.revInstIdx));
  });
  listEl.querySelectorAll("[data-rev-inst-tag]").forEach((btn) => {
    btn.onclick = (e) => {
      e.stopPropagation();
      const id = btn.dataset.revInstId;
      const tag = btn.dataset.revInstTag;
      const issues = state.currentReviewDraft.instance_issues;
      const cur = issues[id] || { tags: [], comment: "" };
      const next = new Set(cur.tags || []);
      if (next.has(tag)) next.delete(tag);
      else next.add(tag);
      issues[id] = { tags: Array.from(next), comment: cur.comment || "" };
      renderReviewInstancesList();
    };
  });
  listEl.querySelectorAll("[data-rev-inst-note]").forEach((inp) => {
    inp.onclick = (e) => e.stopPropagation();
    inp.oninput = () => {
      const id = inp.dataset.revInstNote;
      const issues = state.currentReviewDraft.instance_issues;
      const cur = issues[id] || { tags: [], comment: "" };
      issues[id] = { tags: cur.tags || [], comment: inp.value };
    };
  });
}

async function submitReviewDecision(status) {
  const list = getFilteredSamples();
  const entry = list[state.activeSampleIdx];
  if (!entry || !state.activeJob) return;
  state.currentReviewDraft.comment = $("#review-image-comment").value.trim();
  try {
    await api(
      `/api/reviews/jobs/${state.activeJob.job_id}/items/${entry.sample_id}/${entry.entity_id}`,
      {
        method: "PUT",
        body: JSON.stringify({
          status,
          image_tags: state.currentReviewDraft.image_tags,
          comment: state.currentReviewDraft.comment,
          instance_issues: state.currentReviewDraft.instance_issues,
        }),
      }
    );
    entry.review_status = status;
    entry.completed = status === "approved";
    toast(status === "approved" ? "Approved ✓" : "Rejected (rework requested)", "success");
    if (state.activeSampleIdx + 1 < list.length) state.activeSampleIdx += 1;
    renderGallery();
    loadCurrentSample();
  } catch (err) {
    toast(err.message, "error");
  }
}

$("#btn-review-approve").onclick = () => submitReviewDecision("approved");
$("#btn-review-reject").onclick = () => submitReviewDecision("rejected");

async function loadCurrentSample() {
  const list = getFilteredSamples();
  if (!list.length) return;
  if (state.activeSampleIdx >= list.length) state.activeSampleIdx = list.length - 1;
  const sample = list[state.activeSampleIdx];
  $("#ws-save-status").textContent = "";

  if (state.reviewMode) {
    $("#ws-sample-name").textContent = `${sample.filename} (${sample.entity_id})`;
    const data = await api(
      `/api/reviews/jobs/${state.activeJob.job_id}/items/${sample.sample_id}/${sample.entity_id}`
    );
    const imgUrl = `/api/samples/${sample.sample_id}/image`;
    state.reviewReasons = data.review_reasons || state.reviewReasons;
    const rev = data.review || {};
    state.currentReviewDraft = {
      image_tags: [...(rev.image_tags || [])],
      comment: rev.comment || "",
      instance_issues: JSON.parse(JSON.stringify(rev.instance_issues || {})),
    };
    $("#review-pane-title").textContent = `Reviewing: ${sample.entity_id}`;
    $("#review-image-comment").value = state.currentReviewDraft.comment;
    renderReviewImageChips();

    const isScreening = data.task_type === "screening";
    $("#review-instances-section").classList.toggle("hidden", isScreening);
    $("#review-screening-readonly").classList.toggle("hidden", !isScreening);
    if (isScreening) {
      canvas.load(imgUrl, []);
      $("#review-screening-readonly").innerHTML =
        `<div class="review-section-title">Submitted Screening</div>` +
        `<pre class="code-area">${JSON.stringify(data.screening || {}, null, 2)}</pre>`;
    } else {
      canvas.load(imgUrl, data.items || []);
      renderReviewInstancesList();
    }
    return;
  }

  $("#ws-sample-name").textContent = sample.filename;
  const data = await api(`/api/jobs/${state.activeJob.job_id}/samples/${sample.id}`);
  const imgUrl = `/api/samples/${sample.id}/image`;

  state.activeAnnotatorReview = data.review || null;
  const banner = $("#ws-review-banner");
  if (data.review && data.review.status === "rejected") {
    const tagsStr = (data.review.image_tags || []).length
      ? ` [${data.review.image_tags.join(", ")}]`
      : "";
    const commentStr = data.review.comment ? ` — "${data.review.comment}"` : "";
    const instCount = Object.keys(data.review.instance_issues || {}).length;
    const instStr = instCount ? ` (${instCount} instance(s) flagged in right panel)` : "";
    banner.textContent = `⚠ Rework requested by ${data.review.reviewer}${tagsStr}${commentStr}${instStr}`;
    banner.classList.remove("hidden");
  } else {
    banner.classList.add("hidden");
  }

  if (state.activeJob.task_type === "screening") {
    canvas.load(imgUrl, []);
    state.screeningValues = { ...(data.screening || {}) };
    for (const field of state.screeningSchema) {
      if (state.screeningValues[field.key] === undefined && field.default !== undefined) {
        state.screeningValues[field.key] = field.default;
      }
    }
    state.screeningShowMissing = false;
    $("#btn-screening-save").textContent = data.completed
      ? "Save Changes"
      : "Save & Complete (Enter)";
    $("#btn-screening-reopen").classList.toggle("hidden", !data.completed);
    renderScreeningForm();
  } else {
    canvas.load(imgUrl, data.items);
    renderInstancesPanel();
    const unvCount = (data.items || []).filter((i) => i.status === "auto_unverified").length;
    $("#btn-delete-unverified").disabled = unvCount === 0;
    $("#btn-complete").textContent = data.completed
      ? "Completed ✓ (Click to Reopen)"
      : "Mark Complete & Next (Enter)";
  }
}

function isScreeningFieldRequired(field) {
  return field.required !== undefined ? Boolean(field.required) : field.type !== "multi_choice";
}

function isScreeningFieldMissing(field) {
  if (!isScreeningFieldRequired(field)) return false;
  const val = state.screeningValues[field.key];
  if (field.type === "bool") return typeof val !== "boolean";
  if (field.type === "choice") return !(field.options || []).includes(val);
  if (field.type === "number") return val === undefined || val === null || val === "" || Number.isNaN(Number(val));
  if (field.type === "multi_choice") return !Array.isArray(val) || val.length === 0;
  return false;
}

function getMissingScreeningFields() {
  return state.screeningSchema.filter(isScreeningFieldMissing);
}

function renderScreeningForm() {
  const container = $("#screening-fields");
  container.innerHTML = "";
  for (const field of state.screeningSchema) {
    const wrap = document.createElement("div");
    const missing = Boolean(state.screeningShowMissing) && isScreeningFieldMissing(field);
    wrap.className = `screening-field${missing ? " missing" : ""}`;
    const lbl = document.createElement("label");
    lbl.textContent = field.label || field.key;
    if (isScreeningFieldRequired(field)) {
      const star = document.createElement("span");
      star.className = "req-star";
      star.textContent = "*";
      lbl.appendChild(star);
    }
    wrap.appendChild(lbl);

    const curVal = state.screeningValues[field.key];

    if (field.type === "bool") {
      const row = document.createElement("div");
      row.className = "choice-row";
      [
        [true, "Yes"],
        [false, "No"],
      ].forEach(([val, txt]) => {
        const b = document.createElement("button");
        b.type = "button";
        b.className = `choice-btn ${curVal === val ? "active" : ""}`;
        b.textContent = txt;
        b.onclick = () => {
          state.screeningValues[field.key] = val;
          renderScreeningForm();
        };
        row.appendChild(b);
      });
      wrap.appendChild(row);
    } else if (field.type === "choice") {
      const row = document.createElement("div");
      row.className = "choice-row";
      (field.options || []).forEach((opt) => {
        const b = document.createElement("button");
        b.type = "button";
        b.className = `choice-btn ${curVal === opt ? "active" : ""}`;
        b.textContent = opt;
        b.onclick = () => {
          state.screeningValues[field.key] = opt;
          renderScreeningForm();
        };
        row.appendChild(b);
      });
      wrap.appendChild(row);
    } else if (field.type === "multi_choice") {
      const row = document.createElement("div");
      row.className = "choice-row";
      const curArr = Array.isArray(curVal) ? curVal : [];
      (field.options || []).forEach((opt) => {
        const b = document.createElement("button");
        b.type = "button";
        b.className = `choice-btn ${curArr.includes(opt) ? "active" : ""}`;
        b.textContent = opt;
        b.onclick = () => {
          const next = new Set(curArr);
          if (next.has(opt)) next.delete(opt);
          else next.add(opt);
          state.screeningValues[field.key] = Array.from(next);
          renderScreeningForm();
        };
        row.appendChild(b);
      });
      wrap.appendChild(row);
    } else if (field.type === "number") {
      const inp = document.createElement("input");
      inp.type = "number";
      if (field.min !== undefined) inp.min = field.min;
      if (field.max !== undefined) inp.max = field.max;
      if (field.step !== undefined) inp.step = field.step;
      inp.value = curVal !== undefined && curVal !== null ? curVal : "";
      inp.oninput = () => {
        state.screeningValues[field.key] = inp.value === "" ? null : Number(inp.value);
        if (state.screeningShowMissing) {
          wrap.classList.toggle("missing", isScreeningFieldMissing(field));
        }
      };
      wrap.appendChild(inp);
    }

    container.appendChild(wrap);
  }
}

async function saveScreeningAndNext() {
  const list = getFilteredSamples();
  const sample = list[state.activeSampleIdx];
  if (!sample) return;
  const missing = getMissingScreeningFields();
  if (missing.length > 0) {
    state.screeningShowMissing = true;
    renderScreeningForm();
    toast(`Please fill required fields: ${missing.map((f) => f.label || f.key).join(", ")}`, "error");
    return;
  }
  const wasCompleted = Boolean(sample.completed);
  try {
    await api(`/api/jobs/${state.activeJob.job_id}/samples/${sample.id}/screening`, {
      method: "PUT",
      body: JSON.stringify({ values: state.screeningValues, completed: true }),
    });
    sample.completed = true;
    sample.screening = { ...state.screeningValues };
    toast(wasCompleted ? "Quality screening updated" : "Quality screening saved", "success");
    if (!wasCompleted && state.activeSampleIdx + 1 < list.length) state.activeSampleIdx += 1;
    renderGallery();
    loadCurrentSample();
  } catch (err) {
    toast(err.message, "error");
  }
}

async function reopenScreeningSample() {
  const list = getFilteredSamples();
  const sample = list[state.activeSampleIdx];
  if (!sample) return;
  try {
    await api(`/api/jobs/${state.activeJob.job_id}/samples/${sample.id}/complete`, {
      method: "PUT",
      body: JSON.stringify({ completed: false }),
    });
    sample.completed = false;
    toast("Reopened for editing", "info");
    renderGallery();
    loadCurrentSample();
  } catch (err) {
    toast(err.message, "error");
  }
}

async function toggleCompleteAndNext() {
  const list = getFilteredSamples();
  const sample = list[state.activeSampleIdx];
  if (!sample) return;
  const nextCompleted = !sample.completed;
  try {
    await api(`/api/jobs/${state.activeJob.job_id}/samples/${sample.id}/complete`, {
      method: "PUT",
      body: JSON.stringify({ completed: nextCompleted }),
    });
    sample.completed = nextCompleted;
    if (nextCompleted && state.activeSampleIdx + 1 < list.length) {
      state.activeSampleIdx += 1;
    }
    renderGallery();
    loadCurrentSample();
  } catch (err) {
    toast(err.message, "error");
  }
}

$("#btn-back-jobs").onclick = openJobsView;
$("#btn-toggle-left").onclick = () => {
  const collapsed = $("#gallery-pane").classList.toggle("collapsed");
  $("#btn-toggle-left").textContent = collapsed ? "»" : "«";
  setTimeout(() => canvas.handleResize(), 160);
};
$("#btn-toggle-right").onclick = () => {
  const collapsed = $("#instances-pane").classList.toggle("collapsed");
  $("#btn-toggle-right").textContent = collapsed ? "«" : "»";
  setTimeout(() => canvas.handleResize(), 160);
};
$("#btn-screening-save").onclick = saveScreeningAndNext;
$("#btn-screening-reopen").onclick = reopenScreeningSample;
$("#btn-complete").onclick = toggleCompleteAndNext;
$("#ws-active-class").onchange = (e) => {
  state.activeClass = e.target.value;
  canvas.setActiveClass(state.activeClass);
};
$$("#ws-mode-toggle .mode-btn").forEach((btn) => {
  btn.onclick = () => setCanvasMode(btn.dataset.mode);
});
$("#btn-finish-poly").onclick = () => canvas.finishPolygon();
$("#btn-undo").onclick = () => canvas.undo();
$("#btn-load-autolabels").onclick = async () => {
  const list = getFilteredSamples();
  const sample = list[state.activeSampleIdx];
  const modelId = $("#ws-autolabel-model").value;
  if (!sample || !state.activeJob || !modelId) return;
  try {
    const res = await api(
      `/api/jobs/${state.activeJob.job_id}/samples/${sample.id}/autolabel`,
      {
        method: "POST",
        body: JSON.stringify({ model_entity_id: modelId }),
      }
    );
    if (!res.items?.length) {
      toast(`No predictions from '${modelId}' on this image.`);
      return;
    }
    const added = canvas.appendAutoLabels(res.items);
    toast(`Loaded ${added} unverified prediction(s) from '${modelId}'. Click red shapes to review.`, "success");
  } catch (err) {
    toast(err.message, "error");
  }
};
$("#btn-delete-selected").onclick = () => canvas.deleteSelected();
$("#btn-delete-unverified").onclick = () => {
  const removed = canvas.deleteAllUnverified();
  if (removed > 0) toast(`Deleted ${removed} unverified annotation(s).`, "success");
};
$("#btn-zoom-in").onclick = () => canvas.zoomBy(1.5);
$("#btn-zoom-out").onclick = () => canvas.zoomBy(1 / 1.5);
$("#btn-zoom-reset").onclick = () => canvas.resetView();

$$(".filter-bar .pill").forEach((pill) => {
  pill.onclick = () => {
    $$(".filter-bar .pill").forEach((p) => p.classList.remove("active"));
    pill.classList.add("active");
    state.filter = pill.dataset.filter;
    state.activeSampleIdx = 0;
    renderGallery();
    loadCurrentSample();
  };
});

window.addEventListener("keydown", (e) => {
  if ($("#view-workspace").classList.contains("hidden")) return;
  if (["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement?.tagName)) return;

  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z" && state.activeJob?.task_type !== "screening") {
    e.preventDefault();
    canvas.undo();
  } else if (e.key === "Enter") {
    if (state.activeJob?.task_type === "screening") {
      saveScreeningAndNext();
    } else if (state.activeJob?.task_type === "segm" && canvas.activePoly.length >= 3) {
      canvas.finishPolygon();
    } else {
      toggleCompleteAndNext();
    }
  } else if (e.key === "Delete" || e.key === "Backspace") {
    if (state.activeJob?.task_type !== "screening") canvas.deleteSelected();
  } else if ((e.key === "i" || e.key === "I") && state.activeJob?.task_type !== "screening") {
    setCanvasMode(state.canvasMode === "inspect" ? "annotate" : "inspect");
  }
});

initAuth();
