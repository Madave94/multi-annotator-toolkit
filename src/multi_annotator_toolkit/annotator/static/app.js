import { AnnotationCanvas } from "/static/canvas.js";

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

// --- Admin View ---
function showAdminTab(tab) {
  state.adminTab = tab;
  ["jobs", "sessions", "users", "schema"].forEach((t) => {
    $(`#admin-panel-${t}`).classList.toggle("hidden", t !== tab);
  });
  $$(".admin-tab").forEach((b) =>
    b.classList.toggle("active", b.dataset.adminTab === tab)
  );
}

$$(".admin-tab").forEach((btn) => {
  btn.onclick = () => showAdminTab(btn.dataset.adminTab);
});

function buildFolderTreeData(samples) {
  const root = { path: ".", name: "(root)", children: new Map(), images: [] };
  for (const s of samples || []) {
    if (!s.folder || s.folder === ".") {
      root.images.push(s);
    } else {
      const parts = s.folder.split("/");
      let node = root;
      let curPath = "";
      for (const part of parts) {
        curPath = curPath ? `${curPath}/${part}` : part;
        if (!node.children.has(part)) {
          node.children.set(part, {
            path: curPath,
            name: part,
            children: new Map(),
            images: [],
          });
        }
        node = node.children.get(part);
      }
      node.images.push(s);
    }
  }
  return root;
}

function getAllNodeIds(node) {
  const ids = node.images.map((i) => i.id);
  for (const child of node.children.values()) {
    ids.push(...getAllNodeIds(child));
  }
  return ids;
}

function getAllFolderPaths(node) {
  const paths = [node.path];
  for (const child of node.children.values()) {
    paths.push(...getAllFolderPaths(child));
  }
  return paths;
}

function renderFolderTree() {
  const container = $("#job-folder-tree");
  if (!state.adminTreeSamples.length) {
    container.innerHTML = `<div class="muted">No images in dataset.</div>`;
    return;
  }
  const root = buildFolderTreeData(state.adminTreeSamples);
  container.innerHTML = "";

  function renderNode(node) {
    const allIds = getAllNodeIds(node);
    const selCount = allIds.filter((id) => state.adminSelectedIds.has(id)).length;
    const expanded = state.adminExpandedFolders.has(node.path);

    const wrap = document.createElement("div");
    wrap.className = "tree-node";

    const row = document.createElement("div");
    row.className = "tree-row";

    const caret = document.createElement("button");
    caret.type = "button";
    caret.className = "tree-caret";
    caret.textContent = expanded ? "▾" : "▸";
    caret.onclick = () => {
      if (state.adminExpandedFolders.has(node.path)) {
        state.adminExpandedFolders.delete(node.path);
      } else {
        state.adminExpandedFolders.add(node.path);
      }
      renderFolderTree();
    };
    row.appendChild(caret);

    const lbl = document.createElement("label");
    lbl.className = "tree-label";
    const cb = document.createElement("input");
    cb.type = "checkbox";
    cb.checked = allIds.length > 0 && selCount === allIds.length;
    cb.indeterminate = selCount > 0 && selCount < allIds.length;
    cb.onchange = () => {
      if (cb.checked) {
        allIds.forEach((id) => state.adminSelectedIds.add(id));
      } else {
        allIds.forEach((id) => {
          if (!state.adminLockedSampleIds.has(id)) {
            state.adminSelectedIds.delete(id);
          }
        });
      }
      setManualFilterOverride(hasActiveAdvancedFilters());
      renderFolderTree();
      refreshJobPreview();
    };
    lbl.appendChild(cb);

    const nameSpan = document.createElement("span");
    nameSpan.className = "tree-name";
    nameSpan.innerHTML = `📁 <strong>${node.name}</strong>`;
    lbl.appendChild(nameSpan);

    const cntSpan = document.createElement("span");
    cntSpan.className = "tree-count";
    cntSpan.textContent = `${selCount}/${allIds.length}`;
    lbl.appendChild(cntSpan);
    row.appendChild(lbl);
    wrap.appendChild(row);

    const childrenBox = document.createElement("div");
    childrenBox.className = `tree-children ${expanded ? "" : "collapsed"}`;

    // Render child subfolders first, then direct images
    Array.from(node.children.values())
      .sort((a, b) => a.name.localeCompare(b.name))
      .forEach((child) => childrenBox.appendChild(renderNode(child)));

    node.images.forEach((img) => {
      const imgRow = document.createElement("div");
      imgRow.className = "tree-row";
      imgRow.innerHTML = `<span class="tree-caret-spacer"></span>`;
      const imgLbl = document.createElement("label");
      imgLbl.className = "tree-label";
      const imgCb = document.createElement("input");
      imgCb.type = "checkbox";
      const isLocked = state.adminLockedSampleIds.has(img.id);
      imgCb.checked = state.adminSelectedIds.has(img.id);
      imgCb.disabled = isLocked;
      imgCb.onchange = () => {
        if (isLocked) return;
        if (imgCb.checked) state.adminSelectedIds.add(img.id);
        else state.adminSelectedIds.delete(img.id);
        setManualFilterOverride(hasActiveAdvancedFilters());
        renderFolderTree();
        refreshJobPreview();
      };
      imgLbl.appendChild(imgCb);
      const imgName = document.createElement("span");
      imgName.className = "tree-name";
      imgName.textContent = img.filename;
      imgLbl.appendChild(imgName);
      if (isLocked) {
        const lockSpan = document.createElement("span");
        lockSpan.className = "tree-lock";
        lockSpan.title = "Image already has annotations/screening in this job and cannot be removed";
        lockSpan.textContent = "🔒";
        imgLbl.appendChild(lockSpan);
      }
      imgRow.appendChild(imgLbl);
      childrenBox.appendChild(imgRow);
    });

    wrap.appendChild(childrenBox);
    return wrap;
  }

  container.appendChild(renderNode(root));
}

function collectAdvancedFilters() {
  const filter_tag = $("#new-job-tag").value || null;
  const screening_filters = {};
  for (const field of state.adminScreeningSchema) {
    if (field.type === "bool") {
      const v = $(`#jf-tag-${field.key}`)?.value;
      if (v === "true") screening_filters[field.key] = true;
      else if (v === "false") screening_filters[field.key] = false;
    } else if (field.type === "choice" || field.type === "multi_choice") {
      const v = $(`#jf-tag-${field.key}`)?.value;
      if (v) screening_filters[field.key] = field.type === "multi_choice" ? [v] : v;
    } else if (field.type === "number") {
      const minRaw = $(`#jf-tag-${field.key}-min`)?.value;
      const maxRaw = $(`#jf-tag-${field.key}-max`)?.value;
      const cond = {};
      if (minRaw !== undefined && minRaw !== "") cond.min = Number(minRaw);
      if (maxRaw !== undefined && maxRaw !== "") cond.max = Number(maxRaw);
      if (Object.keys(cond).length) screening_filters[field.key] = cond;
    }
  }
  const parseOptInt = (sel) => {
    const raw = $(sel)?.value;
    return raw !== undefined && raw !== "" ? Number(raw) : null;
  };
  return {
    filter_tag,
    screening_consensus: $("#new-job-screening-consensus")?.value || "majority",
    min_screeners: parseOptInt("#jf-min-screeners"),
    max_screeners: parseOptInt("#jf-max-screeners"),
    min_annotators: parseOptInt("#jf-min-annotators"),
    max_annotators: parseOptInt("#jf-max-annotators"),
    screening_filters: Object.keys(screening_filters).length ? screening_filters : null,
  };
}

function renderAdminScreeningFilters(schema) {
  state.adminScreeningSchema = schema || [];
  const box = $("#new-job-screening-filters");
  if (!state.adminScreeningSchema.length) {
    box.innerHTML = "";
    return;
  }
  box.innerHTML = state.adminScreeningSchema
    .map((f) => {
      const label = f.label || f.key;
      if (f.type === "bool") {
        return `<label class="field-col"><span>${label}</span>
          <select id="jf-tag-${f.key}" data-job-filter>
            <option value="">Any</option>
            <option value="true">Yes</option>
            <option value="false">No</option>
          </select></label>`;
      }
      if (f.type === "choice" || f.type === "multi_choice") {
        const opts = (f.options || [])
          .map((o) => `<option value="${o}">${o}</option>`)
          .join("");
        return `<label class="field-col"><span>${label}</span>
          <select id="jf-tag-${f.key}" data-job-filter>
            <option value="">Any</option>${opts}
          </select></label>`;
      }
      if (f.type === "number") {
        return `<div class="field-col"><span>${label}</span>
          <div class="num-range-row">
            <input id="jf-tag-${f.key}-min" type="number" step="any" placeholder="Min" data-job-filter />
            <input id="jf-tag-${f.key}-max" type="number" step="any" placeholder="Max" data-job-filter />
          </div></div>`;
      }
      return "";
    })
    .join("");

  box.querySelectorAll("[data-job-filter]").forEach((el) => {
    el.addEventListener("change", applyAdvancedFiltersToTree);
    if (el.tagName === "INPUT") el.addEventListener("input", applyAdvancedFiltersToTree);
  });
}

function renderPreviewPayload(res) {
  const countEl = $("#job-preview-count");
  const gridEl = $("#job-preview-grid");
  const createBtn = $("#btn-create-job");
  const matched = res.matched_count || 0;
  const total = res.total_samples || 0;
  countEl.textContent = `${matched} / ${total} images selected`;
  countEl.className = `badge ${matched > 0 ? "badge-ok" : "badge-empty"}`;
  createBtn.disabled = matched === 0;

  if (!matched) {
    gridEl.innerHTML = `<div class="muted">No images selected.</div>`;
    return;
  }
  const extra = matched - res.samples.length;
  gridEl.innerHTML =
    res.samples
      .map(
        (s) => `
        <div class="preview-thumb" title="${s.folder === "." ? s.filename : `${s.folder}/${s.filename}`}">
          <img src="/api/samples/${s.id}/image" alt="${s.filename}" loading="lazy" />
          <span class="preview-thumb-name">${s.filename}</span>
        </div>`
      )
      .join("") +
    (extra > 0
      ? `<div class="preview-thumb" style="justify-content:center;align-items:center;"><span class="muted">+${extra} more</span></div>`
      : "");
}

function hasActiveAdvancedFilters() {
  const f = collectAdvancedFilters();
  return Boolean(
    f.filter_tag ||
      f.min_screeners !== null ||
      f.max_screeners !== null ||
      f.min_annotators !== null ||
      f.max_annotators !== null ||
      f.screening_filters
  );
}

function setManualFilterOverride(active) {
  const el = $("#job-filter-override-badge");
  if (el) el.classList.toggle("hidden", !active);
}

async function applyAdvancedFiltersToTree() {
  setManualFilterOverride(false);
  const filters = collectAdvancedFilters();
  try {
    const res = await api("/api/admin/samples/preview", {
      method: "POST",
      body: JSON.stringify({ ...filters, sample_ids: null, limit: 24 }),
    });
    const nextIds = new Set(res.matched_ids || []);
    // Preserve any locked images when editing an existing job
    state.adminLockedSampleIds.forEach((id) => nextIds.add(id));
    state.adminSelectedIds = nextIds;
    renderFolderTree();
    if (nextIds.size !== (res.matched_ids || []).length) {
      await refreshJobPreview();
    } else {
      renderPreviewPayload(res);
    }
  } catch (err) {
    $("#job-preview-count").textContent = "Preview failed";
    $("#job-preview-count").className = "badge badge-empty";
    $("#job-preview-grid").innerHTML = `<div class="muted">${err.message}</div>`;
  }
}

async function refreshJobPreview() {
  try {
    const res = await api("/api/admin/samples/preview", {
      method: "POST",
      body: JSON.stringify({
        sample_ids: Array.from(state.adminSelectedIds),
        limit: 24,
      }),
    });
    renderPreviewPayload(res);
  } catch (err) {
    $("#job-preview-count").textContent = "Preview failed";
    $("#job-preview-count").className = "badge badge-empty";
    $("#job-preview-grid").innerHTML = `<div class="muted">${err.message}</div>`;
  }
}

$("#new-job-tag").addEventListener("change", applyAdvancedFiltersToTree);
$("#new-job-screening-consensus").addEventListener("change", applyAdvancedFiltersToTree);
["#jf-min-screeners", "#jf-max-screeners", "#jf-min-annotators", "#jf-max-annotators"].forEach((sel) => {
  $(sel).addEventListener("input", applyAdvancedFiltersToTree);
});
$("#btn-tree-select-all").onclick = () => {
  state.adminSelectedIds = new Set(state.adminTreeSamples.map((s) => s.id));
  setManualFilterOverride(hasActiveAdvancedFilters());
  renderFolderTree();
  refreshJobPreview();
};
$("#btn-tree-clear").onclick = () => {
  state.adminSelectedIds = new Set(state.adminLockedSampleIds);
  setManualFilterOverride(hasActiveAdvancedFilters());
  renderFolderTree();
  refreshJobPreview();
};
$("#btn-tree-expand").onclick = () => {
  const root = buildFolderTreeData(state.adminTreeSamples);
  state.adminExpandedFolders = new Set(getAllFolderPaths(root));
  renderFolderTree();
};
$("#btn-tree-collapse").onclick = () => {
  state.adminExpandedFolders = new Set(["."]);
  renderFolderTree();
};
$("#btn-reset-job-filters").onclick = () => {
  state.adminSelectedIds = new Set(state.adminTreeSamples.map((s) => s.id));
  $("#new-job-tag").value = "";
  $("#new-job-screening-consensus").value = "majority";
  ["#jf-min-screeners", "#jf-max-screeners", "#jf-min-annotators", "#jf-max-annotators"].forEach((sel) => {
    $(sel).value = "";
  });
  $$("#new-job-screening-filters [data-job-filter]").forEach((el) => {
    el.value = "";
  });
  setManualFilterOverride(false);
  renderFolderTree();
  refreshJobPreview();
};

function renderAdminModelPicker(selectedModels = []) {
  const task = $("#new-job-task").value;
  const wrap = $("#new-job-models-wrap");
  const picker = $("#new-job-models");
  if (task !== "bbox" && task !== "segm") {
    wrap.classList.add("hidden");
    picker.innerHTML = "";
    return;
  }
  const available = state.adminModelEntities[task] || [];
  wrap.classList.remove("hidden");
  if (!available.length) {
    picker.innerHTML = `<span class="muted">No registered model fields for ${task}. Register one in FiftyOne via 'MAT: Register Entity Field'.</span>`;
    return;
  }
  const selSet = new Set(selectedModels || []);
  picker.innerHTML = available
    .map(
      (m) =>
        `<button type="button" class="choice-btn ${selSet.has(m) ? "active" : ""}" data-assign-model="${m}">${m}</button>`
    )
    .join("");
  picker.querySelectorAll("[data-assign-model]").forEach((btn) => {
    btn.onclick = () => btn.classList.toggle("active");
  });
}

$("#new-job-task").addEventListener("change", () => renderAdminModelPicker([]));

function resetJobFormToCreate() {
  state.editingJobId = null;
  state.adminLockedSampleIds = new Set();
  state.adminLockedEntityIds = new Set();
  setManualFilterOverride(false);
  $("#admin-job-form-title").textContent = "Create Job";
  $("#btn-cancel-edit-job").classList.add("hidden");
  $("#btn-create-job").textContent = "Create Job";
  $("#new-job-name").value = "";
  $("#new-job-task").disabled = false;
  $("#new-job-session").disabled = false;
  $("#new-job-session").value = "";
  $$("#new-job-users [data-assign-user]").forEach((btn) => {
    btn.classList.remove("active", "locked");
    btn.disabled = false;
    btn.textContent = btn.dataset.assignUser;
    btn.title = "";
  });
  $$("#new-job-reviewers [data-assign-reviewer]").forEach((btn) => {
    btn.classList.remove("active");
  });
  renderAdminModelPicker([]);
  state.adminSelectedIds = new Set(state.adminTreeSamples.map((s) => s.id));
  renderFolderTree();
  refreshJobPreview();
}

async function startEditJob(jobId) {
  try {
    const details = await api(`/api/admin/jobs/${jobId}`);
    const job = details.job;
    state.editingJobId = job.job_id;
    state.adminLockedSampleIds = new Set(details.locked_sample_ids || []);
    state.adminLockedEntityIds = new Set(details.locked_entity_ids || []);

    $("#admin-job-form-title").textContent = `Edit Job: ${job.name}`;
    $("#btn-cancel-edit-job").classList.remove("hidden");
    $("#btn-create-job").textContent = "Save Job Changes";
    $("#new-job-name").value = job.name;
    $("#new-job-task").value = job.task_type;
    $("#new-job-task").disabled = true;
    $("#new-job-session").value = job.session_id || "";
    $("#new-job-session").disabled = true;

    // Reset secondary filters so tree checkboxes match the exact job sample set
    $("#new-job-tag").value = "";
    $("#new-job-screening-consensus").value = "majority";
    ["#jf-min-screeners", "#jf-max-screeners", "#jf-min-annotators", "#jf-max-annotators"].forEach((sel) => {
      $(sel).value = "";
    });
    $$("#new-job-screening-filters [data-job-filter]").forEach((el) => {
      el.value = "";
    });

    const assignedSet = new Set(job.entity_ids || []);
    const reviewerSet = new Set(job.reviewer_ids || []);
    $$("#new-job-users [data-assign-user]").forEach((btn) => {
      const uname = btn.dataset.assignUser;
      const isAssigned = assignedSet.has(uname);
      const isLocked = state.adminLockedEntityIds.has(uname);
      btn.classList.toggle("active", isAssigned);
      btn.classList.toggle("locked", isLocked);
      btn.disabled = isLocked;
      btn.textContent = isLocked ? `${uname} 🔒` : uname;
      btn.title = isLocked ? "User already has completed work in this job and cannot be removed" : "";
    });
    $$("#new-job-reviewers [data-assign-reviewer]").forEach((btn) => {
      btn.classList.toggle("active", reviewerSet.has(btn.dataset.assignReviewer));
    });
    renderAdminModelPicker(job.autolabel_models || []);

    state.adminSelectedIds = new Set(details.sample_ids || []);
    setManualFilterOverride(false);
    const root = buildFolderTreeData(state.adminTreeSamples);
    state.adminExpandedFolders = new Set(getAllFolderPaths(root));
    renderFolderTree();
    refreshJobPreview();
    $("#admin-job-form-card").scrollIntoView({ behavior: "smooth", block: "start" });
  } catch (err) {
    toast(err.message, "error");
  }
}

$("#btn-cancel-edit-job").onclick = resetJobFormToCreate;

async function openAdminView() {
  showView("admin");
  showAdminTab(state.adminTab);
  const [usersData, jobsData, schemaData, filtersData, sessionsData] = await Promise.all([
    api("/api/admin/users"),
    api("/api/admin/jobs"),
    api("/api/admin/schema"),
    api("/api/admin/filters"),
    api("/api/admin/sessions"),
  ]);

  // Populate Session dropdown & Sessions table
  const sessions = sessionsData.sessions || [];
  const sessSel = $("#new-job-session");
  sessSel.innerHTML =
    `<option value="">No session (default)</option>` +
    sessions
      .map(
        (s) =>
          `<option value="${s.session_id}">${s.session_id}${s.name && s.name !== s.session_id ? ` — ${s.name}` : ""}</option>`
      )
      .join("");

  $("#admin-sessions-list").innerHTML = sessions.length
    ? `
    <table>
      <thead><tr><th>Session ID</th><th>Name</th><th>Description</th><th>Action</th></tr></thead>
      <tbody>
        ${sessions
          .map(
            (s) => `<tr>
              <td><code>${s.session_id}</code></td>
              <td>${s.name || ""}</td>
              <td class="muted">${s.description || "—"}</td>
              <td><button type="button" class="btn btn-danger btn-sm" data-del-session="${s.session_id}">Delete</button></td>
            </tr>`
          )
          .join("")}
      </tbody>
    </table>`
    : `<div class="muted">No sessions defined yet.</div>`;

  $$("[data-del-session]").forEach((btn) => {
    btn.onclick = async () => {
      const sid = btn.dataset.delSession;
      try {
        await api(`/api/admin/sessions/${sid}`, { method: "DELETE" });
        toast(`Deleted session ${sid}`, "success");
        openAdminView();
      } catch (err) {
        toast(err.message, "error");
      }
    };
  });

  // Populate collapsible folder & image hierarchy tree (all selected by default)
  state.adminTreeSamples = filtersData.tree_samples || [];
  state.adminSelectedIds = new Set(state.adminTreeSamples.map((s) => s.id));
  state.adminExpandedFolders = new Set(["."]);
  renderFolderTree();

  // Populate FiftyOne tag dropdown
  const tagSel = $("#new-job-tag");
  tagSel.innerHTML =
    `<option value="">All tags (${filtersData.total_samples})</option>` +
    (filtersData.tags || [])
      .map((t) => `<option value="${t.tag}">${t.tag} (${t.count})</option>`)
      .join("");

  // Populate dynamic screening filter controls & refresh live preview
  state.adminModelEntities = filtersData.model_entities || { bbox: [], segm: [] };
  renderAdminModelPicker([]);
  renderAdminScreeningFilters(filtersData.screening_schema || []);
  refreshJobPreview();

  // Populate user & reviewer toggle pills for job assignment
  const userPicker = $("#new-job-users");
  const revPicker = $("#new-job-reviewers");
  const activeUsers = (usersData.users || []).filter((u) => u.active);
  userPicker.innerHTML = activeUsers.length
    ? activeUsers
        .map(
          (u) =>
            `<button type="button" class="choice-btn" data-assign-user="${u.username}">${u.username}</button>`
        )
        .join("")
    : `<span class="muted">Create users first to assign jobs.</span>`;
  userPicker.querySelectorAll("[data-assign-user]").forEach((btn) => {
    btn.onclick = () => btn.classList.toggle("active");
  });
  revPicker.innerHTML = activeUsers.length
    ? activeUsers
        .map(
          (u) =>
            `<button type="button" class="choice-btn" data-assign-reviewer="${u.username}">${u.username}</button>`
        )
        .join("")
    : `<span class="muted">No users available.</span>`;
  revPicker.querySelectorAll("[data-assign-reviewer]").forEach((btn) => {
    btn.onclick = () => btn.classList.toggle("active");
  });

  $("#admin-users-list").innerHTML = `
    <table>
      <thead><tr><th>Username</th><th>Role</th><th>Status</th><th>Action</th></tr></thead>
      <tbody>
        ${usersData.users
          .map(
            (u) => `<tr>
              <td>${u.username}</td>
              <td>${u.role}</td>
              <td>${u.active ? "Active" : "Disabled"}</td>
              <td>
                <button class="btn btn-ghost btn-sm" data-toggle-user="${u.username}" data-active="${u.active}">
                  ${u.active ? "Disable" : "Enable"}
                </button>
              </td>
            </tr>`
          )
          .join("")}
      </tbody>
    </table>`;

  $$("[data-toggle-user]").forEach((btn) => {
    btn.onclick = async () => {
      await api(`/api/admin/users/${btn.dataset.toggleUser}`, {
        method: "PATCH",
        body: JSON.stringify({ active: btn.dataset.active !== "true" }),
      });
      toast(`Updated user ${btn.dataset.toggleUser}`, "success");
      openAdminView();
    };
  });

  $("#admin-jobs-list").innerHTML = jobsData.jobs.length
    ? `
    <table>
      <thead><tr><th>Job</th><th>Task</th><th>Images</th><th>Progress</th><th>Action</th></tr></thead>
      <tbody>
        ${jobsData.jobs
          .map((j) => {
            const prog = Object.entries(j.progress || {})
              .map(([k, v]) => `${k}: ${v}/${j.total_samples}`)
              .join(", ");
            const totalDone = Object.values(j.progress || {}).reduce((a, b) => a + b, 0);
            return `<tr>
              <td>${j.name}${j.session_id ? ` <span class="badge">S${j.session_id}</span>` : ""}</td>
              <td><span class="badge badge-${j.task_type}">${j.task_type}</span></td>
              <td>${j.total_samples}</td>
              <td>${prog}</td>
              <td style="display:flex;gap:6px;">
                <button type="button" class="btn btn-ghost btn-sm" data-edit-job="${j.job_id}">Edit</button>
                <button type="button" class="btn btn-danger btn-sm" data-delete-job="${j.job_id}" data-job-name="${j.name.replace(/"/g, "&quot;")}" data-job-done="${totalDone}">Delete</button>
              </td>
            </tr>`;
          })
          .join("")}
      </tbody>
    </table>`
    : `<div class="muted">No jobs created yet.</div>`;

  $$("[data-edit-job]").forEach((btn) => {
    btn.onclick = () => startEditJob(btn.dataset.editJob);
  });
  $$("[data-delete-job]").forEach((btn) => {
    btn.onclick = async () => {
      const jid = btn.dataset.deleteJob;
      const jname = btn.dataset.jobName;
      const doneCnt = Number(btn.dataset.jobDone || 0);
      const warnExtra = doneCnt > 0 ? `\n\nWARNING: This job has ${doneCnt} completed image submission(s).` : "";
      const ok = window.confirm(
        `Delete job "${jname}"?${warnExtra}\n\nThis will permanently delete this job's annotations/screening for its assigned users & session on these images, plus its review comments. Other jobs/tasks/sessions are not affected.`
      );
      if (!ok) return;
      try {
        await api(`/api/admin/jobs/${jid}`, { method: "DELETE" });
        toast(`Deleted job "${jname}"`, "success");
        if (state.editingJobId === jid) state.editingJobId = null;
        openAdminView();
      } catch (err) {
        toast(err.message, "error");
      }
    };
  });

  if (state.editingJobId) {
    resetJobFormToCreate();
  }

  $("#admin-project-schema").textContent = JSON.stringify(schemaData, null, 2);
}

$("#admin-create-session").addEventListener("submit", async (e) => {
  e.preventDefault();
  try {
    await api("/api/admin/sessions", {
      method: "POST",
      body: JSON.stringify({
        session_id: $("#new-session-id").value.trim(),
        name: $("#new-session-name").value.trim(),
        description: $("#new-session-desc").value.trim(),
      }),
    });
    $("#new-session-id").value = "";
    $("#new-session-name").value = "";
    $("#new-session-desc").value = "";
    toast("Session created", "success");
    openAdminView();
  } catch (err) {
    toast(err.message, "error");
  }
});

$("#admin-create-user").addEventListener("submit", async (e) => {
  e.preventDefault();
  try {
    await api("/api/admin/users", {
      method: "POST",
      body: JSON.stringify({
        username: $("#new-user-name").value.trim(),
        password: $("#new-user-pass").value,
        role: $("#new-user-role").value,
      }),
    });
    $("#new-user-name").value = "";
    $("#new-user-pass").value = "";
    toast("User created", "success");
    openAdminView();
  } catch (err) {
    toast(err.message, "error");
  }
});

$("#admin-create-job").addEventListener("submit", async (e) => {
  e.preventDefault();
  try {
    const entityIds = $$("#new-job-users [data-assign-user].active").map(
      (btn) => btn.dataset.assignUser
    );
    const reviewerIds = $$("#new-job-reviewers [data-assign-reviewer].active").map(
      (btn) => btn.dataset.assignReviewer
    );
    const autolabelModels = $$("#new-job-models [data-assign-model].active").map(
      (btn) => btn.dataset.assignModel
    );
    if (!entityIds.length) {
      toast("Select at least one user to assign.", "error");
      return;
    }
    const selectedSampleIds = Array.from(state.adminSelectedIds);
    if (state.editingJobId) {
      await api(`/api/admin/jobs/${state.editingJobId}`, {
        method: "PATCH",
        body: JSON.stringify({
          name: $("#new-job-name").value.trim(),
          entity_ids: entityIds,
          reviewer_ids: reviewerIds,
          autolabel_models: autolabelModels,
          sample_ids: selectedSampleIds,
        }),
      });
      toast("Job updated", "success");
      state.editingJobId = null;
      openAdminView();
    } else {
      await api("/api/admin/jobs", {
        method: "POST",
        body: JSON.stringify({
          name: $("#new-job-name").value.trim(),
          task_type: $("#new-job-task").value,
          entity_ids: entityIds,
          reviewer_ids: reviewerIds,
          autolabel_models: autolabelModels,
          session_id: $("#new-job-session").value.trim() || null,
          sample_ids: selectedSampleIds,
        }),
      });
      $("#new-job-name").value = "";
      toast("Job created", "success");
      openAdminView();
    }
  } catch (err) {
    toast(err.message, "error");
  }
});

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
    canvas.setTask(state.activeJob.task_type, state.activeClass, state.classes);
    canvas.setMode(state.canvasMode);
    renderActiveClassSelect();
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
  canvas.setTask(canvasTask, "", []);
  canvas.setReadOnly(true);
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
  if (state.canvasMode === "inspect") {
    $("#ws-hint").textContent =
      "Inspect Mode: Drag to pan • Wheel: zoom • Double-click: reset 100% • Click shape: inspect/reclassify • I: switch to Annotate";
    return;
  }
  const isSegm = state.activeJob.task_type === "segm";
  $("#ws-hint").textContent = isSegm
    ? "Click: add point (green closes) • Right-click: remove point • Drag dot: move • Click edge: insert • Click shape: review/reclassify • Wheel: zoom • Space/Middle-drag: pan • I: Inspect"
    : "Drag: draw box (Shift+drag inside box) • Click box: review/reclassify • Wheel: zoom • Space/Middle-drag: pan • I: Inspect • Del: delete";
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
        <div class="instance-card ${isSelected ? "active" : ""}" data-inst-idx="${idx}">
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

function renderScreeningForm() {
  const container = $("#screening-fields");
  container.innerHTML = "";
  for (const field of state.screeningSchema) {
    const wrap = document.createElement("div");
    wrap.className = "screening-field";
    const lbl = document.createElement("label");
    lbl.textContent = field.label || field.key;
    wrap.appendChild(lbl);

    const curVal =
      state.screeningValues[field.key] !== undefined
        ? state.screeningValues[field.key]
        : field.default;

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
  try {
    await api(`/api/jobs/${state.activeJob.job_id}/samples/${sample.id}/screening`, {
      method: "PUT",
      body: JSON.stringify({ values: state.screeningValues, completed: true }),
    });
    sample.completed = true;
    sample.screening = { ...state.screeningValues };
    toast("Quality screening saved", "success");
    if (state.activeSampleIdx + 1 < list.length) state.activeSampleIdx += 1;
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
