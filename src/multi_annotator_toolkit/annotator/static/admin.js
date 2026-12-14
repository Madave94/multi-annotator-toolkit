// Admin View: Jobs & Progress, Folder Tree, Advanced Filters, Sessions, Users, Project Schema

export function initAdmin({ state, $, $$, api, toast, showView }) {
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

      if (expanded) {
        const childrenBox = document.createElement("div");
        childrenBox.className = "tree-children";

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
      }
      return wrap;
    }

    container.appendChild(renderNode(root));
  }

  function collectAdvancedFilters() {
    const filter_tags = $$("#new-job-tags [data-filter-tag].active").map(
      (btn) => btn.dataset.filterTag
    );
    const filter_tags_mode = $("#new-job-tags-mode")?.value || "all";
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
      filter_tags: filter_tags.length ? filter_tags : null,
      filter_tags_mode,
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

  let lastPreviewPayload = null;

  function renderPreviewGrid() {
    const gridEl = $("#job-preview-grid");
    const detailsEl = $("#job-preview-details");
    if (detailsEl && !detailsEl.open) {
      gridEl.innerHTML = "";
      return;
    }
    const res = lastPreviewPayload;
    const matched = res?.matched_count || 0;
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
            <img src="/api/samples/${s.id}/image?thumb=160" alt="${s.filename}" loading="lazy" />
            <span class="preview-thumb-name">${s.filename}</span>
          </div>`
        )
        .join("") +
      (extra > 0
        ? `<div class="preview-thumb" style="justify-content:center;align-items:center;"><span class="muted">+${extra} more</span></div>`
        : "");
  }

  $("#job-preview-details")?.addEventListener("toggle", renderPreviewGrid);

  function renderPreviewPayload(res) {
    lastPreviewPayload = res;
    const countEl = $("#job-preview-count");
    const createBtn = $("#btn-create-job");
    const matched = res.matched_count || 0;
    const total = res.total_samples || 0;
    countEl.textContent = `${matched} / ${total} images selected`;
    countEl.className = `badge ${matched > 0 ? "badge-ok" : "badge-empty"}`;
    createBtn.disabled = matched === 0;
    renderPreviewGrid();
  }

  function hasActiveAdvancedFilters() {
    const f = collectAdvancedFilters();
    return Boolean(
      (f.filter_tags && f.filter_tags.length > 0) ||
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

  $("#new-job-tags-mode").addEventListener("change", () => {
    if ($$("#new-job-tags [data-filter-tag].active").length > 0) {
      applyAdvancedFiltersToTree();
    }
  });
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
    $$("#new-job-tags [data-filter-tag]").forEach((btn) => btn.classList.remove("active"));
    $("#new-job-tags-mode").value = "all";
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

      $$("#new-job-tags [data-filter-tag]").forEach((btn) => btn.classList.remove("active"));
      $("#new-job-tags-mode").value = "all";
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

    state.adminTreeSamples = filtersData.tree_samples || [];
    state.adminSelectedIds = new Set(state.adminTreeSamples.map((s) => s.id));
    state.adminExpandedFolders = new Set(["."]);
    renderFolderTree();

    const tagPicker = $("#new-job-tags");
    const tagsList = filtersData.tags || [];
    tagPicker.innerHTML = tagsList.length
      ? tagsList
          .map(
            (t) =>
              `<button type="button" class="choice-btn" data-filter-tag="${t.tag}">${t.tag} (${t.count})</button>`
          )
          .join("")
      : `<span class="muted">No sample tags in FiftyOne yet.</span>`;
    $$("#new-job-tags [data-filter-tag]").forEach((btn) => {
      btn.onclick = () => {
        btn.classList.toggle("active");
        applyAdvancedFiltersToTree();
      };
    });
    $("#new-job-tags-mode").value = "all";

    state.adminModelEntities = filtersData.model_entities || { bbox: [], segm: [] };
    renderAdminModelPicker([]);
    renderAdminScreeningFilters(filtersData.screening_schema || []);
    refreshJobPreview();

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
                <td style="display:flex;gap:6px;flex-wrap:wrap;">
                  <button type="button" class="btn btn-ghost btn-sm" data-edit-job="${j.job_id}">Edit</button>
                  <a class="btn btn-ghost btn-sm" href="/api/admin/jobs/${j.job_id}/export?completed_only=true" download title="Export completed entries for this job (JSON only)">Export Done</a>
                  <a class="btn btn-ghost btn-sm" href="/api/admin/jobs/${j.job_id}/export?completed_only=false" download title="Export all saved entries for this job (JSON only)">Export All</a>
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

  return { openAdminView };
}
