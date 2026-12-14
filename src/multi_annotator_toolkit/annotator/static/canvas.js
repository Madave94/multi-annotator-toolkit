/**
 * Modular HTML5 Canvas for single-task BBox OR Polygon annotation.
 * Uses detvision_pipeline's cursor-pivoted nearest-neighbor zoom/pan,
 * polygon vertex/edge editing ergonomics, click/suppressNextClick handling,
 * and unified review/delete popover.
 */

const STATUS_STYLES = {
  human:           { stroke: "#22c55e", fill: "rgba(34, 197, 94, 0.28)",  dashed: false, label: "Human" },
  auto_accepted:   { stroke: "#14b8a6", fill: "rgba(20, 184, 166, 0.28)", dashed: false, label: "Accepted" },
  auto_edited:     { stroke: "#f97316", fill: "rgba(249, 115, 22, 0.28)", dashed: false, label: "Edited" },
  auto_unverified: { stroke: "#ef4444", fill: "rgba(239, 68, 68, 0.28)",  dashed: true,  label: "Unverified" },
};

// High-contrast fallback palette for classes without an explicit color in project.yaml
export const CLASS_COLOR_PALETTE = [
  "#22c55e", // vivid green
  "#38bdf8", // sky blue
  "#f59e0b", // amber
  "#e879f9", // magenta
  "#ef4444", // coral red
  "#14b8a6", // teal
  "#a78bfa", // violet
  "#facc15", // gold
  "#fb7185", // rose
  "#84cc16", // lime
  "#60a5fa", // periwinkle
  "#fb923c", // orange
];

export function resolveClassColor(label, classes = [], classColors = {}) {
  if (classColors && typeof classColors[label] === "string" && classColors[label]) {
    return classColors[label];
  }
  const idx = Array.isArray(classes) ? classes.indexOf(label) : -1;
  if (idx >= 0) {
    return CLASS_COLOR_PALETTE[idx % CLASS_COLOR_PALETTE.length];
  }
  let h = 0;
  for (let i = 0; i < String(label).length; i++) {
    h = (h * 31 + String(label).charCodeAt(i)) >>> 0;
  }
  return CLASS_COLOR_PALETTE[h % CLASS_COLOR_PALETTE.length];
}

function hexToRgba(hex, alpha = 0.22) {
  const clean = String(hex || "").replace("#", "");
  if (clean.length !== 6) return `rgba(34, 197, 94, ${alpha})`;
  const r = parseInt(clean.slice(0, 2), 16);
  const g = parseInt(clean.slice(2, 4), 16);
  const b = parseInt(clean.slice(4, 6), 16);
  return `rgba(${r}, ${g}, ${b}, ${alpha})`;
}

const MIN_ZOOM = 1.0;
const MAX_ZOOM = 25.0;

export class AnnotationCanvas {
  constructor(canvasEl, popoverEl, { onChange, onSelectChange, onZoomChange, onMessage, onHistoryChange } = {}) {
    this.canvas = canvasEl;
    this.ctx = canvasEl.getContext("2d");
    this.popover = popoverEl;
    this.onChange = onChange;
    this.onSelectChange = onSelectChange;
    this.onZoomChange = onZoomChange;
    this.onMessage = onMessage;
    this.onHistoryChange = onHistoryChange;

    this.taskType = "bbox"; // "bbox" | "segm"
    this.mode = "annotate"; // "annotate" | "inspect"
    this.readOnly = false;
    this.classes = ["object"];
    this.classColors = {};
    this.activeClass = "object";
    this.items = [];
    this.history = [];
    this.selectedIdx = null;
    this.reviewingIdx = null;

    // Polygon drawing & editing state
    this.activePoly = [];
    this.hoverPoint = null;
    this.draggingVertex = null; // { itemIdx, ptIdx }
    this.hoveredVertex = null;  // { itemIdx, ptIdx }
    this.hoveredEdge = null;    // { itemIdx, insertIdx, point: [nx, ny] }

    // BBox drawing state
    this.dragBoxStart = null;
    this.dragBoxCur = null;

    // Viewport state (nearest-neighbor cursor-pivoted zoom & pan)
    this.img = null;
    this.zoom = 1.0;
    this.fitScale = 1.0;
    this.panX = 0;
    this.panY = 0;
    this.spaceDown = false;
    this.isPanning = false;
    this.panStart = null;
    this.panOrigin = null;
    this.suppressNextClick = false;

    this._bindEvents();
  }

  setTask(taskType, activeClass, classes = null, classColors = null) {
    this.taskType = taskType;
    if (Array.isArray(classes) && classes.length) {
      this.classes = classes.slice();
    }
    if (classColors && typeof classColors === "object") {
      this.classColors = { ...classColors };
    }
    this.activeClass = activeClass || this.classes[0] || "object";
    this._resetInteractionState();
    this.hidePopover();
  }

  getClassColor(label) {
    return resolveClassColor(label, this.classes, this.classColors);
  }

  setReadOnly(flag) {
    this.readOnly = Boolean(flag);
    if (this.readOnly) {
      this.setMode("inspect");
      this.hidePopover();
    }
  }

  setMode(mode) {
    this.mode = mode === "inspect" ? "inspect" : "annotate";
    this.activePoly = [];
    this.hoverPoint = null;
    this.draggingVertex = null;
    this.hoveredVertex = null;
    this.hoveredEdge = null;
    this.dragBoxStart = null;
    this.dragBoxCur = null;
    this.canvas.style.cursor =
      this.mode === "inspect"
        ? this.readOnly || this.taskType === "screening"
          ? "grab"
          : "default"
        : "crosshair";
    this.draw();
  }

  setActiveClass(cls) {
    this.activeClass = cls;
  }

  _resetInteractionState() {
    this.activePoly = [];
    this.hoverPoint = null;
    this.draggingVertex = null;
    this.hoveredVertex = null;
    this.hoveredEdge = null;
    this.dragBoxStart = null;
    this.dragBoxCur = null;
    this.selectedIdx = null;
    this.reviewingIdx = null;
    this.suppressNextClick = false;
  }

  load(imgSrc, items) {
    this.items = JSON.parse(JSON.stringify(items || []));
    this.history = [];
    this._resetInteractionState();
    this.hidePopover();
    this.onSelectChange?.(null);
    this.onHistoryChange?.(0);

    const img = new Image();
    img.onload = () => {
      this.img = img;
      this.resetView();
    };
    img.src = imgSrc;
  }

  _pushHistory() {
    this.history.push(JSON.parse(JSON.stringify(this.items)));
    if (this.history.length > 30) this.history.shift();
    this.onHistoryChange?.(this.history.length);
  }

  undo() {
    if (this.taskType === "segm" && this.activePoly.length > 0) {
      this.activePoly.pop();
      if (this.activePoly.length === 0) this.hoverPoint = null;
      this.draw();
      return true;
    }
    if (!this.history.length) return false;
    this.items = this.history.pop();
    this.selectedIdx = null;
    this.hidePopover();
    this.onSelectChange?.(null);
    this.onHistoryChange?.(this.history.length);
    this.onChange?.(this.items);
    this.draw();
    return true;
  }

  _syncCanvasSize() {
    const rect = this.canvas.parentElement.getBoundingClientRect();
    if (rect.width > 0 && rect.height > 0) {
      this.canvas.width = Math.round(rect.width);
      this.canvas.height = Math.round(rect.height);
    }
  }

  _currentScale() {
    return this.fitScale * this.zoom;
  }

  resetView() {
    if (!this.img) return;
    this._syncCanvasSize();
    this.fitScale = Math.min(
      this.canvas.width / this.img.naturalWidth,
      this.canvas.height / this.img.naturalHeight
    );
    this.zoom = 1.0;
    this.panX = (this.canvas.width - this.img.naturalWidth * this.fitScale) / 2;
    this.panY = (this.canvas.height - this.img.naturalHeight * this.fitScale) / 2;
    this.onZoomChange?.(this.zoom);
    this.draw();
  }

  handleResize() {
    if (!this.img || this.canvas.classList.contains("hidden")) return;
    if (this.zoom <= 1.001) {
      this.resetView();
    } else {
      this._syncCanvasSize();
      this.draw();
    }
  }

  selectItem(idx) {
    if (idx === null || idx < 0 || idx >= this.items.length) {
      this.selectedIdx = null;
    } else {
      this.selectedIdx = idx;
    }
    this.hidePopover();
    this.onSelectChange?.(this.selectedIdx);
    this.draw();
  }

  setItemClass(idx, newLabel) {
    const it = this.items[idx];
    if (!it || it.label === newLabel) return;
    this._pushHistory();
    it.label = newLabel;
    this._markEditedIfAuto(idx);
    this.onChange?.(this.items);
    this.draw();
  }

  acceptItem(idx) {
    const it = this.items[idx];
    if (!it || it.status !== "auto_unverified") return;
    this._pushHistory();
    it.status = "auto_accepted";
    this.hidePopover();
    this.onChange?.(this.items);
    this.draw();
  }

  deleteItem(idx) {
    if (idx === null || idx < 0 || idx >= this.items.length) return;
    this._pushHistory();
    this.items.splice(idx, 1);
    if (this.selectedIdx === idx) this.selectedIdx = null;
    else if (this.selectedIdx !== null && this.selectedIdx > idx) this.selectedIdx -= 1;
    this.hidePopover();
    this.onSelectChange?.(this.selectedIdx);
    this.onChange?.(this.items);
    this.draw();
  }

  setZoomAt(newZoom, pivotX, pivotY) {
    if (!this.img) return this.zoom;
    const clamped = Math.min(MAX_ZOOM, Math.max(MIN_ZOOM, newZoom));
    const oldScale = this._currentScale();
    const imgX = (pivotX - this.panX) / oldScale;
    const imgY = (pivotY - this.panY) / oldScale;
    this.zoom = clamped;
    const newScale = this._currentScale();
    this.panX = pivotX - imgX * newScale;
    this.panY = pivotY - imgY * newScale;
    this.onZoomChange?.(this.zoom);
    this.draw();
    return this.zoom;
  }

  zoomBy(factor) {
    return this.setZoomAt(
      this.zoom * factor,
      this.canvas.width / 2,
      this.canvas.height / 2
    );
  }

  _getCanvasPoint(evt) {
    const rect = this.canvas.getBoundingClientRect();
    return [evt.clientX - rect.left, evt.clientY - rect.top];
  }

  _normToScreen(nx, ny) {
    const s = this._currentScale();
    return [
      this.panX + nx * this.img.naturalWidth * s,
      this.panY + ny * this.img.naturalHeight * s,
    ];
  }

  _screenToNorm(cx, cy) {
    const s = this._currentScale();
    const nx = (cx - this.panX) / (this.img.naturalWidth * s);
    const ny = (cy - this.panY) / (this.img.naturalHeight * s);
    return [Math.min(1, Math.max(0, nx)), Math.min(1, Math.max(0, ny))];
  }

  _markEditedIfAuto(idx) {
    const it = this.items[idx];
    if (it && it.status === "auto_accepted") {
      it.status = "auto_edited";
    }
  }

  finishPolygon() {
    if (this.taskType !== "segm" || this.activePoly.length < 3) {
      if (this.taskType === "segm" && this.activePoly.length > 0) {
        this.onMessage?.("Place at least 3 points to form a polygon.");
      }
      return false;
    }
    this._pushHistory();
    this.items.push({
      label: this.activeClass,
      points: [this.activePoly.slice()],
      status: "human",
      model_name: null,
      confidence: null,
    });
    this.activePoly = [];
    this.hoverPoint = null;
    this.selectedIdx = this.items.length - 1;
    this.onSelectChange?.(this.selectedIdx);
    this.onChange?.(this.items);
    this.draw();
    return true;
  }

  deleteSelected() {
    const idx = this.reviewingIdx !== null ? this.reviewingIdx : this.selectedIdx;
    if (idx === null || idx < 0 || idx >= this.items.length) return;
    this._pushHistory();
    this.items.splice(idx, 1);
    this.selectedIdx = null;
    this.hidePopover();
    this.onSelectChange?.(null);
    this.onChange?.(this.items);
    this.draw();
  }

  deleteAllUnverified() {
    const hasUnverified = this.items.some((it) => it.status === "auto_unverified");
    if (!hasUnverified) return 0;
    this._pushHistory();
    const before = this.items.length;
    this.items = this.items.filter((it) => it.status !== "auto_unverified");
    const removed = before - this.items.length;
    if (removed > 0) {
      this.selectedIdx = null;
      this.hidePopover();
      this.onSelectChange?.(null);
      this.onChange?.(this.items);
      this.draw();
    }
    return removed;
  }

  appendAutoLabels(newItems) {
    if (!Array.isArray(newItems) || !newItems.length) return 0;
    this._pushHistory();
    const copies = JSON.parse(JSON.stringify(newItems));
    this.items.push(...copies);
    this.hidePopover();
    this.onChange?.(this.items);
    this.draw();
    return copies.length;
  }

  hidePopover() {
    this.reviewingIdx = null;
    this.popover.classList.add("hidden");
  }

  _showReviewPopover(idx, cx, cy) {
    const item = this.items[idx];
    if (!item) {
      this.hidePopover();
      return;
    }
    this.reviewingIdx = idx;
    this.selectedIdx = idx;
    this.onSelectChange?.(idx);

    const style = STATUS_STYLES[item.status] || STATUS_STYLES.human;
    const isUnverified = item.status === "auto_unverified";
    this.popover.style.borderColor = style.stroke;

    const classOpts = this.classes.includes(item.label)
      ? this.classes
      : [item.label, ...this.classes];
    const otherClasses = classOpts.filter((c) => c !== item.label);
    const confStr = item.confidence != null ? `${Math.round(item.confidence * 100)}%` : null;
    const extraMeta = [item.model_name, confStr].filter(Boolean).join(" · ");

    this.popover.innerHTML = `
      <div class="popover-header">
        <span class="pop-status-badge" style="border-color:${style.stroke};color:${style.stroke}">${style.label}</span>
        ${extraMeta ? `<span class="popover-meta">${extraMeta}</span>` : ""}
      </div>
      <label class="pop-class-row">
        <span>Class</span>
        <select data-role="class-select">
          ${classOpts
            .map(
              (c) =>
                `<option value="${c}" ${c === item.label ? "selected" : ""}>${c}</option>`
            )
            .join("")}
        </select>
      </label>
      ${
        otherClasses.length
          ? `<div class="pop-class-row">
               <select data-role="dup-select">
                 ${otherClasses.map((c) => `<option value="${c}">${c}</option>`).join("")}
               </select>
               <button data-act="duplicate" class="btn btn-secondary btn-sm">Duplicate as</button>
             </div>`
          : ""
      }
      <div class="popover-actions">
        ${isUnverified ? `<button data-act="accept" class="btn btn-success btn-sm">Accept</button>` : ""}
        ${isUnverified ? `<button data-act="edit" class="btn btn-primary btn-sm">Edit</button>` : ""}
        <button data-act="delete" class="btn btn-danger btn-sm">Delete</button>
        <button data-act="cancel" class="btn btn-ghost btn-sm">Cancel</button>
      </div>
    `;

    const stageRect = this.canvas.parentElement.getBoundingClientRect();
    const left = Math.min(stageRect.width - 260, Math.max(12, cx + 16));
    const top = Math.min(stageRect.height - 170, Math.max(12, cy + 16));
    this.popover.style.left = `${left}px`;
    this.popover.style.top = `${top}px`;
    this.popover.classList.remove("hidden");

    const classSel = this.popover.querySelector('[data-role="class-select"]');
    if (classSel) {
      classSel.onchange = () => {
        this._pushHistory();
        item.label = classSel.value;
        this._markEditedIfAuto(idx);
        this.onChange?.(this.items);
        this.draw();
      };
    }

    this.popover.querySelectorAll("button").forEach((btn) => {
      btn.onclick = () => {
        const act = btn.dataset.act;
        if (act === "accept") {
          this._pushHistory();
          item.status = "auto_accepted";
          this.hidePopover();
          this.onChange?.(this.items);
        } else if (act === "edit") {
          this._pushHistory();
          item.status = "auto_edited";
          this.hidePopover();
          this.onChange?.(this.items);
          this.onMessage?.("Marked as edited (verified). Drag vertices or click edges to adjust.");
        } else if (act === "duplicate") {
          const dupSel = this.popover.querySelector('[data-role="dup-select"]');
          const newLabel = dupSel ? dupSel.value : null;
          if (newLabel) {
            this._pushHistory();
            const clone = JSON.parse(JSON.stringify(item));
            delete clone.id;
            clone.label = newLabel;
            clone.status = "human";
            clone.model_name = null;
            clone.confidence = null;
            this.items.push(clone);
            this.selectedIdx = this.items.length - 1;
            this.hidePopover();
            this.onSelectChange?.(this.selectedIdx);
            this.onChange?.(this.items);
            this.onMessage?.(`Duplicated as "${newLabel}".`);
          }
        } else if (act === "delete") {
          this._pushHistory();
          this.items.splice(idx, 1);
          this.selectedIdx = null;
          this.hidePopover();
          this.onSelectChange?.(null);
          this.onChange?.(this.items);
        } else {
          this.hidePopover();
        }
        this.draw();
      };
    });
  }

  // --- Hit Testing (matching detvision_pipeline thresholds) ---
  _isNearFirstPoint(cx, cy) {
    if (this.activePoly.length < 3) return false;
    const [fx, fy] = this._normToScreen(this.activePoly[0][0], this.activePoly[0][1]);
    return Math.hypot(cx - fx, cy - fy) < 14;
  }

  _findVertexAt(cx, cy) {
    if (this.taskType !== "segm") return null;
    const threshold = 11;
    for (let i = this.items.length - 1; i >= 0; i--) {
      const it = this.items[i];
      if (it.status === "auto_unverified") continue;
      const ring = it.points?.[0] || [];
      for (let j = 0; j < ring.length; j++) {
        const [vx, vy] = this._normToScreen(ring[j][0], ring[j][1]);
        if (Math.hypot(cx - vx, cy - vy) <= threshold) {
          return { itemIdx: i, ptIdx: j };
        }
      }
    }
    return null;
  }

  _findEdgeAt(cx, cy) {
    if (this.taskType !== "segm") return null;
    const threshold = 9;
    let best = null;
    let bestDist = threshold;

    for (let i = this.items.length - 1; i >= 0; i--) {
      const it = this.items[i];
      if (it.status === "auto_unverified") continue;
      const ring = it.points?.[0] || [];
      for (let j = 0; j < ring.length; j++) {
        const k = (j + 1) % ring.length;
        const [ax, ay] = this._normToScreen(ring[j][0], ring[j][1]);
        const [bx, by] = this._normToScreen(ring[k][0], ring[k][1]);
        const abx = bx - ax;
        const aby = by - ay;
        const lenSq = abx * abx + aby * aby;
        if (lenSq === 0) continue;
        const t = Math.max(0, Math.min(1, ((cx - ax) * abx + (cy - ay) * aby) / lenSq));
        const projX = ax + t * abx;
        const projY = ay + t * aby;
        const dist = Math.hypot(cx - projX, cy - projY);
        if (dist <= bestDist) {
          bestDist = dist;
          best = {
            itemIdx: i,
            insertIdx: j + 1,
            point: this._screenToNorm(projX, projY),
          };
        }
      }
    }
    return best;
  }

  _pointInRing(cx, cy, ring) {
    let inside = false;
    for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
      const [xi, yi] = this._normToScreen(ring[i][0], ring[i][1]);
      const [xj, yj] = this._normToScreen(ring[j][0], ring[j][1]);
      const intersect =
        yi > cy !== yj > cy && cx < ((xj - xi) * (cy - yi)) / (yj - yi + 1e-9) + xi;
      if (intersect) inside = !inside;
    }
    return inside;
  }

  _isNearRingBorder(cx, cy, ring, threshold = 11) {
    for (let i = 0; i < ring.length; i++) {
      const j = (i + 1) % ring.length;
      const [ax, ay] = this._normToScreen(ring[i][0], ring[i][1]);
      const [bx, by] = this._normToScreen(ring[j][0], ring[j][1]);
      const abx = bx - ax;
      const aby = by - ay;
      const lenSq = abx * abx + aby * aby;
      const t =
        lenSq === 0
          ? 0
          : Math.max(0, Math.min(1, ((cx - ax) * abx + (cy - ay) * aby) / lenSq));
      if (Math.hypot(cx - (ax + t * abx), cy - (ay + t * aby)) <= threshold) {
        return true;
      }
    }
    return false;
  }

  _findItemAt(cx, cy) {
    for (let i = this.items.length - 1; i >= 0; i--) {
      const it = this.items[i];
      if (this.taskType === "bbox") {
        const [x, y, w, h] = it.bounding_box;
        const [x0, y0] = this._normToScreen(x, y);
        const [x1, y1] = this._normToScreen(x + w, y + h);
        if (cx >= x0 && cx <= x1 && cy >= y0 && cy <= y1) return i;
      } else {
        const ring = it.points?.[0] || [];
        if (it.status === "auto_unverified") {
          if (this._pointInRing(cx, cy, ring) || this._isNearRingBorder(cx, cy, ring)) {
            return i;
          }
        } else if (this._pointInRing(cx, cy, ring)) {
          return i;
        }
      }
    }
    return null;
  }

  // --- Event Binding (detvision_pipeline click / drag / pan lifecycle) ---
  _bindEvents() {
    window.addEventListener("resize", () => {
      if (this.img && !this.canvas.classList.contains("hidden")) {
        this.resetView();
      }
    });

    window.addEventListener("keydown", (e) => {
      if (
        e.code === "Space" &&
        !this.canvas.classList.contains("hidden") &&
        !["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement?.tagName)
      ) {
        e.preventDefault();
        this.spaceDown = true;
        if (!this.isPanning) this.canvas.style.cursor = "grab";
      }
    });

    window.addEventListener("keyup", (e) => {
      if (e.code === "Space") {
        this.spaceDown = false;
        if (!this.isPanning) {
          this.canvas.style.cursor = this.mode === "inspect" ? "grab" : "crosshair";
        }
      }
    });

    this.canvas.addEventListener(
      "wheel",
      (e) => {
        if (!this.img) return;
        e.preventDefault();
        const [cx, cy] = this._getCanvasPoint(e);
        const factor = e.deltaY < 0 ? 1.25 : 1 / 1.25;
        this.setZoomAt(this.zoom * factor, cx, cy);
      },
      { passive: false }
    );

    this.canvas.addEventListener("dblclick", (e) => {
      if (!this.img || this.mode !== "inspect") return;
      e.preventDefault();
      this.hidePopover();
      this.resetView();
    });

    this.canvas.addEventListener("mousedown", (e) => {
      if (!this.img) return;
      const [cx, cy] = this._getCanvasPoint(e);

      // Middle-click or Space+left-click always pans the viewport
      if (e.button === 1 || (e.button === 0 && this.spaceDown)) {
        e.preventDefault();
        this.isPanning = true;
        this.panStart = { x: cx - this.panX, y: cy - this.panY };
        this.panOrigin = { x: cx, y: cy };
        if (e.button === 0 && this.spaceDown) this.suppressNextClick = true;
        this.canvas.style.cursor = "grabbing";
        return;
      }

      if (e.button !== 0 || this.reviewingIdx !== null) return;

      // Select / Edit mode: edit polygon vertices/edges (when not readOnly), otherwise pan on drag
      if (this.mode === "inspect") {
        if (!this.readOnly && this.taskType === "segm") {
          const hitVertex = this._findVertexAt(cx, cy);
          if (hitVertex) {
            this._pushHistory();
            this._markEditedIfAuto(hitVertex.itemIdx);
            this.draggingVertex = hitVertex;
            this.selectedIdx = hitVertex.itemIdx;
            this.onSelectChange?.(this.selectedIdx);
            this.suppressNextClick = true;
            this.canvas.style.cursor = "grabbing";
            this.draw();
            return;
          }

          const hitEdge = this._findEdgeAt(cx, cy);
          if (hitEdge) {
            this._pushHistory();
            this._markEditedIfAuto(hitEdge.itemIdx);
            this.items[hitEdge.itemIdx].points[0].splice(hitEdge.insertIdx, 0, hitEdge.point);
            this.draggingVertex = { itemIdx: hitEdge.itemIdx, ptIdx: hitEdge.insertIdx };
            this.selectedIdx = hitEdge.itemIdx;
            this.onSelectChange?.(this.selectedIdx);
            this.hoveredEdge = null;
            this.suppressNextClick = true;
            this.canvas.style.cursor = "grabbing";
            this.draw();
            return;
          }
        }
        if (this.readOnly || this.taskType === "screening") {
          e.preventDefault();
          this.isPanning = true;
          this.panStart = { x: cx - this.panX, y: cy - this.panY };
          this.panOrigin = { x: cx, y: cy };
          this.canvas.style.cursor = "grabbing";
        }
        return;
      }

      // Annotate (Draw) mode: always draw new shapes (overlapping existing instances is allowed)
      if (this.taskType === "bbox") {
        this.selectedIdx = null;
        this.onSelectChange?.(null);
        this.dragBoxStart = this._screenToNorm(cx, cy);
        this.dragBoxCur = this.dragBoxStart;
      }
    });

    window.addEventListener("mouseup", () => {
      if (this.isPanning) {
        this.isPanning = false;
        this.panStart = null;
        this.panOrigin = null;
        this.canvas.style.cursor = this.spaceDown
          ? "grab"
          : this.mode === "inspect"
            ? this.readOnly || this.taskType === "screening"
              ? "grab"
              : "default"
            : "crosshair";
      }
      if (this.draggingVertex) {
        this.draggingVertex = null;
        this.canvas.style.cursor = this.hoveredVertex
          ? "grab"
          : this.mode === "inspect"
            ? "default"
            : "crosshair";
        this.draw();
        this.onChange?.(this.items);
      }
      if (this.dragBoxStart && this.dragBoxCur) {
        const x0 = Math.min(this.dragBoxStart[0], this.dragBoxCur[0]);
        const y0 = Math.min(this.dragBoxStart[1], this.dragBoxCur[1]);
        const w = Math.abs(this.dragBoxCur[0] - this.dragBoxStart[0]);
        const h = Math.abs(this.dragBoxCur[1] - this.dragBoxStart[1]);
        this.dragBoxStart = null;
        this.dragBoxCur = null;
        if (w >= 0.008 && h >= 0.008) {
          this._pushHistory();
          this.items.push({
            label: this.activeClass,
            bounding_box: [x0, y0, w, h],
            status: "human",
            model_name: null,
            confidence: null,
          });
          this.selectedIdx = this.items.length - 1;
          this.suppressNextClick = true;
          this.onSelectChange?.(this.selectedIdx);
          this.onChange?.(this.items);
        }
        this.draw();
      }
      if (this.suppressNextClick) {
        setTimeout(() => {
          this.suppressNextClick = false;
        }, 0);
      }
    });

    this.canvas.addEventListener("click", (e) => {
      if (!this.img) return;
      if (this.suppressNextClick) {
        this.suppressNextClick = false;
        return;
      }
      const [cx, cy] = this._getCanvasPoint(e);

      // If review/delete popover is open, any canvas click closes it
      if (this.reviewingIdx !== null) {
        this.hidePopover();
        this.draw();
        return;
      }

      // Inspect mode: clicking a shape opens its popover (or just selects it in readOnly review mode)
      if (this.mode === "inspect") {
        const hit = this._findItemAt(cx, cy);
        if (hit !== null) {
          if (this.readOnly) {
            this.selectedIdx = hit;
            this.onSelectChange?.(hit);
          } else {
            this._showReviewPopover(hit, cx, cy);
          }
          this.draw();
        }
        return;
      }

      if (this.taskType === "bbox") {
        return;
      }

      // Segm Annotate mode: always place polygon points (even inside existing polygons)
      if (this._isNearFirstPoint(cx, cy)) {
        this.finishPolygon();
      } else {
        this.activePoly.push(this._screenToNorm(cx, cy));
        this.hoveredVertex = null;
        this.hoveredEdge = null;
        this.draw();
      }
    });

    this.canvas.addEventListener("mousemove", (e) => {
      if (!this.img) return;
      const [cx, cy] = this._getCanvasPoint(e);

      if (this.isPanning && this.panStart) {
        if (
          this.panOrigin &&
          Math.hypot(cx - this.panOrigin.x, cy - this.panOrigin.y) > 4
        ) {
          this.suppressNextClick = true;
        }
        this.panX = cx - this.panStart.x;
        this.panY = cy - this.panStart.y;
        this.draw();
        return;
      }

      if (this.draggingVertex) {
        this.items[this.draggingVertex.itemIdx].points[0][this.draggingVertex.ptIdx] =
          this._screenToNorm(cx, cy);
        this.draw();
        return;
      }

      if (this.mode === "inspect") {
        if (this.spaceDown) {
          this.canvas.style.cursor = "grab";
          return;
        }
        if (!this.readOnly && this.taskType === "segm") {
          this.hoveredVertex = this._findVertexAt(cx, cy);
          this.hoveredEdge = this.hoveredVertex ? null : this._findEdgeAt(cx, cy);
          if (this.hoveredVertex) this.canvas.style.cursor = "grab";
          else if (this.hoveredEdge) this.canvas.style.cursor = "copy";
          else if (this._findItemAt(cx, cy) !== null) this.canvas.style.cursor = "pointer";
          else this.canvas.style.cursor = "default";
          this.draw();
        } else {
          const canLeftPan = this.readOnly || this.taskType === "screening";
          this.canvas.style.cursor =
            this._findItemAt(cx, cy) !== null ? "pointer" : canLeftPan ? "grab" : "default";
        }
        return;
      }

      if (this.dragBoxStart) {
        this.dragBoxCur = this._screenToNorm(cx, cy);
        this.draw();
        return;
      }

      if (this.taskType === "segm" && this.activePoly.length > 0) {
        this.hoverPoint = this._screenToNorm(cx, cy);
        this.canvas.style.cursor = this.spaceDown ? "grab" : "crosshair";
        this.draw();
        return;
      }

      this.canvas.style.cursor = this.spaceDown ? "grab" : "crosshair";
    });

    this.canvas.addEventListener("contextmenu", (e) => {
      e.preventDefault();
      if (!this.img || this.taskType !== "segm" || this.readOnly) return;

      if (this.mode === "annotate" && this.activePoly.length > 0) {
        this.activePoly.pop();
        if (this.activePoly.length === 0) this.hoverPoint = null;
        this.draw();
        return;
      }

      if (this.mode !== "inspect") return;

      const [cx, cy] = this._getCanvasPoint(e);
      const hitVertex = this._findVertexAt(cx, cy);
      if (hitVertex) {
        this._pushHistory();
        const ring = this.items[hitVertex.itemIdx].points[0];
        if (ring.length <= 3) {
          this.items.splice(hitVertex.itemIdx, 1);
          this.selectedIdx = null;
          this.hidePopover();
          this.onSelectChange?.(null);
          this.onMessage?.("Polygon removed (fewer than 3 points left).");
        } else {
          this._markEditedIfAuto(hitVertex.itemIdx);
          ring.splice(hitVertex.ptIdx, 1);
        }
        this.hoveredVertex = null;
        this.draw();
        this.onChange?.(this.items);
      }
    });
  }

  // --- Rendering ---
  draw() {
    const ctx = this.ctx;
    ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
    if (!this.img) return;

    // Nearest-neighbor rendering: show true uninterpolated sensor pixels
    const s = this._currentScale();
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(
      this.img,
      this.panX,
      this.panY,
      this.img.naturalWidth * s,
      this.img.naturalHeight * s
    );

    const vertexRadius = 6;

    // Completed shapes: color encodes Class, dashed outline encodes Unverified Auto-Label
    this.items.forEach((it, idx) => {
      const style = STATUS_STYLES[it.status] || STATUS_STYLES.human;
      const strokeColor = this.getClassColor(it.label);
      const fillColor = hexToRgba(strokeColor, 0.22);
      const isHighlighted = idx === this.reviewingIdx || idx === this.selectedIdx;

      ctx.save();
      ctx.fillStyle = fillColor;
      ctx.strokeStyle = strokeColor;
      ctx.lineWidth = isHighlighted ? 4 : 2.5;
      if (isHighlighted) {
        ctx.shadowColor = "#ffffff";
        ctx.shadowBlur = 10;
      }
      if (style.dashed) ctx.setLineDash([7, 5]);

      const confSuffix =
        it.confidence != null ? ` ${Math.round(it.confidence * 100)}%` : "";

      if (this.taskType === "bbox") {
        const [x, y, w, h] = it.bounding_box;
        const [x0, y0] = this._normToScreen(x, y);
        const [x1, y1] = this._normToScreen(x + w, y + h);
        ctx.fillRect(x0, y0, x1 - x0, y1 - y0);
        ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);
        ctx.setLineDash([]);
        ctx.font = "bold 14px system-ui, sans-serif";
        ctx.fillStyle = strokeColor;
        ctx.fillText(`${it.label}${confSuffix}`, x0 + 6, Math.max(18, y0 - 6));
      } else {
        const ring = it.points?.[0] || [];
        if (ring.length >= 3) {
          ctx.beginPath();
          ring.forEach(([nx, ny], j) => {
            const [sx, sy] = this._normToScreen(nx, ny);
            if (j === 0) ctx.moveTo(sx, sy);
            else ctx.lineTo(sx, sy);
          });
          ctx.closePath();
          ctx.fill();
          ctx.stroke();
          ctx.restore();

          // Vertex handles (matching detvision_pipeline style)
          ring.forEach(([nx, ny], vIdx) => {
            const [vx, vy] = this._normToScreen(nx, ny);
            const isHot =
              (this.draggingVertex &&
                this.draggingVertex.itemIdx === idx &&
                this.draggingVertex.ptIdx === vIdx) ||
              (this.hoveredVertex &&
                this.hoveredVertex.itemIdx === idx &&
                this.hoveredVertex.ptIdx === vIdx);
            ctx.beginPath();
            ctx.arc(vx, vy, isHot ? vertexRadius * 1.4 : vertexRadius, 0, Math.PI * 2);
            ctx.fillStyle = isHot ? "#facc15" : "#ffffff";
            ctx.fill();
            ctx.lineWidth = 2;
            ctx.strokeStyle = strokeColor;
            ctx.stroke();
          });

          const [lx, ly] = this._normToScreen(ring[0][0], ring[0][1]);
          ctx.font = "bold 14px system-ui, sans-serif";
          ctx.fillStyle = strokeColor;
          ctx.fillText(`${it.label}${confSuffix}`, lx + 8, Math.max(18, ly - 8));
          return;
        }
      }
      ctx.restore();
    });

    // Edge-insert preview handle (segm)
    if (
      this.taskType === "segm" &&
      this.hoveredEdge &&
      !this.hoveredVertex &&
      !this.draggingVertex &&
      this.activePoly.length === 0
    ) {
      const [ex, ey] = this._normToScreen(
        this.hoveredEdge.point[0],
        this.hoveredEdge.point[1]
      );
      ctx.beginPath();
      ctx.arc(ex, ey, vertexRadius * 1.25, 0, Math.PI * 2);
      ctx.fillStyle = "#22c55e";
      ctx.fill();
      ctx.lineWidth = 2;
      ctx.strokeStyle = "#ffffff";
      ctx.stroke();
    }

    // Active draft box (bbox)
    if (this.dragBoxStart && this.dragBoxCur) {
      const [x0, y0] = this._normToScreen(
        Math.min(this.dragBoxStart[0], this.dragBoxCur[0]),
        Math.min(this.dragBoxStart[1], this.dragBoxCur[1])
      );
      const [x1, y1] = this._normToScreen(
        Math.max(this.dragBoxStart[0], this.dragBoxCur[0]),
        Math.max(this.dragBoxStart[1], this.dragBoxCur[1])
      );
      ctx.strokeStyle = "#facc15";
      ctx.lineWidth = 2.5;
      ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);
    }

    // Active in-progress polygon with rubber-band line (segm)
    if (this.activePoly.length > 0) {
      ctx.beginPath();
      this.activePoly.forEach(([nx, ny], j) => {
        const [sx, sy] = this._normToScreen(nx, ny);
        if (j === 0) ctx.moveTo(sx, sy);
        else ctx.lineTo(sx, sy);
      });
      if (this.hoverPoint) {
        const [hx, hy] = this._normToScreen(this.hoverPoint[0], this.hoverPoint[1]);
        ctx.lineTo(hx, hy);
      }
      ctx.lineWidth = 2.5;
      ctx.strokeStyle = "#facc15";
      ctx.stroke();

      for (let i = 0; i < this.activePoly.length; i++) {
        const [vx, vy] = this._normToScreen(this.activePoly[i][0], this.activePoly[i][1]);
        ctx.beginPath();
        ctx.arc(vx, vy, i === 0 ? vertexRadius * 1.3 : vertexRadius, 0, Math.PI * 2);
        ctx.fillStyle = i === 0 ? "#22c55e" : "#facc15";
        ctx.fill();
      }
    }
  }
}
