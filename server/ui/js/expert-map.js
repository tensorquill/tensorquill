import { h, on, s } from "./dom.js";
import { heatmapColour } from "./logic/heatmap-colour.js";
import { routingCell, routingEdge } from "./logic/route-view.js";

/** @import { RoutingPlot } from "./logic/route-view.js" */
/** @import { StepRange } from "../../types/selection" */

/**
 * @param {RoutingPlot} plot
 * @param {(cell:NonNullable<ReturnType<typeof routingCell>>,pin:boolean)=>void} select
 */
export function expertMap(plot, select) {
  const canvas = h("canvas", { "aria-hidden": "true" });
  const outline = s("rect", { class: "expert-outline" });
  const marker = s("rect", { class: "expert-marker" });
  const vertical = s("line", { class: "expert-guide" });
  const horizontal = s("line", { class: "expert-guide" });
  const guide = s("svg", { "aria-hidden": "true" }, vertical, horizontal, outline, marker);
  const area = h("div", { id: "expert-map", role: "group", tabindex: 0,
    "aria-label": "Assignments by expert and step. Arrows inspect, Enter pins, Escape clears.",
    "aria-describedby": "expert-reading" }, canvas, guide);
  const columns = plot.segment.columns;
  const { origin } = plot;
  const size = Math.max(...columns.map((column) => column.cells.length));
  let max = 0n;
  for (const column of columns) for (const cell of column.cells) {
    if (cell.count != null && BigInt(cell.count) > max) max = BigInt(cell.count);
  }
  const key = h("div", { class: "expert-key small" }, "Assignments", h("span", { class: "expert-zero" }, "0"),
    max > 0 && h("span", { class: "expert-scale" }, String(max)), h("span", { class: "expert-missing" }, "Missing"),
    h("span", { class: "expert-excluded" }, "Excluded"));
  const element = h("div", { class: "expert-chart" }, area, key);
  let start = 0, visible = 0, range = plot.range, width = 0, height = 0, dx = 1, dy = 1;
  let selected = { step: /** @type {string|null} */ (null), expert: /** @type {number|null} */ (null), pinned: false };
  const left = 48, bottom = 28;
  /** @param {typeof selected} next */
  function cursor(next) {
    selected = next;
    const { step, expert, pinned } = next;
    const offset = step == null ? -1 : Number(BigInt(step) - origin);
    if (offset < range.first || offset > range.last || !width || !visible) {
      guide.setAttribute("visibility", "hidden");
      return;
    }
    guide.setAttribute("visibility", "visible");
    const i = offset - range.first, n = range.last - range.first + 1;
    const x = left + routingEdge(i, width, n);
    const span = left + routingEdge(i + 1, width, n) - x;
    const row = expert != null && expert > start && expert <= start + visible ? expert - start - 1 : -1;
    const y = row === -1 ? 0 : routingEdge(row, height, visible);
    const h = row === -1 ? height : routingEdge(row + 1, height, visible) - y;
    horizontal.setAttribute("visibility", row === -1 ? "hidden" : "inherit");
    vertical.setAttribute("x1", String(x + span / 2));
    vertical.setAttribute("x2", String(x + span / 2));
    vertical.setAttribute("y2", String(height));
    horizontal.setAttribute("x1", String(left));
    horizontal.setAttribute("x2", String(width + left));
    horizontal.setAttribute("y1", String(y + h / 2));
    horizontal.setAttribute("y2", String(y + h / 2));
    for (const rect of [outline, marker]) {
      rect.setAttribute("x", String(x + (pinned ? Math.min(1, (span - 1) / 2) : span / 2)));
      rect.setAttribute("y", String(y));
      rect.setAttribute("width", String(pinned ? Math.max(1, span - 2) : 1));
      rect.setAttribute("height", String(h));
    }
  }
  function paint() {
    const context = canvas.getContext?.("2d");
    if (!context || !visible || area.clientWidth < 100) return;
    const ratio = Math.min(window.devicePixelRatio || 1, 2);
    const w = area.clientWidth;
    height = Math.max(120, Math.min(384, visible * 36));
    width = w - left;
    const n = range.last - range.first + 1;
    dx = width / n;
    dy = height / visible;
    canvas.width = Math.round(w * ratio);
    canvas.height = Math.round((height + bottom) * ratio);
    guide.setAttribute("viewBox", "0 0 " + w + " " + (height + bottom));
    context.scale(ratio, ratio);
    const style = getComputedStyle(element);
    /** @param {string} name */
    const color = (name) => style.getPropertyValue("--" + name).trim();
    const scale = { fewer: color("zero"), even: color("mid"), more: color("high") };
    const palette = Array.from({ length: 13 }, (_, i) => heatmapColour(i / 6 - 1, scale));
    const labels = color("axis");
    context.fillStyle = labels;
    context.font = "13px Recursive, sans-serif";
    context.textAlign = "right";
    for (let i = 0; i < visible; i += Math.ceil(20 / dy)) {
      context.fillText(String(start + i + 1), left - 8, Math.min(height, Math.max(12, (i + .5) * dy + 4)));
    }
    const labelWidth = Math.max(54, String(origin + BigInt(range.last)).length * 10 + 16);
    const stride = Math.ceil(labelWidth / dx);
    for (let i = 0; i < n; i += stride) {
      const x = left + (i + .5) * dx;
      context.textAlign = "center";
      context.fillText(String(origin + BigInt(range.first + i)), Math.max(labelWidth / 2, Math.min(w - labelWidth / 2, x)), height + 20);
    }
    const surface = color("surface");
    context.save();
    context.beginPath();
    context.rect(left, 0, width, height);
    context.clip();
    context.strokeStyle = labels;
    context.beginPath();
    for (let x = left; x < w + height; x += 7) {
      context.moveTo(x, 0);
      context.lineTo(x - height, height);
    }
    context.stroke();
    for (const column of columns) {
      const index = Number(BigInt(column.step) - origin) - range.first;
      if (index < 0 || index >= n) continue;
      const x = routingEdge(index, width, n) + left;
      const cellWidth = routingEdge(index + 1, width, n) + left - x;
      for (const cell of column.cells.slice(start, start + visible)) {
        if (!cell.excluded && cell.count == null) continue;
        const row = cell.expert - 1 - start;
        const y = routingEdge(row, height, visible);
        const cellHeight = routingEdge(row + 1, height, visible) - y;
        context.fillStyle = surface;
        context.fillRect(x, y, cellWidth, cellHeight);
        if (cell.excluded) {
          context.fillStyle = labels;
          for (let i = 1; i < cellWidth; i += 5) for (let j = 1; j < cellHeight; j += 5) context.fillRect(x + i, y + j, 1, 1);
        } else {
          context.fillStyle = palette[cell.count === "0" ? 0 : Math.max(2, Math.round(12 * Number(cell.count) / Number(max)))];
          context.fillRect(x, y, cellWidth - Number(dx > 6), cellHeight - Number(dy > 6));
        }
      }
    }
    context.restore();
    cursor(selected);
  }
  /** @param {MouseEvent} event */
  function locate(event) {
    const box = canvas.getBoundingClientRect();
    return routingCell(range, start, visible, ((event.clientX - box.left) * (width + left) / box.width - left) / width,
      (event.clientY - box.top) * (height + bottom) / box.height / height, width, height, origin);
  }
  // A click truncates client coordinates even when the canvas starts at a fractional pixel.
  /** @type {ReturnType<typeof locate>|undefined} */
  let release;
  on(area, "pointermove", (event) => {
    const hit = locate(event);
    if (hit) select(hit, false);
  });
  on(area, "pointerup", (event) => { release = locate(event); });
  on(area, "click", (event) => {
    const hit = release === undefined ? locate(event) : release;
    release = undefined;
    if (hit) select(hit, true);
  });
  const observer = new ResizeObserver(paint);
  observer.observe(area);
  window.addEventListener("tensorquill-theme", paint);
  window.addEventListener("resize", paint);
  return { element, area, cursor, size,
    /** @param {StepRange} extent @param {number} offset */
    draw(extent, offset) {
      range = extent;
      start = offset;
      visible = Math.min(128, size - offset);
      paint();
    },
    close() {
      observer.disconnect();
      window.removeEventListener("tensorquill-theme", paint);
      window.removeEventListener("resize", paint);
    },
  };
}
