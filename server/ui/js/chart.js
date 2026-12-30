import { h } from "./dom.js";
import { cursorCenter, cursorStep } from "./logic.js";
import { bandDrawn, chartData, formatNumber, formatStep, markedPoints, niceTicks, tickLabels } from "./logic.js";
import { gutter, RIGHT } from "./ribbon.js";

/** @import { ChartOptions, ObservedPlot, PlotBinding, PlotOptions } from "../../types/chart" */
/** @import { StepRange } from "../../types/selection" */

/** @param {string} name */
function token(name) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

const HEIGHT = 280;

/**
 * @param {HTMLElement} holder
 * @param {ChartOptions} options
 * @param {string} [trace]
 */
export function drawChart(holder, options, trace = "--trace") {
  if (typeof window.uPlot !== "function") {
    holder.textContent = "The chart's library did not load; the points are in the table below.";
    return null;
  }
  const { points, range, span, cls, rule, step, onZoom, extent } = options;
  const [xs, ys] = chartData(points);
  const marked = markedPoints(ys);
  const ink = () => token(options.scatter ? "--compare" : trace);
  const soft = () => token("--axis");
  const line = () => token("--rule");
  const classColour = () => token("--" + (cls === "unknown" ? "soft" : cls));
  const font = "11px " + token("--font");
  const values = ys.filter((value) => value !== null);
  if (rule && Number.isFinite(rule.value)) values.push(rule.value);
  const low = values.length ? Math.min(...values) : 0;
  const high = values.length ? Math.max(...values) : 1;
  const pad = (high - low) * 0.08 || Math.abs(high) * 0.1 || 1;
  const width = Math.max(260, holder.clientWidth);
  /** @type {PlotOptions} */
  const opts = {
    width,
    height: HEIGHT,
    padding: [14, RIGHT, 0, 0],
    legend: { show: false },
    cursor: { drag: { x: !options.scatter, y: false, setScale: false }, points: { show: false }, y: false },
    scales: {
      x: { time: false, range: () => [range.first, range.last + 1] },
      y: { range: () => [low - pad, high + pad] },
    },
    axes: [
      {
        stroke: soft, font, size: 28, gap: 4,
        grid: { show: false },
        ticks: { stroke: line, width: 1, size: 4 },
        splits: (u) => niceTicks(range.first, range.last, Math.max(2, Math.floor((u.width - gutter()) / 110))).map((s) => s + 0.5),
        values: (u, splits) => splits.map((s) => formatStep(s - 0.5)),
      },
      {
        stroke: soft, font, size: gutter, gap: 6,
        grid: { stroke: line, width: 1 },
        ticks: { show: false },
        values: (u, splits) => tickLabels(splits),
      },
    ],
    series: [{}, { stroke: ink, width: options.scatter ? 0 : 1.5, points: { show: !!options.scatter, filter: options.scatter ? undefined : () => marked, size: options.scatter ? 7 : 4, fill: ink, stroke: ink } }],
    hooks: {
      drawClear: [(u) => {
        if (!span || !bandDrawn(span, extent, range)) return;
        const ctx = u.ctx;
        const a = u.valToPos(span.first, "x", true);
        const b = u.valToPos(span.last + 1, "x", true);
        ctx.save();
        ctx.fillStyle = token("--band");
        ctx.fillRect(Math.max(u.bbox.left, a), u.bbox.top, Math.max(1, Math.min(b, u.bbox.left + u.bbox.width) - Math.max(u.bbox.left, a)), u.bbox.height);
        ctx.restore();
      }],
      draw: [(u) => {
        const ctx = u.ctx;
        const ratio = window.devicePixelRatio || 1;
        ctx.save();
        if (rule && Number.isFinite(rule.value)) {
          const y = Math.round(u.valToPos(rule.value, "y", true)) + 0.5;
          ctx.strokeStyle = soft();
          ctx.lineWidth = ratio;
          ctx.setLineDash([4 * ratio, 3 * ratio]);
          ctx.beginPath();
          ctx.moveTo(u.bbox.left, y);
          ctx.lineTo(u.bbox.left + u.bbox.width, y);
          ctx.stroke();
          ctx.setLineDash([]);
          ctx.fillStyle = soft();
          ctx.font = (11 * ratio) + "px " + token("--font");
          ctx.textAlign = "right";
          ctx.textBaseline = "bottom";
          ctx.fillText(rule.label + " " + formatNumber(rule.value), u.bbox.left + u.bbox.width - 4 * ratio, y - 3 * ratio);
        }
        if (typeof step === "number" && Number.isFinite(step) && step >= range.first && step <= range.last) {
          const x = Math.round(u.valToPos(step + 0.5, "x", true)) + 0.5;
          ctx.strokeStyle = classColour();
          ctx.lineWidth = 1.5 * ratio;
          ctx.beginPath();
          ctx.moveTo(x, u.bbox.top);
          ctx.lineTo(x, u.bbox.top + u.bbox.height);
          ctx.stroke();
          ctx.fillStyle = classColour();
          ctx.beginPath();
          ctx.moveTo(x - 5 * ratio, u.bbox.top - 1);
          ctx.lineTo(x + 5 * ratio, u.bbox.top - 1);
          ctx.lineTo(x, u.bbox.top + 7 * ratio);
          ctx.closePath();
          ctx.fill();
        }
        ctx.restore();
      }],
      setSelect: [(u) => {
        if (!onZoom || u.select.width < 4) return;
        const from = Math.max(range.first, Math.floor(u.posToVal(u.select.left, "x")));
        const to = Math.min(range.last, Math.floor(u.posToVal(u.select.left + u.select.width, "x")));
        u.setSelect({ left: 0, top: 0, width: 0, height: 0 }, false);
        if (to > from) onZoom(from, to);
      }],
    },
  };
  holder.replaceChildren();
  const plot = new window.uPlot(opts, [xs, ys], holder);
  const observer = new ResizeObserver(() => {
    const next = Math.max(260, holder.clientWidth);
    if (next !== plot.width) plot.setSize({ width: next, height: HEIGHT });
  });
  observer.observe(holder);
  plot.stopObserving = () => observer.disconnect();
  return /** @type {ObservedPlot} */ (plot);
}

// uPlot uses CSS pixels relative to the plot, and steps occupy [n, n + 1).
/**
 * @param {ObservedPlot | null} plot
 * @param {StepRange} range
 * @param {PlotBinding} binding
 */
export function linkPlot(plot, range, binding) {
  if (!plot?.over) return () => {};
  const surface = plot.over;
  const guide = h("div", { class: "step-guide", "aria-hidden": "true", hidden: true });
  surface.append(guide);
  surface.classList.add("linked");
  /** @type {number | null | undefined} */
  let down;
  /** @type {number | null | undefined} */
  let center;
  const position = () => {
    if (center != null) guide.style.left = plot.valToPos(center, "x") + "px";
  };
  const stop = binding.watch((point, pinned) => {
    center = cursorCenter(point?.sample.step, range);
    guide.hidden = point?.stale || center == null;
    guide.setAttribute("data-pinned", String(pinned));
    position();
  });
  const observer = new ResizeObserver(position);
  observer.observe(surface);
  /**
   * @param {MouseEvent} event
   * @param {"preview" | "pin"} action
   */
  function choose(event, action) {
    const box = surface.getBoundingClientRect();
    const x = (event.clientX - box.left) * surface.clientWidth / box.width;
    const step = cursorStep(/** @type {ObservedPlot} */ (plot).posToVal(x, "x"), range);
    if (step !== null) binding.choose(action, step);
  }
  /** @param {PointerEvent} event */
  function move(event) {
    if (!event.buttons) choose(event, "preview");
  }
  /** @param {PointerEvent} event */
  function start(event) {
    down = event.clientX;
  }
  /** @param {MouseEvent} event */
  function click(event) {
    if (down == null || Math.abs(down - event.clientX) < 4) choose(event, "pin");
    down = null;
  }
  surface.addEventListener("pointermove", move);
  surface.addEventListener("pointerdown", start);
  surface.addEventListener("click", click);
  return () => {
    stop();
    observer.disconnect();
    guide.remove();
    surface.removeEventListener("pointermove", move);
    surface.removeEventListener("pointerdown", start);
    surface.removeEventListener("click", click);
  };
}
