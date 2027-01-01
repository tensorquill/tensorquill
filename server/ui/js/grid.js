import { h, on, s } from "./dom.js";
import { cursorCenter, formatNumber, histogram, plotAxes, stepAtPixel } from "./logic.js";
import { compactNumber, countRatio, visibleTrace, matrixDisplay, expertScale, rankPositions, histogramHeights } from "./logic/grid.js";

/** @import { ExpertColumn, ExpertPage, RankDot, Trace, TraceGuide } from "../../types/chart" */
/** @import { StepRange } from "../../types/selection" */

const LEFT = 64;
const RIGHT = 16;
const TOP = 16;
const HEIGHT = 144;
const BOTTOM = TOP + HEIGHT;

/**
 * @param {HTMLElement} place
 * @param {Trace} trace
 * @param {number} width
 * @param {boolean} [showStep]
 * @returns {TraceGuide}
 */
export function drawTrace(place, { key, marks, range, spans, experts, population }, width, showStep = false) {
  marks = visibleTrace(marks, range);
  const plot = width - LEFT - RIGHT;
  const axis = plotAxes(key, marks, range, plot, population, showStep ? 64 : 84);
  /** @param {number | string} step */
  const x = (step) => LEFT + plot * axis.x(Number(step));
  /** @param {number} amount */
  const y = (amount) => TOP + HEIGHT * axis.y(amount);
  const svg = s("svg", { class: "grid-axis", width, height: BOTTOM + 32, "aria-hidden": "true" });
  /**
   * @param {number} x
   * @param {number} y
   * @param {"end" | "middle"} anchor
   * @param {string | number} value
   */
  const text = (x, y, anchor, value) => s("text", { x, y, "text-anchor": anchor }, value);
  for (const { first, last } of spans) {
    const a = Math.max(LEFT, x(first - 0.5));
    const b = Math.min(LEFT + plot, x(last + 0.5));
    if (b <= a) continue;
    svg.append(s("rect", { class: "grid-span", x: a, y: TOP, width: Math.max(1, b - a), height: HEIGHT }));
    if (showStep && first === last) svg.append(s("path", { class: "grid-finding", d: "M" + x(first) + " 0l4 4-4 4-4-4z" }));
  }
  if (experts) {
    svg.append(text(LEFT - 8, TOP + 8, "end", "#" + (experts.first + 1)));
    if (experts.end > experts.first + 1) svg.append(text(LEFT - 8, BOTTOM, "end", "#" + experts.end));
  } else for (const level of axis.levels) {
    svg.append(text(LEFT - 8, y(level) + 4, "end", formatNumber(level)),
      s("line", { class: "grid-rule", x1: LEFT, x2: LEFT + plot, y1: y(level), y2: y(level) }));
  }
  /** @type {{node: SVGTextElement, center: number, room: number}[]} */
  const labels = [];
  if (showStep && Math.max(String(range.first).length, String(range.last).length) < 6) svg.append(text(LEFT - 28, BOTTOM + 22, "end", "Step"));
  for (const tick of axis.ticks) {
    const pos = x(tick);
    const room = String(tick).length * 4 + 4;
    const center = Math.max(room, Math.min(width - room, pos));
    const node = text(center, BOTTOM + 22, "middle", tick);
    labels.push({ node, center, room });
    svg.append(node);
  }
  let previous;
  for (const m of marks) {
    const a = m.range ? x(Number(m.actual.from_step) - 0.5) : x(m.step);
    const b = m.range ? x(Number(m.actual.to_step) - 0.5) : a;
    const center = (a + b) / 2;
    if (m.range && m.low != null && m.high != null) {
      svg.append(s("rect", { class: "grid-envelope", x: a, width: Math.max(1, b - a), y: y(m.high), height: Math.max(2, y(m.low) - y(m.high)) }));
    }
    if (m.y != null) {
      if (m.join && previous?.y != null) {
        const from = x(previous.step);
        const path = "M" + from + " " + y(previous.y) + (key === "scale" ? "H" + a + "V" : "L" + a + " ") + y(m.y);
        svg.append(s("path", { class: "grid-line", d: path }));
      }
      svg.append(s("circle", { class: "grid-dot", cx: a, cy: y(m.y), r: marks.length < 80 ? 2.75 : 1.5 }));
    }
    if (m.flag) svg.append(s("path", { class: "grid-flag", d: "M" + center + " 3l4 7h-8z" }, s("title", null, m.flag)));
    previous = m;
  }
  const overlay = s("g");
  svg.append(overlay);
  place.replaceChildren(svg);
  return (step, pin, amount) => {
    overlay.replaceChildren();
    const at = step != null && cursorCenter(step, range) != null ? x(step) : null;
    if (showStep) {
      const size = (step?.length ?? 0) * 8 + 16;
      const label = Math.min(width - size / 2, Math.max(LEFT, at ?? 0));
      for (const { node, center, room } of labels) {
        const hidden = at != null && Math.abs(center - label) < room + size / 2;
        node.setAttribute("visibility", hidden ? "hidden" : "visible");
      }
      if (at != null && step != null) {
        const caption = text(label, BOTTOM + 22, "middle", step);
        caption.setAttribute("class", "grid-coordinate");
        overlay.append(s("rect", { class: "grid-step-bg", x: label - size / 2, y: BOTTOM + 6, width: size, height: 22, rx: 4 }), caption);
      }
    }
    if (at == null) return;
    overlay.append(s("line", { class: "grid-guide", x1: at, x2: at, y1: TOP - 4, y2: BOTTOM + 4 }));
    if (typeof amount === "number" && Number.isFinite(amount) && amount >= axis.low && amount <= axis.high) {
      overlay.append(s("circle", { class: "grid-selected", cx: at, cy: y(amount), r: 4 }));
    }
    if (pin) overlay.append(s("rect", { class: "grid-pin", x: at - 4, y: TOP - 8, width: 8, height: 8 }));
  };
}

/**
 * @param {HTMLElement} holder
 * @param {MouseEvent} event
 * @param {StepRange} range
 */
export function pointerStep(holder, event, range) {
  const { left, width } = holder.getBoundingClientRect();
  const x = (event.clientX - left) * holder.clientWidth / width;
  return stepAtPixel(x, LEFT, holder.clientWidth - RIGHT, range);
}

/** @param {readonly RankDot[]} dots */
export function rankPlot(dots) {
  return h("div", { class: "grid-progress" }, rankPositions(dots).map(({ rank, step, x }) =>
    h("div", { class: "grid-bar" }, h("span", null, "Rank " + rank),
      s("svg", { width: "100%", height: 12, "aria-hidden": "true" },
        s("line", { x1: 0, y1: 6, x2: "100%", y2: 6, class: "grid-rule" }),
        s("circle", { class: "grid-dot", cx: (2 + 96 * x) + "%", cy: 6, r: 4 })),
      h("b", null, step))));
}

/**
 * @param {HTMLElement} place
 * @param {"distribution" | "matrix" | "attention"} key
 * @param {import("./logic/grid.js").DisplayShape} item
 * @param {import("./logic/grid.js").DisplaySample | undefined} sample
 */
export function drawLocal(place, key, item, sample) {
  const chart = s("svg", { width: "100%", height: 128, "aria-hidden": "true" });
  const detail = h("div", { class: "grid-local", "aria-live": "polite" });
  /** @type {string[]} */
  const labels = [];
  /** @type {SVGElement[]} */
  const marks = [];
  let footer;
  if (key === "distribution") {
    const result = histogram(sample);
    if (result) {
      const { bins, tails } = result;
      const heights = histogramHeights(bins);
      for (const [i, [label, count]] of bins.entries()) {
        const height = 118 * heights[i];
        labels.push((label.length > 96 ? "Bin " + (i + 1) + " · see exact edges" : label) + " · " + compactNumber(count));
        marks.push(s("rect", { class: "grid-bin", x: (100 * i / bins.length) + "%", width: (100 / bins.length) + "%",
          y: 124 - height, height: Math.max(height, 1) }));
      }
      footer = tails.map(([label, n]) => label + " " + compactNumber(n)).join(" · ");
    }
  } else {
    const display = matrixDisplay(item, sample);
    if (display) {
      const { cells: matrix, high, clipped } = display;
      const pooled = key === "attention";
      matrix.forEach((row, r) => row.forEach(({ value, y, outside }, c) => {
        const shown = pooled && value === "masked" ? "Unavailable" :
          pooled && typeof value === "number" ? formatNumber(value) : compactNumber(value);
        labels.push("Row " + (r + 1) + " · column " + (c + 1) + " · " + shown + (outside ? " · Outside scale" : ""));
        marks.push(s("rect", { class: "grid-cell", x: (100 * c / row.length) + "%", y: (100 * r / matrix.length) + "%",
          width: (100 / row.length) + "%", height: (100 / matrix.length) + "%",
          fill: outside ? "var(--cursor)" : Number.isFinite(y) ? y < 0 ? "var(--third)" : "var(--compare)" : "url(#hatch)",
          "fill-opacity": Number.isFinite(y) ? 0.2 + Math.abs(y) / high * 0.8 : 1 }));
      }));
      footer = pooled ? "0 to " + formatNumber(high) + " · Hatched cells unavailable" :
        "−" + formatNumber(high) + " to +" + formatNumber(high) + " · Hatched cells masked or nonfinite";
      if (display.outside) footer += " · Solid ink outside scale";
      if (clipped) footer += " · Top left " + matrix.length + " × " + matrix[0].length;
    }
  }
  if (!marks.length) {
    place.textContent = footer || "No supported sample at this update.";
    return null;
  }
  let index = 0;
  /** @param {number} delta */
  function move(delta) {
    marks[index].classList.remove("grid-local-focus");
    index = Math.min(marks.length - 1, Math.max(0, index + delta));
    marks[index].classList.add("grid-local-focus");
    detail.textContent = labels[index];
    return labels[index];
  }
  marks.forEach((mark, i) => chart.append(on(mark, "pointerenter", () => move(i - index))));
  place.replaceChildren(chart, detail, h("small", null, footer));
  move(0);
  return move;
}

/**
 * @param {HTMLElement} place
 * @param {ExpertPage} page
 * @param {readonly ExpertColumn[]} columns
 * @param {StepRange} range
 * @param {number} width
 */
export function drawExperts(place, page, columns, range, width) {
  const first = page.expert_from ?? 0;
  const end = page.expert_to ?? page.descriptor.shape[0];
  const guide = drawTrace(place, { key: "experts", marks: [], spans: [], range, experts: { first, end } }, width, true);
  const ratio = Math.min(window.devicePixelRatio || 1, 2);
  const canvas = h("canvas", { class: "grid-heat", width: Math.round(width * ratio), height: 192 * ratio, "aria-hidden": "true" });
  const context = canvas.getContext?.("2d");
  if (!context) {
    place.textContent = "Inspect the expert counts in the table.";
    return null;
  }
  /** @param {string} name */
  const token = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  const surface = token("--surface");
  const accent = token("--compare");
  const empty = token("--axis");
  context.scale(ratio, ratio);
  const span = width - LEFT - RIGHT;
  const dx = span / (range.last - range.first + 1);
  const dy = HEIGHT / (end - first);
  const maximum = expertScale(columns);
  context.fillStyle = empty;
  for (let x = LEFT; x < LEFT + span; x += 5) {
    for (let y = TOP; y < BOTTOM; y += 5) context.fillRect(x, y, 1, 1);
  }
  for (const { values, step, idle } of columns) {
    if (!values.length || Number(step) < range.first || Number(step) > range.last) continue;
    const x = LEFT + (Number(step) - range.first) * dx;
    const w = Math.max(1 / ratio, dx);
    values.forEach((n, i) => {
      if (n == null) return;
      context.globalAlpha = 1;
      context.fillStyle = surface;
      context.fillRect(x, TOP + i * dy, w, dy);
      context.fillStyle = idle ? empty : accent;
      context.globalAlpha = idle ? 0.4 : 0.16 + 0.84 * countRatio(n, maximum);
      context.fillRect(x, TOP + i * dy, w, dy);
    });
    context.globalAlpha = 1;
  }
  place.append(canvas);
  return guide;
}
