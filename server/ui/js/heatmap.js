import { apiPath, queryPath, read, ReadFailure } from "./api.js";
import { h, on } from "./dom.js";
import {
  stepAtPixel, canvasPoint, formatStep, HEATMAP_EMPTY, HEATMAP_HINT, heatmapCell, heatmapCellAt, heatmapCellText, heatmapColour, heatmapGeometry, heatmapLabel, heatmapLegend,
  heatmapMarks, heatmapRowLabels, heatmapSummary, heatmapTitle, niceTicks, routerQuery,
} from "./logic.js";
import { gutter, RIGHT } from "./ribbon.js";

/** @import { HeatLegend, RouterData, RouterSpec } from "../../types/chart" */
/** @import { StepRange } from "../../types/selection" */
/** @import { Context } from "../../types/app" */
/** @import { IncidentClass } from "../../types/evidence" */
/** @import { LastKnown } from "./logic/freshness.js" */

const TALLEST = 360;
const TOP = 16;
const BELOW = 6;
const AXIS = 22;

/** @param {string} name */
function token(name) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

function heatScale() {
  return { fewer: token("--heat-low"), even: token("--heat-mid"), more: token("--heat-high") };
}

/** @param {HeatLegend} item */
function swatch(item) {
  const canvas = h("canvas", { class: "heatmap-swatch", width: 14, height: 14, "aria-hidden": "true" });
  const ctx = canvas.getContext ? canvas.getContext("2d") : null;
  if (!ctx) return canvas;
  if (item.colour) {
    ctx.fillStyle = item.colour;
    ctx.fillRect(0, 0, 14, 14);
  } else if (item.split) {
    ctx.fillStyle = item.split.fewer;
    ctx.fillRect(0, 0, 14, 7);
    ctx.fillStyle = item.split.more;
    ctx.fillRect(0, 7, 14, 7);
  } else if (item.empty) {
    empty(ctx, HEATMAP_EMPTY[item.empty], 0, 0, 14, 14);
  } else if (item.tick) {
    ctx.fillStyle = token("--ink");
    ctx.fillRect(6, 1, 2, 12);
  }
  ctx.strokeStyle = token("--rule");
  ctx.strokeRect(0.5, 0.5, 13, 13);
  return canvas;
}

/**
 * @param {CanvasRenderingContext2D} ctx
 * @param {string} pattern
 * @param {number} x
 * @param {number} y
 * @param {number} width
 * @param {number} height
 */
function empty(ctx, pattern, x, y, width, height) {
  if (pattern === "hatch") hatch(ctx, x, y, width, height);
  else if (pattern === "dots") dots(ctx, x, y, width, height);
}

/**
 * @param {CanvasRenderingContext2D} ctx
 * @param {number} x
 * @param {number} y
 * @param {number} width
 * @param {number} height
 */
function dots(ctx, x, y, width, height) {
  ctx.save();
  ctx.beginPath();
  ctx.rect(x, y, width, height);
  ctx.clip();
  ctx.fillStyle = token("--soft");
  for (let across = Math.floor(x / 4) * 4 + 1; across < x + width; across += 4) {
    for (let down = Math.floor(y / 4) * 4 + 1; down < y + height; down += 4) ctx.fillRect(across, down, 1, 1);
  }
  ctx.restore();
}

/**
 * @param {CanvasRenderingContext2D} ctx
 * @param {number} x
 * @param {number} y
 * @param {number} width
 * @param {number} height
 */
function hatch(ctx, x, y, width, height) {
  ctx.save();
  ctx.beginPath();
  ctx.rect(x, y, width, height);
  ctx.clip();
  ctx.strokeStyle = token("--soft");
  ctx.lineWidth = 1;
  for (let at = -height; at < width; at += 4) {
    ctx.beginPath();
    ctx.moveTo(x + at, y + height);
    ctx.lineTo(x + at + height, y);
    ctx.stroke();
  }
  ctx.restore();
}

/**
 * @param {HTMLElement} part
 * @param {{run: string, rank: number, spec: RouterSpec, extent: StepRange, span: StepRange, cls: IncidentClass, step: number | null, ctx: Context}} options
 */
export function routerHeatmap(part, options) {
  const { run, rank, spec, extent, span, cls, step, ctx } = options;
  const holder = h("div", { class: "heatmap" });
  const canvas = h("canvas", { class: "heatmap-canvas", role: "img" });
  const hover = h("p", { class: "heatmap-hover", "aria-live": "polite" }, HEATMAP_HINT);
  const legend = h("ul", { class: "heatmap-legend" });
  const summary = h("ul", { class: "heatmap-summary" });
  holder.append(canvas);
  part.replaceChildren(h("div", { class: "chart-head" }, h("h2", { class: "label" }, heatmapTitle(spec.router)),
    h("span", { class: "soft small" }, " rank " + rank)), holder, hover, legend, summary);
  let seq = 0;
  /** @type {RouterData | null} */
  let matrix = null;
  let range = { first: extent.first, last: extent.last };
  /** @type {ReturnType<typeof heatmapGeometry> | null} */
  let geometry = null;
  let lastWidth = 0;
  /** @type {{width: number, height: number, ratio: number} | null} */
  let drawn = null;
  /** @type {LastKnown | null} */
  let known = null;
  function hideSurface() {
    drawn = null;
    canvas.hidden = hover.hidden = legend.hidden = true;
    hover.textContent = HEATMAP_HINT;
  }
  hideSurface();
  canvas.oncontextlost = hideSurface;
  canvas.oncontextrestored = repaint;

  function paint() {
    if (!matrix || matrix.experts == null || !Number.isFinite(matrix.experts)) {
      geometry = null;
      return hideSurface();
    }
    const width = Math.max(260, holder.clientWidth || 800);
    lastWidth = width;
    const x0 = gutter();
    const x1 = width - RIGHT;
    const ratio = window.devicePixelRatio || 1;
    geometry = heatmapGeometry(matrix, range, x0, x1, TALLEST, spec, ratio, TOP);
    const g = canvas.getContext?.("2d");
    if (!g || g.isContextLost?.()) return hideSurface();
    const height = TOP + geometry.height + BELOW + AXIS;
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(height * ratio);
    g.setTransform(ratio, 0, 0, ratio, 0, 0);
    g.clearRect(0, 0, width, height);
    const scale = heatScale();
    /** @param {number} value */
    const snap = (value) => Math.round(value * ratio) / ratio;
    for (const place of geometry.paintedColumns) {
      const column = matrix.columns[place.at];
      const left = place.left;
      const wide = place.right - place.left;
      for (const place of geometry.painted) {
        const row = place.row;
        const cell = heatmapCell(column, row.first, matrix.experts, row.last);
        const top = place.top;
        const tall = place.bottom - place.top;
        if (cell.state === "read" && cell.split) {
          const half = Math.max(1 / ratio, snap(tall / 2));
          g.fillStyle = heatmapColour(cell.split.fewer, scale);
          g.fillRect(left, top, wide, half);
          g.fillStyle = heatmapColour(cell.split.more, scale);
          g.fillRect(left, top + half, wide, Math.max(1 / ratio, tall - half));
        } else if (cell.state === "read") {
          g.fillStyle = heatmapColour(cell.value, scale);
          g.fillRect(left, top, wide, tall);
        } else {
          empty(g, HEATMAP_EMPTY[cell.state], left, top, wide, tall);
        }
      }
    }
    const ink = token("--ink");
    const soft = token("--soft");
    const font = token("--font");
    g.strokeStyle = token("--rule");
    g.lineWidth = 1;
    g.strokeRect(x0 + 0.5, TOP + 0.5, Math.max(0, x1 - x0 - 1), geometry.height);
    g.textAlign = "right";
    g.textBaseline = "middle";
    for (const place of geometry.painted) {
      if (!place.row.holds) continue;
      g.fillStyle = ink;
      g.fillRect(x0 - 3, place.top, 2, Math.max(1 / ratio, place.bottom - place.top));
    }
    for (const label of heatmapRowLabels(geometry.rows, geometry.featured, 12).labels) {
      const y = TOP + label.y;
      g.fillStyle = label.named ? ink : soft;
      g.font = (label.named ? "600 " : "") + "11px " + font;
      g.fillText(String(label.expert), x0 - 8, y);
      g.fillRect(x0 - 5, Math.round(y) - 0.5, 4, 1);
    }
    const colour = token("--" + (cls === "unknown" ? "soft" : cls));
    const marks = heatmapMarks(span, step, range, geometry.x, geometry.height);
    g.fillStyle = colour;
    if (marks.bracket) {
      const from = Math.round(marks.bracket.from);
      const wideMark = Math.max(1, Math.round(marks.bracket.to) - from);
      const { above, below } = marks.bracket;
      for (const [y, tick] of [[TOP + above, TOP + above - 3], [TOP + below, TOP + below]]) {
        g.fillRect(from, y, wideMark, 2);
        g.fillRect(from, tick, 1, 5);
        g.fillRect(from + wideMark - 1, tick, 1, 5);
      }
    }
    if (marks.tip !== null) {
      g.beginPath();
      g.moveTo(marks.tip - 5, 0);
      g.lineTo(marks.tip + 5, 0);
      g.lineTo(marks.tip, TOP - 6);
      g.closePath();
      g.fill();
    }
    g.fillStyle = soft;
    g.font = "11px " + font;
    g.textAlign = "center";
    g.textBaseline = "top";
    for (const tick of niceTicks(range.first, range.last, Math.max(2, Math.floor((x1 - x0) / 110)))) {
      const x = geometry.x(tick + 0.5);
      g.fillRect(Math.round(x), TOP + geometry.height + BELOW, 1, 4);
      g.fillText(formatStep(tick), x, TOP + geometry.height + BELOW + 6);
    }
    drawn = { width: canvas.width / ratio, height: canvas.height / ratio, ratio };
    canvas.hidden = hover.hidden = legend.hidden = false;
  }

  function words() {
    const band = geometry ? geometry.band : 1;
    const marked = geometry ? geometry.rows.some((row) => row.holds > 0) : false;
    legend.replaceChildren(...heatmapLegend(heatScale(), band, marked).map((item) => h("li", null, swatch(item), h("span", null, item.label))));
    const lines = heatmapSummary(matrix, spec, geometry || band);
    if (known) lines[0] = known.lead(lines[0]);
    summary.replaceChildren(...lines.map((line) => h("li", null, line)));
    const label = heatmapLabel(spec.router, range, geometry);
    canvas.setAttribute("aria-label", known ? known.lead(label) : label);
  }

  /** @param {MouseEvent} event */
  function hit(event) {
    if (!geometry || !drawn || !matrix || matrix.experts == null || !Number.isFinite(matrix.experts)) return;
    const place = canvasPoint(event.clientX, event.clientY, canvas.getBoundingClientRect(), drawn);
    const cell = heatmapCellAt(geometry, place.x, place.y);
    if (!cell) return;
    return { cell, step: stepAtPixel(place.x, geometry.x(range.first), geometry.x(range.last + 1), range) };
  }
  /** @param {PointerEvent} event */
  function point(event) {
    const cell = hit(event)?.cell;
    if (!cell || !matrix || matrix.experts == null) return;
    hover.textContent = heatmapCellText(matrix, cell.at, cell.row.first, cell.row.last, cell.row.holds);
  }
  on(canvas, "pointermove", point);
  on(canvas, "pointerdown", point);
  on(canvas, "pointerleave", (event) => {
    if (event.pointerType !== "touch") hover.textContent = HEATMAP_HINT;
  });

  function repaint() {
    if (!matrix) return;
    paint();
    words();
  }

  const observer = typeof ResizeObserver === "function" ? new ResizeObserver(() => {
    if (matrix && Math.max(260, holder.clientWidth || 800) !== lastWidth) repaint();
  }) : null;
  if (observer) observer.observe(holder);

  /** @type {AbortController | undefined} */
  let request;
  /** @param {{from: number, to: number} | null} [zoom] */
  async function draw(zoom) {
    request?.abort();
    request = new AbortController();
    const signal = ctx.signal ? AbortSignal.any([request.signal, ctx.signal]) : request.signal;
    const mine = ++seq;
    const requested = zoom ? { first: zoom.from, last: zoom.to } : { first: extent.first, last: extent.last };
    const points = Math.round((holder.clientWidth || 800) - gutter() - RIGHT);
    /** @type {RouterData} */
    let answer;
    try {
      answer = await read(queryPath(apiPath("runs", run, "ranks", rank, "router"),
        routerQuery(spec.router, { from: requested.first, to: requested.last + 1, points })), { signal });
    } catch (error) {
      if (signal.aborted || mine !== seq || !ctx.current()) return null;
      const failure = error instanceof ReadFailure ? error : null;
      matrix = null;
      geometry = null;
      legend.replaceChildren();
      summary.replaceChildren();
      hideSurface();
      holder.replaceChildren(h("div", { class: "error" }, h("p", null, h("span", { class: "code" }, failure?.path || "the router's counts"),
        " " + (failure?.status ? "answered " + failure.status + (failure.code ? " (" + failure.code + ")" : "") : "did not answer") + "."),
        error instanceof Error && error.message ? h("p", { class: "soft" }, error.message) : null));
      return error;
    }
    if (signal.aborted || mine !== seq || !ctx.current()) return null;
    range = requested;
    matrix = answer;
    if (!holder.contains(canvas)) holder.replaceChildren(canvas);
    hover.textContent = HEATMAP_HINT;
    repaint();
    return null;
  }

  return {
    draw,
    canvas, holder, hit, top: TOP,
    geometry: () => drawn && geometry,
    repaint,
    /** @param {LastKnown} lastKnownOf */
    stale(lastKnownOf) {
      known = lastKnownOf;
      if (matrix) words();
    },
    release() {
      request?.abort();
      seq += 1;
      canvas.oncontextlost = canvas.oncontextrestored = null;
      if (observer) observer.disconnect();
    },
  };
}
