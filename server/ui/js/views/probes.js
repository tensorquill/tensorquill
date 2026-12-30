import { h, on } from "../dom.js";
import { drawTrace, pointerStep } from "../grid.js";
import { utcText } from "../logic/words.js";
import { catalogFailure } from "../logic/catalog.js";
import { layerCursor, layerPlots, layerTarget, layerMove, layerStep, layerRange, currentProbeReports, resetProbeBinding } from "../logic/layer-plots.js";
import { probeDescriptor, probeEvidence, probePanel } from "../logic/probes.js";
import { probeReader } from "../probe-data.js";
import { localPlot, table } from "./local.js";

/** @import { WorkspaceContext } from "../../../types/app" */
/** @import { Inspection, InspectionPoint, Selection } from "../../../types/selection" */
/**
 * @typedef {import("../../../types/probes.js").ProbeInput} Input
 * @typedef {ReturnType<typeof probePanel>} Panel
 * @typedef {NonNullable<Panel["detail"]>} Detail
 * @typedef {import("../logic/layer-plots.js").Plot} Plot
 * @typedef {{key:string, peer?:string, folds:boolean[]}} DetailState
 * @typedef {{source:string, range?:Plot["range"]}} Zoom
 * @typedef {Pick<Inspection, "watch" | "current" | "hover"> & {choose:(action:"pin"|"move",point:InspectionPoint)=>void}} Inspect
 * @typedef {{probe?:string, probeTable?:import("./local.js").TableControls, probeDetail?:DetailState, probeZoom?:Zoom}} ProbePlace
 * @typedef {WorkspaceContext & {place:ProbePlace}} Context
 * @typedef {ReturnType<typeof probeReader>} Reader
 * @typedef {Exclude<Awaited<ReturnType<Reader["load"]>>,undefined|{unchanged:boolean}>} WindowData
 * @typedef {import("../logic/layer-plots.js").Reports} Reports
 */

/** @param {string} id @param {string} label @param {() => void} action @returns {HTMLButtonElement} */
function button(id, label, action) {
  return on(h("button", { type: "button", id }, label), "click", action);
}

/** @param {NonNullable<Detail["histogram"]>} histogram */
function distribution(histogram) {
  const plot = localPlot("distribution", "Histogram", {}, histogram.sample);
  return [plot, table({ title: "Bin counts and tails", columns: ["Interval", "Count"], rows: [...histogram.bins, ...histogram.tails] })];
}

/** @param {Panel["comparisons"]} options @param {DetailState} state */
function comparison(options, state) {
  const picker = h("select", { id: "probe-compare", "aria-label": "Comparison observation" },
    options.map((option) => h("option", { value: option.key }, option.label)));
  if (state.peer) picker.value = state.peer;
  const result = h("div");
  function display() {
    const other = options[picker.selectedIndex ?? 0];
    if (!other) {
      result.replaceChildren(h("p", null, "Previous comparison unavailable."));
      return;
    }
    state.peer = other.key;
    result.replaceChildren(h("p", null, other.reason));
    if (!other.eligible) return;
    if (other.table) result.append(table(other.table, true));
    result.append(table({ title: "Compared values", columns: ["Measure", "Selected", "Comparison"], rows: other.values }, true));
  }
  on(picker, "change", display);
  display();
  return h("section", { class: "probe-compare" }, h("h3", null, "Compare observations"), picker, result);
}

/** @param {Detail} detail @param {Panel["comparisons"]} comparisons @param {DetailState} state */
function details(detail, comparisons, state) {
  const { context, facts, tables, histogram } = detail;
  const matrix = "matrix" in detail && detail.matrix;
  const region = h("div", null, h("p", null, context));
  if (histogram) region.append(...distribution(histogram));
  if (matrix) region.append(localPlot("attention", "Pooled attention", matrix.item, matrix.sample));
  if (facts.length) region.append(h("dl", null, facts.map(([label, value]) => [h("dt", null, label), h("dd", null, value)])));
  region.append(...tables.map((entry) => table(entry, true)));
  if (comparisons.length) region.append(comparison(comparisons, state));
  for (const [i, fold] of region.querySelectorAll("details").entries()) {
    if (state.folds[i] != null) fold.open = state.folds[i];
    on(fold, "toggle", () => { state.folds[i] = fold.open; });
  }
  return region;
}

/** @param {HTMLElement} holder @param {Plot[]} plots @param {Inspect} inspect @param {Zoom} state */
function traces(holder, plots, inspect, state) {
  const main = plots[0];
  const extent = main.range;
  let range = state.range ?? extent;
  const field = h("input", { type: "text", id: "probe-step", inputmode: "numeric", autocomplete: "off" });
  const message = h("span", { role: "status", class: "small" });
  function commit() {
    const point = layerStep(main, field.value);
    message.textContent = point ? "" : "Enter a step from " + extent.first + " to " + extent.last + ".";
    if (point) inspect.choose("pin", point);
  }
  on(field, "keydown", /** @param {KeyboardEvent} event */ (event) => {
    if (event.key === "Enter") {
      event.preventDefault();
      commit();
    }
  });
  /** @param {number} direction */
  function zoom(direction) {
    const { step } = layerCursor(main, inspect.current());
    state.range = range = layerRange(extent, range, step, direction);
    for (const chart of charts) chart.resize();
  }
  const controls = h("div", { class: "grid-bar probe-zoom" }, h("label", null, "Step ", field),
    button("probe-commit", "Pin", commit), button("probe-closer", "Zoom in", () => zoom(1)),
    button("probe-wider", "Zoom out", () => zoom(-1)), button("probe-reset", "Reset zoom", () => zoom(0)), message);
  const charts = plots.map((plot) => {
    const output = h("span", { class: "grid-value" });
    const area = h("div", { id: "probe-" + plot.key, class: "grid-plot", role: "group", tabindex: 0,
      "aria-label": plot.label + " · use arrows to inspect and Enter to pin" });
    const panel = h("section", { class: "grid-panel" }, h("div", { class: "grid-bar" }, h("h4", null, plot.label), output), area);
    /** @type {import("../../../types/chart").TraceGuide | undefined} */
    let guide;
    /** @param {Selection} selection */
    function draw(selection) {
      const { step, amount, label } = layerCursor(plot, selection);
      guide?.(step, !!selection.pin && !selection.preview, amount);
      output.textContent = label;
    }
    function resize() {
      if (area.clientWidth <= 100) return;
      guide = drawTrace(area, { ...plot, range, experts: null, population: null }, area.clientWidth);
      draw(inspect.current());
    }
    const observer = new ResizeObserver(resize);
    observer.observe(area);
    on(area, "pointermove", /** @param {PointerEvent} event */ (event) => {
      const step = pointerStep(area, event, range);
      if (step != null) inspect.hover(layerTarget(plot, step));
    });
    on(area, "click", /** @param {MouseEvent} event */ (event) => {
      const step = pointerStep(area, event, range);
      if (step != null) inspect.choose("pin", layerTarget(plot, step));
    });
    on(area, "keydown", /** @param {KeyboardEvent} event */ (event) => {
      const { step } = layerCursor(plot, inspect.current());
      if (event.key === "Enter" && step != null) inspect.choose("pin", layerTarget(plot, step));
      else if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
        const next = layerMove(plot, step, event.key === "ArrowLeft" ? -1 : 1);
        if (next !== null) inspect.choose("move", layerTarget(plot, next));
      } else return;
      event.preventDefault();
    });
    return { panel, draw, observer, resize };
  });
  holder.replaceChildren(controls, h("div", { class: "grid-list" }, charts.map((chart) => chart.panel)));
  return {
    /** @param {Selection} selection */
    draw(selection) {
      const { step } = layerCursor(main, selection);
      if (document.activeElement !== field) field.value = step ?? "";
      if (step != null && (Number(step) < range.first || Number(step) > range.last)) zoom(0);
      for (const chart of charts) chart.draw(selection);
    },
    close() { for (const chart of charts) chart.observer.disconnect(); },
  };
}

/**
 * @param {string} run @param {Context} ctx @param {Omit<Input,"run">} input
 * @param {HTMLElement} holder @param {()=>boolean} current @param {string|null|undefined} focus
 */
function observations(run, ctx, input, holder, current, focus) {
  const evidence = probeEvidence({ run, ...input });
  const { place } = ctx;
  /** @type {Inspect} */
  const inspect = {
    watch: ctx.inspect.watch, current: ctx.inspect.current,
    hover: (point) => { if (current()) ctx.inspect.hover(point); },
    choose: (action, point) => { if (current()) ctx.inspect.choose(action, point); },
  };
  const status = h("p", { role: "status" });
  const model = probePanel(evidence, inspect.current(), place.probe);
  const rows = model.rows;
  const detail = h("div", { class: "probe-detail" });
  const graphs = h("div");
  const picker = h("select", { id: "probe-select", "aria-label": "Observation" },
    h("option", { value: "", disabled: true }, "Choose an observation"), model.choices.map(({ label, key }) => h("option", { value: key }, label)));
  /** @param {Panel["rows"][number]|undefined} row */
  function pin(row) {
    if (!row?.target || !current()) return;
    place.probe = row.key;
    inspect.choose("pin", row.target);
  }
  on(picker, "change", () => pin(rows.find((row) => row.key === picker.value)));
  const buttons = rows.map((row) => {
    const pick = button("probe-pick-" + encodeURIComponent(row.key), row.step, () => pin(row));
    pick.setAttribute("aria-label", row.label);
    pick.setAttribute("aria-pressed", "false");
    pick.disabled = !row.target;
    if (row.target) on(pick, "pointerenter", () => inspect.hover(row.target));
    return pick;
  });
  /** @type {import("./local.js").TableControls} */
  const controls = place.probeTable ??= {};
  const restorePage = controls.page != null;
  const focusedRow = buttons.findIndex((pick) => pick.getAttribute("id") === focus);
  const list = table({ title: "Observations", columns: ["Step", "Layer", "Stage", "Rank", "Attached", "Status"],
    rows: rows.map((row, i) => [buttons[i], row.layer, row.stage, row.rank, row.attachment, row.status]) }, controls.open ?? true, controls);
  on(list, "toggle", () => { controls.open = list.open; });
  const location = h("p", { class: "small", role: "status" });
  const split = h("div", { class: "probe-split" }, list, h("div", { class: "probe-readout" }, location, graphs, detail));
  holder.replaceChildren(status, ...(rows.length ? [picker, split] : []), ...model.tables.map((entry) => table(entry, true)));
  /** @type {string|undefined} */
  let active;
  /** @type {string|undefined} */
  let source;
  /** @type {ReturnType<typeof traces>|null} */
  let charts = null;
  /** @type {HTMLButtonElement|undefined} */
  let previous;
  let index = -1;
  const observer = new ResizeObserver(() => {
    if (previous && list.contains(previous) && (document.activeElement === previous || !list.contains(document.activeElement))) {
      controls.reveal?.(index);
    }
  });
  observer.observe(list);
  let initial = true, deferred = false;
  const stop = inspect.watch((selection) => {
    if (!initial && !current()) {
      deferred = true;
      return;
    }
    const preservePage = initial && restorePage;
    initial = false;
    const view = probePanel(evidence, selection, place.probe);
    if (!rows.length) status.textContent = view.status;
    const next = view.detail?.key;
    location.textContent = view.detail ? "Attempt " + view.detail.target.sample.attempt + " · " + view.status : view.status;
    picker.value = next ?? "";
    if (active !== next) {
      active = next;
      index = rows.findIndex((row) => row.key === next);
      previous?.setAttribute("aria-pressed", "false");
      previous = buttons[index];
      previous?.setAttribute("aria-pressed", "true");
      if (previous && !preservePage && !list.contains(document.activeElement)) controls.reveal?.(index);
      if (view.detail) {
        if (!place.probeDetail || place.probeDetail.key !== view.detail.key) place.probeDetail = { key: view.detail.key, folds: [] };
        detail.replaceChildren(details(view.detail, view.comparisons, place.probeDetail));
      } else detail.replaceChildren();
    }
    const line = view.series?.[0];
    const key = line && JSON.stringify([line.rank, line.attempt, line.label, line.items[0]?.target]);
    if (key !== source) {
      source = key;
      charts?.close();
      graphs.replaceChildren();
      const plots = layerPlots(view.series ?? [], evidence.complete);
      if (place.probeZoom?.source !== key) place.probeZoom = { source: key };
      charts = plots.length ? traces(graphs, plots, inspect, place.probeZoom) : null;
    }
    charts?.draw(selection);
  });
  if (focusedRow >= 0) controls.reveal?.(focusedRow);
  if (focus) {
    const target = Array.from(holder.querySelectorAll("[id]")).find((node) => node.getAttribute("id") === focus);
    (/** @type {HTMLElement | undefined} */ (target) ?? picker).focus({ preventScroll: true });
  }
  return {
    deferred: () => deferred,
    close() {
      observer.disconnect();
      delete controls.reveal;
      stop();
      charts?.close();
    },
  };
}

/** @param {string} run @param {Context} ctx @param {Parameters<typeof probeReader>[2]} [request] */
export function modelProbes(run, ctx, request) {
  const reader = probeReader(run, probeDescriptor, request);
  const holder = h("fieldset", { class: "probe-results" });
  const notice = h("p", { role: "status" });
  const refresh = button("probe-refresh", "Refresh probes", () => load());
  const more = button("probe-more", "Next window", () => load(snapshot?.next));
  more.hidden = true;
  const local = button("probe-local", "Open local evidence", () => {
    const toggle = document.querySelector(".local-toggle");
    if (toggle instanceof HTMLElement && toggle.getAttribute("aria-expanded") === "false") toggle.click();
    else document.querySelector(".local-choice")?.querySelector("button")?.focus();
  });
  const element = h("section", { class: "probes local-panel", "aria-labelledby": "probes-heading" },
    h("div", { class: "grid-bar" }, h("h2", { id: "probes-heading" }, "Activations and model probes"), refresh, more),
    notice, holder, h("div", { class: "probe-import" }, local,
      h("span", null, "Inspect trace windows, precision replays and representation summaries separately.")));
  on(element, "keydown", /** @param {KeyboardEvent} event */ (event) => {
    if (event.key === "Escape" && !(event.target instanceof HTMLSelectElement)) ctx.inspect.choose("escape");
  });
  /** @type {WindowData|undefined} */
  let snapshot;
  /** @type {Reports["reports"]} */
  let reports = [];
  /** @type {Reports["reports"]} */
  let shownReports = [];
  /** @type {ReturnType<typeof observations>|undefined} */
  let view;
  /** @type {number|undefined} */
  let at;
  /** @type {object|null} */
  let pending;
  let waiting = false, fresh = false, closed = false;
  const valid = () => !closed && !ctx.signal?.aborted && ctx.current() && !document.hidden;
  let restore = ctx.place.focus?.id;
  let resume = "";
  function show() {
    if (!snapshot) return;
    const active = document.activeElement;
    const returning = restore?.startsWith("probe-") && (active === document.body || active?.id === "main");
    const id = active && holder.contains(active) ? active.getAttribute("id") : returning ? restore :
      active === document.body || active?.id === "main" ? resume : null;
    restore = undefined;
    view?.close();
    const source = snapshot, bound = reports;
    view = observations(run, ctx, { ...snapshot, reports }, holder, () =>
      source === snapshot && bound === shownReports && fresh && valid(), id);
    if (returning && ctx.place.y) window.scrollTo?.(0, ctx.place.y);
    shownReports = reports;
  }
  function pause() {
    fresh = false;
    pending = null;
    reader.cancel();
    ctx.inspect.cancel();
    element.removeAttribute("aria-busy");
    const active = document.activeElement;
    if (active && holder.contains(active)) resume = active.getAttribute("id") ?? "";
    holder.inert = holder.disabled = true;
    holder.setAttribute("aria-disabled", "true");
    more.disabled = true;
    notice.textContent = at ? "Last read " + utcText(at) : "Reading layer and probe measurements…";
  }
  /** @param {boolean} cancel */
  function revoke(cancel) {
    snapshot = undefined;
    reports = [];
    if (cancel) {
      pause();
      if (!at) notice.textContent = catalogFailure({ status: 409 });
    }
  }
  function begin() {
    ctx.signal?.addEventListener("abort", pause, { once: true });
    waiting = refresh.disabled = true;
    pause();
  }
  /** @param {unknown} error */
  function fail(error) {
    holder.inert = holder.disabled = true;
    const { pin, preview } = ctx.inspect.current();
    if ((pin?.generation && pin.generation === snapshot?.generation) || preview?.generation) ctx.inspect.choose("invalidate");
    notice.textContent = catalogFailure(/** @type {Parameters<typeof catalogFailure>[0]} */ (error), at);
  }
  function stale() {
    begin();
    fail({});
  }
  /** @param {Parameters<Reader["load"]>[0]} [cursor] */
  async function load(cursor, recheck = false) {
    if (waiting || !valid()) return;
    pause();
    const mine = pending = {};
    element.setAttribute("aria-busy", "true");
    try {
      const result = await reader.load(cursor, recheck ? snapshot?.generation : null);
      if (!result || pending !== mine || !valid()) return;
      if (!snapshot && !("generation" in result)) return;
      holder.inert = holder.disabled = false;
      if ("generation" in result) {
        const { pin, preview } = ctx.inspect.current();
        const point = pin ?? preview;
        if (resetProbeBinding(point, result.generation, !cursor && result.partial)) ctx.inspect.choose("invalidate");
        snapshot = result;
        show();
        more.hidden = !snapshot.next;
      } else if (view?.deferred() || shownReports.length !== reports.length || reports.some((report, i) => report !== shownReports[i])) {
        show();
      } else if (resume && document.activeElement === document.body) {
        document.getElementById(resume)?.focus({ preventScroll: true });
      }
      resume = "";
      if (!snapshot) return;
      fresh = true;
      holder.removeAttribute("aria-disabled");
      more.disabled = false;
      at = Date.now();
      notice.textContent = snapshot.limited ? "Probe history limit reached. Unverified observations are withheld." :
        snapshot.partial ? "Partial window. Refresh to return to the first observations." : "";
    } catch (error) {
      if (pending === mine && valid()) fail(error);
    } finally {
      if (pending === mine) {
        pending = null;
        element.removeAttribute("aria-busy");
      }
    }
  }
  function visibility() {
    if (document.hidden) pause();
    else load(null, true);
  }
  if (!ctx.signal) document.addEventListener("visibilitychange", visibility);
  ctx.onTeardown(() => {
    closed = true;
    pause();
    view?.close();
    ctx.signal?.removeEventListener("abort", pause);
    document.removeEventListener?.("visibilitychange", visibility);
  });
  /** @param {Reports} data */
  function update(data) {
    reports = currentProbeReports(data);
    return load(null, true);
  }
  return { element, begin, stale, revoke,
    /** @param {Reports} data */
    refresh(data) {
      waiting = refresh.disabled = false;
      return update(data);
    },
    /** @param {Reports} data */
    reports(data) {
      if (!waiting) return update(data);
    },
  };
}

export { details as probeDetails };
