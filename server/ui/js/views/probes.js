import { h, on, s } from "../dom.js";
import { plotClick } from "./training-plots.js";
import { drawTrace, pointerStep } from "../grid.js";
import { formatNumber, utcText } from "../logic/words.js";
import { catalogFailure } from "../logic/catalog.js";
import { layerCursor, layerPlots, layerTarget, layerMove, layerStep, layerRange, currentProbeReports, resetProbeBinding } from "../logic/layer-plots.js";
import { matchedCounts, probeDescriptor, probeEvidence, probePanel } from "../logic/probes.js";
import { probeReader } from "../probe-data.js";
import { modelTrace, modelControls } from "./parameters-charts.js";
import { localPlot, table } from "./local.js";

/** @import { WorkspaceContext } from "../../../types/app" */
/** @import { Inspection, InspectionPoint, Selection } from "../../../types/selection" */
/**
 * @typedef {import("../../../types/probes.js").ProbeInput} Input
 * @typedef {ReturnType<typeof probePanel>} Panel
 * @typedef {NonNullable<Panel["detail"]>} Detail
 * @typedef {import("../logic/layer-plots.js").Plot} Plot
 * @typedef {{key:string, peer?:string, folds:boolean[], compared?:Map<string, boolean>}} DetailState
 * @typedef {{source:string, range?:Plot["range"]}} Zoom
 * @typedef {Pick<Inspection, "watch" | "current" | "hover"> & {choose:(action:"pin"|"move",point:InspectionPoint)=>void}} Inspect
 * @typedef {{probe?:string, probeSearch?:string, probeExact?:Set<string>, probeTable?:import("./local.js").TableControls, probeDetails?:{scope:string, entries:Map<string, DetailState>}, probeZoom?:Zoom}} ProbePlace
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

/** @param {ReturnType<typeof matchedCounts>} rows */
function countComparison(rows) {
  /** @param {number} width @param {string|number} count */
  const cell = (width, count) => h("td", null, h("div", null,
    s("svg", { width: "100%", height: 8, "aria-hidden": "true" },
      s("rect", { width: "100%", height: 8, fill: "var(--rule)" }),
      s("rect", { width: width * 100 + "%", height: 8, fill: "currentColor" })), h("span", null, count)));
  return h("div", { class: "local-scroll matched-counts", role: "region", tabindex: 0, "aria-label": "Counts on a shared scale" },
    h("table", null, h("thead", null, h("tr", null, ["Range", "Selected", "Comparison"].map(label => h("th", { scope:"col" }, label)))),
      h("tbody", null, rows.map(row => h("tr", { class:row.firstTail && "first-tail" },
        h("td", null, row.label), cell(row.left,row.selected), cell(row.right,row.comparison))))));
}

/** @param {Panel["comparisons"]} options @param {DetailState} state @param {Detail["histogram"]} histogram */
function comparison(options, state, histogram) {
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
    if (histogram && other.histogram) result.append(countComparison(matchedCounts(histogram, other.histogram)));
    const compared = state.compared ??= new Map();
    const fold = table({ title: "Compared values", columns: ["Measure", "Selected", "Comparison"], rows: other.values },
      compared.get(other.key) ?? !other.table);
    on(fold, "toggle", () => compared.set(other.key, fold.open));
    result.append(fold);
  }
  on(picker, "change", display);
  display();
  return h("section", { class: "probe-compare" }, h("h3", null, "Compare observations"), picker, result);
}

/** @param {Detail} detail @param {Panel["comparisons"]} comparisons @param {DetailState} state @param {Map<string, DetailState>} [entries] */
function details(detail, comparisons, state, entries) {
  const { context, facts, tables, histogram } = detail;
  const matrix = "matrix" in detail && detail.matrix;
  const region = h("div", null, h("p", null, context));
  if (histogram) region.append(...distribution(histogram));
  if (matrix) region.append(localPlot("attention", "Pooled attention", matrix.item, matrix.sample));
  if (facts.length) {
    const exact = h("dl");
    const readings = h("dl", { class: "probe-stats" });
    for (const [label, value] of facts) {
      const shown = typeof value === "number" && !Number.isInteger(value) ? formatNumber(value) : value;
      if (String(shown) !== String(value)) exact.append(h("dt", null, label), h("dd", null, value));
      readings.append(h("div", null, h("dt", null, label), h("dd", null, shown)));
    }
    region.append(readings);
    if (exact.childElementCount) region.append(h("details", { class: "probe-precision" }, h("summary", null, "Exact statistics"), exact));
  }
  region.append(...tables.map((entry) => table(entry, !matrix)));
  for (const [i, fold] of region.querySelectorAll("details").entries()) {
    if (state.folds[i] != null) fold.open = state.folds[i];
    const initial = fold.open;
    on(fold, "toggle", () => {
      if (fold.open !== initial) entries?.set(state.key, state);
      state.folds[i] = fold.open;
    });
  }
  if (comparisons.length) {
    entries?.set(state.key, state);
    region.append(comparison(comparisons, state, histogram));
  }
  return region;
}

/** @param {HTMLElement} holder @param {Plot[]} plots @param {Inspect} inspect @param {Zoom} state @param {Set<string>} opened
 * @param {ReturnType<typeof modelControls>} tools @param {()=>boolean} active */
function traces(holder, plots, inspect, state, opened, tools, active) {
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
    setRange(layerRange(extent, range, step, direction));
    tools.sync();
  }
  /** @param {Plot["range"]} next */
  function setRange(next) {
    state.range = range = next;
    for (const chart of charts) chart.resize();
  }
  const controls = h("div", { class: "grid-bar probe-zoom" }, h("label", null, "Step ", field),
    button("probe-commit", "Pin", commit), button("probe-closer", "Zoom in", () => zoom(1)),
    button("probe-wider", "Zoom out", () => zoom(-1)), button("probe-reset", "Reset zoom", () => zoom(0)), message);
  const charts = plots.map((plot) => {
    const area = h("div", { id: "probe-" + plot.key, class: "grid-plot", role: "group", tabindex: 0,
      "aria-label": plot.label + " · use arrows to inspect and Enter to pin" });
    const { panel, display, exact } = modelTrace(h("h4", null, plot.label), area, "probe-value-" + plot.key);
    const identity = JSON.stringify([plot.scope.rank, plot.scope.sample.attempt, plot.key, plot.label]);
    exact.open = opened.has(identity);
    function remember() {
      if (exact.open) opened.add(identity);
      else opened.delete(identity);
    }
    /** @type {import("../../../types/chart").TraceGuide | undefined} */
    let guide;
    /** @param {Selection} selection */
    function draw(selection) {
      const cursor = layerCursor(plot, selection);
      guide?.(cursor.step, !!selection.pin && !selection.preview, cursor.amount);
      display(cursor);
    }
    function resize() {
      if (area.clientWidth <= 100) return;
      guide = drawTrace(area, { ...plot, range, experts: null, population: null }, area.clientWidth, true);
      draw(inspect.current());
    }
    const observer = new ResizeObserver(resize);
    observer.observe(area);
    on(area, "pointermove", /** @param {PointerEvent} event */ (event) => {
      const step = pointerStep(area, event, range);
      if (step != null) inspect.hover(layerTarget(plot, step));
    });
    plotClick(area, (event) => {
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
    return { panel, draw, observer, resize, remember };
  });
  const release = tools.bind("probes", { scope:main.scope, extent, bar:controls, active,
    pin:step => inspect.choose("pin", layerTarget(main,step)), range:() => range, setRange });
  holder.replaceChildren(controls, h("div", { class: "grid-list" }, charts.map((chart) => chart.panel)));
  return {
    /** @param {Selection} selection */
    draw(selection) {
      const { step } = layerCursor(main, selection);
      tools.sync();
      if (document.activeElement !== field) field.value = step ?? "";
      if (step != null && (Number(step) < range.first || Number(step) > range.last)) zoom(0);
      for (const chart of charts) chart.draw(selection);
    },
    close() { release(); for (const chart of charts) { chart.remember(); chart.observer.disconnect(); } },
  };
}

/**
 * @param {string} run @param {Context} ctx @param {Omit<Input,"run">} input
 * @param {HTMLElement} holder @param {()=>boolean} current @param {string|null|undefined} focus
 */
function observations(run, ctx, input, holder, current, focus) {
  const evidence = probeEvidence({ run, ...input });
  const { place } = ctx;
  const scope = JSON.stringify([run, evidence.generation, evidence.history]);
  if (place.probeDetails?.scope !== scope) place.probeDetails = { scope, entries: new Map() };
  const { entries } = place.probeDetails;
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
  const picker = h("select", { id: "probe-select", "aria-label": "Observation" });
  const search = h("input", { type: "search", id: "probe-search", placeholder: "Layer or step", "aria-label": "Filter observations", autocomplete: "off" });
  search.value = place.probeSearch ?? "";
  function options() {
    place.probeSearch = search.value;
    const query = search.value.toLowerCase();
    const matches = model.choices.filter(choice => choice.label.toLowerCase().includes(query));
    picker.replaceChildren(h("option", { value: "", disabled: true }, matches.length ? "Choose an observation" : "No matching observations"),
      ...matches.map(({ label, key }) => h("option", { value: key }, label)));
    picker.value = matches.some(item => item.key === active) ? active ?? "" : "";
  }
  on(search, "input", options);
  const tools = h("div", { class: "probe-tools" }, search, picker);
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
    rows: rows.map((row, i) => [buttons[i], row.layer, row.stage, row.rank, row.attachment, row.status]) }, controls.open ?? false, controls);
  on(list, "toggle", () => { controls.open = list.open; });
  const location = h("p", { class: "small", role: "status" });
  const split = h("div", { class: "probe-split" }, h("div", { class: "probe-readout" }, location, graphs, detail), list);
  holder.replaceChildren(status, ...(rows.length ? [tools, split] : []), ...model.tables.map((entry) => table(entry, true)));
  /** @type {string|undefined} */
  let active;
  options();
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
    if (picker.selectedIndex < 0) picker.value = "";
    if (active !== next) {
      active = next;
      index = rows.findIndex((row) => row.key === next);
      previous?.setAttribute("aria-pressed", "false");
      previous = buttons[index];
      previous?.setAttribute("aria-pressed", "true");
      if (previous && !preservePage && !list.contains(document.activeElement)) controls.reveal?.(index);
      if (view.detail) {
        const state = entries.get(view.detail.key) ?? { key: view.detail.key, folds: [] };
        detail.replaceChildren(details(view.detail, view.comparisons, state, entries));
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
      charts = plots.length ? traces(graphs, plots, inspect, place.probeZoom, place.probeExact ??= new Set(), modelControls(ctx.inspect), current) : null;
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
  const tools = modelControls(ctx.inspect);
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
    tools.sync();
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
      tools.sync();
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
