/** @import { RowsPage } from "../../../types/api" */
/** @import { GridState, RunData, WorkspaceContext } from "../../../types/app" */
/** @import { ExpertPage, TraceGuide } from "../../../types/chart" */
/** @import { CatalogPage, CatalogQuery, ChartSlot, GridTraining, Measurement, PanelItem, PanelPage, PanelReading, ReadableEntry } from "../../../types/measurements" */
/** @import { InspectionPoint, LoadPoint, Selection, StepRange } from "../../../types/selection" */

/** @typedef {(key: "loss" | "gradient", page: PanelPage | null) => void} SeriesListener */

/** @typedef {ReturnType<typeof createPanel> & {
 *   parent: HTMLElement, mount(): () => void, visible?: boolean, focus?: string | null,
 *   refresh?: (() => void) | null, range?: StepRange | null
 * }} Panel */

import { apiPath, queryPath, read, ReadFailure } from "../api.js";
import { h, on, s } from "../dom.js";
import { rankStart } from "../run-data.js";
import { metricReader } from "../catalog-data.js";
import { drawTrace, pointerStep, rankPlot, drawLocal, drawExperts } from "../grid.js";
import { adjacentTraining } from "../selection.js";
import { chartQueue, visiblePanels } from "../grid-data.js";
import {
  catalogFailure, routeHash, stepInput, sampleRows, sampleSelection, sampleQuery,
  chartMatches, chartQuery, expertColumns, gridSource, gridSpans, panelNote,
  panelReading, panelValue, plotExtent, rankDots, traceMarks, zoomRange,
} from "../logic.js";
import { displacedBasis, matchesSample, sameObservation } from "../logic/selection.js";
import {
  compactNumber, selectedAmount, gridCaption, gridPage, gridCoordinate, gridLabel, gridTraining, gridTrainingRow, gridTarget,
  expertScale, refusalSources, refusalCoverage, refusalResult,
} from "../logic/grid.js";

/** @param {string} id @param {string} cls @param {string} label @param {() => void} apply */
function button(id, cls, label, apply) {
  return on(h("button", { type: "button", class: cls, id }, label), "click", apply);
}

/** @param {string} path */
function icon(path) {
  return s("svg", { width: 16, height: 16, viewBox: "0 0 20 20", fill: "none", stroke: "currentColor",
    "stroke-linecap": "round", "stroke-linejoin": "round", "stroke-width": 1.65, "aria-hidden": "true" },
    s("path", { d: path }));
}

/** @param {HTMLButtonElement} action @param {string} path @param {string} label */
function iconLabel(action, path, label) {
  action.title = label;
  action.setAttribute("aria-label", label);
  action.replaceChildren(icon(path));
  return action;
}

/** @param {string} run @param {WorkspaceContext} ctx @param {boolean} [overview] @param {SeriesListener} [onSeries] */
export function chartGrid(run, ctx, overview = false, onSeries) {
  /** @type {GridState} */
  const state = ctx.place.grid ??= { open: new Set(["Training"]), wide: new Set(), choices: new Map(), tables: new Map() };
  const content = h("div");
  const note = h("p", { class: "small soft" });
  const expand = button("grid-expand", "grid-expand", "Expand all", () => {
    for (const toggle of groups) toggle(true);
  });
  const collapse = button("grid-collapse", "grid-collapse", "Collapse all", () => {
    for (const toggle of groups) toggle(false);
  });
  expand.disabled = collapse.disabled = true;
  const catalog = button("grid-catalog", "grid-catalog", "", () => document.getElementById("metric-search")?.focus());
  catalog.replaceChildren(icon("M14 8.5a5.5 5.5 0 1 1-11 0 5.5 5.5 0 1 1 11 0M13 13l4 4"), "Find a measurement");
  const controls = trainingControls(run, ctx);
  const element = h("section", { class: "chart-grid", "aria-label": "Charts" },
    h("div", { class: "grid-tools" }, overview && h("h2", null, "Training curves"), controls.element,
      overview ? h("a", { class: "all-curves", href: routeHash({ view: "curves", run }) }, "Explore all curves")
        : h("div", { class: "grid-discovery" }, catalog, expand, collapse)), note, content);
  const request = chartQueue();
  /** @type {((open: boolean) => void)[]} */
  const groups = [];
  /** @type {Map<Element, Panel>} */
  const panels = new Map();
  let /** @type {RunData} */ data,
      /** @type {IntersectionObserver | undefined} */ observer,
      /** @type {ReturnType<typeof visiblePanels>} */ active,
      /** @type {{group: HTMLElement, reader: ReturnType<typeof metricReader>} | null} */ adjacent;
  let suspended = false;
  function stopPrefetch() {
    adjacent?.reader.cancel();
    adjacent = null;
  }
  /** @param {CatalogPage} page @param {CatalogQuery} query */
  async function prefetch(page, query) {
    const open = [...panels.values()].filter((item) => !item.parent.hidden);
    const last = open.findLast((item) => item.visible);
    const group = last && open.slice(open.indexOf(last) + 1).find((item) => item.parent !== last.parent)?.parent;
    if (group === adjacent?.group) return;
    stopPrefetch();
    if (!group || document.hidden || suspended) return;
    const reader = metricReader(run, request, chartMatches);
    adjacent = { group, reader };
    for (const { slot, parent } of open) {
      if (parent !== group) continue;
      const choice = slot.choices.find(({ item }) => item.id === state.choices.get(slot.key)) || slot.choices[0];
      const result = await reader.load(chartQuery(slot, choice.item, page.generation, query.attempt)).catch(() => null);
      if (!result || adjacent?.reader !== reader) return;
    }
  }
  function release() {
    stopPrefetch();
    observer?.disconnect();
    active?.close();
    request.clear();
    panels.clear();
    groups.length = 0;
    content.replaceChildren();
  }
  function visibility() {
    if (!document.hidden) return;
    suspended = true;
    stopPrefetch();
    active?.close();
    request.clear();
  }
  document.addEventListener("visibilitychange", visibility);
  ctx.onTeardown(() => {
    document.removeEventListener?.("visibilitychange", visibility);
    release();
  });

  /** @param {CatalogPage} page @param {CatalogQuery} query */
  function accept(page, query, unchanged = false) {
    if (unchanged) {
      if (suspended && !document.hidden) {
        suspended = false;
        active = visiblePanels();
        for (const panel of panels.values()) active.set(panel, !!panel.visible);
        prefetch(page, query);
      }
      return;
    }
    suspended = false;
    const focused = element.contains(document.activeElement) ? document.activeElement?.getAttribute("id") : ctx.place.focus?.id;
    release();
    controls.update(data, query);
    active = visiblePanels();
    if (typeof IntersectionObserver === "function") {
      observer = new IntersectionObserver((entries) => {
        for (const { target, isIntersecting } of entries) {
          const panel = panels.get(target);
          if (!panel) continue;
          panel.visible = isIntersecting && !panel.parent.hidden;
          active.set(panel, !document.hidden && (panel.visible || !panel.parent.hidden && target.contains(document.activeElement)));
        }
        prefetch(page, query);
      });
    }
    const display = gridPage(page, query, overview);
    note.textContent = display.notice;
    for (const { title, slots, outside } of display.groups) {
      const id = "grid-" + title;
      const list = h("div", { class: "grid-list", id });
      const control = button(id + "-button", "grid-toggle", title, () => toggle(!!list.hidden));
      control.setAttribute("aria-controls", id);
      /** @param {boolean} open */
      function toggle(open) {
        if (!overview) {
          if (open) state.open.add(title);
          else state.open.delete(title);
        }
        control.setAttribute("aria-expanded", String(open));
        list.hidden = !open;
        if (!open && adjacent?.group === list) stopPrefetch();
        for (const [target, panel] of panels) {
          if (panel.parent !== list) continue;
          if (open) observer?.observe(target);
          else {
            observer?.unobserve(target);
            panel.visible = false;
            active.set(panel, false);
          }
        }
      }
      groups.push(toggle);
      const missing = [];
      for (const slot of slots) {
        if (slot.key === "progress" && query.attempt == null) {
          const dots = rankDots(data.ranks.filter((rank) => query.rank == null || Number(query.rank) === rank.rank));
          if (dots.length) {
            list.append(h("section", { class: "grid-panel" }, h("h4", null, slot.name),
              h("p", { class: "small soft" }, "Stored step per listed rank · first 100"), rankPlot(dots)));
            continue;
          }
        }
        if (!slot.choices.length) {
          missing.push(h("li", null, h("strong", null, slot.name), " · ", slot.reason));
          continue;
        }
        /** @type {Panel} */
        const panel = {
          ...createPanel(slot, state), parent: list,
          mount: () => mount(panel, { run, ctx, request, latest: () => data, page, query, onSeries }),
        };
        if (focused?.startsWith(panel.id + "-")) panel.focus = focused;
        panels.set(panel.element, panel);
        on(panel.element, "focusout", (event) => {
          if (!panel.visible && !panel.element.contains(/** @type {Node | null} */ (event.relatedTarget))) active.set(panel, false);
        });
        list.append(panel.element);
      }
      if (outside.length) missing.push(h("li", null, "Absent from these results · ", outside.map((slot) => slot.name).join(", ")));
      if (missing.length) list.append(h("ul", { class: "grid-needs" }, missing));
      content.append(overview ? list : h("section", null, h("h3", null, control), list));
      toggle(overview || state.open.has(title));
    }
    expand.disabled = collapse.disabled = false;
  }
  /** @param {RunData} next */
  function update(next) {
    data = next;
    controls.update(data);
    for (const panel of panels.values()) panel.refresh?.();
  }
  return { element, request, accept, update, release };
}

/** @param {string} run @param {WorkspaceContext} ctx */
function trainingControls(run, ctx) {
  const { inspect } = ctx;
  const ranks = h("select", { id: "grid-rank", "aria-label": "Training rank" });
  const input = h("input", { class: "inspect-step", id: "grid-step", type: "text", inputmode: "numeric", autocomplete: "off" });
  const pin = button("grid-pin-step", "pin-step", "Pin", commit);
  const live = button("grid-live", "grid-live", "Live", () => resume("live"));
  const message = h("span", { class: "small", role: "status" });
  const element = h("div", { class: "step-controls" }, ranks, h("label", null, "Step ", input), pin, live, message);
  let /** @type {GridTraining | null} */ scope,
      /** @type {RunData} */ data,
      /** @type {CatalogQuery | undefined} */ query,
      /** @type {string} */ choices,
      /** @type {(GridTraining & {step: string}) | null} */ resolving;
  let draft = false;
  function waiting() {
    const selected = inspect.current().pin;
    const step = resolving?.step ?? (selected?.pending ? gridCoordinate(run, scope, selected) : "");
    return !!scope && !!step && stepInput(input.value, scope) === step;
  }
  function updatePin() {
    const blocked = !scope || waiting();
    pin.disabled = blocked && document.activeElement !== pin;
    pin.setAttribute("aria-disabled", String(blocked));
  }
  /** @param {Selection} state */
  function reflect(state) {
    live.setAttribute("aria-pressed", String(!!state.following));
    if (!draft && !resolving) input.value = gridCoordinate(run, scope, state.preview || state.pin);
    updatePin();
  }
  const watch = inspect.watch?.(reflect);
  if (watch) ctx.onTeardown(watch);
  /** @param {InspectionPoint} point @param {AbortSignal} signal */
  async function lookup(point, signal) {
    const step = Number(point.sample.step);
    const historical = point.history === "historical";
    const prefix = apiPath("runs", run, "ranks", point.rank, "rows");
    const range = "&from_step=" + step + "&to_step=" + (step + 1);
    const resolved = "page_size=1" + range;
    const query = historical ? "page_size=256" + range + "&attempts=all" : resolved;
    let token;
    while (!signal.aborted) {
      /** @type {RowsPage} */
      const page = await read(queryPath(prefix, query + (token ? "&page_token=" + encodeURIComponent(token) : "")), { signal, inspection: true });
      const result = gridTrainingRow(page, point, Date.now());
      if (historical && result?.status === "available") {
        /** @type {RowsPage} */
        const winner = await read(queryPath(prefix, resolved), { signal, inspection: true });
        return gridTrainingRow(page, point, Date.now(), winner);
      }
      if (result?.status !== "more") return result;
      if (token === result.token) return null;
      token = result.token;
    }
  }
  async function commit() {
    if (!scope || waiting() || inspect.ready === false) return;
    const value = input.value;
    if (resolving) inspect.cancel();
    const { preview, following } = inspect.current();
    if (preview) inspect.choose("escape");
    input.value = value;
    const step = stepInput(value, scope);
    message.textContent = step != null ? "" : scope.latest == null ? "Enter a whole step for this attempt." :
      "Enter a whole step from " + scope.first + " to " + scope.last + ".";
    if (step == null) return;
    const point = scope.coordinate(step);
    const signal = inspect.begin(() => !!resolving);
    draft = false;
    resolving = { ...scope, step };
    updatePin();
    message.textContent = "Checking step " + step + "…";
    signal.addEventListener("abort", () => {
      resolving = null;
      updatePin();
      message.textContent = "";
    }, { once: true });
    const result = await lookup(point, signal).catch(() => null);
    if (signal.aborted || !ctx.current()) return;
    if (result?.status === "available") return inspect.choose("pin", result);
    if (result?.status === "no_sample") {
      inspect.cancel();
      message.textContent = "No training row for step " + step + " on rank " + point.rank + ".";
    } else {
      inspect.choose("invalidate");
      message.textContent = "Could not verify step " + step + " on rank " + point.rank + "." +
        (following ? " Choose Live to resume." : "");
    }
  }
  /** @param {"live" | "follow"} action */
  function resume(action) {
    if (scope?.latest == null) return;
    if (action === "live") draft = false;
    message.textContent = "";
    // A latest read cannot return a history continuation or a missing-coordinate result.
    inspect.choose(action, { ...scope.target(String(scope.latest)), latest: true }, /** @type {LoadPoint} */ (lookup));
  }
  /** @type {AbortController | undefined} */
  let probe;
  function select() {
    if (probe) {
      probe.abort();
      probe = undefined;
      message.textContent = "";
    }
    const rank = Number(ranks.value);
    scope = gridTraining(run, data, query, rank);
    if (!scope && query && data.statusMissing && inspect.ready && data.ranks.some((row) => row.rank === rank) &&
        !data.starts.some((row) => row?.rank === rank)) {
      probe = new AbortController();
      const signal = AbortSignal.any([probe.signal, ctx.signal]);
      message.textContent = "Checking stored steps…";
      rankStart(run, rank, signal).catch(() => null).then((start) => {
        if (signal.aborted || !ctx.current()) return;
        if (start) {
          data.starts.push(start);
          select();
        }
        message.textContent = scope ? "" : "Stored steps unavailable for rank " + rank + ".";
      });
    }
    if (resolving) {
      if (scope && (scope.rank !== resolving.rank || scope.attempt !== resolving.attempt)) inspect.cancel();
      else if (!scope || displacedBasis(resolving.basis, scope.basis)) inspect.choose("invalidate");
    }
    input.disabled = !scope;
    reflect(inspect.current());
    live.disabled = scope?.latest == null || inspect.canFollow === false;
  }
  on(ranks, "change", select);
  on(input, "input", () => {
    draft = true;
    reflect(inspect.current());
  });
  for (const control of [input, pin]) on(control, "keydown", (event) => {
    if (control === input && event.key === "Enter") commit();
    if (event.key === "Escape") {
      draft = false;
      inspect.choose("escape");
    }
  });
  /** @param {RunData} next @param {CatalogQuery} [filter] */
  function update(next, filter = query) {
    data = next;
    query = filter;
    const { pin, preview, following } = inspect.current();
    const ids = data.ranks.map((rank) => rank.rank).filter((rank) => query?.rank == null || rank === Number(query.rank));
    if (choices !== ids.join(",")) {
      choices = ids.join(",");
      const selected = Number(ranks.value || (preview || pin)?.rank);
      ranks.replaceChildren(...ids.map((rank) => h("option", { value: rank }, "Rank " + rank)));
      ranks.value = String(ids.includes(selected) ? selected : ids[0]);
    }
    element.hidden = !ids.length;
    select();
    if (!resolving && following && scope?.latest != null && preview?.rank === Number(ranks.value) &&
        preview.sample.attempt === scope.target("").sample.attempt && Number(preview.sample.step) < scope.latest) resume("follow");
  }
  return { element, update };
}

/** @param {ChartSlot} slot @param {GridState} state */
function createPanel(slot, state) {
  const id = "series-" + slot.key;
  const enlarge = button(id + "-size", "grid-enlarge", "", () => resize(!state.wide.has(slot.key)));
  const heading = h("h4", { id }, slot.name);
  const actions = h("div", { class: "grid-actions" });
  const output = h("strong", { class: "grid-value", id: id + "-result", "aria-live": "polite" });
  const scope = h("div", { class: "grid-scope" });
  const plot = h("div", { class: "grid-plot", id: id + "-plot", "aria-labelledby": id,
    "aria-describedby": id + "-result", tabindex: "0", role: "group" });
  const status = h("div", { class: "grid-status" });
  const exact = h("div", { class: "grid-controls" });
  const element = h("section", { class: "grid-panel", "aria-labelledby": id, "data-series": slot.key },
    h("div", { class: "grid-bar" }, heading, output, actions, enlarge), scope, plot,
    h("div", { class: "grid-footer" }, status, exact));
  /** @param {boolean} wide */
  function resize(wide) {
    if (wide) state.wide.add(slot.key);
    else state.wide.delete(slot.key);
    element.classList.toggle("grid-wide", wide);
    iconLabel(enlarge, wide ? "M3 8h5V3m4 14v-5h5" : "M3 8V3h5m4 14h5v-5M3 3l5 5m4 4 5 5",
      (wide ? "Restore " : "Enlarge ") + slot.name);
  }
  resize(state.wide.has(slot.key));
  return { id, slot, state, scope, plot, status, output, actions, exact, element };
}

/**
 * @param {Panel} panel
 * @param {{run: string, ctx: WorkspaceContext, request: ReturnType<typeof chartQueue>,
 *   latest(): RunData, page: CatalogPage, query: CatalogQuery, onSeries?: SeriesListener}} options
 */
function mount(panel, { run, ctx, request, latest, page, query, onSeries }) {
  const { slot, id, state, plot, scope, exact, output, actions, status } = panel;
  const reader = metricReader(run, request, chartMatches);
  const rows = metricReader(run, request, chartMatches);
  const inspect = ctx.inspect;
  const { generation } = page;
  let closed = false;
  let /** @type {PanelPage | null} */ current,
      /** @type {ReadableEntry} */ entry,
      /** @type {StepRange | null} */ range,
      /** @type {StepRange | null} */ extent,
      /** @type {TraceGuide | null | undefined} */ guide,
      /** @type {((item?: PanelItem) => void) | null} */ mark,
      /** @type {(() => TraceGuide | null) | null} */ repaint;
  const local = slot.key === "matrix" || slot.key === "distribution" ? slot.key : null;
  let /** @type {ReturnType<typeof drawLocal>} */ localMove,
      /** @type {PanelItem | null | undefined} */ localItem,
      /** @type {AbortController | null} */ pending,
      /** @type {number | undefined} */ timer;
  const choices = slot.choices;
  const titles = choices.map((e) => gridCaption(e, slot, page.items));
  const picker = h("select", { id: id + "-source", "aria-label": slot.name + " source" },
    choices.map((e, i) => h("option", { value: e.item.id, title: e.identity }, titles.indexOf(titles[i]) !== titles.lastIndexOf(titles[i]) ? e.identity : titles[i])));
  const previous = state.choices.get(slot.key);
  picker.value = choices.find((choice) => choice.item.id === previous)?.item.id || choices[0].item.id;
  const description = h("span");
  const metadata = h("div", { id: id + "-metadata", class: "grid-metadata" });
  const info = iconLabel(button(id + "-info", "grid-info", "", () => disclose(!!metadata.hidden)),
    "M10 2a8 8 0 1 0 0 16 8 8 0 1 0 0-16M10 9v5m0-8v.25", "Source details for " + slot.name);
  info.setAttribute("aria-controls", id + "-metadata");
  /** @param {boolean} open */
  function disclose(open) {
    metadata.hidden = !open;
    info.setAttribute("aria-expanded", String(open));
    if (open) state.open.add(id + "-metadata");
    else state.open.delete(id + "-metadata");
  }
  disclose(state.open.has(id + "-metadata"));
  const stamp = h("span");
  const table = h("details", { "data-fold": id + "-table" });
  const summary = h("summary", { id: id + "-summary" }, "Exact values");
  const body = h("div");
  const previousTable = state.tables.get(slot.key);
  const saved = previousTable?.id === picker.value && previousTable.attempt === query.attempt ? previousTable : null;
  let tokens = saved?.generation === generation ? saved.tokens : [];
  table.open = saved?.open || false;
  const selectedValue = h("div", { class: "grid-exact" });
  table.append(summary, selectedValue, body);
  scope.replaceChildren(choices.length > 1 ? picker : description, info, metadata);
  status.replaceChildren(stamp);
  exact.replaceChildren(table);
  const active = () => !closed && ctx.current();
  function restoreFocus() {
    if (!panel.focus) return;
    const current = document.activeElement;
    /** @type {HTMLElement[]} */
    const nodes = Array.from(panel.element.querySelectorAll("[id]"));
    const next = nodes.find((node) => node.getAttribute("id") === panel.focus);
    if (!next) return;
    panel.focus = null;
    if (!current || current === document.body || current.tagName === "MAIN") next.focus();
  }
  /** @param {string} step @param {Measurement | InspectionPoint} [sample] */
  function target(step, sample) {
    if (!current) throw new Error();
    return gridTarget(run, current, step, sample);
  }
  /** @param {InspectionPoint} point @param {AbortSignal} signal */
  async function lookup(point, signal) {
    if (point.id == null) return;
    const selected = metricReader(run, request);
    signal.addEventListener("abort", selected.cancel, { once: true });
    const answer = await selected.load(sampleQuery({ rank: point.rank, id: point.id }, generation, query.attempt, point.sample));
    if (!answer || !ctx.current() || answer.descriptor.attempt !== point.sample.attempt ||
        answer.descriptor.entity !== point.entity) return;
    return { ...point, ...sampleSelection(answer, point.sample, answer.readAt ?? Date.now()) };
  }
  /** @param {"pin" | "preview"} action @param {string | null} step @param {Measurement | InspectionPoint} [sample] */
  function choose(action, step, sample) {
    if (!active() || !current || step == null) return;
    const point = target(step, sample);
    const activePin = inspect.current().pin;
    if (action === "pin" && activePin?.pending && sameObservation(activePin, point)) return;
    if (action === "preview") inspect.hover(point, lookup);
    else inspect.choose(action, point, lookup);
  }
  function cancelDetail() {
    clearTimeout(timer);
    pending?.abort();
    pending = null;
  }
  /** @param {Selection} state */
  function update({ pin, preview }) {
    cancelDetail();
    if (!current || !active()) return;
    const viewed = current;
    const point = preview || pin;
    /** @param {InspectionPoint | null | undefined} selected @param {PanelReading | null} [result] */
    function display(selected, result = selected && panelReading(viewed, selected)) {
      const step = selected && result && result.status !== "unavailable" ? selected.sample.step : null;
      guide?.(step, !preview && pin, selectedAmount(slot.key, entry.item, result?.item));
      const sample = selected ? result?.item : viewed.mode === "overview" ? undefined : viewed.items.at(-1);
      if (local && localItem !== sample) {
        localMove = drawLocal(plot, local, entry.item, sample);
        localItem = sample;
      }
      output.textContent = selected && result ? gridLabel(slot, selected, result) :
        local && sample ? "Step " + sample.step : "";
      selectedValue.textContent = selected && result ? gridLabel(slot, selected, result, true) : "";
      mark?.(result?.item);
      return result;
    }
    const result = display(point);
    if (!point || !result) return;
    const peer = point.id !== current.id && !result.sources && ["bucket", "unknown"].includes(result.status);
    if (!peer && (!result.sources || point.pending)) return;
    pending = new AbortController();
    const { signal } = pending;
    timer = setTimeout(async () => {
      /** @type {InspectionPoint | null | undefined} */
      let selected = point;
      let sources = result.sources;
      if (peer) {
        const targetPoint = target(point.sample.step);
        selected = await lookup(targetPoint, signal).catch(() => null);
        if (signal.aborted || !active()) return;
        sources = display(selected || { ...targetPoint, status: "unavailable" })?.sources;
      }
      if (!sources) return;
      const reader = metricReader(run, request);
      signal.addEventListener("abort", reader.cancel, { once: true });
      const answers = [];
      for (const source of sources) {
        const queryPoint = sampleQuery(source, generation, query.attempt, { step: point.sample.step });
        const page = await reader.load(queryPoint).catch(() => null);
        if (signal.aborted || !active()) return;
        answers.push(page?.descriptor.attempt === source.attempt && page.descriptor.entity === source.entity ? page : null);
      }
      display(selected, refusalResult(answers));
    }, preview ? 100 : 0);
  }
  function draw() {
    if (!active() || !current) return;
    guide = repaint?.();
    update(inspect.current());
  }
  /** @param {number} direction */
  function zoom(direction) {
    if (!range || !extent) return;
    const { pin, preview } = inspect.current();
    range = direction ? zoomRange(range, (preview || pin)?.sample.step, direction, extent) : extent;
    panel.range = direction ? range : null;
    draw();
  }
  /** @type {PanelPage} */
  let firstPage;
  /** @param {PanelPage} answer */
  function show(answer) {
    current = slot.page = answer;
    slot.at = answer.readAt ?? Date.now();
    table.hidden = false;
    const heat = slot.key === "experts" && answer.mode !== "overview" ? answer : null;
    const columns = heat ? expertColumns(heat) : null;
    const marks = heat || local ? [] : traceMarks(slot.key, answer);
    let spans = gridSpans(latest(), entry.item, query);
    function annotate() {
      stamp.textContent = panelNote(slot, answer);
      if (answer.mode === "tile" && !heat) stamp.textContent += " · Select a step for the full ratio";
      else if (!local && !heat && marks.some((m) => m.flag)) stamp.textContent += " · Triangles mark missing, nonfinite or out-of-scale values";
      if (!local && !heat && spans.length) stamp.textContent += " · Shaded findings";
      if (columns) stamp.textContent += " · 0–" + compactNumber(expertScale(columns)) + " assignments · Dots missing · Gray idle";
      if (answer.mode === "tile") stamp.textContent += heat
        ? " · Plot and table show this band only" : " · Table shows this band only";
    }
    annotate();
    panel.refresh = () => {
      const updated = gridSpans(latest(), entry.item, query);
      if (JSON.stringify(updated) === JSON.stringify(spans)) return;
      spans = updated;
      annotate();
      draw();
    };
    actions.replaceChildren();
    guide = repaint = null;
    if (local) {
      localItem = null;
    } else if (range && (columns || marks).length) {
      if (heat && heat.mode !== "tile" && !Array.isArray(heat.descriptor.shape)) throw new Error();
      const population = answer.mode === "tile" && slot.key === "imbalance" ? answer.total_experts : null;
      repaint = () => range && (heat && columns ? drawExperts(plot, /** @type {ExpertPage} */ (heat), columns, range, plot.clientWidth)
        : drawTrace(plot, { key: slot.key, marks, spans, range, population }, plot.clientWidth, true));
      /** @type {[number, string, string][]} */
      const zooms = [[1, "Zoom in", "M4 10h12M10 4v12"], [-1, "Zoom out", "M4 10h12"],
        [0, "Reset zoom", "M3 3v5h5M3 8a7 7 0 1 1 .5 5"]];
      actions.append(...zooms.map(([direction, label, path]) =>
        iconLabel(button(id + "-zoom-" + direction, "quiet-button", "", () => zoom(direction)), path, label)));
    } else {
      plot.textContent = range ? "No observations in this range." : "Use the exact table for these steps.";
    }
    draw();
  }
  function clearSeries() {
    if (current && (slot.key === "loss" || slot.key === "gradient")) onSeries?.(slot.key, null);
  }
  async function select() {
    clearSeries();
    cancelDetail();
    rows.cancel();
    guide = repaint = current = mark = panel.refresh = null;
    entry = choices.find((e) => e.item.id === picker.value) || choices[0];
    state.choices.set(slot.key, entry.item.id);
    slot.item = entry.item;
    description.replaceChildren(h("bdi", null, gridCaption(entry, slot, page.items)));
    metadata.replaceChildren(h("bdi", null, gridSource(entry, slot)));
    table.hidden = true;
    plot.textContent = "Loading…";
    output.textContent = "";
    stamp.textContent = "";
    body.replaceChildren();
    actions.replaceChildren();
    try {
      const answer = await reader.load(chartQuery(slot, entry.item, generation, query.attempt));
      if (answer && active()) {
        if (answer.descriptor.attempt !== entry.item.attempt) throw new Error("Changed measurement attempt");
        const sources = refusalSources(slot, entry.item);
        const refusals = [], unreadRefusals = [];
        for (const source of sources) {
          const evidence = await reader.load(sampleQuery(source, generation, query.attempt)).catch(() => null);
          if (evidence === undefined || !active()) return;
          const coverage = refusalCoverage(source, evidence);
          refusals.push(...coverage.rows);
          if (coverage.partial) unreadRefusals.push(source);
        }
        firstPage = { ...answer, refusals, unreadRefusals };
        extent = plotExtent(latest(), entry.item);
        const remembered = saved?.id === entry.item.id && saved.range;
        panel.range = remembered && extent && remembered.first >= extent.first && remembered.last <= extent.last ? remembered : null;
        range = panel.range || extent;
        show(firstPage);
        if (slot.key === "loss" || slot.key === "gradient") onSeries?.(slot.key, firstPage);
        restoreFocus();
        if (table.open) drawTable(tokens);
      }
    } catch (error) {
      if (active()) {
        plot.textContent = catalogFailure(error instanceof ReadFailure ? error : {});
        actions.append(button(id + "-retry", "quiet-button", "Retry", () => {
          if (actions.contains(document.activeElement)) plot.focus({ preventScroll: true });
          select();
        }));
      }
    }
  }
  /** @param {string[]} [pages] */
  async function drawTable(pages = [], restore = false) {
    tokens = pages;
    if (!current || !table.open) return;
    /** @type {PanelPage | undefined} */
    let answer = firstPage;
    if (answer.mode === "overview" || tokens.length) {
      const params = chartQuery(slot, entry.item, generation, query.attempt, true);
      if (tokens.length) params.page_token = tokens.at(-1);
      body.textContent = "Loading…";
      try {
        answer = await rows.load(params);
      } catch (error) {
        if (active()) body.textContent = catalogFailure(error instanceof ReadFailure ? error : {});
        return;
      }
      if (!active() || !answer) return;
    }
    if (firstPage.mode !== "overview" && answer !== current) {
      if (tokens.length) answer = { ...answer, page_token: tokens.at(-1), refusals: firstPage.refusals, unreadRefusals: firstPage.unreadRefusals };
      show(answer);
    }
    if (answer.mode === "overview") return;
    const samples = sampleRows(answer.items);
    const rendered = samples.map(({ sample, key, canPin, expansion, context }) => {
      const pick = button(id + "-pick-" + answer.id + "-" + answer.history + "-" + key, "grid-pick", sample.step, () => choose("pin", sample.step, sample));
      pick.disabled = !canPin;
      if (canPin) on(pick, "pointerenter", () => choose("preview", sample.step, sample));
      return h("tr", null, h("td", null, pick), h("td", null, sample.seq ?? "—"), h("td", null, sample.ordinal ?? "—"),
        h("td", null, expansion ? [compactNumber(expansion), h("details", { class: "sample-expansion" },
          h("summary", null, "Full value"), h("bdi", { tabindex: "0" }, expansion)), context] : panelValue(slot, { item: sample })));
    });
    mark = (item) => rendered.forEach((row, i) => {
      const sample = samples[i].sample;
      row.classList.toggle("grid-chosen", !!item && matchesSample({ ...sample, occurrence: true }, item));
    });
    const next = answer.next_page_token;
    const detail = answer === current ? entry.description : entry.description + " · " + panelNote(slot, answer);
    body.replaceChildren(h("p", { class: "grid-identity small soft" }, detail), h("div", { class: "grid-scroll", tabindex: "0", id: id + "-scroll" }, h("table", { class: "plain" },
      h("thead", null, h("tr", null, ["Step", "Seq", "Ordinal", "Value"].map((label) => h("th", null, label)))),
      h("tbody", null, rendered))),
      h("div", { class: "grid-pages" }, tokens.length > 0 && button(id + "-previous", "quiet-button", "Previous", () => drawTable(tokens.slice(0, -1), true)),
      next && button(id + "-next", "quiet-button", "Next", () => drawTable([...tokens, next], true))));
    /** @type {HTMLDivElement | null} */
    const scroll = body.querySelector(".grid-scroll");
    if (scroll && saved && saved.generation === generation && saved.tokens === tokens) scroll.scrollTop = saved.y;
    restoreFocus();
    if (restore && document.activeElement === document.body) scroll?.focus();
    update(inspect.current());
  }
  /** @param {MouseEvent} event */
  const point = (event) => local ? null : range && pointerStep(plot, event, range);
  /** @param {MouseEvent} event */
  const hover = (event) => choose("preview", point(event));
  // Click can round a fractional pointer coordinate into the adjacent step.
  /** @type {MouseEvent | null} */
  let released = null;
  /** @param {MouseEvent} event */
  function remember(event) {
    released = event;
  }
  /** @param {MouseEvent} event */
  function pin(event) {
    const location = released && event.detail && Math.floor(released.clientX) === event.clientX ? released : event;
    released = null;
    choose("pin", point(location));
  }
  /** @param {KeyboardEvent} event */
  function key(event) {
    if (!current || !range) return;
    if (local) {
      if (localMove && ["ArrowLeft", "ArrowRight"].includes(event.key)) {
        localMove(event.key === "ArrowLeft" ? -1 : 1);
        event.preventDefault();
      }
      return;
    }
    const state = inspect.current();
    const selected = state.preview || state.pin;
    const origin = selected && panelReading(current, selected).status !== "unavailable" ? selected : null;
    const direction = event.key === "ArrowLeft" ? -1 : 1;
    const step = origin?.sample.step ?? String(direction < 0 ? range.last + 1 : range.first - 1);
    if (event.key === "Escape") inspect.choose("escape");
    else if (event.key === "Enter" && origin) choose("pin", step, origin);
    else if (["ArrowLeft", "ArrowRight"].includes(event.key)) {
      const bounds = range;
      inspect.seek(async (signal) => {
        const next = await adjacentTraining(target(step), direction, bounds, signal);
        return next == null ? null : target(next);
      }, lookup);
    } else return;
    event.preventDefault();
  }
  const resize = new ResizeObserver(draw);
  resize.observe(plot);
  const unsubscribe = inspect.watch(update);
  window.addEventListener("tensorquill-theme", draw);
  on(plot, "pointermove", hover);
  on(plot, "pointerup", remember);
  on(plot, "click", pin);
  on(plot, "keydown", key);
  on(table, "toggle", () => {
    if (table.open && !body.childElementCount) drawTable(tokens);
  });
  on(picker, "change", () => { panel.range = null; tokens = []; select(); });
  select();
  return () => {
    state.tables.set(slot.key, { id: entry.item.id, attempt: query.attempt, range: panel.range, generation, tokens, open: table.open, y: body.querySelector(".grid-scroll")?.scrollTop || 0 });
    panel.refresh = slot.page = null;
    closed = true;
    clearSeries();
    cancelDetail();
    reader.cancel();
    rows.cancel();
    unsubscribe();
    resize.disconnect();
    window.removeEventListener("tensorquill-theme", draw);
    plot.removeEventListener("pointermove", hover);
    plot.removeEventListener("pointerup", remember);
    plot.removeEventListener("click", pin);
    plot.removeEventListener("keydown", key);
    plot.replaceChildren();
    scope.replaceChildren();
    actions.replaceChildren();
    exact.replaceChildren();
  };
}
