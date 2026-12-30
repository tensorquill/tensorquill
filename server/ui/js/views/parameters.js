import { ReadFailure } from "../api.js";
import { h, on } from "../dom.js";
import { parameterReader } from "../parameter-data.js";
import { parameterEvidence, parameterRowsAt, parameterSelection, parameterSource, currentParameterReports, parameterWindow } from "../logic/parameters.js";
import { parameterDetails, parameterGroups, parameterPlots, parameterReadout } from "../logic/parameter-plots.js";
import { utcText } from "../logic/words.js";
import { catalogFailure } from "../logic/catalog.js";
import { table } from "./local.js";
import { parameterCharts, button, modelControls } from "./parameters-charts.js";

/**
 * @typedef {import("./parameters-charts.js").Selection} Selection
 * @typedef {import("./parameters-charts.js").Inspect} Inspect
 * @typedef {import("./parameters-charts.js").Zoom} Zoom
 * @typedef {ReturnType<typeof parameterEvidence>} Evidence
 * @typedef {Parameters<typeof currentParameterReports>[0]} Reports
 * @typedef {import("./local.js").TableControls} Controls
 * @typedef {{entity?:string|null,filter?:string,group?:string,selectedKey?:string,focusKey?:string,summaries?:Map<string,Controls>, detail?:Controls,zoom?:Zoom,table?:Controls}} State
 * @typedef {import("../../../types/app.js").WorkspaceContext & {place:{parameters?:State}}} Context
 */

/** @param {Evidence} evidence @param {Context} ctx @param {State} state @param {()=>boolean} enabled */
function explorer(evidence, ctx, state, enabled) {
  let closed = false;
  const active = () => !closed && enabled();
  const { entities } = parameterSelection(evidence, {});
  const global = evidence.rows.some((row) => row.entity == null);
  if (state.entity === undefined && evidence.rows.length) state.entity = entities[0] ?? null;
  const filter = h("input", { type: "search", id: "parameter-search", autocomplete: "off", placeholder: "Filter names" });
  filter.value = state.filter ?? "";
  const picker = h("select", { class: "parameter-picker", id: "parameter-name" });
  const choices = h("div", { class: "parameter-tools" }, h("label", null, "Search ", filter), h("label", null, "Parameter ", picker));
  const result = h("div");
  const output = h("p", { role: "status" });
  const summariesByTitle = state.summaries ??= new Map();
  const summary = h("div", { class: "parameter-summaries" });
  const element = h("div", null, choices, output, result, summary);
  let last = "";
  /** @param {Evidence["tables"]} tables */
  function summaries(tables) {
    const signature = JSON.stringify(tables);
    if (signature === last) return;
    last = signature;
    summary.replaceChildren(...tables.map((entry) => {
      let controls = summariesByTitle.get(entry.title);
      if (!controls) {
        controls = { scope: "parameter-summary-" + summariesByTitle.size };
        summariesByTitle.set(entry.title, controls);
      }
      const rows = entry.rows.map((row) => row.map((value) =>
        typeof value === "number" || typeof value === "string" ? value : "—"));
      const fold = table({ ...entry, rows }, controls.open ?? false, controls);
      delete controls.reveal;
      on(fold, "toggle", () => { if (active() && fold.parentNode === summary) controls.open = fold.open; });
      return fold;
    }));
  }
  summaries(evidence.tables);
  /** @type {ReturnType<typeof parameterCharts>|undefined} */
  let charts;
  /** @type {()=>void} */
  let stop = () => {};
  let sync = () => {};
  let revision = 0;
  function clear() {
    revision++;
    if (state.table) {
      const list = result.querySelector(".parameter-list");
      if (list && "open" in list) state.table.open = Boolean(list.open);
      delete state.table.reveal;
    }
    stop();
    sync = () => {};
    charts?.close();
    charts = undefined;
    result.replaceChildren();
  }
  function show() {
    clear();
    const mine = revision;
    const current = () => mine === revision && active();
    const { rows, series } = parameterSelection(evidence, {}, state.entity);
    output.textContent = rows.length ? "" : "No matching observations in this window.";
    if (!rows.length) return;
    const graphs = h("div");
    const detail = h("div", { class: "parameter-selection" });
    const plots = parameterPlots(series, evidence.complete);
    const groups = parameterGroups(plots);
    /** @type {Inspect} */
    const inspect = { current: ctx.inspect.current,
      choose: (action, point) => { if (current()) ctx.inspect.choose(action, point); },
      hover: (point) => { if (current()) ctx.inspect.hover(point); } };
    if (groups.length) {
      const choose = h("select", { id: "parameter-group" }, groups.map((group, index) =>
        h("option", { value: index }, (index + 1) + " · Rank " + group[0].scope.rank + " · " + group.map((plot) => plot.label).join(" / "))));
      const initial = groups.findIndex((group) => group[0].key === state.group);
      choose.selectedIndex = Math.max(0, initial);
      function swap() {
        if (!current()) return;
        const group = groups[choose.selectedIndex];
        state.group = group[0].key;
        charts?.close();
        charts = parameterCharts(group, inspect, state.zoom ??= {}, modelControls(ctx.inspect), current);
        graphs.replaceChildren(charts.element);
        charts.draw(inspect.current());
      }
      on(choose, "change", () => {
        if (!current()) return;
        ctx.inspect.cancel();
        swap();
      });
      if (groups.length > 1) result.append(h("label", { class: "parameter-group" }, "Show traces ", choose));
      swap();
    }
    const buttons = rows.map((row, i) => {
      const point = button("row-" + i, row.step, () => inspect.choose("pin", row.target));
      point.classList.add("parameter-point");
      point.setAttribute("aria-pressed", "false");
      on(point, "focus", () => { if (current()) state.focusKey = row.key; });
      on(point, "pointerenter", () => inspect.hover(row.target));
      return point;
    });
    const controls = state.table ??= { scope: "parameter-observations", page: 0, open: false };
    const list = table({ title: "Exact observations", columns: ["Step", "Attached", "Rank", "Attempt", "Source", "Measurements", "State"],
      rows: rows.map((row, i) => [buttons[i], row.attached, row.rank, row.attempt, row.label, parameterReadout(row), row.status]) }, controls.open ?? true, controls);
    list.classList.add("parameter-list");
    on(list, "toggle", () => { if (current()) controls.open = list.open; });
    result.append(graphs, list, detail);
    const positions = new Map(rows.map((row, index) => [row.key, index]));
    /** @type {Set<string>} */
    let previous = new Set();
    let owner = "";
    /** @param {Selection} selection */
    function draw(selection) {
      if (!current()) return;
      charts?.draw(selection);
      const selected = parameterRowsAt(evidence, selection, state.entity);
      const occurrence = (selection.preview ?? selection.pin)?.occurrence ?? "";
      if (owner === occurrence && previous.size === selected.length && selected.every((row) => previous.has(row.key))) return;
      owner = occurrence;
      const keys = new Set(selected.map((row) => row.key));
      for (const key of new Set([...previous, ...keys])) {
        const index = positions.get(key);
        if (index !== undefined) buttons[index].setAttribute("aria-pressed", String(keys.has(key) && (!owner || owner === key)));
      }
      previous = keys;
      const key = selected[0]?.key;
      const index = positions.get(key);
      if (index !== undefined && key !== state.selectedKey && !list.contains(document.activeElement)) controls.reveal?.(index);
      state.selectedKey = key;
      detail.replaceChildren();
      if (selected.length) {
        const selectionTable = state.detail ??= { scope: "parameter-selected" };
        const fold = table({ title: "Selected update",
          columns: ["Observation", "Measure", "Value", "Unit", "Evidence"], rows: parameterDetails(selected) }, selectionTable.open ?? false, selectionTable);
        delete selectionTable.reveal;
        on(fold, "toggle", () => { if (current() && fold.parentNode === detail) selectionTable.open = fold.open; });
        detail.append(fold);
      }
    }
    sync = () => draw(inspect.current());
    stop = ctx.inspect.watch(draw);
  }
  function options() {
    state.filter = filter.value;
    const q = filter.value.toLowerCase();
    const names = entities.filter((name) => name.toLowerCase().includes(q));
    const rankOption = global && !q;
    picker.replaceChildren(...names.map((name) => h("option", { value: name }, name)));
    if (rankOption) picker.append(h("option", { value: "" }, "Rank totals and checks"));
    const present = state.entity == null ? rankOption : names.includes(state.entity);
    picker.value = present ? state.entity ?? "" : "";
    if (!present) {
      picker.selectedIndex = -1;
      clear();
      output.textContent = names.length || rankOption ? "Choose a matching parameter." :
        evidence.rows.length ? "No matching parameters." : "No parameter observations in this window. Check gradient and optimizer capture.";
    } else show();
  }
  on(filter, "input", () => {
    if (!active()) return;
    ctx.inspect.cancel();
    options();
  });
  on(picker, "change", () => {
    if (!active()) return;
    ctx.inspect.cancel();
    state.entity = picker.value || null;
    state.group = state.focusKey = undefined;
    if (state.table) state.table.page = 0;
    if (state.detail) state.detail.page = 0;
    show();
  });
  options();
  return { element, summaries, sync: () => sync(), close() { closed = true; clear(); } };
}

/** @param {string} run @param {Context} ctx @param {Parameters<typeof parameterReader>[2]} [request] */
export function modelParameters(run, ctx, request) {
  const tools = modelControls(ctx.inspect);
  const reader = parameterReader(run, parameterSource, request);
  /** @type {State} */
  const state = ctx.place.parameters ??= {};
  const notice = h("p", { role: "status", class: "small" });
  const holder = h("fieldset", { class: "parameter-results" });
  const refresh = button("refresh", "Refresh parameters", () => load());
  const next = button("next", "Next window", () => load(true));
  next.hidden = true;
  const local = button("local", "Open local evidence", () => {
    const toggle = document.querySelector(".local-toggle");
    if (toggle instanceof HTMLElement && toggle.getAttribute("aria-expanded") === "false") toggle.click();
    else document.querySelector(".local-choice")?.querySelector("button")?.focus();
  });
  const element = h("section", { class: "parameters local-panel", "aria-labelledby": "parameter-heading" },
    h("div", { class: "grid-bar" }, h("h2", { id: "parameter-heading" }, "Parameters and updates"), refresh, next),
    notice, holder, h("div", { class: "grid-bar small" }, h("span", null, "Inspect gradient alignment and block update ratios from a replay."), local));
  /** @type {ReturnType<typeof explorer>|undefined} */
  let view;
  /** @type {Exclude<Awaited<ReturnType<typeof reader.load>>,undefined|{unchanged:boolean}>|undefined} */
  let snapshot;
  /** @type {ReturnType<typeof parameterWindow>|undefined} */
  let windowData;
  /** @type {Reports|undefined} */
  let reportSource;
  /** @type {string|null} */
  let basis = null;
  /** @type {number|undefined} */
  let at;
  let revision = 0, closed = false, waiting = false;
  let resume = ctx.place.focus?.id;
  let returning = Boolean(resume?.startsWith("parameter-"));
  const valid = () => !closed && !ctx.signal?.aborted && ctx.current() && !document.hidden;
  const active = () => valid() && !holder.disabled;
  on(element, "keydown", /** @param {KeyboardEvent} event */ (event) => {
    if (event.key === "Escape" && !(event.target instanceof HTMLSelectElement)) ctx.inspect.choose("escape");
  });
  function remember() {
    const focused = document.activeElement;
    if (focused && holder.contains(focused)) resume = focused.getAttribute("id") ?? undefined;
    const field = Array.from(holder.querySelectorAll("input")).find((item) => item.getAttribute("id") === resume);
    const folds = new Map(Array.from(holder.querySelectorAll("details"), (node) => [node.getAttribute("id"), node.open]));
    return { folds, restore: keepScroll(), value: field?.value, start: field?.selectionStart, end: field?.selectionEnd };
  }
  function lock() {
    const focused = document.activeElement;
    if (focused && holder.contains(focused)) resume = focused.getAttribute("id") ?? undefined;
    holder.inert = holder.disabled = next.disabled = true;
    holder.setAttribute("aria-disabled", "true");
    tools.sync();
    notice.textContent = at ? "Last read " + utcText(at) : "Reading parameter measurements…";
  }
  function pause(block = true) {
    revision++;
    reader.cancel();
    element.removeAttribute("aria-busy");
    if (block || !view) lock();
  }
  /** @param {boolean} cancel */
  function revoke(cancel) {
    basis = null;
    snapshot = windowData = undefined;
    if (cancel) {
      pause();
      if (!at) notice.textContent = catalogFailure({ status: 409 });
    } else lock();
  }
  /** @param {string} generation */
  function observe(generation) {
    if (generation === snapshot?.generation) return;
    if (snapshot) revoke(false);
    const { pin, preview } = ctx.inspect.current();
    if ([pin, preview].some((point) => point?.generation && !point.stale && point.generation !== generation)) {
      ctx.inspect.choose("invalidate");
    }
  }
  const suspend = () => pause();
  async function begin() {
    ctx.signal?.addEventListener("abort", suspend, { once: true });
    waiting = refresh.disabled = true;
    pause(false);
    basis = null;
    reportSource = undefined;
    const mine = revision;
    const before = await reader.generation(ctx.signal);
    if (mine !== revision || !valid()) return;
    if (before) observe(before);
    else lock();
    basis = before;
    return before;
  }
  /** @param {unknown} error */
  function fail(error) {
    const { pin, preview } = ctx.inspect.current();
    if (pin?.generation && pin.generation === snapshot?.generation || preview?.generation) ctx.inspect.choose("invalidate");
    notice.textContent = catalogFailure(error instanceof ReadFailure ? error : {}, at);
  }
  function stale() {
    waiting = refresh.disabled = true;
    pause();
    fail({});
  }
  async function load(more = false, recheck = false) {
    if (waiting || !valid() || more && !snapshot?.next) return;
    pause(!recheck);
    const mine = revision;
    element.setAttribute("aria-busy", "true");
    try {
      const result = await reader.load(more ? snapshot?.next : null, recheck ? snapshot?.generation : null, observe);
      if (!result || mine !== revision || !valid()) return;
      if (result.generation !== undefined) {
        windowData = parameterWindow(result, more ? windowData?.carry : undefined);
        snapshot = result;
      }
      if (!snapshot || !windowData) return;
      if (snapshot.generation !== basis) basis = null;
      const reports = basis && reportSource ? currentParameterReports(reportSource) : {};
      const evidence = parameterEvidence({ ...snapshot, ...windowData, ...reports });
      const resuming = holder.disabled;
      holder.inert = holder.disabled = next.disabled = false;
      holder.removeAttribute("aria-disabled");
      const prior = remember();
      const group = state.group;
      if (view && result.generation === undefined) {
        view.summaries(evidence.tables);
        if (resuming) view.sync();
      } else {
        view?.close();
        view = explorer(evidence, ctx, state, active);
        holder.replaceChildren(view.element);
      }
      for (const fold of holder.querySelectorAll("details")) {
        const open = prior.folds.get(fold.getAttribute("id"));
        if (open !== undefined && fold.open !== open) fold.open = open;
      }
      prior.restore();
      next.hidden = !snapshot.next;
      if (next.hidden && document.activeElement === next) refresh.focus({ preventScroll: true });
      if (resume?.startsWith("parameter-") && (document.activeElement === document.body || document.activeElement?.id === "main" ||
          document.activeElement?.getAttribute("id") === resume && !holder.contains(document.activeElement))) {
        if (resume.startsWith("parameter-row-")) {
          const index = evidence.rows.filter((row) => row.entity === state.entity).findIndex((row) => row.key === state.focusKey);
          if (index >= 0) state.table?.reveal?.(index);
          resume = index >= 0 ? "parameter-row-" + index : "parameter-name";
        }
        let target = Array.from(holder.querySelectorAll("[id]")).find((item) => item.getAttribute("id") === resume);
        if ((!target || target.hasAttribute("disabled")) && /-(previous|next)$/.test(resume)) {
          const toggle = resume.replace(/-(previous|next)$/, "-list-toggle");
          target = Array.from(holder.querySelectorAll("summary")).find((item) => item.getAttribute("id") === toggle);
        }
        if (target && "focus" in target && typeof target.focus === "function") target.focus({ preventScroll: true });
        else refresh.focus({ preventScroll: true });
        const editor = Array.from(holder.querySelectorAll("input")).find((input) => input.getAttribute("id") === resume);
        if (editor && prior.value !== undefined && (resume === "parameter-search" || group === state.group)) {
          editor.value = prior.value;
          editor.selectionStart = prior.start ?? null;
          editor.selectionEnd = prior.end ?? null;
        }
        if (returning && ctx.place.y) window.scrollTo?.(0, ctx.place.y);
      }
      returning = false;
      resume = undefined;
      at = Date.now();
      notice.textContent = windowData.limited ? "History limit reached. Some observations could not be verified." :
        evidence.complete ? "" : "Partial parameter evidence. Missing observations are unknown.";
    } catch (error) {
      if (mine === revision && valid()) {
        pause();
        fail(error);
      }
    } finally {
      if (mine === revision) element.removeAttribute("aria-busy");
    }
  }
  function visibility() {
    if (document.hidden) pause();
    else load(false, true);
  }
  // The shell renews its signal and performs the return read itself.
  if (!ctx.signal) document.addEventListener("visibilitychange", visibility);
  ctx.onTeardown(() => {
    closed = true;
    pause();
    view?.close();
    ctx.signal?.removeEventListener("abort", suspend);
    document.removeEventListener?.("visibilitychange", visibility);
  });
  /** @param {Reports} data */
  function update(data) {
    reportSource = data;
    return load(false, true);
  }
  function keepScroll() {
    const saved = new Map(Array.from(holder.querySelectorAll(".local-scroll"), (node) =>
      [node.getAttribute("id"), { left: node.scrollLeft, top: node.scrollTop }]));
    return () => {
      for (const node of holder.querySelectorAll(".local-scroll")) {
        const position = saved.get(node.getAttribute("id"));
        if (!position) continue;
        node.scrollLeft = position.left;
        node.scrollTop = position.top;
      }
    };
  }
  return { element, controls:tools.element, begin, stale, revoke, keepScroll,
    /** @param {Reports} data */
    refresh(data) {
      waiting = refresh.disabled = false;
      return update(data);
    },
    /** @param {Reports} data */
    reports(data) {
      if (!waiting && reportSource?.ranks === data.ranks) return update(data);
    },
  };
}
