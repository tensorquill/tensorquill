import { h, on, s, incidentHref } from "../dom.js";
import { ReadFailure } from "../api.js";
import { trainingReader } from "../training-data.js";
import { catalogFailure } from "../logic/catalog.js";
import { incidentKey } from "../logic.js";
import { trainingBasis, trainingReports } from "../logic/training-window.js";
import { trainingEvidence, trainingSelection, trainingRebind } from "../logic/training.js";
import { trainingRead, trainingTables, trainingLabel, trainingMarker, attachmentStep, trainingGroups } from "../logic/training-plots.js";
import { trainingPlots, tableWidths } from "./training-plots.js";

/** @import { TrainingTable } from "../../../types/training.js" */
/** @import { Inspection, Selection, SelectionAction, InspectionPoint } from "../../../types/selection.js" */
/**
 * @typedef {Parameters<typeof trainingReports>[0]} Reports
 * @typedef {import("./training-plots.js").PlotView} PlotView
 * @typedef {import("./training-plots.js").Bind} Bind
 * @typedef {Pick<Inspection,"watch"|"current"|"hover"|"choose"> & {readOnly?:()=>boolean}} Controls
 * @typedef {{group?:string, plot?:PlotView, control?:string, attachment?:string}} Saved
 * @typedef {Pick<import("../../../types/app.js").WorkspaceContext,"current"|"inspect"|"onTeardown"> & {
 *   place:{y?:number, focus?:{href?:string|null,cls?:string|null}|null, training?:boolean, trainingTables?:Map<string,TableState>, trainingView?:Saved}
 * }} Context
 * @typedef {Exclude<Awaited<ReturnType<ReturnType<typeof trainingReader>["load"]>>, undefined|{unchanged:boolean}>} Window
 * @typedef {{open?:boolean, start?:number, left?:number, top?:number}} TableState
 */

/** @param {string} label @param {() => void} action @returns {HTMLButtonElement} */
function button(label, action) {
  return on(h("button", { type: "button" }, label), "click", action);
}

/** @param {TrainingTable} table @param {string} run @param {Controls} inspect @param {TableState} state @param {Bind} bind */
export function records(table, run, inspect, state, bind, pinned = false) {
  const { title, columns, rows } = table;
  const id = (pinned ? "detail/" : "history/") + title;
  const body = h("tbody");
  const actions = rows.some((row) => row.target || row.attachments || row.incident);
  const labels = actions ? ["Inspect", ...columns] : columns;
  const scroll = h("div", { class: "local-scroll", role: "region", "aria-label": title, tabindex: 0 },
    h("table", { "aria-label": title }, h("thead", null, h("tr", null,
      labels.map((label) => h("th", { scope: "col" }, label)))), body));
  const prev = button("Previous", () => show(start - 100));
  const next = button("Next", () => show(start + 100));
  const note = h("span", { role: "status" });
  bind(scroll, id + "/scroll");
  bind(prev, id + "/previous");
  bind(next, id + "/next");
  on(scroll, "scroll", () => {
    state.top = scroll.scrollTop;
    state.left = scroll.scrollLeft;
  });
  let start = 0;
  /** @type {((selection:Selection) => void)[]} */
  const markers = [];
  /** @param {Selection} selection */
  function mark(selection) {
    for (const update of markers) update(selection);
  }
  /** @param {number} offset */
  function show(offset) {
    state.start = start = offset;
    markers.length = 0;
    scroll.scrollTop = 0;
    body.replaceChildren(...rows.slice(start, start + 100).map(({ target, cells, incident, peers, interval, attachments }) => {
      const links = h("td");
      const row = h("tr", null, actions ? links : null, cells.map((cell, index) =>
        h("td", null, interval && index === interval.column ? s("svg", { width: 144, height: 12, "aria-hidden": "true" },
          s("line", { x1: 0, x2: 144, y1: 6, y2: 6, stroke: "var(--rule)" }),
          s("rect", { x: interval.start * 142, width: Math.max(2, (interval.end - interval.start) * 142),
            height: 8, y: 2, fill: "currentColor" })) : cell)));
      if (target) {
        const pick = button("Step " + target.sample.step, () => inspect.choose("pin", target));
        if (inspect.readOnly) pick.disabled = target.available === false;
        pick.setAttribute("aria-label", trainingLabel(target) + " · Rank " + target.rank);
        bind(pick, JSON.stringify([id, target.rank, target.sample, target.entity, target.id, cells]));
        links.append(pick);
        on(row, "pointerenter", () => inspect.hover(target));
      }
      if (attachments) {
        const pick = h("select", { "aria-label": "Pin attachment · Rank " + attachments[0].rank },
          h("option", { disabled: true }, "Pin step…"),
          attachments.map(point => h("option", null, "Step " + point.sample.step)));
        on(pick, "change", () => {
          const point = attachments[pick.selectedIndex - 1];
          if (!pick.disabled && point) inspect.choose("pin", point);
        });
        bind(pick, JSON.stringify([id, cells]));
        links.append(pick);
        markers.push(selection => {
          pick.disabled = attachments[0].available === false || !!inspect.readOnly?.();
          pick.selectedIndex = attachments.findIndex(point => trainingMarker(selection, point) === "pin") + 1;
        });
      }
      if (target || peers?.length) {
        const pick = links.querySelector("button");
        markers.push((selection) => {
          const marker = trainingMarker(selection, target, peers);
          row.classList.toggle("training-selected", !!marker);
          pick?.setAttribute("aria-pressed", String(marker === "pin"));
          if (inspect.readOnly && pick) pick.setAttribute("aria-disabled", String(pick.disabled || inspect.readOnly()));
        });
      }
      if (incident) links.append(h("a", { class: pinned ? "training-pin-link" : "training-link",
        href: incidentHref(run, incidentKey(incident)) }, "Finding"));
      return row;
    }));
    note.textContent = (start + 1) + "–" + Math.min(rows.length, start + 100) + " of " + rows.length;
    prev.disabled = !start;
    next.disabled = start + 100 >= rows.length;
    if (document.activeElement === next && next.disabled) prev.focus();
    if (document.activeElement === prev && prev.disabled) next.focus();
    mark(inspect.current());
  }
  const summary = h("summary", null, title + " · " + rows.length);
  const fold = h("details", { open: state.open }, summary, scroll,
    rows.length > 100 ? h("div", { class: "local-actions" }, prev, note, next) : null);
  function display() {
    state.open = fold.open;
    if (fold.open) {
      if (!body.childElementCount) show((state.start ?? 0) < rows.length ? state.start ?? 0 : 0);
    } else {
      markers.length = 0;
      body.replaceChildren();
    }
  }
  bind(summary, id);
  on(fold, "toggle", display);
  if (state.open) display();
  return { fold, mark, restore() {
    if (fold.open) {
      scroll.scrollLeft = state.left ?? 0;
      scroll.scrollTop = state.top ?? 0;
    }
  } };
}

/** @param {string} run @param {"data"|"curves"} area @param {Context} ctx @param {Parameters<typeof trainingReader>[1]} [request] */
export function trainingPanel(run, area, ctx, request) {
  const { place } = ctx;
  const reader = trainingReader(run, request);
  const note = h("span", { role: "status" });
  /** @type {HTMLDivElement} */
  const content = h("div");
  const next = button("More evidence", () => load(windowData?.next ?? null, true));
  const reload = button("Refresh", () => select());
  const step = h("input", { class: "inspect-step", type: "text", inputmode: "numeric", autocomplete: "off" });
  const error = h("span", { role: "alert" });
  /** @param {string} [value] */
  function select(value) {
    saved.attachment = value;
    return load(null, true);
  }
  function isolate() {
    const value = attachmentStep(step.value);
    error.textContent = value == null ? "Enter a valid non-negative step." : "";
    if (value != null) return select(value);
  }
  on(step, "keydown", (/** @type {KeyboardEvent} */ event) => {
    if (event.key === "Enter") isolate();
  });
  const narrow = h("div", { class: "local-actions" }, h("label", null, "Attachment step ", step),
    button("Read step", isolate), error);
  narrow.hidden = true;
  next.hidden = true;
  const element = h("details", { class: "training local-panel", open: place.training },
    h("summary", { id: "training-head" }, area === "data" ? "Consumed batches, supervision and data quality" : "Objectives, learning rates and optimizer outcomes"),
    h("div", { class: "grid-bar" }, note, next, reload), narrow, content);
  /** @type {Window | undefined} */
  let windowData;
  /** @type {ReturnType<typeof trainingReports> | undefined} */
  let latest;
  let basis = "";
  let published = "";
  /** @type {number|undefined} */
  let at;
  let version = 0;
  /** @type {{basis:string, attachment?:string, request:ReturnType<typeof reader.load>} | undefined} */
  let explicit;

  /** @type {Map<string,TableState>} */
  const folds = place.trainingTables ??= new Map();
  /** @type {Saved} */
  const saved = place.trainingView ??= {};
  if (saved.attachment) step.value = saved.attachment;
  /** @type {WeakMap<Element,string>} */
  const controls = new WeakMap();
  /** @type {HTMLElement|undefined} */
  let requested;
  let restore = place.focus;
  /** @param {HTMLElement} node @param {string} key */
  function bind(node, key) {
    controls.set(node, key);
    if (key === saved.control) requested = node;
  }
  /** @type {(() => void)[]} */
  const releases = [];
  function release() {
    for (const stop of releases.splice(0)) stop();
  }
  function cancel(keepRequest = false) {
    const active = document.activeElement;
    if (active && content.contains(active)) {
      saved.control = controls.get(active);
      if (active.tagName === "A") restore = { href: active.getAttribute("href"), cls: active.getAttribute("class") };
    }
    requested = undefined;
    version++;
    content.setAttribute("inert", "");
    element.removeAttribute("aria-busy");
    if (!keepRequest) {
      reader.cancel();
      explicit = undefined;
    }
    release();
  }
  /** @param {Window} result @param {ReturnType<typeof trainingReports>} reports */
  function display(result, reports) {
    const model = trainingEvidence({ run, history: "resolved", generation: result.generation,
      complete: result.complete, partial: result.partial, pages: result.pages, related: result.related,
      attachment: result.attachment, rangeComplete: result.rangeComplete,
      catalogComplete: result.catalogComplete, catalogExhausted: result.catalogExhausted,
      catalogGaps: result.catalogGaps, catalogOmitted: result.catalogOmitted, limited: result.limited,
      pending: result.next?.pending, descriptors: result.descriptors, ...reports });
    release();
    const own = version;
    const active = () => own === version && ctx.current();
    let queued = false;
    /** @type {Controls} */
    const inspect = {
      current: ctx.inspect.current,
      watch: ctx.inspect.watch,
      hover(point) {
        if (!active() || ctx.inspect.current().pin) return;
        queued = true;
        ctx.inspect.hover(point);
      },
      /** @param {SelectionAction} action @param {InspectionPoint} [point] */
      choose(action, point) {
        if (!active()) return;
        if (action === "invalidate" || action === "dismiss" || action === "escape") ctx.inspect.choose(action);
        else if (point) ctx.inspect.choose(action, point);
      },
    };
    releases.push(() => { if (queued) ctx.inspect.cancel(false); });
    const { pin, preview } = inspect.current();
    const selectedPoint = pin ?? preview;
    if (selectedPoint?.generation && selectedPoint.generation !== model.generation) {
      const bound = trainingRebind(model, selectedPoint);
      if (bound) inspect.choose(pin ? "pin" : "preview", bound);
      else inspect.choose("invalidate");
    }
    const tables = trainingTables(model.tables, area);
    const selected = h("div", { class: "local-results training-detail" });
    const entries = tables.map((table, index) => {
      const state = folds.get(table.title) ?? { open: index === 0 };
      folds.set(table.title, state);
      return records(table, run, inspect, state, bind);
    });
    content.replaceChildren(h("ul", { class: "local-facts" }, model.summary.map((text) => h("li", null, text))));
    if (area === "curves") {
      const groups = trainingGroups(model.traces);
      const slot = h("div");
      /** @type {ReturnType<typeof trainingPlots>|undefined} */
      let plots;
      /** @param {string} key */
      function draw(key) {
        plots?.close();
        const traces = groups.get(key);
        if (!traces) {
          slot.replaceChildren(h("p", null, "Selected rank and attempt unavailable in this window."));
          return;
        }
        if (saved.group !== key) saved.plot = {};
        saved.group = key;
        plots = trainingPlots(traces, inspect, model.points, saved.plot ??= {},
          (node, control) => bind(node, JSON.stringify([key, control])));
        slot.replaceChildren(plots.element);
      }
      const group = saved.group ?? [...groups.keys()][0];
      if (groups.size > 1 || groups.size && !groups.has(group)) {
        const choice = h("select", { "aria-label": "Training curves" },
          !groups.has(group) ? h("option", { disabled: true, value: group }, group + " · unavailable") : null,
          [...groups.keys()].map((key) => h("option", { value: key }, key)));
        choice.value = group;
        bind(choice, "rank");
        content.append(on(choice, "change", () => draw(choice.value)));
      }
      content.append(slot);
      if (group) draw(group);
      releases.push(() => plots?.close());
    } else content.append(h("p", { class: "small" }, "Open Local evidence for supplied leakage and contamination audits."));
    content.append(selected);
    if (!entries.length) content.append(h("p", null, "No records in this window. Check training inputs and capture coverage."));
    else content.append(h("h3", null, "All records in this window"), h("div", { class: "local-results" }, entries.map((entry) => entry.fold)));
    for (const entry of entries) entry.restore();
    /** @type {Selection["pin"]} */
    let lastPin;
    const stop = tableWidths(content);
    /** @type {(() => void) | undefined} */
    let stopDetail;
    releases.push(() => { stop(); stopDetail?.(); });
    releases.push(inspect.watch((state) => {
      queued = false;
      for (const entry of entries) entry.mark(state);
      const pin = state.pin;
      if (pin === lastPin) return;
      lastPin = pin;
      stopDetail?.();
      selected.replaceChildren();
      if (!pin) return;
      const detail = trainingTables(trainingSelection(model, pin), area);
      const clear = button("Release pin", () => {
        inspect.choose("dismiss");
        document.getElementById("training-head")?.focus();
      });
      bind(clear, "release");
      selected.append(h("div", { class: "grid-bar" },
        h("h3", null, "Pinned · " + trainingLabel(pin) + " · Rank " + pin.rank), clear));
      if (!detail.length) selected.append(h("p", null, model.pending ? "Selection unresolved in this window." : "This selection is unavailable in the current window."));
      for (const table of detail) selected.append(records(table, run, inspect, { open: true }, bind, true).fold);
      stopDetail = tableWidths(selected);
    }));
  }

  function restoreFocus() {
    const active = document.activeElement;
    const free = !active || active === document.body || active.id === "main" || controls.has(active) && !content.contains(active);
    if (requested && free) requested.focus({ preventScroll: true });
    else if (restore?.href && free) {
      const link = Array.from(content.querySelectorAll("a"))
        .find((item) => item.getAttribute("href") === restore?.href && item.getAttribute("class") === restore?.cls);
      if (link) {
        if (place.y) window.scrollTo?.(0, place.y);
        link.focus();
      }
    }
    requested = undefined;
    saved.control = undefined;
    restore = undefined;
  }

  /** @param {Window["next"]} cursor @param {boolean} [force] */
  async function load(cursor, force = false) {
    if (!element.open || !latest || !ctx.current() || document.hidden) return;
    const attachment = saved.attachment;
    const resume = !force && !cursor && explicit?.basis === basis && explicit.attachment === attachment ? explicit : null;
    cancel(!!resume);
    const own = version, reports = latest;
    next.disabled = true;
    element.setAttribute("aria-busy", "true");
    note.textContent = at ? trainingRead(at, true, windowData?.partial) + " · Refreshing…" : "Reading training evidence…";
    try {
      const same = !force && !cursor && published === basis && windowData?.attachment === attachment;
      const request = resume?.request ?? reader.load(cursor, same ? windowData?.generation ?? null : null, attachment);
      if (force) explicit = { basis, attachment, request };
      const result = await request;
      if (!result || own !== version || !ctx.current()) return;
      const accepted = "unchanged" in result ? windowData : result;
      if (!accepted) return;
      display(accepted, reports);
      windowData = accepted;
      published = basis;
      at = Date.now();
      content.removeAttribute("inert");
      restoreFocus();
      next.disabled = false;
      next.hidden = !accepted.next;
      narrow.hidden = !accepted.partial;
      error.textContent = "";
      reload.textContent = accepted.partial ? "Refresh from start" : "Refresh";
      const scope = accepted.attachment;
      note.textContent = (scope == null ? "" : "Attachment " + scope + " · ") + trainingRead(at, false, accepted.partial) +
        (accepted.limited ? " · Window limit reached" : "");
    } catch (error) {
      if (own !== version || !ctx.current()) return;
      invalidate();
      const { pin, preview } = ctx.inspect.current();
      if (windowData && (pin ?? preview)?.generation === windowData.generation) ctx.inspect.choose("invalidate");
      note.textContent = catalogFailure(error instanceof ReadFailure ? error : {}, at);
    } finally {
      if (own === version) {
        explicit = undefined;
        element.removeAttribute("aria-busy");
      }
    }
  }
  function invalidate() {
    cancel();
    next.hidden = narrow.hidden = true;
    note.textContent = trainingRead(at, true, windowData?.partial);
  }
  function begin(polling = true) {
    latest = undefined;
    reload.disabled = true;
    next.disabled = true;
    cancel(polling && !!explicit);
    if (element.open) note.textContent = trainingRead(at, true, windowData?.partial);
  }
  on(element, "toggle", () => {
    place.training = element.open;
    if (!element.open) {
      cancel();
      windowData = undefined;
      at = undefined;
      next.hidden = narrow.hidden = true;
      content.replaceChildren();
      return;
    }
    return load(null);
  });
  function visibility() {
    if (document.hidden) begin(false);
  }
  document.addEventListener("visibilitychange", visibility);
  ctx.onTeardown(() => {
    document.removeEventListener?.("visibilitychange", visibility);
    begin(false);
  });
  /** @param {Reports} data */
  function refresh(data) {
    basis = trainingBasis(data);
    latest = trainingReports(data);
    reload.disabled = false;
    return load(null);
  }
  return {
    element, begin, stale: () => begin(false), refresh,
    /** @param {Reports} data */
    reports(data) {
      if (latest && trainingBasis(data) !== basis) return refresh(data);
    },
  };
}
