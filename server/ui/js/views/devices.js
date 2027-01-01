import { h, on, s } from "../dom.js";
import { deviceReader } from "../device-data.js";
import { deviceMetrics, deviceReadings } from "../logic/devices.js";
import { deviceGroups, deviceOptions, initialDeviceGroup, deviceHistory, deviceRead, deviceRebind, deviceStep, devicePinNotice } from "../logic/device-view.js";
import { catalogRetry } from "../logic/catalog.js";
import { ReadFailure } from "../api.js";
import { attachmentStep } from "../logic/training-plots.js";
import { records } from "./training.js";
import { trainingPlots, tableWidths } from "./training-plots.js";

/** @import { InspectionPoint, SelectionAction } from "../../../types/selection" */
/** @typedef {NonNullable<Awaited<ReturnType<ReturnType<typeof deviceReader>["load"]>>>} Window */
/** @typedef {{ open?:boolean, group?:string, plot?:import("./training-plots.js").PlotView, table?:Parameters<typeof records>[3] }} Saved */

/**
 * @param {string} run
 * @param {Pick<import("../../../types/app").WorkspaceContext,"current"|"onTeardown"|"inspect"|"random"> & {place:{y?:number, devices?:Saved}}} ctx
 * @param {Parameters<typeof deviceReader>[1]} [request]
 */
export function devicePanel(run, ctx, request) {
  const saved = ctx.place.devices ??= {};
  const reader = deviceReader(run, request);
  const note = h("span", { role: "status" });
  const content = h("div");
  const step = h("input", { class: "inspect-step", type: "text", inputmode: "numeric", autocomplete: "off" });
  const jump = h("button", { type: "button" }, "Pin step");
  const problem = h("span", { role: "status" });
  const notice = h("span", { role: "status" });
  const stepControls = h("div", { class: "local-actions" }, h("label", null, "Attachment step ", step), jump, problem);
  stepControls.hidden = true;
  const reload = on(h("button", { type: "button" }, "Refresh"), "click", () => load(null));
  const next = on(h("button", { type: "button" }, "More observations"), "click", () => load(current?.next ?? null));
  next.hidden = true;
  const element = h("details", { class: "training local-panel devices", open: saved.open ?? true },
    h("summary", { id: "devices-head" },
      s("svg", { viewBox: "0 0 20 20", width: 20, height: 20, "aria-hidden": "true" },
        s("path", { d: "M4 4h12v12H4z M8 8h4v4H8z M8 1v3m4-3v3M8 16v3m4-3v3M1 8h3m-3 4h3M16 8h3m-3 4h3" })),
      "Device health, energy and memory", h("span", null, "GPU activity, allocation, power and clocks")),
    h("div", { class: "local-actions" }, reload, next, note, notice, stepControls), content,
    h("p", null, "For SM and Tensor Core activity, physical links and kernel bandwidth, choose a device summary in Local evidence."));
  /** @type {Window|undefined} */
  let current;
  /** @type {number[]|null} */
  let expected = null;
  /** @type {string|undefined} */
  let owner;
  /** @type {Window["next"]} */
  let position = null;
  let version = 0, requestId = 0, at = 0;
  /** @type {(() => void)[]} */
  const stops = [];
  /** @type {WeakMap<Element, string>} */
  const controls = new WeakMap();
  let dated = false, suspended = false, failures = 0;
  /** @type {number|undefined} */
  let retry;
  /** @type {Window["next"]} */
  let retryCursor = null;
  /** @type {{cursor:Window["next"], promise:Promise<void>}|undefined} */
  let pending;
  let updateButtons = () => {};
  let go = () => {};
  const syncPin = () => { notice.textContent = devicePinNotice(ctx.inspect.current(), run, current); };
  ctx.onTeardown(ctx.inspect.watch(syncPin));
  on(step, "keydown", (/** @type {KeyboardEvent} */ event) => {
    if (event.key === "Enter") go();
  });
  on(jump, "click", () => go());
  /** @type {void | (() => void)} */
  let releasePreview;
  function release() {
    releasePreview?.();
    version++;
    updateButtons = () => {};
    for (const stop of stops.splice(0)) stop();
  }
  function cancel() {
    requestId++;
    pending = undefined;
    reader.cancel();
    element.removeAttribute("aria-busy");
  }
  function markDated() {
    releasePreview?.();
    dated = true;
    next.hidden = true;
    jump.setAttribute("aria-disabled", "true");
    updateButtons();
    note.textContent = deviceRead(at, true, current?.complete);
  }
  function stale() {
    suspended = true;
    cancel();
    markDated();
  }
  /** @param {Window} result */
  function display(result) {
    const all = "readings" in result ? result.readings : deviceReadings(result.pages, result.complete);
    const groups = deviceGroups(all);
    const slot = h("div");
    const select = h("select", { "aria-label": "Device observations" },
      deviceOptions(groups).map(({ value, label }) => h("option", { value, title: value }, label)));
    const key = document.activeElement && controls.get(document.activeElement);
    /** @type {HTMLElement|undefined} */
    let focus;
    /** @param {HTMLElement} node @param {string} id */
    function bind(node, id) {
      controls.set(node, id);
      if (key === id) focus = node;
    }
    bind(select, "group");
    const { pin, preview } = ctx.inspect.current();
    const target = deviceRebind(pin ?? preview, run, result.generation, all, result.complete);
    if (!pin && preview && target !== undefined) ctx.inspect.reconcilePreview(preview, target);
    else if (target === null) ctx.inspect.choose("invalidate");
    else if (target) ctx.inspect.choose("pin", target);
    content.replaceChildren(...result.gaps.map((gap) => h("p", null, gap)));
    go = () => {};
    problem.textContent = "";
    stepControls.hidden = !groups.size;
    if (!groups.size) {
      content.append(h("p", null, "No device samples in this window. Check CUDA allocation and NVML collection."));
      return;
    }
    content.append(h("div", { class: "grid-bar" }, h("label", { class: "device-group" }, "Observations ", select)), slot);
    function show() {
      release();
      const group = saved.group ?? initialDeviceGroup(groups);
      const rows = group && groups.get(group);
      if (!rows) {
        select.selectedIndex = -1;
        slot.replaceChildren(h("p", null, "Selected observations unavailable in this window. Choose another group."));
        return;
      }
      saved.group = group;
      select.value = group;
      const own = version;
      const active = () => !dated && own === version && ctx.current() && element.open;
      /** @type {Parameters<typeof records>[2]} */
      const inspect = {
        current: ctx.inspect.current, watch: ctx.inspect.watch, readOnly: () => dated,
        hover(point) {
          if (!active() || ctx.inspect.current().pin) return;
          releasePreview = ctx.inspect.hover(point);
          return releasePreview;
        },
        /** @param {SelectionAction} action @param {InspectionPoint} [point] */
        choose(action, point) {
          if (!active()) return;
          if (action === "invalidate" || action === "dismiss" || action === "escape") ctx.inspect.choose(action);
          else if (point) ctx.inspect.choose(action, point);
        },
      };
      const history = deviceHistory(run, result.generation, rows, deviceMetrics, all, result.complete);
      const plots = history.traces.length ? trainingPlots(history.traces, inspect, history.points, saved.plot ??= {}, bind, true) : null;
      const entry = records(history.table, run, inspect, saved.table ??= { open: !plots || rows[0].group === "health" }, bind);
      if (history.device) entry.fold.append(h("p", { class: "small" }, "Device ID · " + history.device));
      slot.replaceChildren(h("p", null, history.scope),
        plots ? h("div", { class: "chart-grid" }, plots.element) : h("p", null, "No numeric samples to plot."),
        h("div", { class: "local-results" }, entry.fold));
      entry.restore();
      updateButtons = () => entry.mark(inspect.current());
      stops.push(inspect.watch(entry.mark), tableWidths(slot));
      if (plots) stops.push(plots.close);
      return history.points;
    }
    go = () => {
      if (!element.open || dated || !ctx.current()) return;
      const value = attachmentStep(step.value);
      const hit = value == null ? undefined : deviceStep(groups, saved.group, value);
      problem.textContent = hit ? "" : value == null ? "Enter a non-negative step." :
        result.complete ? "No sample for this group at this step." : "Step unresolved in this window.";
      if (!hit) return;
      saved.group = hit.label;
      saved.table = { open: true, start: 100 * Math.floor(hit.index / 100) };
      saved.plot = undefined;
      const point = show()?.[hit.index];
      if (!point) return;
      ctx.inspect.choose("pin", point);
      const scroll = slot.querySelector(".local-scroll");
      const row = scroll?.querySelector(".training-selected");
      if (scroll && row && scroll.clientHeight) {
        scroll.scrollTop += Math.max(0, row.getBoundingClientRect().bottom - scroll.getBoundingClientRect().bottom);
      }
    };
    on(select, "change", () => {
      if (!content.contains(select)) return;
      problem.textContent = "";
      saved.group = select.value;
      saved.table = saved.plot = undefined;
      show();
    });
    show();
    focus?.focus({ preventScroll: true });
  }
  /** @param {Window["next"]} cursor */
  function load(cursor) {
    if (!element.open || suspended || !ctx.current() || document.hidden || retry != null) return;
    if (pending?.cursor === cursor) return pending.promise;
    if (pending) cancel();
    const own = ++requestId;
    const promise = read(cursor, own).finally(() => {
      if (own === requestId) {
        pending = undefined;
        element.removeAttribute("aria-busy");
      }
    });
    pending = { cursor, promise };
    return promise;
  }
  /** @param {Window["next"]} cursor @param {number} own */
  async function read(cursor, own) {
    element.setAttribute("aria-busy", "true");
    note.textContent = at ? deviceRead(at, dated, current?.complete) + " · Refreshing…" : "Reading device samples…";
    try {
      const result = await reader.load(cursor, expected);
      if (!result || own !== requestId || !ctx.current() || !element.open) return;
      dated = false;
      failures = 0;
      jump.removeAttribute("aria-disabled");
      if (cursor !== position || current?.generation !== result.generation || current.complete !== result.complete) {
        release();
        display(result);
      } else updateButtons();
      current = result;
      syncPin();
      position = cursor;
      at = Date.now();
      note.textContent = deviceRead(at, false, result.complete);
      next.hidden = !result.next;
      reload.textContent = cursor ? "Refresh from start" : "Refresh";
    } catch (error) {
      if (own !== requestId || !ctx.current()) return;
      markDated();
      const delay = catalogRetry(error instanceof ReadFailure ? error : {}, failures++, ctx.random?.() ?? Math.random());
      if (delay === null) {
        note.textContent += " · Read failed. Refresh from the start.";
        return;
      }
      note.textContent += " · Read failed. Retrying in " + Math.ceil(delay / 1000) + " s.";
      reload.setAttribute("aria-disabled", "true");
      retryCursor = cursor?.calculated ? null : cursor;
      retry = setTimeout(() => {
        retry = undefined;
        reload.removeAttribute("aria-disabled");
        return load(retryCursor);
      }, delay);
    }
  }
  on(element, "toggle", () => {
    saved.open = element.open;
    if (element.open) {
      if (!pending && !current) return load(position?.calculated ? null : position);
      return;
    }
    cancel();
    release();
    content.replaceChildren();
    go = () => {};
    stepControls.hidden = true;
    current = undefined;
    syncPin();
    at = 0;
  });
  function visibility() {
    if (document.hidden) stale();
  }
  document.addEventListener("visibilitychange", visibility);
  ctx.onTeardown(() => {
    document.removeEventListener?.("visibilitychange", visibility);
    clearTimeout(retry);
    cancel();
    release();
  });
  /** @param {number[]|null} ranks @param {string} [scope] */
  function refresh(ranks, scope = JSON.stringify(ranks)) {
    suspended = false;
    if (owner !== undefined && owner !== scope) {
      cancel();
      position = retryCursor = null;
      if (current && !dated) markDated();
    }
    owner = scope;
    expected = ranks;
    return pending?.promise ?? load(position?.calculated ? null : position);
  }
  return { element, refresh, stale };
}
