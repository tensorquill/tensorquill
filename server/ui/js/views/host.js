import { h, on, s } from "../dom.js";
import { ReadFailure } from "../api.js";
import { forecast } from "../logic/work-rates.js";
import { hostReader } from "../host-data.js";
import { hostModel, hostRebind, hostNotice, hostRead, replacedScope } from "../logic/host-view.js";
import { catalogRetry } from "../logic/catalog.js";
import { records } from "./training.js";
import { trainingGroups } from "../logic/training-plots.js";
import { trainingPlots, tableWidths } from "./training-plots.js";

/** @import { Window } from "../host-data.js" */
/** @typedef {{open?:boolean, group?:string, plot?:import("./training-plots.js").PlotView, tables?:Map<string, Parameters<typeof records>[3]>}} Saved */

/** @typedef {ReturnType<typeof hostModel>["rates"]} Rates */

function workForecast() {
  const amount = h("input", { class: "inspect-step", type: "text", inputmode: "numeric", autocomplete: "off" });
  const unit = h("select", { "aria-label": "Remaining work unit" });
  const confirm = h("input", { type: "checkbox", class: "work-confirm", autocomplete: "off" });
  const assumption = h("span");
  const result = h("div", { role: "status" });
  const element = h("section", { class: "work-forecast", hidden: true },
    h("h3", null, "Conditional ETA"),
    h("div", { class: "local-actions" }, h("label", null, "Remaining work", amount), unit),
    h("label", null, confirm, assumption), result);
  /** @type {Rates | undefined} */
  let rates;
  function reset() {
    amount.value = "";
    confirm.checked = false;
    result.replaceChildren();
  }
  function estimate() {
    result.replaceChildren();
    if (!rates || !confirm.checked) return;
    const { facts, gaps } = forecast(rates, rates.units[unit.selectedIndex], amount.value);
    result.append(...facts.map(text => h("p", null, text)), ...gaps.map(text => h("p", { class: "local-caution" }, text)));
  }
  on(amount, "input", estimate);
  on(confirm, "change", estimate);
  on(unit, "change", reset);
  /** @param {Rates} [next] */
  function show(next) {
    if (!next || rates?.key !== next.key) {
      reset();
      unit.replaceChildren(...(next?.units ?? []).map(name => h("option", null, name)));
    }
    rates = next;
    element.hidden = !rates?.units.length;
    assumption.textContent = rates?.assertion ?? "";
    estimate();
  }
  return { element, show, reset };
}

/** @param {string} run
 * @param {Pick<import("../../../types/app").WorkspaceContext,"current"|"inspect"|"onTeardown"|"random"|"onLocal"> & {place:{y?:number,host?:Saved}}} ctx
 * @param {Parameters<typeof hostReader>[1]} [request] */
export function hostPanel(run, ctx, request) {
  const saved = ctx.place.host ??= {};
  const folds = saved.tables ??= new Map();
  const reader = hostReader(run, request);
  const note = h("span", { role: "status" });
  const notice = h("span", { role: "status" });
  const content = h("div");
  const history = h("div", { class: "host-history" });
  const basis = h("div");
  const work = h("div", { class: "work-rates" });
  const eta = workForecast();
  ctx.onLocal?.(eta.reset);
  const reload = on(h("button", { type: "button" }, "Refresh"), "click", () => load(null));
  const more = on(h("button", { type: "button", hidden: true }, "More observations"), "click", () => load(current?.next ?? null));
  const pauses = on(h("input", { type: "checkbox", autocomplete: "off" }), "change", display);
  const assertion = h("label", { hidden: true }, pauses, " I recorded all pauses in this history or there were none");
  const element = h("details", { class: "training local-panel host-timing", open: saved.open ?? true },
    h("summary", { id: "host-head" },
      s("svg", { viewBox: "0 0 20 20", width: 20, height: 20, "aria-hidden": "true" },
        s("path", { d: "M2 10h4l2-6 4 12 2-6h4" })),
      "Host timing, work rates, loader and resources", h("span", null, "CPU and memory charts, throughput and phase timing")),
    h("div", { class: "local-actions" }, reload, more, note, notice), history, assertion, basis, h("div", { class: "work-window" }, work, eta.element), content,
    h("p", null, "For compilation, communication and device overlap, choose a trace summary in Local evidence."));
  /** @type {Window|undefined} */
  let current;
  /** @type {import("../logic/host-view.js").Scope|undefined} */
  let scope;
  let partial = false;
  let mark = () => {};
  /** @type {Promise<void>|undefined} */
  let pending;
  /** @type {number|undefined} */
  let retry;
  let at = 0, revision = 0, failures = 0, suspended = false, dated = false;
  /** @type {WeakMap<Element,string>} */
  const controls = new WeakMap();
  /** @type {Array<() => void>} */
  const releases = [];
  /** @type {void | (() => void)} */
  let releasePreview;
  function release() {
    releasePreview?.();
    mark = () => {};
    for (const stop of releases.splice(0)) stop();
  }
  function display() {
    if (!current) return;
    const { generation } = current;
    const model = hostModel(run, current, scope, pauses.checked);
    const { tables, gaps, facts, empty, canConfirm } = model;
    partial = model.partial;
    assertion.hidden = !canConfirm;
    release();
    const key = document.activeElement && controls.get(document.activeElement);
    /** @type {HTMLElement|undefined} */
    let focus;
    /** @type {Parameters<typeof records>[4]} */
    function bind(node, id) {
      controls.set(node, id);
      if (key === id) focus = node;
    }
    const { pin } = ctx.inspect.current();
    const point = hostRebind(pin, run, generation, tables, !partial);
    if (point === null) ctx.inspect.choose("invalidate");
    else if (point) ctx.inspect.choose("pin", point);
    notice.textContent = hostNotice(ctx.inspect.current().pin, run, generation, !partial);
    const window = current;
    const active = () => !dated && element.open && ctx.current() && current === window;
    /** @type {Parameters<typeof records>[2]} */
    const inspect = {
      current: ctx.inspect.current, watch: ctx.inspect.watch, readOnly: () => dated,
      hover(target) {
        if (active() && target.available !== false && !ctx.inspect.current().pin) {
          releasePreview = ctx.inspect.hover(target);
          return releasePreview;
        }
      },
      /** @param {import("../../../types/selection").SelectionAction} action @param {import("../../../types/selection").InspectionPoint} [target] */
      choose(action, target) {
        if (!active()) return;
        if (action === "escape") ctx.inspect.choose(action);
        else if ((action === "move" || action === "pin") && target && target.available !== false) ctx.inspect.choose(action, target);
      },
    };
    /** @param {Rates["tables"]} source */
    const renderTables = source => source.map(table => {
      const state = folds.get(table.title) ?? { open: false };
      folds.set(table.title, state);
      return records(table, run, inspect, state, bind);
    });
    const { rates, summary, highlights } = model;
    const comparisons = renderTables(rates.tables);
    basis.replaceChildren(
      h("ul", { class: "local-facts" }, rates.facts.map(text => h("li", null, text))),
      ...rates.gaps.map(gap => h("p", { class: "local-caution" }, gap)));
    work.replaceChildren(
      h("div", { class: "local-results" }, comparisons.map(entry => entry.fold)),
      h("p", { class: "small" }, "Cost and MFU need a work summary and matching report in Local evidence."));
    eta.show(rates);
    const observations = renderTables(tables);
    const entries = [...comparisons, ...observations];
    const groups = trainingGroups(model.traces);
    const slot = h("div", { class: "chart-grid" });
    const select = h("select", { "aria-label": "Resource history" },
      [...groups.keys()].map(label => h("option", null, label)));
    bind(select, "resources");
    let close = () => {};
    releases.push(() => close());
    function show() {
      close();
      releasePreview?.();
      const group = saved.group ?? groups.keys().next().value;
      const traces = group && groups.get(group);
      if (!traces) {
        select.selectedIndex = -1;
        slot.replaceChildren(h("p", null, "Selected resource history unavailable in this window."));
        return;
      }
      saved.group = group;
      select.value = group;
      const plots = trainingPlots(traces, inspect, tables.flatMap(table => table.rows.flatMap(row => row.peers ?? [])), saved.plot ??= {}, bind, true);
      close = plots.close;
      slot.replaceChildren(plots.element);
    }
    on(select, "change", () => {
      if (!active()) return;
      saved.group = select.value;
      saved.plot = {};
      show();
    });
    const jumps = h("div", { class: "host-jumps" }, "Exact tables",
      [...rates.tables, ...tables].map(({ title }, index) => {
        const button = h("button", { type: "button" }, title);
        bind(button, "jump/" + title);
        return on(button, "click", () => {
          const { fold } = entries[index];
          fold.open = true;
          fold.querySelector("summary")?.focus();
        });
      }));
    history.replaceChildren(
      ...(summary || highlights.length ? [h("div", { class: "host-speed" },
        summary && h("div", null, "Attempts / s", h("strong", null, summary.attempts), summary.steps),
        summary?.tokens != null && h("div", null, "Valid tokens / s", h("strong", null, summary.tokens), summary.steps),
        highlights.map(({ reading, unit, value, step }) => h("div", null, reading,
          h("strong", null, value, h("span", null, " " + unit)), "Attached at step " + step))),
        ...(summary ? [h("p", { class: "small" }, "Rates use rank 0 elapsed time, including gaps and skipped attempts.")] : [])] : []),
      ...gaps.map(gap => h("p", { class: "local-caution" }, gap)),
      ...(groups.size ? [h("div", { class: "host-scope" }, h("strong", null, "Resource history"),
        groups.size > 1 || saved.group && !groups.has(saved.group) ? select : null,
        h("span", null, "By attachment step · Observation times may differ. Hosts and memory may be shared.")), slot] : []),
      ...(entries.length > 1 ? [jumps] : []));
    if (groups.size) show();
    content.replaceChildren();
    if (empty) content.append(h("p", null, empty));
    else content.append(
      h("ul", { class: "local-facts" }, facts.map(text => h("li", null, text))),
      h("div", { class: "local-results" }, observations.map(entry => entry.fold)));
    entries.forEach(entry => entry.restore());
    mark = () => {
      select.disabled = dated;
      entries.forEach(entry => entry.mark(inspect.current()));
    };
    releases.push(tableWidths(work), tableWidths(content), inspect.watch(selection => {
      notice.textContent = hostNotice(selection.pin, run, generation, !partial);
      entries.forEach(entry => entry.mark(selection));
    }));
    focus?.focus({ preventScroll: true });
  }

  function cancel() {
    clearTimeout(retry);
    retry = undefined;
    reload.removeAttribute("aria-disabled");
    revision++;
    reader.cancel();
    pending = undefined;
    element.removeAttribute("aria-busy");
  }
  function markDated() {
    releasePreview?.();
    dated = true;
    if (eta.element.contains(document.activeElement)) reload.focus();
    eta.show();
    more.hidden = true;
    pauses.disabled = true;
    note.textContent = hostRead(at, true, partial, "idle");
    mark();
  }
  function stale() {
    suspended = true;
    cancel();
    markDated();
  }
  /** @param {Window["next"]} cursor @param {boolean} [poll] */
  function load(cursor, poll = false) {
    if (!ctx.current() || !element.open || document.hidden || suspended || retry != null) return;
    if (pending) return pending;
    const own = ++revision;
    element.setAttribute("aria-busy", "true");
    note.textContent = hostRead(at, dated, partial, "loading");
    pending = reader.load(cursor, poll && !dated ? current?.generation : undefined).then(result => {
      if (!result || revision !== own || !ctx.current() || !element.open) return;
      dated = false;
      failures = 0;
      pauses.disabled = false;
      if (!("unchanged" in result)) {
        current = result;
        pauses.checked = false;
        display();
      }
      at = Date.now();
      note.textContent = hostRead(at, false, partial, "idle");
      more.hidden = !current?.next;
      if (more.hidden && document.activeElement === more) reload.focus();
    }).catch(error => {
      if (revision !== own || !ctx.current()) return;
      markDated();
      const delay = catalogRetry(error instanceof ReadFailure ? error : {}, failures++, ctx.random?.() ?? Math.random());
      note.textContent = hostRead(at, dated, partial, "failed", delay);
      if (delay != null) {
        reload.setAttribute("aria-disabled", "true");
        retry = setTimeout(() => {
          retry = undefined;
          reload.removeAttribute("aria-disabled");
          load(cursor && "calculations" in cursor ? null : cursor);
        }, delay);
      }
    }).finally(() => {
      if (revision !== own) return;
      pending = undefined;
      element.removeAttribute("aria-busy");
    });
    return pending;
  }
  on(element, "toggle", () => {
    saved.open = element.open;
    if (element.open) return load(null, true);
    cancel();
    release();
    current = undefined;
    eta.show();
    history.replaceChildren();
    basis.replaceChildren();
    work.replaceChildren();
    content.replaceChildren();
    notice.textContent = "";
    pauses.checked = false;
    assertion.hidden = more.hidden = true;
    at = 0;
  });
  function visibility() {
    if (document.hidden) stale();
  }
  document.addEventListener("visibilitychange", visibility);
  ctx.onTeardown(() => {
    document.removeEventListener?.("visibilitychange", visibility);
    eta.show();
    cancel();
    release();
  });
  /** @param {typeof scope} [next] */
  function refresh(next) {
    suspended = false;
    const changed = replacedScope(scope, next);
    scope = next;
    if (changed) {
      cancel();
      if (current) markDated();
    }
    return load(null, !changed);
  }
  return { element, stale, refresh };
}
