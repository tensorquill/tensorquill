/** @import { RowsPage, SeriesPage } from "../../../types/api" */
/** @import { Context } from "../../../types/app" */
/** @import { PlotBinding } from "../../../types/chart" */
/** @import { IncidentChart, IncidentMount, Zoom } from "../../../types/investigation" */
/** @import { Measurement } from "../../../types/measurements" */
/** @import { InspectionPoint, Peer, Selection, StepRange } from "../../../types/selection" */
/** @typedef {(event: KeyboardEvent) => void} KeyHandler */

import { adjacentTraining } from "../selection.js";
import { drawChart, linkPlot } from "../chart.js";
import { metricReader } from "../catalog-data.js";
import { cursorCenter, timingNote, stepReading, comparisonPoints, comparisonSeries, compatiblePeer, metricEntry, sampleQuery, sampleSelection } from "../logic.js";
import { apiPath, queryPath, read } from "../api.js";
import { h, on } from "../dom.js";
import { incidentPoint, incidentReading, secondarySpike } from "../logic/selection.js";
import { seriesValue } from "../logic/series.js";
import { inspectionZoom, adjacentUpdate, inspectedHere, ownAttempt, seriesQuery, seriesReadout, stepInput } from "../logic.js";

/** @type {WeakMap<IncidentMount, { key: string, primary: boolean, target: HTMLElement }>} */
const restorePrecision = new WeakMap();

/** @param {IncidentMount} kept @param {string} key @param {string} [id] */
function seriesOutput(kept, key, id) {
  const output = h("span", { class: "step-value", id });
  const raw = h("span");
  const summary = h("summary", null, "Exact value");
  const details = h("details", { class: "series-precision", hidden: true }, summary, raw);
  details.open = kept.open.has(key);
  const pending = restorePrecision.get(kept);
  if (pending?.primary === !!id) restorePrecision.delete(kept);
  let refocus = pending?.key === key ? pending.target : null;
  const element = h("div", { class: "series-reading" }, output, details);
  /** @param {ReturnType<typeof seriesReadout>} value */
  function show(value) {
    output.textContent = value.text;
    raw.textContent = value.exact ?? "";
    details.hidden = value.exact == null;
    if (refocus && !details.hidden) {
      const active = document.activeElement;
      if (active === refocus || active === document.body || active?.getAttribute("id") === "finding-evidence") {
        summary.focus({ preventScroll: true });
      }
      refocus = null;
    }
  }
  function save() {
    if (details.open) kept.open.add(key);
    else kept.open.delete(key);
    if (document.activeElement === summary) restorePrecision.set(kept, { key, primary: !!id, target: summary });
  }
  return { element, output, show, save };
}

/**
 * verifySpike checks the resolved row against the finding's current report before publication.
 * @param {IncidentChart} state
 * @param {StepRange} range
 * @param {SeriesPage} series
 * @param {HTMLElement} holder
 * @param {HTMLElement} head
 * @param {HTMLElement} table
 * @param {(next: Zoom) => void} zoom
 */
export function inspectSeries({ route, data, incident, rank, spec, kept, ctx, verifySpike }, range, series, holder, head, table, zoom) {
  const control = ctx.inspect;
  const extent = { first: data.first, last: data.last };
  const rankData = data.ranks.find((row) => row.rank === rank);
  const attempt = ownAttempt(incident) ?? rankData?.attempt;
  const keyForFinding = ctx.place?.selection?.key ?? route.key;
  const source = JSON.stringify([spec.kind, spec.name]);
  /** @param {string} step @param {InspectionPoint | null} [from] @returns {InspectionPoint} */
  function target(step, from) {
    const point = incidentPoint(incident, route.run, rank, keyForFinding, step, attempt);
    if (!point.occurrence && from && !from.stale && !from.pending &&
        (from.occurrence === keyForFinding || from.neighborOf === keyForFinding)) {
      return { ...point, series: source, neighborOf: keyForFinding, sample: { step, attempt: from.sample.attempt } };
    }
    return { ...point, series: source };
  }
  const updates = series.points.map(([step]) => target(String(step)));
  const scope = target(String(incident.step));
  /** @param {Selection} state */
  function selectedHere(state) {
    const point = state.preview ?? state.pin;
    const member = point?.neighborOf === keyForFinding || point?.occurrence === keyForFinding && secondarySpike(incident, point.sample.step);
    return inspectedHere(state, member ? { ...scope, sample: point.sample } : scope);
  }
  const input = h("input", { class: "inspect-step", id: "inspect-step", type: "text", inputmode: "numeric", autocomplete: "off" });
  const pin = h("button", { class: "pin-step", id: "pin-step", type: "button" }, "Pin");
  const live = h("button", { type: "button", id: "inspect-live" }, "Live");
  const message = h("span", { class: "small", role: "status" });
  const controls = h("div", { class: "step-controls" }, h("label", null, "Step ", input), pin, live, message);
  const reading = seriesOutput(kept, JSON.stringify(["series", rank, attempt, source]), "series-step");
  head.append(reading.element);
  const parent = head.parentNode;
  parent?.append(controls);
  /** @type {HTMLButtonElement[]} */
  const buttons = Array.from(table.querySelectorAll(".point-action"));
  const rows = apiPath("runs", route.run, "ranks", rank, "rows");
  const seriesPath = apiPath("runs", route.run, "ranks", rank, "series");

  /** @param {InspectionPoint} point @param {AbortSignal} signal */
  async function lookup(point, signal) {
    const selected = point.sample.step;
    const end = BigInt(selected) + 1n;
    const gradient = spec.kind === "grad_norm" || spec.kind === "clip_grad_norm";
    const columns = gradient ? "columns=grad_norm,clip_grad_norm&" : "";
    let answer;
    if (!gradient) {
      const query = seriesQuery(spec, { from: Number(selected), to: Number(end), points: 50 });
      answer = await read(queryPath(seriesPath, query, "all"), { signal, inspection: true });
      if (signal.aborted) return null;
    }
    /** @type {RowsPage} */
    const page = await read(queryPath(rows, columns + "page_size=1&from_step=" + selected + "&to_step=" + end), { signal, inspection: true });
    if (point.occurrence === keyForFinding && (incident.kind === "grad_spike" || incident.kind === "update_spike") &&
        !await verifySpike(point, page, signal)) {
      if (!signal.aborted && ctx.current()) message.textContent = "Step " + selected + " unavailable for this finding.";
      return null;
    }
    return incidentReading(point, spec.kind, page, answer, Date.now());
  }

  /** @param {"pin" | "preview" | "move"} action @param {string} step */
  function choose(action, step) {
    if (kept.stale || !ctx.current()) return;
    message.textContent = "";
    const point = target(step, selectedHere(control.current()));
    if (action === "preview") return control.hover(point, lookup);
    return control.choose(action, point, lookup);
  }

  function commit() {
    const step = stepInput(input.value, extent);
    if (step != null) return choose("pin", step);
    message.textContent = "Enter a whole step from " + extent.first + " to " + extent.last + ".";
  }

  /** @param {KeyboardEvent} event */
  function key(event) {
    const { key } = event;
    if (!["ArrowLeft", "ArrowRight", "Enter", "Escape"].includes(key) || event.altKey || event.ctrlKey || event.metaKey) return;
    event.preventDefault();
    if (key === "Escape") return control.choose("escape");
    const point = selectedHere(control.current()) ?? scope;
    if (key === "Enter") return choose("pin", point.sample.step);
    const direction = key === "ArrowLeft" ? -1 : 1;
    const next = adjacentUpdate(updates, target(point.sample.step), direction);
    const step = Number(point.sample.step) + direction;
    if (step < extent.first || step > extent.last) return;
    if (next && Number(next.sample.step) === step) return choose("move", next.sample.step);
    return control.seek(async (signal) => {
      const found = await adjacentTraining(point, direction, extent, signal);
      return found == null ? null : target(found, point);
    }, lookup);
  }

  for (const closer of [true, false]) {
    const button = h("button", { type: "button", class: "step-zoom", disabled: closer ? range.first === range.last : !kept.zoom },
      closer ? "Zoom in" : "Zoom out");
    controls.append(on(button, "click", () => {
      const point = selectedHere(control.current());
      return zoom(inspectionZoom(extent, range, Number(point?.sample.step ?? incident.step), closer));
    }));
  }
  on(pin, "click", commit);
  const latest = rankData?.last_step;
  /** @param {"live" | "follow"} action */
  const resume = (action) => {
    if (kept.stale || !Number.isSafeInteger(latest) || attempt !== rankData?.attempt) return;
    return control.choose(action, { ...target(String(latest)), latest: true }, lookup);
  };
  live.disabled = control.canFollow === false || !Number.isSafeInteger(latest) || attempt !== rankData?.attempt;
  on(live, "click", () => resume("live"));
  on(input, "keydown", (event) => {
    if (event.key === "Enter") return commit();
    if (event.key === "Escape") control.choose("escape");
  });
  holder.classList.add("inspect-series");
  holder.setAttribute("id", "inspect-series");
  holder.setAttribute("aria-describedby", "series-step");
  holder.setAttribute("aria-keyshortcuts", "ArrowLeft ArrowRight Enter Escape");
  holder.setAttribute("tabindex", "0");
  on(holder, "keydown", key);
  /** @type {Map<string, HTMLButtonElement>} */
  const byStep = new Map();
  let /** @type {HTMLButtonElement | null | undefined} */ marked, tab = buttons[0];
  /** @param {HTMLButtonElement} button */
  function stopAt(button) {
    tab.setAttribute("tabindex", "-1");
    tab = button;
    tab.setAttribute("tabindex", "0");
  }
  for (const [index, button] of buttons.entries()) {
    const step = button.getAttribute("data-step");
    if (step == null) continue;
    byStep.set(step, button);
    button.setAttribute("tabindex", index === 0 ? "0" : "-1");
    on(button, "focus", () => stopAt(button));
    on(button, "click", () => choose("pin", step));
    on(button, "pointerenter", () => choose("preview", step));
    on(button, "keydown", (event) => {
      if (event.key === "Escape") return control.choose("escape");
      const next = { ArrowUp: index - 1, ArrowDown: index + 1, Home: 0, End: buttons.length - 1 }[event.key];
      if (next == null || !buttons[next]) return;
      event.preventDefault();
      stopAt(buttons[next]);
      tab.focus();
    });
  }

  /** @type {PlotBinding} */
  const binding = { choose, watch: (draw) => control.watch((state) => draw(selectedHere(state), !state.preview && !!state.pin)) };
  const unlink = linkPlot(kept.plot, range, binding);
  const unlinkHeat = kept.heat && linkHeat(kept.heat, binding, range, key);
  const release = control.peer && parent && comparison(parent, control.peer, scope, range, binding, key, ctx, kept);
  /** @type {AbortController | undefined} */
  let linked;
  const stop = control.watch(async (state) => {
    linked?.abort();
    let point = selectedHere(state);
    if (document.activeElement !== input) input.value = point?.sample.step ?? scope.sample.step;
    reading.output.setAttribute("aria-live", document.activeElement === holder || state.pin ? "polite" : "off");
    reading.show(seriesReadout(point, [], false, source));
    live.setAttribute("aria-pressed", String(Boolean(state.following)));
    marked?.removeAttribute("aria-current");
    if (!point || point.stale || point.pending || point.at == null) return;
    const step = point.sample.step;
    if (point.series !== source) {
      linked = new AbortController();
      const signal = ctx.signal ? AbortSignal.any([linked.signal, ctx.signal]) : linked.signal;
      const bound = { ...target(step), sample: { step, attempt: point.sample.attempt } };
      const result = await lookup(bound, signal).catch(() => null);
      if (signal.aborted || !ctx.current()) return;
      point = result ?? { ...target(step), stale: true };
      reading.show(seriesReadout(point, [], false, source));
    }
    marked = point.status === "available" ? byStep.get(step) : null;
    if (!marked) return;
    const row = marked.parentNode?.parentNode;
    if (row) row.children[1].textContent = seriesValue(point.reading);
    marked.setAttribute("aria-current", "true");
    if (state.pin && !state.preview && !table.contains(document.activeElement)) stopAt(marked);
  });
  if (control.current().following && selectedHere(control.current())) resume("follow");
  return () => {
    linked?.abort();
    control.cancel();
    stop();
    unlink();
    unlinkHeat?.();
    release?.();
    controls.remove();
    reading.save();
    reading.element.remove();
    holder.removeEventListener("keydown", key);
    holder.removeAttribute("tabindex");
    holder.removeAttribute("aria-describedby");
    holder.removeAttribute("aria-keyshortcuts");
  };
}

/**
 * @param {ParentNode} parent
 * @param {Peer} peer
 * @param {InspectionPoint} scope
 * @param {StepRange} range
 * @param {PlotBinding} binding
 * @param {KeyHandler} key
 * @param {Context} ctx
 * @param {IncidentMount} kept
 */
function comparison(parent, peer, scope, range, binding, key, ctx, kept) {
  const section = h("section", { class: "comparison" });
  const reading = seriesOutput(kept, JSON.stringify(["peer", peer.rank, peer.attempt, peer.id, peer.generation, peer.launch, peer.group]));
  const holder = h("div", { class: "chart", id: "inspect-comparison", tabindex: "0" });
  const caption = h("p", { class: "chart-note" });
  const owner = ctx.signal;
  const reader = metricReader(scope.run, (path, options) => read(path, {
    ...options, signal: owner ? AbortSignal.any([owner, options.signal]) : options.signal,
  }));
  const current = () => active && !owner?.aborted && ctx.current();
  /** @type {PlotBinding["watch"]} */
  function watch(draw) {
    return binding.watch((point, pinned) => draw(point && compatiblePeer(peer, point) ? point : null, pinned));
  }
  section.append(h("p", { role: "status" }, "Reading comparison…"));
  parent.append(section);
  let active = true,
      /** @type {ReturnType<typeof drawChart> | undefined} */ plot,
      /** @type {(() => void) | undefined} */ stop,
      /** @type {(() => void) | undefined} */ unlink;
  const theme = () => plot?.redraw();
  const release = () => {
    if (!active) return;
    active = false;
    owner?.removeEventListener("abort", release);
    reader.cancel();
    unlink?.();
    stop?.();
    plot?.stopObserving();
    plot?.destroy();
    window.removeEventListener("tensorquill-theme", theme);
    reading.save();
    section.remove();
  };
  owner?.addEventListener("abort", release, { once: true });
  async function draw() {
    if (!compatiblePeer(peer, scope)) {
      section.replaceChildren(h("p", { class: "small soft" }, "Comparison unavailable for this rank and attempt."));
      return;
    }
    const query = sampleQuery(peer, peer.generation);
    if (peer.token) query.page_token = peer.token;
    const page = await reader.load(query);
    if (!current() || !page) return;
    if (!comparisonSeries(page) || page.descriptor.attempt !== peer.attempt) throw new Error();
    const descriptor = page.descriptor;
    const entry = metricEntry(descriptor);
    const points = comparisonPoints(page, range);
    const head = h("div", { class: "chart-head" }, h("h2", { class: "label" }, entry.heading), reading.element);
    section.replaceChildren(head, holder, caption);
    holder.setAttribute("aria-label", entry.heading);
    on(holder, "keydown", key);
    if (points.length) {
      plot = drawChart(holder, { points, range, scatter: true });
      unlink = linkPlot(plot, range, { ...binding, watch });
      window.addEventListener("tensorquill-theme", theme);
    } else holder.textContent = "No points from this page in the selected range.";
    const complete = page.complete && !peer.token && !page.next_page_token;
    caption.textContent = (complete ? "Recorded samples" : "Partial sample page") + " · " + entry.scope +
      ". Open Curves & Evals for the table.";
    const at = Date.now();
    /**
     * @param {InspectionPoint | null} point
     * @param {Measurement[]} rows
     * @param {boolean} whole
     * @param {number} readAt
     */
    function display(point, rows, whole, readAt) {
      reading.show(seriesReadout(point, rows, whole, peer.id));
      if (!point || point.stale) return;
      const selected = stepReading(rows, { step: point.sample.step }, whole);
      const time = timingNote(selected.item, descriptor, readAt);
      if (time) reading.output.append(h("small", null, time));
      return selected;
    }
    stop = watch(async (point) => {
      reader.cancel();
      const selected = display(point, page.items, complete, at);
      if (!point || selected?.status !== "unknown" || point.pending || !point.at) return;
      try {
        const sample = { step: point.sample.step, attempt: peer.attempt };
        const result = await reader.load(sampleQuery(peer, peer.generation, null, sample));
        if (!current() || !result) return;
        const answer = sampleSelection(result, sample, Date.now());
        if (!answer || result.descriptor.attempt !== peer.attempt || !["available", "no_sample"].includes(answer.status) ||
            answer.sample.seq != null || answer.sample.ordinal != null) throw new Error();
        display(point, answer.item ? [answer.item] : [], true, answer.at);
      } catch {
        if (current()) reading.show({ text: "Comparison unavailable" });
      }
    });
  }
  draw().catch(() => {
    if (current()) section.replaceChildren(h("p", { role: "status" },
      "Comparison unavailable. Select the current measurement in Curves & Evals."));
  });
  return release;
}

/**
 * @param {NonNullable<IncidentMount["heat"]>} heat
 * @param {PlotBinding} binding
 * @param {StepRange} range
 * @param {KeyHandler} key
 */
function linkHeat(heat, binding, range, key) {
  const { canvas, holder, top } = heat;
  const guide = h("div", { class: "step-guide", "aria-hidden": "true", hidden: true });
  canvas.setAttribute("tabindex", "0");
  canvas.setAttribute("id", "inspect-router");
  /** @type {number | null} */
  let center;
  function position() {
    const geometry = heat.geometry();
    const step = center;
    const hidden = !geometry || step == null;
    guide.hidden = hidden;
    if (hidden) return;
    if (!holder.contains(guide)) holder.append(guide);
    guide.style.top = top + "px";
    guide.style.height = geometry.height + "px";
    guide.style.left = geometry.x(step) + "px";
  }
  /** @param {MouseEvent} event */
  function act(event) {
    const step = heat.hit(event)?.step;
    if (step != null) binding.choose(event.type === "click" ? "pin" : "preview", step);
  }
  on(canvas, "keydown", key);
  on(canvas, "pointermove", act);
  on(canvas, "click", act);
  const observer = new ResizeObserver(position);
  observer.observe(canvas);
  const stop = binding.watch((point, pinned) => {
    center = point?.stale ? null : cursorCenter(point?.sample.step, range);
    guide.setAttribute("data-pinned", String(pinned));
    position();
  });
  return () => {
    stop();
    observer.disconnect();
    guide.remove();
    canvas.removeEventListener("keydown", key);
    canvas.removeEventListener("pointermove", act);
    canvas.removeEventListener("click", act);
  };
}
