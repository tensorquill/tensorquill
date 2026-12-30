import { h, on } from "../dom.js";
import { drawTrace, pointerStep } from "../grid.js";
import { zoomRange } from "../logic/grid.js";
import { trainingDomain, trainingMarks, trainingReading } from "../logic/training-plots.js";

/**
 * @typedef {import("../../../types/training.js").TrainingTrace} Trace
 * @typedef {Pick<import("../../../types/selection.js").Inspection,"watch"|"current"|"hover"|"choose">} Inspection
 * @typedef {import("../../../types/training.js").TrainingPoint} Point
 * @typedef {{ first?:string, zoom?:import("../../../types/selection.js").StepRange }} PlotView
 * @typedef {(node:HTMLElement,key:string)=>void} Bind
 */

/** @param {Trace[]} traces @param {Inspection} inspect @param {Point[]} boundaries @param {PlotView} [view] @param {Bind} [bind] @param {boolean} [showLatest] */
export function trainingPlots(traces, inspect, boundaries, view = {}, bind = () => {}, showLatest = false) {
  const element = h("div", { class: "training-plots" });
  const list = h("div", { class: "grid-list" });
  const controls = h("div", { class: "grid-bar" });
  const note = h("span", { class: "grid-status", role: "status" });
  const observer = new ResizeObserver(() => redraw());
  /** @type {(() => void)[]} */
  const stops = [];
  /** @type {(() => void)[]} */
  const paints = [];
  /** @type {void | (() => void)} */
  let release;
  function close() {
    release?.();
    observer.disconnect();
    for (const stop of stops.splice(0)) stop();
    paints.length = 0;
  }
  function redraw() {
    for (const paint of paints) paint();
  }

  const domain = trainingDomain(traces, boundaries);
  const extent = domain.extent;
  if (!extent) {
    element.append(h("p", null, "See exact tables for steps outside chart precision."));
    return { element, close };
  }
  const full = extent;
  let range = view.zoom && view.zoom.first >= extent.first && view.zoom.last <= extent.last ? view.zoom : extent;
  /** @param {string} label @param {() => void} action */
  function button(label, action) {
    const control = on(h("button", { type: "button" }, label), "click", action);
    bind(control, label);
    return control;
  }
  /** @param {number} direction */
  function zoom(direction) {
    const step = domain.selected(inspect.current())?.sample.step;
    view.zoom = direction ? zoomRange(range, step, direction, full) : undefined;
    range = view.zoom ?? full;
    redraw();
  }
  controls.append(note, button("Zoom in", () => zoom(1)), button("Zoom out", () => zoom(-1)), button("Reset zoom", () => zoom(0)));
  element.append(controls, list);

  /** @param {KeyboardEvent} event */
  function keys(event) {
    const selected = domain.selected(inspect.current());
    if (event.key === "Escape") inspect.choose("escape");
    else if (event.key === "Enter") {
      if (selected && !selected.stale && !selected.pending) inspect.choose("pin", selected);
    } else if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
      const target = domain.move(range, selected?.sample.step, event.key === "ArrowRight");
      if (target) inspect.choose("move", target);
    } else return;
    event.preventDefault();
    event.stopPropagation();
  }

  /** @param {Trace} trace */
  function plot(trace) {
    if (trace.items.length > 1024) {
      return h("section", { class: "grid-panel" }, h("h4", null, trace.label),
        h("p", null, "More than 1,024 points. See the exact table for this history."));
    }
    const plot = h("div", { class: "grid-plot", role: "group", tabindex: 0,
      "aria-label": trace.label + ". Use arrows to inspect, Enter to pin and Escape to release." });
    bind(plot, trace.key);
    const value = h("span", { class: "grid-value", "aria-live": "polite" });
    const marks = trainingMarks(trace);
    /** @type {Trace["items"][number] | undefined} */
    let shown;
    const readings = new Map(trace.items.map((item) => [item.step, item]));
    /** @type {import("../../../types/chart.js").TraceGuide | undefined} */
    let guide;
    function paint() {
      if (plot.clientWidth < 100) return;
      const visible = shown ? [...marks.filter((mark) => mark.step !== shown?.step), ...trainingMarks({ ...trace, items: [shown] })] : marks;
      guide = drawTrace(plot, { key: trace.metric, marks: visible, range, spans: [], experts: undefined, population: undefined }, plot.clientWidth, true);
    }
    function readout() {
      const state = inspect.current();
      const point = domain.selected(state);
      const step = point?.sample.step;
      const reading = trainingReading(point, trace);
      if (shown !== reading.alternate) {
        shown = reading.alternate;
        paint();
      }
      const last = showLatest && !point ? trace.items.findLast(item => Number(item.step) <= range.last && Number(item.step) >= range.first) : null;
      const prefix = state.pin || state.preview ? "Last visible · Step " : "Step ";
      value.textContent = last ? prefix + last.step + " · " + last.text : reading.label;
      guide?.(step ?? null, !!point && point === state.pin, reading.amount);
    }
    stops.push(inspect.watch(readout));
    paints.push(() => {
      paint();
      readout();
    });
    observer.observe(plot);
    /** @param {MouseEvent} event */
    function locate(event) {
      const step = pointerStep(plot, event, range);
      if (step == null) return;
      return shown?.step === step ? shown.target : readings.get(step)?.target ?? domain.at(step);
    }
    on(plot, "keydown", keys);
    on(plot, "pointermove", (/** @type {PointerEvent} */ event) => {
      const target = locate(event);
      if (target) release = inspect.hover(target);
      else {
        release?.();
        if (inspect.current().preview && !inspect.current().following) inspect.choose("escape");
      }
    });
    plotClick(plot, event => {
      const target = locate(event);
      release?.();
      if (target) inspect.choose("pin", target);
    });
    const token = trace.key === "token-share" || trace.key === "token-supervised";
    return h("section", { class: "grid-panel", "data-trace": token ? trace.key : null }, h("div", { class: "training-label" },
      h("h4", null, trace.label), value), plot);
  }

  /** @param {number} start */
  function show(start) {
    close();
    note.textContent = "Rank " + traces[0].rank + " · Attempt " + traces[0].attempt +
      (traces.length > 8 ? " · Traces " + (start + 1) + "–" + Math.min(traces.length, start + 8) + " of " + traces.length : "");
    list.replaceChildren(...traces.slice(start, start + 8).map(plot));
    redraw();
  }
  const start = view.first == null ? 0 : traces.findIndex((trace) => trace.key === view.first);
  if (traces.length > 8 || start !== 0) {
    const select = h("select", { "aria-label": "First trace" },
      traces.map((trace, index) => h("option", { value: index }, trace.label)));
    bind(select, "First trace");
    select.selectedIndex = start;
    controls.append(on(select, "change", () => {
      view.first = traces[select.selectedIndex].key;
      show(select.selectedIndex);
    }));
  }
  if (start < 0) note.textContent = "Selected trace unavailable. Choose another trace.";
  else show(start);
  return { element, close };
}

/** @param {HTMLElement} root */
export function tableWidths(root) {
  const observer = new ResizeObserver((entries) => {
    for (const { target } of entries) target.classList.toggle("training-wide", target.scrollWidth > target.clientWidth);
  });
  for (const scroll of root.querySelectorAll(".local-scroll")) observer.observe(scroll);
  return () => observer.disconnect();
}

/** Preserve subpixel precision when click rounds a pointer release.
 * @param {HTMLElement} plot @param {(event: MouseEvent) => void} click */
export function plotClick(plot, click) {
  /** @type {MouseEvent | null} */
  let released = null;
  on(plot, "pointerdown", () => { released = null; });
  on(plot, "pointerup", event => { released = event; });
  on(plot, "click", event => {
    const location = released && event.detail && Math.floor(released.clientX) === event.clientX ? released : event;
    released = null;
    click(location);
  });
}
