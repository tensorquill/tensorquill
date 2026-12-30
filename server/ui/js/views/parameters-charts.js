import { h, on } from "../dom.js";
import { plotClick } from "./training-plots.js";
import { drawTrace, pointerStep } from "../grid.js";
import { formatNumber } from "../logic/words.js";
import { zoomRange } from "../logic/grid.js";
import { inspectedHere, stepInput } from "../logic/selection.js";
import { parameterCursor, parameterTarget } from "../logic/parameter-plots.js";

/**
 * @typedef {import("../logic/parameter-plots.js").Plot} Plot
 * @typedef {import("../../../types/parameters.js").ParameterPoint} Point
 * @typedef {import("../../../types/parameters.js").ParameterSelection} Selection
 * @typedef {{current:()=>Selection,hover:(point:Point)=>void,choose:(action:"pin"|"move",point:Point)=>void}} Inspect
 * @typedef {{range?:Plot["range"],key?:string}} Zoom
 */

/** @param {string} id @param {string} label @param {()=>void} act @returns {HTMLButtonElement} */
export function button(id, label, act) {
  return on(h("button", { type: "button", id: "parameter-" + id }, label), "click", act);
}

/** @param {HTMLElement} heading @param {HTMLElement} area @param {string} id */
export function modelTrace(heading, area, id) {
  const output = h("span", { class: "grid-value", id });
  const raw = h("div", { class: "model-exact" });
  const exact = h("details", { id: id + "-details" }, h("summary", { id: id + "-toggle" }, "Exact value"), raw);
  area.setAttribute("aria-describedby", id);
  const panel = h("section", { class: "grid-panel" }, h("div", { class: "grid-bar" }, heading, output), area, exact);
  return {
    panel, exact,
    /** @param {ReturnType<typeof parameterCursor>} cursor */
    display({ step, amount, label }) {
      output.textContent = amount == null ? label : "Step " + step + " · " + formatNumber(amount);
      raw.textContent = label || "Point at the plot or use the arrow keys to inspect a step.";
    },
  };
}

/** @import { Inspection, InspectionPoint, StepRange } from "../../../types/selection.js" */
/** @typedef {{scope:InspectionPoint, extent:StepRange, range:()=>StepRange, bar:HTMLElement,
 * active:()=>boolean, pin:(step:string)=>void, setRange:(next:StepRange)=>void}} Group */
/** @type {WeakMap<Inspection,ReturnType<typeof toolbar>>} */
const owners = new WeakMap();

/** @param {Inspection} owner */
export function modelControls(owner) {
  let controls = owners.get(owner);
  if (!controls) {
    controls = toolbar(owner);
    owners.set(owner, controls);
  }
  return controls;
}

/** @param {Inspection} owner */
function toolbar(owner) {
  /** @type {{parameters?:Group,probes?:Group}} */
  const groups = {};
  const step = h("input", { id: "model-step", type: "text", inputmode: "numeric", autocomplete: "off" });
  const source = h("select", { id: "model-source" }, h("option", {value:"parameters"}, "Parameter"), h("option", {value:"probes"}, "Probe"));
  const message = h("span", { role:"status", class:"small" });
  const element = h("div", { class:"model-linked grid-bar", role:"group", "aria-label":"Linked model charts" },
    h("strong", null, "Linked charts"),
    h("label", null, "Step ", step), h("label", null, "Pin from ", source),
    button("linked-pin","Pin", pin), message,
    button("linked-in","Zoom in", () => zoom(1)), button("linked-out","Zoom out", () => zoom(-1)),
    button("linked-reset","Reset zoom", () => zoom(0)));
  element.hidden = true;

  /** @param {StepRange} a @param {StepRange} b */
  const equal = (a,b) => a.first === b.first && a.last === b.last;
  function pair() {
    const { parameters:a, probes:b } = groups;
    if (!element.isConnected || !a?.active() || !b?.active() || !a.scope.generation ||
        a.scope.generation !== b.scope.generation || a.scope.rank !== b.scope.rank ||
        !inspectedHere({pin:a.scope}, b.scope) || !equal(a.extent,b.extent) || !equal(a.range(),b.range())) return;
    const point = inspectedHere(owner.current(), a.scope);
    return { a, b, at:point && !point.pending && !point.stale ? point.sample.step : null };
  }
  /** @type {HTMLElement|undefined} */
  let focus;
  function sync() {
    const shared = pair();
    const active = document.activeElement;
    if (!shared && !element.hidden && active && element.contains(active)) focus = /** @type {HTMLElement} */ (active);
    element.hidden = !shared;
    if (groups.parameters) groups.parameters.bar.hidden = !!shared;
    if (groups.probes) groups.probes.bar.hidden = !!shared;
    if (shared && focus) {
      if (document.activeElement === document.body) focus.focus({ preventScroll: true });
      focus = undefined;
    }
    if (shared && document.activeElement !== step) step.value = shared.at ?? "";
    if (!shared) message.textContent = "";
  }
  function pin() {
    const shared = pair();
    if (!shared) return;
    const { a,b } = shared;
    const target = stepInput(step.value, a.extent);
    message.textContent = target == null ? "Enter a step from " + a.extent.first + " to " + a.extent.last + "." : "";
    if (target != null) (source.value === "probes" ? b : a).pin(target);
  }
  /** @param {number} direction */
  function zoom(direction) {
    const shared = pair();
    if (!shared) return;
    const { a,b,at } = shared;
    const range = direction ? zoomRange(a.range(),at,direction,a.extent) : a.extent;
    a.setRange(range);
    b.setRange(range);
  }
  on(step, "keydown", event => {
    if (event.key === "Enter") { event.preventDefault(); pin(); }
  });
  on(element, "keydown", event => {
    if (event.key === "Escape" && event.target !== source) owner.choose("escape");
  });
  return { element, sync,
    /** @param {keyof typeof groups} side @param {Group} group */
    bind(side, group) {
      groups[side] = group;
      sync();
      return () => {
        if (groups[side] === group) delete groups[side];
        sync();
      };
    },
  };
}

/** @param {Plot[]} plots @param {Inspect} inspect @param {Zoom} zoom
 * @param {ReturnType<typeof modelControls>} [tools] @param {()=>boolean} [active] */
export function parameterCharts(plots, inspect, zoom, tools, active = () => true) {
  const main = plots[0];
  const extent = main.range;
  const key = main.key;
  if (zoom.key !== key || !zoom.range || zoom.range.first < extent.first || zoom.range.last > extent.last) {
    zoom.key = key;
    delete zoom.range;
  }
  let range = zoom.range ?? extent;
  let closed = false;
  const field = h("input", { type: "text", id: "parameter-step", inputmode: "numeric", autocomplete: "off" });
  const message = h("span", { role: "status", class: "small" });
  function commit() {
    const step = stepInput(field.value, extent);
    message.textContent = step == null ? "Enter a step from " + extent.first + " to " + extent.last + "." : "";
    if (step != null && !closed) inspect.choose("pin", parameterTarget(main, step));
  }
  on(field, "keydown", /** @param {KeyboardEvent} event */ (event) => {
    if (event.key !== "Enter") return;
    event.preventDefault();
    commit();
  });
  /** @param {number} direction */
  function resize(direction) {
    const { step } = parameterCursor(main, inspect.current());
    setRange(direction ? zoomRange(range, step, direction, extent) : extent);
    tools?.sync();
  }
  /** @param {StepRange} next */
  function setRange(next) {
    range = next;
    if (range === extent) delete zoom.range;
    else zoom.range = range;
    for (const chart of charts) chart.paint();
  }
  const actions = h("div", { class: "grid-bar parameter-actions" },
    h("label", null, "Step ", field),
    button("commit", "Pin", commit), button("closer", "Zoom in", () => resize(1)),
    button("wider", "Zoom out", () => resize(-1)), button("reset", "Reset zoom", () => resize(0)), message);
  const bar = h("div", { class: "grid-bar parameter-zoom" }, h("span", { class: "soft small" }, main.address), actions);
  const charts = plots.map((plot, index) => {
    const area = h("div", { id: "parameter-chart-" + index, class: "grid-plot", tabindex: 0, role: "group",
      "aria-label": plot.address + " · " + plot.label + " · arrows to inspect, Enter to pin" });
    const { panel, display } = modelTrace(h("h3", null, plot.label), area, "parameter-value-" + index);
    /** @type {ReturnType<typeof drawTrace>|undefined} */
    let guide;
    /** @param {Selection} selection */
    function draw(selection) {
      const cursor = parameterCursor(plot, selection);
      guide?.(cursor.step, Boolean(selection.pin && !selection.preview), cursor.amount);
      display(cursor);
    }
    function paint() {
      if (closed || area.clientWidth <= 100) return;
      guide = drawTrace(area, { key: "update", marks: plot.marks, range, spans: [], population: null, experts: undefined }, area.clientWidth, true);
      draw(inspect.current());
    }
    const observer = new ResizeObserver(paint);
    observer.observe(area);
    on(area, "pointermove", /** @param {PointerEvent} event */ (event) => {
      const step = pointerStep(area, event, range);
      if (!closed && step != null) inspect.hover(parameterTarget(plot, step));
    });
    plotClick(area, (event) => {
      const step = pointerStep(area, event, range);
      if (!closed && step != null) inspect.choose("pin", parameterTarget(plot, step));
    });
    on(area, "keydown", /** @param {KeyboardEvent} event */ (event) => {
      if (closed) return;
      const { step } = parameterCursor(plot, inspect.current());
      if (event.key === "Enter" && step != null) inspect.choose("pin", parameterTarget(plot, step));
      else if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
        const next = event.key === "ArrowLeft"
          ? plot.marks.findLast((mark) => step == null || Number(mark.step) < Number(step))
          : plot.marks.find((mark) => step == null || Number(mark.step) > Number(step));
        if (next) inspect.choose("move", next.target);
      } else return;
      event.preventDefault();
    });
    return { panel, draw, paint, observer };
  });
  const release = tools?.bind("parameters", { scope:main.scope, extent, bar:actions, active,
    pin:step => inspect.choose("pin", parameterTarget(main,step)), range:() => range, setRange });
  return {
    element: h("div", null, bar, h("div", { class: "grid-list" }, charts.map((chart) => chart.panel))),
    /** @param {Selection} selection */
    draw(selection) {
      const { step } = parameterCursor(main, selection);
      tools?.sync();
      if (document.activeElement !== field) field.value = step ?? "";
      if (step != null && (Number(step) < range.first || Number(step) > range.last)) resize(0);
      for (const chart of charts) chart.draw(selection);
    },
    close() {
      closed = true;
      release?.();
      for (const chart of charts) chart.observer.disconnect();
    },
  };
}
