import { h, on } from "../dom.js";
import { drawTrace, pointerStep } from "../grid.js";
import { zoomRange } from "../logic/grid.js";
import { stepInput } from "../logic/selection.js";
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

/** @param {Plot[]} plots @param {Inspect} inspect @param {Zoom} zoom */
export function parameterCharts(plots, inspect, zoom) {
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
    range = direction ? zoomRange(range, step, direction, extent) : extent;
    if (range === extent) delete zoom.range;
    else zoom.range = range;
    for (const chart of charts) chart.paint();
  }
  const bar = h("div", { class: "grid-bar parameter-zoom" }, h("span", { class: "soft small" }, main.address),
    h("label", null, "Step ", field),
    button("commit", "Pin", commit), button("closer", "Zoom in", () => resize(1)),
    button("wider", "Zoom out", () => resize(-1)), button("reset", "Reset zoom", () => resize(0)), message);
  const charts = plots.map((plot, index) => {
    const output = h("span", { class: "grid-value", id: "parameter-value-" + index });
    const area = h("div", { id: "parameter-chart-" + index, class: "grid-plot", tabindex: 0, role: "group",
      "aria-describedby": "parameter-value-" + index, "aria-label": plot.address + " · " + plot.label + " · arrows to inspect, Enter to pin" });
    const panel = h("section", { class: "grid-panel" }, h("div", { class: "grid-bar" }, h("h4", null, plot.label), output), area);
    /** @type {ReturnType<typeof drawTrace>|undefined} */
    let guide;
    /** @param {Selection} selection */
    function draw(selection) {
      const { step, amount, label } = parameterCursor(plot, selection);
      guide?.(step, Boolean(selection.pin && !selection.preview), amount);
      output.textContent = label;
    }
    function paint() {
      if (closed || area.clientWidth <= 100) return;
      guide = drawTrace(area, { key: "update", marks: plot.marks, range, spans: [], population: null, experts: undefined }, area.clientWidth);
      draw(inspect.current());
    }
    const observer = new ResizeObserver(paint);
    observer.observe(area);
    on(area, "pointermove", /** @param {PointerEvent} event */ (event) => {
      const step = pointerStep(area, event, range);
      if (!closed && step != null) inspect.hover(parameterTarget(plot, step));
    });
    on(area, "click", /** @param {MouseEvent} event */ (event) => {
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
  return {
    element: h("div", null, bar, h("div", { class: "grid-list" }, charts.map((chart) => chart.panel))),
    /** @param {Selection} selection */
    draw(selection) {
      const { step } = parameterCursor(main, selection);
      if (document.activeElement !== field) field.value = step ?? "";
      if (step != null && (Number(step) < range.first || Number(step) > range.last)) resize(0);
      for (const chart of charts) chart.draw(selection);
    },
    close() {
      closed = true;
      for (const chart of charts) chart.observer.disconnect();
    },
  };
}
