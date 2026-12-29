import { adjacentTraining } from "../selection.js";
import { drawChart, linkPlot } from "../chart.js";
import { metricReader } from "../catalog-data.js";
import { cursorCenter, timingNote, stepReading, comparisonPoints, comparisonSeries, compatiblePeer, metricEntry, sampleQuery, sampleSelection } from "../logic.js";
import { apiPath, read } from "../api.js";
import { h, on } from "../dom.js";
import { incidentReading } from "../logic/selection.js";
import { formatNumber, inspectionZoom, adjacentUpdate, inspectedHere, ownAttempt, seriesQuery, seriesReadout, stepInput } from "../logic.js";

export function inspectSeries({ route, data, incident, rank, spec, kept, ctx }, range, series, holder, head, table, zoom) {
  const control = ctx.inspect;
  const extent = { first: data.first, last: data.last };
  const rankData = data.ranks.find((row) => row.rank === rank);
  const attempt = ownAttempt(incident) ?? rankData?.attempt;
  const source = JSON.stringify([spec.kind, spec.name]);
  const target = (step) => ({ run: route.run, rank, launch: incident.launch, group: Array.isArray(incident.group) ? JSON.stringify(incident.group) : undefined,
    occurrence: String(incident.step) === step ? route.key : undefined, series: source, sample: { step, attempt: attempt == null ? null : String(attempt) } });
  const updates = series.points.map(([step]) => target(String(step)));
  const scope = target(String(incident.step));
  const input = h("input", { class: "inspect-step", id: "inspect-step", type: "text", inputmode: "numeric", autocomplete: "off" });
  const pin = h("button", { class: "pin-step", id: "pin-step", type: "button" }, "Pin");
  const live = h("button", { type: "button", id: "inspect-live" }, "Live");
  const message = h("span", { class: "small", role: "status" });
  const controls = h("div", { class: "step-controls" }, h("label", null, "Step ", input), pin, live, message);
  const output = h("span", { class: "step-value", id: "series-step" });
  head.append(output);
  head.parentNode.append(controls);
  const buttons = Array.from(table.querySelectorAll(".point-action"));
  const prefix = apiPath("runs", route.run, "ranks", rank);

  async function lookup(point, signal) {
    const selected = point.sample.step;
    const end = BigInt(selected) + 1n;
    const gradient = spec.kind === "grad_norm" || spec.kind === "clip_grad_norm";
    const columns = gradient ? "columns=grad_norm,clip_grad_norm&" : "";
    let answer;
    if (!gradient) {
      const query = seriesQuery(spec, { from: Number(selected), to: Number(end), points: 50 });
      answer = await read(prefix + "/series?" + query + "&attempts=all", { signal });
      if (signal.aborted) return null;
    }
    const page = await read(prefix + "/rows?" + columns + "page_size=1&from_step=" + selected + "&to_step=" + end, { signal });
    return incidentReading(point, spec.kind, page, answer, Date.now());
  }

  function choose(action, step) {
    if (kept.stale || !ctx.current()) return;
    message.textContent = "";
    const point = target(step);
    if (action === "preview") return control.hover(point, lookup);
    return control.choose(action, point, lookup);
  }

  function commit() {
    const step = stepInput(input.value, extent);
    if (step != null) return choose("pin", step);
    message.textContent = "Enter a whole step from " + extent.first + " to " + extent.last + ".";
  }

  function key(event) {
    const { key } = event;
    if (!["ArrowLeft", "ArrowRight", "Enter", "Escape"].includes(key) || event.altKey || event.ctrlKey || event.metaKey) return;
    event.preventDefault();
    if (key === "Escape") return control.choose("escape");
    const point = inspectedHere(control.current(), scope) ?? scope;
    if (key === "Enter") return choose("pin", point.sample.step);
    const direction = key === "ArrowLeft" ? -1 : 1;
    const next = adjacentUpdate(updates, target(point.sample.step), direction);
    const step = Number(point.sample.step) + direction;
    if (step < extent.first || step > extent.last) return;
    if (Number(next?.sample.step) === step) return choose("move", next.sample.step);
    return control.seek(async (signal) => {
      const found = await adjacentTraining(point, direction, extent, signal);
      return found == null ? null : target(found);
    }, lookup);
  }

  for (const closer of [true, false]) {
    const button = h("button", { type: "button", class: "step-zoom", disabled: closer ? range.first === range.last : !kept.zoom },
      closer ? "Zoom in" : "Zoom out");
    controls.append(on(button, "click", () => {
      const point = inspectedHere(control.current(), scope);
      return zoom(inspectionZoom(extent, range, Number(point?.sample.step ?? incident.step), closer));
    }));
  }
  on(pin, "click", commit);
  const latest = rankData?.last_step;
  const resume = (action) => {
    if (kept.stale || !Number.isSafeInteger(latest) || attempt !== rankData?.attempt) return;
    return control.choose(action, { ...target(String(latest)), latest: true }, lookup);
  };
  live.disabled = !Number.isSafeInteger(latest) || attempt !== rankData?.attempt;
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
  const byStep = new Map();
  let marked, tab = buttons[0];
  function stopAt(button) {
    tab.setAttribute("tabindex", "-1");
    tab = button;
    tab.setAttribute("tabindex", "0");
  }
  for (const [index, button] of buttons.entries()) {
    const step = button.getAttribute("data-step");
    byStep.set(step, button);
    button.setAttribute("tabindex", index === 0 ? "0" : "-1");
    on(button, "focus", () => stopAt(button));
    on(button, "click", () => choose("pin", step));
    on(button, "pointerenter", () => choose("preview", step));
    on(button, "keydown", (event) => {
      if (event.key === "Escape") return control.choose("escape");
      const next = { ArrowUp: index - 1, ArrowDown: index + 1, Home: 0, End: buttons.length - 1 }[event.key];
      if (!buttons[next]) return;
      event.preventDefault();
      stopAt(buttons[next]);
      tab.focus();
    });
  }

  const binding = { choose, watch: (draw) => control.watch((state) => draw(inspectedHere(state, scope), !state.preview && !!state.pin)) };
  const unlink = linkPlot(kept.plot, range, binding);
  const unlinkHeat = kept.heat && linkHeat(kept.heat, binding, range, key);
  const release = control.peer && comparison(head.parentNode, control.peer, scope, range, binding, key, ctx);
  let linked;
  const stop = control.watch(async (state) => {
    linked?.abort();
    let point = inspectedHere(state, scope);
    const step = point?.sample.step;
    if (document.activeElement !== input) input.value = step ?? scope.sample.step;
    output.setAttribute("aria-live", document.activeElement === holder || state.pin ? "polite" : "off");
    output.textContent = seriesReadout(point, [], false, source);
    live.setAttribute("aria-pressed", String(Boolean(state.following)));
    marked?.removeAttribute("aria-current");
    if (!point || point.stale || point.pending || point.at == null) return;
    if (point.series !== source) {
      linked = new AbortController();
      const { signal } = linked;
      const result = await lookup(target(step), signal).catch(() => null);
      if (signal.aborted || !ctx.current()) return;
      point = result ?? { ...target(step), stale: true };
      output.textContent = seriesReadout(point, [], false, source);
    }
    marked = point.status === "available" ? byStep.get(step) : null;
    if (!marked) return;
    marked.parentNode.parentNode.children[1].textContent = formatNumber(point.reading);
    marked.setAttribute("aria-current", "true");
    if (state.pin && !state.preview && !table.contains(document.activeElement)) stopAt(marked);
  });
  if (control.current().following && inspectedHere(control.current(), scope)) resume("follow");
  return () => {
    linked?.abort();
    control.cancel();
    stop();
    unlink();
    unlinkHeat?.();
    release?.();
    controls.remove();
    output.remove();
    holder.removeEventListener("keydown", key);
    holder.removeAttribute("tabindex");
    holder.removeAttribute("aria-describedby");
    holder.removeAttribute("aria-keyshortcuts");
  };
}

function comparison(parent, peer, scope, range, binding, key, ctx) {
  const section = h("section", { class: "comparison" });
  const output = h("span", { class: "step-value" });
  const holder = h("div", { class: "chart", id: "inspect-comparison", tabindex: "0" });
  const caption = h("p", { class: "chart-note" });
  const reader = metricReader(scope.run);
  section.append(h("p", { role: "status" }, "Reading comparison…"));
  parent.append(section);
  let active = true, plot, stop, unlink;
  const theme = () => plot?.redraw();
  const release = () => {
    active = false;
    reader.cancel();
    unlink?.();
    stop?.();
    plot?.stopObserving();
    plot?.destroy();
    window.removeEventListener("tensorquill-theme", theme);
    section.remove();
  };
  async function draw() {
    if (!compatiblePeer(peer, scope)) {
      section.replaceChildren(h("p", { class: "small soft" }, "Comparison unavailable for this rank and attempt."));
      return;
    }
    const query = sampleQuery(peer, peer.generation);
    if (peer.token) query.page_token = peer.token;
    const page = await reader.load(query);
    if (!active || !ctx.current() || !page) return;
    if (!comparisonSeries(page) || page.descriptor.attempt !== peer.attempt) throw new Error();
    const entry = metricEntry(page.descriptor);
    const points = comparisonPoints(page, range);
    const head = h("div", { class: "chart-head" }, h("h2", { class: "label" }, entry.heading), output);
    section.replaceChildren(head, holder, caption);
    holder.setAttribute("aria-label", entry.heading);
    on(holder, "keydown", key);
    if (points.length) {
      plot = drawChart(holder, { points, range, scatter: true });
      unlink = linkPlot(plot, range, binding);
      window.addEventListener("tensorquill-theme", theme);
    } else holder.textContent = "No points from this page in the selected range.";
    const complete = page.complete && !peer.token && !page.next_page_token;
    caption.textContent = (complete ? "Recorded samples" : "Partial sample page") + " · " + entry.scope +
      ". Open Curves & Evals for the table.";
    const at = Date.now();
    function display(point, rows, whole, readAt) {
      output.textContent = seriesReadout(point, rows, whole, peer.id);
      if (!point || point.stale) return;
      const selected = stepReading(rows, { step: point.sample.step }, whole);
      const time = timingNote(selected.item, page.descriptor, readAt);
      if (time) output.append(h("small", null, time));
      return selected;
    }
    stop = binding.watch(async (point) => {
      reader.cancel();
      const selected = display(point, page.items, complete, at);
      if (selected?.status !== "unknown" || point.pending || !point.at) return;
      try {
        const sample = { step: point.sample.step, attempt: peer.attempt };
        const result = await reader.load(sampleQuery(peer, peer.generation, null, sample));
        if (!active || !ctx.current() || !result) return;
        const answer = sampleSelection(result, sample, Date.now());
        if (result.descriptor.attempt !== peer.attempt || !["available", "no_sample"].includes(answer.status) ||
            answer.sample.seq != null || answer.sample.ordinal != null) throw new Error();
        display(point, answer.item ? [answer.item] : [], true, answer.at);
      } catch {
        if (active && ctx.current()) output.textContent = "Comparison unavailable";
      }
    });
  }
  draw().catch(() => {
    if (active && ctx.current()) section.replaceChildren(h("p", { role: "status" },
      "Comparison unavailable. Select the current measurement in Curves & Evals."));
  });
  return release;
}

function linkHeat(heat, binding, range, key) {
  const { canvas, holder, top } = heat;
  const guide = h("div", { class: "step-guide", "aria-hidden": "true", hidden: true });
  canvas.setAttribute("tabindex", "0");
  canvas.setAttribute("id", "inspect-router");
  let center;
  function position() {
    const geometry = heat.geometry();
    guide.hidden = !geometry || center == null;
    if (guide.hidden) return;
    if (!holder.contains(guide)) holder.append(guide);
    guide.style.top = top + "px";
    guide.style.height = geometry.height + "px";
    guide.style.left = geometry.x(center) + "px";
  }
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
