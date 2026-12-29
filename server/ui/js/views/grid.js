import { apiPath, read } from "../api.js";
import { h, on } from "../dom.js";
import { metricReader } from "../catalog-data.js";
import { drawTrace, pointerStep, rankPlot, drawLocal, drawExperts } from "../grid.js";
import { adjacentTraining } from "../selection.js";
import { chartQueue, visiblePanels } from "../grid-data.js";
import {
  catalogFailure, inspectedHere, stepInput, sampleRows, sampleSelection, sampleQuery,
  chartGroups, chartMatches, chartQuery, expertColumns, gridSource, gridSpans, panelNote,
  panelReading, panelValue, plotExtent, rankDots, traceMarks, zoomRange,
} from "../logic.js";
import { displacedBasis, matchesSample } from "../logic/selection.js";
import {
  compactNumber, selectedAmount, gridLabel, gridTraining, gridTrainingRow, gridTarget,
  expertScale, refusalSources, refusalCoverage, refusalResult,
} from "../logic/grid.js";

function button(id, cls, label, apply) {
  return on(h("button", { type: "button", class: cls, id }, label), "click", apply);
}

export function chartGrid(run, ctx) {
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
  const catalog = button("grid-catalog", "grid-catalog", "Find a measurement", () => document.getElementById("metric-search")?.focus());
  const controls = trainingControls(run, ctx);
  const element = h("section", { class: "chart-grid", "aria-label": "Charts" },
    h("div", { class: "grid-bar" }, h("h2", null, "Charts"), catalog, expand, collapse), controls.element, note, content);
  const request = chartQueue();
  const groups = [];
  const panels = new Map();
  let data, observer, active;
  function release() {
    observer?.disconnect();
    active?.close();
    panels.clear();
    groups.length = 0;
  }
  function visibility() {
    for (const panel of panels.values()) active.set(panel, panel.visible && !document.hidden);
  }
  document.addEventListener("visibilitychange", visibility);
  ctx.onTeardown(() => {
    document.removeEventListener?.("visibilitychange", visibility);
    release();
  });

  function accept(page, query) {
    const focused = element.contains(document.activeElement) ? document.activeElement.getAttribute("id") : ctx.place.focus?.id;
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
      });
    }
    note.textContent = [query.q || query.rank || query.attempt || query.page_token ? "Filtered measurements" : "",
      page.next_page_token && "More measurements in the catalog", !page.scan_complete && "Partial scan"].filter(Boolean).join(" · ");
    content.replaceChildren();
    for (const { title, slots } of chartGroups(page.items)) {
      const id = "grid-" + title;
      const list = h("div", { class: "grid-list", id });
      const control = button(id + "-button", "grid-toggle", title, () => toggle(list.hidden));
      control.setAttribute("aria-controls", id);
      function toggle(open) {
        if (open) state.open.add(title);
        else state.open.delete(title);
        control.setAttribute("aria-expanded", String(open));
        list.hidden = !open;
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
        const panel = createPanel(slot, state);
        panel.parent = list;
        if (focused?.startsWith(panel.id + "-")) panel.focus = focused;
        panel.mount = () => mount(panel, { run, ctx, request, latest: () => data, page, query });
        panels.set(panel.element, panel);
        on(panel.element, "focusout", (event) => {
          if (!panel.visible && !panel.element.contains(event.relatedTarget)) active.set(panel, false);
        });
        list.append(panel.element);
      }
      if (missing.length) list.append(h("ul", { class: "grid-needs" }, missing));
      content.append(h("section", null, h("h3", null, control), list));
      toggle(state.open.has(title));
    }
    expand.disabled = collapse.disabled = false;
  }
  function update(next) {
    data = next;
    controls.update(data);
    for (const panel of panels.values()) panel.refresh?.();
  }
  return { element, request, accept, update };
}

function trainingControls(run, ctx) {
  const { inspect } = ctx;
  const ranks = h("select", { id: "grid-rank", "aria-label": "Training rank" });
  const input = h("input", { class: "inspect-step", id: "grid-step", type: "text", inputmode: "numeric", autocomplete: "off" });
  const pin = button("grid-pin-step", "pin-step", "Pin", commit);
  const live = button("grid-live", "grid-live", "Live", () => resume("live"));
  const message = h("span", { class: "small", role: "status" });
  const element = h("div", { class: "step-controls" }, ranks, h("label", null, "Step ", input), pin, live, message);
  let scope, data, query, choices, resolving;
  function reflect({ pin, preview, following }) {
    live.setAttribute("aria-pressed", String(!!following));
    const selected = preview || pin;
    if (!scope || resolving || document.activeElement === input || selected?.pending || selected?.stale) return;
    if (!selected) input.value = "";
    else if (inspectedHere({ pin: selected }, scope.target(""))) input.value = selected.sample.step;
  }
  const watch = inspect.watch?.(reflect);
  if (watch) ctx.onTeardown(watch);
  async function lookup(point, signal) {
    const step = Number(point.sample.step);
    const historical = point.history === "historical";
    const path = apiPath("runs", run, "ranks", point.rank) + "/rows?page_size=" + (historical ? 256 : 1) +
      "&from_step=" + step + "&to_step=" + (step + 1) + (historical ? "&attempts=all" : "");
    let token;
    while (!signal.aborted) {
      const page = await read(path + (token ? "&page_token=" + encodeURIComponent(token) : ""), { signal });
      const result = gridTrainingRow(page, point, Date.now());
      if (result?.status !== "more") return result;
      if (token === result.token) return null;
      token = result.token;
    }
  }
  async function commit() {
    if (!scope) return;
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
    resolving = scope;
    message.textContent = "Checking step " + step + "…";
    signal.addEventListener("abort", () => {
      resolving = null;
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
  function resume(action) {
    if (scope?.latest == null) return;
    message.textContent = "";
    inspect.choose(action, { ...scope.target(String(scope.latest)), latest: true }, lookup);
  }
  function select() {
    scope = gridTraining(run, data, query, Number(ranks.value));
    if (resolving) {
      if (scope && (scope.rank !== resolving.rank || scope.attempt !== resolving.attempt)) inspect.cancel();
      else if (!scope || displacedBasis(resolving.basis, scope.basis)) inspect.choose("invalidate");
    }
    input.disabled = pin.disabled = !scope;
    live.disabled = scope?.latest == null;
  }
  on(ranks, "change", select);
  on(input, "keydown", (event) => {
    if (event.key === "Enter") commit();
    if (event.key === "Escape") inspect.choose("escape");
  });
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
    if (filter && (pin || preview)) reflect(inspect.current());
    if (!resolving && following && scope?.latest != null && preview?.rank === Number(ranks.value) &&
        preview.sample.attempt === scope.target("").sample.attempt && Number(preview.sample.step) < scope.latest) resume("follow");
  }
  return { element, update };
}

function createPanel(slot, state) {
  const id = "series-" + slot.key;
  const enlarge = button(id + "-size", "grid-enlarge", "", () => resize(!state.wide.has(slot.key)));
  const heading = h("h4", { id }, slot.name);
  const output = h("strong", { class: "grid-value", id: id + "-result" });
  const scope = h("div", { class: "grid-scope" });
  const plot = h("div", { class: "grid-plot", id: id + "-plot", "aria-labelledby": id,
    "aria-describedby": id + "-result", tabindex: "0", role: "group" });
  const status = h("div", { class: "grid-status" });
  const exact = h("div", { class: "grid-controls" });
  const element = h("section", { class: "grid-panel", "aria-labelledby": id, "data-series": slot.key },
    h("div", { class: "grid-bar" }, heading, output, enlarge), scope, plot, status, exact);
  function resize(wide) {
    if (wide) state.wide.add(slot.key);
    else state.wide.delete(slot.key);
    element.classList.toggle("grid-wide", wide);
    enlarge.textContent = wide ? "Restore" : "Enlarge";
    enlarge.setAttribute("aria-label", enlarge.textContent + " " + slot.name);
  }
  resize(state.wide.has(slot.key));
  return { id, slot, state, scope, plot, status, output, exact, element };
}

function mount(panel, { run, ctx, request, latest, page, query }) {
  const { slot, id, state, plot, scope, exact, output, status } = panel;
  const reader = metricReader(run, request, chartMatches);
  const rows = metricReader(run, request, chartMatches);
  const inspect = ctx.inspect;
  const { generation } = page;
  let closed = false;
  let current, entry, range, extent, guide, mark, repaint;
  const local = slot.key === "matrix" || slot.key === "distribution";
  let localMove, localItem, pending, timer;
  const choices = slot.choices;
  const titles = choices.map((e) => gridSource(e, slot));
  const picker = h("select", { id: id + "-source", "aria-label": slot.name + " source" },
    choices.map((e, i) => h("option", { value: e.item.id, title: e.identity }, titles.indexOf(titles[i]) !== titles.lastIndexOf(titles[i]) ? e.identity : titles[i])));
  const previous = state.choices.get(slot.key);
  picker.value = choices.find((choice) => choice.item.id === previous)?.item.id || choices[0].item.id;
  const description = h("span");
  const stamp = h("span");
  const actions = h("div", { class: "grid-actions" });
  const table = h("details", { "data-fold": id + "-table" });
  const summary = h("summary", { id: id + "-summary" }, "Exact values");
  const body = h("div");
  const previousTable = state.tables.get(slot.key);
  const saved = previousTable?.id === picker.value && previousTable.attempt === query.attempt ? previousTable : null;
  let tokens = saved?.generation === generation ? saved.tokens : [];
  table.open = saved?.open || false;
  table.append(summary, body);
  scope.replaceChildren(choices.length > 1 ? picker : description);
  status.replaceChildren(stamp);
  exact.replaceChildren(actions, table);
  const active = () => !closed && ctx.current();
  function restoreFocus() {
    if (!panel.focus) return;
    const current = document.activeElement;
    const next = Array.from(panel.element.querySelectorAll("[id]")).find((node) => node.getAttribute("id") === panel.focus);
    if (!next) return;
    panel.focus = null;
    if (!current || current === document.body || current.tagName === "MAIN") next.focus();
  }
  function target(step, sample) {
    return gridTarget(run, current, step, sample);
  }
  async function lookup(point, signal) {
    const selected = metricReader(run, request);
    signal.addEventListener("abort", selected.cancel, { once: true });
    const answer = await selected.load(sampleQuery({ rank: point.rank, id: point.id }, generation, query.attempt, point.sample));
    if (!answer || !ctx.current() || answer.descriptor.attempt !== point.sample.attempt ||
        answer.descriptor.entity !== point.entity) return;
    return { ...point, ...sampleSelection(answer, point.sample, Date.now()) };
  }
  function choose(action, step, sample) {
    if (!active() || !current || step == null) return;
    const point = target(step, sample);
    if (action === "preview") inspect.hover(point, lookup);
    else inspect.choose(action, point, lookup);
  }
  function cancelDetail() {
    clearTimeout(timer);
    pending?.abort();
    pending = null;
  }
  function update({ pin, preview }) {
    cancelDetail();
    if (!current || !active()) return;
    const point = preview || pin;
    function display(selected, result = selected && panelReading(current, selected)) {
      const step = result && result.status !== "unavailable" ? selected.sample.step : null;
      guide?.(step, !preview && pin, selectedAmount(slot.key, entry.item, result?.item));
      const sample = selected ? result.item : current.items.at(-1);
      if (local && localItem !== sample) {
        localMove = drawLocal(plot, slot.key, entry.item, sample);
        localItem = sample;
      }
      output.textContent = selected ? gridLabel(slot, selected, result) :
        local && sample ? "Step " + sample.step : "";
      mark?.(result?.item);
      return result;
    }
    const result = display(point);
    const peer = point && point.id !== current.id && !result.sources && ["bucket", "unknown"].includes(result.status);
    if (!peer && (!result?.sources || point.pending)) return;
    pending = new AbortController();
    const { signal } = pending;
    timer = setTimeout(async () => {
      let selected = point;
      let sources = result.sources;
      if (peer) {
        const targetPoint = target(point.sample.step);
        selected = await lookup(targetPoint, signal).catch(() => null);
        if (signal.aborted || !active()) return;
        sources = display(selected || { ...targetPoint, status: "unavailable" }).sources;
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
  function zoom(direction) {
    const { pin, preview } = inspect.current();
    range = direction ? zoomRange(range, (preview || pin)?.sample.step, direction, extent) : extent;
    panel.range = direction ? range : null;
    draw();
  }
  let firstPage;
  function show(answer) {
    current = slot.page = answer;
    slot.at = Date.now();
    table.hidden = false;
    const heat = slot.key === "experts";
    const marks = heat ? expertColumns(current) : local ? [] : traceMarks(slot.key, current);
    let spans = gridSpans(latest(), entry.item, query);
    function annotate() {
      stamp.textContent = panelNote(slot, current);
      if (current.mode === "tile" && !heat) stamp.textContent += " · Select a step for the full ratio";
      else if (!local && !heat && marks.some((m) => m.flag)) stamp.textContent += " · Triangles mark missing, nonfinite or out-of-scale values";
      if (!local && !heat && spans.length) stamp.textContent += " · Shaded findings";
      if (heat) stamp.textContent += " · 0–" + compactNumber(expertScale(marks)) + " assignments · Dots missing · Gray idle";
      if (current.mode === "tile") stamp.textContent += heat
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
    } else if (range && marks.length) {
      const population = current.mode === "tile" && slot.key === "imbalance" ? current.total_experts : null;
      repaint = () => heat ? drawExperts(plot, current, marks, range, plot.clientWidth)
        : drawTrace(plot, { key: slot.key, marks, spans, range, population }, plot.clientWidth);
      actions.append(...[[1, "Zoom in"], [-1, "Zoom out"], [0, "Reset"]].map(([direction, label]) =>
        button(id + "-zoom-" + direction, "quiet-button", label, () => zoom(direction))));
    } else {
      plot.textContent = range ? "No observations in this range." : "Use the exact table for these steps.";
    }
    draw();
  }
  async function select() {
    cancelDetail();
    rows.cancel();
    guide = repaint = current = mark = panel.refresh = null;
    entry = choices.find((e) => e.item.id === picker.value) || choices[0];
    state.choices.set(slot.key, entry.item.id);
    slot.item = entry.item;
    description.replaceChildren(h("bdi", null, gridSource(entry, slot)));
    scope.title = entry.identity;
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
        restoreFocus();
        if (table.open) drawTable(tokens);
      }
    } catch (error) {
      if (active()) {
        plot.textContent = catalogFailure(error);
        actions.append(button(id + "-retry", "quiet-button", "Retry", select));
      }
    }
  }
  async function drawTable(pages = [], restore = false) {
    tokens = pages;
    if (!current || !table.open) return;
    let answer = firstPage;
    if (answer.mode === "overview" || tokens.length) {
      const params = chartQuery(slot, entry.item, generation, query.attempt, true);
      if (tokens.length) params.page_token = tokens.at(-1);
      body.textContent = "Loading…";
      try {
        answer = await rows.load(params);
      } catch (error) {
        if (active()) body.textContent = catalogFailure(error);
        return;
      }
      if (!active() || !answer) return;
    }
    if (firstPage.mode !== "overview" && answer !== current) {
      if (tokens.length) answer = { ...answer, page_token: tokens.at(-1), refusals: firstPage.refusals, unreadRefusals: firstPage.unreadRefusals };
      show(answer);
    }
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
    const detail = answer === current ? entry.description : entry.description + " · " + panelNote(slot, answer);
    body.replaceChildren(h("p", { class: "grid-identity small soft" }, detail), h("div", { class: "grid-scroll", tabindex: "0", id: id + "-scroll" }, h("table", { class: "plain" },
      h("thead", null, h("tr", null, ["Step", "Seq", "Ordinal", "Value"].map((label) => h("th", null, label)))),
      h("tbody", null, rendered))),
      h("div", { class: "grid-pages" }, tokens.length > 0 && button(id + "-previous", "quiet-button", "Previous", () => drawTable(tokens.slice(0, -1), true)),
      answer.next_page_token && button(id + "-next", "quiet-button", "Next", () => drawTable([...tokens, answer.next_page_token], true))));
    const scroll = body.querySelector(".grid-scroll");
    if (saved && saved.generation === generation && saved.tokens === tokens) scroll.scrollTop = saved.y;
    restoreFocus();
    if (restore && document.activeElement === document.body) scroll.focus();
    update(inspect.current());
  }
  const point = (event) => local ? null : range && pointerStep(plot, event, range);
  const hover = (event) => choose("preview", point(event));
  const pin = (event) => choose("pin", point(event));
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
    else if (event.key === "Enter" && origin) choose("pin", step, origin.id === current.id && origin.item);
    else if (["ArrowLeft", "ArrowRight"].includes(event.key)) {
      inspect.seek(async (signal) => {
        const next = await adjacentTraining(target(step), direction, range, signal);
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
    cancelDetail();
    reader.cancel();
    rows.cancel();
    unsubscribe();
    resize.disconnect();
    window.removeEventListener("tensorquill-theme", draw);
    plot.removeEventListener("pointermove", hover);
    plot.removeEventListener("click", pin);
    plot.removeEventListener("keydown", key);
    plot.replaceChildren();
    scope.replaceChildren();
    exact.replaceChildren();
  };
}
