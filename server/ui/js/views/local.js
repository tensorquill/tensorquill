/** @import { RunRoute } from "../../../types/app" */
/** @import { LocalState, LocalTable } from "../../../types/local" */
import { h, on, s } from "../dom.js";
import { drawLocal } from "../grid.js";
import { tableWidths } from "./training-plots.js";
import { trainingAudits } from "../logic/training.js";
import { alignedReading, evaluationGroups, selectAligned } from "../logic/evaluation-tables.js";
import { resourceRates } from "../logic/resource-rates.js";
import { localFiles } from "../local.js";
import { suppliedDetails } from "../logic/distributed-detail.js";
import { captureModel, localCaptures, runCaptures } from "../logic/capture.js";
import { localPanel, shareView } from "../logic/local.js";

/**
 * @typedef {{scope?:string, page?:number, open?:boolean, reveal?:(index:number, alignStart?:boolean) => void}} TableControls
 */

/** @param {string} label @param {() => void} act @param {Record<string, string>} [props] @returns {HTMLButtonElement} */
function button(label, act, props) {
  return on(h("button", { type: "button", ...props }, label), "click", act);
}

/** @param {Parameters<typeof drawLocal>[1]} kind @param {string} title @param {Parameters<typeof drawLocal>[2]} item @param {Parameters<typeof drawLocal>[3]} sample */
export function localPlot(kind, title, item, sample) {
  const plot = h("div", { class: "grid-plot", role: "group", tabindex: 0, "aria-label": title + " · use arrow keys" });
  const move = drawLocal(plot, kind, item, sample);
  return on(plot, "keydown", /** @param {KeyboardEvent} e */ (e) => {
    const columns = item.shape?.[1] ?? 0;
    /** @type {Record<string,number>} */
    const offsets = { ArrowLeft: -1, ArrowRight: 1, ArrowUp: -columns, ArrowDown: columns };
    const delta = offsets[e.key];
    if (move && delta) {
      e.preventDefault();
      move(delta);
    }
  });
}

/** @param {NonNullable<LocalTable["histograms"]>} histograms */
function exponentPlots(histograms) {
  const choose = h("select", { "aria-label": "Exponent histogram" },
    histograms.map(({ label }) => h("option", null, label)));
  const holder = h("div");
  function show() {
    const data = histograms[choose.selectedIndex ?? 0];
    holder.replaceChildren(localPlot("distribution", data.label, {}, data.sample));
  }
  on(choose, "change", show);
  show();
  return h("div", { class: "probe-exponents" }, choose, holder);
}

/**
 * @param {Omit<LocalTable,"rows"> & {rows:(LocalTable["rows"][number][number] | Node | null | undefined)[][]}} data
 * @param {boolean} [open]
 * @param {TableControls} [controls]
 */
export function table({ title, columns, rows, histograms }, open, controls) {
  const body = h("tbody");
  let page = 0;
  const pageSize = 100;
  const scope = controls && (controls.scope ?? "probe");
  const prev = button("Previous", () => show(page - 1), scope ? { id: scope + "-previous" } : undefined);
  const next = button("Next", () => show(page + 1), scope ? { id: scope + "-next" } : undefined);
  const range = h("span", { role: "status" });
  const scroll = h("div", { id: scope && scope + "-scroll", class: "local-scroll", tabindex: 0, role: "region", "aria-label": title },
    h("table", { "aria-label": title }, h("thead", null, h("tr", null, columns.map((col) => h("th", { scope: "col" }, col)))), body));
  /** @param {number} index */
  function show(index) {
    const active = document.activeElement;
    scroll.scrollTop = 0;
    page = index;
    if (controls) controls.page = page;
    const start = pageSize * page;
    body.replaceChildren(...rows.slice(start, start + pageSize).map((row) =>
      h("tr", null, row.map((cell) => h("td", null, cell instanceof Number ? String(cell) : cell)))));
    prev.disabled = !page;
    next.disabled = start + pageSize >= rows.length;
    if (active === next && next.disabled) prev.focus({ preventScroll: true });
    if (active === prev && prev.disabled) next.focus({ preventScroll: true });
    range.textContent = (start + 1) + "–" + Math.min(start + pageSize, rows.length) + " of " + rows.length;
  }
  show(Math.min(controls?.page ?? 0, Math.max(0, Math.ceil(rows.length / pageSize) - 1)));
  if (controls) controls.reveal = (index, alignStart) => {
    const target = Math.floor(index / pageSize);
    if (target !== page) show(target);
    const row = body.children[index % pageSize];
    if (!scroll.clientHeight) return;
    const bounds = row.getBoundingClientRect();
    const top = /** @type {HTMLTableCellElement} */ (scroll.querySelector("th")).getBoundingClientRect().bottom;
    const { bottom, height } = scroll.getBoundingClientRect();
    const scale = scroll.offsetHeight / height;
    if (alignStart || bounds.top < top) scroll.scrollTop += (bounds.top - top) * scale;
    else if (bounds.bottom > bottom) scroll.scrollTop += (bounds.bottom - bottom) * scale;
  };
  return h("details", { open, id: scope && scope + "-list" }, h("summary", scope ? { id: scope + "-list-toggle" } : undefined, title), histograms?.length ? exponentPlots(histograms) : null, scroll,
    rows.length > pageSize ? h("div", { class: "local-actions" }, prev, range, next) : null);
}

/** @typedef {ReturnType<typeof runCaptures>[number]} CaptureSource */
/** @typedef {{ state: import("../logic/capture.js").Selection; pages: Map<string, TableControls> }} CaptureState */
/** @type {WeakMap<HTMLElement, CaptureState>} */
const selections = new WeakMap();

/** @param {CaptureSource} data @param {HTMLElement} [target] @param {Set<string | null>} [expanded] */
export function capturePanel({ family, title, context, reports, preflight }, target, expanded) {
  const scope = (target ? "run-" : "file-") + family;
  const previous = /** @type {HTMLDetailsElement | null} */ (target?.querySelector("#" + scope) ?? null);
  /** @type {CaptureState} */
  const selection = previous && selections.get(previous) || { state: {}, pages: new Map() };
  const { state, pages } = selection;
  const body = h("div");
  const outer = h("details", { class: "capture-panel", id: scope, "data-fold": scope,
    open: previous?.open ?? expanded?.has(scope) },
    h("summary", { id: scope + "-toggle" }, title, h("span", { class: "soft small" }, context)), body);
  selections.set(outer, selection);
  function paint(focus = "") {
    const model = captureModel(family, reports, state, preflight);
    const controls = model.choices.map(({ key, label, selected, options, keys }, index) => {
      const id = scope + "-" + key;
      const select = h("select", { id },
        selected < 0 && h("option", { selected: true, disabled: true }, "Unavailable"),
        options.map((text, i) => h("option", { selected: i === selected }, text)));
      on(select, "change", () => {
        state[key] = keys[select.selectedIndex - (selected < 0 ? 1 : 0)];
        for (const next of model.choices.slice(index + 1)) delete state[next.key];
        if (key !== "forward" && key !== "sort") pages.clear();
        else for (const page of pages.values()) page.page = 0;
        paint(id);
      });
      return h("label", null, label, select);
    });
    const exact = h("input", { id: scope + "-exact", type: "checkbox", checked: model.exact });
    on(exact, "change", () => {
      state.exact = exact.checked;
      paint(exact.id);
    });
    const tables = model.tables.map((data, i) => {
      const key = scope + "-table-" + i;
      const control = pages.get(key) ?? { scope: key };
      pages.set(key, control);
      const result = table(data, control.open ?? i < model.opened, control);
      on(result, "toggle", () => { control.open = result.open; });
      return result;
    });
    const facts = h("ul", { class: "local-facts" }, model.facts.map(text => h("li", null, text)));
    body.replaceChildren(h("div", { class: "capture-choices" }, controls.length ? controls : facts,
      tables.length ? h("label", null, exact, "Exact values") : null), ...controls.length ? [facts] : [], ...tables);
    if (focus) /** @type {HTMLElement | null} */ (body.querySelector("#" + focus))?.focus({ preventScroll: true });
  }
  on(outer, "toggle", () => { if (outer.open && !body.childElementCount) paint(); });
  if (outer.open) paint();
  return outer;
}

/** @import { Alignment, AlignedAction, AlignedSelection } from "../logic/evaluation-tables.js" */
/** @typedef {{ selection: AlignedSelection, open: boolean[] }} ResultView */

/**
 * @param {Alignment} plot
 * @param {LocalTable} data
 * @param {TableControls} controls
 * @param {HTMLDetailsElement} list
 * @param {ResultView} view
 */
function alignedPlot(plot, data, controls, list, view) {
  const { traces, min, max } = plot;
  const cursor = s("line", { y1: 0, y2: 120 });
  const marker = s("line", { y1: 0, y2: 120, class: "aligned-pin" });
  const readout = h("span", { role: "status" });
  const svg = s("svg", { preserveAspectRatio: "none", "aria-hidden": "true" },
    traces.map(d => s("path", { d })), marker, cursor);
  const from = h("span");
  const to = h("span");
  const closer = button("Zoom in", () => act("in"));
  const wider = button("Zoom out", () => act("out"));
  const reset = button("Reset zoom", () => act("reset"));
  const graph = h("div", { class: "aligned-plot small", tabindex: 0, role: "group",
    "aria-label": "Aligned steps · arrow keys preview, Enter pins, Escape dismisses" },
    h("div", { class: "local-actions aligned-actions" }, h("span", null, "A solid · B dashed"), readout,
      h("div", { class: "grid-actions" }, closer, wider, reset)),
    h("div", { class: "aligned-chart" }, h("div", null, h("span", null, max), min !== max && h("span", null, min)),
      h("div", { class: "aligned-viewport" }, svg), h("div", null, from, to)));

  /** @param {SVGLineElement} line @param {number | null} x */
  function position(line, x) {
    if (x === null) line.setAttribute("visibility", "hidden");
    else {
      line.removeAttribute("visibility");
      line.setAttribute("x1", String(x));
      line.setAttribute("x2", String(x));
    }
  }
  function draw(alignStart = false) {
    const { range, full, index, step, text, start, width, guide, marker: pinned } = alignedReading(plot, data, view.selection);
    svg.setAttribute("viewBox", start + " 0 " + width + " 120");
    from.textContent = "Step " + range.first;
    to.textContent = range.last === range.first ? "" : String(range.last);
    closer.disabled = range.last - range.first < 2;
    wider.disabled = reset.disabled = full;
    readout.textContent = text;
    position(cursor, guide);
    position(marker, pinned);
    if (index >= 0) controls.reveal?.(index, alignStart);
    for (const row of list.querySelectorAll("tbody tr")) {
      const key = row.children[0].textContent;
      if (key === String(step)) row.setAttribute("aria-current", "true");
      else row.removeAttribute("aria-current");
      if (key === String(view.selection.pin)) row.setAttribute("data-pinned", "");
      else row.removeAttribute("data-pinned");
    }
  }
  /** @param {AlignedAction} action */
  function act(action) {
    view.selection = selectAligned(plot, view.selection, action);
    draw();
  }
  /** @param {MouseEvent} e */
  function locate(e) {
    const box = svg.getBoundingClientRect();
    const commit = e.type === "click";
    act({ fraction: (e.clientX - box.left) / box.width, commit });
    if (commit) graph.focus({ preventScroll: true });
  }
  on(svg, "pointermove", locate);
  on(svg, "click", locate);
  on(svg, "pointerleave", () => act("leave"));
  on(graph, "keydown", e => {
    if (e.target && e.target !== graph) return;
    if (e.key === "Escape" && view.selection.pin === undefined && view.selection.preview === undefined) return;
    if (e.key === "ArrowRight" || e.key === "ArrowLeft" || e.key === "Enter" || e.key === "Escape") {
      e.preventDefault();
      if (e.key === "Escape") e.stopPropagation();
      act(e.key);
    }
  });
  on(list, "toggle", () => { if (list.open) draw(true); });
  draw(true);
  return { graph, draw };
}

/** @param {LocalState["subject"]} subject */
export function evaluationPanel(subject) {
  return resultPanel(evaluationGroups(subject), "Evaluation and comparison", "Local result");
}

/**
 * @param {{ groups: { name: string, detail: import("../logic/evaluation-tables.js").Detail & { gaps?: string[] } }[], note: string }} model
 * @param {string} heading @param {string} label
 */
function resultPanel({ groups, note }, heading, label) {
  if (!groups.length) return null;
  const select = h("select", { "aria-label": label },
    groups.map(({ name }, i) => h("option", null, (i + 1) + " · " + name)));
  const content = h("div", { class: "local-results" });
  /** @type {ResultView[]} */
  const views = groups.map(() => ({ selection: {}, open: [] }));
  /** @type {ReturnType<typeof alignedPlot> | undefined} */
  let active;
  let save = () => {};
  function show() {
    save();
    const index = select.selectedIndex ?? 0;
    const view = views[index];
    const { facts, tables, opened, plot, gaps = [], emphasis = facts.length - 1 } = groups[index].detail;
    const controls = { scope: "aligned" };
    const lists = tables.map((item, i) => table(item, view.open[i] ?? i < opened, plot && !i ? controls : undefined));
    const chart = h("div");
    content.replaceChildren(h("ul", { class: "local-facts" }, facts.map((fact, i) =>
      h("li", null, i === emphasis ? h("strong", null, fact) : fact))),
      ...gaps.map(text => h("p", { class: "local-caution" }, text)), chart, ...lists);
    active = plot ? alignedPlot(plot, tables[0], controls, lists[0], view) : undefined;
    if (active) chart.append(active.graph);
    save = () => {
      view.open = lists.map(item => item.open);
      if (plot) view.selection = selectAligned(plot, view.selection, "leave");
    };
  }
  on(select, "change", show);
  show();
  const panel = h("section", { class: "evaluations" }, h("div", { class: "local-actions" },
    h("h3", null, heading), select), h("p", { class: "small" }, note), content);
  return Object.assign(panel, { reveal: () => active?.draw(true) });
}

/** @param {LocalState} state */
function suppliedPanel({ subject, match }) {
  let groups = suppliedDetails(subject, match);
  if (!groups.length) return null;
  const select = h("select", { "aria-label": "Distributed evidence" },
    groups.map(({ name }) => h("option", null, name)));
  const facts = h("ul", { class: "local-facts" });
  const tables = h("div", { class: "local-results" });
  function show(refresh = false) {
    const group = groups[select.selectedIndex ?? 0];
    facts.replaceChildren(...group.facts.map((line, i) => h("li", null, i ? line : h("strong", null, line))));
    if (!refresh) tables.replaceChildren(...group.tables.map(item => table(item, true)));
  }
  on(select, "change", () => show());
  show();
  return {
    element: h("section", { class: "supplied-findings" },
      groups.length > 1 ? h("div", { class: "local-actions" }, h("h3", null, "Distributed evidence"), select)
        : h("h3", null, groups[0].name), facts, tables),
    /** @param {LocalState["match"]} next */
    update(next) {
      if (match === next) return;
      match = next;
      groups = suppliedDetails(subject, match);
      show(true);
    },
  };
}

/** @param {string} run */
export function localEvidence(run) {
  /** @type {RunRoute} */
  let route;
  /** @type {LocalState} */
  let state = { match: "separate" };
  /** @type {LocalState["subject"]} */
  let selected;
  /** @type {ReturnType<typeof evaluationPanel>} */
  let evaluations = null;
  /** @type {ReturnType<typeof suppliedPanel>} */
  let supplied = null;
  /** @type {string | null | undefined} */
  let fragment;
  let generation = 0;
  /** @type {((state: LocalState) => void) | undefined} */
  let observer;
  const files = localFiles(run, (next) => { state = next; draw(); observer?.(state); });
  /** @type {HTMLDivElement} */
  const controls = h("div", { class: "local-actions" });
  const status = h("p", { role: "status", class: "local-status" });
  const relation = h("div");
  const resources = on(h("div", { class: "resource-rates" }), "change", watchResources);
  /** @type {(() => void) | undefined} */
  let stopResourceWidths;
  function watchResources() {
    stopResourceWidths?.();
    stopResourceWidths = resources.querySelector("table") ? tableWidths(resources) : undefined;
  }
  const evidence = h("div", { class: "local-results" });
  /** @type {(() => void) | undefined} */
  let stopWidths;
  const share = h("div", { class: "local-share" });
  const feedback = h("span", { role: "status" });
  /** @type {HTMLElement} */
  const panel = h("section", { class: "local-panel", id: "local-panel", "aria-labelledby": "local-head" },
    h("h2", { id: "local-head" }, "Local evidence"),
    h("p", null, "User-supplied observations stay in this tab. They cannot confirm the live judgment."),
    controls, status, relation, resources, evidence, share, feedback);
  panel.hidden = true;
  const toggle = button("Local evidence", () => {
    panel.hidden = !panel.hidden;
    toggle.setAttribute("aria-expanded", String(!panel.hidden));
    if (!panel.hidden) {
      evaluations?.reveal();
      controls.querySelector("button")?.focus();
    }
  }, { class: "local-toggle", "aria-expanded": "false", "aria-controls": "local-panel" });
  on(panel, "keydown", (/** @type {KeyboardEvent} */ e) => {
    if (e.key === "Escape") {
      e.stopPropagation();
      panel.hidden = true;
      toggle.setAttribute("aria-expanded", "false");
      toggle.focus();
    }
  });

  /**
   * @param {string} label
   * @param {() => string | null | undefined} read
   * @param {string} cls
   * @param {() => boolean} valid
   */
  function copy(label, read, cls, valid) {
    return button(label, async () => {
      if (!valid()) return;
      const current = generation;
      const text = read();
      if (text == null) return;
      try {
        await navigator.clipboard.writeText(text);
        if (generation === current && text === read()) feedback.textContent = "Copied.";
      } catch {
        if (generation === current && text === read()) feedback.textContent = "Clipboard unavailable. Select the preview to copy manually.";
      }
    }, { class: cls });
  }

  function draw() {
    const current = ++generation;
    const model = localPanel(state, route);
    const focus = controls.contains(document.activeElement) && document.activeElement?.getAttribute("data-choice");
    const pickers = model.roles.map(({ role, label, remove, info }) => {
      /** @type {HTMLInputElement} */
      const file = h("input", { type: "file", hidden: true, accept: ".json,application/json", class: "local-" + role, "aria-label": label });
      on(file, "change", () => {
        const chosen = file.files?.[0];
        file.value = "";
        if (generation === current && chosen) files.choose(role, chosen);
      });
      return h("div", { class: "local-choice" }, file,
        button(label, () => file.click(), { "data-choice": role }), info ? h("span", null, info) : null,
        remove && button(remove, () => files.remove(role), { "data-choice": role, "aria-label": remove + " " + role }));
    });
    /** @type {HTMLDetailsElement | null} */
    const compare = controls.querySelector(".local-references");
    const open = compare?.open || Boolean(state.busy === "reference" || focus && focus !== "subject");
    controls.replaceChildren(pickers[0], h("details", { class: "local-references", open },
      h("summary", null, "Compare offline"), h("p", null, "Select an independent reference report. Add an earlier report only when you know it precedes the reference."),
      h("div", { class: "local-actions" }, pickers.slice(1))));
    if (focus) controls.querySelector(".local-" + focus)?.parentNode?.querySelector("button")?.focus({ preventScroll: true });
    toggle.textContent = state.subject ? "Local evidence · 1" : "Local evidence";
    status.textContent = model.status;
    status.classList.toggle("local-caution", model.caution);
    feedback.textContent = "";
    relation.replaceChildren();
    if (model.preview && model.status !== model.relation) relation.append(h("strong", null, model.relation));
    if (model.hint) relation.append(h("p", null, model.hint));
    const rates = resourceRates(state);
    resources.replaceChildren();
    const results = resultPanel(rates, "Modeled work and cost", "Work window");
    if (results) resources.append(results);
    else if (rates.note) resources.append(h("p", null, rates.note));
    watchResources();
    if (selected === state.subject) return supplied?.update(state.match);
    stopWidths?.();
    selected = state.subject;
    evaluations = null;
    supplied = suppliedPanel(state);
    evidence.replaceChildren();
    if (model.preview) {
      const subject = selected;
      const audits = trainingAudits(subject);
      evidence.append(h("ul", { class: "local-facts" }, model.facts.map((fact) => h("li", null, fact))));
      evidence.append(...localCaptures(subject).map(data => capturePanel(data)));
      if (supplied) evidence.append(supplied.element);
      evaluations = evaluationPanel(subject);
      if (evaluations) {
        evidence.append(evaluations);
        evaluations.reveal();
      }
      evidence.append(
        ...audits.map(({ title, columns, rows }) =>
          table({ title, columns, rows: rows.map(({ cells }) => cells) }, false)),
        ...model.tables.map((item, index) => table(item, !index && !supplied)),
        h("details", null, h("summary", null, "Preview aggregate summary"), h("pre", null, model.preview),
          copy("Copy aggregate summary", () => model.preview, "local-copy", () => selected === subject)));
      const devices = !!subject && "source_kind" in subject && subject.source_kind === "devices";
      evidence.classList.toggle("device-results", devices);
      const traces = !!subject && "source_kind" in subject && subject.source_kind === "traces";
      evidence.classList.toggle("trace-results", traces);
      if (audits.length || devices || traces) stopWidths = tableWidths(evidence);
    }
  }

  const code = h("code");
  const shareDetails = h("details", null, h("summary", null, "Share this view"),
    h("p", null, "Append this fragment to the local dashboard address. Local files and filters are excluded."),
    code, copy("Copy view fragment", () => fragment, "local-link", () => Boolean(fragment)));

  function clear() {
    files.remove();
    panel.hidden = true;
    toggle.setAttribute("aria-expanded", "false");
  }
  window.addEventListener("pagehide", clear);
  return {
    run,
    /** @param {(state: LocalState) => void} listener */
    observe(listener) {
      observer = listener;
      listener(state);
      return () => { observer = undefined; };
    },
    focused() {
      const active = document.activeElement;
      return panel.contains(active) || toggle === active ? active : null;
    },
    /** @param {HTMLElement} header @param {RunRoute} next */
    mount(header, next) {
      const first = !route;
      // Moving the panel into another header resets overflow offsets in Chromium.
      /** @type {[Element, number, number][]} */
      const positions = Array.from(panel.querySelectorAll(".local-scroll, pre, code"),
        (node) => [node, node.scrollTop, node.scrollLeft]);
      route = next;
      header.querySelector(".context")?.append(toggle);
      header.append(panel);
      if (first) draw();
      const value = shareView(route);
      if (value !== fragment) {
        feedback.textContent = "";
        if (first || Boolean(value) !== Boolean(fragment)) {
          share.replaceChildren(value ? shareDetails : h("p", null, "This view has no shareable locator."));
        }
        code.textContent = value ?? "";
        fragment = value;
      }
      return () => {
        for (const [node, top, left] of positions) {
          node.scrollTop = top;
          node.scrollLeft = left;
        }
      };
    },
    dispose() {
      window.removeEventListener("pagehide", clear);
      stopWidths?.();
      files.dispose();
      fragment = null;
      generation++;
      panel.replaceChildren();
    },
  };
}
