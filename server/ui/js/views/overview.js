import { h, on } from "../dom.js";
import { metricReader, observeGeneration } from "../catalog-data.js";
import { read, ReadFailure } from "../api.js";
import { overviewTip, overviewOwner, overviewCatalogs, overviewQueries, overviewReadings } from "../logic/overview-report.js";
import { retryDelay, routeHash } from "../logic.js";

/** @import { RunData, Context } from "../../../types/app" */
/** @typedef {NonNullable<Parameters<typeof overviewReadings>[2]>} Readings */
/** @typedef {{element: HTMLElement, cancel: () => void, input: Readings, frame: RunData, owner: string | null, busy: boolean,
 * retry: Partial<Record<keyof Readings, {at:number, failures:number, advice:number}>>}} Recent */
/** @type {WeakMap<HTMLElement, Recent>} */
const recent = new WeakMap();

function readingsSection() {
  return h("section", { id: "recent-readings", class: "recent-readings", tabindex: -1, "aria-label": "Recent training measurements" });
}

/** @param {HTMLElement} target @param {RunData} data @param {boolean} stale */
export function recentView(target, data, stale) {
  const state = recent.get(target);
  const compatible = state && state.owner === overviewOwner(data);
  if (stale || !compatible) state?.cancel();
  const { scope, loss, lossNote, lossExact, lossAge, gradient, gradientExact, gradientAge } = overviewReadings(data, stale, compatible ? state.input : null);
  const element = state?.element ?? readingsSection();
  const prior = element.querySelector("details");
  const focused = prior?.contains(document.activeElement);
  const precision = lossExact && lossExact !== loss || gradientExact && gradientExact !== gradient
    ? h("details", null, h("summary", { id: "recent-precision" }, "Exact values"),
      lossExact && h("div", null, "Backward loss ", lossExact, lossAge && " · " + lossAge),
      gradientExact && h("div", null, "Gradient norm ", gradientExact, gradientAge && " · " + gradientAge)) : null;
  if (precision && prior?.open) precision.open = true;
  element.replaceChildren(h("span", null, scope),
    h("span", null, "Backward loss ", h("strong", { title: lossExact }, loss), lossNote && " · " + lossNote, lossAge && " · " + lossAge),
    h("span", null, "Gradient norm ", h("strong", { title: gradientExact }, gradient), gradientAge && " · " + gradientAge));
  if (precision) element.append(precision);
  if (focused) (precision?.querySelector("summary") ?? element).focus({ preventScroll: true });
  return element;
}

/** @param {HTMLElement} target @param {RunData} data @param {Context} ctx @param {Record<keyof Readings, number>} [attempts] */
export async function refreshReadings(target, data, ctx, attempts) {
  const previous = recent.get(target);
  const owner = overviewOwner(data);
  const same = previous?.owner === owner;
  if (same && previous.busy) {
    previous.frame = data;
    return;
  }
  previous?.cancel();
  const tip = overviewTip(data);
  const signal = ctx.signal;
  /** @type {number | undefined} */
  let timer;
  /** @type {Recent} */
  const state = { owner, frame: data, busy: !!tip, cancel, element: previous?.element ?? readingsSection(),
    input: same ? previous.input : { backward: "loading", training: "loading" }, retry: same ? previous.retry : {} };
  if (!same && previous) {
    for (const { q } of tip ? overviewCatalogs(tip) : []) {
      const advice = previous.retry[q]?.advice;
      if (advice && advice > Date.now()) {
        state.retry[q] = { at: advice, failures: 0, advice };
        state.input[q] = "failed";
      }
    }
  }
  recent.set(target, state);
  recentView(target, state.frame, false);
  const reader = metricReader(data.runId, observeGeneration(read, generation => {
    let changed = false;
    for (const key of /** @type {const} */ (["backward", "training"])) {
      const held = state.input[key];
      if (typeof held === "object" && held.catalog.generation !== generation) {
        state.input[key] = "failed";
        changed = true;
      }
    }
    if (changed) recentView(target, state.frame, false);
  }, signal));
  function cancel() {
    clearTimeout(timer);
    signal?.removeEventListener("abort", cancel);
    if (state.busy) reader.cancel();
    state.busy = false;
  }
  if (!tip) return;
  signal?.addEventListener("abort", cancel, { once: true });
  const current = () => state.busy && ctx.current();
  const catalogs = overviewCatalogs(tip);
  for (const query of catalogs) {
    const key = query.q;
    const retry = state.retry[key];
    if (retry && retry.at > Date.now()) continue;
    if (attempts) {
      if (!retry || attempts[key] >= 3) continue;
      attempts[key]++;
    }
    try {
      const catalog = await reader.load(query);
      if (!current() || !catalog) return;
      const projection = overviewQueries(tip, catalog, key)[0];
      const old = state.input[key];
      const page = projection && (typeof old === "object" && old.page?.id === projection.id && old.page.complete
        ? old.page : await reader.load(projection));
      if (!current()) return;
      state.input[key] = { catalog, page, at: Date.now() };
      delete state.retry[key];
    } catch (error) {
      if (!current()) return;
      const problem = error instanceof ReadFailure ? error : null;
      if (problem?.status === 409) state.input = { backward: "failed", training: "failed" };
      const old = state.input[key];
      state.input[key] = typeof old === "object" ? { ...old, failed: true } : "failed";
      const failures = (retry?.failures ?? 0) + 1;
      const refused = problem && problem.status >= 400 && problem.status < 500 && ![409, 429].includes(problem.status);
      const at = refused ? Infinity : Date.now() + retryDelay(failures, 5000, ctx.random?.(), problem?.retryAfter);
      state.retry[key] = { at, failures, advice: Date.now() + (problem?.retryAfter ?? 0) };
      if (problem?.status === 409) {
        recentView(target, state.frame, false);
        break;
      }
    }
    recentView(target, state.frame, false);
  }
  state.busy = false;
  // An otherwise successful read can displace a sibling. Keep its retry
  // budget independent of failures and server advice for the other family.
  const used = attempts ?? { backward: 0, training: 0 };
  let due = Infinity;
  for (const { q } of catalogs) {
    if (state.input[q] === "failed" && !state.retry[q]) {
      const failures = used[q] + 1;
      state.retry[q] = { failures, at: Date.now() + retryDelay(failures, 5000, ctx.random?.()), advice: 0 };
    }
    if (used[q] < 3) due = Math.min(due, state.retry[q]?.at ?? Infinity);
  }
  if (signal && !state.frame.readsOn && Number.isFinite(due)) {
    timer = setTimeout(() => {
      if (ctx.current()) refreshReadings(target, state.frame, ctx, used);
    }, Math.max(0, due - Date.now()));
  }
}

/** @typedef {NonNullable<ReturnType<typeof import("../logic/overview-report.js").overviewFrame>["report"]>} Report */
/** @type {WeakMap<HTMLElement, {open: boolean, json: boolean}>} */
const previews = new WeakMap();

/** @param {HTMLElement} target @param {Context["place"]} place */
export function enterOverview(target, place) {
  if (place.preview) previews.set(target, place.preview);
}

/** @param {HTMLElement} target @param {Context["place"]} place */
export function leaveOverview(target, place) {
  const state = previews.get(target);
  if (state && place) {
    const pre = target.querySelector(".overview-report pre");
    place.preview = { open: state.open, json: state.json, scrollTop: pre?.scrollTop ?? 0, scrollLeft: pre?.scrollLeft ?? 0 };
  }
  recent.get(target)?.cancel();
  recent.delete(target);
  previews.delete(target);
}

/** @param {HTMLElement} target @param {string} run @param {Report} report */
export function reportView(target, run, report) {
  const prior = previews.get(target);
  const state = { open: prior?.open ?? false, json: prior?.json ?? false };
  previews.set(target, state);
  const body = h("div", { id: "report-preview" });
  const toggle = h("button", { type: "button", class: "report-toggle", id: "report-toggle", "aria-controls": body.id });
  const section = h("section", { class: "overview-report", "aria-labelledby": "report-title" },
    h("h2", { id: "report-title" }, report.title),
    h("ul", null, report.facts.map(fact => h("li", null, fact))),
    h("div", { class: "report-links" }, h("nav", { "aria-label": "Report evidence" },
      h("a", { class: "all-incidents", href: routeHash({ view: "incidents", run }) }, "Browse detectors and coverage"),
      h("a", { href: routeHash({ view: "ranks", run }) }, "Compare ranks"),
      h("a", { href: routeHash({ view: "curves", run }) }, "Inspect curves")), toggle),
    body);
  const current = () => previews.get(target) === state && target.contains(section) && section.isConnected;
  let generation = 0;

  function draw() {
    const shown = ++generation;
    toggle.textContent = state.open ? "Close preview" : "Preview report";
    toggle.setAttribute("aria-expanded", String(state.open));
    body.replaceChildren();
    if (!state.open) return;
    const feedback = h("span", { class: "report-status", role: "status" });
    const content = h("pre", { id: "report-text", tabindex: 0, role: "region" });
    const markdown = h("button", { type: "button", id: "report-markdown" }, "Markdown");
    const json = h("button", { type: "button", class: "report-json", id: "report-json" }, "JSON");
    const copy = h("button", { type: "button", class: "report-copy", id: "report-copy" });
    const download = h("button", { type: "button", class: "report-download", id: "report-download" });
    let operation = 0;
    /** @param {boolean} asJSON */
    function show(asJSON) {
      ++operation;
      state.json = asJSON;
      feedback.textContent = "";
      markdown.setAttribute("aria-pressed", String(!asJSON));
      json.setAttribute("aria-pressed", String(asJSON));
      const label = asJSON ? "JSON" : "Markdown";
      content.setAttribute("aria-label", label + " preview");
      content.classList.toggle("report-markdown", !asJSON);
      content.textContent = asJSON ? report.json : report.markdown;
      content.scrollTop = content.scrollLeft = 0;
      copy.textContent = "Copy " + label;
      download.textContent = "Download " + label;
    }
    const valid = () => current() && shown === generation;
    on(markdown, "click", () => { if (valid()) show(false); });
    on(json, "click", () => { if (valid()) show(true); });
    on(copy, "click", async () => {
      if (!valid()) return;
      const mine = ++operation;
      try {
        if (!navigator.clipboard?.writeText) {
          feedback.textContent = "Clipboard unavailable. Select the preview to copy it.";
          return;
        }
        feedback.textContent = "Copying…";
        await navigator.clipboard.writeText(state.json ? report.json : report.markdown);
        if (valid() && operation === mine) feedback.textContent = "Copied.";
      } catch {
        if (valid() && operation === mine) feedback.textContent = "Copy failed. Select the preview to copy it.";
      }
    });
    on(download, "click", () => {
      if (!valid()) return;
      ++operation;
      const link = h("a");
      if (!("download" in link) || typeof URL.createObjectURL !== "function" || typeof Blob !== "function") {
        feedback.textContent = "Download unavailable. Copy the preview instead.";
        return;
      }
      let url = "";
      try {
        const file = new Blob([state.json ? report.json : report.markdown],
          { type: state.json ? "application/json" : "text/markdown;charset=utf-8" });
        url = URL.createObjectURL(file);
        link.href = url;
        link.download = state.json ? "tensorquill-report.json" : "tensorquill-report.md";
        link.click();
        feedback.textContent = "Download requested.";
      } catch {
        feedback.textContent = "Download failed. Copy the preview instead.";
      } finally {
        if (url) setTimeout(() => URL.revokeObjectURL(url), 0);
      }
    });
    show(state.json);
    body.append(h("div", { class: "report-controls" },
      h("div", { role: "group", "aria-label": "Preview format" }, markdown, json), feedback, copy, download), content);
  }

  on(toggle, "click", () => {
    if (!current()) return;
    state.open = !state.open;
    draw();
  });
  draw();
  return section;
}
