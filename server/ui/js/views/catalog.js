/** @import { CatalogState, WorkspaceContext } from "../../../types/app" */
/** @import { CatalogPage, CatalogQuery, Measurement, MeasurementRequest, PointQuery, RecordDescriptor, RowsQuery, SamplePage } from "../../../types/measurements" */
/** @typedef {HTMLDivElement & { focusAfter?: HTMLButtonElement }} Pager */
/** @typedef {CatalogQuery | PointQuery | RowsQuery} Query */
/** @typedef {CatalogPage & { at: number }} Results */
/** @typedef {SamplePage & { pages: string[], attempt: string | null }} Detail */
/** @typedef {{ query: Query, resume: () => Promise<void> | false }} Task */
/** @typedef {Parameters<typeof catalogRetry>[0]} CatalogError */

import { optimizerCatalog } from "../logic/catalog.js";
import { routeHash } from "../logic/routes.js";
import { h, on } from "../dom.js";
import { metricReader, rankOptions } from "../catalog-data.js";
import {
  comparisonSeries, catalogAccess, catalogFailure, catalogRetry, catalogNotice, catalogPage, gapText, metricDetails, metricEntry, metricSearch,
  sampleNotice, sampleQuery, sampleRows, sampleSelection,
} from "../logic.js";

/** @param {string} id @param {string} text @param {() => void} action */
function button(id, text, action, disabled = false) {
  return on(h("button", { type: "button", id, disabled }, text), "click", action);
}

/** @param {string} prefix @param {number} back @param {string | null | undefined} next @param {(direction: -1 | 1) => void} move */
function pager(prefix, back, next, move) {
  /** @type {Pager} */
  const group = h("div", { class: "metric-pages" });
  const previous = button(prefix + "-prev", "Previous", () => move(-1), !back);
  const forward = button(prefix + "-next", "Next", () => move(1), !next);
  group.append(previous, forward);
  const focused = document.activeElement?.getAttribute("id");
  if ((focused === prefix + "-next" && !next || focused === "retry-ranks" && prefix === "suggestions") && back) group.focusAfter = previous;
  if (focused === prefix + "-prev" && !back && next) group.focusAfter = forward;
  return group;
}

/** @param {string | null | undefined} value */
function disclosure(value) {
  return value ? h("details", { class: "sample-expansion" }, h("summary", null, "Full value"),
    h("bdi", { tabindex: "0" }, value)) : null;
}

/** @param {string | null | undefined} step @param {string} label @param {string | null | undefined} index */
function probePosition(step, label, index) {
  /** @param {string | null | undefined} value */
  const number = (value) => value == null ? "Unknown" : h("data", { value }, value);
  return h("td", null, "Step ", number(step), h("small", null, label, " ", number(index)));
}

/** @param {string} id @param {string} title @param {string | undefined} value @param {string} placeholder @param {string} cls */
function field(id, title, value, placeholder, cls) {
  const input = h("input", { type: "search", dir: "auto", id, placeholder, autocomplete: "off" });
  input.value = value || "";
  return { input, element: h("label", { class: cls }, title, input) };
}

/** @param {string[]} tokens @param {-1 | 1} direction @param {string | null | undefined} next */
function advance(tokens, direction, next) {
  if (direction < 0) return tokens.slice(0, -1);
  return [...tokens, /** @type {string} */ (next)];
}

/**
 * @param {string} run
 * @param {WorkspaceContext} ctx
 * @param {(page: Results, query: CatalogQuery, unchanged?: boolean) => void} [onPage]
 * @param {MeasurementRequest} [request]
 */
export function metricCatalog(run, ctx, onPage, request) {
  /** @param {HTMLElement} container */
  function restorePager(container) {
    /** @type {Pager | null} */ (container.querySelector(".metric-pages"))?.focusAfter?.focus({ preventScroll: true });
  }
  /** @type {CatalogState} */
  const state = ctx.place.catalog ??= { query: { limit: 100 }, pages: [] };
  const reader = metricReader(run, request);
  const search = field("metric-search", "Metric, entity or source", state.query.q, "All measurements", "entity-filter");
  const rank = field("metric-rank", "Rank", state.query.rank, "All", "rank-filter");
  const attempt = field("metric-attempt", "Attempt", state.query.attempt, "Resolved history", "attempt-filter");
  const apply = button("metric-apply", "Search", submit);
  apply.classList.add("metric-submit");
  const entities = h("datalist", { id: "metric-entities", class: "entity-options" });
  const ranks = h("datalist", { id: "metric-ranks", class: "rank-options" });
  search.input.setAttribute("list", "metric-entities");
  rank.input.setAttribute("list", "metric-ranks");
  const rankPages = h("div", { class: "rank-pages small" });
  /** @type {AbortController | undefined} */
  let rankRead;
  /** @param {string[]} pages */
  async function suggest(pages) {
    rankRead?.abort();
    rankRead = new AbortController();
    const { signal } = rankRead;
    try {
      const answer = await rankOptions(run, pages.at(-1), signal);
      if (signal.aborted || !ctx.current()) return;
      ranks.replaceChildren(...answer.ranks.map(({ rank }) => h("option", { value: rank })));
      const next = answer.next_page_token;
      if (next || pages.length) {
        ctx.redraw(() => rankPages.replaceChildren(h("span", null, "Rank suggestions · page " + (pages.length + 1)),
          pager("suggestions", pages.length, next, (direction) => suggest(advance(pages, direction, next)))));
        restorePager(rankPages);
      } else rankPages.replaceChildren();
    } catch {
      if (!signal.aborted && ctx.current()) rankPages.replaceChildren(
        h("span", null, "Rank suggestions unavailable. Enter a rank directly."),
        button("retry-ranks", "Retry ranks", () => suggest(pages)));
    }
  }
  on(rank.input, "focus", () => !ranks.childElementCount && suggest([]));
  const controls = h("div", { class: "metric-controls", role: "search" }, search.element, rank.element, attempt.element, apply);
  const status = h("div", { role: "status", class: "metric-status small" });
  const applied = h("div", { class: "metric-applied small" });
  const results = h("fieldset", { class: "metric-results", "aria-label": "Measurements" });
  const previous = h("div", { role: "status" });
  const samples = h("fieldset", { class: "sample-table", "aria-label": "Samples" });
  const picked = h("div", { id: "metric-picked", class: "metric-picked", role: "status" });
  const element = h("section", { class: "part catalog", "aria-labelledby": "metrics-heading" },
    h("h2", { id: "metrics-heading" }, "Measurements"), controls, entities, ranks, rankPages, applied, status, picked,
    h("div", { class: "metric-columns" }, results, h("div", { class: "metric-samples" }, previous, samples)));
  /** @type {Results} */
  let page;
  /** @type {Detail} */
  let detail;
  /** @type {number | undefined} */
  let retry;
  /** @type {Task | null | undefined} */
  let pending;
  function cancelRead() {
    reader.cancel();
    clearTimeout(retry);
  }
  function pause() {
    cancelRead();
    rankRead?.abort();
  }
  let suspended = false;
  function visibility() {
    if (document.visibilityState === "hidden") {
      suspended = true;
      pause();
    } else if (!ctx.refreshing) refresh();
  }
  document.addEventListener("visibilitychange", visibility);
  const returning = ctx.place.focus;
  /** @param {HTMLElement} container */
  function restore(container) {
    const active = document.activeElement;
    if (!returning?.id || (active && active !== document.body && active.tagName !== "MAIN")) return;
    const focus = Array.from(container.querySelectorAll("button")).find((node) => node.getAttribute("id") === returning.id);
    if (focus) {
      window.scrollTo?.(0, ctx.place.y || 0);
      focus.focus({ preventScroll: true });
      focus.scrollIntoView?.({ block: "nearest", inline: "nearest" });
    }
  }
  on(controls, "keydown", (event) => {
    if (event.key === "Enter" && /** @type {Element} */ (event.target).tagName === "INPUT" && !event.isComposing) {
      event.preventDefault();
      submit();
    }
  });

  function access() {
    const draft = metricSearch(search.input.value, rank.input.value, attempt.input.value);
    return catalogAccess({ ...state, pin: ctx.inspect.current().pin }, page?.generation, draft, pending?.query, Boolean(detail));
  }

  function publish(unchanged = false) {
    onPage?.(page, { ...state.query, page_token: state.pages.at(-1) }, unchanged);
  }

  function reflectScope() {
    const { applied: scope, locked, previous: past } = access();
    results.disabled = locked;
    samples.disabled = locked || past;
    const current = /** @type {HTMLButtonElement | null} */ (previous.querySelector(".sample-current"));
    if (current) current.disabled = locked;
    applied.setAttribute("data-filtered", String(Boolean(state.query.q || state.query.rank || state.query.attempt)));
    applied.replaceChildren();
    if (page && (locked || state.query.q || state.query.rank)) {
      applied.append(h("span", null, "Showing ", h("bdi", null, scope)));
    }
    if (locked) {
      applied.append(h("span", { class: "metric-draft" }, "New filters have not been applied."),
        button("metric-revert", "Restore filters", () => {
          search.input.value = state.query.q || "";
          rank.input.value = state.query.rank || "";
          attempt.input.value = state.query.attempt || "";
          search.input.focus();
          submit();
        }));
    }
  }
  on(controls, "input", reflectScope);

  function submit() {
    const query = metricSearch(search.input.value, rank.input.value, attempt.input.value);
    if (query.error) {
      cancelRead();
      pending = null;
      reflectScope();
      status.textContent = query.error;
      return;
    }
    return discover(/** @type {CatalogState["query"]} */ (query), []);
  }

  /**
   * @template {Query} Q
   * @param {Q} query
   * @param {string} loading
   * @param {(page: Q extends CatalogQuery ? CatalogPage : SamplePage) => void} done
   * @param {number} [failures]
   * @returns {Promise<void>}
   */
  async function load(query, loading, done, failures = 0) {
    if (!ctx.current() || document.visibilityState === "hidden") return;
    clearTimeout(retry);
    /** @type {Task} */
    const task = { query, resume: () => load(query, loading, done, failures) };
    pending = task;
    reflectScope();
    if (!failures) status.textContent = loading;
    let answer;
    try {
      answer = await reader.load(query, (progress) => {
        if (!query.mode) status.textContent = catalogNotice(/** @type {CatalogPage} */ (progress), 1);
      });
    } catch (failure) {
      const error = /** @type {CatalogError} */ (failure);
      if (!ctx.current() || task !== pending) return;
      if (error.status === 409 && query.mode) {
        state.conflict = catalogFailure(error);
        drawPin();
        return discover(state.query, []);
      }
      task.resume = () => task === pending && load(query, loading, done, failures + 1);
      const delay = catalogRetry(error, failures, Math.random());
      if (delay != null) retry = setTimeout(task.resume, delay);
      status.replaceChildren(h("span", { class: "metric-warning metric-stale" }, catalogFailure(error, page?.at)),
        button("metric-retry", "Retry", task.resume));
      return;
    }
    if (!answer || !ctx.current() || pending !== task) return;
    pending = null;
    if (status.contains(document.activeElement)) apply.focus({ preventScroll: true });
    status.textContent = "";
    if (query.mode && answer.generation === page?.generation) publish(true);
    ctx.redraw(() => done(/** @type {Q extends CatalogQuery ? CatalogPage : SamplePage} */ (answer)));
  }

  /** @param {CatalogState["query"]} query @param {string[]} pages */
  function discover(query, pages) {
    const request = { ...query };
    if (pages.length) request.page_token = pages.at(-1);
    const refresh = page && query === state.query && pages === state.pages;
    return load(request, refresh ? "" : "Reading measurements…", (answer) => {
      const first = !page;
      const samePage = refresh && !answer.restarted;
      if (samePage && page.generation === answer.generation) {
        page.at = Date.now();
        publish(true);
        return;
      }
      state.query = query;
      state.pages = answer.restarted ? [] : pages;
      page = { ...answer, at: Date.now() };
      publish();
      if (access().previous && state.selected) state.selected.pages = [];
      drawList(samePage);
      drawPin();
      if (first) {
        const list = /** @type {HTMLDivElement} */ (results.querySelector(".metric-list"));
        list.scrollTop = state.listTop || 0;
        restore(results);
        if (access().selected && state.selected) readRows(state.selected, state.selected.pages, state.selected.history, true);
      }
    });
  }

  function drawList(keepScroll = true) {
    const { groups } = catalogPage(page);
    const { selected } = access();
    const names = new Set(groups.flatMap((group) => group.entries.map((entry) => entry.entity)).filter(Boolean));
    entities.replaceChildren(...[...names].map((name) => h("option", { value: name })));
    const old = results.querySelector(".metric-list");
    const closed = new Set(Array.from(results.querySelectorAll("details")).filter((fold) => !fold.open)
      .map((fold) => fold.getAttribute("data-fold")));
    const list = h("div", { class: "metric-list" });
    for (const group of groups) {
      const block = h("details", { "data-fold": group.title }, h("summary", null, group.title));
      block.open = !(old ? closed : state.closed)?.has(group.title);
      for (const entry of group.entries) {
        const { item } = entry;
        const props = { class: "metric-key", id: "metric-" + item.id, "data-id": item.id, "data-family": item.family,
          "aria-current": selected === item.id ? "true" : null, title: entry.description };
        const content = [h("span", null, h("bdi", null, entry.name),
          h("small", null, h("bdi", null, entry.source), entry.entity && [" · ", h("bdi", null, entry.entity)], " · ", entry.scope),
          entry.variant && h("small", null, entry.variant), entry.support && h("small", null, entry.support)),
          h("span", null, h("bdi", null, entry.units || "—"), h("small", null, entry.status))];
        if (entry.readable && item.reader === "record") {
          block.append(on(h("button", { ...props, type: "button" }, content), "click", () => readRows(item, [])));
        } else block.append(h("div", { ...props, class: "metric-key metric-refusal" }, content));
      }
      list.append(block);
    }
    results.replaceChildren(h("div", { class: "metric-bar" },
      h("span", { class: "small" }, catalogNotice(page, state.pages.length + 1)),
      pager("metric", state.pages.length, page.next_page_token,
        (direction) => !access().locked && discover(state.query, advance(state.pages, direction, page.next_page_token)))),
    ...page.missing_ranges.map((gap) => h("p", { class: "metric-warning small" }, gapText(gap))), list);
    restorePager(results);
    if (old && keepScroll) list.scrollTop = old.scrollTop;
  }

  /** @param {Pick<RecordDescriptor, "id" | "rank">} item @param {string[]} pages @param {string | null} [history] */
  function readRows(item, pages, history = state.query.attempt, restoring = false) {
    if (access().locked) return;
    const request = sampleQuery(item, page.generation, history);
    if (pages.length) request.page_token = pages.at(-1);
    return load(request, "Reading samples…", (answer) => {
      delete state.conflict;
      state.selected = { id: item.id, rank: item.rank, history: history ?? null, generation: answer.generation,
        description: metricEntry(answer.descriptor).description, at: answer.readAt ?? Date.now(), pages };
      detail = { ...answer, pages, attempt: history ?? null };
      drawList();
      drawSamples();
      if (restoring) {
        /** @type {HTMLDivElement} */ (samples.querySelector(".sample-scroll")).scrollTop = state.tableTop || 0;
        restore(samples);
      }
    });
  }

  /** @param {Measurement} sample */
  function inspect(sample) {
    if (ctx.inspect.ready === false || access().locked || access().previous) return;
    const query = sampleQuery(detail.descriptor, detail.generation, detail.attempt, sample);
    const signal = ctx.inspect.begin(() => pending?.query === query);
    signal.addEventListener("abort", () => {
      if (pending?.query !== query) return;
      cancelRead();
      pending = null;
      status.textContent = "";
    }, { once: true });
    return load(query, "Checking this sample…", (answer) => {
      if (signal.aborted) return;
      const selected = sampleSelection(answer, sample, answer.readAt ?? Date.now());
      if (!selected) return;
      ctx.inspect.choose("pin", { ...selected, run });
      const marked = samples.querySelector(".sample-pin[aria-current]");
      if (marked && marked === document.activeElement) marked.scrollIntoView?.({ block: "nearest", inline: "nearest" });
    });
  }

  function drawPin() {
    const display = access();
    const recoverFocus = samples.contains(document.activeElement) || previous.contains(document.activeElement);
    previous.replaceChildren();
    if (display.conflict) previous.append(h("p", { class: "sample-conflict metric-warning" }, display.conflict));
    if (display.previous) {
      previous.append(h("p", { class: "sample-previous metric-warning" }, display.prior));
      const current = button("metric-current", "Read this series again", () => state.selected && readRows(state.selected, [], state.selected.history));
      current.classList.add("sample-current");
      previous.append(current, button("metric-locate", "Find current evidence", () => search.input.focus()));
    }
    reflectScope();
    const pins = Array.from(/** @type {NodeListOf<HTMLButtonElement>} */ (samples.querySelectorAll(".sample-pin")));
    if (recoverFocus && !display.locked) {
      if (display.previous) /** @type {HTMLButtonElement} */ (previous.querySelector(".sample-current")).focus();
      else if (!samples.contains(document.activeElement)) {
        const first = pins.find((pin) => !pin.hasAttribute("disabled"));
        /** @type {HTMLElement} */ (first || samples.querySelector("h3")).focus();
      }
    }
    for (const button of pins) {
      const current = button.getAttribute("id") === "point-" + detail.id + "-" + display.marker;
      if (current) button.setAttribute("aria-current", "true");
      else button.removeAttribute("aria-current");
      button.textContent = current ? "Pinned" : "Pin";
    }
    picked.replaceChildren();
    const pin = ctx.inspect.current().pin;
    if (!pin?.id || pin.position == null) return;
    if (display.historical && !pin.stale) {
      ctx.inspect.choose("invalidate");
      return;
    }
    picked.append(h("div", { class: "pin-value" }, h("span", {
      class: display.historical ? "metric-history" : "metric-selection", "data-seq": pin.sample.seq },
      display.pinLabel && display.pinLabel + " · ", h("strong", null, pin.value), " · ", pin.position,
      h("small", null, pin.text)), disclosure(pin.expansion)), button("metric-release", "Dismiss", () => {
      ctx.inspect.choose("dismiss");
      search.input.focus();
    }));
  }

  let prior = ctx.inspect.current().pin;
  ctx.inspect.watch(({ pin }) => {
    if (pin === prior) return;
    prior = pin;
    if (page) drawPin();
  });
  on(picked, "keydown", (event) => {
    if (event.key === "Escape") {
      ctx.inspect.choose("dismiss");
      search.input.focus();
    }
  });

  function drawSamples() {
    const { descriptor, pages, next_page_token: next } = detail;
    const entry = metricEntry(descriptor);
    const optimizer = optimizerCatalog(descriptor);
    const source = detail;
    const body = h("tbody");
    for (const { sample, key, value, expansion, context, canPin, probe } of sampleRows(detail.items, descriptor)) {
      const record = probe?.codes ? ["Outcome code ", probe.codes.outcome, h("small", null, "Cause code ", probe.codes.cause)] :
        [h("bdi", null, probe?.value ?? value), disclosure(expansion)];
      const cell = h("td", { class: "sample-value" }, record, context && h("small", null, context));
      if (probe) {
        body.append(h("tr", null, probePosition(probe.observed, "Order", probe.order),
          probePosition(sample.step, "Ordinal", sample.ordinal), cell));
        continue;
      }
      if (optimizer) {
        body.append(h("tr", null, h("td", null, sample.step), h("td", null, sample.ordinal ?? "—"), cell));
        continue;
      }
      const pin = on(h("button", { type: "button", class: "sample-pin", id: "point-" + detail.id + "-" + key, "data-seq": sample.seq,
        disabled: !canPin }, "Pin"),
      "click", () => detail === source && canPin && inspect(sample));
      const row = h("tr");
      /** @param {boolean} pointer */
      const preview = (pointer) => {
        if (detail !== source || access().locked || access().previous || !canPin || !state.selected) return;
        const selection = sampleSelection(detail, sample, state.selected.at);
        if (!selection) return;
        const point = { ...selection, run };
        if (pointer) ctx.inspect.hover(point);
        else ctx.inspect.choose("preview", point);
      };
      on(row, "pointerenter", () => preview(true));
      on(pin, "focus", () => preview(false));
      on(pin, "keydown", (event) => {
        if (event.key === "Escape") ctx.inspect.choose("escape");
      });
      row.append(h("td", null, sample.step), h("td", null, sample.seq ?? "—"),
        h("td", null, sample.ordinal ?? "—"), cell, h("td", null, pin));
      body.append(row);
    }
    const comparison = optimizer ? null : comparisonSeries(detail);
    const compare = comparison && button("compare-series", "Compare on incident", () => {
      if (detail !== source || access().locked || access().previous) return;
      ctx.inspect.peer = comparing() ? null : comparison;
      showComparison();
    });
    const comparing = () => comparison && ctx.inspect.peer?.id === comparison.id && ctx.inspect.peer.generation === comparison.generation;
    function showComparison() {
      if (!compare) return;
      compare.setAttribute("aria-pressed", String(comparing()));
      compare.textContent = comparing() ? "Remove from incident" : "Compare on incident";
    }
    if (comparison) showComparison();
    const columns = optimizer ? ["Attached", "Ordinal", "Record"] : entry.probe ? ["Observed", "Attached", "Record"] : ["Step", "Seq", "Ordinal", "Value", "Inspect"];
    const title = optimizer ? "Optimizer attachments" : entry.probe ? "Raw probe records" : "Recorded samples";
    const note = optimizer ? [h("p", { class: "small" }, "Attachment and observation steps may differ. ",
      h("a", { href: routeHash({ view: "model", run }) }, "Inspect observed updates in Parameters and updates."))] : entry.probe ? [h("p", { class: "small" }, "Sorted by attachment. The probe may report a different step. Raw records cannot be pinned.")] : [];
    samples.replaceChildren(h("h3", { tabindex: "-1" }, title), ...note,
    h("p", { class: "small soft" }, metricDetails(entry)),
    h("div", { class: "metric-bar" }, h("span", { class: "small" }, sampleNotice(detail, pages.length + 1)),
      compare,
      pager("samples", pages.length, next,
        (direction) => !access().previous && readRows(descriptor, advance(pages, direction, next), detail.attempt))),
    h("div", { class: "sample-scroll", tabindex: optimizer || entry.probe ? "0" : null }, h("table", { "aria-label": title },
      h("thead", null, h("tr", null, columns.map((text) => h("th", { scope: "col" }, text)))), body)));
    restorePager(samples);
    drawPin();
  }

  ctx.onTeardown(() => {
    pause();
    document.removeEventListener?.("visibilitychange", visibility);
    state.tableTop = samples.querySelector(".sample-scroll")?.scrollTop;
    state.listTop = results.querySelector(".metric-list")?.scrollTop;
    state.closed = new Set(Array.from(results.querySelectorAll("details"))
      .filter((fold) => !fold.open).map((fold) => fold.getAttribute("data-fold")));
  });
  function refresh() {
    if (suspended && document.visibilityState !== "hidden") {
      suspended = false;
      return pending ? pending.resume() : discover(state.query, state.pages);
    }
    if (!pending && !access().locked) return discover(state.query, state.pages);
  }
  return { element, refresh };
}
