import { deviceScope } from "../logic/device-view.js";
import { devicePanel } from "./devices.js";
import { hostScope } from "../logic/host-view.js";
import { hostPanel } from "./host.js";
import { rankReader, rankReadKey } from "../rank-data.js";
import { rankEvidence, rankJudgeInputs } from "../logic/rank-evidence.js";
import { rankDestination } from "../logic/ranks.js";
import { apiPath, queryPath, read, ReadFailure } from "../api.js";
import { h, on } from "../dom.js";
import {
  atLastStatus, attemptText, attemptTitle, formatNumber, formatStep, hostAliases, isLive, knownRanks, lastKnown, moreFailedText, rankColumns, rankMark, rankStateText, readsAgain, routeHash,
  needsRunState, rankReading, readStatus, statusNotReadSentence, unwatched, unwatchedLine, utcText,
} from "../logic.js";
import { oldByClock, statusOld } from "../run-data.js";
import { drawAge, failed, freshness, liveDot, loading, markLastKnown, markShape, readsOn, redrawAgesIn, unchanged } from "./common.js";

/** @import { AreaRoute, Context, RanksData, Stale } from "../../../types/app" */
/** @import { Rank, RanksPage } from "../../../types/api" */
/** @import { RankEvidence, RankProgress } from "../../../types/ranks" */
/** @import { InspectionPoint } from "../../../types/selection" */
/** @typedef {ReturnType<typeof lastKnown>} Known */
/** @typedef {(point: InspectionPoint) => Promise<void>} Activate */

const PAGE = 100;
/** @type {WeakMap<HTMLElement, ReturnType<typeof devicePanel>>} */
const devices = new WeakMap();
/** @type {WeakMap<HTMLElement, ReturnType<typeof hostPanel>>} */
const hostPanels = new WeakMap();
/** @type {WeakMap<HTMLElement, ReturnType<typeof rankReader>>} */
const readers = new WeakMap();

// The listing's first page, and with it the pages that hold the ranks already added to it: a rank's step moves in every page.
/** @param {string} run @param {Context} ctx */
async function readRanks(run, ctx) {
  /** @type {Pick<RanksData, 'ranks' | 'token'>} */
  const listed = { ranks: [], token: null };
  do {
    const page = await readPage(run, listed.token, ctx.signal);
    listed.ranks = listed.ranks.concat(Array.isArray(page.ranks) ? page.ranks : []);
    listed.token = page.next_page_token || null;
  } while (listed.token && ctx.current() && listed.ranks.length < (ctx.place?.ranks ?? 0));
  return listed;
}

/** @param {string} run @param {string | null} token @param {AbortSignal} [signal] */
async function readPage(run, token, signal) {
  const path = queryPath(apiPath("runs", run, "ranks"), "limit=" + PAGE + (token ? "&page_token=" + encodeURIComponent(token) : ""));
  /** @type {RanksPage} */
  const page = await read(path, { signal });
  if (page.run_id != null && page.run_id !== run) throw new ReadFailure(path, 0);
  return page;
}

/** @param {HTMLElement} target @param {AreaRoute} route @param {Context} ctx @param {boolean} again */
export async function render(target, route, ctx, again) {
  ctx.crumbs([{ text: "Runs", href: "#/runs" }, { text: route.run, code: true, href: routeHash({ view: "run", run: route.run }), title: route.run },
    { text: "Ranks" }]);
  if (!again && !target.childElementCount) ctx.onTeardown?.(() => {
    readers.get(target)?.dispose();
    readers.delete(target);
    if (lastDrawn?.target === target) {
      lastDrawn.close();
      lastDrawn = null;
    }
  });
  if (!again && !target.childElementCount) loading(target, "Reading the ranks of run " + route.run + " ...");
  let listed;
  let status;
  let notRead;
  let source;
  try {
    let answered;
    [listed, answered] = await Promise.all([
      readRanks(route.run, ctx),
      read(apiPath("runs", route.run, "status"), { missing: true, signal: ctx.signal }),
    ]);
    ({ status, notRead } = readStatus(answered));
    if (status?.run_id != null && status.run_id !== route.run) status = null;
    if (ctx.current() && needsRunState(status)) {
      const summary = await read(apiPath("runs", route.run), { signal: ctx.signal });
      if (summary.run_id == null || summary.run_id === route.run) source = { state: summary.state, status_written_ms: summary.status_written_ms };
    }
  } catch (error) {
    if (ctx.current() && !again) failed(target, "The ranks of run " + route.run + " could not be read.", error);
    ctx.failedRead(error);
    return;
  }
  if (!ctx.current()) return;
  const recovering = lastDrawn?.target === target && lastDrawn.stale;
  const old = statusOld(route.run, status, source?.state);
  /** @type {RanksData} */
  const model = { ...listed, source, status, notRead, old, byClock: oldByClock(route.run) };
  ctx.workspace?.(model);
  if (ctx.inspect && !readers.has(target)) readers.set(target, rankReader(route.run));
  if (ctx.inspect && !hostPanels.has(target)) {
    const { current, onTeardown, place, inspect, random, onLocal } = ctx;
    hostPanels.set(target, hostPanel(route.run, { current, onTeardown, place, inspect, random, onLocal }));
  }
  const observed = rankReading(model);
  if (ctx.inspect && !devices.has(target)) {
    const { current, onTeardown, place, inspect, random } = ctx;
    devices.set(target, devicePanel(route.run, { current, onTeardown, place, inspect, random }));
  }
  devices.get(target)?.refresh(...deviceScope(model, goesOn(model, observed), observed));
  hostPanels.get(target)?.refresh(hostScope(model, goesOn(model, observed), observed));
  const shown = observed.status;
  const signature = [rankReadKey(model), observed.conflict, goesOn(model, observed), unwatchedLine(shown, old)];
  if (unchanged(target, "ranks/" + route.run, signature) && again && lastDrawn?.target === target && !lastDrawn.stale) {
    Object.assign(lastDrawn.model, model);
    lastDrawn.refresh();
    const times = new Map(rankEvidence(model).rows.map(row => [String(row.rank), row.heardAt]));
    for (const row of lastDrawn.evidence.rows) row.heardAt = times.get(String(row.rank)) ?? null;
    redrawAgesIn(target, times);
    ctx.read(goesOn(model, observed));
    return;
  }
  ctx.redraw(() => draw(target, model, route, null, ctx, again));
  if (!again && route.rank != null && !ctx.place?.focus && document.activeElement === document.body) {
    const selected = /** @type {HTMLElement | null} */ (target.querySelector(".rank-row[aria-current]"));
    selected?.focus({ preventScroll: true });
    selected?.scrollIntoView?.({ block: "center" });
  }
  if (!recovering || !ctx.inspect) ctx.read(goesOn(model, observed));
}

/** @param {ReturnType<typeof rankReading>} observed */
function anyLive(observed) {
  return knownRanks(observed.ranks, observed.status).some((rank) => isLive(rank.state));
}

/** @param {RanksData} model @param {ReturnType<typeof rankReading>} observed */
function goesOn(model, observed) {
  return observed.retry || anyLive(observed) || readsAgain(observed.state, observed.status, model.byClock);
}

/** @type {{target: HTMLElement, model: RanksData, route: AreaRoute, stale: boolean, evidence: RankEvidence, refresh: () => void, close: () => void} | null} */
let lastDrawn = null;

/** @param {HTMLElement} target @param {RanksData} model @param {AreaRoute} route @param {Stale | null} stale @param {Context} [ctx] @param {boolean} [again] */
export function draw(target, model, route, stale, ctx, again = true) {
  let recovering = lastDrawn?.target === target && lastDrawn.stale;
  lastDrawn?.close();
  const known = lastKnown(stale, Date.now());
  const { old } = model;
  const observed = rankReading(model);
  const { status, conflict } = observed;
  const past = unwatched(status, old) || observed.retry;
  const live = known.live(!past && anyLive(observed));
  const headline = h("h1", { class: "headline" });
  const list = h("div", { class: "rank-list", role: "table", "aria-label": "Ranks" });
  const hostNote = h("p", { class: "soft small host-note" });
  const destination = h("p", { class: "rank-destination", role: "status" });
  const coverage = h("div", { class: "rank-coverage small soft" });
  const details = h("div", { class: "rank-evidence small" });
  const comparisons = target.querySelector(".rank-comparisons .rank-evidence") ?? h("div", { class: "rank-evidence small" });
  const diagnostics = /** @type {HTMLDetailsElement | null} */ (target.querySelector(".rank-diagnostics")) ?? h("details", { class: "rank-diagnostics small" },
    h("summary", null, "Watchdog configuration and intervals"), h("div", { class: "rank-evidence small" }));
  const exact = target.querySelector(".rank-exact") ?? h("label", { class: "rank-exact small" },
    h("input", { type: "checkbox", autocomplete: "off" }), "Exact values");
  const notice = h("p", { class: "small", role: "status" });
  const inspect = ctx?.inspect;
  const reader = inspect && !stale ? readers.get(target) : null;
  const pending = reader ? h("p", { class: "small soft" }, "Reading rank comparisons…") : null;
  let pin = inspect?.current().pin;
  /** @type {Activate} */
  const activate = async point => {
    if (!inspect || !reader || lastDrawn !== viewState || !ctx?.current() || !viewState.evidence.rows.some(row => row.target === point)) return;
    notice.textContent = "Reading rank " + point.rank + " at step " + point.sample.step + "…";
    const result = await reader.pin(inspect, point);
    notice.textContent = result === false ? "Rank update unavailable. Refresh to check again." : "";
  };
  /** @param {string | null} id */
  function focusRank(id) {
    if (!id || Array.from(list.querySelectorAll("button")).some(el => el.getAttribute("id") === id)) return;
    const retained = Array.from(/** @type {NodeListOf<HTMLElement>} */ (list.querySelectorAll(".rank-row")))
      .find(el => "pin-" + el.getAttribute("id") === id);
    retained?.focus({ preventScroll: true });
  }
  /** @type {string | null | undefined} */
  let renderedRows;
  /** @param {RankEvidence} evidence */
  function drawList(evidence) {
    coverage.replaceChildren(...evidence.summary.map(text => h("p", null, text)));
    headline.textContent = known.lead(conflict || atLastStatus(status, old, evidence.headline));
    const stamp = evidence.staleAt;
    const source = stamp == null ? known : lastKnown({ lastGood: null }, Date.now());
    details.replaceChildren(...evidence.notes.map(text => h("p", { class: "soft" }, text)),
      ...(stamp != null ? [h("p", { "data-stale-at": stamp }, "Details read " + utcText(stamp))] : []));
    comparisons.replaceChildren(...evidence.tables.filter(table => !table.diagnostic).map(table => comparison(table, source)));
    if (comparisons.querySelector(".rank-compact")) exact.removeAttribute("hidden");
    else exact.setAttribute("hidden", "");
    if (evidence.configuration) diagnostics.removeAttribute("hidden");
    else diagnostics.setAttribute("hidden", "");
    diagnostics.querySelector(".rank-evidence")?.replaceChildren(h("p", { class: "soft" }, evidence.configuration),
      ...evidence.tables.filter(table => table.diagnostic).map(table => comparison(table, source)));
    // Contact clocks tick in place. An action, however, must always bind to the newest peer proof.
    const actions = reader && evidence.rows.some(row => row.target);
    const key = actions ? null : JSON.stringify([evidence.rows, evidence.missing, evidence.unobserved, model.token],
      (name, value) => name === "heardAt" ? value != null : value);
    if (key && key === renderedRows) return;
    renderedRows = key;
    const { ranks } = rankReading(model);
    const heads = rankColumns(ranks);
    const hosts = heads.includes("Host") ? hostAliases(ranks) : null;
    list.classList.toggle("no-host", !hosts);
    hostNote.textContent = hosts ? "" : "Host not given by any rank.";
    const selected = rankDestination(ranks, route.rank, model.token);
    destination.textContent = selected?.text ?? "";
    destination.hidden = !selected;
    list.classList.toggle("with-actions", !!actions);
    const focused = document.activeElement;
    const button = focused && list.contains(focused) && focused.tagName === "BUTTON" ? focused.getAttribute("id") : null;
    /** @param {number} rank @param {boolean} missing */
    const absent = (rank, missing) => h("div", { class: "rank-row", role: "row" },
      h("span", { role: "cell" }, "rank " + rank),
      h("span", { role: "cell", class: (missing ? "rank-missing" : "rank-unobserved") + " soft", "aria-colspan": heads.length - 1 },
        missing ? "Not connected" : "Not observed yet"));
    const clocks = list.querySelectorAll("[data-age-of]");
    list.replaceChildren(
      h("div", { class: "rank-row rank-head", role: "row" }, heads.map(text => h("span", { role: "columnheader" }, text))),
      ...ranks.map((rank, i) => row(rank, evidence.rows[i], hosts, known, past, rank === selected?.item, reader ? activate : null, clocks[i])),
      ...evidence.missing.map(rank => absent(rank, true)),
      ...evidence.unobserved.map(rank => absent(rank, false)));
    focusRank(button);
  }

  const timing = h("div", null, freshness(null, live, "", stale, goesOn(model, observed)));
  let sequence = 0;
  function refresh() {
    if (!reader || !ctx?.current()) return;
    pin = inspect?.current().pin;
    const request = ++sequence;
    const signal = ctx.signal;
    details.setAttribute("aria-busy", "true");
    for (const action of list.querySelectorAll(".rank-action")) {
      action.setAttribute("aria-disabled", "true");
      action.setAttribute("title", "Checking rank evidence");
    }
    reader.load(model, pin, signal, route.rank).then(evidence => {
      if (evidence === undefined || request !== sequence || !ctx.current() || signal.aborted) return;
      ctx.redraw(() => {
        pending?.remove();
        details.setAttribute("aria-busy", "false");
        notice.textContent = "";
        viewState.evidence = evidence;
        if (evidence.failure) {
          ctx.failedRead(evidence.failure);
          return;
        }
        drawList(evidence);
        const current = rankReading(model);
        const capture = goesOn(model, current);
        const follow = readsOn(route.run, current.state, current.status, rankJudgeInputs(model, evidence), again, evidence.pending) || capture;
        again = true;
        if (recovering || !capture) {
          timing.replaceChildren(freshness(null, live, "", stale, follow));
          ctx.read(follow);
          recovering = false;
        }
      });
    }).catch(error => {
      if (request === sequence && ctx.current() && !signal.aborted) ctx.failedDraw(error);
    });
  }
  const stop = inspect?.watch(state => {
    if (state.pin === pin || !inspect.ready) return;
    ctx?.redraw(() => {
      viewState.evidence = rankEvidence(model);
      drawList(viewState.evidence);
    });
    refresh();
  });
  const viewState = {
    target, model, route, stale: !!stale, refresh,
    evidence: stale && lastDrawn?.target === target ? lastDrawn.evidence : rankEvidence(model),
    close() { ++sequence; stop?.(); reader?.cancel(); },
  };
  lastDrawn = viewState;
  drawList(viewState.evidence);
  refresh();
  /** @type {(HTMLElement | null)[]} */
  const view = [
    h("div", { class: "run-heading" }, headline, timing),
    statusNotReadSentence(model.notRead) ? h("p", { class: "prose" }, statusNotReadSentence(model.notRead)) : null,
    unwatched(status, old) ? h("p", { class: "prose" }, unwatchedLine(status, old)) : null,
    coverage,
    destination,
    list,
    notice,
    hostNote,
  ];
  if (model.token && !known.stale) {
    const more = h("button", { type: "button", id: "more-ranks", class: "more" }, "Show more ranks");
    on(more, "click", async () => {
      const restore = document.activeElement === more;
      const start = model.ranks.length;
      more.disabled = true;
      more.textContent = "Reading more ranks ...";
      try {
        const next = await readPage(route.run, model.token, ctx?.signal);
        if (!target.contains(more) || (ctx && !ctx.current())) return;
        model.ranks = model.ranks.concat(Array.isArray(next.ranks) ? next.ranks : []);
        model.token = next.next_page_token || null;
        if (ctx?.place) ctx.place.ranks = model.ranks.length;
        ctx?.workspace?.(model);
        const retained = restore && (document.activeElement === more || document.activeElement === document.body);
        const restoreFocus = () => {
          if (!retained) return;
          const currentList = target.querySelector(".rank-list");
          const reached = Array.isArray(next.ranks) && next.ranks.some(rank => rank.rank === route.rank);
          const nextRow = /** @type {HTMLElement | null} */ (reached ? currentList?.querySelector(".rank-row[aria-current]") :
            model.token ? target.querySelector(".more") : currentList?.children[start + 1] ?? target.querySelector("h1"));
          if (!nextRow) return;
          if (nextRow.tagName !== "BUTTON") nextRow.setAttribute("tabindex", "-1");
          nextRow.focus();
        };
        const expanded = rankReading(model);
        devices.get(target)?.refresh(...deviceScope(model, goesOn(model, expanded), expanded));
        hostPanels.get(target)?.refresh(hostScope(model, goesOn(model, expanded), expanded));
        if (ctx && (expanded.conflict !== conflict || goesOn(model, expanded) !== goesOn(model, observed))) {
          ctx.redraw(() => draw(target, model, route, stale, ctx));
          restoreFocus();
          ctx.read(goesOn(model, expanded));
          return;
        }
        viewState.evidence = rankEvidence(model);
        drawList(viewState.evidence);
        refresh();
        if (!model.token) more.remove();
        more.disabled = false;
        restoreFocus();
        more.textContent = "Show more ranks";
      } catch (error) {
        more.textContent = moreFailedText("ranks", /** @type {Parameters<typeof moreFailedText>[1]} */ (error));
        more.disabled = false;
        if (restore && more.isConnected && document.activeElement === document.body) more.focus();
      }
    });
    view.push(more);
  }
  view.push(pending, details);
  const panels = [hostPanels.get(target), devices.get(target)].filter(panel => panel != null);
  const summary = panels.length ? target.querySelector(".rank-summary") ?? h("div", { class: "rank-summary" }) : target;
  if (panels.length) {
    const tail = target.querySelector(".rank-comparisons") ?? h("div", { class: "rank-comparisons" });
    if (!target.contains(summary)) target.replaceChildren(summary, ...panels.map(panel => panel.element), tail);
    if (!target.contains(diagnostics)) target.append(diagnostics);
    if (!tail.contains(exact)) tail.append(exact, comparisons);
  } else view.push(h("div", { class: "rank-comparisons" }, exact, comparisons), diagnostics);
  const previous = document.activeElement;
  const action = previous && summary.contains(previous) && previous.classList.contains("rank-action") ? previous.getAttribute("id") : null;
  summary.replaceChildren(...view.filter((item) => item !== null));
  focusRank(action);
  if (known.stale) {
    for (const panel of panels) panel.stale();
    markLastKnown(summary);
    if (panels.length) { markLastKnown(comparisons); markLastKnown(diagnostics); }
  }
}

/** @param {HTMLElement} target @param {Stale} info */
export function stale(target, info) {
  if (lastDrawn?.target === target) draw(target, lastDrawn.model, lastDrawn.route, info);
}

/** @param {Rank['state']} state @param {Known} known @param {boolean} past */
function mark(state, known, past) {
  const kind = rankMark(state, past);
  if (kind === "live") return liveDot(known, true) || markShape(known, "live", null);
  return markShape(known, kind, null);
}

/** @param {RankEvidence["tables"][number]} table @param {Known} known */
function comparison(table, known) {
  const title = known.lead(table.title);
  /** @param {number|string} value */
  function cell(value) {
    if (typeof value !== "number") return h("td", null, value);
    return h("td", { class: "rank-number" }, !table.diagnostic && !Number.isInteger(value) && String(value).length > 10
      ? [h("span", { class: "rank-compact" }, formatNumber(value)), h("span", { class: "rank-full" }, value)]
      : value);
  }
  return h("section", null,
    h("h2", null, title),
    h("table", { class: "plain", "aria-label": title },
      h("thead", null, h("tr", null, table.columns.map(title => h("th", { scope: "col" }, title)))),
      h("tbody", null, table.rows.map(values => h("tr", null, values.map(cell))))));
}

/** @param {Rank} rank @param {RankProgress} progress
 * @param {ReadonlyMap<string | null, string> | null} hosts @param {Known} known @param {boolean} past
 * @param {boolean} selected @param {Activate | null} activate @param {Element | undefined} clock */
function row(rank, progress, hosts, known, past, selected, activate, clock) {
  const { state, stateLabel, statusNotes, attempt } = progress;
  const contact = { role: "cell", class: "soft", "data-label": "Last heard" };
  const point = progress.target;
  let action;
  if (point && activate) {
    const label = (point.origin ? "Inspect step " : "Pin step ") + point.sample.step;
    const button = h("button", { type: "button", class: "rank-action", id: "pin-rank-" + rank.rank, "aria-label": label + " on rank " + rank.rank }, label);
    action = on(button, "click", () => {
      if (button.getAttribute("aria-disabled") !== "true") return activate(point);
    });
  }
  /** @param {number | null} number */
  const step = number => number == null ? "—" : formatStep(number);
  return h("div", { class: "rank-row", role: "row", id: "rank-" + rank.rank,
    "aria-current": selected ? "true" : null, tabindex: "-1" },
    h("span", { role: "cell" }, "rank " + rank.rank),
    h("div", { role: "cell", class: "rank-status" },
      h("span", { class: "rank-state" }, mark(state, known, past), h("span", null, known.fact(stateLabel ?? rankStateText(state, statusNotes, past)))),
      action,
      progress.notes.length ? h("div", { class: "rank-context small soft" }, progress.notes.map(text => h("span", null, text))) : null),
    h("span", { role: "cell", class: "rank-phase", "data-label": "Phase" }, progress.phase),
    h("span", { role: "cell", class: "rank-observed", "data-label": "Observed" }, step(progress.observed)),
    h("span", { role: "cell", class: "step-num", "data-label": "Stored" }, step(progress.stored)),
    h("span", { role: "cell", class: "rank-judged", "data-label": "Judged" }, step(progress.judged)),
    h("span", { role: "cell", class: "rank-lag", "data-label": "Stored lag" }, step(progress.lag)),
    h("span", { role: "cell", class: "soft attempt", "data-label": "Attempt", title: attemptTitle(attempt) }, attemptText(attempt)),
    hosts ? h("span", { role: "cell", class: "host code", "data-label": "Host" }, hosts.get(rank.host) || "not given") : null,
    !progress.current && progress.heardAt != null
      ? h("span", contact, "Previous job · ", drawAge(h("span"), rank.rank, progress.heardAt))
      : drawAge(progress.current && clock || h("span", contact), rank.rank, progress.heardAt));
}
