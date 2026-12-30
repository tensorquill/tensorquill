import { deviceScope } from "../logic/device-view.js";
import { devicePanel } from "./devices.js";
import { hostScope } from "../logic/host-view.js";
import { hostPanel } from "./host.js";
import { rankDestination } from "../logic/ranks.js";
import { apiPath, queryPath, read, ReadFailure } from "../api.js";
import { h, on } from "../dom.js";
import {
  atLastStatus, attemptText, attemptTitle, formatStep, heardAt, hostAliases, isLive, knownRanks, lastKnown, moreFailedText, neverConnected, rankColumns, rankMark, rankNotes, ranksHeadline, rankStateText, readsAgain, routeHash,
  needsRunState, rankReading, readStatus, statusNotReadSentence, unwatched, unwatchedLine,
} from "../logic.js";
import { oldByClock, statusOld } from "../run-data.js";
import { drawAge, failed, freshness, liveDot, loading, markLastKnown, markShape, redrawAgesIn, unchanged } from "./common.js";

/** @import { AreaRoute, Context, RanksData, Stale } from "../../../types/app" */
/** @import { Rank, RanksPage, RunStatus, StatusRank } from "../../../types/api" */
/** @typedef {ReturnType<typeof lastKnown>} Known */

const PAGE = 100;
/** @type {WeakMap<HTMLElement, ReturnType<typeof devicePanel>>} */
const devices = new WeakMap();
/** @type {WeakMap<HTMLElement, ReturnType<typeof hostPanel>>} */
const hostPanels = new WeakMap();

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
    if (lastDrawn?.target === target) lastDrawn = null;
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
  const old = statusOld(route.run, status, source?.state);
  /** @type {RanksData} */
  const model = { ...listed, source, status, notRead, old, byClock: oldByClock(route.run) };
  ctx.workspace?.(model);
  if (ctx.inspect && !hostPanels.has(target)) {
    const { current, onTeardown, place, inspect, random } = ctx;
    hostPanels.set(target, hostPanel(route.run, { current, onTeardown, place, inspect, random }));
  }
  const observed = rankReading(model);
  if (ctx.inspect && !devices.has(target)) {
    const { current, onTeardown, place, inspect, random } = ctx;
    devices.set(target, devicePanel(route.run, { current, onTeardown, place, inspect, random }));
  }
  devices.get(target)?.refresh(...deviceScope(model, goesOn(model, observed), observed));
  hostPanels.get(target)?.refresh(hostScope(model, goesOn(model, observed), observed));
  const shown = observed.status;
  const statusShown = shown?.ranks.map((rank) => [rank.rank, rank.attempt, rank.state, rank.last_step, rankNotes(rank)]);
  if (unchanged(target, "ranks/" + route.run, [listed, statusShown, shown?.world_size, observed.conflict, neverConnected(shown), goesOn(model, observed), unwatchedLine(shown, old), notRead]) && again && lastDrawn) {
    Object.assign(lastDrawn.model, model);
    redrawAgesIn(target, new Map((shown?.ranks || []).map((rank) => [String(rank.rank), heardAt(rank, shown)])));
    ctx.read(goesOn(model, observed));
    return;
  }
  ctx.redraw(() => draw(target, model, route, null, ctx));
  if (!again && route.rank != null && !ctx.place?.focus && document.activeElement === document.body) {
    const selected = /** @type {HTMLElement | null} */ (target.querySelector(".rank-row[aria-current]"));
    selected?.focus({ preventScroll: true });
    selected?.scrollIntoView?.({ block: "center" });
  }
  ctx.read(goesOn(model, observed));
}

/** @param {ReturnType<typeof rankReading>} observed */
function anyLive(observed) {
  return knownRanks(observed.ranks, observed.status).some((rank) => isLive(rank.state));
}

/** @param {RanksData} model @param {ReturnType<typeof rankReading>} observed */
function goesOn(model, observed) {
  return observed.retry || anyLive(observed) || readsAgain(observed.state, observed.status, model.byClock);
}

/** @type {{target: HTMLElement, model: RanksData, route: AreaRoute} | null} */
let lastDrawn = null;

/** @param {HTMLElement} target @param {RanksData} model @param {AreaRoute} route @param {Stale | null} stale @param {Context} [ctx] */
export function draw(target, model, route, stale, ctx) {
  lastDrawn = { target, model, route };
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
  /** @param {ReturnType<typeof rankReading>} current */
  const drawList = (current) => {
    const { ranks, status } = current;
    const statusRanks = new Map((status && Array.isArray(status.ranks) ? status.ranks : []).map((rank) => [rank.rank, rank]));
    headline.textContent = known.lead(conflict || atLastStatus(status, old, ranksHeadline(ranks, status, Boolean(model.token), model.notRead)));
    const furthest = Math.max(0, ...ranks.map((rank) => (typeof rank.last_step === "number" ? rank.last_step : 0)));
    const heads = rankColumns(ranks);
    const hosts = heads.includes("Host") ? hostAliases(ranks) : null;
    list.classList.toggle("no-host", !hosts);
    hostNote.textContent = hosts ? "" : "Host not given by any rank.";
    const selected = rankDestination(ranks, route.rank, model.token);
    destination.textContent = selected?.text ?? "";
    destination.hidden = !selected;
    list.replaceChildren(
      h("div", { class: "rank-row rank-head", role: "row" }, heads.map((text) => h("span", { role: "columnheader" }, text))),
      ...ranks.map((rank) => row(rank, statusRanks.get(rank.rank), furthest, status, hosts, known, past, rank === selected?.item)));
  };
  drawList(observed);
  /** @type {(HTMLElement | null)[]} */
  const view = [
    freshness(null, live, "", stale, goesOn(model, observed)),
    headline,
    statusNotReadSentence(model.notRead) ? h("p", { class: "prose" }, statusNotReadSentence(model.notRead)) : null,
    unwatched(status, old) ? h("p", { class: "prose" }, unwatchedLine(status, old)) : null,
    h("p", { class: "prose soft small rank-note" }, "States are the server's, from what it receives: active, starting, paused, silent, unresponsive, reconnecting, lost, finished and capture stopped."),
    destination,
    list,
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
        drawList(expanded);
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
  const panels = [devices.get(target), hostPanels.get(target)].filter(panel => panel != null);
  const summary = panels.length ? target.querySelector(".rank-summary") ?? h("div", { class: "rank-summary" }) : target;
  if (panels.length && !target.contains(summary)) target.replaceChildren(summary, ...panels.map(panel => panel.element));
  summary.replaceChildren(...view.filter((item) => item !== null));
  if (known.stale) {
    for (const panel of panels) panel.stale();
    markLastKnown(summary);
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

/** @param {Rank} rank @param {StatusRank | undefined} watched @param {number} furthest @param {RunStatus | null} status @param {ReadonlyMap<string | null, string> | null} hosts @param {Known} known @param {boolean} past @param {boolean} selected */
function row(rank, watched, furthest, status, hosts, known, past, selected) {
  const state = (watched && watched.state) || rank.state;
  const last = typeof rank.last_step === "number" ? rank.last_step : null;
  const share = last !== null && furthest > 0 ? Math.max(0.004, last / furthest) : last === 0 ? 0.004 : 0;
  const fill = h("span", { class: "bar-fill" + (state === "lost" ? " lost" : isLive(state) && last !== null && last < furthest ? " behind" : "") });
  fill.style.width = (share * 100).toFixed(2) + "%";
  const notes = rankNotes(watched, rank.rank, status);
  return h("div", { class: "rank-row", role: "row", id: "rank-" + rank.rank,
    "aria-current": selected ? "true" : null, tabindex: selected ? "-1" : null },
    h("span", { role: "cell", class: "num" }, "rank " + rank.rank),
    h("span", { role: "cell", class: "rank-state" }, mark(state, known, past), h("span", null, known.fact(rankStateText(state, notes, past)))),
    h("span", { role: "cell", class: "step-bar" }, h("span", { class: "bar-track", "aria-hidden": "true" }, fill),
      h("span", { class: "step-num num" }, last === null ? "none" : formatStep(last))),
    h("span", { role: "cell", class: "soft num attempt", title: attemptTitle(rank.attempt) }, attemptText(rank.attempt)),
    hosts ? h("span", { role: "cell", class: "host code" }, hosts.get(rank.host) || h("span", { class: "soft" }, "not given")) : null,
    drawAge(h("span", { role: "cell", class: "soft" }), rank.rank, heardAt(watched, status)));
}
