import { apiPath, queryPath, read } from "../api.js";
import { h, on } from "../dom.js";
import {
  atLastStatus, attemptText, attemptTitle, formatStep, heardAt, hostAliases, isLive, knownRanks, lastKnown, moreFailedText, neverConnected, rankColumns, rankMark, rankNotes, ranksHeadline, rankStateText, readsAgain, routeHash,
  needsRunState, readStatus, statusNotReadSentence, unwatched, unwatchedLine,
} from "../logic.js";
import { oldByClock, statusOld } from "../run-data.js";
import { drawAge, failed, freshness, liveDot, loading, markLastKnown, markShape, redrawAgesIn, unchanged } from "./common.js";

/** @import { AreaRoute, Context, RanksData, Stale } from "../../../types/app" */
/** @import { Rank, RanksPage, RunStatus, StatusRank } from "../../../types/api" */
/** @typedef {ReturnType<typeof lastKnown>} Known */

const PAGE = 100;

// The listing's first page, and with it the pages that hold the ranks already added to it: a rank's step moves in every page.
/** @param {string} run @param {Context} ctx */
async function readRanks(run, ctx) {
  /** @type {Pick<RanksData, 'ranks' | 'token'>} */
  const listed = { ranks: [], token: null };
  do {
    /** @type {RanksPage} */
    const page = await read(ranksPath(run, listed.token), { signal: ctx.signal });
    listed.ranks = listed.ranks.concat(Array.isArray(page.ranks) ? page.ranks : []);
    listed.token = page.next_page_token || null;
  } while (listed.token && ctx.current() && listed.ranks.length < (ctx.place?.ranks ?? 0));
  return listed;
}

/** @param {string} run @param {string | null} token */
function ranksPath(run, token) {
  return queryPath(apiPath("runs", run, "ranks"), "limit=" + PAGE + (token ? "&page_token=" + encodeURIComponent(token) : ""));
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
  let state;
  try {
    let answered;
    [listed, answered] = await Promise.all([
      readRanks(route.run, ctx),
      read(apiPath("runs", route.run, "status"), { missing: true, signal: ctx.signal }),
    ]);
    ({ status, notRead } = readStatus(answered));
    if (ctx.current() && needsRunState(status)) state = (await read(apiPath("runs", route.run), { signal: ctx.signal })).state;
  } catch (error) {
    if (ctx.current() && !again) failed(target, "The ranks of run " + route.run + " could not be read.", error);
    ctx.failedRead(error);
    return;
  }
  if (!ctx.current()) return;
  /** @type {RanksData} */
  const model = { ...listed, status, notRead, old: statusOld(route.run, status, state), byClock: oldByClock(route.run) };
  ctx.workspace?.(model);
  const statusShown = status && Array.isArray(status.ranks) ? status.ranks.map((rank) => [rank.rank, rank.state, rank.last_step, rankNotes(rank)]) : null;
  if (unchanged(target, "ranks/" + route.run, [listed, statusShown, status?.world_size, neverConnected(status), goesOn(model), unwatchedLine(status, model.old), notRead]) && again && lastDrawn) {
    lastDrawn.model.status = status;
    redrawAgesIn(target, new Map(((status && status.ranks) || []).map((rank) => [String(rank.rank), heardAt(rank, status)])));
    ctx.read(goesOn(model));
    return;
  }
  ctx.redraw(() => draw(target, model, route, null, ctx));
  ctx.read(goesOn(model));
}

/** @param {RanksData} model */
function anyLive(model) {
  return knownRanks(model.ranks, model.status).some((rank) => isLive(rank.state));
}

/** @param {RanksData} model */
function goesOn(model) {
  return anyLive(model) || readsAgain(model.status && model.status.summary, model.status, model.byClock);
}

/** @type {{target: HTMLElement, model: RanksData, route: AreaRoute} | null} */
let lastDrawn = null;

/** @param {HTMLElement} target @param {RanksData} model @param {AreaRoute} route @param {Stale | null} stale @param {Context} [ctx] */
export function draw(target, model, route, stale, ctx) {
  lastDrawn = { target, model, route };
  const known = lastKnown(stale, Date.now());
  const { status, old } = model;
  const past = unwatched(status, old);
  const live = known.live(!past && anyLive(model));
  const headline = h("h1", { class: "headline" });
  const list = h("div", { class: "rank-list", role: "table", "aria-label": "Ranks" });
  const hostNote = h("p", { class: "soft small host-note" });
  const drawList = () => {
    // The status of the last read, which may have found the same and drawn only the ages again.
    const { ranks, status } = model;
    const statusRanks = new Map((status && Array.isArray(status.ranks) ? status.ranks : []).map((rank) => [rank.rank, rank]));
    headline.textContent = known.lead(atLastStatus(status, old, ranksHeadline(ranks, status, Boolean(model.token), model.notRead)));
    const furthest = Math.max(0, ...ranks.map((rank) => (typeof rank.last_step === "number" ? rank.last_step : 0)));
    const heads = rankColumns(ranks);
    const hosts = heads.includes("Host") ? hostAliases(ranks) : null;
    list.classList.toggle("no-host", !hosts);
    hostNote.textContent = hosts ? "" : "Host not given by any rank.";
    list.replaceChildren(
      h("div", { class: "rank-row rank-head", role: "row" }, heads.map((text) => h("span", { role: "columnheader" }, text))),
      ...ranks.map((rank) => row(rank, statusRanks.get(rank.rank), furthest, status, hosts, known, past)));
  };
  drawList();
  /** @type {(HTMLElement | null)[]} */
  const view = [
    freshness(null, live, "", stale, goesOn(model)),
    headline,
    statusNotReadSentence(model.notRead) ? h("p", { class: "prose" }, statusNotReadSentence(model.notRead)) : null,
    past ? h("p", { class: "prose" }, unwatchedLine(status, old)) : null,
    h("p", { class: "prose soft small rank-note" }, "States are the server's, from what it receives: active, starting, paused, silent, unresponsive, reconnecting, lost, finished and capture stopped."),
    list,
    hostNote,
  ];
  if (model.token && !known.stale) {
    const more = h("button", { type: "button", id: "more-ranks", class: "more" }, "Show more ranks");
    on(more, "click", async () => {
      more.disabled = true;
      more.textContent = "Reading more ranks ...";
      try {
        /** @type {RanksPage} */
        const next = await read(ranksPath(route.run, model.token), { signal: ctx?.signal });
        if (!target.contains(more) || (ctx && !ctx.current())) return;
        model.ranks = model.ranks.concat(Array.isArray(next.ranks) ? next.ranks : []);
        model.token = next.next_page_token || null;
        if (ctx?.place) ctx.place.ranks = model.ranks.length;
        ctx?.workspace?.(model);
        drawList();
        if (!model.token) more.remove();
        more.textContent = "Show more ranks";
      } catch (error) {
        more.textContent = moreFailedText("ranks", /** @type {Parameters<typeof moreFailedText>[1]} */ (error));
      }
      more.disabled = false;
    });
    view.push(more);
  }
  target.replaceChildren(...view.filter((item) => item !== null));
  if (known.stale) markLastKnown(target);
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

/** @param {Rank} rank @param {StatusRank | undefined} watched @param {number} furthest @param {RunStatus | null} status @param {ReadonlyMap<string | null, string> | null} hosts @param {Known} known @param {boolean} past */
function row(rank, watched, furthest, status, hosts, known, past) {
  const state = (watched && watched.state) || rank.state;
  const last = typeof rank.last_step === "number" ? rank.last_step : null;
  const share = last !== null && furthest > 0 ? Math.max(0.004, last / furthest) : last === 0 ? 0.004 : 0;
  const fill = h("span", { class: "bar-fill" + (state === "lost" ? " lost" : isLive(state) && last !== null && last < furthest ? " behind" : "") });
  fill.style.width = (share * 100).toFixed(2) + "%";
  const notes = rankNotes(watched, rank.rank, status);
  return h("div", { class: "rank-row", role: "row" },
    h("span", { role: "cell", class: "num" }, "rank " + rank.rank),
    h("span", { role: "cell", class: "rank-state" }, mark(state, known, past), h("span", null, known.fact(rankStateText(state, notes, past)))),
    h("span", { role: "cell", class: "step-bar" }, h("span", { class: "bar-track", "aria-hidden": "true" }, fill),
      h("span", { class: "step-num num" }, last === null ? "none" : formatStep(last))),
    h("span", { role: "cell", class: "soft num attempt", title: attemptTitle(rank.attempt) }, attemptText(rank.attempt)),
    hosts ? h("span", { role: "cell", class: "host code" }, hosts.get(rank.host) || h("span", { class: "soft" }, "not given")) : null,
    drawAge(h("span", { role: "cell", class: "soft" }), rank.rank, heardAt(watched, status)));
}
