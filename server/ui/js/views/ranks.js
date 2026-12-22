import { apiPath, read } from "../api.js";
import { h, on } from "../dom.js";
import {
  atLastStatus, formatStep, isLive, knownRanks, lastKnown, leftOut, moreFailedText, neverConnected, rankColumns, rankMark, rankNotes, ranksHeadline, rankStateText, readsAgain, routeHash,
  unwatched, unwatchedLine,
} from "../logic.js";
import { oldByClock, statusOld } from "../run-data.js";
import { drawAge, failed, freshness, liveDot, loading, markLastKnown, markShape, redrawAgesIn, unchanged } from "./common.js";

const PAGE = 1000;
let shown = 0;

// The listing's first page, and with it the pages that hold the ranks already added to it: a rank's step moves in every page.
async function readRanks(run) {
  const listed = { ranks: [], token: null };
  do {
    const page = await read(ranksPath(run, listed.token));
    listed.ranks = listed.ranks.concat(Array.isArray(page.ranks) ? page.ranks : []);
    listed.token = page.next_page_token || null;
  } while (listed.token && listed.ranks.length < shown);
  return listed;
}

function ranksPath(run, token) {
  return apiPath("runs", run, "ranks") + "?limit=" + PAGE + (token ? "&page_token=" + encodeURIComponent(token) : "");
}

export async function render(target, route, ctx, again) {
  ctx.crumbs([{ text: "Runs", href: "#/runs" }, { text: route.run, code: true, href: routeHash({ view: "run", run: route.run }), title: route.run },
    { text: "Ranks" }]);
  if (!again && !target.childElementCount) loading(target, "Reading the ranks of run " + route.run + " ...");
  if (!again) shown = 0;
  let listed;
  let status;
  try {
    [listed, status] = await Promise.all([
      readRanks(route.run),
      read(apiPath("runs", route.run, "status"), { missing: true }),
    ]);
  } catch (error) {
    if (ctx.current() && !again) failed(target, "The ranks of run " + route.run + " could not be read.", error);
    ctx.failedRead(error);
    return;
  }
  if (!ctx.current()) return;
  const model = { ...listed, status, old: statusOld(route.run, status), byClock: oldByClock(route.run) };
  const statusShown = status && Array.isArray(status.ranks) ? status.ranks.map((rank) => [rank.rank, rank.state, rank.last_step, rankNotes(rank)]) : null;
  if (unchanged(target, "ranks/" + route.run, [listed, statusShown, status?.world_size, neverConnected(status), goesOn(model), unwatchedLine(status, model.old)]) && again) {
    lastDrawn.model.status = status;
    redrawAgesIn(target, new Map(((status && status.ranks) || []).map((rank) => [String(rank.rank), heardAt(rank, status)])));
    ctx.read(goesOn(model));
    return;
  }
  draw(target, model, route, null);
  ctx.read(goesOn(model));
}

function heardAt(watched, status) {
  return watched && typeof watched.seconds_since_progress === "number" && typeof status.written_at_ms === "number"
    ? status.written_at_ms - watched.seconds_since_progress * 1000 : null;
}

function anyLive(model) {
  return knownRanks(model.ranks, model.status).some((rank) => isLive(rank.state));
}

function goesOn(model) {
  return anyLive(model) || readsAgain(model.status && model.status.summary, model.status, model.byClock);
}

let lastDrawn = null;

export function draw(target, model, route, stale) {
  lastDrawn = { model, route };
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
    headline.textContent = known.lead(atLastStatus(status, old, ranksHeadline(ranks, status, Boolean(model.token))));
    const furthest = Math.max(0, ...ranks.map((rank) => (typeof rank.last_step === "number" ? rank.last_step : 0)));
    const heads = rankColumns(ranks);
    const hosts = heads.includes("Host");
    list.classList.toggle("no-host", !hosts);
    hostNote.textContent = hosts ? "" : "Host not given by any rank.";
    list.replaceChildren(
      h("div", { class: "rank-row rank-head", role: "row" }, heads.map((text) => h("span", { role: "columnheader" }, text))),
      ...ranks.map((rank) => row(rank, statusRanks.get(rank.rank), furthest, status, hosts, known, past)));
  };
  drawList();
  const view = [
    freshness(null, live, "", stale, goesOn(model)),
    headline,
    past ? h("p", { class: "prose" }, unwatchedLine(status, old)) : null,
    h("p", { class: "prose soft small rank-note" }, "States are the server's, from what it receives: active, starting, paused, silent, unresponsive, reconnecting, lost, finished and capture stopped."),
    list,
    hostNote,
  ];
  if (model.token && !known.stale) {
    const more = h("button", { type: "button", class: "more" }, "Show more ranks");
    on(more, "click", async () => {
      more.disabled = true;
      more.textContent = "Reading more ranks ...";
      try {
        const next = await read(ranksPath(route.run, model.token));
        model.ranks = model.ranks.concat(Array.isArray(next.ranks) ? next.ranks : []);
        model.token = next.next_page_token || null;
        shown = model.ranks.length;
        drawList();
        if (!model.token) more.remove();
        more.textContent = "Show more ranks";
      } catch (error) {
        more.textContent = moreFailedText("ranks", error);
      }
      more.disabled = false;
    });
    view.push(more);
  }
  target.replaceChildren(...view.filter(Boolean));
  if (known.stale) markLastKnown(target);
}

export function stale(target, info) {
  if (lastDrawn) draw(target, lastDrawn.model, lastDrawn.route, info);
}

function mark(state, known, past) {
  const kind = rankMark(state, past);
  if (kind === "live") return liveDot(known, true) || markShape(known, "live", null);
  return markShape(known, kind, null);
}

function row(rank, watched, furthest, status, hosts, known, past) {
  const state = (watched && watched.state) || rank.state;
  const last = typeof rank.last_step === "number" ? rank.last_step : null;
  const share = last !== null && furthest > 0 ? Math.max(0.004, last / furthest) : last === 0 ? 0.004 : 0;
  const fill = h("span", { class: "bar-fill" + (state === "lost" ? " lost" : isLive(state) && last !== null && last < furthest ? " behind" : "") });
  fill.style.width = (share * 100).toFixed(2) + "%";
  const attemptText = typeof rank.attempt === "number" && rank.attempt > 1e11
    ? "started " + new Date(rank.attempt).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" })
    : typeof rank.attempt === "number" ? String(rank.attempt) : "unknown";
  const notes = leftOut(rank.rank, Boolean(watched), status) ? ["not of the run's newest job"] : rankNotes(watched);
  return h("div", { class: "rank-row", role: "row" },
    h("span", { role: "cell", class: "num" }, "rank " + rank.rank),
    h("span", { role: "cell", class: "rank-state" }, mark(state, known, past), h("span", null, known.fact(rankStateText(state, notes, past)))),
    h("span", { role: "cell", class: "step-bar" }, h("span", { class: "bar-track", "aria-hidden": "true" }, fill),
      h("span", { class: "step-num num" }, last === null ? "none" : formatStep(last))),
    h("span", { role: "cell", class: "soft num attempt", title: typeof rank.attempt === "number" ? "Attempt " + rank.attempt + (rank.attempt > 1e11 ? ", started " + new Date(rank.attempt).toLocaleString() : "") : null }, attemptText),
    hosts ? h("span", { role: "cell", class: "host code" }, typeof rank.host === "string" && rank.host ? rank.host : h("span", { class: "soft" }, "not given")) : null,
    drawAge(h("span", { role: "cell", class: "soft" }), rank.rank, heardAt(watched, status)));
}
