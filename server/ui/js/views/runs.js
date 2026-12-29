import { apiPath, limited, read } from "../api.js";
import { command, h, on, SHAPE_WORDS } from "../dom.js";
import {
  admitRuns, checkedParts, CLASSES, comparisonChanged, countsByClass, firstStored, formatStep, incidentEvidence, joinRanks, listedEntry, listingModel, matchingRuns, listedStatus, listingChanged, LISTING_MS, mergeIncidents, moreFailedText, displayStatus, reportsAsked, roundingLines, routeHash,
  reportMatches, retryDelay, rowChanged, stepsChanged, thresholdsChanged,
} from "../logic.js";
import { miniRibbon } from "../ribbon.js";
import { firstRows, statusOld } from "../run-data.js";
import { POLL_MS } from "../shell.js";
import { breakable, drawAge, failed, freshness, liveDot, loading, markLastKnown, markShape, readsOn, redrawAgesIn, retimeLastKnownIn, unchanged, waitingForJudge } from "./common.js";

const PAGE = 100;
// The most runs that one answer lists.
const MOST = 1000;
const details = new Map();
// The runs shown, the token of those that follow them, and how many "Show 100 more" asked for beside the first page.
let pages = { runs: [], token: null, more: 0 };
let failedListings = 0;

// A read that began before the newest failed listing is the older one whenever it is answered: it is not drawn,
// so that the trouble shown and its retry stay.
function failureSince() {
  const before = failedListings;
  return () => before !== failedListings;
}

function runsPath(limit, token) {
  return apiPath("runs") + "?limit=" + Math.min(MOST, limit) + (token ? "&page_token=" + encodeURIComponent(token) : "");
}

// As many runs as are shown, listed again in one answer where it holds them all: a run whose status is written between two answers moves
// to the front and is in neither.
async function listRuns(requested) {
  let listing = { runs: [] };
  const limit = PAGE + requested.more;
  let token = null;
  let listedAt;
  let reads = 0;
  let withheld = 0;
  do {
    const answer = await read(runsPath(limit - listing.runs.length, token));
    listedAt ??= Date.now();
    reads += 1;
    const rows = Array.isArray(answer.runs) ? answer.runs : [];
    listing = admitRuns(listing.runs, rows);
    withheld += listing.withheld;
    token = answer.next_page_token || null;
    if (rows.length < MOST && listing.runs.length >= requested.runs.length) break;
  } while (pages === requested && token && listing.runs.length < limit && reads < limit / PAGE);
  return { runs: listing.runs, token, listedAt, withheld, changed: listingChanged(requested.runs, listing.seen, token, reads) };
}

export async function render(target, route, ctx, again, pressed = false) {
  ctx.crumbs([{ text: "Runs" }]);
  if (!again) {
    if (!target.childElementCount) loading(target, "Reading the runs ...");
    pages = { runs: [], token: null, more: ctx.list?.more || 0 };
  }
  const requested = pages;
  const overtaken = failureSince();
  let listing;
  try {
    listing = await listRuns(requested);
  } catch (error) {
    if (!ctx.current() || pages !== requested) return;
    failedListings += 1;
    if (pages.asked) pages.more = pages.asked;
    // Its retry reads as the press would have, not as the slow listing.
    if (pressed) pages.pressed = true;
    if (!again) failed(target, "The runs could not be read.", error);
    ctx.failedRead(error);
    return;
  }
  if (!ctx.current() || pages !== requested || overtaken()) return;
  // A refused press's words go with the token they were said of: a listing that showed the store's end drops them.
  pages = { ...listing, more: requested.more, moreFailed: listing.token ? requested.moreFailed : undefined };
  // A listing made while no run was read on is the slow one: it reads a run's details only where its row changed.
  await fill(target, ctx, again && !pressed, !again, again && !pressed && requested.readsOn === false && !requested.pressed);
}

async function fill(target, ctx, again, opening = false, slow = false) {
  const filling = pages;
  const overtaken = failureSince();
  const current = () => ctx.current() && filling === pages && !overtaken();
  if (!again) {
    publish(target, ctx, false, opening);
    // Even while the first details load, a failed expansion can retry this listing.
    if (opening) ctx.read(false, null, pages.listedAt);
  }
  const staged = await readDetails(filling.runs, again, current, slow);
  if (!current()) return;
  for (const [id, result] of staged) details.set(id, result);
  publish(target, ctx, again, false);
  ctx.read(pages.readsOn, LISTING_MS, pages.listedAt);
}

function publish(target, ctx, again, opening) {
  const { token, changed, withheld, runs, listedAt } = pages;
  const entries = runs.map((run) => {
    const entry = listedEntry(run, details.get(run.run_id));
    const { status, summary, pending } = entry.kept || {};
    const old = status && statusOld(run.run_id, listedStatus(run, status), run.state);
    const reading = !opening && readsOn(run.run_id, run.state, status, joinRanks(summary?.ranks, status), again, pending || entry.conflict);
    return { ...entry, old, reading };
  });
  pages.readsOn = opening ? null : changed || !runs.length || entries.some((entry) => entry.reading || entry.failure);
  ctx.redraw(() => draw(target, ctx, { entries, token, changed, withheld, listedAt, readsOn: pages.readsOn }, null, again));
}

// Whether a run whose latest read failed has waited as long as the shell waits after a failed read of its own.
function waited(run) {
  const { failed } = details.get(run.run_id) || {};
  return !failed || Date.now() - failed.at >= retryDelay(failed.tries, POLL_MS);
}

async function readDetails(runs, again, current, slow) {
  const staged = new Map();
  const tasks = runs
    .filter((run) => !again || waited(run))
    .filter((run) => {
      const kept = details.get(run.run_id);
      return !kept || kept.failed || (kept.pending && (!again || waitingForJudge(run.run_id))) ||
        rowChanged(run, kept) || (!slow && Date.now() - (kept.at || 0) > 60000);
    })
    .map((run) => async () => {
      if (!current()) return;
      try {
        const result = await readRun(run);
        if (current()) staged.set(run.run_id, result);
      } catch (error) {
        if (!current()) return;
        const before = details.get(run.run_id) || {};
        const tries = again && before.failed ? before.failed.tries + 1 : 1;
        staged.set(run.run_id, Object.assign({}, before, { failed: { error, at: Date.now(), tries } }));
      }
    });
  await limited(tasks, 3);
  return staged;
}

async function readRun(run) {
  const id = run.run_id;
  const [summary, answered, listed] = await Promise.all([
    read(apiPath("runs", id)),
    read(apiPath("runs", id, "status"), { missing: true }),
    read(apiPath("runs", id, "incidents")),
  ]);
  const { status, notRead } = displayStatus(answered);
  const incidents = mergeIncidents(listed && Array.isArray(listed.incidents) ? listed.incidents : [], status,
    (summary.ranks || []).map((rank) => ({ ...rank.report, rank: rank.rank })));
  // With no listed step the capture can still have ended, even if a row read would fail.
  const starts = run.last_step == null ? [] : await firstRows(id, summary.ranks, incidents);
  const ranks = joinRanks(summary.ranks, status);
  const kept = {
    stepsChanged: stepsChanged(summary, status, ranks, run),
    written: run.status_written_ms,
    last: run.last_step,
    counts: run.incidents,
    summary,
    status,
    notRead,
    incidents,
    first: firstStored(starts, []),
    starts,
    at: Date.now(),
    failed: null,
  };
  const reports = [];
  const summaries = new Map((summary.ranks || []).map(({ rank, report }) => [rank, report]));
  let pending = kept.stepsChanged || comparisonChanged(summary, status, ranks);
  for (const rank of reportsAsked(run, kept)) {
    const report = await read(apiPath("runs", id, "ranks", rank, "report"));
    if (!reportMatches(report, summaries.get(rank), rank)) {
      pending = true;
      break;
    }
    reports.push({ rank, ...report });
    if (checkedParts(reports.slice(-1), [], status).outdated) break;
  }
  const changed = thresholdsChanged(ranks, reports);
  const evidence = incidentEvidence(listed, summary, status, reports);
  const result = { ...kept, incidents: evidence.incidents, pending: pending || evidence.pending || changed,
    stepsChanged: kept.stepsChanged || changed, parts: checkedParts(reports, evidence.incidents, status) };
  if (listedEntry(run, result).conflict) result.pending = true;
  return result;
}

const published = new WeakMap();

function roundingPanel() {
  const input = h("input", { type: "file", accept: ".json,application/json" });
  const output = h("div", { "aria-live": "polite" });
  let selection = 0;
  on(input, "change", async () => {
    const current = ++selection;
    output.replaceChildren();
    const file = input.files[0];
    if (!file) return;
    let report;
    try {
      if (file.size <= 2 * 1024 * 1024) report = JSON.parse(await file.text());
    } catch {
      report = null;
    }
    if (current === selection) {
      output.replaceChildren(...roundingLines(report).map((text) => h("p", { class: "prose", text })));
    }
  });
  return h("details", { class: "raw rounding" },
    h("summary", {}, "Experimental update rounding"),
    h("label", {}, "Open a local JSON report ", input),
    h("p", { class: "prose soft" }, "The file stays in this browser. These samples are separate from run health."),
    output);
}

export function draw(target, ctx, listing, stale, again = false) {
  const model = listingModel(listing, stale, Date.now());
  published.set(target, { ctx, listing, model });
  if (unchanged(target, "runs", model.signature, listing.listedAt) && again) {
    redrawAgesIn(target, new Map(model.rows.map((row) => [row.run.run_id, row.moved])), new Map(model.rows.map((row) => [row.run.run_id, row.readAt])));
    return;
  }
  display(target, ctx, model);
}

function display(target, ctx, model) {
  const { rows, known, token: moreToken, live, note, readsOn, headline, omissions } = model;
  const view = [freshness(null, live, note, known.info, readsOn, readsOn === false, model.listedAt)];
  const rounding = target.querySelector("details.rounding") || roundingPanel();
  if (omissions) view.push(h("p", { class: "withheld" }, omissions));
  if (!rows.length && !omissions) {
    view.push(
      h("h1", { class: "headline" }, "No runs in this store yet."),
      h("p", { class: "prose soft", text: "A run appears here once its records reach the server. Two commands make one: the first records a short run on the CPU, the second starts this page's server with its judge on the folder it writes." }),
      h("div", { class: "commands" },
        command("Record a run (from the repository's sdk folder)", "python examples/seeded_failures.py --case both --toy --out tensorquill-out"),
        command("Serve it, with its judge, on this page", "python -m tensorquill serve --records tensorquill-out --ui")),
    );
    target.replaceChildren(...view, rounding);
    return;
  }
  view.push(h("h1", { class: "headline" }, headline));
  const filter = ctx.list || { query: "" };
  const search = h("input", { type: "search", id: "run-filter", autocomplete: "off", placeholder: "Run ID, name or project" });
  search.value = filter.query;
  const body = h("tbody");
  const matches = h("p", { class: "matches small soft", role: "status" });
  const apply = (source) => {
    filter.query = search.value;
    const filtered = matchingRuns(source, filter.query);
    body.replaceChildren(...filtered.map((row) => rowElement(row, known)));
    if (known.stale) markLastKnown(body);
    retimeLastKnownIn(body, known.info?.lastGood, Date.now());
    matches.textContent = filter.query.trim() ? formatStep(filtered.length) + (omissions ? " matches among visible runs" : " matching runs in the loaded list") : "";
  };
  on(search, "input", () => apply(published.get(target).model.rows));
  apply(rows);
  view.push(h("div", { class: "run-search" }, h("label", { for: "run-filter" }, "Find a run"), search, matches));
  const table = h("table", { class: "runs" },
    h("thead", null, h("tr", null,
      h("th", { scope: "col" }, h("span", { class: "visually-hidden" }, "State")),
      h("th", { scope: "col" }, "Run"),
      h("th", { scope: "col" }, "Steps and incidents"),
      h("th", { scope: "col" }, "Incidents"),
      h("th", { scope: "col", class: "num-cell" }, "Last step"),
      h("th", { scope: "col", class: "num-cell" }, "Ranks"),
      h("th", { scope: "col" }, "Last moved"))),
    body);
  view.push(table);
  if (moreToken && !known.stale) {
    // What a refused press said stays on the button, whichever read draws the list, until it is pressed again.
    const more = h("button", { type: "button", id: "more-runs", class: "more" }, pages.moreFailed || "Show " + PAGE + " more");
    on(more, "click", async () => {
      more.disabled = true;
      more.textContent = "Reading more runs ...";
      const asked = pages.more + PAGE;
      const overtaken = failureSince();
      pages.asked = asked;
      delete pages.moreFailed;
      let next;
      try {
        next = await read(runsPath(PAGE, pages.token));
      } catch (error) {
        if (!ctx.current() || overtaken()) return;
        delete pages.asked;
        more.textContent = moreFailedText("runs", error);
        more.disabled = false;
        // Kept only where it was seen: the button of an earlier drawing is no longer shown.
        if (target.contains(more)) pages.moreFailed = more.textContent;
        return;
      }
      if (!ctx.current() || overtaken()) return;
      try {
        // A press on the button drawn before this one can have added them.
        const accepted = admitRuns(pages.runs, next.runs);
        const withheld = (pages.withheld || 0) + accepted.withheld;
        const { added, runs } = accepted;
        const moreAsked = Math.max(pages.more, asked);
        filter.more = moreAsked;
        // Even a nonempty last page can miss a run that moved ahead of the cursor.
        // Keep the old token and its warning until the expanded listing succeeds.
        if (!next.next_page_token || !added.length) {
          pages = { ...pages, withheld, more: moreAsked, runs };
          await render(target, null, ctx, true, true);
        } else {
          pages = { withheld, runs, listedAt: pages.listedAt, token: next.next_page_token, more: moreAsked, moreFailed: pages.moreFailed };
          await fill(target, ctx, false);
        }
      } catch (error) {
        // Its reads fail inside `render` and `fill`: what comes here is a drawing that threw, which also leaves no poll timed
        // where the press abandoned one, so the shell reads and draws the view again.
        ctx.failedDraw(error);
      }
    });
    view.push(more);
  }
  target.replaceChildren(...view, rounding);
  if (known.stale) markLastKnown(target);
}

function rowElement(row, known) {
  const { run, state, view } = row;
  const counts = countsByClass(view.incidents);
  const href = routeHash({ view: "run", run: run.run_id });
  const sub = row.labels;
  const countCell = h("div", { class: "counts" });
  for (const cls of [...CLASSES, "unknown"]) {
    if (counts[cls] > 0) countCell.append(h("span", { title: SHAPE_WORDS[cls] }, markShape(known, cls, SHAPE_WORDS[cls]), formatStep(counts[cls])));
  }
  if (!countCell.childElementCount) countCell.append(h("span", { class: "soft" }, view.counts));
  const failure = view.note ? h("span", { class: "sub failed-read", "data-last-known": row.readAt }, view.note) : null;
  return h("tr", null,
    h("td", { class: "mark-cell" }, markShape(known, view.mark, view.words)),
    h("td", { class: "run-cell" },
      h("a", { href, class: "code" }, breakable(run.run_id)),
      h("span", { class: "sub" }, liveDot(known, row.live),
        (row.live ? " live" : state ? String(state).replace(/_/g, " ") : "") + (sub ? (state ? ", " : "") + sub : "")),
      row.readAt != null ? h("span", { class: "sub" }, "Details read ",
        drawAge(h("span", { class: "details-age" }), run.run_id, row.readAt)) : null,
      failure),
    h("td", { class: "ribbon-cell" }, view.standing ? miniRibbon({ first: view.first, last: view.last, judged: view.judged, incidents: view.incidents }) : null),
    h("td", { "data-label": "Incidents" }, countCell,
      row.findings.map((text) => h("span", { class: "finding-note small", "data-last-known": row.lastGood }, text))),
    h("td", { class: "num-cell", "data-label": "Last step" }, formatStep(run.last_step)),
    h("td", { class: "num-cell", "data-label": "Ranks" }, formatStep(run.ranks)),
    drawAge(h("td", { class: "moved", "data-label": "Last moved" }), run.run_id, row.moved),
  );
}


export function stale(target, info) {
  const current = published.get(target);
  if (!current) return;
  const model = listingModel(current.listing, info, Date.now());
  published.set(target, { ...current, model });
  display(target, current.ctx, model);
}
