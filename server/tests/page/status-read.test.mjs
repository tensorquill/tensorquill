// How the page reads a run's progress status (GET /v1/runs/{id}/status, the server's watchdog.json as stored): each field
// only at the type the server writes, by the table and the names of the Python reader (the shared cases of
// sdk/tests/fixtures/status_types/cases.json), what was not read said in one sentence, and nothing the page derives from a
// field it did not read reading as the healthy default.

import { readdirSync, readFileSync } from "node:fs";
import { onOpenPage, runAnswers } from "./open-page.mjs";
import * as L from "../../ui/js/logic.js";

const CASES = JSON.parse(readFileSync(new URL("../../../sdk/tests/fixtures/status_types/cases.json", import.meta.url), "utf8")).cases;
const PLANTED = "/home/someone/private/run-page";
const HEALTHY = "Judged, nothing fired";
const ALL_FINISHED = "2 of 2 ranks finished.";

function check(ok, what) {
  if (!ok) throw new Error(what);
}

function equal(actual, expected, what) {
  if (actual !== expected) throw new Error((what ? what + ": " : "") + "got " + JSON.stringify(actual) + ", wanted " + JSON.stringify(expected));
}

// JSON with the keys of every object sorted, so that two values compare whatever order their keys came in.
function canonical(value) {
  const sorted = (inner) => (Array.isArray(inner) ? inner.map(sorted)
    : inner && typeof inner === "object" ? Object.fromEntries(Object.keys(inner).sort().map((key) => [key, sorted(inner[key])])) : inner);
  return JSON.stringify(sorted(value));
}

function sentence(names) {
  return "Part of this run's status could not be read (" + names.join(", ") + ": not of the type the server writes), so it is not shown.";
}

// A finished run of two ranks in the server's shape, judged whole and compared: undamaged, every view reads it healthy.
function healthy(run) {
  return {
    schema_version: 1, run_id: run, summary: "finished", server_running: true, refresh_seconds: 30, written_at_ms: Date.now(),
    silent_floor_seconds: 120, silent_factor: 10, critical_seconds: 900, start_seconds: 1800, world_size: 2, missing_ranks: [], pauses: {},
    recommended_silent_seconds: null, incidents: [], abandoned: false, restart: [], ranks_compared: [0, 1],
    run_state: { state: "healthy", reasons: [] }, replica: { covers: { 0: [1, 9], 1: [1, 9] } },
    ranks: [0, 1].map((rank) => ({ rank, attempt: 1, last_step: 9, phase: "train", phase_seconds: 1, heartbeat_age_seconds: null,
      seconds_since_progress: 1, work: null, state: "finished", severity: null, stream: "finished" })),
  };
}

// The damage tried: each of these fields of the status, of rank 1's entry, and the nested ones, given each value.
const TOP = ["summary", "server_running", "written_at_ms", "refresh_seconds", "world_size", "missing_ranks", "missing_ranks_omitted",
  "incidents", "abandoned", "run_state", "replica", "ranks", "duplicate_batches", "ranks_compared", "pauses"];
const RANK = ["rank", "state", "last_step", "seconds_since_progress", "heartbeat_age_seconds", "severity", "capture_stopped",
  "liveness_reason", "dropped_row_keys", "refused_batch_keys", "rows_not_newer", "ended", "stack", "phase"];
const NESTED = ["ranks[1]", "run_state.reasons", "run_state.state", "incidents[0]"];
const VALUES = { text: "ordinary words", number: 12, null: null, list: ["ordinary words"], object: { kind: ["ordinary words"], note: "word", state: "word" },
  bool: true, absent: undefined };

function damaged(run, field, value) {
  const status = healthy(run);
  if (TOP.includes(field)) {
    if (value === undefined) delete status[field];
    else status[field] = value;
  } else if (RANK.includes(field)) {
    if (value === undefined) delete status.ranks[1][field];
    else status.ranks[1][field] = value;
  } else if (field === "ranks[1]") status.ranks[1] = value === undefined ? null : value;
  else if (field === "incidents[0]") status.incidents = [value === undefined ? null : value];
  else status.run_state[field.split(".")[1]] = value;
  // As the server sends it: a key whose value is absent is no key.
  return JSON.parse(JSON.stringify(status));
}

// The answers of a run whose status is `status`, listed in the runs list as finished.
function answersWith(run, status) {
  const answers = runAnswers(run, { state: "finished", ranks: [0, 1] });
  return (path) => {
    if (path.startsWith("./v1/runs?")) return { runs: [{ run_id: run, state: "finished", last_step: 9, ranks: 2, status_written_ms: 1000, incidents: {} }], next_page_token: null };
    if (path === "./v1/runs/" + run + "/status") return status;
    return answers(path);
  };
}

// What the three views say of the run: the run view's verdict and the notes under it, whether it failed, the runs list's mark
// and counts, and the ranks view's headline.
async function views(page, run, status) {
  page.serve(answersWith(run, status));
  const opened = await page.open({ view: "run", run }, { polls: false });
  const listing = await page.open({ view: "runs" }, { polls: false });
  const ranks = await page.open({ view: "ranks", run }, { polls: false });
  const mark = listing.main.querySelector(".mark-cell svg");
  return {
    failed: opened.text(".error") + opened.text(".loading") + listing.text(".failed-read") + ranks.text(".error") + ranks.text(".loading"),
    verdict: opened.text(".verdict"),
    notes: opened.text(".under-verdict p"),
    incidents: opened.text(".count").split(" | ")[0],
    page: opened.main.textContent + listing.main.textContent + ranks.main.textContent,
    mark: mark ? mark.getAttribute("aria-label") : null,
    clear: Boolean(listing.main.querySelector(".mark-cell .stroke-clear")),
    counts: listing.text(".counts"),
    headline: ranks.text(".headline"),
    ranksNotes: ranks.text("p.prose"),
  };
}

// The statuses the page's own tests serve through `runAnswers`, of each shape they give it, and any status the page's JSON
// fixtures hold.
function fixtureStatuses() {
  const options = [{}, { state: "finished" }, { state: "finished", ranks: [0, 1] }, { ranks: [0, 2], last: 40, attempt: 1766620000000 },
    { entry: { lines_skipped: 50 } }, { entry: { dropped_rows: 5, dropped_row_keys: { step: 5 } } },
    { entry: { refused_batches: 1, refused_batch_keys: { step: 1 } } }, { entry: { rows_not_newer: 25, late_steps_confirmed: 2 } },
    { entry: { ended: { state: "closed", outcome: "raised", exception: "RuntimeError" } } },
    { entry: { capture_stopped: { reason: "sink_error", seconds: 3, step: 5 } } },
    { state: "finished", runState: "unknown", reasons: [{ code: "status_summary", state: "unknown", detail: "the server's status says \"degraded\"" }],
      status: { summary: "degraded", world_size: 4, missing_ranks: [1, 3], incidents: [{ kind: "rank_silent", class: "observation", severity: "warning",
        step: 9, ranks: [], missing_ranks: [1, 3], world_size: 4, assessment: "ranks_never_connected" }] } },
    { status: { summary: "stalled", incidents: [{ kind: "job_stalled", class: "observation", step: 9, ranks: [{ rank: 0, state: "silent" }] }] } },
    { runState: "unhealthy", reasons: [{ code: "incidents", state: "unhealthy", detail: "1 incident" }] },
    { status: { world_size: 1, missing_ranks_omitted: 3, abandoned: true, server_running: false, refresh_seconds: 5 } }];
  const found = options.map((option) => runAnswers("fixture", option)("./v1/runs/fixture/status"));
  const shaped = (value) => {
    if (Array.isArray(value)) return value.flatMap(shaped);
    if (!value || typeof value !== "object") return [];
    const own = Array.isArray(value.ranks) && value.ranks.length && value.ranks.every((rank) => rank && typeof rank === "object" && "state" in rank) &&
      ["summary", "missing_ranks", "world_size"].some((key) => key in value) ? [value] : [];
    return [...own, ...Object.values(value).flatMap(shaped)];
  };
  for (const file of readdirSync(new URL(".", import.meta.url)).filter((name) => name.endsWith(".json"))) {
    found.push(...shaped(JSON.parse(readFileSync(new URL(file, import.meta.url), "utf8"))));
  }
  return found;
}

export const tests = {
  "the page keeps of a status and names what the shared cases say the Python reader does"() {
    const wrong = [];
    const named = new Set();
    for (const { case: name, given, kept, names } of CASES) {
      const before = canonical(given);
      const read = L.readStatus(structuredClone(given));
      for (const one of read.notRead) named.add(one);
      if (canonical(read.status) !== canonical(kept)) wrong.push(name + ": kept " + canonical(read.status));
      if (read.notRead.join() !== names.join()) wrong.push(name + ": named " + JSON.stringify(read.notRead) + ", the case names " + JSON.stringify(names));
      const again = structuredClone(given);
      L.readStatus(again);
      if (canonical(again) !== before) wrong.push(name + ": the status given was changed");
    }
    check(!wrong.length, wrong.length + " cases differ: " + wrong.slice(0, 5).join("; "));
    check(CASES.length >= 500, "only " + CASES.length + " cases");
    equal(named.size, 55, "names given");
  },

  "the sentence of a status not read names one field or several, joined, and a status read whole has none"() {
    equal(L.statusNotReadSentence(["summary"]), "Part of this run's status could not be read (summary: not of the type the server writes), so it is not shown.");
    equal(L.statusNotReadSentence(["incidents", "ranks[]", "world_size"]),
      "Part of this run's status could not be read (incidents, ranks[], world_size: not of the type the server writes), so it is not shown.");
    equal(L.statusNotReadSentence([]), null);
    const read = L.readStatus({ schema_version: 1, summary: 3, world_size: "2", ranks: [null, { rank: 0, state: 7 }] });
    equal(L.statusNotReadSentence(read.notRead), sentence(["ranks[]", "ranks[].state", "summary", "world_size"]));
  },

  "an absent field is never named and a key the page does not know is kept as it is"() {
    const read = L.readStatus({ schema_version: 1, ranks: [{ rank: 0, later: [1] }, { state: "finished" }], later_key: { a: [1, "b"] } });
    equal(read.notRead.join(), "");
    equal(canonical(read.status), canonical({ schema_version: 1, ranks: [{ rank: 0, later: [1] }, { state: "finished" }], later_key: { a: [1, "b"] } }));
    // The page's own fixtures give no schema version, which the server always writes: a status without one is read.
    equal(canonical(L.readStatus({ ranks: [] }).status), canonical({ ranks: [] }));
    // A key "__proto__" of the answer stays a key: what it holds is not read as a field.
    const planted = L.readStatus(JSON.parse('{"schema_version": 1, "ranks": [{"rank": 0, "__proto__": {"state": "finished"}}], "__proto__": {"summary": "finished"}}'));
    equal(planted.notRead.join(), "");
    equal(planted.status.summary, undefined);
    equal(planted.status.ranks[0].state, undefined);
    check(Object.hasOwn(planted.status, "__proto__") && Object.hasOwn(planted.status.ranks[0], "__proto__"), "a key __proto__ is not kept");
  },

  "a status not answered stays null, and an answer that is not an object, holds no list of ranks or is of another schema version is no status"() {
    for (const answer of [null, undefined, [], [{ ranks: [] }], "ordinary words", 12, true, { summary: "finished" }, { ranks: "ordinary words" },
      { ranks: { 0: { rank: 0 } } }, { schema_version: 2, ranks: [] }, { schema_version: "1", ranks: [] }]) {
      const read = L.readStatus(answer);
      equal(read.status, null, JSON.stringify(answer));
      equal(read.notRead.join(), "", JSON.stringify(answer));
    }
  },

  "a path-like text planted as a key, a kind or a rank is never in a name or the sentence": onOpenPage(async (page) => {
    const status = healthy("planted");
    status[PLANTED] = { kind: PLANTED };
    status.ranks[0][PLANTED] = [PLANTED];
    status.ranks[1].rank = PLANTED;
    status.incidents = [{ kind: [PLANTED], class: "observation", step: 3, sentence: "a damaged entry" }, { [PLANTED]: 1, step: 4 }];
    status.run_state[PLANTED] = PLANTED;
    const read = L.readStatus(structuredClone(status));
    equal(read.notRead.join(), "incidents,ranks[].rank");
    const said = L.statusNotReadSentence(read.notRead);
    equal(said, sentence(["incidents", "ranks[].rank"]));
    check(!JSON.stringify([read.notRead, said]).includes("someone"), "a planted text in a name");
    const seen = await views(page, "planted", status);
    check(!seen.page.includes(PLANTED) && !seen.page.includes("someone"), "the page shows a planted text: " + seen.page.slice(0, 400));
    check([seen.verdict, ...seen.notes.split(" | ")].includes(said), "the sentence is not said: " + seen.verdict + " " + seen.notes);
  }),

  "every status the page's own fixtures and a real server wrote goes through the page unchanged, with no name"() {
    const whole = CASES.filter(({ case: name }) => name.includes("real server") || name.includes("shared cases")).map(({ given }) => given);
    equal(whole.length, 6, "undamaged statuses of the shared cases");
    const statuses = [...fixtureStatuses(), ...whole];
    check(statuses.length >= 20, "only " + statuses.length + " statuses");
    const wrong = [];
    for (const status of statuses) {
      const read = L.readStatus(structuredClone(status));
      if (canonical(read.status) !== canonical(status) || read.notRead.length) wrong.push(canonical(status).slice(0, 200) + " named " + read.notRead.join());
    }
    check(!wrong.length, wrong.join("; "));
  },

  "the run view, the runs list and the ranks view on a status damaged field by field: none fails, the sentence is said and nothing reads healthy": onOpenPage(async (page) => {
    const base = await views(page, "matrix-whole", healthy("matrix-whole"));
    equal(base.failed, "", "undamaged");
    equal(base.notes, "", "undamaged");
    equal(base.mark, HEALTHY, "undamaged");
    equal(base.headline, ALL_FINISHED, "undamaged");
    const wrong = [];
    let named = 0;
    let at = 0;
    for (const field of [...TOP, ...RANK, ...NESTED]) {
      for (const [value, given] of Object.entries(VALUES)) {
        const run = "matrix-" + (at += 1);
        const status = damaged(run, field, given);
        const read = L.readStatus(structuredClone(status));
        const where = field + "=" + value;
        let seen;
        try {
          seen = await views(page, run, status);
        } catch (error) {
          wrong.push(where + ": a view threw: " + error.message);
          continue;
        }
        if (seen.failed) wrong.push(where + ": a view failed: " + seen.failed);
        const said = [seen.verdict, ...seen.notes.split(" | ")].filter((line) => line.includes("could not be read ("));
        if (read.notRead.length) {
          named += 1;
          if (said.join() !== sentence(read.notRead)) wrong.push(where + ": the run view says " + JSON.stringify([seen.verdict, seen.notes]));
          if (seen.verdict.startsWith("Nothing fired")) wrong.push(where + ": the run view's verdict reads healthy");
          if (!seen.ranksNotes.split(" | ").includes(sentence(read.notRead))) wrong.push(where + ": the ranks view does not say it");
        } else if (said.length) wrong.push(where + ": a sentence over nothing not read");
        if (read.notRead.length || read.status === null) {
          if (seen.mark === HEALTHY || seen.clear) wrong.push(where + ": the runs list reads it healthy");
          if (!/^Not judged whole/.test(seen.mark || "")) wrong.push(where + ": the runs list marks it " + JSON.stringify(seen.mark));
        }
        if (read.notRead.some((name) => ["ranks[]", "ranks[].rank", "missing_ranks", "missing_ranks_omitted", "world_size"].includes(name)) &&
          seen.headline === ALL_FINISHED) wrong.push(where + ": the ranks view says " + JSON.stringify(seen.headline));
      }
    }
    check(named >= 100, "only " + named + " damaged statuses named a field");
    check(!wrong.length, wrong.length + " wrong: " + wrong.slice(0, 8).join("; "));
  }),

  "the run view says what of the status was not read once, among the status's facts or as its lead, and no more when it is read whole again": onOpenPage(async (page) => {
    const status = healthy("said-once");
    status.summary = 3;
    status.ranks[1] = null;
    page.serve(answersWith("said-once", status));
    const { shell, text } = await page.open({ view: "run", run: "said-once" }, { polls: false });
    equal(text(".under-verdict p"), sentence(["ranks[]", "summary"]));
    // Where nothing fired and every rank is judged, it leads, as the server's own state does, and is not said again under it.
    status.ranks[1] = { ...healthy("said-once").ranks[1] };
    page.serve(answersWith("said-once", status));
    await shell.refresh();
    equal(text(".verdict"), sentence(["summary"]));
    equal(text(".verdict-next"), "Nothing fired in 2 kinds checked over steps 0 to 9.");
    equal(text(".under-verdict p"), "");
    // The logic decides it: the lines under the verdict hold the sentence only when the verdict does not say it.
    const said = sentence(["summary"]);
    const read = L.readStatus(structuredClone(status));
    equal(JSON.stringify(L.serverLines({ status: read.status, ranks: [], shown: [said, "Nothing fired."], notRead: read.notRead })), "[]");
    equal(JSON.stringify(L.serverLines({ status: read.status, ranks: [], shown: ["Nothing fired."], notRead: read.notRead })), JSON.stringify([said]));
    page.serve(answersWith("said-once", healthy("said-once")));
    await shell.refresh();
    equal(text(".verdict"), "Nothing fired in 2 kinds checked over steps 0 to 9.");
    equal(text(".under-verdict p"), "");
  }),

  "a rank entry of the status that names no rank is counted as no rank and listed as no row": onOpenPage(async (page) => {
    const status = healthy("no-rank");
    delete status.ranks[1].rank;
    const read = L.readStatus(structuredClone(status));
    equal(read.notRead.join(), "");
    equal(read.status.ranks.length, 2, "the entry is kept");
    const listed = [0, 1].map((rank) => ({ rank, state: "finished" }));
    equal(L.knownRanks(listed, read.status).map((rank) => rank.rank).join(), "0,1");
    equal(L.knownRanks(listed, { ranks: [{ rank: 0, state: "finished" }, { rank: "1", state: "silent" }] }).map((rank) => rank.rank).join(), "0,1");
    equal(L.ranksHeadline(listed, read.status, false, read.notRead), "All of the 2 ranks listed finished.");
    const seen = await views(page, "no-rank", status);
    equal(seen.failed, "");
    equal(seen.headline, "All of the 2 ranks listed finished.");
    check(!/\b3 ranks\b|\bof 3\b|undefined/.test(seen.page), "a third rank is counted or shown: " + seen.page.slice(0, 400));
    const ranks = await page.open({ view: "ranks", run: "no-rank" }, { polls: false });
    const rows = Array.from(ranks.main.querySelectorAll(".rank-row")).filter((row) => !row.classList.contains("rank-head"));
    equal(rows.map((row) => row.children[0].textContent).join(), "rank 0,rank 1");
    const opened = await page.open({ view: "run", run: "no-rank" }, { polls: false });
    check(opened.main.textContent.includes("Ranks2, each rank's state"), "the run view's count of ranks: " + opened.main.textContent.slice(0, 400));
  }),

  "an incident of the status whose kind is not a text, or that has none, is not listed and is named": onOpenPage(async (page) => {
    const status = healthy("unlisted");
    status.incidents = [{ kind: ["ordinary words"], class: "observation", step: 3, sentence: "a damaged entry" },
      { class: "observation", step: 4, sentence: "an entry with no kind" }, { kind: "", step: 5 }];
    const seen = await views(page, "unlisted", status);
    equal(seen.incidents, "0");
    check(!seen.page.includes("a damaged entry") && !seen.page.includes("an entry with no kind"), "an entry not read is listed");
    equal(seen.verdict, sentence(["incidents"]));
    equal(seen.notes, "");
    // One the server writes, beside them, is listed.
    status.incidents.push({ kind: "rank_silent", class: "observation", severity: "warning", step: 9, ranks: [], missing_ranks: [1], world_size: 2,
      assessment: "ranks_never_connected", sentence: "rank 1 never connected" });
    const read = L.readStatus(status);
    equal(read.status.incidents.map((incident) => incident.kind).join(), "rank_silent");
    equal(L.mergeIncidents([], read.status, []).length, 1);
  }),
};
