// The views only render what logic.js decides: every view module loads with the names it imports, and no view holds
// a mark, a caption or a fact of its own (the words and shape names below come only from logic.js).

import { readdirSync, readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

import { atFixedClock, element, installFakeDom } from "./fake-dom.mjs";
import * as L from "../../ui/js/logic.js";
import { heatScale } from "./style.test.mjs";

installFakeDom();
const run = await import("../../ui/js/views/run.js");
const runs = await import("../../ui/js/views/runs.js");
const ranks = await import("../../ui/js/views/ranks.js");
const common = await import("../../ui/js/views/common.js");
const { makeShell } = await import("../../ui/js/shell.js");
const incidentView = await import("../../ui/js/views/incident.js");

// A stand-in server for the views' reads: each path answers the body given, or fails when `down` is set.
const server = { down: false, bodies: {} };
globalThis.fetch = async (path) => {
  if (server.down) throw new TypeError("no answer");
  const key = Object.keys(server.bodies).find((prefix) => String(path).startsWith(prefix));
  if (!key) return { ok: false, status: 404, json: async () => ({ error: { code: "not_found", message: "none" } }) };
  return { ok: true, status: 200, json: async () => JSON.parse(JSON.stringify(server.bodies[key])) };
};

function serveRun() {
  const status = { summary: "active", server_running: true, written_at_ms: Date.now(), refresh_seconds: 30, run_state: { state: "healthy", reasons: [] }, incidents: [], ranks: [{ rank: 0, attempt: 1, state: "active", last_step: 9 }] };
  server.bodies = {
    "./v1/runs/r/status": status,
    "./v1/runs/r/incidents": { incidents: [{ rank: 0, kind: "grad_spike", class: "observation", step: 4, parameters: [{ name: "w" }], proven: "gpu" }] },
    "./v1/runs/r/ranks/0/report": { rank: 0, kind_checks: { grad_spike: { value: "checked" }, stalled_weights: { value: "checked" } } },
    "./v1/runs/r/ranks/0/rows": { rows: [{ step: 0, scalars: {} }] },
    "./v1/runs/r/ranks/0/series": { points: [[0, 1], [4, 9], [9, 1]], downsampled: false, of: 3 },
    "./v1/runs/r": { run_id: "r", state: "active", last_step: 9, world_size: null, ranks: [{ rank: 0, attempt: 1, state: "active", last_step: 9, report: { attempt: 1, last_step: 9, threshold_group: 0 } }] },
  };
}

const STAND_IN_CTX = { crumbs() {}, redraw: (draw) => draw(), current: () => true, read() {}, failedRead() {}, onTeardown() {} };

// What no view drawn as last known may show: a check mark, a live dot, or one of these words without "last known".
const UNQUALIFIED = ["up to date", "Every stored step judged", "None in the steps judged", "Judged, nothing fired", "checked and clear",
  "Checked and clear", "Live"];

function assertLastKnown(target, what) {
  check(target.querySelectorAll(".stroke-clear").length === 0, what + ": a check mark while last known");
  check(target.querySelectorAll(".fill-clear").length === 0, what + ": a clear part of the bar while last known");
  check(target.querySelectorAll(".live-dot").length === 0, what + ": a live dot while last known");
  const leaves = [];
  const walk = (node) => {
    for (const child of node.children) {
      const own = Array.from(child.childNodes).filter((sub) => sub.nodeType === 3).map((sub) => sub.textContent).join("");
      if (own) leaves.push(child);
      walk(child);
    }
  };
  walk(target);
  for (const leaf of leaves) {
    const text = leaf.textContent;
    for (const phrase of UNQUALIFIED) {
      if (text.includes(phrase)) check(/last known/i.test(text), what + ": \"" + text + "\" without last known");
    }
  }
}
const { routerHeatmap } = await import("../../ui/js/heatmap.js");

function check(ok, what) {
  if (!ok) throw new Error(what);
}

// A run's data as loadRun gives it, from its summary ranks and status.
function runData(summaryRanks, status, last, state) {
  const ranksJoined = L.joinRanks(summaryRanks.map((rank) => ({ ...rank,
    report: rank.report && { ...rank.report, threshold_group: 0 } })), status);
  const current = ranksJoined.filter(L.hasCurrentReport);
  return {
    runId: "r", summary: { state: state || "finished", last_step: last, ranks: summaryRanks, world_size: null },
    status, ranks: ranksJoined, reports: current.map((rank) => ({ rank: rank.rank, attempt: rank.report.attempt, last_step: rank.report.last_step,
      thresholds: { spike_sustain: 3 }, kind_checks: { grad_spike: { value: "checked", enough_history: true } } })),
    incidents: [], first: 0, last, judged: L.judgedThrough(ranksJoined, last, 0), hasJudge: current.length > 0,
  };
}

// The time the tests that check an age in words draw at (atFixedClock): the views read the clock only through Date.now,
// so their ages are exact and do not depend on how long the machine takes to draw.
const NOW = Date.UTC(2026, 11, 10, 12, 0, 0);

const HEALTHY = { run_state: { state: "healthy", reasons: [] }, ranks: [{ rank: 0, attempt: 1, state: "finished", last_step: 9 }] };

function drawRun(data, stale) {
  const target = element("div");
  run.draw(target, data, { view: "run", run: "r" }, stale);
  return {
    target,
    lead: target.querySelector(".verdict").textContent,
    caption: target.querySelector(".ribbon-caption").textContent,
    text: target.textContent,
    dots: target.querySelectorAll(".live-dot").length,
  };
}

const folder = fileURLToPath(new URL("../../ui/js/views/", import.meta.url));
const files = readdirSync(folder).filter((name) => name.endsWith(".js"));
// Drawing modules outside views/ that put words on the page: held to the same rule.
const drawers = ["heatmap.js"].map((name) => fileURLToPath(new URL("../../ui/js/" + name, import.meta.url)));

// What a judgement shown on the page is made of; a view that writes one of these decides it itself.
const DECISIONS = [
  /not of the run's newest job/, /seconds_since_progress|heartbeat_age_seconds/, /\.length\s*\+\s*\(summary\.ranks_omitted/,
  /run\.state === "unknown"/,
  /"clear"/, /"not_checked"/, /"invariant"/, /"anomaly"/, /"observation"/,
  /"gpu"/, /"cpu"/, /"untested"/, /\.proven\b/, /caught on/i, /planted failure/i,
  /nothing fired/i, /up to date/i, /every stored step/i, /not judged/i, /dashed outline/i, /read again/i,
  /not answering/i, /last known/i, /latest read/i, /not read yet/i, /no report/i, /judged whole/i, /"reading"/,
  /so far/i, /being read/i, /is shown from/i, /not known whole/i, /later attempt/i, /a resume\b/i, /--rank/, /"Read from /,
  /<=?\s*0\.\d/,
  /\.guidance\b/, /guidance_version|guidance_status|unknown_kind_fallback|co_occurring_at_step|batch_comparison|attempt_known/,
  /no guidance/i, /stores no guidance/i, /form this page reads/i, /hypothes/i,
  /stopped coming/i, /earlier attempt/i, /behind what is stored/i, /is current/i, /status written/i, /written_at_ms/, /toISOString/,
  /report\.attempt\s*!==?/, /report\.last_step\s*</, /capture_stopped\s*!==?\s*null/, /attempt_without_steps\s*===/,
  /same thresholds/i, /other thresholds/i, /no thresholds/i, /not listed/i, /could not be checked/i, /not checked yet/i, /not set up/i,
  /"not_configured"|"insufficient"|"not_finished"/,
];

// What the heatmap's judgement is made of: its colours, its words of shares and its rule of which step a cell shows.
const HEATMAP_DECISIONS = [/#[0-9a-fA-F]{6}\b/, /even share/i, /Math\.log2/, /no token/i, /starved/i, /\bexpert \d/i, /"%"/];

function strip(text) {
  return text.replace(/\/\*[\s\S]*?\*\//g, "").replace(/^\s*\/\/.*$/gm, "");
}

async function serviceFile() {
  const { retryDocument } = await import("./service-health.test.mjs");
  const { inspectLocal } = await import("../../ui/js/logic/local.js");
  const { digest } = await import("./local-import.test.mjs");
  const doc = retryDocument();
  doc.history.scope.run = doc.summary.identity.run = digest("r");
  doc.observations = Array.from({ length: 101 }, (_, i) => ({ rank: 0, at_ms: i, source: "trainer", training_step: String(i) }));
  return inspectLocal(new TextEncoder().encode(JSON.stringify(doc)), "r");
}

function routerFailure(name, experts = 3) {
  return 'router ' + name + ' is not counted: routers="auto" reads the chosen experts at output[2], and found a float32 tensor, ' +
    'not integer expert indices. routers="auto" chose this router for model.Pair (pair). To count it, pass routers={' +
    "'" + name + "': tensorquill.Router(" + experts + ", 2, indices=...)} by hand with a function that returns the chosen expert indices from its output";
}

export const tests = {
  "a reader disclosure follows its rank and keyboard focus through staggered report reads"() {
    const target = element("main");
    const reason = routerFailure("gate");
    const draw = (ranks, owner) => {
      const rows = ranks.map(rank => ({ rank, attempt: rank + 1, last_step: 9, state: "finished" }));
      const data = runData(rows.map(entry => ({...entry, report: entry})), {...HEALTHY, ranks: rows}, 9);
      for (const report of data.reports) {
        report.kind_checks.moe_imbalance = { value: "checked", enough_history: true };
        if (owner !== report.rank) continue;
        report.kind_checks.moe_imbalance = { value: "unavailable", check: "router", reason };
        report.not_checked = [{ check: "router", step: 0, kinds: ["moe_imbalance"], routers: ["gate"], reason }];
      }
      run.draw(target, data, {view: "run", run: "r"}, null);
    };
    const fold = () => target.querySelector(".coverage-reason");
    draw([1], 1);
    fold().open = true;
    fold().querySelector("summary").focus();
    draw([1, 0], 1);
    check(fold().open && target.textContent.includes("moe_imbalance (rank 1)"), "rank 1 became an explicit subset");
    check(document.activeElement === fold().querySelector("summary"), "lost keyboard focus on rank 1");
    draw([0], 0);
    check(!fold().open && document.activeElement === target.querySelector(".checked-lists").parentNode.querySelector("h2"),
      "a replacement rank inherited the old disclosure or lost local focus");
    fold().open = true;
    fold().querySelector("summary").focus();
    draw([0], null);
    check(!fold() && target.contains(document.activeElement), "missing explanation left focus outside coverage");
  },

  "a screened reader diagnostic can expand beyond its preview without exposing malformed or private evidence"() {
    const data = runData([{ rank: 0, attempt: 1, last_step: 9, report: { attempt: 1, last_step: 9 } }], HEALTHY, 9);
    const report = data.reports[0];
    report.not_checked = [];
    const reason = routerFailure("gates.0");
    const other = routerFailure("gates.0", 4);
    const problem = (kind, text) => {
      report.kind_checks[kind] = { value: "unavailable", check: "router", reason: text };
      const gap = { check: "router", step: 0, kinds: [kind], routers: ["gates.0"], reason: text };
      report.not_checked.push(gap);
      return gap;
    };
    const gap = problem("moe_imbalance", reason);
    problem("starved_experts", other);
    const target = drawRun(data).target;
    const row = kind => Array.from(target.querySelectorAll(".not-checked li")).find(li => li.textContent.includes(kind));
    const fold = kind => row(kind).querySelector("details");
    const redraw = () => run.draw(target, data, { view: "run", run: "r" }, null);
    check(fold("moe_imbalance")?.textContent.toLowerCase().includes(reason.toLowerCase()), "missing recovery step");
    check(fold("starved_experts")?.textContent.includes("tensorquill.Router(4, 2, indices=...)"), "missing second recovery step");
    check(!row("moe_imbalance").textContent.includes("tensorquill.Router(4, 2, indices=...)"), "matching previews merged different limits");
    const preview = row("moe_imbalance").querySelector(".why-head").textContent;
    check(preview.endsWith("…") && Array.from(preview).length === 160, "the collapsed text stays bounded");
    fold("moe_imbalance").open = true;
    report.not_checked = [gap];
    redraw();
    check(fold("moe_imbalance").open && !fold("starved_experts"), "a peer lost its corroborating gap");
    const checkValue = report.kind_checks.moe_imbalance;
    for (const suffix of ["/Users/hidden/path", "sample_ids=hidden", "Bearer hidden", "token=hidden", "host=hidden", "env=hidden", "indices=[hidden]", "token_ids=hidden"]) {
      checkValue.reason = gap.reason = reason + " " + suffix;
      redraw();
      check(!fold("moe_imbalance") && !target.textContent.includes("hidden"), "private suffix escaped");
    }
    checkValue.reason = gap.reason = reason;
    redraw();
    check(fold("moe_imbalance")?.textContent.includes("indices=..."), "the public API placeholder was withheld");
    gap.routers = Array.from({length: 8}, (_, index) => "gates." + index);
    checkValue.reason = gap.reason = gap.routers.map(name => routerFailure(name)).join("; ");
    redraw();
    const full = fold("moe_imbalance").querySelector(".why-full").textContent;
    check(Array.from(full).length === 2048 && full.endsWith("…"), "long diagnostic cap");
    for (const patch of [{ step: -1 }, { rank: 1 }, { routers: [null] }, { check: "other" }, { kinds: ["grad_spike"] }]) {
      report.not_checked = [{ ...gap, ...patch }];
      redraw();
      check(!fold("moe_imbalance"), "malformed scope expanded");
    }
    report.not_checked = [gap];
    checkValue.value = { token: "hidden" };
    problem("future", other);
    redraw();
    check(!fold("moe_imbalance") && !fold("future"), "only known typed failures expand");
  },

  async "Overview keeps service evidence separate and releases a supplied delivery on replacement"() {
    serveRun();
    const target = element("div");
    const releases = [];
    let change;
    let active = true;
    try {
      await run.render(target, { view: "run", run: "r" }, {
        ...STAND_IN_CTX, current: () => active, onLocal(listener) { change = listener; }, onTeardown(release) { releases.push(release); },
      }, false);
      const evidence = () => Array.from(target.querySelectorAll(".service-health"), section => section.textContent).join(" ");
      check(change && evidence(), "Overview shows service status and accepts offline evidence");
      const subject = await serviceFile();
      const before = target.querySelector(".verdict").textContent;
      change({ match: "exact", subject, reference: subject.summary });
      const table = title => Array.from(target.querySelectorAll(".service-health table")).find(item => item.getAttribute("aria-label") === title);
      check(table("Deliveries").querySelector("tbody tr").children[6].textContent === "Unknown" &&
        table("Delivery attempts").textContent.includes("Acknowledged"), "acknowledged without receipt");
      check(target.querySelector(".verdict").textContent === before, "server judgment unchanged");
      const trainer = () => table("Trainer observations");
      const list = trainer().parentNode.parentNode;
      check(trainer().querySelectorAll("tbody tr").length === 100, "bounded initial observations");
      list.querySelectorAll("button")[1].listeners.click[0]();
      list.open = true;
      run.stale(target, { lastGood: NOW });
      check(trainer().parentNode.parentNode.hasAttribute("open") && trainer().querySelectorAll("tbody tr").length === 1 &&
        trainer().querySelector("tbody tr").children[2].textContent === "100", "inspect the same page during stale read");
      change({ match: "separate", busy: "subject" });
      check(!/acknowledged/i.test(evidence()), "release while reading replacement");
      change({ match: "separate", error: "invalid" });
      check(!/acknowledged/i.test(evidence()), "no fallback to old delivery");
      change({ match: "exact", subject, reference: subject.summary });
      check(/acknowledged/i.test(evidence()), "recovery");
      active = false;
      change({ match: "separate" });
      check(!/acknowledged/i.test(evidence()), "release at pagehide");
    } finally {
      for (const release of releases) release();
    }
  },

  async "service evidence returns to the same table page and offsets only for the selected file"() {
    serveRun();
    const place = {};
    const releases = [];
    async function visit(subject) {
      const target = element("div");
      await run.render(target, { view: "run", run: "r" }, {
        ...STAND_IN_CTX, place, onLocal(listener) { listener({ match: "separate", subject }); },
        onTeardown(release) { releases.push(release); },
      }, false);
      const scroll = Array.from(target.querySelectorAll(".service-health .local-scroll"))
        .find(node => node.getAttribute("aria-label") === "Trainer observations");
      return { scroll, fold: scroll.parentNode, rows: scroll.querySelectorAll("tbody tr") };
    }
    function leave({ fold }) {
      place.disclosed = new Set([fold.getAttribute("data-fold")]);
      for (const release of releases.splice(0)) release();
    }
    const subject = await serviceFile();
    const first = await visit(subject);
    first.fold.open = true;
    first.fold.querySelectorAll("button")[1].listeners.click[0]();
    first.scroll.scrollLeft = 43;
    leave(first);
    const back = await visit(subject);
    check(back.rows.length === 1 && back.rows[0].children[2].textContent === "100", "page 2 on return");
    check(back.fold.hasAttribute("open") && back.scroll.scrollLeft === 43, "disclosure and offset on return");
    leave(back);
    const replacement = await visit(await serviceFile());
    check(replacement.rows.length === 100 && !replacement.fold.hasAttribute("open") && !replacement.scroll.scrollLeft,
      "new file starts closed on page 1");
    leave(replacement);
  },

  "service evidence refreshes when only observer contact or receipt counters change"() {
    const data = runData([{ rank: 0, attempt: 1, last_step: 9 }], structuredClone(HEALTHY), 9);
    const before = JSON.stringify(run.signature(data, "run"));
    for (const field of ["phase", "stream", "lines_skipped", "lines_left_out", "heartbeat_age_seconds", "refused_batches", "late_steps_confirmed", "superseded_rows"]) {
      data.status.ranks[0][field] = field === "phase" ? "train" : field === "stream" ? "dropped" : 1;
      check(before !== JSON.stringify(run.signature(data, "run")), "unchanged " + field);
      delete data.status.ranks[0][field];
    }
    data.status.restart = [{ rank: 0, previous_job: true }];
    check(before !== JSON.stringify(run.signature(data, "run")), "unchanged previous-job membership");
    delete data.status.restart;
    data.status.written_at_ms = NOW;
    check(before !== JSON.stringify(run.signature(data, "run")), "unchanged observer cutoff");
  },

  "the register shows the listed subset and the supplied group total even after filtering"() {
    const probe = { incidents_total: 3, incidents: [{ kind: "replica_activation_mismatch", step: 0, group: [0, 1], steps: 2, last_step: 5 }] };
    const data = runData([{ rank: 0, attempt: 1, last_step: 9, report: { attempt: 1, last_step: 9 } }], { ...HEALTHY, replica: { probe } }, 9);
    data.incidents = [...probe.incidents, { kind: "grad_spike", rank: 0, step: 2 }];
    const target = element("div");
    const draw = () => run.draw(target, data, { view: "incidents", run: "r" }, null);
    draw();
    const row = [...target.querySelectorAll(".detector-row")].find(row => row.textContent.includes(probe.incidents[0].kind));
    check(row.querySelector("strong").textContent.includes("1 of 3 groups listed · 2 listed occurrences"), "source denominator");
    check(row.querySelectorAll(".detector-event").length === 1, "one jump for the listed group");
    const filter = target.querySelector(".detector-search");
    filter.value = "grad_spike";
    filter.listeners.input[0]();
    check(target.querySelectorAll(".detector-row").length === 1, "probe hidden");
    const header = () => target.querySelector(".detector-heading").textContent;
    check(header().includes("2 of 4 groups listed · 3 listed occurrences"), "run denominator preserved");
    probe.incidents_total = 2 ** 54;
    draw();
    check(header().includes("2 groups listed · total unknown"), "unsafe denominator");
    probe.incidents = [];
    probe.incidents_total = 1;
    data.incidents = [];
    target.querySelector(".detector-search").value = "replica_activation_mismatch";
    target.querySelector(".detector-search").listeners.input[0]();
    draw();
    const withheld = target.querySelector(".detector-row");
    check(withheld.textContent.includes("0 of 1 group listed") && !withheld.querySelector("a"), "no fabricated jumps for omitted groups");
    check(target.querySelector(".run-verdict").textContent.includes("Waiting for the incident list"), "no empty verdict");
    const section = [...target.querySelectorAll("section")].find(part => part.getAttribute("aria-labelledby") === "incidents-head");
    check(section.textContent.includes("Waiting for the incident list"), "no empty note");
  },

  "the register keeps the supplied age and listing limit beside the individual rank"() {
    const ranks = [0, 1].map(rank => ({ rank, state: "finished", attempt: 1, last_step: 9, report: { attempt: 1, last_step: 9 } }));
    const data = runData(ranks, { ...HEALTHY, ranks }, 9);
    data.incidents = ranks.map(({ rank }) => ({ rank, kind: "grad_spike", step: 1, attempt: 1, spike_steps: [1, 4], spike_count: rank ? 3 : 2 }));
    data.reading = { total: 2, read: 1, failed: [1], pending: 0, earlier: [{ rank: 1, step: 9, at: NOW }] };
    for (const report of data.reports) report.incidents = [data.incidents[report.rank]];
    const target = element("div");
    const draw = () => {
      run.draw(target, data, { view: "incidents", run: "r" }, null);
      return Array.from(target.querySelectorAll(".detector-member"));
    };
    const members = draw();
    check(members.length === 2, "one link per supplied member");
    check(!members[0].textContent.includes("Historical") && !members[0].textContent.includes("2 of 3"), "current member unaffected");
    check(members[1].textContent.includes(L.utcText(NOW)) && members[1].textContent.includes("2 of 3"), "age and limited list kept together");
    data.reading = { total: 2, read: 2, failed: [], pending: 0, earlier: [] };
    data.reports[1].incidents = [{ ...data.incidents[1], spike_steps: [1, 5] }];
    check(draw()[1].textContent.includes("Pending"), "same-step replacement no longer verified");
  },

  async "a closed detector index and register share safe labels and never jump to rounded steps"() {
    serveRun();
    const items = server.bodies["./v1/runs/r/incidents"].incidents;
    items.push({ rank: 0, kind: "Bearer private-value", step: 0, sentence: "Bearer private-value at step 0" },
      { rank: 0, kind: "future_rule", step: 12.75 }, { rank: 0, kind: "future_rule", step: 2 ** 53 });
    const detail = element("div");
    await incidentView.render(detail, { view: "incident", run: "r", key: L.incidentKey(items[0]) }, STAND_IN_CTX, false);
    const index = detail.querySelector(".detector-context .detector-findings");
    check(index && !index.open, "index initially closed");
    const target = element("div");
    const data = runData([{ rank: 0, attempt: 1, last_step: 9 }], null, 9);
    run.draw(target, { ...data, incidents: items }, { view: "incidents", run: "r" }, null);
    const selected = element("div");
    await incidentView.render(selected, { view: "incident", run: "r", key: L.incidentKey(items[1]), local: true }, STAND_IN_CTX, false);
    check(selected.querySelector(".raw-json"), "selected incident has a record");
    for (const region of [index, target.querySelector(".detectors")]) {
      check(region.textContent.includes("Label withheld") && !region.textContent.includes("private-value"), "safe detector label");
      const links = [...region.querySelectorAll("a.detector-event")];
      check(links.length === 2 && links.some(link => link.textContent.includes("step 0")), "only precise steps are linked");
      check(links.every(link => !link.getAttribute("href").includes("private-value")), "opaque locator");
      check(!region.textContent.includes("step 13") && !region.textContent.includes("9,007,199,254,740,992"), "do not round");
    }
    for (const view of [detail, target, selected]) {
      check(!view.textContent.includes("private-value"), "no repeated label in headings, records or the ribbon");
      for (const attr of ["title", "aria-label", "href"]) {
        for (const node of view.querySelectorAll("[" + attr + "]")) {
          check(!node.getAttribute(attr).includes("private-value"), attr);
        }
      }
    }
  },

  async "a return reveals a clipped focus after restoring scroll and leaves a visible target alone"() {
    const browser = window;
    let top = 0;
    const scrolls = [];
    let next;
    globalThis.window = { ...browser, innerHeight: 880, scrollY: 120, scrollTo: (_, y) => scrolls.push(y),
      requestAnimationFrame: fn => { next = fn; } };
    const main = element("main");
    const shell = makeShell({ main, crumbs: element("ol"), visible: () => false, forRoute: () => ({
      async render(target, route, ctx) {
        const button = element("button");
        button.setAttribute("id", "return-control");
        button.scrollIntoView = () => scrolls.push("reveal");
        button.getBoundingClientRect = () => ({ top, bottom: top + 40 });
        target.append(button);
        ctx.read(false);
      },
    }) });
    try {
      for (const y of [838, 120]) {
        top = y;
        const first = await shell.show({ view: "incidents", run: "focus" });
        first.target.querySelector("button").focus();
        await shell.show({ view: "ranks", run: "focus" });
        scrolls.length = 0;
        const back = await shell.show({ view: "incidents", run: "focus" });
        next?.();
        check(document.activeElement === back.target.querySelector("button"), "focus restored");
        check(scrolls.join() === (y === 838 ? "0,120,reveal" : "0,120"), "avoid clipping or unnecessary scrolling");
      }
    } finally {
      shell.leave();
      globalThis.window = browser;
    }
  },

  async "clock ticks leave the incident focus and unfinished chart request intact while the coverage date advances"() {
    serveRun();
    const target = element("div");
    const item = server.bodies["./v1/runs/r/incidents"].incidents[0];
    const route = { view: "incident", run: "r", key: L.incidentKey(item) };
    const status = server.bodies["./v1/runs/r/status"];
    const rank = status.ranks[0];
    rank.state = "silent";
    rank.capture_stopped = { reason: "sink_error", step: 9, seconds: 4 };
    const place = { rank: 0, file: "train.py", line: 8, still_seconds: 25, unchanged_seconds: 11 };
    const stall = { kind: "job_stalled", step: 9, ranks: [rank], stuck_at: [place], capture_stopped: rank.capture_stopped,
      written_at_ms: status.written_at_ms, severity: "warning", assessment: "suspected_hang", critical_seconds: 900 };
    status.incidents = [stall];
    status.summary = "stalled";
    const fetch = globalThis.fetch;
    const pending = Promise.withResolvers();
    const requests = [];
    const releases = [];
    const ctx = { ...STAND_IN_CTX, onTeardown(release) { releases.push(release); } };
    globalThis.fetch = async (path, options) => {
      if (String(path).includes("/series?") || String(path).includes("columns=scalars&")) {
        requests.push(options.signal);
        await pending.promise;
      }
      return fetch(path, options);
    };
    try {
      await incidentView.render(target, route, ctx, false);
      const link = target.querySelector(".detector-index");
      const prior = target.querySelector(".coverage-now").textContent;
      link.focus();
      status.written_at_ms += 5000;
      stall.written_at_ms = status.written_at_ms;
      Object.assign(rank, { seconds_since_progress: 5, heartbeat_age_seconds: 5, phase_seconds: 5 });
      rank.capture_stopped.seconds += 5;
      place.still_seconds += 5;
      place.unchanged_seconds += 5;
      await incidentView.render(target, route, ctx, true);
      check(requests.length === 2 && requests.every(signal => !signal.aborted), "the chart and scalar requests survive");
      check(link === target.querySelector(".detector-index") && document.activeElement === link, "the same focus owner");
      check(target.querySelector(".coverage-now").textContent !== prior, "refresh the observed time in place");
      stall.severity = rank.severity = "critical";
      await incidentView.render(target, route, ctx, true);
      check(requests.slice(0, 2).every(signal => signal.aborted) && link !== target.querySelector(".detector-index"), "a changed severity replaces the reads");
    } finally {
      for (const release of releases) release();
      pending.resolve();
      globalThis.fetch = fetch;
      await new Promise(resolve => setTimeout(resolve, 0));
    }
  },

  "a silent rank changes on new evidence and severity but not elapsed time"() {
    const data = runData([], null, 9);
    const rank = { rank: 1, attempt: 2, phase: "train", heartbeat_age_seconds: 15, capture_stopped: { seconds: 6, step: 5 } };
    const place = { rank: 1, line: 55, unchanged_seconds: 10 };
    const silent = { kind: "rank_silent", ranks: [rank], step: 5, stuck_at: [place], severity: "warning", critical_seconds: 900 };
    data.incidents = [silent];
    const signature = () => JSON.stringify(run.signature(data));
    const prior = signature();
    rank.heartbeat_age_seconds++;
    rank.capture_stopped.seconds++;
    place.unchanged_seconds++;
    check(signature() === prior, "silent rank elapsed time");
    for (const [owner, key, next] of [[rank, "attempt", 3], [rank, "phase", "eval"], [rank.capture_stopped, "step", 7],
      [place, "line", 56], [silent, "severity", "critical"], [silent, "critical_seconds", 1200]]) {
      const before = owner[key];
      owner[key] = next;
      check(signature() !== prior, "evidence changed " + key);
      owner[key] = before;
    }
  },

  "same-step report replacement and foreign response IDs invalidate the detector register"() {
    const data = runData([{ rank: 0, attempt: 1, last_step: 9, report: { attempt: 1, last_step: 9 } }], structuredClone(HEALTHY), 9);
    data.listed = { run_id: "r" };
    data.reports[0].incidents = [{ kind: "grad_spike", step: 1, spike_steps: [1, 4] }];
    const before = JSON.stringify(run.signature(data));
    const changed = () => before !== JSON.stringify(run.signature(data));
    data.reports[0].incidents[0].spike_steps[1] = 5;
    check(changed(), "same count, new occurrence");
    data.reports[0].incidents[0].spike_steps[1] = 4;
    for (const source of [data.status, data.summary, data.listed, data.reports[0]]) {
      const run = source.run_id;
      source.run_id = "foreign";
      check(changed(), "response identity changed");
      source.run_id = run;
    }
  },

  async "the incident keeps a route to detector coverage and rank status next to the selected evidence"() {
    serveRun();
    const incident = server.bodies["./v1/runs/r/incidents"].incidents[0];
    const target = element("div");
    await incidentView.render(target, { view: "incident", run: "r", key: L.incidentKey(incident) }, STAND_IN_CTX, false);
    check(target.querySelector(".detector-context .coverage-now"), "coverage beside evidence");
    check(target.querySelector(".detector-index").getAttribute("href") === "#/runs/r/incidents", "register for this run");
    check(target.querySelector(".detector-ranks").getAttribute("href") === "#/runs/r/ranks", "rank scope for this run");
  },

  async "supplying and removing a local finding refreshes the same register without changing its server counts"() {
    serveRun();
    const target = element("div");
    const releases = [];
    let change;
    let active = true;
    try {
      await run.render(target, { view: "incidents", run: "r" }, {
        ...STAND_IN_CTX, current: () => active, place: {}, onLocal(listener) { change = listener; }, onTeardown(release) { releases.push(release); },
      }, false);
      const before = target.querySelector(".detector-heading").textContent;
      const search = target.querySelector(".detector-search");
      search.value = "collective_hang";
      search.listeners.input[0]();
      change({ match: "separate", subject: {
        source_kind: "records_folder", scope: [0], generated_at_utc: "2026-12-29T00:00:00Z",
        identity: { ranks: [{ rank: 0 }] }, omissions: { findings: 0 },
        payload: { findings: [{ kind: "collective_hang", step: null, occurrences: null, in_scope: [0], index: 1 }] },
        coverage: { external: { flight_recorder: "carried" }, missing: [1], degraded: [],
          flight_recorder: { dumped_ranks: [0], incomplete_dumps: true } },
      } });
      check(target.querySelector(".detector-supplied") && target.querySelector(".detector-local"), "supplied count and gap");
      check(target.querySelector(".detector-row").getAttribute("data-state") === "partial", "missing dump");
      check(!target.querySelector(".detector-row a"), "no invented server link");
      check(target.querySelector(".detector-heading").textContent === before, "server totals unchanged");
      // pagehide clears the local panel even when the tab has already suspended reads.
      active = false;
      change({ match: "separate" });
      check(!target.querySelector(".detector-supplied") && !target.querySelector(".detector-local"), "file detached");
      check(target.querySelector(".detector-search").value === "collective_hang", "keep filter");
    } finally {
      for (const release of releases) release();
    }
  },

  "unregistered detector names keep text and class even when they are object keys"() {
    for (const kind of ["constructor", "__proto__"]) {
      check(L.classOf({ kind }) === "unknown", kind);
      check(typeof L.kindWords(kind) === "string" && !L.kindWords(kind).includes("function"), kind);
    }
  },

  "the detector register keeps an early hit beside its warming history, even through a failed refresh"() {
    const data = runData([{ rank: 0, attempt: 1, last_step: 9, report: { attempt: 1, last_step: 9 } }], HEALTHY, 9);
    data.reports[0].kind_checks.hardware_errors = { value: "checked", enough_history: false, records: 1, records_needed: 2 };
    data.incidents = [{ rank: 0, attempt: 1, step: 0, kind: "hardware_errors" }];
    data.reports[0].incidents = data.incidents;
    data.readAt = NOW;
    const target = element("div");
    const route = { view: "incidents", run: "r" };
    run.draw(target, data, route, null);
    const hit = () => target.querySelector(".detector-row");
    check(hit().getAttribute("data-state") === "warming" && hit().querySelector(".detector-reason"), "the active gap survives");
    check(hit().querySelector(".detector-event").textContent.includes("step 0"), "zero is an observation");
    const search = target.querySelector(".detector-search");
    search.value = "hardware";
    search.listeners.input[0]();
    run.stale(target, { lastGood: NOW });
    check(hit().getAttribute("data-state") === "stale" && hit().querySelector(".detector-event"), "dated finding");
    check(target.querySelector(".detector-search").value === "hardware", "filter survives refresh");
    data.reports[0].kind_checks.hardware_errors.enough_history = true;
    run.draw(target, data, route, null);
    check(hit().getAttribute("data-state") === "checked" && !hit().querySelector(".detector-reason"), "recovered");
  },

  "the register updates on changes to the status evidence and report omissions without a new step"() {
    const data = runData([{ rank: 0, attempt: 1, last_step: 9, report: { attempt: 1, last_step: 9 } }], structuredClone(HEALTHY), 9);
    const before = JSON.stringify(run.signature(data));
    data.status.ranks[0].state = "silent";
    const peerChanged = JSON.stringify(run.signature(data));
    check(before !== peerChanged, "a changed peer must redraw");
    data.reports[0].not_checked = [{ kinds: ["hardware_errors"], reason: "counter offline" }];
    check(peerChanged !== JSON.stringify(run.signature(data)), "a changed gap must redraw");
  },

  "the detector register stays searchable without a judge and keeps unknown findings outside the denominator"() {
    const data = runData([{ rank: 0, attempt: 1, last_step: 9 }], null, 9);
    data.incidents = [{ rank: 0, kind: "future_rule", step: 0 }];
    const target = element("div");
    run.draw(target, data, { view: "incidents", run: "r" }, null);
    const rows = () => target.querySelectorAll(".detector-row");
    check(rows().length === 45, "44 registered kinds plus the unknown finding");
    const search = target.querySelector(".detector-search");
    search.value = "future_rule";
    search.listeners.input[0]();
    check(rows().length === 1 && rows()[0].querySelector("a"), "unknown finding still navigable");
    check(target.querySelector(".detector-total").textContent.includes("44"), "unchanged registered denominator");
    search.value = "missing";
    search.listeners.input[0]();
    check(!rows().length, "empty filter result");
    target.querySelector(".detector-reset").listeners.click[0]();
    check(rows().length === 45 && document.activeElement === search, "clear filters restores search focus");
  },

  async "every view drawn as last known shows no check, no live dot and no unqualified judgement"() {
    await atFixedClock(NOW, async () => {
      serveRun();
      // The clock is held at NOW, so every age below is exactly 30 s. On the real clock this test once read "29 s" beside
      // the caption (CI, Dec 10, 2026): the view takes the time once per draw, and a lastGood read afresh from the clock
      // at each use fell below 29.5 s whenever 0.1 s passed inside the draw.
      const stale = { lastGood: NOW - 30000 };
      const live = runData([{ rank: 0, attempt: 1, last_step: 9, report: { attempt: 1, last_step: 9 } }], HEALTHY, 9, "active");
      let target = element("div");
      run.draw(target, live, { view: "run", run: "r" }, null);
      check(target.querySelectorAll(".stroke-clear").length > 0 && target.textContent.includes("up to date"), "the fresh run view shows its checks");
      target = element("div");
      run.draw(target, live, { view: "run", run: "r" }, stale);
      assertLastKnown(target, "run");
      // While reports are still being read, with a resume on the ribbon: the bar's note, the notch and its words say last known.
      const segments = [{ attempt: 1, first: 0, replaced: null }, { attempt: 2, first: 4, replaced: { first: 4, last: 6 } }];
      const reading = Object.assign({}, live, { reports: [], reading: { total: 1, read: 0, failed: [], pending: 1, omitted: 0 },
        attempts: [{ rank: 0, segments }], attemptsReading: { total: 1, read: 1, failed: [], pending: 0 }, readAt: NOW - 31000 });
      target = element("div");
      run.draw(target, reading, { view: "run", run: "r" }, stale);
      assertLastKnown(target, "run while reading");
      check(target.querySelector(".freshness").textContent.startsWith("Refresh failed"), target.querySelector(".freshness").textContent);
      check(target.querySelector(".verdict").textContent.startsWith("Last known, read 30 s ago: "), target.querySelector(".verdict").textContent);
      check(/\(last known, read 30 s ago\)$/.test(target.querySelector(".reports-read").textContent), target.querySelector(".reports-read").textContent);
      const notch = target.querySelector(".notch");
      check(/\(last known, read 30 s ago\)$/.test(notch.getAttribute("aria-label")), notch.getAttribute("aria-label"));
      check(target.querySelector(".ribbon-caption").textContent.startsWith("Last known: "), "the caption with its resume");
      check(target.querySelector(".ribbon-age").textContent.startsWith("Last known, read 30 s ago"), "the age beside the caption with its resume");
      // An incident's proven label is drawn as when fresh: it says how the kind's rule was tried, nothing of the run's health.
      target = element("div");
      run.draw(target, Object.assign({}, live, { incidents: [{ rank: 0, kind: "grad_spike", class: "observation", step: 4, proven: "gpu" }] }),
        { view: "run", run: "r" }, stale);
      assertLastKnown(target, "run with a proven label");
      const rowLabel = target.querySelector(".incident-row .proven-label");
      check(rowLabel && rowLabel.textContent === L.PROVEN_LABELS.gpu, "the row's proven label while last known");

      const listing = [{ run_id: "r", state: "active", last_step: 9, ranks: 1, incidents: {}, status_written_ms: 1 }];
      const reads = new Map([["r", { summary: { last_step: 9, ranks: [{ rank: 0, attempt: 1, last_step: 9, report: { attempt: 1, last_step: 9, threshold_group: 0 } }] },
        status: HEALTHY, incidents: [], first: 0, last: 9, at: NOW - 1000, failed: null, written: 1 }]]);
      target = element("div");
      runs.draw(target, { current: () => true }, { entries: [L.listedEntry(listing[0], reads.get("r"))] }, stale);
      assertLastKnown(target, "runs");

      target = element("div");
      ranks.draw(target, { ranks: [{ rank: 0, state: "active", last_step: 9, attempt: 1 }, { rank: 1, state: "finished", last_step: 9, attempt: 1 }],
        token: "more", status: null }, { view: "ranks", run: "r" }, stale);
      assertLastKnown(target, "ranks");
      check(!target.textContent.includes("Show more ranks"), "more ranks offered while last known");
      target = element("div");
      ranks.draw(target, { ranks: [{ rank: 0, state: "active", last_step: 9, attempt: 1 }], token: "more", status: null }, { view: "ranks", run: "r" }, null);
      check(target.textContent.includes("Show more ranks"), "more ranks offered when fresh");

      target = element("div");
      const keys = L.incidentKeys([{ rank: 0, kind: "grad_spike", class: "observation", step: 4, parameters: [{ name: "w" }] }]);
      await incidentView.render(target, { view: "incident", run: "r", key: keys[0] }, STAND_IN_CTX, false);
      check(target.querySelector(".ribbon-caption").textContent.startsWith("Every stored step judged."), "the fresh incident's caption");
      incidentView.stale(target, stale);
      assertLastKnown(target, "incident");
      const kickerLabel = target.querySelector(".kicker .proven-label");
      check(kickerLabel && kickerLabel.textContent === L.PROVEN_LABELS.gpu, "the incident's proven label while last known");

      // A router's incident: its heatmap and its series (the router's token entropy) say last known, with no mark.
      server.bodies["./v1/runs/r/incidents"] = { incidents: [{ rank: 0, kind: "routing_entropy_collapse", class: "anomaly", step: 4, router: "g",
        n_experts: 2, baseline: 0.9, share: 0.3 }] };
      server.bodies = { "./v1/runs/r/ranks/0/router": null, ...server.bodies };
      server.bodies["./v1/runs/r/ranks/0/router"] = { router: "g", experts: 2, from_step: 0, to_step: 10, width: 5, downsampled: true, of: 10,
        left_out: 0, first_left_out: null, columns: [{ first: 0, last: 4, steps: 5, no_tokens: 0, tokens: [5, 5], low: [0.5, 0.5], high: [0.5, 0.5] },
          { first: 5, last: 9, steps: 5, no_tokens: 0, tokens: [9, 1], low: [0.8, 0.1], high: [0.95, 0.2] }] };
      target = element("div");
      const routerKey = L.incidentKeys(server.bodies["./v1/runs/r/incidents"].incidents)[0];
      await incidentView.render(target, { view: "incident", run: "r", key: routerKey }, STAND_IN_CTX, false);
      const summaryLines = () => Array.from(target.querySelectorAll(".heatmap-summary li")).map((li) => li.textContent);
      check(summaryLines()[0].startsWith("Router g: 2 experts"), "the fresh heatmap's summary: " + summaryLines()[0]);
      check(target.querySelector(".chart-note").textContent.startsWith("The shaded band"), "the fresh series note");
      incidentView.stale(target, stale);
      assertLastKnown(target, "router incident");
      check(summaryLines()[0].startsWith("Last known, read 30 s ago: Router g"), "the heatmap's summary as last known: " + summaryLines()[0]);
      check(target.querySelector("canvas.heatmap-canvas").getAttribute("aria-label").startsWith("Last known"), "the heatmap's label as last known");
      check(target.querySelector(".chart-note").textContent.startsWith("Last known, read 30 s ago: The shaded band"),
        "the series note as last known: " + target.querySelector(".chart-note").textContent);
      check(target.querySelectorAll(".heatmap-summary [data-last-known]").length === 1 && target.querySelectorAll(".chart-note[data-last-known]").length === 1,
        "their age is brought up to date each second");
      serveRun();
    });
  },

  async "after the server comes back with unchanged data the view is drawn whole again and the trouble line cleared"() {
    serveRun();
    server.down = false;
    const main = element("main");
    const shell = makeShell({ main, crumbs: element("ol"), forRoute: () => run, visible: () => false, clock: () => "8:00:00 PM" });
    const token = await shell.show({ view: "run", run: "r" });
    const lead = () => token.target.querySelector(".verdict").textContent;
    check(lead().startsWith("Pending confirmation · Observations only"), lead());
    server.down = true;
    await shell.refresh();
    check(lead().startsWith("Last known"), "stale after a failed read: " + lead());
    check(!token.trouble.hidden && token.trouble.textContent.startsWith("The server did not answer"), "the trouble line");
    shell.tick();
    check(token.target.querySelector(".freshness").textContent.startsWith("Refresh failed"), "the read line after a tick: " +
      token.target.querySelector(".freshness").textContent);
    check(lead().startsWith("Last known"), "still last known after a tick");
    server.down = false;
    await shell.refresh();
    check(lead().startsWith("Pending confirmation · Observations only"), "drawn whole again: " + lead());
    check(token.trouble.hidden && token.trouble.textContent === "", "the trouble line cleared");
    shell.leave();
  },

  async "the tick brings the age up to now in place: the focused element stays, the live region is not rewritten"() {
    serveRun();
    server.down = false;
    const main = element("main");
    const shell = makeShell({ main, crumbs: element("ol"), forRoute: () => run, visible: () => false, clock: () => "8:00:00 PM" });
    const token = await shell.show({ view: "run", run: "r" });
    server.down = true;
    await shell.refresh();
    const link = token.target.querySelector(".incident-row");
    const heading = token.target.querySelector(".verdict");
    const caption = token.target.querySelector(".ribbon-caption");
    check(link && heading.textContent.startsWith("Last known"), "drawn as last known");
    link.focus();
    const before = heading.textContent;
    const said = caption.textContent;
    for (let at = 0; at < 3; at += 1) {
      token.lastGood -= 120000;
      shell.tick();
    }
    check(token.target.querySelector(".incident-row") === link && token.target.querySelector(".verdict") === heading, "the elements stay");
    check(document.activeElement === link, "focus stays");
    check(heading.textContent !== before && /read \d+ min ago/.test(heading.textContent), "the age counts on: " + heading.textContent);
    check(caption.textContent === said, "the live region is not rewritten");
    check(/read \d+ min ago/.test(token.target.querySelector(".ribbon-age").textContent), "the caption's age, outside the live region, counts on");
    shell.leave();
  },

  async "an opened fold of the guidance is open again when the incident view is drawn again"() {
    serveRun();
    server.down = false;
    const guidance = JSON.parse(readFileSync(new URL("./guidance-fixtures.json", import.meta.url), "utf8")).identical[0];
    guidance.supporting_measurements = Array.from({ length: 45 }, (_, i) => ({ name: "m" + i, status: "present", value: null, step: null, note: null }));
    const incident = { rank: 0, kind: "grad_spike", class: "observation", step: 4, parameters: [{ name: "w" }], proven: "gpu", guidance };
    server.bodies["./v1/runs/r/incidents"] = { incidents: [incident] };
    const target = element("div");
    const route = { view: "incident", run: "r", key: L.incidentKeys([incident])[0] };
    const ctx = { ...STAND_IN_CTX };
    await incidentView.render(target, route, ctx, false);
    const fold = target.querySelector("details.guidance-more");
    check(fold && !fold.open, "drawn closed");
    fold.open = true;
    for (const listener of fold.listeners?.toggle || []) listener();
    server.bodies["./v1/runs/r"].last_step = 10;
    server.bodies["./v1/runs/r"].ranks[0].last_step = 10;
    await incidentView.render(target, route, ctx, true);
    const again = target.querySelector("details.guidance-more");
    check(again && again !== fold, "drawn again");
    check(again.open, "the opened fold is open after the redraw");
  },

  async "the ribbon's caption goes back to what the view says now when the pointer leaves"() {
    serveRun();
    server.down = false;
    const target = element("div");
    const keys = L.incidentKeys([{ rank: 0, kind: "grad_spike", class: "observation", step: 4, parameters: [{ name: "w" }] }]);
    await incidentView.render(target, { view: "incident", run: "r", key: keys[0] }, STAND_IN_CTX, false);
    incidentView.stale(target, { lastGood: Date.now() - 20000 });
    const caption = target.querySelector(".ribbon-caption");
    const now = caption.textContent;
    check(now.startsWith("Last known"), now);
    const span = target.querySelector(".ribbon a");
    span.listeners.mouseenter[0]();
    check(caption.textContent !== now, "the span's words while pointed at");
    span.listeners.mouseleave[0]();
    check(caption.textContent === now, "back to the last-known caption: " + caption.textContent);
    // The caption is a live region: the age is not rewritten inside it each second.
    common.retimeLastKnownIn(target, Date.now() - 600000, Date.now());
    check(caption.textContent === now, "the live region rewritten: " + caption.textContent);
  },

  "no offer of more incidents or more runs while last known"() {
    const many = Array.from({ length: 12 }, (_, at) => ({ rank: 0, kind: "grad_spike", class: "observation", step: at, parameters: [{ name: "w" + at }] }));
    const data = Object.assign(runData([{ rank: 0, attempt: 1, last_step: 20, report: { attempt: 1, last_step: 20 } }], HEALTHY, 20), { incidents: many });
    let target = element("div");
    run.draw(target, data, { view: "run", run: "r" }, null);
    check(target.textContent.includes("Show 2 more"), "more incidents offered when fresh");
    target = element("div");
    run.draw(target, data, { view: "run", run: "r" }, { lastGood: Date.now() - 5000 });
    check(!target.textContent.includes("Show 2 more"), "more incidents offered while last known");
    const listing = [{ run_id: "r", state: "finished", last_step: 9, ranks: 1, incidents: {}, status_written_ms: 1 }];
    target = element("div");
    runs.draw(target, { current: () => true }, { entries: [L.listedEntry(listing[0])], token: "next" }, null);
    check(target.textContent.includes("Show 100 more"), "more runs offered when fresh");
    target = element("div");
    runs.draw(target, { current: () => true }, { entries: [L.listedEntry(listing[0])], token: "next" }, { lastGood: Date.now() - 5000 });
    check(!target.textContent.includes("Show 100 more"), "more runs offered while last known");
  },

  async "the shell focuses a view only while it is the one shown"() {
    const main = element("main");
    let release;
    const slow = { render: () => new Promise((resolve) => { release = resolve; }) };
    const fast = { async render(target, route, ctx) { ctx.read(false); } };
    const shell = makeShell({ main, crumbs: element("ol"), forRoute: (route) => (route.view === "slow" ? slow : fast), visible: () => false });
    document.activeElement = null;
    const first = shell.show({ view: "slow" });
    await shell.show({ view: "fast" });
    check(main.focusCount === 1, "the shown view focused");
    document.activeElement = null;
    release();
    await first;
    check(main.focusCount === 1, "a view left before its read ended took the focus");
    shell.leave();
  },

  async "a view whose last-known drawing throws still gets its trouble line and its retry"() {
    const main = element("main");
    let calls = 0;
    const view = {
      async render(target, route, ctx) {
        calls += 1;
        if (calls === 1) ctx.read(true);
        else ctx.failedRead({ path: "./v1/runs", status: 503 });
      },
      stale() {
        throw new TypeError("a drawing that fails");
      },
    };
    const shell = makeShell({ main, crumbs: element("ol"), forRoute: () => view, visible: () => true, random: () => 0, clock: () => "8:00:00 PM" });
    const token = await shell.show({ view: "runs" });
    // The good read left a timer of its own: what counts is a timer set during the failed read, for the retry's wait.
    const before = token.timer;
    const waits = [];
    const real = globalThis.setTimeout;
    globalThis.setTimeout = (fn, wait) => {
      waits.push(wait);
      return real(fn, wait);
    };
    let thrown = null;
    try {
      await shell.refresh();
    } catch (error) {
      thrown = error;
    } finally {
      globalThis.setTimeout = real;
    }
    check(thrown instanceof TypeError, "the drawing's error is not swallowed");
    check(token.failures === 1, "the failed read is counted once: " + token.failures);
    check(!token.trouble.hidden && token.trouble.textContent.startsWith("Read failed"), "the trouble line is shown");
    const said = Number(token.trouble.textContent.match(/trying again in (\d+) s/)[1]) * 1000;
    check(token.timer !== null && token.timer !== before && waits.includes(said), "the retry is scheduled for the wait it names: " + waits);
    shell.leave();
  },

  async "a read that never answers is given up after 20 s and said as a failed read, so the view is read again"() {
    const realFetch = globalThis.fetch;
    const realTimeout = AbortSignal.timeout;
    const asked = [];
    // A fetch that answers nothing until its signal aborts, as a browser's does; the 20 s wait asked for is cut short.
    AbortSignal.timeout = (ms) => {
      asked.push(ms);
      return realTimeout.call(AbortSignal, 5);
    };
    globalThis.fetch = (path, init) => new Promise((resolve, reject) => {
      if (init && init.signal) init.signal.addEventListener("abort", () => reject(init.signal.reason));
    });
    const main = element("main");
    const shell = makeShell({ main, crumbs: element("ol"), forRoute: () => runs, visible: () => true, clock: () => "8:00:00 PM" });
    try {
      await Promise.race([shell.show({ view: "runs" }), new Promise((resolve) => setTimeout(resolve, 500))]);
      const token = shell.shown();
      check(asked.includes(20000), "the read asks to be given up after 20 s: " + asked);
      check(!token.reading, "the read is still waited for");
      check(token.failures === 1 && token.timer !== null, "a failed read with its retry: failures " + token.failures);
      check(!token.trouble.hidden && token.trouble.textContent.startsWith("The server did not answer"), "the trouble line: " + token.trouble.textContent);
    } finally {
      shell.leave();
      globalThis.fetch = realFetch;
      AbortSignal.timeout = realTimeout;
    }
  },

  async "a view that fails outside its own reads is said as a failed read and read again, and its error is not swallowed"() {
    const main = element("main");
    let calls = 0;
    const view = {
      async render(target, route, ctx) {
        calls += 1;
        if (calls === 1) ctx.read(false);
        else throw new TypeError("Cannot read properties of null (reading 'runs')");
      },
    };
    const shell = makeShell({ main, crumbs: element("ol"), forRoute: () => view, visible: () => true, random: () => 0, clock: () => "8:00:00 PM" });
    const token = await shell.show({ view: "runs" });
    let thrown = null;
    try {
      await shell.refresh();
    } catch (error) {
      thrown = error;
    }
    try {
      check(thrown instanceof TypeError, "the view's error is not swallowed");
      check(token.failures === 1 && token.timer !== null, "a failed read with its retry: failures " + token.failures);
      check(!token.trouble.hidden && /trying again in 5 s/.test(token.trouble.textContent), "the trouble line: " + token.trouble.textContent);
    } finally {
      shell.leave();
    }
  },

  async "a total gradient spike charts the norm that spiked"() {
    serveRun();
    const incident = server.bodies["./v1/runs/r/incidents"].incidents[0];
    Object.assign(incident, { parameters: [], grad_norm: 100, baseline: 1, ratio: 100 });
    const key = L.incidentKeys([incident])[0];
    const realFetch = globalThis.fetch;
    const queries = [];
    globalThis.fetch = async (path, init) => {
      queries.push(String(path));
      return realFetch(path, init);
    };
    try {
      for (const clipped of [true, false]) {
        queries.length = 0;
        server.bodies["./v1/runs/r/ranks/0/rows"].rows = [
          { step: 4, grad_norm: clipped ? 1 : 100, clip_grad_norm: clipped ? 100 : null, scalars: {} },
        ];
        await incidentView.render(element("div"), { view: "incident", run: "r", key }, STAND_IN_CTX, false);
        check(queries.some((q) => q.includes("columns=scalars,clip_grad_norm")), queries.join(" "));
        const series = queries.filter((q) => q.includes("/series?"));
        check(series.length === 1 && series[0].includes("kind=" + (clipped ? "clip_grad_norm" : "grad_norm") + "&"), series.join(" "));
      }
    } finally {
      globalThis.fetch = realFetch;
    }
  },

  async "a scalars read that fails is said as a failed read, not as no scalar logged at the step"() {
    serveRun();
    server.down = false;
    const realFetch = globalThis.fetch;
    globalThis.fetch = async (path, init) => (String(path).includes("columns=scalars")
      ? { ok: false, status: 503, json: async () => ({ error: { code: "busy", message: "busy" } }) } : realFetch(path, init));
    const releases = [];
    try {
      const target = element("div");
      const keys = L.incidentKeys(server.bodies["./v1/runs/r/incidents"].incidents);
      await incidentView.render(target, { view: "incident", run: "r", key: keys[0] }, { ...STAND_IN_CTX, onTeardown: (release) => releases.push(release) }, false);
      const said = () => target.querySelector(".at-step").textContent;
      for (let at = 0; at < 200 && said().startsWith("Reading"); at += 1) await new Promise((resolve) => setTimeout(resolve, 5));
      check(!/holds no scalar|gives no training record/.test(said()), "a failed read said as a fact about the run: " + said());
      check(said().includes("could not be read") && said().includes("answered 503"), said());
    } finally {
      for (const release of releases) release();
      globalThis.fetch = realFetch;
    }
  },

  "the ranks' read line is live only when a rank's state, as the status gives it, is live"() {
    const target = element("div");
    ranks.draw(target, { ranks: [{ rank: 0, state: "active", last_step: 9, attempt: 1 }], token: null,
      status: { ranks: [{ rank: 0, state: "lost", last_step: 9 }] } }, { view: "ranks", run: "r" }, null);
    check(target.querySelector(".rank-state").textContent.startsWith("Lost"), target.querySelector(".rank-state").textContent);
    check(target.querySelectorAll(".live-dot").length === 0, "a live dot over a lost rank");
  },

  async "a rebuild gives the focus back to the same incident link, or to the view"() {
    serveRun();
    server.down = false;
    const main = element("main");
    const shell = makeShell({ main, crumbs: element("ol"), forRoute: () => run, visible: () => false, clock: () => "8:00:00 PM" });
    const token = await shell.show({ view: "run", run: "r" });
    const link = token.target.querySelector(".incident-row");
    const href = link.getAttribute("href");
    link.focus();
    server.down = true;
    await shell.refresh();
    check(document.activeElement !== link && document.activeElement.getAttribute("href") === href, "focus on the same incident after the last-known rebuild");
    server.down = false;
    await shell.refresh();
    check(token.target.querySelector(".verdict").textContent.startsWith("Pending confirmation · Observations only"), "drawn whole again");
    check(document.activeElement.getAttribute("href") === href && token.target.contains(document.activeElement), "focus on the same incident after recovery");
    // An element with no address that is gone: the focus goes to the view, never to the body.
    const button = element("button");
    token.target.append(button);
    button.focus();
    server.down = true;
    await shell.refresh();
    check(document.activeElement === main, "focus on the view's container");
    shell.leave();
  },

  "views draw marks and live dots only through the view's last-known rule"() {
    const found = [];
    for (const name of files.filter((file) => file !== "common.js")) {
      const code = strip(readFileSync(folder + name, "utf8"));
      if (/(^|[^\w])shape\(/.test(code.replace(/markShape\(/g, ""))) found.push(name + ": shape(");
      if (code.includes("live-dot")) found.push(name + ": live-dot");
    }
    if (found.length) throw new Error("drawn without logic.lastKnown: " + found.join("; "));
  },

  async "the run view draws what logic decides: healthy, behind, an earlier attempt's report, the latest read failed"() {
    await atFixedClock(NOW, async () => {
      const healthy = drawRun(runData([{ rank: 0, attempt: 1, last_step: 9, report: { attempt: 1, last_step: 9 } }], HEALTHY, 9));
      check(healthy.lead === "Nothing fired in 1 kind checked over steps 0 to 9.", healthy.lead);
      check(healthy.caption === "Every stored step judged.", healthy.caption);
      check(healthy.text.includes("step 9, up to date"), "the judged fact");

      check(healthy.target.querySelectorAll(".fill-clear").length === 1 && healthy.text.includes("1 checked and clear") &&
        !healthy.text.includes("checked and clear through"), "the clear part drawn whole when judged whole");

      const behind = drawRun(runData([{ rank: 0, attempt: 1, last_step: 9, report: { attempt: 1, last_step: 5 } }], HEALTHY, 9));
      check(behind.target.querySelectorAll(".fill-clear").length === 0, "no filled clear part while the judge is behind");
      check(behind.target.querySelectorAll(".checked-legend .stroke-clear").length + behind.target.querySelectorAll(".checked-lists .stroke-clear").length === 0 &&
        healthy.target.querySelectorAll(".checked-legend .stroke-clear").length === 1, "no check by the clear kinds while behind");
      check(behind.text.includes("1 checked and clear through step 5; steps 6 to 9 not judged yet"), "the legend says over which steps");
      check(behind.text.includes("Checked and clear through step 5; steps 6 to 9 not judged yet"), "the heading says over which steps");
      check(behind.lead === "Nothing fired in 1 kind checked over steps 0 to 5; steps 6 to 9 not judged yet.", behind.lead);
      check(behind.caption === "Judged through step 5; the dashed outline is not judged yet.", behind.caption);
      check(behind.text.includes("step 5, 4 steps behind the last stored"), "the judged fact when behind");

      const resumed = { run_state: { state: "unknown", reasons: [{ state: "unknown", code: "ranks_unknown", ranks: [0], detail: "1 rank without a current report" }] },
        ranks: [{ rank: 0, attempt: 2, state: "active", last_step: 9 }] };
      const older = drawRun(runData([{ rank: 0, attempt: 2, last_step: 9, report: { attempt: 1, last_step: 9 } }], resumed, 9, "active"));
      check(older.lead.startsWith("No rank has a current report from the judge"), older.lead);
      check(older.caption.startsWith("No step judged for the ranks' latest attempts"), older.caption);
      check(older.text.includes("not judged: no rank has a current report"), "the judged fact for an earlier attempt's report");
      check(!older.text.includes(L.NOT_YET_TAKEN), "the server's line is true here");
      check(older.dots === 0, "an earlier attempt cannot establish live coverage");

      const live = runData([{ rank: 0, attempt: 1, last_step: 9, report: { attempt: 1, last_step: 9 } }], HEALTHY, 9, "active");
      check(drawRun(live).dots === 1, "a live run shows its dot");
      const failed = drawRun(live, { lastGood: NOW - 40000 });
      check(failed.lead === "Last known, read 40 s ago: Nothing fired in 1 kind checked over steps 0 to 9.", failed.lead);
      check(failed.caption === "Last known: Every stored step judged.", failed.caption);
      check(failed.target.querySelector(".ribbon-age").textContent === "Last known, read 40 s ago.", "the caption's age beside it");
      check(failed.dots === 0, "no live dot while the latest read failed");
    });
  },

  async "the run view draws the reports read so far, the reports that could not be read, and the resumes as notches"() {
    await atFixedClock(NOW, async () => {
      const summaryRanks = [0, 1].map((rank) => ({ rank, attempt: 2, last_step: 899, report: { attempt: 2, last_step: 899 } }));
      const status = { run_state: { state: "healthy", reasons: [] }, ranks: summaryRanks.map((rank) => ({ rank: rank.rank, attempt: 2, state: "finished", last_step: 899 })) };
      const segments = [{ attempt: 1, first: 0, replaced: null }, { attempt: 2, first: 400, replaced: { first: 400, last: 499 } }];
      const data = Object.assign(runData(summaryRanks, status, 899), {
        reading: { total: 2, read: 1, failed: [], pending: 1, omitted: 0 },
        attempts: [{ rank: 0, segments }, { rank: 1, segments }],
        attemptsReading: { total: 2, read: 2, failed: [], pending: 0 },
      });
      data.reports = data.reports.slice(0, 1);
      let drawn = drawRun(data);
      check(drawn.lead === "No incident in steps 0 to 899, but what was checked is not known whole: 1 of 2 ranks' reports read so far.", drawn.lead);
      check(drawn.target.querySelector(".reports-read").textContent === "Read from 1 of 2 ranks' reports so far; the others are being read.", "the bar's note");
      const notch = drawn.target.querySelector(".notch");
      check(notch && notch.getAttribute("tabindex") === "0", "a notch to tab to");
      check(notch.getAttribute("aria-label").startsWith("Step 400: a later attempt begins here on ranks 0, 1 (a resume); steps 400 to 499"), notch.getAttribute("aria-label"));
      check(drawn.caption.includes("A later attempt begins at step 400 (the notch)."), drawn.caption);
      notch.listeners.focus[0]();
      check(drawn.target.querySelector(".ribbon-caption").textContent === notch.getAttribute("aria-label"), "the notch says itself on focus");
      notch.listeners.blur[0]();
      check(drawn.target.querySelector(".ribbon-caption").textContent === drawn.caption, "and the caption again on blur");
      data.reading = { total: 2, read: 1, failed: [1], pending: 0, omitted: 0 };
      data.attemptsReading = { total: 2, read: 1, failed: [1], pending: 0 };
      data.attempts = data.attempts.slice(0, 1);
      drawn = drawRun(data);
      check(drawn.lead.endsWith("the report of rank 1 could not be read."), drawn.lead);
      check(drawn.caption.includes("The attempts of rank 1 could not be read"), drawn.caption);
      check(drawn.target.querySelectorAll(".stroke-clear").length === 0 || !drawn.text.includes("Nothing fired"), "no clean verdict");
      // Drawn again from the reader's pages, the read line keeps the time the run was read.
      data.readAt = NOW - 30000;
      drawn = drawRun(data);
      check(drawn.target.querySelector(".freshness").textContent.includes("read 30 s ago"), drawn.target.querySelector(".freshness").textContent);
    });
  },

  async "the runs list and the ranks view draw no live dot and no check while the latest read failed"() {
    await atFixedClock(NOW, async () => {
      const listing = [{ run_id: "r", state: "active", last_step: 9, ranks: 1, incidents: {}, status_written_ms: NOW - 1000 }];
      const reads = new Map([["r", { summary: { last_step: 9, ranks: [{ rank: 0, attempt: 1, last_step: 9, report: { attempt: 1, last_step: 9, threshold_group: 0 } }] },
        status: HEALTHY, incidents: [], first: 0, last: 9, at: NOW - 1000, failed: null, written: NOW - 1000 }]]);
      const ctx = { current: () => true };
      let target = element("div");
      runs.draw(target, ctx, { entries: [L.listedEntry(listing[0], reads.get("r"))] }, null);
      check(!target.querySelector("td .live-dot"), "no live dot from an undated status with a finished rank");
      reads.get("r").status = { ...HEALTHY, summary: "active", server_running: true, written_at_ms: NOW - 1000, refresh_seconds: 30,
        ranks: [{ ...HEALTHY.ranks[0], state: "active" }] };
      target = element("div");
      runs.draw(target, ctx, { entries: [L.listedEntry(listing[0], reads.get("r"))] }, null);
      check(target.querySelectorAll(".stroke-clear").length === 1, "the check when judged whole");
      check(target.querySelectorAll("td .live-dot").length === 1, "the row's live dot");
      target = element("div");
      runs.draw(target, ctx, { entries: [L.listedEntry(listing[0], reads.get("r"))] }, { lastGood: NOW - 30000 });
      check(target.querySelectorAll(".stroke-clear").length === 0, "no check while the latest read failed");
      check(target.querySelectorAll(".live-dot").length === 0, "no live dot while the latest read failed");
      check(target.querySelector("h1").textContent.startsWith("Last known, read 30 s ago: "), target.querySelector("h1").textContent);
      // A kept row that does not reach the listing's last step: not read yet, no check.
      target = element("div");
      runs.draw(target, ctx, { entries: [L.listedEntry({ ...listing[0], last_step: 16 }, reads.get("r"))] }, null);
      check(target.querySelectorAll(".stroke-clear").length === 0, "no check for a row read before the listing moved");

      const model = { ranks: [{ rank: 0, state: "active", last_step: 9, attempt: 1 }], token: null, status: null };
      target = element("div");
      ranks.draw(target, model, { view: "ranks", run: "r" }, null);
      check(!target.querySelector(".live-dot"), "no rank or line dot without the matching status");
      model.status = { summary: "active", server_running: true, refresh_seconds: 30, written_at_ms: NOW, ranks: model.ranks };
      target = element("div");
      ranks.draw(target, model, { view: "ranks", run: "r" }, null);
      check(target.querySelectorAll(".live-dot").length === 2, "the line's dot and the rank's");
      target = element("div");
      ranks.draw(target, model, { view: "ranks", run: "r" }, { lastGood: NOW - 20000 });
      check(target.querySelectorAll(".live-dot").length === 0, "no rank's live dot while the latest read failed");
      check(target.querySelector("h1").textContent.startsWith("Last known, read 20 s ago: "), "the ranks' sentence as last known");
    });
  },

  "the read line drawn failing has no dot and reports a failed refresh"() {
    const line = common.freshness("active", true, "");
    check(line.querySelectorAll(".live-dot").length === 1, "live");
    common.drawFreshness(line, { failing: true, lastGood: Date.now() - 12000 });
    check(line.querySelectorAll(".live-dot").length === 0, "no dot while failing");
    check(line.textContent.startsWith("Refresh failed. The last good read was at "), line.textContent);
  },

  async "the shell draws the view as last known and the read line as failing when a read fails after a good one"() {
    const main = element("main");
    const crumbs = element("ol");
    let calls = 0;
    let staleWith = null;
    const view = {
      async render(target, route, ctx) {
        calls += 1;
        if (calls === 1) {
          target.replaceChildren(common.freshness("active", true, ""));
          ctx.read(true);
        } else {
          ctx.failedRead({ path: "./v1/runs/r", status: 503 });
        }
      },
      stale(target, info) {
        staleWith = info;
      },
    };
    const shell = makeShell({ main, crumbs, forRoute: () => view, visible: () => false, random: () => 0, clock: () => "8:00:00 PM" });
    const token = await shell.show({ view: "run", run: "r" });
    check(token.target.querySelectorAll(".freshness .live-dot").length === 1, "live after a good read");
    await shell.refresh();
    check(staleWith && typeof staleWith.lastGood === "number", "the view was drawn as last known");
    staleWith = null;
    shell.tick();
    check(staleWith === null, "the tick does not rebuild the view");
    check(token.target.querySelectorAll(".freshness .live-dot").length === 0, "the read line lost its dot");
    check(token.target.querySelector(".freshness").textContent.startsWith("Refresh failed"), "the read line says so");
    check(token.trouble.textContent === "Read failed (./v1/runs/r answered 503), trying again in 5 s. Last successful read at 8:00:00 PM.",
      token.trouble.textContent);
    shell.leave();
  },

  async "the heatmap draws what logic decides: its summary, legend and label, and says when the store holds no counts"() {
    const columns = [{ first: 0, last: 4, steps: 5, no_tokens: 0, tokens: [5, 5], low: [0, 0.5], high: [0.5, 1] }, null];
    const answers = [
      { router: "g", experts: 2, from_step: 0, to_step: 10, width: 5, downsampled: true, columns, of: 5, left_out: 0, first_left_out: null },
      { router: "g", experts: null, columns: [], of: 0, left_out: 0, first_left_out: null },
      null,
      "fail",
    ];
    answers[2] = answers[0];
    const asked = [];
    const before = globalThis.fetch;
    globalThis.fetch = async (path) => {
      asked.push(path);
      const answer = answers[asked.length - 1];
      if (answer === "fail") return { ok: false, status: 503, json: async () => ({ error: { code: "store_unavailable", message: "m" } }) };
      return { ok: true, status: 200, json: async () => answer };
    };
    const part = element("section");
    const spec = L.routerFor({ kind: "starved_experts", experts: [{ router: "g", expert: 1 }] });
    const heat = routerHeatmap(part, { run: "r", rank: 0, spec, extent: { first: 0, last: 9 }, span: { first: 3, last: 9 }, cls: "anomaly",
      step: 3, ctx: { current: () => true } });
    await heat.draw(null);
    check(asked[0] === "./v1/runs/r/ranks/0/router?" + L.routerQuery("g", { from: 0, to: 10, points: 1000 - 64 - 8 }), asked[0]);
    const lines = Array.from(part.querySelectorAll(".heatmap-summary li")).map((li) => li.textContent);
    const want = L.heatmapSummary(answers[0], spec);
    const unavailable = () => {
      check(heat.canvas.hidden && part.querySelector(".heatmap-hover").hidden && part.querySelector(".heatmap-legend").hidden,
        "no blank canvas, hint or swatches without a usable context");
      check(!heat.geometry() && !heat.hit({ clientX: 70, clientY: 20 }), "an unpainted cell cannot be selected");
    };
    unavailable();
    check(lines.length === want.length && lines.every((line, at) => line === want[at]), "the summary is logic's: " + lines.join(" | "));
    check(lines.some((line) => line.startsWith("Expert 1 (starved): no token on a step")), "the named expert, from 1");
    const legend = Array.from(part.querySelectorAll(".heatmap-legend li")).map((li) => li.textContent);
    check(legend.join("|") === L.heatmapLegend(heatScale(false)).map((item) => item.label).join("|"), legend.join("|"));
    const label = part.querySelector("canvas.heatmap-canvas").getAttribute("aria-label");
    check(label === L.heatmapLabel("g", { first: 0, last: 9 }, L.heatmapRows(2, spec, 360, 1)) && label.includes(", one row an expert;"), "the label: " + label);
    check(part.querySelector("h2").textContent === L.heatmapTitle("g"), "the title");
    await heat.draw({ from: 2, to: 6 });
    check(asked[1].includes("from_step=2&to_step=7"), asked[1]);
    check(part.querySelector(".heatmap-summary").textContent === L.heatmapSummary(answers[1], spec).join(""), "no counts said");
    check(part.querySelector("canvas.heatmap-canvas").hidden === true, "no empty heatmap drawn");
    part.querySelector("canvas.heatmap-canvas").getContext = () => null;
    await heat.draw(null);
    check(part.querySelectorAll(".heatmap-summary li").length === want.length, "drawn again");
    unavailable();
    heat.repaint();
    check(part.querySelector(".heatmap-summary").textContent === want.join(""), "the summary survives an unavailable 2D context");
    await heat.draw(null);
    check(part.querySelector(".error") !== null, "the failed read is said");
    check(part.querySelectorAll(".heatmap-summary li").length === 0 && part.querySelectorAll(".heatmap-legend li").length === 0,
      "no summary or legend of an earlier read stays under a failed one");
    heat.release();
    globalThis.fetch = before;
  },

  async "a band is painted with its members' lowest and highest share, recorded through a stand-in canvas"() {
    const experts = 384;
    const even = 1 / experts;
    const low = new Array(experts).fill(even);
    const high = new Array(experts).fill(even);
    low[1] = 0;
    const answer = { router: "g", experts, from_step: 0, to_step: 10, width: 10, downsampled: true, of: 10, left_out: 0, first_left_out: null,
      columns: [{ first: 0, last: 9, steps: 10, no_tokens: 0, tokens: new Array(experts).fill(10), low, high }] };
    const before = globalThis.fetch;
    globalThis.fetch = async () => ({ ok: true, status: 200, json: async () => answer });
    const calls = [];
    const state = {};
    const recorder = new Proxy(state, {
      get(target, name) {
        if (name === "fillRect") return (x, y, w, hgt) => calls.push({ fill: target.fillStyle, x, y, w, h: hgt });
        if (name in target) return target[name];
        return () => {};
      },
      set(target, name, value) {
        target[name] = value;
        return true;
      },
    });
    const part = element("section");
    const spec = L.routerFor({ kind: "starved_experts", experts: [{ router: "g", expert: 200, window_share: 0 }] });
    const heat = routerHeatmap(part, { run: "r", rank: 0, spec, extent: { first: 0, last: 9 }, span: { first: 3, last: 9 }, cls: "anomaly",
      step: 3, ctx: { current: () => true } });
    part.querySelector("canvas.heatmap-canvas").getContext = () => recorder;
    await heat.draw(null);
    const layout = L.heatmapRows(experts, spec, 360, 1);
    check(layout.banded && layout.rows[0].last >= 1, "expert 2 shares a band with expert 1");
    const painted = L.heatmapPaintRows(layout.rows, 16, 1);
    const fewer = [L.heatmapColour(-1, heatScale(false)), L.heatmapColour(-1, heatScale(true))];
    const firstBand = calls.filter((call) => call.y === painted[0].top && call.x >= 64 && fewer.includes(call.fill));
    check(firstBand.length === 1, "the first band's cell keeps expert 2's step with no token: " + JSON.stringify(calls.filter((call) => call.y === painted[0].top)));
    // The label for screen readers says the bands as the legend and the summary do, and which expert has a row of its own.
    const label = part.querySelector("canvas.heatmap-canvas").getAttribute("aria-label");
    check(label === L.heatmapLabel("g", { first: 0, last: 9 }, layout), "the label is logic's: " + label);
    const bands = L.heatmapBandWords(layout.band);
    const said = [label, ...[...part.querySelectorAll(".heatmap-legend li"), ...part.querySelectorAll(".heatmap-summary li")].map((li) => li.textContent)].filter((text) => text.includes(bands));
    check(said.length === 3 && label.includes("expert 200 has a row of its own") && !label.includes("one row an expert"), "the bands said alike: " + said.join(" | "));
    // The pointer at the middle of expert 200's painted row reads expert 200, from its client position and the canvas's
    // box (here 10.5 CSS pixels from the page's left and 30.25 from its top).
    const own = painted.find((place) => place.row.first === 199);
    const canvas = part.querySelector("canvas.heatmap-canvas");
    canvas.getBoundingClientRect = () => ({ left: 10.5, top: 30.25, width: canvas.width / window.devicePixelRatio, height: canvas.height / window.devicePixelRatio });
    canvas.listeners.pointermove[0]({ clientX: 510.5, clientY: 30.25 + (own.top + own.bottom) / 2 });
    const hovered = part.querySelector(".heatmap-hover").textContent;
    check(hovered.startsWith("Expert 200, step"), "the pointer reads the row under it: " + hovered);
    const below = painted[painted.indexOf(own) + 1];
    canvas.listeners.pointermove[0]({ clientX: 510.5, clientY: 30.25 + below.top + 0.25 });
    check(part.querySelector(".heatmap-hover").textContent.startsWith("Experts " + (below.row.first + 1) + " to "),
      "a quarter pixel under its edge reads the next row: " + part.querySelector(".heatmap-hover").textContent);
    canvas.listeners.pointerleave[0]({ pointerType: "mouse" });
    check(part.querySelector(".heatmap-hover").textContent === L.HEATMAP_HINT, "the hint again when the pointer leaves");
    // A touch reads the cell it lands on, and the words stay when the finger lifts and so leaves the canvas.
    canvas.listeners.pointerdown[0]({ pointerType: "touch", clientX: 510.5, clientY: 30.25 + (own.top + own.bottom) / 2 });
    canvas.listeners.pointerleave[0]({ pointerType: "touch" });
    check(part.querySelector(".heatmap-hover").textContent.startsWith("Expert 200, step"), "a touch's cell stays said: " + part.querySelector(".heatmap-hover").textContent);
    // At 2 screen pixels a CSS pixel a row's edge can lie on a half CSS pixel or a whole one. The pointer on the screen
    // pixel just above an edge (its client y half a CSS pixel less) reads the row above, on the one at the edge the row
    // below: rounding the position to a whole CSS pixel errs at a whole edge, cutting it errs at a half one.
    const ratioBefore = window.devicePixelRatio;
    window.devicePixelRatio = 2;
    canvas.getBoundingClientRect = () => ({ left: 10.5, top: 30, width: canvas.width / 2, height: canvas.height / 2 });
    await heat.draw(null);
    const halves = L.heatmapPaintRows(L.heatmapRows(experts, spec, 360, 2).rows, 16, 2);
    const edges = [halves.findIndex((place, index) => index > 0 && place.top % 1 === 0.5), halves.findIndex((place, index) => index > 0 && place.top % 1 === 0)];
    check(edges.every((at) => at > 0), "edges on a half and on a whole pixel at ratio 2");
    for (const at of edges) {
      for (const [shift, place] of [[-0.5, halves[at - 1]], [0, halves[at]]]) {
        canvas.listeners.pointermove[0]({ clientX: 510.5, clientY: 30 + halves[at].top + shift });
        const read = part.querySelector(".heatmap-hover").textContent;
        const band = place.row.last > place.row.first;
        check(read.startsWith((band ? "Experts " : "Expert ") + (place.row.first + 1) + (band ? " to " : ",")), shift + " from the edge at " + halves[at].top + " reads " + read);
      }
    }
    const pointer = { clientX: 510.5, clientY: 30 + halves[0].top + 0.25 };
    const summary = part.querySelector(".heatmap-summary").textContent;
    const hover = part.querySelector(".heatmap-hover");
    const lost = () => {
      check(canvas.hidden && hover.hidden && !heat.geometry() && !heat.hit(pointer), "a lost surface has no live hit target");
      check(part.querySelector(".heatmap-summary").textContent === summary, "context loss preserves the summary");
    };
    const restored = () => {
      check(!canvas.hidden && !hover.hidden && heat.geometry() && heat.hit(pointer), "the restored surface accepts a fresh hit");
      canvas.listeners.pointermove[0](pointer);
      check(hover.textContent !== L.HEATMAP_HINT, "pointing reads a cell again");
    };
    restored();
    canvas.getContext = () => null;
    heat.repaint();
    lost();
    canvas.getContext = () => recorder;
    heat.repaint();
    restored();
    canvas.oncontextlost();
    lost();
    canvas.oncontextrestored();
    restored();
    window.devicePixelRatio = ratioBefore;
    heat.release();
    globalThis.fetch = before;
  },

  "the heatmap's file holds no words of its own: every string in it is a name, a token or the failed read's words"() {
    const code = strip(readFileSync(drawers[0], "utf8"));
    const allowed = new Set(["./api.js","./dom.js","./logic.js","./ribbon.js","--heat-low","--heat-mid","--heat-high","canvas","heatmap-swatch","aria-hidden","true","2d","idle","--rule","--soft","div","heatmap","heatmap-canvas","img","p","heatmap-hover","aria-live","polite","ul","heatmap-legend","heatmap-summary","chart-head","h2","label","span","soft small"," rank ","read","--ink","--font","right","middle","600 ","","11px ","--","unknown","soft","center","top","li","aria-label","pointermove","pointerdown","pointerleave","touch","function","runs","ranks","router","?","error","code","the router's counts"," ","answered "," (",")","did not answer",".","hatch","dots"]);
    const own = [...code.matchAll(/"([^"\\]*)"/g)].map((m) => m[1]).filter((text) => !allowed.has(text));
    check(!own.length, "words written in heatmap.js, not in logic.js: " + own.join(" | "));
    check(!/'[^']*[a-z]{3}[^']*'|`[^`]*[a-z]{3}/i.test(code.replace(/"[^"]*"/g, "")), "no other quotes in heatmap.js");
  },

  async "every view module loads with the names it imports"() {
    for (const name of files) await import(new URL("../../ui/js/views/" + name, import.meta.url));
  },

  "report logic depends only on words"() {
    const reports = strip(readFileSync(new URL("../../ui/js/logic/reports.js", import.meta.url), "utf8"));
    for (const [, path] of reports.matchAll(/^\s*import\s+(?:[^;]+?\s+from\s+)?["']([^"']+)["']/gm)) {
      if (path !== "./words.js") throw new Error("report logic imports " + path);
    }
  },

  "no view decides a mark, a caption or a fact itself"() {
    const found = [];
    for (const path of [...files.map((name) => folder + name), ...drawers]) {
      const code = strip(readFileSync(path, "utf8"));
      const patterns = drawers.includes(path) ? [...DECISIONS, ...HEATMAP_DECISIONS] : DECISIONS;
      for (const pattern of patterns) if (pattern.test(code)) found.push(path.split("/").pop() + ": " + pattern);
    }
    if (found.length) throw new Error("decided in a view, not in logic.js: " + found.join("; "));
  },

  "the check finds a decision written in a view"() {
    const bad = 'const mark = judged ? "clear" : "none"; caption.textContent = "Every stored step judged.";';
    const hits = DECISIONS.filter((pattern) => pattern.test(bad));
    if (hits.length < 2) throw new Error("the check missed a decision");
    const guided = 'if (!incident.guidance) part.append(h("p", null, "No guidance is stored with this incident."));';
    if (DECISIONS.filter((pattern) => pattern.test(guided)).length < 2) throw new Error("the check missed a guidance decision");
  },

  async "a view's release that throws is reported once, the releases after it still run, and the next view shows"() {
    const reported = [];
    const before = console.error;
    console.error = (...args) => reported.push(args);
    try {
      const failure = new Error("cannot release");
      let released = 0;
      const leaving = {
        async render(target, route, ctx) {
          ctx.onTeardown(() => { throw failure; });
          ctx.onTeardown(() => { released += 1; });
          target.replaceChildren(element("p"));
          ctx.read(false);
        },
      };
      const next = {
        async render(target, route, ctx) {
          const line = element("p");
          line.textContent = "the next view";
          target.replaceChildren(line);
          ctx.read(false);
        },
      };
      const main = element("main");
      const shell = makeShell({ main, crumbs: element("ol"), forRoute: (route) => (route.view === "next" ? next : leaving), visible: () => false });
      await shell.show({ view: "leaving" });
      await shell.show({ view: "next" });
      check(released === 1, "the release after the failing one ran: " + released);
      check(main.textContent.includes("the next view"), "the next view shows: " + main.textContent);
      check(reported.length === 1 && reported[0].includes(failure), "the failure is reported with its error: " + reported.length);
      await shell.show({ view: "leaving" });
      await shell.show({ view: "next" });
      check(released === 2, "released again: " + released);
      check(reported.length === 1, "the same failure is not reported again: " + reported.length);
      shell.leave();
    } finally {
      console.error = before;
    }
  },

  async "a visibility refresh asked while a read is in flight runs once that read ends"() {
    let isVisible = false;
    let release;
    let renders = 0;
    const view = {
      async render(target, route, ctx) {
        renders += 1;
        if (renders === 1) {
          await new Promise((resolve) => { release = resolve; });
        }
        ctx.read(true);
      },
    };
    const shell = makeShell({ main: element("main"), crumbs: element("ol"), forRoute: () => view, visible: () => isVisible });
    const shown = shell.show({ view: "run", run: "r" });
    while (!release) await Promise.resolve();
    isVisible = true;
    // Refresh asked while render #1 is still running: must queue and run render #2 once #1 finishes.
    shell.refresh();
    release();
    await shown;
    await new Promise((resolve) => setTimeout(resolve, 10));
    check(renders === 2, "queued visibility refresh ran once in-flight read ended: " + renders);
    shell.leave();
  },
};
