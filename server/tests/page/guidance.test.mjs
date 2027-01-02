// The guidance a judge's report stores with an incident, on the incident page: logic.guidanceView lays it out, the view
// only draws it. The fixtures are guidance objects as the SDK's catalog makes them (with its sanitizer), for a
// non-finite loss and a gradient spike recorded on the same update with an identical, a different and no verified
// batch, a kind the catalog does not know, and a kind whose incident names no attempt.

import { readFileSync } from "node:fs";

import { onOpenPage, runAnswers } from "./open-page.mjs";
import { installFakeDom } from "./fake-dom.mjs";
import * as L from "../../ui/js/logic.js";

installFakeDom();
const { guidancePart } = await import("../../ui/js/views/incident.js");

const STORED = JSON.parse(readFileSync(new URL("./guidance-fixtures.json", import.meta.url), "utf8"));
const CATALOG = JSON.parse(readFileSync(new URL("./guidance-catalog.json", import.meta.url), "utf8"));
const HOSTILE = "<img src=x onerror=alert(1)>";
// The planted run text as the judge stores it: its direction mark and control character given as their escapes.
const STORED_TEXT = HOSTILE + "\\u202eevil\\x07";
// The decision's words for the three ways the batches of findings on one update compare.
const OUTCOMES = {
  identical: "Verified identical whole-update batch on every member.",
  different: "Not batch-grouped: verified batch differs across members.",
  unavailable: "Not batch-grouped: batch identity unavailable or unverified on one or more members; cannot determine whether they share a batch.",
};

function equal(actual, expected, what) {
  const [a, b] = [JSON.stringify(actual), JSON.stringify(expected)];
  if (a !== b) throw new Error((what ? what + ": " : "") + "got " + a + ", wanted " + b);
}

function check(ok, what) {
  if (!ok) throw new Error(what);
}

const copy = (value) => JSON.parse(JSON.stringify(value));
const loss = (guidance) => ({ kind: "non_finite", class: "invariant", rank: 0, step: 27, attempt: 2, guidance: copy(guidance) });
const part = (view, heading) => view.parts.find((p) => p.heading === heading).lines;

function walk(node, seen) {
  if (node.nodeType !== 1) return;
  seen.push(node);
  for (const child of node.childNodes) walk(child, seen);
}

export const tests = {
  "gradient guidance presents a verified block boundary and withholds incomplete or displaced evidence": onOpenPage(async page => {
    const g = copy(STORED.identical[0]);
    g.location.microbatch = copy(CATALOG.find(item => item.kind === "non_finite" && item.location.step === 7).location.microbatch);
    g.location.step = g.timing.first_affected_step = g.timing.detected_at_step = 42;
    const examples = ["blocks.0.weight", "blocks.1.weight", "blocks.2.weight"];
    g.observed = { summary: "Recorded forward statistics were finite. Blocks 0–17 each had a non-finite gradient norm. " +
      "Recorded gradient norms in blocks 18–35 were finite.", facts: [] };
    const value = { status: "observed", affected: [0, 17], finite: [18, 35], boundary: [17, 18],
      coverage: { blocks: 36, expected: 36, observed: 36, frozen: 0, non_finite: 18 },
      timing: "optimizer_pre", examples, shared: false };
    const entry = { name: "evidence.gradient_boundary", status: "present", step: 42, value, note: null };
    g.supporting_measurements = [entry];
    g.next_check.action = "Replay step 42.";
    const batch = { rank: 0, attempt: 2, step: 42, step_skipped: false, microbatches: null, train_batches: null,
      batch_hash: null, references: [], incomplete: ["microbatches_unknown", "no_batch_notes", "hash_unavailable", "references_unavailable"] };
    const gradients = Array.from({ length: 18 }, (_, i) => "blocks." + i + ".weight");
    const incident = { kind: "non_finite", rank: 0, attempt: 2, step: 42, batch, layers: [], gradients, guidance: g };
    const display = () => guidancePart(incident).textContent;
    const text = display();
    for (const reading of ["0–17", "18–35", "17 and 18", "36/36", "18 non-finite", "before the optimizer step", ...examples]) {
      check(text.includes(reading), reading);
    }
    check(guidancePart(incident).querySelector("strong")?.textContent.includes("17 and 18"), "first inspection");
    equal(text.split("0–17").length, 2, "single range summary");
    check(!text.includes("gradient_boundary"), "raw record");
    const masked = copy(incident);
    const label = "stack.0.weight";
    masked.gradients[0] = masked.guidance.supporting_measurements[0].value.examples[0] = label;
    const other = "prompting.2.weight";
    masked.gradients[2] = masked.guidance.supporting_measurements[0].value.examples[2] = other;
    masked.guidance.location.entities.parameters = [label, other];
    masked.guidance.observed.facts = [{ label: "Affected", source_field: "gradients", value: [label] }];
    const redacted = guidancePart(masked).textContent;
    check(redacted.includes("17 and 18") && redacted.includes("36/36") && redacted.includes(examples[1]) &&
      redacted.includes(g.next_check.action) && !redacted.includes(label) && !redacted.includes(other), "only the protected label is withheld");

    const run = "gradient-owners";
    const peer = copy(masked);
    peer.rank = peer.batch.rank = peer.guidance.location.rank = peer.guidance.location.ranks[0] = 1;
    const incidents = [masked, peer];
    const observed = masked.guidance.supporting_measurements[0].value;
    const proof = { run_id: run, rank: 0, attempt: 2, step: 42, value: Object.fromEntries(Object.entries(observed).reverse()) };
    const report = { run_id: run, incidents: [masked], gradient_boundary: proof, gradient_layout_digest: "0123456789abcdef" };
    let last = 42;
    const paths = page.serve(path => runAnswers(run, { attempt: 2, last, ranks: [0, 1], incidents, report })(path));
    const { main, shell } = await page.open({ view: "incident", run, key: L.incidentKey(masked), local: true }, { polls: false });
    const lead = () => main.querySelector("section.guidance")?.querySelector("strong")?.textContent;
    check(lead()?.includes("17 and 18") && !main.textContent.includes(label), "independent peer and protected incident fields");
    const reads = () => paths.filter(path => path.endsWith("/report")).length;
    async function update(owners, visible) {
      const before = reads();
      report.incidents = owners;
      last++;
      await shell.refresh();
      equal(reads(), before + 1, "one owner request");
      equal(!!lead(), visible, "recommendation follows the unique current owner");
    }
    await update([masked, copy(masked)], false);
    await update([masked], true);
    await update([masked, { ...masked, step: 41 }], false);
    for (const replacement of [null, { ...proof, rank: 1 }, { ...proof, attempt: 1 }, { ...proof, step: 41 },
      { ...proof, run_id: "other" }, { ...proof, value: { ...observed, shared: true } }]) {
      report.gradient_boundary = replacement;
      await update([masked], false);
    }
    report.gradient_boundary = proof;
    delete report.gradient_layout_digest;
    await update([masked], false);
    report.gradient_layout_digest = "0123456789abcdef";
    await update([masked], true);
    shell.shown().ctx.reportChanged();
    check(!lead() && !main.textContent.includes("0–17"), "changed owner withdraws all boundary claims");
    await update([masked], true);
    incidents.push(copy(masked));
    await shell.refresh();
    check(!lead(), "duplicate rank evidence cannot recommend a boundary");

    const limit = [...gradients, ...Array.from({ length: 988 }, (_, i) => "other." + i), "<total before clipping>"];
    equal(L.guidanceView({ ...incident, gradients: limit }).lead, L.guidanceView(incident).lead, "pre-clip total at the limit");
    for (const change of [
      (i, v) => v.coverage.observed--, (i, v) => v.finite[0]++, (i, v) => v.boundary.reverse(),
      (i, v) => v.examples[1] = i.gradients[1] = "secret", (i, v) => v.examples[2] = "blocks.20.weight",
      i => i.guidance.location.rank++, i => i.batch.attempt++, i => i.guidance.supporting_measurements[0].step++,
      i => i.gradients[17] = i.gradients[16], i => i.gradients.push(i.gradients[0]), i => i.gradients.push(null),
      i => i.gradients[17] = "<missing>", i => i.gradients[17] = "", i => i.gradients[17] = "secret",
      i => i.gradients[17] = "w".repeat(129), i => i.gradients.push("<total>"), i => i.gradients[17] = "<total before clipping>",
      i => i.gradients = [...limit, "extra"], i => i.step_skipped = 0,
      i => i.step_skipped = true, i => i.layers.push("blocks.4"), i => i.training_loss = { value: "nan" },
      i => i.guidance.supporting_measurements.push(copy(entry)),
    ]) {
      const changed = copy(incident);
      change(changed, changed.guidance.supporting_measurements[0].value);
      equal(L.guidanceView(changed).parts, [], String(change));
    }
    Object.assign(value, { shared: true, timing: "unknown" });
    Object.assign(value.coverage, { frozen: 1, expected: 37 });
    entry.note = "A shared block's norms cannot identify a particular invocation.";
    const shared = display();
    check(shared.includes("36/37") && shared.includes("1 frozen") && shared.includes("timing unknown") &&
      shared.includes(entry.note) && !shared.includes("before the optimizer step"), "limited timing and shared scope");
    g.observed.summary = "Gradient norms were non-finite.";
    entry.status = "unavailable";
    entry.value = { status: "unavailable", reason: "incomplete_coverage" };
    entry.note = null;
    const missing = display();
    check(missing.includes("incomplete coverage") && !missing.includes("17 and 18") &&
      missing.includes(g.next_check.action), "preserve replay without a boundary");
  }),

  "a long qualification keeps its own keyboard disclosure through a new snapshot and Back": onOpenPage(async page => {
    const run = "qualification";
    const guidance = copy(STORED.limits);
    const sentence = "Training norm before clipping. ".repeat(9);
    guidance.timing.lag_basis = sentence;
    guidance.coverage_limits.scope_limit = sentence;
    guidance.cannot_conclude = Array(2).fill(sentence);
    const incident = { kind: "hardware_errors", step: 4, attempt: 1, rank: 0, xid: [79], guidance };
    let last = 9;
    page.serve(path => runAnswers(run, { last, incidents: [incident], report: { run_id: run, judge_revision: 8 } })(path));
    const route = { view: "incident", run, key: L.incidentKey(incident), local: true };
    const { main, shell } = await page.open(route, { polls: false });
    const lines = () => Array.from(main.querySelectorAll(".guidance-line"));
    const previous = lines().at(-1);
    const keys = lines().map(line => line.getAttribute("data-fold"));
    check(keys.length >= 4 && keys.every(key => key && !/Training/.test(key)) && new Set(keys).size === keys.length, "unique private-safe keys");
    previous.open = true;
    previous.listeners.toggle[0]();
    previous.querySelector("summary").focus();
    last++;
    await shell.refresh();
    check(lines().at(-1) !== previous, "advanced snapshot");
    const restored = () => {
      const line = lines().at(-1);
      check(line.open && line.querySelector("summary") === document.activeElement, "open and focused");
      check(!lines().at(-2).open, "no spill to another qualification");
    };
    restored();
    await shell.show({ view: "ranks", run });
    await shell.show(route);
    restored();
  }),

  "long report qualifications expand from a bounded safe preview with no private suffix"() {
    const stored = copy(STORED.limits);
    const intro = "Recorded total norm. ".repeat(10);
    stored.timing.lag_basis = intro + "Before clipping.";
    stored.coverage_limits.scope_limit = intro + "Counts only total-norm spikes.";
    stored.cannot_conclude = [intro + "No cause established.", intro + "/private/user/filename"];
    stored.incomplete_evidence_notes = [intro + "sample_id=9912345", "x".repeat(6000) + "beyond-cap"];
    const section = guidancePart(loss(stored));
    const lines = Array.from(section.querySelectorAll(".guidance-line"));
    for (const suffix of ["Before clipping.", "Counts only total-norm spikes.", "No cause established."]) {
      const line = lines.find(n => n.textContent.includes(suffix));
      check(line && !line.open && line.querySelector("summary").textContent.length <= 160, suffix);
    }
    check(!/private\/user|9912345|beyond-cap/.test(section.textContent), "private suffix or excess content");
  },

  "missing measurements remain distinct from a recorded zero"() {
    const stored = copy(STORED.identical[0]);
    stored.observed.facts = [null, 0].map((value) => ({ label: "Reading", source_field: "ecc", value }));
    const evidence = part(L.guidanceView(loss(stored)), "Observed");
    equal(evidence.slice(1), ["Reading: unavailable [ecc]", "Reading: 0 [ecc]"]);
  },
  "the stored guidance is laid out in its nine parts, in the guidance's order, each from its stored text"() {
    const stored = STORED.identical[0];
    const view = L.guidanceView(loss(stored));
    equal(view.sentence, null, "no sentence in place of the guidance");
    equal(view.parts.map((p) => p.heading), ["Observed", "Supporting measurements", "Location and batch", "Timing", "Coverage limits",
      "Possible explanations", "Next check", "Cannot conclude", "Incomplete evidence"], "the headings");
    equal(part(view, "Observed")[0], stored.observed.summary, "the observed summary");
    equal(part(view, "Observed").length, 1 + stored.observed.facts.length, "one line a fact");
    equal(part(view, "Possible explanations"), [stored.hypotheses.disclaimer, ...stored.hypotheses.items.map((i) => i.statement)],
      "the disclaimer first, then each hypothesis");
    equal(part(view, "Possible explanations")[0], "Possible explanations — hypotheses only, not established causes.", "the stored disclaimer");
    equal(part(view, "Next check")[0], stored.next_check.action, "the next check");
    equal(part(view, "Cannot conclude"), stored.cannot_conclude, "what cannot be concluded");
    equal(part(view, "Location and batch")[0], "Scope rank; rank 0; attempt 2; step 27", "the location");
    check(part(view, "Location and batch")[1].startsWith("Batch: verified; hash v2:000000000000101b; 2 of 2 microbatches noted"), "the batch");
    equal(part(view, "Timing")[0].split("; ").slice(0, 2), ["first affected step 27", "detected at step 27"], "the steps of the timing");
    check(part(view, "Coverage limits")[0] === "Proven tier cpu; kind check checked; report static_snapshot", "the limits and proof tier");
  },

  "each of the three batch outcomes of one update reads the decision's own sentence, and each finding keeps its own batch"() {
    for (const [name, sentence] of Object.entries(OUTCOMES)) {
      const [first, second] = STORED[name].map((g) => L.guidanceView(loss(g)));
      for (const view of [first, second]) {
        const lines = part(view, "Supporting measurements").filter((line) => line.startsWith("co_occurring_at_step"));
        equal(lines.length, 1, name + ": one reference to the other finding");
        check(lines[0].endsWith(". " + sentence), name + ": " + lines[0]);
        for (const other of Object.values(OUTCOMES)) if (other !== sentence) check(!lines[0].includes(other), name + " says " + other);
      }
      // The spike shows its own batch, or none: never the loss's.
      const spikeBatch = part(second, "Location and batch").find((line) => line.startsWith("Batch: "));
      equal(spikeBatch.split(";")[0], name === "unavailable" ? "Batch: unavailable" : "Batch: verified", name + ": the spike's own batch");
      check(name !== "unavailable" || !spikeBatch.includes("hash"), "the spike without a batch is given the loss's hash");
    }
  },

  "no guidance, and guidance not of the form the page reads, each say so in the page's own sentence and show no part"() {
    const cases = [
      [{ kind: "non_finite", class: "invariant", rank: 0, step: 27 }, L.GUIDANCE_NONE],
      [{ kind: "grad_spike", class: "anomaly", rank: 0, step: 27, guidance: null }, L.GUIDANCE_NONE],
      [{ kind: "job_stalled", class: "observation", step: 27 }, L.GUIDANCE_NONE],
      [{ kind: "replica_drift", class: "anomaly", step: 27 }, L.GUIDANCE_NONE],
      [{ kind: "a_later_kind", class: "anomaly", step: 27 }, L.GUIDANCE_NONE],
      [loss({ ...STORED.identical[0], guidance_version: 2 }), L.GUIDANCE_UNREAD],
      [loss({ ...STORED.identical[0], hypotheses: { items: STORED.identical[0].hypotheses.items } }), L.GUIDANCE_UNREAD],
      [loss({ ...STORED.identical[0], next_check: { inspect: [] } }), L.GUIDANCE_UNREAD],
      [{ ...loss(STORED.identical[0]), guidance: "Inspect it." }, L.GUIDANCE_UNREAD],
      [{ ...loss(STORED.identical[0]), guidance: [] }, L.GUIDANCE_UNREAD],
    ];
    for (const [incident, sentence] of cases) equal(L.guidanceView(incident), { sentence, parts: [] }, JSON.stringify(incident).slice(0, 80));
    const withheld = L.guidanceView(loss(null));
    check(withheld.sentence && ![L.GUIDANCE_NONE, L.GUIDANCE_UNREAD].includes(withheld.sentence), "withheld boundary");
    equal(withheld.parts, [], "no unverified recommendation");
    equal([L.GUIDANCE_NONE, L.GUIDANCE_UNREAD], [
      "No guidance is stored with this incident. The judge stores none for some kinds of incident; for the others it was cut to fit the server's size limit, or none could be made.",
      "The guidance stored with this incident is not in the form this page reads (guidance version 1), so it is not shown.",
    ], "the words");
  },

  "a kind the catalog does not know shows its stored fallback as stored, with no explanation of the page's own"() {
    const stored = STORED.unknown;
    const view = L.guidanceView({ kind: "future_kind", class: "anomaly", rank: 0, step: 5, guidance: copy(stored) });
    equal(part(view, "Possible explanations"), [stored.hypotheses.disclaimer], "only the stored words that none is offered");
    equal(part(view, "Incomplete evidence"), stored.incomplete_evidence_notes, "the stored notes");
    equal(part(view, "Next check")[0], stored.next_check.action, "the stored check of the raw record");
  },

  "a value the guidance does not give reads as not known, never as the incident's own"() {
    const stored = copy(STORED.no_attempt);
    stored.timing.first_affected_step = null;
    stored.location.step = null;
    const view = L.guidanceView({ kind: "loss_scale_trouble", class: "anomaly", rank: 0, step: 7, attempt: 3, guidance: stored });
    equal(part(view, "Location and batch")[0], "Scope rank; rank 0; no attempt named; no step named", "the location");
    equal(part(view, "Timing")[0].split("; ")[0], "first affected step not known", "the timing");
  },

  "a long part shows its first forty lines and keeps every other line in a closed fold that says how many"() {
    const stored = copy(STORED.identical[0]);
    const planted = (n) => Array.from({ length: n }, (_, i) => ({ name: "planted " + (i + 1), status: "present", value: null, step: null, note: null }));
    const measured = (n) => {
      stored.supporting_measurements = planted(n);
      return L.guidanceView(loss(stored)).parts.find((p) => p.heading === "Supporting measurements");
    };
    const words = (n) => planted(n).map((m) => m.name + " (present)");
    equal([measured(40).lines, measured(40).more], [words(40), null], "forty lines need no fold");
    equal([measured(41).lines, measured(41).more], [words(40), { summary: "and 1 more line", lines: words(41).slice(40) }], "one more");
    equal([measured(1000).lines, measured(1000).more], [words(40), { summary: "and 960 more lines", lines: words(1000).slice(40) }], "every other line");
    stored.supporting_measurements = planted(45);
    const fold = guidancePart(loss(stored)).querySelector("details.guidance-more");
    check(fold && !fold.open && !fold.hasAttribute("open"), "a closed native fold");
    equal(fold.querySelector("summary").textContent, "and 5 more lines", "its summary");
    equal(Array.from(fold.querySelectorAll("li"), (n) => n.textContent), words(45).slice(40), "its lines");
  },

  "the parts that limit what may be concluded are drawn whole, however long"() {
    const stored = copy(STORED.identical[0]);
    stored.coverage_limits.not_checked_reasons = Array.from({ length: 1000 }, (_, i) =>
      ({ check: "layers", reason: "planted " + (i + 1), records: null, first_step: null, parameters: [], ranks: [] }));
    stored.coverage_limits.missing_ranks = [1];
    stored.cannot_conclude = Array.from({ length: 1000 }, (_, i) => "cannot " + (i + 1));
    stored.incomplete_evidence_notes = Array.from({ length: 1000 }, (_, i) => "note " + (i + 1));
    const view = L.guidanceView(loss(stored));
    const coverage = view.parts.find((p) => p.heading === "Coverage limits");
    equal([coverage.more, coverage.lines.length, coverage.lines[coverage.lines.length - 1]], [null, 1004, "Missing ranks: 1"], "coverage limits");
    equal(coverage.lines.filter((line) => line.startsWith("Not checked (layers): planted ")).length, 1000, "every reason");
    for (const heading of ["Cannot conclude", "Incomplete evidence"]) {
      const whole = view.parts.find((p) => p.heading === heading);
      equal([whole.more, whole.lines.length], [null, 1000], heading);
    }
    equal(guidancePart(loss(stored)).querySelectorAll(".guidance-more").length, 0, "all warnings present");
  },

  "the lines that limit a conclusion are drawn word for word from the stored guidance, its run text as text"() {
    const stored = STORED.limits;
    const view = L.guidanceView({ kind: "non_finite", class: "invariant", rank: 0, step: 27, guidance: copy(stored) });
    const coverage = part(view, "Coverage limits");
    for (const line of ["Not checked (layers): planted reason " + STORED_TEXT + "; 3 record(s); from step 5; parameters " +
      JSON.stringify(["p." + STORED_TEXT]), "Missing ranks: 1, 2", "Stopped ranks: 3"]) check(coverage.includes(line), "coverage limits: " + line);
    const place = part(view, "Location and batch");
    for (const line of ["Batch: partial; hash v2:000000000000101b; 2 of 2 microbatches noted; incomplete (references_partial)",
      "1 batch reference withheld.", "Entities: layers " + JSON.stringify([STORED_TEXT])]) {
      check(place.includes(line), "location and batch: " + line);
    }
    const section = guidancePart({ kind: "non_finite", class: "invariant", rank: 0, step: 27, guidance: copy(stored) });
    const nodes = [];
    walk(section, nodes);
    equal([...new Set(nodes.map((n) => n.tagName))].filter((t) => !["SECTION", "H2", "H3", "UL", "LI", "SUMMARY", "DETAILS"].includes(t)), [], "elements");
    check(Array.from(section.querySelectorAll("li"), (n) => n.textContent).filter((t) => t.includes(HOSTILE)).length >= 4, "the run text in its lines, as text");
  },

  "guidance withholds sample references, private fields and unsafe labels across evidence types"() {
    const stored = copy(STORED.limits);
    stored.location.microbatch.references = [{ mb: 0, ref: { ids: ["never-show"] } }];
    stored.location.entities = { sample_ids: [9912345], parameters: ["/private/user/param"] };
    stored.observed.facts = [{ label: "sample_id", value: 9912345, source_field: "sample_id" }];
    stored.supporting_measurements = [{ name: "sample_id", value: 9912345, note: "9912345", status: "available", step: 27 },
      { name: "scalars", status: "available", step: 27, note: null, value: [{ name: "sample_id", value: 9912345, median_before: 9912345 }] },
      { name: "training_loss", status: "available", step: 27, note: null,
      value: { name: "/private/user/objective", value: 10, prompt: "never-show" } }];
    const text = guidancePart(loss(stored)).textContent;
    check(!/never-show|9912345|private\/user/.test(text) && text.includes("withheld"), "redacted guidance");
  },

  "every guidance object the catalog makes is read whole, in its nine parts"() {
    check(CATALOG.length >= 100, "the catalog's objects: " + CATALOG.length);
    for (const [at, stored] of CATALOG.entries()) {
      const view = L.guidanceView({ kind: stored.kind, step: 1, guidance: copy(stored) });
      equal([view.sentence, view.parts.length], [null, 9], at + " " + stored.kind);
    }
  },

  "an element of a type the judge does not write, at any depth, reads the second sentence and nothing of the guidance is drawn"() {
    const cases = [
      ["coverage_limits", "not_checked_reasons", ["layers were not recorded"]],
      ["location", "microbatch", "incomplete_reasons", "no batch"],
      ["coverage_limits", "missing_ranks", "1"],
      ["coverage_limits", "stopped_ranks", 3],
      ["coverage_limits", "scope_limit", 7],
      ["next_check", "inspect", "the raw record"],
      ["next_check", "what_it_separates", 1],
      ["timing", "lag_basis", ["x"]],
      ["location", "microbatch", "references", { mb: 0 }],
      ["location", "entities", "layer.0"],
      ["location", "rank", "0"],
      ["timing", "first_affected_step", "27"],
      ["guidance_version", "1"],
      ["guidance_version", true],
      ["coverage_limits", "not_checked_reasons", [{ check: "layers", reason: 7, records: null, first_step: null, parameters: [], ranks: [] }]],
      ["cannot_conclude", [7]],
      ["supporting_measurements", ["a"]],
    ];
    for (const path of cases) {
      const stored = copy(STORED.limits);
      let place = stored;
      for (const key of path.slice(0, -2)) place = place[key];
      place[path[path.length - 2]] = path[path.length - 1];
      equal(L.guidanceView(loss(stored)), { sentence: L.GUIDANCE_UNREAD, parts: [] }, JSON.stringify(path));
    }
    const shown = copy(STORED.identical[0]);
    shown.observed.facts.push("a fact as text");
    shown.hypotheses.items.push(42);
    const view = L.guidanceView(loss(shown));
    equal([part(view, "Observed").at(-1), part(view, "Possible explanations").at(-1)], ["a fact as text", "42"], "a fact or a hypothesis not an object is shown as text, or as JSON text");
  },

  "a cross-rank finding the status serves draws its own stored guidance, and one that carries none says so"() {
    const kind = "batch_plan_mismatch";
    const reports = [0, 1].map((rank) => ({ rank, attempt: rank + 1, last_step: 2, not_checked: [] }));
    const stored = copy(STORED.identical[0]);
    stored.location = { ...stored.location, scope: "cross_rank", rank: null, ranks: [0, 1], attempt: null, step: 1 };
    const hit = { kind, category: "units", step: 1, ranks: [0, 1], planned: 16, observed: 14, unit: "rows", reason: "fewer", guidance: stored };
    const drift = { kind: "replica_drift", step: 2, ranks: [0, 1] };
    const result = { v: 1, scope: "job", launches: [], not_checked: [], incidents: [hit], check: { value: "checked", records: 3, pending: [] },
      categories: { units: { state: "matched" }, plan_inconsistent: { state: "matched" } } };
    const status = { replica: { made_with: { batch_plan: 1 }, covers: { 0: [1, 2], 1: [2, 2] }, batch_plan: result, replica_drift: [drift] } };
    const [plan, drifted] = L.mergeIncidents([], JSON.parse(JSON.stringify(status)), reports);
    equal([plan.kind, drifted.kind], [kind, "replica_drift"], "both served");
    const view = L.guidanceView(plan);
    equal(part(view, "Observed")[0], stored.observed.summary, "its own summary");
    equal(part(view, "Location and batch")[0], "Scope cross_rank; ranks 0, 1; no attempt named; step 1", "its own location");
    equal(L.guidanceView(drifted), { sentence: L.GUIDANCE_NONE, parts: [] }, "a cross-rank kind that carries none");
  },

  "run text is shown as the judge stored it, and a raw control or direction mark is given as its escape"() {
    const stored = STORED.unknown;
    const facts = part(L.guidanceView({ kind: "future_kind", step: 5, guidance: copy(stored) }), "Observed").slice(1);
    equal(facts, [HOSTILE + "\\u202eevil\\x07: " + HOSTILE + "\\u202eevil\\x07 [" + HOSTILE + "\\u202eevil\\x07]"], "the stored, escaped label");
    const raw = copy(stored);
    raw.observed.facts = [{ label: "a\u202eb\u0007\u2028c\td", value: 1, source_field: "x" }];
    equal(part(L.guidanceView({ kind: "future_kind", step: 5, guidance: raw }), "Observed")[1], "a\\u202eb\\x07\\u2028c\\td: 1 [x]", "made visible");
    equal(L.visibleText("plain words, — and …"), "plain words, — and …", "printable text unchanged");
  },

  "the members of an update are grouped as before whatever guidance each carries"() {
    const batch = { rank: 0, attempt: 101, step: 10, step_skipped: false, microbatches: 4, train_batches: 4,
      batch_hash: "v2:f68fa927b529f60f", incomplete: ["references_partial"],
      references: [{ mb: 0, ref: { indices: [40] } }, { mb: 2, ref: { indices: [42] } }] };
    const finding = (kind, guidance) => ({ kind, class: L.KIND_CLASS[kind], step: 10, rank: 0, batch: { ...batch },
      ...(guidance ? { guidance: copy(guidance) } : {}) });
    const shape = (rows) => rows.map((row) => [row.key, row.label, row.members.map((m) => m.kind)]);
    for (const name of Object.keys(OUTCOMES)) {
      const plain = shape(L.incidentRows("run", L.mergeIncidents([finding("non_finite"), finding("grad_spike")])));
      const guided = shape(L.incidentRows("run", L.mergeIncidents([finding("non_finite", STORED[name][0]), finding("grad_spike", STORED[name][1])])));
      equal(guided, plain, name);
      equal(plain[0][2], ["non_finite", "grad_spike"], "one group of both");
    }
  },

  "the view draws each part as a heading and lines of text, and hostile run text adds no element or attribute"() {
    const incident = { kind: "future_kind", class: "anomaly", rank: 0, step: 5, guidance: copy(STORED.unknown) };
    const section = guidancePart(incident);
    const view = L.guidanceView(incident);
    equal(Array.from(section.querySelectorAll("h3"), (n) => n.textContent), view.parts.map((p) => p.heading), "the headings");
    equal(Array.from(section.querySelectorAll("li"), (n) => n.textContent), view.parts.flatMap((p) => p.lines), "the lines");
    check(section.textContent.includes(HOSTILE), "the hostile label is shown as text");
    const nodes = [];
    walk(section, nodes);
    const tags = new Set(nodes.map((n) => n.tagName));
    const names = new Set(nodes.flatMap((n) => n.getAttributeNames()));
    equal([...tags].filter((t) => !["SECTION", "H2", "H3", "P", "UL", "LI", "DETAILS", "SUMMARY"].includes(t)), [], "elements not of the section's own");
    equal([...names].filter((n) => !["class", "id", "aria-labelledby", "data-fold"].includes(n)), [], "attributes not of the section's own");
    const none = guidancePart({ kind: "job_stalled", step: 5 });
    equal([none.querySelectorAll("h3").length, none.querySelector("p").textContent], [0, L.GUIDANCE_NONE], "the sentence in place of the parts");
  },
};
