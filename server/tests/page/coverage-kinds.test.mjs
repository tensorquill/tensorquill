// What the run view says of the kinds not checked: what could not be checked (coverage degraded), what is not checked yet
// and what was not set up (an optional measurement), each under its own heading; and of the thresholds the ranks' reports
// were judged under, between ranks and since the page first read each rank's report.

import { readFileSync } from "node:fs";
import * as L from "../../ui/js/logic.js";
import { readerFor } from "../../ui/js/run-data.js";

function equal(actual, expected, what) {
  if (JSON.stringify(actual) !== JSON.stringify(expected)) {
    throw new Error((what ? what + ": " : "") + "got " + JSON.stringify(actual) + ", wanted " + JSON.stringify(expected));
  }
}

function check(ok, what) {
  if (!ok) throw new Error(what);
}

const sections = (entries) => L.notCheckedSections(L.groupNotChecked(entries)).map((section) =>
  [section.heading, section.groups.map((group) => [group.reason, group.kinds.map((entry) => entry.kind)])]);

export const tests = {
  "the kinds not checked are said under what could not be checked, what is not checked yet and what was not set up"() {
    equal(sections([
      { kind: "memory_growth", reason: "needs system.cuda (system=True)", value: "not_configured", ranks: null },
      { kind: "grad_spike", reason: "not enough records yet", value: "insufficient", ranks: null },
      { kind: "non_finite", reason: "the loss could not be read", value: "unavailable", ranks: [1] },
      { kind: "batch_plan_mismatch", reason: "waits for the last step", value: "not_finished", ranks: null },
      { kind: "update_spike", reason: "modules not judged", value: "partial", ranks: null },
    ]), [
      ["Could not be checked", [["modules not judged", ["update_spike"]], ["the loss could not be read", ["non_finite"]]]],
      ["Not checked yet", [["not enough records yet", ["grad_spike"]], ["waits for the last step", ["batch_plan_mismatch"]]]],
      ["Not set up", [["needs system.cuda (system=True)", ["memory_growth"]]]],
    ]);
    // A value the page does not know is never put under a milder heading, and its value is said.
    equal(sections([{ kind: "loss_spike", reason: "a new reason", value: "half_checked", ranks: null }]),
      [["Could not be checked", [["a new reason (the check reads \"half_checked\")", ["loss_spike"]]]]]);
    equal(L.notCheckedSections([]), []);
  },

  "the checks every report lists as not checked by the server read as could not be checked, with no word of their value"() {
    // The two entries the judge puts in every rank report's not_checked (judge.py), as a real run's report holds them.
    const report = { rank: 0, attempt: 1, last_step: 79, kind_checks: { non_finite: { value: "checked" } }, not_checked: [
      { check: "flight_recorder", kinds: ["collective_hang", "collective_desync"],
        reason: "PyTorch's Flight Recorder dumps stay on the training nodes; python -m tensorquill reads them" },
      { check: "traincheck", kinds: ["traincheck_violation"], reason: "TrainCheck's results are not sent to the server; python -m tensorquill reads them" },
    ] };
    equal(sections(L.checkedParts([report], [], null).notChecked), [["Could not be checked", [
      ["PyTorch's Flight Recorder dumps stay on the training nodes; python -m tensorquill reads them", ["collective_desync", "collective_hang"]],
      ["TrainCheck's results are not sent to the server; python -m tensorquill reads them", ["traincheck_violation"]],
    ]]]);
  },

  "every value the page itself gives a check is one it knows"() {
    // Each value checked.js assigns: the third argument of note(), an object's value:, and the fallback of const value.
    const source = readFileSync(new URL("../../ui/js/logic/checked.js", import.meta.url), "utf8");
    const assigned = new Set();
    const literals = (text) => [...text.matchAll(/(?<!===\s?)"([a-z]+(?:_[a-z]+)*)"/g)].map((found) => found[1]);
    for (const [, rest] of source.matchAll(/\bnote\(\s*(?:"[a-z_]+"|[\w.?]+)\s*,\s*[^,]+,(.*)$/gm)) literals(rest).forEach((value) => assigned.add(value));
    for (const [, rest] of source.matchAll(/\bvalue:\s*([^,}]+)/g)) literals(rest).forEach((value) => assigned.add(value));
    for (const [, value] of source.matchAll(/const value = [^;]*:\s*"([a-z_]+)";/g)) assigned.add(value);
    for (const value of ["not_checked", "partial", "unknown", "not_finished", "unavailable"]) check(assigned.has(value), "the scan missed " + value + ": " + [...assigned]);
    const unknown = [...assigned].filter((value) => !L.KNOWN_VALUES.includes(value));
    equal(unknown, [], "values the page assigns and does not know");
  },

  "a kind one rank could not check and another did not set up is said as could not be checked"() {
    const report = (rank, value) => ({ rank, attempt: 1, last_step: 9, kind_checks: { attention_collapse: { value, reason: value === "unavailable" ? "the probe failed" : "needs probe with attention (probe=)" } } });
    const parts = L.checkedParts([report(0, "not_configured"), report(1, "unavailable")], [], null);
    equal(sections(parts.notChecked).map(([heading]) => heading), ["Could not be checked"]);
  },

  "a missing optional layer is a measurement not set up, and a missing rank leaves the run not judged whole, side by side"() {
    // Rank 0's report says the attention probe was not set up; rank 1 is stored but has no report at all.
    const ranks = L.joinRanks([
      { rank: 0, attempt: 1, last_step: 9, report: { attempt: 1, last_step: 9 } },
      { rank: 1, attempt: 1, last_step: 9, report: null },
    ], { ranks: [{ rank: 0, attempt: 1, last_step: 9 }, { rank: 1, attempt: 1, last_step: 9 }] });
    const reports = [{ rank: 0, attempt: 1, last_step: 9, kind_checks: { attention_collapse: { value: "not_configured", reason: "needs probe with attention (probe=)" }, non_finite: { value: "checked" } } }];
    const parts = L.checkedParts(reports, [], null);
    equal(sections(parts.notChecked), [["Not set up", [["needs probe with attention (probe=)", ["attention_collapse"]]]]], "the optional layer");
    const standing = L.clearStanding({ ranks, first: 0, last: 9, reading: { total: 1, read: 1, failed: [], pending: 0 }, count: parts.clear.length });
    equal([standing.mark, standing.whole], ["unknown", false], "the missing rank's run is not judged whole");
    check(L.ribbonCaptionText({ ranks, judged: 9, last: 9, incidents: [] }).includes("rank 1 has no current report"), "the missing rank is not named");
  },

  "the ranks' reports judged under other thresholds are said by group, with each name that differs and its value"() {
    const NOW = Date.UTC(2026, 11, 25, 10, 0, 0);
    const lines = (reports, first = new Map()) => L.thresholdLines({ reports, first, stale: null, now: NOW });
    const same = { grad_spike: 6, loss_spike: 4 };
    equal(lines([{ rank: 0, thresholds: same }, { rank: 1, thresholds: { loss_spike: 4, grad_spike: 6 } }]), [], "all alike, in any order");
    // 6 and 6.0 are one number; a name listed by one report and not by another differs.
    equal(lines([{ rank: 0, thresholds: same }, { rank: 2, thresholds: { grad_spike: 6.0, loss_spike: 4 } }, { rank: 1, thresholds: { grad_spike: 8 } }]),
      ["The ranks' reports were not judged under the same thresholds: ranks 0, 2 list grad_spike 6, loss_spike 4; rank 1 lists grad_spike 8, loss_spike not listed."],
      "two groups");
    equal(lines([{ rank: 0, thresholds: same }, { rank: 1 }]),
      ["The ranks' reports were not judged under the same thresholds: rank 0 lists grad_spike 6, loss_spike 4; rank 1 lists no thresholds."], "none listed");
    const many = Object.fromEntries(Array.from({ length: 8 }, (_, i) => ["t" + i, i]));
    equal(lines([{ rank: 0, thresholds: many }, { rank: 1, thresholds: {} }]),
      ["The ranks' reports were not judged under the same thresholds: rank 0 lists t0 0, t1 1, t2 2, t3 3, t4 4 and 3 more; rank 1 lists no thresholds."], "bounded");
  },

  "a rank's report judged under other thresholds than the first this page read of it says so, and goes on saying it"() {
    const NOW = Date.UTC(2026, 11, 25, 10, 0, 0);
    const READ = NOW - 60000;
    const at = "2026-12-25 09:59:00 UTC";
    const first = new Map([[0, { thresholds: { grad_spike: 6, loss_spike: 4 }, at: READ }]]);
    const line = (thresholds, stale = null) => L.thresholdLines({ reports: [{ rank: 0, thresholds }], first, stale, now: NOW });
    equal(line({ grad_spike: 6, loss_spike: 4 }), [], "the same as the first");
    equal(line({ grad_spike: 8, loss_spike: 4 }), ["Rank 0's report was judged under other thresholds than its first report this page read, at " + at +
      ": grad_spike 6 then 8. Findings made under the two are not the same judgment."], "changed once");
    equal(line({ grad_spike: 9 }), ["Rank 0's report was judged under other thresholds than its first report this page read, at " + at +
      ": grad_spike 6 then 9, loss_spike 4 then not listed. Findings made under the two are not the same judgment."], "changed twice, against the first");
    equal(line({ grad_spike: 9 }, { lastGood: NOW - 30000 }), ["Last known, read 30 s ago: Rank 0's report was judged under other thresholds than its first report this page read, at " +
      at + ": grad_spike 6 then 9, loss_spike 4 then not listed. Findings made under the two are not the same judgment."], "while last known");
  },

  async "the run's reader keeps the thresholds of the first report it read of each rank, and a newer report does not replace them"() {
    const reports = [{ grad_spike: 6 }, { grad_spike: 8 }, { grad_spike: 9 }];
    let reads = 0;
    const reader = readerFor("thresholds-kept", async () => ({ rank: 0, attempt: 1, last_step: 9 + reads, thresholds: reports[reads++] }));
    const stop = reader.listen(() => {});
    try {
      for (let step = 9; step <= 11; step += 1) {
        const ranks = [{ rank: 0, attempt: 1, last_step: step, report: { attempt: 1, last_step: step }, entry: { rank: 0, attempt: 1, last_step: step } }];
        await reader.want(ranks, { reports: true, attempts: false, disputed: [], wait: 1000 });
        while (reader.pass) await reader.pass;
      }
      equal(reads, 3, "three reports read");
      equal(reader.firstThresholds().get(0).thresholds, { grad_spike: 6 }, "the first report's thresholds kept");
    } finally {
      stop();
    }
  },

  "a check whose value is not a string, and an unknown value beside another rank's of the same standing, are said under could not be checked with the value"() {
    const report = (rank, value) => ({ rank, attempt: 1, last_step: 9, kind_checks: { grad_spike: value === undefined ? {} : { value } } });
    const said = (...values) => sections(L.checkedParts(values.map((value, rank) => report(rank, value)), [], null).notChecked);
    equal(said(null), [["Could not be checked", [["not checked (the check reads null)", ["grad_spike"]]]]], "null");
    equal(said(3), [["Could not be checked", [["not checked (the check reads 3)", ["grad_spike"]]]]], "a number");
    equal(said({}), [["Could not be checked", [["not checked (the check reads {})", ["grad_spike"]]]]], "an object");
    equal(said(undefined), [["Could not be checked", [["not checked (the check gives no value)", ["grad_spike"]]]]], "no value");
    equal(said("unavailable", "half_checked"), [["Could not be checked", [["unavailable; half checked (the check reads \"half_checked\")", ["grad_spike"]]]]],
      "an unknown value after a known one of the same standing");
    equal(said("half_checked", "unavailable"), [["Could not be checked", [["half checked; unavailable (the check reads \"half_checked\")", ["grad_spike"]]]]],
      "and before it");
    equal(said("checked", "insufficient"), [["Not checked yet", [["not enough records yet", ["grad_spike"]]]]], "a known value as before");
    equal(said("not_configured", undefined), [["Could not be checked", [["not configured; not checked (the check gives no value)", ["grad_spike"]]]]], "no value beside a known one");
  },

  "grouping unknown values protects the original spelling and the diagnostic separately"() {
    const kind = "grad_spike";
    for (const value of ["access_token_hidden", {detail:[{cookie:"hidden"}]}, {detail:["/Users/hidden"]}]) {
      const report = {rank:0, kind_checks:{[kind]:{value}}};
      const [group] = L.groupNotChecked(L.checkedParts([report], [], null).notChecked);
      equal(group.heading, "Could not be checked");
      check(group.reason.includes("withheld") && !group.reason.includes("hidden"), group.reason);
    }
    const report = {rank:0, kind_checks:{[kind]:{value:"half_checked",reason:"/Users/hidden"}}};
    const [group] = L.groupNotChecked(L.checkedParts([report], [], null).notChecked);
    equal(group.reason,'Private detail withheld. (the check reads "half_checked")');
  },

  "coverage previews count supplementary characters in both the reason and the diagnostic"() {
    const kind = "packed_first_token_supervised";
    const need = "needs declared packed first-token targets";
    for (const [value, shown] of [
      ["x".repeat(70), '"' + "x".repeat(70) + '"'],
      ["😀".repeat(70), '"' + "😀".repeat(70) + '"'],
      ["a😀".repeat(48), '"' + "a😀".repeat(47) + "…"],
    ]) {
      const preview = reason => L.groupNotChecked([{ kind, reason, value }])[0].reason;
      const suffix = " (the check reads " + shown + ")";
      equal(preview(need), need + suffix);
      const room = 160 - Array.from(suffix).length;
      for (const letter of ["r", "𐐷"]) {
        equal(preview(letter.repeat(room)), letter.repeat(room) + suffix);
        equal(preview(letter.repeat(160)), letter.repeat(room - 1) + "…" + suffix);
      }
    }
  },
};
