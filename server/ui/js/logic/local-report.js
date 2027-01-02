/** @typedef {(rank: number) => boolean} Domain */
/** @typedef {Map<number, Map<string, LocalSpan>>} Spans */
/** @import { LocalReport, LocalRankState, LocalSpan, LocalWindow, LocalFinding, ReportCoverage, WatchdogRank } from "../../../types/local" */
import { validateCapture } from "./capture-checks.js";
import { KIND_CLASS } from "./kinds.js";
import { count, envelope, equal, keys, list, long, numeric, one, ranks, sameNumber, windows, requireValid as check } from "./local-json.js";

const blocks = "training_loss skipped_updates gradient_trend update_trends weight_trends weight_jumps head_trends attention_trends expert_load replica activation_across_ranks batch_plan loss_weighting microbatches slices memory watchdog flight_recorder traincheck checkpoint_tensors resume_config resume_position";
const stale = ["missing", "nothing_stored", "behind", "unreadable", "earlier_attempt", "other_thresholds"];
const runOnly = ["duplicate_batches", "job_stalled", "rank_silent", "replica_activation_mismatch", "memory_imbalance"];
const offline = ["memory_imbalance", "traincheck_violation", "collective_hang", "collective_desync"];
const extras = ["traincheck", "flight_recorder", "cuda", "cuda_memory", "columns_not_read", "incidents_not_read", "other"];
const everyAttempt = ["repeated_steps", "resume_lr_change", "resume_data_mismatch", "resume_incomplete", "resume_config_mismatch"];

/** @param {LocalRankState[]} rows @param {string[]} allowed */
function states(rows, allowed) {
  /** @type {[number, string][]} */
  const values = list(rows).map((row) => {
    keys(row, "rank state");
    return [row.rank, one(row.state, allowed)];
  });
  ranks(values.map(([n]) => n));
  return new Map(values);
}

/** @param {unknown} kind */
export function serverKind(kind) {
  return typeof kind === "string" && Object.hasOwn(KIND_CLASS, kind) && !runOnly.includes(kind) && !offline.includes(kind);
}

/**
 * @param {ReportCoverage} c
 * @param {Map<number, LocalWindow>} owners
 * @param {string} source
 * @returns {(rank: number) => boolean}
 */
function coverage(c, owners, source) {
  keys(c, "blocks world_size missing stopped external degraded unread_incidents records earlier_spans records_unreadable pending optional lines_left_out unjudged stale_or_unjudged_stored stored_states flight_recorder recomputed" +
    (c.offline_checks === undefined ? "" : " offline_checks origins file_results offline_waiting offline_disabled"),
    "watchdog_origin latest_training_ns memory_inputs");
  const store = source === "server_store_reports";
  const failed = ranks(c.records_unreadable);
  const stopped = ranks(c.stopped);
  const missing = ranks(c.missing);
  const absent = states(c.unjudged, [...stale, "not_read"]);
  const stored = states(c.stored_states, [...stale, "current", "capture_stopped"]);
  const staleRanks = ranks(c.stale_or_unjudged_stored);
  const recomputed = ranks(c.recomputed);
  const domain = [...owners.keys(), ...absent.keys()].sort((a,b) => a - b);
  check([...absent.keys()].every((n) => !owners.has(n)) && missing.every((n) => absent.has(n)));
  check([...stopped, ...failed].every((n) => owners.has(n) || absent.has(n)));
  if (c.world_size !== null) check(count(c.world_size, 100000) > domain[domain.length - 1]);
  if (source.startsWith("server_store_")) {
    check(c.lines_left_out === null && equal([...stored.keys()], domain));
    check(equal(staleRanks, domain.filter((n) => stale.includes(stored.get(n) ?? ""))));
    check([...absent].every(([n, state]) => stored.get(n) === state));
    check(equal(missing, domain.filter((n) => stored.get(n) === "nothing_stored")));
    check(failed.every((n) => !missing.includes(n) && !recomputed.includes(n)));
    for (const [n, state] of stored) {
      if (!stale.includes(state)) check((state === "capture_stopped") === stopped.includes(n));
    }
    if (store) check(equal(staleRanks, [...absent.keys()]) && !recomputed.length);
    else check(equal(recomputed, domain.filter((n) => !missing.includes(n))));
  } else {
    check(!staleRanks.length && !stored.size && !recomputed.length);
    if (source === "records_folder") {
      check(c.world_size === null || domain.length === c.world_size);
      check(equal(missing, [...absent.keys()]) && [...absent.values()].every((s) => ["not_read", "nothing_stored"].includes(s)));
      check(equal(failed, missing.filter((n) => absent.get(n) === "not_read")));
    } else check(!absent.size && !failed.length);
  }
  if (c.lines_left_out !== null) count(c.lines_left_out, Number.MAX_SAFE_INTEGER);
  check(c.records === (failed.length ? "read_error" : store ? "not_checked" : "read"));
  count(c.pending);
  count(c.optional);
  keys(c.blocks, blocks);
  for (const [key, state] of Object.entries(c.blocks)) {
    if (state === "carried") continue;
    if (store) check(state === "not_in_stored_reports");
    else if (["watchdog", "flight_recorder", "traincheck"].includes(key)) check(state === "not_from_records");
    else check(state === "not_in_judged_evidence" || source === "rank_file" && state === "not_recorded");
  }
  check(list(c.degraded).every((kind) => typeof kind === "string" && (Object.hasOwn(KIND_CLASS, kind) || extras.includes(kind))));
  check(equal(list(c.unread_incidents), c.degraded.filter((k) => k === "incidents_not_read").map((_, i) => i + 1)));
  keys(c.external, "flight_recorder traincheck");
  for (const name of /** @type {const} */ (["flight_recorder", "traincheck"])) {
    const block = c.blocks[name];
    const kinds = name === "traincheck" ? ["traincheck_violation"] : ["collective_hang", "collective_desync"];
    const refused = c.degraded.includes(name) || (block !== "carried" && kinds.some((kind) =>
      c.degraded.includes(kind) || c.offline_checks?.some((row) => row.check === kind && row.value === "unavailable")));
    check(c.external[name] === (refused ? "read_error" : block === "not_from_records" ? "not_configured" : block));
  }
  check((c.flight_recorder !== null) === (c.external.flight_recorder === "carried"));
  if (c.flight_recorder !== null) {
    keys(c.flight_recorder, "dumped_ranks incomplete_dumps");
    check(ranks(c.flight_recorder.dumped_ranks).length && typeof c.flight_recorder.incomplete_dumps === "boolean");
  }
  return (rank) => c.world_size === null ? domain.includes(rank) : rank < c.world_size;
}

/** @param {LocalReport} doc @param {Map<number, LocalWindow>} owners */
function history(doc, owners) {
  /** @type {Spans} */
  const spans = new Map();
  /** @type {Map<number, string>} */
  const cuts = new Map();
  for (const [n, row] of owners) {
    spans.set(n, new Map([[row.attempt, row]]));
    cuts.set(n, row.first_step);
  }
  for (const row of list(doc.coverage.earlier_spans).slice().reverse()) {
    keys(row, "rank attempt first_step last_step superseded_from_step");
    const rank = spans.get(row.rank);
    long(row.attempt);
    check(rank && !rank.has(row.attempt) && long(row.first_step) <= long(row.last_step));
    const cut = cuts.get(row.rank);
    check(row.superseded_from_step === (doc.source_kind === "server_store_reports" ? null : cut));
    if (long(row.first_step) < long(cut)) cuts.set(row.rank, row.first_step);
    rank.set(row.attempt, row);
  }
  return spans;
}

/** @param {string} kind */
export function checksEveryAttempt(kind) {
  return everyAttempt.includes(kind);
}

/** @param {LocalSpan | undefined} span @param {bigint} step @param {string} kind */
function contains(span, step, kind) {
  return span && long(span.first_step) <= step && step <= long(span.last_step) &&
    (checksEveryAttempt(kind) || span.superseded_from_step == null || step < long(span.superseded_from_step));
}

/** @param {import("../../../types/capture").Capture} item @param {Map<string, LocalSpan>} spans */
function captureCoordinates(item, spans) {
  /** @param {string} attempt @param {string} step */
  const at = (attempt, step) => check(contains(spans.get(attempt), long(step), "training"));
  for (const history of [item.passes, item.expert_parameters, item.integrity]) {
    for (const row of history?.rows ?? []) at(row.attempt, row.step);
  }
  const { gradients, starvation, early } = item.training_diagnostics ?? {};
  if (gradients) at(gradients.attempt, gradients.step);
  for (const s of starvation?.segments ?? []) {
    at(s.attempt, s.first);
    at(s.attempt, s.last);
    if (s.recovery !== null) at(s.attempt, s.recovery);
  }
  if (early) {
    for (const step of [early.first, early.last]) {
      if (step !== null) check([...spans.values()].some(span => contains(span, long(step), "training")));
    }
    for (const t of [early.loss, early.gradient]) {
      for (const p of [t.first, t.latest, t.peak, t.nonfinite]) if (p) at(p.attempt, p.step);
    }
  }
  const health = item.numerical_health;
  if (!health) return;
  for (const rows of [health.weights, health.peaks, health.experts]) for (const row of rows) at(row.attempt, row.step);
  for (const row of health.streaks) {
    at(row.attempt, row.first);
    at(row.attempt, row.last);
  }
  const loss = health.loss;
  if (loss) for (const window of [loss.reference, loss.recent]) {
    at(loss.attempt, window.first);
    at(loss.attempt, window.last);
  }
}

/** @overload @param {unknown} doc @returns {asserts doc is LocalReport} */
/** @param {LocalReport} doc @returns {asserts doc is LocalReport} */
function validateReport(doc) {
  const owners = envelope(doc);
  const source = one(doc.source_kind, ["rank_file", "records_folder", "server_store_reports", "server_store_recomputed"]);
  check(source !== "rank_file" || owners.size === 1);
  const scope = doc.scope;
  const narrowed = scope.length !== owners.size;
  const c = doc.coverage;
  const domain = coverage(c, owners, source);
  sourceCoverage(doc, domain);
  const spans = history(doc, owners);
  const o = doc.omissions;
  keys(o, "findings source_limitations not_read unsupported narrowed");
  check(count(o.not_read) <= count(o.source_limitations) && count(o.findings) === count(o.unsupported) + count(o.narrowed));
  keys(doc.payload, "findings total", "capture");
  if (doc.payload.capture !== undefined) {
    validateCapture(doc.payload.capture, scope);
    for (const item of doc.payload.capture) {
      const rank = spans.get(item.rank);
      check(rank);
      captureCoordinates(item, rank);
    }
  }
  const findings = list(doc.payload.findings);
  check((narrowed || !o.narrowed) && findings.length + o.findings === count(doc.payload.total));
  let previous = 0;
  for (const item of findings) {
    keys(item, "index rank kind attempt step occurrences basis training_rows members in_scope" + details(item, c, domain, spans));
    const { kind, rank, attempt, basis, members } = item;
    check(typeof kind === "string" && Object.hasOwn(KIND_CLASS, kind) && count(item.index) > previous && item.index <= doc.payload.total);
    previous = item.index;
    check(ranks(members).every((n) => owners.has(n)) && equal(ranks(item.in_scope), members.filter((n) => scope.includes(n))));
    const external = offline.slice(1).includes(kind);
    if (item.occurrences !== null) check(kind === "traincheck_violation" && count(item.occurrences, Number.MAX_SAFE_INTEGER) > 0);
    if (item.training_rows !== null) check(source !== "server_store_reports" && !external && rank !== null &&
      item.step !== null && count(item.training_rows, Number.MAX_SAFE_INTEGER) > 0);
    if (external) {
      check(basis === (kind === "traincheck_violation" ? "traincheck" : "flight_recorder") && c.external[basis] === "carried");
      if (basis === "flight_recorder") check(item.step === null);
    }
    if (rank === null) {
      check(!members.length && !narrowed && attempt === null);
      check(external || (basis === "run" && [...runOnly, "replica_drift", "loss_weighting_mismatch", "batch_plan_mismatch"].includes(kind)));
      if (item.step !== null) long(item.step);
    } else {
      check(serverKind(kind) && item.in_scope.length && members.includes(rank));
      check(basis === (attempt === owners.get(rank)?.attempt ? "selected" : "earlier"));
      const step = long(item.step);
      check(attempt !== null && contains(spans.get(rank)?.get(attempt), step, kind));
      for (const peer of members) {
        if (peer !== rank) check([...(spans.get(peer)?.values() ?? [])].some((row) => contains(row, step, kind)));
      }
    }
  }
  checkResults(doc, spans, narrowed);
}

const maximum = Number.MAX_SAFE_INTEGER;
const operations = ["all_reduce", "all_gather", "_all_gather_base", "all_reduce_coalesced", "allreduce_coalesced",
  "all_to_all", "all_to_all_single", "reduce", "broadcast", "reduce_scatter", "_reduce_scatter_base", "scatter",
  "gather", "barrier", "send", "recv", "coalesced", "all_gather_into_tensor_coalesced", "reduce_scatter_tensor_coalesced"];

/** @param {WatchdogRank[]} rows @param {Domain} domain */
function watchdogRows(rows, domain) {
  const found = new Set();
  for (const row of list(rows)) {
    keys(row, "rank attempt last_step stopped");
    const n = count(row.rank, 2147483647);
    check(!found.has(n) && domain(n) && typeof row.stopped === "boolean");
    found.add(n);
    if (row.attempt !== null) long(row.attempt);
    if (row.last_step !== null) long(row.last_step);
  }
  return found;
}

/** @param {LocalReport} doc @param {Domain} domain */
function sourceCoverage(doc, domain) {
  const c = doc.coverage;
  const watch = c.watchdog_origin;
  if (watch !== undefined) {
    keys(watch, "written_at_ms" + (watch.ranks !== undefined ? " ranks kind step" : ""), "latest_training_ns");
    check(doc.source_kind === "rank_file" && c.blocks.watchdog === "carried");
    long(watch.written_at_ms);
    if (watch.ranks !== undefined) {
      one(watch.kind, ["job_stalled", "rank_silent"]);
      long(watch.step);
      check(watchdogRows(watch.ranks, domain).size === c.world_size);
    }
    if (watch.latest_training_ns !== undefined) {
      check(c.latest_training_ns === undefined);
      long(watch.latest_training_ns);
    }
  }
  if (c.latest_training_ns !== undefined) {
    check(doc.source_kind === "rank_file");
    long(c.latest_training_ns);
  }
  if (c.offline_checks === undefined) return;
  const seen = new Set();
  for (const row of list(c.offline_checks)) {
    keys(row, "check value enough_history");
    check(!seen.has(one(row.check, offline)));
    seen.add(row.check);
    one(row.value, ["checked", "unavailable", "not_configured", null]);
    one(row.enough_history, [true, false, null]);
  }
  for (const [items, limit] of /** @type {const} */ ([[c.offline_waiting, c.pending], [c.offline_disabled, c.optional]])) {
    check(list(items).length <= limit && new Set(items).size === items.length && items.every((k) => offline.includes(k)));
  }
  keys(c.origins, "", "traincheck flight_recorder");
  for (const [name, origin] of Object.entries(c.origins)) {
    keys(origin, "identity version observed_ns latest_training_ns");
    const ranks = windows(origin.identity);
    check((name === "flight_recorder" || name === "traincheck") && c.external[name] === "carried");
    check(typeof origin.version === "string" && /^\d{1,5}(?:\.\d{1,5}){0,2}$/.test(origin.version));
    check(list(origin.observed_ns).length === ranks.size);
    origin.observed_ns.forEach(long);
    long(origin.latest_training_ns);
  }
}

/** @param {LocalFinding} item @param {ReportCoverage} c @param {Domain} domain @param {Spans} spans */
function details(item, c, domain, spans) {
  const kind = item.kind;
  if (c.offline_checks === undefined) return "";
  if (kind === "traincheck_violation") {
    const d = item.traincheck;
    keys(d, "distinct_invariants_violated multiple_files violations");
    const n = count(d.distinct_invariants_violated, maximum);
    const rows = list(d.violations);
    check(typeof d.multiple_files === "boolean" && n && rows.length <= 10 && rows.length >= Math.min(n, 10));
    check(d.multiple_files || rows.length === Math.min(n, 10));
    for (const row of rows) {
      keys(row, "first_step last_step occurrences");
      if (row.occurrences !== null) check(count(row.occurrences, maximum));
      if (row.first_step !== null) check(long(item.step) <= long(row.first_step));
      if (row.last_step !== null) check(long(row.last_step) >= (row.first_step === null ? 0n : long(row.first_step)));
    }
    check(item.occurrences === (rows.length === 1 && n === 1 ? rows[0].occurrences : null));
    return " traincheck";
  }
  if (kind === "collective_hang" || kind === "collective_desync") {
    const d = item.collective;
    keys(d, "expected_ranks missing_ranks all_ranks_entered collective_seq_id collective");
    if (d.collective !== null) one(d.collective, operations);
    if (d.collective_seq_id !== null) long(d.collective_seq_id);
    const expected = ranks(d.expected_ranks);
    const dump = c.flight_recorder;
    check(dump);
    const absent = expected.some((n) => !dump.dumped_ranks.includes(n));
    check(!absent || dump.incomplete_dumps);
    check(ranks(d.missing_ranks).every((n) => expected.includes(n) && dump.dumped_ranks.includes(n)));
    check(d.all_ranks_entered === (d.missing_ranks.length ? false : absent || !expected.length ? null : true));
    return " collective";
  }
  if (kind === "rank_silent" || kind === "job_stalled") {
    const d = item.watchdog;
    keys(d, "assessment corroborated_by ranks missing_ranks missing_ranks_omitted", "written_at_ms");
    if (d.written_at_ms != null) long(d.written_at_ms);
    one(d.assessment, ["suspected_hang", "confirmed_hang", "lost_connection", "ranks_never_connected", null]);
    one(d.corroborated_by, ["collective_hang", null]);
    count(d.missing_ranks_omitted, 100000);
    const found = watchdogRows(d.ranks, domain);
    for (const n of list(d.missing_ranks)) {
      check(domain(count(n, 2147483647)) && !found.has(n));
      found.add(n);
    }
    return " watchdog";
  }
  if (kind === "memory_imbalance") {
    const d = item.memory;
    keys(d, "ranks peak_allocated median_peak_allocated");
    const peaks = d.peak_allocated;
    check(peaks && Object.getPrototypeOf(peaks) === null);
    const compared = Object.keys(peaks).map((key) => {
      long(peaks[key]);
      return count(Number(long(key)), 2147483647);
    });
    check(compared.length >= 2 && compared.every((n) => spans.has(n) && !c.stopped.includes(n)));
    check(ranks(d.ranks).length && d.ranks.every((n) => compared.includes(n)));
    const median = numeric(d.median_peak_allocated);
    check(median >= 0 && median <= 2 ** 63 && d.ranks.every((n) => long(peaks[n]) > median));
    if (item.step !== null) check(compared.some((n) => [...(spans.get(n)?.values() ?? [])].some((r) => contains(r, long(item.step), kind))));
    return " memory";
  }
  return "";
}

/** @param {LocalReport} doc @param {Spans} spans @param {boolean} narrowed */
function checkResults(doc, spans, narrowed) {
  const c = doc.coverage;
  const findings = doc.payload.findings;
  if (c.offline_checks !== undefined) {
    keys(c.file_results, Object.keys(c.external).filter((name) => (name === "flight_recorder" || name === "traincheck") && c.external[name] === "carried").join(" "));
    for (const [name, d] of Object.entries(c.file_results)) {
      const items = findings.filter((f) => f.basis === name);
      if (name === "traincheck") {
        check("first_violation_step" in d);
        keys(d, "distinct_invariants_violated first_violation_step");
        const n = count(d.distinct_invariants_violated, maximum);
        if (d.first_violation_step !== null) check(n && long(d.first_violation_step) >= 0n);
        check(items.length === Number(n > 0 && !narrowed));
        for (const item of items) check(item.step === d.first_violation_step && item.traincheck?.distinct_invariants_violated === n);
      } else {
        check("problem_count" in d);
        keys(d, "problem_count collectives ignored_before_buffer_start");
        check(count(d.collectives, maximum) > 0 && count(d.problem_count, maximum) + count(d.ignored_before_buffer_start, maximum) <= d.collectives);
        check(items.length === Number(d.problem_count > 0 && !narrowed));
      }
    }
  }
  const memory = findings.filter((f) => f.kind === "memory_imbalance");
  check(memory.length <= 1);
  if (c.memory_inputs === undefined) return;
  const rows = list(c.memory_inputs);
  if (!rows.length && !c.offline_checks?.some((r) => r.check === "memory_imbalance")) return;
  check(equal(ranks(rows.map((r) => r.rank)), [...spans.keys()].filter((n) => !c.stopped.includes(n))));
  /** @type {Map<number, bigint>} */
  const peaks = new Map();
  let last = null;
  for (const row of rows) {
    keys(row, "rank state reason attempt step peak_allocated");
    if (row.state !== "checked") {
      one(row.state, ["unavailable", "not_configured"]);
      check(row.reason === row.state || row.state === "unavailable" && ["cuda", "cuda_memory", "columns_not_read"].includes(row.reason ?? ""));
      check(row.step === null && row.attempt === null && row.peak_allocated === null);
      continue;
    }
    check(row.reason === null);
    peaks.set(row.rank, long(row.peak_allocated));
    if (row.step === null) check(doc.source_kind === "server_store_reports" && row.attempt === null);
    else {
      const step = long(row.step);
      if (last === null || step > last) last = step;
      const attempt = row.attempt === null && doc.source_kind !== "server_store_reports" ? "0" : row.attempt;
      if (attempt !== null) long(attempt);
      check([...(spans.get(row.rank)?.values() ?? [])].some((r) => (attempt === null || r.attempt === attempt) && contains(r, step, "memory_imbalance")));
    }
  }
  if (narrowed) return;
  // Compare the full projection to the reader's peak rule. Never supply a missing finding.
  const values = [...peaks.values()].map(Number).sort((a,b) => a - b);
  const mid = Math.floor(values.length / 2);
  const median = (values[mid] + values[Math.floor((values.length - 1) / 2)]) / 2;
  const high = values.length < 2 ? [] : [...peaks].filter(([,peak]) =>
    peak >= 1.25 * median && Number(peak) - median >= 2 ** 30).map(([n]) => n);
  check(Boolean(memory.length) === Boolean(high.length));
  if (memory.length) {
    const d = memory[0].memory;
    check(d);
    check(memory[0].step === (last === null ? null : String(last)) && Object.keys(d.peak_allocated).length === peaks.size);
    for (const [rank, peak] of peaks) check(d.peak_allocated[rank] === String(peak));
    check(sameNumber(d.median_peak_allocated, median) && equal(d.ranks, high));
  }
}

export { validateReport };
