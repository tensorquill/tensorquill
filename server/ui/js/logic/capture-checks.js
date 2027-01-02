/** @import { Capture, Experts, Family, History, Integrity, NumericalHealth, Passes, Retention, Save, Score, Target, TrainingDiagnostics } from "../../../types/capture" */
import { checkFields as fields, count, digest, keys, list, long, one, ranks, real, sameNumber, requireValid as check } from "./local-json.js";
import { captureName } from "./words.js";

const maximum = Number.MAX_SAFE_INTEGER;
const passReasons = ("invalid_passes capture_limit ambiguous_boundary incompatible_routing empty_population " +
  "incomplete_population population_unverified population_mismatch zero_baseline unexpected_pass_count " +
  "unknown_expectation unreadable bypassed unobserved multiple_calls no_forwards").split(" ");
const expertReasons = ["invalid", "unsupported", "partial", "omitted", "incomplete_shard", "stopped"];

/** @param {string} value @param {boolean} local */
function label(value, local) {
  check(typeof value === "string" && value && Array.from(value).length <= (local ? 160 : 1024));
  check(captureName(value) && !/[\p{C}]/u.test(value));
  if (local) check(value.split("/").every(part => part !== "." && part !== ".." && /^[\p{L}\p{N}_.-]+$/u.test(part)));
}

/** @param {Passes} p @param {boolean} local */
function passes(p, local) {
  check(list(p.not_checked).length <= 24);
  p.not_checked.forEach(r => one(r, passReasons));
  if (p.block === undefined) {
    fields(p, "not_checked");
    check(p.not_checked.length === 1 && ["invalid_passes", "capture_limit"].includes(p.not_checked[0]));
    return;
  }
  fields(p, "block expected same_population forwards bypasses targets not_checked");
  label(p.block, local);
  if (p.expected !== null) count(p.expected, 8);
  check(typeof p.same_population === "boolean" && list(p.forwards).length <= 64);
  p.forwards.forEach(n => count(n, 8));
  check(list(p.targets).length && p.targets.length <= 32);
  check(p.bypasses && typeof p.bypasses === "object" && !Array.isArray(p.bypasses));
  /** @type {Set<string>} */
  const reasons = new Set(p.not_checked.filter(reason => reason === "capture_limit" || reason === "ambiguous_boundary"));
  if (!p.forwards.length) reasons.add("no_forwards");
  for (const [name, proof] of Object.entries(p.bypasses)) {
    check(name !== p.block && name !== proof && p.targets.some(t => t.name === name));
    label(name, local);
    label(proof, local);
  }
  const names = new Set();
  for (const t of p.targets) {
    const route = one(t.kind, ["routing", "activation"]) === "routing";
    fields(t, "name kind expected_calls observed readable missing paired omitted by_pass calls pairs " +
      (route ? "experts top_k" : "peak_ratio"));
    label(t.name, local);
    check(!names.has(t.kind + t.name));
    names.add(t.kind + t.name);
    if (route) check(count(t.top_k, count(t.experts, 256)) > 0);
    else if (t.peak_ratio !== null) check(real(t.peak_ratio) >= 0);
    if (t.expected_calls !== null) count(t.expected_calls);
    check(count(t.readable) <= count(t.observed));
    count(t.missing);
    check(count(t.paired) + count(t.omitted) === list(t.pairs).length && t.pairs.length <= p.forwards.length);
    check(list(t.by_pass).length === (p.expected ?? 0));
    for (const [index, trip] of t.by_pass.entries()) {
      fields(trip, "pass observed readable" + (trip.peak === undefined ? "" : " peak peak_forward"));
      check(trip.pass === index + 1 && count(trip.readable) <= count(trip.observed));
      if (trip.peak !== undefined) check(!route && real(trip.peak) >= 0 && count(trip.peak_forward, p.forwards.length));
    }
    check(list(t.calls).length <= 4096);
    for (const c of t.calls) {
      fields(c, "forward ordinal pass " + (c.reason !== undefined ? "reason" : route ? "tokens point form counts" :
        "elements l2 mean std amax zero_fraction"), "invocation");
      check(count(c.forward, p.forwards.length) && count(c.ordinal, p.forwards[c.forward - 1]));
      check(c.pass === (p.forwards[c.forward - 1] === p.expected ? c.ordinal : null));
      if (c.invocation !== undefined) check(count(c.invocation, 8));
      if (c.reason !== undefined) {
        one(c.reason, ["unreadable", "bypassed", "unobserved"]);
        if (c.reason === "bypassed") check(Object.hasOwn(p.bypasses, t.name));
      } else if (route) {
        one(c.form, ["map", "scores", "indices", "counts"]);
        one(c.point, ["unknown", "dispatched", "requested"]);
        check(c.form !== "scores" || c.point !== "dispatched");
        if (c.tokens !== null) count(c.tokens, maximum);
        check(c.counts && list(c.counts).length === t.experts);
        c.counts.forEach(n => count(n, maximum));
      } else {
        check(count(c.elements, maximum) && real(c.l2) >= 0 && real(c.std) >= 0 && real(c.amax) >= 0);
        check([c.mean, c.std, c.amax, c.l2].every(n => Math.abs(real(n)) <= 3.403e38));
        check(!real(c.l2) || real(c.l2) >= 1e-45);
        check(real(c.zero_fraction) >= 0 && real(c.zero_fraction) <= 1);
      }
    }
    const observed = t.calls.filter(c => c.reason !== "bypassed" && c.reason !== "unobserved");
    check(t.observed === observed.length && t.readable === observed.filter(c => !c.reason).length);
    const expected = t.name === p.block ? p.expected : null;
    check(t.expected_calls === (expected === null ? null : expected * p.forwards.length));
    const absent = p.forwards.reduce((n, f) => n + Math.max(0, (expected ?? 0) - f), 0);
    check(t.missing === t.calls.length - t.observed + absent);
    for (const trip of t.by_pass) {
      const matching = observed.filter(c => c.pass === trip.pass);
      const readable = matching.filter(c => !c.reason);
      check(trip.observed === matching.length && trip.readable === readable.length);
      if (!route && readable.length) {
        const peak = readable.reduce((a,b) => real(a.amax) >= real(b.amax) ? a : b);
        check(sameNumber(trip.peak, peak.amax) && trip.peak_forward === peak.forward);
      } else check(trip.peak === undefined);
    }
    let at = 0, paired = 0, peak = null;
    for (const [i, visits] of p.forwards.entries()) {
      const forward = i + 1;
      const positions = [];
      for (let ordinal = 1; ordinal <= visits; ordinal++) {
        const start = at;
        while (t.calls[at]?.forward === forward && t.calls[at].ordinal === ordinal) at++;
        check(at > start);
        const repeated = at - start > 1;
        for (let j = start; j < at; j++) {
          const call = t.calls[j];
          check(call.invocation === (repeated ? j - start + 1 : undefined));
          if (repeated) check(t.name !== p.block && call.reason !== "unobserved" && call.reason !== "bypassed");
          if (call.reason) reasons.add(call.reason);
        }
        if (repeated) reasons.add("multiple_calls");
        positions.push(repeated ? { ...t.calls[start], reason: "multiple_calls" } : t.calls[start]);
      }
      if (visits === p.expected && visits <= 1) continue;
      const pair = t.pairs[paired++];
      check(pair?.forward === forward);
      const first = positions[0], last = positions[visits - 1];
      const reason = p.expected === null ? "unknown_expectation" : visits !== p.expected ? "unexpected_pass_count" :
        !p.same_population ? "population_unverified" : first.reason ?? last.reason;
      if (reason) {
        fields(pair, "forward reason");
        check(pair.reason === reason);
      } else if (route) {
        routingPair(first, last, pair, t.top_k);
      } else if (first.elements !== last.elements) {
        fields(pair, "forward reason");
        check(pair.reason === "population_mismatch");
      } else {
        fields(pair, "forward earlier later change ratio", "reason");
        check(sameNumber(pair.earlier, first.l2) && sameNumber(pair.later, last.l2));
        check(sameNumber(pair.change, real(pair.later) - real(pair.earlier)));
        if (real(pair.earlier) === 0) check(pair.ratio === null && pair.reason === "zero_baseline");
        else {
          check(pair.reason === undefined && sameNumber(pair.ratio, real(pair.later) / real(pair.earlier)));
          peak = Math.max(peak ?? 0, real(pair.ratio));
        }
      }
      if (pair.reason) reasons.add(pair.reason);
    }
    check(at === t.calls.length && paired === t.pairs.length && t.paired === t.pairs.filter(pair => !pair.reason).length);
    if (!route) check(peak === null ? t.peak_ratio === null : sameNumber(t.peak_ratio, peak));
  }
  check(reasons.size === p.not_checked.length && [...reasons].sort().every((r,i) => r === p.not_checked[i]));
}

/**
 * @param {Target["calls"][number]} first @param {Target["calls"][number]} last
 * @param {Target["pairs"][number]} pair @param {number | undefined} topK
 */
function routingPair(first, last, pair, topK) {
  const a = first.counts, b = last.counts;
  check(a && b && topK);
  const m = a.reduce((x,y) => x + y, 0), n = b.reduce((x,y) => x + y, 0);
  const reason = first.point === "unknown" || first.point !== last.point || first.form !== last.form ? "incompatible_routing" :
    first.tokens == null || last.tokens == null ? "population_unverified" :
    first.tokens !== last.tokens ? "population_mismatch" : !m || !n ? "empty_population" :
    m !== first.tokens * topK || n !== last.tokens * topK ? "incomplete_population" : null;
  if (reason) {
    fields(pair, "forward reason");
    check(pair.reason === reason);
    return;
  }
  fields(pair, "forward distance totals changes");
  check(pair.totals && list(pair.totals).length === 2 && count(pair.totals[0], maximum) === m && count(pair.totals[1], maximum) === n);
  check(pair.changes && list(pair.changes).length === a.length);
  let moved = 0;
  for (const [i, change] of pair.changes.entries()) {
    check(change === b[i] - a[i]);
    moved += Math.abs(change);
  }
  check(sameNumber(pair.distance, moved / (2 * m)));
}

const metrics = /** @type {const} */ (["grad_l2", "weight_l2", "update_rms"]);
const missingMetric = {
  grad_l2: ["frozen", "missing_gradient", "optimizer_not_observed", "unsupported", "nonfinite"],
  weight_l2: ["nonfinite"],
  update_rms: ["frozen", "optimizer_not_observed", "skipped", "nonfinite"],
};
const units = ["gradient_l2", "parameter_l2", "parameter_rms"];
const timing = ["optimizer_pre", "step_commit", "optimizer_pre_to_post"];

/** @param {Experts} e @param {boolean} local */
function experts(e, local) {
  fields(e, "v scope status omitted units timing parameters", "reason");
  check(e.v === 1 && e.scope === "rank");
  count(e.omitted, maximum);
  if (e.status === "not_checked") one(e.reason, [...expertReasons, "absent"]);
  else check(e.status === "measured" && e.reason === undefined && !e.omitted);
  fields(e.units, metrics.join(" "));
  fields(e.timing, metrics.join(" "));
  metrics.forEach((k, i) => check(e.units[k] === units[i] && e.timing[k] === timing[i]));
  check(e.parameters && typeof e.parameters === "object" && !Array.isArray(e.parameters));
  const entries = Object.entries(e.parameters);
  check(entries.length <= 32 && (entries.length || e.reason));
  if (e.reason === "absent") check(!entries.length && !e.omitted);
  const observations = entries.flatMap(([,p]) => "reason" in p ? [] : [p]);
  const gap = observations.find(p => p.missing.update_rms === "skipped" ||
    (p.missing.update_rms === "optimizer_not_observed" && p.missing.grad_l2 === "frozen"))?.missing.update_rms;
  let total = 0, elements = 0;
  for (const [name, p] of entries) {
    label(name, local);
    if ("reason" in p) {
      fields(p, "reason");
      check(e.reason && one(p.reason, ["unsupported", "unreadable"]));
      continue;
    }
    fields(p, "source layout n_experts expert_ids elements grad_l2 weight_l2 update_rms missing");
    fields(p.missing, "", metrics.join(" "));
    one(p.source, ["inkling2", "peft", "explicit"]);
    one(p.layout, ["stacked", "lora_a", "lora_b", "lora_b_grouped"]);
    if (p.layout === "lora_b_grouped") check(p.source === "explicit");
    const n = list(p.expert_ids).length;
    total += n;
    check(n && total <= 1024 && n <= count(p.n_experts, 2147483647) && count(p.elements, 16777216));
    elements += n * p.elements;
    check(elements <= 16777216);
    if (gap) check(p.missing.update_rms === gap);
    else check((p.missing.grad_l2 === "frozen") === (p.missing.update_rms === "frozen"));
    check(new Set(p.expert_ids).size === n && (n === p.n_experts || e.reason));
    p.expert_ids.forEach(id => count(id, p.n_experts - 1));
    if (p.source !== "explicit") {
      check((p.source === "inkling2") === (p.layout === "stacked"));
      check(n === p.n_experts && p.expert_ids.every((id, i) => id === i));
    }
    for (const k of metrics) {
      check(list(p[k]).length === n);
      if (p[k].includes(null)) {
        check(e.reason && one(p.missing[k], missingMetric[k]));
        if (p.missing[k] !== "nonfinite") check(p[k].every(v => v === null));
      } else check(p.missing[k] === undefined);
      for (const v of p[k]) if (v !== null) check(real(v) >= 0);
    }
  }
}

const references = /** @type {const} */ (["task","dataset","revision","split","population","scorer","filter","key","reduction","evaluator","settings"]);
const counts = /** @type {const} */ (["count", "planned", "completed", "reported", "unscored", "logged"]);
/** @param {Score} s */
function score(s) {
  fields(s, "source source_status status unit direction domain value observation samples origin configuration " + [...references, ...counts].join(" "));
  check(typeof s.domain === "string" && captureName(s.domain) && /^[\p{L}\p{N}_][\p{L}\p{N}_-]{0,63}$/u.test(s.domain));
  one(s.source, ["lm_eval", "inspect_ai", "plain"]);
  one(s.source_status, [null, "success", "error", "cancelled", "started"]);
  one(s.status, ["complete", "partial", "failed", "unscored", "unknown"]);
  one(s.unit, [null, "nats", "points", "fraction", "percent", "seconds", "count"]);
  one(s.direction, [null, "higher", "lower"]);
  for (const k of counts) if (s[k] !== null) count(s[k], maximum);
  for (const k of [...references, "samples", "origin", "configuration", "observation"]) {
    const value = s[/** @type {keyof Score} */ (k)];
    if (value !== null || ["task","key","observation"].includes(k)) digest(value);
  }
  if (s.value !== null) {
    real(s.value);
    check(s.count !== 0 && s.status !== "unscored");
  }
  if (s.reported !== null && s.count !== null) check(s.count <= s.reported);
  if (s.status !== "complete") return;
  check(s.value !== null && s.count && s.count === s.planned && !s.unscored);
  let executions = s.planned;
  if (s.source === "inspect_ai" && s.reported !== null) {
    check(s.reported > s.planned && s.reported % s.planned === 0 && s.source_status === "success" && s.reduction && s.configuration);
    executions = s.reported;
  }
  if (s.source_status !== null) check(s.source_status === "success" && s.completed === executions && s.unscored === 0);
  check((s.completed === null || s.completed === executions) && (s.logged === null || s.logged === executions));
}

/** @typedef {Retention["observations"][number]} Observation */

/** @param {Save | null} save */
function saveKey(save) {
  return save && [save.rank, save.attempt, save.event_id, save.ordinal, save.after_step].join("/");
}

/** @param {Score} a @param {Score} b */
function sameScore(a, b) {
  for (const key of /** @type {(keyof Score)[]} */ (Object.keys(a))) {
    if (key === "value" && a.value !== null && b.value !== null) {
      if (!sameNumber(a.value, b.value)) return false;
    } else if (a[key] !== b[key]) return false;
  }
  return true;
}

/** @param {Score} a @param {Score} b */
function difference(a, b) {
  for (const k of /** @type {const} */ (["source", ...references, "unit", "direction", "count"])) {
    if (a[k] === null || b[k] === null) return "unknown_" + k;
    if (a[k] !== b[k]) return "changed_" + k;
  }
  if (a.samples !== b.samples) return "changed_population";
  if (a.configuration !== b.configuration) return "changed_settings";
  return null;
}

/** @param {Observation} row @param {Retention} data @param {Map<string,string>} saves */
function verifyComparison(row, data, saves) {
  const point = saveKey(row.checkpoint), base = saveKey(row.baseline);
  const current = row.score;
  const link = row.conflict ? "conflict" : data.omissions.length ? "incomplete_history" :
    !point ? "unmatched_checkpoint" : row.checkpoint?.rank !== row.rank ? "unverified_checkpoint" :
    saves.get(point) ?? "unverified_checkpoint";
  check(row.linked === (link === "completed"));
  let reason = !row.linked ? link : !base ? "missing_baseline" : point === base ? "selected_baseline" :
    row.baseline?.rank !== row.rank || saves.get(base) !== "completed" ? "unverified_baseline" : null;
  /** @type {Score | null} */
  let prior = null;
  if (reason === null) {
    const candidates = data.observations.filter(other => saveKey(other.checkpoint) === base && other.score.domain === current.domain);
    const matches = candidates.filter(other => difference(current, other.score) === null);
    const other = matches[0] ?? candidates[0];
    if (!other) reason = "missing_baseline_score";
    else if (candidates.length > 1 && matches.length !== 1) reason = "ambiguous_baseline";
    else if (!other.linked) reason = "baseline_conflict";
    else {
      prior = other.score;
      reason = current.status !== "complete" ? current.status : prior.status !== "complete" ?
        "baseline_" + prior.status : difference(current, prior);
      if (reason === null) {
        const delta = real(current.value) - real(prior.value);
        if (!Number.isFinite(delta)) reason = "difference_out_of_range";
        else {
          check(sameNumber(row.delta, delta));
          check(row.delta_unit === (current.unit === "percent" ? "percentage_points" : current.unit));
          check(row.favorable === (current.direction === "higher" ? delta > 0 : delta < 0));
        }
      }
    }
  }
  check(row.reason === reason);
  check(prior === null ? row.baseline_score === null : row.baseline_score && sameScore(prior, row.baseline_score));
  if (reason !== null) check(row.delta === null && row.delta_unit === null && row.favorable === null);
}

/** @param {Retention} r @param {number} rank */
function retention(r, rank) {
  fields(r, "observations omissions");
  check(list(r.omissions).length <= 2);
  r.omissions.forEach((reason,i) => {
    one(reason, ["limit", "mixed_runs", "incomplete_history", "unreadable"]);
    if (i) check(r.omissions[i-1] < reason);
  });
  check(list(r.observations).length <= 128);
  if (r.omissions.includes("limit") || r.omissions.includes("mixed_runs")) check(!r.observations.length && r.omissions.length === 1);
  /** @type {Map<string,string>} */
  const saves = new Map();
  /** @param {Save} save @param {string} state */
  function claim(save, state) {
    const key = saveKey(save);
    check(key && (!saves.has(key) || saves.get(key) === state));
    saves.set(key, state);
  }
  for (const row of r.observations) {
    fields(row, "rank step arrived_at checkpoint baseline score baseline_score delta delta_unit favorable linked conflict reason");
    check(row.rank === rank && real(row.arrived_at) >= 0 && typeof row.linked === "boolean" && typeof row.conflict === "boolean");
    long(row.step);
    for (const save of [row.checkpoint, row.baseline]) if (save !== null) {
      fields(save, "rank attempt event_id ordinal after_step");
      count(save.rank, 2147483647);
      [save.attempt, save.event_id, save.ordinal, save.after_step].forEach(long);
    }
    score(row.score);
    if (row.baseline_score !== null) score(row.baseline_score);
    if (row.checkpoint) {
      check(row.step === row.checkpoint.after_step);
      if (row.checkpoint.rank === rank) {
        if (row.linked) claim(row.checkpoint, "completed");
        else if (row.reason && ["checkpoint_pending","checkpoint_failed","checkpoint_conflict"].includes(row.reason))
          claim(row.checkpoint, row.reason);
      }
    }
    if (row.baseline && row.reason && ["missing_baseline_score","ambiguous_baseline","baseline_conflict"].includes(row.reason))
      claim(row.baseline, "completed");
  }
  for (const group of Map.groupBy(r.observations, row => row.score.observation).values()) {
    for (const row of group) {
      check(row.conflict === (group.length > 1));
      for (const other of group) {
        if (row === other || row.step !== other.step || !sameScore(row.score, other.score)) continue;
        if (saveKey(row.baseline) === saveKey(other.baseline)) check(saveKey(row.checkpoint) !== saveKey(other.checkpoint));
        if (!row.checkpoint && other.checkpoint) check(row.baseline && saveKey(row.baseline) !== saveKey(other.baseline));
      }
      verifyComparison(row, r, saves);
    }
  }
}

const gaps = "invalid_context missing_context stopped factors omitted routing eligibility warmup mapping " +
  "expert_measurement interval loss gradient clipping outcome duplicate";

/** @param {string} value */
function diagnosticName(value, short = false) {
  label(value, true);
  check(short ? /^[\p{L}\p{N}_][\p{L}\p{N}_-]{0,63}$/u.test(value) : !value.includes("/"));
}

/** @param {TrainingDiagnostics} data @param {number} rank */
function diagnostics(data, rank) {
  fields(data, "v rank not_checked gradients starvation early");
  check(data.v === 1 && data.rank === rank);
  fields(data.not_checked, "", gaps);
  for (const n of Object.values(data.not_checked)) check(count(n, maximum));
  const { gradients, starvation, early } = data;
  if (gradients !== null) {
    fields(gradients, "step attempt timing unit omitted factors");
    long(gradients.step);
    long(gradients.attempt);
    count(gradients.omitted, maximum);
    one(gradients.timing, ["optimizer_pre", null]);
    check(gradients.unit === "gradient_l2" && list(gradients.factors).length <= 128);
    const names = new Set();
    for (const f of gradients.factors) {
      fields(f, "name adapter role factor shape trainable scale norm median relative peers missing reason");
      diagnosticName(f.name);
      diagnosticName(f.role, true);
      diagnosticName(f.adapter, true);
      check(!names.has(f.name) && typeof f.trainable === "boolean");
      names.add(f.name);
      one(f.factor, ["a", "b"]);
      check(list(f.shape).length === 2 && f.shape.every(v => count(v, 2147483647)));
      check(count(f.peers) + count(f.missing) < gradients.factors.length);
      one(f.reason, [null, "frozen", "unknown_scale", "unknown_timing", "missing_gradient", "no_peers", "zero_reference", "nonfinite"]);
      for (const v of [f.scale, f.norm, f.median, f.relative]) if (v !== null) check(real(v) >= 0);
      if (f.scale !== null) check(real(f.scale) > 0 && real(f.scale) <= 1e15);
      check((f.reason === "frozen") === !f.trainable && (f.median !== null) === (f.peers > 0));
      if (f.reason === "zero_reference") check(f.median !== null && real(f.median) === 0);
      if (f.reason === null) check(f.relative !== null && f.norm !== null && f.trainable && f.peers &&
        f.median !== null && real(f.median) > 0 && gradients.timing && f.scale !== null);
      else check(f.relative === null);
      if (f.relative !== null) check(sameNumber(f.relative, real(f.norm) / real(f.median)));
    }
    for (const f of gradients.factors) {
      if (!gradients.timing || !f.trainable || f.scale === null) {
        check(!f.peers && !f.missing && f.reason === (!f.trainable ? "frozen" : !gradients.timing ? "unknown_timing" : "unknown_scale"));
        continue;
      }
      const group = gradients.factors.filter(p => p !== f && p.trainable && p.adapter === f.adapter && p.role === f.role &&
        p.factor === f.factor && p.shape[0] === f.shape[0] && p.shape[1] === f.shape[1] && p.scale !== null && sameNumber(p.scale, f.scale));
      const peers = group.flatMap(p => p.norm === null ? [] : [real(p.norm)]).sort((a,b) => a-b);
      check(f.peers === peers.length && f.missing + f.peers === group.length);
      if (peers.length) {
        const left = peers[Math.floor((peers.length-1)/2)], right = peers[Math.floor(peers.length/2)];
        const middle = (left + right) / 2;
        check(sameNumber(f.median, Number.isFinite(middle) ? middle : left / 2 + right / 2));
      }
      if (f.norm === null) check(f.reason === "missing_gradient");
      else if (!peers.length) check(f.reason === "no_peers");
      else if (!real(f.median)) check(f.reason === "zero_reference");
      else if (f.reason !== null) check(f.reason === "nonfinite" && !Number.isFinite(real(f.norm) / real(f.median)));
    }
  }
  fields(starvation, "eligible omitted segments");
  count(starvation.eligible, maximum);
  count(starvation.omitted, maximum);
  check(list(starvation.segments).length <= 32);
  for (const row of starvation.segments) {
    fields(row, "router expert attempt first last consecutive recovery warmup point count parameters");
    diagnosticName(row.router);
    long(row.attempt);
    check(count(row.expert, 2147483647) && count(row.consecutive, starvation.eligible));
    check(long(row.last) - long(row.first) + 1n === BigInt(row.consecutive));
    if (row.recovery !== null) check(long(row.recovery) === long(row.last) + 1n);
    one(row.warmup, [true, false, null]);
    one(row.point, ["requested", "dispatched", null]);
    count(row.count, maximum);
    check(list(row.parameters).length <= 32);
    const parameters = new Set();
    for (const item of row.parameters) {
      fields(item, "name grad_l2 update_rms");
      diagnosticName(item.name);
      check(!parameters.has(item.name));
      parameters.add(item.name);
      for (const v of [item.grad_l2, item.update_rms]) if (v !== null) check(real(v) >= 0);
    }
  }
  if (early === null) return;
  fields(early, "kind start stop first last observed complete loss gradient clipped clip_checked skipped outcome_checked");
  one(early.kind, ["initial", "canary", "observed"]);
  if (early.kind === "observed") check(early.start === null && early.stop === null && !early.complete);
  else check(long(early.start) < long(early.stop));
  check(typeof early.complete === "boolean");
  if (count(early.observed, maximum)) check(BigInt(early.observed) <= long(early.last) - long(early.first) + 1n);
  else check(early.first === null && early.last === null && !early.complete);
  if (early.kind !== "observed") {
    if (early.kind === "initial") check(early.start === "0");
    if (early.observed) check(long(early.start) <= long(early.first) && long(early.last) < long(early.stop));
    check(early.complete === (BigInt(early.observed) === long(early.stop) - long(early.start)));
  }
  count(early.clipped, count(early.clip_checked, early.observed));
  count(early.skipped, count(early.outcome_checked, early.observed));
  for (const key of /** @type {const} */ (["loss", "gradient"])) {
    const trace = early[key];
    fields(trace, "first peak latest change observed nonfinite" + (key === "gradient" ? " timing unit" : ""));
    if (key === "gradient") check(early.gradient.timing === "pre_clip" && early.gradient.unit === "gradient_l2");
    check(Boolean(count(trace.observed, early.observed)) === Boolean(trace.latest || trace.nonfinite));
    if (trace.latest) {
      check(trace.peak && long(trace.peak.step) <= long(trace.latest.step));
      const change = real(trace.latest.value) - real(trace.peak.value);
      check(change <= 0 && (!trace.first || real(trace.first.value) <= real(trace.peak.value)));
      check(Number.isFinite(change) ? sameNumber(trace.change, change) : trace.change === null);
    } else check(trace.peak === null && trace.first === null && trace.latest === null && trace.change === null);
    if (trace.first) check(trace.first.step === early.start);
    for (const field of /** @type {const} */ (["first", "peak", "latest", "nonfinite"])) {
      const point = trace[field];
      if (point === null) continue;
      fields(point, "step attempt value");
      long(point.attempt);
      check(trace.observed && long(early.first) <= long(point.step) && long(point.step) <= long(early.last));
      if (field === "nonfinite") one(point.value, ["nan", "inf", "-inf"]);
      else check(real(point.value) >= (key === "gradient" ? 0 : -Infinity));
    }
  }
}

const integrityFields = "sequence padding mode schedule adam";

/** @param {number} n @param {string} arithmetic */
function coefficient(n, arithmetic) {
  if (arithmetic === "fp64") return n;
  if (arithmetic === "fp32") return Math.fround(n);
  const bits = new DataView(new ArrayBuffer(4));
  bits.setFloat32(0, n);
  const raw = bits.getUint32(0);
  bits.setUint32(0, (raw + 0x7fff + ((raw >>> 16) & 1)) & 0xffff0000);
  return bits.getFloat32(0);
}

/** @param {Integrity} value */
function integrity(value) {
  fields(value, integrityFields + " not_checked");
  const { sequence, padding, mode, schedule, adam, not_checked } = value;
  fields(not_checked, "", integrityFields);
  for (const reason of Object.values(not_checked)) {
    one(reason, ["missing", "incompatible", "unsupported", "capture_limit", "skipped", "unknown_outcome", "invalid", "conflict"]);
  }
  if (mode === null) check(not_checked.mode);
  else {
    fields(mode, "eligible unexpected first");
    check(count(mode.eligible, 32));
    count(mode.unexpected, mode.eligible);
    if (mode.unexpected) count(mode.first, mode.eligible - mode.unexpected);
    else check(mode.first === null);
  }
  for (const key of /** @type {const} */ (["sequence", "padding", "schedule", "adam"])) {
    const rows = value[key];
    check(Array.isArray(rows) && rows.length <= 32 && (rows.length || not_checked[key]));
    if (rows.length && not_checked[key]) check(key !== "schedule" && !["skipped", "unknown_outcome"].includes(not_checked[key]));
    let prior = -1;
    for (const row of rows) {
      const id = "microbatch" in row ? count(row.microbatch, (mode?.eligible ?? 32) - 1) : count(row.group, 31);
      check(id > prior && ("microbatch" in row || not_checked[key] || id === prior + 1));
      prior = id;
    }
  }
  if (mode && !not_checked.sequence) check(sequence.length === mode.eligible);
  if (mode && !not_checked.padding) check(padding.length === mode.eligible);
  for (const row of sequence) {
    fields(row, "microbatch unit stage limit maximum over count");
    one(row.unit, ["document", "packed_row", "prompt"]);
    one(row.stage, ["before_truncation", "after_truncation", "model_input"]);
    check(count(row.limit, maximum) && count(row.count, 4096));
    check(Boolean(count(row.over, row.count)) === (count(row.maximum, maximum) > row.limit));
  }
  for (const row of padding) {
    fields(row, "microbatch convention padded visible");
    one(row.convention, ["binary", "additive"]);
    count(row.visible, count(row.padded, 65536));
  }
  for (const row of schedule) {
    fields(row, "group advances expected observed atol mismatch");
    check(count(row.advances, maximum) === schedule[0].advances && real(row.atol) === real(schedule[0].atol));
    check(real(row.atol) >= 0 && real(row.expected) >= 0 && real(row.observed) >= 0 &&
      row.mismatch === (Math.abs(real(row.observed) - real(row.expected)) > real(row.atol)));
  }
  for (const row of adam) {
    fields(row, "group configured arithmetic effective complement complement_from rounded source");
    one(row.source, ["declared", "optimizer"]);
    one(row.arithmetic, ["bf16", "fp32", "fp64"]);
    one(row.complement_from, ["configured", "effective"]);
    if (row.source === "optimizer") check(row.arithmetic !== "bf16" && row.complement_from === "configured");
    for (const n of [row.configured, row.effective, row.complement]) check(real(n) >= 0 && real(n) <= 1);
    check(real(row.configured) < 1 && row.rounded === (real(row.effective) === 1));
    check(sameNumber(row.effective, coefficient(real(row.configured), row.arithmetic)));
    const base = row.complement_from === "configured" ? row.configured : row.effective;
    check(sameNumber(row.complement, coefficient(1 - real(base), row.arithmetic)));
  }
}

/** @param {NumericalHealth} data @param {number} rank */
function numerical(data, rank) {
  fields(data, "v rank streaks weights experts peaks loss not_checked omitted");
  check(data.v === 1 && data.rank === rank);
  const { streaks, weights, experts, peaks, loss, not_checked, omitted } = data;
  fields(not_checked, "", "missing_context invalid_context stopped duplicate gap application pre_clip post_clip weights experts dtype nonfinite_peak loss history");
  fields(omitted, "", "streaks weights experts peaks");
  for (const n of [...Object.values(not_checked), ...Object.values(omitted)]) check(count(n, maximum));
  for (const rows of [streaks, weights, experts, peaks]) check(Array.isArray(rows) && rows.length <= 32);
  for (const row of streaks) {
    fields(row, "first last count timing scope attempt");
    long(row.attempt);
    check(count(row.count, maximum) && long(row.last) - long(row.first) + 1n === BigInt(row.count));
    one(row.timing, ["pre_clip", "post_clip"]);
    one(row.scope, ["rank", "job"]);
    if (row.timing === "post_clip") check(row.scope === "rank");
  }
  for (const row of [...weights, ...experts, ...peaks]) {
    long(row.attempt);
    long(row.step);
  }
  for (const row of weights) {
    fields(row, "attempt step method unchanged comparable excluded unreadable share");
    check(row.method === "equal_l2_f64");
    count(row.unchanged, count(row.comparable, maximum));
    count(row.excluded, maximum);
    count(row.unreadable, maximum);
    if (!row.comparable) check(row.share === null);
    else check(sameNumber(row.share, row.unchanged / row.comparable));
  }
  for (const row of experts) {
    fields(row, "attempt step parameter minimum_id minimum median ratio observed population reason");
    diagnosticName(row.parameter);
    if (row.population !== null) check(count(row.population, 2147483647));
    if (count(row.observed, 1024)) {
      check(row.population && row.observed <= row.population);
      count(row.minimum_id, row.population - 1);
      check(real(row.minimum) >= 0 && real(row.median) >= real(row.minimum));
      if (row.observed === 1) check(real(row.minimum) === real(row.median));
    } else check(row.minimum_id === null && row.minimum === null && row.median === null);
    if (row.population === null) one(row.reason, ["unavailable", "unsupported"]);
    else if (row.observed < row.population) check(row.reason === "incomplete");
    else check(row.reason === (real(row.median) ? null : "zero_median"));
    if (row.reason === null) check(sameNumber(row.ratio, real(row.minimum) / real(row.median)));
    else check(row.ratio === null);
  }
  for (const row of peaks) {
    fields(row, "attempt step module dtype peak limit at_limit spike");
    diagnosticName(row.module);
    one(row.dtype, ["float16", "bfloat16", "float32"]);
    const limit = row.dtype === "float16" ? 65504 : row.dtype === "float32" ? 3.4028234663852886e38 : 3.3895313892515355e38;
    check(real(row.peak) >= 0 && sameNumber(row.limit, limit) && real(row.peak) <= limit);
    check(row.at_limit === (real(row.peak) === real(row.limit)) && typeof row.spike === "boolean");
  }
  if (loss === null) return;
  fields(loss, "attempt objective size duration change ratio reason reference recent");
  long(loss.attempt);
  label(loss.objective, true);
  check(Array.from(loss.objective).length <= 64);
  for (const part of loss.objective.split("/")) diagnosticName(part, true);
  check(count(loss.size, 128) >= 3);
  count(loss.duration, maximum);
  for (const w of [loss.reference, loss.recent]) {
    fields(w, "first last median");
    check(long(w.last) - long(w.first) + 1n === BigInt(loss.size));
    real(w.median);
  }
  check(long(loss.reference.last) < long(loss.recent.first));
  if (loss.reason !== null) one(loss.reason, ["zero_baseline", "overflow"]);
  const before = real(loss.reference.median), after = real(loss.recent.median);
  const change = after - before, ratio = after / before;
  check(Number.isFinite(change) ? sameNumber(loss.change, change) : loss.change === null);
  check(Number.isFinite(ratio) ? sameNumber(loss.ratio, ratio) : loss.ratio === null);
  check(loss.reason === (!before ? "zero_baseline" : loss.change === null || loss.ratio === null ? "overflow" : null));
  check((loss.duration > 0) === (after > before));
  check(BigInt(loss.duration) <= long(loss.recent.first) - BigInt(loss.size) + 1n);
}

/** @template T @param {History<T>} data @param {number} rank @param {boolean} local @param {(value:T, local:boolean) => void} validate */
function history(data, rank, local, validate) {
  fields(data, "rows omitted not_checked");
  count(data.omitted, maximum);
  fields(data.not_checked, "", validate === integrity ? integrityFields + " detail_limit" : [...passReasons, ...expertReasons, "detail_limit"].join(" "));
  for (const n of Object.values(data.not_checked)) check(count(n, maximum));
  check(list(data.rows).length <= 16);
  for (const row of data.rows) {
    fields(row, "rank attempt step value");
    long(row.attempt);
    long(row.step);
    check(row.rank === rank);
    validate(row.value, local);
  }
}

/** @param {Capture} item @param {Family} family */
export function checkCapture(item, family, local = false) {
  count(item.rank, 2147483647);
  if (family === "integrity" && item.integrity !== undefined) history(item.integrity, item.rank, local, integrity);
  if (family === "numerical_health" && item.numerical_health !== undefined) numerical(item.numerical_health, item.rank);
  if (family === "training_diagnostics" && item.training_diagnostics !== undefined) diagnostics(item.training_diagnostics, item.rank);
  if (family === "passes" && item.passes !== undefined) history(item.passes, item.rank, local, passes);
  if (family === "expert_parameters" && item.expert_parameters !== undefined) history(item.expert_parameters, item.rank, local, experts);
  if (family === "retention" && item.retention !== undefined) retention(item.retention, item.rank);
}

/** @param {Capture[]} items @param {number[]} scope */
export function validateCapture(items, scope) {
  check(list(items).length && items.length <= scope.length);
  ranks(items.map(item => item.rank));
  for (const item of items) {
    keys(item, "rank", "passes expert_parameters retention training_diagnostics integrity numerical_health");
    check(scope.includes(item.rank) && Object.keys(item).length > 1);
    checkCapture(item, "passes", true);
    checkCapture(item, "expert_parameters", true);
    checkCapture(item, "retention", true);
    checkCapture(item, "training_diagnostics", true);
    checkCapture(item, "integrity", true);
    checkCapture(item, "numerical_health", true);
  }
}
