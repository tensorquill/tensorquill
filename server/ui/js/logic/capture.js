/** @import { Capture, Experts, Family, Integrity, NumericalHealth, Passes, Retention, Save, Score, Target, TrainingDiagnostics, TrainingPoint } from "../../../types/capture" */
/** @import { LocalDocument, LocalTable } from "../../../types/local" */
/** @import { RunData } from "../../../types/app" */
import { checkCapture } from "./capture-checks.js";
import { readingWhy } from "./reports.js";
import { captureName, formatNumber, rankList, utcText } from "./words.js";

const titles = { passes: "Repeated layers", expert_parameters: "Expert parameters", retention: "Domain retention", training_diagnostics: "Training diagnostics",
  integrity: "Training integrity", numerical_health: "Numerical health" };
const families = /** @type {const} */ (["passes", "expert_parameters", "retention", "training_diagnostics", "integrity", "numerical_health"]);
/** @typedef {"rank"|"step"|"target"|"sort"|"forward"} Control */
/** @typedef {Partial<Record<Control, string>> & { exact?: boolean }} Selection */
/** @typedef {{ key: Control; label: string; options: string[]; selected: number; keys: string[] }} Choice */
/** @typedef {{ title: string; facts: string[]; choices: Choice[]; tables: LocalTable[]; opened: number; exact: boolean }} Model */

/** @param {Family} family @param {Capture[]} reports @param {string} context @param {LocalTable[]} [preflight] */
function source(family, reports, context, preflight = []) {
  const covered = reports.filter(r => r[family] !== undefined).length;
  const reach = covered === reports.length && covered ? "" : covered ? covered + " of " + reports.length + " reports include detail" :
    preflight.length ? "No diagnostic report" : "No detail";
  const note = preflight.length ? "Unsloth preflight" : "";
  return { family, title: titles[family], reports, preflight, context: [context, note, reach].filter(Boolean).join(" · ") };
}

/** @param {LocalDocument | undefined} subject */
export function localCaptures(subject) {
  const doc = subject?.summary ?? subject?.basis ?? subject;
  const items = doc && !Array.isArray(doc.payload) && doc.payload.capture;
  return items ? families.filter(k => items.some(r => r[k])).map(k => source(k, items, "Local file · " + doc.generated_at_utc)) : [];
}

/** @param {RunData} data @returns {LocalTable[]} */
export function declaredPreflight(data) {
  const manifest = data.summary?.manifest;
  if (!manifest || manifest.run_id !== data.runId || manifest.schema_version !== undefined && manifest.schema_version !== 1) return [];
  const info = manifest.config?.tensorquill_unsloth;
  if (!info || typeof info !== "object" || Array.isArray(info)) return [];
  /** @param {string} key @param {string[]} options */
  const declared = (key, options) => {
    const value = info[key];
    return typeof value === "string" && options.includes(value) ? words(value) : "unknown";
  };
  const rows = [
    ["Trainer", declared("trainer", ["SFTTrainer", "unsupported"])],
    ["Batching", declared("batching", ["packed", "padding_free", "unpacked"])],
    ["Patches", declared("patch_state", ["trainer_methods"])],
    ["Import order", declared("import_order", ["conflict"])],
    ["Save configured", declared("save_configured", ["synchronous", "asynchronous"])],
    ["Save observed at preflight", declared("save_observed", ["unknown"])],
  ];
  const versions = info.versions;
  if (versions && typeof versions === "object" && !Array.isArray(versions)) {
    for (const key of ["unsloth", "unsloth_zoo", "trl", "transformers", "accelerate", "peft", "datasets", "torch"]) {
      const v = versions[key];
      if (typeof v === "string" && /^[0-9][a-zA-Z0-9.+_-]{0,47}$/.test(v) && captureName(v)) rows.push([key, v]);
    }
  }
  return [{ title: "Unsloth preflight · declared configuration", columns: ["Setting", "Manifest value"], rows }];
}

/** @param {RunData} data @param {string} view @param {boolean} stale */
export function runCaptures(data, view, stale) {
  const earlier = view === "curves" ? data.earlierRetention : null;
  /** @type {Capture[]} */
  let reports = data.reports;
  if (view === "curves" && (earlier?.length || data.reading?.earlier?.length)) {
    const old = new Set(data.reading?.earlier?.map(row => row.rank));
    for (const row of earlier ?? []) old.add(row.rank);
    reports = [...data.reports.filter(row => !old.has(row.rank)), ...(earlier ?? [])].sort((a, b) => a.rank - b.rank);
  }
  const held = earlier?.length ? "Last known data for " + rankList(earlier.map(row => row.rank)) +
    (earlier.length === 1 && earlier[0].at != null ? " · " + utcText(earlier[0].at) : "") : "";
  const context = [stale || data.old ? "Last known" : "", "Rank report", data.pending ? "Update pending" : "", held,
    readingWhy(data.reading), data.reading?.omitted ? data.reading.omitted + " ranks not read" : ""].filter(Boolean).join(" · ");
  return families.filter(k => (view === "curves" ? k === "retention" : view === "model" && k !== "retention"))
    .map(k => source(k, reports, context, k === "training_diagnostics" ? declaredPreflight(data) : []));
}

/** @param {Model} model @param {Selection} state @param {Control} key @param {string} label @param {string[]} keys @param {string[]} [options] */
function choose(model, state, key, label, keys, options = keys) {
  const selected = state[key] === undefined ? 0 : keys.indexOf(state[key]);
  if (selected < 0) model.facts.push("Selected " + label.toLowerCase() + " unavailable in this report.");
  if (keys.length > 1 || selected < 0) model.choices.push({ key, label, keys, options, selected });
  else if (options.length) model.facts.push(options[0]);
  return selected;
}

/** @param {string | null | undefined} value */
const words = value => value?.replaceAll("_", " ") ?? "—";

/** @param {Model} model @param {number | null | undefined} n @param {boolean} signed */
function number(model, n, signed = false) {
  if (n == null) return "—";
  return (signed && n > 0 ? "+" : "") + (model.exact ? String(n) : formatNumber(n));
}

/** @param {Model} model @param {Selection} state @param {Passes} value */
function passes(model, state, value) {
  if (value.not_checked.length) model.facts.push("Not checked · " + value.not_checked.map(words).join(", "));
  if (value.block === undefined) return;
  if (!value.same_population) model.facts.push("Input population unverified");
  const index = choose(model, state, "target", "Target", value.targets.map(t => t.kind + "/" + t.name),
    value.targets.map(t => t.name + " · " + t.kind));
  const t = value.targets[index];
  if (!t) return;
  const route = t.kind === "routing";
  model.facts.push("Block " + value.block + " · " + value.forwards.length + " forwards · " + (value.expected ?? "unknown") + " expected passes",
    (t.expected_calls ?? "Unknown") + " expected calls · " + t.observed + " observed · " + t.readable + " readable · " + t.missing + " missing",
    t.paired + " paired · " + t.omitted + " omitted" + (route ? " · top " + t.top_k + " of " + t.experts :
      " · peak L2 ratio " + (t.peak_ratio == null ? "—" : number(model, t.peak_ratio) + "×")));
  if (Object.hasOwn(value.bypasses, t.name)) model.facts.push("Bypass marker · " + value.bypasses[t.name]);
  model.tables.push({ title: "Pass coverage", columns: ["Pass", "Observed", "Readable", ...route ? [] : ["Peak |activation|", "Forward"]],
    rows: t.by_pass.map(row => [row.pass, row.observed, row.readable, ...route ? [] : [number(model, row.peak), row.peak_forward ?? "—"]]) });
  model.tables.push({ title: "First to final · " + (route ? "assignment shares" : "activation L2"),
    columns: ["Forward", ...route ? ["First total", "Final total", "Total variation"] : ["First", "Final", "Change", "Ratio"], "Missing evidence"],
    rows: t.pairs.map(p => [p.forward, ...route ? [p.totals?.[0] ?? "—", p.totals?.[1] ?? "—", number(model, p.distance)] :
      [number(model, p.earlier), number(model, p.later), number(model, p.change, true), p.ratio == null ? "—" : number(model, p.ratio) + "×"], words(p.reason)]) });
  if (route) {
    const stages = new Set(t.calls.flatMap(c => c.point ? [c.point] : []));
    if (stages.size) model.facts.push("Assignments · " + [...stages].join(", "));
    loads(model, state, t, value.forwards);
  }
  model.opened = 2;
  model.tables.push({ title: "Calls in forward order", columns: ["Forward", "Ordinal", "Pass", "Invocation",
    ...route ? ["Stage", "Source", "Tokens"] : ["Elements", "L2", "Mean", "Std", "Peak", "Zero fraction"], "Missing evidence"],
    rows: t.calls.map(c => [c.forward, c.ordinal, c.pass ?? "Unknown", c.invocation ?? "—", ...route ?
      [c.point ?? "—", c.form ?? "—", c.tokens ?? "—"] :
      [c.elements ?? "—", ...[c.l2, c.mean, c.std, c.amax, c.zero_fraction].map(n => number(model, n))], words(c.reason)]) });
  model.tables.push({ title: "Block visits", columns: ["Forward", "Observed visits"], rows: value.forwards.map((n,i) => [i+1,n]) });
}

/** @param {Model} model @param {Selection} state @param {Target} target @param {number[]} forwards */
function loads(model, state, target, forwards) {
  if (!forwards.length) return;
  const index = choose(model, state, "forward", "Load detail", forwards.map((_,i) => String(i + 1)), forwards.map((_,i) => "Forward " + (i + 1)));
  if (index < 0) return;
  const calls = target.calls.filter(c => c.forward === index + 1);
  const pair = target.pairs.find(p => p.forward === index + 1);
  const headers = calls.map(c => (c.pass === null ? "Ordinal " + c.ordinal : "Pass " + c.pass) +
    (c.invocation ? " · call " + c.invocation : "") + " · " + (c.point ?? words(c.reason)));
  model.tables.push({ title: "Expert assignments · forward " + (index + 1), columns: ["Expert", ...headers, "Count change"],
    rows: calls.length ? Array.from({length: target.experts ?? 0}, (_,i) =>
      [i, ...calls.map(c => c.counts?.[i] ?? "—"), number(model, pair?.changes?.[i], true)]) : [] });
}

/** @param {Model} model @param {Selection} state @param {Experts} value */
function experts(model, state, value) {
  if (value.reason) model.facts.push("Not checked · " + words(value.reason));
  if (value.omitted) model.facts.push(value.omitted + " parameters omitted");
  const names = Object.keys(value.parameters);
  const index = choose(model, state, "target", "Parameter", names);
  if (index < 0 || !names.length) return;
  const p = value.parameters[names[index]];
  if ("reason" in p) {
    model.facts.push(words(p.reason));
    return;
  }
  model.facts.push(p.expert_ids.length + " of " + p.n_experts + " experts on this rank · " + p.elements +
    " elements per slice · " + p.source + " · " + words(p.layout));
  const metrics = /** @type {const} */ (["grad_l2", "weight_l2", "update_rms"]);
  const columns = ["Gradient L2", "Weight L2", "Update RMS"];
  const when = ["before optimizer", "at step commit", "before to after optimizer"];
  const sort = choose(model, state, "sort", "Highest first", [...metrics, "id"], [...columns, "Expert ID"]);
  const metric = metrics[sort];
  const ids = p.expert_ids.map((id,i) => ({ id, i }));
  ids.sort((a,b) => metric ? (p[metric][b.i] ?? -1) - (p[metric][a.i] ?? -1) : b.id - a.id);
  model.tables.push({ title: "Rank-local slices", columns: ["Expert", ...columns.map((c,i) => c + " · " + when[i])],
    rows: ids.map(({ id, i }) => [id, ...metrics.map(k => p[k][i] === null ? words(p.missing[k]) : number(model, p[k][i]))]) });
}

/** @param {Save | null} save */
function receipt(save) {
  return save ? "Rank " + save.rank + " · attempt " + save.attempt + "\nStep " + save.after_step +
    " · save " + save.ordinal + " · event " + save.event_id : "—";
}

/** @param {Model} model @param {Retention} value */
function retention(model, value) {
  if (value.omissions.length) model.facts.push("Not checked · " + value.omissions.map(words).join(", "));
  if (!value.observations.length) model.facts.push("No observations available.");
  /** @param {Score | null} score */
  const reading = score => score?.value == null ? "—" : number(model, score.value) + " " + (score.unit ?? "unit unknown");
  /** @param {Score | null} score */
  const coverage = score => score ? (score.count ?? "?") + "/" + (score.planned ?? "?") +
    (score.source === "inspect_ai" && score.reported !== null ?
      " scored\n" + (score.completed ?? "?") + "/" + score.reported + " executions" : "") + " · " + score.status : "—";
  model.tables.push({ title: "Scores against the selected baseline",
    columns: ["Domain", "Step", "Score", "Baseline", "Change", "Better", "Items", "Baseline items", "Source", "Record"],
    rows: value.observations.map((r,i) => [r.score.domain, r.step + (r.linked ? " · save " + r.checkpoint?.ordinal + "\nattempt " + r.checkpoint?.attempt : " · unlinked"),
      reading(r.score), reading(r.baseline_score), r.delta === null ? words(r.reason) :
        number(model, r.delta, true) + " " + words(r.delta_unit) + (r.delta === 0 ? " · equal" : r.favorable ? " · favorable" : " · unfavorable"),
      r.score.direction ?? "—", coverage(r.score), coverage(r.baseline_score), r.score.source, i+1]) });
  model.tables.push({ title: "Checkpoint links and arrival", columns: ["Domain", "Record", "Evaluated step", "Link", "Checkpoint supplied", "Baseline supplied", "Arrived"],
    rows: value.observations.map((r,i) => [r.score.domain, i+1, r.step, r.linked ? "Verified" : words(r.reason), receipt(r.checkpoint),
      receipt(r.baseline), model.exact ? r.arrived_at + " s since epoch" : utcText(r.arrived_at * 1000)]) });
  model.tables.push({ title: "Score metadata and references", columns: ["Domain", "Step", "Record", "Field", "Current", "Baseline"],
    rows: value.observations.flatMap((r,i) => Object.entries(r.score).map(([key, v]) =>
      [r.score.domain, r.step, i+1, key, v ?? "—", r.baseline_score?.[/** @type {keyof Score} */ (key)] ?? "—"])) });
}

/** @param {Model} model @param {TrainingDiagnostics} item */
function training(model, { early, gradients, starvation, not_checked }) {
  if (early) {
    const range = early.kind === "observed" ? "Observed range only" :
      (early.kind === "initial" ? "Initial interval" : "Canary") + " [" + early.start + ", " + early.stop + ")";
    model.facts.push(range + " · " + (early.complete ? "complete step coverage" : "partial step coverage"),
      early.observed + (early.observed === 1 ? " optimizer attempt · step " + early.first : " optimizer attempts" +
        (early.observed ? " · steps " + early.first + "–" + early.last : "")),
      "Clipped " + early.clipped + " of " + early.clip_checked + " checked · skipped " + early.skipped + " of " + early.outcome_checked + " checked");
    /** @param {TrainingPoint | null} p */
    const point = p => p ? (typeof p.value === "number" ? number(model, p.value) : p.value) +
      " · step " + p.step + "\nattempt " + p.attempt : "—";
    model.tables.push({ title: "Early training", columns: ["Measure", "Initial", "Peak", "Latest finite", "Since peak", "Observed", "Last nonfinite"],
      rows: [early.loss, early.gradient].map((trace, i) => [i ? "Pre-clip gradient L2" : "Training loss",
        point(trace.first), point(trace.peak), point(trace.latest), number(model, trace.change, true), trace.observed, point(trace.nonfinite)]) });
  } else model.facts.push("Early training not checked");
  if (gradients) {
    if (gradients.omitted) model.facts.push(gradients.omitted + " factors omitted");
    const when = gradients.timing ? "before optimizer" : "timing unknown";
    const sorted = gradients.factors.slice().sort((a,b) => (a.relative ?? Infinity) - (b.relative ?? Infinity));
    model.tables.push({ title: "LoRA gradients " + when + " · step " + gradients.step + " · attempt " + gradients.attempt,
      columns: ["Parameter", "Gradient L2", "Peer median", "Relative (low first)", "Unavailable", "Peers", "Missing peers", "Adapter", "Role", "Factor", "Shape", "Scale"],
      rows: sorted.map(f => [f.name, number(model, f.norm), number(model, f.median),
        f.relative === null ? "—" : number(model, f.relative) + "×", words(f.reason), f.peers, f.missing, f.adapter,
        f.role, f.factor.toUpperCase(), f.shape.join(" × "), number(model, f.scale)]) });
  } else model.facts.push("Factor gradients not checked");
  model.facts.push(starvation.eligible + (starvation.eligible === 1 ? " eligible router observation" : " eligible router observations") + (starvation.omitted ? " · " + starvation.omitted + " segments omitted" : ""));
  if (starvation.segments.length) {
    model.tables.push({ title: "Expert starvation · one-based expert IDs",
      columns: ["Router", "Expert", "Attempt", "First flag", "Last flag", "Consecutive", "Recovery step", "Started in warm-up", "Stage", "Last count"],
      rows: starvation.segments.map(s => [s.router, s.expert, s.attempt, s.first, s.last, s.consecutive, s.recovery ?? "Unconfirmed",
        s.warmup === null ? "Unknown" : s.warmup ? "Yes" : "No", s.point ?? "Unknown", s.count]) });
    model.tables.push({ title: "Matched slices at last flag · one-based expert IDs",
      columns: ["Router", "Expert", "Attempt", "Step", "Parameter", "Gradient L2", "Update RMS"],
      rows: starvation.segments.flatMap(s => s.parameters.map(p =>
        [s.router, s.expert, s.attempt, s.last, p.name, number(model, p.grad_l2), number(model, p.update_rms)])) });
  }
  model.opened = 3;
  if (Object.keys(not_checked).length) model.facts.push("Not checked · " +
    Object.entries(not_checked).map(([reason,n]) => words(reason) + " (" + n + ")").join(", "));
}

/** @param {boolean} value */
const yes = value => value ? "Yes" : "No";

/** @param {Model} model @param {Integrity} value */
function integrity(model, { mode, sequence, padding, schedule, adam, not_checked }) {
  if (mode) model.facts.push("Unexpected evaluation mode on " + mode.unexpected + " of " + mode.eligible +
    (mode.eligible === 1 ? " training forward" : " training forwards") + (mode.first === null ? "" : " · first at microbatch " + mode.first));
  for (const [key, reason] of Object.entries(not_checked)) model.facts.push("Not checked · " + key + " · " + words(reason));
  model.tables.push({
    title: "Sequence lengths in tokens", columns: ["Microbatch", "Unit", "Stage", "Limit", "Maximum", "Over limit", "Checked"],
    rows: sequence.map(s => [s.microbatch, words(s.unit), words(s.stage), s.limit, s.maximum, s.over, s.count]),
  }, {
    title: "Attention to padding", columns: ["Microbatch", "Mask", "Padded positions", "Visible padding"],
    rows: padding.map(p => [p.microbatch, p.convention, p.padded, p.visible]),
  }, {
    title: "Learning rate at optimizer step", columns: ["Group", "Scheduler advances", "Expected", "Observed", "Absolute tolerance", "Mismatch"],
    rows: schedule.map(s => [s.group, s.advances, String(s.expected), String(s.observed), number(model, s.atol), yes(s.mismatch)]),
  }, {
    title: "Adam β₂ arithmetic", columns: ["Group", "Configured", "Precision", "Effective", "Rounded to 1", "Complement", "Derived from", "Source"],
    rows: adam.map(a => [a.group, String(a.configured), a.arithmetic, String(a.effective), yes(a.rounded), number(model, a.complement),
      a.complement_from, a.source]),
  });
  model.opened = 4;
}

/** @param {Model} model @param {NumericalHealth} data */
function numerical(model, { loss, streaks, weights, experts, peaks, not_checked, omitted }) {
  for (const [key, n] of Object.entries(omitted)) model.facts.push("Omitted · " + key + " (" + n + ")");
  if (Object.keys(not_checked).length) model.facts.push("Not checked · " +
    Object.entries(not_checked).map(([reason,n]) => words(reason) + " (" + n + ")").join(", "));
  if (loss) {
    const { reference, recent } = loss;
    model.tables.push({ title: "Training loss · best earlier window and recent window",
      columns: ["Objective", "Attempt", "Window size", "Earlier steps", "Earlier median", "Recent steps", "Recent median", "Change", "Ratio", "Updates above reference"],
      rows: [[loss.objective, loss.attempt, loss.size, reference.first + "–" + reference.last, number(model, reference.median),
        recent.first + "–" + recent.last, number(model, recent.median), loss.change === null ? words(loss.reason) : number(model, loss.change, true),
        loss.ratio === null ? words(loss.reason) : number(model, loss.ratio) + "×", loss.duration]] });
  } else model.facts.push("Loss windows not checked");
  if (!streaks.length) model.facts.push("No zero-gradient streaks reported");
  model.tables.push({
    title: "Consecutive zero gradient norms", columns: ["Timing", "Scope", "Attempt", "First step", "Last step", "Updates"],
    rows: streaks.map(s => [words(s.timing), s.scope, s.attempt, s.first, s.last, s.count]),
  }, {
    title: "Trainable tensors · equal L2 norms in float64", columns: ["Step", "Attempt", "Equal norms", "Comparable", "Share", "Excluded", "Unreadable"],
    rows: weights.map(w => [w.step, w.attempt, w.unchanged, w.comparable, number(model, w.share), w.excluded, w.unreadable]),
  }, {
    title: "Expert output weights · rank-local L2 norms · zero-based IDs",
    columns: ["Parameter", "Step", "Attempt", "Expert at minimum", "Minimum", "Median", "Min / median", "Observed", "Population"],
    rows: experts.map(e => [e.parameter, e.step, e.attempt, e.minimum_id ?? "—", number(model, e.minimum), number(model, e.median),
      e.ratio === null ? words(e.reason) : number(model, e.ratio) + "×", e.observed, e.population ?? "—"]),
  }, {
    title: "Activation peaks · reaching the dtype limit alone cannot establish clipping",
    columns: ["Module", "Step", "Attempt", "Dtype", "Absolute peak", "Finite limit", "At limit", "Reported spike"],
    rows: peaks.map(p => [p.module, p.step, p.attempt, p.dtype, number(model, p.peak), number(model, p.limit), yes(p.at_limit), yes(p.spike)]),
  });
  model.opened = 5;
}

/** @param {Family} family @param {Capture[]} reports @param {Selection} state @param {LocalTable[]} [preflight] */
export function captureModel(family, reports, state = {}, preflight = []) {
  /** @type {Model} */
  const model = { title: titles[family], facts: [], choices: [], tables: [], opened: 1, exact: !!state.exact };
  const candidates = reports.filter(r => r[family] !== undefined && Number.isSafeInteger(r.rank));
  if (!candidates.length) {
    model.tables.push(...preflight);
    model.facts.push("Not checked · no " + titles[family].toLowerCase() + " in the reports read.");
    return model;
  }
  const rank = choose(model, state, "rank", "Rank", candidates.map(r => String(r.rank)), candidates.map(r => "Rank " + r.rank));
  const entry = candidates[rank];
  if (!entry) return model;
  try {
    checkCapture(entry, family);
  } catch {
    model.facts.push("Not checked · invalid rank evidence.");
    return model;
  }
  if (family === "retention" && entry.retention) retention(model, entry.retention);
  else if (family === "numerical_health" && entry.numerical_health) numerical(model, entry.numerical_health);
  else if (family === "training_diagnostics" && entry.training_diagnostics) {
    training(model, entry.training_diagnostics);
    model.tables.push(...preflight);
  } else if (family === "passes" || family === "expert_parameters" || family === "integrity") {
    const history = entry[family];
    if (!history) return model;
    if (history.omitted) model.facts.push(history.omitted + (history.omitted === 1 ? " step record omitted" : " step records omitted"));
    for (const [reason, count] of Object.entries(history.not_checked)) {
      model.facts.push("History · " + words(reason) + (family === "integrity" && reason !== "detail_limit" ? " gaps on " : " on ") + count + (count === 1 ? " step" : " steps"));
    }
    const rows = history.rows;
    const ids = rows.map(r => r.attempt + "/" + r.step);
    const labels = rows.map(r => "Step " + r.step + " · attempt " + r.attempt);
    const keys = ids.map((id, i) => {
      if (ids.indexOf(id) === ids.lastIndexOf(id)) return id;
      const ordinal = BigInt(history.omitted) + BigInt(i + 1);
      labels[i] += " · record " + ordinal;
      return id + "/" + ordinal;
    });
    const index = choose(model, state, "step", "Report step", keys.reverse(), labels.reverse());
    const at = rows.length - 1 - index;
    if (!rows.length) model.facts.push("Not checked · no step detail available.");
    if (family === "integrity" && entry.integrity?.rows[at]) integrity(model, entry.integrity.rows[at].value);
    if (family === "passes" && entry.passes?.rows[at]) passes(model, state, entry.passes.rows[at].value);
    if (family === "expert_parameters" && entry.expert_parameters?.rows[at]) experts(model, state, entry.expert_parameters.rows[at].value);
  }
  model.tables = model.tables.filter(t => t.rows.length);
  return model;
}
