import { withheld } from "./routes.js";
import { replayReading } from "./local-research.js";
import { hasCurrentReport, reportMatches, staleComparison, coversReport, coversParts } from "./reports.js";

/** @param {Pick<import("../../../types/app.js").RunData, "old" | "stepsChanged" | "status" | "runId" | "ranks" | "reports" | "pending">} data */
export function currentParameterReports(data) {
  if (data.old || data.stepsChanged || data.status?.run_id && data.status.run_id !== data.runId) {
    return { reports: [], whole: null };
  }
  const reports = (data.reports ?? []).filter((report) => {
    const rank = data.ranks?.find((r) => r.rank === report.rank);
    return rank?.report && rank.attempt === report.attempt && rank.report.attempt === report.attempt &&
      (!("rank" in rank.report) || rank.report.rank === rank.rank) &&
      data.reports.filter((other) => other.rank === report.rank).length === 1 &&
      count(report.training_parts) && report.training_parts > 0 && (!("run_id" in report) || report.run_id === data.runId) &&
      Number.isSafeInteger(report.attempt) && Number.isSafeInteger(report.last_step) &&
      hasCurrentReport(rank) && report.last_step === rank.last_step &&
      reportMatches(report, rank.report, rank.rank, rank.last_step);
  });
  const replica = data.status?.replica;
  const aligned = replica && !replica.remake_pending && !replica.not_made && !replica.waiting &&
    !data.pending && !data.status?.cross_rank_unread &&
    reports.length > 0 && reports.length === Object.keys(replica.covers ?? {}).length &&
    reports.every((report) => coversReport(replica.covers?.[report.rank], report)) &&
    coversParts(replica, data.ranks) && !staleComparison(replica, reports);
  const whole = aligned && object(replica.made_with) && "whole_norms" in replica.made_with &&
    replica.made_with.whole_norms === 1 && "whole_norms" in replica ? replica.whole_norms : null;
  return { reports, whole };
}

/** @param {import("../../../types/parameters.js").ParameterReplay} d */
function replayGap(d) {
  if ("basis" in d) {
    if (!d.applied) return d.applied === false ? "Skipped" : "Application unknown";
    if (!Number(d.pre_l2)) return "Zero reference";
  } else {
    if (!d.pre_clip || !d.common_scale || !d.decomposed) return "Unverified accumulation";
    if (d.reduction !== "float32" && d.reduction !== "float64") return "Reduction precision";
    if (!Number(d.norm_a) || !Number(d.norm_b)) return "Zero norm";
  }
  return "Different support or update";
}

/** @param {import("../../../types/parameters.js").Research} subject
 * @returns {import("../../../types/parameters.js").ParameterTable[]} */
export function parameterResearch(subject) {
  if (!("source_kind" in subject) || subject.source_kind !== "research") return [];
  const cosines = [], ratios = [];
  for (const row of subject.payload) {
    const { id, family, outcome, rank, step } = row;
    if (family !== "alignment" && family !== "update") continue;
    const d = row.data && "left" in row.data ? row.data : null;
    const value = outcome === "complete" && d ? replayReading(d) : null;
    const reason = outcome === "unavailable" && d ? replayGap(d) : outcome;
    const support = outcome === "complete" && d ? d.left.sampled + " / " + d.left.elements : null;
    const address = [rank, support ? d?.left.attempt : "—", step, id?.slice(0, 12), reason, support, support && d?.left.dtype];
    if (family === "alignment") {
      const a = d && "dot" in d ? d : null;
      cosines.push([...address, a?.microbatch_a, a?.microbatch_b, a?.reduction, value]);
    } else {
      const b = d && "basis" in d ? d : null;
      ratios.push([...address, b?.basis, b?.applied == null ? "Unknown" : b.applied ? "Yes" : "No",
        b?.pre_l2?.toString(), b?.update_rms?.toString(), value]);
    }
  }
  const columns = ["Rank", "Attempt", "Step", "Replay", "State", "Sample / elements", "Precision"];
  return [
    { title: "Gradient alignment · pre-clip replay", columns: [...columns, "Microbatch A", "Microbatch B", "Reduction", "Cosine"], rows: cosines },
    { title: "Block updates", columns: [...columns, "Basis", "Applied", "Pre-update L2", "Update RMS", "Ratio"], rows: ratios },
  ].filter((table) => table.rows.length);
}

/** @param {unknown} v @returns {v is Record<string,unknown>} */
const object = (v) => v != null && typeof v === "object" && !Array.isArray(v);
/** @param {unknown} v @returns {v is number} */
const count = (v) => typeof v === "number" && Number.isSafeInteger(v) && v >= 0;

/** @param {import("../../../types/parameters.js").ParameterRow} row
 * @param {import("../../../types/parameters.js").ParameterDescriptor} item @param {unknown} data */
export function frozenRows(row, item, data) {
  if (item.version !== 1 || item.kind !== "summary" || !object(data) || !count(data.watched)) return [];
  const refused = Math.max(count(data.refused_count) ? data.refused_count : 0, item.refused_count ?? 0);
  const { watched, compared, changed, positions, elements, baselined, parameters } = data;
  if (!count(refused) || count(compared) && compared > watched || count(changed) && (!count(compared) || changed > compared)) return [];
  row.label = "Frozen check";
  row.values.push({ label: "Watched tensors", value: watched, unit: "tensors" });
  if (count(baselined)) row.values.push({ label: "Baselines", value: baselined, unit: "tensors" });
  if (count(compared)) row.values.push({ label: "Compared tensors", value: compared, unit: "tensors" });
  if (refused) row.values.push({ label: "Refused tensors", value: refused, unit: "tensors" });
  row.status = refused ? "partial" : compared === 0 && baselined ? "baseline" : "unavailable";
  const rows = [row];
  if (!count(compared) || !compared || !count(positions) || !count(elements) || !count(changed) || positions > elements) return rows;
  row.status = refused ? "partial" : "sampled";
  row.values.push({ label: "Compared positions", value: positions, unit: "positions" },
    { label: "Elements", value: elements, unit: "elements" }, { label: "Changed tensors", value: changed, unit: "tensors" });
  if (count(data.samples)) row.details.push(["Samples per tensor", data.samples]);
  const entries = object(parameters) ? Object.entries(parameters) : [];
  if (entries.length <= Math.min(8, changed)) for (const [entity, sample] of entries) {
    if (!object(sample)) continue;
    const { positions_changed: n, positions_compared: k, norm_changed: moved, since, first_position: first, max_abs_diff: diff } = sample;
    if (!count(n) || !count(k) || n > k || k > positions || typeof moved !== "boolean" || (!n && !moved) ||
        !count(since) || BigInt(since) > BigInt(row.step)) continue;
    const key = row.key + "/" + entity;
    const details = row.details.slice();
    details.push(["Since step", since], ["Norm changed", moved ? "Yes" : "No"]);
    if (n && count(first)) details.push(["First changed position", first]);
    if (n && typeof diff === "number" && Number.isFinite(diff) && diff >= 0) details.push(["Largest absolute difference", diff]);
    rows.push({ ...row, entity, key, details, target: { ...row.target, occurrence: key }, support: row.support + "/" + entity,
      values: [{ label: "Changed positions", value: n, unit: "positions" }, { label: "Compared positions", value: k, unit: "positions" }] });
  }
  const unnamed = changed - (rows.length - 1);
  if (unnamed) {
    row.values.push({ label: "Unnamed changes", value: unnamed, unit: "tensors" });
    row.status = "partial";
  }
  return rows;
}

/** @param {unknown} value @returns {value is number | "nan" | "inf" | "-inf"} */
const norm = (value) => typeof value === "number" && Number.isFinite(value) && value >= 0 ||
  value === "nan" || value === "inf" || value === "-inf";
// Report names bypass the measurement catalog. Apply its display policy here
// too, including overlapping camel-case starts and safe training token names.
const trainingName = /^(?:(?:pad|eos|bos|unk|sep|cls|mask)_token(?:_i_?ds?)?|token_(?:i_?ds?|type_i_?ds|entropy))$/;
const secret = /(?:^|_)(?:token|secret|password|passwd|pwd|api_?key|access_?key|private_?key|auth|authorization|bearer|cookie|credentials?|dsn|signing_?key|webhook_?url)(?:_|$)/;
const privateWord = /^(?:sample[_-]?[iİı][_-]?d(s)?|p[_-]?[iİı][_-]?d|host[_-]?name|path|url|password|prompt|secret)/iu;

/** @param {unknown} value */
function label(value) {
  if (typeof value !== "string" || !value || Array.from(value).length > 160 || value === "." || value === ".." ||
      !/^[\p{L}\p{N}_.-]+$/u.test(value) || withheld(value) ||
      /password|private_key|api_key|apikey|secret|prompt|sample_id|hostname|bearer|access_token/.test(value.toLowerCase())) return "Withheld";
  const words = value.replace(/([A-Z])([A-Z][a-z])/g, "$1_$2").replace(/([a-z0-9])([A-Z])/g, "$1_$2");
  for (const spelling of [value, words]) {
    const normalized = spelling.toLowerCase().replace(/[^a-z0-9]+/g, "_").replace(/^_|_$/g, "");
    if (trainingName.test(normalized)) break;
    if (secret.test(normalized)) return "Withheld";
  }
  /** @param {number} i */
  const boundary = (i) => !i || i === value.length || /[_.-]/.test(value[i - 1] + value[i]) ||
    /[A-Z]/.test(value[i]) && (/[a-z0-9]/.test(value[i - 1]) ||
      /[A-Z]/.test(value[i - 1]) && /[a-z]/.test(value[i + 1] ?? ""));
  for (let i = 0; i < value.length; i++) {
    if (!boundary(i)) continue;
    const hit = privateWord.exec(value.slice(i));
    if (hit && (boundary(i + hit[0].length) || hit[1] && boundary(i + hit[0].length - 1))) return "Withheld";
  }
  return value;
}

const refusal = new Set([
  "no_records", "capture_stopped", "not_yet", "no_record", "other_launch", "not_labelled", "label_not_read",
  "launch_unknown", "rank_not_global", "not_read", "rank_collision", "other_run_id", "nothing_stored", "not_sent",
  "weights_not_read", "grads_not_read", "elements_differ", "weight_check_partial", "total_not_combined",
]);

/** @param {unknown[]} reports @param {unknown} whole
 * @returns {import("../../../types/parameters.js").ParameterTable[]} */
export function parameterSummaries(reports, whole) {
  /** @type {unknown[][]} */
  const trends = [];
  /** @type {unknown[][]} */
  const lowest = [];
  /** @type {unknown[][]} */
  const jumps = [];
  for (const report of reports) {
    if (!object(report) || !count(report.rank) || !Number.isSafeInteger(report.attempt)) continue;
    const { rank, attempt, gradient_trend: t, update_trends: updates, weight_jumps: changes } = report;
    if (object(t) && count(t.points) && t.points >= 6 && count(t.first_step) && count(t.last_step) &&
        t.first_step < t.last_step && Number.isFinite(t.first) && Number.isFinite(t.last) &&
        (t.series === "grad_norm" || t.series === "clip_grad_norm")) {
      trends.push([rank, attempt, t.series === "grad_norm" ? "Gradient" : "Pre-clip gradient",
        t.first_step, t.last_step, t.points, Math.floor(t.points / 3), t.first, t.last,
        Number.isFinite(t.growth) ? t.growth : "—", Number.isFinite(t.per_100_steps) ? t.per_100_steps : "—"]);
    }
    if (object(updates) && count(updates.judged) && count(updates.parameters) && Array.isArray(updates.lowest)) {
      for (const entry of updates.lowest.slice(0, 10)) {
        if (object(entry) && count(entry.step) && norm(entry.update_rms) && norm(entry.baseline) && norm(entry.ratio)) {
          lowest.push([rank, attempt, label(entry.name), entry.step, entry.update_rms, entry.baseline, entry.ratio,
            updates.judged, updates.parameters]);
        }
      }
    }
    if (object(changes) && count(changes.checks) && count(changes.parameters) && Array.isArray(changes.largest)) {
      for (const entry of changes.largest.slice(0, 10)) {
        if (object(entry) && count(entry.step) && count(entry.previous_step) && norm(entry.before) && norm(entry.after) && norm(entry.ratio)) {
          jumps.push([rank, attempt, label(entry.name), entry.previous_step, entry.step, entry.before, entry.after, entry.ratio,
            changes.checks, changes.parameters]);
        }
      }
    }
  }
  const columns = ["Rank", "Report attempt"];
  const summaries = [
    { title: "Gradient trends · resolved history", rows: trends, columns: [...columns, "Series", "First step", "Last step",
      "Valid", "Per window", "First median", "Last median", "Growth", "Relative slope / 100 steps"] },
    { title: "Lowest pre-storage direction RMS ratios to prior median", rows: lowest, columns: [...columns, "Parameter", "Step",
      "RMS", "Prior median", "Ratio", "Judged", "Parameters"] },
    { title: "Largest weight norm changes", rows: jumps, columns: [...columns, "Parameter", "Previous step",
      "Step", "Before", "After", "Ratio", "Checks", "Parameters"] },
  ].filter((table) => table.rows.length);
  return [...summaries, ...wholeSummaries(whole)];
}

/** @param {unknown} whole @param {Map<number, number>} [through]
 * @returns {import("../../../types/ranks.js").RankTable[]} */
export function wholeSummaries(whole, through) {
  /** @type {import("../../../types/ranks.js").RankTable[]} */
  const summaries = [];
  if (!object(whole) || whole.v !== 1 || !Array.isArray(whole.groups) || !Array.isArray(whole.not_checked)) return summaries;
  /** @type {(string|number)[][]} */
  const values = [];
  /** @type {(string|number)[][]} */
  const gaps = [];
  for (const group of whole.groups) {
    if (!object(group) || !Array.isArray(group.ranks) || !group.ranks.length || !group.ranks.every(count)) continue;
    const members = group.ranks;
    const ranks = members.join(", ");
    /** @param {unknown} measure @param {unknown} step @param {string} kind @param {string} name */
    function add(measure, step, kind, name) {
      if (object(measure) && measure.slice === true && norm(measure.whole) && count(step)) {
        const row = [ranks, step, kind, name, measure.whole];
        if (through) {
          const local = measure.by_rank;
          if (new Set(members).size !== members.length || members.some(n => (through.get(n) ?? -1) < step) ||
              !(group.by_rank_omitted === true && local === undefined) && (!object(local) ||
                members.length !== Object.keys(local).length || members.some(n => !norm(local[n])))) {
            gaps.push([ranks, step, name, "Slice support unavailable"]);
            return;
          }
          row.push(object(local) ? members.map(n => n + " · " + local[n]).join(", ") : "—");
        }
        values.push(row);
      }
    }
    add(group.grad_norm, group.step, "Gradient total", "—");
    if (object(group.params)) for (const [name, parameter] of Object.entries(group.params)) {
      if (object(parameter)) add(parameter.grad_norm, group.step, "Gradient", label(name));
    }
    const weights = group.weights;
    if (object(weights) && object(weights.params)) for (const [name, value] of Object.entries(weights.params)) {
      add(value, weights.step, "Weight", label(name));
    }
    if (group.params_omitted || group.by_rank_omitted) gaps.push([ranks, count(group.step) ? group.step : "—", "—",
      group.params_omitted ? "Parameters omitted" : "Rank values omitted"]);
  }
  for (const gap of whole.not_checked) {
    if (!object(gap)) continue;
    const ranks = Array.isArray(gap.ranks) && gap.ranks.every(count) ? gap.ranks.join(", ") : "—";
    const names = Array.isArray(gap.parameters) ? gap.parameters.map(label).join(", ") : "—";
    const more = count(gap.parameters_omitted) ? " + " + gap.parameters_omitted : "";
    gaps.push([ranks, count(gap.step) ? gap.step : "—", names + more, typeof gap.why === "string" && refusal.has(gap.why) ? gap.why : "Withheld"]);
  }
  if (object(whole.not_combined)) for (const name of Object.keys(whole.not_combined)) {
    gaps.push(["—", "—", label(name), "Not combined"]);
  }
  if (count(whole.not_combined_omitted)) gaps.push(["—", "—", whole.not_combined_omitted, "Further exclusions"]);
  if (values.length) summaries.push({ title: "Latest whole norms · judged shard groups",
    columns: ["Ranks", "Step", "Measure", "Parameter", "Whole L2", ...(through ? ["Rank · Local L2"] : [])], rows: values });
  if (gaps.length) summaries.push({ title: "Whole norms · coverage gaps",
    columns: ["Ranks", "Step", "Parameters", "Reason"], rows: gaps });
  return summaries;
}

const dtypes = new Set(["float16", "bfloat16", "float32", "float64"]);

/** @param {unknown} value */
function precisionCounts(value) {
  if (!object(value)) return [];
  const names = Object.keys(value);
  return names.every((key) => dtypes.has(key) && count(value[key]) && value[key] > 0) ? names : [];
}

/** @param {import("../../../types/parameters.js").ParameterRow} row
 * @param {import("../../../types/parameters.js").ParameterSample} sample @param {number} remaining */
export function ordinaryWeightRows(row, sample, remaining) {
  const { value, weight_dtypes: counts, weights_unchanged_16bit: low } = sample;
  if (row.label === "weight_dtypes") {
    if (!object(value)) return [];
    row.label = "Weight precision";
    for (const name of precisionCounts(value)) row.values.push({ label: name, value: Number(value[name]), unit: "tensors" });
    return row.values.length ? [row] : [];
  }
  if (!Array.isArray(value)) return [];
  row.label = "Unchanged norms";
  row.values.push({ label: row.label, value: value.length, unit: "tensors" });
  const names = precisionCounts(counts);
  const allLow = names.length > 0 && names.every((name) => name === "float16" || name === "bfloat16");
  const listed = new Set(Array.isArray(low) ? low : []);
  const rows = [row];
  const seen = new Set();
  for (const name of value.slice(0, remaining)) {
    const entity = label(name);
    if (entity === "Withheld" || seen.has(entity)) continue;
    seen.add(entity);
    const precision = names.length === 1 ? names[0] : allLow || listed.has(entity) ? "16-bit" : "Unknown";
    const key = row.key + "/" + entity;
    rows.push({ ...row, key, entity, label: "Unchanged norm", target: { ...row.target, occurrence: key },
      support: row.support + "/" + entity + "/" + precision, values: [],
      details: [["Norm changed", "No"], ["Precision", precision], ["Element comparison", "Not checked"]] });
  }
  if (seen.size < value.length || sample.projection_omitted) row.status = "partial";
  if (seen.size < value.length) row.values.push({ label: "Withheld names", value: value.length - seen.size, unit: "names" });
  return rows;
}
