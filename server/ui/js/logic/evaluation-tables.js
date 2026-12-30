/** @import { LocalDocument, LocalScore, LocalTable } from "../../../types/local" */
/** @import { EvaluationSeries, ScoreReading, SeedReading, ComparisonReading, ComparisonSide } from "../../../types/evaluations" */
import { zoomRange } from "./grid.js";
import { evaluations } from "./evaluations.js";

/** @typedef {{ facts: string[], tables: LocalTable[], opened: number, emphasis?: number, plot?: ReturnType<typeof alignment> }} Detail */

/** @typedef {(id?: string | null) => string} Alias */

/** @param {number | bigint | null} n */
function statistic(n) {
  if (n == null) return "—";
  return typeof n === "number" && !Number.isInteger(n) ? Number(n.toPrecision(8)) : n;
}

/** @param {number | bigint | null} n */
function signed(n) {
  return (n != null && n > 0 ? "+" : "") + statistic(n);
}

/** @param {string | null} ns */
function elapsed(ns) {
  if (ns == null) return "Time unknown";
  const padded = ns.padStart(10, "0");
  return (padded.slice(0, -9) + "." + padded.slice(-9)).replace(/\.?0+$/, "") + " s";
}

/** @param {ScoreReading} point */
function place({ step, data: { checkpoint } }) {
  return "step " + step + (checkpoint ? " · attempt " + checkpoint.attempt + " · save " + checkpoint.ordinal : " · no save");
}

/** @param {LocalScore} metric @param {Alias} alias @returns {LocalTable} */
function identity(metric, alias) {
  return { title: "Metric identity", columns: ["Field", "Supplied value or ID"],
    rows: Object.entries(metric).filter(([name]) => name !== "value").map(([name, value]) => [name, typeof value === "string" && value.length === 64 ? alias(value) : String(value ?? "—")]) };
}

/** @param {LocalScore} metric @param {Alias} alias */
function scope(metric, alias) {
  return [metric.unit ?? "Unit unknown", metric.direction ? metric.direction + " is better" : "Direction unknown",
    "Split " + alias(metric.split), "Items " + (metric.count ?? "unknown")];
}

/** @param {EvaluationSeries} series @param {Alias} alias @returns {Detail} */
function scores({ metric, points, window, best, crossings }, alias) {
  const { count, mean, median, min, max, change } = window;
  const facts = [...scope(metric, alias), count + " eligible in this file", "Mean " + statistic(mean), "Median " + statistic(median),
    "Range " + (min == null ? "—" : min + "–" + max), "Change " + signed(change),
    best.length ? "Best observed " + best[0].data.score.value + " at " + place(best[0]) + (best.length > 1 ? " · " + best.length + " tied" : "") : "Best unavailable"];
  const winners = new Set(best);
  /** @type {LocalTable[]} */
  const tables = [{
    title: "Checkpoint scores", columns: ["Evaluated at", "Score", "Link", "Baseline", "Difference", "Status", "Arrival (UTC)", "Record ID"],
    rows: points.map((p) => {
      const { score, baseline, arrived_at_utc } = p.data;
      const { linked, eligible, delta, favorable } = p.result;
      const cue = delta == null ? "" : delta == 0 ? " · equal" : favorable ? " · favorable" : " · unfavorable";
      return [place(p), String(score.value ?? "—") + (winners.has(p) ? " · best" : ""),
        linked ? "Verified" : "Unlinked", baseline ? String(baseline.value ?? "—") + (baseline.unit !== score.unit ? " " + (baseline.unit ?? "unit unknown") : "") : "Missing",
        signed(delta) + cue, p.outcome.replaceAll("_", " ") + (eligible ? "" : " · excluded"), arrived_at_utc, alias(p.id)];
    }),
  }];
  if (crossings.length) tables.push({
    title: "First observed crossing · user-supplied progress from start", columns: ["Target", "First crossing", "Training time", "Valid tokens"],
    rows: crossings.map(({ target, first, elapsed_ns, unique_valid_tokens }) => [String(target), first ? place(first) : "Not established",
      elapsed(elapsed_ns), unique_valid_tokens == null ? "Unknown" : unique_valid_tokens + " tokens"]),
  });
  const intervals = points.flatMap((p) => {
    const i = p.data.interval;
    return i ? [[place(p), i.lower + "–" + i.upper, String(i.level), i.unit, alias(i.method), alias(p.id)]] : [];
  });
  if (intervals.length) tables.push({ title: "Item intervals", columns: ["Evaluation", "Interval", "Confidence", "Sampling unit", "Method ID", "Record ID"], rows: intervals });
  tables.push(identity(metric, alias), { title: "Source records", columns: ["Evaluation", "Checkpoint ID", "Record ID", "Target", "Baseline split ID", "Baseline unit"],
    rows: points.map((p) => [place(p), alias(p.data.checkpoint?.checkpoint), alias(p.id), String(p.data.target ?? "—"),
      alias(p.data.baseline?.split), p.data.baseline?.unit ?? "—"]) });
  return { facts, tables, opened: crossings.length ? 2 : 1 };
}

/** @param {SeedReading} entry @param {Alias} alias @returns {Detail} */
function seedPairs({ data, result, id, runs }, alias) {
  const { count, mean, sample_sd, pairs } = result;
  const facts = [...scope(data.metric, alias), data.independent ? "Independent seeds declared" : "Independence unverified",
    count + (count === 1 ? " pair" : " pairs"), "Mean difference " + signed(mean),
    "Sample SD " + (sample_sd == null ? "unavailable" : statistic(sample_sd))];
  return { facts, opened: 2, tables: [
    { title: "Matched training seeds · A − B", columns: ["Seed ID", "Paired difference"],
      rows: pairs.length ? pairs.map((p) => [alias(p.seed), signed(p.delta)]) : [["No unambiguous pair", "—"]] },
    { title: "Supplied runs", columns: ["Seed ID", "Variant", "Value", "Unit", "State", "Pairing", "Split ID",
      "Evaluator ID", "Revision ID", "Population ID", "Items"],
      rows: runs.map(({ seed, variant, score, reason }) =>
        [alias(seed), variant === data.left ? "A" : "B", String(score.value ?? "—"), score.unit ?? "Unknown",
          score.status ?? "—", reason ?? "Matched", alias(score.split), alias(score.evaluator), alias(score.revision),
          alias(score.population), score.count ?? "—"]) },
    { title: "Source identities", columns: ["Source", "ID"], rows: [["A", alias(data.left)], ["B", alias(data.right)], ["Record", alias(id)]] },
    identity(data.metric, alias),
  ] };
}

/** @param {number[]} ranks */
function rankList(ranks) {
  const others = ranks.length - 6;
  return ranks.slice(0, 6).join(", ") + (others > 0 ? " and " + others + " more" : "");
}

/** @param {string} label @param {ComparisonSide | null} side */
function population(label, side) {
  if (!side) return label + " · population unavailable";
  const { selected, ranks, omitted, missing, unjudged } = side;
  const parts = [label, selected !== null ? "selected rank " + selected : "all ranks " + rankList(ranks)];
  if (omitted.length) parts.push("outside display " + rankList(omitted));
  if (missing.length) parts.push("missing " + rankList(missing));
  if (unjudged.length) parts.push("unjudged " + rankList(unjudged.map(r => r.rank)));
  return parts.join(" · ");
}

/** @param {ComparisonReading} entry @param {Alias} alias @returns {Detail} */
function comparison({ data, id, deltas, rank, scope }, alias) {
  const { peer, reference, primary, points, state, first, not_said_by, differs, config_changes } = data;
  const verdict = {
    diverged: "First divergence at step " + first, no_divergence: "No divergence detected",
    no_answer: "Divergence unknown", not_read: "Not read", no_records: "No records", ranks_differ: "Ranks differ",
  }[state];
  const facts = ["Reported · " + verdict, data.common + " common steps",
    not_said_by.length ? "Checks missing from " + not_said_by.join(" and ") : data.same + " matching checks · " + differs.length + " different",
    peer ? "Changed settings " + config_changes.length : "Peer report missing",
    points.length ? "Unit ID " + alias(data.unit) : "Alignment unknown", "Series owner rank " + rank,
    population("A", scope.A), population("B", scope.B)];
  /** @type {LocalTable[]} */
  const tables = [];
  if (points.length) tables.push({ title: "Aligned measurements · " + points.length + " supplied steps",
    columns: ["Step", "A", "B", "A − B"], rows: points.map(({ step, a, b }, i) => [step, String(a ?? "—"), String(b ?? "—"), signed(deltas[i])]) });
  if (differs.length) tables.push({ title: "Check differences", columns: ["Check", "A", "B"],
    rows: differs.map(({ kind, a, b }) => [kind, a.replaceAll("_", " "), b.replaceAll("_", " ")]) });
  if (config_changes.length) tables.push({ title: "Configuration differences", columns: ["Changed setting ID"],
    rows: config_changes.map(key => [alias(key)]) });
  const rows = Object.entries(scope).flatMap(([label, side]) => {
    if (!side) return [];
    const omitted = new Set(side.omitted);
    const missing = new Set(side.missing);
    const unjudged = new Map(side.unjudged.map(r => [r.rank, r.state]));
    return side.ranks.map(n => [label, n, omitted.has(n) ? "Outside display" : "—",
      missing.has(n) ? "Missing" : "—", unjudged.get(n)?.replaceAll("_", " ") ?? "—"]);
  });
  tables.push({ title: "Original rank coverage", columns: ["Side", "Rank", "Narrowing", "Missing", "Unjudged reason"], rows });
  tables.push({ title: "Source identities", columns: ["Source", "ID"],
    rows: [["Run A", alias(primary.run)], ["Revision A", alias(primary.revision)], ["Run B", alias(reference.run)], ["Revision B", alias(reference.revision)],
      ["Series", alias(data.series)], ["Unit", alias(data.unit)], ["Record", alias(id)]] });
  const plot = alignment(data);
  if (points.length && !plot) facts.push("Table only · outside plot limits or no finite values");
  return { facts, tables, opened: points.length ? 1 : 0, emphasis: 0, plot };
}

/** @param {LocalDocument} [subject] */
export function evaluationGroups(subject) {
  const model = evaluations(subject);
  /** @type {Map<string, string>} */
  const ids = new Map();
  /** @type {Alias} */
  function alias(id) {
    if (!id) return "—";
    const label = ids.get(id) ?? "#" + (ids.size + 1);
    ids.set(id, label);
    return label;
  }
  /** @type {{ name: string, detail: Detail }[]} */
  const groups = model.series.map((s) => ({
    name: "Scores · rank " + s.rank + " · task " + alias(s.metric.task) + " · key " + alias(s.metric.key) + " · split " + alias(s.metric.split) + " · " + (s.metric.direction ?? "unknown"),
    detail: scores(s, alias),
  }));
  for (const row of model.seeds) groups.push({
    name: "Training seeds · rank " + row.rank + " · step " + row.step + " · task " + alias(row.data.metric.task),
    detail: seedPairs(row, alias),
  });
  for (const row of model.comparisons) groups.push({
    name: "Comparison · rank " + row.rank + " · through step " + row.step + " · series " + alias(row.data.series),
    detail: comparison(row, alias),
  });
  const incomplete = model.unavailable.length;
  if (incomplete && groups.length) groups.push({
    name: "Incomplete records",
    detail: { facts: ["Excluded from results"], opened: 1, tables: [
      { title: "Incomplete records", columns: ["Rank", "Step", "Source", "Status", "Record ID"],
        rows: model.unavailable.map(r => [r.rank, r.step, r.family, r.status, alias(r.id)]) },
    ] },
  });
  return { groups, note: "Supplied snapshot · IDs local to this file · " + model.omitted + " omitted overall · " + incomplete + " incomplete" };
}

/** @param {ComparisonReading["data"]} data */
export function alignment({ points, first }) {
  const steps = points.map(p => Number(p.step));
  if (!steps.length || steps.length > 1024 || !steps.every(Number.isSafeInteger)) return;
  const series = points.map(({ a, b }) => [a, b].map(v => typeof v === "string" || v === null ? null : Number(v)));
  const values = series.flat().filter(v => v !== null);
  if (!values.length || values.some(v => Number.isInteger(v) && !Number.isSafeInteger(v))) return;
  const max = Math.max(...values), min = Math.min(...values);
  const scale = Math.max(Math.abs(min), Math.abs(max)) || 1;
  const position = steps.map(step => steps.length === 1 ? 500 : 1000 * (step - steps[0]) / (steps[steps.length - 1] - steps[0]));
  // Adjacent updates must remain distinct in SVG's single-precision viewport.
  if (steps[steps.length - 1] - steps[0] >= 2 ** 23) return;
  const traces = [0, 1].map(column => {
    let path = "";
    series.forEach((pair, i) => {
      const v = pair[column];
      if (v == null) return;
      const y = max === min ? 60 : 120 * (max / scale - v / scale) / (max / scale - min / scale);
      const join = i && steps[i] === steps[i - 1] + 1 && series[i - 1][column] != null;
      path += (join ? "L" : "M") + position[i] + " " + y + "h0";
    });
    return path;
  });
  const initial = Math.max(0, points.findIndex(p => p.step === first));
  return { steps, traces, min, max, initial, extent: { first: steps[0], last: steps[steps.length - 1] } };
}

/** @typedef {NonNullable<ReturnType<typeof alignment>>} Alignment */
/** @typedef {{ pin?: number, preview?: number, range?: import("../../../types/selection").StepRange }} AlignedSelection */
/** @typedef {"ArrowLeft" | "ArrowRight" | "Enter" | "Escape" | "leave" | "in" | "out" | "reset" | { fraction: number, commit: boolean }} AlignedAction */

/** @param {Alignment} plot @param {AlignedSelection} state @param {AlignedAction} action @returns {AlignedSelection} */
export function selectAligned(plot, state, action) {
  const { steps, initial, extent } = plot;
  let { pin, preview, range = extent } = state;
  const current = preview ?? pin ?? steps[initial];
  if (typeof action === "object") {
    const x = Math.max(0, Math.min(1, action.fraction));
    preview = range.first + Math.round(x * (range.last - range.first));
    if (action.commit && steps.includes(preview)) {
      pin = preview;
      preview = undefined;
    }
  } else if (action === "Enter") {
    if (steps.includes(current)) {
      pin = current;
      preview = undefined;
    }
  } else if (action === "leave" || action === "Escape") {
    if (action === "Escape" && preview === undefined) pin = undefined;
    preview = undefined;
  } else if (action === "ArrowRight" || action === "ArrowLeft") {
    const next = action === "ArrowRight" ? steps.find(n => n > current) : steps.findLast(n => n < current);
    if (next !== undefined) preview = next;
  } else {
    range = action === "reset" ? extent : zoomRange(range, String(current), action === "in" ? 1 : -1, extent);
  }
  return { pin, preview, range };
}

/** @param {Alignment} plot @param {LocalTable} table @param {AlignedSelection} state */
export function alignedReading({ steps, initial, extent }, table, { pin, preview, range = extent }) {
  const step = preview ?? pin ?? steps[initial];
  const index = steps.indexOf(step);
  const label = preview !== undefined ? "Preview · " : pin !== undefined ? "Pinned · " : "";
  const values = table.rows[index];
  const line = values ? "A " + values[1] + " · B " + values[2] + " · A − B " + values[3] : "No supplied sample";
  const note = preview !== undefined && pin !== undefined ? " · Pinned at " + pin : "";
  const outside = step < range.first || step > range.last;
  /** @param {number} n */
  const x = n => extent.first === extent.last ? 500 : 1000 * (n - extent.first) / (extent.last - extent.first);
  const full = range.first === extent.first && range.last === extent.last;
  return {
    index, step, range, full, text: label + "Step " + step + " · " + line + (outside ? " · outside zoom" : "") + note,
    start: full ? 0 : x(range.first), width: full ? 1000 : x(range.last) - x(range.first),
    guide: !outside && (preview !== undefined || pin === undefined) ? x(step) : null,
    marker: pin !== undefined && pin >= range.first && pin <= range.last ? x(pin) : null,
  };
}
