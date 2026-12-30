/** @import { LocalDocument, LocalReport, SaveProgress } from "../../../types/local" */
/** @import { Evaluations, EvaluationSeries, ScoreReading, Crossing } from "../../../types/evaluations" */
import { numeric, sameNumber } from "./local-json.js";
import { membership, savedKey, scoreDifference, scoreGroup, scoreMean } from "./local-research.js";

/** @param {ScoreReading} a @param {ScoreReading} b */
function chronological(a, b) {
  return Number(BigInt(a.step) - BigInt(b.step)) ||
    Number(BigInt(a.data.checkpoint?.ordinal ?? -1) - BigInt(b.data.checkpoint?.ordinal ?? -1)) ||
    a.id.localeCompare(b.id);
}

/** @param {ScoreReading[]} points @param {Map<string, SaveProgress>} saves @returns {EvaluationSeries} */
function summarize(points, saves) {
  points.sort(chronological);
  const { value: _, ...metric } = points[0].data.score;
  const eligible = points.filter(point => point.result.eligible);
  const count = eligible.length;
  const first = eligible[0], last = eligible[count - 1];
  const ambiguous = eligible.some(point => {
    const ordinal = point.data.checkpoint?.ordinal;
    return (ordinal === first.data.checkpoint?.ordinal && !sameNumber(point.data.score.value, first.data.score.value)) ||
      (ordinal === last.data.checkpoint?.ordinal && !sameNumber(point.data.score.value, last.data.score.value));
  });
  const change = count > 1 && !ambiguous ?
    scoreDifference(last.data.score.value, first.data.score.value, first.floating || last.floating) : null;
  const ordered = [...eligible].sort((a, b) => {
    const left = numeric(a.data.score.value), right = numeric(b.data.score.value);
    return left < right ? -1 : left > right ? 1 : 0;
  });
  const min = count ? numeric(ordered[0].data.score.value) : null;
  const max = count ? numeric(ordered[count - 1].data.score.value) : null;
  const optimum = metric.direction === "higher" ? max : min;
  const best = eligible.filter(point => sameNumber(point.data.score.value, optimum));
  const mean = count ? scoreMean(ordered) : null;
  const median = count ? scoreMean(ordered.slice(Math.floor((count - 1) / 2), Math.floor(count / 2) + 1)) : null;

  /** @type {Crossing[]} */
  const crossings = [];
  for (const point of points) {
    if (point.data.target === null) continue;
    const target = numeric(point.data.target);
    let hit = crossings.find(entry => sameNumber(entry.target, target));
    if (!hit) {
      hit = { target, first: null, elapsed_ns: null, unique_valid_tokens: null };
      crossings.push(hit);
    }
    if (hit.first || !point.result.eligible || !point.data.checkpoint) continue;
    const value = numeric(point.data.score.value);
    if (metric.direction === "higher" ? value < target : value > target) continue;
    hit.first = point;
    const progress = saves.get(savedKey(point, point.data.checkpoint));
    hit.elapsed_ns = progress?.elapsed_ns ?? null;
    hit.unique_valid_tokens = progress?.unique_valid_tokens ?? null;
  }
  return { rank: points[0].rank, metric, points, window: { count, mean, median, min, max, change }, best, crossings };
}

/** @param {LocalReport} report @param {number | null} [selected] */
function side(report, selected = null) {
  const { missing, unjudged } = report.coverage;
  return {
    selected, ranks: membership(report, selected),
    omitted: selected === null ? report.identity.ranks.map(r => r.rank).filter(rank => !report.scope.includes(rank)) : [],
    missing: selected === null ? missing : [], unjudged: selected === null ? unjudged : [],
  };
}

/** Only inspect an already validated import. Its provenance and match are independent of the live run.
 * @param {LocalDocument} [subject] @returns {Evaluations} */
export function evaluations(subject) {
  /** @type {Evaluations} */
  const result = { series: [], seeds: [], comparisons: [], unavailable: [], omitted: "0" };
  if (!subject || !("source_kind" in subject) || subject.source_kind !== "research") return result;
  /** @type {Map<string, SaveProgress>} */
  const saves = new Map();
  /** @type {Map<string, ScoreReading[]>} */
  const groups = new Map();
  for (const row of subject.payload) {
    if (row.status !== "complete") {
      const { rank, step, id, family, status } = row;
      if (family === "score" || family === "save" || family === "seeds" || family === "comparison") {
        result.unavailable.push({ rank, step, id, family, status });
      }
    } else if (row.family === "save" && row.data.progress) {
      saves.set(savedKey(row, row.data), row.data.progress);
    } else if (row.family === "score") {
      const key = scoreGroup(row.rank, row.data.score);
      const points = groups.get(key) ?? [];
      points.push(row);
      groups.set(key, points);
    } else if (row.family === "seeds") {
      const runs = row.data.runs.map((run, i) => ({ ...run, reason: row.runReasons[i] }));
      result.seeds.push({ ...row, runs });
    } else if (row.family === "comparison") {
      const { peer, ranks_read } = row.data;
      const scope = { A: side(subject.basis, ranks_read?.A), B: peer ? side(peer, ranks_read?.B) : null };
      result.comparisons.push({ ...row, scope });
    }
  }
  result.series = Array.from(groups.values(), points => summarize(points, saves));
  result.omitted = subject.coverage.reduce((sum, r) => sum + BigInt(r.omitted) +
    (subject.scope.includes(r.rank) ? 0n : BigInt(r.records)), 0n).toString();
  return result;
}
