/** @import { RunData } from "../../../types/app" */
/** @import { Incident, Entity, Report } from "../../../types/evidence" */
/** @typedef {Incident & {share?: number, baseline_records?: number, affected?:number, affected_probes?:number}} Finding */
/** @typedef {Entity & {value?:number, recent?:number, heads?:number, baseline_probes?:number, step?:number}} Hit */
/** @import { CatalogPage, Descriptor, RecordDescriptor, SamplePage, TilePage } from "../../../types/measurements" */
/** @typedef {{entity:string, rank:number, attempt:string, step:number, family:"layer"|"probe"|"router", heads?:number, stat?:string, expert?:number, history?:boolean}} ModelChoice */
import { checkCapture } from "./capture-checks.js";
import { isIncidentStep } from "./incidents.js";
import { probeEvidence, probePanel, probeDescriptor } from "./probes.js";
import { expertSource, expertValues } from "./experts.js";
import { observedPlots, routingPoint } from "./route-view.js";
import { reportName } from "./words.js";

/** @param {unknown} value */
const safeName = value => reportName(value) ? value : null;

/** @param {unknown} n */
const value = n => typeof n === "number" && Number.isFinite(n) ? String(n) : "Unavailable";

const attention = new Set(["attention_collapse", "attention_uniform", "attention_logit_growth"]);
const activation = new Set(["activation_spike", "activation_drift", "dead_activations"]);

/** @param {Incident} item @returns {Hit[]} */
function modules(item) {
  return Array.isArray(item.modules) ? item.modules.filter(hit => typeof hit === "object" && hit !== null) : [];
}

/** @param {unknown} experts */
function numbers(experts) {
  return Array.isArray(experts) && experts.length && experts.every(n => isIncidentStep(n) && n > 0)
    ? experts.join(", ") : Array.isArray(experts) && !experts.length ? "None" : "Unavailable";
}

/** @param {Finding} item @param {Report | undefined} report @param {string | null} name */
function spikePeak({ rank, attempt, step }, report, name) {
  if (!name || !isIncidentStep(rank) || !isIncidentStep(attempt) || !isIncidentStep(step)) return;
  if (report?.rank !== rank || !report.numerical_health) return;
  try {
    checkCapture(report, "numerical_health");
  } catch {
    return;
  }
  const peaks = report.numerical_health.peaks.filter(p => p.spike && p.module === name &&
    p.attempt === String(attempt) && p.step === String(step));
  return peaks.length === 1 ? peaks[0] : undefined;
}

/** @param {Finding} item @param {RunData} data @param {Report} [report] */
export function modelDetail(item, data, report) {
  const { kind } = item;
  /** @type {[string,string][]} */
  const facts = [];
  if (activation.has(kind) || attention.has(kind)) {
    const probe = attention.has(kind);
    const spike = kind === "activation_spike";
    const dead = kind === "dead_activations";
    const measure = probe ? kind === "attention_logit_growth" ? "Largest logit" : "Mean entropy share"
      : spike ? "Extreme" : dead ? "Recent zero fraction" : "Recent median";
    const [hit] = modules(item);
    facts.push(["Module", safeName(hit?.module) ?? "Unavailable"]);
    if (!dead && !probe) facts.push(["Statistic", hit?.stat === "abs_max/std" ? hit.stat : safeName(hit?.stat) ?? "Unavailable"]);
    facts.push([measure, value(probe || spike ? hit?.value : hit?.recent)], ["Baseline", value(hit?.baseline)]);
    const peak = spike && report?.run_id === data.runId && spikePeak(item, report, safeName(hit?.module));
    if (peak) facts.push(["Absolute peak", peak.peak + " · " + peak.dtype + (peak.at_limit ? " at limit" : " below limit")]);
    if (probe) facts.push(["Heads with a finite entropy share", value(hit?.heads)], ["Baseline probes", value(hit?.baseline_probes)],
      ["Confirmed at step", value(item.confirmed_step)], ["Affected probes", value(item.affected_probes)]);
    else facts.push(["Affected steps", value(item.affected_steps)]);
    facts.push(["Affected modules", value(item.affected)]);
    const note = probe ? "The report names the first affected probe. Individual heads and the sampled map provide context."
      : spike ? "The extreme is measured against earlier observations of this module."
      : dead ? "The baseline uses the first 50 eligible module records. The recent median uses the last 10."
      : "The recent median uses 10 eligible module records and the reference uses the preceding 50. The detection step does not date the start of drift.";
    return { heading: probe ? "Attention probe" : "Activation statistics", facts, note };
  }
  if (kind === "starved_experts") {
    if (Array.isArray(item.experts)) for (const hit of item.experts) {
      if (!hit || typeof hit !== "object") continue;
      facts.push([(safeName(hit.router) ?? "Unavailable") + " · Expert " + value(hit.expert) +
        " · Step " + value("step" in hit ? hit.step : undefined), value(hit.window_share)]);
    }
    if (!facts.length) facts.push(["Expert", "Unavailable"]);
    return { heading: "Assignment share over the traffic window", facts, note: "Each step marks that expert’s first reported shortfall." };
  }
  if (kind === "moe_imbalance") {
    facts.push(["Router", safeName(item.router) ?? "Unavailable"], ["Diversity", value(item.diversity)],
      ["Overloaded experts", numbers(item.overloaded)], ["Dead experts", numbers(item.dead)]);
    return { heading: "Assignment balance", facts, note: "A token may contribute to multiple expert assignments." };
  }
  if (kind !== "routing_entropy_collapse") return null;
  facts.push(
    ["Router", safeName(item.router) ?? "Unavailable"],
    ["Mean token entropy share", value(item.share)],
    ["Baseline share", value(item.baseline)],
    ["Baseline records", value(item.baseline_records)],
    ["Experts", value(item.n_experts)],
    ["Confirmed at step", value(item.confirmed_step)],
  );
  return { heading: "Token entropy", facts, note: "Share is relative to log(experts). Assignment balance is separate context." };
}

/** @param {Incident} item @param {Report} report */
export function modelHistory(item, report) {
  const check = report.kind_checks?.[item.kind];
  const parts = [];
  if (isIncidentStep(check?.records)) {
    const label = item.kind === "activation_drift" ? "Longest eligible module history" : "Records for this check";
    parts.push(label + " · " + check.records + (isIncidentStep(check.records_needed) ? " · " + check.records_needed + " needed" : ""));
  }
  const omitted = check?.modules_not_judged ?? check?.routers_not_judged;
  if (Array.isArray(omitted) && omitted.length) {
    const prefix = attention.has(item.kind) ? "Not read at one probe or more" : "Not judged";
    parts.push(prefix + " · " + omitted.map(x => safeName(x) ?? "Withheld").join(", "));
  }
  if (item.kind === "activation_drift" && Array.isArray(report.not_checked)) {
    for (const gap of report.not_checked) {
      if (gap?.check !== "layer_overflow") continue;
      for (const [name, first] of Object.entries(gap.overflowed ?? {})) {
        if (isIncidentStep(first?.step) && Array.isArray(first.stats) && first.stats.includes("std"))
          parts.push("Standard deviation overflow · " + (safeName(name) ?? "Withheld") + " at step " + first.step);
      }
    }
  }
  const window = report.thresholds?.starve_window;
  if (item.kind === "starved_experts" && isIncidentStep(window) && window) parts.push("Window · " + window + " samples");
  if (item.kind === "moe_imbalance") parts.push("Configured base share threshold · " + value(report.thresholds?.overload_threshold));
  if (item.kind === "starved_experts") parts.push("Threshold as a fraction of even share · " + value(report.thresholds?.starve_ratio));
  return parts.join(". ");
}

/** @param {Incident} item */
export function modelChoices(item) {
  const { kind, rank, step } = item;
  /** @type {ModelChoice[]} */
  const choices = [];
  if (!isIncidentStep(rank) || !isIncidentStep(item.attempt) || !isIncidentStep(step)) return choices;
  const attempt = String(item.attempt);
  if (activation.has(kind) || attention.has(kind)) {
    for (const hit of modules(item)) {
      const entity = safeName(hit.module);
      if (!entity) continue;
      if (activation.has(kind)) {
        choices.push({ entity, rank, attempt, family: "layer", step, history: kind !== "activation_spike" });
      } else {
        const stat = kind === "attention_logit_growth" ? "max_logit" : "entropy_share";
        const entry = { entity, rank, attempt, step, heads: hit.heads, stat };
        choices.push({ ...entry, family: "probe" });
        if (isIncidentStep(item.confirmed_step) && item.confirmed_step > step)
          choices.push({ entity, rank, attempt, stat, family: "probe", step: item.confirmed_step });
      }
    }
  } else if (kind === "starved_experts" && Array.isArray(item.experts)) {
    for (const hit of item.experts) {
      const entity = safeName(hit?.router);
      if (entity && "step" in hit && isIncidentStep(hit.step) && isIncidentStep(hit.expert) && hit.expert)
        choices.push({ entity, rank, attempt, step: hit.step, expert: hit.expert, family: "router" });
    }
  } else if (kind === "routing_entropy_collapse" || kind === "moe_imbalance") {
    const entity = safeName(item.router);
    if (entity) choices.push({ entity, rank, attempt, step, family: "router" });
  }
  return choices;
}

/** @param {ModelChoice} choice @param {Descriptor[]} items */
export function modelSources(choice, items) {
  return items.filter(/** @returns {d is RecordDescriptor} */ d =>
    d.reader === "record" && d.attachment === "training" && d.source === "record" && d.version === 1 &&
    d.rank === choice.rank && d.attempt === choice.attempt && !d.label_omitted && reportName(d.entity) && d.entity === choice.entity &&
    d.family === choice.family && d.status === "available" && (d.family === "router" ?
      expertSource(d) && (d.scoring == null || d.scoring === "softmax" || d.scoring === "sigmoid") :
      probeDescriptor(d) && (d.family === "layer" && d.kind === "scalar" ||
        d.name === "attention" && d.kind === "summary" || d.name === "map" && d.kind === "matrix")));
}

/** @param {ModelChoice} choice @param {CatalogPage} catalog @param {(SamplePage|TilePage)[]} pages */
function matches(choice, catalog, pages) {
  const sources = modelSources(choice, catalog.items);
  return !catalog.next_page_token && catalog.scan_complete && pages.every(p =>
    p.generation === catalog.generation && p.history === "resolved" && p.resolution === "exact" &&
    p.rank === choice.rank && p.id === p.descriptor.id && modelSources(choice, [p.descriptor]).length === 1 &&
    sources.some(d => d.id === p.id && d.name === p.descriptor.name && d.kind === p.descriptor.kind &&
      d.scoring === p.descriptor.scoring && d.top_k === p.descriptor.top_k && String(d.shape) === String(p.descriptor.shape)) &&
    p.items.every(row => row.attempt === choice.attempt && row.ordinal == null && row.seq == null && !row.displaced));
}

// Counts on a descriptor span its history. Each bounded projection carries its own gaps.
/** @param {(SamplePage|TilePage)[]} pages @param {boolean} [unreadable] */
export function intervalCoverage(pages, unreadable = false) {
  const notes = new Set();
  if (unreadable) notes.add("Unreadable values");
  /** @param {unknown} count @param {string} label */
  function add(count, label) {
    if (count === undefined || count === 0 || count === "0") return;
    const known = isIncidentStep(count) || typeof count === "string" && /^\d{1,19}$/.test(count);
    notes.add(label + " " + (known ? count : "unknown"));
  }
  for (const page of pages) {
    if (page.complete === false && !page.next_page_token) notes.add("Incomplete read");
    add(page.missing_ranges?.length, "Missing ranges");
    add(page.missing_omitted, "Further gaps");
    add(page.omitted, "Omissions");
    add(page.projection_omitted, "Withheld");
    for (const row of page.items) {
      add(row.omitted, "Record omissions");
      if (row.projection_omitted || row.status !== "available") notes.add("Unavailable values");
    }
  }
  return notes.size ? "Partial interval · " + [...notes].join(" · ") : "";
}

/** @param {string} run @param {ModelChoice} choice @param {CatalogPage} catalog @param {SamplePage[]} pages */
export function modelProbe(run, choice, catalog, pages) {
  const first = choice.history ? Math.max(0, choice.step - 255) : choice.step;
  if (!matches(choice, catalog, pages) || pages.some(p => p.mode !== "rows" || p.next_page_token || p.thinned ||
      new Set(p.items.map(r => r.step)).size !== p.items.length ||
      p.items.some(row => BigInt(row.step) < first || BigInt(row.step) > choice.step))) return null;
  const sampled = pages.filter(p => p.items.length);
  if (new Set(sampled.map(p => p.descriptor.name)).size !== sampled.length) return null;
  const items = sampled.map(p => p.descriptor);
  const evidence = probeEvidence({ run, generation: catalog.generation, catalog: { ...catalog, items }, pages });
  const row = evidence.rows.find(r => r.step === String(choice.step));
  if (!row || row.layer !== choice.entity || row.stage !== (choice.family === "probe" ? "attention" : "layer")) return null;
  if (choice.family === "probe") {
    const heads = row.summary?.[choice.stat ?? ""];
    const shares = row.summary?.entropy_share;
    const support = Array.isArray(shares) ? shares.filter(Number.isFinite).length : 0;
    if (!Array.isArray(heads) || !heads.some(Number.isFinite) || choice.heads != null && support !== choice.heads) return null;
  }
  const { detail } = probePanel(evidence, { pin: row.target });
  if (!detail) return null;
  if (choice.family === "probe" && !row.map) detail.context = "Entropy covers rows with multiple visible keys. Sampled map unavailable.";
  if (choice.history) {
    const rows = evidence.rows.toReversed().map(({ step, summary }) =>
      [step, ...[summary?.std, summary?.abs_max, summary?.zero_frac].map(n =>
        n === "inf" || n === "-inf" || n === "nan" ? n : value(n))]);
    detail.tables.push({ title: "Recorded statistics · Steps " + first + "–" + choice.step,
      columns: ["Step", "Standard deviation", "Absolute maximum", "Zero fraction"], rows });
    detail.context = "Recorded values provide context. Only complete finite records enter the judge’s history.";
  }
  return { detail, coverage: intervalCoverage(pages, evidence.tables.length > 0) };
}

/** @param {Incident} item @param {ModelChoice} choice */
export function modelRange(item, choice) {
  const step = BigInt(choice.step);
  const end = item.kind === "routing_entropy_collapse" && isIncidentStep(item.confirmed_step)
    ? BigInt(item.confirmed_step) : step;
  // Starvation counts positive observations, which can be far apart.
  const first = choice.expert || choice.history ? BigInt(Math.max(0, choice.step - 255)) : step;
  return { first, last: end >= first && end - first < 256n ? end : step };
}

/**
 * @param {ModelChoice} choice @param {CatalogPage} catalog @param {(SamplePage|TilePage)[]} pages
 * @param {import("./route-view.js").Attachments} range @param {unknown} [window]
 */
export function modelRouter(choice, catalog, pages, range, window) {
  if (!matches(choice, catalog, pages) || pages.some(p => p.items.some(row =>
      BigInt(row.step) < range.first || BigInt(row.step) > range.last))) return null;
  const { segments, issues } = expertValues(pages, true);
  const found = segments.filter(s => s.router === choice.entity && s.rank === choice.rank && s.attempt === choice.attempt &&
    s.columns.some(c => c.step === String(choice.step) && (!choice.expert || c.cells[choice.expert - 1])));
  if (found.length !== 1) return null;
  const [segment] = found;
  const { last } = range;
  let { first } = range;
  const positive = segment.columns.filter(c => c.assignments && c.assignments !== "0");
  const start = isIncidentStep(window) && window > 0 ? positive.at(-window) : null;
  if (choice.expert && start) first = BigInt(start.step);
  const columns = segment.columns.filter(c => BigInt(c.step) >= first);
  const coverage = intervalCoverage(pages);
  const partial = Boolean(coverage || issues.length || segments.length !== 1 || choice.expert && !start ||
    columns.length !== Number(last - first + 1n) || columns.some(c => c.assignments == null));
  const totals = !partial && columns.length === segment.columns.length ? segment.window : null;
  const [plot] = observedPlots([{ ...segment, columns, window: totals }], { first, last });
  const note = [plot.label, !segment.scoring && "Scoring unavailable",
    columns.some(c => c.tokenEntropy == null) && "Token entropy unavailable for some or all columns",
    coverage, partial && "Incomplete window · missing columns or support"].filter(Boolean).join(". ");
  return { ...plot, partial, note };
}

/**
 * @param {ModelChoice} choice @param {import("./route-view.js").RoutingPlot} plot
 * @param {import("../../../types/selection").Selection} selection
 */
export function modelSelection(choice, plot, selection) {
  return choice.expert && !selection.preview && !selection.pin
    ? { preview: routingPoint(plot, String(choice.step), choice.expert) } : selection;
}
