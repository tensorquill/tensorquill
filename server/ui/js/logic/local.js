/** @import { RunRoute } from "../../../types/app" */
/** @import { LocalDocument, LocalReport, LocalIdentity, LocalRelation, LocalState, LocalTable, LocalPanel, LocalChoice, LocalAggregate, LocalReportPreview, ObservationDocument, Observation } from "../../../types/local" */
import { localProbeTables } from "./probes.js";
import { parameterResearch } from "./parameters.js";
import { validateTraces } from "./local-traces.js";
import { traceTables } from "./trace-tables.js";
import { validateResearch } from "./local-research.js";
import { validateOperations } from "./local-operations.js";
import { memoryPeers } from "./devices.js";
import { deviceTables, validateDevices } from "./local-devices.js";
import { validateReport } from "./local-report.js";
import { field, localJSON, reference, same } from "./local-json.js";
import { AREAS, publicIncident, routeHash, runLocator } from "./routes.js";

/** @param {unknown} value @returns {value is Record<string, unknown>} */
function container(value) {
  return value !== null && typeof value === "object";
}

/** @param {unknown} value @returns {unknown} */
function freeze(value) {
  if (container(value)) {
    if (value instanceof Number) return value.valueOf();
    for (const key of Object.keys(value)) value[key] = freeze(value[key]);
    Object.freeze(value);
  }
  return value;
}

/** @param {Uint8Array} bytes @param {string} run @returns {Promise<Readonly<LocalDocument>>} */
export async function inspectLocal(bytes, run) {
  /** @type {LocalDocument} */
  let doc;
  try {
    const candidate = localJSON(bytes);
    if (!container(candidate)) throw new Error("invalid");
    if (candidate.summary !== undefined && candidate.source_kind === undefined) doc = await validateOperations(candidate);
    else {
      if (candidate.source_kind === "devices") validateDevices(candidate);
      else if (candidate.source_kind === "traces") validateTraces(candidate);
      else if (candidate.source_kind === "research") validateResearch(candidate);
      else validateReport(candidate);
      doc = candidate;
    }
  } catch {
    throw new Error("invalid");
  }
  if (!runLocator(run) || await reference(run) !== (doc.summary ?? doc).identity.run) throw new Error("foreign");
  freeze(doc);
  return doc;
}

/** @param {LocalDocument} [doc] */
function incompatibleOrigin(doc) {
  const report = doc?.summary ?? doc?.basis ?? doc;
  if (!report || !isReport(report)) return false;
  return Object.values(report.coverage.origins ?? {}).some(({ identity }) => {
    const peers = new Map(identity.ranks.map((r) => [r.rank, r]));
    return identity.run !== report.identity.run || identity.revision !== report.identity.revision ||
      report.identity.ranks.some((row) => Object.keys(row).some((key) => field(row, key) !== field(peers.get(row.rank), key)));
  });
}

// A match describes two explicitly supplied offline identities only.
/**
 * @param {LocalDocument} [subject]
 * @param {LocalDocument} [reference]
 * @param {LocalDocument} [earlier]
 * @returns {LocalRelation}
 */
export function localMatch(subject, reference, earlier) {
  subject = subject?.summary ?? subject;
  const current = reference?.identity;
  const past = earlier?.identity;
  if (past && (!current || current.run !== past.run || same(current, past) ||
      current.ranks.length + past.ranks.length > 10000)) throw new Error("ambiguous");
  if ([reference, earlier].some((doc) => doc && (doc.summary || doc.basis || !("findings" in doc.payload) || !doc.payload.findings || incompatibleOrigin(doc)))) {
    throw new Error("ambiguous");
  }
  if (incompatibleOrigin(subject)) return "incompatible";
  if (!subject || !current) return "separate";
  if (subject.identity.run !== current.run) throw new Error("foreign");
  return same(subject.identity, current) ? "exact" : past && same(subject.identity, past) ? "historical" : "separate";
}

/** @param {RunRoute} route */
export function shareView(route) {
  if (!runLocator(route.run) || route.run.includes(".") || ("local" in route && route.local) || ("legacy" in route && route.legacy)) return null;
  if (route.view === "incident") {
    const key = route.key;
    if (typeof key !== "string" || !publicIncident(key)) return null;
    const match = /^(?:rank(\d+)|run):[a-z_]+:(\d+)(?:~attempt=(\d+))?$/.exec(key);
    if (!match || Number(match[1]) > 2147483647 || match.slice(1).some((v) =>
      v !== undefined && (!Number.isSafeInteger(Number(v)) || String(Number(v)) !== v))) return null;
  } else if (typeof route.view !== "string" || !Object.hasOwn(AREAS, route.view)) return null;
  return routeHash(route);
}

/** @param {string[]} items */
function counts(items) {
  /** @type {Record<string, number>} */
  const totals = {};
  for (const item of items) totals[item] = (totals[item] ?? 0) + 1;
  return totals;
}

// Never serialize a document, a location or rendered text for the clipboard.
/** @param {Observation} row @returns {string[]} */
function issues(row) {
  if ("family" in row) {
    const reason = row.data && "reason" in row.data ? row.data.reason : undefined;
    return ["complete", "diverged", "no_divergence"].includes(row.outcome) ? [] : [reason ?? row.outcome];
  }
  if ("tool" in row) return [...new Set(Object.values(row.result).map((r) => r.reason).filter((reason) => reason !== null))];
  return row.result.gaps;
}

/** @param {LocalReport | ObservationDocument} doc @returns {doc is LocalReport} */
function isReport(doc) {
  return !Array.isArray(doc.coverage);
}

/** @param {LocalDocument} input @returns {LocalAggregate} */
export function aggregate(input) {
  const doc = input.summary ?? input;
  /** @type {LocalAggregate} */
  const data = {
    provenance: doc.provenance, source: input.summary ? "operations" : doc.source_kind,
    schema_version: doc.schema_version, source_version: doc.source_version,
    ranks_in_scope: doc.scope.length, training_ranks: doc.identity.ranks.length,
  };
  if (!isReport(doc)) {
    data.observations = doc.payload.length;
    data.ranks_with_observations = new Set(doc.payload.map((r) => r.rank)).size;
    const limitations = doc.payload.map(issues);
    data.limited_observations = limitations.filter((reasons) => reasons.length).length;
    data.limitations = counts(limitations.flat());
    if (doc.source_kind === "devices") {
      data.coverage = { dcgm: counts(doc.coverage.map((r) => r.dcgm)), ncu: counts(doc.coverage.map((r) => r.ncu)) };
      data.omissions = doc.omissions.length;
    } else {
      data.coverage = counts(doc.coverage.map((r) => r.state));
      if (doc.source_kind === "research") {
        data.results = counts(doc.payload.map((r) => r.outcome));
        data.omissions = doc.coverage.reduce((sum, r) => sum + BigInt(r.omitted) + (doc.scope.includes(r.rank) ? 0n : BigInt(r.records)), 0n).toString();
      } else data.omissions = doc.omissions.windows;
    }
  } else {
    const c = doc.coverage;
    const o = doc.omissions;
    Object.assign(data, /** @satisfies {LocalReportPreview} */ ({
      world_size: c.world_size, findings: doc.payload.findings.length, total_findings: doc.payload.total,
      lines_left_out: c.lines_left_out, affected_ranks: doc.payload.findings.some((f) => !f.members.length) ? null :
        new Set(doc.payload.findings.flatMap((f) => f.in_scope)).size,
      pending: c.pending, optional: c.optional, missing: c.missing.length, stopped: c.stopped.length,
      unjudged: counts(c.unjudged.map((row) => row.state)), records: c.records, unread_records: c.records_unreadable.length,
      unread_incidents: c.unread_incidents.length, gaps: c.degraded.length, blocks: counts(Object.values(c.blocks)),
      traincheck: c.external.traincheck, flight_recorder: c.external.flight_recorder,
      external_verification: incompatibleOrigin(doc) ? "incompatible" : "not_checked",
      omissions: { findings: o.findings, unsupported: o.unsupported, narrowed: o.narrowed, source_limitations: o.source_limitations, not_read: o.not_read },
    }));
  }
  if (input.summary) {
    data.observations = input.observations.length;
    data.ranks_with_observations = new Set(input.observations.filter((r) => !r.read_error).map((r) => r.rank)).size;
    data.limited_observations = input.observations.filter((r) => r.read_error).length;
    data.limitations = data.limited_observations ? { read_error: data.limited_observations } : {};
    const risk = input.risk;
    data.risk = risk.state;
    if (risk.state === "run") {
      data.risk_coverage = {
        measured: Object.keys(risk.ranks).length, unavailable: counts(Object.values(risk.unavailable)),
        unknown: risk.ranks_unknown.length, without_incident: risk.ranks_without_incident.length,
      };
    } else data.risk_unavailable = risk.reason ?? null;
    data.benchmark_trials = input.benchmarks.length;
    data.history = input.historyState;
  }
  if (doc.basis) data.basis = aggregate(doc.basis);
  return data;
}

/** @param {LocalDocument} input */
export function localPreview(input) {
  return JSON.stringify(aggregate(input), null, 2);
}

const sources = {
  rank_file: "Rank file", records_folder: "Records folder", server_store_reports: "Stored reports",
  server_store_recomputed: "Recomputed report", research: "Research", traces: "Trace windows", devices: "Device windows",
};
export const relations = {
  separate: "Separate local observation", exact: "Matches the selected local reference",
  historical: "Historical · matches the earlier local reference", incompatible: "External origin incompatible · evidence kept separate",
};
const errors = {
  invalid: "Invalid or unsupported summary. Choose a normalized JSON export.",
  large: "File exceeds 8 MiB. Export a smaller scope.",
  foreign: "This file belongs to a different run. Choose a summary for this run.",
  ambiguous: "Choose distinct, compatible reference reports for this run.",
  unreadable: "The file could not be read. Check local access and try again.",
};

/** @param {string} key */
function words(key) {
  return key.replaceAll("_", " ");
}

/** @param {LocalDocument} input @returns {LocalTable[]} */
function summaryTables(input) {
  const doc = input.summary ?? input;
  /** @type {LocalTable[]} */
  const tables = [];
  /** @param {string} title @param {string[]} columns @param {LocalTable["rows"]} rows */
  function table(title, columns, rows) {
    if (rows.length) tables.push({ title, columns, rows });
  }
  if (!isReport(doc)) {
    if (doc.source_kind === "devices") {
      tables.push(...deviceTables(doc));
      table("Device coverage", ["Rank", "DCGM", "Nsight Compute"], doc.coverage.map((r) => [r.rank, words(r.dcgm), words(r.ncu)]));
    } else {
      const research = doc.source_kind === "research";
      table("Source coverage", ["Rank", "State", research ? "Records" : "Windows", "Omitted"],
        doc.coverage.map((r) => {
          const total = "records" in r ? r.records : r.windows;
          const omitted = "omitted" in r ? r.omitted : 0;
          return [r.rank, words(r.state), total, String(BigInt(omitted) + (doc.scope.includes(r.rank) ? 0n : BigInt(total)))];
        }));
    }
    const rows = doc.payload.map((r) => {
      const reasons = issues(r).map(words);
      const source = "family" in r ? r.family : "tool" in r ? r.tool : r.kind;
      return [r.rank, r.step, words(source), reasons.join(", ") || words("outcome" in r ? r.outcome : r.state)];
    });
    table("Local observations", ["Rank", "Step", "Source", "State"], rows);
  }
  if (doc.source_kind === "traces") tables.push(...traceTables(doc));
  tables.push(...localProbeTables(input));
  if (doc.source_kind === "research") for (const { title, columns, rows } of parameterResearch(input)) {
    table(title, columns, rows.map((row) => row.map((value) => typeof value === "number" ? value : String(value ?? "—"))));
  }
  const report = doc.basis ?? doc;
  if (isReport(report)) {
    const c = report.coverage;
    table("Process memory peaks in scope", ["Rank", "Attempt", "Step", "Peak allocated (GiB)"],
      memoryPeers(report).map((row) => [row.rank, row.attempt ?? "—", row.step ?? "—", row.peak ?? words(row.reason ?? "Unavailable")]));
    table("Source findings", ["Index", "Finding", "Representative rank", "Attempt", "Step", "Basis", "Original members", "In scope"], report.payload.findings.map((f) =>
      [f.index, words(f.kind), f.rank ?? "Unassigned", f.attempt ?? "—", f.step ?? "Undated", words(f.basis),
        f.members.join(", ") || "—", f.in_scope.join(", ") || "—"]));
    table("Evidence gaps", ["Rank", "Reason"], [
      ...c.unjudged.map((r) => [r.rank, words(r.state)]), ...c.stopped.map((n) => [n, "Capture stopped"]),
      ...c.records_unreadable.map((n) => [n, "Records unreadable"]),
      ...c.degraded.map((name) => ["Report", words(name)]),
    ]);
    table("Original rank reports", ["Rank", "State"], c.stored_states.map((row) => [row.rank, words(row.state)]));
    table("Source blocks", ["Source", "Reported state"], Object.entries(c.blocks).map(([name, value]) =>
      [words(name), words(name === "flight_recorder" || name === "traincheck" ? c.external[name] : value)]));
  }
  table("Training windows", ["Rank", "Attempt", "First step", "Last step", "Scope"], doc.identity.ranks.map((r) =>
    [r.rank, r.attempt, r.first_step, r.last_step, doc.scope.includes(r.rank) ? "Included" : "Omitted"]));
  return tables;
}

/** @param {LocalState} state @param {RunRoute} route @returns {LocalPanel} */
export function localPanel(state, route) {
  const { subject, reference, earlier, busy, error, match } = state;
  const status = busy ? "Reading local file…" : error ? errors[error] : subject ? relations[match] :
    reference ? "Reference ready. Choose a summary to inspect." : "Choose a normalized JSON summary up to 8 MiB.";
  /** @type {LocalChoice[]} */
  const choices = [["subject", "Choose summary", subject], ["reference", "Choose reference", reference]];
  if (reference) choices.push(["earlier", "Choose earlier report", earlier]);
  /** @type {LocalPanel} */
  const result = {
    status, caution: Boolean(error) || match === "incompatible", fragment: shareView(route),
    roles: choices.map(([role, label, file]) => ({
      role, label, remove: file || busy === role ? (busy === role ? "Cancel" : "Remove") : null,
      info: file ? "Rev " + (file.summary ?? file).identity.revision.slice(0, 8) : null,
    })),
  };
  if (!subject) return result;
  /** @type {LocalReport | ObservationDocument} */
  const doc = subject.summary ?? subject;
  const base = doc.basis ?? doc;
  const report = isReport(base);
  const aggregateData = aggregate(subject);
  const heading = subject.summary ? "Operations" : sources[doc.source_kind];
  const ranks = doc.identity.ranks.length;
  const facts = [
    heading + " · v" + doc.schema_version, doc.generated_at_utc,
    ranks === 1 ? "Rank " + doc.scope[0] : doc.scope.length + " of " + ranks + " training ranks in scope",
  ];
  if (!isReport(doc)) {
    facts.push(quantity(doc.payload.length, "observation") + " · " + aggregateData.limited_observations + " limited · " + aggregateData.omissions + " omitted");
  }
  if (doc.source_kind === "traces") facts.push("Supplied windows · — means unavailable. Work adds durations. Elapsed counts overlaps once. Overlap uses communication time. Host waits alone cannot establish device activity or a hang.");
  if (report) {
    const c = base.coverage;
    facts.push(quantity(base.payload.findings.length, "finding") + " · " + base.omissions.findings + " omitted",
      c.pending + " pending · " + quantity(c.unread_incidents.length, "unread incident reason"));
    if (c.lines_left_out) facts.push(quantity(c.lines_left_out, "line") + " left out");
    if (base.omissions.source_limitations) facts.push(quantity(base.omissions.source_limitations, "source limitation") + " · " + base.omissions.not_read + " unread");
    if (c.world_size === null) facts.push("World size unknown");
    else facts.push(quantity(c.world_size, "rank") + " expected");
    if (Object.values(c.external).includes("carried")) facts.push("External files need independent Python verification.");
  }
  if (subject.summary && aggregateData.observations !== undefined && aggregateData.benchmark_trials !== undefined && aggregateData.history) {
    facts.push(quantity(aggregateData.observations, "service record") + " · " + quantity(aggregateData.benchmark_trials, "benchmark trial"),
      "Delivery history " + words(aggregateData.history));
    if (aggregateData.limited_observations) facts.push(quantity(aggregateData.limited_observations, "service read error"));
  }
  if (aggregateData.ranks_with_observations !== undefined) {
    facts.push(quantity(aggregateData.ranks_with_observations, "rank") + " with observations");
  }
  if (subject.risk?.state === "rank") {
    const r = subject.risk;
    facts.push(words(r.incident) + " · " + (r.hours === null ? words(r.reason) : r.hours + " h at risk · steps " + r.since_step + "–" + r.until_step));
  } else if (aggregateData.risk_coverage) {
    const coverage = aggregateData.risk_coverage;
    const unavailable = Object.entries(coverage.unavailable);
    const support = ["Compute at risk", quantity(coverage.measured, "rank") + " measured"];
    if (unavailable.length) support.push("total unavailable (" + unavailable.map(([reason, n]) => n + " " + words(reason)).join(", ") + ")");
    if (coverage.unknown) support.push(quantity(coverage.unknown, "rank") + " unknown");
    if (coverage.without_incident) support.push(quantity(coverage.without_incident, "rank") + " without incident");
    facts.push(support.join(" · "));
  } else if (subject.risk) facts.push("Compute at risk · " + words(subject.risk.state));
  const difference = reference && !reference.summary && match !== "incompatible" ? compareReference(doc.identity, reference.identity) : null;
  const hint = difference === null ? undefined : {
    revision: "Different report revisions.",
    windows: "Rank, launch, attempt or step ranges differ.",
    history: "Same report revision and step range. The reference has different training history.",
  }[difference];
  return { ...result, difference, hint, relation: relations[match], facts, tables: summaryTables(subject), preview: JSON.stringify(aggregateData, null, 2) };
}

/** @param {LocalIdentity} a @param {LocalIdentity} b @returns {"revision" | "windows" | "history" | null} */
function compareReference(a, b) {
  if (a.revision !== b.revision) return "revision";
  if (a.ranks.length !== b.ranks.length || a.ranks.some((row, i) => ["rank", "launch", "attempt", "first_step", "last_step"]
    .some((key) => field(row, key) !== field(b.ranks[i], key)))) return "windows";
  return same(a, b) ? null : "history";
}

/** @param {number} n @param {string} noun */
function quantity(n, noun) {
  return n + " " + noun + (n === 1 ? "" : "s");
}
