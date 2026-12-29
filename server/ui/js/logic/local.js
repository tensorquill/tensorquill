import { validateTraces } from "./local-traces.js";
import { validateResearch } from "./local-research.js";
import { validateOperations } from "./local-operations.js";
import { validateDevices } from "./local-devices.js";
import { validateReport } from "./local-report.js";
import { localJSON, reference, same } from "./local-json.js";
import { AREAS, publicIncident, routeHash, runLocator } from "./routes.js";

function freeze(value) {
  if (value && typeof value === "object") {
    if (value instanceof Number) return value.valueOf();
    for (const key of Object.keys(value)) value[key] = freeze(value[key]);
    Object.freeze(value);
  }
  return value;
}

export async function inspectLocal(bytes, run) {
  let doc;
  try {
    doc = localJSON(bytes);
    if (doc.source_kind === "devices") validateDevices(doc);
    else if (doc.source_kind === "traces") validateTraces(doc);
    else if (doc.source_kind === "research") validateResearch(doc);
    else if (doc.summary !== undefined) await validateOperations(doc);
    else validateReport(doc);
  } catch {
    throw new Error("invalid");
  }
  if (!runLocator(run) || await reference(run) !== (doc.summary ?? doc).identity.run) throw new Error("foreign");
  return freeze(doc);
}

function incompatibleOrigin(doc) {
  const report = doc?.summary ?? doc?.basis ?? doc;
  return Object.values(report?.coverage.origins ?? {}).some(({ identity }) => {
    const peers = new Map(identity.ranks.map((r) => [r.rank, r]));
    return identity.run !== report.identity.run || identity.revision !== report.identity.revision ||
      report.identity.ranks.some((row) => Object.keys(row).some((key) => row[key] !== peers.get(row.rank)?.[key]));
  });
}

// A match describes two explicitly supplied offline identities only.
export function localMatch(subject, reference, earlier) {
  subject = subject?.summary ?? subject;
  const current = reference?.identity;
  const past = earlier?.identity;
  if (past && (!current || current.run !== past.run || same(current, past) ||
      current.ranks.length + past.ranks.length > 10000)) throw new Error("ambiguous");
  if ([reference, earlier].some((doc) => doc && (doc.summary || doc.basis || !doc.payload.findings || incompatibleOrigin(doc)))) {
    throw new Error("ambiguous");
  }
  if (incompatibleOrigin(subject)) return "incompatible";
  if (!subject || !current) return "separate";
  if (subject.identity.run !== current.run) throw new Error("foreign");
  return same(subject.identity, current) ? "exact" : past && same(subject.identity, past) ? "historical" : "separate";
}

export function shareView(route) {
  if (!runLocator(route.run) || route.run.includes(".") || route.local || route.legacy) return null;
  if (route.view === "incident") {
    const key = route.key;
    if (typeof key !== "string" || !publicIncident(key)) return null;
    const match = /^(?:rank(\d+)|run):[a-z_]+:(\d+)(?:~attempt=(\d+))?$/.exec(key);
    if (!match || Number(match[1]) > 2147483647 || match.slice(1).some((v) =>
      v !== undefined && (!Number.isSafeInteger(Number(v)) || String(Number(v)) !== v))) return null;
  } else if (typeof route.view !== "string" || !Object.hasOwn(AREAS, route.view)) return null;
  return routeHash(route);
}

function counts(items) {
  const totals = {};
  for (const item of items) totals[item] = (totals[item] ?? 0) + 1;
  return totals;
}

// Never serialize a document, a location or rendered text for the clipboard.
function issues(row) {
  if (row.family) return ["complete", "diverged", "no_divergence"].includes(row.outcome) ? [] : [row.data?.reason ?? row.outcome];
  if (row.tool) return [...new Set(Object.values(row.result).map((r) => r.reason).filter(Boolean))];
  return row.result.gaps;
}

function aggregate(input) {
  const doc = input.summary ?? input;
  const c = doc.coverage;
  const data = {
    provenance: doc.provenance, source: input.summary ? "operations" : doc.source_kind,
    schema_version: doc.schema_version, source_version: doc.source_version,
    ranks_in_scope: doc.scope.length, training_ranks: doc.identity.ranks.length,
  };
  if (Array.isArray(c)) {
    data.observations = doc.payload.length;
    data.ranks_with_observations = new Set(doc.payload.map((r) => r.rank)).size;
    const limitations = doc.payload.map(issues);
    data.limited_observations = limitations.filter((reasons) => reasons.length).length;
    data.limitations = counts(limitations.flat());
    if (doc.source_kind === "devices") {
      data.coverage = { dcgm: counts(c.map((r) => r.dcgm)), ncu: counts(c.map((r) => r.ncu)) };
      data.omissions = doc.omissions.length;
    } else {
      data.coverage = counts(c.map((r) => r.state));
      if (doc.source_kind === "research") {
        data.results = counts(doc.payload.map((r) => r.outcome));
        data.omissions = c.reduce((sum, r) => sum + BigInt(r.omitted) + (doc.scope.includes(r.rank) ? 0n : BigInt(r.records)), 0n).toString();
      } else data.omissions = doc.omissions.windows;
    }
  } else {
    const o = doc.omissions;
    Object.assign(data, {
      world_size: c.world_size, findings: doc.payload.findings.length, total_findings: doc.payload.total,
      lines_left_out: c.lines_left_out, affected_ranks: doc.payload.findings.some((f) => !f.members.length) ? null :
        new Set(doc.payload.findings.flatMap((f) => f.in_scope)).size,
      pending: c.pending, optional: c.optional, missing: c.missing.length, stopped: c.stopped.length,
      unjudged: counts(c.unjudged.map((row) => row.state)), records: c.records, unread_records: c.records_unreadable.length,
      unread_incidents: c.unread_incidents.length, gaps: c.degraded.length, blocks: counts(Object.values(c.blocks)),
      traincheck: c.external.traincheck, flight_recorder: c.external.flight_recorder,
      external_verification: incompatibleOrigin(doc) ? "incompatible" : "not_checked",
      omissions: { findings: o.findings, unsupported: o.unsupported, narrowed: o.narrowed, source_limitations: o.source_limitations, not_read: o.not_read },
    });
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

export function localPreview(input) {
  return JSON.stringify(aggregate(input), null, 2);
}

const sources = {
  rank_file: "Rank file", records_folder: "Records folder", server_store_reports: "Stored reports",
  server_store_recomputed: "Recomputed report", research: "Research", traces: "Trace windows", devices: "Device windows",
};
const relations = {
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

function words(key) {
  return key.replaceAll("_", " ");
}

function summaryTables(input) {
  const doc = input.summary ?? input;
  const tables = [];
  function table(title, columns, rows) {
    if (rows.length) tables.push({ title, columns, rows });
  }
  if (Array.isArray(doc.coverage)) {
    if (doc.source_kind === "devices") {
      table("Device coverage", ["Rank", "DCGM", "Nsight Compute"], doc.coverage.map((r) => [r.rank, words(r.dcgm), words(r.ncu)]));
    } else {
      const research = doc.source_kind === "research";
      table("Source coverage", ["Rank", "State", research ? "Records" : "Windows", "Omitted"],
        doc.coverage.map((r) => [r.rank, words(r.state), r.records ?? r.windows,
          String(BigInt(r.omitted ?? 0) + (doc.scope.includes(r.rank) ? 0n : BigInt(r.records ?? r.windows)))]));
    }
    const rows = doc.payload.map((r) => {
      const reasons = issues(r).map(words);
      return [r.rank, r.step, words(r.family ?? r.tool ?? r.kind), reasons.join(", ") || words(r.outcome ?? r.status ?? r.state)];
    });
    table("Local observations", ["Rank", "Step", "Source", "State"], rows);
  }
  const report = doc.basis ?? doc;
  const c = report.coverage;
  if (!Array.isArray(c)) {
    table("Source findings", ["Index", "Finding", "Representative rank", "Attempt", "Step", "Basis", "Original members", "In scope"], report.payload.findings.map((f) =>
      [f.index, words(f.kind), f.rank ?? "Unassigned", f.attempt ?? "—", f.step ?? "Undated", words(f.basis),
        f.members.join(", ") || "—", f.in_scope.join(", ") || "—"]));
    table("Evidence gaps", ["Rank", "Reason"], [
      ...c.unjudged.map((r) => [r.rank, words(r.state)]), ...c.stopped.map((n) => [n, "Capture stopped"]),
      ...c.records_unreadable.map((n) => [n, "Records unreadable"]),
      ...c.degraded.map((name) => ["Report", words(name)]),
    ]);
    table("Original rank reports", ["Rank", "State"], c.stored_states.map((row) => [row.rank, words(row.state)]));
    table("Source blocks", ["Source", "Reported state"], Object.entries(c.blocks).map(([name, value]) => [words(name), words(c.external[name] ?? value)]));
  }
  table("Training windows", ["Rank", "Attempt", "First step", "Last step", "Scope"], doc.identity.ranks.map((r) =>
    [r.rank, r.attempt, r.first_step, r.last_step, doc.scope.includes(r.rank) ? "Included" : "Omitted"]));
  return tables;
}

export function localPanel(state, route) {
  const { subject, reference, earlier, busy, error, match } = state;
  const status = busy ? "Reading local file…" : error ? errors[error] : subject ? relations[match] :
    reference ? "Reference ready. Choose a summary to inspect." : "Choose a normalized JSON summary up to 8 MiB.";
  const result = {
    status, caution: Boolean(error) || match === "incompatible", fragment: shareView(route),
    roles: [
      ["subject", "Choose summary", subject],
      ["reference", "Choose reference", reference],
      ...(reference ? [["earlier", "Choose earlier report", earlier]] : []),
    ].map(([role, label, file]) => ({
      role, label, remove: file || busy === role ? (busy === role ? "Cancel" : "Remove") : null,
      info: file ? "Rev " + (file.summary ?? file).identity.revision.slice(0, 8) : null,
    })),
  };
  if (!subject) return result;
  const doc = subject.summary ?? subject;
  const base = doc.basis ?? doc;
  const report = !Array.isArray(base.coverage);
  const aggregateData = aggregate(subject);
  const heading = subject.summary ? "Operations" : sources[doc.source_kind];
  const ranks = doc.identity.ranks.length;
  const facts = [
    heading + " · v" + doc.schema_version, doc.generated_at_utc,
    ranks === 1 ? "Rank " + doc.scope[0] : doc.scope.length + " of " + ranks + " training ranks in scope",
  ];
  if (Array.isArray(doc.coverage)) {
    facts.push(quantity(doc.payload.length, "observation") + " · " + aggregateData.limited_observations + " limited · " + aggregateData.omissions + " omitted");
  }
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
  if (subject.summary) {
    facts.push(quantity(aggregateData.observations, "service record") + " · " + quantity(aggregateData.benchmark_trials, "benchmark trial"),
      "Delivery history " + words(aggregateData.history));
    if (aggregateData.limited_observations) facts.push(quantity(aggregateData.limited_observations, "service read error"));
  }
  if (aggregateData.observations !== undefined) {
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
  const difference = reference && match !== "incompatible" ? compareReference(doc.identity, reference.identity) : null;
  const hint = {
    revision: "Different report revisions.",
    windows: "Rank, launch, attempt or step ranges differ.",
    history: "Same report revision and step range. The reference has different training history.",
  }[difference];
  return { ...result, difference, hint, relation: relations[match], facts, tables: summaryTables(subject), preview: JSON.stringify(aggregateData, null, 2) };
}

function compareReference(a, b) {
  if (a.revision !== b.revision) return "revision";
  if (a.ranks.length !== b.ranks.length || a.ranks.some((row, i) => ["rank", "launch", "attempt", "first_step", "last_step"]
    .some((key) => row[key] !== b.ranks[i][key]))) return "windows";
  return same(a, b) ? null : "history";
}

function quantity(n, noun) {
  return n + " " + noun + (n === 1 ? "" : "s");
}
