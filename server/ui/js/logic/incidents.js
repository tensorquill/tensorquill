import { formatStep, joinWords, plural, stepText } from "./words.js";
import { classOf, kindWords } from "./kinds.js";
import { currentWeighting } from "./reports.js";
import { stateWords } from "./ranks.js";

function numbers(values) {
  return Array.isArray(values) ? values.filter((value) => typeof value === "number" && Number.isFinite(value)) : [];
}

export function incidentSpan(incident) {
  const first = typeof incident.step === "number" ? incident.step : 0;
  let last = first;
  for (const key of ["last_step", "confirmed_step", "through_step", "end_step"]) {
    if (typeof incident[key] === "number" && Number.isFinite(incident[key])) last = Math.max(last, incident[key]);
  }
  for (const key of ["spike_steps", "steps", "affected_step_list"]) {
    const listed = numbers(incident[key]);
    if (listed.length) last = Math.max(last, ...listed);
  }
  return { first, last };
}

function firstName(value) {
  if (typeof value === "string" && value) return value;
  if (value && typeof value === "object" && !Array.isArray(value)) {
    for (const key of ["name", "module", "router", "parameter", "block"]) {
      if (typeof value[key] === "string" && value[key]) return value[key];
    }
  }
  return null;
}

export function locate(incident) {
  for (const key of ["router", "module", "parameter"]) {
    if (typeof incident[key] === "string" && incident[key]) return { name: incident[key], more: 0 };
  }
  for (const key of ["modules", "parameters", "experts", "routers", "layers", "gradients", "blocks"]) {
    const value = incident[key];
    if (Array.isArray(value) && value.length) {
      const names = [...new Set(value.map(firstName).filter(Boolean))];
      if (names.length) return { name: names[0], more: names.length - 1 };
    } else if (value && typeof value === "object" && !Array.isArray(value)) {
      const names = Object.keys(value);
      if (names.length) return { name: names[0], more: names.length - 1 };
    }
  }
  return null;
}

export function locationText(where) {
  if (!where) return "";
  return where.more > 0 ? where.name + " and " + plural(where.more, "more", "more") : where.name;
}

export const SENTENCE_CAP = 1000;

export function capSentence(text) {
  const chars = Array.from(text);
  return chars.length > SENTENCE_CAP ? chars.slice(0, SENTENCE_CAP - 1).join("").trimEnd() + "…" : text;
}

export function incidentSentence(incident) {
  if (typeof incident.sentence === "string" && incident.sentence.trim()) return capSentence(incident.sentence.trim());
  if (incident.kind === "loss_weighting_mismatch") {
    return capSentence(incident.objective + " at step " + formatStep(incident.step) + " used " + incident.observed +
      ", expected " + incident.expected + " with tolerance " + incident.tolerance + " for " + incident.name);
  }
  if (incident.kind === "non_finite" && incident.training_loss) {
    const loss = incident.training_loss;
    return capSentence("Non-finite training loss " + loss.name + " = " + loss.value + " at step " + formatStep(incident.step) +
      (incident.step_skipped ? " (update skipped)" : ""));
  }
  if (LIVENESS_KINDS.includes(incident.kind)) {
    const stops = stoppedRanks(incident);
    if (stops) return kindWords(incident.kind) + " at step " + formatStep(incident.step) + ": " + stops + ".";
  }
  const span = incidentSpan(incident);
  const where = locate(incident);
  const ranks = typeof incident.rank === "number" ? "" : rankText(incident);
  return kindWords(incident.kind) + " at " + stepText(span.first, span.last) + (where ? " in " + locationText(where) : "") +
    (ranks ? " on " + ranks : "") + ".";
}

export const LIVENESS_KINDS = ["job_stalled", "rank_silent"];

export function stoppedRanks(incident) {
  const ranks = Array.isArray(incident.ranks) ? incident.ranks.filter((rank) => rank && typeof rank === "object" && typeof rank.rank === "number") : [];
  if (!ranks.length) return "";
  const named = ranks.slice(0, 3).map((rank) => "rank " + rank.rank +
    (typeof rank.last_step === "number" ? " stopped at step " + formatStep(rank.last_step) : " has stored no step") +
    (rank.state ? " (" + stateWords(rank.state) + ")" : ""));
  if (ranks.length > 3) named.push(plural(ranks.length - 3, "more", "more"));
  return joinWords(named);
}

function rankOf(incident) {
  return typeof incident.rank === "number" ? incident.rank : Number.MAX_SAFE_INTEGER;
}

const CLASS_RANK = { invariant: 0, anomaly: 1, observation: 2, unknown: 3 };

export function mergeIncidents(rankIncidents, status, reports) {
  const all = [];
  for (const incident of rankIncidents || []) if (incident && typeof incident === "object") all.push(incident);
  const more = (list, kind) => {
    if (!Array.isArray(list)) return;
    for (const entry of list) {
      if (!entry || typeof entry !== "object" || typeof entry.step !== "number") continue;
      all.push(entry.kind ? entry : Object.assign({ kind }, entry));
    }
  };
  if (status && typeof status === "object") {
    more(status.incidents, "incident");
    const replica = status.replica;
    if (replica && typeof replica === "object") {
      more(currentWeighting(status, reports)?.incidents, "loss_weighting_mismatch");
      more(replica.replica_drift, "replica_drift");
      if (replica.probe && typeof replica.probe === "object") more(replica.probe.incidents, "replica_activation_mismatch");
    }
  }
  return all
    .map((incident, at) => ({ incident, at }))
    .sort((a, b) =>
      a.incident.step - b.incident.step ||
      CLASS_RANK[classOf(a.incident)] - CLASS_RANK[classOf(b.incident)] ||
      rankOf(a.incident) - rankOf(b.incident) ||
      a.at - b.at)
    .map((entry) => entry.incident);
}

function rankNumbers(list) {
  if (!Array.isArray(list)) return [];
  return list.map((item) => (item && typeof item === "object" ? item.rank : item)).filter((value) => typeof value === "number" && Number.isFinite(value));
}

function addressKey(incident) {
  const where = typeof incident.rank === "number" ? "rank" + incident.rank : "run";
  if (LIVENESS_KINDS.includes(incident.kind)) {
    return [where, incident.kind, String(incident.assessment || "")].join(":");
  }
  const names = new Set();
  for (const key of ["router", "module", "parameter"]) if (typeof incident[key] === "string") names.add(incident[key]);
  for (const key of ["parameters", "modules", "routers", "layers", "gradients", "blocks"]) {
    const value = incident[key];
    if (Array.isArray(value)) {
      for (const item of value) {
        const name = firstName(item);
        if (name) names.add(item && typeof item.stat === "string" ? name + "#" + item.stat : name);
      }
    } else if (value && typeof value === "object") Object.keys(value).forEach((name) => names.add(name));
  }
  if (Array.isArray(incident.experts)) {
    for (const expert of incident.experts) {
      if (expert && typeof expert === "object") names.add(String(expert.router || expert.layer || "") + "#" + String(expert.expert));
    }
  }
  for (const key of ["layer", "reason", "epoch"]) {
    if (typeof incident[key] === "number" || typeof incident[key] === "string") names.add(key + "=" + incident[key]);
  }
  const sorted = [...names].sort();
  const shown = sorted.length > 32 ? sorted.slice(0, 32).concat(["+" + (sorted.length - 32)]) : sorted;
  return [where, incident.kind, String(incident.step), ...shown].join(":");
}

function ownParts(incident) {
  const parts = [];
  for (const key of ["collective", "launch", "source"]) {
    if (typeof incident[key] === "number" || typeof incident[key] === "string") parts.push(key + "=" + incident[key]);
  }
  const group = incident.group;
  if (Array.isArray(group)) parts.push("group=" + rankNumbers(group).join(","));
  else if (group && typeof group === "object") parts.push("group=" + [group.id, group.desc, group.size].map((part) => (part === undefined || part === null ? "" : String(part))).join("/"));
  if (Array.isArray(incident.violations)) {
    const names = [...new Set(incident.violations.filter((item) => item && typeof item === "object").map((item) => String(item.display_name)))].sort();
    parts.push("violations=" + names.join(","));
  }
  return parts.sort();
}

const BATCH_KINDS = ["non_finite", "grad_spike", "activation_spike", "update_spike"];
const IDS_SHOWN = 8;

function sampleText(reference) {
  for (const key of ["indices", "ids"]) {
    const values = reference[key];
    if (!Array.isArray(values) || !values.length) continue;
    const total = Math.max(Number.isSafeInteger(reference[key + "_truncated"]) ? reference[key + "_truncated"] : 0, values.length);
    return values.slice(0, IDS_SHOWN).map((value) => JSON.stringify(value)).join(", ") +
      (total > IDS_SHOWN ? " and " + (total - IDS_SHOWN) + " more" : "");
  }
  return ["batch_index", "shard", "offset"].filter((key) => key in reference)
    .map((key) => key + " " + JSON.stringify(reference[key])).join(", ");
}

// The batch the incident's update drew, in the summary's words: a sentence and each microbatch's samples. Null for a
// kind that names no batch. It never says the batch caused the event.
export function batchFacts(incident) {
  if (!BATCH_KINDS.includes(incident.kind)) return null;
  const held = incident.batch;
  const block = held && typeof held === "object" && !Array.isArray(held) ? held : { incomplete: ["the report predates batch identity"] };
  const why = Array.isArray(block.incomplete) ? block.incomplete : [];
  const references = Array.isArray(block.references) ? block.references.filter((item) => item && typeof item === "object") : [];
  return {
    sentence: "Batch drawn for this update" +
      ("rank" in block ? " (rank " + block.rank + ", attempt " + block.attempt + ", step " + block.step + ")" : "") +
      ": " + (block.hash || "not identified") +
      (typeof block.microbatches === "number" ? ", " + block.microbatches + (block.microbatches === 1 ? " microbatch" : " microbatches") : "") +
      (why.length ? ". Incomplete: " + why.join("; ") : "") + ".",
    samples: references.map((reference) => ({ microbatch: reference.mb, text: sampleText(reference) })),
  };
}

export function incidentKey(incident) {
  const own = LIVENESS_KINDS.includes(incident.kind) ? [] : ownParts(incident);
  return own.length ? addressKey(incident) + "~" + own.join(":") : addressKey(incident);
}

export function incidentKeys(incidents) {
  return incidents.map(incidentKey);
}

export function findIncident(incidents, key) {
  const exact = incidents.findIndex((incident) => incidentKey(incident) === key);
  if (exact >= 0 || /~\d+$/.test(key)) return exact;
  const named = [];
  incidents.forEach((incident, at) => {
    if (addressKey(incident) === key) named.push(at);
  });
  return named.length === 1 ? named[0] : -1;
}

export function rankText(incident) {
  if (typeof incident.rank === "number") return "rank " + incident.rank;
  const ranks = rankNumbers(incident.group).length ? rankNumbers(incident.group) : rankNumbers(incident.ranks);
  if (ranks.length) return (ranks.length === 1 ? "rank " : "ranks ") + ranks.join(", ");
  return "";
}
