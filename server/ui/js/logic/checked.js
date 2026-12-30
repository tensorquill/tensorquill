/** @import { RunStatus } from "../../../types/api.js" */
/** @import { RunData, Stale, WorkspaceData } from "../../../types/app.js" */
/** @import { BatchPlan, CheckParts, Fired, FirstThresholds, Incident, IncidentClass, JoinedRank, KindCheck, LossWeighting, NotChecked, Report, Thresholds } from "../../../types/evidence.js" */

/** @typedef {{value: unknown, reasons: Set<string>, expandable: boolean}} RankCheck */
/** @typedef {{kind: string, values: Map<number, RankCheck>}} KindValues */
/** @typedef {string | {kind: string}} ByName */
/** @typedef {{heading: string, reason: string, detail?: string, owners?: [number, number][], kinds: {kind: string, ranks: number[] | null}[]}} CheckGroup */

import { capital, formatStep, plural, privateField, privateReportLabel, reportName, rankList, utcText } from "./words.js";
import { evidencePreview, visibleText } from "./guidance.js";
import { lastKnown } from "./freshness.js";
import { isLive, neverConnected } from "./ranks.js";
import { CLASSES, classOf, PACKED_KINDS, PLAN_KIND } from "./kinds.js";
import {
  currentPlan, currentWeighting, earlierOf, hasCurrentReport, judgedThrough, omittedWords, markThresholds, OTHER_THRESHOLDS, summaryRanks, thresholdIssue, READS_PENDING, reportMatches, unreportedRanks,
  upToDate, withEarlier,
} from "./reports.js";

/** @param {Fired[]} fired */
export function checkedShapes(fired) {
  return { fired: CLASSES.find((cls) => fired.some((entry) => entry.cls === cls)) || "unknown", clear: "clear", off: "not_checked" };
}

/**
 * @param {Pick<RunData, "first" | "last" | "ranks" | "reading" | "pending"> & {omitted?: number, count: number, stale?: boolean}} options
 */
export function clearStanding(options) {
  const ranks = options.ranks || [];
  const first = typeof options.first === "number" ? options.first : 0;
  const last = typeof options.last === "number" ? options.last : first;
  const omitted = typeof options.omitted === "number" && options.omitted > 0 ? options.omitted : 0;
  const reading = options.reading || null;
  const reported = ranks.filter(hasCurrentReport).length;
  const unreported = unreportedRanks(ranks);
  const judged = judgedThrough(ranks, last, first);
  const failed = reading && Array.isArray(reading.failed) ? reading.failed : [];
  const count = typeof options.count === "number" ? options.count : 0;
  const issue = thresholdIssue(ranks);
  if (issue) {
    return { whole: false, fill: "fill-none", mark: "unknown", legend: count + " not judged whole: " + issue, heading: "Not judged whole: " + issue };
  }
  let qualifier = "";
  if (!reported) qualifier = ", but no rank has a current report";
  else if (unreported.length) {
    qualifier = " on " + formatStep(reported) + " of " + plural(ranks.length, "rank's report", "ranks' reports") + "; " + rankList(unreported) + " " +
      (unreported.length === 1 ? "has" : "have") + " no current report";
  } else if (omitted) qualifier = " on the " + plural(ranks.length, "rank", "ranks") + " read; " + omittedWords(omitted);
  else if (reading && reading.total > 0 && (reading.pending > 0 || failed.length || earlierOf(reading).length)) {
    qualifier = withEarlier(" on " + formatStep(reading.read) + " of " + plural(reading.total, "rank's report", "ranks' reports") +
      (reading.pending > 0 || !failed.length ? " read so far" : " read; " + (failed.length === 1 ? "the report of " : "the reports of ") + rankList(failed) + " could not be read"), reading);
  } else if (judged === null) qualifier = " over no known step";
  else if (judged < last) qualifier = " through step " + formatStep(judged) + "; steps " + formatStep(judged + 1) + " to " + formatStep(last) + " not judged yet";
  const whole = qualifier === "" && !options.stale && !options.pending;
  return {
    whole,
    fill: whole ? "fill-clear" : "fill-none",
    mark: whole ? "clear" : "unknown",
    legend: count + " checked and clear" + qualifier,
    heading: "Checked and clear" + qualifier,
  };
}

/** @type {Record<string, string>} */
const VALUE_WORDS = {
  partial: "not judged whole",
  not_configured: "not configured",
  unavailable: "unavailable",
  insufficient: "not enough records yet",
};

// The SDK's complete input requirement is public only for its owning rule.
// Keep separate reasons separate until private report text has been screened.
const firstTokenNeed = "needs declared packed first-token targets";

/** @param {string} kind @param {string} text */
export function publicNeed(kind, text) {
  return kind === "packed_first_token_supervised" && text === firstTokenNeed;
}

/** @param {string} kind @param {Iterable<string>} reasons */
export function summaryReason(kind, reasons) {
  const shown = new Set();
  let declared = false;
  for (const reason of reasons) {
    if (publicNeed(kind, reason)) declared = true;
    else shown.add(evidencePreview(reason, Infinity));
  }
  return [...(declared ? [firstTokenNeed] : []), ...shown].join("; ");
}

/** @param {string} text @param {number} [limit] */
export function boundedReason(text, limit = 160) {
  const chars = Array.from(text);
  return chars.length > limit ? chars.slice(0, limit - 1).join("") + "…" : text;
}

/** @param {RankCheck} entry */
function checkReasons({value, reasons}) {
  if (reasons.size) return [...reasons];
  if (typeof value !== "string") return ["not checked"];
  if (Object.hasOwn(VALUE_WORDS, value)) return [VALUE_WORDS[value]];
  if (!KNOWN_VALUES.includes(value) && !safeDiagnostic(value)) return ["Private detail withheld."];
  return [value.replace(/_/g, " ")];
}

/** @param {NotChecked} entry */
function reasonOf(entry) {
  if (!entry || typeof entry !== "object") return "";
  for (const key of /** @type {const} */ (["reason", "why", "detail"])) if (typeof entry[key] === "string" && entry[key]) return entry[key];
  if (typeof entry.needs === "string" && entry.needs) return "needs " + entry.needs;
  return "";
}

/** @type {[keyof Pick<KindCheck, "modules_not_judged" | "parameters_not_judged" | "routers_not_judged" | "reasons_not_judged">, string, string | null][]} */
const PARTIAL_KEYS = [
  ["modules_not_judged", "layers", "modules"],
  ["parameters_not_judged", "gradients", "parameters"],
  ["routers_not_judged", "starve_traffic", "routers"],
  ["reasons_not_judged", "data_hash", null],
];

/** @type {Record<string, Record<string, string>>} */
const PARTIAL_SOURCE_OF_KIND = {
  moe_imbalance: { routers_not_judged: "imbalance_traffic" },
  attention_collapse: { modules_not_judged: "attention_not_read" },
  attention_uniform: { modules_not_judged: "attention_not_read" },
  attention_logit_growth: { modules_not_judged: "attention_not_read" },
};

const NOT_READ_AT_SOME_PROBE = { modules_not_judged: "not read at one probe or more" };

/** @type {Record<string, Record<string, string>>} */
const PARTIAL_WORDS_OF_KIND = {
  attention_collapse: NOT_READ_AT_SOME_PROBE,
  attention_uniform: NOT_READ_AT_SOME_PROBE,
  attention_logit_growth: NOT_READ_AT_SOME_PROBE,
};

/** @param {KindCheck} check @param {NotChecked[] | undefined} notChecked @param {string} kind */
export function partialReason(check, notChecked, kind) {
  return partialGap(check, notChecked, kind)?.text ?? "";
}

/** @param {KindCheck} check @param {NotChecked[] | undefined} notChecked @param {string} kind */
function partialGap(check, notChecked, kind) {
  if (!check || typeof check !== "object") return;
  for (const [key, shared, noun] of PARTIAL_KEYS) {
    const names = Array.isArray(check[key]) ? check[key].filter((name) => typeof name === "string" && name) : [];
    if (!names.length) continue;
    const own = Object.prototype.hasOwnProperty.call(PARTIAL_SOURCE_OF_KIND, kind) ? PARTIAL_SOURCE_OF_KIND[kind] : null;
    const from = own && own[key] ? own[key] : shared;
    const entry = (Array.isArray(notChecked) ? notChecked : []).find((item) => item && item.check === from && reasonOf(item));
    const said = Object.prototype.hasOwnProperty.call(PARTIAL_WORDS_OF_KIND, kind) ? PARTIAL_WORDS_OF_KIND[kind][key] : null;
    const what = noun ? noun + " " + names.join(", ") + " " + (said || "not judged") : names.join(", ") + " not looked for";
    return { text: "not judged whole (" + what + ")" + (entry ? ": " + reasonOf(entry) : ""), entry };
  }
}

/** @param {Report} report @param {NotChecked} gap */
function readerScope(report, gap) {
  return gap?.step != null && Number.isSafeInteger(gap.step) && gap.step >= 0 &&
    report.last_step != null && Number.isSafeInteger(report.last_step) && gap.step <= report.last_step &&
    Number.isSafeInteger(report.rank) && report.rank >= 0 && Number.isSafeInteger(report.attempt) &&
    (gap.rank === undefined || gap.rank === report.rank);
}

/** @param {unknown} names @returns {names is string[]} */
function readerNames(names) {
  return Array.isArray(names) && names.length > 0 && names.every(reportName) && new Set(names).size === names.length;
}

/** @param {string[]} subjects @param {unknown} missing */
function sameSubjects(subjects, missing) {
  return readerNames(missing) && subjects.length === missing.length && subjects.every(name => missing.includes(name));
}

// A refusal can include text returned by a plug-in. Accept only complete producer
// diagnostics, including every named subject, before showing even a short preview.
/** @param {string} name @param {string} text */
function countRemedy(name, text) {
  const prefix = 'router ' + name + ' is not counted: routers="auto" reads the chosen experts ';
  if (!text.startsWith(prefix)) return false;
  const count = /^(?:at output\[\d+\]|as the first integer tensor of its output), and found a (?:float16|bfloat16|float32|float64) tensor, not integer expert indices\. /.exec(text.slice(prefix.length));
  if (!count) return false;
  const reader = /^routers="auto" chose this router for ([\w.<>]+) \(([\w-]+)\)\. To count it, pass routers=/.exec(text.slice(prefix.length + count[0].length));
  if (!reader || !reportName(reader[1].replaceAll("<locals>", "local")) || !reportName(reader[2])) return false;
  const action = text.slice(prefix.length + count[0].length + reader[0].length);
  const example = /^\{'([\w.-]+)': tensorquill\.Router\(\d+, \d+, indices=\.\.\.\)\}/.exec(action);
  return !!example && example[1] === name &&
    action.slice(example[0].length) === " by hand with a function that returns the chosen expert indices from its output";
}

/** @param {string} name @param {string} text */
function entropyRemedy(name, text) {
  const prefix = "router " + name + " ";
  if (!text.startsWith(prefix)) return false;
  const rest = text.slice(prefix.length);
  if (rest.startsWith("was asked for and ")) {
    return ["never called in a training step recorded", "called on no token on any step recorded",
      "called, but its forwards were held as possible evaluations (eval mode or no gradients) and none was counted, on every step recorded"]
      .some(why => rest === "was asked for and " + why + ", so its token entropy was not read");
  }
  const match = /^is not read: router reader ([\w-]+): its output at step \d+ supplied usable logits for \d+ of \d+ forwards: /.exec(rest);
  if (!match || !reportName(match[1])) return false;
  const action = rest.slice(match[0].length);
  const spec = /tensorquill\.Router\((\d+), (\d+)(, scoring='sigmoid')?\)/.exec(action);
  if (!spec) return false;
  return action === "to have it read, name in its place a module whose output is the router's logits (an nn.Linear gate inside it), " +
    "with no indices=: routers={'<that module>': " + spec[0] + "}, or keep it and give it two functions of its output, " +
    "indices= returning the chosen expert ids and logits= returning its pre-" + (spec[3] ? "sigmoid" : "softmax") +
    " logits of width " + spec[1] + ": tensorquill.Router(" + spec[1] + ", " + spec[2] + ", indices=..., logits=..." + (spec[3] ?? "") + ")";
}

/** @param {string} reason @param {NotChecked} gap */
function publicReaderReason(reason, gap) {
  const subjects = gap.check === "gradients" ? gap.parameters : gap.check === "attention_not_read" ? gap.modules ?? gap.readers : gap.routers;
  if (!readerNames(subjects)) return false;
  const lines = reason.split("; ", subjects.length + 1);
  if (subjects.length !== lines.length) return false;
  return subjects.every((name, i) => {
    const line = lines[i];
    if (gap.check === "router") return countRemedy(name, line);
    if (gap.check === "token_entropy") return entropyRemedy(name, line);
    if (gap.check === "gradients") {
      const prefix = (i ? "" : "gradient not read for ") + name + ": ";
      if (!line.startsWith(prefix)) return false;
      const error = /^(?:reading its main_grad raised |gradient reader ([\w-]+): )(?:RuntimeError|ValueError|TypeError)$/.exec(line.slice(prefix.length));
      return !!error && (!error[1] || reportName(error[1]));
    }
    if (gap.check !== "attention_not_read") return false;
    if (gap.readers) return !gap.modules && /^\w+$/.test(name) && line === "the attention reader " + name + " failed: its modules() raised RuntimeError";
    if (line === name + " was not put back after the probe at step " + gap.step +
        ": its restore raised RuntimeError, so it may still hold what the attention reader switched it to") return true;
    const prefix = "the probe read no attention of " + name + ": ";
    if (!line.startsWith(prefix)) return false;
    const error = /^(?:attention reader ([\w-]+): )?switching it raised (?:RuntimeError|ValueError|TypeError)$/.exec(line.slice(prefix.length));
    return !!error && (!error[1] || reportName(error[1]));
  });
}

/** @param {string} kind @param {KindCheck} check @param {NotChecked} gap */
function supportsReader(kind, check, gap) {
  const checked = check.value === "checked";
  if (!checked && (check.value !== "unavailable" || check.check !== gap.check || check.reason !== gap.reason)) return false;
  const namesKind = Array.isArray(gap.kinds) && gap.kinds.includes(kind);
  switch (gap.check) {
    case "router": return !checked && namesKind && ["moe_imbalance", "starved_experts"].includes(kind);
    case "token_entropy":
      return namesKind && kind === "routing_entropy_collapse" && Number.isSafeInteger(gap.routers_read) &&
        (checked ? Number(gap.routers_read) > 0 : gap.routers_read === 0);
    case "gradients":
      if (!readerNames(gap.parameters) || !Array.isArray(gap.kinds) || !gap.kinds.includes("grad_spike")) return false;
      return checked ? kind === "stalled_weights" && !namesKind && sameSubjects(gap.parameters, check.parameters_not_judged)
        : kind === "grad_spike";
    case "attention_not_read":
      if (!Object.hasOwn(PARTIAL_SOURCE_OF_KIND, kind) || PARTIAL_SOURCE_OF_KIND[kind].modules_not_judged !== gap.check) return false;
      return checked ? gap.kinds === undefined && gap.coverage === "partial" && readerNames(gap.modules) &&
        sameSubjects(gap.modules, check.modules_not_judged) : namesKind;
    case "resume_state": return !checked && kind === "resume_incomplete";
    default: return false;
  }
}

const readerLabels = new Map([
  ["router", "Router"], ["token_entropy", "Router logits"], ["gradients", "Gradient"],
  ["attention_not_read", "Attention"], ["resume_state", "Checkpoint"],
]);

/** @param {Report} report @param {NotChecked} gap */
function publicCheckpoint(report, gap) {
  const prefix = "the checkpoint attempt " + report.attempt + " resumed from at step " + gap.step + ": the contents of the load's folder were not read (";
  const why = ["a remote folder, never fetched", "the folder was not there", "the folder could not be listed",
    "none of its files is one TensorQuill's folder reader knows", "unavailable"];
  return gap.rank === report.rank && why.some(text => gap.reason === prefix + text + "), so no component is compared");
}

/** @param {string} kind @param {string} text @param {Report | undefined} report @param {NotChecked | undefined} gap */
function readerContribution(kind, text, report, gap) {
  const check = report?.kind_checks?.[kind];
  const source = gap?.check && readerLabels.has(gap.check) ? gap.check : check?.check;
  const label = readerLabels.get(source ?? "");
  if (!label || !text) return { text, expandable: false };
  const scoped = report && gap && readerScope(report, gap);
  const valid = check && gap && supportsReader(kind, check, gap);
  if (report && typeof gap?.reason === "string" && valid) {
    if (source === "resume_state") {
      if (scoped && publicCheckpoint(report, gap)) return { text, expandable: true };
      if (text === "no checkpoint manifest, optimizer snapshot or loss scale recorded for this resume") return { text, expandable: false };
    } else if (publicReaderReason(gap.reason, gap)) {
      return { text, expandable: Boolean(scoped) };
    }
  }
  // A retained gap may belong to an earlier attempt. Its enclosing report
  // identifies the reader, but cannot identify the failed load's attempt.
  const failure = source === "resume_state" &&
    /checkpoint reader [\w.-]+ \((saved_names|data_key|file_component|layout|data_state)\): (ValueError|RuntimeError|TypeError|KeyError|OSError):/.exec(text);
  const category = failure ? " (" + failure[1] + ") · " + failure[2] : "";
  const step = scoped && gap && valid ? " · step " + gap.step : "";
  const partial = check?.value === "checked" ? " · not judged whole" : "";
  const recovery = valid && source === "router" && text.includes("cannot name its routers:")
    ? " Map each router module to tensorquill.Router(n_experts, top_k) with routers=." : "";
  return { text: label + " reader" + category + partial + step + " · detail withheld." + recovery, expandable: false };
}

/** @type {Record<string, string>} */
const PLAN_WAITS = {
  batch_pass_unknown: "a later microbatch, or the end of the pass, to say whether the short last group may be",
  batch_plan_incomplete_trace: "the rest of the planned attempted updates, or a verified clean end of the run",
  batch_ranks_missing: "every rank's records, since the plan is the whole job's",
};

/** @param {string} category */
const planWords = (category) => String(category).replace(/_/g, " ");

// What a rank's report leaves open of a batch plan, a line for each category: one still waiting, and one that could not be compared.
// `job` is the comparison of every rank, which settles the units of a plan for the whole job.
/** @param {Report} report @param {KindCheck} check @param {BatchPlan | null} job */
function planGaps(report, check, job) {
  const lines = [];
  const states = check.categories && typeof check.categories === "object" ? check.categories : {};
  const blocks = report.batch_plan?.categories || {};
  const open = Array.isArray(check.pending) ? check.pending.slice() : [];
  for (const [category, state] of Object.entries(states)) if (state === "pending" && !open.includes(category)) open.push(category);
  for (const category of open) {
    const code = blocks[category]?.waits_for;
    if (code !== "batch_ranks_missing" || !job) lines.push(planWaits(category, code));
  }
  if (!open.length && check.value === "checked" && check.enough_history === false) lines.push("not finished: waits for later records");
  for (const gap of Array.isArray(report.not_checked) ? report.not_checked : []) {
    if (Array.isArray(gap?.kinds) && gap.kinds.includes(PLAN_KIND)) lines.push(planGap(gap));
  }
  return lines;
}

/** @param {string} category @param {string | undefined} code */
function planWaits(category, code) {
  return planWords(category) + " not finished: waits for " + (PLAN_WAITS[code ?? ""] || "later records");
}

/** @param {NotChecked} gap */
function planGap(gap) {
  return (typeof gap.category === "string" ? planWords(gap.category) + " not compared: " : "") + (reasonOf(gap) || String(gap.check)) +
    (Number.isFinite(gap.step) ? " at step " + formatStep(gap.step) : "") +
    (Array.isArray(gap.ranks) && gap.ranks.length ? " (" + rankList(gap.ranks) + ")" : "");
}

/**
 * @param {Report[]} reports
 * @param {Incident[]} incidents
 * @param {RunStatus | null} status
 * @param {boolean} [pending]
 * @returns {CheckParts}
 */
export function checkedParts(reports, incidents, status, pending) {
  return checkFacts(reports, incidents, status, pending).parts;
}

/** @param {Report[]} reports @param {Incident[]} incidents @param {RunStatus | null} status @param {boolean} [pending] */
export function checkFacts(reports, incidents, status, pending) {
  const result = currentWeighting(status, reports);
  const weighting = result && (result.missing || reports.every(report =>
    report?.kind_checks?.loss_weighting_mismatch && Array.isArray(report.not_checked) &&
    report.not_checked.some(gap => gap?.check === "loss_weighting_participants" && gap.records === result.compared)
  )) ? result : null;
  /** @type {string[]} */
  const details = [];
  /** @param {LossWeighting | null | undefined} block @param {string} prefix */
  const describe = (block, prefix) => {
    if (!block?.last) return;
    const last = block.last;
    const facts = last.expected === undefined ? last.reason :
      last.objective + " observed " + last.observed + ", expected " + last.expected + ", tolerance " + last.tolerance;
    details.push(prefix + block.compared + " compared, " + block.missing + " missing. Step " + last.step + " " + facts);
  };
  describe(weighting, "Loss weighting, ");
  const plan = currentPlan(status, reports);
  const jobOpen = plan ? [...plan.not_checked.map(planGap), ...Object.entries(plan.categories)
    .filter(([, found]) => !found || found.state === "pending").map(([category, found]) => planWaits(category, found?.waits_for))] : [];
  const planOpen = new Set(jobOpen);
  /** @type {Set<string>} */
  const weightGaps = new Set();
  /** @type {Map<string, Set<string>>} */
  const packedGaps = new Map();
  const mismatch = "loss_weighting_mismatch";
  for (const gap of weighting?.not_checked || []) {
    weightGaps.add(reasonOf(gap) + " at step " + gap.step + (Array.isArray(gap.ranks) && gap.ranks.length ? " (" + rankList(gap.ranks) + ")" : ""));
  }
  const activationKinds = ["activation_spike", "activation_drift", "dead_activations"];
  /** @type {Map<string, IncidentClass>} */
  const firedKinds = new Map();
  for (const incident of incidents) if (!firedKinds.has(incident.kind)) firedKinds.set(incident.kind, classOf(incident));
  /** @type {Map<string, KindValues>} */
  const kinds = new Map();
  /** @type {Set<string>} */
  const covered = new Set();
  /** @type {Set<string>} */
  const lossGaps = new Set();
  /** @type {string[]} */
  const laterLosses = [];
  let outdated = false;
  const sources = reports.filter(Boolean);
  const byRank = new Map(sources.map(report => [report.rank, report]));
  /** @param {string} kind @param {number} rank @param {unknown} value @param {string} reason @param {NotChecked} [gap] @param {Report} [report] */
  const note = (kind, rank, value, reason, gap, report) => {
    const contribution = readerContribution(kind, reason, report, gap);
    reason = contribution.text;
    if (!kinds.has(kind)) kinds.set(kind, { kind, values: new Map() });
    const entry = /** @type {KindValues} */ (kinds.get(kind));
    if (PACKED_KINDS.includes(kind) && value !== "checked" && value !== "not_configured") {
      if (!packedGaps.has(kind)) packedGaps.set(kind, new Set());
      packedGaps.get(kind)?.add(reason || "Packed evidence is incomplete.");
    }
    const prior = entry.values.get(rank);
    if (!prior || value !== "checked") {
      const reasons = prior?.reasons ?? new Set();
      const expandable = (!reasons.size || prior?.expandable === true) && (!reason || contribution.expandable);
      if (reason) reasons.add(reason);
      entry.values.set(rank, { value, reasons, expandable });
    }
  };
  reports.forEach((report, at) => {
    if (!report || typeof report !== "object") return;
    const rank = typeof report.rank === "number" ? report.rank : at;
    if (!weighting || report.loss_weighting?.compared) describe(report.loss_weighting, "Rank " + rank + " loss weighting, ");
    const checks = report.kind_checks && typeof report.kind_checks === "object" ? report.kind_checks : {};
    const gaps = Array.isArray(report.not_checked) ? report.not_checked : [];
    for (const [kind, check] of Object.entries(checks)) {
      covered.add(kind);
      if (kind === mismatch && weighting && check?.check === "loss_weighting_participants") {
        note(kind, rank, weighting.check.value, reasonOf(weighting.check));
        continue;
      }
      if (kind === PLAN_KIND && check && check.value !== "not_configured") {
        const gaps = planGaps(report, check, plan);
        for (const gap of gaps) planOpen.add(gap);
        if (gaps.length) {
          for (const gap of gaps) note(kind, rank, check.value === "checked" ? "not_finished" : check.value, gap);
          continue;
        }
      }
      const value = check && typeof check.value === "string" ? check.value : check?.value;
      const part = value === "checked" ? partialGap(check, gaps, kind) : undefined;
      if (part) note(kind, rank, "partial", part.text, part.entry, report);
      else {
        const text = value === "checked" ? "" : reasonOf(check);
        const gap = text ? gaps.find(item => item?.reason === text && readerLabels.has(item.check ?? "")) : undefined;
        note(kind, rank, value, text, gap, report);
      }
    }
    if (report.training_loss && !Object.hasOwn(report.training_loss, "first_non_finite")) {
      outdated = true;
      const reason = "The report predates the training loss verdict.";
      note("non_finite", rank, "unknown", reason);
      lossGaps.add(reason);
    }
    const loss = report.training_loss?.first_non_finite;
    if (loss && !incidents.some((i) => i.training_loss && i.rank === rank)) {
      laterLosses.push("Rank " + rank + " training loss " + loss.name + " = " + loss.value +
        " at step " + formatStep(loss.step) + (loss.step_skipped ? " (update skipped)" : ""));
    }
    for (const entry of gaps) {
      if (weighting && entry?.check === "loss_weighting_participants") continue;
      if (entry?.check === "loss_weighting" || entry?.check === "loss_weighting_participants") weightGaps.add(reasonOf(entry));
      if (entry?.check === "training_loss") lossGaps.add(reasonOf(entry));
      for (const kind of Array.isArray(entry?.kinds) ? entry.kinds : []) if (kind !== PLAN_KIND) note(kind, rank, "not_checked", reasonOf(entry), entry, report);
    }
    const layerGap = gaps.find(gap => gap?.check === "layers" && gap.coverage === "partial");
    if (layerGap) for (const kind of activationKinds) {
      const state = kinds.get(kind)?.values.get(rank);
      if (state?.value === "checked") note(kind, rank, "partial", reasonOf(layerGap));
      else if (state?.value === "unavailable" || state?.value === "not_checked") {
        note(kind, rank, state.value, reasonOf(layerGap));
      }
    }
  });
  for (const kind of PACKED_KINDS) {
    if (!kinds.has(kind) && !reports.some(report => Array.isArray(report?.checked) || report?.kind_checks?.reply_terminator_masked)) continue;
    reports.forEach((report, at) => {
      if (!report?.kind_checks?.[kind]) note(kind, report?.rank ?? at, "unknown", "Packed checks are absent from a rank report.");
    });
  }
  // A report that lacks a kind which another rank's covers is of a judge from before the kind.
  /** @type {Set<number>} */
  const older = new Set();
  for (const kind of covered) if (!PACKED_KINDS.includes(kind)) reports.forEach((report, at) => {
    const rank = report?.rank ?? at;
    if (!report || kinds.get(kind)?.values.has(rank)) return;
    note(kind, rank, "unknown", kind === mismatch ? "The report predates the loss weighting check." : "The report does not cover this kind.");
    older.add(rank);
  });
  for (const kind of firedKinds.keys()) if (!kinds.has(kind)) kinds.set(kind, { kind, values: new Map() });
  /** @type {Fired[]} */
  const fired = [];
  /** @type {string[]} */
  const clear = [];
  /** @type {CheckParts["notChecked"]} */
  const notChecked = [];
  for (const facts of kinds.values()) {
    const { kind, values } = facts;
    const cls = firedKinds.get(kind);
    if (cls) {
      /** @type {Fired} */
      const entry = { kind, cls };
      if (kind === "non_finite" && lossGaps.size) entry.reason = summaryReason(kind, lossGaps);
      if (kind === "non_finite" && laterLosses.length) entry.detail = laterLosses.join("; ");
      if (kind === mismatch && weightGaps.size) entry.reason = summaryReason(kind, weightGaps);
      const packed = packedGaps.get(kind);
      if (packed) entry.reason = summaryReason(kind, packed);
      if (kind === PLAN_KIND && planOpen.size) entry.reason = summaryReason(kind, planOpen);
      if (activationKinds.includes(kind)) {
        const gaps = [...values.values()].filter(v => typeof v.value === "string" && ["partial", "unavailable", "not_checked"].includes(v.value));
        if (gaps.length) entry.reason = summaryReason(kind, gaps.flatMap(checkReasons));
      }
      fired.push(entry);
      continue;
    }
    if (kind === PLAN_KIND && plan && jobOpen.length) {
      notChecked.push({ kind, reason: summaryReason(kind, planOpen), value: plan.not_checked.length ? "unavailable" : "not_finished", ranks: null });
      continue;
    }
    const off = [...values.entries()].filter(([, entry]) => entry.value !== "checked");
    if (off.length === 0) {
      if (pending) notChecked.push({ kind, reason: READS_PENDING, value: "unknown", ranks: null });
      else clear.push(kind);
      continue;
    }
    const reasons = off.flatMap(([, entry]) => checkReasons(entry));
    if (kind === "non_finite") for (const reason of lossGaps) if (!reasons.includes(reason)) reasons.push(reason);
    if (kind === mismatch) for (const reason of weightGaps) if (!reasons.includes(reason)) reasons.push(reason);
    for (const reason of packedGaps.get(kind) || []) if (!reasons.includes(reason)) reasons.push(reason);
    const ranks = off.map(([rank]) => rank).sort((a, b) => a - b);
    // The most severe standing of the ranks' values, so that one rank's optional gap never hides another's failed check, and
    // of that standing a value the page does not know, so that it is said.
    const value = off.map(([, entry]) => entry).sort((a, b) => standingOf(a.value) - standingOf(b.value) || Number(KNOWN_VALUES.includes(a.value)) - Number(KNOWN_VALUES.includes(b.value)))[0].value;
    const reason = summaryReason(kind, reasons);
    /** @type {CheckParts["notChecked"][number]} */
    const entry = { kind, reason, value, ranks: ranks.length < sources.length ? ranks : null };
    if (Array.from(reason).length > 160 && (value === "unavailable" || value === "partial" || value === "not_checked")) {
      /** @type {[number, number][]} */
      const owners = [];
      for (const rank of ranks) {
        const report = byRank.get(rank);
        const state = values.get(rank);
        if (!report || report.attempt == null || !state?.expandable || !state.reasons.size) break;
        owners.push([rank, report.attempt]);
      }
      if (owners.length === ranks.length) {
        entry.detail = boundedReason(reason, 2048);
        entry.owners = owners;
      }
    }
    notChecked.push(entry);
  }
  /** @param {ByName} a @param {ByName} b */
  const byName = (a, b) => (typeof a === "string" ? a : a.kind).localeCompare(typeof b === "string" ? b : b.kind);
  const missing = [];
  if (outdated) missing.push("The report predates the training loss verdict.");
  if (packedGaps.size) missing.push("Packed checks have incomplete evidence.");
  if (older.size) missing.push("The " + (older.size === 1 ? "report of " : "reports of ") + rankList([...older].sort((a, b) => a - b)) +
    (older.size === 1 ? " does" : " do") + " not cover every kind that the others do: an older judge wrote " + (older.size === 1 ? "it." : "them."));
  return { kinds, plan, jobOpen, weighting, parts: { fired: fired.sort(byName), clear: clear.sort(byName), notChecked: notChecked.sort(byName),
    ...(details.length ? { weighting: details } : {}),
    ...(missing.length ? { outdated: missing.join(" ") } : {}) } };
}

// The three standings of a kind not checked, in the order they are said: a check that could not be made (coverage is
// degraded), one not made yet (its reads or its records are still to come) and a measurement not set up (optional). A value
// the page does not know is said under the first, never under a milder heading, with the value itself: one that is not a
// string as its JSON, and none as no value.
export const NOT_CHECKED_HEADINGS = ["Could not be checked", "Not checked yet", "Not set up"];
/** @type {readonly unknown[]} */
const NOT_YET = ["insufficient", "not_finished", "unknown"];
// The values a check is known by: the judge's, and those the page gives a check itself ("not_checked" for a kind in a
// report's not_checked list, "unknown" for one whose reads are still to come or that a report does not cover).
/** @type {readonly unknown[]} */
export const KNOWN_VALUES = ["unavailable", "partial", "not_checked", ...NOT_YET, "not_configured"];

/** @param {unknown} value */
function standingOf(value) {
  return value === "not_configured" ? 2 : NOT_YET.includes(value) ? 1 : 0;
}

// Bound traversal before serializing a value from a newer or malformed report.
/** @param {unknown} value */
function safeDiagnostic(value) {
  let budget = 160;
  /** @param {string} text */
  const safeText = text => (budget -= text.length) >= 0 && !privateField(text) && !privateReportLabel(text) && evidencePreview(text) === visibleText(text);
  /** @param {unknown} item @returns {boolean} */
  function safe(item) {
    if (--budget < 0) return false;
    if (typeof item === "string") return safeText(item);
    if (!item || typeof item !== "object") return true;
    if (Array.isArray(item)) return item.length <= budget && item.every(safe);
    for (const key in item) if (Object.hasOwn(item, key)) {
      if (!safeText(key) || !safe(/** @type {Record<string, unknown>} */ (item)[key])) return false;
    }
    return true;
  }
  return safe(value);
}

/** @param {CheckParts["notChecked"]} notChecked */
export function groupNotChecked(notChecked) {
  /** @type {Map<string, CheckGroup>} */
  const groups = new Map();
  for (const entry of notChecked) {
    const odd = Object.hasOwn(entry, "value") && !KNOWN_VALUES.includes(entry.value);
    const diagnostic = !odd ? "" : entry.value === undefined ? " (the check gives no value)"
      : safeDiagnostic(entry.value) ? " (the check reads " + evidencePreview(JSON.stringify(entry.value), 96) + ")" : " (check value withheld)";
    const reason = boundedReason(entry.reason || "not checked", 160 - Array.from(diagnostic).length) + diagnostic;
    const heading = NOT_CHECKED_HEADINGS[standingOf(entry.value)];
    const key = JSON.stringify([heading, reason, entry.detail, entry.owners]);
    if (!groups.has(key)) groups.set(key, { heading, reason, detail: entry.detail, owners: entry.owners, kinds: [] });
    groups.get(key)?.kinds.push({ kind: entry.kind, ranks: entry.ranks || null });
  }
  /** @param {CheckGroup} group */
  const order = (group) => NOT_CHECKED_HEADINGS.indexOf(group.heading);
  return [...groups.values()]
    .map((group) => Object.assign(group, { kinds: group.kinds.sort((a, b) => a.kind.localeCompare(b.kind)) }))
    .sort((a, b) => order(a) - order(b) || b.kinds.length - a.kinds.length || a.reason.localeCompare(b.reason));
}

// The groups of `groupNotChecked` under their headings, in order, each heading that has a group once.
/** @param {CheckGroup[]} groups */
export function notCheckedSections(groups) {
  return NOT_CHECKED_HEADINGS.map((heading) => ({ heading, groups: groups.filter((group) => group.heading === heading) }))
    .filter((section) => section.groups.length);
}

const THRESHOLD_NAMES_SAID = 5;

/** @param {Pick<Report, "thresholds">} report */
function thresholdsOf(report) {
  const listed = report && report.thresholds;
  return listed && typeof listed === "object" && !Array.isArray(listed) && Object.keys(listed).length ? listed : null;
}

/** @param {Thresholds} a @param {Thresholds} b @param {string} name */
function sameSetting(a, b, name) {
  if (typeof a[name] === "number" && typeof b[name] === "number") return a[name] === b[name];
  return valueText(a, name) === valueText(b, name);
}

/** @param {Thresholds[]} tables */
function differentNames(tables) {
  return [...new Set(tables.flatMap(Object.keys))].sort()
    .filter((name) => tables.some((table) => !sameSetting(tables[0], table, name)));
}

/** @param {Thresholds} listed @param {string} name */
function valueText(listed, name) {
  if (!Object.prototype.hasOwnProperty.call(listed, name)) return "not listed";
  const value = listed[name];
  return typeof value === "number" ? String(value) : JSON.stringify(value);
}

/** @param {string[]} names @param {(name: string) => string} say */
function boundedNames(names, say) {
  const shown = names.slice(0, THRESHOLD_NAMES_SAID).map(say).join(", ");
  return names.length > THRESHOLD_NAMES_SAID ? shown + " and " + plural(names.length - THRESHOLD_NAMES_SAID, "more", "more") : shown;
}

/** @param {Report[]} [reports] */
function rankedReports(reports) {
  return (Array.isArray(reports) ? reports : []).filter((report) => report && typeof report.rank === "number").sort((a, b) => a.rank - b.rank);
}

// The reports in groups judged under the same thresholds: those that list none, and those that list the same names with
// the same values (`thresholdLines`).
/** @param {Report[]} read */
function thresholdGroups(read) {
  /** @type {{listed: Thresholds | null, ranks: number[]}[]} */
  const groups = [];
  for (const report of read) {
    const listed = thresholdsOf(report);
    const names = Object.keys(listed || {});
    const group = groups.find(({ listed: other }) => listed && other
      ? names.length === Object.keys(other).length &&
        names.every((name) => sameSetting(listed, other, name))
      : listed === other);
    if (group) group.ranks.push(report.rank);
    else groups.push({ listed, ranks: [report.rank] });
  }
  return groups;
}

// Use the SDK reader's threshold marker on each matching report. Only reports that cover
// the rank's stored steps can establish disagreement among usable reports.
/** @param {JoinedRank[]} ranks @param {Report[]} [reports] */
export function judgedRanks(ranks, reports) {
  const eligible = new Map((ranks || []).filter(hasCurrentReport).map((rank) => [rank.rank, rank]));
  /** @type {Set<number>} */
  const invalid = new Set();
  const compared = [];
  /** @type {Set<number>} */
  const verified = new Set();
  for (const report of rankedReports(reports)) {
    const rank = eligible.get(report.rank);
    if (!rank || !reportMatches(report, rank.report, report.rank, rank.last_step)) continue;
    if (report.thresholds?.spike_sustain !== 3) invalid.add(report.rank);
    else {
      verified.add(report.rank);
      if (upToDate(rank)) compared.push(report);
    }
  }
  // The server can distinguish integer and floating JSON thresholds that a JS Number cannot.
  const checked = markThresholds(ranks, invalid, thresholdGroups(compared).length > 1);
  return summaryRanks(checked, false, verified);
}

/** @param {JoinedRank[]} ranks @param {RunStatus | null} [status] */
export function coversStoredSteps(ranks, status) {
  return Boolean(ranks?.length) && !neverConnected(status, ranks).count &&
    ranks.every((rank) => Number.isFinite(rank.last_step) && upToDate(rank));
}

// Refresh schedules use the server's state independently of whether the latest evidence supports a live dot.
/**
 * @param {Pick<WorkspaceData, "pending" | "old" | "notRead" | "summary" | "reading" | "status">} data
 * @param {JoinedRank[]} ranks
 */
export function completeCoverage(data, ranks) {
  return !data.pending && !data.old && !data.notRead?.length && !data.summary?.ranks_omitted && !data.reading?.omitted &&
    !data.reading?.pending && !data.reading?.failed?.length && coversStoredSteps(ranks, data.status);
}

/** @param {RunData} data */
export function liveCoverage(data) {
  return isLive(data.summary.state) && completeCoverage(data, judgedRanks(data.ranks, data.reports));
}

// The run list samples reports only after their summary groups agree. A contradiction
// can mean a same-step replacement between those reads.
/** @param {JoinedRank[]} ranks @param {Report[]} reports */
export function thresholdsChanged(ranks, reports) {
  return reports.length > 0 && !thresholdIssue(summaryRanks(ranks)) && Boolean(thresholdIssue(judgedRanks(ranks, reports)));
}

// What the run view says of the thresholds the ranks' reports were judged under (each report's `thresholds`; the status
// and the summary carry none): one line when the reports read now do not all list the same ones, by group of ranks with
// each name that differs and its value, a name one lists and another does not as "not listed", a report that lists none
// as that; and a line for each rank whose report lists other thresholds than the first report of it this page read (`first`,
// rank to { thresholds, at }), with that read's time on the page's clock, said in UTC, and each name's value then and now.
// Numbers are compared as numbers. A name or a value of a run is shown as text with its control and direction characters
// made visible (`visibleText`). Each line led by the last-known words when the view's latest read failed (`stale`).
/** @param {{reports: Report[], first?: FirstThresholds, stale?: Stale | null, now?: number}} options */
export function thresholdLines(options) {
  const { reports, first, stale, now } = options;
  const known = lastKnown(stale, typeof now === "number" ? now : Date.now());
  const read = rankedReports(reports);
  const lines = [];
  const groups = thresholdGroups(read);
  if (groups.length > 1) {
    // A group that lists no thresholds lists none of the names: every name another lists differs from it.
    const names = differentNames(groups.map((group) => group.listed || {}));
    lines.push(capital(OTHER_THRESHOLDS) + ": " + groups.map(({ listed, ranks }) =>
      rankList(ranks) + (listed ? (ranks.length === 1 ? " lists " : " list ") + boundedNames(names, (name) => name + " " + valueText(listed, name))
        : (ranks.length === 1 ? " lists" : " list") + " no thresholds")).join("; ") + ".");
  }
  for (const report of read) {
    const was = first && first.get(report.rank);
    if (!was) continue;
    const then = thresholdsOf({ thresholds: was.thresholds }) || {};
    const listed = thresholdsOf(report) || {};
    const names = differentNames([then, listed]);
    if (!names.length) continue;
    lines.push("Rank " + report.rank + "'s report was judged under other thresholds than its first report this page read, at " + utcText(was.at) + ": " +
      boundedNames(names, (name) => name + " " + valueText(then, name) + " then " + valueText(listed, name)) + ". Findings made under the two are not the same judgment.");
  }
  return lines.map((line) => known.lead(visibleText(line)));
}
