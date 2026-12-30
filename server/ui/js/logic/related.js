/** @import { RecoveryEvidence } from "../../../types/recovery" */
/** @import { TrainingInput } from "../../../types/training" */
/** @typedef {[string, string][]} Facts */
/** @import { Incident, Report } from "../../../types/evidence.js" */
/** @import { RunData } from "../../../types/app.js" */
/** @typedef {Record<string, unknown>} Fields */

import { isIncidentStep } from "./incidents.js";
import { trainingEvidence } from "./training.js";
import { trainingWindow } from "./training-window.js";
import { completeTargets, countsLaunches, relatedLabel } from "./related-label.js";
import { fieldLabel } from "./kinds.js";
import { boundedReason, checkFacts, summaryReason } from "./checked.js";
import { evidencePreview } from "./guidance.js";
import { reportMatches } from "./reports.js";
import { object } from "./recovery-components.js";
import { routeHash, runLocator } from "./routes.js";

/** @param {unknown} value */
function show(value) {
  return typeof value === "number" || typeof value === "boolean" || typeof value === "string" && value.length ? String(value) : "Unknown";
}

/** @param {unknown} value @returns {Fields | null} */
function record(value) {
  return object(value) ? value : null;
}

/** @param {unknown} value */
function rows(value) {
  return Array.isArray(value) ? value.filter(object) : [];
}

/** @param {unknown} value */
function list(value) {
  return Array.isArray(value) && value.length ? value.map(show).join(", ") : "Unknown";
}

/** @param {unknown} value @returns {number[]} */
function vector(value) {
  return Array.isArray(value) && value.every(Number.isFinite) ? value : [];
}

/** @param {unknown} value */
function settings(value) {
  return Array.isArray(value) && !value.length ? "None listed" : list(value);
}

/** @param {Incident} item Already projected by displayIncident. @param {RunData} data */
export function relatedDetail(item, data) {
  /** @type {[string, string][]} */
  const facts = [];
  /** @param {string} label @param {unknown} value */
  const add = (label, value) => facts.push([label, show(value)]);
  /** @type {Fields} */
  const hit = { ...item };
  /** @param {string} key */
  const count = key => add(relatedLabel(item, key) ?? fieldLabel(key), hit[key]);
  const { kind } = item;
  let heading, note;
  switch (kind) {
    case "packed_position_mismatch":
    case "packed_first_token_supervised":
    case "packed_padding_supervised":
      heading = "Packed sequence";
      add("Training microbatch", hit.train_mb);
      add("Microbatch in step", hit.mb);
      add("Position policy", hit.position_policy);
      add("Alignment", hit.alignment);
      add(kind === "packed_position_mismatch" ? "Positions checked" :
        kind === "packed_first_token_supervised" ? "First tokens checked" : "Padding sites checked", hit.checked);
      add("Violations", typeof hit.violations === "number" ? hit.violations : null);
      add("Affected microbatches", hit.affected_microbatches);
      add("Total violations", hit.total_violations);
      note = "Checked sites and violations describe the first affected microbatch. The finding omits individual spans.";
      break;
    case "repeated_steps":
      heading = "Step order";
      add("Lowest repeated step", hit.step);
      add("First repeat writer", hit.attempt);
      add("Repeated steps", list(hit.steps));
      add("Repeat count", hit.repeated);
      note = "The attempt identifies who first repeated the lowest step. Other steps may have different writers.";
      break;
    case "data_stalled": {
      heading = "Batch progress";
      add("First step", hit.step);
      add("Through step", hit.through_step);
      add("First observation", hit.reason);
      add("Batch hash", hit.batch_hash);
      const counts = record(hit.by_reason);
      if (counts) {
        add("Without a batch", counts.no_batch);
        add("Same batch", counts.same_batch);
      }
      note = "Wait time gives context only. A step without a batch has no batch identity.";
      break;
    }
    case "epoch_order_repeated":
      heading = "Epoch prefixes";
      add("Previous epoch", hit.previous_epoch);
      add("Current epoch", hit.epoch);
      add("Prefix batches", hit.batches_compared);
      add("First step", hit.step);
      add("Through step", hit.through_step);
      add("Previous sampler epoch", hit.previous_sampler_epoch);
      add("Current sampler epoch", hit.sampler_epoch);
      note = "Compare the opening batches in sequence within each epoch.";
      break;
    case "loss_mask_empty": {
      const batches = rows(hit.microbatches);
      heading = "Training targets";
      add("Label convention", hit.label_convention);
      add("Scope", hit.scope);
      add("Batches counted", hit.batches_counted);
      add("Batches", hit.batches);
      count("zero_loss_batches");
      add("Target coverage", completeTargets(item) ? "All reported batches" : "Counted microbatches only");
      for (const key of ["step_input_tokens", "step_loss_tokens", "step_non_pad_tokens", "step_pad_tokens"]) count(key);
      for (const batch of batches) {
        const suffix = " · microbatch " + show(batch.mb);
        add("Input tokens" + suffix, batch.input_tokens);
        add("Supervised" + suffix, batch.loss_tokens);
        add("Non-padding" + suffix, batch.non_pad_tokens);
        add("Padding" + suffix, batch.pad_tokens);
        add("Convention" + suffix, batch.convention);
      }
      add("Affected steps", hit.steps_affected);
      add("Total empty microbatches", hit.total_empty_microbatches);
      note = batches.length ? "Padding-only batches are excluded." : "No individual microbatch counts reported.";
      break;
    }
    case "reply_terminator_masked":
      heading = "Reply endings";
      add("Eligible endings", hit.eligible);
      add("Masked", hit.masked);
      add("Supervised", hit.supervised);
      add("First microbatch", hit.first_microbatch);
      add("Microbatches", list(hit.microbatches));
      add("Boundary", hit.boundary);
      add("Policy", hit.policy);
      add("Shift", hit.shift);
      add("Ignore index", hit.ignore_index);
      add("Affected steps", hit.steps_affected);
      add("Total eligible", hit.total_eligible);
      add("Total masked", hit.total_masked);
      note = "Cut, padded and excluded endings are counted separately in the batch records.";
      break;
    case "loss_weighting_mismatch":
      heading = "Objective weighting";
      add("Observed", hit.observed);
      add("Expected", hit.expected);
      add("Objective", hit.objective);
      add("Reduction", hit.rank_reduction);
      add("Independent loss sum", hit.loss_sum);
      add("Targets", hit.target_count);
      add("Contributions", hit.contributions);
      add("Precision", hit.precision);
      add("Tolerance", hit.tolerance);
      note = "Compare only contributions from this objective and reduction window.";
      break;
    case "batch_plan_mismatch":
      heading = "Batch plan";
      add("Category", hit.category);
      if (countsLaunches(item)) {
        count("affected_updates");
        add("Differing keys", list(hit.keys));
        const plans = rows(hit.plans);
        if (!plans.length) add("Rank plans", null);
        for (const entry of plans) {
          for (const [key, value] of Object.entries(record(entry.plan) ?? {})) {
            add("Ranks " + list(entry.ranks) + " · " + key, value);
          }
        }
        note = "Each group lists its own declaration. Affected launches count once across ranks.";
        break;
      }
      add("Unit", hit.unit);
      add("Planned", hit.planned);
      add("Observed", hit.lower_bound && hit.observed != null ? "At least " + hit.observed : hit.observed);
      if (hit.tail != null) add("Tail policy", hit.tail);
      count("affected_updates");
      for (const [rank, count] of Object.entries(record(hit.by_rank) ?? {})) add("Rank " + rank, count);
      note = "Updates count attempts, including skips. Pending categories remain open.";
      break;
    case "resume_lr_change":
    case "resume_data_mismatch":
    case "resume_incomplete":
    case "resume_config_mismatch": {
      const changes = rows(hit.changes);
      heading = kind === "resume_lr_change" ? "Learning rates by group" : kind === "resume_data_mismatch" ? "Data cursor" :
        kind === "resume_incomplete" ? "Restored components" : "Configuration changes";
      add("Reported resumes or loads", hit.resumes);
      if (!changes.length) add("Occurrence", null);
      for (const change of changes) {
        add("Occurrence", "Rank " + show(change.rank) + " · Attempt " + show(change.attempt) + " · Step " + show(change.step));
        const position = record(change.position);
        if (change.after_step === true) add("Load", "After the final step");
        else if (change.inside || position) {
          add("Resumed at step", position?.step);
          add("Position source", position?.from);
        }
        if (kind === "resume_lr_change" || kind === "resume_data_mismatch") {
          add("Compared attempt", change.previous_attempt);
          add("Basis", change.basis);
        }
        if (kind === "resume_lr_change") {
          const expected = vector(change.expected_lr), resumed = vector(change.resumed_lr), first = vector(change.first_lr);
          if (!expected.length || expected.length !== resumed.length) add("Comparable groups", null);
          else for (const [index, rate] of expected.entries()) {
            add("Group " + index + " · expected", rate);
            add("Group " + index + " · resumed", resumed[index]);
            if (first.length === expected.length) add("Group " + index + " · initial", first[index]);
          }
        } else if (kind === "resume_data_mismatch") {
          add("Finding", change.finding);
          add("First resumed batch", change.resumed_hash);
          add("Expected batch", change.expected_hash);
          add("Matched step", change.matched_step);
          add("Batches apart", change.batches_apart);
        } else if (kind === "resume_incomplete") {
          add("Evidence source", change.source);
          if (change.source === "save") add("Saved after step", change.saved_after_step === null ? "Before first step" : change.saved_after_step);
          const findings = rows(change.findings);
          if (!findings.length) add("Component", null);
          for (const finding of findings) {
            add("Component", finding.component);
            add("Finding", finding.finding);
            if ("saved_after_step" in finding) add("Component saved after step", finding.saved_after_step ?? "Before first step");
            for (const key of ["count", "entries_after", "step_after", "checkpoint_step", "step_then", "step_now",
              "first_loaded_at", "last_epoch", "saved_last_epoch", "resumes_at", "scale", "expected_scale", "steps_after", "checkpoint_steps"]) {
              const value = finding[key];
              if (value != null) add(fieldLabel(key), Array.isArray(value) ? list(value) : value);
            }
          }
        } else {
          const checkpoint = record(change.checkpoint);
          add("Save attempt", checkpoint?.attempt);
          add("Save rank", checkpoint?.rank);
          add("Saved after step", checkpoint?.after_step);
          add("Fields compared", change.fields_compared);
          add("Differences", change.differences_count);
          if (change.effective_batch != null) add("Effective batch", change.effective_batch);
          const differences = rows(change.differences);
          if (change.differences_count !== differences.length) add("Differences listed", differences.length);
          for (const [index, difference] of [...differences, ...rows(change.allowed)].entries()) {
            const name = (index < differences.length ? "" : "Allowed ") + show(difference.field);
            if (difference.field === "Private detail withheld.") {
              add("Setting", difference.field);
              continue;
            }
            for (const side of ["saved", "current"]) {
              const value = difference[side];
              add(name + " · " + side, Array.isArray(value) ?
                value.map(group => Array.isArray(group) ? "[" + list(group) + "]" : show(group)).join(", ") : value);
            }
          }
          add("Saved only", settings(change.only_saved));
          add("Current only", settings(change.only_current));
        }
      }
      note = kind === "resume_lr_change" ? "Expected rates come from the reported history. Initial rates describe the first step." :
        kind === "resume_data_mismatch" ? "A lookup matches a batch elsewhere in history when the expected step has no hash." :
        kind === "resume_incomplete" ? "Only reported findings are listed. Check tensor coverage and the exact receipt in recovery records." :
        "The comparison excludes fields present on one side only. Learning rates here are configured values.";
      break;
    }
    default:
      return null;
  }
  const links = runLocator(data.runId) ? [{ label: kind.startsWith("resume_") ? "Browse recovery records" : "Browse batch records",
    href: routeHash({ run: data.runId, view: "data" }) }] : [];
  return { heading, facts, note, links };
}

/** @param {Incident} item @param {RunData} data @param {Report} report The validated owner of this finding. */
export function relatedCoverage(item, data, report) {
  if (item.kind !== "batch_plan_mismatch" && !item.kind.startsWith("resume_")) return [];
  const rank = data.ranks.find(row => row.rank === item.rank);
  if (!rank || report.rank !== rank.rank || report.run_id !== data.runId ||
      !reportMatches(report, rank.report, rank.rank, rank.last_step)) return [];
  const checks = checkFacts([report], [item], null);
  const reasons = checks.kinds.get(item.kind)?.values.get(rank.rank)?.reasons;
  return reasons?.size ? ["Rank " + rank.rank + " coverage · " + boundedReason(summaryReason(item.kind, reasons))] : [];
}

/** @param {Incident} item @param {RecoveryEvidence} history @returns {Facts} */
export function loads(item, history) {
  /** @type {Facts} */
  const facts = [];
  const changes = rows("changes" in item ? item.changes : null);
  for (const { rank, attempt, step, source } of changes) {
    if (item.kind === "resume_incomplete" && source !== "load") continue;
    if (rank !== item.rank || !isIncidentStep(attempt) || !isIncidentStep(step)) continue;
    facts.push(["Attachment", "Rank " + rank + " · Attempt " + attempt + " · Step " + step]);
    const matches = history.rows.filter(row => row.kind === "load" && row.rank === rank &&
      row.attempt === String(attempt) && row.attached === String(step));
    if (!history.complete || matches.length !== 1) {
      facts.push(["Load record", !history.complete ? "Incomplete checkpoint history" :
        matches.length ? "Multiple loads at this attachment" : "No matching load"]);
      continue;
    }
    const [row] = matches;
    facts.push(["Load record", row.eventId], ["Load position", row.position], ["Saved position", row.savedPosition],
      ["Parent link", row.link], ...row.details);
    for (const component of row.components) {
      facts.push([component.name + (component.slot === "—" ? "" : " · " + component.slot),
        [component.loaded, component.post, component.result].filter(Boolean).join(" · ") || "Unknown"]);
    }
  }
  return facts.length ? facts : [["Load record", "No identified load in this finding"]];
}

/** @param {Incident} item @param {TrainingInput["pages"]} pages */
export function batchStartKnown(item, pages) {
  const previous = "previous_epoch" in item ? item.previous_epoch : null;
  return isIncidentStep(previous) && pages.some(page => page.items.some(row => {
    const data = record(record(row.value)?.data);
    return isIncidentStep(data?.batches) && data.batches > 0 && isIncidentStep(data.epoch) && data.epoch < previous;
  }));
}

/** @param {Incident} item @param {TrainingInput} input @returns {Facts} */
export function batchContext(item, input) {
  /** @type {Facts} */
  const unavailable = [["Batch detail", "No matching record in the checked range"]];
  if (input.history !== "resolved" || !isIncidentStep(item.rank) || !isIncidentStep(item.attempt) || !isIncidentStep(item.step)) return unavailable;
  const window = trainingWindow(input);
  if (window.incompatible || window.unmatched || input.catalogComplete === false) return unavailable;
  const pages = window.pages.filter(({ descriptor:d }) => d.family === "training" && d.name === "boundary" &&
    d.status === "available" && d.rank === item.rank && d.attempt === String(item.attempt));
  if (!pages.length || !input.rangeComplete && pages.some(p => p.incomplete) || new Set(pages.map(p => p.descriptor.id)).size !== 1) return unavailable;
  const entries = pages.flatMap(p => p.items);
  const boundary = entries.filter(entry => entry.step === String(item.step));
  if (boundary.length !== 1 || boundary[0].projection_omitted || boundary[0].status !== "available") return unavailable;
  if (item.kind === "epoch_order_repeated" || item.kind === "data_stalled") {
    if (!(window.closed || input.rangeComplete && !input.attachment) || new Set(entries.map(e => e.step)).size !== entries.length ||
        entries.some(e => e.projection_omitted || e.status !== "available")) return unavailable;
    const ordered = entries.sort((a,b) => Number(BigInt(a.step) - BigInt(b.step))).map(e => {
      const data = record(record(e.value)?.data);
      const hash = data?.batch_hash;
      return { step:e.step, epoch:data?.epoch, batches:data?.batches, hash:
        typeof hash === "string" && /^(?:v[23]:)?[a-fA-F0-9]{16}$/.test(hash) ? hash : "Unknown" };
    });
    const first = ordered.findIndex(e => e.step === String(item.step));
    const last = ordered.findIndex(e => e.step === String(item.through_step));
    if (last < first) return unavailable;
    if (item.kind === "data_stalled") return ordered.slice(first,last + 1).map(e =>
      ["Step " + e.step, e.batches === 0 ? "No batch" : e.hash]);
    const count = "batches_compared" in item ? item.batches_compared : null;
    const prior = "previous_epoch" in item ? item.previous_epoch : null;
    if (!isIncidentStep(count) || !count || !isIncidentStep(prior) || !isIncidentStep(item.epoch) ||
        item.epoch !== prior + 1 || ordered[last].epoch !== item.epoch) return unavailable;
    const drawn = ordered.slice(0,last + 1).filter(e => isIncidentStep(e.batches) && e.batches > 0 && isIncidentStep(e.epoch));
    const current = drawn.slice(-count);
    const previous = drawn.slice(0,-count);
    const start = previous.findLastIndex(e => e.epoch !== prior) + 1;
    const before = previous.slice(start,start + count);
    if (before.length !== count || current[0]?.step !== String(item.step) || current.at(-1)?.step !== String(item.through_step) ||
        current.some(e => e.epoch !== item.epoch)) return unavailable;
    /** @type {Facts} */
    const facts = [];
    for (const [i, batch] of current.entries()) {
      for (const e of [before[i],batch]) facts.push(["Epoch " + e.epoch + " · batch " + (i + 1), "Step " + e.step + " · " + e.hash]);
    }
    return facts;
  }
  const matches = trainingEvidence({ ...input, incidents:[item] }).tables.flatMap(t => t.rows)
    .filter(row => row.incident === item && row.support);
  const hit = matches.length === 1 ? matches[0].support : null;
  if (!hit) return unavailable;
  /** @type {Fields} */
  const source = { ...item };
  if (hit.type === "packed") {
    if (hit.mb !== show(source.mb) || hit.training !== show(item.train_mb) || hit.checked !== show(source.checked) ||
        hit.violations !== show(source.violations) || (item.position_policy ?? "—") !== hit.policy || (item.alignment ?? "—") !== hit.alignment) return unavailable;
    return [["Layout source", hit.source], ["Padding side", hit.padding], ["Checked sites", hit.checked],
      ["Capture gaps", hit.gaps || "None listed"]];
  }
  const listed = Array.isArray(source.microbatches) ? source.microbatches : [];
  if (hit.first !== show(source.first_microbatch) || listed.length && list(hit.batches.slice(0, listed.length)) !== list(listed) ||
      hit.eligible !== show(source.eligible) || hit.masked !== show(source.masked) || hit.supervised !== show(source.supervised) ||
      hit.shift !== source.shift || hit.policy !== source.policy || hit.boundary !== String(source.boundary).replaceAll("_"," ")) return unavailable;
  return [["Scope", hit.scope], ["Masked microbatches", list(hit.batches)], ["Excluded", hit.excluded], ["Truncated", hit.truncated], ["Padding only", hit.padding],
    ["Missing", hit.missing], ["Unread", hit.unread], ["Unknown", hit.unknown], ["Empty batch", hit.empty], ["No reply", hit.absent]];
}

/** @param {Incident} item */
export function relatedSource(item) {
  if (!isIncidentStep(item.rank)) return null;
  if (item.kind === "resume_incomplete" && !rows("changes" in item ? item.changes : null).some(c => c.source === "load")) return null;
  if (["resume_incomplete", "resume_config_mismatch", "resume_data_mismatch", "resume_lr_change"].includes(item.kind))
    return { reader: "recovery", heading: "Checkpoint records" };
  const scope = " · Rank " + item.rank + " · Attempt " + show(item.attempt);
  if (item.kind === "epoch_order_repeated" || item.kind === "data_stalled")
    return { reader: "training", heading: "Recorded batch order" + scope };
  if (["packed_position_mismatch", "packed_first_token_supervised", "packed_padding_supervised", "reply_terminator_masked"].includes(item.kind)
      && isIncidentStep(item.step)) return { reader: "training", heading: "Recorded batch detail" + scope + " · Step " + item.step, attachment: String(item.step) };
  return null;
}

/** @param {string} at @param {boolean} retry */
export function relatedStatus(at, retry) {
  if (at) return "Last known · " + at + (retry ? " · Retrying" : "");
  return retry ? "Records unavailable. Retrying…" : "Records unavailable for this finding.";
}
