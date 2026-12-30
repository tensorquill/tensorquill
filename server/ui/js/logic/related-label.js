/** @import { Incident } from "../../../types/evidence.js" */

/** @param {Incident} item */
export function completeTargets(item) {
  return "coverage_complete" in item && item.coverage_complete === true && "batches_counted" in item &&
    "batches" in item && item.batches != null && item.batches_counted === item.batches;
}

/** @param {Incident} item */
export function countsLaunches(item) {
  return item.kind === "batch_plan_mismatch" && item.category === "plan_inconsistent" && Array.isArray(item.ranks);
}

/** @param {Incident} item @param {string} key */
export function relatedLabel(item, key) {
  if (item.kind === "batch_plan_mismatch" && key === "affected_updates") {
    return countsLaunches(item) ? "Affected launches" : "Affected updates";
  }
  if (item.kind !== "loss_mask_empty") return null;
  const scope = completeTargets(item) ? "Step " : "Counted ";
  switch (key) {
    case "step_input_tokens": return scope + "input tokens";
    case "step_loss_tokens": return scope + "loss tokens";
    case "step_non_pad_tokens": return scope + "non-padding tokens";
    case "step_pad_tokens": return scope + "padding tokens";
    case "zero_loss_batches": return "Empty batches";
    default: return null;
  }
}
