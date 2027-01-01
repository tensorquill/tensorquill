/** @import { UpdateReading } from "../../../types/investigation" */

/** @param {UpdateReading | null | undefined} item
 * @param {import("../../../types/investigation").Outcome|null} [decision]
 * @returns {{ application: "unknown"|"applied"|"skipped"|"partial", reporter?: string, skipped?: number, of?: number }} */
export function optimizerOutcome(item, decision) {
  const unknown = /** @type {const} */ ({ application: "unknown" });
  if (decision !== undefined) return decision ?? unknown;
  if (item?.derived) return "application" in item.derived ? item.derived : unknown;
  const update = item?.update;
  if (!update || update.unreadable || typeof item.value !== "boolean") return unknown;
  const { step_skipped_from: from, step_skipped_by: by, step_skipped_part: part, scaler_applied: applied } = update;
  if (from != null && from !== "optimizer") return unknown;
  if (!item.value) return by || part || applied || update.step_skipped_not_read ? unknown : { application: "applied", reporter: from };
  const reporter = by ?? "scaler";
  if (!["caller", "scaler", "both", "optimizer"].includes(reporter) || from && reporter !== "optimizer" ||
      applied && ["scaler", "both"].includes(reporter)) return unknown;
  if (!part) return { application: update.step_skipped_not_read ? "unknown" : "skipped", reporter };
  const { skipped, of } = part;
  if (reporter === "caller" || typeof skipped !== "number" || typeof of !== "number" ||
      !Number.isSafeInteger(skipped) || !Number.isSafeInteger(of) || skipped <= 0 || skipped >= of) {
    return { ...unknown, reporter };
  }
  return update.step_skipped_not_read ? { ...unknown, reporter, of } : { application: "partial", reporter, skipped, of };
}
