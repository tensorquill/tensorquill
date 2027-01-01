/** @import { Incident } from "../../../types/evidence" */
/** @import { CatalogPage, Descriptor, Measurement, RecordDescriptor, SamplePage } from "../../../types/measurements" */
import { isIncidentStep } from "./incidents.js";
import { optimizerOutcome } from "./optimizer-outcome.js";

/** @param {Incident} item */
export function skipWindow(item) {
  if (item.kind !== "loss_scale_trouble" || !isIncidentStep(item.step) || !isIncidentStep(item.rank) ||
      item.rank >= 100000 || !isIncidentStep(item.attempt) || !item.attempt || !Number.isSafeInteger(item.step + 33)) return null;
  return { rank: item.rank, attempt: String(item.attempt), from_step: String(Math.max(0, item.step - 223)), to_step: String(item.step + 33) };
}

/** @param {Descriptor} d @param {Incident} item @returns {d is RecordDescriptor} */
function belongs(d, item) {
  return d.reader === "record" && d.source === "record" && d.family === "training" && d.attachment === "training" &&
    d.entity === null && d.rank === item.rank && d.attempt === String(item.attempt) && (d.version === null || d.version === 1) &&
    (d.name === "boundary" ? d.kind === "summary" : (d.name === "step_skipped" || d.name === "grad_scale") && d.kind === "scalar");
}

/** @param {Incident} item @param {CatalogPage} page @param {CatalogPage|null} prior */
export function skipCatalog(item, page, prior) {
  if (!page.scan_complete || page.missing_ranges.length || page.missing_omitted || page.restarted ||
      prior && (page.generation !== prior.generation || !prior.next_page_token ||
        prior.next_page_token === page.next_page_token)) return null;
  const items = [...(prior?.items ?? []), ...page.items.filter(d => belongs(d, item))];
  return { ...page, items };
}

/** @param {Incident} item @param {CatalogPage} catalog */
export function skipSources(item, catalog) {
  if (!skipWindow(item) || catalog.next_page_token || !skipCatalog(item, catalog, null)) return [];
  const selected = catalog.items.filter(/** @returns {d is RecordDescriptor} */ d => belongs(d, item));
  return selected.filter(d => d.status === "available" && d.complete && (d.omitted === 0 || d.omitted === "0") &&
    selected.filter(other => other.name === d.name).length === 1);
}

/** @param {Incident & {grad_scale?:number}} item @param {CatalogPage} catalog @param {SamplePage[]} pages
 * @param {import("../../../types/calculations").OptimizerOutcomes} [outcomes] */
export function skipHistory(item, catalog, pages, outcomes) {
  const scope = skipWindow(item);
  const sources = skipSources(item, catalog);
  if (!scope) return null;
  /** @type {Map<string, Map<string, Measurement>>} */
  const columns = new Map();
  let partial = pages.length < 3;
  for (const page of pages) {
    const d = sources.find(entry => entry.id === page.id);
    if (!d?.name || !page.complete || page.status !== "available" || page.missing_omitted || page.missing_ranges.length ||
        page.projection_omitted || page.omitted !== 0 && page.omitted !== "0" ||
        page.descriptor.status !== "available" || !belongs(page.descriptor, item) || d.name !== page.descriptor.name || page.descriptor.id !== d.id ||
        columns.has(d.name) || page.generation !== catalog.generation || page.mode !== "rows" || page.rank !== scope.rank ||
        page.history !== "resolved" || page.resolution !== "exact" || page.thinned || page.next_page_token || page.items.length > 256 ||
        page.requested.from_step !== scope.from_step || page.requested.to_step !== scope.to_step) return null;
    /** @type {Map<string, Measurement>} */
    const column = new Map();
    const seen = new Set();
    for (const row of page.items) {
      if (row.attempt !== scope.attempt || row.displaced || row.seq != null || row.ordinal != null ||
          !/^(0|[1-9]\d*)$/.test(row.step) || Number(row.step) < Number(scope.from_step) || Number(row.step) >= Number(scope.to_step) ||
          seen.has(row.step)) return null;
      seen.add(row.step);
      if (row.status !== "available" || row.projection_omitted || row.omitted && row.omitted !== "0") partial = true;
      else column.set(row.step, row);
    }
    columns.set(d.name, column);
  }
  const steps = columns.get("boundary");
  const lead = String(item.step);
  if (!steps?.has(lead)) return null;
  const scales = columns.get("grad_scale");
  const flags = columns.get("step_skipped");
  const level = scales?.get(lead)?.value;
  if (level != null && item.grad_scale != null && level !== item.grad_scale) return null;
  const rows = [...steps.keys()].sort((a, b) => Number(a) - Number(b)).map(step => {
    const flag = flags?.get(step);
    const decision = catalog.calculation_reads ? outcomes?.get([scope.rank, scope.attempt, step].join("/")) ?? null : undefined;
    const outcome = optimizerOutcome(flag?.status === "available" ? flag : null, decision);
    const scale = scales?.get(step)?.value;
    const measured = typeof scale === "number" && Number.isFinite(scale);
    if (!measured || outcome.application === "unknown") partial = true;
    return [step, outcome.application, outcome.reporter ?? "Unknown", measured ? String(scale) : "Unavailable"];
  });
  return { rows, lead, partial };
}

/** @param {string} stamp @param {boolean} [retry] */
export function skipStatus(stamp, retry = false) {
  const prior = stamp ? "Last known · " + stamp : "";
  if (retry) return (prior ? prior + ". " : "") + "Update read failed. Retrying…";
  return prior || "Update sequence unavailable for this finding.";
}
