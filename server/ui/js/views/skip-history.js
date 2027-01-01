/** @import { Incident, Report } from "../../../types/evidence" */
/** @import { IncidentMount } from "../../../types/investigation" */
/** @import { CatalogPage, SamplePage } from "../../../types/measurements" */
import { h } from "../dom.js";
import { ReadFailure } from "../api.js";
import { chartQueue } from "../grid-data.js";
import { calculatedOutcomes } from "../logic/calculations.js";
import { metricReader, observeGeneration } from "../catalog-data.js";
import { skipCatalog, skipWindow, skipHistory, skipSources, skipStatus } from "../logic/skip-history.js";
import { utcText } from "../logic/words.js";

/** @param {Incident} item @param {string} run @param {IncidentMount} kept */
export function skipPanel(item, run, kept) {
  if (item.kind !== "loss_scale_trouble") return null;
  const scope = skipWindow(item);
  const status = h("p", { class: "small soft", role: "status" }, "Checking the rank report…");
  const records = h("div", { class: "points-table" });
  const element = h("section", { class: "skip-history" }, status, records);
  const request = chartQueue();
  let stamp = "", generation = "";

  function clear() {
    stamp = generation = "";
    records.replaceChildren();
    records.tabIndex = -1;
  }

  const reader = metricReader(run, observeGeneration(request, next => {
    if (stamp && generation !== next) {
      clear();
      status.textContent = "Reading recorded updates…";
    }
  }));

  /** @param {boolean} retain */
  function stop(retain) {
    request.clear();
    reader.cancel();
    if (!retain) clear();
    status.textContent = skipStatus(stamp);
  }
  kept.stopPanel = stop;

  /** @param {Report} [report] */
  function confirm(report) {
    if (!scope || report?.run_id !== run || report.rank !== scope.rank) return stop(false);
    const { rank, attempt, from_step, to_step } = scope;
    stop(true);
    return kept.runPanel(async (current, signal) => {
      if (!stamp) status.textContent = "Reading recorded updates…";
      signal.addEventListener("abort", reader.cancel, { once: true });
      try {
        /** @type {CatalogPage|null} */
        let catalog = null;
        for (let i = 0; i < 16; i++) {
          const token = catalog?.next_page_token;
          const query = { training: true, rank, attempt, limit: 100, ...(token && { page_token: token }) };
          const page = await reader.load(query);
          if (!current() || !page) return;
          catalog = skipCatalog(item, page, catalog);
          if (!catalog) return stop(false);
          generation = catalog.generation;
          if (!catalog.next_page_token) break;
        }
        if (!catalog) return stop(false);
        const sources = skipSources(item, catalog);
        /** @type {SamplePage[]} */
        const pages = [];
        for (const { id, name } of sources) {
          const page = await reader.load({ generation, id, rank, mode: "rows", limit: 256, from_step, to_step,
            ...(catalog.calculation_reads && name === "step_skipped" && { derived: true }) });
          if (!current() || !page) return;
          pages.push(page);
        }
        let outcomes;
        if (catalog.calculation_reads) {
          const result = await reader.calculate("optimizer", generation, undefined, {rank:String(rank), from_step, to_step});
          if (!current() || !result) return;
          outcomes = calculatedOutcomes(result);
        }
        const data = skipHistory(item, catalog, pages, outcomes);
        if (!data) return stop(false);
        const body = h("tbody", null, data.rows.map(([step, outcome, reporter, scale]) =>
          h("tr", { "aria-current": step === data.lead ? "true" : null }, h("th", { scope: "row" }, step),
            h("td", null, outcome), h("td", null, reporter), h("td", { class: "num-cell" }, scale))));
        records.replaceChildren(h("table", { class: "plain" }, h("caption", null, "Updates on rank " + rank + " · Attempt " + attempt),
          h("thead", null, h("tr", null, ["Step", "Outcome", "Reporter", "Scale"].map((name, i) =>
            h("th", { scope: "col", class: i === 3 ? "num-cell" : null }, name)))), body));
        records.tabIndex = 0;
        const lead = /** @type {HTMLTableRowElement|null} */ (body.querySelector("tr[aria-current]"));
        if (lead && !stamp) records.scrollTop = lead.offsetTop - records.clientHeight * 0.76;
        stamp = utcText(Date.now());
        status.textContent = (data.partial ? "Partial history · " : "") + "Rank " + rank + " · Attempt " + attempt + " · Updates around step " + data.lead +
          ". The marked row is the reported step.";
      } catch (error) {
        if (!current()) return;
        if (error instanceof ReadFailure && (!error.status || error.status >= 500)) {
          status.textContent = skipStatus(stamp, true);
          return error;
        }
        stop(false);
      } finally {
        signal.removeEventListener("abort", reader.cancel);
      }
    });
  }
  return { element, confirm };
}
