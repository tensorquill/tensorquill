/** @import { RunData, IncidentRoute } from "../../../types/app" */
/** @import { Incident, Report } from "../../../types/evidence" */
/** @import { IncidentMount } from "../../../types/investigation" */
/** @import { CatalogPage, SamplePage } from "../../../types/measurements" */
import { h } from "../dom.js";
import { ReadFailure } from "../api.js";
import { metricReader, observeGeneration } from "../catalog-data.js";
import { chartQueue } from "../grid-data.js";
import { displayIncident } from "../logic/register.js";
import { deviceCatalog, deviceDetail, deviceEvidence, deviceRows, deviceSource, deviceStatus } from "../logic/device-detail.js";

/** @param {Incident} original @param {RunData} data @param {IncidentRoute} route @param {IncidentMount} kept */
export function devicePanel(original, data, route, kept) {
  const item = displayIncident(original);
  const detail = deviceDetail(item);
  if (!detail) return null;
  const { scope, missing, describe } = detail;
  const element = h("p", { class: "device-detail small", role: "status" }, "Checking the rank report…");
  const request = chartQueue();
  /** @type {{text:string,at:number,generation:string,id:string}|null} */
  let last = null;
  let revision = 0;

  function withdraw() {
    last = null;
    element.textContent = deviceStatus(last, true);
  }

  const reader = metricReader(route.run, observeGeneration(request, next => {
    if (last && next !== last.generation) withdraw();
  }));

  /** @param {boolean} retain */
  function cancel(retain) {
    revision++;
    reader.cancel();
    request.clear();
    if (!retain) last = null;
    element.textContent = retain ? deviceStatus(last, false) : missing;
  }

  /** @param {Report} [report] */
  function confirm(report) {
    if (!report || !scope || route.run !== data.runId || report.run_id !== route.run || report.rank !== scope.rank) {
      cancel(false);
      return;
    }
    cancel(true);
    const mine = revision;
    const { rank, attempt, from_step, to_step } = scope;
    return kept.runPanel(async (active, signal) => {
      const current = () => mine === revision && !kept.stale && active();
      if (!current()) return;
      element.textContent = deviceStatus(last, true);
      signal.addEventListener("abort", reader.cancel, { once: true });
      try {
        /** @type {CatalogPage|null} */
        let catalog = null;
        for (let i = 0; i < 16; i++) {
          const token = catalog?.next_page_token;
          const page = await reader.load({ rank, attempt, q: "device_snapshot", limit: 100,
            ...(token && { page_token: token }) });
          if (!current() || !page) return;
          catalog = deviceCatalog(item, page, catalog);
          if (!catalog) return cancel(false);
          if (last && catalog.items.some(d => d.id !== last?.id)) withdraw();
          if (!catalog.next_page_token) break;
        }
        const source = catalog && deviceSource(item, catalog);
        if (!catalog || !source) return cancel(false);
        const { generation } = catalog;
        /** @type {SamplePage[]} */
        const pages = [];
        let bytes = 0;
        while (pages.length < 12) {
          const token = pages.at(-1)?.next_page_token;
          const page = await reader.load({ generation, id: source.id, rank, mode: "rows", limit: 256,
            from_step, to_step, ...(token && { page_token: token }) });
          if (!current() || !page) return;
          bytes += JSON.stringify(page).length * 2;
          if (bytes > 6 * 2 ** 20) break;
          pages.push(page);
          if (!page.next_page_token) break;
          if (page.next_page_token === token || !deviceRows(item, catalog, pages)) return cancel(false);
        }
        const reading = deviceEvidence(item, catalog, pages);
        last = reading && { text: describe(reading), at: Date.now(), generation, id: source.id };
        element.textContent = last?.text ?? missing;
      } catch (error) {
        if (!current()) return;
        if (error instanceof ReadFailure && (!error.status || error.status >= 500)) {
          element.textContent = deviceStatus(last, false);
          return error;
        }
        cancel(false);
      } finally {
        signal.removeEventListener("abort", reader.cancel);
      }
    });
  }
  kept.stopPanel = cancel;
  return { element, confirm };
}
