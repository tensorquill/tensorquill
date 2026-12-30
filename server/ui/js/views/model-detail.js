/** @import { RunData, IncidentRoute } from "../../../types/app" */
/** @import { Incident, Report } from "../../../types/evidence" */
/** @import { IncidentMount } from "../../../types/investigation" */
/** @import { CatalogPage, MeasurementRequest, RecordDescriptor, SamplePage } from "../../../types/measurements" */
/** @typedef {{ key?:string, folds:boolean[], start?:number, domain?:string, zoom?:import("../../../types/selection").StepRange, focus?:string }} ModelPlace */
import { h, on } from "../dom.js";
import { ReadFailure } from "../api.js";
import { utcText } from "../logic/words.js";
import { metricReader } from "../catalog-data.js";
import { expertReader } from "../expert-data.js";
import { chartQueue } from "../grid-data.js";
import { displayIncident } from "../logic/register.js";
import { intervalCoverage, modelChoices, modelDetail, modelHistory, modelProbe, modelRange, modelRouter, modelSelection, modelSources } from "../logic/model-detail.js";
import { expertMode } from "../logic/experts.js";
import { expertDetail } from "./experts.js";
import { probeDetails } from "./probes.js";

/** @param {Incident} original @param {RunData} data @param {IncidentRoute} route @param {IncidentMount} kept */
export function modelPanel(original, data, route, kept) {
  const item = displayIncident(original);
  if (!modelDetail(item, data)) return null;
  const { ctx } = kept;
  const { run } = route;
  const choices = modelChoices(item);
  const router = choices[0]?.family === "router";
  const history = h("p", { class: "small soft" });
  const status = h("p", { role: "status" }, "Checking the rank report…");
  const result = h("div", { class: router ? "expert-results" : "probe-detail" });
  const keys = choices.map(c => JSON.stringify([run, item.kind, c.rank, c.attempt, c.entity, c.step, c.expert, c.stat]));
  const place = ctx.place ?? {};
  const saved = place.modelFinding ??= { folds: [], key: keys[0] };
  const picker = h("select", { id: "finding-model-step" }, choices.map((c, i) =>
    h("option", { value: i }, c.entity + (c.expert ? " · Expert " + c.expert : "") + " · Step " + c.step)));
  picker.disabled = true;
  picker.selectedIndex = saved.key ? keys.indexOf(saved.key) : -1;
  const heading = !choices.length ? "Recorded measurements" : router ? "Router assignments" :
    choices[0].family === "probe" ? "Recorded attention" : "Recorded layer";
  const controls = h("div", { class: "probe-readout" }, history, choices.length > 0 &&
    h("label", null, router ? "Router and step " : "Module and step ", picker), status);
  const element = h("section", { class: "model-detail part local-panel " + (router ? "experts" : "probes") },
    h("h2", null, heading), h("div", { class: router ? "expert-panel" : "probe-split" }, controls, result));
  const queue = chartQueue();
  // Discovery can change generation or restart internally before its next
  // page fails. Withdraw the old observation as soon as that is known.
  /** @type {MeasurementRequest} */
  const request = async (path, options) => {
    try {
      const page = await queue(path, options);
      if (!options.signal.aborted && last && page && page.generation !== last.generation) clear();
      return page;
    } catch (error) {
      if (!options.signal.aborted && error instanceof ReadFailure && error.status === 409) clear();
      throw error;
    }
  };
  const reader = metricReader(run, request);
  const experts = expertReader(run, request);
  /** @type {ReturnType<typeof expertDetail>|undefined} */
  let tile;
  /** @type {Report|undefined} */
  let owner;
  /** @type {{ at:number, text:string, generation:string, sources:Set<string> } | undefined} */
  let last;
  let revision = 0;

  function clear() {
    last = undefined;
    status.textContent = "Checking measurements…";
    result.replaceChildren();
  }

  function pause() {
    revision++;
    reader.cancel();
    experts.cancel();
    queue.clear();
    tile?.close();
    tile = undefined;
    const active = document.activeElement;
    if (active && element.contains(active)) saved.focus = active.getAttribute("id") ?? undefined;
    result.inert = true;
    if (last) status.textContent = "Stale · Last read " + utcText(last.at) + " · " + last.text;
  }

  function restoreFocus() {
    const active = document.activeElement;
    if (saved.focus && (!active || active === document.body || active.tagName === "MAIN" || !active.isConnected)) {
      const control = Array.from(/** @type {NodeListOf<HTMLElement>} */ (element.querySelectorAll("[id]")))
        .find(node => node.getAttribute("id") === saved.focus);
      (control ?? picker).focus({ preventScroll: true });
    }
    saved.focus = undefined;
  }

  /** @param {string} message @param {string} generation @param {Set<string>} sources */
  function restore(message, generation, sources) {
    last = { at: Date.now(), text: message, generation, sources };
    status.textContent = message;
    result.inert = false;
    restoreFocus();
  }

  /** @param {string} message */
  function unavailable(message) {
    clear();
    status.textContent = message;
    if (!picker.disabled) restoreFocus();
  }

  /** @param {() => boolean} admitted */
  async function load(admitted) {
    const mine = revision;
    const current = () => revision === mine && !kept.stale && kept.stopPanel === stop && admitted();
    if (!current() || !owner) return;
    const choice = choices[picker.selectedIndex];
    if (!choice) {
      unavailable("No verified rank, attempt and named observation for this finding.");
      return;
    }
    const { rank, attempt, family, step } = choice;
    const missing = router ? "Assignment column unavailable for this router and step." : family === "probe"
      ? "No matching head readings. Fused attention may leave logits and heads unread." : "Layer statistics unavailable at this step.";
    if (!last) status.textContent = "Reading " + choice.entity + " at step " + step + "…";
    try {
      /** @type {RecordDescriptor[]} */
      const items = [];
      /** @type {CatalogPage|undefined} */
      let catalog;
      for (let i = 0; i < 16; i++) {
        const token = catalog?.next_page_token;
        const page = await reader.load({ limit: 100, rank, attempt, q: family, ...(token && { page_token: token }) });
        if (!current() || !page) return;
        if (catalog && (page.restarted || page.generation !== catalog.generation)) {
          return unavailable("Measurements changed. Select the observation again.");
        }
        const matching = modelSources(choice, page.items);
        // An id binds the run and the complete typed descriptor.
        const prior = last?.sources;
        if (prior && (matching.some(d => !prior.has(d.id)) ||
            page.items.some(d => prior.has(d.id) && !matching.some(current => current.id === d.id)))) clear();
        items.push(...matching);
        catalog = page;
        if (!page.next_page_token) break;
      }
      if (!catalog?.scan_complete || catalog.next_page_token || items.length > 24) {
        return unavailable("Incomplete measurement catalog. The observation could not be verified.");
      }
      if (!items.length) return unavailable(missing);
      const source = { ...catalog, items };
      const { generation } = source;
      const sources = new Set(items.map(item => item.id));
      if (last && last.sources.size !== sources.size) clear();
      const range = modelRange(item, choice);
      if (router) {
        const answer = await experts.window(source, range, expertMode);
        if (!current()) return;
        const plot = answer?.complete && answer.range.last === range.last &&
          modelRouter(choice, source, answer.pages, range, owner.thresholds?.starve_window);
        if (!plot || !ctx.inspect) return unavailable(missing);
        const sourcePlot = { ...plot, run, generation };
        const { inspect } = ctx;
        const domain = JSON.stringify([plot.key, String(plot.origin), plot.range]);
        if (saved.domain !== domain) {
          saved.domain = domain;
          saved.zoom = undefined;
          saved.start = Math.floor(((choice.expert ?? 1) - 1) / 128) * 128;
        }
        tile = expertDetail(sourcePlot, { ...ctx, inspect: { ...inspect,
          current: () => modelSelection(choice, sourcePlot, inspect.current()),
          watch: draw => inspect.watch(selection => draw(modelSelection(choice, sourcePlot, selection))),
        } }, saved, current);
        result.replaceChildren(tile.element);
        restore(plot.note, generation, sources);
        return;
      }
      /** @type {SamplePage[]} */
      const pages = [];
      for (const { id } of items) {
        const page = await reader.load({ generation, id, rank, mode: "rows", limit: 256, from_step: String(range.first), to_step: String(BigInt(step) + 1n) });
        if (!current() || !page) return;
        pages.push(page);
      }
      const observation = modelProbe(run, choice, source, pages);
      if (!observation) return unavailable([missing, intervalCoverage(pages)].filter(Boolean).join(" "));
      result.replaceChildren(probeDetails(observation.detail, [], { key: observation.detail.key, folds: saved.folds }));
      result.querySelectorAll("summary").forEach((summary, i) => summary.setAttribute("id", "finding-model-table-" + i));
      restore([observation.detail.title, "Attempt " + attempt, observation.coverage].filter(Boolean).join(" · "), generation, sources);
    } catch (error) {
      if (!current()) return;
      if (error instanceof ReadFailure && (!error.status || error.status >= 500)) {
        if (!last) status.textContent = "Measurement read failed. Retrying…";
        return error;
      }
      unavailable(missing);
    }
  }
  on(picker, "change", () => {
    if (!owner || !ctx.current() || kept.stopPanel !== stop) return;
    pause();
    clear();
    saved.key = keys[picker.selectedIndex];
    saved.folds = [];
    saved.domain = undefined;
    kept.runPanel(load);
  });
  /** @param {boolean} retain */
  function stop(retain) {
    owner = undefined;
    pause();
    picker.disabled = true;
    if (!retain) {
      history.textContent = "";
      unavailable("Current measurements unavailable.");
    } else if (!last) status.textContent = "Waiting for a current rank report.";
  }
  /** @param {Report} [report] */
  function confirm(report) {
    if (kept.stopPanel !== stop || kept.stale || !ctx.current()) return;
    if (!report || report.run_id !== run || run !== data.runId || report.rank !== item.rank) {
      stop(false);
      return;
    }
    pause();
    owner = report;
    history.textContent = modelHistory(item, report);
    picker.disabled = false;
    kept.runPanel(load);
  }
  kept.stopPanel = stop;
  return { element, confirm };
}
