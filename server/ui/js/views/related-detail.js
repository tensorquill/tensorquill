/** @import { RunData } from "../../../types/app" */
/** @import { Incident, Report } from "../../../types/evidence" */
/** @import { IncidentMount } from "../../../types/investigation" */
import { h } from "../dom.js";
import { chartQueue } from "../grid-data.js";
import { readRelated } from "../related-data.js";
import { relatedSource, relatedStatus } from "../logic/related.js";
import { utcText } from "../logic/words.js";
import { ReadFailure } from "../api.js";

/** @param {Incident} item @param {RunData} data @param {IncidentMount} kept */
export function relatedPanel(item, data, kept) {
  const source = relatedSource(item);
  if (!source) return null;
  const request = chartQueue();
  const status = h("p", { role:"status", class:"small soft" }, "Checking the rank report…");
  const body = h("tbody");
  const element = h("section", { class:"related-detail" },
    h("table", { class:"plain" }, h("caption", null, source.heading), body), status);
  let revision = 0;
  let at = "";
  let generation = "";
  let owner = new AbortController();

  /** @param {boolean} retain */
  function stop(retain) {
    revision++;
    owner.abort();
    request.clear();
    if (!retain) {
      at = generation = "";
      body.replaceChildren();
    }
    status.textContent = relatedStatus(at, false);
  }

  kept.stopPanel = stop;
  /** @param {Report} [report] */
  function confirm(report) {
    const run = data.runId;
    if (!report || report.run_id !== run || report.rank !== item.rank) return stop(false);
    stop(true);
    if (!at) status.textContent = "Reading records…";
    const mine = revision;
    owner = new AbortController();
    return kept.runPanel(async (current, signal) => {
      const active = () => mine === revision && current() && !kept.stale && kept.stopPanel === stop;
      if (!active()) return;
      try {
        const facts = await readRelated(run, item, request, AbortSignal.any([signal, owner.signal]), next => {
          if (!active()) return;
          if (generation !== next) {
            generation = next;
            at = "";
            body.replaceChildren();
            status.textContent = "Reading records…";
          }
        });
        if (!active() || !facts) return;
        body.replaceChildren(...facts.map(([label,value]) => h("tr", null, h("th", { scope:"row" }, label), h("td", null, value))));
        at = utcText(Date.now());
        status.textContent = "";
      } catch (error) {
        if (!active()) return;
        const retry = !(error instanceof ReadFailure && error.status >= 400 && error.status < 500);
        if (!retry) stop(false);
        else status.textContent = relatedStatus(at, true);
        return error;
      }
    });
  }
  return { element, confirm };
}
