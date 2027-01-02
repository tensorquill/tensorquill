/** @import { Context, IncidentRoute, ReadProblem, RunData, Stale } from "../../../types/app" */
/** @import { RowsPage, SeriesPage } from "../../../types/api" */
/** @import { ChartPoint, SeriesSpec } from "../../../types/chart" */
/** @import { Incident, IncidentClass, JoinedRank, Report } from "../../../types/evidence" */
/** @import { IncidentChart, IncidentMount, PartRequest, VerifySpike, Zoom } from "../../../types/investigation" */
/** @import { StepRange } from "../../../types/selection" */
/** @import { LastKnown } from "../logic/freshness.js" */
/** @typedef {Omit<IncidentChart, "ctx" | "spec"> & {
 *   ctx: Context, spec: SeriesSpec, table: HTMLDetailsElement | null,
 *   cls: IncidentClass, span: StepRange, ribbon: (zoom: Zoom) => void
 * }} ChartState */
import { apiPath, queryPath, read } from "../api.js";
import { h, on } from "../dom.js";
import {
  LIVENESS_KINDS, incidentRow, incidentKey, ownAttempt, batchDisplay, coverageNow, guidanceView, findingLead, CLASS_HEADINGS, classOf, entryLabel, fieldLabel, workspaceFacts, incidentKeys, lastKnown, recordLabel, ribbonJudged, formatNumber, formatStep, incidentSentence, incidentSpan, liveCoverage, locate,
  locationText, moreText, noScalarSentence, partRetryDelay, plural, provenLabel, rankText, recordNumber, routeHash, routerFor, scalarRows, seriesFor, seriesQuery, stepText, unopenedAddress,
} from "../logic.js";
import { spikeOccurrences, occurrenceReading, canInspectSpike, spikeReport, incidentExtent, preciseExtent, retainedZoom } from "../logic/investigation.js";
import { incidentMarks, seriesValue } from "../logic/series.js";
import { incidentPoint, storedTip } from "../logic/selection.js";
import { inspectSeries } from "./inspection.js";
import { drawChart } from "../chart.js";
import { routerHeatmap } from "../heatmap.js";
import { drawRibbon } from "../ribbon.js";
import { loadRun, retainReads } from "../run-data.js";
import { POLL_MS } from "../shell.js";
import { breakable, capital, drawFreshness, failed, freshness, loading, markLastKnown, markShape, readsOn, unchanged } from "./common.js";
import { rankLocator } from "../logic/routes.js";
import { fieldRole } from "../logic/kinds.js";
import { reportName, hasPrivateName } from "../logic/words.js";
import { evidencePreview, gradientOwnerNotice } from "../logic/guidance.js";
import { preClipMagnitude } from "../logic/overview-report.js";
import { incidentStepLabel } from "../logic/incidents.js";
import { detectorLabel, displayIncident, findingProof, findingSource, participants } from "../logic/register.js";
import { devicePanel } from "./device-detail.js";
import { modelPanel } from "./model-detail.js";
import { skipPanel } from "./skip-history.js";
import { relatedPanel } from "./related-detail.js";
import { relatedLabel } from "../logic/related-label.js";
import { relatedCoverage } from "../logic/related.js";
import { comparisonNotice, comparisonUnavailable, distributedGroup } from "../logic/distributed-detail.js";
import { familyDetail, seriesGap } from "../logic/families.js";
import { detectorContext } from "./register.js";
import { ribbonCaption, signature } from "./run.js";

/** @param {string} heading @param {[string,string][]} facts */
function factTable(heading, facts) {
  return h("table", { class: "plain" }, h("caption", null, heading),
    h("tbody", null, facts.map(([label, value]) => h("tr", null,
      h("th", { scope: "row" }, label), h("td", null, value)))));
}

/** @param {NonNullable<ReturnType<typeof familyDetail>>} detail */
function familyPart(detail) {
  return h("section", { class: "family-detail" },
    h("div", { class: "family-values" }, factTable(detail.heading, detail.facts)),
    detail.note && h("p", { class: "small soft prose" }, detail.note),
    detail.links?.map(({ label, href }) => h("a", { class: "family-link", href }, label)));
}

/** @param {HTMLElement} target @param {Incident} original @param {RunData} data */
function refreshWatcher(target, original, data) {
  if (LIVENESS_KINDS.includes(original.kind)) {
    const detail = familyDetail(displayIncident(original), data);
    if (detail) target.querySelector(".family-values")?.replaceChildren(factTable(detail.heading, detail.facts));
  }
}

const LIST_CAP = 20;
/** @type {IncidentMount | null} */
let mount = null;

/** @param {string} run @param {string} key @param {Context} ctx */
function mountFor(run, key, ctx) {
  if (mount && mount.key === key && mount.ctx === ctx) return mount;
  release(mount);
  ctx.onTeardown(retainReads(run));
  /** @type {IncidentMount} */
  const own = { key, ctx, zoom: ctx.place?.zoom || null, open: new Set(ctx.place?.disclosed), plot: null, requests: new Map(), stale: null,
    async runPanel(readPanel) {
      if (!own.stale && own.ctx.current()) await drawPart(own, "panel", readPanel);
    } };
  const onTheme = () => {
    own.plot?.redraw();
    own.heat?.repaint();
  };
  window.addEventListener("tensorquill-theme", onTheme);
  ctx.onTeardown(() => {
    if (ctx.place) {
      ctx.place.zoom = own.zoom;
      if (own.points) ctx.place.points = own.points.scrollTop;
    }
    window.removeEventListener("tensorquill-theme", onTheme);
    release(own);
    if (mount === own) mount = null;
  });
  mount = own;
  return own;
}

/** @param {IncidentMount|null} own */
function release(own, retain = false) {
  if (!own) return;
  own.stopOccurrences?.();
  own.stopPanel?.(retain);
  if (!retain) {
    own.stopPanel = undefined;
    own.panel = undefined;
  }
  cancelParts(own);
  dropPlot(own);
  if (own.heat) {
    own.heat.release();
    own.heat = null;
  }
}

/** @param {IncidentMount|null} own */
function dropPlot(own) {
  own?.unlink?.();
  if (own) own.unlink = null;
  if (own && own.plot) {
    own.plot.stopObserving();
    own.plot.destroy();
    own.plot = null;
  }
}

/** @param {IncidentMount} own */
function cancelParts(own, abort = true) {
  for (const request of own.requests.values()) {
    clearTimeout(request.timer);
    if (abort) request.controller.abort();
  }
  own.requests.clear();
}

// A part owns its retries and callbacks only until another request replaces it.
/**
 * @param {IncidentMount} own
 * @param {string} part
 * @param {(current:()=>boolean, signal:AbortSignal) => Promise<unknown>} draw
 */
function drawPart(own, part, draw) {
  const previous = own.requests.get(part);
  clearTimeout(previous?.timer);
  previous?.controller.abort();
  /** @type {PartRequest} */
  const request = { controller: new AbortController() };
  const signal = own.ctx.signal ? AbortSignal.any([request.controller.signal, own.ctx.signal]) : request.controller.signal;
  own.requests.set(part, request);
  const current = () => !signal.aborted && own.ctx.current() && own.requests.get(part) === request;
  /** @param {number} failures */
  const attempt = async (failures) => {
    if (!current()) return;
    let error;
    try {
      error = await draw(current, signal);
    } catch (caught) {
      if (current()) own.ctx.failedDraw(caught);
      return;
    }
    if (!error || !current()) return;
    const wait = partRetryDelay(error, failures, POLL_MS, Math.random());
    if (wait === null) return;
    const later = () => { request.timer = setTimeout(again, wait); };
    const again = () => document.visibilityState === "hidden" ? later() : attempt(failures + 1);
    later();
  };
  return attempt(1);
}

/**
 * @param {Incident} incident
 * @param {IncidentRoute} route
 * @param {IncidentMount} kept
 * @param {boolean} eligible
 * @param {VerifySpike} verifySpike
 */
function occurrenceLinks(incident, route, kept, eligible, verifySpike) {
  const { ctx } = kept;
  const steps = spikeOccurrences(incident);
  const attempt = ownAttempt(incident);
  const { inspect } = ctx;
  if (!steps.length || !inspect || !Number.isSafeInteger(attempt) || typeof incident.rank !== "number") return null;
  const rankNumber = incident.rank;
  const key = incidentKey(incident);
  if (!key) return null;
  const prefix = apiPath("runs", route.run, "ranks", incident.rank, "rows");
  const unavailable = !eligible || inspect.ready === false;
  const message = h("span", { class: "small", role: "status" });
  if (unavailable) message.textContent = "Waiting for a current report.";
  const mounted = new AbortController();
  /** @param {string} step */
  const jump = async (step) => {
    if (!step || !eligible || kept.stale || mounted.signal.aborted || !ctx.current() || inspect.ready === false) return;
    const point = incidentPoint(incident, route.run, rankNumber, key, step, attempt);
    const signal = AbortSignal.any([inspect.begin(() => true), ctx.signal, mounted.signal]);
    signal.addEventListener("abort", () => { message.textContent = ""; }, { once: true });
    message.textContent = "Checking step " + step + "…";
    try {
      /** @type {RowsPage} */
      const page = await read(queryPath(prefix, "page_size=1&from_step=" + step + "&to_step=" + (Number(step) + 1)), { signal, inspection: true });
      if (signal.aborted) return;
      const selected = await verifySpike(point, page, signal);
      if (signal.aborted || !ctx.current() || kept.stale) return;
      if (selected) {
        message.textContent = "";
        inspect.choose("pin", selected);
        return;
      }
    } catch {
      if (signal.aborted || !ctx.current()) return;
    }
    inspect.cancel();
    message.textContent = "Step " + step + " unavailable for this finding.";
  };
  const buttons = steps.map((step, i) => {
    const button = h("button", { type: "button", id: "spike-" + step }, (steps.length === 1 ? "Inspect step " : i ? "Step " : "Lead · Step ") + step);
    button.disabled = unavailable;
    return on(button, "click", () => jump(step));
  });
  let active = 0;
  const previous = on(h("button", { type: "button", id: "previous-spike" }, "Previous"), "click", () => jump(steps[active - 1]));
  const next = on(h("button", { type: "button", id: "next-spike" }, "Next"), "click", () => jump(steps[active + 1]));
  const group = h("div", { class: "spike-steps", id: "spike-steps", tabindex: -1, role: "group", "aria-label": "Spike occurrences" },
    steps.length > 1 && "Inspect spike", buttons, steps.length > 1 && [previous, next], message);
  const stop = inspect.watch(({ pin }) => {
    const selected = pin?.rank === rankNumber && !pin.stale && !pin.pending && pin.history !== "historical" &&
      pin.finding && pin.occurrence === key && pin.sample.step;
    active = selected ? steps.indexOf(selected) : 0;
    buttons.forEach((button, i) => button.setAttribute("aria-pressed", String(selected === steps[i])));
    const focused = document.activeElement;
    previous.disabled = unavailable || active <= 0;
    next.disabled = unavailable || active < 0 || active >= steps.length - 1;
    if (focused === previous && previous.disabled || focused === next && next.disabled) {
      (selected && buttons[active] || group).focus();
    }
  });
  kept.stopOccurrences = () => { mounted.abort(); stop(); };
  return group;
}

/** @param {HTMLElement} target @param {IncidentRoute} route @param {Context} ctx @param {boolean} again */
export async function render(target, route, ctx, again) {
  const kept = mountFor(route.run, route.key, ctx);
  ctx.crumbs([{ text: "Runs", href: "#/runs" }, { text: route.run, code: true, href: routeHash({ view: "run", run: route.run }), title: route.run },
    { text: "Incident" }]);
  if (!again && !target.childElementCount) loading(target, "Reading the incident of run " + route.run + " ...");
  let data;
  let refused;
  let confirmed;
  const signal = ctx.signal;
  try {
    const incident = ctx.place?.selection?.key ?? route.key;
    data = await loadRun(route.run, { reports: false, incident, signal, current: ctx.current });
    if (signal?.aborted || !ctx.current() || !data) return;
    const unavailable = comparisonUnavailable(data, kept.lastDrawn?.data, incident);
    if (unavailable) return ctx.failedRead(unavailable);
    refused = data.starts.find((row) => row?.failed)?.failed;
    if (again && refused) throw refused;
    const removed = ctx.place?.removedByOwner;
    const recheck = ctx.place?.disputed ?? (removed && data.incidents.some(i => incidentKey(i) === removed.key) ? removed : null);
    if (recheck) {
      const { rank, key } = recheck;
      const report = await read(apiPath("runs", route.run, "ranks", rank, "report"), { signal });
      if (signal.aborted || !ctx.current()) return;
      const incident = data.incidents.find((i) => incidentKey(i) === key);
      const owner = data.ranks.find((row) => row.rank === rank);
      const proof = { rank: owner, stored: storedTip(data, rank), report };
      const outcome = spikeReport(route.run, key, incident, proof);
      if (outcome === "valid") {
        confirmed = { key, report };
        ctx.place.removedByOwner = undefined;
      } else if (incident && spikeReport(route.run, key, undefined, proof) === "valid") {
        // A current owner confirms removal even while the list still carries the old identity.
        ctx.place.removedByOwner = recheck;
        data.incidents = data.incidents.filter(i => incidentKey(i) !== key);
        data.pending = true;
      } else return ctx.reportChanged();
      ctx.place.disputed = undefined;
    }
  } catch (error) {
    if (signal?.aborted) return;
    if (ctx.current() && !again) failed(target, "Run " + route.run + " could not be read.", error);
    ctx.failedRead(error);
    return;
  }
  if (!ctx.current()) return;
  const focused = document.activeElement;
  const inDetail = target.contains(focused);
  const inSpikes = target.querySelector(".spike-steps")?.contains(focused);
  const inPoints = target.querySelector(".points")?.contains(focused);
  const inSeries = target.querySelector(".series-part")?.contains(focused);
  const { selection: selected, index } = ctx.workspace?.(data) ?? workspaceFacts(data, route);
  const recovering = !!kept.stale;
  kept.stale = null;
  const live = liveCoverage(data);
  data.readsOn = data.capture.retry || readsOn(route.run, data.summary.state, data.status, data.ranks, again, data.pending);
  const original = index >= 0 ? data.incidents[index] : null;
  const rank = original ? (typeof original.rank === "number" && rankLocator(original.rank) ? original.rank : firstRank(original, data)) : 0;
  const stored = original ? storedTip(data, rank) : null;
  const extent = incidentExtent(data, stored);
  const pending = comparisonNotice(data);
  const seen = unchanged(target, "incident/" + route.run + "/" + route.key, [signature(data), stored, extent, pending]);
  if (again && seen && !recovering && !ctx.revalidating) {
    const now = target.querySelector(".coverage-now");
    const { lastDrawn } = kept;
    if (now && original && lastDrawn) {
      coveragePart(now, original, data, null);
      refreshWatcher(target, original, data);
      lastDrawn.data = { ...lastDrawn.data, status: data.status, ranks: data.ranks, readAt: data.readAt };
    }
    ctx.read(data.readsOn, undefined, data.readAt);
    return;
  }
  const key = selected?.key || route.key;
  if (kept.points && ctx.place) ctx.place.points = kept.points.scrollTop;
  const owner = data.ranks.find((row) => row.rank === rank);
  const basis = JSON.stringify([route.run, key, original, rank, owner?.attempt, owner?.last_step, owner?.report, stored,
    data.summary.world_size, data.status?.world_size, data.status?.missing_ranks, data.status?.ranks.map(r => [r.rank, r.attempt])]);
  release(kept, !!original && kept.panel?.basis === basis);
  if (!original) {
    kept.lastDrawn = undefined;
    const recovery = h("a", { class: "recovery-link", href: routeHash({ view: "incidents", run: route.run }) },
      data.pending ? "Current findings" : "Current findings (" + plural(data.incidents.length, "incident", "incidents") + ")");
    ctx.redraw(() => target.replaceChildren(freshness(data.summary.state, live, "", null, data.readsOn),
      h("h1", { class: "headline" }, pending ?? "No incident of this run has this identity now."),
      pending ? "" : h("p", { class: "prose soft" }, "It was ", h("span", { class: "code" }, route.local || route.legacy || hasPrivateName(route.key) ? "a prior selection" : breakable(route.key)),
        ". " + unopenedAddress(data.incidents, key, data.ranks).sentence),
      h("p", { class: "prose" }, recovery)));
    if (inDetail) recovery.focus();
    ctx.read(data.readsOn, undefined, data.readAt);
    return;
  }
  const guidance = guidanceView(original, data.incidents);
  const proof = findingProof(original, !!guidance.parts.length);
  const incident = proof.item;
  const advice = guidancePart(incident, guidance);
  const claim = guidance.lead ? Array.from(advice.childNodes) : null;
  /** @param {Report | "pending"} [report] */
  const updateGuidance = report => {
    if (!claim) return;
    const notice = gradientOwnerNotice(original, report);
    if (notice) advice.replaceChildren(claim[0], h("p", { class: "soft prose" }, notice));
    else advice.replaceChildren(...claim);
  };
  const cls = classOf(incident);
  const span = incidentSpan(incident);
  const where = locate(incident);
  const affected = [...new Set(participants(incident).filter(rankLocator))];
  const verified = confirmed?.key === key ? confirmed.report : undefined;
  const group = distributedGroup(incident);
  const needsReport = incident.rank === rank && !verified && !group;
  const eligible = canInspectSpike(owner, stored);
  /** @type {Parameters<typeof findingSource>[2]} */
  let revision = needsReport ? eligible ? "pending" : "unavailable" : verified?.judge_revision;
  const source = h("span", null, findingSource(incident, data, revision));
  if (!kept.panel) {
    const model = modelPanel(original, data, route, kept);
    const panel = model ?? devicePanel(original, data, route, kept) ??
      relatedPanel(incident, data, kept) ?? skipPanel(incident, route.run, kept);
    if (panel) kept.panel = { ...panel, basis, wide: !!model };
  }
  const panel = kept.panel;
  const gaps = h("div", { class: "related-coverage small soft" });
  const stepLabel = capital(incidentStepLabel(incident, span?.first, span?.last));
  const lead = h("span", null, stepLabel);
  /** @param {Report} [report] */
  const confirm = report => {
    updateGuidance(report);
    const norm = span && span.first === span.last && preClipMagnitude(incident, report);
    lead.textContent = norm ? "Pre-clip norm " + norm : stepLabel;
    lead.classList.toggle("incident-magnitude", !!norm);
    if (panel) {
      const revision = report && JSON.stringify([report.attempt, report.last_step, report.judge_revision, report.training_parts,
        report.rebuilds, report.steps, report.thresholds]);
      if (report && panel.revision && revision !== panel.revision) panel.confirm();
      panel.revision = revision;
      panel.confirm(report);
    }
    if (family && (incident.kind === "hardware_errors" || incident.kind === "activation_spike")) {
      const current = familyDetail(incident, data, null, report);
      if (current) family.querySelector(".family-values")?.replaceChildren(factTable(current.heading, current.facts));
    }
    const limits = report ? relatedCoverage(incident, data, report) : [];
    gaps.replaceChildren(...limits.map(line => h("p", null, line)));
  };
  /** @param {ReturnType<typeof spikeReport>} state @param {Report} [report] */
  const ownerResult = (state, report) => {
    confirm(state === "valid" ? report : undefined);
    revision = state === "valid" ? report?.judge_revision : "unavailable";
    source.textContent = findingSource(original, data, revision);
    if (state === "obsolete") {
      ctx.place.disputed = { rank, key };
      ctx.reportChanged();
    }
  };
  /** @type {VerifySpike} */
  const verifySpike = async (point, page, signal) => {
    if (signal.aborted || !ctx.current() || kept.stale) return null;
    kept.requests.get("owner")?.controller.abort();
    if (revision === "pending") {
      revision = "unavailable";
      source.textContent = findingSource(incident, data, revision);
    }
    const report = await read(apiPath("runs", route.run, "ranks", rank, "report"), { signal, inspection: true });
    if (signal.aborted || !ctx.current() || kept.stale) return null;
    const result = occurrenceReading(point, page, Date.now(), { rank: owner, incident: original, report, stored });
    ownerResult(result.state, report);
    return result.state === "valid" ? result.point : null;
  };
  const plotted = span && extent && preciseExtent(extent) ? { ...data, ...extent } : null;
  kept.zoom = retainedZoom(plotted, kept.zoom);
  let spec = seriesFor(original);
  if ("name" in spec && spec.name && !reportName(spec.name)) spec = { none: "Series label withheld." };
  const spike = spikeOccurrences(incident).length > 0;
  const explanation = incident.kind === "loss_weighting_mismatch" ? incidentSentence(incident) : breakable(incidentSentence(incident));
  /** @type {(HTMLElement | false | null)[]} */
  const view = [
    h("div", { class: "run-heading" }, kicker(data.incidents[index], cls, lastKnown(null, 0)),
      freshness(data.summary.state, live, "", null, data.readsOn)),
    route.local ? h("p", { class: "small soft" }, "This selection is available only in this page.") : null,
    spike ? h("h1", { class: "headline" }, findingLead(incident)) :
      h("hgroup", { class: "event-title" }, h("p", null, findingLead(incident)), h("h1", { class: "headline" }, explanation)),
    h("div", { class: "event-actions" }, h("p", { class: "incident-meta" },
      lead, source,
      affected.length ? affected.map(rank => h("a", { class: "affected-rank", href: routeHash({ view: "ranks", run: route.run, rank }) }, "Rank " + rank))
        : rankText(incident) ? h("span", null, capital(rankText(incident))) : null,
      where ? h("span", { class: "code" }, breakable(locationText(where))) : null),
      span && occurrenceLinks(original, route, kept, eligible, verifySpike),
      spike && h("details", { class: "event-explanation", "data-fold": "spike-evidence" },
        h("summary", null, "Spike details"), h("p", null, explanation))),
    plotted && h("div", { class: "ribbon-wrap" }, h("div", { class: "ribbon-holder" }), h("p", { class: "ribbon-caption", "aria-live": "polite" })),
  ];
  let router = plotted && routerFor(original);
  if (router && "router" in router && !reportName(router.router)) router = { none: "Router label withheld." };
  const heatPart = router ? h("section", { class: "chart-part heatmap-part", "aria-label": "The router's experts" }) : null;
  if (heatPart && router && router.none !== undefined) heatPart.append(h("p", { class: "no-series" }, router.none));

  const chartPart = h("div", { class: "series-part" });
  const table = "none" in spec && spec.none || !plotted ? null : h("details", { class: "points", "data-fold": "points" },
    h("summary", null, "Show the points as a table"), h("div", { class: "point-values" }));
  const detail = proof.registered && familyDetail(incident, data, batchDisplay(original, data.ranks).text);
  const family = detail && familyPart(detail);
  const plot = h("section", { class: "chart-part", id: "finding-evidence", tabindex: -1, "aria-label": "Finding evidence" },
    chartPart, table, family, detail && gaps, panel && !panel.wide && panel.element,
    h("div", { class: "finding-proof" },
      proof.facts.length > 0 && (detail ? h("details", { "data-fold": "reported" },
        h("summary", null, "More reported values"), factTable(proof.caption, proof.facts)) : factTable(proof.caption, proof.facts)),
      proof.note && h("p", { class: "small soft" }, proof.note),
      proof.next && h("p", { class: "next-check" }, h("strong", null, "Next check · "), proof.next)));
  const coverage = coveragePart(h("section", { class: "part coverage-now", "aria-labelledby": "coverage-now-head" }), incident, data, null);
  const context = detectorContext(route.run, data.incidents, data.incidents[index], coverage);
  view.push(h("div", { class: "detector-detail" }, plot, context));
  if (panel?.wide) view.push(panel.element);
  if (heatPart) view.push(heatPart);
  if (!proof.registered) plot.append(h("details", { class: "raw", "data-fold": "raw" }, h("summary", null, "Show safe fields as JSON"),
    h("pre", { class: "raw-json" }, JSON.stringify(incident, null, 2))));
  else view.push(h("div", { class: "inspection" }, advice,
    h("div", { class: "observation-facts" }, span && !group && atStep(incident), fieldsPart(original, data.ranks))));
  kept.lastDrawn = { data: plotted ?? data, incident: data.incidents[index], withdrawGuidance: claim ? updateGuidance : undefined };
  /** @param {Zoom} zoom */
  const ribbon = (zoom) => { if (plotted) incidentRibbon(target, plotted, index, zoom); };
  ctx.redraw(() => {
    target.replaceChildren(...view.filter((item) => !!item));
    for (const fold of /** @type {NodeListOf<HTMLDetailsElement>} */ (target.querySelectorAll("details[data-fold]"))) {
      if (kept.open.has(fold.getAttribute("data-fold"))) fold.open = true;
      on(fold, "toggle", () => (fold.open ? kept.open.add(fold.getAttribute("data-fold")) : kept.open.delete(fold.getAttribute("data-fold"))));
    }
    if (needsReport && eligible) updateGuidance("pending");
    ribbon(kept.zoom);
    if (inSpikes) {
      const group = /** @type {HTMLElement | null} */ (target.querySelector(".spike-steps"));
      const same = Array.from(group?.querySelectorAll("button") ?? []).find(button => button.getAttribute("id") === focused?.getAttribute("id") && !button.disabled);
      (same ?? group ?? plot).focus();
    } else if (inPoints || inSeries) {
      const summary = inPoints && table?.querySelector("summary");
      (summary || plot).focus();
    }
  });
  if (!needsReport || !eligible) confirm(verified);
  if (needsReport && eligible) drawPart(kept, "owner", async (current, signal) => {
    let report;
    try {
      report = await read(apiPath("runs", route.run, "ranks", rank, "report"), { signal });
    } catch (error) {
      if (current()) {
        if (error && typeof error === "object" && partRetryDelay(error, 1, POLL_MS, 0) !== null) {
          kept.stopPanel?.(true);
          updateGuidance();
          source.textContent = findingSource(original, data, "unavailable");
        } else ownerResult("unavailable");
      }
      return error;
    }
    if (current() && !kept.stale) ownerResult(spikeReport(route.run, key, original, { rank: owner, report, stored }), report);
  });
  if (!span || !proof.registered) {
    if (spec.none) chartPart.append(h("p", { class: "no-series" }, spec.none));
    ctx.read(data.readsOn, undefined, data.readAt);
    if (refused) ctx.failedRead(refused);
    return;
  }
  const needsGradientRow = incident.kind === "grad_spike" && spec.kind === "grad_norm";
  let charted = false;
  const drawSeries = () => plotted && chart(chartPart, { route, table, data: plotted,
    incident: /** @type {IncidentChart["incident"]} */ (original), cls, span, spec, rank, ribbon, ctx, kept, verifySpike });
  const stepRead = !group && drawPart(kept, "scalars", async (current, signal) => {
    const { row, failure } = await fillScalars(target, route.run, rank, original, span.first, needsGradientRow, current, signal);
    if (needsGradientRow && row) {
      const drawn = spec.kind;
      spec = seriesFor(original, row);
      if (charted && spec.kind !== drawn) await drawSeries();
    }
    return failure;
  });
  ctx.read(data.readsOn, undefined, data.readAt);
  if (refused) {
    ctx.failedRead(refused);
    return;
  }
  if (!plotted) {
    if (extent) unavailableChart(chartPart);
    else chartPart.replaceChildren(h("p", { class: "no-series" }, "Chart unavailable. No verified step range for this rank."));
    return;
  }
  if (heatPart && router && router.none === undefined) {
    kept.heat = routerHeatmap(heatPart, { run: route.run, rank, spec: router, extent: { first: plotted.first, last: plotted.last }, span, cls,
      step: span.first, ctx });
  }
  // Let immediate answers paint together without holding the next run poll behind a slow series.
  const firstDraw = async () => {
    if (needsGradientRow) await stepRead;
    if (!ctx.current() || kept.stale || !target.contains(chartPart)) return;
    charted = true;
    try {
      await drawSeries();
    } catch (error) {
      if (ctx.current() && !kept.stale && target.contains(chartPart)) ctx.failedDraw(error);
    }
  };
  await Promise.race([firstDraw(), new Promise((resolve) => setTimeout(resolve, 0))]);
}

/** @param {Incident} incident @param {IncidentClass} cls @param {LastKnown} known */
export function kicker(incident, cls, known) {
  const proven = provenLabel(incident);
  return h("p", { class: "kicker" },
    h("span", { class: "event-class", "data-class": cls }, markShape(known, cls, null), CLASS_HEADINGS[cls]),
    h("span", { class: "visually-hidden" }, ", "),
    h("span", { class: "code" }, detectorLabel(incident)),
    proven ? h("span", { class: "proven-label" }, proven) : null);
}

/** @param {Incident} incident @param {RunData} data */
function firstRank(incident, data) {
  for (const key of /** @type {const} */ (["group", "ranks"])) {
    if (Array.isArray(incident[key]) && typeof incident[key][0] === "number") return incident[key][0];
  }
  return data.ranks.length ? data.ranks[0].rank : 0;
}

/** @param {IncidentMount} kept @param {Zoom} zoom */
function drawHeat(kept, zoom) {
  const { heat } = kept;
  if (heat) return drawPart(kept, "router", () => heat.draw(zoom));
}

/** @param {Element} part */
function unavailableChart(part) {
  part.replaceChildren(h("p", { class: "no-series" }, "Chart unavailable. This step range cannot be plotted precisely."));
}

/** @param {HTMLElement} part @param {ChartState} state */
async function chart(part, state) {
  const { route, table, data, incident, cls, span, spec, rank, ribbon, ctx, kept } = state;
  if (spec.none !== undefined) {
    part.replaceChildren(h("p", { class: "no-series" }, spec.none));
    if (kept.heat) {
      await drawHeat(kept, kept.zoom);
    }
    return;
  }
  if (!table) return;
  const head = h("div", { class: "chart-head" }, h("h2", { class: "label" }, breakable(spec.label), h("span", { class: "soft small" }, " rank " + rank)));
  const reset = h("button", { type: "button", class: "quiet-button" }, "Reset");
  const holder = h("div", { class: "chart" });
  const note = h("p", { class: "chart-note" });
  const summary = table.querySelector("summary");
  const values = /** @type {Element} */ (table.querySelector(".point-values"));
  part.replaceChildren(head, holder, note);
  /** @param {Zoom} zoom */
  const drawWith = async (zoom) => {
    const heatDrawn = kept.heat ? drawHeat(kept, zoom) : null;
    reset.hidden = !zoom;
    if (zoom && !head.contains(reset)) head.append(reset);
    const range = zoom ? { first: zoom.from, last: zoom.to } : { first: data.first, last: data.last };
    dropPlot(kept);
    values.replaceChildren(h("p", { class: "small soft", role: "status" }, "No values to show for " + stepText(range.first, range.last) + "."));
    kept.points = null;
    table.hidden = !table.open && document.activeElement !== summary;
    note.replaceChildren();
    holder.removeAttribute("aria-label");
    holder.setAttribute("role", "status");
    loading(holder, "Reading " + stepText(range.first, range.last) + " …");
    await drawPart(kept, "series", (current, signal) => drawPoints(range, zoom, current, signal));
    await heatDrawn;
  };
  /** @type {() => boolean} */
  let active;
  /** @param {StepRange} range @param {Zoom} zoom @param {()=>boolean} current @param {AbortSignal} signal */
  const drawPoints = async (range, zoom, current, signal) => {
    active = current;
    const width = holder.clientWidth || 800;
    const query = seriesQuery(spec, { from: range.first, to: range.last + 1, points: Math.max(50, Math.min(2000, Math.round(width))) });
    /** @type {SeriesPage} */
    let series;
    try {
      series = await read(queryPath(apiPath("runs", route.run, "ranks", rank, "series"), query), { signal });
    } catch (caught) {
      if (!current()) return;
      /** @type {ReadProblem} */
      const error = caught && typeof caught === "object" ? caught : {};
      holder.replaceChildren(h("div", { class: "error" }, h("p", null, h("span", { class: "code" }, error.path || "the series"),
        " " + (error.status ? "answered " + error.status + (error.code ? " (" + error.code + ")" : "") : "did not answer") + "."),
        error.message ? h("p", { class: "soft" }, error.message) : null));
      return error;
    }
    if (!current()) return;
    const points = Array.isArray(series.points) ? series.points : [];
    if (!preciseExtent(range, points)) return unavailableChart(holder);
    const gap = seriesGap(incident, points, range, rank);
    if (gap) {
      holder.replaceChildren(h("p", { class: "no-series" }, gap));
      return;
    }
    table.hidden = false;
    holder.setAttribute("role", "img");
    holder.setAttribute("aria-label", spec.label + ", " + plural(points.length, "point", "points") + " over " + stepText(range.first, range.last) + "; the table below gives them.");
    const trace = ["grad_norm", "clip_grad_norm", "param_grad"].includes(spec.kind) ? "--gradient" :
      spec.kind === "lr" ? "--rate" : undefined;
    kept.plot = drawChart(holder, { points, range, extent: { first: data.first, last: data.last }, span, cls, rule: spec.rule,
      step: incident.step, onZoom: (from, to) => {
        if (!current()) return;
        kept.zoom = { from, to };
        ribbon(kept.zoom);
        drawWith(kept.zoom);
      } }, trace);
    note.replaceChildren(noteWords(series, spec, span, range, data, zoom).join(""));
    kept.points = pointsTable(values, points, spec.label);
    if (ctx.inspect) kept.unlink = inspectSeries({ ...state, spec, ctx: /** @type {IncidentChart["ctx"]} */ (ctx) }, range, series, holder, head, kept.points, async (next) => {
      if (!current()) return;
      kept.zoom = next;
      ribbon(next);
      await drawWith(next);
      if (ctx.current() && document.activeElement === document.body) holder.focus();
    });
    if (zoom) part.querySelector(".step-controls")?.append(reset);
    if (table.open && ctx.place?.points) kept.points.scrollTop = ctx.place.points;
  };
  on(reset, "click", () => {
    if (!active() || reset.hidden) return;
    kept.zoom = null;
    ribbon(null);
    drawWith(null);
  });
  await drawWith(kept.zoom);
}

/**
 * @param {SeriesPage} series
 * @param {IncidentChart["spec"]} spec
 * @param {StepRange} span
 * @param {StepRange} range
 * @param {StepRange} data
 * @param {Zoom} zoom
 */
function noteWords(series, spec, span, range, data, zoom) {
  const words = [incidentMarks(span, data, range)];
  if (spec.rule) words.push(" Dashed " + spec.rule.label + " " + formatNumber(spec.rule.value) + ".");
  if (series.downsampled) {
    words.push(" " + plural(series.points.length, "point", "points") + " of " + formatStep(series.of) +
      ": each bucket keeps its lowest and highest value, so a spike is not lost.");
  }
  words.push(zoom ? " Showing " + stepText(zoom.from, zoom.to) + "." : " Drag to zoom.");
  return [words.join("")];
}

/** @param {Element} values @param {ChartPoint[]} points @param {string} label */
function pointsTable(values, points, label) {
  const body = h("tbody", null, points.map((point) =>
    h("tr", null, h("td", { class: "num-cell" }, h("button", { type: "button", class: "point-action", id: "step-" + point[0],
      "data-step": point[0], "aria-label": "Pin step " + formatStep(point[0]) }, formatStep(point[0]))), h("td", { class: "num-cell" }, seriesValue(point[1])))));
  const table = h("div", { class: "points-table" }, h("table", { class: "plain", "aria-label": label },
    h("thead", null, h("tr", null, h("th", { class: "num-cell", scope: "col" }, "Step"), h("th", { class: "num-cell", scope: "col" }, "Value"))), body));
  values.replaceChildren(table);
  return table;
}

/** @param {Incident} incident */
function atStep(incident) {
  return h("section", { class: "part", "aria-labelledby": "at-step-head" },
    h("h2", { id: "at-step-head" }, "At step " + formatStep(incident.step)),
    h("div", { class: "at-step" }, h("p", { class: "soft" }, "Reading the scalars logged at this step ...")));
}

/**
 * @param {HTMLElement} target
 * @param {string} run
 * @param {number} rank
 * @param {Incident} incident
 * @param {number} step
 * @param {boolean} needsGradientRow
 * @param {()=>boolean} current
 * @param {AbortSignal} signal
 */
async function fillScalars(target, run, rank, incident, step, needsGradientRow, current, signal) {
  const place = target.querySelector(".at-step");
  const reported = incident.scalars && typeof incident.scalars === "object" ? incident.scalars : {};
  let logged = {};
  /** @type {ReadProblem | null} */
  let failure = null;
  let row = null;
  try {
    const columns = needsGradientRow ? "scalars,clip_grad_norm" : "scalars";
    /** @type {RowsPage | null} */
    const page = await read(queryPath(apiPath("runs", run, "ranks", rank, "rows"),
      "columns=" + columns + "&page_size=1&from_step=" + step + "&to_step=" + (step + 1)), { missing: true, signal });
    row = incidentRow(page, run, rank, ownAttempt(incident), step);
    if (row && row.scalars && typeof row.scalars === "object") logged = row.scalars;
  } catch (error) {
    failure = error && typeof error === "object" ? error : {};
  }
  const scalars = scalarRows(logged, reported);
  if (!current() || !place?.isConnected) return {};
  if (!scalars.length) {
    if (failure) {
      place.replaceChildren(h("p", { class: "soft prose" }, "The scalars at step " + formatStep(step) + " on rank " + rank + " could not be read (" +
        (failure.path || "the read") + (failure.status ? " answered " + failure.status : " had no answer") + ")."));
      return { failure };
    }
    place.replaceChildren(h("p", { class: "soft prose" }, noScalarSentence(step, rank, row)));
    return { row };
  }
  const medians = scalars.some((scalar) => scalar.before !== "");
  place.replaceChildren(h("table", { class: "plain" },
    h("thead", null, h("tr", null, h("th", { scope: "col" }, "Scalar"), h("th", { scope: "col", class: "num-cell" }, "At step " + formatStep(step)),
      medians ? h("th", { scope: "col", class: "num-cell" }, "Median before") : null)),
    h("tbody", null, scalars.map((scalar) => h("tr", null, h("td", { class: "code" }, evidencePreview(scalar.name)), h("td", { class: "num-cell" }, scalar.value),
      medians ? h("td", { class: "num-cell" }, scalar.before) : null)))));
  return { row, failure };
}

/** @param {string} line @param {number} section @param {number} at */
function guidanceLine(line, section, at) {
  const text = Array.from(line);
  if (text.length <= 160) return h("li", null, line);
  const preview = text.slice(0, 160).join("");
  const space = preview.lastIndexOf(" ");
  const head = space > 100 ? preview.slice(0, space) : preview;
  return h("li", null, h("details", { class: "guidance-line", "data-fold": "qualification-" + section + "-" + at }, h("summary", null, head), line.slice(head.length)));
}

/** @param {Incident} incident */
export function guidancePart(incident, { sentence, lead, parts } = guidanceView(incident)) {
  return h("section", { class: "part guidance", "aria-labelledby": "guidance-head" }, h("h2", { id: "guidance-head" }, "Guidance from the report"),
    sentence ? h("p", { class: "soft prose" }, sentence) : null,
    lead ? h("p", { class: "prose" }, h("strong", null, lead)) : null,
    parts.map(({ heading, lines, more }, section) => [h("h3", null, heading), h("ul", { class: "guidance-lines" }, lines.map((line, at) => guidanceLine(line, section, at))),
      more ? h("details", { class: "guidance-more", "data-fold": "guidance " + heading }, h("summary", null, more.summary),
        h("ul", { class: "guidance-lines" }, more.lines.map((line, at) => guidanceLine(line, section, lines.length + at)))) : null]));
}

/** @param {Element} section @param {Incident} incident @param {RunData} data @param {Stale|null} stale */
export function coveragePart(section, incident, data, stale) {
  const { heading, lines, current } = coverageNow({ incident, ranks: data.ranks, status: data.status, omitted: data.summary.ranks_omitted, old: data.old, stale, now: Date.now() });
  const list = h("ul", { class: "guidance-lines" }, lines.map((line) => h("li", null, line)));
  const title = h("h2", { id: "coverage-now-head", tabindex: "-1" }, heading);
  const prior = section.querySelector(".coverage-source");
  if (current) {
    const label = "Rank " + current.rank + " · Current through step " + formatStep(current.through);
    if (prior) {
      const summary = prior.querySelector("summary");
      if (summary) summary.textContent = label;
      prior.querySelector("ul")?.replaceChildren(...Array.from(list.children));
    } else section.replaceChildren(title, h("details", { class: "coverage-source", "data-fold": "coverage-source" },
      h("summary", null, label), list));
  } else {
    const focused = prior?.contains(document.activeElement);
    section.replaceChildren(title, list);
    if (focused) title.focus({ preventScroll: true });
  }
  return section;
}

const LEFT_OUT = new Set(["kind", "class", "sentence", "scalars", "guidance"]);

/** @param {Incident} incident @param {JoinedRank[]} ranks */
export function fieldsPart(incident, ranks) {
  const { text, facts, record: rest } = batchDisplay(incident, ranks);
  const projected = displayIncident(rest);
  const record = { ...projected, batch: facts };
  const list = h("dl", { class: "fields" });
  if (text) list.append(h("dt", null, "Batch"), h("dd", null, text));
  for (const [key, value] of Object.entries(record)) {
    if (key === "batch") continue;
    if (LEFT_OUT.has(key) || (key === "proven" && provenLabel(incident))) continue;
    const label = relatedLabel(projected, key) ?? recordLabel(projected.kind, key);
    list.append(h("dt", null, label), h("dd", null, valueOf(value, 0, key)));
  }
  const raw = h("details", { class: "raw", "data-fold": "raw" }, h("summary", null, "Show safe fields as JSON"),
    h("pre", { class: "raw-json" }, JSON.stringify(record, null, 2)));
  return h("section", { class: "part", "aria-labelledby": "record-head" }, h("h2", { id: "record-head" }, "The record"), list, raw);
}

/** @param {unknown} value @param {number} depth @param {string} field @returns {import("../dom.js").Child} */
function valueOf(value, depth, field) {
  if (value === null || value === undefined) return h("span", { class: "soft" }, "none");
  if (typeof value === "number") return h("span", { class: "num" }, recordNumber(field, value));
  if (typeof value === "boolean") return value ? "yes" : "no";
  if (typeof value === "string") return h("span", { class: /[._]/.test(value) && !/\s/.test(value) ? "code" : null }, value);
  if (Array.isArray(value)) {
    if (!value.length) return h("span", { class: "soft" }, "none");
    if (value.every((item) => item === null || typeof item !== "object")) {
      const shown = value.slice(0, LIST_CAP).map((item) => (typeof item === "number" ? recordNumber(field, item) : String(item)));
      return h("span", { class: value.some((item) => typeof item === "string") ? "code" : "num" }, shown.join(", "),
        value.length > LIST_CAP ? h("span", { class: "list-more" }, " and " + plural(value.length - LIST_CAP, "more", "more")) : null);
    }
    if (depth < 1 && value.every((item) => item && typeof item === "object" && !Array.isArray(item))) return objectTable(value);
  }
  if (typeof value === "object" && depth < 2 && !Array.isArray(value)) {
    const inner = h("dl", { class: "fields" });
    const entries = Object.entries(value);
    for (const [key, item] of entries.slice(0, LIST_CAP)) {
      const valueField = /^\d+$/.test(key) || fieldRole(field) === "namedValues" ? field : key;
      inner.append(h("dt", null, breakable(entryLabel(field, key))), h("dd", null, valueOf(item, depth + 1, valueField)));
    }
    return [inner, leftOut(moreText(entries.length, LIST_CAP, "more", "more"))];
  }
  return h("span", { class: "code" }, JSON.stringify(value));
}

/** @param {string|null} text */
function leftOut(text) {
  return text ? h("p", { class: "list-more small" }, text) : null;
}

/** @param {Record<string,unknown>[]} rows */
function objectTable(rows) {
  const fields = [...new Set(rows.flatMap((row) => Object.keys(row)))];
  const columns = fields.slice(0, LIST_CAP);
  /** @param {unknown} value @param {string} column */
  const cell = (value, column) => {
    if (typeof value === "number") return h("td", { class: "num-cell" }, recordNumber(column, value));
    if (value === null || value === undefined) return h("td", null, "");
    if (typeof value === "object" && fieldRole(column) === "namedValues") {
      return h("td", { class: "code" }, Object.entries(value).map(([name, n]) => name + " " + n).join(", "));
    }
    if (typeof value === "object") return h("td", { class: "code" }, JSON.stringify(value));
    return h("td", { class: "code" }, String(value));
  };
  const table = h("table", { class: "plain" },
    h("thead", null, h("tr", null, columns.map((column) => h("th", { scope: "col" }, fieldLabel(column))))),
    h("tbody", null, rows.slice(0, LIST_CAP).map((row) => h("tr", null, columns.map((column) => cell(row[column], column))))));
  return h("div", { class: "object-table" }, table,
    leftOut(moreText(rows.length, LIST_CAP, "more row", "more rows")), leftOut(moreText(fields.length, LIST_CAP, "more column", "more columns")));
}


/** @param {HTMLElement} target @param {RunData & StepRange} data @param {number} index @param {Zoom} zoom */
function incidentRibbon(target, data, index, zoom) {
  const holder = /** @type {HTMLElement | null} */ (target.querySelector(".ribbon-holder"));
  if (holder) drawRibbon(holder, {
    run: data.runId, first: data.first, last: data.last, judged: ribbonJudged(data),
    incidents: data.incidents.map(displayIncident), keys: incidentKeys(data.incidents), emphasis: index, caption: ribbonCaption(target, data), zoom });
}

/** @param {HTMLElement} target @param {Stale} info */
export function stale(target, info) {
  const lastDrawn = mount?.lastDrawn;
  if (!lastDrawn) return;
  const known = lastKnown(info, Date.now());
  const disputed = !!mount?.ctx.place?.disputed;
  if (mount) {
    mount.stale = info;
    target.querySelector(".incident-magnitude")?.remove();
    target.querySelector(".related-coverage")?.replaceChildren();
    mount.stopPanel?.(!disputed && !info.reportChanged);
    if (disputed || info.reportChanged) {
      lastDrawn.withdrawGuidance?.();
      mount.stopPanel = undefined;
      mount.panel = undefined;
    }
    // A part read still out, or made again, would draw what it reads as fresh: it is let go, and the shell's next good read draws the view whole.
    cancelParts(mount, disputed);
    if (disputed) {
      const active = document.activeElement;
      const buttons = /** @type {NodeListOf<HTMLButtonElement>} */ (target.querySelectorAll(".chart-part button"));
      if (target.querySelector(".series-part")?.contains(active) || Array.from(buttons).some(button => button === active)) {
        const points = target.querySelector("details.points");
        const summary = points?.contains(active) && points.querySelector("summary");
        const evidence = /** @type {HTMLElement | null} */ (target.querySelector(".chart-part"));
        (summary || evidence)?.focus();
      }
      mount.unlink?.();
      mount.unlink = null;
      for (const button of buttons) button.disabled = true;
    }
    const group = /** @type {HTMLElement | null} */ (target.querySelector(".spike-steps"));
    if (group?.contains(document.activeElement)) group.focus();
    for (const button of /** @type {NodeListOf<HTMLButtonElement>} */ (target.querySelectorAll(".spike-steps button"))) button.disabled = true;
    const status = target.querySelector(".spike-steps .small");
    if (status) status.textContent = "Waiting for a current report.";
  }
  const now = target.querySelector(".coverage-now");
  if (now && lastDrawn.incident) {
    coveragePart(now, lastDrawn.incident, lastDrawn.data, info);
    refreshWatcher(target, lastDrawn.incident, { ...lastDrawn.data, old: true });
  }
  if (mount && disputed && preciseExtent(lastDrawn.data)) {
    const pending = { ...lastDrawn.data, judged: null };
    incidentRibbon(target, pending, pending.incidents.indexOf(lastDrawn.incident), mount.zoom);
  } else if (target.querySelector(".ribbon-caption")) ribbonCaption(target, lastDrawn.data, known);
  if (mount && mount.heat) mount.heat.stale(known);
  for (const note of target.querySelectorAll(".chart-note")) {
    if (!note.hasAttribute("data-fresh")) note.setAttribute("data-fresh", note.textContent);
    note.replaceChildren(known.lead(note.getAttribute("data-fresh") ?? ""));
  }
  markLastKnown(target);
  for (const line of target.querySelectorAll(".freshness")) drawFreshness(line, Object.assign({ failing: true, reportChanged: disputed }, info));
}
