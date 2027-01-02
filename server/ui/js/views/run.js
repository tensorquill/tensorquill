import { command, h, incidentHref, on, s, SHAPE_WORDS } from "../dom.js";
import {
  AREAS, areaEvidence, batchDisplay, checkedShapes, clearStanding, classOf, CLASSES, kindWords, notCheckedSections, findingLead, formatStep, groupNotChecked, incidentKey, incidentKeys, incidentRows, incidentsNote, incidentSentence,
  incidentSpan, liveCoverage, judgedFact, LIVENESS_KINDS, locate, locationText, notStoredLines, plural, provenLabel, raisedLines, rankCount, rankText, ribbonCaptionText, routeHash, serverLines,
  notchWords, runLabel, storedFact, thresholdLines, unwatchedLine, utcText, judgeHint, judgedRanks, lastKnown, ribbonJudged, reportsReadNote, resumeNotches, captionLastKnown,
} from "../logic.js";
import { captureSignature, incidentSignature, incidentStepLabel } from "../logic/incidents.js";
import { displayIncident } from "../logic/register.js";
import { batchDisclosure, confirmedRows, incidentNorm, observationNotes, overviewFrame, overviewSignature, overviewVerdict } from "../logic/overview-report.js";
import { enterOverview, leaveOverview, recentCharts, recentView, refreshReadings, reportView } from "./overview.js";
import { serviceHealth, serviceSignature } from "../logic/service-health.js";
import { declaredPreflight, runCaptures } from "../logic/capture.js";
import { capturePanel, table } from "./local.js";
import { detectorIds, detectorOverview, registerView } from "./register.js";
import { drawRibbon } from "../ribbon.js";
import { listenReads, loadRun, withReads } from "../run-data.js";
import { breakable, capital, drawFreshness, failed, freshness, loading, markLastKnown, markShape, readsOn, unchanged } from "./common.js";
import { recoveryPanel } from "./recovery.js";
import { trainingPanel } from "./training.js";
import { chartGrid } from "./grid.js";
import { metricCatalog } from "./catalog.js";
import { modelParameters } from "./parameters.js";
import { modelExperts } from "./experts.js";
import { modelProbes } from "./probes.js";
import { chartQueue } from "../grid-data.js";
import { ReadFailure } from "../api.js";

/** @import { MeasurementRequest } from "../../../types/measurements" */

/** @type {WeakMap<HTMLElement, ReturnType<typeof modelPanels>>} */
const models = new WeakMap();
/** @import { AreaRoute, Context, RunData, Stale, WorkspaceContext } from "../../../types/app" */
/** @import { CheckParts, Incident } from "../../../types/evidence" */
/** @typedef {ReturnType<typeof lastKnown>} Known */
/** @typedef {{ grid: ReturnType<typeof chartGrid>, catalog: ReturnType<typeof metricCatalog> }} Panels */

/** @type {WeakMap<HTMLElement, Panels>} */
const catalogs = new WeakMap();
/** @type {WeakMap<HTMLElement, ReturnType<typeof trainingPanel>>} */
const training = new WeakMap();
/** @type {WeakMap<HTMLElement, ReturnType<typeof recoveryPanel>>} */
const recovery = new WeakMap();
/** @typedef {{filter: import("../../../types/register").DetectorFilter, selected?: Incident, local?: import("../../../types/local").LocalState}} RegisterState */
/** @type {WeakMap<HTMLElement, RegisterState>} */
const registers = new WeakMap();
/** @type {WeakMap<HTMLElement, import("../../../types/local").LocalState>} */
const supplied = new WeakMap();
/** @type {WeakMap<Element, {scope: string, page?: number}>} */
const servicePages = new WeakMap();
/** @type {WeakMap<object, number>} */
const serviceFiles = new WeakMap();
let nextFile = 0;
const FIRST_ROWS = 10;
/** @type {Set<string>} */
const opened = new Set();

/** @param {string} run @param {WorkspaceContext} ctx @param {MeasurementRequest} [request] */
export function modelPanels(run, ctx, request) {
  const queue = chartQueue();
  const read = request ?? queue;
  /** @type {string | null} */
  let generation = null;
  /** @type {RunData["ranks"] | undefined} */
  let ranks;
  let bracket = false;
  // Catalog, continuation and record reads all speak for the same run.
  // Only the reader that saw the change may finish its current request.
  /** @param {"parameters"|"probes"|"experts"} source @param {string|null} next */
  function observe(source, next) {
    if (next && generation === next) return;
    const previous = generation;
    generation = next;
    if (previous || !next) {
      bracket = false;
      ranks = undefined;
      queue.clear();
      parameters.revoke(source !== "parameters");
      probes.revoke(source !== "probes");
      experts.revoke(source !== "experts");
    }
    const { pin, preview } = ctx.inspect.current();
    if ([pin, preview].some((point) => point?.generation && !point.stale && point.generation !== next)) {
      ctx.inspect.choose("invalidate");
    }
  }
  /** @param {"parameters"|"probes"|"experts"} source @returns {MeasurementRequest} */
  function reader(source) {
    return async (path, options) => {
      try {
        const page = await read(path, options);
        if (options.signal.aborted || !ctx.current()) return;
        if (page?.generation) observe(source, page.generation);
        return page;
      } catch (error) {
        if (options.signal.aborted || !ctx.current()) return;
        if (error instanceof ReadFailure && error.status === 409) observe(source, null);
        throw error;
      }
    };
  }
  const experts = modelExperts(run, ctx, reader("experts"));
  const probes = modelProbes(run, ctx, reader("probes"));
  const parameters = modelParameters(run, ctx, reader("parameters"));
  ctx.onTeardown(queue.clear);
  return { probes, parameters, experts,
    async begin() {
      probes.begin();
      experts.begin();
      bracket = Boolean(await parameters.begin());
    },
    /** @param {RunData} data */
    refresh(data) {
      ranks = bracket ? data.ranks : undefined;
      return Promise.all([experts.refresh(data, bracket ? generation : null),
        probes.refresh(bracket ? data : { ...data, reports: [] }), parameters.refresh(data)]);
    },
    /** @param {RunData} data */
    reports(data) {
      if (ranks && ranks === data.ranks) return Promise.all([experts.reports(data), probes.reports(data), parameters.reports(data)]);
    },
    stale() {
      experts.stale();
      probes.stale();
      parameters.stale();
    },
  };
}

/** @param {HTMLElement} target @param {AreaRoute} route @param {WorkspaceContext} ctx @param {boolean} again */
export async function render(target, route, ctx, again) {
  ctx.crumbs([{ text: "Runs", href: "#/runs" }, { text: route.run, code: true, title: route.run }]);
  if (!again && !target.childElementCount) loading(target, "Reading run " + route.run + " ...");
  follow(target, route, ctx);
  if (route.view === "model") {
    if (!models.has(target)) models.set(target, modelPanels(route.run, ctx));
    await models.get(target)?.begin();
    if (!ctx.current()) return;
  }
  training.get(target)?.begin();
  let data;
  try {
    data = await loadRun(route.run, { attempts: true, current: ctx.current, signal: ctx.signal,
      retention: route.view === "curves", selectedRank: ctx.inspect?.current().pin?.rank });
  } catch (error) {
    if (ctx.current() && !again) failed(target, "Run " + route.run + " could not be read.", error);
    ctx.failedRead(error);
    return;
  }
  if (!ctx.current() || !data) return;
  syncWorkspace(target, route, ctx, data);
  models.get(target)?.refresh(data);
  if (route.view === "curves") {
    if (!catalogs.has(target)) {
      const grid = chartGrid(route.run, ctx);
      const catalog = metricCatalog(route.run, ctx, grid.accept, grid.request);
      catalogs.set(target, { grid, catalog });
    }
    const { grid, catalog } = /** @type {Panels} */ (catalogs.get(target));
    grid.update(data);
    catalog.refresh();
  }
  if (route.view === "curves" || route.view === "data") {
    if (!training.has(target)) training.set(target, trainingPanel(route.run, route.view, ctx, catalogs.get(target)?.grid.request));
    training.get(target)?.refresh(data);
  }
  if (route.view === "data") {
    if (!recovery.has(target)) recovery.set(target, recoveryPanel(route.run, ctx));
    recovery.get(target)?.refresh();
  }
  data.readsOn = data.capture.retry || readsOn(route.run, data.summary.state, data.status, data.ranks, again, data.pending);
  if (route.view === "run") refreshReadings(target, data, ctx);
  if (again && unchanged(target, "run/" + route.run, signature(data, route.view))) {
    if (lastDrawn?.target === target) lastDrawn.data = data;
    ctx.read(data.readsOn, undefined, data.readAt);
    return;
  }
  if (!again) unchanged(target, "run/" + route.run, signature(data, route.view));
  ctx.redraw(() => draw(target, data, route, null, again ? null : ctx.place?.disclosed, again ? undefined : ctx.place?.service, again ? undefined : ctx.place?.preview));
  ctx.read(data.readsOn, undefined, data.readAt);
}

/** @type {{target: HTMLElement, data: RunData, route: AreaRoute, stale: Stale | null, signature: string} | null} */
let lastDrawn = null;
/** @type {WeakSet<Context>} */
const following = new WeakSet();

/** @param {HTMLElement} target @param {AreaRoute} route @param {Context} ctx */
function follow(target, route, ctx) {
  if (following.has(ctx)) return;
  following.add(ctx);
  if (route.view === "incidents" || route.view === "run") {
    const state = route.view === "incidents" ? registerState(target, ctx.place?.detectors) : null;
    if (ctx.place && state) ctx.place.detectors = state.filter;
    if (state) {
      const links = ".ribbon a, .detector-event";
      /** @param {Event} event */
      const highlight = event => {
        const source = event.target instanceof Element && event.target.closest(links);
        if (!source) return;
        const active = event.type === "focusin" || event.type === "pointerover";
        for (const link of target.querySelectorAll(links)) {
          link.toggleAttribute("data-linked", active && link.getAttribute("href") === source.getAttribute("href"));
        }
      };
      on(target, "pointerover", highlight);
      on(target, "pointerout", highlight);
      on(target, "focusin", highlight);
      on(target, "focusout", highlight);
    }
    ctx.onLocal?.(local => {
      if (state) state.local = local;
      else supplied.set(target, local);
      const last = lastDrawn;
      if (last?.target !== target) return;
      const update = () => draw(target, last.data, route, last.stale);
      if (ctx.current()) ctx.redraw(update);
      else update(); // pagehide must release supplied results even after the reader is suspended.
    });
  }
  if (route.view === "run" && ctx.place) {
    enterOverview(target, ctx.place);
    /** @type {Context["place"]["focus"]} */
    let focused;
    on(target, "focusin", e => {
      const node = e.target;
      focused = node instanceof HTMLElement && node.id && (node.closest(".service-health") || node.closest(".overview-report"))
        ? { id: node.id, tag: node.tagName.toLowerCase(), href: null, cls: null } : null;
    });
    ctx.onTeardown(() => {
      if (focused?.id?.startsWith("report-") && document.activeElement?.closest(".areas")) ctx.place.focus = focused;
      ctx.place.service = new Map();
      for (const fold of target.querySelectorAll(".service-health details")) {
        const controls = servicePages.get(fold);
        const scroll = fold.querySelector(".local-scroll");
        if (!controls || !scroll) continue;
        ctx.place.service.set(controls.scope, { page: controls.page ?? 0, scrollLeft: scroll.scrollLeft, scrollTop: scroll.scrollTop });
        if (focused?.id?.startsWith(controls.scope + "-") && document.activeElement?.closest(".areas")) ctx.place.focus = focused;
      }
    });
  }
  ctx.onTeardown(() => {
    leaveOverview(target, ctx.place);
    if (lastDrawn?.target === target) lastDrawn = null;
  });
  ctx.onTeardown(listenReads(route.run, () => {
    if (!ctx.current() || !lastDrawn || lastDrawn.target !== target || lastDrawn.data.runId !== route.run || lastDrawn.stale) return;
    const data = withReads(lastDrawn.data);
    models.get(target)?.reports(data);
    training.get(target)?.reports(data);
    if (JSON.stringify(signature(data, route.view)) === lastDrawn.signature) return;
    const restart = !data.readsOn && data.pending && readsOn(route.run, data.summary.state, data.status, data.ranks, true, data.pending);
    if (restart) data.readsOn = true;
    const stale = lastDrawn.stale;
    ctx.redraw(() => {
      syncWorkspace(target, route, ctx, data);
      draw(target, data, route, stale);
    });
    if (restart) ctx.read(true, undefined, data.readAt);
  }, /** @param {unknown} error */ (error) => ctx.failedDraw(error)));
}

/** @param {HTMLElement} target @param {AreaRoute} route @param {Context} ctx @param {RunData} data */
function syncWorkspace(target, route, ctx, data) {
  const workspace = ctx.workspace?.(data);
  if (route.view === "incidents") registerState(target).selected = data.incidents[workspace?.index ?? -1];
}

/** @param {HTMLElement} target @param {RegisterState["filter"]} [filter] @returns {RegisterState} */
function registerState(target, filter = {}) {
  const state = registers.get(target) ?? { filter };
  registers.set(target, state);
  return state;
}

/** @param {HTMLElement} target @param {RunData} data @param {AreaRoute} route @param {Stale | null} stale @param {Set<string | null> | null} [restored] @param {Context["place"]["service"]} [saved] @param {Context["place"]["preview"]} [returned] */
export function draw(target, data, route, stale, restored, saved, returned) {
  const known = lastKnown(stale, Date.now());
  if (known.stale) models.get(target)?.stale();
  catalogs.get(target)?.grid.update(known.stale ? { ...data, old: true } : data);
  if (known.stale) training.get(target)?.stale();
  if (known.stale) recovery.get(target)?.stale();
  const live = known.live(liveCoverage(data));
  /** @type {Set<string | null>} */
  const expanded = new Set(restored);
  let focusedReason;
  for (const fold of /** @type {NodeListOf<HTMLDetailsElement>} */ (target.querySelectorAll("details[data-fold]"))) {
    if (fold.open) expanded.add(fold.getAttribute("data-fold"));
    if (fold.classList.contains("coverage-reason") && fold.contains(document.activeElement)) focusedReason = fold.getAttribute("data-fold");
  }
  const panel = models.get(target);
  const restore = panel?.parameters.keepScroll();
  const restoreHistory = recovery.get(target)?.keepPosition();
  const service = route.view === "run" ? serviceView(target, serviceHealth(data, known.stale, supplied.get(target)), expanded, saved) : null;
  const content = build(target, data, route, live, known, expanded, catalogs.get(target), panel, training.get(target), recovery.get(target)?.element, route.view === "incidents" ? registerState(target) : undefined, service?.sections);
  const showIds = target.querySelector(".detector-ids input:checked");
  const preview = target.querySelector(".overview-report pre");
  const position = preview ? { scrollTop: preview.scrollTop, scrollLeft: preview.scrollLeft } : returned;
  target.replaceChildren(...content);
  if (showIds) {
    const ids = /** @type {HTMLInputElement | null} */ (target.querySelector(".detector-ids input"));
    if (ids) ids.checked = true;
  }
  if (focusedReason) {
    const fold = Array.from(target.querySelectorAll("details.coverage-reason")).find(item => item.getAttribute("data-fold") === focusedReason);
    const focus = fold?.querySelector("summary") ?? /** @type {HTMLElement | null} */ (target.querySelector(".checked-head"));
    focus?.focus({ preventScroll: true });
  }
  if (position) {
    const next = target.querySelector(".overview-report pre");
    if (next) { next.scrollTop = position.scrollTop; next.scrollLeft = position.scrollLeft; }
  }
  service?.restore();
  restore?.();
  if (typeof data.readAt === "number") {
    for (const line of target.querySelectorAll(".freshness")) {
      line.setAttribute("data-read-ms", String(data.readAt));
      drawFreshness(line, known.stale ? Object.assign({ failing: true }, known.info) : null);
    }
  }
  const holder = /** @type {HTMLElement | null} */ (target.querySelector(".ribbon-holder"));
  if (holder) {
    const range = /** @type {RunData & { first: number, last: number }} */ (data);
    const selected = registers.get(target)?.selected;
    drawRibbon(holder, { run: route.run, first: range.first, last: range.last, judged: ribbonJudged(range),
      incidents: data.incidents.map(displayIncident), keys: incidentKeys(data.incidents), emphasis: selected ? data.incidents.indexOf(selected) : null, caption: ribbonCaption(target, data, known),
      notches: resumeNotches(data.attempts), say: known.fact });
  }
  restoreHistory?.();
  if (known.stale) markLastKnown(target);
  lastDrawn = { target, data, route, stale, signature: JSON.stringify(signature(data, route.view)) };
}

/** @param {HTMLElement} target @param {ReturnType<typeof serviceHealth>} model @param {Set<string | null>} expanded @param {Context["place"]["service"]} [saved] */
function serviceView(target, model, expanded, saved) {
  // A replacement file may have exactly the same table titles and report revision.
  const subject = supplied.get(target)?.subject;
  if (subject && !serviceFiles.has(subject)) serviceFiles.set(subject, ++nextFile);
  const file = subject && serviceFiles.get(subject);
  const prior = new Map(Array.from(/** @type {NodeListOf<HTMLDetailsElement>} */ (target.querySelectorAll(".service-health details")),
    fold => [fold.getAttribute("data-fold"), fold]));
  /** @type {Array<() => void>} */
  const positions = [];
  const sections = model.map(({ title, facts, tables }, index) => {
    const id = "service-" + index;
    return h("section", { class: "part service-health", "aria-labelledby": id }, h("h2", { id }, title),
      h("ul", null, facts.map(fact => h("li", null, fact))),
      tables.map(item => {
        const scope = "service-" + (index && file ? file + "-" : "") + item.title.toLowerCase().replace(/[^a-z0-9]+/g, "-");
        const old = prior.get(scope);
        const position = saved?.get(scope);
        const controls = (old && servicePages.get(old)) ?? { scope, page: position?.page };
        const fold = table(item, old?.open ?? expanded.has(scope), controls);
        fold.setAttribute("data-fold", scope);
        servicePages.set(fold, controls);
        const scroll = old?.querySelector(".local-scroll") ?? position;
        const next = fold.querySelector(".local-scroll");
        if (scroll && next) {
          const { scrollLeft, scrollTop } = scroll;
          positions.push(() => Object.assign(next, { scrollLeft, scrollTop }));
        }
        return fold;
      }));
  });
  return { sections, restore: () => positions.forEach(restore => restore()) };
}

/** @param {HTMLElement} target @param {Stale} info */
export function stale(target, info) {
  if (lastDrawn && lastDrawn.target === target) draw(target, lastDrawn.data, lastDrawn.route, info);
}

/** @param {RunData} data @param {AreaRoute["view"]} [view] */
export function signature(data, view) {
  const { status } = data;
  return [data.runId, data.summary.run_id, data.listed?.run_id, data.summary.state, data.progress, data.noSteps, data.first, data.last, data.storedRank, data.judged, data.incidents.map(incidentSignature),
    data.old, data.summary.world_size, data.summary.ranks_omitted,
    view === "model" && declaredPreflight(data),
    view === "curves" && data.earlierRetention,
    view === "run" && [serviceSignature(data), overviewSignature(data)],
    status && [status.run_id, status.summary, status.run_state, status.world_size, status.server_running, status.abandoned,
      status.missing_ranks, status.missing_ranks_omitted, status.cross_rank_unread, status.replica, status.ranks_compared, status.duplicate_batches,
      status.ranks?.map(rank => [rank.rank, rank.state, rank.attempt, rank.last_step, rank.severity, rank.stopped_as, rank.liveness,
        rank.liveness_reason, captureSignature(rank.capture_stopped), rank.attempt_without_steps, rank.ended])],
    data.reports.map(report => report && [report.run_id, report.rank, report.attempt, report.last_step, report.training_parts,
      report.steps, report.rebuilds, report.judge_revision, report.behind, report.history_changed, report.batch_plan,
      view === "model" && [report.passes, report.expert_parameters, report.training_diagnostics, report.integrity, report.numerical_health], view === "curves" && report.retention,
      report.loss_weighting, report.training_loss, report.checked, report.kind_checks, report.thresholds, report.not_checked,
      Array.isArray(report.incidents) ? report.incidents.map(incidentSignature) : report.incidents]),
    data.ranks.map((rank) => [rank.rank, rank.state, rank.last_step, rank.attempt, rank.report, captureSignature(rank.entry?.capture_stopped),
      rank.entry?.attempt, rank.entry?.last_step, rank.entry?.attempt_without_steps]), data.reading, data.attempts, data.attemptsReading,
    data.readsOn, data.pending, data.stepsChanged, raisedLines(data.status), notStoredLines(data.status), unwatchedLine(data.status, data.old), data.notRead];
}

/** @param {HTMLElement} target @param {RunData} data @param {AreaRoute} route @param {boolean} live @param {Known} known @param {Set<string | null>} expanded @param {Panels | undefined} catalog @param {ReturnType<typeof modelPanels> | undefined} model @param {ReturnType<typeof trainingPanel> | undefined} trainingView @param {HTMLDetailsElement | undefined} checkpoints
 * @param {RegisterState} [state] @param {HTMLElement[]} [service] */
function build(target, data, route, live, known, expanded, catalog, model, trainingView, checkpoints, state, service) {
  const local = state?.local ?? supplied.get(target);
  const { register, report } = overviewFrame(data, known.stale, local, route.view === "run");
  const { parts, pending } = register;
  /** @type {HTMLElement[]} */
  const out = [freshness(data.summary.state, live, "", known.stale ? known.info : null, data.readsOn)];
  const verdict = overviewVerdict(report, { incidents: data.incidents, noSteps: data.noSteps, parts, first: data.first, last: data.last, ranks: judgedRanks(data.ranks, data.reports),
    status: data.status, notRead: data.notRead, omitted: data.summary.ranks_omitted, reading: data.reading, old: data.old, pending });
  const heading = h("h1", { class: "headline" }, route.view === "run" ? "Overview" : AREAS[route.view]);
  out[0] = h("div", { class: "run-heading" }, heading, out[0]);
  if (route.view && route.view !== "run") {
    out.push(h("p", { class: "run-verdict" }, state && h("strong", null, "Run report · "), known.lead(verdict.lead)));
  } else {
    const item = report?.leadIndex == null ? undefined : data.incidents[report.leadIndex];
    if (item) {
      const href = LIVENESS_KINDS.includes(item.kind) ? routeHash({ view: "ranks", run: route.run }) : incidentHref(route.run, incidentKey(item));
      out.push(h("a", { class: "finding-lead", href }, markShape(known, classOf(item), null), report?.leadLabel, known.lead(findingLead(displayIncident(item)))));
    }
    out.push(h("p", { class: "verdict" }, known.lead(verdict.lead)));
  }
  if (verdict.second) out.push(h("p", { class: "verdict-next" }, verdict.second));
  const status = { status: data.status, ranks: data.ranks, shown: [verdict.lead, verdict.second], stopped: Boolean(verdict.standing.stopped),
    old: data.old, notRead: data.notRead };
  const extra = data.incidents.length ? observationNotes(status) : [];
  if (extra.length) out.push(h("details", { class: "observation-notes", "data-fold": "observation-notes", open: expanded.has("observation-notes") },
    h("summary", null, "Observation details"), extra.map(note => h("p", null, note))));
  out.push(h("div", { class: "run-finding" }, out.splice(1)));
  const hint = judgeHint(data.ranks, data.progress);
  if (hint && hint.command) out.push(h("div", { class: "commands" }, command(hint.text, "python -m tensorquill serve --ui <this server's flags>")));
  else if (hint) out.push(h("p", { class: "under-verdict small" }, hint.text));
  const notes = [...serverLines(status).filter(note => !extra.includes(note)),
    ...raisedLines(data.status), ...notStoredLines(data.status)].filter(Boolean);
  if (notes.length) out.push(h("div", { class: "under-verdict small" }, notes.map((note) => h("p", null, note))));
  const confirmed = report ? new Map(report.confirmed.map(i => [data.incidents[i], report.preClip.has(i)]))
    : state ? confirmedRows(data, register, known.stale) : undefined;
  const areas = areaParts({ ...data, pending }, route, known, expanded, parts, confirmed);
  if (report) {
    const checks = h("a", { class: "overview-coverage", href: routeHash({ view: "incidents", run: route.run }) },
      "Detector kinds checked", h("strong", null, report.checked ?? "—", h("span", null, " / ", report.total)),
      h("span", null, capital(report.state), " report"));
    out.push(h("div", { class: "overview-strip" }, recentView(target, data, known.stale), checks));
    out.push(...recentCharts(target));
    out.push(...areas.splice(0, 1));
  }
  if (catalog) out.push(catalog.grid.element);
  if (state) out.push(detectorOverview(register));
  const ribbon = data.progress !== null ? h("div", { class: "ribbon-wrap" }, h("div", { class: "ribbon-holder" }),
    h("p", { class: "ribbon-caption", "aria-live": "polite" })) : null;
  if (ribbon && !checkpoints) out.push(ribbon);
  if (route.view === "model" || route.view === "curves") {
    out.push(...runCaptures(data, route.view, known.stale).map(source => capturePanel(source, target, expanded)));
  }
  if (model) out.push(model.parameters.controls, model.parameters.element, model.probes.element, model.experts.element);
  if (trainingView) out.push(trainingView.element);
  if (checkpoints) out.push(checkpoints);
  if (ribbon && checkpoints) out.push(ribbon);
  if (catalog) out.push(catalog.catalog.element);
  if (state) {
    const details = h("div", null);
    checkNotes(details, parts, data, known);
    out.push(registerView(route.run, register, state.filter, details, state.selected, expanded));
  }
  if (report) out.push(reportView(target, route.run, report));
  if (service) out.push(...service);
  out.push(...areas);
  return out;
}



/** @param {RunData} data @param {AreaRoute} route @param {Known} known @param {Set<string | null>} expanded @param {CheckParts} parts @param {Map<Incident, boolean>} [confirmed] */
function areaParts(data, route, known, expanded, parts, confirmed) {
  const area = areaEvidence(route.view, data, parts);
  const out = [];
  if (area.scope) out.push(h("a", { class: "all-incidents", href: routeHash({ view: "incidents", run: route.run }) },
    data.progress === null ? "View all findings" : "View all findings on this timeline"));
  out.push(incidentsPart(data, route, known, expanded, area, confirmed));
  if (route.view === "data") {
    const resumes = resumeNotches(data.attempts);
    if (resumes.length) out.push(h("section", { class: "part" }, h("h2", null, "Attempt changes"),
      h("ul", null, resumes.map((entry) => h("li", null, known.fact(notchWords(entry)))))));
  }
  if (data.hasJudge && route.view !== "incidents" && route.view !== "curves" && area.checks) out.push(checkedPart(area.checks, data, known, expanded, route.view === "data"));
  if (!route.view || route.view === "run" || route.view === "data" || route.view === "curves") out.push(factsPart(data, route, known, parts));
  return out;
}

/** @param {HTMLElement} target @param {RunData} data @param {Known} [known] */
export function ribbonCaption(target, data, known) {
  const caption = target.querySelector(".ribbon-caption");
  if (!caption) return null;
  const resumes = data.attemptsReading ? { notches: resumeNotches(data.attempts), reading: data.attemptsReading } : null;
  const text = ribbonCaptionText({ first: data.first, ranks: judgedRanks(data.ranks, data.reports), stepsChanged: data.stepsChanged, judged: data.judged, last: /** @type {number} */ (data.last), incidents: data.incidents, omitted: data.summary.ranks_omitted, resumes });
  const words = captionLastKnown(text, known || lastKnown(null, 0));
  caption.textContent = words.caption;
  caption.setAttribute("data-rest", caption.textContent);
  const wrap = caption.parentNode;
  const old = wrap ? wrap.querySelector(".ribbon-age") : null;
  if (old) old.remove();
  if (wrap && words.age) wrap.append(h("p", { class: "ribbon-age soft small", "data-last-known": "" }, words.age));
  return caption;
}

/** @param {RunData} data @param {AreaRoute} route @param {Known} known @param {Set<string | null>} expanded @param {ReturnType<typeof areaEvidence>} area @param {Map<Incident, boolean>} [confirmed] */
function incidentsPart(data, route, known, expanded, area, confirmed) {
  const section = h("section", { class: "part", "aria-labelledby": "incidents-head" },
    h("h2", { id: "incidents-head" }, area.scope || (route.view === "incidents" ? "All server findings" : "Incidents"), h("span", { class: "count" }, formatStep(area.incidents.length))));
  const note = known.fact(area.scope ? area.note : incidentsNote({ noSteps: data.noSteps, ranks: judgedRanks(data.ranks, data.reports), count: data.incidents.length, omitted: data.summary.ranks_omitted, pending: data.pending }));
  if (note) section.append(h("p", { class: area.incidents.length ? "soft small prose" : "soft prose" }, note));
  if (!area.incidents.length) return section;
  const list = h("ol", { class: "rows" });
  const key = route.run;
  const rows = incidentRows(key, data.incidents, area.incidents);
  let shown = opened.has(key) ? rows.length : Math.min(FIRST_ROWS, rows.length);
  if (expanded.size) rows.forEach((row, index) => {
    if (expanded.has(row.key)) shown = Math.max(shown, index + 1);
  });
  /** @param {typeof rows[number]} row */
  const append = (row) => {
    /** @param {Incident} item */
    const member = (item) => incidentRow(item, incidentKey(item), key, known, data.ranks, confirmed?.has(item) ? expanded : undefined, confirmed?.get(item));
    const lead = member(row.members[0]);
    if (row.label) {
      const details = h("details", { class: "related", "data-fold": row.key }, h("summary", null, row.label),
        h("ol", { class: "rows" }, row.members.slice(1).map(member)));
      details.open = expanded.has(row.key);
      lead.append(details);
    }
    list.append(lead);
  };
  rows.slice(0, shown).forEach(append);
  section.append(list);
  if (shown < rows.length && !known.stale) {
    const remaining = rows.slice(shown).reduce((total, row) => total + row.members.length, 0);
    const more = h("button", { type: "button", class: "more" }, "Show " + formatStep(remaining) + " more");
    on(more, "click", () => {
      opened.add(key);
      if (opened.size > 64) opened.delete(/** @type {string} */ (opened.values().next().value));
      rows.slice(shown).forEach(append);
      more.remove();
      const next = list.children[shown] && list.children[shown].querySelector("a");
      if (next) next.focus();
    });
    section.append(more);
  }
  return section;
}

/** @param {Incident} original @param {string | null} key @param {string} run @param {Known} known @param {RunData["ranks"]} ranks @param {Set<string | null>} [expanded] @param {boolean} [preClip] */
function incidentRow(original, key, run, known, ranks, expanded, preClip) {
  const batch = batchDisplay(original, ranks);
  const { text } = batch;
  const fold = expanded && key && batchDisclosure(batch, ranks, original);
  const incident = displayIncident(original);
  const cls = classOf(incident);
  const span = incidentSpan(incident);
  const where = locate(incident);
  const proven = provenLabel(incident);
  const href = LIVENESS_KINDS.includes(incident.kind) ? routeHash({ view: "ranks", run }) : incidentHref(run, key);
  if (expanded && key && !LIVENESS_KINDS.includes(incident.kind)) {
    const norm = preClip && incidentNorm(incident.grad_norm);
    const disclosure = h("details", { class: fold ? "batch-evidence" : "incident-evidence", "data-fold": href },
      h("summary", null, fold || "Evidence"),
      h("p", { class: "sentence" }, breakable(incidentSentence(incident))),
      proven && h("p", { class: "proven-label" }, proven), fold && h("p", null, text));
    disclosure.open = expanded.has(href);
    return h("li", { class: "incident-brief" }, h("a", { class: "incident-row", href },
      h("span", { class: "incident-class" }, markShape(known, cls, null), SHAPE_WORDS[cls]),
      h("strong", null, kindWords(incident.kind)),
      h("span", { class: "where" }, where && [h("span", { class: "where-label" }, "Affected "), h("span", { class: "code" }, breakable(locationText(where)))],
        norm && ["Pre-clip norm ", h("b", null, norm)]),
      h("span", { class: "steps num" }, capital(incidentStepLabel(incident, span?.first, span?.last))),
      h("span", { class: "rank" }, rankText(incident))), disclosure,
      text && !fold && h("p", { class: "incident-limit" }, text));
  }
  return h("li", null, h("a", { class: "incident-row", href },
    markShape(known, cls, SHAPE_WORDS[cls]),
    h("span", null, h("span", { class: "sentence" }, breakable(incidentSentence(incident)),
      proven ? h("span", { class: "proven-label" }, proven) : null),
    text ? h("span", { class: "soft" }, " " + text) : null),
    h("span", { class: "steps num" }, capital(incidentStepLabel(incident, span?.first, span?.last))),
    h("span", { class: "where code" }, expanded && where && h("span", { class: "where-label" }, "Affected "), where ? breakable(locationText(where)) : ""),
    h("span", { class: "rank" }, rankText(incident))));
}

/** @param {HTMLElement} section @param {CheckParts} parts @param {RunData} data @param {Known} known */
function checkNotes(section, parts, data, known) {
  for (const detail of parts.weighting || []) section.append(h("p", { class: "small" }, detail));
  for (const line of thresholdLines({ reports: data.reports, first: data.firstThresholds, stale: known.stale ? known.info : null, now: Date.now() })) {
    section.append(h("p", { class: "small thresholds" }, line));
  }
  const readNote = known.fact(reportsReadNote(data.reading));
  if (readNote) section.append(h("p", { class: "soft small prose reports-read" }, readNote));
}

/** @param {CheckParts} parts @param {RunData} data @param {Known} known @param {Set<string | null>} expanded @param {boolean} names */
function checkedPart(parts, data, known, expanded, names) {
  /** @param {string} kind @param {string} [scope] */
  const label = (kind, scope = "") => names ? h("span", { class: "check-kind" },
    kindWords(kind), scope, h("code", null, kind)) : kind + scope;
  const fired = parts.fired.length;
  const clear = parts.clear.length;
  const off = parts.notChecked.length;
  const total = fired + clear + off;
  const section = h("section", { class: "part", "aria-labelledby": "checked-head" },
    h("h2", { id: "checked-head", class: "checked-head", tabindex: "-1" }, "What was checked", h("span", { class: "count" }, plural(total, "kind", "kinds"))));
  checkNotes(section, parts, data, known);
  const standing = clearStanding({ ranks: judgedRanks(data.ranks, data.reports), first: data.first, last: data.last, omitted: data.summary.ranks_omitted,
    reading: data.reading, pending: data.pending, stale: known.stale, count: clear });
  const bar = s("svg", { class: "checked-bar", role: "img", "aria-label": fired + " fired, " + standing.legend + ", " + off + " not checked",
    preserveAspectRatio: "none", viewBox: "0 0 1000 14" });
  let x = 0;
  /** @param {number} count @param {string} cls */
  const piece = (count, cls) => {
    if (!count || !total) return;
    const width = (count / total) * 1000;
    bar.append(s("rect", { x, y: 0, width: Math.max(0, width - 2), height: 14, class: cls }));
    x += width;
  };
  for (const cls of [...CLASSES, "unknown"]) piece(parts.fired.filter((entry) => entry.cls === cls).length, "fill-" + (cls === "unknown" ? "none" : cls));
  piece(clear, standing.fill);
  piece(off, "fill-hatch");
  section.append(bar);
  section.append(h("div", { class: "checked-legend" },
    h("span", null, markShape(known, checkedShapes(parts.fired).fired, null), fired + " fired"),
    h("span", null, markShape(known, standing.mark, null), known.fact(standing.legend)),
    h("span", null, markShape(known, checkedShapes(parts.fired).off, null), off + " not checked"), names && detectorIds()));
  /** @template T @param {T[]} items @param {(item: T) => HTMLElement} text */
  const list = (items, text) => h("ul", null, items.map((item) => text(item)));
  const shapes = checkedShapes(parts.fired);
  /** @param {ReturnType<typeof groupNotChecked>[number]} group */
  const explanation = group => {
    const preview = h("span", { class: "why-head" }, capital(group.reason) + (/[.…]$/.test(group.reason) ? "" : "."));
    if (!group.detail) return preview;
    const key = "coverage " + JSON.stringify([group.kinds.map(item => item.kind), group.owners]);
    const fold = h("details", { class: "related coverage-reason", "data-fold": key },
      h("summary", null, preview, h("span", { class: "collapse" }, "Collapse reason")),
      h("span", { class: "why-full" }, capital(group.detail)));
    fold.open = expanded.has(key);
    return fold;
  };
  section.append(h("div", { class: "checked-lists" },
    h("div", null, h("h3", null, markShape(known, shapes.fired, null), "Fired"),
      fired ? list(parts.fired, (entry) => h("li", { class: !names && "code" }, label(entry.kind),
        entry.detail ? h("p", null, entry.detail) : null, entry.reason ? h("p", null, entry.reason) : null)) : h("p", { class: "soft small" }, "None.")),
    h("div", null, h("h3", null, markShape(known, standing.mark, null), known.fact(standing.heading)),
      clear ? list(parts.clear, (kind) => h("li", { class: !names && "code" }, label(kind))) : h("p", { class: "soft small" }, "None.")),
    h("div", { class: "not-checked" }, h("h3", null, markShape(known, shapes.off, null), "Not checked"),
      off ? notCheckedSections(groupNotChecked(parts.notChecked)).map((section) => [h("h4", null, section.heading), list(section.groups, (group) => {
        const kinds = h("span", { class: names ? "kinds" : "kinds code" }, group.kinds.map((entry, at) => [
          at && !names ? ", " : "",
          label(entry.kind, entry.ranks ? " (" + (entry.ranks.length === 1 ? "rank " : "ranks ") + entry.ranks.join(", ") + ")" : ""),
          h("wbr"),
        ]));
        const why = explanation(group);
        return h("li", null, names ? [kinds, why] : [why, kinds]);
      })])
        : h("p", { class: "soft small" }, "None."))));
  return section;
}


/** @param {RunData} data @param {AreaRoute} route @param {Known} known @param {CheckParts} parts */
function factsPart(data, route, known, parts) {
  const summary = data.summary;
  const attempts = [...new Set(data.ranks.map((rank) => rank.attempt).filter((value) => typeof value === "number"))];
  const started = attempts.length ? Math.min(...attempts) : null;
  const facts = [
    ["Ranks", h("span", null, formatStep(rankCount(data.ranks, summary)) + ", ", h("a", { href: routeHash({ view: "ranks", run: route.run }) }, "each rank's state"))],
    ["World size", typeof summary.world_size === "number" ? formatStep(summary.world_size) : "not recorded"],
    ["Latest attempt", started && started > 1e11 ? "started " + utcText(started) + (attempts.length > 1 ? ", its first rank's" : "") : "unknown"],
    ["Steps stored", storedFact({ noSteps: data.noSteps, first: data.first, last: data.last, lastStep: summary.last_step, storedRank: data.storedRank })],
    ["Judged through", known.fact(judgedFact({ parts, noSteps: data.noSteps, pending: data.pending, ranks: judgedRanks(data.ranks, data.reports), judged: data.judged, last: data.last, omitted: data.summary.ranks_omitted }))],
  ];
  if (summary.project) facts.push(["Project", h("span", { class: "code" }, runLabel(summary.project))]);
  if (summary.name) facts.push(["Name", h("span", { class: "code" }, runLabel(summary.name))]);
  const list = h("dl", { class: "facts" });
  for (const [term, value] of facts) list.append(h("dt", null, term), h("dd", null, value));
  return h("section", { class: "part", "aria-labelledby": "facts-head" }, h("h2", { id: "facts-head" }, "The run"), list);
}
