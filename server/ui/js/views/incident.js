import { apiPath, read } from "../api.js";
import { h, on } from "../dom.js";
import {
  incidentRow, ownAttempt, bandDrawn, batchDisplay, coverageNow, guidanceView, CLASS_HEADINGS, classOf, entryLabel, fieldLabel, workspaceFacts, incidentKeys, lastKnown, recordLabel, ribbonJudged, formatNumber, formatStep, incidentSentence, incidentSpan, liveCoverage, locate,
  locationText, moreText, noScalarSentence, partRetryDelay, plural, provenLabel, rankText, recordNumber, routeHash, routerFor, scalarRows, seriesFor, seriesQuery, stepText, unopenedAddress,
} from "../logic.js";
import { inspectSeries } from "./inspection.js";
import { drawChart } from "../chart.js";
import { routerHeatmap } from "../heatmap.js";
import { drawRibbon } from "../ribbon.js";
import { loadRun } from "../run-data.js";
import { POLL_MS } from "../shell.js";
import { breakable, capital, drawFreshness, failed, freshness, loading, markLastKnown, markShape, readsOn, unchanged } from "./common.js";
import { ribbonCaption, signature } from "./run.js";

const LIST_CAP = 20;
let mount = null;

function mountFor(key, ctx) {
  if (mount && mount.key === key && mount.ctx === ctx) return mount;
  release(mount);
  const own = { key, ctx, zoom: ctx.place?.zoom || null, open: new Set(ctx.place?.disclosed), plot: null, requests: new Map(), stale: null };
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

function release(own) {
  if (!own) return;
  cancelParts(own);
  dropPlot(own);
  if (own.heat) {
    own.heat.release();
    own.heat = null;
  }
}

function dropPlot(own) {
  own?.unlink?.();
  if (own) own.unlink = null;
  if (own && own.plot) {
    own.plot.stopObserving();
    own.plot.destroy();
    own.plot = null;
  }
}

function cancelParts(own) {
  for (const request of own.requests.values()) clearTimeout(request.timer);
  own.requests.clear();
}

// A part owns its retries and callbacks only until another request replaces it.
function drawPart(own, part, draw) {
  clearTimeout(own.requests.get(part)?.timer);
  const request = {};
  own.requests.set(part, request);
  const current = () => own.ctx.current() && own.requests.get(part) === request;
  const attempt = async (failures) => {
    if (!current()) return;
    const error = await draw(current);
    if (!error || !current()) return;
    const wait = partRetryDelay(error, failures, POLL_MS);
    if (wait === null) return;
    const later = () => { request.timer = setTimeout(again, wait); };
    const again = () => document.visibilityState === "hidden" ? later() : attempt(failures + 1);
    later();
  };
  return attempt(1);
}

export async function render(target, route, ctx, again) {
  const kept = mountFor(route.key, ctx);
  ctx.crumbs([{ text: "Runs", href: "#/runs" }, { text: route.run, code: true, href: routeHash({ view: "run", run: route.run }), title: route.run },
    { text: "Incident" }]);
  if (!again && !target.childElementCount) loading(target, "Reading the incident of run " + route.run + " ...");
  let data;
  let refused;
  try {
    data = await loadRun(route.run, { reports: false, incident: ctx.place?.selection?.key ?? route.key, current: ctx.current });
    if (!ctx.current()) return;
    refused = data.starts.find((row) => row?.failed)?.failed;
    if (again && refused) throw refused;
  } catch (error) {
    if (ctx.current() && !again) failed(target, "Run " + route.run + " could not be read.", error);
    ctx.failedRead(error);
    return;
  }
  if (!ctx.current()) return;
  const { selection: selected, index } = ctx.workspace?.(data) ?? workspaceFacts(data, route);
  kept.stale = null;
  const live = liveCoverage(data);
  data.readsOn = readsOn(route.run, data.summary.state, data.status, data.ranks, again, data.pending);
  const seen = unchanged(target, "incident/" + route.run + "/" + route.key, signature(data));
  if (again && seen) {
    ctx.read(data.readsOn);
    return;
  }
  const key = selected?.key || route.key;
  const incident = index >= 0 ? data.incidents[index] : null;
  if (kept.points && ctx.place) ctx.place.points = kept.points.scrollTop;
  release(kept);
  if (!incident) {
    ctx.redraw(() => target.replaceChildren(freshness(data.summary.state, live, "", null, data.readsOn),
      h("h1", { class: "headline" }, "No incident of this run has this identity now."),
      h("p", { class: "prose soft" }, "It was ", h("span", { class: "code" }, route.local || route.legacy ? "a prior selection" : breakable(route.key)),
        ". " + unopenedAddress(data.incidents, key, data.ranks).sentence),
      h("p", { class: "prose" }, h("a", { class: "recovery-link", href: routeHash({ view: "run", run: route.run }) }, "The run's incidents (" + plural(data.incidents.length, "incident", "incidents") + ")"))));
    ctx.read(data.readsOn);
    return;
  }
  const cls = classOf(incident);
  const span = incidentSpan(incident);
  const where = locate(incident);
  const rank = typeof incident.rank === "number" ? incident.rank : firstRank(incident, data);
  let spec = seriesFor(incident);
  const view = [
    freshness(data.summary.state, live, "", null, data.readsOn),
    route.local ? h("p", { class: "small soft" }, "This selection is available only in this page.") : null,
    kicker(incident, cls, lastKnown(null, 0)),
    h("h1", { class: "headline" }, breakable(incidentSentence(incident))),
    h("p", { class: "incident-meta" },
      h("span", null, capital(stepText(span.first, span.last))),
      rankText(incident) ? h("span", null, capital(rankText(incident))) : null,
      where ? h("span", { class: "code" }, breakable(locationText(where))) : null),
    h("div", { class: "ribbon-wrap" }, h("div", { class: "ribbon-holder" }), h("p", { class: "ribbon-caption", "aria-live": "polite" })),
  ];
  const router = routerFor(incident);
  const heatPart = router ? h("section", { class: "chart-part heatmap-part", "aria-label": "The router's experts" }) : null;
  if (router && router.none) heatPart.append(h("p", { class: "no-series" }, router.none));
  if (heatPart) view.push(heatPart);
  const chartPart = h("div");
  const table = spec.none ? null : h("details", { class: "points", "data-fold": "points" },
    h("summary", null, "Show the points as a table"), h("div", { class: "point-values" }));
  view.push(h("section", { class: "chart-part", "aria-label": "The series" }, chartPart, table));
  const coverage = coveragePart(h("section", { class: "part coverage-now", "aria-labelledby": "coverage-now-head" }), incident, data, null);
  view.push(h("div", { class: "inspection" }, guidancePart(incident),
    h("div", { class: "observation-facts" }, atStep(incident), coverage, fieldsPart(incident, data.ranks))));
  let caption;
  lastDrawn = { data, incident };
  const ribbon = (zoom) => drawRibbon(target.querySelector(".ribbon-holder"), {
    run: route.run, first: data.first, last: data.last, judged: ribbonJudged(data),
    incidents: data.incidents, keys: incidentKeys(data.incidents), emphasis: index, caption, zoom });
  ctx.redraw(() => {
    target.replaceChildren(...view.filter(Boolean));
    caption = ribbonCaption(target, data, lastKnown(null, 0));
    ribbon(kept.zoom);
  });
  for (const fold of target.querySelectorAll("details[data-fold]")) {
    if (kept.open.has(fold.getAttribute("data-fold"))) fold.open = true;
    on(fold, "toggle", () => (fold.open ? kept.open.add(fold.getAttribute("data-fold")) : kept.open.delete(fold.getAttribute("data-fold"))));
  }
  const needsGradientRow = incident.kind === "grad_spike" && spec.kind === "grad_norm";
  let charted = false;
  const drawSeries = () => chart(chartPart, { route, table, data, incident, cls, span, spec, rank, ribbon, ctx, kept });
  const stepRead = drawPart(kept, "scalars", async (current) => {
    const { row, failure } = await fillScalars(target, route.run, rank, incident, needsGradientRow, current);
    if (needsGradientRow && row) {
      const drawn = spec.kind;
      spec = seriesFor(incident, row);
      if (charted && spec.kind !== drawn) await drawSeries();
    }
    return failure;
  });
  if (needsGradientRow) {
    await stepRead;
    if (!ctx.current() || !target.contains(chartPart)) return;
  }
  if (router && !router.none) {
    kept.heat = routerHeatmap(heatPart, { run: route.run, rank, spec: router, extent: { first: data.first, last: data.last }, span, cls,
      step: incident.step, ctx });
  }
  charted = true;
  await drawSeries();
  ctx.read(data.readsOn);
  // Drawn from the first rows that were read. The shell says which was not, and reads the run again until it is.
  if (refused) ctx.failedRead(refused);
}

export function kicker(incident, cls, known) {
  const proven = provenLabel(incident);
  return h("p", { class: "kicker" }, markShape(known, cls, null), h("span", null, CLASS_HEADINGS[cls] + ", "), h("span", { class: "code" }, incident.kind),
    proven ? h("span", { class: "proven-label" }, proven) : null);
}

function firstRank(incident, data) {
  for (const key of ["group", "ranks"]) {
    if (Array.isArray(incident[key]) && typeof incident[key][0] === "number") return incident[key][0];
  }
  return data.ranks.length ? data.ranks[0].rank : 0;
}

function drawHeat(kept, zoom) {
  const { heat } = kept;
  return drawPart(kept, "router", () => heat.draw(zoom));
}

async function chart(part, state) {
  const { route, table, data, incident, cls, span, spec, rank, ribbon, ctx, kept } = state;
  if (spec.none) {
    part.replaceChildren(h("p", { class: "no-series" }, "No series is stored for this kind. ", spec.none));
    if (kept.heat) {
      await drawHeat(kept, kept.zoom);
    }
    return;
  }
  const head = h("div", { class: "chart-head" }, h("h2", { class: "label" }, breakable(spec.label), h("span", { class: "soft small" }, " rank " + rank)));
  const reset = h("button", { type: "button", class: "quiet-button" }, "Reset");
  const holder = h("div", { class: "chart" });
  const note = h("p", { class: "chart-note" });
  const summary = table.querySelector("summary");
  const values = table.querySelector(".point-values");
  part.replaceChildren(head, holder, note);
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
    await drawPart(kept, "series", (current) => drawPoints(range, zoom, current));
    await heatDrawn;
  };
  let active;
  const drawPoints = async (range, zoom, current) => {
    active = current;
    const width = holder.clientWidth || 800;
    const query = seriesQuery(spec, { from: range.first, to: range.last + 1, points: Math.max(50, Math.min(2000, Math.round(width))) });
    let series;
    try {
      series = await read(apiPath("runs", route.run, "ranks", rank, "series") + "?" + query);
    } catch (error) {
      if (!current()) return;
      holder.replaceChildren(h("div", { class: "error" }, h("p", null, h("span", { class: "code" }, error.path || "the series"),
        " " + (error.status ? "answered " + error.status + (error.code ? " (" + error.code + ")" : "") : "did not answer") + "."),
        error.message ? h("p", { class: "soft" }, error.message) : null));
      return error;
    }
    if (!current()) return;
    const points = Array.isArray(series.points) ? series.points : [];
    if (!points.length) {
      holder.replaceChildren(h("p", { class: "no-series" }, "The store holds no value of this series in " + stepText(range.first, range.last) + " on rank " + rank +
        ": the capture did not record it for this run."));
      return;
    }
    table.hidden = false;
    holder.setAttribute("role", "img");
    holder.setAttribute("aria-label", spec.label + ", " + plural(points.length, "point", "points") + " over " + stepText(range.first, range.last) + "; the table below gives them.");
    kept.plot = drawChart(holder, { points, range, extent: { first: data.first, last: data.last }, span, cls, rule: spec.rule,
      step: incident.step, onZoom: (from, to) => {
        if (!current()) return;
        kept.zoom = { from, to };
        ribbon(kept.zoom);
        drawWith(kept.zoom);
      } });
    note.replaceChildren(noteWords(series, spec, span, incident, data, zoom).join(""));
    kept.points = pointsTable(values, points);
    if (ctx.inspect) kept.unlink = inspectSeries(state, range, series, holder, head, kept.points, async (next) => {
      if (!current()) return;
      kept.zoom = next;
      ribbon(next);
      await drawWith(next);
      if (ctx.current() && document.activeElement === document.body) holder.focus();
    });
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

function noteWords(series, spec, span, incident, data, zoom) {
  const words = [];
  words.push(bandDrawn(span, { first: data.first, last: data.last }) ? "The shaded band is the incident's " + stepText(span.first, span.last) + "; " : "The incident covers most of the run, so no band is drawn; ");
  words.push("the mark at the top is step " + formatStep(incident.step) + ".");
  if (spec.rule) words.push(" The dashed rule is the " + spec.rule.label + " the report gives, " + formatNumber(spec.rule.value) + ".");
  if (series.downsampled) {
    words.push(" " + plural(series.points.length, "point", "points") + " of " + formatStep(series.of) +
      ": each bucket keeps its lowest and highest value, so a spike is not lost.");
  }
  words.push(zoom ? " Showing " + stepText(zoom.from, zoom.to) + "." : " Select a range on the chart to read it closer.");
  return [words.join("")];
}

function pointsTable(values, points) {
  const body = h("tbody", null, points.map((point) =>
    h("tr", null, h("td", { class: "num-cell" }, h("button", { type: "button", class: "point-action", id: "step-" + point[0],
      "data-step": point[0], "aria-label": "Pin step " + formatStep(point[0]) }, formatStep(point[0]))), h("td", { class: "num-cell" }, formatNumber(point[1])))));
  const table = h("div", { class: "points-table" }, h("table", { class: "plain" },
    h("thead", null, h("tr", null, h("th", { class: "num-cell", scope: "col" }, "Step"), h("th", { class: "num-cell", scope: "col" }, "Value"))), body));
  values.replaceChildren(table);
  return table;
}

function atStep(incident) {
  return h("section", { class: "part", "aria-labelledby": "at-step-head" },
    h("h2", { id: "at-step-head" }, "At step " + formatStep(incident.step)),
    h("div", { class: "at-step" }, h("p", { class: "soft" }, "Reading the scalars logged at this step ...")));
}

async function fillScalars(target, run, rank, incident, needsGradientRow, current) {
  const place = target.querySelector(".at-step");
  const reported = incident.scalars && typeof incident.scalars === "object" ? incident.scalars : {};
  let logged = {};
  let failure = null;
  let row = null;
  try {
    const columns = needsGradientRow ? "scalars,clip_grad_norm" : "scalars";
    const page = await read(apiPath("runs", run, "ranks", rank, "rows") + "?columns=" + columns + "&page_size=1&from_step=" + incident.step + "&to_step=" + (incident.step + 1), { missing: true });
    row = incidentRow(page, run, rank, ownAttempt(incident), incident.step);
    if (row && row.scalars && typeof row.scalars === "object") logged = row.scalars;
  } catch (error) {
    failure = error;
  }
  const scalars = scalarRows(logged, reported);
  if (!current() || !place.isConnected) return {};
  if (!scalars.length) {
    if (failure) {
      place.replaceChildren(h("p", { class: "soft prose" }, "The scalars at step " + formatStep(incident.step) + " on rank " + rank + " could not be read (" +
        (failure.path || "the read") + (failure.status ? " answered " + failure.status : " had no answer") + ")."));
      return { failure };
    }
    place.replaceChildren(h("p", { class: "soft prose" }, noScalarSentence(incident.step, rank, row)));
    return { row };
  }
  const medians = scalars.some((scalar) => scalar.before !== "");
  place.replaceChildren(h("table", { class: "plain" },
    h("thead", null, h("tr", null, h("th", { scope: "col" }, "Scalar"), h("th", { scope: "col", class: "num-cell" }, "At step " + formatStep(incident.step)),
      medians ? h("th", { scope: "col", class: "num-cell" }, "Median before") : null)),
    h("tbody", null, scalars.map((scalar) => h("tr", null, h("td", { class: "code" }, scalar.name), h("td", { class: "num-cell" }, scalar.value),
      medians ? h("td", { class: "num-cell" }, scalar.before) : null)))));
  return { row, failure };
}

export function guidancePart(incident) {
  const { sentence, parts } = guidanceView(incident);
  return h("section", { class: "part guidance", "aria-labelledby": "guidance-head" }, h("h2", { id: "guidance-head" }, "Guidance"),
    sentence ? h("p", { class: "soft prose" }, sentence) : null,
    parts.map(({ heading, lines, more }) => [h("h3", null, heading), h("ul", { class: "guidance-lines" }, lines.map((line) => h("li", null, line))),
      more ? h("details", { class: "guidance-more", "data-fold": "guidance " + heading }, h("summary", null, more.summary),
        h("ul", { class: "guidance-lines" }, more.lines.map((line) => h("li", null, line)))) : null]));
}

export function coveragePart(section, incident, data, stale) {
  const { heading, lines } = coverageNow({ incident, ranks: data.ranks, status: data.status, omitted: data.summary.ranks_omitted, old: data.old, stale, now: Date.now() });
  section.replaceChildren(h("h2", { id: "coverage-now-head" }, heading), h("ul", { class: "guidance-lines" }, lines.map((line) => h("li", null, line))));
  return section;
}

const LEFT_OUT = new Set(["kind", "class", "sentence", "scalars", "guidance"]);

export function fieldsPart(incident, ranks) {
  const { text, references, record } = batchDisplay(incident, ranks);
  const list = h("dl", { class: "fields" });
  if (text) list.append(h("dt", null, "Batch"), h("dd", null, text,
    references ? h("pre", { class: "raw-json" }, references) : null));
  for (const [key, value] of Object.entries(record)) {
    if (key === "batch" && text) continue;
    if (LEFT_OUT.has(key) || (key === "proven" && provenLabel(incident))) continue;
    list.append(h("dt", null, recordLabel(incident.kind, key)), h("dd", null, valueOf(value, 0, key)));
  }
  const raw = h("details", { class: "raw", "data-fold": "raw" }, h("summary", null, "Show the raw record"),
    h("pre", { class: "raw-json" }, JSON.stringify(Object.fromEntries(Object.entries(record).filter(([key]) => key !== "guidance")), null, 2)));
  return h("section", { class: "part", "aria-labelledby": "record-head" }, h("h2", { id: "record-head" }, "The record"), list, raw);
}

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
      // The value under a rank's number is of what the object holds for each rank.
      inner.append(h("dt", null, breakable(entryLabel(field, key))), h("dd", null, valueOf(item, depth + 1, /^\d+$/.test(key) ? field : key)));
    }
    return [inner, leftOut(moreText(entries.length, LIST_CAP, "more", "more"))];
  }
  return h("span", { class: "code" }, JSON.stringify(value));
}

function leftOut(text) {
  return text ? h("p", { class: "list-more small" }, text) : null;
}

function objectTable(rows) {
  const fields = [...new Set(rows.flatMap((row) => Object.keys(row)))];
  const columns = fields.slice(0, LIST_CAP);
  const cell = (value, column) => {
    if (typeof value === "number") return h("td", { class: "num-cell" }, recordNumber(column, value));
    if (value === null || value === undefined) return h("td", null, "");
    if (typeof value === "object") return h("td", { class: "code" }, JSON.stringify(value));
    return h("td", { class: "code" }, String(value));
  };
  const table = h("table", { class: "plain" },
    h("thead", null, h("tr", null, columns.map((column) => h("th", { scope: "col" }, fieldLabel(column))))),
    h("tbody", null, rows.slice(0, LIST_CAP).map((row) => h("tr", null, columns.map((column) => cell(row[column], column))))));
  return h("div", { class: "object-table" }, table,
    leftOut(moreText(rows.length, LIST_CAP, "more row", "more rows")), leftOut(moreText(fields.length, LIST_CAP, "more column", "more columns")));
}


let lastDrawn = null;

export function stale(target, info) {
  if (!lastDrawn) return;
  const known = lastKnown(info, Date.now());
  if (mount) {
    mount.stale = info;
    // A part read still out, or made again, would draw what it reads as fresh: it is let go, and the shell's next good read draws the view whole.
    cancelParts(mount);
  }
  const now = target.querySelector(".coverage-now");
  if (now && lastDrawn.incident) coveragePart(now, lastDrawn.incident, lastDrawn.data, info);
  ribbonCaption(target, lastDrawn.data, known);
  if (mount && mount.heat) mount.heat.stale(known);
  for (const note of target.querySelectorAll(".chart-note")) {
    if (!note.hasAttribute("data-fresh")) note.setAttribute("data-fresh", note.textContent);
    note.replaceChildren(known.lead(note.getAttribute("data-fresh")));
  }
  markLastKnown(target);
  for (const line of target.querySelectorAll(".freshness")) drawFreshness(line, Object.assign({ failing: true }, info));
}
