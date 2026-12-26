import { apiPath, read } from "../api.js";
import { h, on } from "../dom.js";
import {
  bandDrawn, batchDisplay, coverageNow, guidanceView, CLASS_HEADINGS, classOf, entryLabel, fieldLabel, findIncident, incidentKeys, lastKnown, recordLabel, ribbonJudged, formatNumber, formatStep, incidentSentence, incidentSpan, isLive, locate,
  locationText, moreText, noScalarSentence, partRetryDelay, plural, provenLabel, rankText, recordNumber, routeHash, routerFor, scalarRows, seriesFor, seriesQuery, stepText, unopenedAddress,
} from "../logic.js";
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
  const own = { key, ctx, zoom: null, open: new Set(), plot: null, seq: 0, redraw: null, retries: new Map(), stale: null };
  const onTheme = () => {
    if (own.redraw) own.redraw();
  };
  window.addEventListener("tensorquill-theme", onTheme);
  ctx.onTeardown(() => {
    window.removeEventListener("tensorquill-theme", onTheme);
    release(own);
    if (mount === own) mount = null;
  });
  mount = own;
  return own;
}

function release(own) {
  if (!own) return;
  own.seq += 1;
  own.redraw = null;
  for (const timer of own.retries.values()) clearTimeout(timer);
  own.retries = new Map();
  dropPlot(own);
  if (own.heat) {
    own.heat.release();
    own.heat = null;
  }
}

function dropPlot(own) {
  if (own && own.plot) {
    own.plot.stopObserving();
    own.plot.destroy();
    own.plot = null;
  }
}

// Draws a part of the view from a read of its own. One that failed is made again, as the shell makes a whole view's, until the
// server answers it or the view lets go of the part; none is made while the tab is hidden. `draw` gives the failure, if any.
async function drawPart(own, part, draw, failures = 1) {
  const { retries } = own;
  clearTimeout(retries.get(part));
  const error = await draw();
  const wait = error && own.retries === retries ? partRetryDelay(error, failures, POLL_MS) : null;
  if (wait === null) return;
  const again = () => (document.visibilityState === "hidden" ? later() : drawPart(own, part, draw, failures + 1));
  const later = () => retries.set(part, setTimeout(again, wait));
  later();
}

export async function render(target, route, ctx, again) {
  const kept = mountFor(route.key, ctx);
  ctx.crumbs([{ text: "Runs", href: "#/runs" }, { text: route.run, code: true, href: routeHash({ view: "run", run: route.run }), title: route.run },
    { text: "Incident" }]);
  if (!again && !target.childElementCount) loading(target, "Reading the incident of run " + route.run + " ...");
  let data;
  let refused;
  try {
    data = await loadRun(route.run, { reports: false, incident: route.key });
    refused = data.starts.find((row) => row?.failed)?.failed;
    if (again && refused) throw refused;
  } catch (error) {
    if (ctx.current() && !again) failed(target, "Run " + route.run + " could not be read.", error);
    ctx.failedRead(error);
    return;
  }
  if (!ctx.current()) return;
  kept.stale = null;
  const live = lastKnown(null, 0).live(isLive(data.summary.state), data.pending);
  data.readsOn = readsOn(route.run, data.summary.state, data.status, data.ranks, again, data.pending);
  const seen = unchanged(target, "incident/" + route.run + "/" + route.key, signature(data));
  if (again && seen) {
    ctx.read(data.readsOn);
    return;
  }
  const index = findIncident(data.incidents, route.key);
  const incident = index >= 0 ? data.incidents[index] : null;
  release(kept);
  if (!incident) {
    target.replaceChildren(freshness(data.summary.state, live, "", null, data.readsOn),
      h("h1", { class: "headline" }, "No incident of this run has this identity now."),
      h("p", { class: "prose soft" }, "It was ", h("span", { class: "code" }, breakable(route.key)),
        ". " + unopenedAddress(data.incidents, route.key, data.ranks).sentence),
      h("p", { class: "prose" }, h("a", { href: routeHash({ view: "run", run: route.run }) }, "The run's incidents (" + plural(data.incidents.length, "incident", "incidents") + ")")));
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
  const chartPart = h("section", { class: "chart-part", "aria-label": "The series" });
  view.push(chartPart);
  view.push(atStep(incident));
  view.push(guidancePart(incident));
  view.push(coveragePart(h("section", { class: "part coverage-now", "aria-labelledby": "coverage-now-head" }), incident, data, null));
  view.push(fieldsPart(incident, data.ranks));
  target.replaceChildren(...view);
  const caption = ribbonCaption(target, data, lastKnown(null, 0));
  lastDrawn = { data, incident };
  const ribbon = (zoom) => drawRibbon(target.querySelector(".ribbon-holder"), {
    run: route.run, first: data.first, last: data.last, judged: ribbonJudged(data),
    incidents: data.incidents, keys: incidentKeys(data.incidents), emphasis: index, caption, zoom });
  ribbon(kept.zoom);
  for (const fold of target.querySelectorAll("details[data-fold]")) {
    if (kept.open.has(fold.getAttribute("data-fold"))) fold.open = true;
    on(fold, "toggle", () => (fold.open ? kept.open.add(fold.getAttribute("data-fold")) : kept.open.delete(fold.getAttribute("data-fold"))));
  }
  const needsGradientRow = incident.kind === "grad_spike" && spec.kind === "grad_norm";
  let charted = false;
  const drawSeries = () => chart(chartPart, { route, data, incident, cls, span, spec, rank, ribbon, ctx, kept });
  const stepRead = drawPart(kept, "scalars", async () => {
    const { row, failure } = await fillScalars(target, route.run, rank, incident, needsGradientRow);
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
  const { route, data, incident, cls, span, spec, rank, ribbon, ctx, kept } = state;
  if (spec.none) {
    part.replaceChildren(h("p", { class: "no-series" }, "No series is stored for this kind. ", spec.none));
    if (kept.heat) {
      kept.redraw = () => drawHeat(kept, kept.zoom);
      await drawHeat(kept, kept.zoom);
    }
    return;
  }
  const head = h("div", { class: "chart-head" }, h("h2", { class: "label" }, breakable(spec.label), h("span", { class: "soft small" }, " rank " + rank)));
  const reset = h("button", { type: "button", class: "quiet-button" }, "Reset");
  const holder = h("div", { class: "chart", role: "img" });
  const note = h("p", { class: "chart-note" });
  const table = h("details", { class: "points", "data-fold": "points" }, h("summary", null, "Show the points as a table"));
  part.replaceChildren(head, holder, note, table);
  const drawWith = async (zoom) => {
    const heatDrawn = kept.heat ? drawHeat(kept, zoom) : null;
    await drawPart(kept, "series", () => drawPoints(zoom));
    await heatDrawn;
  };
  const drawPoints = async (zoom) => {
    const seq = ++kept.seq;
    const range = zoom ? { first: zoom.from, last: zoom.to } : { first: data.first, last: data.last };
    const width = holder.clientWidth || 800;
    const query = seriesQuery(spec, { from: range.first, to: range.last + 1, points: Math.max(50, Math.min(2000, Math.round(width))) });
    let series;
    try {
      series = await read(apiPath("runs", route.run, "ranks", rank, "series") + "?" + query);
    } catch (error) {
      if (seq !== kept.seq || !ctx.current()) return null;
      holder.replaceChildren(h("div", { class: "error" }, h("p", null, h("span", { class: "code" }, error.path || "the series"),
        " " + (error.status ? "answered " + error.status + (error.code ? " (" + error.code + ")" : "") : "did not answer") + "."),
        error.message ? h("p", { class: "soft" }, error.message) : null));
      return error;
    }
    if (seq !== kept.seq || !ctx.current()) return null;
    const points = Array.isArray(series.points) ? series.points : [];
    dropPlot(kept);
    if (!points.length) {
      holder.replaceChildren(h("p", { class: "no-series" }, "The store holds no value of this series in " + stepText(range.first, range.last) + " on rank " + rank +
        ": the capture did not record it for this run."));
      note.hidden = true;
      table.hidden = true;
    } else {
      note.hidden = false;
      table.hidden = false;
      kept.plot = drawChart(holder, { points, range, extent: { first: data.first, last: data.last }, span, cls, rule: spec.rule,
        step: incident.step, onZoom: (from, to) => { kept.zoom = { from, to }; ribbon(kept.zoom); drawWith(kept.zoom); } });
    }
    holder.setAttribute("aria-label", spec.label + ", " + plural(points.length, "point", "points") + " over " + stepText(range.first, range.last) + "; the table below gives them.");
    reset.hidden = !zoom;
    if (zoom) head.append(reset);
    note.replaceChildren(lastKnown(kept.stale, Date.now()).lead(noteWords(series, spec, span, incident, data, zoom).join("")));
    if (kept.stale) markLastKnown(part);
    pointsTable(table, points);
    return null;
  };
  on(reset, "click", () => { kept.zoom = null; ribbon(null); drawWith(null); });
  kept.redraw = () => drawWith(kept.zoom);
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

function pointsTable(details, points) {
  const body = h("tbody", null, points.map((point) =>
    h("tr", null, h("td", { class: "num-cell" }, formatStep(point[0])), h("td", { class: "num-cell" }, formatNumber(point[1])))));
  const table = h("div", { class: "points-table" }, h("table", { class: "plain" },
    h("thead", null, h("tr", null, h("th", { class: "num-cell", scope: "col" }, "Step"), h("th", { class: "num-cell", scope: "col" }, "Value"))), body));
  const summary = details.querySelector("summary");
  details.replaceChildren(summary, table);
}

function atStep(incident) {
  return h("section", { class: "part", "aria-labelledby": "at-step-head" },
    h("h2", { id: "at-step-head" }, "At step " + formatStep(incident.step)),
    h("div", { class: "at-step" }, h("p", { class: "soft" }, "Reading the scalars logged at this step ...")));
}

async function fillScalars(target, run, rank, incident, needsGradientRow) {
  const place = target.querySelector(".at-step");
  const reported = incident.scalars && typeof incident.scalars === "object" ? incident.scalars : {};
  let logged = {};
  let failure = null;
  let row = null;
  try {
    const columns = needsGradientRow ? "scalars,clip_grad_norm" : "scalars";
    const page = await read(apiPath("runs", run, "ranks", rank, "rows") + "?columns=" + columns + "&page_size=1&from_step=" + incident.step + "&to_step=" + (incident.step + 1), { missing: true });
    row = page && Array.isArray(page.rows) ? page.rows[0] : null;
    if (row && row.scalars && typeof row.scalars === "object") logged = row.scalars;
  } catch (error) {
    failure = error;
  }
  const scalars = scalarRows(logged, reported);
  if (!place.isConnected) return {};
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
    mount.seq += 1;
    for (const timer of mount.retries.values()) clearTimeout(timer);
    mount.retries = new Map();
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
