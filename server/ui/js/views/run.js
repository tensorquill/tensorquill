import { command, h, on, s, SHAPE_WORDS } from "../dom.js";
import {
  batchDisplay, checkedParts, checkedShapes, clearStanding, classOf, CLASSES, notCheckedSections, formatStep, groupNotChecked, incidentKey, incidentKeys, incidentRows, incidentsNote, incidentSentence,
  incidentSpan, isLive, judgedFact, LIVENESS_KINDS, locate, locationText, notStoredLines, plural, provenLabel, raisedLines, rankCount, rankText, ribbonCaptionText, routeHash, serverLines,
  setupView, statusNotReadSentence, stepText, storedFact, thresholdLines, unwatchedLine, utcText, verdictLines, judgeHint, judgedRanks, lastKnown, ribbonJudged, reportsReadNote, resumeNotches, captionLastKnown,
} from "../logic.js";
import { drawRibbon } from "../ribbon.js";
import { listenReads, loadRun, withReads } from "../run-data.js";
import { breakable, capital, drawFreshness, failed, freshness, loading, markLastKnown, markShape, readsOn, unchanged } from "./common.js";

const FIRST_ROWS = 10;
const opened = new Set();
const disclosureKeys = new WeakMap();

export async function render(target, route, ctx, again) {
  ctx.crumbs([{ text: "Runs", href: "#/runs" }, { text: route.run, code: true, title: route.run }]);
  if (!again && !target.childElementCount) loading(target, "Reading run " + route.run + " ...");
  follow(target, route, ctx);
  let data;
  try {
    data = await loadRun(route.run, { attempts: true });
  } catch (error) {
    if (ctx.current() && !again) failed(target, "Run " + route.run + " could not be read.", error);
    ctx.failedRead(error);
    return;
  }
  if (!ctx.current()) return;
  data.readsOn = readsOn(route.run, data.summary.state, data.status, data.ranks, again, data.pending);
  if (again && unchanged(target, "run/" + route.run, signature(data))) {
    ctx.read(data.readsOn);
    return;
  }
  if (!again) unchanged(target, "run/" + route.run, signature(data));
  draw(target, data, route, null);
  ctx.read(data.readsOn);
}

let lastDrawn = null;
const following = new WeakSet();

function follow(target, route, ctx) {
  if (following.has(ctx)) return;
  following.add(ctx);
  ctx.onTeardown(listenReads(route.run, () => {
    if (!ctx.current() || !lastDrawn || lastDrawn.data.runId !== route.run || lastDrawn.stale) return;
    const data = withReads(lastDrawn.data);
    if (JSON.stringify(signature(data)) === lastDrawn.signature) return;
    const restart = !data.readsOn && data.pending && readsOn(route.run, data.summary.state, data.status, data.ranks, true, data.pending);
    if (restart) data.readsOn = true;
    draw(target, data, route, lastDrawn.stale);
    if (restart) ctx.read(true);
  }, (error) => ctx.failedDraw(error)));
}

export function draw(target, data, route, stale) {
  const known = lastKnown(stale, Date.now());
  const live = known.live(isLive(data.summary.state), data.pending);
  const expanded = new Set();
  for (const fold of target.querySelectorAll("details.related")) {
    if (fold.open) expanded.add(disclosureKeys.get(fold));
  }
  target.replaceChildren(...build(data, route, live, known, expanded));
  if (typeof data.readAt === "number") {
    for (const line of target.querySelectorAll(".freshness")) {
      line.setAttribute("data-read-ms", String(data.readAt));
      drawFreshness(line, known.stale ? Object.assign({ failing: true }, known.info) : null);
    }
  }
  const holder = target.querySelector(".ribbon-holder");
  if (holder) {
    drawRibbon(holder, { run: route.run, first: data.first, last: data.last, judged: ribbonJudged(data),
      incidents: data.incidents, keys: incidentKeys(data.incidents), emphasis: null, caption: ribbonCaption(target, data, known),
      notches: resumeNotches(data.attempts), say: known.fact });
  }
  if (known.stale) markLastKnown(target);
  lastDrawn = { data, route, stale, signature: JSON.stringify(signature(data)) };
}

export function stale(target, info) {
  if (lastDrawn) draw(target, lastDrawn.data, lastDrawn.route, info);
}

export function signature(data) {
  const state = data.status && data.status.run_state;
  return [data.summary.state, data.first, data.last, data.storedRank, data.judged, data.incidents, state, data.reports.map((report) => report && [report.kind_checks, report.thresholds]),
    data.ranks.map((rank) => [rank.rank, rank.state, rank.last_step, rank.attempt, rank.report, rank.entry?.capture_stopped, rank.entry?.attempt, rank.entry?.last_step, rank.entry?.attempt_without_steps]), data.reading, data.attempts, data.attemptsReading,
    data.readsOn, data.pending, data.stepsChanged, raisedLines(data.status), notStoredLines(data.status), unwatchedLine(data.status, data.old), data.notRead];
}

function build(data, route, live, known, expanded) {
  const parts = checkedParts(data.reports, data.incidents, data.status, data.pending);
  const out = [freshness(data.summary.state, live, "", known.stale ? known.info : null, data.readsOn)];
  const verdict = verdictLines({ incidents: data.incidents, parts, first: data.first, last: data.last, ranks: judgedRanks(data.ranks, data.reports),
    status: data.status, notRead: data.notRead, omitted: data.summary.ranks_omitted, reading: data.reading, old: data.old, pending: data.pending });
  out.push(h("h1", { class: "verdict" }, known.lead(verdict.lead)));
  if (verdict.second) out.push(h("p", { class: "verdict-next" }, verdict.second));
  const hint = judgeHint(data.ranks);
  if (hint && hint.command) out.push(h("div", { class: "commands" }, command(hint.text, "python -m tensorquill serve --ui <this server's flags>")));
  else if (hint) out.push(h("p", { class: "under-verdict small" }, hint.text));
  const notRead = statusNotReadSentence(data.notRead);
  const notes = [notRead === verdict.lead || notRead === verdict.second ? null : notRead,
    ...serverLines({ status: data.status, ranks: data.ranks, shown: [verdict.lead, verdict.second], stopped: Boolean(verdict.standing.stopped), old: data.old }),
    ...raisedLines(data.status), ...notStoredLines(data.status)].filter(Boolean);
  if (notes.length) out.push(h("div", { class: "under-verdict small" }, notes.map((note) => h("p", null, note))));
  out.push(h("div", { class: "ribbon-wrap" }, h("div", { class: "ribbon-holder" }),
    h("p", { class: "ribbon-caption", "aria-live": "polite" })));
  out.push(incidentsPart(data, route, known, expanded));
  if (data.hasJudge) out.push(checkedPart(parts, data, known));
  out.push(factsPart(data, route, known, parts));
  out.push(setupPart(data.summary.manifest, known));
  return out;
}



export function ribbonCaption(target, data, known) {
  const caption = target.querySelector(".ribbon-caption");
  if (!caption) return null;
  const resumes = data.attemptsReading ? { notches: resumeNotches(data.attempts), reading: data.attemptsReading } : null;
  const text = ribbonCaptionText({ ranks: judgedRanks(data.ranks, data.reports), stepsChanged: data.stepsChanged, judged: data.judged, last: data.last, incidents: data.incidents, omitted: data.summary.ranks_omitted, resumes });
  const words = captionLastKnown(text, known || lastKnown(null, 0));
  caption.textContent = words.caption;
  caption.setAttribute("data-rest", caption.textContent);
  const wrap = caption.parentNode;
  const old = wrap ? wrap.querySelector(".ribbon-age") : null;
  if (old) old.remove();
  if (wrap && words.age) wrap.append(h("p", { class: "ribbon-age soft small", "data-last-known": "" }, words.age));
  return caption;
}

function incidentsPart(data, route, known, expanded) {
  const section = h("section", { class: "part", "aria-labelledby": "incidents-head" },
    h("h2", { id: "incidents-head" }, "Incidents", h("span", { class: "count" }, formatStep(data.incidents.length))));
  const note = known.fact(incidentsNote({ ranks: judgedRanks(data.ranks, data.reports), count: data.incidents.length, omitted: data.summary.ranks_omitted, pending: data.pending }));
  if (note) section.append(h("p", { class: data.incidents.length ? "soft small prose" : "soft prose" }, note));
  if (!data.incidents.length) return section;
  const list = h("ol", { class: "rows" });
  const key = route.run;
  const rows = incidentRows(key, data.incidents);
  let shown = opened.has(key) ? rows.length : Math.min(FIRST_ROWS, rows.length);
  if (expanded.size) rows.forEach((row, index) => {
    if (expanded.has(row.key)) shown = Math.max(shown, index + 1);
  });
  const append = (row) => {
    const member = (item) => incidentRow(item, incidentKey(item), key, known, data.ranks);
    const lead = member(row.members[0]);
    if (row.label) {
      const details = h("details", { class: "related" }, h("summary", null, row.label),
        h("ol", { class: "rows" }, row.members.slice(1).map(member)));
      disclosureKeys.set(details, row.key);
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
      rows.slice(shown).forEach(append);
      more.remove();
      const next = list.children[shown] && list.children[shown].querySelector("a");
      if (next) next.focus();
    });
    section.append(more);
  }
  return section;
}

function incidentRow(incident, key, run, known, ranks) {
  const { text } = batchDisplay(incident, ranks);
  const cls = classOf(incident);
  const span = incidentSpan(incident);
  const where = locate(incident);
  const proven = provenLabel(incident);
  const href = LIVENESS_KINDS.includes(incident.kind) ? routeHash({ view: "ranks", run }) : routeHash({ view: "incident", run, key });
  return h("li", null, h("a", { class: "incident-row", href },
    markShape(known, cls, SHAPE_WORDS[cls]),
    h("span", null, h("span", { class: "sentence" }, breakable(incidentSentence(incident)),
      proven ? h("span", { class: "proven-label" }, proven) : null),
    text ? h("span", { class: "soft" }, " " + text) : null),
    h("span", { class: "steps num" }, capital(stepText(span.first, span.last))),
    h("span", { class: "where code" }, where ? breakable(locationText(where)) : ""),
    h("span", { class: "rank" }, rankText(incident))));
}

function checkedPart(parts, data, known) {
  const fired = parts.fired.length;
  const clear = parts.clear.length;
  const off = parts.notChecked.length;
  const total = fired + clear + off;
  const section = h("section", { class: "part", "aria-labelledby": "checked-head" },
    h("h2", { id: "checked-head" }, "What was checked", h("span", { class: "count" }, plural(total, "kind", "kinds"))));
  for (const detail of parts.weighting || []) section.append(h("p", { class: "small" }, detail));
  for (const line of thresholdLines({ reports: data.reports, first: data.firstThresholds, stale: known.stale ? known.info : null, now: Date.now() })) {
    section.append(h("p", { class: "small thresholds" }, line));
  }
  const readNote = known.fact(reportsReadNote(data.reading));
  if (readNote) section.append(h("p", { class: "soft small prose reports-read" }, readNote));
  const standing = clearStanding({ ranks: judgedRanks(data.ranks, data.reports), first: data.first, last: data.last, omitted: data.summary.ranks_omitted,
    reading: data.reading, pending: data.pending, stale: known.stale, count: clear });
  const bar = s("svg", { class: "checked-bar", role: "img", "aria-label": fired + " fired, " + standing.legend + ", " + off + " not checked",
    preserveAspectRatio: "none", viewBox: "0 0 1000 14" });
  let x = 0;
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
    h("span", null, markShape(known, checkedShapes(parts.fired).off, null), off + " not checked")));
  const list = (items, text) => h("ul", null, items.map((item) => text(item)));
  const shapes = checkedShapes(parts.fired);
  section.append(h("div", { class: "checked-lists" },
    h("div", null, h("h3", null, markShape(known, shapes.fired, null), "Fired"),
      fired ? list(parts.fired, (entry) => h("li", { class: "code" }, entry.kind,
        entry.detail ? h("p", null, entry.detail) : null, entry.reason ? h("p", null, entry.reason) : null)) : h("p", { class: "soft small" }, "None.")),
    h("div", null, h("h3", null, markShape(known, standing.mark, null), known.fact(standing.heading)),
      clear ? list(parts.clear, (kind) => h("li", { class: "code" }, kind)) : h("p", { class: "soft small" }, "None.")),
    h("div", { class: "not-checked" }, h("h3", null, markShape(known, shapes.off, null), "Not checked"),
      off ? notCheckedSections(groupNotChecked(parts.notChecked)).map((section) => [h("h4", null, section.heading), list(section.groups, (group) => h("li", null,
        h("span", { class: "why-head" }, capital(group.reason) + (/[.]$/.test(group.reason) ? "" : ".")),
        h("span", { class: "kinds code" }, group.kinds.map((entry, at) => [
          at ? ", " : "",
          entry.kind + (entry.ranks ? " (" + (entry.ranks.length === 1 ? "rank " : "ranks ") + entry.ranks.join(", ") + ")" : ""),
          h("wbr"),
        ]))))])
        : h("p", { class: "soft small" }, "None."))));
  return section;
}


function setupPart(manifest, known) {
  const setup = setupView(manifest, known.stale ? known.info : null, Date.now());
  const item = (line) => h("li", null, line);
  return h("section", { class: "part setup", "aria-labelledby": "setup-head" }, h("h2", { id: "setup-head" }, setup.heading),
    h("ul", { class: "setup-lines small" }, setup.shown.map(item)),
    setup.folded.length ? h("details", null, h("summary", null, setup.more), h("ul", { class: "setup-lines small" }, setup.folded.map(item))) : null);
}

function factsPart(data, route, known, parts) {
  const summary = data.summary;
  const attempts = [...new Set(data.ranks.map((rank) => rank.attempt).filter((value) => typeof value === "number"))];
  const started = attempts.length ? Math.min(...attempts) : null;
  const facts = [
    ["Ranks", h("span", null, formatStep(rankCount(data.ranks, summary)) + ", ", h("a", { href: routeHash({ view: "ranks", run: route.run }) }, "each rank's state"))],
    ["World size", typeof summary.world_size === "number" ? formatStep(summary.world_size) : "not recorded"],
    ["Latest attempt", started && started > 1e11 ? "started " + utcText(started) + (attempts.length > 1 ? ", its first rank's" : "") : "unknown"],
    ["Steps stored", storedFact({ first: data.first, last: data.last, lastStep: summary.last_step, storedRank: data.storedRank })],
    ["Judged through", known.fact(judgedFact({ parts, pending: data.pending, ranks: judgedRanks(data.ranks, data.reports), judged: data.judged, last: data.last, omitted: data.summary.ranks_omitted }))],
  ];
  if (summary.project) facts.push(["Project", h("span", { class: "code" }, String(summary.project))]);
  if (summary.name) facts.push(["Name", h("span", { class: "code" }, String(summary.name))]);
  const list = h("dl", { class: "facts" });
  for (const [term, value] of facts) list.append(h("dt", null, term), h("dd", null, value));
  return h("section", { class: "part", "aria-labelledby": "facts-head" }, h("h2", { id: "facts-head" }, "The run"), list);
}


