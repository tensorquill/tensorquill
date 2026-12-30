/** @import { DetectorRow, DetectorRegister, DetectorFilter } from "../../../types/register" */
/** @import { Incident } from "../../../types/evidence" */
import { h, on, s, incidentHref } from "../dom.js";
import { CLASSES, formatStep, incidentKey, plural, routeHash } from "../logic.js";
import { rankList } from "../logic/words.js";
import { incidentStepLabel } from "../logic/incidents.js";
import { coverageLabels, detectorLabel, detectorReach, detectorStates, detectorStatus, detectorStep, detectorSummary, filterDetectors } from "../logic/register.js";
import { capital } from "./common.js";

/** @param {string} run @param {Incident} item @param {Incident} [selected] */
function eventLink(run, item, selected) {
  const step = detectorStep(item);
  const key = incidentKey(item);
  const label = [detectorReach(item), item.step == null ? null : incidentStepLabel(item, step, step)].filter(Boolean).join(" · ");
  if (key == null || (item.step != null && step == null)) return h("span", null, capital(label || "Finding unavailable"));
  return h("a", { class: "detector-event", href: incidentHref(run, key), "aria-current": item === selected ? "true" : null }, capital(label || "Open finding"),
    s("svg", { width: 16, height: 16, viewBox: "0 0 20 20", "aria-hidden": "true" },
      s("path", { d: "M4 10h12m-5-5 5 5-5 5", stroke: "currentColor", "stroke-width": 1.65,
        "stroke-linecap": "round", "stroke-linejoin": "round", fill: "none" })));
}

/** @param {number} groups @param {number|null} occurrences @param {number|null} [total] */
function counts(groups, occurrences, total = groups) {
  const listed = total === null ? plural(groups, "group listed", "groups listed") + " · total unknown"
    : total === groups ? plural(groups, "group", "groups") : groups + " of " + plural(total, "group listed", "groups listed");
  return listed + " · " +
    (occurrences === null ? "Occurrences unknown" : plural(occurrences, "listed occurrence", "listed occurrences"));
}

const columns = ["Detector", "Findings", "Coverage", "Eligible ranks", "Through step"];

/** @param {ReturnType<typeof detectorStatus>} status */
function badge(status) {
  /** @type {Record<string, string>} */
  const strokes = {
    clear: "M3 8l3 3 7-7", checked: "M3 5h10M3 8h7M3 11h5",
    not_configured: "M4 8h8", warming: "M8 4v4l3 2", pending: "M8 4v4l3 2",
  };
  const path = strokes[status] ?? "M8 4v5m0 3v.1";
  return h("strong", { class: "detector-status", "data-coverage": status },
    s("svg", { width: 14, height: 14, viewBox: "0 0 16 16", "aria-hidden": "true", fill: "none", stroke: "currentColor" },
      status !== "checked" && s("circle", { cx: 8, cy: 8, r: 7, "stroke-width": 1.4 }),
      s("path", { d: path, "stroke-width": 1.7, "stroke-linecap": "round", "stroke-linejoin": "round" })),
    coverageLabels[status]);
}

/** @param {string} run @param {DetectorRow} row @param {number|null} checked @param {Incident} [selected] */
function detectorRow(run, row, checked, selected) {
  const reach = row.expected.length ? row.eligible.length + " of " + row.expected.length : "—";
  return h("tr", { class: "detector-row", "data-state": row.state },
    h("th", { scope: "row" }, row.name,
      h("span", null, h("span", { class: "detector-class", "data-class": row.cls }, capital(row.cls)),
        row.registered ? h("code", null, row.kind) : "Unregistered")),
    h("td", { "data-label": columns[1] }, row.groups || row.groupsTotal !== 0 ? [
      row.members.map(({ item, age, note }) => h("div", { class: "detector-member" },
        eventLink(run, item, selected), age && h("span", { class: "detector-age" }, age), note && h("span", null, note))),
      row.registered && row.affected.length && row.groups === row.groupsTotal && row.occurrences != null ?
        h("details", { class: "detector-counts", "data-fold": "affected-" + row.kind }, h("summary", null, counts(row.groups, row.occurrences)),
          h("span", null, "Affected " + rankList(row.affected))) :
        [h("strong", null, counts(row.groups, row.occurrences, row.groupsTotal)),
          row.affected.length ? h("span", null, "Affected " + rankList(row.affected)) : null],
    ] : row.localGroups ? null : "—",
    row.localGroups ? h("div", { class: "detector-supplied" },
      h("strong", null, "User supplied · ", counts(row.localGroups, row.localOccurrences)),
      row.localAffected.length ? h("span", null, "Affected " + rankList(row.localAffected)) : null) : null),
    h("td", { "data-label": columns[2] }, badge(detectorStatus(row, checked)),
      row.reasons.map(reason => h("span", { class: "detector-reason" }, reason)),
      row.local.map(note => h("span", { class: "detector-local" }, note))),
    h("td", { "data-label": columns[3] }, reach, row.eligible.length ? h("span", null, capital(rankList(row.eligible))) : null),
    h("td", { class: "detector-through", "data-label": columns[4] }, row.through === null ? "—" : formatStep(row.through)));
}

/** @param {string} name @param {string} title @param {[string, string][]} options @param {string} [current] */
function choice(name, title, options, current) {
  const select = h("select", { id: "detector-" + name, "aria-label": title },
    h("option", { value: "" }, title),
    options.map(([value, text]) => h("option", { value }, text)));
  select.value = current ?? "";
  return select;
}

export function detectorIds() {
  return h("label", { class: "detector-ids" }, h("input", { id: "detector-ids", type: "checkbox" }), "Show IDs");
}

/** @param {DetectorRegister} model */
export function detectorOverview(model) {
  const totals = detectorSummary(model);
  /** @param {string} label @param {number|null} value @param {string} role */
  const count = (label, value, role) => h("div", { class: "detector-count", "data-role": value ? role : null },
    h("dt", null, label), h("dd", null, value == null ? "Unknown" : formatStep(value)));
  return h("div", { class: "detector-summary" },
    h("div", null, h("span", { id: "listed-counts" }, "Listed server findings"), h("dl", { "aria-labelledby": "listed-counts" },
      totals.invariant > 0 && count(totals.invariant === 1 ? "Invariant broken" : "Invariants broken", totals.invariant, "broken"),
      count(totals.anomaly === 1 ? "Anomaly" : "Anomalies", totals.anomaly, "anomalies"),
      count(totals.observation === 1 ? "Observation" : "Observations", totals.observation, "observations"),
      totals.unknown > 0 && count("Unclassified", totals.unknown, "other"))),
    h("div", null, h("span", { id: "coverage-counts" }, "All " + model.total + " detector kinds"), h("dl", { "aria-labelledby": "coverage-counts" },
      count("Checked and clear", totals.clear, "checked"), count("Not fully checked", totals.unchecked, "gaps"))));
}

/** @type {WeakMap<DetectorFilter, Set<string | null>>} */
const disclosed = new WeakMap();

/** @param {string} run @param {DetectorRegister} model @param {DetectorFilter} filter @param {HTMLElement} notes @param {Incident} [selected] @param {Set<string | null>} [expanded] */
export function registerView(run, model, filter, notes, selected, expanded) {
  const saved = disclosed.get(filter) ?? new Set();
  disclosed.set(filter, saved);
  for (const key of expanded ?? []) if (key?.startsWith("affected-")) saved.add(key);
  const search = h("input", { id: "detector-search", class: "detector-search", type: "search",
    placeholder: "Find a detector", "aria-label": "Find a detector", autocomplete: "off" });
  search.value = filter.query ?? "";
  const cls = choice("class", "All classes", [...CLASSES, "unknown"].map(value => [value, capital(value)]), filter.cls);
  const state = choice("state", "All states", Object.entries(detectorStates), filter.state);
  const ranks = new Set(model.ranks);
  if (filter.rank != null) ranks.add(filter.rank);
  const rank = choice("rank", "All ranks", Array.from(ranks, n => [String(n), "Rank " + n]), filter.rank?.toString());
  const reset = h("button", { id: "detector-reset", class: "detector-reset", type: "button" }, "Reset filters");
  const body = h("tbody");
  const matches = h("span", { class: "small soft", role: "status" });
  /** @param {HTMLDetailsElement} fold */
  const remember = fold => {
    const key = fold.getAttribute("data-fold");
    if (fold.open) saved.add(key);
    else saved.delete(key);
  };
  const disclosures = () => /** @type {NodeListOf<HTMLDetailsElement>} */ (body.querySelectorAll(".detector-counts"));
  function update() {
    for (const fold of disclosures()) remember(fold);
    Object.assign(filter, { query: search.value, cls: cls.value, state: state.value, rank: rank.value ? Number(rank.value) : undefined });
    const rows = filterDetectors(model.rows, filter);
    matches.textContent = rows.length ? rows.length + " shown" : "No matches. Reset filters to see all detectors.";
    body.replaceChildren(...rows.map(row => detectorRow(run, row, model.checked, selected)));
    for (const fold of disclosures()) {
      fold.open = saved.has(fold.getAttribute("data-fold"));
      on(fold, "toggle", () => { if (fold.isConnected) remember(fold); });
    }
  }
  on(search, "input", update);
  for (const select of [cls, state, rank]) on(select, "change", update);
  on(reset, "click", () => {
    search.value = cls.value = state.value = rank.value = "";
    update();
    search.focus();
  });
  update();
  return h("section", { class: "part detectors", "aria-labelledby": "detector-head" },
    h("div", { class: "detector-heading" }, h("h2", { id: "detector-head" }, "Detectors"),
      h("strong", { class: "detector-total" }, model.checked == null ? model.total + " kinds · checked count unknown" :
        [model.checked + " of " + model.total + " checked",
          h("meter", { min: 0, max: model.total, value: model.checked, "aria-hidden": "true" })]),
      h("span", null, "Server · ", plural(model.fired, "registered kind", "registered kinds") + " with findings · " + counts(model.groups, model.occurrences, model.groupsTotal)),
      h("a", { class: "detector-ranks", href: routeHash({ view: "ranks", run }) }, "View ranks")),
    notes,
    h("div", { class: "detector-filters" }, search, cls, state, rank, reset, detectorIds(), matches),
    h("table", { "aria-labelledby": "detector-head" },
      h("thead", null, h("tr", null, columns.map(text => h("th", { scope: "col" }, text)))), body));
}

/** @param {string} run @param {Incident[]} items @param {Incident} selected @param {Element} coverage */
export function detectorContext(run, items, selected, coverage) {
  const links = h("div", { class: "detector-links" },
    h("a", { class: "detector-index", href: routeHash({ view: "incidents", run }) }, "All detectors and gaps"),
    h("a", { class: "detector-ranks", href: routeHash({ view: "ranks", run }) }, "View ranks"));
  return h("aside", { class: "detector-context", "aria-label": "Detector coverage" }, coverage, links,
    h("details", { class: "detector-findings", "data-fold": "detector-findings" }, h("summary", null, "Findings in this run"),
      h("ul", null, items.map(item => h("li", { "aria-current": item === selected ? "true" : null },
        h("span", { class: "code" }, detectorLabel(item)), eventLink(run, item))))));
}
