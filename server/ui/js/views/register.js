/** @import { DetectorRow, DetectorRegister, DetectorFilter } from "../../../types/register" */
/** @import { Incident } from "../../../types/evidence" */
import { h, on, incidentHref } from "../dom.js";
import { CLASSES, formatStep, incidentKey, LIVENESS_KINDS, plural, routeHash, stepText } from "../logic.js";
import { rankList } from "../logic/words.js";
import { detectorLabel, detectorReach, detectorStates, detectorStep, filterDetectors } from "../logic/register.js";
import { capital } from "./common.js";

/** @param {string} run @param {Incident} item */
function eventLink(run, item) {
  const step = detectorStep(item);
  const key = incidentKey(item);
  const label = [detectorReach(item), item.step == null ? null : stepText(step, step)].filter(Boolean).join(" · ");
  if (key == null || (item.step != null && step == null)) return h("span", null, capital(label || "Finding unavailable"));
  const href = LIVENESS_KINDS.includes(item.kind) ? routeHash({ view: "ranks", run }) : incidentHref(run, key);
  return h("a", { class: "detector-event", href }, capital(label || "Open finding"));
}

/** @param {number} groups @param {number|null} occurrences @param {number|null} [total] */
function counts(groups, occurrences, total = groups) {
  const listed = total === null ? plural(groups, "group listed", "groups listed") + " · total unknown"
    : total === groups ? plural(groups, "group", "groups") : groups + " of " + plural(total, "group listed", "groups listed");
  return listed + " · " +
    (occurrences === null ? "Occurrences unknown" : plural(occurrences, "listed occurrence", "listed occurrences"));
}

/** @param {string} run @param {DetectorRow} row */
function detectorRow(run, row) {
  const reach = row.expected.length ? row.eligible.length + " of " + row.expected.length : "—";
  return h("tr", { class: "detector-row", "data-state": row.state },
    h("th", { scope: "row" }, row.name,
      h("span", null, capital(row.cls), row.registered ? [" · ", h("code", null, row.kind)] : " · Unregistered")),
    h("td", null, row.groups || row.groupsTotal !== 0 ? [
      h("strong", null, counts(row.groups, row.occurrences, row.groupsTotal)),
      row.affected.length ? h("span", null, "Affected " + rankList(row.affected)) : null,
      row.members.map(({ item, age, note }) => h("div", { class: "detector-member" },
        eventLink(run, item), age && h("span", { class: "detector-age" }, age), note && h("span", null, note))),
    ] : row.localGroups ? null : "—",
    row.localGroups ? h("div", { class: "detector-supplied" },
      h("strong", null, "User supplied · ", counts(row.localGroups, row.localOccurrences)),
      row.localAffected.length ? h("span", null, "Affected " + rankList(row.localAffected)) : null) : null),
    h("td", null, h("strong", null, detectorStates[row.state]),
      row.reasons.map(reason => h("span", { class: "detector-reason" }, reason)),
      row.local.map(note => h("span", { class: "detector-local" }, note))),
    h("td", null, reach, row.eligible.length ? h("span", null, capital(rankList(row.eligible))) : null),
    h("td", { class: "detector-through" }, row.through === null ? "—" : formatStep(row.through)));
}

/** @param {string} name @param {string} title @param {[string, string][]} options @param {string} [current] */
function choice(name, title, options, current) {
  const select = h("select", { id: "detector-" + name, "aria-label": title },
    h("option", { value: "" }, title),
    options.map(([value, text]) => h("option", { value }, text)));
  select.value = current ?? "";
  return select;
}

/** @param {string} run @param {DetectorRegister} model @param {DetectorFilter} filter @param {HTMLElement} notes */
export function registerView(run, model, filter, notes) {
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
  function update() {
    Object.assign(filter, { query: search.value, cls: cls.value, state: state.value, rank: rank.value ? Number(rank.value) : undefined });
    const rows = filterDetectors(model.rows, filter);
    matches.textContent = rows.length ? rows.length + " shown" : "No matches. Reset filters to see all detectors.";
    body.replaceChildren(...rows.map(row => detectorRow(run, row)));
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
      h("strong", { class: "detector-total" }, model.checked == null ? model.total + " kinds · checked count unknown" : model.checked + " of " + model.total + " checked"),
      h("span", null, "Server · ", plural(model.fired, "registered kind", "registered kinds") + " with findings · " + counts(model.groups, model.occurrences, model.groupsTotal)),
      h("a", { class: "detector-ranks", href: routeHash({ view: "ranks", run }) }, "View ranks")),
    notes,
    h("div", { class: "detector-filters" }, search, cls, state, rank, reset, matches),
    h("table", { "aria-labelledby": "detector-head" },
      h("thead", null, h("tr", null, ["Detector", "Findings", "Coverage", "Eligible ranks", "Through step"].map(text => h("th", { scope: "col" }, text)))), body));
}

/** @param {string} run @param {Incident[]} items @param {Incident} selected @param {Element} coverage */
export function detectorContext(run, items, selected, coverage) {
  const links = h("div", { class: "detector-links" },
    h("a", { class: "detector-index", href: routeHash({ view: "incidents", run }) }, "All detectors and gaps"),
    h("a", { class: "detector-ranks", href: routeHash({ view: "ranks", run }) }, "View ranks"));
  return h("aside", { class: "detector-context", "aria-label": "Detector coverage" }, coverage, links,
    h("details", { "data-fold": "detector-findings" }, h("summary", null, "Findings in this run"),
      h("ul", null, items.map(item => h("li", { "aria-current": item === selected ? "true" : null },
        h("span", { class: "code" }, detectorLabel(item)), eventLink(run, item))))));
}
