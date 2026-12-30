import { h, on, s } from "../dom.js";
import { recoveryReader } from "../recovery-data.js";
import { ReadFailure } from "../api.js";
import { retryDelay, setupView, utcText } from "../logic.js";
import { checkpointOverview, recoveryEvidence, recoverySelection } from "../logic/recovery.js";
/** @import { WorkspaceContext } from "../../../types/app.js" */
/** @import { RecoveryCatalog, RecoveryCursor } from "../../../types/recovery-data.js" */

/** @import { SetupEvidence, RecoveryEvidence, RecoveryRow } from "../../../types/recovery.js" */

/** @param {string} title @param {string[]} columns @param {HTMLElement[]} rows */
function table(title, columns, rows) {
  return h("div", { class: "local-scroll", role: "region", tabindex: 0, "aria-label": title },
    h("table", { "aria-label": title },
      h("thead", null, h("tr", null, columns.map((name) => h("th", { scope: "col" }, name)))),
      h("tbody", null, rows)));
}

/** @param {ReturnType<typeof setupView>} info @param {HTMLElement} [history] */
export function setupLines(info, history) {
  /** @param {string[]} lines */
  const list = (lines) => h("ul", { class: "setup-lines small" }, lines.map((line) => h("li", null, line)));
  return h("div", null, list(info.shown.slice(0, info.introCount)), history, list(info.shown.slice(info.introCount)),
    info.folded.length ? h("details", { "data-history": "manifest" }, h("summary", null, info.more), list(info.folded)) : null);
}

/** @param {string} preview @param {string | undefined} full @param {string[]} key */
function setupValue(preview, full, key) {
  return full ? h("details", { class: "setup-value", "data-history": JSON.stringify(key) },
    h("summary", null, preview), h("div", null, full)) : preview;
}

/** @param {SetupEvidence} setup */
export function setupHistory(setup) {
  const { omitted, reason, starts, comparisons } = setup;
  return h("section", { class: "origin small" }, h("h3", null, "Attempt history"),
    reason && h("p", { class: "local-caution" }, reason),
    omitted.map((line) => h("p", null, line)),
    comparisons.map(({ before, after, same, changed, notComparable, fields }) =>
      h("details", { "data-history": before + "/" + after }, h("summary", null, "Attempt ", before, " to ", after,
        h("span", null, changed, " changed · ", same, " equal · ", notComparable, " incomparable")),
      (/** @type {const} */ (["changed","same","not_comparable"])).map(result => {
        const rows = fields.filter(field => field.result === result);
        if (!rows.length) return null;
        const name = result === "changed" ? "Changed" : result === "same" ? "Unchanged" : "Incomparable";
        const values = table(name + " · " + before + " to " + after, ["Field", "Attempt " + before, "Attempt " + after, "Result"],
          rows.map(field => h("tr", { class: result === "changed" && "changed" }, h("td", null, field.name),
            h("td", null, setupValue(field.before, field.beforeExpanded, [before, after, field.name, "before"])),
            h("td", null, setupValue(field.after, field.afterExpanded, [before, after, field.name, "after"])),
            h("td", null, name))));
        return result === "changed" ? values : h("details", { "data-history": before + "/" + after + "/" + result },
          h("summary", null, name + " · " + rows.length), values);
      }))),
    starts.map(({ attempt, scope, fields, omitted }) =>
      h("details", { "data-history": attempt }, h("summary", null, "Attempt ", attempt, " · ", scope,
        omitted.map((line) => h("span", null, line))),
      table("Origin of attempt " + attempt, ["Field", "Source", "Value", "Basis"],
        fields.map(({ name, state, value, expanded, basis, reason }) => h("tr", null, h("td", null, name),
          h("td", null, state), h("td", null, setupValue(value, expanded, [attempt, name])), h("td", null, basis, reason && h("div", null, reason))))))));
}

/** @import { Inspection } from "../../../types/selection.js" */

/** @param {string} label @param {() => void} action @param {string} [cls] */
function button(label, action, cls) {
  return on(h("button", { type: "button", class: cls }, label), "click", action);
}

/** @param {[string,string][]} fields */
function facts(fields) {
  return h("dl", { class: "checkpoint-facts" }, fields.map(([name, value]) =>
    h("div", null, h("dt", null, name), h("dd", null, value))));
}

/** @param {RecoveryRow} row @param {Map<string,RecoveryRow>} events @param {(row:RecoveryRow) => void} pin */
function eventDetail(row, events, pin) {
  /** @param {string} key @param {string} label */
  function jump(key, label) {
    const parent = events.get(key);
    return parent && button(label + " " + parent.eventId + " · Rank " + parent.rank + " · Attempt " + parent.attempt, () => pin(parent));
  }
  return h("div", { class: "checkpoint-detail" },
    h("div", { class: "grid-bar" }, h("h3", null, row.kind === "load" ? "Load " : "Save ", row.eventId, " · Rank ", row.rank, " · Attempt ", row.attempt),
      row.parentKey && jump(row.parentKey, "Parent save"), row.candidates.map((key) => jump(key, "Candidate save"))),
    facts(row.details),
    row.components.length ? table("Checkpoint components", ["Component", "Slot", "Saved", "Loaded", "After load", "Result"],
      row.components.map((part) => h("tr", null,
        h("td", null, part.name, part.details.length ? h("details", { "data-history": JSON.stringify([row.key, part.name, part.slot]) },
          h("summary", null, "Evidence"), row.kind === "load" && h("p", null, "Saved / loaded / after load"), facts(part.details)) : null),
        h("td", null, part.slot), h("td", null, part.saved), h("td", null, part.loaded),
        h("td", null, part.post), h("td", { "data-result": part.result }, part.result)))) : null);
}

/** @param {RecoveryEvidence} model @param {Inspection} inspect @param {string|null} [focusedEvent] */
export function timeline(model, inspect, focusedEvent) {
  const element = h("section", { class: "timeline small" },
    model.gaps.map((gap) => h("p", { class: "local-caution" }, gap)));
  const attempts = h("div", { class: "attempt-spans" });
  if (model.spans.length) {
    if (model.spans.length > 1 || model.spans.some(row => row.displaced || row.resumeStep != null)) {
      attempts.append(h("h3", null, "Training step ranges by rank"));
      for (const {rank, order, range, band, rollback, resume, displaced} of model.spans) {
        attempts.append(h("div", { class: "attempt-band" },
          h("strong", null, "Rank ", rank, " · Order ", order), h("span", null, range),
          band ? s("svg", { viewBox: "0 0 200 16", preserveAspectRatio: "none", "aria-hidden": "true" },
            s("rect", { width: 200, height: 6, y: 5, fill: "var(--rule)" }),
            s("rect", { x: band.from * 200, width: (band.to - band.from) * 200, height: 6, y: 5, fill: "var(--loss)" }),
            band.rollback != null && s("rect", { x: band.rollback * 200, width: (band.to - band.rollback) * 200, height: 8, y: 4, fill: "var(--anomaly)" }),
            band.resume != null && s("rect", { x: Math.min(198,band.resume * 200), width: 2, height: 16, fill: "var(--cursor)" })) : h("span"),
          h("span", { class: displaced ? "local-caution" : "" }, "Rollback · ", rollback), h("span", null, "Resume · ", resume)));
      }
    }
    attempts.append(h("details", { "data-history":"attempts" }, h("summary", null, "Exact attempt history"),
      table("Attempt history", ["Rank", "Attempt", "Order", "Training steps", "Rollback", "Resume"],
        model.spans.map((span) => h("tr", null, h("td", null, span.rank), h("td", null, span.attempt),
          h("td", null, span.order), h("td", null, span.range), h("td", { class: span.displaced && "rollback" }, span.rollback),
          h("td", null, span.resume))))));
  }
  let active = true;
  const releaseHistory = inspect.history(model.run, model.generation, model.rows.map((row) => row.target));
  const events = new Map(model.rows.map((row) => [row.key, row]));
  /** @type {Map<string,HTMLButtonElement>} */
  const buttons = new Map();
  /** @type {Map<string,HTMLButtonElement>} */
  const marks = new Map();
  const overview = checkpointOverview(model);
  const rail = h("div", { class: "history-rail", role: "group", "aria-label": "Checkpoint events in list order" });
  const detail = h("div");
  const label = h("span", { role: "status" });
  /** @param {RecoveryRow|null} row */
  function pin(row) {
    if (!row || !active) return;
    inspect.choose("pin", row.target);
    (page.contains(document.activeElement) ? buttons : marks).get(row.key)?.scrollIntoView?.({ block: "nearest", inline: "nearest" });
  }
  const previous = button("Previous event", () => pin(selection.previous));
  const next = button("Next event", () => pin(selection.next), "next-event");
  let selection = recoverySelection(model, inspect.current());
  const rows = model.rows;
  const page = h("div", { class: "checkpoint-events" });
  const range = h("span", { role: "status" });
  const back = button("Previous rows", () => show(offset - 100));
  const forward = button("Next rows", () => show(offset + 100));
  let offset = -1;
  const controls = h("div", { class: "grid-bar" }, label, previous, next);
  if (rows.length) element.append(
    h("div", { class: "checkpoint-counts" }, h("span", { class: "soft small" }, "In this window"),
      h("span", null, h("strong", null, overview.saves), overview.saves === 1 ? " save" : " saves"),
      h("span", null, h("strong", null, overview.receipts), overview.receipts === 1 ? " completion receipt" : " completion receipts"),
      h("span", null, h("strong", null, overview.loads), overview.loads === 1 ? " load" : " loads"),
      overview.restoration && h("span", null, "Load components · ", overview.restoration)),
    h("p", { class: "history-scope" }, overview.scope && overview.scope + " · ", "Event order"),
    rail, controls, detail, h("details", { "data-history": "events" }, h("summary", null, "Exact checkpoint records"), page));
  else element.append(label, h("p", null, "No save or load events in this window. Check the checkpoint recording."));
  if (model.spans.length) element.append(attempts);
  if (rows.length > 100) controls.append(range, back, forward);

  /** @param {number} start */
  function show(start) {
    if (!active || start < 0 || start >= rows.length || offset === start) return;
    offset = start;
    buttons.clear();
    marks.clear();
    rail.replaceChildren();
    rail.scrollLeft = 0;
    range.textContent = (start + 1) + "–" + Math.min(start + 100, rows.length) + " of " + rows.length;
    back.disabled = !start;
    forward.disabled = start + 100 >= rows.length;
    page.replaceChildren(table("Checkpoint events", ["Event", "Rank", "Attempt", "Ordinal", "Position", "Saved position", "Attached step", "Receipt", "Parent", "Attachment history"],
      rows.slice(start, start + 100).map((row, index) => {
        const pick = button((row.kind === "save" ? "Save " : "Load ") + row.eventId, () => pin(row), "event-pick");
        buttons.set(row.key, pick);
        pick.setAttribute("data-event", row.key);
        pick.setAttribute("data-kind", row.kind);
        pick.setAttribute("aria-label", pick.textContent + " · Rank " + row.rank + " · Attempt " + row.attempt);
        const marker = button("", () => pin(row), "history-point");
        marker.setAttribute("data-kind", row.kind);
        marker.setAttribute("data-event", "rail/" + row.key);
        marker.setAttribute("aria-label", [pick.getAttribute("aria-label"), row.position, row.receipt,
          row.link && "Parent " + row.link, row.displaced == null ? "History unknown" : row.displaced && "Displaced"].filter(Boolean).join(" · "));
        marker.append(h("strong", null, row.kind === "save" ? "Save" : "Load"), h("span", null, row.position));
        if (!overview.scope) marker.append(h("small", null, "Rank " + row.rank + " · Attempt " + row.attempt));
        if (row.receipt) marker.append(h("small", null, row.receipt));
        if (row.link) marker.append(h("small", null, "Parent " + row.link));
        if (row.displaced !== false) marker.append(h("small", { class: "local-caution" }, row.displaced ? "Displaced" : "History unknown"));
        marks.set(row.key, marker);
        rail.append(marker);
        on(marker, "keydown", event => {
          if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") return;
          event.preventDefault();
          event.stopPropagation();
          const neighbor = rows[start + index + (event.key === "ArrowLeft" ? -1 : 1)];
          if (neighbor && active) {
            pin(neighbor);
            marks.get(neighbor.key)?.focus();
          }
        });
        for (const target of [marker, pick]) on(target, "pointerenter", () => {
          if (!active || inspect.current().pin) return;
          inspect.hover(row.target);
        });
        on(pick, "keydown", (event) => {
          if (event.key !== "ArrowUp" && event.key !== "ArrowDown") return;
          event.preventDefault();
          event.stopPropagation();
          const next = rows[start + index + (event.key === "ArrowUp" ? -1 : 1)];
          if (!next) return;
          pin(next);
          buttons.get(next.key)?.focus();
        });
        return h("tr", null, h("td", null, pick), h("td", null, row.rank), h("td", null, row.attempt),
          h("td", null, row.ordinal), h("td", null, row.position), h("td", null, row.savedPosition),
          h("td", null, row.attached), h("td", null, row.receipt), h("td", null, row.link),
          h("td", { class: row.displaced && "rollback" }, row.displaced == null ? "Unknown" : row.displaced ? "Displaced" : "Retained"));
      })));
    mark();
  }

  function mark() {
    const state = inspect.current();
    for (const [key, pick] of buttons) {
      marks.get(key)?.setAttribute("aria-pressed", String(!!state.pin && selection.selected?.key === key));
      marks.get(key)?.classList.toggle("preview", !!state.preview && selection.selected?.key === key);
      pick.setAttribute("aria-pressed", String(!!state.pin && selection.selected?.key === key));
      pick.classList.toggle("preview", !!state.preview && selection.selected?.key === key);
    }
  }
  const index = focusedEvent ? rows.findIndex(row => row.key === focusedEvent || "rail/" + row.key === focusedEvent) : -1;
  let restoring = index >= 0;
  show(restoring ? Math.floor(index / 100) * 100 : 0);
  /** @type {RecoveryRow | null} */
  let displayed = null;
  const release = inspect.watch((state) => {
    selection = recoverySelection(model, state);
    const { selected, lost } = selection;
    const focusedButton = document.activeElement;
    previous.disabled = !selection.previous;
    next.disabled = !selection.next;
    if (!restoring && selected && !buttons.has(selected.key)) show(Math.floor(rows.indexOf(selected) / 100) * 100);
    restoring = false;
    if (selected && (next.disabled && focusedButton === next || previous.disabled && focusedButton === previous)) {
      marks.get(selected.key)?.focus();
    }
    label.textContent = lost ? "Selected event unavailable in this window." : selected ?
      (state.pin ? "Selected " : "Preview ") + selected.kind + " " + selected.eventId + " · " + selected.position : "Choose an event to inspect its evidence.";
    mark();
    if (selected !== displayed) {
      const focused = detail.contains(document.activeElement);
      detail.replaceChildren(...(selected ? [eventDetail(selected, events, pin)] : []));
      if (focused && selected) marks.get(selected.key)?.focus();
      displayed = selected;
    }
  });
  return { element, release() {
    active = false;
    release();
    releaseHistory();
  } };
}

/** @param {HTMLElement} root */
function keepPosition(root) {
  const focused = document.activeElement;
  const active = /** @type {HTMLElement|null} */ (root.contains(focused) ? focused : null);
  const top = active?.getBoundingClientRect?.().top;
  const scrolls = () => [...root.querySelectorAll(".local-scroll"), ...root.querySelectorAll(".history-rail")];
  const positions = new Map(scrolls().map((node) =>
    [node.getAttribute("aria-label"), { left: node.scrollLeft, top: node.scrollTop }]));
  /** @param {HTMLElement | null} [replacement] */
  return (replacement) => {
    for (const node of scrolls()) {
      const saved = positions.get(node.getAttribute("aria-label"));
      if (saved) {
        node.scrollLeft = saved.left;
        node.scrollTop = saved.top;
      }
    }
    const target = replacement ?? active;
    if (target && root.contains(target)) {
      target.focus({ preventScroll: true });
      if (target.classList.contains("history-point")) target.scrollIntoView?.({ block: "nearest", inline: "nearest" });
      if (top != null && root.isConnected) {
        const delta = target.getBoundingClientRect().top - top;
        const drawer = target.closest("dialog");
        if (drawer) drawer.scrollTop += delta;
        else if (delta) window.scrollBy(0, delta);
      }
    }
  };
}

/** @param {string} run @param {WorkspaceContext} ctx @param {Parameters<typeof recoveryReader>[1]} [request]
 * @param {(catalog: RecoveryCatalog) => SetupEvidence} [setup] */
export function recoveryPanel(run, ctx, request, setup) {
  const reader = recoveryReader(run, request);
  const note = h("span", { role: "status" });
  const content = h("div");
  const more = button("Next window", () => load(cursor));
  const reload = button("Refresh", () => load(null, true));
  const bar = h("div", { class: "grid-bar small" }, note, more, reload);
  const element = h("details", { class: "recovery local-panel" },
    h("summary", { id: "recovery-head" },
      s("svg", { viewBox: "0 0 20 20", width: 20, height: 20, "aria-hidden": "true" },
        s("path", { d: "M3 10a7 7 0 1 1 2 5 M3 5v5h5 M10 6v4l3 2" })),
      "Checkpoints and restoration"), bar, content);
  const drawer = h("div", { class: "origin-history" });
  if (setup) drawer.append(bar, content);
  more.hidden = true;
  let revision = 0;
  let visible = !setup && ctx.place.recovery !== false;
  element.open = visible;
  let busy = false;
  let failures = 0;
  let retryAt = 0;
  let generation = "";
  let at = 0;
  /** @type {RecoveryCursor|null} */
  let cursor = null;
  /** @type {(() => void) | undefined} */
  let release;
  function stale() {
    revision++;
    reader.cancel();
    busy = false;
    more.hidden = true;
    release?.();
    release = undefined;
    generation = "";
    if (!setup) content.setAttribute("inert", "");
    note.setAttribute("data-stale", "true");
    note.textContent = at ? "Earlier results from " + utcText(at) : "History unavailable.";
  }
  /** @param {RecoveryCursor|null} next @param {boolean} [force] */
  async function load(next, force) {
    if (!visible || !ctx.current() || document.hidden || !force && (busy || Date.now() < retryAt)) return;
    const mine = ++revision;
    busy = true;
    more.disabled = true;
    note.textContent = at ? "Refreshing results from " + utcText(at) : "Reading history…";
    try {
      const current = force ? null : generation || null;
      const result = await (setup ? reader.setup(current) : reader.load(next, next ? null : current));
      if (mine !== revision || !ctx.current() || !result) return;
      if (!("unchanged" in result)) {
        release?.();
        const active = document.activeElement;
        const focused = content.contains(active);
        const restorePosition = keepPosition(content);
        const event = focused && active?.getAttribute("data-event");
        const opened = new Set();
        let focus;
        for (const fold of content.querySelectorAll("details")) {
          if (fold.open) opened.add(fold.getAttribute("data-history"));
          if (fold.contains(active)) focus = fold.getAttribute("data-history");
        }
        if (setup) {
          const origin = setup(result.catalog);
          const history = setupHistory(origin);
          content.replaceChildren(origin.manifest ? setupLines(setupView(origin.manifest, null, Date.now(), run), history) : history);
        } else {
          const view = timeline(recoveryEvidence(result), ctx.inspect, event || null);
          release = view.release;
          content.replaceChildren(view.element);
        }
        generation = result.generation;
        cursor = result.next;
        content.removeAttribute("inert");
        let restore;
        for (const fold of content.querySelectorAll("details")) {
          const key = fold.getAttribute("data-history");
          fold.open = opened.has(key);
          if (focus && focus === key) restore = fold.querySelector("summary");
        }
        if (event) restore = Array.from(content.querySelectorAll("button")).find(pick => pick.getAttribute("data-event") === event);
        restorePosition(restore);
        if (focused && !restore || !cursor && active === more) reload.focus();
      }
      at = Date.now();
      failures = retryAt = 0;
      more.disabled = false;
      more.hidden = !cursor;
      reload.textContent = cursor || next ? "Refresh from start" : "Refresh";
      note.removeAttribute("data-stale");
      note.textContent = "Read " + utcText(at);
    } catch (error) {
      if (mine !== revision || !ctx.current()) return;
      stale();
      const advice = error instanceof ReadFailure ? error.retryAfter : undefined;
      retryAt = Date.now() + retryDelay(++failures, 5000, ctx.random(), advice);
      note.textContent = (error instanceof ReadFailure && error.status === 409 ? "History changed." : "Read error.") +
        (at ? " Earlier results from " + utcText(at) + "." : "") + " Refresh to retry.";
    } finally {
      if (mine === revision) busy = false;
    }
  }
  function refresh() { return load(null); }
  function close() {
    visible = false;
    stale();
  }
  function open() {
    visible = true;
    return refresh();
  }
  on(element, "toggle", () => {
    if (visible === element.open) return;
    ctx.place.recovery = element.open;
    return element.open ? open() : close();
  });
  function visibility() {
    if (document.hidden) stale();
  }
  document.addEventListener("visibilitychange", visibility);
  ctx.onTeardown(() => {
    document.removeEventListener?.("visibilitychange", visibility);
    close();
  });
  return { element, drawer, open, close, refresh, stale, keepPosition: () => keepPosition(element) };
}
