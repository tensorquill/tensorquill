import { zoomRange } from "../logic/grid.js";
import { expertMap } from "../expert-map.js";
import { h, on } from "../dom.js";
import { expertReader } from "../expert-data.js";
import { catalogFailure } from "../logic/catalog.js";
import { expertGroup, expertMode, expertValues, starvation } from "../logic/experts.js";
import { assignmentLabel, cellValues, measures, percentage, routingCursor, routingGaps, routingGroups, routingPoint, observedPlots, routingRanks, routingSupport, routerMembership } from "../logic/route-view.js";
import { utcText } from "../logic/words.js";
import { ReadFailure } from "../api.js";

/** @import { Calls } from "../expert-data.js" */
/** @import { RunData, WorkspaceContext } from "../../../types/app" */
/** @import { MeasurementRequest } from "../../../types/measurements" */
/** @import { Selection, StepRange } from "../../../types/selection" */
/** @import { RoutingPlot } from "../logic/route-view.js" */
/** @typedef {{router?:string, attemptsOpen?:boolean, after?:string, group?:string, first?:bigint, width?:bigint, calls?:Calls, segment?:string, start?:number, zoom?:StepRange}} Place */
/** @typedef {ReturnType<typeof expertReader>} Reader */
/** @typedef {Extract<Awaited<ReturnType<Reader["catalog"]>>, {items:unknown[]}>} Catalog */
/** @typedef {ReturnType<typeof routingGroups>[number]} Group */

/** @param {string} id @param {string} label @param {()=>void} act */
function button(id, label, act) {
  return on(h("button", { type: "button", id: "expert-" + id }, label), "click", act);
}

/** @param {string} name @param {string[]} columns */
function rows(name, columns) {
  const body = h("tbody");
  const table = h("table", { "aria-label": name },
    h("thead", null, h("tr", null, columns.map((column) => h("th", { scope: "col" }, column)))), body);
  return { body, table };
}

/**
 * @param {RoutingPlot} plot @param {WorkspaceContext} ctx @param {Place} state @param {()=>boolean} active
 */
function detail(plot, ctx, state, active) {
  const { segment, range, origin } = plot;
  const reading = h("p", { class: "expert-reading", role: "status", id: "expert-reading" });
  const heat = segment.columns.some(c => c.cells[0]?.heat !== undefined);
  const counts = rows("Expert assignments", ["Expert", "Count", "Share", "Score", "Left out", "Loss · sum / support",
    ...(heat ? ["Heat"] : [])]);
  const scale = heat ? h("p", { id: "expert-heat", class: "small soft" },
    "Heat measures relative load · log₂(share / equal share) ÷ 3, clipped to −1…1. The map shows counts.") : null;
  if (scale) counts.table.setAttribute("aria-describedby", "expert-heat");
  const totals = rows("Routing measures", ["Measure", "Step", "Window"]);
  const scroll = h("div", { class: "expert-table local-scroll", tabindex: 0, role: "region", "aria-label": "Exact counts" }, counts.table);
  const issues = h("p", { class: "small" });
  const summary = measures(segment.window);
  let closed = false;
  const current = () => ctx.inspect.current();
  const map = expertMap(plot, ({ step, expert }, pin) => choose(pin ? "pin" : "preview", step, expert));
  let start = state.start && state.start < map.size ? state.start : 0;
  let zoom = state.zoom && state.zoom.first >= range.first && state.zoom.last <= range.last ? state.zoom : range;
  const previous = button("previous", "Previous experts", () => page(-128));
  const next = button("next", "Next experts", () => page(128));
  const pageLabel = h("strong");
  const field = h("input", { type: "text", id: "expert-step", inputmode: "numeric", autocomplete: "off" });
  const message = h("span", { role: "status" });
  const controls = h("div", { class: "grid-bar expert-controls" }, pageLabel, previous, next, h("label", null, "Step ", field),
    button("pin", "Pin", commit), button("closer", "Zoom in", () => resize(1)),
    button("wider", "Zoom out", () => resize(-1)), button("reset", "Reset zoom", () => resize(0)), message);
  let windowMode = false;
  const toggle = button("window", "Window totals", () => {
    windowMode = !windowMode;
    toggle.setAttribute("aria-pressed", String(windowMode));
    toggle.textContent = windowMode ? "Show step counts" : "Window totals";
    shown = undefined;
    draw(current());
  });
  toggle.hidden = !segment.window;
  toggle.setAttribute("aria-pressed", "false");
  const element = h("div", { class: "expert-panel" }, controls, h("div", { class: "expert-split" },
    h("div", { class: "expert-focus" }, map.element, h("div", { class: "grid-bar" }, reading, toggle), scroll, scale),
    h("div", { class: "expert-measures local-scroll", tabindex: 0, role: "region", "aria-label": "Step and window" }, totals.table)), issues);

  /** @param {"pin"|"move"|"preview"} action @param {string} step @param {number} expert */
  function choose(action, step, expert) {
    if (closed || !active()) return;
    const point = routingPoint(plot, step, expert);
    if (action === "preview") ctx.inspect.hover(point);
    else ctx.inspect.choose(action, point);
  }
  /** @param {number} offset */
  function page(offset) {
    state.start = start += offset;
    previous.hidden = next.hidden = map.size <= 128;
    previous.disabled = start === 0;
    next.disabled = start + 128 >= map.size;
    pageLabel.textContent = "Experts " + (start + 1) + "–" + Math.min(start + 128, map.size) + " of " + map.size;
    if (offset) {
      shown = undefined;
      scroll.scrollTop = 0;
      if (offset > 0 && next.disabled) previous.focus({ preventScroll: true });
      if (offset < 0 && previous.disabled) next.focus({ preventScroll: true });
      draw(current());
    }
    map.draw(zoom, start);
  }
  /** @param {number} direction */
  function resize(direction) {
    const { step } = routingCursor(plot, current());
    state.zoom = zoom = direction ? zoomRange(zoom, step == null ? null : String(BigInt(step) - origin), direction, range) : range;
    map.draw(zoom, start);
  }
  function commit() {
    const value = field.value.trim();
    const end = origin + BigInt(range.last);
    const step = /^-?\d{1,19}$/.test(value) && BigInt(value) >= origin && BigInt(value) <= end ? String(BigInt(value)) : null;
    message.textContent = step == null ? "Enter a step from " + origin + " to " + end + "." : "";
    if (step != null) choose("pin", step, start + 1);
  }
  on(field, "keydown", /** @param {KeyboardEvent} event */ (event) => {
    if (event.key === "Enter") { event.preventDefault(); commit(); }
  });
  on(element, "keydown", /** @param {KeyboardEvent} event */ (event) => {
    if (closed || !active() || event.key !== "Escape" || event.defaultPrevented) return;
    ctx.inspect.choose("escape");
    event.preventDefault();
  });
  on(map.area, "keydown", /** @param {KeyboardEvent} event */ (event) => {
    const { step, expert } = routingCursor(plot, current());
    const row = expert && expert > start && expert <= start + 128 ? expert : start + 1;
    if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
      const entry = event.key === "ArrowRight"
        ? segment.columns.find((c) => step == null || BigInt(c.step) > BigInt(step))
        : segment.columns.findLast((c) => step == null || BigInt(c.step) < BigInt(step));
      if (entry) choose("move", entry.step, row);
    } else if (step != null && (event.key === "ArrowDown" || event.key === "ArrowUp")) {
      const next = row + (event.key === "ArrowDown" ? 1 : -1);
      if (next > start && next <= Math.min(start + 128, map.size)) choose("move", step, next);
    } else if (step != null && event.key === "Enter") choose("pin", step, row);
    else return;
    event.preventDefault();
  });
  /** @type {string|null|undefined} */
  let shown;
  /** @param {Selection} selection */
  function draw(selection) {
    if (closed) return;
    const { step, column, expert, pinned, label, attachments } = routingCursor(plot, selection);
    const offset = step == null ? -1 : Number(BigInt(step) - origin);
    if (offset >= range.first && offset <= range.last && (offset < zoom.first || offset > zoom.last)) resize(0);
    map.cursor({ step, expert, pinned });
    if (document.activeElement !== field) field.value = step ?? "";
    reading.textContent = label;
    if (attachments) reading.append(h("br"), h("span", { class: "small soft" }, attachments));
    if (shown !== step) {
      shown = step;
      const table = windowMode ? segment.window : column;
      counts.table.setAttribute("aria-label", windowMode ? "Window assignments" : "Expert assignments");
      const head = counts.table.querySelectorAll("thead th");
      head[1].textContent = windowMode ? "Window count" : "Count";
      const cells = table?.cells.slice(start, start + 128) ?? [];
      counts.body.replaceChildren(...cells.map((cell) => {
        const pick = button("row-" + cell.expert, String(cell.expert), () => choose("pin", String(step), cell.expert));
        pick.disabled = !column;
        pick.setAttribute("aria-label", "Pin expert " + cell.expert + " at step " + step);
        const row = h("tr", null, h("th", { scope: "row" }, pick), cellValues(cell, heat).map((value) => h("td", null, value)));
        return on(row, "pointerenter", () => { if (column) choose("preview", String(step), cell.expert); });
      }));
      totals.body.replaceChildren(...measures(column).map(([label, value], i) =>
        h("tr", null, h("th", { scope: "row" }, label), h("td", null, value), h("td", null, summary[i][1]))));
      issues.textContent = [...new Set([...(column?.issues ?? []), ...(segment.window?.issues ?? [])])].join(" · ");
    }
    counts.body.querySelector("[aria-current]")?.removeAttribute("aria-current");
    const row = expert == null ? null : counts.body.children[expert - start - 1];
    if (row) {
      row.setAttribute("aria-current", "true");
      if (scroll.clientHeight) {
        const top = scroll.getBoundingClientRect().top;
        const y = row.getBoundingClientRect();
        const heading = counts.table.tHead?.offsetHeight ?? 0;
        if (y.top < top + heading) scroll.scrollTop += y.top - top - heading;
        else if (y.bottom > top + scroll.clientHeight) scroll.scrollTop += y.bottom - top - scroll.clientHeight;
      }
    }
  }
  page(0);
  const unwatch = ctx.inspect.watch(draw);
  return { element, close() { closed = true; unwatch(); map.close(); } };
}

/** @param {string} run @param {WorkspaceContext & {place:{experts?:Place}}} ctx @param {MeasurementRequest} [request] */
export function modelExperts(run, ctx, request) {
  const reader = expertReader(run, request);
  const state = ctx.place.experts ??= {};
  const holder = h("fieldset", { class: "expert-results" });
  const notice = h("p", { role: "status", class: "expert-notice small" });
  const events = h("ul", { class: "expert-events small local-caution", "aria-label": "Reported starvation" });
  const refresh = button("refresh", "Refresh routing", () => load());
  /** @type {string|undefined} */
  let pending;
  const more = button("more", "Next routers", () => {
    if (pending) return load("resume");
    state.after = catalog?.next?.after;
    state.router = undefined;
    return load("next");
  });
  const back = button("back", "First routers", () => {
    state.after = state.router = undefined;
    return load("next");
  });
  back.hidden = true;
  more.hidden = true;
  const router = h("select", { id: "expert-router", "aria-label": "Router" });
  const earlier = button("earlier", "Earlier steps", () => move(-1));
  const later = button("later", "Later steps", () => move(1));
  /** @type {Calls|undefined} */
  let nextCalls;
  const firstCalls = button("first-calls", "First calls", () => calls());
  const moreCalls = button("more-calls", "Next calls", () => calls(nextCalls));
  firstCalls.hidden = moreCalls.hidden = true;
  const span = h("span");
  const navigation = h("div", { class: "grid-bar expert-navigation" }, router, span, earlier, later, firstCalls, moreCalls);
  navigation.hidden = true;
  const element = h("section", { class: "experts local-panel", "aria-labelledby": "experts-heading" },
    h("div", { class: "grid-bar" }, h("h2", { id: "experts-heading" }, "Expert routing"), refresh, back, more), navigation, notice, holder);
  /** @type {Catalog|undefined} */
  let catalog;
  /** @type {string|undefined} */
  let rendered;
  let membership = "";
  /** @type {Group|undefined} */
  let group;
  /** @type {RunData|undefined} */
  let source;
  /** @type {string|null} */
  let basis = null;
  /** @type {ReturnType<typeof detail>|undefined} */
  let view;
  /** @type {HTMLDetailsElement|undefined} */
  let attempts;
  /** @type {number|undefined} */
  let at;
  let closed = false, revision = 0, focus = ctx.place.focus?.id;
  const valid = () => !closed && ctx.current() && !ctx.signal?.aborted && !document.hidden;
  function pause() {
    revision++;
    reader.cancel();
    const selected = document.activeElement;
    if (selected && holder.contains(selected)) focus = selected.getAttribute("id");
    holder.inert = holder.disabled = more.disabled = back.disabled = firstCalls.disabled = moreCalls.disabled = true;
    element.removeAttribute("aria-busy");
    notice.textContent = at ? "Last read " + utcText(at) : "Reading routing measurements…";
  }
  function retire() {
    view?.close();
    view = at = undefined;
    earlier.disabled = later.disabled = true;
    firstCalls.hidden = moreCalls.hidden = true;
    span.textContent = "";
    holder.replaceChildren();
    notice.textContent = "Reading routing measurements…";
  }
  /** @param {boolean} cancel */
  function revoke(cancel) {
    pending = catalog = group = rendered = undefined;
    basis = null;
    router.disabled = earlier.disabled = later.disabled = true;
    if (cancel) {
      pause();
      if (!at) notice.textContent = catalogFailure({ status: 409 });
    }
  }
  const currentMembership = () => routerMembership(source, group?.items.length ? expertGroup(group.items[0]) : undefined);
  function updateEvents() {
    if (!group || !basis || basis !== catalog?.generation || !source) {
      events.replaceChildren();
      return;
    }
    const routers = new Set(group.items.filter((item) => item.family === "router").map(expertGroup));
    const list = starvation(source.incidents ?? [], routers, routingSupport(source));
    events.replaceChildren(...list.map((event) => h("li", null, "Reported starvation · rank ", event.rank ?? "unknown",
      " · attempt ", event.attempt ?? "unknown", " · expert ", event.expert, " · step ", event.step,
      " · window share ", percentage(event.share), event.window == null ? " · Window unknown" : " · " + event.window + " trailing samples")));
  }
  function begin() {
    pause();
    basis = null;
    refresh.disabled = true;
    router.disabled = earlier.disabled = later.disabled = true;
    ctx.signal?.addEventListener("abort", pause, { once: true });
  }
  /** @param {unknown} error */
  function failure(error) {
    notice.textContent = catalogFailure(error instanceof ReadFailure ? error : {}, at);
    const { pin, preview } = ctx.inspect.current();
    if (pin?.series?.startsWith("expert/") || preview?.series?.startsWith("expert/")) ctx.inspect.choose("invalidate");
  }
  /** @param {Calls} [cursor] */
  function calls(cursor) {
    if (refresh.disabled || !valid()) return;
    state.calls = cursor;
    state.segment = state.zoom = undefined;
    return load("page");
  }
  /** @param {number} direction */
  function move(direction) {
    if (refresh.disabled || !valid() || !group?.extent || state.first == null) return;
    state.first += BigInt(direction) * (state.width ?? group.width);
    if (state.first < group.extent.first) state.first = group.extent.first;
    state.calls = state.zoom = undefined;
    return load("page");
  }
  on(router, "change", () => {
    if (refresh.disabled || !valid()) return;
    const local = catalog && routingGroups(catalog.items).some((g) => g.key === router.value);
    state.router = local ? catalog?.key : router.value;
    state.group = router.value;
    state.calls = state.width = state.segment = state.first = state.start = state.zoom = undefined;
    return load(local ? "page" : "router");
  });
  /** @param {"router"|"page"|"next"|"refresh"|"poll"|"resume"} [action] @returns {Promise<void>} */
  async function load(action = "refresh") {
    if (refresh.disabled || !valid()) return;
    pause();
    if (action === "page" || action === "router" || action === "next") retire();
    if (action === "next") router.disabled = true;
    if (action === "poll" && pending && basis === pending) {
      more.disabled = back.disabled = false;
      notice.textContent = "More measurements to check for routing.";
      return;
    }
    const mine = revision;
    const known = action === "poll" && basis === rendered && membership === currentMembership() ? rendered : undefined;
    rendered = undefined;
    element.setAttribute("aria-busy", "true");
    if (at) notice.textContent = "Refreshing routing evidence · Last read " + utcText(at);
    try {
      const result = action === "page" && catalog ? catalog :
        await reader.catalog(state.after ? { generation: action === "next" ? catalog?.generation : undefined, after: state.after } : null, known, state.router, action === "resume");
      if (!result || revision !== mine || !valid()) return;
      if ("pending" in result) {
        retire();
        pending = result.generation;
        catalog = group = undefined;
        navigation.hidden = true;
        more.textContent = "Continue search";
        more.hidden = more.disabled = back.disabled = false;
        notice.textContent = "More measurements to check for routing.";
        return;
      }
      pending = undefined;
      more.textContent = "Next routers";
      if (!result.generation) {
        if (!catalog) return;
        if (currentMembership() !== membership) return load("page");
        router.disabled = false;
        earlier.disabled = !group?.extent || state.first === group.extent.first;
        later.disabled = !group?.extent || state.first == null || state.first + (state.width ?? group.width) > group.extent.last;
        holder.inert = holder.disabled = more.disabled = back.disabled = firstCalls.disabled = moreCalls.disabled = false;
        rendered = known;
        updateEvents();
        notice.textContent = previousNotice;
        return;
      }
      if (result.key !== catalog?.key || result.generation !== catalog?.generation) retire();
      catalog = result;
      state.router = result.key;
      back.hidden = !state.after;
      const groups = routingGroups(result.items);
      group = groups.find((g) => g.key === state.group) ?? groups[0];
      if (group?.key !== state.group) {
        state.group = group?.key;
        state.calls = state.width = state.segment = state.first = state.start = state.zoom = undefined;
      }
      navigation.hidden = !group;
      router.disabled = false;
      const choices = result.choices.flatMap((entry) => entry.key === result.key ? groups : [entry]);
      router.replaceChildren(...choices.map((choice) => h("option", { value: choice.key }, choice.name)));
      router.value = state.group ?? "";
      const extent = group?.extent;
      const selected = ctx.inspect.current().pin;
      const target = selected?.sample.step != null ? BigInt(selected.sample.step) : extent?.first;
      const near = extent && target != null && target >= extent.first && target <= extent.last
        ? extent.first + ((target - extent.first) / group.width) * group.width : extent?.first;
      const first = extent && state.first != null && state.first >= extent.first && state.first <= extent.last ? state.first : near;
      state.first = first;
      if (state.calls && state.calls.generation !== result.generation) state.calls = undefined;
      const width = state.width ?? group?.width ?? 1n;
      const requested = extent && first != null ? { first, last: first + width > extent.last ? extent.last : first + width - 1n } : null;
      const win = group && requested ? await reader.window({ ...group, generation: result.generation, calculation_reads: result.calculation_reads }, requested, expertMode, state.calls) : null;
      if (mine !== revision || !valid()) return;
      const range = win?.range ?? null;
      if (range && requested && range.last < requested.last) state.width = range.last - range.first + 1n;
      earlier.hidden = later.hidden = !extent || !range || extent.first === range.first && extent.last === range.last;
      earlier.disabled = range?.first === extent?.first;
      later.disabled = range?.last === extent?.last;
      span.textContent = range ? "Attached steps " + range.first + "–" + range.last : "";
      nextCalls = win?.next;
      firstCalls.textContent = state.calls?.related ? "First fields" : "First calls";
      moreCalls.textContent = nextCalls?.related ? "Continue fields" : "Next calls";
      firstCalls.hidden = !state.calls;
      moreCalls.hidden = !nextCalls;
      const verified = basis === result.generation ? source : undefined;
      const ranks = routingRanks(verified);
      const gaps = routingGaps(result.items, group?.items, range);
      const complete = !!win?.complete && result.complete && !gaps.length;
      const sources = result.complete && !gaps.length ? result.items : [];
      const model = expertValues(win?.pages ?? [], complete, [], group?.split ? [] : ranks, routingSupport(verified), win?.calculations, result.items);
      membership = currentMembership();
      view?.close();
      holder.replaceChildren(events);
      updateEvents();
      const plots = range ? observedPlots(model.segments, range) : [];
      const { pin } = ctx.inspect.current();
      if (pin?.contributors && !pin.stale && plots.some(plot => "expert/" + plot.segment.key === pin.series &&
          routingCursor({ ...plot, run, generation: result.generation }, { pin }).replaced)) ctx.inspect.choose("invalidate");
      const choice = h("select", { id: "expert-segment", "aria-label": "Routing configuration and rank" },
        plots.map((plot) => h("option", { value: plot.key }, plot.label)));
      const display = h("div");
      /** @param {string} key */
      function show(key) {
        const plot = plots.find((entry) => entry.key === key);
        if (!plot || !result?.generation) return;
        view?.close();
        choice.value = plot.key;
        if (attempts) state.attemptsOpen = attempts.open;
        attempts = plot.segment.members ? h("details", { class: "expert-attempts" },
          h("summary", { id: "expert-attempts" }, "Attempts by rank"),
          h("dl", null, plot.segment.members.map(({ rank, attempt }) =>
            h("div", null, h("dt", null, "Rank ", rank), h("dd", null, attempt))))) : undefined;
        if (attempts) attempts.open = !!state.attemptsOpen;
        view = detail({ ...plot, run, generation: result.generation, partial: !complete }, ctx, state, () => !holder.disabled && valid());
        const assignment = assignmentLabel(plot.segment, sources);
        display.replaceChildren(h("p", { class: "small expert-scope" }, plot.label),
          h("div", { class: "expert-meta" }, h("p", { class: "small expert-support" },
          assignment && h("strong", null, assignment), assignment && " · ",
          plot.range.first === plot.range.last ? "1 observed step" :
            plot.segment.columns.length + " observed of " + (plot.range.last - plot.range.first + 1) + " steps",
          !plot.segment.window && " · Window unavailable"), attempts), view.element);
      }
      if (plots.length) {
        holder.append(choice, display);
        choice.hidden = plots.length === 1;
        on(choice, "change", () => {
          if (!holder.contains(choice) || holder.disabled || !valid()) return;
          state.start = state.zoom = undefined;
          state.segment = choice.value;
          show(choice.value);
        });
        const matching = plots.find((entry) => "expert/" + entry.segment.key === selected?.series) ??
          plots.find((entry) => entry.segment.rank === selected?.rank && entry.segment.attempt === selected.sample.attempt &&
          entry.segment.columns.some((column) => column.step === selected.sample.step));
        show(plots.find((entry) => entry.key === state.segment)?.key ?? matching?.key ?? plots[0].key);
      } else if (nextCalls?.related) {
        holder.append(h("p", null, "Continue to match assignment counts with their related fields."));
      } else if (group) {
        holder.append(h("p", null, extent ? "No routing samples in this range." : "Routing step range unavailable."));
      } else holder.append(h("p", null, "No routing measurements on this page."));
      if (gaps.length) holder.append(h("p", { class: "small local-caution" }, "Unresolved routing coverage · ", gaps.join(" · ")));
      const notes = [...(group?.unavailable ?? []), ...model.issues];
      if (group && !ranks.length && model.segments.length) notes.push("Rank coverage unverified. Counts apply only to the shown records.");
      if (group && notes.length) holder.append(h("p", { class: "small" }, notes.join(" · ")));
      holder.disabled = holder.inert = more.disabled = back.disabled = firstCalls.disabled = moreCalls.disabled = false;
      more.hidden = !catalog?.next;
      at = Date.now();
      if (verified) rendered = result.generation;
      previousNotice = notice.textContent = nextCalls?.related ? "More fields to check for this step." :
        state.calls?.related ? "Selected step only. Window totals unavailable." :
        nextCalls || state.calls ? "Selected calls only. Window totals unavailable." :
        result.complete ? "" : "Partial routing evidence. Unread samples are unknown.";
    } catch (error) {
      if (mine === revision && valid()) {
        pending = catalog = undefined;
        back.disabled = false;
        failure(error);
      }
    } finally {
      if (mine === revision) {
        element.removeAttribute("aria-busy");
        if (!holder.disabled && focus?.startsWith("expert-") && (document.activeElement === document.body || document.activeElement?.id === "main")) {
          document.getElementById(focus)?.focus({ preventScroll: true });
        }
        if (action === "router" && document.activeElement === document.body) router.focus({ preventScroll: true });
        if ((action === "next" || action === "resume") && document.activeElement === document.body) {
          (pending ? more : navigation.hidden ? refresh : router).focus({ preventScroll: true });
        }
        if (action === "page" && document.activeElement === document.body) {
          const target = firstCalls.hidden ? moreCalls : firstCalls;
          (target.hidden ? router : target).focus({ preventScroll: true });
        }
        focus = null;
      }
    }
  }
  let previousNotice = "";
  ctx.onTeardown(() => {
    closed = true;
    pause();
    view?.close();
    ctx.signal?.removeEventListener("abort", pause);
  });
  return { element, begin, revoke,
    /** @param {RunData} data @param {string|null} generation */
    refresh(data, generation) {
      source = data;
      basis = generation;
      refresh.disabled = false;
      return load("poll");
    },
    /** @param {RunData} data */
    reports(data) {
      source = data;
      if (rendered && !holder.disabled) {
        if (membership !== currentMembership()) return load("page");
        updateEvents();
      }
    },
    stale() { begin(); failure({}); },
  };
}

export { detail as expertDetail };
