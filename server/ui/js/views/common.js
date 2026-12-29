import { inspection } from "../selection.js";
import { apiPath, read } from "../api.js";
import { h, incidentHref, on, shape } from "../dom.js";
import { inspectionLabel, AREAS, lastKnown, routeHash, setupView, workspaceFacts, ago, freshnessWords, isLastKnownText, JUDGE_WAIT_MS, judgeProgress, readsAgain, retimeLastKnown, waitsForJudge } from "../logic.js";
import { oldByClock } from "../run-data.js";

export function freshness(state, live, note, stale, again, listed, readAt = Date.now()) {
  const line = h("p", { class: "freshness", "data-freshness": JSON.stringify({ state: state || null, live: Boolean(live), again: Boolean(again), listed: Boolean(listed), note: note || "" }),
    "data-read-ms": String(readAt) });
  drawFreshness(line, stale ? Object.assign({ failing: true }, stale) : null);
  return line;
}

export function drawFreshness(line, trouble) {
  let given = {};
  try {
    given = JSON.parse(line.getAttribute("data-freshness") || "{}");
  } catch (error) {
    given = {};
  }
  const failing = Boolean(trouble && trouble.failing);
  const drawFailed = Boolean(trouble && trouble.drawFailed);
  const lastGood = trouble && typeof trouble.lastGood === "number" ? trouble.lastGood : null;
  const words = freshnessWords({ state: given.state, live: given.live, again: given.again, listed: given.listed, note: given.note, readMs: Number(line.getAttribute("data-read-ms")),
    now: Date.now(), failing, drawFailed, lastGood, lastGoodClock: lastGood ? new Date(lastGood).toLocaleTimeString() : "" });
  line.replaceChildren(...(words.dot ? [h("span", { class: "live-dot", "aria-hidden": "true" })] : []), h("span", null, words.text));
}

export function markLastKnown(target) {
  const walk = (node, live) => {
    for (const child of node.children) {
      const inLive = live || child.hasAttribute("aria-live");
      const own = Array.from(child.childNodes).filter((sub) => sub.nodeType === 3).map((sub) => sub.textContent).join("");
      if (!inLive && isLastKnownText(own) && !child.hasAttribute("data-last-known")) child.setAttribute("data-last-known", "");
      walk(child, inLive);
    }
  };
  walk(target, false);
}

// `data-last-known` holds when the element's text was read, where that is not the view's last good read.
export function retimeLastKnownIn(target, lastGood, now) {
  for (const element of target.querySelectorAll("[data-last-known]")) {
    const read = Number(element.getAttribute("data-last-known")) || lastGood;
    for (const text of Array.from(element.childNodes)) {
      if (text.nodeType === 3) {
        const next = retimeLastKnown(text.textContent, read, now);
        if (next !== text.textContent) text.textContent = next;
      }
    }
  }
}

export function drawAge(element, key, ms) {
  element.setAttribute("data-age-of", String(key));
  if (typeof ms === "number") {
    element.setAttribute("data-age-ms", String(ms));
    element.setAttribute("title", new Date(ms).toString());
  } else {
    element.removeAttribute("data-age-ms");
    element.removeAttribute("title");
  }
  retimeAge(element, Date.now());
  return element;
}

function retimeAge(element, now) {
  const ms = element.getAttribute("data-age-ms");
  const text = ms === null ? "" : ago(Number(ms), now);
  if (text !== element.textContent) element.textContent = text;
}

export function redrawAgesIn(target, times, details) {
  for (const element of target.querySelectorAll("[data-age-of]")) {
    const key = element.getAttribute("data-age-of");
    drawAge(element, key, element.classList.contains("details-age") ? details.get(key) : times.get(key));
  }
}

export function retimeAgesIn(target, now) {
  for (const element of target.querySelectorAll("[data-age-of]")) retimeAge(element, now);
}

export function markShape(known, kind, label) {
  return shape(known.mark(kind), label);
}

export function liveDot(known, live) {
  return known.live(Boolean(live)) ? h("span", { class: "live-dot", "aria-hidden": "true" }) : null;
}

export function capital(text) {
  const word = String(text).split(/\s/)[0];
  if (word.includes("_") || word.includes(".")) return text;
  return text.charAt(0).toUpperCase() + text.slice(1);
}

export function breakable(name) {
  const parts = String(name).split(".");
  const out = [];
  parts.forEach((part, at) => {
    out.push(at < parts.length - 1 ? part + "." : part);
    if (at < parts.length - 1) out.push(h("wbr"));
  });
  return out;
}

const drawn = new Map();

export function forgetDrawn() {
  drawn.clear();
}

export function unchanged(target, key, data, readAt = Date.now()) {
  const text = JSON.stringify(data);
  const same = drawn.get(key) === text && target.childElementCount > 0;
  drawn.set(key, text);
  if (same) {
    for (const line of target.querySelectorAll(".freshness")) {
      line.setAttribute("data-read-ms", String(readAt));
      drawFreshness(line, null);
    }
  }
  return same;
}

const waits = new Map();

// A different run can keep the list polling after this run's wait has ended.
export function waitingForJudge(run) {
  const wait = waits.get(run);
  return !wait || Date.now() - wait.since < JUDGE_WAIT_MS;
}

// Whether a view that has just read a run goes on reading it. `waits` holds how far each rank of a run that is over was judged and
// since when no further. A view that is opened waits anew.
export function readsOn(run, state, status, ranks, again, pending) {
  if (readsAgain(state, status, oldByClock(run))) {
    waits.delete(run);
    return true;
  }
  const judged = judgeProgress(ranks, status);
  if (!again || waits.get(run)?.judged !== judged) waits.set(run, { judged, since: Date.now() });
  return waitsForJudge(ranks, status, Date.now() - waits.get(run).since, pending);
}

export function loading(target, text) {
  target.replaceChildren(h("p", { class: "loading", role: "status" }, text));
}

export function failed(target, headline, error) {
  const status = error && error.status ? "answered " + error.status + (error.code ? " (" + error.code + ")" : "") : "did not answer";
  target.replaceChildren(
    h("h1", { class: "headline" }, headline),
    h("div", { class: "error", role: "alert" },
      h("p", null, h("span", { class: "code" }, error && error.path ? error.path : "the read"), " " + status + "."),
      error && error.message ? h("p", { class: "soft" }, error.message) : null),
  );
}

export function workspace(route, ctx, state) {
  const detail = route.view === "incident";
  ctx.inspect = inspection(state, ctx);
  const pause = () => {
    if (document.visibilityState === "hidden") ctx.inspect.cancel();
  };
  document.addEventListener("visibilitychange", pause);
  ctx.onTeardown(() => document.removeEventListener?.("visibilitychange", pause));
  if (detail && route.key === state.selection?.key) ctx.place.selection ??= state.selection;
  const active = detail ? "incidents" : route.view;
  const nav = h("nav", { class: "areas", "aria-label": "Investigation" },
    Object.entries(AREAS).map(([view, label]) => h("a", { href: routeHash({ view, run: route.run }),
      "aria-current": view === active ? "page" : null }, label)));
  const facts = h("div", { class: "context-facts" });
  const selection = h("div", { class: "inspection-state small" });
  const release = h("button", { type: "button", id: "release-point" }, "Clear selection");
  const selected = h("span");
  selection.append(selected, release);
  ctx.inspect.watch((value) => {
    selected.textContent = inspectionLabel(value);
    selection.hidden = !selected.textContent;
    selection.setAttribute("data-step", value.pin?.sample.step ?? "");
    selection.setAttribute("data-stale", String(Boolean(value.pin?.stale)));
  });
  const setup = h("section", { class: "setup" });
  const close = h("button", { type: "button" }, "Close");
  const dialog = h("dialog", { class: "drawer", "aria-labelledby": "setup-head" }, close, setup);
  const open = h("button", { id: "setup", type: "button", "aria-haspopup": "dialog" }, "Setup");
  on(release, "click", () => {
    ctx.inspect.choose("dismiss");
    open.focus({ preventScroll: true });
  });
  let latest;
  let stale;
  let renderedSetup;
  const drawSetup = (manifest) => {
    const info = setupView(manifest, stale, Date.now());
    const content = JSON.stringify(info);
    if (renderedSetup === content && setup.querySelector("h2")) return;
    renderedSetup = content;
    const focused = setup.contains(document.activeElement);
    const scroll = dialog.scrollTop;
    const item = (line) => h("li", null, line);
    const folded = info.folded.length ? h("details", null, h("summary", null, info.more),
      h("ul", { class: "setup-lines small" }, info.folded.map(item))) : null;
    if (folded && setup.querySelector("details")?.open) folded.open = true;
    setup.replaceChildren(h("h2", { id: "setup-head" }, info.heading),
      h("ul", { class: "setup-lines small" }, info.shown.map(item)), ...(folded ? [folded] : []));
    if (stale) markLastKnown(setup);
    dialog.scrollTop = scroll;
    if (focused && dialog.open) (folded?.querySelector("summary") || close).focus();
  };
  let request = 0;
  on(open, "click", async () => {
    dialog.showModal();
    if (latest?.summary) return;
    const mine = ++request;
    loading(setup, "Reading setup…");
    try {
      const summary = await read(apiPath("runs", route.run));
      if (mine === request && ctx.current()) drawSetup(summary.manifest);
    } catch {
      if (mine === request && ctx.current()) setup.replaceChildren(h("p", { role: "alert" }, "Setup unavailable. Reopen to retry."));
    }
  });
  on(close, "click", () => dialog.close());
  on(dialog, "close", () => { request++; if (ctx.current()) open.focus({ preventScroll: true }); });
  ctx.onTeardown(() => { if (dialog.open) dialog.close(); });

  function update(data, problem = null) {
    if (!ctx.current() || !data) return;
    ctx.inspect.observe(data, problem);
    latest = data;
    stale = problem;
    const model = workspaceFacts(data, route, detail ? ctx.place.selection : state.selection);
    if (detail) ctx.place.selection = model.selection;
    state.selection = model.selection;
    const known = lastKnown(problem, Date.now());
    const selected = model.selection ? h("a", { class: "selected-event", href: incidentHref(route.run, model.selection.key) },
      model.update, model.previousRead != null ? [" · ", drawAge(h("span"), "selection", model.previousRead)] : null) : null;
    const restore = facts.contains(document.activeElement);
    facts.replaceChildren(...[h("strong", null, model.scope), selected, h("span", null, known.fact(model.capture)),
      model.training ? h("strong", { class: "exception" }, known.fact(model.training)) : null,
      h("span", null, known.fact(model.coverage))].filter(Boolean));
    if (restore && selected) selected.focus({ preventScroll: true });
    if (data.summary) {
      request++;
      drawSetup(data.summary.manifest);
    }
    if (problem) markLastKnown(facts);
    return model;
  }
  const element = h("div", { class: "workspace" }, nav, h("div", { class: "context" }, facts, open), selection, dialog);
  return { element, update, stale: (problem) => update(latest, problem) };
}
