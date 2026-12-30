/** @import { Context, FocusMark, ListState, Place, ReadProblem, Route, ShellOptions, View, WorkspaceState } from "../../types/app" */
import { localEvidence } from "./views/local.js";
import { h, reporter } from "./dom.js";
import { drawTroubleText, failureReport, retryDelay, troubleText } from "./logic.js";
import { workspace, drawFreshness, forgetDrawn, retainClocks, retimeAgesIn, retimeLastKnownIn } from "./views/common.js";

export const POLL_MS = 5000;

/**
 * @typedef {{ route: Route, view: View, place: Place, controller: AbortController, ctx?: Context,
 *   trouble: HTMLParagraphElement, target: HTMLDivElement, header?: ReturnType<typeof workspace>,
 *   live: boolean, drawn: boolean, failures: number, drawFailures: number, lastGood: number | null,
 *   alive: boolean, reading: boolean, timer: number | null, revalidating: boolean, reportChanged?: boolean, teardowns: (() => void)[],
 *   idle?: number | null, answered?: boolean, overdue?: boolean, suspended?: boolean, pendingRefresh?: boolean }} Page
 * @typedef {(HTMLElement | SVGElement) & Partial<Pick<HTMLInputElement, "selectionStart" | "selectionEnd" | "setSelectionRange">>} Focusable
 */

/** @param {ShellOptions} options */
export function makeShell(options) {
  const { main, crumbs, forRoute } = options;
  const visible = options.visible || (() => true);
  const clock = options.clock || ((ms) => new Date(ms).toLocaleTimeString());
  /** @type {Page | null} */
  let shown = null;
  /** @type {ReturnType<typeof localEvidence> | null | undefined} */
  let local;
  /** @type {ListState} */
  const list = { query: "", more: 0 };
  /** @type {Map<string, Place>} */
  const places = new Map();
  /** @type {Map<string, WorkspaceState>} */
  const selections = new Map();

  /** @template T @param {Map<string, Partial<T>>} map @param {string} key @returns {Partial<T>} */
  function revisit(map, key) {
    const value = map.get(key) || {};
    map.delete(key);
    map.set(key, value);
    if (map.size > 64) map.delete(/** @type {string} */ (map.keys().next().value));
    return value;
  }
  const report = reporter();
  /** @type {(token: Page) => boolean | number | null | undefined} */
  const due = (token) => token.live || token.failures || token.drawFailures || token.idle;

  /** @param {Parameters<Context["crumbs"]>[0]} items */
  function setCrumbs(items) {
    crumbs.replaceChildren(...items.map((item, at) => {
      const last = at === items.length - 1;
      const content = item.href && !last ? h("a", { href: item.href }, item.text) : h("span", { "aria-current": last ? "page" : null }, item.text);
      if (item.code) content.classList.add("code");
      return h("li", { title: item.title || null }, content);
    }));
  }

  /** @param {Page} token */
  function context(token) {
    /** @type {Context} */
    const ctx = {
      list,
      random: options.random || Math.random,
      place: token.place,
      onLocal(listener) {
        if (local && local.run === token.route.run) token.teardowns.push(local.observe(listener));
      },
      get signal() { return token.controller.signal; },
      get refreshing() { return token.reading; },
      get revalidating() { return token.revalidating; },
      workspace: (data) => token.header?.update(data),
      redraw: (draw) => {
        if (!ctx.current()) return;
        const mark = focusMark();
        try {
          draw();
        } finally {
          if (ctx.current()) focusBack(mark);
        }
      },
      crumbs: (items) => { if (!token.drawn) setCrumbs(items); },
      current: () => shown === token && token.alive && !ctx.signal.aborted,
      // `idle` is how long a view that is not live waits before it is read again; a view that gives none is then not read again.
      read: (live, idle, at = Date.now()) => {
        if (!ctx.current()) return;
        token.answered = true;
        token.live = live;
        token.idle = idle;
        token.drawn = true;
        token.revalidating = false;
        token.reportChanged = false;
        token.failures = 0;
        token.overdue = false;
        token.drawFailures = 0;
        token.lastGood = at;
        trouble(token, null);
        schedule(token, live ? POLL_MS : idle || POLL_MS);
      },
      reportChanged: () => {
        if (!ctx.current()) return;
        token.answered = true;
        token.revalidating = true;
        token.reportChanged = true;
        token.live = false;
        token.pendingRefresh = false;
        token.failures++;
        const stale = { lastGood: token.lastGood, reportChanged: token.reportChanged };
        token.header?.stale(stale);
        forgetDrawn();
        const wait = retryDelay(token.failures, POLL_MS, ctx.random());
        schedule(token, wait);
        token.trouble.hidden = false;
        token.trouble.textContent = "Report changed. Checking the run again in " + Math.ceil(wait / 1000) + " s.";
        try {
          if (token.drawn) ctx.redraw(() => token.view.stale?.(token.target, stale));
          redrawFreshness(token);
        } finally {
          token.controller.abort();
        }
      },
      failedRead: (error) => {
        if (!ctx.current()) return;
        token.answered = true;
        token.failures += 1;
        token.header?.stale({ lastGood: token.lastGood, reportChanged: token.reportChanged });
        /** @type {ReadProblem} */
        const problem = error && typeof error === "object" ? error : {};
        const wait = retryDelay(token.failures, POLL_MS, ctx.random(), problem.retryAfter);
        schedule(token, wait);
        forgetDrawn();
        try {
          trouble(token, problem, wait);
        } finally {
          if (token.drawn && typeof token.view.stale === "function") ctx.redraw(() => token.view.stale?.(token.target, { lastGood: token.lastGood, reportChanged: token.reportChanged }));
        }
      },
      failedDraw: (error) => {
        if (!ctx.current()) return;
        token.drawFailures += 1;
        token.header?.stale({ lastGood: token.lastGood, reportChanged: token.reportChanged });
        const wait = retryDelay(token.drawFailures, POLL_MS);
        schedule(token, wait);
        forgetDrawn();
        let kept = token.drawn;
        try {
          if (kept && typeof token.view.stale === "function") ctx.redraw(() => token.view.stale?.(token.target, { lastGood: token.lastGood, drawFailed: true, reportChanged: token.reportChanged }));
        } catch (again) {
          report(failureReport("draw", again), again);
          kept = false;
          token.target.replaceChildren();
        } finally {
          redrawFreshness(token);
          token.trouble.textContent = drawTroubleText({ error, wait, lastGoodClock: token.lastGood ? clock(token.lastGood) : "", kept });
          token.trouble.hidden = false;
        }
      },
      onTeardown: (release) => token.teardowns.push(release),
    };
    return ctx;
  }

  /** @returns {FocusMark | null} */
  function focusMark() {
    const had = /** @type {Focusable | null} */ (document.activeElement);
    if (!had || had === main || !main.contains(had)) return null;
    return { tag: String(had.tagName).toLowerCase(), href: had.getAttribute("href"), id: had.getAttribute("id"),
      start: had.selectionStart, end: had.selectionEnd, fold: /** @type {Element | null} */ (had.parentNode)?.getAttribute("data-fold"), cls: had.getAttribute("class") };
  }

  /** @param {FocusMark | null} mark */
  function focusBack(mark) {
    if (!mark) return;
    const now = document.activeElement;
    if (now && now !== main && (main.contains(now) || (document.body && now !== document.body && now.isConnected))) return;
    const again = Array.from(/** @type {NodeListOf<Focusable>} */ (main.querySelectorAll(mark.tag))).find((element) =>
      mark.id ? element.getAttribute("id") === mark.id : mark.fold ? /** @type {Element | null} */ (element.parentNode)?.getAttribute("data-fold") === mark.fold :
        mark.href && element.getAttribute("href") === mark.href && element.getAttribute("class") === mark.cls);
    (again || main).focus?.({ preventScroll: true });
    if (again && mark.start != null) again.setSelectionRange?.(mark.start, mark.end ?? null);
    return again;
  }

  /** @param {Page} token */
  function redrawFreshness(token) {
    const state = token.failures || token.overdue ? { failing: true, overdue: token.overdue && !token.failures, reportChanged: token.reportChanged, lastGood: token.lastGood }
      : token.drawFailures ? { failing: true, drawFailed: true, lastGood: token.lastGood } : null;
    for (const line of token.target.querySelectorAll(".freshness")) drawFreshness(line, state);
  }

  /** @param {Page} token @param {ReadProblem | null} error @param {number} [wait] */
  function trouble(token, error, wait) {
    redrawFreshness(token);
    if (!error || wait === undefined) {
      token.trouble.hidden = true;
      token.trouble.textContent = "";
      return;
    }
    token.trouble.textContent = troubleText({ path: error.path, status: error.status, wait, lastGoodClock: token.lastGood ? clock(token.lastGood) : "" });
    token.trouble.hidden = false;
  }

  /** @param {Page} token @param {number} wait */
  function schedule(token, wait) {
    clearTimeout(token.timer ?? undefined);
    token.timer = null;
    if (!token.alive || !visible() || token.controller.signal.aborted) return;
    if (!due(token)) return;
    token.timer = setTimeout(() => refresh(token), wait);
  }

  /** @param {Page} token */
  async function refresh(token) {
    if (!token.alive || token.suspended || !token.ctx) return;
    if (token.reading) {
      token.pendingRefresh = true;
      return;
    }
    if (token.controller.signal.aborted) token.controller = new AbortController();
    token.reading = true;
    token.pendingRefresh = false;
    token.answered = false;
    try {
      await token.view.render(token.target, token.route, token.ctx, token.drawn);
    } catch (error) {
      if (!token.answered) token.ctx.failedRead(error);
      throw error;
    } finally {
      token.reading = false;
      if (token.alive && token.pendingRefresh) {
        token.pendingRefresh = false;
        if (visible() && (due(token) || token.controller.signal.aborted)) refresh(token);
      }
    }
  }

  /** @param {Page} token */
  function leave(token) {
    token.alive = false;
    token.controller.abort();
    forgetDrawn();
    clearTimeout(token.timer ?? undefined);
    for (const release of token.teardowns.splice(0)) {
      try {
        release();
      } catch (error) {
        report(failureReport("release", error), error);
      }
    }
  }

  /** @param {Route} route */
  async function show(route) {
    if (route.view !== "runs") list.details?.clear();
    if (shown) {
      if (shown.route.view === "runs" && route.view === "runs") list.more = 0;
      shown.place.y = window.scrollY || 0;
      shown.place.disclosed = new Set(Array.from(/** @type {NodeListOf<HTMLDetailsElement>} */ (shown.target.querySelectorAll("details[data-fold]")))
        .filter((item) => item.open).map((item) => /** @type {string} */ (item.getAttribute("data-fold"))));
      if (main.contains(document.activeElement) && document.activeElement !== main) shown.place.focus = focusMark();
      leave(shown);
    }
    if (selections.size === 64) retainClocks(selections);
    const address = JSON.stringify([route.view, route.run, route.view === "ranks" ? route.rank : route.key]);
    const place = revisit(places, address);
    if (shown?.route.view === "ranks" && route.view === "ranks" && shown.route.run === route.run && shown.route.rank === route.rank) place.ranks = 0;
    const view = forRoute(route);
    /** @type {Page} */
    const token = { route, view, place, live: false, drawn: false, failures: 0, drawFailures: 0, lastGood: null, alive: true, reading: false, timer: null,
      controller: new AbortController(), revalidating: false, teardowns: [],
      trouble: h("p", { class: "read-trouble", role: "status", hidden: true }), target: h("div", { class: "view" }) };
    token.ctx = context(token);
    shown = token;
    if (route.run && route.view !== "unavailable") token.header = workspace(route, token.ctx, revisit(selections, route.run));
    if (local && (!token.header || route.run !== local.run)) {
      local.dispose();
      local = null;
    }
    const focusedLocal = local?.focused();
    let restoreLocal;
    if (token.header && route.run && route.view !== "unavailable") {
      local ??= localEvidence(route.run);
      restoreLocal = local.mount(token.header.element, route);
    }
    main.replaceChildren(...(token.header ? [token.header.element] : []), token.trouble, token.target);
    restoreLocal?.();
    if (focusedLocal && main.contains(focusedLocal) && "focus" in focusedLocal && typeof focusedLocal.focus === "function") focusedLocal.focus({ preventScroll: true });
    else window.scrollTo?.(0, 0);
    const initial = document.activeElement;
    if (document.visibilityState === "hidden") token.suspended = true;
    else await refresh(token);
    if (shown === token && place.disclosed) {
      for (const item of /** @type {NodeListOf<HTMLDetailsElement>} */ (token.target.querySelectorAll("details[data-fold]"))) {
        if (place.disclosed.has(/** @type {string} */ (item.getAttribute("data-fold")))) item.open = true;
      }
    }
    if (shown === token && initial === document.activeElement && (initial === main || !main.contains(initial))) {
      if (place.y) window.scrollTo?.(0, place.y);
      if (!place.focus) main.focus?.({ preventScroll: true });
      else {
        const restored = focusBack(place.focus);
        if (restored) window.requestAnimationFrame?.(() => {
          if (shown !== token || document.activeElement !== restored) return;
          const box = restored.getBoundingClientRect();
          if (box.top < 4 || box.bottom > window.innerHeight - 4) restored.scrollIntoView({ block: "center", inline: "nearest" });
        });
      }
    }
    return token;
  }

  return {
    show,
    shown: () => shown,
    refresh: () => shown && refresh(shown),
    pause: () => shown && clearTimeout(shown.timer ?? undefined),
    // Each return owns one fresh snapshot, even when no timer was due.
    seen: () => {
      if (!shown) return;
      if (!visible()) {
        clearTimeout(shown.timer ?? undefined);
        shown.revalidating = true;
        forgetDrawn();
        shown.suspended = true;
        shown.pendingRefresh = false;
        shown.controller.abort();
        return;
      }
      if (!shown.suspended) return;
      shown.suspended = false;
      return refresh(shown);
    },
    tick: () => {
      if (!shown?.ctx) return;
      if (shown.live && shown.reading && !shown.suspended && !shown.overdue && shown.lastGood != null &&
          Date.now() - shown.lastGood >= 2 * POLL_MS) {
        shown.overdue = true;
        const stale = { lastGood: shown.lastGood };
        shown.header?.stale(stale);
        forgetDrawn();
        const page = shown;
        shown.ctx.redraw(() => page.view.stale?.(page.target, stale));
      }
      retimeLastKnownIn(main, shown.lastGood, Date.now());
      retimeAgesIn(main, Date.now());
      redrawFreshness(shown);
    },
    leave: () => { local?.dispose(); local = null; if (shown) leave(shown); },
  };
}
