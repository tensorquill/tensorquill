import { localEvidence } from "./views/local.js";
import { h, reporter } from "./dom.js";
import { drawTroubleText, failureReport, retryDelay, troubleText } from "./logic.js";
import { workspace, drawFreshness, forgetDrawn, retimeAgesIn, retimeLastKnownIn } from "./views/common.js";

export const POLL_MS = 5000;

export function makeShell(options) {
  const { main, crumbs, forRoute } = options;
  const visible = options.visible || (() => true);
  const clock = options.clock || ((ms) => new Date(ms).toLocaleTimeString());
  let shown = null;
  let local;
  const list = { query: "", more: 0 };
  const places = new Map();
  const selections = new Map();

  function revisit(map, key) {
    const value = map.get(key) || {};
    map.delete(key);
    map.set(key, value);
    if (map.size > 64) map.delete(map.keys().next().value);
    return value;
  }
  const report = reporter();
  const due = (token) => token.live || token.failures || token.drawFailures || token.idle;

  function setCrumbs(items) {
    crumbs.replaceChildren(...items.map((item, at) => {
      const last = at === items.length - 1;
      const content = item.href && !last ? h("a", { href: item.href }, item.text) : h("span", { "aria-current": last ? "page" : null }, item.text);
      if (item.code) content.classList.add("code");
      return h("li", { title: item.title || null }, content);
    }));
  }

  function context(token) {
    const ctx = {
      list,
      place: token.place,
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
      current: () => shown === token && token.alive,
      // `idle` is how long a view that is not live waits before it is read again; a view that gives none is then not read again.
      read: (live, idle, at = Date.now()) => {
        if (!ctx.current()) return;
        token.answered = true;
        token.live = live;
        token.idle = idle;
        token.drawn = true;
        token.failures = 0;
        token.drawFailures = 0;
        token.lastGood = at;
        trouble(token, null);
        schedule(token, live ? POLL_MS : idle || POLL_MS);
      },
      failedRead: (error) => {
        if (!ctx.current()) return;
        token.answered = true;
        token.failures += 1;
        token.header?.stale({ lastGood: token.lastGood });
        const wait = retryDelay(token.failures, POLL_MS);
        schedule(token, wait);
        forgetDrawn();
        try {
          trouble(token, error, wait);
        } finally {
          if (token.drawn && typeof token.view.stale === "function") ctx.redraw(() => token.view.stale(token.target, { lastGood: token.lastGood }));
        }
      },
      failedDraw: (error) => {
        if (!ctx.current()) return;
        token.drawFailures += 1;
        token.header?.stale({ lastGood: token.lastGood });
        const wait = retryDelay(token.drawFailures, POLL_MS);
        schedule(token, wait);
        forgetDrawn();
        let kept = token.drawn;
        try {
          if (kept && typeof token.view.stale === "function") ctx.redraw(() => token.view.stale(token.target, { lastGood: token.lastGood, drawFailed: true }));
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

  function focusMark() {
    const had = document.activeElement;
    if (!had || had === main || !main.contains(had)) return null;
    return { tag: String(had.tagName).toLowerCase(), href: had.getAttribute("href"), id: had.getAttribute("id"),
      start: had.selectionStart, end: had.selectionEnd, fold: had.parentNode?.getAttribute("data-fold"), cls: had.getAttribute("class") };
  }

  function focusBack(mark) {
    if (!mark) return;
    const now = document.activeElement;
    if (now && now !== main && (main.contains(now) || (document.body && now !== document.body && now.isConnected))) return;
    const again = Array.from(main.querySelectorAll(mark.tag)).find((element) =>
      mark.id ? element.getAttribute("id") === mark.id : mark.fold ? element.parentNode?.getAttribute("data-fold") === mark.fold :
        mark.href && element.getAttribute("href") === mark.href && element.getAttribute("class") === mark.cls);
    (again || main).focus?.({ preventScroll: true });
    if (again && mark.start != null) again.setSelectionRange(mark.start, mark.end);
  }

  function redrawFreshness(token) {
    const state = token.failures ? { failing: true, lastGood: token.lastGood }
      : token.drawFailures ? { failing: true, drawFailed: true, lastGood: token.lastGood } : null;
    for (const line of token.target.querySelectorAll(".freshness")) drawFreshness(line, state);
  }

  function trouble(token, error, wait) {
    redrawFreshness(token);
    if (!error) {
      token.trouble.hidden = true;
      token.trouble.textContent = "";
      return;
    }
    token.trouble.textContent = troubleText({ path: error.path, status: error.status, wait, lastGoodClock: token.lastGood ? clock(token.lastGood) : "" });
    token.trouble.hidden = false;
  }

  function schedule(token, wait) {
    clearTimeout(token.timer);
    token.timer = null;
    if (!token.alive || !visible()) return;
    if (!due(token)) return;
    token.timer = setTimeout(() => refresh(token), wait);
  }

  async function refresh(token) {
    if (!token.alive) return;
    if (token.reading) {
      token.pendingRefresh = true;
      return;
    }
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
        if (visible() && due(token)) refresh(token);
      }
    }
  }

  function leave(token) {
    token.alive = false;
    clearTimeout(token.timer);
    for (const release of token.teardowns.splice(0)) {
      try {
        release();
      } catch (error) {
        report(failureReport("release", error), error);
      }
    }
  }

  async function show(route) {
    if (shown) {
      if (shown.route.view === "runs" && route.view === "runs") list.more = 0;
      shown.place.y = window.scrollY || 0;
      shown.place.disclosed = new Set(Array.from(shown.target.querySelectorAll("details[data-fold]"))
        .filter((item) => item.open).map((item) => item.getAttribute("data-fold")));
      if (main.contains(document.activeElement) && document.activeElement !== main) shown.place.focus = focusMark();
      leave(shown);
    }
    const address = JSON.stringify([route.view, route.run, route.key]);
    const place = revisit(places, address);
    if (shown?.route.view === "ranks" && route.view === "ranks" && shown.route.run === route.run) place.ranks = 0;
    const view = forRoute(route);
    const token = { route, view, place, live: false, drawn: false, failures: 0, drawFailures: 0, lastGood: null, alive: true, reading: false, timer: null,
      teardowns: [] };
    token.ctx = context(token);
    token.trouble = h("p", { class: "read-trouble", role: "status", hidden: true });
    token.target = h("div", { class: "view" });
    shown = token;
    if (route.run && route.view !== "unavailable") token.header = workspace(route, token.ctx, revisit(selections, route.run));
    if (local && (!token.header || route.run !== local.run)) {
      local.dispose();
      local = null;
    }
    const focusedLocal = local?.focused();
    let restoreLocal;
    if (token.header) {
      local ??= localEvidence(route.run);
      restoreLocal = local.mount(token.header.element, route);
    }
    main.replaceChildren(...(token.header ? [token.header.element] : []), token.trouble, token.target);
    restoreLocal?.();
    if (focusedLocal && main.contains(focusedLocal)) focusedLocal.focus({ preventScroll: true });
    else window.scrollTo?.(0, 0);
    const initial = document.activeElement;
    await refresh(token);
    if (shown === token && place.disclosed) {
      for (const item of token.target.querySelectorAll("details[data-fold]")) {
        if (place.disclosed.has(item.getAttribute("data-fold"))) item.open = true;
      }
    }
    if (shown === token && initial === document.activeElement && (initial === main || !main.contains(initial))) {
      if (place.focus) focusBack(place.focus);
      else main.focus?.({ preventScroll: true });
      if (place.y) window.scrollTo?.(0, place.y);
    }
    return token;
  }

  return {
    show,
    shown: () => shown,
    refresh: () => shown && refresh(shown),
    pause: () => shown && clearTimeout(shown.timer),
    // The tab was shown or hidden: a view that is read again is read at once when the tab shows, and none is read while it is hidden.
    seen: () => {
      if (!shown) return;
      if (visible() && due(shown)) return refresh(shown);
      clearTimeout(shown.timer);
    },
    tick: () => {
      if (!shown) return;
      retimeLastKnownIn(main, shown.lastGood, Date.now());
      retimeAgesIn(main, Date.now());
      redrawFreshness(shown);
    },
    leave: () => { local?.dispose(); local = null; if (shown) leave(shown); },
  };
}
