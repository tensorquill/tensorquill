/** @import { WorkspaceContext } from "../../../types/app" */
/** @import { InspectionPoint } from "../../../types/selection" */
/** @typedef {ReturnType<typeof investigationDisplay>} Readings */
/** @typedef {{point:InspectionPoint, generation:string, values:Readings, at:number}} Evidence */
import { ReadFailure } from "../api.js";
import { h, on } from "../dom.js";
import { loadInvestigation } from "../investigation-data.js";
import { investigationDisplay, inspectionStatus } from "../logic/investigation.js";
import { POLL_MS } from "../shell.js";
import { partRetryDelay } from "../logic/freshness.js";
import { matchesFinding, sameObservation } from "../logic/selection.js";
import { utcText } from "../logic/words.js";

/** @param {string} text */
const supporting = (text) => h("span", { class: "small soft" }, text);

/** @param {Readings} values */
function readings({ rows, optimizer, summary, samples, unavailable, noCall, deviceGap }) {
  const clipping = h("section", null, h("p", null, h("strong", null, "Clipping"), " · ", summary));
  if (rows.length) {
    const headings = ["Call and scope", "Outcome", "Pre-norm", "Limit", "Factor", "Stored values"];
    const table = h("table", { "aria-label": "Clipping calls" },
      h("thead", null, h("tr", null, headings.map((text) => h("th", { scope: "col" }, text)))),
      h("tbody", null, rows.map((row) => h("tr", null,
        h("th", { scope: "row" }, row.identity, supporting(row.source)),
        h("td", null, row.outcome), h("td", null, row.norm),
        h("td", null, row.limit, supporting(row.threshold)),
        h("td", null, row.factor, supporting(row.origin)), h("td", null, row.changed)))));
    clipping.append(h("div", { class: "call-list", tabindex: "0", role: "region", "aria-label": "Scroll through clipping calls" }, table));
  } else if (!noCall) clipping.append(supporting("No individual calls available. An aggregate norm cannot establish scaling."));
  const device = h("section", { class: "sample-context" }, h("p", null, h("strong", null, "Optimizer update"), " · ", optimizer));
  for (const sample of samples) {
    if (sample.busy != null || sample.memory != null) device.append(h("p", null,
      sample.busy != null && ["GPU busy ", h("strong", null, sample.busy)],
      sample.busy != null && sample.memory != null && " · ",
      sample.memory != null && ["Memory activity ", h("strong", null, sample.memory)]));
    device.append(supporting(sample.note));
  }
  if (!samples.length || deviceGap) device.append(supporting(unavailable));
  return h("div", { class: "update-readings" }, clipping, device);
}

/**
 * @param {WorkspaceContext} ctx
 * @param {{evidenceOpen?:boolean, evidence?:Evidence|null}} state
 */
export function investigation(ctx, state) {
  const summary = h("summary");
  const notice = h("span", { class: "small soft", role: "status" });
  const retry = h("button", { type: "button", class: "small", hidden: true }, "Retry");
  const body = h("div");
  const element = h("details", { class: "investigation", hidden: true }, summary, notice, retry, body);
  element.open = Boolean(state.evidenceOpen);
  /** @type {AbortController | null} */
  let request = null;
  /** @type {number | undefined} */
  let timer;
  /** @type {InspectionPoint | null | undefined} */
  let key;
  /** @type {AbortSignal | undefined} */
  let ready;
  let failures = 0, due = 0;
  /** @param {InspectionPoint | null | undefined} pin @param {typeof pin} previous */
  const matches = (pin, previous) => pin && previous && pin.at === previous.at && sameObservation(pin, previous);

  function pause() {
    request?.abort();
    request = null;
    clearTimeout(timer);
    timer = undefined;
  }

  /** @param {number} delay */
  function later(delay) {
    timer = setTimeout(() => { timer = undefined; due = 0; refresh(); }, delay);
  }

  /** @returns {Promise<void>} */
  async function refresh() {
    const { pin } = ctx.inspect.current();
    const status = inspectionStatus(pin);
    element.hidden = !pin;
    if (!matches(pin, key) || status !== inspectionStatus(key)) {
      pause();
      key = pin;
      failures = due = 0;
      if (!pin?.pending && !matches(pin, state.evidence?.point)) state.evidence = null;
      body.replaceChildren(...(!pin?.pending && state.evidence ? [readings(state.evidence.values)] : []));
      notice.textContent = "";
      retry.hidden = true;
    }
    if (!pin || !element.open) return pause();
    const prior = state.evidence;
    const previous = prior ? "Previous evidence · Read " + utcText(prior.at) : "";
    if (status !== "ready" || ready !== ctx.signal || document.hidden || ctx.inspect.ready === false) {
      pause();
      notice.textContent = status === "pending" ? "Checking selection…" :
        previous || "Clipping and device activity unavailable. Select a current update.";
      retry.hidden = true;
      return;
    }
    if (request || timer) return;
    const wait = due - Date.now();
    if (wait > 0) return later(wait);
    retry.hidden = true;
    notice.textContent = prior ? "Checking previous evidence · Read " + utcText(prior.at) : "Reading calls and device activity…";
    request = new AbortController();
    const signal = AbortSignal.any([request.signal, ctx.signal]);
    try {
      const evidence = await loadInvestigation(pin, signal);
      if (signal.aborted || !ctx.current()) return;
      failures = due = 0;
      const values = investigationDisplay(evidence);
      state.evidence = { point: { ...pin, item: undefined }, generation: evidence.generation, values, at: Date.now() };
      body.replaceChildren(readings(values));
      notice.textContent = "";
    } catch (error) {
      if (signal.aborted || !ctx.current()) return;
      if (error instanceof ReadFailure && error.status === 409) {
        if (pin.generation || failures) return ctx.inspect.choose("invalidate");
        failures++;
        pause();
        return refresh();
      }
      const delay = partRetryDelay(error && typeof error === "object" ? error : {}, ++failures, POLL_MS, ctx.random());
      notice.textContent = "Clipping and device activity unavailable. " + previous;
      if (delay == null) {
        retry.hidden = false;
        return;
      }
      pause();
      due = Date.now() + delay;
      notice.textContent += " Retrying in " + Math.ceil(delay / 1000) + " s.";
      later(delay);
    }
  }

  on(retry, "click", () => { summary.focus(); pause(); refresh(); });
  on(element, "toggle", () => { state.evidenceOpen = element.open; refresh(); });
  const stop = ctx.inspect.watch(({ pin }) => {
    const reveal = ready && !pin?.stale && matchesFinding(pin, ctx.place?.selection) && !matches(pin, key);
    if (reveal) element.open = true;
    summary.textContent = pin ? "Clipping and device activity · Step " + pin.sample.step : "";
    refresh();
    if (reveal) summary.scrollIntoView?.({ block: "nearest" });
  });
  const visibility = () => { if (document.hidden) { ready = undefined; pause(); } };
  document.addEventListener("visibilitychange", visibility);
  ctx.onTeardown(() => { pause(); stop(); document.removeEventListener?.("visibilitychange", visibility); });
  return { element, update() {
    if (ready !== ctx.signal) pause();
    ready = ctx.signal;
    refresh();
  } };
}
