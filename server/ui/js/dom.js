import { eventAddress, eventLocator, parseRoute, publicIncident, routeHash, runLocator } from "./logic.js";

// Event keys may contain labels. Only this document can resolve their local references.
/** @type {Map<string, string>} */
const pointers = new Map();
/** @type {Map<string, { run: string, key: string }>} */
const events = new Map();

/** @param {string} run @param {string | null | undefined} key */
export function incidentHref(run, key) {
  if (!key) return routeHash({ view: "local", run, pointer: "unavailable" });
  const locator = publicIncident(key) ? key : eventLocator(key);
  if (locator) return routeHash({ view: "incident", run, key: locator });
  const id = JSON.stringify([run, key]);
  let pointer = pointers.get(id);
  if (!pointer) {
    pointer = crypto.randomUUID();
    events.set(pointer, { run, key });
  }
  pointers.delete(id);
  pointers.set(id, pointer);
  if (pointers.size > 4096) {
    const oldest = /** @type {string} */ (pointers.keys().next().value);
    events.delete(/** @type {string} */ (pointers.get(oldest)));
    pointers.delete(oldest);
  }
  return routeHash({ view: "local", run, pointer });
}

/** @param {string} hash @returns {import("../../types/app").Route} */
export function openRoute(hash) {
  if (String(hash).includes("//")) return { view: "missing" };
  const route = parseRoute(hash);
  if (route.run !== undefined && !runLocator(route.run)) return { view: "missing" };
  if (route.view === "local") {
    const event = events.get(route.pointer);
    return event?.run === route.run ? { view: "incident", ...event, local: true } : { view: "unavailable", run: route.run };
  }
  if (route.view === "incident" && !publicIncident(route.key)) {
    const key = eventAddress(route.key);
    if (key) return { ...route, key };
    if (route.key.length > 1024 || !/^(rank\d+|run):[a-z_]+:[a-zA-Z0-9_.:=~, @#-]+$/.test(route.key)) return { view: "unavailable", run: route.run };
    route.legacy = true;
  }
  return route;
}

const SVG_NS = "http://www.w3.org/2000/svg";

/**
 * @typedef {false | null | undefined} Omitted
 * @typedef {string | number | true | Omitted} Attribute
 * @typedef {Record<string, Attribute> & { style?: Omitted, [key: `on${string}`]: Omitted }} Attributes
 * @typedef {Node | Attribute | readonly Child[]} Child
 */

/** @param {Element} element @param {Attributes | null | undefined} props */
function apply(element, props) {
  for (const [key, value] of Object.entries(props || {})) {
    if (value === null || value === undefined || value === false) continue;
    if (key === "text") element.textContent = String(value);
    else if (key.startsWith("on") || key === "style") throw new Error("not set from a string: " + key);
    else element.setAttribute(key, value === true ? "" : String(value));
  }
}

/** @param {Element} element @param {readonly unknown[]} children */
function append(element, children) {
  for (const child of children.flat(Infinity)) {
    if (child === null || child === undefined || child === false) continue;
    element.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
}

/**
 * @template {keyof HTMLElementTagNameMap} K
 * @param {K} tag
 * @param {Attributes | null} [props]
 * @param {...Child} children
 * @returns {HTMLElementTagNameMap[K]}
 */
export function h(tag, props, ...children) {
  const element = document.createElement(tag);
  apply(element, props);
  append(element, children);
  return element;
}

/**
 * @template {keyof SVGElementTagNameMap} K
 * @param {K} tag
 * @param {Attributes | null} [props]
 * @param {...Child} children
 * @returns {SVGElementTagNameMap[K]}
 */
export function s(tag, props, ...children) {
  const element = document.createElementNS(SVG_NS, tag);
  apply(element, props);
  append(element, children);
  return element;
}

/** @param {number} [most] @returns {(report: { key: string, text: string }, error: unknown) => void} */
export function reporter(most) {
  /** @type {Set<string>} */
  const seen = new Set();
  return (report, error) => {
    if (seen.has(report.key)) return;
    if (seen.size >= (most || 64)) seen.delete(/** @type {string} */ (seen.values().next().value));
    seen.add(report.key);
    console.error(report.text, error);
  };
}

/**
 * @template {GlobalEventHandlers} E
 * @template {keyof GlobalEventHandlersEventMap} K
 * @param {E} element
 * @param {K} type
 * @param {(event: GlobalEventHandlersEventMap[K]) => void} handler
 * @returns {E}
 */
export function on(element, type, handler) {
  element.addEventListener(type, handler);
  return element;
}

/** @param {string} kind @param {string | null} [label] */
export function shape(kind, label) {
  /** @type {Attributes} */
  const props = { class: "shape", viewBox: "0 0 12 12", width: 12, height: 12, "aria-hidden": label ? null : "true" };
  if (label) {
    props.role = "img";
    props["aria-label"] = label;
  }
  const svg = s("svg", props);
  if (kind === "invariant") svg.append(s("rect", { x: 1, y: 1, width: 10, height: 10, class: "fill-invariant" }));
  else if (kind === "anomaly") svg.append(s("path", { d: "M6 0.8 L11.4 11 L0.6 11 Z", class: "fill-anomaly" }));
  else if (kind === "observation") svg.append(s("circle", { cx: 6, cy: 6, r: 5.2, class: "fill-observation" }));
  else if (kind === "clear") svg.append(s("path", { d: "M1.5 6.5 L4.6 9.6 L10.5 2.6", class: "stroke-clear" }));
  else if (kind === "not_checked") svg.append(s("rect", { x: 1, y: 1, width: 10, height: 10, class: "fill-hatch" }));
  else svg.append(s("rect", { x: 1.5, y: 1.5, width: 9, height: 9, class: "fill-none" }));
  return svg;
}

export const SHAPE_WORDS = {
  invariant: "Invariant broken",
  anomaly: "Anomaly",
  observation: "Observation",
  clear: "Checked and clear",
  not_checked: "Not checked",
  unknown: "No class",
};

/** @param {string} caption @param {string} text */
export function command(caption, text) {
  const button = h("button", { type: "button", class: "copy" }, "Copy");
  on(button, "click", () => {
    const done = () => { button.textContent = "Copied"; };
    if (navigator.clipboard && navigator.clipboard.writeText) navigator.clipboard.writeText(text).then(done, () => {});
  });
  return h("div", { class: "command" },
    h("div", { class: "command-head" }, h("span", null, caption), button),
    h("pre", null, h("code", null, text)));
}
