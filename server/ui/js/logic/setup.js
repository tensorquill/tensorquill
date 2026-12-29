/** @import { Manifest } from "../../../types/api" */
/** @import { Stale } from "../../../types/app" */
// What the run view says of how the run was set up: the setup facts of the run's manifest (GET /v1/runs/{id}'s `manifest`) and
// nothing else, in a fixed order, a nested value by its dotted name, a value withheld when it was recorded said as withheld,
// a fact the manifest does not hold said as not recorded, and each earlier start the manifest keeps by what differed from
// this one. The run's labels (project, name, group, role, tags, config) are not setup facts and are not said here. On a
// restart the SDK and the server keep the earliest `created_at`, and an earlier start's entry holds no time: so `created_at`
// is said once, as when the run first started, and no start is given a time it does not hold. The numerical settings shown
// were first read at the earliest time the manifest records them read: their own `read_at_utc`, or that of an earlier start's
// settings (`earlier_starts`) equal to them as the SDK compares them, after a start with other settings. A name or a value of
// the run is shown as text with its control and direction characters made visible (`visibleText`).

import { lastKnown } from "./freshness.js";
import { visibleText } from "./guidance.js";
import { attemptWords } from "./ranks.js";
import { plural } from "./words.js";

/** @type {readonly (keyof Manifest)[]} */
export const SETUP_KEYS = ["sdk_version", "python_version", "torch_version", "versions", "capture", "numerical_settings", "distributed",
  "hardware", "readers", "git", "run_id_source"];
export const SETUP_LINES_SHOWN = 40;
/** @type {Readonly<Partial<Record<string, string>>>} */
const WITHHELD = { credential: "a credential", private_path: "a private path", unparseable_uri: "an address that could not be read" };

/** @template T @param {T} value @returns {value is T & Record<string, unknown>} */
function isObject(value) {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

/** @param {unknown} text */
function utc(text) {
  const ms = typeof text === "string" ? Date.parse(text) : NaN;
  return Number.isFinite(ms) ? new Date(ms).toISOString().slice(0, 19).replace("T", " ") + " UTC" : null;
}

/** @param {unknown} value @returns {string} */
function valueText(value) {
  if (typeof value === "string") {
    const marker = /^<redacted:([a-z_]+)>$/.exec(value);
    return marker ? "withheld when it was recorded (" + (WITHHELD[marker[1]] || marker[1].replace(/_/g, " ")) + ")" : value;
  }
  if (value === null) return "none";
  if (Array.isArray(value)) return value.length ? value.map((item) => (isObject(item) || Array.isArray(item) ? JSON.stringify(item) : valueText(item))).join(", ") : "none";
  return String(value);
}

// A block of numerical settings as the SDK compares two starts' (`_comparable` in manifest.py): each setting's value, the
// reason it was not read and the length it was cut from, and the block's own reason.
/** @param {Record<string, unknown>} block */
function comparable(block) {
  const settings = isObject(block.settings) ? block.settings : {};
  return JSON.stringify([Object.keys(settings).sort().flatMap((name) => {
    const setting = settings[name];
    if (!isObject(setting)) return [];
    return [[name, ["value", "not_read", "cut_from_length"].filter((key) => Object.hasOwn(setting, key)).map((key) => [key, setting[key]])]];
  }),
  block.not_read ?? null]);
}

/** @param {unknown} block */
function firstRead(block) {
  if (!isObject(block)) return null;
  const same = (Array.isArray(block.earlier_starts) ? block.earlier_starts : []).filter((start) => isObject(start) && comparable(start) === comparable(block));
  const times = [block, ...same].map((start) => (typeof start.read_at_utc === "string" ? Date.parse(start.read_at_utc) : NaN)).filter(Number.isFinite);
  return times.length ? utc(new Date(Math.min(...times)).toISOString()) : null;
}

/** @param {string} name @param {unknown} value @param {string[]} out @returns {string[]} */
function flatten(name, value, out) {
  if (isObject(value) && Object.keys(value).length) {
    for (const inner of Object.keys(value).sort()) flatten(name + "." + inner, value[inner], out);
  } else {
    out.push(name + ": " + (isObject(value) ? "none" : valueText(value)));
  }
  return out;
}

/** @param {Record<string, unknown>} earlier @param {Record<string, unknown>} manifest */
function earlierLine(earlier, manifest) {
  const names = Object.keys(earlier).filter((name) => name !== "created_at" && name !== "attempt").sort()
    .filter((name) => JSON.stringify(earlier[name]) !== JSON.stringify(manifest[name]));
  const said = names.map((name) => (isObject(earlier[name]) || isObject(manifest[name]) ? name :
    name + " " + valueText(earlier[name]) + " then " + (Object.prototype.hasOwnProperty.call(manifest, name) ? valueText(manifest[name]) : "not recorded")));
  const which = typeof earlier.attempt === "number" ? ", " + attemptWords(earlier.attempt) + "," : "";
  return "An earlier start" + which + " had " + (said.length ? said.join(", ") : "the same setup facts") + ".";
}

// The Setup part's heading and lines: `shown` up to SETUP_LINES_SHOWN lines and `folded` the rest, with `more`, the words of
// the folded lines' count; every line led by the last-known words when the view's latest read failed (`stale`).
/** @param {Manifest | null | undefined} manifest @param {Stale | null} [stale] @param {number} [now] */
export function setupView(manifest, stale, now) {
  const known = lastKnown(stale, typeof now === "number" ? now : Date.now());
  const lines = [];
  if (!isObject(manifest) || !Object.keys(manifest).length) {
    lines.push("The server holds no manifest of this run, so how it was set up is not known.");
  } else {
    const created = utc(manifest.created_at);
    const read = firstRead(manifest.numerical_settings);
    const restarted = Array.isArray(manifest.earlier_attempts) && manifest.earlier_attempts.some(isObject);
    const times = [created ? (restarted ? "the run first started at " : "the run started at ") + created : null,
      read ? "the numerical settings shown were first read at " + read : null].filter(Boolean);
    lines.push("As the run's manifest gives it" + (times.length ? " (" + times.join("; ") + ")" : "") + ":");
    const omitted = manifest.omissions_and_redactions?.counts?.setup_fields_omitted;
    if (typeof omitted === "number" && Number.isSafeInteger(omitted) && omitted > 0) {
      lines.push("The manifest omitted " + plural(omitted, "setup entry", "setup entries") + ". Lists may be incomplete.");
    }
    for (const key of SETUP_KEYS) if (Object.prototype.hasOwnProperty.call(manifest, key)) flatten(key, manifest[key], lines);
    const absent = SETUP_KEYS.filter((key) => !Object.prototype.hasOwnProperty.call(manifest, key));
    if (absent.length) lines.push("Not recorded: " + absent.join(", ") + ".");
    for (const earlier of Array.isArray(manifest.earlier_attempts) ? manifest.earlier_attempts : []) {
      if (isObject(earlier)) lines.push(earlierLine(earlier, manifest));
    }
  }
  const said = lines.map((line) => known.lead(visibleText(line)));
  const folded = said.slice(SETUP_LINES_SHOWN);
  return { heading: "Setup", shown: said.slice(0, SETUP_LINES_SHOWN), folded, more: folded.length ? plural(folded.length, "more line", "more lines") : "" };
}
