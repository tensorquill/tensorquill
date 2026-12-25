// What the run view says of how the run was set up: the setup facts of the run's manifest (GET /v1/runs/{id}'s `manifest`) and
// nothing else, in a fixed order, a nested value by its dotted name, a value withheld when it was recorded said as withheld,
// a fact the manifest does not hold said as not recorded, and each earlier start the manifest keeps by what differed from
// this one. The run's labels (project, name, group, role, tags, config) are not setup facts and are not said here. On a
// restart the SDK and the server keep the earliest `created_at`, and an earlier start's entry holds no time: so `created_at`
// is said once, as when the run first started, and no start is given a time it does not hold.

import { lastKnown } from "./freshness.js";
import { attemptWords } from "./ranks.js";
import { plural } from "./words.js";

export const SETUP_KEYS = ["sdk_version", "python_version", "torch_version", "versions", "capture", "numerical_settings", "distributed",
  "hardware", "readers", "git", "run_id_source"];
export const SETUP_LINES_SHOWN = 40;
const WITHHELD = { credential: "a credential", private_path: "a private path", unparseable_uri: "an address that could not be read" };

function isObject(value) {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

function utc(text) {
  const ms = typeof text === "string" ? Date.parse(text) : NaN;
  return Number.isFinite(ms) ? new Date(ms).toISOString().slice(0, 19).replace("T", " ") + " UTC" : null;
}

function valueText(value) {
  if (typeof value === "string") {
    const marker = /^<redacted:([a-z_]+)>$/.exec(value);
    return marker ? "withheld when it was recorded (" + (WITHHELD[marker[1]] || marker[1].replace(/_/g, " ")) + ")" : value;
  }
  if (value === null) return "none";
  if (Array.isArray(value)) return value.length ? value.map((item) => (isObject(item) || Array.isArray(item) ? JSON.stringify(item) : valueText(item))).join(", ") : "none";
  return String(value);
}

function flatten(name, value, out) {
  if (isObject(value) && Object.keys(value).length) {
    for (const inner of Object.keys(value).sort()) flatten(name + "." + inner, value[inner], out);
  } else {
    out.push(name + ": " + (isObject(value) ? "none" : valueText(value)));
  }
  return out;
}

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
export function setupView(manifest, stale, now) {
  const known = lastKnown(stale, typeof now === "number" ? now : Date.now());
  const lines = [];
  if (!isObject(manifest) || !Object.keys(manifest).length) {
    lines.push("The server holds no manifest of this run, so how it was set up is not known.");
  } else {
    const created = utc(manifest.created_at);
    const read = utc(isObject(manifest.numerical_settings) ? manifest.numerical_settings.read_at_utc : null);
    const restarted = Array.isArray(manifest.earlier_attempts) && manifest.earlier_attempts.some(isObject);
    const times = [created ? (restarted ? "the run first started at " : "the run started at ") + created : null,
      read ? "the numerical settings shown were first read at " + read : null].filter(Boolean);
    lines.push("As the run's manifest gives it" + (times.length ? " (" + times.join("; ") + ")" : "") + ":");
    for (const key of SETUP_KEYS) if (Object.prototype.hasOwnProperty.call(manifest, key)) flatten(key, manifest[key], lines);
    const absent = SETUP_KEYS.filter((key) => !Object.prototype.hasOwnProperty.call(manifest, key));
    if (absent.length) lines.push("Not recorded: " + absent.join(", ") + ".");
    for (const earlier of Array.isArray(manifest.earlier_attempts) ? manifest.earlier_attempts : []) {
      if (isObject(earlier)) lines.push(earlierLine(earlier, manifest));
    }
  }
  const said = lines.map((line) => known.lead(line));
  const folded = said.slice(SETUP_LINES_SHOWN);
  return { heading: "Setup", shown: said.slice(0, SETUP_LINES_SHOWN), folded, more: folded.length ? plural(folded.length, "more line", "more lines") : "" };
}
