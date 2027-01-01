/** @import { RecoveryCatalog } from "../../../types/recovery-data" */
/** @import { SetupEvidence } from "../../../types/recovery" */
/** @import { Manifest, JsonValue } from "../../../types/api" */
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

import { setupHistory } from "./setup-history.js";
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

/** @param {string} text */
const privateText = text => /[\\/]|(?:^|[_.-])(?:password|secret|api_?key|credentials?|host_?name|url|private_?key|config|prompt|path)(?:$|[_.-])/i.test(text);

const unavailableReasons = new Set([
  "the model is on cpu, and accelerators are read only for the device the model is on",
  "torch is not imported", "the model's device was not given", "settings exceeded the manifest size limit",
]);
/** @type {Readonly<Record<string, readonly string[]>>} */
const hardwareSources = {
  device_type: [],
  accelerator: ["torch.backends.mps.get_name()"],
  device_count: ["torch.cuda.device_count()", "torch.mps.device_count()"],
  memory_per_device_bytes: ["torch.cuda.get_device_properties(i).total_memory", "torch.mps.recommended_max_memory()"],
  runtime_version: ["torch.version.hip", "torch.version.cuda", "platform.mac_ver()"],
  cpu_count: ["os.cpu_count()"],
  machine: ["platform.machine()"],
  platform: ["platform.system(), platform.release()"],
};
const readers = "gradient router attention dataset checkpoint update tensor";
const numerical = [
  "torch.are_deterministic_algorithms_enabled()", "torch.is_deterministic_algorithms_warn_only_enabled()",
  "torch.backends.cudnn.deterministic", "torch.backends.cudnn.benchmark", "torch.backends.cuda.matmul.allow_tf32",
  "torch.utils.deterministic.fill_uninitialized_memory", "torch.backends.cuda.matmul.fp32_precision",
  "torch.backends.cudnn.allow_tf32",
];

/** @typedef {Record<string, JsonValue>} Block */
/** @param {unknown} raw @param {string} keys @param {string} [lists] @returns {Block} */
function fields(raw, keys, lists = "") {
  /** @type {Block} */
  const out = {};
  if (!isObject(raw)) return out;
  for (const key of keys.split(" ")) {
    const v = raw[key];
    if (key === "not_read" && typeof v === "string") out[key] = unavailableReasons.has(v) ? v : "unavailable";
    else if (v === null || typeof v === "boolean" || typeof v === "number" && Number.isFinite(v)) out[key] = v;
    else if (typeof v === "string") out[key] = privateText(v) && !/^<redacted:[a-z_]+>$/.test(v) ? "<redacted:withheld>" : v;
    else if (lists && lists.split(" ").includes(key) && Array.isArray(v)) {
      out[key] = v.slice(0, 64).map(item => typeof item === "string" && !privateText(item) || Number.isSafeInteger(item)
        ? item : "<redacted:withheld>");
    }
  }
  return out;
}

/** @param {unknown} raw @returns {Block} */
function settings(raw) {
  const out = fields(raw, "read_at read_at_utc starts not_read origin origin_start earlier_starts_left_out earlier_starts_not_recorded");
  if (isObject(raw) && isObject(raw.settings)) {
    /** @type {Block} */
    const entries = {};
    for (const name of numerical) {
      if (isObject(raw.settings[name])) entries[name] = fields(raw.settings[name], "value not_read cut_from_length");
    }
    out.settings = entries;
  }
  return out;
}

/** @param {unknown} raw @returns {Block} */
function attemptFacts(raw) {
  const out = fields(raw, "sdk_version python_version torch_version world_size pinned_flush attempt created_at");
  if (isObject(raw) && isObject(raw.hardware)) {
    const hardware = fields(raw.hardware, "read_at not_read");
    for (const [name, sources] of Object.entries(hardwareSources)) {
      const rawFact = raw.hardware[name];
      if (!isObject(rawFact)) continue;
      const fact = fields(rawFact, "value not_read");
      const { source, value, devices_left_out: omitted } = rawFact;
      if (typeof source === "string" && (sources.includes(source) || name === "accelerator" &&
          /^torch\.cuda\.get_device_properties\((?:0|[1-9]\d?|1[01]\d|12[0-7])\)\.name$/.test(source))) {
        fact.source = source;
      }
      if (name === "memory_per_device_bytes") {
        if (typeof omitted === "number" && Number.isSafeInteger(omitted) && omitted > 0) fact.devices_left_out = omitted;
        if (Array.isArray(value) && value.length <= 64 && value.every(v => Number.isSafeInteger(v) && v >= 0) &&
            (omitted === undefined || fact.devices_left_out)) fact.value = value.slice();
        else if (value !== undefined) fact.value = "<redacted:withheld>";
      } else if (value !== undefined && (name === "device_count" || name === "cpu_count" ?
          typeof value !== "number" || !Number.isSafeInteger(value) || value < 0 :
          typeof value !== "string" || !value.length || value.length > 160)) {
        fact.value = "<redacted:withheld>";
      }
      if ("cut_from_length" in rawFact) fact.value = "<redacted:withheld>";
      hardware[name] = fact;
    }
    out.hardware = hardware;
  }
  return out;
}

/** @param {unknown} raw @param {string} [run] @returns {Manifest|null} */
function setupManifest(raw, run) {
  if (!isObject(raw) || run !== undefined && raw.run_id != null && raw.run_id !== run ||
      raw.schema_version !== undefined && raw.schema_version !== 1) return null;
  const out = attemptFacts(raw);
  if (typeof raw.run_id === "string") out.run_id = raw.run_id;
  if (typeof raw.run_id_source === "string" && !privateText(raw.run_id_source)) out.run_id_source = raw.run_id_source;
  if (isObject(raw.versions)) out.versions = fields(raw.versions, "python torch sdk python_version torch_version sdk_version");
  if (isObject(raw.git)) {
    const git = fields(raw.git, "commit dirty branch");
    if (typeof raw.git.remote === "string" && /^<redacted:(credential|private_path|unparseable_uri)>$/.test(raw.git.remote)) {
      git.remote = raw.git.remote;
    }
    out.git = git;
  }
  if (isObject(raw.distributed)) out.distributed = fields(raw.distributed, "rank world_size backend local_rank");
  if (isObject(raw.readers)) out.readers = fields(raw.readers, readers, readers);
  if (isObject(raw.capture)) {
    const capture = fields(raw.capture, "mode every layers grads weights updates system data_wait auto_step probe probe_every " +
      "replica replica_every token_entropy frozen_check pinned_flush_requested pinned_flush_resolved clip_details " +
      "probe_requested probe_status reader_overrides", "layers reader_overrides");
    if (isObject(raw.capture.reader_matches)) capture.reader_matches = fields(raw.capture.reader_matches, readers, readers);
    out.capture = capture;
  }
  if (isObject(raw.numerical_settings)) {
    const block = settings(raw.numerical_settings);
    if (Array.isArray(raw.numerical_settings.earlier_starts)) {
      block.earlier_starts = raw.numerical_settings.earlier_starts.slice(-8).map(settings);
    }
    out.numerical_settings = block;
  }
  if (Array.isArray(raw.earlier_attempts)) out.earlier_attempts = raw.earlier_attempts.slice(-8).map(attemptFacts);
  if (typeof raw.earlier_attempts_left_out === "number") out.earlier_attempts_left_out = raw.earlier_attempts_left_out;
  const ledger = raw.omissions_and_redactions;
  if (isObject(ledger) && isObject(ledger.counts) && typeof ledger.counts.setup_fields_omitted === "number") {
    out.omissions_and_redactions = { counts: { setup_fields_omitted: ledger.counts.setup_fields_omitted } };
  }
  return out;
}

/** @param {unknown} value @returns {string} */
function valueText(value) {
  if (typeof value === "string") {
    const marker = /^<redacted:([a-z_]+)>$/.exec(value);
    if (marker) return "withheld when it was recorded (" + (WITHHELD[marker[1]] || marker[1].replace(/_/g, " ")) + ")";
    return privateText(value) ? "withheld" : value;
  }
  if (value === null) return "none";
  if (Array.isArray(value)) return value.length ? value.map((item) => (isObject(item) || Array.isArray(item) ? "structured entry" : valueText(item))).join(", ") : "none";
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
  const same = (Array.isArray(block.earlier_starts) && isObject(block.settings) && Object.keys(block.settings).length &&
    !unavailable(block.settings) ? block.earlier_starts : [])
    .filter((start) => isObject(start) && !unavailable(start.settings) && comparable(start) === comparable(block));
  const times = [block, ...same].map((start) => (typeof start.read_at_utc === "string" ? Date.parse(start.read_at_utc) : NaN)).filter(Number.isFinite);
  return times.length ? utc(new Date(Math.min(...times)).toISOString()) : null;
}

/** @param {string} name @param {unknown} value @param {string[]} out @returns {string[]} */
function flatten(name, value, out) {
  if (name === "numerical_settings.earlier_starts" && Array.isArray(value)) {
    value.slice(-8).forEach((start, i) => flatten(name + "." + (i + 1), start, out));
  } else if (isObject(value) && Object.keys(value).length) {
    for (const inner of Object.keys(value).sort()) {
      if (privateText(inner)) out.push(name + ": withheld entry");
      else flatten(name + "." + inner, value[inner], out);
    }
  } else {
    out.push(name + ": " + (isObject(value) ? "none" : valueText(value)));
  }
  return out;
}

/** @param {unknown} value @returns {boolean} */
function unavailable(value) {
  if (typeof value === "string") return privateText(value) || /^<(?:redacted:|truncated>|cut:)/.test(value);
  if (typeof value === "number") return !Number.isFinite(value) || Number.isInteger(value) && !Number.isSafeInteger(value);
  if (Array.isArray(value)) return value.some(unavailable);
  return isObject(value) && Object.entries(value).some(([key, child]) =>
    privateText(key) || ["_tq_redacted", "_tq_truncated", "cut_from_length", "omitted", "refused"].includes(key) || unavailable(child));
}

/** @param {string} key @param {Record<string, unknown>} hardware */
function observation(key, hardware) {
  const entry = hardware[key];
  if (!isObject(entry) || entry.value == null || unavailable(entry.value) || "not_read" in entry ||
      "devices_left_out" in entry || key !== "device_type" && typeof entry.source !== "string") return null;
  const count = hardware.device_count;
  if (isObject(count) && typeof count.value === "number") {
    if (key === "memory_per_device_bytes" && Array.isArray(entry.value) && entry.value.length !== count.value) return null;
    if (key === "accelerator" && typeof entry.source === "string") {
      const index = /\((\d+)\)/.exec(entry.source);
      if (index && Number(index[1]) >= count.value) return null;
    }
  }
  return entry;
}

/** @param {Record<string, unknown>} earlier @param {Record<string, unknown>} manifest */
function earlierLine(earlier, manifest) {
  const allowed = new Set([...SETUP_KEYS, "world_size", "pinned_flush"]);
  const names = Object.keys(earlier).filter(name => {
    if (!allowed.has(name) || !Object.hasOwn(manifest, name)) return false;
    const a = earlier[name], b = manifest[name];
    if (name === "hardware" && isObject(a) && isObject(b)) {
      return Object.keys(a).some(key => {
        const left = observation(key, a), right = observation(key, b);
        return left && right && left.source === right.source &&
          (key !== "memory_per_device_bytes" || Array.isArray(left.value) && Array.isArray(right.value) &&
            left.value.length === right.value.length) &&
          JSON.stringify(left.value) !== JSON.stringify(right.value);
      });
    }
    return a != null && b != null && !unavailable(a) && !unavailable(b) && a !== b;
  }).sort();
  const said = names.map((name) => (isObject(earlier[name]) || isObject(manifest[name]) ? name :
    name + " " + valueText(earlier[name]) + " then " + valueText(manifest[name])));
  const which = typeof earlier.attempt === "number" ? ", " + attemptWords(earlier.attempt) + "," : "";
  return "An earlier start" + which + (said.length ? " had " + said.join(", ") : " has no confirmed differences") + ".";
}

// The Setup part's heading and lines: `shown` up to SETUP_LINES_SHOWN lines and `folded` the rest, with `more`, the words of
// the folded lines' count; every line led by the last-known words when the view's latest read failed (`stale`).
/** @param {Manifest | null | undefined} raw @param {Stale | null} [stale] @param {number} [now] @param {string} [run] */
export function setupView(raw, stale, now, run) {
  const manifest = setupManifest(raw, run);
  const known = lastKnown(stale, typeof now === "number" ? now : Date.now());
  const lines = [];
  let introCount = 1;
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
    const earlier = manifest["earlier_attempts_left_out"];
    if (typeof earlier === "number" && Number.isSafeInteger(earlier) && earlier > 0) {
      lines.push("The manifest omitted " + plural(earlier, "earlier setup", "earlier setups") + ".");
    }
    introCount = lines.length;
    for (const key of SETUP_KEYS) {
      if (Object.hasOwn(manifest, key)) flatten(key, manifest[key], lines);
      if (key === "numerical_settings" && isObject(raw?.numerical_settings) && isObject(raw.numerical_settings.settings)) {
        for (const env of ["os.environ.get('CUBLAS_WORKSPACE_CONFIG')", "os.environ.get('CUDA_DEVICE_MAX_CONNECTIONS')"]) {
          if (Object.hasOwn(raw.numerical_settings.settings, env)) lines.push("Numerical setting withheld");
        }
      }
    }
    const absent = SETUP_KEYS.filter((key) => !Object.prototype.hasOwnProperty.call(manifest, key));
    if (absent.length) lines.push("Not recorded: " + absent.join(", ") + ".");
    for (const earlier of Array.isArray(manifest.earlier_attempts) ? manifest.earlier_attempts : []) {
      if (isObject(earlier)) lines.push(earlierLine(earlier, manifest));
    }
  }
  const said = lines.flatMap((line) => {
    const text = visibleText(line);
    if (text.length <= 160) return known.lead(text);
    const preview = known.lead(text.slice(0, 159) + "…");
    return line.startsWith("capture.layers: ") ? [preview,
      "Layer list shortened. In Curves & Evals, search by name. Layer results show recorded layers. Parameter results may share the name."] : preview;
  });
  const folded = said.slice(SETUP_LINES_SHOWN);
  return { heading: "Setup", introCount, shown: said.slice(0, SETUP_LINES_SHOWN), folded, more: folded.length ? plural(folded.length, "more line", "more lines") : "" };
}

/** @param {RecoveryCatalog} catalog @returns {SetupEvidence} */
export function setupEvidence(catalog) {
  const manifest = catalog.setup_state === "available" ? setupManifest(catalog.setup, catalog.run_id) : null;
  if (!manifest && catalog.setup_state === "available") {
    return { manifest, starts: [], comparisons: [], omitted: [], incomplete: true, reason: "read_error" };
  }
  return { manifest, ...setupHistory(catalog) };
}
