// A run's progress status as the page reads it. The server hands on its watchdog.json as stored, and a file damaged by hand or
// by a disk can hold a value of a type no server writes. The page keeps each field only at the type the server writes, by the
// table and the names of the Python reader (`read_watchdog` in sdk/src/tensorquill/evidence_status.py; the shared cases in
// sdk/tests/fixtures/status_types/cases.json hold the two together), so that no function of the page is handed another.

/** @import { RunStatus, StatusRank } from "../../../types/api" */
/** @typedef {(value: unknown) => boolean} Check */
/** @typedef {Record<string, unknown>} Fields */

/** @param {unknown} value @returns {value is number} */
const whole = (value) => Number.isInteger(value);
/** @param {unknown} value */
const number = (value) => typeof value === "number";
/** @param {unknown} value */
const fromZero = (value) => whole(value) && value >= 0;
/** @param {Check} test @returns {Check} */
const orNull = (test) => (value) => value === null || test(value);
/** @param {unknown} value */
const text = (value) => typeof value === "string";
/** @param {unknown} value */
const flag = (value) => typeof value === "boolean";
/** @param {unknown} value @returns {value is Fields} */
const object = (value) => value !== null && typeof value === "object" && !Array.isArray(value);
/** @param {unknown} value @returns {value is unknown[]} */
const list = (value) => Array.isArray(value);
/** @param {unknown} value */
const counts = (value) => object(value) && Object.values(value).every(whole);
/** @param {unknown} value */
const stop = (value) => object(value) && (!("reason" in value) || text(value.reason)) && (!("seconds" in value) || number(value.seconds)) &&
  (value.step === undefined || orNull(fromZero)(value.step));

const PAUSE_NUMBERS = ["count", "total_seconds", "max_seconds", "last_seconds"];
// The type of each field of a status as the server writes it (server/src/watchdog/status.rs `run_status`, with
// `refresh_seconds` and `run_state` from ingest/statuses.rs and the judge's keys from ingest/judge_intake.rs).
/** @satisfies {Record<Exclude<keyof RunStatus, "schema_version" | "ranks" | "pauses">, Check>} */
const STATUS_FIELDS = {
  abandoned: flag, critical_seconds: number, cross_rank_unread: object,
  duplicate_batches: (value) => object(value) && (!("kind" in value) || value.kind === "duplicate_batches"),
  incidents: list, missing_ranks: (value) => list(value) && value.every(fromZero), missing_ranks_omitted: fromZero,
  ranks_compared: (value) => list(value) && value.every(fromZero), recommended_silent_seconds: orNull(number), refresh_seconds: number,
  replica: object, restart: list, run_id: text, run_state: object, server_running: flag, silent_factor: number,
  silent_floor_seconds: number, start_seconds: number, pause_seconds: number, summary: text, world_size: orNull(whole), written_at_ms: number,
};
/** @satisfies {Record<Exclude<keyof StatusRank, "rank">, Check>} */
const RANK_FIELDS = {
  attempt: whole, attempt_without_steps: flag, capture_stopped: stop, dropped_row_keys: counts, dropped_rows: whole, ended: object,
  heartbeat_age_seconds: orNull(number), last_step: orNull(whole), late_steps_confirmed: whole, lines_left_out: whole, lines_skipped: whole,
  liveness: text, liveness_reason: text, phase: text, phase_seconds: number, refused_batch_keys: counts, refused_batches: whole,
  rows_not_newer: whole, scalars_not_newer: whole, seconds_since_progress: number, severity: orNull(text), stack: object, state: text,
  silence_threshold_seconds: number, critical_after_seconds: number,
  stopped_as: text, stream: text, superseded_rows: whole, work: orNull(whole),
};

// Whether an incident of the status can be listed, by the readers' rule (`_not_read_shape`): an object whose kind is a text that is
// not empty.
/** @param {unknown} incident */
function listable(incident) {
  return object(incident) && text(incident.kind) && incident.kind !== "";
}

// The status as the read API answered it (`null` for none) read as the page reads it: { status, notRead }. `status` keeps each
// field the server writes only at the type it writes it, leaves out a rank entry that is not an object or whose `rank` is not a
// whole number of at least 0, and an incident that cannot be listed, and keeps a key it does not know as it is; it is null for
// none, and for an answer that is not an object, holds no list of ranks or gives another schema version than 1, which no
// reader reads as a status. `notRead` names what was left out, sorted, each once, from a fixed vocabulary that holds no value or
// key of the answer: a top-level field by its name, `ranks[]` for a rank entry, `ranks[].<field>` for a field of one,
// `run_state.reasons`, `pauses` for a phase without its four numbers, and `incidents` for an incident not listed. An absent field
// is not named. The answer is not changed. Unlike the Python reader it reads a status that gives no schema version, as the page's
// own test fixtures do, and it cleans no text: a text kept is shown as text.
/** @param {unknown} answer @returns {{status: RunStatus | null, notRead: string[]}} */
export function readStatus(answer) {
  if (!object(answer) || !list(answer.ranks) || ("schema_version" in answer && answer.schema_version !== 1)) return { status: null, notRead: [] };
  /** @type {Set<string>} */
  const named = new Set();
  // Built by entries, so that a key "__proto__" of the answer stays a key and never becomes the prototype of what is kept.
  /**
   * @param {Fields} of
   * @param {(key: string, value: unknown) => boolean} read
   * @param {(key: string) => string} name
   */
  const kept = (of, read, name) => Object.fromEntries(Object.entries(of).filter(([key, value]) => {
    if (read(key, value)) return true;
    named.add(name(key));
    return false;
  }));
  /** @param {Record<string, Check>} table @returns {(key: string, value: unknown) => boolean} */
  const typed = (table) => (key, value) => !Object.hasOwn(table, key) || table[key](value);
  /** @type {Fields & {ranks?: StatusRank[]}} */
  const status = kept(answer, typed(STATUS_FIELDS), (key) => key);
  if (object(status.run_state) && "reasons" in status.run_state && !list(status.run_state.reasons)) {
    status.run_state = Object.fromEntries(Object.entries(status.run_state).filter(([key]) => key !== "reasons"));
    named.add("run_state.reasons");
  }
  if ("pauses" in status) {
    /** @param {string} phase @param {unknown} stats */
    const read = (phase, stats) => object(stats) && PAUSE_NUMBERS.every((key) => number(stats[key]));
    if (object(status.pauses)) status.pauses = kept(status.pauses, read, () => "pauses");
    else {
      delete status.pauses;
      named.add("pauses");
    }
  }
  status.ranks = [];
  for (const entry of answer.ranks) {
    if (!object(entry)) {
      named.add("ranks[]");
      continue;
    }
    if ("rank" in entry && !fromZero(entry.rank)) {
      named.add("ranks[].rank");
      continue;
    }
    status.ranks.push(kept(entry, typed(RANK_FIELDS), (key) => "ranks[]." + key));
  }
  if (list(status.incidents) && !status.incidents.every(listable)) {
    status.incidents = status.incidents.filter(listable);
    named.add("incidents");
  }
  return { status: /** @type {RunStatus} */ (status), notRead: [...named].sort() };
}

// As in evidence_checks._status_kinds_not_read, a dropped liveness input invalidates
// the status's stall and silence incidents. The raw typed fields stay independently readable.
const LIVENESS_INPUTS = ["summary", "ranks[]", "ranks[].rank", "ranks[].state", "ranks[].severity", "ranks[].last_step",
  "missing_ranks", "missing_ranks_omitted", "world_size", "incidents"];

/** @param {readonly string[] | undefined} notRead @param {RunStatus | null} [status] */
export function unreadLiveness(notRead, status) {
  // One malformed item also adds "incidents" to the page's list. Python still reads its valid siblings.
  return notRead?.some((name) => LIVENESS_INPUTS.includes(name) && (name !== "incidents" || !status?.incidents));
}

/** @param {unknown} answer */
export function displayStatus(answer) {
  const { status, notRead } = readStatus(answer);
  if (status?.incidents && unreadLiveness(notRead, status)) {
    status.incidents = status.incidents.filter(({ kind }) => kind !== "job_stalled" && kind !== "rank_silent");
  }
  return { status, notRead };
}

// What the page says of a status whose fields `notRead` names (`readStatus`), or null when it names none.
/** @param {readonly string[]} [notRead] */
export function statusNotReadSentence(notRead) {
  if (!Array.isArray(notRead) || !notRead.length) return null;
  return "Part of this run's status could not be read (" + notRead.join(", ") + ": not of the type the server writes), so it is not shown.";
}
