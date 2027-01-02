/** @import { LocalEnvelope, LocalIdentity } from "../../../types/local" */
export const MAX_BYTES = 8 * 1024 * 1024;

/** @param {unknown} condition @returns {asserts condition} */
export function requireValid(condition) {
  if (!condition) throw new Error("invalid");
}

// Decode each key before insertion. JSON.parse on an entire document would
// lose repeated keys and the difference between an integer and a float.
/** @param {Uint8Array} bytes @returns {unknown} */
export function localJSON(bytes) {
  requireValid(bytes instanceof Uint8Array && bytes.length <= MAX_BYTES);
  const text = new TextDecoder("utf-8", { fatal: true, ignoreBOM: true }).decode(bytes);
  const encoder = new TextEncoder();
  const white = /[ \r\n\t]*/y;
  const token = /"(?:[^"\\]|\\.){0,24576}"|-?(?:0|[1-9]\d{0,127})(?:\.\d{1,128})?(?:[eE][+-]?\d{1,128})?|true|false|null/y;
  let entries = 0, captureEntries = 0;
  let at = 0;
  function next() {
    white.lastIndex = at;
    white.exec(text);
    at = white.lastIndex;
    return text[at];
  }
  function scalar() {
    token.lastIndex = at;
    const raw = token.exec(text)?.[0];
    requireValid(raw);
    at = token.lastIndex;
    /** @type {unknown} */
    const value = JSON.parse(raw);
    if (typeof value === "string") {
      requireValid(!/[\ud800-\udfff]/u.test(value) && encoder.encode(value).length <= 4096);
    } else if (typeof value === "number") {
      requireValid(Number.isFinite(value));
      if (/[.eE]/.test(raw)) return new Number(value);
      if (!Number.isSafeInteger(value)) return BigInt(raw);
    }
    return value;
  }
  /** @param {string} section @param {string} key */
  function child(section, key) {
    if (section === "root" && (key === "summary" || key === "basis")) return "report";
    if ((section === "root" || section === "report") && key === "payload") return "payload";
    if (section === "payload" && key === "capture") return "capture";
    if (section === "row" && key === "data") return "data";
    if (section === "data" && key === "peer") return "peer";
    if (section === "peer" && key === "payload") return "peerPayload";
    if (section === "peerPayload" && key === "capture") return "peerCapture";
    return "";
  }
  /** @param {number} depth @returns {unknown} */
  function read(depth, section = "root") {
    const capture = section === "capture" || section === "peerCapture";
    const first = next();
    if (first !== "[" && first !== "{") return scalar();
    requireValid(depth <= 16 || depth === 17 && section === "peerCapture");
    const array = first === "[";
    const close = array ? "]" : "}";
    /** @type {unknown[] | Record<string, unknown>} */
    const result = array ? [] : Object.create(null);
    at++;
    if (next() !== close) {
      for (;;) {
        if (Array.isArray(result)) {
          requireValid(capture ? ++captureEntries <= 262144 : ++entries <= 10000);
          result.push(read(depth + 1, capture ? section : section === "payload" ? "row" : ""));
        } else {
          requireValid(next() === '"');
          const key = scalar();
          requireValid(typeof key === "string" && !Object.hasOwn(result, key) && next() === ":");
          const nextSection = capture ? section : child(section, key);
          const detail = nextSection === "capture" || nextSection === "peerCapture";
          requireValid(detail ? ++captureEntries <= 262144 : ++entries <= 10000);
          at++;
          result[key] = read(depth + 1, nextSection);
        }
        if (next() === close) break;
        requireValid(text[at++] === ",");
      }
    }
    at++;
    return result;
  }
  const doc = read(1);
  requireValid(next() === undefined);
  return doc;
}

/** @param {unknown} object @param {string} required @returns {asserts object} */
export function keys(object, required, optional = "") {
  requireValid(object && Object.getPrototypeOf(object) === null);
  checkFields(object, required, optional);
}

/** @param {object} object @param {string} required */
export function checkFields(object, required, optional = "") {
  requireValid(object && typeof object === "object" && !Array.isArray(object) && !(object instanceof Number));
  const fields = required ? required.split(" ") : [];
  const extra = optional.split(" ");
  requireValid(fields.every((key) => Object.hasOwn(object, key)) &&
    Object.keys(object).every((key) => fields.includes(key) || (key && extra.includes(key))));
}

/** @template T @param {T[]} values @returns {T[]} */
export function list(values) {
  requireValid(Array.isArray(values));
  return values;
}

/** @template T @param {T} value @param {readonly unknown[]} allowed @returns {T} */
export function one(value, allowed) {
  requireValid(allowed.includes(value));
  return value;
}

/** @param {unknown} value @returns {number} */
export function count(value, max = 10000) {
  requireValid(typeof value === "number" && Number.isSafeInteger(value) && value >= 0 && value <= max);
  return value;
}

/** @param {unknown} value */
export function long(value) {
  requireValid(typeof value === "string" && /^(0|[1-9][0-9]{0,18})$/.test(value) && BigInt(value) <= 9223372036854775807n);
  return BigInt(value);
}

/** @param {unknown} value */
export function numeric(value) {
  const n = value instanceof Number ? value.valueOf() : value;
  requireValid(typeof n === "bigint" || typeof n === "number" && Number.isFinite(n));
  return n;
}

// Relational comparison preserves the integer operand across the binary64 boundary.
/** @param {unknown} a @param {unknown} b */
export function sameNumber(a, b) {
  const left = numeric(a), right = numeric(b);
  return left <= right && left >= right;
}

/** @param {unknown} value */
export function real(value) {
  const n = Number(numeric(value));
  requireValid(Number.isFinite(n));
  return n;
}

/** @param {unknown} value */
export function digest(value) {
  requireValid(typeof value === "string" && /^[a-f0-9]{64}$/.test(value));
}

/** @param {number[]} values */
export function ranks(values) {
  let last = -1;
  for (const n of list(values)) {
    requireValid(count(n, 2147483647) > last);
    last = n;
  }
  return values;
}

/** @param {readonly unknown[]} a @param {readonly unknown[]} b */
export function equal(a, b) {
  return a.length === b.length && a.every((n, i) => n === b[i]);
}

/** @param {LocalIdentity} identity */
export function windows(identity) {
  keys(identity, "run revision ranks");
  digest(identity.run);
  digest(identity.revision);
  const rows = list(identity.ranks);
  requireValid(ranks(rows.map((row) => row.rank)).length);
  for (const row of rows) {
    keys(row, "rank launch attempt first_step last_step training_history");
    digest(row.launch);
    digest(row.training_history);
    long(row.attempt);
    requireValid(long(row.first_step) <= long(row.last_step));
  }
  return new Map(rows.map((row) => [row.rank, row]));
}

/** @param {LocalEnvelope} doc */
export function envelope(doc, fields = "omissions") {
  keys(doc, "schema_version source_version source_kind generated_at_utc identity provenance scope coverage payload " + fields);
  requireValid(doc.schema_version === 1 && doc.source_version === 1 && doc.provenance === "user_supplied");
  utc(doc.generated_at_utc);
  const owners = windows(doc.identity);
  requireValid(ranks(doc.scope).length && doc.scope.every((n) => owners.has(n)));
  return owners;
}

/** @param {unknown} date */
export function utc(date) {
  requireValid(typeof date === "string" && /^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$/.test(date) &&
    !date.startsWith("0000") && new Date(date).toISOString() === date.slice(0, -1) + ".000Z");
}

/** @param {Record<string, unknown> | undefined} object @param {string} key */
export function field(object, key) {
  return object?.[key];
}

/** @param {LocalIdentity} a @param {LocalIdentity} b */
export function same(a, b) {
  return a.run === b.run && a.revision === b.revision && a.ranks.length === b.ranks.length &&
    a.ranks.every((row, i) => Object.keys(row).every((key) => field(row, key) === field(b.ranks[i], key)));
}

/** @param {string} value */
export async function reference(value) {
  const digest = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(value));
  return Array.from(new Uint8Array(digest), (byte) => byte.toString(16).padStart(2, "0")).join("");
}

// Round a nonnegative integer ratio once, even when either count exceeds 53 bits.
/** @param {bigint} n @param {bigint} d */
export function quotient(n, d) {
  if (!n) return 0;
  let shift = Math.min(1074, 52 + d.toString(2).length - n.toString(2).length);
  if (shift > 0) n <<= BigInt(shift);
  else d <<= BigInt(-shift);
  if (shift < 1074 && n < d << 52n) {
    n <<= 1n;
    shift++;
  }
  const q = n / d, twice = (n % d) * 2n;
  const up = twice > d || (twice === d && (q & 1n));
  return Number(up ? q + 1n : q) * 2 ** -shift;
}
