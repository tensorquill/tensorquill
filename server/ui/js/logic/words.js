/** @param {unknown} step */
export function formatStep(step) {
  if (typeof step !== "number" || !Number.isFinite(step)) return "unknown";
  return new Intl.NumberFormat("en-US", { maximumFractionDigits: 0 }).format(Math.round(step) || 0);
}

/** @param {number | null | undefined} first @param {number | null | undefined} last */
export function stepText(first, last) {
  if (last === undefined || last === null || last === first) return "step " + formatStep(first);
  return "steps " + formatStep(first) + " to " + formatStep(last);
}

/** @param {unknown} value */
export function formatNumber(value) {
  if (typeof value !== "number") return String(value);
  if (Number.isNaN(value)) return "NaN";
  if (!Number.isFinite(value)) return value > 0 ? "inf" : "-inf";
  if (value === 0) return "0";
  if (Number.isInteger(value) && Math.abs(value) < 1e9) return formatStep(value);
  const size = Math.abs(value);
  if (size >= 1000 && size < 1e5) return formatStep(Math.round(value));
  if (size >= 1e5 || size < 1e-3) {
    const [mantissa, exponent] = value.toExponential(2).split("e");
    return trimZeros(mantissa) + "e" + Number(exponent);
  }
  return trimZeros(value.toPrecision(4));
}

/** @param {string} text */
function trimZeros(text) {
  return text.includes(".") ? text.replace(/0+$/, "").replace(/\.$/, "") : text;
}

/** @param {number} count @param {string} one @param {string} many */
export function plural(count, one, many) {
  return formatStep(count) + " " + (count === 1 ? one : many);
}

// Said under what a view draws only the first `cap` of.
/** @param {number} count @param {number} cap @param {string} one @param {string} many */
export function moreText(count, cap, one, many) {
  return count > cap ? "and " + plural(count - cap, one, many) : "";
}

/** @param {unknown} ms @param {number} now */
export function ago(ms, now) {
  if (typeof ms !== "number" || !Number.isFinite(ms)) return "";
  const seconds = Math.max(0, Math.round((now - ms) / 1000));
  if (seconds < 60) return seconds + " s ago";
  const minutes = Math.floor(seconds / 60);
  if (minutes < 60) return minutes + " min ago";
  const hours = Math.floor(minutes / 60);
  if (hours < 48) return hours + " h ago";
  const days = Math.floor(hours / 24);
  return days + " days ago";
}

/** @param {readonly string[]} words */
export function joinWords(words) {
  if (words.length <= 1) return words.join("");
  return words.slice(0, -1).join(", ") + " and " + words[words.length - 1];
}

/** @param {unknown} value */
function finite(value) {
  return typeof value === "number" && Number.isFinite(value);
}

/** @param {readonly (number | undefined)[]} ranks */
function rankList(ranks, omitted = 0) {
  const shown = ranks.slice(0, 5).map((rank) => String(rank));
  const more = ranks.length - shown.length + omitted;
  return (ranks.length + omitted === 1 ? "rank " : "ranks ") + shown.join(", ") + (more ? " and " + plural(more, "more", "more") : "");
}

/** @param {string} text */
function capital(text) {
  const word = String(text).split(/\s/)[0];
  if (word.includes("_") || word.includes(".")) return text;
  return text.charAt(0).toUpperCase() + text.slice(1);
}

// A time in milliseconds as the page says it: its UTC date and time, the zone named.
/** @param {number} ms */
function utcText(ms) {
  const date = new Date(ms);
  if (!Number.isFinite(date.getTime())) return "unknown";
  return date.toISOString().split(".")[0].replace("T", " ") + " UTC";
}

export { capital, finite, rankList, trimZeros, utcText };

// Older stores can include IDs or display labels that today's manifest cleaner withholds.
const TOKEN = /(?:^|[^A-Za-z0-9])(?:gh[pousr]_|github_pat_|(?:hf_|sk-)[A-Za-z0-9_-]{17,}|(?:AKIA|ASIA)[A-Z0-9]{16}|AIza[A-Za-z0-9_-]{35}|xox[baprs]-|glpat-|wandb_[A-Za-z0-9_-]{20,})|-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----|(?:^|[^A-Za-z0-9_-])eyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}/;

/** @param {string} value */
export function withheld(value) {
  return TOKEN.test(value) || /\b(?:basic|bearer)\s+\S+/i.test(value);
}

const PRIVATE_FIELD = /(?:^|[^a-z0-9])(?:ids?|indices|sample(?:s|ids?|index|indices)?|references?|ref|shard|tokens?|prompt|password|secret|credentials?|api[_ -]?key|host(?:name)?|environment|env|paths?|url|stack|trace|dump|config)(?:$|[^a-z0-9])/i;

/** @param {string} key */
export function privateField(key) {
  return PRIVATE_FIELD.test(key) || withheld(key) || privatePath(key);
}

/** @param {string} text */
function privatePath(text) {
  return /(?:^|[\s=('"‘“`\[{,;|:])(?:[A-Za-z]:[\\/]|[./~]*\/[^\s]|\\\\)|:\/\/|[\\/](?:Users|mnt|Volumes)[\\/]|[\\/]\.\.[\\/]/.test(text);
}

// Report names bypass the measurement catalog. Apply its display policy here
// too, including overlapping camel-case starts and safe training token names.
const trainingName = /^(?:(?:pad|eos|bos|unk|sep|cls|mask)_token(?:_i_?ds?)?|token_(?:i_?ds?|type_i_?ds|entropy))$/;
const secret = /(?:^|_)(?:token|secret|password|passwd|pwd|api_?key|access_?key|private_?key|auth|authorization|bearer|cookie|credentials?|dsn|signing_?key|webhook_?url)(?:_|$)/;
const privateWord = /^(?:sample[_-]?[iİı][_-]?d(s)?|p[_-]?[iİı][_-]?d|host[_-]?name|path|url|password|prompt|secret)/iu;

/** @param {unknown} value @returns {value is string} */
export function reportName(value) {
  return typeof value === "string" && value !== "." && value !== ".." &&
    /^[\p{L}\p{N}_.-]{1,160}$/u.test(value) && !privateReportLabel(value);
}

/** @param {string} value */
function safeIdentifier(value) {
  return recordedIdentifier(value) &&
    !/password|private_key|api_key|apikey|secret|prompt|sample_id|hostname|bearer|access_token/.test(value.toLowerCase());
}

/** Check the recorded identifier's segments. Display still requires reportName. @param {string} value */
export function recordedIdentifier(value) {
  if (withheld(value)) return false;
  const words = value.replace(/([A-Z])([A-Z][a-z])/g, "$1_$2").replace(/([a-z0-9])([A-Z])/g, "$1_$2");
  for (const spelling of [value, words]) {
    const normalized = spelling.toLowerCase().replace(/[^a-z0-9]+/g, "_").replace(/^_|_$/g, "");
    if (trainingName.test(normalized)) break;
    if (secret.test(normalized)) return false;
  }
  /** @param {number} i */
  const boundary = (i) => !i || i === value.length || /[_.-]/.test(value[i - 1] + value[i]) ||
    /[A-Z]/.test(value[i]) && (/[a-z0-9]/.test(value[i - 1]) ||
      /[A-Z]/.test(value[i - 1]) && /[a-z]/.test(value[i + 1] ?? ""));
  for (let i = 0; i < value.length; i++) {
    if (!boundary(i)) continue;
    const hit = privateWord.exec(value.slice(i));
    if (hit && (boundary(i + hit[0].length) || hit[1] && boundary(i + hit[0].length - 1))) return false;
  }
  return true;
}

// A capture name identifies a module or domain, never a field whose contents will be displayed.
/** @param {string} value */
export function captureName(value) {
  return !privatePath(value) && safeIdentifier(value) && value.split("/").every(safeIdentifier);
}

// Report text may contain punctuation that is not part of a series selector.
/** @param {string} value */
export function privateReportLabel(value) {
  return !safeIdentifier(value) || privateField(value) && !trainingName.test(value);
}

/** @param {unknown} report */
export function protectedNames(report) {
  /** @type {Set<string>} */
  const hidden = new Set();
  /** @param {string} name */
  function consider(name) {
    if (name && privateReportLabel(name)) hidden.add(name);
  }
  /** @param {unknown} row @param {number} depth */
  function collect(row, depth) {
    if (!row || typeof row !== "object" || depth > 6) return;
    if (Array.isArray(row)) {
      for (const item of row) collect(item, depth + 1);
      return;
    }
    for (const [key, value] of Object.entries(row)) {
      if (typeof value === "string" && ["module", "router", "parameter", "block", "name"].includes(key)) consider(value);
      if (!["modules", "routers", "experts", "parameters", "blocks", "layers", "gradients", "tensors", "classed_at", "evidence",
        "numbers", "weight_dtypes", "not_held", "dtype_not_read", "onsets", "training_loss", "findings", "changes"].includes(key)) continue;
      if (Array.isArray(value)) {
        for (const item of value) {
          if (typeof item === "string") consider(item);
          else collect(item, depth + 1);
        }
      } else if (value && typeof value === "object") {
        if (key === "training_loss") collect(value, depth + 1);
        else Object.keys(value).forEach(consider);
      }
    }
  }
  collect(report, 0);
  return [...hidden];
}

/** @param {string} text @param {string[]} [hidden] */
export function hasPrivateName(text, hidden = []) {
  if (privatePath(text) || hidden.some(name => text.includes(name))) return true;
  for (const [word] of text.matchAll(/[\p{L}\p{N}\p{M}_-]+(?:\.[\p{L}\p{N}\p{M}_-]+)*/gu)) {
    const part = word.replace(/^packed_first_token_supervised(?:\.|$)/, "");
    if (!part || /^(?:tokens?|paths?|auth|cookie|credentials?|token_mean|experts_per_token)$/i.test(part)) continue;
    const qualifier = part.lastIndexOf(".");
    if (/\p{M}/u.test(part) || !safeIdentifier(part) || qualifier > 0 && privateReportLabel(part.slice(0, qualifier))) return true;
  }
  return false;
}
