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
  return PRIVATE_FIELD.test(key) || withheld(key) || /(?:^|[\s=])(?:[A-Za-z]:[\\/]|[./~]*\/[^\s]|\\\\)|:\/\//.test(key);
}
