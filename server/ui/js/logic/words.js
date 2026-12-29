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
