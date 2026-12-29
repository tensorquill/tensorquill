import { finite } from "./words.js";

/** @import { HeatScale } from "../../../types/chart" */

export const HEATMAP_CLIP = 3;
const HEATMAP_STEPS = 6;

/** @param {number} c */
function toLinear(c) {
  return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
}

/** @param {number} c */
function fromLinear(c) {
  return c <= 0.0031308 ? 12.92 * c : 1.055 * Math.pow(c, 1 / 2.4) - 0.055;
}

/**
 * @param {string} hex
 * @returns {[number, number, number]}
 */
function hexToOklab(hex) {
  const [r, g, b] = [1, 3, 5].map((at) => toLinear(parseInt(hex.slice(at, at + 2), 16) / 255));
  const l = Math.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b);
  const m = Math.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b);
  const s = Math.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b);
  return [0.2104542553 * l + 0.793617785 * m - 0.0040720468 * s, 1.9779984951 * l - 2.428592205 * m + 0.4505937099 * s,
    0.0259040371 * l + 0.7827717662 * m - 0.808675766 * s];
}

/** @param {readonly number[]} channels */
function oklabToHex([L, a, b]) {
  const l = Math.pow(L + 0.3963377774 * a + 0.2158037573 * b, 3);
  const m = Math.pow(L - 0.1055613458 * a - 0.0638541728 * b, 3);
  const s = Math.pow(L - 0.0894841775 * a - 1.291485548 * b, 3);
  const rgb = [4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s, -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
    -0.0041960863 * l - 0.7034186147 * m + 1.707614701 * s];
  return "#" + rgb.map((c) => Math.round(Math.max(0, Math.min(1, fromLinear(c))) * 255).toString(16).padStart(2, "0")).join("");
}

/**
 * @param {number} value
 * @param {HeatScale} scale
 */
export function heatmapColour(value, scale) {
  const v = finite(value) ? Math.max(-1, Math.min(1, value)) : 0;
  const step = Math.round(Math.abs(v) * HEATMAP_STEPS);
  if (step === 0) return scale.even;
  const end = hexToOklab(v < 0 ? scale.fewer : scale.more);
  const middle = hexToOklab(scale.even);
  const t = step / HEATMAP_STEPS;
  return oklabToHex(middle.map((m, at) => m + (end[at] - m) * t));
}
