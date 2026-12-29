// What the chart hands uPlot: every point the server gave, in its order; a value that is not a finite number as a null where
// it stands; and no null for a distance, so a series the server thinned (each bucket's lowest and highest point, unevenly
// spaced by design) is drawn whole.

import { readFileSync } from "node:fs";
import { element, installFakeDom } from "./fake-dom.mjs";
import * as L from "../../ui/js/logic.js";

installFakeDom();
const { drawChart } = await import("../../ui/js/chart.js");

// What the real program answered for the incident chart's series of a run with 6,000 stored steps on rank 0 (every step
// stored), asked for 1,120 points: GET /v1/runs/{id}/ranks/0/series with the query given, from the suite's harness.
const THINNED = JSON.parse(readFileSync(new URL("./series-thinned.json", import.meta.url), "utf8"));

function equal(actual, expected, what) {
  if (JSON.stringify(actual) !== JSON.stringify(expected)) {
    throw new Error((what ? what + ": " : "") + "got " + JSON.stringify(actual).slice(0, 300) + ", wanted " + JSON.stringify(expected).slice(0, 300));
  }
}

// The data uPlot is given, with a stand-in for uPlot that keeps it.
function drawn(points) {
  const kept = [];
  const before = window.uPlot;
  window.uPlot = function (opts, data) { kept.push(data); this.destroy = () => {}; this.setSelect = () => {}; };
  try {
    drawChart(element("div"), { points, range: { first: points[0][0], last: points[points.length - 1][0] }, span: null, cls: "anomaly", rule: null, step: null, onZoom: () => {}, extent: null });
  } finally {
    window.uPlot = before;
  }
  return kept[0];
}

export const tests = {
  "resizing and repainting uPlot resolve the current axis and series with the same samples"() {
    const before = window.uPlot;
    const computed = globalThis.getComputedStyle;
    let palette = "dark";
    let gutter = 64;
    try {
      globalThis.getComputedStyle = () => ({ getPropertyValue: (name) => name === "--gutter" ? gutter + "px" : palette });
      window.uPlot = function (opts) {
        const ticks = opts.axes[0].splits;
        const wide = ticks({ width: 1200 });
        const narrow = ticks({ width: 440 });
        equal(wide.length > narrow.length, true);
        equal(opts.axes[1].size(), 64);
        gutter = 56;
        equal(opts.axes[1].size(), 56);
        const stroke = opts.series[1].stroke;
        equal(stroke(), "dark");
        palette = "light";
        equal(stroke(), "light");
        equal(opts.axes[0].stroke(), "light");
      };
      drawChart(element("div"), { points: [[0, 1], [100, 3]], range: { first: 0, last: 100 } });
    } finally {
      window.uPlot = before;
      globalThis.getComputedStyle = computed;
    }
  },
  "an unevenly spaced series, as a thinned answer is, gives the chart every point and no null"() {
    // 720 points whose steps stand 1, 2, ... 30, 1, 2, ... apart.
    const points = [];
    for (let at = 0, step = 0; at < 720; at += 1, step += 1 + (at % 30)) points.push([step, 1 + (at % 7) / 10]);
    const [xs, ys] = L.chartData(points);
    equal([xs.length, ys.length, ys.filter((value) => value === null).length], [720, 720, 0], "points and nulls");
    equal(xs, points.map((point) => point[0] + 0.5), "steps");
    equal(ys, points.map((point) => point[1]), "values");
  },

  "steps 0, 1, 2, 6 and 7 give the chart five points and no null"() {
    const points = [[0, 1], [1, 2], [2, 3], [6, 4], [7, 5]];
    equal(L.chartData(points), [[0.5, 1.5, 2.5, 6.5, 7.5], [1, 2, 3, 4, 5]]);
    equal(drawn(points), [[0.5, 1.5, 2.5, 6.5, 7.5], [1, 2, 3, 4, 5]], "what the chart hands uPlot");
  },

  "a value that is not a finite number is a null at its own place"() {
    equal(L.chartData([[0, 1], [1, "nan"], [2, 3], [3, null], [4, "inf"], [5, 6]]), [[0.5, 1.5, 2.5, 3.5, 4.5, 5.5], [1, null, 3, null, null, 6]]);
  },

  "a series the real program thinned is handed to the chart point for point"() {
    const { answer } = THINNED;
    const points = answer.points;
    equal([answer.downsampled, answer.of >= 5000, points.length >= 700], [true, true, true], "the answer is a thinned one");
    const [xs, ys] = drawn(points);
    equal(xs, points.map((point) => point[0] + 0.5), "steps");
    equal(ys, points.map((point) => point[1]), "values");
  },

  "past 60 points a finite value with a non-finite one on each side is marked, as it has no stroke, and no other point is"() {
    // 100 steps; NaN at steps 40 and 42 leaves step 41 alone, and step 0's neighbour and step 99's are NaN too.
    const points = Array.from({ length: 100 }, (_, step) => [step, [1, 40, 42, 98].includes(step) ? "nan" : 1 + step / 100]);
    const [, ys] = L.chartData(points);
    equal(L.markedPoints(ys), [0, 41, 99], "lone points of a long series");
    const short = points.slice(30, 50);
    equal(L.markedPoints(L.chartData(short)[1]), short.flatMap((point, at) => (point[1] === "nan" ? [] : [at])), "every finite point under 60");
    equal(L.markedPoints(Array.from({ length: 60 }, (_, at) => (at === 30 ? null : 1))), [], "60 points: no lone value, none marked");
    // The chart hands uPlot those positions to mark.
    let opts = null;
    const before = window.uPlot;
    window.uPlot = function (given) { opts = given; this.destroy = () => {}; this.setSelect = () => {}; };
    try {
      drawChart(element("div"), { points, range: { first: 0, last: 99 }, span: null, cls: "anomaly", rule: null, step: null, onZoom: () => {}, extent: null });
    } finally {
      window.uPlot = before;
    }
    equal(opts.series[1].points.filter(), [0, 41, 99], "the marks uPlot draws");
  },
};
