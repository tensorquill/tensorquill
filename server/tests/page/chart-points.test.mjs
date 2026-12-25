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
};
