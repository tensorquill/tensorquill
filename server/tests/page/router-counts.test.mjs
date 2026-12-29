import assert from "node:assert/strict";
import { read } from "../../ui/js/api.js";
import { heatmapCellText } from "../../ui/js/logic.js";

async function column(tokens, shares = '"low":[0,0],"high":[1,1]') {
  const before = globalThis.fetch;
  const body = `{"from_step":0,"to_step":2,"width":2,"experts":2,"columns":[{"steps":2,"tokens":${tokens},${shares}}]}`;
  globalThis.fetch = async () => new Response(body);
  try {
    return await read("./v1/runs/r/ranks/0/router?name=g");
  } finally {
    globalThis.fetch = before;
  }
}

export const tests = {
  async "a router column retains each expert's share across wide and mixed integer counts"() {
    const equal = await column("[9007199254740992,9007199254740992]");
    assert.deepEqual(equal.columns[0].tokens, ["9007199254740992", "9007199254740992"]);
    assert.match(heatmapCellText(equal, 0, 0), /; 50% over the column/);
    const mixed = await column("[4503599627370496,9007199254740992]");
    assert.match(heatmapCellText(mixed, 0, 0), /; 33.3% over the column/);
    assert.match(heatmapCellText(mixed, 0, 1), /; 66.7% over the column/);
    const sparse = await column("[9007199254740993,1]");
    assert.match(heatmapCellText(sparse, 0, 1), /; under 0.1% over the column/);
    // A single token takes the first expert below one thousandth.
    const at = await column("[9007199254740992,8998192055486251008]");
    const below = await column("[9007199254740992,8998192055486251009]");
    assert.match(heatmapCellText(at, 0, 0), /; 0\.1% over the column/);
    assert.match(heatmapCellText(below, 0, 0), /; under 0\.1% over the column/);
    const zero = await column("[0,16]");
    assert.match(heatmapCellText(zero, 0, 0), /; 0% over the column/);
    const idle = await column("[0,0]", '"low":null,"high":null');
    assert.match(heatmapCellText(idle, 0, 1), /no token routed/);
  },

  async "unusable router totals withhold the column share without losing the step extrema"() {
    for (const tokens of ["null", "[5]", "[1,2,3]", "[null,5]", "[-1,2]", "[2.5,3]", "[1e20,3]", '["bad",2]', "[0,0]", "[9223372036854775807,1]"]) {
      const matrix = await column(tokens);
      const text = heatmapCellText(matrix, 0, 1);
      assert.match(text, /lowest 0% and highest 100% of a step's tokens; column share unavailable/, tokens);
      assert.doesNotMatch(text, /% over the column/, tokens);
    }
  },
};
