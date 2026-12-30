import assert from "node:assert/strict";
import { installFakeDom } from "./fake-dom.mjs";
import { checkpoint, digest, experiment, inspect, metric, prefix, report, score } from "./local-import.test.mjs";

async function render(...records) {
  installFakeDom();
  const { evaluationPanel } = await import("../../ui/js/views/local.js");
  return evaluationPanel(await inspect(experiment(...records)));
}

export const tests = {
  async "checkpoint rows separate two saves at one step and show the crossing's supplied progress"() {
    const panel = await render(
      ["score", score(2, 3, { baseline: { ...metric, value: 2.95 },
        interval: { lower: 2, upper: 4, level: .95, unit: "item", method: digest("boot") } })],
      ["save", checkpoint(1)], ["score", score(1, 1)], ["save", { ...checkpoint(2),
        progress: { ...prefix, elapsed_ns: "2500000000", unique_valid_tokens: "0" } }]);
    assert.match(panel.textContent, /Mean 2.*Median 2.*Range 1–3/);
    assert.match(panel.textContent, /Best.*step 7.*save 2/);
    assert.match(panel.textContent, /2\.5 s.*0 tokens/);
    const rows = panel.querySelector("tbody").children;
    assert.equal(rows.length, 2);
    assert.match(rows[0].textContent, /save 1/);
    assert.match(rows[1].textContent, /save 2.*\+0\.05.*favorable/);
    assert.match(panel.textContent, /2–4.*0\.95.*item/);
    assert.match(panel.textContent, /Method ID/);
    assert.doesNotMatch(panel.textContent, /[a-f0-9]{64}/);
  },
};

tests["split mismatch and unknown direction remain distinct from training variation"] = async () => {
  const left = digest("A"), right = digest("B");
  const pair = (variant, seed, value) => ({ variant, seed: digest(seed), score: { ...metric, value } });
  const runs = [pair(left, "1", 5), pair(right, "1", 4), pair(left, "2", 7), pair(right, "2", 4)];
  const seeds = { left, right, metric, independent: true, runs };
  const panel = await render(["save", checkpoint(1)],
    ["score", score(1, .85, { baseline: { ...metric, split: digest("other"), value: .8 } })],
    ["score", score(1, .85, { score: { ...metric, value: .85, direction: null } })],
    ["seeds", seeds], ["seeds", { ...seeds, runs: [...runs, runs[0]] }]);
  assert.match(panel.textContent, /incompatible baseline/);
  assert.doesNotMatch(panel.textContent, /\+0\.05/);
  const select = panel.querySelector("select");
  assert.equal(select.children.length, 4);
  select.selectedIndex = 1;
  select.listeners.change[0]();
  assert.match(panel.textContent, /Direction unknown.*Best unavailable/);
  select.selectedIndex = 2;
  select.listeners.change[0]();
  assert.match(panel.textContent, /2 pairs.*Mean difference \+2.*Sample SD 1\.4142/);
  select.selectedIndex = 3;
  select.listeners.change[0]();
  assert.match(panel.textContent, /1 pair.*Sample SD unavailable/);
};

tests["aligned local series keep missing points and missing peer checks distinct from equality"] = async () => {
  const peer = report("peer");
  peer.identity.run = digest("another");
  peer.identity.ranks[0].last_step = "80";
  const comparison = { primary: experiment().identity, reference: peer.identity, peer,
    same: 3, differs: [{ kind: "non_finite", a: "checked", b: "unavailable" }], not_said_by: [],
    config_changes: [digest("batch")], state: "diverged", common: 40, first: "42", series: digest("loss"),
    unit: digest("unit"), points: [{ step: "39", a: 0, b: null }, { step: "41", a: 3, b: 3 }, { step: "42", a: 4, b: 2 }] };
  const panel = await render(["comparison", comparison, "80"], ["comparison", { ...comparison,
    peer: null, state: "no_records", same: 0, differs: [], not_said_by: ["B"], config_changes: [], first: null,
    common: 0, points: [] }, "80"]);
  assert.match(panel.textContent, /First divergence.*42.*3 matching/);
  assert.match(panel.textContent, /non_finite.*checked.*unavailable/);
  assert.match(panel.textContent, /Changed setting ID/);
  assert.doesNotMatch(panel.textContent, /[a-f0-9]{64}/);
  const rows = panel.querySelector("tbody").children;
  assert.deepEqual(Array.from(rows[0].children, td => td.textContent), ["39", "0", "—", "—"]);
  assert.deepEqual(Array.from(rows[2].children, td => td.textContent), ["42", "4", "2", "+2"]);
  const select = panel.querySelector("select");
  select.selectedIndex = 1;
  select.listeners.change[0]();
  assert.match(panel.textContent, /No records.*Checks missing from B.*Alignment unknown/);
  assert.doesNotMatch(panel.textContent, /0 matching|First divergence.*42/);
};

tests["comparison inspection starts at the divergence and moves across exact sparse steps without filling a gap"] = async () => {
  const peer = report("peer");
  peer.identity.run = digest("other");
  peer.identity.ranks[0].last_step = "80";
  const panel = await render(["comparison", { primary: experiment().identity, reference: peer.identity, peer,
    same: 3, differs: [], not_said_by: [], config_changes: [], state: "diverged", common: 40,
    first: "42", series: digest("loss"), unit: digest("unit"),
    points: [{ step: "38", a: 0, b: null }, { step: "42", a: 4, b: 2 }, { step: "43", a: 5, b: 6 }] }, "80"]);
  const graph = panel.querySelector(".aligned-plot");
  assert.match(graph.textContent, /Step 42.*A 4.*B 2.*\+2/);
  graph.listeners.keydown[0]({ key: "ArrowLeft", preventDefault() {} });
  assert.match(graph.textContent, /Step 38.*A 0.*B —.*A − B —/);
  assert.equal(panel.querySelector("tbody tr").getAttribute("aria-current"), "true");
  graph.listeners.keydown[0]({ key: "Enter", preventDefault() {} });
  const svg = graph.querySelector("svg");
  const original = svg.getAttribute("viewBox");
  const buttons = panel.querySelectorAll(".aligned-actions button");
  buttons[0].listeners.click[0]();
  assert.notEqual(svg.getAttribute("viewBox"), original);
  assert.match(graph.textContent, /Step 38.*A 0/);
  buttons[2].listeners.click[0]();
  assert.equal(svg.getAttribute("viewBox"), original);
};

tests["Enter over an unsupplied comparison step cannot pin the previous preview"] = async () => {
  const peer = report("peer");
  peer.identity.run = digest("peer");
  peer.identity.ranks[0].last_step = "80";
  const panel = await render(["comparison", { primary: experiment().identity, reference: peer.identity, peer,
    same: 0, differs: [], not_said_by: [], config_changes: [], state: "no_answer", common: 2,
    first: null, series: digest("loss"), unit: digest("unit"),
    points: [{ step: "38", a: 0, b: 1 }, { step: "42", a: 4, b: 2 }] }, "80"]);
  const graph = panel.querySelector(".aligned-plot");
  const svg = graph.querySelector("svg");
  svg.getBoundingClientRect = () => ({ left: 0, width: 100 });
  svg.listeners.pointermove[0]({ clientX: 100 });
  assert.match(graph.textContent, /Step 42/);
  svg.listeners.pointermove[0]({ clientX: 50 });
  assert.match(graph.textContent, /Step 40.*No supplied sample/);
  graph.listeners.keydown[0]({ key: "Enter", preventDefault() {} });
  svg.listeners.pointerleave[0]();
  assert.match(graph.querySelector("[role]").textContent, /Step 38/);
};

tests["window statistics stay concise without rounding away a small difference or altering supplied values"] = async () => {
  const panel = await render(...[1e-12, 1, 3].flatMap((value, n) => [
    ["save", checkpoint(n)], ["score", score(n, value, { baseline: { ...metric, value: 0 } })],
  ]));
  assert.match(panel.textContent, /Mean 1\.3333333Median 1/);
  assert.match(panel.querySelector("tbody").textContent, /1e-12.*\+1e-12/);
};

tests["zoomed alignment keeps the chosen row below its header and inside the scroll region"] = async () => {
  installFakeDom();
  const { table } = await import("../../ui/js/views/local.js");
  const controls = { scope: "aligned" };
  const view = table({ title: "Aligned", columns: ["Step"], rows: [[7], [42]] }, true, controls);
  const scroll = view.querySelector(".local-scroll");
  Object.assign(scroll, { clientHeight: 100, offsetHeight: 100, scrollTop: 0,
    getBoundingClientRect: () => ({ top: 0, height: 150, bottom: 150 }) });
  view.querySelector("th").getBoundingClientRect = () => ({ bottom: 30 });
  const [first, last] = view.querySelectorAll("tbody tr");
  last.getBoundingClientRect = () => ({ top: 240, bottom: 270 });
  controls.reveal(1);
  assert.equal(scroll.scrollTop, 80);
  first.getBoundingClientRect = () => ({ top: -90, bottom: -60 });
  controls.reveal(0);
  assert.equal(scroll.scrollTop, 0);
};

tests["a comparison pin survives sparse previews and result switches until explicitly released"] = async () => {
  const peer = report("peer");
  peer.identity.run = digest("peer");
  peer.identity.ranks[0].last_step = "80";
  const a = { primary: experiment().identity, reference: peer.identity, peer, same: 0, differs: [],
    not_said_by: [], config_changes: [], state: "no_answer", common: 3, first: null, series: digest("loss"), unit: digest("unit"),
    points: [{ step: "38", a: 1, b: 2 }, { step: "42", a: 4, b: 2 }, { step: "43", a: 0, b: 0 }] };
  const panel = await render(["comparison", a, "80"], ["comparison", { ...a, series: digest("other") }, "80"]);
  const select = panel.querySelector("select");
  const graph = () => panel.querySelector(".aligned-plot");
  const svg = () => graph().querySelector("svg");
  const press = key => graph().listeners.keydown[0]({ key, preventDefault() {}, stopPropagation() {} });
  const choose = i => { select.selectedIndex = i; select.listeners.change[0](); };
  press("ArrowRight");
  assert.match(graph().textContent, /Preview.*Step 42/);
  press("Enter");
  assert.match(graph().textContent, /Pinned.*Step 42/);
  svg().getBoundingClientRect = () => ({ left: 0, width: 100 });
  svg().listeners.pointermove[0]({ clientX: 40 });
  press("Enter");
  assert.match(graph().textContent, /Step 40.*No supplied sample/);
  assert.match(graph().textContent, /Pinned.*42/);
  press("Escape");
  assert.match(graph().textContent, /Pinned.*Step 42/);
  panel.querySelector(".aligned-actions button").listeners.click[0]();
  const zoom = svg().getAttribute("viewBox");
  panel.querySelectorAll("details")[1].open = true;
  choose(1);
  assert.doesNotMatch(graph().textContent, /Pinned/);
  assert.notEqual(svg().getAttribute("viewBox"), zoom);
  choose(0);
  assert.ok(panel.querySelectorAll("details")[1].hasAttribute("open"));
  assert.equal(svg().getAttribute("viewBox"), zoom);
  assert.match(graph().textContent, /Pinned.*Step 42/);
  press("ArrowRight");
  assert.match(graph().textContent, /Preview.*Step 43/);
  press("Escape");
  assert.match(graph().textContent, /Pinned.*Step 42/);
  press("Escape");
  assert.doesNotMatch(graph().textContent, /Pinned|Preview/);
  assert.equal(svg().getAttribute("viewBox"), zoom);
  assert.match(graph().textContent, /outside zoom/);
  choose(1);
  choose(0);
  assert.equal(svg().getAttribute("viewBox"), zoom);
};

tests["comparison scope shows both selected ranks and gaps in the original population alongside the reported verdict"] = async () => {
  installFakeDom();
  const { comparedRanks } = await import("./evaluations.test.mjs");
  const { evaluationPanel } = await import("../../ui/js/views/local.js");
  for (const [a, b] of [[0, 1], [1, 0]]) {
    const panel = evaluationPanel(await inspect(comparedRanks(a, b)));
    const facts = panel.querySelector(".local-facts").textContent;
    assert.ok(facts.includes("Series owner rank " + a));
    assert.ok(facts.includes("A · selected rank " + a));
    assert.ok(facts.includes("B · selected rank " + b));
  }
  const whole = evaluationPanel(await inspect(comparedRanks(null, null, true)));
  const facts = whole.querySelector(".local-facts").textContent;
  assert.match(facts, /No divergence detected/);
  assert.match(facts, /A · all ranks 0, 1 · outside display 1/);
  assert.match(facts, /B · all ranks 0, 1 · missing 1 · unjudged 1/);
  assert.match(whole.textContent, /nothing stored/);
};

tests["seed source rows preserve units and distinguish repeats, mismatches and missing peers"] = async () => {
  const left = digest("left"), right = digest("right");
  const run = (seed, variant, fields) => ({ seed: digest(seed), variant, score: { ...metric, value: 4, ...fields } });
  const runs = [run("u", left, { value: .85, unit: "fraction" }), run("u", right),
    run("r", left), run("r", left), run("m", right), run("p", right), run("p", left),
    run("x", left, { evaluator: digest("other"), revision: null, population: null }), run("x", right)];
  const panel = await render(["seeds", { left, right, metric, independent: true, runs }]);
  const rows = panel.querySelectorAll("tbody")[1].children;
  assert.match(rows[0].textContent, /A0\.85fraction.*Incompatible unit/);
  assert.match(rows[1].textContent, /B4points.*Counterpart excluded/);
  assert.match(rows[2].textContent, /Repeated variant/);
  assert.match(rows[4].textContent, /Missing counterpart/);
  assert.match(rows[5].textContent, /Matched/);
  assert.match(rows[7].textContent, /Incompatible evaluator, revision, population/);
};

tests["the first comparison can reveal a distant divergence under its sticky header when mounted"] = async () => {
  installFakeDom();
  const { table } = await import("../../ui/js/views/local.js");
  const controls = { scope: "aligned" };
  const view = table({ title: "Aligned", columns: ["Step"], rows: Array.from({ length: 65 }, (_, i) => [i + 7]) }, true, controls);
  const scroll = view.querySelector(".local-scroll");
  controls.reveal(35, true);
  Object.assign(scroll, { clientHeight: 300, offsetHeight: 300, scrollTop: 0,
    getBoundingClientRect: () => ({ top: 600, height: 450, bottom: 1050 }) });
  view.querySelector("th").getBoundingClientRect = () => ({ bottom: 660 });
  view.querySelectorAll("tbody tr")[35].getBoundingClientRect = () => ({ top: 2760, bottom: 2820 });
  controls.reveal(35, true);
  assert.equal(scroll.scrollTop, 1400);
};
