import assert from "node:assert/strict";
import { expertReader } from "../../ui/js/expert-data.js";

const generation = "a".repeat(32);
const counts = { reader: "record", id: "b".repeat(64), rank: 0, attempt: "5", attachment: "training", family: "router",
  kind: "vector", name: "counts", entity: "gate", status: "available", complete: true, shape: [129], axes: ["expert"],
  source: "record", first: { step: "0" }, last: { step: "256" }, count: 257 };
const catalog = { generation, items: [counts], scan_complete: true, scan_in_progress: false, missing_ranges: [], next_page_token: null };
const tile = { generation, id: counts.id, descriptor: counts, mode: "tile", rank: 0, resolution: "exact", history: "resolved",
  status: "available", complete: true, expert_from: 0, expert_to: 128, total_experts: 129, missing_ranges: [], next_page_token: "next" };
const sample = (step, value) => ({ status: "available", step, attempt: "5", value });
const params = (path) => new URL(path, "http://localhost").searchParams;

export const tests = {
  async "an expert catalog resumes sparse routing results but rejects a generation change between searches"() {
    let generationChange = false;
    const reader = expertReader("run", async (path) => {
      const q = params(path);
      if (q.get("q") === "router") return { ...catalog, items: [] };
      if (!q.has("page_token")) return { ...catalog, items: [], next_page_token: "second" };
      return { ...catalog, generation: generationChange ? "f".repeat(32) : generation };
    });
    const result = await reader.catalog();
    assert.deepEqual(result.items, [counts]);
    assert.equal(result.complete, true);
    const { assignmentLabel } = await import("../../ui/js/logic/route-view.js");
    const source = { ...counts, id: "c".repeat(64), name: "moe_source", kind: "summary",
      routing_form: "counts", routing_point: "dispatched" };
    const data = await expertReader("run", async () => ({ ...catalog, items: [counts, source] })).catalog();
    const segment = { router: "gate", rank: 0, attempt: "5", stage: null };
    assert.equal(assignmentLabel(segment, data.items), "Dispatched · Counts");
    assert.equal(assignmentLabel(segment, [{ ...source, routing_point: "unknown" }]), "Assignment point unknown · Counts");
    const requested = { ...source, routing_point: "requested", routing_form: "scores" };
    assert.equal(assignmentLabel(segment, [requested]), "Requested · Scores");
    assert.equal(assignmentLabel(segment, [{ ...requested, routing_point: undefined }]), "Assignment point unknown · Scores");
    for (const values of [[], [{ ...source, attempt: "4" }], [{ ...source, rank: 1 }], [source, requested],
      [{ ...source, routing_form: "scores" }], [{ ...source, routing_point: "secret" }]]) {
      assert.equal(assignmentLabel(segment, values), "Assignment point unknown");
    }
    generationChange = true;
    await assert.rejects(reader.catalog(), { status: 409 });
  },
  async "a later expert window wins over an uncancellable last tile and preserves the 129th expert"() {
    const blocked = Promise.withResolvers(), reply = Promise.withResolvers();
    const reader = expertReader("run", async (path) => {
      const q = params(path);
      if (!q.has("mode")) return catalog;
      const step = q.get("from_step");
      if (!q.get("page_token")) return { ...tile, items: [sample(step, Array(128).fill(0))] };
      if (step === "0") {
        blocked.resolve();
        await reply.promise;
      }
      return { ...tile, expert_from: 128, expert_to: 129, next_page_token: null, items: [sample(step, [4])] };
    });
    const group = { generation, items: [counts] };
    const load = (first) => reader.window(group, { first, last: first }, () => "tile");
    const early = load(0);
    await blocked.promise;
    const current = await load(256);
    reply.resolve();
    assert.equal(await early, undefined);
    assert.equal(current.pages.length, 2);
    assert.deepEqual(current.pages[1].items[0], sample("256", [4]));
    assert.equal(current.complete, true);
  },
};

tests["a shared step in a gap stays empty, the expert row and pinned call survive projection"] = async () => {
  const { routingPoint, routingCursor, routingCell } = await import("../../ui/js/logic/route-view.js");
  const segment = { key: "two", rank: 0, attempt: "5", columns: ["0", "2"].map((step) => ({
    step, call: "0", sample: sample("8", []), item: counts, cells: [{ expert: 1 }, { expert: 2 }],
  })) };
  const plot = { segment, generation, run: "run", range: { first: 0, last: 2 } };
  const cell = routingCell({ first: 0, last: 2 }, 128, 2, .7, .85);
  assert.deepEqual(cell, { step: "2", expert: 130 });
  const pin = routingPoint(plot, "2", 2);
  assert.equal(pin.sample.step, "2");
  assert.equal(routingCursor(plot, { pin }).column.step, "2");
  assert.equal(routingCursor(plot, { pin }).expert, 2);
  const gap = routingCursor(plot, { preview: { ...pin, sample: { step: "1", attempt: "5" } } });
  assert.equal(gap.step, "1");
  assert.equal(gap.column, undefined);
  for (const extra of [{ rank: 1 }, { stale: true }, { generation: "c".repeat(32) }, { sample: { attempt: "6", step: "2" } }]) {
    assert.equal(routingCursor(plot, { pin: { ...pin, ...extra } }).column, undefined);
  }
};

async function mount(request) {
  const { installFakeDom } = await import("./fake-dom.mjs");
  const { modelPanels } = await import("../../ui/js/views/run.js");
  const { inspection } = await import("../../ui/js/selection.js");
  installFakeDom();
  const teardown = [];
  const ctx = { place: {}, current: () => true, onTeardown: (stop) => teardown.push(stop) };
  ctx.inspect = inspection({}, ctx);
  const model = modelPanels("run", ctx, request);
  const data = { ranks: [{ rank: 0 }], summary: { world_size: 1 }, reports: [], incidents: [] };
  await model.begin();
  await model.refresh(data);
  return { model, data, inspect: ctx.inspect, close: () => teardown.forEach((stop) => stop()) };
}

const tiny = { ...counts, shape: [3], count: 2, last: { step: "2" }, top_k: 1 };
const fixture = (q) => q.has("mode") ? { ...tile, descriptor: tiny, expert_to: 3, total_experts: 3, next_page_token: null,
  items: [sample("0", [0, 2, 4]), sample("2", [0, 0, 0])] } : { ...catalog, items: q.get("q") === "router" ? [tiny] : [] };

tests["the mounted expert table follows a shared pin without inventing traffic on an empty step"] = async () => {
  const { model, inspect, close } = await mount(async (path) => fixture(params(path)));
  try {
    const panel = model.experts.element;
    const show = (step) => inspect.choose("pin", { run: "run", rank: 0, generation, sample: { step, attempt: "5" } });
    const rows = () => Array.from(panel.querySelectorAll(".expert-table tbody tr"), row => row.children[1].textContent);
    const metrics = () => Array.from(panel.querySelectorAll(".expert-measures tbody tr"), row => row.children[1].textContent);
    show("0");
    assert.deepEqual(rows(), ["0", "2", "4"]);
    assert.deepEqual(metrics().slice(0, 4), ["6", "—", "2", "1"]);
    show("1");
    assert.deepEqual(rows(), []);
    show("2");
    assert.deepEqual(rows(), ["0", "0", "0"]);
    assert.deepEqual(metrics().slice(0, 4), ["0", "—", "—", "—"]);
    show("0");
    panel.querySelector(".expert-table button").listeners.click[0]();
    assert.equal(inspect.current().pin.entity, "1");
    assert.equal(inspect.current().pin.sample.step, "0");
  } finally {
    close();
  }
};

const byId = (panel, id) => Array.from(panel.querySelectorAll("[id]")).find(node => node.getAttribute("id") === "expert-" + id);
const key = (node, name) => node.listeners.keydown[0]({ key: name, preventDefault() {} });

tests["expert navigation follows steps across gaps and keyboard inspection keeps the same table row in focus"] = async () => {
  const { model, inspect, close } = await mount(async path => fixture(params(path)));
  try {
    const panel = model.experts.element;
    const plot = byId(panel, "map");
    key(plot, "ArrowRight");
    key(plot, "ArrowDown");
    key(plot, "Enter");
    assert.equal(inspect.current().pin.sample.step, "2");
    assert.equal(inspect.current().pin.entity, "2");
    const pick = byId(panel, "row-1");
    pick.focus();
    pick.listeners.click[0]();
    assert.equal(document.activeElement, byId(panel, "row-1"));
    assert.equal(inspect.current().pin.entity, "1");
    panel.querySelector(".expert-panel").listeners.keydown[0]({ key: "Escape", preventDefault() {} });
    assert.equal(inspect.current().pin, null);
    inspect.choose("preview", { rank: 0, generation, run: "run", sample: { step: "1", attempt: "5" } });
    key(plot, "ArrowLeft");
    assert.equal(inspect.current().preview.sample.step, "0");
  } finally {
    close();
  }
};

tests["expert pages retain a selected step and navigation failure retires the last table until a successful retry"] = async () => {
  let fail = false;
  const request = async (path) => {
    const q = params(path);
    if (!q.has("mode")) return { ...catalog, items: q.get("q") === "router" ? [counts] : [] };
    if (fail) throw new Error("interrupted");
    const step = q.get("from_step");
    const last = q.has("page_token");
    return { ...tile, expert_from: last ? 128 : 0, expert_to: last ? 129 : 128, complete: last,
      next_page_token: last ? null : "next", items: [sample(step, last ? [4] : Array(128).fill(0))] };
  };
  const { model, inspect, close } = await mount(request);
  try {
    const panel = model.experts.element;
    const click = (id) => byId(panel, id).listeners.click[0]();
    const live = () => panel.querySelector("fieldset").disabled === false;
    await click("next");
    await click("row-129");
    assert.equal(inspect.current().pin.entity, "129");
    assert.equal(inspect.current().pin.sample.step, "0");
    fail = true;
    await click("later");
    assert.equal(live(), false);
    assert.equal(inspect.current().pin.stale, true);
    fail = false;
    await click("refresh");
    assert.equal(live(), true);
    assert.equal(panel.querySelector(".expert-table tbody").childElementCount, 0);
    inspect.choose("escape");
    await click("row-129");
    assert.equal(inspect.current().pin.sample.step, "256");
    assert.equal(inspect.current().pin.entity, "129");
  } finally {
    close();
  }
};

tests["a poll interrupting page navigation cannot publish the earlier range under later controls"] = async () => {
  const at = Promise.withResolvers(), wait = Promise.withResolvers();
  const descriptor = { ...tiny, last: { step: "256" } };
  let delayed = true;
  const { model, close } = await mount(async (path) => {
    const q = params(path);
    if (!q.has("mode")) return { ...catalog, items: q.get("q") === "router" ? [descriptor] : [] };
    const step = q.get("from_step");
    if (step === "256" && delayed) {
      delayed = false;
      at.resolve();
      await wait.promise;
    }
    return { ...fixture(q), descriptor, items: [sample(step, [Number(step), 2, 4])] };
  });
  try {
    const panel = model.experts.element;
    const pending = byId(panel, "later").listeners.click[0]();
    await at.promise;
    await model.begin();
    await model.refresh({ ranks: [{ rank: 0 }], summary: { world_size: 1 }, reports: [], incidents: [] });
    wait.resolve();
    await pending;
    assert.equal(panel.querySelector("fieldset").disabled, false);
    assert.equal(panel.querySelector(".expert-table tbody tr")?.children[1].textContent, "256");
  } finally {
    close();
  }
};

tests["window support stays separate from the selected assignments and the same expert remains pinned"] = async () => {
  const { model, inspect, close } = await mount(async (path) => {
    const q = params(path);
    const response = fixture(q);
    return q.has("mode") ? { ...response, items: [sample("0", [0, 2, 4]), sample("1", [2, 2, 0])] } : response;
  });
  try {
    const panel = model.experts.element;
    byId(panel, "row-2").listeners.click[0]();
    const selected = () => panel.querySelector(".expert-table [aria-current]").children[1].textContent;
    assert.equal(selected(), "2");
    byId(panel, "window").listeners.click[0]();
    assert.equal(selected(), "4");
    assert.equal(inspect.current().pin.sample.step, "0");
    byId(panel, "window").listeners.click[0]();
    assert.equal(selected(), "2");
  } finally {
    close();
  }
};

tests["late starvation reports follow the bracketed router and retire when another panel observes a new generation"] = async () => {
  let current = generation;
  const { model, close, data } = await mount(async path => ({ ...fixture(params(path)), generation: current }));
  try {
    const panel = model.experts.element;
    const notice = () => panel.querySelectorAll(".expert-events li").length;
    const incident = { kind: "starved_experts", rank: 0, attempt: 5, step: 0,
      experts: [{ router: "gate", expert: 1, step: 0, window_share: 0 }] };
    const withEvent = { ...data, incidents: [incident] };
    assert.equal(notice(), 0);
    await model.reports(withEvent);
    assert.equal(notice(), 1);
    await model.reports(data);
    assert.equal(notice(), 0);
    current = "d".repeat(32);
    await model.probes.element.querySelector("button").listeners.click[0]();
    assert.equal(panel.querySelector("fieldset").disabled, true);
    await model.reports(withEvent);
    assert.equal(notice(), 0);
    await model.begin();
    await model.refresh(withEvent);
    assert.equal(notice(), 1);
  } finally {
    close();
  }
};

tests["listed ranks can pool identical step membership but a newly missing or stopped rank revokes pooled results"] = async () => {
  const peer = { ...tiny, id: "c".repeat(64), rank: 1, attempt: "6" };
  let delay = false;
  const started = Promise.withResolvers(), release = Promise.withResolvers();
  const { model, data, inspect, close } = await mount(async path => {
    const q = params(path);
    if (delay && q.get("q") === "router") {
      started.resolve();
      await release.promise;
    }
    if (!q.has("mode")) return { ...catalog, items: q.get("q") === "router" ? [tiny, peer] : [] };
    if (q.get("rank") === "0") return fixture(q);
    const answer = fixture(q);
    return { ...answer, rank: 1, id: peer.id, descriptor: peer,
      items: answer.items.map((row) => ({ ...row, attempt: "6" })) };
  });
  try {
    const reports = [0, 1].map(rank => ({ rank, attempt: rank + 5, last_step: 2, steps: 2,
      expert_load: { routers: { gate: { complete: true } } }, thresholds: { starve_window: 50 } }));
    const ranks = reports.map(report => ({ rank: report.rank, attempt: report.attempt, last_step: 2, report }));
    async function refresh(overrides) {
      await model.begin();
      await model.refresh({ ...data, reports, ranks, summary: { world_size: null }, ...overrides });
      return byId(model.experts.element, "segment").children.length;
    }
    assert.equal(await refresh({ reports: [] }), 2);
    delay = true;
    const polling = refresh({ reports: [] });
    await started.promise;
    await model.reports({ ...data, reports, ranks, summary: { world_size: null } });
    delay = false;
    release.resolve();
    assert.equal(await polling, 3);
    assert.equal(byId(model.experts.element, "segment").children.length, 3);
    await model.reports({ ...data, reports: reports.map(report => ({ ...report, history_changed: true })), ranks });
    assert.equal(byId(model.experts.element, "segment").children.length, 2);
    assert.equal(await refresh({}), 3);
    const panel = model.experts.element;
    const pick = byId(panel, "segment");
    inspect.observe({ ...data, ranks, reports });
    byId(panel, "row-1").listeners.click[0]();
    const single = inspect.current().pin;
    pick.value = pick.children[2].getAttribute("value");
    pick.listeners.change[0]();
    assert.equal(panel.querySelectorAll(".expert-table tbody tr").length, 0, "a rank pin does not become a pooled pin");
    key(byId(panel, "map"), "ArrowRight");
    key(byId(panel, "map"), "Enter");
    const pooled = inspect.current().pin;
    assert.notEqual(pooled, single);
    assert.deepEqual(Array.from(panel.querySelectorAll(".expert-attempts dd"), node => node.textContent), ["5","6"]);
    panel.querySelector(".expert-attempts").open = true;
    assert.deepEqual(pooled.members.map(({ rank, attempt }) => [rank, attempt]), [[0, "5"], [1, "6"]]);
    await byId(panel, "refresh").listeners.click[0]();
    assert.equal(panel.querySelector(".expert-table [aria-current]").children[0].textContent, "1");
    assert.equal(panel.querySelector(".expert-attempts").open, true);
    assert.equal(await refresh({ reports: [] }), 2);
    assert.equal(panel.querySelector(".expert-table [aria-current]"), null);
    await model.reports({ ...data, reports, ranks, summary: { world_size: null } });
    assert.equal(panel.querySelector(".expert-table [aria-current]")?.children[0].textContent, "1");
    inspect.observe({ ...data, ranks: [ranks[0], { ...ranks[1], attempt: 7 }] });
    assert.equal(inspect.current().pin.stale, true);
    assert.equal(await refresh({ summary: { world_size: 2 } }), 3);
    assert.equal(await refresh({ status: { world_size: 3, missing_ranks: [2] } }), 2);
    assert.equal(await refresh({ summary: { world_size: 2 } }), 3);
    assert.equal(await refresh({ ranks: [ranks[0], { rank: 1, entry: { capture_stopped: {} } }] }), 2);
  } finally {
    close();
  }
};

tests["a refused optional counter with no positions does not erase a valid router or its peak"] = async () => {
  const absent = { ...tiny, id: "f".repeat(64), kind: "scalar", name: "moe_unassigned", shape: undefined,
    count: 0, first: null, last: null, status: "unavailable", reason: "invalid" };
  const { model, close } = await mount(async path => {
    const q = params(path);
    if (q.get("id") === absent.id) throw new Error("no recorded support");
    return q.get("q") === "router" ? { ...catalog, items: [tiny, absent] } : fixture(q);
  });
  try {
    const panel = model.experts.element;
    assert.equal(panel.querySelectorAll(".expert-table tbody tr").length, 3);
    assert.equal(panel.querySelectorAll(".expert-measures tbody tr")[2].children[1].textContent, "2");
  } finally {
    close();
  }
};

tests["an unreadable routing attachment blocks a window only at overlapping rank and attempt support"] = async () => {
  for (const [rank, attempt, step, blocked] of [[0, "5", "1", true], [1, "5", "1", false], [0, "6", "1", false], [0, "5", "3", false]]) {
    const gap = { ...tiny, rank, attempt, first: { step }, last: { step }, name: "extra_json", family: "column",
      id: "e".repeat(64), source: null, kind: "omission", status: "unreadable", reason: "invalid" };
    const { model, close } = await mount(async path => {
      const q = params(path);
      return q.get("q") === "extra_json" ? { ...catalog, items: [gap] } : fixture(q);
    });
    try {
      const panel = model.experts.element;
      assert.equal(byId(panel, "window").hidden, blocked);
      assert.equal(panel.querySelector(".expert-measures tbody tr").children[1].textContent, "6");
    } finally {
      close();
    }
  }
};

tests["an expert pin does not bind to a different attached observation with the same observed step"] = async () => {
  const { routingPoint, routingCursor } = await import("../../ui/js/logic/route-view.js");
  const column = { step: "1", sample: sample("2", []), item: tiny, cells: [] };
  const segment = { key: "gate", rank: 0, attempt: "5", columns: [column] };
  const plot = { segment, generation, run: "run", range: { first: 1, last: 1 } };
  const pin = routingPoint(plot, "1", 1);
  assert.equal(routingCursor(plot, { pin }).column, column);
  for (const sample of [{ ...column.sample, step: "3" }, { ...column.sample, ordinal: "1" }]) {
    const next = { ...plot, segment: { ...segment, columns: [{ ...column, sample }] } };
    assert.equal(routingCursor(next, { pin }).column, undefined);
  }
};

tests["a router larger than the read budget keeps every rank reachable with its entire expert axis"] = async () => {
  const { routingGroups } = await import("../../ui/js/logic/route-view.js");
  const all = Array.from({ length: 4 }, (_, rank) => ({ ...counts, rank, id: String(rank).repeat(64), shape: [4096] }));
  const groups = routingGroups(all);
  assert.deepEqual(groups.flatMap(group => group.items).map(item => item.rank), [0, 1, 2, 3]);
  assert.ok(groups.every(group => group.items.length * 32 <= 96));
  assert.equal(new Set(groups.map(group => group.key)).size, groups.length);
};

tests["expert discovery retains one whole router across name-sorted catalog pages and pages the router choices"] = async () => {
  const descriptors = ["counts", "max_abs_logit", "token_entropy", "tokens", "z_loss"].flatMap((name, index) =>
    Array.from({ length: 101 }, (_, n) => ({ ...tiny, name, entity: "gate-" + String(n).padStart(3, "0"),
      id: (index * 200 + n).toString(16).padStart(64, "a") })));
  const reader = expertReader("run", async path => {
    const q = params(path);
    const first = Number(q.get("page_token"));
    const items = q.get("q") === "router" ? descriptors : [];
    return { ...catalog, items: items.slice(first, first + 100), next_page_token: first + 100 < items.length ? String(first + 100) : null };
  });
  const first = await reader.catalog();
  assert.equal(first.complete, true);
  assert.deepEqual(first.items.map(item => item.name), ["counts", "max_abs_logit", "token_entropy", "tokens", "z_loss"]);
  assert.equal(first.choices.length, 100);
  const next = await reader.catalog(first.next);
  assert.equal(next.complete, true);
  assert.equal(next.choices.length, 1);
  assert.deepEqual(next.items.map(item => item.entity), Array(5).fill("gate-100"));
  assert.equal(next.next, null);
};

tests["changing routers retires the old table before loading, after refusal, and on a successful retry"] = async () => {
  const other = { ...tiny, entity: "other", id: "e".repeat(64) };
  const at = Promise.withResolvers(), wait = Promise.withResolvers();
  let refused = true;
  const { model, close } = await mount(async path => {
    const q = params(path);
    if (q.get("q") === "router") return { ...catalog, items: [tiny, other] };
    if (q.get("id") !== other.id) return fixture(q);
    if (refused) { at.resolve(); await wait.promise; throw new Error("failed"); }
    return { ...fixture(q), descriptor: other, id: other.id, items: [sample("0", [6, 0, 1])] };
  });
  try {
    const panel = model.experts.element;
    const select = byId(panel, "router");
    assert.equal(select.children.length, 2);
    select.value = select.children[1].getAttribute("value");
    const pending = select.listeners.change[0]();
    await at.promise;
    assert.equal(byId(panel, "earlier").disabled, true);
    assert.equal(byId(panel, "later").disabled, true);
    assert.equal(panel.querySelector(".expert-navigation span").textContent, "");
    assert.equal(panel.querySelector(".expert-table"), null);
    wait.resolve();
    await pending;
    assert.equal(panel.querySelector(".expert-table"), null);
    refused = false;
    await byId(panel, "refresh").listeners.click[0]();
    assert.equal(panel.querySelector(".expert-table tbody tr").children[1].textContent, "6");
  } finally { close(); }
};

tests["expert pointer cells share painted column and row boundaries at both pixel ratios"] = async () => {
  const { routingCell } = await import("../../ui/js/logic/route-view.js");
  for (const ratio of [1, 2]) {
    const hit = (x, y) => routingCell({ first: 0, last: 255 }, 128, 11, x * ratio / (721 * ratio), y * ratio / (384 * ratio), 721, 384);
    assert.deepEqual(hit(8, 35), { step: "3", expert: 130 });
    assert.deepEqual(hit(7.99, 34.99), { step: "2", expert: 129 });
    assert.deepEqual(hit(720.99, 383.9), { step: "255", expert: 139 });
  }
};

tests["high attachment and observed steps keep distinct exact identities and keyboard navigation"] = async () => {
  for (const first of ["4503599627370496", "9007199254740993", "9223372036854775806"]) {
    const last = String(BigInt(first) + 1n);
    const high = { ...tiny, first: { step: first }, last: { step: last } };
    const { model, inspect, close } = await mount(async path => {
      const q = params(path);
      if (q.get("q") === "router") return { ...catalog, items: [high] };
      if (!q.has("mode")) return fixture(q);
      assert.equal(q.get("from_step"), first);
      assert.equal(q.get("to_step"), last === "9223372036854775807" ? null : String(BigInt(last) + 1n));
      return { ...fixture(q), descriptor: high, items: [sample(first, [0, 2, 4]), sample(last, [1, 2, 3])] };
    });
    try {
      const panel = model.experts.element;
      assert.equal(byId(panel, "step")?.value, first);
      key(byId(panel, "map"), "ArrowRight");
      key(byId(panel, "map"), "Enter");
      assert.equal(inspect.current().pin.sample.step, last);
      assert.equal(panel.querySelector(".expert-table tbody tr").children[1].textContent, "1");
      byId(panel, "step").value = first;
      key(byId(panel, "step"), "Enter");
      assert.equal(inspect.current().pin.sample.step, first);
    } finally { close(); }
  }
};

tests["dense repeated calls narrow their attachment window before hitting the cell limit and continue a single dense step"] = async () => {
  const matrix = { ...tiny, family: "measurement", kind: "matrix", axes: ["expert", "field"], source: "routing",
    population: "assignments", shape: [1024, 1], name: "assignments/7", count: 192, last: { step: "63" } };
  let dense = false;
  const reader = expertReader("run", async path => {
    const q = params(path);
    const mode = q.get("mode"), first = Number(q.get("from_step")), stop = Number(q.get("to_step"));
    const start = Number(q.get("page_token")), number = dense ? 192 : 3 * (stop - first);
    const row = mode === "rows";
    const n = row ? Math.min(number - start, Number(q.get("limit"))) : number;
    const next = row ? start + n : start + 128;
    const more = next < (row ? number : 1024);
    return { ...tile, mode, descriptor: matrix, total_experts: 1024, expert_from: start, expert_to: start + 128,
      complete: !more, next_page_token: more ? String(next) : null,
      items: Array.from({ length: n }, (_, i) => ({ ...sample(String(dense ? first : first + Math.floor(i / 3)), Array(row ? 1024 : 128).fill(1)),
        ordinal: String(dense ? start + i : i % 3) })) };
  });
  const group = { generation, items: [matrix] };
  const window = await reader.window(group, { first: 0n, last: 63n }, () => "tile");
  assert.ok(window.range.last < 63n);
  assert.equal(window.pages.length, 8);
  assert.equal(window.complete, true);
  assert.ok(window.pages[0].items.length * 1024 <= 131072);
  dense = true;
  let cursor;
  const calls = [];
  do {
    const result = await reader.window(group, { first: 0n, last: 0n }, () => "tile", cursor);
    assert.equal(result.complete, false);
    const rows = result.pages.flatMap(page => page.items);
    assert.ok(rows.length * 1024 <= 131072);
    calls.push(...rows.map(row => row.ordinal));
    cursor = result.next;
  } while (cursor);
  assert.deepEqual(calls, Array.from({ length: 192 }, (_, i) => String(i)));
};

tests["the expert call navigator keeps complete cells for the last of many calls at one attachment"] = async () => {
  const dimensions = { experts: 1024, router_id: 2, config_id: 4, mask_id: 8, expert_set: 6, top_k: 1, stage: 0, scoring: 0 };
  const item = { ...tiny, family: "measurement", kind: "matrix", axes: ["expert", "field"], source: "routing",
    population: "assignments", shape: [1024, 1], name: "assignments/2", count: 130, last: { step: "0" },
    dimensions, version: 1, entity: null, dtype: "number" };
  const { model, close } = await mount(async path => {
    const q = params(path);
    if (!q.has("mode")) return { ...catalog, items: q.get("q") === "routing" ? [item] : [] };
    const mode = q.get("mode"), start = Number(q.get("page_token"));
    const width = mode === "rows" ? 1024 : 128, n = Math.min(130 - start, Number(q.get("limit")));
    const token = mode === "rows" ? start + n < 130 && String(start + n) : "128";
    return { ...tile, mode, descriptor: item, total_experts: 1024, next_page_token: token || null, complete: !token,
      items: Array.from({ length: n }, (_, i) => ({ ...sample("0", Array(width).fill(1)), mask: Array(width).fill(true),
        ordinal: String(start + i), metadata: { observed_step: 0, call: start + i, eligible: 1024 } })) };
  });
  try {
    const panel = model.experts.element;
    const size = () => byId(panel, "segment").children.length;
    assert.equal(size(), 128);
    await byId(panel, "more-calls").listeners.click[0]();
    assert.equal(size(), 2);
    assert.equal(panel.querySelector(".expert-measures tbody tr").children[1].textContent, "1024");
    await byId(panel, "first-calls").listeners.click[0]();
    assert.equal(size(), 128);
  } finally { close(); }
};

tests["a long catalog waits for continuation before displaying a selected router and resumes with all of its fields"] = async () => {
  const requested = [];
  const { model, close } = await mount(async path => {
    const q = params(path);
    if (q.get("q") !== "router") return fixture(q);
    const page = Number(q.get("page_token"));
    requested.push(page);
    return { ...catalog, items: page === 0 ? [tiny] : [],
      next_page_token: page < 20 ? String(page + 1) : null };
  });
  try {
    const panel = model.experts.element;
    assert.equal(requested.length, 16);
    assert.equal(panel.querySelector(".expert-table"), null);
    const more = byId(panel, "more");
    assert.equal(more.hidden, false);
    assert.equal(more.disabled, false);
    await more.listeners.click[0]();
    assert.deepEqual(requested, Array.from({ length: 21 }, (_, n) => n));
    assert.equal(more.hidden, true);
    assert.equal(panel.querySelector(".expert-measures tbody tr").children[2].textContent, "6");
  } finally { close(); }
};

tests["wide counts retain their own left-out vector and scalar facts across attempts of the same rank"] = async () => {
  const steps = ["-9223372036854775808", "9223372036854775807"];
  const items = ["counts", "moe_left_out", "moe_unassigned"].flatMap((name, i) => steps.map((step, j) => ({
    ...tiny, name, attempt: String(j + 5), id: String(2 * i + j + 1).repeat(64), first: { step }, last: { step }, count: 1,
    ...(i === 2 ? { shape: null, axes: null, kind: "scalar" } : { shape: [4096] }),
  })));
  const { routingGroups } = await import("../../ui/js/logic/route-view.js");
  const groups = routingGroups(items);
  assert.deepEqual(groups.map(group => group.items.map(item => item.attempt)), [["5","5","5"], ["6","6","6"]]);
  const seen = [];
  const { model, close } = await mount(async path => {
    const q = params(path);
    if (!q.has("mode")) return { ...catalog, items: q.get("q") === "router" ? items : [] };
    const descriptor = items.find(item => item.id === q.get("id"));
    const { id, attempt, name, first } = descriptor;
    const start = Number(q.get("page_token"));
    const next = q.get("mode") === "tile" && start + 128 < 4096 ? String(start + 128) : null;
    const value = name === "moe_unassigned" ? 7 : Array(128).fill(name === "counts" ? 1 : Number(attempt));
    seen.push([attempt, q.get("from_step"), q.get("to_step")]);
    return { ...tile, id, descriptor, mode: q.get("mode"), next_page_token: next,
      expert_from: start, expert_to: start + 128, total_experts: 4096, items: [{ ...sample(first.step, value), attempt }] };
  });
  try {
    const panel = model.experts.element;
    for (const [i, step] of steps.entries()) {
      if (i) {
        const select = byId(panel, "router");
        select.value = select.children[i].getAttribute("value");
        await select.listeners.change[0]();
      }
      assert.equal(seen.length, 65);
      assert.deepEqual(seen.splice(0), Array(65).fill([String(i + 5), step, i ? null : "-9223372036854775807"]));
      assert.equal(panel.querySelector(".expert-table tbody tr").children[4].textContent, String(i + 5));
      assert.equal(panel.querySelectorAll(".expert-measures tbody tr")[18].children[1].textContent, "7");
      assert.equal(panel.querySelector(".expert-measures tbody tr").children[2].textContent, "4096");
    }
  } finally { close(); }
};

tests["when a single owner spans more than 96 reads only the joined exact facts are published"] = async () => {
  const items = Array.from({ length: 192 }, (_, i) => ({ ...tiny, id: i.toString(16).padStart(64, "0"),
    name: i === 191 ? "moe_left_out" : "counts", top_k: i === 191 ? 1 : i + 1, shape: [256] }));
  let reads = 0;
  const reader = expertReader("run", async path => {
    reads++;
    const q = params(path), id = q.get("id");
    const descriptor = items.find(item => item.id === id);
    const values = id === items[0].id ? Array(256).fill(2) : id === items[191].id ? Array(256).fill(3) : null;
    const rows = q.get("mode") === "rows", start = Number(q.get("page_token"));
    return { ...tile, mode: q.get("mode"), total_experts: 256, id, descriptor, expert_from: start,
      expert_to: start + 128, next_page_token: rows || start ? null : "128",
      items: values ? [sample("1", rows ? values : values.slice(start, start + 128))] : [] };
  });
  const read = cursor => reader.window({ generation, items }, { first: 1n, last: cursor ? 1n : 2n }, () => "tile", cursor);
  const initial = await read();
  assert.equal(reads, 96);
  assert.equal(initial.range.last, 1n);
  assert.equal(initial.pages.length, 0);
  assert.ok(initial.next);
  const final = await read(initial.next);
  assert.equal(reads, 192);
  assert.equal(final.next, undefined);
  assert.equal(final.pages.length, 2);
  assert.deepEqual(final.pages.flatMap(page => page.items.map(row => row.value[0])), [2, 3]);
};

tests["a resolved pooled step binds its contributing attempts across a restart and retires a changed second attachment"] = async () => {
  const records = ["5", "7"].map((attempt, rank) => {
    const step = rank ? "12" : "10";
    return { ...tiny, id: String(rank + 2).repeat(64), rank, attempt, family: "measurement", kind: "matrix", version: 1,
      name: "assignments/2", axes: ["expert","field"], source: "routing", population: "assignments",
      dtype: "number", shape: [3,1], entity: null, first: { step }, last: { step: rank ? "15" : "13" }, count: 2,
      dimensions: { experts: 3, router_id: 2, config_id: 4, mask_id: 8, expert_set: 6, top_k: 1,
        stage: 0, scoring: 0, shard_id: rank ? 8 : 3 } };
  });
  let changed = false;
  const { model, inspect, close } = await mount(async path => {
    const q = params(path);
    if (!q.has("mode")) return { ...catalog, items: q.get("q") === "routing" ? records : [] };
    const rank = Number(q.get("rank"));
    const descriptor = records[rank];
    const item = { ...sample(descriptor.first.step, rank ? [1,2,3] : [4,2,0]), mask: [true,true,true],
      ordinal: String(rank && changed ? 2 : rank), attempt: descriptor.attempt, metadata: { observed_step: 9, call: 0, eligible: 6 } };
    const later = { ...item, step: descriptor.last.step, metadata: { ...item.metadata, observed_step: 11 } };
    return { ...tile, rank, descriptor, id: descriptor.id, expert_to: 3, total_experts: 3, items: [item, later], next_page_token: null };
  });
  try {
    const data = { ranks: [6,8].map((attempt, rank) => ({ rank, attempt, last_step: 30 })),
      summary: { world_size: 2 }, reports: [], incidents: [] };
    inspect.observe(data);
    await model.begin();
    await model.refresh(data);
    const panel = model.experts.element;
    const select = byId(panel, "segment");
    assert.equal(select.children.length, 3);
    select.value = select.children[2].getAttribute("value");
    select.listeners.change[0]();
    byId(panel, "step").value = "10";
    key(byId(panel, "step"), "Enter");
    assert.equal(inspect.current().pin?.sample.step, "10");
    assert.equal(inspect.current().pin?.status, "no_sample");
    assert.equal(inspect.current().pin?.contributors, undefined);
    assert.equal(panel.querySelector(".expert-table tbody tr"), null);
    inspect.choose("escape");
    key(byId(panel, "map"), "ArrowDown");
    key(byId(panel, "map"), "Enter");
    const pin = inspect.current().pin;
    assert.equal(pin?.sample.step, "9");
    assert.deepEqual(pin.members.map(m => [m.attempt, m.basis.attempt]), [["5",6],["7",8]]);
    assert.deepEqual(pin.contributors.map(c => [c.rank,c.attempt,c.step,c.ordinal]), [[0,"5","10","0"],[1,"7","12","1"]]);
    inspect.observe(data);
    await byId(panel, "refresh").listeners.click[0]();
    assert.equal(panel.querySelector(".expert-table [aria-current]")?.children[1].textContent, "4");
    changed = true;
    await byId(panel, "refresh").listeners.click[0]();
    assert.equal(inspect.current().pin?.stale, true);
    assert.equal(panel.querySelector(".expert-table [aria-current]"), null);
  } finally { close(); }
};

tests["every contributing identity distinguishes a pooled observation at the same observed step"] = async () => {
  const { routingPoint, routingCursor } = await import("../../ui/js/logic/route-view.js");
  const members = [{ rank: 0, attempt: "5" }, { rank: 1, attempt: "7" }];
  const contributors = members.map((member, i) => ({ ...member, id: String(i), step: String(10 + i * 2), ordinal: "0", seq: null }));
  const column = { step: "9", item: tiny, sample: sample("10", []), cells: [], contributors };
  const segment = { key: "group", rank: null, ranks: [0,1], members, attempt: "5 / 7", columns: [column] };
  const plot = { segment, run: "run", generation };
  const pin = routingPoint(plot, "9", 2);
  assert.equal(routingCursor(plot, { pin }).column, column);
  for (const delta of [{ id: "2" }, { ordinal: "1" }, { seq: "3" }, { step: "11" }, { attempt: "8" }, { rank: 2 }]) {
    const changed = { ...column, contributors: [contributors[0], { ...contributors[1], ...delta }] };
    const next = { ...plot, segment: { ...segment, columns: [changed] } };
    assert.equal(routingCursor(next, { pin }).column, undefined);
  }
};
