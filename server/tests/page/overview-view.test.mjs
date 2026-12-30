import assert from "node:assert/strict";
import { resolveObjectURL } from "node:buffer";
import { snapshot, judge } from "./rank-evidence.test.mjs";
import { element } from "./fake-dom.mjs";
import { BUSY, onOpenPage, runAnswers } from "./open-page.mjs";

const click = button => button.listeners.click[0]();

export const tests = {
  "Overview asks for one recent training step and keeps a later scalar out of both readings": onOpenPage(async page => {
    const run = "overview-readings";
    let answer = runAnswers(run, { state: "finished", last: 7, status: { run_id: run } });
    let generation = "f".repeat(32);
    let failure = "";
    let advance = false;
    const items = ["backward", "training", "scalar"].map((family, i) => ({
      id: String(i + 1).repeat(64), reader: "record", family, kind: "scalar", source: "record",
      rank: 0, attempt: "1", attachment: i === 2 ? "scalar" : "training", name: i === 1 ? "grad_norm" : "train/loss",
      version: 1, complete: true, omitted: 0, label_omitted: false, status: "available", reduction: i ? null : "sum", population: i ? null : "rank",
      last: { step: i === 2 ? "123" : "7", ordinal: null, seq: null },
    }));
    const requests = page.serve(path => {
      if (!path.includes("/measurements")) return answer(path);
      const query = new URLSearchParams(path.split("?")[1]);
      if (advance && query.get("q") === "training") generation = "c".repeat(32);
      const common = { generation, missing_ranges: [], missing_omitted: 0, next_page_token: null };
      if (!query.has("id")) return { ...common, scan_in_progress: false, scan_complete: true, items: items.filter(item => item.family === query.get("q")) };
      const descriptor = items.find(item => item.id === query.get("id"));
      if (failure === descriptor.family) return BUSY;
      if (failure === "conflict") return { status: 409, body: {} };
      const range = { from_step: "7", to_step: "8" };
      return { ...common, id: descriptor.id, rank: 0, descriptor, mode: "rows", complete: true, resolution: "exact",
        history: query.has("attempt") ? "historical" : "resolved", requested: range, actual: range, status: "available",
        thinned: false, omitted: 0, projection_omitted: 0, items: [{ ...descriptor.last, attempt: "1", status: "available",
          precision: "float64", displaced: false, contributions: 1, value: { backward: 0.125012345, training: 3.375012345, scalar: 999 }[descriptor.family] }] };
    });
    const fetch = globalThis.fetch;
    let release = Promise.withResolvers();
    let signal;
    let slow = true;
    let blocked = 0;
    globalThis.fetch = async (path, options) => {
      if (slow && path.includes("/measurements?")) {
        signal = options.signal;
        ++blocked;
        await release.promise;
      }
      if (failure === "catalog" && path.includes("/measurements?")) {
        return { ok: false, status: 503, headers: { get: () => "45" }, text: async () => "{}" };
      }
      return fetch(path, options);
    };
    const clock = page.hold();
    let visible = true;
    const { main, text, shell } = await page.open({ view: "run", run }, { shows: () => visible });
    assert.ok(main.querySelector(".recent-readings"), "recent measurements shown");
    assert.equal(main.querySelector(".overview-loading")?.hidden, false);
    await shell.refresh();
    await shell.refresh();
    slow = false;
    release.resolve();
    await new Promise(setImmediate);
    assert.equal(blocked, 1, "unchanged frames share a slow measurement read");
    assert.match(text(".recent-readings"), /0\.125/);
    assert.match(text(".recent-readings"), /3\.375/);
    assert.doesNotMatch(text(".recent-readings"), /999/);
    const charts = () => main.querySelector(".chart-grid");
    assert.equal(charts().hidden, false);
    assert.equal(main.querySelector(".overview-loading").hidden, true);
    assert.equal(charts().querySelectorAll(".grid-panel").length, 2);
    const precision = () => main.querySelector(".recent-readings details");
    assert.ok(precision()?.querySelector("summary"), "keyboard access to unrounded readings");
    assert.match(precision().textContent, /0\.125012345/);
    assert.match(precision().textContent, /3\.375012345/);
    precision().open = true;
    precision().querySelector("summary").focus();
    const reads = requests.filter(path => path.includes("/measurements"));
    assert.equal(reads.length, 4);
    assert.deepEqual(reads.filter(path => path.includes("measurements?")).map(path => new URLSearchParams(path.split("?")[1]).get("q")).sort(), ["backward", "training"]);
    for (const path of reads.filter(path => path.includes("measurements/read"))) {
      const query = new URLSearchParams(path.split("?")[1]);
      assert.deepEqual([query.get("generation"), query.get("from_step"), query.get("to_step")], [generation, "7", "8"]);
    }
    const refresh = async () => {
      await shell.refresh();
      await new Promise(setImmediate);
      return text(".recent-readings");
    };
    const now = Date.now;
    let time = now();
    Date.now = () => time;
    try {
      failure = "catalog";
      const held = await refresh();
      assert.match(held, /0\.125/);
      assert.match(held, /3\.375/);
      assert.match(held, /UTC/);
      assert.equal(charts().hidden, true);
      assert.equal(precision().open, true);
      assert.equal(document.activeElement, precision().querySelector("summary"));
      assert.match(precision().textContent, /UTC/);
      failure = "";
      time += 30000;
      assert.equal(await refresh(), held, "server retry advice");
      time += 16000;
      await clock.fire();
      await new Promise(setImmediate);
      assert.doesNotMatch(text(".recent-readings"), /UTC/);
      assert.equal(requests.filter(path => path.includes("measurements/read")).length, 2, "generation compatible rows reused");
      generation = "e".repeat(32);
      failure = "training";
      const partial = await refresh();
      assert.match(partial, /0\.125/);
      assert.equal(charts().querySelectorAll(".grid-panel").length, 1);
      assert.doesNotMatch(partial, /3\.375/);
      time += 70000;
      failure = "";
      assert.match(await refresh(), /3\.375/);
      generation = "d".repeat(32);
      const activePlot = charts().querySelector(".grid-plot");
      activePlot.focus();
      failure = "conflict";
      assert.doesNotMatch(await refresh(), /3\.375|0\.125/);
      assert.equal(document.activeElement, main.querySelector(".recent-readings"));
      assert.ok(!charts().contains(activePlot));
      time += 70000;
      failure = "";
      assert.match(await refresh(), /3\.375/);
      const gradient = charts().querySelectorAll(".grid-plot")[1];
      gradient.focus();
      advance = true;
      const changed = await refresh();
      assert.ok(!charts().contains(gradient));
      assert.equal(document.activeElement, charts().querySelector(".grid-plot"));
      assert.doesNotMatch(changed, /0\.125/);
      assert.match(changed, /3\.375/);
      const completed = requests.length;
      time += 70000;
      await clock.fire();
      await new Promise(setImmediate);
      assert.match(text(".recent-readings"), /0\.125/);
      assert.equal(requests.length, completed + 2, "only reread the displaced family");
      assert.match(requests[completed], /q=backward/);
      assert.equal(clock.waits(), "");
      slow = true;
      release = Promise.withResolvers();
      await shell.refresh();
      assert.equal(blocked, 2);
      visible = false;
      shell.seen();
      assert.ok(signal.aborted);
      release.resolve();
      await new Promise(setImmediate);
      assert.equal(blocked, 2);
      release = Promise.withResolvers();
      visible = true;
      await shell.seen();
      assert.equal(blocked, 3);
      assert.equal(signal.aborted, false);
      assert.match(text(".recent-readings"), /3\.375/);
      precision().querySelector("summary").focus();
      answer = runAnswers(run, { state: "finished", last: 8, status: { run_id: run } });
      await shell.refresh();
      assert.ok(signal.aborted);
      assert.match(text(".recent-readings"), /step 8.*Loading/);
      assert.equal(precision(), null);
      assert.equal(charts().hidden, true);
      assert.doesNotMatch(text(".recent-readings"), /3\.375|0\.125/);
      assert.ok(document.activeElement === main.querySelector(".recent-readings"));
      const old = release;
      release = Promise.withResolvers();
      old.resolve();
      await page.until(() => blocked === 4, () => "new readings did not start");
      assert.equal(signal.aborted, false);
      await shell.show({ view: "runs" });
      assert.ok(signal.aborted);
      release.resolve();
      await new Promise(setImmediate);
      assert.equal(main.querySelector(".recent-readings"), null);
    } finally {
      release.resolve();
      Date.now = now;
    }
  }),

  "a settled Overview finishes an active measurement read with independent bounded retries": onOpenPage(async page => {
    const run = "overview-settling";
    let state = "active";
    const keys = [];
    let churn = false;
    let staggered = false;
    let refused = false;
    page.serve(path => {
      if (!path.includes("/measurements?")) return runAnswers(run, { state, last: 7 })(path);
      const key = new URLSearchParams(path.split("?")[1]).get("q");
      keys.push(key);
      if (key === "backward" && refused) return { status: 403, body: {} };
      if (keys.length === 1 && !churn) return BUSY;
      return { generation: (churn ? keys.length : 1).toString(16).padStart(32, "0"), items: [],
        missing_ranges: [], missing_omitted: 0, next_page_token: null, scan_complete: true, scan_in_progress: false };
    });
    const fetch = globalThis.fetch;
    const release = Promise.withResolvers();
    globalThis.fetch = async (path, options) => {
      if (path.includes("/measurements?")) await release.promise;
      if (staggered && path.includes("/measurements?")) {
        const family = new URLSearchParams(path.split("?")[1]).get("q");
        if (family === "backward" || staggered === "both") {
          keys.push(family);
          return { ok: false, status: 503, headers: { get: () => family === "training" ? "60" : "0" }, text: async () => "{}" };
        }
      }
      return fetch(path, options);
    };
    const clock = page.hold();
    const now = Date.now;
    let time = now();
    Date.now = () => time;
    const tick = async () => {
      time += 70000;
      await clock.fire();
      await new Promise(setImmediate);
    };
    try {
      const { shell } = await page.open({ view: "run", run });
      assert.equal(shell.shown().live, true);
      state = "finished";
      await shell.refresh();
      assert.equal(shell.shown().live, false);
      release.resolve();
      await new Promise(setImmediate);
      assert.deepEqual(keys, ["backward", "training"]);
      await tick();
      assert.deepEqual(keys, ["backward", "training", "backward"]);
      assert.equal(clock.waits(), "");
      staggered = "both";
      keys.length = 0;
      await shell.refresh();
      await new Promise(setImmediate);
      staggered = "backward";
      for (const ms of [5000, 10000, 20000, 25000]) {
        time += ms;
        await clock.fire();
        await new Promise(setImmediate);
      }
      assert.deepEqual(keys, ["backward", "training", "backward", "backward", "backward", "training"],
        "an earlier failing family cannot spend another family's retry budget");
      assert.equal(clock.waits(), "");
      staggered = false;
      keys.length = 0;
      time += 70000;
      churn = true;
      await shell.refresh();
      await new Promise(setImmediate);
      for (let i = 0; i < 8; i++) await tick();
      assert.deepEqual(keys, Array(4).fill(["backward", "training"]).flat());
      assert.equal(clock.waits(), "", "generation churn stops after three retries per family");
      keys.length = 0;
      refused = true;
      await shell.refresh();
      await new Promise(setImmediate);
      await tick();
      assert.deepEqual(keys, ["backward", "training"]);
      assert.equal(clock.waits(), "", "terminal refusal does not rearm");
    } finally {
      release.resolve();
      Date.now = now;
    }
  }),

  async "Overview leads with a confirmed observation and keeps a pending detector qualified below a watchdog stop"() {
    const { draw } = await import("../../ui/js/views/run.js");
    const target = element("div");
    const data = { ...snapshot(), runId: "two", summary: { state: "active", world_size: 2 }, first: 0, last: 104,
      reading: { total: 2, read: 2, failed: [], pending: 0 }, reports: [] };
    judge(data, data);
    for (const rank of data.ranks) {
      rank.entry = data.status.ranks[rank.rank];
      rank.report.threshold_group = 0;
    }
    const pending = { kind: "non_finite", rank: 0, attempt: 11, step: 12 };
    const current = { kind: "grad_spike", rank: 1, attempt: 12, step: 20,
      batch: { rank: 1, attempt: 12, step: 20, step_skipped: false, microbatches: 1, train_batches: null,
        batch_hash: null, references: [], incomplete: ["no_batch_notes", "hash_unavailable", "references_unavailable"] } };
    data.incidents = [pending, current];
    data.reports[1].incidents = [current];
    const render = stale => draw(target, data, { view: "run", run: "two" }, stale);
    render(null);
    assert.match(target.querySelector(".finding-lead").textContent, /20/);
    assert.match(target.querySelector(".verdict").textContent, /Observations only.*step 20/);
    const fold = () => target.querySelector(".batch-evidence");
    assert.ok(fold()?.querySelector("summary"));
    assert.equal(target.querySelectorAll(".incident-brief").length, 1);
    assert.ok(fold().querySelector(".sentence"));
    assert.equal(target.querySelector(".incident-row details"), null);
    fold().open = true;
    render(null);
    assert.ok(fold().open);
    render({ lastGood: Date.now(), failing: true });
    assert.equal(fold(), null);
    const originalBatch = current.batch;
    const supplied = { ...originalBatch, train_batches: 1, batch_hash: "v2:f68fa927b529f60f",
      incomplete: [], references: [{ mb: 0, ref: { ids: ["example-private-sample"] } }] };
    current.grad_norm = 4.9731;
    current.class = "observation";
    data.reports[1].gradient_trend = { series: "clip_grad_norm" };
    const other = { ...current, kind: "activation_spike", class: "anomaly", batch: supplied };
    const grouped = () => target.querySelector("details.related");
    current.batch = supplied;
    data.incidents = data.reports[1].incidents = [other, current];
    render(null);
    assert.equal(target.querySelectorAll(".incident-brief").length, 2);
    const member = grouped().querySelector(".incident-row");
    assert.ok(member.querySelector(".incident-class"));
    assert.equal(member.querySelector(".where b").textContent, "4.97");
    assert.equal(member.querySelector("details"), null);
    assert.ok(grouped().querySelector(".batch-evidence"));
    assert.ok(!target.textContent.includes("example-private-sample"));
    data.incidents = data.reports[1].incidents = [current];
    for (const patch of [{ step_skipped: true }, { references: [{ mb: 0, ref: { indices: [2 ** 54] } }] }, { batch_hash: null }]) {
      current.batch = { ...supplied, ...patch };
      render(null);
      assert.ok(target.querySelector(".incident-class"));
      assert.equal(target.querySelector(".where b").textContent, "4.97");
      assert.ok(target.querySelector(".incident-limit"));
      assert.equal(fold(), null);
    }
    current.batch = originalBatch;
    data.incidents = [pending, current];
    data.status.summary = "stalled";
    render(null);
    assert.match(target.querySelector(".verdict").textContent, /Stalled/);
    assert.match(target.querySelector(".verdict-next").textContent, /Observations only.*step 20/);
    data.incidents = [pending];
    for (const stale of [null, { lastGood: Date.now(), failing: true }]) {
      render(stale);
      assert.match(target.querySelector(".verdict-next").textContent, /Pending confirmation.*step 12/);
    }
  },

  "Overview previews one format before copying and drops stale controls after a new judgment": onOpenPage(async page => {
    const run = "overview-private-438";
    const clock = page.hold();
    let last = 9;
    page.serve(path => runAnswers(run, { last, summary: { name: "/private/secret-branch" },
      incidents: last === 9 ? [] : [{ rank: 0, attempt: 1, step: 12, kind: "non_finite", class: "invariant" }] })(path));
    const { main, shell } = await page.open({ view: "run", run });
    const get = selector => main.querySelector(".overview-report " + selector);
    assert.ok(get(".report-toggle"), "Preview available on Overview");
    assert.equal(get(".report-copy"), null);
    click(get(".report-toggle"));
    const markdown = get("pre").textContent;
    assert.ok(markdown.length > 0);
    click(get(".report-json"));
    const preview = get("pre").textContent;
    assert.notEqual(preview, markdown);
    assert.ok(JSON.parse(preview));
    for (const text of [markdown, preview]) assert.doesNotMatch(text, /secret-branch|overview-private-438/);

    const pending = Promise.withResolvers();
    const writes = [];
    const previous = Object.getOwnPropertyDescriptor(navigator, "clipboard");
    Object.defineProperty(navigator, "clipboard", { configurable: true, value: {
      writeText(text) { writes.push(text); return pending.promise; },
    } });
    try {
      const old = get(".report-copy");
      get("pre").scrollTop = 122;
      const copy = click(old);
      assert.deepEqual(writes, [preview]);
      last = 12;
      await clock.fire();
      await page.until(() => main.querySelector(".finding-lead"), () => "missing finding after new judgment");
      const next = get("pre").textContent;
      assert.notEqual(next, preview);
      assert.equal(get("pre").scrollTop, 122);
      const message = get(".report-status").textContent;
      const obsolete = click(old);
      pending.resolve();
      await Promise.all([copy, obsolete]);
      assert.equal(get(".report-status").textContent, message);
      assert.deepEqual(writes, [preview]);
      const current = get(".report-copy");
      await click(current);
      assert.deepEqual(writes, [preview, next]);
      current.focus();
      await shell.show({ view: "runs" });
      await click(current);
      assert.deepEqual(writes, [preview, next]);
      last = 9;
      await shell.show({ view: "run", run });
      assert.ok(get("pre"), "preview reopens on return");
      assert.equal(get("pre").scrollTop, 122);
      assert.equal(document.activeElement, get(".report-copy"));
      assert.equal(JSON.parse(get("pre").textContent).ranks[0].observed_step, 9);
      await click(current);
      assert.deepEqual(writes, [preview, next]);
    } finally {
      pending.resolve();
      if (previous) Object.defineProperty(navigator, "clipboard", previous);
      else delete navigator.clipboard;
    }
  }),
  "report downloads use the previewed bytes and closed controls cannot start another file": onOpenPage(async page => {
    const run = "export-private-742";
    page.hold();
    page.serve(runAnswers(run, { state: "finished", summary: { project: "/private/hidden-project" } }));
    const { main } = await page.open({ view: "run", run });
    const get = selector => main.querySelector(".overview-report " + selector);
    click(get(".report-toggle"));
    const create = document.createElement;
    const downloads = [];
    document.createElement = tag => {
      const link = create(tag);
      if (tag === "a") {
        link.download = "";
        link.click = () => downloads.push({ name: link.download, bytes: resolveObjectURL(link.href) });
      }
      return link;
    };
    try {
      for (const extension of ["md", "json"]) {
        if (extension === "json") click(get(".report-json"));
        const displayed = get("pre").textContent;
        click(get(".report-download"));
        const file = downloads.at(-1);
        assert.equal(file.name, "tensorquill-report." + extension);
        assert.equal(await file.bytes.text(), displayed);
        assert.doesNotMatch(displayed, /export-private|hidden-project/);
      }
      const old = get(".report-download");
      click(get(".report-toggle"));
      click(old);
      click(get(".report-toggle"));
      click(old);
      assert.equal(downloads.length, 2);
    } finally {
      document.createElement = create;
    }
  }),
};
