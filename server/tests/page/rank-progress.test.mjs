import assert from "node:assert/strict";
import { atFixedClock } from "./fake-dom.mjs";
import { snapshot, launch, judge } from "./rank-evidence.test.mjs";
import { BUSY, NONE, onOpenPage, runAnswers } from "./open-page.mjs";

const ready = (page, main) => page.until(
  () => main.querySelector(".rank-evidence")?.getAttribute("aria-busy") !== "true", () => main.textContent);

export const tests = {
  "a capture stop keeps its own step while storage is held, confirmed or unreadable": onOpenPage(async page => {
    const run = "stop";
    const reply = runAnswers(run, { state: "capture_stopped", last: 4, judged: null,
      entry: { state: "capture_stopped", capture_stopped: { step: 0 } } });
    let rows = { rows: [], stored_through: null, held: { rows: 5, first_step: 0, last_step: 4 } };
    page.serve(path => path.includes("/rows?") ? rows : reply(path));
    const { main, shell, text } = await page.open({ view: "ranks", run }, { polls: false });
    const check = expected => {
      assert.match(text(".headline"), /capture stopped after step 0/i);
      assert.equal(text(".step-num"), expected);
      if (expected === "—") assert.doesNotMatch(text(".headline"), /stored/);
      else assert.match(text(".headline"), /last stored step 2/);
    };
    check("—");
    await ready(page, main);
    check("—");
    rows = { rows: [{ rank: 0, run_id: run, attempt: 1, step: 2 }], stored_through: { attempt: 1, step: 2 }, held: null };
    await shell.refresh();
    await ready(page, main);
    check("2");
    rows = BUSY;
    await shell.refresh();
    await ready(page, main);
    check("—");
  }),

  "a previous job keeps its watcher context but loses current rank support even at the same step": onOpenPage(async page => {
    const model = snapshot([1, 1]);
    const source = launch(model);
    judge(model, source);
    const run = model.status.run_id;
    page.serve(path => {
      if (path.endsWith("/status")) return model.status;
      if (path.endsWith("/" + run)) return { run_id: run, state: "active" };
      if (path.includes("/ranks?")) return { run_id: run, ranks: model.ranks };
      return source.answer(path) ?? NONE;
    });
    const { main, shell, text } = await page.open({ view: "ranks", run }, { polls: false });
    const peer = () => main.querySelectorAll(".rank-row")[2];
    await ready(page, main);
    const original = peer().querySelector("button");
    assert.ok(original);
    model.status.ranks[1].seconds_since_progress = 2;
    model.status.restart = [{ rank: 1, previous_job: true }];
    await shell.refresh();
    assert.equal(peer().querySelector("button"), null);
    await original.listeners.click[0]();
    assert.ok(!shell.shown().ctx.inspect.current().pin);
    await ready(page, main);
    assert.match(peer().textContent, /previous job/i);
    assert.match(peer().textContent, /live|active/i);
    const contact = () => Array.from(peer().children).at(-1);
    assert.match(contact().textContent, /previous job/i);
    assert.equal(peer().querySelector("[data-age-of]").getAttribute("data-age-ms"), String(model.status.written_at_ms - 2000));
    assert.equal(peer().querySelector(".rank-judged").textContent, "—");
    assert.equal(peer().querySelector(".step-num").textContent, "—");
    model.status.missing_ranks = [1];
    await shell.refresh();
    await ready(page, main);
    assert.match(text(".headline"), /1 of 2.*rank 1 never connected/i);
    assert.equal(main.querySelectorAll(".rank-row").length, 3);
    assert.match(peer().querySelector(".rank-state").textContent, /Not connected/);
    assert.equal(peer().querySelector("button"), null);
    model.status.restart = model.status.missing_ranks = [];
    await shell.refresh();
    await ready(page, main);
    assert.ok(peer().querySelector("button"));
    assert.equal(peer().querySelector(".rank-judged").textContent, "1");
    assert.doesNotMatch(contact().textContent, /previous job/i);
  }),

  "a grad_norm-only store pins its exact tip and switches peers without substituting the first row": onOpenPage(async page => {
    const model = snapshot([9, 10]);
    const source = launch(model);
    const run = model.status.run_id;
    page.serve(path => {
      if (path.endsWith("/status")) return model.status;
      if (path.endsWith("/" + run)) return { run_id: run, state: "active" };
      if (path.includes("/ranks?")) return { run_id: run, ranks: model.ranks };
      if (!path.includes("/rows?")) return source.answer(path) ?? NONE;
      const columns = new URL(path, "http://localhost").searchParams.get("columns");
      if (columns?.includes("step_time")) return { status: 400, body: { error: { code: "unknown_column", message: "step_time" } } };
      const body = source.answer(path);
      for (const row of body.rows) {
        delete row.step_time;
        if (!columns?.includes("grad_norm")) delete row.grad_norm;
      }
      return body;
    });
    const { main, shell } = await page.open({ view: "ranks", run }, { polls: false });
    const pin = () => shell.shown().ctx.inspect.current().pin;
    for (const rank of [0, 1]) {
      await ready(page, main);
      const action = main.querySelectorAll(".rank-row")[rank + 1].querySelector("button");
      assert.ok(action);
      await action.listeners.click[0]();
      assert.equal(pin()?.rank, rank);
      assert.equal(pin().sample.step, "9");
      assert.equal(pin().reading, rank + 3);
    }
  }),

  "a rank keeps its observed step separate from storage, phase and the last contact": onOpenPage(async page => {
    const run = "rank-phases";
    const written = Date.now();
    const reply = runAnswers(run, { last: 104, status: { written_at_ms: written }, entry: { last_step: 100, phase: "train", seconds_since_progress: 5 } });
    page.serve(path => path.includes("/rows?") ? { rows: [{ rank: 0, run_id: run, attempt: 1, step: 104 }],
      stored_through: { attempt: 1, step: 104 }, held: null } : reply(path));
    const { main } = await page.open({ view: "ranks", run }, { polls: false });
    await ready(page, main);
    const row = main.querySelectorAll(".rank-row")[1];
    assert.equal(row.querySelector(".rank-observed")?.textContent, "100");
    assert.equal(row.querySelector(".step-num")?.textContent, "104");
    assert.match(row.querySelector(".rank-phase").textContent, /train/i);
    assert.equal(row.querySelector(".rank-lag").textContent, "—");
    assert.equal(row.querySelector("[data-age-of]").getAttribute("data-age-ms"), String(written - 5000));
  }),

  "a pinned rank switches by exact peer step and stays put when the target read fails": onOpenPage(async page => {
    const model = snapshot();
    const source = launch(model);
    let refuse = false;
    const run = model.status.run_id;
    page.serve(path => {
      if (path.endsWith("/status")) return model.status;
      if (path.endsWith("/" + run)) return { run_id: run, state: "active" };
      if (path.includes("/ranks?")) return { run_id: run, ranks: model.ranks };
      if (path.endsWith("/report") || refuse && path.includes("/1/rows")) return NONE;
      return source.answer(path) ?? NONE;
    });
    const { main, shell } = await page.open({ view: "ranks", run }, { polls: false });
    const pin = () => shell.shown().ctx.inspect.current().pin;
    const action = i => main.querySelectorAll(".rank-row")[i + 1].querySelector("button");
    await page.until(() => action(0), () => main.querySelector(".rank-list").textContent);
    assert.deepEqual(Array.from(main.querySelectorAll(".rank-lag"), el => el.textContent), ["4", "0"]);
    const previous = action(0);
    await shell.refresh();
    assert.equal(previous.getAttribute("aria-disabled"), "true");
    await previous.listeners.click[0]();
    assert.ok(!pin());
    await ready(page, main);
    action(0).focus();
    await action(0).listeners.click[0]();
    assert.equal(pin()?.rank, 0);
    assert.ok(document.activeElement === main.querySelectorAll(".rank-row")[1]);
    assert.equal(pin().sample.step, "100");
    await page.until(() => action(1), () => main.querySelector(".rank-list").textContent);
    const first = pin();
    refuse = true;
    await action(1).listeners.click[0]();
    assert.ok(pin() === first);
    refuse = false;
    await action(1).listeners.click[0]();
    assert.equal(pin().rank, 1);
    assert.equal(pin().sample.step, "100");
    assert.equal(pin().sample.attempt, "12");
    assert.equal(pin().origin.rank, 0);
    assert.equal(pin().reading, 4);
    await page.until(() => action(0), () => main.querySelector(".rank-list").textContent);
    page.serve(() => BUSY);
    await shell.refresh();
    assert.equal(action(0), null);
    assert.equal(action(1), null);
    assert.equal(pin().stale, true);
    assert.equal(pin().rank, 1);
    assert.equal(pin().sample.step, "100");
  }),

  "a late peer lookup cannot relabel a replacement attempt or enable a stale pin": onOpenPage(async page => {
    let model = snapshot([0, 0]);
    let source = launch(model);
    const run = model.status.run_id;
    page.serve(path => {
      if (path.endsWith("/status")) return model.status;
      if (path.endsWith("/" + run)) return { run_id: run, state: "active" };
      if (path.includes("/ranks?")) return { run_id: run, ranks: model.ranks };
      return source.answer(path) ?? NONE;
    });
    const gate = Promise.withResolvers();
    const fetch = globalThis.fetch;
    let held = false;
    globalThis.fetch = async (path, options) => {
      const reply = await fetch(path, options);
      if (!held && path.includes("/measurements/read")) {
        held = true;
        await gate.promise;
      }
      return reply;
    };
    try {
      const { main, shell } = await page.open({ view: "ranks", run }, { polls: false });
      await page.until(() => held, () => "waiting for the first launch");
      assert.equal(main.querySelector(".rank-evidence").getAttribute("aria-busy"), "true");
      assert.equal(main.querySelector(".step-num").textContent, "—");
      model = snapshot([0, 0]);
      model.ranks[1].attempt = model.status.ranks[1].attempt = model.ranks[1].report.attempt = 43;
      source = launch(model);
      source.refs[1] = "d".repeat(64);
      await shell.refresh();
      assert.equal(main.querySelector(".rank-action"), null);
      gate.resolve();
      await page.until(() => main.querySelectorAll(".rank-action").length === 2, () => "waiting for local steps");
      assert.equal(main.querySelector(".rank-evidence").getAttribute("aria-busy"), "false");
      assert.deepEqual(Array.from(main.querySelectorAll(".rank-lag"), el => el.textContent), ["—", "—"]);
      const button = main.querySelector(".rank-action");
      await button.listeners.click[0]();
      await page.until(() => main.querySelector(".rank-evidence").getAttribute("aria-busy") === "false", () => "peer check still pending");
      assert.equal(main.querySelector(".rank-action"), null);
    } finally {
      gate.resolve();
    }
  }),

  "finished ranks retain the final judgment wait until a same-step report catches up": onOpenPage(async page => {
    const run = "final-reports";
    const model = snapshot([4]);
    model.status.run_id = run;
    model.status.summary = model.status.ranks[0].state = model.ranks[0].state = "finished";
    model.ranks[0].report.behind = true;
    model.ranks[0].report.history_changed = true;
    const source = launch(model);
    page.serve(path => {
      if (path.endsWith("/status")) return model.status;
      if (path.includes("/ranks?")) return { run_id: run, ranks: model.ranks };
      if (path.endsWith("/report")) return { run_id: run, rank: 0, ...model.ranks[0].report };
      const answer = source.answer(path);
      return { ...answer, run_id: run, rows: answer.rows?.map(row => ({ ...row, run_id: run })) };
    });
    const { shell, main } = await page.open({ view: "ranks", run }, { polls: false });
    await ready(page, main);
    assert.ok(shell.shown().live);
    assert.equal(main.querySelector(".rank-judged").textContent, "—");
    await atFixedClock(Date.now() + 600001, async () => {
      await shell.refresh();
      await ready(page, main);
      assert.equal(shell.shown().live, false);
    });
    model.status.replica = { covers: { 0: [11, 4] }, training_parts: { 0: 1 } };
    delete model.ranks[0].report.behind;
    delete model.ranks[0].report.history_changed;
    await shell.refresh();
    await ready(page, main);
    assert.equal(main.querySelector(".rank-judged").textContent, "4");
    assert.equal(shell.shown().live, false);
  }),

  "busy rank detail retries with backoff, preserves dated compatible evidence and revokes it on restart": onOpenPage(async page => {
    const timers = page.hold();
    const model = snapshot([0, 1]);
    const run = model.status.run_id;
    const source = launch(model);
    let busy = false;
    page.serve(path => {
      if (path.endsWith("/status")) return model.status;
      if (path.endsWith("/" + run)) return { run_id: run, state: "active" };
      if (path.includes("/ranks?")) return { run_id: run, ranks: model.ranks };
      if (busy && path.includes("/rows?")) return BUSY;
      return source.answer(path) ?? NONE;
    });
    const { main, shell } = await page.open({ view: "ranks", run }, { random: () => 0 });
    await ready(page, main);
    main.querySelector(".rank-action").focus();
    busy = true;
    await timers.fire();
    await ready(page, main);
    assert.equal(shell.shown().failures, 1);
    assert.equal(document.activeElement.getAttribute("id"), "rank-0");
    assert.ok(main.querySelector(".rank-evidence [data-stale-at]"));
    assert.equal(main.querySelector(".rank-action"), null);
    assert.equal(main.querySelector(".step-num").textContent, "—");
    const delay = Number(timers.waits());
    assert.ok(delay > 0);
    model.ranks[1].attempt = model.status.ranks[1].attempt = 90;
    await timers.fire();
    await ready(page, main);
    assert.equal(shell.shown().failures, 2);
    assert.ok(Number(timers.waits()) > delay);
    assert.equal(main.querySelector(".rank-evidence [data-stale-at]"), null);
    busy = false;
    await timers.fire();
    await ready(page, main);
    assert.equal(shell.shown().failures, 0);
    assert.ok(main.querySelector(".rank-action"));
  }),

  "startup lists expected but unobserved peers separately from missing ranks": onOpenPage(async page => {
    const run = "launch-grace";
    const reply = runAnswers(run, { ranks: [0, 1, 3], status: { world_size: 6, start_seconds: 30, missing_ranks: [] } });
    page.serve(reply);
    const { main, shell } = await page.open({ view: "ranks", run }, { polls: false });
    const peers = selector => Array.from(main.querySelectorAll(selector), cell => cell.parentNode.children[0].textContent);
    assert.deepEqual(peers(".rank-unobserved"), ["rank 2", "rank 4", "rank 5"]);
    assert.deepEqual(peers(".rank-missing"), []);
    assert.doesNotMatch(main.querySelector("h1").textContent, /3 of 3 ranks are live/i);
    page.serve(runAnswers(run, { ranks: [0, 1, 3], status: { world_size: 6, missing_ranks: [2, 4, 5] } }));
    await shell.refresh();
    assert.deepEqual(peers(".rank-unobserved"), []);
    assert.deepEqual(peers(".rank-missing"), ["rank 2", "rank 4", "rank 5"]);
  }),

  "a peer pin follows its exact update into Curves and back to the same rank": onOpenPage(async page => {
    const model = snapshot([1, 0]);
    const source = launch(model);
    const run = model.status.run_id;
    page.serve(path => {
      if (path.endsWith("/status")) return model.status;
      if (path.endsWith("/" + run)) return { run_id: run, state: "active", world_size: 2, last_step: 1, ranks: model.ranks };
      if (path.includes("/ranks?")) return { run_id: run, ranks: model.ranks };
      if (path.endsWith("/incidents")) return { run_id: run, incidents: [] };
      return source.answer(path) ?? NONE;
    });
    const { main, shell } = await page.open({ view: "ranks", run }, { polls: false });
    const pin = () => shell.shown().ctx.inspect.current().pin;
    const switchTo = async rank => {
      await ready(page, main);
      await main.querySelectorAll(".rank-row")[rank + 1].querySelector("button").listeners.click[0]();
      assert.equal(pin().rank, rank);
      assert.equal(pin().sample.step, "0");
    };
    await switchTo(1);
    await switchTo(0);
    await shell.show({ view: "curves", run });
    const input = () => main.querySelector(".step-controls input");
    await page.until(() => input() && input().disabled === false, () => main.textContent.slice(0, 1300));
    assert.equal(input().value, "0");
    assert.equal(pin().origin.rank, 1);
    assert.ok(!pin().stale);
    await shell.show({ view: "ranks", run });
    assert.equal(pin().rank, 0);
    assert.equal(pin().sample.step, "0");
    await switchTo(1);
  }),

  "a comparison spanning two rank pages is withdrawn when a same-step part changes": onOpenPage(async page => {
    const model = snapshot(Array(101).fill(1));
    const run = model.status.run_id;
    model.status.world_size = 101;
    const source = launch(model);
    source.catalog.items = [];
    const replica = judge(model, source);
    replica.steps = [{ step: 1, group: [0, 100], launch: "round", coverage: "complete", fingerprints: "agree" }];
    page.serve(path => {
      if (path.endsWith("/status")) return model.status;
      if (path.endsWith("/" + run)) return { run_id: run, state: "active" };
      if (path.includes("/ranks?")) return path.includes("page_token") ?
        { run_id: run, ranks: model.ranks.slice(100) } : { run_id: run, ranks: model.ranks.slice(0, 100), next_page_token: "tail" };
      return source.answer(path) ?? NONE;
    });
    const { main, shell } = await page.open({ view: "ranks", run }, { polls: false });
    const agreement = () => Array.from(main.querySelectorAll(".rank-evidence tbody tr")).some(
      row => row.textContent.includes("0, 100") && row.textContent.includes("Fingerprints agree"));
    await ready(page, main);
    assert.equal(agreement(), false);
    const more = main.querySelector(".more");
    more.focus();
    await more.listeners.click[0]();
    await ready(page, main);
    assert.equal(agreement(), true);
    assert.equal(document.activeElement.getAttribute("id"), "rank-100");
    await shell.refresh();
    await ready(page, main);
    assert.equal(agreement(), true);
    replica.training_parts[0]++;
    await shell.refresh();
    assert.equal(agreement(), false);
    await ready(page, main);
    assert.equal(agreement(), false);
  }),
};
