import assert from "node:assert/strict";
import { installFakeDom } from "./fake-dom.mjs";

export const tests = {
  async "setup shows omitted and incomparable totals before disclosure and keeps origin values as text"() {
    installFakeDom();
    const { setupHistory } = await import("../../ui/js/views/recovery.js");
    const history = setupHistory({
      incomplete: true, reason: "read_error", omitted: ["7 omitted"],
      starts: [{ attempt: "3", scope: "rank 0", omitted: [], fields: [
        { name: "adapter", state: "refused", value: "<img>", basis: "declared", reason: "missing source" },
      ] }],
      comparisons: [{ before: "9", after: "3", changed: 0, same: 0, notComparable: 1,
        fields: [{ name: "seed", before: "redacted", after: "redacted", result: "not_comparable" }] }],
    });
    assert.match(history.textContent, /7 omitted/);
    assert.match(history.textContent, /read_error/);
    assert.match(history.querySelector("summary").textContent, /9.*3.*1 incomparable/);
    assert.match(history.textContent, /refused.*<img>.*declared.*missing source/);
    assert.equal(history.querySelector("img"), null);
  },
};

tests["same-step saves retain their event identity and displaced load comparisons through keyboard navigation"] = async () => {
  installFakeDom();
  const { timeline } = await import("../../ui/js/views/recovery.js");
  const { inspection } = await import("../../ui/js/selection.js");
  const inspect = inspection({}, { current: () => true });
  const rows = ["13", "11", "12"].map((id, i) => {
    const key = "checkpoint/0/2/" + id;
    return {
      key, eventId: id, rank: 0, attempt: "2", ordinal: String(i), kind: i === 2 ? "load" : "save",
      position: "After step 4", savedPosition: i === 2 ? "Before first" : "", attached: "9",
      displaced: i === 2, receipt: i === 2 ? "" : "completed", link: i === 2 ? "unknown" : "",
      parentKey: null, candidates: [], details: [], components: i === 2 ? [
        { name: "cursor", slot: "a", saved: "42", loaded: "missing", post: "refused", result: "unverified", details: [] },
      ] : [],
      target: { run: "r", rank: 0, occurrence: key, sample: { step: "9", attempt: "2", occurrence: true } },
    };
  });
  const evidence = { run: "r", rows, spans: [], gaps: [], complete: true };
  const view = timeline(evidence, inspect);
  const events = view.element.querySelectorAll(".history-point");
  events[0].listeners.click[0]();
  assert.equal(inspect.current().pin.occurrence, rows[0].key);
  const picks = view.element.querySelectorAll("button.event-pick");
  picks[1].listeners.click[0]();
  assert.equal(inspect.current().pin.occurrence, "checkpoint/0/2/11");
  assert.equal(picks[1].getAttribute("aria-pressed"), "true");
  picks[0].listeners.pointerenter[0]();
  assert.equal(inspect.current().pin.occurrence, "checkpoint/0/2/11");
  view.element.querySelector(".next-event").listeners.click[0]();
  assert.equal(inspect.current().pin.occurrence, "checkpoint/0/2/12");
  assert.match(view.element.textContent, /Before first/);
  assert.match(view.element.textContent, /cursor.*42.*missing.*refused.*unverified/);
  assert.equal(view.element.querySelector(".next-event").disabled, true);
  view.release();
  const lost = timeline({ ...evidence, rows: rows.slice(0, 2) }, inspect);
  assert.match(lost.element.textContent, /unavailable/);
  assert.equal(inspect.current().pin.occurrence, "checkpoint/0/2/12");
  lost.release();
};

tests["closed checkpoint history does no work, failed reads keep dated evidence and release stale buttons"] = async () => {
  installFakeDom();
  const { recoveryPanel } = await import("../../ui/js/views/recovery.js");
  const { inspection } = await import("../../ui/js/selection.js");
  const ctx = { place: {}, current: () => true, random: () => 0, onTeardown() {} };
  ctx.inspect = inspection({}, ctx);
  let calls = 0;
  let fail = false;
  const request = async () => {
    calls++;
    if (fail) throw new Error("private");
    return { run_id: "r", generation: "a".repeat(32), spans: [], spans_omitted: 0, setup_state: "not_checked",
      setup: null, scan_complete: true, scan_in_progress: false, missing_ranges: [], missing_omitted: 0,
      items: [], next_page_token: null };
  };
  const initial = recoveryPanel("r", ctx, request);
  assert.equal(initial.element.open, true);
  await initial.refresh();
  assert.equal(calls, 1);
  calls = 0;
  initial.close();
  ctx.place.recovery = false;
  const panel = recoveryPanel("r", ctx, request);
  await panel.refresh();
  assert.equal(calls, 0);
  panel.element.open = true;
  await panel.element.listeners.toggle[0]();
  assert.equal(calls, 1);
  assert.match(panel.element.textContent, /No save or load/);
  fail = true;
  await panel.refresh();
  assert.match(panel.element.textContent, /Earlier results from .*UTC/);
  assert.doesNotMatch(panel.element.textContent, /private/);
  assert.ok(panel.element.querySelector("[inert]"));
  fail = false;
  await panel.element.querySelectorAll("button")[1].listeners.click[0]();
  assert.equal(panel.element.querySelector("[inert]"), null);
};

tests["keyboard navigation follows the exact event beyond the first hundred rows and keeps focus"] = async () => {
  installFakeDom();
  const { timeline } = await import("../../ui/js/views/recovery.js");
  const { inspection } = await import("../../ui/js/selection.js");
  const inspect = inspection({}, { current: () => true });
  const rows = Array.from({ length: 102 }, (_, i) => {
    const key = "checkpoint/0/3/" + i;
    return { key, eventId: String(i), rank: 0, attempt: "3", ordinal: String(i), kind: "save",
      position: "Before first", savedPosition: "", attached: "0", displaced: false, receipt: "pending",
      link: "", parentKey: null, candidates: [], details: [], components: [],
      target: { run: "r", rank: 0, occurrence: key, sample: { step: "0", attempt: "3", occurrence: true } } };
  });
  const view = timeline({ run: "r", rows, spans: [], gaps: [], complete: true }, inspect);
  const picks = view.element.querySelectorAll("button.event-pick");
  assert.equal(picks.length, 100);
  picks[99].listeners.keydown[0]({ key: "ArrowDown", preventDefault() {}, stopPropagation() {} });
  assert.equal(inspect.current().pin.occurrence, "checkpoint/0/3/100");
  assert.equal(document.activeElement.textContent, "Save 100");
  assert.equal(view.element.querySelectorAll("button.event-pick").length, 2);
  const marker = view.element.querySelector(".history-point");
  marker.listeners.keydown[0]({key:"ArrowLeft",preventDefault(){},stopPropagation(){}});
  assert.equal(document.activeElement, view.element.querySelectorAll(".history-point")[99]);
  document.activeElement.listeners.keydown[0]({key:"ArrowRight",preventDefault(){},stopPropagation(){}});
  assert.equal(document.activeElement, view.element.querySelector(".history-point"));
  view.release();
  const restored = timeline({ run: "r", rows, spans: [], gaps: [], complete: true }, inspect, "rail/" + rows[99].key);
  assert.equal(restored.element.querySelectorAll(".history-point")[99].getAttribute("data-event"), "rail/" + rows[99].key);
  restored.release();
  view.element.querySelectorAll("button.event-pick")[1].listeners.click[0]();
  assert.equal(inspect.current().pin.occurrence, "checkpoint/0/3/100");
};

tests["a newer setup generation preserves the focused origin disclosure by attempt"] = async () => {
  installFakeDom();
  const { recoveryPanel } = await import("../../ui/js/views/recovery.js");
  let revision = 1;
  const request = async () => ({
    run_id: "r", generation: String(revision).repeat(32), spans: [], spans_omitted: 0,
    setup_state: "not_checked", setup: null, scan_complete: true, scan_in_progress: false,
    missing_ranges: [], missing_omitted: 0, items: [], next_page_token: null,
  });
  const panel = recoveryPanel("r", { place: {}, current: () => true, onTeardown() {} }, request,
    () => ({ reason: "", incomplete: false, comparisons: [], omitted: [],
      starts: (revision === 1 ? ["8"] : ["2", "8"]).map(attempt => ({
        attempt, scope: "rank 0", fields: [], omitted: [],
      })) }));
  await panel.open();
  panel.drawer.querySelector("details").open = true;
  panel.drawer.querySelector("summary").focus();
  revision++;
  await panel.refresh();
  assert.ok(panel.drawer.querySelectorAll("details")[1].open);
  assert.equal(document.activeElement, panel.drawer.querySelectorAll("summary")[1]);
  panel.close();
};

tests["a closed checkpoint window cannot publish its queued hover into another selection"] = async () => {
  installFakeDom();
  const { timeline } = await import("../../ui/js/views/recovery.js");
  const { inspection } = await import("../../ui/js/selection.js");
  let frame;
  const inspect = inspection({}, { current: () => true }, {
    requestAnimationFrame(callback) { frame = callback; return 1; },
    cancelAnimationFrame() { frame = undefined; },
  });
  const key = "checkpoint/0/9/3";
  const target = { run: "r", rank: 0, occurrence: key, generation: "a", id: "events", history: "historical",
    sample: { step: "4", attempt: "9", occurrence: true } };
  const row = { key, eventId: "3", rank: 0, attempt: "9", ordinal: "0", kind: "save",
    position: "After step 4", savedPosition: "", attached: "4", displaced: false, receipt: "completed",
    link: "", parentKey: null, candidates: [], details: [], components: [], target };
  const view = timeline({ run: "r", generation: "a", rows: [row], spans: [], gaps: [], complete: true }, inspect);
  view.element.querySelector(".event-pick").listeners.pointerenter[0]();
  assert.ok(frame);
  view.release();
  frame?.();
  assert.ok(!inspect.current().preview);
};

tests["automatic history refreshes respect retry advice, back off independently and reset after success"] = async () => {
  installFakeDom();
  const { recoveryPanel } = await import("../../ui/js/views/recovery.js");
  const { inspection } = await import("../../ui/js/selection.js");
  const { ReadFailure } = await import("../../ui/js/api.js");
  const { atFixedClock } = await import("./fake-dom.mjs");
  const ctx = { place: {}, current: () => true, random: () => 0.4, onTeardown() {} };
  ctx.inspect = inspection({}, ctx);
  let calls = 0;
  const request = async () => {
    calls++;
    if (calls !== 3) throw Object.assign(new ReadFailure("measurements", 503, "busy"), { retryAfter: calls === 1 ? 18000 : 0 });
    return { run_id: "r", generation: "a".repeat(32), spans: [], spans_omitted: 0, setup_state: "not_checked",
      setup: null, scan_complete: true, scan_in_progress: false, missing_ranges: [], missing_omitted: 0,
      items: [], next_page_token: null };
  };
  for (const setup of [undefined, () => ({ reason: "not_checked", starts: [], comparisons: [], omitted: [], manifest: null })]) {
    calls = 0;
    const panel = recoveryPanel("r", ctx, request, setup);
    await atFixedClock(1000, panel.open);
    for (const [time, expected] of [[6000, 1], [18999, 1], [19000, 2], [29999, 2], [30000, 3],
      [35000, 4], [40499, 4], [40500, 5]]) {
      await atFixedClock(time, panel.refresh);
      assert.equal(calls, expected);
    }
    panel.close();
  }
};

tests["setup refresh replaces origin, omission ledger and setting comparisons as one generation"] = async () => {
  installFakeDom();
  const { recoveryPanel } = await import("../../ui/js/views/recovery.js");
  const ctx = { place: {}, current: () => true, random: () => 0, onTeardown() {} };
  let version = 1;
  const panel = recoveryPanel("r", ctx, async () => ({
    run_id: "r", generation: String(version).repeat(32), spans: [], spans_omitted: 0, setup_state: "available",
    setup: { run_id: "r", sdk_version: "0.1." + version, omissions_and_redactions: { counts: { setup_fields_omitted: 4 + version } } },
    scan_complete: true, scan_in_progress: false, missing_ranges: [], missing_omitted: 0, items: [], next_page_token: null,
  }), catalog => ({ manifest: catalog.setup, omitted: [], comparisons: [], reason: "",
    starts: [{ scope: "rank 0", attempt: String(version), omitted: [], fields: [] }] }));
  await panel.open();
  assert.match(panel.drawer.textContent, /0\.1\.1/);
  assert.match(panel.drawer.textContent, /5 setup entries/);
  version++;
  await panel.refresh();
  assert.match(panel.drawer.textContent, /Attempt 2/);
  assert.match(panel.drawer.textContent, /0\.1\.2/);
  assert.equal(panel.drawer.textContent.split("6 setup entries").length, 2);
  assert.doesNotMatch(panel.drawer.textContent, /5 setup entries|0\.1\.1/);
  panel.close();
};

tests["long comparable setup values expand separately while withheld fields cannot expand"] = async () => {
  installFakeDom();
  const { setupHistory } = await import("../../ui/js/views/recovery.js");
  const prefix = "a".repeat(159);
  const history = setupHistory({
    reason: "", omitted: [], incomplete: false, manifest: null,
    starts: [{ scope: "rank 0", attempt: "8", omitted: [], fields: [
      { name: "reader.gradient", state: "refused", value: prefix + "…", expanded: prefix + "7", reason: "custom", basis: "" },
      { name: "tokenizer", state: "redacted", value: "—", reason: "unavailable", basis: "" },
    ] }],
    comparisons: [{ before: "9", after: "8", same: 0, changed: 1, notComparable: 0, fields: [
      { name: "packages", before: prefix + "…", after: prefix + "…", beforeExpanded: prefix + "5",
        afterExpanded: prefix + "6", result: "changed" },
    ] }],
  });
  const expansions = history.querySelectorAll("td details");
  assert.equal(expansions.length, 3);
  for (const [i, end] of ["5", "6", "7"].entries()) {
    const fold = expansions[i];
    assert.equal(fold.querySelector("summary").textContent, prefix + "…");
    assert.ok(fold.textContent.endsWith(prefix + end));
  }
};

tests["a lagging live report does not hide a remapped historical parent on a rank outside the active group"] = async () => {
  installFakeDom();
  const { timeline } = await import("../../ui/js/views/recovery.js");
  const { inspection } = await import("../../ui/js/selection.js");
  const inspect = inspection({}, { current: () => true });
  const row = (rank, kind, attempt, id) => {
    const key = "checkpoint/" + rank + "/" + attempt + "/" + id;
    return { key, rank, attempt, ordinal: "1", eventId: id, kind, attached: "4", displaced: false,
      position: "After step 3", savedPosition: "", receipt: "", link: "", parentKey: null,
      candidates: [], details: [], components: [], target: {
        run: "r", rank, generation: "a", id, history: "historical", occurrence: key,
        sample: { step: "4", attempt, occurrence: true, ordinal: "2" },
      } };
  };
  const save = row(1, "save", "11", "2");
  const load = row(0, "load", "8", "4");
  load.parentKey = save.key;
  load.link = "confirmed";
  const snapshot = { runId: "r", stepsChanged: true, ranks: [{ rank: 0, attempt: 8, last_step: 4 }] };
  inspect.observe(snapshot);
  const view = timeline({ run: "r", generation: "a", rows: [load, save], spans: [], gaps: [], complete: true }, inspect);
  view.element.querySelector("button.event-pick").listeners.click[0]();
  assert.equal(inspect.current().pin?.occurrence, load.key);
  view.element.querySelector(".checkpoint-detail button").listeners.click[0]();
  assert.equal(inspect.current().pin.occurrence, save.key);
  inspect.observe(snapshot);
  assert.ok(!inspect.current().pin.stale);
  view.release();
  assert.ok(inspect.current().pin.stale);
};

tests["a restored checkpoint rail keeps its scroll and reveals the focused event after positions change"] = async () => {
  installFakeDom();
  const { recoveryPanel } = await import("../../ui/js/views/recovery.js");
  const {element} = await import("./fake-dom.mjs");
  const panel = recoveryPanel("r",{ place:{}, current:()=>true, onTeardown() {} });
  const rail = element("div");
  rail.classList.add("history-rail");
  rail.setAttribute("aria-label","Events");
  rail.scrollLeft = 220;
  panel.element.append(rail);
  const pick = element("button");
  pick.classList.add("history-point");
  rail.append(pick);
  pick.focus();
  const restore = panel.keepPosition();
  rail.scrollLeft = 0;
  let revealed = false;
  pick.scrollIntoView = opts => { revealed = opts.inline === "nearest"; };
  restore();
  assert.equal(rail.scrollLeft,220);
  assert.ok(revealed);
};
