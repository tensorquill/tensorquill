import assert from "node:assert/strict";
import { deviceReadings, memoryPeers } from "../../ui/js/logic/devices.js";

function page(values, rank = 0, attempt = "7") {
  const descriptor = { name: "device_snapshot", family: "system", reader: "record", source: "record", attachment: "training",
    kind: "summary", version: 1, rank, attempt, status: "available", id: "test-" + rank + "-" + attempt };
  return { descriptor, generation: "generation", id: descriptor.id, mode: "rows", rank, history: "resolved",
    complete: true, missing_ranges: [], missing_omitted: 0, projection_omitted: 0, status: "available", resolution: "exact",
    items: values.map(({ step = "3", ...value }) =>
      ({ step, attempt, value, precision: "json", seq: null, ordinal: null, displaced: false, status: "available" })) };
}

const GiB = 2 ** 30;

export const tests = {
  "allocator share uses native split bytes at the same flush independently of capacity and slack"() {
    const cuda = { device: 1, backend: "native", allocated: GiB, reserved: 4 * GiB, inactive_split_bytes: GiB,
      peak_allocated: 2 * GiB, total: 8 * GiB, ooms: 0, alloc_retries: 1 };
    const measure = (fields) => deviceReadings([page([{ cuda: { ...cuda, ...fields } }])], true)[0].values;
    assert.deepEqual(measure({}), { allocated: 1, reserved: 4, inactive_split_bytes: 1, peak_allocated: 2,
      total: 8, slack: 3, split_pct: 25, allocated_pct: 12.5, reserved_pct: 50, ooms: 0, alloc_retries: 1 });
    for (const backend of [undefined, "cudaMallocAsync"]) {
      assert.equal(measure({ backend }).split_pct, null);
      assert.equal(measure({ backend }).inactive_split_bytes, null);
    }
    for (const total of [0, null]) {
      assert.equal(measure({ total }).reserved_pct, null);
      assert.equal(measure({ total }).split_pct, 25);
    }
    assert.equal(measure({ reserved: 0 }).split_pct, null);
    assert.equal(measure({ inactive_split_bytes: 0 }).split_pct, 0);
    assert.equal(measure({ inactive_split_bytes: 5 * GiB }).split_pct, null);
  },
  "NVML health stays dated with no invented limit, duration, energy or ECC change"() {
    const nvml = { read_at: 101, power_w: 150, power_limit_w: 300, temperature_c: 62, sm_clock_mhz: 2000,
      ecc_uncorrected: 2, ecc_corrected: 0, xid: [31], throttle: ["hw_thermal"] };
    const [first, failed] = deviceReadings([page([{ step_ts: 101.5, nvml }, { step: "5", nvml: { status: "timeout" } }])], true);
    assert.equal(first.observed, 101);
    assert.equal(first.age, 0.5);
    assert.equal(first.stale, true);
    assert.equal(first.values.temperature_c, 62);
    assert.equal(first.values.power_pct, 50);
    assert.equal(first.values.headroom_w, 150);
    assert.equal(first.values.ecc_uncorrected, 2);
    assert.deepEqual(first.xid, ["31"]);
    assert.deepEqual(first.flags, ["hw_thermal"]);
    assert.equal(first.values.hw_thermal_ms, undefined);
    assert.equal(first.values.energy_j, undefined);
    assert.equal(failed.status, "timeout");
    assert.deepEqual(failed.values, {});
    for (const power_limit_w of [null, 0, -1]) {
      const [row] = deviceReadings([page([{ nvml: { ...nvml, power_limit_w, xid: [] } }])], true);
      assert.equal(row.values.power_w, 150);
      assert.equal(row.values.power_pct, null);
      assert.equal(row.values.headroom_w, null);
      assert.equal(row.values.xid_count, 0);
    }
  },
  "peak comparisons only include source-checked peers in the report scope"() {
    const report = { scope: [0, 1, 2], coverage: { memory_inputs: [
      { rank: 0, state: "checked", reason: null, step: "3", attempt: "8", peak_allocated: String(3 * GiB) },
      { rank: 1, state: "checked", reason: null, step: "4", attempt: "9", peak_allocated: String(GiB) },
      { rank: 2, state: "unavailable", reason: "columns_not_read", step: null, attempt: null, peak_allocated: null },
    ] } };
    assert.deepEqual(memoryPeers(report), [
      { rank: 0, attempt: "8", step: "3", peak: 3, reason: null },
      { rank: 1, attempt: "9", step: "4", peak: 1, reason: null },
      { rank: 2, attempt: null, step: null, peak: null, reason: "columns_not_read" },
    ]);
    assert.deepEqual(memoryPeers({ ...report, scope: [0] }), []);
  },
};

function poll(n, counters = {}, observed_at = 100 + n) {
  return { step: String(n * 15), step_ts: observed_at + 0.5, activity: {
    device: "a".repeat(24), order: String(n), observed_at, gpu_busy_pct: 0, memory_activity_pct: 87,
    counters: { observed_at, poll_id: n, lifetime: 1, memory_clock_mhz: 1800,
      energy_mj: String(2n ** 55n + 1500n * BigInt(n)),
      throttle_ns: { sw_power_cap: String(2n ** 55n + 2000000n * BigInt(n)), hw_thermal: 0 },
      throttle_at_us: { sw_power_cap: observed_at * 1000000, hw_thermal: observed_at * 1000000 }, ...counters },
  } };
}
const deltas = (pages, complete = true) => deviceReadings(pages, complete)
  .filter(({ group, start }) => group === "counters" && start !== null)
  .map(({ rank, start, observed, values }) => [rank, start, observed, values.energy_j, values.sw_power_cap_ms, values.hw_thermal_ms]);

tests["consecutive lifetime counters keep exact integers and supply only supported energy and duration"] = () => {
  const [one, two] = [poll(1), poll(2)];
  const [busy, clock] = deviceReadings([page([one])], true);
  assert.equal(busy.values.gpu_busy_pct, 0);
  assert.equal(busy.values.memory_activity_pct, 87);
  assert.equal(clock.values.memory_clock_mhz, 1800);
  assert.equal(clock.start, null);
  assert.deepEqual(deltas([page([two, one])]), [[0,101,102,1.5,2,0]]);
  assert.deepEqual(deltas([page([one, two])], false), []);
  const denied = poll(2, { unavailable: { energy_mj: "denied" } });
  assert.deepEqual(deltas([page([one, denied])]), [[0,101,102,null,2,0]]);
  assert.deepEqual(deltas([page([one, poll(2, { energy_mj: 1 })])]), [[0,101,102,null,2,0]]);
  assert.deepEqual(deltas([page([one, poll(2, { throttle_at_us: { sw_power_cap: 1 } })])]), [[0,101,102,1.5,null,null]]);
  for (const broken of [{ lifetime: 2 }, { poll_id: 3 }, { poll_id: null }, { observed_at: 104 }, { observed_at: 100 }]) {
    assert.deepEqual(deltas([page([one, poll(2, broken)])]), []);
  }
};

tests["one observer keeps the shared device through two missed polls while independent cards keep separate baselines"] = () => {
  const first = page([poll(1), poll(2)]);
  const other = page([poll(1), poll(2, {}, 101.5), poll(3, {}, 104), poll(4, {}, 105), poll(5, {}, 106)], 1);
  assert.deepEqual(deltas([other, first]), [[0,101,102,1.5,2,0],[1,105,106,1.5,2,0]]);
  for (const row of other.items) row.value.activity.device = "b".repeat(24);
  assert.deepEqual(deltas([first, other]), [[0,101,102,1.5,2,0],[1,101,101.5,1.5,2,0],[1,104,105,1.5,2,0],[1,105,106,1.5,2,0]]);
  const missed = poll(2);
  delete missed.activity.counters;
  assert.deepEqual(deltas([page([poll(1), missed]), page([poll(4), poll(5), poll(6)], 1)]), [[1,105,106,1.5,2,0]]);
};

tests["replays, uncertain copies, competing clocks and rank restarts preserve independently confirmed intervals"] = () => {
  const a = poll(1), b = poll(2), c = poll(3);
  const history = (...values) => deltas([page(values)]);
  assert.deepEqual(history(a, b, { ...a, step: "31" }, { ...b, step: "32" }, c), [[0,101,102,1.5,2,0],[0,102,103,1.5,2,0]]);
  const conflict = poll(2, { energy_mj: 55 });
  for (const pair of [[b, conflict], [conflict, b]]) {
    assert.deepEqual(history(a, ...pair, c), [[0,101,102,null,2,0],[0,102,103,null,2,0]]);
  }
  for (const bad of [poll(2, { lifetime: undefined }), poll(2, { poll_id: undefined }), poll(2, { lifetime: 8 })]) {
    assert.deepEqual(history(a, b, bad, c), []);
    assert.deepEqual(history(a, bad, b, c), []);
  }
  assert.deepEqual(history(a, b, { ...poll(1, {}, 105), step: "32" }, { ...poll(2, {}, 106), step: "34" }), []);
  const resumed = page([{ ...poll(1, {}, 96), step: "46" }, { ...poll(2, {}, 97), step: "47" }], 0, "2");
  assert.deepEqual(deltas([resumed, page([a, b])]), [[0,101,102,1.5,2,0],[0,96,97,1.5,2,0]]);
  assert.deepEqual(deltas([page([a]), { ...page([b]), generation: "changed" }]), []);
  assert.deepEqual(history(a, { ...poll(2), activity: { ...poll(2).activity, order: "1" } }), []);
};

tests["a clock reversal breaks both sides until a new baseline passes the prior time frontier"] = () => {
  const rows = [poll(1), poll(2, { observed_at: 104 }), poll(3), poll(4), poll(5), poll(6)];
  assert.deepEqual(deltas([page(rows)]), [[0,105,106,1.5,2,0]]);
  const jump = deltas([page([poll(2, { energy_mj: 0 }), poll(3)])]);
  assert.equal(jump[0][3], 36028797018968.47);
};

tests["foreign, malformed, omitted or displaced data cannot supply counter continuity or unapproved labels"] = () => {
  const one = page([poll(1)]), two = page([poll(2)]);
  for (const override of [{ missing_ranges: [{ domain: "step" }] }, { history: "historical" },
    { thinned: true }, { projection_omitted: 1 }, { complete: false }]) {
    assert.deepEqual(deltas([one, { ...two, ...override }]), []);
  }
  const bad = poll(2);
  bad.activity.device = "GPU-private";
  assert.deepEqual(deltas([one, page([bad])]), []);
  for (const value of [{ cuda: { backend: "private" } }, { nvml: { status: "private" } },
    { nvml: { throttle: ["private"], xid: ["private"] } }, { activity: { unavailable: { gpu_busy_pct: "private" } } }]) {
    assert.equal(JSON.stringify(deviceReadings([page([value])], true)).includes("private"), false);
  }
  for (const malformed of [null, [], { ...poll(2), activity: { status: "unsupported_version" } }]) {
    const unread = page([poll(2)]);
    unread.items[0].value = malformed;
    assert.deepEqual(deltas([one, unread, two]), []);
  }
  const displaced = page([poll(2)]);
  displaced.items[0].displaced = true;
  assert.deepEqual(deltas([one, displaced]), []);
};

tests["a permission failure keeps independent fields and a pending flush is not a second measurement"] = () => {
  const a = poll(1), b = poll(2);
  delete b.activity.gpu_busy_pct;
  b.activity.unavailable = { gpu_busy_pct: "denied" };
  const pages = [page([a, { step: "20", activity: { status: "pending" } }, b])];
  const activity = deviceReadings(pages, true).filter((r) => r.group === "activity");
  assert.deepEqual(activity.map((r) => r.status), [null, "pending", "partial"]);
  assert.equal(activity[2].reasons.gpu_busy_pct, "denied");
  assert.equal(activity[2].values.gpu_busy_pct, null);
  assert.equal(activity[2].values.memory_activity_pct, 87);
  assert.deepEqual(deltas(pages), [[0,101,102,1.5,2,0]]);
  const noHealth = deviceReadings([page([{ nvml: { read_at: 101, power_w: 20 } },
    { step: "4", nvml: { read_at: 102, power_w: 30, unavailable: { xid: "unsupported" } } }])], true);
  assert.equal(noHealth[0].stale, false);
  const delayed = deviceReadings([page([{ nvml: { read_at: 102, temperature_c: 62 }, step_ts: 101 }])], true);
  assert.equal(delayed[0].age, -1);
};

tests["two missed polls date the last measurement without filling the pending attachment"] = () => {
  const first = poll(1);
  const wait = (step_ts) => deviceReadings([page([first, { step: "16", step_ts, activity: { status: "pending" } }])], true);
  assert.deepEqual(wait(102.999).map((r) => r.stale), [false, false, false]);
  const missed = wait(103);
  assert.deepEqual(missed.map((r) => r.stale), [true, true, false]);
  assert.equal(missed[0].observed, 101);
  assert.equal(missed[2].observed, null);
  assert.deepEqual(missed[2].values, {});
};

tests["a stalled worker retains its completed health observations, event and independent failures"] = () => {
  const nvml = { status: "unavailable", read_at: 101.5, temperature_c: 71, ecc_uncorrected: 4, xid: [79],
    unavailable: { power_w: "unsupported", throttle: "denied" } };
  const activity = { device: "a".repeat(24), order: "1", observed_at: 102,
    unavailable: { gpu_busy_pct: "timeout", memory_activity_pct: "timeout" } };
  const [prior, health, pair, counters] = deviceReadings([page([{ step: "1", nvml: { read_at: 100, ecc_uncorrected: 4 } },
    { step: "2", step_ts: 102, nvml, activity }])], true);
  assert.equal(prior.stale, true);
  assert.equal(health.status, "partial");
  assert.equal(health.reasons.worker, "unavailable");
  assert.equal(health.values.temperature_c, 71);
  assert.equal(health.observed, 101.5);
  assert.equal(health.age, 0.5);
  assert.deepEqual(health.xid, ["79"]);
  assert.equal(health.values.xid_count, 1);
  assert.equal(health.values.ecc_uncorrected, 4);
  assert.equal(health.reasons.power_w, "unsupported");
  assert.equal(health.reasons.throttle_count, "denied");
  assert.equal(health.flags, null);
  assert.equal(pair.status, "timeout");
  assert.equal(counters.status, "unavailable");
  const [denied] = deviceReadings([page([{ nvml: { unavailable: { xid: "denied" } } }])], true);
  assert.equal(denied.status, "denied");
  assert.equal(denied.reasons.xid_count, "denied");
  assert.equal(denied.xid, null);
};

tests["writer order drives intervals through delayed attachments without sorting away real reversals"] = () => {
  const first = { ...poll(1), step: "30" };
  const second = { ...poll(2), step: "15" };
  for (const pair of [[first, second], [second, first]]) {
    const points = deviceReadings([page(pair)], true).filter((row) => row.group === "counters");
    assert.deepEqual(points.map((row) => [row.step, row.observed, row.values.energy_j]),
      [["15",102,1.5],["30",101,null]]);
    assert.deepEqual(deltas([page(pair), page([poll(1), poll(2)], 1)]), [[0,101,102,1.5,2,0]]);
    assert.deepEqual(deltas([page(pair)], false), []);
  }
  for (const changes of [{ observed_at: 99 }, { poll_id: 1 }, { poll_id: 3 }, { lifetime: 2 }]) {
    assert.deepEqual(deltas([page([first, { ...poll(2, changes), step: "15" }])]), []);
  }
  const delayed = [poll(3), poll(1), poll(2)].map((row, i) => ({ ...row, step: String(i + 1) }));
  assert.deepEqual(deltas([page(delayed)]), [[0,102,103,1.5,2,0],[0,101,102,1.5,2,0]]);
  delete delayed[2].activity.counters;
  assert.deepEqual(deltas([page(delayed)]), []);
};

tests["advancing clocks and poll IDs cannot certify a prefix disputed by writer order"] = () => {
  const ordered = Array.from({ length: 5 }, (_, n) => poll(n + 1));
  for (const row of ordered) row.activity.order = String(Number(row.activity.order) * 3);
  ordered[2].activity.order = "1";
  assert.deepEqual(deltas([page(ordered)]), [[0,104,105,1.5,2,0]]);
  // The same reversal after an independently supported prefix leaves that prefix intact.
  const prefix = [1,2,5,3,4,6,7].map((id, index) => ({ ...poll(id), step: String(90 - index) }));
  for (const [index, row] of prefix.entries()) row.activity.order = String(index + 1);
  assert.deepEqual(deltas([page(prefix)]), [[0,106,107,1.5,2,0],[0,101,102,1.5,2,0]]);
};

tests["a marker is pending only before the first poll and cannot erase a terminal pair refusal"] = () => {
  const marker = (step) => ({ step, step_ts: 103, activity: { status: "no_sample" } });
  const rows = (items, complete = true) => deviceReadings([page(items)], complete).filter((r) => r.group === "activity");
  assert.equal(rows([marker("0")])[0].status, "pending");
  assert.equal(rows([marker("0")], false)[0].status, "no_sample");
  assert.equal(rows([poll(1), marker("30")])[1].status, "no_sample");
  for (const cause of ["denied", "unsupported", "driver_error", "timeout"]) {
    const first = poll(1), second = poll(2);
    for (const input of [first, second]) {
      delete input.activity.gpu_busy_pct;
      delete input.activity.memory_activity_pct;
    }
    first.activity.unavailable = { gpu_busy_pct: cause, memory_activity_pct: cause };
    const items = [first, second, marker("45")];
    const terminal = cause === "denied" || cause === "unsupported";
    const readings = rows(items);
    assert.deepEqual(readings.map((r) => r.status), [cause, terminal ? cause : "no_sample", terminal ? cause : "no_sample"]);
    assert.equal(readings[1].observed, null);
    assert.equal(readings[2].observed, null);
    assert.deepEqual(deltas([page(items)]), [[0,101,102,1.5,2,0]]);
    assert.equal(rows([first, poll(2), marker("45")])[2].status, "no_sample");
  }
};

tests["coordination warnings retain returned values and each group requires its own evidence"] = () => {
  const first = poll(1), second = poll(2);
  first.activity.unavailable = { coordination: "denied" };
  const [row, counters] = deviceReadings([page([first, second])], true);
  assert.equal(row.status, "partial");
  assert.equal(row.reasons.coordination, "denied");
  assert.equal(row.values.gpu_busy_pct, 0);
  assert.equal(counters.status, null);
  assert.equal(counters.reasons.coordination, undefined);
  assert.deepEqual(deltas([page([first, second])]), [[0,101,102,1.5,2,0]]);
  const snapshot = poll(1, { memory_clock_mhz: undefined });
  delete snapshot.activity.gpu_busy_pct;
  delete snapshot.activity.memory_activity_pct;
  const unsupported = deviceReadings([page([{ ...snapshot, cuda: {}, nvml: { read_at: 101 } }])], true);
  assert.deepEqual(unsupported.map((r) => r.status), ["unsupported", "unavailable", "no_sample", "no_interval"]);
};

tests["conflicting delayed copies dispute both adjacent intervals, even if split across pages"] = () => {
  const first = { ...poll(1), step: "45" }, last = { ...poll(3), step: "15" };
  for (const reverse of [false, true]) {
    const pair = [poll(2), poll(2, { energy_mj: 7 })];
    const read = () => deltas([page([last, pair[Number(reverse)]]), page([pair[Number(!reverse)], first])]);
    assert.deepEqual(read(), [[0,102,103,null,2,0], [0,101,102,null,2,0]]);
    delete pair[1].activity.counters.lifetime;
    assert.deepEqual(read(), []);
    delete pair[1].activity.counters;
    assert.deepEqual(read(), []);
  }
};

tests["delayed counter-only observations inherit only an earlier terminal refusal from the same writer"] = () => {
  const first = { ...poll(1), step: "30" }, second = { ...poll(2), step: "15" };
  for (const row of [first, second]) {
    delete row.activity.gpu_busy_pct;
    delete row.activity.memory_activity_pct;
  }
  const cause = { gpu_busy_pct: "denied", memory_activity_pct: "denied" };
  const activity = () => deviceReadings([page([first, second])], true).filter((row) => row.group === "activity");
  first.activity.unavailable = cause;
  assert.equal(activity()[0].status, "denied");
  second.activity.device = "e".repeat(24);
  assert.equal(activity()[0].status, "no_sample");
  second.activity.device = first.activity.device;
  delete first.activity.unavailable;
  second.activity.unavailable = cause;
  assert.equal(activity()[1].status, "no_sample");
};

tests["a reversing writer clock cannot be sorted into a later pair before it recovers"] = () => {
  const rows = [101,110,102,103,104,111,112].map((at, i) => ({ ...poll(i + 1, {}, at), step: String(60 - i) }));
  assert.deepEqual(deltas([page(rows)]), [[0,111,112,1.5,2,0]]);
};

tests["disputed poll order cannot be repaired by the attachment positions of the same observations"] = () => {
  for (const steps of [[15,45,30], [30,15,45], [45,30,15], [15,30,45], [30,45,15], [45,15,30]]) {
    const rows = [1,3,2,4,5].map((poll_id, i) => ({
      ...poll(i + 1, { poll_id }), step: String(steps[i] ?? (i + 1) * 15),
    }));
    assert.deepEqual(deltas([page(rows)]), [[0,104,105,1.5,2,0]]);
    assert.deepEqual(deltas([page(rows.slice(1)), page(rows.slice(0,1))]), [[0,104,105,1.5,2,0]]);
  }
};

tests["a simultaneous clock and poll reversal cannot skip an intervening writer observation"] = () => {
  for (const steps of [[15,45,30], [30,15,45], [45,30,15], [15,30,45], [30,45,15], [45,15,30]]) {
    const rows = [1,3,2,4,5].map((poll_id, i) => ({
      ...poll(i + 1, { poll_id }, 100 + poll_id), step: String(steps[i] ?? (i + 1) * 15),
    }));
    assert.deepEqual(deltas([page(rows)]), [[0,104,105,1.5,2,0]]);
  }
};

tests["failures and recoveries date the previous observation in writer order, independent of attachment"] = () => {
  for (const steps of [[15,30,45], [30,15,45], [45,30,15], [45,15,30]]) {
    const values = steps.map((step, index) => {
      const sample = poll(index + 1);
      return { ...sample, step: String(step), nvml: { read_at: 101 + index, temperature_c: 71 } };
    });
    const failed = values[1];
    failed.nvml = { read_at: 102, status: "timeout" };
    delete failed.activity.gpu_busy_pct;
    delete failed.activity.memory_activity_pct;
    failed.activity.unavailable = { gpu_busy_pct: "timeout", memory_activity_pct: "timeout" };
    failed.activity.counters = { observed_at: 102, unavailable: { memory_clock_mhz: "timeout" } };
    const rows = deviceReadings([page(values.slice(1)), page(values.slice(0,1))], true);
    for (const group of ["activity","health","counters"]) {
      const readings = rows.filter((row) => row.group === group);
      assert.deepEqual(readings.map((row) => row.step), ["15","30","45"]);
      const byTime = readings.toSorted((a,b) => a.observed - b.observed);
      assert.deepEqual(byTime.map((row) => row.stale), [true,false,false]);
      assert.equal(byTime[1].status, "timeout");
      assert.equal(byTime[2].status, null);
    }
  }
};

tests["a reused identity cannot renew a lease or bridge its disputed observation time"] = () => {
  const replay = { ...poll(1, {}, 102.5), step: "60" };
  const rows = [poll(1), poll(2), replay, poll(3), poll(4)];
  for (const sequence of [rows, rows.toReversed()]) {
    assert.deepEqual(deltas([page(sequence)]), [[0,103,104,1.5,2,0]]);
  }
};

tests["empty flushes date only previous observations and keep refusals within the same attempt"] = () => {
  const first = { ...poll(1), step: "90" }, recovery = { ...poll(2, {}, 104), step: "15" };
  delete first.activity.gpu_busy_pct;
  delete first.activity.memory_activity_pct;
  first.activity.unavailable = { gpu_busy_pct: "denied", memory_activity_pct: "denied" };
  const marker = (step, step_ts) => ({ step, step_ts, activity: { status: "no_sample" } });
  const rows = deviceReadings([page([marker("45", 103), first]), page([recovery, marker("75", 105), marker("30", 100)]),
    page([marker("105", 106)], 0, "8")], true);
  assert.deepEqual(rows.filter((row) => row.group === "activity").map((row) => [row.step,row.status,row.stale]),
    [["15",null,false],["30","pending",false],["45","denied",false],["75","no_sample",false],
      ["90","denied",true],["105","pending",false]]);
};

tests["a replay cannot delay one observer into yielding its device to a peer"] = () => {
  const owner = page([poll(1), poll(2), { ...poll(1, {}, 105), step: "45" }]);
  const peer = page([poll(1, {}, 103.25), poll(2, {}, 104)], 1);
  for (const pages of [[owner,peer],[peer,owner]]) {
    assert.deepEqual(deltas(pages), []);
  }
};

tests["an invalid copy cannot leave one side of a delayed observation supported"] = () => {
  for (const broken of [{ device: null }, { observed_at: null }]) {
    const copy = poll(2);
    Object.assign(copy.activity, broken);
    for (const pair of [[copy, poll(2)], [poll(2), copy]]) {
      const rows = [poll(1), ...pair, poll(3), poll(4)].map((row, i) => ({ ...row, step: String(20 - i) }));
      assert.deepEqual(deltas([page(rows)]), [[0,103,104,1.5,2,0]]);
    }
  }
};

tests["ignored observers still establish the highest seen poll across a later handover"] = () => {
  const owner = page([poll(1), poll(2)]);
  const peer = page([poll(1), poll(2), poll(3, { poll_id: 1 }, 105), poll(4, { poll_id: 2 }, 106),
    poll(5, { poll_id: 3 }, 107), poll(6, { poll_id: 4 }, 108)], 1);
  assert.deepEqual(deltas([peer,owner]), [[0,101,102,1.5,2,0],[1,107,108,1.5,2,0]]);
};

tests["a writer identity with disputed completion times cannot supply either adjacent interval"] = () => {
  for (const times of [[104,102], [102,104], [102,101.5], [102,101.5,104], [104,101.5,102], [102,102,104]]) {
    const copies = times.map((at, i) => ({ ...poll(2, { energy_mj: 2500 }, at), step: String(15 + i) }));
    if (times[0] === times[1]) copies[1].activity.counters.energy_mj++;
    const a = { ...poll(1, { energy_mj: 1000 }), step: "30" };
    const last = Math.max(...times);
    const later = [poll(3, { energy_mj: 4000 }, last + 1), poll(4, { energy_mj: 5500 }, last + 2)];
    for (const pages of [[page([a,...copies,...later])], [page(later),page(copies.toReversed()),page([a])]]) {
      assert.deepEqual(deltas(pages), [[0,last+1,last+2,1.5,2,0]]);
      const rows = deviceReadings(pages, true).filter((r) => r.group === "counters" && Number(r.step) < 30);
      assert.deepEqual(rows.map((r) => r.observed), times);
      assert.ok(rows.every((r) => r.status === "conflict" && r.values.memory_clock_mhz === 1800));
    }
  }
};

tests["a disputed identity preserves proven prefixes and permits recovery beyond both clocks"] = () => {
  const prefix = [poll(1), poll(2)], suffix = [poll(4), poll(5), poll(6), poll(7)];
  const copy = { ...poll(3, {}, 105), step: "1" };
  for (const pair of [[copy,poll(3)],[poll(3),copy]]) {
    assert.deepEqual(deltas([page([...prefix,...pair,...suffix])]), [[0,101,102,1.5,2,0],[0,106,107,1.5,2,0]]);
  }
};

tests["a disputed timestamp cannot renew the device lease and block an independent observer"] = () => {
  for (const pair of [[102,105],[105,102]]) {
    const owner = page([poll(1), ...pair.map((at) => poll(2, {}, at))]);
    const peer = page([poll(1, {}, 103), poll(2, {}, 104), poll(3, {}, 105)], 1);
    assert.deepEqual(deltas([owner,peer]), [[1,104,105,1.5,2,0]]);
  }
};

tests["only a time-identical segment replay retains the confirmed interval once"] = () => {
  const pair = [poll(1),poll(2)];
  const clone = (offset) => pair.map((p,i) => ({ ...poll(i+1, {}, 101+i+offset), step: String(60+i) }));
  assert.deepEqual(deltas([page([...pair,...clone(0),poll(3)])]), [[0,101,102,1.5,2,0],[0,102,103,1.5,2,0]]);
  for (const groups of [[pair,clone(5)], [clone(5),pair]]) {
    assert.deepEqual(deltas(groups.map((group) => page(group))), []);
  }
  const reused = clone(5);
  reused.forEach((row,i) => { row.activity.order = String(3+i); });
  assert.deepEqual(deltas([page([...pair,...reused])]), [[0,101,102,1.5,2,0]]);
};

tests["a disputed copy matching the previous time also disputes that endpoint"] = () => {
  for (const times of [[103,105],[105,103]]) {
    const copies = times.map((at,i) => ({ ...poll(4, {}, at), step: String(5 - i) }));
    const rows = [poll(1),poll(2),poll(3),...copies,poll(5),poll(6),poll(7)];
    assert.deepEqual(deltas([page(rows)]), [[0,101,102,1.5,2,0],[0,106,107,1.5,2,0]]);
  }
};

tests["equal counter completion times retain independently confirmed fields across activity copies"] = () => {
  const copy = poll(2, { unavailable: { energy_mj: "denied" } });
  copy.activity.observed_at = 101.75;
  for (const pair of [[poll(2),copy], [copy,poll(2)]]) {
    assert.deepEqual(deltas([page([poll(1),...pair,poll(3)])]), [[0,101,102,null,2,0],[0,102,103,null,2,0]]);
  }
};
