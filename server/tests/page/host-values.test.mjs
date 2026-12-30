import assert from "node:assert/strict";
import { hostDescriptor, hostEvidence } from "../../ui/js/logic/host.js";

function page(name, value, fields = {}, step = "9") {
  const training = name === "step_time" || name === "data_wait";
  const phase = name === "phase" || name === "loader";
  const source = training ? "record" : phase ? "phases" : "host";
  const kind = training ? "scalar" : !phase ? "sample" : value.start_ns != null && value.end_ns != null ? "span" : "event";
  const descriptor = { reader: "record", status: "available", family: training ? "training" : "measurement",
    rank: 0, attempt: "7", attachment: "training", id: JSON.stringify([name,value,fields,step]), complete: true,
    name, source, kind, version: training ? null : 1, units: training ? "s" : null, ...fields };
  const item = { step, attempt: descriptor.attempt, status: "available", value, seq: null, ordinal: training ? null : "0" };
  return { descriptor, generation: "g", resolution: "exact", history: "resolved", mode: "rows", complete: true,
    id: descriptor.id, rank: descriptor.rank, items: [item], next_page_token: null, missing_ranges: [], omitted: 0 };
}
const read = (pages, known = false, complete = true) =>
  hostEvidence(pages.map(p => p.descriptor).filter(hostDescriptor), pages, "g", complete, known);

export const tests = {
  "native step and caller fetch durations use seconds and retain measured zero without guessing a fraction"() {
    const step = page("step_time", .125);
    const evidence = read([step, page("data_wait", 0), page("data_wait", -1), page("step_time", "nan")]);
    assert.deepEqual(evidence.training.map(t => [t.name, t.step, t.ms]), [["step_time", "9", 125], ["data_wait", "9", 0]]);
    assert.ok(evidence.gaps.length);
    assert.equal(hostDescriptor({ ...step.descriptor, family: "scalar" }), false);
  },
};

const ns = ms => String(9007199254740993n + BigInt(ms) * 1000000n);
function span(phase, a, b, fields = {}, step = "9", attempt = "7") {
  const value = { rank: 0, process: 1, operation: 3, phase, ...(phase.startsWith("save") ? { checkpoint: 2 } : { batch: 2 }),
    ...(a != null && { start_ns: ns(a) }), ...(b != null && { end_ns: ns(b) }), ...fields };
  return page("phase", value, { phase, process: value.process, attempt }, step);
}
const step = span("step", 0, 125, { observed_step: 8 });
const timing = (...pages) => read([step, ...pages], true).spans.find(row => row.phase === "step");

tests["overlapping saves and evaluations stay inclusive but cover each instant once on the same process clock"] = () => {
  const wait = span("wait", 0, 45);
  const rows = [step, wait, span("pause", 20, 45), span("evaluation", 60, 80),
    span("save_complete", null, 105, {}, "11"), span("save_complete", 75, null), span("save_complete", 75, null),
    span("forward", 0, 125, { process: 2 }), span("pause", 0, 125, {}, "9", "6")];
  const evidence = read(rows, true);
  const s = evidence.spans.find(row => row.phase === "step");
  assert.deepEqual([s.observed_step, s.elapsed_ms, s.covered_ms, s.active_ms, s.wait_ms, s.wait_percent], ["8",125,45,100,20,20]);
  const saves = evidence.spans.filter(row => row.phase === "save_complete");
  assert.equal(saves.length, 1);
  assert.equal(saves[0].elapsed_ms, 30);
  assert.deepEqual(saves[0].attachments, ["9","11"]);
  assert.equal(read(rows).spans.find(row => row.phase === "step").reason, "unknown_pauses");
};

tests["lost and conflicting endpoints leave unknown wait separate from measured zero"] = () => {
  const instant = span("wait", 0, 0);
  assert.equal(timing(instant).wait_percent, 0);
  assert.equal(timing(span("wait", 125, 145)).wait_ms, null);
  assert.equal(timing(instant, span("pause", 0, null)).wait_percent, null);
  assert.equal(timing(instant, span("pause", 0, 125)).reason, "no_active_time");
  assert.equal(timing(instant, span("wait", null, 15, { operation: 10 })).reason, "incomplete");
  assert.equal(timing(instant, span("wait", 0, 12)).wait_percent, null);
  assert.equal(timing(span("wait", 1, 5), span("wait", 4, 7, { operation: 4 }), span("pause", 3, 6)).wait_ms, 3);
  const open = read([span("forward", 100, null), span("forward", null, 103, { batch: 8 })]).spans;
  assert.deepEqual(open.map(s => s.elapsed_ms), [null, null]);
};

const draw = (action, at_ns, fields = {}) => page("loader", {
  rank: 0, process: 2, operation: 1, batch: 3, origin_pass: 4, action, at_ns, ...fields,
});
tests["loader events retain discarded prefetch, missing workers and the actual consumer across passes"] = () => {
  const start = draw("start", 10), ready = draw("ready", 30000010);
  const discard = draw("discard", 5, { process: 1 });
  const consume = draw("consume", 4, { process: 1, purpose: "training", group: 0, origin_pass: 5 });
  const { batches } = read([ready, discard, start, ready, consume, consume]);
  assert.deepEqual(batches.map(b => [b.action,b.origin_pass,b.group,b.worker_ms,b.reason]),
    [["discard","4",null,30,null], ["consume","5","0",null,"missing_worker"]]);
  assert.equal(read([ready]).batches[0].reason, "incomplete");
  for (const other of [draw("consume", 4, { purpose: "training", group: 0 }), draw("ready", 30000010, { process: 3 })]) {
    const [batch] = read([start, ready, other]).batches;
    assert.equal(batch.reason, "conflict");
    assert.equal(batch.action, null);
    assert.equal(batch.worker_ms, null);
  }
  const corrupt = read([draw("discard", 11, { group: 0 }), draw("consume", 4, { purpose: "training" })]);
  assert.equal(corrupt.batches.length, 0);
  assert.ok(corrupt.gaps.length);
};

const sample = (name, values) => page(name, {
  observed_ns: "9007199254740993", host_id: 7536953, origin: "supplied", ...values,
}, { origin: "supplied" }, "72");
tests["a delayed poll keeps host CPU, distinct process lifetimes and measured disk rates separate from capacity"] = () => {
  const elapsed_ns = 8700000000;
  const m = read([sample("host_cpu", { busy_fraction: .4, elapsed_ns }),
    sample("process", { process_id: 932451, cpu_percent: 150, elapsed_ns, rss_bytes: 300 }),
    sample("process", { process_id: 932452, cpu_reason: "replaced", rss_bytes: 0, observed_ns: "9007199254740994" }),
    sample("device_io", { device_id: 19, read_bytes_per_second: 5120, write_bytes_per_second: 0, elapsed_ns }),
    sample("filesystem", { mount_id: 82, mount_slot: 1, device_id: 19, free_bytes: 55, available_bytes: 40, remote: false }),
    sample("filesystem", { mount_id: 83, mount_slot: 2, free_bytes: "9007199254740995", available_reason: "denied",
      device_reason: "unsupported", remote: true }), sample("host_cpu", { reason: "late", dropped: 2, observed_ns: "9007199254740994" })]);
  assert.deepEqual(m.gaps, []);
  const [host,first,second,device,local,remote,late] = m.samples;
  assert.deepEqual([host.cpu_percent,host.elapsed_ns,host.observed_ns,host.attachments], [40,"8700000000","9007199254740993",["72"]]);
  assert.equal(first.cpu_percent, 150);
  assert.notEqual(first.process, second.process);
  assert.deepEqual([second.cpu_reason,second.cpu_percent,second.rss_bytes], ["replaced",undefined,"0"]);
  assert.deepEqual([device.read_bytes_per_second,device.write_bytes_per_second], [5120,0]);
  assert.ok(device.device && device.device === local.device);
  assert.equal(remote.device, undefined);
  assert.deepEqual([remote.free_bytes,remote.available_reason,remote.device_reason], ["9007199254740995","denied","unsupported"]);
  assert.deepEqual([late.reason,late.dropped,late.cpu_percent], ["late","2",undefined]);
  assert.doesNotMatch(JSON.stringify(m), /7536953|93245/);
};

tests["contradictory resource readings and short intervals yield no private fields or fabricated rates"] = () => {
  const bad = read([sample("host_cpu", { busy_fraction: 1.2, elapsed_ns: 1e9 }),
    sample("device_io", { device_id: 1, read_bytes_per_second: 4, write_reason: "reset", elapsed_ns: 4e9 }),
    sample("process", { process_id: 31, cpu_percent: 110, rss_bytes: 2 }),
    sample("process", { process_id: 31, cpu_reason: "baseline", rss_bytes: 2, rss_reason: "invalid" }),
    sample("filesystem", { mount_slot: 1, mount_id: 2, remote: true, device_id: 3, free_bytes: 44, available_bytes: 12 }),
    sample("filesystem", { mount_slot: 3, reason: "private" })]);
  assert.equal(bad.samples.length, 0);
  assert.ok(bad.gaps.length);
  assert.doesNotMatch(JSON.stringify(bad), /private/);
};

tests["unread or displaced timing cannot certify a wait fraction in a partly loaded history"] = () => {
  const wait = span("wait", 5, 9);
  const pause = span("pause", 0, 1);
  for (const bad of [{ generation: "old" }, { history: "historical" }, { thinned: true }, { complete: false },
    { missing_ranges: [{ first: "8", last: "9" }] }, { projection_omitted: 2 }, { omitted: 3 },
    { items: [{ ...pause.items[0], displaced: true }] }, { items: [{ ...pause.items[0], attempt: "8" }] },
    { descriptor: { ...pause.descriptor, version: 2 } }, { items: [{ ...pause.items[0], metadata: { other: 2 } }] }]) {
    const result = read([step, wait, { ...pause, ...bad }], true);
    assert.equal(result.spans[0].elapsed_ms, 125);
    assert.equal(result.spans[0].wait_percent, null);
    assert.ok(result.gaps.length);
  }
  assert.equal(read([step, wait], true, false).spans[0].wait_percent, null);
  const unavailable = { ...pause.descriptor, status: "unreadable", reason: "omitted", count: 6 };
  const partial = hostEvidence([step.descriptor, wait.descriptor, unavailable], [step, wait], "g", true, true);
  assert.equal(partial.spans[0].wait_percent, null);
  assert.match(partial.gaps.join(" "), /6/);
  const split = [{ ...wait, complete: false, next_page_token: "more" }, { ...wait, items: [] }];
  assert.equal(read([step, ...split], true).spans[0].wait_ms, 4);
};

tests["unreadable worker and host fields do not erase a verified caller wait on an independent clock"] = () => {
  const broken = draw("ready", 10, { group: 1 });
  const other = span("pause", 1, 5, { process: 8, batch: -1 });
  assert.equal(timing(span("wait", 0, 25), broken, other, sample("host_cpu", { reason: "invalid reason" })).wait_percent, 20);
};

tests["phase order follows the clock even when delivery follows the descriptor or a late endpoint"] = () => {
  const rows = [span("forward", 15, 30), span("wait", 0, 15), step];
  for (const input of [rows, rows.toReversed()]) {
    assert.deepEqual(read(input).spans.map(s => s.phase), ["step","wait","forward"]);
  }
  const conflict = [span("forward", 15, 30), span("forward", 15, 29), span("forward", null, 30, { observed_step: 2 })];
  assert.deepEqual(read(conflict).spans, read(conflict.toReversed()).spans);
};

tests["exact counters survive the safe integer boundary and a changed observer breaks device continuity"] = () => {
  const values = { device_id: 3, elapsed_ns: 5e9, read_bytes_per_second: "9007199254740993", write_reason: "reset" };
  const m = read([sample("device_io", values), sample("device_io", { ...values, host_id: 9 })]);
  assert.equal(m.samples[0].read_bytes_per_second, "9007199254740993");
  assert.notEqual(m.samples[0].device, m.samples[1].device);
};

tests["a phase history above the SDK limit does not erase resource readings or a different attempt"] = () => {
  const other = span("step", 1, 5, {}, "6", "5");
  const pages = Array.from({ length: 16 }, (_, p) => ({
    ...step, complete: p === 15, next_page_token: p === 15 ? null : String(p),
    items: Array.from({ length: 256 }, (_, i) => ({ ...step.items[0], step: String(256 * p + i) })),
  }));
  assert.equal(read(pages).spans[0].attachments.length, 4096);
  const overflow = read([...pages, other, draw("start", 4), sample("host_cpu", { reason: "baseline" })]);
  assert.deepEqual(overflow.spans.map(s => s.attempt), ["5"]);
  assert.equal(overflow.batches.length, 0);
  assert.equal(overflow.samples[0].reason, "baseline");
  assert.match(overflow.gaps.join(" "), /4096/);
};

tests["a sample cannot borrow another clock, timestamp or observer or conceal a host omission"] = () => {
  const wait = span("wait", 0, 10);
  const cpu = sample("host_cpu", { busy_fraction: .5, elapsed_ns: 1e9 });
  assert.equal(read([cpu]).samples[0].dropped, "0");
  assert.ok(hostDescriptor({ ...cpu.descriptor, source: "record", status: "unreadable", kind: "omission" }));
  for (const invalid of [
    { ...wait, descriptor: { ...wait.descriptor, process: 2 } },
    { ...wait, items: [{ ...wait.items[0], start_ns: ns(3) }] },
    { ...cpu, descriptor: { ...cpu.descriptor, origin: "linux" } },
    { ...cpu, items: [{ ...cpu.items[0], observed_ns: "9007199254740994" }] },
  ]) {
    const value = read([invalid]);
    assert.deepEqual(value.samples, []);
    assert.deepEqual(value.spans, []);
    assert.ok(value.gaps.length);
  }
};

tests["only a trusted clock can narrow a phase refusal and independent sources keep their own coverage"] = () => {
  const wait = span("wait", 0, 25);
  const other = span("pause", 3, 12, { process: 8 });
  const bad = { ...other, items: [{ ...other.items[0], value: { ...other.items[0].value, batch: -1 } }] };
  const denied = { ...sample("host_cpu", { reason: "denied" }).descriptor, status: "unavailable", count: 1, reason: "denied" };
  const refused = { ...other.descriptor, status: "unreadable", reason: "invalid", complete: false, count: 1 };
  for (const d of [denied, refused, { ...refused, process: 1, rank: 1 }, { ...refused, attempt: "5", process: 1 },
    { ...refused, name: "loader", version: 2, process: 1 }]) {
    const m = hostEvidence([step.descriptor, wait.descriptor, d], [step,wait], "g", true, true);
    assert.equal(m.canConfirm, true);
    assert.equal(m.spans[0].wait_percent, 20);
    assert.equal(m.spans[0].reason, null);
    const warning = m.gaps.join(" ");
    for (const text of ["Rank " + d.rank, "Attempt " + d.attempt, d.reason, d.source]) assert.ok(warning.includes(text), warning);
  }
  for (const d of [{ ...refused, process: 1 }, { ...refused, version: 2 }, { ...refused, process: undefined }]) {
    const m = hostEvidence([step.descriptor, wait.descriptor, d], [step,wait], "g", true, true);
    assert.equal(m.canConfirm, false);
    assert.equal(m.spans[0].wait_percent, null);
    assert.equal(m.spans[0].reason, "unreadable");
  }
  assert.equal(read([step,wait,bad], true).spans[0].wait_percent, 20);
  for (const malformed of [
    { ...bad, descriptor: { ...bad.descriptor, dimensions: { group: 8 } } },
    { ...bad, items: [{ ...bad.items[0], metadata: { private: 2 } }] },
    { ...bad, items: [{ ...bad.items[0], value: { ...bad.items[0].value, a: 1, b: 2, c: 3, d: 4 } }] },
  ]) {
    const m = read([step, wait, malformed], true);
    assert.equal(m.spans[0].wait_percent, null);
    assert.equal(m.canConfirm, false);
  }
};

tests["catalog gaps are scoped before certifying each process and are not repeated on every projection"] = () => {
  const pages = [step, span("wait", 0, 25), span("step", 0, 100, { process: 8 }), span("wait", 0, 10, { process: 8 })];
  const descriptors = pages.map(p => ({ ...p.descriptor, complete: false }));
  for (const [missing, expected] of [
    [{ domain: "step", rank: 1, attempt: "7" }, [20,10]],
    [{ domain: "step", rank: 0, attempt: "4" }, [20,10]],
    [{ domain: "seq", rank: 0, attempt: "7" }, [20,10]],
    [{ domain: "step", rank: 0, attempt: "7" }, [null,null]],
    [{ domain: "attempts", rank: 0 }, [null,null]],
  ]) {
    const ranges = [{ ...missing, reason: "unreadable" }];
    const m = hostEvidence(descriptors, pages.map(p => ({ ...p, complete: false, missing_ranges: ranges })), "g", true, true, ranges);
    assert.deepEqual(m.spans.filter(s => s.phase === "step").map(s => s.wait_percent), expected);
    assert.equal(m.gaps.length, 1);
    assert.equal(m.canConfirm, expected[0] != null);
  }
  const m = read([...pages, { ...span("pause", 2, 3, { process: 8 }), status: "ambiguous", items: [] }], true);
  assert.deepEqual(m.spans.filter(s => s.phase === "step").map(s => s.wait_percent), [20,null]);
  assert.match(m.gaps.join(" "), /ambiguous/);
};

tests["one overflow counts omitted observations once per attempt even when every descriptor repeats a flush total"] = () => {
  const wait = span("wait", 0, 25);
  const pages = [step, wait].map(p => ({ ...p, omitted: 17, complete: false,
    items: p.items.map(i => ({ ...i, omitted: 17 })) }));
  const overflow = { ...step.descriptor, name: "measurements", source: "record", kind: "scalar", id: "overflow",
    reason: "omitted", status: "unavailable", count: 1, omitted: 17, complete: false };
  const m = hostEvidence([...pages.map(p => p.descriptor), overflow, { ...overflow, id: "other", attempt: "6" }], pages, "g", true, true);
  assert.deepEqual(m.spans.map(s => s.elapsed_ms), [125,25]);
  assert.equal(m.spans[0].wait_percent, null);
  assert.equal(m.gaps.length, 2);
  for (const attempt of ["6","7"]) assert.ok(m.gaps.some(g => g.includes("Attempt " + attempt) && g.includes("17 omitted")));
  const unknown = read(pages, true);
  assert.equal(unknown.gaps.length, 1);
  assert.match(unknown.gaps[0], /17 omitted/);
  assert.equal(unknown.canConfirm, false);

  const refused = { ...overflow, id: "denied", source: "host", kind: "omission", name: "process", reason: "denied",
    count: 17, omitted: 0 };
  const intact = hostEvidence([...pages.map(p => p.descriptor), refused], pages, "g", true, true);
  assert.equal(intact.gaps.length, 1);
  assert.match(intact.gaps[0], /denied.*17/);
  assert.equal(intact.spans[0].wait_percent, 20);
};

tests["diagnostics disclose only authorized names and reasons and skip independent custom measurements"] = () => {
  const d = { ...step.descriptor, status: "unreadable", count: 2, reason: "sensitive", complete: false };
  assert.ok(!hostDescriptor({ ...d, name: "other" }));
  assert.ok(!hostDescriptor({ ...d, name: "duration", source: "host" }));
  const m = hostEvidence([d], [], "g", true);
  assert.doesNotMatch(JSON.stringify(m), /sensitive/);
  assert.match(m.gaps[0], /unreadable.*2/);
  assert.equal(m.canConfirm, false);
};

tests["untrusted page metadata or unavailable status cannot lend authority to a different process"] = () => {
  const wait = span("wait", 0, 25);
  const other = span("pause", 0, 10, { process: 8 });
  const descriptors = [step.descriptor, wait.descriptor, other.descriptor];
  const damaged = { ...other, descriptor: { ...other.descriptor, dimensions: { extra: 1 } } };
  const m = hostEvidence(descriptors, [step,wait,damaged], "g", true, true);
  assert.equal(m.canConfirm, false);
  assert.equal(m.spans.length, 2);
  assert.equal(m.spans[0].wait_percent, null);
  const denied = read([step,wait,{...other,status:"ambiguous"}],true);
  assert.equal(denied.spans.length, 2);
  assert.equal(denied.spans[0].wait_percent, 20);
};

tests["a named unrelated omission explains shared attachment loss without creating a host warning"] = () => {
  const pages = [step,span("wait", 0, 25)].map(p => ({ ...p, omitted: 1, complete: false,
    items: p.items.map(i => ({ ...i, omitted: 1 })) }));
  const omission = { ...step.descriptor, name: "custom", source: "plain", kind: "omission", id: "other",
    reason: "denied", status: "unavailable", count: 1, omitted: 0, complete: false };
  const m = hostEvidence([...pages.map(p => p.descriptor), omission].filter(hostDescriptor), pages, "g", true, true);
  assert.deepEqual(m.gaps, []);
  assert.equal(m.spans[0].wait_percent, 20);
};

tests["refused phase and loader entries count once toward the selected history limit before validation"] = () => {
  const wait = span("wait", 0, 25);
  const rows = [step, wait, span("step", 1, 5, {}, "6", "5"), sample("host_cpu", { reason: "baseline" })];
  const descriptors = rows.map(p => ({ ...p.descriptor, count: 1 }));
  const refusal = { ...draw("ready", 4).descriptor, status: "unreadable", complete: false, reason: "invalid" };
  for (const d of [refusal, { ...refusal, name: "phase", process: 8 }]) {
    const exact = { ...d, count: "4094" };
    const summary = { ...d, kind: "omission", name: "loader", id: "loss", count: 2, reason: "denied" };
    const returned = { ...wait, descriptor: exact, id: exact.id, status: "unreadable", complete: false,
      items: [{ ...wait.items[0], status: "unreadable", value: undefined }] };
    const m = hostEvidence([...descriptors, exact, exact, summary], [...rows, returned], "g", true, true);
    assert.equal(m.spans.find(s => s.attempt === "7" && s.phase === "step").wait_percent, 20);
    assert.deepEqual(m.spans.map(s => s.attempt), ["5","7","7"]);
    for (const extra of [[{ ...d, count: 4095 }], [exact,{ ...d, id: "one-more", count: 1 }]]) {
      const overflow = hostEvidence([...descriptors, ...extra], rows, "g", true, true);
      assert.deepEqual(overflow.spans.map(s => s.attempt), ["5"]);
      assert.equal(overflow.samples[0].reason, "baseline");
      assert.ok(overflow.gaps.some(g => g.includes("4097")));
    }
  }
};

tests["pages never add the catalog count twice and unknown refusal counts cannot certify an active fraction"] = () => {
  const wait = span("wait", 0, 25);
  const loader = draw("ready", 4);
  const pages = [step, wait, { ...loader, complete: false, next_page_token: "next" }, loader];
  const d = { ...loader.descriptor, count: 2 };
  const refused = { ...d, id: "refused", status: "unreadable", complete: false, reason: "invalid" };
  const history = (count, complete = true) => hostEvidence(
    [step.descriptor,wait.descriptor,d,{ ...refused, count }], pages, "g", complete, true);
  assert.equal(history(4092).spans[0].wait_percent, 20);
  assert.equal(history(4093).spans.length, 0);
  assert.equal(history(4092,false).spans[0].wait_percent, null);
  for (const unknown of [undefined, null, -1, 1.2]) {
    const m = history(unknown);
    assert.equal(m.spans[0].elapsed_ms, 125);
    assert.equal(m.spans[0].wait_percent, null);
    assert.equal(m.canConfirm, false);
    assert.ok(m.gaps.some(g => g.includes("unknown")));
  }
};

tests["refusal totals include matching event, span and same-kind descriptors without repeating catalog entries"] = () => {
  const bad = { ...step.descriptor, status: "unreadable", reason: "invalid", count: 1, complete: false };
  const event = { ...bad, id: "event", kind: "event" };
  const another = { ...event, id: "event2", count: "2" };
  const elsewhere = { ...bad, id: "other", process: 4 };
  const denied = { ...bad, id: "denied", reason: "denied" };
  const refused = hostEvidence([event, bad, event, another, elsewhere, denied], [], "g", true);
  assert.equal(refused.gaps.length, 3);
  assert.ok(refused.gaps.some(g => /Clock 1.*invalid.*4 records/.test(g)));
  assert.ok(refused.gaps.some(g => /Clock 4.*invalid.*1 record/.test(g)));
  assert.ok(refused.gaps.some(g => /Clock 1.*denied.*1 record/.test(g)));
  const malformed = span("pause", 1, 5, { batch: -1 });
  const invalid = read([{ ...malformed, items: [malformed.items[0],{ ...malformed.items[0], ordinal: "1" }] }]);
  assert.match(invalid.gaps[0], /2 records/);
};

tests["known refusal counts survive an unknown sibling and split withheld pages preserve both totals"] = () => {
  const d = { ...draw("ready", 4).descriptor, status: "unreadable", reason: "invalid", complete: false };
  const m = hostEvidence([d,{ ...d, id: "known", count: 401 }], [], "g", true);
  assert.ok(m.gaps.some(g => g.includes("401 records")));
  assert.ok(m.gaps.some(g => g.includes("unknown")));
  const p = span("pause", 0, 10);
  const first = { ...p, complete: false, next_page_token: "next", projection_omitted: 1, items: [] };
  const result = read([first,{ ...first, next_page_token: null }]);
  assert.ok(result.gaps.some(g => g.includes("2 withheld")));
};

tests["process highlights cannot survive an unmatched lifetime or a refusal without an identity"] = async () => {
  const { hostModel } = await import("../../ui/js/logic/host-view.js");
  const first = sample("process", { process_id: 932451, cpu_percent: 150, elapsed_ns: 8700000000, rss_bytes: 300 });
  const replaced = sample("process", { process_id: 932452, cpu_reason: "replaced", rss_bytes: 0, observed_ns: "9007199254740994" });
  const unavailable = sample("process", { reason: "replaced", observed_ns: "9007199254740994" });
  const scope = { ready: new Set([0]), bases: new Map([[0, { attempt: 7 }]]) };
  const model = (pages, current = scope) => hostModel("trial", {
    generation: "g", complete: true, catalogGaps: [], descriptors: pages.map(p => p.descriptor), pages,
  }, current, false);
  for (const replacement of [replaced, unavailable]) {
    for (const step of ["72", "73"]) {
      const next = { ...replacement, items: [{ ...replacement.items[0], step }] };
      const actual = model([first, next]);
      assert.deepEqual(actual.highlights, []);
      assert.equal(actual.tables[0].rows.length, 2);
      assert.equal(actual.tables[0].rows[0].cells[5], "150");
      assert.equal(actual.tables[0].rows[1].cells[3], replacement === replaced ? "0" : "—");
      assert.ok(actual.traces.every(t => t.items.some(item => item.value != null)));
    }
  }
  assert.deepEqual(model([replaced]).highlights.map(h => h.value), ["0"]);
  assert.deepEqual(model([first], { ...scope, ready: new Set() }).highlights, []);
  assert.deepEqual(model([first], { ...scope, bases: new Map([[0, { attempt: 8 }]]) }).highlights, []);
  assert.deepEqual(model([first], { ...scope, mismatched: true }).highlights, []);
};
