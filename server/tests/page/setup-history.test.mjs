import assert from "node:assert/strict";
import { setupEvidence, setupView } from "../../ui/js/logic/setup.js";

const origin = "f".repeat(32);
const lockfile = { algorithm: "sha256", scope: "training", digest: "a".repeat(64) };
const fields = { source_revision: "abcdef7", dirty: false, architecture: { inferred: "decoder", basis: "model" },
  tokenizer: { state: "redacted" }, "adapter.lora": { state: "refused" }, "tie.output": "input", "preflight.bias": "not_checked",
  "capture_effective.grads": 0, "capture_requested.grads": false, "capture_refused.gradient": ["custom"],
  "seed.cuda": "18446744073709551615", lockfile };
const entry = (attempt, origin_start, fields) => ({ attempt, origin, origin_start, fields });
function catalog() {
  return { spans: ["77", "13"].map((attempt, order) => ({ rank: 0, attempt, order, order_state: "recorded" })),
    spans_omitted: 0, setup_state: "available",
    setup: { numerical_settings: { origin, origin_start: 2, starts: 2 },
      setup_provenance: { v: 1, earlier: [entry(77, 1, fields)], current: entry(13, 2, {
        ...fields, dirty: true, architecture: { inferred: "decoder", basis: "profile" }, lockfile: { ...lockfile, algorithm: "sha3_256" }
      }) } } };
}
export const tests = {
  "a shortened setup layer list directs readers to recorded layers without exposing omitted names"() {
    const setup = setupView({ readers: {tensor: ["torchao"]}, capture: {reader_matches: {tensor: ["custom"]}} });
    assert.ok(setup.shown.includes("readers.tensor: torchao"));
    assert.ok(setup.shown.includes("capture.reader_matches.tensor: custom"));
    const layers = Array.from({ length: 24 }, (_, i) => "blocks." + i + ".mlp");
    const { shown } = setupView({ capture: { layers: ["private/path", ...layers] } });
    const index = shown.findIndex(line => line.startsWith("capture.layers:"));
    assert.ok(index >= 0 && shown[index].length <= 160 && shown[index].endsWith("…"));
    assert.doesNotMatch(shown.join(" "), /private\/path|blocks\.23/);
    assert.match(shown[index + 1], /Curves & Evals.*Layer.*Parameter/);
    assert.doesNotMatch(setupView({ capture: { layers: layers.slice(0, 2) } }).shown.join(" "), /Curves & Evals/);
  },
  "setup compares matching typed facts in recorded order while unavailable origins stay incomparable"() {
    const result = setupEvidence(catalog());
    assert.deepEqual(result.starts.map(v => v.attempt), ["77", "13"]);
    const fact = name => result.starts[1].fields.find(v => v.name === name);
    assert.equal(fact("tie.output").value, "input");
    assert.equal(fact("adapter.lora").state, "refused");
    assert.equal(fact("tokenizer").state, "redacted");
    assert.equal(fact("preflight.bias").reason, "not_checked");
    assert.equal(fact("architecture").basis, "profile");
    assert.equal(fact("capture_effective.grads").state, "observed");
    assert.equal(fact("capture_requested.grads").state, "declared");
    assert.equal(fact("capture_refused.gradient").state, "refused");
    assert.equal(fact("packages").state, "unavailable");
    assert.equal(fact("seed.cuda").value, "18446744073709551615");
    const [pair] = result.comparisons;
    assert.equal(pair.same, 5);
    assert.equal(pair.changed, 1);
    assert.equal(pair.fields[0].result, "changed");
    assert.equal(pair.notComparable, 8);
    assert.deepEqual(pair.fields.filter(v => v.result === "changed").map(v => v.name), ["dirty"]);
    assert.deepEqual(pair.fields.filter(v => v.result === "same").map(v => v.name),
      ["capture_effective.grads", "capture_requested.grads", "seed.cuda", "source_revision", "tie.output"]);
    assert.equal(result.incomplete, false);
  },
  "setup forbids numeric fallback, disputed ownership, invisible intervening starts and mismatched origins"() {
    for (const state of ["not_checked", "read_error", "unlisted"]) {
      const input = catalog();
      input.spans[0].order_state = state;
      const result = setupEvidence(input);
      assert.equal(result.incomplete, true);
      assert.deepEqual(result.comparisons, []);
      assert.match(result.reason, state === "read_error" ? /read_error/ : /not_checked/);
    }
    for (const damage of [
      c => { c.spans[1].order = 2; c.spans.push({ rank: 0, attempt: "50", order: 1, order_state: "recorded", scalar: true }); },
      c => { c.spans.reverse().forEach((s, i) => { s.order = i; }); },
      c => { c.setup.numerical_settings.starts = 3; },
      c => { c.setup.setup_provenance.earlier_incomplete = true; },
      c => { c.setup.setup_provenance.current.origin = "a".repeat(32); },
      c => { c.spans_omitted = 1; },
      c => { c.setup.setup_provenance.current.attempt = 77; },
    ]) {
      const input = catalog();
      damage(input);
      const result = setupEvidence(input);
      assert.equal(result.incomplete, true);
      assert.deepEqual(result.comparisons, []);
    }
    const truncated = catalog();
    truncated.setup.setup_provenance.earlier_left_out = 2;
    truncated.setup.setup_provenance.earlier[0].origin_start = 3;
    truncated.setup.setup_provenance.current.origin_start = truncated.setup.numerical_settings.origin_start = 4;
    truncated.setup.setup_provenance.current.omitted = { redacted: 2, limit: 3 };
    truncated.spans.forEach(v => { v.order += 2; });
    truncated.spans.unshift({ rank: 0, attempt: "2", order: 0, order_state: "recorded" },
      { rank: 0, attempt: "3", order: 1, order_state: "recorded" });
    const result = setupEvidence(truncated);
    assert.equal(result.incomplete, true);
    assert.equal(result.comparisons.length, 1);
    assert.equal(result.omitted.length, 1);
    assert.equal(result.starts[1].omitted.length, 2);
  },
  "setup never imports viewer versions, private config, or comparable redactions from earlier starts"() {
    const hidden = "<redacted:credential>";
    const earlier = { torch_version: hidden, config: { password: "unsafe" } };
    const result = setupView({ torch_version: hidden, earlier_attempts: [earlier], omissions_and_redactions: { counts: { setup_fields_omitted: 7 } } });
    assert.equal(result.shown.filter(v => v.includes("7 setup")).length, 1);
    assert.doesNotMatch(JSON.stringify(result), /unsafe|same setup|config\b/);
    const absent = setupView({ sdk_version: "0.1" });
    assert.doesNotMatch(JSON.stringify(absent), /torch_version:|python_version:/);
    const malformed = catalog();
    malformed.setup.setup_provenance.current.fields = { architecture: "/Users/private", "alias.secret": "private", "seed.x": false };
    const history = setupEvidence(malformed);
    assert.doesNotMatch(JSON.stringify(history), /private|secret/);
    assert.equal(history.incomplete, true);
    assert.equal(history.comparisons[0].changed, 0);
    assert.equal(setupEvidence({ ...catalog(), setup_state: "read_error" }).reason, "read_error");
    assert.equal(setupEvidence({ ...catalog(), setup_state: "not_checked" }).reason, "not_checked");
  },
  "legacy setup withholds private details and avoids comparisons or dates inferred from clipped placeholders"() {
    const snapshot = { settings: { precision: { value: "<redacted:credential>" } } };
    const setup = setupView({
      numerical_settings: { ...snapshot, read_at_utc: "2026-12-25T10:00:00Z",
        earlier_starts: [{ ...snapshot, read_at_utc: "2026-12-24T10:00:00Z" }] },
      capture: { layers: ["public", "/Users/alice/private"] },
      git: { remote: "https://private.example", branch: "main" },
      earlier_attempts: [{ git: { remote: "https://other.private.example" }, capture: { layers: ["public"] } }],
      earlier_attempts_left_out: 3,
      omissions_and_redactions: { counts: { setup_fields_omitted: 1 } },
    });
    assert.doesNotMatch(JSON.stringify(setup), /private\.example|Users|alice|had git|had capture/);
    assert.match(setup.shown[0], /2026-12-25/);
    assert.ok(setup.shown.slice(0, setup.introCount).some(line => line.includes("3 earlier")));
    const sample = catalog();
    sample.spans = [null];
    assert.equal(setupEvidence(sample).incomplete, true);
    assert.deepEqual(setupEvidence(sample).comparisons, []);
    sample.spans = [];
    sample.missing_ranges = [{ domain: "attempts", rank: 0, reason: "unreadable" }];
    assert.match(setupEvidence(sample).reason, /read_error/);
  },
  "capture provenance keeps requested zero and harmless earlier numerical settings without exposing withheld data"() {
    const state = catalog();
    state.setup.setup_provenance.current.fields["capture_requested.weights"] = 0;
    const result = setupEvidence(state);
    assert.equal(result.starts[1].fields.find(v => v.name === "capture_requested.weights").value, "0");
    const settings = setupView({ numerical_settings: { earlier_starts: [
      { settings: { "torch.backends.cuda.matmul.fp32_precision": { value: "tf32" }, path: { value: "/Users/private" } } }
    ] } });
    assert.match(JSON.stringify(settings), /tf32/);
    assert.doesNotMatch(JSON.stringify(settings), /Users|private/);
  },
};

tests["setup keeps both full values for similar long aliases, scoped digests and bounded refused readers"] = () => {
  const input = catalog();
  const list = Array.from({ length: 16 }, (_, i) => "a".repeat(55) + i);
  for (const [idx, start] of [input.setup.setup_provenance.earlier[0], input.setup.setup_provenance.current].entries()) {
    start.fields = { tokenizer: "x".repeat(189) + idx,
      packages: { scope: "a".repeat(56), algorithm: "sha512", digest: "1".repeat(127) + idx },
      "capture_refused.gradient": [...list, "/private/path"],
      "alias.x": { state: "redacted", data: "hidden" } };
  }
  const result = setupEvidence(input);
  assert.equal(result.comparisons[0].changed, 2);
  for (const name of ["tokenizer", "packages"]) {
    const row = result.comparisons[0].fields.find(item => item.name === name);
    assert.equal(row.before, row.after);
    assert.ok(row.before.length <= 160);
    assert.match(row.beforeExpanded, /0$/);
    assert.match(row.afterExpanded, /1$/);
    const field = result.starts[0].fields.find(item => item.name === name);
    assert.equal(field.expanded, row.beforeExpanded);
  }
  const refused = result.starts[0].fields.find(f => f.name === "capture_refused.gradient");
  assert.ok(refused.value.length <= 160);
  assert.equal(refused.expanded, list.join(", "));
  assert.doesNotMatch(JSON.stringify(result), /private|hidden/);
  input.setup.setup_provenance.current.fields.packages.algorithm = { toString: "hidden" };
  const rejected = setupEvidence(input).starts[1].fields.find(f => f.name === "packages");
  assert.equal(rejected.reason, "read_error");
  assert.equal(rejected.expanded, undefined);
};

tests["the recovery manifest and origin ledger are run-bound and suppress private or environment settings at every start"] = () => {
  const data = catalog();
  data.run_id = "trial";
  const manifest = data.setup;
  const settings = {
    "os.environ.get('CUBLAS_WORKSPACE_CONFIG')": { value: "CUBLAS_PRIVATE" },
    "os.environ.get('CUDA_DEVICE_MAX_CONNECTIONS')": { value: "MAX_PRIVATE" },
    "torch.backends.cudnn.allow_tf32": { value: true, i_am_private: "nested_private" },
    "torch.backends.cuda.matmul.fp32_precision": { value: "tf32" },
    "torch.made_up": { value: "extra_private" },
  };
  manifest.numerical_settings = { ...manifest.numerical_settings, starts: 1, settings, earlier_starts: [{ settings, starts: 1 }] };
  Object.assign(manifest, { run_id: "trial", schema_version: 1, torch_version: "2.11.0",
    config: { hidden: "config_private" }, hardware: { device_type: { value: "cpu", unchecked: "hidden_private" } },
    capture: { every: 5, extras: { untrusted: "capture_private" } },
    earlier_attempts: [{ torch_version: "2.10.0", capture: { every: 5, extras: "old_private" },
      numerical_settings: { settings: { "os.environ.get('CUDA_DEVICE_MAX_CONNECTIONS')": { value: "1" } } } }],
    omissions_and_redactions: { counts: { setup_fields_omitted: 7 } } });
  const evidence = setupEvidence(data);
  assert.equal(evidence.manifest.run_id, "trial");
  assert.equal(evidence.comparisons.length, 1);
  const ready = setupView(evidence.manifest, null, 0, "trial");
  const legacy = setupView(manifest, null, 0, "trial");
  for (const view of [ready, legacy]) {
    assert.match(JSON.stringify(view), /torch.backends.cudnn.allow_tf32.value: true/);
    assert.match(JSON.stringify(view), /earlier_starts.1.settings.torch.backends.cuda.matmul.fp32_precision.value: tf32/);
    assert.equal(view.shown.filter(line => /7 setup/.test(line)).length, 1);
    assert.doesNotMatch(JSON.stringify(view), /had capture|had numerical_settings|environ|CUBLAS|MAX_CONNECTIONS|private|made_up|unchecked|extras/i);
  }
  assert.doesNotMatch(JSON.stringify(evidence), /environ|CUBLAS|MAX_CONNECTIONS|private|made_up|unchecked|extras/i);
  data.setup.run_id = "other";
  const wrong = setupEvidence(data);
  assert.equal(wrong.reason, "read_error");
  assert.equal(wrong.manifest, null);
  assert.deepEqual(wrong.starts, []);
  assert.deepEqual(wrong.comparisons, []);
  assert.doesNotMatch(JSON.stringify(setupView(manifest, null, 0, "trial")), /2.11.0|7 setup/);
};

tests["legacy setup does not infer hardware differences from omitted members or expose unclassified failure payloads"] = () => {
  const hardware = {
    cpu_count: { value: 8, source: "os.cpu_count()" },
    accelerator: { not_read: "RaisedError INTERNAL_VALUE" },
    device_count: { source: "INTERNAL_SOURCE" },
    machine: { value: "arm64" },
  };
  const setup = setupView({
    hardware, earlier_attempts: [{hardware: {cpu_count: hardware.cpu_count, accelerator: { not_read: "reason" }}}],
    numerical_settings: { settings: { "torch.backends.cudnn.benchmark": { not_read: "INTERNAL_SETTING" } } }
  });
  assert.doesNotMatch(JSON.stringify(setup), /had hardware|INTERNAL_/);
  assert.match(JSON.stringify(setup), /hardware.cpu_count.value: 8/);
};

tests["legacy hardware compares accelerator names only for matching canonical device probes"] = () => {
  const indexed = n => "torch.cuda.get_device_properties(" + n + ").name";
  const compare = (left, right, name = "accelerator") => {
    const view = setupView({ hardware: { [name]: { source: right, value: "ChipB" } },
      earlier_attempts: [{ hardware: { [name]: { source: left, value: "ChipA" } } }] });
    return [...view.shown,...view.folded].join("\n");
  };
  for (const source of [indexed("0"), indexed("127"), "torch.backends.mps.get_name()"]) {
    assert.ok(compare(source, source).includes(source));
    assert.match(compare(source, source), /had hardware/);
    assert.doesNotMatch(compare(undefined, source), /had hardware/);
  }
  for (const invalid of [undefined, indexed("-1"), indexed("00"), indexed("01"), indexed("128"), indexed("9".repeat(40)),
    indexed("１"), indexed("1") + "\n", "os.cpu_count()", "torch.cuda.device_count()"]) {
    assert.doesNotMatch(compare(invalid, invalid), /had hardware|accelerator.source/);
  }
  assert.doesNotMatch(compare(indexed(2), indexed(1)), /had hardware/);
  const shortened = setupView({ hardware: { accelerator: { source: indexed(1), value: "ChipB", cut_from_length: 250 } },
    earlier_attempts: [{ hardware: { accelerator: { source: indexed(1), value: "ChipA" } } }] });
  assert.doesNotMatch(JSON.stringify(shortened), /had hardware|ChipB/);
  const cpu = setupView({ hardware: { cpu_count: { value: 1, source: "os.cpu_count()" } },
    earlier_attempts: [{ hardware: { cpu_count: { value: 2 } } }] });
  assert.doesNotMatch(JSON.stringify(cpu), /had hardware/);
  assert.doesNotMatch(compare(indexed(1), indexed(1), "platform"), /had hardware|platform.source/);
};

tests["legacy memory preserves device omission counts and withholds differences for incomplete lists"] = () => {
  const source = "torch.cuda.get_device_properties(i).total_memory";
  const compare = (a,b) => {
    const data = catalog();
    data.setup.hardware = { memory_per_device_bytes: b };
    data.setup.earlier_attempts = [{ hardware: { memory_per_device_bytes: a } }];
    const result = setupEvidence(data);
    const view = setupView(result.manifest);
    return [...view.shown,...view.folded].join("\n");
  };
  const earlier = { source, value: [100,101] };
  const later = { source, value: [100,102] };
  const clipped = { source, value: Array(64).fill(99), devices_left_out: 7 };
  assert.match(compare(earlier, later), /had hardware/);
  assert.match(compare(earlier, clipped), /memory_per_device_bytes.devices_left_out: 7/);
  for (const incomplete of [clipped, { ...later, devices_left_out: 1 }, { value: [100,102] },
    { ...later, value: [100] }, { ...later, value: Array(65).fill(1) },
    { ...later, value: ["<redacted:withheld>"] }, { ...later, value: [-1,9] },
    { ...later, source: "torch.mps.recommended_max_memory()" }, { ...later, not_read: "error" },
    { ...later, devices_left_out: -1 }, { ...later, devices_left_out: 2 ** 54 }]) {
    assert.doesNotMatch(compare(earlier, incomplete), /had hardware/);
    assert.doesNotMatch(compare(incomplete, earlier), /had hardware/);
  }
};

tests["hardware observations outside the recorded device count cannot establish a change"] = () => {
  const device_count = { value: 2, source: "torch.cuda.device_count()" };
  for (const [name, source, before, after] of [
    ["accelerator", "torch.cuda.get_device_properties(2).name", "BoardA", "BoardB"],
    ["accelerator", "torch.cuda.get_device_properties(1).name", true, "BoardB"],
    ["memory_per_device_bytes", "torch.cuda.get_device_properties(i).total_memory", [100], [200]],
    ["cpu_count", "os.cpu_count()", "4", 8],
  ]) {
    const hardware = value => ({ device_count, [name]: { source, value } });
    const view = setupView({ hardware: hardware(after), earlier_attempts: [{ hardware: hardware(before) }] });
    assert.doesNotMatch(JSON.stringify(view), /had hardware/);
  }
};
