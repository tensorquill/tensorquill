/** @typedef {[string, string | null, string?, (number | null)?]} Reading */
/** @import { LocalDevices, DeviceField, DeviceRow } from "../../../types/local" */
import { count, envelope, equal, keys, list, long, one, quotient, ranks, real, sameNumber, requireValid as check } from "./local-json.js";

const metrics = new Map([[1002, "sm_active"], [1004, "tensor_active"], [1005, "dram_active"],
  [1009, "pcie_tx"], [1010, "pcie_rx"], [1011, "nvlink_tx"], [1012, "nvlink_rx"]]);
const gaps = ["blank", "denied", "read_error", "unsupported", "missing", "unreliable", "paused", "conflict"];
const interrupted = ["paused", "conflict", "unreliable"];

/** @param {DeviceRow} row @param {boolean} kept @returns {Reading[]} */
function readings(row, kept) {
  if (row.tool === "ncu") {
    const d = row.data;
    if (!kept) {
      check(row.reasons);
      const reason = row.reasons.dram_bandwidth;
      return [["dram_bandwidth", ["unsupported", "missing_bytes", "missing_duration", "invalid_duration"].includes(reason ?? "") ? reason : null]];
    }
    keys(d, "supported dram_bytes duration_ns");
    check(typeof d.supported === "boolean");
    const size = d.dram_bytes === null ? null : long(d.dram_bytes);
    const duration = d.duration_ns === null ? null : long(d.duration_ns);
    const reason = !d.supported ? "unsupported" : size === null ? "missing_bytes" : duration === null ? "missing_duration" :
      !duration || duration > long(row.end_ns) - long(row.start_ns) ? "invalid_duration" : null;
    return [["dram_bandwidth", reason, "B/s", reason || size === null || !duration ? null : quotient(size * 1000000000n, duration)]];
  }
  const ids = row.link === null ? [...metrics.keys()] : [1011, 1012];
  if (!kept) {
    check(row.reasons);
    keys(row.field_states, ids.map((id) => metrics.get(id)).join(" "));
    return Object.entries(row.field_states).map(([name, state]) => [name, one(state, [null, ...gaps])]);
  }
  const d = row.data;
  keys(d, "supported accounting fields");
  check(d.accounting === "headers_and_payload" && list(d.supported).every((id) => ids.includes(id)) &&
    d.supported.length === new Set(d.supported).size);
  /** @type {Map<number, DeviceField>} */
  const samples = new Map();
  for (const sample of list(d.fields)) {
    keys(sample, "id unit state value");
    const id = one(sample.id, ids);
    check(!samples.has(id) && sample.unit === (id < 1009 ? "ratio" : "B/s"));
    if (sample.state !== "observed") check(gaps.includes(sample.state) && sample.value === null);
    else if (id < 1009) check(real(sample.value) >= 0 && real(sample.value) <= 1);
    else count(sample.value, Number.MAX_SAFE_INTEGER);
    samples.set(id, sample);
  }
  return ids.map((id) => {
    const sample = samples.get(id);
    const state = d.supported.includes(id) ? sample?.state ?? "missing" : "unsupported";
    const name = metrics.get(id);
    check(name);
    return [name, state === "observed" ? null : state, id < 1009 ? "%" : "B/s",
      state === "observed" ? real(sample?.value) * (id < 1009 ? 100 : 1) : null];
  });
}

/**
 * @param {DeviceRow} row
 * @param {string} key
 * @param {string | null} reason
 * @param {Map<DeviceRow, Reading[]>} windows
 */
function reasonFor(row, key, reason, windows) {
  if (row.permission === "denied") return "denied";
  if (row.state !== "observed") return row.state;
  let gap = reason;
  for (const [peer, fields] of windows) {
    if (peer === row || peer.device !== row.device || peer.permission === "denied") continue;
    const same = peer.session === row.session && peer.tool === row.tool;
    if (!same && peer.state === "paused") continue;
    if (same && !interrupted.includes(peer.state) && (row.tool !== "dcgm" || peer.state !== "observed" ||
        peer.tool !== "dcgm" || peer.link !== row.link || reason ||
        !fields.some(([k, state]) => k === key && interrupted.includes(state ?? "")))) continue;
    if (row.clock !== peer.clock) gap = "unknown_clock";
    else if (long(row.start_ns) < long(peer.end_ns) && long(peer.start_ns) < long(row.end_ns)) return "conflict";
  }
  return gap;
}

/** @overload @param {unknown} doc @returns {asserts doc is LocalDevices} */
/** @param {LocalDevices} doc */
function validateDevices(doc) {
  const owners = envelope(doc);
  /** @type {Map<DeviceRow, Reading[]>} */
  const windows = new Map();
  /** @type {Map<string, boolean>} */
  const devices = new Map();
  /** @type {Map<string, string>} */
  const versions = new Map();
  const events = new Set();
  for (const row of [...list(doc.payload), ...list(doc.omissions)]) {
    /** @type {DeviceRow[]} */
    const payload = doc.payload;
    const kept = payload.includes(row);
    one(row.tool, ["dcgm", "ncu"]);
    const dcgm = row.tool === "dcgm";
    keys(row, "rank attempt step device shared tool version session clock start_ns end_ns permission state " +
      (dcgm ? "link" : "action") + (kept ? " data result" : dcgm ? " reasons field_states" : " reasons"));
    const owner = owners.get(row.rank);
    check(owner && kept === doc.scope.includes(row.rank) && row.attempt === owner.attempt &&
      long(owner.first_step) <= long(row.step) && long(row.step) <= long(owner.last_step));
    check(typeof row.device === "string" && /^[a-f0-9]{24}$/.test(row.device) && typeof row.shared === "boolean");
    check(!devices.has(row.device) || devices.get(row.device) === row.shared);
    devices.set(row.device, row.shared);
    one(row.permission, ["granted", "denied"]);
    one(row.state, ["observed", ...interrupted, "read_error"]);
    const session = [row.device, row.tool, count(row.session, Number.MAX_SAFE_INTEGER)].join("/");
    check(!versions.has(session) || versions.get(session) === row.version);
    versions.set(session, row.version);
    count(row.clock, Number.MAX_SAFE_INTEGER);
    check(long(row.start_ns) < long(row.end_ns));
    if (dcgm) {
      check(row.version === "4.8.0");
      if (row.link !== null) count(row.link, 35);
    } else {
      check(typeof row.version === "string" && /^20\d\d(?:\.\d{1,4}){2,3}$/.test(row.version));
      count(row.action, Number.MAX_SAFE_INTEGER);
    }
    const event = session + "/" + (dcgm ? [row.clock, row.start_ns, row.end_ns, row.link].join("/") : row.action);
    check(!events.has(event));
    events.add(event);
    windows.set(row, readings(row, kept));
  }
  check(equal(ranks(list(doc.coverage).map((r) => r.rank)), [...owners.keys()]));
  for (const row of doc.coverage) {
    keys(row, "rank dcgm ncu");
    for (const tool of /** @type {const} */ (["dcgm", "ncu"])) {
      one(row[tool], ["observed", "missing", "denied", "read_error", "not_configured"]);
      check((row[tool] === "observed") === [...windows.keys()].some((w) => w.rank === row.rank && w.tool === tool));
    }
  }
  for (const [row, fields] of windows) {
    keys(row.result ?? row.reasons, fields.map(([name]) => name).join(" "));
    for (const [key, direct, unit, value] of fields) {
      const reason = reasonFor(row, key, direct, windows);
      if (row.reasons) check(row.reasons[key] === reason);
      else {
        const metric = row.result[key];
        keys(metric, "unit reason value");
        check(metric.unit === unit && metric.reason === reason);
        if (reason) check(metric.value === null);
        else check(sameNumber(metric.value, value));
      }
    }
  }
}

export { validateDevices };

/** @param {LocalDevices} doc @returns {import("../../../types/local").LocalTable[]} */
export function deviceTables(doc) {
  const columns = ["Physical device", "Source", "Window (ns)", "Observer / attempt / step", "Session"];
  const traffic = [];
  const kernels = [];
  for (const row of doc.payload) {
    const source = row.tool === "ncu" ? "Nsight Compute " + row.version :
      "DCGM " + row.version + (row.link == null ? " · GPU" : " · Link " + row.link);
    const identity = [row.device + (row.shared ? " · shared" : " · unshared"), source,
      "Clock " + row.clock + " · [" + row.start_ns + ", " + row.end_ns + ")",
      [row.rank, row.attempt, row.step].join(" / "), row.session];
    /** @param {string} key */
    const reading = (key) => {
      const field = row.result[key];
      if (typeof field?.value === "bigint") return String(field.value);
      return field?.value ?? field?.reason?.replaceAll("_", " ") ?? "—";
    };
    if (row.tool === "ncu") kernels.push([...identity, row.action, reading("dram_bandwidth")]);
    else traffic.push([...identity, ...[...metrics.values()].map(reading)]);
  }
  return [
    { title: "Device activity and physical rates · headers and payload", columns: [...columns,
      "SM active (%)", "Tensor Core active (%)", "DRAM active (%)", "PCIe TX (B/s)", "PCIe RX (B/s)",
      "NVLink TX (B/s)", "NVLink RX (B/s)"], rows: traffic },
    { title: "Kernel DRAM bandwidth · measured bytes per kernel duration", columns: [...columns, "Kernel action", "DRAM bandwidth (B/s)"], rows: kernels },
  ].filter((table) => table.rows.length);
}
