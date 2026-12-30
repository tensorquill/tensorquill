/** @import { LocalTable, LocalTraces } from "../../../types/local" */

/** @param {LocalTraces} doc */
export function traceTables(doc) {
  /** @type {Map<string, LocalTable>} */
  const groups = new Map();
  /** @type {Map<string, LocalTable>} */
  const details = new Map();
  for (const w of doc.payload) {
    const coverage = w.result.gaps.map(gap => gap.replaceAll("_", " ")).join(", ") || "Observed";
    const context = [coverage, w.omitted, w.cycle, w.device + " " + w.device_index, w.clock,
      "[" + w.start + ", " + w.end + ") " + w.unit, w.version];
    const events = w.state === "unavailable" ? null : w.kind === "compiler" ? w.data.spans :
      w.kind === "device" || w.kind === "host" ? w.data : null;
    /** @param {string} title @param {string[]} labels @param {(string|number|null)[]} values @param {boolean} [detail] */
    function add(title, labels, values, detail = false) {
      const destination = detail ? details : groups;
      let table = destination.get(title);
      if (!table) {
        const columns = ["Rank", "Attempt", "Step", "Backend", ...labels, "Coverage", "Omitted", "Cycle", "Device", "Window clock", "Window", "Version"];
        if (!detail) columns.push("Reported streams");
        table = { title, columns, rows: [] };
        destination.set(title, table);
      }
      const row = [w.rank, w.attempt, w.step, w.backend, ...labels.map((_, i) => values[i] ?? "—"), ...context];
      if (!detail) row.push([...new Set(events?.map(event => event.stream))].join(", ") || "—");
      table.rows.push(row);
    }
    for (const event of events ?? []) {
      const { activity, stream, start, end, clock } = event;
      const position = clock !== w.clock ? "Other clock" : start == null || end == null ? "Incomplete" :
        start === end ? "Empty" : BigInt(end) <= BigInt(w.start) || BigInt(start) >= BigInt(w.end) ? "Outside" :
        BigInt(start) < BigInt(w.start) || BigInt(end) > BigInt(w.end) ? "Clipped" : "Inside";
      add("Reported intervals", ["Activity", "Stream", "Start", "End", "Event clock", "Unit", "Window relation"],
        [activity, stream, start, end, clock, w.unit, position], true);
    }
    if (w.kind === "compiler" && w.state === "observed") {
      for (const kind of /** @type {const} */ (["recompile", "graph_break", "fallback"])) {
        for (const event of w.data[kind] ?? []) {
          const inside = BigInt(event.at) >= BigInt(w.start) && BigInt(event.at) < BigInt(w.end);
          add("Compiler events", ["Event", "Time", "Reason", "Window relation", "Unit"],
            [kind.replaceAll("_", " "), event.at, event.reason.replaceAll("_", " "), inside ? "Inside" : "Outside", w.unit], true);
        }
      }
    }
    if (w.kind === "device") {
      const r = w.state === "observed" && w.result;
      add("Device execution and communication", ["Overlap (%)", "Overlap (ms)", "Communication (ms)", "Compute (ms)",
        "Communication work (ms)", "Work (ms)", "Elapsed (ms)", "Events"], r ? [r.overlap_percent, r.overlap_ms,
        r.communication_ms, r.compute_ms, r.communication_work_ms, r.work_ms, r.elapsed_ms, r.events] : []);
    } else if (w.kind === "host") {
      const r = w.state === "observed" && w.result;
      add("Host execution", ["Wait (ms)", "Work (ms)", "Elapsed (ms)", "Events"],
        r ? [r.wait_ms, r.work_ms, r.elapsed_ms, r.events] : []);
    } else if (w.kind === "compiler") {
      const r = w.state === "observed" && w.result;
      add("Compiler diagnostics", ["Elapsed (ms)", "Work (ms)", "Recompiles", "Graph breaks", "Fallbacks"],
        r ? [r.compile_ms, r.compile_work_ms, r.recompile, r.graph_break, r.fallback] : []);
    } else if (w.kind === "collective") {
      const r = w.state === "observed" && w.result;
      add("Collective payloads", ["Logical input (B)", "Logical output (B)"],
        r ? [r.logical_input_bytes, r.logical_output_bytes] : []);
    }
  }
  return [...groups.values(), ...details.values()];
}
