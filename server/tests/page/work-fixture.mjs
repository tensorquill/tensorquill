export function workFixture(n = 10, tokens = [50]) {
  const generation = "a".repeat(32);
  const pages = [];
  const start = 7000000000000000000n;
  for (const [rank, non_padding] of tokens.entries()) {
    const attempt = String(rank + 7);
    function add(name, values, fields) {
      const id = (pages.length + 1).toString(16).padStart(64, "0");
      const descriptor = { reader: "record", status: "available", rank, attempt, name, id, attachment: "training",
        family: "measurement", version: 1, complete: true, count: n, ...fields };
      const items = Array.from({length:n}, (_, i) => ({
        step: String(i), value: values(i), status: "available", attempt, seq: null, ordinal: fields.family ? null : "0",
      }));
      pages.push({ descriptor, generation, resolution: "exact", history: "resolved", mode: "rows", complete: true,
        status: "available", id, rank, items, next_page_token: null, missing_ranges: [], omitted: 0,
        missing_omitted: 0, projection_omitted: 0 });
    }
    add("boundary", () => ({ microbatches: 1, batch_plan: { world_size: tokens.length },
      batch_units: { groups: [{ n: 1 }], launch_ref: "a".repeat(64) } }),
    { family: "training", source: "record", kind: "summary", version: null, launch_ordinal: 0 });
    add("microbatch", i => [{ consumed: true, loader: 0, batch: i, origin_pass: 1, dataset: 1, split: 1,
      revision: 2, window: 3, partition: rank, observed_step: i, group: i, mb: 0, rows: 2,
      slots: non_padding + 10, padding: 10, non_padding, supervised: 0 }], { source: "training", kind: "calls" });
    add("phase", i => {
      const t = start + BigInt(i + rank * 100) * 1000000000n;
      return { rank, process: 8, batch: i, operation: i, phase: "step", observed_step: i,
        start_ns: String(t), end_ns: String(t + 1000000000n) };
    }, { source: "phases", kind: "span", phase: "step", process: 8 });
  }
  return { generation, descriptors: pages.map(p => p.descriptor), pages, catalogGaps: [], next: null, limited: false, complete: true };
}
