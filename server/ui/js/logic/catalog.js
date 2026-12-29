import { isProbeRecord, matchesSample, stepReading, timingNote } from "./selection.js";
import { utcText } from "./words.js";
import { withheld } from "./routes.js";

// Only the display projection of a descriptor may supply labels. Its id is the selector.
function label(value) {
  if (typeof value !== "string" || !value) return null;
  if (Array.from(value).length > 160 || withheld(value) || !/^[\p{L}\p{N}_.%-]+(?:\/[\p{L}\p{N}_.%-]+)*$/u.test(value)
      || value.split("/").some((part) => part === "." || part === "..")) return null;
  return value;
}

const isolate = (value) => value && "\u2068" + value + "\u2069";
const words = (value) => label(value)?.replaceAll("_", " ") || "unknown";
const join = (parts) => parts.filter(Boolean).join(" · ");

export function metricEntry(item) {
  const name = label(item.name) || "Name withheld";
  const source = label(item.source) || "Source withheld";
  const entity = label(item.entity);
  const family = words(item.family);
  const units = label(item.units);
  const scope = item.rank == null ? "Run setup" : "Observer rank " + item.rank + " · Attempt " + item.attempt;
  const reason = item.reason ? words(item.reason) : null;
  const status = join([words(item.status), reason && reason !== words(item.status) && reason,
    item.complete === false && item.status === "available" && "partial", item.label_omitted && "labels withheld"]);
  const direction = ["higher", "lower"].includes(item.direction) ? item.direction : null;
  const dimensions = Object.entries(item.dimensions || {})
    .filter(([key]) => label(key) && !/^(?:launch|host|user|(?:launch|host|user|process|device|mount)_?id)$/i.test(key))
    .map(([key, value]) => isolate(key) + " " + (value ?? "withheld"));
  const readable = item.rank != null && item.reader === "record";
  const variant = join([label(item.population) && "Population " + isolate(item.population),
    item.attachment && words(item.attachment) + " attachment", label(item.reduction) && "Reduction " + isolate(item.reduction),
    item.cadence && "Cadence " + isolate(item.cadence), item.kind !== item.family && words(item.kind),
    item.version != null && "v" + item.version, isolate(label(item.dtype)), item.shape?.join(" × "),
    item.axes?.map((axis) => isolate(label(axis)) || "withheld").join(" × "), ...dimensions,
    label(item.phase) && "Phase " + isolate(item.phase), item.process != null && "Process " + item.process,
    label(item.origin) && "Origin " + isolate(item.origin), item.mount_slot != null && "Mount slot " + item.mount_slot,
    Array.isArray(item.group) && "Replica group " + item.group.join(", "),
    (readable || item.label_omitted) && "Ref\u00a0" + item.id.slice(0, 12)]);
  const heading = join([family, isolate(name), isolate(source), isolate(entity), isolate(units)]);
  const identity = join([heading, scope, variant]);
  const probe = isProbeRecord(item);
  const support = readable ? join([positionRange(item.first, item.last, probe),
    item.count + (item.count === 1 ? " entry" : " entries"), omissions(item, "Descriptor")]) : null;
  const description = join([identity, status, support]);
  return { item, name, source, entity, family, units, scope, status, direction, description, heading, identity,
    variant, readable, support, probe };
}

function catalogState(page) {
  if (page.scan_in_progress) return "scanning";
  if (!page.scan_complete) return "partial";
  return page.items.length || page.next_page_token ? "results" : "empty";
}

export function catalogPage(page) {
  const groups = new Map();
  for (const item of page.items) {
    const entry = metricEntry(item);
    const path = item.family === "scalar" ? entry.name.slice(0, Math.max(0, entry.name.lastIndexOf("/"))) : "";
    const title = join([entry.family, isolate(path)]);
    if (!groups.has(title)) groups.set(title, { title, entries: [] });
    groups.get(title).entries.push(entry);
  }
  return { state: catalogState(page), groups: [...groups.values()] };
}

export function sampleQuery(item, generation, attempt, sample) {
  const params = { id: item.id, rank: item.rank, generation };
  if (attempt != null) params.attempt = attempt;
  if (!sample) return { ...params, mode: "rows", limit: 256 };
  const exact = { ...params, mode: "point", step: sample.step };
  if (sample.occurrence || sample.status) exact.occurrence = true;
  if (sample.seq != null) exact.seq = sample.seq;
  if (sample.ordinal != null) exact.ordinal = sample.ordinal;
  return exact;
}

function comparePosition(a, b) {
  for (const field of ["step", "seq", "ordinal"]) {
    if (a[field] === b[field]) continue;
    if (a[field] == null) return -1;
    if (b[field] == null) return 1;
    return BigInt(a[field]) < BigInt(b[field]) ? -1 : 1;
  }
  return 0;
}

function valueText(sample) {
  if (sample.status !== "available") return join([words(sample.status), words(sample.reason || sample.status) !== words(sample.status) && words(sample.reason)]);
  const value = sample.value;
  if (value == null) return "No sample";
  if (typeof value === "object") return Array.isArray(value) ? value.length + " entries" : "Structured value";
  if (typeof value === "string" && !/^(?:-?inf|nan|-?\d+)$/.test(value)) return "Withheld";
  return String(value);
}

function sampleValue(sample) {
  const value = valueText(sample);
  if (value.length <= 160) return { value, expansion: null };
  return { value: value.slice(0, 159) + "…", expansion: value.length <= 4301 ? value : null };
}

function sampleClock(sample) {
  return join([sample.observed_at != null && "Observed " + sample.observed_at + " s",
    sample.observed_ns != null && "Observed " + sample.observed_ns + " ns",
    sample.at_ns != null && "At " + sample.at_ns + " ns",
    sample.start_ns != null && "Start " + sample.start_ns + " ns",
    sample.end_ns != null && "End " + sample.end_ns + " ns"]);
}

export function sampleKey(sample) {
  return [sample.attempt, sample.step, sample.seq, sample.ordinal].join("_");
}

function probeIndex(value) {
  if (Number.isSafeInteger(value) && value >= 0) return String(value);
  if (typeof value !== "string" || !/^[1-9]\d{15,18}$/.test(value)) return null;
  const n = BigInt(value);
  return n > Number.MAX_SAFE_INTEGER && n < 2n ** 63n ? value : null;
}

function probeFields(descriptor, sample) {
  const facts = { observed: probeIndex(sample.metadata?.observed_step), order: probeIndex(sample.metadata?.order) };
  if (descriptor.kind === "calls" && sample.status === "available" && Array.isArray(sample.value) && sample.value.length === 1) {
    const outcome = probeIndex(sample.value[0]?.outcome);
    const cause = probeIndex(sample.value[0]?.cause);
    if (outcome != null && cause != null) facts.codes = { outcome, cause };
    else facts.value = "1 entry";
  }
  return facts;
}

export function sampleRows(samples, descriptor) {
  const probe = isProbeRecord(descriptor);
  return [...samples].sort(comparePosition).map((sample) => ({
    sample,
    key: sampleKey(sample),
    ...sampleValue(sample),
    probe: probe ? probeFields(descriptor, sample) : null,
    canPin: !probe && sample.status === "available",
    context: join([sampleClock(sample), omissions(sample, "Shared record"), sample.displaced && "Displaced", sample.projection_omitted && "Partial"]),
  }));
}

export function metricSearch(q, rank, attempt) {
  if (q && (!label(q.endsWith("/") ? q.slice(0, -1) : q) || q.includes("%") || Array.from(q).length > 160)) return { error: "Search with up to 160 letters, numbers, periods, slashes, underscores or hyphens." };
  if (rank && !/^(?:0|[1-9]\d{0,4})$/.test(rank)) return { error: "Enter a rank from 0 to 99999." };
  if (attempt && (!rank || !/^(?:0|-?[1-9]\d{0,18})$/.test(attempt) ||
      BigInt(attempt) < -(2n ** 63n) || BigInt(attempt) >= 2n ** 63n)) {
    return { error: "For historical samples, enter the rank and its signed 64-bit attempt number." };
  }
  const query = { limit: 100 };
  if (q) query.q = q;
  if (rank) query.rank = rank;
  if (attempt) query.attempt = attempt;
  return query;
}

function positionText(point, probe) {
  return join([(probe ? "Attached at step " : "Step ") + point.step, point.seq != null && "Seq " + point.seq,
    point.ordinal != null && "Ordinal " + point.ordinal]);
}

function positionRange(first, last, probe) {
  if (!first || !last) return null;
  const start = positionText(first, probe);
  const end = positionText(last, probe);
  return start === end ? start : start + " → " + end;
}

function omissions(item, scope) {
  if (item.omitted === undefined) return null;
  return scope + " omissions " + (item.omitted ?? "unknown");
}

export function metricDetails(entry) {
  return join([entry.identity, entry.status, !entry.units && "Unit unspecified", !label(entry.item.reduction) && "Reduction unknown",
    "Direction " + (entry.direction || "unknown"), entry.support]);
}

export function catalogNotice(page, number) {
  const state = catalogState(page);
  const message = {
    scanning: "Scanning measurements · " + page.scanned_documents + " documents · " + page.scanned_parts + " parts",
    empty: "No matches. Change the search or clear the filters.",
    partial: "Partial scan. Missing evidence may contain matches.",
    results: "Page " + number + " · " + page.items.length + (page.items.length === 1 ? " result" : " results"),
  };
  return join([page.restarted && "Catalog changed. Showing the first page.", message[state],
    page.missing_omitted > 0 && page.missing_omitted + " more gaps"]);
}

export function gapText(gap) {
  return join([gap.rank != null && "Rank " + gap.rank, gap.attempt != null && "Attempt " + gap.attempt,
    words(gap.domain), gap.first != null && gap.first + "–" + gap.last, words(gap.reason),
    gap.fallback === "numeric" && "Numeric attempt order used"]);
}

export function sampleNotice(page, number) {
  return join([page.history === "historical" ? "Historical" : "Resolved", "Page " + number,
    page.status === "available" ? "Ordered within this page" : words(page.status),
    !page.complete && !page.next_page_token && "Partial", omissions(page, "Page"),
    page.projection_omitted && "Withheld " + page.projection_omitted]);
}

export function sampleSelection(page, sample, at) {
  if (isProbeRecord(page.descriptor)) return null;
  const entry = metricEntry(page.descriptor);
  const target = sample.status ? { ...sample, occurrence: true } : sample;
  const complete = page.complete === true && !page.next_page_token;
  let result = stepReading(page.items, target, complete);
  if (page.status !== "available" && result.item?.status !== page.status) result = { status: page.status };
  else if (page.mode === "point" && result.status === "no_sample") result = { status: "unknown" };
  const hit = result.item;
  const reading = hit && sampleValue(hit);
  const { attempt, step, seq, ordinal } = hit ?? sample;
  const position = join([positionText(hit ?? sample), hit?.displaced && "Displaced", !page.complete && "Partial"]);
  const text = join([entry.identity, hit && label(hit.precision),
    hit && (timingNote(hit, page.descriptor, at) || sampleClock(hit)), hit && omissions(hit, "Shared record"), "Read " + utcText(at)]);
  return { value: reading?.value ?? words(result.status), position, id: page.id, generation: page.generation,
    sample: { attempt, step, seq, ordinal }, history: page.history, rank: page.rank, entity: page.descriptor.entity, source: page.descriptor.source,
    status: result.status, item: hit, displaced: hit?.displaced, text, at, expansion: reading?.expansion,
    available: result.status === "available" && Boolean(hit) };
}

export function catalogRetry(error, failures, random) {
  if (error.status && error.status < 500) return null;
  const backoff = Math.min(60000, 5000 * 2 ** failures * (1 + random / 4));
  return Math.max(error.retryAfter || 0, backoff);
}

export function catalogFailure(error, at) {
  return join([failureReason(error), at && "Earlier results from " + utcText(at)]);
}

function failureReason(error) {
  if (error.status === 409) return "The measurement snapshot changed. Choose a measurement from the refreshed catalog.";
  if (error.status === 404) return "This run or rank is unavailable. Check the selection.";
  if (error.code === "busy") return "The server is busy. Retry shortly.";
  return "Measurements unavailable. Check the server and retry.";
}

function decimal(value) {
  return typeof value === "string" && /^-?\d{1,20}$/.test(value);
}

export function measurementMatches(query, page) {
  if (!/^[a-f0-9]{32}$/.test(page.generation) || !Array.isArray(page.items)) return false;
  if (!query.mode) {
    return page.items.length <= 100 && typeof page.scan_in_progress === "boolean" &&
      typeof page.scan_complete === "boolean" && Array.isArray(page.missing_ranges) &&
      !(page.scan_complete && (page.scan_in_progress || page.missing_ranges.length || page.missing_omitted)) &&
      page.items.every((item) => /^[a-f0-9]{64}$/.test(item.id) &&
        (item.reader === "manifest" ? item.rank === null && item.attempt === null :
          Number.isInteger(item.rank) && decimal(item.attempt)) &&
        (query.rank == null || item.rank === Number(query.rank)) &&
        (query.attempt == null || item.attempt === query.attempt));
  }
  const exact = query.mode === "point";
  const matches = (item) => item.attempt === page.descriptor.attempt && decimal(item.step) &&
    (item.ordinal == null || decimal(item.ordinal)) && (item.seq == null || decimal(item.seq)) && (!exact ||
      matchesSample(query, item) && (!item.displaced || page.history === "historical"));
  return page.id === query.id && page.descriptor?.id === query.id && page.rank === query.rank &&
    page.descriptor.rank === query.rank && page.mode === query.mode && page.resolution === "exact" &&
    page.history === (query.attempt == null ? "resolved" : "historical") &&
    (query.attempt == null || page.descriptor.attempt === query.attempt) &&
    page.items.length <= (exact ? 1 : 256) && page.items.every(matches) &&
    !(exact && page.status === "available" && page.items.length !== 1);
}

export function catalogAccess(state, generation, draft, pending, hasTable = false) {
  const { query, pin, selected } = state;
  const changed = (request) => request && !request.mode && (request.error ||
    request.q !== query.q || request.rank !== query.rank || request.attempt !== query.attempt);
  const locked = Boolean(changed(draft) || changed(pending));
  const previous = Boolean(selected && (selected.generation !== generation || state.conflict));
  const historical = Boolean(pin && (pin.stale || pin.generation !== generation || state.conflict));
  const id = !previous && selected ? selected.id : null;
  return {
    locked, previous, historical, selected: id,
    pinLabel: join([historical && "Previous snapshot", pin?.available && "Pinned"]),
    conflict: state.conflict,
    marker: !historical && pin?.available && pin.id === id &&
      (pin.history === "historical" ? selected?.history === pin.sample.attempt : selected?.history == null) ? sampleKey(pin.sample) : null,
    applied: join([isolate(query.q) || "All measurements", query.rank && "Rank " + query.rank,
      query.attempt && "Attempt " + query.attempt]),
    prior: previous && join(["Previous table", !hasTable && selected.description, "Read " + utcText(selected.at),
      !state.conflict && "The snapshot changed. These rows may be out of date."]),
  };
}
