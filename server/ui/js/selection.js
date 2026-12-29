import { apiPath, read } from "./api.js";
import { answersObservation, trainingRow, displacedBasis, inspectionBasis, selectUpdate } from "./logic/selection.js";

// The run retains its selection. Only the mounted view owns work and subscriptions.
export function inspection(owner, ctx, clock = globalThis) {
  owner.inspection ??= {};
  const current = () => owner.inspection;
  const listeners = new Set();
  let frame, queued, delay, request, committing;
  let closed = false;
  let ranks;

  function observe(data, failed) {
    if (data.summary) ranks = data.ranks;
    const { pin, preview } = current();
    const stale = (target) => target && !target.stale && ranks && displacedBasis(target.basis, inspectionBasis(ranks, target.rank));
    if (failed || stale(pin) || stale(preview)) return choose("invalidate");
    if (!ranks) return;
    const advance = (target) => target && !target.stale ? { ...target, basis: inspectionBasis(ranks, target.rank) } : target;
    owner.inspection = { ...current(), pin: advance(pin), preview: advance(preview) };
  }
  const active = () => !closed && ctx.current();

  function watch(draw) {
    listeners.add(draw);
    draw(current());
    return () => listeners.delete(draw);
  }

  function publish(state) {
    owner.inspection = state;
    for (const draw of listeners) draw(state);
  }

  function cancel(abandon = true) {
    if (frame != null) clock.cancelAnimationFrame(frame);
    if (delay != null) clock.clearTimeout(delay);
    frame = queued = delay = committing = null;
    request?.abort();
    if (abandon && current().pin?.pending) publish(selectUpdate(current(), "invalidate"));
  }

  ctx.onTeardown?.(() => {
    closed = true;
    listeners.clear();
    cancel();
    if (current().preview && !current().following) owner.inspection = selectUpdate(current(), "escape");
  });

  function choose(action, point, load) {
    if (!active()) return;
    if (point && ranks) point = { ...point, basis: inspectionBasis(ranks, point.rank) };
    const next = selectUpdate(current(), action, point);
    if (next === current()) return;
    cancel(false);
    const wait = action === "live" || (action === "move" || action === "follow") && load;
    if (!wait) publish(action === "pin" && load ? { ...next, pin: { ...point, pending: true } } : next);
    if (!load) return;
    request = new AbortController();
    const { signal } = request;
    async function resolve() {
      if (signal.aborted || !active()) return;
      let result;
      try {
        result = await load(point, signal);
      } catch {
        result = null;
      }
      if (signal.aborted || !active()) return;
      if (!result && action === "move") return;
      publish(result && answersObservation(point, result)
        ? selectUpdate(next, action, result) : selectUpdate(current(), "invalidate"));
    }
    if (action === "preview") delay = clock.setTimeout(resolve, 100);
    else return resolve();
  }

  function begin(pending) {
    cancel();
    committing = pending;
    request = new AbortController();
    return request.signal;
  }

  async function seek(locate, load) {
    if (!active()) return;
    const signal = begin();
    try {
      const next = await locate(signal);
      if (!signal.aborted && active() && next) return choose("move", next, load);
    } catch {
      if (!signal.aborted && active()) choose("invalidate");
    }
  }

  function hover(point, load) {
    if (!active() || current().pin || committing?.()) return;
    if (!queued && !current().following && current().preview && answersObservation(point, current().preview)) return;
    if (!queued) cancel();
    queued = { point, load };
    if (frame == null) frame = clock.requestAnimationFrame(() => {
      frame = null;
      const last = queued;
      queued = null;
      if (!last) return;
      choose("preview", last.point, last.load);
    });
  }

  return { current, watch, choose, hover, cancel, observe, seek, begin,
    get peer() { return owner.peer; },
    set peer(value) { owner.peer = value; },
  };
}

// Resolved rows are ordered. Narrow a crowded preceding interval from the right.
export async function adjacentTraining(point, direction, extent, signal) {
  const step = Number(point.sample.step);
  if (![step, extent.first, extent.last].every(Number.isSafeInteger)) return null;
  if (point.sample.attempt == null) return null;
  const prefix = apiPath("runs", point.run, "ranks", point.rank);
  const historical = point.history === "historical";
  const boundary = step < extent.first || step > extent.last;
  let lo = direction < 0 ? extent.first : Math.max(extent.first, step + 1);
  let hi = direction < 0 ? Math.min(step, extent.last + 1) : extent.last + 1;
  let candidate = null;
  while (lo < hi && !signal.aborted) {
    const from = direction > 0 ? lo : Math.max(lo, hi - Math.max(256, Math.ceil((hi - lo) / 2)));
    const path = prefix + "/rows?page_size=256&from_step=" + from + "&to_step=" + hi + (historical ? "&attempts=all" : "");
    let page, token;
    do {
      page = await read(path + (token ? "&page_token=" + encodeURIComponent(token) : ""), { signal });
      if (signal.aborted || token && token === page.next_page_token) return null;
      if (historical || boundary) {
        page.rows = page.rows.filter((row) => String(row.attempt) === point.sample.attempt);
      }
      token = page.next_page_token;
    } while (token && !page.rows.length);
    if (!page.rows.length) {
      hi = from;
      continue;
    }
    const row = direction > 0 ? page.rows[0] : page.rows.at(-1);
    if (row.step < from || row.step >= hi) return null;
    candidate = { ...point, sample: { attempt: point.sample.attempt, step: String(row.step) } };
    if (!trainingRow({ rows: [row] }, candidate)) return null;
    if (direction > 0 || !page.next_page_token) break;
    lo = row.step + 1;
  }
  return candidate?.sample.step ?? null;
}
