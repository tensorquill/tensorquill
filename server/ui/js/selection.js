/** @import { RowsPage } from "../../types/api" */
/** @import { Context, Stale, WorkspaceData, WorkspaceState } from "../../types/app" */
/** @import { Inspection, InspectionPoint, LoadPoint, LocatePoint, Selection, SelectionAction, StepRange } from "../../types/selection" */
/** @typedef {(state: Selection) => void} Listener */

import { apiPath, queryPath, read } from "./api.js";
import { answersObservation, matchesFinding, removedOccurrence, storedTip, trainingRow, displacedBasis, inspectionBasis, sameObservation, selectUpdate } from "./logic/selection.js";

// The run retains its selection. Only the mounted view owns work and subscriptions.
/**
 * @param {WorkspaceState} owner
 * @param {Context} ctx
 * @param {Pick<typeof globalThis, "requestAnimationFrame" | "cancelAnimationFrame" | "setTimeout" | "clearTimeout">} [clock]
 * @returns {Inspection}
 */
export function inspection(owner, ctx, clock = globalThis) {
  owner.inspection ??= {};
  const current = () => owner.inspection ??= {};
  /** @type {Set<Listener>} */
  const listeners = new Set();
  /** @type {number | null | undefined} */
  let frame;
  /** @type {{ point: InspectionPoint, load?: LoadPoint } | null | undefined} */
  let queued;
  /** @type {number | null | undefined} */
  let delay;
  /** @type {AbortController | undefined} */
  let request;
  /** @type {(() => boolean) | null | undefined} */
  let committing;
  /** @type {InspectionPoint | null | undefined} */
  let checking;
  let uncertain = false;
  let watching = true;
  let checkingLive = false;
  let closed = false;
  /** @type {import("../../types/evidence").JoinedRank[] | undefined} */
  let ranks;
  /** @type {WorkspaceData | undefined} */
  let snapshot;
  /** @param {number} rank */
  const basisFor = (rank) => inspectionBasis(ranks, rank,
    snapshot && "starts" in snapshot ? storedTip(snapshot, rank) : null);
  /** @param {InspectionPoint} point */
  function bind(point) {
    const basis = basisFor(point.rank);
    if (!basis || basis.changed || displacedBasis(point.basis, basis)) return null;
    if (!point.members) return { ...point, basis };
    const members = [];
    for (const member of point.members) {
      const now = basisFor(member.rank);
      // A resolved prefix can have an older owner than the live rank at read time.
      const resolved = point.history === "resolved" && point.generation &&
        (point.status === "no_sample" || point.contributors?.some(c => c.rank === member.rank && c.attempt === member.attempt));
      if (!now || now.changed || displacedBasis(member.basis, now) || !resolved && String(now.attempt) !== member.attempt ||
          ranks?.find((row) => row.rank === member.rank)?.entry?.capture_stopped) return null;
      members.push({ ...member, basis: now });
    }
    return { ...point, basis, members };
  }
  /** @type {AbortSignal | undefined} */
  let verified;

  /** @type {{run: string, signal: AbortSignal, targets: Set<InspectionPoint>, release: () => void} | undefined} */
  let mounted;
  /** @param {InspectionPoint} point */
  const checkpoint = point => point.history === "historical" && point.occurrence?.startsWith("checkpoint/");
  /** @param {InspectionPoint | null | undefined} point */
  const historical = point => !!point && mounted?.signal === ctx.signal && mounted?.targets.has(point);

  // Only rows of the mounted recovery window supply their own historical basis.
  /** @param {string} run @param {string} generation @param {readonly InspectionPoint[]} points */
  function history(run, generation, points) {
    if (!active() || !generation || snapshot && "runId" in snapshot && snapshot.runId !== run) return () => {};
    mounted?.release();
    const targets = new Set(points.filter(point => point.run === run && point.generation === generation &&
      checkpoint(point) && point.id && point.sample.occurrence && point.sample.attempt != null && !point.stale && !point.pending &&
      point.occurrence?.startsWith("checkpoint/" + point.rank + "/" + point.sample.attempt + "/")));
    function release() {
      if (mounted?.targets !== targets) return;
      mounted = undefined;
      const { pin, preview } = current();
      if (queued && targets.has(queued.point) || pin && targets.has(pin) || preview && targets.has(preview)) cancel(false);
      if (pin && targets.has(pin)) publish({ ...current(), pin: { ...pin, stale: true } });
      else if (preview && targets.has(preview)) publish({ ...current(), preview: null });
    }
    mounted = { run, signal: ctx.signal, targets, release };
    const { pin } = current();
    if (pin?.stale && checkpoint(pin)) {
      const prior = { ...pin, generation };
      const replacement = points.find(point => targets.has(point) && sameObservation(prior, point));
      if (replacement) {
        cancel(false);
        publish({ ...current(), pin: replacement });
      }
    }
    return release;
  }

  /** @param {WorkspaceData} data @param {Stale | null} [failed] */
  function observe(data, failed) {
    if (closed) return;
    if (mounted && (failed || mounted.signal !== ctx.signal || "runId" in data && data.runId !== mounted.run)) mounted.release();
    verified = ctx.signal;
    ranks = data.ranks;
    snapshot = data;
    const { pin, preview } = current();
    /** @param {InspectionPoint | null | undefined} target */
    const stale = (target) => {
      if (!target || target.stale || !ranks || historical(target)) return false;
      return !bind(target);
    };
    watching = data.status !== null && data.status?.server_running !== false && data.status?.summary !== "server_stopped";
    uncertain = !!failed || data.old || "stepsChanged" in data && data.stepsChanged ||
      data.status === null && "statusMissing" in data &&
      (!data.statusMissing || data.ranks.some((rank) => rank.attempt !== null || rank.last_step !== null));
    const retained = current().previous ?? pin;
    if (retained && !retained.removed && removedOccurrence(retained, data.incidents)) {
      cancel(false);
      return publish({ pin: { ...retained, removed: true, pending: false, stale: true }, preview: null, following: false });
    }
    if (uncertain || !watching && (current().following || checkingLive) || stale(pin) || stale(preview) || stale(checking)) {
      if (!historical(pin) && !historical(preview)) return choose("invalidate");
      cancel(false);
      if (preview && !historical(preview)) publish({ ...current(), preview: null });
      return;
    }
    if (!ranks) return;
    /** @param {InspectionPoint | null | undefined} target */
    const advance = (target) => target && !target.stale && !historical(target) ? bind(target) : target;
    owner.inspection = { ...current(), pin: advance(pin), preview: advance(preview) };
  }
  const active = () => !closed && ctx.current();

  const ready = () => active() && !uncertain && verified === ctx.signal;

  /** @param {Listener} draw */
  function watch(draw) {
    listeners.add(draw);
    draw(current());
    return () => listeners.delete(draw);
  }

  /** @param {Selection} state */
  function publish(state) {
    owner.inspection = state;
    for (const draw of listeners) draw(state);
  }

  function cancel(abandon = true) {
    if (closed) return;
    if (frame != null) clock.cancelAnimationFrame(frame);
    if (delay != null) clock.clearTimeout(delay);
    frame = queued = delay = committing = checking = null;
    checkingLive = false;
    request?.abort();
    if (abandon && current().pin?.pending) publish(selectUpdate(current(), "invalidate"));
  }

  ctx.onTeardown?.(() => {
    listeners.clear();
    mounted?.release();
    cancel();
    closed = true;
    if (current().preview && !current().following) owner.inspection = selectUpdate(current(), "escape");
  });

  /**
   * @param {SelectionAction} action
   * @param {InspectionPoint} [point]
   * @param {LoadPoint} [load]
   * @returns {void | Promise<void>}
   */
  function choose(action, point, load) {
    const follow = action === "live" || action === "follow";
    const local = action === "dismiss" || action === "escape";
    if (closed || !local && !ctx.current() || follow && !watching) return;
    if (point && checkpoint(point)) {
      if (!historical(point) || load || action !== "pin" && action !== "preview") return;
    } else if (point && !ready()) return;
    else if (point && ranks) {
      const bound = bind(point);
      if (!bound) return choose("invalidate");
      point = bound;
    }
    const next = selectUpdate(current(), action, point);
    if (next === current()) return;
    cancel(false);
    const wait = action === "live" || (action === "move" || action === "follow") && load;
    if (!wait) {
      const previous = current().previous ?? current().pin;
      publish(action === "pin" && load && point ? { ...next, pin: { ...point, pending: true },
        previous: matchesFinding(point, ctx.place?.selection) && previous?.at != null ? previous : undefined } : next);
    }
    if (!load || !point) return;
    checking = point;
    checkingLive = follow;
    const signal = workSignal();
    const resolve = async () => {
      if (signal.aborted || !active()) return;
      let result;
      try {
        result = await load(point, signal);
      } catch {
        result = null;
      }
      if (signal.aborted || !active()) return;
      checking = null;
      checkingLive = false;
      if (!result && action === "move") return;
      publish(result && answersObservation(point, result)
        ? selectUpdate(next, action, result) : selectUpdate(current(), "invalidate"));
    };
    if (action === "preview") delay = clock.setTimeout(resolve, 100);
    else return resolve();
  }

  /** @returns {AbortSignal} Canceled by either a replacement selection or a hidden view. */
  function workSignal() {
    request = new AbortController();
    return ctx.signal ? AbortSignal.any([ctx.signal, request.signal]) : request.signal;
  }

  /** @param {() => boolean} [pending] */
  function begin(pending) {
    if (!ready()) return AbortSignal.abort();
    cancel();
    committing = pending;
    return workSignal();
  }

  /** @param {LocatePoint} locate @param {LoadPoint} load */
  async function seek(locate, load) {
    if (!ready()) return;
    const signal = begin();
    try {
      const next = await locate(signal);
      if (!signal.aborted && active() && next) return choose("move", next, load);
    } catch {
      if (!signal.aborted && active()) choose("invalidate");
    }
  }

  /** @param {InspectionPoint} point @param {LoadPoint} [load] */
  function hover(point, load) {
    if (current().pin || committing?.()) return;
    if (checkpoint(point) ? !active() || !historical(point) || load : !ready()) return;
    const { following, preview } = current();
    if (!queued && !following && preview && answersObservation(point, preview)) return;
    if (!queued) cancel();
    const previewRequest = { point, load };
    queued = previewRequest;
    if (frame == null) frame = clock.requestAnimationFrame(() => {
      frame = null;
      const last = queued;
      queued = null;
      if (!last) return;
      choose("preview", last.point, last.load);
    });
    return () => {
      if (queued === previewRequest) cancel(false);
    };
  }

  // Refresh the displayed observation without replacing the next pointer frame.
  /** @param {InspectionPoint} previous @param {InspectionPoint|null} next */
  function reconcilePreview(previous, next) {
    const state = current();
    if (!ready() || state.pin || state.preview !== previous) return;
    publish({ ...state, preview: next && ranks ? bind(next) : next });
  }

  return { current, watch, choose, hover, reconcilePreview, cancel, observe, seek, begin, history,
    get ready() { return ready(); },
    get canFollow() { return ready() && watching; },
    get peer() { return owner.peer; },
    set peer(value) { if (active()) owner.peer = value; },
  };
}

// Resolved rows are ordered. Narrow a crowded preceding interval from the right.
/**
 * @param {InspectionPoint} point
 * @param {number} direction
 * @param {StepRange} extent
 * @param {AbortSignal} signal
 */
export async function adjacentTraining(point, direction, extent, signal) {
  const step = Number(point.sample.step);
  if (![step, extent.first, extent.last].every(Number.isSafeInteger)) return null;
  if (point.sample.attempt == null) return null;
  const prefix = apiPath("runs", point.run, "ranks", point.rank, "rows");
  const historical = point.history === "historical";
  const boundary = step < extent.first || step > extent.last;
  let lo = direction < 0 ? extent.first : Math.max(extent.first, step + 1);
  let hi = direction < 0 ? Math.min(step, extent.last + 1) : extent.last + 1;
  let candidate = null;
  while (lo < hi && !signal.aborted) {
    const from = direction > 0 ? lo : Math.max(lo, hi - Math.max(256, Math.ceil((hi - lo) / 2)));
    const query = "page_size=256&from_step=" + from + "&to_step=" + hi + (historical ? "&attempts=all" : "");
    /** @type {RowsPage} */
    let page;
    let token;
    do {
      page = await read(queryPath(prefix, query + (token ? "&page_token=" + encodeURIComponent(token) : "")), { signal, inspection: true });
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
    const row = page.rows[direction > 0 ? 0 : page.rows.length - 1];
    if (row.step < from || row.step >= hi) return null;
    candidate = { ...point, sample: { attempt: point.sample.attempt, step: String(row.step) } };
    if (!trainingRow({ rows: [row] }, candidate)) return null;
    if (direction > 0 || !page.next_page_token) break;
    lo = row.step + 1;
  }
  return candidate?.sample.step ?? null;
}
