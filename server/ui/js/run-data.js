/** @import { ApiPath, RowsPage, StatusClock } from "../../types/api" */
/** @import { FirstRow, RankAttempts, RunBase, RunData, Segment } from "../../types/app" */
/** @import { FirstThresholds, Incident, JoinedRank, Reading, Report, ReportSummary } from "../../types/evidence" */
/**
 * @typedef {{ signal?: AbortSignal, current?(): boolean, selectedRank?: number, reports?: boolean, attempts?: boolean, incident?: string, wait?: number }} LoadOptions
 * @typedef {{ starts: number[], ends: number[] }} Hints
 * @typedef {{ starts?: (FirstRow | null)[], signal?: AbortSignal, disputed: number[], reports: boolean, attempts: boolean, wait: number }} Wanted
 * @typedef {{ rank: number, key: string }} AttemptRequest
 * @typedef {AttemptRequest & { attempt: number | null, summary: ReportSummary, storedStep: number | null, disputed: boolean }} ReportRequest
 * @typedef {{ key: string, at: number, tries: number, failed: unknown }} ReadRecord
 * @typedef {{ current: true, report: Report, failed: null, unmatched: false }
 *   | { current: false, report: Report | null, failed: unknown, unmatched: boolean }} ReportResult
 * @typedef {ReadRecord & ReportResult & { attempt: number | null, successfulAt: number | null, limited?: boolean }} ReportRecord
 * @typedef {ReadRecord & { segments: Segment[] | null }} AttemptRecord
 * @typedef {NonNullable<ReturnType<FirstThresholds["get"]>>} FirstThreshold
 * @typedef {{ step?: number | null, count?: number, rebuilds?: number | null, mixed: boolean, first?: string, revision: number }} History
 * @typedef {ReturnType<typeof rowsProbe>} Probe
 */
import { apiPath, queryPath, decodedCache, limited, read, ReadFailure } from "./api.js";
import { reporter } from "./dom.js";
import {
  comparisonChanged, failureReport, findIncident, firstStepRanks, firstStored, hasCurrentReport, incidentEvidence, joinRanks, judgedRanks, judgedThrough, mergeIncidents, omittedRanks, displayStatus, reportMatches,
  captureReading, statusLook, stepsChanged, summaryRanks, thresholdsChanged, trainingRange,
} from "./logic.js";

export const PAGE_RANKS = 16;
const WIDTH = 2;
const WAIT_MS = 1500;
export const RETRY_MS = 10000;
const RETRIES = 3;
const ATTEMPTS_KEPT = 4;

/** @type {Map<string, ReturnType<typeof statusLook>>} */
const looks = new Map();

/** @param {Pick<ReadonlySet<string>, "has">} runs */
export function retainLooks(runs) {
  for (const run of looks.keys()) if (!runs.has(run)) looks.delete(run);
}

// Whether the status of a run, just read, has stopped coming (`statusLook`). `state` is what the read API gives with it.
/** @param {string} runId @param {StatusClock | null} status @param {string | null} [state] @param {string | null} [detailState] */
export function statusOld(runId, status, state, detailState) {
  looks.set(runId, statusLook(looks.get(runId), status, Date.now(), state, detailState));
  return Boolean(looks.get(runId)?.old);
}

// Whether that status is called old by a clock alone so far.
/** @param {string} runId */
export function oldByClock(runId) {
  return Boolean(looks.get(runId)?.byClock);
}

/**
 * A failure makes the other parts of this snapshot unusable.
 * @param {string} runId
 * @param {AbortSignal} [owner]
 */
export async function readRunHead(runId, owner) {
  const snapshot = new AbortController();
  const signal = owner ? AbortSignal.any([owner, snapshot.signal]) : snapshot.signal;
  try {
    let statusMissing = false;
    const [summary, status, incidents] = await Promise.all([
      read(apiPath("runs", runId), { signal }),
      read(apiPath("runs", runId, "status"), { signal }).catch((error) => {
        if (!(error instanceof ReadFailure && error.status === 404 && error.code === "not_found")) throw error;
        statusMissing = true;
        return null;
      }),
      read(apiPath("runs", runId, "incidents"), { signal }),
    ]);
    const wrongSummary = summary.run_id != null && summary.run_id !== runId;
    const wrongStatus = !!status && typeof status === "object" && "run_id" in status && status.run_id != null && status.run_id !== runId;
    const wrongList = incidents?.run_id != null && incidents.run_id !== runId;
    /** @type {import("../../types/api").RunSummary} */
    const owned = wrongSummary ? { run_id: runId, run_id_source: null, name: null, project: null, manifest: null, state: null, ranks: [],
      world_size: null, last_step: null, status_written_ms: null, incidents: {}, kind_checks: {}, first_incident: null } : summary;
    return /** @type {const} */ ([owned, wrongStatus ? null : status, wrongList ? { run_id: runId, incidents: [] } : incidents,
      statusMissing, wrongSummary || wrongStatus || wrongList]);
  } catch (error) {
    snapshot.abort();
    throw error;
  }
}

/** @param {string} runId @param {LoadOptions} [options] @returns {Promise<RunData | null>} */
export async function loadRun(runId, options) {
  const signal = options?.signal;
  const current = () => !signal?.aborted && (options?.current?.() ?? true);
  const withReports = !options || options.reports !== false;
  const withAttempts = Boolean(options && options.attempts);
  const [summary, answered, listed, statusMissing, foreign] = await readRunHead(runId, signal);
  if (!current()) return null;
  const { status, notRead } = displayStatus(answered);
  const old = statusOld(runId, status, summary.state);
  const held = Array.isArray(summary.ranks) ? summary.ranks : [];
  const joined = joinRanks(held, status);
  const changed = foreign || stepsChanged(summary, status, joined);
  const ranks = withReports ? joined : summaryRanks(joined, changed || omittedRanks(summary, status));
  const judgedRanks = ranks.filter(hasCurrentReport);
  const incidents = mergeIncidents(listed && Array.isArray(listed.incidents) ? listed.incidents : [], status,
    held.map((rank) => ({ ...rank.report, rank: rank.rank })));
  const shown = options && options.incident ? incidents[findIncident(incidents, options.incident)] : null;
  const starts = await firstRows(runId, ranks, incidents, shown, signal, statusMissing ? options?.selectedRank : undefined);
  if (!current()) return null;
  const lowest = starts[0] || null;
  const source = { state: summary.state, status_written_ms: summary.status_written_ms };
  const capture = captureReading(source, status, old, notRead);
  /** @type {RunBase} */
  const base = {
    runId,
    statusMissing,
    source,
    capture,
    summary: { ...summary, state: capture.state, ranks_omitted: omittedRanks(summary, status) },
    status,
    notRead,
    old,
    ranks,
    stepsChanged: changed,
    listed,
    incidents,
    starts,
    ...trainingRange({ summary, status, starts }),
    storedRank: lowest ? lowest.rank : null,
    hasJudge: judgedRanks.length > 0,
    withReports,
    withAttempts,
    readAt: Date.now(),
  };
  if (withReports || withAttempts) {
    const reader = readerFor(runId);
    // A report kept from an earlier read that the incident list just read contradicts is asked for again, once for this read of the run.
    const seen = withReports ? reader.reportsNow(ranks).reports : [];
    const disputed = thresholdsChanged(ranks, seen) ? seen.map((report) => report.rank)
      : withReports ? incidentEvidence(listed, summary, status, seen).disputed : [];
    await reader.want(ranks, { signal, reports: withReports, attempts: withAttempts, starts, disputed, wait: options && typeof options.wait === "number" ? options.wait : WAIT_MS });
    return current() ? withReads(base, reader) : null;
  }
  return withReads(base);
}

// Where the ranks that tell a run's beginning (`firstStepRanks`) begin, the lowest numbered first: { rank, attempt, step, through } of each, or
// null for one with no row. The lowest one's row is needed; another's that cannot be read is { rank, failed }, and is left out.
/**
 * @param {string} runId
 * @param {JoinedRank[]} ranks
 * @param {Incident[]} incidents
 * @param {Incident | null} shown
 * @param {AbortSignal} [signal]
 * @param {number} [selectedRank]
 * @returns {Promise<(FirstRow | null)[]>}
 */
export function firstRows(runId, ranks, incidents, shown, signal, selectedRank) {
  const asked = firstStepRanks(ranks, incidents, shown);
  if (selectedRank != null && !asked.includes(selectedRank) && ranks.some((row) => row.rank === selectedRank)) asked.push(selectedRank);
  return Promise.all(asked.map((rank, at) => {
    const start = rankStart(runId, rank, signal);
    return at ? start.catch((failed) => ({ rank, failed })) : start;
  }));
}

/** @param {string} runId @param {number} rank @param {AbortSignal} [signal] */
export async function rankStart(runId, rank, signal) {
  const page = await read(queryPath(apiPath("runs", runId, "ranks", rank, "rows"), "page_size=1"), { missing: true, signal });
  const row = page && Array.isArray(page.rows) && page.rows[0];
  if (!row) return null;
  const matches = row.run_id === runId && row.rank === rank && Number.isSafeInteger(row.attempt);
  return { rank, attempt: row.attempt, step: row.step, through: page.stored_through?.step,
    storedAttempt: matches ? page.stored_through?.attempt : undefined };
}

/** @param {number} total @returns {Reading} */
function unread(total) {
  return { total, read: 0, failed: [], pending: total, earlier: [] };
}

/** @param {RunBase} data @param {RunReader} [given] @returns {RunData} */
export function withReads(data, given) {
  const reader = given || readers.get(data.runId);
  const omitted = typeof data.summary.ranks_omitted === "number" && data.summary.ranks_omitted > 0 ? data.summary.ranks_omitted : 0;
  const reports = !data.withReports ? { reports: [], reading: unread(0) }
    : reader ? reader.reportsNow(data.ranks) : { reports: [], reading: unread(data.ranks.filter(hasCurrentReport).length) };
  const attempts = !data.withAttempts ? { attempts: [], reading: unread(0) }
    : reader ? reader.attemptsNow(data.ranks) : { attempts: [], reading: unread(data.ranks.length) };
  attempts.reading.omitted = data.withAttempts ? omitted : 0;
  // Before the run's first status the page says what its lowest rank stores, not what the run does.
  const known = typeof data.summary.last_step === "number";
  const first = data.last === null ? null : Math.min(data.last, known ? firstStored(data.starts, attempts.attempts) : firstStored(data.starts.slice(0, 1), []));
  const evidence = incidentEvidence(data.listed, data.summary, data.status, reports.reports);
  return Object.assign({}, data, {
    incidents: evidence.incidents,
    pending: data.stepsChanged || evidence.pending || reports.unmatched === true || comparisonChanged(data.summary, data.status, data.ranks) ||
      thresholdsChanged(data.ranks, reports.reports),
    first,
    judged: data.last === null ? null : judgedThrough(judgedRanks(data.ranks, reports.reports), data.last, first, reports.reading),
    reports: reports.reports,
    reading: Object.assign({ omitted }, reports.reading),
    attempts: attempts.attempts,
    attemptsReading: attempts.reading,
    firstThresholds: reader ? reader.firstThresholds() : new Map(),
  });
}

/** @param {string} runId @param {() => void} listener @param {(error: unknown) => void} [failed] */
export function listenReads(runId, listener, failed) {
  // A read still draining after the last listener left belongs to the old view.
  const old = readers.get(runId);
  if (old && !old.listeners.size && old.pass) readers.delete(runId);
  return readerFor(runId).listen(listener, failed);
}

/** @type {Map<string, RunReader>} */
const readers = new Map();

/** @param {string} runId @param {typeof read} [reader] */
export function readerFor(runId, reader) {
  if (!readers.has(runId)) readers.set(runId, new RunReader(runId, reader || read));
  return /** @type {RunReader} */ (readers.get(runId));
}

export function forgetReaders() {
  for (const reader of readers.values()) reader.stop();
  readers.clear();
}

export function readersKept() {
  return readers.size;
}

/** @param {JoinedRank} rank */
function reportKey(rank) {
  return JSON.stringify(rank.report || null);
}

/** @param {JoinedRank} rank */
function reportAttempt(rank) {
  return rank.report && typeof rank.report.attempt === "number" ? rank.report.attempt : null;
}

/** @param {JoinedRank} rank @param {number} [revision] */
function attemptKey(rank, revision) {
  const entry = rank.entry || {};
  return [revision, rank.attempt, entry.attempt, entry.attempt_without_steps === true, typeof rank.last_step === "number"].join("|");
}

/** @param {ReadRecord | undefined} held @param {AttemptRequest} want */
function retryAt(held, want) {
  return held?.key === want.key && held.failed && held.tries <= RETRIES ?
    held.at + Math.max(RETRY_MS, /** @type {{retryAfter?: number}} */ (held.failed).retryAfter || 0) : Infinity;
}

class RunReader {
  /** @param {string} runId @param {typeof read} readFn */
  constructor(runId, readFn) {
    this.runId = runId;
    this.read = readFn;
    /** @type {Map<number, ReportRecord>} */
    this.reports = new Map();
    /** @type {ReturnType<typeof decodedCache<number, [Report, FirstThreshold | null | undefined]>>} */
    this.saved = decodedCache();
    /** @type {Map<number, FirstThreshold | null>} */
    this.firsts = new Map();
    /** @type {Map<number, AttemptRecord>} */
    this.attempts = new Map();
    /** @type {Map<number, History>} */
    this.histories = new Map();
    /** @type {{ reports: ReportRequest[], attempts: AttemptRequest[] }} */
    this.wanted = { reports: [], attempts: [] };
    this.pass = null;
    /** @type {Map<() => void, ((error: unknown) => void) | null>} */
    this.listeners = new Map();
    this.report = reporter();
    /** @type {Hints} */
    this.hints = { starts: [], ends: [] };
    this.timer = null;
    this.waiting = 0;
  }

  /** @param {() => void} listener @param {(error: unknown) => void} [failed] */
  listen(listener, failed) {
    this.listeners.set(listener, typeof failed === "function" ? failed : null);
    return () => {
      this.listeners.delete(listener);
      this.release();
    };
  }

  stop() {
    this.listeners.clear();
    this.saved.clear();
    clearTimeout(this.timer ?? undefined);
    this.timer = null;
  }

  release() {
    if (this.listeners.size || this.waiting || this.pass) return;
    this.stop();
    if (readers.get(this.runId) === this) readers.delete(this.runId);
  }

  /** @param {JoinedRank[]} ranks @param {Wanted} options */
  want(ranks, options) {
    if (options.signal !== this.signal) {
      /** @type {AbortSignal | undefined} */
      this.signal = options.signal;
      this.signal?.addEventListener("abort", () => {
        clearTimeout(this.timer ?? undefined);
        this.timer = null;
      }, { once: true });
    }
    // A changed group can mean the representative's report changed while its own group
    // number, attempt and step stayed the same. Retire the whole comparison together.
    if (options.reports) {
      const groups = JSON.stringify(ranks.map(({ rank, report }) => [rank, report?.threshold_group]));
      if (groups !== this.groups) {
        /** @type {string | undefined} */
        this.groups = groups;
        this.reports = new Map();
      }
    }
    this.wanted.reports = options.reports
      ? ranks.filter(hasCurrentReport).map((rank) => ({ rank: rank.rank, key: reportKey(rank), attempt: reportAttempt(rank), summary: rank.report, storedStep: rank.last_step,
        disputed: options.disputed.includes(rank.rank) }))
      : [];
    this.wanted.attempts = options.attempts ? ranks.map((rank) => {
      // Re-read the intervals after an earlier part arrives, without probing on each forward step.
      const previous = this.histories.get(rank.rank);
      const step = rank.report?.last_step;
      const count = rank.report?.training_parts;
      const rebuilds = rank.report?.rebuilds;
      const mixed = rank.report?.history_changed === true;
      const start = options.starts?.find((row) => row?.rank === rank.rank && !row.failed);
      const first = start ? [start.attempt, start.step].join("|") : previous?.first;
      // When the step advances, one new part accounts for that advance.
      // With several, an earlier attempt may have arrived before a judge restart.
      const changed = previous && ((mixed && !previous.mixed) || (first && previous.first && first !== previous.first) ||
        (rebuilds !== undefined && previous.rebuilds !== undefined && rebuilds !== previous.rebuilds) ||
        (count !== previous.count && (Number(step) <= Number(previous.step) || Number(count) - Number(previous.count) > 1)));
      const revision = (previous?.revision || 0) + (changed ? 1 : 0);
      this.histories.set(rank.rank, { step, count, rebuilds, mixed, first, revision });
      return { rank: rank.rank, key: attemptKey(rank, revision) };
    }) : [];
    this.waiting += 1;
    const pass = this.start();
    /** @type {number | null} */
    let timer = null;
    const waited = new Promise((resolve) => {
      timer = setTimeout(resolve, options.wait || 0);
    });
    return Promise.race([pass, waited]).then(() => {
      clearTimeout(timer ?? undefined);
      this.waiting -= 1;
      this.release();
    });
  }

  start() {
    if (!this.pass) {
      this.pass = this.run().finally(() => {
        this.pass = null;
        this.again();
        this.release();
      });
    }
    return this.pass;
  }

  async run() {
    for (;;) {
      if (this.signal?.aborted || !this.listeners.size && !this.waiting) return;
      const { signal } = this;
      const page = this.page(Date.now());
      if (!page.length) return;
      await limited(page, WIDTH);
      if (!signal?.aborted) this.notify();
    }
  }

  notify() {
    if (this.signal?.aborted) return;
    for (const [listener, failed] of [...this.listeners]) {
      try {
        listener();
      } catch (error) {
        this.report(failureReport("listener", error), error);
        if (failed) {
          try {
            failed(error);
          } catch (again) {
            this.report(failureReport("draw", again), again);
          }
        }
      }
    }
  }

  again() {
    clearTimeout(this.timer ?? undefined);
    this.timer = null;
    if (!this.listeners.size || this.signal?.aborted) return;
    let due = Infinity;
    for (const want of this.wanted.reports) due = Math.min(due, retryAt(this.reports.get(want.rank), want));
    for (const want of this.wanted.attempts) due = Math.min(due, retryAt(this.attempts.get(want.rank), want));
    if (Number.isFinite(due)) this.timer = setTimeout(() => this.start(), Math.max(0, due - Date.now()));
  }

  /** @param {number} now */
  page(now) {
    const { signal } = this;
    /** @param {ReadRecord | undefined} held @param {AttemptRequest} want */
    const pending = (held, want) => !held || held.key !== want.key || now >= retryAt(held, want);
    const reports = [];
    const cache = this.reports;
    for (const want of this.wanted.reports) {
      if (reports.length >= PAGE_RANKS) break;
      const held = this.reports.get(want.rank);
      if (pending(held, want) || (want.disputed && held?.current)) reports.push(() => this.readReport(want, held, cache, signal));
    }
    const attempts = [];
    for (const want of this.wanted.attempts) {
      if (attempts.length >= PAGE_RANKS) break;
      const held = this.attempts.get(want.rank);
      if (pending(held, want)) attempts.push(() => this.readAttempts(want, held, signal));
    }
    const kept = Math.min(attempts.length, Math.max(ATTEMPTS_KEPT, PAGE_RANKS - reports.length));
    return [...reports.slice(0, PAGE_RANKS - kept), ...attempts.slice(0, kept)];
  }

  /**
   * @param {ReportRequest} want
   * @param {ReportRecord | undefined} held
   * @param {Map<number, ReportRecord>} cache
   * @param {AbortSignal} [signal]
   */
  async readReport(want, held, cache, signal) {
    if (cache !== this.reports || signal?.aborted) return;
    // A report that was read and is asked for again (`disputed`) is asked for once, and a failure of that read is its first.
    const tries = held && held.key === want.key && !held.current ? held.tries + 1 : 1;
    const kept = held && held.report && held.attempt === want.attempt ? held.report : null;
    want.disputed = false;
    /** @type {ReportResult} */
    let entry;
    try {
      const report = await this.read(apiPath("runs", this.runId, "ranks", want.rank, "report"), { missing: true, signal });
      if (signal?.aborted) return;
      if (!report) throw new Error("no report");
      entry = (report.run_id == null || report.run_id === this.runId) && reportMatches(report, want.summary, want.rank, want.storedStep)
        ? { report: { rank: want.rank, .../** @type {Omit<Report, "rank">} */ (report) }, current: true, failed: null, unmatched: false }
        : { report: kept, current: false, failed: new Error("the report read is not the one the run's summary names"), unmatched: true };
      // The thresholds of the first report of each rank read while the reader lives, never replaced by a newer report's.
      if (cache === this.reports && entry.current && !this.firsts.has(want.rank)) this.firsts.set(want.rank, { thresholds: report.thresholds, at: Date.now() });
    } catch (error) {
      entry = { report: kept, current: false, failed: error, unmatched: false };
    }
    if (signal?.aborted) return;
    const at = Date.now();
    const successfulAt = entry.current ? at : kept && held ? held.successfulAt : null;
    if (cache !== this.reports) return;
    /** @type {ReportRecord} */
    const record = { key: want.key, attempt: want.attempt, tries, at, successfulAt, ...entry };
    cache.set(want.rank, record);
    if (record.report) {
      this.saved.set(want.rank, [record.report, this.firsts.get(want.rank)], () => {
        record.report = null;
        this.firsts.set(want.rank, null);
        if (record.current) {
          /** @type {ReportRecord} */ (record).current = false;
          record.limited = true;
        }
        if (!this.pass && !this.retiring) {
          this.retiring = true;
          queueMicrotask(() => {
            this.retiring = false;
            this.notify();
          });
        }
      });
    }
  }

  /** @param {AttemptRequest} want @param {AttemptRecord | undefined} held @param {AbortSignal} [signal] */
  async readAttempts(want, held, signal) {
    if (signal?.aborted) return;
    const tries = held && held.key === want.key ? held.tries + 1 : 1;
    try {
      const segments = await rankAttempts(rowsProbe((path) => this.read(path, { signal }), this.runId, want.rank), this.hints);
      if (signal?.aborted) return;
      this.attempts.set(want.rank, { key: want.key, segments, failed: null, tries, at: Date.now() });
    } catch (error) {
      if (signal?.aborted) return;
      this.attempts.set(want.rank, { key: want.key, segments: null, failed: error, tries, at: Date.now() });
    }
  }

  firstThresholds() {
    return this.firsts;
  }

  /** @param {JoinedRank[]} ranks @returns {{ reports: Report[], unmatched?: boolean, reading: Reading }} */
  reportsNow(ranks) {
    const reports = [];
    const failed = [];
    const earlier = [];
    const limited = [];
    let unmatched = false;
    let read = 0;
    let pending = 0;
    const current = ranks.filter(hasCurrentReport);
    for (const rank of current) {
      const held = this.reports.get(rank.rank);
      const same = held !== undefined && held.key === reportKey(rank);
      if (same && held.limited) {
        limited.push(rank.rank);
        failed.push(rank.rank);
        continue;
      }
      if (held?.report) this.saved.get(rank.rank);
      if (same && held.current) {
        reports.push(held.report);
        read += 1;
        continue;
      }
      if (same && held.unmatched) unmatched = true;
      if (same && held.failed && !(held.unmatched && held.tries <= RETRIES)) failed.push(rank.rank);
      else pending += 1;
      if (held && held.report && held.attempt === reportAttempt(rank) &&
          (held.report.last_step !== rank.report.last_step || held.report.training_parts === rank.report.training_parts)) {
        reports.push(held.report);
        earlier.push({ rank: rank.rank, step: held.report.last_step, at: held.successfulAt });
      }
    }
    return { reports, unmatched, reading: { total: current.length, read, failed, pending, earlier, ...(limited.length && { limited }) } };
  }

  /** @param {JoinedRank[]} ranks @returns {{ attempts: RankAttempts[], reading: Reading }} */
  attemptsNow(ranks) {
    const attempts = [];
    const failed = [];
    let pending = 0;
    for (const rank of ranks) {
      const held = this.attempts.get(rank.rank);
      const key = attemptKey(rank, this.histories.get(rank.rank)?.revision);
      if (held && held.key === key && held.failed) failed.push(rank.rank);
      else if (held && held.key === key && held.segments) attempts.push({ rank: rank.rank, segments: held.segments });
      else pending += 1;
    }
    return { attempts, reading: { total: ranks.length, read: attempts.length, failed, pending } };
  }
}

/** @param {(path: ApiPath<"rows">) => Promise<RowsPage>} readFn @param {string} runId @param {number} rank */
export function rowsProbe(readFn, runId, rank) {
  const base = apiPath("runs", runId, "ranks", rank, "rows");
  /** @param {RowsPage} page */
  const row = (page) => (page && Array.isArray(page.rows) && page.rows.length &&
    typeof page.rows[0].step === "number" ? { attempt: page.rows[0].attempt, step: page.rows[0].step } : null);
  return {
    async head() {
      const page = await readFn(queryPath(base, "page_size=1&attempts=all"));
      const stored = page && page.stored_through && typeof page.stored_through.step === "number" ? page.stored_through : null;
      return { first: row(page), stored };
    },
    /** @param {number | null} from */
    async resolved(from) {
      return row(await readFn(queryPath(base, "page_size=1" + (from === null ? "" : "&from_step=" + from))));
    },
    /** @param {number} from @param {number} to */
    async all(from, to) {
      return row(await readFn(queryPath(base, "page_size=1&attempts=all&from_step=" + from + "&to_step=" + to)));
    },
  };
}

const MOST_ATTEMPTS = 64;
// More than halving any range of steps takes. From 2^53 on a step plus one can be the same number, and the range may not get smaller.
const MOST_TURNS = 64;

/** @param {Probe} probe @param {Hints} [hints] @returns {Promise<Segment[]>} */
export async function rankAttempts(probe, hints) {
  const hint = hints || { starts: [], ends: [] };
  const head = await probe.head();
  if (!head.first || !head.stored) return [];
  const newest = head.stored.attempt;
  const lastStep = head.stored.step;
  if (head.first.attempt === newest) return [{ attempt: newest, first: head.first.step, replaced: null }];
  let at = await probe.resolved(null);
  if (!at) return [];
  /** @type {Segment[]} */
  const segments = [{ attempt: at.attempt, first: at.step, replaced: null }];
  while (at.attempt !== newest && segments.length < MOST_ATTEMPTS) {
    const next = await firstChange(probe, at, lastStep, hint.starts);
    if (!next) break;
    segments.push({ attempt: next.attempt, first: next.step, replaced: null });
    remember(hint.starts, next.step);
    at = next;
  }
  for (let index = 0; index < segments.length; index += 1) {
    const end = index + 1 < segments.length ? segments[index + 1].first : lastStep + 1;
    const segment = segments[index];
    segment.replaced = await replacedIn(probe, segment, end, hint.ends);
    if (segment.replaced) remember(hint.ends, segment.replaced.last);
  }
  return segments;
}

/** @param {number[]} list @param {number} step */
function remember(list, step) {
  const at = list.indexOf(step);
  if (at >= 0) list.splice(at, 1);
  list.unshift(step);
  list.length = Math.min(list.length, 4);
}

/**
 * @param {Probe} probe
 * @param {NonNullable<RowsPage["stored_through"]>} from
 * @param {number} lastStep
 * @param {readonly number[]} hinted
 */
async function firstChange(probe, from, lastStep, hinted) {
  for (const step of hinted) {
    if (!(step > from.step && step <= lastStep)) continue;
    const there = await probe.resolved(step);
    if (!there || there.attempt === from.attempt) continue;
    const before = await probe.resolved(step - 1);
    if (before && before.attempt === from.attempt && before.step === step - 1) return there;
  }
  let low = from.step + 1;
  let high = lastStep;
  let found = null;
  for (let turn = 0; low <= high && turn < MOST_TURNS; turn += 1) {
    const mid = low + Math.floor((high - low) / 2);
    const row = await probe.resolved(mid);
    if (!row) high = mid - 1;
    else if (row.attempt !== from.attempt) {
      found = row;
      high = mid - 1;
    } else low = row.step + 1;
  }
  return found;
}

/** @param {Probe} probe @param {Segment} segment @param {number} end @param {readonly number[]} hinted */
async function replacedIn(probe, segment, end, hinted) {
  const first = await probe.all(segment.first, end);
  if (!first || first.attempt === segment.attempt) return null;
  for (const step of hinted) {
    if (!(step >= first.step && step < end)) continue;
    const there = await probe.all(step, end);
    if (!there || there.attempt === segment.attempt || there.step !== step) continue;
    const after = step + 1 < end ? await probe.all(step + 1, end) : null;
    if (!after || after.attempt === segment.attempt) return { first: first.step, last: step };
  }
  let last = first.step;
  let low = first.step + 1;
  let high = end - 1;
  for (let turn = 0; low <= high && turn < MOST_TURNS; turn += 1) {
    const mid = low + Math.floor((high - low) / 2);
    const row = await probe.all(mid, end);
    if (row && row.attempt !== segment.attempt) {
      last = row.step;
      low = row.step + 1;
    } else high = mid - 1;
  }
  return { first: first.step, last };
}
