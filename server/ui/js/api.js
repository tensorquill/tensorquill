/** @import { ApiPath, ReadBody, ReadOptions, SeriesQuery } from "../../types/api" */
/** @import { DiscoveryPage, MeasurementReadOptions } from "../../types/measurements" */
/** @typedef {MeasurementReadOptions & { missing?: never }} ProjectionOptions */

export class ReadFailure extends Error {
  /** @param {string} path @param {number} status @param {string} [code] @param {string} [message] */
  constructor(path, status, code, message) {
    super(message || "the read did not answer");
    const [endpoint, query] = path.split("?");
    this.path = query && /^(?:limit|page_size)=\d+(?:&page_token=[a-zA-Z0-9_-]{1,64})?$/.test(query) ? path : endpoint;
    this.status = status;
    this.code = code || "";
  }
}

/** @overload @param {"status"} root @returns {ApiPath<"server">} */
/** @overload @param {"runs"} root @returns {ApiPath<"runs">} */
/** @overload @param {"runs"} root @param {string} run @returns {ApiPath<"run">} */
/**
 * @template {"status" | "incidents" | "ranks" | "measurements"} K
 * @overload
 * @param {"runs"} root
 * @param {string} run
 * @param {K} resource
 * @returns {ApiPath<K>}
 */
/**
 * @overload
 * @param {"runs"} root
 * @param {string} run
 * @param {"measurements"} resource
 * @param {"read"} projection
 * @returns {ApiPath<"read">}
 */
/**
 * @template {"rows" | "report" | "router" | "series"} K
 * @overload
 * @param {"runs"} root
 * @param {string} run
 * @param {"ranks"} group
 * @param {number} rank
 * @param {K} resource
 * @returns {ApiPath<K>}
 */
/** @param {...(string | number)} parts */
export function apiPath(...parts) {
  return "./v1/" + parts.map((part) => encodeURIComponent(String(part))).join("/");
}

/**
 * @template {"runs" | "ranks" | "rows" | "router" | "measurements" | "read"} K
 * @overload
 * @param {ApiPath<K>} base
 * @param {string | URLSearchParams} query
 * @returns {ApiPath<K>}
 */
/** @overload @param {ApiPath<"series">} base @param {SeriesQuery} query @returns {ApiPath<"series">} */
/** @overload @param {ApiPath<"series">} base @param {SeriesQuery} query @param {"all"} attempts @returns {ApiPath<"allSeries">} */
/** @param {string} base @param {string | URLSearchParams} query @param {"all"} [attempts] */
export function queryPath(base, query, attempts) {
  return base + "?" + query + (attempts === "all" ? "&attempts=all" : "");
}

// JSON numbers such as 1.0 and 1e0 are not integer tokens. Where the browser
// cannot supply the source, a marked comparison cannot establish coverage.
/** @param {Response} answer @returns {Promise<unknown>} */
async function readRunStatus(answer) {
  /** @type {WeakSet<object>} */
  const uncertain = new WeakSet();
  const raw = typeof answer.text === "function";
  /** @type {unknown} */
  const status = raw ? JSON.parse(await answer.text(), function (key, value, context) {
    if (typeof value === "number" && context?.source !== String(value)) uncertain.add(this);
    return value;
  }) : await answer.json();
  if (!status || typeof status !== "object" || !("replica" in status) || !status.replica ||
      typeof status.replica !== "object" || !("training_parts" in status.replica)) return status;
  const counts = status.replica.training_parts;
  if (counts !== undefined && (!raw || counts !== null && typeof counts === "object" && uncertain.has(counts))) {
    return { ...status, replica: { ...status.replica, training_parts: null } };
  }
  return status;
}

// A request owns its slot until its response body is consumed.
/** @typedef {{key: string | null, inspection: boolean, start: () => Promise<void>}} Job */
/** @type {Job[]} */
const waiting = [];
/** @type {Set<string>} */
const busy = new Set();
let running = 0;
let ordinary = 0;

function dispatch() {
  while (running < 4 && waiting.length) {
    /** @param {Job} job */
    const ready = (job) => !job.key || !busy.has(job.key);
    let index = waiting.findIndex((job) => job.inspection && ready(job));
    if (index < 0 && ordinary < 3) index = waiting.findIndex(ready);
    if (index < 0) return;
    const [job] = waiting.splice(index, 1);
    job.start();
  }
}

/**
 * One server lock covers every discovery scan and projection, across views.
 * Other refreshes may run concurrently except for the same outstanding part.
 * @template {string} P
 * @overload
 * @param {P} path
 * @param {ReadOptions & {missing?: false}} [options]
 * @returns {Promise<ReadBody<P>>}
 */
/**
 * @overload
 * @param {ApiPath<"measurements" | "read">} path
 * @param {ProjectionOptions} options
 * @returns {Promise<DiscoveryPage>}
 */
/**
 * @template {string} P
 * @overload
 * @param {P} path
 * @param {ReadOptions} options
 * @returns {Promise<ReadBody<P> | null>}
 */
/** @param {string} path @param {ReadOptions} [options] */
export function read(path, options) {
  const key = /^\.\/v1\/runs\/[^/]+\/measurements(?:\/read)?(?:\?|$)/.test(path) ? "discovery" :
    path.startsWith("./v1/runs/") ? path : null;
  return admit(key, options, () => request(path, options));
}

/**
 * Use the same discovery slot for a chart as for catalog and detail work.
 * Check the cache after admission so queued duplicate reads share one answer.
 * @param {ApiPath<"measurements" | "read">} path
 * @param {ProjectionOptions} options
 * @param {ReturnType<typeof decodedCache<string, DiscoveryPage>>} pages
 * @param {(path: ApiPath<"measurements" | "read">, options: ProjectionOptions) => Promise<DiscoveryPage>} [load]
 */
export function readProjection(path, options, pages, load = request) {
  return admit("discovery", options, async () => {
    const cached = options.accept && pages.get(path);
    if (cached) return cached;
    const page = await load(path, options);
    if (!options.signal?.aborted && options.accept?.(page)) {
      const dated = { ...page, readAt: Date.now() };
      pages.set(path, dated);
      return dated;
    }
    return page;
  });
}

/**
 * @template T
 * @param {string | null} key
 * @param {ReadOptions | undefined} options
 * @param {() => Promise<T>} load
 * @returns {Promise<T>}
 */
function admit(key, options, load) {
  const { signal, inspection = false } = options ?? {};
  return new Promise((resolve, reject) => {
    const cancel = () => {
      waiting.splice(waiting.indexOf(job), 1);
      reject(signal?.reason);
    };
    const job = {
      inspection, key,
      async start() {
        signal?.removeEventListener("abort", cancel);
        if (key) busy.add(key);
        running++;
        if (!inspection) ordinary++;
        try {
          const body = await load();
          signal?.throwIfAborted();
          resolve(body);
        } catch (error) {
          reject(error);
        } finally {
          if (key) busy.delete(key);
          running--;
          if (!inspection) ordinary--;
          dispatch();
        }
      },
    };
    signal?.throwIfAborted();
    waiting.push(job);
    signal?.addEventListener("abort", cancel, { once: true });
    dispatch();
  });
}

/** @param {string} path @param {Response} answer */
async function chartText(path, answer) {
  const stream = answer.body?.getReader();
  if (!stream) return answer.text();
  const decoder = new TextDecoder();
  let size = 0;
  let text = "";
  for (;;) {
    const { value, done } = await stream.read();
    if (done) return text + decoder.decode();
    size += value.byteLength;
    if (size > 2 * 1024 * 1024) {
      await stream.cancel();
      throw new ReadFailure(path, 413, "too_large", "Chart response too large. Choose a narrower range.");
    }
    text += decoder.decode(value, { stream: true });
  }
}

/** @overload @param {ApiPath<"measurements" | "read">} path @param {ProjectionOptions} options @returns {Promise<DiscoveryPage>} */
/** @overload @param {string} path @param {ReadOptions} [options] @returns {Promise<unknown>} */
/** @param {string} path @param {ReadOptions} [options] @returns {Promise<unknown>} */
async function request(path, options) {
  const missing = Boolean(options && options.missing);
  let answer;
  try {
    const timeout = AbortSignal.timeout(20000);
    answer = await fetch(path, { method: "GET", headers: { Accept: "application/json" }, cache: "no-store", credentials: "same-origin",
      signal: options?.signal ? AbortSignal.any([options.signal, timeout]) : timeout });
  } catch (error) {
    throw new ReadFailure(path, 0, "no_answer", "the server did not answer");
  }
  /** @type {unknown} */
  let body = null;
  try {
    const status = answer.ok && /^\.\/v1\/runs\/[^/]+\/status$/.test(path);
    const chart = /^\.\/v1\/runs\/[^/]+\/(?:measurements\/read|ranks\/\d+\/(?:series|router))(?:\?|$)/.test(path);
    const catalog = answer.ok && /^\.\/v1\/runs\/[^/]+\/measurements(?:\/read)?(?:\?|$)/.test(path);
    if (chart && answer.body || catalog && answer.text) {
      body = JSON.parse(chart ? await chartText(path, answer) : await answer.text(), (key, value, context) => {
        if (Number.isInteger(value) && !Number.isSafeInteger(value)) {
          if (!context?.source) throw new Error("Unknown integer precision");
          if (/^-?\d+$/.test(context.source)) return context.source;
        }
        return value;
      });
    } else body = status ? await readRunStatus(answer) : await answer.json();
  } catch (error) {
    if (error instanceof ReadFailure) throw error;
    if (answer.ok) throw new ReadFailure(path, answer.status, "unreadable", "the answer could not be read");
    body = null;
  }
  if (answer.ok) return body;
  if (missing && answer.status === 404) return null;
  const detail = body && typeof body === "object" && "error" in body ? body.error : null;
  const code = detail && typeof detail === "object" && "code" in detail ? detail.code : null;
  const category = typeof code === "string" && ["busy", "not_found", "run_not_found", "unknown_column", "store_unavailable", "bad_parameter"].includes(code) ? code : "";
  const message = answer.status === 401 || answer.status === 403 ? "Access denied. Check access to the local server." :
    answer.status === 404 ? "This evidence is unavailable. Check the run and source." :
    answer.status === 503 && category === "store_unavailable" ? "The store is unavailable. Check the server log before retrying." :
    answer.status === 503 && category === "busy" ? "The server is busy. Try again shortly." : "This read failed. Check the source and retry.";
  const failure = new ReadFailure(path, answer.status, category, message);
  const seconds = answer.headers?.get("Retry-After");
  if (seconds && /^\d+$/.test(seconds)) failure.retryAfter = Math.min(2147483647, Number(seconds) * 1000);
  throw failure;
}

// Charge decoded strings as UTF-16, with space for container and property slots.
/** @param {unknown} value @returns {number} */
function decodedBytes(value) {
  if (typeof value === "string") return 24 + value.length * 2;
  if (!value || typeof value !== "object") return 8;
  let bytes = 48;
  for (const key of Object.keys(value)) bytes += 16 + key.length * 2 + decodedBytes(/** @type {Record<string, unknown>} */ (value)[key]);
  return bytes;
}

const MAX_DECODED = 32 * 1024 * 1024;
let retained = 0;
/** @type {Set<(evicted: boolean) => void>} */
const oldestFirst = new Set();

/**
 * Each owner can clear its own keys. All owners share one eviction order.
 * @template K, V
 */
export function decodedCache() {
  /** @type {Map<K, {value: V, release: (evicted: boolean) => void}>} */
  const pages = new Map();
  /** @param {K} key */
  function remove(key) {
    pages.get(key)?.release(false);
  }
  return {
    /** @param {K} key */
    get(key) {
      const page = pages.get(key);
      if (!page) return;
      oldestFirst.delete(page.release);
      oldestFirst.add(page.release);
      return page.value;
    },
    /**
     * @param {K} key
     * @param {V} value
     * @param {() => void} [evict] Retire the owner's payload without losing retry metadata.
     */
    set(key, value, evict) {
      remove(key);
      const size = decodedBytes(key) + decodedBytes(value);
      if (size > MAX_DECODED) return evict?.();
      while (retained + size > MAX_DECODED) oldestFirst.values().next().value?.(true);
      /** @param {boolean} evicted */
      function release(evicted) {
        pages.delete(key);
        oldestFirst.delete(release);
        retained -= size;
        if (evicted) evict?.();
      }
      pages.set(key, { value, release });
      oldestFirst.add(release);
      retained += size;
    },
    delete: remove,
    clear() {
      for (const page of pages.values()) page.release(false);
    },
  };
}

/**
 * @template T
 * @param {readonly (() => Promise<T>)[]} tasks
 * @param {number} width
 */
export async function limited(tasks, width) {
  /** @type {({ value: T } | { error: unknown })[]} */
  const results = new Array(tasks.length);
  let next = 0;
  const worker = async () => {
    while (next < tasks.length) {
      const at = next;
      next += 1;
      try {
        results[at] = { value: await tasks[at]() };
      } catch (error) {
        results[at] = { error };
      }
    }
  };
  await Promise.all(Array.from({ length: Math.min(width, tasks.length) }, worker));
  return results;
}
