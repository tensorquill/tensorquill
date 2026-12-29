export class ReadFailure extends Error {
  constructor(path, status, code, message) {
    super(message || "the read did not answer");
    const [endpoint, query] = path.split("?");
    this.path = query && /^(?:limit|page_size)=\d+(?:&page_token=[a-zA-Z0-9_-]{1,64})?$/.test(query) ? path : endpoint;
    this.status = status;
    this.code = code || "";
  }
}

export function apiPath(...parts) {
  return "./v1/" + parts.map((part) => encodeURIComponent(String(part))).join("/");
}

// JSON numbers such as 1.0 and 1e0 are not integer tokens. Where the browser
// cannot supply the source, a marked comparison cannot establish coverage.
async function readRunStatus(answer) {
  const uncertain = new WeakSet();
  const raw = typeof answer.text === "function";
  const status = raw ? JSON.parse(await answer.text(), function (key, value, context) {
    if (typeof value === "number" && context?.source !== String(value)) uncertain.add(this);
    return value;
  }) : await answer.json();
  const counts = status?.replica?.training_parts;
  if (counts !== undefined && (!raw || uncertain.has(counts))) {
    return { ...status, replica: { ...status.replica, training_parts: null } };
  }
  return status;
}

export async function read(path, options) {
  const missing = Boolean(options && options.missing);
  let answer;
  try {
    const timeout = AbortSignal.timeout(20000);
    answer = await fetch(path, { method: "GET", headers: { Accept: "application/json" }, cache: "no-store", credentials: "same-origin",
      signal: options?.signal ? AbortSignal.any([options.signal, timeout]) : timeout });
  } catch (error) {
    throw new ReadFailure(path, 0, "no_answer", "the server did not answer");
  }
  let body = null;
  try {
    const status = answer.ok && /^\.\/v1\/runs\/[^/]+\/status$/.test(path);
    const catalog = answer.ok && /^\.\/v1\/runs\/[^/]+\/measurements(?:\?|$)/.test(path);
    if (catalog) {
      body = JSON.parse(await answer.text(), (key, value, context) => {
        if (Number.isInteger(value) && !Number.isSafeInteger(value)) {
          if (!context?.source) throw new Error("Unknown integer precision");
          if (/^-?\d+$/.test(context.source)) return context.source;
        }
        return value;
      });
    } else body = status ? await readRunStatus(answer) : await answer.json();
  } catch (error) {
    if (answer.ok) throw new ReadFailure(path, answer.status, "unreadable", "the answer could not be read");
    body = null;
  }
  if (answer.ok) return body;
  if (missing && answer.status === 404) return null;
  const code = body?.error?.code;
  const category = ["busy", "not_found", "run_not_found", "unknown_column", "store_unavailable", "bad_parameter"].includes(code) ? code : "";
  const message = answer.status === 401 || answer.status === 403 ? "Access denied. Check access to the local server." :
    answer.status === 404 ? "This evidence is unavailable. Check the run and source." :
    answer.status === 503 && category === "store_unavailable" ? "The store is unavailable. Check the server log before retrying." :
    answer.status === 503 && category === "busy" ? "The server is busy. Try again shortly." : "This read failed. Check the source and retry.";
  const failure = new ReadFailure(path, answer.status, category, message);
  const seconds = answer.headers?.get("Retry-After");
  if (seconds && /^\d+$/.test(seconds)) failure.retryAfter = Number(seconds) * 1000;
  throw failure;
}

export async function limited(tasks, width) {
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
