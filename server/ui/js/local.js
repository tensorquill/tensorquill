/** @import { LocalRole, LocalFiles, LocalProgress, LocalState } from "../../types/local" */
import { inspectLocal, localMatch } from "./logic/local.js";
import { MAX_BYTES } from "./logic/local-json.js";

/** @param {Blob} file @param {AbortSignal} signal @returns {Promise<Uint8Array>} */
function readBytes(file, signal) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => reader.result instanceof ArrayBuffer ? resolve(new Uint8Array(reader.result)) : reject(new Error("unreadable"));
    reader.onerror = reader.onabort = () => reject(new Error("unreadable"));
    signal.addEventListener("abort", () => reader.abort(), { once: true });
    reader.readAsArrayBuffer(file);
  });
}

// The shell owns one set of files, independent of its per-view return history.
/** @param {string} run @param {(state: LocalState) => void} draw */
export function localFiles(run, draw, read = readBytes) {
  /** @type {LocalFiles} */
  let data = {};
  /** @type {AbortController | null | undefined} */
  let pending;
  let closed = false;
  /** @param {LocalProgress} [extra] */
  function publish(extra) {
    draw({ ...data, match: localMatch(data.subject, data.reference, data.earlier), ...extra });
  }
  /** @param {LocalRole} [role] */
  function forget(role) {
    pending?.abort();
    pending = null;
    if (!role) data = {};
    else {
      delete data[role];
      if (role === "reference") delete data.earlier;
    }
  }
  /** @param {LocalRole} [role] */
  function remove(role) {
    if (closed) return;
    forget(role);
    publish();
  }
  /** @param {LocalRole} role @param {File} [file] */
  async function choose(role, file) {
    if (closed || !file) return;
    forget(role);
    if (file.size > MAX_BYTES) return publish({ error: "large" });
    const mine = pending = new AbortController();
    publish({ busy: role });
    /** @type {LocalProgress["error"]} */
    let error;
    try {
      const bytes = await read(file, mine.signal);
      if (mine.signal.aborted) return;
      const doc = await inspectLocal(bytes, run);
      if (mine.signal.aborted) return;
      const next = { ...data, [role]: doc };
      localMatch(next.subject, next.reference, next.earlier);
      data = next;
    } catch (cause) {
      const message = cause && typeof cause === "object" && "message" in cause ? cause.message : null;
      error = message === "foreign" || message === "invalid" || message === "ambiguous" ? message : "unreadable";
    }
    if (mine.signal.aborted) return;
    pending = null;
    publish({ error });
  }
  return { choose, remove, dispose() { remove(); closed = true; } };
}
