import { inspectLocal, localMatch } from "./logic/local.js";
import { MAX_BYTES } from "./logic/local-json.js";

function readBytes(file, signal) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(new Uint8Array(reader.result));
    reader.onerror = reader.onabort = () => reject(new Error("unreadable"));
    signal.addEventListener("abort", () => reader.abort(), { once: true });
    reader.readAsArrayBuffer(file);
  });
}

// The shell owns one set of files, independent of its per-view return history.
export function localFiles(run, draw, read = readBytes) {
  let data = {};
  let pending;
  let closed = false;
  function publish(extra) {
    draw({ ...data, match: localMatch(data.subject, data.reference, data.earlier), ...extra });
  }
  function forget(role) {
    pending?.abort();
    pending = null;
    if (!role) data = {};
    else {
      delete data[role];
      if (role === "reference") delete data.earlier;
    }
  }
  function remove(role) {
    if (closed) return;
    forget(role);
    publish();
  }
  async function choose(role, file) {
    if (closed || !file) return;
    forget(role);
    if (file.size > MAX_BYTES) return publish({ error: "large" });
    const mine = pending = new AbortController();
    publish({ busy: role });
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
      error = ["foreign", "invalid", "ambiguous"].includes(cause?.message) ? cause.message : "unreadable";
    }
    if (mine.signal.aborted) return;
    pending = null;
    publish({ error });
  }
  return { choose, remove, dispose() { remove(); closed = true; } };
}
