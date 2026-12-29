import { read } from "./api.js";

// One server discovery lock serves both the catalog and projected reads.
// Yield between scan pages so an inspection can run before the next panel.
export function chartQueue(request = read) {
  const pending = [];
  let running = false;
  async function drain() {
    running = true;
    while (pending.length) {
      const { path, options, resolve, reject } = pending.shift();
      try {
        resolve(options?.signal?.aborted ? undefined : await request(path, options));
      } catch (error) {
        reject(error);
      }
    }
    running = false;
  }
  return (path, options) => new Promise((resolve, reject) => {
    const job = { path, options, resolve, reject };
    if (/[?&]mode=point(&|$)/.test(path)) pending.unshift(job);
    else pending.push(job);
    if (!running) drain();
  });
}

export function visiblePanels() {
  const candidates = new Set();
  const mounted = new Map();
  let closed = false;
  function set(panel, visible) {
    if (closed) return;
    if (visible) candidates.add(panel);
    else {
      candidates.delete(panel);
      mounted.get(panel)?.();
      mounted.delete(panel);
    }
    for (const next of candidates) {
      if (mounted.size === 8) break;
      if (!mounted.has(next)) mounted.set(next, next.mount());
    }
  }
  function close() {
    closed = true;
    for (const release of mounted.values()) release();
    candidates.clear();
    mounted.clear();
  }
  return { set, close };
}
