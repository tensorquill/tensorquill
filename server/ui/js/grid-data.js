/** @import { MeasurementReadOptions } from "../../types/measurements" */
/** @typedef {{ mount(): () => void }} VisiblePanel */

import { decodedCache, readProjection } from "./api.js";

// Admission is page-wide. Only the lifetime of validated projections belongs to this grid.
/** @param {Parameters<typeof readProjection>[3]} [request] */
export function chartQueue(request) {
  /** @type {Parameters<typeof readProjection>[2]} */
  const pages = decodedCache();
  /** @param {Parameters<typeof readProjection>[0]} path @param {MeasurementReadOptions} [options] */
  const enqueue = async (path, options = {}) => {
    const inspection = options.inspection || /[?&]mode=point(&|$)/.test(path);
    try {
      return await readProjection(path, { ...options, inspection }, pages, request);
    } catch (error) {
      if (!options.signal?.aborted) throw error;
    }
  };
  enqueue.generation = new AbortController();
  enqueue.clear = () => {
    enqueue.generation.abort();
    enqueue.generation = new AbortController();
    pages.clear();
  };
  return enqueue;
}

export function visiblePanels() {
  /** @type {Set<VisiblePanel>} */
  const candidates = new Set();
  /** @type {Map<VisiblePanel, () => void>} */
  const mounted = new Map();
  let closed = false;
  /** @param {VisiblePanel} panel @param {boolean} visible */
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
