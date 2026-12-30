/** @import { Area, ParsedRoute, RunData } from "../../../types/app" */
/** @import { CheckParts } from "../../../types/evidence" */
import { incidentKey } from "./incidents.js";
import { seriesFor } from "./series.js";
import { withheld } from "./words.js";
import { KIND_CLASS } from "./kinds.js";

export { withheld };

export const AREAS = {
  run: "Overview & Report",
  curves: "Curves & Evals",
  incidents: "Incidents",
  model: "Model & Internals",
  data: "Data & Checkpoints",
  ranks: "Distributed & Performance",
};

/** @param {unknown} run */
export function runLocator(run) {
  return typeof run === "string" && run !== "." && run !== ".." && /^[a-zA-Z0-9_.-]{1,255}$/.test(run) && !withheld(run);
}

/** @param {string} key */
export function publicIncident(key) {
  const match = /^(?:rank\d+|run):([a-z_]+):\d+(?:~attempt=\d+)?$/.exec(key);
  return Boolean(match && Object.hasOwn(KIND_CLASS, match[1]));
}

// Stable public codes, in order from 1. Other objective names stay in this document.
const objectives = ["objective", "loss", "train/loss", "nll"];

/** @param {string} locator */
export function eventAddress(locator) {
  if (locator.length > 256) return null;
  const match = /^rank(\d+):(hardware_errors|non_finite):(\d+)!(ecc|xid=[\d,]+|loss=\d)~attempt=(\d+)$/.exec(locator);
  if (!match) return null;
  const [, rank, kind, step, event, attempt] = match;
  const scope = { rank: Number(rank), kind, step: Number(step), attempt: Number(attempt) };
  if (!rankLocator(scope.rank) || !Number.isSafeInteger(scope.step) || !Number.isSafeInteger(scope.attempt) ||
      locator !== "rank" + scope.rank + ":" + kind + ":" + scope.step + "!" + event + "~attempt=" + scope.attempt) return null;
  if (kind === "non_finite") {
    const name = objectives[Number(event.slice(5)) - 1];
    return event.startsWith("loss=") && name ? incidentKey({ ...scope, training_loss: { name, value: "nan" } }) : null;
  }
  if (event === "ecc") return incidentKey({ ...scope, xid: [] });
  const xid = event.slice(4).split(",").map(Number).sort();
  if (xid.length > 16 || xid.some(code => code > 4294967295) || event !== "xid=" + xid.join(",")) return null;
  return incidentKey({ ...scope, xid });
}

// Publish only a reversible address. Any other identity component requires a private pointer.
/** @param {string} key */
export function eventLocator(key) {
  if (key.length > 256) return null;
  const match = /^(rank\d+:(hardware_errors|non_finite):\d+)(~attempt=\d+):event=(.+)$/.exec(key);
  if (!match) return null;
  const [, address, kind, attempt, identity] = match;
  const event = kind === "hardware_errors"
    ? identity === "[]" ? "ecc" : "xid=" + identity.slice(1, -1)
    : "loss=" + (objectives.findIndex(name => identity.endsWith(':loss="' + name + '"')) + 1);
  const locator = address + "!" + event + attempt;
  return eventAddress(locator) === key ? locator : null;
}

/** @param {number} rank */
export function rankLocator(rank) {
  return Number.isInteger(rank) && rank >= 0 && rank <= 2147483647;
}

/** @param {string} hash @returns {ParsedRoute} */
export function parseRoute(hash) {
  const path = String(hash || "").replace(/^#/, "");
  const parts = path.split("/").filter((part) => part !== "");
  let names;
  try {
    names = parts.map((part) => decodeURIComponent(part));
  } catch (error) {
    return { view: "missing", path };
  }
  if (names.length === 0 || (names.length === 1 && names[0] === "runs")) return { view: "runs" };
  if (names[0] !== "runs") return { view: "missing", path };
  const run = names[1];
  if (names.length === 2) return { view: "run", run };
  if (names.length === 3 && Object.hasOwn(AREAS, names[2]) && names[2] !== "run" && !path.endsWith("/")) return { view: /** @type {Area} */ (names[2]), run };
  if (names.length === 4 && names[2] === "ranks" && !path.endsWith("/")) {
    const rank = Number(parts[3]);
    if (rankLocator(rank) && String(rank) === parts[3]) return { view: "ranks", run, rank };
  }
  if (names.length === 4 && names[2] === "local") return { view: "local", run, pointer: names[3] };
  if (names.length === 4 && names[2] === "incidents" && names[3]) {
    return { view: "incident", run, key: names[3] };
  }
  return { view: "missing", path };
}

/** @param {ParsedRoute} route */
export function routeHash(route) {
  if (route.run && withheld(route.run)) return "#/runs";
  const run = route.run === undefined ? "" : encodeURIComponent(route.run);
  if (route.view === "ranks" && route.rank != null && rankLocator(route.rank)) return ["#", "runs", run, "ranks", route.rank].join("/");
  if (route.view === "run") return ["#", "runs", run].join("/");
  if (Object.hasOwn(AREAS, route.view)) return ["#", "runs", run, route.view].join("/");
  if (route.view === "local") return ["#", "runs", run, "local", route.pointer].join("/");
  if (route.view === "incident") return ["#", "runs", run, "incidents", encodeURIComponent(route.key)].join("/");
  return "#/runs";
}

const MODEL = new Set(["grad_spike", "update_spike", "stalled_weights", "loss_scale_trouble", "frozen_weights_changed",
  "non_finite", "activation_spike", "activation_drift", "dead_activations", "attention_collapse", "attention_uniform",
  "attention_logit_growth", "moe_imbalance", "starved_experts", "routing_entropy_collapse", "replica_activation_mismatch", "replica_drift"]);
const DATA = new Set(["repeated_steps", "data_stalled", "epoch_order_repeated", "duplicate_batches", "loss_mask_empty",
  "reply_terminator_masked", "packed_position_mismatch", "packed_first_token_supervised", "packed_padding_supervised",
  "loss_weighting_mismatch", "batch_plan_mismatch", "resume_lr_change", "resume_data_mismatch", "resume_incomplete", "resume_config_mismatch"]);

/** @param {Area} view @param {Pick<RunData, "incidents">} data @param {CheckParts | null} parts */
export function areaEvidence(view, data, parts) {
  const kinds = view === "model" ? MODEL : view === "data" ? DATA : null;
  const incidents = view === "curves" ? data.incidents.filter((item) => seriesFor(item).kind) :
    kinds ? data.incidents.filter((item) => kinds.has(item.kind)) : data.incidents;
  /** @type {Partial<Record<Area, string>>} */
  const scopes = {
    curves: "Findings with a series to inspect",
    model: "Weights, activations, attention and routing",
    data: "Batch, objective and resume checks",
  };
  const scope = scopes[view];
  const note = !scope ? null : !incidents.length ? "No matching finding in the reports read. See Incidents for the full scope and gaps." :
    view === "curves" ? "Open a finding to inspect its recorded samples and any gaps." : null;
  const checks = !kinds || !parts ? parts : {
    ...parts,
    weighting: view === "data" ? parts.weighting : [],
    fired: parts.fired.filter((item) => kinds.has(item.kind)),
    clear: parts.clear.filter((kind) => kinds.has(kind)),
    notChecked: parts.notChecked.filter((item) => kinds.has(item.kind)),
  };
  return { scope, incidents, checks, note };
}
