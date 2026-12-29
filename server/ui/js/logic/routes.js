/** @import { Area, ParsedRoute, RunData } from "../../../types/app" */
/** @import { CheckParts } from "../../../types/evidence" */
import { seriesFor } from "./series.js";
import { KIND_CLASS } from "./kinds.js";

export const AREAS = {
  run: "Overview & Report",
  curves: "Curves & Evals",
  incidents: "Incidents",
  model: "Model & Internals",
  data: "Data & Checkpoints",
  ranks: "Distributed & Performance",
};

// Older stores can include IDs or display labels that today's manifest cleaner withholds.
const TOKEN = /(?:^|[^A-Za-z0-9])(?:gh[pousr]_|github_pat_|(?:hf_|sk-)[A-Za-z0-9_-]{17,}|(?:AKIA|ASIA)[A-Z0-9]{16}|AIza[A-Za-z0-9_-]{35}|xox[baprs]-|glpat-|wandb_[A-Za-z0-9_-]{20,})|-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----|(?:^|[^A-Za-z0-9_-])eyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}/;

/** @param {string} value */
export function withheld(value) {
  return TOKEN.test(value) || /\b(?:basic|bearer)\s+\S+/i.test(value);
}

/** @param {unknown} run */
export function runLocator(run) {
  return typeof run === "string" && run !== "." && run !== ".." && /^[a-zA-Z0-9_.-]{1,255}$/.test(run) && !withheld(run);
}

/** @param {string} key */
export function publicIncident(key) {
  const match = /^(?:rank\d+|run):([a-z_]+):\d+(?:~attempt=\d+)?$/.exec(key);
  return Boolean(match && Object.hasOwn(KIND_CLASS, match[1]));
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
