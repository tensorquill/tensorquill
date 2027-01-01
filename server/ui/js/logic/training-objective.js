/** @import { Fact, Fields, TrainingSource, TrainingTrace, TrainingInput, TrainingState } from "../../../types/training.js" */
import { trainingSeries, trainingCovers, priority, rateSource } from "./training-window.js";
import { optimizerOutcome } from "./optimizer-outcome.js";
import { metricEntry } from "./catalog.js";
import { partsChanged, currentWeighting, currentPlan } from "./reports.js";
import { count, key, amount, table, missing, object } from "./training-inputs.js";

/** @param {unknown} value */
function reading(value) {
  if (typeof value === "number" && Number.isFinite(value)) return { value, text: String(value) };
  if (typeof value === "string" && /^-?\d{1,4300}$/.test(value)) {
    return { value: Number.isFinite(Number(value)) ? Number(value) : null, text: value.length > 160 ? value.slice(0, 159) + "…" : value };
  }
  return { value: null, text: value === "nan" || value === "inf" || value === "-inf" ? value : "Unavailable" };
}

/** @param {TrainingState} state @param {TrainingInput["outcomes"]} decisionsByStep */
function matchingWindows(state,decisionsByStep) {
  // The reader summarizes the entire selection. A page still being loaded or
  // showing a pinned subset must count only its visible boundaries.
  const shared = new Map(state.closed ? decisionsByStep?.windows : undefined);
  if (shared.size) {
    const visible = new Map();
    for (const {target,groups:reports,conflict} of state.updates.values()) {
      if (conflict) continue;
      const id = target.rank + "/" + target.sample.attempt;
      const row = visible.get(id) ?? { first:target.sample.step, attempts:0, reports:0, members:new Set() };
      for (const report of reports.values()) for (const entries of [report.outcomes,report.rates]) {
        for (const member of entries) row.members.add(String(member.optimizer));
      }
      row.last = target.sample.step;
      row.attempts++;
      row.reports += reports.size;
      visible.set(id,row);
    }
    for (const [id,w] of shared) {
      const row = visible.get(id);
      if (!row || w.first_step !== row.first || w.last_step !== row.last || w.attempted !== row.attempts ||
          w.reported_groups.groups !== row.reports || w.optimizer_rates.length !== row.members.size ||
          w.optimizer_rates.some(rate => !row.members.has(rate.optimizer))) shared.delete(id);
    }
  }
  return shared;
}

/** @param {TrainingState} state @param {TrainingInput} input */
export function objectives(state, input) {
  /** @param {Fact["descriptor"]} d */
  const logical = (d) => trainingSeries(d,state.scope.history);
  const native = table(state, "curves", "Rates and scale", ["Rank / attempt / step", "Measurement", "Index", "Value", "Precision"]);
  const loss = table(state, "both", "Backward objective", ["Rank / attempt / step", "Objective", "Pre-scale sum", "Contributions", "Precision"]);
  const logged = table(state, "curves", "Logged metrics", ["Rank / attempt / step", "Key", "Source", "Sequence", "Value", "Units", "Direction", "Ordinal", "Series"]);
  /** @type {Map<string, TrainingTrace>} */
  const traces = new Map();
  /** @type {Map<string, Map<string, Fact>>} */
  const winners = new Map();
  /** @type {Map<string,Fact>} */
  const latest = new Map();
  const ambiguous = new Set();
  /** @param {Map<string,Fact>} map @param {string} id @param {Fact} fact */
  function record(map,id,fact) {
    const prior = map.get(id);
    if (!prior || priority(fact,prior) > 0) map.set(id,fact);
    else if (priority(fact,prior) === 0 && (fact.descriptor.id !== prior.descriptor.id || fact.item.value !== prior.item.value)) {
      ambiguous.add(prior);
    }
  }
  /** @param {Fact} f */
  const lookup = (f) => [f.target.rank, input.history === "historical" ? f.item.attempt : "",f.item.step,""].join("/");
  const partial = new Map(), local = new Set();
  const shared = matchingWindows(state,input.outcomes);
  /** @type {Map<string,Map<string,Fields|null>>} */
  const assignments = new Map();
  /** @type {Map<string,Map<string,TrainingSource>>} */
  const groupSources = new Map();
  const mappings = table(state,"curves","Reported rate mappings",["Rank / attempt / step","Group","Optimizer","Rate group","Index"]);
  for (const [id,boundary] of state.updates) {
    const current = shared.has(boundary.target.rank + "/" + boundary.target.sample.attempt);
    /** @type {Map<string,Fields|null>} */
    const byIndex = current ? input.outcomes?.rates?.get(id) ?? new Map() : new Map();
    const byGroup = new Map();
    for (const [group,update] of boundary.groups) for (const rate of update.rates) {
      const index = String(rate.rate_index);
      const key = rate.optimizer + "/" + rate.group_id;
      mappings.push({target:{...boundary.target,entity:"group/"+group},
        cells:[id,group,amount(rate.optimizer),amount(rate.group_id),index]});
      if (current) continue;
      const prior = byIndex.get(index);
      if (byGroup.has(key) && byGroup.get(key) !== index) {
        byIndex.set(byGroup.get(key),null);
        byIndex.set(index,null);
      } else if (prior !== undefined && (!prior || prior.optimizer !== rate.optimizer || prior.group_id !== rate.group_id)) {
        byIndex.set(index,null);
      } else byIndex.set(index,rate);
      byGroup.set(key,index);
    }
    assignments.set(id,byIndex);
    const {rank,sample:{attempt,step}} = boundary.target;
    for (const [index,pair] of byIndex) {
      if (!pair) continue;
      const series = [rank,attempt,pair.optimizer,pair.group_id].join("/");
      const source = state.coverage.get(rateSource(rank,attempt,index));
      if (source) {
        const steps = groupSources.get(series) ?? new Map();
        steps.set(step,source);
        groupSources.set(series,steps);
      }
    }
  }
  for (const fact of state.facts) {
    const { descriptor: d, item, target } = fact;
    const id = key(target);
    const boundary = state.updates.get(id);
    const entry = metricEntry(d);
    const value = reading(item.value);
    /** @type {TrainingTrace["metric"]} */
    let metric;
    let series = d.id, label = entry.name;
    /** @type {TrainingTrace["coverage"]} */
    let coverage = state.coverage.get(logical(d));
    if (d.family === "backward") {
      metric = "loss";
      label = "Backward · " + label;
      const groups = [...(boundary?.groups.values() ?? [])];
      const reported = groups.length && groups.every(g => count(g.facts.expected_contributions)) ?
        String(groups.reduce((n,g) => n + BigInt(amount(g.facts.expected_contributions)),0n)) : undefined;
      const n = reported ?? boundary?.fields.microbatches;
      const match = !count(n) ? "unknown support" : String(item.contributions) === String(n) &&
        (boundary?.fields.microbatches == null || String(boundary.fields.microbatches) === String(n)) ? "complete" : "partial";
      if (match !== "complete") {
        partial.set(fact,match);
        missing(state,"Incomplete backward contributions");
      }
      loss.push({ target, cells: [id, label, value.text, amount(item.contributions) + " of " + amount(n) + " · " + match,
        item.precision ?? "Unknown"] });
    } else if (d.family === "scalar" || d.family === "measurement" && d.kind === "scalar") {
      metric = "logged";
      label = "Logged · " + entry.heading + (d.family === "measurement" || d.label_omitted ?
        " · " + [d.reduction,entry.variant].filter(Boolean).join(" · ") : "");
      series = logical(d) + "/" + d.attempt;
      target.series = series;
      if (d.family === "scalar") record(latest,lookup(fact) + logical(d),fact);
      logged.push({ target, cells: [id, entry.name, entry.source, item.seq ?? "Training", value.text,
        entry.units ?? "Unspecified", entry.direction ?? "Unknown", item.ordinal ?? "—", entry.variant] });
    } else if (d.family === "training" && d.name === "step_skipped") {
      if (boundary) boundary.skip = fact;
      continue;
    } else if (d.family === "training" && (d.name === "lr" || d.name === "grad_scale")) {
      if (d.name === "lr") {
        metric = "lr";
        const pair = assignments.get(id)?.get(d.entity ?? "");
        label = pair ? "Rate · optimizer " + pair.optimizer + " · group " + pair.group_id : "Rate · index " + amount(d.entity) + " · unassigned";
        if (pair) {
          series = [d.rank,d.attempt,pair.optimizer,pair.group_id].join("/");
          coverage = groupSources.get(series);
        } else local.add(fact);
      } else {
        metric = "scale";
        const groups = [...(boundary?.groups.values() ?? [])];
        const stages = new Set(groups.map(g=>g.facts.scale_before));
        const before = stages.size === 1 ? groups[0].facts.scale_before : null;
        if (before == null) local.add(fact);
        label = "Loss scale · " + (before === true ? "before" : before === false ? "after" : "stage unknown");
        series += "/" + String(before);
      }
      native.push({ target, cells: [id, label, d.entity ?? "—", value.text, item.precision ?? "Unknown"] });
    } else continue;
    const seriesKey = [metric,d.rank,d.attempt,series].join("/");
    if (!traces.has(seriesKey)) {
      traces.set(seriesKey, { metric, key: seriesKey, label, rank: d.rank, attempt: d.attempt, coverage, items: [], occurrences: [] });
      winners.set(seriesKey, new Map());
    }
    const rows = winners.get(seriesKey);
    if (metric === "logged") traces.get(seriesKey)?.occurrences?.push({step:item.step,target,...value,join:false});
    if (rows) record(rows,item.step,fact);
  }
  for (const [id, trace] of traces) {
    const coverage = trace.coverage;
    const rows = [...(winners.get(id)?.values() ?? [])].sort((a,b) => Number(BigInt(a.item.step) - BigInt(b.item.step)));
    for (const fact of rows) if (ambiguous.has(fact)) {
      const source = coverage instanceof Map ? coverage.get(fact.item.step) : coverage;
      source?.withheld.set(fact.item.step,null);
      missing(state,"Conflicting observations");
    }
    let previous = false;
    for (const fact of rows) {
      const {item, target} = fact;
      if (fact.descriptor.family === "scalar" && latest.get(lookup(fact) + logical(fact.descriptor)) !== fact) continue;
      if (trace.metric === "logged" && (!coverage || !trainingCovers(coverage,item.step,fact))) {
        trace.pending = true;
        continue;
      }
      if (ambiguous.has(fact)) continue;
      const last = trace.items.at(-1);
      const value = reading(item.value);
      const continuous = trace.metric !== "logged" && !local.has(fact) && !partial.has(fact);
      if (partial.has(fact)) value.text += " · " + partial.get(fact);
      const join = previous && continuous && last?.value != null && value.value != null && BigInt(last.step) + 1n === BigInt(item.step);
      previous = continuous;
      trace.items.push({ step: item.step, target, ...value, join });
    }
    for (const occurrence of trace.occurrences ?? []) {
      const winner = winners.get(id)?.get(occurrence.step);
      occurrence.target.requiresOccurrence = !coverage || !winner || !trainingCovers(coverage,occurrence.step,winner);
    }
  }
  outcomes(state, input.outcomes, shared);
  comparisons(state,input);
  return [...traces.values()];
}

/** @param {TrainingState} state @param {TrainingInput["outcomes"]} decisionsByStep @param {ReturnType<typeof matchingWindows>} shared */
function outcomes(state, decisionsByStep, shared) {
  const scaler = table(state, "curves", "Scaler observations", ["Rank / attempt / step", "Recorded outcome", "Consecutive skips in view"]);
  const counts = table(state, "both", "Update outcomes", ["Rank / attempt", "Source", "Attempts", "Applied", "Skipped", "Partial", "Unknown"]);
  const reportedCounts = decisionsByStep && table(state, "both", "Reported group skips",
    ["Rank / attempt", "Groups", "None skipped", "All skipped", "Some skipped", "Unknown"]);
  const rows = table(state, "both", "Update evidence", ["Rank / attempt / step", "Group", "Attached", "Decision", "Skip flag", "Reporter", "Group report", "Skipped / expected", "Flush"]);
  const members = table(state, "curves", "Reported optimizers", ["Rank / attempt / step", "Group", "Optimizer", "Outcome", "Reporter", "Cause"]);
  const rates = table(state, "curves", "Optimizer skip fractions", ["Rank / attempt", "Optimizer", "Skipped", "Known", "Excluded", "Share"]);
  /** @type {Map<string, { native: number[], supplied: number[], members: Map<string, number[]> }>} */
  const groups = new Map();
  const names = ["Applied", "Skipped", "Partial", "Unknown"];
  const streak = new Map();
  const ordered = [...state.updates.values()].sort((a,b) => Number(BigInt(a.target.sample.step) - BigInt(b.target.sample.step)));
  for (const { target, conflict, groups: reports, skip } of ordered) {
    if (conflict) continue;
    const address = target.rank + "/" + target.sample.attempt;
    const group = groups.get(address) ?? { native: [0,0,0,0,0], supplied: [0,0,0,0,0], members: new Map() };
    groups.set(address, group);
    const decision = decisionsByStep ? decisionsByStep.get(key(target)) ?? null : undefined;
    const outcome = optimizerOutcome(skip?.item.status === "available" ? skip.item : null, decision);
    const native = {applied:1, skipped:2, partial:3, unknown:4}[outcome.application];
    let reporter = outcome.reporter ?? "Unknown";
    const status = skip?.item.value;
    const extra = skip?.item.update;
    if (extra?.step_skipped_by && ["caller","scaler","optimizer","both"].includes(extra.step_skipped_by)) reporter = extra.step_skipped_by;
    else if (extra?.step_skipped_from === "optimizer") reporter = "Optimizer";
    else if (status === true) reporter = "Scaler (legacy)";
    else if (status === false) reporter = "Recorded";
    if (outcome.application === "partial") reporter += " · " + outcome.skipped + " of " + outcome.of;
    const current = shared.has(address);
    if (current) {
      const confirmed = decisionsByStep?.scalers?.get(key(target));
      if (confirmed) scaler.push({target,cells:[key(target),confirmed.application === "skipped" ? "Skipped" :
        confirmed.application === "partial" ? "Partial" : "Applied",String(confirmed.consecutive_skips)]});
    } else if (native === 4) streak.delete(address);
    else if (typeof status === "boolean" && object(extra) && extra.step_skipped_from !== "optimizer") {
      const other = extra.step_skipped_by === "caller" || extra.step_skipped_by === "optimizer";
      if (!other || extra.scaler_applied === true) {
        const n = !other && native === 2 ? (streak.get(address) ?? 0) + 1 : 0;
        streak.set(address, n);
        scaler.push({target, cells:[key(target),other ? "Applied" : names[native-1],String(n)]});
      }
    }
    if (!current) {
      group.native[0]++;
      group.native[native]++;
    }
    for (const update of reports.size ? reports.values() : [undefined]) {
      const linked = update ? {...target,entity:"group/" + update.facts.group} : target;
      if (!current) for (const rate of update?.rates ?? []) {
        const id = amount(rate.optimizer);
        if (!group.members.has(id)) group.members.set(id,[0,0]);
      }
      let skipped = 0, known = 0;
      for (const m of update?.outcomes ?? []) {
        const optimizer = amount(m.optimizer);
        if (typeof m.skipped === "boolean") {
          known++;
          if (m.skipped) skipped++;
        }
        members.push({ target:linked, cells: [key(target), amount(update?.facts.group), optimizer, m.skipped === true ? "Skipped" : m.skipped === false ? "Applied" : "Unknown",
          ["Caller", "Optimizer", "Scaler"][Number(m.reporter)] ?? "Unknown", amount(m.cause_id)] });
      }
      const expected = update?.facts.expected_optimizers;
      const supplied = !known || known !== Number(expected) ? 4 : skipped === known ? 2 : skipped ? 3 : 1;

      if (update && !current) {
        group.supplied[0]++;
        group.supplied[supplied]++;
      }
      const flush = update?.facts.flushed;
      rows.push({ target:linked, cells: [key(target), amount(update?.facts.group), update?.attached ?? "—", names[native - 1],
        typeof status === "boolean" ? status ? "Yes" : "No" : "Unknown", reporter,
        names[supplied - 1], (known ? skipped : "—") + " / " + amount(expected) + " · " + known + " known",
        flush === true ? "Flushed short" : flush === false ? "No" : "Unknown"] });
    }
    if (!current) for (const [optimizer,reported] of optimizerDecisions(reports)) {
      const stats = group.members.get(optimizer) ?? [0,0];
      if (reported.size === 1 && (!decisionsByStep || outcome.application !== "unknown")) {
        stats[0]++;
        if (reported.has(true)) stats[1]++;
      } else if (reported.size > 1) missing(state,"Conflicting optimizer outcomes");
      group.members.set(optimizer,stats);
    }
  }
  for (const [scope, g] of groups) {
    const sharedCounts = shared.get(scope);
    if (sharedCounts) {
      const {attempted,applied,skipped,partial,unknown,reported_groups:r} = sharedCounts;
      g.native = [attempted,applied,skipped,partial,unknown];
      g.supplied = [r.groups,r.none_skipped,r.all_skipped,r.some_skipped,r.unknown];
    }
    counts.push({ cells: [scope, decisionsByStep ? "Decision" : "Native", ...g.native.map(String)] });
    if (reportedCounts) {
      if (g.supplied[0]) reportedCounts.push({cells:[scope,...g.supplied.map(String)]});
    } else counts.push({ cells: [scope, "Reported groups", ...g.supplied.map(String)] });
    if (sharedCounts) for (const r of sharedCounts.optimizer_rates) {
      rates.push({cells:[scope,r.optimizer,String(r.skipped),String(r.known),String(r.excluded),
        r.share_percent == null ? "Unknown" : r.share_percent + "%"]});
    } else for (const [optimizer, [known, skipped]] of g.members) {
      rates.push({ cells: [scope, optimizer, String(skipped), String(known), String(g.native[0] - known),
        known ? (100 * skipped / known) + "%" : "Unknown"] });
    }
  }
}

/** @param {unknown} value @param {string} choices */
const choice = (value, choices) => typeof value === "string" && choices.split(" ").includes(value) ? value : "—";

/** @param {Fields} f */
function basis(f) {
  return [choice(f.objective,"token_mean microbatch_mean"), choice(f.rank_reduction,"local global ddp_mean"),
    choice(f.precision,"float32 float64")];
}

/** @param {TrainingState} state @param {TrainingInput} input */
function comparisons(state, input) {
  const terms = table(state,"both","Independent terms",["Rank / attempt / step","Contribution","Loss sum","Targets","Objective","Reduction","Precision"]);
  for (const {target, fields:{loss_weighting:f}} of state.updates.values()) {
    if (!object(f)) continue;
    if (!Array.isArray(f.terms)) {
      missing(state,"Independent loss not checked");
      continue;
    }
    for (const [i,term] of f.terms.entries()) if (object(term)) {
      terms.push({target,cells:[key(target),String(i+1),reading(term.loss_sum).text,amount(term.target_count),...basis(f)]});
    }
  }
  if (input.history !== "resolved") return;
  const reports = input.reports ?? [];
  const rows = table(state,"both","Recorded comparisons",["Scope","Step","Evidence","Objective","Reduction","Precision",
    "Contributions","Loss sum","Targets","Observed","Expected","Tolerance"]);
  const checked = table(state,"both","Comparison coverage",["Scope","Compared","Missing","Last evidence"]);
  const plan = table(state,"data","Plan coverage",["Scope","Category","Finding","Compared","Waiting for"]);
  /** @param {string} scope @param {unknown} value */
  function planRows(scope,value) {
    if (!object(value) || !object(value.categories)) return;
    for (const name of ["grouping","units","total_updates","plan_inconsistent"]) {
      const entry = value.categories[name];
      if (!object(entry)) continue;
      plan.push({cells:[scope,name,choice(entry.state,"matched mismatch pending unavailable not_declared"),amount(entry.compared),
        choice(entry.waits_for,"batch_pass_unknown batch_ranks_missing batch_plan_incomplete_trace")]});
    }
  }
  /** @param {number|null} rank @param {unknown} block @param {unknown[]} hits */
  function reportRows(rank,block,hits) {
    if (!object(block) || !count(block.compared) || !count(block.missing)) return;
    const scope = rank == null ? "Job" : "Rank " + rank;
    const last = block.last;
    const reason = object(last) && last.state === "not_checked" ? "Not checked" : "Reported";
    checked.push({cells:[scope,amount(block.compared),amount(block.missing),reason]});
    if (block.missing) missing(state,"Missing comparisons · " + scope,Number(block.missing));
    for (const f of [last,...hits]) {
      if (!object(f) || !count(f.step) || f !== last && f.kind !== "loss_weighting_mismatch") continue;
      if (f !== last && object(last) && f.step === last.step && f.attempt === last.attempt && f.expected === last.expected) continue;
      const where = rank == null ? null : state.updates.get([rank,f.attempt,f.step].join("/"));
      const fields = basis(f);
      const attempts = f.attempts, ranks = f.ranks;
      const peers = rank == null && Array.isArray(ranks) && object(attempts) &&
        ranks.length === reports.length && f.world_size === ranks.length && ranks.every((r,i) => r === i && count(attempts[r])) ?
        ranks.map((r) => state.updates.get([r,attempts[r],f.step].join("/"))?.target).filter((p) => p != null) : [];
      if (rank == null && !f.state && peers.length !== reports.length) {
        missing(state, "Missing comparison participants");
        continue;
      }
      if (rank != null && !where) missing(state,"Unresolved comparison update");
      const ok = (rank == null || where) && !fields.includes("—") && !f.state && [f.observed,f.expected,f.tolerance].every(Number.isFinite) &&
        Number(f.tolerance) >= 0 && (rank == null ? fields[1] !== "local" : fields[1] === "local");
      rows.push({target:where?.target,peers,cells:[scope,amount(f.step),!ok ? "Not checked" : f === last ? "Latest" : "Finding",
        ...fields,amount(f.contributions),reading(f.loss_sum).text,amount(f.target_count),reading(f.observed).text,
        ok ? String(f.expected) : "—",ok ? String(f.tolerance) : "—"]});
    }
  }
  for (const report of reports) {
    if (partsChanged({report}) || report.behind) {
      missing(state,"Report awaiting refresh");
      continue;
    }
    reportRows(report.rank,report.loss_weighting,report.incidents ?? []);
    planRows("Rank " + report.rank,report.batch_plan);
  }
  const joint = currentWeighting(input.status ?? null,reports);
  if (joint) reportRows(null,joint,joint.incidents);
  else if (input.status?.replica?.loss_weighting) missing(state,"Rank comparison pending");
  planRows("Job",currentPlan(input.status ?? null,reports));
}


/** @param {import("../../../types/training").Boundary["groups"]} reports */
export function optimizerDecisions(reports) {
  /** @type {Map<string,Set<boolean>>} */
  const decisions = new Map();
  for (const {outcomes} of reports.values()) for (const {optimizer,skipped} of outcomes) {
    const id = amount(optimizer);
    const values = decisions.get(id) ?? new Set();
    if (typeof skipped === "boolean") values.add(skipped);
    decisions.set(id,values);
  }
  return decisions;
}
