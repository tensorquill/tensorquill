/** @import { Fields, TrainingState, Window, TrainingPoint } from "../../../types/training.js" */
/** @typedef {ReturnType<typeof import("./training-inputs.js").inputs>[number]} Input */
import { validate, key, requireFact, count, missing, object, amount, ordered, table } from "./training-inputs.js";

const identity = ["dataset", "revision", "split", "partition", "shard"];
const draw = ["loader", "batch", "origin_pass"];

/** @param {Fields} fields @param {string[]} names */
const ids = (fields, names) => names.map((n) => fields[n] ?? "—").join("/");

/** @param {Input} input @returns {Window} */
function batch({ header: f, details, target, attached }) {
  if (f.consumed === true) {
    validate(f, "observed_step group mb", "loader batch origin_pass dataset split revision window data_mb epoch plan partition shard " +
      "rows examples sequences slots padding non_padding eligible supervised masked unknown_source ignore_index weight",
      "consumed carried dropped pending packed boundaries shifted caller_shifted loss_mask");
    requireFact(!f.dropped && !f.pending && (!f.carried || draw.every((name) => count(f[name]))));
    target = { ...target, entity: `group/${f.group}/mb/${f.mb}`, sample: { ...target.sample, step: String(f.observed_step) } };
  } else {
    validate(f, "loader batch origin_pass", "dataset split revision window partition shard plan epoch", "consumed pending dropped");
    requireFact(f.consumed === false && !details.length && !(f.pending && f.dropped));
  }
  const normalized = {...f};
  for (const flag of ["pending","dropped"]) if (f[flag] === false) delete normalized[flag];
  return { facts: normalized, target, attached, sources: new Map(), lengths: new Map() };
}

/** @param {Window} b */
const drawKey = (b) => [b.target.rank,b.target.sample.attempt,ids(b.facts,draw)].join("/");

/** @param {Window} b */
const claim = (b) => `${drawKey(b)}/${b.facts.consumed || b.facts.dropped ? "outcome" : b.facts.pending ? "pending" : "unknown"}`;

/** @param {Window} b */
const scopeKey = (b) => claim(b) + "/" + ids(b.facts,identity);

/** A draw can have multiple pieces in one update. Index each overlap by the
 * common namespace fields. The five optional fields bound this to 32 passes.
 * @param {Window[]} entries */
function conflicts(entries) {
  const known = entries.filter((b) => draw.every((n) => count(b.facts[n])));
  /** @param {Window} b */
  const mask = (b) => identity.reduce((v,k,i) => v | (count(b.facts[k]) ? 1 << i : 0), 0);
  const masks = new Set(known.map(mask));
  const invalid = new Set();
  for (const other of masks) {
    const claims = new Map();
    for (const b of known) {
      const f = b.facts;
      const part = identity.filter((_,i) => (mask(b) & other) & (1 << i));
      const id = [claim(b),ids(f,part), mask(b)].join("/");
      const update = f.observed_step + "/" + f.group;
      const value = claims.get(id) ?? { update, mixed: false, dropped: false, consumed: false, carried: new Set() };
      value.dropped ||= f.dropped === true;
      value.consumed ||= f.consumed === true;
      if (f.carried) value.carried.add(update);
      value.mixed ||= update !== value.update;
      claims.set(id,value);
    }
    for (const b of known) {
      if (mask(b) !== other) continue;
      const f = b.facts;
      for (const candidate of masks) {
        const part = identity.filter((_,i) => (candidate & other) & (1 << i));
        const id = [claim(b),ids(f,part), candidate].join("/");
        const v = claims.get(id);
        if (!v) continue;
        const update = f.observed_step + "/" + f.group;
        const competing = f.carried ? v.mixed || v.update !== update :
          v.carried.size > 1 || v.carried.size === 1 && !v.carried.has(update);
        if (f.consumed ? v.dropped || competing : v.consumed || candidate !== other) invalid.add(scopeKey(b));
      }
    }
  }
  return invalid;
}

/** @param {Window[]} members @param {string} field */
function total(members, field) {
  let n = 0, sum = 0n;
  for (const {facts} of members) {
    const value = facts[field];
    if (!count(value)) continue;
    sum += BigInt(value);
    n++;
  }
  return n > 0 && n === members.length ? String(sum) : n ? sum + " · " + n + " of " + members.length + " counted" : "Unknown";
}

/** @param {TrainingState} state @param {Window[]} rows */
function groupTotal(state, rows) {
  const {target, facts} = rows[0];
  const group = state.batchTotals?.totals.get(key(target) + "/" + facts.group);
  return group && Number(group.microbatches) === rows.length ? group : null;
}

/** @param {import("../../../types/calculations").BatchTotal|null} group
 * @param {"slots"|"padding"|"non_padding"|"eligible"|"supervised"|"rows"|"examples"} field */
function sharedCount(group, field) {
  if (!group) return "Unknown";
  const value = group[field];
  if (typeof value === "string") return value;
  const n = group.observed?.[field];
  return n ? n.total + " · " + n.count + " of " + group.microbatches + " counted" : "Unknown";
}

/** @param {TrainingState} state @param {Input[]} observations @param {boolean} [workOnly] */
export function batches(state, observations, workOnly = false) {
  const consumed = table(state, "data", "Consumed microbatches", ["Rank / attempt / step", "Group", "Batch", "Data note",
    "Loader / draw / pass", "Carried", "Dataset / revision / split / partition / shard", "Epoch", "Plan", "Window", "Weight", "Attached"]);
  const groups = table(state, "both", "Accumulation groups", ["Rank / attempt / step", "Group", "Observed", "Expected in update", "Rows", "Examples", "Scope"]);
  const tails = table(state, "data", "Draw history", ["Rank / attempt / step", "Loader / draw / pass", "Notice", "Outcome"]);
  /** @type {Map<string,Window[]>} */
  const byGroup = new Map();
  /** @type {Map<string,Window>} */
  const seen = new Map();
  const all = [];
  const bad = new Set(), signatures = new Map();
  for (const observation of observations) {
    if (observation.name !== "microbatch") continue;
    try {
      const b = batch(observation), f = b.facts;
      populations(b, observation.details);
      all.push(b);
      const slots = qty(f.slots), padding = qty(f.padding);
      if (f.non_padding == null && slots != null && padding != null) {
        b.facts = {...f, non_padding:String(slots - padding), derived:true};
      }
      const id = f.consumed ? key(b.target) + "/" + f.group + "/" + f.mb :
        [b.target.rank,b.target.sample.attempt,ids(f,draw),ids(f,identity),Boolean(f.pending),Boolean(f.dropped)].join("/");
      const signature = JSON.stringify([ordered(f), observation.details.map(ordered).sort()]);
      if (!seen.has(id)) {
        seen.set(id,b);
        signatures.set(id,signature);
      } else if (signatures.get(id) !== signature) {
        bad.add(id);
        missing(state,"Conflicting microbatch");
      }
    } catch {
      missing(state,"Unreadable microbatch");
    }
  }
  const entries = [...seen].filter(([id]) => !bad.has(id)).map(([,item]) => item);
  const rejected = conflicts(all);
  if (rejected.size) missing(state, "Conflicting draws", rejected.size);
  const outcomes = new Map();
  /** @param {Window} b */
  const outcomeKey = (b) => drawKey(b) + "/" + ids(b.facts,identity);
  /** @type {Map<string,{size:number, ordinals:Set<string>}>} */
  const byUpdate = new Map();
  const kept = [];
  for (const b of entries) {
    const { facts: f, target, attached } = b;
    if (rejected.has(scopeKey(b))) continue;
    if (f.dropped) outcomes.set(outcomeKey(b), "Dropped");
    if (!f.consumed) continue;
    const id = key(target), update = state.updates.get(id);
    if (!update || update.conflict) {
      state.unlinked.push({cells:[[target.rank,target.sample.attempt,attached].join("/"),amount(f.observed_step),amount(f.group),"Batch " + f.mb,
        amount(f.rows) + " rows · " + amount(f.non_padding) + " valid tokens"]});
      missing(state,state.closed ? "Missing consuming update" : "Unresolved consuming update");
      continue;
    }
    kept.push(b);
    const population = byUpdate.get(id) ?? {size:0,ordinals:new Set()};
    population.size++;
    population.ordinals.add(String(f.mb));
    byUpdate.set(id,population);
    if (draw.every((k) => count(f[k]))) outcomes.set(outcomeKey(b), "Consumed at " + id);
    const group = id + "/" + f.group;
    if (!byGroup.has(group)) byGroup.set(group, []);
    byGroup.get(group)?.push(b);
    consumed.push({ target, cells: [id, amount(f.group), amount(f.mb), amount(f.data_mb), ids(f,draw), f.carried ? "Yes" : "—",
      ids(f,identity), amount(f.epoch), amount(f.plan), amount(f.window), String(f.weight ?? "—"), attached] });
  }
  for (const b of entries) {
    const f = b.facts;
    if (f.consumed || rejected.has(scopeKey(b))) continue;
    tails.push({ target: b.target, cells: [key(b.target), ids(f,draw), f.pending ? "Pending" : f.dropped ? "Dropped" : "Unknown",
      outcomes.get(outcomeKey(b)) ?? "Unresolved"] });
  }
  const support = table(state,"both","Recorded update counts",["Rank / attempt / step","Microbatches","Noted","Training notes","All notes","Supplied","Batch source"]);
  for (const [id,u] of state.updates) {
    const data = object(u.fields.data) ? u.fields.data : {};
    const population = byUpdate.get(id);
    const observed = population?.size;
    u.support = !!population && observed === Number(u.fields.microbatches) && population.ordinals.size === observed &&
      [...population.ordinals].every(mb=>Number(mb) < population.size);
    if (observed && !u.support) missing(state,state.closed ? "Incomplete grouping" : "Unresolved grouping");
    support.push({target:u.target,cells:[id,amount(u.fields.microbatches),amount(u.fields.microbatches_noted),amount(data.train_batches),
      amount(data.batches),amount(observed),observed != null ? "Supplied" :
        object(u.fields.data) ? "Recorded" : state.closed ? "Not observed" : "Unresolved"]});
  }
  for (const members of byGroup.values()) {
    const {target, facts} = members[0];
    const id = key(target);
    const expected = state.updates.get(id)?.fields.microbatches;
    const complete = state.updates.get(id)?.support;
    const shared = groupTotal(state, members);
    if (state.batchTotals && !shared) missing(state, "Unavailable batch total");
    groups.push({target:{...target,entity:"group/"+facts.group}, cells:[id, amount(facts.group), String(members.length), amount(expected),
      ...(/** @type {const} */ (["rows", "examples"])).map(field => state.batchTotals ? sharedCount(shared, field) : total(members, field)),
      !state.closed ? "Unresolved" : complete ? "Counted" : "Incomplete"]});
  }
  launches(state);
  if (workOnly) return kept;
  unique(state, observations);
  partitions(state, kept);
  distributions(state, kept);
  return kept;
}

/** @param {unknown} v */
const qty = (v) => count(v) ? BigInt(v) : null;

/** @param {Window} b @param {Fields[]} details */
function populations({facts:f, sources, lengths}, details) {
  const slots = qty(f.slots), pad = qty(f.padding), tokens = qty(f.non_padding), n = qty(f.sequences);
  let capacity = (slots ?? 2n ** 63n - 1n) - (pad ?? 0n);
  requireFact(capacity >= 0n);
  if (pad != null && slots != null && tokens != null) requireFact(tokens === capacity);
  if (tokens != null) {
    requireFact(tokens <= capacity);
    capacity = tokens;
  }
  if (qty(f.rows) === 0n) {
    requireFact(!slots && !pad && !tokens && !n);
    capacity = 0n;
  }
  if (f.boundaries) {
    if (n === 0n) {
      requireFact(!tokens && !(slots != null && pad != null && capacity));
      capacity = 0n;
    }
    if (n != null) requireFact(n <= capacity);
    if (f.shifted && capacity) capacity -= n ?? 1n;
  }
  const supervised = qty(f.supervised), masked = qty(f.masked), eligible = qty(f.eligible);
  const counted = (supervised ?? 0n) + (masked ?? 0n);
  requireFact(counted <= (eligible ?? counted) && (eligible ?? counted) <= capacity);
  if (supervised != null && masked != null && eligible != null) requireFact(counted === eligible);
  requireFact(f.caller_shifted == null || f.shifted === true);
  let mass = 0n, size = 0n, sequences = 0n;
  for (const row of details) {
    if ("source_id" in row) {
      validate(row, "source_id non_padding");
      const value = qty(row.non_padding);
      requireFact(value != null && !sources.has(String(row.source_id)));
      sources.set(String(row.source_id),value);
      mass += value;
    } else {
      validate(row, "length sequences");
      const value = qty(row.sequences), length = qty(row.length);
      requireFact(length && value != null && !lengths.has(String(length)));
      lengths.set(String(length), value);
      sequences += value;
      size += value * length;
    }
  }
  const unknown = qty(f.unknown_source);
  if (sources.size || unknown != null) requireFact(unknown != null && mass + unknown === tokens);
  if (lengths.size) requireFact(f.boundaries && n === sequences && tokens === size);
}

/** @param {bigint|null} n @param {bigint|null} d */
export function percent(n,d) {
  if (n == null || !d) return "—";
  const p = Number((n * 10000n + d / 2n) / d) / 100;
  return percentLabel(p,n,d);
}

/** @param {number|null|undefined} p @param {bigint|null} n @param {bigint|null} d */
function percentLabel(p,n,d) {
  if (p == null || n == null || !d) return "—";
  return p === 0 && n ? "<0.01%" : p === 100 && n !== d ? ">99.99%" : p + "%";
}

/** @param {TrainingState} state @param {Window[]} kept */
function distributions(state, kept) {
  const tokens = table(state,"data","Token populations",["Rank / attempt / step · group / batch", "Slots","Padding","Non-padding","Eligible",
    "Supervised","Masked","Target shift","Valid basis","Supervised / eligible","Supervised / valid","Packed occupancy"]);
  const histogram = table(state,"data","Sequence lengths",["Rank / attempt / step · group / batch","Length × sequences","Median","P95"]);
  const source = table(state,"data","Source mix",["Rank / attempt / step · group / batch","Dataset / split / revision","Window","Source","Non-padding","Share"]);
  const drift = table(state,"data","Source drift",["Scope","Baseline window","Window","Baseline counts","Current counts","Total variation"]);
  /** @type {Map<string, Map<string, { first: bigint, last: bigint, total: bigint, known: boolean, batches: number, values: Map<string,bigint> }>>} */
  const windows = new Map();
  const shared = state.batchTotals;
  const visible = new Map();
  for (const { facts:f, target, sources, lengths } of kept) {
    const label = key(target) + " · " + f.group + "/" + f.mb;
    const calculated = shared?.distributions.get([key(target),f.group,f.mb].join("/"));
    if (shared && !calculated && (sources.size || lengths.size || f.unknown_source != null || f.packed || hasTargets(f)))
      missing(state,"Unavailable batch distribution");
    const shifted = hasTargets(f);
    const stage = !shifted ? "Unknown" : !f.shifted ? "Unshifted" :
      f.caller_shifted === true ? "Caller" : f.caller_shifted === false ? "Model" : "Shifted";
    const supervised = shifted ? qty(f.supervised) : null;
    const nonpad = qty(f.non_padding);
    const slots = qty(f.slots);
    const nonPaddingShare = slots && nonpad != null && qty(f.padding) != null ?
      { fraction: Number(nonpad) / Number(slots), label: percent(nonpad, slots) } : undefined;
    const counts = { slots: slots?.toString() ?? null, valid: qty(f.padding) != null && nonpad != null ? String(nonpad) : null,
      supported: !!state.updates.get(key(target))?.support && state.closed,
      policy: hasTargets(f) ? targetPolicy(f) : null, eligible: qty(f.eligible)?.toString() ?? null,
      supervised: qty(f.supervised)?.toString() ?? null };
    const shares = shared ? [percentLabel(calculated?.supervised_percent,supervised,qty(f.eligible)),
      percentLabel(calculated?.supervised_valid_percent,supervised,nonpad),percentLabel(calculated?.packed_percent,nonpad,slots)] :
      [percent(supervised, qty(f.eligible)), percent(supervised, nonpad), percent(f.packed ? nonpad : null, slots)];
    tokens.push({target, tokens: counts, nonPaddingShare, cells:[label,...[f.slots,f.padding,f.non_padding,f.eligible,f.supervised,f.masked].map(amount),
      stage, f.derived ? "Slots − padding" : nonpad == null ? "—" : "Recorded", ...shares]});
    if (calculated?.length_histogram.length) {
      histogram.push({target,cells:[label,calculated.length_histogram.map(b => b.length + " × " + b.sequences).join(", "),
        calculated.median_length ?? "—",calculated.p95_length ?? "—"]});
    } else if (!shared && lengths.size) {
      const orderedBins = [...lengths].sort(([a],[b]) => Number(BigInt(a) - BigInt(b)));
      /** @param {bigint} p */
      function quantile(p) {
        let total = 0n;
        const support = qty(f.sequences);
        if (support) for (const [length,n] of orderedBins) {
          total += n;
          if (total * 100n >= support * p) return length;
        }
        return "—";
      }
      histogram.push({target, cells:[label,orderedBins.map(([size,n]) => size + " × " + n).join(", "),quantile(50n),quantile(95n)]});
    }
    const data = ["dataset","split","revision"];
    const identity = ids(f,data);
    const head = [label, identity, amount(f.window)];
    const unknown = qty(f.unknown_source) ?? nonpad;
    if (calculated) {
      for (const row of calculated.source_counts) source.push({target,cells:[...head,row.source_id,row.non_padding,
        percentLabel(row.share_percent,qty(row.non_padding),nonpad)]});
      source.push({target,cells:[...head,"Unknown",calculated.unknown_source ?? "—",
        percentLabel(calculated.unknown_percent,qty(calculated.unknown_source),nonpad)]});
    } else {
      for (const [k,n] of sources) source.push({target,cells:[...head,k,String(n),shared ? "—" : percent(n,nonpad)]});
      const share = shared ? (!sources.size && nonpad ? "100%" : "—") : percent(unknown,nonpad);
      source.push({target,cells:[...head,"Unknown",String(unknown ?? "—"),share]});
    }
    if (!data.every((name) => count(f[name])) || !count(f.window)) continue;
    const scope = [target.rank,target.sample.attempt,identity,ids(f,["partition","shard","plan"])].join("/");
    if (shared) {
      const id = scope + "/" + f.window;
      visible.set(id, (visible.get(id) ?? 0) + 1);
      continue;
    }
    const bucket = windows.get(scope) ?? new Map();
    const step = BigInt(target.sample.step);
    const window = bucket.get(String(f.window)) ?? {first:step,last:step,total:0n,known:true,batches:0,values:new Map()};
    window.total += nonpad ?? 0n;
    window.batches++;
    window.known &&= unknown === 0n && nonpad != null && count(f.partition) && state.updates.get(key(target))?.support === true;
    if (step < window.first) window.first = step;
    if (step > window.last) window.last = step;
    for (const [k,n] of sources) window.values.set(k,(window.values.get(k) ?? 0n) + n);
    bucket.set(String(f.window),window);
    windows.set(scope,bucket);
  }
  if (shared) for (const {scope,value:v} of shared.drift) {
    const id = scope + "/" + ids(v,["dataset","split","revision","partition","shard","plan"]);
    if (visible.get(id+"/"+v.baseline_window) !== v.baseline_batches || visible.get(id+"/"+v.window) !== v.batches) continue;
    /** @param {typeof v.source_mix} mix */
    const show = mix => mix.map(m=>m.source_id + " = " + m.non_padding).join(", ") || "—";
    drift.push({cells:[id,v.baseline_window,v.window,show(v.reference_mix),show(v.source_mix),
      state.closed && v.total_variation != null ? String(v.total_variation) : "—"]});
  }
  for (const [scope,bucket] of windows) {
    const windows = [...bucket].sort((a,b)=>Number(a[1].first-b[1].first));
    for (let i = 1; i < windows.length; i++) {
      const [a,left] = windows[i - 1], [b,right] = windows[i];
      let distance = "—";
      if (state.closed && left.last < right.first && left.known && right.known && left.total && right.total &&
          left.batches === right.batches && left.values.size === right.values.size &&
          [...left.values.keys()].every((k) => right.values.has(k))) {
        let delta = 0n;
        for (const [k,n] of left.values) {
          const diff = n * right.total - (right.values.get(k) ?? 0n) * left.total;
          delta += diff < 0n ? -diff : diff;
        }
        distance = String(Number(delta) / Number(2n * left.total * right.total));
      }
      /** @param {Map<string,bigint>} map */
      const show = (map) => [...map].map(([k,v]) => k + " = " + v).join(", ") || "—";
      drift.push({ cells: [scope,a,b,show(left.values),show(right.values),distance] });
    }
  }
}

/** @param {TrainingState} state @param {Input[]} observations */
function unique(state, observations) {
  const rows = table(state, "data", "Unique examples", ["Rank / attempt", "Dataset / split / revision", "Window", "Partition",
    "Namespace", "Examples", "Unique", "Universe", "Method", "Coverage"]);
  const names = [...identity,"window","equivalence_id","algorithm_id"];
  const shared = state.batchTotals;
  const projected = new Map(shared?.coverage.map(({scope,value}) => [scope + "/" + ids(value,names),value]));
  /** @type {Map<string,Fields|null>} */
  const values = new Map();
  for (const { name, header:f, target, details } of observations) {
    if (name !== "coverage") continue;
    const id = [target.rank,target.sample.attempt,ids(f,names)].join("/");
    if (shared) {
      const item = projected.get(id);
      if (!item || !f.authorized || !f.stable || details.length) missing(state,"Unavailable coverage");
      else values.set(id,item);
      continue;
    }
    try {
      validate(f, "dataset split revision window examples unique", "partition shard equivalence_id universe algorithm_id uncertainty",
        "authorized stable");
      const seen = qty(f.examples), distinct = qty(f.unique), universe = qty(f.universe);
      requireFact(f.authorized && f.stable && !details.length && (f.shard == null) !== (f.equivalence_id == null));
      requireFact((f.algorithm_id == null) === (f.uncertainty == null) && Number(f.uncertainty ?? 0) >= 0);
      requireFact(seen != null && distinct != null && distinct <= seen && (!seen || distinct || f.algorithm_id != null));
      requireFact(universe == null || distinct <= universe && (!seen || universe));
      const prior = values.get(id);
      if (prior === undefined) values.set(id,f);
      else if (prior && ordered(prior) !== ordered(f)) {
        values.set(id,null);
        missing(state,"Conflicting coverage");
      }
    } catch {
      missing(state,"Unsupported coverage");
    }
  }
  for (const [id,f] of values) {
    if (!f) continue;
    rows.push({ cells:[id.split("/",2).join("/"),ids(f,["dataset","split","revision"]),amount(f.window),amount(f.partition),
      f.shard != null ? "Shard " + f.shard : "Equivalence " + f.equivalence_id,amount(f.examples),amount(f.unique),amount(f.universe),
      f.algorithm_id == null ? "Exact" : "Estimate · method " + f.algorithm_id + " ± " + f.uncertainty + " examples",
      shared ? percentLabel(projected.get(id)?.unique_share,qty(f.unique),qty(f.universe)) :
        percent(qty(f.unique),qty(f.universe))] });
  }
}

/** @param {unknown} v @param {string} terms */
function word(v, terms) {
  return typeof v === "string" && terms.split(" ").includes(v) ? v.replaceAll("_"," ") : "—";
}

/** @param {TrainingState} state @param {Fields} fields @param {Fields} data */
function packedNotes(state, fields, data) {
  const notes = data.packed;
  const trained = qty(data.train_batches), total = qty(data.batches), n = qty(fields.microbatches);
  if (notes == null) return [];
  if (!Array.isArray(notes) || !notes.length || !trained || !total || !n || trained > total || trained > n ||
      Object.hasOwn(fields,"phase") && fields.phase !== "train" ||
      Object.hasOwn(fields,"microbatches_noted") && qty(fields.microbatches_noted) !== trained) {
    missing(state,"Invalid packed positions");
    return [];
  }
  const ordinals = new Map(), indices = new Map();
  for (const note of notes) if (object(note)) {
    ordinals.set(qty(note.train_mb),(ordinals.get(qty(note.train_mb)) ?? 0) + 1);
    indices.set(qty(note.mb),(indices.get(qty(note.mb)) ?? 0) + 1);
  }
  const pairs = [], conflicts = new Set();
  let high = -1n, most = 0n;
  for (const note of notes) {
    if (!object(note)) continue;
    const index = qty(note.train_mb), mb = qty(note.mb);
    if (index == null || mb == null || index >= trained || index > mb || mb - index > total - trained ||
        ordinals.get(index) !== 1 || indices.get(mb) !== 1) continue;
    const offset = mb - index;
    pairs.push({index,offset,note});
    if (index <= high || offset < most) conflicts.add(index);
    if (index > high) high = index;
    if (offset > most) most = offset;
  }
  let low = trained, least = total - trained;
  for (let i = pairs.length - 1; i >= 0; i--) {
    const {index,offset} = pairs[i];
    if (index >= low || offset > least) conflicts.add(index);
    if (index < low) low = index;
    if (offset < least) least = offset;
  }
  if (conflicts.size || pairs.length !== notes.length) missing(state,"Invalid packed positions");
  if (pairs.length === notes.length && BigInt(pairs.length) < trained) {
    const absent = trained - BigInt(pairs.length);
    if (absent <= BigInt(Number.MAX_SAFE_INTEGER)) missing(state,"Missing packed notes",Number(absent));
    else missing(state,"Missing packed notes · " + absent);
  }
  if (n > trained) missing(state,"Unnoted training batches");
  return pairs.filter(({index})=>!conflicts.has(index)).map(({note})=>note);
}

const layout = ["packed_layout_missing","packed_layout_untrusted","packed_layout_invalid"];
const targets = ["packed_targets_missing","packed_targets_invalid","packed_target_conflict"];
/** @type {Record<string,string[]>} */
const reasons = {
  position: [...layout,"packed_policy_unknown","packed_positions_missing","packed_positions_invalid","packed_capture_unavailable"],
  first_token: [...layout,...targets,"packed_capture_unavailable"],
  padding: [...targets,"packed_padding_unknown","packed_attention_invalid","packed_padding_conflict","packed_capture_unavailable"],
};

/** @param {string} check @param {unknown} codes @returns {codes is string[]} */
function validReasons(check,codes) {
  if (!Array.isArray(codes) || codes.length > reasons[check].length) return false;
  const present = reasons[check].filter((code)=>codes.includes(code));
  return present.length === codes.length && present.every((code,i)=>codes[i] === code);
}

/** @param {TrainingState} state @param {Window[]} observations
 * @param {import("../../../types/evidence.js").Incident[]} incidents */
export function recorded(state, observations, incidents) {
  const batches = table(state,"data","Recorded batches",["Rank / attempt / step","Counted","Uncounted","Training","Slots","Padding",
    "Non-padding","Supervised","Supervised / valid","Min","Max","Label convention","Detail omitted","Reported fraction"]);
  const notes = table(state,"data","Recorded microbatches",["Rank / attempt / step","Data note","Slots","Padding","Valid","Supervised","Labels"]);
  const masks = table(state,"data","Masked reply batches",["Rank / attempt / step","Data note","Scope"]);
  const endings = table(state,"data","Reply endings",["Rank / attempt / step","Masked","Eligible","Masked / eligible","Shift",
    "Policy","Boundary","Masked batches","Supervised","Counted","Unread","Missing","Excluded","Truncated","Unknown","Padding only","Empty batch","No reply","Scope","Uncounted"]);
  const packed = table(state,"data","Packed targets",["Rank / attempt / step","Data note","Training batch","Policy","Alignment",
    "Check","Checked","Violations","Gaps","Reasons"]);
  const plan = table(state,"both","Recorded batch plans",["Rank / attempt / step","Scope","Microbatches","Rows","Examples","Updates","Tail"]);
  const groups = table(state,"data","Recorded pass groups",["Rank / attempt / step","Group in update","Microbatches","Rows","Examples","Pass ended"]);
  const labels = "causal_lm_shifted shift_labels unshifted explicit mixed loss_mask";
  const byBatch = new Map();
  for (const {facts:f, target} of observations) {
    if (!count(f.data_mb) || !f.consumed || !count(f.mb) || !count(f.group) || !count(f.observed_step)) continue;
    const id = [target.rank,target.sample.attempt,f.observed_step,f.data_mb].join("/");
    const entity = `group/${f.group}/mb/${f.mb}`;
    byBatch.set(id, byBatch.has(id) && byBatch.get(id) !== entity ? null : entity);
  }
  const hits = new Map();
  for (const incident of incidents) {
    if (!count(incident.attempt)) continue;
    if (incident.kind === "loss_mask_empty" && "microbatches" in incident && Array.isArray(incident.microbatches)) {
      for (const item of incident.microbatches) if (object(item) && count(item.mb)) {
        const id = [incident.rank,incident.attempt,incident.step,incident.kind,item.mb].join("/");
        hits.set(id,hits.has(id) ? undefined : incident);
      }
    }
    const where = [incident.rank, incident.attempt, incident.step, incident.kind, incident.train_mb].join("/");
    hits.set(where,hits.has(where) ? undefined : incident);
  }
  for (const {target, fields, conflict} of state.updates.values()) {
    if (conflict) continue;
    const id = key(target);
    const header = fields.batch_plan;
    if (object(header) && header.v === 1 && object(header.plan)) {
      const f = header.plan;
      plan.push({target,cells:[id,word(f.scope,"rank job"),...[f.microbatches,f.rows,f.examples,f.updates].map(amount),word(f.tail,"carry drop flush")]});
    }
    if (object(fields.batch_units) && Array.isArray(fields.batch_units.groups)) {
      for (const [i,g] of fields.batch_units.groups.entries()) {
        if (object(g)) groups.push({target,cells:[id,String(i+1),amount(g.n),amount(g.rows),amount(g.examples),g.end === true ? "Yes" : "Unconfirmed"]});
      }
    }
    if (!object(fields.data)) continue;
    const data = fields.data;
    const convention = word(data.label_convention, labels);
    if (data.coverage_complete === false || data.microbatches_truncated) missing(state,"Incomplete recorded batches");
    const trainingOnly = count(data.batches) && data.batches === data.train_batches && (!Object.hasOwn(fields,"phase") || fields.phase === "train");
    if (!trainingOnly) missing(state,"Mixed or unresolved training notes");
    const known = trainingOnly && data.coverage_complete === true && count(data.batches_counted) && data.batches_counted === data.batches &&
      convention !== "—" && convention !== "mixed";
    batches.push({target,cells:[id,...[data.batches_counted,data.uncounted_batches ?? (known ? 0 : null),data.train_batches,
      data.input_tokens,data.pad_tokens,data.non_pad_tokens,data.loss_tokens].map(amount),
      known ? percent(qty(data.loss_tokens),qty(data.non_pad_tokens)) : "—",amount(data.min_loss_tokens),amount(data.max_loss_tokens),
      convention,data.microbatches_truncated ? "Truncated" : "—",
      trainingOnly && typeof data.counted_loss_frac === "number" && convention !== "—" && convention !== "mixed" && data.counted_loss_frac >= 0 &&
        data.counted_loss_frac <= 1 ? String(Number((data.counted_loss_frac * 100).toPrecision(5))) + "% · counted only" : "—"]});
    /** @param {unknown} mb @returns {TrainingPoint} */
    function native(mb) {
      return {...target,entity:"data/" + mb,related:byBatch.get(id + "/" + mb) ?? undefined};
    }
    const all = qty(data.batches);
    if (Array.isArray(data.microbatches)) {
      const seen = new Map();
      for (const row of data.microbatches) if (object(row)) seen.set(qty(row.mb),(seen.get(qty(row.mb)) ?? 0)+1);
      for (const row of data.microbatches) {
        const index = object(row) ? qty(row.mb) : null;
        if (!object(row) || index == null || all == null || index >= all || seen.get(index) !== 1) {
          missing(state,"Unresolved data note");
          continue;
        }
        notes.push({target:native(index),incident:hits.get(`${id}/loss_mask_empty/${index}`),cells:[id,
          ...[row.mb,row.input_tokens,row.pad_tokens,row.non_pad_tokens,row.loss_tokens].map(amount),word(row.convention,labels)]});
      }
    }
    const r = data.reply_endings;
    if (object(r)) {
      const shift = word(r.shift, "caller model");
      const masked = qty(r.masked), eligible = qty(r.eligible), supervised = qty(r.supervised);
      const counted = qty(r.counted), unread = qty(r.unread) ?? 0n;
      const uncounted = all != null && counted != null ? all - counted - unread : null;
      const valid = trainingOnly && shift !== "—" && counted && eligible && masked != null && supervised != null && masked + supervised === eligible &&
        uncounted != null && uncounted >= 0n &&
        [r.replies,r.excluded,r.empty_batch,r.truncated,r.missing,r.pad_only,r.unknown,r.rows_without_reply].every(count);
      if (unread || uncounted || !valid) missing(state,"Incomplete reply coverage");
      const names = [...(Array.isArray(r.masked_mbs) ? r.masked_mbs : []),...(r.first_masked_mb == null ? [] : [r.first_masked_mb])];
      const batches = new Set();
      for (const mb of names) {
        if (count(mb) && all != null && BigInt(mb) < all && masked) batches.add(String(mb));
        else missing(state,"Unresolved masked note");
      }
      const scope = trainingOnly ? "Training" : "All notes";
      const incident = hits.get(`${id}/reply_terminator_masked/`);
      const peers = [...batches].map(native);
      for (const mb of batches) masks.push({target:native(mb),incident,cells:[id,mb,scope]});
      endings.push({target:peers.length > 1 ? undefined : peers[0] ?? target,peers,incident,
        support:incident ? {type:"reply", first:amount(r.first_masked_mb), batches:[...batches], shift, scope,
          policy:word(r.policy,"require observe"), boundary:word(r.boundary,"reply_mask reply_start sequence_end"),
          eligible:amount(r.eligible), masked:amount(r.masked), supervised:amount(r.supervised), excluded:amount(r.excluded),
          truncated:amount(r.truncated), padding:amount(r.pad_only), missing:amount(r.missing), unread:amount(r.unread),
          empty:amount(r.empty_batch), unknown:amount(r.unknown), absent:amount(r.rows_without_reply)} : undefined,
        cells:[id,amount(r.masked),amount(r.eligible),
        valid ? percent(masked,eligible) : "—",shift,word(r.policy,"require observe"),word(r.boundary,"reply_mask reply_start sequence_end"),
        [...batches].join(", ") || "—",
        ...[r.supervised,r.counted,r.unread,r.missing,r.excluded,r.truncated,r.unknown,r.pad_only,r.empty_batch,r.rows_without_reply].map(amount),
        scope,uncounted != null && uncounted >= 0n ? String(uncounted) : "Unknown"]});
    }
    for (const note of packedNotes(state,fields,data)) {
      const policy = word(note.position_policy,"continuous reset");
      const alignment = word(note.alignment,"caller model");
      for (const [check,kind] of [["position","packed_position_mismatch"],["first_token","packed_first_token_supervised"],
        ["padding","packed_padding_supervised"]]) {
        const measure = note[check];
        if (!object(measure) || !count(measure.checked) || !count(measure.violations) ||
            BigInt(measure.violations) > BigInt(measure.checked) || !validReasons(check,measure.reasons) ||
            (BigInt(measure.checked) > 0n || !measure.reasons.length) && (
              check !== "padding" && (word(note.source,"lengths offsets both") === "—" || word(note.padding_side,"left right none") === "—") ||
              (check === "position" ? policy : alignment) === "—")) {
          missing(state, "Unread packed comparison");
          continue;
        }
        if (measure.reasons.length) missing(state,"Packed capture gaps",measure.reasons.length);
        const incident = hits.get(id + "/" + kind + "/" + note.train_mb);
        packed.push({target:native(note.mb),incident,
          support:incident ? {type:"packed", mb:amount(note.mb), training:amount(note.train_mb), policy, alignment,
            source:word(note.source,"lengths offsets both"), padding:word(note.padding_side,"left right none"),
            checked:amount(measure.checked), violations:amount(measure.violations), gaps:measure.reasons.join(", ")} : undefined,
          cells:[id,amount(note.mb),amount(note.train_mb),policy,alignment,check.replace("_"," "),
            amount(measure.checked),amount(measure.violations),String(measure.reasons.length),measure.reasons.join(", ") || "—"]});
      }
    }
  }
}

/** @param {Fields} f */
function hasTargets(f) {
  return typeof f.shifted === "boolean" && (f.loss_mask === true || f.ignore_index != null) &&
    (f.packed === false || f.boundaries === true);
}

/** @param {unknown} units @returns {units is Fields} */
export function validUnits(units) {
  return object(units) && !units.invalid && Array.isArray(units.groups) &&
    units.groups.every(g=>object(g) && count(g.n) && BigInt(g.n) > 0n);
}

/** Only the catalog sees launch occurrences from fully displaced attempts.
 * @param {TrainingState} state */
function launches(state) {
  /** @type {Map<string,{refs:Set<string>,valid:boolean}>} */
  const attempts = new Map();
  for (const {target,fields} of state.updates.values()) {
    const id = target.rank + "/" + target.sample.attempt;
    const seen = attempts.get(id) ?? {refs:new Set(),valid:true};
    if (validUnits(fields.batch_units)) {
      const ref = fields.batch_units.launch_ref;
      if (typeof ref === "string" && /^[0-9a-f]{64}$/.test(ref)) seen.refs.add(ref);
    }
    if (object(fields.batch_plan) && fields.batch_plan.world_size != null && fields.batch_plan.world_size !== state.world) seen.valid = false;
    attempts.set(id,seen);
  }
  for (const update of state.updates.values()) {
    const {target,fields,launchOrdinal} = update;
    const attempt = attempts.get(target.rank + "/" + target.sample.attempt);
    if (!attempt?.valid || attempt.refs.size !== 1 || launchOrdinal == null ||
        !validUnits(fields.batch_units)) continue;
    const [ref] = attempt.refs;
    update.launch = ref + "/" + launchOrdinal;
  }
}

/** @param {Fields} facts */
function targetPolicy(facts) {
  return ids(facts,["ignore_index","loss_mask","shifted","caller_shifted","boundaries","packed"]);
}

/** @param {Window[]} rows */
function supervisedShare(rows) {
  const policies = new Set(rows.map(({facts}) => targetPolicy(facts)));
  if (policies.size !== 1) return "—";
  let eligible = 0n, supervised = 0n;
  for (const {facts:f} of rows) {
    const n = qty(f.eligible), trained = qty(f.supervised);
    if (n == null || trained == null || !hasTargets(f)) return "—";
    eligible += n;
    supervised += trained;
  }
  return percent(supervised, eligible);
}

/** @param {TrainingState} state @param {Window[]} kept @param {Map<string,Window[]>} [counted] */
export function partitions(state, kept, counted) {
  const totals = table(state,"data","Counted tokens",["Rank / attempt / step","Group","Microbatches","Slots","Padding","Valid",
    "Eligible","Supervised","Min","Max","Supervised / eligible"]);
  const parts = table(state,"data","Distinct data partitions",["Step · dataset / split / revision / window","Scope","Partitions",
    "Valid","Eligible","Supervised","Supervised / eligible"]);
  /** @type {Map<string,Window[]>} */
  const groups = new Map();
  /** @type {Map<string,Map<string,Map<number, Window[]>>>} */
  const sets = new Map();
  const required = new Map();
  for (const b of kept) {
    const {target,facts:f} = b;
    const at = key(target) + "/" + f.group;
    if (!groups.has(at)) groups.set(at,[]);
    groups.get(at)?.push(b);
    const data = ["dataset","split","revision","window"];
    required.set(target.sample.step,(required.get(target.sample.step) ?? 0)+1);
    if (state.scope.history !== "resolved" || !data.every((name) => count(f[name])) || !count(f.partition)) continue;
    const scope = target.sample.step + " · " + ids(f,data);
    if (!sets.has(scope)) sets.set(scope,new Map());
    const set = sets.get(scope);
    const id = String(f.partition);
    if (!set?.has(id)) set?.set(id,new Map());
    const owners = set?.get(id);
    if (!owners?.has(target.rank)) owners?.set(target.rank,[]);
    owners?.get(target.rank)?.push(b);
  }
  for (const rows of groups.values()) {
    const {target,facts} = rows[0];
    if (state.batchTotals) {
      const shared = groupTotal(state, rows);
      const p = shared?.supervised_percent;
      const share = p == null || !state.updates.get(key(target))?.support || !state.closed ? "—" :
        p === 0 && shared?.supervised !== "0" ? "<0.01%" :
        p === 100 && shared?.eligible !== shared?.supervised ? ">99.99%" : p + "%";
      totals.push({target:{...target,entity:"group/"+facts.group},cells:[key(target),amount(facts.group),String(rows.length),
        ...(/** @type {const} */ (["slots","padding","non_padding","eligible","supervised"])).map(field => sharedCount(shared, field)),
        shared?.min_supervised ?? "—", shared?.max_supervised ?? "—", share]});
      continue;
    }
    const counted = rows.map(({facts:f}) => qty(f.supervised)).filter((x) => x != null);
    const min = counted.length ? String(counted.reduce((a,b) => a < b ? a : b)) : "—";
    const max = counted.length ? String(counted.reduce((a,b) => a > b ? a : b)) : "—";
    totals.push({target:{...target,entity:"group/"+facts.group},cells:[key(target),amount(facts.group),String(rows.length),
      ...["slots","padding","non_padding","eligible","supervised"].map((k) => total(rows,k)),min,max,
      state.updates.get(key(target))?.support && state.closed ? supervisedShare(rows) : "—"]});
  }
  for (const [scope, set] of sets) {
    /** @type {Window[]} */
    const rows = [];
    let confirmed = 0;
    const uncertain = new Set();
    const participants = new Set(), launches = new Set();
    const step = scope.split(" ")[0];
    let supported = state.closed && !!state.world, observations = 0;
    for (const owners of set.values()) {
      const fields = [...draw,"group","mb","slots","padding","non_padding","eligible","supervised","masked","boundaries",
        "shifted","caller_shifted","packed","shard","ignore_index","loss_mask","plan"];
      const claims = [...owners.values()];
      for (const claim of claims) for (const entry of claim) {
        const {target,facts} = entry;
        const update = state.updates.get(key(target));
        observations++;
        participants.add(target.rank);
        launches.add(update?.launch);
        supported &&= !!update?.support && !!update.launch && target.rank >= 0 && target.rank < Number(state.world) &&
          draw.every((k)=>count(facts[k]));
      }
      const variants = new Set(claims.map((entries) => entries.map((b) => ids(b.facts,fields)).sort().join(",")));
      if (variants.size !== 1) {
        missing(state,"Inconsistent partition");
        continue;
      }
      if (counted && claims.length > 1) {
        for (const field of ["rows","examples"]) {
          const values = new Set(claims.map(entries => entries.map(b => ids(b.facts,["group","mb",field])).sort().join(",")));
          if (values.size !== 1) uncertain.add(field);
        }
      }
      confirmed++;
      rows.push(...claims[0]);
    }
    const partial = confirmed !== set.size || !supported || participants.size !== state.world || launches.size !== 1 ||
      required.get(step) !== observations;
    if (partial) {
      if (participants.size > 1 || Number(state.world) > 1) missing(state,"Unresolved data partitions");
      rows.length = 0;
    }
    if (!partial) counted?.set(step, uncertain.size ? rows.map(row => {
      const facts = {...row.facts};
      for (const field of uncertain) delete facts[field];
      return {...row, facts};
    }) : rows);
    parts.push({cells:[scope,partial ? "Unresolved" : "Observed", partial ? "—" : String(confirmed),
      ...["non_padding","eligible","supervised"].map((k) => total(rows,k)),partial ? "—" : supervisedShare(rows)]});
  }
}
