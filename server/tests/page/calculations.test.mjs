import assert from "node:assert/strict";
import { metricReader } from "../../ui/js/catalog-data.js";

const generation = "9".repeat(32);
const catalog = { generation, items: [], calculation_reads: true, scan_complete: true, scan_in_progress: false,
  missing_ranges: [], missing_omitted: 0, next_page_token: null };
const result = (type, value, step = "2") => ({
  kind: "derived", rank: 0, attempt: "7", ordinal: null, step, type, value, status: "available", reason: null,
  units: {}, inputs: [{ id: "a".repeat(64), rank: 0, attempt: "7", ordinal: null, seq: null, step }],
});
const response = (calculation, items, extra) => ({
  calculation, generation, items, status: "available", reason: null, history: "resolved", rank: null,
  attempt: null, complete: true, missing_ranges: [], missing_omitted: 0, next_page_token: null, ...extra,
});
const sample = result("sample", { rank: 0, attempt: "7", attachments: ["2"], name: "host_cpu", origin: "supplied",
  host: "1", observed_ns: "7000000000000000001", reason: "baseline" });
const params = path => new URL(path, "http://localhost").searchParams;

export const tests = {
  async "calculation scans follow opaque continuations even on empty pages and retain missing fields"() {
    const tokens = [];
    const reader = metricReader("trial", async (path, options) => {
      assert.equal(options.accept, null);
      const query = params(path);
      assert.equal(query.get("generation"), generation);
      assert.equal(query.get("calculation"), "host");
      tokens.push(query.get("page_token"));
      return tokens.length === 1 ? response("host", [], { status: "scanning", complete: false, next_page_token: "a+/=" }) :
        response("host", [sample]);
    });
    const window = await reader.calculate("host", generation);
    assert.deepEqual(tokens, [null, "a+/="]);
    assert.equal(window.items.length, 1);
    assert.equal(window.items[0].value.observed_ns, "7000000000000000001");
    assert.equal(window.items[0].value.reason, "baseline");
    assert.equal(window.items[0].value.cpu_percent, undefined);
  },
  async "calculation chains reject changed generation, selection, family, observer or repeated token"() {
    for (const fault of [{generation: "b".repeat(32)}, {rank: 0}, {history: "historical"}, {calculation: "phases"},
      {items: [{...sample, attempt: "2"}]}, {items: [{...sample, kind: "recorded"}]}, {next_page_token: "used", complete:false}]) {
      const reader = metricReader("trial", async () => response("host", [sample], fault));
      await assert.rejects(reader.calculate("host", generation, "used"), { status: 409 });
    }
  },
  async "an interrupted aggregate releases the page without replaying its continuation"() {
    let calls = 0;
    const reader = metricReader("trial", async () => {
      calls++;
      reader.cancel();
      return response("host", [sample], { complete: false, next_page_token: "used" });
    });
    assert.equal(await reader.calculate("host", generation), undefined);
    assert.equal(calls, 1);
  },
};

const span = result("span", { rank: 0, attempt: "7", attachments: ["3"], observed_step: "2", process: "1",
  phase: "step", operation: "2", start_ns: "7000000000000000000", end_ns: "7000000005000000000",
  elapsed_ms: 5000, covered_ms: 2000, active_ms: null, wait_ms: null, wait_percent: null, reason: "unknown_pauses",
  if_pauses_confirmed: { status: "available", reason: null, active_ms: 3000, wait_ms: 1000, wait_percent: 100 / 3 } });
const step = result("work_step", { start_ns: span.value.start_ns, end_ns: span.value.end_ns,
  counts: { attempted_updates: "1", non_padding: "1000", applied_updates: "0", rows: null } });
const summary = result("work_rates", { scope: "job", process: "1", world_size: 1, attempts: [{rank: 0, attempt: "7"}],
  count: 1, first_step: "2", last_step: "2", elapsed_ns: "5000000000", between_ns: "0", timed_ns: "5000000000",
  if_pauses_confirmed: { status: "available", active_ns: "2000000000", paused_ns: "3000000000", reason: null },
  rates: [
    { unit: "non_padding", total: "1000", elapsed_per_second: 200, active_per_second_if_confirmed: 500 },
    { unit: "attempted_updates", total: "1", elapsed_per_second: 0.2, active_per_second_if_confirmed: 0.5 },
    { unit: "applied_updates", total: "0", elapsed_per_second: 0, active_per_second_if_confirmed: 0 },
    { unit: "rows", total: null, elapsed_per_second: null, active_per_second_if_confirmed: null },
  ].map(row => ({...row, forecast_reason: "insufficient_history", half_rates: null})), timing: {source: "span", count: 1, p50_ms: 5000, p95_ms: 5000}, spread: [],
});
function scope(attempt = 7, world_size = 1) {
  const ranks = [{rank: 0, attempt, last_step: 3}];
  const model = { ranks, status: {world_size, ranks} };
  return hostScope(model, false, model);
}

import {hostModel, hostScope} from "../../ui/js/logic/host-view.js";
import {hostReader} from "../../ui/js/host-data.js";

async function host(work = response("work_rates", [step, summary])) {
  const replies = { host: response("host", [sample]), phases: response("phases", [span]), work_rates: work };
  const reader = hostReader("trial", async path => {
    const query = params(path);
    return query.has("calculation") ? replies[query.get("calculation")] : catalog;
  });
  return reader.load(null);
}

tests["shared host history preserves delayed attachments and confirms pause-dependent values separately"] = async () => {
  const input = await host();
  const plain = hostModel("trial", input, scope(), false);
  const active = hostModel("trial", input, scope(), true);
  const phase = model => model.tables.find(t => t.title === "Host phases").rows[0];
  assert.deepEqual(phase(plain).target.sample, {attempt: "7", step: "3"});
  assert.deepEqual(phase(plain).cells.slice(5, 11), ["2","5000","2000","—","—","—"]);
  assert.deepEqual(phase(active).cells.slice(8, 11), ["3000","1000",String(100 / 3)]);
  assert.equal(active.tables.find(t => t.title === "Host CPU").rows[0].cells[2], "—");
  assert.deepEqual(plain.rates.tables[0].rows[0].cells, ["Valid tokens","1000","—","200"]);
  assert.deepEqual(active.rates.tables[0].rows[0].cells, ["Valid tokens","1000","500","200"]);
  assert.deepEqual(active.rates.tables[0].rows.find(r => r.cells[0] === "Applied updates").cells, ["Applied updates","0","0","0"]);
  assert.deepEqual(active.rates.tables[0].rows.find(r => r.cells[0] === "Rows").cells, ["Rows","—","—","—"]);
  assert.equal(active.rates.steps[0].start, 7000000000000000000n);
  assert.deepEqual(active.summary, {steps: "Steps 2–2", attempts: "0.2", tokens: "200"});
};

tests["job windows require current rank attempts, a closed scope and all supporting steps"] = async () => {
  const {forecast} = await import("../../ui/js/logic/work-rates.js");
  const times = Array.from({length:10}, (_, i) => result("work_step", {
    start_ns: String(i * 1e9), end_ns: String((i + 1) * 1e9), counts: {non_padding: i < 5 ? "40" : "60"},
  }, String(i)));
  const sample = halves => response("work_rates", [...times, result("work_rates", {...summary.value,
    count: 10, first_step: "0", last_step: "9", elapsed_ns: "10000000000", rates: [{
      unit: "non_padding", total: "500", elapsed_per_second: 50, active_per_second_if_confirmed: null,
      forecast_reason: null, half_rates: halves,
    }]}, "9")]);
  const model = hostModel("trial", await host(sample([40, 60])), scope(), false);
  const estimate = forecast(model.rates, "Valid tokens", "500");
  assert.equal(estimate.seconds, 10);
  assert.deepEqual(estimate.halves, [40, 60]);
  for (const bad of [null, [50], [40, -1], ["40", 60]])
    await assert.rejects(host(sample(bad)), {status: 409});
  const window = await host();
  assert.equal(hostModel("trial", window, scope(), true).rates.steps.length, 1);
  for (const stale of [scope(8),scope(7,2),{...scope(), more:true},{...scope(), ready:new Set()}, {...scope(), mismatched:true}]) {
    assert.equal(hostModel("trial", window, stale, true).summary, null);
  }
  for (const items of [[summary], [step], [step,step,summary], [{...step, attempt:"8"},summary], [step,{...summary,status:"unavailable"}]]) {
    const input = await host(response("work_rates", items));
    assert.equal(hostModel("trial", input, scope(), true).rates.units.length, 0);
  }
};

tests["pinned updates request the shared outcomes and never reconstruct a refused coefficient"] = async () => {
  const {loadInvestigation} = await import("../../ui/js/investigation-data.js");
  const call = { ordinal: 1, outcome: "completed", gradients: "present", scope: "rank", algorithm: "norm",
    source: "torch", dtype: "float32", source_version: "2.6.0", norm_type: 2, norm: 2, limit: 1 };
  const clip = { reader: "record", attachment: "training", family: "clipping", name: "calls", kind: "calls",
    rank: 0, attempt: "7", version: 1, status: "available", id: "1".repeat(64) };
  const skip = { ...clip, id: "2".repeat(64), family: "training", name: "step_skipped", kind: "scalar" };
  const point = { run: "trial", generation, rank: 0, sample: { step: "2", attempt: "7" } };
  const read = bad => loadInvestigation(point, new AbortController().signal, async path => {
    const query = params(path);
    if (query.has("calculation")) return response("optimizer", [outcome("2","unknown")], {rank:0});
    if (!query.has("mode")) return {...catalog, items: [clip, skip]};
    assert.equal(query.get("derived"), "true");
    const descriptor = query.get("id") === clip.id ? clip : skip;
    const item = descriptor === clip ? { ordinal: "1", omitted: 0, value: call,
      derived: { ...call, ordinal: bad === "ordinal" ? 2 : 1, factor: null, threshold: "above", changed: null, reason: "inputs" } } :
      { ordinal: null, value: false, update: {}, derived: { application: "unknown" } };
    if (bad === "missing") delete item.derived;
    return { descriptor, generation, id: descriptor.id, rank: 0, mode: query.get("mode"), resolution: "exact", history: "resolved",
      status: "available", complete: true, next_page_token: null,
      items: [{ step: "2", seq: null, attempt: "7", status: "available", ...item }] };
  });
  const evidence = await read();
  assert.equal(evidence.application, "unknown");
  assert.equal(evidence.calls.length, 1);
  assert.equal(evidence.calls[0].reason, "inputs");
  assert.equal(evidence.calls[0].factor, null);
  assert.equal(evidence.calls[0].norm, 2);
  for (const fault of ["ordinal", "missing"]) await assert.rejects(read(fault), { status: 409 });
};

tests["shared devices retain attachment identity, exact zero and interval refusals across observer scopes"] = async () => {
  const {deviceReader} = await import("../../ui/js/device-data.js");
  const {deviceGroups,deviceHistory} = await import("../../ui/js/logic/device-view.js");
  const base = { rank: 0, attempt: "7", step: "2", group: "activity", source: "nvml", scope: "shared", observed: 50,
    age: 4, stale: true, values: {gpu_busy_pct:0}, reasons: {memory_activity_pct:"denied"}, status:"partial",
    flags:null, xid:null, backend:null, start:null, device: "1" };
  const source = list => deviceReader("trial", async path => {
    const query = params(path);
    return query.has("calculation") ? response("device", list) : catalog;
  });
  const reader = source([result("device",base)]);
  const data = await reader.load(null,[0]);
  assert.equal(data.complete, true);
  assert.equal((await reader.load(null,[0,1])).complete, false);
  const groups = deviceGroups(data.readings);
  assert.equal(groups.size, 1);
  const metrics = ["gpu_busy_pct","memory_activity_pct"].map(key => ({ key, label: key, group: "activity", unit: "%" }));
  const view = deviceHistory("trial",generation,[...groups.values()][0],metrics);
  assert.deepEqual(view.points[0].sample,{attempt:"7",step:"2"});
  assert.deepEqual(view.table.rows[0].cells,["50","4","Stale · partial","0","denied"]);
  assert.equal(view.traces[0].items[0].value,0);
  for (const wrong of [{scope:"process"},{rank:1},{step:"3"}])
    await assert.rejects(source([result("device",{...base,...wrong})]).load(null,[0]), {status:409});
};

tests["shared group totals use observed support and preserve partial field counts without inventing missing values"] = async () => {
  const {trainingReader} = await import("../../ui/js/training-data.js");
  const {trainingEvidence} = await import("../../ui/js/logic/training.js");
  const {workFixture} = await import("./work-fixture.mjs");
  const {pages,descriptors,generation: gen} = workFixture(1);
  const byId = new Map(pages.map(p=>[p.id,p]));
  const total = {group:0, microbatches:1, slots:"60", padding:"10", non_padding:"50", rows:"2",
    examples:null, eligible:null, supervised:"0", min_supervised:"0", max_supervised:"0", supervised_percent:null};
  const measured = async items => {
    const reader = trainingReader("trial", async path => {
      const query = params(path);
      if (query.get("calculation")==="optimizer") return response("optimizer",[], {generation:gen});
      if (query.has("calculation")) return response("batches", items, { generation: gen });
      if (query.has("id")) return byId.get(query.get("id"));
      return { ...catalog, generation:gen, items:descriptors };
    });
    const result = await reader.load(null,null);
    const model = trainingEvidence({...result,run:"trial", history:"resolved"});
    return model.tables.find(t=>t.title==="Counted tokens").rows[0].cells;
  };
  const unique = { dataset:"3",revision:"0",split:"0",window:"1",partition:null,shard:"0",equivalence_id:null,
    examples:"2",unique:"1",universe:"5",unique_share:20,algorithm_id:null,uncertainty:null };
  const group = result("batch_total",total,"0");
  await measured([group,result("unique_examples",unique)]);
  for (const invalid of [{unique_share:101},{equivalence_id:"1"},{uncertainty:.1}])
    await assert.rejects(measured([group,result("unique_examples",{...unique,...invalid})]),{status:409});
  assert.deepEqual((await measured([group])).slice(2),["1","60","10","50","Unknown","0","0","0","—"]);
  for (const absent of [[],[{...group,attempt:"8"}],[group,group],[{...group,status:"unavailable"}]]) {
    assert.equal((await measured(absent))[5],"Unknown");
  }
};

tests["one observed rank without a job size retains local rates while an unverified peer blocks job totals"] = async () => {
  const local = { ...summary, value: { ...summary.value, scope:"rank", world_size:null } };
  const input = await host(response("work_rates",[step,local]));
  const value = hostModel("trial",input,scope(7,null),false);
  assert.equal(value.summary.tokens,"200");
  assert.match(value.rates.facts[0],/Rank 0 only/);
  const ranks = [{rank:0,attempt:7,last_step:2},{rank:1,attempt:9,last_step:2}];
  const status = {ranks,status:{ranks,world_size:2}};
  const current = hostScope(status,false,status);
  const peers = {...local.value, world_size:2, attempts:[{rank:0,attempt:"7"},{rank:1,attempt:"9"}],
    spread:[{step:"2",source:"span",ranks:[0,1],min_ms:2500,max_ms:5000,percent:50}]};
  const model = async fields => hostModel("trial",await host(response("work_rates",
    [step,{...summary,value:{...peers,...fields}}])),current,false);
  assert.equal((await model({})).summary,null);
  assert.equal((await model({scope:"job",attempts:[peers.attempts[0],{rank:1,attempt:"8"}]})).summary,null);
  const job = await model({scope:"job"});
  assert.equal(job.summary.tokens,"200");
  assert.deepEqual(job.rates.tables[1].rows[0].cells,["2","Step span","0, 1","2 / 2","2500","5000","50"]);
};

tests["untimed work keeps recorded quantities and native timing separate from elapsed rates"] = async () => {
  const untimed = {...summary,status:"partial",reason:"missing_interval",value:{...summary.value, count:0, rates:[],
    first_step:null,last_step:null,process:null,elapsed_ns:null,between_ns:null,timed_ns:null,
    untimed_counts:{non_padding:"1000",padding:"0"},timing:{source:"step_time",count:2,p50_ms:20,p95_ms:40}}};
  const input = await host(response("work_rates",[untimed],{complete:false}));
  const data = hostModel("trial",input,scope(),true);
  assert.equal(data.summary,null);
  assert.equal(data.rates.units.length,0);
  assert.match(data.rates.facts.join(" "),/1000 valid tokens · 0 padding tokens/);
  assert.match(data.rates.facts.join(" "),/native step time · p50 20 ms · p95 40 ms/);
};

tests["a structural refusal survives conditional phase confirmation, and a supported partial field stays visible"] = async () => {
  const gap = {...result("gap", null), status:"unavailable", reason:"byte_limit"};
  const input = await host();
  const phases = response("phases", [gap, {...span,status:"unavailable",value:{...span.value, reason:"unreadable"}}], {complete:false});
  const data = hostModel("trial", {...input,calculations:{...input.calculations,phases}},scope(),true);
  assert.equal(data.partial,true);
  assert.deepEqual(data.highlights,[]);
  assert.ok(data.gaps.some(reason=>reason.includes("byte limit")));
  assert.deepEqual(data.tables.find(t=>t.title==="Host phases").rows[0].cells.slice(8,12),["—","—","—","unreadable"]);
  const {trainingEvidence} = await import("../../ui/js/logic/training.js");
  const {workFixture} = await import("./work-fixture.mjs");
  const {calculatedBatches} = await import("../../ui/js/logic/calculations.js");
  const w=workFixture(1);
  w.pages[0].items[0].value.microbatches=2;
  const row = w.pages[1].items[0];
  row.value[0].examples=2;
  w.pages[1].items.push({...row,ordinal:"1",value:[{...row.value[0],mb:1,examples:undefined}]});
  delete w.pages[1].items[1].value[0].examples;
  w.descriptors[1].count=2;
  const partial = {...result("batch_total",{group:"0",microbatches:"2",rows:"4",examples:null,
    observed:{examples:{total:"2",count:1}}},"0"),status:"partial",reason:"incomplete"};
  const batchTotals=calculatedBatches(response("batches",[partial],{complete:false}));
  const model=trainingEvidence({...w,run:"trial",history:"resolved",batchTotals});
  assert.deepEqual(model.tables.find(t=>t.title==="Accumulation groups").rows[0].cells.slice(4,6),["4","2 · 1 of 2 counted"]);
};

tests["a complete host-only read retains highlights without phase samples and incomplete intervals stay unknown"] = async () => {
  const observed = {...sample, value: {...sample.value,cpu_percent:0,elapsed_ns:"1000000000"}};
  delete observed.value.reason;
  const phases = response("phases",[],{status:"no_sample",reason:"missing_input"});
  const input = await host();
  const calculations = {...input.calculations,host:response("host",[observed]),phases};
  const current=hostModel("trial",{...input,calculations},scope(),false);
  assert.equal(current.partial,false);
  assert.deepEqual(current.highlights,[{reading:"Host CPU",unit:"%",step:"2",value:"0"}]);
  const active = {...summary.value.if_pauses_confirmed,status:"unavailable",reason:"incomplete"};
  const work = response("work_rates",[step,{...summary,value:{...summary.value,if_pauses_confirmed:active}}]);
  const stale = hostModel("trial",{...input,calculations:{...calculations,work}},scope(),true);
  assert.deepEqual(stale.rates.tables[0].rows[0].cells,["Valid tokens","1000","—","200"]);
};

tests["device deltas need complete observer history even when the shared page includes measured clocks"] = async () => {
  const {deviceReader} = await import("../../ui/js/device-data.js");
  const row = result("device",{rank:0,attempt:"7",step:"2",scope:"shared",source:"nvml",group:"counters",observed:11,
    start:10,age:0.25,stale:false,values:{memory_clock_mhz:800,energy_j:1.5,sw_power_cap_ms:2},reasons:{},
    flags:null,xid:null,device:"1",backend:null,status:null});
  const reader = deviceReader("trial", async path=>params(path).has("calculation")?response("device",[row]):catalog);
  const known = await reader.load(null,[0]);
  assert.equal(known.readings[0].values.energy_j,1.5);
  const partial = await reader.load(null,null);
  assert.equal(partial.complete,false);
  assert.equal(partial.readings[0].start,null);
  assert.deepEqual(partial.readings[0].values,{memory_clock_mhz:800,energy_j:null,sw_power_cap_ms:null});
};

const outcome = (step, application, extra = {}) => result("optimizer", { application, ...extra }, step);
const flags = ["boundary", "step_skipped", "grad_scale"].map((name,i) => ({
  name, id:String(i + 1).repeat(64), family:"training", attachment:"training", reader:"record", source:"record",
  rank:0, attempt:"7", version:null, kind:i ? "scalar" : "summary", entity:null, complete:true, status:"available", omitted:0,
}));
const reports = flags.map(descriptor => ({
  generation, descriptor, rank:0, id:descriptor.id, history:"resolved", resolution:"exact", mode:"rows",
  complete:true, status:"available", next_page_token:null, missing_ranges:[], missing_omitted:0, omitted:0,
  requested:{from_step:"0", to_step:"35"},
  items:["0","1","2"].map(step => ({step, attempt:"7", ordinal:null, seq:null, status:"available",
    value:descriptor.name==="boundary"?{}:descriptor.name==="step_skipped"?false:32,
    ...(descriptor.name==="step_skipped" && {update:step==="0"?{step_skipped_by:"caller"}:{}})})),
}));

tests["training and skip history use the same observed optimizer decision while preserving recorded flags"] = async () => {
  const {trainingReader}=await import("../../ui/js/training-data.js");
  const {trainingEvidence}=await import("../../ui/js/logic/training.js");
  const {skipHistory}=await import("../../ui/js/logic/skip-history.js");
  const source={...catalog,items:flags};
  const replies=[outcome("0","unknown"),outcome("1","unknown"),outcome("2","applied")];
  const read=async answers=>{
    const loader=trainingReader("trial",async path=>{
      const q=params(path);
      if(q.has("calculation")) {
        assert.equal(q.get("calculation"),"optimizer");
        return response("optimizer",answers);
      }
      return !q.has("id")?source:reports.find(p=>p.id===q.get("id"));
    });
    const loaded=await loader.load(null,null);
    const evidence=trainingEvidence({...loaded,run:"trial",history:"resolved"});
    const data=skipHistory({kind:"loss_scale_trouble",rank:0,attempt:7,step:2,grad_scale:32},source,reports,loaded.outcomes);
    const table=title=>evidence.tables.find(t=>t.title===title)?.rows.map(r=>r.cells);
    return {data,table};
  };
  const window={ambiguous:0,optimizer_rates:[],first_step:"0",last_step:"2",status:"partial",reason:"incomplete",attempted:3,applied:1,skipped:0,partial:0,unknown:2,
    reported_groups:{groups:0,none_skipped:0,all_skipped:0,some_skipped:0,unknown:0}};
  const mapping=result("rate_group",{rate_index:"0",group_support:"assigned",optimizer:"3",group_id:"4"});
  const current=await read([...replies.slice(0,2),outcome("2","applied",{window,scaler:{application:"applied",consecutive_skips:0}}),mapping]);
  assert.deepEqual(current.table("Scaler observations"),[["0/7/2","Applied","0"]]);
  await assert.rejects(read([{...mapping,value:{...mapping.value,group_support:"unassigned"}}]),{status:409});
  await assert.rejects(read([outcome("2","applied",{window,scaler:{application:"applied",consecutive_skips:1}})]),{status:409});
  for (const invalid of [{applied:2},{first_step:"3"},{unknown:-2,applied:5},{status:"available",reason:null}])
    await assert.rejects(read([outcome("2","applied",{window:{...window,...invalid}})]),{status:409});
  const missing=await read([{...result("optimizer_window",{window:{...window,applied:0,unknown:3}}),status:"partial",reason:"missing_input"}]);
  assert.deepEqual(missing.table("Update outcomes")[0].slice(-5),["3","0","0","0","3"]);
  assert.ok(missing.data.rows.every(r=>r[1]==="unknown"));
  assert.ok(current.data);
  assert.deepEqual(current.data.rows.map(r=>r[1]),["unknown","unknown","applied"]);
  assert.equal(current.data.partial,true);
  assert.deepEqual(current.table("Update outcomes")[0].slice(-5),["3","1","0","0","2"]);
  assert.deepEqual(current.table("Update evidence").map(row=>row.slice(3,5)),
    [["Unknown","No"],["Unknown","No"],["Applied","No"]]);
  for(const withheld of [[],[...replies,replies[2]],[{...replies[2],attempt:"5"}],[{...replies[2],rank:1}]]){
    const partial=await read(withheld);
    assert.deepEqual(partial.table("Update outcomes")[0].slice(-5),["3","0","0","0","3"]);
    assert.ok(partial.data.rows.every(r=>r[1]==="unknown"));
  }
};

tests["an exact optimizer decision respects the pinned generation, history and complete scoped membership"] = async () => {
  const {loadInvestigation}=await import("../../ui/js/investigation-data.js");
  async function read(history,patch={}) {
    const point={run:"trial",rank:0,generation,history,sample:{step:"2",attempt:"7"}};
    return loadInvestigation(point,new AbortController().signal,async path=>{
      const q=params(path);
      if(!q.has("calculation"))return catalog;
      assert.equal(q.get("calculation"),"optimizer");
      assert.equal(q.get("rank"),"0");
      assert.equal(q.get("attempt"),history==="historical"?"7":null);
      assert.equal(q.get("from_step"),"2");
      assert.equal(q.get("to_step"),"3");
      return response("optimizer",[outcome("2","partial",{of:3,skipped:1})],
        {history,rank:0,attempt:history==="historical"?"7":null,...patch});
    });
  }
  for(const history of ["resolved","historical"]){
    const decision=await read(history);
    assert.equal(decision.application,"partial");
    assert.equal(decision.of,3);
    assert.equal(decision.skipped,1);
    for(const bad of [{rank:1},{attempt:"6"},{generation:"a".repeat(32)},
      {history:history==="resolved"?"historical":"resolved"},{items:[{...outcome("2","applied"),rank:3}]},
      {items:[outcome("2","partial",{of:1,skipped:2})]}])await assert.rejects(read(history,bad),{status:409});
  }
};

tests["unverified application excludes a group from optimizer fractions while retaining the original report"] = async () => {
  const {trainingEvidence}=await import("../../ui/js/logic/training.js");
  const {calculatedOutcomes}=await import("../../ui/js/logic/calculations.js");
  const descriptor={...flags[0],id:"5".repeat(64),version:1,family:"measurement",source:"training",name:"update",kind:"calls"};
  const update={...reports[0],id:descriptor.id,descriptor,items:[0,1,2].map(n=>({
    step:"2",ordinal:String(n),seq:null,attempt:"7",status:"available",
    value:[{group:n,observed_step:n,expected_optimizers:1},{optimizer:0,skipped:n===1}],
  }))};
  const load=async decisions=>{
    const reader=metricReader("trial",async()=>response("optimizer",decisions));
    const outcomes=calculatedOutcomes(await reader.calculate("optimizer",generation));
    const view=trainingEvidence({run:"trial",generation,history:"resolved",complete:true,pages:[...reports,update],outcomes});
    return title=>view.tables.find(t=>t.title===title)?.rows.map(r=>r.cells);
  };
  const rate={optimizer:"0",skipped:0,known:1,excluded:2,share_percent:0};
  const window={ambiguous:0,optimizer_rates:[rate],first_step:"0",last_step:"2",status:"partial",reason:"incomplete",attempted:3,applied:1,skipped:0,partial:0,unknown:2,
    reported_groups:{groups:3,none_skipped:2,all_skipped:1,some_skipped:0,unknown:0}};
  const known=await load([outcome("0","unknown"),outcome("1","unknown"),outcome("2","applied",{window})]);
  for(const invalid of [{excluded:1},{skipped:2},{share_percent:null}])
    await assert.rejects(load([outcome("2","applied",{window:{...window,optimizer_rates:[{...rate,...invalid}]}})]),{status:409});
  const unrelated=await load([outcome("2","applied",{window:{...window,optimizer_rates:[{...rate,optimizer:"7"}]}})]);
  assert.deepEqual(unrelated("Optimizer skip fractions")[0].slice(1),["0","0","1","2","0%"]);
  const earlier=await load([outcome("1","unknown",{window:{...window,last_step:"1",attempted:2,unknown:1,optimizer_rates:[]}})]);
  assert.deepEqual(earlier("Update outcomes")[0].slice(-5),["3","0","0","0","3"]);
  assert.equal(known("Update outcomes").length,1);
  assert.deepEqual(known("Reported group skips")[0].slice(1),["3","2","1","0","0"]);
  assert.deepEqual(known("Reported optimizers").map(r=>r[3]),["Applied","Skipped","Applied"]);
  assert.deepEqual(known("Update evidence").map(r=>r[3]),["Unknown","Unknown","Applied"]);
  assert.deepEqual(known("Optimizer skip fractions")[0].slice(2),["0","1","2","0%"]);
  const absent=await load([]);
  assert.deepEqual(absent("Optimizer skip fractions")[0].slice(2),["0","0","3","Unknown"]);
};
