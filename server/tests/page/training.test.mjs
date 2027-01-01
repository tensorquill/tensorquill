import {calculatedBatches} from "../../ui/js/logic/calculations.js";
import assert from "node:assert/strict";
import { trainingEvidence, trainingSelection, trainingAudits } from "../../ui/js/logic/training.js";

const scope = { run: "r", generation: "g", history: "resolved" };
const evidence = (pages, fields) => trainingEvidence({ ...scope, complete: true, pages, ...fields });
function page(name, values, options = {}) {
  const calls = ["update", "microbatch", "coverage"].includes(name);
  const descriptor = { name, id: name, family: calls ? "measurement" : "training", version: 1,
    source: calls ? "training" : "record", reader: "record", rank: 0, attempt: "7", attachment: "training",
    kind: calls ? "calls" : name === "boundary" ? "summary" : "scalar", status: "available", complete: true, ...options };
  const items = values.map(([step, value, more], i) => ({
    step: String(step), value, status: "available", attempt: descriptor.attempt, seq: null, ordinal: calls ? String(i) : null, ...more,
  }));
  return { ...scope, mode: "rows", resolution: "exact", complete: true, status: "available", missing_ranges: [],
    rank: descriptor.rank, id: descriptor.id, descriptor, items, next_page_token: null };
}
const cells = (model, title) => model.tables.find((t) => t.title === title)?.rows.map((r) => r.cells);

export const tests = {
  "late scalar repeats leave native boundaries and the pre-scale backward sum intact"() {
    const a = page("train/loss", [[0, 2, { contributions: 2 }], [1, .75, { contributions: 1 }]], { family: "backward" });
    const b = page("train/loss", [[0, 3, { seq: "5" }], [0, 4, { seq: "3" }], [99, "nan", { seq: "6" }]],
      { family: "scalar", id: "logged", attachment: "scalar" });
    const counts = page("boundary", [[0, { microbatches: 2 }], [1, { microbatches: 2 }]]);
    const model = evidence([b, counts, a]);
    assert.deepEqual(model.points.map((p) => p.sample.step), ["0", "1"]);
    assert.deepEqual(model.traces.find((t) => t.metric === "loss").items.map((i) => i.value), [2, .75]);
    assert.deepEqual(model.traces.find((t) => t.metric === "logged").items.map((i) => i.value), [3, null]);
    assert.equal(cells(model, "Logged metrics").length, 3);
    assert.match(JSON.stringify(trainingSelection(model, model.points[1])), /1 of 2.*partial/);
  },
  "reported optimizers stay separate from native skips and positional rates"() {
    const boundary = page("boundary", [0, 1, 2, 3].map((n) => [n, {}]));
    const update = page("update", [[false, false], [true, true], [false, true], [false]].map((bits, n) =>
      [n === 0 ? 1 : n, [{ observed_step: n, group: n, expected_optimizers: 2, expected_contributions: 2, scale_before: true },
        ...bits.map((skipped, i) => ({ optimizer: i, skipped, reporter: 2 })),
        { optimizer: 0, group_id: n < 2 ? 7 : 9, rate_index: n % 2 },
        { optimizer: 1, group_id: 8, rate_index: (n + 1) % 2 }]]));
    const first = page("lr", [[0,.01],[1,.02],[2,.03]], { entity:"0" });
    const second = page("lr", [[0,.02],[1,.01],[2,.02]], { entity:"1", id:"lr1" });
    const scale = page("grad_scale", [[0,1024],[1,512],[2,256],[3,128]]);
    const m = evidence([update, first, second, scale, boundary]);
    assert.deepEqual(cells(m, "Update outcomes").map((r) => r.slice(-5)), [["4","0","0","0","4"],["4","1","1","1","1"]]);
    const rates = m.traces.filter((t) => t.metric === "lr");
    assert.deepEqual(rates.find((t) => t.label.includes("group 7")).items.map((v) => [v.value, v.join]), [[.01,false],[.01,true]]);
    assert.equal(rates.find((t) => t.label.includes("group 9")).items[0].join, false);
    assert.equal(m.traces.find((t) => t.metric === "scale").items[0].value, 1024);
  },
  "an offline audit certifies only a checked and matching supplied revision"() {
    const base = { dataset: "a".repeat(64), revision: "b".repeat(64), expected_revision: "b".repeat(64), checked: 100,
      excluded: 11, hits: 2, observed: "target", validated: true, audited_at_utc: "2026-12-29T00:00:00Z" };
    const doc = { source_kind: "research", payload: ["complete","historical","unavailable"].map((outcome, n) =>
      ({ family: "leakage", outcome, status:"complete", rank:0, step:"2",
        data:{ ...base, expected_revision: n === 1 ? "c".repeat(64) : base.revision, checked: n === 2 ? 0 : 100 } })) };
    const tables = trainingAudits(doc);
    assert.deepEqual(tables[0].rows.map((r) => r.cells[6]), ["2%", "—", "—"]);
    assert.equal(trainingAudits(null).length, 0);
  },
  "one carried draw and three new draws give four consumed microbatches, never the dropped or pending draw"() {
    const group = { group: 12, observed_step: 1, loader: 3, origin_pass: 10, consumed: true };
    const draw = { loader: 3, batch: 7, origin_pass: 9 };
    const delivered = [1, [{ ...group, ...draw, carried: true, mb: 0, rows: 1, examples: 2 }]];
    const rows = [[0, [{ ...draw, consumed: false, pending: true }]], [0, [{ ...draw, batch: 8, consumed: false, dropped: true }]],
      delivered, ...[1,2,3].map((mb) => [1, [{ ...group, batch: mb - 1, mb, rows: 2 }]])];
    const boundaries = page("boundary", [[0,{}],[1,{microbatches:4}]]);
    const m = evidence([boundaries, page("microbatch", [...rows, delivered])]);
    assert.equal(cells(m, "Consumed microbatches").length, 4);
    assert.deepEqual(cells(m, "Accumulation groups")[0].slice(2, 6), ["4","4","7","2 · 1 of 4 counted"]);
    assert.match(JSON.stringify(cells(m, "Draw history")), /Consumed.*Dropped/);
    const dropped = [0, [{ ...draw, consumed: false, dropped: true }]];
    const incomplete = evidence([boundaries, page("microbatch", [...rows, dropped])]);
    assert.equal(cells(incomplete, "Consumed microbatches").length, 3);
    assert.equal(incomplete.complete, false);
  },
  "counted populations retain explicit denominators, shift and sampler window"() {
    const scope = { dataset: 1, split: 0, revision: 7, partition: 0 };
    const rows = [0,1,2].map((n) => [n, [{ ...scope, consumed: true, observed_step: n, group: n, mb: 0, window: n,
      packed: true, boundaries: true, slots: 10, padding: 2, non_padding: 8, sequences: 2, eligible: 6, supervised: 4,
      ...(n !== 2 && { shifted: true }), ignore_index: -100, unknown_source: n === 2 ? 8 : 0 },
      ...(n !== 2 ? [{ source_id: 5, non_padding: n ? 4 : 6 }, { source_id: 6, non_padding: n ? 4 : 2 }] : []),
      { length: 2, sequences: 1 }, { length: 6, sequences: 1 }]]);
    const boundaries = page("boundary", [0,1,2].map(n => [n,{microbatches:1}]));
    const observed = evidence([boundaries, page("microbatch", rows)]);
    assert.deepEqual(cells(observed,"Token populations")[0].slice(-3), ["66.67%","50%","80%"]);
    assert.deepEqual(cells(observed,"Token populations")[2].slice(-3), ["—","—","80%"]);
    assert.deepEqual(cells(observed,"Source drift").map((r) => r.at(-1)), ["0.25","—"]);
    assert.equal(cells(observed,"Sequence lengths")[0].at(-1), "6");
    const first = { rank:0, attempt:"7", step:"0", status:"available" };
    const item = {...first, type:"batch_distribution", value:{group:"0", mb:"0", source_counts:[
      {source_id:"5",non_padding:"6",share_percent:75},{source_id:"6",non_padding:"2",share_percent:25}],
      unknown_source:"0",unknown_percent:0, length_histogram:[{length:"2",sequences:"1"},{length:"6",sequences:"1"}],
      median_length:"2",p95_length:"6",supervised_percent:66.67,supervised_valid_percent:50,packed_percent:80}};
    const drift = {...first, step:"1", type:"source_drift", value:{...scope, baseline_window:"0",window:"1",
      baseline_batches:1,batches:1,reference_mix:item.value.source_counts,source_mix:[
        {source_id:"5",non_padding:"4"},{source_id:"6",non_padding:"4"}],total_variation:.25}};
    const parts = [0,1].map(j=>({...drift, part:j+1,parts:2,value:{...drift.value,
      source_mix:[drift.value.source_mix[j]],reference_mix:[drift.value.reference_mix[j]]}}));
    const batchTotals = calculatedBatches({status:"available", items:[item,...parts]});
    assert.equal(calculatedBatches({status:"available",items:[parts[0]]}).drift.length,0);
    const projected = evidence([boundaries,page("microbatch",rows)],{batchTotals});
    for (const name of ["Token populations","Sequence lengths","Source mix","Source drift"])
      assert.deepEqual(cells(projected,name)[0],cells(observed,name)[0]);
    assert.deepEqual(cells(projected,"Token populations")[1].slice(-3),["—","—","—"]);
    assert.equal(cells(projected,"Sequence lengths").length,1);
    assert.equal(cells(projected,"Source drift").length,1);
    const malformed = structuredClone(rows);
    malformed[0][1][0].supervised = 7;
    malformed[1][1][1].non_padding = 3;
    const m = evidence([boundaries, page("microbatch", malformed)]);
    assert.equal(m.complete, false);
    assert.equal(cells(m,"Token populations").length, 1);
  },
  "a supplied population spans shards only under its own equivalence rule"() {
    const common = { authorized: true, stable: true, dataset: 4, split: 3, revision: 1, window: 8 };
    const group = { ...common, equivalence_id: 9, unique: 2, examples: 4, universe: 5 };
    const rows = [{ ...common, shard: 0, unique: 2, examples: 3 }, { ...common, shard: 1, unique: 1, examples: 1 },
      group, { ...group, revision: 2, algorithm_id: 7, uncertainty: .125 },{ ...group, authorized: false }];
    const model = evidence([page("coverage", rows.map((f) => [0,[f]]))]);
    assert.deepEqual(cells(model, "Unique examples").map((r) => r.at(-1)), ["—","—","40%","40%"]);
    const item = {rank:0,attempt:"7",step:"0",type:"unique_examples",status:"available",value:{...group,unique_share:40}};
    const batchTotals = calculatedBatches({status:"available",items:[item,{...item,attempt:"8"}]});
    const projected = evidence([page("coverage",rows.map(f=>[0,[f]]))],{batchTotals});
    assert.deepEqual(cells(projected,"Unique examples"),[cells(model,"Unique examples")[2]]);
    assert.equal(projected.complete,false);
    assert.equal(model.complete, false);
  },
  "legacy reply fractions need an observed shift and eligible endings, packed comparisons keep the original batch"() {
    const data = { batches: 1, train_batches: 1, batches_counted: 1, input_tokens: 10, pad_tokens: 2, non_pad_tokens: 8,
      label_convention: "causal_lm_shifted", loss_tokens: 4, coverage_complete:true,
      packed: [{ mb:0, train_mb:0, source:"lengths", alignment:"model", padding_side:"right", position_policy:"reset",
        first_token:{checked:2,violations:1,reasons:[]}, padding:{checked:2,violations:0,reasons:[]}, position:{checked:8,violations:0,reasons:[]} }] };
    const valid = { shift:"model", masked:1, eligible:4, supervised:3, counted:1, policy:"require", masked_mbs:[0], unread:0,
      replies:4,excluded:0,empty_batch:0,truncated:0,missing:0,pad_only:0,unknown:0,rows_without_reply:0 };
    const entries = [valid, {...valid,shift:null}, {...valid,eligible:0,supervised:0,masked:0}];
    const model = evidence([page("boundary", entries.map((reply_endings,n) => [n,{microbatches:1,data:{...data,reply_endings}}]))],
      {incidents:[{kind:"packed_first_token_supervised", rank:0, step:0, attempt:7,train_mb:0}]});
    assert.deepEqual(cells(model,"Reply endings").map((r) => r[3]), ["25%","—","—"]);
    assert.equal(cells(model,"Recorded batches")[0].includes("50%"),true);
    const packed = model.tables.find((t) => t.title === "Packed targets").rows;
    assert.equal(packed.filter((r) => r.incident).length,1);
  },
  "weight comparisons use recorded precision, tolerance and rank coverage only"() {
    const base = { objective:"token_mean", precision:"float32", rank_reduction:"local" };
    const summary = { ...base, rank:0, attempt:7, step:1, contributions:2, observed:2, expected:1.85, tolerance:.0000026464,
      loss_sum:1850, target_count:1000 };
    const reports = [{ rank:0, attempt:7, last_step:1, steps:1, training_parts:2,
      loss_weighting:{ compared:1, missing:0, last:summary } }];
    const boundary = page("boundary", [[1,{ microbatches:2, loss_weighting:{ ...base, terms:[{loss_sum:50,target_count:100},{loss_sum:1800,target_count:900}] } }]]);
    const scoped = evidence([boundary], {reports});
    assert.deepEqual(cells(scoped,"Recorded comparisons")[0].slice(-3),["2","1.85","0.0000026464"]);
    const missing = evidence([boundary],{reports:[{ ...reports[0], history_changed:true }]});
    assert.equal(cells(missing,"Recorded comparisons"),undefined);
    assert.equal(cells(missing,"Independent terms").length,2);
  },
  "native scaler confirmation, omissions and supersession stay distinct across ranks"() {
    const boundaries = page("boundary", [[0,{}],[1,{}],[2,{}],[3,{}],[4,{}],[5,{}]]);
    const status = page("step_skipped",[[0,true,{update:{step_skipped_by:"scaler"}}],
      [1,true,{update:{step_skipped_by:"caller"}}],[2,true,{update:{step_skipped_by:"scaler"}}],
      [3,true,{update:{step_skipped_by:"scaler",step_skipped_part:{skipped:1,of:2}}}],
      [4,false,{update:{step_skipped_not_read:true}}]]);
    const obsolete = page("boundary",[[0,{}]],{rank:1,attempt:"11"});
    obsolete.generation = "previous";
    const u = page("update",[[0,[{observed_step:0,group:0}],{omitted:2}],[0,[{observed_step:1,group:1}],{omitted:2}]]);
    const m = evidence([boundaries,status,obsolete,u],{descriptors:[{...status.descriptor,status:"unavailable",reason:"denied",count:7}]});
    assert.deepEqual(cells(m,"Update outcomes")[0].slice(-5),["6","0","3","1","2"]);
    assert.deepEqual(cells(m,"Scaler observations").map(r=>r.at(-1)),["1","2","0"]);
    assert.match(m.summary.join(" "),/2 omissions/);
    assert.match(JSON.stringify(cells(m,"Unavailable measurements")),/denied/);
    assert.deepEqual(trainingSelection(m,{...m.points[0],stale:true}),[]);
    assert.deepEqual(trainingSelection(m,{...m.points[0],generation:"other"}),[]);
  },
  "replicas of one data partition count once, incomplete supervision never borrows peer counts"() {
    const pages = [];
    for (const [rank,part,supervised] of [[0,1,3],[1,2,null],[2,1,3]]) {
      const scope = {rank,attempt:String(10-rank),launch_ordinal:0};
      const f = { consumed:true, loader:1,batch:part,origin_pass:2, dataset:1, split:0, revision:1, partition:part, window:5, observed_step:0,
        group:1, mb:0, slots:8, padding:2, non_padding:6, shifted:true, boundaries:true, ignore_index:-100, eligible:4 };
      if (supervised != null) f.supervised = supervised;
      pages.push(page("boundary",[[0,{microbatches:1,batch_units:{groups:[{n:1}],launch_ref:"b".repeat(64)}}]],scope),page("microbatch",[[0,[f]]],scope));
    }
    const model = evidence(pages,{status:{world_size:3}});
    assert.deepEqual(cells(model,"Distinct data partitions")[0].slice(-5),["2","12","8","3 · 1 of 2 counted","—"]);
    pages.at(-1).items[0].value[0].supervised = 2;
    const conflict = evidence(pages,{status:{world_size:3}});
    assert.equal(conflict.complete,false);
    assert.equal(cells(conflict,"Distinct data partitions")[0].at(-1),"—");
  },
  "partial losses never draw a complete trajectory, even when a second rank is current"() {
    const loss = page("train/loss",[[0,2,{contributions:2}],[1,.75,{contributions:1}],[2,2,{contributions:2}]],{ family:"backward" });
    const counts = page("boundary",[0,1,2].map((n) => [n,{microbatches:2}]));
    const model = evidence([counts,loss]);
    const trace = model.traces.find(t=>t.metric==="loss");
    assert.deepEqual(trace.items.map(i=>i.join),[false,false,false]);
    assert.match(trace.items[1].text,/partial/);
    assert.equal(model.complete,false);
    const rows = page("eval/score", [[1,.1,{seq:"2"}],[1,.5,{seq:"3"}]], {family:"scalar",attachment:"scalar"});
    const logged = evidence([rows]);
    assert.deepEqual(logged.traces[0].items.map(i=>i.target.sample.seq),["3"]);
    const exact = trainingSelection(logged,{...logged.traces[0].items[0].target, sample:{step:"1",attempt:"7",seq:"2",occurrence:true}});
    assert.deepEqual(exact[0].rows.map(r=>r.cells[4]),["0.1"]);
  },
  "opaque namespaces, exact integer identities and omitted counts survive late sparse batches"() {
    const f = { consumed:true, observed_step:2, group:1, mb:0, dataset:1, split:1, revision:1, partition:1, window:3,
      slots:"9007199254740993", non_padding:10, padding:"9007199254740983", supervised:0, eligible:0, boundaries:true,
      shifted:true, unknown_source:0 };
    const boundaries = page("boundary",[[2,{microbatches:1}],[3,{microbatches:1}],[4,{microbatches:1}]]);
    const calls = page("microbatch",[[4,[f,{source_id:1,non_padding:8},{source_id:2,non_padding:2}]],
      [4,[{...f,observed_step:3,window:4},{source_id:1,non_padding:6},{source_id:2,non_padding:4}]],
      [4,[{...f,observed_step:4,window:5},{source_id:1,non_padding:6},{source_id:2,non_padding:4}],{training_invalid:true}]]);
    const model = evidence([calls,boundaries]);
    assert.equal(model.complete,false);
    assert.equal(cells(model,"Token populations").length,2);
    assert.equal(cells(model,"Token populations")[0][1],"9007199254740993");
    assert.equal(cells(model,"Token populations")[0].at(-3),"—");
    const supported = evidence([{...calls,items:calls.items.slice(0,2)},boundaries]);
    assert.equal(cells(supported,"Source drift")[0].at(-1),"0.2");
  },
  "a compatible job comparison uses member attempts, a missing peer cannot establish it"() {
    const fields = { step:0,name:"loss",precision:"float64",rank_reduction:"ddp_mean",objective:"token_mean",
      ranks:[0,1],attempts:{"0":7,"1":2},world_size:2,observed:1.875,expected:1.875,tolerance:2e-12,contributions:2,
      loss_sum:15,target_count:8 };
    const reports = [7,2].map((attempt,rank)=>({rank,attempt,steps:1,last_step:0,training_parts:1,incidents:[]}));
    const status = {world_size:2,replica:{made_with:{loss_weighting:1,judge_revision:9},covers:{"0":[7,0],"1":[2,0]},
      training_parts:{"0":1,"1":1},loss_weighting:{check:{value:"checked",records:1},compared:1,missing:0,
        last:fields,incidents:[],not_checked:[]}}};
    const pages = reports.map(({attempt,rank})=>page("boundary",[[0,{}]],{attempt:String(attempt),rank}));
    const valid = evidence(pages,{reports,status});
    assert.equal(cells(valid,"Recorded comparisons")[0].at(-2),"1.875");
    assert.equal(trainingSelection(valid,valid.points[1]).find(t=>t.title==="Recorded comparisons").rows.length,1);
    const missing = evidence(pages,{reports:reports.slice(0,1),status});
    assert.equal(cells(missing,"Recorded comparisons"),undefined);
    assert.equal(missing.complete,false);
    reports[1].training_parts++;
    assert.equal(cells(evidence(pages,{reports,status}),"Recorded comparisons"),undefined);
  },
  "two groups retain separate reports but compete for a carried draw, never creating another attempt"() {
    const draw = {observed_step:0,consumed:true,loader:1,origin_pass:9,epoch:10,carried:true,examples:5};
    const groups = [3,4];
    const steps = page("boundary",[[0,{microbatches:4}]]);
    const updates = page("update",groups.map(group=>[0,[{observed_step:0,group,expected_contributions:1}]]));
    const batches = page("microbatch",groups.flatMap(group=>[[0,[{...draw,group,mb:0,batch:1}]],[0,[{...draw,group,mb:1,batch:group}]]]));
    const model = evidence([steps,updates,batches]);
    assert.equal(model.points.length,1);
    assert.deepEqual(cells(model,"Reported groups").map(r=>r[1]),["3","4"]);
    assert.deepEqual(cells(model,"Consumed microbatches").map(r=>r[2]),["1","1"]);
    assert.equal(model.complete,false);
    const point = model.tables.find(t=>t.title==="Consumed microbatches").rows[1].target;
    const selected = trainingSelection(model,point);
    assert.equal(selected.find(t=>t.title==="Consumed microbatches").rows.length,1);
  },
  "missing mask policy and unmatched partition membership leave only supported counts"() {
    const options = {dataset:0,split:1,revision:1,window:2,partition:1,observed_step:0,consumed:true,
      group:0,mb:0,slots:10,padding:2,non_padding:8,eligible:7,supervised:4,shifted:true};
    const one = page("boundary",[[0,{microbatches:1}]]);
    const peer = page("boundary",[[0,{microbatches:1}]],{rank:1});
    const model = evidence([one,peer,page("microbatch",[[0,[options]]]),
      page("microbatch",[[0,[{...options,group:2}]]],{rank:1})]);
    assert.deepEqual(cells(model,"Token populations")[0].slice(-3),["—","—","—"]);
    assert.equal(model.complete,false);
    assert.equal(cells(model,"Distinct data partitions")[0].at(-4),"Unknown");
  },
  "a restore changes rate identity and an absent optimizer remains unassigned without a skip estimate"() {
    const all = [];
    for (const [attempt,n] of [["8",4],["2",5]]) {
      const address = { attempt };
      all.push(page("boundary",[[n,{}]],address),
        page("lr",[[n,0]],{...address,entity:"0"}),
        page("update",[[n,[{observed_step:n,group:n,expected_optimizers:1},{rate_index:0,optimizer:3,group_id:7}]]],address));
    }
    const model = evidence(all);
    assert.equal(model.traces.length,2);
    assert.ok(model.traces.every(t=>t.items[0].join===false && t.items[0].value===0));
    assert.deepEqual(cells(model,"Optimizer skip fractions").map(r=>r.slice(-3)),[["0","1","Unknown"],["0","1","Unknown"]]);
  },
  "a delayed attachment outside its observed interval keeps the reported facts without creating a new update"() {
    const boundary = page("boundary",[[99,{}]]);
    const update = page("update",[[99,[{observed_step:1,group:4,expected_optimizers:1},{optimizer:3,skipped:true}]]]);
    const batch = page("microbatch",[[99,[{observed_step:1,group:4,mb:2,consumed:true,rows:1,slots:8,non_padding:6}]]]);
    const model = evidence([boundary,update,batch],{complete:false});
    assert.deepEqual(model.points.map(p=>p.sample.step),["99"]);
    assert.equal(cells(model,"Consumed microbatches"),undefined);
    assert.deepEqual(cells(model,"Unlinked observations").map(r=>r.slice(0,4)),
      [["0/7/99","1","4","Optimizer report"],["0/7/99","1","4","Batch 2"]]);
  },
  async "explicit slots minus padding can give valid counts, partial native totals stay counted-only"() {
    const native = { batches: 2, train_batches: 2, batches_counted:1, coverage_complete:false, uncounted_batches:1,
      label_convention:"shift_labels",input_tokens:12,pad_tokens:2,non_pad_tokens:10,loss_tokens:4,counted_loss_frac:.5 };
    const facts = { observed_step:0, consumed:true, group:0, mb:0, slots:10, padding:2, eligible:7, supervised:4,
      packed:false,ignore_index:-100,shifted:true };
    const model = evidence([page("boundary",[[0,{microbatches:1,data:native}]]),page("microbatch",[[0,[facts]]])]);
    const { tokenGroups, trainingTables } = await import("../../ui/js/logic/training-plots.js");
    const plots = [...tokenGroups(model).values()][0];
    assert.deepEqual(plots.map(plot => plot.items[0].value), [80, 4]);
    assert.deepEqual(plots[0].items[0].target, model.points[0]);
    const combined = evidence([page("boundary", [[0,{microbatches:2}],[2,{microbatches:1}]]),
      page("microbatch", [[0,[facts]],[0,[{...facts,mb:1,slots:30}]],[2,[{...facts,observed_step:2}]]])]);
    const pair = [...tokenGroups(combined).values()][0];
    assert.deepEqual(pair[0].items.map(x=>[x.value,x.join]), [[90,false],[80,false]]);
    assert.equal(pair[1].items[0].value, 8);
    const limited = evidence([page("boundary", [[0,{microbatches:2}],[1,{microbatches:1}]]),
      page("microbatch", [[0,[facts]],[1,[{...facts,observed_step:1}]]])]);
    const partial = [...tokenGroups(limited).values()][0];
    assert.equal(partial[0].items[1].join, false);
    assert.equal(partial[0].totals.at(-1)[1], "Unknown");
    const huge = evidence([page("boundary",[[0,{microbatches:1}]]),page("microbatch",[[0,[{...facts,
      slots:"9007199254740994", padding:0, supervised:"9007199254740994", eligible:"9007199254740994"}]]])]);
    assert.equal(tokenGroups(huge).size, 0);
    const table = trainingTables(model.tables, "data")[0];
    assert.deepEqual(table.rows[0].nonPaddingShare, { fraction: .8, label: "80%" });
    const share = (f) => evidence([page("boundary",[[0,{microbatches:1}]]),
      page("microbatch",[[0,[{observed_step:0, consumed:true, group:0, mb:0, ...f}]]])])
      .tables.find(t => t.title === table.title).rows[0].nonPaddingShare?.fraction;
    assert.equal(share({slots:10,padding:10}), 0);
    assert.equal(share({slots:10,padding:0}), 1);
    assert.equal(share({slots:0,padding:0}), undefined);
    assert.equal(share({slots:10,non_padding:8}), undefined);
    assert.equal(cells(model,"Token populations")[0][3],"8");
    assert.equal(cells(model,"Token populations")[0].at(-2),"50%");
    assert.equal(cells(model,"Recorded batches")[0][8],"—");
    assert.ok(cells(model,"Recorded batches")[0].includes("50% · counted only"));
    assert.equal(model.complete,false);
  },
  async "bounded rows preserve exact maximum step and distinguish later same-step writes"() {
    const api = await import("../../ui/js/logic/training-window.js");
    const d = page("boundary", []).descriptor;
    assert.deepEqual(api.trainingReadPlan([d], "g", "9223372036854775807"),
      [{ id:"boundary", rank:0, generation:"g", mode:"rows", limit:256, from_step:"9223372036854775807" }]);
    assert.equal(api.trainingReadPlan([d], "g", "2")[0].to_step,"3");
    const data = { ranks:[{rank:0,attempt:3,last_step:5,report:{training_parts:[1]}}], reports:[{rank:0}] };
    const basis = api.trainingBasis(data);
    data.ranks[0].report.training_parts.push(2);
    assert.notEqual(api.trainingBasis(data),basis);
    assert.deepEqual(api.trainingReports({...data,reading:{earlier:[{rank:0}]}}).reports,[]);
  },
  "all contested claimants are withheld before deduplication in every attachment order"() {
    const link = {loader:2, batch:8, origin_pass:9};
    const first = {...link,consumed:true,carried:true,observed_step:3,group:7,mb:0};
    const disputed = [first,{...first,group:8},{...first,group:8,batch:9}];
    const steps = page("boundary",[[3,{microbatches:1}]]);
    const read = (entries) => evidence([steps,page("microbatch",entries.map((f)=>[3,[f]]))]);
    for (const i of [0,1,2]) {
      const rest = disputed.filter((_,j)=>i!==j);
      for (const order of [rest,[...rest].reverse()]) {
        assert.equal(cells(read([disputed[i],...order]),"Consumed microbatches"),undefined);
      }
    }
    const pending = {...link,consumed:false,pending:true};
    assert.equal(cells(read([pending,{...pending,dropped:false}]),"Draw history").length,1);
    assert.equal(cells(read([pending,{...pending,shard:2},first]),"Draw history"),undefined);
    assert.equal(cells(read([pending,{...pending,shard:2},first]),"Consumed microbatches").length,1);
    assert.equal(cells(read([{...first,boundaries:true,sequences:0,slots:3,eligible:1}]),"Consumed microbatches"),undefined);
  },
  "group counts and rate assignments stay local while the native support belongs to a single update"() {
    const boundaries = page("boundary",[[0,{microbatches:2,microbatches_noted:1}],[1,{microbatches:0,microbatches_noted:0}]]);
    const updates = page("update",[4,8].map((group,i)=>[0,[{observed_step:0,group,scale_before:true,expected_optimizers:1},
      {optimizer:i,skipped:!!i},{optimizer:i,group_id:7,rate_index:i}]]));
    const rows = page("microbatch",[4,8].map((group,mb)=>[0,[{observed_step:0,group,mb,consumed:true}]]));
    const model = evidence([updates,rows,boundaries,...["0","1"].map(entity=>page("lr",[[0,.1]],{entity,id:"lr"+entity}))]);
    assert.deepEqual(cells(model,"Recorded update counts").map(r=>r.slice(1,3)),[["2","1"],["0","0"]]);
    assert.deepEqual(cells(model,"Accumulation groups").map(r=>r.at(-1)),["Counted","Counted"]);
    assert.equal(cells(model,"Reported optimizers").length,2);
    assert.equal(model.traces.filter(t=>t.label.includes("group 7")).length,2);
    assert.equal(cells(model,"Update outcomes")[0][2],"2");
  },
  async "late scalar defaults use stored attempt order and exact readouts bind through superseding generations"() {
    const {trainingRebind,trainingTraceReading} = await import("../../ui/js/logic/training.js");
    const d = {family:"scalar",name:"loss",attachment:"scalar",attempt_order:0};
    const early = page("loss",[[1,7,{seq:"7"}],[1,4,{seq:"4"}]],{...d,id:"early"});
    const late = page("loss",[[1,1,{seq:"1"}]],{...d,id:"late",attempt:"2",attempt_order:1});
    const model = evidence([late,early]);
    assert.deepEqual(model.traces.flatMap(t=>t.items.map(i=>i.value)),[1]);
    const m = evidence([early]);
    const pin = {run:"r",rank:0,sample:{attempt:"7",step:"1",seq:"4",occurrence:true},id:"early"};
    assert.equal(trainingTraceReading(pin,m.traces[0]).value,4);
    assert.equal(trainingRebind(m,{...pin,generation:"old"}).sample.seq,"4");
    assert.equal(trainingRebind(m,{...pin,sample:{...pin.sample,attempt:"2"}}),null);
    const bad = page("extra_json",[[1,null,{seq:"8",status:"unreadable"}]],{...d,family:"column",name:"extra_json",status:"unreadable"});
    const refused = evidence([early,bad]);
    assert.equal(refused.traces.flatMap(t=>t.items).length,0);
    assert.equal(trainingSelection(refused,pin)[0].rows[0].cells[4],"4");
    bad.items[0].seq = "5";
    assert.equal(evidence([early,bad]).traces[0].items[0].value,7);
    const probe = page("p",[[1,.5]],{family:"measurement",source:"probe"});
    assert.equal(evidence([probe]).traces.length,0);
  },
  "a fully drained continuation is complete and unsupported loss cannot join"() {
    const first = page("boundary",Array.from({length:256},(_,i)=>[i,{}]),{count:257});
    first.complete = false;
    first.next_page_token = "n";
    const last = page("boundary",[[256,{}]],{count:257});
    assert.ok(evidence([first,last]).complete);
    assert.ok(!evidence([first]).complete);
    const loss = page("loss",[[1,1],[2,2]],{family:"backward"});
    const unknown = evidence([first,last,loss]);
    assert.equal(unknown.traces[0].items[1].join,false);
    assert.match(unknown.traces[0].items[1].text,/unknown/);
  },
  "mixed-phase and missing packed notes disclose gaps while preserving unaffected checked siblings"() {
    const check = {checked:1,violations:0,reasons:[]};
    const note = (mb) => ({mb,train_mb:mb,source:"lengths",position_policy:"reset",padding_side:"none",
      alignment:"model",position:check,first_token:check,padding:check});
    const data = {batches:5,train_batches:4,batches_counted:5,label_convention:"unshifted",loss_tokens:2,
      non_pad_tokens:4,input_tokens:4,pad_tokens:0,coverage_complete:true,
      packed:[note(0),note(2),note(1),{...note(3),position:{...check,reasons:["invalid"]}}]};
    const model = evidence([page("boundary",[[1,{microbatches:4,data}]])]);
    assert.equal(cells(model,"Recorded batches")[0][8],"—");
    assert.deepEqual(cells(model,"Packed targets").map(r=>r[2]),["0","0","0","3","3"]);
    assert.equal(model.complete,false);
    const partial = evidence([page("boundary",[[1,{microbatches:4,data:{...data,packed:[note(0)]}}]])]);
    assert.equal(partial.complete,false);
    assert.equal(cells(partial,"Packed targets").length,3);
    assert.match(partial.summary.join(" "),/packed notes.*3/);
    const empty = evidence([page("boundary",[[1,{microbatches:4,data:{...data,packed:[]}}]])]);
    assert.equal(empty.complete,false);
  },
  "native note links use all named reply and empty mask batches without equating group and note indices"() {
    const reply_endings = {shift:"model",masked:2,eligible:4,supervised:2,counted:2,policy:"require",masked_mbs:[0,1],
      first_masked_mb:0,replies:4,excluded:0,empty_batch:0,truncated:0,missing:0,pad_only:0,unknown:0,rows_without_reply:0,unread:1};
    const data = {batches:4,train_batches:2,reply_endings,microbatches:[{mb:0},{mb:1},{mb:2}]};
    const incidents = [{kind:"loss_mask_empty",rank:0,attempt:7,step:0,microbatches:[{mb:2}]}];
    const row = {group:1,mb:0,observed_step:0,consumed:true};
    const model = evidence([page("boundary",[[0,{data,microbatches:2}]]),
      page("microbatch",[[0,[row]],[0,[{...row,mb:1,data_mb:2}]]])],{incidents});
    const notes = model.tables.find(t=>t.title==="Recorded microbatches").rows;
    assert.deepEqual(notes.map(r=>r.target.entity),["data/0","data/1","data/2"]);
    assert.equal(notes[2].incident.kind,"loss_mask_empty");
    const select = i=>trainingSelection(model,notes[i].target).map(t=>t.title);
    assert.ok(select(0).includes("Reply endings") && select(1).includes("Reply endings"));
    assert.ok(!select(2).includes("Reply endings"));
    assert.ok(!select(0).includes("Consumed microbatches") && select(2).includes("Consumed microbatches"));
    assert.equal(model.complete,false);
    assert.equal(cells(model,"Reply endings")[0].at(-1),"1");
  },
  "source comparison follows observed chronology and unrelated gaps never hide local evidence"() {
    const steps = page("boundary",[1,2,3].map(n=>[n,{microbatches:1}]));
    const b = {dataset:2,partition:3,split:5,revision:1,consumed:true,group:0,mb:0,non_padding:10,unknown_source:0};
    const batches = page("microbatch",[1,3,2].map(n=>[8,[{...b,window:n,observed_step:n},
      {source_id:1,non_padding:n},{source_id:2,non_padding:10-n}]]));
    const model = evidence([steps,batches,page("coverage",[[8,[{authorized:false}]]])]);
    assert.deepEqual(cells(model,"Source drift").map(r=>[r[1],r[2],r.at(-1)]),[["1","2","0.1"],["2","3","0.1"]]);
  },
  "rank membership and draw equality are required for a job partition share"() {
    const pages = [0,1].flatMap(rank=>[page("boundary",[[0,{microbatches:1,batch_units:{groups:[{n:1}],launch_ref:"a".repeat(64)}}]],{rank,launch_ordinal:0}),
      page("microbatch",[[0,[{dataset:1,revision:1,split:1,partition:0,window:2,observed_step:0,mb:0,group:2,loader:1,origin_pass:5,batch:3,
          consumed:true,supervised:1,eligible:2,boundaries:true,shifted:true,ignore_index:-100}]]],{rank})]);
    const read = () => evidence(pages,{status:{world_size:2}});
    const share = () => cells(read(),"Distinct data partitions")[0].at(-1);
    assert.equal(share(),"50%");
    pages[2].items[0].value.batch_units.launch_ref = "b".repeat(64);
    assert.equal(share(),"—");
    pages[2].items[0].value.batch_units.launch_ref = "a".repeat(64);
    pages[3].items[0].value[0].batch++;
    assert.equal(share(),"—");
    pages[3].items[0].value[0].partition++;
    pages[3].items[0].value[0].ignore_index++;
    assert.equal(share(),"—");
    delete pages[3].items[0].value[0].partition;
    assert.equal(share(),"—");
    assert.equal(cells(read(),"Counted tokens")[0].at(-1),"50%");
  },
  async "catalog and chart pins fix nullable scalar positions and structured dimensions even without occurrence flags"() {
    const {trainingRebind,trainingTraceReading} = await import("../../ui/js/logic/training.js");
    const a = page("loss",[[0,2]],{family:"scalar",id:"a"});
    const b = page("loss",[[0,3,{seq:"9"}]],{family:"scalar",id:"b",attachment:"scalar"});
    const structured = {family:"measurement",name:"cost",source:"plain",reduction:"mean",dimensions:{fold:1}};
    const pages = [a,b,page("cost",[[0,8,{ordinal:"1"}]],{...structured,id:"cost1"}),
      page("cost",[[0,9,{ordinal:"2"}]],{...structured,id:"cost2",dimensions:{fold:2}}),
      page("cost",[[0,10,{ordinal:"3"}]],{...structured,id:"cost3",reduction:"sum"})];
    const model = evidence(pages);
    assert.equal(model.traces.length,4);
    const pin = {run:"r",rank:0,id:"a",sample:{step:"0",attempt:"7",seq:null,ordinal:null},item:a.items[0]};
    assert.equal(trainingTraceReading(pin,model.traces[0]).value,2);
    assert.equal(trainingRebind(model,pin).id,"a");
    assert.deepEqual(trainingSelection(model,pin)[0].rows.map(r=>r.cells[4]),["2"]);
    assert.equal(new Set(model.traces.map(t=>t.label)).size,4);
    assert.equal(trainingRebind(model,{...pin,status:"unavailable"}),null);
  },
  async "report scope follows current attempt, same-step parts and rollback"() {
    const {trainingReports} = await import("../../ui/js/logic/training-window.js");
    const report = {rank:0,attempt:7,last_step:4,training_parts:2};
    const data = {ranks:[{rank:0,attempt:7,last_step:4,report}],reports:[{...report}]};
    assert.equal(trainingReports(data).reports.length,1);
    report.training_parts++;
    assert.equal(trainingReports(data).reports.length,0);
    data.ranks[0].attempt++;
    report.training_parts--;
    assert.equal(trainingReports(data).reports.length,0);
  },
  "a completed historical revision cannot certify current coverage"() {
    const revision = "a".repeat(64), other="b".repeat(64);
    const row = {family:"leakage",rank:0,step:"0",status:"complete",outcome:"complete",
      data:{revision,expected_revision:other,validated:true,observed:"target",hits:2,checked:100,excluded:3}};
    const ratio = () => trainingAudits({source_kind:"research",payload:[row]})[0].rows[0].cells[6];
    assert.equal(ratio(),"—");
    row.data.expected_revision = revision;
    assert.equal(ratio(),"2%");
    row.data.hits = 101;
    assert.equal(ratio(),"—");
  },
  "a wildcard overlap with a carried piece keeps independent noncarried claims in its own group"() {
    const link = {loader:0,batch:1,origin_pass:1,consumed:true,observed_step:1};
    const claims = [{...link,dataset:0,carried:false,mb:3,group:2},{...link,shard:1,carried:false,mb:2,group:1},
      {...link,dataset:0,carried:true,mb:3,group:1}];
    const model = evidence([page("boundary",[[1,{microbatches:1}]]),page("microbatch",claims.map(f=>[1,[f]]))]);
    assert.deepEqual(cells(model,"Consumed microbatches").map(r=>r.slice(1,3)),[["1","2"]]);
  },
  "unresolved coverage does not certify a grouping or a comparison outside the observed window"() {
    const data = page("microbatch",[[0,[{observed_step:1,group:0,mb:0,consumed:true}]]]);
    const boundary = page("boundary",[[1,{microbatches:1}]]);
    const reports = [{rank:0,last_step:5,loss_weighting:{compared:1,missing:0,last:{
      step:5,attempt:7,rank_reduction:"local",precision:"float32",objective:"token_mean",observed:2,expected:2,tolerance:1e-5}}}];
    const model = evidence([boundary,data],{complete:false,reports});
    assert.equal(cells(model,"Accumulation groups")[0].at(-1),"Unresolved");
    assert.equal(cells(model,"Recorded comparisons")[0].at(-2),"—");
    const corrupt = {...boundary,descriptor:{...boundary.descriptor,id:"wrong"}};
    assert.deepEqual(evidence([corrupt],{descriptors:[boundary.descriptor]}).points,[]);
    const displaced = {...boundary,history:"historical",items:boundary.items.map(i=>({...i,displaced:true}))};
    const historical = evidence([displaced],{history:"historical"});
    assert.deepEqual(trainingSelection(historical,historical.points[0]),[]);
  },
  async "a delayed read at step 19501 retrieves the observed update after window eviction"() {
    const {trainingBoundaryQueries} = await import("../../ui/js/logic/training-window.js");
    const batch = {group:1,mb:0,consumed:true,observed_step:19500};
    const source = page("microbatch",[[19501,[batch]]]);
    const missing = page("boundary",[[19500,{microbatches:1}]]);
    const first = page("boundary",[[0,{microbatches:1}]]);
    const descriptors = [first.descriptor,source.descriptor];
    const query = trainingBoundaryQueries(descriptors,[first,source],"g");
    assert.deepEqual(query,[{id:"boundary",rank:0,generation:"g",mode:"rows",limit:256,from_step:"19500",to_step:"19501"}]);
    const fields = {complete:false,partial:true,descriptors,related:[missing]};
    const model = evidence([first,source],fields);
    assert.equal(cells(model,"Consumed microbatches")[0][0],"0/7/19500");
    assert.equal(cells(model,"Unlinked observations"),undefined);
    assert.equal(model.complete,false);
    assert.deepEqual(trainingBoundaryQueries(descriptors,[first,source,missing],"g"),[]);
    assert.equal(evidence([source,missing],fields).points.length,1);
    assert.equal(evidence([source],{...fields,related:[{...missing,generation:"old"}]}).points.length,0);
  },
  "unread scalar pages cannot establish an absent sample at a visible boundary"() {
    const d = page("scalar",[[3,2,{seq:"0"}]],{family:"scalar",attachment:"scalar"});
    const state = evidence([page("boundary",[[300,{}]]),d],{complete:false,partial:true,pending:[{id:"scalar",rank:0}]});
    assert.equal(state.traces[0].pending,true);
    assert.equal(state.pending,true);
  },
  "optimizer fractions count one decision per update across co-reported groups and exclude disagreements"() {
    const boundary = page("boundary",[[0,{}],[1,{}],[2,{}],[3,{}]]);
    const groups = [[0,1,true],[0,2,true],[1,3,false],[2,4,true],[2,5,false]];
    for (const order of [groups,groups.toReversed()]) {
      const calls = page("update",order.map(([observed_step,group,skipped])=>[3,
        [{observed_step,group,expected_optimizers:1},{optimizer:3,skipped}]]));
      const model = evidence([boundary,calls]);
      assert.deepEqual(cells(model,"Optimizer skip fractions")[0].slice(-4),["1","2","2","50%"]);
      assert.equal(cells(model,"Reported optimizers").length,5);
      assert.equal(cells(model,"Update outcomes")[1][2],"5");
      assert.equal(model.complete,false);
    }
    assert.equal(cells(evidence([boundary]),"Update outcomes")[1][2],"0");
  },
  "zero based consumption ordinals must cover the update across groups before derived totals"() {
    const steps = page("boundary",[[1,{microbatches:2}]]);
    for (const [a,b,ok] of [[0,1,true],[1,0,true],[0,2,false],[0,0,false],[1,2,false]]) {
      const rows = page("microbatch",[a,b].map((mb,group)=>[2,[{observed_step:1,group,mb,consumed:true,shifted:true,
        ignore_index:-100,boundaries:true,eligible:2,supervised:1}]]));
      const model = evidence([steps,rows]);
      assert.equal(cells(model,"Accumulation groups")[0].at(-1),ok?"Counted":"Incomplete");
      assert.equal(cells(model,"Counted tokens")[0].at(-1),ok?"50%":"—");
    }
  },
  "a mixed reply count remains all-phase and each named mask is selectable without a data row"() {
    const r = {shift:"caller",masked:2,eligible:4,supervised:2,counted:3,policy:"require",masked_mbs:[0,2],
      first_masked_mb:0,replies:4,excluded:0,empty_batch:0,truncated:0,missing:0,pad_only:0,unknown:0,rows_without_reply:0,unread:0};
    const data = {batches:3,train_batches:1,reply_endings:r};
    const read = () => evidence([page("boundary",[[0,{data}]])]);
    const model = read();
    assert.equal(cells(model,"Reply endings").length,1);
    assert.equal(model.tables.find(t=>t.title==="Reply endings").rows[0].target,undefined);
    assert.equal(cells(model,"Reply endings")[0][3],"—");
    const targets = model.tables.find(t=>t.title==="Masked reply batches").rows.map(row=>row.target);
    assert.deepEqual(targets.map(t=>t.entity),["data/0","data/2"]);
    for(const target of targets) {
      const linked = trainingSelection(model,target);
      assert.equal(linked.find(t=>t.title==="Masked reply batches").rows.length,1);
      assert.equal(linked.find(t=>t.title==="Reply endings").rows.length,1);
    }
    data.train_batches = 3;
    assert.equal(cells(read(),"Reply endings")[0][3],"50%");
    assert.equal(cells(evidence([page("boundary",[[0,{phase:"eval",data}]])]),"Reply endings")[0][3],"—");
  },
  "job shares follow the pre-displacement launch occurrence and require authoritative membership"() {
    const row = {dataset:1,revision:1,split:1,partition:0,window:2,observed_step:0,mb:0,group:2,loader:1,origin_pass:5,batch:3,
      consumed:true,supervised:1,eligible:2,boundaries:true,shifted:true,ignore_index:-100};
    for (const [left,right,expected] of [[0,0,"50%"],[1,0,"—"],[0,undefined,"—"],[1,1,"50%"],[null,null,"—"]]) {
      const pages = [0,1].flatMap(rank=>[page("boundary",[[0,{microbatches:1,batch_units:{groups:[{n:1}],launch_ref:"a".repeat(64)}}]],
        {rank,attempt_order:rank?0:1,launch_ordinal:rank?right:left}),page("microbatch",[[0,[row]]],{rank})]);
      const model = evidence(pages,{status:{world_size:2}});
      assert.equal(cells(model,"Distinct data partitions")[0].at(-1),expected);
      assert.equal(cells(model,"Counted tokens")[0].at(-1),"50%");
    }
  },
  "duplicate ordinal declarations cannot match a one member native count even when in different groups"() {
    const rows = page("microbatch",[1,2].map(group=>[0,[{group,mb:0,consumed:true,observed_step:0}]]));
    const model = evidence([page("boundary",[[0,{microbatches:1}]]),rows]);
    assert.equal(cells(model,"Accumulation groups")[0].at(-1),"Incomplete");
    assert.equal(cells(model,"Recorded update counts")[0][5],"2");
  },
  async "bounded observation lookups drain through misses and retry only within the same source window"() {
    const {trainingBoundaryQueries} = await import("../../ui/js/logic/training-window.js");
    const target = page("boundary",[[49,{}]]);
    const reports = page("update",Array.from({length:50},(_,i)=>[49,[{observed_step:i,group:i}]]));
    const duplicate = page("microbatch",[[49,[{observed_step:0,group:0,mb:0,consumed:true}]]]);
    const descriptors = [target,reports,duplicate].map(p=>p.descriptor);
    const checked = new Set(), pages = [target,reports,duplicate];
    const chunks = [];
    for (let i=0;i<6;i++) {
      const lookups = trainingBoundaryQueries(descriptors,pages,"g",checked);
      chunks.push(lookups.length);
      for (const {id,from_step} of lookups) {
        assert.ok(!checked.has(id+"/"+from_step));
        checked.add(id+"/"+from_step);
        if (Number(from_step)%2) pages.push(page("boundary",[[from_step,{}]]));
      }
    }
    assert.deepEqual(chunks,[12,12,12,12,1,0]);
    assert.equal(checked.size,49);
  },
  async "pending same-step scalar repeats have only exact readouts until proven complete"() {
    const {trainingTraceReading} = await import("../../ui/js/logic/training.js");
    const boundary = page("boundary",[[10,{microbatches:1}]]);
    const fields = {family:"scalar",attachment:"scalar",count:2};
    const early = page("loss",[[10,3,{seq:"0"}]],fields);
    early.next_page_token = "after-0";
    early.complete = false;
    const late = page("loss",[[10,9,{seq:"1"}]],fields);
    const descriptors=[boundary.descriptor,early.descriptor];
    for(const model of [evidence([boundary,early],{descriptors}),evidence([boundary,late],{descriptors}),
      evidence([boundary,early,late],{descriptors,partial:true,complete:false}),
      evidence([boundary,early],{attachment:"10",partial:true,rangeComplete:false,descriptors})]) {
      const trace = model.traces[0];
      assert.equal(trace.items.length,0);
      assert.equal(trace.pending,true);
      assert.equal(trainingTraceReading(model.points[0],trace),undefined);
      const hit = trace.occurrences[0];
      assert.equal(trainingTraceReading(hit.target,trace).value,hit.value);
      assert.equal(trainingSelection(model,hit.target).find(t=>t.title==="Logged metrics").rows.length,1);
    }
    for(const model of [evidence([boundary,early,late],{descriptors}),evidence([boundary,late,early],
      {descriptors,attachment:"10",partial:true,rangeComplete:true,complete:false})]) {
      const trace = model.traces[0];
      assert.deepEqual(trace.items.map(i=>i.value),[9]);
      assert.equal(trainingTraceReading(model.points[0],trace).value,9);
    }
  },
  "a corrupt batch unit cannot inherit a verified launch from a previous row"() {
    const ref="a".repeat(64);
    const row={dataset:1,revision:1,split:1,partition:0,window:2,observed_step:1,mb:0,group:2,loader:1,origin_pass:5,batch:3,
      consumed:true,supervised:1,eligible:2,boundaries:true,shifted:true,ignore_index:-100};
    for(const invalid of [{groups:[{n:0}]},{groups:[{n:1}],invalid:true},{groups:[{n:1},{}]}]) {
      const pages=[0,1].flatMap(rank=>[page("boundary",[[0,{batch_units:{groups:[{n:1}],launch_ref:ref}}],
        [1,{microbatches:1,batch_units:rank?invalid:{groups:[{n:1}]}}]],{rank,launch_ordinal:0}),page("microbatch",[[1,[row]]],{rank})]);
      const model=evidence(pages,{status:{world_size:2}});
      assert.equal(cells(model,"Distinct data partitions")[0].at(-1),"—");
      assert.equal(cells(model,"Counted tokens")[0].at(-1),"50%");
    }
  },
  async "continuation reserves a full page or one isolated dependency within the row budget"() {
    const {trainingContinuation} = await import("../../ui/js/logic/training-window.js");
    const pending = [{id:"b"}];
    const pages = [{items:Array(3841).fill(null)}];
    assert.equal(trainingContinuation(pages,pending),false);
    assert.equal(trainingContinuation(pages,pending,1),true);
    pages.push({items:Array(255).fill(null)});
    assert.equal(trainingContinuation(pages,pending,1),false);
  },
  async "a foreign boundary or scalar continuation does not finish an observed identity"() {
    const {trainingBoundaryQueries} = await import("../../ui/js/logic/training-window.js");
    const scalar = page("loss",[[0,3,{seq:"1"}],[0,8,{seq:"2",attempt:"8"}]],{family:"scalar",attachment:"scalar",count:2});
    const model = evidence([scalar],{descriptors:[scalar.descriptor]});
    assert.equal(model.traces[0].pending,true);
    assert.equal(model.traces[0].items.length,0);
    const reports = page("update",[[1,[{observed_step:0,group:1}]]]);
    const target = page("boundary",[[0,{}]]);
    for(const bad of [{...target,history:"historical"},{...target,mode:"overview"},{...target,id:"wrong"}]){
      const lookup = trainingBoundaryQueries([target.descriptor,reports.descriptor],[bad,reports],"g");
      assert.deepEqual(lookup.map(q=>q.from_step),["0"]);
    }
  },
  async "an attachment only proves its own step across loss, rate, scale and logged readouts"() {
    const {trainingReading} = await import("../../ui/js/logic/training-plots.js");
    const primary = [page("boundary",[[49,{microbatches:1}]]),page("lr",[[49,.1]],{entity:"0"}),
      page("grad_scale",[[49,1024]]),page("loss",[[49,2,{contributions:1}]],{family:"backward"}),
      page("score",[[49,3,{seq:"7"}]],{family:"scalar",attachment:"scalar"})];
    const model = evidence(primary,{complete:false,partial:true,attachment:"49",rangeComplete:true,catalogComplete:true,
      descriptors:primary.map(p=>p.descriptor),related:[page("boundary",[[48,{microbatches:1}]])]});
    assert.equal(model.traces.length,4);
    for(const trace of model.traces) {
      assert.equal(trainingReading(model.points[0],trace).label,"Step 48 · Unresolved");
      assert.notEqual(trainingReading(model.points[1],trace).amount,null);
    }
    assert.equal(model.complete,false);
  },
  async "independent complete scalars survive a shared update omission and unrelated waiting readers"() {
    const {trainingReading} = await import("../../ui/js/logic/training-plots.js");
    const boundary = page("boundary",[[0,{microbatches:1}],[1,{microbatches:1}]]);
    const logged = page("loss",[[0,3,{seq:"0"}]],{family:"scalar",attachment:"scalar",count:1});
    const update = page("update",[[0,[{observed_step:0,group:1}],{omitted:1}]]);
    update.complete=false;
    update.omitted=1;
    const other = {...logged.descriptor,id:"other",name:"accuracy"};
    for (const fields of [{},{partial:true,rangeComplete:false,pending:[{id:"other",rank:0}]}]) {
      const model = evidence([boundary,logged,update],{complete:false,catalogComplete:true,rangeComplete:true,
        descriptors:[boundary.descriptor,logged.descriptor,update.descriptor,...(fields.partial?[other]:[])],...fields});
      assert.equal(model.complete,false);
      assert.equal(trainingReading(model.points[0],model.traces[0]).amount,3);
      assert.equal(trainingReading(model.points[1],model.traces[0]).label,"Step 1 · No sample");
      assert.equal(model.traces[0].items.length,1);
      assert.ok(model.summary.some((line)=>line.includes("omission")));
    }
  },
  async "pending competition follows scalar semantics, observer and history without losing exact pins"() {
    const {trainingReading} = await import("../../ui/js/logic/training-plots.js");
    const boundary = page("boundary",[[0,{}],[1,{}]]);
    const logged = page("score",[[0,4,{seq:"0"}]],{family:"scalar",attachment:"scalar",count:1,dimensions:{split:1}});
    for(const [extra,history,amount] of [
      [{},"resolved",null],[{rank:1},"resolved",4],[{dimensions:{split:2}},"resolved",4],
      [{attempt:"8"},"resolved",null],[{attempt:"8"},"historical",4],
      [{first:{step:"1"},last:{step:"2"}},"resolved",4]]) {
      const peer = {...logged.descriptor,id:"peer",...extra};
      const model=evidence([boundary,logged].map(p=>({...p,history})),{history,partial:true,complete:false,catalogComplete:true,
        pending:[{id:peer.id,rank:peer.rank}],descriptors:[boundary.descriptor,logged.descriptor,peer]});
      const trace=model.traces[0];
      assert.equal(trainingReading(model.points[0],trace).amount,amount);
      assert.equal(trainingReading(trace.occurrences[0].target,trace).amount,4);
      if(extra.first) assert.equal(trainingReading(model.points[1],trace).label,"Step 1 · Unresolved");
    }
  },
  async "unreadable competitors withhold absence only at affected positions and preserve exact reads"() {
    const {trainingReading} = await import("../../ui/js/logic/training-plots.js");
    const boundary=page("boundary",[[0,{}],[1,{}],[2,{}]]);
    const scalar=page("score",[[0,5,{seq:"7"}]],{family:"scalar",attachment:"scalar",count:1});
    const column=page("extra_json",[[0,null,{seq:"3",status:"unreadable"}],[1,null,{seq:"9",status:"unreadable"}]],
      {family:"column",attachment:"scalar",status:"unreadable",count:2});
    const fields={complete:false,catalogComplete:true,rangeComplete:true,descriptors:[boundary.descriptor,scalar.descriptor,column.descriptor]};
    const known=evidence([boundary,scalar,column],fields);
    assert.equal(trainingReading(known.points[0],known.traces[0]).amount,5);
    assert.equal(trainingReading(known.points[1],known.traces[0]).label,"Step 1 · Unresolved");
    assert.equal(trainingReading(known.points[2],known.traces[0]).label,"Step 2 · No sample");
    const pending=evidence([boundary,scalar],{...fields,pending:[{id:column.id,rank:0}]});
    assert.equal(trainingReading(pending.points[0],pending.traces[0]).label,"Step 0 · Unresolved");
    assert.equal(trainingReading(pending.traces[0].occurrences[0].target,pending.traces[0]).amount,5);
  },
  async "requested metric ranges and stale identity control absence separately from navigation"() {
    const {trainingReading} = await import("../../ui/js/logic/training-plots.js");
    const boundary=page("boundary",[[0,{}],[1,{}],[2,{}],[3,{}]]);
    const logged=page("loss",[[1,3,{seq:"2"}]],{family:"scalar",attachment:"scalar"});
    logged.requested={from_step:"1",to_step:"3"};
    const model=evidence([boundary,logged]);
    const trace=model.traces[0];
    assert.deepEqual(model.points.map(p=>trainingReading(p,trace).label),
      ["Step 0 · Unresolved","Step 1 · 3","Step 2 · No sample","Step 3 · Unresolved"]);
    for(const variant of [{generation:"older"},{rank:1},{stale:true},{history:"historical"}]) {
      assert.equal(trainingReading({...model.points[2],...variant},trace).label,"Step 2 · Unavailable");
    }
    logged.requested={from_step:"-",to_step:"3"};
    const bad=evidence([boundary,logged]);
    assert.equal(trainingReading(bad.points[1],bad.traces[0]).label,"Step 1 · Unresolved");
  },
  async "a rate group follows its source at each step through index swaps and missing reads"() {
    const {trainingReading} = await import("../../ui/js/logic/training-plots.js");
    const boundary = page("boundary",[[0,{}],[1,{}],[2,{}]]);
    const updates = page("update",[0,1,2].map((step)=>[step,[{group:step,observed_step:step},
      {optimizer:4,group_id:7,rate_index:step%2},{optimizer:4,group_id:8,rate_index:1-step%2}]]));
    const sources = [0,1].map(i=>page("lr",[0,1,2].map(step=>[step,step%2===i?.01:.02]),{id:"rate"+i,entity:String(i),count:3}));
    const descriptors = [boundary,updates,...sources].map(p=>p.descriptor);
    const pick = (model,group) => model.traces.find(t=>t.label.includes("group "+group));
    for(const [index,group] of [[0,7],[1,8]]) {
      const fields={catalogComplete:true,complete:false,partial:true,pending:[{id:sources[1-index].id}],descriptors};
      const model=evidence([boundary,updates,sources[index]],fields);
      const trace=pick(model,group);
      assert.equal(trainingReading(model.points[1],trace).label,"Step 1 · Unresolved");
      assert.equal(trainingReading(model.points[0],trace).amount,index?.02:.01);
      assert.equal(trainingReading(model.points[2],trace).amount,index?.02:.01);
      assert.ok(trace.items.every(i=>!i.join));
      const other=sources[1-index];
      const empty={...other,items:[],descriptor:{...other.descriptor,count:0}};
      const finished=evidence([boundary,updates,sources[index],empty]);
      assert.equal(trainingReading(finished.points[1],pick(finished,group)).label,"Step 1 · No sample");
      const denied={...other.descriptor,status:"unavailable",reason:"denied"};
      const refused=evidence([boundary,updates,sources[index]],{catalogComplete:true,complete:false,
        descriptors:[boundary.descriptor,updates.descriptor,sources[index].descriptor,denied]});
      assert.equal(trainingReading(refused.points[1],pick(refused,group)).label,"Step 1 · Unresolved");
    }
    for(const order of [sources,sources.toReversed()]) {
      const all=evidence([boundary,updates,...order],{descriptors});
      assert.deepEqual(pick(all,7).items.map(i=>[i.value,i.join]),[[.01,false],[.01,true],[.01,true]]);
    }
  },
  async "a flush omission cannot erase a structured or logged scalar on any step of its page"() {
    const {trainingReading} = await import("../../ui/js/logic/training-plots.js");
    const boundaries = page("boundary",[[0,{}],[1,{}],[2,{}]]);
    for (const family of ["measurement","scalar"]) {
      const source=page("score",[[0,2,{ordinal:"0"}],[1,3,{ordinal:"1",omitted:1}]],
        {family,source:"plain",count:2});
      source.omitted=1;
      source.complete=false;
      const model=evidence([boundaries,source],{complete:false,catalogComplete:true,rangeComplete:true,
        descriptors:[source.descriptor,boundaries.descriptor,{...source.descriptor,id:"refused",name:"ram",status:"unavailable",reason:"denied",kind:"omission"}]});
      assert.equal(model.complete,false);
      assert.deepEqual(model.traces[0].items.map(v=>v.value),[2,3]);
      assert.deepEqual(model.points.map(p=>trainingReading(p,model.traces[0]).amount),[2,3,null]);
      assert.equal(trainingReading(model.points[2],model.traces[0]).label,"Step 2 · No sample");
    }
  },
  async "positioned redactions and actual gaps are local, a later score must be verified to replace a prior occurrence"() {
    const {trainingReading}=await import("../../ui/js/logic/training-plots.js");
    const boundary=page("boundary",[0,1,2,3,4].map(i=>[i,{}]));
    const source=page("score",[[0,5,{ordinal:"1"}],[1,4,{ordinal:"0"}],[1,null,{ordinal:"1",status:"omitted",projection_omitted:true}],
      [2,null,{ordinal:"0",status:"omitted",projection_omitted:true}],[2,7,{ordinal:"1"}],[3,9,{ordinal:"0"}]],
      {family:"measurement",source:"plain",count:6});
    source.complete=false;
    source.projection_omitted=2;
    source.missing_ranges=[{rank:0,attempt:"7",domain:"step",first:"3",last:"3",reason:"unavailable"}];
    const read = () => evidence([boundary,source],{descriptors:[source.descriptor,boundary.descriptor],catalogComplete:true});
    for(const reverse of [false,true]) {
      if(reverse) source.items.reverse();
      const m=read(), trace=m.traces[0];
      assert.deepEqual(trace.items.map(s=>s.value),[5,7]);
      assert.deepEqual(m.points.map(p=>trainingReading(p,trace).label),
        ["Step 0 · 5","Step 1 · Unresolved","Step 2 · 7","Step 3 · Unresolved","Step 4 · No sample"]);
      const pin=trace.occurrences.find(i=>i.step==="1").target;
      assert.equal(trainingReading(pin,trace).amount,4);
      assert.equal(trainingSelection(m,pin).find(t=>t.title==="Logged metrics").rows.length,1);
    }
  },
  async "a tied score occurrence cannot become a default by page order"() {
    const {trainingReading}=await import("../../ui/js/logic/training-plots.js");
    const boundary=page("boundary",[[0,{}],[1,{}]]);
    for(const family of ["measurement","scalar"]) {
      const source=page("score",[[0,9,{ordinal:"0"}],[0,8,{ordinal:"0"}],[1,7,{ordinal:"0"}]],{family,source:"plain"});
      for(const order of [source.items,source.items.toReversed()]) {
        const model=evidence([boundary,{...source,items:order}]);
        assert.equal(trainingReading(model.points[0],model.traces[0]).label,"Step 0 · Unresolved");
        assert.equal(trainingReading(model.points[1],model.traces[0]).amount,7);
      }
    }
  },
  async "a refused terminal rate page cannot establish absence for a newly mapped group"() {
    const {trainingReading}=await import("../../ui/js/logic/training-plots.js");
    const steps=page("boundary",[[0,{}],[1,{}],[2,{}],[3,{}],[4,{}]]);
    const updates=page("update",[0,1,2,4].map(n=>[n,[{observed_step:n,group:n},
      {optimizer:3,group_id:n===2?9:7,rate_index:n===1?1:0}]]));
    const first=page("lr",[[0,.1],[2,.2],[3,.3],[4,.4]],{id:"a",entity:"0"});
    const absent=page("lr",[],{id:"b",entity:"1"});
    absent.status="unavailable";
    absent.complete=false;
    const model=evidence([steps,updates,first,absent]);
    const group=model.traces.find(t=>t.label.includes("group 7"));
    assert.deepEqual(group.items.map(i=>[i.step,i.value,i.join]),[["0",.1,false],["4",.4,false]]);
    assert.equal(trainingReading(model.points[1],group).label,"Step 1 · Unresolved");
    assert.equal(trainingReading(model.points[2],group).amount,null);
    assert.equal(trainingReading(model.points[3],group).amount,null);
    assert.equal(model.traces.find(t=>t.label.includes("group 9")).items[0].value,.2);
    assert.deepEqual(model.traces.find(t=>t.label.includes("unassigned")).items.map(i=>[i.value,i.join]),[[.3,false]]);
  },
  async "score repeats keep exact ordinals during a shared omission and wait only for their own continuation"() {
    const {trainingReading}=await import("../../ui/js/logic/training-plots.js");
    const steps=page("boundary",[[0,{}],[1,{}]]);
    const details={family:"measurement",source:"plain",count:3};
    const first=page("score",[[0,9,{ordinal:"0"}],[1,7,{ordinal:"0",omitted:1}]],details);
    first.next_page_token="tail";
    first.complete=false;
    first.omitted=1;
    const tail=page("score",[[1,8,{ordinal:"1",omitted:1}]],details);
    tail.complete=false;
    tail.omitted=1;
    const before=evidence([steps,first]);
    const earlier=before.traces[0].occurrences[1].target;
    assert.equal(trainingReading(before.points[1],before.traces[0]).label,"Step 1 · Unresolved");
    assert.equal(trainingReading(earlier,before.traces[0]).amount,7);
    for(const pages of [[first,tail],[tail,first]]) {
      const after=evidence([steps,...pages]);
      assert.equal(trainingReading(after.points[1],after.traces[0]).amount,8);
      assert.equal(trainingReading(earlier,after.traces[0]).amount,7);
      assert.equal(after.complete,false);
    }
  },
  async "unlocated competitors use their descriptor step bounds on pending and refused reads"() {
    const {trainingReading}=await import("../../ui/js/logic/training-plots.js");
    const boundary=page("boundary",[[9,{}]]);
    const requested={from_step:"9",to_step:"10"};
    for(const family of ["scalar","measurement"]) {
      const source=page("score",[[9,7,{seq:family==="scalar"?"4":null}]],
        {family,attachment:family==="scalar"?"scalar":"training"});
      for(const column of family==="scalar"?[true,false]:[false]) {
        for(const [first,last,value] of [["7","8",7],["10","10",7],["9","9",null],["8","9",null],
          ["9","10",null],["8","10",null],["10",null,null],["11","10",null],["?", "8",null]]) {
          const refusal=page(column?"extra_json":"score",[],{...source.descriptor,id:"bad",
            ...(column && {family:"column",name:"extra_json"}),status:"unreadable",reason:"unreadable",
            first:{step:first},last:last==null?null:{step:last},count:1});
          Object.assign(refusal,{status:"unavailable",complete:false,actual:null,projection_omitted:0,missing_omitted:0});
          const descriptors=[boundary,source,refusal].map(p=>p.descriptor);
          for(const extra of [[],[refusal],[{...refusal,requested}]]) {
            const m=evidence([boundary,source,...extra],{attachment:"9",complete:false,catalogComplete:true,
              descriptors,pending:extra.length?[]:[{id:"bad"}]});
            const trace=m.traces[0];
            assert.equal(trainingReading(m.points[0],trace).amount,value);
            assert.equal(trainingReading(trace.occurrences[0].target,trace).amount,7);
            assert.equal(m.complete,false);
          }
        }
      }
    }
  },
  async "only a retained catalog with accounted sequence gaps can prove a scalar outside a refused column"() {
    const {trainingReading}=await import("../../ui/js/logic/training-plots.js");
    const pos={step:"10",seq:"6",ordinal:null};
    const gap={domain:"seq",reason:"unreadable",rank:0,attempt:"8",first:"6",last:"6",indexed_columns:true};
    const steps=page("boundary",[[9,{}],[10,{}]],{attempt:"8"});
    const z=page("z",[[9,0,{seq:"4"}],[10,2,{seq:"5"}]],{attempt:"8",family:"scalar",attachment:"scalar",count:2});
    const column=page("extra_json",[[10,null,{seq:"6",status:"unreadable"}]],{family:"column",attachment:"scalar",
      attempt:"8",status:"unreadable",reason:"unreadable",first:pos,last:pos,count:1});
    function read(step,changes={},fields={},gaps=[gap]) {
      const pages=[steps,z,column].map(p=>({...p,history:fields.history??"resolved",complete:false,
        requested:{from_step:String(step),to_step:String(step+1)},actual:null,missing_omitted:0,missing_ranges:gaps,
        status:p===column?(step===9?"unavailable":"unreadable"):"available",projection_omitted:p===column&&step===10?1:0,
        items:p.items.filter(i=>i.step===String(step)).map(i=>p===column?{...i,...changes}:i)}));
      const m=evidence(pages,{descriptors:pages.map(p=>p.descriptor),attachment:String(step),catalogComplete:false,
        catalogExhausted:true,catalogGaps:gaps,catalogOmitted:0,partial:true,complete:false,...fields});
      assert.equal(m.complete,false);
      const trace=m.traces[0];
      assert.equal(trainingReading(trace.occurrences[0].target,trace).amount,step===9?0:2);
      return trainingReading(m.points[0],trace).amount;
    }
    assert.equal(read(9),0);
    assert.equal(read(10),null);
    assert.equal(read(9,{},{catalogExhausted:false}),null);
    assert.equal(read(9,{},{catalogOmitted:1}),null);
    const legacy={...gap,indexed_columns:undefined};
    assert.equal(read(9,{},{},[legacy]),null);
    assert.equal(read(9,{},{},[gap,{...legacy,first:"3",last:"3"}]),null);
    assert.equal(read(9,{},{},[{...legacy,last:"7"}]),null);
    assert.equal(read(9,{},{},[{...gap,first:"4"}]),0);
    assert.equal(read(9,{},{},[{...gap,reason:"limit"}]),null);
    assert.equal(read(9,{},{},[{...gap,rank:1}]),0);
    assert.equal(read(9,{},{},[{...gap,attempt:"2"}]),null);
    assert.equal(read(9,{},{history:"historical"},[{...gap,attempt:"2"}]),0);
    z.items[1].seq="7";
    assert.equal(read(10),2);
    z.items[1].seq="8";
    Object.assign(column.descriptor,{first:{step:"8",seq:"5"},last:{step:"12",seq:"7"},count:3});
    const span=[{...gap,first:"5",last:"7"}];
    assert.equal(read(10,{},{},span),2);
    assert.equal(read(9,{},{},span),null);
  },
  async "mixed indexed parts preserve only verified scalar steps and retain exact occurrences"() {
    const {trainingReading}=await import("../../ui/js/logic/training-plots.js");
    const steps=page("boundary",[[9,{}],[10,{}]]);
    for (const scalar of [true,false]) {
      const attachment=scalar?"scalar":"training";
      const descriptor={family:"scalar",attachment,count:2};
      const z=page("z",[[9,3,{seq:scalar?"1":null}],[10,5,{seq:scalar?"3":null}]],descriptor);
      const pos={step:"10",seq:scalar?"4":null,ordinal:null};
      const column=page("extra_json",[[10,null,{seq:pos.seq,status:"unreadable"}]],{family:"column",attachment,
        status:"unreadable",reason:"unreadable",first:pos,last:pos,count:1});
      const gap={rank:0,attempt:"7",domain:scalar?"seq":"step",reason:"unreadable",indexed_columns:true,
        first:scalar?"1":"9",last:scalar?"4":"10"};
      const read=(gaps,extra=[column],fields={})=>{
        const pages=[steps,z,...extra].map(p=>({...p,complete:false,missing_ranges:gaps,missing_omitted:0}));
        const m=evidence(pages,{descriptors:[steps,z,column].map(p=>p.descriptor),catalogExhausted:true,
          catalogComplete:false,catalogGaps:gaps,catalogOmitted:0,complete:false,partial:true,...fields});
        const trace=m.traces[0];
        assert.equal(m.complete,false);
        assert.equal(trainingReading(trace.occurrences.find(i=>i.step==="10").target,trace).amount,5);
        return m.points.map(point=>trainingReading(point,trace).amount);
      };
      assert.deepEqual(read([gap]),[3,null]);
      assert.deepEqual(read([gap],[],{pending:[{id:column.id}]}),[3,null]);
      assert.deepEqual(read([gap],[],{descriptors:[steps.descriptor,z.descriptor]}),[null,null]);
      assert.deepEqual(read([{...gap,indexed_columns:undefined}]),[null,null]);
      assert.deepEqual(read([{...gap,indexed_columns:"true"}]),[null,null]);
      assert.deepEqual(read([gap,{...gap,indexed_columns:false}]),[null,null]);
      assert.deepEqual(read([gap],[column],{catalogOmitted:1}),[null,null]);
      if(scalar) {
        z.items[1].seq="12";
        assert.deepEqual(read([gap]),[3,5]);
      }
    }
  },
  async "an indexed column continuation keeps same-step competition until the late winner is proven"() {
    const {trainingReading}=await import("../../ui/js/logic/training-plots.js");
    const steps=page("boundary",[[9,{}]]);
    const scores=page("score",[[9,1,{seq:"1"}],[9,12,{seq:"12"}]],{family:"scalar",attachment:"scalar",count:2});
    const values=Array.from({length:10},(_,i)=>[9,null,{status:"unreadable",seq:String(i+2)}]);
    const descriptor={family:"column",attachment:"scalar",status:"unreadable",reason:"unreadable",count:10,
      first:{step:"9",seq:"2"},last:{step:"9",seq:"11"}};
    const head=page("extra_json",values.slice(0,7),descriptor);
    head.next_page_token="next";
    const tail=page("extra_json",values.slice(7),descriptor);
    const gaps=[{domain:"seq",rank:0,attempt:"7",reason:"unreadable",indexed_columns:true,first:"1",last:"2"}];
    for(let n=3;n<=11;n++) gaps.push({...gaps[0],first:String(n),last:String(n)});
    const read=(parts)=>{
      const pages=[steps,scores,...parts].map(p=>({...p,complete:false,missing_ranges:gaps,missing_omitted:0}));
      const m=evidence(pages,{descriptors:[steps.descriptor,scores.descriptor,head.descriptor],catalogExhausted:true,
        catalogComplete:false,catalogGaps:gaps,catalogOmitted:0,complete:false,partial:true});
      const trace=m.traces[0];
      assert.equal(trainingReading(trace.occurrences[0].target,trace).amount,1);
      assert.equal(m.complete,false);
      return trainingReading(m.points[0],trace).amount;
    };
    assert.equal(read([head]),null);
    assert.equal(read([head,tail]),12);
    assert.equal(read([tail,head]),12);
    scores.items.pop();
    scores.descriptor.count=1;
    assert.equal(read([head,tail]),null);
  },
  async "an indexed refusal competes with a structured scalar only within its own attachment"() {
    const {trainingReading}=await import("../../ui/js/logic/training-plots.js");
    const boundary=page("boundary",[[9,{}],[10,{}]]);
    const score=page("score",[[9,3,{ordinal:"0"}],[10,4,{ordinal:"1"}]],
      {family:"measurement",source:"plain",attachment:"training",count:2});
    for (const [attempt,attachment,expected] of [["7","training",null],["8","training",4],["7","scalar",4]]) {
      const scalar=attachment==="scalar";
      const pos={step:"10",seq:scalar?"6":null};
      const column=page("extra_json",[[10,null,{seq:pos.seq,status:"unreadable"}]],{family:"column",attachment,
        attempt,status:"unreadable",reason:"unreadable",first:pos,last:pos,count:1});
      const gaps=[{rank:0,attempt,domain:scalar?"seq":"step",reason:"unreadable",indexed_columns:true,
        first:scalar?"4":"9",last:scalar?"6":"10"}];
      const pages=[score,boundary,column].map(p=>({...p,complete:false,missing_ranges:gaps,missing_omitted:0}));
      const m=evidence(pages,{descriptors:pages.map(p=>p.descriptor),catalogExhausted:true,catalogComplete:false,
        catalogGaps:gaps,catalogOmitted:0,complete:false,partial:true});
      const trace=m.traces[0];
      assert.deepEqual(m.points.map(p=>trainingReading(p,trace).amount),[3,expected]);
      assert.equal(trainingReading(trace.occurrences[1].target,trace).amount,4);
    }
  },
  async "a structured score has separate training and scalar attachment defaults in every arrival order"() {
    const {trainingReading}=await import("../../ui/js/logic/training-plots.js");
    const {trainingRebind}=await import("../../ui/js/logic/training.js");
    const boundary=page("boundary",[[9,{}],[10,{}]]);
    const same={family:"measurement",source:"plain",count:1};
    const train=page("score",[[9,7,{ordinal:"0"}]],{...same,id:"train"});
    const scalar=page("score",[[10,8,{seq:"5",ordinal:"0"}]],{...same,id:"scalar",attachment:"scalar"});
    const pos={step:"10",seq:"6",ordinal:null};
    const column=page("extra_json",[[10,null,{seq:"6",status:"unreadable"}]],{family:"column",attachment:"scalar",
      status:"unreadable",reason:"unreadable",first:pos,last:pos,count:1});
    const gaps=[{domain:"seq",rank:0,attempt:"7",reason:"unreadable",indexed_columns:true,first:"5",last:"6"}];
    const sources=[boundary,scalar,column,train].map(p=>({...p,complete:false,missing_ranges:gaps,missing_omitted:0}));
    const descriptors=sources.map(p=>p.descriptor);
    let pin;
    for(const pages of [sources,sources.toReversed()]) for(const order of [descriptors,descriptors.toReversed()]) {
      const m=evidence(pages,{descriptors:order,catalogExhausted:true,catalogComplete:false,
        catalogGaps:gaps,catalogOmitted:0,complete:false,partial:true});
      assert.deepEqual(m.traces.flatMap(t=>t.items.map(i=>i.value)),[7]);
      const a=m.traces.find(t=>t.label.includes("training attachment"));
      const b=m.traces.find(t=>t.label.includes("scalar attachment"));
      assert.notEqual(a.key,b.key);
      assert.notEqual(a.occurrences[0].target.series,b.occurrences[0].target.series);
      assert.deepEqual(m.points.map(p=>trainingReading(p,a).label),["Step 9 · 7","Step 10 · No sample"]);
      assert.deepEqual(m.points.map(p=>trainingReading(p,b).label),["Step 9 · No sample","Step 10 · Unresolved"]);
      pin??=b.occurrences[0].target;
      assert.equal(trainingReading(pin,b).amount,8);
      assert.equal(trainingRebind(m,pin).sample.seq,"5");
      assert.equal(trainingRebind(m,{...pin,id:"train"}),null);
      assert.equal(m.complete,false);
    }
  },
  async "simultaneous structured observations retain independent series while ordinary scalars resolve together"() {
    const {trainingReading}=await import("../../ui/js/logic/training-plots.js");
    const step=page("boundary",[[10,{}]]);
    for(const family of ["measurement","scalar"]) {
      const train=page("score",[[10,7,{ordinal:"0"}]],{family,id:"a"});
      const scalar=page("score",[[10,8,{seq:"5",ordinal:"0"}]],{family,id:"b",attachment:"scalar"});
      for(const pair of [[train,scalar],[scalar,train]]) {
        const model=evidence([step,...pair]);
        assert.deepEqual(model.traces.map(t=>trainingReading(model.points[0],t).amount).sort(),
          family==="scalar"?[8]:[7,8]);
        for(const t of model.traces) for(const row of t.occurrences) {
          assert.equal(trainingReading(row.target,t).amount,row.value);
          for(const other of model.traces) if(other!==t) assert.equal(trainingReading(row.target,other).amount,null);
        }
        if(family==="scalar") continue;
        for(const [rank,attempt,attachment,expected] of [[0,"7","training",[8]],[0,"7","scalar",[7]],
          [1,"7","scalar",[7,8]],[0,"9","scalar",[7,8]]]) {
          const broken=page("extra_json",[[10,null,{seq:attachment==="scalar"?"6":null,status:"unreadable"}]],
            {family:"column",attachment,rank,attempt,status:"unreadable"});
          const m=evidence([step,...pair,broken]);
          assert.deepEqual(m.traces.flatMap(t=>t.items.map(i=>i.value)).sort(),expected);
        }
      }
    }
  },
};
