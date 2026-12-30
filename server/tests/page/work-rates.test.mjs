import assert from "node:assert/strict";
import { hostReader } from "../../ui/js/host-data.js";
import { hostModel, hostScope } from "../../ui/js/logic/host-view.js";
import { workFixture } from "./work-fixture.mjs";

function read(window, world_size = 1, confirmed = true) {
  const ranks = Array.from({ length: world_size }, (_, rank) => ({ rank, attempt: rank + 7,
    last_step: Number(window.pages[0].items.at(-1).step) }));
  const model = { ranks, status: { world_size, ranks } };
  return hostModel("r", window, hostScope(model, false, model), confirmed).rates;
}

export const tests = {
  async "the host reader collects only rate inputs and host observations in the same generation"() {
    const { generation, descriptors, pages } = workFixture();
    const catalog = { generation, scan_complete: true, scan_in_progress: false, next_page_token: null, missing_ranges: [],
      items: [...descriptors.slice(1), { ...descriptors[1], name: "coverage", id: "f".repeat(64) }] };
    const reader = hostReader("r", async path => {
      const query = new URL(path, "http://localhost").searchParams;
      if (query.get("training")) {
        assert.equal(query.get("q"), "boundary");
        return { ...catalog, items: descriptors.slice(0,1) };
      }
      if (!query.has("mode")) return catalog;
      assert.equal(query.get("limit"), "256");
      assert.equal(query.get("generation"), generation);
      return pages.find(p => p.id === query.get("id"));
    });
    const result = await reader.load(null);
    assert.deepEqual(result.pages.map(p => p.id).sort(), pages.map(p => p.id));
    assert.equal(result.complete, true);
  },
};

function detail(window, name, rank = 0) {
  return window.pages.find(p => p.rank === rank && p.descriptor.name === name);
}

function evaluation(window, a, b, phase = "evaluation") {
  const page = structuredClone(detail(window, "phase"));
  const t = BigInt(page.items[0].value.start_ns);
  page.items = page.items.slice(0,1);
  page.id = String(window.pages.length + 1).padStart(64,"0");
  Object.assign(page.descriptor, { id:page.id, phase, count:1 });
  Object.assign(page.items[0].value, { phase, start_ns:String(t + BigInt(a)), end_ns:String(t + BigInt(b)) });
  window.pages.push(page);
  window.descriptors.push(page.descriptor);
}

tests["one reference clock divides distinct consumed partitions including a repeated tensor peer"] = () => {
  const w = workFixture(1,[600,400,600]);
  detail(w,"microbatch",2).items[0].value[0].partition = 0;
  const clock = detail(w,"phase").items[0].value;
  clock.end_ns = String(BigInt(clock.start_ns) + 5000000000n);
  evaluation(w,1000000000,3000000000);
  evaluation(w,2000000000,4000000000,"pause");
  const rates = read(w,3);
  assert.deepEqual(rates.tables[0].rows[0].cells, ["Valid tokens","1000","500","200"]);
  assert.deepEqual(rates.tables[0].rows.find(r => r.cells[0] === "Rows").cells, ["Rows","4","2","0.8"]);
  assert.deepEqual(rates.tables[0].rows.find(r => r.cells[0] === "Supervised tokens").cells, ["Supervised tokens","0","0","0"]);
  assert.deepEqual(read(w,3,false).tables[0].rows[0].cells, ["Valid tokens","1000","—","200"]);
};

tests["forecast requires ten recent attempts, a positive elapsed rate and an explicit remaining unit"] = async () => {
  const {forecast} = await import("../../ui/js/logic/work-rates.js");
  const rates = read(workFixture());
  assert.equal(forecast(rates, "Valid tokens", "500").seconds, 10);
  for (const value of ["","-1","1.05","12e3","+5","00"]) assert.equal(forecast(rates,"Valid tokens",value).seconds,null);
  assert.equal(forecast(rates,"Valid tokens","0").seconds,0);
  assert.equal(forecast(rates,"Supervised tokens","1").seconds,null);
  assert.equal(forecast(rates,"Examples","34").seconds,null);
  assert.equal(forecast(read(workFixture(9)),"Valid tokens","500").seconds,null);
  const w = workFixture(101);
  for (const [i,row] of detail(w,"microbatch").items.entries()) {
    const n = i === 0 ? 500 : i <= 50 ? 40 : 60;
    Object.assign(row.value[0], {slots:n+10,non_padding:n});
  }
  const sampled = read(w);
  assert.equal(sampled.steps[0].step,"1");
  const estimate = forecast(sampled,"Valid tokens","500");
  assert.equal(estimate.seconds,10);
  assert.deepEqual(estimate.halves,[40,60]);
};

tests["nearest-rank elapsed quantiles and positive peer spreads use matched launch occurrences only"] = () => {
  const w = workFixture(4,[600,400,400]);
  for (const [i,item] of detail(w,"phase").items.entries()) {
    item.value.end_ns = String(BigInt(item.value.start_ns) + BigInt([80,60,100,120][i])*1000000n);
  }
  for (const item of detail(w,"phase",1).items) item.value.end_ns = String(BigInt(item.value.start_ns)+100000000n);
  detail(w,"phase",2).items[0].value.end_ns = detail(w,"phase",2).items[0].value.start_ns;
  const rates = read(w,3);
  assert.match(rates.facts.join(" "), /p50 80 ms · p95 120 ms/);
  assert.deepEqual(rates.tables[1].rows[0].cells, ["0","Step span","0, 1","2 / 3","80","100","20"]);
  detail(w,"boundary",1).descriptor.launch_ordinal++;
  const broken = read(w,3);
  assert.ok(!broken.units.length);
  assert.equal(broken.tables.flatMap(t => t.rows).some(r => r.cells[0] === "0" && r.cells.at(-1) !== "—"), false);
};

tests["native step timing without a monotonic window permits spread but no elapsed forecast"] = () => {
  const w = workFixture(1,[600,400]);
  for (const rank of [0,1]) {
    const p = detail(w,"phase",rank);
    Object.assign(p.descriptor,{family:"training",name:"step_time",units:"s",kind:"scalar",source:"record"});
    p.items[0].value = rank ? 0.1 : 0.08;
  }
  const rates = read(w,2);
  assert.ok(!rates.units.length);
  assert.deepEqual(rates.tables[0].rows[0].cells, ["0","Step time","0, 1","2 / 2","80","100","20"]);
};

function addReport(w, name, values) {
  const page = structuredClone(detail(w,"microbatch"));
  page.id = String(w.pages.length+1).padStart(64,"0");
  Object.assign(page.descriptor,{id:page.id,name});
  if (name === "step_skipped") Object.assign(page.descriptor,{source:"record",family:"training",kind:"scalar"});
  for (const [i,item] of page.items.entries()) {
    if (name === "step_skipped") Object.assign(item,{value:values[i],ordinal:null,update:values[i]?{step_skipped_by:"caller"}:{}});
    else item.value = [{observed_step:i,group:i,expected_optimizers:2},
      ...values[i].map((skipped,optimizer)=>({optimizer,skipped}))];
  }
  w.pages.push(page);
  w.descriptors.push(page.descriptor);
}

tests["throughput includes skipped attempts while applied work requires complete compatible outcomes"] = () => {
  const w = workFixture(3);
  addReport(w,"update",[[false,false],[true,true],[false,true]]);
  let rates = read(w);
  const row = name => rates.tables[0].rows.find(r=>r.cells[0] === name).cells;
  assert.deepEqual(row("Attempted updates"),["Attempted updates","3","1","1"]);
  assert.deepEqual(row("Applied updates"),["Applied updates","1","0.333333","0.333333"]);
  assert.equal(row("Valid tokens")[1],"150");
  assert.equal(row("Applied valid tokens")[1],"50");
  addReport(w,"step_skipped",[false,false,true]);
  rates = read(w);
  assert.equal(row("Applied updates")[1],"—");
  assert.equal(row("Valid tokens")[1],"150");
  const single = workFixture(1);
  addReport(single,"step_skipped",[true]);
  rates=read(single);
  assert.equal(row("Applied updates")[1],"0");
  assert.equal(row("Applied valid tokens")[1],"0");
  detail(single,"step_skipped").items[0].update.unreadable = true;
  rates=read(single);
  assert.equal(row("Applied updates")[1],"—");
};

tests["uncertain duplicate rows and missing examples cannot change compatible token counts"] = () => {
  const w = workFixture(1,[600,400,600]);
  const copy = detail(w,"microbatch",2).items[0].value[0];
  copy.partition = 0;
  copy.rows = 7;
  const rates = read(w,3);
  assert.ok(!rates.units.includes("Rows"));
  assert.ok(!rates.units.includes("Examples"));
  assert.equal(rates.tables[0].rows[0].cells[1],"1000");
  for (const change of [{ partition:undefined },{batch:11},{slots:640}]) {
    const broken = structuredClone(w);
    Object.assign(detail(broken,"microbatch",2).items[0].value[0],change);
    assert.ok(!read(broken,3).units.includes("Valid tokens"));
  }
};

tests["a half-second update gives four rows per second with no inferred example rate"] = () => {
  const w = workFixture(1);
  const v = detail(w,"phase").items[0].value;
  v.end_ns = String(BigInt(v.start_ns)+500000000n);
  const rates=read(w);
  assert.deepEqual(rates.tables[0].rows.find(r=>r.cells[0]==="Rows").cells,["Rows","2","4","4"]);
  assert.ok(!rates.units.includes("Examples"));
  evaluation(w,0,500000000,"pause");
  assert.deepEqual(read(w).tables[0].rows[0].cells,["Valid tokens","50","—","100"]);
};

tests["a changed partition plan, gap, clock, attempt, or stale coverage cannot sustain a forecast"] = async () => {
  const {forecast} = await import("../../ui/js/logic/work-rates.js");
  for (const change of [
    w => { detail(w,"microbatch").items[4].value[0].plan = 4; },
    w => { detail(w,"phase").items[4].value.process = 7; },
    w => { detail(w,"phase").items[4].value.end_ns = "1"; },
    w => { detail(w,"phase").items[4].value.observed_step = 3; },
    w => { detail(w,"phase").items[4].attempt = "6"; },
    w => { detail(w,"microbatch").items[4].displaced = true; },
    w => { detail(w,"microbatch").items[4].omitted = 1; },
    w => { w.catalogGaps = [{rank:0,domain:"step",first:"1",last:"2",reason:"unreadable"}]; },
    w => { w.complete=false; },
    w => { w.generation="other"; },
  ]) {
    const w = workFixture();
    change(w);
    assert.equal(forecast(read(w),"Valid tokens","500").seconds,null,String(change));
  }
};

tests["a newly observed rank, absent peer or contradictory membership withholds whole-job rates"] = () => {
  const w = workFixture(1,[600,400]);
  const other = structuredClone(w);
  for (const p of other.pages.filter(p=>p.rank===1)) {
    p.descriptor.rank = p.rank = 2;
    if (p.descriptor.name === "phase") p.items[0].value.rank=2;
  }
  assert.ok(!read(other,2).units.length);
  const hidden = workFixture(1,[600,400]);
  hidden.descriptors=hidden.descriptors.filter(d=>!d.rank);
  hidden.pages=hidden.pages.filter(p=>!p.rank);
  assert.ok(!read(hidden,2).units.length);
  const missing = workFixture(1,[600,400,600]);
  missing.pages=missing.pages.filter(p=>p.rank!==2);
  missing.descriptors=missing.pages.map(p=>p.descriptor);
  const subset=read(missing,3);
  assert.ok(!subset.units.length);
  assert.deepEqual(subset.tables[0].rows[0].cells.slice(2),["0, 1","2 / 3","1000","1000","0"]);
  detail(w,"boundary",1).items[0].value.batch_plan.world_size = 1;
  assert.ok(!read(w,2).units.length);
};

tests["stale rank metadata, invalid boundaries and unmatched columns never provide complete rates"] = () => {
  const w = workFixture();
  const ranks = [{rank:0,attempt:7,last_step:9}];
  const model = {ranks,status:{ranks:[{rank:0,attempt:8,last_step:3}],world_size:1}};
  const rates=hostModel("r",w,hostScope(model,false,model),true).rates;
  assert.ok(!rates.units.length);
  for (const mutate of [
    w=>{detail(w,"boundary").items[0].value.microbatches=true;},
    w=>{detail(w,"microbatch").descriptor.complete=false;},
    w=>{detail(w,"microbatch").descriptor.status="unreadable";},
    w=>{detail(w,"microbatch").items[0].ordinal=null;},
    w=>{detail(w,"microbatch").descriptor.kind="scalar";},
  ]) {
    const broken=structuredClone(w);
    mutate(broken);
    assert.ok(read(broken).steps.length < 10 || !read(broken).units.includes("Valid tokens"),String(mutate));
  }
};

tests["without measured wall time the latest verified counts and native timing remain visible separately"] = () => {
  const w = workFixture(2);
  const phase = detail(w,"phase");
  Object.assign(phase.descriptor,{family:"training",name:"step_time",units:"s",kind:"scalar",source:"record"});
  phase.items[0].value=.2;
  phase.items[1].value=.4;
  const sampled=read(w);
  assert.ok(!sampled.units.length);
  assert.match(sampled.facts.join(" "),/50 valid tokens/);
  w.pages=[phase];
  w.descriptors=[phase.descriptor];
  const timing=read(w);
  assert.match(timing.facts.join(" "),/p50 200 ms · p95 400 ms/);
  assert.ok(!timing.units.length);
};

tests["a delayed boundary response cannot join observations from a replaced generation"] = async () => {
  const { generation, descriptors, pages } = workFixture(1);
  const catalog = { generation, scan_complete:true,scan_in_progress:false,missing_ranges:[],next_page_token:null,
    items:descriptors.slice(1) };
  const next = "b".repeat(32);
  const reader = hostReader("r", async path => {
    const query = new URL(path, "http://localhost").searchParams;
    if (query.has("id")) return {...pages.find(p => p.id === query.get("id")),generation:next};
    if (query.has("training")) return {...catalog,generation:next,items:descriptors.slice(0,1)};
    return catalog;
  });
  await assert.rejects(reader.load(null),{status:409});
};

tests["old launches and non-training boundaries do not inherit the current training window"] = () => {
  const w = workFixture(1,[600,400]);
  const ranks=[{rank:0,attempt:7,last_step:0},{rank:1,attempt:8,last_step:0}];
  for (const change of [{missing_ranks:[1]}, {restart:[{rank:1,previous_job:true}]}, {missing_ranks_omitted:1}]) {
    const model={ranks,status:{world_size:2,ranks,...change}};
    assert.ok(!hostModel("r",w,hostScope(model,false,model),true).rates.units.length);
  }
  for (const change of [
    w=>{ detail(w,"boundary",1).items[0].value.phase="eval"; },
    w=>{ detail(w,"boundary",1).items[0].ordinal="0"; },
    w=>{ detail(w,"boundary",1).items[0].value.batch_units.launch_ref="not a launch"; },
    w=>{ detail(w,"boundary",1).descriptor.complete=false; },
    w=>{ detail(w,"boundary",1).descriptor.source="training"; },
  ]) {
    const malformed=structuredClone(w);
    change(malformed);
    const rates=read(malformed,2);
    assert.ok(!rates.units.length,String(change));
    assert.ok(!rates.tables.some(t=>t.rows.some(r=>r.cells.at(-1)==="0")),String(change));
  }
};

tests["a different structured source returned under a known measurement id is refused"] = async () => {
  const { generation, descriptors, pages } = workFixture(1);
  const catalog={generation,scan_complete:true,scan_in_progress:false,missing_ranges:[],next_page_token:null,items:descriptors};
  const reader=hostReader("r",async path=>{
    const id = new URL(path,"http://localhost").searchParams.get("id");
    if (!id) return catalog;
    const p=pages.find(p=>p.id===id);
    return p.descriptor.name==="microbatch" ? {...p,descriptor:{...p.descriptor,name:"update"}} : p;
  });
  await assert.rejects(reader.load(null),{status:409});
};

tests["independently missing outcome evidence does not suppress measured token counts"] = () => {
  const w=workFixture(1);
  addReport(w,"update",[[true,true]]);
  const page=detail(w,"update");
  page.descriptor.status="unavailable";
  w.pages=w.pages.filter(p=>p!==page);
  const rates=read(w);
  assert.equal(rates.tables[0].rows[0].cells[1],"50");
  assert.ok(!rates.units.includes("Applied updates"));
};

tests["a native outcome follows its reporter, partial count and coverage flags"] = () => {
  const w = workFixture(1);
  addReport(w, "step_skipped", [false]);
  const item = detail(w, "step_skipped").items[0];
  for (const [value, update, expected] of [
    [false, {}, "1"], [false, {step_skipped_by:"caller"}, "—"],
    [false, {scaler_applied:true}, "—"], [true, {step_skipped_from:"optimizer",step_skipped_by:"scaler"}, "—"],
    [true, {step_skipped_by:"caller",step_skipped_part:{skipped:1,of:2}}, "—"],
    [true, {step_skipped_part:{skipped:1,of:2}}, "0"], [true,{step_skipped_not_read:true},"—"],
    [false, {step_skipped_from:"optimizer"}, "1"],
  ]) {
    Object.assign(item,{value,update});
    assert.equal(read(w).tables[0].rows.find(r=>r.cells[0]==="Applied updates").cells[1], expected,JSON.stringify(update));
  }
};

tests["applied totals require one compatible decision per optimizer and coverage of each consuming group"] = () => {
  const w = workFixture(1);
  addReport(w,"update",[[false,false]]);
  detail(w,"boundary").items[0].value.microbatches=2;
  const micro = detail(w,"microbatch");
  const extra=structuredClone(micro.items[0]);
  Object.assign(extra.value[0],{group:2,mb:1,batch:87});
  micro.items.push({...extra,ordinal:"1"});
  micro.descriptor.count=2;
  const report = detail(w,"update");
  const check = expected => {
    const rows=read(w).tables[0].rows;
    assert.equal(rows[0].cells[1],"100");
    assert.equal(rows.find(r=>r.cells[0]==="Applied valid tokens").cells[1],expected);
  };
  check("—");
  const other=structuredClone(report.items[0]);
  other.ordinal="1";
  other.value[0].group=2;
  report.items.push(other);
  report.descriptor.count=2;
  check("100");
  detail(w,"boundary").items[0].value.microbatches=3;
  assert.ok(!read(w).units.includes("Applied updates"));
  detail(w,"boundary").items[0].value.microbatches=2;
  other.value[1].skipped=true;
  check("—");
  report.items[0].value[1].skipped=true;
  check("0");
  report.items.reverse();
  check("0");
  other.value[1].skipped=false;
  check("—");
};

tests["rank-local elapsed quantiles survive a missing peer without mixing process clocks or native timings"] = () => {
  const w=workFixture(3,[600,400,600]);
  w.pages=w.pages.filter(p=>p.rank!==2);
  w.descriptors=w.pages.map(p=>p.descriptor);
  const first=detail(w,"phase").items[0].value;
  first.process=9;
  first.end_ns=String(BigInt(first.start_ns)+500000000n);
  delete detail(w,"phase").descriptor.process;
  const rates=read(w,3);
  assert.match(rates.facts.join(" "),/p50 1000 ms · p95 1000 ms.*2 positive durations/);
  assert.ok(!rates.units.length);
  detail(w,"phase").items[1].value.end_ns=detail(w,"phase").items[1].value.start_ns;
  assert.match(read(w,3).facts.join(" "),/1 positive duration/);
};

tests["unrelated scalar gaps and named flush losses leave complete training channels usable"] = () => {
  const w=workFixture(1);
  addReport(w,"update",[[false,false]]);
  const gap={rank:0,attempt:"7",domain:"seq",first:"10",last:"20",reason:"unreadable"};
  w.catalogGaps=[gap];
  for (const p of w.pages) {
    p.descriptor.complete=false;
    p.missing_ranges=[gap];
    p.complete=false;
  }
  const check=(tokens,applied) => {
    const result=read(w);
    assert.equal(result.units.includes("Valid tokens"),tokens);
    assert.equal(result.units.includes("Applied updates"),applied);
    assert.ok(result.gaps.length);
  };
  check(true,true);
  for (const p of w.pages.filter(p => p.descriptor.family==="measurement")) {
    p.omitted=p.items[0].omitted=1;
  }
  const omission={...detail(w,"microbatch").descriptor,source:"plain",name:"custom",kind:"omission",
    id:"e".repeat(64),count:1,reason:"denied",status:"unavailable",omitted:0};
  w.descriptors.push(omission);
  check(true,true);
  Object.assign(omission,{source:"training",name:"update"});
  check(true,false);
  Object.assign(omission,{source:"record",name:"measurements",reason:"omitted"});
  check(false,false);
  Object.assign(omission,{source:"plain",name:"custom",rank:1});
  check(false,false);
  Object.assign(omission,{rank:0});
  gap.domain="step";
  check(false,false);
  gap.domain="attempts";
  check(false,false);
};

tests["the latest hundred training attempts survive host table eviction across eight ranks and delayed calls"] = async () => {
  const w=workFixture(2048, Array(8).fill(100));
  for (const rank of Array.from({length:8},(_,i)=>i)) {
    const report=structuredClone(detail(w,"microbatch",rank));
    report.id=String(100+rank).padStart(64,"0");
    Object.assign(report.descriptor,{name:"update",id:report.id});
    w.descriptors.push(report.descriptor);
    w.pages.push(report);
    for (let i=0;i<2048;i++) {
      const boundary=detail(w,"boundary",rank).items[i];
      if (i) {
        delete boundary.value.batch_units.launch_ref;
        delete boundary.value.batch_plan;
      }
      const micro=detail(w,"microbatch",rank).items[i];
      const step=String((i | 15));
      micro.step=step;
      micro.ordinal=String(2*(i%16));
      Object.assign(report.items[i],{step,ordinal:String(2*(i%16)+1),value:[
        {group:i,observed_step:i,expected_optimizers:1},{optimizer:1,skipped:i===1951}]});
    }
  }
  const catalog={generation:w.generation,scan_complete:true,scan_in_progress:false,missing_ranges:[],next_page_token:null};
  let count=0;
  const reader=hostReader("r",async path=>{
    const query=new URL(path,"http://localhost").searchParams;
    if (!query.has("id")) return {...catalog,items:w.descriptors.filter(d=>(d.name==="boundary")===query.has("training"))};
    count++;
    const source=w.pages.find(p=>p.id===query.get("id"));
    const from=Number(query.get("page_token")??0), end=from+256;
    const last=end>=source.items.length;
    return {...source,items:source.items.slice(from,end),next_page_token:last?null:String(end),complete:last};
  });
  let result=await reader.load(null);
  assert.ok(!read(result,8).units.length);
  const cursor=result.next;
  while(result.next) {
    assert.equal((await reader.load(null,result.generation)).unchanged,true);
    result=await reader.load(result.next);
    assert.ok(result.pages.length<=128);
    if(count>256) assert.fail("repeated row range");
  }
  assert.equal(count,256);
  assert.equal(result.limited,true);
  const rates=read(result,8);
  assert.equal(rates.steps[0]?.step,"1948");
  assert.equal(rates.steps.at(-1)?.step,"2047");
  assert.deepEqual(rates.tables[0].rows[0].cells,["Valid tokens","80000","800","800"]);
  assert.equal(rates.tables[0].rows.find(r=>r.cells[0]==="Applied updates").cells[1],"99");
  assert.ok(!read({...result,generation:"c".repeat(32)},8).units.length);
  catalog.generation="c".repeat(32);
  await assert.rejects(reader.load(cursor),{status:409});
};

tests["a replaced attempt with a different plan and missing batches cannot poison the current window"] = () => {
  const w=workFixture(10);
  const prior=structuredClone(detail(w,"boundary"));
  prior.descriptor.id=prior.id="e".repeat(64);
  prior.descriptor.attempt="6";
  for(const p of w.pages) for(const [i,item] of p.items.entries()) {
    item.step = String(i+10);
    if (p.descriptor.name==="microbatch") item.value[0].observed_step=i+10;
    else if (p.descriptor.name==="phase") item.value.observed_step=i+10;
  }
  for(const item of prior.items){
    item.attempt="6";
    item.value.batch_plan.world_size=2;
  }
  w.descriptors.push(prior.descriptor);
  w.pages.push(prior);
  assert.equal(read(w).steps.length,10);
};

function omission(w, source, name) {
  const d = detail(w,"microbatch").descriptor;
  w.descriptors.push({...d, source, name, id:"e".repeat(64), kind:"omission", count:1,
    reason:"disabled", status:"unavailable", complete:false, omitted:0});
  for (const p of w.pages.filter(p=>p.descriptor.family==="measurement")) {
    p.omitted=p.items[0].omitted=1;
    p.complete=false;
  }
}

tests["disabled public measurements cannot impersonate a typed rate source or prevent boundary discovery"] = async () => {
  for (const name of ["boundary","microbatch","update","step_skipped","step_time","measurements","phase"]) {
    const w=workFixture(1);
    addReport(w,"step_skipped",[false]);
    omission(w,"plain",name);
    const catalog={generation:w.generation,scan_complete:true,scan_in_progress:false,missing_ranges:[],next_page_token:null};
    const reader=hostReader("r",async path=>{
      const query=new URL(path,"http://localhost").searchParams;
      if(query.has("id")) return w.pages.find(p=>p.id===query.get("id"));
      return {...catalog,items:w.descriptors.filter(d=>query.has("training") ? d.name==="boundary" : d.family==="measurement" || d.name==="step_skipped")};
    });
    const rates=read(await reader.load(null));
    assert.equal(rates.steps[0]?.counts.get("Valid tokens"),50n,name);
    assert.equal(rates.steps[0].counts.get("Applied updates"),1n,name);
    assert.ok(rates.gaps.length,name);
  }
};

tests["native application and measured work each survive the other channel's named losses"] = async () => {
  const {forecast}=await import("../../ui/js/logic/work-rates.js");
  for (const [source,name,skipped,group,work,applied] of [
    ["training","microbatch",false,null,false,10],
    ["training","microbatch",true,null,false,0],
    ["training","microbatch",false,[false,false],false,10],
    ["training","microbatch",false,[true,true],false,undefined],
    ["training","microbatch",null,[false,false],false,undefined],
    ["training","update",false,null,true,10],
    ["training","update",null,[false,false],true,undefined],
    ["training","update",false,[false],true,10],
    ["training","update",false,[true],true,undefined],
    ["record","measurements",false,null,false,undefined],
    ["plain","microbatch",false,null,true,10],
  ]) {
    const w=workFixture();
    if (skipped!=null) addReport(w,"step_skipped",Array(10).fill(skipped));
    if (group) addReport(w,"update",Array(10).fill(group));
    omission(w,source,name);
    const rates=read(w);
    const label=JSON.stringify([source,name,skipped,group]);
    if (name==="measurements") {
      assert.deepEqual(rates.units,[],label);
      assert.equal(rates.steps.length,0,label);
      continue;
    }
    const row=unit=>rates.tables[0].rows.find(r=>r.cells[0]===unit).cells[1];
    assert.equal(row("Attempted updates"),"10",label);
    assert.equal(row("Applied updates"),String(applied??"—"),label);
    assert.equal(row("Valid tokens"),work?"500":"—",label);
    assert.equal(row("Applied valid tokens"),work&&applied!=null?String(applied*50):"—",label);
    assert.equal(forecast(rates,"Applied updates","20").seconds,applied?20:null,label);
  }
};

tests["complete groups stand alone when native reports are absent but never override explicit contradictions"] = () => {
  const w=workFixture(1);
  addReport(w,"update",[[false,false]]);
  addReport(w,"step_skipped",[true]);
  assert.ok(!read(w).units.includes("Applied updates"));
  const skip=detail(w,"step_skipped");
  skip.descriptor.status="unavailable";
  w.pages=w.pages.filter(p=>p!==skip);
  assert.equal(read(w).steps[0].counts.get("Applied updates"),1n);
  detail(w,"update").items[0].value.pop();
  assert.ok(!read(w).units.includes("Applied updates"));
};

tests["a native partial decision agrees with the complete optimizer population and every visible member"] = () => {
  const w=workFixture(1);
  addReport(w,"step_skipped",[true]);
  addReport(w,"update",[[true,false]]);
  const skip=detail(w,"step_skipped").items[0];
  skip.update={step_skipped_part:{of:2,skipped:1}};
  assert.equal(read(w).steps[0].counts.get("Applied updates"),0n);
  skip.update.step_skipped_part.of=3;
  assert.ok(!read(w).units.includes("Applied updates"));
  skip.update.step_skipped_part.of=2;
  detail(w,"update").items[0].value[2].skipped=true;
  assert.ok(!read(w).units.includes("Applied updates"));
};

function nativeTime(w,rank,seconds) {
  const p=structuredClone(detail(w,"phase",rank));
  p.id=String(w.pages.length+1).padStart(64,"0");
  Object.assign(p.descriptor,{id:p.id,family:"training",name:"step_time",units:"s",kind:"scalar",source:"record"});
  delete p.descriptor.phase;
  delete p.descriptor.process;
  for (const item of p.items) Object.assign(item,{ordinal:null,value:seconds});
  w.pages.push(p);
  w.descriptors.push(p.descriptor);
}

tests["rank zero timing retains its own basis while peers compare only matching durations"] = () => {
  for (const [span0,span1,native0,native1,p50,spread] of [
    [false,true,true,false,80,"—"],
    [true,false,false,true,80,"—"],
    [false,true,true,true,80,"20"],
    [true,false,true,true,80,"20"],
    [true,true,true,true,80,"20"],
    [false,false,true,true,80,"20"],
    [false,false,true,false,80,"—"],
    [false,true,false,true,null,"—"],
    [false,false,false,true,null,"—"],
  ]) {
    const w=workFixture(1,[600,400]);
    const label=JSON.stringify([span0,span1,native0,native1]);
    for (const rank of [0,1]) {
      const item=detail(w,"phase",rank).items[0].value;
      item.end_ns=String(BigInt(item.start_ns)+BigInt(rank?100000000:80000000));
    }
    if (native0) nativeTime(w,0,.08);
    if (native1) nativeTime(w,1,.10);
    w.pages=w.pages.filter(p=>p.descriptor.name!=="phase" || (p.rank?span1:span0));
    w.descriptors=w.pages.map(p=>p.descriptor);
    const result=read(w,2);
    const local=result.facts.join(" ");
    if (p50==null) assert.doesNotMatch(local,/p50/,label);
    else {
      assert.match(local,/p50 80 ms · p95 80 ms/,label);
      assert.match(local,span0?/elapsed step/:/native step time/,label);
    }
    assert.equal(result.tables.at(-1).rows[0].cells.at(-1),spread,label);
  }
};

tests["a peer on another launch cannot displace a local native percentile or enable spread"] = () => {
  const w=workFixture(1,[600,400]);
  nativeTime(w,0,.08);
  nativeTime(w,1,.12);
  w.pages=w.pages.filter(p=>p.descriptor.name!=="phase" || p.rank);
  w.descriptors=w.pages.map(p=>p.descriptor);
  detail(w,"boundary",1).descriptor.launch_ordinal=1;
  const rates=read(w,2);
  assert.match(rates.facts.join(" "),/native step time · p50 80 ms/);
  assert.equal(rates.tables.at(-1).rows[0].cells.at(-1),"—");
};

tests["invalid work records cannot erase a native decision or prove a supplied optimizer group"] = () => {
  const w=workFixture(1);
  addReport(w,"update",[[false,false]]);
  detail(w,"microbatch").items[0].training_invalid=true;
  assert.ok(!read(w).units.includes("Applied updates"));
  addReport(w,"step_skipped",[false]);
  const rates=read(w);
  assert.ok(!rates.units.includes("Valid tokens"));
  assert.equal(rates.steps[0].counts.get("Applied updates"),1n);
  detail(w,"update").items[0].value[1].skipped=true;
  assert.ok(!read(w).units.includes("Applied updates"));
};

tests["an incomplete native descriptor alone cannot prove application"] = () => {
  const w=workFixture(1);
  addReport(w,"step_skipped",[false]);
  detail(w,"step_skipped").descriptor.complete=false;
  const rates=read(w);
  assert.equal(rates.steps[0].counts.get("Valid tokens"),50n);
  assert.ok(!rates.units.includes("Applied updates"));
  addReport(w,"update",[[false,false]]);
  assert.equal(read(w).steps[0].counts.get("Applied updates"),1n);
  detail(w,"update").items[0].value[1].skipped=true;
  assert.ok(!read(w).units.includes("Applied updates"));
};
