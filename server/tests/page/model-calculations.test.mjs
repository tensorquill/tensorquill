import assert from "node:assert/strict";
import {metricReader} from "../../ui/js/catalog-data.js";

const generation="a".repeat(32);
const reference={id:"1".repeat(64), rank:0, attempt:"7", step:"5", ordinal:"0", seq:null};
const item=(type,value,step="3",inputs=[reference])=>({type,value,kind:"derived",rank:inputs[0].rank,
  attempt:inputs[0].attempt,step,ordinal:inputs[0].ordinal,inputs,units:{},status:"available",reason:null});
const answer=(calculation,items)=>({generation,calculation,items,rank:null,attempt:null,history:"resolved",
  complete:true,reason:null,status:"available",missing_ranges:[],missing_omitted:0,next_page_token:null});

export const tests={
  async "model calculations bind the original attachment and ordinal independently of the observed update"(){
    const {modelPages}=await import("../../ui/js/logic/model-calculations.js");
    const ratio=item("optimizer_parameter",{name:"parameter",entity:"w",ratio:.2,observed_step:3});
    const descriptor={family:"measurement",source:"optimizer",name:"parameter",rank:0,attempt:"7",id:reference.id,entity:"w"};
    const sample={step:"5",attempt:"7",ordinal:"0",seq:null,status:"available",value:[{observed_step:3}]};
    const page={descriptor,id:descriptor.id,generation,rank:0,items:[sample,{...sample,ordinal:"1"}]};
    const joined=async rows=>{
      const reader=metricReader("trial",async()=>answer("model",rows));
      const result=await reader.calculate("model",generation);
      return modelPages([page],result)[0].items;
    };
    const [first,second]=await joined([ratio]);
    assert.equal(first.calculated.ratio,.2);
    assert.equal(second.calculated,null);
    assert.equal(first.step,"5");
    for (const fault of [{step:"5"},{attempt:"9"},{rank:1},{status:"unavailable",value:null},
      {inputs:[{...reference,step:"3"}]},{inputs:[{...reference,id:"f".repeat(64)}]}]) {
      assert.equal((await joined([{...ratio,...fault}]))[0].calculated,null);
    }
    assert.equal((await joined([ratio,ratio]))[0].calculated,null);
  },
};

tests["parameter readers withhold a refused displacement ratio while retaining its exact measurement"] = async () => {
  const {parameterReader} = await import("../../ui/js/parameter-data.js");
  const {parameterEvidence,parameterSource} = await import("../../ui/js/logic/parameters.js");
  const d={id:reference.id,rank:0,attempt:"7",reader:"record",source:"optimizer",family:"measurement",name:"parameter",
    version:1,kind:"calls",entity:"w",attachment:"training",status:"available",complete:true,count:1};
  const facts={observed_step:3,group:2,optimizer:3,group_id:0,revision:1,shard:0,trainable:true,dtype:32,count:100,
    size:100,pre_l2:5,post_l2:6,applied:true,displacement_rms:.1,predicted_rms:.25};
  const sample={step:"5",ordinal:"0",attempt:"7",seq:null,status:"available",value:[facts,{alias_id:1}]};
  const read=async (items,decision)=>{
    const source=parameterReader("r",parameterSource,async path=>{
      const q=new URL(path,"http://localhost").searchParams;
      if(q.get("calculation")==="optimizer") return answer("optimizer",decision?[item("optimizer",{application:decision})]:[]);
      if(q.has("calculation")) return answer("model",items);
      if(q.has("mode")) return {generation,rank:0,descriptor:d,id:d.id,mode:"rows",resolution:"exact",history:"resolved",complete:true,
        status:"available",items:[sample],missing_ranges:[],missing_omitted:0,next_page_token:null};
      return catalog([d]);
    });
    return parameterEvidence(await source.load());
  };
  const ratio=item("optimizer_parameter",{...facts,entity:"w",name:"parameter",ratio:.2});
  const one=await read([ratio]);
  assert.equal(one.rows[0].step,"3");
  assert.equal(one.rows[0].attached,"5");
  assert.equal(one.rows[0].values.find(v=>v.label==="Measured ratio").value,.2);
  assert.equal(Object.fromEntries(one.rows[0].details)["Update decision"],"unknown");
  const disputed=await read([ratio],"unknown");
  assert.equal(Object.fromEntries(disputed.rows[0].details)["Reported applied"],"Yes");
  assert.equal(Object.fromEntries(disputed.rows[0].details)["Update decision"],"unknown");
  assert.equal(disputed.rows[0].values.find(v=>v.label==="Measured ratio"),undefined);
  assert.equal(disputed.rows[0].values.find(v=>v.label==="Measured displacement"),undefined);
  const refused=await read([{...ratio,status:"unavailable",reason:"invalid_input",value:null}]);
  assert.equal(refused.rows[0].values.find(v=>v.label==="Measured displacement").value,.1);
  assert.equal(refused.rows[0].values.find(v=>v.label==="Measured ratio"),undefined);
  assert.equal(refused.complete,false);
};

const catalog=items=>({generation,items,calculation_reads:true,scan_complete:true,scan_in_progress:false,
  missing_ranges:[],missing_omitted:0,next_page_token:null});

tests["attention maps share the observed support and keep masked rows distinct from zero"] = async () => {
  const {probeReader}=await import("../../ui/js/probe-data.js");
  const {probeEvidence,probeDescriptor}=await import("../../ui/js/logic/probes.js");
  const descriptor={id:reference.id,rank:0,attempt:"7",reader:"record",source:"record",family:"probe",name:"attention",
    version:1,kind:"summary",entity:"block",attachment:"training",status:"available",complete:true,count:1};
  const map={...descriptor,name:"map",kind:"matrix",shape:[2,2],id:"b".repeat(64)};
  const attention={rows:4,masked_rows:2,invalid_rows:1,query_len:2,key_len:2,entropy:[0,"nan"]};
  const values=[[1,0],[0,0]];
  const read=async items=>{
    const reader=probeReader("r",probeDescriptor,async path=>{
      const q=new URL(path,"http://localhost").searchParams;
      if (q.has("calculation")) return answer("probes",items);
      if(!q.has("mode"))return catalog(q.get("q")==="probe"?[descriptor,map]:[]);
      const d=q.get("id")===map.id?map:descriptor;
      return {generation,rank:0,descriptor:d,id:d.id,mode:"rows",resolution:"exact",history:"resolved",complete:true,
        status:"available",items:[{step:"5",ordinal:null,attempt:"7",seq:null,status:"available",value:d===map?values:attention}],
        missing_ranges:[],missing_omitted:0,next_page_token:null};
    });
    return probeEvidence({run:"r",...await reader.load()});
  };
  const support=item("attention",{...attention,valid_rows:1,entity:"block"},"5",[{...reference,ordinal:null}]);
  const matrix=item("map",{entity:"block",matrix:[[1,0],[null,null]]},"5",[{...reference,id:map.id,ordinal:null}]);
  const full=await read([support,matrix]);
  assert.deepEqual(full.rows[0].map,[[1,0],[null,null]]);
  assert.equal(full.rows[0].summary.valid_rows,1);
  const stale=await read([support,{...matrix,step:"4"}]);
  assert.equal(stale.rows[0].map,undefined);
  assert.equal(stale.complete,false);
};

tests["rank progress and recorded replica ranges require the current verified launch and exact tips"] = async () => {
  const {rankReader}=await import("../../ui/js/rank-data.js");
  const {snapshot,launch}=await import("./rank-evidence.test.mjs");
  const model=snapshot([100,104]);
  const source=launch(model);
  source.catalog.calculation_reads=true;
  const members=model.ranks.map(r=>({rank:r.rank,step:String(r.last_step),attempt:String(r.attempt),lag:r.rank?"0":"4"}));
  const refs=members.map(m=>({...m,id:source.catalog.items[m.rank].id,ordinal:null,seq:null}));
  const progress=item("rank_progress",{members},"100",refs);
  const replica=item("replica_comparison",{group:[0,1],entity:"block",name:"replica",ranges:[[3,5],[2,2]]},
    "100",refs.map(r=>({...r,step:"100"})));
  const old=globalThis.fetch;
  const reader=rankReader("two");
  let items=[progress,replica];
  const load=()=>reader.load(model,undefined,new AbortController().signal);
  try{
    globalThis.fetch=async path=>new Response(JSON.stringify(path.includes("calculation=replicas")?
      answer("replicas",items):source.answer(path)));
    const verified=await load();
    assert.deepEqual(verified.rows.map(row=>row.lag),[4,0]);
    const ranges=view=>view.tables.find(t=>t.title==="Recorded replica ranges");
    assert.deepEqual(ranges(verified).rows,[["100","0, 1","block",1,3,5],["100","0, 1","block",2,2,2]]);
    items=[progress,{...replica,inputs:replica.inputs.map(ref=>({...ref,attempt:"77"}))}];
    assert.equal(ranges(await load()),undefined);
    items=[progress,replica];
    model.token="more";
    const partial=await load();
    assert.equal(ranges(partial),undefined);
    assert.deepEqual(partial.rows.map(row=>row.lag),[null,null]);
    model.token=null;
    source.catalog.items[1].launch_ordinal=1;
    const changed=await load();
    assert.deepEqual(changed.rows.map(row=>row.lag),[null,null]);
    assert.equal(ranges(changed),undefined);
    source.catalog.items[1].launch_ordinal=0;
    const previous={...progress,value:{members:[members[0],{...members[1],step:"103"}]}};
    for(const missing of [[],[{...progress,step:"99"}],[{...progress,attempt:"99"}],
      [{...progress,value:{members:[members[0]]}}],[previous],[{...previous,inputs:[refs[0],{...refs[1],step:"103"}]}]]){
      items=missing;
      const stale=await load();
      assert.deepEqual(stale.rows.map(row=>row.lag),[null,null]);
      assert.equal(ranges(stale),undefined);
    }
  }finally{reader.dispose();globalThis.fetch=old;}
};

tests["expert heat and window totals require the exact contributing band and measured steps"] = async () => {
  const {expertReader}=await import("../../ui/js/expert-data.js");
  const {expertValues}=await import("../../ui/js/logic/experts.js");
  const descriptor={...reference,family:"router",kind:"vector",entity:"gate",source:"record",name:"counts",
    reader:"record",attachment:"training",axes:["expert"],top_k:1,shape:[2],status:"available"};
  const sample={step:"5",attempt:"7",ordinal:"0",seq:null,value:[0,4],status:"available"};
  const tile={generation,rank:0,descriptor,id:reference.id,mode:"tile",resolution:"exact",history:"resolved",
    complete:true,status:"available",items:[sample],missing_ranges:[],missing_omitted:0,next_page_token:null,
    expert_from:0,expert_to:2,total_experts:2};
  const value={entity:"gate",assignments:"4",members:[{rank:0,attempt:"7",step:"5"}],
    cells:[0,4].map((n,i)=>({expert:i+1,count:String(n),excluded:false,share:n/4,heat:i?1/3:-1,score:null,left_out:null,loss:null})),
    peak:2,max_vio:1,dead:1,load_entropy:0,diversity:.5,min:"0",max:"4",largest_share:1,min_over_median:0,
    token_entropy:null,entropy_support:null,eligible:null,masked_logits:null,max_abs_logit:null,z_loss:null,
    auxiliary:null,counters:{excluded:null,dropped:null,unassigned:null,unrouted:null,left_out:null}};
  const column=item("expert_column",value,"5"), window=item("expert_window",value,"5");
  async function read(rows) {
    const reader=expertReader("run",async path=>{
      const q=new URL(path,"http://localhost").searchParams;
      if(q.has("calculation")){
        assert.equal(q.get("from_step"),"5");
        assert.equal(q.get("to_step"),"6");
        return answer("experts",rows);
      }
      if(q.has("mode")) return tile;
      return {generation,items:q.get("q")==="router"?[descriptor]:[],next_page_token:null,
        scan_complete:true,scan_in_progress:false,missing_ranges:[],missing_omitted:0,calculation_reads:true};
    });
    const result=await reader.catalog();
    const win=await reader.window(result,{first:4n,last:7n},()=>"tile");
    return expertValues(win.pages,win.complete,[],[],[],win.calculations).segments[0];
  }
  const live=await read([column,window]);
  assert.deepEqual(live.columns[0].cells.map(c=>c.heat),[-1,1/3]);
  assert.equal(live.window.assignments,"4");
  assert.equal(live.window.cells[1].heat,1/3);
  for (const error of [{step:"6"},{inputs:[{...reference,ordinal:"1"}]},
    {value:{...value,members:[{rank:1,attempt:"7",step:"5"}]}},{value:{...value,cells:value.cells.slice(1)}},
    {value:{...value,cells:[value.cells[0],{...value.cells[1],count:"5"}]}},
    {value:{...value,cells:[value.cells[0],{...value.cells[1],heat:2}]}}]){
    const stale=await read([{...column,...error},window]);
    assert.equal(stale.window,null);
    assert.equal(stale.columns[0].peak,null);
    assert.equal(stale.columns[0].cells[1].count,"4");
    assert.equal(stale.columns[0].cells[1].share,null);
  }
  assert.equal((await read([column])).window,null);
  assert.equal((await read([column,window,window])).window,null);
};

tests["noninteractive model projections never publish a partial calculation chain as a complete window"] = async () => {
  let reads=0;
  const reader=metricReader("trial",async()=>{
    const next=++reads<34;
    return {...answer("model",[]),complete:!next,status:next?"scanning":"available",next_page_token:next?String(reads):null};
  });
  const page=await reader.calculate("model",generation);
  assert.equal(page.complete,true);
  assert.equal(page.next_page_token,null);
};

tests["a missing expert calculation preserves loss support without reconstructing the mean"] = async () => {
  const {expertValues}=await import("../../ui/js/logic/experts.js");
  const descriptor={...reference,family:"measurement",kind:"matrix",source:"routing",name:"assignments/2",
    entity:null,version:1,population:"assignments",dtype:"number",reader:"record",attachment:"training",
    axes:["expert","field"],shape:[2,3],dimensions:{experts:2,router_id:2,config_id:4,mask_id:8,
      expert_set:6,top_k:1,stage:0,scoring:0,loss_id:18,loss_reduction:1,auxiliary_id:7,auxiliary_reduction:1}};
  const sample={step:"5",attempt:"7",ordinal:"0",seq:null,status:"available",
    metadata:{observed_step:3,call:0,eligible:4,auxiliary_sum:8,auxiliary_support:4},
    value:[4,12,4,0,null,null],mask:[true,true,true,true,false,false]};
  const page={generation,rank:0,descriptor,id:reference.id,mode:"rows",resolution:"exact",
    history:"resolved",complete:true,status:"available",items:[sample]};
  const read=results=>expertValues([page],true,[],[],[],results).segments[0].columns[0];
  assert.equal(read().cells[0].loss.mean,3);
  const shared=read(answer("experts",[]));
  assert.equal(shared.cells[0].loss.sum,"12");
  assert.equal(shared.cells[0].loss.support,"4");
  assert.equal(shared.cells[0].loss.mean,null);
  assert.equal(shared.auxiliary.mean,null);
};

tests["shared expert columns match numeric shard order and count an identical routing retry once"] = async () => {
  const {expertValues}=await import("../../ui/js/logic/experts.js");
  const raw=(id,shard_id,steps)=>{
    const descriptor={id:id.repeat(64),rank:0,attempt:"7",family:"measurement",kind:"matrix",source:"routing",
      name:"assignments/2",entity:null,version:1,population:"assignments",dtype:"number",reader:"record",
      attachment:"training",axes:["expert","field"],shape:[2,1],dimensions:{experts:2,router_id:2,
        config_id:4,mask_id:8,expert_set:6,top_k:1,stage:0,scoring:0,shard_id}};
    return {generation,rank:0,descriptor,id:descriptor.id,mode:"rows",resolution:"exact",history:"resolved",
      complete:true,status:"available",items:steps.map(step=>({step,attempt:"7",ordinal:"0",seq:null,status:"available",
        metadata:{observed_step:3,call:0,eligible:4},value:[1,3],mask:[true,true]}))};
  };
  const a=raw("a",2,["5","6"]), b=raw("b",10,["7"]);
  const pair=(pooled,pages)=>{
    const members=pages.map(p=>({rank:0,attempt:"7",step:"3",shard_id:p.descriptor.dimensions.shard_id,
      ...(p.items.length>1 && {input_count:p.items.length})}));
    const inputs=pages.flatMap(p=>p.items.map(row=>({...reference,id:p.id,step:row.step})));
    const value={entity:null,members,assignments:String(4*pages.length),counters:{},
      cells:[1,3].map((v,i)=>({expert:i+1,count:String(v*pages.length),excluded:false,share:v/4}))};
    return ["column","window"].map(kind=>item((pooled?"pooled_":"expert_")+kind,value,"3",inputs));
  };
  const locals=[...pair(false,[a]),...pair(false,[b])];
  const pool=pair(true,[a,b]);
  const read=extra=>expertValues([b,a],true,[],[0],[],answer("experts",[...locals,...extra])).segments;
  const combined=read(pool).find(s=>s.rank===null);
  assert.equal(combined?.window.assignments,"8");
  assert.deepEqual(combined.columns[0].contributors.map(c=>c.step),["5","7"]);
  for(const change of [{input_count:1},{shard_id:8},{input_count:3}]){
    const altered=structuredClone(pool);
    Object.assign(altered[0].value.members[0],change);
    assert.deepEqual(read(altered).map(s=>s.window.assignments),["4","4"]);
  }
};

tests["a structured skip flags a measured update direction even without a native skip flag"] = async () => {
  const {parameterReader}=await import("../../ui/js/parameter-data.js");
  const {parameterEvidence,parameterSource}=await import("../../ui/js/logic/parameters.js");
  const d={id:reference.id,rank:0,attempt:"7",reader:"record",source:"record",family:"parameter",
    name:"update_rms",version:1,kind:"scalar",entity:"w",attachment:"training",status:"available",complete:true,count:1};
  const ref={...reference,ordinal:null};
  const sample={step:"5",ordinal:null,attempt:"7",seq:null,status:"available",value:.04};
  const measure=item("parameter",{entity:"w",name:"update_rms",reading:.04},"5",[ref]);
  const read=async application=>{
    const source=parameterReader("r",parameterSource,async path=>{
      const q=new URL(path,"http://localhost").searchParams;
      if(q.get("calculation")==="optimizer") return answer("optimizer",[item("optimizer",{application},"5",[ref])]);
      if(q.has("calculation")) return answer("model",[measure]);
      if(q.has("mode"))return {generation,rank:0,descriptor:d,id:d.id,mode:"rows",resolution:"exact",history:"resolved",complete:true,
        status:"available",items:[sample],missing_ranges:[],missing_omitted:0,next_page_token:null};
      return catalog([d]);
    });
    return parameterEvidence(await source.load()).rows[0];
  };
  const skipped=await read("skipped");
  assert.equal(skipped.status,"Conflicting skip");
  assert.equal(skipped.values[0].value,.04);
  assert.equal((await read("applied")).status,"available");
};

tests["routing retries preserve every exact input and pin across catalog and attachment order changes"] = async () => {
  const {expertValues}=await import("../../ui/js/logic/experts.js");
  const {routingPoint,routingCursor}=await import("../../ui/js/logic/route-view.js");
  const page=(rank,retry,explicit)=>{
    const id=String(4*rank+(retry===1?2:1)).repeat(64);
    const descriptor={id,rank,attempt:"7",family:"measurement",kind:"matrix",source:"routing",
      name:retry===1?"assignments":"assignments/2",status:"available",entity:null,version:1,population:"assignments",dtype:"number",
      reader:"record",attachment:"training",axes:["expert","field"],shape:[2,explicit?2:1],
      dimensions:{experts:2,router_id:2,config_id:4,mask_id:8,expert_set:6,top_k:1,stage:0,scoring:0,
        shard_id:rank,...(explicit&&{has_exclusions:1})}};
    const value=explicit?[1,0,0,0]:[1,0];
    const items=["3","4"].map(step=>({step:String(Number(step)+(retry?10:2)),attempt:"7",ordinal:retry===2?"1":"0",seq:null,
      status:"available",metadata:{observed_step:Number(step),call:0,eligible:1},value,mask:value.map(()=>true)}));
    return {generation,rank,descriptor,id,mode:"rows",resolution:"exact",history:"resolved",complete:true,status:"available",items};
  };
  const evidence=(pages,ranks,steps,type)=>{
    const members=[],inputs=[];
    for(const i of steps)for(const rank of ranks){
      members.push({rank,attempt:"7",step:String(i+3),shard_id:rank,input_count:3});
      for(const p of pages.filter(p=>p.rank===rank))inputs.push({...reference,rank,id:p.id,step:p.items[i].step,ordinal:p.items[i].ordinal});
    }
    const total=String(members.length);
    const value={entity:null,members,assignments:total,counters:{},
      cells:[total,"0"].map((count,j)=>({expert:j+1,count,excluded:false,share:1-j}))};
    return item((ranks.length===1?"expert_":"pooled_")+type,value,members.at(-1).step,inputs);
  };
  for(const mask of [false,true]){
    const pages=[0,1].flatMap(rank=>[page(rank,0,false),page(rank,1,mask),page(rank,2,false)]);
    const read=(p,items)=>expertValues(p,true,[],[0,1],[],answer("experts",items)).segments;
    const result=[[0],[1],[0,1]].flatMap(ranks=>[evidence(pages,ranks,[0],"column"),
      evidence(pages,ranks,[1],"column"),evidence(pages,ranks,[0,1],"window")]);
    const plot=segment=>({run:"trial",generation,segment});
    const ordered=segments=>segments.toSorted((a,b)=>(a.rank??9)-(b.rank??9));
    const pins=[];
    for(const raw of [pages.toReversed(),pages])for(const reverse of [false,true]){
      const records=structuredClone(result);
      if(reverse)for(const r of records)for(let i=0;i<r.inputs.length;i+=3)
        [r.inputs[i],r.inputs[i+2]]=[r.inputs[i+2],r.inputs[i]];
      const segments=ordered(read(raw,records));
      assert.deepEqual(segments.map(s=>s.window?.assignments),["2","2","4"]);
      const points=segments.map(s=>routingPoint(plot(s),"3",1));
      assert.deepEqual(points[2].contributors.map(c=>[c.rank,c.step,...c.retries.map(r=>[r.step,r.ordinal])]),
        [[0,"5",["13","0"],["13","1"]],[1,"5",["13","0"],["13","1"]]]);
      if(pins.length)assert.deepEqual(points,pins[0]);
      pins.push(points);
    }
    for(const fault of [
      r=>{r.inputs[1]=r.inputs[0]},
      r=>{r.inputs.splice(1,1);r.value.members[0].input_count=2},
      r=>{r.inputs[1].ordinal="1"},
      r=>{r.inputs.reverse();r.value.members.reverse()},
    ]){
      const records=structuredClone(result);
      fault(records.at(-1));
      assert.ok(read(pages,records).every(s=>s.rank!==null));
    }
    const changed=structuredClone(pages);
    changed[1].items[0].step="23";
    const update=structuredClone(result);
    for(const r of update)for(const ref of r.inputs)if(ref.id===changed[1].id&&ref.step==="13")ref.step="23";
    const replaced=ordered(read(changed,update));
    for(const i of [0,2])assert.ok(routingCursor(plot(replaced[i]),{pin:pins[0][i]}).replaced);
    changed[1].items[0].value=mask?[0,0,1,0]:[0,1];
    assert.ok(read(changed,update).every(s=>s.rank!==null));
  }
};

tests["shared paired probes validate both storage widths before showing reduced values"] = async () => {
  const {modelPages}=await import("../../ui/js/logic/model-calculations.js");
  const {probeEvidence}=await import("../../ui/js/logic/probes.js");
  const fixed=n=>({finite:1,nan:0,posinf:0,neginf:0,zeros:0,mean:n,rms:Math.abs(n),std:0,abs_max:Math.abs(n)});
  const operands=[fixed(-65536),fixed(2**-25)];
  for(const name of ["residual","normalization"]){
    const pages=[[0,2],[2,0],[2,2]].map(([input_dtype,dtype],i)=>{
      const descriptor={id:String(i+1).repeat(64),rank:0,attempt:"7",name,entity:"block",version:1,
        family:"measurement",source:"probe",reader:"record",kind:"calls",attachment:"training",reduction:"float32",
        dimensions:{d0:1,axis:0,dtype,reader:1,reader_version:1,mapping:0,device:0,mode:0,replay:0,sampling:0},
        status:"available",complete:true,count:1,omitted:0};
      const metadata={observed_step:i,order:0,mask_id:0,fingerprint:5,sampled:1,masked:0,input_dtype,
        ...(name==="normalization"&&{epsilon:1e-6})};
      const sample={attempt:"7",step:String(i+1),ordinal:"0",seq:null,status:"available",value:operands,metadata};
      return {generation,descriptor,id:descriptor.id,rank:0,mode:"rows",resolution:"exact",history:"resolved",
        status:"available",complete:true,items:[sample],missing_ranges:[],missing_omitted:0,next_page_token:null};
    });
    const values={entity:"block",input:{...operands[0],zero_fraction:0},output:{...operands[1],zero_fraction:0},
      ...(name==="residual"&&{rms_ratio:2**-41})};
    const items=pages.map((p,i)=>item(name,values,String(i),[{...reference,id:p.id,step:p.items[0].step}]));
    const read=async results=>{
      const response=await metricReader("trial",async()=>answer("probes",results)).calculate("probes",generation);
      return probeEvidence({run:"trial",generation,catalog:catalog(pages.map(p=>p.descriptor)),pages:modelPages(pages,response)});
    };
    for(const observations of [items,items.map((r,i)=>i===2?r:{...r,status:"unavailable",reason:"invalid_input",value:null})]){
      const observed=await read(observations);
      assert.deepEqual(observed.rows.map(row=>[row.step,row.attachment]),[["2","3"]]);
      const summary=observed.rows[0].summary;
      assert.equal(summary.input.mean,-65536);
      assert.equal(summary.output.rms,2**-25);
      assert.equal(summary.rms_ratio,name==="residual"?2**-41:undefined);
      assert.equal(observed.complete,false);
    }
  }
};
