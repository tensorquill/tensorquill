import assert from "node:assert/strict";
import { rankReader } from "../../ui/js/rank-data.js";
import { rankEvidence, rankHeadline, rankProgress, rankWindow } from "../../ui/js/logic/rank-evidence.js";

const run = "two";
export function snapshot(steps = [100, 104]) {
  const ranks = steps.map((last_step,rank) => ({ rank, last_step, attempt: 11 + rank, state: "active",
    report: { attempt: 11 + rank, last_step, training_parts: 1, rebuilds: 0 } }));
  const status = { run_id: run, summary: "active", server_running: true, refresh_seconds: 5, written_at_ms: Date.now(),
    world_size: 2, pause_seconds: 21.5, start_seconds: 42, silent_floor_seconds: 5, silent_factor: 3,
    ranks: ranks.map(({ report, ...row }) => ({ ...row, work: 333, phase: "train" })) };
  return { ranks, status, notRead: [], old: false, token: null };
}

const generation = "a".repeat(32);
export function launch(model) {
  const items = model.ranks.map(({rank, attempt, last_step}) => ({
    reader:"record", attachment:"training", family:"training", kind:"summary", name:"boundary",
    source:"record", id: String(rank).repeat(64), rank, attempt:String(attempt), status:"available",
    complete:true, last:{step:String(last_step)}, launch_ordinal:0,
  }));
  const catalog = {generation, membership:"ledger", items, scan_complete:true, scan_in_progress:false,
    missing_ranges:[], missing_omitted:0, next_page_token:null};
  const refs = items.map(() => "b".repeat(64));
  const reports = [];
  function answer(path) {
    const { pathname, searchParams:q } = new URL(path,"http://localhost/");
    const n = Number(q.get("rank") ?? pathname.split("/").at(-2));
    if (pathname.endsWith("/measurements")) return catalog;
    if (pathname.endsWith("/report")) return reports[n];
    const {rank, attempt, last_step} = model.ranks[n];
    const step = Number(q.get("from_step"));
    if (pathname.endsWith("/rows")) return {
      rows: step <= last_step ? [{run_id:run, rank, attempt, step, grad_norm:rank+3, step_time:rank ? 0.1 : 0.08}] : [],
      stored_through:{attempt, step:last_step}, held:null,
    };
    const descriptor = items[n];
    return { generation, descriptor, id:descriptor.id, rank, history:"resolved", mode:"rows", resolution:"exact",
      complete:true, thinned:false, status:"available", items:[{step:String(step), attempt:String(attempt), status:"available",
        value:{phase:"train", batch_units:{groups:[{n:1}], launch_ref:refs[n]}}}] };
  }
  return {catalog, refs, reports, answer};
}

async function exercise(model, test) {
  const reader = rankReader(run);
  const source = launch(model);
  const original = globalThis.fetch;
  globalThis.fetch = async path => {
    const reply = await source.answer(path);
    return reply instanceof Response ? reply : new Response(JSON.stringify(reply));
  };
  try {
    return await test(pin => reader.load(model, pin, new AbortController().signal), source, reader);
  } finally {
    reader.dispose();
    globalThis.fetch = original;
  }
}

export function judge(model, source) {
  const tolerance = 1e-6;
  const replica = model.status.replica = {v:1, tolerance, training_parts:{}, covers:{},
    made_with:{judge_revision:9, activation_compare:1, columns_not_read:8, duplicate_window:4096,
      numerical_settings:2, batch_plan:1, loss_weighting:1, whole_norms:1, drift_tolerance:tolerance}};
  for (const {rank,report} of model.ranks) {
    source.reports.push({...report, run_id:run, rank, incidents:[], judge_revision:9,
      thresholds:{spike_sustain:3, drift_tolerance:tolerance}});
    replica.training_parts[rank] = 1;
    replica.covers[rank] = [report.attempt,report.last_step];
  }
  return replica;
}

export const tests = {
  async "rank progress separates observer and store, and keeps a known judged prefix only on an ordinary forward tail"() {
    const model = snapshot();
    model.ranks[0].report.last_step = 97;
    model.ranks[0].report.behind = true;
    model.ranks[1].report.behind = true;
    const initial = rankEvidence(model);
    assert.ok(initial.rows.every(row => row.stored === null && row.judged === null));
    const view = await exercise(model, load => load());
    assert.deepEqual(view.rows.map(row => [row.observed, row.stored, row.judged, row.lag]), [[100, 100, 97, null], [104, 104, null, null]]);
    assert.match(view.rows[0].notes.join(" "), /98.*100/);
    assert.match(view.rows[1].notes.join(" "), /history changed/i);
    assert.match(view.summary.join(" "), /21.5 s/);
    model.ranks[0].report.history_changed = true;
    model.status.ranks[1].attempt++;
    assert.deepEqual(rankEvidence(model).rows.map(row => [row.observed, row.judged]), [[100,null],[null,null]]);
  },

  async "rank lag and inspection require matching launch references and rounds even when attempt numbers agree"() {
    const model = snapshot();
    await exercise(model, async (load, source, reader) => {
      const first = await load();
      assert.deepEqual(first.rows.map(row => row.lag), [4,0]);
      const original = first.rows[0].target;
      assert.equal(original.sample.step, "100");
      const mapped = (await load(original)).rows[1].target;
      assert.equal(mapped.origin, original);
      assert.deepEqual(mapped.sample, {step:"100", attempt:"12"});
      assert.equal(mapped.reading, undefined);
      const commits = [];
      const inspect = {current:()=>({pin:original}), begin:()=>new AbortController().signal,
        choose:(action,point) => commits.push([action,point.rank,point.reading])};
      assert.equal(await reader.pin(inspect, mapped), true);
      assert.deepEqual(commits,[["pin",1,4]]);
      source.catalog.items[1].launch_ordinal = 1;
      assert.deepEqual((await load()).rows.map(row => row.lag), [null,null]);
      assert.equal((await load(original)).rows[1].target, undefined);
    });
    model.ranks[1].attempt = model.status.ranks[1].attempt = model.ranks[1].report.attempt = 11;
    await exercise(model, async (load, source) => {
      source.refs[1] = "c".repeat(64);
      assert.deepEqual((await load()).rows.map(row => row.lag), [null,null]);
    });
  },

  async "a late shard, changed settings or missing support revokes the whole norm while local slices remain local"() {
    const model = snapshot([1,0]);
    await exercise(model,async (load, source) => {
      const replica = judge(model,source);
      const measure = {whole:5, by_rank:{0:3,1:4}, slice:true};
      replica.whole_norms = {v:1, groups:[{ranks:[0,1], step:0, params:{w:{grad_norm:measure}}}],
        not_checked:[{step:1, why:"not_yet", ranks:[1]}]};
      const values = async () => (await load()).tables.flatMap(table => table.rows);
      const rows = await values();
      const whole = rows.find(row => row.includes("w"));
      assert.ok(whole.includes(5));
      assert.ok(whole.includes("0 · 3, 1 · 4"));
      assert.ok(rows.some(row => row.includes("not_yet")));
      for (const [record,key,value] of [
        [model.ranks[1].report,"history_changed",true], [model.ranks[1].report,"behind",true],
        [replica.training_parts,"0",2], [source.reports[0],"judge_revision",99],
        [source.reports[0].thresholds,"drift_tolerance",0.1], [replica,"tolerance",0.1],
        [measure,"slice",false], [measure,"by_rank",{0:3}], [replica.whole_norms.groups[0],"ranks",[0,0]],
      ]) {
        const before = record[key];
        record[key] = value;
        assert.ok(!(await values()).some(row => row.includes("w") && row.includes(5)),key);
        record[key] = before;
      }
    });
  },

  async "a partial probe mismatch keeps the absent member separate, unmatched probes and unaffiliated hashes do not compare"() {
    const model = snapshot([2,2]);
    model.status.world_size = 3;
    model.status.missing_ranks = [2];
    await exercise(model, async (load, source) => {
      const replica = judge(model,source);
      const group = [0,1,2];
      const matched = {launch:"round", step:1, group};
      const entry = {...matched, result:"differ", compared:[0,1], missing:[2], can_raise:true};
      const probe = replica.probe = { v:2, steps:{count:2}, compared:{count:1,can_raise:1}, not_compared:{count:1},
        differ:{entries:[entry]}, incidents:[{...matched, kind:"replica_activation_mismatch"}] };
      replica.steps = [{...matched, step:2, coverage:"insufficient", missing:[2]}];
      model.status.ranks_compared = [0,1];
      model.status.duplicate_batches = {step:0, ranks:[0,1], ranks_compared:[0,1], duplicated_steps:1};
      const current = await load();
      assert.deepEqual(current.missing,[2]);
      const rows = current.tables.flatMap(t => t.rows);
      assert.ok(rows.some(r => r.includes("Probe mismatch") && r.includes("0, 1") && r.includes("2")));
      assert.ok(rows.some(r => r.includes("Duplicate batches") && r.includes(0)));
      assert.ok(rows.some(r => r.includes("Insufficient") && r.includes("2")));
      assert.match(current.notes.join(" "), /1 unmatched/);
      probe.differ.entries[0].can_raise = false;
      model.status.ranks_compared = [0];
      assert.ok(!(await load()).tables.some(t => t.rows.some(r => r.includes("Probe mismatch") || r.includes("Duplicate batches"))));
    });
  },

  async "peer timing uses complete positive durations at a shared step and observer progress breaks on rollback"() {
    const model = snapshot([100,100]);
    await exercise(model, async (load, source) => {
      const first = await load();
      assert.ok(first.tables.some(t => t.rows.some(r => r.includes(80) && r.includes(100) && r.includes(20))));
      const original = source.answer;
      source.answer = path => {
        const value = original(path);
        if (value.rows?.length) value.rows[0].step_time = 0;
        return value;
      };
      assert.ok(!(await load()).tables.some(t => t.rows.some(r => r.includes(20))));
      model.status.ranks[1].phase = "eval";
      assert.deepEqual((await load()).rows.map(row => row.lag), [null,null]);
    });
    const point = {attempt:1, step:100, time:5, phase:"train"};
    assert.deepEqual(rankProgress(point,{...point,step:104,time:7}), {steps:4,seconds:2});
    for (const changed of [{step:90},{attempt:0},{time:4},{phase:"eval"}]) {
      assert.equal(rankProgress(point,{...point,step:104,time:7,...changed}),null);
    }
  },

  async "a changed catalog or a cancelled update cannot overwrite the original pin with a same-step replacement"() {
    const model = snapshot([1,1]);
    await exercise(model, async (load, source, reader) => {
      const pin = (await load()).rows[0].target;
      const target = (await load(pin)).rows[1].target;
      const commits = [];
      const inspect = {current:()=>({pin}), begin:()=>new AbortController().signal, choose:(_,v)=>commits.push(v)};
      source.catalog.generation = "c".repeat(32);
      assert.equal(await reader.pin(inspect,target),false);
      assert.deepEqual(commits, []);
      source.catalog.generation = generation;
      const { answer } = source;
      let resume;
      source.answer = path => new Promise(resolve => {resume = () => resolve(answer(path));});
      const work = reader.pin(inspect,target);
      reader.cancel();
      resume();
      assert.equal(await work,undefined);
      assert.deepEqual(commits, []);
      source.answer = answer;
      const expired = await load({...pin, stale:true});
      assert.equal(expired.rows[1].target, undefined);
    });
  },

  async "rank snapshots separate observed progress from held rows, unknown closure and stopped capture"() {
    const model = snapshot();
    model.status.ranks[0].ended = {state:"closed",outcome:"closed"};
    model.status.ranks[1].ended = {state:"closed"};
    const initial = rankEvidence(model);
    assert.match(initial.rows[0].notes.join(" "), /Closed normally/);
    assert.match(initial.rows[1].notes.join(" "), /outcome unknown/);
    model.status.ranks[1].capture_stopped = {step:3};
    await exercise(model, async (load, source) => {
      const {answer} = source;
      source.answer = path => {
        const page = answer(path);
        if (page.rows) page.held = {rows:1, first_step:107, last_step:107};
        return page;
      };
      const state = await load();
      assert.deepEqual(state.rows.map(r => [r.observed,r.stored,r.judged,r.lag]), [[100,100,100,null],[104,104,null,null]]);
      assert.match(state.rows[0].notes.join(" "), /107.*attempt unknown/);
      assert.match(state.rows[1].notes.join(" "), /confirmation at step 3/);
    });
  },

  async "rank evidence guards private phases and shows only supported replica agreement and scoped missing probes"() {
    const model = snapshot([2,2]);
    const raw = "/home/worker/private/job";
    model.status.ranks[0].phase = raw;
    model.status.pauses = {[raw]: {count:1, total_seconds:4, last_seconds:4, max_seconds:4}};
    assert.ok(!JSON.stringify(rankEvidence(model)).includes(raw));
    await exercise(model, async (load, source) => {
      const replica = judge(model, source);
      const group = [0,1];
      replica.steps = [{ launch:"one", group, step:0, coverage:"complete", fingerprints:"agree" }];
      const agreed = async () => (await load()).tables.some(t => t.rows.some(r => r.includes("Fingerprints agree")));
      assert.equal(await agreed(),true);
      replica.columns_not_read = {1:{extra_json:{}}};
      assert.equal(await agreed(),false);
      delete replica.columns_not_read;
      replica.steps[0].missing = [1,1];
      assert.equal(await agreed(),false);
    });
  },

  "a selected rank beyond page one can still be inspected within the bounded window"() {
    const model = snapshot(Array(202).fill(9));
    model.status.world_size = 202;
    const listed = rankWindow(model, 100, {rank:5}).map(row => row.rank);
    assert.equal(listed.length,100);
    assert.ok(listed.includes(100) && listed.includes(5) && listed.includes(201));
    assert.ok(!listed.includes(0));
  },

  async "a superseding report with an unchanged step revokes peer proof until matching reports arrive"() {
    const model = snapshot([0,0]);
    await exercise(model,async (load,source) => {
      judge(model, source);
      const first = await load();
      assert.match(first.summary.join(" "), /ledger/i);
      source.reports[0].training_parts++;
      const changed = await load();
      assert.ok(changed.pending);
      assert.equal(changed.rows[0].judged,null);
      assert.equal(changed.rows[0].target,undefined);
      assert.equal(changed.rows[1].lag,null);
    });
  },

  async "only aligned stored updates can be pinned when a launch grows, loses a rank or changes phase"() {
    const model = snapshot([0,0]);
    await exercise(model,async (load,source) => {
      const first = await load();
      const pin = first.rows[0].target;
      const original = source.answer;
      source.answer = path => {
        const value = original(path);
        if (value.rows?.[0]?.rank === 1) value.stored_through.attempt = 900;
        return value;
      };
      model.status.world_size = 4;
      model.status.missing_ranks = [2,3];
      const replacement = await load(pin);
      assert.deepEqual(replacement.missing,[2,3]);
      assert.ok(replacement.rows.every(row => !row.target && row.lag === null));
      source.answer = original;
      source.catalog.scan_complete = false;
      assert.ok((await load(pin)).rows.every(row => !row.target && row.lag === null));
      source.catalog.scan_complete = true;
      model.old = true;
      assert.ok((await load()).rows.every(row => !row.target && row.lag === null));
    });
  },

  async "a malformed comparison and an unverified peer never clear a completed local rank"() {
    const model = snapshot([0,0]);
    await exercise(model,async (load,source) => {
      const replica = judge(model,source);
      replica.made_with = "bad";
      replica.whole_norms = { v:1, groups:[], not_checked:[] };
      const first = await load();
      assert.deepEqual(first.rows.map(row => row.judged),[0,0]);
      assert.match(first.notes.join(" "), /comparisons unavailable/);
    });
  },

  async "a launch stamped only on the second training boundary still proves later steps of that attempt"() {
    const model = snapshot([3,4]);
    await exercise(model, async (load,source) => {
      const {answer} = source;
      let world = 2;
      source.answer = path => {
        const page = answer(path);
        if (page.mode !== "rows") return page;
        const item = page.items[0];
        const stamp = item.value.batch_units.launch_ref;
        item.value = {batch_units:{groups:[]}};
        if (!path.includes("from_step=")) {
          page.items = [0,1,2,3].map(step => ({...item, step:String(step), value:{
            ...(step === 0 && {batch_plan:{world_size:world}}),
            batch_units:{groups:[], ...(step === 1 && {launch_ref:stamp})},
          }}));
        }
        return page;
      };
      const first = await load();
      assert.deepEqual(first.rows.map(row => row.lag), [1,0]);
      assert.equal((await load(first.rows[0].target)).rows[1].target.sample.step,"3");
      world = 4;
      assert.deepEqual((await load()).rows.map(row => row.lag), [null,null]);
    });
  },

  async "storage and judgment wait for a matching stored tip even when the observer saw held rows"() {
    const model = snapshot([4,5]);
    model.ranks[0].report.last_step = 1;
    model.status.ranks[0].ended = {state:"closed", outcome:"closed"};
    await exercise(model, async (load, source) => {
      const {answer} = source;
      let tip = null;
      source.answer = path => path.includes("/0/rows") ? {rows:[], stored_through:tip,
        held:{rows:5,first_step:0,last_step:4}} : answer(path);
      for (tip of [null,{attempt:90,step:4}]) {
        const view = await load();
        const row = view.rows[0];
        assert.deepEqual([row.observed,row.stored,row.judged,row.target,row.lag],[4,null,null,undefined,null]);
        assert.match(row.notes.join(" "),/Held through 4/);
        assert.match(row.notes.join(" "),/Closed normally/);
        assert.doesNotMatch(row.notes.join(" "),/Unjudged/);
        assert.ok(view.pending);
      }
      tip = {attempt:11, step:2};
      const state = await load();
      assert.deepEqual([state.rows[0].stored,state.rows[0].judged],[2,1]);
      assert.match(state.rows[0].notes.join(" "), /Unjudged step 2/);
      assert.equal(state.rows[1].lag,null);
    });
  },

  "startup membership uses the declared denominator and separates unseen from explicitly missing peers"() {
    const model = snapshot([4,4,4]);
    model.status.world_size = 6;
    model.ranks[2].rank = model.status.ranks[2].rank = 3;
    const startup = rankEvidence(model);
    assert.deepEqual(startup.unobserved,[2,4,5]);
    assert.deepEqual(startup.missing,[]);
    assert.match(rankHeadline(model),/3 of 6/);
    model.status.missing_ranks = [2,4,5];
    assert.deepEqual(rankEvidence(model).missing,[2,4,5]);
    assert.deepEqual(rankEvidence(model).unobserved,[]);
    model.status.world_size = Number.MAX_SAFE_INTEGER;
    assert.ok(rankEvidence(model).unobserved.length <= 100);
    delete model.status.missing_ranks;
    assert.match(rankHeadline(model), /unverified/i);
  },

  "rank progress distinguishes the first observed job step from a startup placeholder"() {
    const model = snapshot([null]);
    model.status.missing_ranks = [1];
    model.status.incidents = [{ kind: "rank_silent", step: 0, newest_step: 0, ranks: [], missing_ranks: [1] }];
    const notes = () => rankEvidence(model).notes.join(" ");
    assert.doesNotMatch(notes(), /step 0/i);
    model.status.ranks[0].last_step = 0;
    assert.match(notes(), /job step 0/i);
    model.status.ranks[0].attempt_without_steps = true;
    assert.doesNotMatch(notes(), /step 0/i);
  },

  "watchdog thresholds are per rank and custom phase names never become display text"() {
    const model = snapshot();
    const names = ["host=worker-7", "data/train.jsonl"];
    Object.assign(model.status.ranks[0], {phase:names[0], silence_threshold_seconds:2000, critical_after_seconds:6000});
    model.status.ranks[1].phase = names[1];
    model.status.pauses = Object.fromEntries(names.map(name => [name,{count:1,last_seconds:5,max_seconds:5,total_seconds:5}]));
    const value = rankEvidence(model);
    for (const name of names) assert.ok(!JSON.stringify(value).includes(name));
    const limits = value.tables.flatMap(t=>t.rows).find(row => row.includes("2000 s"));
    assert.ok(limits?.includes("6000 s") && limits.includes(0));
    assert.ok(!value.tables.flatMap(t=>t.rows).some(row => row[0] === 1 && row.includes("2000 s")));
  },

  async "a verified rank switch links to the target local curve and can switch back without relaxing ownership"() {
    const model = snapshot([0,0]);
    const { inspectedHere } = await import("../../ui/js/logic/selection.js");
    const { trainingMatches } = await import("../../ui/js/logic/training.js");
    await exercise(model, async (load, source, reader) => {
      const original = (await load()).rows[0].target;
      const mapped = (await load(original)).rows[1].target;
      let pin = original;
      await reader.pin({current:()=>({pin}), begin:()=>new AbortController().signal, choose:(_,p)=>{pin=p;}},mapped);
      const local = {run, rank:1, generation, history:"resolved", sample:{step:"0",attempt:"12"}};
      assert.equal(inspectedHere({pin},local),pin);
      assert.equal(trainingMatches(pin,local),true);
      for (const change of [{launch:"wrong"},{generation:"wrong"},{group:"wrong"},{rank:0},{sample:{step:"0",attempt:"11"}}]) {
        assert.equal(inspectedHere({pin},{...local,...change}),null);
        assert.equal(trainingMatches(pin,{...local,...change}),false);
      }
      assert.equal((await load(pin)).rows[0].target.origin,pin);
      source.refs.fill("d".repeat(64));
      assert.equal((await load(pin)).rows[0].target,undefined);
    });
  },

  async "a judge may list twenty mismatches but keep five comparisons or only a first incident stub"() {
    const model = snapshot([59,59]);
    await exercise(model,async (load, source) => {
      const replica = judge(model,source);
      const incidents = Array.from({length:20},(_,step) => ({kind:"replica_activation_mismatch",step,group:[0,1],launch:"round",
        numbers:{block:{0:{},1:{}}}}));
      const entries = incidents.slice(0,5).map(({step,group,launch}) => ({step,group,launch,result:"differ",can_raise:true,compared:[0,1]}));
      const probe = replica.probe = {v:2,steps:{count:60},compared:{count:60,can_raise:60}, incidents, incidents_total:60,
        differ:{count:60,entries}};
      const matches = async () => (await load()).tables.flatMap(t=>t.rows).filter(r=>r.includes("Probe mismatch"));
      const rows = await matches();
      assert.equal(rows.length,20);
      assert.equal(rows[19][2],"0, 1");
      assert.match(rows[19][4], /omitted/i);
      assert.match((await load()).notes.join(" "),/20 of 60/);
      entries[1].observed = [0,2];
      assert.ok(!(await matches()).some(row=>row[1] === 1));
      entries[0].can_raise = false;
      assert.equal((await matches()).some(r => r[1] === 0),false);
      probe.differ.entries = [];
      probe.incidents = [{...incidents[0], numbers:undefined}];
      assert.equal((await matches())[0][2],"—");
      replica.probe = {v:2,not_sent:"over_cap",incidents:[{kind:"replica_activation_mismatch", step:0}],incidents_total:20};
      assert.equal((await matches())[0][2],"—");
      model.ranks[0].report.history_changed = true;
      assert.equal((await matches()).length,0);
    });
  },

  async "anonymous replies and abandoned jobs do not start a final wait"() {
    const model = snapshot([1]);
    await exercise(model,async (load, source) => {
      source.answer = () => ({rows:[{step:1}],stored_through:{step:1,attempt:11},held:null});
      assert.equal((await load()).pending,false);
      source.answer = () => ({rows:[],stored_through:null,held:{last_step:1,rows:1}});
      model.status.abandoned = true;
      assert.equal((await load()).pending,false);
      model.status.abandoned = false;
      model.status.summary = "server_stopped";
      assert.equal((await load()).pending,false);
    });
  },

  async "busy store and report reads keep only compatible dated details until recovery"() {
    const model = snapshot([1,1]);
    await exercise(model,async (load, source, reader) => {
      const replica = judge(model, source);
      replica.steps = [{ launch:"one", group:[0,1], step:0, coverage:"complete", fingerprints:"agree" }];
      const agreed = view => view.tables.some(t => t.rows.some(r=>r.includes("Fingerprints agree")));
      const {answer} = source;
      model.status.restart = [{rank:0, age_seconds:1, since_change_seconds:1}];
      for (const part of ["/0/rows","/1/report"]) {
        const previous = await load();
        assert.ok(agreed(previous));
        source.answer = path => path.includes(part)
          ? new Response(JSON.stringify({error:{code:"busy"}}),{status:503,headers:{"Retry-After":"7"}})
          : answer(path);
        model.status.restart[0].age_seconds += 5;
        model.status.restart[0].since_change_seconds += 5;
        model.status.written_at_ms += 5000;
        model.status.ranks[0].heartbeat_age_seconds = 3;
        const stale = await load();
        assert.equal(stale.failure?.retryAfter,7000);
        assert.ok(stale.staleAt <= Date.now() && agreed(stale));
        assert.ok(stale.rows.every(row=>!row.target && row.lag === null));
        assert.equal(await reader.pin({current:()=>({})},previous.rows[0].target),undefined);
        model.ranks[0].report.training_parts++;
        const changed = await load();
        assert.equal(changed.staleAt,undefined);
        assert.ok(!agreed(changed));
        model.ranks[0].report.training_parts--;
        source.answer = answer;
        const fresh = await load();
        assert.ok(agreed(fresh) && fresh.rows[1].target && !fresh.staleAt && !fresh.failure);
      }
    });
  },

  async "all loaded rank pages support a comparison and a late part on page one revokes it"() {
    const model = snapshot(Array(101).fill(1));
    model.status.world_size = 101;
    await exercise(model,async (load, source) => {
      source.catalog.items = [];
      const replica = judge(model, source);
      replica.steps = [{launch:"round",group:[0,100], step:1, coverage:"complete", fingerprints:"agree"}];
      const agreed = view => view.tables.some(t => t.rows.some(r=>r.includes("Fingerprints agree")));
      const {answer} = source;
      let outstanding = 0, maximum = 0;
      source.answer = async path => {
        maximum = Math.max(maximum, ++outstanding);
        await Promise.resolve();
        outstanding--;
        return answer(path);
      };
      const last = model.ranks.pop();
      model.token = "second";
      assert.ok(!agreed(await load()));
      model.ranks.push(last);
      model.token = null;
      const current = await load();
      assert.ok(agreed(current));
      assert.ok(current.rows.every(row => row.stored === 1));
      assert.ok(maximum <= 3);
      source.reports[0].training_parts++;
      assert.ok(!agreed(await load()));
    });
  },

  async "retired rank buttons are inert during replacement and after their page closes"() {
    const model = snapshot([1,1]);
    await exercise(model,async (load, source, reader) => {
      const target = (await load()).rows[0].target;
      const commits = [];
      const inspect = {current:()=>({}),begin:()=>new AbortController().signal,choose:(_,value)=>commits.push(value)};
      const owner = new AbortController();
      const replacing = reader.load(model,null,owner.signal);
      assert.equal(await reader.pin(inspect,target),undefined);
      const latest = await replacing;
      const pin = reader.pin(inspect,latest.rows[0].target);
      owner.abort();
      assert.equal(await pin,undefined);
      assert.deepEqual(commits,[]);
    });
  },

  async "held-only stores can lack the requested columns and recover a confirmed tip after flush"() {
    const model = snapshot([4]);
    await exercise(model,async (load, source) => {
      const {answer} = source;
      source.answer = path => path.includes("columns=")
        ? new Response(JSON.stringify({error:{code:"unknown_column"}}),{status:400})
        : {rows:[], stored_through:null, held:{rows:5,first_step:0,last_step:4}};
      const held = await load();
      assert.ok(held.pending && !held.failure && held.rows[0].stored === null);
      assert.match(held.rows[0].notes.join(" "),/Held through 4/);
      source.answer = answer;
      const current = await load();
      assert.ok(!current.pending && current.rows[0].stored === 4);
    });
  },

  async "a changed page-one reply and a later busy report cannot resurrect revoked comparisons"() {
    const model = snapshot([1,1]);
    await exercise(model,async (load, source) => {
      const replica = judge(model,source);
      replica.steps = [{ launch:"one", group:[0,1], step:0, coverage:"complete", fingerprints:"agree" }];
      const {answer} = source;
      const previous = await load();
      assert.ok(previous.tables.some(t=>t.rows.some(r=>r.includes("Fingerprints agree"))));
      source.reports[0].training_parts++;
      source.answer = path => path.endsWith("/1/report") ?
        new Response(JSON.stringify({error:{code:"busy"}}),{status:503}) : answer(path);
      const changed = await load();
      assert.ok(changed.failure && !changed.staleAt);
      assert.ok(!changed.tables.some(t=>t.rows.some(r=>r.includes("Fingerprints agree"))));
    });
  },

  async "rank details respect shared cache eviction even if the next read is busy"() {
    const {decodedCache} = await import("../../ui/js/api.js");
    const cache = decodedCache();
    const model = snapshot([1]);
    await exercise(model,async (load,source) => {
      await load();
      try {
        cache.set("occupied","a".repeat(16 * 1024 * 1024 - 100));
        source.answer = () => new Response(JSON.stringify({error:{code:"busy"}}),{status:503});
        assert.equal((await load()).staleAt,undefined);
      } finally {
        cache.clear();
      }
    });
  },

  async "a stopped rank headline confirms storage independently of the observer and the stop step"() {
    const model = snapshot([4]);
    model.status.world_size = 1;
    model.status.summary = model.ranks[0].state = model.status.ranks[0].state = "capture_stopped";
    model.status.ranks[0].capture_stopped = {step:0};
    assert.doesNotMatch(rankHeadline(model), /last stored/);
    assert.match(rankHeadline(model), /after step 0/);
    await exercise(model,async (load,source) => {
      source.answer = () => ({rows:[], stored_through:null, held:{rows:5,first_step:0,last_step:4}});
      const held = await load();
      assert.doesNotMatch(held.headline,/last stored/);
      assert.match(held.headline,/after step 0/);
      source.answer = () => ({rows:[],stored_through:{attempt:11,step:2},held:{rows:2,first_step:3,last_step:4}});
      const stored = await load();
      assert.equal(stored.rows[0].stored,2);
      assert.match(stored.headline,/after step 0 \(last stored step 2\)/);
      source.answer = () => new Response("",{status:503});
      const failed = await load();
      assert.match(failed.headline,/after step 0/);
      assert.doesNotMatch(failed.headline,/last stored/);
    });
    model.ranks = [];
    model.token = "later";
    assert.doesNotMatch(rankHeadline(model), /last stored/);
  },

  async "a retained file cannot close an unobserved or explicitly missing slot of the next job"() {
    const model = snapshot([9,9]);
    model.status.ranks.pop();
    model.ranks[0].state = model.status.ranks[0].state = "finished";
    model.ranks[1].state = null;
    await exercise(model,async (load,source) => {
      judge(model,source);
      const early = await load();
      assert.match(early.headline,/1 of 2 ranks observed/);
      assert.equal(early.rows[1].stateLabel,"Not observed yet");
      assert.deepEqual(early.unobserved,[]);
      model.status.summary = "degraded";
      model.status.missing_ranks = [1];
      const settled = await load();
      assert.match(settled.headline,/1 of 2 ranks finished.*rank 1 never connected/);
      assert.equal(settled.rows[1].stateLabel,"Not connected");
      assert.deepEqual(settled.missing,[]);
      for (const view of [early,settled]) {
        const row = view.rows[1];
        assert.deepEqual([row.stored,row.judged,row.observed,row.target,row.lag],[null,null,null,undefined,null]);
        assert.match(row.notes.join(" "), /attempt 12.*9/);
        assert.equal(view.pending,false);
      }
    });
  },

  async "previous job liveness retires current evidence despite identical step and report stamps"() {
    const model = snapshot([9,9]);
    const {rankReadKey} = await import("../../ui/js/rank-data.js");
    const {rankJudgeInputs} = await import("../../ui/js/logic/rank-evidence.js");
    await exercise(model,async (load,source) => {
      const replica = judge(model,source);
      replica.steps = [{launch:"one",group:[0,1],step:9,coverage:"complete",fingerprints:"agree"}];
      const agrees = view => view.tables.some(t => t.rows.some(row=>row.includes("Fingerprints agree")));
      model.ranks[1].state = model.status.ranks[1].state = "reconnecting";
      model.status.ranks[1].heartbeat_age_seconds = 4;
      model.status.restart = [{rank:1,age_seconds:3}];
      const initial = await load();
      assert.ok(agrees(initial) && initial.rows[1].target);
      const before = rankReadKey(model);
      model.status.restart[0].age_seconds++;
      assert.equal(rankReadKey(model),before);
      model.status.restart[0].previous_job = true;
      assert.notEqual(rankReadKey(model),before);
      const {answer} = source;
      source.answer = () => new Response("",{status:503});
      assert.equal((await load()).staleAt,undefined);
      source.answer = answer;
      for (const state of ["reconnecting","lost"]) {
        model.ranks[1].state = model.status.ranks[1].state = state;
        const prior = await load(initial.rows[0].target);
        const row = prior.rows[1];
        assert.match(prior.headline,/1 of 2 ranks observed/);
        assert.match(row.notes.join(" "),new RegExp("previous job.*"+state,"i"));
        assert.equal(row.heardAt,model.status.written_at_ms - 4000);
        assert.deepEqual([row.observed,row.stored,row.judged,row.lag,row.target],[null,null,null,null,undefined]);
        assert.ok(!prior.pending && !agrees(prior));
        assert.ok(rankJudgeInputs(model,prior).every(rank=>rank.rank!==1 || rank.last_step == null && rank.report == null));
      }
      model.ranks[1].state = model.status.ranks[1].state = "active";
      delete model.status.restart[0].previous_job;
      const joined = await load();
      assert.ok(agrees(joined) && joined.rows[1].target);
    });
  },

  async "optional training columns narrow at the same step through peer switching and pin commit"() {
    for (const last of [0,9]) for (const columns of [["grad_norm"],["step_time"],[],["grad_norm","step_time"]]) {
      const model = snapshot([last,last+1]);
      await exercise(model,async (load,source,reader) => {
        const {answer} = source;
        const steps = [];
        source.answer = path => {
          if (!path.includes("/rows?")) return answer(path);
          const q = new URL(path,"http://localhost/").searchParams;
          steps.push([q.get("from_step"),q.get("to_step")]);
          const requested = q.get("columns")?.split(",") ?? [];
          if (requested.some(name=>!columns.includes(name))) {
            return new Response(JSON.stringify({error:{code:"unknown_column"}}),{status:400});
          }
          const value = answer(path);
          for (const name of ["grad_norm","step_time"]) if (!requested.includes(name)) delete value.rows[0][name];
          return value;
        };
        const first = await load();
        assert.ok(first.rows[0].target);
        const local = first.tables.find(table => table.title.includes("Local gradients"));
        if (columns.length) assert.deepEqual(local?.rows[0],[0,last,columns.includes("grad_norm")?3:"—",columns.includes("step_time")?80:"—"]);
        let pin;
        const inspect = {current:()=>({pin}),begin:()=>new AbortController().signal,choose:(_,point)=>{pin=point;}};
        assert.equal(await reader.pin(inspect,first.rows[0].target),true);
        assert.equal(pin.reading,columns.includes("grad_norm")?3:null);
        const next = (await load(pin)).rows[1].target;
        assert.equal(next.sample.step,String(last));
        assert.equal(await reader.pin(inspect,next),true);
        assert.equal(pin.reading,columns.includes("grad_norm")?4:null);
        assert.equal(pin.rank,1);
        assert.ok(steps.every(([from,to])=>(from===String(last)||from===String(last+1)) && Number(to)===Number(from)+1));
      });
    }
  },

  async "optional column fallback stops on refusal or cancellation and rejects a changed peer attempt"() {
    const model = snapshot([9,10]);
    await exercise(model,async (load,source,reader) => {
      const {answer} = source;
      let calls = 0;
      let mode = "grad";
      source.answer = path => {
        if (!path.includes("/rows?")) return answer(path);
        calls++;
        if (path.includes("step_time")) {
          if (mode === "cancel") reader.cancel();
          return new Response(JSON.stringify({error:{code:"unknown_column"}}),{status:400});
        }
        if (mode === "busy") return new Response(JSON.stringify({error:{code:"busy"}}),{status:503});
        if (mode === "refuse") return new Response(JSON.stringify({error:{code:"bad_parameter"}}),{status:400});
        const reply = answer(path);
        if (mode === "replace") reply.rows[0].attempt++;
        return reply;
      };
      const pin = (await load()).rows[0].target;
      const target = (await load(pin)).rows[1].target;
      const inspect = {current:()=>({pin}),begin:()=>new AbortController().signal,choose:()=>assert.fail("superseded peer")};
      mode = "replace";
      assert.equal(await reader.pin(inspect,target),false);
      calls = 0;
      mode = "refuse";
      assert.equal(await reader.pin(inspect,target),false);
      assert.equal(calls,2);
      calls = 0;
      mode = "cancel";
      assert.equal(await reader.pin(inspect,target),undefined);
      assert.equal(calls,1);
      mode = "busy";
      assert.equal((await load()).failure.status,503);
    });
  },

  async "a recorded stop stays independent of another slot still awaiting its first observation"() {
    const model = snapshot([4]);
    model.status.summary = "degraded";
    model.ranks[0].state = model.status.ranks[0].state = "capture_stopped";
    model.status.ranks[0].capture_stopped = {step:0};
    const before = rankEvidence(model);
    assert.match(before.headline,/1 of 2 ranks observed/);
    assert.match(before.headline,/after step 0/);
    assert.doesNotMatch(before.headline,/last stored/);
    const after = await exercise(model,load=>load());
    assert.match(after.headline,/after step 0 \(last stored step 4\)/);
  },

  async "retired rank progress cannot bridge a previous job with the same attempt and newer steps"() {
    const model = snapshot([4,4]);
    await exercise(model,async (load,source) => {
      await load();
      model.status = {...model.status,restart:[{rank:1,previous_job:true}]};
      const retired = await load();
      assert.ok(!retired.rows[1].current && !retired.rows[1].target);
      model.status = {...model.status,restart:[]};
      model.ranks[1].last_step = model.status.ranks[1].last_step = 8;
      const next = await load();
      assert.equal(next.rows[1].stored,8);
      assert.ok(!next.tables.some(t=>t.title.includes("Observed progress")));
      const {answer} = source;
      model.status = {...model.status,restart:[{rank:1,previous_job:true}]};
      source.answer = () => new Response("",{status:503});
      assert.ok((await load()).failure);
      model.status = {...model.status,restart:[]};
      model.ranks[1].last_step = model.status.ranks[1].last_step = 11;
      source.answer = answer;
      assert.ok(!(await load()).tables.some(t=>t.title.includes("Observed progress")));
    });
  },

  async "an undated watcher cannot confirm a listed attempt through a same-numbered stored step"() {
    const model = snapshot([4]);
    model.status.world_size = 1;
    delete model.status.ranks[0].attempt;
    const state = await exercise(model,load=>load());
    const row = state.rows[0];
    assert.deepEqual([row.observed,row.stored,row.judged,row.lag,row.target],[null,null,null,null,undefined]);
    assert.ok(!state.pending);
  },
};
