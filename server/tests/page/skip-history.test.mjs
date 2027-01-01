import assert from "node:assert/strict";
import { skipHistory } from "../../ui/js/logic/skip-history.js";
import { BUSY, onOpenPage, runAnswers } from "./open-page.mjs";
import { incidentKey } from "../../ui/js/logic.js";

const item = { kind: "loss_scale_trouble", reason: "skips", rank: 0, attempt: 1, step: 22, grad_scale: 32 };
const names = ["boundary", "step_skipped", "grad_scale"];
const descriptors = names.map((name, index) => ({ rank: 0, attempt: "1", id: String(index + 1).repeat(64), version: 1,
  reader: "record", source: "record", family: "training", attachment: "training", entity: null, name,
  kind: index ? "scalar" : "summary", complete: true, omitted: 0, status: "available" }));
const catalog = { items: descriptors, generation: "a".repeat(32), scan_complete: true, scan_in_progress: false, missing_ranges: [], missing_omitted: 0 };
function history() {
  return descriptors.map(descriptor => ({
    descriptor, id: descriptor.id, rank: 0, generation: catalog.generation, history: "resolved", resolution: "exact", mode: "rows",
    requested: { from_step: "0", to_step: "55" }, status: "available", complete: true, thinned: false, missing_ranges: [], missing_omitted: 0,
    projection_omitted: 0, omitted: 0,
    items: Array.from({ length: 12 }, (_, index) => ({
      step: String(12 + index), attempt: "1", status: "available", displaced: false, seq: null, ordinal: null,
      ...descriptor.name === "boundary" ? { value: {} } : descriptor.name === "grad_scale" ? { value: 32768 / 2 ** index }
        : { value: true, update: { step_skipped_by: index === 4 ? "caller" : "scaler" } },
    })),
  }));
}

export const tests = {
  "the scale window preserves a caller skip within distinct scaler observations and the later skips"() {
    const result = skipHistory(item, catalog, history());
    assert.deepEqual(result.rows[0], ["12", "skipped", "scaler", "32768"]);
    assert.deepEqual(result.rows[4], ["16", "skipped", "caller", "2048"]);
    assert.deepEqual(result.rows.at(-1), ["23", "skipped", "scaler", "16"]);
  },
};

tests["the recorded sequence withholds disputed updates and separates unmeasured scale and reporter"] = () => {
  const pages = history();
  for (const changes of [{ generation: "wrong" }, { rank: 3 }, { history: "historical" }, { complete: false, missing_omitted: 1 },
    { descriptor: { ...descriptors[0], attempt: "2" } }, { requested: { from_step: "1", to_step: "55" } },
    { items: [{ ...pages[0].items[10], status: "unavailable" }, pages[0].items[10]] },
    { items: [{ ...pages[0].items[10], attempt: "2" }] }, { items: [...pages[0].items, pages[0].items[1]] }]) {
    assert.equal(skipHistory(item, catalog, [{ ...pages[0], ...changes }, ...pages.slice(1)]), null);
  }
  assert.equal(skipHistory({ ...item, grad_scale: 8 }, catalog, pages), null);
  assert.equal(skipHistory({ ...item, attempt: null }, catalog, pages), null);
  assert.equal(skipHistory(item, { ...catalog, items: [...descriptors, descriptors[0]] }, pages), null);
  assert.equal(skipHistory(item, catalog, pages.slice(1)), null);
  assert.equal(skipHistory(item, { ...catalog, restarted: true }, pages), null);
  assert.equal(skipHistory(item, { ...catalog, items: [{ ...descriptors[0], complete: false }, ...descriptors.slice(1)] }, pages), null);
  pages[1].items[4].update = { unreadable: true };
  const limited = skipHistory(item, catalog, pages.slice(0, 2));
  assert.deepEqual(limited.rows[4], ["16", "unknown", "Unknown", "Unavailable"]);
  assert.equal(limited.partial, true);
};

tests["a busy scale history retains the dated sequence and retries after the owner recovers"] = onOpenPage(async page => {
  const run = "scale-failure";
  const answer = runAnswers(run, { incidents: [item], last: 29, report: { run_id: run, judge_revision: 8 } });
  let failed = "";
  const packets = history();
  page.serve(path => {
    if (failed && path.includes(failed)) return BUSY;
    if (path.includes("/measurements?")) return catalog;
    if (path.includes("/measurements/read?")) return packets.find(p => path.includes(p.id));
    return answer(path);
  });
  const { main, shell } = await page.open({ view: "incident", run, key: incidentKey(item) }, { polls: false });
  await new Promise(setImmediate);
  const table = main.querySelector(".skip-history");
  assert.ok(table);
  assert.match(table.textContent, /16skippedcaller2048/);
  const timers = page.hold();
  for (const refused of ["/report", "/measurements?", "/measurements/read?"]) {
    failed = "/" + run;
    await shell.refresh();
    failed = refused;
    await shell.refresh();
    await new Promise(setImmediate);
    assert.match(table.textContent, /Last known.*UTC/);
    assert.match(table.textContent, /16skippedcaller2048/);
    failed = "";
    await timers.fire();
    await new Promise(setImmediate);
    assert.doesNotMatch(table.textContent, /Last known/);
    assert.match(table.textContent, /16skippedcaller2048/);
  }
});

tests["the scale window reads later catalog pages but drops a changed generation"] = onOpenPage(async page => {
  for (const changed of [false, true]) {
    const run = "scale-page-" + changed;
    const answer = runAnswers(run, { incidents: [item], last: 29, report: { run_id: run, judge_revision: 8 } });
    const packets = history();
    const calls = page.serve(path => {
      if (path.includes("page_token=")) return { ...catalog, items: descriptors.slice(1), generation: changed ? "b".repeat(32) : catalog.generation };
      if (path.includes("/measurements?")) return { ...catalog, items: descriptors.slice(0, 1), next_page_token: "next" };
      if (path.includes("/measurements/read?")) return packets.find(p => path.includes(p.id));
      return answer(path);
    });
    const { main } = await page.open({ view: "incident", run, key: incidentKey(item) }, { polls: false });
    await new Promise(setImmediate);
    assert.ok(calls.some(path => path.includes("page_token=next")));
    assert.equal(main.querySelector(".skip-history").textContent.includes("16skippedcaller2048"), !changed);
    if (changed) assert.ok(!calls.some(path => path.includes("/measurements/read?")));
  }
});

tests["a changed scale catalog discards its rows before the internal restart or scan hits a busy reader"] = onOpenPage(async page => {
  for (const scan of [false, true]) {
    const run = "scale-restart-" + scan;
    const answer = runAnswers(run, { incidents: [item], last: 29, report: { run_id: run, judge_revision: 8 } });
    const packets = history();
    let stale = false, calls = 0;
    const records = [];
    page.serve(path => {
      if (stale && path.endsWith("/" + run)) return BUSY;
      if (path.includes("/measurements?")) {
        if (!calls) return catalog;
        if (calls++ === 1) return scan ? { ...catalog, generation: "b".repeat(32), scan_in_progress: true,
          scan_complete: false, next_page_token: "next", items: [] } : { status: 409, body: { error: { code: "view_changed" } } };
        records.push(table.textContent);
        return BUSY;
      }
      if (path.includes("/measurements/read?")) return packets.find(p => path.includes(p.id));
      return answer(path);
    });
    const { main, shell } = await page.open({ view: "incident", run, key: incidentKey(item) }, { polls: false });
    await new Promise(setImmediate);
    const table = main.querySelector(".skip-history");
    assert.match(table.textContent, /16skippedcaller2048/);
    const timers = page.hold();
    stale = true;
    await shell.refresh();
    stale = false;
    calls = 1;
    await shell.refresh();
    await new Promise(setImmediate);
    assert.equal(records.length, 1);
    assert.doesNotMatch(records[0] + table.textContent, /16skippedcaller2048|Last known/);
    assert.match(table.textContent, /Retrying/);
    calls = 0;
    await timers.fire();
    await new Promise(setImmediate);
    assert.match(table.textContent, /16skippedcaller2048/);
  }
});

tests["a live skip window uses the complete decision instead of its provisional native annotation"] = onOpenPage(async page => {
  const run="shared-skip", packets=history();
  const answer=runAnswers(run,{incidents:[item],last:29,report:{run_id:run,judge_revision:8}});
  for(const packet of packets) packet.descriptor={...packet.descriptor,version:null};
  const items=packets[1].items.map((row,i)=>{
    row.derived={application:"unknown",reason:"needs_groups"};
    return {kind:"derived",type:"optimizer",status:i===4?"partial":"available",reason:i===4?"conflict":null,
      step:row.step,rank:0,attempt:"1",ordinal:null,
      value:i===4?{application:"unknown"}:{application:"skipped",reporter:"scaler"}};
  });
  const calls=page.serve(path=>{
    if(path.includes("/measurements?"))return {...catalog,calculation_reads:true,items:packets.map(p=>p.descriptor)};
    if(path.includes("calculation=optimizer"))return {generation:catalog.generation,calculation:"optimizer",
      status:"available",reason:null,items,rank:0,attempt:null,history:"resolved",
      missing_ranges:[],missing_omitted:0,complete:false,next_page_token:null};
    if(path.includes("/measurements/read?"))return packets.find(p=>path.includes(p.id));
    return answer(path);
  });
  const {main}=await page.open({view:"incident",run,key:incidentKey(item)},{polls:false});
  await new Promise(setImmediate);
  const order=calls.find(path=>path.includes("calculation=optimizer"));
  const q=new URL(order,"http://test").searchParams;
  assert.deepEqual(["rank","from_step","to_step"].map(k=>q.get(k)),["0","0","55"]);
  const body=main.querySelector(".skip-history tbody");
  assert.equal(body.children.length,12);
  assert.equal(body.children[4].children[1].textContent,"unknown");
  assert.equal(body.children[4].children[3].textContent,"2048");
  assert.equal(body.children[10].children[1].textContent,"skipped");
});
