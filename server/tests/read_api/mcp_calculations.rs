use super::*;

fn row(step: i64, entries: Value) -> Value {
    let mut row = training(7, step, 2.);
    row["measurements"] = json!({"version":1,"entries":entries,"omissions":[],"overflow":0});
    row
}
fn open(rows: &[Value]) -> (Pipe, Value) {
    let mut pipe = capture();
    upload(&mut pipe, rows);
    let mut args = json!({"calculations":true,"fragments":true});
    let mut page = pipe.call(LIST, args.clone());
    while page["scan_in_progress"] == true {
        args["page_token"] = page["next_page_token"].clone();
        page = pipe.call(LIST, args.clone());
    }
    assert_eq!(page["calculations"], true);
    assert_eq!(page["items"].as_array().unwrap().len(), 11);
    (pipe, page)
}
fn get_calc(page: &Value, name: &str) -> Value {
    json!({"calculation":name,"generation":page["generation"],"fragments":true})
}

#[test]
fn calculations_bind_the_family_snapshot_and_scope_through_a_single_use_scan() {
    let mut rows = Vec::new();
    for i in 0..12 {
        let mut r = training(i + 1, i, 1.);
        r["step_skipped"] = json!(i % 2 == 0);
        rows.push(r);
    }
    let (mut pipe, page) = open(&rows);
    let listing = pipe.call(
        LIST,
        json!({"calculations":true,"fragments":true,"q":"skip","rank":0,"attempt":1}),
    );
    assert_eq!(listing["items"].as_array().unwrap().len(), 1);
    assert_eq!(listing["items"][0]["id"], "optimizer");
    let mut q = get_calc(&page, "optimizer");
    q["limit"] = json!(2);
    let mut answer = pipe.call(GET, q.clone());
    assert_eq!(answer["status"], "scanning");
    let mut steps = Vec::new();
    while answer["next_page_token"].is_string() {
        q["page_token"] = answer["next_page_token"].clone();
        let mut invalid = q.clone();
        invalid["rank"] = json!(0);
        reject(&mut pipe, GET, invalid, "stale_selection");
        answer = pipe.call(GET, q.clone());
        reject(&mut pipe, GET, q.clone(), "stale_selection");
        for v in answer["items"].as_array().unwrap() {
            steps.push(v["step"].as_str().unwrap().parse::<i64>().unwrap());
        }
    }
    assert_eq!(steps, (0..12).collect::<Vec<_>>());
    assert_eq!(answer["complete"], true);
    upload(&mut pipe, &rows[1..2]);
    reject(&mut pipe, GET, get_calc(&page, "optimizer"), "stale_selection");
    pipe.close(true);
}

#[test]
fn clipping_preserves_rounding_and_optimizer_refuses_contradictions() {
    let calls=["float64","float32","float16","bfloat16"].into_iter().enumerate().map(|(i,dtype)|json!({
        "ordinal":i+1,"norm":10.,"limit":1.,"norm_type":2,"dtype":dtype,"source":"torch","source_version":"2.6.0",
        "scope":"rank","outcome":"completed","algorithm":"norm","gradients":"present"
    })).collect::<Vec<_>>();
    let mut r = training(7, 12485, 2.);
    r["clipping"] = json!({"version":1,"omitted":0,"calls":calls});
    r["step_skipped"] = json!(true);
    r["step_skipped_part"] = json!({"skipped":1,"of":2});
    let mut bad = training(7, 12486, 2.);
    bad["step_skipped"] = json!(false);
    bad["step_skipped_by"] = json!("caller");
    let (mut pipe, page) = open(&[r, bad]);
    let result = pipe.call(GET, get_calc(&page, "clipping"));
    let items = result["items"].as_array().unwrap();
    assert_eq!(items.len(), 4);
    for (i, factor) in [0.09999999000000101, 0.09999999403953552, 0.0999755859375, 0.10009765625]
        .into_iter()
        .enumerate()
    {
        assert_eq!(items[i]["value"]["factor"], factor);
        assert_eq!(items[i]["value"]["threshold"], "above");
        assert_eq!(items[i]["inputs"][0]["ordinal"], (i + 1).to_string());
    }
    let updates = pipe.call(GET, get_calc(&page, "optimizer"));
    assert_eq!(
        updates["items"][0]["value"],
        json!({"application":"partial","reporter":"scaler","skipped":1,"of":2})
    );
    assert_eq!(updates["items"][1]["value"]["application"], "unknown");
    let catalog = pipe.call(LIST, json!({"fragments":true}));
    let mut q = select(&catalog, "step_skipped", "point");
    assert!(pipe.call(GET, q.clone())["items"][0].get("derived").is_none());
    q["derived"] = json!(true);
    assert_eq!(pipe.call(GET, q)["items"][0]["derived"], updates["items"][0]["value"]);
    pipe.close(true);
}

fn sample(name: &str, value: Value) -> Value {
    json!({"source":"host","version":1,"name":name,"kind":"sample","value":value})
}
fn phase(rank: i64, step: i64, phase: &str, start: i64, end: i64) -> Value {
    let t = 7_000_000_000_000_000_000i64 + (step + rank * 100) * 5_000_000_000;
    json!({"source":"phases","version":1,"name":"phase","kind":"span","value":{
        "rank":rank,"phase":phase,"process":8,"batch":step,"operation":step,"observed_step":step,
        "start_ns":t+start*1000000,"end_ns":t+end*1000000}})
}
fn work_row(step: i64, rank: i64, world: i64, partition: i64, n: i64) -> Value {
    let mut r = row(
        step,
        json!([phase(rank,step,"step",0,5000),
        {"name":"microbatch","source":"training","kind":"calls","version":1,"value":[{
            "consumed":true,"loader":0,"batch":step,"origin_pass":1,"dataset":1,"split":1,
            "revision":2,"window":3,"partition":partition,"observed_step":step,"group":step,"mb":0,
            "rows":2,"slots":n+10,"padding":10,"non_padding":n,"supervised":0
        }]}]),
    );
    r["rank"] = json!(rank);
    r["attempt"] = json!(rank + 7);
    r["microbatches"] = json!(1);
    r["batch_plan"] = json!({"world_size":world});
    r["step_skipped"] = json!(step % 2 == 1);
    r
}
#[tokio::test]
async fn host_and_wait_intervals_match_the_http_snapshot_and_keep_missing_fields() {
    let store = store();
    let r = row(
        0,
        json!([
            sample(
                "host_cpu",
                json!({"host_id":11,"origin":"linux","observed_ns":100,"reason":"baseline"})
            ),
            sample(
                "host_cpu",
                json!({"host_id":11,"origin":"linux","observed_ns":3000000000i64,"elapsed_ns":2000000000,"busy_fraction":0.125})
            ),
            sample(
                "process",
                json!({"host_id":11,"origin":"linux","process_id":42,"observed_ns":3000000000i64,"rss_bytes":9007199254740993i64,"cpu_reason":"reset"})
            ),
            phase(0, 0, "step", 0, 5000),
            phase(0, 0, "evaluation", 1000, 3000),
            phase(0, 0, "pause", 2000, 4000),
            phase(0, 0, "wait", 1500, 4500)
        ]),
    );
    extra(&store, 7, 0, json!({"measurements":r["measurements"]})).await;
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let catalog = request(address, "calculations=true", 200).await;
    let (mut pipe, page) = open(&[r]);
    for family in ["host", "phases"] {
        let raw = pipe.call(GET, get_calc(&page, family));
        let http = read(
            address,
            &format!(
                "calculation={family}&generation={}",
                catalog["generation"].as_str().unwrap()
            ),
            200,
        )
        .await;
        let rows = &raw["items"];
        assert_eq!(rows, &http["items"]);
        if family == "host" {
            assert_eq!(rows[0]["reason"], "baseline");
            assert_eq!(rows[1]["value"]["cpu_percent"], 12.5);
            assert_eq!(rows[2]["value"]["rss_bytes"], "9007199254740993");
            assert_eq!(rows[2]["value"]["cpu_reason"], "reset");
            assert!(rows[2]["value"].get("cpu_percent").is_none());
        } else {
            assert_eq!(rows[0]["value"]["elapsed_ms"], 5000.);
            assert_eq!(rows[0]["value"]["reason"], "unknown_pauses");
            let conditional = &rows[0]["value"]["if_pauses_confirmed"];
            assert_eq!(conditional["active_ms"], 3000.);
            assert_eq!(conditional["wait_ms"], 1000.);
            assert_eq!(conditional["wait_percent"], 1. / 3. * 100.);
        }
    }
    pipe.close(true);
}

#[test]
fn rates_cut_at_restart_and_keep_partial_batches_separate_from_skipped_updates() {
    let mut rows = (0..104).map(|i| work_row(i, 0, 1, 0, 50)).collect::<Vec<_>>();
    let mut latest = work_row(103, 0, 1, 0, 200);
    latest["attempt"] = json!(3);
    rows.push(latest);
    let mut incomplete = work_row(104, 0, 1, 0, 100);
    incomplete["attempt"] = json!(3);
    incomplete["microbatches"] = json!(2);
    rows.push(incomplete);
    let (mut pipe, page) = open(&rows);
    let mut q = get_calc(&page, "work_rates");
    let tail = pipe.call(GET, q.clone());
    let summary = tail["items"].as_array().unwrap().last().unwrap();
    assert_eq!(summary["value"]["first_step"], "104");
    assert_eq!(summary["value"]["count"], 1);
    assert!(summary["value"]["rates"][0]["total"].is_null());
    q["to_step"] = json!(104);
    let current = pipe.call(GET, q.clone());
    assert_eq!(current["items"][0]["value"]["counts"]["applied_updates"], "0");
    assert_eq!(current["items"][0]["value"]["counts"]["non_padding"], "200");
    q["rank"] = json!(0);
    q["attempt"] = json!(7);
    let historical = pipe.call(GET, q);
    let summary = historical["items"].as_array().unwrap().last().unwrap();
    assert_eq!(summary["value"]["count"], 100);
    assert_eq!(summary["value"]["first_step"], "4");
    assert_eq!(summary["value"]["rates"][0]["elapsed_per_second"], 10.);
    assert_eq!(summary["value"]["rates"][7]["total"], "50");
    let batches = pipe.call(GET, get_calc(&page, "batches"));
    assert_eq!(batches["items"][0]["value"]["non_padding"], "50");
    assert_eq!(batches["items"][104]["status"], "partial");
    let mut invalid = work_row(0, 0, 1, 0, 50);
    invalid["measurements"]["entries"][1]["value"][0]["non_padding"] = json!(40);
    upload(&mut pipe, &[invalid]);
    let catalog = pipe.call(LIST, json!({"fragments":true,"calculations":true}));
    let refused = pipe.call(GET, get_calc(&catalog, "batches"));
    assert_eq!(refused["items"][0]["type"], "gap");
    assert_eq!(refused["items"][0]["reason"], "invalid");
    assert_eq!(refused["items"][0]["inputs"][0]["ordinal"], "1");
    assert_eq!(refused["complete"], false);
    pipe.close(true);
}

#[test]
fn device_capacity_and_activity_stay_on_independent_clocks() {
    let mut r = training(7, 0, 1.);
    r["ts"] = json!(100.);
    r["system"] = json!({"cuda":{"device":0,"allocator_backend":"native","allocated":1073741824,"reserved":2147483648i64,"total":8589934592i64,"inactive_split_bytes":536870912,"ooms":0,"alloc_retries":2},
        "nvml":{"activity":{"version":1,"source":"nvml","scope":"shared","clock":"unix_seconds","observed_at":97.,"gpu_busy_pct":42,"memory_activity_pct":0,"device":"a".repeat(24),"sample_id":1}}});
    let (mut pipe, page) = open(&[r]);
    let result = pipe.call(GET, get_calc(&page, "device"));
    let get = |name: &str| {
        result["items"]
            .as_array()
            .unwrap()
            .iter()
            .find(|v| v["value"]["group"] == name)
            .unwrap()["value"]
            .clone()
    };
    let cuda = get("allocator");
    assert_eq!(cuda["values"]["allocated_pct"], 12.5);
    assert_eq!(cuda["values"]["slack"], 1.);
    assert_eq!(cuda["scope"], "process");
    let activity = get("activity");
    assert_eq!(activity["scope"], "shared");
    assert_eq!(activity["age"], 3.);
    assert_eq!(activity["stale"], true);
    assert_eq!(activity["values"]["gpu_busy_pct"], 42);
    assert_eq!(activity["values"]["memory_activity_pct"], 0);
    pipe.close(true);
}

#[test]
fn matched_replicas_count_one_partition_and_elapsed_time_excludes_only_the_pause_union() {
    let mut rows = vec![
        work_row(0, 0, 3, 0, 600),
        work_row(0, 1, 3, 1, 400),
        work_row(0, 2, 3, 0, 600),
    ];
    for r in &mut rows {
        r["batch_units"] = json!({"plan":"private","launch":"hidden","groups":[{"n":1}]})
    }
    rows[0]["measurements"]["entries"]
        .as_array_mut()
        .unwrap()
        .extend([phase(0, 0, "evaluation", 1000, 3000), phase(0, 0, "pause", 2000, 4000)]);
    let (mut pipe, page) = open(&rows);
    let result = pipe.call(GET, get_calc(&page, "work_rates"));
    assert!(!result.to_string().contains("hidden"));
    assert_eq!(result["items"].as_array().unwrap().len(), 2);
    let summary = &result["items"][1]["value"];
    assert_eq!(summary["world_size"], 3);
    assert_eq!(summary["rates"][0]["total"], "1000");
    assert_eq!(summary["rates"][0]["active_per_second_if_confirmed"], 500.);
    assert_eq!(summary["rates"][0]["elapsed_per_second"], 200.);
    assert_eq!(summary["rates"][3]["total"], "0");
    assert_eq!(summary["rates"][4]["total"], "4");
    assert_eq!(summary["timing"]["p95_ms"], 5000.);
    assert_eq!(summary["spread"][0]["percent"], 0.);
    rows[2]["batch_units"]["launch"] = json!("different");
    upload(&mut pipe, &rows);
    let catalog = pipe.call(LIST, json!({"fragments":true}));
    let refused = pipe.call(GET, get_calc(&catalog, "work_rates"));
    assert_eq!(refused["items"].as_array().unwrap().len(), 1);
    assert!(refused["items"][0]["value"]["rates"].as_array().unwrap().is_empty());
    pipe.close(true);
}

#[test]
fn signed_counter_deltas_require_one_lifetime_and_both_endpoints() {
    let mut rows = vec![];
    for (i, energy, lifetime) in [
        (1, 1u64 << 55, 1),
        (2, (1u64 << 55) + 1500, 1),
        (3, 1, 1),
        (4, 2000, 2),
        (5, 2000, 2),
    ] {
        let mut r = training(7, i, 1.);
        r["system"] = json!({"activity_version":1,"nvml":{"activity":{"version":1,"device":"b".repeat(24),
            "scope":"shared","clock":"unix_seconds","source":"nvml","sample_id":i,"observed_at":100+i,
            "gpu_busy_pct":0,"counters":{"observed_at":100+i,"energy_mj":energy,"version":1,"lifetime":lifetime,"poll_id":i}}}});
        rows.push(r);
    }
    let (mut pipe, page) = open(&rows);
    let result = pipe.call(GET, get_calc(&page, "device"));
    let counters = result["items"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|v| v["value"]["group"] == "counters")
        .collect::<Vec<_>>();
    assert_eq!(counters.len(), 5);
    assert_eq!(counters[0]["value"]["reasons"]["energy_j"], "no_interval");
    assert_eq!(counters[1]["value"]["values"]["energy_j"], 1.5);
    assert_eq!(counters[1]["inputs"][0]["step"], "1");
    assert_eq!(counters[1]["inputs"][1]["step"], "2");
    assert!(counters[2]["value"]["values"]["energy_j"].is_null());
    assert!(counters[3]["value"]["values"]["energy_j"].is_null());
    assert_eq!(counters[4]["value"]["values"]["energy_j"], 0.);
    pipe.close(true);
}

#[test]
fn malformed_host_data_and_an_open_pause_keep_their_own_gaps() {
    let mut open_pause = phase(0, 1, "pause", 100, 200);
    open_pause["kind"] = json!("event");
    open_pause["value"].as_object_mut().unwrap().remove("end_ns");
    let r = row(
        1,
        json!([
            sample(
                "host_cpu",
                json!({"host_id":2,"observed_ns":9000000000i64,"origin":"linux","elapsed_ns":10,"busy_fraction":0.})
            ),
            phase(0, 1, "step", 0, 500),
            open_pause,
            phase(0, 1, "wait", 0, 0)
        ]),
    );
    let (mut pipe, page) = open(&[r]);
    let host = pipe.call(GET, get_calc(&page, "host"));
    assert_eq!(host["items"][0]["type"], "gap");
    assert_eq!(host["items"][0]["status"], "unavailable");
    let answer = pipe.call(GET, get_calc(&page, "phases"));
    let step = &answer["items"][0];
    assert_eq!(step["value"]["elapsed_ms"], 500.);
    assert_eq!(step["value"]["if_pauses_confirmed"]["reason"], "unknown_pauses");
    assert_eq!(step["inputs"].as_array().unwrap().len(), 3);
    pipe.close(true);
}

#[test]
fn structured_optimizer_groups_require_known_consistent_owners_and_complete_support() {
    let mut rows = vec![];
    for i in 0..5 {
        let mut r = work_row(i, 0, 1, 0, 10);
        if i != 4 {
            r.as_object_mut().unwrap().remove("step_skipped");
        }
        let mut reports = vec![
            json!({"group":i,"observed_step":i,"expected_optimizers":2}),
            json!({"optimizer":0,"skipped":i!=0}),
        ];
        if i != 3 {
            reports.push(json!({"optimizer":1,"skipped":i==1}));
        }
        r["measurements"]["entries"].as_array_mut().unwrap().push(json!({
            "name":"update","kind":"calls","version":1,"source":"training","value":reports}));
        rows.push(r)
    }
    let (mut pipe, page) = open(&rows);
    let answer = pipe.call(GET, get_calc(&page, "optimizer"));
    let outcomes = answer["items"].as_array().unwrap();
    assert_eq!(outcomes.len(), 5);
    for (item, expected) in outcomes
        .iter()
        .zip(["applied", "skipped", "partial", "unknown", "unknown"])
    {
        assert_eq!(item["value"]["application"], expected);
        assert!(item["inputs"].as_array().unwrap().len() >= 3);
    }
    assert_eq!(outcomes[2]["value"]["of"], 2);
    assert_eq!(outcomes[2]["value"]["skipped"], 1);
    assert_eq!(outcomes[3]["reason"], "incomplete");
    assert_eq!(outcomes[4]["reason"], "conflict");
    pipe.close(true);
}

#[test]
fn pending_device_flush_dates_the_prior_sample_without_inventing_an_observation() {
    let mut rows = vec![];
    for i in 0..3 {
        let mut r = training(7, i, 1.);
        r["system"] = json!({"activity_version":1});
        r["ts"] = json!(100 + i * 2);
        if i == 1 {
            r["system"]["nvml"] = json!({"activity":{"version":1,"device":"b".repeat(24),
            "scope":"shared","clock":"unix_seconds","source":"nvml","sample_id":1,"observed_at":102,"gpu_busy_pct":0}})
        }
        rows.push(r)
    }
    let (mut pipe, page) = open(&rows);
    let result = pipe.call(GET, get_calc(&page, "device"));
    let readings = result["items"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|v| v["value"]["group"] == "activity")
        .collect::<Vec<_>>();
    assert_eq!(readings.len(), 3);
    assert_eq!(readings[0]["value"]["status"], "pending");
    assert_eq!(readings[1]["value"]["stale"], true);
    assert_eq!(readings[2]["value"]["status"], "no_sample");
    assert!(readings[2]["value"]["observed"].is_null());
    pipe.close(true);
}

#[test]
fn rate_owners_and_native_claims_must_agree_in_history_and_applied_work() {
    let mut rows = vec![];
    for (step, owner, expected) in [(0, 0, 1), (1, 1, 1), (2, 0, 2), (3, 0, 1)] {
        let mut r = work_row(step, 0, 1, 0, 50);
        r["step_skipped"] = json!(false);
        if step == 3 {
            r["step_skipped_by"] = json!("caller");
        }
        r["measurements"]["entries"].as_array_mut().unwrap().push(json!({
          "source":"training","version":1,"name":"update","kind":"calls","value":[
            {"group":step,"observed_step":step,"expected_optimizers":expected},
            {"optimizer":0,"skipped":false},{"optimizer":owner,"rate_index":0,"group_id":7}]}));
        rows.push(r)
    }
    let (mut pipe, page) = open(&rows);
    let mut q = get_calc(&page, "optimizer");
    q["rank"] = json!(0);
    q["attempt"] = json!(7);
    let history = pipe.call(GET, q);
    let items = history["items"].as_array().unwrap();
    assert_eq!(items.len(), 4);
    assert_eq!(items[0]["value"]["application"], "applied");
    for item in &items[1..] {
        assert_eq!(item["value"]["application"], "unknown");
        assert_eq!(item["status"], "partial");
    }
    let rates = pipe.call(GET, get_calc(&page, "work_rates"));
    assert_eq!(rates["items"].as_array().unwrap().len(), 5);
    assert_eq!(rates["items"][0]["value"]["counts"]["applied_updates"], "1");
    assert!(rates["items"][4]["value"]["rates"][7]["total"].is_null());
    let catalog = pipe.call(LIST, json!({"fragments":true}));
    let mut q = select(&catalog, "step_skipped", "rows");
    q["derived"] = json!(true);
    let points = pipe.call(GET, q);
    assert_eq!(points["items"][1]["value"], false);
    assert_eq!(points["items"][1]["derived"]["application"], "unknown");
    assert_eq!(points["items"][1]["derived"]["reason"], "needs_groups");
    pipe.close(true)
}

#[test]
fn disputed_phase_steps_keep_both_attachments_without_selecting_a_winner() {
    for (a, b) in [(3, 4), (4, 3)] {
        let event = |step, start| {
            let mut f = phase(0, 3, "wait", 0, 1000);
            f["kind"] = json!("event");
            f["value"]["observed_step"] = json!(step);
            f["value"]
                .as_object_mut()
                .unwrap()
                .remove(if start { "end_ns" } else { "start_ns" });
            f
        };
        let (mut pipe, page) = open(&[row(10, json!([event(a, true)])), row(11, json!([event(b, false)]))]);
        let answer = pipe.call(GET, get_calc(&page, "phases"));
        assert_eq!(answer["items"].as_array().unwrap().len(), 1);
        let span = &answer["items"][0];
        assert_eq!(span["reason"], "conflict");
        assert_eq!(span["value"]["observed_step"], Value::Null);
        assert_eq!(span["value"]["attachments"], json!(["10", "11"]));
        assert_eq!(span["step"], "10");
        assert_eq!(span["inputs"].as_array().unwrap().len(), 2);
        let mut q = get_calc(&page, "phases");
        q["to_step"] = json!(5);
        assert_eq!(pipe.call(GET, q)["status"], "no_sample");
        pipe.close(true)
    }
}

#[test]
fn phase_limit_counts_loaders_and_invalid_entries_before_grouping_per_attempt() {
    let event = json!({"source":"phases","version":1,"name":"loader","kind":"event",
        "value":{"process":1,"rank":0,"batch":0,"operation":0,"origin_pass":0,"action":"start","at_ns":100}});
    let mut rows: Vec<_> = (0..32).map(|step| row(step, json!(vec![&event; 128]))).collect();
    let mut invalid = event;
    invalid["value"]["rank"] = json!(9);
    rows.push(row(32, json!([invalid])));
    let mut second = row(33, json!([phase(1, 33, "step", 0, 90)]));
    second["rank"] = json!(1);
    rows.push(second);
    let (mut pipe, page) = open(&rows);
    let answer = pipe.call(GET, get_calc(&page, "phases"));
    let items = answer["items"].as_array().unwrap();
    assert_eq!(items.len(), 2);
    let unaffected = items.iter().find(|i| i["rank"] == 1).unwrap();
    assert_eq!(unaffected["value"]["elapsed_ms"], 90.);
    let limited = items.iter().find(|i| i["rank"] == 0).unwrap();
    assert_eq!(limited["reason"], "limit");
    assert_eq!(limited["value"], Value::Null);
    assert_eq!(limited["inputs"].as_array().unwrap().len(), 4097);
    pipe.close(true)
}

#[test]
fn peer_spread_links_every_chosen_duration_with_and_without_an_explicit_clock() {
    for explicit in [true, false] {
        let mut rows = vec![];
        for rank in 0..2 {
            let mut r = work_row(0, rank, 2, rank, 10);
            r["batch_units"] = json!({"plan":"private","launch":"same","groups":[{"n":1}]});
            r["step_time"] = json!(if rank == 0 { 0.08 } else { 0.1 });
            if rank != 0 || !explicit {
                r["measurements"]["entries"].as_array_mut().unwrap().remove(0);
            }
            rows.push(r)
        }
        let (mut pipe, page) = open(&rows);
        let answer = pipe.call(GET, get_calc(&page, "work_rates"));
        let items = answer["items"].as_array().unwrap();
        let summary = items.last().unwrap();
        let spread = &summary["value"]["spread"][0];
        assert_eq!(spread["source"], "step_time");
        assert_eq!(spread["percent"], 20.);
        let catalog = pipe.call(LIST, json!({"fragments":true}));
        let ids: Vec<_> = catalog["items"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|v| v["name"] == "step_time")
            .collect();
        assert_eq!(ids.len(), 2);
        for id in ids {
            assert_eq!(
                items
                    .iter()
                    .flat_map(|v| v["inputs"].as_array().unwrap())
                    .filter(|r| r["id"] == id["id"] && r["step"] == "0" && r["rank"] == id["rank"])
                    .count(),
                1
            );
        }
        pipe.close(true)
    }
}

#[test]
fn missing_call_counts_belong_only_to_their_own_gap_across_single_item_pages() {
    let mut rows = vec![];
    for step in 12..16 {
        let mut r = training(7, step, 1.);
        let calls = if step == 13 {
            json!([{"ordinal":1},{"ordinal":2}])
        } else {
            json!([])
        };
        r["clipping"] = match step {
            12 => json!({"version":1,"calls":calls,"omitted":6}),
            13 => json!({"version":1,"calls":calls,"omitted":4}),
            14 => json!({"version":1,"calls":calls,"incomplete":"compiled"}),
            _ => json!({"version":1,"calls":calls,"omitted":9007199254740993u64}),
        };
        rows.push(r)
    }
    let (mut pipe, page) = open(&rows);
    let mut q = get_calc(&page, "clipping");
    q["limit"] = json!(1);
    let mut counts = vec![];
    let mut calls = 0;
    loop {
        let answer = pipe.call(GET, q.clone());
        assert_eq!(answer["items"].as_array().unwrap().len(), 1);
        let item = &answer["items"][0];
        if item["ordinal"].is_null() {
            let omissions = item["source_omissions"].as_array().unwrap();
            assert_eq!(omissions.len(), 1);
            let gap = &omissions[0];
            for key in ["rank", "attempt", "id", "step"] {
                assert_eq!(gap[key], item["inputs"][0][key]);
            }
            assert_eq!(gap["reason"], item["reason"]);
            counts.push((gap["step"].clone(), gap.get("count").unwrap().clone()));
        } else {
            assert!(item.get("source_omissions").is_none());
            calls += 1;
        }
        if answer["next_page_token"].is_null() {
            break;
        }
        q["page_token"] = answer["next_page_token"].clone();
    }
    assert_eq!(calls, 2);
    assert_eq!(
        json!(counts),
        json!([["12", 6], ["13", 4], ["14", null], ["15", "9007199254740993"]])
    );
    pipe.close(true)
}

#[test]
fn named_and_overflow_losses_remain_distinct_from_retained_observations() {
    let mut r = row(3, json!([phase(0, 3, "step", 0, 100)]));
    r["measurements"]["omissions"] = json!([{"name":"phase","source":"phases","reason":"pending"}]);
    r["measurements"]["overflow"] = json!(5);
    let (mut pipe, page) = open(&[r]);
    let result = pipe.call(GET, get_calc(&page, "phases"));
    let mut counts = vec![];
    for item in result["items"].as_array().unwrap() {
        if let Some(losses) = item["source_omissions"].as_array() {
            for loss in losses {
                assert_eq!(loss["id"], item["inputs"][0]["id"]);
                counts.push((loss["reason"].clone(), loss["count"].clone()))
            }
        }
    }
    assert_eq!(json!(counts), json!([["pending", 1], ["omitted", 5]]));
    pipe.close(true)
}

#[test]
fn retained_parameter_reports_incomplete_support_without_repeating_the_missing_count() {
    let mut r = row(
        1,
        json!([{"name":"parameter","source":"optimizer","kind":"calls","version":1,"entity":"p","value":[{
        "observed_step":0,"group":2,"optimizer":3,"group_id":0,"revision":1,"shard":0,"trainable":true,"dtype":32,
        "count":100,"size":100,"pre_l2":5.,"post_l2":6.,"applied":true,"displacement_rms":0.1},{"alias_id":1}]}]),
    );
    r["measurements"]["omissions"] = json!([{"name":"parameter","reason":"buffer_limit"}]);
    let (mut pipe, page) = open(&[r]);
    let result = pipe.call(GET, get_calc(&page, "model"));
    let items = result["items"].as_array().unwrap();
    assert_eq!(items.len(), 2);
    let gap = items.iter().find(|v| v["status"] == "unavailable").unwrap();
    assert_eq!(gap["reason"], "buffer_limit");
    assert_eq!(gap["source_omissions"][0]["count"], 1);
    let retained = items.iter().find(|v| v["type"] == "optimizer_parameter").unwrap();
    assert_eq!(retained["value"]["ratio"], 0.2);
    assert_eq!(retained["step"], "0");
    assert_eq!(retained["inputs"][0]["step"], "1");
    assert_eq!(retained["status"], "partial");
    assert_eq!(retained["reason"], "omitted");
    assert!(retained.get("source_omissions").is_none());
    pipe.close(true)
}
