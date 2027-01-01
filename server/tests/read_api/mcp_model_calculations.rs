//! Values consumed by the dashboard, through the same capture and calculation boundary.
use super::*;

fn read(rows: &[Value], family: &str, mut args: Value) -> Vec<Value> {
    let mut pipe = capture();
    upload(&mut pipe, rows);
    let mut list = json!({"calculations":true,"fragments":true});
    let mut catalog = pipe.call(LIST, list.clone());
    while catalog["scan_in_progress"] == true {
        list["page_token"] = catalog["next_page_token"].clone();
        catalog = pipe.call(LIST, list.clone());
    }
    assert!(
        catalog["items"]
            .as_array()
            .unwrap()
            .iter()
            .any(|x| x["id"] == family && x["status"] == "available"),
        "{catalog}"
    );
    args["calculation"] = json!(family);
    args["generation"] = catalog["generation"].clone();
    args["fragments"] = json!(true);
    args["limit"] = json!(2);
    let mut items = vec![];
    loop {
        let page = pipe.call(GET, args.clone());
        items.extend(page["items"].as_array().unwrap().iter().cloned());
        if page["next_page_token"].is_null() {
            break;
        }
        args["page_token"] = page["next_page_token"].clone();
    }
    pipe.close(true);
    items
}

fn one<'a>(items: &'a [Value], kind: &str) -> &'a Value {
    let mut matches = items.iter().filter(|i| i["type"] == kind);
    let result = matches.next().unwrap_or_else(|| panic!("{kind}: {items:?}"));
    assert!(matches.next().is_none(), "{items:?}");
    result
}

fn entry(step: i64, entry: Value) -> Value {
    let mut row = training(5, step, 2.);
    row["measurements"] = json!({"version":1,"entries":[entry],"omissions":[],"overflow":0});
    row
}

#[test]
fn model_preserves_historical_norms_and_nonfinite_layer_statistics() {
    let mut past = training(99, 2, 1.);
    past["grad_norms"] = json!({"w":4.});
    let mut current = training(5, 2, 1.);
    current["grad_norms"] = json!({"w":0.});
    current["layers"] = json!({"block":{"abs_max":1e35,"std":"inf"}});
    let records = [past, current];
    let now = read(&records, "model", json!({}));
    assert_eq!(one(&now, "parameter")["value"]["reading"], 0.);
    let layer = one(&now, "layer");
    assert_eq!(layer["value"]["abs_max"], 1e35);
    assert_eq!(layer["value"]["std"], "inf");
    assert_eq!(layer["inputs"].as_array().unwrap().len(), 2);
    let old = read(&records, "model", json!({"rank":0,"attempt":99}));
    assert_eq!(one(&old, "parameter")["value"]["reading"], 4.);
    assert_eq!(old[0]["attempt"], "99");
}

#[test]
fn measured_ratio_uses_its_own_observation_and_positive_reference() {
    let make = |step: i64, before: f64, after: f64| {
        entry(
            step + 1,
            json!({"name":"parameter","kind":"calls","source":"optimizer","version":1,"entity":"w","value":[{"observed_step":step,"group":2,"optimizer":3,"group_id":0,"revision":1,"shard":0,"trainable":true,"dtype":32,"count":100,"size":100,"pre_l2":before,"post_l2":after,"applied":true,"displacement_rms":0.1,"predicted_rms":0.25},{"alias_id":1}]}),
        )
    };
    let rows = [make(0, 5., 6.), make(1, 0., 1.), make(2, 5., 25.)];
    let first = read(&rows, "model", json!({"from_step":0,"to_step":1}));
    let item = one(&first, "optimizer_parameter");
    assert_eq!(item["step"], "0");
    assert_eq!(item["inputs"][0]["step"], "1");
    assert_eq!(item["value"]["ratio"], 0.2);
    assert_eq!(item["value"]["predicted_rms"], 0.25);
    let later = read(&rows, "model", json!({"from_step":1}));
    assert_eq!(later.len(), 2);
    assert!(later.iter().all(|x| x["value"]["ratio"].is_null()));
    assert_eq!(later[1]["status"], "unavailable");
}

#[test]
fn probes_preserve_masked_rows_and_delayed_distribution_tails() {
    let mut live = training(5, 4, 2.);
    live["probe"] = json!({"attention":{"block":{"rows":4,"masked_rows":2,"invalid_rows":1,"query_len":2,"key_len":2,"entropy":[0,"nan"],"entropy_share":[0,"nan"],"max_logit":[1,"-inf"],"map":[[1,0],[0,0]]}}});
    let probes = read(&[live], "probes", json!({}));
    assert_eq!(one(&probes, "attention")["value"]["valid_rows"], 1);
    assert_eq!(one(&probes, "map")["value"]["matrix"], json!([[1, 0], [null, null]]));
    let replay = entry(
        2,
        json!({"name":"activation","source":"probe","kind":"distribution","version":1,"entity":"block","units":"value","reduction":"float64",
        "dimensions":{"d0":4,"axis":0,"device":0,"dtype":2,"mapping":0,"mode":0,"reader":0,"reader_version":1,"replay":1,"sampling":0},
        "metadata":{"observed_step":0,"order":0,"fingerprint":7,"mask_id":3,"mask_digest":852741724121444372_i64,"cohort":4,"sampled":4,"masked":0,"mean":0,"std":std::f64::consts::SQRT_2,"abs_max":2,"rms":std::f64::consts::SQRT_2,"zeros":2,"p01":-2,"p50":0,"p99":2},
        "value":{"edges":[-1,0,1],"counts":[0,2],"finite":4,"nan":0,"posinf":0,"neginf":0,"underflow":1,"overflow":1}}),
    );
    let values = read(&[replay], "probes", json!({"to_step":1}));
    let histogram = one(&values, "distribution");
    assert_eq!(histogram["step"], "0");
    assert_eq!(histogram["inputs"][0]["step"], "2");
    assert_eq!(histogram["value"]["zero_fraction"], 0.5);
    assert_eq!(histogram["value"]["distribution"]["overflow"], 1);
    assert_eq!(histogram["value"]["distribution"]["underflow"], 1);
}

fn member(rank: i32, step: i64) -> Value {
    let mut row = training(if rank == 0 { 5 } else { 99 }, step, 2.);
    row["rank"] = json!(rank);
    row["batch_plan"] = json!({"world_size":2});
    row["batch_units"] = json!({"plan":"plan","launch":"private-launch","groups":[{"n":1}]});
    row
}

#[test]
fn expert_pool_requires_exact_membership_and_interior_support() {
    let mut rows = vec![];
    for (rank, columns) in [
        (0, [[0, 0, 6], [0, 0, 0], [0, 0, 3]]),
        (1, [[3, 0, 0], [0, 0, 0], [0, 0, 0]]),
    ] {
        for (step, values) in [1, 3, 9].into_iter().zip(columns) {
            let mut x = member(rank, step);
            x["moe"] = json!({"gate":values});
            x["moe_top_k"] = json!({"gate":1});
            rows.push(x);
        }
    }
    let results = read(&rows, "experts", json!({}));
    let pooled = one(&results, "pooled_window");
    assert_eq!(pooled["inputs"].as_array().unwrap().len(), 6);
    let load = &pooled["value"];
    assert_eq!(load["assignments"], "12");
    assert_eq!(load["peak"], 2.25);
    assert_eq!(load["max_vio"], 1.25);
    assert_eq!(load["cells"][1]["heat"], -1.);
    assert_eq!(load["cells"][2]["share"], 0.75);
    let idle = results
        .iter()
        .find(|x| x["type"] == "pooled_column" && x["step"] == "3")
        .unwrap();
    assert_eq!(idle["value"]["assignments"], "0");
    assert_eq!(idle["value"]["peak"], Value::Null);
    let local = read(&rows[..3], "experts", json!({}));
    assert!(local.iter().all(|x| x["type"] != "pooled_window"));
    assert_eq!(one(&local, "expert_window")["status"], "partial");
    for other in [
        json!({"form":"counts","point":"dispatched"}),
        json!({"form":"scores","point":"requested"}),
    ] {
        let mut vectors = rows.clone();
        vectors[0]["moe_source"] = json!({"gate":{"form":"counts","point":"dispatched"}});
        vectors[3]["moe_source"] = json!({"gate":other});
        let separate = read(&vectors, "experts", json!({"from_step":3}));
        assert!(separate
            .iter()
            .all(|v| v["type"] != "pooled_window" && v["type"] != "pooled_column"));
        assert_eq!(separate.iter().filter(|v| v["type"] == "expert_window").count(), 2);
    }
    for source in [json!({"form":"scores"}), json!({"form":"scores","point":"dispatched"})] {
        let mut unverified = rows.clone();
        for i in [0, 3] {
            unverified[i]["moe_source"] = json!({"gate":source});
        }
        assert!(read(&unverified, "experts", json!({}))
            .iter()
            .all(|v| v["type"] != "pooled_window"));
    }
    let mut conflict = rows.clone();
    conflict[0]["moe_source"] = json!({"gate":{"form":"indices","point":"requested"}});
    conflict[1]["moe_source"] = json!({"gate":{"form":"counts","point":"dispatched"}});
    for args in [
        json!({"rank":0,"attempt":5}),
        json!({"rank":0,"attempt":5,"from_step":9}),
    ] {
        let single = read(&conflict, "experts", args);
        assert!(single
            .iter()
            .any(|v| v["type"] == "expert_column" && v["value"]["assignments"].is_string()));
        assert!(single
            .iter()
            .all(|v| v["type"] != "expert_window" || v["value"].is_null()));
        assert!(single.iter().all(|v| v["type"] != "pooled_window"));
    }
    rows[4]["step"] = json!(4);
    let mismatched = read(&rows, "experts", json!({}));
    assert!(mismatched.iter().all(|x| x["type"] != "pooled_window"));
    assert_eq!(mismatched.iter().filter(|x| x["type"] == "expert_window").count(), 2);
}

#[test]
fn routing_declared_exclusions_and_loss_denominators_are_independent() {
    let values = json!([0, 0, 0, null, null, 2, 0, 0.5, -2, 1, 4, 0, 3.5, 8, 4, null, 1, null, null, null]);
    let mask = values
        .as_array()
        .unwrap()
        .iter()
        .map(|v| !v.is_null())
        .collect::<Vec<_>>();
    let mut matrix = entry(
        10,
        json!({"name":"assignments/2","source":"routing","kind":"matrix","version":1,"shape":[4,5],"axes":["expert","field"],"population":"assignments","dtype":"number","mask":mask,"value":values,
        "dimensions":{"experts":4,"router_id":2,"config_id":4,"mask_id":8,"expert_set":6,"top_k":2,"stage":1,"scoring":0,"has_exclusions":1,"has_scores":1,"loss_id":18,"loss_reduction":1,"auxiliary_id":17,"auxiliary_reduction":2},
        "metadata":{"observed_step":9,"call":0,"eligible":4,"dropped":1,"excluded":2,"unassigned":1,"unrouted":0,"entropy_support":4,"entropy_sum":2,"masked_logits":2,"max_abs_logit":3,"z_loss_sum":12,"auxiliary_sum":6,"auxiliary_support":1.5}}),
    );
    let items = read(&[matrix.clone()], "experts", json!({"from_step":9,"to_step":10}));
    let col = one(&items, "expert_column");
    assert_eq!(col["inputs"][0]["step"], "10");
    let load = &col["value"];
    assert_eq!(load["peak"], 2.);
    assert_eq!(load["dead"], 1);
    assert_eq!(load["token_entropy"], 0.5);
    assert_eq!(load["z_loss"], 3.);
    assert_eq!(load["auxiliary"]["mean"], 4.);
    assert_eq!(load["cells"][2]["loss"]["mean"], 2.);
    assert_eq!(load["cells"][3]["excluded"], true);
    assert_eq!(load["cells"][3]["share"], Value::Null);
    let entry = &mut matrix["measurements"]["entries"][0];
    entry["mask"][0] = json!(false);
    entry["value"][0] = Value::Null;
    let missing = read(&[matrix], "experts", json!({}));
    let partial = one(&missing, "expert_column");
    assert_ne!(partial["status"], "available");
    assert!(partial["value"]["peak"].is_null());
}

#[test]
fn replica_ranges_require_complete_group_and_identical_method() {
    let mut rows = [member(0, 100), member(1, 100), member(1, 104)];
    for r in &mut rows[..2] {
        r["replica"] = json!({"v":1,"group":[0,1],"launch":"secret-method","projection":"same","params":{"w":{"fp":[if r["rank"]==0{3.}else{5.},2.],"shape":[8],"dtype":"float32"}}});
    }
    let ok = read(&rows, "replicas", json!({}));
    let comparison = one(&ok, "replica_comparison");
    assert_eq!(comparison["value"]["ranges"], json!([[3., 5.], [2., 2.]]));
    assert_eq!(comparison["inputs"].as_array().unwrap().len(), 2);
    assert!(!json!(ok).to_string().contains("secret-method"));
    let progress = one(&ok, "rank_progress");
    assert_eq!(progress["value"]["members"][0]["lag"], "4");
    assert_eq!(progress["value"]["members"][1]["lag"], "0");
    let partial = read(&rows[..1], "replicas", json!({}));
    assert_eq!(one(&partial, "replica_comparison")["status"], "unavailable");
    rows[1]["replica"]["projection"] = json!("other");
    rows[2]["batch_units"]["launch"] = json!("other");
    let bad = read(&rows, "replicas", json!({}));
    let refused = one(&bad, "replica_comparison");
    assert_eq!(refused["status"], "unavailable");
    assert_eq!(refused["reason"], "incompatible_members");
    assert_eq!(refused["inputs"].as_array().unwrap().len(), 2);
    assert!(refused["value"].is_null());
    assert_eq!(one(&bad, "rank_progress")["status"], "unavailable");
}

#[test]
fn declared_routing_partitions_count_identical_copies_once() {
    let make = |rank, shard, replica, counts: [i64; 4], sum, n| {
        let data = counts
            .into_iter()
            .flat_map(|c| [json!(c), json!((c == 2).then_some(sum)), json!((c == 2).then_some(n))])
            .collect::<Vec<_>>();
        let mask = data.iter().map(|v| !v.is_null()).collect::<Vec<_>>();
        let mut r = member(rank, if rank == 2 { 13 } else { 10 });
        r["batch_plan"]["world_size"] = json!(3);
        r["measurements"]=entry(1,json!({"name":"assignments/2","source":"routing","kind":"matrix","version":1,"shape":[4,3],"axes":["expert","field"],"population":"assignments","dtype":"number","mask":mask,"value":data,
            "dimensions":{"experts":4,"router_id":2,"config_id":4,"mask_id":8,"expert_set":6,"top_k":2,"stage":0,"scoring":0,"shard_id":shard,"replica_id":replica,"loss_id":9,"loss_reduction":1,"auxiliary_id":7,"auxiliary_reduction":1},
            "metadata":{"observed_step":9,"call":0,"eligible":2,"auxiliary_sum":sum,"auxiliary_support":n}}))["measurements"].clone();
        r
    };
    let mut rows = [
        make(0, 10, 11, [2, 2, 0, 0], 6, 2),
        make(1, 20, 21, [2, 0, 2, 0], 4, 8),
        make(2, 10, 12, [2, 2, 0, 0], 6, 2),
    ];
    let result = read(&rows, "experts", json!({"from_step":9,"to_step":10}));
    let pool = one(&result, "pooled_window");
    assert_eq!(pool["inputs"][2]["step"], "13");
    assert_eq!(pool["value"]["assignments"], "8");
    assert_eq!(pool["value"]["eligible"], "4");
    assert_eq!(pool["value"]["auxiliary"]["mean"], 1.);
    assert_eq!(pool["value"]["cells"][0]["loss"]["mean"], 1.);
    assert_eq!(pool["value"]["cells"][1]["loss"], Value::Null);
    let single = read(&rows, "experts", json!({"rank":1,"attempt":99}));
    assert_eq!(one(&single, "expert_column")["value"]["assignments"], "4");
    let local = one(&single, "expert_window");
    assert_eq!(local["value"]["assignments"], "4");
    assert_eq!(local["value"]["members"][0]["attempt"], "99");
    assert!(single.iter().all(|x| x["rank"] == 1 && x["type"] != "pooled_window"));
    rows[2] = make(2, 10, 12, [2, 0, 2, 0], 6, 2);
    let mismatch = read(&rows, "experts", json!({}));
    for kind in ["expert_column", "expert_window"] {
        let retained = mismatch.iter().filter(|x| x["type"] == kind).collect::<Vec<_>>();
        assert_eq!(retained.len(), 3);
        for (rank, item) in retained.iter().enumerate() {
            assert_eq!(item["value"]["members"][0]["rank"], rank);
            assert_eq!(item["value"]["assignments"], "4");
        }
    }
    assert!(mismatch.iter().all(|x| x["type"] != "pooled_window"));
}

#[test]
fn missing_attention_support_is_unknown_and_entropy_is_token_weighted() {
    let rows =
        [(7, [0, 1], 1, 0., 4.), (8, [3, 0], 3, std::f64::consts::LN_2, 8.)].map(|(step, counts, tokens, mean, z)| {
            let mut row = training(5, step, 1.);
            row["moe"] = json!({"gate":counts});
            row["moe_top_k"] = json!({"gate":1});
            row["token_entropy"] = json!({"gate":{"tokens":tokens,"mean":mean,"z_loss":z,"scoring":"softmax"}});
            row["probe"] = json!({"attention":{"block":{"rows":4,"masked_rows":2,"query_len":2,"key_len":2}}});
            row
        });
    let load = read(&rows, "experts", json!({}));
    let window = &one(&load, "expert_window")["value"];
    assert_eq!(window["z_loss"], 7.);
    assert_eq!(window["token_entropy"], 0.75 * std::f64::consts::LN_2);
    let attention = read(&rows, "probes", json!({"from_step":8}));
    let support = &one(&attention, "attention")["value"];
    assert_eq!(support["rows"], 4);
    assert!(support["valid_rows"].is_null());
}

#[test]
fn incompatible_probe_facts_do_not_become_a_supplied_result() {
    let make = |step: i64| {
        entry(
            step + 1,
            json!({"name":"head","source":"probe","kind":"calls","version":1,"entity":"block",
        "dimensions":{"d0":4,"d1":2,"axis":1,"device":0,"dtype":0,"mapping":0,"mode":0,"reader":3,"reader_version":1,"replay":1,"sampling":0},"reduction":"float32",
        "metadata":{"observed_step":step,"order":0,"fingerprint":7,"mask_id":0},
        "value":[{"vocab":2,"positions":2,"overflow_positions":1,"nonfinite_positions":1,"calls":2,"norm":4,"mean":-2,"log_z":3,"gap":0.1,"reference":2,"reference_rms":2}]}),
        )
    };
    let mut rows = [make(1), make(2), make(3)];
    rows[1]["measurements"]["entries"][0]["value"][0]["reference_rms"] = json!(0);
    rows[2]["measurements"]["entries"][0]["value"][0]["unexpected"] = json!(23);
    let data = read(&rows, "probes", json!({}));
    assert_eq!(data[0]["value"]["gap_relative"], 0.05);
    assert_eq!(data[1]["value"]["gap_relative"], Value::Null);
    assert_eq!(data[1]["value"]["positions"], 2);
    assert_eq!(data[2]["status"], "unavailable");
    assert!(data[2]["value"].is_null());
}

#[test]
fn scaled_norm_and_routing_ratios_require_all_operands() {
    let mut h = json!({"observed_step":3,"group":2,"optimizer":3,"group_id":0,"revision":1,"shard":0,"trainable":true,"dtype":32,"count":2,"size":2,"pre_l2":3,"post_l2":5,"applied":true,"displacement_rms":std::f64::consts::SQRT_2,"compared":2,"changed":1});
    let parameter = |header: Value| {
        entry(
            5,
            json!({"name":"parameter","source":"optimizer","kind":"calls","version":1,"entity":"w","value":[header,{"alias_id":1}]}),
        )
    };
    let good = parameter(h.clone());
    h["scaled_post_l2"] = json!(0);
    h["observed_step"] = json!(4);
    let invalid = parameter(h);
    let rows = read(&[good, invalid], "model", json!({}));
    assert!((rows[0]["value"]["ratio"].as_f64().unwrap() - 2. / 3.).abs() < 1e-15);
    assert_eq!(rows[1]["status"], "unavailable");
    let invalid = entry(
        10,
        json!({"name":"assignments/2","source":"routing","kind":"matrix","version":1,"shape":[2,1],"axes":["expert","field"],"population":"assignments","dtype":"number","mask":[true,true],"value":[1,1],
        "dimensions":{"experts":2,"router_id":2,"config_id":4,"mask_id":8,"expert_set":6,"top_k":1,"stage":0,"scoring":0},
        "metadata":{"observed_step":9,"call":0,"eligible":2,"invalid_counters":1,"excluded":1}}),
    );
    let rows = read(&[invalid], "experts", json!({}));
    assert_eq!(one(&rows, "expert_column")["status"], "unavailable");
}

#[test]
fn an_attempt_stamp_supports_later_unstamped_steps_without_reusing_old_prefixes() {
    let mut rows = vec![];
    for rank in 0..2 {
        let mut old = member(rank, 0);
        old["attempt"] = json!(200);
        old["batch_units"]["launch"] = json!("earlier");
        rows.push(old);
        for step in 1..=3 + i64::from(rank) {
            let mut r = member(rank, step);
            if step != 1 {
                r.as_object_mut().unwrap().remove("batch_plan");
            }
            if step != 2 {
                r["batch_units"] = json!({"plan":"plan","groups":[]});
            }
            r["moe"] = json!({"gate":[1,2]});
            r["moe_top_k"] = json!({"gate":1});
            rows.push(r);
        }
    }
    let progress = read(&rows, "replicas", json!({}));
    let peers = &one(&progress, "rank_progress")["value"]["members"];
    assert_eq!(peers[0]["lag"], "1");
    assert_eq!(peers[1]["lag"], "0");
    assert_eq!(peers[0]["attempt"], "5");
    let last = read(&rows, "experts", json!({"from_step":3,"to_step":4}));
    let pooled = one(&last, "pooled_window");
    assert_eq!(pooled["value"]["assignments"], "6");
    assert_eq!(pooled["step"], "3");
    rows[3]["batch_units"] = json!({"plan":"plan","launch":"other","groups":[{"n":1}]});
    let bad = read(&rows, "replicas", json!({}));
    assert_eq!(one(&bad, "rank_progress")["reason"], "incomplete_membership");
    let local = read(&rows, "experts", json!({"from_step":3,"to_step":4}));
    assert_eq!(
        local
            .iter()
            .filter(|x| x["type"] == "expert_window" && x["status"] == "partial")
            .count(),
        2
    );
    assert!(local.iter().all(|x| x["type"] != "pooled_window"));
}

#[test]
fn optimizer_claims_share_an_accumulation_group_but_only_overlapping_owners_conflict() {
    let parameter = |name: &str, alias, before: f64| {
        json!({"name":"parameter","source":"optimizer","version":1,"entity":name,"kind":"calls","value":[{
        "observed_step":0,"group":2,"optimizer":3,"group_id":0,"revision":1,"shard":0,"trainable":true,"dtype":32,"count":100,"size":100,"pre_l2":before,"post_l2":before+1.,"applied":true,"displacement_rms":0.1},{"alias_id":alias}]})
    };
    let p0 = parameter("p0", 0, 5.);
    let p1 = parameter("p1", 1, 0.);
    let mut r = entry(1, p0.clone());
    r["measurements"]["entries"] = json!([p0, p1]);
    let mut records = vec![r, entry(2, p0)];
    let result = read(&records, "model", json!({}));
    assert_eq!(result.len(), 2);
    let positive = result.iter().find(|x| x["value"]["entity"] == "p0").unwrap();
    let zero = result.iter().find(|x| x["value"]["entity"] == "p1").unwrap();
    assert_eq!(positive["value"]["ratio"], 0.2);
    assert_eq!(positive["inputs"].as_array().unwrap().len(), 2);
    assert_eq!(zero["value"]["pre_l2"], 0.);
    assert!(zero["value"]["ratio"].is_null());
    for disputed in [parameter("p0", 4, 6.), parameter("another", 0, 7.)] {
        records.push(entry(3, disputed));
        let bad = read(&records, "model", json!({}));
        assert_eq!(one(&bad, "optimizer_parameter")["value"]["entity"], "p1");
        let conflict = one(&bad, "conflict");
        assert_eq!(conflict["inputs"].as_array().unwrap().len(), 3);
        assert_eq!(conflict["reason"], "ambiguous");
        records.pop();
    }
}

#[test]
fn residual_ratios_distinguish_singletons_exact_zeros_and_rounded_samples() {
    let tiny = f64::from_bits(1);
    let sample = |step, n, precision: &str, before: f64, after: f64| {
        let branch = |value: f64| json!({"finite":n,"zeros":if value==0.{n}else{0},"nan":0,"posinf":0,"neginf":0,"mean":value,"std":0,"rms":value,"abs_max":value});
        let dtype = if precision == "float64" { 3 } else { 0 };
        entry(
            step,
            json!({"name":"residual","source":"probe","kind":"calls","version":1,"entity":"block","reduction":precision,
            "dimensions":{"d0":n,"axis":0,"device":0,"dtype":dtype,"mapping":0,"mode":0,"reader":1,"reader_version":1,"replay":1,"sampling":0},
            "metadata":{"observed_step":step,"order":0,"mask_id":1,"fingerprint":7,"input_dtype":dtype,"sampled":n,"masked":0},
            "value":[branch(before),branch(after)]}),
        )
    };
    let rows = read(
        &[
            sample(1, 4, "float16", 2., 4.),
            sample(2, 4, "float16", 2., 2f64.powi(-24)),
            sample(3, 4, "float16", 2., 0.),
            sample(4, 3, "float64", 2. * tiny, tiny),
            sample(5, 1, "float64", 2. * tiny, tiny),
        ],
        "probes",
        json!({}),
    );
    assert_eq!(rows.len(), 5);
    let ratios = rows
        .iter()
        .map(|x| {
            assert_eq!(x["status"], "available");
            x["value"]["rms_ratio"].clone()
        })
        .collect::<Vec<_>>();
    assert_eq!(json!(ratios), json!([2., null, 0., null, 0.5]));
    assert_eq!(rows[1]["value"]["output"]["rms"], 2f64.powi(-24));
}

#[test]
fn supplied_attention_checks_entropy_mass_and_scales_without_intermediate_overflow() {
    let h = json!({"head":0,"rows":4,"query_len":4,"key_len":2,"masked_rows":0,"invalid_rows":0,"valid_rows":4,"rich_rows":4,"entropy":std::f64::consts::LN_2,"entropy_share":1,"q_stage":2,"k_stage":3,"scale":1e308,"q_rms":1e308,"k_rms":1e-310,"head_dim":4});
    let mut missing = h.clone();
    missing.as_object_mut().unwrap().remove("entropy");
    let mut invalid = h.clone();
    invalid["entropy_share"] = json!(2);
    let mut poor = h.clone();
    poor["entropy"] = json!(0.);
    let rows=[h,missing,invalid,poor].into_iter().enumerate().map(|(step,head)|entry(step as i64,json!({"name":"attention","source":"probe","entity":"block","version":1,"kind":"calls","reduction":"float32",
        "dimensions":{"d0":4,"d1":2,"axis":1,"device":0,"dtype":0,"mapping":0,"mode":0,"reader":3,"reader_version":1,"replay":1,"sampling":0},
        "metadata":{"observed_step":step,"order":0,"fingerprint":7,"mask_id":0},"value":[head]}))).collect::<Vec<_>>();
    let result = read(&rows, "probes", json!({}));
    assert_eq!(result.len(), 4);
    let scale = result[0]["value"]["estimated_scale"].as_f64().unwrap();
    assert!((scale / 2e306 - 1.).abs() < 1e-12);
    for item in &result[1..] {
        assert_eq!(item["status"], "unavailable");
        assert_eq!(item["reason"], "invalid_input");
    }
}

fn assignments(rank: i32, step: i64, values: Value, dimensions: Value, metadata: Value) -> Value {
    let mut d =
        json!({"experts":3,"router_id":2,"config_id":4,"mask_id":8,"expert_set":6,"top_k":1,"stage":0,"scoring":0});
    d.as_object_mut()
        .unwrap()
        .extend(dimensions.as_object().unwrap().clone());
    let mut m = json!({"observed_step":step,"call":0,"eligible":6});
    m.as_object_mut().unwrap().extend(metadata.as_object().unwrap().clone());
    let n = d["experts"].as_u64().unwrap() as usize;
    let mask = values
        .as_array()
        .unwrap()
        .iter()
        .map(|v| !v.is_null())
        .collect::<Vec<_>>();
    let mut r = member(rank, step);
    r["measurements"]=entry(step,json!({"name":"assignments/2","source":"routing","kind":"matrix","version":1,"shape":[n,mask.len()/n],"axes":["expert","field"],"population":"assignments","dtype":"number","mask":mask,"value":values,"dimensions":d,"metadata":m}))["measurements"].clone();
    r
}

#[test]
fn routing_keeps_wide_integral_loss_and_support_through_windows_and_pools() {
    let mut rows = vec![];
    let wide = 9007199254740993_i64;
    for rank in 0..2 {
        for step in 1..=2 {
            rows.push(assignments(
                rank,
                step,
                json!([1, -wide, wide, 0, null, null, 0, null, null]),
                json!({"shard_id":rank,"loss_id":2,"loss_reduction":1,"auxiliary_id":3,"auxiliary_reduction":1}),
                json!({"auxiliary_sum":-wide,"auxiliary_support":wide}),
            ));
        }
    }
    let result = read(&rows, "experts", json!({}));
    for (kind, n, factor) in [
        ("expert_column", 4, 1),
        ("expert_window", 2, 2),
        ("pooled_column", 2, 2),
        ("pooled_window", 1, 4),
    ] {
        let items = result.iter().filter(|x| x["type"] == kind).collect::<Vec<_>>();
        assert_eq!(items.len(), n);
        for item in items {
            for loss in [&item["value"]["auxiliary"], &item["value"]["cells"][0]["loss"]] {
                assert_eq!(loss["sum"], (-wide * factor).to_string());
                assert_eq!(loss["support"], (wide * factor).to_string());
                assert_eq!(loss["mean"], -1.);
            }
        }
    }
}

#[test]
fn router_visits_and_known_empty_support_survive_grouping() {
    let mut rows = vec![];
    for (step, k) in [(1, 1), (2, 2), (3, 1)] {
        let mut r = training(5, step, 1.);
        r["moe"] = json!({"gate":[1,k-1]});
        r["moe_top_k"] = json!({"gate":k});
        rows.push(r);
    }
    let result = read(&rows, "experts", json!({}));
    let windows = result
        .iter()
        .filter(|x| x["type"] == "expert_window")
        .map(|x| (&x["step"], &x["value"]["assignments"]))
        .collect::<Vec<_>>();
    assert_eq!(json!(windows), json!([["1", "1"], ["2", "2"], ["3", "1"]]));
    for mode in [Some(false), Some(true), None] {
        let mut idle = training(5, 1, 1.);
        idle["moe"] = json!({"gate":[0,0]});
        idle["moe_top_k"] = json!({"gate":1});
        if let Some(held) = mode {
            idle["token_entropy"] = json!({"gate":{"mean":null,"tokens":0,"held":held}});
        }
        let readout = read(&[idle], "experts", json!({}));
        for kind in ["expert_column", "expert_window"] {
            let item = one(&readout, kind);
            assert_eq!(item["value"]["entropy_support"], json!(mode.map(|_| "0")));
            assert_eq!(item["value"]["assignments"], "0");
            assert!(item["value"]["token_entropy"].is_null());
            assert_eq!(
                item["inputs"].as_array().unwrap().len(),
                if mode.is_some() { 3 } else { 1 }
            );
        }
    }
}

#[test]
fn same_rank_shards_retain_separate_streams_and_exact_contributor_occurrences() {
    let make = |rank, step, shard, v| assignments(rank, step, v, json!({"shard_id":shard}), json!({"observed_step":9}));
    let rows = [
        make(0, 10, 3, json!([4, 2, 0])),
        make(0, 11, 4, json!([2, 2, 2])),
        make(1, 12, 8, json!([1, 2, 3])),
    ];
    let result = read(&rows, "experts", json!({}));
    let locals = result
        .iter()
        .filter(|x| x["type"] == "expert_window")
        .collect::<Vec<_>>();
    assert_eq!(locals.len(), 3);
    assert!(locals.iter().all(|x| x["value"]["assignments"] == "6"));
    let pool = one(&result, "pooled_window");
    assert_eq!(pool["value"]["assignments"], "18");
    assert_eq!(pool["step"], "9");
    let steps = pool["inputs"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| &x["step"])
        .collect::<Vec<_>>();
    assert_eq!(json!(steps), json!(["10", "11", "12"]));
    let shards = pool["value"]["members"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| &x["shard_id"])
        .collect::<Vec<_>>();
    assert_eq!(json!(shards), json!([3, 4, 8]));
}

#[test]
fn router_weights_require_jointly_possible_rows_masks_and_rounding() {
    let half = (1. + 2f64.powi(-7)) / 2.;
    let case = |step, weights: Vec<Value>, k, bits, metadata: Value| {
        let values = weights.iter().flat_map(|x| [json!(1), x.clone()]).collect::<Vec<_>>();
        assignments(
            0,
            step,
            json!(values),
            json!({"experts":weights.len(),"top_k":k,"has_scores":1}),
            {
                let mut m = json!({"eligible":2,"score_bits":bits});
                m.as_object_mut().unwrap().extend(metadata.as_object().unwrap().clone());
                m
            },
        )
    };
    let pair = |x: f64| vec![json!(x), json!(x), json!(0), json!(x), json!(1. - x), json!(0)];
    let result = read(
        &[
            case(1, vec![json!(0.7), json!(0.7), json!(0.6)], 2, 24, json!({})),
            case(2, vec![json!(1), json!(0.4), json!(0.6)], 2, 24, json!({})),
            case(
                3,
                vec![json!(0.7), Value::Null],
                2,
                24,
                json!({"eligible":1,"masked_logits":1,"entropy_support":1,"max_abs_logit":1,"entropy_sum":0}),
            ),
            case(4, pair(half), 3, 8, json!({})),
            case(5, pair(half + f64::EPSILON), 3, 8, json!({})),
        ],
        "experts",
        json!({}),
    );
    let states = result
        .iter()
        .filter(|x| x["type"] == "expert_column")
        .map(|x| (&x["step"], &x["status"]))
        .collect::<Vec<_>>();
    assert_eq!(
        json!(states),
        json!([
            ["1", "unavailable"],
            ["2", "available"],
            ["3", "unavailable"],
            ["4", "available"],
            ["5", "unavailable"]
        ])
    );
}

#[test]
fn retries_and_replicas_share_one_normalized_routing_claim() {
    let scored = |rank, step, bits: Option<u64>| {
        let mut metadata = json!({"observed_step":8,"eligible":1});
        if let Some(n) = bits {
            metadata["score_bits"] = json!(n)
        }
        assignments(
            rank,
            step,
            json!([1, 0.5, 1, 0.5, 0, 0]),
            json!({"shard_id":8,"replica_id":rank,"top_k":2,"has_scores":1}),
            metadata,
        )
    };
    let mut rows = [scored(0, 9, None), scored(0, 10, Some(24)), scored(1, 11, Some(24))];
    let items = read(&rows, "experts", json!({}));
    let pooled = one(&items, "pooled_window");
    assert_eq!(pooled["value"]["assignments"], "2");
    assert_eq!(pooled["inputs"].as_array().unwrap().len(), 3);
    assert_eq!(pooled["value"]["members"][0]["input_count"], 2);
    rows[2] = scored(1, 11, Some(8));
    let mismatch = read(&rows, "experts", json!({}));
    assert_eq!(
        mismatch
            .iter()
            .filter(|x| x["type"] == "expert_window" && x["value"]["assignments"] == "2")
            .count(),
        2
    );
    assert!(mismatch.iter().all(|x| x["type"] != "pooled_window"));
    rows[1] = scored(0, 10, Some(8));
    let disputed = read(&rows[..2], "experts", json!({}));
    let conflict = one(&disputed, "expert_column");
    assert_eq!(conflict["status"], "unavailable");
    assert_eq!(conflict["inputs"].as_array().unwrap().len(), 2);
}

#[test]
fn masked_routing_loss_requires_valid_owner_even_without_measured_values() {
    for reduction in [1, 3] {
        let row = assignments(
            0,
            1,
            json!([1, null, null, 0, null, null, 0, null, null]),
            json!({"loss_id":7,"loss_reduction":reduction}),
            json!({"eligible":1}),
        );
        let result = read(&[row], "experts", json!({}));
        let col = one(&result, "expert_column");
        if reduction == 1 {
            assert_eq!(col["value"]["assignments"], "1");
            assert!(col["value"]["cells"][0]["loss"].is_null());
        } else {
            assert_eq!(col["status"], "unavailable");
            assert_eq!(col["reason"], "invalid_input");
        }
    }
}

fn paired_sample(step: i64, stage: &str, before: u8, after: u8) -> Value {
    let fixed = |n: f64| json!({"finite":1,"nan":0,"posinf":0,"neginf":0,"zeros":0,"mean":n,"std":0.,"rms":n.abs(),"abs_max":n.abs()});
    let mut metadata =
        json!({"observed_step":step,"order":0,"mask_id":0,"fingerprint":5,"input_dtype":before,"sampled":1,"masked":0});
    if stage == "normalization" {
        metadata["epsilon"] = json!(1e-6);
    }
    entry(
        step + 1,
        json!({"name":stage,"source":"probe","kind":"calls","version":1,"entity":"block","reduction":"float32",
        "dimensions":{"d0":1,"axis":0,"dtype":after,"reader":1,"reader_version":1,"mapping":0,"device":0,"mode":0,"replay":0,"sampling":0},
        "metadata":metadata,"value":[fixed(-65536.),fixed(2f64.powi(-25))]}),
    )
}

fn probe_status(rows: &[Value], available: &[bool]) -> Vec<Value> {
    let results = read(rows, "probes", json!({}));
    assert_eq!(results.len(), available.len());
    for (position, (item, &ok)) in results.iter().zip(available).enumerate() {
        assert_eq!(item["step"], position.to_string(), "{item}");
        assert_eq!(item["inputs"][0]["step"], (position + 1).to_string());
        if ok {
            assert_eq!(item["status"], "available", "{position}: {item}");
            assert!(item["value"].is_object());
        } else {
            assert_eq!(item["status"], "unavailable", "{position}: {item}");
            assert_eq!(item["reason"], "invalid_input");
            assert!(item["value"].is_null());
        }
    }
    results
}

#[test]
fn each_probe_operand_uses_its_own_storage_range_before_reduction() {
    for stage in ["residual", "normalization"] {
        let samples = [
            paired_sample(0, stage, 0, 2),
            paired_sample(1, stage, 2, 0),
            paired_sample(2, stage, 2, 2),
        ];
        let results = probe_status(&samples, &[false, false, true]);
        let pair = &results[2]["value"];
        assert_eq!(pair["input"]["mean"], -65536.);
        assert_eq!(pair["output"]["rms"], 2f64.powi(-25));
        if stage == "residual" {
            assert_eq!(pair["rms_ratio"], 2f64.powi(-41));
        }
    }
}

#[test]
fn paired_probe_quantiles_and_missing_moments_must_fit_the_same_sample() {
    let mut rows = (0..6).map(|i| paired_sample(i, "residual", 2, 2)).collect::<Vec<_>>();
    for (i, row) in rows.iter_mut().enumerate() {
        let entry = &mut row["measurements"]["entries"][0];
        let before = &mut entry["value"][0];
        match i {
            0 => before["p50"] = json!(-65536.),
            1 | 2 => {
                before["p01"] = json!(-65536.);
                before["p50"] = if i == 1 { json!(0.) } else { json!(-65536.) };
                before["p99"] = json!(-65536.);
            }
            3 => entry["metadata"]["masked"] = json!(1),
            4 => {
                before.as_object_mut().unwrap().remove("rms");
            }
            _ => {
                entry["metadata"]["masked"] = json!(1);
                let empty = json!({"zeros":0,"finite":0,"nan":0,"posinf":0,"neginf":0});
                entry["value"] = json!([empty, empty]);
            }
        }
    }
    let data = probe_status(&rows, &[false, false, true, false, false, true]);
    assert_eq!(data[2]["value"]["rms_ratio"], 2f64.powi(-41));
    assert!(data[5]["value"]["rms_ratio"].is_null());
    assert!(data[5]["value"]["output"]["zero_fraction"].is_null());
}

fn distribution_sample(step: i64, kind: &str, edges: Value, counts: &[u64], tails: [u64; 2], facts: Value) -> Value {
    let finite = counts.iter().chain(&tails).sum::<u64>();
    let sampled = finite
        + if kind == "exponent" {
            facts["zeros"].as_u64().unwrap_or(0)
        } else {
            0
        };
    let mut metadata =
        json!({"observed_step":step,"order":0,"mask_id":0,"fingerprint":5,"sampled":sampled,"masked":0,"zeros":0});
    metadata
        .as_object_mut()
        .unwrap()
        .extend(facts.as_object().unwrap().clone());
    entry(
        step + 1,
        json!({"name":"activation","source":"probe","kind":"distribution","version":1,"entity":"block","reduction":"float32","units":kind,
        "dimensions":{"d0":sampled,"axis":0,"dtype":0,"reader":1,"reader_version":1,"mapping":0,"device":0,"mode":0,"replay":0,"sampling":0},
        "metadata":metadata,"value":{"edges":edges,"counts":counts,"finite":finite,"nan":0,"posinf":0,"neginf":0,"underflow":tails[0],"overflow":tails[1]}}),
    )
}

#[test]
fn occupied_bins_and_signed_quantiles_require_representable_probe_values() {
    let bins = |step, edges: Value, n, lo, hi| distribution_sample(step, "value", edges, &[n], [lo, hi], json!({}));
    let half = 2f64.powi(-25);
    let rows = [
        bins(0, json!([0, 65504]), 0, 0, 1),
        bins(1, json!([-65504, 0]), 0, 1, 0),
        bins(2, json!([-half, half]), 1, 0, 0),
        bins(3, json!([65504, 65536]), 1, 0, 0),
    ];
    let result = probe_status(&rows, &[false, false, false, true]);
    assert_eq!(result[3]["value"]["distribution"]["counts"], json!([1]));
    for kind in ["value", "exponent"] {
        let values = [
            65504.,
            -65504.,
            2f64.powi(-24),
            -2f64.powi(-24),
            65536.,
            -65536.,
            half,
            -half,
        ];
        let rows = values
            .into_iter()
            .enumerate()
            .map(|(i, n)| {
                let edges = if kind == "value" {
                    json!([-65536, 65536])
                } else {
                    json!([-25, 16])
                };
                distribution_sample(i as i64, kind, edges, &[1], [0, 0], json!({"p01":n,"p50":n,"p99":n}))
            })
            .collect::<Vec<_>>();
        probe_status(&rows, &[true, true, true, true, false, false, false, false]);
    }
}

#[test]
fn exponent_tails_and_zero_mass_spend_each_quantile_rank_once() {
    let sample = |step, n: u64, zeros: u64, tails: u64, low, middle| {
        distribution_sample(
            step,
            "exponent",
            json!([0, 1]),
            &[n - zeros - tails],
            [0, tails],
            json!({"zeros":zeros,"p01":low,"p50":middle,"p99":1.}),
        )
    };
    let rows = [
        sample(0, 101, 0, 2, -1., 1.),
        sample(1, 101, 0, 3, -1., 1.),
        sample(2, 2, 1, 0, 0., 0.),
        sample(3, 4, 1, 0, 0., 0.),
        sample(4, 4, 2, 0, 0., 0.),
        sample(5, 4, 2, 0, -1., -1.),
        sample(6, 4, 1, 0, -1., -1.),
    ];
    let result = probe_status(&rows, &[true, false, true, false, true, false, true]);
    assert_eq!(result[2]["value"]["zero_fraction"], 0.5);
    assert_eq!(result[2]["value"]["distribution"]["finite"], 1);
}

#[test]
fn signed_mass_and_peak_must_share_one_histogram_with_the_reduction() {
    let stats = |mean| json!({"mean":mean,"abs_max":1.,"std":0.5,"rms":0.5f64.sqrt(),"zeros":1});
    let rows = [
        distribution_sample(0, "value", json!([-1, 0, 1]), &[0, 2], [0, 0], stats(0.5)),
        distribution_sample(1, "value", json!([-1, 0, 1]), &[1, 1], [0, 0], stats(-0.5)),
        distribution_sample(2, "value", json!([-1, 0, 1]), &[1, 1], [0, 0], stats(0.5)),
        distribution_sample(3, "value", json!([-0.5, 0, 0.5]), &[0, 2], [0, 0], stats(0.5)),
        distribution_sample(4, "value", json!([-1, 1, 2]), &[2, 0], [0, 0], stats(0.5)),
        distribution_sample(
            5,
            "value",
            json!([-0.9, 0.9]),
            &[0],
            [2, 2],
            json!({"mean":0.,"abs_max":1.,"std":0.7,"rms":0.7}),
        ),
        distribution_sample(
            6,
            "exponent",
            json!([-8, -3, 0, 1]),
            &[3, 0, 1],
            [0, 0],
            json!({"mean":0.,"abs_max":1.,"std":1.,"rms":1.}),
        ),
        distribution_sample(
            7,
            "value",
            json!([-1, 1]),
            &[1],
            [0, 0],
            json!({"mean":1.,"abs_max":1.,"std":0.01,"rms":1.}),
        ),
    ];
    probe_status(&rows, &[true, true, false, false, false, false, false, false]);
}

#[test]
fn quantile_endpoints_leave_only_unreserved_ranks_for_the_peak() {
    let sample = |step, edges, counts: &[u64]| {
        let n = counts.iter().sum::<u64>() as f64;
        let mean = (n - 99.) / n;
        distribution_sample(
            step,
            "value",
            edges,
            counts,
            [0, 0],
            json!({"mean":mean,"std":(1.+3./n-mean*mean).sqrt(),"rms":(1.+3./n).sqrt(),
            "abs_max":2.,"p01":-1.,"p50":-1.,"p99":1.}),
        )
    };
    let rows = [
        sample(0, json!([-2, 2]), &[100]),
        sample(1, json!([-2, 2, 3]), &[99, 1]),
        sample(2, json!([-2, 2, 3]), &[100, 0]),
        sample(3, json!([-2, 2]), &[99]),
        sample(4, json!([-2, 2, 3]), &[99, 0]),
    ];
    probe_status(&rows, &[true, true, false, false, false]);
}

#[test]
fn occupied_probe_intervals_need_a_float_between_wide_integer_edges() {
    let bound = 1_i64 << 61;
    for x in [1_i64 << 60, -(1_i64 << 60)] {
        let (prev, next) = if x > 0 { (x - 128, x + 256) } else { (x - 256, x + 128) };
        let mut rows = Vec::new();
        let mut expected = Vec::new();
        let mut add = |edges: Value, counts: &[u64], tails, facts: Value, ok| {
            let mut row = distribution_sample(rows.len() as i64, "value", edges, counts, tails, facts);
            let sample = &mut row["measurements"]["entries"][0];
            sample["dimensions"]["dtype"] = json!(3);
            sample["reduction"] = json!("float64");
            rows.push(row);
            expected.push(ok);
        };
        for (lo, hi, ok) in [
            (x + 1, x + 2, false),
            (x - 2, x - 1, false),
            (x, x + 1, true),
            (x - 1, x, true),
            (x + 1, next - 1, false),
            (prev + 1, x - 1, false),
            (x + 1, next, true),
            (prev, x - 1, true),
        ] {
            add(json!([lo, hi]), &[1], [0, 0], json!({}), ok);
        }
        add(json!([x + 1, next, bound]), &[1, 0], [0, 0], json!({}), false);
        add(json!([x + 1, next, bound]), &[0, 1], [0, 0], json!({}), true);
        let point = json!({"p01":x,"p50":x,"p99":x});
        for (edge, above) in [(x - 1, true), (x, false), (x + 1, false)] {
            add(json!([-bound, edge]), &[0], [0, 1], point.clone(), above);
            add(json!([edge, bound]), &[0], [1, 0], point.clone(), edge > x);
        }
        probe_status(&rows, &expected);
    }
    probe_status(
        &[
            distribution_sample(0, "exponent", json!([1.25, 1.75]), &[1], [0, 0], json!({})),
            distribution_sample(1, "exponent", json!([1.25, 2.0]), &[1], [0, 0], json!({})),
        ],
        &[false, true],
    );
}
