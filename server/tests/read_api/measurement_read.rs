//! Exact evidence and bounded projections over a discovered snapshot.
use super::*;

async fn read(address: SocketAddr, query: &str, expected: u16) -> Value {
    let path = format!("/v1/runs/{RUN}/measurements/read?{query}");
    let (status, _, body) = get(address, &path, Some(&address.to_string()), None).await;
    assert_eq!(status, expected, "{body}");
    assert!(body.len() <= 2 * 1024 * 1024);
    serde_json::from_str(&body).unwrap()
}

fn selector(page: &Value, name: &str) -> String {
    let item = page["items"]
        .as_array()
        .unwrap()
        .iter()
        .find(|v| v["name"] == name)
        .unwrap();
    descriptor_selector(page, item)
}

fn descriptor_selector(page: &Value, item: &Value) -> String {
    format!(
        "id={}&rank=0&generation={}",
        item["id"].as_str().unwrap(),
        page["generation"].as_str().unwrap()
    )
}

fn norm(step: i64, value: f64) -> Row {
    Row {
        step,
        grad_norm: Some(value),
        ..Row::default()
    }
}

#[tokio::test]
async fn point_selects_the_original_occurrence() {
    let store = store();
    store
        .part(1, &[norm(9, 99.), norm(11, 100.), norm(10, 0.)], false)
        .await;
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let page = request(address, "", 200).await;
    let q = selector(&page, "grad_norm");
    let hit = read(address, &format!("{q}&mode=point&step=10"), 200).await;
    assert_eq!(hit["generation"], page["generation"]);
    assert_eq!(hit["resolution"], "exact");
    assert_eq!(hit["status"], "available");
    assert_eq!(hit["actual"], json!({"from_step":"10","to_step":"11"}));
    assert_eq!(hit["items"][0]["value"], 0.);
    assert_eq!(hit["items"][0]["precision"], "float64");
    for step in ["8", "12"] {
        let missing = read(address, &format!("{q}&mode=point&step={step}"), 200).await;
        assert_eq!(missing["status"], "no_sample");
        assert_eq!(missing["items"], json!([]));
        assert!(missing["actual"].is_null());
    }
    for step in ["9223372036854775808", "-9223372036854775809", "NaN"] {
        read(address, &format!("{q}&mode=point&step={step}"), 400).await;
    }
}

#[tokio::test]
async fn rollback_keeps_a_historical_pin() {
    let store = store();
    store.order(&[99, 7]).await;
    store
        .part(99, &[norm(9, 9.), norm(10, 10.), norm(11, 11.)], false)
        .await;
    store.part(7, &[norm(10, 100.)], false).await;
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let old = selector(&request(address, "rank=0&attempt=99", 200).await, "grad_norm");
    let now = selector(&request(address, "rank=0&attempt=7", 200).await, "grad_norm");
    for (query, step, value, displaced) in [
        (old.clone(), 9, 9., false),
        (now.clone(), 10, 100., false),
        (format!("{old}&attempt=99"), 10, 10., true),
        (format!("{old}&attempt=99"), 11, 11., true),
    ] {
        let r = read(address, &format!("{query}&mode=point&step={step}"), 200).await;
        assert_eq!(r["items"][0]["value"], value);
        assert_eq!(r["items"][0]["displaced"], displaced);
    }
    for step in [10, 11] {
        let r = read(address, &format!("{old}&mode=point&step={step}"), 200).await;
        assert_eq!(r["status"], "no_sample");
    }
    store.order(&[99, 7, 4, 2]).await;
    store.part(4, &[norm(9, 44.)], false).await;
    store.part(2, &[norm(9, 22.)], false).await;
    assert_eq!(
        read(address, &format!("{old}&attempt=99&mode=point&step=10"), 409).await["error"]["code"],
        "view_changed"
    );
    let fresh = request(address, "", 200).await;
    assert_eq!(fresh["items"].as_array().unwrap().len(), 1);
    let latest = selector(&fresh, "grad_norm");
    assert_eq!(
        read(address, &format!("{latest}&mode=point&step=9"), 200).await["items"][0]["value"],
        22.
    );
}

#[tokio::test]
async fn explicit_merge_keeps_the_winning_scalar_identity() {
    let store = store();
    let scalar = |seq, val| Row {
        step: 10,
        seq,
        scalars: Some(vec![("loss".into(), val)]),
        ..Row::default()
    };
    store.order(&[99, 2]).await;
    store.part(99, &[scalar(None, 1.)], false).await;
    store.scalars(99, &[scalar(Some(7), 7.), scalar(Some(4), 4.)]).await;
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let load = |a| async move {
        let page = request(address, &format!("rank=0&attempt={a}"), 200).await;
        page["items"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| {
                (
                    v["attachment"].as_str().unwrap().to_owned(),
                    format!(
                        "id={}&generation={}&rank=0&mode=point&step=10",
                        v["id"].as_str().unwrap(),
                        page["generation"].as_str().unwrap()
                    ),
                )
            })
            .collect::<std::collections::BTreeMap<_, _>>()
    };
    let keys = load(99).await;
    let exact = &keys["scalar"];
    let ambiguous = read(address, exact, 200).await;
    assert_eq!(ambiguous["status"], "ambiguous");
    assert_eq!(ambiguous["items"], json!([]));
    for seq in [4, 7] {
        let r = read(address, &format!("{exact}&seq={seq}"), 200).await;
        assert_eq!(r["items"][0]["value"], seq as f64);
        assert_eq!(r["items"][0]["seq"], seq.to_string());
    }
    let train = &keys["training"];
    assert_eq!(read(address, train, 200).await["items"][0]["value"], 1.);
    let latest = read(address, &format!("{train}&resolution=latest_scalar"), 200).await;
    assert_eq!(latest["items"][0]["value"], 7.);
    assert_eq!(latest["items"][0]["seq"], "7");
    read(address, &format!("{exact}&resolution=latest_scalar&seq=4"), 400).await;
    store.scalars(2, &[scalar(Some(1), 21.)]).await;
    read(address, exact, 409).await;
    let refreshed = load(99).await;
    let q = &refreshed["training"];
    let latest = read(address, &format!("{q}&resolution=latest_scalar"), 200).await;
    assert_eq!(latest["items"][0]["value"], 21.);
    assert_eq!(latest["items"][0]["attempt"], "2");
    assert_eq!(latest["items"][0]["seq"], "1");
    assert_eq!(
        latest["descriptor"]["id"],
        request(address, "rank=0&attempt=2", 200).await["items"][0]["id"]
    );
    let historic = read(address, &format!("{q}&resolution=latest_scalar&attempt=99"), 200).await;
    assert_eq!(historic["items"][0]["value"], 7.);
}

#[tokio::test]
async fn structured_values_keep_their_support() {
    let store = store();
    let matrix = json!({"name":"map","version":1,"source":"plain","kind":"matrix","shape":[2,2],"axes":["x","y"],"dtype":"float32","population":"all","mask":[false,true,true,true],"value":[null,"nan","inf","-inf"]});
    let hist = json!({"edges":[1,3],"counts":[2],"underflow":1,"overflow":1,"finite":4,"nan":1,"posinf":0,"neginf":0});
    extra(&store,1,12,json!({"measurements":{"version":1,"entries":[
        {"name":"bad","source":"plain","version":9},matrix, matrix,
        {"name":"phase","source":"phases","kind":"span","version":1,"value":{"phase":"wait","start_ns":2,"end_ns":7}},
        {"name":"host","source":"host","kind":"sample","version":1,"value":{"observed_ns":9223372036854775807i64,"host_id":3,"busy_fraction":0.0}},
        {"name":"distribution","source":"plain","version":1,"kind":"distribution","value":hist}
    ],"omissions":[{"name":"hidden","source":"plain","reason":"array_limit"}],"overflow":2}})).await;
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let page = request(address, "", 200).await;
    let q = |name| format!("{}&mode=point&step=12", selector(&page, name));
    let ambiguous = read(address, &q("map"), 200).await;
    assert_eq!(ambiguous["status"], "ambiguous");
    let r = read(address, &format!("{}&ordinal=1", q("map")), 200).await;
    assert_eq!(r["items"][0]["value"], matrix["value"]);
    assert_eq!(r["items"][0]["mask"], matrix["mask"]);
    assert_eq!(r["items"][0]["ordinal"], "1");
    assert_eq!(r["descriptor"]["axes"], matrix["axes"]);
    assert_eq!(r["omitted"], 3);
    let masked = read(address, &format!("{}&ordinal=2&index=0", q("map")), 200).await;
    assert_eq!(masked["items"][0]["mask"], false);
    assert!(masked["items"][0]["value"].is_null());
    let hit = read(address, &format!("{}&ordinal=2&index=3", q("map")), 200).await;
    assert_eq!(hit["items"][0]["value"], "-inf");
    assert_eq!(hit["items"][0]["precision"], "float32");
    assert_eq!(read(address, &q("distribution"), 200).await["items"][0]["value"], hist);
    assert_eq!(
        read(address, &format!("{}&field=counts", q("distribution")), 200).await["status"],
        "unsupported"
    );
    assert_eq!(read(address, &q("phase"), 200).await["items"][0]["end_ns"], "7");
    let host = read(address, &format!("{}&field=busy_fraction", q("host")), 200).await;
    assert_eq!(host["items"][0]["value"], 0.);
    assert_eq!(host["items"][0]["observed_ns"], i64::MAX.to_string());
    assert_eq!(read(address, &q("bad"), 200).await["status"], "unreadable");
    assert_eq!(read(address, &q("hidden"), 200).await["status"], "omitted");
}

#[tokio::test]
async fn delayed_samples_and_calls_keep_scope_and_hide_private_fields() {
    let store = store();
    let activity = json!({"version":1,"source":"nvml","scope":"shared","device":"111111111111111111111abc","sample_id":99123,"observed_at":4.25,
        "clock":"unix_seconds","window":null,"gpu_busy_pct":0,"memory_activity_pct":87,"counters":{"version":1,"observed_at":4.5,"poll_id":8,
        "energy_mj":9007199254740993u64,"lifetime":2},"path":"/private/run"});
    extra(&store,3,10,json!({"system":{"nvml":{"activity":activity},"cuda":{"total":55}},"clipping":{"version":1,"omitted":1,"calls":[
        {"ordinal":1,"source":"torch","algorithm":"norm","scope":"rank","norm":2.0,"limit":1.0,"coefficient":0.5,"outcome":"completed","prompt":"secret"},
        {"ordinal":3,"source":"torch","algorithm":"norm","scope":"rank","norm":"inf","outcome":"failed","token":"secret"}]}})).await;
    extra(
        &store,
        3,
        11,
        json!({"system":{"nvml":{"metric_unavailable":{"power_w":"denied"}}}}),
    )
    .await;
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let page = request(address, "", 200).await;
    let q = |name| format!("{}&mode=point&step=10", selector(&page, name));
    let mut refs = Vec::new();
    for (field, val, time) in [
        ("gpu_busy_pct", json!(0), 4.25),
        ("memory_activity_pct", json!(87), 4.25),
        ("energy_mj", json!("9007199254740993"), 4.5),
    ] {
        let r = read(address, &q(field), 200).await;
        let item = &r["items"][0];
        assert_eq!(item["value"], val);
        assert_eq!(item["observed_at"], time);
        assert_eq!(r["descriptor"]["population"], "shared");
        assert!(item["sample_ref"].as_str().is_some());
        refs.push(item["sample_ref"].clone());
        assert!(!r.to_string().contains("\"sample_id\""));
        assert!(!r.to_string().contains("/private/run"));
    }
    assert_eq!(refs[0], refs[1]);
    assert_eq!(
        read(
            address,
            &format!("{}&mode=point&step=11", selector(&page, "gpu_busy_pct")),
            200
        )
        .await["status"],
        "no_sample"
    );
    assert_eq!(
        read(
            address,
            &format!("{}&mode=point&step=11", selector(&page, "power_w")),
            200
        )
        .await["descriptor"]["reason"],
        "denied"
    );
    let call = page["items"]
        .as_array()
        .unwrap()
        .iter()
        .find(|i| i["family"] == "clipping" && i["status"] == "available")
        .unwrap();
    for (ordinal, norm) in [(1, json!(2.0)), (3, json!("inf"))] {
        let r = read(
            address,
            &format!(
                "rank=0&generation={}&mode=point&step=10&id={}&ordinal={ordinal}",
                page["generation"].as_str().unwrap(),
                call["id"].as_str().unwrap()
            ),
            200,
        )
        .await;
        assert_eq!(r["items"][0]["value"]["norm"], norm);
        assert_eq!(r["omitted"], 1);
        assert!(!r.to_string().contains("secret"));
    }
}

#[tokio::test]
async fn a_legacy_projection_preserves_numeric_precision_and_reports_redaction() {
    let store = store();
    raw_extra(&store,3,5,r#"{"scalars":{"wide":1234567890123456789012345},"training_loss":{"name":"loss","value":"nan","contributions":3},"layers":{"linear":{"mean":1.25}},"grad_norms":{"hidden":0.5},"lr":[0.1,0.2],"moe":{"gate":[2,3]},"probe":{"attention":{"head":{"map":[[0.5,0.75]]}}},"data":{"prompt":"secret","tokens":3}}"#.into()).await;
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let page = request(address, "", 200).await;
    for (name, expected) in [
        ("wide", json!("1234567890123456789012345")),
        ("loss", json!("nan")),
        ("mean", json!(1.25)),
        ("grad_norms", json!(0.5)),
        ("lr", json!(0.1)),
        ("counts", json!([2, 3])),
        ("map", json!([[0.5, 0.75]])),
    ] {
        let r = read(address, &format!("{}&mode=point&step=5", selector(&page, name)), 200).await;
        assert_eq!(r["items"][0]["value"], expected, "{name}");
    }
    let data = read(address, &format!("{}&mode=point&step=5", selector(&page, "data")), 200).await;
    assert!(!data.to_string().contains("secret"));
    assert_eq!(data["items"][0]["value"]["tokens"], 3);
    assert_eq!(data["projection_omitted"], 1);
}

async fn pages(address: SocketAddr, q: &str) -> Vec<Value> {
    let mut out = Vec::new();
    let mut query = q.to_owned();
    let mut seen = std::collections::HashSet::new();
    loop {
        out.push(read(address, &query, 200).await);
        let Some(next) = out.last().unwrap()["next_page_token"].as_str() else {
            break;
        };
        assert!(seen.insert(next.to_owned()) && out.len() < 60);
        query = format!("{q}&page_token={next}");
    }
    out
}

#[tokio::test]
async fn bounded_pages_resume_inside_a_step() {
    let store = store();
    let rows = (0..257).rev().map(|seq| logged(33, seq, "loss")).collect::<Vec<_>>();
    store.scalars(1, &rows).await;
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let key = selector(&request(address, "", 200).await, "loss");
    let q = format!("{key}&mode=rows&from_step=33&to_step=34");
    for limit in [255, 256] {
        let all = pages(address, &format!("{q}&limit={limit}")).await;
        assert_eq!(all.len(), 2);
        assert_eq!(all[0]["items"].as_array().unwrap().len(), limit);
        assert_eq!(all[1]["items"].as_array().unwrap().len(), 257 - limit);
        assert_eq!(all[0]["actual"], json!({"from_step":"33","to_step":"34"}));
        let seq = all
            .iter()
            .flat_map(|r| r["items"].as_array().unwrap())
            .map(|i| i["seq"].as_str().unwrap().parse::<usize>().unwrap())
            .collect::<Vec<_>>();
        assert_eq!(seq, (0..257).rev().collect::<Vec<usize>>());
        let token = all[0]["next_page_token"].as_str().unwrap();
        for params in [
            format!("{q}&limit=3"),
            format!("{q}&limit={limit}&seq=1"),
            format!("{key}&mode=rows&limit={limit}"),
            format!("{}&limit={limit}", q.replace("rank=0", "rank=1")),
        ] {
            assert_eq!(
                read(address, &format!("{params}&page_token={token}"), 409).await["error"]["code"],
                "view_changed"
            );
        }
    }
    read(address, &format!("{q}&limit=257"), 400).await;
    let empty = read(address, &format!("{key}&mode=rows&from_step=30&to_step=33"), 200).await;
    assert_eq!(empty["items"], json!([]));
    assert!(empty["actual"].is_null());
    let entries = (0..257)
        .map(|i| json!({"name":"burst","kind":"scalar","source":"plain","version":1,"value":i}))
        .collect::<Vec<_>>();
    extra(
        &store,
        1,
        99,
        json!({"measurements":{"version":1,"entries":entries,"omissions":[],"overflow":0}}),
    )
    .await;
    let key = selector(&request(address, "", 200).await, "burst");
    let all = pages(address, &format!("{key}&mode=rows")).await;
    assert_eq!(all.len(), 2);
    assert_eq!(all[0]["items"][255]["ordinal"], "255");
    assert_eq!(all[1]["items"][0]["ordinal"], "256");
    assert_eq!(all[1]["items"][0]["value"], 256);
}

#[tokio::test]
async fn byte_limited_pages_never_drop_or_repeat_large_observations() {
    let store = store();
    let grid = vec![12345.; 4096];
    let rows = (0..80).map(|step| norm(step, 0.)).collect::<Vec<_>>();
    let base = batch(3, &rows, false);
    let mut fields = base.schema().fields().to_vec();
    fields.push(Arc::new(Field::new("extra_json", DataType::Utf8, false)));
    let mut columns = base.columns().to_vec();
    let raw=json!({"measurements":{"version":1,"entries":[{"name":"wide","kind":"vector","version":1,"source":"plain","value":grid,"mask":vec![true;4096],"population":"all","shape":[4096],"axes":["expert"],"dtype":"float64"}],"omissions":[],"overflow":0}}).to_string();
    columns.push(Arc::new(StringArray::from(vec![raw; 80])));
    let batch = RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).unwrap();
    store.storage.write_part(RUN, 0, 3, &[batch], 0, 79).await.unwrap();
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let key = selector(&request(address, "", 200).await, "wide");
    let all = pages(address, &format!("{key}&mode=rows")).await;
    assert!(all.len() >= 2);
    let mut next = 0;
    for r in all {
        for item in r["items"].as_array().unwrap() {
            assert_eq!(item["step"], next.to_string());
            assert_eq!(item["value"].as_array().unwrap().len(), 4096);
            assert_eq!(item["mask"].as_array().unwrap().len(), 4096);
            next += 1;
        }
    }
    assert_eq!(next, 80);
}

async fn ready(address: SocketAddr) -> Value {
    let mut query = String::new();
    loop {
        let page = request(address, &query, 200).await;
        if page["scan_in_progress"] == false {
            return page;
        }
        query = format!("page_token={}", page["next_page_token"].as_str().unwrap());
    }
}

#[tokio::test]
async fn envelope_keeps_extrema_without_claiming_an_exact_value() {
    let store = store();
    for step in [0, 1, 2, 333, 334, 335, 336, 337, 338, 339, 999999] {
        let v = match step {
            333 => 88.,
            334 => -7.,
            335 => f64::INFINITY,
            _ => 4.,
        };
        store.part(4, &[norm(step, v)], false).await;
    }
    let counts = Arc::new(Counts::default());
    let counting = Arc::new(Counting {
        inner: store.store.clone(),
        counts: counts.clone(),
    });
    let address = listen(Api::new(config(), counting, "".into())).await;
    let key = selector(&ready(address).await, "grad_norm");
    let initial = counts.gets.load(Ordering::SeqCst);
    let q = format!("{key}&mode=overview&buckets=1024&from_step=0&to_step=1000000");
    let all = pages(address, &q).await;
    assert_eq!(all.len(), 2);
    assert_eq!(all[0]["status"], "scanning");
    assert_eq!(all[0]["items"], json!([]));
    let result = all.last().unwrap();
    assert_eq!(result["thinned"], true);
    assert_eq!(result["items"].as_array().unwrap().len(), 2);
    let b = &result["items"][0];
    assert_eq!(b["count"], 10);
    assert_eq!(b["max"]["value"], 88.);
    assert_eq!(b["max"]["step"], "333");
    assert_eq!(b["min"]["value"], -7.);
    assert_eq!(b["min"]["step"], "334");
    assert_eq!(b["posinf"], 1);
    assert_eq!(result["actual"], json!({"from_step":"0","to_step":"1000000"}));
    assert_eq!(counts.gets.load(Ordering::SeqCst) - initial, 11);
    let exact = read(address, &format!("{key}&mode=point&step=336"), 200).await;
    assert_eq!(exact["items"][0]["value"], 4.);
    assert_eq!(counts.gets.load(Ordering::SeqCst) - initial, 12);
    let token = all[0]["next_page_token"].as_str().unwrap();
    read(address, &format!("{q}&page_token={token}"), 409).await;
    read(address, &format!("{key}&mode=overview&buckets=1025"), 400).await;
}

#[tokio::test]
async fn a_winner_after_a_work_limit_cannot_be_chosen_from_a_prefix() {
    let store = store();
    for seq in 1..=10 {
        let mut value = logged(8, seq, "log");
        value.scalars.as_mut().unwrap()[0].1 = seq as f64;
        store.scalars(5, &[value]).await;
    }
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let key = selector(&ready(address).await, "log");
    let q = format!("{key}&mode=point&step=8");
    let all = pages(address, &format!("{q}&resolution=latest_scalar")).await;
    assert_eq!(all.len(), 2);
    assert!(all[0]["items"].as_array().unwrap().is_empty());
    assert_eq!(all[1]["items"][0]["value"], 10.);
    let chosen = pages(address, &format!("{q}&seq=9")).await;
    assert_eq!(chosen.last().unwrap()["items"][0]["value"], 9.);
    assert_eq!(read(address, &q, 200).await["status"], "ambiguous");
}

#[tokio::test]
async fn tiles_page_both_axes() {
    for (experts, columns) in [(128usize, 256usize), (129, 257)] {
        let store = store();
        let rows = (0..columns).map(|step| norm(step as i64, 0.)).collect::<Vec<_>>();
        let base = batch(3, &rows, false);
        let mut fields = base.schema().fields().to_vec();
        fields.push(Arc::new(Field::new("extra_json", DataType::Utf8, false)));
        let mut parts = base.columns().to_vec();
        let raw=(0..columns).map(|step|{
            let mask=(0..experts).map(|x|x!=step).collect::<Vec<_>>();
            let v=(0..experts).map(|x|mask[x].then_some(step*1000+x)).collect::<Vec<_>>();
            let counts=(0..experts).map(|x|step*1000+x).collect::<Vec<_>>();
            json!({"moe":{"gate":counts},"measurements":{"version":1,"entries":[{"name":"routed","kind":"vector","source":"plain","version":1,"mask":mask,"value":v,"population":"all","dtype":"int64","axes":["expert"],"shape":[experts]}],"omissions":[],"overflow":0}}).to_string()
        }).collect::<Vec<_>>();
        parts.push(Arc::new(StringArray::from(raw)));
        let batch = RecordBatch::try_new(Arc::new(Schema::new(fields)), parts).unwrap();
        store
            .storage
            .write_part(RUN, 0, 3, &[batch], 0, columns as i64 - 1)
            .await
            .unwrap();
        let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
        let discovery = request(address, "", 200).await;
        for name in ["counts", "routed"] {
            let key = selector(&discovery, name);
            let all = pages(address, &format!("{key}&mode=tile")).await;
            let mut seen = std::collections::HashSet::new();
            assert_eq!(all.len(), if experts == 128 { 1 } else { 4 });
            for tile in all {
                assert_eq!(tile["total_experts"], experts);
                let a = tile["expert_from"].as_u64().unwrap() as usize;
                let b = tile["expert_to"].as_u64().unwrap() as usize;
                let items = tile["items"].as_array().unwrap();
                assert!(items.len() <= 256 && b - a <= 128);
                for item in items {
                    let step = item["step"].as_str().unwrap().parse::<usize>().unwrap();
                    for i in a..b {
                        assert!(seen.insert((i, step)));
                        if name == "routed" {
                            assert_eq!(item["mask"][i - a], i != step);
                        }
                        if name == "routed" && i == step {
                            assert_eq!(item["value"][i - a], Value::Null);
                        } else {
                            assert_eq!(item["value"][i - a], step * 1000 + i);
                        }
                    }
                }
            }
            assert_eq!(seen.len(), experts * columns);
        }
        let key = selector(&discovery, "grad_norm");
        read(address, &format!("{key}&mode=tile"), 400).await;
    }
}

#[tokio::test]
async fn a_concurrent_rollback_is_stale_and_a_busy_request_is_not_an_empty_result() {
    let store = store();
    store.part(9, &[norm(4, 1.)], false).await;
    let counts = Arc::new(Counts::default());
    let counting = Arc::new(Counting {
        inner: store.store.clone(),
        counts: counts.clone(),
    });
    let mut cfg = config();
    cfg.busy_after = std::time::Duration::from_millis(100);
    let address = listen(Api::new(cfg, counting, "".into())).await;
    let key = selector(&request(address, "", 200).await, "grad_norm");
    let q = format!("{key}&attempt=9&mode=point&step=4");
    counts.stop_next_part.store(true, Ordering::SeqCst);
    let pin = tokio::spawn({
        let q = q.clone();
        async move { read(address, &q, 409).await }
    });
    tokio::time::timeout(std::time::Duration::from_secs(3), counts.stopped.notified())
        .await
        .unwrap();
    assert_eq!(read(address, &q, 503).await["error"]["code"], "busy");
    store.order(&[9, 4]).await;
    store.part(4, &[norm(4, 11.)], false).await;
    counts.resume.notify_one();
    assert_eq!(pin.await.unwrap()["error"]["code"], "view_changed");
    let fresh = selector(&request(address, "rank=0&attempt=9", 200).await, "grad_norm");
    let r = read(address, &format!("{fresh}&attempt=9&mode=point&step=4"), 200).await;
    assert_eq!(r["items"][0]["value"], 1.);
    assert_eq!(r["items"][0]["displaced"], true);
}

#[tokio::test]
async fn canceling_a_projection_releases_a_blocked_part_and_does_not_scan_the_rest() {
    let store = store();
    for step in 0..4 {
        store.part(9, &[norm(step, 1.)], false).await;
    }
    let counts = Arc::new(Counts::default());
    let counting = Arc::new(Counting {
        inner: store.store.clone(),
        counts: counts.clone(),
    });
    let mut cfg = config();
    cfg.busy_after = std::time::Duration::from_secs(1);
    let address = listen(Api::new(cfg, counting, "".into())).await;
    let key = selector(&request(address, "", 200).await, "grad_norm");
    let initial = counts.gets.load(Ordering::SeqCst);
    counts.stop_next_part.store(true, Ordering::SeqCst);
    let mut stream = tokio::net::TcpStream::connect(address).await.unwrap();
    let get = format!("GET /v1/runs/{RUN}/measurements/read?{key}&mode=overview HTTP/1.1\r\nHost: {address}\r\n\r\n");
    stream.write_all(get.as_bytes()).await.unwrap();
    tokio::time::timeout(std::time::Duration::from_secs(3), counts.stopped.notified())
        .await
        .unwrap();
    socket2::SockRef::from(&stream)
        .set_linger(Some(std::time::Duration::ZERO))
        .unwrap();
    drop(stream);
    let retry = read(address, &format!("{key}&mode=point&step=2"), 200).await;
    assert_eq!(retry["items"][0]["value"], 1.);
    assert_eq!(counts.gets.load(Ordering::SeqCst) - initial, 2);
}

#[tokio::test]
async fn incomplete_history_keeps_an_exact_seq_without_guessing_a_merge() {
    let store = store();
    store.scalars(8, &[logged(9, 4, "score")]).await;
    store.scalars(8, &[logged(9, 7, "score")]).await;
    let dir = store._dir.path().join(format!("runs/{RUN}/rank=0/attempt=8"));
    std::fs::write(dir.join("scalars-00000007-00000007.parquet"), b"unreadable").unwrap();
    write_json(
        store._dir.path(),
        &format!("runs/{RUN}/rank=0/attempts.json"),
        &json!({"attempts":null}),
    );
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let key = selector(&request(address, "rank=0&attempt=8", 200).await, "score");
    let q = format!("{key}&attempt=8&mode=point&step=9");
    let r = read(address, &format!("{q}&seq=4"), 200).await;
    assert_eq!(r["complete"], false);
    assert_eq!(r["items"][0]["value"], 0.);
    assert_eq!(r["missing_ranges"][0]["domain"], "seq");
    assert!(r["missing_ranges"][0].get("indexed_columns").is_none());
    assert_eq!(r["missing_ranges"][1]["domain"], "attempts");
    for resolution in ["latest_scalar", "exact"] {
        let r = read(address, &format!("{q}&resolution={resolution}"), 200).await;
        assert_eq!(r["status"], "unavailable");
        assert_eq!(r["items"], json!([]));
    }
}

#[tokio::test]
async fn signed_limits_use_exact_half_open_extents() {
    let store = store();
    store
        .part(i64::MAX, &[norm(i64::MIN, 1.), norm(i64::MAX, 2.)], false)
        .await;
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let key = selector(&request(address, "", 200).await, "grad_norm");
    for (step, value) in [(i64::MIN, 1.), (i64::MAX, 2.)] {
        let response = read(address, &format!("{key}&step={step}&mode=point"), 200).await;
        assert_eq!(response["actual"]["from_step"], step.to_string());
        assert_eq!(response["actual"]["to_step"], (i128::from(step) + 1).to_string());
        assert_eq!(response["items"][0]["attempt"], i64::MAX.to_string());
        assert_eq!(response["items"][0]["value"], value);
    }
}

#[tokio::test]
async fn pages_count_a_shared_omission_once_even_when_split_mid_row() {
    let store = store();
    extra(&store,1,10,json!({"clipping":{"version":1,"calls":[{"ordinal":1,"source":"torch","norm":1.0},{"ordinal":2,"source":"torch","norm":0.0}],"omitted":4}})).await;
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let page = request(address, "", 200).await;
    let matched = page["items"]
        .as_array()
        .unwrap()
        .iter()
        .find(|v| v["status"] == "available")
        .unwrap();
    let q = format!(
        "id={}&rank=0&generation={}&mode=rows&limit=1",
        matched["id"].as_str().unwrap(),
        page["generation"].as_str().unwrap()
    );
    let all = pages(address, &q).await;
    assert_eq!(all.len(), 2);
    assert_eq!(all[0]["omitted"], 4);
    assert_eq!(all[1]["omitted"], 0);
    assert_eq!(all[1]["items"][0]["omitted"], 4);
    assert_eq!(matched["omitted"], 0);
    assert_eq!(all[1]["descriptor"]["omitted"], 0);
    let gap = page["items"]
        .as_array()
        .unwrap()
        .iter()
        .find(|v| v["status"] != "available")
        .unwrap();
    assert_eq!(gap["omitted"], 4);
    let q = format!(
        "id={}&rank=0&generation={}&mode=rows",
        gap["id"].as_str().unwrap(),
        page["generation"].as_str().unwrap()
    );
    let gap = read(address, &q, 200).await;
    assert_eq!(gap["descriptor"]["omitted"], 4);
    assert_eq!(gap["items"][0]["omitted"], 4);
}

#[tokio::test]
async fn typed_selector_rejects_wrong_projection_and_withholds_an_unknown_summary() {
    let store = store();
    extra(&store,1,5,json!({"grad_norm":7.,"data":{"prompt":"private"},"measurements":{"version":1,"entries":[{"name":"ordered","kind":"calls","source":"plain","version":1,"value":[{"ordinal":97,"norm":1}]}],"omissions":[],"overflow":0}})).await;
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let page = request(address, "", 200).await;
    let q = |name| format!("{}&mode=point&step=5", selector(&page, name));
    for name in ["ordered", "grad_norm"] {
        read(address, &format!("{}&index=0", q(name)), 400).await;
    }
    let summary = read(address, &q("data"), 200).await;
    assert_eq!(summary["status"], "unsupported");
    assert_eq!(summary["complete"], false);
    assert!(!summary.to_string().contains("private"));
    let calls = read(address, &q("ordered"), 200).await;
    assert_eq!(calls["items"][0]["value"], json!([{"ordinal":97,"norm":1}]));
}

#[tokio::test]
async fn full_overview_uses_a_fixed_bucket_ceiling_and_preserves_wide_integer_order() {
    let store = store();
    let input = (0..2048).map(|i| norm(i, i as f64)).collect::<Vec<_>>();
    store.part(3, &input, false).await;
    extra(&store, 3, 3000, json!({"scalars":{"v":9007199254740993i64}})).await;
    extra(&store, 3, 3001, json!({"scalars":{"v":9007199254740992i64}})).await;
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let page = request(address, "", 200).await;
    let norm = selector(&page, "grad_norm");
    let r = read(address, &format!("{norm}&mode=overview"), 200).await;
    assert_eq!(r["items"].as_array().unwrap().len(), 1024);
    assert_eq!(r["items"][1023]["max"]["step"], "2047");
    assert_eq!(r["items"][0]["actual"]["to_step"], "2");
    let v = selector(&page, "v");
    let r = read(address, &format!("{v}&mode=overview&buckets=1"), 200).await;
    assert_eq!(r["items"][0]["min"]["value"], "9007199254740992");
    assert_eq!(r["items"][0]["max"]["value"], "9007199254740993");
}

#[tokio::test]
async fn unreadable_occurrences_stay_paged_and_impossible_omissions_are_unknown() {
    let store = store();
    let rows = (0..6).map(|step| norm(step, 1.)).collect::<Vec<_>>();
    let base = batch(1, &rows, false);
    let mut fields = base.schema().fields().to_vec();
    fields.push(Arc::new(Field::new("extra_json", DataType::Utf8, false)));
    let mut parts = base.columns().to_vec();
    parts.push(Arc::new(StringArray::from(vec!["bad"; 6])));
    let batch = RecordBatch::try_new(Arc::new(Schema::new(fields)), parts).unwrap();
    store.storage.write_part(RUN, 0, 1, &[batch], 0, 5).await.unwrap();
    extra(
        &store,
        1,
        7,
        json!({"measurements":{"version":1,"entries":[],"omissions":[{}],"overflow":u64::MAX}}),
    )
    .await;
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let d = request(address, "", 200).await;
    let key = selector(&d, "extra_json");
    let all = pages(address, &format!("{key}&mode=rows&limit=2")).await;
    let actual = all
        .iter()
        .flat_map(|r| r["items"].as_array().unwrap())
        .map(|v| v["step"].as_str().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(actual, ["0", "1", "2", "3", "4", "5"]);
    let bad = selector(&d, "measurements");
    let r = read(address, &format!("{bad}&mode=point&step=7"), 200).await;
    assert_eq!(r["status"], "unreadable");
    assert_eq!(r["omitted"], Value::Null);
    let norm = selector(&d, "grad_norm");
    let r = read(address, &format!("{norm}&mode=point&step=3"), 200).await;
    assert_eq!(r["items"][0]["value"], 1.);
    assert_eq!(r["complete"], false);
}

#[tokio::test]
async fn envelope_omission_counts_follow_the_source_row_and_absent_fields_stay_empty() {
    let store = store();
    extra(
        &store,
        1,
        4,
        json!({"measurements":{"version":1,"entries":[
        {"name":"delay","source":"plain","version":1,"kind":"sample","value":{"observed_ns":1,"seconds":3}},
        {"name":"delay","source":"plain","version":1,"kind":"sample","value":{"observed_ns":2,"seconds":5}}
    ],"omissions":[],"overflow":3}}),
    )
    .await;
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let key = selector(&request(address, "", 200).await, "delay");
    let r = read(address, &format!("{key}&mode=overview&field=seconds"), 200).await;
    assert_eq!(r["omitted"], 3);
    assert_eq!(r["items"][0]["max"]["ordinal"], "1");
    let missing = read(address, &format!("{key}&mode=point&step=4&ordinal=1&field=other"), 200).await;
    assert_eq!(missing["status"], "no_sample");
    assert_eq!(missing["actual"], Value::Null);
    assert_eq!(missing["items"], json!([]));
}

#[tokio::test]
async fn a_router_stat_is_never_selected_from_a_different_column_with_the_same_name() {
    let store = store();
    extra(
        &store,
        1,
        4,
        json!({"moe_stats":{"gate":{"moe_unassigned":2}},"moe_unassigned":{"gate":"private"}}),
    )
    .await;
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let page = request(address, "", 200).await;
    let stat = page["items"]
        .as_array()
        .unwrap()
        .iter()
        .find(|v| v["status"] == "available")
        .unwrap();
    let q = format!(
        "id={}&rank=0&generation={}&mode=point&step=4",
        stat["id"].as_str().unwrap(),
        page["generation"].as_str().unwrap()
    );
    let result = read(address, &q, 200).await;
    assert_eq!(result["items"][0]["value"], 2);
    assert!(!result.to_string().contains("private"));
}

#[tokio::test]
async fn clip_labels_follow_the_reader_vocabulary_including_search_and_do_not_hide_the_norm() {
    let store = store();
    let calls=["torch","accelerate","manual","explicit","custom","worker01.lab.example"].iter().enumerate().map(|(i,s)|{
        let mut call=json!({"ordinal":i+1,"source":s,"source_version":"2.6.0","dtype":"float32","algorithm":"norm","scope":"rank","norm":1.25});
        if i==5{for field in ["algorithm","dtype","scope","source_version"]{call[field]=json!("node32.lab.example");}}
        call
    }).collect::<Vec<_>>();
    extra(
        &store,
        1,
        2,
        json!({"clipping":{"version":1,"omitted":0,"calls":calls}}),
    )
    .await;
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let page = request(address, "", 200).await;
    assert_eq!(page["items"].as_array().unwrap().len(), 6);
    assert!(!page.to_string().contains("lab.example"));
    assert_eq!(request(address, "q=worker01", 200).await["items"], json!([]));
    let mut seen = 0;
    for desc in page["items"].as_array().unwrap() {
        let q = format!(
            "id={}&rank=0&mode=point&step=2&generation={}",
            desc["id"].as_str().unwrap(),
            page["generation"].as_str().unwrap()
        );
        let res = read(address, &q, 200).await;
        let item = &res["items"][0];
        assert_eq!(item["value"]["norm"], 1.25);
        if desc["source"].is_null() {
            assert_eq!(desc["label_omitted"], true);
            assert_eq!(res["projection_omitted"], 1);
            assert!(!res.to_string().contains("lab.example"));
        } else {
            seen += 1;
            assert_eq!(desc["source"], item["value"]["source"]);
            assert_eq!(desc["source_version"], "2.6.0");
        }
    }
    assert_eq!(seen, 5);
}

#[tokio::test]
async fn only_the_norm_inherits_the_call_dtype() {
    let store = store();
    for (step, dtype) in ["float32", "bfloat16", "float16", "float64"].into_iter().enumerate() {
        extra(&store,1,step as i64,json!({"clipping":{"version":1,"omitted":0,"calls":[{"ordinal":1,"source":"torch","source_version":"2.6.0","norm":2.0,"limit":1.0,"dtype":dtype}]}})).await;
    }
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let page = request(address, "", 200).await;
    for desc in page["items"].as_array().unwrap() {
        let key = format!(
            "id={}&rank=0&generation={}",
            desc["id"].as_str().unwrap(),
            page["generation"].as_str().unwrap()
        );
        let step = desc["first"]["step"].as_str().unwrap();
        let norm = read(address, &format!("{key}&mode=point&step={step}&field=norm"), 200).await;
        assert_eq!(norm["items"][0]["precision"], desc["dtype"]);
        let limit = read(address, &format!("{key}&mode=point&step={step}&field=limit"), 200).await;
        assert_eq!(limit["items"][0]["precision"], "float64");
        let chart = read(address, &format!("{key}&mode=overview&field=norm"), 200).await;
        assert_eq!(chart["items"][0]["max"]["precision"], desc["dtype"]);
    }
}

#[tokio::test]
async fn untrusted_envelopes_cannot_claim_omission_counts() {
    let store = store();
    extra(&store,7,1,json!({"clipping":{"version":9,"omitted":5,"calls":[]},"measurements":{"version":9,"entries":[],"omissions":[],"overflow":5}})).await;
    extra(&store,7,2,json!({"clipping":{"version":1,"omitted":7,"calls":[{"ordinal":0}]},"measurements":{"version":1,"entries":[],"omissions":false,"overflow":7}})).await;
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let page = request(address, "", 200).await;
    assert_eq!(page["items"].as_array().unwrap().len(), 4);
    for item in page["items"].as_array().unwrap() {
        let q = format!(
            "id={}&rank=0&mode=rows&generation={}",
            item["id"].as_str().unwrap(),
            page["generation"].as_str().unwrap()
        );
        let r = read(address, &q, 200).await;
        assert_eq!(r["status"], "unreadable");
        assert_eq!(r["omitted"], Value::Null);
        assert_eq!(r["items"][0]["omitted"], Value::Null);
        assert_eq!(item.get("omitted"), Some(&Value::Null));
        assert_eq!(r["descriptor"].get("omitted"), Some(&Value::Null));
    }
}

#[tokio::test]
async fn mixed_hardware_and_weight_rows_report_withheld_evidence() {
    let store = store();
    let flags = json!(["hw_slowdown", "hw_thermal", "0x400"]);
    for (step, throttle, weights) in [
        (0, flags.clone(), json!(["layer"])),
        (1, json!(["0x1XYZ"]), json!(true)),
        (2, json!(["sw_power_cap"]), json!(["next"])),
    ] {
        extra(
            &store,
            1,
            step,
            json!({"system":{"nvml":{"throttle":throttle}},"weights_unchanged":weights}),
        )
        .await;
    }
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let inventory = request(address, "", 200).await;
    for (name, value) in [("throttle", flags), ("weights_unchanged", json!(["layer"]))] {
        let q = selector(&inventory, name);
        let r = read(address, &format!("{q}&mode=rows"), 200).await;
        assert_eq!(r["items"][0]["value"], value);
        assert_ne!(r["items"][1]["status"], "available");
        assert_eq!(r["items"][2]["status"], "available");
        assert_eq!(r["complete"], false);
        assert_eq!(r["projection_omitted"], 1);
        assert!(!r.to_string().contains("1XYZ"));
        let clean = read(address, &format!("{q}&mode=rows&to_step=1"), 200).await;
        assert_eq!(clean["complete"], true);
        assert_eq!(clean["projection_omitted"], 0);
    }
}

#[tokio::test]
async fn partial_skip_retains_both_counts_and_rejects_an_invalid_pair() {
    let store = store();
    for (step, part) in [
        (0, json!({"skipped":1,"of":2})),
        (1, json!({"skipped":2,"of":2})),
        (2, json!({"skipped":0,"of":1})),
        (3, json!({"skipped":1})),
    ] {
        extra(&store, 7, step, json!({"step_skipped_part":part})).await;
    }
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let page = request(address, "", 200).await;
    let mut n = 0;
    for v in page["items"].as_array().unwrap() {
        let q = format!(
            "id={}&rank=0&generation={}",
            v["id"].as_str().unwrap(),
            page["generation"].as_str().unwrap()
        );
        let r = read(address, &format!("{q}&mode=rows"), 200).await;
        for item in r["items"].as_array().unwrap() {
            n += 1;
            if item["step"] == "0" {
                assert_eq!(item["value"], json!({"skipped":1,"of":2}));
                assert_eq!(item["status"], "available");
            } else {
                assert_eq!(item["status"], "unreadable");
                assert!(item["value"].is_null());
            }
        }
    }
    assert_eq!(n, 4);
}

#[tokio::test]
async fn a_baseline_is_neither_zero_nor_an_observation_in_an_envelope() {
    let store = store();
    for (step, cpu) in [
        (0, json!({"reason":"baseline","observed_ns":2})),
        (1, json!({"busy_fraction":0.0,"observed_ns":5})),
    ] {
        extra(&store,7,step,json!({"measurements":{"version":1,"entries":[
            {"name":"host_cpu","source":"host","version":1,"kind":"sample","value":cpu},
            {"name":"process","source":"host","version":1,"kind":"sample","value":{"cpu_reason":"reset","rss_bytes":56,"observed_ns":7}},
            {"name":"duration","source":"phases","version":1,"kind":"span","value":{"phase":"wait","start_ns":2,"end_ns":3}}
        ],"omissions":[],"overflow":0}})).await;
    }
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let inv = request(address, "", 200).await;
    let host = selector(&inv, "host_cpu");
    let process = selector(&inv, "process");
    for (key, field, why, time) in [
        (&host, "busy_fraction", "baseline", "2"),
        (&process, "cpu_percent", "reset", "7"),
    ] {
        let point = read(address, &format!("{key}&mode=point&step=0&field={field}"), 200).await;
        assert_eq!(point["status"], "unavailable");
        assert_eq!(point["items"][0]["reason"], why);
        assert_eq!(point["items"][0]["observed_ns"], time);
        let r = read(address, &format!("{key}&mode=overview&field={field}&to_step=1"), 200).await;
        assert!(r["actual"].is_null());
        assert_eq!(r["items"], json!([]));
        assert_eq!(r["support_gap"]["reason"], why);
        assert_eq!(r["support_gap"]["observed_ns"], time);
    }
    let mixed = read(address, &format!("{host}&mode=overview&field=busy_fraction"), 200).await;
    assert_eq!(mixed["actual"], json!({"from_step":"1","to_step":"2"}));
    assert_eq!(mixed["items"][0]["min"]["value"], 0.);
    assert_eq!(mixed["projection_omitted"], 1);
    assert_eq!(mixed["complete"], false);
    let rss = read(address, &format!("{process}&mode=point&step=0&field=rss_bytes"), 200).await;
    assert_eq!(rss["items"][0]["value"], 56);
    let span = selector(&inv, "duration");
    assert_eq!(
        read(address, &format!("{span}&mode=point&step=0&field=phase"), 200).await["status"],
        "unsupported"
    );
    assert_eq!(
        read(address, &format!("{span}&mode=point&step=0&field=other"), 200).await["status"],
        "no_sample"
    );
}

#[tokio::test]
async fn continuations_bind_open_endpoints_even_at_integer_limits() {
    let store = store();
    for step in 0..9 {
        store.part(1, &[norm(step, step as f64)], false).await;
    }
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let key = selector(&ready(address).await, "grad_norm");
    for mode in ["overview&buckets=9", "rows&limit=3"] {
        let open = format!("{key}&mode={mode}");
        let explicit = format!("{open}&from_step={}", i64::MIN);
        for (original, changed) in [(&open, &explicit), (&explicit, &open)] {
            let first = read(address, original, 200).await;
            let tok = first["next_page_token"].as_str().unwrap();
            read(address, &format!("{changed}&page_token={tok}"), 409).await;
            let last = read(address, &format!("{original}&page_token={tok}"), 200).await;
            if mode.starts_with("overview") {
                assert_eq!(last["requested_buckets"], 9);
                for bucket in last["items"].as_array().unwrap() {
                    let int = |key: &Value| key.as_str().unwrap().parse::<i128>().unwrap();
                    assert!(int(&bucket["range"]["from_step"]) <= int(&bucket["actual"]["from_step"]));
                    assert!(int(&bucket["actual"]["to_step"]) <= int(&bucket["range"]["to_step"]));
                }
            }
        }
    }
}

async fn broken_extra(store: &Store, attempt: i64, seq: i64, step: i64) {
    let rows = batch(
        attempt,
        &[Row {
            seq: Some(seq),
            step,
            ..Row::default()
        }],
        false,
    );
    let mut fields = rows.schema().fields().to_vec();
    fields.push(Arc::new(Field::new("extra_json", DataType::Utf8, false)));
    let mut columns = rows.columns().to_vec();
    columns.push(Arc::new(StringArray::from(vec!["{"])));
    let malformed = RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).unwrap();
    store
        .storage
        .write_scalars(RUN, 0, attempt, &[malformed], seq, seq)
        .await
        .unwrap();
}

#[tokio::test]
async fn unreadable_columns_compete_only_when_their_occurrence_could_win() {
    let store = store();
    store.order(&[8, 1]).await;
    store.scalars(8, &[logged(9, 4, "z")]).await;
    broken_extra(&store, 8, 5, 9).await;
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let q = selector(&ready(address).await, "z");
    for suffix in ["", "&resolution=latest_scalar"] {
        let result = read(address, &format!("{q}&mode=point&step=9{suffix}"), 200).await;
        assert_eq!(result["status"], "unavailable");
        assert_eq!(result["items"], json!([]));
    }
    let exact = read(address, &format!("{q}&mode=point&step=9&seq=4"), 200).await;
    assert_eq!(exact["items"][0]["seq"], "4");
    assert_eq!(exact["complete"], false);
    store.scalars(8, &[logged(9, 7, "z")]).await;
    broken_extra(&store, 8, 8, 10).await;
    let q = selector(&ready(address).await, "z");
    let merged = read(address, &format!("{q}&mode=point&step=9&resolution=latest_scalar"), 200).await;
    assert_eq!(merged["items"][0]["seq"], "7");
    broken_extra(&store, 1, 1, 9).await;
    let q = selector(&ready(address).await, "z");
    let merged = read(address, &format!("{q}&mode=point&step=9&resolution=latest_scalar"), 200).await;
    assert_eq!(merged["status"], "unavailable");
    let pin = read(
        address,
        &format!("{q}&mode=point&step=9&resolution=latest_scalar&attempt=8"),
        200,
    )
    .await;
    assert_eq!(pin["items"][0]["seq"], "7");
}

async fn ordinates(store: &Store, start: i64, values: &[String]) {
    let rows = values
        .iter()
        .enumerate()
        .map(|(i, _)| norm(start + i as i64, 1.))
        .collect::<Vec<_>>();
    let base = batch(7, &rows, false);
    let mut fields = base.schema().fields().to_vec();
    fields.push(Arc::new(Field::new("extra_json", DataType::Utf8, false)));
    let mut columns = base.columns().to_vec();
    let data = values
        .iter()
        .map(|v| format!(r#"{{"scalars":{{"wide":{v}}}}}"#))
        .collect::<Vec<_>>();
    columns.push(Arc::new(StringArray::from(data)));
    let batch = RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).unwrap();
    store
        .storage
        .write_part(RUN, 0, 7, &[batch], start, start + rows.len() as i64 - 1)
        .await
        .unwrap();
}

#[tokio::test]
async fn a_wide_integer_extremum_is_compared_exactly_against_float_neighbors() {
    let store = store();
    let huge = format!("1{}", "0".repeat(400));
    let values = [
        "9223372036854775808.0",
        "9223372036854775809",
        "-9223372036854775810",
        "-9223372036854775808.0",
        "1.0",
        huge.as_str(),
        "1e300",
    ];
    ordinates(&store, 0, &values.map(|s| s.to_owned())).await;
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let key = selector(&ready(address).await, "wide");
    let get = |to| format!("{key}&mode=overview&buckets=1&to_step={to}");
    let short = read(address, &get(5), 200).await;
    assert_eq!(short["items"][0]["count"], 5);
    assert_eq!(short["items"][0]["max"]["value"], values[1]);
    assert_eq!(short["items"][0]["min"]["value"], values[2]);
    let all = read(address, &get(7), 200).await;
    assert_eq!(all["items"][0]["max"]["value"], huge);
    assert_eq!(all["items"][0]["min"]["step"], "2");
    assert_eq!(all["projection_omitted"], 0);
    assert_eq!(all["complete"], true);
}

#[tokio::test]
async fn adjacent_buckets_merge_without_losing_early_or_late_extrema() {
    let store = store();
    let big = "9".repeat(4300);
    for group in 0..15 {
        let values = (group * 60..group * 60 + 60)
            .map(|i| match i {
                0 => format!("-{big}"),
                899 => big.clone(),
                _ if i < 480 => i.to_string(),
                _ => "1".repeat(4300),
            })
            .collect::<Vec<_>>();
        ordinates(&store, group * 60, &values).await;
    }
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let key = selector(&ready(address).await, "wide");
    let all = pages(address, &format!("{key}&mode=overview&buckets=899")).await;
    assert_eq!(all.len(), 2);
    let r = all.last().unwrap();
    let bins = r["items"].as_array().unwrap();
    assert_eq!(bins.iter().map(|b| b["count"].as_u64().unwrap()).sum::<u64>(), 900);
    assert_eq!(bins.first().unwrap()["min"]["value"], format!("-{big}"));
    assert_eq!(bins.last().unwrap()["max"]["value"], big);
    assert_eq!(r["requested_buckets"], 899);
    assert!(r["effective_buckets"].as_u64().unwrap() < 899);
    assert_eq!(r["projection_omitted"], 0);
    assert_eq!(r["thinned"], true);
    for pair in bins.windows(2) {
        assert_eq!(pair[0]["range"]["to_step"], pair[1]["range"]["from_step"]);
    }
}

#[tokio::test]
async fn unsigned_device_totals_preserve_the_high_bit_in_an_overview() {
    let store = store();
    for (step, n) in [(0, 1), (1, u64::MAX - 1)] {
        let activity = json!({"version":1,"source":"nvml","scope":"shared","device":"111111111111111111111abc","sample_id":step,"observed_at":4.25,
            "clock":"unix_seconds","window":null,"counters":{"version":1,"observed_at":4.5,"poll_id":step,"energy_mj":n,"lifetime":2}});
        extra(&store, 7, step, json!({"system":{"nvml":{"activity":activity}}})).await;
    }
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let key = selector(&ready(address).await, "energy_mj");
    let r = read(address, &format!("{key}&mode=overview&buckets=1"), 200).await;
    assert_eq!(r["items"][0]["count"], 2);
    assert_eq!(r["items"][0]["max"]["value"], (u64::MAX - 1).to_string());
}

#[tokio::test]
async fn known_unrelated_or_displaced_parts_cannot_affect_one_pinned_read() {
    let store = store();
    store.order(&[99, 7]).await;
    for seq in 0..10 {
        store.scalars(99, &[logged(9, seq, "score")]).await;
    }
    store.part(99, &[norm(10, 2.)], false).await;
    store.part(7, &[norm(10, 3.)], false).await;
    let counts = Arc::new(Counts::default());
    let counting = Arc::new(Counting {
        inner: store.store.clone(),
        counts: counts.clone(),
    });
    let address = listen(Api::new(config(), counting, "".into())).await;
    ready(address).await;
    let original = request(address, "rank=0&attempt=99", 200).await;
    let key = selector(&original, "score");
    let initial = counts.gets.load(Ordering::SeqCst);
    let r = read(address, &format!("{key}&mode=point&step=9&seq=7"), 200).await;
    assert_eq!(r["items"][0]["seq"], "7");
    assert_eq!(counts.gets.load(Ordering::SeqCst) - initial, 1);
    let train = selector(&original, "grad_norm");
    let r = read(address, &format!("{train}&mode=point&step=10"), 200).await;
    assert_eq!(r["status"], "no_sample");
    assert_eq!(counts.gets.load(Ordering::SeqCst) - initial, 1);
    let held = read(address, &format!("{train}&mode=point&step=10&attempt=99"), 200).await;
    assert_eq!(held["items"][0]["value"], 2.);
    assert_eq!(counts.gets.load(Ordering::SeqCst) - initial, 2);
}

#[tokio::test]
async fn indexed_columns_preserve_the_step_of_a_refusal_in_a_mixed_part() {
    for scalar in [true, false] {
        let store = store();
        let mut good = logged(9, 1, "score");
        if !scalar {
            good.seq = None;
        }
        let bad = Row {
            step: 10,
            seq: scalar.then_some(2),
            ..Row::default()
        };
        let rows = batch(7, &[good, bad], false);
        let mut fields = rows.schema().fields().to_vec();
        fields.push(Arc::new(Field::new("extra_json", DataType::Utf8, false)));
        let mut columns = rows.columns().to_vec();
        columns.push(Arc::new(StringArray::from(vec!["{}", "{"])));
        let mixed = RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).unwrap();
        let (domain, first, last) = if scalar {
            store.storage.write_scalars(RUN, 0, 7, &[mixed], 1, 2).await.unwrap();
            ("seq", "1", "2")
        } else {
            store.storage.write_part(RUN, 0, 7, &[mixed], 9, 10).await.unwrap();
            ("step", "9", "10")
        };
        let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
        let catalog = ready(address).await;
        let gap = &catalog["missing_ranges"][0];
        assert_eq!(gap["domain"], domain);
        assert_eq!(gap["first"], first);
        assert_eq!(gap["last"], last);
        assert_eq!(gap["indexed_columns"], true);
        assert_eq!(catalog["scan_complete"], false);
        let score = selector(&catalog, "score");
        for (step, status) in [(9, "available"), (10, "unavailable")] {
            let result = read(
                address,
                &format!("{score}&mode=point&step={step}&resolution=latest_scalar"),
                200,
            )
            .await;
            assert_eq!(result["status"], status);
            assert_eq!(result["complete"], false);
            assert_eq!(result["missing_ranges"], catalog["missing_ranges"]);
        }
    }
}

#[tokio::test]
async fn a_column_gap_in_the_same_part_survives_a_work_continuation() {
    let store = store();
    let rows = batch(
        7,
        &[
            logged(9, 1, "score"),
            Row {
                seq: Some(2),
                step: 9,
                ..Row::default()
            },
        ],
        false,
    );
    let mut fields = rows.schema().fields().to_vec();
    fields.push(Arc::new(Field::new("extra_json", DataType::Utf8, false)));
    let mut columns = rows.columns().to_vec();
    columns.push(Arc::new(StringArray::from(vec!["{}", "{"])));
    let mixed = RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).unwrap();
    store.storage.write_scalars(RUN, 0, 7, &[mixed], 1, 2).await.unwrap();
    for seq in 3..12 {
        broken_extra(&store, 7, seq, 9).await;
    }
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let key = selector(&ready(address).await, "score");
    let exact = read(address, &format!("{key}&mode=point&step=9&seq=1"), 200).await;
    assert_eq!(exact["items"][0]["value"], 0.);
    let q = format!("{key}&mode=point&step=9&resolution=latest_scalar");
    let all = pages(address, &q).await;
    assert_eq!(all.len(), 2);
    assert_eq!(all[0]["status"], "scanning");
    assert_eq!(all[1]["status"], "unavailable");
    store.scalars(7, &[logged(9, 12, "score")]).await;
    read(address, &q, 409).await;
    let fresh = selector(&ready(address).await, "score");
    let merged = pages(address, &format!("{fresh}&mode=point&step=9&resolution=latest_scalar")).await;
    assert_eq!(merged.last().unwrap()["items"][0]["seq"], "12");
    for reply in merged {
        assert_eq!(reply["missing_ranges"][0]["indexed_columns"], true);
        assert_eq!(reply["complete"], false);
    }
}

fn changed_call(comparison: &str, changed: bool) -> Value {
    json!({"ordinal":1,"source":"torch","outcome":"completed","scope":"rank","gradients":"present",
        "norm":2.0,"limit":1.0,"dtype":"float32","changed":changed,"comparison":comparison})
}

#[tokio::test]
async fn a_clipping_change_keeps_its_population_through_selection_and_extrema() {
    let store = store();
    for step in 0..4 {
        let comparison = if step % 2 == 0 { "sample" } else { "all" };
        let call = changed_call(comparison, step >= 2);
        extra(
            &store,
            7,
            step,
            json!({"clipping":{"version":1,"omitted":0,"calls":[call]}}),
        )
        .await;
    }
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let page = ready(address).await;
    let items = page["items"].as_array().unwrap();
    assert_eq!(items.len(), 2);
    for (comparison, first, other) in [("sample", "0", 1), ("all", "1", 0)] {
        let descriptor = items.iter().find(|d| d["comparison"] == comparison).unwrap();
        let id = descriptor_selector(&page, descriptor);
        let rows = read(address, &format!("{id}&mode=rows&field=changed"), 200).await;
        assert_eq!(rows["descriptor"]["comparison"], comparison);
        assert_eq!(rows["items"].as_array().unwrap().len(), 2);
        for (i, item) in rows["items"].as_array().unwrap().iter().enumerate() {
            assert_eq!(item["comparison"], comparison);
            assert_eq!(item["value"], i == 1);
            assert_eq!(item["precision"], "bool");
        }
        let point = format!("{id}&mode=point&step={first}&ordinal=1");
        let whole = read(address, &point, 200).await;
        assert_eq!(whole["items"][0]["value"]["comparison"], comparison);
        assert_eq!(whole["items"][0]["value"]["changed"], false);
        let flag = read(address, &format!("{point}&field=changed"), 200).await;
        assert_eq!(flag["items"][0]["comparison"], comparison);
        assert_eq!(flag["items"][0]["value"], false);
        let wrong = read(
            address,
            &format!("{id}&mode=point&step={other}&ordinal=1&field=changed"),
            200,
        )
        .await;
        assert_eq!(wrong["status"], "no_sample");
        let range = read(address, &format!("{id}&mode=overview&field=changed&buckets=1"), 200).await;
        let bucket = &range["items"][0];
        assert_eq!(bucket["count"], 2);
        for (extremum, changed) in [("min", false), ("max", true)] {
            assert_eq!(bucket[extremum]["comparison"], comparison);
            assert_eq!(bucket[extremum]["value"], changed);
        }
        let norm = read(address, &format!("{id}&mode=overview&field=norm&buckets=1"), 200).await;
        assert_eq!(norm["items"][0]["min"]["value"], 2.0);
        assert!(norm["items"][0]["min"].get("comparison").is_none());
    }
}

#[tokio::test]
async fn unsupported_changes_withhold_both_members_but_keep_the_norm() {
    let store = store();
    let mut calls = Vec::new();
    for (name, value) in [
        ("outcome", json!("failed")),
        ("outcome", json!("attempted")),
        ("parameters", json!([])),
        ("gradients", json!("none")),
        ("source", json!("manual")),
        ("source", json!("dev.lab.example")),
        ("scope", json!("partial")),
        ("changed", json!(0)),
        ("comparison", json!("private.example")),
        ("changed", Value::Null),
        ("comparison", Value::Null),
    ] {
        let mut call = changed_call("sample", false);
        call[name] = value;
        call["ordinal"] = json!(calls.len() + 1);
        calls.push(call);
    }
    extra(
        &store,
        7,
        0,
        json!({"clipping":{"version":1,"omitted":0,"calls":calls}}),
    )
    .await;
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let page = ready(address).await;
    let mut count = 0;
    for d in page["items"].as_array().unwrap() {
        assert!(d.get("comparison").is_none());
        let key = descriptor_selector(&page, d);
        let all = read(address, &format!("{key}&mode=rows"), 200).await;
        for item in all["items"].as_array().unwrap() {
            count += 1;
            assert!(item["value"].get("changed").is_none());
            assert!(item["value"].get("comparison").is_none());
            assert_eq!(item["value"]["norm"], 2.0);
            assert_eq!(item["projection_omitted"], true);
        }
        for field in ["changed", "comparison"] {
            let q = format!("{key}&field={field}");
            let hidden = read(address, &format!("{q}&mode=rows"), 200).await;
            assert_eq!(hidden["status"], "unsupported");
            assert!(hidden["actual"].is_null());
            let overview = read(address, &format!("{q}&mode=overview"), 200).await;
            assert_eq!(overview["items"], json!([]));
            assert_eq!(overview["support_gap"]["status"], "unsupported");
            assert_eq!(overview["complete"], false);
        }
        let norm = read(address, &format!("{key}&field=norm&mode=rows"), 200).await;
        assert_eq!(norm["items"][0]["value"], 2.0);
        assert_eq!(norm["items"][0]["precision"], "float32");
        assert_eq!(norm["complete"], false);
    }
    assert_eq!(count, calls.len());
}

#[tokio::test]
async fn clipping_field_support_distinguishes_absence_from_explicit_null() {
    let store = store();
    let mut calls = Vec::new();
    for (i, mode) in ["absent", "null", "whole", "value", "custom", "invalid-parameters"]
        .iter()
        .enumerate()
    {
        let mut call = changed_call("all", true);
        call["ordinal"] = json!(i + 1);
        match *mode {
            "absent" => {
                call.as_object_mut().unwrap().remove("changed");
            }
            "null" => call["changed"] = Value::Null,
            "whole" => {
                call["scope"] = json!("whole");
                call["source"] = json!("explicit");
                call["parameters"] = json!([0]);
            }
            "value" => {
                call["algorithm"] = json!("value");
                call["source"] = json!("accelerate");
            }
            "custom" => {
                call["algorithm"] = json!("custom");
                call["source"] = json!("custom");
            }
            _ => call["parameters"] = json!(["hidden.example"]),
        }
        calls.push(call);
    }
    extra(
        &store,
        7,
        2,
        json!({"clipping":{"version":1,"omitted":0,"calls":calls}}),
    )
    .await;
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let page = ready(address).await;
    let mut seen = 0;
    for d in page["items"].as_array().unwrap() {
        let id = descriptor_selector(&page, d);
        let rows = read(address, &format!("{id}&mode=rows"), 200).await;
        assert!(!rows.to_string().contains("hidden.example"));
        for item in rows["items"].as_array().unwrap() {
            let ordinal = item["ordinal"].as_str().unwrap();
            seen += 1;
            let point = read(
                address,
                &format!("{id}&mode=point&step=2&ordinal={ordinal}&field=changed"),
                200,
            )
            .await;
            match ordinal {
                "1" => assert_eq!(point["status"], "no_sample"),
                "2" => assert_eq!(point["status"], "unsupported"),
                _ => {
                    assert_eq!(point["items"][0]["value"], true);
                    assert_eq!(point["items"][0]["comparison"], "all");
                    assert_eq!(point["descriptor"]["comparison"], "all");
                }
            }
        }
    }
    assert_eq!(seen, 6);
}

async fn check_omission_totals(last: i64, split: bool) {
    let store = store();
    let counts = [i64::MAX, i64::MAX, last];
    let records = counts.map(|n| json!({"measurements":{"version":1,"entries":[],"omissions":[],"overflow":n}}));
    if split {
        for (step, entry) in records.into_iter().enumerate() {
            extra(&store, 7, step as i64, entry).await;
        }
    } else {
        let rows = [0, 1, 2].map(|step| Row { step, ..Row::default() });
        let batch = measurement_rows(
            batch(7, &rows, false),
            None,
            records.into_iter().map(|v| v.to_string()).collect(),
        );
        store.storage.write_part(RUN, 0, 7, &[batch], 0, 2).await.unwrap();
    }
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let page = ready(address).await;
    let descriptor = &page["items"][0];
    assert_eq!(descriptor["count"], 3);
    let key = selector(&page, "measurements");
    let sum = if last == 1 { json!(u64::MAX) } else { Value::Null };
    assert_eq!(descriptor.get("omitted"), Some(&sum));
    let exact = if last == 1 {
        json!(u64::MAX.to_string())
    } else {
        Value::Null
    };
    for mode in ["rows", "overview"] {
        let data = read(address, &format!("{key}&mode={mode}"), 200).await;
        assert_eq!(data["descriptor"].get("omitted"), Some(&exact));
        assert_eq!(data.get("omitted"), Some(&exact));
        let part = read(address, &format!("{key}&mode={mode}&to_step=2"), 200).await;
        assert_eq!(part["omitted"], (u64::MAX - 1).to_string());
        assert_eq!(part["descriptor"]["omitted"], exact);
    }
    let point = read(address, &format!("{key}&mode=point&step=0"), 200).await;
    assert_eq!(point["omitted"], i64::MAX.to_string());
    assert_eq!(point["items"][0]["omitted"], i64::MAX.to_string());
}

#[tokio::test]
async fn omission_totals_distinguish_overflow_within_a_part() {
    for last in [1, 2, i64::MAX] {
        check_omission_totals(last, false).await;
    }
}

#[tokio::test]
async fn omission_totals_distinguish_overflow_when_parts_merge() {
    for last in [1, 2, i64::MAX] {
        check_omission_totals(last, true).await;
    }
}

#[tokio::test]
async fn an_invalid_numeric_clip_field_is_withheld_independently_of_comparison() {
    let store = store();
    let mut call = changed_call("sample", false);
    call["norm"] = Value::Null;
    call["private_extra"] = json!(23);
    extra(
        &store,
        7,
        1,
        json!({"clipping":{"version":1,"omitted":0,"calls":[call]}}),
    )
    .await;
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let key = selector(&ready(address).await, "calls");
    for (field, status) in [
        ("norm", "unsupported"),
        ("private_extra", "no_sample"),
        ("coefficient", "no_sample"),
        ("limit", "available"),
        ("changed", "available"),
    ] {
        let r = read(address, &format!("{key}&mode=point&step=1&field={field}"), 200).await;
        assert_eq!(r["status"], status);
        assert_eq!(r["complete"], false);
        if field == "limit" {
            assert_eq!(r["items"][0]["value"], 1.0);
        }
        if field == "changed" {
            assert_eq!(r["items"][0]["value"], false);
        }
    }
}

#[tokio::test]
async fn one_untrusted_count_keeps_the_sum_unknown_and_other_rows_independent() {
    let store = store();
    for (step, omissions) in [(0, json!([{}])), (1, Value::Null), (2, json!([{}]))] {
        extra(
            &store,
            7,
            step,
            json!({"measurements":{"version":1,"entries":[],"omissions":omissions,"overflow":2}}),
        )
        .await;
    }
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let page = ready(address).await;
    let d = page["items"]
        .as_array()
        .unwrap()
        .iter()
        .find(|d| d["reason"] == "invalid")
        .unwrap();
    let key = descriptor_selector(&page, d);
    assert_eq!(d["count"], 3);
    assert_eq!(d.get("omitted"), Some(&Value::Null));
    let r = read(address, &format!("{key}&mode=rows"), 200).await;
    assert_eq!(r["descriptor"].get("omitted"), Some(&Value::Null));
    assert_eq!(r.get("omitted"), Some(&Value::Null));
    assert_eq!(r["items"][0]["omitted"], 3);
    assert_eq!(r["items"][1].get("omitted"), Some(&Value::Null));
    assert_eq!(r["items"][2]["omitted"], 3);
    let first = read(address, &format!("{key}&mode=point&step=0"), 200).await;
    assert_eq!(first["omitted"], 3);
    assert_eq!(first["descriptor"].get("omitted"), Some(&Value::Null));
}

#[tokio::test]
async fn investigation_activity_keeps_step_and_observation_clocks_separate() {
    let store = store();
    let base = batch(3, &[norm(3, 1.)], false);
    let mut fields = base.schema().fields().to_vec();
    let mut columns = base.columns().to_vec();
    fields.push(Arc::new(Field::new("ts", DataType::Float64, false)));
    columns.push(Arc::new(Float64Array::from(vec![1100.75])));
    fields.push(Arc::new(Field::new("system_json", DataType::Utf8, false)));
    columns.push(Arc::new(StringArray::from(vec![json!({"nvml":{"activity":{
        "version":1,"source":"nvml","scope":"shared","device":"111111111111111111111abc","sample_id":1,
        "observed_at":1100.0,"clock":"unix_seconds","window":null,"gpu_busy_pct":0,"memory_activity_pct":87
    }}})
    .to_string()])));
    let batch = RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).unwrap();
    store.storage.write_part(RUN, 0, 3, &[batch], 3, 3).await.unwrap();
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let page = request(address, "", 200).await;
    for (field, value) in [("gpu_busy_pct", 0), ("memory_activity_pct", 87)] {
        for mode in ["point&step=3", "rows"] {
            let q = format!("{}&mode={mode}", selector(&page, field));
            let r = read(address, &q, 200).await;
            let hit = &r["items"][0];
            assert_eq!(hit["observed_at"], 1100.);
            assert_eq!(hit["value"], value);
            assert_eq!(hit["step_ts"], 1100.75);
        }
    }
}

#[tokio::test]
async fn investigation_update_projects_only_skip_evidence_and_preserves_unreadable() {
    let store = store();
    let raw = [
        r#"{"step_skipped_by":"scaler","step_skipped_part":{"skipped":1,"of":2,"label":"secret"}}"#,
        r#"{"step_skipped_by":"optimizer","step_skipped_from":"optimizer","step_skipped_not_read":"secret","scaler_applied":"secret"}"#,
        r#"{"step_skipped_by":"secret"}"#,
        r#"{"step_skipped_part":{"skipped":true,"of":2}}"#,
        "bad",
        "{}",
    ];
    let rows = (0..6).map(|step| norm(step, 1.)).collect::<Vec<_>>();
    let base = batch(1, &rows, false);
    let mut fields = base.schema().fields().to_vec();
    let mut columns = base.columns().to_vec();
    fields.push(Arc::new(Field::new("step_skipped", DataType::Boolean, false)));
    columns.push(Arc::new(arrow::array::BooleanArray::from(vec![true; 6])));
    fields.push(Arc::new(Field::new("extra_json", DataType::Utf8, false)));
    columns.push(Arc::new(StringArray::from(raw.to_vec())));
    let batch = RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).unwrap();
    store.storage.write_part(RUN, 0, 1, &[batch], 0, 5).await.unwrap();
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let page = request(address, "", 200).await;
    let q = selector(&page, "step_skipped");
    let r = read(address, &format!("{q}&mode=rows"), 200).await;
    let items = &r["items"];
    let partial = json!({"step_skipped_by":"scaler","step_skipped_part":{"skipped":1,"of":2}});
    assert_eq!(items[0]["update"], partial);
    assert_eq!(
        items[1]["update"],
        json!({"step_skipped_by":"optimizer","step_skipped_from":"optimizer","step_skipped_not_read":true,"scaler_applied":true})
    );
    for i in 2..=4 {
        assert_eq!(items[i]["value"], true);
        assert_eq!(items[i]["update"], json!({"unreadable":true}));
    }
    assert_eq!(items[5]["update"], json!({}));
    assert!(!r.to_string().contains("secret"));
    let hit = read(address, &format!("{q}&mode=point&step=0"), 200).await;
    assert_eq!(hit["items"][0]["update"], partial);
}

#[tokio::test]
async fn investigation_no_call_requires_a_complete_empty_envelope() {
    let store = store();
    for (step, record) in [
        (0, json!({"clipping":{"version":1,"calls":[],"omitted":0}})),
        (1, json!({"clipping":{"version":1,"calls":[],"omitted":1}})),
        (
            2,
            json!({"clipping":{"version":1,"calls":[],"omitted":0,"incomplete":"buffer"}}),
        ),
        (
            3,
            json!({"clip_grad_norm":1.0,"clipping":{"version":1,"calls":[],"omitted":0}}),
        ),
        (4, json!({"clip_grad_norm":1.0})),
    ] {
        extra(&store, 7, step, record).await;
    }
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let page = request(address, "", 200).await;
    let q = selector(&page, "no_call");
    let rows = read(address, &format!("{q}&mode=rows"), 200).await;
    assert_eq!(rows["items"][0]["step"], "0");
    assert_eq!(rows["items"][0]["value"], true);
    assert_eq!(rows["items"][0]["ordinal"], Value::Null);
    assert_eq!(rows["items"].as_array().unwrap().len(), 1);
}

#[tokio::test]
async fn investigation_denied_activity_preserves_the_observation_and_step_times() {
    let store = store();
    extra(
        &store,
        7,
        26,
        json!({"ts":1106.5,"system":{"nvml":{"activity":{
            "version":1,"source":"nvml","scope":"shared","device":"111111111111111111111abc","sample_id":12,
            "observed_at":1103.25,"clock":"unix_seconds","window":null,"unavailable":{"gpu_busy_pct":"denied","memory_activity_pct":"denied"}
        }}}}),
    )
    .await;
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let page = request(address, "", 200).await;
    let q = selector(&page, "gpu_busy_pct");
    let r = read(address, &format!("{q}&mode=point&step=26"), 200).await;
    let item = &r["items"][0];
    assert_eq!(item["reason"], "denied");
    assert_eq!(item["observed_at"], 1103.25);
    assert_eq!(item["step_ts"], 1106.5);
    assert!(item.get("value").is_none());
    assert!(item.get("sample_id").is_none());
    assert!(item["sample_ref"].is_string());
    assert_eq!(item.get("window"), Some(&Value::Null));
    let memory = selector(&page, "memory_activity_pct");
    let pair = read(address, &format!("{memory}&mode=rows&from_step=26&to_step=27"), 200).await;
    assert_eq!(pair["items"][0]["sample_ref"], item["sample_ref"]);
}

#[tokio::test]
async fn investigation_omitted_owner_is_distinct_from_invalid_factor_inputs() {
    let store = store();
    for (step, more) in [(0, json!({})), (1, json!({"coefficient":false}))] {
        let mut call = json!({"ordinal":2,"source":"torch","scope":"rank","algorithm":"norm","source_version":"2.6.0",
            "outcome":"completed","dtype":"float32","gradients":"present","norm":2.,"norm_type":2.,"limit":1.,
            "optimizer":true,"group":-1,"parameters":["secret"]});
        call.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
        extra(
            &store,
            7,
            step,
            json!({"clipping":{"version":1,"calls":[call],"omitted":1}}),
        )
        .await;
    }
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let page = request(address, "", 200).await;
    let item = page["items"]
        .as_array()
        .unwrap()
        .iter()
        .find(|d| d["family"] == "clipping" && d["status"] == "available")
        .unwrap();
    let q = descriptor_selector(&page, item);
    let rows = read(address, &format!("{q}&mode=rows"), 200).await;
    assert!(!rows.to_string().contains("secret"));
    assert_eq!(rows["items"][0]["factor_inputs_invalid"], false);
    assert_eq!(rows["items"][1]["factor_inputs_invalid"], true);
}

#[tokio::test]
async fn recorded_probe_heads_and_attention_expose_numeric_support_without_notes() {
    let store = store();
    let head = json!({"positions":2,"nonfinite_positions":1,"vocab":32,"calls":1,"input_dtype":"float32",
        "weight_dtype":"bfloat16","mean":-1.0,"norm":4.0,"log_z":3.0,"gap":0.1,"gap_relative":null});
    let attention = json!({"rows":6,"masked_rows":2,"invalid_rows":1,"query_len":3,"key_len":4,
        "entropy":[0.0,"nan"],"entropy_share":[0.0,"nan"],"max_logit":[1.0,"-inf"]});
    let mut probe = json!({"head":head,"attention":{"block":attention}});
    probe["head"]["module"] = json!("output");
    probe["head"]["found_by"] = json!("private-note");
    probe["attention"]["block"]["unused"] = json!({"secret":"private-note"});
    extra(&store, 1, 3, json!({"probe":probe})).await;
    extra(
        &store,
        1,
        4,
        json!({"probe":{"head":{"module":"output","not_read":"private-note","positions":0,
        "nonfinite_positions":1,"overflow_positions":2,"calls":1,"vocab":32}}}),
    )
    .await;
    extra(
        &store,
        1,
        5,
        json!({"probe":{"head":{"module":"output","mean":"private-note"},
        "attention":{"block":{"entropy":[1.0,"private-note"]}}}}),
    )
    .await;
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let page = request(address, "q=probe", 200).await;
    assert!(!page.to_string().contains("private-note"));
    let pick = |name: &str, status: &str| {
        let item = page["items"]
            .as_array()
            .unwrap()
            .iter()
            .find(|v| v["name"] == name && v["status"] == status)
            .unwrap();
        descriptor_selector(&page, item)
    };
    for (name, expected) in [("attention", attention), ("head", head)] {
        let q = pick(name, "available");
        let reply = read(address, &format!("{q}&mode=point&step=3"), 200).await;
        assert!(!reply.to_string().contains("private-note"));
        assert_eq!(reply["items"][0]["value"], expected);
        let q = pick(name, "unreadable");
        let bad = read(address, &format!("{q}&mode=point&step=5"), 200).await;
        assert!(!bad.to_string().contains("private-note"));
        assert_eq!(bad["items"][0]["status"], "unreadable");
    }
    let q = pick("head", "available");
    let reply = read(address, &format!("{q}&mode=point&step=4"), 200).await;
    assert!(!reply.to_string().contains("private-note"));
    assert_eq!(
        reply["items"][0]["value"],
        json!({"positions":0,"nonfinite_positions":1,"overflow_positions":2,"calls":1,"vocab":32,"not_read":true})
    );
}

#[tokio::test]
async fn probe_identity_and_counts_require_integer_tokens_before_browser_decoding() {
    let store = store();
    raw_extra(&store, 1, 2, r#"{"measurements":{"version":1,"entries":[
        {"source":"probe","name":"head","kind":"calls","entity":"ok","version":1,"metadata":{"observed_step":4,"order":0},"value":[{"outcome":0,"cause":0}]},
        {"source":"probe","name":"head","kind":"calls","entity":"float","version":1,"metadata":{"observed_step":4.0,"order":0},"value":[{"outcome":0,"cause":0}]},
        {"source":"probe","name":"head","kind":"calls","entity":"order","version":1,"metadata":{"observed_step":4,"order":0e0},"value":[{"outcome":0,"cause":0}]},
        {"source":"probe","name":"head","kind":"calls","entity":"count","version":1,"metadata":{"observed_step":4,"order":0},"value":[{"outcome":0,"cause":0.0}]},
        {"source":"probe","name":"activation","kind":"calls","entity":"input","version":1,"metadata":{"fingerprint":4e0},"value":[]}
    ],"omissions":[],"overflow":0}}"#.into()).await;
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let page = request(address, "q=probe", 200).await;
    let items = page["items"].as_array().unwrap();
    for entity in ["ok", "float", "order", "count", "input"] {
        let item = items.iter().find(|v| v["entity"] == entity).unwrap();
        let expected = if entity == "ok" { "available" } else { "unreadable" };
        assert_eq!(item["status"], expected);
        let q = descriptor_selector(&page, item);
        let result = read(address, &format!("{q}&mode=point&step=2"), 200).await;
        assert_eq!(result["items"][0]["status"], expected);
        if entity != "ok" {
            assert!(result["items"][0].get("value").is_none());
        }
    }
}

#[tokio::test]
async fn probe_summary_inconsistency_is_withheld_without_losing_a_sibling() {
    let store = store();
    extra(
        &store,
        1,
        5,
        json!({"probe":{"head":{"positions":0,"nonfinite_positions":1,"vocab":3,"calls":1,"gap":0.1},
        "attention":{"wide":{"entropy":[0.3,0.2],"max_logit":[1.0]},
        "masked":{"rows":2,"masked_rows":2,"invalid_rows":1,"entropy":[0.0]},
        "mapbad":{"map":[[1.0,-0.1]]},
        "zero":{"rows":2,"masked_rows":1,"invalid_rows":1,"entropy":["nan"],"map":[[0,0]]},
        "positive":{"rows":1,"masked_rows":1,"map":[[1,0]]},"old":{"max_logit":[1.0,2.0]}},
        "histograms":{"reversed":{"lo":2.0,"hi":1.0,"counts":[1,2],"nonfinite":0},
        "mass":{"lo":0.0,"hi":1.0,"counts":[1,1],"finite":1,"nonfinite":0},
        "empty":{"lo":0.0,"hi":0.0,"counts":[0,0],"nonfinite":3}}}}),
    )
    .await;
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let page = request(address, "q=probe", 200).await;
    for (name, entity, status) in [
        ("head", Value::Null, "unreadable"),
        ("attention", json!("wide"), "unreadable"),
        ("attention", json!("masked"), "unreadable"),
        ("map", json!("mapbad"), "unreadable"),
        ("map", json!("zero"), "available"),
        ("attention", json!("zero"), "available"),
        ("map", json!("positive"), "unreadable"),
        ("histogram", json!("mass"), "unreadable"),
        ("histogram", json!("reversed"), "unreadable"),
        ("histogram", json!("empty"), "available"),
        ("attention", json!("old"), "available"),
    ] {
        let item = page["items"]
            .as_array()
            .unwrap()
            .iter()
            .find(|v| v["name"] == name && v["entity"] == entity)
            .unwrap();
        assert_eq!(item["status"], status, "{item}");
        let q = descriptor_selector(&page, item);
        let reply = read(address, &format!("{q}&mode=point&step=5"), 200).await;
        assert_eq!(reply["items"][0]["status"], status);
    }
}

#[tokio::test]
async fn probe_visible_logit_survives_an_invalid_query_without_entropy_or_probability() {
    let store = store();
    let attention = json!({"rows":1,"masked_rows":0,"invalid_rows":1,"query_len":1,"key_len":2,
        "entropy":["nan"],"entropy_share":["nan"],"max_logit":[1.0]});
    let mut probe = json!({"attention":{"input":attention,
        "masked":{"rows":1,"masked_rows":1,"invalid_rows":0,"max_logit":[1.0]},
        "unsupported":{"rows":1,"masked_rows":0,"invalid_rows":1,"entropy":[0.0]}}});
    probe["attention"]["input"]["map"] = json!([[0., 0.]]);
    extra(&store, 1, 5, json!({"probe":probe})).await;
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let page = request(address, "q=probe", 200).await;
    for (entity, name, value) in [
        ("input", "attention", attention),
        ("input", "max_logit", json!([1.0])),
        ("input", "map", json!([[0., 0.]])),
        ("masked", "attention", Value::Null),
        ("unsupported", "attention", Value::Null),
    ] {
        let item = page["items"]
            .as_array()
            .unwrap()
            .iter()
            .find(|i| i["name"] == name && i["entity"] == entity)
            .unwrap();
        let status = if value.is_null() { "unreadable" } else { "available" };
        assert_eq!(item["status"], status, "{item}");
        let q = descriptor_selector(&page, item);
        let reply = read(address, &format!("{q}&mode=point&step=5"), 200).await;
        assert_eq!(reply["items"][0]["status"], status);
        assert_eq!(reply["items"][0]["value"], value);
    }
}

#[tokio::test]
async fn probe_constant_histogram_retains_center_mass_when_half_width_rounds_away() {
    let store = store();
    let x = 2f64.powi(54);
    let mut histograms = json!({});
    for (name, v, bins) in [
        ("positive", x, [0, 0, 2, 0]),
        ("negative", -x, [0, 0, 2, 0]),
        ("wrong_bin", x, [0, 2, 0, 0]),
        ("ordinary", 1., [0, 0, 2, 0]),
    ] {
        histograms[name] = json!({"lo":v, "hi":v, "counts":bins, "nonfinite":1});
    }
    extra(&store, 1, 5, json!({"probe":{"histograms":histograms}})).await;
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let page = request(address, "q=probe", 200).await;
    for name in ["positive", "negative", "wrong_bin", "ordinary"] {
        let item = page["items"]
            .as_array()
            .unwrap()
            .iter()
            .find(|i| i["name"] == "histogram" && i["entity"] == name)
            .unwrap();
        let valid = matches!(name, "positive" | "negative");
        let status = if valid { "available" } else { "unreadable" };
        assert_eq!(item["status"], status, "{item}");
        let q = descriptor_selector(&page, item);
        let reply = read(address, &format!("{q}&mode=point&step=5"), 200).await;
        assert_eq!(reply["items"][0]["status"], status);
        if valid {
            assert_eq!(reply["items"][0]["value"], histograms[name]);
        }
    }
}

#[tokio::test]
async fn frozen_comparisons_keep_changed_positions_but_withhold_private_fields_and_failures() {
    let store = store();
    let example = json!({"since":2, "positions_changed":1, "positions_compared":2,
        "norm_changed":false, "first_position":0, "max_abs_diff":1.0});
    let mut safe = example.clone();
    safe["unexpected"] = json!("private value");
    extra(
        &store,
        1,
        3,
        json!({"frozen_weights":{"v":1, "watched":2,"compared":2, "baselined":0, "samples":2,
            "positions":4, "elements":100, "changed":2, "parameters":{"w":safe,"password":example},
            "refused":{"unread":"private reason"}}}),
    )
    .await;
    extra(
        &store,
        1,
        4,
        json!({"frozen_weights":{"v":1, "unavailable":"private failure","positions":0,"changed":0}}),
    )
    .await;
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let page = ready(address).await;
    let mut steps = Vec::new();
    for descriptor in page["items"].as_array().unwrap() {
        if descriptor["name"] != "frozen_check" {
            continue;
        }
        let key = descriptor_selector(&page, descriptor);
        let answer = read(address, &format!("{key}&mode=rows"), 200).await;
        assert!(!answer.to_string().contains("private"));
        for row in answer["items"].as_array().unwrap() {
            steps.push(row["step"].clone());
            if row["step"] == "3" {
                assert_eq!(row["value"]["positions"], 4);
                assert_eq!(row["value"]["elements"], 100);
                assert_eq!(row["value"]["changed"], 2);
                assert_eq!(row["value"]["parameters"], json!({"w":example}));
                assert_eq!(row["projection_omitted"], true);
                assert_eq!(descriptor["refused_count"], 1);
            } else {
                assert_eq!(row["status"], "unavailable");
                assert!(row.get("value").is_none());
            }
        }
    }
    assert_eq!(steps.len(), 2);
    assert!(steps.contains(&json!("3")) && steps.contains(&json!("4")));
}

#[tokio::test]
async fn optimizer_observations_require_integer_identities_but_keep_wide_magnitudes() {
    let store = store();
    let header = json!({"observed_step":0,"group":1,"revision":1,"shard":0,"trainable":true,
        "dtype":32,"size":2,"count":2,"pre_l2":9_007_199_254_740_993i64,"grad_l2":1.0,"scale":1.0,"pre_clip":true});
    for step in 1..=4 {
        let mut data = header.clone();
        if step == 2 {
            data["observed_step"] = json!(1.0);
        } else if step == 3 {
            data["revision"] = json!(2.0);
        } else if step == 4 {
            data["dtype"] = json!(32.0);
        }
        extra(
            &store,
            1,
            step,
            json!({"measurements":{"version":1,"entries":[{
            "name":"parameter","source":"optimizer","kind":"calls","entity":"projection_weight",
            "version":1,"value":[data,{"alias_id":4}]}],"omissions":[],"overflow":0}}),
        )
        .await;
    }
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let key = selector(&ready(address).await, "parameter");
    let rows = read(address, &format!("{key}&mode=rows"), 200).await;
    let items = rows["items"].as_array().unwrap();
    assert_eq!(items.len(), 4);
    for sample in items {
        if sample["step"] == "1" {
            assert_eq!(sample["value"][0]["pre_l2"], "9007199254740993");
            assert_eq!(sample["value"][0]["grad_l2"], 1.0);
            assert_eq!(sample["value"][0]["observed_step"], 0);
        } else {
            assert_eq!(sample["status"], "unreadable");
            assert!(sample.get("value").is_none());
        }
    }
    let point = read(address, &format!("{key}&mode=point&step=2"), 200).await;
    assert_eq!(point["status"], "unreadable");
}

#[tokio::test]
async fn ordinary_weight_checks_distinguish_empty_comparisons_and_filter_precision_evidence() {
    let store = store();
    extra(&store, 1, 0, json!({"weight_dtypes":{"bfloat16":2}})).await;
    extra(
        &store,
        1,
        1,
        json!({"weight_dtypes":{"bfloat16":1,"float32":1},"weights_unchanged":[],
        "weights_unchanged_16bit":[]}),
    )
    .await;
    extra(
        &store,
        1,
        2,
        json!({"weight_dtypes":{"bfloat16":2,"float32":1},
        "weights_unchanged":["w","secret","other"],"weights_unchanged_16bit":["w","secret"]}),
    )
    .await;
    extra(
        &store,
        1,
        3,
        json!({"weight_dtypes":{"bfloat16":1,"private":2},
        "weights_unchanged":["w"],"weights_unchanged_16bit":["unrelated"]}),
    )
    .await;
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let page = ready(address).await;
    let key = selector(&page, "weights_unchanged");
    let rows = read(address, &format!("{key}&mode=rows"), 200).await;
    let items = rows["items"].as_array().unwrap();
    assert_eq!(items.len(), 3);
    assert_eq!(items[0]["value"], json!([]));
    assert_eq!(items[0]["weights_unchanged_16bit"], json!([]));
    assert_eq!(items[1]["value"], json!(["w", null, "other"]));
    assert_eq!(items[1]["weight_dtypes"], json!({"bfloat16":2,"float32":1}));
    assert_eq!(items[1]["weights_unchanged_16bit"], json!(["w", null]));
    assert_eq!(items[1]["projection_omitted"], true);
    assert_eq!(items[2]["projection_omitted"], true);
    assert!(items[2].get("weight_dtypes").is_none());
    assert!(items[2].get("weights_unchanged_16bit").is_none());
    let key = selector(&page, "weight_dtypes");
    let point = read(address, &format!("{key}&mode=point&step=0"), 200).await;
    assert_eq!(point["items"][0]["value"], json!({"bfloat16":2}));
    let bad = read(address, &format!("{key}&mode=point&step=3"), 200).await;
    assert_eq!(bad["status"], "unreadable");
    for result in [&rows, &point, &bad] {
        let text = result.to_string();
        assert!(!text.contains("secret") && !text.contains("private") && !text.contains("unrelated"));
    }
}

#[tokio::test]
async fn training_boundaries_are_independent_of_skip_marks_and_logged_scalars() {
    let store = store();
    extra(
        &store,
        7,
        3,
        json!({
            "microbatches":2,"loss_weighting":{"objective":"token_mean","world_size":2,"window_id":"private",
                "terms":[{"loss_sum":50.0,"target_count":100},{"loss_sum":1800.0,"target_count":900}]},
            "batch_plan":{"v":1,"plan":{"tail":"carry","microbatches":4}},
            "batch_units":{"groups":[{"pass":"private","n":2,"examples":3}]},
            "data":{"batches":2,"train_batches":2,"batch_hash":"private",
                "microbatches":[{"mb":0,"loss_tokens":4,"ref":{"ids":["private"]}}],
                "packed":[{"mb":0,"train_mb":0,"position":{"checked":6,"violations":1}}],
                "reply_endings":{"shift":"model","eligible":4,"masked":1,"terminators":[99999]}}
        }),
    )
    .await;
    store.scalars(7, &[logged(99, 5, "loss")]).await;
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let page = request(address, "training=true", 200).await;
    let q = selector(&page, "boundary");
    let rows = read(address, &format!("{q}&mode=rows"), 200).await;
    assert_eq!(rows["items"].as_array().unwrap().len(), 1);
    let point = read(address, &format!("{q}&mode=point&step=3"), 200).await;
    assert_eq!(point["items"], rows["items"]);
    let value = &point["items"][0]["value"];
    assert_eq!(value["microbatches"], 2);
    assert_eq!(value["loss_weighting"]["terms"][1]["target_count"], 900);
    assert_eq!(value["batch_plan"]["plan"]["tail"], "carry");
    assert_eq!(value["batch_units"]["groups"][0]["examples"], 3);
    assert_eq!(value["data"]["microbatches"][0]["loss_tokens"], 4);
    assert_eq!(value["data"]["packed"][0]["position"]["checked"], 6);
    assert_eq!(value["data"]["reply_endings"]["masked"], 1);
    assert!(!point.to_string().contains("private"));
    assert!(!point.to_string().contains("terminators"));
    assert_eq!(request(address, "q=boundary", 200).await["items"], json!([]));
    read(address, &format!("{q}&mode=overview"), 400).await;
    read(address, &format!("{q}&mode=rows&field=microbatches"), 400).await;
}

#[tokio::test]
async fn training_counts_retain_integer_type_and_disclose_bad_input() {
    let store = store();
    extra(
        &store,
        1,
        3,
        json!({"measurements":{"version":1,"entries":[
        {"name":"microbatch","version":1,"source":"training","kind":"calls","value":[{"consumed":true,
        "observed_step":3,"mb":0,"group":4,"slots":2.0}]},
        {"name":"microbatch","version":1,"source":"training","kind":"calls","value":[{"consumed":true,
        "observed_step":3,"mb":1,"group":4,"slots":9007199254740993i64,"weight":2.0}]}
    ],"omissions":[],"overflow":0}}),
    )
    .await;
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let page = request(address, "training=true", 200).await;
    let q = selector(&page, "microbatch");
    let rows = read(address, &format!("{q}&mode=rows"), 200).await;
    assert_eq!(rows["items"][0]["training_invalid"], true);
    assert!(rows["items"][1].get("training_invalid").is_none());
    assert_eq!(rows["items"][1]["value"][0]["slots"], "9007199254740993");
}

#[tokio::test]
async fn training_boundaries_keep_scoped_launch_equality_and_only_typed_comparison_reasons() {
    let store = store();
    for (step, launch) in [(1, "private"), (2, "private"), (3, "distinct")] {
        extra(&store,7,step,json!({
            "microbatches":1,"phase":"train",
            "batch_units":{"plan":"private-plan","launch":launch,"groups":[{"n":1}]},
            "data":{"batches":1,"train_batches":1,"packed":[{"mb":0,"train_mb":0,
            "position":{"checked":1,"violations":0,"reasons":["packed_positions_missing"]},
            "padding":{"checked":0,"violations":0,"reasons":["private"]},
            "first_token":{"checked":0,"violations":0,"reasons":["packed_targets_missing","packed_layout_missing"]}}]}
        })).await;
    }
    let records = [
        (
            json!({"epoch":0,"sampler_epoch":2,"batch_hash":"0123456789aBCDEF","sample_id":"private"}),
            json!({"epoch":0,"sampler_epoch":2,"batch_hash":"0123456789aBCDEF"}),
        ),
        (
            json!({"epoch":1,"batch_hash":"v2:0123456789abcdef","ids":["private"]}),
            json!({"epoch":1,"batch_hash":"v2:0123456789abcdef"}),
        ),
        (
            json!({"sampler_epoch":9007199254740993i64,"batch_hash":"v3:FEDCBA9876543210"}),
            json!({"sampler_epoch":"9007199254740993","batch_hash":"v3:FEDCBA9876543210"}),
        ),
        (
            json!({"epoch":-1,"sampler_epoch":true,"batch_hash":"v4:0123456789abcdef"}),
            json!({}),
        ),
        (
            json!({"epoch":1.5,"sampler_epoch":"2","batch_hash":"v2:0123456789abcdeg"}),
            json!({}),
        ),
    ];
    for (index, (data, _)) in records.iter().enumerate() {
        extra(&store, 7, 4 + index as i64, json!({"data":data})).await;
    }
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let page = request(address, "training=true", 200).await;
    let rows = read(address, &format!("{}&mode=rows", selector(&page, "boundary")), 200).await;
    let values = &rows["items"];
    let item = &values[0]["value"];
    assert!(item["data"].get("batch_hash").is_none());
    assert!(item["data"].get("epoch").is_none());
    for (index, (_, expected)) in records.iter().enumerate() {
        assert_eq!(&values[3 + index]["value"]["data"], expected);
    }
    assert_eq!(item["phase"], "train");
    let comparison = &item["data"]["packed"][0];
    assert_eq!(comparison["position"]["reasons"], json!(["packed_positions_missing"]));
    assert!(comparison["padding"]["reasons"].is_null());
    assert!(comparison["first_token"]["reasons"].is_null());
    let launch = &item["batch_units"]["launch_ref"];
    assert!(launch.is_string());
    assert_eq!(launch, &values[1]["value"]["batch_units"]["launch_ref"]);
    assert_ne!(launch, &values[2]["value"]["batch_units"]["launch_ref"]);
    assert!(page["items"][0]["attempt_order"].is_number());
    assert!(!rows.to_string().contains("private"));
}

#[tokio::test]
async fn training_launch_occurrences_include_displaced_attempts_before_resolution() {
    let store = store();
    store.order(&[99, 7, 1]).await;
    for (attempt, launch, plan) in [(99, "private", "old"), (7, "another", "new"), (1, "private", "new")] {
        extra(
            &store,
            attempt,
            0,
            json!({"microbatches":1,"batch_units":{"plan":plan,"launch":launch,"groups":[{"n":1}]}}),
        )
        .await;
    }
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let page = request(address, "training=true", 200).await;
    let latest = page["items"]
        .as_array()
        .unwrap()
        .iter()
        .find(|item| item["name"] == "boundary")
        .unwrap();
    assert_eq!(latest["attempt"], "1");
    assert_eq!(latest["launch_ordinal"], 1);
    let page = request(address, "training=true&attempt=7&rank=0", 200).await;
    let other = page["items"]
        .as_array()
        .unwrap()
        .iter()
        .find(|item| item["name"] == "boundary")
        .unwrap();
    assert_eq!(other["launch_ordinal"], 0);
    assert!(!page.to_string().contains("another"));
}

#[tokio::test]
async fn training_launch_membership_requires_whole_units_and_positive_groups() {
    let store = store();
    store.order(&[8, 9]).await;
    extra(
        &store,
        8,
        0,
        json!({"batch_units":{"plan":"private","launch":"private","groups":[{"n":0}]}}),
    )
    .await;
    for (step, groups) in [
        json!([{"n":1},{"n":0}]),
        json!([{"n":-1}]),
        json!([{"n":true}]),
        json!([{"n":2.0}]),
        json!([{"n":"2"}]),
        json!([null]),
        json!([{}]),
        json!({"n":1}),
        json!([{"n":i64::MAX}]),
    ]
    .into_iter()
    .enumerate()
    {
        extra(
            &store,
            9,
            step as i64,
            json!({"batch_units":{"plan":"private","launch":"private","groups":groups}}),
        )
        .await;
    }
    extra(&store, 9, 9, json!({"batch_units":{"groups":[{"n":1}]}})).await;
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    ready(address).await;
    let page = request(address, "training=true", 200).await;
    let boundary = page["items"]
        .as_array()
        .unwrap()
        .iter()
        .find(|item| item["name"] == "boundary")
        .unwrap();
    assert_eq!(boundary["launch_ordinal"], 0);
    let q = selector(&page, "boundary");
    let mut rows = read(address, &format!("{q}&mode=rows"), 200).await;
    let mut items = Vec::new();
    loop {
        assert!(!rows.to_string().contains("private"));
        items.extend(rows["items"].as_array().unwrap().iter().cloned());
        let Some(token) = rows["next_page_token"].as_str() else {
            break;
        };
        rows = read(address, &format!("{q}&mode=rows&page_token={token}"), 200).await;
    }
    assert_eq!(items.len(), 10);
    for item in items {
        let units = &item["value"]["batch_units"];
        if item["step"] == "8" {
            assert!(units["launch_ref"].is_string());
            assert!(units["invalid"].is_null());
        } else {
            assert!(units["launch_ref"].is_null());
            assert_eq!(units["invalid"], true);
        }
    }
}

#[tokio::test]
async fn recovery_includes_displaced_scalar_and_claim_only_attempts() {
    let store = store();
    store.order(&[99, 8, 6, 2]).await;
    extra(&store, 99, 8, json!({"checkpoint":{"save":{"after_step":4}}})).await;
    store.scalars(8, &[logged(77, 1, "loss")]).await;
    store.part(2, &[norm(4, 10.)], false).await;
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let page = request(address, "recovery=true", 200).await;
    assert_eq!(page["run_id"], RUN);
    assert_eq!(page["spans_omitted"], 0);
    assert_eq!(page["setup_state"], "not_checked");
    let spans = page["spans"].as_array().unwrap();
    assert_eq!(spans.len(), 4);
    assert_eq!(
        spans[0],
        json!({"rank":0,"attempt":"99","order":0,"order_state":"recorded",
        "first_step":"8","last_step":"8","cutoff":"4","scalar":false})
    );
    assert_eq!(spans[1]["scalar"], true);
    assert_eq!(spans[1]["attempt"], "8");
    assert!(spans[1]["first_step"].is_null());
    assert_eq!(spans[2]["attempt"], "6");
    assert_eq!(spans[2]["scalar"], false);
    assert!(spans[2]["first_step"].is_null());
    assert_eq!(spans[3]["first_step"], "4");
    assert!(spans[3]["cutoff"].is_null());
    assert_eq!(page["items"].as_array().unwrap().len(), 1);
    assert_eq!(page["items"][0]["attempt"], "99");
    let q = selector(&page, "checkpoint");
    let row = read(address, &format!("{q}&attempt=99&mode=rows"), 200).await;
    assert_eq!(row["items"][0]["displaced"], true);
    request(address, "recovery=true&training=true", 400).await;
    request(address, "recovery=true&rank=0", 400).await;
    store.order(&[99, 2]).await;
    read(address, &format!("{q}&attempt=99&mode=rows"), 409).await;
    let invalid = request(address, "recovery=true", 200).await;
    for span in invalid["spans"].as_array().unwrap() {
        assert_eq!(span["order_state"], "unlisted");
        assert!(span["order"].is_null() && span["cutoff"].is_null());
    }
}

#[tokio::test]
async fn recovery_reads_only_sanitized_setup_from_the_selected_generation() {
    let store = store();
    store.order(&[99, i64::MAX]).await;
    let origin = "1234567890abcdef1234567890abcdef";
    let mut setup = json!({
        "schema_version":1,"run_id":RUN,
        "config":{"secret":"private-value"},
        "omissions_and_redactions":{"counts":{"setup_fields_omitted":5}},
        "numerical_settings":{"origin":origin,"origin_start":2,"starts":1,"earlier_starts":[{"starts":1,"settings":{"secret":"private-value"}}]},
        "setup_provenance":{"v":1,"current":{"attempt":i64::MAX,"origin":origin,"origin_start":2,
            "fields":{"dirty":true,"source_revision":"abcdef12","architecture":"decoder",
                "seed.model":u64::MAX,"seed.other":4.0,"tie.head":"embedding","adapter.a":{"state":"refused"},
                "capture_effective.every":8,"capture_refused.gradient":["x"],"tokenizer":"/private-value",
                "alias.url":"private-value","reader.gradient":{"inferred":"scaled","basis":"config"},
                "packages":{"algorithm":"sha256","digest":"a".repeat(64),"scope":"training"}}},
            "earlier":[{"attempt":99,"origin":origin,"origin_start":1,"fields":{"dirty":false},"omitted":{"limit":3}}]}
    });
    let put = |doc: &Value| write_json(store._dir.path(), &format!("runs/{RUN}/run.json"), doc);
    put(&setup);
    extra(
        &store,
        99,
        1,
        json!({"checkpoint":{"save":{}},"resume_position":{"source":"start_step","next_step":1}}),
    )
    .await;
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let page = request(address, "recovery=true&limit=1", 200).await;
    assert!(!page.to_string().contains("private-value"));
    assert_eq!(page["setup_state"], "available");
    let projected = &page["setup"];
    assert_eq!(
        projected["omissions_and_redactions"]["counts"]["setup_fields_omitted"],
        5
    );
    assert_eq!(projected["numerical_settings"]["earlier_starts"], json!([{"starts":1}]));
    let block = &projected["setup_provenance"];
    assert_eq!(block["earlier"][0]["omitted"]["limit"], 3);
    assert_eq!(block["current"]["attempt"], i64::MAX.to_string());
    let fields = &block["current"]["fields"];
    assert_eq!(fields["seed.model"], u64::MAX.to_string());
    assert!(fields.get("seed.other").is_none());
    assert_eq!(fields["tokenizer"]["state"], "redacted");
    for key in [
        "tie.head",
        "adapter.a",
        "reader.gradient",
        "dirty",
        "source_revision",
        "architecture",
        "capture_effective.every",
        "capture_refused.gradient",
        "packages",
    ] {
        assert_eq!(fields[key], setup["setup_provenance"]["current"]["fields"][key]);
    }
    let token = page["next_page_token"].as_str().unwrap();
    let more = format!("recovery=true&limit=1&page_token={token}");
    let next = request(address, &more, 200).await;
    assert!(next.get("setup").is_none() && next.get("spans").is_none());
    request(address, &format!("limit=1&page_token={token}"), 409).await;
    setup["run_id"] = json!("another-run");
    put(&setup);
    request(address, &more, 409).await;
    let fresh = request(address, "recovery=true", 200).await;
    assert_eq!(fresh["setup_state"], "read_error");
    assert!(fresh["setup"].is_null());
    write_json(
        store._dir.path(),
        &format!("runs/{RUN}/rank=0/attempts.json"),
        &json!({"attempts":false}),
    );
    let broken = request(address, "recovery=true", 200).await;
    assert_eq!(broken["spans"][0]["order_state"], "read_error");
    assert!(broken["spans"][0]["order"].is_null());
}

#[tokio::test]
async fn recovery_legacy_keeps_each_position_and_counter_without_private_labels() {
    let store = store();
    let mut note = json!({
        "load":{"saved_after_step":3,"folder":"/private-value","components":{"model":{"keys":["private-value"]},
            "optimizer":{"step":5.0,"entries":4,"param_groups":1},"scaler":{"scale":512.0},"rng":{}},
            "resume_config":{"checkpoint":{"id":"0123456789abcdef","attempt":9,"after_step":3,"rank":0,"world_size":1,"path":"/private-value"}},
            "tensors":{"state":"unavailable","why":"folder","refused":"short_file","file":"private-value"}},
        "optimizer":{"step_after":6.0,"entries_after":4},
        "more_saves":[{"after_step":null,"counters":{"global_step":0}},{"after_step":3,"counters":{"step":4}}],
        "save":{"after_step":3,"after_load":true,"counters":{"step":6,"path":"private-value"}}
    });
    let batch = batch(9, &[norm(20, 0.)], false);
    let mut fields = batch.schema().fields().to_vec();
    let mut columns = batch.columns().to_vec();
    fields.push(Arc::new(Field::new("checkpoint_json", DataType::Utf8, false)));
    columns.push(Arc::new(StringArray::from(vec![note.to_string()])));
    let rows = RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).unwrap();
    store.storage.write_part(RUN, 0, 9, &[rows], 20, 20).await.unwrap();
    note["load"]["saved_after_step"] = json!(4.0);
    extra(
        &store,
        9,
        21,
        json!({"checkpoint":note,"resume_position":{"source":"trainer","next_step":4.0,"trainer_next_step":4}}),
    )
    .await;
    extra(&store,9,22,json!({"resume_position":{"source":"trainer","next_step":i64::MAX,"trainer_next_step":i64::MAX,"reason":"private-value"}})).await;
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let page = request(address, "recovery=true", 200).await;
    assert_eq!(page["spans"][0]["order_state"], "not_checked");
    let q = selector(&page, "checkpoint");
    let rows = read(address, &format!("{q}&mode=rows&attempt=9"), 200).await;
    assert!(!rows.to_string().contains("private-value"));
    let item = &rows["items"][0];
    assert_eq!(item["step"], "20");
    let value = &item["value"];
    assert_eq!(value["more_saves"], note["more_saves"]);
    assert_eq!(value["save"]["after_step"], 3);
    assert_eq!(value["save"]["after_load"], true);
    assert_eq!(value["save"]["counters"]["step"], 6);
    assert_eq!(value["load"]["saved_after_step"], 3);
    assert_eq!(value["load"]["components"]["optimizer"]["step"], 5.0);
    assert_eq!(value["load"]["components"]["scaler"]["scale"], 512.0);
    assert_eq!(value["load"]["components"]["rng"], json!({}));
    assert_eq!(value["load"]["tensors"]["refused"], "short_file");
    assert_eq!(value["load"]["resume_config"]["checkpoint"]["id"], "0123456789abcdef");
    assert_eq!(value["optimizer"]["step_after"], 6.0);
    assert_eq!(rows["items"][1]["value"]["load"]["saved_after_step"], "invalid");
    let q = selector(&page, "resume_position");
    let rows = read(address, &format!("{q}&mode=rows&attempt=9"), 200).await;
    assert!(!rows.to_string().contains("private-value"));
    assert_eq!(rows["items"][0]["status"], "unreadable");
    assert_eq!(rows["items"][1]["value"]["next_step"], i64::MAX.to_string());
}

#[tokio::test]
async fn recovery_continuity_checks_integer_types_and_redaction_before_projection() {
    let store = store();
    let save = json!({"source":"continuity","name":"save","kind":"calls","version":1,"value":[{"event_id":i64::MAX,"ordinal":1,"group":3,"before_first":true}]});
    let mut extra_fields = save.clone();
    extra_fields["metadata"] = json!({"phase_id":1});
    let mut rounded = save.clone();
    rounded["value"][0]["ordinal"] = json!(1.0);
    let cursor = json!({"source":"continuity","name":"cursor","kind":"calls","version":1,
        "value":[{"event_id":8,"slot":1,"post_load":false},{"observed":true,"redacted":true,"next_position":42}]});
    extra(
        &store,
        8,
        2,
        json!({"measurements":{"version":1,"entries":[save,extra_fields,rounded,cursor],"omissions":[],"overflow":0}}),
    )
    .await;
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let page = request(address, "recovery=true", 200).await;
    let items = page["items"].as_array().unwrap();
    let saves: Vec<_> = items
        .iter()
        .filter(|v| v["name"] == "save" && v["status"] == "available")
        .collect();
    assert_eq!(saves.len(), 1);
    assert_eq!(saves[0]["count"], 1);
    assert_eq!(items.iter().find(|v| v["status"] == "unreadable").unwrap()["count"], 2);
    let q = descriptor_selector(&page, saves[0]);
    let rows = read(address, &format!("{q}&mode=rows&attempt=8"), 200).await;
    assert_eq!(rows["items"][0]["value"][0]["event_id"], i64::MAX.to_string());
    let q = selector(&page, "cursor");
    let rows = read(address, &format!("{q}&mode=rows&attempt=8"), 200).await;
    assert_eq!(rows["items"][0]["value"][1], json!({"redacted":true}));
}

#[tokio::test]
async fn recovery_numeric_prefix_is_not_recorded_chronology() {
    let store = store();
    for attempt in [9, 2] {
        extra(&store, attempt, 5, json!({"checkpoint":{"save":{"after_step":5}}})).await;
    }
    write_json(
        store._dir.path(),
        &format!("runs/{RUN}/rank=0/attempts.json"),
        &json!({"schema_version":1,"attempts":[{"attempt":9,"by":"store"},{"attempt":2,"by":"claim"}]}),
    );
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let page = request(address, "recovery=true", 200).await;
    assert_eq!(page["items"].as_array().unwrap().len(), 2);
    for span in page["spans"].as_array().unwrap() {
        assert_eq!(span["order_state"], "not_checked");
        assert!(span["order"].is_null() && span["cutoff"].is_null());
    }
}

#[tokio::test]
async fn recovery_checks_each_call_position_before_exposing_component_values() {
    let store = store();
    let mut entries = vec![];
    for (name, calls) in [
        (
            "cursor",
            json!([{"redacted":true,"next_position":989893},{"slot":1,"event_id":7,"post_load":true}]),
        ),
        (
            "cursor",
            json!([{"slot":1,"event_id":7,"post_load":true,"redacted":true,"next_position":989893},{"loaded":true}]),
        ),
        (
            "cursor",
            json!([{"slot":1,"event_id":7,"post_load":true},{"inferred":true,"next_position":989893}]),
        ),
        (
            "rng",
            json!([{"slot":1,"event_id":7,"post_load":true},{"next_position":989893}]),
        ),
        (
            "load",
            json!([{"event_id":8,"before_first":true,"ordinal":1,"group":1,"saved_before_first":false,"remapped":true}]),
        ),
        (
            "save",
            json!([{"event_id":8,"before_first":false,"ordinal":1,"group":1,"after_step":1}]),
        ),
        ("receipt", json!([{"event_id":7,"success":true,"after_step":1}])),
    ] {
        entries.push(json!({"name":name,"source":"continuity","kind":"calls","version":1,"value":calls}));
    }
    extra(
        &store,
        1,
        1,
        json!({"measurements":{"version":1,"entries":entries,"omissions":[],"overflow":0}}),
    )
    .await;
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    for q in ["recovery=true", ""] {
        let page = request(address, q, 200).await;
        let mut rejected = 0;
        for descriptor in page["items"].as_array().unwrap() {
            let key = descriptor_selector(&page, descriptor);
            let rows = read(address, &format!("{key}&mode=rows&attempt=1"), 200).await;
            assert!(!rows.to_string().contains("989893"));
            assert_eq!(descriptor["status"], "unreadable");
            rejected += descriptor["count"].as_u64().unwrap();
        }
        assert_eq!(rejected, 7);
    }
}

#[tokio::test]
async fn recovery_preserves_unrelated_measurements_from_the_same_source() {
    let store = store();
    extra(
        &store,
        1,
        1,
        json!({"measurements":{"version":1,"entries":[
        {"source":"continuity","name":"score","kind":"scalar","version":1,"value":2.5},
        {"source":"continuity","name":"save","kind":"scalar","version":1,"value":0},
        {"source":"continuity","name":"work","kind":"calls","version":1,"value":[{"duration":19}]}],
        "omissions":[],"overflow":0}}),
    )
    .await;
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let page = request(address, "", 200).await;
    for (name, expected) in [
        ("score", json!(2.5)),
        ("save", json!(0)),
        ("work", json!([{"duration":19}])),
    ] {
        let q = selector(&page, name);
        let rows = read(address, &format!("{q}&mode=rows"), 200).await;
        assert_eq!(rows["items"][0]["value"], expected);
    }
    assert_eq!(request(address, "recovery=true", 200).await["items"], json!([]));
}

#[tokio::test]
async fn recovery_adjacency_counts_all_training_rows_across_parts_and_pages() {
    let store = store();
    let save = json!({"checkpoint":{"save":{"after_step":3,"after_load":true}}});
    let load = json!({"checkpoint":{"load":{}}});
    extra(&store, 9, 3, save.clone()).await;
    extra(&store, 9, 7, load.clone()).await;
    store.scalars(9, &[logged(4, 10, "metric")]).await;
    let rows = batch(2, &[norm(3, 0.), norm(3, 0.), norm(7, 0.)], false);
    let mut fields = rows.schema().fields().to_vec();
    let mut columns = rows.columns().to_vec();
    fields.push(Arc::new(Field::new("extra_json", DataType::Utf8, false)));
    columns.push(Arc::new(StringArray::from(vec![
        save.to_string(),
        "{}".into(),
        load.to_string(),
    ])));
    let rows = RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).unwrap();
    store.storage.write_part(RUN, 0, 2, &[rows], 3, 7).await.unwrap();
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let page = request(address, "recovery=true", 200).await;
    assert_eq!(page["items"].as_array().unwrap().len(), 2);
    for d in page["items"].as_array().unwrap() {
        let attempt = d["attempt"].as_str().unwrap();
        let q = descriptor_selector(&page, d);
        let data = pages(address, &format!("{q}&mode=rows&attempt={attempt}&limit=1")).await;
        assert_eq!(data[0]["items"][0]["training_index"], "0");
        assert_eq!(
            data[1]["items"][0]["training_index"],
            if attempt == "9" { "1" } else { "2" }
        );
    }
    store.part(9, &[norm(5, 0.)], false).await;
    let page = request(address, "recovery=true", 200).await;
    let d = page["items"]
        .as_array()
        .unwrap()
        .iter()
        .find(|d| d["attempt"] == "9")
        .unwrap();
    let q = descriptor_selector(&page, d);
    let data = read(address, &format!("{q}&mode=rows&attempt=9&from_step=7"), 200).await;
    assert_eq!(data["items"][0]["training_index"], "2");
    let dir = store._dir.path().join(format!("runs/{RUN}/rank=0/attempt=9"));
    std::fs::write(dir.join("part-00000005-00000005.parquet"), "broken").unwrap();
    let page = request(address, "recovery=true", 200).await;
    let d = page["items"]
        .as_array()
        .unwrap()
        .iter()
        .find(|d| d["attempt"] == "9")
        .unwrap();
    let q = descriptor_selector(&page, d);
    let data = read(address, &format!("{q}&mode=rows&attempt=9"), 200).await;
    assert!(data["items"][1]["training_index"].is_null());
}

#[tokio::test]
async fn recovery_setup_is_one_bound_origin_without_environment_or_unknown_facts() {
    let store = store();
    let mut manifest = json!({"run_id":RUN,"schema_version":1,"created_at":"2026-12-25T10:26:28Z",
        "sdk_version":"0.1.0","world_size":2,"python_version":"3.12.3","run_id_source":"explicit",
        "hardware":{"cpu_count":{"value":8,"source":"os.cpu_count()","note":"private-value"},"machine":{"value":"arm64"}},
        "capture":{"every":5,"layers":"blocks","reader_matches":{"checkpoint":["torchdata"]},"untrusted":"private-value"},
        "readers":{"checkpoint":["torchdata"],"other":["private-value"]},"git":{"commit":"abcdef12345","remote":"private-value"},
        "earlier_attempts":[{"attempt":8,"world_size":1,"sdk_version":"0.0.9","hardware":{"cpu_count":{"value":4,"source":"private-value"}},"unknown":"private-value"}],
        "earlier_attempts_left_out":3,"omissions_and_redactions":{"counts":{"setup_fields_omitted":11}},
        "numerical_settings":{"starts":1,"read_at_utc":"2026-12-25T10:26:28Z","settings":{
            "torch.backends.cudnn.allow_tf32":{"value":true,"note":"private-value"},
            "os.environ.get('CUDA_DEVICE_MAX_CONNECTIONS')":{"value":"private-value"},
            "other":{"value":"private-value"}},
            "earlier_starts":[{"starts":1,"settings":{"os.environ.get('CUBLAS_WORKSPACE_CONFIG')":{"value":"private-value"},
                "torch.backends.cudnn.allow_tf32":{"value":false}}}]}});
    let put = |doc: &Value| write_json(store._dir.path(), &format!("runs/{RUN}/run.json"), doc);
    put(&manifest);
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let page = request(address, "recovery=true", 200).await;
    let setup = &page["setup"];
    assert!(!setup.to_string().contains("private-value") && !setup.to_string().contains("os.environ"));
    for key in [
        "schema_version",
        "run_id",
        "created_at",
        "sdk_version",
        "python_version",
        "world_size",
        "run_id_source",
        "earlier_attempts_left_out",
        "omissions_and_redactions",
    ] {
        assert_eq!(setup[key], manifest[key], "{key}");
    }
    assert_eq!(setup["capture"]["reader_matches"]["checkpoint"], json!(["torchdata"]));
    assert_eq!(setup["hardware"]["machine"]["value"], "arm64");
    assert_eq!(setup["earlier_attempts"][0]["hardware"]["cpu_count"]["value"], 4);
    assert_eq!(
        setup["numerical_settings"]["settings"]["torch.backends.cudnn.allow_tf32"]["value"],
        true
    );
    assert_eq!(
        setup["numerical_settings"]["earlier_starts"][0]["settings"]["torch.backends.cudnn.allow_tf32"]["value"],
        false
    );
    manifest["run_id"] = json!("foreign");
    put(&manifest);
    let changed = request(address, "recovery=true", 200).await;
    assert_ne!(page["generation"], changed["generation"]);
    assert_eq!(changed["setup_state"], "read_error");
    assert!(changed["setup"].is_null());
}

#[tokio::test]
async fn recovery_hardware_keeps_only_canonical_accelerator_sources_and_memory_omissions() {
    let store = store();
    let accelerator = |n: &str| format!("torch.cuda.get_device_properties({n}).name");
    let memory = "torch.cuda.get_device_properties(i).total_memory";
    let hw = |source: &str| {
        json!({
        "accelerator":{"value":"GPU Model","source":source,"devices_left_out":5},
        "memory_per_device_bytes":{"value":vec![4096;64],"source":memory,"devices_left_out":2},
        "machine":{"value":"arm64","source":source}})
    };
    let mut manifest = json!({"run_id":RUN,"hardware":hw(&accelerator("0")),
        "earlier_attempts":[{"hardware":hw(&accelerator("127"))}]});
    let put = |doc: &Value| write_json(store._dir.path(), &format!("runs/{RUN}/run.json"), doc);
    put(&manifest);
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let page = request(address, "recovery=true", 200).await;
    let setup = &page["setup"];
    for (device, n) in [
        (&setup["hardware"], "0"),
        (&setup["earlier_attempts"][0]["hardware"], "127"),
    ] {
        assert_eq!(device["accelerator"]["source"], accelerator(n));
        assert!(device["machine"].get("source").is_none());
        assert!(device["accelerator"].get("devices_left_out").is_none());
        assert_eq!(
            device["memory_per_device_bytes"],
            manifest["hardware"]["memory_per_device_bytes"]
        );
    }
    manifest["earlier_attempts"] = json!(["01", "+1", "-1", "128", "1.0", "０", "9999999999999999", "/private"]
        .map(|n| json!({"hardware":hw(&accelerator(n))})));
    manifest["hardware"]["accelerator"] = json!({"value":"GPU Model"});
    let item = &mut manifest["hardware"]["memory_per_device_bytes"];
    *item = json!({"value":[4096],"source":memory});
    put(&manifest);
    let payload = request(address, "recovery=true", 200).await;
    let setup = &payload["setup"];
    for prior in setup["earlier_attempts"].as_array().unwrap() {
        assert!(prior["hardware"]["accelerator"].get("source").is_none());
    }
    assert!(setup["hardware"]["accelerator"].get("source").is_none());
    assert_eq!(
        setup["hardware"]["memory_per_device_bytes"],
        manifest["hardware"]["memory_per_device_bytes"]
    );
}

#[tokio::test]
async fn recovery_hardware_withholds_partial_values_with_invalid_device_counts() {
    let store = store();
    let memory = |n: Value| json!({"value":[4096],"source":"torch.cuda.get_device_properties(i).total_memory","devices_left_out":n});
    let earlier = [
        json!(-1),
        json!(0),
        json!(2.0),
        json!(true),
        json!(9007199254740992u64),
        json!(null),
    ]
    .map(|n| json!({"hardware":{"memory_per_device_bytes":memory(n)}}));
    let manifest = json!({"run_id":RUN,"hardware":{"memory_per_device_bytes":{"value":vec![4096;65]},
        "accelerator":{"source":"torch.cuda.get_device_properties(1).name","value":"Truncated","cut_from_length":219}},
        "earlier_attempts":earlier});
    write_json(store._dir.path(), &format!("runs/{RUN}/run.json"), &manifest);
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let page = request(address, "recovery=true", 200).await;
    let setup = &page["setup"];
    assert_eq!(
        setup["hardware"]["memory_per_device_bytes"]["value"],
        "<redacted:withheld>"
    );
    assert_eq!(setup["hardware"]["accelerator"]["value"], "<redacted:withheld>");
    for prior in setup["earlier_attempts"].as_array().unwrap() {
        let reading = &prior["hardware"]["memory_per_device_bytes"];
        assert!(reading.get("devices_left_out").is_none());
        assert_eq!(reading["value"], "<redacted:withheld>");
    }
}

#[tokio::test]
async fn routing_tiles_keep_the_experts_fields_and_masks_together() {
    let store = store();
    let mut values = vec![json!(0); 129 * 2];
    values[254] = json!(2);
    values[256] = Value::Null;
    values[257] = json!(1);
    let mask = values.iter().map(|v| !v.is_null()).collect::<Vec<_>>();
    let entry = json!({
        "name":"assignments/7","source":"routing","version":1,"kind":"matrix","dtype":"number",
        "axes":["expert","field"],"population":"assignments","shape":[129,2],"mask":mask,"value":values,
        "dimensions":{"router_id":7,"config_id":2,"expert_set":3,"mask_id":1,"experts":129,
            "top_k":1,"stage":0,"scoring":0,"has_exclusions":1},
        "metadata":{"observed_step":10,"call":0,"eligible":2}
    });
    let mut other = entry.clone();
    other["source"] = json!("plain");
    other["name"] = json!("other");
    extra(
        &store,
        3,
        11,
        json!({"measurements":{"version":1,"entries":[entry,other],"omissions":[],"overflow":0}}),
    )
    .await;
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let discovery = request(address, "", 200).await;
    let key = selector(&discovery, "assignments/7");
    let all = pages(address, &format!("{key}&mode=tile&from_step=11&to_step=12")).await;
    assert_eq!(all.len(), 2);
    for (tile, (a, b)) in all.iter().zip([(0, 128), (128, 129)]) {
        assert_eq!(tile["total_experts"], 129);
        assert_eq!(tile["expert_from"], a);
        assert_eq!(tile["expert_to"], b);
        assert_eq!(tile["descriptor"]["shape"], json!([129, 2]));
        let item = &tile["items"][0];
        assert_eq!(item["step"], "11");
        assert_eq!(item["metadata"], entry["metadata"]);
        assert_eq!(item["value"], json!(values[a * 2..b * 2]));
        assert_eq!(item["mask"], json!(mask[a * 2..b * 2]));
    }
    read(address, &format!("{key}&mode=tile&index=0"), 400).await;
    read(address, &format!("{}&mode=tile", selector(&discovery, "other")), 400).await;
}

#[tokio::test]
async fn routing_integer_fields_stay_distinct_from_weighted_support_before_browser_decoding() {
    let store = store();
    let mut entries = Vec::new();
    for i in 0..8 {
        let mut entry = json!({
            "name":format!("assignments/{i}"),"source":"routing","version":1,"kind":"matrix","dtype":"number",
            "axes":["expert","field"],"population":"assignments","shape":[1,5],
            "mask":[true,true,true,true,true],"value":[1,0,1.0,-0.5,1],
            "dimensions":{"router_id":i,"config_id":2,"expert_set":3,"mask_id":1,"experts":1,
                "top_k":1,"stage":0,"scoring":0,"has_scores":1,"has_exclusions":1,
                "loss_id":3,"loss_reduction":1,"auxiliary_id":4,"auxiliary_reduction":1},
            "metadata":{"observed_step":10,"call":0,"eligible":1,"auxiliary_sum":0.25,"auxiliary_support":1}
        });
        match i {
            1 => entry["dimensions"]["mask_id"] = json!(1.0),
            2 => entry["metadata"]["observed_step"] = json!(10.0),
            3 => entry["value"][0] = json!(1.0),
            4 => entry["value"][1] = json!(0.0),
            5 => entry["value"][4] = json!(1.0),
            6 => entry["metadata"]["auxiliary_support"] = json!(1.0),
            7 => {
                entry["dimensions"]["loss_reduction"] = json!(2);
                entry["dimensions"]["auxiliary_reduction"] = json!(2);
                entry["value"][4] = json!(0.25);
                entry["metadata"]["auxiliary_support"] = json!(0.75);
            }
            _ => {}
        }
        entries.push(entry);
    }
    extra(
        &store,
        1,
        11,
        json!({"measurements":{"version":1,"entries":entries,"omissions":[],"overflow":0}}),
    )
    .await;
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let page = request(address, "q=routing", 200).await;
    let items = page["items"].as_array().unwrap();
    assert_eq!(items.len(), 8);
    for (i, entry) in entries.iter().enumerate() {
        let item = items.iter().find(|v| v["name"] == entry["name"]).unwrap();
        let valid = i == 0 || i == 7;
        assert_eq!(item["status"], if valid { "available" } else { "unreadable" });
        let q = descriptor_selector(&page, item);
        let result = read(address, &format!("{q}&mode=rows"), 200).await;
        let sample = &result["items"][0];
        assert_eq!(sample["status"], item["status"]);
        if valid {
            assert_eq!(sample["value"], entry["value"]);
            assert_eq!(sample["metadata"], entry["metadata"]);
        } else {
            assert!(sample.get("value").is_none());
        }
    }
}

#[tokio::test]
async fn routing_entropy_token_support_requires_an_integer() {
    let store = store();
    raw_extra(
        &store,
        3,
        1,
        r#"{"token_entropy":{"valid":{"mean":0.0,"tokens":4},"invalid":{"mean":0.0,"tokens":4e0}}}"#.into(),
    )
    .await;
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let page = request(address, "q=tokens", 200).await;
    for (entity, status) in [("valid", "available"), ("invalid", "unreadable")] {
        let item = page["items"]
            .as_array()
            .unwrap()
            .iter()
            .find(|d| d["entity"] == entity && d["name"] == "tokens")
            .unwrap();
        assert_eq!(item["status"], status);
        let q = descriptor_selector(&page, item);
        let result = read(address, &format!("{q}&mode=rows"), 200).await;
        assert_eq!(result["items"][0]["status"], status);
    }
}

#[tokio::test]
async fn device_snapshot_preserves_separate_clocks_order_and_failures_without_raw_ids() {
    let store = store();
    for (step, id) in [(1, 98127), (2, 98129), (3, 98127)] {
        extra(
            &store,
            7,
            step,
            json!({"ts":110.5,"system":{
            "cuda":{"device":0,"allocator_backend":"native","reserved":4294967296u64,"inactive_split_bytes":1073741824},
            "nvml":{"read_at":109.5,"power_w":150,"temperature_c":62,"xid":[31],"throttle":["sw_thermal"],
                "metric_unavailable":{"power_limit_w":"denied","private":"private"},
                "activity":{"version":1,"source":"nvml","scope":"shared","clock":"unix_seconds","observed_at":109.75,
                    "device":"aaaaaaaaaaaaaaaaaaaaaaaa","sample_id":id,"gpu_busy_pct":0,"memory_activity_pct":25,
                    "counters":{"version":1,"observed_at":110,"poll_id":9,"lifetime":2,"energy_mj":9007199254740993u64,
                        "throttle_ns":{"sw_thermal":2000000,"private":22},"throttle_at_us":{"sw_thermal":109000000},
                        "unavailable":{"memory_clock_mhz":"unsupported"}}}},
            "unknown":"private"}}),
        )
        .await;
    }
    extra(
        &store,
        7,
        4,
        json!({"system":{"activity_version":1,"cuda":{"allocator_backend":"private"},
        "nvml":{"unavailable":"private","throttle":["private"],"xid":["private"]}}}),
    )
    .await;
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let page = request(address, "q=device_snapshot", 200).await;
    let q = selector(&page, "device_snapshot");
    let result = read(address, &format!("{q}&mode=point&step=1"), 200).await;
    let value = &result["items"][0]["value"];
    assert_eq!(value["step_ts"], 110.5);
    assert_eq!(
        value["cuda"],
        json!({"device":0,"backend":"native","reserved":4294967296u64,"inactive_split_bytes":1073741824})
    );
    assert_eq!(
        value["nvml"],
        json!({"read_at":109.5,"power_w":150,"temperature_c":62,"xid":[31],
        "throttle":["sw_thermal"],"unavailable":{"power_limit_w":"denied"}})
    );
    assert_eq!(value["activity"]["gpu_busy_pct"], 0);
    assert_eq!(value["activity"]["observed_at"], 109.75);
    assert_eq!(
        value["activity"]["counters"],
        json!({"observed_at":110,"poll_id":9,"lifetime":2,
        "energy_mj":"9007199254740993","throttle_ns":{"sw_thermal":2000000},"throttle_at_us":{"sw_thermal":109000000},
        "unavailable":{"memory_clock_mhz":"unsupported"}})
    );
    let mut query = format!("{q}&mode=rows&limit=1");
    let mut orders = std::collections::BTreeMap::new();
    loop {
        let rows = read(address, &query, 200).await;
        let body = rows["items"].to_string();
        assert!(!["private", "sample_id", "98127", "98129"]
            .iter()
            .any(|s| body.contains(s)));
        let row = &rows["items"][0];
        let sample = &row["value"];
        if row["step"] == "4" {
            assert_eq!(sample["nvml"]["status"], "unavailable");
            assert!(sample["cuda"]["backend"].is_null());
        } else {
            orders.insert(
                row["step"].as_str().unwrap().to_owned(),
                sample["activity"]["order"].clone(),
            );
        }
        let Some(token) = rows["next_page_token"].as_str() else {
            break;
        };
        query = format!("{q}&mode=rows&limit=1&page_token={token}");
    }
    assert_eq!(orders["1"], "1");
    assert_eq!(orders["2"], "2");
    assert_eq!(orders["3"], "1");
    read(address, &format!("{q}&mode=overview&buckets=5"), 400).await;
}

#[tokio::test]
async fn device_snapshot_keeps_completed_fields_when_the_worker_times_out() {
    let store = store();
    extra(&store, 7, 1, json!({"system":{"activity_version":1}})).await;
    extra(
        &store,
        7,
        2,
        json!({"ts":102.0,"system":{"activity_version":1,"nvml":{
        "read_at":101.5,"xid":[79],"temperature_c":71,"ecc_uncorrected":4,
        "unavailable":"the first NVML reading, which opens NVML, took over 10 s; NVML is off for this session",
        "metric_unavailable":{"power_w":"unsupported","private":"private"},
        "activity":{"version":1,"source":"nvml","scope":"shared","clock":"unix_seconds","observed_at":102,
            "device":"aaaaaaaaaaaaaaaaaaaaaaaa","sample_id":88124,
            "unavailable":{"gpu_busy_pct":"timeout","memory_activity_pct":"timeout"}}}}}),
    )
    .await;
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let page = request(address, "q=device_snapshot", 200).await;
    let q = selector(&page, "device_snapshot");
    let result = read(address, &format!("{q}&mode=point&step=2"), 200).await;
    let value = &result["items"][0]["value"];
    assert_eq!(
        value["nvml"],
        json!({"status":"unavailable","read_at":101.5,"xid":[79],"temperature_c":71,
        "ecc_uncorrected":4,"unavailable":{"power_w":"unsupported"}})
    );
    assert_eq!(
        value["activity"]["unavailable"],
        json!({"gpu_busy_pct":"timeout","memory_activity_pct":"timeout"})
    );
    assert_eq!(value["activity"]["observed_at"], 102);
    let marker = read(address, &format!("{q}&mode=point&step=1"), 200).await;
    assert_eq!(marker["items"][0]["value"]["activity"], json!({"status":"no_sample"}));
}

#[tokio::test]
async fn host_integer_fields_survive_projection_without_trusting_float_identities() {
    let store = store();
    raw_extra(&store, 1, 2, r#"{"measurements":{"version":1,"entries":[
        {"source":"phases","name":"phase","kind":"span","version":1,"value":{"rank":0,"process":1,"phase":"step","operation":2,"batch":2,"start_ns":0,"end_ns":10}},
        {"source":"phases","name":"phase","kind":"span","version":1,"value":{"rank":0,"process":1,"phase":"wait","operation":2.0,"batch":2,"start_ns":0,"end_ns":2}},
        {"source":"phases","name":"loader","kind":"event","version":1,"value":{"rank":0,"process":4,"action":"ready","operation":2,"batch":2,"origin_pass":1e0,"at_ns":8}},
        {"source":"host","name":"process","kind":"sample","version":1,"value":{"host_id":5,"origin":"linux","observed_ns":1000000000,"elapsed_ns":1000000000,"process_id":7,"cpu_percent":125.5,"rss_bytes":300.0}},
        {"source":"host","name":"process","kind":"sample","version":1,"value":{"host_id":5,"origin":"linux","observed_ns":1000000000,"elapsed_ns":1000000000,"process_id":7,"cpu_percent":125.5,"rss_bytes":300}},
        {"source":"host","name":"device_io","kind":"sample","version":1,"value":{"host_id":5,"origin":"supplied","observed_ns":5000000000,"elapsed_ns":5000000000,"device_id":2,"read_bytes_per_second":12.0,"write_bytes_per_second":0.5}},
        {"source":"phases","name":"phase","kind":"event","version":1,"value":{"rank":0,"process":4.0,"phase":"pause","operation":2,"batch":2,"start_ns":0}},
        {"source":"phases","name":"phase","kind":"event","version":1,"metadata":{"extra":3},"value":{"rank":0,"process":7,"phase":"pause","operation":2,"batch":2,"start_ns":0}},
        {"source":"phases","name":"phase","kind":"event","version":1,"dimensions":{"batch":1},"value":{"rank":0,"process":7,"phase":"pause","operation":2,"batch":2,"start_ns":0}},
        {"source":"phases","name":"phase","kind":"event","version":1,"value":{"rank":0,"process":4,"phase":"pause","operation":2,"batch":2,"end_ns":false}},
        {"source":"phases","name":"custom","kind":"event","version":1,"value":{"operation":2.0,"at_ns":8}},
        {"source":"host","name":"other","kind":"sample","version":1,"value":{"rss_bytes":300.0,"observed_ns":8}}
    ],"omissions":[],"overflow":0}}"#.into()).await;
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let page = request(address, "", 200).await;
    let mut seen = vec![];
    for d in page["items"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|d| d["family"] == "measurement")
    {
        let q = descriptor_selector(&page, d);
        let result = read(address, &format!("{q}&mode=rows"), 200).await;
        for row in result["items"].as_array().unwrap() {
            let ordinal = row["ordinal"].as_str().unwrap().parse::<usize>().unwrap();
            seen.push(ordinal);
            if matches!(ordinal, 0 | 4 | 5 | 10 | 11) {
                assert_eq!(row["status"], "available", "{row}");
                assert!(row.get("value").is_some());
            } else {
                assert_eq!(row["status"], "unreadable", "{row}");
                assert_eq!(d["reason"], "invalid");
                assert!(row.get("value").is_none());
                match ordinal {
                    1 => assert_eq!(d["process"], 1),
                    9 => assert_eq!(d["process"], 4),
                    6..=8 => assert!(d.get("process").is_none()),
                    _ => (),
                }
            }
        }
    }
    seen.sort_unstable();
    assert_eq!(seen, (0..12).collect::<Vec<_>>());
}

#[path = "mcp_reader.rs"]
mod mcp_reader;
