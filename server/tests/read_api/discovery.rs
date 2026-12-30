//! Discovery over stored measurements, including late scalar-only records and superseded attempts.
use super::*;

async fn request(address: SocketAddr, query: &str, expected: u16) -> Value {
    let path = format!("/v1/runs/{RUN}/measurements?{query}");
    let (status, _, body) = get(address, &path, Some(&address.to_string()), None).await;
    assert_eq!(status, expected, "{body}");
    assert!(body.len() <= 2 * 1024 * 1024);
    serde_json::from_str(&body).unwrap()
}

async fn extra(store: &Store, attempt: i64, step: i64, value: Value) {
    raw_extra(store, attempt, step, value.to_string()).await;
}

async fn raw_extra(store: &Store, attempt: i64, step: i64, value: String) {
    let rows = batch(attempt, &[Row { step, ..Row::default() }], false);
    let mut fields = rows.schema().fields().to_vec();
    let mut columns = rows.columns().to_vec();
    fields.push(Arc::new(Field::new("extra_json", DataType::Utf8, false)));
    columns.push(Arc::new(StringArray::from(vec![value])));
    let rows = RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).unwrap();
    store
        .storage
        .write_part(RUN, 0, attempt, &[rows], step, step)
        .await
        .unwrap();
}

fn logged(step: i64, seq: i64, name: &str) -> Row {
    Row {
        step,
        seq: Some(seq),
        scalars: Some(vec![(name.to_owned(), 0.)]),
        ..Row::default()
    }
}

#[tokio::test]
async fn a_logged_loss_and_a_backward_sum_keep_their_own_occurrences() {
    let store = store();
    extra(
        &store,
        7,
        3,
        json!({"training_loss":{"name":"loss","value":0,"contributions":1}}),
    )
    .await;
    store.scalars(7, &[logged(99, 5, "loss"), logged(99, 6, "loss")]).await;
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let page = request(address, "", 200).await;
    assert_eq!(page["scan_complete"], true);
    let items = page["items"].as_array().unwrap();
    assert_eq!(items.len(), 2);
    let (backward, scalar) = (&items[0], &items[1]);
    assert_eq!(backward["family"], "backward");
    assert_eq!(backward["name"], "loss");
    assert_eq!(backward["first"]["step"], "3");
    assert_eq!(scalar["family"], "scalar");
    assert_eq!(scalar["name"], "loss");
    assert_eq!(scalar["rank"], 0);
    assert_eq!(scalar["attempt"], "7");
    assert_eq!(scalar["count"], 2);
    assert_eq!(scalar["first"]["seq"], "5");
    assert_eq!(scalar["last"]["seq"], "6");
    assert_eq!(scalar["last"]["step"], "99");
    assert_eq!(scalar["units"], Value::Null);
    assert_ne!(scalar["id"], backward["id"]);
    let rows = store
        .reader()
        .rows(RUN, 0, &rows_query("columns=step"), None)
        .await
        .unwrap();
    assert_eq!(value(&rows)["stored_through"], json!({"attempt":7,"step":3}));
}

#[tokio::test]
async fn a_scan_continues_past_empty_matches_then_pages_by_original_name_without_rereading_parts() {
    let store = store();
    for step in 0..8 {
        store.part(1, &[Row { step, ..Row::default() }], false).await;
    }
    let keys = (0..101)
        .map(|i| logged(40, i, &format!("eval/m{:03}", 100 - i)))
        .collect::<Vec<_>>();
    store.scalars(1, &keys).await;
    let counts = Arc::new(Counts::default());
    let counting = Arc::new(Counting {
        inner: store.store.clone(),
        counts: counts.clone(),
    });
    let address = listen(Api::new(config(), counting, "".into())).await;
    let query = "q=EVAL";
    let start = request(address, query, 200).await;
    assert_eq!(start["scan_complete"], false);
    assert_eq!(start["scan_in_progress"], true);
    assert_eq!(start["items"], json!([]));
    assert_eq!(start["scanned_parts"], 8);
    let token = start["next_page_token"].as_str().unwrap();
    let first = request(address, &format!("{query}&page_token={token}"), 200).await;
    assert_eq!(first["scan_complete"], true);
    assert_eq!(first["generation"], start["generation"]);
    assert_eq!(first["items"].as_array().unwrap().len(), 100);
    assert_eq!(first["items"][0]["name"], "eval/m000");
    assert_eq!(first["items"][99]["name"], "eval/m099");
    let scanned = counts.gets.load(Ordering::SeqCst);
    let token = first["next_page_token"].as_str().unwrap();
    let next = format!("{query}&page_token={token}");
    let end = request(address, &next, 200).await;
    assert_eq!(end["items"].as_array().unwrap().len(), 1);
    assert_eq!(end["items"][0]["name"], "eval/m100");
    assert_eq!(end["next_page_token"], Value::Null);
    assert_eq!(request(address, "q=absent", 200).await["items"], json!([]));
    for params in ["q=x", "q=EVAL&rank=0", "q=EVAL&limit=2"] {
        let rejected = request(address, &format!("{params}&page_token={token}"), 409).await;
        assert_eq!(rejected["error"]["code"], "view_changed");
    }
    for params in [
        "limit=0",
        "limit=101",
        "rank=-2",
        "attempt=3",
        "q=x&q=y",
        "xxx=123",
        "page_token=x",
    ] {
        assert_eq!(request(address, params, 400).await["error"]["code"], "bad_parameter");
    }
    assert_eq!(counts.gets.load(Ordering::SeqCst), scanned);
    store.scalars(1, &[logged(1, 101, "eval/aaa")]).await;
    request(address, &next, 409).await;
    let changed = request(address, query, 200).await;
    assert_ne!(first["generation"], changed["generation"]);
    assert_eq!(changed["items"][0]["name"], "eval/aaa");
    assert_eq!(changed["items"][1]["id"], first["items"][0]["id"]);
    assert_eq!(counts.gets.load(Ordering::SeqCst), scanned + 1);
    let restart = listen(Api::new(config(), store.store.clone(), "".into())).await;
    request(
        restart,
        &format!("{query}&page_token={}", changed["next_page_token"].as_str().unwrap()),
        409,
    )
    .await;
}

fn identities(page: &Value) -> Vec<(&str, &str, &str)> {
    page["items"]
        .as_array()
        .unwrap()
        .iter()
        .map(|i| {
            (
                i["attempt"].as_str().unwrap(),
                i["name"].as_str().unwrap(),
                i["entity"].as_str().unwrap_or(""),
            )
        })
        .collect()
}

#[tokio::test]
async fn supersession_and_attempt_reorder_expire_pages_and_restore_original_history() {
    let store = store();
    store.order(&[9, 2]).await;
    store
        .part(
            9,
            &[
                Row {
                    step: 10,
                    ..Row::default()
                },
                Row {
                    step: 20,
                    grad_norm: Some(3.),
                    ..Row::default()
                },
            ],
            false,
        )
        .await;
    store.scalars(9, &[logged(20, 0, "late"), logged(18, 1, "early")]).await;
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let page = request(address, "limit=1", 200).await;
    let next = format!("limit=1&page_token={}", page["next_page_token"].as_str().unwrap());
    extra(&store, 2, 20, json!({"layers":{"decoder.0":{"mean":0.0}}})).await;
    request(address, &next, 409).await;
    let resolved = request(address, "", 200).await;
    assert_eq!(identities(&resolved), [("2", "mean", "decoder.0"), ("9", "early", "")]);
    let historical = request(address, "rank=0&attempt=9", 200).await;
    assert_eq!(
        identities(&historical),
        [("9", "early", ""), ("9", "late", ""), ("9", "grad_norm", "")]
    );
    assert_eq!(historical["generation"], resolved["generation"]);
    let first = request(address, "limit=1", 200).await;
    let cursor = format!("limit=1&page_token={}", first["next_page_token"].as_str().unwrap());
    store.order(&[2, 9]).await;
    request(address, &cursor, 409).await;
    let reordered = request(address, "", 200).await;
    assert_eq!(reordered["items"], historical["items"]);
    let rebuilt = listen(Api::new(config(), store.store.clone(), "".into())).await;
    assert_eq!(request(rebuilt, "", 200).await["items"], reordered["items"]);
    store.order(&[9, 2]).await;
    assert_eq!(request(address, "", 200).await["items"], resolved["items"]);
    request(address, &cursor, 409).await;
    request(address, "rank=3", 404).await;
}

#[tokio::test]
async fn committed_missing_and_corrupt_ranges_stay_partial_without_adopting_an_orphan() {
    use tensorquill_server::ledger::{Ledger, Writer};
    let store = store();
    store.scalars(1, &[logged(7, 1, "a"), logged(7, 2, "b")]).await;
    store.scalars(1, &[logged(7, 3, "c")]).await;
    store.scalars(1, &[logged(7, 4, "d")]).await;
    let mut ledger = Ledger::open(&store.storage, RUN, 0, 1, Writer::new("reader-test", "0123"))
        .await
        .unwrap();
    ledger.append(Default::default()).await.unwrap();
    store.scalars(1, &[logged(7, 5, "orphan")]).await;
    let dir = store._dir.path().join(format!("runs/{RUN}/rank=0/attempt=1"));
    let missing = dir.join("scalars-00000003-00000003.parquet");
    let broken = dir.join("scalars-00000004-00000004.parquet");
    let saved = std::fs::read(&broken).unwrap();
    std::fs::rename(&missing, dir.join("away")).unwrap();
    std::fs::write(&broken, b"truncated").unwrap();
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let page = request(address, "limit=1", 200).await;
    assert_eq!(page["scan_in_progress"], false);
    assert_eq!(page["scan_complete"], false);
    assert_eq!(page["items"][0]["complete"], false);
    assert_eq!(
        page["missing_ranges"],
        json!([
        {"rank":0,"attempt":"1","domain":"seq","first":"3","last":"3","reason":"missing"},
        {"rank":0,"attempt":"1","domain":"seq","first":"4","last":"4","reason":"unreadable"}])
    );
    let cursor = format!("limit=1&page_token={}", page["next_page_token"].as_str().unwrap());
    let last = request(address, &cursor, 200).await;
    assert_eq!(identities(&last), [("1", "b", "")]);
    assert_eq!(last["next_page_token"], Value::Null);
    assert_eq!(last["scan_complete"], false);
    std::fs::rename(dir.join("away"), missing).unwrap();
    std::fs::write(&broken, saved).unwrap();
    request(address, &cursor, 409).await;
    let fixed = request(address, "", 200).await;
    assert_eq!(fixed["scan_complete"], true);
    assert_eq!(
        identities(&fixed),
        [("1", "a", ""), ("1", "b", ""), ("1", "c", ""), ("1", "d", "")]
    );
}

#[tokio::test]
async fn structured_versions_keep_their_semantics_ordinals_and_independent_refusals() {
    let store = store();
    let base = json!({"name":"measure","version":1,"source":"plain","kind":"matrix","value":[1,0],"mask":[true,true],
        "dtype":"f32","shape":[1,2],"axes":["row","column"],"units":"B","reduction":"sum",
        "cadence":"step","population":"all","entity":"block","dimensions":{"shard":1}});
    let mut entries = vec![base.clone(), base.clone()];
    for (name, value) in [
        ("source", json!("adapter")),
        ("dtype", json!("f64")),
        ("shape", json!([2, 1])),
        ("axes", json!(["column", "row"])),
        ("units", json!("KiB")),
        ("reduction", json!("max")),
        ("cadence", json!("flush")),
        ("population", json!("active")),
        ("entity", json!("layer")),
        ("dimensions", json!({"shard":2})),
        ("version", json!(2)),
        ("mask", json!([false, true])),
    ] {
        let mut peer = base.clone();
        peer[name] = value;
        entries.push(peer);
    }
    let mut unspecified = base.clone();
    unspecified.as_object_mut().unwrap().remove("units");
    entries.push(unspecified);
    let measurements = json!({"version":1,"entries":entries,"omissions":[
        {"name":"other","source":"plain","reason":"inapplicable"},{"name":"wait","source":"plain","reason":"pending"},
        {"name":"private","source":"plain","reason":"denied"}],"overflow":1});
    extra(&store, 1, 27, json!({"measurements":measurements})).await;
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let page = request(address, "", 200).await;
    let items = page["items"].as_array().unwrap();
    let versions = items
        .iter()
        .filter(|i| i["name"] == "measure" && i["status"] == "available")
        .collect::<Vec<_>>();
    assert_eq!(versions.len(), 12, "{page}");
    assert_eq!(
        versions
            .iter()
            .map(|v| v["id"].as_str().unwrap())
            .collect::<std::collections::BTreeSet<_>>()
            .len(),
        12
    );
    let repeated = versions.iter().find(|v| v["count"] == 2).unwrap();
    for (key, expected) in base.as_object().unwrap() {
        if !matches!(key.as_str(), "value" | "mask") {
            assert_eq!(&repeated[key], expected, "{key}");
        }
    }
    assert_eq!(repeated["first"]["ordinal"], 0);
    assert_eq!(repeated["last"]["ordinal"], 1);
    assert!(versions.iter().any(|v| v["units"].is_null()));
    for (status, reason) in [
        ("unreadable", "unsupported_version"),
        ("unreadable", "invalid"),
        ("inapplicable", "inapplicable"),
        ("awaiting_sample", "pending"),
        ("unavailable", "denied"),
        ("unavailable", "omitted"),
    ] {
        assert!(
            items
                .iter()
                .any(|i| i["status"] == status && i["reason"] == reason && i["complete"] == false),
            "{reason}"
        );
    }
}

#[tokio::test]
async fn unsafe_labels_have_no_search_or_display_text_but_keep_distinct_original_ids() {
    let store = store();
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    store
        .scalars(
            1,
            &[
                logged(0, 0, "/tmp/private-one"),
                logged(1, 1, "/tmp/private-two"),
                logged(1, 2, "<private>"),
                logged(2, 3, "private\u{202e}"),
                logged(3, 4, "eval/loss"),
            ],
        )
        .await;
    let page = request(address, "", 200).await;
    let items = page["items"].as_array().unwrap();
    assert_eq!(items.len(), 5);
    assert_eq!(
        items
            .iter()
            .filter(|i| i["label_omitted"] == true && i["name"].is_null())
            .count(),
        4
    );
    assert!(!page.to_string().contains("private"));
    assert_eq!(
        items
            .iter()
            .map(|v| v["id"].as_str().unwrap())
            .collect::<std::collections::BTreeSet<_>>()
            .len(),
        5
    );
    assert_eq!(request(address, "q=private", 200).await["items"], json!([]));
    let filtered = request(address, "q=eval%2Floss", 200).await;
    assert_eq!(identities(&filtered), [("1", "eval/loss", "")]);
}

#[tokio::test]
async fn current_manifest_requests_and_missing_readers_do_not_change_an_older_attempt() {
    let store = store();
    store
        .part(
            8,
            &[Row {
                step: 1,
                grad_norm: Some(0.),
                ..Row::default()
            }],
            false,
        )
        .await;
    let mut manifest = json!({"run_id":RUN,"schema_version":1,"capture":{
        "mode":"full","grads":0,"system":false,"layers":["new"],"updates":true,"clip_details":true,
        "probe":null,"probe_requested":true,"probe_status":"awaiting_rank_agreement"},
        "readers":{"router":[],"attention":["named"],"update":["named"]}});
    let put = |m: &Value| write_json(store._dir.path(), &format!("runs/{RUN}/run.json"), m);
    put(&manifest);
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let first = request(address, "limit=1", 200).await;
    let cursor = format!("limit=1&page_token={}", first["next_page_token"].as_str().unwrap());
    let historical = request(address, "rank=0&attempt=8", 200).await;
    assert_eq!(identities(&historical), [("8", "grad_norm", "")]);
    let discovery = request(address, "", 200).await;
    for (name, status, reason) in [
        ("system", "disabled", "disabled"),
        ("router", "unavailable", "missing_reader"),
        ("layers", "awaiting_sample", "pending"),
        ("clip_details", "awaiting_sample", "pending"),
        ("probe", "awaiting_sample", "pending"),
    ] {
        let item = discovery["items"]
            .as_array()
            .unwrap()
            .iter()
            .find(|i| i["name"] == name)
            .unwrap();
        assert_eq!(item["status"], status);
        assert_eq!(item["reason"], reason);
        assert_eq!(item["source"], "manifest");
        assert_eq!(item["count"], 0);
        assert!(item["first"].is_null() && item["attempt"].is_null() && item["rank"].is_null());
    }
    manifest["capture"]["system"] = json!(true);
    manifest["readers"]["router"] = json!(["auto"]);
    put(&manifest);
    request(address, &cursor, 409).await;
    let current = request(address, "q=system", 200).await;
    assert_eq!(current["items"][0]["status"], "awaiting_sample");
    assert_ne!(discovery["generation"], current["generation"]);
    assert_eq!(
        historical["items"],
        request(address, "rank=0&attempt=8", 200).await["items"]
    );
}

#[tokio::test]
async fn device_activity_handler_preserves_zero_and_the_earlier_clock_beside_independent_failures() {
    let store = store();
    let activity = json!({"version":1,"source":"nvml","scope":"shared","device":"000000000000000000000abc",
        "sample_id":3,"observed_at":4.25,"clock":"unix_seconds","window":null,"gpu_busy_pct":0,"memory_activity_pct":87,
        "counters":{"version":1,"lifetime":1,"poll_id":1,"observed_at":4.5,"energy_mj":1000}});
    let system = json!({"activity_version":1,"cuda":{"allocated":20,"total":80},"nvml":{"activity":activity}});
    let first = json!({"system":system,
        "clipping":{"version":1,"calls":[{"ordinal":1,"outcome":"completed","algorithm":"norm","source":"torch","norm":2.0,
            "scope":"rank","dtype":"float32","limit":1.0,"parameters":[0],"gradients":"present","norm_type":2.0}],"omitted":1},
        "moe":{"good":[2,0],"bad":[1,-1]},"moe_refused":{"unread":"private reason"},"layers_not_read":{"other":"private path"},
        "measurements":{"version":1,"entries":[
            {"name":"phase","source":"phases","version":1,"kind":"span","value":{"process":1,"phase":"wait","start_ns":100,"end_ns":160}},
            {"name":"host_cpu","source":"host","version":1,"kind":"sample","value":{"origin":"supplied","host_id":7,"observed_ns":99,"busy_fraction":0.0}},
            {"name":"other","source":"plain","version":1,"kind":"future","value":1}
        ],"omissions":[],"overflow":0}});
    extra(&store, 3, 50, first).await;
    let mut failed = activity.clone();
    failed["sample_id"] = json!(4);
    failed["observed_at"] = json!(5.25);
    for k in ["gpu_busy_pct", "memory_activity_pct", "counters"] {
        failed.as_object_mut().unwrap().remove(k);
    }
    failed["unavailable"] = json!({"gpu_busy_pct":"denied","memory_activity_pct":"denied"});
    extra(&store,3,52,json!({"system":{"activity_version":1,"nvml":{"activity":failed}},
        "clipping":{"version":8},"measurements":{"version":2},"training_loss":{"name":"loss","value":"inf","contributions":1}})).await;
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let page = request(address, "", 200).await;
    assert!(!page.to_string().contains("private"));
    let item = |name: &str, status: &str| {
        page["items"]
            .as_array()
            .unwrap()
            .iter()
            .find(|v| v["name"] == name && v["status"] == status)
            .unwrap_or_else(|| panic!("{name} {status}"))
    };
    for (name, units, time) in [
        ("gpu_busy_pct", "%", 4.25),
        ("memory_activity_pct", "%", 4.25),
        ("energy_mj", "mJ", 4.5),
    ] {
        let sample = item(name, "available");
        assert_eq!(sample["units"], units);
        assert_eq!(sample["first"]["observed_at"], time);
        assert_eq!(sample["last"]["step"], "50");
        assert_eq!(sample["population"], "shared");
        assert_eq!(sample["source"], "nvml");
    }
    assert_eq!(item("gpu_busy_pct", "unavailable")["reason"], "denied");
    assert_eq!(item("total", "available")["units"], "B");
    assert_eq!(item("calls", "available")["first"]["ordinal"], 1);
    assert_eq!(item("calls", "unavailable")["reason"], "omitted");
    assert_eq!(item("calls", "unreadable")["reason"], "unsupported_version");
    assert_eq!(item("counts", "available")["shape"], json!([2]));
    assert_eq!(item("phase", "available")["first"]["start_ns"], "100");
    assert_eq!(item("host_cpu", "available")["first"]["observed_ns"], "99");
    assert_eq!(item("loss", "available")["family"], "backward");
    for entity in ["bad", "unread", "other"] {
        assert!(
            page["items"]
                .as_array()
                .unwrap()
                .iter()
                .any(|i| i["entity"] == entity && i["status"] == "unreadable"),
            "{entity}"
        );
    }
}

fn measurement_rows(rows: RecordBatch, versions: Option<Vec<Option<i32>>>, extra: Vec<String>) -> RecordBatch {
    let mut fields = rows.schema().fields().to_vec();
    let mut columns = rows.columns().to_vec();
    if let Some(versions) = versions {
        fields.push(Arc::new(Field::new("record_version", DataType::Int32, true)));
        columns.push(Arc::new(Int32Array::from(versions)));
    }
    fields.push(Arc::new(Field::new("extra_json", DataType::Utf8, false)));
    columns.push(Arc::new(StringArray::from(extra)));
    RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).unwrap()
}

#[tokio::test]
async fn structured_scalar_accepts_an_exact_integer_in_a_float_column_and_refuses_a_different_number() {
    let store = store();
    let values=[0,0,9_007_199_254_740_993i64].map(|n|
        json!({"measurements":{"version":1,"entries":[{"name":"future","source":"plain","kind":"scalar","version":1,"value":n}],
        "overflow":0,"omissions":[]}}).to_string());
    let rows = batch(
        1,
        &[
            logged(100, 1, "future"),
            Row {
                scalars: Some(vec![("future".into(), 0.5)]),
                ..logged(100, 2, "future")
            },
            Row {
                scalars: Some(vec![("future".into(), 9_007_199_254_740_992.)]),
                ..logged(100, 3, "future")
            },
        ],
        false,
    );
    let rows = measurement_rows(rows, Some(vec![Some(2); 3]), values.to_vec());
    store.storage.write_scalars(RUN, 0, 1, &[rows], 1, 3).await.unwrap();
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let page = request(address, "q=measurement", 200).await;
    let items = page["items"].as_array().unwrap();
    let available = items.iter().find(|i| i["status"] == "available").expect("the exact 0");
    assert_eq!(available["count"], 1);
    assert_eq!(available["first"]["seq"], "1");
    let invalid = items.iter().find(|i| i["status"] == "unreadable").unwrap();
    assert_eq!(invalid["count"], 2);
    let raw = request(address, "q=scalar", 200).await;
    assert_eq!(raw["items"].as_array().unwrap().len(), 1);
    assert_eq!(raw["items"][0]["count"], 2);
    assert_eq!(raw["items"][0]["first"]["seq"], "2");
    assert_eq!(raw["items"][0]["last"]["seq"], "3");
}

#[tokio::test]
async fn discovery_continues_across_row_groups_and_refuses_unidentified_and_oversized_parts() {
    use parquet::arrow::ArrowWriter;
    use parquet::file::properties::WriterProperties;
    let store = store();
    let dir = store._dir.path().join(format!("runs/{RUN}/rank=0/attempt=1"));
    std::fs::create_dir_all(&dir).unwrap();
    let rows = batch(
        1,
        &(0..400)
            .map(|step| Row {
                step,
                grad_norm: (175..225).contains(&step).then_some(1.),
                ..Row::default()
            })
            .collect::<Vec<_>>(),
        false,
    );
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(200))
        .build();
    let mut writer = ArrowWriter::try_new(
        std::fs::File::create(dir.join("part-00000000-00000399.parquet")).unwrap(),
        rows.schema(),
        Some(props),
    )
    .unwrap();
    writer.write(&rows).unwrap();
    writer.close().unwrap();
    let unknown = rows.slice(0, 1).project(&[4]).unwrap();
    let mut writer = ArrowWriter::try_new(
        std::fs::File::create(dir.join("part-00000400-00000400.parquet")).unwrap(),
        unknown.schema(),
        None,
    )
    .unwrap();
    writer.write(&unknown).unwrap();
    writer.close().unwrap();
    std::fs::File::create(dir.join("part-00000401-00000401.parquet"))
        .unwrap()
        .set_len(64 * 1024 * 1024 + 1)
        .unwrap();
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let page = request(address, "", 200).await;
    assert_eq!(page["items"][0]["count"], 50);
    assert_eq!(page["items"][0]["first"]["step"], "175");
    assert_eq!(page["items"][0]["last"]["step"], "224");
    assert_eq!(page["missing_ranges"][0]["first"], "400");
    assert_eq!(page["missing_ranges"][0]["reason"], "unreadable");
    assert_eq!(page["missing_ranges"][1]["reason"], "limit");
}

#[tokio::test]
async fn rolling_back_does_not_fetch_compatible_training_or_scalar_prefixes_again() {
    let store = store();
    store.order(&[1, 2]).await;
    store.scalars(1, &[logged(2, 1, "early")]).await;
    store
        .part(
            1,
            &[Row {
                step: 2,
                grad_norm: Some(1.),
                ..Row::default()
            }],
            false,
        )
        .await;
    store
        .part(
            1,
            &[
                Row {
                    step: 5,
                    grad_norm: Some(2.),
                    ..Row::default()
                },
                Row {
                    step: 6,
                    grad_norm: Some(3.),
                    ..Row::default()
                },
            ],
            false,
        )
        .await;
    let counts = Arc::new(Counts::default());
    let counting = Arc::new(Counting {
        inner: store.store.clone(),
        counts: counts.clone(),
    });
    let address = listen(Api::new(config(), counting, "".into())).await;
    assert_eq!(request(address, "q=grad_norm", 200).await["items"][0]["count"], 3);
    let prior = counts.gets.load(Ordering::SeqCst);
    store
        .part(
            2,
            &[Row {
                step: 6,
                ..Row::default()
            }],
            false,
        )
        .await;
    let page = request(address, "", 200).await;
    assert_eq!(identities(&page), [("1", "early", ""), ("1", "grad_norm", "")]);
    assert_eq!(page["items"][1]["count"], 2);
    // The new part and the one straddling step 6. The order and the two earlier parts stay cached.
    assert_eq!(counts.gets.load(Ordering::SeqCst) - prior, 2);
}

#[tokio::test]
async fn oversized_invalid_and_refused_structured_siblings_do_not_become_samples() {
    let store = store();
    let facts = serde_json::Map::from_iter((0..63).map(|i| (format!("field_{i}_{}", "x".repeat(45)), json!(1))));
    let bad = json!({"name":"oversize","kind":"calls","version":1,"source":"plain","value":vec![facts;32]});
    assert!(bad.to_string().len() > 65_536);
    let source = json!({"measurements":{"version":1,"overflow":17,"entries":[
        bad,{"name":"with.prompt","version":1,"source":"plain","kind":"scalar","value":2},
        {"name":"ok","version":1,"source":"plain","kind":"scalar","value":1},
        {"name":"incomplete","version":1,"source":"plain","kind":"scalar","value":0,"dimensions":{"rank":1}}],
        "omissions":[{"reason":"unsafe_name"}]},
        "clipping":{"version":1,"calls":[],"omitted":6}});
    extra(&store, 1, 1, source).await;
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let page = request(address, "", 200).await;
    let items = page["items"].as_array().unwrap();
    let valid = items
        .iter()
        .filter(|i| i["status"] == "available")
        .map(|i| i["name"].as_str().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(valid, ["ok"]);
    for (family, omitted) in [("measurement", 17), ("clipping", 6)] {
        let item = items
            .iter()
            .find(|i| i["family"] == family && i["reason"] == "omitted")
            .unwrap();
        assert_eq!(item["omitted"], omitted);
    }
}

#[tokio::test]
async fn an_unreadable_order_discloses_the_numeric_fallback_without_losing_historic_evidence() {
    let store = store();
    store.order(&[9, 2]).await;
    for (attempt, key) in [(9, "before"), (2, "after")] {
        extra(&store, attempt, 3, json!({"scalars":{key:1}})).await;
    }
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let ordered = request(address, "", 200).await;
    assert_eq!(identities(&ordered), [("2", "after", "")]);
    write_json(
        store._dir.path(),
        &format!("runs/{RUN}/rank=0/attempts.json"),
        &json!({"attempts":null}),
    );
    let fallback = request(address, "", 200).await;
    assert_eq!(identities(&fallback), [("9", "before", "")]);
    assert_eq!(fallback["scan_complete"], false);
    assert_eq!(fallback["missing_ranges"][0]["domain"], "attempts");
    assert_eq!(
        identities(&request(address, "rank=0&attempt=2", 200).await),
        [("2", "after", "")]
    );
    store.order(&[9, 2]).await;
    assert_eq!(request(address, "", 200).await["items"], ordered["items"]);
}

#[tokio::test]
async fn long_histories_advance_the_cursor_while_reading_metadata_and_while_reading_parts() {
    use tensorquill_server::ledger::{Ledger, Writer};
    let store = store();
    for step in 0..17 {
        let name = if step == 16 { "first" } else { "second" };
        store.scalars(1, &[logged(step, step, name)]).await;
    }
    let mut ledger = Ledger::open(&store.storage, RUN, 0, 1, Writer::new("reader-test", "0123"))
        .await
        .unwrap();
    for _ in 0..65 {
        ledger.append(Default::default()).await.unwrap();
    }
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let mut page = request(address, "limit=1", 200).await;
    let mut tokens = std::collections::BTreeSet::new();
    for expected in [0, 8, 16] {
        assert_eq!(page["scan_in_progress"], true);
        assert_eq!(page["scanned_parts"], expected);
        let token = page["next_page_token"].as_str().unwrap().to_owned();
        assert!(tokens.insert(token.clone()), "cursor repeated");
        page = request(address, &format!("limit=1&page_token={token}"), 200).await;
    }
    assert_eq!(page["scan_complete"], true);
    assert_eq!(page["total_parts"], 17);
    assert_eq!(identities(&page), [("1", "first", "")]);
    let last = request(
        address,
        &format!("limit=1&page_token={}", page["next_page_token"].as_str().unwrap()),
        200,
    )
    .await;
    assert_eq!(identities(&last), [("1", "second", "")]);
    assert_eq!(last["items"][0]["count"], 16);
}

#[tokio::test]
async fn a_retried_read_replaces_the_partial_generation_and_reuses_the_successes() {
    let store = store();
    for (seq, name) in ["a", "b", "c"].into_iter().enumerate() {
        store.scalars(1, &[logged(0, seq as i64, name)]).await;
    }
    let counts = Arc::new(Counts::default());
    counts.refuse_next_part.store(true, Ordering::SeqCst);
    let counting = Arc::new(Counting {
        inner: store.store.clone(),
        counts: counts.clone(),
    });
    let address = listen(Api::new(config(), counting, "".into())).await;
    let partial = request(address, "limit=1", 200).await;
    assert_eq!(partial["scan_complete"], false);
    assert_eq!(partial["missing_ranges"][0]["reason"], "store_unavailable");
    assert_eq!(identities(&partial), [("1", "b", "")]);
    let token = format!("limit=1&page_token={}", partial["next_page_token"].as_str().unwrap());
    assert_eq!(identities(&request(address, &token, 200).await), [("1", "c", "")]);
    let n = counts.gets.load(Ordering::SeqCst);
    let full = request(address, "", 200).await;
    assert_eq!(full["scan_complete"], true);
    assert_eq!(identities(&full), [("1", "a", ""), ("1", "b", ""), ("1", "c", "")]);
    assert_eq!(counts.gets.load(Ordering::SeqCst), n + 1);
    assert_ne!(full["generation"], partial["generation"]);
    request(address, &token, 409).await;
}

#[tokio::test]
async fn probes_and_parameter_groups_preserve_their_entity_shape_and_population() {
    let store = store();
    let probe = json!({"attention":{"block":{"map":[[1.,0.],[0.,1.]],"max_logit":[0.,2.],"entropy_share":[1.,0.]}},
        "histograms":{"projection":{"lo":-1.0,"hi":1.0,"counts":[1,2,1],"nonfinite":0}}});
    let clipping = json!({"version":1,"calls":[{"ordinal":1,"parameters":[0],"algorithm":"norm","scope":"rank","source":"torch","outcome":"completed"},
        {"ordinal":2,"parameters":[1],"algorithm":"norm","scope":"rank","source":"torch","outcome":"completed"}],"omitted":0});
    extra(&store, 1, 5, json!({"probe":probe,"clipping":clipping})).await;
    extra(
        &store,
        1,
        6,
        json!({"probe":{"attention":{"block":{"max_logit":[2.,3.]}}},
        "probe_maps":{"block":[[1.,0.],[0.,1.]]},"probe_histograms":probe["histograms"]}),
    )
    .await;
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let page = request(address, "", 200).await;
    let items = page["items"].as_array().unwrap();
    for (name, entity, kind, shape) in [
        ("map", "block", "matrix", json!([2, 2])),
        ("max_logit", "block", "vector", json!([2])),
        ("histogram", "projection", "distribution", json!([3])),
    ] {
        let item = items
            .iter()
            .find(|i| i["name"] == name)
            .unwrap_or_else(|| panic!("missing {name}"));
        assert_eq!(item["count"], 2);
        assert_eq!(item["entity"], entity);
        assert_eq!(item["kind"], kind);
        assert_eq!(item["shape"], shape);
    }
    let calls = items.iter().filter(|i| i["family"] == "clipping").collect::<Vec<_>>();
    assert_eq!(calls.len(), 2);
    assert_ne!(calls[0]["id"], calls[1]["id"]);
}

#[tokio::test]
async fn structured_private_labels_are_never_indexed_or_searchable() {
    let store = store();
    let scalar = |name: &str| json!({"name":name,"kind":"scalar","value":1,"source":"plain","version":1});
    let mut entries = vec![scalar("curl/pathfinder"), scalar("bad.name")];
    for (field, value) in [
        ("source", json!("hidden.local")),
        ("entity", json!("host.local")),
        ("units", json!("units/path")),
        ("dimensions", json!({"workerPID":1})),
        ("dimensions", json!({"inputPath":6})),
        ("dimensions", json!({"pid":42})),
        ("metadata", json!({"rawSampleId":2})),
        ("dimensions", json!({"workerHostName":1})),
        ("metadata", json!({"accessKey":9})),
    ] {
        let mut entry = scalar("forbidden");
        entry[field] = value;
        entries.push(entry);
    }
    entries.push(json!({"name":"forbidden","kind":"sample","source":"plain","version":1,
        "value":{"at_ns":1,"workerP_Id":8}}));
    extra(
        &store,
        7,
        2,
        json!({"grad_norms":{"layer.0":0},
        "measurements":{"version":1,"entries":entries,"omissions":[
            {"name":"bad.name","reason":"denied"},{"name":"forbidden","source":"another.local","reason":"denied"},
            {"name":"forbidden","reason":"unsafe_name"},{"reason":"unsafe_name"},
            {"name":"valid","source":"plain","reason":"denied"}],"overflow":0}}),
    )
    .await;
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let page = request(address, "", 200).await;
    let raw = page.to_string();
    for text in [
        "bad.name",
        "forbidden",
        "hidden.local",
        "host.local",
        "workerPID",
        "inputPath",
        "another.local",
    ] {
        assert!(!raw.contains(text), "{text}");
        assert_eq!(request(address, &format!("q={text}"), 200).await["items"], json!([]));
    }
    let items = page["items"].as_array().unwrap();
    assert!(items.iter().any(|i| i["entity"] == "layer.0"));
    assert!(items
        .iter()
        .any(|i| i["name"] == "curl/pathfinder" && i["status"] == "available"));
    assert!(items.iter().any(|i| i["name"] == "valid" && i["reason"] == "denied"));
    assert!(items.iter().any(|i| i["reason"] == "unsafe_name"));
    assert!(items.iter().any(|i| i["reason"] == "invalid" && i["count"] == 14));
}

#[tokio::test]
async fn observer_population_and_attachment_distinguish_otherwise_identical_observations() {
    let store = store();
    let typed = json!({"measurements":{"version":1,"entries":[{"name":"score","source":"plain",
        "version":1,"value":0,"kind":"scalar"}],"omissions":[],"overflow":0}});
    let rows = batch(
        1,
        &[logged(4, 1, "loss"), logged(4, 2, "loss"), logged(4, 3, "score")],
        false,
    );
    let rows = measurement_rows(
        rows,
        Some(vec![Some(2); 3]),
        vec!["{}".to_owned(), json!({"whole":true}).to_string(), typed.to_string()],
    );
    store.storage.write_scalars(RUN, 0, 1, &[rows], 1, 3).await.unwrap();
    extra(&store, 1, 4, typed).await;
    extra(
        &store,
        1,
        5,
        json!({"clip_grad_norm":0,"system":{"cuda":{"total":8,"allocated":2}}}),
    )
    .await;
    extra(&store, 1, 6, json!({"clip_grad_norm":1,"clip_grad_norm_whole":true})).await;
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let page = request(address, "", 200).await;
    let items = page["items"].as_array().unwrap();
    for (name, field, a, b) in [
        ("loss", "population", "rank", "job"),
        ("clip_grad_norm", "population", "rank", "job"),
        ("score", "attachment", "scalar", "training"),
    ] {
        let found = items.iter().filter(|i| i["name"] == name).collect::<Vec<_>>();
        assert_eq!(found.len(), 2, "{name}");
        assert_ne!(found[0]["id"], found[1]["id"]);
        for v in [a, b] {
            assert!(found.iter().any(|i| i[field] == v && i["rank"] == 0 && i["count"] == 1));
        }
    }
    assert!(items
        .iter()
        .any(|i| i["name"] == "total" && i["population"] == "device"));
    assert!(items
        .iter()
        .any(|i| i["name"] == "allocated" && i["population"] == "process"));
}

#[tokio::test]
async fn spread_vectors_require_supported_width_and_preserve_private_launch_and_group_identity() {
    let store = store();
    for (n, scope) in [
        Value::Null,
        json!({"launch":"private-a","group":[0,1]}),
        json!({"launch":"private-b","group":[0,1]}),
        json!({"launch":"private-a","group":[0,2]}),
    ]
    .into_iter()
    .enumerate()
    {
        let mut row = json!({"replica_spread":{"weight":[1,0]}});
        if !scope.is_null() {
            row["replica_spread_scope"] = scope;
        }
        extra(&store, 1, n as i64, row).await;
    }
    extra(
        &store,
        1,
        4,
        json!({"replica_spread":{"weight":[1,2,3],"empty":[],"width":[0],"bad":[0,true],"scalar":5}}),
    )
    .await;
    extra(
        &store,
        1,
        5,
        json!({"replica_spread":{"missing":[0,0]},"replica_spread_scope":{"group":[0]}}),
    )
    .await;
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let page = request(address, "", 200).await;
    assert!(!page.to_string().contains("private-"));
    let items = page["items"].as_array().unwrap();
    let good = items.iter().filter(|i| i["status"] == "available").collect::<Vec<_>>();
    assert_eq!(good.len(), 5);
    assert!(good.iter().all(|i| i["count"] == 1 && i["entity"] == "weight"));
    let both = good.iter().filter(|i| i["group"] == json!([0, 1])).collect::<Vec<_>>();
    assert_eq!(both.len(), 2);
    assert_ne!(both[0]["id"], both[1]["id"]);
    for entity in ["empty", "width", "bad", "scalar", "missing"] {
        assert!(items.iter().any(|i| i["entity"] == entity && i["reason"] == "invalid"));
    }
}

#[tokio::test]
async fn failed_probes_and_checks_never_prove_requested_evidence_before_a_later_success() {
    let store = store();
    write_json(
        store._dir.path(),
        &format!("runs/{RUN}/run.json"),
        &json!({"schema_version":1,"run_id":RUN,
        "capture":{"probe":true,"replica":true,"frozen_check":true,"grads":2,"updates":true}}),
    );
    extra(
        &store,
        1,
        1,
        json!({"probe":{"error":"private-detail","attention":{"bad":{"max_logit":[1]}},
        "attention_restore_failed":{"x":"private-detail"},"attention_reader_failed":{"y":"private-detail"}},
        "weights_unchanged":true,"frozen_weights":{"v":1,"unavailable":"private-detail"},
        "replica":{"v":1,"group":[0],"launch":"private-detail","params":{},"unread":{"p":"private-detail"}},
        "replica_spread":{"p":[0,0]},"grads_not_read":{"p":"private-detail"},"update_not_read":{"p":"private-detail"}}),
    )
    .await;
    extra(&store, 1, 2, json!({"probe":{"not_run":"private-detail"}})).await;
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    for available in [false, true] {
        if available {
            extra(&store,1,3,json!({"probe":{"attention":{"x":{"max_logit":[1]}},
                "attention_not_read":{"z":"private-detail"}},
                "frozen_weights":{"v":1,"every":2,"samples":8,"watched":2,"compared":1},
                "replica":{"v":1,"group":[0],"launch":"private-detail","params":{"p":{"fp":[1,2,3],"dtype":"float32","shape":[2]}},"unread":{}},
                "grad_norms":{"p":1},"update_rms":{"p":0}})).await;
        }
        let page = request(address, "", 200).await;
        assert!(!page.to_string().contains("private-detail"));
        let items = page["items"].as_array().unwrap();
        for name in ["probe", "grads", "updates", "replica", "frozen_check"] {
            assert!(
                items
                    .iter()
                    .any(|i| i["family"] == "request" && i["name"] == name && i["observed_in_run"] == available),
                "{name} {available}"
            );
        }
        assert!(!items.iter().any(|i| i["entity"] == "bad"));
        for (name, reason) in [
            ("probe", "failed"),
            ("probe", "not_run"),
            ("attention_restore_failed", "failed"),
            ("attention_reader_failed", "failed"),
            ("grad_norms", "refused"),
            ("update_rms", "refused"),
            ("frozen_check", "unavailable"),
            ("replica", "refused"),
        ] {
            assert!(
                items
                    .iter()
                    .any(|i| i["name"] == name && i["reason"] == reason && i["status"] != "available"),
                "{name} {reason}"
            );
        }
        if available {
            assert!(items
                .iter()
                .any(|i| i["entity"] == "z" && i["name"] == "attention_not_read" && i["reason"] == "refused"));
            assert!(items.iter().any(|i| i["family"] == "probe"
                && i["name"] == "probe"
                && i["status"] == "available"
                && i["count"] == 1));
        }
    }
}

#[tokio::test]
async fn partial_clipping_keeps_known_ordinals_and_an_explicit_gap_without_inventing_calls() {
    let store = store();
    for (n, data) in [
        json!({"version":1,"calls":[],"omitted":0,"incomplete":"compiled"}),
        json!({"version":1,"calls":[{"ordinal":2}],"incomplete":"buffer"}),
        json!({"version":1,"calls":[{"ordinal":1}],"omitted":0,"incomplete":"unobserved"}),
        json!({"version":1,"calls":[{"ordinal":5}],"omitted":2}),
        json!({"version":1,"calls":[{"ordinal":1},{"ordinal":1}],"omitted":0}),
        json!({"version":1,"calls":[],"incomplete":"private-detail","omitted":0}),
        json!({"version":1,"calls":[],"omitted":null,"incomplete":"compiled"}),
        json!({"version":1,"calls":[{"ordinal":1}],"omitted":0}),
    ]
    .into_iter()
    .enumerate()
    {
        extra(&store, 1, n as i64, json!({"clipping":data})).await;
    }
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let page = request(address, "", 200).await;
    let items = page["items"].as_array().unwrap();
    assert!(!page.to_string().contains("private-detail"));
    for reason in ["compiled", "buffer", "unobserved"] {
        assert!(
            items
                .iter()
                .any(|i| i["reason"] == reason && i["status"] == "unavailable" && i["complete"] == false),
            "{reason}"
        );
    }
    assert!(items.iter().any(|i| i["reason"] == "invalid" && i["count"] == 4));
    let known = items.iter().filter(|i| i["status"] == "available").collect::<Vec<_>>();
    assert_eq!(known.len(), 3);
    assert!(known.iter().any(|i| i["complete"] == true && i["count"] == 1));
    assert!(known.iter().any(|i| i["reason"] == "buffer"
        && i["complete"] == false
        && i["first"]["ordinal"] == 2
        && i["omitted"] == Value::Null));
    assert!(known.iter().any(|i| i["reason"] == "unobserved"
        && i["complete"] == false
        && i["first"]["ordinal"] == 1
        && i["omitted"] == 0));
}

#[tokio::test]
async fn router_zero_counts_suppression_and_scoring_do_not_become_false_read_failures() {
    let store = store();
    extra(&store,1,1,json!({"moe":{"g":[0,0]},"moe_stats":{"g":{"routed_tokens":0,"called":false},"idle":{"called":false}},
        "moe_unassigned":{"g":0},"moe_left_out":{"g":[0,1]},
        "token_entropy":{"g":{"mean":null,"called":false,"tokens":0},"other":{"mean":null,"tokens":0,"called":true,"held":true}}})).await;
    extra(
        &store,
        1,
        2,
        json!({"moe":{"g":[1,1]},"token_entropy":{"g":{"mean":0.4,"tokens":2,"scoring":"sigmoid"}}}),
    )
    .await;
    extra(
        &store,
        1,
        3,
        json!({"moe":{"g":[1,0]},"token_entropy":{"g":{"mean":0.1,"tokens":1}},
        "moe_refused":{"b":"private-detail"},"token_entropy_refused":{"z":"private-detail"}}),
    )
    .await;
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let page = request(address, "", 200).await;
    let items = page["items"].as_array().unwrap();
    assert!(items
        .iter()
        .any(|i| i["entity"] == "idle" && i["called"] == false && i["reason"] == "not_run"));
    assert!(items
        .iter()
        .any(|i| i["name"] == "counts" && i["status"] == "available" && i["no_tokens"] == true));
    assert!(items
        .iter()
        .any(|i| i["name"] == "moe_unassigned" && i["status"] == "available"));
    assert!(items
        .iter()
        .any(|i| i["name"] == "moe_left_out" && i["shape"] == json!([2])));
    assert!(!items
        .iter()
        .any(|i| matches!(i["name"].as_str(), Some("scoring" | "called" | "held"))));
    assert!(items
        .iter()
        .any(|i| i["name"] == "token_entropy" && i["reason"] == "no_tokens" && i["called"] == false));
    assert!(items
        .iter()
        .any(|i| i["name"] == "token_entropy" && i["reason"] == "held" && i["held"] == true));
    for kind in ["sigmoid", "softmax"] {
        assert!(items.iter().any(|i| i["name"] == "token_entropy"
            && i["status"] == "available"
            && i["scoring"] == kind
            && i["count"] == 1));
    }
    for entity in ["b", "z"] {
        assert!(items.iter().any(|i| i["entity"] == entity && i["reason"] == "refused"));
    }
}

#[tokio::test]
async fn large_logged_integers_leave_typed_siblings_and_exact_distribution_boundaries_intact() {
    let store = store();
    let distribution = |name: &str, edges: Value| {
        json!({"name":name,"source":"plain","version":1,"kind":"distribution",
        "value":{"edges":edges,"counts":[1],"finite":1,"underflow":0,"overflow":0,"nan":0,"posinf":0,"neginf":0}})
    };
    let n = 9_007_199_254_740_992i64;
    let raw = json!({"scalars":{"ordinary":9223372036854775809u64,"huge":"huge-value"},
    "measurements":{"version":1,"overflow":0,"omissions":[],"entries":[
        {"name":"sibling","source":"plain","kind":"scalar","version":1,"value":1},
        {"name":"too_wide","source":"plain","kind":"scalar","version":1,"value":"large-value"},
        distribution("exact",json!([n,n+1])),distribution("mixed",json!([n as f64,n+1])),
        distribution("reverse",json!([n+1,n as f64])),distribution("equal",json!([n as f64,n])),
        distribution("negative",json!([-n-1,-(n as f64)])),distribution("unsigned",json!([0,9223372036854775809u64]))
    ]}})
    .to_string()
    .replace("\"huge-value\"", &format!("1{}", "0".repeat(400)))
    .replace("\"large-value\"", "18446744073709551616");
    raw_extra(&store, 1, 1, raw).await;
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let page = request(address, "", 200).await;
    let items = page["items"].as_array().unwrap();
    for name in ["huge", "ordinary", "sibling", "exact", "mixed", "negative"] {
        assert!(
            items.iter().any(|i| i["name"] == name && i["status"] == "available"),
            "{name}"
        );
    }
    assert!(items.iter().any(|i| i["reason"] == "invalid" && i["count"] == 4));
}

#[tokio::test]
async fn known_ranks_without_stored_parts_have_empty_history() {
    let store = store();
    write_json(
        store._dir.path(),
        &format!("runs/{RUN}/rank=0/attempts.json"),
        &json!([]),
    );
    write_json(
        store._dir.path(),
        &format!("runs/{RUN}/watchdog.json"),
        &json!({"run_id":RUN,"schema_version":1,
        "written_at_ms":1,"summary":"active","world_size":2,"ranks":[{"rank":1,"state":"active","attempt":1}]}),
    );
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    for rank in [0, 1] {
        let page = request(address, &format!("rank={rank}"), 200).await;
        assert_eq!(page["items"], json!([]));
        assert_eq!(page["total_parts"], 0);
    }
    request(address, "rank=2", 404).await;
}

#[tokio::test]
async fn unreadable_columns_leave_a_range_under_search_and_on_reuse() {
    let store = store();
    let rows = batch(
        1,
        &[Row {
            step: 3,
            grad_norm: Some(2.),
            ..Row::default()
        }],
        false,
    );
    let mut fields = rows.schema().fields().to_vec();
    let mut columns = rows.columns().to_vec();
    fields.push(Arc::new(Field::new("extra_json", DataType::Utf8, false)));
    columns.push(Arc::new(StringArray::from(vec!["{"])));
    let rows = RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).unwrap();
    store.storage.write_part(RUN, 0, 1, &[rows], 3, 3).await.unwrap();
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    for q in ["q=absent", "q=grad_norm", "q=absent"] {
        let page = request(address, q, 200).await;
        assert_eq!(page["scan_complete"], false);
        assert_eq!(
            page["missing_ranges"],
            json!([{"rank":0,"attempt":"1","domain":"step","first":"3","last":"3","reason":"unreadable","indexed_columns":true}])
        );
        if q == "q=grad_norm" {
            assert_eq!(page["items"][0]["status"], "available");
            assert_eq!(page["items"][0]["complete"], false);
            store.scalars(1, &[logged(4, 1, "later")]).await;
        } else {
            assert_eq!(page["items"], json!([]));
        }
    }
}

#[tokio::test]
async fn incomplete_or_conflicting_ledger_membership_is_never_a_complete_scan() {
    use tensorquill_server::ledger::{Ledger, Writer};
    let store = store();
    store.scalars(1, &[logged(1, 1, "a"), logged(1, 2, "b")]).await;
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let first = request(address, "limit=1", 200).await;
    let dir = store._dir.path().join(format!("runs/{RUN}/rank=0/attempt=1/ledger"));
    let mut ledger = Ledger::open(&store.storage, RUN, 0, 1, Writer::new("membership-test", "0123"))
        .await
        .unwrap();
    ledger.append(Default::default()).await.unwrap();
    let path = dir.join("00000000000000000001.json");
    let original: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    for bad in [
        json!({"ledger":1,"n":1}),
        json!({"kind":"delta"}),
        json!({"prev":1}),
        json!({"folds":4}),
        json!({"files":[]}),
        json!({"totals":null}),
    ] {
        let mut doc = original.clone();
        if bad.get("ledger").is_some() {
            doc = bad;
        } else {
            doc.as_object_mut().unwrap().extend(bad.as_object().unwrap().clone());
        }
        std::fs::write(&path, doc.to_string()).unwrap();
        request(address, "", 503).await;
    }
    std::fs::write(&path, original.to_string()).unwrap();
    let mut delta = original.clone();
    for k in ["totals", "prev"] {
        delta.as_object_mut().unwrap().remove(k);
    }
    delta["kind"] = json!("delta");
    delta["files"] = json!([]);
    delta["n"] = json!(2);
    let next = dir.join("00000000000000000002.json");
    std::fs::write(&next, delta.to_string()).unwrap();
    request(address, "", 503).await;
    delta["folds"] = json!(1);
    std::fs::write(&next, delta.to_string()).unwrap();
    let page = request(address, "", 200).await;
    assert_eq!(page["membership"], "ledger");
    assert_eq!(first["membership"], "listed");
    assert_eq!(page["items"].as_array().unwrap().len(), 2);
    request(
        address,
        &format!("limit=1&page_token={}", first["next_page_token"].as_str().unwrap()),
        409,
    )
    .await;
    let mut checkpoint = original.clone();
    checkpoint["n"] = json!(3);
    checkpoint["folds"] = json!(2);
    checkpoint["prev"] = json!(1);
    let repeated = dir.join("00000000000000000003.json");
    std::fs::write(&repeated, checkpoint.to_string()).unwrap();
    request(address, "", 503).await;
    checkpoint["files"] = json!([]);
    std::fs::write(&repeated, checkpoint.to_string()).unwrap();
    assert_eq!(request(address, "", 200).await["items"], page["items"]);
    store.scalars(2, &[logged(2, 3, "c")]).await;
    assert_eq!(request(address, "", 200).await["membership"], "mixed");
}

#[tokio::test]
async fn request_capacity_is_shared_with_observations_and_recomputed_on_refresh() {
    let store = store();
    let manifest = |n| {
        write_json(
            store._dir.path(),
            &format!("runs/{RUN}/run.json"),
            &json!({"run_id":RUN,
        "schema_version":1,"capture":{"probe":true,"layers":(0..n).map(|n|format!("block{n}")).collect::<Vec<_>>()}}),
        )
    };
    manifest(40000);
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let page = request(address, "q=block39999", 200).await;
    assert_eq!(page["scan_complete"], false);
    assert_eq!(page["scan_in_progress"], false);
    assert_eq!(page["items"], json!([]));
    assert_eq!(page["missing_ranges"], json!([{"domain":"manifest","reason":"limit"}]));
    assert_eq!(request(address, "q=block0", 200).await["items"][0]["name"], "layers");
    assert_eq!(
        request(address, "q=probe", 200).await["items"][0]["reason"],
        "incomplete_scan"
    );
    manifest(28000);
    let clear = request(address, "q=block27999", 200).await;
    assert_eq!(clear["scan_complete"], true);
    assert_eq!(clear["items"][0]["entity"], "block27999");
    let scalars = Value::Object((0..6000).map(|i| (format!("logged{i}"), json!(1))).collect());
    extra(&store, 1, 2, json!({"scalars":scalars})).await;
    let full = request(address, "q=logged0", 200).await;
    assert_eq!(full["items"][0]["status"], "available");
    assert_eq!(full["scan_complete"], false);
    assert!(request(address, "q=block27999", 200).await["items"]
        .as_array()
        .unwrap()
        .is_empty());
    manifest(5);
    let refreshed = request(address, "q=logged0", 200).await;
    assert_eq!(refreshed["scan_complete"], true);
    assert_eq!(refreshed["items"][0]["count"], 1);
}

#[tokio::test]
async fn dictionary_encoded_payloads_are_limited_by_decoded_work() {
    use parquet::arrow::ArrowWriter;
    let store = store();
    let dir = store._dir.path().join(format!("runs/{RUN}/rank=0/attempt=1"));
    std::fs::create_dir_all(&dir).unwrap();
    let rows = batch(
        1,
        &(0..512).map(|step| Row { step, ..Row::default() }).collect::<Vec<_>>(),
        false,
    );
    let mut fields = rows.schema().fields().to_vec();
    let mut columns = rows.columns().to_vec();
    fields.push(Arc::new(Field::new("extra_json", DataType::Utf8, false)));
    let repeated = json!({"padding":"x".repeat(132*1024),"grad_norm":0}).to_string();
    columns.push(Arc::new(StringArray::from(vec![repeated.as_str(); 512])));
    let rows = RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).unwrap();
    let path = dir.join("part-00000000-00000511.parquet");
    let mut writer = ArrowWriter::try_new(std::fs::File::create(&path).unwrap(), rows.schema(), None).unwrap();
    writer.write(&rows).unwrap();
    writer.close().unwrap();
    assert!(std::fs::metadata(&path).unwrap().len() < 1024 * 1024);
    extra(&store, 1, 512, json!({"grad_norm":3})).await;
    extra(&store, 1, 513, json!({"grad_norm":1,"padding":"a".repeat(1024*1024)})).await;
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let page = request(address, "", 200).await;
    assert_eq!(page["scan_complete"], false);
    assert_eq!(page["items"][0]["count"], 1);
    assert_eq!(page["missing_ranges"][0]["reason"], "limit");
    assert_eq!(page["missing_ranges"][0]["last"], "511");
    assert_eq!(page["missing_ranges"][1]["reason"], "limit");
}

#[tokio::test]
async fn sample_identifier_boundaries_protect_structured_facts_and_omissions() {
    let store = store();
    let private = [
        "rawSampleIdSlot",
        "rawSampleIDSlot",
        "rawSampleIdsSlot",
        "row_SampleI_DSize",
        "SampleIDSuffix",
        "SampleIDSsPerStep",
    ];
    let mut entries = Vec::new();
    for name in private {
        entries.push(
            json!({"name":"hidden","source":"plain","version":1,"kind":"scalar","value":1,"dimensions":{name:9}}),
        );
    }
    entries.push(
        json!({"name":"ordinary","source":"plain","version":1,"kind":"scalar","value":1,
        "dimensions":{"sampleIdentity":1,"batch_id":42}}),
    );
    entries.push(json!({"name":"hidden","source":"SampleIdSlot","version":1,"kind":"scalar","value":1}));
    extra(
        &store,
        1,
        1,
        json!({"measurements":{"version":1,"overflow":0,"entries":entries,"omissions":[
            {"name":"validation/rawSampleIDSlot","reason":"denied"},
            {"name":"hidden","source":"SampleIdSize","reason":"unavailable"}
        ]}}),
    )
    .await;
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let page = request(address, "", 200).await;
    assert_eq!(request(address, "q=hidden", 200).await["items"], json!([]));
    let items = page["items"].as_array().unwrap();
    assert_eq!(items.len(), 2);
    assert!(items.iter().any(|i| i["reason"] == "invalid" && i["count"] == 9));
    assert!(items
        .iter()
        .any(|i| i["name"] == "ordinary" && i["dimensions"]["sampleIdentity"] == 1));
    for name in private {
        assert!(!page.to_string().contains(name));
    }
}

#[tokio::test]
async fn frozen_checks_keep_baselines_and_partial_comparisons_but_require_watched_evidence() {
    let store = store();
    write_json(
        store._dir.path(),
        &format!("runs/{RUN}/run.json"),
        &json!({"run_id":RUN,
        "schema_version":1,"capture":{"frozen_check":true}}),
    );
    for (step, data) in [
        json!({"v":1,"compared":4}),
        json!({"v":1,"watched":true,"compared":4}),
        json!({"v":1,"watched":-1}),
        json!({"v":1,"watched":4,"compared":"four"}),
        json!({"v":2,"watched":4,"compared":4}),
        json!({"v":1,"unavailable":"private-detail","refused":{"x":"private-detail"}}),
    ]
    .into_iter()
    .enumerate()
    {
        extra(&store, 1, step as i64, json!({"frozen_weights":data})).await;
    }
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let page = request(address, "", 200).await;
    let items = page["items"].as_array().unwrap();
    assert!(items
        .iter()
        .any(|i| i["observed_in_run"] == false && i["reason"] == "pending"));
    assert!(items.iter().any(|i| i["reason"] == "invalid" && i["count"] == 4));
    assert!(items.iter().any(|i| i["reason"] == "unsupported_version"));
    assert!(items
        .iter()
        .any(|i| i["reason"] == "unavailable" && i["refused_count"] == 1));
    let mut checked = json!({"v":1,"method":"sampled_positions_and_norm","watched":4,"compared":4,
        "baselined":0,"changed":0,"samples":8,"every":1,"positions":32,"elements":2048});
    extra(&store, 1, 6, json!({"frozen_weights":checked})).await;
    checked["refused_count"] = json!(2);
    checked["refused"] = json!({"empty":"private-detail","wide":"private-detail"});
    extra(&store, 1, 7, json!({"frozen_weights":checked})).await;
    extra(
        &store,
        1,
        8,
        json!({"frozen_weights":{"v":1,"watched":4,"baselined":4,"compared":0}}),
    )
    .await;
    let page = request(address, "", 200).await;
    assert!(!page.to_string().contains("private-detail"));
    let items = page["items"].as_array().unwrap();
    assert!(items.iter().any(|i| i["observed_in_run"] == true));
    let successes = items
        .iter()
        .filter(|i| i["family"] == "training" && i["status"] == "available")
        .collect::<Vec<_>>();
    assert_eq!(successes.len(), 3);
    assert!(successes.iter().all(|i| i["watched"] == 4 && i["count"] == 1));
    assert!(successes.iter().any(|i| i["complete"] == true && i["compared"] == 4));
    assert!(successes
        .iter()
        .any(|i| i["complete"] == true && i["compared"] == 0 && i["baselined"] == 4));
    assert!(successes
        .iter()
        .any(|i| i["complete"] == false && i["reason"] == "partial" && i["refused_count"] == 2 && i["compared"] == 4));
}

#[tokio::test]
async fn scheduled_replicas_distinguish_parameter_representation_and_unknown_launch_scope() {
    let store = store();
    let base = json!({"v":1,"group":[0,1],"launch":"private-launch","device":"cpu","projection":null,
        "signature":"fold64-v1","params":{"w":{"shape":[1],"dtype":"float32","fp":[1,2],"sig":"1"}},
        "unread":{"b":"private-detail"}});
    let mut rows = vec![base.clone()];
    for (field, value) in [
        ("shape", json!([2])),
        ("dtype", json!("float64")),
        ("shape", json!([])),
        ("shape", json!([-1])),
        ("dtype", json!("hidden.local")),
        ("fp", json!([1])),
    ] {
        let mut row = base.clone();
        row["params"]["w"][field] = value;
        rows.push(row);
    }
    for group in [
        json!([0, 1]),
        json!([0, 2]),
        json!([0, 0]),
        json!([1]),
        json!([0, false]),
    ] {
        let mut row = base.clone();
        row["launch"] = Value::Null;
        row["group"] = group;
        rows.push(row);
    }
    let mut unstated = base.clone();
    unstated.as_object_mut().unwrap().remove("launch");
    rows.push(unstated);
    let mut alternate = base.clone();
    alternate["signature"] = json!("private-method");
    rows.push(alternate);
    for (step, row) in rows.into_iter().enumerate() {
        extra(&store, 1, step as i64, json!({"replica":row})).await;
    }
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let mut page = request(address, "q=replica&limit=2", 200).await;
    let mut items = Vec::new();
    loop {
        assert!(!page.to_string().contains("private-"));
        assert!(!page.to_string().contains("hidden.local"));
        if page["scan_in_progress"] == false {
            assert_eq!(page["scan_complete"], true);
            items.extend(page["items"].as_array().unwrap().iter().cloned());
        }
        let Some(token) = page["next_page_token"].as_str() else {
            break;
        };
        page = request(address, &format!("q=replica&limit=2&page_token={token}"), 200).await;
    }
    let ok = items.iter().filter(|i| i["status"] == "available").collect::<Vec<_>>();
    assert_eq!(ok.len(), 8);
    assert!(ok.iter().all(|i| i["count"] == 1 && i["shape"] == json!([2])));
    assert!(ok.iter().any(|i| i["parameter_shape"] == json!([])));
    assert!(ok.iter().any(|i| i["parameter_shape"] == json!([2])));
    assert!(ok.iter().any(|i| i["dtype"] == "float64"));
    assert!(ok.iter().any(|i| i["launch_state"] == "unstated"));
    for group in [json!([0, 1]), json!([0, 2])] {
        for (entity, status) in [("w", "available"), ("b", "unreadable")] {
            assert!(items.iter().any(|i| i["group"] == group
                && i["entity"] == entity
                && i["status"] == status
                && i["launch_state"] == "unknown"
                && i["count"] == 1));
        }
    }
    assert!(items.iter().any(|i| i["entity"] == "b"
        && i["reason"] == "refused"
        && i["group"] == json!([0, 1])
        && i["launch_state"] == "known"));
    assert_eq!(
        items
            .iter()
            .filter(|i| i["reason"] == "invalid")
            .map(|i| i["count"].as_u64().unwrap())
            .sum::<u64>(),
        6
    );
}

#[tokio::test]
async fn clipping_omissions_are_attributed_once_to_their_actual_cause() {
    let store = store();
    for (step, data) in [
        json!({"version":1,"calls":[],"omitted":32,"incomplete":"buffer"}),
        json!({"version":1,"calls":[],"omitted":1,"incomplete":"unobserved"}),
        json!({"version":1,"calls":[{"ordinal":2}],"omitted":3,"incomplete":"buffer"}),
        json!({"version":1,"calls":[],"incomplete":"buffer"}),
        json!({"version":1,"calls":[],"omitted":7}),
    ]
    .into_iter()
    .enumerate()
    {
        extra(&store, 1, step as i64, json!({"clipping":data})).await;
    }
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let page = request(address, "", 200).await;
    let items = page["items"].as_array().unwrap();
    let gaps = items
        .iter()
        .filter(|i| i["status"] == "unavailable")
        .collect::<Vec<_>>();
    assert_eq!(gaps.len(), 4);
    for (cause, n) in [("buffer", 35), ("unobserved", 1), ("omitted", 7)] {
        assert!(
            gaps.iter().any(|i| i["reason"] == cause && i["omitted"] == n),
            "{cause}"
        );
    }
    assert!(gaps.iter().any(|i| i["reason"] == "buffer" && i["omitted"].is_null()));
    assert!(items
        .iter()
        .any(|i| i["status"] == "available" && i["complete"] == false && i["first"]["ordinal"] == 2));
    assert_eq!(items.iter().filter_map(|i| i["omitted"].as_u64()).sum::<u64>(), 43);
}

#[tokio::test]
async fn only_valid_measurement_envelopes_can_suppress_the_scalar_map() {
    let store = store();
    let entry = json!({"name":"one","source":"plain","version":1,"kind":"scalar","value":0});
    let omitted = json!({"name":"one","source":"plain","reason":"denied"});
    let data = |entries: Value, omissions: Value, overflow: Value| json!({"measurements":{"version":1,"entries":entries,"omissions":omissions,"overflow":overflow}});
    let packets = [
        data(json!([entry]), json!([]), json!(1u64 << 63)),
        data(json!([]), json!([omitted]), json!(0)),
        data(json!([]), json!([]), json!(3)),
        data(json!([entry]), json!([]), json!(-1)),
        data(json!([entry]), json!([]), json!(1.0)),
        data(json!([entry]), json!([]), json!(true)),
        data(json!([entry]), json!([omitted]), json!(0)),
        data(json!([entry]), json!([]), json!(i64::MAX)),
        data(json!([]), json!([omitted]), json!(0)),
    ];
    let mut logged_rows = (0..9).map(|seq| logged(4, seq, "one")).collect::<Vec<_>>();
    logged_rows[8].scalars = Some(Vec::new());
    let rows = batch(1, &logged_rows, false);
    let rows = measurement_rows(
        rows,
        Some(vec![Some(2); 9]),
        packets.into_iter().map(|v| v.to_string()).collect::<Vec<_>>(),
    );
    store.storage.write_scalars(RUN, 0, 1, &[rows], 0, 8).await.unwrap();
    for n in [512, 513] {
        extra(
            &store,
            1,
            n as i64,
            data(json!([entry]), json!(vec![omitted.clone(); n - 1]), json!(0)),
        )
        .await;
    }
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let page = request(address, "", 200).await;
    let items = page["items"].as_array().unwrap();
    let sequenced = |reason: Value| {
        items
            .iter()
            .find(|i| i["family"] == "measurement" && i["attachment"] == "scalar" && i["reason"] == reason)
            .unwrap()
    };
    let backing = items.iter().find(|i| i["family"] == "scalar").unwrap();
    assert_eq!(backing["count"], 7);
    assert_eq!(backing["first"]["seq"], "0");
    assert_eq!(backing["last"]["seq"], "6");
    assert_eq!(sequenced(json!("invalid"))["count"], 7);
    assert_eq!(sequenced(json!("denied"))["first"]["seq"], "8");
    assert_eq!(sequenced(Value::Null)["first"]["seq"], "7");
    assert_eq!(sequenced(json!("omitted"))["omitted"], i64::MAX);
    assert!(items
        .iter()
        .any(|i| i["attachment"] == "training" && i["reason"] == "denied" && i["count"] == 511));
    assert!(items
        .iter()
        .any(|i| i["attachment"] == "training" && i["reason"] == "invalid" && i["first"]["step"] == "513"));
}

#[tokio::test]
async fn structured_labels_check_overlapping_starts_and_unicode_word_boundaries() {
    let store = store();
    let blocked = [
        "patHostName",
        "patHost_name",
        "patHostNameSlot",
        "apiKey",
        "workerToKen",
        "pİd",
        "pıd",
        "ſampleId",
        "opt\u{345}",
    ];
    let mut entries = Vec::new();
    for private in blocked {
        entries.push(
            json!({"name":"hidden","source":"plain","version":1,"kind":"scalar","value":1,"dimensions":{private:42}}),
        );
    }
    entries.extend([
        json!({"name":"hidden","source":"plain","kind":"scalar","version":1,"value":1,"metadata":{"patHostName":1}}),
        json!({"name":"hidden","source":"plain","kind":"sample","version":1,"value":{"at_ns":1,"patHost_name":1}}),
        json!({"name":"hidden","source":"plain","kind":"vector","version":1,"value":[1],"mask":[true],"shape":[1],"axes":["x"],"population":"all","dtype":"patHostName"}),
        json!({"name":"ok","source":"plain","kind":"scalar","version":1,"value":1,"units":"steps/s",
            "dimensions":{"πHostName":1,"patHostNick":1,"token_entropy":1,"sampleIdentity":1,"mask_token_ids":1,"promptness":1}})
    ]);
    let mut second = entries.last().unwrap().clone();
    second["dimensions"]["πHostName"] = json!(2);
    entries.push(second);
    extra(
        &store,
        1,
        5,
        json!({"measurements":{"version":1,"entries":entries,"overflow":0,"omissions":[
        {"name":"nested/patHostName","reason":"denied"},{"name":"hidden","source":"patHost_name","reason":"denied"}
    ]},"replica":{"v":1,"group":[0],"launch":null,"params":{"m":{"shape":[1],"dtype":"patHostName","fp":[0,1]}}}}),
    )
    .await;
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let page = request(address, "", 200).await;
    let items = page["items"].as_array().unwrap();
    assert!(request(address, "q=hidden", 200).await["items"]
        .as_array()
        .unwrap()
        .is_empty());
    assert!(items
        .iter()
        .any(|i| i["family"] == "measurement" && i["reason"] == "invalid" && i["count"] == 14));
    assert!(items
        .iter()
        .any(|i| i["family"] == "replica" && i["reason"] == "invalid"));
    let valid = items.iter().filter(|i| i["name"] == "ok").collect::<Vec<_>>();
    assert_eq!(valid.len(), 2);
    assert_ne!(valid[0]["id"], valid[1]["id"]);
    for item in valid {
        assert_eq!(item["status"], "available");
        assert_eq!(item["count"], 1);
        assert_eq!(item["label_omitted"], true);
        assert_eq!(
            item["dimensions"],
            json!({"patHostNick":1,"token_entropy":1,"sampleIdentity":1,"mask_token_ids":1})
        );
    }
    assert!(!page.to_string().contains("πHostName"));
    assert!(!page.to_string().contains("promptness"));
    for text in blocked {
        assert!(!page.to_string().contains(text));
    }
}

fn with_measurement(mut extra: Value, name: &str) -> String {
    extra["measurements"] = json!({"version":1,"entries":[{"kind":"scalar","source":"plain","version":1,"name":name,"value":0}],
        "overflow":0,"omissions":[]});
    extra.to_string()
}

#[tokio::test]
async fn training_measurements_follow_the_restored_record_even_when_a_stray_sequence_is_null() {
    let store = store();
    let cases = [
        (None, json!({}), true),
        (Some(0), json!({"record":"scalars"}), true),
        (Some(1), json!({"record":"other"}), true),
        (
            Some(1),
            json!({"schema_version":2,"record_version":2,"step":100,"rank":4}),
            true,
        ),
        (Some(1), json!({"seq":3}), false),
        (Some(0), json!({"seq":null}), false),
        (None, json!({"record":"other","seq":false}), false),
        (Some(1), json!({"record":"scalars","seq":3}), false),
        (Some(2), json!({"record":"scalars"}), false),
        (Some(3), json!({"record_version":1}), false),
        (Some(2), json!({"record":"scalars","seq":0}), false),
    ];
    let rows = cases
        .iter()
        .enumerate()
        .map(|(step, _)| Row {
            grad_norm: Some(1.),
            scalars: Some(vec![("ordinary".into(), 1.)]),
            step: step as i64,
            ..Row::default()
        })
        .collect::<Vec<_>>();
    let versions = cases.iter().map(|(v, _, _)| *v).collect();
    let extra = cases
        .iter()
        .enumerate()
        .map(|(n, (_, data, _))| with_measurement(data.clone(), &format!("item{n}")))
        .collect();
    let rows = measurement_rows(batch(1, &rows, false), Some(versions), extra);
    store.storage.write_part(RUN, 0, 1, &[rows], 0, 10).await.unwrap();
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let page = request(address, "", 200).await;
    assert_eq!(page["scan_complete"], true);
    let items = page["items"].as_array().unwrap();
    for (n, (_, _, expected)) in cases.iter().enumerate() {
        let step = n.to_string();
        assert_eq!(
            items.iter().any(|i| i["family"] == "measurement"
                && i["name"] == format!("item{n}")
                && i["status"] == "available"
                && i["first"]["step"] == step),
            *expected,
            "step {n}"
        );
    }
    for name in ["ordinary", "grad_norm"] {
        assert_eq!(
            items
                .iter()
                .filter(|i| i["name"] == name)
                .map(|i| i["count"].as_u64().unwrap())
                .sum::<u64>(),
            11
        );
        assert!(items
            .iter()
            .any(|i| i["name"] == name && i["version"] == 1 && i["count"] == 4));
    }
    assert!(items.iter().any(|i| i["reason"] == "invalid" && i["count"] == 7));
}

#[tokio::test]
async fn scalar_measurements_need_the_physical_record_version_and_preserve_unverified_maps() {
    let store = store();
    let versions = vec![None, Some(0), Some(1), Some(2), Some(3), Some(2)];
    let rows = (0..6).map(|seq| logged(9, seq, &format!("m{seq}"))).collect::<Vec<_>>();
    let extras = (0..6)
        .map(|seq| {
            let value = if seq == 5 {
                json!({"record_version":1,"schema_version":1,"record":"other","seq":null,"step":-1})
            } else if seq == 3 {
                json!({})
            } else {
                json!({"schema_version":2,"record_version":2,"record":"scalars","seq":5})
            };
            with_measurement(value, &format!("m{seq}"))
        })
        .collect();
    let rows = measurement_rows(batch(1, &rows, false), Some(versions), extras);
    store.storage.write_scalars(RUN, 0, 1, &[rows], 0, 5).await.unwrap();
    let rows = measurement_rows(
        batch(1, &[logged(9, 6, "m6")], false),
        None,
        vec![with_measurement(json!({}), "m6")],
    );
    store.storage.write_scalars(RUN, 0, 1, &[rows], 6, 6).await.unwrap();
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let page = request(address, "", 200).await;
    assert_eq!(page["scan_complete"], true);
    let items = page["items"].as_array().unwrap();
    for seq in 0..7 {
        let matches = items
            .iter()
            .filter(|i| i["name"] == format!("m{seq}"))
            .collect::<Vec<_>>();
        assert_eq!(matches.len(), 1);
        let item = matches[0];
        assert_eq!(
            item["family"],
            if matches!(seq, 3 | 5) { "measurement" } else { "scalar" },
            "seq {seq}"
        );
        assert_eq!(item["first"]["seq"], seq.to_string());
        assert_eq!(item["first"]["step"], "9");
    }
    assert!(items.iter().any(|i| i["reason"] == "invalid" && i["count"] == 5));
}

#[tokio::test]
async fn a_non_integer_physical_sequence_cannot_be_read_as_a_training_attachment() {
    let store = store();
    let rows = measurement_rows(
        batch(1, &[logged(3, 1, "m")], false),
        Some(vec![Some(1)]),
        vec![with_measurement(json!({}), "m")],
    );
    let index = rows.schema().index_of("seq").unwrap();
    let mut fields = rows.schema().fields().to_vec();
    let mut columns = rows.columns().to_vec();
    fields[index] = Arc::new(Field::new("seq", DataType::Utf8, false));
    columns[index] = Arc::new(StringArray::from(vec!["invalid"]));
    let rows = RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).unwrap();
    store.storage.write_part(RUN, 0, 1, &[rows], 3, 3).await.unwrap();
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let page = request(address, "", 200).await;
    assert_eq!(page["scan_complete"], false);
    assert_eq!(page["items"], json!([]));
    assert_eq!(page["missing_ranges"][0]["reason"], "unreadable");
}

#[tokio::test]
async fn logical_null_identity_columns_remain_legacy_training_at_the_integer_boundaries() {
    let store = store();
    for step in [0, 6, i64::MAX] {
        let rows = batch(
            1,
            &[Row {
                step,
                scalars: Some(vec![("ordinary".into(), 1.)]),
                ..Row::default()
            }],
            false,
        );
        let rows = measurement_rows(rows, Some(vec![None]), vec![with_measurement(json!({}), "metric")]);
        let mut fields = rows.schema().fields().to_vec();
        let mut columns = rows.columns().to_vec();
        for name in ["seq", "record_version", "grad_norm"] {
            let index = rows.schema().index_of(name).unwrap();
            fields[index] = Arc::new(Field::new(name, DataType::Null, true));
            columns[index] = Arc::new(arrow::array::NullArray::new(1));
        }
        let rows = RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).unwrap();
        store.storage.write_part(RUN, 0, 1, &[rows], step, step).await.unwrap();
    }
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let page = request(address, "", 200).await;
    assert_eq!(page["scan_complete"], true);
    let items = page["items"].as_array().unwrap();
    assert_eq!(items.len(), 2);
    for name in ["ordinary", "metric"] {
        let item = items.iter().find(|i| i["name"] == name).unwrap();
        assert_eq!(item["attachment"], "training");
        assert_eq!(item["count"], 3);
        assert_eq!(item["first"]["step"], "0");
        assert_eq!(item["last"]["step"], i64::MAX.to_string());
    }
}

#[tokio::test]
async fn hidden_scalar_names_keep_their_original_samples_after_a_rejected_mirror() {
    let store = store();
    let names = [
        "rawSampleId_45299",
        "patHost_name_worker7",
        "layer.5.rawSampleId_45299.loss",
        "model.5.PID.loss",
        "prefix/workerPID/score",
        "accessKey",
        "workerToKen",
        "model.3.down_proj",
        "loss.train",
        "mask_token_ids",
        "tokens_per_second",
    ];
    for start in [0, names.len()] {
        let rows = names
            .iter()
            .enumerate()
            .map(|(i, name)| logged(9, (start + i) as i64, name))
            .collect::<Vec<_>>();
        let extras = names
            .iter()
            .map(|name| {
                if start == 0 {
                    "{}".into()
                } else {
                    with_measurement(json!({}), name)
                }
            })
            .collect();
        let rows = measurement_rows(batch(1, &rows, false), Some(vec![Some(2); names.len()]), extras);
        store
            .storage
            .write_scalars(RUN, 0, 1, &[rows], start as i64, (start + names.len() - 1) as i64)
            .await
            .unwrap();
    }
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let page = request(address, "", 200).await;
    let items = page["items"].as_array().unwrap();
    let mut ids = std::collections::BTreeSet::new();
    for (n, name) in names.iter().enumerate() {
        let seq = n.to_string();
        let scalar = items
            .iter()
            .find(|i| i["family"] == "scalar" && i["first"]["seq"] == seq)
            .unwrap();
        assert!(ids.insert(scalar["id"].as_str().unwrap()));
        assert_eq!(scalar["status"], "available");
        assert_eq!(scalar["first"]["step"], "9");
        assert_eq!(scalar["label_omitted"], n < 7);
        if n < 7 {
            assert_eq!(scalar["name"], Value::Null);
            assert!(!page.to_string().contains(name));
        } else {
            assert_eq!(scalar["name"], *name);
        }
        if n < 9 {
            assert_eq!(scalar["count"], 2);
            assert_eq!(scalar["last"]["seq"], (n + names.len()).to_string());
        } else {
            assert!(items
                .iter()
                .any(|i| i["family"] == "measurement" && i["name"] == *name && i["count"] == 1));
        }
    }
    assert!(items.iter().any(|i| i["reason"] == "invalid" && i["count"] == 9));
    for term in ["45299", "worker7", "workerPID", "accessKey", "prefix"] {
        assert_eq!(request(address, &format!("q={term}"), 200).await["items"], json!([]));
    }
    let visible = request(address, "q=down_proj", 200).await;
    assert_eq!(visible["items"][0]["name"], "model.3.down_proj");
}

#[tokio::test]
async fn hidden_semantic_labels_keep_valid_typed_shapes_and_safe_siblings() {
    let store = store();
    for (step, private) in [(1, "promptness"), (2, "passwordless")] {
        extra(
            &store,
            1,
            step,
            json!({
                "measurements":{"version":1,"entries":[
                    {"name":"score","source":"plain","version":1,"kind":"matrix","shape":[1,1],
                     "axes":[private,"column"],"dtype":private,"population":private,"units":"%",
                     "value":[0],"mask":[true],"dimensions":{private:99,"mask_token_ids":4}},
                    {"name":"loss","source":"plain","version":1,"kind":"scalar","value":1,
                     "units":"steps/s","reduction":"sum","cadence":"step"}
                ],"overflow":0,"omissions":[{"name":private,"source":private,"reason":"denied"}]},
                "replica":{"v":1,"group":[0],"launch":null,"params":{"w":{"shape":[1],"dtype":private,"fp":[0,1]}}}
            }),
        )
        .await;
    }
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let page = request(address, "", 200).await;
    for term in ["promptness", "passwordless"] {
        assert!(!page.to_string().contains(term));
        assert_eq!(request(address, &format!("q={term}"), 200).await["items"], json!([]));
    }
    let items = page["items"].as_array().unwrap();
    let public = items.iter().find(|i| i["name"] == "loss").unwrap();
    assert_eq!(public["label_omitted"], false);
    assert_eq!(public["count"], 2);
    assert_eq!(public["units"], "steps/s");
    let mut ids = std::collections::BTreeSet::new();
    for item in items.iter().filter(|i| i["name"] != "loss") {
        assert!(ids.insert(item["id"].as_str().unwrap()));
        assert_eq!(item["count"], 1);
        assert_eq!(item["label_omitted"], true);
        if item["kind"] == "omission" {
            assert_eq!(item["reason"], "denied");
            assert!(item["name"].is_null() && item["source"].is_null());
            continue;
        }
        assert_eq!(item["status"], "available");
        assert!(item["dtype"].is_null());
        if item["name"] == "score" {
            assert_eq!(item["shape"], json!([1, 1]));
            assert_eq!(item["axes"], json!([null, "column"]));
            assert_eq!(item["units"], "%");
            assert_eq!(item["dimensions"], json!({"mask_token_ids":4}));
            assert!(item["population"].is_null());
        } else {
            assert_eq!(item["family"], "replica");
        }
    }
    assert_eq!(ids.len(), 6);
}

#[tokio::test]
async fn clipping_and_layer_labels_are_hidden_after_resolving_original_identities() {
    let store = store();
    for (step, private) in [(1, "scope.workerPID"), (2, "scope.patHost_name")] {
        extra(
            &store,
            1,
            step,
            json!({"weight_norms":{private:1,"model.3.down_proj":2},
            "clipping":{"version":1,"omitted":0,"calls":[{"ordinal":1,"scope":private,"dtype":"float32",
                "source":"rawSampleId_34879","source_version":"workerAPIKey","algorithm":"layer/workerPID"}]}}),
        )
        .await;
    }
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let page = request(address, "", 200).await;
    for term in ["workerPID", "patHost_name", "workerAPIKey", "rawSampleId_34879"] {
        assert!(!page.to_string().contains(term));
        assert_eq!(request(address, &format!("q={term}"), 200).await["items"], json!([]));
    }
    let items = page["items"].as_array().unwrap();
    let calls = items.iter().filter(|i| i["family"] == "clipping").collect::<Vec<_>>();
    assert_eq!(calls.len(), 2);
    assert_ne!(calls[0]["id"], calls[1]["id"]);
    for item in calls {
        assert_eq!(item["label_omitted"], true);
        assert_eq!(item["dtype"], "float32");
        assert_eq!(item["count"], 1);
        for field in ["source", "scope", "algorithm", "source_version"] {
            assert!(item[field].is_null());
        }
    }
    assert_eq!(
        items
            .iter()
            .filter(|i| i["name"] == "weight_norms" && i["entity"].is_null() && i["label_omitted"] == true)
            .count(),
        2
    );
    assert_eq!(request(address, "q=down_proj", 200).await["items"][0]["count"], 2);
}

#[tokio::test]
async fn ordinary_labels_distinguish_combining_marks_from_letters_and_numbers() {
    let store = store();
    store
        .scalars(
            1,
            &[
                logged(2, 0, "opt\u{345}"),
                logged(2, 1, "optι"),
                logged(2, 2, "loss.π/١٢"),
                logged(2, 3, "xⅢ"),
            ],
        )
        .await;
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let page = request(address, "q=opt", 200).await;
    assert_eq!(identities(&page), [("1", "optι", "")]);
    let page = request(address, "", 200).await;
    let items = page["items"].as_array().unwrap();
    assert!(items.iter().any(|i| i["first"]["seq"] == "0"
        && i["label_omitted"] == true
        && i["name"].is_null()
        && i["status"] == "available"));
    for name in ["loss.π/١٢", "xⅢ"] {
        assert!(items.iter().any(|i| i["name"] == name && i["label_omitted"] == false));
    }
}

#[path = "measurement_read.rs"]
mod measurement_read;
