//! A validated capture stays in memory and uses the stored reader's measurement semantics.
use super::*;

fn capture() -> Pipe {
    let child = Command::new(env!("CARGO_BIN_EXE_tensorquill-server"))
        .args(["mcp-reader", "--capture"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let mut pipe = Pipe(child);
    assert_eq!(pipe.read(), json!({"reader":1}));
    pipe
}

fn upload(pipe: &mut Pipe, rows: &[Value]) {
    assert_eq!(pipe.call("capture_begin", json!({"run_id":RUN})), json!({}));
    for batch in rows.chunks(100) {
        assert_eq!(pipe.call("capture_rows", json!({"rows":batch})), json!({}));
    }
    assert_eq!(pipe.call("capture_end", json!({"count":rows.len()})), json!({}));
}

fn training(attempt: i64, step: i64, value: f64) -> Value {
    json!({"run_id":RUN,"rank":0,"attempt":attempt,"step":step,"scalars":{"loss":value}})
}

fn logged_loss(attempt: i64, step: i64, value: f64, seq: i64) -> Value {
    let mut row = training(attempt, step, value);
    row["schema_version"] = json!(2);
    row["seq"] = json!(seq);
    row["record"] = json!("scalars");
    row
}

fn select(page: &Value, name: &str, mode: &str) -> Value {
    let mut query = point(page, name, 12485);
    query["fragments"] = json!(true);
    query["mode"] = json!(mode);
    if mode == "rows" {
        query.as_object_mut().unwrap().remove("step");
    }
    query
}

#[test]
fn capture_restores_source_order_and_first_seen_attempts() {
    let mut pipe = capture();
    let rows = [
        training(99, 12479, 1.),
        training(99, 12480, 1.),
        training(7, 12480, 2.),
        training(7, 12485, 2.),
        logged_loss(7, 12485, 4., 2),
        training(7, 12485, 2.5),
        logged_loss(7, 12485, 3., 1),
        logged_loss(7, 12485, 5., 2),
    ];
    upload(&mut pipe, &rows);
    let recovery = pipe.call(LIST, json!({"fragments":true,"recovery":true}));
    assert_eq!(recovery["spans"][0]["attempt"], "99");
    assert_eq!(recovery["spans"][0]["cutoff"], "12480");
    assert_eq!(recovery["spans"][1]["attempt"], "7");
    let old = pipe.call(LIST, json!({"fragments":true,"rank":0,"attempt":99}));
    let mut lookup = select(&old, "loss", "point");
    lookup["step"] = json!(12480);
    assert_eq!(pipe.call(GET, lookup.clone())["status"], "no_sample");
    lookup["attempt"] = json!(99);
    assert_eq!(pipe.call(GET, lookup)["items"][0]["value"], 1.);
    let page = pipe.call(LIST, json!({"fragments":true,"rank":0,"attempt":7}));
    assert_eq!(page["membership"], "capture");
    let mut query = select(&page, "loss", "point");
    let mut range = select(&page, "loss", "rows");
    for (attachment, expected) in [("training", vec![2., 2.5]), ("scalar", vec![4., 3., 5.])] {
        let item = page["items"]
            .as_array()
            .unwrap()
            .iter()
            .find(|v| v["attachment"] == attachment)
            .unwrap();
        query["id"] = item["id"].clone();
        range["id"] = item["id"].clone();
        range["from_step"] = json!(12485);
        range["to_step"] = json!(12486);
        range["limit"] = json!(1);
        let mut next = range.clone();
        let mut seen = Vec::new();
        loop {
            let r = pipe.call(GET, next.clone());
            assert!(seen.len() < 4);
            seen.push(r["items"][0]["value"].as_f64().unwrap());
            if r["next_page_token"].is_null() {
                break;
            }
            next["page_token"] = r["next_page_token"].clone();
        }
        assert_eq!(seen, expected);
        assert_eq!(pipe.call(GET, query.clone())["status"], "ambiguous");
    }
    query["resolution"] = json!("latest_scalar");
    let latest = pipe.call(GET, query);
    assert_eq!(latest["items"][0]["seq"], "2");
    assert_eq!(latest["items"][0]["value"], 5.);
    pipe.close(true);
}

fn reject(pipe: &mut Pipe, op: &str, selectors: Value, expected: &str) {
    let answer = pipe.send(json!({"request_id":2,"op":op,"selectors":selectors}));
    assert_eq!(answer["error"], expected, "{op}");
}

#[test]
fn a_partial_or_invalid_transfer_never_becomes_queryable() {
    for flag in ["--rank", "--run"] {
        let output = Command::new(env!("CARGO_BIN_EXE_tensorquill-server"))
            .args(["mcp-reader", "--capture", flag, "0"])
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(2));
        assert!(output.stdout.is_empty());
    }
    let mut pipe = capture();
    let row = training(3, 9, 2.);
    let list = json!({"fragments":true});
    reject(
        &mut pipe,
        "capture_begin",
        json!({"run_id":"../other"}),
        "invalid_selection",
    );
    reject(
        &mut pipe,
        "capture_begin",
        json!({"run_id":RUN,"path":"other"}),
        "invalid_selection",
    );
    reject(&mut pipe, "capture_begin", json!([RUN]), "invalid_selection");
    for bad in [
        json!({"attempt":null}),
        json!({"attempt":-1}),
        json!({"step":-1}),
        json!({"schema_version":2}),
        json!({"run_id":"other"}),
        json!({"seq":1}),
        json!({"record":"scalars"}),
        json!({"rank":100000}),
        json!({"step":1.0}),
    ] {
        pipe.call("capture_begin", json!({"run_id":RUN}));
        let mut wrong = row.clone();
        wrong.as_object_mut().unwrap().extend(bad.as_object().unwrap().clone());
        reject(
            &mut pipe,
            "capture_rows",
            json!({"rows":[row,wrong]}),
            "invalid_selection",
        );
        reject(&mut pipe, "capture_end", json!({"count":1}), "invalid_selection");
        reject(&mut pipe, LIST, list.clone(), "stale_selection");
    }
    pipe.call("capture_begin", json!({"run_id":RUN}));
    pipe.call("capture_rows", json!({"rows":[row]}));
    reject(&mut pipe, "capture_end", json!({"count":2}), "invalid_selection");
    reject(&mut pipe, LIST, list.clone(), "stale_selection");
    pipe.call("capture_begin", json!({"run_id":RUN}));
    pipe.call("capture_rows", json!({"rows":[row]}));
    reject(&mut pipe, LIST, list.clone(), "stale_selection");
    reject(&mut pipe, "capture_end", json!({"count":1}), "invalid_selection");
    let mut oversized = row.clone();
    oversized["layers"] = json!({"x":"a".repeat(1024*1024)});
    pipe.call("capture_begin", json!({"run_id":RUN}));
    reject(
        &mut pipe,
        "capture_rows",
        json!({"rows":[oversized]}),
        "reply_too_large",
    );
    pipe.call("capture_begin", json!({"run_id":RUN}));
    reject(
        &mut pipe,
        "capture_rows",
        json!({"rows":vec![&row;1025]}),
        "invalid_selection",
    );
    upload(&mut pipe, &[row]);
    let page = pipe.call(LIST, list.clone());
    assert_eq!(page["items"][0]["count"], 1);
    reject(
        &mut pipe,
        LIST,
        json!({"fragments":true,"path":"another"}),
        "invalid_selection",
    );
    assert_eq!(pipe.call(LIST, list), page);
    pipe.close(true);
}

#[test]
fn refresh_invalidates_the_last_generation_and_all_page_tokens() {
    let mut pipe = capture();
    let rows = (0..257).map(|i| logged_loss(3, 12485, i as f64, 0)).collect::<Vec<_>>();
    upload(&mut pipe, &rows);
    let list = json!({"fragments":true});
    let page = pipe.call(LIST, list.clone());
    let mut q = select(&page, "loss", "rows");
    let first = pipe.call(GET, q.clone());
    assert_eq!(first["items"].as_array().unwrap().len(), 256);
    for (i, item) in first["items"].as_array().unwrap().iter().enumerate() {
        assert_eq!(item["value"], i as f64);
        assert_eq!(item["seq"], "0");
    }
    q["page_token"] = first["next_page_token"].clone();
    let last = pipe.call(GET, q.clone());
    assert_eq!(last["items"].as_array().unwrap().len(), 1);
    assert_eq!(last["items"][0]["value"], 256.);
    assert_eq!(last["next_page_token"], Value::Null);
    let mut latest = select(&page, "loss", "point");
    latest["resolution"] = json!("latest_scalar");
    assert_eq!(pipe.call(GET, latest.clone())["items"][0]["value"], 256.);

    upload(&mut pipe, &[logged_loss(3, 12485, 8., 0)]);
    let refreshed = pipe.call(LIST, list);
    assert_ne!(page["generation"], refreshed["generation"]);
    reject(&mut pipe, GET, q.clone(), "stale_selection");
    q["generation"] = refreshed["generation"].clone();
    reject(&mut pipe, GET, q, "stale_selection");
    reject(&mut pipe, GET, latest, "stale_selection");
    assert_eq!(
        pipe.call(GET, select(&refreshed, "loss", "point"))["items"][0]["value"],
        8.
    );
    pipe.close(true);
}

#[tokio::test]
async fn five_measurement_families_match_the_retained_dashboard_observations() {
    let store = store();
    let fields = json!({"measurements":{"version":1,"entries":[
        {"source":"host","name":"host_cpu","version":1,"kind":"sample","value":{"observed_ns":2,"busy_fraction":0.0}},
        {"source":"host","name":"process","version":1,"kind":"sample","value":{"observed_ns":7,"rss_bytes":56,"cpu_reason":"reset"}},
        {"source":"phases","name":"phase","version":1,"kind":"span","value":{"phase":"wait","rank":0,"process":1,"start_ns":2,"end_ns":7}},
        {"source":"training","name":"microbatch","version":1,"kind":"calls","value":[{"consumed":true,"observed_step":12485,"mb":1,"group":4,"slots":9007199254740993i64,"weight":2.0}]},
        {"source":"training","name":"update","version":1,"kind":"calls","value":[{"observed_step":12485,"optimizer":1,"applied":true}]}
    ],"omissions":[],"overflow":0},"scalars":{"loss":2.0}});
    extra(&store, 7, 12485, fields.clone()).await;
    let mut expected = fields["measurements"]["entries"].clone();
    expected[3]["value"][0]["slots"] = json!("9007199254740993");
    let mut original = fields;
    original.as_object_mut().unwrap().extend(
        json!({"step":12485,"rank":0,"attempt":7,"run_id":RUN})
            .as_object()
            .unwrap()
            .clone(),
    );
    let mut pipe = capture();
    upload(&mut pipe, &[original, training(7, 12485, 2.5)]);
    let captured = pipe.call(LIST, json!({"fragments":true}));
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let saved = request(address, "", 200).await;
    for (i, name) in ["host_cpu", "process", "phase", "microbatch", "update"]
        .into_iter()
        .enumerate()
    {
        let mut raw = pipe.call(GET, select(&captured, name, "rows"));
        let http = read(address, &format!("{}&mode=rows", selector(&saved, name)), 200).await;
        assert_eq!(raw["items"].as_array().unwrap().len(), 1);
        assert_eq!(raw["items"][0]["ordinal"], i.to_string());
        assert_eq!(raw["items"][0]["status"], "available");
        assert_eq!(raw["items"][0]["step"], "12485");
        assert_eq!(raw["items"][0]["value"], expected[i]["value"]);
        assert_eq!(raw["generation"], captured["generation"]);
        raw["generation"] = saved["generation"].clone();
        assert_eq!(raw, http, "{name}");
    }
    let raw = pipe.call(GET, select(&captured, "loss", "rows"));
    let retained = read(address, &format!("{}&mode=rows", selector(&saved, "loss")), 200).await;
    assert_eq!(raw["items"].as_array().unwrap().len(), 2);
    assert_eq!(raw["items"][0]["value"], 2.);
    assert_eq!(raw["items"][1]["value"], 2.5);
    assert_eq!(retained["items"], json!([raw["items"][0]]));
    pipe.close(true);
}

#[test]
fn capture_keeps_integer_digits_rank_scope_and_withheld_labels() {
    let mut pipe = capture();
    pipe.call("capture_begin", json!({"run_id":""}));
    let input=br#"{"request_id":2,"op":"capture_rows","selectors":{"rows":[{"run_id":"","rank":0,"step":12485,"attempt":0,"scalars":{"wide":1234567890123456789012345,"secret":2,"bad":"oops","nonfinite":"-inf"}},{"run_id":"","rank":1,"step":12485,"attempt":0,"scalars":{"wide":0}}]}}"#;
    let writer = pipe.0.stdin.as_mut().unwrap();
    writer.write_all(&(input.len() as u32).to_be_bytes()).unwrap();
    writer.write_all(input).unwrap();
    assert_eq!(pipe.read(), json!({"request_id":2,"result":{}}));
    pipe.call("capture_end", json!({"count":2}));
    let page = pipe.call(LIST, json!({"fragments":true,"rank":0}));
    let items = page["items"].as_array().unwrap();
    assert_eq!(items.len(), 4);
    assert!(items.iter().any(|v| v["name"].is_null() && v["label_omitted"] == true));
    assert!(!page.to_string().contains("secret"));
    let mut selected = select(&page, "wide", "point");
    assert_eq!(
        pipe.call(GET, selected.clone())["items"][0]["value"],
        "1234567890123456789012345"
    );
    assert_eq!(pipe.call(GET, select(&page, "bad", "point"))["status"], "unreadable");
    assert_eq!(
        pipe.call(GET, select(&page, "nonfinite", "point"))["items"][0]["value"],
        "-inf"
    );
    selected["rank"] = json!(1);
    reject(&mut pipe, GET, selected, "invalid_selection");
    let other = pipe.call(LIST, json!({"fragments":true,"rank":1}));
    let mut right = select(&other, "wide", "point");
    right["rank"] = json!(1);
    assert_eq!(pipe.call(GET, right)["items"][0]["value"], 0);
    pipe.close(true);
}

#[test]
fn capture_forwards_overview_buckets_and_expert_bands_only_for_eligible_inputs() {
    let mut pipe = capture();
    let mut row = training(7, 0, 2.);
    row["moe"] = json!({"gate":(0..129).collect::<Vec<_>>()});
    upload(&mut pipe, &[row, training(7, 1, 4.)]);
    let page = pipe.call(LIST, json!({"fragments":true}));
    let mut query = select(&page, "loss", "rows");
    query["mode"] = json!("overview");
    query["buckets"] = json!(1);
    let overview = pipe.call(GET, query.clone());
    assert_eq!(overview["effective_buckets"], 1);
    assert_eq!(overview["items"][0]["min"]["value"], 2.);
    assert_eq!(overview["items"][0]["max"]["value"], 4.);
    for invalid in [json!("1"), json!(0), json!(1025)] {
        query["buckets"] = invalid;
        reject(&mut pipe, GET, query.clone(), "invalid_selection");
    }
    let mut tile = select(&page, "counts", "rows");
    tile["mode"] = json!("tile");
    let first = pipe.call(GET, tile.clone());
    assert_eq!(first["expert_to"], 128);
    tile["page_token"] = first["next_page_token"].clone();
    let second = pipe.call(GET, tile.clone());
    assert_eq!(second["expert_from"], 128);
    assert_eq!(second["items"][0]["value"], json!([128]));
    tile.as_object_mut().unwrap().remove("page_token");
    for (key, value) in [
        ("index", json!(0)),
        ("field", json!("x")),
        ("fragment_token", json!("x")),
        ("buckets", json!(1)),
    ] {
        let mut invalid = tile.clone();
        invalid[key] = value;
        reject(&mut pipe, GET, invalid, "invalid_selection");
    }
    pipe.close(true);
}

#[path = "mcp_calculations.rs"]
mod calculations;

#[path = "mcp_model_calculations.rs"]
mod model;
