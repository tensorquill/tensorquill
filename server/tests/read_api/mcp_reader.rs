//! The packaged offline reader and the HTTP reader over the same saved run.
use super::*;
use std::io::{Read, Write};
use std::process::{Child, Command, Stdio};

struct Pipe(Child);

fn start(run: &FsPath, args: &[&str]) -> Child {
    Command::new(env!("CARGO_BIN_EXE_tensorquill-server"))
        .arg("mcp-reader")
        .arg("--run")
        .arg(run)
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .unwrap()
}

impl Pipe {
    fn open(store: &Store, args: &[&str]) -> Self {
        let mut pipe = Self(start(&store._dir.path().join("runs").join(RUN), args));
        assert_eq!(pipe.read(), json!({"reader":1}));
        pipe
    }

    fn read(&mut self) -> Value {
        let out = self.0.stdout.as_mut().unwrap();
        let mut header = [0; 4];
        out.read_exact(&mut header).unwrap();
        let len = u32::from_be_bytes(header) as usize;
        assert!((1..=2_098_176).contains(&len));
        let mut bytes = vec![0; len];
        out.read_exact(&mut bytes).unwrap();
        serde_json::from_slice(&bytes).unwrap()
    }

    fn send(&mut self, request: Value) -> Value {
        let bytes = serde_json::to_vec(&request).unwrap();
        let input = self.0.stdin.as_mut().unwrap();
        input.write_all(&(bytes.len() as u32).to_be_bytes()).unwrap();
        input.write_all(&bytes).unwrap();
        let answer = self.read();
        assert_eq!(answer["request_id"], request["request_id"]);
        assert_eq!(answer.as_object().unwrap().len(), 2);
        answer
    }

    fn call(&mut self, op: &str, selectors: Value) -> Value {
        let answer = self.send(json!({"request_id":19,"op":op,"selectors":selectors}));
        assert!(answer["result"].is_object(), "{answer}");
        answer["result"].clone()
    }

    fn close(mut self, success: bool) {
        drop(self.0.stdin.take());
        assert_eq!(self.0.wait().unwrap().success(), success);
        let mut rest = Vec::new();
        self.0.stdout.as_mut().unwrap().read_to_end(&mut rest).unwrap();
        assert!(rest.is_empty());
    }
}

impl Drop for Pipe {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

const LIST: &str = "list_measurements";
const GET: &str = "get_measurement";

#[tokio::test]
async fn accepts_only_typed_reads_on_the_configured_source() {
    let store = store();
    store.part(7, &[norm(0, 0.)], false).await;
    let mut pipe = Pipe::open(&store, &[]);
    for request in [
        json!({"request_id":0,"op":"put","selectors":{}}),
        json!({"request_id":0,"op":{"list_measurements":null},"selectors":{}}),
        json!({"request_id":1,"op":LIST,"url":"http://example.invalid","selectors":{}}),
        json!({"request_id":2,"op":LIST,"selectors":{"run":"elsewhere"}}),
        json!({"request_id":3,"op":LIST,"selectors":{"rank":"0"}}),
        json!({"request_id":4,"op":LIST,"selectors":{"q":null}}),
        json!({"request_id":5,"op":LIST,"selectors":{"limit":101}}),
        json!({"request_id":6,"op":LIST,"selectors":{"attempt":7}}),
        json!({"request_id":7,"op":LIST,"selectors":{"training":true,"recovery":true}}),
        json!({"request_id":8,"op":LIST,"selectors":{"q":"a".repeat(161)}}),
    ] {
        assert_eq!(pipe.send(request.clone())["error"], "invalid_selection", "{request}");
    }
    let page = pipe.call(LIST, json!({"rank":0,"attempt":7,"q":"grad_norm"}));
    assert_eq!(page["items"][0]["name"], "grad_norm");
    assert_eq!(pipe.call(LIST, json!({"q":"x&rank=0"}))["items"], json!([]));
    for change in [
        json!({"mode":"rows"}),
        json!({"step":0.0}),
        json!({"field":"x","index":1}),
        json!({"mode":"point","url":"private"}),
    ] {
        let mut select = point(&page, "grad_norm", 0);
        select
            .as_object_mut()
            .unwrap()
            .extend(change.as_object().unwrap().clone());
        assert_eq!(
            pipe.send(json!({"request_id":9,"op":GET,"selectors":select}))["error"],
            "invalid_selection"
        );
    }
    pipe.close(true);
}

fn point(page: &Value, name: &str, step: i64) -> Value {
    let item = page["items"]
        .as_array()
        .unwrap()
        .iter()
        .find(|i| i["name"] == name)
        .unwrap();
    json!({"id":item["id"],"generation":page["generation"],"rank":0,"mode":"point","step":step})
}

#[tokio::test]
async fn saved_measurements_match_dashboard_values_and_metadata() {
    let store = store();
    raw_extra(&store,3,5,r#"{"scalars":{"wide":1234567890123456789012345},"training_loss":{"name":"loss","value":"nan","contributions":3},"measurements":{"version":1,"entries":[{"name":"score","kind":"scalar","source":"plain","version":1,"value":8},{"name":"score","kind":"scalar","source":"plain","version":1,"value":0}],"omissions":[],"overflow":0}}"#.into()).await;
    store
        .scalars(3, &[logged(5, 0, "repeats"), logged(5, 1, "repeats")])
        .await;
    let mut pipe = Pipe::open(&store, &[]);
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let page = pipe.call(LIST, json!({}));
    let dashboard = request(address, "", 200).await;
    assert!(page["generation"].is_string());
    for (args, query) in [
        (json!({}), ""),
        (json!({"training":true}), "training=true"),
        (json!({"recovery":true}), "recovery=true"),
    ] {
        let mut actual = pipe.call(LIST, args);
        assert_eq!(actual["generation"], page["generation"]);
        actual["generation"] = dashboard["generation"].clone();
        assert_eq!(actual, request(address, query, 200).await);
    }
    for (name, step, extra, query, status, expected) in [
        (
            "wide",
            5,
            json!({}),
            "",
            "available",
            json!("1234567890123456789012345"),
        ),
        ("loss", 5, json!({}), "", "available", json!("nan")),
        ("score", 5, json!({"ordinal":1}), "&ordinal=1", "available", json!(0)),
        ("repeats", 5, json!({}), "", "ambiguous", Value::Null),
        ("repeats", 5, json!({"seq":0}), "&seq=0", "available", json!(0.0)),
        (
            "repeats",
            5,
            json!({"resolution":"latest_scalar"}),
            "&resolution=latest_scalar",
            "available",
            json!(0.0),
        ),
        ("repeats", 6, json!({}), "", "no_sample", Value::Null),
    ] {
        let mut selection = point(&page, name, step);
        selection
            .as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        let mut actual = pipe.call(GET, selection);
        assert_eq!(actual["generation"], page["generation"]);
        actual["generation"] = dashboard["generation"].clone();
        let http = format!("{}&mode=point&step={step}{query}", selector(&dashboard, name));
        assert_eq!(actual, read(address, &http, 200).await);
        assert_eq!(actual["status"], status);
        if status == "available" {
            assert_eq!(actual["items"][0]["value"], expected);
        } else {
            assert_eq!(actual["items"], json!([]));
        }
    }
    pipe.close(true);
}

#[tokio::test]
async fn single_use_scans_and_discovery_tokens_stay_with_their_snapshot() {
    let store = store();
    for seq in 1..=10 {
        store.scalars(5, &[logged(8, seq, "log")]).await;
    }
    store.part(5, &[norm(9, 0.)], false).await;
    let mut pipe = Pipe::open(&store, &[]);
    let first = pipe.call(LIST, json!({"limit":1}));
    assert_eq!(first["scan_in_progress"], true);
    assert_eq!(first["items"], json!([]));
    let token = first["next_page_token"].as_str().unwrap();
    let retry = json!({"request_id":3,"op":LIST,"selectors":{"limit":1,"page_token":token}});
    assert_eq!(
        pipe.send(json!({"request_id":1,"op":LIST,"selectors":{"limit":2,"page_token":token}}))["error"],
        "stale_selection"
    );
    let second = pipe.send(retry.clone())["result"].clone();
    assert_eq!(second["scan_complete"], true);
    assert_eq!(second["items"].as_array().unwrap().len(), 1);
    let last = pipe.call(LIST, json!({"limit":1,"page_token":second["next_page_token"]}));
    assert_eq!(last["next_page_token"], Value::Null);
    assert_eq!(last["items"].as_array().unwrap().len(), 1);
    let page = pipe.call(LIST, json!({}));
    assert_eq!(page["generation"], first["generation"]);
    assert_eq!(page["items"], json!([second["items"][0], last["items"][0]]));
    let mut select = point(&page, "log", 8);
    select["resolution"] = json!("latest_scalar");
    let initial = pipe.call(GET, select.clone());
    assert_eq!(initial["status"], "scanning");
    assert_eq!(initial["items"], json!([]));
    let mut more = select.clone();
    more["page_token"] = initial["next_page_token"].clone();
    let winner = pipe.call(GET, more.clone());
    assert_eq!(winner["items"][0]["seq"], "10");
    assert_eq!(
        pipe.send(json!({"request_id":4,"op":GET,"selectors":more}))["error"],
        "stale_selection"
    );
    store.part(5, &[norm(10, 1.)], false).await;
    let stale = json!({"request_id":5,"op":GET,"selectors":select});
    assert_eq!(pipe.send(stale.clone())["error"], "stale_selection");
    pipe.close(true);
    let mut restarted = Pipe::open(&store, &[]);
    assert_eq!(restarted.send(retry)["error"], "stale_selection");
    assert_eq!(restarted.send(stale)["error"], "stale_selection");
    let fresh = restarted.call(LIST, json!({}));
    assert_ne!(fresh["generation"], page["generation"]);
    restarted.close(true);
}

#[tokio::test]
async fn resolved_history_never_substitutes_for_missing_or_unreadable_evidence() {
    let store = store();
    store.order(&[99, 7]).await;
    store.part(99, &[norm(10, 10.)], false).await;
    store.part(7, &[norm(10, 100.)], false).await;
    let mut pipe = Pipe::open(&store, &[]);
    let old = pipe.call(LIST, json!({"rank":0,"attempt":99}));
    let mut select = point(&old, "grad_norm", 10);
    assert_eq!(pipe.call(GET, select.clone())["status"], "no_sample");
    select["attempt"] = json!(99);
    let historic = pipe.call(GET, select);
    assert_eq!(historic["history"], "historical");
    assert_eq!(historic["items"][0]["displaced"], true);
    assert_eq!(historic["items"][0]["value"], 10.);
    let current = pipe.call(LIST, json!({}));
    assert_eq!(
        pipe.call(GET, point(&current, "grad_norm", 10))["items"][0]["value"],
        100.
    );
    store.scalars(7, &[logged(10, 4, "score")]).await;
    let dir = store._dir.path().join(format!("runs/{RUN}/rank=0/attempt=7"));
    std::fs::write(dir.join("scalars-00000007-00000007.parquet"), b"unreadable").unwrap();
    let page = pipe.call(LIST, json!({}));
    assert_eq!(page["scan_complete"], false);
    assert_eq!(page["missing_ranges"][0]["domain"], "seq");
    let mut select = point(&page, "score", 10);
    assert_eq!(pipe.call(GET, select.clone())["status"], "unavailable");
    select["seq"] = json!(4);
    let exact = pipe.call(GET, select);
    assert_eq!(exact["complete"], false);
    assert_eq!(exact["missing_ranges"], page["missing_ranges"]);
    assert_eq!(exact["items"][0]["value"], 0.);
    pipe.close(true);
}

#[tokio::test]
async fn startup_and_framing_fail_closed() {
    let store = store();
    let run = store._dir.path().join("runs").join(RUN);
    Pipe(start(&run, &[])).close(false);
    assert!(!run.exists());
    store.part(7, &[norm(1, 0.)], false).await;
    Pipe(start(&run, &["--rank", "1"])).close(false);
    for bytes in [
        vec![0, 0],
        vec![0, 0, 0, 0],
        vec![0, 0, 0, 2, b'{'],
        vec![0, 0, 0, 1, 0xff],
        vec![0, 0, 0, 2, b'{', b'}'],
    ] {
        let mut pipe = Pipe::open(&store, &[]);
        pipe.0.stdin.as_mut().unwrap().write_all(&bytes).unwrap();
        pipe.close(false);
    }
    let mut pipe = Pipe::open(&store, &[]);
    let mut frame = br#"{"request_id":18446744073709551615,"op":"list_measurements","selectors":{}}"#.to_vec();
    frame.resize(16_384, b' ');
    let input = pipe.0.stdin.as_mut().unwrap();
    input.write_all(&16_384_u32.to_be_bytes()).unwrap();
    input.write_all(&frame).unwrap();
    assert_eq!(pipe.read()["request_id"], u64::MAX);
    pipe.0
        .stdin
        .as_mut()
        .unwrap()
        .write_all(&16_385_u32.to_be_bytes())
        .unwrap();
    let _ = pipe.0.stdin.as_mut().unwrap().write_all(&frame);
    let _ = pipe.0.stdin.as_mut().unwrap().write_all(b" ");
    pipe.close(false);
}

#[tokio::test]
async fn a_rank_source_excludes_siblings_and_replacements() {
    let store = store();
    store.part(7, &[norm(1, 0.)], false).await;
    let run = store._dir.path().join("runs").join(RUN);
    let folder = run.join("rank=0");
    let part = folder.join("attempt=7/part-00000001-00000001.parquet");
    let saved = std::fs::read(&part).unwrap();
    let sibling = run.join("rank=1/attempt=2");
    std::fs::create_dir_all(&sibling).unwrap();
    std::fs::write(sibling.join("part-00000001-00000001.parquet"), b"unreadable").unwrap();
    let mut whole = Pipe::open(&store, &[]);
    assert_eq!(whole.call(LIST, json!({}))["missing_ranges"][0]["rank"], 1);
    whole.close(true);
    let mut pipe = Pipe::open(&store, &["--rank", "0"]);
    for args in [json!({}), json!({"rank":1}), json!({"recovery":true,"rank":0})] {
        assert_eq!(
            pipe.send(json!({"request_id":2,"op":LIST,"selectors":args}))["error"],
            "invalid_selection"
        );
    }
    let page = pipe.call(LIST, json!({"rank":0}));
    assert_eq!(page["scan_complete"], true);
    assert_eq!(page["total_parts"], 1);
    let select = point(&page, "grad_norm", 1);
    assert_eq!(pipe.call(GET, select.clone())["items"][0]["value"], 0.);
    assert_eq!(std::fs::read(&part).unwrap(), saved);
    std::fs::rename(&folder, run.join("saved")).unwrap();
    std::fs::rename(run.join("rank=1"), &folder).unwrap();
    assert_eq!(
        pipe.send(json!({"request_id":4,"op":LIST,"selectors":{"rank":0}}))["error"],
        "stale_selection"
    );
    assert_eq!(
        pipe.send(json!({"request_id":5,"op":GET,"selectors":select}))["error"],
        "stale_selection"
    );
    pipe.close(true);
}

#[cfg(unix)]
#[tokio::test]
async fn linked_sources_never_extend_the_scope() {
    use std::os::unix::fs::symlink;
    let store = store();
    store.part(7, &[norm(1, 0.)], false).await;
    let run = store._dir.path().join("runs").join(RUN);
    let alias = run.with_file_name("other");
    symlink(&run, &alias).unwrap();
    Pipe(start(&alias, &[])).close(false);
    let mut pipe = Pipe::open(&store, &[]);
    let page = pipe.call(LIST, json!({}));
    let selection = point(&page, "grad_norm", 1);
    assert_eq!(pipe.call(GET, selection.clone())["items"][0]["value"], 0.);
    symlink(store._dir.path().join("store.json"), run.join("run.json")).unwrap();
    assert_eq!(
        pipe.send(json!({"request_id":0,"op":LIST,"selectors":{}}))["error"],
        "unavailable"
    );
    std::fs::remove_file(run.join("run.json")).unwrap();
    assert_eq!(pipe.call(LIST, json!({})), page);

    let original = run.with_file_name("original");
    std::fs::rename(&run, &original).unwrap();
    symlink(&original, &run).unwrap();
    assert_eq!(
        pipe.send(json!({"request_id":1,"op":LIST,"selectors":{}}))["error"],
        "stale_selection"
    );
    std::fs::remove_file(&run).unwrap();
    std::fs::create_dir(&run).unwrap();
    assert_eq!(
        pipe.send(json!({"request_id":2,"op":GET,"selectors":selection}))["error"],
        "stale_selection"
    );
    pipe.close(true);
}

#[tokio::test]
async fn rows_keep_a_same_step_sequence_across_private_and_http_pages() {
    let store = store();
    let rows = (0..257).rev().map(|seq| logged(33, seq, "loss")).collect::<Vec<_>>();
    store.scalars(1, &rows).await;
    let mut pipe = Pipe::open(&store, &[]);
    let page = pipe.call(LIST, json!({"fragments":true}));
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let catalog = request(address, "fragments=true", 200).await;
    let key = selector(&catalog, "loss");
    let http = pages(
        address,
        &format!("{key}&mode=rows&fragments=true&from_step=33&to_step=34&limit=256"),
    )
    .await;
    assert_eq!(http.len(), 2);
    let mut query = json!({"id":page["items"][0]["id"],"generation":page["generation"],"mode":"rows","rank":0,
        "from_step":33,"to_step":34,"limit":256,"fragments":true});
    let first = pipe.call(GET, query.clone());
    query["page_token"] = first["next_page_token"].clone();
    let last = pipe.call(GET, query.clone());
    assert_eq!(pipe.call(GET, query.clone()), last);
    assert_eq!(last["next_page_token"], Value::Null);
    assert_eq!(first["items"].as_array().unwrap().len(), 256);
    assert_eq!(last["items"].as_array().unwrap().len(), 1);
    assert_eq!(first["items"], http[0]["items"]);
    assert_eq!(last["items"], http[1]["items"]);
    let sequence = [first, last]
        .iter()
        .flat_map(|r| r["items"].as_array().unwrap())
        .map(|item| item["seq"].as_str().unwrap().parse::<usize>().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(sequence, (0..257).rev().collect::<Vec<_>>());
    query["limit"] = json!(255);
    assert_eq!(
        pipe.send(json!({"request_id":2,"op":GET,"selectors":query}))["error"],
        "stale_selection"
    );
    pipe.close(true);
}

async fn unchanged(store: &Store, step: i64, names: &[String]) {
    let base = batch(1, &[Row { step, ..Row::default() }], false);
    let mut fields = base.schema().fields().to_vec();
    let mut columns = base.columns().to_vec();
    let mut list = arrow::array::ListBuilder::new(StringBuilder::new());
    for name in names {
        list.values().append_value(name);
    }
    list.append(true);
    let column = list.finish();
    fields.push(Arc::new(Field::new(
        "weights_unchanged",
        column.data_type().clone(),
        true,
    )));
    columns.push(Arc::new(column));
    let rows = RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).unwrap();
    store.storage.write_part(RUN, 0, 1, &[rows], step, step).await.unwrap();
}

fn append_fragment(data: &mut String, body: &Value, identity: &Value, expected: &str) {
    let part = &body["fragment"];
    assert_eq!(&part["identity"], identity);
    assert_eq!(part["offset"], data.len());
    assert_eq!(part["total"], expected.len());
    let text = part["text"].as_str().unwrap();
    assert!(!text.is_empty());
    data.push_str(text);
    assert!(expected.starts_with(data.as_str()));
    assert_eq!(part["next_token"].is_null(), data.len() == expected.len());
}

#[tokio::test]
async fn one_oversized_occurrence_reassembles_before_the_next_row() {
    let store = store();
    let mut names = (0..5100)
        .map(|i| format!("layer{i}.{}", "界".repeat(140)))
        .collect::<Vec<_>>();
    names[2222] = "sample_id".to_string();
    unchanged(&store, 1, &["first".to_string()]).await;
    unchanged(&store, 2, &names).await;
    unchanged(&store, 3, &["last".to_string()]).await;
    let mut expected = json!({"attempt":"1","step":"2","ordinal":null,"seq":null,"displaced":false,
        "status":"available","value":names,"projection_omitted":true,"precision":"json"});
    expected["value"][2222] = Value::Null;
    let expected = expected.to_string();
    assert!(expected.len() > 2 * 1024 * 1024);
    let mut pipe = Pipe::open(&store, &[]);
    let ordinary = pipe.call(LIST, json!({}));
    assert_eq!(ordinary["missing_ranges"][0]["reason"], "limit");
    let page = pipe.call(LIST, json!({"fragments":true}));
    assert_ne!(ordinary["generation"], page["generation"]);
    assert_eq!(pipe.call(LIST, json!({})), ordinary);
    assert_eq!(page["scan_complete"], true);
    let mut q =
        json!({"fragments":true,"mode":"rows","rank":0,"id":page["items"][0]["id"],"generation":page["generation"]});
    let before = pipe.call(GET, q.clone());
    assert_eq!(before["items"].as_array().unwrap().len(), 1);
    assert_eq!(before["items"][0]["value"], json!(["first"]));
    q["page_token"] = before["next_page_token"].clone();
    let middle = pipe.call(GET, q.clone());
    assert_eq!(middle["projection_omitted"], 1);
    assert_eq!(middle["items"], json!([]));
    let identity = &middle["fragment"]["identity"];
    assert_eq!(identity.as_str().unwrap().len(), 64);
    let mut data = String::new();
    append_fragment(&mut data, &middle, identity, &expected);
    let mut tail = q.clone();
    tail.as_object_mut().unwrap().remove("page_token");
    let mut token = middle["fragment"]["next_token"].clone();
    let cursor = token.as_str().unwrap();
    assert!(cursor.len() <= 512 && cursor.starts_with(identity.as_str().unwrap()));
    let mut swapped = q.clone();
    swapped["page_token"] = json!(&cursor[64..]);
    assert_eq!(
        pipe.send(json!({"request_id":2,"op":GET,"selectors":swapped}))["error"],
        "stale_selection"
    );
    let mut both = q.clone();
    both["fragment_token"] = token.clone();
    assert_eq!(
        pipe.send(json!({"request_id":3,"op":GET,"selectors":both}))["error"],
        "invalid_selection"
    );
    while token.is_string() {
        tail["fragment_token"] = token;
        let part = pipe.call(GET, tail.clone());
        assert_eq!(part["generation"], page["generation"]);
        assert_eq!(part.as_object().unwrap().len(), 2);
        append_fragment(&mut data, &part, identity, &expected);
        token = part["fragment"]["next_token"].clone();
    }
    assert_eq!(data, expected);
    let mut wrong = tail.clone();
    wrong["limit"] = json!(1);
    assert_eq!(
        pipe.send(json!({"request_id":4,"op":GET,"selectors":wrong}))["error"],
        "stale_selection"
    );
    q["page_token"] = middle["next_page_token"].clone();
    let after = pipe.call(GET, q);
    assert_eq!(after["items"].as_array().unwrap().len(), 1);
    assert_eq!(after["items"][0]["value"], json!(["last"]));
    assert_eq!(after["next_page_token"], Value::Null);

    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let ordinary_http = request(address, "", 200).await;
    assert_eq!(ordinary_http["missing_ranges"], ordinary["missing_ranges"]);
    let catalog = request(address, "fragments=true", 200).await;
    let key = selector(&catalog, "weights_unchanged");
    read(address, &format!("{key}&mode=point&step=2"), 409).await;
    read(address, &format!("{key}&mode=overview&fragments=true"), 400).await;
    let query = format!("{key}&fragments=true&mode=point&step=2");
    let mut answer = read(address, &query, 200).await;
    assert_eq!(answer["items"], json!([]));
    assert_eq!(answer["projection_omitted"], 1);
    let identity = answer["fragment"]["identity"].clone();
    assert!(identity.is_string());
    let mut http = String::new();
    loop {
        append_fragment(&mut http, &answer, &identity, &expected);
        let Some(token) = answer["fragment"]["next_token"].as_str() else {
            break;
        };
        let changed_query = query.replace("step=2", "step=3");
        read(address, &format!("{changed_query}&fragment_token={token}"), 409).await;
        answer = read(address, &format!("{query}&fragment_token={token}"), 200).await;
    }
    assert_eq!(http, data);
    unchanged(&store, 4, &["late".to_string()]).await;
    assert_eq!(
        pipe.send(json!({"request_id":5,"op":GET,"selectors":tail}))["error"],
        "stale_selection"
    );
    pipe.close(true);
}

#[tokio::test]
async fn opt_in_only_extends_the_typed_list_budget() {
    let store = store();
    let names = vec!["x".repeat(127); 33_000];
    unchanged(&store, 1, &names).await;
    extra(&store, 1, 2, json!({"weights_unchanged":&names[..9000]})).await;
    unchanged(&store, 3, &["visible".to_string()]).await;
    let mut pipe = Pipe::open(&store, &[]);
    let page = pipe.call(LIST, json!({"fragments":true}));
    let missing = page["missing_ranges"].as_array().unwrap();
    assert_eq!(missing.len(), 2);
    for (range, step) in missing.iter().zip(["1", "2"]) {
        assert_eq!(range["first"], step);
        assert_eq!(range["last"], step);
        assert_eq!(range["reason"], "limit");
    }
    let mut selector = point(&page, "weights_unchanged", 3);
    selector["fragments"] = json!(true);
    let result = pipe.call(GET, selector.clone());
    assert_eq!(result["items"][0]["value"], json!(["visible"]));
    assert_eq!(result["complete"], false);
    let old = pipe.call(LIST, json!({}));
    selector["generation"] = old["generation"].clone();
    assert_eq!(
        pipe.send(json!({"request_id":6,"op":GET,"selectors":selector}))["error"],
        "stale_selection"
    );
    assert_eq!(
        pipe.send(json!({"request_id":7,"op":LIST,"selectors":{"fragments":false}}))["error"],
        "invalid_selection"
    );
    pipe.close(true);
}

#[tokio::test]
async fn row_selectors_retain_masks_fields_and_omission_counts() {
    let store = store();
    let vector = json!({"name":"curve","version":1,"source":"plain","kind":"vector","shape":[2],"axes":["expert"],"dtype":"float32","population":"all","mask":[false,true],"value":[null,"-inf"]});
    let span = json!({"name":"phase","version":1,"source":"phases","kind":"span","value":{"phase":"wait","start_ns":2,"end_ns":9007199254740993i64}});
    extra(
        &store,
        1,
        2,
        json!({"measurements":{"version":1,"entries":[vector,vector,span],"omissions":[],"overflow":2}}),
    )
    .await;
    let mut pipe = Pipe::open(&store, &[]);
    let page = pipe.call(LIST, json!({"fragments":true}));
    let rows = |name: &str| {
        let mut query = point(&page, name, 2);
        query.as_object_mut().unwrap().remove("step");
        query["mode"] = json!("rows");
        query["fragments"] = json!(true);
        query["limit"] = json!(1);
        query
    };
    let mut query = rows("curve");
    query["index"] = json!(1);
    let first = pipe.call(GET, query.clone());
    assert_eq!(first["items"][0]["ordinal"], "0");
    assert_eq!(first["items"][0]["value"], "-inf");
    assert_eq!(first["items"][0]["mask"], true);
    assert_eq!(first["items"][0]["precision"], "float32");
    assert_eq!(first["omitted"], 2);
    query["page_token"] = first["next_page_token"].clone();
    let next = pipe.call(GET, query);
    assert_eq!(next["items"][0]["ordinal"], "1");
    assert_eq!(next["omitted"], 0);
    assert_eq!(next["next_page_token"], Value::Null);
    let mut query = rows("phase");
    query["field"] = json!("end_ns");
    let result = pipe.call(GET, query.clone());
    assert_eq!(result["items"][0]["value"], "9007199254740993");
    query["to_step"] = json!(2);
    assert_eq!(pipe.call(GET, query.clone())["items"], json!([]));
    query["index"] = json!(0);
    assert_eq!(
        pipe.send(json!({"request_id":2,"op":GET,"selectors":query}))["error"],
        "invalid_selection"
    );
    pipe.close(true);
}

#[tokio::test]
async fn a_failed_read_expires_only_an_observed_change() {
    let store = store();
    store.part(7, &[norm(1, 0.)], false).await;
    let run = store._dir.path().join("runs").join(RUN);
    let mut pipe = Pipe::open(&store, &[]);
    let list = json!({"fragments":true});
    let first = pipe.call(LIST, list.clone());
    let unknown = json!({"request_id":1,"op":LIST,"selectors":{"fragments":true,"rank":2}});
    assert_eq!(pipe.send(unknown.clone())["error"], "unavailable");
    let temporary = run.with_file_name("renamed");
    std::fs::rename(&run, &temporary).unwrap();
    assert_eq!(
        pipe.send(json!({"request_id":2,"op":LIST,"selectors":list}))["error"],
        "unavailable"
    );
    std::fs::rename(&temporary, &run).unwrap();
    assert_eq!(pipe.call(LIST, list.clone()), first);

    store.part(7, &[norm(2, 1.)], false).await;
    assert_eq!(pipe.send(unknown.clone())["error"], "stale_selection");
    let fresh = pipe.call(LIST, list.clone());
    assert_ne!(fresh["generation"], first["generation"]);
    assert_eq!(pipe.send(unknown)["error"], "unavailable");

    let mut selected = point(&fresh, "grad_norm", 2);
    selected["fragments"] = json!(true);
    assert_eq!(pipe.call(GET, selected.clone())["items"][0]["value"], 1.);
    std::fs::rename(run.join("rank=0"), temporary).unwrap();
    assert_eq!(
        pipe.send(json!({"request_id":3,"op":GET,"selectors":selected}))["error"],
        "stale_selection"
    );
    assert_eq!(
        pipe.send(json!({"request_id":4,"op":LIST,"selectors":list}))["error"],
        "stale_selection"
    );
    pipe.close(true);
}

#[path = "mcp_capture.rs"]
mod capture;

#[path = "mcp_live.rs"]
mod live;
