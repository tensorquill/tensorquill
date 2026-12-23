//! Pages of rows and of runs: page tokens, wide rows, parts out of order or not the server's, attempts, and
//! rows held by the ingest.

use super::*;
use crate::support::{Counting, Counts};

// --- Lane AN-2, round two: the findings of the review of round one, each a test written before its fix.

fn put_bytes(dir: &std::path::Path, relative: &str, bytes: &[u8]) {
    let path = dir.join(relative);
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, bytes).unwrap();
}

fn token(document: &Value) -> String {
    document.to_string().bytes().map(|byte| format!("{byte:02x}")).collect()
}

/// Item 4: a token's or a status's `written_at_ms` of i64::MIN is ordered, not negated.
#[tokio::test(flavor = "multi_thread")]
async fn a_written_time_of_the_lowest_i64_is_ordered_without_overflow() {
    let store = bare_store();
    put_bytes(
        store.dir.path(),
        "runs/a/watchdog.json",
        br#"{"written_at_ms": -9223372036854775808, "summary": "active", "ranks": []}"#,
    );
    put_bytes(
        store.dir.path(),
        "runs/b/watchdog.json",
        br#"{"written_at_ms": 5, "summary": "active", "ranks": []}"#,
    );
    let address = listen(&store).await;
    let (status, body) = get_closed(address, "/v1/runs").await;
    assert_eq!(status, 200, "{body}");
    let ids: Vec<Value> = serde_json::from_str::<Value>(&body).unwrap()["runs"]
        .as_array()
        .unwrap()
        .iter()
        .map(|run| run["run_id"].clone())
        .collect();
    assert_eq!(ids, [json!("b"), json!("a")]);
    let after = token(&json!({"v": 1, "q": "None|None", "w": i64::MIN, "r": "a"}));
    let (status, body) = get_closed(address, &format!("/v1/runs?page_token={after}")).await;
    assert_eq!(status, 200, "{body}");
}

/// Item 5: a file named like a part that is not one is passed over; a part that cannot be read is an
/// error only for the reads of its rows, and the run's pages still answer.
#[tokio::test(flavor = "multi_thread")]
async fn a_foreign_part_name_is_passed_over_and_an_unreadable_part_fails_only_its_rows() {
    let store = bare_store();
    put_bytes(
        store.dir.path(),
        "runs/an-run/watchdog.json",
        br#"{"written_at_ms": 5, "summary": "active", "ranks": [{"rank": 0, "last_step": 3}]}"#,
    );
    put_bytes(
        store.dir.path(),
        "runs/an-run/rank=0/attempt=1/part-copy.parquet",
        b"junk",
    );
    put_bytes(
        store.dir.path(),
        "runs/an-run/rank=0/incidents.json",
        br#"{"attempt": 1, "last_step": 3, "incidents": []}"#,
    );
    let address = listen(&store).await;
    for path in [
        "/v1/runs",
        "/v1/runs/an-run",
        "/v1/runs/an-run/ranks",
        "/v1/runs/an-run/ranks/0/report",
        "/v1/runs/an-run/ranks/0/series?kind=grad_norm",
    ] {
        let (status, body) = get_closed(address, path).await;
        assert_eq!(status, 200, "{path}: {body}");
    }
    put_bytes(
        store.dir.path(),
        "runs/an-run/rank=0/attempt=1/part-00000000-00000003.parquet",
        b"",
    );
    let (status, body) = get_closed(address, "/v1/runs/an-run").await;
    assert_eq!(status, 200, "{body}");
    let (status, body) = get_closed(address, "/v1/runs/an-run/ranks/0/series?kind=grad_norm").await;
    // Round six: what the store holds that cannot be read is `503 store_unavailable`, not `500`.
    assert_eq!((status, code(&body)), (503, json!("store_unavailable")), "{body}");
    // Item 6: the body names no local path; the log has the cause.
    assert!(!body.contains(&*store.dir.path().to_string_lossy()), "{body}");
    assert!(
        !body.contains("/private/") && !body.contains("/tmp/") && !body.contains("/var/"),
        "{body}"
    );
}

/// Five runs, `run0` the newest, the first three of project `p` and the others of `q`, the reports of those in
/// `refused` of a mode the server cannot read.
#[cfg(unix)]
fn five_runs(store: &Store, refused: &[usize]) {
    use std::os::unix::fs::PermissionsExt;
    for run in 0..5 {
        let status = format!(
            r#"{{"written_at_ms": {}, "summary": "{}", "ranks": [{{"rank": 0, "last_step": 9}}]}}"#,
            1000 - run,
            if run == 2 { "stalled" } else { "finished" }
        );
        put_bytes(
            store.dir.path(),
            &format!("runs/run{run}/watchdog.json"),
            status.as_bytes(),
        );
        put_bytes(
            store.dir.path(),
            &format!("runs/run{run}/run.json"),
            if run < 3 {
                br#"{"project": "p"}"#
            } else {
                br#"{"project": "q"}"#
            },
        );
        let report = format!("runs/run{run}/rank=0/incidents.json");
        put_bytes(
            store.dir.path(),
            &report,
            br#"{"attempt": 1, "last_step": 9, "incidents": []}"#,
        );
        if refused.contains(&run) {
            std::fs::set_permissions(store.dir.path().join(report), std::fs::Permissions::from_mode(0o000)).unwrap();
        }
    }
}

/// The run IDs of each page of a walk of `/v1/runs` by `query`, and the status that ended it.
#[cfg(unix)]
async fn walk(address: SocketAddr, query: &str) -> (Vec<Vec<String>>, u16) {
    let mut pages = Vec::new();
    let mut token = String::new();
    loop {
        let (status, body) = get_closed(address, &format!("/v1/runs?{query}{token}")).await;
        if status != 200 {
            return (pages, status);
        }
        let page: Value = serde_json::from_str(&body).unwrap();
        let ids = page["runs"].as_array().unwrap().iter();
        pages.push(ids.map(|run| run["run_id"].as_str().unwrap().to_string()).collect());
        match page.get("next_page_token").and_then(Value::as_str) {
            Some(next) if pages.len() < 10 => token = format!("&page_token={next}"),
            _ => return (pages, status),
        }
    }
}

/// With no catalog, a walk of pages of any size lists every run that can be read, each page filled from the runs after
/// one whose report the store refuses. Until Dec 22, 2026 a page that held refused runs alone was `503` at every try,
/// with no token for the runs after it.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread")]
async fn pages_of_every_size_go_past_a_run_that_cannot_be_read() {
    let store = bare_store();
    five_runs(&store, &[2, 4]);
    let address = listen(&store).await;
    for (query, wanted) in [
        ("limit=1", vec![vec!["run0"], vec!["run1"], vec!["run3"], vec![]]),
        ("limit=2", vec![vec!["run0", "run1"], vec!["run3"]]),
        ("limit=3", vec![vec!["run0", "run1", "run3"], vec![]]),
        ("limit=100", vec![vec!["run0", "run1", "run3"]]),
        (
            "limit=1&state=finished",
            vec![vec!["run0"], vec!["run1"], vec!["run3"], vec![]],
        ),
        ("limit=1&project=q", vec![vec!["run3"], vec![]]),
    ] {
        let (pages, status) = walk(address, query).await;
        assert_eq!((json!(pages), status), (json!(wanted), 200), "{query}");
    }
}

/// A store that holds runs and gives none of them is not read as a store with none, whatever the page's size.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread")]
async fn a_store_that_gives_none_of_its_runs_is_unavailable_at_every_page_size() {
    let store = bare_store();
    five_runs(&store, &[0, 1, 2, 3, 4]);
    let address = listen(&store).await;
    for query in ["limit=1", "limit=2", "limit=100"] {
        assert_eq!(walk(address, query).await, (vec![], 503), "{query}");
    }
}

/// A listing of one state or one project whose every run is refused is not read as one with no such run. A state that
/// no run is in is an empty list, also beside a run whose status the store refuses.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread")]
async fn a_listing_of_one_state_or_project_that_is_refused_every_run_is_unavailable() {
    use std::os::unix::fs::PermissionsExt;
    let store = bare_store();
    five_runs(&store, &[0, 1, 2, 3, 4]);
    let address = listen(&store).await;
    let mut answers = Vec::new();
    for query in [
        "state=stalled",
        "limit=1&state=finished",
        "project=p",
        "limit=1&project=q",
    ] {
        answers.push((query, walk(address, query).await));
    }
    assert!(
        answers.iter().all(|(_, answer)| *answer == (vec![], 503)),
        "{answers:?}"
    );
    assert_eq!(walk(address, "state=active").await, (vec![vec![]], 200));

    let store = bare_store();
    five_runs(&store, &[2]);
    let status = store.dir.path().join("runs/run4/watchdog.json");
    std::fs::set_permissions(status, std::fs::Permissions::from_mode(0o000)).unwrap();
    let address = listen(&store).await;
    assert_eq!(walk(address, "state=stalled").await, (vec![], 503));
    assert_eq!(walk(address, "state=active").await, (vec![vec![]], 200));
}

/// Item 6: an ID no run can have is run_not_found before the store is asked.
#[tokio::test(flavor = "multi_thread")]
async fn a_run_id_no_run_can_have_is_not_found() {
    let store = bare_store();
    let address = listen(&store).await;
    for id in [
        "a".repeat(300),
        "a%2Fb".to_string(),
        "..".to_string(),
        "a%20b".to_string(),
    ] {
        let (status, body) = get_closed(address, &format!("/v1/runs/{id}")).await;
        assert_eq!((status, code(&body)), (404, json!("run_not_found")), "{id}: {body}");
    }
}

/// A run with a status that names ranks 0 and 1 and a folder of rank 2 alone, a run with a folder of rank 0 and no
/// status, and a run's folder with nothing in it.
fn runs_with_ranks_missing() -> Store {
    let store = store();
    put(
        store.dir.path(),
        "runs/an-run/watchdog.json",
        r#"{"written_at_ms": 5, "summary": "active", "ranks": [{"rank": 0}, {"rank": 1}]}"#,
    );
    put(
        store.dir.path(),
        "runs/an-run/rank=2/incidents.json",
        r#"{"attempt": 1}"#,
    );
    put(
        store.dir.path(),
        "runs/no-status/rank=0/incidents.json",
        r#"{"attempt": 1}"#,
    );
    std::fs::create_dir_all(store.dir.path().join("runs/empty")).unwrap();
    store
}

/// A rank that is not there is told from a run that is not, by each read of one rank; a run with no status from
/// neither.
#[tokio::test(flavor = "multi_thread")]
async fn a_read_of_one_rank_says_whether_the_rank_or_the_run_is_missing() {
    let store = runs_with_ranks_missing();
    let address = listen(&store).await;
    let no_run = |run: &str| format!("the store holds no run {run:?}");
    let no_rank = |run: &str, rank: i32| format!("run {run:?} has no rank {rank}");
    for read in ["report", "series?kind=grad_norm", "rows", "router?name=r"] {
        for (run, rank, code, message) in [
            ("an-run", 9, "rank_not_found", no_rank("an-run", 9)),
            ("no-status", 9, "rank_not_found", no_rank("no-status", 9)),
            ("empty", 0, "run_not_found", no_run("empty")),
            ("no-run", 0, "run_not_found", no_run("no-run")),
        ] {
            let (status, body) = get_closed(address, &format!("/v1/runs/{run}/ranks/{rank}/{read}")).await;
            let wanted = json!({"error": {"code": code, "message": message}}).to_string();
            assert_eq!((status, body), (404, wanted), "{read} of rank {rank} of {run}");
        }
        for (run, rank) in [("an-run", 0), ("an-run", 2), ("no-status", 0)] {
            let (status, body) = get_closed(address, &format!("/v1/runs/{run}/ranks/{rank}/{read}")).await;
            if (read, rank) == ("report", 0) && run == "an-run" {
                assert_eq!((status, code(&body)), (404, json!("not_found")), "{body}");
            } else {
                assert_eq!(status, 200, "{read} of rank {rank} of {run}: {body}");
            }
        }
        // Deny the rank listing, then the run listing needed only after a rank miss.
        #[cfg(unix)]
        for (folder, rank) in [("no-status/rank=0", 0), ("no-status", 9)] {
            use std::os::unix::fs::PermissionsExt;
            let dir = store.dir.path().join("runs").join(folder);
            let original = dir.metadata().unwrap().permissions();
            std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o111)).unwrap();
            if std::fs::read_dir(&dir).is_ok() {
                std::fs::set_permissions(&dir, original).unwrap();
                continue;
            }
            let (status, body) = get_closed(address, &format!("/v1/runs/no-status/ranks/{rank}/{read}")).await;
            std::fs::set_permissions(&dir, original).unwrap();
            assert_eq!(
                (status, code(&body)),
                (503, json!("store_unavailable")),
                "{read}: {body}"
            );
        }
    }
    for (run, code, message) in [
        (
            "no-status",
            "not_found",
            "run \"no-status\" has no watchdog.json yet".to_string(),
        ),
        ("empty", "run_not_found", no_run("empty")),
        ("no-run", "run_not_found", no_run("no-run")),
    ] {
        let (status, body) = get_closed(address, &format!("/v1/runs/{run}/status")).await;
        let wanted = json!({"error": {"code": code, "message": message}}).to_string();
        assert_eq!((status, body), (404, wanted), "the status of {run}");
    }
}

/// A run's folder has an entry for every rank, so that the reads of its ranks, one after another, would list all of
/// them as many times as there are ranks: neither a read of a rank that is there nor one of the status lists it.
#[tokio::test(flavor = "multi_thread")]
async fn a_read_of_one_rank_or_of_the_status_does_not_list_the_runs_folder() {
    let store = runs_with_ranks_missing();
    let counts = Arc::new(Counts::default());
    let counting: Arc<dyn ObjectStore> = Arc::new(Counting {
        inner: store.store.clone(),
        counts: counts.clone(),
    });
    let address = listen_on(quick(), counting);
    for read in [
        "status",
        "ranks/2/report",
        "ranks/2/series?kind=grad_norm",
        "ranks/2/rows",
        "ranks/2/router?name=r",
        "ranks/0/rows",
    ] {
        counts.folders.lock().unwrap().clear();
        let (status, body) = get_closed(address, &format!("/v1/runs/an-run/{read}")).await;
        assert_eq!(status, 200, "{read}: {body}");
        let folders = counts.folders.lock().unwrap().clone();
        assert!(
            !folders.contains(&"runs/an-run".to_string()),
            "{read} listed {folders:?}"
        );
    }
}

/// The rest: a rank has one spelling, and a rows token belongs to its run and rank.
#[tokio::test(flavor = "multi_thread")]
async fn a_rank_has_one_spelling_and_a_token_belongs_to_its_rank() {
    let store = bare_store();
    put_bytes(
        store.dir.path(),
        "runs/an-run/watchdog.json",
        br#"{"written_at_ms": 5, "ranks": [{"rank": 0}, {"rank": 1}]}"#,
    );
    let address = listen(&store).await;
    for rank in ["00", "+0", "01"] {
        let (status, body) = get_closed(address, &format!("/v1/runs/an-run/ranks/{rank}/report")).await;
        assert_eq!((status, code(&body)), (400, json!("bad_parameter")), "{rank}: {body}");
    }
    // A token as the server gives one for rank 0's rows: taken there, refused on rank 1.
    let taken = token(&json!({"v": 1, "q": "an-run|0||None|None|resolved", "a": 1, "s": 0, "view": []}));
    let (status, body) = get_closed(address, &format!("/v1/runs/an-run/ranks/0/rows?page_token={taken}")).await;
    assert_eq!(status, 200, "{body}");
    let (status, body) = get_closed(address, &format!("/v1/runs/an-run/ranks/1/rows?page_token={taken}")).await;
    assert_eq!((status, code(&body)), (400, json!("bad_parameter")), "{body}");
}

/// Item 2: a page is cut at 16 MiB while it is built, and the pages together give every step once.
#[tokio::test(flavor = "multi_thread")]
async fn a_page_of_wide_rows_is_cut_at_its_bytes_and_the_pages_give_every_row_once() {
    let store = bare_store();
    wide_blob_rows(&store).await;
    let address = listen(&store).await;
    let mut steps: Vec<i64> = Vec::new();
    let mut token: Option<String> = None;
    let mut pages = 0;
    loop {
        let path = format!(
            "/v1/runs/an-run/ranks/0/rows?columns=blob&page_size=10000{}",
            token
                .as_ref()
                .map_or(String::new(), |token| format!("&page_token={token}"))
        );
        let (status, body) = get_closed(address, &path).await;
        assert_eq!(status, 200, "{}", &body[..body.len().min(300)]);
        assert!(
            body.len() <= tensorquill_server::read::PAGE_BYTES + 64 * 1024,
            "a page of {} bytes",
            body.len()
        );
        let page: Value = serde_json::from_str(&body).unwrap();
        steps.extend(
            page["rows"]
                .as_array()
                .unwrap()
                .iter()
                .map(|row| row["step"].as_i64().unwrap()),
        );
        pages += 1;
        token = page.get("next_page_token").and_then(Value::as_str).map(String::from);
        if pages == 1 {
            assert!(token.is_some(), "the first page holds every row");
        }
        if token.is_none() {
            break;
        }
    }
    assert!(pages >= 2);
    assert_eq!(steps, (0..1200).collect::<Vec<i64>>());
}

// --- Lane AN-2, round four: the second review of the read API. Each test was run failing on the round-three tree
// (`554c310`) before its fix, but where the report says otherwise.

/// Item 10: a part whose rows are not in step order (one another tool wrote) gives every row once, in
/// order, across pages.
#[tokio::test(flavor = "multi_thread")]
async fn a_part_out_of_order_gives_every_row_once_across_pages() {
    let store = store();
    let storage = Storage::new(store.store.clone(), "".into());
    storage
        .write_part(RUN, 0, 1, &[wide_batch(&[5, 6, 7, 8, 9, 0, 1, 2, 3, 4])], 0, 9)
        .await
        .unwrap();
    let address = listen_on(quick(), store.store.clone());
    let mut steps = Vec::new();
    let mut token: Option<String> = None;
    for _ in 0..10 {
        let path = format!(
            "/v1/runs/an-run/ranks/0/rows?columns=grad_norm&page_size=3{}",
            token.as_ref().map_or(String::new(), |t| format!("&page_token={t}"))
        );
        let mut stream = TcpStream::connect(address).await.unwrap();
        stream
            .write_all(format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n").as_bytes())
            .await
            .unwrap();
        let (status, body) = answer(&mut stream, Duration::from_secs(5)).await.unwrap();
        assert_eq!(status, 200, "{body}");
        let page: Value = serde_json::from_str(&body).unwrap();
        steps.extend(
            page["rows"]
                .as_array()
                .unwrap()
                .iter()
                .map(|row| row["step"].as_i64().unwrap()),
        );
        token = page.get("next_page_token").and_then(Value::as_str).map(String::from);
        if token.is_none() {
            break;
        }
    }
    assert_eq!(steps, (0..10).collect::<Vec<i64>>());
}

/// Page boundaries with `attempts=all`: every row of every attempt once, in the attempts' order.
#[tokio::test(flavor = "multi_thread")]
async fn pages_of_every_attempt_cross_the_attempts_boundary_once() {
    let store = store();
    let storage = Storage::new(store.store.clone(), "".into());
    storage
        .write_part(RUN, 0, 1, &[wide_batch(&[0, 1, 2, 3, 4])], 0, 4)
        .await
        .unwrap();
    let mut second = wide_batch(&[2, 3, 4, 5]);
    second = RecordBatch::try_new(second.schema(), {
        let mut columns = second.columns().to_vec();
        columns[2] = Arc::new(Int64Array::from(vec![2; 4]));
        columns
    })
    .unwrap();
    storage.write_part(RUN, 0, 2, &[second], 2, 5).await.unwrap();
    let address = listen_on(quick(), store.store.clone());
    let mut keys = Vec::new();
    let mut token: Option<String> = None;
    for _ in 0..10 {
        let path = format!(
            "/v1/runs/an-run/ranks/0/rows?attempts=all&page_size=4{}",
            token.as_ref().map_or(String::new(), |t| format!("&page_token={t}"))
        );
        let mut stream = TcpStream::connect(address).await.unwrap();
        stream
            .write_all(format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n").as_bytes())
            .await
            .unwrap();
        let (status, body) = answer(&mut stream, Duration::from_secs(5)).await.unwrap();
        assert_eq!(status, 200, "{body}");
        let page: Value = serde_json::from_str(&body).unwrap();
        keys.extend(
            page["rows"]
                .as_array()
                .unwrap()
                .iter()
                .map(|row| (row["attempt"].as_i64().unwrap(), row["step"].as_i64().unwrap())),
        );
        token = page.get("next_page_token").and_then(Value::as_str).map(String::from);
        if token.is_none() {
            break;
        }
    }
    assert_eq!(
        keys,
        [(1, 0), (1, 1), (1, 2), (1, 3), (1, 4), (2, 2), (2, 3), (2, 4), (2, 5)]
    );
}

/// The held seam: rows a rank's stream holds and has not stored are named in a read, from the ingest's own
/// counters (lane FR-4's `Ingest::held`).
#[tokio::test(flavor = "multi_thread")]
async fn rows_held_by_the_ingest_are_named_in_a_read() {
    use tensorquill_server::ingest::{Ingest, IngestConfig};
    let store = store();
    let config = IngestConfig {
        flush_steps: 1000,
        flush_interval: Duration::from_secs(3600),
        ..IngestConfig::default()
    };
    let ingest = Ingest::new(Storage::new(store.store.clone(), "".into()), config);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let flight = format!("http://{}", listener.local_addr().unwrap());
    let served = ingest.clone();
    tokio::spawn(async move {
        let _ = tensorquill_server::server::serve(listener, served, None, None, std::future::pending()).await;
    });
    let schema = Arc::new(Schema::new(vec![
        Field::new("schema_version", DataType::Int32, false),
        Field::new("run_id", DataType::Utf8, false),
        Field::new("rank", DataType::Int32, false),
        Field::new("attempt", DataType::Int64, false),
        Field::new("step", DataType::Int64, false),
        Field::new("ts", DataType::Float64, true),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![1; 5])),
            Arc::new(StringArray::from(vec![RUN; 5])),
            Arc::new(Int32Array::from(vec![0; 5])),
            Arc::new(Int64Array::from(vec![1; 5])),
            Arc::new(Int64Array::from(vec![0, 1, 2, 3, 4])),
            Arc::new(Float64Array::from(vec![0.5; 5])),
        ],
    )
    .unwrap();
    let mut put = lane_aa3_support::open(&flight, RUN, 0, schema).await;
    put.send(batch, 100).await;
    let deadline = Instant::now() + Duration::from_secs(10);
    while ingest.held(RUN, 0).is_none() {
        assert!(Instant::now() < deadline, "the ingest never held the rows");
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    let held: Arc<dyn tensorquill_server::read::HeldRows> = ingest.clone();
    let listener = http::bind("127.0.0.1:0".parse().unwrap()).unwrap();
    let address = listener.local_addr().unwrap();
    std::mem::forget(
        http::start(
            listener,
            Arc::new(Api::new(quick(), store.store.clone(), "".into()).with_held(held)),
        )
        .unwrap(),
    );
    let mut stream = TcpStream::connect(address).await.unwrap();
    stream
        .write_all(b"GET /v1/runs/an-run/ranks/0/series?kind=grad_norm HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
        .await
        .unwrap();
    let (status, body) = answer(&mut stream, Duration::from_secs(10)).await.unwrap();
    assert_eq!(status, 200, "{body}");
    let series: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(
        series["held"],
        serde_json::json!({"rows": 5, "first_step": 0, "last_step": 4}),
        "{body}"
    );
    assert_eq!(series["stored_through"], Value::Null);
}

// --- Lane AN-2, round seven: the fifth review of the read API. Each test was run failing on the round-six join
// (`05d8470`) before its fix, but where the report says otherwise.

/// Item 3: a full scan by page token returns every row, a row whose JSON is past 16 MiB among them: the
/// page that holds it alone still carries the token for the rest.
#[tokio::test(flavor = "multi_thread")]
async fn a_scan_returns_every_row_past_a_row_wider_than_a_page() {
    let store = store();
    let storage = Storage::new(store.store.clone(), "".into());
    storage
        .write_part(RUN, 0, 1, &[wide_batch(&[0, 1, 2, 3, 4])], 0, 4)
        .await
        .unwrap();
    a_row_of_at(&store, 17 * 1024 * 1024, 5).await;
    storage
        .write_part(RUN, 0, 1, &[wide_batch(&[6, 7, 8, 9])], 6, 9)
        .await
        .unwrap();
    let address = listen_on(
        HttpConfig {
            idle_timeout: Duration::from_secs(60),
            write_timeout: Duration::from_secs(60),
            ..quick()
        },
        store.store.clone(),
    );
    let mut steps = Vec::new();
    let mut token: Option<String> = None;
    for _ in 0..20 {
        let path = format!(
            "/v1/runs/an-run/ranks/0/rows?columns=blob&page_size=1000{}",
            token.as_ref().map_or(String::new(), |t| format!("&page_token={t}"))
        );
        let (status, body) = get(address, &path, Duration::from_secs(60)).await.unwrap();
        assert_eq!(status, 200);
        let page: Value = serde_json::from_str(&body).unwrap();
        steps.extend(
            page["rows"]
                .as_array()
                .unwrap()
                .iter()
                .map(|row| row["step"].as_i64().unwrap()),
        );
        token = page.get("next_page_token").and_then(Value::as_str).map(String::from);
        if token.is_none() {
            break;
        }
    }
    assert_eq!(steps, (0..10).collect::<Vec<i64>>());
}

/// A part from step 0 to i64::MAX, and a `to_step` of i64::MIN: the rows a page can hold are counted without
/// overflow. Until Dec 2, 2026 a debug build panicked on each (the read's connection dropped with no answer) and a
/// release build counted the part as holding no row, so the page's memory was reserved too small.
#[tokio::test(flavor = "multi_thread")]
async fn steps_at_the_ends_of_i64_are_counted_without_overflow() {
    let store = store();
    let storage = Storage::new(store.store.clone(), "".into());
    storage
        .write_part(RUN, 0, 1, &[wide_batch(&[0, i64::MAX])], 0, i64::MAX)
        .await
        .unwrap();
    let address = listen_on(quick(), store.store.clone());
    let steps = |body: &str| -> Vec<i64> {
        let page: Value = serde_json::from_str(body).unwrap();
        page["rows"]
            .as_array()
            .unwrap()
            .iter()
            .map(|row| row["step"].as_i64().unwrap())
            .collect()
    };
    for (query, expected) in [
        ("page_size=10".to_string(), vec![0, i64::MAX]),
        ("page_size=10&from_step=1".to_string(), vec![i64::MAX]),
        (format!("page_size=10&to_step={}", i64::MIN), vec![]),
        (format!("page_size=10&from_step={}&to_step=1", i64::MIN), vec![0]),
    ] {
        let path = format!("/v1/runs/an-run/ranks/0/rows?columns=step&{query}");
        let (status, body) = get(address, &path, Duration::from_secs(60)).await.expect(&query);
        assert_eq!(status, 200, "{query}: {body}");
        assert_eq!(steps(&body), expected, "{query}");
    }
}

/// One part whose single row, at `step`, holds a string of `bytes` bytes.
async fn a_row_of_at(store: &Store, bytes: usize, step: i64) {
    let storage = Storage::new(store.store.clone(), "".into());
    let schema = Arc::new(Schema::new(vec![
        Field::new("run_id", DataType::Utf8, false),
        Field::new("rank", DataType::Int32, false),
        Field::new("attempt", DataType::Int64, false),
        Field::new("step", DataType::Int64, false),
        Field::new("grad_norm", DataType::Float64, true),
        Field::new("blob", DataType::Utf8, true),
    ]));
    let blob: String = (0..bytes).map(|at| (b'a' + (at % 23) as u8) as char).collect();
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(StringArray::from(vec![RUN])),
            Arc::new(Int32Array::from(vec![0])),
            Arc::new(Int64Array::from(vec![1])),
            Arc::new(Int64Array::from(vec![step])),
            Arc::new(Float64Array::from(vec![1.0])),
            Arc::new(StringArray::from(vec![blob])),
        ],
    )
    .unwrap();
    storage.write_part(RUN, 0, 1, &[batch], step, step).await.unwrap();
}
