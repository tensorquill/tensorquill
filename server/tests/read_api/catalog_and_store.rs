//! Lane AN-2 round two, the seam with the catalog (lane AN-1): the read API answered by the catalog once
//! it is level, and from the store while it is off, with the same bodies; a run stored while the server
//! runs comes into the listing; a first page of runs from a level catalog makes no store request;
//! `--catalog PATH` naming a folder or another program's file stops the server and leaves it as it was.

use std::fmt;
use std::net::SocketAddr;
use std::path::Path as FsPath;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::support::{Counting, Counts};
use arrow::datatypes::{DataType, Field, Schema};
use futures::future::BoxFuture;
use futures::stream::BoxStream;
use object_store::local::LocalFileSystem;
use object_store::path::Path;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore, PutMultipartOptions,
    PutOptions, PutPayload, PutResult,
};
use serde_json::{json, Value};
use tensorquill_server::catalog::{self, Catalog, CatalogConfig, CatalogSetting, CatalogStart, CatalogState};
use tensorquill_server::http::{self, Api, HttpConfig};
use tensorquill_server::read::CatalogIndex;
use tensorquill_server::storage::Storage;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

fn put(dir: &FsPath, relative: &str, document: &Value) {
    let path = dir.join(relative);
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, serde_json::to_vec_pretty(document).unwrap()).unwrap();
}

/// A store of two runs as a server leaves one: `run.json`, `watchdog.json`, each rank's `incidents.json`
/// (two entries of one kind, so a kind counts once) and a part.
async fn two_runs(dir: &FsPath, storage: &Storage) {
    std::fs::write(dir.join("store.json"), br#"{"store_id": "0123abcd"}"#).unwrap();
    for (run, written, project) in [("run-a", 2000, "p"), ("run-b", 1000, "q")] {
        put(
            dir,
            &format!("runs/{run}/run.json"),
            &json!({"run_id": run, "project": project, "name": "the name", "run_id_source": "given"}),
        );
        put(
            dir,
            &format!("runs/{run}/watchdog.json"),
            &json!({
            "schema_version": 1, "run_id": run, "written_at_ms": written, "summary": "active", "world_size": 2,
            "ranks": [{"rank": 0, "state": "active", "severity": null, "attempt": 1, "last_step": 9, "host": "node-1"},
                      {"rank": 1, "state": "silent", "severity": "warning", "attempt": 1, "last_step": 7, "ended": {"state": "closed", "outcome": "raised", "exception": "x"}}]}),
        );
        for rank in 0..2 {
            put(
                dir,
                &format!("runs/{run}/rank={rank}/incidents.json"),
                &json!({
                "schema_version": 1, "run_id": run, "rank": rank, "attempt": 1, "last_step": 5 + rank, "steps": 6, "rebuilds": 0,
                "incidents": [{"kind": "non_finite", "class": "invariant", "step": 3 + rank}, {"kind": "non_finite", "class": "invariant", "step": 8},
                              {"kind": "loss_spike", "step": 4}],
                "kind_checks": {"non_finite": {"value": "checked", "records": 6}, "update_spike": {"value": "unavailable"}}}),
            );
            let schema = Arc::new(Schema::new(vec![
                Field::new("run_id", DataType::Utf8, false),
                Field::new("rank", DataType::Int32, false),
                Field::new("attempt", DataType::Int64, false),
                Field::new("step", DataType::Int64, false),
            ]));
            let rows: String = (0..10)
                .map(|step| format!("{{\"run_id\": \"{run}\", \"rank\": {rank}, \"attempt\": 1, \"step\": {step}}}\n"))
                .collect();
            let batch = arrow::json::ReaderBuilder::new(schema)
                .build(std::io::Cursor::new(rows))
                .unwrap()
                .next()
                .unwrap()
                .unwrap();
            storage.write_part(run, rank, 1, &[batch], 0, 9).await.unwrap();
        }
    }
}

async fn level(catalog: &Catalog) {
    let deadline = Instant::now() + Duration::from_secs(30);
    while catalog.status().state != CatalogState::Ready {
        assert!(
            Instant::now() < deadline,
            "the catalog was not level within 30 s: {:?}",
            catalog.status()
        );
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

fn config() -> HttpConfig {
    HttpConfig {
        store_id: Some("0123abcd".into()),
        protocol: 5,
        ..HttpConfig::default()
    }
}

async fn listen(api: Api) -> SocketAddr {
    let listener = http::bind("127.0.0.1:0".parse().unwrap()).unwrap();
    let address = listener.local_addr().unwrap();
    std::mem::forget(http::start(listener, Arc::new(api)).unwrap());
    address
}

async fn get(address: SocketAddr, path: &str) -> (u16, Value) {
    let mut stream = tokio::net::TcpStream::connect(address).await.unwrap();
    stream
        .write_all(format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n").as_bytes())
        .await
        .unwrap();
    let mut answer = Vec::new();
    stream.read_to_end(&mut answer).await.unwrap();
    let answer = String::from_utf8(answer).unwrap();
    let (head, body) = answer.split_once("\r\n\r\n").unwrap();
    let status = head.split(' ').nth(1).unwrap().parse().unwrap();
    (
        status,
        serde_json::from_str(body).unwrap_or(Value::String(body.to_string())),
    )
}

const PATHS: [&str; 8] = [
    "/v1/runs",
    "/v1/runs?limit=1",
    "/v1/runs?project=q",
    "/v1/runs/run-a",
    "/v1/runs/run-a/ranks",
    "/v1/runs/run-a/ranks?limit=1",
    "/v1/runs/run-b/ranks/1/report",
    "/v1/runs/run-a/incidents",
];

#[tokio::test(flavor = "multi_thread")]
async fn only_run_detail_groups_the_listed_reports_by_thresholds_on_both_read_paths() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("store");
    put(&root, "store.json", &json!({"store_id": "0123abcd"}));
    for (rank, thresholds) in [
        (2, json!({"spike_sustain": 3, "starve_ratio": 0.4})),
        (3, json!({"spike_sustain": 3, "starve_ratio": 0.5})),
        (6, json!({"spike_sustain": "3"})),
        (7, json!({"spike_sustain": 2})),
        (8, json!({"starve_ratio": 0.4})),
        (9, json!(["invalid"])),
        (
            11,
            json!({"spike_sustain": 3, "below_precision": "shown", "overload_threshold": 0.35,
            "drift_tolerance": 1e-6, "starve_window": 50, "starve_ratio": 0.1, "update_window": 100,
            "throttle_reported": ["sw_thermal", "hw_thermal", "hw_slowdown", "hw_power_brake"]}),
        ),
        (12, json!({"spike_sustain": 3, "throttle_reported": vec!["x"; 10_000]})),
        (13, json!({"spike_sustain": 3, "other": {"nested": vec![0; 10_000]}})),
        // A floating window is unlisted to the SDK. Shares preserve their JSON number type.
        (14, json!({"spike_sustain": 3, "starve_window": 20})),
        (15, json!({"spike_sustain": 3, "starve_window": 20.0})),
        (16, json!({"spike_sustain": 3, "starve_ratio": 1})),
        (17, json!({"spike_sustain": 3, "starve_ratio": 1.0})),
    ] {
        put(
            &root,
            &format!("runs/r/rank={rank}/incidents.json"),
            &json!({"rank": rank, "run_id": "r", "attempt": 1, "last_step": 5, "incidents": [], "thresholds": thresholds}),
        );
    }
    // Write the original number tokens. A JSON value built in the test could already
    // have rounded the neighbouring integers beyond u64::MAX or below i64::MIN.
    for (rank, ratio) in [
        (18, "18446744073709551615"),
        (19, "18446744073709551616"),
        (20, "18446744073709551617"),
        (21, "-9223372036854775809"),
        (22, "-9223372036854775810"),
        (23, "1e19"),
    ] {
        let path = root.join(format!("runs/r/rank={rank}/incidents.json"));
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let body = format!(
            r#"{{"rank":{rank},"run_id":"r","attempt":1,"last_step":5,"incidents":[],"thresholds":{{"spike_sustain":3,"starve_ratio":{ratio}}}}}"#
        );
        std::fs::write(path, body).unwrap();
    }
    // Change both key order and number representation without changing either value.
    let reversed = root.join("runs/r/rank=5/incidents.json");
    std::fs::create_dir_all(reversed.parent().unwrap()).unwrap();
    std::fs::write(
        reversed,
        br#"{"rank":5,"run_id":"r","attempt":1,"last_step":5,"incidents":[],"thresholds":{"starve_ratio":0.4,"spike_sustain":3.0}}"#,
    )
    .unwrap();
    put(
        &root,
        "runs/r/rank=10/incidents.json",
        &json!({"rank": 10, "run_id": "r", "attempt": 1, "last_step": 5, "incidents": []}),
    );
    let store: Arc<dyn ObjectStore> = Arc::new(LocalFileSystem::new_with_prefix(&root).unwrap());
    let settings = CatalogConfig {
        setting: CatalogSetting::Path(dir.path().join("catalog.sqlite3")),
        ..CatalogConfig::default()
    };
    let (_events, inbox) = catalog::channel(settings.queue);
    let storage = Storage::new(store.clone(), "".into());
    let CatalogStart::On(catalog) = Catalog::start(&settings, inbox, storage, "0123abcd", Some(&root))
        .await
        .unwrap()
    else {
        panic!("the catalog is off")
    };
    level(&catalog).await;
    let plain = listen(Api::new(config(), store.clone(), "".into())).await;
    let indexed =
        listen(Api::new(config(), store, "".into()).with_index(Arc::new(CatalogIndex::new(catalog.reader())))).await;
    for address in [plain, indexed] {
        let (code, detail) = get(address, "/v1/runs/r").await;
        assert_eq!(code, 200);
        let groups: Vec<_> = detail["ranks"]
            .as_array()
            .unwrap()
            .iter()
            .map(|rank| rank["report"].get("threshold_group").cloned())
            .collect();
        assert_eq!(
            json!(groups),
            json!([
                2, 3, 2, null, null, null, null, null, 11, null, null, 14, 15, 16, 17, 18, null, null, null, null, 23
            ])
        );
        assert!(groups.iter().all(Option::is_some));
        assert!(!detail.to_string().contains("starve_ratio"));
        let (code, page) = get(address, "/v1/runs/r/ranks?limit=1").await;
        assert_eq!(code, 200);
        assert!(page["ranks"][0]["report"].get("threshold_group").is_none());
    }
    catalog.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn run_detail_preserves_wide_manifest_integers() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("store");
    std::fs::create_dir_all(root.join("runs/r")).unwrap();
    std::fs::write(root.join("store.json"), br#"{"store_id":"0123abcd"}"#).unwrap();
    // Compare the wire text. Reading either side through serde_json::Value would round both seeds.
    let manifest = r#"{"run_id":"r","config":{"seed":0,"password":"hidden","seed":170141183460469231731687303715884105759},
        "future_context":{"values":[170141183460469231731687303715884105760,-170141183460469231731687303715884105759],"rate":1E+2}}"#;
    std::fs::write(root.join("runs/r/run.json"), manifest).unwrap();
    let store: Arc<dyn ObjectStore> = Arc::new(LocalFileSystem::new_with_prefix(&root).unwrap());
    let settings = CatalogConfig {
        setting: CatalogSetting::Path(dir.path().join("catalog.sqlite3")),
        ..CatalogConfig::default()
    };
    let (_events, inbox) = catalog::channel(settings.queue);
    let storage = Storage::new(store.clone(), "".into());
    let CatalogStart::On(catalog) = Catalog::start(&settings, inbox, storage, "0123abcd", Some(&root))
        .await
        .unwrap()
    else {
        panic!("the catalog is off")
    };
    level(&catalog).await;
    let plain = listen(Api::new(config(), store.clone(), "".into())).await;
    let indexed =
        listen(Api::new(config(), store, "".into()).with_index(Arc::new(CatalogIndex::new(catalog.reader())))).await;
    let direct = text_of(plain, "/v1/runs/r").await;
    let cached = text_of(indexed, "/v1/runs/r").await;
    catalog.stop().await;
    assert_eq!(direct, cached);
    let expected = concat!(
        r#""config":{"seed":170141183460469231731687303715884105759,"password":{"_tq_redacted":"redacted_credential"}},"#,
        r#""future_context":{"values":[170141183460469231731687303715884105760,-170141183460469231731687303715884105759],"rate":100.0}"#
    );
    assert!(direct.contains(expected), "{direct}");
    assert!(!direct.contains("hidden"));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_legacy_manifest_is_scrubbed_on_both_http_read_paths() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("store");
    std::fs::create_dir_all(&root).unwrap();
    std::fs::write(root.join("store.json"), br#"{"store_id": "0123abcd"}"#).unwrap();
    let fixture: Value =
        serde_json::from_str(include_str!("../../../sdk/tests/fixtures/manifest_privacy.json")).unwrap();
    let original = fixture["input"].clone();
    put(&root, "runs/r/run.json", &original);
    let public = json!([
        "https://[::1]:8080/a",
        "s3://127.0.0.1./a",
        "https://auth:443/data",
        "https://api-key.com:2345/path",
        "s3://bücher.example/data",
        "s3://123/train",
        "ws://127.0.0.1./train",
        "https://example.org/file:443/https:/train",
        "https://example.org/source:/home/team",
        "https://example.org/train:",
        "max_tokens=1024",
        "tokenTypeIDs=1",
        "password: "
    ]);
    put(
        &root,
        "runs/s/run.json",
        &json!({
            "run_id": "s", "project": ["/home/hidden"], "name": {"nested": "file \t://hidden"},
            "tags": ["src:\\\\server\\hidden", {"label": "public;//host/hidden"}, ["--set=accessKey=hidden"]],
            "config": {
                "urls": ["s3://%FF/hidden", "gs://bad%zz/hidden", "s3://bad%7Chost/hidden", "https://127.1/hidden"],
                "numeric": ["ftp://0x7f000001/hidden", "https://１２７.０.０.１/hidden", "ws://123/hidden"],
                "gap": "https://a/public src:ws//hidden https://b/public",
                "quoted": ["“//host/hidden”", "‘/home/hidden’", "public|C:\\hidden"],
                "local": ["src:C:\\hidden", "C:\\hidden", "https://host/train src:/home/hidden"],
                "nested": [
                    "--source https://public/train/file://corp/share/hidden", "https://public/train,https://corp/hidden",
                    "https://public/train:ws//corp/hidden", "https://public/train,https ://corp/hidden",
                    "--data https://public/train,custom://corp/hidden", "https://a/a@b https://b/train,file://corp/hidden"
                ],
                "format": "s3://repo%E2%80%8B/hidden",
                "discarded": [
                    "https://file:hidden@host/train", "https://host/train?next=file://corp/hidden",
                    "https://host/train;file://corp/hidden"
                ],
                "encoded": ["s3://host%E2%84%80/hidden", r#"{\"API_KEY\": \"hidden\"}"#, "file//host/hidden"],
                "userinfo": ["https://u;hidden@host/train", "https://u:hidden@host/train;params"],
                "public": public, "path": "https://host/api-key:hidden",
                "mixed": ["https://[bad https://host/a@b", "<redacted:credential> https://host/train?sig=hidden"]
            }
        }),
    );
    put(
        &root,
        "runs/t/run.json",
        &json!({"run_id": "t", "omissions_and_redactions": {"counts": {}}}),
    );
    put(
        &root,
        "runs/u/run.json",
        &json!({"run_id": "u", "run_id_source": "Bearer hidden"}),
    );
    let store: Arc<dyn ObjectStore> = Arc::new(LocalFileSystem::new_with_prefix(&root).unwrap());
    let settings = CatalogConfig {
        setting: CatalogSetting::Path(dir.path().join("catalog.sqlite3")),
        ..CatalogConfig::default()
    };
    let (_events, inbox) = catalog::channel(settings.queue);
    let storage = Storage::new(store.clone(), "".into());
    let CatalogStart::On(catalog) = Catalog::start(&settings, inbox, storage, "0123abcd", Some(&root))
        .await
        .unwrap()
    else {
        panic!("the catalog is off")
    };
    level(&catalog).await;
    let plain = listen(Api::new(config(), store.clone(), "".into())).await;
    let indexed =
        listen(Api::new(config(), store, "".into()).with_index(Arc::new(CatalogIndex::new(catalog.reader())))).await;
    for address in [plain, indexed] {
        let (status, detail) = get(address, "/v1/runs/t").await;
        assert_eq!(status, 200);
        assert_eq!(detail["manifest"], json!({"run_id": "t"}));
        let (status, detail) = get(address, "/v1/runs/u").await;
        assert_eq!(status, 200);
        assert_eq!(detail["run_id_source"], "<redacted:credential>");
        assert_eq!(
            detail["manifest"],
            json!({"run_id":"u","run_id_source":"<redacted:credential>",
                "omissions_and_redactions":{"counts":{"redacted_credential":1}}})
        );
        let (status, detail) = get(address, "/v1/runs/s").await;
        assert_eq!(status, 200);
        let path = json!({"_tq_redacted": "redacted_private_path"});
        let bad = json!({"_tq_redacted": "redacted_unparseable_uri"});
        assert_eq!(
            detail["manifest"],
            json!({
                "run_id": "s", "project": [path], "name": {"nested": path},
                "tags": ["<redacted:private_path>", {"label": path}, [{"_tq_redacted": "redacted_credential"}]],
                "config": {
                    "urls": [bad, bad, bad, bad],
                    "numeric": [bad, bad, bad],
                    "gap": bad,
                    "quoted": [path, path, path],
                    "local": [path, path, path],
                    "nested": [path, bad, bad, bad, "--data <redacted:unparseable_uri>", path],
                    "format": bad,
                    "discarded": ["https://host/train", "https://host/train", "https://host/train"],
                    "encoded": [bad, {"_tq_redacted": "redacted_credential"}, path],
                    "userinfo": ["https://host/train", "https://host/train"],
                    "public": public, "path": {"_tq_redacted": "redacted_credential"},
                    "mixed": ["<redacted:unparseable_uri> <redacted:credential>", "<redacted:credential> https://host/train"]
                },
                "omissions_and_redactions": {"counts": {
                    "redacted_private_path": 13, "redacted_credential": 6,
                    "redacted_unparseable_uri": 14, "redacted_signed_url": 4
                }}
            })
        );
        let (status, page) = get(address, "/v1/runs").await;
        assert_eq!(status, 200);
        let (status, detail) = get(address, "/v1/runs/r").await;
        assert_eq!(status, 200);
        for run in [&page["runs"][0], &detail] {
            assert_eq!(run["run_id"], "r");
            assert_eq!(run["name"], "https://Host/train");
            assert_eq!(run["project"], "redacted");
            assert!(!run.to_string().contains("hidden"));
        }
        assert_eq!(detail["manifest"], fixture["expected"]);
    }
    catalog.stop().await;
    let saved = std::fs::read(root.join("runs/r/run.json")).unwrap();
    assert_eq!(serde_json::from_slice::<Value>(&saved).unwrap(), original);
}

/// The same store read with the catalog level, and with no catalog: the same bodies, compared as JSON
/// values (a document the catalog holds comes back with its keys sorted; the store's keeps its order).
/// Then, with the catalog stopped (its state `off`), the catalog's own read API answers from the store,
/// the same again.
#[tokio::test(flavor = "multi_thread")]
async fn the_catalog_and_the_store_give_the_same_bodies() {
    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("store");
    std::fs::create_dir_all(&store_dir).unwrap();
    let store: Arc<dyn ObjectStore> = Arc::new(LocalFileSystem::new_with_prefix(&store_dir).unwrap());
    let storage = Storage::new(store.clone(), "".into());
    two_runs(&store_dir, &storage).await;
    let settings = CatalogConfig {
        setting: CatalogSetting::Path(dir.path().join("catalog.sqlite3")),
        ..CatalogConfig::default()
    };
    let (_events, inbox) = catalog::channel(settings.queue);
    let CatalogStart::On(catalog) = Catalog::start(&settings, inbox, storage.clone(), "0123abcd", Some(&store_dir))
        .await
        .unwrap()
    else {
        panic!("the catalog is off")
    };
    level(&catalog).await;
    let indexed =
        listen(Api::new(config(), store.clone(), "".into()).with_index(Arc::new(CatalogIndex::new(catalog.reader()))))
            .await;
    let plain = listen(Api::new(config(), store.clone(), "".into())).await;
    for path in PATHS {
        let (from_catalog, from_store) = (get(indexed, path).await, get(plain, path).await);
        assert_eq!(from_catalog.0, 200, "{path}: {}", from_catalog.1);
        assert_eq!(from_catalog, from_store, "{path}");
    }
    let (_, status) = get(indexed, "/v1/status").await;
    assert_eq!(status["catalog"]["state"], "ready");
    let reader = catalog.reader();
    catalog.stop().await;
    let stopped =
        listen(Api::new(config(), store.clone(), "".into()).with_index(Arc::new(CatalogIndex::new(reader)))).await;
    for path in PATHS {
        assert_eq!(
            get(stopped, path).await,
            get(plain, path).await,
            "{path}, the catalog off"
        );
    }
    assert_eq!(get(stopped, "/v1/status").await.1["catalog"]["state"], "off");
}

/// A first page of runs from a level catalog makes no request of the store at all; with no catalog it
/// lists the store. A run stored while the server runs comes into the catalog's listing.
#[tokio::test(flavor = "multi_thread")]
async fn a_first_page_from_a_level_catalog_asks_nothing_of_the_store_and_a_new_run_comes_in() {
    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("store");
    std::fs::create_dir_all(&store_dir).unwrap();
    let local: Arc<dyn ObjectStore> = Arc::new(LocalFileSystem::new_with_prefix(&store_dir).unwrap());
    let counts = Arc::new(Counts::default());
    let store: Arc<dyn ObjectStore> = Arc::new(Counting {
        inner: local.clone(),
        counts: counts.clone(),
    });
    two_runs(&store_dir, &Storage::new(local.clone(), "".into())).await;
    let settings = CatalogConfig {
        setting: CatalogSetting::Path(dir.path().join("catalog.sqlite3")),
        ..CatalogConfig::default()
    };
    let (events, inbox) = catalog::channel(settings.queue);
    let writing = Storage::new(local.clone(), "".into()).with_events(events);
    let CatalogStart::On(catalog) = Catalog::start(
        &settings,
        inbox,
        Storage::new(local.clone(), "".into()),
        "0123abcd",
        Some(&store_dir),
    )
    .await
    .unwrap() else {
        panic!("the catalog is off")
    };
    level(&catalog).await;
    let indexed =
        listen(Api::new(config(), store.clone(), "".into()).with_index(Arc::new(CatalogIndex::new(catalog.reader()))))
            .await;
    let plain = listen(Api::new(config(), store.clone(), "".into())).await;
    let before = (counts.lists.load(Ordering::SeqCst), counts.gets.load(Ordering::SeqCst));
    let (status, page) = get(indexed, "/v1/runs").await;
    assert_eq!(status, 200);
    assert_eq!(page["runs"].as_array().unwrap().len(), 2);
    assert_eq!(
        (counts.lists.load(Ordering::SeqCst), counts.gets.load(Ordering::SeqCst)),
        before,
        "the catalog's page asked the store"
    );
    get(plain, "/v1/runs").await;
    assert!(
        counts.lists.load(Ordering::SeqCst) > before.0,
        "the store path lists the store"
    );
    // A run stored now, through a storage that offers its events, as the server's ingest stores one.
    writing
        .write_manifest("run-c", &serde_json::json!({"run_id": "run-c", "project": "p"}))
        .await
        .unwrap();
    writing
        .write_status(
            "run-c",
            &serde_json::json!({"run_id": "run-c", "written_at_ms": 3000, "summary": "active", "ranks": []}),
        )
        .await
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        let (_, page) = get(indexed, "/v1/runs").await;
        let ids: Vec<Value> = page["runs"]
            .as_array()
            .unwrap()
            .iter()
            .map(|run| run["run_id"].clone())
            .collect();
        if ids.first() == Some(&json!("run-c")) {
            assert_eq!(ids, [json!("run-c"), json!("run-a"), json!("run-b")]);
            break;
        }
        assert!(
            Instant::now() < deadline,
            "run-c never came into the catalog's listing: {ids:?}"
        );
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    assert_eq!(counts.puts.load(Ordering::SeqCst), 0, "a read put an object");
    catalog.stop().await;
}

/// `--catalog PATH` naming a folder, or a file that is not one of TensorQuill's catalogs, stops the server
/// with a line that names it; the folder or file is left as it was, nothing new is made beside it (no
/// `.lock`), and the store is not written, not even its folder made (round 3, items 2 and 4).
#[test]
fn a_catalog_flag_naming_a_folder_or_a_foreign_file_stops_the_server_and_leaves_it() {
    let dir = tempfile::tempdir().unwrap();
    let folder = dir.path().join("a-folder");
    std::fs::create_dir_all(folder.join("inside")).unwrap();
    std::fs::write(folder.join("inside/kept.txt"), b"kept").unwrap();
    let foreign = dir.path().join("notes.txt");
    std::fs::write(&foreign, b"another program's file\n").unwrap();
    let entries = || {
        let mut names: Vec<_> = std::fs::read_dir(dir.path())
            .unwrap()
            .map(|entry| entry.unwrap().file_name())
            .collect();
        names.sort();
        names
    };
    let before = entries();
    for named in [&folder, &foreign] {
        let state_home = tempfile::tempdir().unwrap();
        let output = std::process::Command::new(env!("CARGO_BIN_EXE_tensorquill-server"))
            .env("XDG_STATE_HOME", state_home.path())
            .args(["--listen", "127.0.0.1:0", "--store"])
            .arg(dir.path().join("store"))
            .arg("--catalog")
            .arg(named)
            .args(["--watchdog-seconds", "0"])
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(output.status.code(), Some(1), "{stderr}");
        assert!(stderr.contains(&*named.to_string_lossy()), "{stderr}");
        assert!(
            !String::from_utf8_lossy(&output.stdout).contains("listening on"),
            "the server started"
        );
        assert_eq!(entries(), before, "something was made beside {}", named.display());
        assert!(
            !dir.path().join("store").exists(),
            "the store was written before the refusal"
        );
        assert!(
            !stderr.contains("store ID"),
            "the store was read before the refusal: {stderr}"
        );
    }
    assert_eq!(std::fs::read(&foreign).unwrap(), b"another program's file\n");
    assert_eq!(std::fs::read(folder.join("inside/kept.txt")).unwrap(), b"kept");
    assert_eq!(std::fs::read_dir(&folder).unwrap().count(), 1);
}

/// Round 3, item 3: the catalog keeps each document's text in its own order, so the bodies it gives are
/// the bytes the store path gives, keys in their stored order, not sorted. The documents here are written
/// as text with their keys out of alphabetical order.
#[tokio::test(flavor = "multi_thread")]
async fn the_catalog_gives_the_store_paths_bytes_with_the_documents_keys_in_their_stored_order() {
    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("store");
    std::fs::create_dir_all(&store_dir).unwrap();
    std::fs::write(store_dir.join("store.json"), br#"{"store_id": "0123abcd"}"#).unwrap();
    let write = |relative: &str, text: &str| {
        let path = store_dir.join(relative);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, text).unwrap();
    };
    write(
        "runs/r/run.json",
        r#"{"run_id": "r", "zeta": 1, "project": "p", "alpha": {"z": 1, "a": 2}}"#,
    );
    write(
        "runs/r/watchdog.json",
        r#"{"written_at_ms": 5, "summary": "active", "run_id": "r", "ranks": [{"state": "active", "rank": 0, "last_step": 3}]}"#,
    );
    write(
        "runs/r/rank=0/incidents.json",
        r#"{"zeta": true, "attempt": 1, "last_step": 3, "incidents": [{"step": 2, "kind": "non_finite", "class": "invariant"}], "kind_checks": {"z": {"value": "checked"}, "a": {"value": "unavailable"}}}"#,
    );
    let local: Arc<dyn ObjectStore> = Arc::new(LocalFileSystem::new_with_prefix(&store_dir).unwrap());
    let settings = CatalogConfig {
        setting: CatalogSetting::Path(dir.path().join("catalog.sqlite3")),
        ..CatalogConfig::default()
    };
    let (_events, inbox) = catalog::channel(settings.queue);
    let CatalogStart::On(catalog) = Catalog::start(
        &settings,
        inbox,
        Storage::new(local.clone(), "".into()),
        "0123abcd",
        Some(&store_dir),
    )
    .await
    .unwrap() else {
        panic!("the catalog is off")
    };
    level(&catalog).await;
    let indexed =
        listen(Api::new(config(), local.clone(), "".into()).with_index(Arc::new(CatalogIndex::new(catalog.reader()))))
            .await;
    let plain = listen(Api::new(config(), local.clone(), "".into())).await;
    for path in [
        "/v1/runs/r/ranks/0/report",
        "/v1/runs/r/status",
        "/v1/runs/r",
        "/v1/runs/r/incidents",
        "/v1/runs",
    ] {
        let (from_catalog, from_store) = (text_of(indexed, path).await, text_of(plain, path).await);
        assert_eq!(from_catalog, from_store, "{path}");
    }
    let report = text_of(indexed, "/v1/runs/r/ranks/0/report").await;
    assert!(report.starts_with(r#"{"zeta":true,"attempt":1"#), "{report}");
    assert!(
        report.contains(r#"{"step":2,"kind":"non_finite","class":"invariant"}"#),
        "{report}"
    );
    let status = text_of(indexed, "/v1/runs/r/status").await;
    assert!(
        status.starts_with(r#"{"written_at_ms":5,"summary":"active""#),
        "{status}"
    );
    let run = text_of(indexed, "/v1/runs/r").await;
    assert!(
        run.contains(r#""manifest":{"run_id":"r","zeta":1,"project":"p","alpha":{"z":1,"a":2}}"#),
        "{run}"
    );
    catalog.stop().await;
}

/// A body as text.
async fn text_of(address: SocketAddr, path: &str) -> String {
    let mut stream = tokio::net::TcpStream::connect(address).await.unwrap();
    stream
        .write_all(format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n").as_bytes())
        .await
        .unwrap();
    let mut answer = Vec::new();
    stream.read_to_end(&mut answer).await.unwrap();
    let answer = String::from_utf8(answer).unwrap();
    let (head, body) = answer.split_once("\r\n\r\n").unwrap();
    assert!(head.starts_with("HTTP/1.1 200"), "{path}: {head}\n{body}");
    body.to_string()
}

/// A store whose reads of the runs wait for a gate to open: a catalog built over it stays `building` until then.
#[derive(Debug)]
struct Gated {
    prefix: &'static str,
    inner: Arc<dyn ObjectStore>,
    open: tokio::sync::watch::Receiver<bool>,
}

impl fmt::Display for Gated {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "Gated({})", self.inner)
    }
}

impl ObjectStore for Gated {
    fn put_opts<'life0, 'life1, 'async_trait>(
        &'life0 self,
        location: &'life1 Path,
        payload: PutPayload,
        opts: PutOptions,
    ) -> BoxFuture<'async_trait, object_store::Result<PutResult>>
    where
        'life0: 'async_trait,
        'life1: 'async_trait,
        Self: 'async_trait,
    {
        self.inner.put_opts(location, payload, opts)
    }

    fn put_multipart_opts<'life0, 'life1, 'async_trait>(
        &'life0 self,
        location: &'life1 Path,
        opts: PutMultipartOptions,
    ) -> BoxFuture<'async_trait, object_store::Result<Box<dyn MultipartUpload>>>
    where
        'life0: 'async_trait,
        'life1: 'async_trait,
        Self: 'async_trait,
    {
        self.inner.put_multipart_opts(location, opts)
    }

    fn get_opts<'life0, 'life1, 'async_trait>(
        &'life0 self,
        location: &'life1 Path,
        options: GetOptions,
    ) -> BoxFuture<'async_trait, object_store::Result<GetResult>>
    where
        'life0: 'async_trait,
        'life1: 'async_trait,
        Self: 'async_trait,
    {
        let mut open = self.open.clone();
        Box::pin(async move {
            if location.as_ref().starts_with(self.prefix) {
                let _ = open.wait_for(|open| *open).await;
            }
            self.inner.get_opts(location, options).await
        })
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, object_store::Result<Path>>,
    ) -> BoxStream<'static, object_store::Result<Path>> {
        self.inner.delete_stream(locations)
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        self.inner.list(prefix)
    }

    fn list_with_delimiter<'life0, 'life1, 'async_trait>(
        &'life0 self,
        prefix: Option<&'life1 Path>,
    ) -> BoxFuture<'async_trait, object_store::Result<ListResult>>
    where
        'life0: 'async_trait,
        'life1: 'async_trait,
        Self: 'async_trait,
    {
        self.inner.list_with_delimiter(prefix)
    }

    fn copy_opts<'life0, 'life1, 'life2, 'async_trait>(
        &'life0 self,
        from: &'life1 Path,
        to: &'life2 Path,
        options: CopyOptions,
    ) -> BoxFuture<'async_trait, object_store::Result<()>>
    where
        'life0: 'async_trait,
        'life1: 'async_trait,
        'life2: 'async_trait,
        Self: 'async_trait,
    {
        self.inner.copy_opts(from, to, options)
    }
}

/// While the catalog builds (its reads of the store held at a gate), the read API with the catalog answers
/// from the store, with the bodies the store path gives, and says `building`; once the gate opens and the
/// catalog is level, the catalog answers, with the same bodies.
#[tokio::test(flavor = "multi_thread")]
async fn while_the_catalog_builds_the_store_answers_with_the_same_bodies() {
    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("store");
    std::fs::create_dir_all(&store_dir).unwrap();
    let local: Arc<dyn ObjectStore> = Arc::new(LocalFileSystem::new_with_prefix(&store_dir).unwrap());
    two_runs(&store_dir, &Storage::new(local.clone(), "".into())).await;
    let (gate, open) = tokio::sync::watch::channel(false);
    let gated: Arc<dyn ObjectStore> = Arc::new(Gated {
        prefix: "runs/",
        inner: local.clone(),
        open,
    });
    let settings = CatalogConfig {
        setting: CatalogSetting::Path(dir.path().join("catalog.sqlite3")),
        ..CatalogConfig::default()
    };
    let (_events, inbox) = catalog::channel(settings.queue);
    let CatalogStart::On(catalog) = Catalog::start(
        &settings,
        inbox,
        Storage::new(gated, "".into()),
        "0123abcd",
        Some(&store_dir),
    )
    .await
    .unwrap() else {
        panic!("the catalog is off")
    };
    let deadline = Instant::now() + Duration::from_secs(10);
    while catalog.status().state != CatalogState::Building {
        assert!(
            Instant::now() < deadline,
            "the catalog never said building: {:?}",
            catalog.status()
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    let indexed =
        listen(Api::new(config(), local.clone(), "".into()).with_index(Arc::new(CatalogIndex::new(catalog.reader()))))
            .await;
    let plain = listen(Api::new(config(), local.clone(), "".into())).await;
    assert_eq!(get(indexed, "/v1/status").await.1["catalog"]["state"], "building");
    for path in PATHS {
        let (building, from_store) = (get(indexed, path).await, get(plain, path).await);
        assert_eq!(building.0, 200, "{path}: {}", building.1);
        assert_eq!(building, from_store, "{path}, while the catalog builds");
    }
    assert_eq!(
        catalog.status().state,
        CatalogState::Building,
        "the gate held the build"
    );
    gate.send(true).unwrap();
    level(&catalog).await;
    for path in PATHS {
        assert_eq!(
            get(indexed, path).await,
            get(plain, path).await,
            "{path}, the catalog level"
        );
    }
    catalog.stop().await;
}

/// A JSON parser that refuses an object naming a key twice.
struct Strict;

impl<'de> serde::Deserialize<'de> for Strict {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Visit;
        impl<'de> serde::de::Visitor<'de> for Visit {
            type Value = Strict;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("JSON")
            }
            fn visit_bool<E>(self, _: bool) -> Result<Strict, E> {
                Ok(Strict)
            }
            fn visit_i64<E>(self, _: i64) -> Result<Strict, E> {
                Ok(Strict)
            }
            fn visit_u64<E>(self, _: u64) -> Result<Strict, E> {
                Ok(Strict)
            }
            fn visit_f64<E>(self, _: f64) -> Result<Strict, E> {
                Ok(Strict)
            }
            fn visit_str<E>(self, _: &str) -> Result<Strict, E> {
                Ok(Strict)
            }
            fn visit_unit<E>(self) -> Result<Strict, E> {
                Ok(Strict)
            }
            fn visit_seq<A: serde::de::SeqAccess<'de>>(self, mut seq: A) -> Result<Strict, A::Error> {
                while seq.next_element::<Strict>()?.is_some() {}
                Ok(Strict)
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(self, mut map: A) -> Result<Strict, A::Error> {
                let mut seen = std::collections::HashSet::new();
                while let Some(key) = map.next_key::<String>()? {
                    if !seen.insert(key.clone()) {
                        return Err(serde::de::Error::custom(format!("the key {key:?} is written twice")));
                    }
                    map.next_value::<Strict>()?;
                }
                Ok(Strict)
            }
        }
        deserializer.deserialize_any(Visit)
    }
}

/// Item 5: no body of any route names a key twice, from the catalog or from the store.
#[tokio::test(flavor = "multi_thread")]
async fn no_body_of_any_route_names_a_key_twice() {
    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("store");
    std::fs::create_dir_all(&store_dir).unwrap();
    let local: Arc<dyn ObjectStore> = Arc::new(LocalFileSystem::new_with_prefix(&store_dir).unwrap());
    let storage = Storage::new(local.clone(), "".into());
    two_runs(&store_dir, &storage).await;
    let settings = CatalogConfig {
        setting: CatalogSetting::Path(dir.path().join("catalog.sqlite3")),
        ..CatalogConfig::default()
    };
    let (_events, inbox) = catalog::channel(settings.queue);
    let CatalogStart::On(catalog) = Catalog::start(&settings, inbox, storage.clone(), "0123abcd", Some(&store_dir))
        .await
        .unwrap()
    else {
        panic!("the catalog is off")
    };
    level(&catalog).await;
    let indexed =
        listen(Api::new(config(), local.clone(), "".into()).with_index(Arc::new(CatalogIndex::new(catalog.reader()))))
            .await;
    let plain = listen(Api::new(config(), local.clone(), "".into())).await;
    let routes = [
        "/v1/status",
        "/v1/runs",
        "/v1/runs?limit=1",
        "/v1/runs/run-a",
        "/v1/runs/run-a/ranks",
        "/v1/runs/run-a/ranks?limit=1",
        "/v1/runs/run-a/status",
        "/v1/runs/run-a/incidents",
        "/v1/runs/run-a/ranks/0/report",
        "/v1/runs/run-a/ranks/0/series?kind=grad_norm",
        "/v1/runs/run-a/ranks/0/rows?page_size=3",
        "/v1/runs/nope",
        "/v1/nothing",
        "/v1/runs?limit=0",
    ];
    for address in [indexed, plain] {
        for route in routes {
            let body = raw_body(address, route).await;
            if let Err(error) = serde_json::from_str::<Strict>(&body) {
                panic!("{route}: {error}: {body}");
            }
        }
    }
    catalog.stop().await;
}

/// A body as text, whatever its status.
async fn raw_body(address: SocketAddr, path: &str) -> String {
    let mut stream = tokio::net::TcpStream::connect(address).await.unwrap();
    stream
        .write_all(format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n").as_bytes())
        .await
        .unwrap();
    let mut answer = Vec::new();
    stream.read_to_end(&mut answer).await.unwrap();
    String::from_utf8(answer)
        .unwrap()
        .split_once("\r\n\r\n")
        .unwrap()
        .1
        .to_string()
}

/// Item 6: a run holding only a rank's `incidents.json` is listed the same by both paths, and a rank whose
/// folder holds only `attempts.json` is counted the same (not a rank of the run, by the catalog's tables).
#[tokio::test(flavor = "multi_thread")]
async fn a_run_of_one_report_and_a_rank_of_only_attempts_read_the_same_on_both_paths() {
    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("store");
    std::fs::create_dir_all(&store_dir).unwrap();
    std::fs::write(store_dir.join("store.json"), br#"{"store_id": "0123abcd"}"#).unwrap();
    put(
        &store_dir,
        "runs/only-report/rank=0/incidents.json",
        &json!({"attempt": 1, "last_step": 3, "incidents": []}),
    );
    put(
        &store_dir,
        "runs/only-report/rank=1/attempts.json",
        &json!({"schema_version": 1, "run_id": "only-report", "rank": 1, "attempts": [{"attempt": 1, "by": "claim", "first_seen_ms": 0}]}),
    );
    let local: Arc<dyn ObjectStore> = Arc::new(LocalFileSystem::new_with_prefix(&store_dir).unwrap());
    let settings = CatalogConfig {
        setting: CatalogSetting::Path(dir.path().join("catalog.sqlite3")),
        ..CatalogConfig::default()
    };
    let (_events, inbox) = catalog::channel(settings.queue);
    let CatalogStart::On(catalog) = Catalog::start(
        &settings,
        inbox,
        Storage::new(local.clone(), "".into()),
        "0123abcd",
        Some(&store_dir),
    )
    .await
    .unwrap() else {
        panic!("the catalog is off")
    };
    level(&catalog).await;
    let indexed =
        listen(Api::new(config(), local.clone(), "".into()).with_index(Arc::new(CatalogIndex::new(catalog.reader()))))
            .await;
    let plain = listen(Api::new(config(), local.clone(), "".into())).await;
    for path in ["/v1/runs", "/v1/runs/only-report", "/v1/runs/only-report/ranks"] {
        let (from_catalog, from_store) = (get(indexed, path).await, get(plain, path).await);
        assert_eq!(from_catalog.0, 200, "{path}: {}", from_catalog.1);
        assert_eq!(from_catalog, from_store, "{path}");
    }
    let (_, page) = get(indexed, "/v1/runs").await;
    assert_eq!(page["runs"][0]["run_id"], "only-report");
    assert_eq!(page["runs"][0]["ranks"], 1, "{page}");
    catalog.stop().await;
}

/// Round five, item 3: on an odd store the catalog and the store path still give the same bytes: a run
/// folder whose name ingest refuses is not a run; a document naming a key twice is read with the last one
/// standing (as Python's `json` reads it); a file directly under `runs/` is not a run (404, not 503).
#[tokio::test(flavor = "multi_thread")]
async fn odd_stores_give_the_same_bytes_on_both_paths() {
    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("store");
    std::fs::create_dir_all(&store_dir).unwrap();
    let local: Arc<dyn ObjectStore> = Arc::new(LocalFileSystem::new_with_prefix(&store_dir).unwrap());
    let storage = Storage::new(local.clone(), "".into());
    two_runs(&store_dir, &storage).await;
    let write = |relative: &str, text: &str| {
        let path = store_dir.join(relative);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, text).unwrap();
    };
    write(
        "runs/has space/watchdog.json",
        r#"{"written_at_ms": 9000, "summary": "active", "ranks": []}"#,
    );
    write(
        "runs/twice/watchdog.json",
        r#"{"written_at_ms": 8000, "summary": "active", "summary": "finished", "ranks": []}"#,
    );
    write("runs/stray", "a file, not a run");
    let settings = CatalogConfig {
        setting: CatalogSetting::Path(dir.path().join("catalog.sqlite3")),
        ..CatalogConfig::default()
    };
    let (_events, inbox) = catalog::channel(settings.queue);
    let CatalogStart::On(catalog) = Catalog::start(&settings, inbox, storage.clone(), "0123abcd", Some(&store_dir))
        .await
        .unwrap()
    else {
        panic!("the catalog is off")
    };
    level(&catalog).await;
    let indexed =
        listen(Api::new(config(), local.clone(), "".into()).with_index(Arc::new(CatalogIndex::new(catalog.reader()))))
            .await;
    let plain = listen(Api::new(config(), local.clone(), "".into())).await;
    for path in [
        "/v1/runs",
        "/v1/runs?state=finished",
        "/v1/runs?state=active",
        "/v1/runs/twice",
        "/v1/runs/has%20space",
        "/v1/runs/stray",
        "/v1/runs/stray/ranks",
        "/v1/runs/stray/incidents",
        "/v1/runs/stray/status",
    ] {
        let (from_catalog, from_store) = (raw_status_body(indexed, path).await, raw_status_body(plain, path).await);
        assert_eq!(from_catalog, from_store, "{path}");
    }
    let (_, page) = get(plain, "/v1/runs").await;
    let ids: Vec<Value> = page["runs"]
        .as_array()
        .unwrap()
        .iter()
        .map(|run| run["run_id"].clone())
        .collect();
    assert_eq!(ids, [json!("twice"), json!("run-a"), json!("run-b")], "{page}");
    assert_eq!(
        page["runs"][0]["state"], "finished",
        "the last of a key named twice stands"
    );
    for path in [
        "/v1/runs/stray",
        "/v1/runs/stray/ranks",
        "/v1/runs/stray/incidents",
        "/v1/runs/stray/status",
        "/v1/runs/has%20space",
    ] {
        let (status, body) = get(plain, path).await;
        assert_eq!(
            (status, body["error"]["code"].clone()),
            (404, json!("run_not_found")),
            "{path}: {body}"
        );
    }
    catalog.stop().await;
}

/// What only a store edited by hand holds gives the same bytes on both paths: a status entry with no rank or one that
/// names a rank a second time, the folder of a rank no run can have, whether its status names the rank or not, a
/// Parquet object whose name gives no range, an empty run folder. Until Dec 22, 2026 the catalog counted each of the
/// first three, and answered `200` for the last where the store answers `404`.
#[tokio::test(flavor = "multi_thread")]
async fn a_store_edited_by_hand_gives_the_same_bytes_on_both_paths() {
    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("store");
    std::fs::create_dir_all(&store_dir).unwrap();
    std::fs::write(store_dir.join("store.json"), br#"{"store_id": "0123abcd"}"#).unwrap();
    let status = |run: &str, ranks: Value| {
        put(
            &store_dir,
            &format!("runs/{run}/watchdog.json"),
            &json!({"written_at_ms": 5, "summary": "finished", "ranks": ranks}),
        );
    };
    let object = |relative: &str| {
        let path = store_dir.join(relative);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, b"").unwrap();
    };
    status("no-rank", json!([{"rank": 0, "last_step": 5}, {"last_step": 99}]));
    status(
        "rank-twice",
        json!([{"rank": 0, "last_step": 99}, {"rank": 0, "last_step": 5}]),
    );
    status("ranks-no-run-has", json!([{"rank": 0, "last_step": 5}]));
    status(
        "ranks-named",
        json!([{"rank": -1, "last_step": 99}, {"rank": 0, "last_step": 5}, {"rank": 100_000, "last_step": 99}]),
    );
    for run in ["ranks-no-run-has", "ranks-named"] {
        for rank in [-1, 100_000] {
            put(
                &store_dir,
                &format!("runs/{run}/rank={rank}/incidents.json"),
                &json!({"attempt": 1, "last_step": 9, "incidents": [{"kind": "non_finite", "class": "critical", "step": 1}]}),
            );
        }
    }
    status("no-range", json!([]));
    object("runs/no-range/rank=3/attempt=1/part-x.parquet");
    object("runs/no-range/rank=4/attempt=1/scalars-1.parquet");
    status("ledger", json!([]));
    object("runs/ledger/rank=1/attempt=0/ledger/part-1-1.parquet");
    object("runs/ledger/rank=2/attempt=0/ledger/scalars-1-1.parquet");
    status("parts", json!([]));
    object("runs/parts/rank=1/attempt=0/part-1-1.parquet");
    object("runs/parts/rank=2/attempt=0/scalars-1-1.parquet");
    object("runs/parts/rank=3/part-1-1.parquet");
    std::fs::create_dir_all(store_dir.join("runs/empty")).unwrap();
    let local: Arc<dyn ObjectStore> = Arc::new(LocalFileSystem::new_with_prefix(&store_dir).unwrap());
    let settings = CatalogConfig {
        setting: CatalogSetting::Path(dir.path().join("catalog.sqlite3")),
        ..CatalogConfig::default()
    };
    let (_events, inbox) = catalog::channel(settings.queue);
    let storage = Storage::new(local.clone(), "".into());
    let CatalogStart::On(catalog) = Catalog::start(&settings, inbox, storage, "0123abcd", Some(&store_dir))
        .await
        .unwrap()
    else {
        panic!("the catalog is off")
    };
    level(&catalog).await;
    let indexed =
        listen(Api::new(config(), local.clone(), "".into()).with_index(Arc::new(CatalogIndex::new(catalog.reader()))))
            .await;
    let plain = listen(Api::new(config(), local.clone(), "".into())).await;
    let mut differ = Vec::new();
    for run in [
        "no-rank",
        "rank-twice",
        "ranks-no-run-has",
        "ranks-named",
        "no-range",
        "ledger",
        "parts",
        "empty",
    ] {
        for path in ["", "/ranks", "/incidents"].map(|below| format!("/v1/runs/{run}{below}")) {
            let (from_catalog, from_store) = (
                raw_status_body(indexed, &path).await,
                raw_status_body(plain, &path).await,
            );
            if from_catalog != from_store {
                differ.push(format!("{path}: catalog {from_catalog:?}, store {from_store:?}"));
            }
        }
    }
    let (from_catalog, from_store) = (get(indexed, "/v1/runs").await, get(plain, "/v1/runs").await);
    catalog.stop().await;
    assert!(differ.is_empty(), "{differ:#?}");
    assert_eq!(from_catalog, from_store);
    let brief: Vec<Value> = from_store.1["runs"]
        .as_array()
        .unwrap()
        .iter()
        .map(|run| json!([run["run_id"], run["ranks"], run["last_step"], run["incidents"]]))
        .collect();
    assert_eq!(
        json!(brief),
        json!([
            ["ledger", 0, null, {}],
            ["no-range", 0, null, {}],
            ["no-rank", 1, 5, {}],
            ["parts", 3, null, {}],
            ["rank-twice", 1, 5, {}],
            ["ranks-named", 1, 5, {}],
            ["ranks-no-run-has", 1, 5, {}],
            ["empty", 0, null, {}],
        ])
    );
}

/// Round six, item 10: what a store holds that cannot be read as what a route needs gives the same bytes
/// on both paths, and never a 500: a truncated watchdog.json, a broken incidents.json, a part that is not
/// Parquet, a part and a run folder that are symbolic links.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread")]
async fn unreadable_store_content_gives_the_same_bytes_on_both_paths_and_no_500() {
    use std::os::unix::fs::PermissionsExt;
    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("store");
    std::fs::create_dir_all(&store_dir).unwrap();
    let local: Arc<dyn ObjectStore> = Arc::new(LocalFileSystem::new_with_prefix(&store_dir).unwrap());
    let storage = Storage::new(local.clone(), "".into());
    two_runs(&store_dir, &storage).await;
    let write = |relative: &str, text: &str| {
        let path = store_dir.join(relative);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, text).unwrap();
    };
    write("runs/broken/watchdog.json", r#"{"written_at_ms": 5, "summary": "act"#);
    write(
        "runs/broken/rank=0/incidents.json",
        r#"{"attempt": 1, "last_step": 9, "incidents": ["#,
    );
    write(
        "runs/broken/rank=0/attempt=1/part-00000000-00000001.parquet",
        "not parquet",
    );
    // Bad only under a key a summary passes over, and a report of the wrong shape.
    std::fs::create_dir_all(store_dir.join("runs/skipped/rank=0")).unwrap();
    std::fs::write(
        store_dir.join("runs/skipped/watchdog.json"),
        b"{\"written_at_ms\": 7, \"summary\": \"active\", \"other\": \"\xff\", \"ranks\": []}".as_slice(),
    )
    .unwrap();
    write(
        "runs/skipped/rank=0/incidents.json",
        r#"{"attempt": 1, "last_step": 1, "far": 1e999, "incidents": []}"#,
    );
    write(
        "runs/shape/watchdog.json",
        r#"{"written_at_ms": 8, "summary": "active", "ranks": [{"rank": 0}]}"#,
    );
    // Round seven, finding 8: integers written as floats read as none on both paths, and a run whose status the
    // store refuses is left out of the listing on both.
    write(
        "runs/floaty/watchdog.json",
        r#"{"written_at_ms": 1E5, "summary": "active", "ranks": [{"rank": 0, "last_step": 9.0}]}"#,
    );
    write(
        "runs/denied/watchdog.json",
        r#"{"written_at_ms": 9, "summary": "active", "ranks": []}"#,
    );
    std::fs::set_permissions(
        store_dir.join("runs/denied/watchdog.json"),
        std::fs::Permissions::from_mode(0o000),
    )
    .unwrap();
    write("runs/shape/rank=0/incidents.json", "[]");
    // A part and a run folder that are links to run-a's.
    let source = std::fs::read_dir(store_dir.join("runs/run-a/rank=0/attempt=1"))
        .unwrap()
        .flatten()
        .find(|entry| entry.file_name().to_string_lossy().starts_with("part-"))
        .unwrap()
        .path();
    let linked_part = store_dir.join("runs/linkpart/rank=0/attempt=1");
    std::fs::create_dir_all(&linked_part).unwrap();
    std::os::unix::fs::symlink(&source, linked_part.join(source.file_name().unwrap())).unwrap();
    write(
        "runs/linkpart/watchdog.json",
        r#"{"written_at_ms": 6, "summary": "active", "ranks": [{"rank": 0}]}"#,
    );
    std::os::unix::fs::symlink(store_dir.join("runs/run-a"), store_dir.join("runs/linked")).unwrap();
    let attempt = store_dir.join("runs/ledger/rank=0/attempt=1");
    let ledger = attempt.join("ledger");
    std::fs::create_dir_all(&ledger).unwrap();
    std::fs::copy(&source, attempt.join(source.file_name().unwrap())).unwrap();
    std::fs::set_permissions(&ledger, std::fs::Permissions::from_mode(0o000)).unwrap();
    let settings = CatalogConfig {
        setting: CatalogSetting::Path(dir.path().join("catalog.sqlite3")),
        ..CatalogConfig::default()
    };
    let (_events, inbox) = catalog::channel(settings.queue);
    let CatalogStart::On(catalog) = Catalog::start(&settings, inbox, storage.clone(), "0123abcd", Some(&store_dir))
        .await
        .unwrap()
    else {
        panic!("the catalog is off")
    };
    level(&catalog).await;
    let indexed =
        listen(Api::new(config(), local.clone(), "".into()).with_index(Arc::new(CatalogIndex::new(catalog.reader()))))
            .await;
    let plain = listen(Api::new(config(), local.clone(), "".into())).await;
    for address in [indexed, plain] {
        let (status, body) = get(address, "/v1/runs/ledger").await;
        assert_eq!(status, 200, "{body}");
        assert_eq!(body["ranks"][0]["rank"], 0);
    }
    let mut paths = vec!["/v1/runs".to_string()];
    for run in ["broken", "linkpart", "linked", "skipped", "shape", "floaty", "ledger"] {
        for rest in [
            "",
            "/status",
            "/ranks",
            "/incidents",
            "/ranks/0/report",
            "/ranks/0/series?kind=grad_norm",
            "/ranks/0/rows?columns=grad_norm",
        ] {
            paths.push(format!("/v1/runs/{run}{rest}"));
        }
    }
    for path in &paths {
        let (from_catalog, from_store) = (raw_status_body(indexed, path).await, raw_status_body(plain, path).await);
        assert_eq!(from_catalog, from_store, "{path}");
        assert!(from_store.0 < 500 || from_store.0 == 503, "{path}: {from_store:?}");
        if from_store.0 == 503 {
            assert!(from_store.1.contains("store_unavailable"), "{path}: {from_store:?}");
        }
    }
    std::fs::set_permissions(&ledger, std::fs::Permissions::from_mode(0o700)).unwrap();
    for path in [
        "/v1/runs/broken/status",
        "/v1/runs/broken/ranks/0/report",
        "/v1/runs/broken/ranks/0/series?kind=grad_norm",
    ] {
        assert_eq!(raw_status_body(plain, path).await.0, 503, "{path}");
    }
    catalog.stop().await;
}

/// Round eight, finding 6 (round seven's finding 8 undone for this one case): a store that holds runs and
/// refuses every one's status answers the listing `503 store_unavailable` from the store, which cannot
/// be told from a store with none otherwise. A catalog that read the runs before they were refused lists
/// them (their own routes then refused); one built after knows it is behind and gives the store's answer
/// (until Dec 22, 2026 it answered `200` with no runs).
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread")]
async fn a_store_that_refuses_every_runs_status_is_unavailable_from_the_store() {
    use std::os::unix::fs::PermissionsExt;
    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("store");
    std::fs::create_dir_all(&store_dir).unwrap();
    let local: Arc<dyn ObjectStore> = Arc::new(LocalFileSystem::new_with_prefix(&store_dir).unwrap());
    let storage = Storage::new(local.clone(), "".into());
    two_runs(&store_dir, &storage).await;
    let start = |name: &'static str| {
        let settings = CatalogConfig {
            setting: CatalogSetting::Path(dir.path().join(name)),
            ..CatalogConfig::default()
        };
        let (storage, store_dir) = (storage.clone(), store_dir.clone());
        async move {
            let (events, inbox) = catalog::channel(settings.queue);
            let CatalogStart::On(catalog) = Catalog::start(&settings, inbox, storage, "0123abcd", Some(&store_dir))
                .await
                .unwrap()
            else {
                panic!("the catalog is off")
            };
            level(&catalog).await;
            (catalog, events)
        }
    };
    let (before, _before_events) = start("before.sqlite3").await;
    for run in ["run-a", "run-b"] {
        std::fs::set_permissions(
            store_dir.join(format!("runs/{run}/watchdog.json")),
            std::fs::Permissions::from_mode(0o000),
        )
        .unwrap();
    }
    let (after, _after_events) = start("after.sqlite3").await;
    let plain = listen(Api::new(config(), local.clone(), "".into())).await;
    let (status, body) = raw_status_body(plain, "/v1/runs").await;
    assert_eq!(status, 503, "{body}");
    assert!(body.contains("store_unavailable"), "{body}");
    let indexed_before =
        listen(Api::new(config(), local.clone(), "".into()).with_index(Arc::new(CatalogIndex::new(before.reader()))))
            .await;
    let (status, body) = raw_status_body(indexed_before, "/v1/runs").await;
    assert_eq!(status, 200, "{body}");
    assert!(body.contains("run-a") && body.contains("run-b"), "{body}");
    assert_eq!(raw_status_body(indexed_before, "/v1/runs/run-a/status").await.0, 503);
    let indexed_after =
        listen(Api::new(config(), local.clone(), "".into()).with_index(Arc::new(CatalogIndex::new(after.reader()))))
            .await;
    assert_eq!(
        raw_status_body(indexed_after, "/v1/runs").await,
        raw_status_body(plain, "/v1/runs").await
    );
    before.stop().await;
    after.stop().await;
}

/// The catalog counts what the store counts: an incident with no class and one whose class is the empty string are
/// both `unknown`, and so are kind checks with no value and an empty one (until Dec 3, 2026 the catalog kept one of
/// the two counts and dropped the other); and a rank a later status no longer lists is gone from the catalog as from
/// the store (it was kept from the earlier status).
#[tokio::test(flavor = "multi_thread")]
async fn missing_and_empty_classes_count_together_and_a_rank_a_later_status_drops_is_gone_on_both_paths() {
    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("store");
    std::fs::create_dir_all(&store_dir).unwrap();
    std::fs::write(store_dir.join("store.json"), br#"{"store_id": "0123abcd"}"#).unwrap();
    let status = |written: i64, ranks: &[i64]| {
        json!({
            "schema_version": 1, "run_id": "mixed", "written_at_ms": written, "summary": "active", "world_size": ranks.len(),
            "ranks": ranks.iter().map(|rank| json!({"rank": rank, "state": "active", "severity": null, "attempt": 1, "last_step": 2}))
                .collect::<Vec<_>>()})
    };
    put(&store_dir, "runs/mixed/watchdog.json", &status(2000, &[0, 1]));
    put(
        &store_dir,
        "runs/mixed/rank=0/incidents.json",
        &json!({
        "schema_version": 1, "run_id": "mixed", "rank": 0, "attempt": 1, "last_step": 2, "steps": 3, "rebuilds": 0,
        "incidents": [{"kind": "k1", "class": null, "step": 1}, {"kind": "k2", "class": "", "step": 2},
                      {"kind": "k3", "class": "invariant", "step": 2}],
        "kind_checks": {"c1": {"value": null}, "c2": {"value": ""}, "c3": {"value": "checked"}}}),
    );
    let local: Arc<dyn ObjectStore> = Arc::new(LocalFileSystem::new_with_prefix(&store_dir).unwrap());
    let storage = Storage::new(local.clone(), "".into());
    let settings = CatalogConfig {
        setting: CatalogSetting::Path(dir.path().join("catalog.sqlite3")),
        ..CatalogConfig::default()
    };
    let (events, inbox) = catalog::channel(settings.queue);
    let fed = storage.clone().with_events(events);
    let CatalogStart::On(catalog) = Catalog::start(&settings, inbox, storage.clone(), "0123abcd", Some(&store_dir))
        .await
        .unwrap()
    else {
        panic!("the catalog is off")
    };
    level(&catalog).await;
    let indexed =
        listen(Api::new(config(), local.clone(), "".into()).with_index(Arc::new(CatalogIndex::new(catalog.reader()))))
            .await;
    let plain = listen(Api::new(config(), local.clone(), "".into())).await;
    let paths = ["/v1/runs", "/v1/runs/mixed", "/v1/runs/mixed/ranks"];
    for path in paths {
        let (from_catalog, from_store) = (get(indexed, path).await, get(plain, path).await);
        assert_eq!(from_catalog.0, 200, "{path}: {}", from_catalog.1);
        assert_eq!(from_catalog, from_store, "{path}");
    }
    let (_, page) = get(plain, "/v1/runs").await;
    assert_eq!(
        page["runs"][0]["incidents"],
        json!({"invariant": 1, "unknown": 2}),
        "{page}"
    );
    assert_eq!(
        page["runs"][0]["kind_checks"],
        json!({"checked": 1, "unknown": 2}),
        "{page}"
    );
    // A later status lists rank 0 only, written through the server's storage so the catalog takes its event.
    fed.write_status("mixed", &status(3000, &[0])).await.unwrap();
    let (_, from_store) = get(plain, "/v1/runs/mixed/ranks").await;
    assert_eq!(from_store["ranks"].as_array().map(Vec::len), Some(1), "{from_store}");
    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        let (_, run) = get(indexed, "/v1/runs/mixed").await;
        if run.to_string().contains("3000") || Instant::now() > deadline {
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    for path in paths {
        assert_eq!(
            get(indexed, path).await,
            get(plain, path).await,
            "{path}, after the later status"
        );
    }
    catalog.stop().await;
}

/// A status and a body as text, whatever the status.
async fn raw_status_body(address: SocketAddr, path: &str) -> (u16, String) {
    let mut stream = tokio::net::TcpStream::connect(address).await.unwrap();
    stream
        .write_all(format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n").as_bytes())
        .await
        .unwrap();
    let mut answer = Vec::new();
    stream.read_to_end(&mut answer).await.unwrap();
    let text = String::from_utf8(answer).unwrap();
    let (head, body) = text.split_once("\r\n\r\n").unwrap();
    (head.split(' ').nth(1).unwrap().parse().unwrap(), body.to_string())
}

/// A run whose server was killed is not given as `active` for as long as its status lies there: `state` is `unknown`
/// once a status that says its server runs is older than twice the time it is rewritten in, by the page of runs, its
/// `state` filter and the run's detail, the same on both paths. A run whose status is still written, one that finished,
/// one that is known to be stalled or stopped, and one whose server wrote no such time read as their status says.
#[tokio::test(flavor = "multi_thread")]
async fn a_run_whose_server_no_longer_writes_its_status_is_not_active_on_either_path() {
    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("store");
    std::fs::create_dir_all(&store_dir).unwrap();
    std::fs::write(store_dir.join("store.json"), br#"{"store_id": "0123abcd"}"#).unwrap();
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_millis() as i64;
    const HOUR: i64 = 3_600_000;
    // The refresh period is an hour, so that nothing here depends on how long the test takes.
    let runs = [
        (
            "written",
            "active",
            now,
            json!({"server_running": true, "refresh_seconds": 3600.0}),
            "active",
        ),
        (
            "late",
            "active",
            now - HOUR * 19 / 10,
            json!({"server_running": true, "refresh_seconds": 3600}),
            "active",
        ),
        (
            "killed",
            "active",
            now - 3 * HOUR,
            json!({"server_running": true, "refresh_seconds": 3600.0}),
            "unknown",
        ),
        (
            "finished",
            "finished",
            now - 4 * HOUR,
            json!({"server_running": true, "refresh_seconds": 3600.0}),
            "finished",
        ),
        (
            "stalled",
            "stalled",
            now - 5 * HOUR,
            json!({"server_running": true, "refresh_seconds": 3600.0}),
            "stalled",
        ),
        (
            "stopped",
            "server_stopped",
            now - 6 * HOUR,
            json!({"server_running": false, "refresh_seconds": 3600.0}),
            "server_stopped",
        ),
        (
            "no-period",
            "active",
            now - 7 * HOUR,
            json!({"server_running": true}),
            "active",
        ),
        (
            "no-time",
            "active",
            5,
            json!({"server_running": true, "refresh_seconds": 3600.0}),
            "active",
        ),
    ];
    for (run, summary, written, more, _) in &runs {
        let mut status = json!({"schema_version": 1, "run_id": run, "written_at_ms": written, "summary": summary,
                                "ranks": [{"rank": 0, "state": "active", "attempt": 1, "last_step": 2}]});
        status
            .as_object_mut()
            .unwrap()
            .extend(more.as_object().unwrap().clone());
        put(&store_dir, &format!("runs/{run}/watchdog.json"), &status);
    }
    let local: Arc<dyn ObjectStore> = Arc::new(LocalFileSystem::new_with_prefix(&store_dir).unwrap());
    let settings = CatalogConfig {
        setting: CatalogSetting::Path(dir.path().join("catalog.sqlite3")),
        ..CatalogConfig::default()
    };
    let (_events, inbox) = catalog::channel(settings.queue);
    let storage = Storage::new(local.clone(), "".into());
    let CatalogStart::On(catalog) = Catalog::start(&settings, inbox, storage, "0123abcd", Some(&store_dir))
        .await
        .unwrap()
    else {
        panic!("the catalog is off")
    };
    level(&catalog).await;
    let indexed =
        listen(Api::new(config(), local.clone(), "".into()).with_index(Arc::new(CatalogIndex::new(catalog.reader()))))
            .await;
    let plain = listen(Api::new(config(), local.clone(), "".into())).await;
    let named = |page: &Value| -> Vec<(String, String)> {
        let text = |value: &Value| value.as_str().unwrap_or_default().to_string();
        page["runs"]
            .as_array()
            .unwrap()
            .iter()
            .map(|run| (text(&run["run_id"]), text(&run["state"])))
            .collect()
    };
    let wanted = |state: Option<&str>| -> Vec<(String, String)> {
        runs.iter()
            .filter(|(.., given)| state.is_none_or(|state| state == *given))
            .map(|(run, .., given)| (run.to_string(), given.to_string()))
            .collect()
    };
    for (path, address) in [("the catalog", indexed), ("the store", plain)] {
        assert_eq!(named(&get(address, "/v1/runs").await.1), wanted(None), "{path}");
        for state in ["active", "unknown", "finished", "stalled"] {
            let (_, page) = get(address, &format!("/v1/runs?state={state}")).await;
            assert_eq!(named(&page), wanted(Some(state)), "{path}, state={state}");
        }
        for (run, .., given) in &runs {
            assert_eq!(
                get(address, &format!("/v1/runs/{run}")).await.1["state"],
                *given,
                "{path}, {run}"
            );
        }
        // One at a time, over the pages that the filter leaves.
        let (_, first) = get(address, "/v1/runs?state=active&limit=1").await;
        let next = format!(
            "/v1/runs?state=active&limit=1&page_token={}",
            first["next_page_token"].as_str().unwrap()
        );
        assert_eq!(
            named(&get(address, &next).await.1),
            wanted(Some("active"))[1..2],
            "{path}"
        );
    }
    catalog.stop().await;
}

/// A late attempt changes the input without changing the tip. No read needs to open a part.
#[tokio::test(flavor = "multi_thread")]
async fn training_parts_date_the_report_and_both_rank_summaries_on_both_paths() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("store");
    put(&root, "store.json", &json!({"store_id": "0123abcd"}));
    // (judge revision, mark, expected behind)
    let cases = [
        (json!(9), Some(json!(1)), true),
        (json!(10), Some(json!(2)), false),
        (json!(7), None, false),
        (json!(7), Some(json!(1)), true),
        (json!(9), None, true),
        (json!(10), None, true),
        (json!(9), Some(json!(2.0)), true),
        (json!(7), Some(json!(null)), true),
        (json!(9), Some(json!(true)), true),
        (json!(9), Some(json!(3)), true),
        (json!(9.0), None, true),
        (json!(10.0), None, true),
    ];
    for (rank, (revision, mark, _)) in cases.iter().enumerate() {
        let mut report = json!({"rank":rank, "run_id":"r", "attempt":2, "last_step":49,
            "incidents":[], "judge_revision":revision});
        if let Some(mark) = mark {
            report["training_parts"] = mark.clone();
        }
        let folder = format!("runs/r/rank={rank}");
        put(&root, &format!("{folder}/incidents.json"), &report);
        for path in [
            "attempt=2/part-00000000-00000049.parquet",
            "attempt=1/part-00000100-00000149.parquet",
            "attempt=3/scalars-00000000-00000800.parquet",
        ] {
            put(&root, &format!("{folder}/{path}"), &Value::Null);
        }
    }
    let store: Arc<dyn ObjectStore> = Arc::new(LocalFileSystem::new_with_prefix(&root).unwrap());
    let settings = CatalogConfig {
        setting: CatalogSetting::Path(dir.path().join("catalog.sqlite3")),
        ..CatalogConfig::default()
    };
    let (_events, inbox) = catalog::channel(settings.queue);
    let storage = Storage::new(store.clone(), "".into());
    let CatalogStart::On(catalog) = Catalog::start(&settings, inbox, storage, "0123abcd", Some(&root))
        .await
        .unwrap()
    else {
        panic!("the catalog is off")
    };
    level(&catalog).await;
    let plain = listen(Api::new(config(), store.clone(), "".into())).await;
    let indexed =
        listen(Api::new(config(), store, "".into()).with_index(Arc::new(CatalogIndex::new(catalog.reader())))).await;
    for address in [plain, indexed] {
        let (code, detail) = get(address, "/v1/runs/r").await;
        assert_eq!(code, 200);
        let (code, page) = get(address, "/v1/runs/r/ranks").await;
        assert_eq!(code, 200);
        for (rank, (_, mark, behind)) in cases.iter().enumerate() {
            let (code, full) = get(address, &format!("/v1/runs/r/ranks/{rank}/report")).await;
            assert_eq!(code, 200);
            assert_eq!(full["behind"] == true, *behind, "{rank}: {full}");
            assert_eq!(full.get("training_parts"), mark.as_ref());
            for summary in [&detail["ranks"][rank], &page["ranks"][rank]] {
                assert_eq!(summary["rank"], rank);
                let brief = &summary["report"];
                assert_eq!(brief["behind"] == true, *behind, "{rank}: {brief}");
                if let Some(count) = mark.as_ref().and_then(Value::as_u64) {
                    assert_eq!(brief["training_parts"], count);
                }
            }
        }
    }
    catalog.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn training_parts_distinguish_a_changed_prefix_from_ordinary_progress_on_both_paths() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("store");
    put(&root, "store.json", &json!({"store_id": "0123abcd"}));
    for rank in 0..5 {
        let folder = format!("runs/r/rank={rank}");
        let mut report = json!({"rank": rank, "run_id": "r", "attempt": 2, "last_step": 6, "incidents": []});
        if rank != 3 {
            report["judge_revision"] = json!(9);
            report["training_parts"] = json!(if rank == 2 { 2 } else { 1 });
        }
        put(&root, &format!("{folder}/incidents.json"), &report);
        put(&root, &format!("{folder}/attempt=2/part-5-6.parquet"), &Value::Null);
        put(&root, &format!("{folder}/attempt=2/scalars-8-9.parquet"), &Value::Null);
        if rank != 4 {
            put(&root, &format!("{folder}/attempt=2/part-7-7.parquet"), &Value::Null);
        }
        if rank != 0 {
            // Attempt 900 precedes 2 in the stored order, despite its larger number.
            put(&root, &format!("{folder}/attempt=900/part-4-4.parquet"), &Value::Null);
            put(
                &root,
                &format!("{folder}/attempts.json"),
                &json!({"schema_version": 1, "run_id": "r", "rank": rank, "attempts": [
                    {"attempt": 900, "by": "rows", "first_seen_ms": 1},
                    {"attempt": 2, "by": "claim", "first_seen_ms": 2}
                ]}),
            );
        }
    }
    let store: Arc<dyn ObjectStore> = Arc::new(LocalFileSystem::new_with_prefix(&root).unwrap());
    let settings = CatalogConfig {
        setting: CatalogSetting::Path(dir.path().join("catalog.sqlite3")),
        ..CatalogConfig::default()
    };
    let (_events, inbox) = catalog::channel(settings.queue);
    let storage = Storage::new(store.clone(), "".into());
    let CatalogStart::On(catalog) = Catalog::start(&settings, inbox, storage, "0123abcd", Some(&root))
        .await
        .unwrap()
    else {
        panic!("the catalog is off")
    };
    level(&catalog).await;
    let plain = listen(Api::new(config(), store.clone(), "".into())).await;
    let indexed =
        listen(Api::new(config(), store, "".into()).with_index(Arc::new(CatalogIndex::new(catalog.reader())))).await;
    for address in [plain, indexed] {
        for path in ["/v1/runs/r", "/v1/runs/r/ranks"] {
            let (code, page) = get(address, path).await;
            assert_eq!(code, 200);
            for rank in 0..5 {
                let brief = &page["ranks"][rank]["report"];
                assert_eq!(brief["last_step"], 6);
                assert_eq!(brief["behind"] == true, rank != 3, "{rank} {path}: {brief}");
                assert_eq!(
                    brief.get("history_changed").cloned(),
                    (rank == 1).then_some(json!(true)),
                    "{rank} {path}: {brief}"
                );
            }
        }
    }
    catalog.stop().await;
}

#[tokio::test]
async fn measurement_scan_rechecks_the_revision_after_reading_while_another_search_gets_busy() {
    let dir = tempfile::tempdir().unwrap();
    let local: Arc<dyn ObjectStore> = Arc::new(LocalFileSystem::new_with_prefix(dir.path()).unwrap());
    two_runs(dir.path(), &Storage::new(local.clone(), "".into())).await;
    // Same byte length as the replacement. Only rechecking the revision can catch this race.
    put(
        dir.path(),
        "runs/run-a/run.json",
        &json!({"schema_version":1,"run_id":"run-a","capture":{"probe":false}}),
    );
    let (gate, open) = tokio::sync::watch::channel(false);
    let gated = Arc::new(Gated {
        prefix: "runs/",
        inner: local,
        open,
    });
    let address = listen(Api::new(config(), gated, "".into())).await;
    let path = "/v1/runs/run-a/measurements";
    let pending = tokio::spawn(get(address, path));
    tokio::time::timeout(Duration::from_secs(5), async {
        while gate.receiver_count() == 1 {
            tokio::task::yield_now().await
        }
    })
    .await
    .unwrap();
    let (code, reply) = get(address, path).await;
    assert_eq!(code, 503);
    assert_eq!(reply["error"]["code"], "busy");
    put(
        dir.path(),
        "runs/run-a/run.json",
        &json!({"schema_version":1,"run_id":"run-a","capture":{"system":true}}),
    );
    gate.send(true).unwrap();
    let (code, reply) = pending.await.unwrap();
    assert_eq!(code, 409);
    assert_eq!(reply["error"]["code"], "view_changed");
    let (code, reply) = get(address, path).await;
    assert_eq!(code, 200);
    assert_eq!(reply["items"][0]["status"], "awaiting_sample");
}

#[tokio::test]
async fn measurement_reservation_outlives_a_disconnected_client_until_its_store_read_exits() {
    let dir = tempfile::tempdir().unwrap();
    let local: Arc<dyn ObjectStore> = Arc::new(LocalFileSystem::new_with_prefix(dir.path()).unwrap());
    two_runs(dir.path(), &Storage::new(local.clone(), "".into())).await;
    let (gate, open) = tokio::sync::watch::channel(false);
    let cfg = HttpConfig {
        busy_after: Duration::from_millis(100),
        ..config()
    };
    let api = Arc::new(Api::new(
        cfg,
        Arc::new(Gated {
            prefix: "runs/run-a/",
            inner: local,
            open,
        }),
        "".into(),
    ));
    let listener = http::bind("127.0.0.1:0".parse().unwrap()).unwrap();
    let address = listener.local_addr().unwrap();
    let _server = http::start(listener, api.clone()).unwrap();
    let path = "/v1/runs/run-a/measurements";
    let pending = tokio::spawn(get(address, path));
    tokio::time::timeout(Duration::from_secs(5), async {
        while gate.receiver_count() == 1 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    pending.abort();
    assert!(pending.await.unwrap_err().is_cancelled());
    let held = api.budget_seen();
    assert!(held.used + held.over >= 64 * 1024 * 1024 + 128 * 1024 * 1024);
    assert_eq!(get(address, path).await.0, 503);
    let (status, other) = tokio::time::timeout(
        Duration::from_secs(5),
        get(address, "/v1/runs/run-b/ranks/0/rows?columns=step&page_size=2"),
    )
    .await
    .unwrap();
    assert_eq!(status, 200, "{other}");
    assert_eq!(other["stored_through"]["step"], 9);
    assert_eq!(api.budget_seen().over, held.over);
    gate.send(true).unwrap();
    tokio::time::timeout(Duration::from_secs(5), async {
        while api.budget_seen().used + api.budget_seen().over > 0 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    assert_eq!(get(address, path).await.0, 200);
}
