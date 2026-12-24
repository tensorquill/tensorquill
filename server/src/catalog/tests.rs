//! The events' hook in `storage.rs` (`WAVE_AN_CONTRACT.md` section 1.4): one event after each put has
//! returned, none for a put that failed, and a put that never waits on or fails for the catalog; and the
//! writer's behaviour that needs the catalog's own channel: a stop, a resync at the tick, a transaction
//! that keeps failing, and the shared case `catalog_never_ahead_of_store`.

use std::sync::Arc;

use arrow::array::{Int32Array, Int64Array};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use object_store::memory::InMemory;
use object_store::path::Path;
use object_store::{ObjectStore, ObjectStoreExt, PutPayload};
use serde_json::json;

use super::events::{channel, CatalogEvent, Message};
use crate::storage::{AttemptOrder, Storage};

/// A step batch in protocol 5's layout (it has `record_version`).
fn steps(range: std::ops::Range<i64>) -> RecordBatch {
    let schema = Arc::new(Schema::new(vec![
        Field::new("step", DataType::Int64, false),
        Field::new("record_version", DataType::Int32, true),
    ]));
    let count = range.end - range.start;
    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int64Array::from_iter_values(range)),
            Arc::new(Int32Array::from_iter_values((0..count).map(|_| 2))),
        ],
    )
    .unwrap()
}

/// Scalar-only rows numbered `seqs`.
fn seqs(range: std::ops::Range<i64>) -> RecordBatch {
    let schema = Arc::new(Schema::new(vec![
        Field::new("step", DataType::Int64, false),
        Field::new("seq", DataType::Int64, true),
    ]));
    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int64Array::from_iter_values(range.clone().map(|seq| seq * 10))),
            Arc::new(Int64Array::from_iter_values(range)),
        ],
    )
    .unwrap()
}

fn events_of(inbox: &mut super::events::CatalogInbox) -> Vec<CatalogEvent> {
    let receiver = inbox.receiver.as_mut().unwrap();
    let mut out = Vec::new();
    while let Ok(message) = receiver.try_recv() {
        if let Message::Event { event, .. } = message {
            out.push(event);
        }
    }
    out
}

/// Each of the seven puts offers its event, in the order the puts returned, with what was put; a put
/// that fails offers none.
#[tokio::test]
async fn every_put_offers_its_event_once_it_has_returned_and_a_failed_one_none() {
    let store = Arc::new(InMemory::new());
    let (events, mut inbox) = channel(64);
    let storage = Storage::new(store.clone(), Path::from("root")).with_events(events);
    let id = storage.store_id().await.unwrap();
    assert_eq!(
        storage.store_id().await.unwrap(),
        id,
        "read, not written, the second time"
    );
    storage
        .write_status("r", &json!({"run_id": "r", "written_at_ms": 5}))
        .await
        .unwrap();
    storage.write_manifest("r", &json!({"project": "p"})).await.unwrap();
    storage.write_incidents("r", 0, &json!({"last_step": 3})).await.unwrap();
    storage
        .write_attempts("r", 0, &AttemptOrder::legacy(&[7], None))
        .await
        .unwrap();
    let part = storage.write_part("r", 0, 7, &[steps(0..4)], 0, 3).await.unwrap();
    storage.write_scalars("r", 0, 7, &[seqs(0..2)], 0, 1).await.unwrap();
    storage.write_scalars("r", 0, 7, &[seqs(0..2)], 0, 1).await.unwrap();
    let taken = Path::from("root/runs/r/rank=0/attempt=7/scalars-00000009-00000009.parquet");
    store
        .put(&taken, PutPayload::from_static(b"not parquet"))
        .await
        .unwrap();
    assert!(storage.write_scalars("r", 0, 7, &[seqs(9..10)], 9, 9).await.is_err());
    let found = events_of(&mut inbox);
    let names: Vec<&str> = found
        .iter()
        .map(|event| match event {
            CatalogEvent::StoreId { .. } => "store",
            CatalogEvent::Status { .. } => "status",
            CatalogEvent::Manifest { .. } => "manifest",
            CatalogEvent::Report { .. } => "report",
            CatalogEvent::Attempts { .. } => "attempts",
            CatalogEvent::Part { .. } => "part",
            CatalogEvent::Scalars { .. } => "scalars",
        })
        .collect();
    assert_eq!(
        names,
        ["store", "store", "status", "manifest", "report", "attempts", "part", "scalars", "scalars"]
    );
    let CatalogEvent::Status { document, .. } = &found[2] else {
        unreachable!()
    };
    let stored = store
        .get(&Path::from("root/runs/r/watchdog.json"))
        .await
        .unwrap()
        .bytes()
        .await
        .unwrap();
    assert_eq!(document, &stored, "the bytes that were put");
    match &found[6] {
        CatalogEvent::Part {
            key,
            last_step,
            attempt,
            ..
        } => {
            assert_eq!(key, part.as_ref());
            assert_eq!((*last_step, *attempt), (3, 7));
        }
        other => panic!("{other:?}"),
    }
}

/// A channel with no room takes the first offer and counts the rest; every put still stores its
/// object and returns `Ok`. A storage made without events offers nothing, and one whose inbox was
/// dropped unstarted counts nothing.
#[tokio::test]
async fn a_put_with_no_room_for_its_event_still_stores_and_returns() {
    let store = Arc::new(InMemory::new());
    let (events, inbox) = channel(1);
    let storage = Storage::new(store.clone(), Path::from("root")).with_events(events.clone());
    for run in ["a", "b", "c"] {
        storage
            .write_status(run, &json!({"run_id": run, "written_at_ms": 1}))
            .await
            .unwrap();
    }
    storage.write_part("a", 0, 1, &[steps(0..2)], 0, 1).await.unwrap();
    assert_eq!(events.stale(), 3);
    let mut runs = storage.list_runs().await.unwrap();
    runs.sort();
    assert_eq!(runs, ["a", "b", "c"]);
    drop(inbox);
    storage
        .write_status("d", &json!({"run_id": "d", "written_at_ms": 1}))
        .await
        .unwrap();
    assert_eq!(events.stale(), 3, "no catalog: nothing counted");
    let plain = Storage::new(store, Path::from("root"));
    plain.write_status("e", &json!({})).await.unwrap();
}

/// A run whose message was not applied is read again from the store at the catalog's next tick, and the
/// count goes back to 0; a run the store holds only a part of (no status yet) is a run of the catalog.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_run_listed_for_a_resync_is_read_again_at_the_next_tick() {
    use super::{Catalog, CatalogConfig, CatalogSetting, CatalogStart, CatalogState};
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("store");
    let plain = Storage::from_url(root.to_str().unwrap()).unwrap();
    let store_id = plain.store_id().await.unwrap();
    let config = CatalogConfig {
        setting: CatalogSetting::Path(dir.path().join("c.sqlite3")),
        tick: std::time::Duration::from_millis(100),
        ..CatalogConfig::default()
    };
    let (events, inbox) = channel(config.queue);
    let fed = plain.clone().with_events(events);
    let CatalogStart::On(catalog) = Catalog::start(&config, inbox, plain.clone(), &store_id, Some(&root))
        .await
        .unwrap()
    else {
        panic!("off")
    };
    let reader = catalog.reader();
    let wait = |what: &'static str, ready: &dyn Fn() -> bool| {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
        while !ready() {
            assert!(std::time::Instant::now() < deadline, "not within 20 s: {what}");
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
    };
    let ready = || catalog.status().state == CatalogState::Ready;
    tokio::task::block_in_place(|| wait("built", &ready));
    fed.write_part("only-a-part", 0, 7, &[steps(0..2)], 0, 1).await.unwrap();
    tokio::task::block_in_place(|| wait("the part's run", &|| reader.run("only-a-part").unwrap().is_some()));
    plain
        .write_status(
            "r",
            &json!({"run_id": "r", "written_at_ms": 5, "summary": "active", "ranks": []}),
        )
        .await
        .unwrap();
    catalog.shared.dropped("r");
    assert_eq!(catalog.status().stale, 1);
    tokio::task::block_in_place(|| {
        wait("the resync", &|| {
            catalog.status().stale == 0
                && reader
                    .run("r")
                    .unwrap()
                    .is_some_and(|run| run.summary.state.as_deref() == Some("active"))
        })
    });
    catalog.stop().await;
}

use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Mutex;

use futures::stream::BoxStream;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, PutMultipartOptions, PutOptions,
    PutResult,
};

#[derive(Debug)]
struct Flaky {
    inner: Arc<dyn ObjectStore>,
    /// Gets and listings made.
    reads: AtomicUsize,
    /// Every put fails.
    fail_puts: AtomicBool,
    /// Every get fails.
    fail_gets: AtomicBool,
    /// Every get of a status waits.
    hold_statuses: AtomicBool,
    /// A put of a key that ends so fails.
    fail_suffix: Mutex<Option<String>>,
    /// A get of a key that ends so fails.
    fail_get: Mutex<Option<&'static str>>,
    /// A get of a key that ends so waits.
    hold_get: Mutex<Option<&'static str>>,
}

impl Flaky {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            inner: Arc::new(InMemory::new()),
            reads: AtomicUsize::new(0),
            fail_puts: AtomicBool::new(false),
            fail_gets: AtomicBool::new(false),
            hold_statuses: AtomicBool::new(false),
            fail_suffix: Mutex::new(None),
            fail_get: Mutex::new(None),
            hold_get: Mutex::new(None),
        })
    }

    fn refused() -> object_store::Error {
        object_store::Error::Generic {
            store: "Flaky",
            source: "refused by a lane AN-1 test".into(),
        }
    }
}

impl fmt::Display for Flaky {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Flaky({})", self.inner)
    }
}

#[async_trait::async_trait]
impl ObjectStore for Flaky {
    async fn put_opts(
        &self,
        location: &Path,
        payload: PutPayload,
        opts: PutOptions,
    ) -> object_store::Result<PutResult> {
        let suffix = self.fail_suffix.lock().unwrap().clone();
        if self.fail_puts.load(Ordering::SeqCst) || suffix.is_some_and(|suffix| location.as_ref().ends_with(&suffix)) {
            return Err(Self::refused());
        }
        self.inner.put_opts(location, payload, opts).await
    }

    async fn put_multipart_opts(
        &self,
        location: &Path,
        opts: PutMultipartOptions,
    ) -> object_store::Result<Box<dyn MultipartUpload>> {
        self.inner.put_multipart_opts(location, opts).await
    }

    async fn get_opts(&self, location: &Path, options: GetOptions) -> object_store::Result<GetResult> {
        self.reads.fetch_add(1, Ordering::SeqCst);
        let names = |suffix: &Mutex<Option<&str>>| {
            suffix
                .lock()
                .unwrap()
                .is_some_and(|end| location.as_ref().ends_with(end))
        };
        if self.fail_gets.load(Ordering::SeqCst) || names(&self.fail_get) {
            return Err(Self::refused());
        }
        while (location.as_ref().ends_with("watchdog.json") && self.hold_statuses.load(Ordering::SeqCst))
            || names(&self.hold_get)
        {
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        self.inner.get_opts(location, options).await
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, object_store::Result<Path>>,
    ) -> BoxStream<'static, object_store::Result<Path>> {
        self.inner.delete_stream(locations)
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        self.reads.fetch_add(1, Ordering::SeqCst);
        self.inner.list(prefix)
    }

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> object_store::Result<ListResult> {
        self.reads.fetch_add(1, Ordering::SeqCst);
        self.inner.list_with_delimiter(prefix).await
    }

    async fn copy_opts(&self, from: &Path, to: &Path, options: CopyOptions) -> object_store::Result<()> {
        self.inner.copy_opts(from, to, options).await
    }
}

/// Every put that fails with a store error offers nothing, and so does a `store_id` whose read fails.
#[tokio::test]
async fn a_put_the_store_refuses_offers_nothing() {
    let store = Flaky::new();
    let (events, mut inbox) = channel(64);
    let storage = Storage::new(store.clone(), Path::from("root")).with_events(events);
    store.fail_puts.store(true, Ordering::SeqCst);
    assert!(
        storage.store_id().await.is_err(),
        "no store.json, and its create refused"
    );
    assert!(storage.write_status("r", &json!({"written_at_ms": 1})).await.is_err());
    assert!(storage.write_manifest("r", &json!({"project": "p"})).await.is_err());
    assert!(storage.write_incidents("r", 0, &json!({})).await.is_err());
    assert!(storage
        .write_attempts("r", 0, &AttemptOrder::legacy(&[7], None))
        .await
        .is_err());
    assert!(storage.write_part("r", 0, 7, &[steps(0..2)], 0, 1).await.is_err());
    assert!(storage.write_scalars("r", 0, 7, &[seqs(0..2)], 0, 1).await.is_err());
    store.fail_puts.store(false, Ordering::SeqCst);
    store.fail_gets.store(true, Ordering::SeqCst);
    assert!(storage.store_id().await.is_err(), "store.json cannot be read");
    let found = events_of(&mut inbox);
    assert!(found.is_empty(), "{found:?}");
}

/// A catalog on `store`, its file in `dir`, with a tick of `tick`.
async fn start(
    dir: &std::path::Path,
    store: Arc<dyn ObjectStore>,
    tick: std::time::Duration,
) -> (super::Catalog, Storage, Storage) {
    use super::{Catalog, CatalogConfig, CatalogSetting, CatalogStart};
    let plain = Storage::new(store, Path::from("root"));
    let store_id = plain.store_id().await.unwrap();
    let config = CatalogConfig {
        setting: CatalogSetting::Path(dir.join("c.sqlite3")),
        tick,
        ..CatalogConfig::default()
    };
    let (events, inbox) = channel(config.queue);
    let fed = plain.clone().with_events(events);
    let CatalogStart::On(catalog) = Catalog::start(&config, inbox, plain.clone(), &store_id, None)
        .await
        .unwrap()
    else {
        panic!("off")
    };
    (catalog, plain, fed)
}

/// Waits up to 20 s for `ready`, on the test's own thread.
fn wait(what: &str, ready: &dyn Fn() -> bool) {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
    while !ready() {
        assert!(std::time::Instant::now() < deadline, "not within 20 s: {what}");
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
}

fn ready(catalog: &super::Catalog) -> bool {
    catalog.status().state == super::CatalogState::Ready
}

/// A transaction that fails every time (here a table gone from under the writer, as a full disk or a
/// read-only remount would fail it) is tried once a tick: the store is not read in a loop.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_transaction_that_keeps_failing_is_tried_once_a_tick_and_the_store_is_not_read_in_a_loop() {
    let dir = tempfile::tempdir().unwrap();
    let store = Flaky::new();
    let tick = std::time::Duration::from_millis(500);
    let (catalog, plain, _fed) = start(dir.path(), store.clone(), tick).await;
    tokio::task::block_in_place(|| wait("built", &|| ready(&catalog)));
    let side = rusqlite::Connection::open(dir.path().join("c.sqlite3")).unwrap();
    side.execute_batch("DROP TABLE files;").unwrap();
    drop(side);
    plain.write_part("r", 0, 7, &[steps(0..2)], 0, 1).await.unwrap();
    store.reads.store(0, Ordering::SeqCst);
    catalog.shared.dropped("r");
    tokio::time::sleep(std::time::Duration::from_secs(3)).await;
    let reads = store.reads.load(Ordering::SeqCst);
    assert!(reads <= 8 * 6, "{reads} reads in 3 s");
    assert!(reads >= 6, "it was tried at least once: {reads} reads");
    assert!(catalog.status().stale > 0, "still behind");
    catalog.stop().await;
}

/// A resync reads every run's status before it lists the runs it will read again: until then, too, a run the
/// file holds from the last server is not answered from the file, which may be behind the store. Until Dec 22,
/// 2026 it was.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_resync_that_has_listed_nothing_yet_does_not_answer_from_the_last_servers_rows() {
    let status = |written: i64, summary: &str| json!({"written_at_ms": written, "summary": summary, "ranks": []});
    let dir = tempfile::tempdir().unwrap();
    let store = Flaky::new();
    let tick = std::time::Duration::from_secs(60);
    let (first, plain, fed) = start(dir.path(), store.clone(), tick).await;
    tokio::task::block_in_place(|| wait("built", &|| ready(&first)));
    fed.write_status("r", &status(1, "active")).await.unwrap();
    let state = |catalog: &super::Catalog| catalog.reader().run("r").unwrap().and_then(|run| run.summary.state);
    tokio::task::block_in_place(|| wait("the status", &|| state(&first).is_some()));
    first.halt().await;
    plain.write_status("r", &status(2, "finished")).await.unwrap();
    store.hold_statuses.store(true, Ordering::SeqCst);
    let (second, _plain, _fed) = start(dir.path(), store.clone(), tick).await;
    assert_eq!(second.action(), super::StartAction::Resync);
    let building = second.reader().is_building("r").unwrap();
    store.hold_statuses.store(false, Ordering::SeqCst);
    assert!(building, "answered from the file, which says {:?}", state(&second));
    tokio::task::block_in_place(|| wait("resynced", &|| ready(&second)));
    assert!(!second.reader().is_building("r").unwrap());
    assert_eq!(state(&second).as_deref(), Some("finished"));
    assert_eq!(second.status().stale, 0);
    second.stop().await;
}

/// A build lists the runs only once it has read every run's status: until then a run that an event has named is not
/// answered from the file, which holds that event's part of it and nothing stored before. Until Dec 22, 2026 it was.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_build_that_has_listed_nothing_yet_does_not_answer_for_a_run_an_event_named() {
    let dir = tempfile::tempdir().unwrap();
    let store = Flaky::new();
    Storage::new(store.clone(), Path::from("root"))
        .write_incidents(
            "r",
            0,
            &json!({"incidents": [{"kind": "non_finite", "class": "critical", "step": 1}]}),
        )
        .await
        .unwrap();
    store.hold_statuses.store(true, Ordering::SeqCst);
    let (catalog, _plain, fed) = start(dir.path(), store.clone(), std::time::Duration::from_secs(60)).await;
    assert!(matches!(catalog.action(), super::StartAction::Build(_)));
    let reader = catalog.reader();
    fed.write_part("r", 0, 7, &[steps(0..2)], 0, 1).await.unwrap();
    tokio::task::block_in_place(|| wait("the part's run", &|| reader.run("r").unwrap().is_some()));
    let building = reader.is_building("r").unwrap();
    let held = reader.run("r").unwrap().unwrap().summary.incidents_by_class;
    store.hold_statuses.store(false, Ordering::SeqCst);
    assert!(building, "answered from the file, which holds the incidents {held:?}");
    tokio::task::block_in_place(|| wait("built", &|| ready(&catalog)));
    assert!(!reader.is_building("r").unwrap());
    assert_eq!(
        reader.run("r").unwrap().unwrap().summary.incidents_by_class["critical"],
        1
    );
    catalog.stop().await;
}

/// A run whose status the store refuses while a start reads every run, at a first build as after a crash, is not
/// answered from the file until it has been read, at the next tick: an event gives it a row there that holds that
/// event's part of it alone. Until Dec 22, 2026 that row was the answer until the start had read every other run.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_start_does_not_answer_from_the_file_for_a_run_whose_status_was_refused() {
    let mut answered = Vec::new();
    for crashed in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let store = Flaky::new();
        let tick = std::time::Duration::from_millis(500);
        if crashed {
            let (first, _plain, _fed) = start(dir.path(), store.clone(), tick).await;
            tokio::task::block_in_place(|| wait("built", &|| ready(&first)));
            first.halt().await;
        }
        let plain = Storage::new(store.clone(), Path::from("root"));
        let report = json!({"incidents": [{"kind": "non_finite", "class": "critical", "step": 1}]});
        plain.write_incidents("r", 0, &report).await.unwrap();
        for run in ["r", "other"] {
            plain.write_status(run, &json!({"written_at_ms": 1})).await.unwrap();
        }
        *store.fail_get.lock().unwrap() = Some("runs/r/watchdog.json");
        *store.hold_get.lock().unwrap() = Some("runs/other/run.json");
        let (catalog, _plain, fed) = start(dir.path(), store.clone(), tick).await;
        assert_eq!(catalog.action() == super::StartAction::Resync, crashed);
        let listed = || !catalog.shared.unlisted.load(Ordering::SeqCst);
        tokio::task::block_in_place(|| wait("listed", &listed));
        *store.fail_get.lock().unwrap() = None;
        fed.write_part("r", 0, 7, &[steps(0..2)], 0, 1).await.unwrap();
        let reader = catalog.reader();
        let incidents = || reader.run("r").unwrap().map(|run| run.summary.incidents_by_class);
        tokio::task::block_in_place(|| wait("the part's run", &|| incidents().is_some()));
        if !reader.is_building("r").unwrap() {
            answered.push((catalog.action(), incidents().unwrap()));
        }
        *store.hold_get.lock().unwrap() = None;
        tokio::task::block_in_place(|| wait("read again", &|| ready(&catalog) && catalog.status().stale == 0));
        assert!(!reader.is_building("r").unwrap());
        assert_eq!(incidents().unwrap()["critical"], 1);
        catalog.stop().await;
    }
    assert!(
        answered.is_empty(),
        "answered from the file, which holds the incidents {answered:?}"
    );
}

/// A start that reads every run again ends with what the store holds and nothing else: what was taken out of the
/// store since (a run, a rank's report, a rank) is gone from the catalog too. Until Dec 22, 2026 each stayed as the
/// last server had left it.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_resync_leaves_nothing_the_store_no_longer_holds() {
    let dir = tempfile::tempdir().unwrap();
    let store = Flaky::new();
    let tick = std::time::Duration::from_secs(60);
    let (first, _plain, fed) = start(dir.path(), store.clone(), tick).await;
    tokio::task::block_in_place(|| wait("built", &|| ready(&first)));
    let report = json!({"incidents": [{"kind": "non_finite", "class": "critical", "step": 1}]});
    let part = fed.write_part("r", 1, 7, &[steps(0..2)], 0, 1).await.unwrap();
    fed.write_incidents("r", 0, &report).await.unwrap();
    fed.write_status("r", &json!({"written_at_ms": 1, "ranks": []}))
        .await
        .unwrap();
    fed.write_incidents("gone", 0, &report).await.unwrap();
    let reader = first.reader();
    tokio::task::block_in_place(|| {
        wait("the last event", &|| {
            reader
                .run("gone")
                .unwrap()
                .is_some_and(|run| !run.summary.incidents_by_class.is_empty())
        })
    });
    assert_eq!(reader.run("r").unwrap().unwrap().summary.ranks, 2);
    first.halt().await;
    for taken in [
        "root/runs/r/rank=0/incidents.json",
        part.as_ref(),
        "root/runs/gone/rank=0/incidents.json",
    ] {
        store.inner.delete(&Path::from(taken)).await.unwrap();
    }
    let (second, _plain, _fed) = start(dir.path(), store.clone(), tick).await;
    assert_eq!(second.action(), super::StartAction::Resync);
    tokio::task::block_in_place(|| wait("resynced", &|| ready(&second)));
    let reader = second.reader();
    let left = reader.run("r").unwrap().unwrap().summary;
    assert_eq!((left.ranks, left.incidents_by_class.len()), (0, 0), "{left:?}");
    assert!(reader.run("gone").unwrap().is_none());
    second.stop().await;
}

/// One rank's report may hold an incident of the same kind for each category of a batch plan: every one is listed and
/// counted, in a fixed order.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_rank_s_incidents_of_one_kind_are_kept_a_category_each() {
    let dir = tempfile::tempdir().unwrap();
    let (catalog, _plain, fed) = start(dir.path(), Flaky::new(), std::time::Duration::from_secs(60)).await;
    tokio::task::block_in_place(|| wait("built", &|| ready(&catalog)));
    let hit =
        |category: &str| json!({"kind": "batch_plan_mismatch", "class": "invariant", "step": 1, "category": category});
    let report = json!({"incidents": [hit("units"), hit("grouping")]});
    fed.write_incidents("r", 0, &report).await.unwrap();
    let reader = catalog.reader();
    tokio::task::block_in_place(|| wait("the report", &|| reader.run("r").unwrap().is_some()));
    let listed: Vec<String> = reader
        .incidents("r")
        .unwrap()
        .unwrap()
        .iter()
        .map(|entry| entry.entry_json.clone())
        .collect();
    assert_eq!(listed.len(), 2, "{listed:?}");
    assert!(
        listed[0].contains("grouping") && listed[1].contains("units"),
        "{listed:?}"
    );
    let counts = reader.run("r").unwrap().unwrap().summary.incidents_by_class;
    assert_eq!(counts.values().sum::<u64>(), 2, "{counts:?}");
    catalog.stop().await;
}

/// A build reads the largest report the judge's intake takes: stored, it is longer than the body was, by the
/// `attempt_order` the intake adds. Until Dec 22, 2026 a build left out a report in the last bytes below the intake's
/// cap, and the run read as one with no incident.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_build_reads_the_largest_report_the_intake_takes() {
    use crate::judge::{read_report, with_attempt_order, BODY_CAP};
    let mut body =
        br#"{"schema_version":1,"source":"tensorquill-server","run_id":"r","rank":0,"attempt":1,"last_step":9,
        "incidents":[{"kind":"non_finite","class":"critical","step":3}],"not_checked":[],"kind_checks":{},"pad":""#
            .to_vec();
    body.resize(BODY_CAP - 2, b'x');
    body.extend_from_slice(b"\"}");
    assert_eq!(body.len(), BODY_CAP);
    read_report(&body, "r", 0).expect("the intake takes it");
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let stored = with_attempt_order(body, "numeric_then_first_seen");
    Storage::new(store.clone(), Path::from("root"))
        .write_incidents_text("r", 0, stored.into())
        .await
        .unwrap();
    let dir = tempfile::tempdir().unwrap();
    let (catalog, _plain, _fed) = start(dir.path(), store, std::time::Duration::from_secs(60)).await;
    tokio::task::block_in_place(|| wait("built", &|| ready(&catalog)));
    let run = catalog.reader().run("r").unwrap().unwrap();
    assert_eq!(json!(run.summary.incidents_by_class), json!({"critical": 1}));
    catalog.stop().await;
}

/// The catalog's WAL file stays within its cap and one transaction while reads of the catalog overlap without a gap,
/// here two transactions that each begin before the other ends. SQLite starts its log again only at a moment when no
/// reader is in it: until Dec 22, 2026 nothing made one, and the file grew by all that was written (measured with four
/// clients asking for `/v1/runs` without a pause: 305 MiB in 32 s beside a catalog of 1.3 MiB).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_wal_stays_within_its_cap_while_reads_overlap_without_a_gap() {
    const MIB: usize = 1024 * 1024;
    let dir = tempfile::tempdir().unwrap();
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let (catalog, _plain, fed) = start(dir.path(), store, std::time::Duration::from_secs(60)).await;
    tokio::task::block_in_place(|| wait("built", &|| ready(&catalog)));
    let file = dir.path().join("c.sqlite3");
    let done = Arc::new(AtomicBool::new(false));
    let reads = std::thread::spawn({
        let (file, done) = (file.clone(), Arc::clone(&done));
        move || {
            let readers = [(); 2].map(|()| super::schema::open_reader(&file).unwrap());
            let begin = |at: usize| {
                readers[at % 2].execute_batch("BEGIN").unwrap();
                let runs = readers[at % 2].query_row("SELECT count(*) FROM runs", [], |row| row.get::<_, i64>(0));
                runs.unwrap();
            };
            begin(0);
            for at in 1.. {
                begin(at);
                readers[(at + 1) % 2].execute_batch("COMMIT").unwrap();
                if done.load(Ordering::SeqCst) {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        }
    });
    let reader = catalog.reader();
    let mut most = 0;
    for step in 0..40 {
        let entry = json!({"kind": "non_finite", "class": "critical", "step": step, "pad": "x".repeat(2 * MIB)});
        fed.write_incidents("r", 0, &json!({"last_step": step, "incidents": [entry]}))
            .await
            .unwrap();
        tokio::task::block_in_place(|| {
            wait("the report", &|| {
                let page = reader.ranks_page("r", 0, None).unwrap();
                let report = page.and_then(|page| page.ranks.into_iter().next()?.report);
                report.is_some_and(|report| report.last_step == Some(step))
            })
        });
        most = most.max(std::fs::metadata(dir.path().join("c.sqlite3-wal")).unwrap().len());
    }
    done.store(true, Ordering::SeqCst);
    reads.join().unwrap();
    catalog.stop().await;
    let cap = super::schema::JOURNAL_SIZE_LIMIT as u64;
    assert!(
        most <= cap + 8 * MIB as u64,
        "the WAL file held {} MiB, its cap is {} MiB",
        most / MIB as u64,
        cap / MIB as u64
    );
}

/// The stop takes what follows it in the same handful, and a sweep's `Done` there ends the sweep, so
/// the clean stop is written; an offer after the stop finds the channel closed and is counted.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_stop_takes_what_follows_it_and_a_done_there_ends_the_sweep() {
    use super::{Catalog, CatalogConfig, CatalogSetting, CatalogStart, StartAction};
    let dir = tempfile::tempdir().unwrap();
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let (first, plain, _fed) = start(dir.path(), store.clone(), std::time::Duration::from_secs(60)).await;
    tokio::task::block_in_place(|| wait("built", &|| ready(&first)));
    first.halt().await;
    let config = CatalogConfig {
        setting: CatalogSetting::Path(dir.path().join("c.sqlite3")),
        tick: std::time::Duration::from_secs(60),
        ..CatalogConfig::default()
    };
    let (events, inbox) = channel(config.queue);
    let fed = plain.clone().with_events(events.clone());
    fed.write_status("before", &json!({"written_at_ms": 1, "summary": "active", "ranks": []}))
        .await
        .unwrap();
    inbox.sender.try_send(Message::Stop).unwrap();
    fed.write_status("after", &json!({"written_at_ms": 1, "summary": "active", "ranks": []}))
        .await
        .unwrap();
    inbox
        .sender
        .try_send(Message::Done {
            full: true,
            drops_through: u64::MAX,
        })
        .unwrap();
    let store_id = plain.store_id().await.unwrap();
    let CatalogStart::On(second) = Catalog::start(&config, inbox, plain.clone(), &store_id, None)
        .await
        .unwrap()
    else {
        panic!("off")
    };
    assert_eq!(second.action(), StartAction::Resync);
    let file = dir.path().join("c.sqlite3");
    let clean = || -> String {
        let connection =
            rusqlite::Connection::open_with_flags(&file, rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY).unwrap();
        connection
            .query_row("SELECT value FROM catalog WHERE key = 'clean_stop'", [], |row| {
                row.get(0)
            })
            .unwrap()
    };
    tokio::task::block_in_place(|| wait("the clean stop", &|| clean() == "1"));
    let runs: Vec<String> = {
        let connection =
            rusqlite::Connection::open_with_flags(&file, rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY).unwrap();
        let mut statement = connection.prepare("SELECT run_id FROM runs ORDER BY run_id").unwrap();
        let runs = statement
            .query_map([], |row| row.get(0))
            .unwrap()
            .map(Result::unwrap)
            .collect();
        runs
    };
    assert_eq!(
        runs,
        ["after", "before"],
        "the event after the stop was applied, not dropped"
    );
    fed.write_status("late", &json!({"written_at_ms": 1})).await.unwrap();
    assert_eq!(events.stale(), 1, "an offer after the stop is counted");
    second.stop().await;
}

/// The shared case `catalog_never_ahead_of_store`, with a put the store refuses while the catalog runs:
/// its event is never applied, so the catalog holds nothing the store does not; then a crash with only
/// the first put applied, and the next start's resync.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn catalog_never_ahead_of_store() {
    use serde_json::Value;
    let document: Value = serde_json::from_slice(
        &std::fs::read(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../sdk/tests/fixtures/wave_an/cases.json"),
        )
        .unwrap(),
    )
    .unwrap();
    let case = document["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|case| case["name"] == "catalog_never_ahead_of_store")
        .unwrap()
        .clone();
    let names = |value: &Value| -> Vec<String> {
        value
            .as_array()
            .unwrap()
            .iter()
            .map(|key| key.as_str().unwrap().to_string())
            .collect()
    };
    let puts = names(&case["input"]["puts"]);
    let committed = names(&case["input"]["committed"]);
    const ATTEMPT: i64 = 1_732_400_000_000;
    let relative = |key: &str| key.strip_prefix("root/runs/r-1/rank=0/").unwrap_or(key).to_string();
    let dir = tempfile::tempdir().unwrap();
    let store = Flaky::new();
    let (catalog, plain, fed) = start(dir.path(), store.clone(), std::time::Duration::from_secs(60)).await;
    tokio::task::block_in_place(|| wait("built", &|| ready(&catalog)));
    let put = |fed: Storage, key: String| async move {
        if key == "incidents.json" {
            return fed
                .write_incidents("r-1", 0, &json!({"attempt": ATTEMPT, "last_step": 99}))
                .await;
        }
        let name = key
            .strip_prefix(&format!("attempt={ATTEMPT}/part-"))
            .unwrap()
            .strip_suffix(".parquet")
            .unwrap()
            .to_string();
        let (first, last) = name.split_once('-').unwrap();
        let (first, last): (i64, i64) = (first.parse().unwrap(), last.parse().unwrap());
        fed.write_part("r-1", 0, ATTEMPT, &[steps(first..last + 1)], first, last)
            .await
            .map(|_| ())
    };
    let reader = catalog.reader();
    for key in &committed {
        put(fed.clone(), key.clone()).await.unwrap();
    }
    for key in puts.iter().filter(|key| !committed.contains(key)) {
        *store.fail_suffix.lock().unwrap() = Some(key.clone());
        assert!(put(fed.clone(), key.clone()).await.is_err());
    }
    *store.fail_suffix.lock().unwrap() = None;
    fed.write_status("sentinel", &json!({"written_at_ms": 1}))
        .await
        .unwrap();
    tokio::task::block_in_place(|| wait("the sentinel", &|| reader.run("sentinel").unwrap().is_some()));
    let held_while_running: Vec<String> = reader
        .file_keys("r-1", 0)
        .unwrap()
        .iter()
        .map(|key| relative(key))
        .collect();
    assert_eq!(held_while_running, committed, "a refused put is never in the catalog");
    assert!(reader.report("r-1", 0).unwrap().is_none());
    catalog.halt().await;
    for key in puts.iter().filter(|key| !committed.contains(key)) {
        put(fed.clone(), key.clone()).await.unwrap();
    }
    let held = {
        let connection = rusqlite::Connection::open_with_flags(
            dir.path().join("c.sqlite3"),
            rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY,
        )
        .unwrap();
        let mut keys: Vec<String> = connection
            .prepare("SELECT key FROM files WHERE run_id = 'r-1' ORDER BY key")
            .unwrap()
            .query_map([], |row| row.get::<_, String>(0))
            .unwrap()
            .map(|key| relative(&key.unwrap()))
            .collect();
        let reports: i64 = connection
            .query_row("SELECT count(*) FROM reports WHERE run_id = 'r-1'", [], |row| {
                row.get(0)
            })
            .unwrap();
        if reports > 0 {
            keys.push("incidents.json".to_string());
        }
        keys
    };
    let mut stored: Vec<String> = plain
        .rank_objects("r-1", 0)
        .await
        .unwrap()
        .iter()
        .map(|object| relative(object.location.as_ref()))
        .collect();
    if plain.read_incidents("r-1", 0).await.unwrap().is_some() {
        stored.push("incidents.json".to_string());
    }
    let ahead: Vec<&String> = held.iter().filter(|key| !stored.contains(key)).collect();
    let behind: Vec<&String> = stored.iter().filter(|key| !held.contains(key)).collect();
    assert_eq!(json!(held), case["expect"]["after_crash"]);
    assert_eq!(json!(ahead), case["expect"]["ahead_of_store"]);
    assert_eq!(json!(behind), case["expect"]["behind_store"]);
    let (catalog, _plain, _fed) = start(dir.path(), store.clone(), std::time::Duration::from_secs(60)).await;
    assert_eq!(catalog.action(), super::StartAction::Resync);
    tokio::task::block_in_place(|| wait("resynced", &|| ready(&catalog)));
    let reader = catalog.reader();
    let mut after: Vec<String> = reader
        .file_keys("r-1", 0)
        .unwrap()
        .iter()
        .map(|key| relative(key))
        .collect();
    if reader.report("r-1", 0).unwrap().is_some() {
        after.push("incidents.json".to_string());
    }
    assert_eq!(json!(after), case["expect"]["after_resync"]);
    catalog.stop().await;
}

/// The thread holds the lock beside the file until it ends: halted by the flag a dropped catalog sets
/// (here with no message to wake it, as when its channel was full), it keeps the lock until a message
/// wakes it, then ends and lets the file go.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_writer_thread_holds_the_lock_until_it_ends() {
    use super::{Catalog, CatalogConfig, CatalogSetting, CatalogStart, OffReason};
    let dir = tempfile::tempdir().unwrap();
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let (catalog, plain, fed) = start(dir.path(), store, std::time::Duration::from_secs(60)).await;
    tokio::task::block_in_place(|| wait("built", &|| ready(&catalog)));
    let shared = Arc::clone(&catalog.shared);
    shared.halt.store(true, Ordering::SeqCst);
    let mut catalog = catalog;
    catalog.ticker.abort();
    let thread = catalog.writer.take().unwrap();
    std::mem::forget(catalog);
    let config = CatalogConfig {
        setting: CatalogSetting::Path(dir.path().join("c.sqlite3")),
        ..CatalogConfig::default()
    };
    let store_id = plain.store_id().await.unwrap();
    let try_start = || async {
        let (_events, inbox) = channel(4);
        Catalog::start(&config, inbox, plain.clone(), &store_id, None)
            .await
            .unwrap()
    };
    match try_start().await {
        CatalogStart::Off { reason, .. } => assert_eq!(reason, OffReason::Locked, "the waiting thread holds the lock"),
        CatalogStart::On(_) => panic!("a second writer while the first can still write"),
    }
    fed.write_status("wake", &json!({"written_at_ms": 1})).await.unwrap();
    tokio::task::spawn_blocking(move || thread.join().unwrap())
        .await
        .unwrap();
    match try_start().await {
        CatalogStart::On(next) => next.stop().await,
        CatalogStart::Off { line, .. } => panic!("{line}"),
    }
}

/// The folder the catalog's default place needs is made private (mode 0700), as the temporary folder it falls back to
/// is (`prepare_tmp_folder`), whatever the umask. Until Dec 6, 2026 it was made with the default mode, 0755 under the
/// usual umask of 022 (AUDIT.md B-16).
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_state_folder_made_for_the_catalog_is_private() {
    use super::place::{Place, PlaceFrom};
    use super::{Catalog, CatalogConfig, CatalogStart};
    use std::os::unix::fs::PermissionsExt;
    let dir = tempfile::tempdir().unwrap();
    let plain = Storage::from_url(dir.path().join("store").to_str().unwrap()).unwrap();
    let store_id = plain.store_id().await.unwrap();
    let config = CatalogConfig::default();
    let (_events, inbox) = channel(config.queue);
    let folder = dir.path().join("state").join("tensorquill");
    let place = Place::File {
        path: folder.join("c.sqlite3"),
        from: PlaceFrom::State,
    };
    let started = Catalog::start_at(&config, inbox, plain, &store_id, place)
        .await
        .unwrap();
    assert!(matches!(started, CatalogStart::On(_)));
    for made in [dir.path().join("state"), folder] {
        let mode = std::fs::metadata(&made).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o700, "{}", made.display());
    }
}

/// A producer can acquire a channel permit before the receiver closes and enqueue after it drains.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_manifest_sent_on_a_reserved_permit_after_the_stop_drain_is_recovered() {
    let dir = tempfile::tempdir().unwrap();
    let store = Arc::new(InMemory::new());
    let tick = std::time::Duration::from_secs(60);
    let (catalog, plain, fed) = start(dir.path(), store.clone(), tick).await;
    tokio::task::block_in_place(|| wait("built", &|| ready(&catalog)));
    let pending = fed.pending_manifest("r").unwrap();
    let text = r#"{"name":"late"}"#;
    plain.write_manifest_text("r", text.into()).await.unwrap();
    let permit = catalog.sender.clone().try_reserve_owned().unwrap();
    let event = Message::Event {
        event: CatalogEvent::Manifest {
            run_id: "r".into(),
            document: text.into(),
        },
        seq: catalog.shared.next_seq(),
        at_ms: 1,
    };
    let (drained, signal) = tokio::sync::oneshot::channel();
    let (resume, paused) = std::sync::mpsc::channel();
    *catalog.shared.after_drain.lock().unwrap() = Some((drained, paused));
    let stopping = tokio::spawn(catalog.stop());
    signal.await.unwrap();
    permit.send(event);
    pending.finish();
    resume.send(()).unwrap();
    stopping.await.unwrap();

    let (next, _, _) = start(dir.path(), store, tick).await;
    tokio::task::block_in_place(|| wait("ready", &|| ready(&next)));
    let seen = next.reader().run("r").unwrap().and_then(|r| r.manifest_json);
    assert_eq!(seen.as_deref(), Some(text));
    next.stop().await;
}

/// Dropping the awaiting task does not cancel a staged rename on the store's blocking pool.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_cancelled_manifest_can_land_after_the_last_resync() {
    let dir = tempfile::tempdir().unwrap();
    let store = Arc::new(InMemory::new());
    let tick = std::time::Duration::from_secs(60);
    let (catalog, plain, fed) = start(dir.path(), store.clone(), tick).await;
    tokio::task::block_in_place(|| wait("built", &|| ready(&catalog)));
    let first = r#"{"name":"first"}"#;
    let late = r#"{"name":"late"}"#;
    fed.write_manifest_text("r", first.into()).await.unwrap();
    drop(fed.pending_manifest("r").unwrap());
    assert_eq!(catalog.status().stale, 1);
    fed.write_status("r", &json!({"written_at_ms":1})).await.unwrap();
    tokio::task::block_in_place(|| wait("last resync", &|| catalog.status().stale == 0));
    let seen = catalog.reader().run("r").unwrap().unwrap();
    assert_eq!(seen.manifest_json.as_deref(), Some(first));
    // The background write finishes with no remaining sender to offer the event.
    plain.write_manifest_text("r", late.into()).await.unwrap();
    catalog.stop().await;

    let (next, _, _) = start(dir.path(), store, tick).await;
    tokio::task::block_in_place(|| wait("ready", &|| ready(&next)));
    let seen = next.reader().run("r").unwrap().unwrap();
    assert_eq!(seen.manifest_json.as_deref(), Some(late));
    next.stop().await;
}
