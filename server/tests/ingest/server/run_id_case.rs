//! Run IDs that differ only in the case of a letter, on a store that folds case (a local folder on macOS by default):
//! `runs/run-a` and `runs/RUN-A` are one folder there, so the second run is refused before anything of it is taken, by
//! name and with the reason. Until Dec 22, 2026 it was taken: its rows were stored in the first run's folder, judged
//! against the first run's and answered as the first run's, and its status replaced the first run's.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use futures::future::BoxFuture;
use futures::FutureExt;
use object_store::memory::InMemory;
use object_store::path::Path as StorePath;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, PutMultipartOptions, PutOptions,
    PutPayload, PutResult as StorePut,
};

use super::*;

use tensorquill_server::judge::JudgeIntake;

const OTHER: &str = "RUN-A";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ManifestFault {
    Refused,
    LostReply,
    Unreadable,
}

/// A store in memory that folds the case of its names as such a disk does: a name asked for in another case is the one
/// first written.
#[derive(Debug, Default)]
struct Folding {
    inner: InMemory,
    fail_case_check: AtomicBool,
    fail_order: AtomicBool,
    land_order: AtomicBool,
    order_checks: AtomicUsize,
    block_manifest: bool,
    manifest_fault: Option<ManifestFault>,
    manifest_checks: AtomicUsize,
    run_listings: AtomicUsize,
    /// Every folder and object by its path in lower case, as it was first written.
    named: std::sync::Mutex<HashMap<String, StorePath>>,
}

impl std::fmt::Display for Folding {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Folding")
    }
}

impl Folding {
    fn found(&self, asked: &StorePath, write: bool) -> StorePath {
        let mut named = self.named.lock().unwrap();
        let mut found = StorePath::default();
        for part in asked.parts() {
            let path = found.join(part);
            let lower = path.as_ref().to_ascii_lowercase();
            found = match named.get(&lower) {
                Some(first) => first.clone(),
                None if write => named.entry(lower).or_insert(path).clone(),
                None => path,
            };
        }
        found
    }
}

impl ObjectStore for Folding {
    fn put_opts<'a, 'b, 'c>(
        &'a self,
        at: &'b StorePath,
        payload: PutPayload,
        opts: PutOptions,
    ) -> BoxFuture<'c, object_store::Result<StorePut>>
    where
        'a: 'c,
        'b: 'c,
        Self: 'c,
    {
        async move {
            if at.filename() == Some("run.json") {
                if self.block_manifest {
                    return std::future::pending().await;
                }
                if let Some(fault) = self.manifest_fault {
                    if fault == ManifestFault::LostReply {
                        self.inner.put_opts(&self.found(at, true), payload, opts).await?;
                    }
                    return Err(object_store::Error::Generic {
                        store: "Folding",
                        source: "manifest write failed".into(),
                    });
                }
            }
            if at.filename() == Some("attempts.json") && self.fail_order.swap(false, Ordering::SeqCst) {
                if self.land_order.load(Ordering::SeqCst) {
                    self.inner.put_opts(&self.found(at, true), payload, opts).await?;
                }
                return Err(object_store::Error::Generic {
                    store: "Folding",
                    source: "order write failed".into(),
                });
            }
            self.inner.put_opts(&self.found(at, true), payload, opts).await
        }
        .boxed()
    }

    fn put_multipart_opts<'a, 'b, 'c>(
        &'a self,
        at: &'b StorePath,
        opts: PutMultipartOptions,
    ) -> BoxFuture<'c, object_store::Result<Box<dyn MultipartUpload>>>
    where
        'a: 'c,
        'b: 'c,
        Self: 'c,
    {
        async move { self.inner.put_multipart_opts(&self.found(at, true), opts).await }.boxed()
    }

    fn get_opts<'a, 'b, 'c>(
        &'a self,
        at: &'b StorePath,
        opts: GetOptions,
    ) -> BoxFuture<'c, object_store::Result<GetResult>>
    where
        'a: 'c,
        'b: 'c,
        Self: 'c,
    {
        if opts.head && at.filename() == Some("attempts.json") {
            self.order_checks.fetch_add(1, Ordering::SeqCst);
        }
        if opts.head && at.filename() == Some("run.json") {
            self.manifest_checks.fetch_add(1, Ordering::SeqCst);
            if self.manifest_fault == Some(ManifestFault::Unreadable) {
                return async {
                    Err(object_store::Error::Generic {
                        store: "Folding",
                        source: "manifest read failed".into(),
                    })
                }
                .boxed();
            }
        }
        if opts.head && at.as_ref() == "STORE.JSON" && self.fail_case_check.swap(false, Ordering::SeqCst) {
            return async {
                Err(object_store::Error::Generic {
                    store: "Folding",
                    source: "temporary read error".into(),
                })
            }
            .boxed();
        }
        async move { self.inner.get_opts(&self.found(at, false), opts).await }.boxed()
    }

    fn delete_stream(
        &self,
        at: BoxStream<'static, object_store::Result<StorePath>>,
    ) -> BoxStream<'static, object_store::Result<StorePath>> {
        self.inner.delete_stream(at)
    }

    fn list(&self, prefix: Option<&StorePath>) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        self.inner.list(prefix.map(|prefix| self.found(prefix, false)).as_ref())
    }

    fn list_with_delimiter<'a, 'b, 'c>(
        &'a self,
        prefix: Option<&'b StorePath>,
    ) -> BoxFuture<'c, object_store::Result<ListResult>>
    where
        'a: 'c,
        'b: 'c,
        Self: 'c,
    {
        if prefix.is_some_and(|p| p.as_ref() == "runs") {
            self.run_listings.fetch_add(1, Ordering::SeqCst);
        }
        async move {
            let prefix = prefix.map(|prefix| self.found(prefix, false));
            self.inner.list_with_delimiter(prefix.as_ref()).await
        }
        .boxed()
    }

    fn copy_opts<'a, 'b, 'd, 'c>(
        &'a self,
        from: &'b StorePath,
        to: &'d StorePath,
        opts: CopyOptions,
    ) -> BoxFuture<'c, object_store::Result<()>>
    where
        'a: 'c,
        'b: 'c,
        'd: 'c,
        Self: 'c,
    {
        async move {
            self.inner
                .copy_opts(&self.found(from, false), &self.found(to, true), opts)
                .await
        }
        .boxed()
    }
}

/// Steps of rank 0 of `run`, with their proof columns, and the metadata they go with.
fn rows_of(run: &str, steps: std::ops::Range<i64>) -> (RecordBatch, String) {
    let (start, end) = (steps.start, steps.end);
    let batch = batch(0, steps);
    let mut columns = batch.columns().to_vec();
    columns[1] = Arc::new(StringArray::from(vec![run; batch.num_rows()]));
    let batch = RecordBatch::try_new(batch.schema(), columns).unwrap();
    let metadata = v3_metadata(run, 0, start, end, batch.num_rows()).to_string();
    (proved(&batch, start, end), metadata)
}

/// Sends steps of `run` on a stream of its own and ends it: `Ok` once they are stored, or the refusal.
async fn send(server: &TestServer, run: &str, steps: std::ops::Range<i64>) -> Result<(), String> {
    let (batch, metadata) = rows_of(run, steps);
    let mut put = crate::lane_aa3_support::open(&server.address, run, 0, batch.schema()).await;
    put.send_meta(batch, &metadata).await;
    match tokio::time::timeout(SLOW_BOUND, put.reply()).await.expect("no reply") {
        Ok(_) => Ok(()),
        Err(status) => Err(format!("{:?}: {}", status.code(), status.message())),
    }
}

async fn beat(server: &TestServer, run: &str) -> Result<(), String> {
    let body = serde_json::json!({"run_id": run, "rank": 0, "phase": "train", "interval_seconds": 15.0}).to_string();
    let mut answers = match client(server).await.do_action(Action::new("heartbeat", body)).await {
        Ok(answers) => answers,
        Err(error) => return Err(error.to_string()),
    };
    match answers.next().await {
        Some(Err(error)) => Err(error.to_string()),
        _ => Ok(()),
    }
}

/// A server on `store` that stores every batch as it comes, the store's ID read first as the binary reads it before it
/// listens.
async fn started(store: Arc<dyn ObjectStore>) -> TestServer {
    started_with(store, manual()).await
}

async fn started_with(store: Arc<dyn ObjectStore>, config: IngestConfig) -> TestServer {
    let config = IngestConfig {
        flush_steps: 1,
        ..config
    };
    let server = start_on(store, config, None).await;
    server.ingest.store_id().await.unwrap();
    server
}

/// The folders directly under `runs/`, as written.
async fn run_folders(store: &Arc<dyn ObjectStore>) -> Vec<String> {
    let listed = store.list_with_delimiter(Some(&StorePath::from("runs"))).await.unwrap();
    listed
        .common_prefixes
        .iter()
        .map(|folder| folder.filename().unwrap().to_string())
        .collect()
}

#[tokio::test]
async fn a_second_run_id_that_shares_the_firsts_folder_is_refused_and_leaves_the_first_as_it_was() {
    refused_beside_the_first(Arc::new(Folding::default())).await;
}

/// The same on this machine's own disk, where it folds case (macOS by default, not Linux).
#[tokio::test]
async fn a_second_run_id_is_refused_on_a_local_disk_that_folds_case() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::create_dir(dir.path().join("Folds")).unwrap();
    if !dir.path().join("fOLDS").exists() {
        eprintln!("not run: this disk tells the cases of a letter apart");
        return;
    }
    let store = Arc::new(LocalFileSystem::new_with_prefix(dir.path()).unwrap());
    refused_beside_the_first(store).await;

    #[cfg(unix)]
    for manifest in [false, true] {
        use std::os::unix::fs::PermissionsExt;
        let temp = tempfile::tempdir().unwrap();
        let store = Arc::new(LocalFileSystem::new_with_prefix(temp.path()).unwrap());
        let server = unwatched(store.clone()).await;
        let folder = temp.path().join("runs").join(RUN);
        std::fs::create_dir_all(&folder).unwrap();
        std::fs::set_permissions(&folder, std::fs::Permissions::from_mode(0o555)).unwrap();
        if std::fs::File::create(folder.join("probe")).is_ok() {
            eprintln!("not run: this user can write to a read-only folder");
            return;
        }
        if manifest {
            query_with_manifest(&server, serde_json::json!({"run_id": RUN})).await;
        } else {
            assert!(send(&server, RUN, 0..1)
                .await
                .unwrap_err()
                .contains("cannot write the attempt order"));
        }
        std::fs::set_permissions(&folder, std::fs::Permissions::from_mode(0o755)).unwrap();
        assert!(folder.read_dir().unwrap().next().is_none());
        assert!(send(&server, OTHER, 0..1).await.unwrap_err().contains(RUN));
        send(&server, RUN, 0..1).await.unwrap();
        let restarted = unwatched(store).await;
        assert!(send(&restarted, OTHER, 1..2).await.unwrap_err().contains(RUN));
        send(&restarted, RUN, 1..2).await.unwrap();
    }
}

async fn refused_beside_the_first(store: Arc<dyn ObjectStore>) {
    let storage = Storage::new(store.clone(), "".into());
    // The first pass learns of `run-a` from its stream, the second, a server started again, from its folder.
    for steps in [0..3, 3..6] {
        let server = started(store.clone()).await;
        if steps.start == 0 {
            send(&server, RUN, steps.clone()).await.unwrap();
        }
        let refused = send(&server, OTHER, 7..9).await.expect_err("the second run was taken");
        assert!(refused.starts_with("InvalidArgument"), "{refused}");
        assert!(refused.contains(OTHER) && refused.contains(RUN), "{refused}");
        let refused = beat(&server, OTHER).await.expect_err("the second run's beat was taken");
        assert!(refused.contains(OTHER) && refused.contains(RUN), "{refused}");
        let (batch, metadata) = rows_of(OTHER, 7..9);
        let mut folder = server.ingest.folder_rows(OTHER, 0).unwrap();
        let refused = folder
            .put(batch, metadata.as_bytes())
            .await
            .expect_err("taken from a folder");
        assert_eq!(refused.code(), Code::InvalidArgument);

        // The first run goes on, and its status is its own.
        send(&server, RUN, steps.clone()).await.unwrap();
        beat(&server, RUN).await.unwrap();
        server.ingest.write_watchdog().await;
        // A folder's rank with no beat file is told to the watchdog with nothing asked of the store first; its run's
        // status is not written over the first run's either.
        server
            .ingest
            .folder_liveness(OTHER, 0, Some("no beat file"))
            .await
            .unwrap();
        server.ingest.write_watchdog().await;
        assert_eq!(run_folders(&store).await, [RUN]);
        assert_eq!(storage.read_status(RUN).await.unwrap().unwrap()["run_id"], RUN);
        let mut stored = Vec::new();
        for part in storage.rank_parts(RUN, 0).await.unwrap() {
            for rows in storage.read_part(&part.location).await.unwrap() {
                let step = rows.column_by_name("step").unwrap();
                stored.extend_from_slice(step.as_any().downcast_ref::<Int64Array>().unwrap().values());
            }
        }
        stored.sort_unstable();
        assert_eq!(stored, (0..steps.end).collect::<Vec<_>>());
    }
}

/// Rank 0's report at step 2, as the judge gives it for `run`.
fn report_of(run: &str) -> Vec<u8> {
    serde_json::json!({
        "schema_version": 1, "source": "tensorquill-server", "engine": "python", "run_id": run, "rank": 0,
        "attempt": 0, "last_step": 2, "incidents": [], "not_checked": [], "kind_checks": {},
    })
    .to_string()
    .into_bytes()
}

/// What the judge gives for such a run is refused as its rows are, and leaves the first run's report and status as they
/// were. Until Dec 22, 2026 its report was stored over the first run's, and its cross-rank object was answered `503` at
/// each call, with a status of it that no pass could write.
#[tokio::test]
async fn what_the_judge_gives_for_such_a_run_is_refused_and_leaves_the_first_as_it_was() {
    let store: Arc<dyn ObjectStore> = Arc::new(Folding::default());
    let config = IngestConfig {
        flush_steps: 1,
        judge_intake: true,
        ..manual()
    };
    let server = start_on(store.clone(), config, None).await;
    server.ingest.store_id().await.unwrap();
    let compared = serde_json::json!({"duplicate_batches": null, "ranks_compared": [0], "replica": null});

    // With nothing stored of either there is no such run, and the call does not make the folder this run's.
    let absent = server.ingest.put_report(OTHER, 0, report_of(OTHER)).await.unwrap_err();
    assert_eq!(absent.status, 404, "{absent:?}");
    let absent = server.ingest.put_cross_rank(OTHER, compared.clone()).await.unwrap_err();
    assert_eq!(absent.status, 404, "{absent:?}");

    send(&server, RUN, 0..3).await.unwrap();
    server.ingest.put_report(RUN, 0, report_of(RUN)).await.unwrap();
    server.ingest.put_cross_rank(RUN, compared.clone()).await.unwrap();
    let sent = send(&server, OTHER, 7..9).await.unwrap_err();
    let report = server.ingest.put_report(OTHER, 0, report_of(OTHER)).await;
    let cross_rank = server.ingest.put_cross_rank(OTHER, compared).await;
    for (what, answer) in [("report", report), ("cross-rank object", cross_rank)] {
        let refusal = answer.expect_err(what);
        assert_eq!(
            (refusal.status, refusal.code),
            (400, "bad_request"),
            "{what}: {refusal:?}"
        );
        assert_eq!(format!("InvalidArgument: {}", refusal.message), sent, "{what}");
    }
    let stored = store
        .get(&StorePath::from(format!("runs/{RUN}/rank=0/incidents.json")))
        .await;
    let stored: serde_json::Value = serde_json::from_slice(&stored.unwrap().bytes().await.unwrap()).unwrap();
    assert_eq!(stored["run_id"], RUN);
    assert_eq!(server.ingest.watchdog_statuses().into_keys().collect::<Vec<_>>(), [RUN]);
}

/// Two streams that open at once, each the first of its run: one is taken, whichever it is, and the other refused.
#[tokio::test]
async fn of_two_such_runs_that_start_at_once_one_is_taken() {
    let store = Arc::new(Folding::default());
    let server = started(store.clone()).await;
    let (one, two) = tokio::join!(send(&server, RUN, 0..3), send(&server, OTHER, 0..3));
    let refused = [one, two].into_iter().filter_map(Result::err).collect::<Vec<_>>();
    assert!(
        refused.len() == 1 && refused[0].starts_with("InvalidArgument"),
        "{refused:?}"
    );
    assert_eq!(run_folders(&(store as Arc<dyn ObjectStore>)).await.len(), 1);
}

#[tokio::test]
async fn a_failed_case_check_must_be_retried_before_writing_runs() {
    let store = Arc::new(Folding::default());
    let storage = Storage::new(store.clone(), "".into());
    store.fail_case_check.store(true, Ordering::SeqCst);
    let first = storage.store_id().await;
    storage.store_id().await.unwrap();
    storage
        .write_status(RUN, &serde_json::json!({"run_id": RUN}))
        .await
        .unwrap();
    let alias = storage.write_status(OTHER, &serde_json::json!({"run_id": OTHER})).await;
    assert_eq!(storage.read_status(RUN).await.unwrap().unwrap()["run_id"], RUN);
    assert!(alias.is_err());
    assert!(first.unwrap_err().to_string().contains("temporary read error"));
}

async fn unwatched(store: Arc<dyn ObjectStore>) -> TestServer {
    started_with(
        store,
        IngestConfig {
            watchdog_interval: Duration::ZERO,
            ..manual()
        },
    )
    .await
}

#[tokio::test]
async fn a_stream_that_stored_nothing_leaves_its_folder_free() {
    let store = Arc::new(Folding::default());
    let server = unwatched(store.clone()).await;
    assert!(open(&server, 0).await.finish().await.is_empty());
    assert_eq!(store.run_listings.load(Ordering::SeqCst), 1);
    assert_eq!(store.order_checks.load(Ordering::SeqCst), 0);
    assert!(run_folders(&(store.clone() as Arc<dyn ObjectStore>)).await.is_empty());
    send(&server, OTHER, 0..1).await.unwrap();
    assert_eq!(run_folders(&(store as Arc<dyn ObjectStore>)).await, [OTHER]);
    assert!(!server.ingest.watchdog_statuses().contains_key(RUN));
}

#[tokio::test]
async fn only_the_last_empty_stream_releases_the_name_even_on_disconnect() {
    let server = unwatched(Arc::new(Folding::default())).await;
    let first = open(&server, 0).await;
    let sender = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(1)
        .enable_all()
        .build()
        .unwrap();
    let address = server.address.clone();
    let _second = sender
        .spawn(async move { open_at(&address, RUN, 1, None).await })
        .await
        .unwrap();
    until("both descriptors", || server.ingest.messages_received() == 2).await;
    assert!(first.finish().await.is_empty());
    assert!(send(&server, OTHER, 0..1).await.unwrap_err().contains(RUN));
    let errors = server.ingest.stream_errors();
    sender.shutdown_background();
    until("the second stream to disconnect", || {
        server.ingest.stream_errors() > errors
    })
    .await;
    send(&server, OTHER, 0..1).await.unwrap();
}

#[tokio::test]
async fn an_empty_close_cannot_release_a_heartbeat_or_another_streams_write() {
    for heartbeat in [false, true] {
        let server = unwatched(Arc::new(Folding::default())).await;
        let empty = open(&server, 0).await;
        until("the empty stream to open", || server.ingest.messages_received() == 1).await;
        if heartbeat {
            beat(&server, RUN).await.unwrap();
        } else {
            send(&server, RUN, 0..1).await.unwrap();
        }
        assert!(empty.finish().await.is_empty());
        assert!(send(&server, OTHER, 0..1).await.unwrap_err().contains(RUN));
    }
}

#[tokio::test]
async fn a_rejected_batch_with_no_run_data_leaves_its_name_free() {
    let store = Arc::new(Folding::default());
    let server = unwatched(store.clone()).await;
    let mut rejected = open(&server, 0).await;
    rejected
        .send_with_metadata(batch(0, 0..1), "bad metadata".to_string())
        .await;
    assert_eq!(rejected.ack().await, Err(Code::InvalidArgument));
    assert!(run_folders(&(store as Arc<dyn ObjectStore>)).await.is_empty());
    send(&server, OTHER, 0..1).await.unwrap();
}

#[tokio::test]
async fn a_failed_first_write_keeps_the_name_if_it_landed() {
    for landed in [true, false] {
        let store = Arc::new(Folding::default());
        let server = unwatched(store.clone()).await;
        store.fail_order.store(true, Ordering::SeqCst);
        store.land_order.store(landed, Ordering::SeqCst);
        assert!(send(&server, RUN, 0..1)
            .await
            .unwrap_err()
            .contains("order write failed"));
        let alias = send(&server, OTHER, 0..1).await;
        assert_eq!(store.run_listings.load(Ordering::SeqCst), 1);
        assert_eq!(store.order_checks.load(Ordering::SeqCst), 1);
        if landed {
            assert!(alias.unwrap_err().contains(RUN));
            assert_eq!(run_folders(&(store as Arc<dyn ObjectStore>)).await, [RUN]);
        } else {
            alias.unwrap();
            assert_eq!(run_folders(&(store as Arc<dyn ObjectStore>)).await, [OTHER]);
            assert!(!server.ingest.watchdog_statuses().contains_key(RUN));
        }
    }
}

#[tokio::test]
async fn a_store_question_reserves_the_name_only_for_a_sender_that_claims_an_attempt() {
    for sender in [true, false] {
        let server = unwatched(Arc::new(Folding::default())).await;
        let mut put = open(&server, 0).await;
        let mut metadata = v3_metadata(RUN, 0, 0, 0, 0);
        if sender {
            metadata["sender_attempt"] = 7.into();
        }
        super::keepalive_answer::send_empty(&put, metadata.to_string());
        assert_eq!(put.ack().await, Ok(0));
        assert!(send(&server, OTHER, 0..1).await.unwrap_err().contains(RUN));
        assert!(put.finish().await.is_empty());
        let alias = send(&server, OTHER, 0..1).await;
        if sender {
            assert!(alias.unwrap_err().contains(RUN));
        } else {
            alias.unwrap();
            assert!(!server.ingest.watchdog_statuses().contains_key(RUN));
        }
    }
}

async fn query_with_manifest(server: &TestServer, manifest: serde_json::Value) {
    let mut put = open(server, 0).await;
    let mut metadata = v3_metadata(RUN, 0, 0, 0, 0);
    metadata["run_manifest"] = manifest;
    super::keepalive_answer::send_empty(&put, metadata.to_string());
    assert_eq!(put.ack().await, Ok(0));
    assert!(send(server, OTHER, 0..1).await.unwrap_err().contains(RUN));
    assert!(put.finish().await.is_empty());
}

#[tokio::test]
async fn only_a_stored_manifest_keeps_the_name_after_an_anonymous_query() {
    for rejected in [
        serde_json::json!({"run_id": "another-run"}),
        serde_json::json!("not an object"),
        serde_json::json!({"run_id": RUN, "config": "x".repeat(70_000)}),
    ] {
        let store = Arc::new(Folding::default());
        let server = unwatched(store.clone()).await;
        query_with_manifest(&server, rejected).await;
        assert_eq!(store.manifest_checks.load(Ordering::SeqCst), 0);
        assert_eq!(store.run_listings.load(Ordering::SeqCst), 1);
        assert!(run_folders(&(store as Arc<dyn ObjectStore>)).await.is_empty());
        send(&server, OTHER, 0..1).await.unwrap();
        assert!(!server.ingest.watchdog_statuses().contains_key(RUN));
    }
    let store = Arc::new(Folding::default());
    let server = unwatched(store.clone()).await;
    query_with_manifest(&server, serde_json::json!({"run_id": RUN})).await;
    assert_eq!(store.manifest_checks.load(Ordering::SeqCst), 0);
    assert!(send(&server, OTHER, 0..1).await.unwrap_err().contains(RUN));
    assert_eq!(run_folders(&(store as Arc<dyn ObjectStore>)).await, [RUN]);
}

#[tokio::test]
async fn a_failed_manifest_write_releases_the_name_only_when_the_manifest_is_absent() {
    use ManifestFault::*;
    for fault in [Refused, LostReply, Unreadable] {
        let store = Arc::new(Folding {
            manifest_fault: Some(fault),
            ..Folding::default()
        });
        let server = unwatched(store.clone()).await;
        query_with_manifest(&server, serde_json::json!({"run_id": RUN})).await;
        let alias = send(&server, OTHER, 0..1).await;
        if fault == Refused {
            alias.unwrap();
        } else {
            assert!(alias.unwrap_err().contains(RUN));
        }
        assert_eq!(store.manifest_checks.load(Ordering::SeqCst), 1);
        assert_eq!(store.run_listings.load(Ordering::SeqCst), 1);
        let folders = run_folders(&(store as Arc<dyn ObjectStore>)).await;
        match fault {
            Refused => assert_eq!(folders, [OTHER]),
            LostReply => assert_eq!(folders, [RUN]),
            Unreadable => assert!(folders.is_empty()),
        }
    }
}

#[tokio::test]
async fn cancelling_a_pending_manifest_write_keeps_the_name() {
    let store = Arc::new(Folding {
        block_manifest: true,
        ..Folding::default()
    });
    let storage = Storage::new(store, "".into());
    storage.store_id().await.unwrap();
    let manifest = serde_json::json!({"run_id": RUN});
    {
        let mut writing = std::pin::pin!(storage.write_manifest(RUN, &manifest));
        assert!(futures::poll!(&mut writing).is_pending());
        assert!(storage.own_folder(OTHER).is_err());
    }
    assert!(storage.own_folder(OTHER).is_err());
}

/// A store that tells the cases of a letter apart keeps such runs in two folders, as before.
#[tokio::test]
async fn where_the_store_tells_cases_apart_both_runs_are_taken() {
    let store = TestStore::new();
    let server = started(store.clone()).await;
    send(&server, RUN, 0..3).await.unwrap();
    send(&server, OTHER, 0..3).await.unwrap();
    beat(&server, OTHER).await.unwrap();
    assert_eq!(run_folders(&(store as Arc<dyn ObjectStore>)).await, [OTHER, RUN]);
}
