//! What the judge gives while a status pass is writing: a status made before it never lands on the one that has it, the
//! judge is answered once its cross-rank object is on the store, and the pass that lets a finished run go keeps the run
//! until what the judge gave is in its status. And what a sender waits for at its end when the store does not take the
//! status that has it.

use std::sync::atomic::{AtomicBool, Ordering};

use object_store::memory::InMemory;
use object_store::path::Path as StorePath;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, PutMultipartOptions, PutOptions,
    PutPayload,
};
use tensorquill_server::judge::JudgeIntake;
use tokio::sync::Notify;

use super::*;

/// A store in memory that, when asked to, holds the next write of a `watchdog.json` back until it is let through, or
/// refuses every one.
#[derive(Debug, Default)]
struct HeldStatus {
    inner: InMemory,
    hold_next: AtomicBool,
    refuse: AtomicBool,
    came: Notify,
    through: Notify,
}

impl std::fmt::Display for HeldStatus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "HeldStatus")
    }
}

#[async_trait::async_trait]
impl ObjectStore for HeldStatus {
    async fn put_opts(
        &self,
        at: &StorePath,
        body: PutPayload,
        opts: PutOptions,
    ) -> object_store::Result<object_store::PutResult> {
        if at.filename() == Some("watchdog.json") && self.hold_next.swap(false, Ordering::SeqCst) {
            self.came.notify_one();
            self.through.notified().await;
        }
        if at.filename() == Some("watchdog.json") && self.refuse.load(Ordering::SeqCst) {
            return Err(object_store::Error::Generic {
                store: "HeldStatus",
                source: "refused".into(),
            });
        }
        self.inner.put_opts(at, body, opts).await
    }
    async fn put_multipart_opts(
        &self,
        at: &StorePath,
        opts: PutMultipartOptions,
    ) -> object_store::Result<Box<dyn MultipartUpload>> {
        self.inner.put_multipart_opts(at, opts).await
    }
    async fn get_opts(&self, at: &StorePath, opts: GetOptions) -> object_store::Result<GetResult> {
        self.inner.get_opts(at, opts).await
    }
    fn delete_stream(
        &self,
        at: BoxStream<'static, object_store::Result<StorePath>>,
    ) -> BoxStream<'static, object_store::Result<StorePath>> {
        self.inner.delete_stream(at)
    }
    fn list(&self, prefix: Option<&StorePath>) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        self.inner.list(prefix)
    }
    async fn list_with_delimiter(&self, prefix: Option<&StorePath>) -> object_store::Result<ListResult> {
        self.inner.list_with_delimiter(prefix).await
    }
    async fn copy_opts(&self, from: &StorePath, to: &StorePath, opts: CopyOptions) -> object_store::Result<()> {
        self.inner.copy_opts(from, to, opts).await
    }
}

/// A report of rank 0 that stops at its last step, with one incident of `kind`, or with none.
fn report(run: &str, kind: Option<&str>) -> Vec<u8> {
    let incidents: Vec<Value> = kind
        .iter()
        .map(|kind| json!({"kind": kind, "severity": "critical", "steps": [4, 4]}))
        .collect();
    json!({"schema_version": 1, "source": "tensorquill-server", "engine": "python", "run_id": run, "rank": 0,
           "attempt": ATTEMPT, "last_step": 4, "incidents": incidents, "not_checked": [], "kind_checks": {}})
    .to_string()
    .into_bytes()
}

/// A run of one rank with five rows stored, over `store`: finished and let go of at the next pass, or with no word of
/// its end.
async fn one_rank(store: &Arc<HeldStatus>, run: &str, finished: bool) -> (Arc<Ingest>, Storage) {
    let config = IngestConfig {
        judge_intake: true,
        ..let_go_config()
    };
    let ingest = Ingest::new(Storage::new(store.clone(), "".into()), config);
    let mut rows = ingest.folder_rows(run, 0).unwrap();
    rows.put(batch_of(run, 0, ATTEMPT, 0..5), fmeta(run, 0, &(0..5), 50).as_bytes())
        .await
        .unwrap();
    rows.close().await.unwrap();
    ingest.folder_beat(run, 0, &beat_of(run, 0, ATTEMPT, 5)).await.unwrap();
    if finished {
        ingest
            .folder_end(run, 0, Some(RankEnd::closed("closed", None)), Some(ATTEMPT))
            .await
            .unwrap();
    }
    (ingest, Storage::new(store.clone(), "".into()))
}

/// A pass over the ingest, stopped in its write of the run's status.
async fn pass_held(store: &Arc<HeldStatus>, ingest: &Arc<Ingest>) -> tokio::task::JoinHandle<()> {
    store.hold_next.store(true, Ordering::SeqCst);
    let passing = ingest.clone();
    let pass = tokio::spawn(async move { passing.write_watchdog().await });
    tokio::time::timeout(BOUND, store.came.notified())
        .await
        .expect("the pass wrote no status");
    pass
}

fn duplicates() -> Value {
    json!({"severity": "critical", "ranks": [0, 1]})
}

fn cross_rank() -> Value {
    json!({"duplicate_batches": duplicates(), "ranks_compared": [0, 1], "replica": null})
}

/// Gives the run's cross-rank object while a pass is held in its write of the run's status, then lets the pass go on
/// and waits for the judge's answer.
async fn give_during_a_pass(store: &Arc<HeldStatus>, ingest: &Arc<Ingest>, run: &'static str) {
    let pass = pass_held(store, ingest).await;
    let giving = ingest.clone();
    let mut given = tokio::spawn(async move { giving.put_cross_rank(run, cross_rank()).await });
    // Time for the object to be taken while the pass is held: the answer waits for a status that has it, and so for
    // the pass.
    let early = tokio::time::timeout(Duration::from_secs(1), &mut given).await;
    store.through.notify_one();
    pass.await.unwrap();
    match early {
        Ok(answered) => answered,
        Err(_) => tokio::time::timeout(BOUND, given)
            .await
            .expect("the judge is not answered"),
    }
    .unwrap()
    .unwrap();
}

/// The status a pass was writing when the judge gave its cross-rank object, made before the object came, does not land
/// on the one written with it: once the judge is answered the store has the object.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_status_made_before_the_judge_s_object_does_not_land_on_the_one_that_has_it() {
    let (store, run) = (Arc::new(HeldStatus::default()), "compared-during-a-pass");
    let (ingest, storage) = one_rank(&store, run, false).await;
    give_during_a_pass(&store, &ingest, run).await;
    let status = storage.read_status(run).await.unwrap().unwrap();
    assert_eq!(status["duplicate_batches"], duplicates(), "answered as taken");
}

/// A cross-rank object whose status the store refuses is not answered as taken: `503 store_unavailable`, for the judge
/// to give it again. The next pass that can write has it all the same.
#[tokio::test]
async fn a_cross_rank_object_whose_status_is_not_written_is_not_taken() {
    let (store, run) = (Arc::new(HeldStatus::default()), "compared-and-refused");
    let (ingest, storage) = one_rank(&store, run, false).await;
    store.refuse.store(true, Ordering::SeqCst);
    let refusal = ingest.put_cross_rank(run, cross_rank()).await.unwrap_err();
    assert_eq!(
        (refusal.status, refusal.code),
        (503, "store_unavailable"),
        "{refusal:?}"
    );
    store.refuse.store(false, Ordering::SeqCst);
    ingest.write_watchdog().await;
    let status = storage.read_status(run).await.unwrap().unwrap();
    assert_eq!(status["duplicate_batches"], duplicates());
}

/// A report answered as taken while the pass that lets its finished run go is writing the run's status: the judge is
/// not kept waiting for the pass, and the run is kept until a status has the report's incident, then let go of.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_report_given_while_a_pass_lets_the_run_go_reaches_its_status() {
    let (store, run) = (Arc::new(HeldStatus::default()), "judged-while-let-go");
    let (ingest, storage) = one_rank(&store, run, true).await;
    ingest.put_report(run, 0, report(run, None)).await.unwrap();
    let pass = pass_held(&store, &ingest).await;
    tokio::time::timeout(BOUND, ingest.put_report(run, 0, report(run, Some("loss_spike"))))
        .await
        .expect("the judge waited for the pass")
        .unwrap();
    assert!(!pass.is_finished());
    store.through.notify_one();
    pass.await.unwrap();
    for _ in 0..3 {
        ingest.write_watchdog().await;
    }
    let status = storage.read_status(run).await.unwrap().unwrap();
    assert_eq!(status["run_state"]["state"], "unhealthy", "{}", status["run_state"]);
    assert!(
        !ingest.watchdog_statuses().contains_key(run),
        "the run is never let go of"
    );
}

/// The same for a cross-rank object: in the run's status once the judge is answered, and still there once the run is
/// let go of.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_cross_rank_object_given_while_a_pass_lets_the_run_go_is_in_its_status() {
    let (store, run) = (Arc::new(HeldStatus::default()), "compared-while-let-go");
    let (ingest, storage) = one_rank(&store, run, true).await;
    give_during_a_pass(&store, &ingest, run).await;
    let status = storage.read_status(run).await.unwrap().unwrap();
    assert_eq!(status["duplicate_batches"], duplicates(), "answered as taken");
    for _ in 0..3 {
        ingest.write_watchdog().await;
    }
    let status = storage.read_status(run).await.unwrap().unwrap();
    assert_eq!(status["duplicate_batches"], duplicates(), "three passes later");
    assert!(
        !ingest.watchdog_statuses().contains_key(run),
        "the run is never let go of"
    );
}

/// A rank's end is on the store when its sender is answered, but a store that does not take the status does not hold the
/// sender: it is answered while the write still stands, and when it was refused. The next status has the end all the
/// same. The SDK's `close()` waits five seconds for all of it.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_status_that_is_not_written_does_not_hold_a_sender_at_its_end() {
    for (what, refused) in [("the write stands still", false), ("the store refuses it", true)] {
        let (store, run) = (Arc::new(HeldStatus::default()), "ended-unwritten");
        let server = start_over(store.clone(), let_go_config()).await;
        store.hold_next.store(!refused, Ordering::SeqCst);
        store.refuse.store(refused, Ordering::SeqCst);
        tokio::time::timeout(Duration::from_secs(10), finish_rank(&server, run, 0, ATTEMPT))
            .await
            .unwrap_or_else(|_| panic!("{what}: the sender still waits for its end"));
        assert_eq!(entry(&server, run)["state"], "finished", "{what}");
        let storage = Storage::new(store.clone(), "".into());
        assert_eq!(storage.read_status(run).await.unwrap(), None, "{what}");
        store.refuse.store(false, Ordering::SeqCst);
        store.through.notify_one();
        server.ingest.write_watchdog().await;
        let status = storage.read_status(run).await.unwrap().unwrap();
        assert_eq!(status["ranks"][0]["ended"]["state"], "closed", "{what}: {status}");
    }
}
