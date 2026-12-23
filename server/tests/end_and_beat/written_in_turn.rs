//! What the judge gives while a status pass is writing: a status made before it never lands on the one that has it, the
//! judge is answered once its cross-rank object is on the store, and the pass that lets a finished run go keeps the run
//! until what the judge gave is in its status. And what a sender waits for at its end when the store does not take the
//! status that has it.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use object_store::memory::InMemory;
use object_store::path::Path as StorePath;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, PutMultipartOptions, PutOptions,
    PutPayload,
};
use tensorquill_server::judge::JudgeIntake;
use tokio::sync::Notify;

use super::*;

/// A store in memory that can pause a lookup or status write, refuse status writes or fail the next status read.
#[derive(Debug, Default)]
struct HeldStatus {
    inner: InMemory,
    hold_lookup: AtomicBool,
    hold_next: AtomicBool,
    refuse_read: AtomicBool,
    refuse_report: AtomicBool,
    refuse_earlier: AtomicBool,
    unjudged_reads: AtomicUsize,
    refuse: AtomicBool,
    fail_after_put: AtomicBool,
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
        if at.filename() == Some("watchdog.json")
            && self.refuse.load(Ordering::SeqCst)
            && !self.fail_after_put.load(Ordering::SeqCst)
        {
            return Err(object_store::Error::Generic {
                store: "HeldStatus",
                source: "refused".into(),
            });
        }
        let result = self.inner.put_opts(at, body, opts).await?;
        if at.filename() == Some("watchdog.json") && self.fail_after_put.swap(false, Ordering::SeqCst) {
            return Err(object_store::Error::Generic {
                store: "HeldStatus",
                source: "sync failed after replacement".into(),
            });
        }
        Ok(result)
    }
    async fn put_multipart_opts(
        &self,
        at: &StorePath,
        opts: PutMultipartOptions,
    ) -> object_store::Result<Box<dyn MultipartUpload>> {
        self.inner.put_multipart_opts(at, opts).await
    }
    async fn get_opts(&self, at: &StorePath, opts: GetOptions) -> object_store::Result<GetResult> {
        if at.filename() == Some("watchdog.json") && self.refuse_read.swap(false, Ordering::SeqCst) {
            return Err(object_store::Error::Generic {
                store: "HeldStatus",
                source: "cannot read the last status".into(),
            });
        }
        if at.as_ref().ends_with("rank=1/incidents.json") {
            self.unjudged_reads.fetch_add(1, Ordering::SeqCst);
        }
        if (at.as_ref().ends_with("rank=0/incidents.json") && self.refuse_report.load(Ordering::SeqCst))
            || (at.as_ref().ends_with("rank=2/incidents.json") && self.refuse_earlier.load(Ordering::SeqCst))
        {
            return Err(object_store::Error::Generic {
                store: "HeldStatus",
                source: "report unavailable".into(),
            });
        }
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
        if self.hold_lookup.swap(false, Ordering::SeqCst) {
            self.came.notify_one();
            self.through.notified().await;
        }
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

#[tokio::test]
async fn a_repeated_key_cannot_make_a_stored_comparison_unreadable() {
    let (store, run) = (Arc::new(HeldStatus::default()), "comparison-depth");
    let (ingest, storage) = one_rank(&store, run, false).await;
    let later = |depth| {
        let first = format!("{}0{}", "[".repeat(depth), "]".repeat(depth));
        format!(r#"{{"x":{first},"x":0,"n":18446744073709551617}}"#)
    };
    let body = |later, duplicates| {
        format!(r#"{{"replica":null,"duplicate_batches":{duplicates},"ranks_compared":[],"later":{later}}}"#)
            .into_bytes()
    };

    // The status nests the first field inside cross_rank_unread and the other inside an incident.
    // The generated incident has its own class, so the original class is only stored at the input depth.
    let duplicates = |depth| format!(r#"{{"extra":{},"class":{}}}"#, later(depth), later(124));
    ingest
        .put_cross_rank_text(run, body(later(124), duplicates(123)))
        .await
        .unwrap();
    let before = storage.read_status(run).await.unwrap().unwrap();
    assert_eq!(before["cross_rank_unread"]["later"]["x"], 0);
    assert_eq!(before["duplicate_batches"]["extra"]["x"], 0);
    assert_eq!(before["duplicate_batches"]["class"]["x"], 0);
    assert_eq!(before["incidents"][0]["class"], "invariant");
    // A status sorts its keys, and the server's reader takes an object that begins with this name for text holding
    // another value: a status written with it was not read back, and the next write dropped the comparison.
    let reserved = "$serde_json::private::RawValue";
    let within = format!(r#"{{"a":1,"{reserved}":"x"}}"#);
    let rest = r#""duplicate_batches":null,"ranks_compared":[0]"#;
    let top = format!(r#"{{{rest},"replica":null,"{reserved}":"123","id":18446744073709551617}}"#);
    let top_inner = format!(r#"{rest},"replica":null,"id":18446744073709551617"#);
    let drift = r#""steps":[],"replica_drift":[],"tolerance":0.1"#;
    let replica = format!(r#"{{{rest},"replica":{{{drift},"{reserved}":"1"}}}}"#);
    for (key, text) in [
        ("later", body(later(125), "null".to_string())),
        ("duplicate_batches", body("null".to_string(), duplicates(124))),
        (reserved, top.into_bytes()),
        (reserved, body(within.clone(), "null".to_string())),
        (reserved, body("null".to_string(), within)),
        (reserved, replica.into_bytes()),
        // Written first, the reader put the value its text held in the object's place, or called the body no JSON.
        (reserved, body(format!(r#"{{"{reserved}":"123"}}"#), "null".to_string())),
        (
            reserved,
            body(format!(r#"{{"{reserved}":"x","a":1}}"#), "null".to_string()),
        ),
        (
            reserved,
            format!(r#"{{"{reserved}":"{{{}}}"}}"#, top_inner.replace('"', "\\\"")).into_bytes(),
        ),
    ] {
        let refusal = ingest.put_cross_rank_text(run, text).await.unwrap_err();
        assert_eq!(refusal.status, 400);
        assert!(refusal.message.contains(key), "{}", refusal.message);
        assert_eq!(storage.read_status(run).await.unwrap(), Some(before.clone()));
    }
    let given = json!({"duplicate_batches": null, "ranks_compared": [0], "replica": null, "later": [{reserved: 1}]});
    let refusal = ingest.put_cross_rank(run, given).await.unwrap_err();
    assert_eq!(refusal.status, 400);
    assert!(refusal.message.contains(reserved), "{}", refusal.message);
    assert_eq!(storage.read_status(run).await.unwrap(), Some(before));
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

/// A stop begins during the judge's lookup. Even if the last writes fail, an object accepted during that
/// lookup must already be in the store when the judge hears back.
#[tokio::test]
async fn a_comparison_in_progress_at_stop_survives_failed_final_writes() {
    let (store, run) = (Arc::new(HeldStatus::default()), "compared-at-stop");
    let (ingest, storage) = one_rank(&store, run, false).await;
    ingest.write_watchdog().await;
    store.hold_lookup.store(true, Ordering::SeqCst);
    let mut give = ingest.put_cross_rank(run, cross_rank());
    assert!(futures::poll!(&mut give).is_pending());
    tokio::time::timeout(BOUND, store.came.notified()).await.unwrap();
    let mut stop = Box::pin(ingest.stop([]));
    assert!(futures::poll!(&mut stop).is_pending());
    store.through.notify_one();
    give.await.unwrap();
    let at_response = storage.read_status(run).await.unwrap().unwrap();
    assert_eq!(at_response["duplicate_batches"], duplicates());
    store.refuse.store(true, Ordering::SeqCst);
    stop.await.unwrap();
    store.refuse.store(false, Ordering::SeqCst);
    let again = Ingest::new(
        Storage::new(store, "".into()),
        IngestConfig {
            judge_intake: true,
            ..let_go_config()
        },
    );
    again.restore_watchdog().await.unwrap();
    again.write_watchdog().await;
    let status = storage.read_status(run).await.unwrap().unwrap();
    assert_eq!(status["duplicate_batches"], duplicates());
}

#[tokio::test]
async fn with_status_writes_off_only_rank_reports_can_be_kept() {
    let (store, run) = (Arc::new(HeldStatus::default()), "no-status-file");
    let (_, storage) = one_rank(&store, run, false).await;
    let ingest = Ingest::new(
        Storage::new(store, "".into()),
        IngestConfig {
            judge_intake: true,
            watchdog_interval: Duration::ZERO,
            ..let_go_config()
        },
    );
    assert_eq!(ingest.put_cross_rank(run, json!({})).await.unwrap_err().status, 400);
    assert_eq!(
        ingest.put_cross_rank("absent", cross_rank()).await.unwrap_err().status,
        404
    );
    ingest.put_report(run, 0, report(run, None)).await.unwrap();
    assert!(storage.read_incidents_text(run, 0).await.unwrap().is_some());
    let refusal = ingest.put_cross_rank(run, cross_rank()).await.unwrap_err();
    assert_eq!((refusal.status, refusal.code), (503, "watchdog_disabled"));
    assert!(storage.read_status(run).await.unwrap().is_none());
}

/// A failed write requires the judge to give the object again. A pass must never publish a refused object.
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
    assert!(status.get("duplicate_batches").is_none());
    assert_eq!(status["ranks_compared"], json!([]));
    ingest.put_cross_rank(run, cross_rank()).await.unwrap();
    let status = storage.read_status(run).await.unwrap().unwrap();
    assert_eq!(status["duplicate_batches"], duplicates());
}

#[tokio::test]
async fn a_failed_sync_does_not_leave_a_refused_comparison_on_the_store() {
    for outage in [true, false] {
        let (store, run) = (Arc::new(HeldStatus::default()), "lost-reply");
        let (ingest, storage) = one_rank(&store, run, true).await;
        let previous = json!({"duplicate_batches":null,"ranks_compared":[0],"replica":null,"later":"old"});
        ingest.put_cross_rank(run, previous).await.unwrap();
        store.fail_after_put.store(true, Ordering::SeqCst);
        store.refuse.store(outage, Ordering::SeqCst);
        store.hold_next.store(true, Ordering::SeqCst);
        let mut give = ingest.put_cross_rank(run, cross_rank());
        assert!(futures::poll!(&mut give).is_pending());
        tokio::time::timeout(BOUND, store.came.notified()).await.unwrap();
        if !outage {
            ingest.folder_lines(run, 0, 3, 0).await.unwrap();
        }
        let mut pass = Box::pin(ingest.write_watchdog());
        assert!(futures::poll!(&mut pass).is_pending());
        store.through.notify_one();
        assert_eq!(give.await.unwrap_err().status, 503);
        let check = |status: Value| {
            assert_eq!(status["ranks_compared"], json!([0]));
            assert_eq!(status["cross_rank_unread"], json!({"later":"old"}));
            assert!(status.get("duplicate_batches").is_none());
        };
        check(ingest.watchdog_statuses()[run].clone());
        if !outage {
            check(storage.read_status(run).await.unwrap().unwrap());
        }
        store.refuse.store(false, Ordering::SeqCst);
        pass.await;
        let status = storage.read_status(run).await.unwrap().unwrap();
        if !outage {
            assert_eq!(status["ranks"][0]["lines_skipped"], 3);
        }
        check(status);
        ingest.stop([]).await.unwrap();
        let again = Ingest::new(
            storage.clone(),
            IngestConfig {
                judge_intake: true,
                ..let_go_config()
            },
        );
        again.restore_watchdog().await.unwrap();
        again.put_report(run, 0, report(run, None)).await.unwrap();
        again.write_watchdog().await;
        check(storage.read_status(run).await.unwrap().unwrap());
    }
}

#[tokio::test]
async fn one_unreadable_report_does_not_hide_a_clean_end_or_clear_an_incident() {
    let (store, run) = (Arc::new(HeldStatus::default()), "bad-report");
    let (ingest, storage) = one_rank(&store, run, false).await;
    ingest
        .put_report(run, 0, report(run, Some("loss_spike")))
        .await
        .unwrap();
    let comparison = json!({"duplicate_batches":null,"ranks_compared":[0],"replica":null});
    ingest.put_cross_rank(run, comparison).await.unwrap();
    let again = Ingest::new(
        storage.clone(),
        IngestConfig {
            judge_intake: true,
            ..let_go_config()
        },
    );
    again.restore_watchdog().await.unwrap();
    store.refuse_report.store(true, Ordering::SeqCst);
    again
        .folder_end(run, 0, Some(RankEnd::closed("closed", None)), Some(ATTEMPT))
        .await
        .unwrap();
    assert_eq!(again.watchdog_statuses()[run]["summary"], "finished");
    again.write_watchdog().await;
    let status = storage.read_status(run).await.unwrap().unwrap();
    assert_eq!(status["summary"], "finished");
    assert_eq!(status["run_state"]["state"], "unhealthy");
    assert!(status["run_state"].to_string().contains("loss_spike"));
    assert_eq!(status["ranks_compared"], json!([0]));
    again.put_cross_rank(run, cross_rank()).await.unwrap();
    assert_eq!(
        storage.read_status(run).await.unwrap().unwrap()["duplicate_batches"],
        duplicates()
    );
    store.refuse_report.store(false, Ordering::SeqCst);
    again.write_watchdog().await;
    let restored = storage.read_status(run).await.unwrap().unwrap();
    assert!(restored["run_state"].to_string().contains("loss_spike"));
    assert!(!restored["run_state"].to_string().contains("ranks_unknown"));
}

#[tokio::test]
async fn an_unreadable_earlier_rank_keeps_health_uncertain_until_a_successful_read() {
    use super::earlier_attempts::{finished_rank, judge_rank};
    for incident in [true, false] {
        let (store, run) = (Arc::new(HeldStatus::default()), "earlier-outage");
        let storage = Storage::new(store.clone(), "".into());
        let start = || {
            Ingest::new(
                storage.clone(),
                IngestConfig {
                    judge_intake: true,
                    ..let_go_config()
                },
            )
        };
        let ingest = start();
        for rank in 0..3 {
            finished_rank(&ingest, run, rank, 3, ATTEMPT, 0).await;
        }
        judge_rank(&ingest, run, 2, ATTEMPT, 0, incident).await;
        let resumed = ATTEMPT + 600_000;
        finished_rank(&ingest, run, 0, 1, resumed, 1).await;
        judge_rank(&ingest, run, 0, resumed, 1, false).await;
        ingest.write_watchdog().await;
        let expected = if incident { "unhealthy" } else { "healthy" };
        assert_eq!(
            storage.read_status(run).await.unwrap().unwrap()["run_state"]["state"],
            expected
        );

        store.refuse_earlier.store(true, Ordering::SeqCst);
        store.unjudged_reads.store(0, Ordering::SeqCst);
        let comparison = json!({"duplicate_batches":null,"ranks_compared":[0],"replica":null});
        ingest.put_cross_rank(run, comparison).await.unwrap();
        ingest.write_watchdog().await;
        ingest.stop([]).await.unwrap();
        assert_eq!(store.unjudged_reads.load(Ordering::SeqCst), 1);

        let again = start();
        again.restore_watchdog().await.unwrap();
        again.write_watchdog().await;
        let partial = storage.read_status(run).await.unwrap().unwrap();
        assert_eq!(partial["summary"], "finished");
        assert_eq!(partial["ranks_compared"], json!([0]));
        assert_eq!(
            partial["run_state"]["state"],
            if incident { "unhealthy" } else { "unknown" }
        );
        assert_eq!(partial["run_state"].to_string().contains("update_spike"), incident);
        store.refuse_earlier.store(false, Ordering::SeqCst);
        again.write_watchdog().await;
        let recovered = storage.read_status(run).await.unwrap().unwrap();
        assert_eq!(recovered["run_state"]["state"], expected);
        assert_eq!(recovered["run_state"].to_string().contains("update_spike"), incident);
        assert!(!recovered["run_state"].to_string().contains("reports_unavailable"));
    }
}

#[tokio::test]
async fn a_failed_comparison_lookup_leaves_a_forgotten_run_unheld() {
    let (store, run) = (Arc::new(HeldStatus::default()), "forgotten");
    let (ingest, storage) = one_rank(&store, run, true).await;
    ingest.write_watchdog().await;
    let again = Ingest::new(
        storage,
        IngestConfig {
            judge_intake: true,
            let_go_runs: 0,
            ..let_go_config()
        },
    );
    again.restore_watchdog().await.unwrap();
    assert_eq!(again.runs_held(), 0);
    store.refuse_read.store(true, Ordering::SeqCst);
    assert_eq!(again.put_cross_rank(run, cross_rank()).await.unwrap_err().status, 503);
    assert_eq!(again.runs_held(), 0);
    again.put_cross_rank(run, cross_rank()).await.unwrap();
}

/// A pass queued during a write sees only the last accepted object, even if it started building its
/// status before the store answered. A successful write cannot be overwritten by that pass either.
#[tokio::test]
async fn a_queued_pass_keeps_the_last_accepted_comparison_through_eviction_and_restart() {
    for refuse in [true, false] {
        let (store, run) = (Arc::new(HeldStatus::default()), "queued");
        let (ingest, storage) = one_rank(&store, run, true).await;
        let previous = json!({"duplicate_batches":null,"ranks_compared":[0],"replica":null,"later":"old"});
        ingest.put_cross_rank(run, previous).await.unwrap();
        store.hold_next.store(true, Ordering::SeqCst);
        let mut give = ingest.put_cross_rank(run, cross_rank());
        assert!(futures::poll!(&mut give).is_pending());
        tokio::time::timeout(BOUND, store.came.notified()).await.unwrap();
        let mut pass = Box::pin(ingest.write_watchdog());
        assert!(futures::poll!(&mut pass).is_pending());
        assert_eq!(ingest.watchdog_statuses()[run]["ranks_compared"], json!([0]));
        store.refuse.store(refuse, Ordering::SeqCst);
        store.through.notify_one();
        if refuse {
            assert_eq!(give.await.unwrap_err().status, 503);
        } else {
            give.await.unwrap();
        }
        store.refuse.store(false, Ordering::SeqCst);
        pass.await;
        let check = |status: Value| {
            if refuse {
                assert_eq!(status["ranks_compared"], json!([0]));
                assert_eq!(status["cross_rank_unread"], json!({"later":"old"}));
                assert!(status.get("duplicate_batches").is_none());
            } else {
                assert_eq!(status["duplicate_batches"], duplicates());
                assert!(status.get("cross_rank_unread").is_none());
            }
        };
        check(storage.read_status(run).await.unwrap().unwrap());
        ingest.write_watchdog().await;
        assert!(!ingest.watchdog_statuses().contains_key(run));
        ingest.put_report(run, 0, report(run, None)).await.unwrap();
        ingest.write_watchdog().await;
        check(storage.read_status(run).await.unwrap().unwrap());
        let again = Ingest::new(
            Storage::new(store, "".into()),
            IngestConfig {
                judge_intake: true,
                ..let_go_config()
            },
        );
        again.restore_watchdog().await.unwrap();
        again.put_report(run, 0, report(run, Some("loss_spike"))).await.unwrap();
        again.write_watchdog().await;
        check(storage.read_status(run).await.unwrap().unwrap());
        again.put_cross_rank(run, cross_rank()).await.unwrap();
        assert_eq!(
            storage.read_status(run).await.unwrap().unwrap()["duplicate_batches"],
            duplicates()
        );
    }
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

/// Shutdown starts after the batch acknowledgement but before the clean half-close. Kill the server
/// after the response ends, while the last status pass still waits for a background task.
#[tokio::test]
async fn a_flight_end_during_stop_outlives_a_kill_before_the_last_pass() {
    let (store, run) = (Arc::new(HeldStatus::default()), "ended-at-stop");
    let server = start_over(store.clone(), let_go_config()).await;
    let end = json!({"state":"closed","outcome":"closed"});
    let meta = meta_of(run, 0, &(0..5), 50, ATTEMPT, Some(&end));
    let messages = msgs_of(run, 0, batch_of(run, 0, ATTEMPT, 0..5), &meta, true);
    let Open { sender, mut acks } = open_stream(&server.address, messages, 1).await;
    server.ingest.write_watchdog().await;
    let (_hold, waiting) = oneshot::channel::<()>();
    let mut stop = Box::pin(server.ingest.stop([tokio::spawn(async move {
        let _ = waiting.await;
    })]));
    assert!(futures::poll!(&mut stop).is_pending());
    drop(sender);
    assert!(tokio::time::timeout(BOUND, acks.next()).await.unwrap().is_none());
    assert_eq!(entry(&server, run)["ended"]["state"], "closed");
    drop(stop);
    drop(server);

    let again = Ingest::new(Storage::new(store, "".into()), let_go_config());
    again.restore_watchdog().await.unwrap();
    assert_eq!(again.watchdog_statuses()[run]["ranks"][0]["ended"]["state"], "closed");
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
