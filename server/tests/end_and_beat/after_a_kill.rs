//! What a server killed between two status passes had learned, after a restart on its store: a rank and a run first
//! seen since the last status, and a cross-rank object the judge was told is taken. A server is killed here by
//! dropping it: nothing of it is written after that, and no status pass runs on a clock, only when a test asks.

use tensorquill_server::judge::JudgeIntake;

use super::*;

/// The defaults (a status file, the silence floor of 300 s), each row stored at once, with the judge's intake on.
fn by_hand() -> IngestConfig {
    IngestConfig {
        flush_steps: 1,
        flush_interval: Duration::from_secs(3600),
        judge_intake: true,
        ..IngestConfig::default()
    }
}

/// Steps 0 to 4 of `rank` of a job of `world_size` ranks, stored.
async fn give(ingest: &Arc<Ingest>, run: &str, rank: i32, world_size: i32) {
    let mut metadata: Value = serde_json::from_str(&fmeta(run, rank, &(0..5), 50)).unwrap();
    metadata["world_size"] = json!(world_size);
    let mut rows = ingest.folder_rows(run, rank).unwrap();
    rows.put(batch_of(run, rank, ATTEMPT, 0..5), metadata.to_string().as_bytes())
        .await
        .unwrap();
    rows.close().await.unwrap();
}

/// Steps 5 to 7 of `rank` from the job started again with `world_size` ranks, stored, on a stream that then ends.
async fn started_again(server: &Server, run: &str, rank: i32, world_size: i32) {
    let mut metadata: Value = serde_json::from_str(&meta_of(run, rank, &(5..8), 80, RESUMED, None)).unwrap();
    metadata["world_size"] = json!(world_size);
    let rows = msgs_of(
        run,
        rank,
        batch_of(run, rank, RESUMED, 5..8),
        &metadata.to_string(),
        true,
    );
    let (_, ended) = put(&server.address, rows).await;
    assert!(ended.is_none(), "{ended:?}");
}

/// The run's status as a pass writes it now.
async fn written(server: &Server, root: &Path, run: &str) -> Value {
    server.ingest.write_watchdog().await;
    serde_json::from_str(&status_text(root, run)).unwrap()
}

fn has_status(root: &Path, run: &str) -> bool {
    root.join("runs").join(run).join("watchdog.json").exists()
}

fn duplicates() -> Value {
    json!({"duplicate_batches": {"severity": "critical", "ranks": [0, 1]}, "ranks_compared": [0, 1], "replica": null})
}

/// The attempts of the run's rank 0 first seen `hours` ago, as the store says it.
fn first_seen(root: &Path, run: &str, hours: i64) {
    let path = root.join("runs").join(run).join("rank=0/attempts.json");
    let mut document: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    for attempt in document["attempts"].as_array_mut().unwrap() {
        attempt["first_seen_ms"] = json!(attempt["first_seen_ms"].as_i64().unwrap() - hours * 3_600_000);
    }
    std::fs::write(path, document.to_string()).unwrap();
}

/// What the run's status on the store says of `rank`'s end, null when it has none.
fn stored_end(root: &Path, run: &str, rank: i32) -> Value {
    if !has_status(root, run) {
        return Value::Null;
    }
    let status: Value = serde_json::from_str(&status_text(root, run)).unwrap();
    let ranks = status["ranks"].as_array().unwrap();
    let entry = ranks.iter().find(|entry| entry["rank"] == rank);
    entry.map_or(Value::Null, |entry| entry["ended"]["state"].clone())
}

/// Ends `rank` as `finish_rank` does. Its end is on the store when the sender is answered, unless the sender was held for
/// a second, the longest it is held: the write then goes on by itself, as it may on a slow machine, and is waited for here.
/// No status pass runs that would write the end in its place.
async fn finish_rank_written(server: &Server, root: &Path, run: &str, rank: i32) {
    let asked = Instant::now();
    finish_rank(server, run, rank, ATTEMPT).await;
    if asked.elapsed() >= Duration::from_secs(1) {
        until("the end on the store", || stored_end(root, run, rank) == "closed").await;
    }
}

/// A sender whose close returned gave its rank's end, and the server took it: a kill before the next pass does not make
/// the finished run one whose rank was lost.
#[tokio::test]
async fn a_clean_end_outlives_a_kill() {
    let (dir, run) = (tempfile::tempdir().unwrap(), "killed-after-the-end");
    let first = start(dir.path(), by_hand()).await;
    give(&first.ingest, run, 0, 1).await;
    assert_eq!(written(&first, dir.path(), run).await["summary"], "active");
    finish_rank_written(&first, dir.path(), run, 0).await;
    drop(first);

    let again = start(dir.path(), by_hand()).await;
    again.ingest.restore_watchdog().await.unwrap();
    again.ingest.write_watchdog().await;
    let status: Value = serde_json::from_str(&status_text(dir.path(), run)).unwrap();
    let rank = &status["ranks"][0];
    assert_eq!(
        (&rank["state"], &rank["ended"]["state"]),
        (&json!("finished"), &json!("closed")),
        "after the restart"
    );
}

/// Ranks that end together are each answered with their own end on the store, or have it there soon after when they were
/// let go before it was written.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn ranks_that_end_together_each_have_their_end_on_the_store_when_answered() {
    let (dir, run) = (tempfile::tempdir().unwrap(), "ended-together");
    let server = start(dir.path(), by_hand()).await;
    let ends = (0..32).map(|rank| {
        let (server, root) = (&server, dir.path());
        async move {
            finish_rank_written(server, root, run, rank).await;
            assert_eq!(stored_end(root, run, rank), "closed", "rank {rank}");
        }
    });
    futures::future::join_all(ends).await;
}

/// A rank that connected after the last status, its rows stored, is not a rank that never connected: the restart
/// finds it in the store, at its attempt and its last stored step, its stream gone with the server as every other
/// rank's is.
#[tokio::test]
async fn a_rank_first_seen_after_the_last_status_is_taken_up_after_a_kill() {
    let (dir, run) = (tempfile::tempdir().unwrap(), "killed-second-rank");
    let config = || IngestConfig {
        silent_floor: Duration::from_millis(50),
        ..by_hand()
    };
    let first = start(dir.path(), config()).await;
    give(&first.ingest, run, 0, 2).await;
    until("rank 1 to be missing", || {
        first.ingest.watchdog_statuses()[run]["missing_ranks"] == json!([1])
    })
    .await;
    assert_eq!(ranks_named(&written(&first, dir.path(), run).await.to_string()), [0]);
    give(&first.ingest, run, 1, 2).await;
    drop(first);

    let again = start(dir.path(), config()).await;
    assert_eq!(again.ingest.restore_watchdog().await.unwrap(), 1);
    let status = written(&again, dir.path(), run).await;
    assert_eq!(status["missing_ranks"], json!([]), "rank 1 has five rows stored");
    assert_eq!(ranks_named(&status.to_string()), [0, 1]);
    let rank = &status["ranks"][1];
    assert_eq!(
        (&rank["attempt"], &rank["last_step"], &rank["stream"]),
        (&json!(ATTEMPT), &json!(4), &json!("dropped")),
        "{rank}"
    );
}

/// A job started again with more ranks than its last status counts: that status names every rank of the smaller job,
/// and the ranks new to the run, their rows stored, are taken up all the same, not listed as never connected once a
/// rank that is back says how many there are.
#[tokio::test]
async fn ranks_a_job_was_started_again_with_are_taken_up_after_a_kill() {
    let (dir, run) = (tempfile::tempdir().unwrap(), "killed-more-ranks");
    let config = || IngestConfig {
        silent_floor: Duration::from_millis(1),
        ..by_hand()
    };
    let first = start(dir.path(), config()).await;
    for rank in 0..2 {
        give(&first.ingest, run, rank, 2).await;
    }
    assert_eq!(ranks_named(&written(&first, dir.path(), run).await.to_string()), [0, 1]);
    for rank in 0..4 {
        started_again(&first, run, rank, 4).await;
    }
    drop(first);

    let again = start(dir.path(), config()).await;
    assert_eq!(again.ingest.restore_watchdog().await.unwrap(), 1);
    let status = written(&again, dir.path(), run).await;
    assert_eq!(
        ranks_named(&status.to_string()),
        [0, 1, 2, 3],
        "ranks 2 and 3 have rows stored"
    );
    let rank = &status["ranks"][3];
    assert_eq!(
        (&rank["attempt"], &rank["last_step"], &rank["stream"]),
        (&json!(RESUMED), &json!(7), &json!("dropped")),
        "{rank}"
    );
    started_again(&again, run, 0, 4).await;
    let status = written(&again, dir.path(), run).await;
    assert_eq!(
        (&status["world_size"], &status["missing_ranks"]),
        (&json!(4), &json!([])),
        "{status}"
    );
}

/// A finished job of four ranks started again with two, on a server that no longer remembers the run: its status names
/// the two, and a restart does not take up the other two, whose rows are of the job that finished, as ranks that
/// were lost.
#[tokio::test]
async fn ranks_a_job_was_started_again_without_are_left_alone_at_a_start() {
    let (dir, run) = (tempfile::tempdir().unwrap(), "started-again-with-fewer");
    let first = start(dir.path(), by_hand()).await;
    for rank in 0..4 {
        finish_rank(&first, run, rank, ATTEMPT).await;
    }
    assert_eq!(written(&first, dir.path(), run).await["summary"], "finished");
    drop(first);
    let forgetful = IngestConfig {
        let_go_runs: 0,
        ..by_hand()
    };
    let second = start(dir.path(), forgetful).await;
    assert_eq!(second.ingest.restore_watchdog().await.unwrap(), 0);
    for rank in 0..2 {
        started_again(&second, run, rank, 2).await;
    }
    assert_eq!(
        ranks_named(&written(&second, dir.path(), run).await.to_string()),
        [0, 1]
    );
    drop(second);

    let again = start(dir.path(), by_hand()).await;
    assert_eq!(again.ingest.restore_watchdog().await.unwrap(), 1);
    let status = written(&again, dir.path(), run).await;
    assert_eq!(ranks_named(&status.to_string()), [0, 1], "{status}");
}

/// A run whose first rows were stored after the last pass has no status to take it up from: the restart takes it up
/// from its ranks' folders, so its sender has the usual window to come back and the run is watched if it does not.
#[tokio::test]
async fn a_run_first_seen_after_the_last_status_is_watched_after_a_kill() {
    let (dir, run) = (tempfile::tempdir().unwrap(), "killed-new-run");
    let first = start(dir.path(), by_hand()).await;
    give(&first.ingest, run, 0, 1).await;
    drop(first);
    assert!(!has_status(dir.path(), run));

    let again = start(dir.path(), by_hand()).await;
    assert_eq!(again.ingest.restore_watchdog().await.unwrap(), 0, "no status was read");
    again.ingest.write_watchdog().await;
    assert!(has_status(dir.path(), run), "nobody watches the run");
    let status = written(&again, dir.path(), run).await;
    let rank = &status["ranks"][0];
    assert_eq!(
        (&rank["state"], &rank["attempt"], &rank["last_step"]),
        (&json!("reconnecting"), &json!(ATTEMPT), &json!(4)),
        "{rank}"
    );

    // Its sender comes back and ends: the rank is judged as any rank taken up again.
    finish_rank(&again, run, 0, ATTEMPT).await;
    let status = written(&again, dir.path(), run).await;
    assert_eq!(
        (&status["summary"], &status["ranks"][0]["last_step"]),
        (&json!("finished"), &json!(4)),
        "{status}"
    );
}

/// A rank that had only beaten when the server was killed has an order of attempts in the store and no rows: it is
/// taken up as a rank before its first step, and is not a rank that never connected.
#[tokio::test]
async fn a_rank_that_had_only_beaten_is_taken_up_after_a_kill() {
    let (dir, run) = (tempfile::tempdir().unwrap(), "killed-before-rows");
    let first = start(dir.path(), by_hand()).await;
    heartbeat(&first.address, run, 0, ATTEMPT).await;
    drop(first);

    let again = start(dir.path(), by_hand()).await;
    again.ingest.restore_watchdog().await.unwrap();
    let rank = written(&again, dir.path(), run).await["ranks"][0].clone();
    assert_eq!(
        (&rank["state"], &rank["attempt"], &rank["last_step"]),
        (&json!("reconnecting"), &json!(ATTEMPT), &Value::Null),
        "{rank}"
    );
}

/// A run with no status whose newest attempt was first seen longer ago than a run is watched for (`abandon`), as one
/// kept by a server with the status file off, is not taken up at a start: nothing would call it stopped now.
#[tokio::test]
async fn an_old_run_with_no_status_is_left_alone_at_a_start() {
    let (dir, run) = (tempfile::tempdir().unwrap(), "old-without-status");
    let first = start(dir.path(), by_hand()).await;
    give(&first.ingest, run, 0, 1).await;
    drop(first);
    first_seen(dir.path(), run, 100);

    let again = start(dir.path(), by_hand()).await;
    again.ingest.restore_watchdog().await.unwrap();
    again.ingest.write_watchdog().await;
    assert!(!has_status(dir.path(), run), "{}", status_text(dir.path(), run));
}

/// The judge is told its cross-rank object is taken once the run's status with it is on the store, so a kill before
/// the next pass does not lose it.
#[tokio::test]
async fn a_cross_rank_object_answered_as_taken_outlives_a_kill() {
    let (dir, run) = (tempfile::tempdir().unwrap(), "killed-cross-rank");
    let first = start(dir.path(), by_hand()).await;
    give(&first.ingest, run, 0, 1).await;
    written(&first, dir.path(), run).await;
    first.ingest.put_cross_rank(run, duplicates()).await.unwrap();
    drop(first);

    let again = start(dir.path(), by_hand()).await;
    again.ingest.restore_watchdog().await.unwrap();
    let status = written(&again, dir.path(), run).await;
    assert_eq!(
        status["duplicate_batches"],
        duplicates()["duplicate_batches"],
        "the status after the restart holds no duplicate_batches"
    );
}

/// A cross-rank object answered as taken is in the run's status also when the server held no status of the run: one
/// killed before its first pass, and one so old that the start left it alone, which then reads abandoned.
#[tokio::test]
async fn a_cross_rank_object_of_a_run_with_no_status_is_in_the_status_written_for_it() {
    for (run, hours) in [("cross-rank-new", 0), ("cross-rank-old", 100)] {
        let dir = tempfile::tempdir().unwrap();
        let first = start(dir.path(), by_hand()).await;
        give(&first.ingest, run, 0, 1).await;
        drop(first);
        first_seen(dir.path(), run, hours);

        let again = start(dir.path(), by_hand()).await;
        again.ingest.restore_watchdog().await.unwrap();
        again.ingest.put_cross_rank(run, duplicates()).await.unwrap();
        again.ingest.write_watchdog().await;
        assert!(
            has_status(dir.path(), run),
            "{run}: answered as taken, and the run has no status"
        );
        let status: Value = serde_json::from_str(&status_text(dir.path(), run)).unwrap();
        assert_eq!(
            status["duplicate_batches"],
            duplicates()["duplicate_batches"],
            "{run}: answered as taken, and not in the run's status"
        );
        assert_eq!(status["abandoned"], json!(hours > 0), "{run}: {status}");
    }
}

#[tokio::test]
async fn enabling_watchdog_recording_respects_ends_given_while_it_was_off() {
    let dir = tempfile::tempdir().unwrap();
    let first = start(dir.path(), config()).await;
    finish_rank(&first, "finished", 0, ATTEMPT).await;
    let end = json!({"state": "closed", "outcome": "closed"});
    let empty = msgs_of(
        "empty",
        0,
        batch("empty", 0..0),
        &metadata("empty", &(0..0), 0, true, Some(&end)),
        true,
    );
    assert!(put(&first.address, empty).await.1.is_none());
    assert_eq!(first.ingest.watchdog_statuses()["empty"]["summary"], "finished");
    first.ingest.stop([]).await.unwrap();
    drop(first);
    for run in ["finished", "empty"] {
        assert!(!has_status(dir.path(), run));
    }
    let again = start(dir.path(), by_hand()).await;
    again.ingest.restore_watchdog().await.unwrap();
    for (run, last) in [("finished", json!(4)), ("empty", Value::Null)] {
        let status = written(&again, dir.path(), run).await;
        assert_eq!(status["summary"], "finished", "{run}");
        assert_eq!(status["ranks"][0]["last_step"], last);
        assert_eq!(status["ranks"][0]["ended"]["state"], "closed");
        assert_eq!(status["incidents"], json!([]));
    }
}

#[tokio::test]
async fn only_a_folder_end_still_matching_its_owner_and_step_survives_disabled_recording() {
    let dir = tempfile::tempdir().unwrap();
    let first = start(dir.path(), config()).await;
    for run in ["closed", "withdrawn", "later-owner", "later-steps"] {
        give(&first.ingest, run, 0, 1).await;
        first
            .ingest
            .folder_end(run, 0, Some(RankEnd::closed("closed", None)), Some(ATTEMPT))
            .await
            .unwrap();
        assert!(!has_status(dir.path(), run));
    }
    first.ingest.folder_end("withdrawn", 0, None, None).await.unwrap();
    first
        .ingest
        .folder_beat("later-owner", 0, &beat_of("later-owner", 0, RESUMED, 1))
        .await
        .unwrap();
    let mut rows = first.ingest.folder_rows("later-steps", 0).unwrap();
    rows.put(
        batch_of("later-steps", 0, ATTEMPT, 5..8),
        fmeta("later-steps", 0, &(5..8), 80).as_bytes(),
    )
    .await
    .unwrap();
    rows.close().await.unwrap();
    drop(first);
    let again = start(dir.path(), by_hand()).await;
    again.ingest.restore_watchdog().await.unwrap();
    let statuses = again.ingest.watchdog_statuses();
    assert_eq!(statuses["closed"]["summary"], "finished");
    for run in ["withdrawn", "later-owner", "later-steps"] {
        assert_eq!(statuses[run]["ranks"][0]["state"], "reconnecting", "{run}");
        assert!(statuses[run]["ranks"][0]["ended"].is_null());
    }
}

#[tokio::test]
async fn an_abandoned_run_can_finish_when_restarted_with_recording_off() {
    let (dir, run) = (tempfile::tempdir().unwrap(), "abandoned");
    let first = start(
        dir.path(),
        IngestConfig {
            abandon_after: Duration::from_nanos(1),
            ..by_hand()
        },
    )
    .await;
    started_again(&first, run, 0, 1).await;
    until("the run is abandoned", || {
        first.ingest.watchdog_statuses()[run]["abandoned"] == true
    })
    .await;
    assert_eq!(written(&first, dir.path(), run).await["abandoned"], true);
    drop(first);

    let off = start(dir.path(), config()).await;
    off.ingest.restore_watchdog().await.unwrap();
    finish_rank(&off, run, 0, RESUMED + 1).await;
    drop(off);

    let again = start(dir.path(), by_hand()).await;
    again.ingest.restore_watchdog().await.unwrap();
    let status = written(&again, dir.path(), run).await;
    assert_eq!(status["ranks"][0]["attempt"], RESUMED + 1);
    assert_eq!(status["summary"], "finished");
}

#[tokio::test]
async fn the_end_of_a_reopened_run_survives_a_server_clock_set_back() {
    let (dir, run) = (tempfile::tempdir().unwrap(), "clock");
    let first = start(dir.path(), by_hand()).await;
    finish_rank_written(&first, dir.path(), run, 0).await;
    let mut old = written(&first, dir.path(), run).await;
    drop(first);
    old["written_at_ms"] = json!(old["written_at_ms"].as_i64().unwrap() + 3_600_000);
    std::fs::write(dir.path().join("runs").join(run).join("watchdog.json"), old.to_string()).unwrap();

    let off = start(dir.path(), config()).await;
    off.ingest.restore_watchdog().await.unwrap();
    finish_rank(&off, run, 0, RESUMED).await;
    drop(off);

    let again = start(dir.path(), by_hand()).await;
    again.ingest.restore_watchdog().await.unwrap();
    let status = written(&again, dir.path(), run).await;
    assert_eq!(status["ranks"][0]["attempt"], RESUMED);
    assert_eq!(status["summary"], "finished");
    drop(again);
    let settled = start(dir.path(), by_hand()).await;
    assert_eq!(settled.ingest.restore_watchdog().await.unwrap(), 0);
    assert!(settled.ingest.watchdog_statuses().is_empty());
}

#[tokio::test]
async fn a_damaged_report_from_an_earlier_rank_is_retried_after_restart() {
    use super::earlier_attempts::{finished_rank, judge_rank};
    for directory in [false, true] {
        let (dir, run) = (tempfile::tempdir().unwrap(), "smaller");
        let first = start(dir.path(), by_hand()).await;
        for rank in 0..3 {
            finished_rank(&first.ingest, run, rank, 3, ATTEMPT, 0).await;
        }
        judge_rank(&first.ingest, run, 1, ATTEMPT, 0, true).await;
        started_again(&first, run, 0, 1).await;
        judge_rank(&first.ingest, run, 0, RESUMED, 7, false).await;
        let previous = written(&first, dir.path(), run).await;
        assert_eq!(previous["run_state"]["state"], "unhealthy");
        assert_eq!(previous["ranks"].as_array().unwrap().len(), 1);
        drop(first);

        let path = dir.path().join("runs/smaller/rank=1/incidents.json");
        let saved = std::fs::read(&path).unwrap();
        if directory {
            std::fs::rename(&path, path.with_extension("saved")).unwrap();
            std::fs::create_dir(&path).unwrap();
        } else {
            std::fs::write(&path, "{").unwrap();
        }
        let again = start(dir.path(), by_hand()).await;
        again.ingest.restore_watchdog().await.unwrap();
        let partial = written(&again, dir.path(), run).await;
        assert_eq!(partial["run_state"]["state"], "unhealthy");
        assert!(partial["run_state"].to_string().contains("reports_unavailable"));
        assert!(partial["run_state"].to_string().contains("update_spike"));

        // Rank 2 has never been judged. A retry must read only rank 1's report.
        std::fs::create_dir(dir.path().join("runs/smaller/rank=2/incidents.json")).unwrap();
        if directory {
            std::fs::remove_dir(&path).unwrap();
        }
        std::fs::write(&path, &saved).unwrap();
        let recovered = written(&again, dir.path(), run).await;
        assert_eq!(recovered["run_state"]["state"], "unhealthy");
        assert!(recovered["run_state"].to_string().contains("update_spike"));
        assert!(!recovered["run_state"].to_string().contains("reports_unavailable"));
        judge_rank(&again.ingest, run, 1, ATTEMPT, 0, false).await;
        assert_eq!(written(&again, dir.path(), run).await["run_state"]["state"], "healthy");
    }
}

#[tokio::test]
async fn a_retry_while_recording_is_off_survives_an_unreadable_status_at_start() {
    use super::earlier_attempts::finished_rank;
    for beat_first in [false, true] {
        let (dir, run) = (tempfile::tempdir().unwrap(), "retry");
        let first = start(dir.path(), by_hand()).await;
        for rank in 0..2 {
            finished_rank(&first.ingest, run, rank, 2, ATTEMPT, 0).await;
        }
        assert_eq!(written(&first, dir.path(), run).await["summary"], "finished");
        drop(first);

        let path = dir.path().join("runs/retry/watchdog.json");
        let previous = std::fs::read(&path).unwrap();
        std::fs::write(&path, "{").unwrap();
        let off = start(dir.path(), config()).await;
        off.ingest.restore_watchdog().await.unwrap();
        let mut metadata: Value = serde_json::from_str(&meta_of(run, 0, &(9..10), 100, RESUMED, None)).unwrap();
        metadata["world_size"] = json!(2);
        let mut messages = msgs_of(run, 0, batch_of(run, 0, RESUMED, 9..10), &metadata.to_string(), true);
        let end = json!({"state":"closed","outcome":"closed"});
        messages.extend(msgs_of(
            run,
            0,
            batch(run, 0..0),
            &meta_of(run, 0, &(0..0), 100, RESUMED, Some(&end)),
            false,
        ));
        let (acks, refusal) = put(&off.address, messages.clone()).await;
        assert!(acks.is_empty());
        assert_eq!(refusal.unwrap().code(), tonic::Code::Unavailable);
        std::fs::write(&path, &previous).unwrap();
        if beat_first {
            heartbeat(&off.address, run, 0, RESUMED).await;
        }
        assert!(put(&off.address, messages).await.1.is_none());
        drop(off);
        assert_eq!(std::fs::read(&path).unwrap(), previous);

        let again = start(
            dir.path(),
            IngestConfig {
                silent_floor: Duration::ZERO,
                ..by_hand()
            },
        )
        .await;
        again.ingest.restore_watchdog().await.unwrap();
        let status = written(&again, dir.path(), run).await;
        assert_eq!(status["ranks"][0]["attempt"], RESUMED);
        assert_eq!(status["ranks"][0]["last_step"], 9);
        assert_eq!(status["ranks"][0]["state"], "finished");
        assert_eq!(status["missing_ranks"], json!([1]));
        assert_eq!(status["summary"], "degraded");
    }
}

#[tokio::test]
async fn a_failed_recheck_keeps_the_previous_status_until_the_store_recovers() {
    use super::earlier_attempts::finished_rank;
    let (dir, run) = (tempfile::tempdir().unwrap(), "reopened");
    let first = start(dir.path(), by_hand()).await;
    for rank in 0..2 {
        finished_rank(&first.ingest, run, rank, 2, ATTEMPT, 0).await;
    }
    assert_eq!(written(&first, dir.path(), run).await["summary"], "finished");
    drop(first);
    let off = start(dir.path(), config()).await;
    off.ingest.restore_watchdog().await.unwrap();
    finished_rank(&off.ingest, run, 0, 2, RESUMED, 9).await;
    drop(off);

    let status = dir.path().join("runs/reopened/watchdog.json");
    let previous = std::fs::read(&status).unwrap();
    let marker = dir.path().join("watchdog-recheck/reopened");
    assert!(marker.exists());
    let order = dir.path().join("runs/reopened/rank=0/attempts.json");
    for document in [&status, &order] {
        let saved = std::fs::read(document).unwrap();
        std::fs::write(document, "{").unwrap();
        for settings in [by_hand(), config()] {
            let failed = start(dir.path(), settings).await;
            let error = failed.ingest.restore_watchdog().await.unwrap_err();
            assert!(error.to_string().contains(run), "{error}");
            drop(failed);
            assert_eq!(std::fs::read(document).unwrap(), b"{");
            assert!(marker.exists());
        }
        std::fs::rename(document, document.with_extension("saved")).unwrap();
        std::fs::create_dir(document).unwrap();
        let failed = start(dir.path(), by_hand()).await;
        let error = failed.ingest.restore_watchdog().await.unwrap_err();
        assert!(error.to_string().contains(run), "{error}");
        drop(failed);
        assert!(marker.exists());
        std::fs::remove_dir(document).unwrap();
        std::fs::write(document, &saved).unwrap();
    }
    let disabled = start(dir.path(), config()).await;
    disabled.ingest.restore_watchdog().await.unwrap();
    drop(disabled);
    assert_eq!(std::fs::read(&status).unwrap(), previous);
    assert!(marker.exists());

    // Unmarked runs without a usable status can still take their first upload.
    std::fs::create_dir_all(dir.path().join("runs/broken")).unwrap();
    std::fs::write(dir.path().join("runs/broken/watchdog.json"), "{").unwrap();
    let again = start(
        dir.path(),
        IngestConfig {
            silent_floor: Duration::ZERO,
            ..by_hand()
        },
    )
    .await;
    again.ingest.restore_watchdog().await.unwrap();
    assert!(marker.exists());
    let recovered = written(&again, dir.path(), run).await;
    assert_eq!(recovered["ranks"][0]["attempt"], RESUMED);
    assert_eq!(recovered["ranks"][0]["last_step"], 9);
    assert_eq!(recovered["missing_ranks"], json!([1]));
    assert_eq!(recovered["summary"], "degraded");
    assert!(!marker.exists());
    for other in ["broken", "new"] {
        finished_rank(&again.ingest, other, 0, 1, ATTEMPT, 1).await;
        assert_eq!(written(&again, dir.path(), other).await["summary"], "finished");
    }
}

#[tokio::test]
async fn a_retry_killed_with_recording_off_does_not_reuse_a_finished_status() {
    for owner in [ATTEMPT, RESUMED] {
        let (dir, run) = (tempfile::tempdir().unwrap(), "stale-finish");
        let first = start(dir.path(), by_hand()).await;
        finish_rank(&first, run, 0, owner).await;
        let before = written(&first, dir.path(), run).await;
        assert_eq!(before["summary"], "finished");
        drop(first);

        let off = start(dir.path(), config()).await;
        off.ingest.restore_watchdog().await.unwrap();
        started_again(&off, run, 0, 1).await;
        drop(off);
        assert_eq!(
            serde_json::from_str::<Value>(&status_text(dir.path(), run)).unwrap(),
            before
        );

        let again = start(dir.path(), by_hand()).await;
        again.ingest.restore_watchdog().await.unwrap();
        let status = written(&again, dir.path(), run).await;
        assert_eq!(status["ranks"][0]["attempt"], RESUMED);
        assert_eq!(status["ranks"][0]["last_step"], 7);
        assert_eq!(status["ranks"][0]["state"], "reconnecting");
        assert!(status["ranks"][0]["ended"].is_null());
    }
}

#[tokio::test]
async fn a_closed_rank_is_not_reopened_by_an_older_watchdog_status() {
    for attempt in [ATTEMPT, RESUMED] {
        let (dir, run) = (tempfile::tempdir().unwrap(), "stale-status");
        let first = start(dir.path(), by_hand()).await;
        give(&first.ingest, run, 0, 1).await;
        assert_eq!(written(&first, dir.path(), run).await["summary"], "active");
        drop(first);
        let off = start(dir.path(), config()).await;
        off.ingest.restore_watchdog().await.unwrap();
        finish_rank(&off, run, 0, attempt).await;
        drop(off);
        let again = start(dir.path(), by_hand()).await;
        again.ingest.restore_watchdog().await.unwrap();
        let status = written(&again, dir.path(), run).await;
        assert_eq!(status["summary"], "finished");
        assert_eq!(status["ranks"][0]["attempt"], attempt);
        assert_eq!(status["ranks"][0]["last_step"], 4);
    }
}

#[tokio::test]
async fn reopening_the_owner_withdraws_its_recorded_end_before_the_next_status() {
    let (dir, run) = (tempfile::tempdir().unwrap(), "reopened");
    let first = start(dir.path(), config()).await;
    finish_rank(&first, run, 0, ATTEMPT).await;
    drop(first);
    let active = start(dir.path(), by_hand()).await;
    active.ingest.restore_watchdog().await.unwrap();
    assert_eq!(active.ingest.watchdog_statuses()[run]["summary"], "finished");
    let rows = msgs_of(
        run,
        0,
        batch(run, 0..5),
        &meta_of(run, 0, &(0..5), 50, ATTEMPT, None),
        true,
    );
    let open = open_stream(&active.address, rows, 1).await;
    assert_eq!(active.ingest.watchdog_statuses()[run]["summary"], "active");
    open.fail(run).await;
    drop(active);
    assert!(!has_status(dir.path(), run));
    let again = start(dir.path(), by_hand()).await;
    again.ingest.restore_watchdog().await.unwrap();
    assert_eq!(
        again.ingest.watchdog_statuses()[run]["ranks"][0]["state"],
        "reconnecting"
    );
}
