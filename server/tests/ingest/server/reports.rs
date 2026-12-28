//! The run state's rule on the reports a rank has (RS04), with the reports given through the judge's intake
//! (`JudgeIntake::put_report`, called in process as the read API's `PUT` calls it): a report judges its rank only
//! while it covers what the status shows (the attempt the status names, and the newest part stored, past a grace),
//! and rows still buffered do not make a current report stale.
//!
//! Until Nov 30, 2026 this file was `rebuilds.rs` and held the server's own detectors: which ranks' batch hashes
//! were compared (the cross-rank object is the judge's since, held by the shared cases of
//! `sdk/tests/fixtures/one_engine/cases.json`, `tests/read_api/judge_intake.rs`), their rebuilds and the retry of
//! a report whose write failed (the intake answers `503` and holds nothing instead, I7). The two tests below held
//! the same rule against the reports those detectors wrote, held back by the test store.

use super::*;

use tensorquill_server::ingest::DEFAULT_REPORT_GRACE;
use tensorquill_server::judge::JudgeIntake;

/// Writes the status and reads it back from `store`.
async fn written_status(server: &TestServer, store: &TestStore) -> serde_json::Value {
    server.ingest.write_watchdog().await;
    json_in(store, &format!("runs/{RUN}/watchdog.json")).await
}

/// Whether the status's run state counts rank 0 as judged by a current report.
fn judged(status: &serde_json::Value) -> bool {
    let codes = run_state_codes(status);
    !codes
        .iter()
        .any(|code| matches!(code.as_str(), "ranks_unknown" | "no_steps" | "report_not_current"))
}

/// Rank 0's report at `(attempt, last_step)`, given as the judge gives it; the intake must take it.
async fn give_report(server: &TestServer, attempt: i64, last_step: i64) {
    let report = serde_json::json!({
        "schema_version": 1, "source": "tensorquill-server", "engine": "python", "run_id": RUN, "rank": 0,
        "attempt": attempt, "last_step": last_step, "incidents": [], "not_checked": [], "kind_checks": {},
    });
    if let Err(refusal) = server.ingest.put_report(RUN, 0, report.to_string().into_bytes()).await {
        panic!("the report at attempt {attempt} step {last_step} was refused: {refusal:?}");
    }
}

/// A part every 50 steps, with the judge's intake on, and `report_grace` as given.
fn intake_config(report_grace: Duration) -> IngestConfig {
    IngestConfig {
        judge_intake: true,
        report_grace,
        ..every_50()
    }
}

/// RS04. A rank's report judges it only while it covers what the status shows: the attempt the status names and
/// the last part this server stored (here with no grace). A new attempt's part, then a later part of the same
/// attempt, each stored before the judge reports on it: the rank is not judged until it does. Rows waiting in the
/// buffer, not stored yet, do not make a current report stale.
#[tokio::test]
async fn a_report_of_other_rows_than_the_status_shows_does_not_judge_the_rank() {
    let store = TestStore::new();
    let server = start_on(store.clone(), intake_config(Duration::ZERO), None).await;
    let mut put = open_attempts(&server).await;
    put.send(attempt_batch(&rows(1, 0..50)), 100).await;
    assert_eq!(put.ack().await, Ok(100));
    give_report(&server, 1, 49).await;
    let status = written_status(&server, &store).await;
    assert!(judged(&status), "{}", status["run_state"]);

    // Attempt 2 resumes at step 30; the judge has not reported on it yet.
    put.send(attempt_batch(&rows(2, 30..80)), 200).await;
    assert_eq!(put.ack().await, Ok(200));
    let status = written_status(&server, &store).await;
    assert_eq!(
        (&status["ranks"][0]["attempt"], &status["ranks"][0]["last_step"]),
        (&serde_json::json!(2), &serde_json::json!(79))
    );
    assert!(!judged(&status), "{}", status["run_state"]);
    assert_eq!(status["run_state"]["state"], "unknown");
    assert_eq!(run_state_codes(&status), ["report_not_current", "ranks_unknown"]);
    give_report(&server, 2, 79).await;
    let status = written_status(&server, &store).await;
    assert!(judged(&status), "{}", status["run_state"]);

    // The same attempt goes on; its next part is stored before the judge reports on it.
    put.send(attempt_batch(&rows(2, 80..130)), 300).await;
    assert_eq!(put.ack().await, Ok(300));
    let status = written_status(&server, &store).await;
    assert_eq!(status["ranks"][0]["last_step"], 129);
    assert_eq!(run_state_codes(&status), ["report_not_current", "ranks_unknown"]);
    assert!(!judged(&status), "{}", status["run_state"]);
    give_report(&server, 2, 129).await;
    let status = written_status(&server, &store).await;
    assert!(judged(&status), "{}", status["run_state"]);

    // Rows in the buffer, not yet stored: the report is still current for what is stored.
    put.send(attempt_batch(&rows(2, 130..140)), 400).await;
    until_within("the buffered rows seen", SLOW_BOUND, || {
        server.ingest.watchdog_statuses()[RUN]["ranks"][0]["last_step"] == 139
    })
    .await;
    let status = written_status(&server, &store).await;
    assert!(judged(&status), "{}", status["run_state"]);
    assert_eq!(put.finish().await, vec![400]);
}

/// RS04, with the usual grace: a report a moment behind the part just stored still judges its rank, so a run that
/// streams normally does not read unknown after each part; a report of an earlier attempt than the status shows
/// never does.
#[tokio::test]
async fn a_report_a_moment_behind_the_store_judges_its_rank_for_the_grace_and_one_of_another_attempt_never() {
    let store = TestStore::new();
    let server = start_on(store.clone(), intake_config(DEFAULT_REPORT_GRACE), None).await;
    let mut put = open_attempts(&server).await;
    put.send(attempt_batch(&rows(1, 0..50)), 100).await;
    assert_eq!(put.ack().await, Ok(100));
    give_report(&server, 1, 49).await;
    assert!(judged(&written_status(&server, &store).await));
    put.send(attempt_batch(&rows(1, 50..100)), 200).await;
    assert_eq!(put.ack().await, Ok(200));
    let status = written_status(&server, &store).await;
    assert_eq!(status["ranks"][0]["last_step"], 99);
    assert!(judged(&status), "{}", status["run_state"]);
    give_report(&server, 1, 99).await;
    put.send(attempt_batch(&rows(2, 0..50)), 300).await;
    assert_eq!(put.ack().await, Ok(300));
    let status = written_status(&server, &store).await;
    assert_eq!(status["ranks"][0]["attempt"], 2);
    assert!(!judged(&status), "{}", status["run_state"]);
    give_report(&server, 2, 49).await;
    let status = written_status(&server, &store).await;
    assert!(judged(&status), "{}", status["run_state"]);
    put.finish().await;
}

fn marked_report() -> serde_json::Value {
    serde_json::json!({
        "schema_version": 1, "source": "tensorquill-server", "engine": "python", "run_id": RUN, "rank": 0,
        "attempt": 2, "last_step": 49, "incidents": [], "not_checked": [], "kind_checks": {},
        "judge_revision": 9, "training_parts": 1,
    })
}

async fn report_and_status(server: &TestServer, store: &TestStore, report: &serde_json::Value) -> serde_json::Value {
    server
        .ingest
        .put_report(RUN, 0, report.to_string().into_bytes())
        .await
        .unwrap();
    written_status(server, store).await
}

#[tokio::test]
async fn training_parts_of_an_earlier_attempt_invalidate_an_unchanged_tip_until_rejudged() {
    let store = TestStore::new();
    let server = start_on(store.clone(), intake_config(DEFAULT_REPORT_GRACE), None).await;
    let mut put = open_attempts(&server).await;
    put.send(attempt_batch(&rows(2, 0..50)), 100).await;
    assert_eq!(put.ack().await, Ok(100));
    let mut report = marked_report();
    assert!(judged(&report_and_status(&server, &store, &report).await));

    put.send(attempt_batch(&rows(1, 100..150)), 200).await;
    assert_eq!(put.ack().await, Ok(200));
    let status = written_status(&server, &store).await;
    assert_eq!(status["ranks"][0]["attempt"], 2);
    assert_eq!(status["ranks"][0]["last_step"], 49);
    assert_eq!(run_state_codes(&status), ["report_not_current", "ranks_unknown"]);
    assert!(!judged(&status), "{}", status["run_state"]);
    // The judge listed its inputs before the new rows and its report arrives after them.
    assert!(!judged(&report_and_status(&server, &store, &report).await));
    put.finish().await;
    drop(server);

    let server = start_on(store.clone(), intake_config(DEFAULT_REPORT_GRACE), None).await;
    assert_eq!(server.ingest.restore_watchdog().await.unwrap(), 1);
    assert!(!judged(&written_status(&server, &store).await));
    report["training_parts"] = 2.into();
    assert!(judged(&report_and_status(&server, &store, &report).await));
    let mut replay = open_attempts(&server).await;
    replay.send(attempt_batch(&rows(2, 0..50)), 100).await;
    replay.send(attempt_batch(&rows(1, 100..150)), 200).await;
    assert_eq!(replay.finish().await.last(), Some(&200));
    assert!(judged(&written_status(&server, &store).await));
    let mut more = open_attempts(&server).await;
    more.at = 200;
    more.send(attempt_batch(&rows(2, 50..100)), 300).await;
    assert_eq!(more.ack().await, Ok(300));
    let status = written_status(&server, &store).await;
    assert_eq!(status["ranks"][0]["last_step"], 99);
    assert!(judged(&status), "forward grace: {}", status["run_state"]);
    // A repeated PUT made before the forward append has the same grace.
    assert!(judged(&report_and_status(&server, &store, &report).await));
    // That grace must not hide late history, even while the owner is still ahead.
    more.send(attempt_batch(&rows(1, 150..200)), 400).await;
    assert_eq!(more.ack().await, Ok(400));
    assert_eq!(written_status(&server, &store).await["run_state"]["state"], "unknown");
    assert_eq!(
        report_and_status(&server, &store, &report).await["run_state"]["state"],
        "unknown"
    );
    more.finish().await;
}

#[tokio::test]
async fn training_parts_must_be_positive_integers_and_present_for_new_judges() {
    let store = TestStore::new();
    let server = start_on(store.clone(), intake_config(DEFAULT_REPORT_GRACE), None).await;
    let mut put = open_attempts(&server).await;
    put.send(attempt_batch(&rows(2, 0..50)), 100).await;
    assert_eq!(put.ack().await, Ok(100));
    let mut report = marked_report();
    report.as_object_mut().unwrap().remove("training_parts");
    for revision in [7, 9, 10] {
        report["judge_revision"] = revision.into();
        assert_eq!(
            judged(&report_and_status(&server, &store, &report).await),
            revision == 7
        );
    }
    for revision in [9.0, 10.0] {
        report["judge_revision"] = revision.into();
        assert_eq!(
            report_and_status(&server, &store, &report).await["run_state"]["state"],
            "unknown"
        );
    }
    report["judge_revision"] = 7.into();
    for bad in serde_json::json!([0, -1, null, true, "1", 1.0, 2]).as_array().unwrap() {
        report["training_parts"] = bad.clone();
        assert!(!judged(&report_and_status(&server, &store, &report).await), "{bad}");
    }
    put.finish().await;
}

#[tokio::test]
async fn training_parts_published_before_the_flush_reply_count_exactly_once() {
    use std::sync::atomic::Ordering::SeqCst;
    let store = TestStore::new();
    let server = start_on(store.clone(), intake_config(DEFAULT_REPORT_GRACE), None).await;
    let mut put = open_attempts(&server).await;
    put.send(attempt_batch(&rows(2, 0..50)), 100).await;
    assert_eq!(put.ack().await, Ok(100));
    let mut report = marked_report();
    assert!(judged(&report_and_status(&server, &store, &report).await));

    store.knobs.hold_part_replies.store(true, SeqCst);
    put.send(attempt_batch(&rows(1, 0..50)), 200).await;
    until_within("part published", SLOW_BOUND, || {
        store.knobs.part_reply_waiting.load(SeqCst)
    })
    .await;
    let stale = written_status(&server, &store).await;
    report["training_parts"] = 2.into();
    report_and_status(&server, &store, &report).await;
    store.knobs.hold_part_replies.store(false, SeqCst);
    assert_eq!(put.ack().await, Ok(200));
    assert!(!judged(&stale), "{}", stale["run_state"]);
    assert!(judged(&written_status(&server, &store).await));
    put.finish().await;
}

#[tokio::test]
async fn training_parts_must_match_the_cross_rank_comparison_even_at_the_same_step() {
    let store = TestStore::new();
    let server = start_on(store.clone(), intake_config(DEFAULT_REPORT_GRACE), None).await;
    let mut put = open_attempts(&server).await;
    put.send(attempt_batch(&rows(2, 0..50)), 100).await;
    assert_eq!(put.ack().await, Ok(100));
    assert!(judged(&report_and_status(&server, &store, &marked_report()).await));
    let mut comparison = serde_json::json!({
        "duplicate_batches": null, "ranks_compared": [0],
        "replica": {"steps": [], "replica_drift": [], "tolerance": 0.0, "covers": {"0": [2, 49]},
            "made_with": {"batch_plan": 1}, "batch_plan": {"incidents": [{"kind": "batch_plan_mismatch"}]}}
    });
    for (marks, matched) in [
        (None, false),
        (Some(serde_json::json!({"0": 2})), false),
        (Some(serde_json::json!({"0": 1.0})), false),
        (Some(serde_json::json!({"0": 1, "1": 2})), false),
        (Some(serde_json::json!({"0": 1})), true),
    ] {
        if let Some(marks) = marks {
            comparison["replica"]["training_parts"] = marks;
        }
        server.ingest.put_cross_rank(RUN, comparison.clone()).await.unwrap();
        let status = written_status(&server, &store).await;
        assert_eq!(
            run_state_codes(&status).iter().any(|code| code == "incidents"),
            matched,
            "{status}"
        );
    }
    give_report(&server, 2, 49).await;
    comparison["replica"].as_object_mut().unwrap().remove("training_parts");
    for revision in [7.0, 9.0, 10.0] {
        comparison["replica"]["made_with"]["judge_revision"] = revision.into();
        server.ingest.put_cross_rank(RUN, comparison.clone()).await.unwrap();
        let status = written_status(&server, &store).await;
        assert_eq!(
            run_state_codes(&status).iter().any(|code| code == "incidents"),
            revision == 7.0
        );
    }
    put.finish().await;
}

/// A new rank report can reach the store when the matching comparison has not.
#[tokio::test]
async fn training_parts_keep_a_previous_comparison_as_history_until_the_new_one_arrives() {
    let store = TestStore::new();
    let server = start_on(store.clone(), intake_config(DEFAULT_REPORT_GRACE), None).await;
    let mut put = open_attempts(&server).await;
    put.send(attempt_batch(&rows(2, 0..50)), 100).await;
    assert_eq!(put.ack().await, Ok(100));
    let mut report = marked_report();
    assert!(judged(&report_and_status(&server, &store, &report).await));
    let mut cross = serde_json::json!({
        "ranks_compared": [0], "duplicate_batches": {"step": 4},
        "replica": {"steps": [], "tolerance": 0.0, "covers": {"0": [2, 49]}, "training_parts": {"0": 1},
            "replica_drift": [{"source": "replica", "step": 4}],
            "probe": {"incidents": [{"kind": "replica_activation_mismatch", "step": 4}]}}
    });
    server.ingest.put_cross_rank(RUN, cross.clone()).await.unwrap();
    let before = written_status(&server, &store).await;
    assert_eq!(before["run_state"]["state"], "unhealthy");
    assert_eq!(
        before["run_state"]["reasons"][0]["kinds"],
        serde_json::json!(["duplicate_batches", "replica_drift", "replica_activation_mismatch"])
    );

    put.send(attempt_batch(&rows(1, 0..50)), 200).await;
    assert_eq!(put.ack().await, Ok(200));
    report["training_parts"] = 2.into();
    let stale = report_and_status(&server, &store, &report).await;
    assert_eq!(stale["replica"], before["replica"]);
    assert_eq!(stale["duplicate_batches"], before["duplicate_batches"]);
    assert_eq!(stale["run_state"]["state"], "unknown", "{stale}");
    assert_eq!(run_state_codes(&stale), ["report_not_current"]);
    assert_eq!(
        stale["run_state"]["reasons"][0]["detail"],
        "The stored rank comparison is not current."
    );

    cross["duplicate_batches"] = serde_json::Value::Null;
    cross["replica"]["replica_drift"] = serde_json::json!([]);
    cross["replica"]["probe"]["incidents"] = serde_json::json!([]);
    server.ingest.put_cross_rank(RUN, cross.clone()).await.unwrap();
    assert_eq!(written_status(&server, &store).await["run_state"]["state"], "unknown");
    cross["replica"]["training_parts"]["0"] = 2.into();
    server.ingest.put_cross_rank(RUN, cross).await.unwrap();
    assert_eq!(written_status(&server, &store).await["run_state"]["state"], "healthy");
    put.finish().await;
}
