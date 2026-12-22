//! A job started again under its run ID, over real streams: what a late stream or beat of the earlier attempt
//! leaves as it was, on a run this server holds, one it let go of and one it found in its store after a restart.

use super::*;

const WAYS: [&str; 3] = ["held", "let go of", "found after a restart"];

/// `steps` of rank 0 from `attempt` on a stream of its own that then ends, with the end message of a closed session when
/// `closed`.
async fn sent(server: &Server, run: &str, attempt: i64, steps: std::ops::Range<i64>, closed: bool) {
    let end = 10 * steps.end;
    let mut all = msgs_of(
        run,
        0,
        batch_of(run, 0, attempt, steps.clone()),
        &meta_of(run, 0, &steps, end, attempt, None),
        true,
    );
    if closed {
        let rank_end = json!({"state": "closed", "outcome": "closed"});
        all.extend(msgs_of(
            run,
            0,
            batch(run, 0..0),
            &meta_of(run, 0, &(0..0), end, attempt, Some(&rank_end)),
            false,
        ));
    }
    let (_, ended) = put(&server.address, all).await;
    assert!(ended.is_none(), "{ended:?}");
}

/// A run whose attempt `ATTEMPT` stored steps 0 to 4 and whose attempt `RESUMED` stored steps 5 to 7 and closed, then as
/// `way` says.
async fn finished(root: &Path, run: &str, way: &str) -> Server {
    let config = if way == "let go of" { let_go_config() } else { config() };
    let server = start(root, config.clone()).await;
    sent(&server, run, ATTEMPT, 0..5, false).await;
    sent(&server, run, RESUMED, 5..8, true).await;
    until("the end", || entry(&server, run)["state"] == "finished").await;
    server.ingest.write_watchdog().await;
    if way != "found after a restart" {
        assert_eq!(server.ingest.watchdog_statuses().contains_key(run), way == "held");
        return server;
    }
    drop(server);
    let again = start(root, config).await;
    again.ingest.restore_watchdog().await.unwrap();
    again
}

fn shown(rank: &Value) -> Value {
    json!([
        rank["state"],
        rank["attempt"],
        rank["last_step"],
        rank["ended"]["state"]
    ])
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_stream_of_an_earlier_attempt_leaves_a_finished_run_finished() {
    for way in WAYS {
        let (dir, run) = (tempfile::tempdir().unwrap(), "earlier-stream");
        let server = finished(dir.path(), run, way).await;
        sent(&server, run, ATTEMPT, 5..7, true).await;
        until("the stream's end", || {
            server.ingest.watchdog_statuses().contains_key(run)
        })
        .await;
        let status = server.ingest.watchdog_statuses()[run].clone();
        assert_eq!(
            shown(&status["ranks"][0]),
            json!(["finished", RESUMED, 7, "closed"]),
            "{way}"
        );
        assert_eq!(status["summary"], "finished", "{way}");
        assert!(server.ingest.open_with_no_stream().is_empty(), "{way}");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_beat_of_an_earlier_attempt_leaves_a_finished_run_finished() {
    for way in WAYS {
        let (dir, run) = (tempfile::tempdir().unwrap(), "earlier-beat");
        let server = finished(dir.path(), run, way).await;
        heartbeat(&server.address, run, 0, ATTEMPT).await;
        let status = server.ingest.watchdog_statuses()[run].clone();
        assert_eq!(
            shown(&status["ranks"][0]),
            json!(["finished", RESUMED, 7, "closed"]),
            "{way}"
        );
    }
}

/// A sender that asks what is stored and has nothing new to send brings a finished run back; the rank shows the last
/// step the store holds, as before.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_stream_with_nothing_new_leaves_a_finished_run_its_last_step() {
    for way in WAYS {
        let (dir, run) = (tempfile::tempdir().unwrap(), "nothing-new");
        let server = finished(dir.path(), run, way).await;
        let question = msgs_of(
            run,
            0,
            batch(run, 0..0),
            &meta_of(run, 0, &(0..0), 80, RESUMED, None),
            true,
        );
        let stream = open_stream(&server.address, question, 1).await;
        let rank = entry(&server, run);
        assert_eq!(
            (&rank["stream"], &rank["last_step"], &rank["attempt"]),
            (&json!("open"), &json!(7), &json!(RESUMED)),
            "{way}: {rank}"
        );
        stream.fail(run).await;
    }
}

/// A newer attempt's first beat on a finished run takes the rank up as it does on a run still held: waited for, with
/// the start window from now, whatever the time since the run ended.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_beat_of_a_newer_attempt_reads_the_same_on_a_run_held_or_not() {
    for way in WAYS {
        let (dir, run) = (tempfile::tempdir().unwrap(), "newer-beat");
        let server = finished(dir.path(), run, way).await;
        heartbeat(&server.address, run, 0, RESUMED + 1).await;
        let status = server.ingest.watchdog_statuses()[run].clone();
        let rank = &status["ranks"][0];
        assert_eq!(
            shown(rank),
            json!(["reconnecting", RESUMED + 1, null, null]),
            "{way}: {rank}"
        );
        assert!(rank["severity"].is_null(), "{way}: {rank}");
        assert_eq!(status["abandoned"], false, "{way}");
    }
}
