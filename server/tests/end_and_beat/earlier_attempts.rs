//! A job started again under its run ID, over real streams: what a late stream, beat or batch of the earlier attempt
//! leaves as it was, on a run this server holds, one it let go of and one it found in its store after a restart.

use super::*;

const WAYS: [&str; 3] = ["held", "let go of", "found after a restart"];

/// The metadata of a batch of `steps` of `rank` from `sender`, whose job has `world_size` ranks.
fn sized(run: &str, rank: i32, steps: &std::ops::Range<i64>, end: i64, sender: i64, world_size: i32) -> String {
    let mut metadata: Value = serde_json::from_str(&meta_of(run, rank, steps, end, sender, None)).unwrap();
    metadata["world_size"] = json!(world_size);
    metadata.to_string()
}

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

/// The messages of `steps` of rank 0 from `attempt`, the first of its stream when `first`.
fn rows_of(run: &str, attempt: i64, steps: std::ops::Range<i64>, first: bool) -> Vec<FlightData> {
    let metadata = meta_of(run, 0, &steps, 10 * steps.end, attempt, None);
    msgs_of(run, 0, batch_of(run, 0, attempt, steps), &metadata, first)
}

/// Sends one more batch on `stream` and waits until it is acknowledged.
async fn send(stream: &mut Open, messages: Vec<FlightData>) {
    for message in messages {
        stream.sender.send(Ok(message)).unwrap();
    }
    let reply = tokio::time::timeout(BOUND, stream.acks.next()).await;
    reply.expect("no acknowledgement").unwrap().unwrap();
}

/// A run whose attempt `ATTEMPT` stored steps 0 to 4 and whose attempt `RESUMED` stored steps 5 to 7 and closed, then as
/// `way` says.
async fn finished(root: &Path, run: &str, way: &str) -> Server {
    let server = start(root, config_of(way)).await;
    sent(&server, run, ATTEMPT, 0..5, false).await;
    sent(&server, run, RESUMED, 5..8, true).await;
    left(server, root, run, way).await
}

fn config_of(way: &str) -> IngestConfig {
    if way == "let go of" {
        let_go_config()
    } else {
        config()
    }
}

/// The run once it reads finished, then as `way` says.
async fn left(server: Server, root: &Path, run: &str, way: &str) -> Server {
    until("the end", || {
        server.ingest.watchdog_statuses()[run]["summary"] == "finished"
    })
    .await;
    server.ingest.write_watchdog().await;
    if way != "found after a restart" {
        assert_eq!(server.ingest.watchdog_statuses().contains_key(run), way == "held");
        return server;
    }
    drop(server);
    let again = start(root, config_of(way)).await;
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

/// The owner closed over a second connection while its first is still open on the server, as after an outage: the earlier
/// attempt's stream comes and goes, then the first connection.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_stream_of_an_earlier_attempt_leaves_a_run_finished_whose_first_connection_is_still_open() {
    let (dir, run) = (tempfile::tempdir().unwrap(), "first-connection");
    let server = start(dir.path(), config()).await;
    sent(&server, run, ATTEMPT, 0..3, false).await;
    let first = open_stream(&server.address, rows_of(run, RESUMED, 3..5, true), 1).await;
    sent(&server, run, RESUMED, 5..8, true).await;
    let finished = json!(["finished", RESUMED, 7, "closed"]);
    until("the owner's end", || shown(&entry(&server, run)) == finished).await;
    sent(&server, run, ATTEMPT, 3..5, true).await;
    assert_eq!(
        shown(&entry(&server, run)),
        finished,
        "after the earlier attempt's stream"
    );
    first.fail(run).await;
    assert_eq!(shown(&entry(&server, run)), finished, "after the first connection");
}

/// The earlier attempt's stream was open, with nothing sent, when the owner closed. It sends its first rows once the owner,
/// or a job started after it, has a stream open again: that stream is the rank's.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_stream_of_an_earlier_attempt_open_since_before_the_end_leaves_the_rank_that_came_back_open() {
    for comes_back in [RESUMED, RESUMED + 1] {
        let (dir, run) = (tempfile::tempdir().unwrap(), "open-before-the-end");
        let server = &start(dir.path(), config()).await;
        let stream_is = |stream: &'static str| until(stream, move || entry(server, run)["stream"] == stream);
        sent(server, run, ATTEMPT, 0..3, false).await;
        stream_is("dropped").await;
        let mut opening = rows_of(run, ATTEMPT, 3..5, true);
        let late = opening.split_off(1);
        let mut earlier = open_stream(&server.address, opening, 0).await;
        stream_is("open").await;
        sent(server, run, RESUMED, 3..5, true).await;
        stream_is("finished").await;

        let mut opening = rows_of(run, comes_back, 5..6, true);
        let first = opening.split_off(1);
        let mut back = open_stream(&server.address, opening, 0).await;
        stream_is("open").await;
        let read = || {
            let rank = entry(server, run);
            json!([rank["stream"], rank["attempt"], rank["last_step"], rank["ended"]])
        };
        send(&mut earlier, late).await;
        assert_eq!(read(), json!(["open", RESUMED, 4, null]), "attempt {comes_back}");
        send(&mut back, first).await;
        assert_eq!(read(), json!(["open", comes_back, 5, null]));
        back.fail(run).await;
        assert_eq!(read(), json!(["dropped", comes_back, 5, null]));
        earlier.fail(run).await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_beat_of_an_earlier_attempt_leaves_a_finished_run_finished() {
    for way in WAYS {
        let (dir, run) = (tempfile::tempdir().unwrap(), "earlier-beat");
        let server = finished(dir.path(), run, way).await;
        heartbeat(&server.address, run, 0, ATTEMPT).await;
        assert_eq!(
            server.ingest.watchdog_statuses().contains_key(run),
            way == "held",
            "{way}: whether the run is held after the beat"
        );
        server.ingest.write_watchdog().await;
        let status: Value = serde_json::from_str(&status_text(dir.path(), run)).unwrap();
        assert_eq!(
            json!([status["summary"], shown(&status["ranks"][0])]),
            json!(["finished", ["finished", RESUMED, 7, "closed"]]),
            "{way}"
        );
    }
}

/// A job started again and then given up for good, both of its ranks lost: one heartbeat over Flight from the earlier
/// attempt's process of rank 0, still alive, changes nothing of either rank, and one from a job started after it is
/// that job's start.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_beat_of_an_earlier_attempt_leaves_an_abandoned_run_abandoned() {
    for way in WAYS {
        let (dir, run) = (tempfile::tempdir().unwrap(), "earlier-beat-given-up");
        let config = IngestConfig {
            abandon_after: Duration::from_millis(300),
            ..config_of(way)
        };
        let mut server = start(dir.path(), config.clone()).await;
        for (rank, attempt, steps) in [(0, ATTEMPT, 0..5), (0, RESUMED, 5..8), (1, RESUMED, 0..8)] {
            let metadata = meta_of(run, rank, &steps, 10 * steps.end, attempt, None);
            let rows = msgs_of(run, rank, batch_of(run, rank, attempt, steps), &metadata, true);
            let (_, ended) = put(&server.address, rows).await;
            assert!(ended.is_none(), "{ended:?}");
        }
        let read = |status: &Value| {
            let ranks: Vec<Value> = status["ranks"].as_array().unwrap().iter().map(shown).collect();
            json!([status["abandoned"], ranks])
        };
        let lost = json!(["lost", RESUMED, 7, "without_notice"]);
        let given_up = json!([true, [lost, lost]]);
        until("the run given up", || {
            let statuses = server.ingest.watchdog_statuses();
            statuses.get(run).is_some_and(|status| read(status) == given_up)
        })
        .await;
        server.ingest.write_watchdog().await;
        assert_eq!(
            server.ingest.watchdog_statuses().contains_key(run),
            way != "let go of",
            "{way}"
        );
        if way == "found after a restart" {
            drop(server);
            server = start(dir.path(), config).await;
            assert_eq!(server.ingest.restore_watchdog().await.unwrap(), 0);
        }
        let written = || read(&serde_json::from_str(&status_text(dir.path(), run)).unwrap());
        assert_eq!(written(), given_up, "{way}");

        heartbeat(&server.address, run, 0, ATTEMPT).await;
        assert_eq!(
            server.ingest.watchdog_statuses().contains_key(run),
            way == "held",
            "{way}: whether the run is held after the earlier attempt's beat"
        );
        server.ingest.write_watchdog().await;
        assert_eq!(written(), given_up, "{way}: after the earlier attempt's beat");

        heartbeat(&server.address, run, 0, RESUMED + 1).await;
        let status = server.ingest.watchdog_statuses()[run].clone();
        assert_eq!(
            shown(&status["ranks"][0]),
            json!(["reconnecting", RESUMED + 1, null, null]),
            "{way}: after the beat of a job started after it"
        );
        // A run held all along counts its ranks' time without a stream from when the streams dropped.
        if way != "held" {
            assert_eq!(
                status["abandoned"], false,
                "{way}: after the beat of a job started after it"
            );
        }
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

/// The rows the killed job had not sent, sent by its own process once the smaller job runs: they do not say how many
/// ranks the run has.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_late_batch_of_an_earlier_attempt_does_not_change_the_world_size() {
    let (dir, run) = (tempfile::tempdir().unwrap(), "late-size");
    let server = start(dir.path(), config()).await;
    let first = |attempt, steps: std::ops::Range<i64>, world_size| {
        let (end, rows) = (10 * steps.end, batch_of(run, 0, attempt, steps.clone()));
        msgs_of(run, 0, rows, &sized(run, 0, &steps, end, attempt, world_size), true)
    };
    let earlier = open_stream(&server.address, first(ATTEMPT, 0..3, 8), 1).await;
    let owner = open_stream(&server.address, first(RESUMED, 3..6, 1), 1).await;
    let size = || server.ingest.watchdog_statuses()[run]["world_size"].clone();
    until("the owner's world size", || size() == 1).await;
    let late = msgs_of(
        run,
        0,
        batch_of(run, 0, ATTEMPT, 3..5),
        &sized(run, 0, &(3..5), 50, ATTEMPT, 8),
        false,
    );
    for message in late {
        earlier.sender.send(Ok(message)).unwrap();
    }
    // Its stream ends after the batch, so once the end is told the batch has been.
    earlier.fail(run).await;
    assert_eq!(
        (&entry(&server, run)["attempt"], size()),
        (&json!(RESUMED), json!(1)),
        "attempt {ATTEMPT}, which no longer owns the rank, said 8"
    );
    owner.fail(run).await;
}

/// The killed job had only beaten when the one started after it claimed the rank by a beat of its own: the killed job's
/// first rows, sent late, say its size while the newer job has said none.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_late_first_batch_of_an_earlier_attempt_does_not_say_the_world_size() {
    let (dir, run) = (tempfile::tempdir().unwrap(), "late-first-size");
    let server = start(dir.path(), config()).await;
    for attempt in [ATTEMPT, RESUMED] {
        heartbeat(&server.address, run, 0, attempt).await;
    }
    let messages = |attempt, steps: std::ops::Range<i64>, world_size| {
        let (end, rows) = (10 * steps.end, batch_of(run, 0, attempt, steps.clone()));
        msgs_of(run, 0, rows, &sized(run, 0, &steps, end, attempt, world_size), true)
    };
    let said = || {
        let status = server.ingest.watchdog_statuses()[run].clone();
        json!([status["ranks"][0]["attempt"], status["world_size"]])
    };
    let earlier = open_stream(&server.address, messages(ATTEMPT, 0..3, 8), 1).await;
    assert_eq!(said(), json!([RESUMED, null]), "attempt {ATTEMPT} said 8");
    let owner = open_stream(&server.address, messages(RESUMED, 3..6, 1), 1).await;
    assert_eq!(said(), json!([RESUMED, 1]));
    earlier.fail(run).await;
    owner.fail(run).await;
}

/// Steps 0 and 1 of three ranks of attempt `ATTEMPT`, whose job has three, their streams then dropped.
async fn killed_job_of_three(server: &Server, run: &str) {
    for rank in 0..3 {
        late_steps(server, run, rank, 0..2).await;
    }
    until("the close of the killed job's streams", || {
        let status = server.ingest.watchdog_statuses()[run].clone();
        status["ranks"]
            .as_array()
            .unwrap()
            .iter()
            .all(|rank| rank["stream"] != "open")
    })
    .await;
}

/// `steps` of `rank` from attempt `ATTEMPT`, whose job has three ranks, on a stream that then ends with no end message.
async fn late_steps(server: &Server, run: &str, rank: i32, steps: std::ops::Range<i64>) {
    let (rows, end) = (batch_of(run, rank, ATTEMPT, steps.clone()), 10 * steps.end);
    let metadata = sized(run, rank, &steps, end, ATTEMPT, 3);
    let (_, ended) = put(&server.address, msgs_of(run, rank, rows, &metadata, true)).await;
    assert!(ended.is_none(), "{ended:?}");
}

/// The run's summary, world size and ranks.
fn judged(server: &Server, run: &str) -> Value {
    let status = server.ingest.watchdog_statuses()[run].clone();
    let ranks: Vec<&Value> = status["ranks"]
        .as_array()
        .unwrap()
        .iter()
        .map(|rank| &rank["rank"])
        .collect();
    json!([status["summary"], status["world_size"], ranks])
}

/// A job of three ranks killed and started again with one, which closed: the last rows, or one beat, of a rank only the
/// killed job had, whose process is still alive.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_late_rank_of_a_larger_job_leaves_the_smaller_one_finished() {
    for way in WAYS {
        for late in ["steps", "a beat"] {
            let (dir, run) = (tempfile::tempdir().unwrap(), "late-rank");
            let server = start(dir.path(), config_of(way)).await;
            killed_job_of_three(&server, run).await;
            let (rows, end) = (
                batch_of(run, 0, RESUMED, 2..4),
                json!({"state": "closed", "outcome": "closed"}),
            );
            let mut all = msgs_of(run, 0, rows, &sized(run, 0, &(2..4), 40, RESUMED, 1), true);
            let last = meta_of(run, 0, &(0..0), 40, RESUMED, Some(&end));
            all.extend(msgs_of(run, 0, batch(run, 0..0), &last, false));
            let (_, ended) = put(&server.address, all).await;
            assert!(ended.is_none(), "{ended:?}");
            let server = left(server, dir.path(), run, way).await;
            if late == "steps" {
                late_steps(&server, run, 2, 2..4).await;
            } else {
                heartbeat(&server.address, run, 2, ATTEMPT).await;
            }
            // The beat does not bring back a run let go of, so the status is read where a reader finds it.
            server.ingest.write_watchdog().await;
            let status: Value = serde_json::from_str(&status_text(dir.path(), run)).unwrap();
            assert_eq!(
                json!([
                    status["summary"],
                    status["world_size"],
                    ranks_named(&status.to_string())
                ]),
                json!(["finished", 1, [0]]),
                "{way}, {late}"
            );
        }
    }
}

/// A job of three ranks killed and started again with one, which was then given up for good: one heartbeat over Flight of
/// a rank only the killed job had, whose process is still alive, changes nothing, and one of a job started after both
/// on that rank is that job's start.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_late_beat_of_a_larger_jobs_rank_leaves_the_smaller_one_abandoned() {
    for way in WAYS {
        let (dir, run) = (tempfile::tempdir().unwrap(), "late-rank-given-up");
        let config = IngestConfig {
            abandon_after: Duration::from_millis(300),
            ..config_of(way)
        };
        let mut server = start(dir.path(), config.clone()).await;
        killed_job_of_three(&server, run).await;
        let rows = batch_of(run, 0, RESUMED, 2..4);
        let (_, ended) = put(
            &server.address,
            msgs_of(run, 0, rows, &sized(run, 0, &(2..4), 40, RESUMED, 1), true),
        )
        .await;
        assert!(ended.is_none(), "{ended:?}");
        let read = |status: &Value| {
            let ranks: Vec<Value> = status["ranks"].as_array().unwrap().iter().map(shown).collect();
            json!([status["summary"], status["abandoned"], status["world_size"], ranks])
        };
        let given_up = json!(["stalled", true, 1, [["lost", RESUMED, 3, "without_notice"]]]);
        until("the run given up", || {
            let statuses = server.ingest.watchdog_statuses();
            statuses.get(run).is_some_and(|status| read(status) == given_up)
        })
        .await;
        server.ingest.write_watchdog().await;
        assert_eq!(
            server.ingest.watchdog_statuses().contains_key(run),
            way != "let go of",
            "{way}"
        );
        if way == "found after a restart" {
            drop(server);
            server = start(dir.path(), config).await;
            assert_eq!(server.ingest.restore_watchdog().await.unwrap(), 0);
        }
        let written = || read(&serde_json::from_str(&status_text(dir.path(), run)).unwrap());
        assert_eq!(written(), given_up, "{way}");

        heartbeat(&server.address, run, 2, ATTEMPT).await;
        assert_eq!(
            server.ingest.watchdog_statuses().contains_key(run),
            way == "held",
            "{way}: whether the run is held after the killed job's beat"
        );
        server.ingest.write_watchdog().await;
        assert_eq!(written(), given_up, "{way}: after the killed job's beat");

        heartbeat(&server.address, run, 2, RESUMED + 1).await;
        let status = server.ingest.watchdog_statuses()[run].clone();
        let came = &status["ranks"][1];
        assert_eq!(
            json!([came["rank"], came["attempt"], came["last_step"]]),
            json!([2, RESUMED + 1, null]),
            "{way}: after the beat of a job started after both"
        );
        // A run held all along counts its ranks' time without a stream from when the streams dropped.
        if way != "held" {
            assert_eq!(
                status["abandoned"], false,
                "{way}: after the beat of a job started after both"
            );
        }
    }
}

/// `run` once every rank of it reads lost and the run abandoned, written so, then as `way` says.
async fn given_up(mut server: Server, root: &Path, run: &str, way: &str, config: IngestConfig) -> Server {
    until("the run given up", || {
        let statuses = server.ingest.watchdog_statuses();
        statuses.get(run).is_some_and(|status| {
            status["abandoned"] == true
                && status["ranks"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .all(|rank| rank["state"] == "lost")
        })
    })
    .await;
    server.ingest.write_watchdog().await;
    assert_eq!(
        server.ingest.watchdog_statuses().contains_key(run),
        way != "let go of",
        "{way}"
    );
    if way == "found after a restart" {
        drop(server);
        server = start(root, config).await;
        assert_eq!(server.ingest.restore_watchdog().await.unwrap(), 0);
    }
    server
}

/// A job of two ranks whose attempt `ATTEMPT` stored steps 0 to 4, started again as `RESUMED`, which stored steps 5 to 7
/// and was then given up for good, then as `way` says.
async fn job_given_up(root: &Path, run: &str, way: &str) -> Server {
    let config = IngestConfig {
        abandon_after: Duration::from_millis(300),
        ..config_of(way)
    };
    let server = start(root, config.clone()).await;
    for (attempt, steps) in [(ATTEMPT, 0..5), (RESUMED, 5..8)] {
        for rank in [0, 1] {
            let metadata = meta_of(run, rank, &steps, 10 * steps.end, attempt, None);
            let rows = msgs_of(run, rank, batch_of(run, rank, attempt, steps.clone()), &metadata, true);
            let (_, ended) = put(&server.address, rows).await;
            assert!(ended.is_none(), "{ended:?}");
        }
    }
    given_up(server, root, run, way, config).await
}

/// A job of three ranks killed and started again with one, which was then given up for good, then as `way` says.
async fn smaller_job_given_up(root: &Path, run: &str, way: &str) -> Server {
    let config = IngestConfig {
        abandon_after: Duration::from_millis(300),
        ..config_of(way)
    };
    let server = start(root, config.clone()).await;
    killed_job_of_three(&server, run).await;
    let rows = msgs_of(
        run,
        0,
        batch_of(run, 0, RESUMED, 2..4),
        &sized(run, 0, &(2..4), 40, RESUMED, 1),
        true,
    );
    let (_, ended) = put(&server.address, rows).await;
    assert!(ended.is_none(), "{ended:?}");
    given_up(server, root, run, way, config).await
}

/// What a status says of its run: the summary, whether it is abandoned, the world size and each rank it names.
fn said(status: &Value) -> Value {
    let rank = |rank: &Value| {
        json!([
            rank["rank"],
            rank["state"],
            rank["stream"],
            rank["attempt"],
            rank["last_step"]
        ])
    };
    let ranks: Vec<Value> = status["ranks"].as_array().unwrap().iter().map(rank).collect();
    json!([status["summary"], status["abandoned"], status["world_size"], ranks])
}

/// What the status the server last wrote of `run` says of it (`said`), after one more pass.
async fn written(server: &Server, root: &Path, run: &str) -> Value {
    server.ingest.write_watchdog().await;
    said(&serde_json::from_str(&status_text(root, run)).unwrap())
}

/// What the SDK's sender opens a stream with: the descriptor, and the batch of no rows that asks what is stored, which
/// names the attempt of its process.
fn asking(run: &str, rank: i32, attempt: i64) -> Vec<FlightData> {
    let metadata = meta_of(run, rank, &(0..0), 0, attempt, None);
    msgs_of(run, rank, batch(run, 0..0), &metadata, true)
}

/// A job started again and then given up for good, both ranks lost: the earlier attempt's process of rank 0, still alive,
/// does what the SDK does once it reaches the server again, a heartbeat and a stream that asks what is stored and then
/// sends its rows. Nothing of either rank changes, and a stream of a job started after it is that job's start. Until
/// Dec 23, 2026 the stream's opening brought a run not held back as a resume before its first batch named the attempt,
/// and the run stayed so: it read active, not abandoned, every rank with a fresh window.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_stream_of_an_earlier_attempt_leaves_an_abandoned_run_abandoned() {
    for way in WAYS {
        let (dir, run) = (tempfile::tempdir().unwrap(), "earlier-stream-given-up");
        let server = job_given_up(dir.path(), run, way).await;
        let before = written(&server, dir.path(), run).await;
        let lost = |rank: i32| json!([rank, "lost", "dropped", RESUMED, 7]);
        assert_eq!(before, json!(["stalled", true, null, [lost(0), lost(1)]]), "{way}");

        heartbeat(&server.address, run, 0, ATTEMPT).await;
        let mut earlier = open_stream(&server.address, asking(run, 0, ATTEMPT), 1).await;
        assert_eq!(
            written(&server, dir.path(), run).await,
            before,
            "{way}: after the earlier attempt's stream asked what is stored"
        );
        let steps = 5..7;
        let metadata = meta_of(run, 0, &steps, 70, ATTEMPT, None);
        let rows = msgs_of(run, 0, batch_of(run, 0, ATTEMPT, steps), &metadata, false);
        send(&mut earlier, rows).await;
        assert_eq!(
            written(&server, dir.path(), run).await,
            before,
            "{way}: after the earlier attempt's rows"
        );
        earlier.fail(run).await;
        assert_eq!(
            written(&server, dir.path(), run).await,
            before,
            "{way}: after the earlier attempt's stream ended"
        );

        let later = open_stream(&server.address, asking(run, 0, RESUMED + 1), 1).await;
        let status = server.ingest.watchdog_statuses()[run].clone();
        let came = &status["ranks"][0];
        assert_eq!(
            json!([status["abandoned"], came["stream"], came["attempt"], came["last_step"]]),
            json!([false, "open", RESUMED + 1, null]),
            "{way}: after the stream of a job started after it"
        );
        later.fail(run).await;
    }
}

/// The same when the earlier attempt's processes of both ranks reach a server that does not hold the run at once, as
/// after a restart of the server: both streams open, each process beats, and then each asks what is stored. The run is
/// back, as a stream that has named no attempt brings it, until the last of them has named the earlier attempt, and is
/// then as it settled.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_streams_of_an_earlier_attempt_s_ranks_leave_an_abandoned_run_abandoned() {
    for way in ["let go of", "found after a restart"] {
        let (dir, run) = (tempfile::tempdir().unwrap(), "earlier-streams-given-up");
        let server = job_given_up(dir.path(), run, way).await;
        let before = written(&server, dir.path(), run).await;
        let mut open = Vec::new();
        for rank in [0, 1] {
            let mut opening = asking(run, rank, ATTEMPT);
            let question = opening.split_off(1);
            open.push((open_stream(&server.address, opening, 0).await, question));
        }
        until("both streams open", || {
            let statuses = server.ingest.watchdog_statuses();
            statuses.get(run).is_some_and(|status| {
                status["ranks"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .all(|rank| rank["stream"] == "open")
            })
        })
        .await;
        for rank in [0, 1] {
            heartbeat(&server.address, run, rank, ATTEMPT).await;
        }
        for (stream, question) in &mut open {
            send(stream, std::mem::take(question)).await;
        }
        assert_eq!(written(&server, dir.path(), run).await, before, "{way}");
        for (stream, _) in open {
            stream.fail(run).await;
        }
        assert_eq!(
            written(&server, dir.path(), run).await,
            before,
            "{way}: after the streams ended"
        );
    }
}

/// What stays as it was of a stream on an abandoned run the server does not hold: a stream brings the run back at its
/// opening, every unfinished rank with a fresh window, while it has named no attempt, and the run stays back when the
/// stream ends having sent nothing, when its first batch names no attempt (a sender from before Nov 19, 2026), and when
/// it names the attempt the run settled with or one of a job started after it.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_stream_that_names_no_earlier_attempt_brings_an_abandoned_run_back() {
    let steps = 20..22;
    for way in ["let go of", "found after a restart"] {
        for first in ["nothing", "rows of no sender", "the owner", "a job started after it"] {
            let (dir, run) = (tempfile::tempdir().unwrap(), "stream-given-up");
            let server = job_given_up(dir.path(), run, way).await;
            let mut opening = match first {
                "rows of no sender" => {
                    let metadata = v3_keys(run, 0, &steps, 220).to_string();
                    msgs_of(run, 0, batch_of(run, 0, RESUMED + 1, steps.clone()), &metadata, true)
                }
                "the owner" => asking(run, 0, RESUMED),
                _ => asking(run, 0, RESUMED + 1),
            };
            let batch = opening.split_off(1);
            let mut stream = open_stream(&server.address, opening, 0).await;
            let back = |rank0: Value| {
                json!([
                    "active",
                    false,
                    null,
                    [rank0, [1, "reconnecting", "dropped", RESUMED, 7]]
                ])
            };
            let opened = back(json!([0, "active", "open", RESUMED, 7]));
            until("the stream's opening", || {
                let statuses = server.ingest.watchdog_statuses();
                statuses.get(run).is_some_and(|status| said(status) == opened)
            })
            .await;
            assert_eq!(written(&server, dir.path(), run).await, opened, "{way}, {first}: open");
            let then = match first {
                "nothing" => {
                    drop(stream);
                    until("the stream's end", || entry(&server, run)["stream"] != "open").await;
                    back(json!([0, "reconnecting", "dropped", RESUMED, 7]))
                }
                "rows of no sender" => {
                    send(&mut stream, batch).await;
                    back(json!([0, "active", "open", RESUMED + 1, 21]))
                }
                "the owner" => {
                    send(&mut stream, batch).await;
                    opened.clone()
                }
                _ => {
                    send(&mut stream, batch).await;
                    back(json!([0, "starting", "open", RESUMED + 1, null]))
                }
            };
            assert_eq!(written(&server, dir.path(), run).await, then, "{way}, {first}");
        }
    }
}

/// A job of three ranks killed and started again with one, which was then given up for good: the process of a rank only
/// the killed job had, still alive, beats and sends its rows over a stream, as the SDK does. Nothing changes. Until
/// Dec 23, 2026 the stream's opening brought a run not held back as a resume, its rank with a fresh window.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_late_stream_of_a_larger_jobs_rank_leaves_the_smaller_one_abandoned() {
    for way in WAYS {
        let (dir, run) = (tempfile::tempdir().unwrap(), "late-stream-given-up");
        let server = smaller_job_given_up(dir.path(), run, way).await;
        let before = written(&server, dir.path(), run).await;
        assert_eq!(
            before,
            json!(["stalled", true, 1, [[0, "lost", "dropped", RESUMED, 3]]]),
            "{way}"
        );
        heartbeat(&server.address, run, 2, ATTEMPT).await;
        let mut late = open_stream(&server.address, asking(run, 2, ATTEMPT), 1).await;
        assert_eq!(
            written(&server, dir.path(), run).await,
            before,
            "{way}: after the killed job's stream asked what is stored"
        );
        let steps = 2..4;
        let rows = batch_of(run, 2, ATTEMPT, steps.clone());
        send(
            &mut late,
            msgs_of(run, 2, rows, &sized(run, 2, &steps, 40, ATTEMPT, 3), false),
        )
        .await;
        assert_eq!(
            written(&server, dir.path(), run).await,
            before,
            "{way}: after the killed job's rows"
        );
        late.fail(run).await;
        assert_eq!(
            written(&server, dir.path(), run).await,
            before,
            "{way}: after the killed job's stream ended"
        );
    }
}

/// The same from a records folder: the beat file, or the end marker, of a rank only the killed job had is nothing new
/// about a run let go of, and a beat file of a job started after both on that rank is that job's start. Until
/// Dec 23, 2026 either brought the run back as a resume: it read active, its rank `reconnecting`.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_folders_beat_or_end_of_a_larger_jobs_rank_leaves_the_smaller_one_abandoned() {
    for way in WAYS {
        for late in ["a beat", "an end"] {
            let (dir, run) = (tempfile::tempdir().unwrap(), "late-folder-given-up");
            let server = smaller_job_given_up(dir.path(), run, way).await;
            let ingest = &server.ingest;
            let before = written(&server, dir.path(), run).await;
            let taken = if late == "a beat" {
                ingest.folder_beat(run, 2, &beat_of(run, 2, ATTEMPT, 9)).await
            } else {
                let closed = Some(RankEnd::closed("closed", None));
                ingest.folder_end(run, 2, closed, Some(ATTEMPT)).await
            };
            assert_eq!(taken.unwrap(), way == "held", "{way}, {late}: whether it is taken");
            assert_eq!(
                ingest.watchdog_statuses().contains_key(run),
                way == "held",
                "{way}, {late}: whether the run is held after it"
            );
            assert_eq!(written(&server, dir.path(), run).await, before, "{way}, {late}");

            let beat = beat_of(run, 2, RESUMED + 1, 1);
            assert!(ingest.folder_beat(run, 2, &beat).await.unwrap(), "{way}, {late}");
            let status = ingest.watchdog_statuses()[run].clone();
            let came = &status["ranks"][1];
            assert_eq!(
                json!([came["rank"], came["attempt"], came["last_step"]]),
                json!([2, RESUMED + 1, null]),
                "{way}, {late}: after the beat file of a job started after both"
            );
        }
    }
}

/// The same while the smaller job trains, on a server started again since the killed job's ranks were last heard of.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_late_beat_of_a_larger_jobs_rank_leaves_the_smaller_one_active_after_a_restart() {
    let (dir, run) = (tempfile::tempdir().unwrap(), "late-beat");
    let server = start(dir.path(), config()).await;
    killed_job_of_three(&server, run).await;
    let first = |steps: std::ops::Range<i64>| {
        let (rows, end) = (batch_of(run, 0, RESUMED, steps.clone()), 10 * steps.end);
        msgs_of(run, 0, rows, &sized(run, 0, &steps, end, RESUMED, 1), true)
    };
    let owner = open_stream(&server.address, first(2..4), 1).await;
    assert_eq!(judged(&server, run), json!(["active", 1, [0]]));
    server.ingest.write_watchdog().await;
    drop((owner, server));
    let server = start(dir.path(), config()).await;
    assert_eq!(server.ingest.restore_watchdog().await.unwrap(), 1);
    let owner = open_stream(&server.address, first(4..6), 1).await;
    heartbeat(&server.address, run, 2, ATTEMPT).await;
    assert_eq!(judged(&server, run), json!(["active", 1, [0]]));
    owner.fail(run).await;
}

/// The end marker an earlier attempt's process writes when it closes after its job was started again, read from a records
/// folder once the run has settled.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_end_marker_of_an_earlier_attempt_leaves_a_run_as_it_settled() {
    for settled in ["finished", "abandoned"] {
        for way in WAYS {
            let (dir, run) = (tempfile::tempdir().unwrap(), "earlier-end");
            let config = IngestConfig {
                abandon_after: Duration::from_millis(300),
                ..config_of(way)
            };
            let mut server = start(dir.path(), config.clone()).await;
            let ingest = &server.ingest;
            let closed = RankEnd::closed("closed", None);
            for (attempt, steps) in [(ATTEMPT, 0..5), (RESUMED, 5..8)] {
                let mut rows = ingest.folder_rows(run, 0).unwrap();
                let metadata = fmeta(run, 0, &steps, 10 * steps.end);
                rows.put(batch_of(run, 0, attempt, steps), metadata.as_bytes())
                    .await
                    .unwrap();
                rows.close().await.unwrap();
            }
            let mut beat = beat_of(run, 0, RESUMED, 1);
            beat.interval_seconds = 0.05;
            assert!(ingest.folder_beat(run, 0, &beat).await.unwrap());
            if settled == "finished" {
                let end = Some(closed.clone());
                assert!(ingest.folder_end(run, 0, end, Some(RESUMED)).await.unwrap());
            }
            until(settled, || {
                let status = &ingest.watchdog_statuses()[run];
                status["summary"] == settled || (status["abandoned"] == true && status["ranks"][0]["state"] == "lost")
            })
            .await;
            ingest.write_watchdog().await;
            assert_eq!(ingest.watchdog_statuses().contains_key(run), way != "let go of");
            if way == "found after a restart" {
                drop(server);
                server = start(dir.path(), config).await;
                assert_eq!(server.ingest.restore_watchdog().await.unwrap(), 0);
            }
            let written = || {
                let status: Value = serde_json::from_str(&status_text(dir.path(), run)).unwrap();
                json!([status["summary"], status["abandoned"], shown(&status["ranks"][0])])
            };
            let before = written();
            let expected = if settled == "finished" {
                json!(["finished", RESUMED, 7, "closed"])
            } else {
                json!(["lost", RESUMED, 7, null])
            };
            assert_eq!(before[2], expected, "{settled}, {way}");
            let taken = server.ingest.folder_end(run, 0, Some(closed), Some(ATTEMPT)).await;
            assert!(!taken.unwrap(), "{settled}, {way}");
            server.ingest.write_watchdog().await;
            assert_eq!(written(), before, "{settled}, {way}");
        }
    }
}

/// Two sessions that wrote one records file at once: the first rows the server takes of the rank end with one of the
/// earlier session.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_newest_attempts_last_step_is_shown_whichever_rows_end_the_first_batch() {
    for earlier_last in [true, false] {
        let (dir, run) = (tempfile::tempdir().unwrap(), "interleaved");
        let server = start(dir.path(), config()).await;
        let mut pieces = vec![batch_of(run, 0, ATTEMPT, 0..3), batch_of(run, 0, RESUMED, 3..8)];
        if earlier_last {
            pieces.push(batch_of(run, 0, ATTEMPT, 8..9));
        }
        let batch = arrow::compute::concat_batches(&pieces[0].schema(), &pieces).unwrap();
        let steps = 0..batch.num_rows() as i64;
        let mut rows = server.ingest.folder_rows(run, 0).unwrap();
        let metadata = fmeta(run, 0, &steps, 10 * steps.end);
        rows.put(batch, metadata.as_bytes()).await.unwrap();
        rows.close().await.unwrap();
        assert_eq!(stored_steps(dir.path(), run), steps.clone().collect::<Vec<_>>());
        let read = |server: &Server| {
            let rank = entry(server, run);
            json!([rank["attempt"], rank["last_step"], rank["superseded_rows"]])
        };
        let expected = json!([RESUMED, 7, steps.end - 5]);
        assert_eq!(
            read(&server),
            expected,
            "a row of the earlier session last: {earlier_last}"
        );
        server.ingest.write_watchdog().await;
        drop(server);
        let again = start(dir.path(), config()).await;
        assert_eq!(again.ingest.restore_watchdog().await.unwrap(), 1);
        assert_eq!(read(&again), expected, "after a restart: {earlier_last}");
    }
}

/// A line of a records file whose version the server does not read is dropped and counted, and the attempt it names does
/// not take the rank: the session whose lines are stored goes on moving the last step.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_folders_row_that_is_not_stored_gives_its_attempt_no_place() {
    let (dir, run) = (tempfile::tempdir().unwrap(), "unread-version");
    let server = start(dir.path(), config()).await;
    let mut rows = server.ingest.folder_rows(run, 0).unwrap();
    let unread = {
        let batch = batch_of(run, 0, RESUMED, 3..4);
        let mut columns = batch.columns().to_vec();
        columns[batch.schema().index_of("schema_version").unwrap()] =
            Arc::new(arrow::array::Int32Array::from(vec![99]));
        RecordBatch::try_new(batch.schema(), columns).unwrap()
    };
    for (batch, steps) in [
        (batch_of(run, 0, ATTEMPT, 0..3), 0..3),
        (unread, 3..4),
        (batch_of(run, 0, ATTEMPT, 4..6), 4..6),
    ] {
        let metadata = fmeta(run, 0, &steps, 10 * steps.end);
        rows.put(batch, metadata.as_bytes()).await.unwrap();
    }
    rows.close().await.unwrap();
    assert_eq!(stored_steps(dir.path(), run), [0, 1, 2, 4, 5]);
    let rank = entry(&server, run);
    assert_eq!(
        json!([
            rank["attempt"],
            rank["last_step"],
            rank["superseded_rows"],
            rank["dropped_row_keys"]
        ]),
        json!([ATTEMPT, 5, null, {"unsupported_schema_version": 1}]),
        "{rank}"
    );
}

/// The same of a batch refused for a row of another run, which the folder's reader leaves out before it: the reader
/// begins again from the offset acknowledged.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_folders_batch_refused_for_a_row_of_another_run_places_nothing() {
    let (dir, run) = (tempfile::tempdir().unwrap(), "foreign-row");
    let server = start(dir.path(), config()).await;
    let foreign = [batch_of(run, 0, ATTEMPT, 3..4), batch_of("other", 0, RESUMED, 4..5)];
    let foreign = arrow::compute::concat_batches(&foreign[0].schema(), &foreign).unwrap();
    for (batch, steps, refused) in [
        (batch_of(run, 0, ATTEMPT, 0..3), 0..3, false),
        (foreign, 3..5, true),
        (batch_of(run, 0, ATTEMPT, 3..6), 3..6, false),
    ] {
        let mut rows = server.ingest.folder_rows(run, 0).unwrap();
        let metadata = fmeta(run, 0, &steps, 10 * steps.end);
        let put = rows.put(batch, metadata.as_bytes()).await;
        let code = put.err().map(|status| status.code());
        assert_eq!(code, refused.then_some(tonic::Code::InvalidArgument), "{steps:?}");
        rows.close().await.unwrap();
    }
    assert_eq!(stored_steps(dir.path(), run), [0, 1, 2, 3, 4, 5]);
    let rank = entry(&server, run);
    assert_eq!(
        json!([rank["attempt"], rank["last_step"], rank["superseded_rows"]]),
        json!([ATTEMPT, 5, null]),
        "{rank}"
    );
}

use tensorquill_server::judge::JudgeIntake;

fn with_judge(store: &Arc<object_store::memory::InMemory>) -> Arc<Ingest> {
    Ingest::new(
        Storage::new(store.clone(), "".into()),
        IngestConfig {
            judge_intake: true,
            ..let_go_config()
        },
    )
}

pub(super) async fn finished_rank(ingest: &Arc<Ingest>, run: &str, rank: i32, world: i32, attempt: i64, step: i64) {
    let mut rows = ingest.folder_rows(run, rank).unwrap();
    let steps = step..step + 1;
    let mut meta = v3_keys(run, rank, &steps, (step + 1) * 10);
    meta["world_size"] = json!(world);
    rows.put(batch_of(run, rank, attempt, steps), meta.to_string().as_bytes())
        .await
        .unwrap();
    rows.close().await.unwrap();
    ingest
        .folder_end(run, rank, Some(RankEnd::closed("closed", None)), Some(attempt))
        .await
        .unwrap();
}

pub(super) async fn judge_rank(ingest: &Arc<Ingest>, run: &str, rank: i32, attempt: i64, step: i64, spike: bool) {
    let incidents = if spike {
        json!([{"kind":"update_spike","severity":"critical","steps":[step,step]}])
    } else {
        json!([])
    };
    let report = json!({"schema_version": 1, "source": "tensorquill-server", "engine":"python",
        "run_id":run,"rank":rank,"attempt":attempt,"last_step":step,
        "incidents":incidents,"not_checked":[],"kind_checks":{}});
    ingest
        .put_report(run, rank, report.to_string().into_bytes())
        .await
        .unwrap();
}

#[tokio::test]
async fn a_smaller_job_keeps_the_incident_of_an_earlier_rank_after_eviction() {
    let (store, run) = (Arc::new(object_store::memory::InMemory::new()), "earlier-spike");
    let storage = Storage::new(store.clone(), "".into());
    let ingest = with_judge(&store);
    for rank in 0..4 {
        finished_rank(&ingest, run, rank, 4, ATTEMPT, 0).await;
        judge_rank(&ingest, run, rank, ATTEMPT, 0, rank == 3).await;
    }
    for rank in 0..2 {
        finished_rank(&ingest, run, rank, 2, RESUMED, 1).await;
        judge_rank(&ingest, run, rank, RESUMED, 1, false).await;
    }
    ingest.write_watchdog().await;
    let before = storage.read_status(run).await.unwrap().unwrap();
    assert_eq!(before["run_state"]["state"], "unhealthy");
    assert!(!ingest.watchdog_statuses().contains_key(run));
    let comparison = json!({"duplicate_batches":null,"ranks_compared":[0,1],"replica":null});
    ingest.put_cross_rank(run, comparison).await.unwrap();
    let after = storage.read_status(run).await.unwrap().unwrap();
    assert_eq!(after["ranks"].as_array().unwrap().len(), 2);
    assert_eq!(after["run_state"]["state"], "unhealthy");
}

#[tokio::test]
async fn a_report_of_an_omitted_rank_replaces_the_one_read_at_restart() {
    let (store, run) = (Arc::new(object_store::memory::InMemory::new()), "omitted-report");
    let storage = Storage::new(store.clone(), "".into());
    let ingest = with_judge(&store);
    for rank in 0..2 {
        finished_rank(&ingest, run, rank, 2, ATTEMPT, 0).await;
        judge_rank(&ingest, run, rank, ATTEMPT, 0, false).await;
    }
    finished_rank(&ingest, run, 0, 1, RESUMED, 1).await;
    judge_rank(&ingest, run, 0, RESUMED, 1, false).await;
    ingest.write_watchdog().await;
    let again = with_judge(&store);
    again.restore_watchdog().await.unwrap();
    let comparison = json!({"duplicate_batches":null,"ranks_compared":[0],"replica":null});
    again.put_cross_rank(run, comparison).await.unwrap();
    let before = storage.read_status(run).await.unwrap().unwrap();
    assert_eq!(before["run_state"]["state"], "healthy");
    judge_rank(&again, run, 1, ATTEMPT, 0, true).await;
    again.write_watchdog().await;
    let after = storage.read_status(run).await.unwrap().unwrap();
    assert_eq!(after["run_state"]["state"], "unhealthy");
}

#[tokio::test]
async fn an_archived_prefix_and_a_late_close_do_not_change_who_returned_after_restart() {
    for chunk in [2, 1] {
        let (store, run) = (Arc::new(object_store::memory::InMemory::new()), "archive");
        let storage = Storage::new(store.clone(), "".into());
        let ingest = with_judge(&store);
        finished_rank(&ingest, run, 0, 2, ATTEMPT, 0).await;
        let pieces = [batch_of(run, 1, ATTEMPT - 1, 0..1), batch_of(run, 1, ATTEMPT + 1, 1..2)];
        let mut rows = ingest.folder_rows(run, 1).unwrap();
        for (index, group) in pieces.chunks(chunk).enumerate() {
            let batch = arrow::compute::concat_batches(&pieces[0].schema(), group).unwrap();
            let steps = (index * chunk) as i64..((index + 1) * chunk) as i64;
            let mut meta = v3_keys(run, 1, &steps, steps.end * 10);
            meta["world_size"] = json!(2);
            rows.put(batch, meta.to_string().as_bytes()).await.unwrap();
        }
        rows.close().await.unwrap();
        ingest
            .folder_end(run, 1, Some(RankEnd::closed("closed", None)), Some(ATTEMPT + 1))
            .await
            .unwrap();
        judge_rank(&ingest, run, 0, ATTEMPT, 0, false).await;
        judge_rank(&ingest, run, 1, ATTEMPT + 1, 1, false).await;
        ingest.write_watchdog().await;
        let old = storage.read_status(run).await.unwrap().unwrap();
        assert_eq!(old["summary"], "finished");
        assert_eq!(old["run_state"]["state"], "healthy");

        finished_rank(&ingest, run, 0, 2, RESUMED, 2).await;
        judge_rank(&ingest, run, 0, RESUMED, 2, false).await;
        ingest.write_watchdog().await;
        let again = with_judge(&store);
        assert_eq!(again.restore_watchdog().await.unwrap(), 1);
        finished_rank(&again, run, 1, 2, ATTEMPT + 1, 2).await;
        again.write_watchdog().await;
        let stale = storage.read_status(run).await.unwrap().unwrap();
        assert_eq!(stale["summary"], "active");
        assert_eq!(stale["ranks"].as_array().unwrap().len(), 1);
        assert_eq!(stale["run_state"]["state"], "unknown");

        finished_rank(&again, run, 1, 2, RESUMED + 1, 3).await;
        judge_rank(&again, run, 1, RESUMED + 1, 3, false).await;
        again.write_watchdog().await;
        let returned = storage.read_status(run).await.unwrap().unwrap();
        assert_eq!(returned["summary"], "finished");
        assert_eq!(returned["run_state"]["state"], "healthy");
    }
}

/// Stop between a rank's claim by heartbeat and its first batch, then let it finish.
async fn retry_after_heartbeat(rank: i32, prefix: bool) -> Value {
    let (store, run) = (Arc::new(object_store::memory::InMemory::new()), "retry-beat");
    let storage = Storage::new(store.clone(), "".into());
    let settings = || IngestConfig {
        judge_intake: true,
        silent_floor: Duration::ZERO,
        ..let_go_config()
    };
    let server = start_over(store.clone(), settings()).await;
    if prefix {
        finished_rank(&server.ingest, run, 1, 2, ATTEMPT - 1, 0).await;
    }
    for (member, attempt) in [(1, ATTEMPT + 1), (0, ATTEMPT)] {
        finished_rank(&server.ingest, run, member, 2, attempt, 1).await;
        judge_rank(&server.ingest, run, member, attempt, 1, false).await;
    }
    server.ingest.write_watchdog().await;
    assert_eq!(
        storage.read_status(run).await.unwrap().unwrap()["run_state"]["state"],
        "healthy"
    );
    if rank == 1 {
        finished_rank(&server.ingest, run, 0, 2, RESUMED, 2).await;
        judge_rank(&server.ingest, run, 0, RESUMED, 2, false).await;
    }
    let attempt = RESUMED + i64::from(rank);
    heartbeat(&server.address, run, rank, attempt).await;
    server.ingest.write_watchdog().await;
    drop(server);

    let again = start_over(store, settings()).await;
    assert_eq!(again.ingest.restore_watchdog().await.unwrap(), 1);
    finished_rank(&again.ingest, run, rank, 2, attempt, 3).await;
    judge_rank(&again.ingest, run, rank, attempt, 3, false).await;
    again.ingest.write_watchdog().await;
    storage.read_status(run).await.unwrap().unwrap()
}

#[tokio::test]
async fn a_first_heartbeat_before_restart_does_not_let_an_old_close_finish_the_retry() {
    for prefix in [false, true] {
        let status = retry_after_heartbeat(0, prefix).await;
        assert_eq!(status["summary"], "degraded");
        assert_eq!(status["missing_ranks"], json!([1]));
        assert_eq!(status["run_state"]["state"], "unknown");
    }
}

#[tokio::test]
async fn a_returning_heartbeat_before_restart_lets_the_last_rank_finish_the_retry() {
    for prefix in [false, true] {
        let status = retry_after_heartbeat(1, prefix).await;
        assert_eq!(status["summary"], "finished");
        assert_eq!(status["run_state"]["state"], "healthy");
    }
}

#[tokio::test]
async fn the_first_stream_after_a_restart_with_recording_off_still_starts_a_retry() {
    for (dropped, beat) in [(false, false), (true, false), (true, true)] {
        first_stream_after_restart(dropped, beat).await;
    }
}

async fn first_stream_after_restart(dropped: bool, beat: bool) {
    let (store, run) = (Arc::new(object_store::memory::InMemory::new()), "streams");
    let first = start_over(store.clone(), config()).await;
    if dropped {
        sent(&first, run, ATTEMPT, 0..1, false).await;
    } else {
        finished_rank(&first.ingest, run, 0, 2, ATTEMPT, 0).await;
    }
    finished_rank(&first.ingest, run, 1, 2, ATTEMPT, 0).await;
    drop(first);
    let off = start_over(store.clone(), config()).await;
    off.ingest.restore_watchdog().await.unwrap();
    if beat {
        heartbeat(&off.address, run, 0, RESUMED).await;
    }
    let mut messages = msgs_of(
        run,
        0,
        batch_of(run, 0, RESUMED, 1..2),
        &sized(run, 0, &(1..2), 20, RESUMED, 2),
        true,
    );
    let end = json!({"state":"closed","outcome":"closed"});
    messages.extend(msgs_of(
        run,
        0,
        batch(run, 0..0),
        &meta_of(run, 0, &(0..0), 20, RESUMED, Some(&end)),
        false,
    ));
    assert!(put(&off.address, messages).await.1.is_none());
    drop(off);

    let again = with_judge(&store);
    again.restore_watchdog().await.unwrap();
    let status = &again.watchdog_statuses()[run];
    assert_eq!(status["summary"], "active");
    assert_eq!(status["ranks"].as_array().unwrap().len(), 1);
    drop(again);
    let after_grace = Ingest::new(
        Storage::new(store, "".into()),
        IngestConfig {
            silent_floor: Duration::ZERO,
            ..let_go_config()
        },
    );
    after_grace.restore_watchdog().await.unwrap();
    assert_eq!(after_grace.watchdog_statuses()[run]["missing_ranks"], json!([1]));
}

#[tokio::test]
async fn enabling_recording_counts_only_ends_from_the_current_job() {
    for (prefix, restart, recorded) in [
        (false, false, false),
        (true, false, false),
        (true, true, false),
        (true, true, true),
    ] {
        let (store, run) = (Arc::new(object_store::memory::InMemory::new()), "retry");
        let storage = Storage::new(store.clone(), "".into());
        let first = if recorded { let_go_config() } else { config() };
        let mut off = Ingest::new(Storage::new(store.clone(), "".into()), first);
        if prefix {
            for attempt in [40, 60, 80] {
                finished_rank(&off, run, 1, 2, attempt, 0).await;
            }
        }
        finished_rank(&off, run, 1, 2, 101, 0).await;
        finished_rank(&off, run, 0, 2, 100, 0).await;
        if recorded {
            off.write_watchdog().await;
        }
        let before = storage.read_status(run).await.unwrap();
        assert_eq!(
            before.as_ref().map(|s| &s["summary"]),
            recorded.then_some(&json!("finished"))
        );
        if restart {
            drop(off);
            off = Ingest::new(Storage::new(store.clone(), "".into()), config());
            off.restore_watchdog().await.unwrap();
        }
        finished_rank(&off, run, 0, 2, 200, 9).await;
        assert_eq!(off.watchdog_statuses()[run]["summary"], "active");
        drop(off);
        assert_eq!(storage.read_status(run).await.unwrap(), before);

        let start = || {
            Ingest::new(
                Storage::new(store.clone(), "".into()),
                IngestConfig {
                    judge_intake: true,
                    silent_floor: Duration::ZERO,
                    ..let_go_config()
                },
            )
        };
        let again = start();
        again.restore_watchdog().await.unwrap();
        judge_rank(&again, run, 0, 200, 9, false).await;
        judge_rank(&again, run, 1, 101, 0, false).await;
        again.write_watchdog().await;
        let status = storage.read_status(run).await.unwrap().unwrap();
        assert_eq!(status["summary"], "degraded");
        assert_eq!(status["missing_ranks"], json!([1]));
        assert_eq!(status["run_state"]["state"], "unknown");

        drop(again);
        let again = start();
        again.restore_watchdog().await.unwrap();
        again.write_watchdog().await;
        let restored = storage.read_status(run).await.unwrap().unwrap();
        assert_eq!(restored["missing_ranks"], json!([1]));
        assert_eq!(restored["run_state"]["state"], "unknown");

        finished_rank(&again, run, 1, 2, 201, 9).await;
        judge_rank(&again, run, 1, 201, 9, false).await;
        again.write_watchdog().await;
        let returned = storage.read_status(run).await.unwrap().unwrap();
        assert_eq!(returned["summary"], "finished");
        assert_eq!(returned["run_state"]["state"], "healthy");
    }
}

#[tokio::test]
async fn a_retry_is_missing_a_previously_finished_rank_even_after_a_restart() {
    for clock_set_back in [false, true] {
        retry_missing_a_finished_rank(clock_set_back).await;
    }
}

async fn retry_missing_a_finished_rank(clock_set_back: bool) {
    let (store, run) = (Arc::new(object_store::memory::InMemory::new()), "retry");
    let storage = Storage::new(store.clone(), "".into());
    let start = || {
        Ingest::new(
            Storage::new(store.clone(), "".into()),
            IngestConfig {
                judge_intake: true,
                silent_floor: Duration::ZERO,
                ..let_go_config()
            },
        )
    };
    let ingest = start();
    for rank in 0..3 {
        finished_rank(&ingest, run, rank, 3, ATTEMPT, 0).await;
        judge_rank(&ingest, run, rank, ATTEMPT, 0, false).await;
    }
    finished_rank(&ingest, run, 0, 2, RESUMED, 1).await;
    judge_rank(&ingest, run, 0, RESUMED, 1, false).await;
    ingest.write_watchdog().await;
    let mut before = storage.read_status(run).await.unwrap().unwrap();
    assert_eq!(before["missing_ranks"], json!([1]), "{before}");
    assert_eq!(before["run_state"]["state"], "unknown");
    drop(ingest);
    if clock_set_back {
        // The status says an hour later than the clock of the server that starts on it.
        before["written_at_ms"] = json!(before["written_at_ms"].as_i64().unwrap() + 3_600_000);
        storage.write_status(run, &before).await.unwrap();
    }
    let again = start();
    assert_eq!(again.restore_watchdog().await.unwrap(), 1);
    again.write_watchdog().await;
    let after = storage.read_status(run).await.unwrap().unwrap();
    assert_eq!(after["missing_ranks"], json!([1]), "{after}");
    assert_eq!(after["run_state"]["state"], "unknown");
    finished_rank(&again, run, 1, 2, RESUMED + 1, 1).await;
    again.write_watchdog().await;
    let returned = storage.read_status(run).await.unwrap().unwrap();
    assert_eq!(returned["summary"], "finished");
    assert_eq!(returned["run_state"]["state"], "unknown");
    judge_rank(&again, run, 1, RESUMED + 1, 1, false).await;
    again.write_watchdog().await;
    let judged = storage.read_status(run).await.unwrap().unwrap();
    assert_eq!(judged["run_state"]["state"], "healthy");
}
