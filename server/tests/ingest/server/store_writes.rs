//! Writes to the store: the quota, a put that fails or lands and loses its reply, ranks written at once, the
//! reads a restart costs, and the run manifest.

use super::*;

#[tokio::test]
async fn exceeding_the_128_mib_quota_returns_resource_exhausted() {
    assert_eq!(DEFAULT_QUOTA_BYTES, 128 * 1024 * 1024);
    let dir = tempfile::tempdir().unwrap();
    let config = IngestConfig {
        quota_bytes: DEFAULT_QUOTA_BYTES,
        ..manual()
    };
    let server = start(dir.path(), config, None).await;
    let wide = "x".repeat(50 * 1024 * 1024); // one 50 MiB row

    let mut first = open(&server, 0).await;
    first.send(batch_with(0, [0], &wide), 1).await;
    let mut second = open(&server, 1).await;
    second.send(batch_with(1, [0], &wide), 1).await;
    // Both rows are buffered, however long reading 100 MiB takes on a loaded machine (a fixed
    // wait here failed under load).
    until_within("both 50 MiB rows buffered", SLOW_BOUND, || {
        server.ingest.buffered_bytes() >= 100 * 1024 * 1024
    })
    .await;

    // A third rank's 50 MiB would pass 128 MiB: refused, and nothing of it is kept.
    let mut third = open(&server, 2).await;
    third.send(batch_with(2, [0], &wide), 1).await;
    assert_eq!(third.ack().await, Err(Code::ResourceExhausted));
    assert!(server.ingest.buffered_bytes() <= DEFAULT_QUOTA_BYTES);
    // While the third was refused, neither of the first two was written or acknowledged.
    assert!(first.no_ack_within(Duration::from_millis(100)).await);
    assert!(second.no_ack_within(Duration::from_millis(100)).await);

    // Once a buffer is written there is room, and the retry is accepted.
    assert_eq!(first.finish().await, vec![1]);
    let mut third = open(&server, 2).await;
    third.send(batch_with(2, [0], &wide), 1).await;
    assert_eq!(third.finish().await, vec![1]);
    assert_eq!(second.finish().await, vec![1]);
    assert_eq!(server.ingest.buffered_bytes(), 0);
    assert_eq!(stored_steps(dir.path()).len(), 3);
}

/// A refused stream's sender is told why, read through a real client, while it still has
/// batches queued behind the refused one: its DATA is in flight when the server stops reading
/// and drops the request stream, before the error is sent. The review of Nov 18, 2026 (RUST-01)
/// held that this order would show as `Unknown: h2 protocol error: error reading a body from
/// connection`. It does not: dropping the request body alone resets nothing while the response
/// is open (h2 0.4.20, `RecvStream::drop`), the status goes out as trailers, and the reset that
/// follows is `NO_ERROR`, which hyper reads as the end of the body. Many streams at once, on a
/// runtime with several threads as the binary has.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_refused_stream_is_told_its_status_while_more_batches_are_in_flight() {
    let dir = tempfile::tempdir().unwrap();
    let wide = "x".repeat(1024 * 1024); // one 1 MiB row
    let config = IngestConfig {
        quota_bytes: 3 * 1024 * 1024 / 2,
        ..manual()
    };
    let server = start(dir.path(), config, None).await;
    // One rank holds 1 MiB, so every other rank's 1 MiB row is over the quota.
    let mut holder = open(&server, 1000).await;
    holder.send(batch_with(1000, [0], &wide), 1).await;
    until_within("the holder's row buffered", SLOW_BOUND, || {
        server.ingest.buffered_bytes() >= 1024 * 1024
    })
    .await;

    let (rounds, at_once, queued): (i32, i32, i64) = (25, 8, 8);
    let mut seen: BTreeMap<String, usize> = BTreeMap::new();
    for round in 0..rounds {
        let mut streams = Vec::new();
        for slot in 0..at_once {
            let rank = round * at_once + slot;
            let address = server.address.clone();
            let wide = wide.clone();
            streams.push(tokio::spawn(async move {
                let mut put = open_at(&address, RUN, rank, None).await;
                if slot % 2 == 0 {
                    // Refused for its quota.
                    put.send(batch_with(rank, [0], &wide), 1).await;
                } else {
                    // Refused as a bad batch: rows of another rank.
                    put.send(batch_with(rank + 1, [0], &wide), 1).await;
                }
                for step in 1..=queued {
                    put.send(batch_with(rank, [step], &wide), step + 1).await;
                }
                refusal(&mut put).await
            }));
        }
        for stream in streams {
            *seen.entry(stream.await.unwrap()).or_default() += 1;
        }
    }
    let half = (rounds * at_once / 2) as usize;
    let expected = BTreeMap::from([
        (
            "InvalidArgument: a row belongs to another run or rank than the descriptor".to_string(),
            half,
        ),
        ("ResourceExhausted: ingest buffer full".to_string(), half),
    ]);
    assert_eq!(seen, expected);
    assert_eq!(holder.finish().await, vec![1]);
    assert_eq!(server.ingest.buffered_bytes(), 0);
}

#[tokio::test]
async fn a_full_quota_writes_the_ranks_own_buffer_before_refusing() {
    let dir = tempfile::tempdir().unwrap();
    // What one of the batches is charged, held by a server of its own.
    let one = {
        let alone = start_on(TestStore::new(), manual(), None).await;
        let mut put = open(&alone, 0).await;
        put.send(batch(0, 0..50), 1).await;
        until("the batch held", || alone.ingest.held(RUN, 0).is_some()).await;
        alone.ingest.buffered_bytes()
    };
    let config = IngestConfig {
        quota_bytes: one * 5 / 2,
        ..manual()
    };
    let server = start(dir.path(), config, None).await;
    let mut put = open(&server, 0).await;
    put.send(batch(0, 0..50), 1).await;
    put.send(batch(0, 50..100), 2).await;
    assert!(put.no_ack_within(Duration::from_millis(300)).await);
    put.send(batch(0, 100..150), 3).await; // does not fit beside the first two
    assert_eq!(
        put.ack().await,
        Ok(2),
        "the first two batches were written to make room"
    );
    assert_eq!(put.finish().await, vec![3]);
    assert_eq!(stored_steps(dir.path())[&0], (0..150).collect::<Vec<_>>());
}

// ---------------------------------------------------------------------------------------------
// Object-store behaviour that differs from local disk: a write that reports failure, latency,
// the listings a restart costs. `TestStore` is an in-memory store with knobs.

/// The part names stored in `store`, in order.
async fn names_in(store: &TestStore) -> Vec<String> {
    let mut names: Vec<String> = store
        .inner
        .list(None)
        .try_collect::<Vec<_>>()
        .await
        .unwrap()
        .into_iter()
        .filter(|object| object.location.extension() == Some("parquet"))
        .map(|object| object.location.to_string())
        .collect();
    names.sort();
    names
}

/// Every stored step of every part in `store`, in part order.
async fn steps_in(store: &TestStore) -> Vec<i64> {
    let mut steps = Vec::new();
    for name in names_in(store).await {
        let bytes = store
            .inner
            .get(&object_store::path::Path::from(name))
            .await
            .unwrap()
            .bytes()
            .await
            .unwrap();
        for batch in ParquetRecordBatchReaderBuilder::try_new(bytes)
            .unwrap()
            .build()
            .unwrap()
        {
            let batch = batch.unwrap();
            let column = batch
                .column_by_name("step")
                .unwrap()
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap();
            steps.extend(column.values().iter().copied());
        }
    }
    steps
}

#[tokio::test]
async fn a_put_that_failed_after_landing_cannot_leave_an_overlapping_part() {
    use std::sync::atomic::Ordering;
    let store = TestStore::new();
    let server = start_on(store.clone(), every_50(), None).await;
    for rank in [0, 1] {
        // The write of steps 0-49 lands, then the store reports failure: no acknowledgement, and the
        // rows stay buffered, so the buffer takes nothing else until a write of it succeeds.
        store.knobs.fail_puts.store(1, Ordering::SeqCst);
        store.knobs.commit_failed_puts.store(true, Ordering::SeqCst);
        let mut put = open(&server, rank).await;
        put.send(batch(rank, 0..50), 500).await;
        assert_eq!(put.ack().await, Err(Code::Unavailable));
        let mut put = open(&server, rank).await;
        if rank == 0 {
            // The sender comes back with the next rows: the earlier part is written again, with
            // the same name, before they are taken.
            put.send(batch(rank, 50..100), 1000).await;
            assert_eq!(put.ack().await, Ok(1000));
        } else {
            // It resends from its last acknowledged offset: the same rows, which are acknowledged
            // once the retried part is stored, then the next ones.
            put.send(batch(rank, 0..50), 500).await;
            assert_eq!(put.ack().await, Ok(500));
            put.send(batch(rank, 50..100), 1000).await;
            assert_eq!(put.ack().await, Ok(1000));
        }
    }
    let names = names_in(&store).await;
    assert_eq!(
        names,
        [
            "runs/run-a/rank=0/attempt=0/part-00000000-00000049.parquet",
            "runs/run-a/rank=0/attempt=0/part-00000050-00000099.parquet",
            "runs/run-a/rank=1/attempt=0/part-00000000-00000049.parquet",
            "runs/run-a/rank=1/attempt=0/part-00000050-00000099.parquet",
        ]
    );
    // Every step once: no duplicate rows beside the rewritten part.
    let mut steps = steps_in(&store).await;
    steps.sort();
    assert_eq!(steps.len(), 200);
    assert_eq!(
        steps[..100].iter().sum::<i64>() + steps[100..].iter().sum::<i64>(),
        2 * (0..100).sum::<i64>()
    );
    steps.dedup();
    assert_eq!(steps.len(), 100);
}

#[tokio::test]
async fn nothing_is_acknowledged_before_the_put_succeeds_and_the_quota_stays_held() {
    use std::sync::atomic::Ordering;
    let store = TestStore::new();
    store.knobs.fail_puts.store(2, Ordering::SeqCst);
    let server = start_on(store.clone(), every_50(), None).await;
    let mut put = open(&server, 0).await;
    put.send(batch(0, 0..50), 500).await;
    assert_eq!(put.ack().await, Err(Code::Unavailable));
    assert!(names_in(&store).await.is_empty());
    let held = server.ingest.buffered_bytes();
    assert!(
        held > 0,
        "the rows are still buffered and still count against the quota"
    );
    // A second failure changes nothing; the third write goes through.
    let mut put = open(&server, 0).await;
    put.send(batch(0, 0..50), 500).await;
    assert_eq!(put.ack().await, Err(Code::Unavailable));
    // Since lane S2 (Dec 5, 2026) the rows sent again are held against the buffered ones until those are stored, and
    // charged to the quota: more is held, never less, and all of it is given back once the part is stored.
    assert!(server.ingest.buffered_bytes() >= held);
    let mut put = open(&server, 0).await;
    put.send(batch(0, 0..50), 500).await;
    assert_eq!(put.ack().await, Ok(500));
    assert_eq!(server.ingest.buffered_bytes(), 0);
    assert_eq!(steps_in(&store).await, (0..50).collect::<Vec<_>>());
}

/// 32 ranks with one 10-step batch each, buffered and not yet written.
async fn buffered_ranks(server: &TestServer, ranks: i32) -> Vec<Put> {
    let mut puts = Vec::new();
    for rank in 0..ranks {
        let mut put = open(server, rank).await;
        put.send(batch(rank, 0..10), 100).await;
        puts.push(put);
    }
    // Every rank's batch is taken (the watchdog hears of a batch once its rows are buffered),
    // however slow the machine; then every buffer is older than a 50 ms flush interval.
    until_within("every batch is buffered", SLOW_BOUND, || {
        server.ingest.watchdog_statuses().get(RUN).is_some_and(|status| {
            let seen = status["ranks"].as_array().unwrap();
            seen.len() == ranks as usize && seen.iter().all(|rank| rank["last_step"] == 9)
        })
    })
    .await;
    tokio::time::sleep(Duration::from_millis(100)).await;
    puts
}

#[tokio::test]
async fn ranks_are_written_concurrently_so_a_slow_store_does_not_serialise_them() {
    use std::sync::atomic::Ordering;
    let store = TestStore::new();
    store.knobs.delay_ms.store(100, Ordering::SeqCst);
    // No background flusher: the timed flush is driven by hand.
    let config = IngestConfig {
        flush_interval: Duration::from_millis(50),
        ..manual()
    };
    let ingest = Ingest::new(Storage::new(store.clone(), "".into()), config.clone());
    let server = serve_ingest(ingest, None).await;
    let puts = buffered_ranks(&server, 32).await;
    let started = std::time::Instant::now();
    server.ingest.flush_due().await;
    let timed = started.elapsed();
    assert_eq!(names_in(&store).await.len(), 32);
    // 32 writes of 100 ms one after another would take 3.2 s.
    assert!(timed < Duration::from_millis(1500), "{timed:?}");
    assert!(store.knobs.max_in_flight.load(Ordering::SeqCst) >= 8);
    drop(puts);

    // The same at shutdown, and with a store that fails every write: the time is one retry
    // period for all ranks together, not one per rank, and the rows stay buffered.
    let store = TestStore::new();
    store.knobs.delay_ms.store(100, Ordering::SeqCst);
    store.knobs.fail_puts.store(10_000, Ordering::SeqCst);
    let ingest = Ingest::new(Storage::new(store.clone(), "".into()), IngestConfig { ..manual() });
    let server = serve_ingest(ingest, None).await;
    let puts = buffered_ranks(&server, 32).await;
    let started = std::time::Instant::now();
    assert!(server.ingest.shutdown().await.is_err());
    let stopped = started.elapsed();
    assert!(stopped < Duration::from_millis(1500), "{stopped:?}");
    assert!(server.ingest.buffered_bytes() > 0);
    assert!(names_in(&store).await.is_empty());
    drop(puts);
}

#[tokio::test]
async fn a_restart_costs_one_listing_and_one_footer_read_per_rank() {
    use std::sync::atomic::Ordering;
    let store = TestStore::new();
    let config = IngestConfig { ..every_50() };
    {
        let server = start_on(store.clone(), config.clone(), None).await;
        for rank in 0..64 {
            let mut put = open(&server, rank).await;
            for first in [0, 50, 100] {
                put.send(batch(rank, first..first + 50), first + 50).await;
                put.ack().await.unwrap();
            }
        }
    }
    assert_eq!(names_in(&store).await.len(), 64 * 3);
    // A new server knows nothing: each rank's first batch reads its watermark.
    let (lists, range_gets, gets) = (&store.knobs.lists, &store.knobs.range_gets, &store.knobs.gets);
    lists.store(0, Ordering::SeqCst);
    range_gets.store(0, Ordering::SeqCst);
    gets.store(0, Ordering::SeqCst);
    store.knobs.order_gets.store(0, Ordering::SeqCst);
    store.knobs.store_id_gets.store(0, Ordering::SeqCst);
    let server = start_on(store.clone(), config, None).await;
    for rank in 0..64 {
        let mut put = open(&server, rank).await;
        put.send(batch(rank, 150..200), 2000).await;
        assert_eq!(put.ack().await, Ok(2000));
    }
    // Since lane S2 (Dec 2026) a rank's first batch also opens its attempt's ledger: one listing of the ledger's
    // folder and the reads of its entries (here three: the newest delta, its checkpoint and the delta between),
    // and one listing of the attempt's objects for the ledger's orphans (`Ledger::orphans`).
    assert_eq!(
        lists.load(Ordering::SeqCst),
        3 * 64,
        "per rank one listing of the attempt, one of its ledger and one of its objects"
    );
    assert_eq!(
        range_gets.load(Ordering::SeqCst),
        64,
        "one suffix read of the newest part per rank"
    );
    assert_eq!(
        gets.load(Ordering::SeqCst),
        3 * 64,
        "the ledger's three entries per rank; no part is read whole"
    );
    // And one small read of each rank's `attempts.json`, which the first server wrote (contract 1):
    // the rank's order is known, so nothing is listed for it.
    assert_eq!(store.knobs.order_gets.load(Ordering::SeqCst), 64);
    // And one read of the store's ID, which the first server wrote and this one does not (L3).
    assert_eq!(store.knobs.store_id_gets.load(Ordering::SeqCst), 1);
    assert_eq!(store.knobs.store_id_puts.load(Ordering::SeqCst), 1);
}

// ---------------------------------------------------------------------------------------------
// The watchdog across a restart, on local disk.

/// Statuses for `runs` unfinished runs of 8 ranks each, written to `store` as a server would.
async fn write_unfinished_runs(store: &Arc<TestStore>, runs: usize) {
    use tensorquill_server::watchdog::{Watchdog, WatchdogConfig};
    let storage = Storage::new(store.clone(), "".into());
    let dog = Watchdog::new(WatchdogConfig::default());
    let t0 = std::time::Instant::now();
    for run in 0..runs {
        for rank in 0..8 {
            let key = (format!("run-{run}"), rank);
            dog.stream_opened(&key, t0);
            dog.batch(&key, 1, Some(49), Some(8), t0);
        }
    }
    for (run, status) in dog.statuses(t0, true) {
        storage.write_status(&run, &status).await.unwrap();
    }
}

#[tokio::test]
async fn restoring_many_runs_is_one_listing_and_one_a_run_and_concurrent_small_reads() {
    use std::sync::atomic::Ordering;
    let store = TestStore::new();
    write_unfinished_runs(&store, 160).await;
    store.knobs.delay_ms.store(25, Ordering::SeqCst);
    store.knobs.lists.store(0, Ordering::SeqCst);
    store.knobs.listed.lock().unwrap().clear();
    let ingest = Ingest::new(Storage::new(store.clone(), "".into()), IngestConfig::default());
    assert_eq!(ingest.restore_watchdog().await.unwrap(), 160);
    // Each listing by the folder it lists, so that one more of any kind fails under its own name.
    let mut listed: BTreeMap<String, usize> = BTreeMap::new();
    for prefix in store.knobs.listed.lock().unwrap().iter() {
        *listed.entry(prefix.clone()).or_default() += 1;
    }
    assert_eq!(
        listed.remove("runs"),
        Some(1),
        "one delimiter listing of runs/ finds every run"
    );
    // Since Dec 22, 2026 a start also asks which runs are marked to be looked at again although their status reads
    // finished or abandoned (`Storage::statuses_to_recheck`): one listing of the markers' folder however many runs
    // and markers there are, here none. The markers are in no run's folder, so the listing of runs/ cannot find them.
    assert_eq!(
        listed.remove("watchdog-recheck"),
        Some(1),
        "one listing of watchdog-recheck/, for the runs marked to be looked at again"
    );
    let folders: BTreeMap<String, usize> = (0..160).map(|run| (format!("runs/run-{run}"), 1)).collect();
    assert_eq!(
        listed, folders,
        "one listing of each unfinished run's folder, for ranks its status does not name, and no other listing"
    );
    assert_eq!(
        store.knobs.lists.load(Ordering::SeqCst),
        1 + 1 + 160,
        "every listing counted is one of those named above"
    );
    assert_eq!(
        store.knobs.gets.load(Ordering::SeqCst),
        160,
        "one read of one status per run, no part"
    );
    // And one small read per rank taken up, of its `attempts.json` (contract 1): none of these
    // ranks has one, so none is listed now; that waits for the rank's first beat or batch.
    assert_eq!(store.knobs.order_gets.load(Ordering::SeqCst), 160 * 8);
    // Each kind goes 32 at a time. That is counted and not timed: this test takes about 1.6 s, but on the slow cores
    // of a busy Mac it took 2 to 16 s, and 215 s once, with the counts right.
    for (what, most) in [
        ("status reads", &store.knobs.max_gets_in_flight),
        ("order reads", &store.knobs.max_order_gets_in_flight),
        ("listings", &store.knobs.max_lists_in_flight),
    ] {
        let most = most.load(Ordering::SeqCst);
        assert!(most >= 16, "at most {most} {what} at once");
    }
    assert_eq!(ingest.watchdog_statuses().len(), 160);
}

/// Prints what a remote store's latency costs (simulated with sleeps, not measured against S3).
/// `cargo test --release --test ingest simulated_latency -- --ignored --nocapture`
#[tokio::test]
#[ignore = "a measurement, not a check"]
async fn simulated_latency_report() {
    use std::sync::atomic::Ordering;
    for latency in [20u64, 50, 100] {
        // Restore of 1,000 runs.
        let store = TestStore::new();
        write_unfinished_runs(&store, 1000).await;
        store.knobs.delay_ms.store(latency, Ordering::SeqCst);
        let ingest = Ingest::new(Storage::new(store.clone(), "".into()), IngestConfig::default());
        let started = std::time::Instant::now();
        let restored = ingest.restore_watchdog().await.unwrap();
        println!(
            "{latency} ms per request: restore of {restored} runs {:?}",
            started.elapsed()
        );

        // 64 ranks, 20 parts of 500 steps each (10,000 steps), a restart: the first batch of each rank
        // reads its watermark (1 listing + 1 suffix read). (Until Nov 30, 2026 a second pass with the server's
        // detectors on also replayed each rank: 1 listing + 20 whole-part reads, one after another per rank.)
        let config = IngestConfig {
            flush_steps: 500,
            ..manual()
        };
        {
            let label = "watermark only";
            let store = TestStore::new();
            {
                let server = start_on(store.clone(), config.clone(), None).await;
                for rank in 0..64 {
                    let mut put = open(&server, rank).await;
                    for first in (0..10_000).step_by(500) {
                        put.send(batch(rank, first..first + 500), 1).await;
                        put.ack().await.unwrap();
                    }
                }
            }
            store.knobs.delay_ms.store(latency, Ordering::SeqCst);
            let server = start_on(store.clone(), config.clone(), None).await;
            let started = std::time::Instant::now();
            let mut puts = Vec::new();
            for rank in 0..64 {
                let mut put = open(&server, rank).await;
                put.send(batch(rank, 10_000..10_500), 2).await;
                puts.push(put);
            }
            for put in &mut puts {
                put.ack().await.unwrap();
            }
            let first = started.elapsed();
            for (rank, put) in puts.iter_mut().enumerate() {
                put.send(batch(rank as i32, 10_500..11_000), 3).await;
            }
            for put in &mut puts {
                put.ack().await.unwrap();
            }
            let second = started.elapsed() - first;
            println!(
                "{latency} ms per request: 64 ranks after a restart ({label}): first part acknowledged after {first:?}, the next one {second:?} later"
            );
        }
    }
}

// --- The run manifest -------------------------------------------------------------------

fn manifest_metadata(end: i64, manifest: &serde_json::Value) -> String {
    serde_json::json!({
        "run_id": RUN, "rank": 0, "min_step": null, "max_step": null,
        "end_byte_offset": end, "run_manifest": manifest,
    })
    .to_string()
}

fn stored_manifest(root: &Path) -> Option<serde_json::Value> {
    let bytes = std::fs::read(root.join("runs").join(RUN).join("run.json")).ok()?;
    Some(serde_json::from_slice(&bytes).unwrap())
}

#[tokio::test]
async fn a_manifest_on_a_batch_is_written_as_run_json_and_replaced_when_it_changes() {
    let dir = tempfile::tempdir().unwrap();
    let server = start(dir.path(), manual(), None).await;
    let first = serde_json::json!({
        "schema_version": 1, "project": "granite", "name": "baseline", "run_id": RUN,
        "config": {"lr": 0.001}, "a_field_this_server_does_not_know": [1, 2],
    });

    let mut put = open(&server, 0).await;
    put.send_with_metadata(batch(0, 0..5), manifest_metadata(5, &first))
        .await;
    // Written while the stream is still open, before any part is: a listing can name a run
    // from its first batch.
    until("run.json", || stored_manifest(dir.path()).is_some()).await;
    assert_eq!(
        stored_manifest(dir.path()).unwrap(),
        first,
        "stored as the sender gave it"
    );
    assert_eq!(put.finish().await, vec![5]);
    let path = dir.path().join("runs").join(RUN).join("run.json");
    let written = std::fs::metadata(&path).unwrap().modified().unwrap();

    // The same manifest on a later stream is not written again.
    tokio::time::sleep(Duration::from_millis(20)).await;
    let mut put = open(&server, 0).await;
    put.send_with_metadata(batch(0, 5..10), manifest_metadata(10, &first))
        .await;
    assert_eq!(put.finish().await, vec![10]);
    assert_eq!(std::fs::metadata(&path).unwrap().modified().unwrap(), written);

    // The run starts again under its run ID with another name: the file follows.
    let mut second = first.clone();
    second["name"] = "after-the-fix".into();
    let mut put = open(&server, 0).await;
    put.send_with_metadata(batch(0, 10..15), manifest_metadata(15, &second))
        .await;
    assert_eq!(put.finish().await, vec![15]);
    assert_eq!(stored_manifest(dir.path()).unwrap()["name"], "after-the-fix");
    assert_eq!(stored_steps(dir.path())[&0], (0..15).collect::<Vec<_>>());
}

#[tokio::test]
async fn a_sender_older_than_the_manifest_and_one_newer_than_this_server_both_store_their_rows() {
    let dir = tempfile::tempdir().unwrap();
    let server = start(dir.path(), manual(), None).await;

    // Older: the five keys and no manifest.
    let mut put = open(&server, 0).await;
    put.send(batch(0, 0..5), 5).await;
    assert_eq!(put.finish().await, vec![5]);
    assert_eq!(
        stored_manifest(dir.path()),
        None,
        "no manifest was sent, so none is written"
    );

    // Newer: a key this server has never heard of. An older server meets `run_manifest` this way.
    let mut put = open(&server, 0).await;
    let newer =
        format!("{{\"run_id\":\"{RUN}\",\"rank\":0,\"end_byte_offset\":10,\"a_key_from_a_later_sender\":{{\"x\":1}}}}");
    put.send_with_metadata(batch(0, 5..10), newer).await;
    assert_eq!(put.finish().await, vec![10]);
    assert_eq!(stored_steps(dir.path())[&0], (0..10).collect::<Vec<_>>());
}

#[tokio::test]
async fn a_manifest_that_cannot_be_stored_never_refuses_the_batch() {
    use std::sync::atomic::Ordering;
    let dir = tempfile::tempdir().unwrap();
    let server = start(dir.path(), manual(), None).await;
    let mut end = 0;
    let too_large = serde_json::json!({"run_id": RUN, "config": {"blob": "x".repeat(70_000)}});
    for bad in [
        serde_json::json!("not an object"),
        serde_json::json!({"run_id": "another-run", "project": "p"}),
        serde_json::json!({"run_id": "../../escape", "project": "p"}),
        too_large,
        // Small on the wire but over the store's limit after replacing the paths.
        serde_json::json!({"run_id": RUN, "config": {"paths": vec!["/tmp/a"; 2_000]}}),
    ] {
        let mut put = open(&server, 0).await;
        put.send_with_metadata(batch(0, end..end + 5), manifest_metadata(end + 5, &bad))
            .await;
        end += 5;
        assert_eq!(put.finish().await, vec![end], "{bad:.80}");
    }
    assert_eq!(stored_manifest(dir.path()), None);
    assert_eq!(stored_steps(dir.path())[&0], (0..end).collect::<Vec<_>>());
    let mut listed: Vec<_> = std::fs::read_dir(dir.path())
        .unwrap()
        .map(|e| e.unwrap().file_name())
        .collect();
    listed.sort();
    // `store.json` names the store (L3), written once at its root before the first batch is taken.
    assert_eq!(
        listed,
        ["runs", "store.json"],
        "nothing is written outside the run's folder"
    );

    // The store refuses the manifest's write: the rows are stored and acknowledged all the same,
    // and the next stream's manifest is written.
    let store = TestStore::new();
    let server = start_on(store.clone(), manual(), None).await;
    let good = serde_json::json!({"run_id": RUN, "project": "p", "name": "n"});
    let manifest_path = object_store::path::Path::from(format!("runs/{RUN}/run.json"));
    let mut put = open(&server, 0).await;
    put.send(batch(0, 0..5), 5).await;
    assert_eq!(put.finish().await, vec![5]);
    store.knobs.fail_puts.store(1, Ordering::SeqCst);
    // Steps already stored: nothing to write but the manifest, whose write fails.
    let mut put = open(&server, 0).await;
    put.send_with_metadata(batch(0, 0..5), manifest_metadata(5, &good))
        .await;
    assert_eq!(put.finish().await.last(), Some(&5));
    assert_eq!(
        store.knobs.fail_puts.load(Ordering::SeqCst),
        0,
        "the manifest's write was tried and failed"
    );
    assert!(store.inner.get(&manifest_path).await.is_err());
    let mut put = open(&server, 0).await;
    put.send_with_metadata(batch(0, 5..10), manifest_metadata(10, &good))
        .await;
    assert_eq!(put.finish().await, vec![10]);
    let stored = store.inner.get(&manifest_path).await.unwrap().bytes().await.unwrap();
    assert_eq!(serde_json::from_slice::<serde_json::Value>(&stored).unwrap(), good);
    assert_eq!(steps_in(&store).await, (0..10).collect::<Vec<_>>());
}

/// Rows not newer are counted once until they are acknowledged: a batch whose flush failed is sent again, and its rows,
/// kept the first time and not newer now, are not counted again, while rows received before and acknowledged are; a
/// replay of a batch that was acknowledged (an acknowledgement lost on the way) still is. Until Dec 2, 2026 the batch
/// sent again after the failed flush counted its 50 rows as not newer.
#[tokio::test]
async fn rows_not_newer_are_counted_once_per_end_offset() {
    use std::sync::atomic::Ordering;
    let store = TestStore::new();
    let server = start_on(store.clone(), every_50(), None).await;
    let not_newer = || server.ingest.watchdog_statuses()[RUN]["ranks"][0]["rows_not_newer"].clone();
    store.knobs.fail_puts.store(1, Ordering::SeqCst);
    let mut put = open(&server, 0).await;
    put.send(batch(0, 0..50), 500).await;
    assert_eq!(put.ack().await, Err(Code::Unavailable));
    let mut put = open(&server, 0).await;
    put.send(batch(0, 0..50), 500).await;
    assert_eq!(put.ack().await, Ok(500));
    assert_eq!(not_newer(), serde_json::Value::Null);
    let mut put = open(&server, 0).await;
    put.send(batch(0, 0..50), 500).await;
    assert_eq!(put.ack().await, Ok(500));
    assert_eq!(not_newer(), 50);
    // Sent again wider, from further back and to the same end, after another failed flush: only the rows the
    // first sending did not keep count.
    store.knobs.fail_puts.store(1, Ordering::SeqCst);
    let mut put = open(&server, 0).await;
    put.at = 500;
    put.send(batch(0, 50..100), 1000).await;
    assert_eq!(put.ack().await, Err(Code::Unavailable));
    let mut put = open(&server, 0).await;
    put.at = 400;
    put.send(batch(0, 40..100), 1000).await;
    assert_eq!(put.ack().await, Ok(1000));
    assert_eq!(not_newer(), 60);
}

/// At the default of 500 steps a part, ten batches of 50 rows are acknowledged together, and when the flush of the
/// tenth fails all ten are sent again: none of their 500 rows counts as not newer, as each was received and not
/// acknowledged (the first batch sent again stores all 500, and is acknowledged only its own offset). When only the last
/// batch's end offset was remembered, this read 500.
#[tokio::test]
async fn ten_batches_sent_again_after_a_failed_flush_are_not_counted_as_not_newer() {
    use std::sync::atomic::Ordering;
    let store = TestStore::new();
    let server = start_on(
        store.clone(),
        IngestConfig {
            flush_steps: 500,
            ..manual()
        },
        None,
    )
    .await;
    let not_newer = || server.ingest.watchdog_statuses()[RUN]["ranks"][0]["rows_not_newer"].clone();
    store.knobs.fail_puts.store(1, Ordering::SeqCst);
    let mut put = open(&server, 0).await;
    for n in 0..10 {
        put.send(batch(0, 50 * n..50 * (n + 1)), 100 * (n + 1)).await;
    }
    assert_eq!(put.ack().await, Err(Code::Unavailable));
    let mut put = open(&server, 0).await;
    for n in 0..10 {
        put.send(batch(0, 50 * n..50 * (n + 1)), 100 * (n + 1)).await;
    }
    // The rows held since the failure are stored at the first batch, and each batch after is its own part.
    while put.ack().await.unwrap() < 1000 {}
    assert_eq!(not_newer(), serde_json::Value::Null);
}

/// Older senders can put unfiltered labels and config next to a seed that no u64 holds.
#[tokio::test]
async fn a_legacy_manifest_is_scrubbed_without_rounding_seeds_or_changing_identity() {
    use serde_json::json;

    let dir = tempfile::tempdir().unwrap();
    let server = start(dir.path(), manual(), None).await;
    let manifest = r#"{"run_id":"run-a","name":"/Users/hidden","name":"safe","role":"Basic hidden",
        "omissions_and_redactions":{"counts":{"redacted_signed_url":1,"redacted_private_path":-1,
            "redacted_unparseable_uri":1.5,"redacted_credential":true,"hidden":1,"keys_omitted":15},
            "examples":["/home/hidden"],"sample_paths":["config.3","config.hidden","/home/hidden","config.12"],
            "additional_paths_omitted":13},
        "config":{"seed":22063635845461458547828473732655931990,"next":22063635845461458547828473732655931991,
        "password":"hidden","auth":{ "_tq_redacted" : "redacted_credential" },
        "deep":DEEP,
        "sources":{"https://b/x?sig=a":"hidden","middle":42,"https://b/x?sig=b":"second","https://b/x?sig=a":"last"},
        "/mnt/hidden": "hidden","<redacted:private_path>": 17,"nested": [{"awsSessionToken":"hidden"}],
        "remote":"https://hidden@Abc:443/A%20B?sig=hidden","bad":"https://host:99999/hidden",
        "unc":"\\\\server\\hidden","token_ids":[1,2],"tag":"https://user@host/a@hidden"},
        "future":{"zeta":1,"alpha":2},"padding":[SPACE22063635845461458547828473732655931989]}"#;
    // The compact limit excludes whitespace, including in an unknown field whose bytes are kept.
    let pad = " ".repeat(66_000);
    // Root, config, 96 arrays and two objects leave no room for a marker object inside the last one.
    let leaf = r#"{"outer":"/mnt/hidden","last":{"seed":42,"password":"hidden","path":"/mnt/hidden",
        "/home/hidden":1,"auth":"<redacted:credential>","url":"https://[hidden"}}"#;
    let deep = format!("{}{leaf}{}", "[".repeat(96), "]".repeat(96));
    let manifest = manifest.replace("SPACE", &pad).replace("DEEP", &deep);
    let rows = proved(&batch(0, 0..5), 0, 5);
    let metadata = v3_metadata(RUN, 0, 0, 5, 5).to_string();
    let metadata = format!("{},\"run_manifest\":{manifest}}}", metadata.strip_suffix('}').unwrap());
    let mut put = crate::lane_aa3_support::open(&server.address, RUN, 0, rows.schema()).await;
    put.send_meta(rows, &metadata).await;
    put.finish().await;

    let stored = std::fs::read_to_string(dir.path().join("runs").join(RUN).join("run.json")).unwrap();
    // A repeated key keeps the last value in the first slot. Distinct signed keys still need distinct slots.
    assert!(stored.contains(r#""sources":{"https://b/x":"last","middle":42,"<redacted:key>#2":"second"}"#));
    assert!(!stored.contains("hidden"));
    assert!(stored
        .contains(r#""seed":22063635845461458547828473732655931990,"next":22063635845461458547828473732655931991"#));
    assert!(stored.contains(r#""future":{"zeta":1,"alpha":2}"#));
    assert!(stored.contains(&format!(r#""padding":[{pad}22063635845461458547828473732655931989]"#)));
    let saved: serde_json::Value = serde_json::from_str(&stored).unwrap();
    assert_eq!(saved["run_id"], RUN);
    assert_eq!(saved["name"], "safe");
    assert_eq!(saved["role"], "<redacted:credential>");
    let config = &saved["config"];
    let mut deep = &config["deep"];
    for _ in 0..96 {
        deep = &deep[0];
    }
    assert_eq!(
        deep,
        &json!({
            "outer": {"_tq_redacted": "redacted_private_path"},
            "last": {"seed":42, "password":"<redacted:credential>", "path":"<redacted:private_path>",
                "<redacted:private_path>":"<redacted:private_path>", "auth":"<redacted:credential>",
                "url":"<redacted:unparseable_uri>"}
        })
    );
    assert_eq!(config["<redacted:private_path>"], 17);
    assert_eq!(
        config["<redacted:private_path>#2"],
        json!({"_tq_redacted": "redacted_private_path"})
    );
    assert_eq!(
        config["nested"][0]["awsSessionToken"],
        json!({"_tq_redacted": "redacted_credential"})
    );
    assert_eq!(config["remote"], "https://Abc:443/A%20B");
    assert_eq!(config["bad"], json!({"_tq_redacted": "redacted_unparseable_uri"}));
    assert_eq!(config["unc"], json!({"_tq_redacted": "redacted_private_path"}));
    assert_eq!(config["token_ids"], json!([1, 2]));
    assert_eq!(config["tag"], json!({"_tq_redacted": "redacted_credential"}));
    assert_eq!(
        saved["omissions_and_redactions"],
        json!({"counts":{
            "redacted_credential": 5, "redacted_signed_url": 4, "redacted_private_path": 6, "redacted_unparseable_uri": 2,
            "keys_omitted": 15
        }, "sample_paths":["config.3","config.12"], "additional_paths_omitted":30})
    );

    // A second sender can use different whitespace around a marker. Keep its bytes, with no extra counts.
    let spaced = stored.replace(r#""_tq_redacted":"#, r#""_tq_redacted" : "#);
    let rows = proved(&batch(0, 5..10), 5, 10);
    let metadata = v3_metadata(RUN, 0, 5, 10, 5).to_string();
    let metadata = format!("{},\"run_manifest\":{spaced}}}", metadata.strip_suffix('}').unwrap());
    let mut put = crate::lane_aa3_support::open(&server.address, RUN, 0, rows.schema()).await;
    put.send_meta(rows, &metadata).await;
    put.finish().await;
    assert_eq!(
        std::fs::read_to_string(dir.path().join("runs").join(RUN).join("run.json")).unwrap(),
        spaced
    );

    // Send the same unfiltered metadata that older stores can contain.
    let mut fixture: serde_json::Value =
        serde_json::from_str(include_str!("../../../../sdk/tests/fixtures/manifest_privacy.json")).unwrap();
    fixture["input"]["run_id"] = json!(RUN);
    fixture["expected"]["run_id"] = json!(RUN);
    let rows = proved(&batch(0, 10..15), 10, 15);
    let mut metadata = v3_metadata(RUN, 0, 10, 15, 5);
    metadata["run_manifest"] = fixture["input"].take();
    let mut put = crate::lane_aa3_support::open(&server.address, RUN, 0, rows.schema()).await;
    put.send_meta(rows, &metadata.to_string()).await;
    put.finish().await;
    assert_eq!(stored_manifest(dir.path()).unwrap(), fixture["expected"]);

    // Setup labels stay strings, including in earlier settings and hardware snapshots.
    let setup = r#"{"run_id":"run-a","created_at":"2026-12-01T00:00:00Z","run_id_source":"Bearer hidden",
        "readers":{"dataset":["/home/hidden/model","org/model"]},
        "numerical_settings":{"settings":{"CUBLAS_WORKSPACE_CONFIG":{"cut_from_length":200,"value":"Bearer hidden"}},
            "earlier_starts":[{"settings":{"CUBLAS_WORKSPACE_CONFIG":{"value":":4096:8"},"mode":{"not_read":"Basic hidden"}}}]},
        "hardware":{"accelerator":{"value":"https://unit.test/device?sig=hidden","cut_from_length":201},
            "model":{"value":"safe","cut_from_length":202},"memory_per_device_bytes":{"value":[22063635845461458547828473732655931992]}},
        "earlier_attempts":[{"hardware":{"accelerator":"/mnt/hidden"},"sdk_version":"https://[hidden"}],
        "capture":{"every":7,"token":false,"mode":"Bearer hidden"},
        "sdk_version":"/tmp/hidden","torch_version":"https://[hidden","python_version":"Bearer hidden",
        "versions":{"package":"https://unit.test/pkg?sig=hidden"},"git":{"remote":"https://unit.test/repo?sig=hidden"},
        "distributed":{"backend":"/home/hidden","enabled":true},
        "omissions_and_redactions":{"counts":{"keys_omitted":1},"sample_paths":["config.1"]}}"#;
    let rows = proved(&batch(0, 15..20), 15, 20);
    let metadata = v3_metadata(RUN, 0, 15, 20, 5).to_string();
    let metadata = format!("{},\"run_manifest\":{setup}}}", metadata.strip_suffix('}').unwrap());
    let mut put = crate::lane_aa3_support::open(&server.address, RUN, 0, rows.schema()).await;
    put.send_meta(rows, &metadata).await;
    put.finish().await;
    let stored = std::fs::read_to_string(dir.path().join("runs").join(RUN).join("run.json")).unwrap();
    assert!(!stored.contains("hidden"));
    assert!(stored.contains(r#""memory_per_device_bytes":{"value":[22063635845461458547828473732655931992]}"#));
    let saved: serde_json::Value = serde_json::from_str(&stored).unwrap();
    assert_eq!(saved["run_id"], RUN);
    assert_eq!(saved["created_at"], "2026-12-01T00:00:00Z");
    assert_eq!(saved["run_id_source"], "<redacted:credential>");
    assert_eq!(
        saved["readers"]["dataset"],
        json!(["<redacted:private_path>", "org/model"])
    );
    assert_eq!(
        saved["numerical_settings"],
        json!({"settings":{"CUBLAS_WORKSPACE_CONFIG":{"value":"<redacted:credential>"}},
            "earlier_starts":[{"settings":{"CUBLAS_WORKSPACE_CONFIG":{"value":":4096:8"},
                "mode":{"not_read":"<redacted:credential>"}}}]})
    );
    assert_eq!(
        saved["hardware"]["accelerator"],
        json!({"value":"https://unit.test/device"})
    );
    assert_eq!(
        saved["hardware"]["model"],
        json!({"value":"safe","cut_from_length":202})
    );
    assert_eq!(
        saved["earlier_attempts"],
        json!([{"hardware":{"accelerator":"<redacted:private_path>"},
        "sdk_version":"<redacted:unparseable_uri>"}])
    );
    assert_eq!(
        saved["capture"],
        json!({"every":7,"token":false,"mode":"<redacted:credential>"})
    );
    assert_eq!(saved["sdk_version"], "<redacted:private_path>");
    assert_eq!(saved["torch_version"], "<redacted:unparseable_uri>");
    assert_eq!(saved["python_version"], "<redacted:credential>");
    assert_eq!(saved["versions"]["package"], "https://unit.test/pkg");
    assert_eq!(saved["git"]["remote"], "https://unit.test/repo");
    assert_eq!(
        saved["distributed"],
        json!({"backend":"<redacted:private_path>","enabled":true})
    );
    assert_eq!(
        saved["omissions_and_redactions"],
        json!({"counts":{"keys_omitted":1,
        "redacted_credential":5,"redacted_private_path":4,"redacted_unparseable_uri":2,"redacted_signed_url":3},
        "sample_paths":["config.1"],"additional_paths_omitted":14})
    );

    // Correct a stale total even when no other field changes. Keep an accurate ledger byte-exact.
    let stale = concat!(
        r#"{"run_id":"run-a","omissions_and_redactions":{"counts":{"redacted_credential":1,"setup_fields_omitted":1},"#,
        r#""sample_paths":["config.0"],"additional_paths_omitted":0}}"#
    );
    let corrected = stale.replace(r#""additional_paths_omitted":0"#, r#""additional_paths_omitted":1"#);
    let exact = r#"{"run_id":"run-a", "omissions_and_redactions":{
        "counts":{"redacted_credential":18446744073709551615,"setup_fields_omitted":1},
        "sample_paths":["config.0"],"additional_paths_omitted":18446744073709551615}}"#;
    for (start, manifest, expected) in [(20, stale, corrected.as_str()), (25, exact, exact)] {
        let end = start + 5;
        let rows = proved(&batch(0, start..end), start, end);
        let metadata = v3_metadata(RUN, 0, start, end, 5).to_string();
        let metadata = format!("{},\"run_manifest\":{manifest}}}", metadata.strip_suffix('}').unwrap());
        let mut put = crate::lane_aa3_support::open(&server.address, RUN, 0, rows.schema()).await;
        put.send_meta(rows, &metadata).await;
        put.finish().await;
        assert_eq!(
            std::fs::read_to_string(dir.path().join("runs").join(RUN).join("run.json")).unwrap(),
            expected
        );
    }
}

/// A config's integer past 64 bits (a 128-bit seed, as numpy's `SeedSequence().entropy` gives) is in `run.json` digit for
/// digit, so two runs whose seeds differ by one read as different. Until Dec 22, 2026 the server wrote the manifest
/// again from its parsed form, where such an integer is a float, and both files held the same one.
#[tokio::test]
async fn a_manifests_integers_past_64_bits_are_stored_digit_for_digit() {
    let dir = tempfile::tempdir().unwrap();
    let server = start(dir.path(), manual(), None).await;
    let path = dir.path().join("runs").join(RUN).join("run.json");
    for (n, seed) in [
        "22063635845461458547828473732655931990",
        "22063635845461458547828473732655931991",
        "-9223372036854775809",
    ]
    .into_iter()
    .enumerate()
    {
        let manifest =
            format!("{{\"schema_version\":1,\"run_id\":\"{RUN}\",\"config\":{{\"seed\":{seed},\"lr\":0.001}}}}");
        let (first, end) = (5 * n as i64, 5 * n as i64 + 5);
        let rows = proved(&batch(0, first..end), first, end);
        // As text: a test that built it from parsed JSON would round the seed itself.
        let metadata = v3_metadata(RUN, 0, first, end, 5).to_string();
        let metadata = format!("{},\"run_manifest\":{manifest}}}", metadata.strip_suffix('}').unwrap());
        let mut put = crate::lane_aa3_support::open(&server.address, RUN, 0, rows.schema()).await;
        put.send_meta(rows, &metadata).await;
        put.finish().await;
        assert_eq!(std::fs::read_to_string(&path).unwrap(), manifest);
    }
}

#[tokio::test]
async fn a_restart_keeps_the_first_setup_and_exact_numbers() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("runs/run-a/run.json");
    let first = r#"{"run_id":"run-a","created_at":"2026-01-01T10:00:00+04:00","world_size":2,
        "hardware":{"accelerator":"first"},"python_version":"3.11","torch_version":"2.6","sdk_version":"0.1",
        "pinned_flush":true,"numerical_settings":{"starts":1,"settings":{"precision":{"value":"high"}}}}"#;
    let second = r#"{"run_id":"run-a","created_at":"2026-01-01T07:00:00Z","world_size":4,
        "hardware":{"accelerator":"second"},"numerical_settings":{"starts":1,"settings":{"precision":{"value":"medium"}}},
        "config":{"seed":22063635845461458547828473732655931990},"future":{"seed":22063635845461458547828473732655931991}}"#;
    let mut written = None;
    for (i, manifest) in [first, second, second].into_iter().enumerate() {
        let server = start(dir.path(), manual(), None).await;
        let start = i as i64 * 5;
        let rows = proved(&batch(0, start..start + 5), start, start + 5);
        let metadata = v3_metadata(RUN, 0, start, start + 5, 5).to_string();
        let metadata = format!("{},\"run_manifest\":{manifest}}}", metadata.strip_suffix('}').unwrap());
        let mut put = crate::lane_aa3_support::open(&server.address, RUN, 0, rows.schema()).await;
        put.send_meta(rows, &metadata).await;
        put.finish().await;
        if i == 0 {
            continue;
        }
        let stored = std::fs::read_to_string(&path).unwrap();
        let doc: serde_json::Value = serde_json::from_str(&stored).unwrap();
        assert_eq!(doc["created_at"], "2026-01-01T10:00:00+04:00");
        assert_eq!(doc["hardware"]["accelerator"], "second");
        assert_eq!(
            doc["earlier_attempts"],
            serde_json::json!([{
                "hardware":{"accelerator":"first"}, "python_version":"3.11", "torch_version":"2.6",
                "sdk_version":"0.1", "world_size":2, "pinned_flush":true
            }])
        );
        assert_eq!(
            doc["numerical_settings"]["earlier_starts"],
            serde_json::json!([{"starts":1,"settings":{"precision":{"value":"high"}}}])
        );
        assert!(stored.contains(r#""config":{"seed":22063635845461458547828473732655931990}"#));
        assert!(stored.contains(r#""future":{"seed":22063635845461458547828473732655931991}"#));
        let modified = std::fs::metadata(&path).unwrap().modified().unwrap();
        assert_eq!(*written.get_or_insert(modified), modified);
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

#[tokio::test]
async fn overlapping_starts_preserve_each_change_once() {
    use serde_json::json;
    use std::sync::atomic::Ordering::SeqCst;
    for third_queued in [false, true] {
        let store = TestStore::new();
        let config = IngestConfig {
            flush_steps: 1,
            ..manual()
        };
        let server = start_on(store.clone(), config.clone(), None).await;
        let setup = |id, value, day| {
            json!({
                "run_id":RUN, "name":id, "hardware":{"device_count":id},
                "created_at":format!("2026-01-{day:02}T00:00:00Z"),
                "numerical_settings":{"starts":1, "read_at_utc":format!("2026-01-{day:02}T00:00:00Z"),
                    "settings":{"mode":{"value":value,"warning":id}}}
            })
        };
        let message = |attempt, setup| {
            json!({"run_id":RUN, "rank":0, "end_byte_offset":1,
        "sender_attempt":attempt, "run_manifest":setup})
            .to_string()
        };
        // An earlier attempt that sent no manifest is not a missing start to count on replay.
        let mut missing = open_attempts(&server).await;
        missing
            .send_with_metadata(attempt_batch(&[(51, 0)]), message(51, &serde_json::Value::Null))
            .await;
        missing.finish().await;
        let a = setup(1, 1, 3);
        let b = setup(2, 2, 2);
        let mut c = setup(3, 3, 4);
        c["earlier_attempts"] = json!([{"hardware":{"device_count":1}}]);
        c["numerical_settings"]["earlier_starts"] = json!([a["numerical_settings"]]);
        store.knobs.hold_manifests.store(true, SeqCst);
        let mut first = open_attempts(&server).await;
        first
            .send_with_metadata(attempt_batch(&[(40, 0)]), message(40, &a))
            .await;
        until("first manifest pending", || {
            store
                .knobs
                .writes
                .lock()
                .unwrap()
                .iter()
                .any(|s| s == "begin runs/run-a/run.json")
        })
        .await;
        let mut second = open_attempts(&server).await;
        second
            .send_with_metadata(attempt_batch(&[(10, 0)]), message(10, &b))
            .await;
        assert_eq!(second.ack().await, Ok(1));
        let third = async || {
            let mut put = open_attempts(&server).await;
            put.send_with_metadata(attempt_batch(&[(12, 0)]), message(12, &c)).await;
            assert_eq!(put.ack().await, Ok(1));
            put
        };
        let pending = if third_queued { Some(third().await) } else { None };
        store.knobs.hold_manifests.store(false, SeqCst);
        first.finish().await;
        second.finish().await;
        let path = "runs/run-a/run.json";
        if let Some(put) = pending {
            put.finish().await;
        } else {
            let read = json_in(&store, path).await;
            assert_eq!(read["earlier_attempts"], json!([{"hardware":{"device_count":1}}]));
            assert_eq!(read["name"], 2);
            third().await.finish().await;
        }
        let expected = json_in(&store, path).await;
        assert_eq!(
            expected["earlier_attempts"],
            json!([{"hardware":{"device_count":1}}, {"hardware":{"device_count":2}}])
        );
        assert_eq!(
            expected["numerical_settings"]["earlier_starts"],
            json!([a["numerical_settings"], b["numerical_settings"]])
        );
        assert_eq!(expected["name"], 3);
        assert_eq!(expected["created_at"], "2026-01-02T00:00:00Z");
        drop(server);
        let server = start_on(store.clone(), config, None).await;
        for (id, setup) in [(12, &c), (40, &a), (10, &b)] {
            let mut put = open_attempts(&server).await;
            put.send_with_metadata(attempt_batch(&[(id, 0)]), message(id, setup))
                .await;
            put.finish().await;
            assert_eq!(json_in(&store, path).await, expected);
        }
        let d = setup(4, 3, 5);
        let mut put = open_attempts(&server).await;
        put.send_with_metadata(attempt_batch(&[(7, 0)]), message(7, &d)).await;
        put.finish().await;
        let latest = json_in(&store, path).await;
        assert_eq!(latest["numerical_settings"]["starts"], 2);
        assert_eq!(latest["numerical_settings"]["read_at_utc"], "2026-01-04T00:00:00Z");
        assert_eq!(
            latest["numerical_settings"]["earlier_starts"],
            expected["numerical_settings"]["earlier_starts"]
        );
        // A third equal start from another directory still counts, exactly once across a cold retry.
        let e = setup(4, 3, 6);
        let again = async |server: &TestServer| {
            let mut put = open_attempts(server).await;
            put.send_with_metadata(attempt_batch(&[(3, 0)]), message(3, &e)).await;
            put.finish().await;
            assert_eq!(json_in(&store, path).await["numerical_settings"]["starts"], 3);
        };
        again(&server).await;
        drop(server);
        let restarted = start_on(store.clone(), manual(), None).await;
        again(&restarted).await;
        drop(restarted);
        let server = start_on(store.clone(), manual(), None).await;
        // A later attempt may be sent by an older SDK. Its missing settings are not the previous ones.
        let legacy = json!({"name":"legacy"});
        let mut put = open_attempts(&server).await;
        put.send_with_metadata(attempt_batch(&[(5, 0)]), message(5, &legacy))
            .await;
        put.finish().await;
        let old_client = json_in(&store, path).await;
        assert_eq!(old_client["name"], "legacy");
        assert_eq!(old_client["created_at"], expected["created_at"]);
        assert_eq!(old_client["earlier_attempts"][3]["hardware"]["device_count"], 4);
        assert_eq!(old_client["numerical_settings"]["earlier_starts"][2]["starts"], 3);
        assert!(old_client["numerical_settings"].get("settings").is_none());
    }
}

#[tokio::test]
async fn an_uncertain_manifest_write_counts_each_live_sender_once() {
    use serde_json::json;
    use std::sync::atomic::Ordering::SeqCst;

    // All three attempts have the same settings and clock. Only the sender identifies a new start.
    let setup = json!({"run_id":RUN, "numerical_settings":{"starts":1, "read_at_utc":"2026-01-01T00:00:00Z",
        "settings":{"mode":{"value":1}}}});
    for (landed, next, starts, writes) in [(true, 43, 3, 3), (true, 17, 2, 2), (false, 17, 2, 3)] {
        let store = TestStore::new();
        let config = IngestConfig {
            flush_steps: 1,
            ..manual()
        };
        let server = start_on(store.clone(), config, None).await;
        let send = async |sender| {
            let mut put = open_attempts(&server).await;
            let meta =
                json!({"run_id":RUN, "rank":0, "end_byte_offset":1, "sender_attempt":sender, "run_manifest":setup});
            put.send_with_metadata(attempt_batch(&[(sender, 0)]), meta.to_string())
                .await;
            assert_eq!(put.ack().await, Ok(1));
            put
        };
        send(91).await.finish().await;
        // Arm the failure only after the second attempt's row has been acknowledged.
        store.knobs.hold_manifests.store(true, SeqCst);
        let second = send(17).await;
        store.knobs.commit_failed_puts.store(landed, SeqCst);
        store.knobs.fail_puts.store(1, SeqCst);
        store.knobs.hold_manifests.store(false, SeqCst);
        second.finish().await;
        assert_eq!(store.knobs.fail_puts.load(SeqCst), 0);
        let mut expected = setup.clone();
        expected["numerical_settings"]["starts"] = json!(if landed { 2 } else { 1 });
        assert_eq!(json_in(&store, "runs/run-a/run.json").await, expected);

        expected["numerical_settings"]["starts"] = json!(starts);
        for _ in 0..2 {
            send(next).await.finish().await;
            assert_eq!(json_in(&store, "runs/run-a/run.json").await, expected);
            let log = store.knobs.writes.lock().unwrap();
            assert_eq!(log.iter().filter(|e| *e == "begin runs/run-a/run.json").count(), writes);
            assert_eq!(server.ingest.buffered_bytes(), 0);
        }
        assert_eq!(steps_in(&store).await, vec![0; starts]);
    }
}

#[tokio::test]
async fn file_replay_and_live_confirmation_preserve_the_last_live_manifest_sender() {
    use serde_json::json;
    use std::sync::atomic::Ordering::SeqCst;

    // Each file is replayed without a sender claim. It cannot erase an earlier live
    // publisher or count as one. An explicit confirmation identifies the next restart.
    let file_first = &[(17, true, 1), (17, false, 1), (43, false, 2), (43, false, 2)][..];
    let live_first = &[
        (91, false, 1),
        (17, false, 2),
        (17, true, 2),
        (43, false, 3),
        (43, false, 3),
    ][..];
    let setup = json!({"run_id":RUN,"numerical_settings":{
        "starts":1,"read_at_utc":"2026-01-01T00:00:00Z","settings":{"mode":{"value":1}}}});
    for (sends, lost_reply) in [(file_first, false), (live_first, false), (live_first, true)] {
        let store = TestStore::new();
        let config = IngestConfig {
            flush_steps: 1,
            ..manual()
        };
        let server = start_on(store.clone(), config, None).await;
        for &(attempt, file, count) in sends {
            let mut meta = json!({"run_id":RUN, "rank":0, "end_byte_offset":1, "run_manifest":setup});
            if file {
                meta["file_replay"] = json!(true);
            } else {
                meta["sender_attempt"] = json!(attempt);
            }
            let mut put = open_attempts(&server).await;
            let lose = lost_reply && attempt == 17 && !file;
            store.knobs.hold_manifests.store(lose, SeqCst);
            put.send_with_metadata(attempt_batch(&[(attempt, 0)]), meta.to_string())
                .await;
            assert_eq!(put.ack().await, Ok(1));
            if lose {
                store.knobs.commit_failed_puts.store(true, SeqCst);
                store.knobs.fail_puts.store(1, SeqCst);
                store.knobs.hold_manifests.store(false, SeqCst);
            }
            put.finish().await;
            assert_eq!(store.knobs.fail_puts.load(SeqCst), 0);
            let mut expected = setup.clone();
            expected["numerical_settings"]["starts"] = json!(count);
            assert_eq!(
                json_in(&store, "runs/run-a/run.json").await,
                expected,
                "attempt {attempt}, replay {file}, lost reply {lost_reply}"
            );
            let log = store.knobs.writes.lock().unwrap();
            assert_eq!(log.iter().filter(|e| *e == "begin runs/run-a/run.json").count(), count);
        }
        assert_eq!(steps_in(&store).await, vec![0; sends.last().unwrap().2]);
    }
}

#[tokio::test]
async fn a_file_replay_that_shows_no_new_start_keeps_the_live_manifest_sender() {
    use serde_json::json;
    use std::sync::atomic::Ordering::SeqCst;

    // Two live senders publish one start each. A file then replays the second one's row with no
    // sender claim. The same setup under another member order, another display name or the name
    // of another run shows no start, so the next live sender is still a new one. A setup that
    // did change can be that sender's own, read from its folder before its first batch.
    let setup = |name: &str, precision: &str, reversed: bool, run: &str| {
        let precise = format!(r#""precision":{{"value":"{precision}"}}"#);
        let settings = match reversed {
            true => format!(r#""use_tf32":{{"value":false}},{precise}"#),
            false => format!(r#"{precise},"use_tf32":{{"value":false}}"#),
        };
        let second = if precision == "high" { 1 } else { 5 };
        format!(
            r#"{{"run_id":"{run}","name":"{name}","numerical_settings":{{"read_at_utc":"2026-02-01T00:00:0{second}Z","starts":1,"settings":{{{settings}}}}}}}"#
        )
    };
    let plain = setup("probe", "high", false, RUN);
    let reordered = setup("probe", "high", true, RUN);
    let renamed = setup("changed", "high", true, RUN);
    let foreign = setup("probe", "high", false, "another-run");
    let changed = setup("probe", "medium", false, RUN);
    // What the file replays, whether its own write is uncertain and then landed, and what the next
    // sender shows. After the replay, after that sender and after that sender again: the name, the
    // starts of an earlier group, the starts of the current one and the writes of `run.json` so far.
    let same = [("probe", 0, 2, 2), ("probe", 0, 3, 3), ("probe", 0, 3, 3)];
    let named = [("changed", 0, 2, 3), ("probe", 0, 3, 4), ("probe", 0, 3, 4)];
    let unnamed = [("probe", 0, 2, 3), ("probe", 0, 3, 4), ("probe", 0, 3, 4)];
    let moved = [("probe", 2, 1, 3), ("probe", 2, 1, 3), ("probe", 2, 1, 3)];
    let cases = [
        (&reordered, None, &plain, same),
        (&foreign, None, &plain, same),
        (&renamed, None, &plain, named),
        (&renamed, Some(true), &plain, named),
        (&renamed, Some(false), &plain, unnamed),
        (&changed, None, &changed, moved),
    ];
    for lost_reply in [false, true] {
        for (replayed, uncertain, next, after) in cases {
            let store = TestStore::new();
            let config = IngestConfig {
                flush_steps: 1,
                ..manual()
            };
            let server = start_on(store.clone(), config, None).await;
            // The client's helper would write the members in sorted order. Send each manifest as written.
            let send = async |attempt: i64, file: bool, manifest: &str, landed: Option<bool>| {
                let mut keys = v3_metadata(RUN, 0, 0, 1, 1);
                match file {
                    true => keys["file_replay"] = json!(true),
                    false => keys["sender_attempt"] = json!(attempt),
                }
                let keys = keys.to_string();
                let metadata = format!("{},\"run_manifest\":{manifest}}}", keys.strip_suffix('}').unwrap());
                let mut put = open_attempts(&server).await;
                let batch = proved(&attempt_batch(&[(attempt, 0)]), 0, 1);
                let encoded: Vec<FlightData> = FlightDataEncoderBuilder::new()
                    .with_max_flight_data_size(usize::MAX)
                    .build(futures::stream::iter([Ok(batch)]))
                    .try_collect()
                    .await
                    .unwrap();
                store.knobs.hold_manifests.store(landed.is_some(), SeqCst);
                for mut message in encoded.into_iter().skip(1) {
                    message.app_metadata = metadata.clone().into();
                    put.messages.send(Ok(message)).unwrap();
                }
                assert_eq!(put.ack().await, Ok(1));
                if let Some(landed) = landed {
                    store.knobs.commit_failed_puts.store(landed, SeqCst);
                    store.knobs.fail_puts.store(1, SeqCst);
                    store.knobs.hold_manifests.store(false, SeqCst);
                }
                put.finish().await;
                assert_eq!(store.knobs.fail_puts.load(SeqCst), 0);
                let path = object_store::path::Path::from("runs/run-a/run.json");
                let bytes = store.inner.get(&path).await.unwrap().bytes().await.unwrap();
                let log = store.knobs.writes.lock().unwrap();
                let writes = log.iter().filter(|e| *e == "begin runs/run-a/run.json").count();
                (bytes, writes)
            };
            let shown = |name: &str, earlier: u64, starts: u64| {
                let mut first: serde_json::Value = serde_json::from_str(&plain).unwrap();
                first["name"] = json!(name);
                first["numerical_settings"]["starts"] = json!(if earlier == 0 { starts } else { earlier });
                if earlier == 0 {
                    return first;
                }
                let mut second: serde_json::Value = serde_json::from_str(&changed).unwrap();
                second["numerical_settings"]["starts"] = json!(starts);
                second["numerical_settings"]["earlier_starts"] = json!([first["numerical_settings"]]);
                second
            };
            send(91, false, &plain, None).await;
            let mut last = send(17, false, &plain, lost_reply.then_some(true)).await;
            assert_eq!(last.1, 2);
            let sends = [
                (17, true, replayed, uncertain),
                (43, false, next, None),
                (43, false, next, None),
            ];
            for ((attempt, file, manifest, landed), (name, earlier, starts, writes)) in sends.into_iter().zip(after) {
                let now = send(attempt, file, manifest, landed).await;
                let context = format!("{manifest} from {attempt}, lost reply {lost_reply}, uncertain {uncertain:?}");
                let stored: serde_json::Value = serde_json::from_slice(&now.0).unwrap();
                assert_eq!(stored, shown(name, earlier, starts), "{context}");
                assert_eq!(now.1, writes, "{context}");
                if now.1 == last.1 {
                    assert_eq!(now.0, last.0, "{context}");
                }
                last = now;
            }
            // Each live sender after that is one more start.
            let (name, earlier, starts, writes) = after[2];
            let now = send(55, false, next, None).await;
            let stored: serde_json::Value = serde_json::from_slice(&now.0).unwrap();
            assert_eq!(stored, shown(name, earlier, starts + 1), "{replayed}");
            assert_eq!(now.1, writes + 1, "{replayed}");
            assert_eq!(steps_in(&store).await, vec![0; 4]);
            assert_eq!(server.ingest.buffered_bytes(), 0);
        }
    }
}

#[tokio::test]
async fn cancelling_a_folder_waiter_keeps_the_manifest_write_in_order() {
    use serde_json::json;
    use std::sync::atomic::Ordering::SeqCst;

    let store = TestStore::new();
    let config = IngestConfig {
        flush_steps: 1,
        ..manual()
    };
    let ingest = Ingest::new(Storage::new(store.clone(), "".into()), config);
    let send = |attempt, name| {
        let mut rows = ingest.folder_rows(RUN, 0).unwrap();
        let mut meta = v3_metadata(RUN, 0, 0, 1, 1);
        meta["sender_attempt"] = json!(attempt);
        meta["run_manifest"] = json!({"run_id":RUN,"name":name,"numerical_settings":{
            "starts":1,"settings":{"mode":{"value":1}}}});
        tokio::spawn(async move {
            let batch = proved(&attempt_batch(&[(attempt, 0)]), 0, 1);
            rows.put(batch, meta.to_string().as_bytes()).await.unwrap();
            assert_eq!(rows.close().await.unwrap(), Some(1));
        })
    };
    store.knobs.hold_manifests.store(true, SeqCst);
    let first = send(17, "first");
    let writes = || {
        store
            .knobs
            .writes
            .lock()
            .unwrap()
            .iter()
            .filter(|e| *e == "begin runs/run-a/run.json")
            .count()
    };
    until("first manifest PUT", || writes() == 1).await;
    let charge = ingest.buffered_bytes();
    assert!(charge > 0);
    first.abort();
    assert!(first.await.unwrap_err().is_cancelled());
    assert_eq!(store.knobs.abandoned_puts.load(SeqCst), 0);
    assert_eq!(ingest.buffered_bytes(), charge);

    let second = send(43, "second");
    until("second ledger written", || {
        store
            .knobs
            .writes
            .lock()
            .unwrap()
            .iter()
            .any(|event| event.starts_with("end ") && event.contains("/attempt=43/ledger/"))
    })
    .await;
    assert_eq!(writes(), 1);
    store.knobs.hold_manifests.store(false, SeqCst);
    tokio::time::timeout(Duration::from_secs(10), second)
        .await
        .unwrap()
        .unwrap();
    let saved = json_in(&store, "runs/run-a/run.json").await;
    assert_eq!(saved["name"], "second");
    assert_eq!(saved["numerical_settings"]["starts"], 2);
    assert_eq!(writes(), 2);
    assert_eq!(ingest.buffered_bytes(), 0);
}

#[tokio::test]
async fn manifest_history_stays_bounded() {
    use serde_json::json;
    // Compact length must include all the digits, even where the Value parser sees a shorter float.
    let dir = tempfile::tempdir().unwrap();
    let server = start(dir.path(), manual(), None).await;
    let wide = vec!["22063635845461458547828473732655931990"; 1700].join(",");
    let too_big = format!(r#"{{"run_id":"run-a","future":[{wide}]}}"#);
    assert!(too_big.len() > 65_536);
    let rows = proved(&batch(0, 0..5), 0, 5);
    let meta = v3_metadata(RUN, 0, 0, 5, 5).to_string();
    let metadata = format!("{},\"run_manifest\":{too_big}}}", meta.strip_suffix('}').unwrap());
    let mut put = crate::lane_aa3_support::open(&server.address, RUN, 0, rows.schema()).await;
    put.send_meta(rows, &metadata).await;
    put.finish().await;
    assert!(stored_manifest(dir.path()).is_none());
    assert_eq!(stored_steps(dir.path())[&0], vec![0, 1, 2, 3, 4]);

    // On the wire these exponents are shorter than their compact spelling. Counting
    // rounded seed values instead of the integer digits would admit this document.
    let numbers = "1e-05,".repeat(6000) + &vec!["22063635845461458547828473732655931990"; 500].join(",");
    let mixed = format!(r#"{{"run_id":"run-a","future":[{numbers}]}}"#);
    assert!(mixed.len() < 60_000);
    let rows = proved(&batch(0, 5..10), 5, 10);
    let meta = v3_metadata(RUN, 0, 5, 10, 5).to_string();
    let metadata = format!("{},\"run_manifest\":{mixed}}}", meta.strip_suffix('}').unwrap());
    let mut put = crate::lane_aa3_support::open(&server.address, RUN, 0, rows.schema()).await;
    put.send_meta(rows, &metadata).await;
    put.finish().await;
    assert!(stored_manifest(dir.path()).is_none());
    assert_eq!(stored_steps(dir.path())[&0], (0..10).collect::<Vec<_>>());

    for include_config in [true, false] {
        let dir = tempfile::tempdir().unwrap();
        let server = start(dir.path(), manual(), None).await;
        let settings = |value| json!({"settings":{"mode":{"value":value,"warning":"🙂".repeat(740)}}});
        let mut first = json!({
            "run_id":RUN, "created_at":"invalid", "hardware":{"accelerator":"one"},
            "numerical_settings":settings(2)
        });
        first["numerical_settings"]["earlier_starts"] = json!([settings(0), settings(1)]);
        first["numerical_settings"]["earlier_starts_left_out"] = json!(4);
        let mut second = json!({
            "run_id":RUN, "created_at":"2026-02-01T00:00:00Z","hardware":{"accelerator":"two"},
            "numerical_settings":settings(3), "future":"x".repeat(if include_config { 36_000 } else { 56_000 })
        });
        if include_config {
            second["config"] = json!({"pad":"z".repeat(20_000)});
        }
        assert!(second.to_string().len() <= 60_000);
        for (index, doc) in [first, second.clone()].into_iter().enumerate() {
            let mut put = open(&server, 0).await;
            let step = index as i64;
            put.send_with_metadata(batch(0, [step]), manifest_metadata(step + 1, &doc))
                .await;
            assert_eq!(put.finish().await, vec![step + 1]);
        }
        let stored = stored_manifest(dir.path()).unwrap();
        assert!(stored.to_string().len() <= 65_536);
        assert_eq!(stored["created_at"], second["created_at"]);
        assert_eq!(stored["future"], second["future"]);
        assert_eq!(stored["hardware"], second["hardware"]);
        let latest = &stored["numerical_settings"];
        assert_eq!(latest["settings"], settings(3)["settings"]);
        let history = latest["earlier_starts"].as_array().unwrap();
        assert_eq!(history.first(), Some(&settings(0)));
        assert_eq!(history.last(), Some(&settings(2)));
        if include_config {
            assert_eq!(stored["config_left_out"], true);
            assert_eq!(stored["config"], json!({}));
            assert_eq!(latest["earlier_starts_left_out"], 4);
        } else {
            assert_eq!(latest["earlier_starts_left_out"], 5);
        }
    }
}

#[tokio::test]
async fn an_unreadable_manifest_or_failed_write_does_not_stop_steps() {
    use serde_json::json;
    use std::sync::atomic::Ordering::SeqCst;
    use tensorquill_server::catalog::{channel, Catalog, CatalogConfig, CatalogSetting, CatalogStart, CatalogState};
    use tensorquill_server::read::{CatalogIndex, Index, StoreReader};

    let dir = tempfile::tempdir().unwrap();
    let store = TestStore::new();
    let settings = CatalogConfig {
        setting: CatalogSetting::Path(dir.path().join("catalog.sqlite3")),
        ..CatalogConfig::default()
    };
    let (events, inbox) = channel(settings.queue);
    let storage = Storage::new(store.clone(), "".into());
    let CatalogStart::On(catalog) = Catalog::start(&settings, inbox, storage.clone(), "0123abcd", None)
        .await
        .unwrap()
    else {
        panic!("the catalog is off")
    };
    until("catalog ready", || catalog.status().state == CatalogState::Ready).await;
    let reader = catalog.reader();
    let detail = || reader.run(RUN).unwrap()?.manifest_json;
    let server = serve_ingest(Ingest::new(storage.with_events(events), manual()), None).await;
    let a = json!({"run_id":RUN, "sdk_version":"first"});
    let b = json!({"run_id":RUN, "sdk_version":"second"});
    let path = object_store::path::Path::from("runs/run-a/run.json");
    let send = async |step, doc: &serde_json::Value| {
        let mut put = open(&server, 0).await;
        put.send_with_metadata(batch(0, [step]), manifest_metadata(step + 1, doc))
            .await;
        assert_eq!(put.finish().await.last(), Some(&(step + 1)));
    };
    send(0, &a).await;
    until("first setup indexed", || detail() == Some(a.to_string())).await;
    // A missing document and an unreadable one must never be treated alike.
    for (i, invalid) in [r#"{"run_id":"other"}"#, "{", "[]"].iter().enumerate() {
        store.inner.put(&path, invalid.as_bytes().into()).await.unwrap();
        send(i as i64 + 1, &b).await;
        let raw = store.inner.get(&path).await.unwrap().bytes().await.unwrap();
        assert_eq!(raw.as_ref(), invalid.as_bytes());
    }
    store.inner.put(&path, a.to_string().into()).await.unwrap();
    store.knobs.fail_gets.store(true, SeqCst);
    send(4, &b).await;
    store.knobs.fail_gets.store(false, SeqCst);
    assert_eq!(json_in(&store, path.as_ref()).await, a);
    let merged = json!({"run_id":RUN, "sdk_version":"second", "earlier_attempts":[{"sdk_version":"first"}]});
    let index = CatalogIndex::new(reader.clone());
    let direct = StoreReader::new(store.clone(), "".into());
    for landed in [false, true] {
        store.knobs.commit_failed_puts.store(landed, SeqCst);
        store.knobs.fail_puts.store(1, SeqCst);
        send(4, &b).await;
        assert_eq!(store.knobs.fail_puts.load(SeqCst), 0);
        let expected = if landed { &merged } else { &a };
        assert_eq!(&json_in(&store, path.as_ref()).await, expected);
        if !landed {
            assert_eq!(detail(), Some(a.to_string()));
        }
        // The read API falls back to the store until the catalog has caught up.
        let body = match index.run(RUN).await.unwrap() {
            Some(body) => body,
            None => direct.run_json(RUN).await.unwrap().unwrap(),
        };
        assert_eq!(
            &serde_json::from_str::<serde_json::Value>(&body).unwrap()["manifest"],
            expected
        );
    }
    let writes = || {
        store
            .knobs
            .writes
            .lock()
            .unwrap()
            .iter()
            .filter(|s| s.ends_with("run.json"))
            .count()
    };
    let count = writes();
    send(5, &b).await;
    until("lost reply recovered in the catalog", || {
        detail() == Some(merged.to_string())
    })
    .await;
    assert_eq!(json_in(&store, path.as_ref()).await, merged);
    assert_eq!(writes(), count, "retry should not rewrite the merged bytes");
    assert_eq!(steps_in(&store).await, (0..=5).collect::<Vec<_>>());
    catalog.stop().await;
}
