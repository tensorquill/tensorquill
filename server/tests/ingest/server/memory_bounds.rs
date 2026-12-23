//! Lane S2, the coordinator's decisions of Dec 5, 2026 on memory: a stream reads at most one message ahead of the
//! batch it is taking, so a slow store still holds the sender back; and a stream holds at most one keep-alive
//! answer its sender has not read, a newer one replacing it, so a flood of keep-alives read by no one does not grow.

use std::sync::atomic::Ordering;

use serde_json::json;
use tensorquill_server::ingest::decode_put;
use tensorquill_server::proof::{hex, sha256};
use tensorquill_server::server::{serve_limited, Keepalive, Limits, ReceiveBudget};

use super::*;
use crate::thread_memory;

fn keepalive(k: i64) -> String {
    format!("{{\"schema_version\":3,\"run_id\":\"{RUN}\",\"rank\":0,\"end_byte_offset\":0,\"keepalive\":{k}}}")
}

fn send_empty(put: &Put, metadata: String) {
    send_empty_with(put, schema(), metadata);
}

fn send_empty_with(put: &Put, schema: Arc<Schema>, metadata: String) {
    send_proved(put, proved(&RecordBatch::new_empty(schema), 0, 0), metadata);
}

fn send_proved(put: &Put, batch: RecordBatch, metadata: String) {
    for mut message in arrow_flight::utils::batches_to_flight_data(&batch.schema(), [&batch])
        .unwrap()
        .into_iter()
        .skip(1)
    {
        message.app_metadata = metadata.clone().into();
        put.messages.send(Ok(message)).unwrap();
    }
}

#[tokio::test]
async fn a_stream_reads_one_message_ahead_of_a_batch_waiting_on_a_slow_store_and_no_more() {
    use std::sync::atomic::Ordering;
    let store = TestStore::new();
    let server = start_on(
        store.clone(),
        IngestConfig {
            flush_steps: 1,
            ..manual()
        },
        None,
    )
    .await;
    store.knobs.hold_parts.store(true, Ordering::SeqCst);
    let mut put = open(&server, 0).await;
    put.send(batch(0, 0..5), 5).await;
    until("the part's write to wait", || {
        store.knobs.held_parts.load(Ordering::SeqCst) >= 1
    })
    .await;
    for (first, end) in [(5, 10), (10, 15), (15, 20)] {
        put.send(batch(0, first..first + 5), end).await;
    }
    tokio::time::sleep(Duration::from_millis(500)).await;
    // The schema message, the batch being stored, and one batch read ahead: no more while the store is slow.
    assert_eq!(server.ingest.messages_received(), 3);
    store.knobs.hold_parts.store(false, Ordering::SeqCst);
    assert_eq!(put.finish().await, vec![5, 10, 15, 20]);
}

#[tokio::test]
async fn keepalive_answers_a_sender_does_not_read_are_held_one_at_a_time() {
    let dir = tempfile::tempdir().unwrap();
    let server = start(dir.path(), manual(), None).await;
    let put = open(&server, 0).await;
    const SENT: i64 = 20_000;
    for k in 0..SENT {
        send_empty(&put, keepalive(k));
    }
    until_within("every keep-alive read", SLOW_BOUND, || {
        server.ingest.messages_received() > SENT as u64
    })
    .await;
    let mut put = put;
    drop(put.messages);
    let mut answers = Vec::new();
    while let Some(result) = put.acks.next().await {
        let reply: serde_json::Value = serde_json::from_slice(&result.unwrap().app_metadata).unwrap();
        answers.push(reply["keepalive"].clone());
    }
    // Some answers were taken while the sender's window had room; the rest replaced one another in the one slot.
    assert!(
        (answers.len() as i64) < SENT / 2,
        "{} answers held for {SENT} keep-alives",
        answers.len()
    );
    assert_eq!(
        answers.last(),
        Some(&json!(SENT - 1)),
        "the latest answer is the one held"
    );
}

/// One row of `rank` whose `extra_json` is `bytes` long, of an attempt its metadata names, so that the row waits for
/// the write of the rank's `attempts.json`.
fn wide_row(rank: i32, bytes: usize) -> (RecordBatch, String) {
    let mut metadata = v3_metadata(RUN, rank, 0, 10, 1);
    metadata["sender_attempt"] = json!(7);
    let batch = batch_with(rank, [0], &format!("{{\"pad\":\"{}\"}}", "y".repeat(bytes)));
    (proved(&batch, 0, 10), metadata.to_string())
}

/// While the store does not answer, every batch read whole is counted, in the receive budget or in the quota, from the
/// first byte to the last: a stream reads the message after a batch only once the quota holds the batch. Until
/// Dec 22, 2026 each stream gave its batch's share of the budget back 20 ms after it began to take it, so all twelve
/// ranks' batches were read and none was counted.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn batches_waiting_on_a_slow_store_are_counted_in_the_budget_or_the_quota() {
    use std::sync::atomic::Ordering;
    const RANKS: i32 = 12;
    const EACH: usize = 1 << 20;
    // A quota with no room for a batch beside the message after it, and one with room for some of the ranks.
    for quota in [2 * EACH, 8 * EACH] {
        let store = TestStore::new();
        let config = IngestConfig {
            quota_bytes: quota,
            flush_steps: 1,
            ..manual()
        };
        let ingest = Ingest::new(Storage::new(store.clone(), "".into()), config);
        ingest.store_id().await.unwrap();
        let limits = Limits {
            receive_bytes: 5 * EACH as u32 / 2,
            wait: SLOW_BOUND,
            ..Limits::default()
        };
        let budget = ReceiveBudget::new(&limits);
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = format!("http://{}", listener.local_addr().unwrap());
        let (_stop, stopped) = oneshot::channel::<()>();
        let (served, shared) = (ingest.clone(), budget.clone());
        tokio::spawn(async move {
            serve_limited(
                listener,
                served,
                None,
                None,
                Keepalive::default(),
                limits,
                shared,
                async {
                    let _ = stopped.await;
                },
            )
            .await
            .unwrap();
        });
        store.knobs.hold_orders.store(true, Ordering::SeqCst);
        let mut puts = Vec::new();
        for rank in 0..RANKS {
            let (batch, metadata) = wide_row(rank, EACH);
            let mut put = crate::lane_aa3_support::open(&address, RUN, rank, batch.schema()).await;
            put.send_meta(batch, &metadata).await;
            puts.push(put);
        }
        until_within("two batches to wait on the store", SLOW_BOUND, || {
            store.knobs.order_puts.load(Ordering::SeqCst) >= 2
        })
        .await;
        let looks = std::time::Instant::now();
        while looks.elapsed() < Duration::from_secs(1) {
            // Every stream's first message is its schema. Read in the order a batch is counted in, so that one moving
            // from the budget to the quota between two of the looks is seen in both and not in neither.
            let batches = (ingest.messages_received() as usize).saturating_sub(RANKS as usize);
            let (in_budget, in_quota) = (limits.receive_bytes as usize - budget.free(), ingest.buffered_bytes());
            assert!(
                batches * EACH <= in_budget + in_quota,
                "{batches} batches of 1 MiB read whole, {in_budget} bytes of the budget and {in_quota} of the quota taken"
            );
            assert!(in_quota <= quota, "{in_quota} bytes in a quota of {quota}");
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        store.knobs.hold_orders.store(false, Ordering::SeqCst);
        for put in &mut puts {
            let reply = tokio::time::timeout(SLOW_BOUND, put.reply()).await.expect("no reply");
            // Taken, or refused as any batch is that finds the quota full, for its sender to send again.
            match reply {
                Ok(reply) => assert_eq!(reply["end_byte_offset"], 10),
                Err(status) => assert_eq!(status.code(), Code::ResourceExhausted, "{status}"),
            }
        }
        until("nothing held", || {
            ingest.buffered_bytes() == 0 && budget.free() == limits.receive_bytes as usize
        })
        .await;
    }
}

const ORDER_ROW_BYTES: usize = 1 << 19;

#[tokio::test]
async fn a_mixed_batch_keeps_one_charged_body_while_placing_an_attempt() {
    let batch = batch_with(0, [0, 1], &"y".repeat(ORDER_ROW_BYTES));
    let mut fields = batch.schema().fields().to_vec();
    fields.push(Arc::new(Field::new("seq", DataType::Int64, true)));
    let mut columns = batch.columns().to_vec();
    columns.push(Arc::new(Int64Array::from(vec![None, Some(1)])));
    let mixed = RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).unwrap();
    check_order_charge(mixed, 0).await;
}

#[tokio::test]
async fn a_filtered_batch_keeps_one_charged_body_while_placing_an_attempt() {
    let batch = batch_with(0, [0, 1], &"y".repeat(ORDER_ROW_BYTES));
    let mut fields = batch.schema().fields().to_vec();
    fields[3] = Arc::new(Field::new("step", DataType::Int64, true));
    let mut columns = batch.columns().to_vec();
    columns[3] = Arc::new(Int64Array::from(vec![None, Some(1)]));
    let filtered = RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).unwrap();
    check_order_charge(filtered, 1).await;
}

async fn check_order_charge(batch: RecordBatch, dropped: usize) {
    let store = TestStore::new();
    store.knobs.hold_orders.store(true, Ordering::SeqCst);
    let config = IngestConfig {
        flush_steps: 1,
        ..manual()
    };
    let server = start_on(store.clone(), config, None).await;
    let schema = batch.schema();
    let mut put = open_with(&server.address, RUN, 0, None, schema.clone()).await;
    put.send(batch, 10).await;
    until("the attempt order to wait", || {
        store.knobs.order_puts.load(Ordering::SeqCst) == 1
    })
    .await;
    // Read-ahead has given the receive permits back by the time the keep-alive is answered.
    send_empty_with(&put, schema, keepalive(7));
    let mut reply = async || {
        let answer = tokio::time::timeout(SLOW_BOUND, put.acks.next())
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        serde_json::from_slice::<serde_json::Value>(&answer.app_metadata).unwrap()
    };
    assert_eq!(reply().await["keepalive"], 7);
    let held = thread_memory::held();
    let charged = server.ingest.buffered_bytes();
    store.knobs.hold_orders.store(false, Ordering::SeqCst);
    let answer = reply().await;
    assert_eq!(answer["end_byte_offset"], 10);
    assert_eq!(answer["verdicts"]["stored"], 2 - dropped);
    assert_eq!(answer["verdicts"]["dropped"], dropped);
    let freed = held - thread_memory::held();
    // The reservation covers one body. Allow less than half a row for transport overhead.
    let body = 2 * ORDER_ROW_BYTES;
    let overhead = ORDER_ROW_BYTES / 2;
    assert!(
        (body..body + overhead).contains(&charged),
        "{charged} charged for {body} bytes"
    );
    assert!(
        freed < (charged + overhead) as isize,
        "{freed} bytes freed for {charged} charged"
    );
    assert_eq!(put.finish().await, Vec::<i64>::new());
    assert_eq!(server.ingest.buffered_bytes(), 0);
}

#[tokio::test]
async fn a_pending_order_keeps_one_copy_of_skipped_ranges() {
    const END: i64 = 65537;
    for key in ["ignored", "skipped"] {
        let store = TestStore::new();
        store.knobs.hold_orders.store(true, Ordering::SeqCst);
        let server = start_on(
            store.clone(),
            IngestConfig {
                flush_steps: 1,
                ..manual()
            },
            None,
        )
        .await;
        let mut put = open(&server, 0).await;
        let start = if key == "skipped" { END - 1 } else { 0 };
        let mut meta = v3_metadata(RUN, 0, 0, END, 1);
        meta.as_object_mut().unwrap().remove("skipped");
        meta["sender_attempt"] = json!(7);
        meta[key] = json!((0..END - 1).map(|i| [i, i + 1]).collect::<Vec<_>>());
        let metadata = meta.to_string();
        drop(meta);
        let bytes = metadata.len();
        send_proved(&put, proved(&batch(0, [0]), start, END), metadata);
        until("the attempt order to wait", || {
            store.knobs.order_puts.load(Ordering::SeqCst) == 1
        })
        .await;
        send_empty(&put, keepalive(7));
        let reply = tokio::time::timeout(SLOW_BOUND, put.acks.next())
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(
            serde_json::from_slice::<serde_json::Value>(&reply.app_metadata).unwrap()["keepalive"],
            7
        );
        let held = thread_memory::held();
        let charged = server.ingest.buffered_bytes();
        store.knobs.hold_orders.store(false, Ordering::SeqCst);
        assert_eq!(put.ack().await, Ok(END));
        let freed = held - thread_memory::held();
        assert!(charged >= bytes);
        assert!(
            freed < (charged + bytes / 2) as isize,
            "{key}: {freed} freed for {charged} charged"
        );
        assert_eq!(put.finish().await, Vec::<i64>::new());
        assert_eq!(server.ingest.buffered_bytes(), 0);
    }
}

/// The quota holds the raw metadata while `run.json` is written. A string as long as the array is the control, and a
/// stored manifest leaves its text in the store and in the server's memory of what it last wrote.
#[tokio::test]
async fn a_pending_manifest_write_keeps_one_copy_of_the_manifest() {
    const MANIFEST: &str = "runs/run-a/run.json";
    for (shape, fail) in [("string", false), ("array", false), ("string", true), ("array", true)] {
        let store = TestStore::new();
        store.knobs.hold_manifests.store(true, Ordering::SeqCst);
        let config = IngestConfig {
            flush_steps: 1,
            ..manual()
        };
        let server = start_on(store.clone(), config, None).await;
        let mut put = open(&server, 0).await;
        let pad = match shape {
            "array" => json!(vec![0; 30_000]),
            _ => json!("x".repeat(59_999)),
        };
        assert_eq!(pad.to_string().len(), 60_001);
        let mut meta = v3_metadata(RUN, 0, 0, 10, 1);
        meta["run_manifest"] = json!({"run_id": RUN, "pad": pad});
        let metadata = meta.to_string();
        drop(meta);
        let bytes = metadata.len();
        send_proved(&put, proved(&batch(0, [0]), 0, 10), metadata);
        let wrote = |edge: &str| {
            store
                .knobs
                .writes
                .lock()
                .unwrap()
                .contains(&format!("{edge} {MANIFEST}"))
        };
        until("the manifest's write to wait", || wrote("begin")).await;
        assert_eq!(put.ack().await, Ok(10));
        let mut answered = async |k: i64| {
            send_empty(&put, keepalive(k));
            let reply = tokio::time::timeout(SLOW_BOUND, put.acks.next())
                .await
                .unwrap()
                .unwrap()
                .unwrap();
            assert_eq!(
                serde_json::from_slice::<serde_json::Value>(&reply.app_metadata).unwrap()["keepalive"],
                k
            );
        };
        answered(7).await;
        let held = thread_memory::held();
        let charged = server.ingest.buffered_bytes();
        store.knobs.fail_puts.store(usize::from(fail), Ordering::SeqCst);
        store.knobs.hold_manifests.store(false, Ordering::SeqCst);
        until("the manifest's write to end", || wrote("end")).await;
        answered(8).await;
        let freed = held - thread_memory::held();
        assert!(charged >= bytes, "{shape}: {charged} charged for {bytes} bytes");
        assert!(
            freed < (charged + bytes / 2) as isize,
            "{shape}, failed {fail}: {freed} freed for {charged} charged"
        );
        let stored = store.inner.get(&MANIFEST.into()).await;
        assert_eq!(stored.is_ok(), !fail, "{shape}");
        assert_eq!(put.finish().await, Vec::<i64>::new());
        assert_eq!(server.ingest.buffered_bytes(), 0);
    }
}

#[tokio::test]
async fn a_pending_ledger_keeps_no_uncharged_flight_body() {
    check_ledger_charge(batch_with(0, [0], &"y".repeat(1 << 20)), false, "future_key").await;
}

#[tokio::test]
async fn a_pending_ledger_keeps_one_copy_of_replay_metadata() {
    check_ledger_charge(batch(0, [0]), false, "file_before").await;
    check_ledger_charge(batch(0, [0]), false, "file_prefix").await;
}

#[tokio::test]
async fn a_pending_ledger_keeps_one_copy_of_the_run_manifest() {
    check_ledger_charge(batch(0, [0]), false, "run_manifest").await;
}

fn wide_attempts(rows: &[(i64, i64)], bytes: usize) -> RecordBatch {
    let mut columns = attempt_batch(rows).columns().to_vec();
    *columns.last_mut().unwrap() = Arc::new(StringArray::from(vec!["y".repeat(bytes); rows.len()]));
    RecordBatch::try_new(attempt_schema(), columns).unwrap()
}

#[tokio::test]
async fn a_ledger_between_attempts_keeps_the_rest_of_the_message_charged() {
    check_ledger_charge(wide_attempts(&[(1, 0), (2, 0), (3, 0)], 1 << 20), false, "future_key").await;
}

#[tokio::test]
async fn the_first_copy_waits_for_space_in_the_quota() {
    check_ledger_charge(wide_attempts(&[(1, 1), (2, 0), (2, 1)], 1 << 20), true, "future_key").await;
}

#[tokio::test]
async fn filtered_rows_wait_for_space_in_the_quota() {
    check_ledger_charge(wide_attempts(&[(1, 0), (1, 1), (1, 2)], 1 << 20), true, "future_key").await;
}

/// A keep-alive confirms read-ahead has returned the receive permits. Compare the live allocations
/// on this runtime before and after the write, allowing less than half a row for transport overhead.
async fn check_ledger_charge(batch: RecordBatch, fill_first: bool, key: &str) {
    const EACH: usize = 1 << 20;
    let store = TestStore::new();
    store.knobs.hold_ledgers.store(true, Ordering::SeqCst);
    let config = IngestConfig {
        quota_bytes: 9 * EACH,
        flush_steps: if fill_first { 2 } else { 1 },
        ..manual()
    };
    let server = start_on(store.clone(), config, None).await;
    let schema = batch.schema();
    let mut put = open_with(&server.address, RUN, 0, None, schema.clone()).await;
    if fill_first {
        // Leave less than one row free. The next batch waits for this row's ledger before it can fit.
        put.send(wide_attempts(&[(1, 0)], EACH * 17 / 2), 5).await;
        until("the first row held", || server.ingest.held(RUN, 0).is_some()).await;
    }
    let metadata = json!({"run_id": RUN, "rank": 0, "end_byte_offset": 10, (key): "x".repeat(EACH)});
    put.send_with_metadata(batch, metadata.to_string()).await;
    until("the ledger to wait", || {
        store
            .knobs
            .writes
            .lock()
            .unwrap()
            .iter()
            .any(|write| write.contains("/ledger/"))
    })
    .await;
    send_empty_with(&put, schema, keepalive(7));
    let answer = tokio::time::timeout(SLOW_BOUND, put.acks.next())
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    let reply: serde_json::Value = serde_json::from_slice(&answer.app_metadata).unwrap();
    assert_eq!(reply["keepalive"], 7);
    let held = thread_memory::held();
    let charged = server.ingest.buffered_bytes();
    store.knobs.hold_ledgers.store(false, Ordering::SeqCst);
    if fill_first {
        assert_eq!(put.ack().await, Ok(5));
    }
    assert_eq!(put.ack().await, Ok(10));
    let freed = held - thread_memory::held();
    assert!(charged >= EACH, "only {charged} bytes for the metadata alone");
    assert!(
        freed < (charged + EACH / 2) as isize,
        "{freed} bytes freed for {charged} charged"
    );
    assert_eq!(put.finish().await, Vec::<i64>::new());
    assert_eq!(server.ingest.buffered_bytes(), 0);
}

/// The charge taken for a batch in hand becomes its rows' charge, so a batch the quota holds already is not refused for
/// itself when the rows of others have filled the quota.
#[tokio::test]
async fn a_batch_the_quota_holds_already_is_taken_though_the_quota_is_full() {
    use std::sync::atomic::Ordering;
    const EACH: usize = 1 << 20;
    let store = TestStore::new();
    let config = IngestConfig {
        // Three batches and no fourth.
        quota_bytes: 13 * EACH / 4,
        flush_steps: 1,
        ..manual()
    };
    let server = start_on(store.clone(), config, None).await;
    store.knobs.hold_orders.store(true, Ordering::SeqCst);
    store.knobs.hold_parts.store(true, Ordering::SeqCst);
    let mut puts = Vec::new();
    for rank in 0..3 {
        let (batch, metadata) = wide_row(rank, EACH);
        let mut put = crate::lane_aa3_support::open(&server.address, RUN, rank, batch.schema()).await;
        put.send_meta(batch, &metadata).await;
        puts.push(put);
    }
    // Two are charged while they wait for the store, with room for a message after the second; the third is not.
    until_within("two batches in hand", SLOW_BOUND, || {
        store.knobs.order_puts.load(Ordering::SeqCst) == 3 && server.ingest.buffered_bytes() > 2 * EACH
    })
    .await;
    store.knobs.hold_orders.store(false, Ordering::SeqCst);
    until_within("the rows of all three at the store", SLOW_BOUND, || {
        store.knobs.held_parts.load(Ordering::SeqCst) == 3
    })
    .await;
    store.knobs.hold_parts.store(false, Ordering::SeqCst);
    for put in &mut puts {
        assert_eq!(put.ack().await, 10);
    }
}

/// A batch waiting in the buffer is charged what it keeps in memory: its whole Flight body, also the bytes of it that
/// no column names. Until Dec 22, 2026 only the columns' own bytes were charged, so a sender whose bodies are padded
/// had the server hold any amount under any quota.
#[tokio::test]
async fn a_buffered_batch_is_charged_its_whole_flight_body() {
    const PAD: usize = 1 << 20;
    const BATCHES: i64 = 8;
    let server = start_on(TestStore::new(), manual(), None).await;
    let first = proved(&batch(0, 0..1), 0, 10);
    let mut put = crate::lane_aa3_support::open(&server.address, RUN, 0, first.schema()).await;
    // The first batch leaves the client and the connection with the memory they keep; the others are measured.
    let mut before = (0, 0);
    for step in 0..=BATCHES {
        let (start, end) = (10 * step, 10 * step + 10);
        let rows = proved(&batch(0, step..step + 1), start, end);
        let encoded: Vec<FlightData> = FlightDataEncoderBuilder::new()
            .build(futures::stream::iter([Ok(rows)]))
            .try_collect()
            .await
            .unwrap();
        let mut message = encoded.into_iter().nth(1).unwrap();
        let mut body = message.data_body.to_vec();
        body.resize(body.len() + PAD, 0x5a);
        message.data_body = body.into();
        message.app_metadata = v3_metadata(RUN, 0, start, end, 1).to_string().into();
        put.push(message);
        until_within("the batch in the buffer", SLOW_BOUND, || {
            server.ingest.held(RUN, 0).is_some_and(|held| held.last_step == step)
        })
        .await;
        if step == 0 {
            before = (thread_memory::held(), server.ingest.buffered_bytes() as isize);
        }
    }
    let held = thread_memory::held() - before.0;
    let charged = server.ingest.buffered_bytes() as isize - before.1;
    assert!(
        held > BATCHES as isize * PAD as isize,
        "{held} bytes held: the bodies are not in memory"
    );
    assert!(
        (charged - held).abs() * 10 < held,
        "{BATCHES} batches hold {held} bytes and are charged {charged}"
    );
    // The charge goes with the rows once they are stored.
    assert_eq!(put.finish().await.last().unwrap()["end_byte_offset"], 10 * BATCHES + 10);
    assert_eq!(server.ingest.buffered_bytes(), 0);
}

/// The rows a message gives the rank's buffer keep nothing of the message around its body. Until Dec 22, 2026 they
/// kept the whole message, uncharged, when its body lay on a 64-byte boundary: 60 batches of one row, whose metadata
/// was padded with 1 MiB of spaces so that it did, held 42,799,532 bytes and were charged 122,460.
#[test]
fn a_decoded_batch_keeps_nothing_of_the_message_around_its_body() {
    let rows = proved(&batch(0, 0..3), 0, 9);
    let mut messages = arrow_flight::utils::batches_to_flight_data(&rows.schema(), [&rows]).unwrap();
    messages[0].flight_descriptor = Some(FlightDescriptor::new_path(vec![
        "runs".into(),
        RUN.into(),
        "rank=0".into(),
    ]));
    messages[1].app_metadata = v3_metadata(RUN, 0, 0, 9, 3).to_string().into();
    let body = std::mem::take(&mut messages[1].data_body);
    let mut message = vec![b' '; 64 + body.len()];
    let start = message.as_ptr().align_offset(64);
    message[start..start + body.len()].copy_from_slice(&body);
    let message = bytes::Bytes::from(message);
    messages[1].data_body = message.slice(start..start + body.len());
    assert_eq!(messages[1].data_body.as_ptr() as usize % 64, 0);

    let decoded = decode_put(messages).unwrap();
    assert_eq!(decoded[0].step_rows[0].1, rows);
    assert!(message.is_unique(), "the rows keep the message their body came in");
}

/// A batch of no key column is refused before the server takes memory for the rows it declares: a column of Arrow's null
/// type has no buffers, so a message of a few hundred bytes may declare any number of them. Until Dec 22, 2026 the
/// decode took 17 bytes for each first, and an input of 15,035 bytes found by fuzzing, of 2^37 + 4 rows, asked for
/// 128 GiB; the live server refused such a batch earlier, for its missing proof columns. Here the rows are 2^20.
#[test]
fn a_batch_that_lacks_a_key_column_is_refused_before_memory_is_taken_for_its_rows() {
    const ROWS: usize = 1 << 20;
    let nulls = arrow::array::new_null_array(&DataType::Null, ROWS);
    let empty = Schema::new(vec![Field::new("note", DataType::Null, true)]);
    let batch = RecordBatch::try_new(Arc::new(empty), vec![nulls]).unwrap();
    let mut messages = arrow_flight::utils::batches_to_flight_data(&batch.schema(), [&batch]).unwrap();
    messages[0].flight_descriptor = Some(FlightDescriptor::new_path(vec![
        "runs".into(),
        RUN.into(),
        "rank=0".into(),
    ]));
    messages[1].app_metadata = v3_metadata(RUN, 0, 0, 9, ROWS).to_string().into();
    let (refused, most) = thread_memory::most_held(|| decode_put(messages));
    let refused = refused.unwrap_err();
    assert_eq!(refused.message(), "column `run_id` is missing; the batch is refused");
    assert!(most < 1 << 20, "{most} bytes taken for {ROWS} rows declared");
}

/// The rows of a batch that belong to another attempt keep nothing of the rows stored already: here one small row after
/// one of 8 MiB. Until Dec 22, 2026 each was a slice of the batch, so the small row kept all of it, charged 305 bytes.
#[tokio::test]
async fn a_row_waiting_after_its_batch_was_cut_by_attempt_keeps_nothing_of_the_rows_stored() {
    let server = start_on(TestStore::new(), manual(), None).await;
    let rows = attempt_batch(&[(1, 0), (2, 0)]);
    let mut columns = rows.columns().to_vec();
    let text = StringArray::from(vec!["x".repeat(8 << 20), "{}".to_string()]);
    let wide = text.values().clone();
    *columns.last_mut().unwrap() = Arc::new(text);
    let rows = proved(&RecordBatch::try_new(attempt_schema(), columns).unwrap(), 0, 20);
    let mut folder = server.ingest.folder_rows(RUN, 0).unwrap();
    folder
        .put(rows, v3_metadata(RUN, 0, 0, 20, 2).to_string().as_bytes())
        .await
        .unwrap();
    assert_eq!(server.ingest.held(RUN, 0).map(|held| held.rows), Some(1));
    assert_eq!(
        wide.strong_count(),
        1,
        "the row waiting keeps the 8 MiB of the row stored"
    );
    assert!(server.ingest.buffered_bytes() < 16 << 10);
}

/// What the server remembers of the sources a rank's streams named has a bound. Until Dec 22, 2026 each source named
/// by a batch took 117 bytes for as long as the server held the run, the stream ended or not.
#[tokio::test]
async fn sources_named_by_batches_of_no_row_are_not_remembered_without_a_bound() {
    const BATCHES: usize = 2000;
    let server = start_on(TestStore::new(), manual(), None).await;
    let empty = proved(&RecordBatch::new_empty(schema()), 0, 0);
    for new_source_each in [false, true] {
        let mut folder = server.ingest.folder_rows(RUN, 0).unwrap();
        let mut before = 0;
        for n in 0..BATCHES {
            if n == BATCHES / 2 {
                before = thread_memory::held();
            }
            let mut metadata = v3_metadata(RUN, 0, 50, 50, 0);
            if new_source_each {
                metadata["source_id"] = json!(hex(&sha256(format!("source {n}").as_bytes())));
            }
            let metadata = metadata.to_string();
            folder.put(empty.clone(), metadata.as_bytes()).await.unwrap();
            assert_eq!(folder.acknowledged(), Some(50));
        }
        folder.close().await.unwrap();
        let kept = (thread_memory::held() - before) / (BATCHES as isize / 2);
        assert!(
            kept < 8,
            "{kept} bytes kept for each batch (a new source each: {new_source_each})"
        );
    }
}

/// A server with no timed flush of its own, whose buffers are all due at each `flush_due`, under a quota of `quota`.
async fn flushed_by_hand(quota: usize) -> TestServer {
    let config = IngestConfig {
        quota_bytes: quota,
        flush_interval: Duration::ZERO,
        ..manual()
    };
    let ingest = Ingest::new(Storage::new(TestStore::new(), "".into()), config);
    serve_ingest(ingest, None).await
}

fn rank_status(server: &TestServer, rank: i32) -> serde_json::Value {
    let statuses = server.ingest.watchdog_statuses();
    let ranks = statuses[RUN]["ranks"].as_array().unwrap();
    ranks.iter().find(|entry| entry["rank"] == rank).cloned().unwrap()
}

/// `rows` rows of `rank` taken by the server, whose sender is gone before any is stored or acknowledged: it runs in a
/// runtime of its own, whose end closes the connection with the stream not ended, as a killed process's does.
async fn sent_by_one_gone(server: &TestServer, rank: i32, rows: i64) {
    let sender = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(1)
        .enable_all()
        .build()
        .unwrap();
    let address = server.address.clone();
    let sending = sender.spawn(async move {
        let mut put = open_at(&address, RUN, rank, None).await;
        put.send(batch(rank, 0..rows), 10 * rows).await;
        put
    });
    let _put = sending.await.unwrap();
    until_within("the rows held", SLOW_BOUND, || server.ingest.held(RUN, rank).is_some()).await;
    let ended = server.ingest.stream_errors();
    sender.shutdown_background();
    until_within("the sender gone", SLOW_BOUND, || server.ingest.stream_errors() > ended).await;
}

/// The answer to one row of `rank`, newer than any before it, of about `bytes` bytes and on a stream of its own.
async fn one_wide_row(server: &TestServer, rank: i32, bytes: usize) -> Result<i64, Code> {
    let mut put = open(server, rank).await;
    let step = 1000 + server.ingest.messages_received() as i64;
    put.at = 10 * step;
    let wide = batch_with(rank, [step], &format!("{{\"pad\":\"{}\"}}", "x".repeat(bytes)));
    put.send(wide, 10 * step + 10).await;
    drop(std::mem::replace(&mut put.messages, mpsc::unbounded_channel().0));
    put.ack().await.map(|end| end - 10 * step)
}

/// The rows of senders that went before they were told their rows are stored are known by their hashes, for when they
/// come again, and charged to the quota; they give way to a live rank's rows, the longest known first and no more than
/// needed. Until Dec 22, 2026 their charge stayed until the run was let go of, 72 hours and more, so in the end every
/// rank was refused with nothing waiting to be stored.
#[tokio::test]
async fn rows_stored_for_senders_gone_give_way_to_a_live_rank() {
    let server = flushed_by_hand(1 << 20).await;
    for rank in 1..=25 {
        sent_by_one_gone(&server, rank, 450).await;
        server.ingest.flush_due().await;
        assert_eq!(server.ingest.held(RUN, rank), None);
    }
    let left = server.ingest.buffered_bytes();
    assert_eq!(left, 25 * 450 * 89, "the rows known by their hashes");
    let answer = one_wide_row(&server, 0, 200_000).await;
    assert_eq!(
        answer,
        Ok(10),
        "nothing waits to be stored, {left} bytes of 1 MiB charged"
    );
    let left = server.ingest.buffered_bytes();
    assert!(
        left > 25 * 450 * 89 / 2,
        "{left} bytes left: more was forgotten than the row needed"
    );
    // The ranks that were stored last are known still: their rows sent again are not counted.
    let mut again = open(&server, 25).await;
    again.send(batch(25, 0..450), 4500).await;
    assert_eq!(again.ack().await, Ok(4500));
    assert!(rank_status(&server, 25).get("rows_not_newer").is_none());
}

/// A batch larger than the whole quota is let in when no row waits to be stored, also beside the rows known of a sender
/// gone, of another rank or of its own, and when they were stored while it went (the slow store).
#[tokio::test]
async fn a_batch_larger_than_the_quota_is_let_in_beside_rows_stored_for_a_sender_gone() {
    for (rank, slow) in [(1, false), (0, false), (1, true)] {
        let store = TestStore::new();
        let config = IngestConfig {
            quota_bytes: 1 << 20,
            flush_interval: Duration::ZERO,
            flush_steps: if slow { 1 } else { usize::MAX },
            ..manual()
        };
        let server = serve_ingest(Ingest::new(Storage::new(store.clone(), "".into()), config), None).await;
        store.knobs.delay_ms.store(if slow { 200 } else { 0 }, Ordering::SeqCst);
        sent_by_one_gone(&server, rank, 5).await;
        store.knobs.delay_ms.store(0, Ordering::SeqCst);
        server.ingest.flush_due().await;
        let left = server.ingest.buffered_bytes();
        assert_eq!(left, 5 * 89, "rank {rank}, a slow store: {slow}");
        let answer = one_wide_row(&server, 0, 3 << 19).await;
        assert_eq!(answer, Ok(10), "rank {rank}, a slow store: {slow}");
    }
}

/// A batch the quota refuses all the same takes nothing from what the server knows of rows sent again, neither when
/// the stored rows of senders gone would not make its room nor when a sender's rows still wait to be stored.
#[tokio::test]
async fn a_batch_refused_for_the_quota_forgets_no_row_that_comes_again() {
    const WIDE: usize = 200_000;
    // What the rows waiting and the wide row are charged, by a server with room for both.
    let (waiting, wide) = {
        let server = flushed_by_hand(1 << 30).await;
        sent_by_one_gone(&server, 1, 450).await;
        let waiting = server.ingest.buffered_bytes();
        let mut put = open(&server, 2).await;
        put.send(batch_with(2, [0], &"x".repeat(WIDE)), 10).await;
        until_within("the row held", SLOW_BOUND, || server.ingest.held(RUN, 2).is_some()).await;
        (waiting, server.ingest.buffered_bytes() - waiting - 89)
    };
    for stored in [false, true] {
        // One byte too few beside the rows that wait; far too few beside the rows of another that wait.
        let server = flushed_by_hand(if stored { 2 * wide } else { waiting + wide - 1 }).await;
        sent_by_one_gone(&server, 1, 450).await;
        let mut holder = open(&server, 3).await;
        if stored {
            server.ingest.flush_due().await;
            holder.send(batch_with(3, [0], &"x".repeat(WIDE * 3 / 2)), 10).await;
            until_within("the holder's row", SLOW_BOUND, || server.ingest.held(RUN, 3).is_some()).await;
        }
        let mut put = open(&server, 2).await;
        put.send(batch_with(2, [0], &"x".repeat(WIDE)), 10).await;
        assert_eq!(put.ack().await, Err(Code::ResourceExhausted), "stored: {stored}");
        holder.finish().await;
        let mut again = open(&server, 1).await;
        again.send(batch(1, 0..450), 4500).await;
        assert_eq!(again.finish().await, [4500]);
        let entry = rank_status(&server, 1);
        assert!(entry.get("rows_not_newer").is_none(), "stored: {stored}: {entry}");
    }
}

/// `sent` store questions, each of which the server answers, on a stream whose sender reads no answer, with an
/// HTTP/2 window of 64 KiB, so that few answers are on their way to it; given back once the server reads no more.
async fn questions_unread(server: &TestServer, sent: usize) -> Put {
    let endpoint = Channel::from_shared(server.address.clone()).unwrap();
    let channel = endpoint.initial_stream_window_size(65_535).connect().await.unwrap();
    let put = open_over(channel, RUN, 0, None, schema()).await;
    let question = v3_metadata(RUN, 0, 0, 0, 0).to_string();
    for _ in 0..sent {
        send_empty(&put, question.clone());
    }
    let (mut read, mut since) = (0, std::time::Instant::now());
    while read <= sent as u64 && since.elapsed() < Duration::from_secs(2) {
        let now = server.ingest.messages_received();
        if now > read {
            (read, since) = (now, std::time::Instant::now());
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    put
}

/// The server reads no more of a sender that reads none of its acknowledgements once enough of them wait, and goes on
/// when the sender reads, with every batch answered. Until Dec 22, 2026 it read on and kept an answer for every batch.
#[tokio::test]
async fn a_sender_that_reads_no_acknowledgement_is_read_no_further_until_it_does() {
    const SENT: usize = 6000;
    let server = start_on(TestStore::new(), manual(), None).await;
    let put = questions_unread(&server, SENT).await;
    let read = server.ingest.messages_received() as usize;
    assert!(
        read < SENT / 2,
        "{read} messages read of a sender that reads no answer, an answer kept for each"
    );
    assert_eq!(put.finish().await, vec![0; SENT]);
}

/// A sender that goes on reading none of its acknowledgements is ended with a status that says so, after those that
/// wait, so that its stream does not hold its share of the receive budget for good.
#[tokio::test]
async fn a_sender_that_never_reads_its_acknowledgements_is_ended() {
    const SENT: usize = 6000;
    let server = start_on(TestStore::new(), manual(), None).await;
    let mut put = questions_unread(&server, SENT).await;
    until_within("the stream's end", SLOW_BOUND, || server.ingest.stream_errors() == 1).await;
    let mut answers = 0;
    let ended = loop {
        match put.ack().await {
            Ok(_) => answers += 1,
            Err(code) => break code,
        }
    };
    assert_eq!(ended, Code::ResourceExhausted);
    assert!((1000..SENT / 2).contains(&answers), "{answers} answers");
}

/// Alternate sessions in both families of a full folder batch. While the order write is blocked
/// only the decoded rows and their proof need to be live. The individual parts can wait.
#[tokio::test]
async fn interleaved_folder_rows_wait_for_placement_without_a_copy_per_part() {
    use tensorquill_server::convert::convert_lines;

    const QUOTA: usize = 1 << 20;
    let store = TestStore::new();
    store.knobs.hold_orders.store(true, Ordering::SeqCst);
    let ingest = Ingest::new(
        Storage::new(store.clone(), "".into()),
        IngestConfig {
            quota_bytes: QUOTA,
            ..manual()
        },
    );
    let mut folder = ingest.folder_rows(RUN, 0).unwrap();
    let lines: Vec<_> = (0..500)
        .map(|i| {
            let attempt = i % 2 + 1;
            if i % 4 < 2 {
                json!({"schema_version":1, "run_id":RUN, "rank":0, "attempt":attempt,
                "step":i, "ts":1.0, "grad_norm":1.0})
            } else {
                json!({"schema_version":2, "record":"scalars", "run_id":RUN, "rank":0, "attempt":attempt,
                "step":999, "ts":1.0, "seq":i, "scalars":{"loss":1.25}})
            }
            .to_string()
        })
        .collect();
    let batch = convert_lines(lines.iter().map(String::as_bytes), RUN).unwrap().batch;
    assert_eq!(batch.num_rows(), 500);
    let batch = proved(&batch, 0, 500);
    let meta = v3_metadata(RUN, 0, 0, 500, 500).to_string();

    let before = thread_memory::held();
    let mut put = Box::pin(folder.put(batch, meta.as_bytes()));
    assert!(futures::poll!(&mut put).is_pending());
    assert_eq!(store.knobs.order_puts.load(Ordering::SeqCst), 1);
    let extra = thread_memory::held() - before;
    assert!(extra < QUOTA as isize, "{extra} bytes waiting on placement");
    store.knobs.hold_orders.store(false, Ordering::SeqCst);
    put.await.unwrap();
    assert_eq!(folder.close().await.unwrap(), Some(500));
    assert_eq!(ingest.watchdog_statuses()[RUN]["ranks"][0]["last_step"], 497);
    assert_eq!(ingest.buffered_bytes(), 0);
}
