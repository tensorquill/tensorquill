//! The unit tests of `ingest.rs`, moved out of its inline `mod tests`; they use everything of the parent
//! (`use super::*`).

use super::heartbeat::{kept_stack, MAX_HEARTBEAT_STACK_BYTES};
use super::statuses::status_refresh_due;
use super::*;

#[test]
fn a_heartbeats_stack_is_kept_only_as_an_object_of_a_bounded_size() {
    let stack = serde_json::json!({"threads": []});
    assert_eq!(
        kept_stack(Some(stack.clone()), MAX_HEARTBEAT_STACK_BYTES),
        Some(stack.clone())
    );
    assert_eq!(kept_stack(Some(stack), MAX_HEARTBEAT_STACK_BYTES + 1), None);
    assert_eq!(kept_stack(Some(serde_json::json!("x".repeat(10))), 100), None);
    assert_eq!(kept_stack(None, 100), None);
}

/// RUST-18. One stream-error line per interval; the errors between are counted in the next.
#[test]
fn stream_error_lines_are_held_to_one_per_interval() {
    let t0 = Instant::now();
    let mut log = ErrorLog::default();
    assert_eq!(log.due(t0), Some(0));
    assert_eq!(log.due(t0 + Duration::from_secs(1)), None);
    assert_eq!(log.due(t0 + Duration::from_secs(9)), None);
    assert_eq!(log.due(t0 + STREAM_ERROR_LOG_INTERVAL), Some(2));
    assert_eq!(log.due(t0 + STREAM_ERROR_LOG_INTERVAL * 3), Some(0));
}

#[test]
fn status_refresh_due_absorbs_tick_jitter_without_short_circuiting_tests() {
    let thirty = Duration::from_secs(30);
    assert!(!status_refresh_due(Duration::from_secs(20), thirty));
    assert!(status_refresh_due(Duration::from_millis(29_999), thirty));
    assert!(status_refresh_due(thirty, thirty));

    let short = Duration::from_millis(150);
    assert!(!status_refresh_due(Duration::from_millis(10), short));
    assert!(status_refresh_due(Duration::from_millis(140), short));
    assert!(status_refresh_due(Duration::from_millis(200), short));
}
/// Note 7c of the review of Dec 6, 2026: the folder reader drops its rows at a typed refusal and keeps their pending
/// batches for the next rows (`folder/follow.rs`, `put`), whose acknowledgement covers every row then held for the
/// rank. Had a panic's reset of the rank's buffer dropped rows the first rows put and left unstored, the next rows'
/// acknowledgement would save the offset past them (the first rows would have been told, at their next put,
/// `after_a_fault`, but the reader no longer has them). Every typed refusal of the row path stores what the rank
/// holds before it is answered (`confirm_refusal` for one naming a column, `accept` for one naming none, since Dec
/// 7, 2026), so the pending batches carried over are of stored rows and a reset after the refusal drops none of them.
/// Here the refusal names no column (a negative step): before Dec 7 it stored nothing first, and steps 0 to 2 were
/// lost under the next rows' acknowledgement of 70. Left: a refusal whose flush fails (a store error) leaves the rows
/// held, and the reader's carry-over is then still exposed to a reset.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rows_held_before_a_typed_refusal_are_stored_so_a_reset_after_it_loses_none() {
    use super::injected::{self, Point};
    use super::test_support::{proved, schema, stored_steps, v3_metadata};
    let run = "review-7c-reset";
    let rows_of = |steps: std::ops::Range<i64>| {
        let text: String = steps
            .clone()
            .map(|step| {
                let row = serde_json::json!({"schema_version": 2, "run_id": run, "rank": 0, "attempt": 1,
                                                 "step": step, "ts": step as f64, "grad_norm": 1.0});
                format!("{row}\n")
            })
            .collect();
        let mut reader = arrow::json::ReaderBuilder::new(schema())
            .with_batch_size(steps.clone().count())
            .build(std::io::Cursor::new(text))
            .unwrap();
        reader.next().unwrap().unwrap()
    };
    let put = |steps: std::ops::Range<i64>, start: i64, end: i64| {
        let rows = rows_of(steps.clone());
        let metadata = v3_metadata(run, 0, start, end, rows.num_rows())
            .to_string()
            .into_bytes();
        (proved(&rows, start, end), metadata)
    };
    let dir = tempfile::tempdir().unwrap();
    let store = Arc::new(object_store::local::LocalFileSystem::new_with_prefix(dir.path()).unwrap());
    let config = IngestConfig {
        flush_steps: 1000,
        flush_interval: Duration::from_secs(3600),
        ..IngestConfig::default()
    };
    let ingest = Ingest::new(crate::storage::Storage::new(store, "".into()), config);
    let mut first = ingest.folder_rows(run, 0).unwrap();
    let (batch, metadata) = put(0..3, 0, 30);
    first.put(batch, &metadata).await.unwrap();
    let (batch, metadata) = put(-1..1, 30, 50);
    let refused = first.put(batch, &metadata).await.unwrap_err();
    assert_eq!(refused.code(), tonic::Code::InvalidArgument, "{refused:?}");
    drop(first);
    injected::arm(run, Point::Accept);
    let panicked = {
        let ingest = ingest.clone();
        let (batch, metadata) = put(3..5, 50, 70);
        tokio::spawn(async move { ingest.folder_rows(run, 0).unwrap().put(batch, &metadata).await })
    };
    assert!(panicked.await.unwrap_err().is_panic());
    let mut next = ingest.folder_rows(run, 0).unwrap();
    let (batch, metadata) = put(3..5, 50, 70);
    next.put(batch, &metadata).await.unwrap();
    assert_eq!(next.flush().await.unwrap(), Some(70));
    assert_eq!(stored_steps(dir.path(), run), vec![0, 1, 2, 3, 4]);
}

/// Every Arrow type, in a column of its own and inside a list, a struct and a map, is refused by
/// `drop_unstorable_rows` exactly when `parquet`'s writer cannot write it, by an error or by a panic: a type it cannot
/// write would be kept and never stored, and a type it can write is a sender's to send. A change of `parquet` that
/// moves the line fails here.
#[test]
fn a_column_is_refused_exactly_when_parquet_cannot_write_its_type() {
    use arrow::array::{make_array, new_null_array, ArrayRef, FixedSizeListArray, ListArray, MapArray, StructArray};
    use arrow::buffer::OffsetBuffer;
    use arrow::datatypes::{Field, Fields, IntervalUnit, Schema, TimeUnit, UnionFields, UnionMode};

    /// One row of `of`, not null: a nested type's with one child value each.
    fn value(of: &DataType) -> ArrayRef {
        match of {
            DataType::Struct(fields) if fields.is_empty() => Arc::new(StructArray::new_empty_fields(1, None)),
            DataType::Struct(fields) => {
                let columns = fields.iter().map(|field| value(field.data_type())).collect();
                Arc::new(StructArray::new(fields.clone(), columns, None))
            }
            DataType::List(item) => Arc::new(ListArray::new(
                item.clone(),
                OffsetBuffer::from_lengths([1]),
                value(item.data_type()),
                None,
            )),
            DataType::FixedSizeList(item, 1) => {
                Arc::new(FixedSizeListArray::new(item.clone(), 1, value(item.data_type()), None))
            }
            DataType::Map(entries, sorted) => {
                let held = value(entries.data_type());
                let held = held.as_any().downcast_ref::<StructArray>().unwrap().clone();
                Arc::new(MapArray::new(
                    entries.clone(),
                    OffsetBuffer::from_lengths([1]),
                    held,
                    None,
                    *sorted,
                ))
            }
            // A union has no null buffer, and a null array is only null.
            DataType::Union(..) | DataType::Null => new_null_array(of, 1),
            _ => {
                let null = new_null_array(of, 1).to_data().into_builder().nulls(None);
                make_array(null.build().unwrap())
            }
        }
    }

    let field = |name: &str, of: &DataType| Arc::new(Field::new(name, of.clone(), true));
    let nothing = DataType::Struct(Fields::empty());
    let mut leaves = vec![
        DataType::Null,
        DataType::Boolean,
        DataType::Int8,
        DataType::Int16,
        DataType::Int32,
        DataType::Int64,
        DataType::UInt8,
        DataType::UInt16,
        DataType::UInt32,
        DataType::UInt64,
        DataType::Float16,
        DataType::Float32,
        DataType::Float64,
        DataType::Date32,
        DataType::Date64,
        DataType::Time32(TimeUnit::Second),
        DataType::Time32(TimeUnit::Millisecond),
        DataType::Time64(TimeUnit::Microsecond),
        DataType::Time64(TimeUnit::Nanosecond),
        DataType::Interval(IntervalUnit::YearMonth),
        DataType::Interval(IntervalUnit::DayTime),
        DataType::Interval(IntervalUnit::MonthDayNano),
        DataType::Binary,
        DataType::LargeBinary,
        DataType::BinaryView,
        DataType::FixedSizeBinary(0),
        DataType::FixedSizeBinary(3),
        DataType::Utf8,
        DataType::LargeUtf8,
        DataType::Utf8View,
        DataType::Decimal32(9, 2),
        DataType::Decimal64(18, 0),
        DataType::Decimal128(10, 2),
        DataType::Decimal128(38, 10),
        DataType::Decimal128(10, -2),
        DataType::Decimal256(76, 10),
        nothing,
        DataType::Union(
            UnionFields::try_new([0], [Field::new("i", DataType::Int64, true)]).unwrap(),
            UnionMode::Dense,
        ),
    ];
    for unit in [
        TimeUnit::Second,
        TimeUnit::Millisecond,
        TimeUnit::Microsecond,
        TimeUnit::Nanosecond,
    ] {
        leaves.push(DataType::Timestamp(unit, None));
        leaves.push(DataType::Timestamp(unit, Some("UTC".into())));
        leaves.push(DataType::Duration(unit));
    }
    let mut types = leaves.clone();
    for leaf in &leaves {
        types.push(DataType::List(field("item", leaf)));
        types.push(DataType::FixedSizeList(field("item", leaf), 1));
        types.push(DataType::Struct(Fields::from(vec![field("inner", leaf)])));
        let entries = Fields::from(vec![
            Arc::new(Field::new("key", DataType::Utf8, false)),
            field("value", leaf),
        ]);
        let entries = Field::new("entries", DataType::Struct(entries), false);
        types.push(DataType::Map(Arc::new(entries), false));
    }

    let row = serde_json::json!({"schema_version": 2, "run_id": "r", "rank": 0, "attempt": 1, "step": 1,
                                 "ts": 1.0, "grad_norm": 1.0, "record_version": 1});
    let keys = arrow::json::ReaderBuilder::new(super::test_support::schema())
        .build(std::io::Cursor::new(row.to_string()))
        .unwrap()
        .next()
        .unwrap()
        .unwrap();
    let (mut wrong, mut refused) = (Vec::new(), 0);
    for of in types {
        let column = value(&of);
        let schema = Arc::new(Schema::new(vec![field("x", &of)]));
        let alone = RecordBatch::try_new(schema.clone(), vec![column.clone()]).unwrap();
        let written = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut writer = parquet::arrow::ArrowWriter::try_new(Vec::new(), schema, None)?;
            writer.write(&alone)?;
            writer.close()
        }));
        let writable = matches!(written, Ok(Ok(_)));
        let mut fields = keys.schema().fields().to_vec();
        fields.push(field("x", &of));
        let mut columns = keys.columns().to_vec();
        columns.push(column);
        let batch = RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).unwrap();
        let taken = match drop_unstorable_rows(batch) {
            Ok(_) => true,
            Err(why) => {
                assert_eq!(why.status.code(), tonic::Code::InvalidArgument, "{of}");
                assert!(why.status.message().contains("column `x`"), "{of}: {:?}", why.status);
                refused += 1;
                false
            }
        };
        if taken != writable {
            wrong.push(format!("{of} (written: {writable}, taken: {taken})"));
        }
    }
    assert_eq!(wrong, Vec::<String>::new());
    assert!(refused > 0, "no type was refused");
}

/// Of the sources a rank's streams were told offsets of, those told last are kept, each with the highest it was told.
#[test]
fn the_source_told_longest_ago_is_forgotten_first() {
    let mut buffer = RankBuffer::default();
    for source in 0..SOURCES_KEPT {
        buffer.note_told(&source.to_string(), 10);
    }
    buffer.note_told("0", 5);
    buffer.note_told("another", 1);
    let told = &buffer.told_by_source;
    assert_eq!(told.len(), SOURCES_KEPT);
    assert_eq!(told[0], ("2".to_string(), 10));
    assert_eq!(told[SOURCES_KEPT - 2], ("0".to_string(), 10));
    assert_eq!(told[SOURCES_KEPT - 1], ("another".to_string(), 1));
}

#[tokio::test]
async fn manifest_publication_follows_acceptance_even_if_a_sender_is_paused_after_ack() {
    use super::test_support::{proved, schema, v3_metadata};
    use serde_json::json;
    let store = Arc::new(object_store::memory::InMemory::new());
    let storage = crate::storage::Storage::new(store, "".into());
    let ingest = Ingest::new(
        storage.clone(),
        IngestConfig {
            flush_steps: 1,
            ..Default::default()
        },
    );
    let key: Key = ("race".into(), 0);
    let (responses, mut replies) = tokio::sync::mpsc::unbounded_channel();
    let send = async |id: u64, after_accept| {
        let ack = AckSender {
            id,
            responses: responses.clone(),
            keepalive: Arc::default(),
            tally: Arc::new(StreamTally {
                accepted: (-1).into(),
                ..Default::default()
            }),
            idle_release: false,
        };
        let mut source = StreamSource {
            after_accept,
            ..Default::default()
        };
        let row = json!({"schema_version":2,"run_id":"race","rank":0,"attempt":id,"step":0,"ts":1.0,"grad_norm":1.0});
        let mut rows = arrow::json::ReaderBuilder::new(schema())
            .build(std::io::Cursor::new(format!("{row}\n")))
            .unwrap();
        let batch = proved(&rows.next().unwrap().unwrap(), 0, 10);
        let mut meta = v3_metadata("race", 0, 0, 10, 1);
        meta["sender_attempt"] = json!(id);
        meta["run_manifest"] = json!({"run_id":"race","hardware":{"device_count":id}});
        ingest
            .take_batch(&key, Some(id), &mut source, batch, meta.to_string().as_bytes(), &ack)
            .await
            .unwrap();
    };
    send(7, None).await;
    replies.recv().await.unwrap().unwrap();
    let (resume, paused) = tokio::sync::oneshot::channel();
    let second = send(2, Some(paused));
    let third = send(5, None);
    tokio::pin!(second, third);
    // Suspend the second stream where another runtime worker could take the third batch.
    tokio::time::timeout(Duration::from_secs(10), async {
        tokio::select! {
            _ = &mut second => panic!("the second stream was not paused"),
            reply = replies.recv() => {reply.unwrap().unwrap();}
        }
        let finished = tokio::select! {
            _ = &mut third => true,
            reply = replies.recv() => {reply.unwrap().unwrap(); false}
        };
        resume.send(()).unwrap();
        second.await;
        if !finished {
            third.await;
        }
    })
    .await
    .expect("row acknowledgements must not wait for setup publication");
    let raw = storage
        .read_manifest_text("race", MANIFEST_MAX_BYTES)
        .await
        .unwrap()
        .unwrap();
    let saved: serde_json::Value = serde_json::from_slice(&raw).unwrap();
    assert_eq!(saved["hardware"]["device_count"], 5);
    assert_eq!(
        saved["earlier_attempts"],
        json!([{"hardware":{"device_count":7}},{"hardware":{"device_count":2}}])
    );
}
