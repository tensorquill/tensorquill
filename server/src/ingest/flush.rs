//! Storing what a rank's buffer holds and acknowledging it: a rank's rows as one part, then its scalar-only rows as one
//! `scalars-*` object, then the ledger's entry, and only then the acknowledgement ([`Ingest::flush`],
//! `Ingest::flush_scalars`); the timed flush of every buffer that has waited `flush_interval` ([`Ingest::flush_due`],
//! [`Ingest::spawn_flusher`]); and the end of serving, which refuses new batches and stores everything held
//! ([`Ingest::shutdown`], [`Ingest::stop`]). It may use the parent's types and methods (the proof's
//! among them: `append_ledgers`) and the store's.

use std::collections::HashMap;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use futures::{FutureExt, StreamExt};
use tonic::Status;

use super::{behind, put_result, reported, ErrorLog, Ingest, Key, RankBuffer, ScalarBuffer, FLUSH_CONCURRENCY};
use crate::lock::locked;
use crate::storage::ObjectFamily;

impl Ingest {
    /// Stores what the buffer holds as one part, then acknowledges the offset it covers.
    /// On a store error the rows stay buffered and a later flush tries again. A stream owed offsets of several files is
    /// told them in the order it sent them and stays with the last alone; one that ended owed them goes here, as
    /// `detach` takes only the first.
    pub(super) async fn flush(&self, key: &Key, buffer: &mut RankBuffer) -> Result<(), Status> {
        if !buffer.batches.is_empty() {
            let history = self.config.judge_intake && self.watchdog.owner(key) != Some(buffer.attempt);
            if history {
                locked(&self.stored).entry(key.clone()).or_default().history_write(true);
            }
            let created = self
                .storage
                .create_part(
                    &key.0,
                    key.1,
                    buffer.attempt,
                    &buffer.batches,
                    buffer.min_step,
                    buffer.max_step,
                )
                .await;
            if history {
                locked(&self.stored)
                    .entry(key.clone())
                    .or_default()
                    .history_write(false);
            }
            let created = match created {
                Ok(created) => created,
                Err(error) => {
                    buffer.sealed = true;
                    return Err(Status::unavailable(format!("cannot write to the store: {error}")));
                }
            };
            buffer.sealed = false;
            let kept = self
                .object_created(
                    key,
                    buffer.attempt,
                    ObjectFamily::Part,
                    &created,
                    (buffer.min_step, buffer.max_step),
                    &buffer.batches,
                    &mut buffer.buffered,
                    &mut buffer.proofs,
                )
                .await;
            let kept = match kept {
                Ok(kept) => kept,
                Err(status) => {
                    buffer.sealed = true;
                    return Err(status);
                }
            };
            if kept {
                let part = (buffer.attempt, buffer.max_step);
                let owner = self.watchdog.owner(key);
                let report = locked(&self.reports).get(key).map(reported);
                let mut stored = locked(&self.stored);
                let entry = stored.entry(key.clone()).or_default();
                let newest = entry.newest.get_or_insert(part);
                if newest.0 == part.0 {
                    newest.1 = newest.1.max(part.1);
                } else if owner == Some(part.0) {
                    *newest = part;
                }
                if entry.behind_since.is_none() && report.is_none_or(|report| behind(report, *newest)) {
                    entry.behind_since = Some(Instant::now());
                }
            }
            let late = std::mem::take(&mut buffer.late_steps).len() as u64;
            self.watchdog.late_confirmed(key, late, Instant::now());
            buffer.bytes.release();
            #[cfg(test)]
            super::injected::here(&key.0, super::injected::Point::Released);
            buffer.batches = Vec::new();
            buffer.rows = 0;
            buffer.since = None;
            buffer.note_held();
        }
        self.flush_scalars(key, buffer).await?;
        self.append_ledgers(key, &mut buffer.proofs, &mut buffer.since).await?;
        let owed = std::mem::take(&mut buffer.owed);
        let last_at: HashMap<_, _> = owed
            .iter()
            .enumerate()
            .map(|(at, stream)| (stream.ack.id, at))
            .collect();
        let idle = buffer.batches.is_empty() && buffer.scalars.batches.is_empty();
        let mut told = false;
        for (at, mut stream) in owed.into_iter().enumerate() {
            let last = last_at[&stream.ack.id] == at;
            if let Some(offset) = stream.offset.take() {
                told = true;
                let mut reply = self.acknowledgement(offset);
                buffer.proofs.acknowledged(stream.ack.id, &mut reply);
                if stream.ack.acknowledge(offset, put_result(&reply)) {
                    if last {
                        stream.ack.tally.told.fetch_max(offset, Ordering::SeqCst);
                    } else if let Some(source) = &stream.source {
                        buffer.note_told(&stream.ack.left(source), offset);
                    }
                    buffer
                        .proofs
                        .acknowledged_up_to(stream.ack.id, stream.source.as_deref(), offset);
                    buffer.proofs.reconcile_unacknowledged(&self.used);
                }
                if let Some(source) = &stream.source {
                    buffer.note_told(source, offset);
                }
            }
            let ended = stream.ack.responses.is_closed();
            if last && !ended && !(stream.ack.idle_release && idle) {
                buffer.owed.push(stream);
            }
        }
        if told {
            buffer.proofs.acknowledgements_sent();
        }
        self.note_gone(key, buffer);
        Ok(())
    }

    pub(super) async fn flush_key(&self, key: &Key) -> Result<(), Status> {
        let buffer = self.buffer(key);
        let mut buffer = self.hold(&buffer).await;
        self.flush(key, &mut buffer).await
    }

    /// Stores the rank's buffered scalar-only rows as one `scalars-*` object (section 4.5), after its
    /// step part. On a store error the rows stay buffered and the buffer takes no new scalar row
    /// until a write of them succeeds (`ScalarBuffer::sealed`); the timed flush tries again after
    /// `flush_interval`.
    async fn flush_scalars(&self, key: &Key, buffer: &mut RankBuffer) -> Result<(), Status> {
        if buffer.scalars.batches.is_empty() {
            return Ok(());
        }
        let scalars = &buffer.scalars;
        let created = self
            .storage
            .create_scalars(
                &key.0,
                key.1,
                scalars.attempt,
                &scalars.batches,
                scalars.first_seq,
                scalars.last_seq,
            )
            .await;
        let created = match created {
            Ok(created) => created,
            Err(error) => {
                buffer.scalars.sealed = true;
                buffer.since.get_or_insert_with(Instant::now);
                return Err(Status::unavailable(format!(
                    "cannot write the scalar rows to the store: {error}"
                )));
            }
        };
        let range = (buffer.scalars.first_seq, buffer.scalars.last_seq);
        let attempt = buffer.scalars.attempt;
        let RankBuffer { scalars, proofs, .. } = &mut *buffer;
        if let Err(status) = self
            .object_created(
                key,
                attempt,
                ObjectFamily::Scalars,
                &created,
                range,
                &scalars.batches,
                &mut scalars.buffered,
                proofs,
            )
            .await
        {
            buffer.scalars.sealed = true;
            buffer.since.get_or_insert_with(Instant::now);
            return Err(status);
        }
        buffer.scalars.bytes.release();
        let attempt = buffer.scalars.attempt;
        buffer.scalars = ScalarBuffer {
            attempt,
            ..ScalarBuffer::default()
        };
        Ok(())
    }

    /// Writes every buffer whose oldest row has waited `flush_interval`. Ranks are written
    /// concurrently (up to `FLUSH_CONCURRENCY`): on an object store each write is a round
    /// trip, and 64 of them one after another would take longer than the interval.
    ///
    /// A buffer that could not be written is tried again at every call, a tenth of the interval later, and is said on
    /// stderr once in `STREAM_ERROR_LOG_INTERVAL` a rank, with the failures held back since (`said`, the flusher's).
    pub async fn flush_due(&self) {
        self.flush_round(&Mutex::default()).await;
    }

    async fn flush_round(&self, said: &Mutex<HashMap<Key, ErrorLog>>) {
        locked(said).retain(|key, _| locked(&self.buffers).contains_key(key));
        futures::stream::iter(self.all_buffers())
            .for_each_concurrent(FLUSH_CONCURRENCY, |(key, buffer)| async move {
                let flushed = flushed_alone(&key, async {
                    let mut buffer = self.hold(&buffer).await;
                    let due = buffer
                        .since
                        .is_some_and(|since| since.elapsed() >= self.config.flush_interval);
                    if *self.stopping.borrow() || !due {
                        return Ok(());
                    }
                    self.flush(&key, &mut buffer).await
                });
                let Err(status) = flushed.await else { return };
                let Some(held) = locked(said).entry(key.clone()).or_default().due(Instant::now()) else {
                    return;
                };
                let held = match held {
                    0 => String::new(),
                    held => format!("; {held} more failures of this rank since the last line"),
                };
                crate::say_err!(
                    "tensorquill-server: {} rank {}: {}{held}",
                    key.0,
                    key.1,
                    status.message()
                );
            })
            .await;
    }

    /// Runs `flush_due`'s round until `stop`, which lets a round in progress finish.
    pub fn spawn_flusher(self: &Arc<Self>) -> tokio::task::JoinHandle<()> {
        let ingest = self.clone();
        let mut stopping = self.stopping.subscribe();
        let period = (self.config.flush_interval / 10).clamp(Duration::from_millis(10), Duration::from_secs(1));
        tokio::spawn(async move {
            let said = Mutex::default();
            let mut ticker = tokio::time::interval(period);
            loop {
                tokio::select! {
                    biased;
                    _ = stopping.wait_for(|stop| *stop) => return,
                    _ = ticker.tick() => {}
                }
                ingest.flush_round(&said).await;
            }
        })
    }

    /// Refuses new batches and writes everything buffered. Called on `SIGTERM`, by `stop`. Ranks are
    /// written concurrently, so the time taken does not grow with the number of ranks; with
    /// a failing store it is bounded by the store's retry time, not multiplied by the ranks.
    pub async fn shutdown(&self) -> Result<(), Status> {
        self.closed.store(true, Ordering::SeqCst);
        let results: Vec<Result<(), Status>> = futures::stream::iter(self.all_buffers())
            .map(|(key, buffer)| async move {
                let flushed = flushed_alone(&key, async {
                    let mut buffer = self.hold(&buffer).await;
                    self.flush(&key, &mut buffer).await
                });
                flushed.await
            })
            .buffer_unordered(FLUSH_CONCURRENCY)
            .collect()
            .await;
        results.into_iter().collect::<Result<Vec<_>, _>>().map(|_| ())
    }

    /// The end of serving, on `SIGTERM`, in the order that leaves the store consistent. No batch
    /// is taken from here on. A judge's call in progress ends first, and those after it are refused.
    /// The timed flush and the status writer (`tasks`, from `spawn_flusher` and `spawn_watchdog`)
    /// finish the round they are in and end. Then every buffer is written (`shutdown`), and only then
    /// is each run's status written to say the server stopped, so the last `watchdog.json` comes after
    /// the last part. The status is written even when a buffer could not be, and that error is returned
    /// after it; with the file off (`watchdog_interval` zero) none is written.
    pub async fn stop(&self, tasks: impl IntoIterator<Item = tokio::task::JoinHandle<()>>) -> Result<(), Status> {
        self.closed.store(true, Ordering::SeqCst);
        self.stopping.send_replace(true);
        drop(self.intake_lock.lock().await);
        for task in tasks {
            let _ = task.await;
        }
        let flushed = self.shutdown().await;
        if !self.config.watchdog_interval.is_zero() {
            self.write_watchdog_stopped().await;
        }
        flushed
    }
}

/// Runs `flush`, one rank's part of a round over every rank, so that a panic in it ends that rank's flush and not the
/// round (or the flusher's task, which nothing starts again). The rank is left as a panic in one of its streams leaves
/// it: `HeldBuffer` drops what it held, its streams are ended at their next batch, and their senders send again.
async fn flushed_alone(key: &Key, flush: impl std::future::Future<Output = Result<(), Status>>) -> Result<(), Status> {
    let flushed = std::panic::AssertUnwindSafe(flush).catch_unwind().await;
    flushed.unwrap_or_else(|_| {
        Err(Status::internal(format!(
            "storing the rows of {} rank {} failed by a fault of the server (a panic): what it held of the rank is \
             dropped and is sent again by its sender",
            key.0, key.1
        )))
    })
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use object_store::local::LocalFileSystem;
    use serde_json::json;

    use super::super::test_support::{proved, schema, v3_metadata};
    use super::super::{batch_metadata, AckSender, IngestConfig, StreamTally, NEXT_ACK};
    use super::*;
    use crate::storage::Storage;

    /// An offset left owed to a stream that is gone would hold its run from being let go of for the server's life.
    #[tokio::test]
    async fn a_stream_that_ended_owed_of_two_files_is_owed_nothing_after_the_next_flush() {
        let root = tempfile::tempdir().unwrap();
        let store = Arc::new(LocalFileSystem::new_with_prefix(root.path()).unwrap());
        let config = IngestConfig {
            flush_steps: 1000,
            flush_interval: Duration::from_secs(3600),
            ..IngestConfig::default()
        };
        let ingest = Ingest::new(Storage::new(store, "".into()), config);
        let key: Key = ("r".into(), 0);
        let (responses, replies) = tokio::sync::mpsc::unbounded_channel();
        let ack = AckSender {
            id: NEXT_ACK.fetch_add(1, Ordering::SeqCst),
            responses,
            keepalive: Arc::default(),
            tally: Arc::new(StreamTally {
                told: (-1).into(),
                claimed: (-1).into(),
                accepted: (-1).into(),
                ..StreamTally::default()
            }),
            idle_release: false,
        };
        for (step, source) in [(0, "a"), (1, "b")] {
            let row = json!({"schema_version": 2, "run_id": "r", "rank": 0, "attempt": 1, "step": step, "ts": 1.0,
                             "grad_norm": 1.0, "record_version": 1});
            let mut reader = arrow::json::ReaderBuilder::new(schema())
                .build(Cursor::new(format!("{row}\n")))
                .unwrap();
            let rows = proved(&reader.next().unwrap().unwrap(), 0, 10);
            let mut metadata = v3_metadata("r", 0, 0, 10, 1);
            metadata["source_id"] = json!(source.repeat(64));
            let text = metadata.to_string();
            let metadata = batch_metadata(&key, text.as_bytes()).unwrap();
            ingest.accept(&key, rows, &metadata, &ack, None).await.unwrap();
        }
        assert_eq!(ingest.buffer(&key).lock().await.owed.len(), 2, "one a file");
        ingest.detach(&key, &ack).await;
        drop(replies);
        ingest.flush_key(&key).await.unwrap();
        assert!(ingest.buffer(&key).lock().await.owed.is_empty());
    }
}
