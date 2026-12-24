//! One `DoPut` stream of a rank, from its first message to its end line: the stream's task ([`Ingest::run_stream`]),
//! which reads one message ahead of the batch it takes ([`Ingest::take_batch`], a keep-alive read ahead answered at once,
//! `Ingest::keepalive_ahead`, `Ingest::answer_keepalive`), stores the run's manifest (`Ingest::store_manifest`), and at
//! its end stops acknowledging on it (`Ingest::detach`), tells the watchdog how it ended (`Ingest::stream_ended`,
//! `Ingest::reconcile_streams`) and writes its line on stderr (`Ingest::stream_closed`). Taking a batch's rows is
//! [`accept`](super::accept)'s; this module may use the parent's types and methods, the decoder
//! ([`decode`](super::decode)), the batch's metadata ([`metadata`](super::metadata)) and the proof's.

use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use arrow::record_batch::RecordBatch;
use arrow_flight::decode::{DecodedFlightData, DecodedPayload};
use arrow_flight::FlightData;
use bytes::Bytes;
use futures::StreamExt;
use tonic::{Status, Streaming};

#[cfg(test)]
use super::injected;
use super::{
    after_a_fault, batch_metadata, check_unique_fields, end_keys, keepalive_of, parse_descriptor, proving, put_result,
    AckSender, Comeback, Decoder, InHand, Ingest, Key, ManifestCache, ManifestReceipt, OpenStream, Reservation,
    StreamSource, StreamTally, MANIFEST_MAX_BYTES,
};
use crate::lock::locked;
use crate::proof::sha256;
use crate::watchdog::{RankEnd, StreamClose};

/// Gives back what the quota still holds for the batch in hand ([`InHand`]) when its take ends, however it ends.
struct TakenWhole<'a>(&'a StreamTally);

impl Drop for TakenWhole<'_> {
    fn drop(&mut self) {
        *locked(&self.0.in_hand) = InHand::default();
    }
}

/// The most acknowledgements that wait on a stream's response before nothing more of the stream is read, and how long
/// they may all wait before the stream is ended: it holds its last message's share of the receive budget meanwhile.
const UNTAKEN_MOST: usize = 1024;
const UNTAKEN_WAIT: Duration = Duration::from_secs(10);

/// Waits while [`UNTAKEN_MOST`] acknowledgements of the stream wait to be sent: its sender reads none, so HTTP/2's
/// window for them is full. An error when it takes none of them in [`UNTAKEN_WAIT`]. Until Dec 22, 2026 the stream was
/// read on and an answer kept for every batch, 100,000 for as many store questions.
async fn acknowledgements_taken(ack: &AckSender) -> Result<(), Status> {
    let tally = &ack.tally;
    let room = async {
        while tally.untaken.load(Ordering::SeqCst) >= UNTAKEN_MOST {
            tally.taken.notified().await;
        }
    };
    tokio::select! {
        biased;
        () = room => Ok(()),
        () = ack.responses.closed() => Ok(()),
        () = tokio::time::sleep(UNTAKEN_WAIT) => Err(Status::resource_exhausted(format!(
            "{UNTAKEN_MOST} acknowledgements wait to be sent and the sender took none in {} s: read them while sending; \
             what they cover is stored, and what follows is to be sent again",
            UNTAKEN_WAIT.as_secs()
        ))),
    }
}

impl Ingest {
    /// A `DoPut` stream ended, with `status` (`None`: cleanly, once the request had ended). One line
    /// on stderr per ended stream (lane AD2; until Nov 21, 2026 only a stream that ended in an error
    /// had one, at most one per `STREAM_ERROR_LOG_INTERVAL` across the server, and the three runs in the
    /// plan whose streams ended with an h2 error were left with no cause): the run, the rank, the gRPC
    /// code and message, the cause the transport gave, the batches, rows and bytes received, the
    /// last offset acknowledged on the stream, whether the request had ended first (a half-close,
    /// or a reset hyper reads as one: a call whose deadline passed reads so, and is passed to the
    /// watchdog as a clean end, as before), whether the response was open when the line was
    /// written (the state seen then and no more: after a reset the transport closes the response
    /// on its own task, so such a call is written either way), and how long the stream was open. A rank's clean ends get at most one
    /// line per `STREAM_ERROR_LOG_INTERVAL`, and its errors, apart, as many; the ones held back are
    /// counted in the next. A stream that never named its rank shares one limit with every other.
    /// The message of a refused request is cut at its first `: `, after which a decoder's or JSON
    /// parser's words can quote the bytes the sender sent (RUST-18), and has no cause. An error is
    /// also counted in `stream_errors`.
    pub(super) fn stream_closed(
        &self,
        key: Option<&Key>,
        status: Option<&Status>,
        tally: &StreamTally,
        open: Duration,
        response_open: bool,
    ) {
        if status.is_some() {
            self.stream_errors.fetch_add(1, Ordering::SeqCst);
        }
        let now = Instant::now();
        let due = match key {
            Some(key) => locked(&self.end_log)
                .entry((key.clone(), status.is_some()))
                .or_default()
                .due(now),
            None => locked(&self.error_log).due(now),
        };
        let Some(held) = due else {
            return;
        };
        let stream = key.map_or_else(
            || "a stream that named no run".to_string(),
            |(run_id, rank)| format!("the stream of {run_id} rank {rank}"),
        );
        let how = match status {
            None => "ended (code Ok)".to_string(),
            Some(status) => {
                let message = status.message();
                let refused = status.code() == tonic::Code::InvalidArgument;
                let message = if refused {
                    message.split(": ").next().unwrap_or_default()
                } else {
                    message
                };
                let message: String = message.chars().take(200).collect();
                let mut causes: Vec<String> = Vec::new();
                let mut source = std::error::Error::source(status);
                while let (false, Some(error)) = (refused, source) {
                    let words = error.to_string();
                    if !words.contains(status.message()) && !causes.contains(&words) {
                        causes.push(words);
                    }
                    source = error.source();
                }
                let cause: String = causes.join(": ").chars().take(300).collect();
                let cause = if cause.is_empty() {
                    String::new()
                } else {
                    format!(" (cause: {cause})")
                };
                format!("ended in an error (code {:?}): {message}{cause}", status.code())
            }
        };
        let acknowledged = match tally.acknowledged.load(Ordering::SeqCst) {
            offset if offset >= 0 => format!("acknowledged to offset {offset}"),
            _ => "nothing acknowledged".to_string(),
        };
        let held = match (held, status.is_some()) {
            (0, _) => String::new(),
            (held, true) => format!("; {held} more stream errors of this rank since the last line"),
            (held, false) => format!("; {held} more clean ends of this rank since the last line"),
        };
        crate::say_err!(
            "tensorquill-server: {stream} {how}; received {} batches, {} rows, {} bytes; {acknowledged}; the request {} ended first; the response was {}; open {:.1} s{held}",
            tally.batches.load(Ordering::SeqCst),
            tally.rows.load(Ordering::SeqCst),
            tally.bytes.load(Ordering::SeqCst),
            if tally.half_closed.load(Ordering::SeqCst) { "had" } else { "had not" },
            if response_open { "open" } else { "closed" },
            open.as_secs_f64(),
        );
    }

    /// Stops acknowledging on a stream that has ended, which also lets its response end. The
    /// offset it was owed goes with it: the next stream is told only its own (L4).
    pub(super) async fn detach(&self, key: &Key, ack: &AckSender) {
        let buffer = self.buffer(key);
        let mut buffer = self.hold(&buffer).await;
        if let Some(at) = buffer.owed.iter().position(|owed| owed.ack.same_channel(ack)) {
            buffer.owed.remove(at);
        }
        proving::forget(&mut buffer, ack.id);
        if buffer.batches.is_empty() && buffer.scalars.batches.is_empty() {
            self.note_gone(key, &mut buffer);
        }
    }

    pub(super) async fn run_stream(
        &self,
        mut stream: Streaming<FlightData>,
        key: &mut Option<Key>,
        stream_id: u64,
        ack: &AckSender,
    ) -> Result<StreamClose, Status> {
        let mut decoder = Decoder::new();
        let mut source = StreamSource::default();
        let mut _reservation = None;
        let (mut declared, mut rank_end) = (false, None);
        let tally = &ack.tally;
        let mut queued: Option<Result<DecodedFlightData, Status>> = None;
        let mut queued_charge = Reservation::default();
        let mut ended = false;
        loop {
            if !ended {
                acknowledgements_taken(ack).await?;
            }
            let message = match queued.take() {
                Some(message) => {
                    queued_charge.release();
                    message?
                }
                None if ended => break,
                None => {
                    let Some(data) = stream.next().await else { break };
                    self.messages.fetch_add(1, Ordering::SeqCst);
                    let message = decoder.decode(data?)?;
                    let inner = &message.inner;
                    let bytes = inner.data_header.len() + inner.data_body.len() + inner.app_metadata.len();
                    tally.bytes.fetch_add(bytes as u64, Ordering::SeqCst);
                    message
                }
            };
            if key.is_none() {
                if let Some(descriptor) = &message.inner.flight_descriptor {
                    let parsed = parse_descriptor(descriptor)?;
                    // Without status writes, a stream alone leaves no run to restore.
                    let _pinned = if self.config.watchdog_interval.is_zero() {
                        _reservation = self
                            .storage
                            .reserve_folder(&parsed.0)
                            .map_err(|taken| Status::invalid_argument(taken.to_string()))?;
                        // An unreadable status at startup can still identify the job this stream replaces.
                        let pin = self.pinned(&parsed.0);
                        self.recall(&parsed).await?;
                        Some(pin)
                    } else {
                        self.own_folder(&parsed.0)?;
                        None
                    };
                    self.stream_opens(&parsed, stream_id);
                    let mut streams = locked(&self.streams);
                    streams.entry(parsed.clone()).or_default().push(OpenStream {
                        id: stream_id,
                        attempt: None,
                        replay: false,
                        counted: true,
                    });
                    *key = Some(parsed);
                    #[cfg(test)]
                    injected::here(&key.as_ref().unwrap().0, injected::Point::HoldingStreams);
                    drop(streams);
                }
            }
            let DecodedPayload::RecordBatch(batch) = message.payload else {
                continue;
            };
            tally.batches.fetch_add(1, Ordering::SeqCst);
            tally.rows.fetch_add(batch.num_rows() as u64, Ordering::SeqCst);
            let key = key
                .as_ref()
                .ok_or_else(|| Status::invalid_argument("the first message needs a FlightDescriptor"))?;
            let inner = &message.inner;
            let allowance = inner.data_header.len() + inner.data_body.len() + inner.app_metadata.len();
            // Avoid keeping either the aligned body or its transport frame alive through the metadata.
            let metadata = inner.app_metadata.to_vec();
            drop(message.inner);
            let _in_hand = TakenWhole(tally);
            let mut armed = false;
            let take = self.take_batch(key, Some(stream_id), &mut source, batch, &metadata, ack);
            tokio::pin!(take);
            let (declares, end) = loop {
                tokio::select! {
                    biased;
                    taken = &mut take => break taken?,
                    _ = tokio::time::sleep(Duration::from_millis(20)), if queued.is_none() && !ended && !armed => {
                        armed = self.room_ahead(allowance, metadata.len(), tally);
                    }
                    next = stream.next(), if queued.is_none() && !ended && armed => match next {
                        None => ended = true,
                        Some(data) => match data.and_then(|data| {
                            self.messages.fetch_add(1, Ordering::SeqCst);
                            decoder.decode(data)
                        }) {
                            Ok(message) => {
                                let inner = &message.inner;
                                let bytes = inner.data_header.len() + inner.data_body.len() + inner.app_metadata.len();
                                tally.bytes.fetch_add(bytes as u64, Ordering::SeqCst);
                                match self.keepalive_ahead(key, &message) {
                                    Some(keepalive) => {
                                        tally.batches.fetch_add(1, Ordering::SeqCst);
                                        self.answer_keepalive(keepalive, ack);
                                    }
                                    None => {
                                        queued_charge = Reservation::take(&self.used, bytes);
                                        queued = Some(Ok(message));
                                    }
                                }
                            }
                            Err(status) => queued = Some(Err(status)),
                        },
                    },
                }
            };
            declared |= declares;
            if let Some(end) = end {
                rank_end = Some(end);
            }
        }
        tally.half_closed.store(true, Ordering::SeqCst);
        if let Some(key) = key {
            if tally.faults.load(Ordering::SeqCst) != 0 {
                after_a_fault(&*self.buffer(key).lock().await, tally)?;
            }
            self.flush_key(key).await?;
        }
        Ok(match (rank_end, declared) {
            (Some(end), _) => StreamClose::Clean(Some(end)),
            (None, true) => StreamClose::DeclaredWithoutEnd,
            (None, false) => StreamClose::Clean(None),
        })
    }

    /// One batch of a rank, as a stream takes it: its metadata read and checked against the rank, a run only the
    /// stream's opening brought back put back as it settled when the batch names an earlier attempt (`stream_named`), the
    /// attempt its first batch names placed as a claim (`source.named`; `stream_id` is the stream's, none for
    /// the folder's rows), the rows taken (`accept`), and its run manifest stored. Returns the end
    /// message's keys (`end_keys`), read once the batch is taken.
    pub(super) async fn take_batch(
        &self,
        key: &Key,
        stream_id: Option<u64>,
        source: &mut StreamSource,
        batch: RecordBatch,
        app_metadata: &[u8],
        ack: &AckSender,
    ) -> Result<(bool, Option<RankEnd>), Status> {
        if stream_id.is_none() {
            self.own_folder(&key.0)?;
        }
        let metadata = batch_metadata(key, app_metadata)?;
        check_unique_fields(&batch)?;
        if let Some(keepalive) = keepalive_of(&batch, &metadata) {
            self.answer_keepalive(keepalive, ack);
            return Ok((false, None));
        }
        if let Some(stream_id) = stream_id.filter(|_| !source.named) {
            self.stream_named(key, stream_id, metadata.sender_attempt).await?;
        }
        if let (false, Some(sender)) = (source.named, metadata.sender_attempt) {
            self.place(key, Some(sender), &[]).await?;
            self.told(key, Comeback::Attempt(sender), || {
                self.watchdog.attempt_seen(key, sender, Instant::now())
            });
            if let Some(stream_id) = stream_id {
                if let Some(open) = locked(&self.streams)
                    .get_mut(key)
                    .and_then(|streams| streams.iter_mut().find(|open| open.id == stream_id))
                {
                    open.replay = false;
                    open.attempt = Some(sender);
                }
            }
            source.named = true;
            self.reconcile_streams(key);
            if stream_id.is_some() && self.watchdog.has_stored_end(key, sender) {
                self.store_end(key)
                    .await
                    .map_err(|error| Status::unavailable(format!("cannot withdraw the previous end: {error}")))?;
            }
        }
        let question = batch.num_rows() == 0 && metadata.end_byte_offset == 0;
        let replay = (stream_id.is_none() || metadata.file_replay) && !source.named;
        if replay {
            if let (Some(id), Some((end, attempts))) = (
                metadata
                    .source_id
                    .as_deref()
                    .filter(|id| crate::proof::is_source_id(id)),
                metadata
                    .file_prefix
                    .filter(|raw| raw.get().len() <= 4096)
                    .and_then(|raw| serde_json::from_str::<(i64, Vec<i64>)>(raw.get()).ok()),
            ) {
                self.remember_prefix(key, &mut source.file, id, end, |a| attempts.contains(&a))
                    .await?;
            }
        }
        let publication = self
            .accept(key, batch, &metadata, ack, replay.then_some(&mut source.file))
            .await?;
        #[cfg(test)]
        if let Some(resume) = source.after_accept.take() {
            let _ = resume.await;
        }
        if replay && question && metadata.file_before.is_some() {
            source.file.before = source
                .file
                .before
                .take()
                .filter(|(id, _)| Some(id.as_ref()) == metadata.source_id.as_deref());
        }
        if replay && question && source.file.before.is_none() {
            let hints = metadata
                .file_before
                .filter(|raw| raw.get().len() <= 4096)
                .and_then(|raw| serde_json::from_str::<Vec<i64>>(raw.get()).ok());
            if let (Some(id), Some(hints)) = (
                metadata.source_id.as_ref().filter(|id| crate::proof::is_source_id(id)),
                hints,
            ) {
                let order = self.watchdog.order(key);
                if let Some(anchor) = hints.into_iter().find(|&id| order.contains(id)) {
                    source.file.before = Some((id.as_str().into(), anchor));
                }
            }
        }
        if let Some(stream_id) = stream_id.filter(|_| replay) {
            if let Some(open) = locked(&self.streams)
                .get_mut(key)
                .and_then(|streams| streams.iter_mut().find(|open| open.id == stream_id))
            {
                open.replay = true;
                open.attempt = source.file.latest;
            }
        }
        if !question {
            self.own_folder(&key.0)?;
            ack.tally.accepted.store(metadata.end_byte_offset, Ordering::SeqCst);
        }
        if let Some(publication) = publication {
            publication.await;
        }
        let (declared, end, file_end_attempt) = end_keys(app_metadata);
        let matches = !replay || file_end_attempt.is_none_or(|a| Some(a) == source.file.latest);
        Ok((declared, end.filter(|_| matches)))
    }

    /// The keep-alive a message read ahead of a batch still being taken is (`run_stream`): a batch of no rows whose
    /// metadata is the rank's and names an integer `keepalive`. Anything else, a metadata that cannot be read among
    /// it, waits its turn and is read then as before.
    fn keepalive_ahead(&self, key: &Key, message: &DecodedFlightData) -> Option<i64> {
        let DecodedPayload::RecordBatch(batch) = &message.payload else {
            return None;
        };
        if batch.num_rows() != 0 {
            return None;
        }
        let metadata = batch_metadata(key, &message.inner.app_metadata).ok()?;
        check_unique_fields(batch).ok()?;
        keepalive_of(batch, &metadata)
    }

    /// Answers a keep-alive on its stream: `{"keepalive": k, "store_id"}`, the store's ID when this server has read
    /// it already (never read for this). Not an acknowledgement: no offset, and nothing counted as acknowledged.
    fn answer_keepalive(&self, keepalive: i64, ack: &AckSender) {
        let mut reply = serde_json::json!({"keepalive": keepalive});
        if let Some(id) = self.store_id.get() {
            reply["store_id"] = serde_json::json!(id);
        }
        ack.keepalive.offer(put_result(&reply));
    }

    /// Join the FIFO while acceptance still holds the rank lock. Only the first poll runs here,
    /// without yielding to the task budget. All waiting, validation and store I/O run after release.
    pub(super) async fn queue_manifest<'a>(
        &'a self,
        key: &'a Key,
        sender: Option<i64>,
        known_attempt: bool,
        raw: Option<&'a serde_json::value::RawValue>,
        rank: &std::sync::Arc<tokio::sync::Mutex<super::RankBuffer>>,
    ) -> Option<futures::future::BoxFuture<'a, ()>> {
        let raw = raw?;
        let slot = locked(&self.manifests).entry(key.0.clone()).or_default().clone();
        let mut turn = Box::pin(tokio::task::unconstrained(slot.lock_owned()));
        let first = futures::poll!(&mut turn);
        let rank = rank.clone();
        let pending = self.storage.pending_manifest(&key.0);
        Some(Box::pin(async move {
            let cached = match first {
                std::task::Poll::Ready(held) => held,
                std::task::Poll::Pending => turn.await,
            };
            if let Err(error) = self.store_manifest(key, sender, known_attempt, raw, cached, rank).await {
                if error.is_panic() {
                    std::panic::resume_unwind(error.into_panic());
                }
                // As for a dropped waiter, leave the catalog marked for recovery.
                return;
            }
            if let Some(pending) = pending {
                pending.finish();
            }
        }))
    }

    /// Merge rank zero's sanitized setup with any history in the stream's run folder. Keep unchanged
    /// bytes in place. A rejected or failed update is logged and leaves the rows unaffected.
    async fn store_manifest(
        &self,
        key: &Key,
        sender: Option<i64>,
        known_attempt: bool,
        raw: &serde_json::value::RawValue,
        mut cached: tokio::sync::OwnedMutexGuard<ManifestCache>,
        rank: std::sync::Arc<tokio::sync::Mutex<super::RankBuffer>>,
    ) -> Result<(), tokio::task::JoinError> {
        let run_id = &key.0;
        let raw_text = raw.get();
        if raw_text.len() > MANIFEST_MAX_BYTES * 4 {
            crate::say_err!("tensorquill-server: the run manifest of {run_id} is too large; not stored");
            return Ok(());
        }
        // The parsed manifest lives for these checks alone, never across the write.
        {
            let Ok(manifest) = serde_json::from_str::<serde_json::Value>(raw_text) else {
                crate::say_err!("tensorquill-server: the run manifest of {run_id} is not valid JSON; not stored");
                return Ok(());
            };
            let Some(object) = manifest.as_object() else {
                crate::say_err!("tensorquill-server: the run manifest of {run_id} is not a JSON object; not stored");
                return Ok(());
            };
            if object
                .get("run_id")
                .is_some_and(|named| !named.is_null() && named.as_str() != Some(run_id))
            {
                crate::say_err!("tensorquill-server: the run manifest sent for {run_id} names another run; not stored");
                return Ok(());
            }
            let compact = manifest.to_string().len();
            if compact > MANIFEST_MAX_BYTES || !crate::manifest::restart::fits(raw_text) {
                crate::say_err!("tensorquill-server: the run manifest of {run_id} is too large; not stored");
                return Ok(());
            }
        }
        let changed = |last: ManifestReceipt| last.sender.zip(sender).is_some_and(|(old, new)| old != new);
        if let Some(last) = cached
            .confirmed
            .filter(|last| cached.pending.is_none() && !changed(*last) && last.digest == sha256(raw_text.as_bytes()))
        {
            // A live sender can confirm the same bytes first supplied by a file.
            cached.confirmed = Some(ManifestReceipt {
                sender: sender.or(last.sender),
                ..last
            });
            return Ok(());
        }
        let last = match self.storage.read_manifest_text(run_id, MANIFEST_MAX_BYTES * 4).await {
            Ok(last) => last.map(|text| (sha256(&text), text)),
            Err(error) => {
                crate::say_err!("tensorquill-server: cannot read the run manifest of {run_id}: {error}");
                return Ok(());
            }
        };
        // A failed or cancelled PUT may have landed. Only the bytes actually read can tell
        // which sender's setup survived, even when both senders had identical clocks and settings.
        let matches = |receipt: &ManifestReceipt| last.as_ref().is_some_and(|(digest, _)| *digest == receipt.digest);
        cached.confirmed = cached.confirmed.filter(matches);
        cached.pending = cached.pending.filter(matches);
        let Some(clean) = crate::manifest::sanitize(raw_text) else {
            crate::say_err!("tensorquill-server: cannot sanitize the run manifest of {run_id}; not stored");
            return Ok(());
        };
        // A short path can grow into a longer marker. Unknown fields can still contain whitespace.
        if matches!(clean, std::borrow::Cow::Owned(_))
            && (clean.len() > MANIFEST_MAX_BYTES * 4
                || !crate::manifest::restart::fits(&clean)
                || !serde_json::from_str::<serde_json::Value>(&clean)
                    .is_ok_and(|value| value.to_string().len() <= MANIFEST_MAX_BYTES))
        {
            crate::say_err!(
                "tensorquill-server: the run manifest of {run_id} is too large after redaction; not stored"
            );
            return Ok(());
        }
        let local = crate::manifest::restart::LocalGroup::read(&clean);
        // A publication that made the store's current group or added to it has its start there.
        let receipt = |digest, joined: bool| ManifestReceipt {
            sender,
            local: local.map(|group| if joined { group.joined() } else { group }),
            digest,
        };
        let mut joined = true;
        let mut proven = None;
        let mut unremembered = false;
        let clean = if let Some((digest, prior)) = last {
            let published = cached.pending.or(cached.confirmed);
            // The manifest of a start the store has counted is no news of who is sending. It leaves
            // what the server remembers of the last publication as it was. When it brings another
            // fact, which changes the stored bytes, nothing of its sender or reading is remembered.
            let repeat = crate::manifest::restart::repeats(&prior, &clean);
            let fresh = published.is_some_and(changed);
            let previous = published.and_then(|last| last.local);
            let Some(next) =
                crate::manifest::restart::merge(run_id, &prior, &clean, known_attempt.then_some(fresh), previous)
            else {
                crate::say_err!("tensorquill-server: cannot merge the run manifest of {run_id}; not stored");
                return Ok(());
            };
            if prior == next.as_bytes() {
                // A cancelled put or lost reply may have reached the store but missed the catalog.
                if cached.confirmed.is_none() {
                    self.storage.offer_manifest(run_id, prior);
                }
                if repeat {
                    return Ok(());
                }
                // A file replay cannot revoke the live sender and reading proved by these bytes.
                cached.confirmed = Some(match published {
                    Some(last) if sender.is_none() && last.sender.is_some() => last,
                    _ => receipt(digest, false),
                });
                cached.pending = None;
                return Ok(());
            }
            joined = !crate::manifest::restart::same_current(&prior, &next);
            cached.confirmed = published;
            // A file that changes other facts alone shows no start. The live sender and reading
            // that the stored starts prove stay with the new bytes.
            proven = published.filter(|last| {
                sender.is_none() && last.sender.is_some() && crate::manifest::restart::same_starts(&prior, &next)
            });
            unremembered = repeat && proven.is_none();
            std::borrow::Cow::Owned(next)
        } else {
            // Only the server writes the table of counted starts.
            match crate::manifest::restart::without_table(&clean) {
                Some(own) => std::borrow::Cow::Owned(own),
                None => clean,
            }
        };
        // The store's copy is live beside the batch's metadata until the write ends, so the quota holds it too.
        let copy = Reservation::take(&self.used, clean.len());
        let text = Bytes::from(clean.into_owned());
        let digest = sha256(&text);
        cached.pending = match proven {
            Some(last) => Some(ManifestReceipt { digest, ..last }),
            None if unremembered => None,
            None => Some(receipt(digest, joined)),
        };
        // The local store can finish a blocking rename even after its waiter is cancelled.
        // Keep the FIFO turn, rank pin and charge with the write until it settles.
        let storage = self.storage.clone();
        let run_id = run_id.clone();
        tokio::spawn(async move {
            let (_rank, _copy) = (rank, copy);
            match storage.write_manifest_text(&run_id, text).await {
                Ok(()) => cached.confirmed = cached.pending.take(),
                Err(error) => crate::say_err!("tensorquill-server: cannot write the run manifest of {run_id}: {error}"),
            }
        })
        .await
    }

    /// Records how a stream ended (`close`): cleanly, with or without its end, or not (an error or a
    /// drop, or a declared end that did not come). A stream of an attempt that does not own the rank no
    /// longer counts, and its end changes nothing (contract 1). One that ends having sent no batch named no attempt, so
    /// a run its opening brought back stays back (`comeback_stands`).
    pub(super) fn stream_ended(&self, key: &Key, stream_id: u64, close: StreamClose) {
        self.comeback_stands(&key.0, Some(stream_id));
        let (counted, historical) = {
            let mut streams = locked(&self.streams);
            let open = streams.get_mut(key);
            let this = open
                .as_ref()
                .and_then(|open| open.iter().find(|open| open.id == stream_id));
            let counted = this.is_none_or(|open| open.counted);
            // A process that claimed the upload's session while the upload was open is that session now.
            let claimed = |attempt: Option<i64>| {
                open.as_ref().is_some_and(|open| {
                    open.iter().any(|other| {
                        other.id != stream_id && other.counted && !other.replay && other.attempt == attempt
                    })
                })
            };
            let historical = this.is_some_and(|open| {
                open.replay
                    && (open.attempt.is_none() || open.attempt != self.watchdog.owner(key) || claimed(open.attempt))
            });
            if let Some(open) = open {
                open.retain(|open| open.id != stream_id);
                if open.is_empty() {
                    streams.remove(key);
                }
            }
            (counted, historical)
        };
        if counted {
            if historical {
                self.watchdog.stream_superseded(key, Instant::now());
            } else {
                self.watchdog.stream_closed(key, close, Instant::now());
            }
            if self.config.watchdog_interval.is_zero() {
                self.storage.if_unowned(&key.0, || self.watchdog.forget_unused(key));
            }
        }
    }

    /// Every open stream of the rank that names an attempt other than its owner stops counting.
    pub(super) fn reconcile_streams(&self, key: &Key) {
        let Some(owner) = self.watchdog.owner(key) else {
            return;
        };
        let now = Instant::now();
        let mut streams = locked(&self.streams);
        for open in streams.get_mut(key).into_iter().flatten() {
            if open.counted && !open.replay && open.attempt.is_some_and(|attempt| attempt != owner) {
                open.counted = false;
                self.watchdog.stream_superseded(key, now);
            }
        }
    }
}
