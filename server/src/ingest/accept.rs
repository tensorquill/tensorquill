//! Taking one batch's rows into the rank's buffer (`Ingest::accept`): its rows taken apart
//! ([`rows`](super::rows)), each attempt placed in the rank's order (`Ingest::load_order`, `Ingest::place`), the rows
//! above the attempt's step and `seq` watermarks kept with their proof (`Ingest::watermark`,
//! `Ingest::accept_attempt`, `Ingest::accept_scalars`, `Ingest::take_pieces`), the watchdog told what the batch was
//! (`Ingest::tell`), and what is owed acknowledged (`Ingest::acknowledgement`). It may use the parent's types and
//! methods, the proof's and the store's; the stream and the folder's rows call it.

use std::sync::atomic::Ordering;
use std::time::Instant;

use arrow::array::{Array, BooleanArray, Int64Array};
use arrow::compute::filter_record_batch;
use arrow::record_batch::RecordBatch;
use tonic::Status;

#[cfg(test)]
use super::injected;
use super::{
    after_a_fault, batch_bytes, decoded_rows, keep_new_rows, keep_new_seqs, proving, put_result, refuse_other_ranks,
    refused_at, rows_refused, AckSender, BatchMetadata, BatchNews, Comeback, DecodedRows, FileOrder, Ingest, Key, Owed,
    RankBuffer, Refused, Reservation, SelectedRows, StreamTally, Taken, SOURCES_KEPT,
};
use crate::ledger::{Ledger, Writer};
use crate::lock::locked;
use crate::storage::{AttemptOrder, ObjectFamily};

/// A stream is owed one offset for each run of batches it sent of one file since the last flush, in the order it sent
/// them (`RankBuffer::owed`): an offset is one of a file's own bytes, so a stream that goes on with another file, which
/// only a client written by hand does, is told of the first file before it is told of the second. The first of those
/// acknowledgements carries the counts of all of them. At most `SOURCES_KEPT` wait; then the rank is stored.
impl Owed {
    /// Whether a batch of `source` is of another file than this offset. A batch that names no file goes with the last.
    pub(super) fn is_of_another_file(&self, source: Option<&str>) -> bool {
        matches!((self.source.as_deref(), source), (Some(held), Some(source)) if held != source)
    }
}

impl AckSender {
    /// The name under which `RankBuffer::told_by_source` holds the offset this stream itself was told of a file it left
    /// for another, beside the file's own entry, which is of every stream of the rank. No `source_id` is so named: they
    /// are 64 hex digits.
    pub(super) fn left(&self, source: &str) -> String {
        format!("{} {source}", self.id)
    }
}

/// The refusal of a batch of which no row can be stored, with no attempt known to record them under. It is marked as the
/// rows' own (`rows_refused`), but for a folder's the first time a file meets it: its reader leaves out the lines of a
/// marked refusal and waits at any other, and while it waits it hands on the rank's beat, whose attempt the lines are
/// then dropped and counted under, or says the attempt of the file's end marker to count them under, which places
/// nothing (`FolderRows::count_under`). Met again, neither has said whose they are. The file is remembered as one
/// of which 0 bytes were told (`RankBuffer::told_by_source`), which holds back no refusal.
fn rows_of_no_attempt(buffer: &mut RankBuffer, source: Option<&str>, ack: &AckSender) -> Status {
    let status = Status::invalid_argument(
        "no row of this batch can be stored and no attempt is known to record them under: the batch names no \
         sender_attempt and the rank has none yet; the batch is refused",
    );
    let source = source.unwrap_or_default();
    if ack.idle_release && !buffer.told_by_source.iter().any(|(of, _)| of == source) {
        buffer.note_told(source, 0);
        return status;
    }
    rows_refused(Refused { column: None, status })
}

impl Ingest {
    /// A run cut from a larger batch needs its own copy and charge. Drop a copy that does not fit
    /// before waiting for a flush, while the original batch still holds the rows for the retry.
    async fn reserve_piece(
        &self,
        key: &Key,
        buffer: &mut RankBuffer,
        batch: &RecordBatch,
        keep: &BooleanArray,
        slice: bool,
        tally: &StreamTally,
    ) -> Result<(RecordBatch, Reservation), Status> {
        let reserve = |proofs: &mut proving::Proofs| {
            let copy = if keep.true_count() < batch.num_rows() {
                Some(filter_record_batch(batch, keep).map_err(|error| Status::internal(error.to_string()))?)
            } else if slice {
                let rows = (0..batch.num_rows()).collect::<Vec<_>>();
                Some(crate::proof::take_rows(batch, &rows).map_err(Status::internal)?)
            } else {
                None
            };
            let bytes = batch_bytes(copy.as_ref().unwrap_or(batch));
            let charge = if copy.is_some() {
                self.reserve_out_of(&mut Reservation::default(), bytes, Some(proofs))
            } else {
                self.reserve_rows(bytes, tally, proofs)
            };
            Ok::<_, Status>(charge.map(|charge| (copy, charge)))
        };
        let (copy, charge) = match reserve(&mut buffer.proofs)? {
            Some(held) => held,
            None => {
                self.flush(key, buffer).await?;
                reserve(&mut buffer.proofs)?.ok_or_else(|| Status::resource_exhausted("ingest buffer full"))?
            }
        };
        Ok((copy.unwrap_or_else(|| batch.clone()), charge))
    }

    pub(super) async fn accept<'a>(
        &'a self,
        key: &'a Key,
        batch: RecordBatch,
        metadata: &BatchMetadata<'a>,
        ack: &AckSender,
        mut file: Option<&mut FileOrder>,
    ) -> Result<Option<futures::future::BoxFuture<'a, ()>>, Status> {
        let (end_byte_offset, claimed_start) = (metadata.end_byte_offset, metadata.start_byte_offset);
        let (world_size, sender) = (metadata.world_size, metadata.sender_attempt);
        self.store_id()
            .await
            .map_err(|error| Status::unavailable(format!("cannot read the store's ID: {error}")))?;
        let question = batch.num_rows() == 0 && end_byte_offset == 0;
        if let Some(claimed) = claimed_start.filter(|claimed| !question && *claimed >= 0) {
            let _ = ack
                .tally
                .claimed
                .compare_exchange(-1, claimed, Ordering::SeqCst, Ordering::SeqCst);
        }
        let _pinned = ack.idle_release.then(|| self.pinned(&key.0));
        if ack.idle_release {
            self.recall(key).await?;
        }
        let checked = if question {
            proving::BatchProof::default()
        } else {
            let accepted = ack.tally.accepted.load(Ordering::SeqCst);
            match proving::batch_proof(&batch, metadata, (accepted >= 0).then_some(accepted)) {
                Ok(checked) => checked,
                Err(proving::ProofRefused { refused, rows }) => {
                    if let Some(column) = refused.column {
                        self.batch_refused(key, column, refused_at(&batch, metadata)).await;
                        self.confirm_refusal(key, column, end_byte_offset, metadata.source_id.as_deref(), ack)
                            .await;
                    }
                    return Err(if rows { rows_refused(refused) } else { refused.status });
                }
            }
        };
        let sent_batch = batch.clone();
        let DecodedRows {
            rows,
            mut dropped,
            attempts,
            dropped_rows,
        } = if question {
            DecodedRows::default()
        } else {
            match decoded_rows(batch) {
                Ok(rows) => rows,
                Err(refused) => {
                    let source = metadata.source_id.as_deref();
                    self.record_refused(key, &sent_batch, source, sender, &refused.status, ack.idle_release)
                        .await;
                    if let Some(column) = refused.column {
                        self.batch_refused(key, column, refused_at(&sent_batch, metadata)).await;
                        self.confirm_refusal(key, column, end_byte_offset, metadata.source_id.as_deref(), ack)
                            .await;
                    } else if refused.status.code() == tonic::Code::InvalidArgument {
                        let buffer = self.buffer(key);
                        let mut buffer = self.hold(&buffer).await;
                        let _ = self.flush(key, &mut buffer).await;
                    }
                    return Err(rows_refused(refused));
                }
            }
        };
        if let Some(rows) = &rows {
            refuse_other_ranks(key, rows)?;
        }
        if question || file.is_none() || (attempts.is_empty() && !dropped_rows.is_empty()) {
            self.place(key, sender, &attempts).await?;
        }
        let rank = self.buffer(key);
        let mut buffer = self.hold(&rank).await;
        if self.closed.load(Ordering::SeqCst) {
            return Err(Status::unavailable("the server is shutting down"));
        }
        after_a_fault(&buffer, &ack.tally)?;
        let let_go = ack.idle_release && self.remembered_let_go(key);
        if !question {
            buffer.proofs.begin(ack.id);
            let hint = file.as_ref().and_then(|file| file.count_under);
            let known = sender
                .or(attempts.first().copied())
                .or_else(|| self.watchdog.owner(key))
                .or(hint.filter(|_| !dropped_rows.is_empty()));
            if known.is_none() && !dropped_rows.is_empty() {
                proving::abandon(&mut buffer);
                return Err(rows_of_no_attempt(&mut buffer, metadata.source_id.as_deref(), ack));
            }
            let attempt = known.unwrap_or(0);
            match self
                .record_dropped(key, &sent_batch, &dropped_rows, attempt, &checked, &mut buffer.proofs)
                .await
            {
                Ok(again) => {
                    for reason in again {
                        if let Some((_, rows)) = dropped.iter_mut().find(|(column, _)| *column == reason) {
                            *rows -= 1;
                        }
                    }
                    dropped.retain(|(_, rows)| *rows > 0);
                }
                Err(status) => {
                    proving::abandon(&mut buffer);
                    return Err(status);
                }
            }
            match self
                .check_members(key, &sent_batch, &checked, attempt, &mut buffer.proofs)
                .await
            {
                Ok(Ok(())) => {}
                Ok(Err(said)) => {
                    proving::abandon(&mut buffer);
                    drop(buffer);
                    self.batch_refused(key, "source_lines", refused_at(&sent_batch, metadata))
                        .await;
                    self.confirm_refusal(key, "source_lines", end_byte_offset, metadata.source_id.as_deref(), ack)
                        .await;
                    return Err(Status::invalid_argument(said));
                }
                Err(status) => {
                    proving::abandon(&mut buffer);
                    return Err(status);
                }
            }
        }
        drop(sent_batch);
        if let Some(file) = file.as_deref_mut().filter(|_| !question) {
            // A gzip member with a conflicting line count refuses the entire batch above.
            let mut next = file.clone();
            let sent = Some((&mut next, &checked, rows.as_ref(), &mut *buffer));
            if let Err(status) = self.place_batch(key, sender, &attempts, sent).await {
                proving::abandon(&mut buffer);
                return Err(status);
            }
            *file = next;
        }
        let owner = self.watchdog.owner(key).or_else(|| self.watchdog.order(key).newest());
        let world_size = world_size.filter(|_| sender.is_none() || sender == owner);
        let (pieces, scalar_pieces) = match super::rows::split_scalar_rows(rows) {
            Ok(pieces) => pieces,
            Err(status) => {
                proving::abandon(&mut buffer);
                return Err(status);
            }
        };
        let mut taken = Taken::default();
        if let Err(status) = self
            .take_pieces(
                key,
                owner,
                pieces,
                scalar_pieces,
                &mut buffer,
                &mut taken,
                &checked,
                &ack.tally,
            )
            .await
        {
            proving::abandon(&mut buffer);
            if !let_go || taken.kept {
                let attempt = taken.attempt(owner, buffer.attempt);
                self.told(key, Comeback::Attempt(attempt), || {
                    let now = Instant::now();
                    self.watchdog.superseded(key, taken.superseded, now);
                    if let Some((attempt, step)) = taken.progressed {
                        self.watchdog.batch(key, attempt, Some(step), world_size, now);
                    }
                });
            }
            return Err(status);
        }
        buffer.proofs.commit_with_limit(proving::unacknowledged_limit(
            self.config.flush_steps,
            self.config.quota_bytes,
        ));
        buffer.proofs.reconcile_unacknowledged(&self.used);
        let attempt = taken.attempt(owner, buffer.attempt);
        let of_owner = taken.of_owner(sender, owner);
        let Taken {
            progressed,
            superseded,
            not_newer,
            scalars_not_newer,
            kept,
            ..
        } = taken;
        if !dropped.is_empty() {
            self.rows_dropped(key, &dropped);
        }
        let news = BatchNews {
            dropped,
            superseded,
            not_newer,
            scalars_not_newer,
            attempt,
            step: progressed.map(|(_, step)| step),
            world_size,
            of_owner,
        };
        match (let_go, kept) {
            (false, _) | (true, true) => self.told(key, Comeback::Attempt(news.attempt), || self.tell(key, &news)),
            (true, false) => {
                locked(&self.residue).insert(key.0.clone());
            }
        }
        let queue = || {
            // Conflicting copies alone do not establish which attempt a replay's setup belongs to.
            let proven = question || file.as_ref().is_none_or(|file| file.latest.is_some());
            let from = sender.or_else(|| file.as_ref().and_then(|file| file.latest));
            let raw = metadata
                .run_manifest
                .filter(|_| key.1 == 0 && proven && from.zip(owner).is_none_or(|(attempt, owner)| attempt == owner));
            // Whether the delivery names the attempt that sent the manifest goes with it.
            self.queue_manifest(key, from.is_some(), raw, &rank)
        };
        if question {
            let mut reply = self.acknowledgement(0);
            if metadata.file_replay {
                reply["owner_attempt"] = owner.into();
                if metadata.source_id.is_some() && metadata.file_before.is_none() && metadata.file_prefix.is_none() {
                    let order = self.watchdog.order(key);
                    reply["prefix_attempts"] = serde_json::json!(order
                        .entries
                        .iter()
                        .rev()
                        .take(2)
                        .map(|entry| entry.attempt)
                        .collect::<Vec<_>>());
                }
            }
            proving::Proofs::default().acknowledged(ack.id, &mut reply);
            ack.acknowledge(0, put_result(&reply));
            return Ok(queue().await);
        }
        let last = buffer.owed.iter().rposition(|owed| owed.ack.same_channel(ack));
        let another = last.is_some_and(|at| buffer.owed[at].is_of_another_file(metadata.source_id.as_deref()));
        if another {
            let told = ack.tally.told.swap(-1, Ordering::SeqCst);
            let left = last.and_then(|at| buffer.owed[at].source.clone());
            if let Some(source) = left.filter(|_| told >= 0) {
                buffer.note_told(&ack.left(&source), told);
            }
        }
        let mut owed = match last {
            Some(at) if !another || buffer.owed[at].offset.is_none() => buffer.owed.remove(at),
            _ => Owed {
                ack: ack.clone(),
                offset: None,
                source: None,
            },
        };
        if let Some(source) = &metadata.source_id {
            owed.source = Some(source.clone());
        }
        owed.offset = Some(end_byte_offset.max(owed.offset.unwrap_or(0)));
        buffer.owed.push(owed);
        let files = buffer.owed.iter().filter(|owed| owed.ack.same_channel(ack)).count();
        if buffer.batches.is_empty()
            || buffer.rows + proving::held_rows(&buffer) >= self.config.flush_steps
            || files >= SOURCES_KEPT
        {
            self.flush(key, &mut buffer).await?;
        }
        Ok(queue().await)
    }

    /// The acknowledgement of `offset`: `{"end_byte_offset": N, "store_id": "..."}` (L3). The ID is known:
    /// `accept` read it before it took anything the offset covers. The proof's keys (`verdicts`, `ledger`) are
    /// added by the caller (`proving::Proofs::acknowledged`).
    pub(super) fn acknowledgement(&self, offset: i64) -> serde_json::Value {
        let mut reply = serde_json::json!({"end_byte_offset": offset});
        if let Some(id) = self.store_id.get() {
            reply["store_id"] = serde_json::json!(id);
        }
        reply
    }

    /// Tells the watchdog what a batch of the rank was (`accept`): rows dropped, rows of an attempt that
    /// does not own the rank, rows not newer of each kind, and the batch itself with its progress, unless it is no news
    /// of the owner (`Taken::of_owner`).
    fn tell(&self, key: &Key, news: &BatchNews) {
        let now = Instant::now();
        if !news.dropped.is_empty() {
            self.watchdog.dropped(key, &news.dropped, now);
        }
        self.watchdog.superseded(key, news.superseded, now);
        self.watchdog.not_newer(key, news.not_newer, now);
        self.watchdog.scalars_not_newer(key, news.scalars_not_newer, now);
        if news.of_owner {
            self.watchdog.batch(key, news.attempt, news.step, news.world_size, now);
        }
    }

    /// Takes a batch's pieces into the rank's buffer, its step rows' pieces and then its scalar-only
    /// rows' (`accept`), and keeps in `taken` what each piece taken was, so that a piece that cannot
    /// be taken leaves the caller knowing what the pieces before it were and what of it was kept before it
    /// failed (its repeated rows are judged after its new rows are in the buffer, and that can fail).
    #[allow(clippy::too_many_arguments)]
    async fn take_pieces(
        &self,
        key: &Key,
        owner: Option<i64>,
        mut pieces: super::rows::AttemptRuns,
        mut scalar_pieces: super::rows::AttemptRuns,
        buffer: &mut RankBuffer,
        taken: &mut Taken,
        checked: &proving::BatchProof,
        tally: &StreamTally,
    ) -> Result<(), Status> {
        // A whole batch moves out of the iterator. If it remains, this run borrows its buffers.
        while let Some((attempt, batch)) = pieces.next() {
            taken.saw(owner, attempt);
            let mut kept = None;
            let judged = self
                .accept_attempt(
                    key,
                    attempt,
                    batch,
                    pieces.batch.is_some(),
                    buffer,
                    checked,
                    &mut kept,
                    tally,
                )
                .await;
            taken.kept |= kept.is_some();
            if let Some((last, rows)) = kept {
                taken.kept_attempt = Some(attempt);
                if owner.is_none_or(|owner| owner == attempt) {
                    taken.progressed = Some((attempt, last));
                } else {
                    taken.superseded += rows as u64;
                }
            }
            taken.not_newer += judged?;
        }
        while let Some((attempt, batch)) = scalar_pieces.next() {
            taken.saw(owner, attempt);
            let mut kept = false;
            let judged = self
                .accept_scalars(
                    key,
                    attempt,
                    batch,
                    scalar_pieces.batch.is_some(),
                    buffer,
                    checked,
                    &mut kept,
                    tally,
                )
                .await;
            taken.kept |= kept;
            if kept {
                taken.kept_attempt = Some(attempt);
            }
            taken.scalars_not_newer += judged?;
        }
        Ok(())
    }

    /// Reads and caches the attempt's watermark for `family`, opening its ledger first and flooring at the last key
    /// the ledger names (`AttemptProof::named_last`). For `Part`, the first read also tells the watchdog the step
    /// stored (`Watchdog::stored_step`), so that a rank watched afresh (a restart, a run let go of and brought back)
    /// shows it as its `last_step` though its stream brings no newer step.
    async fn load_watermark(
        &self,
        key: &Key,
        attempt: i64,
        family: ObjectFamily,
        buffer: &mut RankBuffer,
    ) -> Result<Option<i64>, Status> {
        let cached = match family {
            ObjectFamily::Part => buffer.watermarks.get(&attempt).copied(),
            ObjectFamily::Scalars => buffer.seq_watermarks.get(&attempt).copied(),
        };
        if let Some(watermark) = cached {
            debug_assert!(buffer.proofs.has_attempt(attempt));
            return Ok(watermark);
        }
        let floor = self
            .attempt_proof(key, attempt, &mut buffer.proofs)
            .await?
            .named_last(family);
        let stored = match family {
            ObjectFamily::Part => self.storage.max_step(&key.0, key.1, attempt).await,
            ObjectFamily::Scalars => self.storage.max_seq(&key.0, key.1, attempt).await,
        }
        .map_err(|error| Status::unavailable(format!("cannot read the store: {error}")))?;
        let stored = stored.max(floor);
        match family {
            ObjectFamily::Part => {
                buffer.watermarks.insert(attempt, stored);
                if let Some(step) = stored {
                    self.watchdog.stored_step(key, attempt, step);
                }
            }
            ObjectFamily::Scalars => {
                buffer.seq_watermarks.insert(attempt, stored);
            }
        }
        Ok(stored)
    }

    /// The attempt's watermark for `family` (step for `Part`, `seq` for `Scalars`), floored at what its ledger names.
    /// For `Scalars`, also primes the attempt's step watermark on first use so a rank watched afresh that receives only
    /// scalar rows still populates its stored `last_step`.
    async fn watermark(
        &self,
        key: &Key,
        attempt: i64,
        family: ObjectFamily,
        buffer: &mut RankBuffer,
    ) -> Result<Option<i64>, Status> {
        if family == ObjectFamily::Scalars && !buffer.seq_watermarks.contains_key(&attempt) {
            self.load_watermark(key, attempt, ObjectFamily::Part, buffer).await?;
        }
        self.load_watermark(key, attempt, family, buffer).await
    }

    /// Buffers the new rows of a batch whose rows all belong to one attempt, and gives in `kept` the last step and
    /// the rows kept, if any, once they are in the buffer, whatever fails after it. Returns how many rows were not
    /// kept because their step was not newer, less those sent again (`Ingest::judge`).
    ///
    /// Of those, the steps confirmed to have arrived out of order inside the buffered part (L30,
    /// contract section 6) are taken into `RankBuffer::late_steps`, to be counted when the part is
    /// stored: a step above the highest step kept when the part began (`part_base`, or the
    /// attempt's watermark when this batch begins a part), not kept by the part or by this batch,
    /// and not confirmed before in the part. Such a step is in no part stored before, so it is not
    /// a replay of stored rows; it is not one this part counted, so a batch sent again while the
    /// part is open adds nothing; and one sent again after the part is stored is at or below the
    /// next part's base. They are taken only where the batch's rows are, after every flush that can
    /// fail, so a batch refused and sent again is not counted twice.
    #[allow(clippy::too_many_arguments)]
    async fn accept_attempt(
        &self,
        key: &Key,
        attempt: i64,
        batch: RecordBatch,
        slice: bool,
        buffer: &mut RankBuffer,
        checked: &proving::BatchProof,
        kept: &mut Option<(i64, usize)>,
        tally: &StreamTally,
    ) -> Result<u64, Status> {
        let watermark = self.watermark(key, attempt, ObjectFamily::Part, buffer).await?;
        let sent = batch;
        let (keep, first, last, discarded, discarded_rows) = keep_new_rows(&sent, watermark)?;
        let open = buffer.attempt == attempt && !buffer.batches.is_empty();
        let base = if open { buffer.part_base } else { watermark };
        let mut late = std::collections::BTreeSet::new();
        if !discarded.is_empty() {
            let kept = sent
                .column_by_name("step")
                .and_then(|column| column.as_any().downcast_ref::<Int64Array>())
                .map(|steps| {
                    keep.values()
                        .set_indices()
                        .map(|row| steps.value(row))
                        .collect::<Vec<_>>()
                })
                .unwrap_or_default();
            for &step in &discarded {
                if base.is_none_or(|base| step > base)
                    && kept.binary_search(&step).is_err()
                    && !(open && (buffer.holds(attempt, step) || buffer.late_steps.contains(&step)))
                {
                    late.insert(step);
                }
            }
        }
        if keep.true_count() > 0 {
            if buffer.sealed {
                self.flush(key, buffer).await?;
            }
            if buffer
                .batches
                .first()
                .is_some_and(|held| held.schema() != sent.schema() || buffer.attempt != attempt)
            {
                self.flush(key, buffer).await?;
            }
            let (batch, reserved) = self.reserve_piece(key, buffer, &sent, &keep, slice, tally).await?;
            #[cfg(test)]
            injected::here(&key.0, injected::Point::Reserved);
            if buffer.batches.is_empty() {
                buffer.min_step = first;
                buffer.since = Some(Instant::now());
                buffer.part_base = watermark;
            }
            buffer.late_steps.append(&mut late);
            buffer.attempt = attempt;
            buffer.max_step = last;
            buffer.watermarks.insert(attempt, Some(last));
            let rows = batch.num_rows();
            buffer.rows += rows;
            buffer.bytes.absorb(reserved);
            #[cfg(test)]
            injected::here(&key.0, injected::Point::Accept);
            self.note_kept(&mut buffer.proofs, &mut buffer.buffered, attempt, &batch, checked);
            buffer.proofs.reconcile_unacknowledged(&self.used);
            buffer.batches.push(batch);
            buffer.note_held();
            *kept = Some((last, rows));
            let (holding, not_newer) = self
                .judge(
                    key,
                    attempt,
                    ObjectFamily::Part,
                    &sent,
                    &discarded_rows,
                    buffer,
                    checked,
                )
                .await?;
            drop(sent);
            self.hold_judgements(key, ObjectFamily::Part, holding, buffer).await?;
            return Ok(not_newer);
        }
        buffer.late_steps.append(&mut late);
        let (holding, not_newer) = self
            .judge(
                key,
                attempt,
                ObjectFamily::Part,
                &sent,
                &discarded_rows,
                buffer,
                checked,
            )
            .await?;
        self.hold_judgements(key, ObjectFamily::Part, holding, buffer).await?;
        Ok(not_newer)
    }

    /// Buffers the new scalar-only rows of a batch whose rows all belong to one attempt
    /// (`WAVE_AL_CONTRACT.md` section 4.5), and returns how many were not kept because their `seq` was
    /// not newer, less those sent again (`Ingest::judge`); `kept` is set once any are in the buffer, whatever fails
    /// after it. They are kept apart from the step rows, so they never raise the step watermark (D8)
    /// and are never progress. A row is deduplicated by `(run_id, rank, attempt, seq)`: one at or
    /// below the attempt's `seq` watermark, or not above the rows before it, is dropped, so a replay
    /// stores nothing twice.
    #[allow(clippy::too_many_arguments)]
    async fn accept_scalars(
        &self,
        key: &Key,
        attempt: i64,
        batch: RecordBatch,
        slice: bool,
        buffer: &mut RankBuffer,
        checked: &proving::BatchProof,
        kept: &mut bool,
        tally: &StreamTally,
    ) -> Result<u64, Status> {
        let watermark = self.watermark(key, attempt, ObjectFamily::Scalars, buffer).await?;
        let sent = batch;
        let (keep, first, last, _, discarded_rows) = keep_new_seqs(&sent, watermark)?;
        if keep.true_count() == 0 {
            let (holding, not_newer) = self
                .judge(
                    key,
                    attempt,
                    ObjectFamily::Scalars,
                    &sent,
                    &discarded_rows,
                    buffer,
                    checked,
                )
                .await?;
            self.hold_judgements(key, ObjectFamily::Scalars, holding, buffer)
                .await?;
            return Ok(not_newer);
        }
        if buffer.scalars.sealed {
            self.flush(key, buffer).await?;
        }
        if buffer
            .scalars
            .batches
            .first()
            .is_some_and(|held| held.schema() != sent.schema() || buffer.scalars.attempt != attempt)
        {
            self.flush(key, buffer).await?;
        }
        let (batch, reserved) = self.reserve_piece(key, buffer, &sent, &keep, slice, tally).await?;
        #[cfg(test)]
        injected::here(&key.0, injected::Point::Reserved);
        buffer.seq_watermarks.insert(attempt, Some(last));
        if buffer.scalars.batches.is_empty() {
            buffer.scalars.first_seq = first;
            buffer.since.get_or_insert_with(Instant::now);
        }
        self.note_kept(
            &mut buffer.proofs,
            &mut buffer.scalars.buffered,
            attempt,
            &batch,
            checked,
        );
        buffer.proofs.reconcile_unacknowledged(&self.used);
        let scalars = &mut buffer.scalars;
        scalars.attempt = attempt;
        scalars.last_seq = last;
        scalars.rows += batch.num_rows();
        scalars.bytes.absorb(reserved);
        scalars.batches.push(batch);
        *kept = true;
        let (holding, not_newer) = self
            .judge(
                key,
                attempt,
                ObjectFamily::Scalars,
                &sent,
                &discarded_rows,
                buffer,
                checked,
            )
            .await?;
        drop(sent);
        self.hold_judgements(key, ObjectFamily::Scalars, holding, buffer)
            .await?;
        Ok(not_newer)
    }

    /// Reads the rank's order from the store once since this server took it up: its
    /// `attempts.json`, or, for a store written before contract 1, the attempts it holds rows of
    /// (parts or `scalars-*` objects) in numeric order with the attempt the watchdog shows for the
    /// rank last.
    async fn load_order(&self, key: &Key) -> Result<(), Status> {
        if self.watchdog.order_loaded(key) {
            return Ok(());
        }
        let unreadable = |error: crate::storage::Error| Status::unavailable(format!("cannot read the store: {error}"));
        if self.config.watchdog_interval.is_zero()
            && locked(&self.statused).contains(&key.0)
            && !locked(&self.recheck).contains(&key.0)
        {
            self.storage.recheck_status(&key.0).await.map_err(unreadable)?;
            locked(&self.recheck).insert(key.0.clone());
        }
        let order = match self.storage.read_attempts(&key.0, key.1).await.map_err(unreadable)? {
            Some(order) => order,
            None => {
                let stored = self
                    .storage
                    .attempts_with_rows(&key.0, key.1)
                    .await
                    .map_err(unreadable)?;
                AttemptOrder::legacy(&stored, self.watchdog.shown_attempt(key))
            }
        };
        self.watchdog.load_order(key, order, Instant::now());
        Ok(())
    }

    /// A rejected session cannot displace an earlier proven one. Keep a second proven
    /// session in case the newest belongs to an open trainer when the rows arrive.
    pub(super) async fn remember_prefix(
        &self,
        key: &Key,
        file: &mut FileOrder,
        source: &str,
        end: i64,
        seen: impl Fn(i64) -> bool,
    ) -> Result<(), Status> {
        let previous = file
            .prefix
            .as_ref()
            .filter(|p| p.source.as_ref() == source && p.end == end);
        let mut latest = [None; 2];
        let mut slots = latest.iter_mut();
        for entry in self.watchdog.order(key).entries.iter().rev() {
            let attempt = entry.attempt;
            if previous.is_some_and(|p| p.latest.contains(&Some(attempt)))
                || (seen(attempt) && self.stored_before(key, attempt, source, end).await?)
            {
                *slots.next().unwrap() = Some(attempt);
                if slots.len() == 0 {
                    break;
                }
            }
        }
        file.prefix = Some(super::FilePrefix {
            source: source.into(),
            end,
            latest,
        });
        Ok(())
    }

    /// Whether the store holds a row of `attempt` from the part of the file `source_id` that lies before these rows (read
    /// before a restart, or before the rank's last end), by the receipts and relocated lines in the attempt's ledger.
    async fn stored_before(&self, key: &Key, attempt: i64, source: &str, began: i64) -> Result<bool, Status> {
        let (run_id, rank) = key;
        let opened = async {
            let writer = Writer::of_this_process(&self.store_id().await?)?;
            Ledger::open(&self.storage, run_id, *rank, attempt, writer).await
        };
        let ledger = opened.await.map_err(|error| {
            Status::unavailable(format!(
                "cannot read the ledger of {run_id} rank {rank} attempt {attempt}: {error}"
            ))
        })?;
        let state = ledger.state();
        let range = state.receipts.get(source).and_then(|held| held.first());
        let line = state.receipt_lines.get(source).and_then(|held| held.first());
        if range.is_some_and(|held| held[0] < began) || line.is_some_and(|held| held[0] < began) {
            return Ok(true);
        }
        ledger.moved_before(attempt, source, began).await.map_err(|error| {
            Status::unavailable(format!(
                "cannot read the ledger of {run_id} rank {rank} attempt {attempt}: {error}"
            ))
        })
    }

    /// Whether the first run of this session consists only of changed copies or late rows.
    /// Neither gives the file a receipt or a same-bytes moved line for `stored_before` to find on resume.
    async fn rejected_only(
        &self,
        key: &Key,
        attempt: i64,
        sent: &SelectedRows,
        source: Option<&str>,
        buffer: &mut RankBuffer,
    ) -> Result<bool, Status> {
        let column = |name: &str| {
            let column = sent.batch.column_by_name(name)?;
            column.as_any().downcast_ref::<Int64Array>()
        };
        let (steps, seqs) = (column("step"), column(super::SEQ_COLUMN));
        let hashes = crate::proof::proof_columns(&sent.batch).ok().flatten();
        let mut seen = false;
        for row in super::rows::first_run(sent, attempt) {
            seen = true;
            let (family, keys) = match (seqs.filter(|seqs| seqs.is_valid(row)), steps) {
                (Some(seqs), _) => (ObjectFamily::Scalars, seqs),
                (None, Some(steps)) => (ObjectFamily::Part, steps),
                (None, None) => return Ok(false),
            };
            let Some(hash) = hashes.as_ref().and_then(|hashes| hashes.hash(row)) else {
                return Ok(false);
            };
            let value = keys.value(row);
            let place = source.zip(hashes.as_ref().and_then(|hashes| hashes.place(row)));
            let watermark = self.watermark(key, attempt, family, buffer).await?;
            if watermark.is_none_or(|mark| value > mark)
                || !self
                    .rejected_copy(key, attempt, (family, value), hash, place, buffer)
                    .await?
            {
                return Ok(false);
            }
        }
        Ok(seen)
    }

    /// Gives every attempt not known yet its place in the rank's order (contract 1): `claim`, the
    /// attempt a process names as its own, after every attempt known; `rows`, attempts seen only in
    /// rows that `claim`'s process sent, just before it. A new place is written to `attempts.json`
    /// before anything of it is taken: when the write fails, nothing is placed and the caller is
    /// refused with `UNAVAILABLE`, which its sender retries (decided Nov 19, 2026). The order the
    /// server acknowledged is then always the one a restarted server reads. A run whose folder is another run's is
    /// refused first (a folder's beat or end marker comes here with nothing before it).
    pub(super) async fn place(&self, key: &Key, claim: Option<i64>, rows: &[i64]) -> Result<(), Status> {
        self.place_batch(key, claim, rows, None).await
    }

    async fn place_batch(
        &self,
        key: &Key,
        claim: Option<i64>,
        rows: &[i64],
        file: Option<(
            &mut FileOrder,
            &proving::BatchProof,
            Option<&SelectedRows>,
            &mut RankBuffer,
        )>,
    ) -> Result<(), Status> {
        let mut reservation = self
            .storage
            .reserve_folder(&key.0)
            .map_err(|taken| Status::invalid_argument(taken.to_string()))?;
        let lock = locked(&self.order_locks).entry(key.clone()).or_default().clone();
        let _held = lock.lock().await;
        self.load_order(key).await?;
        let mut order = self.watchdog.order(key);
        let now_ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |since| since.as_millis() as i64);
        let previous = order.newest();
        let mut prefix = None;
        let replay = file.is_some();
        let mut changed = claim.is_some_and(|attempt| order.place_claim(attempt, now_ms));
        if let Some((file, proof, sent, buffer)) = file {
            let live = previous.filter(|&owner| {
                locked(&self.streams).get(key).is_some_and(|streams| {
                    streams
                        .iter()
                        .any(|open| open.counted && !open.replay && open.attempt == Some(owner))
                })
            });
            // A batch skipping an entire line or member has no source. It is still the same file.
            if proof.source_id.is_some() && file.source != proof.source_id {
                file.source.clone_from(&proof.source_id);
                file.latest = None;
                file.new_owner = None;
                let saved = file.prefix.take();
                // A different file may have added sessions since this offset was saved.
                // Recover the furthest place reached by this file, just as a replay from zero would.
                if let (Some(source), Some(start)) = (file.source.as_deref(), proof.start.filter(|&n| n > 0)) {
                    let saved = saved.filter(|p| p.source.as_ref() == source && p.end == start);
                    if let Some(saved) = saved {
                        file.latest = saved
                            .latest
                            .into_iter()
                            .flatten()
                            .find(|&attempt| Some(attempt) != live);
                    } else {
                        for entry in order.entries.iter().rev().filter(|entry| Some(entry.attempt) != live) {
                            if self.stored_before(key, entry.attempt, source, start).await? {
                                file.latest = Some(entry.attempt);
                                break;
                            }
                        }
                    }
                }
            }
            // Only accepted rows use the hint. A batch may have skipped or dropped every row.
            let before = file
                .before
                .take_if(|(id, _)| !rows.is_empty() || file.source.as_ref().is_some_and(|source| source != id))
                .filter(|(id, _)| Some(id) == file.source.as_ref())
                .map(|(_, id)| id);
            // A known session the file has not reached is in it only by a row the store can vouch for.
            let reached = file.latest.filter(|a| Some(*a) != live).and_then(|a| order.position(a));
            let mut unproven = Vec::new();
            for &attempt in rows.iter().filter(|a| Some(**a) != live && Some(**a) != claim) {
                if let Some(sent) = sent.filter(|_| order.position(attempt).is_some_and(|at| Some(at) > reached)) {
                    if self
                        .rejected_only(key, attempt, sent, proof.source_id.as_deref(), buffer)
                        .await?
                    {
                        unproven.push(attempt);
                    }
                }
            }
            changed |= order.place_file(rows, &mut file.latest, before, live, &unproven, now_ms);
            if order.newest() != previous {
                prefix = file.new_owner;
                file.new_owner = order.newest();
            }
        } else {
            for attempt in rows {
                changed |= order.place_rows(*attempt, claim, now_ms);
            }
        }
        if !changed {
            return Ok(());
        }
        if let Some(name) = &mut reservation {
            name.keep = true;
        }
        if let Err(error) = self.storage.write_attempts(&key.0, key.1, &order).await {
            // A failed put may still have landed. Only a definite absence frees the name.
            if let Some(name) = &mut reservation {
                name.keep =
                    !self.storage.attempts_absent(&key.0, key.1).await || !self.storage.run_folder_absent(&key.0).await;
            }
            return Err(Status::unavailable(format!(
                "cannot write the attempt order of {} rank {}: {error}",
                key.0, key.1
            )));
        }
        order.on_disk = true;
        let newest = order.newest();
        self.watchdog.set_order(key, order, Instant::now());
        // A scalar-only session also owns the rank, without a training step.
        if let Some(owner) = newest.filter(|_| replay && newest != previous) {
            self.told(key, Comeback::Attempt(owner), || {
                self.watchdog.attempt_after_prefix(key, owner, prefix, Instant::now())
            });
            self.reconcile_streams(key);
        }
        Ok(())
    }
}
