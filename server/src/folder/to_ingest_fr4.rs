//! [`FolderSink`] over the entries lane FR-4 built in `ingest.rs` and `watchdog.rs` for the folder reader:
//! `Ingest::folder_rows` and `FolderRows`, `Ingest::folder_beat` with `ingest::read_beat_file`, `Ingest::folder_end`
//! with `watchdog::RankEnd`, `Ingest::folder_liveness` and `Ingest::folder_lines`. The reader's one sink.
//!
//! What it does with each call, by FR-4's notes on calling them: the rows are a `FolderRows` (each batch as a
//! stream's batch is taken; an offset is acknowledged once its rows are stored, by a part every `flush_steps`
//! or by the timed flush, so the server must run `spawn_flusher`); a beat file's bytes are read by FR-4's
//! `read_beat_file` and every look goes to `folder_beat` (a look with the same `(attempt, beat)` is no beat);
//! the end at every look to `folder_end`, none once neither the marker nor the notice matches; liveness and the
//! line counts to their entries. A second writer's files have no entry in FR-4's round 1: not passed on.

use std::collections::HashSet;
use std::sync::Arc;

use arrow::record_batch::RecordBatch;
use serde_json::{value::RawValue, Value};

use super::sink::{FolderSink, RankKey, RankRows, SinkError};
use crate::ingest::{read_beat_file, FolderRows, Ingest};
use crate::watchdog::RankEnd;

fn said(status: tonic::Status) -> String {
    format!("{}: {}", status.code(), status.message())
}

/// A status as the reader acts on it (`SinkError`): a refusal ingest marks as one of the batch's own rows
/// (`ingest::ROWS_REFUSED_KEY`, which the same rows sent again unchanged meet again) is `Refused`, and the reader
/// finds the line(s) and leaves them out; every other status, of any code, is ingest not taking rows now, and the
/// reader waits with nothing left out.
fn sink_error(status: tonic::Status) -> SinkError {
    use tonic::Code;
    let marked = status
        .metadata()
        .get(crate::ingest::ROWS_REFUSED_KEY)
        .is_some_and(|value| value.as_bytes() == b"rows");
    let why = said(status.clone());
    match status.code() {
        Code::InvalidArgument if marked => SinkError::Refused(why),
        Code::ResourceExhausted | Code::Unavailable | Code::Aborted | Code::DeadlineExceeded => SinkError::Busy(why),
        _ => SinkError::Failed(why),
    }
}

fn position(offset: Option<i64>) -> Option<u64> {
    offset.and_then(|offset| u64::try_from(offset).ok())
}

/// The folder reader's way into FR-4's ingest.
#[derive(Clone)]
pub struct Fr4Sink {
    ingest: Arc<Ingest>,
}

impl Fr4Sink {
    pub fn new(ingest: Arc<Ingest>) -> Self {
        Self { ingest }
    }
}

/// One rank's rows: FR-4's `FolderRows`.
pub struct Fr4Rows(FolderRows);

impl RankRows for Fr4Rows {
    fn latest_attempt(&self) -> Option<i64> {
        self.0.latest_attempt()
    }

    async fn known_attempts(&mut self) -> Result<Vec<i64>, SinkError> {
        self.0.known_attempts().await.map_err(sink_error)
    }

    async fn prefix(&mut self, source: &str, end: i64, attempts: &HashSet<i64>) -> Result<(), SinkError> {
        self.0.prefix(source, end, attempts).await.map_err(sink_error)
    }

    fn caught_up(&mut self) {
        self.0.caught_up();
    }

    fn before(&mut self, source: &str, attempt: i64) {
        self.0.before(source, attempt);
    }

    fn count_under(&mut self, attempt: Option<i64>) {
        self.0.count_under(attempt);
    }

    async fn put(&mut self, batch: RecordBatch, metadata: Value) -> Result<(), SinkError> {
        self.put_with_manifest(batch, metadata, None).await
    }

    async fn put_with_manifest(
        &mut self,
        batch: RecordBatch,
        metadata: Value,
        manifest: Option<Box<RawValue>>,
    ) -> Result<(), SinkError> {
        #[derive(serde::Serialize)]
        struct WithManifest {
            #[serde(flatten)]
            metadata: Value,
            run_manifest: Box<RawValue>,
        }
        let metadata = match manifest {
            Some(run_manifest) => serde_json::to_vec(&WithManifest { metadata, run_manifest }),
            None => serde_json::to_vec(&metadata),
        }
        .map_err(|error| SinkError::Failed(error.to_string()))?;
        self.0.put(batch, &metadata).await.map_err(sink_error)
    }

    fn acknowledged(&mut self) -> Result<Option<u64>, SinkError> {
        Ok(position(self.0.acknowledged()))
    }

    async fn flush(&mut self) -> Result<Option<u64>, SinkError> {
        self.0.flush().await.map(position).map_err(sink_error)
    }

    async fn close(self) -> Result<Option<u64>, SinkError> {
        self.0.close().await.map(position).map_err(sink_error)
    }
}

impl FolderSink for Fr4Sink {
    type Rows = Fr4Rows;

    async fn rows(&self, key: &RankKey) -> Result<Fr4Rows, SinkError> {
        self.ingest
            .folder_rows(&key.run_id, key.rank)
            .map(Fr4Rows)
            .map_err(sink_error)
    }

    async fn beat(&self, key: &RankKey, bytes: &[u8]) -> Result<bool, String> {
        match read_beat_file(bytes, &key.run_id, key.rank) {
            None => Ok(false),
            Some(beat) => self
                .ingest
                .folder_beat(&key.run_id, key.rank, &beat)
                .await
                .map_err(said),
        }
    }

    async fn end(&self, key: &RankKey, end: Option<&Value>, attempt: Option<i64>) -> Result<bool, String> {
        let end = end.and_then(RankEnd::from_end_message);
        self.ingest
            .folder_end(&key.run_id, key.rank, end, attempt)
            .await
            .map_err(said)
    }

    async fn liveness(&self, key: &RankKey, not_checked: Option<&str>) {
        if let Err(status) = self.ingest.folder_liveness(&key.run_id, key.rank, not_checked).await {
            crate::say_err!(
                "tensorquill-server: {key}: its liveness cannot be said ({})",
                said(status)
            );
        }
    }

    async fn lines_counted(&self, key: &RankKey, skipped: u64, left_out: u64) {
        if let Err(status) = self.ingest.folder_lines(&key.run_id, key.rank, skipped, left_out).await {
            crate::say_err!(
                "tensorquill-server: {key}: its line counts cannot be said ({})",
                said(status)
            );
        }
    }

    fn writers(&self, _key: &RankKey, _files: &[String]) {}
}
