//! Stored documents written as they are read: a run's `watchdog.json` and a rank's `incidents.json` checked by a first
//! read (`StoreReader::check_document`, [`CheckedDocument`]) and then written compact into the answer as they are read
//! again ([`Compactor`], `stream_document`), a piece at a time, never whole in memory.
//!
//! It uses the parent's `StoreReader` and `ReadError`, the digests of its sibling `digest`, `object_store`'s gets, and
//! the blocking pool of the runtime the read is on.

use std::fmt;
use std::sync::Arc;

use bytes::Bytes;
use futures::StreamExt;
use object_store::path::Path;
use object_store::{ObjectStore, ObjectStoreExt};

use super::digest::{needs_layout, stale_layout, training_parts, Digest, StreamRead, DOCUMENT_BUFFER};
use super::hold::RESERVE_FLOOR_BYTES;
use super::json::Json;
use super::runs::integer_of;
use super::{blocking, possible_run_id, under_a_file, ReadError, StoreReader};

/// A document's bytes as they are read from the store, compact, a piece at a time.
pub type DocumentStream = tokio::sync::mpsc::Receiver<Result<Bytes, std::io::Error>>;

/// What a document written as it is read holds of the budget: the pieces in the channel, the one being
/// read and the one being written, and the floor.
pub const STREAM_COST: usize = 4 * STREAM_PIECE + RESERVE_FLOOR_BYTES;

const INCOMPLETE: &[u8] = br#"{"observations":[],"omissions":["incomplete_history"]}"#;
const GAP: &[u8] = br#","evaluation_gap":true"#;

#[derive(Default, PartialEq, Eq)]
enum Field {
    #[default]
    Other,
    Behind,
    Retention,
    Gap,
    Boundary,
    Incidents,
    Kind,
    NonFinite,
    Guidance,
}

fn field(key: &[u8]) -> Field {
    let decoded;
    let bytes = if key.contains(&b'\\') {
        let Ok(name) = serde_json::from_slice::<String>(key) else {
            return Field::Other;
        };
        decoded = name;
        decoded.as_bytes()
    } else {
        &key[1..key.len() - 1]
    };
    match bytes {
        b"gradient_boundary" => Field::Boundary,
        b"incidents" => Field::Incidents,
        b"kind" => Field::Kind,
        b"non_finite" => Field::NonFinite,
        b"guidance" => Field::Guidance,
        b"behind" => Field::Behind,
        b"retention" => Field::Retention,
        b"evaluation_gap" => Field::Gap,
        _ => Field::Other,
    }
}

/// While counting, locate the two optional values that depend on the
/// declaration. Keep offsets, not a copy of the report. The kind may follow
/// the guidance. An ordinary judge emits at most one non_finite incident.
#[derive(Default)]
struct LayoutSpans {
    offset: usize,
    compact: usize,
    start: Option<(usize, usize)>,
    member: Field,
    non_finite: bool,
    guidance: Option<Edit>,
    edits: Vec<Edit>,
    overflow: bool,
}

struct Edit {
    bytes: std::ops::Range<usize>,
    delta: i64,
}

impl LayoutSpans {
    fn finish(&mut self) -> Option<Edit> {
        let (start, compact) = self.start.take()?;
        Some(Edit {
            bytes: start..self.offset,
            delta: 4 - (self.compact - compact) as i64,
        })
    }

    fn keep(&mut self, edit: Edit) {
        if self.edits.len() < 64 {
            self.edits.push(edit);
        } else {
            self.overflow = true;
        }
    }

    fn token(&mut self, top: &Field, depth: usize, byte: u8) {
        if depth == 1 && *top == Field::Boundary {
            match byte {
                b':' => self.start = Some((self.offset + 1, self.compact + 1)),
                b',' | b'}' => {
                    if let Some(edit) = self.finish() {
                        self.keep(edit);
                    }
                }
                _ => {}
            }
        } else if *top == Field::Incidents && depth == 3 {
            match byte {
                b':' if self.member == Field::Guidance => self.start = Some((self.offset + 1, self.compact + 1)),
                b',' | b'}' => {
                    if self.member == Field::Guidance {
                        self.guidance = self.finish();
                    }
                    self.member = Field::Other;
                    if byte == b'}' {
                        if let Some(edit) = self.guidance.take() {
                            if self.non_finite {
                                self.keep(edit);
                            }
                        }
                        self.non_finite = false;
                    }
                }
                _ => {}
            }
        }
    }
}

/// A stored JSON document written compact as it is read: the white space between its tokens left out,
/// every other byte as stored (a number, a string's escapes, a key named twice), so its text is the
/// document's own. With `behind`, its top-level `behind` is written `true` at its place, or last.
#[derive(Default)]
pub(super) struct Compactor {
    behind: bool,
    in_string: bool,
    escape: bool,
    depth: usize,
    expect_key: bool,
    layout: Option<Box<LayoutSpans>>,
    edits: Vec<Edit>,
    offset: usize,
    // At most 17 ASCII characters, each possibly a six-byte escape, plus quotes.
    key: Vec<u8>,
    matched: Field,
    withhold: bool,
    retention: bool,
    gap: bool,
    replacing_score: bool,
    score_delta: i64,
    members: bool,
    wrote_behind: bool,
    skipping: bool,
}

impl Compactor {
    pub(super) fn new(behind: bool) -> Self {
        Self {
            behind,
            ..Self::default()
        }
    }

    fn withholding(mut self, withhold: bool) -> Self {
        self.withhold = withhold;
        self
    }

    pub(super) fn feed(&mut self, mut bytes: &[u8], out: &mut Vec<u8>) {
        while let Some(edit) = self.edits.last() {
            let start = edit.bytes.start;
            let end = edit.bytes.end;
            if self.offset + bytes.len() <= start {
                break;
            }
            if self.offset <= start {
                let n = start - self.offset;
                self.scan(&bytes[..n], |byte| out.push(byte));
                self.scan(b"null", |byte| out.push(byte));
                self.offset += n;
                bytes = &bytes[n..];
            }
            let skipped = bytes.len().min(end - self.offset);
            self.offset += skipped;
            bytes = &bytes[skipped..];
            if self.offset < end {
                return;
            }
            self.edits.pop();
        }
        self.offset += bytes.len();
        self.scan(bytes, |byte| out.push(byte));
    }

    /// Emits the selected form and counts the original compact bytes, including skipped values.
    fn scan(&mut self, bytes: &[u8], mut emit: impl FnMut(u8)) -> usize {
        let mut plain = bytes.len();
        for &byte in bytes {
            if let Some(layout) = &mut self.layout {
                if self.in_string {
                    layout.compact += 1;
                } else if !matches!(byte, b' ' | b'\t' | b'\n' | b'\r') {
                    layout.token(&self.matched, self.depth, byte);
                    layout.compact += 1;
                }
                layout.offset += 1;
            }
            if self.in_string {
                if self.expect_key && self.key.len() <= 104 {
                    self.key.push(byte);
                }
                if !self.skipping {
                    emit(byte);
                } else if self.replacing_score {
                    self.score_delta -= 1;
                }
                if self.escape {
                    self.escape = false;
                } else if byte == b'\\' {
                    self.escape = true;
                } else if byte == b'"' {
                    self.in_string = false;
                    if self.expect_key {
                        self.expect_key = false;
                        if (2..=104).contains(&self.key.len()) {
                            if self.depth == 1 {
                                self.matched = field(&self.key);
                            } else if let Some(layout) = &mut self.layout {
                                if layout.member == Field::Kind {
                                    layout.non_finite = field(&self.key) == Field::NonFinite;
                                    layout.member = Field::Other;
                                } else {
                                    layout.member = field(&self.key);
                                }
                            }
                        }
                    }
                }
                continue;
            }
            if matches!(byte, b' ' | b'\t' | b'\n' | b'\r') {
                plain -= 1;
                continue;
            }
            if self.depth == 1 && matches!(byte, b',' | b'}') {
                self.skipping = false;
                self.replacing_score = false;
                if byte == b'}' && self.retention && !self.gap {
                    GAP.iter().copied().for_each(&mut emit);
                    self.score_delta += GAP.len() as i64;
                }
                if byte == b'}' && self.behind && !self.wrote_behind {
                    if self.members {
                        emit(b',');
                    }
                    b"\"behind\":true".iter().copied().for_each(&mut emit);
                    self.wrote_behind = true;
                }
            }
            if !self.skipping {
                emit(byte);
            } else if self.replacing_score {
                self.score_delta -= 1;
            }
            match byte {
                b'"' => {
                    self.in_string = true;
                    if self.depth == 1 && self.expect_key && !self.skipping {
                        self.key.clear();
                        self.key.push(byte);
                        self.matched = Field::Other;
                        self.members = true;
                    } else if self.depth == 3 && self.matched == Field::Incidents && self.layout.is_some() {
                        self.key.clear();
                        self.key.push(byte);
                        self.expect_key = true;
                    }
                }
                b'{' | b'[' => {
                    self.depth += 1;
                    if self.depth == 1 && byte == b'{' {
                        self.expect_key = true;
                    }
                }
                b'}' | b']' if !self.skipping || self.depth > 1 => {
                    self.depth = self.depth.saturating_sub(1);
                }
                b':' if !self.skipping => {
                    if self.depth == 1 {
                        let replacement: &[u8] = match self.matched {
                            Field::Behind if self.behind => {
                                self.wrote_behind = true;
                                b"true"
                            }
                            Field::Retention if self.withhold => {
                                self.retention = true;
                                INCOMPLETE
                            }
                            Field::Gap if self.withhold => {
                                self.gap = true;
                                b"true"
                            }
                            _ => continue,
                        };
                        self.replacing_score = self.matched != Field::Behind;
                        if self.replacing_score {
                            self.score_delta += replacement.len() as i64;
                        }
                        replacement.iter().copied().for_each(&mut emit);
                        self.skipping = true;
                    }
                }
                b',' if self.depth == 1 => self.expect_key = true,
                _ => {}
            }
        }
        plain
    }
}

/// Where a document checked by `check_document` is read again to be written: the same open file, or the
/// version the store named. A document replaced by rename (as the server and `object_store` write one) is
/// always written as one whole version: the open file is the one checked. One rewritten in place by an
/// outside writer is refused when its version changed during the check (`file_version`), but a rewrite
/// between the start of the copy and its end is not seen: such a body can join two versions.
enum Checked {
    #[cfg(not(target_arch = "wasm32"))]
    File(std::fs::File, std::ops::Range<u64>),
    Version(Option<String>),
}

/// A document checked before it is written: what its first read found (`keys` of its top level, null for
/// one that is not an object), the length of its compact text without and with `behind`, and where it is
/// read again.
struct CheckedDocument {
    top: Json,
    plain_length: u64,
    behind_length: u64,
    score_delta: Option<i64>,
    layout: Option<Box<LayoutSpans>>,
    from: Checked,
}

/// A reader that counts, as it reads, the compact text of what it reads, without and with `behind`.
struct Counting<R> {
    inner: R,
    behind: Compactor,
    plain_length: u64,
    behind_length: u64,
}

impl<R: std::io::Read> std::io::Read for Counting<R> {
    fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        let n = self.inner.read(out)?;
        let mut emitted = 0;
        self.plain_length += self.behind.scan(&out[..n], |_| emitted += 1) as u64;
        self.behind_length += emitted;
        Ok(n)
    }
}

/// A file's version as `object_store`'s local store names it (its `e_tag`: the inode, the modification
/// time in microseconds and the size), from the open file's own metadata.
#[cfg(not(target_arch = "wasm32"))]
fn file_version(metadata: &std::fs::Metadata) -> String {
    #[cfg(unix)]
    let inode = std::os::unix::fs::MetadataExt::ino(metadata);
    #[cfg(not(unix))]
    let inode = 0u64;
    let mtime = metadata
        .modified()
        .ok()
        .and_then(|mtime| mtime.duration_since(std::time::SystemTime::UNIX_EPOCH).ok())
        .unwrap_or_default()
        .as_micros();
    let size = metadata.len();
    format!("\"{inode:x}-{mtime:x}-{size:x}\"")
}

/// What a document stream reads and writes at a time.
const STREAM_PIECE: usize = 256 * 1024;

/// Writes the document at `location` as it is read, compact (`Compactor`), into a channel of a few
/// pieces: a file is read a piece at a time on the blocking pool, another store's bytes as they come. A
/// failure of the store midway is sent as an error, which ends the body short.
fn stream_document(
    store: Arc<dyn ObjectStore>,
    location: Path,
    behind: bool,
    withhold: bool,
    edits: Vec<Edit>,
    from: Checked,
) -> DocumentStream {
    let (sender, receiver) = tokio::sync::mpsc::channel(2);
    tokio::spawn(async move {
        let failed = |error: &dyn fmt::Display| std::io::Error::other(format!("{location}: {error}"));
        let mut compactor = Compactor::new(behind).withholding(withhold);
        compactor.edits = edits;
        let (payload, range) = match from {
            #[cfg(not(target_arch = "wasm32"))]
            Checked::File(file, range) => (
                object_store::GetResultPayload::File(file, std::path::PathBuf::new()),
                range,
            ),
            Checked::Version(e_tag) => {
                let options = object_store::GetOptions {
                    if_match: e_tag,
                    ..Default::default()
                };
                match store.get_opts(&location, options).await {
                    Ok(got) => {
                        let range = got.range.clone();
                        (got.payload, range)
                    }
                    Err(error) => {
                        let _ = sender.send(Err(failed(&error))).await;
                        return;
                    }
                }
            }
        };
        match payload {
            #[cfg(not(target_arch = "wasm32"))]
            object_store::GetResultPayload::File(file, _) => {
                let mut held = Some((file, compactor));
                let mut at = range.start;
                while at < range.end {
                    let Some((mut file, mut compactor)) = held.take() else {
                        return;
                    };
                    let end = range.end;
                    let read = tokio::task::spawn_blocking(move || {
                        use std::io::{Read, Seek};
                        file.seek(std::io::SeekFrom::Start(at))?;
                        let mut buf = vec![0u8; STREAM_PIECE.min((end - at) as usize)];
                        let n = file.read(&mut buf)?;
                        buf.truncate(n);
                        let mut out = Vec::with_capacity(n);
                        compactor.feed(&buf, &mut out);
                        Ok::<_, std::io::Error>((file, compactor, n, out))
                    })
                    .await;
                    match read {
                        Ok(Ok((file, compactor, n, out))) if n > 0 => {
                            at += n as u64;
                            if !out.is_empty() && sender.send(Ok(Bytes::from(out))).await.is_err() {
                                return;
                            }
                            held = Some((file, compactor));
                        }
                        Ok(Ok(_)) => {
                            let _ = sender.send(Err(failed(&"it ended before its size"))).await;
                            return;
                        }
                        Ok(Err(error)) => {
                            let _ = sender.send(Err(failed(&error))).await;
                            return;
                        }
                        Err(error) => {
                            let _ = sender.send(Err(failed(&error))).await;
                            return;
                        }
                    }
                }
            }
            object_store::GetResultPayload::Stream(mut stream) => {
                while let Some(piece) = stream.next().await {
                    match piece {
                        Ok(piece) => {
                            let mut out = Vec::with_capacity(piece.len());
                            compactor.feed(&piece, &mut out);
                            if !out.is_empty() && sender.send(Ok(Bytes::from(out))).await.is_err() {
                                return;
                            }
                        }
                        Err(error) => {
                            let _ = sender.send(Err(failed(&error))).await;
                            return;
                        }
                    }
                }
            }
        }
    });
    receiver
}

impl StoreReader {
    /// The size of a run's `watchdog.json`: `None` for a run the store does not hold, `Some(0)` for one with no
    /// status yet. Only a run with no status has its folder listed, which holds an entry for every rank.
    pub async fn status_size(&self, run_id: &str) -> Result<Option<u64>, ReadError> {
        if !possible_run_id(run_id) {
            return Ok(None);
        }
        let location = self.run_dir(run_id).join("watchdog.json");
        match self.store.head(&location).await {
            Ok(status) => Ok(Some(status.size)),
            Err(error) if under_a_file(&error) => Ok(None),
            Err(object_store::Error::NotFound { .. }) => Ok(self.run_folders(run_id).await?.map(|_| 0)),
            Err(error) => Err(ReadError::store(format!("{location}: {error}"))),
        }
    }

    /// `GET /v1/runs/{run_id}/status`: `watchdog.json` as stored, written compact as it is read
    /// (`stream_document`), after a first read checks it is JSON (`Skip`, which reads it as the catalog
    /// does): one that is not is unreadable (`ReadError::unreadable`), one that is not there not found.
    pub async fn status_stream(&self, run_id: &str) -> Result<(DocumentStream, u64), ReadError> {
        let location = self.run_dir(run_id).join("watchdog.json");
        let checked = self
            .check_document(&location, &[])
            .await?
            .ok_or_else(|| ReadError::not_found(format!("run {run_id:?} has no watchdog.json yet")))?;
        let length = checked.plain_length;
        Ok((
            stream_document(
                Arc::clone(&self.store),
                location,
                false,
                false,
                Vec::new(),
                checked.from,
            ),
            length,
        ))
    }

    /// A document's first read: checked as JSON as the catalog reads it (`Digest` of `keys`, which
    /// passes over the rest with `Skip`), the length of its compact text counted, and kept to be read
    /// again as the same version. None when there is none; an unreadable one is an error.
    async fn check_document(
        &self,
        location: &Path,
        keys: &'static [&'static str],
    ) -> Result<Option<CheckedDocument>, ReadError> {
        let got = match self.store.get(location).await {
            Err(error) if under_a_file(&error) => return Ok(None),
            Err(object_store::Error::NotFound { .. }) => return Ok(None),
            Err(error) => return Err(ReadError::store(format!("{location}: {error}"))),
            Ok(got) => got,
        };
        let handle = tokio::runtime::Handle::current();
        let location = location.clone();
        let e_tag = got.meta.e_tag.clone();
        let range = got.range.clone();
        blocking(move || {
            let parse = |reader: &mut dyn std::io::Read| -> Result<_, serde_json::Error> {
                let mut counting = Counting {
                    inner: reader,
                    behind: Compactor::new(true).withholding(true),
                    plain_length: 0,
                    behind_length: 0,
                };
                if keys.contains(&"gradient_boundary") {
                    counting.behind.layout = Some(Box::default());
                }
                let top = {
                    let mut buffered = std::io::BufReader::with_capacity(DOCUMENT_BUFFER, &mut counting);
                    let mut deserializer = serde_json::Deserializer::from_reader(&mut buffered);
                    let top = serde::de::DeserializeSeed::deserialize(Digest::compact(keys), &mut deserializer)?;
                    deserializer.end()?;
                    top
                };
                // The counting pass writes both edits. The score edit never
                // changes the size of the independent training marker.
                let delta = counting.behind.score_delta;
                Ok((
                    top,
                    counting.plain_length,
                    counting.behind_length.saturating_add_signed(-delta),
                    counting.behind.retention.then_some(delta),
                    counting.behind.layout,
                ))
            };
            let (parsed, from) = match got.payload {
                #[cfg(not(target_arch = "wasm32"))]
                object_store::GetResultPayload::File(mut file, _) => {
                    use std::io::{Read, Seek};
                    file.seek(std::io::SeekFrom::Start(range.start))
                        .map_err(|error| ReadError::store(format!("{location}: {error}")))?;
                    let parsed = {
                        let mut taken = (&mut file).take(range.end.saturating_sub(range.start));
                        parse(&mut taken)
                    };
                    file.seek(std::io::SeekFrom::Start(range.start))
                        .map_err(|error| ReadError::store(format!("{location}: {error}")))?;
                    let now = file
                        .metadata()
                        .map_err(|error| ReadError::store(format!("{location}: {error}")))?;
                    if e_tag.is_some() && Some(file_version(&now)) != e_tag {
                        return Err(ReadError::store(format!(
                            "{location}: it was rewritten while it was read"
                        )));
                    }
                    (parsed, Checked::File(file, range))
                }
                object_store::GetResultPayload::Stream(stream) => {
                    let mut reader = StreamRead {
                        handle,
                        stream,
                        buf: Bytes::new(),
                    };
                    (parse(&mut reader), Checked::Version(e_tag))
                }
            };
            match parsed {
                Ok((top, plain_length, behind_length, score_delta, layout)) => Ok(Some(CheckedDocument {
                    top,
                    plain_length,
                    behind_length,
                    score_delta,
                    layout,
                    from,
                })),
                Err(error) if error.is_io() => Err(ReadError::store(format!("{location}: {error}"))),
                Err(error) => Err(ReadError::unreadable(&location, error)),
            }
        })
        .await?
    }

    /// `GET .../report`: `incidents.json` as stored, written compact as it is read, with `behind` when
    /// its `last_step` is below its attempt's stored parts or its training part count differs: a first
    /// read checks it is a JSON object and takes its `attempt` and `last_step` (the last of a key named
    /// twice, as Python reads it). Null out stale layout-dependent values on the second pass.
    /// None when the rank has no `incidents.json`.
    pub async fn report_stream(&self, run_id: &str, rank: i32) -> Result<Option<(DocumentStream, u64)>, ReadError> {
        let location = self.rank_dir(run_id, rank).join("incidents.json");
        let Some(checked) = self
            .check_document(
                &location,
                &[
                    "attempt",
                    "last_step",
                    "judge_revision",
                    "training_parts",
                    "scalar_parts",
                    "gradient_boundary",
                    "gradient_layout_digest",
                    "gradient_evidence_digest",
                    "run_id",
                    "rank",
                    "incidents",
                ],
            )
            .await?
        else {
            return Ok(None);
        };
        let top = &checked.top;
        let Json::Obj(_) = top else {
            return Err(ReadError::unreadable(&location, "a report that is not a JSON object"));
        };
        let view = self.rank_view(run_id, rank).await?;
        let attempt = integer_of(Some(top), "attempt");
        let last_step = integer_of(Some(top), "last_step");
        let stored = view.stored_last_step(attempt);
        let behind = stored.is_some_and(|stored| last_step.is_none_or(|last| last < stored))
            || training_parts(top).behind(view.parts.len() as u64);
        let length = if behind {
            checked.behind_length
        } else {
            checked.plain_length
        };
        let withhold =
            checked.score_delta.is_some() && integer_of(Some(top), "scalar_parts") != Some(view.scalars.len() as i64);
        let mut length = if withhold {
            length.saturating_add_signed(checked.score_delta.unwrap_or_default())
        } else {
            length
        };
        let mut edits = Vec::new();
        if needs_layout(top) && stale_layout(top, self.gradient_layout(run_id).await?.as_deref(), run_id, rank) {
            if let Some(layout) = checked.layout {
                if layout.overflow {
                    return Err(ReadError::unreadable(&location, "duplicate gradient projections"));
                }
                edits = layout.edits;
                edits.reverse();
                for edit in &edits {
                    length = length.saturating_add_signed(edit.delta);
                }
            }
        }
        Ok(Some((
            stream_document(Arc::clone(&self.store), location, behind, withhold, edits, checked.from),
            length,
        )))
    }
}
