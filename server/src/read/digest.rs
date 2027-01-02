//! Stored documents read as streams: a run's `watchdog.json` and `run.json` and a rank's `incidents.json` read on the
//! blocking pool through [`StreamRead`], kept to the top-level keys a summary reads
//! ([`Digest`], [`Skip`], [`Rows`]); the methods of `StoreReader` that read them so.
//!
//! It uses serde's streaming deserializer, `Json` of its sibling `json`, the parent's `StoreReader` and `ReadError`,
//! and `object_store`'s gets.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use bytes::Bytes;
use futures::StreamExt;
use object_store::path::Path;
use object_store::ObjectStoreExt;
use serde::de::{Deserialize, DeserializeSeed, Deserializer, MapAccess, SeqAccess, Visitor};

use super::json::Json;
use super::runs::category_of;
use super::{blocking, under_a_file, ReadError, StoreReader, PARTS_AT_ONCE};
use crate::judge::{TrainingParts, UnsignedMark};

/// The buffer a document is read through.
pub(super) const DOCUMENT_BUFFER: usize = 64 * 1024;

/// Documents of one read digested at once.
pub const DIGESTS_AT_ONCE: usize = PARTS_AT_ONCE;

/// What the digests of one read hold at once: each its stream's buffer, and what it keeps (a status's
/// ranks, a report's first incident of each kind and category), taken as 256 KiB each.
pub const DIGESTS_AT_ONCE_BYTES: usize = DIGESTS_AT_ONCE * (DOCUMENT_BUFFER + 256 * 1024);

/// The keys of `watchdog.json` a summary reads (`run_summary`, `rank_summary`, `status_ranks`, `active_until_ms`).
const STATUS_KEYS: &[&str] = &[
    "written_at_ms",
    "summary",
    "ranks",
    "world_size",
    "server_running",
    "refresh_seconds",
];

/// The keys of `run.json` a listing reads.
const MANIFEST_KEYS: &[&str] = &["project", "name"];

/// The keys of `incidents.json` a summary reads (`report_summary`, `incident_rows`, `run_summary`);
/// of `incidents` only the first entry of each kind and category is kept, which is all `incident_rows` takes.
const REPORT_KEYS: &[&str] = &[
    "attempt",
    "last_step",
    "steps",
    "rebuilds",
    "kind_checks",
    "incidents",
    "judge_revision",
    "training_parts",
];

/// Runs `work` on the blocking pool and writes the JSON it gives as text there: a body is never written
/// on a worker of the read API's runtime.
pub async fn text_off_the_workers(work: impl FnOnce() -> Json + Send + 'static) -> Result<String, ReadError> {
    blocking(move || work().text()).await
}

/// An object store's byte stream read as `std::io::Read` on a blocking thread, each piece waited for
/// with `block_on` (this thread is the blocking pool's, never a worker).
pub(super) struct StreamRead {
    pub(super) handle: tokio::runtime::Handle,
    pub(super) stream: futures::stream::BoxStream<'static, object_store::Result<Bytes>>,
    pub(super) buf: Bytes,
}

impl std::io::Read for StreamRead {
    fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        while self.buf.is_empty() {
            match self.handle.block_on(self.stream.next()) {
                None => return Ok(0),
                Some(Ok(piece)) => self.buf = piece,
                Some(Err(error)) => return Err(std::io::Error::other(error)),
            }
        }
        let n = out.len().min(self.buf.len());
        out[..n].copy_from_slice(&self.buf[..n]);
        bytes::Buf::advance(&mut self.buf, n);
        Ok(n)
    }
}

/// A document's digest: an object kept to the top-level keys given (a key named twice: its last value at
/// its first place, as `Json` reads it), the rest passed over unparsed; a document that is not an object
/// digests to null.
pub(super) struct Digest {
    keys: &'static [&'static str],
    compact: bool,
}

impl Digest {
    fn new(keys: &'static [&'static str]) -> Self {
        Self { keys, compact: false }
    }

    /// On the streaming path keep only the bounded fields used for freshness.
    pub(super) fn compact(keys: &'static [&'static str]) -> Self {
        Self { keys, compact: true }
    }

    fn read(self, reader: &mut dyn std::io::Read) -> Result<Json, serde_json::Error> {
        let mut deserializer = serde_json::Deserializer::from_reader(reader);
        let value = self.deserialize(&mut deserializer)?;
        deserializer.end()?;
        Ok(value)
    }
}

impl<'de> DeserializeSeed<'de> for Digest {
    type Value = Json;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Json, D::Error> {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for Digest {
    type Value = Json;

    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("a JSON document")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Json, A::Error> {
        let mut members: Vec<(String, Json)> = Vec::new();
        let mut owners = 0;
        while let Some(key) = map.next_key::<String>()? {
            if !self.keys.contains(&key.as_str()) {
                map.next_value_seed(Skip)?;
                continue;
            }
            let value = if key == "incidents" {
                owners = 0;
                map.next_value_seed(Rows::Incidents {
                    owners: &mut owners,
                    compact: self.compact,
                })?
            } else if key == "guidance" {
                map.next_value_seed(Digest::compact(&["supporting_measurements", "location"]))?
            } else if key == "supporting_measurements" {
                map.next_value_seed(Rows::Measurements)?
            } else if key == "location" {
                map.next_value_seed(Digest::compact(&["attempt", "step", "rank"]))?
            } else if key == "gradient_boundary"
                || key == "gradient_layout_digest"
                || key == "gradient_evidence_digest"
                || self.compact
                    && !matches!(
                        key.as_str(),
                        "judge_revision" | "training_parts" | "scalar_parts" | "last_step"
                    )
            {
                // Keep signed-off subdocuments whole. A filtered value can
                // lose contradictory fields or turn a wrong type into null.
                let mut budget = match key.as_str() {
                    "gradients" => 640 * 1024, // 1024 labels of up to 128 Unicode characters
                    "batch" => 1280 * 1024,    // 16 references of up to 128 sample IDs
                    "gradient_boundary" | "value" => 8192,
                    _ => 1024,
                };
                let value = map.next_value_seed(Rows::Exact(&mut budget))?;
                if budget == 0 {
                    Json::Null
                } else {
                    value
                }
            } else if key == "judge_revision" {
                map.next_value_seed(UnsignedMark::Revision)?.into()
            } else if key == "training_parts" || key == "scalar_parts" {
                map.next_value_seed(UnsignedMark::Parts)?.into()
            } else if key == "thresholds" {
                map.next_value_seed(Threshold(0))?
            } else {
                map.next_value::<Json>()?
            };
            match members.iter_mut().find(|(name, _)| *name == key) {
                Some(member) => member.1 = value,
                None => members.push((key, value)),
            }
        }
        let mut body = Json::Obj(members);
        if self.keys.contains(&"gradient_boundary") && needs_layout(&body) && (owners != 1 || !consistent(&body)) {
            // Mark only this response-local digest unusable. Leave the stored report untouched.
            if let Json::Obj(fields) = &mut body {
                fields.retain(|(name, _)| name != "gradient_layout_digest");
            }
        }
        Ok(body)
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Json, A::Error> {
        while seq.next_element_seed(Skip)?.is_some() {}
        Ok(Json::Null)
    }

    fn visit_bool<E>(self, _: bool) -> Result<Json, E> {
        Ok(Json::Null)
    }
    fn visit_i64<E>(self, _: i64) -> Result<Json, E> {
        Ok(Json::Null)
    }
    fn visit_u64<E>(self, _: u64) -> Result<Json, E> {
        Ok(Json::Null)
    }
    fn visit_f64<E>(self, _: f64) -> Result<Json, E> {
        Ok(Json::Null)
    }
    fn visit_str<E>(self, _: &str) -> Result<Json, E> {
        Ok(Json::Null)
    }
    fn visit_unit<E>(self) -> Result<Json, E> {
        Ok(Json::Null)
    }
}

fn positive(incident: &Json) -> bool {
    incident.get("kind").and_then(Json::as_str) == Some("non_finite")
        && incident
            .get("guidance")
            .and_then(|g| g.get("supporting_measurements"))
            .and_then(Json::as_array)
            .is_some_and(|entries| entries.iter().any(is_positive))
}

fn is_positive(entry: &Json) -> bool {
    entry.get("name").and_then(Json::as_str) == Some("evidence.gradient_boundary")
        && (entry.get("status").and_then(Json::as_str) == Some("present") || observed(entry))
}

fn observed(block: &Json) -> bool {
    block.get("value").and_then(|v| v.get("status")).and_then(Json::as_str) == Some("observed")
}

fn positive_incident(report: &Json) -> Option<&Json> {
    report.get("incidents")?.as_array()?.iter().find(|i| positive(i))
}

pub(super) fn needs_layout(report: &Json) -> bool {
    report.get("gradient_boundary").is_some() || positive_incident(report).is_some()
}

/// Verify the judge's receipt on the blocking pool. The reader checks the
/// recorded result and its owner without repeating the calculation.
fn consistent(report: &Json) -> bool {
    let Some(block) = report.get("gradient_boundary") else {
        return false;
    };
    let Some(incident) = report.get("incidents").and_then(Json::as_array).and_then(|rows| {
        rows.iter()
            .find(|row| row.get("kind").and_then(Json::as_str) == Some("non_finite"))
    }) else {
        return false;
    };
    if !observed(block) {
        return !positive(incident)
            && block.get("value").and_then(|v| v.get("status")).and_then(Json::as_str) == Some("unavailable");
    }
    let (Some(batch), Some(names), Some(layout), Some(mark)) = (
        incident.get("batch"),
        incident.get("gradients"),
        report.get("gradient_layout_digest").and_then(Json::as_str),
        report.get("gradient_evidence_digest").and_then(Json::as_str),
    ) else {
        return false;
    };
    let number = |item: &Json, key: &str| item.get(key).and_then(Json::as_exact_i64);
    let owns = |item: &Json| {
        ["step", "attempt", "rank"]
            .iter()
            .all(|key| number(block, key).is_some_and(|id| Some(id) == number(item, key)))
    };
    if !owns(batch)
        || number(incident, "step") != number(block, "step")
        || ["rank", "attempt"]
            .iter()
            .any(|key| incident.get(key).is_some() && number(incident, key) != number(block, key))
        || incident.get("run_id").is_some_and(|id| Some(id) != block.get("run_id"))
        || incident.get("training_loss").is_some()
        || !incident
            .get("layers")
            .and_then(Json::as_array)
            .is_some_and(<[_]>::is_empty)
        || incident.get("step_skipped").is_some_and(|v| v.as_bool() != Some(false))
        || !matches!(batch.get("step_skipped"), Some(Json::Null | Json::Bool(false)))
        || !names.as_array().is_some_and(|items| {
            items.len() <= 1025 && items.iter().all(|v| v.as_str().is_some_and(|s| s.len() <= 512))
        })
    {
        return false;
    }
    let mut sorted = block.clone();
    crate::manifest::restart::order(&mut sorted);
    let mut saved_batch = batch.clone();
    crate::manifest::restart::order(&mut saved_batch);
    let bytes = serde_json::to_vec(&(layout, sorted, names, saved_batch)).expect("validated gradient evidence");
    if hex::encode(&crate::proof::sha256(&bytes)[..8]) != mark {
        return false;
    }
    // A size-limited report can legitimately carry only the projection.
    let Some(guidance) = incident.get("guidance") else {
        return true;
    };
    let Some(entries) = guidance.get("supporting_measurements").and_then(Json::as_array) else {
        return false;
    };
    let mut claims = entries.iter().filter(|m| is_positive(m));
    let Some(entry) = claims.next() else { return false };
    claims.next().is_none()
        && guidance.get("location").is_some_and(owns)
        && number(entry, "step") == number(block, "step")
        && entry.get("status").and_then(Json::as_str) == Some("present")
        && serde_json::to_value(entry.get("value")).ok() == serde_json::to_value(block.get("value")).ok()
}

pub(super) fn stale_layout(report: &Json, current: Option<&str>, run_id: &str, rank: i32) -> bool {
    needs_layout(report)
        && (current.is_none()
            || report.get("gradient_layout_digest").and_then(Json::as_str) != current
            || [Some(report), report.get("gradient_boundary")].into_iter().any(|part| {
                part.is_none_or(|item| {
                    item.get("rank").and_then(Json::as_exact_i64) != Some(rank.into())
                        || item.get("run_id").and_then(Json::as_str) != Some(run_id)
                })
            }))
}

/// A response-local key, never sent or stored. The judge lists numbers, short strings and
/// a short string list. Keep at most 128 names, 128 bytes per string and 16 entries per list.
/// An unsupported shape consumes the input but supplies no key.
struct Threshold(u8);

impl<'de> DeserializeSeed<'de> for Threshold {
    type Value = Json;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Json, D::Error> {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for Threshold {
    type Value = Json;

    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("report thresholds")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Json, A::Error> {
        let mut settings = BTreeMap::new();
        let mut valid = self.0 == 0;
        while let Some(name) = map.next_key_seed(Threshold(2))? {
            if !valid || settings.len() >= 128 || name.is_null() {
                valid = false;
                map.next_value_seed(Skip)?;
                continue;
            }
            let value = map.next_value_seed(Threshold(1))?;
            let name = name.as_str().unwrap_or_default();
            // The SDK groups adjustable thresholds by their JSON number type. A floating
            // window is not an integer count, even when it has no fractional part.
            let value = match name {
                "starve_window" | "update_window" | "starve_ratio" | "overload_threshold" | "drift_tolerance" => value,
                _ => value.as_i64().map_or(value, Json::Int),
            };
            valid = !value.is_null()
                && !name.is_empty()
                && (value.as_array().is_some() == (name == "throttle_reported"))
                && settings.insert(name.to_owned(), value).is_none();
        }
        if !valid || settings.get("spike_sustain").and_then(Json::as_i64) != Some(3) {
            return Ok(Json::Null);
        }
        Ok(Json::Str(Json::Obj(settings.into_iter().collect()).text()))
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Json, A::Error> {
        let mut values = Vec::new();
        if self.0 == 1 {
            while let Some(value) = seq.next_element_seed(Threshold(2))? {
                if values.len() >= 16 || value.as_str().is_none() {
                    while seq.next_element_seed(Skip)?.is_some() {}
                    return Ok(Json::Null);
                }
                values.push(value);
            }
            return Ok(Json::Arr(values));
        }
        while seq.next_element_seed(Skip)?.is_some() {}
        Ok(Json::Null)
    }

    fn visit_str<E>(self, text: &str) -> Result<Json, E> {
        Ok(if self.0 != 0 && text.len() <= 128 {
            Json::Str(text.to_owned())
        } else {
            Json::Null
        })
    }

    fn visit_unit<E>(self) -> Result<Json, E> {
        Ok(Json::Null)
    }

    fn visit_bool<E>(self, _: bool) -> Result<Json, E> {
        Ok(Json::Null)
    }

    fn visit_u64<E>(self, n: u64) -> Result<Json, E> {
        Ok(Json::UInt(n))
    }

    fn visit_i64<E>(self, n: i64) -> Result<Json, E> {
        Ok(Json::Int(n))
    }

    fn visit_f64<E>(self, n: f64) -> Result<Json, E> {
        // serde_json also delivers overflowing integer tokens here. At these boundaries
        // distinct integers can have rounded to the same float, so equality is unknown.
        if n <= i64::MIN as f64 || n >= u64::MAX as f64 {
            return Ok(Json::Null);
        }
        Ok(Json::Float(n))
    }
}

pub(super) fn training_parts(report: &Json) -> TrainingParts {
    let mark = report.get("training_parts");
    let count = match mark {
        Some(Json::UInt(n)) => Some(*n),
        Some(Json::Int(n)) => u64::try_from(*n).ok(),
        _ => None,
    };
    TrainingParts::read(
        report.get("judge_revision").and_then(Json::as_exact_i64),
        mark.is_some(),
        count,
    )
}

pub(crate) fn catalog_marks(bytes: &[u8], detail: bool) -> Option<(TrainingParts, Option<String>)> {
    let mut input = serde_json::Deserializer::from_slice(bytes);
    let keys: &[&str] = if detail {
        &["thresholds", "judge_revision", "training_parts"]
    } else {
        &["judge_revision", "training_parts"]
    };
    let report = Digest::new(keys).deserialize(&mut input).ok()?;
    input.end().ok()?;
    Some((
        training_parts(&report),
        report.get("thresholds").and_then(Json::as_str).map(String::from),
    ))
}

/// A value read and dropped, checked as `Json` reads it (a string's UTF-8, a number's range), holding
/// nothing: a digest takes for unreadable exactly what a whole read does, as the catalog reads it.
struct Skip;

impl<'de> DeserializeSeed<'de> for Skip {
    type Value = ();

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<(), D::Error> {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for Skip {
    type Value = ();

    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("any JSON value")
    }
    fn visit_bool<E>(self, _: bool) -> Result<(), E> {
        Ok(())
    }
    fn visit_i64<E>(self, _: i64) -> Result<(), E> {
        Ok(())
    }
    fn visit_u64<E>(self, _: u64) -> Result<(), E> {
        Ok(())
    }
    fn visit_f64<E>(self, _: f64) -> Result<(), E> {
        Ok(())
    }
    fn visit_str<E>(self, _: &str) -> Result<(), E> {
        Ok(())
    }
    fn visit_unit<E>(self) -> Result<(), E> {
        Ok(())
    }
    fn visit_none<E>(self) -> Result<(), E> {
        Ok(())
    }
    fn visit_some<D: Deserializer<'de>>(self, deserializer: D) -> Result<(), D::Error> {
        deserializer.deserialize_any(self)
    }
    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<(), A::Error> {
        while seq.next_element_seed(Skip)?.is_some() {}
        Ok(())
    }
    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<(), A::Error> {
        while map.next_key::<String>()?.is_some() {
            map.next_value_seed(Skip)?;
        }
        Ok(())
    }
}

/// Listings retain the first incident of each kind and category. The streaming
/// check retains only a potential owner and the bounded evidence needed to
/// verify it. A depleted budget invalidates the entire selected value.
enum Rows<'a> {
    Incidents { owners: &'a mut u64, compact: bool },
    Measurements,
    Exact(&'a mut usize),
}

impl<'de> DeserializeSeed<'de> for Rows<'_> {
    type Value = Json;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Json, D::Error> {
        if let Self::Exact(left) = self {
            *left = left.saturating_sub(64);
            if *left == 0 {
                return Skip.deserialize(deserializer).map(|_| Json::Null);
            }
            return deserializer.deserialize_any(Self::Exact(left));
        }
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for Rows<'_> {
    type Value = Json;

    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("a JSON value")
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Json, A::Error> {
        let mut kept = Vec::new();
        match self {
            Self::Exact(left) => {
                while let Some(item) = seq.next_element_seed(Rows::Exact(left))? {
                    if *left == 0 {
                        while seq.next_element_seed(Skip)?.is_some() {}
                        return Ok(Json::Null);
                    }
                    kept.push(item);
                }
            }
            Self::Measurements => {
                while let Some(entry) = seq.next_element_seed(Digest::compact(&["name", "status", "step", "value"]))? {
                    if kept.len() < 2 && is_positive(&entry) {
                        kept.push(entry);
                    }
                }
            }
            Self::Incidents { owners, compact } => {
                let mut seen = BTreeSet::new();
                while let Some(entry) = if compact {
                    seq.next_element_seed(Digest::compact(&[
                        "kind",
                        "step",
                        "rank",
                        "attempt",
                        "run_id",
                        "guidance",
                        "batch",
                        "gradients",
                        "layers",
                        "step_skipped",
                        "training_loss",
                    ]))?
                } else {
                    seq.next_element::<Json>()?
                } {
                    let Some(kind) = entry.get("kind").and_then(Json::as_str) else {
                        continue;
                    };
                    if kind == "non_finite" {
                        *owners += 1;
                    }
                    if compact {
                        if kind == "non_finite" && (kept.is_empty() || positive(&entry)) {
                            kept.clear();
                            kept.push(entry);
                        }
                    } else if seen.insert((kind.to_string(), category_of(&entry).to_string())) {
                        kept.push(entry);
                    }
                }
            }
        }
        Ok(Json::Arr(kept))
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Json, A::Error> {
        if let Self::Exact(left) = self {
            let mut fields = Vec::new();
            while let Some(key) = map.next_key::<String>()? {
                *left = left.saturating_sub(key.len());
                let value = map.next_value_seed(Rows::Exact(left))?;
                if *left > 0 {
                    fields.push((key, value));
                }
            }
            return Ok(Json::Obj(fields));
        }
        let data = serde::de::value::MapAccessDeserializer::new(map);
        match self {
            Self::Incidents { compact: false, .. } => Json::deserialize(data),
            _ => Skip.deserialize(data).map(|_| Json::Null),
        }
    }
    fn visit_bool<E>(self, value: bool) -> Result<Json, E> {
        Ok(Json::Bool(value))
    }
    fn visit_i64<E>(self, value: i64) -> Result<Json, E> {
        Ok(Json::Int(value))
    }
    fn visit_u64<E>(self, value: u64) -> Result<Json, E> {
        Ok(i64::try_from(value).map_or(Json::UInt(value), Json::Int))
    }
    fn visit_f64<E>(self, value: f64) -> Result<Json, E> {
        Ok(Json::Float(value))
    }
    fn visit_str<E>(self, value: &str) -> Result<Json, E> {
        if let Self::Exact(left) = self {
            *left = left.saturating_sub(value.len());
            if *left == 0 {
                return Ok(Json::Null);
            }
        }
        Ok(Json::Str(value.to_string()))
    }
    fn visit_unit<E>(self) -> Result<Json, E> {
        Ok(Json::Null)
    }
}

impl StoreReader {
    /// A stored document read as a stream on the blocking pool by `parse`, never whole in memory: none
    /// when there is none; `Some(Err)` when it cannot be read as `parse` reads it (not JSON); a failure
    /// of the store to give its bytes is the store's error.
    async fn read_document<T: Send + 'static>(
        &self,
        location: &Path,
        parse: impl FnOnce(&mut dyn std::io::Read) -> Result<T, serde_json::Error> + Send + 'static,
    ) -> Result<Option<Result<T, ReadError>>, ReadError> {
        let got = match self.store.get(location).await {
            Err(error) if under_a_file(&error) => return Ok(None),
            Err(object_store::Error::NotFound { .. }) => return Ok(None),
            Err(error) => return Err(ReadError::store(format!("{location}: {error}"))),
            Ok(got) => got,
        };
        Self::parse_document(location, got, parse).await.map(Some)
    }

    async fn parse_document<T: Send + 'static>(
        location: &Path,
        got: object_store::GetResult,
        parse: impl FnOnce(&mut dyn std::io::Read) -> Result<T, serde_json::Error> + Send + 'static,
    ) -> Result<Result<T, ReadError>, ReadError> {
        let handle = tokio::runtime::Handle::current();
        let location = location.clone();
        blocking(move || {
            let range = got.range.clone();
            let parsed = match got.payload {
                #[cfg(not(target_arch = "wasm32"))]
                object_store::GetResultPayload::File(mut file, _) => {
                    use std::io::{Read, Seek};
                    file.seek(std::io::SeekFrom::Start(range.start))
                        .map_err(|error| ReadError::store(format!("{location}: {error}")))?;
                    let mut reader = std::io::BufReader::with_capacity(
                        DOCUMENT_BUFFER,
                        file.take(range.end.saturating_sub(range.start)),
                    );
                    parse(&mut reader)
                }
                object_store::GetResultPayload::Stream(stream) => {
                    let mut reader = std::io::BufReader::with_capacity(
                        DOCUMENT_BUFFER,
                        StreamRead {
                            handle,
                            stream,
                            buf: Bytes::new(),
                        },
                    );
                    parse(&mut reader)
                }
            };
            match parsed {
                Ok(value) => Ok(Ok(value)),
                Err(error) if error.is_io() => Err(ReadError::store(format!("{location}: {error}"))),
                Err(error) => Ok(Err(ReadError::unreadable(&location, error))),
            }
        })
        .await?
    }

    /// A document read for a summary, kept to the top-level keys `keys` (`"incidents"` the first entry
    /// of each kind): none when there is none or it is not JSON, which a summary reads as absent, as the
    /// catalog does.
    async fn digest(&self, location: &Path, keys: &'static [&'static str]) -> Result<Option<Json>, ReadError> {
        self.read_document(location, move |reader| Digest::new(keys).read(reader))
            .await
            .map(|read| self.absent_if_unreadable(read))
    }

    /// A status the catalog has already fetched, streamed with the same keys as a direct read.
    pub(crate) async fn status_digest(
        location: &Path,
        got: object_store::GetResult,
    ) -> Result<Option<Json>, ReadError> {
        Ok(
            Self::parse_document(location, got, |reader| Digest::new(STATUS_KEYS).read(reader))
                .await?
                .ok(),
        )
    }

    /// A summary's document: one that is not JSON is taken as absent, and the log names it.
    fn absent_if_unreadable<T>(&self, read: Option<Result<T, ReadError>>) -> Option<T> {
        match read? {
            Ok(document) => Some(document),
            Err(error) => {
                let cause = error.cause.unwrap_or(error.message);
                self.say_once(format!("{cause}; the read API's summaries take it as absent"));
                None
            }
        }
    }

    /// A run's `watchdog.json`, to the keys a summary reads.
    pub async fn status(&self, run_id: &str) -> Result<Option<Json>, ReadError> {
        self.digest(&self.run_dir(run_id).join("watchdog.json"), STATUS_KEYS)
            .await
    }

    /// The report's declaration may have changed even if no training part arrived.
    /// Check just its identity, never interpret the gradient evidence here.
    pub(super) async fn gradient_layout(&self, run_id: &str) -> Result<Option<String>, ReadError> {
        use std::io::Read;
        #[derive(serde::Deserialize)]
        struct Manifest<'a> {
            run_id: String,
            #[serde(borrow)]
            config: Option<Config<'a>>,
        }
        #[derive(serde::Deserialize)]
        struct Config<'a> {
            #[serde(borrow)]
            tensorquill_gradient_layout: Option<&'a serde_json::value::RawValue>,
        }

        let owner = run_id.to_owned();
        let read = self
            .read_document(&self.run_dir(run_id).join("run.json"), move |reader| {
                let limit = 4 * crate::ingest::MANIFEST_MAX_BYTES;
                let mut bytes = Vec::new();
                reader
                    .take(limit as u64 + 1)
                    .read_to_end(&mut bytes)
                    .map_err(serde_json::Error::io)?;
                if bytes.len() > limit {
                    return Ok(None);
                }
                let manifest: Manifest<'_> = serde_json::from_slice(&bytes)?;
                if manifest.run_id != owner {
                    return Ok(None);
                }
                Ok(manifest
                    .config
                    .and_then(|c| c.tensorquill_gradient_layout)
                    .and_then(|layout| crate::manifest::restart::fingerprint(layout.get())))
            })
            .await?;
        Ok(self.absent_if_unreadable(read).flatten())
    }

    /// A run's `run.json`, whole (a run's detail gives it).
    pub async fn manifest(&self, run_id: &str) -> Result<Option<Json>, ReadError> {
        use std::io::Read;

        self.read_document(&self.run_dir(run_id).join("run.json"), |reader| {
            // Keep raw tokens up to ingest's limit including whitespace. Stream larger legacy files as before.
            let limit = 4 * crate::ingest::MANIFEST_MAX_BYTES;
            let mut bytes = Vec::new();
            (&mut *reader)
                .take(limit as u64 + 1)
                .read_to_end(&mut bytes)
                .map_err(serde_json::Error::io)?;
            if bytes.len() > limit {
                return serde_json::from_reader(bytes.as_slice().chain(reader));
            }
            Json::parse_manifest(&bytes)
        })
        .await
        .map(|read| self.absent_if_unreadable(read))
    }

    /// A run's `run.json`, to the keys a listing reads.
    pub(super) async fn manifest_digest(&self, run_id: &str) -> Result<Option<Json>, ReadError> {
        self.digest(&self.run_dir(run_id).join("run.json"), MANIFEST_KEYS).await
    }

    pub(super) async fn detail_report(&self, run_id: &str, rank: i32) -> Result<Option<Json>, ReadError> {
        let keys = &[
            "attempt",
            "last_step",
            "steps",
            "rebuilds",
            "kind_checks",
            "incidents",
            "thresholds",
            "judge_revision",
            "training_parts",
        ];
        self.digest(&self.rank_dir(run_id, rank).join("incidents.json"), keys)
            .await
    }

    pub(super) async fn incident_report(&self, run_id: &str, rank: i32) -> Result<Option<Json>, ReadError> {
        self.digest(
            &self.rank_dir(run_id, rank).join("incidents.json"),
            &[
                "run_id",
                "rank",
                "incidents",
                "gradient_boundary",
                "gradient_layout_digest",
                "gradient_evidence_digest",
            ],
        )
        .await
    }

    /// A rank's `incidents.json`, to the keys a summary reads and the first incident of each kind and category.
    pub async fn rank_report(&self, run_id: &str, rank: i32) -> Result<Option<Json>, ReadError> {
        self.digest(&self.rank_dir(run_id, rank).join("incidents.json"), REPORT_KEYS)
            .await
    }
}
