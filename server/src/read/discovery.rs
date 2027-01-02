//! Stored measurement discovery. A descriptor describes observations, never a judgment.
use std::collections::BTreeMap;

use serde::Serialize;
use serde_json::{json, Value};

use super::{blocking, Query, ReadError, StoreReader};

/// One admitted scan, in MiB. Two listings, metadata and membership, a stored
/// part, Parquet pages and projected arrays, JSON and summary scratch, reply.
/// The body budget holds this estimate until the blocking worker exits.
pub(crate) const DISCOVERY_WORK: usize = (64 + 128 + 64 + 256 + 128 + 8) * 1024 * 1024;

pub(super) mod capture;
mod device;
mod diagnostics;
mod index;
mod inventory;
mod projection;
mod records;
mod recovery;
mod requests;
mod setup;
mod structured;
use aws_lc_rs::hmac;
use index::Run;
use regex::Regex;
use std::sync::{LazyLock, TryLockError};

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Serialize, serde::Deserialize)]
struct Scope {
    rank: i32,
    attempt: i64,
}

#[derive(Clone, Eq, PartialEq, Ord, PartialOrd, Serialize)]
struct Key {
    family: &'static str,
    name: String,
    entity: Option<String>,
    scope: Option<Scope>,
    source: String,
    kind: &'static str,
    version: Option<i64>,
    attachment: Option<&'static str>,
    launch: Option<[u8; 32]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    comparison: Option<&'static str>,
    semantics: String,
    status: &'static str,
    reason: Option<&'static str>,
}

fn clean(text: &str) -> bool {
    crate::manifest::label("measurement", text) == text
}

fn safe(text: &str) -> bool {
    static PRIVATE: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(concat!(
            r"(?i)\A(?:sample[_-]?[iİı][_-]?d(s)?|prompt|p[_-]?[iİı][_-]?d|",
            r"host[_-]?name|path|url|password|secret)"
        ))
        .unwrap()
    });
    let bytes = text.as_bytes();
    let boundary = |i: usize| {
        i == 0
            || i == bytes.len()
            || b"_/.-".contains(&bytes[i - 1])
            || b"_/.-".contains(&bytes[i])
            || bytes[i].is_ascii_uppercase()
                && (bytes[i - 1].is_ascii_lowercase()
                    || bytes[i - 1].is_ascii_digit()
                    || bytes[i - 1].is_ascii_uppercase() && bytes.get(i + 1).is_some_and(u8::is_ascii_lowercase))
    };
    // Starts may overlap. The plural suffix can also start the next word.
    let private = |(start, _)| {
        boundary(start)
            && PRIVATE.captures(&text[start..]).is_some_and(|hit| {
                boundary(start + hit[0].len()) || hit.get(1).is_some_and(|s| boundary(start + s.start()))
            })
    };
    clean(text) && !crate::manifest::secret_key(text, str::to_lowercase) && !text.char_indices().any(private)
}

fn alphabet(text: &str) -> bool {
    static ALLOWED: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\A[\pL\pN_./-]+\z").unwrap());
    ALLOWED.is_match(text)
}

fn display_form(raw: &str) -> bool {
    if raw.is_empty() || raw.chars().count() > 160 || raw.split('/').any(|s| matches!(s, "" | "." | "..")) {
        return false;
    }
    let lower = raw.to_lowercase();
    ![
        "password",
        "private_key",
        "api_key",
        "apikey",
        "secret",
        "prompt",
        "sample_id",
        "hostname",
        "bearer",
        "access_token",
    ]
    .iter()
    .any(|word| lower.contains(word))
}

fn clip_source(source: &str) -> bool {
    matches!(source, "torch" | "manual" | "explicit" | "custom" | "accelerate")
}

fn clip_scope(v: &Value) -> bool {
    matches!(v.as_str(), Some("rank" | "whole"))
}

/// A recorded difference is meaningful only for the population actually compared.
fn clip_comparison(call: &Value) -> Option<&'static str> {
    let source = call["source"].as_str()?;
    if !clip_source(source)
        || source == "manual"
        || call["outcome"] != "completed"
        || !clip_scope(&call["scope"])
        || call["gradients"] != "present"
        || call["parameters"].as_array().is_some_and(Vec::is_empty)
        || !call["changed"].is_boolean()
    {
        return None;
    }
    ["sample", "all"].into_iter().find(|s| call["comparison"] == *s)
}

/// Unknown private fields are indistinguishable from absence on lookup.
/// Recognized but withheld fields can report unsupported evidence.
fn clip_field(field: &str, v: &Value, comparison: Option<&str>) -> Option<bool> {
    Some(match field {
        "source" => v.as_str().is_some_and(clip_source),
        "source_version" => v.as_str().is_some_and(|s| {
            s.len() <= 32
                && s.split('.')
                    .all(|part| !part.is_empty() && part.bytes().all(|b| b.is_ascii_digit()))
        }),
        "dtype" => matches!(v.as_str(), Some("float32" | "float64" | "float16" | "bfloat16")),
        "algorithm" => matches!(v.as_str(), Some("value" | "norm" | "custom")),
        "scope" => clip_scope(v),
        "ordinal" => v.as_i64().is_some_and(|i| i > 0),
        "optimizer" | "group" => v.as_u64().is_some_and(|n| n < 1 << 31),
        "parameters" => v
            .as_array()
            .is_some_and(|a| a.len() <= 64 && a.iter().all(|v| v.as_i64().is_some_and(|n| n >= 0))),
        "coefficient" | "norm" | "norm_type" | "limit" => {
            structured::number(v) && v.as_i64().is_none_or(|i| i.unsigned_abs() <= 1 << 53)
        }
        "changed" | "comparison" => comparison.is_some(),
        "outcome" => matches!(v.as_str(), Some("completed" | "attempted" | "failed" | "norm_only")),
        "unscale" => matches!(v.as_str(), Some("before" | "after" | "not_scaled")),
        "gradients" => matches!(v.as_str(), Some("present" | "none")),
        _ => return None,
    })
}

fn label(raw: &str) -> Option<&str> {
    (display_form(raw) && alphabet(raw) && safe(raw)).then_some(raw)
}

// Only the reply copy is filtered. Keep array positions and hide an unsafe
// dimension together with its value.
fn display_property(value: &mut Value, omitted: &mut bool) {
    match value {
        Value::String(text) if label(text).is_none() => {
            *value = Value::Null;
            *omitted = true;
        }
        Value::Array(values) => {
            for child in values {
                display_property(child, omitted);
            }
        }
        Value::Object(fields) => fields.retain(|key, child| {
            if label(key).is_none() {
                *omitted = true;
                return false;
            }
            display_property(child, omitted);
            true
        }),
        _ => {}
    }
}

impl Key {
    fn cost(&self) -> usize {
        1024 + self.name.len() + self.source.len() + self.entity.as_ref().map_or(0, String::len) + self.semantics.len()
    }

    fn refused(mut self, reason: &'static str) -> Self {
        self.status = match reason {
            "disabled" => "disabled",
            "inapplicable" => "inapplicable",
            "pending" => "awaiting_sample",
            "invalid" | "unsupported_version" | "refused" | "unreadable" => "unreadable",
            _ => "unavailable",
        };
        self.reason = Some(reason);
        self
    }

    fn new(scope: Scope, family: &'static str, name: &str) -> Self {
        Self {
            family,
            name: name.into(),
            entity: None,
            scope: Some(scope),
            source: "record".into(),
            kind: "scalar",
            version: None,
            attachment: None,
            launch: None,
            comparison: None,
            semantics: "{}".into(),
            status: "available",
            reason: None,
        }
    }

    /// Stable across scans and independent of display redaction. A lookup must
    /// match both this original identity and the current snapshot generation.
    fn id(&self, run: &str) -> String {
        let raw = serde_json::to_vec(&(run, self)).expect("typed descriptor");
        crate::proof::hex(&crate::proof::sha256(&raw))
    }

    fn display_source(&self) -> Option<&str> {
        if self.family == "clipping" && !clip_source(&self.source) {
            return None;
        }
        label(&self.source)
    }

    fn item(&self, run: &str, samples: &Samples) -> Value {
        let id = self.id(run);
        let name = label(&self.name);
        let entity = self.entity.as_deref().and_then(label);
        let source = self.display_source();
        let mut omitted = name.is_none() || (self.entity.is_some() && entity.is_none()) || source.is_none();
        let mut properties: BTreeMap<String, Value> =
            serde_json::from_str(&self.semantics).expect("descriptor properties");
        for (field, value) in &mut properties {
            if field == "units" && matches!(value.as_str(), Some("%" | "")) {
                continue;
            }
            if self.family == "clipping"
                && !matches!(field.as_str(), "cadence" | "omitted")
                && clip_field(field, value, self.comparison) != Some(true)
            {
                *value = Value::Null;
                omitted = true;
            }
            display_property(value, &mut omitted);
        }
        let mut item = json!({"id":id, "family":self.family, "name":name, "entity":entity,"label_omitted":omitted,
            "rank":self.scope.map(|s|s.rank), "attempt":self.scope.map(|s|s.attempt.to_string()),
            "source":source, "attachment":self.attachment, "kind":self.kind, "version":self.version, "units":null,
            "population":null, "cadence":null, "reduction":null, "status":self.status,
            "reason":self.reason, "reader":if self.scope.is_none() {"manifest"} else {"record"}, "complete":self.reason.is_none(), "count":samples.count, "omitted":samples.omitted,
            "first":samples.first.map(Position::json),"last":samples.last.map(Position::json)});
        if let Some(comparison) = self.comparison {
            item["comparison"] = json!(comparison);
        }
        item.as_object_mut().unwrap().extend(properties);
        item
    }
}

#[derive(Clone, Copy, Eq, PartialEq, Ord, PartialOrd)]
enum Time {
    Seconds(u64),
    Span(i64, i64),
    Ns(&'static str, i64),
}

#[derive(Clone, Copy, Eq, PartialEq, Ord, PartialOrd)]
struct Position {
    step: i64,
    seq: Option<i64>,
    ordinal: Option<u64>,
    time: Option<Time>,
    omitted: u64,
}

impl Position {
    fn json(self) -> Value {
        let mut p = json!({"step":self.step.to_string(),"seq":self.seq.map(|s|s.to_string()),"ordinal":self.ordinal});
        match self.time {
            Some(Time::Seconds(t)) => p["observed_at"] = json!(f64::from_bits(t)),
            Some(Time::Span(a, b)) => {
                p["start_ns"] = json!(a.to_string());
                p["end_ns"] = json!(b.to_string());
            }
            Some(Time::Ns(k, t)) => p[k] = json!(t.to_string()),
            None => (),
        }
        p
    }
}

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
struct Samples {
    first: Option<Position>,
    last: Option<Position>,
    count: u64,
    omitted: Option<u64>,
}

impl Default for Samples {
    fn default() -> Self {
        Self {
            first: None,
            last: None,
            count: 0,
            omitted: Some(0),
        }
    }
}

fn sum_omissions(a: Option<u64>, b: Option<u64>) -> Option<u64> {
    a?.checked_add(b?)
}

#[derive(Default)]
struct Views {
    all: Samples,
    resolved: Samples,
}

impl Views {
    fn add(&mut self, pos: Position, cutoff: Option<i64>, unknown: bool) {
        self.all.add(pos, unknown);
        if cutoff.is_none_or(|step| pos.step < step) {
            self.resolved.add(pos, unknown);
        }
    }
}

#[derive(Default)]
struct Entries {
    values: BTreeMap<Key, Views>,
    polls: Vec<i64>,
    bytes: usize,
}

impl Entries {
    fn add(&mut self, mut key: Key, pos: Position, cut: Option<i64>, unknown: bool) {
        key.attachment = Some(if pos.seq.is_some() { "scalar" } else { "training" });
        if self.bytes > index::CACHE_BYTES {
            return;
        }
        self.values
            .entry(key)
            .or_insert_with_key(|k| {
                self.bytes += k.cost();
                Views::default()
            })
            .add(pos, cut, unknown);
    }
}

impl Samples {
    fn merge(&mut self, other: &Self) {
        if let (Some(first), Some(last)) = (other.first, other.last) {
            self.first = Some(self.first.map_or(first, |p| p.min(first)));
            self.last = Some(self.last.map_or(last, |p| p.max(last)));
            self.count += other.count;
            self.omitted = sum_omissions(self.omitted, other.omitted);
        }
    }

    fn add(&mut self, pos: Position, unknown: bool) {
        self.first = Some(self.first.map_or(pos, |old| old.min(pos)));
        self.last = Some(self.last.map_or(pos, |old| old.max(pos)));
        self.count += 1;
        self.omitted = sum_omissions(self.omitted, (!unknown).then_some(pos.omitted));
    }
}

fn changed() -> ReadError {
    ReadError::new(
        409,
        "view_changed",
        "Measurement discovery changed. Start again without page_token.",
    )
}

#[derive(Serialize)]
struct Search {
    calculations: bool,
    recovery: bool,
    training: bool,
    q: String,
    rank: Option<i32>,
    attempt: Option<i64>,
    limit: usize,
}

impl Search {
    fn parse(query: &Query) -> Result<Self, ReadError> {
        let bad = || ReadError::bad_parameter("measurements", "invalid search, rank, attempt, limit or page_token");
        let recovery = match query.get("recovery") {
            Some("true") => true,
            None => false,
            _ => return Err(bad()),
        };
        let calculations = match query.get("calculations") {
            Some("true") => true,
            None => false,
            _ => return Err(bad()),
        };
        if calculations {
            query.only(&[
                "calculations",
                "q",
                "rank",
                "attempt",
                "limit",
                "page_token",
                "fragments",
            ])
        } else if recovery {
            query.only(&["recovery", "limit", "page_token", "fragments"])
        } else {
            query.only(&["q", "training", "rank", "attempt", "limit", "page_token", "fragments"])
        }
        .map_err(|_| bad())?;
        let q = query.get("q").unwrap_or("");
        let rank = query
            .get("rank")
            .map(super::parse_rank)
            .transpose()
            .map_err(|_| bad())?;
        let attempt = query.int("attempt", None, i64::MIN, i64::MAX).map_err(|_| bad())?;
        let limit = query.int("limit", Some(100), 1, 100).map_err(|_| bad())?.unwrap_or(100) as usize;
        if q.chars().count() > 160
            || (rank.is_none() && attempt.is_some())
            || query
                .get("page_token")
                .is_some_and(|s| s.len() != 72 || !s.bytes().all(|c| c.is_ascii_hexdigit()))
        {
            return Err(bad());
        }
        Ok(Self {
            calculations,
            recovery,
            training: match query.get("training") {
                Some("true") => true,
                None => false,
                _ => return Err(bad()),
            },
            q: q.to_lowercase(),
            rank,
            attempt,
            limit,
        })
    }

    fn matches(&self, key: &Key) -> bool {
        if self.recovery {
            return key.attachment == Some("training")
                && match key.family {
                    "training" => matches!(key.name.as_str(), "checkpoint" | "resume_position"),
                    "measurement" => {
                        key.source == "continuity"
                            && (key.kind == "omission" || key.kind == "calls" && recovery::checkpoint_name(&key.name))
                            || key.source == "record" && key.status != "available"
                    }
                    "column" => matches!(key.name.as_str(), "checkpoint_json" | "extra_json"),
                    _ => false,
                };
        }
        let include = if key.family == "system" && key.name == "device_snapshot" {
            !self.training && self.q == key.name
        } else if self.training {
            match key.family {
                "backward" | "scalar" => true,
                "training" => matches!(key.name.as_str(), "boundary" | "step_skipped" | "lr" | "grad_scale"),
                "measurement" => key.source == "training" || key.kind == "scalar" || key.status != "available",
                "column" => matches!(key.name.as_str(), "extra_json" | "data_json"),
                _ => false,
            }
        } else {
            key.family != "training" || key.name != "boundary"
        };
        if !include {
            return false;
        }
        self.rank.is_none_or(|r| key.scope.is_some_and(|s| s.rank == r))
            && self.attempt.is_none_or(|a| key.scope.is_some_and(|s| s.attempt == a))
            && (self.q.is_empty()
                || [
                    key.family,
                    &key.name,
                    key.entity.as_deref().unwrap_or(""),
                    key.display_source().unwrap_or(""),
                ]
                .into_iter()
                .filter_map(label)
                .any(|s| s.to_lowercase().contains(&self.q)))
    }
}

// Scan cursors represent progress only. They always enter sorted results at the first item.
const SCANNING: usize = 1 << 31;
#[derive(Clone, Copy, Default, PartialEq)]
enum Launch {
    #[default]
    Unknown,
    Seen([u8; 32]),
    Conflict,
}

impl Launch {
    fn merge(&mut self, other: Self) {
        if *self == Self::Unknown {
            *self = other;
        } else if other != Self::Unknown && *self != other {
            *self = Self::Conflict;
        }
    }
}

impl Run {
    /// Recount against the current inventory order. A fully replaced attempt
    /// still consumes its occurrence of the launch on that rank.
    fn training_attempts(&self) -> BTreeMap<Scope, (usize, Option<usize>)> {
        let mut ordered = BTreeMap::new();
        for (path, (_, saved)) in &self.parts {
            let part = &self.inventory.parts[path];
            let (_, launch) = ordered
                .entry((part.scope.rank, part.order))
                .or_insert((part.scope, Launch::Unknown));
            if let Ok((_, reported, _)) = saved {
                launch.merge(*reported);
            }
        }
        let verified = self.gaps.is_empty() && ordered.values().all(|(_, launch)| *launch != Launch::Conflict);
        let mut counts = BTreeMap::new();
        ordered
            .into_iter()
            .map(|((rank, order), (scope, launch))| {
                let ordinal = match launch {
                    Launch::Seen(reference) if verified => {
                        let n = counts.entry((rank, reference)).or_insert(0usize);
                        *n += 1;
                        Some(*n - 1)
                    }
                    _ => None,
                };
                (scope, (order, ordinal))
            })
            .collect()
    }

    fn token(&self, search: &Search, offset: usize) -> String {
        let scope = serde_json::to_vec(&(&self.generation, search, offset)).expect("bounded search");
        let tag = hmac::sign(&self.signing, &scope);
        format!("{offset:08x}{}", hex::encode(tag.as_ref()))
    }

    fn page(&self, search: &Search, offset: usize, root: &object_store::path::Path) -> String {
        let scanning = self.scanning();
        let mut next =
            scanning.then(|| self.token(search, SCANNING + self.inventory.scanned_docs() + self.parts.len()));
        let mut items = Vec::new();
        let mut page = json!({});
        if search.recovery {
            page["run_id"] = json!(self.name);
            if !scanning && offset == 0 {
                self.inventory.recovery(root, &self.name, &mut page);
            }
        }
        let mut used = page.to_string().len();
        if search.calculations {
            page["calculations"] = json!(true);
            if !scanning {
                items = projection::calculations::catalog(self, search);
                items = items.into_iter().skip(offset).collect();
                if items.len() > search.limit {
                    items.truncate(search.limit);
                    next = Some(self.token(search, offset + items.len()));
                }
            }
        } else if !scanning {
            let attempts = if search.training {
                self.training_attempts()
            } else {
                BTreeMap::new()
            };
            for (key, samples) in self
                .sorted
                .iter()
                .filter_map(|(k, v)| {
                    let samples = if search.recovery || search.attempt.is_some() {
                        &v.all
                    } else {
                        &v.resolved
                    };
                    ((samples.count != 0 || k.scope.is_none()) && search.matches(k)).then_some((k, samples))
                })
                .skip(offset)
            {
                let mut item = key.item(&self.name, samples);
                if let Some((order, ordinal)) = key.scope.and_then(|s| attempts.get(&s)) {
                    item["attempt_order"] = json!(order);
                    if key.family == "training" && key.name == "boundary" {
                        item["launch_ordinal"] = json!(ordinal);
                    }
                }
                if !self.gaps.is_empty() {
                    item["complete"] = Value::Bool(false);
                }
                used += item.to_string().len() + 1;
                if items.len() == search.limit || used > 1900 * 1024 {
                    next = Some(self.token(search, offset + items.len()));
                    break;
                }
                items.push(item);
            }
        }
        let mut reply = json!({
            "generation": self.generation,
            "membership":self.inventory.membership(),
            "calculation_reads":true,
            "scan_complete": !scanning && self.gaps.is_empty(),
            "scan_in_progress": scanning,
            "scanned_documents": self.inventory.scanned_docs(),
            "scanned_parts": if self.inventory.ready { self.parts.len() } else { 0 },
            "total_parts": self.inventory.ready.then_some(self.inventory.parts.len()),
            "items": items,
            "next_page_token": next,
            "missing_ranges": self.gaps,
            "missing_omitted": self.missing.saturating_sub(self.gaps.len()),
        });
        reply.as_object_mut().unwrap().append(page.as_object_mut().unwrap());
        reply.to_string()
    }
}

#[derive(Default)]
pub(super) struct Cache(std::collections::VecDeque<Run>, projection::Pending);

impl StoreReader {
    /// Scan committed parts in bounded increments, then page their union in descriptor order.
    pub(crate) async fn measurements(&self, run: &str, query: &Query, project: bool) -> Result<String, ReadError> {
        let fragments = match query.get("fragments") {
            None => false,
            Some("true") => true,
            _ => return Err(ReadError::bad_parameter("fragments", "expected true")),
        };
        let search = if project { None } else { Some(Search::parse(query)?) };
        let query = query.clone();
        let token = query.get("page_token").map(str::to_string);
        let reader = self.clone();
        let name = run.to_owned();
        let handle = tokio::runtime::Handle::current();
        let (cancel, request) = tokio::sync::watch::channel(());
        let result = blocking(move || {
            let mut cache = match reader.discovery.try_lock() {
                Ok(cache) => cache,
                Err(TryLockError::WouldBlock) => return Err(ReadError::busy(std::time::Duration::from_secs(1))),
                Err(TryLockError::Poisoned(e)) => e.into_inner(),
            };
            let pos = cache.0.iter().position(|r| r.name == name && r.fragments == fragments);
            let mut run = match pos.and_then(|i| cache.0.remove(i)) {
                Some(r) => r,
                None if project || token.is_some() => return Err(changed()),
                None => Run::new(name, fragments)?,
            };
            let previous = (reader.offline.is_some() && !run.generation.is_empty()).then(|| run.generation.clone());
            let result = match search {
                Some(search) => handle.block_on(run.read(Some(&reader), &search, token.as_deref())),
                None => handle.block_on(async {
                    tokio::select! {
                        _=cancel.closed()=>Err(changed()),
                        answer=projection::read(Some(&reader),&run,&query,&mut cache.1,&cancel)=>answer,
                    }
                }),
            };
            // A failed discovery can still invalidate the offline caller's cached pages.
            let result = result.map_err(|error| {
                if previous.is_some_and(|generation| generation != run.generation || error.code == "run_not_found") {
                    changed()
                } else {
                    error
                }
            });
            cache.0.push_front(run);
            while cache.0.len() > 1
                && (cache.0.len() > 4 || cache.0.iter().map(Run::cost).sum::<usize>() > index::CACHE_BYTES)
            {
                cache.0.pop_back();
            }
            result
        })
        .await?;
        drop(request);
        result
    }
}
